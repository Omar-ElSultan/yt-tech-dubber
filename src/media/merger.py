"""Sample-accurate Arabic dub timeline assembly, SRT export, and cancellable FFmpeg muxing."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from src.infra.diagnostics import log_event, log_issue, log_json
from src.domain.models import AudioMixMode, DubbedSegment, OutputFormat

TIMELINE_SAMPLE_RATE = 24000
_SAMPLE_WIDTH_BYTES = 2
_CHUNK_FRAMES = TIMELINE_SAMPLE_RATE * 10
_MAX_SILENCE_CHUNK_FRAMES = TIMELINE_SAMPLE_RATE * 4
_MP4_COMPATIBLE_VCODECS = frozenset({"h264", "hevc", "av1", "mpeg4"})
_WEBM_COMPATIBLE_VCODECS = frozenset({"vp9", "vp8", "av1"})
PUSH_GAP_SECONDS = 0.05
MAX_CUMULATIVE_DRIFT_SECONDS = 2.0
TRUNCATE_FADE_OUT_SECONDS = 0.15
DUB_LOUDNORM_FILTER = "loudnorm=I=-16:TP=-1.5:LRA=11"


@dataclass(frozen=True)
class AlignReport:
    """Timeline alignment and drift report produced by build_aligned_dub_track."""

    path: Path
    max_drift_s: float
    pushed_segments: int
    truncated_segments: int


class MergeError(RuntimeError):
    """Raised when timeline assembly, audio export, or FFmpeg muxing fails."""


class MergeCancelledError(MergeError):
    """Raised when an active FFmpeg merge/export is cancelled."""


def format_srt_timestamp(seconds: float) -> str:
    """Format seconds into exact SRT timestamp HH:MM:SS,mmm."""
    total_ms = max(0, int(round(float(seconds) * 1000.0)))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


_SRT_LONG_SEG_THRESHOLD_SEC = 18.0
_SRT_TARGET_CUE_CHARS = 135
_SRT_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!؟?،,\n])\s+")


def _split_long_srt_text(text: str, target_chars: int = _SRT_TARGET_CUE_CHARS) -> list[str]:
    """Split a long dubbed batch into readable subtitle cues at sentence/comma/word boundaries."""
    cleaned = re.sub(r"\n\s*\n+", "\n", (text or "").replace("\r\n", "\n").strip())
    if not cleaned:
        return []
    if len(cleaned) <= target_chars:
        return [cleaned]

    parts = [p.strip() for p in _SRT_SENTENCE_SPLIT_RE.split(cleaned) if p.strip()]
    cues: list[str] = []
    current = ""
    for part in parts:
        if len(part) > target_chars:
            if current:
                cues.append(current)
                current = ""
            words = part.split()
            wbuf = ""
            for w in words:
                cand = f"{wbuf} {w}" if wbuf else w
                if len(cand) <= target_chars:
                    wbuf = cand
                else:
                    if wbuf:
                        cues.append(wbuf)
                    wbuf = w
            if wbuf:
                cues.append(wbuf)
            continue

        cand = f"{current} {part}" if current else part
        if len(cand) <= target_chars:
            current = cand
        else:
            if current:
                cues.append(current)
            current = part
    if current:
        cues.append(current)
    return cues


def generate_srt(segments: list[DubbedSegment], srt_path: Path | str) -> Path:
    """Write a non-overlapping UTF-8 SubRip (.srt) subtitle file with proportional long-batch splitting."""
    out_path = Path(srt_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(segments, key=lambda s: (s.start, s.index))

    blocks: list[str] = []
    cue_num = 1
    prev_end_ms = 0
    for seg in ordered:
        # Collapse blank lines inside a cue so SRT parsers never split a single block
        text = re.sub(r"\n\s*\n+", "\n", (seg.arabic_text or "").replace("\r\n", "\n").strip())
        if not text:
            continue
        start_ms = max(prev_end_ms, max(0, int(round(float(seg.start) * 1000.0))))
        raw_end_ms = int(round(float(seg.end) * 1000.0))
        end_ms = max(start_ms + 500, raw_end_ms)
        span_ms = end_ms - start_ms

        if span_ms > int(_SRT_LONG_SEG_THRESHOLD_SEC * 1000) and len(text) > _SRT_TARGET_CUE_CHARS:
            sub_cues = _split_long_srt_text(text)
            if len(sub_cues) > span_ms:
                sub_cues = [text]
            weights = [max(1, len(c)) for c in sub_cues]
            total_weight = sum(weights)
            cum_weight = 0
            cursor_ms = start_ms
            for i, sub_text in enumerate(sub_cues):
                cum_weight += weights[i]
                if i + 1 == len(sub_cues):
                    cue_end_ms = end_ms
                else:
                    remaining_cues = len(sub_cues) - i - 1
                    prop_end_ms = start_ms + int(round(span_ms * (cum_weight / float(total_weight))))
                    # Guarantee strictly positive duration for current cue and every remaining cue
                    cue_end_ms = max(cursor_ms + 1, min(end_ms - remaining_cues, prop_end_ms))
                blocks.append(
                    f"{cue_num}\n{format_srt_timestamp(cursor_ms / 1000.0)} --> {format_srt_timestamp(cue_end_ms / 1000.0)}\n{sub_text}"
                )
                cue_num += 1
                cursor_ms = cue_end_ms
        else:
            blocks.append(
                f"{cue_num}\n{format_srt_timestamp(start_ms / 1000.0)} --> {format_srt_timestamp(end_ms / 1000.0)}\n{text}"
            )
            cue_num += 1
        prev_end_ms = end_ms

    content = "\n\n".join(blocks) + ("\n" if blocks else "")
    out_path.write_text(content, encoding="utf-8")
    return out_path


def probe_media_streams(
    media_path: Path | str,
    *,
    ffprobe_bin: str | None = None,
) -> dict[str, Any]:
    """Probe container duration and audio/video codec metadata via ffprobe."""
    path = Path(media_path)
    if not path.exists():
        raise MergeError(f"Media file does not exist: {path}")

    ffprobe = ffprobe_bin or shutil.which("ffprobe")
    if not ffprobe:
        raise MergeError("ffprobe is required to inspect media streams but was not found on PATH.")

    cmd = [
        ffprobe,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    try:
        proc = subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
        payload = json.loads(proc.stdout or "{}")
    except subprocess.CalledProcessError as exc:
        err = (exc.stderr or "").strip() or str(exc)
        raise MergeError(f"ffprobe failed on '{path.name}': {err}") from exc
    except Exception as exc:
        raise MergeError(f"Failed to probe media streams for '{path.name}': {exc}") from exc

    streams = payload.get("streams") or []
    fmt = payload.get("format") or {}
    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    sub_streams = [s for s in streams if s.get("codec_type") == "subtitle"]

    primary_v = video_streams[0] if video_streams else None
    primary_a = audio_streams[0] if audio_streams else None

    duration = 0.0
    for candidate in (
        fmt.get("duration"),
        primary_v.get("duration") if primary_v else None,
        primary_a.get("duration") if primary_a else None,
    ):
        try:
            val = float(candidate or 0.0)
            if val > 0.0:
                duration = val
                break
        except (TypeError, ValueError):
            continue

    return {
        "duration": max(0.0, duration),
        "video_codec": str(primary_v.get("codec_name") or "") if primary_v else "",
        "audio_codec": str(primary_a.get("codec_name") or "") if primary_a else "",
        "has_video": bool(video_streams),
        "has_audio": bool(audio_streams),
        "width": int(primary_v.get("width") or 0) if primary_v else 0,
        "height": int(primary_v.get("height") or 0) if primary_v else 0,
        "audio_stream_count": len(audio_streams),
        "subtitle_stream_count": len(sub_streams),
        "streams": streams,
    }


def _decode_segment_pcm(
    audio_path: Path,
    *,
    sample_rate: int,
    ffmpeg_bin: str | None = None,
) -> np.ndarray:
    """Decode a segment audio file into mono signed 16-bit PCM samples at sample_rate.

    Uses a direct wave fast-path when the input is already mono 16-bit WAV at `sample_rate`,
    and falls back to FFmpeg to decode compressed formats or resample mismatched WAV rates.
    """
    if not audio_path.exists():
        raise MergeError(f"Segment audio missing: {audio_path}")

    needs_resample = False
    if audio_path.suffix.lower() == ".wav":
        try:
            with wave.open(str(audio_path), "rb") as wf:
                if (
                    wf.getnchannels() == 1
                    and wf.getsampwidth() == _SAMPLE_WIDTH_BYTES
                    and wf.getframerate() == sample_rate
                ):
                    header_frames = wf.getnframes()
                    if header_frames == 0:
                        return np.zeros(0, dtype=np.int16)
                    raw = wf.readframes(header_frames)
                    if len(raw) == header_frames * _SAMPLE_WIDTH_BYTES:
                        return np.frombuffer(raw, dtype=np.int16).copy()
                else:
                    needs_resample = True
        except Exception:
            pass

    ffmpeg = ffmpeg_bin or shutil.which("ffmpeg")
    if not ffmpeg:
        if needs_resample:
            raise MergeError(
                f"ffmpeg is required to resample '{audio_path.name}' to {sample_rate}Hz "
                "but was not found on PATH."
            )
        raise MergeError("ffmpeg is required to decode segment audio but was not found on PATH.")

    cmd = [
        ffmpeg,
        "-v",
        "error",
        "-i",
        str(audio_path),
        "-f",
        "s16le",
        "-acodec",
        "pcm_s16le",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-",
    ]
    try:
        proc = subprocess.run(cmd, check=True, capture_output=True, timeout=60)
    except subprocess.CalledProcessError as exc:
        stderr = exc.stderr.decode("utf-8", errors="replace").strip()
        raise MergeError(f"Failed to decode segment audio '{audio_path.name}': {stderr}") from exc

    raw = proc.stdout
    usable = len(raw) - (len(raw) % _SAMPLE_WIDTH_BYTES)
    if usable <= 0:
        return np.zeros(0, dtype=np.int16)
    return np.frombuffer(raw[:usable], dtype=np.int16).copy()


def _write_silence(wf: wave.Wave_write, frame_count: int) -> None:
    remaining = max(0, frame_count)
    zero_block = np.zeros(_MAX_SILENCE_CHUNK_FRAMES, dtype=np.int16).tobytes()
    while remaining > 0:
        take = min(remaining, _MAX_SILENCE_CHUNK_FRAMES)
        if take == _MAX_SILENCE_CHUNK_FRAMES:
            wf.writeframes(zero_block)
        else:
            wf.writeframes(np.zeros(take, dtype=np.int16).tobytes())
        remaining -= take


def _truncate_with_fade_out(
    pcm: np.ndarray,
    max_frames: int,
    fade_frames: int,
) -> np.ndarray:
    """Truncate mono int16 PCM to max_frames with a smooth linear fade-out on the tail."""
    if max_frames <= 0 or pcm.size == 0:
        return np.zeros(0, dtype=np.int16)
    trimmed = pcm[:max_frames].astype(np.float32, copy=True)
    fade_len = min(max(0, fade_frames), trimmed.size)
    if fade_len > 0:
        ramp = np.linspace(1.0, 0.0, fade_len, endpoint=True, dtype=np.float32)
        trimmed[-fade_len:] *= ramp
    return np.clip(np.rint(trimmed), -32768, 32767).astype(np.int16)


def build_aligned_dub_track(
    segments: list[DubbedSegment],
    total_duration: float,
    output_wav: Path | str,
    *,
    sample_rate: int = TIMELINE_SAMPLE_RATE,
    ffmpeg_bin: str | None = None,
    cancel_event: threading.Event | None = None,
    overlap_policy: Literal["push", "mix"] = "push",
) -> AlignReport:
    """Assemble timestamped dubbed segments into a sample-accurate mono 16-bit WAV timeline.

    In default ``push`` mode, voices never overlap: each segment begins at
    ``max(seg.start, prev_end + 0.05)``, and if cumulative drift exceeds 2.0s the segment tail
    is truncated with a 150ms linear fade-out to re-sync at the next segment.
    """
    if overlap_policy not in ("push", "mix"):
        raise ValueError(f"Unsupported overlap_policy: {overlap_policy!r}. Use 'push' or 'mix'.")

    out_path = Path(output_wav)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(segments, key=lambda s: (s.start, s.index))
    target_frames = max(0, int(round(max(0.0, float(total_duration)) * sample_rate)))

    if overlap_policy == "push":
        gap_frames = int(round(PUSH_GAP_SECONDS * sample_rate))
        fade_frames = int(round(TRUNCATE_FADE_OUT_SECONDS * sample_rate))
        max_drift_frames = int(round(MAX_CUMULATIVE_DRIFT_SECONDS * sample_rate))
        written_frames = 0
        prev_end_frame: int | None = None
        max_drift_s = 0.0
        pushed_segments = 0
        truncated_segments = 0

        try:
            with wave.open(str(out_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(_SAMPLE_WIDTH_BYTES)
                wf.setframerate(sample_rate)

                for idx, seg in enumerate(ordered):
                    if cancel_event is not None and cancel_event.is_set():
                        raise MergeCancelledError("Timeline assembly cancelled.")
                    seg_pcm = _decode_segment_pcm(
                        Path(seg.audio_path),
                        sample_rate=sample_rate,
                        ffmpeg_bin=ffmpeg_bin,
                    )
                    if seg_pcm.size == 0:
                        continue

                    ideal_start_frame = max(0, int(round(float(seg.start) * sample_rate)))
                    if prev_end_frame is None:
                        placed_start_frame = ideal_start_frame
                    else:
                        placed_start_frame = max(ideal_start_frame, prev_end_frame + gap_frames)

                    start_drift_frames = placed_start_frame - ideal_start_frame
                    if start_drift_frames > 0:
                        pushed_segments += 1
                        start_drift_s = start_drift_frames / float(sample_rate)
                        if start_drift_s > max_drift_s:
                            max_drift_s = start_drift_s

                    if idx + 1 < len(ordered):
                        next_ideal_start_frame = max(
                            0, int(round(float(ordered[idx + 1].start) * sample_rate))
                        )
                        projected_end_frame = placed_start_frame + seg_pcm.size
                        projected_next_drift_frames = (
                            projected_end_frame + gap_frames - next_ideal_start_frame
                        )
                        if (
                            start_drift_frames > max_drift_frames
                            or projected_next_drift_frames > max_drift_frames
                        ):
                            target_end_frame = next_ideal_start_frame - gap_frames
                            keep_frames = target_end_frame - placed_start_frame
                            if keep_frames <= 0:
                                cap_frames = (
                                    next_ideal_start_frame + max_drift_frames - gap_frames
                                ) - placed_start_frame
                                keep_frames = max(min(seg_pcm.size, fade_frames), cap_frames)
                            if 0 < keep_frames < seg_pcm.size:
                                seg_pcm = _truncate_with_fade_out(seg_pcm, keep_frames, fade_frames)
                                truncated_segments += 1

                    if placed_start_frame > written_frames:
                        _write_silence(wf, placed_start_frame - written_frames)
                        written_frames = placed_start_frame

                    for offset in range(0, seg_pcm.size, _CHUNK_FRAMES):
                        chunk = seg_pcm[offset : offset + _CHUNK_FRAMES]
                        wf.writeframes(chunk.tobytes())
                    written_frames += seg_pcm.size
                    prev_end_frame = written_frames

                if target_frames > written_frames:
                    _write_silence(wf, target_frames - written_frames)
        except MergeCancelledError:
            out_path.unlink(missing_ok=True)
            raise

        return AlignReport(
            path=out_path,
            max_drift_s=round(max_drift_s, 3),
            pushed_segments=pushed_segments,
            truncated_segments=truncated_segments,
        )

    # Explicit legacy "mix" overlap-add mode
    pending_tail = np.zeros(0, dtype=np.int32)
    written_frames = 0

    try:
        with wave.open(str(out_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(_SAMPLE_WIDTH_BYTES)
            wf.setframerate(sample_rate)

            for seg in ordered:
                if cancel_event is not None and cancel_event.is_set():
                    raise MergeCancelledError("Timeline assembly cancelled.")
                seg_pcm = _decode_segment_pcm(
                    Path(seg.audio_path),
                    sample_rate=sample_rate,
                    ffmpeg_bin=ffmpeg_bin,
                )
                if seg_pcm.size == 0:
                    continue

                start_frame = max(0, int(round(float(seg.start) * sample_rate)))

                if start_frame > written_frames:
                    gap_needed = start_frame - written_frames
                    if pending_tail.size > 0:
                        flush_count = min(gap_needed, pending_tail.size)
                        clipped = np.clip(pending_tail[:flush_count], -32768, 32767).astype(np.int16)
                        wf.writeframes(clipped.tobytes())
                        pending_tail = pending_tail[flush_count:]
                        written_frames += flush_count
                        gap_needed -= flush_count
                    if gap_needed > 0:
                        _write_silence(wf, gap_needed)
                        written_frames += gap_needed

                offset = max(0, start_frame - written_frames)
                if offset > 0 and pending_tail.size > offset:
                    flush_prefix = np.clip(pending_tail[:offset], -32768, 32767).astype(np.int16)
                    wf.writeframes(flush_prefix.tobytes())
                    pending_tail = pending_tail[offset:]
                    written_frames += offset

                seg_i32 = seg_pcm.astype(np.int32)
                needed_len = max(pending_tail.size, seg_i32.size)
                if needed_len > pending_tail.size:
                    expanded = np.zeros(needed_len, dtype=np.int32)
                    if pending_tail.size > 0:
                        expanded[: pending_tail.size] = pending_tail
                    pending_tail = expanded
                pending_tail[: seg_i32.size] += seg_i32

            while pending_tail.size > 0:
                take = min(pending_tail.size, _CHUNK_FRAMES)
                clipped = np.clip(pending_tail[:take], -32768, 32767).astype(np.int16)
                wf.writeframes(clipped.tobytes())
                pending_tail = pending_tail[take:]
                written_frames += take

            if target_frames > written_frames:
                _write_silence(wf, target_frames - written_frames)
    except MergeCancelledError:
        out_path.unlink(missing_ok=True)
        raise

    return AlignReport(
        path=out_path,
        max_drift_s=0.0,
        pushed_segments=0,
        truncated_segments=0,
    )


def _run_ffmpeg_atomic(
    cmd_prefix: list[str],
    output_path: Path,
    *,
    cancel_event: threading.Event | None = None,
    timeout: float = 1800.0,
) -> Path:
    tid = threading.get_ident()
    tmp_path = output_path.with_name(f".{output_path.stem}.{tid}.tmp{output_path.suffix}")
    stderr_path = output_path.with_name(f".{output_path.stem}.{tid}.ffmpeg.log")
    tmp_path.unlink(missing_ok=True)
    stderr_path.unlink(missing_ok=True)
    cmd = [*cmd_prefix, str(tmp_path)]
    proc: subprocess.Popen[bytes] | None = None
    try:
        if cancel_event is not None and cancel_event.is_set():
            raise MergeCancelledError("FFmpeg operation cancelled before start.")

        # Redirect stderr to a temp file rather than PIPE to avoid Windows 64KB buffer deadlocks
        with stderr_path.open("wb") as err_fh:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=err_fh,
            )
            deadline = time.monotonic() + timeout
            while proc.poll() is None:
                if cancel_event is not None and cancel_event.is_set():
                    proc.terminate()
                    try:
                        proc.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    raise MergeCancelledError("FFmpeg operation cancelled by user.")
                if time.monotonic() >= deadline:
                    proc.kill()
                    raise MergeError(f"FFmpeg timed out after {int(timeout)}s.")
                time.sleep(0.15)

        stderr = stderr_path.read_text(encoding="utf-8", errors="replace").strip() if stderr_path.exists() else ""
        if proc.returncode != 0:
            tail = stderr[-600:] if len(stderr) > 600 else stderr
            raise MergeError(f"FFmpeg failed ({proc.returncode}): {tail}")
        if not tmp_path.exists() or tmp_path.stat().st_size == 0:
            raise MergeError("FFmpeg finished without writing any output bytes.")
        tmp_path.replace(output_path)
        return output_path
    except (MergeError, MergeCancelledError):
        tmp_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        if proc is not None and proc.poll() is None:
            proc.kill()
        tmp_path.unlink(missing_ok=True)
        raise MergeError(f"FFmpeg execution failed: {exc}") from exc
    finally:
        stderr_path.unlink(missing_ok=True)


def remux_video_container(
    source_video_path: Path | str,
    output_path: Path | str,
    *,
    output_format: OutputFormat,
    ffmpeg_bin: str | None = None,
    cancel_event: threading.Event | None = None,
) -> Path:
    """Ensure a VIDEO_ONLY export truly matches the requested container format."""
    src = Path(source_video_path)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix.lower() == f".{output_format.value}":
        tmp = out.with_name(f".{out.stem}.{threading.get_ident()}.tmp{out.suffix}")
        shutil.move(str(src), str(tmp))
        tmp.replace(out)
        return out

    ffmpeg = ffmpeg_bin or shutil.which("ffmpeg")
    if not ffmpeg:
        raise MergeError("ffmpeg is required to remux video container but was not found on PATH.")

    info = probe_media_streams(src)
    vcodec = info["video_codec"].lower()
    cmd = [ffmpeg, "-y", "-i", str(src)]
    if output_format == OutputFormat.MKV:
        cmd.extend(["-c", "copy"])
    elif output_format == OutputFormat.MP4:
        if vcodec in _MP4_COMPATIBLE_VCODECS:
            cmd.extend(["-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart"])
        else:
            cmd.extend(
                [
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
                ]
            )
    elif output_format == OutputFormat.WEBM:
        if vcodec in _WEBM_COMPATIBLE_VCODECS:
            cmd.extend(["-c:v", "copy", "-c:a", "libopus", "-b:a", "160k"])
        else:
            cmd.extend(["-c:v", "libvpx-vp9", "-crf", "30", "-b:v", "0", "-c:a", "libopus", "-b:a", "160k"])
    else:
        raise MergeError(f"Unsupported video container: {output_format.value}")

    return _run_ffmpeg_atomic(cmd, out, cancel_event=cancel_event)


def export_dubbed_audio(
    dub_wav_path: Path | str,
    output_path: Path | str,
    *,
    output_format: OutputFormat,
    ffmpeg_bin: str | None = None,
    cancel_event: threading.Event | None = None,
) -> Path:
    """Encode the assembled Arabic dubbing WAV timeline into MP3, M4A, OPUS, or WAV with loudnorm."""
    src = Path(dub_wav_path)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not src.exists():
        raise MergeError(f"Aligned dub WAV not found: {src}")

    ffmpeg = ffmpeg_bin or shutil.which("ffmpeg")
    if output_format == OutputFormat.WAV and not ffmpeg:
        if src.resolve() == out.resolve():
            return out
        try:
            tmp = out.with_name(f".{out.stem}.{threading.get_ident()}.tmp{out.suffix}")
            shutil.copy2(src, tmp)
            tmp.replace(out)
            return out
        except Exception as exc:
            raise MergeError(f"Failed to copy WAV export: {exc}") from exc

    if not ffmpeg:
        raise MergeError("ffmpeg is required to export dubbed audio but was not found on PATH.")

    cmd = [ffmpeg, "-y", "-i", str(src)]
    if output_format == OutputFormat.MP3:
        cmd.extend(
            ["-af", f"{DUB_LOUDNORM_FILTER},aresample=48000", "-codec:a", "libmp3lame", "-qscale:a", "2"]
        )
    elif output_format == OutputFormat.M4A:
        cmd.extend(
            [
                "-af", f"{DUB_LOUDNORM_FILTER},aresample=48000",
                "-codec:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
            ]
        )
    elif output_format == OutputFormat.OPUS:
        cmd.extend(
            ["-af", f"{DUB_LOUDNORM_FILTER},aresample=48000", "-codec:a", "libopus", "-b:a", "160k"]
        )
    elif output_format == OutputFormat.WAV:
        cmd.extend(
            [
                "-af", f"{DUB_LOUDNORM_FILTER},aresample={TIMELINE_SAMPLE_RATE}",
                "-codec:a", "pcm_s16le",
            ]
        )
    else:
        raise MergeError(f"Unsupported audio export format: {output_format.value}")

    return _run_ffmpeg_atomic(cmd, out, cancel_event=cancel_event)


def merge_video_and_dub(
    *,
    source_video_path: Path | str,
    dub_wav_path: Path | str,
    output_path: Path | str,
    output_format: OutputFormat,
    audio_mix_mode: AudioMixMode = AudioMixMode.VOICEOVER_DUCK,
    duck_volume_pct: int = 12,
    srt_path: Path | str | None = None,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    cancel_event: threading.Event | None = None,
) -> Path:
    """Mux source video, time-aligned Arabic dub WAV, and optional SRT into MP4/MKV/WEBM."""
    src_video = Path(source_video_path)
    dub_wav = Path(dub_wav_path)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    if not src_video.exists():
        raise MergeError(f"Source video file not found: {src_video}")
    if not dub_wav.exists():
        raise MergeError(f"Aligned dub WAV not found: {dub_wav}")

    ffmpeg = ffmpeg_bin or shutil.which("ffmpeg")
    if not ffmpeg:
        raise MergeError("ffmpeg is required to merge video and dubbing but was not found on PATH.")

    info = probe_media_streams(src_video, ffprobe_bin=ffprobe_bin)
    if not info["has_video"]:
        raise MergeError(f"Source file '{src_video.name}' does not contain a video stream.")

    video_codec = info["video_codec"].lower()
    has_orig_audio = bool(info["has_audio"])
    clamped_duck = max(0, min(100, int(duck_volume_pct)))
    embed_srt = (
        srt_path is not None
        and Path(srt_path).exists()
        and Path(srt_path).stat().st_size > 0
        and output_format in (OutputFormat.MP4, OutputFormat.MKV)
    )

    cmd: list[str] = [ffmpeg, "-y", "-i", str(src_video), "-i", str(dub_wav)]
    if embed_srt:
        cmd.extend(["-i", str(Path(srt_path))])  # type: ignore[arg-type]

    effective_mode = audio_mix_mode
    if effective_mode == AudioMixMode.DUAL_TRACK and (not has_orig_audio or output_format == OutputFormat.WEBM):
        effective_mode = AudioMixMode.REPLACE
    if effective_mode == AudioMixMode.VOICEOVER_DUCK and (not has_orig_audio or clamped_duck == 0):
        effective_mode = AudioMixMode.REPLACE

    audio_codec_args = (
        ["-c:a", "libopus", "-b:a", "160k"]
        if output_format == OutputFormat.WEBM
        else ["-c:a", "aac", "-b:a", "192k"]
    )
    arabic_audio_meta = ["-metadata:s:a:0", "language=ara", "-metadata:s:a:0", "title=Arabic Dub"]

    if effective_mode == AudioMixMode.VOICEOVER_DUCK:
        duck_gain = clamped_duck / 100.0
        filter_expr = (
            f"[0:a:0]volume={duck_gain:.3f}[orig];"
            f"[1:a:0]{DUB_LOUDNORM_FILTER},aresample=48000,volume=1.0[dub];"
            "[orig][dub]amix=inputs=2:duration=longest:dropout_transition=2:normalize=0,"
            "alimiter=limit=0.98:attack=5:release=50[aout]"
        )
        cmd.extend(["-filter_complex", filter_expr, "-map", "0:v:0", "-map", "[aout]"])
    elif effective_mode == AudioMixMode.DUAL_TRACK:
        filter_expr = f"[1:a:0]{DUB_LOUDNORM_FILTER},aresample=48000[dub]"
        cmd.extend(
            [
                "-filter_complex", filter_expr,
                "-map", "0:v:0", "-map", "[dub]", "-map", "0:a:0",
                "-disposition:a:0", "default",
                "-disposition:a:1", "0",
                "-metadata:s:a:1", "language=eng",
                "-metadata:s:a:1", "title=Original English",
            ]
        )
    else:
        filter_expr = f"[1:a:0]{DUB_LOUDNORM_FILTER},aresample=48000[dub]"
        cmd.extend(["-filter_complex", filter_expr, "-map", "0:v:0", "-map", "[dub]"])

    cmd.extend([*audio_codec_args, *arabic_audio_meta])

    if output_format == OutputFormat.MKV:
        v_mode = "copy"
        cmd.extend(["-c:v", "copy"])
    elif output_format == OutputFormat.MP4:
        if video_codec in _MP4_COMPATIBLE_VCODECS:
            v_mode = "copy"
            cmd.extend(["-c:v", "copy"])
        else:
            v_mode = "reencode:libx264"
            cmd.extend(["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"])
    elif output_format == OutputFormat.WEBM:
        if video_codec in _WEBM_COMPATIBLE_VCODECS:
            v_mode = "copy"
            cmd.extend(["-c:v", "copy"])
        else:
            v_mode = "reencode:vp9"
            cmd.extend(["-c:v", "libvpx-vp9", "-crf", "30", "-b:v", "0"])
    else:
        raise MergeError(f"Unsupported video merge container: {output_format.value}")

    if embed_srt:
        sub_codec = "srt" if output_format == OutputFormat.MKV else "mov_text"
        cmd.extend(
            [
                "-map", "2:s:0", "-c:s", sub_codec,
                "-metadata:s:s:0", "language=ara",
                "-metadata:s:s:0", "title=Arabic",
            ]
        )

    if output_format == OutputFormat.MP4:
        cmd.extend(["-movflags", "+faststart"])

    source_duration = float(info.get("duration") or 0.0)
    if source_duration > 0.0:
        cmd.extend(["-t", f"{source_duration:.3f}"])

    started_at = time.monotonic()
    log_event(
        "merger",
        f"Starting FFmpeg merge into {out.name}",
        extra={"video_codec": video_codec, "video_mode": v_mode, "mix": effective_mode.value, "srt": embed_srt},
    )
    try:
        result = _run_ffmpeg_atomic(cmd, out, cancel_event=cancel_event)
        elapsed = round(time.monotonic() - started_at, 2)
        log_event(
            "merger",
            f"Finished FFmpeg merge into {out.name}",
            extra={"elapsed_s": elapsed, "video_mode": v_mode},
        )
        log_json(
            "merger",
            "merge_completed",
            output_ext=out.suffix.lower(),
            video_codec=video_codec,
            video_mode=v_mode,
            mix=effective_mode.value,
            srt=embed_srt,
            elapsed_s=elapsed,
        )
        return result
    except MergeError as exc:
        log_issue("merger", str(exc), exc=exc, context={"output": out.name, "video_mode": v_mode})
        raise
