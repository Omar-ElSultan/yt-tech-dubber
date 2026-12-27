"""Single-pass PCM tempo fitting and strict audio duration probing."""

from __future__ import annotations

import shutil
import subprocess
import wave
from pathlib import Path

from src.media.merger import MergeError
from src.pipeline.segment_store import atomic_write_bytes, encode_pcm_wav_bytes

_PCM_SAMPLE_WIDTH = 2
_PCM_CHANNELS = 1
DEFAULT_MAX_SPEEDUP = 1.25
_NOOP_TEMPO_EPSILON = 0.005


def build_atempo_filter(tempo: float) -> str:
    """Build an FFmpeg atempo filter chain supporting arbitrary positive tempo ratios.

    FFmpeg's ``atempo`` filter accepts values in ``[0.5, 2.0]`` per stage; ratios outside
    that range are factored into chained ``atempo`` stages.
    """
    value = float(tempo)
    if value <= 0.0:
        raise ValueError(f"Tempo must be strictly positive, got {tempo!r}.")

    factors: list[float] = []
    remaining = value
    while remaining > 2.0:
        factors.append(2.0)
        remaining /= 2.0
    while remaining < 0.5:
        factors.append(0.5)
        remaining /= 0.5
    if not factors or abs(remaining - 1.0) > 1e-4:
        factors.append(remaining)

    parts = [
        f"atempo={f:.1f}" if f in (0.5, 2.0) else f"atempo={f:.4f}"
        for f in factors
    ]
    return ",".join(parts)


def compute_combined_tempo(
    actual_s: float,
    *,
    target_s: float,
    user_rate_pct: int,
    max_speedup: float = DEFAULT_MAX_SPEEDUP,
) -> float:
    """Compute a single-pass tempo combining user speech rate and bounded window-fit speedup.

    Equivalent to applying the user's speech rate ``(1 + user_rate_pct / 100)`` followed by
    speeding up by ``min(max_speedup, needed_ratio)`` if the rate-adjusted audio still exceeds
    ``target_s``, collapsed into a single ``atempo`` pass.
    """
    user_factor = 1.0 + (int(user_rate_pct) / 100.0)
    if user_factor <= 0.0:
        raise ValueError(f"user_rate_pct produces non-positive tempo factor: {user_rate_pct}")
    capped_max_speedup = max(1.0, float(max_speedup))
    if actual_s <= 0.0 or target_s <= 0.0:
        return user_factor
    duration_after_user = actual_s / user_factor
    needed_ratio = max(1.0, duration_after_user / target_s)
    return user_factor * min(capped_max_speedup, needed_ratio)


def fit_pcm_to_window(
    pcm: bytes,
    sample_rate: int,
    *,
    target_s: float,
    user_rate_pct: int,
    max_speedup: float = DEFAULT_MAX_SPEEDUP,
    ffmpeg_bin: str | None = None,
) -> tuple[bytes, float]:
    """Apply user speech rate and bounded window-fit speedup to raw mono 16-bit PCM in one pass.

    Returns ``(fitted_pcm_bytes, duration_s)`` without any intermediate lossy encoding.
    """
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate!r}.")

    usable_in = len(pcm) - (len(pcm) % _PCM_SAMPLE_WIDTH)
    if usable_in <= 0:
        return b"", 0.0
    clean_pcm = pcm[:usable_in]
    actual_s = (usable_in // _PCM_SAMPLE_WIDTH) / float(sample_rate)

    tempo = compute_combined_tempo(
        actual_s,
        target_s=target_s,
        user_rate_pct=user_rate_pct,
        max_speedup=max_speedup,
    )
    if abs(tempo - 1.0) < _NOOP_TEMPO_EPSILON:
        return clean_pcm, round(actual_s, 3)

    ffmpeg = ffmpeg_bin or shutil.which("ffmpeg")
    if not ffmpeg:
        return clean_pcm, round(actual_s, 3)

    atempo_chain = build_atempo_filter(tempo)
    cmd = [
        ffmpeg,
        "-v",
        "error",
        "-f",
        "s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        str(_PCM_CHANNELS),
        "-i",
        "pipe:0",
        "-filter:a",
        atempo_chain,
        "-f",
        "s16le",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        str(_PCM_CHANNELS),
        "pipe:1",
    ]
    try:
        proc = subprocess.run(
            cmd,
            input=clean_pcm,
            check=True,
            capture_output=True,
            timeout=60,
        )
    except subprocess.CalledProcessError as exc:
        stderr = exc.stderr.decode("utf-8", errors="replace").strip()
        raise MergeError(f"FFmpeg atempo failed (tempo={tempo:.4f}): {stderr}") from exc
    except Exception as exc:
        raise MergeError(f"FFmpeg atempo execution failed: {exc}") from exc

    raw_out = proc.stdout
    usable_out = len(raw_out) - (len(raw_out) % _PCM_SAMPLE_WIDTH)
    if usable_out <= 0:
        raise MergeError(f"FFmpeg atempo produced empty PCM output (tempo={tempo:.4f}).")
    fitted_pcm = raw_out[:usable_out]
    duration_s = round((usable_out // _PCM_SAMPLE_WIDTH) / float(sample_rate), 3)
    return fitted_pcm, duration_s


def probe_audio_duration(
    audio_path: Path | str,
    *,
    ffprobe_bin: str | None = None,
) -> float:
    """Return audio duration in seconds from WAV header or ffprobe; raises MergeError otherwise."""
    path = Path(audio_path)
    if not path.exists() or not path.is_file():
        raise MergeError(f"Audio file does not exist: {path}")

    if path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path), "rb") as wf:
                frames = wf.getnframes()
                rate = wf.getframerate()
                if frames > 0 and rate > 0:
                    return round(frames / float(rate), 3)
        except Exception:
            pass

    ffprobe = ffprobe_bin or shutil.which("ffprobe")
    if ffprobe:
        try:
            proc = subprocess.run(
                [
                    ffprobe,
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    str(path),
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
            )
            val = float((proc.stdout or "").strip())
            if val > 0.0:
                return round(val, 3)
        except Exception as exc:
            raise MergeError(
                f"Failed to probe audio duration for '{path.name}' via ffprobe: {exc}"
            ) from exc

    raise MergeError(
        f"Cannot determine audio duration for '{path.name}': "
        "neither a valid WAV header nor a working ffprobe binary is available."
    )


def fit_audio_to_window(
    audio_path: Path | str,
    target_duration: float,
    *,
    max_speedup: float = DEFAULT_MAX_SPEEDUP,
    tolerance_ratio: float = 1.06,
    user_rate_pct: int = 0,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
) -> float:
    """Time-stretch an on-disk audio file in a single atempo pass when exceeding target_duration."""
    path = Path(audio_path)
    actual_duration = probe_audio_duration(path, ffprobe_bin=ffprobe_bin)
    if actual_duration <= 0.0 or target_duration <= 0.0:
        return actual_duration

    if user_rate_pct == 0 and actual_duration <= target_duration * tolerance_ratio:
        return actual_duration

    ffmpeg = ffmpeg_bin or shutil.which("ffmpeg")
    if not ffmpeg:
        return actual_duration

    # Fast lossless PCM path for mono 16-bit WAV files
    if path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path), "rb") as wf:
                if wf.getnchannels() == _PCM_CHANNELS and wf.getsampwidth() == _PCM_SAMPLE_WIDTH:
                    sample_rate = wf.getframerate()
                    pcm = wf.readframes(wf.getnframes())
                else:
                    sample_rate = 0
                    pcm = b""
            if sample_rate > 0 and pcm:
                fitted_pcm, fitted_dur = fit_pcm_to_window(
                    pcm,
                    sample_rate,
                    target_s=target_duration,
                    user_rate_pct=user_rate_pct,
                    max_speedup=max_speedup,
                    ffmpeg_bin=ffmpeg,
                )
                if fitted_pcm != pcm:
                    atomic_write_bytes(path, encode_pcm_wav_bytes(fitted_pcm, sample_rate))
                return fitted_dur
        except Exception:
            return actual_duration

    tempo = compute_combined_tempo(
        actual_duration,
        target_s=target_duration,
        user_rate_pct=user_rate_pct,
        max_speedup=max_speedup,
    )
    if abs(tempo - 1.0) < _NOOP_TEMPO_EPSILON:
        return actual_duration

    tmp_path = path.with_name(f"{path.stem}.fit{path.suffix}")
    try:
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(path),
            "-filter:a",
            build_atempo_filter(tempo),
        ]
        if path.suffix.lower() == ".mp3":
            cmd.extend(["-codec:a", "libmp3lame", "-qscale:a", "2"])
        cmd.append(str(tmp_path))
        subprocess.run(
            cmd,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=30,
        )
        tmp_path.replace(path)
        return probe_audio_duration(path, ffprobe_bin=ffprobe_bin)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        return actual_duration
