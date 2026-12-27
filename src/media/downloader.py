"""YouTube format probing and multi-quality video downloading via yt-dlp."""

from __future__ import annotations

import shutil
import threading
import time
from pathlib import Path
from typing import Any, Callable

from src.infra.diagnostics import log_event, log_issue, log_json
from src.domain.models import OutputFormat, VideoFormatOption, VideoProbeInfo
from src.media.transcript import extract_video_id

_QUALITY_LABELS: dict[int, str] = {
    2160: "2160p (4K)",
    1440: "1440p (2K)",
    1080: "1080p (Full HD)",
    720: "720p (HD)",
    480: "480p",
    360: "360p",
    240: "240p",
    144: "144p",
}


class DownloadError(RuntimeError):
    """Raised when probing or downloading a Source Video fails."""


class DownloadCancelledError(DownloadError):
    """Raised when a user cancels an active download."""


def _default_ytdlp_factory(options: dict[str, Any]) -> Any:
    import yt_dlp

    return yt_dlp.YoutubeDL(options)


def _format_height_label(height: int, fps: int | None) -> str:
    base = _QUALITY_LABELS.get(height, f"{height}p")
    if fps and fps >= 50:
        return f"{base} {fps}fps"
    return base


def _estimate_size_bytes(fmt: dict[str, Any], duration: float) -> int | None:
    for key in ("filesize", "filesize_approx"):
        val = fmt.get(key)
        if isinstance(val, (int, float)) and val > 0:
            return int(val)
    tbr = fmt.get("tbr")
    if isinstance(tbr, (int, float)) and tbr > 0 and duration > 0:
        return int((tbr * 1000.0 / 8.0) * duration)
    return None


def _has_english_captions(info: dict[str, Any]) -> bool:
    for field in ("subtitles", "automatic_captions"):
        tracks = info.get(field)
        if isinstance(tracks, dict):
            for lang in tracks:
                norm = str(lang).lower()
                if norm == "en" or norm.startswith("en-"):
                    return True
    return False


def build_format_selector(
    quality_height: int,
    output_format: OutputFormat,
    *,
    audio_needed: bool = True,
) -> str:
    """Build a yt-dlp format selector that strictly honors requested height (never silently downgrades)."""
    h = max(144, int(quality_height))
    # Never constrain ext inside the primary height filter so 2160p/1440p VP9/AV1 WebM
    # isn't silently downgraded to 1080p MP4; container preference uses format_sort instead.
    _ = output_format
    if not audio_needed:
        return f"bestvideo[height<={h}]/best[height<={h}]"
    return f"bestvideo[height<={h}]+bestaudio/best[height<={h}]"


def _build_format_sort(quality_height: int, output_format: OutputFormat) -> list[str]:
    h = max(144, int(quality_height))
    if output_format == OutputFormat.WEBM:
        return [f"res:{h}", "fps", "ext:webm:opus", "tbr"]
    if output_format == OutputFormat.MP4:
        # Keep res:{h} first so 4K/2K aren't downgraded; prefer native H.264 MP4 so FFmpeg
        # can stream-copy (-c:v copy) instead of slow CPU re-encoding.
        return [f"res:{h}", "ext:mp4:m4a", "vcodec:h264", "fps", "tbr"]
    return [f"res:{h}", "fps", "tbr"]


def _pick_best_audio_size(formats: list[dict[str, Any]], duration: float) -> int:
    audio_candidates: list[dict[str, Any]] = [
        f
        for f in formats
        if f.get("acodec") not in (None, "none") and f.get("vcodec") in (None, "none")
    ]
    if not audio_candidates:
        return 0
    best = max(audio_candidates, key=lambda f: float(f.get("abr") or f.get("tbr") or 0.0))
    return _estimate_size_bytes(best, duration) or 0


def _score_video_format(fmt: dict[str, Any]) -> tuple[int, int, float, int]:
    fps = int(fmt.get("fps") or 0)
    ext = str(fmt.get("ext") or "").lower()
    prefer_mp4 = 1 if ext == "mp4" else 0
    tbr = float(fmt.get("tbr") or 0.0)
    has_audio = 1 if fmt.get("acodec") not in (None, "none") else 0
    # Rank fps above container preference so 60fps streams are never hidden behind 30fps MP4
    return (fps, prefer_mp4, tbr, has_audio)


def probe_video_formats(
    url: str,
    *,
    ytdlp_factory: Callable[[dict[str, Any]], Any] | None = None,
) -> VideoProbeInfo:
    """Inspect a YouTube Source Video and return metadata plus deduplicated resolution tiers."""
    video_id = extract_video_id(url)
    canonical_url = f"https://www.youtube.com/watch?v={video_id}"
    factory = ytdlp_factory or _default_ytdlp_factory
    opts = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "skip_download": True,
    }
    try:
        with factory(opts) as ydl:
            info = ydl.extract_info(canonical_url, download=False)
    except DownloadError:
        raise
    except Exception as exc:
        raise DownloadError(f"Failed to probe YouTube video '{video_id}': {exc}") from exc

    if not isinstance(info, dict):
        raise DownloadError(f"yt-dlp returned invalid metadata for '{video_id}'.")

    duration = float(info.get("duration") or 0.0)
    formats = [f for f in (info.get("formats") or []) if isinstance(f, dict)]
    best_audio_size = _pick_best_audio_size(formats, duration)

    by_height: dict[int, dict[str, Any]] = {}
    for fmt in formats:
        vcodec = fmt.get("vcodec")
        if vcodec in (None, "none"):
            continue
        raw_height = fmt.get("height")
        if not isinstance(raw_height, (int, float)):
            continue
        height = int(raw_height)
        if height < 144:
            continue
        existing = by_height.get(height)
        if existing is None or _score_video_format(fmt) > _score_video_format(existing):
            by_height[height] = fmt

    qualities: list[VideoFormatOption] = []
    for height in sorted(by_height.keys(), reverse=True):
        fmt = by_height[height]
        fps_raw = fmt.get("fps")
        fps = int(round(fps_raw)) if isinstance(fps_raw, (int, float)) and fps_raw > 0 else None
        ext = str(fmt.get("ext") or "mp4").lower()
        target_fmt = OutputFormat.WEBM if ext == "webm" else OutputFormat.MP4
        vcodec = str(fmt.get("vcodec") or "unknown")
        v_size = _estimate_size_bytes(fmt, duration)
        has_embedded_audio = fmt.get("acodec") not in (None, "none")
        total_size = (
            v_size
            if v_size is not None and has_embedded_audio
            else (v_size + best_audio_size if v_size is not None else None)
        )
        qualities.append(
            VideoFormatOption(
                height=height,
                label=_format_height_label(height, fps),
                fps=fps,
                ext=ext,
                vcodec=vcodec,
                filesize_approx=total_size,
                format_selector=build_format_selector(height, target_fmt),
            )
        )

    title = str(info.get("title") or "").strip() or video_id
    channel = str(info.get("uploader") or info.get("channel") or "").strip()
    thumbnail_url = str(info.get("thumbnail") or "").strip()
    return VideoProbeInfo(
        video_id=video_id,
        title=title,
        channel=channel,
        duration=max(0.0, duration),
        thumbnail_url=thumbnail_url,
        qualities=tuple(qualities),
        has_english_captions=_has_english_captions(info),
    )


def _format_bytes_rate(speed: float | None) -> str:
    if not speed or speed <= 0:
        return ""
    if speed >= 1024 * 1024:
        return f"{speed / (1024 * 1024):.1f} MB/s"
    return f"{speed / 1024:.0f} KB/s"


def _format_eta(eta: float | int | None) -> str:
    if eta is None or eta < 0:
        return ""
    secs = int(eta)
    m, s = divmod(secs, 60)
    return f"{m}:{s:02d}"


def _locate_downloaded_file(
    dest_dir: Path,
    info: dict[str, Any] | None,
    *,
    prefix: str = "source",
) -> Path | None:
    if isinstance(info, dict):
        requested = info.get("requested_downloads")
        if isinstance(requested, list):
            for item in requested:
                if isinstance(item, dict) and item.get("filepath"):
                    candidate = Path(str(item["filepath"]))
                    if candidate.exists() and candidate.stat().st_size > 0:
                        return candidate
        filepath = info.get("filepath") or info.get("_filename")
        if filepath:
            candidate = Path(str(filepath))
            if candidate.exists() and candidate.stat().st_size > 0:
                return candidate

    candidates = [
        p
        for p in dest_dir.glob(f"{prefix}.*")
        if p.is_file() and not p.name.endswith(".part") and not p.name.endswith(".ytdl") and p.stat().st_size > 0
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_size)


def download_source_video(
    url: str,
    *,
    quality_height: int,
    output_format: OutputFormat,
    dest_dir: Path,
    on_progress: Callable[[float, str], None] | None = None,
    cancel_event: threading.Event | None = None,
    ytdlp_factory: Callable[[dict[str, Any]], Any] | None = None,
    ffmpeg_bin: str | None = None,
    audio_needed: bool = True,
) -> Path:
    """Download the requested quality tier for a Source Video into dest_dir."""
    video_id = extract_video_id(url)
    canonical_url = f"https://www.youtube.com/watch?v={video_id}"
    target_dir = Path(dest_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    started_at = time.monotonic()

    if cancel_event is not None and cancel_event.is_set():
        raise DownloadCancelledError("Download cancelled before start.")

    merge_container = (
        "mkv"
        if output_format == OutputFormat.MKV
        else ("webm" if output_format == OutputFormat.WEBM else "mp4")
    )

    progress_lock = threading.Lock()
    progress_state = {"max_fraction": 0.0, "stream_idx": 0}

    def _progress_hook(data: dict[str, Any]) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise DownloadCancelledError("Download cancelled by user.")
        if on_progress is None:
            return
        status = data.get("status")
        if status == "downloading":
            total = data.get("total_bytes") or data.get("total_bytes_estimate") or 0
            downloaded = data.get("downloaded_bytes") or 0
            raw_frac = min(0.99, max(0.0, float(downloaded) / float(total))) if total > 0 else 0.0
            with progress_lock:
                # Keep progress monotonic across separate video/audio streams (85% video, 15% audio)
                if not audio_needed:
                    scaled = raw_frac * 0.98
                elif progress_state["stream_idx"] == 0:
                    scaled = raw_frac * 0.85
                else:
                    scaled = 0.85 + (raw_frac * 0.14)
                progress_state["max_fraction"] = max(progress_state["max_fraction"], scaled)
                frac = progress_state["max_fraction"]
            parts = [f"تحميل الفيديو {int(frac * 100)}%"]
            speed_str = _format_bytes_rate(data.get("speed"))
            eta_str = _format_eta(data.get("eta"))
            if speed_str:
                parts.append(speed_str)
            if eta_str:
                parts.append(f"ETA {eta_str}")
            on_progress(frac, " - ".join(parts))
        elif status == "finished":
            with progress_lock:
                progress_state["stream_idx"] += 1
                progress_state["max_fraction"] = max(
                    progress_state["max_fraction"],
                    0.98 if not audio_needed else (0.85 if progress_state["stream_idx"] == 1 else 0.99),
                )
                frac = progress_state["max_fraction"]
            on_progress(
                frac,
                "اكتمل تنزيل مسار الفيديو" if not audio_needed else "جاري دمج مسارات المصدر",
            )

    opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "format": build_format_selector(quality_height, output_format, audio_needed=audio_needed),
        "format_sort": _build_format_sort(quality_height, output_format),
        "outtmpl": str(target_dir / "source.%(ext)s"),
        "merge_output_format": merge_container,
        "concurrent_fragment_downloads": 8,
        "http_chunk_size": 10 * 1024 * 1024,
        "retries": 5,
        "fragment_retries": 5,
        "socket_timeout": 20,
        "progress_hooks": [_progress_hook],
    }
    resolved_ffmpeg = shutil.which(ffmpeg_bin) if ffmpeg_bin else shutil.which("ffmpeg")
    if resolved_ffmpeg:
        opts["ffmpeg_location"] = str(Path(resolved_ffmpeg).resolve().parent)

    log_event(
        "downloader",
        f"Starting download for {video_id}",
        extra={"height": quality_height, "format": output_format.value, "audio_needed": audio_needed},
    )
    factory = ytdlp_factory or _default_ytdlp_factory
    try:
        with factory(opts) as ydl:
            info = ydl.extract_info(canonical_url, download=True)
    except DownloadCancelledError:
        log_event("downloader", f"Download cancelled for {video_id}", level="WARNING")
        raise
    except Exception as exc:
        if cancel_event is not None and cancel_event.is_set():
            raise DownloadCancelledError("Download cancelled by user.") from exc
        err = DownloadError(f"Failed to download video '{video_id}': {exc}")
        log_issue("downloader", str(err), exc=exc, context={"video_id": video_id, "height": quality_height})
        raise err from exc

    downloaded_path = _locate_downloaded_file(target_dir, info if isinstance(info, dict) else None)
    if downloaded_path is None:
        err = DownloadError(f"Download completed for '{video_id}', but no output file was found.")
        log_issue("downloader", str(err), context={"video_id": video_id})
        raise err

    elapsed = round(time.monotonic() - started_at, 2)
    size_bytes = downloaded_path.stat().st_size
    log_event(
        "downloader",
        f"Finished download for {video_id}",
        extra={"elapsed_s": elapsed, "size_bytes": size_bytes, "file": downloaded_path.name},
    )
    log_json(
        "downloader",
        "video_downloaded",
        video_id=video_id,
        height=quality_height,
        format=output_format.value,
        elapsed_s=elapsed,
        size_bytes=size_bytes,
    )
    if on_progress is not None:
        on_progress(1.0, "اكتمل تحميل الفيديو الأصلي")
    return downloaded_path


def download_audio_for_transcription(
    url: str,
    *,
    dest_dir: Path,
    max_bitrate_kbps: int = 64,
    on_progress: Callable[[float, str], None] | None = None,
    cancel_event: threading.Event | None = None,
    ytdlp_factory: Callable[[dict[str, Any]], Any] | None = None,
    ffmpeg_bin: str | None = None,
) -> Path:
    """Download compact audio-only track (bestaudio, <=64kbps opus) for Gemini transcription."""
    video_id = extract_video_id(url)
    canonical_url = f"https://www.youtube.com/watch?v={video_id}"
    target_dir = Path(dest_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    kbps = max(24, int(max_bitrate_kbps))
    started_at = time.monotonic()

    if cancel_event is not None and cancel_event.is_set():
        raise DownloadCancelledError("Audio download cancelled before start.")

    def _progress_hook(data: dict[str, Any]) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise DownloadCancelledError("Audio download cancelled by user.")
        if on_progress is None:
            return
        status = data.get("status")
        if status == "downloading":
            total = data.get("total_bytes") or data.get("total_bytes_estimate") or 0
            downloaded = data.get("downloaded_bytes") or 0
            frac = min(0.95, max(0.0, float(downloaded) / float(total))) if total > 0 else 0.0
            on_progress(frac, f"تحميل الصوت للتفريغ {int(frac * 100)}%")
        elif status == "finished":
            on_progress(0.98, "تجهيز ملف الصوت للتفريغ")

    opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "format": f"bestaudio[acodec*=opus][abr<={kbps}]/bestaudio[abr<={kbps}]/bestaudio/best",
        "format_sort": ["acodec:opus", f"abr:{kbps}"],
        "outtmpl": str(target_dir / "transcript_audio.%(ext)s"),
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "opus",
                "preferredquality": str(kbps),
            }
        ],
        "retries": 5,
        "fragment_retries": 5,
        "socket_timeout": 20,
        "progress_hooks": [_progress_hook],
    }
    resolved_ffmpeg = shutil.which(ffmpeg_bin) if ffmpeg_bin else shutil.which("ffmpeg")
    if resolved_ffmpeg:
        opts["ffmpeg_location"] = str(Path(resolved_ffmpeg).resolve().parent)

    log_event(
        "downloader",
        f"Starting audio-only download for transcription ({video_id})",
        extra={"max_bitrate_kbps": kbps},
    )
    factory = ytdlp_factory or _default_ytdlp_factory
    try:
        with factory(opts) as ydl:
            info = ydl.extract_info(canonical_url, download=True)
    except DownloadCancelledError:
        log_event("downloader", f"Transcription audio download cancelled for {video_id}", level="WARNING")
        raise
    except Exception as exc:
        if cancel_event is not None and cancel_event.is_set():
            raise DownloadCancelledError("Audio download cancelled by user.") from exc
        err = DownloadError(f"Failed to download audio for transcription '{video_id}': {exc}")
        log_issue("downloader", str(err), exc=exc, context={"video_id": video_id})
        raise err from exc

    audio_path = _locate_downloaded_file(
        target_dir,
        info if isinstance(info, dict) else None,
        prefix="transcript_audio",
    )
    if audio_path is None:
        err = DownloadError(
            f"Audio download completed for '{video_id}', but no audio file was found."
        )
        log_issue("downloader", str(err), context={"video_id": video_id})
        raise err

    elapsed = round(time.monotonic() - started_at, 2)
    size_bytes = audio_path.stat().st_size
    log_event(
        "downloader",
        f"Finished audio-only download for transcription ({video_id})",
        extra={"elapsed_s": elapsed, "size_bytes": size_bytes, "file": audio_path.name},
    )
    log_json(
        "downloader",
        "transcription_audio_downloaded",
        video_id=video_id,
        max_bitrate_kbps=kbps,
        elapsed_s=elapsed,
        size_bytes=size_bytes,
    )
    if on_progress is not None:
        on_progress(1.0, "اكتمل تحميل الصوت للتفريغ")
    return audio_path
