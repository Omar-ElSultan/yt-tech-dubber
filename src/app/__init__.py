"""Shared FastAPI router context and helpers for yt-tech-dubber Studio server."""

from __future__ import annotations

import mimetypes
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from src.infra.dependencies import DependencyManager
from src.infra.diagnostics import log_event, log_issue
from src.providers.gemini_gateway import GeminiGateway
from src.pipeline.jobs import DownloadJobManager, sweep_stale_artifacts
from src.domain.models import VideoProbeInfo
from src.pipeline.realtime import LiveSessionManager

STUDIO_CONFIG_FILENAME = "_studio_config.json"

ALLOWED_API_KEY_VARS: tuple[str, ...] = (
    "GEMINI_API_KEY",
    "GEMINI_API_KEY_2",
    "GEMINI_API_KEY_3",
    "GEMINI_MODEL",
)

LOCAL_ORIGIN_RE = re.compile(r"^http://(127\.0\.0\.1|localhost)(:\d+)?$")
RESTRICTED_PREFIXES: tuple[str, ...] = ("/api/system", "/api/library", "/api/jobs")
CORS_ORIGIN_REGEX = (
    r"^(https://(www\.|m\.)?youtube\.com"
    r"|http://(127\.0\.0\.1|localhost)(:\d+)?"
    r"|chrome-extension://[a-z0-9]+)$"
)

_EXTRA_MIME_TYPES: dict[str, str] = {
    ".mkv": "video/x-matroska",
    ".webm": "video/webm",
    ".m4a": "audio/mp4",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".opus": "audio/ogg; codecs=opus",
    ".srt": "text/plain; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
}


def is_restricted_path(path: str) -> bool:
    return any(path == p or path.startswith(f"{p}/") for p in RESTRICTED_PREFIXES)


def _media_type_for(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in _EXTRA_MIME_TYPES:
        return _EXTRA_MIME_TYPES[ext]
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "application/octet-stream"


def run_startup_hygiene_sweep(
    out_dir: Path,
    session_manager: LiveSessionManager,
    jobs: DownloadJobManager,
) -> None:
    """Clean stale temporary/terminal artifacts and enforce LRU cache budget at server startup."""
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        protected_dirs: set[Path] = set()
        if hasattr(session_manager, "active_cache_dirs"):
            protected_dirs |= session_manager.active_cache_dirs()
        if hasattr(jobs, "active_cache_dirs"):
            protected_dirs |= jobs.active_cache_dirs(include_paused=True)
        active_ids = jobs.active_job_ids() if hasattr(jobs, "active_job_ids") else set()
        cache_root = getattr(session_manager, "_cache_root", None) or (out_dir / "_live_cache")
        report = sweep_stale_artifacts(
            out_dir,
            cache_root=cache_root,
            protected_cache_dirs=protected_dirs,
            active_job_ids=active_ids,
        )
        if (
            report.tmp_entries_removed
            or report.job_dirs_removed
            or report.stray_tmp_files_removed
            or report.cache_bytes_freed
        ):
            log_event(
                "hygiene",
                "Startup hygiene sweep completed",
                extra={
                    "tmp_entries_removed": report.tmp_entries_removed,
                    "job_dirs_removed": report.job_dirs_removed,
                    "stray_tmp_files_removed": report.stray_tmp_files_removed,
                    "cache_bytes_freed": report.cache_bytes_freed,
                },
            )
    except Exception as exc:
        log_issue("hygiene", f"Startup hygiene sweep failed: {exc}", exc=exc)


@dataclass
class AppContext:
    """Dependency container injected into Studio API routers."""

    active_gateway: GeminiGateway
    session_manager: LiveSessionManager
    jobs: DownloadJobManager
    deps: DependencyManager
    probe_fn: Callable[[str], VideoProbeInfo]
    current_output_dir: Callable[[], Path]
    set_output_dir: Callable[[Path], None]
    env_path_fn: Callable[[], Path]
    logs_dir_fn: Callable[[], Path]
    pick_folder_fn: Callable[[Path], tuple[str | None, str | None]]
    reveal_fn: Callable[..., None]
