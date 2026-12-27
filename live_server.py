"""Local FastAPI v2 server powering yt-tech-dubber Desktop Studio & Chrome Extension."""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import importlib.util
import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import threading
import uuid
import webbrowser
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.dependencies import DependencyManager
from src.diagnostics import log_event, log_issue, read_recent_logs, redact_secrets
from src.downloader import DownloadError, probe_video_formats
from src.gemini_gateway import GeminiGateway, UsageLedger
from src.jobs import (
    DownloadJobManager,
    delete_library_file,
    list_library_files,
    resolve_library_file,
    sweep_stale_artifacts,
)
from src.llm_router import RouterConfig
from src.models import (
    ArabicStyle,
    AudioMixMode,
    DEFAULT_SPEECH_RATE,
    DownloadMergeRequest,
    ExportKind,
    OutputFormat,
    ProviderName,
    TranscriptCue,
    VideoProbeInfo,
)
from src.paths import (
    APP_DISPLAY_NAME,
    APP_SLUG,
    APP_VERSION,
    configure_bundled_binaries,
    get_chrome_extension_dir,
    get_default_output_dir,
    get_env_file_path,
    get_logs_dir,
    get_web_dir,
)
from src.realtime import LiveSessionManager
from src.secrets_store import (
    SECRET_ENV_VARS,
    encryption_backend_name,
    get_gemini_api_keys,
    is_encrypted_value,
    read_env_encryption_map,
    update_encrypted_env_file,
)
from src.transcript import TranscriptExtractionError
from src.tts import default_voice_for_env, list_voice_choices

DEFAULT_LIVE_HOST = "127.0.0.1"
DEFAULT_LIVE_PORT = 8765
WEB_DIR = get_web_dir()
STUDIO_INDEX_PATH = WEB_DIR / "index.html"
DEFAULT_OUTPUT_DIR = get_default_output_dir()
STUDIO_CONFIG_FILENAME = "_studio_config.json"

ALLOWED_API_KEY_VARS: tuple[str, ...] = (
    "GEMINI_API_KEY",
    "GEMINI_API_KEY_2",
    "GEMINI_API_KEY_3",
    "GEMINI_MODEL",
)
_SECRET_KEY_VARS = SECRET_ENV_VARS

_LOCAL_ORIGIN_RE = re.compile(r"^http://(127\.0\.0\.1|localhost)(:\d+)?$")
_RESTRICTED_PREFIXES = ("/api/system", "/api/library", "/api/jobs")

_EXTRA_MIME_TYPES = {
    ".mkv": "video/x-matroska",
    ".webm": "video/webm",
    ".m4a": "audio/mp4",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".opus": "audio/ogg; codecs=opus",
    ".srt": "text/plain; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
}


class CuePayload(BaseModel):
    text: str
    start: float = Field(ge=0.0)
    duration: float = Field(default=0.0, ge=0.0)


class CreateSessionPayload(BaseModel):
    url: str = Field(..., min_length=3)
    provider: str | None = None
    style: ArabicStyle = ArabicStyle.EGYPTIAN
    tts_engine: str | None = None
    voice: str = ""
    rate: int | str = DEFAULT_SPEECH_RATE
    start_time: float = Field(default=0.0, ge=0.0)
    title: str | None = None
    cues: list[CuePayload] | None = None


class ProbePayload(BaseModel):
    url: str = Field(..., min_length=3)


class DownloadMergeJobPayload(BaseModel):
    url: str = Field(..., min_length=3)
    export_kind: ExportKind = ExportKind.VIDEO_DUBBED
    quality_height: int = Field(default=1080, ge=144, le=4320)
    output_format: OutputFormat = OutputFormat.MP4
    audio_mix_mode: AudioMixMode = AudioMixMode.VOICEOVER_DUCK
    duck_volume_pct: int = Field(default=12, ge=0, le=100)
    embed_subtitles: bool = True
    provider: str | None = None
    style: ArabicStyle = ArabicStyle.EGYPTIAN
    tts_engine: str | None = None
    voice: str = ""
    rate: int | str = DEFAULT_SPEECH_RATE


class SystemConfigPayload(BaseModel):
    output_dir: str = Field(..., min_length=1)


class RevealPayload(BaseModel):
    filename: str | None = None
    open_folder: bool = False


class SystemKeysPayload(BaseModel):
    values: dict[str, str] = Field(default_factory=dict)
    clear: list[str] = Field(default_factory=list)


def _mask_key_value(name: str, value: str) -> str:
    cleaned = (value or "").strip()
    if not cleaned:
        return ""
    if name not in _SECRET_KEY_VARS:
        return cleaned
    if len(cleaned) <= 8:
        return "*" * len(cleaned)
    return f"{cleaned[:4]}...{cleaned[-3:]}"


def _read_keys_status(env_path: Path) -> dict[str, Any]:
    enc_map = read_env_encryption_map(env_path)
    keys_info: dict[str, dict[str, Any]] = {}
    for var in ALLOWED_API_KEY_VARS:
        raw = (os.environ.get(var) or "").strip()
        is_secret = var in _SECRET_KEY_VARS
        keys_info[var] = {
            "configured": bool(raw),
            "masked": _mask_key_value(var, raw),
            "is_secret": is_secret,
            "encrypted": bool(enc_map.get(var, False)) if is_secret else False,
        }
    return {
        "keys": keys_info,
        "env_path": str(env_path),
        "encryption_backend": encryption_backend_name(),
        "configured_key_count": len(get_gemini_api_keys(load_env=False)),
    }


def _update_env_file(env_path: Path, updates: dict[str, str], clears: set[str]) -> None:
    """Atomically update or remove allowlisted keys in .env with at-rest encryption for secrets."""
    update_encrypted_env_file(
        env_path,
        updates,
        clears,
        secret_keys=_SECRET_KEY_VARS,
    )


def _load_persisted_output_dir(default_dir: Path) -> Path:
    cfg_path = default_dir / STUDIO_CONFIG_FILENAME
    if cfg_path.exists():
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            saved = str(data.get("output_dir") or "").strip()
            if saved:
                candidate = Path(saved).expanduser().resolve()
                if candidate.exists() and candidate.is_dir():
                    return candidate
        except Exception:
            pass
    return default_dir.resolve()


def _persist_output_dir(default_dir: Path, chosen: Path) -> None:
    try:
        default_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = default_dir / STUDIO_CONFIG_FILENAME
        cfg_path.write_text(
            json.dumps({"output_dir": str(chosen)}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass


def _pick_folder_native(initial_dir: Path) -> tuple[str | None, str | None]:
    """Open native Windows folder picker without tkinter or sys.executable -c (frozen-safe)."""
    if sys.platform == "win32":
        escaped_init = str(initial_dir).replace("'", "''")
        ps_script = (
            "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
            "Add-Type -AssemblyName System.Windows.Forms; "
            "$dlg = New-Object System.Windows.Forms.FolderBrowserDialog; "
            "$dlg.Description = 'Select Output Folder'; "
            f"if (Test-Path '{escaped_init}') {{ $dlg.SelectedPath = '{escaped_init}' }}; "
            "$dlg.ShowNewFolderButton = $true; "
            "if ($dlg.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { Write-Output $dlg.SelectedPath }"
        )
        try:
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-STA", "-Command", ps_script],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=120,
                creationflags=creationflags,
            )
            if proc.returncode != 0:
                err = (proc.stderr or "").strip() or f"Exit code {proc.returncode}"
                return None, err
            selected = (proc.stdout or "").strip()
            return (selected if selected else None), None
        except Exception as exc:
            return None, str(exc)

    script = (
        "import sys, tkinter as tk; from tkinter import filedialog; "
        "root = tk.Tk(); root.withdraw(); root.attributes('-topmost', True); "
        "chosen = filedialog.askdirectory(initialdir=sys.argv[1], title='Select Output Folder'); "
        "root.destroy(); print(chosen or '')"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", script, str(initial_dir)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
        )
        if proc.returncode != 0:
            err = (proc.stderr or "").strip() or f"Exit code {proc.returncode}"
            return None, err
        selected = (proc.stdout or "").strip()
        return (selected if selected else None), None
    except Exception as exc:
        return None, str(exc)


_WIN32_SHELL_LOCK = threading.Lock()
_WIN32_OLE32: Any = None
_WIN32_SHELL32: Any = None


def _get_win32_shell_libs() -> tuple[Any, Any]:
    global _WIN32_OLE32, _WIN32_SHELL32
    with _WIN32_SHELL_LOCK:
        if _WIN32_OLE32 is None or _WIN32_SHELL32 is None:
            from ctypes import wintypes

            ole32 = ctypes.WinDLL("ole32")
            ole32.CoInitialize.argtypes = [ctypes.c_void_p]
            ole32.CoInitialize.restype = ctypes.c_long
            ole32.CoUninitialize.argtypes = []
            ole32.CoUninitialize.restype = None

            shell32 = ctypes.WinDLL("shell32")
            shell32.ILCreateFromPathW.argtypes = [wintypes.LPCWSTR]
            shell32.ILCreateFromPathW.restype = ctypes.c_void_p
            shell32.ILFree.argtypes = [ctypes.c_void_p]
            shell32.ILFree.restype = None
            shell32.SHOpenFolderAndSelectItems.argtypes = [
                ctypes.c_void_p,
                wintypes.UINT,
                ctypes.POINTER(ctypes.c_void_p),
                wintypes.DWORD,
            ]
            shell32.SHOpenFolderAndSelectItems.restype = ctypes.c_long

            _WIN32_OLE32 = ole32
            _WIN32_SHELL32 = shell32
        return _WIN32_OLE32, _WIN32_SHELL32


def _win32_open_and_select(target: Path) -> bool:
    """Select target in Windows Explorer via SHOpenFolderAndSelectItems (handles spaces/commas/Arabic)."""
    if sys.platform != "win32":
        return False
    ole32, shell32 = _get_win32_shell_libs()
    co_hr = ole32.CoInitialize(None)
    pidl = None
    try:
        pidl = shell32.ILCreateFromPathW(str(target))
        if not pidl:
            return False
        hr = shell32.SHOpenFolderAndSelectItems(pidl, 0, None, 0)
        return hr == 0
    finally:
        if pidl:
            shell32.ILFree(pidl)
        if co_hr in (0, 1):
            ole32.CoUninitialize()


def _reveal_in_file_manager(target: Path, *, is_folder: bool = False) -> None:
    resolved = target.resolve()
    try:
        if sys.platform == "win32":
            if is_folder:
                try:
                    os.startfile(str(resolved))  # type: ignore[attr-defined]
                    return
                except Exception:
                    subprocess.Popen(["explorer.exe", str(resolved)])
                    return

            if _win32_open_and_select(resolved):
                return
            if "," in str(resolved):
                os.startfile(str(resolved.parent))  # type: ignore[attr-defined]
                return
            try:
                # Pass as a single command line string so Explorer receives /select,"<path>" cleanly
                subprocess.Popen(f'explorer.exe /select,"{resolved}"')
                return
            except Exception:
                os.startfile(str(resolved.parent))  # type: ignore[attr-defined]
                return
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(resolved)] if is_folder else ["open", "-R", str(resolved)])
        else:
            parent = resolved if is_folder else resolved.parent
            subprocess.Popen(["xdg-open", str(parent)])
    except Exception as exc:
        log_issue(
            "reveal",
            f"Failed to open {'folder' if is_folder else 'file'}: {resolved.name}",
            exc=exc,
            context={"path": str(resolved), "is_folder": is_folder},
        )
        raise


def _media_type_for(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in _EXTRA_MIME_TYPES:
        return _EXTRA_MIME_TYPES[ext]
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "application/octet-stream"


def _is_restricted_path(path: str) -> bool:
    return any(path == p or path.startswith(f"{p}/") for p in _RESTRICTED_PREFIXES)


def create_live_app(
    manager: LiveSessionManager | None = None,
    *,
    job_manager: DownloadJobManager | None = None,
    dependency_manager: DependencyManager | None = None,
    gateway: GeminiGateway | None = None,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    probe_fn: Callable[[str], VideoProbeInfo] = probe_video_formats,
) -> FastAPI:
    """Create the FastAPI v2.1 app for Omar ElSultan dubber Desktop Studio & Chrome Extension."""
    configure_bundled_binaries()
    requested_dir = Path(output_dir).resolve()
    use_persistence = requested_dir == DEFAULT_OUTPUT_DIR.resolve()
    initial_dir = _load_persisted_output_dir(requested_dir) if use_persistence else requested_dir
    if gateway is not None:
        active_gateway = gateway
    elif manager is not None and manager.gateway is not None:
        active_gateway = manager.gateway
    else:
        active_gateway = GeminiGateway(
            keys=get_gemini_api_keys(load_env=False),
            keys_provider=lambda: get_gemini_api_keys(load_env=False),
            ledger=UsageLedger(),
        )
    session_manager = manager or LiveSessionManager(
        cache_root=initial_dir / "_live_cache",
        gateway=active_gateway,
    )
    jobs = job_manager or DownloadJobManager(
        session_manager=session_manager,
        gateway=active_gateway,
        cache_root=initial_dir / "_live_cache",
        output_dir=initial_dir,
    )
    if job_manager is not None:
        jobs.load_manifests_from_disk(initial_dir)
    if (
        hasattr(session_manager, "set_active_job_check")
        and getattr(session_manager, "_active_job_check", None) is None
    ):
        session_manager.set_active_job_check(jobs.is_session_referenced)
    deps = dependency_manager or DependencyManager()
    config_lock = threading.Lock()
    state = {"output_dir": initial_dir}

    def _current_output_dir() -> Path:
        with config_lock:
            return state["output_dir"]

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        out_dir = _current_output_dir()
        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            protected_dirs = set()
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
        yield
        deps.close()
        jobs.close_all()
        session_manager.close_all()

    app = FastAPI(
        title=f"{APP_DISPLAY_NAME} Studio Server",
        version=APP_VERSION,
        lifespan=lifespan,
    )
    app.state.gemini_gateway = active_gateway
    app.state.session_manager = session_manager
    app.state.job_manager = jobs
    app.state.dependency_manager = deps

    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=(
            r"^(https://(www\.|m\.)?youtube\.com"
            r"|http://(127\.0\.0\.1|localhost)(:\d+)?"
            r"|chrome-extension://[a-z0-9]+)$"
        ),
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def guard_local_routes_and_pna(request: Request, call_next: Any):
        origin = (request.headers.get("origin") or "").strip()
        if _is_restricted_path(request.url.path) and origin and not _LOCAL_ORIGIN_RE.match(origin):
            return JSONResponse(
                {"detail": "Cross-origin access forbidden on local system/library/job routes."},
                status_code=403,
            )
        response = await call_next(request)
        if not _is_restricted_path(request.url.path):
            response.headers["Access-Control-Allow-Private-Network"] = "true"
        return response

    @app.exception_handler(Exception)
    async def handle_unexpected_exception(request: Request, exc: Exception) -> JSONResponse:
        log_issue(
            "server",
            f"Unhandled error on {request.method} {request.url.path}: {exc}",
            exc=exc,
            context={"path": request.url.path, "method": request.method},
        )
        return JSONResponse(
            {"detail": f"Internal server error: {redact_secrets(str(exc))}"},
            status_code=500,
        )

    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    @app.get("/player", response_class=HTMLResponse)
    async def serve_studio_ui() -> HTMLResponse:
        if not STUDIO_INDEX_PATH.exists():
            raise HTTPException(status_code=500, detail="web/index.html not found.")
        return HTMLResponse(STUDIO_INDEX_PATH.read_text(encoding="utf-8"))

    # ------------------------------------------------------------------
    # Health & System Configuration
    # ------------------------------------------------------------------

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        cfg = RouterConfig.from_env()
        configured = [p.value for p in cfg.configured_providers()]
        dep_report = await asyncio.to_thread(deps.get_snapshot)
        tools_by_id = {t["id"]: t for t in dep_report.get("tools", [])}
        return {
            "status": "ok",
            "app": APP_SLUG,
            "name": APP_DISPLAY_NAME,
            "version": APP_VERSION,
            "default_voice": default_voice_for_env(),
            "voices": [{"label": label, "id": vid} for label, vid in list_voice_choices()],
            "configured_providers": configured,
            "configured_key_count": cfg.configured_key_count(),
            "providers": [ProviderName.GEMINI.value],
            "output_dir": str(_current_output_dir()),
            "ffmpeg_available": bool(tools_by_id.get("ffmpeg", {}).get("installed")),
            "ffprobe_available": bool(tools_by_id.get("ffprobe", {}).get("installed")),
            "ytdlp_available": bool(tools_by_id.get("ytdlp", {}).get("installed")),
            "all_deps_ready": bool(dep_report.get("all_ready")),
            "missing_deps": dep_report.get("missing_ids", []),
            "usage_ledger": active_gateway.ledger.snapshot(),
        }

    @app.get("/api/system/config")
    async def get_system_config() -> dict[str, Any]:
        return {"output_dir": str(_current_output_dir())}

    @app.post("/api/system/config")
    async def update_system_config(payload: SystemConfigPayload) -> dict[str, Any]:
        raw = payload.output_dir.strip()
        if not raw:
            raise HTTPException(status_code=400, detail="Output directory cannot be empty.")
        candidate = Path(raw).expanduser().resolve()
        probe_file = candidate / f".ytd_write_test_{uuid.uuid4().hex}"
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            probe_file.write_text("ok", encoding="utf-8")
            probe_file.unlink(missing_ok=True)
        except Exception as exc:
            probe_file.unlink(missing_ok=True)
            raise HTTPException(
                status_code=400,
                detail=f"Output directory is not writable: {exc}",
            ) from exc
        with config_lock:
            state["output_dir"] = candidate
        if use_persistence:
            _persist_output_dir(requested_dir, candidate)
        jobs.load_manifests_from_disk(candidate)
        return {"output_dir": str(candidate)}

    @app.post("/api/system/pick-folder")
    async def pick_folder() -> dict[str, Any]:
        selected, err = await asyncio.to_thread(_pick_folder_native, _current_output_dir())
        if err:
            return {"path": None, "error": err}
        return {"path": selected}

    @app.get("/api/system/keys")
    async def get_system_keys() -> dict[str, Any]:
        return _read_keys_status(get_env_file_path())

    @app.post("/api/system/keys")
    async def update_system_keys(payload: SystemKeysPayload) -> dict[str, Any]:
        allowed = set(ALLOWED_API_KEY_VARS)
        updates: dict[str, str] = {}
        for k, v in (payload.values or {}).items():
            if k not in allowed:
                raise HTTPException(status_code=400, detail=f"Unsupported key variable: {k}")
            cleaned = str(v or "").strip()
            if "\n" in cleaned or "\r" in cleaned:
                raise HTTPException(status_code=400, detail=f"Invalid characters in {k}")
            if k in _SECRET_KEY_VARS and is_encrypted_value(cleaned):
                raise HTTPException(status_code=400, detail="Enter the raw API key, not an encrypted blob.")
            if cleaned:
                updates[k] = cleaned

        clears: set[str] = set()
        for k in payload.clear or []:
            if k not in allowed:
                raise HTTPException(status_code=400, detail=f"Unsupported key variable: {k}")
            clears.add(k)
            updates.pop(k, None)

        env_path = get_env_file_path()
        try:
            _update_env_file(env_path, updates, clears)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Failed to save API keys: {exc}") from exc

        for k in clears:
            os.environ.pop(k, None)
        for k, v in updates.items():
            os.environ[k] = v

        log_event(
            "keys",
            "Updated encrypted API keys",
            extra={
                "updated": sorted(updates.keys()),
                "cleared": sorted(clears),
                "backend": encryption_backend_name(),
            },
        )

        # Force live sessions, gateway cooldowns/keys & router lookup to pick up newly saved keys cleanly
        active_gateway.reset()
        session_manager.close_all()
        cfg = RouterConfig.from_env(load_dotenv_file=False)
        status = _read_keys_status(env_path)
        status["configured_providers"] = [p.value for p in cfg.configured_providers()]
        status["default_voice"] = default_voice_for_env()
        return status

    @app.get("/api/system/logs")
    async def get_system_logs(max_lines: int = Query(default=150, ge=10, le=500)) -> dict[str, Any]:
        return await asyncio.to_thread(read_recent_logs, max_lines=max_lines)

    @app.post("/api/system/open-logs-folder")
    async def open_logs_folder() -> dict[str, Any]:
        logs_dir = get_logs_dir()
        logs_dir.mkdir(parents=True, exist_ok=True)
        try:
            await asyncio.to_thread(_reveal_in_file_manager, logs_dir, is_folder=True)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"تعذّر فتح مجلد السجلات: {exc}") from exc
        return {"ok": True, "path": str(logs_dir)}

    @app.get("/api/system/dependencies")
    async def get_dependencies() -> dict[str, Any]:
        return await asyncio.to_thread(deps.get_snapshot)

    @app.post("/api/system/dependencies/install")
    async def install_dependencies() -> dict[str, Any]:
        return await asyncio.to_thread(deps.start_install_missing)

    @app.post("/api/system/dependencies/cancel")
    async def cancel_dependencies() -> dict[str, Any]:
        return await asyncio.to_thread(deps.cancel)

    @app.post("/api/system/open-extension-folder")
    async def open_extension_folder() -> dict[str, Any]:
        ext_dir = get_chrome_extension_dir()
        if not ext_dir.exists():
            raise HTTPException(status_code=404, detail="chrome_extension folder not found.")
        try:
            await asyncio.to_thread(_reveal_in_file_manager, ext_dir, is_folder=True)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"تعذّر فتح مجلد إضافة Chrome: {exc}") from exc
        return {"ok": True, "path": str(ext_dir)}

    @app.post("/api/system/reveal")
    async def reveal_path(payload: RevealPayload) -> dict[str, Any]:
        out_dir = _current_output_dir()
        if payload.open_folder or not payload.filename:
            out_dir.mkdir(parents=True, exist_ok=True)
            try:
                await asyncio.to_thread(_reveal_in_file_manager, out_dir, is_folder=True)
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"تعذّر فتح مجلد الحفظ: {exc}") from exc
            return {"ok": True, "path": str(out_dir)}
        try:
            target = resolve_library_file(out_dir, payload.filename)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail="File not found.")
        try:
            await asyncio.to_thread(_reveal_in_file_manager, target, is_folder=False)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"تعذّر فتح موقع الملف: {exc}") from exc
        return {"ok": True, "path": str(target)}

    # ------------------------------------------------------------------
    # v1 Real-Time Synced Live Dubbing Endpoints (Backwards-Compatible)
    # ------------------------------------------------------------------

    @app.post("/api/sessions")
    async def create_session(payload: CreateSessionPayload) -> dict[str, Any]:
        provided_cues = (
            [
                TranscriptCue(text=c.text.strip(), start=c.start, duration=c.duration)
                for c in payload.cues
                if c.text and c.text.strip()
            ]
            if payload.cues
            else None
        )
        try:
            session = await asyncio.to_thread(
                session_manager.create_or_get_session,
                url=payload.url,
                provider=ProviderName.GEMINI,
                style=payload.style,
                voice=payload.voice or None,
                rate=payload.rate,
                start_time=payload.start_time,
                cues=provided_cues,
                title=payload.title,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except TranscriptExtractionError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        return {
            "session_id": session.session_id,
            "video_id": session.video_id,
            "title": session.title,
            "total_segments": len(session.segments),
            "duration": session.total_duration,
            "style": session.style.value,
            "voice": session.voice,
            "rate": session.rate,
            "segments": [
                {
                    "index": seg.index,
                    "start": seg.start,
                    "end": seg.end,
                    "duration": seg.duration,
                    "text": seg.text,
                }
                for seg in session.segments
            ],
        }

    @app.get("/api/sessions/{session_id}/status")
    async def session_status(session_id: str) -> dict[str, Any]:
        session = session_manager.get_session(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Live dubbing session not found.")
        return session.status_snapshot()

    @app.post("/api/sessions/{session_id}/prefetch")
    async def prefetch_segments(
        session_id: str,
        start_index: int | None = Query(default=None, ge=0),
        time_sec: float | None = Query(default=None, ge=0.0),
        count: int = Query(default=3, ge=1, le=8),
    ) -> dict[str, Any]:
        session = session_manager.get_session(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Live dubbing session not found.")

        if start_index is None:
            start_index = session.find_segment_index_for_time(time_sec or 0.0)
        queued = session.prefetch(start_index, count=count)
        return {"session_id": session_id, "start_index": start_index, "queued": queued}

    @app.get("/api/sessions/{session_id}/segments/{index}")
    async def get_segment_metadata(session_id: str, index: int) -> dict[str, Any]:
        session = session_manager.get_session(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Live dubbing session not found.")
        try:
            dubbed = await asyncio.to_thread(session.get_segment, index)
        except IndexError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except TimeoutError as exc:
            raise HTTPException(status_code=504, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        return {
            "index": dubbed.index,
            "start": dubbed.start,
            "end": dubbed.end,
            "source_text": dubbed.source_text,
            "arabic_text": dubbed.arabic_text,
            "audio_url": f"/api/sessions/{session_id}/segments/{index}/audio",
            "audio_duration": dubbed.audio_duration,
            "provider": dubbed.provider,
        }

    @app.get("/api/sessions/{session_id}/segments/{index}/audio")
    async def get_segment_audio(session_id: str, index: int) -> FileResponse:
        session = session_manager.get_session(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Live dubbing session not found.")
        try:
            dubbed = await asyncio.to_thread(session.get_segment, index)
        except IndexError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except TimeoutError as exc:
            raise HTTPException(status_code=504, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        media_type = _media_type_for(dubbed.audio_path)
        return FileResponse(
            path=str(dubbed.audio_path),
            media_type=media_type,
            headers={"Cache-Control": "public, max-age=3600"},
        )

    # ------------------------------------------------------------------
    # v2 Probing, Multi-Quality Download & Dub Merge Jobs, Local Library
    # ------------------------------------------------------------------

    @app.post("/api/probe")
    async def probe_video(payload: ProbePayload) -> dict[str, Any]:
        try:
            info = await asyncio.to_thread(probe_fn, payload.url)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except DownloadError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        return {
            "video_id": info.video_id,
            "title": info.title,
            "channel": info.channel,
            "duration": info.duration,
            "thumbnail_url": info.thumbnail_url,
            "has_english_captions": info.has_english_captions,
            "qualities": [
                {
                    "height": q.height,
                    "label": q.label,
                    "fps": q.fps,
                    "ext": q.ext,
                    "vcodec": q.vcodec,
                    "filesize_approx": q.filesize_approx,
                    "format_selector": q.format_selector,
                }
                for q in info.qualities
            ],
        }

    def _build_job_request(payload: DownloadMergeJobPayload) -> DownloadMergeRequest:
        return DownloadMergeRequest(
            url=payload.url,
            export_kind=payload.export_kind,
            quality_height=payload.quality_height,
            output_format=payload.output_format,
            audio_mix_mode=payload.audio_mix_mode,
            duck_volume_pct=payload.duck_volume_pct,
            embed_subtitles=payload.embed_subtitles,
            provider=ProviderName.GEMINI,
            style=payload.style,
            voice=payload.voice or default_voice_for_env(),
            rate=payload.rate,
            output_dir=_current_output_dir(),
        )

    @app.post("/api/jobs/preflight")
    async def preflight_job(payload: DownloadMergeJobPayload) -> dict[str, Any]:
        req = _build_job_request(payload)
        try:
            result = await asyncio.to_thread(jobs.preflight, req)
            return asdict(result)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except TranscriptExtractionError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/jobs")
    async def create_job(payload: DownloadMergeJobPayload) -> dict[str, Any]:
        req = _build_job_request(payload)
        try:
            return await asyncio.to_thread(jobs.start_job, req)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/jobs")
    async def list_jobs() -> dict[str, Any]:
        return {"jobs": jobs.list_jobs()}

    @app.get("/api/jobs/{job_id}")
    async def get_job(job_id: str) -> dict[str, Any]:
        item = jobs.get_job(job_id)
        if item is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        return item

    @app.post("/api/jobs/{job_id}/retry")
    async def retry_job(job_id: str) -> dict[str, Any]:
        try:
            item = jobs.retry_job(job_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if item is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        return item

    @app.post("/api/jobs/{job_id}/cancel")
    async def cancel_job(job_id: str) -> dict[str, Any]:
        item = jobs.cancel_job(job_id)
        if item is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        return item

    @app.get("/api/library")
    async def list_library() -> dict[str, Any]:
        out_dir = _current_output_dir()
        return {
            "output_dir": str(out_dir),
            "files": list_library_files(out_dir),
        }

    @app.get("/api/library/file/{filename}")
    async def serve_library_file(filename: str) -> FileResponse:
        try:
            path = resolve_library_file(_current_output_dir(), filename)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not path.exists() or not path.is_file():
            raise HTTPException(status_code=404, detail="Library file not found.")
        return FileResponse(path=str(path), media_type=_media_type_for(path))

    @app.delete("/api/library/file/{filename}")
    async def remove_library_file(filename: str) -> dict[str, Any]:
        try:
            deleted = delete_library_file(_current_output_dir(), filename)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not deleted:
            raise HTTPException(status_code=404, detail="Library file not found.")
        return {"deleted": True, "filename": filename}

    return app


app = create_live_app()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="live_server.py",
        description="Run the local yt-tech-dubber v2 Studio backend server.",
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("YT_DUBBER_LIVE_HOST", DEFAULT_LIVE_HOST),
        help=f"Bind host (default: {DEFAULT_LIVE_HOST}).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("YT_DUBBER_LIVE_PORT", str(DEFAULT_LIVE_PORT))),
        help=f"Bind port (default: {DEFAULT_LIVE_PORT}).",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        help="Automatically open the Studio UI in your browser.",
    )
    args = parser.parse_args(argv)

    client_host = "127.0.0.1" if args.host == "0.0.0.0" else args.host
    url = f"http://{client_host}:{args.port}"
    print(f"\n[{APP_DISPLAY_NAME} v{APP_VERSION}] Studio server at {url}")
    print(f"  - Studio UI & Live Watch   : {url}")
    print("  - Chrome Extension Backend : Ready (load 'chrome_extension/' in chrome://extensions)\n")

    if args.open:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
