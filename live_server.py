"""Local FastAPI v2 server powering yt-tech-dubber Desktop Studio & Chrome Extension."""

from __future__ import annotations

import argparse
import asyncio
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
from pathlib import Path
from typing import Any, Callable

import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.downloader import DownloadError, probe_video_formats
from src.jobs import (
    DownloadJobManager,
    delete_library_file,
    list_library_files,
    resolve_library_file,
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
    TTSEngine,
    TranscriptCue,
    VideoProbeInfo,
)
from src.realtime import LiveSessionManager
from src.transcript import TranscriptExtractionError
from src.tts import default_voice_for_env, list_voice_choices

APP_VERSION = "2.0.0"
DEFAULT_LIVE_HOST = "127.0.0.1"
DEFAULT_LIVE_PORT = 8765
WEB_DIR = Path(__file__).resolve().parent / "web"
STUDIO_INDEX_PATH = WEB_DIR / "index.html"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
STUDIO_CONFIG_FILENAME = "_studio_config.json"

_LOCAL_ORIGIN_RE = re.compile(r"^http://(127\.0\.0\.1|localhost)(:\d+)?$")
_RESTRICTED_PREFIXES = ("/api/system", "/api/library", "/api/jobs")

_EXTRA_MIME_TYPES = {
    ".mkv": "video/x-matroska",
    ".webm": "video/webm",
    ".m4a": "audio/mp4",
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
    provider: ProviderName = ProviderName.AUTO
    style: ArabicStyle = ArabicStyle.EGYPTIAN
    tts_engine: TTSEngine = TTSEngine.AUTO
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
    provider: ProviderName = ProviderName.AUTO
    style: ArabicStyle = ArabicStyle.EGYPTIAN
    tts_engine: TTSEngine = TTSEngine.AUTO
    voice: str = ""
    rate: int | str = DEFAULT_SPEECH_RATE


class SystemConfigPayload(BaseModel):
    output_dir: str = Field(..., min_length=1)


class RevealPayload(BaseModel):
    filename: str | None = None
    open_folder: bool = False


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
    """Open native Windows folder picker in an isolated subprocess to avoid STA/Win32 conflicts."""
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


def _reveal_in_file_manager(target: Path, *, is_folder: bool = False) -> None:
    if sys.platform == "win32":
        # explorer /select, breaks when filenames contain commas; fall back to opening parent folder
        if is_folder or "," in str(target):
            folder = target if is_folder else target.parent
            subprocess.Popen(["explorer", str(folder)])
        else:
            subprocess.Popen(["explorer", f"/select,{target}"])
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(target)] if is_folder else ["open", "-R", str(target)])
    else:
        parent = target if is_folder else target.parent
        subprocess.Popen(["xdg-open", str(parent)])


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
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    probe_fn: Callable[[str], VideoProbeInfo] = probe_video_formats,
) -> FastAPI:
    """Create the FastAPI v2 app for Desktop Studio, Live Watch, Download & Merge, and Extension."""
    session_manager = manager or LiveSessionManager()
    jobs = job_manager or DownloadJobManager(session_manager=session_manager)
    config_lock = threading.Lock()
    requested_dir = Path(output_dir).resolve()
    use_persistence = requested_dir == DEFAULT_OUTPUT_DIR.resolve()
    initial_dir = _load_persisted_output_dir(requested_dir) if use_persistence else requested_dir
    state = {"output_dir": initial_dir}

    def _current_output_dir() -> Path:
        with config_lock:
            return state["output_dir"]

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        _current_output_dir().mkdir(parents=True, exist_ok=True)
        yield
        jobs.close_all()
        session_manager.close_all()

    app = FastAPI(
        title="yt-tech-dubber v2 Studio Server",
        version=APP_VERSION,
        lifespan=lifespan,
    )
    app.state.session_manager = session_manager
    app.state.job_manager = jobs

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
        return {
            "status": "ok",
            "app": "yt-tech-dubber",
            "version": APP_VERSION,
            "default_voice": default_voice_for_env(),
            "voices": [{"label": label, "id": vid} for label, vid in list_voice_choices()],
            "configured_providers": configured,
            "providers": [p.value for p in ProviderName],
            "output_dir": str(_current_output_dir()),
            "ffmpeg_available": shutil.which("ffmpeg") is not None,
            "ytdlp_available": importlib.util.find_spec("yt_dlp") is not None,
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
        return {"output_dir": str(candidate)}

    @app.post("/api/system/pick-folder")
    async def pick_folder() -> dict[str, Any]:
        selected, err = await asyncio.to_thread(_pick_folder_native, _current_output_dir())
        if err:
            return {"path": None, "error": err}
        return {"path": selected}

    @app.post("/api/system/reveal")
    async def reveal_path(payload: RevealPayload) -> dict[str, Any]:
        out_dir = _current_output_dir()
        if payload.open_folder or not payload.filename:
            out_dir.mkdir(parents=True, exist_ok=True)
            await asyncio.to_thread(_reveal_in_file_manager, out_dir, is_folder=True)
            return {"ok": True, "path": str(out_dir)}
        try:
            target = resolve_library_file(out_dir, payload.filename)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not target.exists():
            raise HTTPException(status_code=404, detail="File not found.")
        await asyncio.to_thread(_reveal_in_file_manager, target, is_folder=False)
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
                provider=payload.provider,
                style=payload.style,
                tts_engine=payload.tts_engine,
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

        media_type = "audio/wav" if dubbed.audio_path.suffix.lower() == ".wav" else "audio/mpeg"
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

    @app.post("/api/jobs")
    async def create_job(payload: DownloadMergeJobPayload) -> dict[str, Any]:
        req = DownloadMergeRequest(
            url=payload.url,
            export_kind=payload.export_kind,
            quality_height=payload.quality_height,
            output_format=payload.output_format,
            audio_mix_mode=payload.audio_mix_mode,
            duck_volume_pct=payload.duck_volume_pct,
            embed_subtitles=payload.embed_subtitles,
            provider=payload.provider,
            style=payload.style,
            tts_engine=payload.tts_engine,
            voice=payload.voice or default_voice_for_env(),
            rate=payload.rate,
            output_dir=_current_output_dir(),
        )
        try:
            return jobs.start_job(req)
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
    print(f"\n[yt-tech-dubber v{APP_VERSION}] Studio server at {url}")
    print(f"  - Studio UI & Live Watch   : {url}")
    print("  - Chrome Extension Backend : Ready (load 'chrome_extension/' in chrome://extensions)\n")

    if args.open:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
