"""Local FastAPI v2 server powering yt-tech-dubber Desktop Studio & Chrome Extension."""

from __future__ import annotations

import argparse
import os
import subprocess  # noqa: F401 - re-exported for test monkeypatching compatibility
import threading
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Callable

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from src.app import (
    ALLOWED_API_KEY_VARS,
    AppContext,
    CORS_ORIGIN_REGEX,
    LOCAL_ORIGIN_RE,
    STUDIO_CONFIG_FILENAME,
    _media_type_for,
    is_restricted_path,
    run_startup_hygiene_sweep,
)
from src.app import win_shell as _win_shell
from src.app.jobs_api import build_jobs_router
from src.app.live_api import build_live_router
from src.app.settings_api import _load_persisted_output_dir, _persist_output_dir, build_settings_router
from src.app.win_shell import _pick_folder_native, _win32_open_and_select
from src.infra.dependencies import DependencyManager
from src.infra.diagnostics import install_global_exception_hooks, log_issue, redact_secrets
from src.media.downloader import probe_video_formats
from src.providers.gemini_gateway import GeminiGateway, UsageLedger
from src.pipeline.jobs import DownloadJobManager
from src.domain.models import VideoProbeInfo
from src.infra.paths import (
    APP_DISPLAY_NAME,
    APP_VERSION,
    configure_bundled_binaries,
    get_default_output_dir,
    get_env_file_path,
    get_logs_dir,
    get_web_dir,
)
from src.pipeline.realtime import LiveSessionManager
from src.infra.secrets_store import get_gemini_api_keys

DEFAULT_LIVE_HOST = "127.0.0.1"
DEFAULT_LIVE_PORT = 8765
WEB_DIR = get_web_dir()
STUDIO_INDEX_PATH = WEB_DIR / "index.html"
DEFAULT_OUTPUT_DIR = get_default_output_dir()


def _reveal_in_file_manager(target: Path, *, is_folder: bool = False) -> None:
    """Delegate to src.app.win_shell while honoring live_server._win32_open_and_select patches."""
    _win_shell._reveal_in_file_manager(
        target,
        is_folder=is_folder,
        select_fn=_win32_open_and_select,
    )


def create_live_app(
    manager: LiveSessionManager | None = None,
    *,
    job_manager: DownloadJobManager | None = None,
    dependency_manager: DependencyManager | None = None,
    gateway: GeminiGateway | None = None,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    probe_fn: Callable[[str], VideoProbeInfo] = probe_video_formats,
) -> FastAPI:
    """Create the FastAPI v2.2 app for Omar ElSultan dubber Desktop Studio & Chrome Extension."""
    configure_bundled_binaries()
    install_global_exception_hooks()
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

    def _set_output_dir(chosen: Path) -> None:
        with config_lock:
            state["output_dir"] = chosen
        if use_persistence:
            _persist_output_dir(requested_dir, chosen)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        run_startup_hygiene_sweep(_current_output_dir(), session_manager, jobs)
        yield
        deps.close()
        jobs.close_all()
        session_manager.close_all()

    app = FastAPI(title=f"{APP_DISPLAY_NAME} Studio Server", version=APP_VERSION, lifespan=lifespan)
    app.state.gemini_gateway = active_gateway
    app.state.session_manager = session_manager
    app.state.job_manager = jobs
    app.state.dependency_manager = deps

    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=CORS_ORIGIN_REGEX,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def guard_local_routes_and_pna(request: Request, call_next: Any):
        origin = (request.headers.get("origin") or "").strip()
        if is_restricted_path(request.url.path) and origin and not LOCAL_ORIGIN_RE.match(origin):
            return JSONResponse(
                {"detail": "Cross-origin access forbidden on local system/library/job routes."},
                status_code=403,
            )
        response = await call_next(request)
        if not is_restricted_path(request.url.path):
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

    ctx = AppContext(
        active_gateway=active_gateway,
        session_manager=session_manager,
        jobs=jobs,
        deps=deps,
        probe_fn=probe_fn,
        current_output_dir=_current_output_dir,
        set_output_dir=_set_output_dir,
        env_path_fn=lambda: get_env_file_path(),
        logs_dir_fn=lambda: get_logs_dir(),
        pick_folder_fn=lambda initial: _pick_folder_native(initial),
        reveal_fn=lambda target, *, is_folder=False: _reveal_in_file_manager(target, is_folder=is_folder),
    )
    app.include_router(build_settings_router(ctx))
    app.include_router(build_live_router(ctx))
    app.include_router(build_jobs_router(ctx))
    return app


app = create_live_app()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="live_server.py",
        description="Run the local yt-tech-dubber v2 Studio backend server.",
    )
    parser.add_argument("--host", default=os.environ.get("YT_DUBBER_LIVE_HOST", DEFAULT_LIVE_HOST))
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("YT_DUBBER_LIVE_PORT", str(DEFAULT_LIVE_PORT))),
    )
    parser.add_argument("--open", action="store_true", help="Open Studio UI in your browser.")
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
