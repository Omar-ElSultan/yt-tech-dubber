"""Native Windows Desktop Studio launcher for yt-tech-dubber v2."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.request
import webbrowser
from pathlib import Path

from src.infra.dependencies import DependencyManager, detect_webview2, scan_dependencies
from src.infra.diagnostics import install_global_exception_hooks, log_event, log_issue, redact_secrets
from src.infra.paths import APP_DISPLAY_NAME, APP_SLUG, configure_bundled_binaries, get_log_file_path, get_logs_dir, is_frozen

configure_bundled_binaries()
install_global_exception_hooks()


def _ensure_stdio_streams() -> None:
    """Redirect None stdout/stderr in PyInstaller --noconsole windowed builds to a separate log file.

    Using logs/stdio.log avoids holding an open handle to logs/app.log, which would block
    RotatingFileHandler.doRollover() with WinError 32 on Windows.
    """
    if sys.stdout is not None and sys.stderr is not None:
        return
    try:
        stdio_path = get_logs_dir() / "stdio.log"
        stdio_path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(stdio_path, "a", encoding="utf-8", buffering=1)  # noqa: SIM115
        if sys.stdout is None:
            sys.stdout = fh
        if sys.stderr is None:
            sys.stderr = fh
    except Exception:
        pass


_ensure_stdio_streams()

import uvicorn

from live_server import APP_VERSION, DEFAULT_LIVE_HOST, DEFAULT_LIVE_PORT, app as studio_app

WINDOW_TITLE = APP_DISPLAY_NAME
DEFAULT_WIDTH = 1440
DEFAULT_HEIGHT = 920
MIN_WIDTH = 1024
MIN_HEIGHT = 680
BG_COLOR = "#111110"

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _show_error_dialog(message: str) -> None:
    if sys.platform == "win32":
        try:
            ctypes.windll.user32.MessageBoxW(0, message, WINDOW_TITLE, 0x10)
            return
        except Exception:
            pass
    print(f"[ERROR] {message}", file=sys.stderr)


def _normalize_client_host(host: str) -> str:
    cleaned = (host or "").strip()
    if not cleaned or cleaned in ("0.0.0.0", "::"):
        return "127.0.0.1"
    return cleaned


def _probe_existing_dubber(host: str, port: int, timeout: float = 0.8) -> bool:
    """Return True if our own yt-tech-dubber server is already listening on host:port."""
    client_host = _normalize_client_host(host)
    try:
        with _NO_PROXY_OPENER.open(f"http://{client_host}:{port}/api/health", timeout=timeout) as resp:
            if resp.status != 200:
                return False
            data = json.loads(resp.read().decode("utf-8"))
            return data.get("status") == "ok" and data.get("app") in (APP_SLUG, "yt-tech-dubber")
    except Exception:
        return False


def _pick_free_port(host: str) -> int:
    bind_host = _normalize_client_host(host)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((bind_host, 0))
        return int(sock.getsockname()[1])


def _is_port_open(host: str, port: int) -> bool:
    client_host = _normalize_client_host(host)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.3)
        return sock.connect_ex((client_host, port)) == 0


def _wait_for_server(host: str, port: int, timeout: float = 10.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if _probe_existing_dubber(host, port, timeout=0.6):
            return True
        time.sleep(0.15)
    return False


def _find_chromium_app_browser() -> str | None:
    candidates = [
        shutil.which("msedge"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        shutil.which("chrome"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ]
    for path in candidates:
        if path and Path(path).exists():
            return str(path)
    return None


def _launch_app_mode_browser(url: str) -> bool:
    browser = _find_chromium_app_browser()
    if not browser:
        return False
    profile_dir = Path(tempfile.gettempdir()) / "yt-tech-dubber-app"
    profile_dir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        [
            browser,
            f"--user-data-dir={profile_dir}",
            f"--app={url}",
            f"--window-size={DEFAULT_WIDTH},{DEFAULT_HEIGHT}",
            "--no-first-run",
            "--no-default-browser-check",
        ]
    )
    proc.wait()
    return True


def _launch_pywebview(url: str) -> None:
    import webview

    webview.create_window(
        title=f"{WINDOW_TITLE} v{APP_VERSION}",
        url=url,
        width=DEFAULT_WIDTH,
        height=DEFAULT_HEIGHT,
        min_size=(MIN_WIDTH, MIN_HEIGHT),
        background_color=BG_COLOR,
        text_select=True,
    )
    webview.start(private_mode=False)


def _run_smoke_test(url: str) -> int:
    """Verify frozen/dev runtime serves UI, health, dependencies endpoint, keys, and WebView2."""
    with _NO_PROXY_OPENER.open(f"{url}/api/health", timeout=5.0) as resp:
        assert resp.status == 200, f"/api/health HTTP {resp.status}"
        health = json.loads(resp.read().decode("utf-8"))
    assert health.get("status") == "ok", f"Bad health status: {health}"
    assert health.get("version") == APP_VERSION, f"Unexpected version: {health}"
    assert health.get("name") == APP_DISPLAY_NAME, f"Unexpected app name: {health}"
    assert health.get("ytdlp_available") is True, "Bundled yt-dlp not importable"

    with _NO_PROXY_OPENER.open(f"{url}/api/system/dependencies", timeout=5.0) as resp:
        assert resp.status == 200, f"/api/system/dependencies HTTP {resp.status}"
        deps_payload = json.loads(resp.read().decode("utf-8"))
    assert "tools" in deps_payload and "missing_ids" in deps_payload, "Bad dependencies payload"

    with _NO_PROXY_OPENER.open(f"{url}/", timeout=5.0) as resp:
        assert resp.status == 200, f"/ HTTP {resp.status}"
        html = resp.read().decode("utf-8", errors="replace")
    assert APP_DISPLAY_NAME in html, "Studio HTML missing brand marker"

    with _NO_PROXY_OPENER.open(f"{url}/api/system/keys", timeout=5.0) as resp:
        assert resp.status == 200, f"/api/system/keys HTTP {resp.status}"
        keys_payload = json.loads(resp.read().decode("utf-8"))
    assert "keys" in keys_payload, "Missing keys map in /api/system/keys"
    assert keys_payload.get("encryption_backend"), "Missing encryption_backend in /api/system/keys"

    with _NO_PROXY_OPENER.open(f"{url}/api/system/logs", timeout=5.0) as resp:
        assert resp.status == 200, f"/api/system/logs HTTP {resp.status}"
        logs_payload = json.loads(resp.read().decode("utf-8"))
    assert "app_log_path" in logs_payload and "issues_log_path" in logs_payload, "Bad logs payload"

    import webview  # noqa: F401
    from webview.platforms import edgechromium

    print(
        f"SMOKE_TEST_PASSED name={health['name']!r} version={health['version']} "
        f"ffmpeg={health['ffmpeg_available']} ffprobe={health['ffprobe_available']} "
        f"ytdlp={health['ytdlp_available']} all_deps_ready={health['all_deps_ready']} "
        f"missing={health['missing_deps']} renderer={edgechromium.renderer}",
        flush=True,
    )
    return 0


def _run_auto_install_deps() -> int:
    """Headlessly scan and auto-install any missing runtime dependencies."""
    before = scan_dependencies()
    print(f"DEPS_BEFORE all_ready={before['all_ready']} missing={before['missing_ids']}", flush=True)
    if before["all_ready"]:
        print("AUTO_INSTALL_DONE nothing_missing", flush=True)
        return 0
    mgr = DependencyManager()
    mgr.start_install_missing()
    while True:
        snap = mgr.get_snapshot()
        inst = snap["install"]
        if not inst["running"]:
            print(
                f"AUTO_INSTALL_DONE stage={inst['stage']} installed={inst['installed_tools']} "
                f"all_ready={snap['all_ready']} missing={snap['missing_ids']} error={inst['error']}",
                flush=True,
            )
            return 0 if (inst["stage"] == "done" and snap["all_ready"]) else 1
        time.sleep(0.5)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="desktop_app.py",
        description="Launch the yt-tech-dubber v2 native desktop studio window.",
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("YT_DUBBER_LIVE_HOST", DEFAULT_LIVE_HOST),
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("YT_DUBBER_LIVE_PORT", str(DEFAULT_LIVE_PORT))),
    )
    parser.add_argument(
        "--browser",
        action="store_true",
        help="Open Studio in the default system browser instead of a desktop window.",
    )
    parser.add_argument(
        "--app-window",
        action="store_true",
        help="Force Edge/Chrome chromeless --app window instead of pywebview.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Start backend, verify health/UI/dependencies/WebView2, print SMOKE_TEST_PASSED, and exit.",
    )
    parser.add_argument(
        "--auto-install-deps",
        action="store_true",
        help="Headlessly scan and auto-install any missing runtime tools (FFmpeg/FFprobe/WebView2).",
    )
    args = parser.parse_args(argv)

    if args.auto_install_deps:
        return _run_auto_install_deps()

    bind_host = args.host
    client_host = _normalize_client_host(bind_host)
    port = _pick_free_port(bind_host) if args.smoke_test else args.port
    server: uvicorn.Server | None = None
    server_thread: threading.Thread | None = None

    try:
        if not args.smoke_test and _probe_existing_dubber(client_host, port):
            print(f"[yt-tech-dubber] Attached to running server at http://{client_host}:{port}")
        else:
            if not args.smoke_test and _is_port_open(client_host, port):
                fallback_port = _pick_free_port(bind_host)
                print(
                    f"[yt-tech-dubber] Port {port} is busy; using http://{client_host}:{fallback_port}. "
                    "Update serverUrl in the Chrome Extension popup if using it simultaneously."
                )
                port = fallback_port
            # log_config=None prevents Uvicorn's formatter from crashing on sys.stdout.isatty() in --noconsole builds
            config = uvicorn.Config(
                studio_app,
                host=bind_host,
                port=port,
                log_level="warning",
                log_config=None,
            )
            server = uvicorn.Server(config)
            server_thread = threading.Thread(target=server.run, name="yt-dubber-server", daemon=True)
            server_thread.start()
            if not _wait_for_server(client_host, port, timeout=45.0):
                raise RuntimeError(f"Timed out waiting for Studio server on http://{client_host}:{port}")

        url = f"http://{client_host}:{port}"
        log_event(
            "desktop",
            f"Started {APP_DISPLAY_NAME} v{APP_VERSION}",
            extra={"url": url, "frozen": is_frozen(), "smoke_test": args.smoke_test},
        )
        if args.smoke_test:
            return _run_smoke_test(url)

        if args.browser:
            webbrowser.open(url)
            if server_thread is not None:
                print(f"[yt-tech-dubber] Serving {url} — press Ctrl+C to stop.")
                while server_thread.is_alive():
                    server_thread.join(timeout=0.5)
        elif args.app_window:
            if not _launch_app_mode_browser(url):
                webbrowser.open(url)
        else:
            if not detect_webview2().installed:
                print(
                    f"[{APP_DISPLAY_NAME}] Edge WebView2 not detected; opening browser UI to auto-install dependencies."
                )
                if not _launch_app_mode_browser(url):
                    webbrowser.open(url)
            else:
                try:
                    _launch_pywebview(url)
                except Exception as exc:
                    print(f"[{APP_DISPLAY_NAME}] pywebview unavailable ({exc}); falling back to app window.")
                    if not _launch_app_mode_browser(url):
                        webbrowser.open(url)
        return 0
    except KeyboardInterrupt:
        return 0
    except Exception as exc:
        tb = traceback.format_exc()
        log_issue("desktop", f"Fatal startup error: {exc}", exc=exc)
        print(redact_secrets(tb), file=sys.stderr, flush=True)
        if not args.smoke_test and is_frozen():
            _show_error_dialog(
                f"Failed to start {APP_DISPLAY_NAME}:\n{exc}\n\nLog: {get_log_file_path()}"
            )
        return 1
    finally:
        if server is not None:
            server.should_exit = True
        if server_thread is not None and server_thread.is_alive():
            server_thread.join(timeout=3.0)


if __name__ == "__main__":
    raise SystemExit(main())
