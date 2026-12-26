"""Native Windows Desktop Studio launcher for yt-tech-dubber v2."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

import uvicorn

from live_server import APP_VERSION, DEFAULT_LIVE_HOST, DEFAULT_LIVE_PORT, app as studio_app

WINDOW_TITLE = "yt-tech-dubber Studio"
DEFAULT_WIDTH = 1440
DEFAULT_HEIGHT = 920
MIN_WIDTH = 1024
MIN_HEIGHT = 680
BG_COLOR = "#111110"

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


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
            return data.get("status") == "ok" and data.get("app") == "yt-tech-dubber"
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
    # Dedicated user-data-dir ensures Chromium spawns an independent window process
    # so proc.wait() does not return early when another browser window is already open.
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


def main(argv: list[str] | None = None) -> None:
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
    args = parser.parse_args(argv)

    bind_host = args.host
    client_host = _normalize_client_host(bind_host)
    port = args.port
    server: uvicorn.Server | None = None
    server_thread: threading.Thread | None = None

    if _probe_existing_dubber(client_host, port):
        print(f"[yt-tech-dubber] Attached to running server at http://{client_host}:{port}")
    else:
        if _is_port_open(client_host, port):
            fallback_port = _pick_free_port(bind_host)
            print(
                f"[yt-tech-dubber] Port {port} is busy; using http://{client_host}:{fallback_port}. "
                "Update serverUrl in the Chrome Extension popup if using it simultaneously."
            )
            port = fallback_port
        config = uvicorn.Config(studio_app, host=bind_host, port=port, log_level="warning")
        server = uvicorn.Server(config)
        server_thread = threading.Thread(target=server.run, name="yt-dubber-server", daemon=True)
        server_thread.start()
        if not _wait_for_server(client_host, port, timeout=12.0):
            raise RuntimeError(f"Timed out waiting for Studio server on http://{client_host}:{port}")

    url = f"http://{client_host}:{port}"
    try:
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
            try:
                _launch_pywebview(url)
            except Exception as exc:
                print(f"[yt-tech-dubber] pywebview unavailable ({exc}); falling back to app window.")
                if not _launch_app_mode_browser(url):
                    webbrowser.open(url)
    except KeyboardInterrupt:
        pass
    finally:
        if server is not None:
            server.should_exit = True
        if server_thread is not None and server_thread.is_alive():
            server_thread.join(timeout=3.0)


if __name__ == "__main__":
    main()
