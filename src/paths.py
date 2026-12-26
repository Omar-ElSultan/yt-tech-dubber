"""Frozen-safe filesystem path discovery and bundled binary PATH configuration."""

from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path

from dotenv import load_dotenv

APP_FOLDER_NAME = "yt-tech-dubber"
_REPO_ROOT = Path(__file__).resolve().parent.parent


def is_frozen() -> bool:
    """Return True when running inside a PyInstaller frozen executable."""
    return bool(getattr(sys, "frozen", False))


def get_bundle_dir() -> Path:
    """Return the read-only bundle directory containing packed assets (web/, etc.)."""
    if is_frozen():
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass).resolve()
        return Path(sys.executable).resolve().parent
    return _REPO_ROOT


def get_app_dir() -> Path:
    """Return the directory holding the executable (frozen) or repository root (dev)."""
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return _REPO_ROOT


def get_web_dir() -> Path:
    """Locate the Studio frontend web/ directory in both dev and frozen builds."""
    bundled = get_bundle_dir() / "web"
    if bundled.exists():
        return bundled
    return get_app_dir() / "web"


def _is_dir_writable(path: Path) -> bool:
    probe = path / f".ytd_perm_{uuid.uuid4().hex}"
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return True
    except Exception:
        probe.unlink(missing_ok=True)
        return False


def get_user_data_dir() -> Path:
    """Return writable user data dir (portable next to .exe when writable, else %LOCALAPPDATA%)."""
    if not is_frozen():
        return _REPO_ROOT

    app_dir = get_app_dir()
    if _is_dir_writable(app_dir):
        return app_dir

    local_app_data = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
    if local_app_data:
        fallback = Path(local_app_data) / APP_FOLDER_NAME
    else:
        fallback = Path.home() / f".{APP_FOLDER_NAME}"
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


def get_env_file_path() -> Path:
    """Return the .env file path inside the writable user data directory."""
    return get_user_data_dir() / ".env"


def get_default_output_dir() -> Path:
    """Return the default outputs/ directory inside the writable user data directory."""
    return get_user_data_dir() / "outputs"


def get_log_file_path() -> Path:
    """Return the runtime log path used in windowed frozen builds."""
    return get_user_data_dir() / "yt-tech-dubber.log"


def configure_bundled_binaries() -> list[Path]:
    """Prepend bundled bin/ directories to PATH and load the active .env file."""
    added: list[Path] = []
    candidates = [get_app_dir() / "bin", get_bundle_dir() / "bin"]
    seen: set[str] = set()
    existing_parts = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
    existing_norm = {os.path.normcase(os.path.normpath(p)) for p in existing_parts}

    prepend: list[str] = []
    for cand in candidates:
        if not cand.exists() or not cand.is_dir():
            continue
        resolved = str(cand.resolve())
        norm = os.path.normcase(os.path.normpath(resolved))
        if norm in seen:
            continue
        seen.add(norm)
        added.append(Path(resolved))
        if norm not in existing_norm:
            prepend.append(resolved)

    if prepend:
        os.environ["PATH"] = os.pathsep.join(prepend + existing_parts)

    env_path = get_env_file_path()
    if env_path.exists():
        load_dotenv(dotenv_path=env_path, override=False)
    else:
        load_dotenv(override=False)

    return added
