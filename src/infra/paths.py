"""Frozen-safe filesystem path discovery and bundled/managed binary PATH configuration."""

from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path

APP_DISPLAY_NAME = "Omar ElSultan dubber"
APP_SLUG = "omar-elsultan-dubber"
APP_VERSION = "2.2.0"
APP_FOLDER_NAME = APP_DISPLAY_NAME
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent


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


def get_chrome_extension_dir() -> Path:
    """Locate the bundled chrome_extension/ folder in both installed and dev layouts."""
    app_ext = get_app_dir() / "chrome_extension"
    if app_ext.exists():
        return app_ext
    bundle_ext = get_bundle_dir() / "chrome_extension"
    if bundle_ext.exists():
        return bundle_ext
    return app_ext


def _is_dir_writable(path: Path) -> bool:
    probe = path / f".oes_perm_{uuid.uuid4().hex}"
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return True
    except Exception:
        probe.unlink(missing_ok=True)
        return False


def get_user_data_dir() -> Path:
    """Return writable user data directory.

    - Dev mode: repository root.
    - Frozen portable mode (marker file `.portable` beside exe and writable): exe directory.
    - Frozen installed mode (default): `%LOCALAPPDATA%\\Omar ElSultan dubber`.
    """
    if not is_frozen():
        return _REPO_ROOT

    app_dir = get_app_dir()
    if (app_dir / ".portable").exists() and _is_dir_writable(app_dir):
        return app_dir

    local_app_data = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
    if local_app_data:
        target = Path(local_app_data) / APP_FOLDER_NAME
    else:
        target = Path.home() / f".{APP_SLUG}"
    target.mkdir(parents=True, exist_ok=True)
    return target


def get_managed_bin_dir() -> Path:
    """Return the writable directory where auto-downloaded tools (ffmpeg/ffprobe) live."""
    return get_user_data_dir() / "bin"


def get_env_file_path() -> Path:
    """Return the .env file path inside the writable user data directory."""
    return get_user_data_dir() / ".env"


def get_default_output_dir() -> Path:
    """Return the default exported media directory."""
    if not is_frozen():
        return _REPO_ROOT / "outputs"

    videos_root = Path.home() / "Videos" / APP_FOLDER_NAME
    if _is_dir_writable(videos_root):
        return videos_root
    return get_user_data_dir() / "outputs"


def get_logs_dir() -> Path:
    """Return the persistent directory holding runtime and issue logs."""
    return get_user_data_dir() / "logs"


def get_log_file_path() -> Path:
    """Return the runtime log path used in both dev and windowed frozen builds."""
    return get_logs_dir() / "app.log"


def get_issues_log_path() -> Path:
    """Return the human-readable issues & solutions journal path."""
    return get_logs_dir() / "issues.log"


def get_events_log_path() -> Path:
    """Return the structured JSONL events log path."""
    return get_logs_dir() / "events.jsonl"


def get_issue_registry_path() -> Path:
    """Return the deduplicated recurring-issues registry JSON path."""
    return get_logs_dir() / "issue_registry.json"


def get_improvement_report_path() -> Path:
    """Return the exported sanitized Markdown improvement report path."""
    return get_logs_dir() / "improvement_report.md"


def configure_bundled_binaries() -> list[Path]:
    """Prepend managed and bundled bin/ directories to PATH and load the active .env file."""
    added: list[Path] = []
    candidates = [get_managed_bin_dir(), get_app_dir() / "bin", get_bundle_dir() / "bin"]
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

    from src.infra.secrets_store import load_app_env

    load_app_env(
        env_path=get_env_file_path(),
        override=False,
        migrate_plaintext=is_frozen(),
    )

    return added
