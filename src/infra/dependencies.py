"""Automatic runtime dependency detector and installer for Omar ElSultan dubber."""

from __future__ import annotations

import importlib.util
import os
import shutil
import ssl
import subprocess
import sys
import tempfile
import threading
import urllib.request
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from src.infra import paths as _paths

FFMPEG_MIRRORS: tuple[str, ...] = (
    "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip",
    "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip",
)
WEBVIEW2_BOOTSTRAPPER_URL = "https://go.microsoft.com/fwlink/p/?LinkId=2124703"
WEBVIEW2_CLIENT_GUID = "{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"
_MIN_REAL_FFMPEG_BYTES = 1 * 1024 * 1024
_DOWNLOAD_CHUNK_BYTES = 64 * 1024
_USER_AGENT = "OmarElSultanDubber/2.1"


class DependencyInstallError(RuntimeError):
    """Raised when downloading or installing a required runtime dependency fails."""


class DependencyCancelledError(DependencyInstallError):
    """Raised when a user cancels an active dependency installation."""


@dataclass(frozen=True)
class ToolStatus:
    """Detection snapshot for a single runtime dependency."""

    id: str
    name: str
    required: bool
    installed: bool
    version: str
    path: str
    source: str
    auto_installable: bool
    note: str = ""


@dataclass
class DependencyInstallState:
    """Mutable background installation state exposed to the Desktop UI."""

    running: bool = False
    stage: str = "idle"
    current_tool: str = ""
    progress: float = 0.0
    message: str = ""
    error: str | None = None
    installed_tools: list[str] = field(default_factory=list)


def _build_ssl_context() -> ssl.SSLContext:
    """Build a certifi-backed SSL context so HTTPS downloads succeed in frozen PyInstaller builds."""
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def _parse_ffmpeg_version_line(output: str) -> str:
    first = (output or "").splitlines()
    if not first:
        return ""
    line = first[0].strip()
    parts = line.split()
    if len(parts) >= 3 and parts[1].lower() == "version":
        return parts[2]
    return line[:48]


def _run_tool_version(exe_path: Path) -> str:
    kwargs: dict[str, Any] = {
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "timeout": 8,
    }
    if sys.platform == "win32":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        proc = subprocess.run([str(exe_path), "-version"], **kwargs)
        if proc.returncode != 0:
            return ""
        return _parse_ffmpeg_version_line(proc.stdout or proc.stderr)
    except Exception:
        return ""


def _binary_exe_name(stem: str) -> str:
    return f"{stem}.exe" if sys.platform == "win32" else stem


def detect_ffmpeg_tool(
    binary_stem: str,
    *,
    managed_bin_dir: Path | None = None,
) -> ToolStatus:
    """Detect ffmpeg or ffprobe in managed bin dir first, then PATH."""
    exe_name = _binary_exe_name(binary_stem)
    display_name = "FFmpeg" if binary_stem == "ffmpeg" else "FFprobe"
    bin_dir = (managed_bin_dir or _paths.get_managed_bin_dir()).resolve()
    managed_path = bin_dir / exe_name

    if managed_path.exists() and managed_path.is_file() and managed_path.stat().st_size >= _MIN_REAL_FFMPEG_BYTES:
        ver = _run_tool_version(managed_path)
        if ver:
            return ToolStatus(
                id=binary_stem,
                name=display_name,
                required=True,
                installed=True,
                version=ver,
                path=str(managed_path),
                source="managed",
                auto_installable=True,
            )

    found = shutil.which(exe_name) or shutil.which(binary_stem)
    if found:
        found_path = Path(found).resolve()
        ver = _run_tool_version(found_path)
        if ver:
            src = "managed" if found_path.parent == bin_dir else "system"
            return ToolStatus(
                id=binary_stem,
                name=display_name,
                required=True,
                installed=True,
                version=ver,
                path=str(found_path),
                source=src,
                auto_installable=True,
            )

    return ToolStatus(
        id=binary_stem,
        name=display_name,
        required=True,
        installed=False,
        version="",
        path="",
        source="missing",
        auto_installable=True,
        note="مطلوب لدمج الفيديو والصوت والترجمة",
    )


def detect_webview2() -> ToolStatus:
    """Detect Microsoft Edge WebView2 Runtime on Windows via registry."""
    if sys.platform != "win32":
        return ToolStatus(
            id="webview2",
            name="Edge WebView2",
            required=False,
            installed=True,
            version="N/A",
            path="",
            source="system",
            auto_installable=False,
        )

    import winreg

    subkeys = (
        rf"SOFTWARE\Microsoft\EdgeUpdate\Clients\{WEBVIEW2_CLIENT_GUID}",
        rf"SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{WEBVIEW2_CLIENT_GUID}",
    )
    for hive in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
        for subkey in subkeys:
            try:
                with winreg.OpenKey(hive, subkey) as key:
                    version, _ = winreg.QueryValueEx(key, "pv")
                    ver_str = str(version or "").strip()
                    if ver_str and ver_str != "0.0.0.0":
                        return ToolStatus(
                            id="webview2",
                            name="Edge WebView2",
                            required=True,
                            installed=True,
                            version=ver_str,
                            path="",
                            source="system",
                            auto_installable=True,
                        )
            except OSError:
                continue

    return ToolStatus(
        id="webview2",
        name="Edge WebView2",
        required=True,
        installed=False,
        version="",
        path="",
        source="missing",
        auto_installable=True,
        note="مطلوب لعرض نافذة سطح المكتب الأصلية",
    )


def detect_ytdlp() -> ToolStatus:
    """Detect bundled yt-dlp Python module availability and version."""
    spec = importlib.util.find_spec("yt_dlp")
    if spec is None:
        return ToolStatus(
            id="ytdlp",
            name="yt-dlp",
            required=True,
            installed=False,
            version="",
            path="",
            source="missing",
            auto_installable=False,
            note="يجب تضمينه في الحزمة",
        )
    version = ""
    try:
        import yt_dlp.version as ytdlp_ver

        version = str(getattr(ytdlp_ver, "__version__", "") or "")
    except Exception:
        version = "installed"
    return ToolStatus(
        id="ytdlp",
        name="yt-dlp",
        required=True,
        installed=True,
        version=version,
        path="",
        source="bundled",
        auto_installable=False,
    )


def scan_dependencies(*, managed_bin_dir: Path | None = None) -> dict[str, Any]:
    """Scan all required runtime dependencies and return a structured report."""
    bin_dir = (managed_bin_dir or _paths.get_managed_bin_dir()).resolve()
    tools = [
        detect_ffmpeg_tool("ffmpeg", managed_bin_dir=bin_dir),
        detect_ffmpeg_tool("ffprobe", managed_bin_dir=bin_dir),
        detect_ytdlp(),
        detect_webview2(),
    ]
    missing_ids = [t.id for t in tools if t.required and not t.installed]
    return {
        "all_ready": len(missing_ids) == 0,
        "missing_ids": missing_ids,
        "tools": [asdict(t) for t in tools],
        "managed_bin_dir": str(bin_dir),
    }


def _download_file_stream(
    url: str,
    dest: Path,
    *,
    on_progress: Callable[[float, str], None] | None = None,
    cancel_event: threading.Event | None = None,
    timeout: float = 30.0,
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(f".{dest.name}.part")
    tmp_path.unlink(missing_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    ssl_ctx = _build_ssl_context()

    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ssl_ctx) as resp:
            total_raw = resp.headers.get("Content-Length")
            total = int(total_raw) if total_raw and total_raw.isdigit() else 0
            downloaded = 0
            with tmp_path.open("wb") as fh:
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        raise DependencyCancelledError("تم إلغاء تحميل الأداة.")
                    chunk = resp.read(_DOWNLOAD_CHUNK_BYTES)
                    if not chunk:
                        break
                    fh.write(chunk)
                    downloaded += len(chunk)
                    if on_progress is not None:
                        if total > 0:
                            frac = min(1.0, downloaded / float(total))
                            msg = (
                                f"جاري التحميل {downloaded / (1024 * 1024):.1f} / "
                                f"{total / (1024 * 1024):.1f} MB"
                            )
                        else:
                            frac = 0.0
                            msg = f"جاري التحميل {downloaded / (1024 * 1024):.1f} MB"
                        on_progress(frac, msg)
        tmp_path.replace(dest)
        return dest
    except DependencyCancelledError:
        tmp_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        tmp_path.unlink(missing_ok=True)
        raise DependencyInstallError(f"فشل التحميل من {url}: {exc}") from exc


def _extract_ffmpeg_binaries(
    zip_path: Path,
    managed_bin_dir: Path,
    *,
    verify_binaries: bool = True,
) -> tuple[Path, Path]:
    """Safely extract ONLY ffmpeg.exe and ffprobe.exe by basename (zip-slip immune)."""
    managed_bin_dir.mkdir(parents=True, exist_ok=True)
    targets = {"ffmpeg.exe": None, "ffprobe.exe": None}

    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            normalized = info.filename.replace("\\", "/")
            # Reject any zip entry trying to escape directory or missing name
            if ".." in normalized.split("/"):
                continue
            base = os.path.basename(normalized).lower()
            if base in targets and targets[base] is None:
                targets[base] = info

        missing = [name for name, item in targets.items() if item is None]
        if missing:
            raise DependencyInstallError(f"الأرشيف لا يحتوي على الملفات المطلوبة: {', '.join(missing)}")

        extracted: dict[str, Path] = {}
        for name, member in targets.items():
            assert member is not None
            final_path = managed_bin_dir / name
            tmp_path = managed_bin_dir / f".{name}.tmp"
            tmp_path.unlink(missing_ok=True)
            try:
                with zf.open(member, "r") as src, tmp_path.open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=_DOWNLOAD_CHUNK_BYTES)
                if verify_binaries and tmp_path.stat().st_size < _MIN_REAL_FFMPEG_BYTES:
                    raise DependencyInstallError(f"حجم {name} المستخرج غير صالح.")
                tmp_path.replace(final_path)
                extracted[name] = final_path
            except Exception:
                tmp_path.unlink(missing_ok=True)
                raise

    if verify_binaries:
        for name, exe in extracted.items():
            if not _run_tool_version(exe):
                raise DependencyInstallError(f"تعذّر التحقق من تشغيل {name} بعد التثبيت.")

    return extracted["ffmpeg.exe"], extracted["ffprobe.exe"]


def install_ffmpeg_suite(
    managed_bin_dir: Path | None = None,
    *,
    mirrors: tuple[str, ...] = FFMPEG_MIRRORS,
    on_progress: Callable[[str, float, str], None] | None = None,
    cancel_event: threading.Event | None = None,
    downloader: Callable[..., Path] | None = None,
    verify_binaries: bool = True,
) -> tuple[Path, Path]:
    """Download official FFmpeg + FFprobe archive with mirror fallback and install into managed bin/."""
    bin_dir = (managed_bin_dir or _paths.get_managed_bin_dir()).resolve()
    bin_dir.mkdir(parents=True, exist_ok=True)
    dl_fn = downloader or _download_file_stream
    tmp_dir = Path(tempfile.mkdtemp(prefix="oes_ffmpeg_"))
    zip_path = tmp_dir / "ffmpeg.zip"
    errors: list[str] = []

    try:
        downloaded: Path | None = None
        for idx, url in enumerate(mirrors, start=1):
            if cancel_event is not None and cancel_event.is_set():
                raise DependencyCancelledError("تم إلغاء تثبيت FFmpeg.")
            try:
                if on_progress is not None:
                    on_progress("downloading", 0.02, f"تحميل FFmpeg (مصدر {idx}/{len(mirrors)})")

                def _dl_cb(frac: float, msg: str) -> None:
                    if on_progress is not None:
                        on_progress("downloading", frac * 0.80, f"FFmpeg: {msg}")

                downloaded = dl_fn(
                    url,
                    zip_path,
                    on_progress=_dl_cb,
                    cancel_event=cancel_event,
                )
                break
            except DependencyCancelledError:
                raise
            except Exception as exc:
                errors.append(f"{url}: {exc}")

        if downloaded is None:
            raise DependencyInstallError(
                "تعذّر تحميل FFmpeg من كل المصادر: " + " | ".join(errors)
            )

        if cancel_event is not None and cancel_event.is_set():
            raise DependencyCancelledError("تم إلغاء تثبيت FFmpeg.")

        if on_progress is not None:
            on_progress("extracting", 0.84, "فك ضغط وتثبيت ffmpeg و ffprobe")
        ffmpeg_exe, ffprobe_exe = _extract_ffmpeg_binaries(
            downloaded, bin_dir, verify_binaries=verify_binaries
        )
        _paths.configure_bundled_binaries()
        if on_progress is not None:
            on_progress("verifying", 0.98, "تم التحقق من FFmpeg و FFprobe بنجاح")
        return ffmpeg_exe, ffprobe_exe
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def install_webview2(
    *,
    temp_dir: Path | None = None,
    url: str = WEBVIEW2_BOOTSTRAPPER_URL,
    on_progress: Callable[[str, float, str], None] | None = None,
    cancel_event: threading.Event | None = None,
    downloader: Callable[..., Path] | None = None,
) -> None:
    """Download and silently install Microsoft Edge WebView2 Runtime on Windows."""
    if sys.platform != "win32":
        return
    dl_fn = downloader or _download_file_stream
    work_dir = temp_dir or Path(tempfile.mkdtemp(prefix="oes_wv2_"))
    work_dir.mkdir(parents=True, exist_ok=True)
    setup_exe = work_dir / "MicrosoftEdgeWebview2Setup.exe"
    try:
        if on_progress is not None:
            on_progress("downloading", 0.05, "تحميل Microsoft Edge WebView2 Runtime")

        def _dl_cb(frac: float, msg: str) -> None:
            if on_progress is not None:
                on_progress("downloading", frac * 0.50, f"WebView2: {msg}")

        dl_fn(url, setup_exe, on_progress=_dl_cb, cancel_event=cancel_event)

        if cancel_event is not None and cancel_event.is_set():
            raise DependencyCancelledError("تم إلغاء تثبيت WebView2.")

        if on_progress is not None:
            on_progress("installing", 0.60, "تثبيت WebView2 بصمت")
        kwargs: dict[str, Any] = {
            "capture_output": True,
            "timeout": 300,
        }
        if sys.platform == "win32":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.run([str(setup_exe), "/silent", "/install"], **kwargs)
        if proc.returncode != 0:
            raise DependencyInstallError(f"فشل تثبيت WebView2 (كود {proc.returncode}).")
        if not detect_webview2().installed:
            raise DependencyInstallError("انتهى التثبيت لكن WebView2 غير ظاهر في النظام.")
        if on_progress is not None:
            on_progress("verifying", 0.98, "تم تثبيت WebView2 بنجاح")
    finally:
        if temp_dir is None:
            shutil.rmtree(work_dir, ignore_errors=True)
        else:
            setup_exe.unlink(missing_ok=True)


class DependencyManager:
    """Thread-safe coordinator that scans and auto-installs missing runtime tools."""

    def __init__(
        self,
        *,
        managed_bin_dir: Path | None = None,
        scan_fn: Callable[..., dict[str, Any]] = scan_dependencies,
        ffmpeg_installer: Callable[..., tuple[Path, Path]] = install_ffmpeg_suite,
        webview2_installer: Callable[..., None] = install_webview2,
    ) -> None:
        self._managed_bin_dir = managed_bin_dir
        self._scan_fn = scan_fn
        self._ffmpeg_installer = ffmpeg_installer
        self._webview2_installer = webview2_installer
        self._lock = threading.Lock()
        self._state = DependencyInstallState()
        self._cancel_event = threading.Event()
        self._thread: threading.Thread | None = None

    def _effective_bin_dir(self) -> Path:
        return (self._managed_bin_dir or _paths.get_managed_bin_dir()).resolve()

    def get_snapshot(self) -> dict[str, Any]:
        report = self._scan_fn(managed_bin_dir=self._effective_bin_dir())
        with self._lock:
            state_dict = asdict(self._state)
        return {**report, "install": state_dict}

    def start_install_missing(self, *, force_tools: list[str] | None = None) -> dict[str, Any]:
        with self._lock:
            if self._state.running:
                return self._snapshot_locked()
            self._cancel_event = threading.Event()
            cancel_ev = self._cancel_event
            self._state = DependencyInstallState(
                running=True,
                stage="checking",
                progress=0.02,
                message="فحص الأدوات الناقصة",
            )

        thread = threading.Thread(
            target=self._run_install,
            args=(cancel_ev, force_tools),
            name="oes-dep-installer",
            daemon=True,
        )
        with self._lock:
            self._thread = thread
        thread.start()
        return self.get_snapshot()

    def _snapshot_locked(self) -> dict[str, Any]:
        report = self._scan_fn(managed_bin_dir=self._effective_bin_dir())
        return {**report, "install": asdict(self._state)}

    def _set_state(
        self,
        *,
        stage: str | None = None,
        current_tool: str | None = None,
        progress: float | None = None,
        message: str | None = None,
        error: str | None = None,
        running: bool | None = None,
    ) -> None:
        with self._lock:
            if stage is not None:
                self._state.stage = stage
            if current_tool is not None:
                self._state.current_tool = current_tool
            if progress is not None:
                self._state.progress = round(max(0.0, min(1.0, progress)), 3)
            if message is not None:
                self._state.message = message
            if error is not None:
                self._state.error = error
            if running is not None:
                self._state.running = running

    def _run_install(self, cancel_ev: threading.Event, force_tools: list[str] | None) -> None:
        try:
            report = self._scan_fn(managed_bin_dir=self._effective_bin_dir())
            missing = set(force_tools or report.get("missing_ids", []))
            steps: list[str] = []
            if "ffmpeg" in missing or "ffprobe" in missing:
                steps.append("ffmpeg")
            if "webview2" in missing and sys.platform == "win32":
                steps.append("webview2")

            if not steps:
                self._set_state(
                    running=False,
                    stage="done",
                    current_tool="",
                    progress=1.0,
                    message="كل الأدوات الأساسية مثبتة وجاهزة.",
                    error=None,
                )
                return

            installed_now: list[str] = []
            step_count = len(steps)
            for idx, step in enumerate(steps):
                if cancel_ev.is_set():
                    raise DependencyCancelledError("تم إلغاء تثبيت الأدوات.")
                base = idx / float(step_count)
                span = 1.0 / float(step_count)

                def _cb(stage: str, frac: float, msg: str, _b: float = base, _s: float = span, _t: str = step) -> None:
                    self._set_state(
                        stage=stage,
                        current_tool=_t,
                        progress=_b + _s * frac,
                        message=msg,
                    )

                if step == "ffmpeg":
                    self._set_state(stage="downloading", current_tool="ffmpeg", message="تجهيز تحميل FFmpeg")
                    self._ffmpeg_installer(
                        self._effective_bin_dir(),
                        on_progress=_cb,
                        cancel_event=cancel_ev,
                    )
                    installed_now.extend(["ffmpeg", "ffprobe"])
                elif step == "webview2":
                    self._set_state(stage="downloading", current_tool="webview2", message="تجهيز تحميل WebView2")
                    self._webview2_installer(
                        on_progress=_cb,
                        cancel_event=cancel_ev,
                    )
                    installed_now.append("webview2")

            with self._lock:
                self._state.installed_tools = installed_now
                self._state.running = False
                self._state.stage = "done"
                self._state.current_tool = ""
                self._state.progress = 1.0
                self._state.message = "تم تحميل وتثبيت الأدوات المطلوبة بنجاح."
                self._state.error = None
        except DependencyCancelledError as exc:
            self._set_state(
                running=False,
                stage="cancelled",
                current_tool="",
                message=str(exc),
                error=None,
            )
        except Exception as exc:
            self._set_state(
                running=False,
                stage="error",
                current_tool="",
                message=f"فشل تثبيت الأدوات: {exc}",
                error=str(exc),
            )

    def cancel(self) -> dict[str, Any]:
        with self._lock:
            self._cancel_event.set()
            if self._state.running:
                self._state.stage = "cancelled"
                self._state.message = "جاري إلغاء التثبيت..."
        return self.get_snapshot()

    def close(self) -> None:
        with self._lock:
            self._cancel_event.set()
            t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=2.0)
