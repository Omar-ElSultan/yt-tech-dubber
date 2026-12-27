"""Build the full Windows setup installer: dist/OmarElSultanDubber-v2.2-Setup.exe."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
APP_NAME = "Omar ElSultan dubber"
APP_VERSION = "2.2.0"
DIST_ROOT = REPO_ROOT / "dist"
BUILD_ROOT = REPO_ROOT / "build"
APP_DIST_DIR = DIST_ROOT / APP_NAME
ICON_PATH = REPO_ROOT / "assets" / "app_icon.ico"
ISS_PATH = REPO_ROOT / "installer" / "OmarElSultanDubber.iss"
SETUP_EXE_PATH = DIST_ROOT / "OmarElSultanDubber-v2.2-Setup.exe"

FORBIDDEN_SECRET_PREFIXES: tuple[str, ...] = (
    "AQ.Ab8",
    "AIza",
    "gsk_",
    "sk-proj-",
    "sk-or-v1-",
    "nvapi-",
    "fai_",
    "enc:dpapi:",
    "enc:fernet:",
)

EXCLUDED_MODULES: tuple[str, ...] = (
    "gradio",
    "gradio_client",
    "pandas",
    "PIL",
    "pytest",
    "tkinter",
    "matplotlib",
    "scipy",
    "huggingface_hub",
    "IPython",
    "edge_tts",
    "openai",
)

HIDDEN_IMPORTS: tuple[str, ...] = (
    "uvicorn.logging",
    "uvicorn.loops.auto",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan.on",
    "email.mime.text",
    "email.mime.multipart",
    "webview.platforms.edgechromium",
    "cryptography.fernet",
    "src.infra.secrets_store",
    "src.infra.diagnostics",
    "ctypes.wintypes",
    "winreg",
    "certifi",
)


def generate_app_icon(icon_path: Path) -> Path:
    """Create a crisp multi-size unslop studio icon (#111110 rounded square + #D97706 mic glyph)."""
    from PIL import Image, ImageDraw

    icon_path.parent.mkdir(parents=True, exist_ok=True)
    size = 256
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Matte warm-charcoal tile with subtle hairline border
    draw.rounded_rectangle(
        [(8, 8), (size - 8, size - 8)],
        radius=52,
        fill=(17, 17, 16, 255),
        outline=(58, 57, 52, 255),
        width=6,
    )

    amber = (217, 119, 6, 255)
    # Microphone capsule
    draw.rounded_rectangle([(96, 50), (160, 146)], radius=32, fill=amber)
    # Inner subtle cutout bars for broadcast feel
    draw.rounded_rectangle([(112, 74), (144, 82)], radius=4, fill=(17, 17, 16, 255))
    draw.rounded_rectangle([(112, 96), (144, 104)], radius=4, fill=(17, 17, 16, 255))
    # Stand cradle arc
    draw.arc([(72, 92), (184, 180)], start=0, end=180, fill=amber, width=14)
    # Stem & base
    draw.line([(128, 176), (128, 208)], fill=amber, width=14)
    draw.rounded_rectangle([(96, 202), (160, 214)], radius=6, fill=amber)

    img.save(
        icon_path,
        format="ICO",
        sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )
    return icon_path

QUICKSTART_AR = """Omar ElSultan dubber v2.2 — نسخة Google AI Studio

1. بعد التثبيت، افتح البرنامج من اختصار سطح المكتب أو قائمة Start.
2. يفحص البرنامج تلقائياً الأدوات المطلوبة (FFmpeg و FFprobe و Microsoft Edge WebView2):
   - إذا كانت أي أداة غير موجودة على جهازك، يحمّلها ويثبّتها تلقائياً مع شريط تقدم واضح داخل التطبيق.
3. أضف مفتاح Google AI Studio API المجاني من داخل التطبيق:
   - اضغط أيقونة الإعدادات (أعلى اليسار) -> قسم "مفاتيح Google AI Studio API".
   - احصل على مفتاح مجاني من: https://aistudio.google.com/apikey
   - يمكنك إضافة حتى 3 مفاتيح من مشاريع مختلفة للتبديل التلقائي ومضاعفة الحصة اليومية للصوت.
   - اضغط "حفظ المفاتيح". تُحفظ مفاتيحك محلياً بشكل مشفّر (Windows DPAPI) داخل %LOCALAPPDATA%\\Omar ElSultan dubber\\.env.
4. تقليل استهلاك الحصة:
   - في تبويب "التحميل والدمج"، يتم تجميع الفيديو في دفعات ~2 دقيقة لتقليل استهلاك حصة Gemini TTS نحو 6 أضعاف، مع تقسيم الترجمة (.srt) تلقائياً لجمل متزامنة.
5. سجل المشاكل والتحسين المستمر:
   - يُحفظ تلقائياً في %LOCALAPPDATA%\\Omar ElSultan dubber\\logs\\ (app.log و issues.log و events.jsonl و issue_registry.json).
   - يمكنك عرض المشاكل المتكررة مع السبب والحل المقترح، ونسخ أو حفظ تقرير التحسين (improvement_report.md) من داخل الإعدادات -> زر "عرض سجل المشاكل".
   - يمكنك أيضاً فتح المجلد بضغطة واحدة من زر "فتح مجلد اللوجز".
6. المخرجات (الفيديوهات والملفات الصوتية والترجمة) تُحفظ افتراضياً في:
   Videos\\Omar ElSultan dubber
7. إضافة Chrome (اختيارية):
   - افتح chrome://extensions -> فعّل Developer mode -> Load unpacked -> اختر مجلد chrome_extension
     (يمكنك فتحه بضغطة واحدة من زر "مجلد إضافة Chrome" داخل إعدادات التطبيق).
"""


def find_iscc() -> Path:
    candidates = [
        shutil.which("ISCC"),
        shutil.which("iscc"),
        str(Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Inno Setup 6" / "ISCC.exe"),
        r"C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
        r"C:\Program Files\Inno Setup 6\ISCC.exe",
    ]
    for cand in candidates:
        if cand and Path(cand).exists():
            return Path(cand).resolve()
    raise FileNotFoundError(
        "Inno Setup 6 compiler (ISCC.exe) not found. Install via: winget install JRSoftware.InnoSetup"
    )


def run_pyinstaller(icon_path: Path) -> None:
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--windowed",
        "--name",
        APP_NAME,
        "--icon",
        str(icon_path),
        "--add-data",
        f"{REPO_ROOT / 'web'};web",
        "--collect-data",
        "certifi",
        "--collect-all",
        "webview",
        "--collect-all",
        "clr_loader",
        "--collect-all",
        "pythonnet",
        "--collect-submodules",
        "yt_dlp",
        "--distpath",
        str(DIST_ROOT),
        "--workpath",
        str(BUILD_ROOT),
        "--specpath",
        str(BUILD_ROOT),
    ]
    for mod in HIDDEN_IMPORTS:
        cmd.extend(["--hidden-import", mod])
    for excl in EXCLUDED_MODULES:
        cmd.extend(["--exclude-module", excl])
    cmd.append(str(REPO_ROOT / "desktop_app.py"))

    print(f"[build_installer] Running PyInstaller for '{APP_NAME}' v{APP_VERSION}...")
    subprocess.run(cmd, check=True, cwd=str(REPO_ROOT))


def ensure_vc_runtime_dlls(app_dir: Path) -> None:
    """Copy missing VC++ runtime DLLs into _internal/ and verify critical runtime binaries."""
    internal_dir = app_dir / "_internal"
    if not internal_dir.is_dir():
        raise RuntimeError(f"Expected PyInstaller _internal directory missing: {internal_dir}")

    sys32 = Path(os.environ.get("SYSTEMROOT", r"C:\Windows")) / "System32"
    existing_lower = {p.name.lower() for p in internal_dir.iterdir() if p.is_file()}
    for dll_name in ("msvcp140.dll", "msvcp140_1.dll"):
        if dll_name.lower() in existing_lower:
            continue
        src = sys32 / dll_name
        if src.is_file():
            shutil.copy2(src, internal_dir / dll_name)
            existing_lower.add(dll_name.lower())

    exe_path = app_dir / f"{APP_NAME}.exe"
    if not exe_path.is_file():
        raise RuntimeError(f"Expected executable missing: {exe_path}")

    required_dlls = ("python314.dll", "python3.dll", "vcruntime140.dll", "vcruntime140_1.dll")
    missing = [name for name in required_dlls if name not in existing_lower]
    if missing:
        raise RuntimeError(
            f"Missing required Python/VC++ runtime DLLs in {internal_dir}: {', '.join(missing)}"
        )
    print("[build_installer] Verified Python & VC++ runtime DLLs in _internal/.")


def copy_installer_extras() -> None:
    ext_dst = APP_DIST_DIR / "chrome_extension"
    if ext_dst.exists():
        shutil.rmtree(ext_dst)
    shutil.copytree(REPO_ROOT / "chrome_extension", ext_dst)

    env_example = REPO_ROOT / ".env.example"
    if env_example.exists():
        shutil.copy2(env_example, APP_DIST_DIR / ".env.example")

    (APP_DIST_DIR / "اقرأني - دليل التشغيل.txt").write_text(QUICKSTART_AR, encoding="utf-8")


def audit_no_secrets(folder: Path) -> None:
    text_exts = {".txt", ".md", ".json", ".js", ".html", ".css", ".py", ".env", ".example", ".cfg", ".ini"}
    for path in folder.rglob("*"):
        if not path.is_file():
            continue
        if path.name.lower() == ".env" or path.name.lower().startswith(".secrets_key"):
            raise RuntimeError(f"SECRET LEAK BLOCKED: found secret file in {path}")
        if path.suffix.lower() in text_exts or path.name == ".env.example":
            content = path.read_text(encoding="utf-8", errors="ignore")
            for prefix in FORBIDDEN_SECRET_PREFIXES:
                if prefix in content:
                    raise RuntimeError(f"SECRET LEAK BLOCKED: found '{prefix}' in {path}")
    print("[build_installer] Secret-leak audit passed (zero .env files or private keys).")


def compile_inno_setup(iscc_path: Path) -> Path:
    SETUP_EXE_PATH.unlink(missing_ok=True)
    print(f"[build_installer] Compiling Inno Setup installer via {iscc_path}...")
    subprocess.run([str(iscc_path), str(ISS_PATH)], check=True, cwd=str(REPO_ROOT))
    if not SETUP_EXE_PATH.exists():
        raise FileNotFoundError(f"Expected setup exe not produced: {SETUP_EXE_PATH}")
    return SETUP_EXE_PATH


def main() -> int:
    iscc_path = find_iscc()
    icon_path = generate_app_icon(ICON_PATH)
    print(f"[build_installer] Using ISCC: {iscc_path}")
    print(f"[build_installer] Generated icon: {icon_path}")

    if APP_DIST_DIR.exists():
        shutil.rmtree(APP_DIST_DIR)

    run_pyinstaller(icon_path)
    ensure_vc_runtime_dlls(APP_DIST_DIR)
    copy_installer_extras()
    audit_no_secrets(APP_DIST_DIR)
    setup_exe = compile_inno_setup(iscc_path)

    size_mb = setup_exe.stat().st_size / (1024 * 1024)
    print(f"\n[build_installer] DONE! Full installer ready: {setup_exe} ({size_mb:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
