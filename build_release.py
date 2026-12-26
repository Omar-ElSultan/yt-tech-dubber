"""Build a zero-setup portable Windows release zip for yt-tech-dubber v2.0."""

from __future__ import annotations

import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent
APP_NAME = "yt-tech-dubber"
APP_VERSION = "2.0"
DIST_ROOT = REPO_ROOT / "dist"
BUILD_ROOT = REPO_ROOT / "build"
APP_DIST_DIR = DIST_ROOT / APP_NAME
RELEASE_ZIP_PATH = DIST_ROOT / f"{APP_NAME}-v{APP_VERSION}-win64.zip"
ICON_PATH = REPO_ROOT / "assets" / "app_icon.ico"

MIN_REAL_FFMPEG_BYTES = 5 * 1024 * 1024  # Avoid copying 392 KB Chocolatey shims
FORBIDDEN_SECRET_PREFIXES = (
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

EXCLUDED_MODULES = (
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

HIDDEN_IMPORTS = (
    "uvicorn.logging",
    "uvicorn.loops.auto",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan.on",
    "email.mime.text",
    "email.mime.multipart",
    "webview.platforms.edgechromium",
    "cryptography.fernet",
    "src.secrets_store",
    "src.diagnostics",
    "ctypes.wintypes",
)

README_AR = """yt-tech-dubber v2.0 — دليل التشغيل السريع

1. فك الضغط بالكامل عن مجلد "yt-tech-dubber" في أي مكان (مثلاً Desktop أو D:\\Apps).
   ملاحظة: لا تشغّل البرنامج من داخل ملف الـ ZIP مباشرة.

2. شغّل البرنامج بالضغط مرتين على:
   yt-tech-dubber.exe
   (لا تحتاج تثبيت Python أو FFmpeg أو yt-dlp — كل الأدوات مدمجة بالكامل داخل المجلد.)

3. إعداد مفتاح Google AI Studio (مرة واحدة فقط):
   - من داخل التطبيق، اضغط أيقونة الإعدادات (أعلى اليسار) -> قسم "مفاتيح Google AI Studio".
   - أضف مفتاح GEMINI_API_KEY المجاني من aistudio.google.com/apikey (يمكنك إضافة حتى 3 مفاتيح:
     GEMINI_API_KEY و GEMINI_API_KEY_2 و GEMINI_API_KEY_3 لمضاعفة الحصة اليومية والتبديل التلقائي).
   - اضغط "حفظ المفاتيح". تُحفظ مفاتيحك مشفّرة محلياً في ملف .env بجانب التطبيق ولا تُرسل لأي طرف آخر.

4. المزايا:
   - المشاهدة المباشرة: الصق رابط YouTube واضغط "تشغيل مباشر".
   - التحميل والدمج: اختر جودة الفيديو (4K/2K/1080p/720p/...) والصيغة (MP4/MKV/WEBM أو MP3/M4A/WAV/OPUS) وادمج الدبلجة والترجمة (.srt).
   - المكتبة: تصفّح ومعاينة جميع الفيديوهات والملفات المصدّرة داخل مجلد outputs\\.

5. إضافة Google Chrome (اختيارية):
   - افتح chrome://extensions
   - فعّل Developer mode
   - اضغط Load unpacked واختر مجلد chrome_extension الموجود هنا.
   - استخدمها أثناء تشغيل التطبيق.

ملاحظة أمان Windows SmartScreen:
قد يعرض Windows رسالة "Windows protected your PC" لأن التطبيق غير موقّع بشهادة تجارية.
اضغط "More info" ثم "Run anyway".
"""


def generate_app_icon(icon_path: Path) -> Path:
    """Create a crisp multi-size unslop studio icon (#111110 rounded square + #D97706 mic glyph)."""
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


def find_real_binary(binary_name: str) -> Path:
    """Locate the real FFmpeg/FFprobe executable (> 5 MB), never a Chocolatey shim."""
    candidates: list[Path] = []
    choco_lib = Path(r"C:\ProgramData\chocolatey\lib")
    if choco_lib.exists():
        for match in sorted(choco_lib.glob(f"ffmpeg*/tools/ffmpeg/bin/{binary_name}")):
            candidates.append(match)

    which_hit = shutil.which(binary_name)
    if which_hit:
        candidates.append(Path(which_hit))

    for cand in candidates:
        if cand.exists() and cand.is_file() and cand.stat().st_size >= MIN_REAL_FFMPEG_BYTES:
            return cand.resolve()

    raise FileNotFoundError(
        f"Could not find a real (>5 MB) {binary_name}. Checked Chocolatey lib and PATH: {candidates}"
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

    print(f"[build_release] Running PyInstaller for {APP_NAME}...")
    subprocess.run(cmd, check=True, cwd=str(REPO_ROOT))


def copy_release_assets(ffmpeg_path: Path, ffprobe_path: Path) -> None:
    bin_dir = APP_DIST_DIR / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    print(f"[build_release] Copying {ffmpeg_path} -> bin/ffmpeg.exe")
    shutil.copy2(ffmpeg_path, bin_dir / "ffmpeg.exe")
    print(f"[build_release] Copying {ffprobe_path} -> bin/ffprobe.exe")
    shutil.copy2(ffprobe_path, bin_dir / "ffprobe.exe")

    ext_dst = APP_DIST_DIR / "chrome_extension"
    if ext_dst.exists():
        shutil.rmtree(ext_dst)
    shutil.copytree(REPO_ROOT / "chrome_extension", ext_dst)

    env_example = REPO_ROOT / ".env.example"
    if env_example.exists():
        shutil.copy2(env_example, APP_DIST_DIR / ".env.example")

    (APP_DIST_DIR / "اقرأني - طريقة التشغيل.txt").write_text(README_AR, encoding="utf-8")


def audit_no_secrets(folder: Path) -> None:
    """Abort build if any .env file or private API key leaked into the release directory."""
    text_exts = {".txt", ".md", ".json", ".js", ".html", ".css", ".py", ".env", ".example", ".cfg", ".ini"}
    for path in folder.rglob("*"):
        if not path.is_file():
            continue
        if path.name.lower() in {".env", ".secrets_key"}:
            raise RuntimeError(f"SECRET LEAK BLOCKED: found secret file in release at {path}")
        if path.suffix.lower() in text_exts or path.name == ".env.example":
            try:
                content = path.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            for prefix in FORBIDDEN_SECRET_PREFIXES:
                if prefix in content:
                    raise RuntimeError(
                        f"SECRET LEAK BLOCKED: found key prefix '{prefix}' inside {path}"
                    )
    print("[build_release] Secret-leak audit passed (zero .env files or private keys).")


def create_release_zip() -> Path:
    RELEASE_ZIP_PATH.unlink(missing_ok=True)
    print(f"[build_release] Creating zip archive {RELEASE_ZIP_PATH}...")
    with zipfile.ZipFile(RELEASE_ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for path in sorted(APP_DIST_DIR.rglob("*")):
            if path.is_file():
                arcname = Path(APP_NAME) / path.relative_to(APP_DIST_DIR)
                zf.write(path, arcname.as_posix())
    return RELEASE_ZIP_PATH


def main() -> int:
    icon_path = generate_app_icon(ICON_PATH)
    print(f"[build_release] Generated icon: {icon_path}")

    ffmpeg_path = find_real_binary("ffmpeg.exe")
    ffprobe_path = find_real_binary("ffprobe.exe")
    print(
        f"[build_release] Verified real binaries: "
        f"ffmpeg ({ffmpeg_path.stat().st_size // (1024 * 1024)} MB), "
        f"ffprobe ({ffprobe_path.stat().st_size // (1024 * 1024)} MB)"
    )

    if APP_DIST_DIR.exists():
        shutil.rmtree(APP_DIST_DIR)

    run_pyinstaller(icon_path)
    copy_release_assets(ffmpeg_path, ffprobe_path)
    audit_no_secrets(APP_DIST_DIR)
    zip_path = create_release_zip()

    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"\n[build_release] DONE! Release ready at: {zip_path} ({size_mb:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
