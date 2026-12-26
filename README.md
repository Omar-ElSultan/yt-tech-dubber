# yt-tech-dubber v2.0

Desktop Studio & real-time Arabic technical dubbing workstation for YouTube videos — built with **unslop** design discipline, live synced playback, multi-quality video downloading + time-aligned dub merging (`MP4`, `MKV`, `WEBM`, `MP3`, `M4A`, `WAV`, `OPUS`), a local media library, and a companion Chrome Extension.

## Features (v2.0)

- **Native Desktop Studio (`desktop_app.py`)**: Double-click `start_desktop_app.bat` (or run `python desktop_app.py`) to open the `pywebview` native Windows studio window with automatic fallback to Edge/Chrome `--app` mode.
- **Live Synced Watching**: Watch YouTube videos directly with real-time Arabic dubbing, rolling prefetch buffer, persistent disk segment cache (`outputs/_live_cache/`), audio ducking, synced Arabic subtitles, and clickable segment timeline.
- **Multi-Quality Download & Dub Merge**: Probe available YouTube resolutions (`2160p/4K`, `1440p/2K`, `1080p`, `720p`, `480p`, `360p`) via `yt-dlp`, download the chosen quality, reuse cached Arabic segments automatically, assemble a sample-accurate WAV timeline, and mux via `ffmpeg` into:
  - **Video + Dubbed Audio**: `MP4`, `MKV`, `WEBM`
  - **Original Video Only**: `MP4`, `MKV`, `WEBM`
  - **Audio Dub Only**: `MP3`, `M4A`, `WAV`, `OPUS`
  - **Audio Mix Modes**: Voice-Over Ducking (`0%–40%`, default `12%`), Replace (Arabic Only), or Dual Audio Tracks (`ara` + `eng` in `MP4`/`MKV`)
  - **Arabic Subtitles**: UTF-8 `.srt` sidecar plus soft-embedded `mov_text` (`MP4`) or `srt` (`MKV`)
- **Local Library**: Filter, preview (`<video>`, `<audio>`, `.srt`/`.txt`), reveal in Explorer, or delete exported files safely.
- **Chrome Extension v2 (`chrome_extension/`)**: Adds an unslop floating dubbing dock inside `youtube.com` with browser-side transcript extraction, audio ducking, and direct jump links into Desktop Studio.
- **Strict Tech-Arabic Rules & Studio TTS**: Preserves English technical terminology verbatim, sanitizes Markdown deterministically before TTS, and uses **Gemini Native TTS** (`Charon`, `Orus`, `Puck`, `Kore`, `Aoede`) with automatic fallback to **Microsoft `edge-tts`**.
- **Legacy Batch Tools**: Gradio Web UI (`app.py`) and CLI (`cli.py`) remain fully supported.

## Quick Start

```powershell
# 1. Install dependencies
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Configure at least one API key in .env
Copy-Item .env.example .env

# 3. Launch v2 Desktop Studio (native window + Chrome Extension backend)
.\.venv\Scripts\python.exe desktop_app.py
# Or double-click start_desktop_app.bat
```

### Chrome Extension Setup
1. Open `chrome://extensions` in Chrome.
2. Enable **Developer mode**.
3. Click **Load unpacked** and select `yt-tech-dubber\chrome_extension`.
4. Open any English technical video on YouTube while Desktop Studio or `live_server.py` is running.

## Building a Shareable Windows Release (Zero Setup for Friends)

```powershell
# Install PyInstaller once (build tool)
.\.venv\Scripts\python.exe -m pip install "pyinstaller>=6.10.0"

# Build portable dist/yt-tech-dubber/ + dist/yt-tech-dubber-v2.0-win64.zip
# Bundles Python, pywebview, yt-dlp, real ffmpeg/ffprobe, chrome_extension/, and zero private keys.
.\.venv\Scripts\python.exe build_release.py
```

Friends simply unzip `yt-tech-dubber-v2.0-win64.zip`, double-click `yt-tech-dubber.exe`, and enter their own free API key inside **Settings -> مفاتيح الذكاء الاصطناعي**.

## Running Tests

```powershell
.\.venv\Scripts\pytest.exe -v
```
