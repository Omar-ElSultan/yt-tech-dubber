# Omar ElSultan dubber v2.2

Desktop Studio & real-time Arabic technical dubbing workstation for YouTube videos powered exclusively by **Google AI Studio** (`google-genai`) — full Windows installer (`OmarElSultanDubber-v2.2-Setup.exe`), automatic missing-tool installer (`FFmpeg`, `FFprobe`, `Edge WebView2`), **unslop** design discipline, live synced playback, multi-quality video downloading + time-aligned dub merging (`MP4`, `MKV`, `WEBM`, `MP3`, `M4A`, `WAV`, `OPUS`), a CLI exporter (`cli.py`), a local media library, and a companion Chrome Extension.

## Features (v2.2)

- **Full Windows Installer (`dist/OmarElSultanDubber-v2.2-Setup.exe`)**: Per-user Inno Setup 6 installer (`build_installer.py`) with Desktop & Start Menu shortcuts, uninstaller, custom icon, and automatic launch.
- **Automatic Tool Checker & Installer**: On first launch after install, automatically detects missing tools (`FFmpeg`, `FFprobe`, `Microsoft Edge WebView2 Runtime`, `yt-dlp`), downloads official releases with live progress, verifies them, and configures `PATH` seamlessly inside `%LOCALAPPDATA%\Omar ElSultan dubber\bin\`.
- **In-App Google AI Studio API Keys Setup**: Paste up to 3 free Google AI Studio keys (`GEMINI_API_KEY`, `GEMINI_API_KEY_2`, `GEMINI_API_KEY_3`) directly inside **Settings -> مفاتيح Google AI Studio API** (encrypted locally via Windows DPAPI/Fernet, masked in UI, automatic multi-key rotation, zero owner keys shipped).
- **Live Synced Watching**: Watch YouTube videos directly with real-time Arabic dubbing, rolling prefetch buffer, persistent disk segment cache, audio ducking, synced Arabic subtitles, and clickable segment timeline.
- **Multi-Quality Download & Dub Merge**: Probe available YouTube resolutions (`2160p/4K`, `1440p/2K`, `1080p`, `720p`, `480p`, `360p`) via `yt-dlp`, download the chosen quality, reuse cached Arabic segments automatically, assemble a sample-accurate WAV timeline, and mux via `ffmpeg` into `MP4`, `MKV`, `WEBM`, or audio-only (`MP3`, `M4A`, `WAV`, `OPUS`) with Voice-Over Ducking, Replace, or Dual Audio Tracks plus `.srt` subtitles.
- **CLI Export (`cli.py`)**: Export dubbed audio or video straight from the terminal using the unified `DownloadJobManager` export path (`python cli.py <youtube-url> --format mp3|mp4`).
- **Local Library**: Filter, preview (`<video>`, `<audio>`, `.srt`/`.txt`), reveal in Explorer, or delete exported files safely.
- **Chrome Extension v2.2 (`chrome_extension/`)**: Unslop floating dubbing dock inside `youtube.com` with browser-side transcript extraction and direct jump links into Omar ElSultan dubber.

## Building the Full Windows Installer

```powershell
# 1. Install build tools (once)
.\.venv\Scripts\python.exe -m pip install "pyinstaller>=6.10.0" pillow
winget install --id JRSoftware.InnoSetup --scope user

# 2. Build OmarElSultanDubber-v2.2-Setup.exe
.\.venv\Scripts\python.exe build_installer.py
```

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```
