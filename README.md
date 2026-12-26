# Omar ElSultan dubber v2.1

Desktop Studio & real-time Arabic technical dubbing workstation for YouTube videos — full Windows installer (`OmarElSultanDubber-v2.1-Setup.exe`), automatic missing-tool installer (`FFmpeg`, `FFprobe`, `Edge WebView2`), **unslop** design discipline, live synced playback, multi-quality video downloading + time-aligned dub merging (`MP4`, `MKV`, `WEBM`, `MP3`, `M4A`, `WAV`, `OPUS`), a local media library, and a companion Chrome Extension.

## Features (v2.1)

- **Full Windows Installer (`dist/OmarElSultanDubber-v2.1-Setup.exe`)**: Per-user Inno Setup 6 installer with Desktop & Start Menu shortcuts, uninstaller, custom icon, and automatic launch.
- **Automatic Tool Checker & Installer**: On first launch after install, automatically detects missing tools (`FFmpeg`, `FFprobe`, `Microsoft Edge WebView2 Runtime`, `yt-dlp`), downloads official releases with live progress, verifies them, and configures `PATH` seamlessly inside `%LOCALAPPDATA%\Omar ElSultan dubber\bin\`.
- **In-App API Keys Setup**: Paste free `Gemini` (recommended for authentic Egyptian Arabic voices), `Groq`, `OpenRouter`, or `NVIDIA NIM` keys directly inside **Settings -> مفاتيح الذكاء الاصطناعي** (stored locally, masked in UI, zero owner keys shipped).
- **Live Synced Watching**: Watch YouTube videos directly with real-time Arabic dubbing, rolling prefetch buffer, persistent disk segment cache, audio ducking, synced Arabic subtitles, and clickable segment timeline.
- **Multi-Quality Download & Dub Merge**: Probe available YouTube resolutions (`2160p/4K`, `1440p/2K`, `1080p`, `720p`, `480p`, `360p`) via `yt-dlp`, download the chosen quality, reuse cached Arabic segments automatically, assemble a sample-accurate WAV timeline, and mux via `ffmpeg` into `MP4`, `MKV`, `WEBM`, or audio-only (`MP3`, `M4A`, `WAV`, `OPUS`) with Voice-Over Ducking, Replace, or Dual Audio Tracks plus `.srt` subtitles.
- **Local Library**: Filter, preview (`<video>`, `<audio>`, `.srt`/`.txt`), reveal in Explorer, or delete exported files safely.
- **Chrome Extension v2.1 (`chrome_extension/`)**: Unslop floating dubbing dock inside `youtube.com` with browser-side transcript extraction and direct jump links into Omar ElSultan dubber.

## Building the Full Windows Installer

```powershell
# 1. Install build tools (once)
.\.venv\Scripts\python.exe -m pip install "pyinstaller>=6.10.0"
winget install --id JRSoftware.InnoSetup --scope user

# 2. Build OmarElSultanDubber-v2.1-Setup.exe
.\.venv\Scripts\python.exe build_installer.py
```

## Running Tests

```powershell
.\.venv\Scripts\pytest.exe -v
```
