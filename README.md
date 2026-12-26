# yt-tech-dubber

Convert English technical and AI YouTube videos into natural, high-quality Arabic podcast/dubbing audio — both **Real-Time while watching YouTube** (Local Live Synced Player + Chrome Extension) and **Offline/Batch** (Gradio Web UI + CLI) — while strictly preserving English technical terminology (`AI`, `Agent`, `Harness`, `Prompt`, `API`, `CLI`, `Workflow`, `Tokens`, `MCP`, `Model Routing`, `Fine-tuning`, `RAG`, `GitHub`, `Docker`).

## Features

- **Real-Time Synced YouTube Dubbing (2 Modes)**:
  1. **Chrome Extension (`chrome_extension/`)**: Adds a **"🎙️ دبلج مصري"** button directly inside `youtube.com`, ducks the original English track to 12%, syncs Play / Pause / Seek / Speed automatically, and shows optional Arabic captions.
  2. **Local Live Synced Player (`live_server.py`)**: Built-in dark-mode YouTube IFrame Player with timestamped Arabic transcript timeline, click-to-jump, rolling prefetch buffer, and disk segment cache (no browser extension required).
- **Any YouTube URL**: Supports `youtube.com/watch?v=...`, `youtu.be/...`, Shorts, embeds, and live links; fetches title automatically without a YouTube API key.
- **Multi-Provider Free AI Router + Automatic Fallback**: Supports Google Gemini (`gemini-3.5-flash-lite`), Groq (`llama-3.3-70b-versatile`), NVIDIA NIM, OpenRouter, FreeAI, and Custom OpenAI-compatible endpoints with automatic 429/error fallback.
- **Strict Tech-Arabic Rules + Deterministic TTS Safety**: Supports **Full Translation**, **Audio Summary**, and **Live Synced Segments** in **Egyptian Tech Arabic** or **Clean MSA**, stripping all Markdown deterministically before TTS.
- **Studio Arabic TTS**: Uses **Gemini Native TTS** (`ar-EG` studio voices: `Charon`, `Orus`, `Puck`, `Kore`, `Aoede`) for authentic Egyptian Arabic + crisp English code-switching, with automatic fallback to free **Microsoft `edge-tts`**.

## Quick Start — Real-Time YouTube Watching

```powershell
# Start the local real-time dubbing server AND open the Local Live Synced Player:
.\.venv\Scripts\python.exe live_server.py --open
# (Or simply double-click start_live_dubber.bat on Windows)
```

- **Local Live Synced Player**: Opens automatically at `http://127.0.0.1:8765`.
- **Chrome Extension (inside `youtube.com`)**:
  1. Open `chrome://extensions` in Chrome.
  2. Enable **Developer mode** (top right).
  3. Click **Load unpacked** and select `yt-tech-dubber\chrome_extension`.
  4. Open any English tech video on YouTube and click **"🎙️ دبلج مصري"** (while `live_server.py` is running).

## Quick Start — Offline Full-Video Dubbing (Gradio Web UI & CLI)

```powershell
# 1. Activate virtual environment
.\.venv\Scripts\Activate.ps1

# 2. Configure at least one free API key
Copy-Item .env.example .env

# 3. Launch the local Gradio Web UI (full MP3 + script export)
python app.py

# Or use the CLI directly
python cli.py "https://www.youtube.com/watch?v=VIDEO_ID"
```

Generated scripts (`.txt`), full audio files (`.mp3`), and live segment caches (`_live_cache/`) are saved cleanly inside `outputs/`.

## Running Tests

```powershell
.\.venv\Scripts\pytest.exe -v
```
