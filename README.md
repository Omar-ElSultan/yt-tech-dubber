# yt-tech-dubber

Convert English technical and AI YouTube videos into natural, high-quality Arabic podcast/dubbing audio while strictly preserving English technical terminology (AI, Agent, Harness, Prompt, API, CLI, Workflow, Tokens, MCP, Model Routing, Fine-tuning, RAG, GitHub, Docker).

## Features

- **Any YouTube URL**: Supports `youtube.com/watch?v=...`, `youtu.be/...`, Shorts, embeds, and live links; fetches title automatically without a YouTube API key.
- **Long-Video Chunking**: Splits 30–90+ minute transcripts cleanly on sentence boundaries and stitches them seamlessly.
- **Multi-Provider Free AI Router + Automatic Fallback**: Configure any combination of Google Gemini (`gemini-2.5-flash`), Groq (`llama-3.3-70b-versatile`), OpenRouter free models, or a custom OpenAI-compatible endpoint. Automatically falls back on errors or HTTP 429 rate limits.
- **Strict Tech-Arabic Rules + Deterministic TTS Safety**: Supports **Full Translation** or **Audio Summary**, in **Egyptian Tech Arabic** or **Clean MSA**, and guarantees zero Markdown symbols ever reach speech synthesis.
- **Free Arabic Neural TTS (`edge-tts`)**: Includes 4 curated neural voices (`ar-EG-ShakirNeural`, `ar-EG-SalmaNeural`, `ar-SA-HamedNeural`, `ar-SA-ZariyahNeural`) with adjustable speed (`-10%` to `+30%`, default `+5%`).
- **Web UI & CLI**: Sleek local Gradio Web UI (`app.py`) with live progress, in-browser audio playback, RTL script viewer + copy button, and direct downloads, plus a fast CLI (`cli.py`).

## Quick Start

```powershell
# 1. Activate virtual environment
.\.venv\Scripts\Activate.ps1

# 2. Configure at least one free API key
Copy-Item .env.example .env
# Edit .env and add GEMINI_API_KEY, GROQ_API_KEY, OPENROUTER_API_KEY, or CUSTOM_OPENAI_*

# 3. Launch the local Gradio Web UI
python app.py
```

### CLI Usage

```powershell
# Default: Auto-Fallback, Full Translation, Egyptian Tech Arabic, Shakir (+5%)
python cli.py "https://www.youtube.com/watch?v=VIDEO_ID"

# Audio Summary in Clean MSA using Groq and Hamed voice at +10%
python cli.py "https://youtu.be/VIDEO_ID" --provider groq --mode summary --style msa --voice ar-SA-HamedNeural --rate +10%
```

Generated scripts (`.txt`) and audio files (`.mp3`) are saved cleanly inside `outputs/`.

## Running Tests

```powershell
.\.venv\Scripts\pytest.exe -v
```
