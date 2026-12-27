# Omar ElSultan dubber (`yt-tech-dubber`)

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Google AI Studio](https://img.shields.io/badge/AI-Google%20AI%20Studio%20(google--genai)-4285F4?logo=google&logoColor=white)](https://aistudio.google.com/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-D97706.svg)](LICENSE)

**Omar ElSultan dubber** (`yt-tech-dubber` v2.2) is a local-first Windows Desktop Studio, real-time Arabic technical dubbing workstation, CLI exporter, and Chrome Extension for YouTube videos — powered exclusively by **Google AI Studio (`google-genai`)**.

It turns English technical YouTube videos (with or without captions) into natural, time-aligned **Egyptian Tech Arabic** or **Modern Standard Arabic** voice-overs while preserving English technical terminology verbatim, normalizing broadcast loudness, protecting daily API quotas, and surviving crashes or quota pauses without losing progress.

---

## Table of Contents

- [Key Capabilities](#key-capabilities)
- [Architecture](#architecture)
  - [System & Pipeline Overview](#system--pipeline-overview)
  - [Export Pipeline State Machine](#export-pipeline-state-machine)
  - [Module Map](#module-map)
  - [HTTP API & Security Boundary](#http-api--security-boundary)
- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [Development Setup](#development-setup)
  - [Running Desktop Studio, Server, CLI & Extension](#running-desktop-studio-server-cli--extension)
  - [Building the Windows Installer](#building-the-windows-installer)
- [Configuration & Environment Variables](#configuration--environment-variables)
  - [Voice Presets & Registers](#voice-presets--registers)
  - [Runtime Data & Storage Paths](#runtime-data--storage-paths)
- [Testing & Verification](#testing--verification)
- [Architecture Overhaul & Fixes Summary (v2.2)](#architecture-overhaul--fixes-summary-v22)
- [Security & Privacy](#security--privacy)
- [Documentation & License](#documentation--license)

---

## Key Capabilities

- **Live Synced Watching & Chrome Extension (Manifest V3):** Watch YouTube videos with real-time Arabic dubbing inside the Desktop Studio or directly on `youtube.com` via the floating extension dock (`chrome_extension/`), featuring a rolling prefetch buffer, automatic original-audio ducking, synchronized Arabic subtitles, and a clickable segment timeline.
- **Caption-less Video Support (Gemini Audio Transcription):** When a YouTube video has disabled or missing captions, the pipeline automatically downloads a lightweight Opus audio stream (`<=64 kbps`), transcribes timestamped cues via the Gemini Files API using a strict JSON schema and monotonic timestamp validator, caches `cues.json` for zero-retranscribe resume, and deletes the remote file deterministically in `finally:`. Transcription bills **text quota only** (zero TTS quota consumed).
- **Multi-Quality Video & Audio Export:** Probes available YouTube tiers (`2160p/4K`, `1440p/2K`, `1080p`, `720p`, `480p`, `360p`) via `yt-dlp`, downloads media in parallel with Arabic dubbing, reuses cached lossless segments automatically, and muxes with FFmpeg into `MP4`, `MKV`, `WEBM`, or audio-only `MP3`, `M4A`, `WAV`, `OPUS` with `voiceover_duck`, `replace`, or `dual_track` audio mixing plus `.srt` subtitles and full Arabic script export.
- **Technical-Term-Safe Arabic Script Generation:** Translates into natural **Egyptian Tech Arabic** (`egyptian`) or **Modern Standard Arabic** (`msa`), preserving English technical terms (APIs, CLI flags, libraries, acronyms) in Latin script, followed by deterministic post-LLM Markdown/code-fence/symbol sanitization (`src/sanitizer.py`) so raw markup is never spoken aloud.
- **Broadcast-Grade Audio Sync & Loudness:** Applies single-pass PCM `atempo` tempo adjustment (avoiding double-compression), runs a single-shot text-shortening retry when a dubbed segment overflows its window, aligns segments with a non-overlapping push aligner (with a `2.0s` drift cap and `150ms` fade-out), and normalizes output loudness to EBU R128 (`loudnorm=I=-16:TP=-1.5:LRA=11`).
- **Crash-Safe Resumability & Quota Governance:** Atomic lossless 24 kHz mono WAV caching (`SegmentStore` v2) and persisted `JobManifest` files (`_jobs/<job_id>/manifest.json`) allow interrupted or daily-quota-paused (`PAUSED_QUOTA`) jobs to resume from disk without re-dubbing completed segments. Pre-export `QuotaPreflight` estimates TTS calls and warns before quota exhaustion using a Pacific-day `UsageLedger`.
- **Multi-Key Rotation & Local-First Security:** Configure up to 3 Google AI Studio keys (`GEMINI_API_KEY`, `GEMINI_API_KEY_2`, `GEMINI_API_KEY_3`) directly in Studio Settings. Keys are encrypted at rest via Windows DPAPI (Fernet fallback), automatically rotated on 429/quota limits, masked in all responses, and redacted from all logs.
- **Native Windows Desktop Studio & Installer:** Ships with a native `pywebview` / Edge WebView2 desktop launcher (`desktop_app.py`), an automatic dependency checker/installer for `FFmpeg`, `FFprobe`, and `Edge WebView2`, a local Media Library, a thin CLI (`cli.py`), and an Inno Setup 6 installer builder (`build_installer.py`).

---

## Architecture

### System & Pipeline Overview

```mermaid
flowchart TB
    subgraph Clients["Clients & Entrypoints"]
        Desktop["Desktop Studio<br/>desktop_app.py (pywebview / WebView2)"]
        WebUI["Studio Web UI<br/>web/ (HTML/CSS/JS)"]
        Ext["Chrome Extension (MV3)<br/>chrome_extension/"]
        CLI["CLI Exporter<br/>cli.py"]
    end

    subgraph Server["Local FastAPI Server (live_server.py + src/app/)"]
        Guard["Origin Guard & CORS Middleware<br/>(blocks cross-origin /api/system, /api/library, /api/jobs)"]
        RSettings["settings_api.py<br/>health, keys, config, logs, deps"]
        RLive["live_api.py<br/>live sessions & prefetch"]
        RJobs["jobs_api.py<br/>probe, preflight, jobs, library"]
    end

    subgraph Orchestration["Pipeline & Session Orchestration"]
        LiveMgr["LiveSessionManager<br/>src/realtime.py (600s idle reaper)"]
        JobMgr["DownloadJobManager & QuotaPreflight<br/>src/jobs.py (startup hygiene sweeps)"]
        Runner["ExportJobRunner & JobManifest<br/>src/export_job.py"]
        Dubber["SegmentDubber<br/>src/segment_dubber.py"]
    end

    subgraph Core["AI Gateway, Media Engine & Storage"]
        Gateway["GeminiGateway + UsageLedger<br/>src/providers/gemini_gateway.py<br/>(retries, multi-key rotation, Files API)"]
        Transcript["Transcript & Caption-less Fallback<br/>src/media/transcript.py + src/media/downloader.py"]
        TextTTS["Prompts, Sanitizer, Router & TTS<br/>src/providers/prompts.py, sanitizer.py, llm_router.py, tts.py"]
        AudioMux["Audio Sync & Muxing<br/>src/media/audio.py + src/media/merger.py (FFmpeg / EBU R128)"]
        Store["SegmentStore v2 (Lossless WAV)<br/>src/pipeline/segment_store.py (atomic writes + LRU eviction)"]
        Vault["Secrets & Telemetry<br/>src/infra/secrets_store.py (DPAPI/Fernet)<br/>src/infra/diagnostics.py (JSONL + issue registry)"]
    end

    Desktop --> WebUI
    WebUI --> Guard
    Ext --> Guard
    Guard --> RSettings
    Guard --> RLive
    Guard --> RJobs
    CLI --> JobMgr

    RLive --> LiveMgr
    RJobs --> JobMgr
    JobMgr --> Runner
    LiveMgr --> Dubber
    Runner --> Dubber
    Runner --> Transcript
    Runner --> AudioMux

    Transcript --> Gateway
    Dubber --> TextTTS
    TextTTS --> Gateway
    Dubber --> Store
    AudioMux --> Store
    RSettings --> Vault
    Gateway --> Vault
```

### Export Pipeline State Machine

`ExportJobRunner` (`src/pipeline/export_job.py`) persists every state transition atomically to `<output_dir>/_jobs/<job_id>/manifest.json` under a dedicated lock so a crash, restart, or daily quota pause never discards completed work:

```mermaid
flowchart LR
    Q["QUEUED"] --> P["PROBE<br/>Fetch YouTube captions<br/>or Gemini audio fallback<br/>(save cues.json)"]
    P --> D["DOWNLOAD || DUB<br/>Parallel yt-dlp media download<br/>+ batched SegmentDubber -> SegmentStore WAVs"]
    D -->|Daily TTS quota hit| PQ["PAUSED_QUOTA<br/>Manifest + WAVs preserved<br/>Resume via /retry"]
    PQ -->|Resume job| D
    D --> A["ALIGN<br/>Non-overlapping push aligner<br/>(<=2.0s drift cap + 150ms fade)<br/>+ loudnorm (-16 LUFS)"]
    A --> M["MUX<br/>FFmpeg video/audio mux<br/>+ .srt subtitles + .txt script"]
    M --> DONE["DONE"]
```

### Module Map

| Layer | Module | Responsibility |
| --- | --- | --- |
| **Entrypoints** | `desktop_app.py` | Native Windows Studio launcher (`pywebview` / Edge WebView2, chromeless browser fallback, `--smoke-test`, `--auto-install-deps`). |
| | `live_server.py` | Thin FastAPI application factory (232 lines), lifespan startup hygiene sweep, CORS/origin guard, static UI mount. |
| | `cli.py` | Terminal exporter wrapping `DownloadJobManager` for audio (`mp3`, `m4a`, `wav`, `opus`) and video (`mp4`, `mkv`, `webm`). |
| | `build_installer.py` | PyInstaller + Inno Setup 6 release pipeline with secret-leak verification and custom app icon generation. |
| **Domain** | `src/domain/models.py` | Core dataclasses and enums (`ArabicStyle`, `ProviderName`, `TranscriptCue`, `TimedSegment`, `DubbedSegment`, `JobStage`, `DownloadMergeRequest`). |
| | `src/domain/schemas.py` | Unified Pydantic v2 API request/response schemas and validated `JobManifestSchema` (OpenAPI contracts). |
| **HTTP Routers** | `src/app/__init__.py` | Shared `AppContext`, origin/MIME helpers, and `run_startup_hygiene_sweep`. |
| | `src/app/settings_api.py` | `/api/health`, config persistence, DPAPI/Fernet key management, dependency auto-install, issue registry viewer, improvement reports, and logs inspection. |
| | `src/app/live_api.py` | Live session lifecycle, prefetch windowing, segment metadata, and lossless/encoded segment audio streaming. |
| | `src/app/jobs_api.py` | Video probing, `QuotaPreflight`, background export jobs, retry/cancel, and local Media Library management. |
| | `src/app/win_shell.py` | Safe Windows Explorer reveal (`SHOpenFolderAndSelectItems`) and native folder picker helpers. |
| **Providers** | `src/providers/gemini_gateway.py` | Single Google AI Studio boundary: error classification (`AUTH`, `DAILY_QUOTA`, `RATE_LIMIT`, `TRANSIENT`, `BAD_REQUEST`, `EMPTY`), full-jitter exponential backoff, per-key cooldowns & multi-key rotation, Files API upload/poll/cleanup, and Pacific-day `UsageLedger`. |
| | `src/providers/gemini_batch.py` | Opt-in paid-tier Google AI Studio Batch API runner (`GEMINI_USE_BATCH_API=true`) for async bulk text/TTS jobs. |
| | `src/providers/llm_router.py` | Text translation facade with multi-model fallback (`gemini-3.5-flash-lite` -> `gemini-2.5-flash` -> `gemini-2.5-flash-lite`). |
| | `src/providers/tts.py` | Gemini Native TTS facade (`gemini-2.5-flash-preview-tts` -> `gemini-3.8-flash-tts`), 24 kHz PCM synthesis, and chunking. |
| | `src/providers/prompts.py` & `sanitizer.py` | Bilingual technical dubbing prompts (including `target_chars` shortening retry & caption-less audio transcription prompts) and deterministic Markdown/URL/symbol scrubbing. |
| **Pipeline** | `src/pipeline/export_job.py` | Idempotent `ExportJobRunner`, atomic `JobManifest`, caption-less `cues.json` persistence, and `PAUSED_QUOTA` resumability. |
| | `src/pipeline/segment_dubber.py` | Stateless per-segment translate -> sanitize -> TTS -> single-pass tempo fit unit shared by live and export paths. |
| | `src/pipeline/jobs.py` | Thin `DownloadJobManager`, `QuotaPreflight` estimator, `sweep_stale_artifacts`, and Media Library file helpers. |
| | `src/pipeline/realtime.py` | `LiveSessionManager` with rolling prefetch worker pool and background idle session reaper (600s idle / 60s interval, active-job protected). |
| | `src/pipeline/segment_store.py` | Schema v2 atomic lossless 24 kHz mono WAV cache (`atomic_write_bytes`, `atomic_write_text`) and LRU `evict_cache`. |
| **Media Engine** | `src/media/transcript.py` | YouTube transcript extraction, `NoCaptionsError` detection, Gemini transcription schema builder, and strict JSON cue validation. |
| | `src/media/downloader.py` | `yt-dlp` format probing, multi-quality video download, and lightweight `<=64 kbps` Opus audio download for caption-less fallback. |
| | `src/media/audio.py` | FFmpeg `atempo` chain builder, single-pass PCM tempo fitting (`fit_pcm_to_window`), and strict FFprobe duration checks. |
| | `src/media/merger.py` | Non-overlapping push timeline aligner (`AlignReport`), drift truncation + 150ms fade-out, EBU R128 `loudnorm`, `.srt` writer, and FFmpeg muxer. |
| **Infra** | `src/infra/secrets_store.py` | Windows DPAPI / Fernet encryption at rest for `.env` keys, masking, and legacy plaintext migration. |
| | `src/infra/diagnostics.py` | Rotating logs (`app.log`, `issues.log`), rotating structured JSONL telemetry (`events.jsonl`, 5 MB x 3), deduplicated `issue_registry.json`, Markdown improvement reports, global exception hooks, and recursive secret redaction. |
| | `src/infra/dependencies.py` & `paths.py` | Frozen-safe path discovery and automatic `FFmpeg`, `FFprobe`, and `Edge WebView2` detection/installation. |

### HTTP API & Security Boundary

All server routes bind to `127.0.0.1:8765` by default. Cross-origin requests from `youtube.com` or `chrome-extension://` are permitted **only** on live-playback and probe endpoints; sensitive local routes are strictly locked to `localhost` / `127.0.0.1` via HTTP origin guard middleware (`403 Forbidden` otherwise):

| Router | Access Policy | Endpoints |
| --- | --- | --- |
| **Live** (`live_api.py`) | Local + YouTube / Extension CORS | `POST /api/sessions`, `GET /api/sessions/{id}/status`, `POST /api/sessions/{id}/prefetch`, `GET /api/sessions/{id}/segments/{i}`, `GET /api/sessions/{id}/segments/{i}/audio` |
| **Probe** (`jobs_api.py`) | Local + YouTube / Extension CORS | `POST /api/probe` |
| **Jobs & Library** (`jobs_api.py`) | **Localhost-only (`403` cross-origin)** | `POST /api/jobs/preflight`, `POST /api/jobs`, `GET /api/jobs`, `GET /api/jobs/{id}`, `POST /api/jobs/{id}/retry`, `POST /api/jobs/{id}/cancel`, `GET /api/library`, `GET/DELETE /api/library/file/{filename}` |
| **System & Settings** (`settings_api.py`) | **Localhost-only (`403` cross-origin)** | `GET /api/health`, `GET/POST /api/system/config`, `GET/POST /api/system/keys`, `GET /api/system/logs`, `POST /api/system/logs/clear`, `GET /api/system/issues/summary`, `GET/POST /api/system/issues/report`, `POST /api/system/client-error`, `GET /api/system/dependencies`, `POST /api/system/dependencies/install\|cancel`, `POST /api/system/pick-folder\|open-logs-folder\|open-extension-folder\|reveal` |

---

## Getting Started

### Prerequisites

- **Python 3.11+** (tested on Windows 10/11 with Python 3.14).
- **FFmpeg & FFprobe** on `PATH` (or let the built-in dependency manager install them automatically on first launch / via `--auto-install-deps`).
- **Google AI Studio API Key** (free tier available at [aistudio.google.com/apikey](https://aistudio.google.com/apikey)). Adding 2–3 keys from separate Google AI Studio projects automatically rotates across daily free-tier TTS quotas.

### Development Setup

```powershell
# 1. Clone the repository
git clone https://github.com/<your-username>/yt-tech-dubber.git
cd yt-tech-dubber

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
python -m pip install -r requirements.txt

# 4. Configure API key(s) — either via .env OR inside Desktop Studio Settings (DPAPI-encrypted)
Copy-Item .env.example .env
# Edit .env and set GEMINI_API_KEY (and optionally GEMINI_API_KEY_2, GEMINI_API_KEY_3)
```

### Running Desktop Studio, Server, CLI & Extension

#### 1. Desktop Studio (Native Window)

```powershell
# Launch native pywebview / Edge WebView2 window
.\.venv\Scripts\python.exe desktop_app.py

# Alternative modes
.\.venv\Scripts\python.exe desktop_app.py --browser            # Open in default browser
.\.venv\Scripts\python.exe desktop_app.py --app-window         # Edge/Chrome chromeless --app window
.\.venv\Scripts\python.exe desktop_app.py --auto-install-deps  # Headlessly install FFmpeg/FFprobe/WebView2
.\.venv\Scripts\python.exe desktop_app.py --smoke-test         # Verify backend, UI, keys, logs & WebView2
```

> On Windows, you can also double-click `start_desktop_app.bat` or `start_live_dubber.bat`.

#### 2. Local Backend Server (Web UI + Extension Host)

```powershell
.\.venv\Scripts\python.exe live_server.py --open
```

#### 3. Command-Line Exporter (`cli.py`)

```powershell
# Export dubbed MP4 video (Egyptian Tech Arabic, Charon voice)
.\.venv\Scripts\python.exe cli.py "https://www.youtube.com/watch?v=dQw4w9WgXcQ" `
  --format mp4 --style egyptian --voice Charon --rate +5% --output-dir outputs

# Export dubbed audio-only MP3 (Modern Standard Arabic, Orus voice)
.\.venv\Scripts\python.exe cli.py "https://youtu.be/dQw4w9WgXcQ" `
  --format mp3 --style msa --voice Orus --rate +0%
```

Supported `--format` values: `mp3`, `m4a`, `wav`, `opus` (audio-only) and `mp4`, `mkv`, `webm` (video).

#### 4. Companion Chrome Extension (`chrome_extension/`)

1. Start Desktop Studio or `live_server.py` (default `http://127.0.0.1:8765`).
2. Open `chrome://extensions` in Chrome or Edge and enable **Developer mode**.
3. Click **Load unpacked** and select the `chrome_extension/` directory.
4. Open any YouTube video to use the floating dubbing dock or jump directly into Studio.

### Building the Windows Installer

Produces `dist/OmarElSultanDubber-v2.2-Setup.exe` (per-user Inno Setup 6 installer with Start Menu & Desktop shortcuts, uninstaller, custom icon, and a build-time secret-leak guard):

```powershell
# 1. Install packaging prerequisites (once)
.\.venv\Scripts\python.exe -m pip install "pyinstaller>=6.10.0" pillow
winget install --id JRSoftware.InnoSetup --scope user

# 2. Build the installer
.\.venv\Scripts\python.exe build_installer.py
```

---

## Configuration & Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `GEMINI_API_KEY` | *(required)* | Primary Google AI Studio API key. Stored encrypted (`enc:dpapi:` or `enc:fernet:`) when saved through Studio Settings. |
| `GEMINI_API_KEY_2`, `GEMINI_API_KEY_3` | *(optional)* | Additional Google AI Studio keys from separate projects for automatic multi-key rotation on 429 / daily quota limits. |
| `GEMINI_USE_BATCH_API` | `false` | Opt-in paid-tier Batch API mode via `src/providers/gemini_batch.py` (`GeminiBatchRunner`) for async bulk text/TTS jobs. |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Primary text translation & caption-less transcription model (falls back to `gemini-2.5-flash`, `gemini-2.5-flash-lite`). |
| `GEMINI_TTS_MODEL` | `gemini-2.5-flash-preview-tts` | Primary Gemini Native TTS model (falls back to `gemini-3.8-flash-tts`). |
| `GEMINI_TTS_DAILY_LIMIT` | *(auto per model)* | Optional integer override for the daily per-key TTS request budget used by `QuotaPreflight`. |
| `DUBBER_CACHE_MAX_GB` | `2.0` | Maximum disk budget (in GB) for `_live_cache` before LRU cache eviction runs at startup and hygiene sweeps. |
| `YT_DUBBER_LIVE_HOST` | `127.0.0.1` | Bind host for `live_server.py` and `desktop_app.py`. |
| `YT_DUBBER_LIVE_PORT` | `8765` | Bind port for `live_server.py` and `desktop_app.py`. |

### Voice Presets & Registers

- **Registers (`--style`):** `egyptian` (Egyptian Tech Arabic — default) and `msa` (Simple Modern Standard Arabic).
- **Speech Rate (`--rate`):** `-10%` to `+30%` (default `+5%`).
- **Curated Gemini Native Voices (`--voice`):**

| Voice ID | Profile |
| --- | --- |
| `Charon` *(default)* | Egyptian / Arabic Male — Recommended |
| `Orus` | Warm Male Narrator |
| `Puck` | Energetic Male Podcaster |
| `Kore` | Clear Female Host |
| `Aoede` | Warm Female Narrator |

### Runtime Data & Storage Paths

| Mode | User Data (`.env`, `usage_ledger.json`, `logs/`, `bin/`) | Default Export Outputs |
| --- | --- | --- |
| **Development (from source)** | Repository root | `<repo>/outputs/` |
| **Installed Windows App (frozen)** | `%LOCALAPPDATA%\Omar ElSultan dubber\` | `%USERPROFILE%\Videos\Omar ElSultan dubber\` |
| **Portable Mode** (`.portable` beside `.exe`) | Executable directory | `%USERPROFILE%\Videos\Omar ElSultan dubber\` |

---

## Testing & Verification

All **229 unit and integration tests** run completely offline and deterministically (using `tests/fakes.py` `FakeGeminiClient` — no live API keys or network calls required):

```powershell
# Run full offline test suite
.\.venv\Scripts\python.exe -m pytest -q

# Run Desktop Studio runtime smoke test (API health, UI, keys, logs, WebView2)
.\.venv\Scripts\python.exe desktop_app.py --smoke-test
```

---

## Architecture Overhaul & Fixes Summary (v2.2)

Following a full systems audit, the codebase underwent a 9-stage production hardening overhaul:

| Stage | Summary of Changes & Fixes |
| --- | --- |
| **1. Legacy Pruning & CLI Unification** | Removed dead legacy Gradio UI (`app.py`), monolithic `src/pipeline.py`, legacy `build_release.py`, and vestigial multi-vendor enums. Rewrote `cli.py` as a thin client over `DownloadJobManager` so Desktop Studio and CLI share one unified export engine. |
| **2. Crash-Safe Lossless `SegmentStore`** | Replaced lossy ad-hoc MP3 caching with atomic, schema-v2 lossless 24 kHz mono WAV storage (`src/segment_store.py`) using `atomic_write_bytes` / `atomic_write_text` temp-then-replace writes to eliminate corrupt partial files on crashes. |
| **3. Unified `GeminiGateway` & `UsageLedger`** | Consolidated all Google AI Studio text, TTS, and file calls behind `src/gemini_gateway.py` with structured error classification (`ErrorKind`), full-jitter exponential backoff, per-key cooldown tracking, multi-key rotation, and a persistent Pacific-day `UsageLedger` keyed by SHA-256 fingerprints (never raw keys). |
| **4. Pre-Export `QuotaPreflight`** | Added `DownloadJobManager.preflight()` and `POST /api/jobs/preflight` to estimate required TTS calls (accounting for cached segments and 2-minute export batching) and surface clear warnings in Studio UI before starting jobs that would exceed daily quota. |
| **5. Broadcast Audio Sync & Loudness** | Added `src/audio.py` (`build_atempo_filter`, single-pass PCM `fit_pcm_to_window`, strict `probe_audio_duration`), a one-shot `target_chars` shortening retry when Arabic speech overflows its window, a non-overlapping push aligner (`AlignReport`) with `>2.0s` drift truncation and 150ms fade-out, and EBU R128 `loudnorm=I=-16:TP=-1.5:LRA=11`. |
| **6. Idempotent `ExportJobRunner` & `JobManifest`** | Extracted `src/segment_dubber.py` and `src/export_job.py` with lock-protected atomic `JobManifest` persistence (`_jobs/<job_id>/manifest.json`), parallel `DOWNLOAD \|\| DUB` execution, and graceful `PAUSED_QUOTA` pause/resume from disk with zero duplicate TTS calls. |
| **7. Cache Eviction & Runtime Hygiene** | Added LRU `evict_cache` (`DUBBER_CACHE_MAX_GB`, default 2 GB) protecting active sessions and paused jobs, startup `sweep_stale_artifacts` cleanup for orphan temp/terminal directories, and a background idle session reaper in `LiveSessionManager` (600s idle / 60s sweep). |
| **8. Modular FastAPI Routers & JSONL Telemetry** | Split the 1,008-line `live_server.py` monolith down to 232 lines by extracting focused routers under `src/app/` (`settings_api.py`, `live_api.py`, `jobs_api.py`, `win_shell.py`), preserving all 26 OpenAPI routes. Added rotating structured JSONL event logging (`logs/events.jsonl`, 5 MB x 3) with recursive secret redaction. |
| **9. Caption-less Video Audio Fallback** | Added `NoCaptionsError` detection, `download_audio_for_transcription()` (`<=64 kbps` Opus), Gemini Files API upload/poll/guaranteed-delete support in `GeminiGateway.generate_text()`, strict schema-validated monotonic timestamp parsing, and `cues.json` persistence — enabling dubbing of caption-less YouTube videos while spending zero TTS quota on transcription. |

---

## Security & Privacy

- **Encrypted Keys at Rest:** API keys saved in Studio Settings are encrypted using **Windows DPAPI** (`CryptProtectData`, scoped to the current Windows user) with automatic **Fernet** fallback on non-DPAPI environments. Plaintext secrets are never written to logs, manifests, `usage_ledger.json`, or release bundles.
- **Strict Local-Origin Guard:** All filesystem, key-management, job-control, and library routes (`/api/system/*`, `/api/library/*`, `/api/jobs/*`) reject non-localhost `Origin` headers with `HTTP 403`.
- **Recursive Secret Redaction:** `src/diagnostics.py` automatically scrubs Google AI Studio keys (`AIza*`, `AQ.Ab8*`), encrypted tokens, and legacy key prefixes across `app.log`, `issues.log`, `events.jsonl`, and HTTP 500 error responses.
- **Release Leak Guard:** `build_installer.py` actively scans bundled outputs against forbidden secret prefixes before building the installer.

---

## Documentation & License

- Domain terminology: [`GLOSSARY.md`](GLOSSARY.md)
- Architecture decision records: [`docs/adr/`](docs/adr/)
- Contributor & agent coding standards: [`AGENTS.md`](AGENTS.md)

Released under the [MIT License](LICENSE).
