# Spec: yt-tech-dubber

Status: ready-for-agent

## Problem Statement

Arabic-speaking developers and tech learners want to listen to English technical and AI YouTube videos in natural spoken Arabic (podcast/dubbing style) without losing precision when English engineering terms get awkwardly translated or when LLM Markdown formatting gets read aloud by text-to-speech engines. Long technical talks (30–90+ minutes) also frequently hit LLM context/output limits or single-provider free-tier rate limits (HTTP 429).

## Solution

`yt-tech-dubber` is a local Python application with both a sleek Gradio Web UI and a CLI that accepts any YouTube URL, extracts the **Source Video** title and English **Transcript**, splits it cleanly into sentence-aligned **Transcript Chunks**, transforms it into a natural spoken Arabic **Dubbing Script** (preserving all English technical terminology verbatim and enforcing plain-text TTS safety) using a multi-provider **AI Provider** router with an automatic **Fallback Chain**, and synthesizes natural Arabic audio via free Microsoft neural voices (`edge-tts`), saving both `.txt` and `.mp3` artifacts into `outputs/`.

## User Stories

1. As a listener, I want to paste any YouTube URL format (`watch?v=`, `youtu.be/`, `shorts/`, `embed/`, `live/`, or mobile URLs), so that I do not have to manually clean links before dubbing.
2. As a listener, I want the application to fetch the **Source Video** title automatically without needing a YouTube Data API key, so that saved files have human-readable names.
3. As a listener, I want English **Transcript** extraction to work safely across both current (`youtube-transcript-api` v1.x) and legacy API signatures, so that environment version differences do not break extraction.
4. As a listener, I want long 30–90+ minute videos automatically split into sentence-aligned **Transcript Chunks** and stitched back together seamlessly, so that long talks never truncate or fail token limits.
5. As a user with free API keys, I want to configure Google Gemini (`gemini-2.5-flash`), Groq (`llama-3.3-70b-versatile`), OpenRouter (configurable free model), and any custom OpenAI-compatible endpoint in `.env`, so that I can run the tool at zero cost.
6. As a user, I want to pick a preferred primary **AI Provider** (or `auto`) and rely on an automatic **Fallback Chain** whenever a provider fails or hits HTTP 429 rate limits, so that dubbing finishes without manual restarts.
7. As a listener, I want to choose between `full` **Dubbing Mode** (complete faithful technical translation) and `summary` **Dubbing Mode** (structured spoken audio breakdown removing filler), so that I can match my available listening time.
8. As a listener, I want to choose between `egyptian` **Arabic Style** (natural Egyptian technical Arabic) and `msa` **Arabic Style** (clean Modern Standard Arabic), so that the audio matches my preferred listening style.
9. As a technical listener, I want every technical/AI term, framework, tool name, and acronym (such as AI, Agent, Harness, Prompt, API, CLI, Workflow, Tokens, MCP, Model Routing, Fine-tuning, RAG, GitHub, Docker) kept verbatim in English inside Arabic sentences, so that technical meaning stays crystal clear.
10. As a listener, I want sentences rewritten naturally for spoken audio with proper Arabic punctuation and zero Markdown symbols (`*`, `#`, `-`, backticks, bullet lists), so that the TTS engine sounds natural and never reads formatting characters aloud.
11. As a listener, I want free natural Arabic speech synthesis via `edge-tts` with four curated **Voice Presets** (`ar-EG-ShakirNeural` default, `ar-EG-SalmaNeural`, `ar-SA-HamedNeural`, `ar-SA-ZariyahNeural`) and adjustable speech rate (`-10%` to `+30%`, default `+5%`), so that I can tailor the narrator and pace.
12. As a listener, I want both the cleaned Arabic **Dubbing Script** (`.txt`) and generated audio (`.mp3`) saved cleanly inside `outputs/` named by video title and ID, so that I can archive or replay them offline.
13. As a Web UI user, I want a fast local Gradio interface with live progress steps (`Fetching -> Translating -> Generating Audio`), in-browser MP3 playback, RTL Arabic script viewer with one-click copy, and direct file downloads, so that I can use the app effortlessly from my browser.
14. As a terminal user, I want a clean CLI accepting a YouTube URL and flags for provider, mode, dialect, voice, and speech rate, so that I can dub videos quickly from scripts or the shell.

## Implementation Decisions

- **Domain Models Module**: Centralize immutable value types and enums for **Source Video**, **Dubbing Mode**, **Arabic Style**, **AI Provider**, **Voice Preset**, **ProgressUpdate**, and **Dubbing Output** so primitives and option bags do not scatter across modules.
- **Transcript Module**: Support all YouTube URL formats via strict 11-character ID validation, best-effort oEmbed title lookup with fallback to video ID, dual v1.x/legacy `youtube-transcript-api` adapter (instantiating per call since v1.x is not thread-safe), and sentence-boundary chunking with word-boundary fallback for oversized sentences.
- **Prompts & Deterministic Sanitizer**: Enforce all four non-negotiable rules in the system prompt for every LLM call AND run a deterministic plain-text TTS sanitizer after generation to strip residual Markdown headings, bold/italic markers, code fences, inline backticks (preserving inner technical terms), bullet markers, and Markdown links without corrupting identifiers containing underscores.
- **Multi-Chunk Summary Synthesis**: For `full` mode, translate each **Transcript Chunk** sequentially with chunk-position context and stitch them cleanly. For `summary` mode on multi-chunk videos, summarize each chunk and run a final synthesis pass if multiple chunk summaries exist so the spoken breakdown stays cohesive.
- **Multi-Provider AI Router**: Load provider credentials from `.env` via `python-dotenv`. Route Gemini through `google-genai` (detecting HTTP 429 / `RESOURCE_EXHAUSTED` on `ClientError`) and route Groq, OpenRouter, and Custom OpenAI-compatible endpoints through the `openai` SDK with `max_retries=1` so the **Fallback Chain** advances promptly on 429 or transport failures. Record every provider failure for transparent diagnostics.
- **TTS Module**: Format speech rates strictly to `edge-tts` v7 regex (`^[+-]\d+%$`) bounded to `-10%`..`+30%` (default `+5%`). Synthesize MP3 via `edge-tts` (`save_sync` / async `save`), persist UTF-8 `.txt` and `.mp3` with Windows-safe sanitized filenames in `outputs/`.
- **Unified Pipeline**: Provide one orchestration seam consumed by both the Gradio Web UI and the CLI, emitting structured progress updates (`fetching`, `translating`, `synthesizing`, `done`).
- **Gradio 6 UI**: Follow Gradio 6 API conventions (`theme`/`css` passed to `launch()`, `buttons=["copy"]` and `rtl=True` on Arabic script textbox, `type="filepath"` and `buttons=["download"]` on audio player, generator yields for live progress). Expose a factory builder so automated tests can construct and verify the UI cleanly without starting a blocking server.

## Testing Decisions

- **What makes a good test**: Test observable behavior at public module seams using dependency injection at external boundaries (YouTube transcript API, HTTP oEmbed, LLM provider adapters, `edge-tts` communicator). Never mock internal collaborators or assert private helpers.
- **Pre-agreed testing seams**:
  1. **Transcript extraction & chunking seam**: URL parsing across all YouTube formats, v1.x vs legacy transcript API normalization, oEmbed title fallback, and sentence-boundary chunking invariants (no dropped content, bounds respected).
  2. **Prompt & TTS sanitizer seam**: Verifying prompt rules across modes/styles and deterministic removal of all forbidden Markdown syntax while preserving English technical terms and Arabic punctuation.
  3. **LLM router & fallback chain seam**: Primary provider selection, automatic fallback on HTTP 429 and generic failures, mid-video chunk fallback, and clear error aggregation when all providers fail.
  4. **TTS & output persistence seam**: Rate validation/formatting (`0` -> `"+0%"`, `+5%`, out-of-range rejection), Windows-safe filename generation, and saving paired `.txt` + `.mp3` outputs.
  5. **End-to-end pipeline & UI/CLI smoke seam**: Running the full pipeline with injected fake boundaries, verifying progress stages (`Fetching -> Translating -> Generating Audio`), CLI argument parsing, and Gradio UI construction without errors.
- **Prior art**: Greenfield repository; tests live under `tests/` using `pytest`.

## Out of Scope

- Video downloading, audio/video muxing (`ffmpeg`), or burned-in subtitles.
- Local Whisper transcription fallback for videos that have no English transcript.
- Cloud deployment, user authentication, or multi-user job queues.

## Further Notes

- Verified primary-source compatibility on Python 3.14.11 (Windows x64) in `docs/research/dependencies.md`.
