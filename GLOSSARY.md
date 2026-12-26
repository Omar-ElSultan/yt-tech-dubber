# yt-tech-dubber

Local Python application that transforms English technical and AI YouTube videos into natural spoken Arabic dubbing scripts and audio while strictly preserving English technical terminology.

## Language

**Source Video**:
A YouTube video identified by its 11-character video ID and display title, from which an English **Transcript** is fetched.
_Avoid_: Clip, media item, link

**Transcript**:
The extracted English spoken text of a **Source Video**, joined into clean prose ready for splitting into **Transcript Chunks**.
_Avoid_: Captions, subtitles, raw text

**Transcript Chunk**:
A sentence-boundary-aligned slice of a **Transcript** bounded so an **AI Provider** never hits context or output truncation on long videos.
_Avoid_: Segment, batch, part

**Dubbing Mode**:
The transformation strategy applied to a **Transcript**: `full` (complete faithful technical translation) or `summary` (structured spoken breakdown omitting filler).
_Avoid_: Output type, rewrite mode

**Arabic Style**:
The spoken Arabic register of a **Dubbing Script**: `egyptian` (natural Egyptian technical Arabic) or `msa` (clean Modern Standard Arabic).
_Avoid_: Language, tone, accent

**Dubbing Script**:
The final stitched, plain-text Arabic narration ready for speech synthesis, keeping English technical terms verbatim and stripping all Markdown formatting.
_Avoid_: Translation, article, markdown output

**AI Provider**:
A configured LLM backend (`gemini`, `groq`, `openrouter`, or `custom`) that transforms a **Transcript Chunk** into Arabic text.
_Avoid_: Model, vendor, API

**Fallback Chain**:
The ordered list of configured **AI Providers** attempted automatically when the primary **AI Provider** fails or returns HTTP 429 rate-limit errors.
_Avoid_: Retry list, backup router

**Voice Preset**:
A curated Arabic neural voice (`ar-EG-ShakirNeural`, `ar-EG-SalmaNeural`, `ar-SA-HamedNeural`, `ar-SA-ZariyahNeural`) paired with a configurable speech rate for synthesis.
_Avoid_: Speaker, narrator

**Dubbing Output**:
The paired `.txt` **Dubbing Script** and `.mp3` audio recording saved under `outputs/` and named cleanly from the **Source Video** title and ID.
_Avoid_: Export, bundle, result files

**Timed Segment**:
A natural 14–24 second timestamped speech window (`start`, `end`, `text`) grouped from consecutive YouTube transcript cues for real-time synced playback.
_Avoid_: Cue cluster, audio slice

**Live Dubbing Session**:
A stateful real-time dubbing session for a **Source Video** that maintains a rolling priority prefetch buffer and persistent disk cache of time-aligned Arabic audio segments shared by the Local Live Synced Player and Chrome Extension.
_Avoid_: Stream job, live pipeline

**Video Probe Info**:
Format and metadata snapshot extracted from a YouTube **Source Video** via `yt-dlp` (title, channel, duration, thumbnail, available height/codec tiers, and English caption availability) prior to downloading.
_Avoid_: Video dump, info dict

**Export Format**:
The output container or audio encoding chosen for a **Download Merge Job** (`mp4`, `mkv`, `webm` for video; `mp3`, `m4a`, `wav`, `opus` for audio-only).
_Avoid_: File type, extension string

**Audio Mix Mode**:
How the time-aligned Arabic dubbing track combines with the source video's original English audio during muxing: `voiceover_duck` (Arabic over ducked English), `replace` (Arabic only), or `dual_track` (separate selectable Arabic and English streams in MP4/MKV).
_Avoid_: Sound mode, merge style

**Download Merge Job**:
A background task that downloads the selected video quality (when requested), reuses cached or synthesizes missing Arabic **Timed Segments**, assembles a sample-accurate WAV timeline, and muxes the final **Export Format** with optional `.srt` subtitles.
_Avoid_: Export job, render task

**Desktop Studio**:
The native Windows `pywebview` application (`desktop_app.py`) hosting the unslop **Live Watch**, **Download & Merge**, and **Local Library** interface backed by `live_server.py`.
_Avoid_: Wrapper app, web shell
