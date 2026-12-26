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
