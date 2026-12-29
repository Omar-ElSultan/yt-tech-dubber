# Changelog

All notable changes to **Omar ElSultan dubber (`yt-tech-dubber`)** will be documented in this file.

## [2.2.0] - 2026-12-29

### Added
- **Caption-less Video Fallback:** Automatic `NoCaptionsError` detection, lightweight `<=64 kbps` Opus audio download, Gemini Files API transcription with strict monotonic timestamp validation, guaranteed remote file cleanup, and `cues.json` persistence.
- **Unified Pydantic Schemas & Opt-In Batch Runner:** Added unified API request/response schemas and opt-in `GeminiBatchRunner` (`GEMINI_USE_BATCH_API=true`).
- **Diagnostics & Issue Registry:** Rotating structured JSONL telemetry (`logs/events.jsonl`), deduplicated `issue_registry.json`, Markdown improvement reports, in-app viewer, and global exception hooks with recursive secret redaction.
- **Quota Governance:** Pre-export `QuotaPreflight` endpoint (`POST /api/jobs/preflight`), persistent Pacific-day `UsageLedger`, and graceful `PAUSED_QUOTA` pause/resume.
- **Crash-Safe Lossless Audio Cache:** Schema-v2 atomic 24 kHz mono WAV `SegmentStore` with LRU eviction (`DUBBER_CACHE_MAX_GB`).
- **Broadcast Audio Sync & Loudness:** Single-pass PCM `atempo` fitting, one-shot `target_chars` shortening retry, non-overlapping push aligner (`<=2.0s` drift cap + 150ms fade-out), and EBU R128 `loudnorm`.
- **Community & CI:** Added `CONTRIBUTING.md`, `SECURITY.md`, `CHANGELOG.md`, issue/PR templates, and Windows GitHub Actions CI (`python-ci.yml`).

### Changed
- Reorganized `src/` into layered subpackages (`app/`, `domain/`, `infra/`, `media/`, `pipeline/`, `providers/`).
- Split the monolithic `live_server.py` into focused FastAPI routers under `src/app/` (26 OpenAPI routes preserved).
- Extracted `ExportJobRunner`, atomic `JobManifest`, and shared `SegmentDubber` unit with parallel `DOWNLOAD || DUB` execution.
- Unified `cli.py` over `DownloadJobManager` so CLI and Desktop Studio share the same export engine.

### Removed
- Removed legacy Gradio UI (`app.py`), monolithic `src/pipeline.py`, legacy `build_release.py`, and vestigial multi-vendor enums.
