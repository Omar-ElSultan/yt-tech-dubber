# yt-tech-dubber Agent Guide

## Agent skills

### Issue tracker

Issues and specs are tracked as local markdown files under `.scratch/`. See `docs/agents/issue-tracker.md`.

### Triage labels

Canonical five-role triage label vocabulary (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context repo (`GLOSSARY.md` and `docs/adr/` at the repo root). See `docs/agents/domain.md`.

## Coding Standards

- Python 3.11+ with type hints on all public functions and dataclasses/TypedDicts.
- Keep modules focused on a single responsibility (`src/transcript.py`, `src/prompts.py`, `src/sanitizer.py`, `src/llm_router.py`, `src/tts.py`, `src/pipeline.py`).
- Never silently swallow provider errors; record per-provider failure reasons when advancing the fallback chain and raise a clear aggregated error if all providers fail.
- Never hardcode API keys or commit `.env` or generated `outputs/`.
- Enforce plain-text TTS safety deterministically (post-LLM Markdown sanitization) in addition to prompt rules.
- All public seams must have fast, deterministic unit/integration tests that do not require live network calls or paid API keys.
