# Contributing to Omar ElSultan dubber (`yt-tech-dubber`)

Thank you for contributing to **Omar ElSultan dubber**! Please review [`AGENTS.md`](AGENTS.md) for codebase conventions and architecture boundaries before submitting changes.

## Development Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

## Verification Before Opening a Pull Request

All unit and integration tests run offline using `tests/fakes.py` (no API keys or network required):

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe desktop_app.py --smoke-test
```

## Architecture & Security Checklist

- Route all Google AI Studio text, TTS, and Files API calls through `src/providers/gemini_gateway.py`.
- Never log, commit, or serialize raw API keys (`AIza*`, `AQ.Ab8*`).
- Keep sensitive local routes (`/api/system/*`, `/api/library/*`, `/api/jobs/*`) protected by the localhost origin guard.
- Follow [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `docs:`, `refactor:`, `test:`, `ci:`).

## Pull Requests

- Keep pull requests focused and describe the problem, solution, and verification output.
- Add or update offline unit tests for behavioral changes.
- Confirm GitHub Actions CI passes.
