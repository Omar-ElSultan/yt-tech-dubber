"""Unit tests for redacted persistent logging, issues journal, and diagnostic log APIs."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from live_server import create_live_app
from src.diagnostics import diagnose_error, log_event, log_issue, read_recent_logs, redact_secrets


def test_redact_secrets_strips_all_supported_key_formats() -> None:
    sample = (
        "gemini=AIzaSyAbCdEfGhIjKlMnOpQrStUv "
        "studio=AQ.Ab8RN6SecretTokenValue123 "
        "auth=Bearer eyJhbGciOiJIUzI1NiJ9.abcdef "
        "enc=enc:dpapi:AQAAANCMnd8BFdERjHoAwECl"
    )
    cleaned = redact_secrets(sample)
    for leak in (
        "AIzaSyAbCdEfGhIjKlMnOpQrStUv",
        "AQ.Ab8RN6SecretTokenValue123",
        "eyJhbGciOiJIUzI1NiJ9.abcdef",
        "AQAAANCMnd8BFdERjHoAwECl",
    ):
        assert leak not in cleaned
    assert cleaned.count("[REDACTED]") >= 4


def test_diagnose_error_covers_google_ai_studio_and_system_categories() -> None:
    cause_daily, sol_daily = diagnose_error(
        "tts_gemini",
        "429 RESOURCE_EXHAUSTED GenerateRequestsPerDayPerProjectPerModel-FreeTier limit: 10",
    )
    assert "Google AI Studio" in cause_daily and "المفتاح 2 أو 3" in sol_daily

    cause_429, sol_429 = diagnose_error("llm_router", "HTTP 429 RESOURCE_EXHAUSTED quota")
    assert "RPM" in cause_429 and "Google AI Studio" in sol_429

    cause_auth, sol_auth = diagnose_error("tts_gemini", "401 API_KEY_INVALID")
    assert "Google AI Studio" in cause_auth and "aistudio.google.com/apikey" in sol_auth

    cause_ff, sol_ff = diagnose_error("merger", "FFmpeg failed exit 1 codec error")
    assert "FFmpeg" in cause_ff and "FFprobe" in sol_ff

    cause_rev, sol_rev = diagnose_error("reveal", "SHOpenFolderAndSelectItems failed")
    assert "Windows" in cause_rev and "فتح المجلد" in sol_rev


def test_log_event_and_log_issue_write_redacted_arabic_journal(tmp_path: Path) -> None:
    app_log = tmp_path / "logs" / "app.log"
    issues_log = tmp_path / "logs" / "issues.log"

    log_event("downloader", "Started with key AIzaSySecretValue9999999", log_path=app_log)
    result = log_issue(
        "tts_gemini",
        "limit: 10 GenerateRequestsPerDay with Bearer superSecretBearerToken123",
        exc=RuntimeError("limit: 10"),
        context={"video_id": "dQw4w9WgXcQ"},
        log_path=app_log,
        issues_path=issues_log,
    )

    assert "Google AI Studio" in result["cause"]
    assert app_log.exists()
    assert issues_log.exists()

    app_text = app_log.read_text(encoding="utf-8")
    issues_text = issues_log.read_text(encoding="utf-8")
    assert "AIzaSySecretValue9999999" not in app_text
    assert "superSecretBearerToken123" not in issues_text
    assert "[REDACTED]" in app_text
    assert "[REDACTED]" in issues_text
    assert "السبب المحتمل:" in issues_text
    assert "الحل المقترح:" in issues_text
    assert "dQw4w9WgXcQ" in issues_text

    snap = read_recent_logs(max_lines=50, log_path=app_log, issues_path=issues_log)
    assert len(snap["app_log_lines"]) >= 2
    assert len(snap["issues_log_lines"]) >= 5


def test_system_logs_endpoints_enforce_local_origin(tmp_path: Path, monkeypatch) -> None:
    logs_dir = tmp_path / "logs"
    monkeypatch.setattr("live_server.get_logs_dir", lambda: logs_dir)
    monkeypatch.setattr("src.paths.get_logs_dir", lambda: logs_dir)
    monkeypatch.setattr("src.paths.get_log_file_path", lambda: logs_dir / "app.log")
    monkeypatch.setattr("src.paths.get_issues_log_path", lambda: logs_dir / "issues.log")

    log_issue("server", "test issue limit: 10 gemini-2.5-flash-tts")

    app = create_live_app(output_dir=tmp_path / "out")
    with TestClient(app) as client:
        yt = {"Origin": "https://www.youtube.com"}
        assert client.get("/api/system/logs", headers=yt).status_code == 403
        assert client.post("/api/system/open-logs-folder", headers=yt).status_code == 403

        resp = client.get("/api/system/logs")
        assert resp.status_code == 200
        data = resp.json()
        assert "app_log_path" in data
        assert "issues_log_path" in data
        assert any("limit: 10" in line for line in data["issues_log_lines"])

        with patch("live_server._reveal_in_file_manager") as mock_reveal:
            open_resp = client.post("/api/system/open-logs-folder")
            assert open_resp.status_code == 200
            mock_reveal.assert_called_once()
            assert open_resp.json()["ok"] is True
