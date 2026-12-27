"""Unit tests for redacted persistent logging, issues journal, structured JSONL logs, and APIs."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

import live_server
from live_server import create_live_app
from src.infra import diagnostics
from src.infra.diagnostics import (
    build_improvement_report_markdown,
    classify_issue_category,
    clear_logs,
    diagnose_error,
    get_issues_summary,
    install_global_exception_hooks,
    issue_fingerprint,
    log_event,
    log_issue,
    log_json,
    read_recent_logs,
    redact_secrets,
    write_improvement_report,
)
from src.pipeline.export_job import ExportJobRunner, JobManifest, serialize_request
from src.providers.gemini_gateway import GeminiGateway, RetryPolicy, UsageLedger
from src.domain.models import (
    ArabicStyle,
    DownloadMergeRequest,
    ExportKind,
    OutputFormat,
    ProviderName,
    TranscriptCue,
)
from tests.fakes import FakeGeminiClient


class _FakeAPIError(Exception):
    def __init__(self, message: str, *, code: int, status: str) -> None:
        super().__init__(message)
        self.code = code
        self.status = status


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
    monkeypatch.setattr("src.infra.paths.get_logs_dir", lambda: logs_dir)
    monkeypatch.setattr("src.infra.paths.get_log_file_path", lambda: logs_dir / "app.log")
    monkeypatch.setattr("src.infra.paths.get_issues_log_path", lambda: logs_dir / "issues.log")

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


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_log_json_writes_redacted_jsonl_and_rotates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert diagnostics._MAX_EVENTS_LOG_BYTES == 5 * 1024 * 1024
    assert diagnostics._EVENTS_LOG_BACKUP_COUNT == 3

    logs_dir = tmp_path / "logs"
    monkeypatch.setattr("src.infra.paths.get_logs_dir", lambda: logs_dir)
    monkeypatch.setattr(diagnostics, "_MAX_EVENTS_LOG_BYTES", 512)

    rec = log_json(
        "gemini_gateway",
        "request_error",
        latency_ms=145,
        key_slot="slot-1",
        model="gemini-2.5-flash",
        error_kind="rate_limit",
        raw_secret="AIzaSySuperSecretKey123456789",
        nested={"auth": "Bearer superSecretToken98765"},
    )
    assert rec["component"] == "gemini_gateway"
    assert rec["event"] == "request_error"
    assert rec["latency_ms"] == 145
    assert "AIzaSySuperSecretKey123456789" not in json.dumps(rec)
    assert "superSecretToken98765" not in json.dumps(rec)

    events_path = logs_dir / "events.jsonl"
    assert events_path.exists()
    rows = _read_jsonl(events_path)
    assert len(rows) == 1
    assert rows[0]["ts"]
    assert rows[0]["key_slot"] == "slot-1"
    assert rows[0]["error_kind"] == "rate_limit"
    assert "[REDACTED]" in rows[0]["raw_secret"]
    assert "[REDACTED]" in rows[0]["nested"]["auth"]

    # Exceed 512 bytes multiple times to prove 3-backup rotation works
    for idx in range(30):
        log_json(
            "rotation_test",
            "fill",
            seq=idx,
            payload="x" * 90,
        )

    assert (logs_dir / "events.jsonl.1").exists()
    assert (logs_dir / "events.jsonl.2").exists()
    assert (logs_dir / "events.jsonl.3").exists()
    assert not (logs_dir / "events.jsonl.4").exists()


def test_gemini_gateway_emits_structured_jsonl_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    logs_dir = tmp_path / "logs"
    monkeypatch.setattr("src.infra.paths.get_logs_dir", lambda: logs_dir)

    now = [100.0]

    def _clock() -> float:
        now[0] += 0.05
        return now[0]

    clients = {
        "key-a": FakeGeminiClient(
            responses=[_FakeAPIError("429 RESOURCE_EXHAUSTED rpm", code=429, status="RESOURCE_EXHAUSTED")]
        ),
        "key-b": FakeGeminiClient(responses=["ترجمة سليمة"]),
    }
    gw = GeminiGateway(
        keys=["key-a", "key-b"],
        slot_names=["slot-a", "slot-b"],
        client_factory=lambda k: clients[k],
        policy=RetryPolicy(max_attempts_per_slot=1, base_delay_s=0.0, max_delay_s=0.0),
        ledger=UsageLedger(persist=False),
        clock=_clock,
        sleep=lambda _s: None,
    )

    res = gw.generate_text(models=["gemini-2.5-flash"], system_prompt="sys", user_prompt="hello")
    assert res.value == "ترجمة سليمة"

    events = _read_jsonl(logs_dir / "events.jsonl")
    gw_events = [e for e in events if e.get("component") == "gemini_gateway"]
    assert len(gw_events) == 2

    err_ev, ok_ev = gw_events
    assert err_ev["event"] == "request_error"
    assert err_ev["key_slot"] == "slot-a"
    assert err_ev["model"] == "gemini-2.5-flash"
    assert err_ev["error_kind"] == "rate_limit"
    assert isinstance(err_ev["latency_ms"], int) and err_ev["latency_ms"] >= 0

    assert ok_ev["event"] == "request_ok"
    assert ok_ev["key_slot"] == "slot-b"
    assert ok_ev["model"] == "gemini-2.5-flash"
    assert ok_ev["error_kind"] is None
    assert isinstance(ok_ev["latency_ms"], int) and ok_ev["latency_ms"] >= 0


def test_export_job_emits_structured_stage_transition_jsonl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    logs_dir = tmp_path / "logs"
    monkeypatch.setattr("src.infra.paths.get_logs_dir", lambda: logs_dir)

    pcm = b"\x00\x00" * 24000
    gw = GeminiGateway(
        keys=["k1"],
        slot_names=["slot-1"],
        client_factory=lambda _k: FakeGeminiClient(default_text="مرحبا بالعالم", default_pcm=pcm),
        policy=RetryPolicy(max_attempts_per_slot=1, base_delay_s=0.0, max_delay_s=0.0),
        ledger=UsageLedger(persist=False),
        sleep=lambda _s: None,
    )

    out_dir = tmp_path / "out"
    req = DownloadMergeRequest(
        url="https://youtu.be/dQw4w9WgXcQ",
        export_kind=ExportKind.AUDIO_DUBBED,
        output_format=OutputFormat.MP3,
        provider=ProviderName.GEMINI,
        style=ArabicStyle.EGYPTIAN,
        voice="Charon",
        output_dir=out_dir,
    )
    manifest = JobManifest(
        job_id="jobjson1",
        request=serialize_request(req),
        video_id="dQw4w9WgXcQ",
        stage="queued",
    )

    def _fake_build_track(_segs, _dur, out_wav: Path, **_kw) -> Path:
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        out_wav.write_bytes(b"RIFFfake")
        return out_wav

    def _fake_export_audio(_wav: Path, out_path: Path, **_kw) -> Path:
        out_path.write_bytes(b"ID3fake")
        return out_path

    runner = ExportJobRunner(
        gateway=gw,
        cache_root=out_dir / "_live_cache",
        build_track_fn=_fake_build_track,
        export_audio_fn=_fake_export_audio,
        probe_media_fn=lambda _p: {"duration": 5.0},
        title_fn=lambda _vid: "Log Demo",
        auto_fit_duration=False,
    )

    result = runner.run(
        manifest,
        on_progress=lambda _p, _m: None,
        cancel_event=threading.Event(),
        prefetched_cues=[TranscriptCue(text="Hello world", start=0.0, duration=4.0)],
    )
    assert result.stage == "done"

    events = _read_jsonl(logs_dir / "events.jsonl")
    job_events = [e for e in events if e.get("component") == "export_job"]
    stages = [e["stage"] for e in job_events]
    assert stages == ["probing", "dubbing", "merging", "done"]
    assert all(e["job_id"] == "jobjson1" and e["video_id"] == "dQw4w9WgXcQ" for e in job_events)
    assert job_events[-1]["output_filename"] == result.output_filename
    assert "elapsed_s" in job_events[-1]

    # Gateway events from the same job also landed in events.jsonl
    gw_events = [e for e in events if e.get("component") == "gemini_gateway"]
    assert any(e["kind"] == "text" and e["event"] == "request_ok" for e in gw_events)
    assert any(e["kind"] == "tts" and e["event"] == "request_ok" for e in gw_events)


def test_export_job_emits_paused_quota_jsonl_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    logs_dir = tmp_path / "logs"
    monkeypatch.setattr("src.infra.paths.get_logs_dir", lambda: logs_dir)

    quota_err = _FakeAPIError(
        "429 RESOURCE_EXHAUSTED GenerateRequestsPerDayPerProjectPerModel limit: 10",
        code=429,
        status="RESOURCE_EXHAUSTED",
    )

    def _scripted_audio_quota(kwargs: dict) -> object:
        config = kwargs.get("config")
        modalities = getattr(config, "response_modalities", None) or []
        if "AUDIO" in modalities:
            raise quota_err
        return "مرحبا"

    gw = GeminiGateway(
        keys=["k1"],
        slot_names=["slot-1"],
        client_factory=lambda _k: FakeGeminiClient(responses=[_scripted_audio_quota, _scripted_audio_quota, _scripted_audio_quota, _scripted_audio_quota]),
        policy=RetryPolicy(max_attempts_per_slot=1, base_delay_s=0.0, max_delay_s=0.0),
        ledger=UsageLedger(persist=False),
        sleep=lambda _s: None,
    )

    out_dir = tmp_path / "out"
    req = DownloadMergeRequest(
        url="https://youtu.be/dQw4w9WgXcQ",
        export_kind=ExportKind.AUDIO_DUBBED,
        output_format=OutputFormat.MP3,
        provider=ProviderName.GEMINI,
        style=ArabicStyle.EGYPTIAN,
        voice="Charon",
        output_dir=out_dir,
    )
    manifest = JobManifest(
        job_id="jobquota1",
        request=serialize_request(req),
        video_id="dQw4w9WgXcQ",
        stage="queued",
    )
    runner = ExportJobRunner(
        gateway=gw,
        cache_root=out_dir / "_live_cache",
        title_fn=lambda _vid: "Quota Demo",
        auto_fit_duration=False,
    )

    result = runner.run(
        manifest,
        on_progress=lambda _p, _m: None,
        cancel_event=threading.Event(),
        prefetched_cues=[TranscriptCue(text="Hello world", start=0.0, duration=4.0)],
    )
    assert result.stage == "paused_quota"

    events = _read_jsonl(logs_dir / "events.jsonl")
    job_events = [e for e in events if e.get("component") == "export_job"]
    assert job_events[-1]["stage"] == "paused_quota"
    assert job_events[-1]["job_id"] == "jobquota1"
    assert job_events[-1]["error"]

    tts_errs = [
        e for e in events if e.get("component") == "gemini_gateway" and e.get("kind") == "tts"
    ]
    assert any(e["error_kind"] == "daily_quota" for e in tts_errs)


def test_live_server_module_split_contracts_and_line_budget() -> None:
    from src.app import jobs_api, live_api, settings_api, win_shell

    server_path = Path(live_server.__file__).resolve()
    line_count = len(server_path.read_text(encoding="utf-8").splitlines())
    assert line_count < 250, f"live_server.py must stay under 250 lines (got {line_count})"

    for attr in (
        "APP_VERSION",
        "DEFAULT_LIVE_HOST",
        "DEFAULT_LIVE_PORT",
        "app",
        "create_live_app",
        "_reveal_in_file_manager",
        "_win32_open_and_select",
        "_pick_folder_native",
        "_media_type_for",
    ):
        assert hasattr(live_server, attr), f"live_server missing required symbol {attr}"

    assert callable(win_shell._win32_open_and_select)
    assert callable(win_shell._reveal_in_file_manager)
    assert callable(win_shell._pick_folder_native)
    assert callable(settings_api.build_settings_router)
    assert callable(jobs_api.build_jobs_router)
    assert callable(live_api.build_live_router)


def test_issue_registry_deduplicates_recurring_errors_and_builds_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    logs_dir = tmp_path / "logs"
    monkeypatch.setattr("src.infra.paths.get_logs_dir", lambda: logs_dir)
    monkeypatch.setattr("src.infra.paths.get_log_file_path", lambda: logs_dir / "app.log")
    monkeypatch.setattr("src.infra.paths.get_issues_log_path", lambda: logs_dir / "issues.log")
    monkeypatch.setattr("src.infra.paths.get_events_log_path", lambda: logs_dir / "events.jsonl")
    monkeypatch.setattr("src.infra.paths.get_issue_registry_path", lambda: logs_dir / "issue_registry.json")
    monkeypatch.setattr("src.infra.paths.get_improvement_report_path", lambda: logs_dir / "improvement_report.md")

    cat = classify_issue_category("merger", "FFmpeg failed with exit code 1")
    assert cat == "ffmpeg_media"
    fp1 = issue_fingerprint("jobs", "ffmpeg_media", "Job 8efe659945a4 failed: exit 1")
    fp2 = issue_fingerprint("jobs", "ffmpeg_media", "Job 1ab23b5a4497 failed: exit 1")
    assert fp1 == fp2

    r1 = log_issue(
        "jobs",
        "Job 8efe659945a4 failed: FFmpeg codec error with AIzaSyLeakSecret123456",
        exc=RuntimeError("codec failed"),
        context={"video_id": "abc123"},
    )
    r2 = log_issue(
        "jobs",
        "Job 1ab23b5a4497 failed: FFmpeg codec error with AIzaSyLeakSecret987654",
        exc=RuntimeError("codec failed"),
        context={"video_id": "xyz789"},
    )
    assert r1["fingerprint"] == r2["fingerprint"]
    assert r1["category"] == "ffmpeg_media"

    # Log a second distinct issue
    log_issue("ui_error", "TypeError: Cannot read properties of undefined")

    summary = get_issues_summary()
    assert summary["total_occurrences"] == 3
    assert summary["unique_issues"] == 2
    assert summary["top_category"] == "ffmpeg_media"
    assert summary["top_issues"][0]["count"] == 2
    assert summary["top_issues"][0]["component"] == "jobs"
    assert summary["by_component"]["jobs"] == 2
    assert summary["by_component"]["ui_error"] == 1

    # Confirm log_issue also emitted structured JSONL events
    events = _read_jsonl(logs_dir / "events.jsonl")
    issue_events = [e for e in events if e.get("event") == "issue"]
    assert len(issue_events) == 3
    assert "AIzaSyLeakSecret" not in json.dumps(issue_events)

    # Confirm markdown report is redacted and complete
    report = write_improvement_report()
    md_path = Path(report["path"])
    assert md_path.exists()
    md = report["markdown"]
    assert "Total Occurrences:** `3`" in md
    assert "Unique Issues:** `2`" in md
    assert "ffmpeg_media" in md
    assert "AIzaSyLeakSecret123456" not in md
    assert "AIzaSyLeakSecret987654" not in md

    # Confirm clear_logs safely resets handlers & removes files
    cleared = clear_logs()
    assert cleared["cleared"] is True
    assert get_issues_summary()["total_occurrences"] == 0
    assert not (logs_dir / "issue_registry.json").exists()
    assert not (logs_dir / "issues.log").exists()

    # Writing again after clear must still work cleanly
    log_issue("downloader", "Fresh error after clear")
    assert get_issues_summary()["total_occurrences"] == 1


def test_issues_and_client_error_endpoints_enforce_origin_and_persist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    logs_dir = tmp_path / "logs"
    monkeypatch.setattr("live_server.get_logs_dir", lambda: logs_dir)
    monkeypatch.setattr("src.infra.paths.get_logs_dir", lambda: logs_dir)
    monkeypatch.setattr("src.infra.paths.get_log_file_path", lambda: logs_dir / "app.log")
    monkeypatch.setattr("src.infra.paths.get_issues_log_path", lambda: logs_dir / "issues.log")
    monkeypatch.setattr("src.infra.paths.get_events_log_path", lambda: logs_dir / "events.jsonl")
    monkeypatch.setattr("src.infra.paths.get_issue_registry_path", lambda: logs_dir / "issue_registry.json")
    monkeypatch.setattr("src.infra.paths.get_improvement_report_path", lambda: logs_dir / "improvement_report.md")

    app = create_live_app(output_dir=tmp_path / "out")
    with TestClient(app) as client:
        yt = {"Origin": "https://www.youtube.com"}
        assert client.get("/api/system/issues/summary", headers=yt).status_code == 403
        assert client.get("/api/system/issues/report", headers=yt).status_code == 403
        assert client.post("/api/system/issues/report", headers=yt).status_code == 403
        assert client.post("/api/system/logs/clear", headers=yt).status_code == 403
        assert (
            client.post(
                "/api/system/client-error",
                json={"source": "error", "message": "boom"},
                headers=yt,
            ).status_code
            == 403
        )

        # Report a frontend runtime error with a fake secret
        ce = client.post(
            "/api/system/client-error",
            json={
                "source": "error",
                "message": "Uncaught ReferenceError: foo is not defined AIzaSyFrontendLeak1234",
                "stack": "ReferenceError: foo\n    at bar (/static/app.js:42:5)",
                "url": "/",
                "line": 42,
                "col": 5,
            },
        )
        assert ce.status_code == 200
        assert ce.json()["logged"] is True
        assert ce.json()["category"] == "ui_runtime"

        summary = client.get("/api/system/issues/summary")
        assert summary.status_code == 200
        sdata = summary.json()
        assert sdata["total_occurrences"] == 1
        assert sdata["top_issues"][0]["component"] == "ui_error"
        assert "AIzaSyFrontendLeak1234" not in json.dumps(sdata)

        logs = client.get("/api/system/logs")
        assert logs.status_code == 200
        ldata = logs.json()
        assert "events_log_path" in ldata
        assert "issue_registry_path" in ldata
        assert "summary" in ldata
        assert ldata["summary"]["total_occurrences"] == 1

        rep = client.post("/api/system/issues/report")
        assert rep.status_code == 200
        assert Path(rep.json()["path"]).exists()
        assert "ui_error" in rep.json()["markdown"]
        assert "AIzaSyFrontendLeak1234" not in rep.json()["markdown"]

        clr = client.post("/api/system/logs/clear")
        assert clr.status_code == 200
        assert clr.json()["cleared"] is True
        assert client.get("/api/system/issues/summary").json()["total_occurrences"] == 0


def test_global_threading_exception_hook_logs_uncaught_thread_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    logs_dir = tmp_path / "logs"
    monkeypatch.setattr("src.infra.paths.get_logs_dir", lambda: logs_dir)
    monkeypatch.setattr("src.infra.paths.get_log_file_path", lambda: logs_dir / "app.log")
    monkeypatch.setattr("src.infra.paths.get_issues_log_path", lambda: logs_dir / "issues.log")
    monkeypatch.setattr("src.infra.paths.get_events_log_path", lambda: logs_dir / "events.jsonl")
    monkeypatch.setattr("src.infra.paths.get_issue_registry_path", lambda: logs_dir / "issue_registry.json")

    install_global_exception_hooks()

    def _boom() -> None:
        raise ValueError("worker thread exploded")

    t = threading.Thread(target=_boom, name="diag-test-worker")
    t.start()
    t.join(timeout=2.0)

    summary = get_issues_summary()
    assert summary["total_occurrences"] >= 1
    assert any(
        item["component"] == "thread:diag-test-worker"
        and "worker thread exploded" in item["sample_message"]
        for item in summary["top_issues"]
    )
