"""Deterministic tests for src/providers/gemini_gateway.py using fake clock, fake sleep, and FakeGeminiClient."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from google.genai import errors as genai_errors

import live_server
from src.providers.gemini_gateway import (
    AUTH_COOLDOWN_S,
    EmptyResponseError,
    ErrorKind,
    GatewayExhaustedError,
    GeminiGateway,
    RetryPolicy,
    UsageLedger,
    classify_error,
    key_fingerprint,
)
from src.pipeline.realtime import LiveSessionManager
from tests.fakes import FakeGeminiClient


class _FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


# ---------------------------------------------------------------------------
# 1. Error classification & secret redaction
# ---------------------------------------------------------------------------


def test_classify_error_handles_api_errors_httpx_and_string_fallbacks() -> None:
    # Structured APIError codes
    c401 = classify_error(genai_errors.ClientError(401, {"error": {"code": 401, "status": "UNAUTHENTICATED"}}))
    assert c401.kind == ErrorKind.AUTH

    c403 = classify_error(genai_errors.ClientError(403, {"error": {"code": 403, "status": "PERMISSION_DENIED"}}))
    assert c403.kind == ErrorKind.AUTH

    # Google AI Studio returns 400 INVALID_ARGUMENT with API_KEY_INVALID for bad keys
    c400_key = classify_error(
        genai_errors.ClientError(
            400,
            {"error": {"code": 400, "status": "INVALID_ARGUMENT", "message": "API_KEY_INVALID: bad key AIzaSySecretKey12345678"}},
        )
    )
    assert c400_key.kind == ErrorKind.AUTH
    assert "AIzaSySecretKey12345678" not in c400_key.raw
    assert "[REDACTED]" in c400_key.raw

    c400 = classify_error(
        genai_errors.ClientError(400, {"error": {"code": 400, "status": "INVALID_ARGUMENT", "message": "bad payload"}})
    )
    assert c400.kind == ErrorKind.BAD_REQUEST

    c429_rpm = classify_error(
        genai_errors.ClientError(
            429,
            {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "RPM limit retry in 7s"}},
        )
    )
    assert c429_rpm.kind == ErrorKind.RATE_LIMIT
    assert c429_rpm.retry_after_s == pytest.approx(7.0)

    c429_day = classify_error(
        genai_errors.ClientError(
            429,
            {
                "error": {
                    "code": 429,
                    "status": "RESOURCE_EXHAUSTED",
                    "message": "GenerateRequestsPerDayPerProjectPerModel-FreeTier retryDelay: '40321s'",
                }
            },
        )
    )
    assert c429_day.kind == ErrorKind.DAILY_QUOTA
    assert c429_day.retry_after_s == pytest.approx(40321.0)

    c503 = classify_error(genai_errors.ServerError(503, {"error": {"code": 503, "status": "UNAVAILABLE"}}))
    assert c503.kind == ErrorKind.TRANSIENT

    # httpx / stdlib timeout and transport errors
    assert classify_error(httpx.ReadTimeout("read timed out")).kind == ErrorKind.TRANSIENT
    assert classify_error(httpx.ConnectError("connection reset")).kind == ErrorKind.TRANSIENT
    assert classify_error(TimeoutError("timed out")).kind == ErrorKind.TRANSIENT
    assert classify_error(ConnectionError("broken pipe")).kind == ErrorKind.TRANSIENT

    # Empty response
    assert classify_error(EmptyResponseError("empty")).kind == ErrorKind.EMPTY

    # String fallback guard against 40321s false positive
    c_str_daily = classify_error(RuntimeError("429 RESOURCE_EXHAUSTED retryDelay: '40321s'"))
    assert c_str_daily.kind == ErrorKind.DAILY_QUOTA


# ---------------------------------------------------------------------------
# 2. Rotation, cooldowns, retries, exhaustion, cancellation
# ---------------------------------------------------------------------------


def test_gateway_rotates_immediately_on_429_without_sleeping() -> None:
    clock = _FakeClock()
    c1 = FakeGeminiClient([RuntimeError("429 RESOURCE_EXHAUSTED: RPM hit")])
    c2 = FakeGeminiClient(["الترجمة من المفتاح الثاني"])
    clients = {"key-one": c1, "key-two": c2}

    gw = GeminiGateway(
        keys=["key-one", "key-two"],
        client_factory=lambda k: clients[k],
        policy=RetryPolicy(max_attempts_per_slot=3, base_delay_s=2.0),
        clock=clock,
        sleep=clock.sleep,
    )
    res = gw.generate_text(
        models=["gemini-3.5-flash-lite"],
        system_prompt="sys",
        user_prompt="usr",
    )

    assert res.value == "الترجمة من المفتاح الثاني"
    assert res.key_slot == f"key_{key_fingerprint('key-two')}"
    assert res.attempts == 2
    assert len(res.failures) == 1
    assert res.failures[0].is_rate_limit is True
    assert clock.sleeps == []  # rotated straight to healthy key without sleeping


def test_gateway_sleeps_honoring_retry_after_only_after_all_combos_rate_limited() -> None:
    clock = _FakeClock()
    c1 = FakeGeminiClient([
        RuntimeError("429 RESOURCE_EXHAUSTED retryDelay: '4s'"),
        "نجح في الجولة الثانية",
    ])
    c2 = FakeGeminiClient([
        RuntimeError("429 RESOURCE_EXHAUSTED retryDelay: '9s'"),
    ])
    clients = {"k1": c1, "k2": c2}

    gw = GeminiGateway(
        keys=["k1", "k2"],
        client_factory=lambda k: clients[k],
        policy=RetryPolicy(max_attempts_per_slot=3, base_delay_s=2.0),
        clock=clock,
        sleep=clock.sleep,
    )
    res = gw.generate_text(models=["m1"], system_prompt="sys", user_prompt="usr")

    assert res.value == "نجح في الجولة الثانية"
    assert res.attempts == 3
    assert sum(clock.sleeps) == pytest.approx(4.0)
    assert all(s <= 0.25 + 1e-9 for s in clock.sleeps)


def test_gateway_honors_daily_cooldown_across_calls_until_expiry() -> None:
    clock = _FakeClock(start=5000.0)
    pcm = b"\x02\x00" * 1200
    c1 = FakeGeminiClient([
        RuntimeError("429 RESOURCE_EXHAUSTED GenerateRequestsPerDay retryDelay: '1800s'"),
        pcm,  # only reachable after 1800s expiry
    ])
    c2 = FakeGeminiClient([pcm, pcm])
    clients = {"k1": c1, "k2": c2}

    gw = GeminiGateway(
        keys=["k1", "k2"],
        client_factory=lambda k: clients[k],
        policy=RetryPolicy(max_attempts_per_slot=3, base_delay_s=2.0),
        clock=clock,
        sleep=clock.sleep,
    )

    # Call 1: k1 hits daily quota (1800s), rotates to k2
    r1 = gw.generate_speech(
        models=["gemini-2.5-flash-preview-tts"],
        contents_for_model=lambda _m: "hello",
        voice="Charon",
        language_code="ar-EG",
    )
    assert r1.value == pcm
    assert len(c1.calls) == 1
    assert len(c2.calls) == 1

    # Call 2 (600s later): k1 still in daily cooldown -> 0 calls to c1!
    clock.now += 600.0
    r2 = gw.generate_speech(
        models=["gemini-2.5-flash-preview-tts"],
        contents_for_model=lambda _m: "hello 2",
        voice="Charon",
        language_code="ar-EG",
    )
    assert r2.value == pcm
    assert len(c1.calls) == 1
    assert len(c2.calls) == 2

    # Call 3 (advance past 1800s): k1 cooldown expired -> tried and succeeds!
    clock.now += 1205.0
    r3 = gw.generate_speech(
        models=["gemini-2.5-flash-preview-tts"],
        contents_for_model=lambda _m: "hello 3",
        voice="Charon",
        language_code="ar-EG",
    )
    assert r3.value == pcm
    assert len(c1.calls) == 2


def test_gateway_auth_error_skips_key_across_all_models_for_300s() -> None:
    clock = _FakeClock(start=2000.0)
    c1 = FakeGeminiClient([
        genai_errors.ClientError(401, {"error": {"code": 401, "status": "UNAUTHENTICATED"}}),
        "recovered after cooldown",
    ])
    c2 = FakeGeminiClient(["ok from k2", b"\x01\x00" * 600])
    clients = {"bad-key": c1, "good-key": c2}

    gw = GeminiGateway(
        keys=["bad-key", "good-key"],
        client_factory=lambda k: clients[k],
        clock=clock,
        sleep=clock.sleep,
    )

    # First call: bad-key fails 401 on m1 -> immediately skips m2 on bad-key and succeeds on good-key
    r1 = gw.generate_text(models=["m1", "m2"], system_prompt="sys", user_prompt="usr")
    assert r1.value == "ok from k2"
    assert len(c1.calls) == 1
    assert len(c2.calls) == 1

    # Second call with completely different TTS model within 300s -> bad-key still skipped!
    clock.now += 100.0
    r2 = gw.generate_speech(
        models=["gemini-2.5-flash-preview-tts"],
        contents_for_model=lambda _m: "text",
        voice="Charon",
        language_code="ar-EG",
    )
    assert r2.value == b"\x01\x00" * 600
    assert len(c1.calls) == 1

    # Advance past 300s auth cooldown -> bad-key tried again
    clock.now += AUTH_COOLDOWN_S
    r3 = gw.generate_text(models=["m1"], system_prompt="sys", user_prompt="usr")
    assert r3.value == "recovered after cooldown"
    assert len(c1.calls) == 2


def test_gateway_retries_503_twice_then_succeeds_in_3_attempts() -> None:
    clock = _FakeClock()
    err503 = genai_errors.ServerError(503, {"error": {"code": 503, "status": "UNAVAILABLE"}})
    c1 = FakeGeminiClient([err503, err503, "نجح في المحاولة الثالثة"])

    gw = GeminiGateway(
        keys=["k1"],
        client_factory=lambda _k: c1,
        policy=RetryPolicy(max_attempts_per_slot=3, base_delay_s=2.0, max_delay_s=30.0),
        clock=clock,
        sleep=clock.sleep,
        uniform=lambda _lo, hi: hi * 0.5,  # deterministic mid-jitter: 1.0s then 2.0s
    )
    res = gw.generate_text(models=["m1"], system_prompt="sys", user_prompt="usr")

    assert res.value == "نجح في المحاولة الثالثة"
    assert res.attempts == 3
    assert len(c1.calls) == 3
    assert len(res.failures) == 2
    assert sum(clock.sleeps) == pytest.approx(3.0)


def test_gateway_total_exhaustion_raises_with_min_wait_s() -> None:
    clock = _FakeClock(start=100.0)
    c1 = FakeGeminiClient([
        RuntimeError("429 RESOURCE_EXHAUSTED GenerateRequestsPerDay retryDelay: '7200s'")
    ])
    c2 = FakeGeminiClient([
        RuntimeError("429 RESOURCE_EXHAUSTED GenerateRequestsPerDay retryDelay: '1800s'")
    ])
    clients = {"k1": c1, "k2": c2}

    gw = GeminiGateway(
        keys=["k1", "k2"],
        client_factory=lambda k: clients[k],
        clock=clock,
        sleep=clock.sleep,
    )

    with pytest.raises(GatewayExhaustedError) as exc_info:
        gw.generate_speech(
            models=["m1"],
            contents_for_model=lambda _m: "hi",
            voice="Charon",
            language_code="ar-EG",
        )
    err = exc_info.value
    assert err.saw_daily_quota is True
    assert err.saw_auth is False
    assert err.min_wait_s == pytest.approx(1800.0)
    assert len(err.failures) == 2

    # 300s later, both still cooled down -> 0 API calls and min_wait_s shrinks to 1500s
    clock.now += 300.0
    with pytest.raises(GatewayExhaustedError) as exc_info2:
        gw.generate_speech(
            models=["m1"],
            contents_for_model=lambda _m: "hi",
            voice="Charon",
            language_code="ar-EG",
        )
    assert exc_info2.value.min_wait_s == pytest.approx(1500.0)
    assert len(c1.calls) == 1
    assert len(c2.calls) == 1


def test_gateway_cancel_during_backoff_raises_interrupted_error() -> None:
    clock = _FakeClock()
    cancel = threading.Event()
    c1 = FakeGeminiClient([
        RuntimeError("503 UNAVAILABLE"),
        "should never be reached",
    ])

    def _sleep_and_cancel(step: float) -> None:
        clock.sleep(step)
        cancel.set()

    gw = GeminiGateway(
        keys=["k1"],
        client_factory=lambda _k: c1,
        policy=RetryPolicy(max_attempts_per_slot=3, base_delay_s=4.0),
        clock=clock,
        sleep=_sleep_and_cancel,
        uniform=lambda _lo, hi: hi,
    )

    with pytest.raises(InterruptedError):
        gw.generate_text(
            models=["m1"],
            system_prompt="sys",
            user_prompt="usr",
            cancel_event=cancel,
        )
    assert len(c1.calls) == 1
    # Aborted after first <=0.25s slice rather than sleeping the full 4.0s
    assert len(clock.sleeps) == 1
    assert clock.sleeps[0] == pytest.approx(0.25)


def test_gateway_bad_request_and_empty_fail_fast_without_retrying() -> None:
    clock = _FakeClock()
    c1 = FakeGeminiClient([
        genai_errors.ClientError(400, {"error": {"code": 400, "status": "INVALID_ARGUMENT", "message": "bad"}}),
        "   ",  # empty on fallback model
    ])
    gw = GeminiGateway(
        keys=["k1"],
        client_factory=lambda _k: c1,
        policy=RetryPolicy(max_attempts_per_slot=3, base_delay_s=2.0),
        clock=clock,
        sleep=clock.sleep,
    )
    with pytest.raises(GatewayExhaustedError):
        gw.generate_text(models=["m1", "m2"], system_prompt="sys", user_prompt="usr")

    assert len(c1.calls) == 2  # 1 attempt per model, zero retries
    assert clock.sleeps == []


# ---------------------------------------------------------------------------
# 3. UsageLedger persistence, Pacific day rollover, and TTS capacity
# ---------------------------------------------------------------------------


def test_usage_ledger_persists_counts_and_rolls_over_at_pacific_midnight(tmp_path: Path) -> None:
    ledger_path = tmp_path / "usage_ledger.json"
    # 2026-06-15 23:55 PDT == 2026-06-16 06:55 UTC
    current_dt = [datetime(2026, 6, 16, 6, 55, tzinfo=timezone.utc)]

    ledger = UsageLedger(path=ledger_path, now_fn=lambda: current_dt[0])
    fp = key_fingerprint("AIzaSyRawSecretMustNeverAppearInLedger")
    ledger.record(key_fp=fp, model="gemini-2.5-flash-preview-tts", kind="tts", ok=True, latency_ms=420, error_kind=None)
    ledger.record(key_fp=fp, model="gemini-2.5-flash-preview-tts", kind="tts", ok=True, latency_ms=380, error_kind=None)
    ledger.record(key_fp=fp, model="gemini-2.5-flash-preview-tts", kind="tts", ok=False, latency_ms=100, error_kind=ErrorKind.TRANSIENT)

    assert ledger_path.exists()
    raw_text = ledger_path.read_text(encoding="utf-8")
    assert "AIzaSyRawSecretMustNeverAppearInLedger" not in raw_text
    parsed = json.loads(raw_text)
    assert "2026-06-15" in parsed["days"]

    # Reload from disk on same Pacific day
    reloaded = UsageLedger(path=ledger_path, now_fn=lambda: current_dt[0])
    assert reloaded.requests_today(fp, "gemini-2.5-flash-preview-tts") == 2
    snap = reloaded.snapshot()
    assert snap["day_pacific"] == "2026-06-15"
    assert snap["totals"]["ok"] == 2
    assert snap["totals"]["errors"] == 1
    assert snap["totals"]["attempts"] == 3
    assert snap["by_kind"]["tts"]["ok"] == 2

    # Advance 10 minutes -> 2026-06-16 00:05 PDT (past Pacific midnight!)
    current_dt[0] = datetime(2026, 6, 16, 7, 5, tzinfo=timezone.utc)
    assert reloaded.requests_today(fp, "gemini-2.5-flash-preview-tts") == 0
    assert reloaded.snapshot()["day_pacific"] == "2026-06-16"


def test_available_tts_capacity_tracks_usage_and_cooldowns(tmp_path: Path) -> None:
    clock = _FakeClock(start=1000.0)
    ledger = UsageLedger(path=tmp_path / "cap_ledger.json")
    pcm = b"\x00\x00" * 240
    c1 = FakeGeminiClient([
        pcm,
        RuntimeError("429 RESOURCE_EXHAUSTED GenerateRequestsPerDay retryDelay: '3600s'"),
    ])
    c2 = FakeGeminiClient([
        pcm,
        genai_errors.ClientError(401, {"error": {"code": 401, "status": "UNAUTHENTICATED"}}),
    ])
    clients = {"k1": c1, "k2": c2}

    gw = GeminiGateway(
        keys=["k1", "k2"],
        client_factory=lambda k: clients[k],
        ledger=ledger,
        clock=clock,
        sleep=clock.sleep,
    )
    models = ["m_tts_1", "m_tts_2"]

    # Fresh: 2 keys * 2 models * 10/day = 40
    assert gw.available_tts_capacity(models, daily_limit=10) == 40

    # 1 ok TTS call on (k1, m_tts_1) -> 39
    gw.generate_speech(
        models=["m_tts_1"],
        contents_for_model=lambda _m: "a",
        voice="Charon",
        language_code="ar-EG",
    )
    assert gw.available_tts_capacity(models, daily_limit=10) == 39

    # Next call on m_tts_1: k1 hits DAILY_QUOTA (loses remaining 9 on k1/m_tts_1), rotates to k2 (1 ok on k2/m_tts_1) -> 40 - 10 - 1 = 29
    gw.generate_speech(
        models=["m_tts_1"],
        contents_for_model=lambda _m: "b",
        voice="Charon",
        language_code="ar-EG",
    )
    assert gw.available_tts_capacity(models, daily_limit=10) == 29

    # k2 hits AUTH on m_tts_2 -> entire k2 loses remaining (9 + 10 = 19) -> only k1/m_tts_2 (10) remains
    with pytest.raises(GatewayExhaustedError):
        gw.generate_text(models=["m_tts_2"], system_prompt="s", user_prompt="u", only_key="k2")
    assert gw.available_tts_capacity(models, daily_limit=10) == 10


def test_default_client_factory_passes_timeout_in_milliseconds(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[dict[str, Any]] = []

    class _FakeGenaiClient:
        def __init__(self, *, api_key: str, http_options: Any) -> None:
            captured.append({"api_key": api_key, "http_options": http_options})
            self.models = FakeGeminiClient(["ok"]).models

    import google.genai as genai_mod

    monkeypatch.setattr(genai_mod, "Client", _FakeGenaiClient)
    gw = GeminiGateway(
        keys=["dummy-key"],
        policy=RetryPolicy(request_timeout_s=75.0),
    )
    res = gw.generate_text(models=["m1"], system_prompt="s", user_prompt="u")
    assert res.value == "ok"
    assert len(captured) == 1
    assert captured[0]["http_options"].api_version == "v1beta"
    assert captured[0]["http_options"].timeout == 75000


def test_health_exposes_usage_ledger_and_keys_update_resets_gateway(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    monkeypatch.setattr("live_server.get_env_file_path", lambda: env_file)
    monkeypatch.setattr("src.infra.paths.get_env_file_path", lambda: env_file)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY_2", raising=False)

    ledger = UsageLedger(path=tmp_path / "server_ledger.json")
    reset_called = {"count": 0}

    class _TrackedGateway(GeminiGateway):
        def reset(self) -> None:
            reset_called["count"] += 1
            super().reset()

    gw = _TrackedGateway(
        keys=["k-initial"],
        client_factory=lambda _k: FakeGeminiClient(default_text="ok", default_pcm=b"\x00\x00" * 480),
        ledger=ledger,
        keys_provider=lambda: live_server.get_gemini_api_keys(load_env=False),
    )
    gw.generate_text(models=["m1"], system_prompt="s", user_prompt="u")

    mgr = LiveSessionManager(cache_root=tmp_path / "cache", gateway=gw)
    app = live_server.create_live_app(manager=mgr, gateway=gw, output_dir=tmp_path / "out")

    with TestClient(app) as client:
        health = client.get("/api/health").json()
        assert "usage_ledger" in health
        assert health["usage_ledger"]["totals"]["ok"] == 1
        assert health["usage_ledger"]["by_kind"]["text"]["ok"] == 1

        resp = client.post(
            "/api/system/keys",
            json={"values": {"GEMINI_API_KEY": "AIzaSyNewTestKey11111"}},
        )
        assert resp.status_code == 200
        assert reset_called["count"] == 1
        assert gw.key_count() == 1
