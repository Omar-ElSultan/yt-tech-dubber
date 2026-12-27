"""Deterministic tests for the opt-in paid-tier Gemini Batch API runner."""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.providers.gemini_batch import BatchJobError, GeminiBatchRunner, is_batch_api_enabled
from src.providers.gemini_gateway import GeminiGateway, UsageLedger
from tests.fakes import FakeGeminiClient, make_audio_response, make_text_response


class _FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def _make_runner(tmp_path: Path, client: FakeGeminiClient) -> tuple[GeminiBatchRunner, UsageLedger, _FakeClock]:
    clock = _FakeClock()
    ledger = UsageLedger(tmp_path / "usage_ledger.json")
    gateway = GeminiGateway(
        ["AIzaFakeKey1234567890"],
        client_factory=lambda _k: client,
        ledger=ledger,
        clock=clock,
        sleep=clock.sleep,
    )
    runner = GeminiBatchRunner(
        gateway,
        poll_interval_s=0.5,
        max_wait_s=10.0,
        clock=clock,
        sleep=clock.sleep,
    )
    return runner, ledger, clock


def test_is_batch_api_enabled_reads_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_USE_BATCH_API", raising=False)
    assert is_batch_api_enabled() is False
    monkeypatch.setenv("GEMINI_USE_BATCH_API", "true")
    assert is_batch_api_enabled() is True
    monkeypatch.setenv("GEMINI_USE_BATCH_API", "0")
    assert is_batch_api_enabled() is False


def test_text_batch_polls_and_records_ledger(tmp_path: Path) -> None:
    client = FakeGeminiClient()
    client.configure_batch(
        states=["JOB_STATE_PENDING", "JOB_STATE_RUNNING", "JOB_STATE_SUCCEEDED"],
        inlined_responses=[
            SimpleNamespace(response=make_text_response("أهلا بيك"), error=None),
            SimpleNamespace(response=None, error="safety block"),
        ],
    )
    runner, ledger, _clock = _make_runner(tmp_path, client)

    results = runner.generate_text_batch(
        model="gemini-3.5-flash-lite",
        system_prompt="Translate to Egyptian Arabic.",
        user_prompts=["Hello there", "Blocked prompt"],
    )

    assert len(results) == 2
    assert results[0].ok and results[0].value == "أهلا بيك"
    assert not results[1].ok and "safety block" in (results[1].error or "")
    assert ledger.snapshot()["totals"]["attempts"] == 1
    assert ledger.snapshot()["totals"]["ok"] == 1


def test_speech_batch_handles_partial_success(tmp_path: Path) -> None:
    client = FakeGeminiClient()
    pcm = b"\x01\x00\x02\x00" * 50
    client.configure_batch(
        states=["JOB_STATE_PARTIALLY_SUCCEEDED"],
        inlined_responses=[
            SimpleNamespace(response=make_audio_response(pcm), error=None),
            SimpleNamespace(response=make_audio_response(b""), error=None),
        ],
    )
    runner, _ledger, _clock = _make_runner(tmp_path, client)

    results = runner.generate_speech_batch(
        model="gemini-2.5-flash-preview-tts",
        contents_list=["مقطع أول", "مقطع ثاني"],
        voice="Charon",
    )

    assert results[0].ok and results[0].value == pcm
    assert not results[1].ok and "Empty" in (results[1].error or "")


def test_batch_failure_raises_batch_job_error(tmp_path: Path) -> None:
    client = FakeGeminiClient()
    client.configure_batch(states=["JOB_STATE_FAILED"], error="internal failure")
    runner, _ledger, _clock = _make_runner(tmp_path, client)

    with pytest.raises(BatchJobError) as exc_info:
        runner.generate_text_batch(
            model="gemini-3.5-flash-lite",
            system_prompt="sys",
            user_prompts=["hi"],
        )
    assert exc_info.value.state == "JOB_STATE_FAILED"
    assert "internal failure" in str(exc_info.value)


def test_batch_cancel_invokes_remote_cancel(tmp_path: Path) -> None:
    client = FakeGeminiClient()
    client.configure_batch(states=["JOB_STATE_PENDING", "JOB_STATE_RUNNING"])
    runner, _ledger, _clock = _make_runner(tmp_path, client)
    cancel = threading.Event()
    cancel.set()

    with pytest.raises(InterruptedError):
        runner.generate_text_batch(
            model="gemini-3.5-flash-lite",
            system_prompt="sys",
            user_prompts=["hi"],
            cancel_event=cancel,
        )
    assert client.cancelled_batches == ["batches/fake-1"]
