"""Tests for Task 4: Export QuotaPreflight, POST /api/jobs/preflight, and non-blocking start_job warning."""

from __future__ import annotations

import hashlib
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from live_server import create_live_app
from src.providers.gemini_gateway import ErrorKind, GeminiGateway, RetryPolicy, UsageLedger, key_fingerprint
from src.pipeline.jobs import DownloadJobManager, QuotaPreflight, get_tts_daily_limit
from src.providers.llm_router import LLMProvider, LLMRouter
from src.domain.models import (
    ArabicStyle,
    DownloadMergeRequest,
    ExportKind,
    JobStage,
    OutputFormat,
)
from src.pipeline.realtime import LiveSessionManager, WINDOW_PROFILES
from src.pipeline.segment_store import SegmentStore
from src.media.transcript import TranscriptExtractionError, group_cues_into_segments
from src.providers.tts import DEFAULT_GEMINI_TTS_MODEL, GEMINI_TTS_FALLBACK_MODELS, format_speech_rate
from tests.fakes import FakeGeminiClient


def _make_multi_segment_cues(num_segments: int = 4) -> list[Any]:
    """Create timestamped cues that deterministically group into `num_segments` export segments."""
    cues: list[Any] = []
    # Export profile uses min_window_sec=95, max_window_sec=125 -> 110s per cue yields 1 segment each.
    for i in range(num_segments):
        cues.append(
            SimpleNamespace(
                text=f"Segment {i} discusses distributed systems, caching, and API design cleanly.",
                start=float(i * 110),
                duration=105.0,
            )
        )
    return cues


class _MultiSegmentTranscriptApi:
    def __init__(self, num_segments: int = 4) -> None:
        self._num_segments = num_segments
        self.fetch_calls = 0

    def __call__(self) -> "_MultiSegmentTranscriptApi":
        return self

    def fetch(self, video_id: str, languages: list[str] | None = None) -> list[Any]:
        self.fetch_calls += 1
        return _make_multi_segment_cues(self._num_segments)


class _NoCaptionsTranscriptApi:
    def fetch(self, video_id: str, languages: list[str] | None = None) -> list[Any]:
        raise RuntimeError("No captions available")


class _CountingLLM(LLMProvider):
    name = "gemini"
    model = "gemini-test"

    def __init__(self) -> None:
        self.calls = 0

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.calls += 1
        return "شرح تقني سريع بالعربي."


def _export_cache_dir(
    cache_root: Path,
    video_id: str,
    *,
    style: ArabicStyle = ArabicStyle.EGYPTIAN,
    voice: str = "Charon",
    rate: str = "+5%",
) -> Path:
    fp = hashlib.sha1(
        f"{video_id}|export|{style.value}|{voice}|{format_speech_rate(rate)}".encode("utf-8")
    ).hexdigest()[:12]
    return cache_root / f"{video_id}_{fp}"


def _build_env(
    tmp_path: Path,
    *,
    num_segments: int = 4,
    keys: list[str] | None = None,
    ledger: UsageLedger | None = None,
    transcript_api: Any = None,
) -> tuple[DownloadJobManager, LiveSessionManager, GeminiGateway, _CountingLLM, FakeGeminiClient]:
    out_dir = tmp_path / "outputs"
    cache_root = out_dir / "_live_cache"
    fake_client = FakeGeminiClient(default_pcm=b"\x01\x00" * 12000, default_text="نص عربي")
    active_ledger = ledger if ledger is not None else UsageLedger(persist=False)
    gw = GeminiGateway(
        keys=keys if keys is not None else ["key-alpha-123"],
        client_factory=lambda _k: fake_client,
        policy=RetryPolicy(base_delay_s=0.0),
        ledger=active_ledger,
    )
    llm = _CountingLLM()
    api_cls = transcript_api if transcript_api is not None else _MultiSegmentTranscriptApi(num_segments)
    sess_mgr = LiveSessionManager(
        router_factory=lambda: LLMRouter({"gemini": llm}),
        transcript_api_cls=api_cls,
        http_get_json=lambda _u, _t: {"title": "Preflight Video"},
        gateway=gw,
        cache_root=cache_root,
        auto_fit_duration=False,
    )
    job_mgr = DownloadJobManager(
        session_manager=sess_mgr,
        title_fn=lambda _vid: "Preflight Video",
    )
    return job_mgr, sess_mgr, gw, llm, fake_client


def test_preflight_fresh_video_counts_segments_without_calling_ai(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_TTS_DAILY_LIMIT", "10")
    job_mgr, _sess, _gw, llm, fake_client = _build_env(tmp_path, num_segments=4)

    req = DownloadMergeRequest(
        url="https://youtu.be/dQw4w9WgXcQ",
        export_kind=ExportKind.VIDEO_DUBBED,
        output_format=OutputFormat.MP4,
        voice="Charon",
        output_dir=tmp_path / "outputs",
    )
    pf = job_mgr.preflight(req)

    assert isinstance(pf, QuotaPreflight)
    assert pf.segments_total == 4
    assert pf.segments_cached == 0
    assert pf.tts_requests_needed == 4
    # 1 key * 2 TTS models * 10 daily limit = 20
    assert pf.tts_capacity_remaining == 10 * len(GEMINI_TTS_FALLBACK_MODELS)
    assert pf.sufficient is True
    assert "كافية" in pf.message_ar
    # Preflight must never burn LLM or TTS calls
    assert llm.calls == 0
    assert len(fake_client.calls) == 0


def test_preflight_cached_segments_reduce_needed_requests_and_skip_corrupt_or_inflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_TTS_DAILY_LIMIT", "1")
    job_mgr, sess_mgr, _gw, _llm, _client = _build_env(tmp_path, num_segments=4)
    video_id = "dQw4w9WgXcQ"

    # Build exact export segments and populate cache for segments 0 and 1
    from src.domain.models import TranscriptCue

    raw_cues = [
        TranscriptCue(text=c.text, start=c.start, duration=c.duration)
        for c in _make_multi_segment_cues(4)
    ]
    cfg = WINDOW_PROFILES["export"]
    segments = group_cues_into_segments(
        raw_cues,
        min_window_sec=float(cfg["min_window_sec"]),
        max_window_sec=float(cfg["max_window_sec"]),
        max_chars=int(cfg["max_chars"]),
    )
    assert len(segments) == 4

    cache_dir = _export_cache_dir(sess_mgr._cache_root, video_id)
    store = SegmentStore(cache_dir)
    for idx in (0, 1):
        store.save(
            segments[idx],
            arabic_text=f"ترجمة المقطع {idx}",
            pcm=b"\x02\x00" * 4800,
            sample_rate=24000,
            provider="gemini",
            tts_model=DEFAULT_GEMINI_TTS_MODEL,
            voice="Charon",
        )
    # Segment 2: simulate an in-flight WAV write (no .json commit marker yet)
    inflight_wav = store.audio_path(2)
    inflight_wav.write_bytes(b"RIFF-in-flight-partial")

    req = DownloadMergeRequest(
        url=f"https://youtu.be/{video_id}",
        export_kind=ExportKind.AUDIO_DUBBED,
        output_format=OutputFormat.MP3,
        voice="Charon",
        output_dir=tmp_path / "outputs",
    )
    pf = job_mgr.preflight(req)

    assert pf.segments_total == 4
    assert pf.segments_cached == 2
    assert pf.tts_requests_needed == 2
    # 1 key * 2 models * limit=1 => capacity=2 => sufficient!
    assert pf.tts_capacity_remaining == 2
    assert pf.sufficient is True
    assert "محفوظ مسبقاً" in pf.message_ar
    # Preflight must NOT have deleted the in-flight WAV file for segment 2
    assert inflight_wav.exists()

    # Now cache the remaining segments 2 and 3 and drop daily limit to 0 -> still sufficient!
    monkeypatch.setenv("GEMINI_TTS_DAILY_LIMIT", "0")
    for idx in (2, 3):
        store.save(
            segments[idx],
            arabic_text=f"ترجمة المقطع {idx}",
            pcm=b"\x02\x00" * 4800,
            sample_rate=24000,
            provider="gemini",
            tts_model=DEFAULT_GEMINI_TTS_MODEL,
            voice="Charon",
        )
    pf_all_cached = job_mgr.preflight(req)
    assert pf_all_cached.segments_total == 4
    assert pf_all_cached.segments_cached == 4
    assert pf_all_cached.tts_requests_needed == 0
    assert pf_all_cached.tts_capacity_remaining == 0
    assert pf_all_cached.sufficient is True
    assert "محفوظة مسبقاً" in pf_all_cached.message_ar


def test_preflight_insufficient_capacity_from_env_and_usage_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_TTS_DAILY_LIMIT", "2")
    ledger = UsageLedger(persist=False)
    key = "key-alpha-123"
    fp = key_fingerprint(key)
    # Consume 2 requests on primary model and hit daily quota on secondary model -> 0 remaining
    ledger.record(
        key_fp=fp,
        model=GEMINI_TTS_FALLBACK_MODELS[0],
        kind="tts",
        ok=True,
        latency_ms=100,
        error_kind=None,
    )
    ledger.record(
        key_fp=fp,
        model=GEMINI_TTS_FALLBACK_MODELS[1],
        kind="tts",
        ok=False,
        latency_ms=100,
        error_kind=ErrorKind.DAILY_QUOTA,
    )
    # Remaining: primary has (2 - 1) = 1, secondary hit daily quota = 0 -> total 1
    job_mgr, _sess, _gw, _llm, _client = _build_env(
        tmp_path, num_segments=4, keys=[key], ledger=ledger
    )

    req = DownloadMergeRequest(
        url="https://youtu.be/dQw4w9WgXcQ",
        export_kind=ExportKind.VIDEO_DUBBED,
        output_format=OutputFormat.MP4,
        output_dir=tmp_path / "outputs",
    )
    pf = job_mgr.preflight(req)

    assert pf.segments_total == 4
    assert pf.segments_cached == 0
    assert pf.tts_requests_needed == 4
    assert pf.tts_capacity_remaining == 1
    assert pf.sufficient is False
    assert "تحذير الحصة" in pf.message_ar
    assert "4" in pf.message_ar
    assert "1" in pf.message_ar
    assert "احتياطي" in pf.message_ar


def test_preflight_video_only_does_not_fetch_transcript_and_is_always_sufficient(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_TTS_DAILY_LIMIT", "0")
    api = _MultiSegmentTranscriptApi(num_segments=5)
    job_mgr, _sess, _gw, _llm, _client = _build_env(
        tmp_path, keys=[], transcript_api=api
    )

    req = DownloadMergeRequest(
        url="https://youtu.be/dQw4w9WgXcQ",
        export_kind=ExportKind.VIDEO_ONLY,
        output_format=OutputFormat.MP4,
        output_dir=tmp_path / "outputs",
    )
    pf = job_mgr.preflight(req)

    assert pf.segments_total == 0
    assert pf.segments_cached == 0
    assert pf.tts_requests_needed == 0
    assert pf.sufficient is True
    assert api.fetch_calls == 0


def test_start_job_does_not_block_when_insufficient_and_surfaces_warning_in_first_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_TTS_DAILY_LIMIT", "1")
    job_mgr, sess_mgr, _gw, _llm, _client = _build_env(tmp_path, num_segments=4)
    # Replace export_audio_fn and build_track_fn so job finishes deterministically without ffmpeg
    job_mgr._build_track_fn = lambda segs, dur, out, cancel_event=None: (
        out.write_bytes(b"WAV"),
        out,
    )[1]
    job_mgr._export_audio_fn = lambda wav, out, output_format, cancel_event=None: (
        out.write_bytes(b"MP3"),
        out,
    )[1]
    job_mgr._probe_media_fn = lambda _p: {"duration": 10.0}

    req = DownloadMergeRequest(
        url="https://youtu.be/dQw4w9WgXcQ",
        export_kind=ExportKind.AUDIO_DUBBED,
        output_format=OutputFormat.MP3,
        voice="Charon",
        output_dir=tmp_path / "outputs",
    )

    # Needs 4 requests, capacity is 2 -> insufficient, yet start_job MUST NOT block
    started = job_mgr.start_job(req)
    assert started["job_id"]
    assert "تحذير الحصة" in started["message"]

    deadline = time.time() + 10.0
    final: dict[str, Any] = started
    while time.time() < deadline:
        current = job_mgr.get_job(started["job_id"])
        assert current is not None
        final = current
        if current["stage"] in (JobStage.DONE.value, JobStage.ERROR.value, JobStage.CANCELLED.value):
            break
        time.sleep(0.05)

    assert final["stage"] == JobStage.DONE.value, final
    job_mgr.close_all()
    sess_mgr.close_all()


def test_preflight_api_endpoint_contract_validation_and_local_origin_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_TTS_DAILY_LIMIT", "1")
    job_mgr, sess_mgr, gw, _llm, _client = _build_env(tmp_path, num_segments=4)
    out_dir = tmp_path / "outputs"
    app = create_live_app(
        sess_mgr,
        job_manager=job_mgr,
        gateway=gw,
        output_dir=out_dir,
    )

    payload = {
        "url": "https://youtu.be/dQw4w9WgXcQ",
        "export_kind": "video_dubbed",
        "quality_height": 1080,
        "output_format": "mp4",
        "voice": "Charon",
    }

    with TestClient(app) as client:
        # Local request succeeds and returns exact QuotaPreflight schema
        resp = client.post(
            "/api/jobs/preflight",
            json=payload,
            headers={"Origin": "http://127.0.0.1:8765"},
        )
        assert resp.status_code == 200
        body = resp.json()
        expected_keys = set(asdict(QuotaPreflight(0, 0, 0, 0, True, "")).keys())
        assert set(body.keys()) == expected_keys
        assert body["segments_total"] == 4
        assert body["segments_cached"] == 0
        assert body["tts_requests_needed"] == 4
        assert body["tts_capacity_remaining"] == 2
        assert body["sufficient"] is False
        assert "تحذير الحصة" in body["message_ar"]

        # Cross-origin requests from YouTube or Chrome extension are blocked (403)
        for blocked_origin in ("https://www.youtube.com", "chrome-extension://abcdefghijklmnop"):
            blocked = client.post(
                "/api/jobs/preflight",
                json=payload,
                headers={"Origin": blocked_origin},
            )
            assert blocked.status_code == 403

        # Invalid export request (video_dubbed + mp3) returns 400
        bad = client.post(
            "/api/jobs/preflight",
            json={
                "url": "https://youtu.be/dQw4w9WgXcQ",
                "export_kind": "video_dubbed",
                "output_format": "mp3",
            },
        )
        assert bad.status_code == 400


def test_preflight_api_returns_422_on_transcript_extraction_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _boom_fetch(video_id: str, api_cls: Any = None) -> list[Any]:
        raise TranscriptExtractionError("No English captions available.")

    monkeypatch.setattr("src.pipeline.jobs.fetch_transcript_cues", _boom_fetch)
    job_mgr, sess_mgr, gw, _llm, _client = _build_env(
        tmp_path, transcript_api=_NoCaptionsTranscriptApi
    )
    app = create_live_app(
        sess_mgr,
        job_manager=job_mgr,
        gateway=gw,
        output_dir=tmp_path / "outputs",
    )

    with TestClient(app) as client:
        resp = client.post(
            "/api/jobs/preflight",
            json={
                "url": "https://youtu.be/dQw4w9WgXcQ",
                "export_kind": "audio_dubbed",
                "output_format": "mp3",
            },
        )
        assert resp.status_code == 422


def test_get_tts_daily_limit_env_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_TTS_DAILY_LIMIT", raising=False)
    assert get_tts_daily_limit() == 10

    monkeypatch.setenv("GEMINI_TTS_DAILY_LIMIT", "25")
    assert get_tts_daily_limit() == 25

    monkeypatch.setenv("GEMINI_TTS_DAILY_LIMIT", "-5")
    assert get_tts_daily_limit() == 0

    monkeypatch.setenv("GEMINI_TTS_DAILY_LIMIT", "not-a-number")
    assert get_tts_daily_limit() == 10


def test_preflight_ignores_corrupt_cached_segment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_TTS_DAILY_LIMIT", "10")
    job_mgr, sess_mgr, _gw, _llm, _client = _build_env(tmp_path, num_segments=2)
    video_id = "dQw4w9WgXcQ"

    from src.domain.models import TranscriptCue

    raw_cues = [
        TranscriptCue(text=c.text, start=c.start, duration=c.duration)
        for c in _make_multi_segment_cues(2)
    ]
    cfg = WINDOW_PROFILES["export"]
    segments = group_cues_into_segments(
        raw_cues,
        min_window_sec=float(cfg["min_window_sec"]),
        max_window_sec=float(cfg["max_window_sec"]),
        max_chars=int(cfg["max_chars"]),
    )

    cache_dir = _export_cache_dir(sess_mgr._cache_root, video_id)
    store = SegmentStore(cache_dir)
    # Segment 0: valid v2 cache entry
    store.save(
        segments[0],
        arabic_text="مقطع سليم",
        pcm=b"\x02\x00" * 4800,
        sample_rate=24000,
        provider="gemini",
        tts_model=DEFAULT_GEMINI_TTS_MODEL,
        voice="Charon",
    )
    # Segment 1: saved then tampered WAV payload
    store.save(
        segments[1],
        arabic_text="مقطع تالف",
        pcm=b"\x02\x00" * 4800,
        sample_rate=24000,
        provider="gemini",
        tts_model=DEFAULT_GEMINI_TTS_MODEL,
        voice="Charon",
    )
    store.audio_path(1).write_bytes(b"CORRUPT_WAV_BYTES")

    req = DownloadMergeRequest(
        url=f"https://youtu.be/{video_id}",
        export_kind=ExportKind.VIDEO_DUBBED,
        output_format=OutputFormat.MP4,
        voice="Charon",
        output_dir=tmp_path / "outputs",
    )
    pf = job_mgr.preflight(req)
    assert pf.segments_total == 2
    assert pf.segments_cached == 1
    assert pf.tts_requests_needed == 1


def test_web_app_js_calls_preflight_endpoint() -> None:
    app_js = (Path(__file__).resolve().parent.parent / "web" / "app.js").read_text(
        encoding="utf-8"
    )
    assert "/api/jobs/preflight" in app_js
    assert "preflight.message_ar" in app_js

