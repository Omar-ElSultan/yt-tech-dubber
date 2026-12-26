"""Unit & integration tests for real-time synced YouTube dubbing, Live Server, and Chrome Extension."""

from __future__ import annotations

import json
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from live_server import create_live_app
from src.llm_router import LLMProvider, LLMRouter, ProviderRateLimitError
from src.models import ArabicStyle, ProviderName, SegmentStatus, TTSEngine, TranscriptCue
from src.prompts import build_live_segment_prompts
from src.realtime import LiveSessionManager
from src.transcript import fetch_transcript_cues, group_cues_into_segments
from src.tts import fit_audio_to_window, probe_audio_duration


class _FakeV1TimedApi:
    def fetch(self, video_id: str, languages: list[str] | None = None) -> list[Any]:
        return [
            SimpleNamespace(text="Welcome back to AI Agents.", start=0.0, duration=4.5),
            SimpleNamespace(text="[Music]", start=4.5, duration=1.0),
            SimpleNamespace(text="Today we wire MCP into our CLI workflow.", start=5.5, duration=5.5),
            SimpleNamespace(text="First we inspect the Prompt and Tokens.", start=11.0, duration=5.0),
            SimpleNamespace(text="Then we deploy with Docker on GitHub.", start=16.5, duration=6.0),
            SimpleNamespace(text="Finally we benchmark RAG latency.", start=22.5, duration=5.5),
        ]


class _FakeStubAdapter(LLMProvider):
    def __init__(self, name: str, *, fail_once_rate_limit: bool = False) -> None:
        self.name = name
        self.model = f"{name}-model"
        self.calls = 0
        self._fail_once = fail_once_rate_limit

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.calls += 1
        if self._fail_once and self.calls == 1:
            raise ProviderRateLimitError("HTTP 429 rate limited")
        return f"**أهلاً** بيك في شرح AI Agents و MCP و Docker (call {self.calls})."


class _FakeWavCommunicator:
    """Writes a tiny valid 0.5s WAV file (saved to the requested path) with zero network."""

    def __init__(self, text: str, voice: str, *, rate: str, counter: list[int]) -> None:
        self.text = text
        self.voice = voice
        self.rate = rate
        self._counter = counter

    def save_sync(self, out_path: str) -> None:
        self._counter.append(1)
        Path(out_path).write_bytes(b"ID3" + b"\x00" * 12000)


# ---------------------------------------------------------------------------
# 1. Timestamped transcript extraction & window grouping
# ---------------------------------------------------------------------------


def test_fetch_transcript_cues_strips_noise_and_preserves_timestamps() -> None:
    cues = fetch_transcript_cues("dQw4w9WgXcQ", api_cls=_FakeV1TimedApi)
    assert len(cues) == 5
    assert cues[0].start == 0.0
    assert cues[0].duration == 4.5
    assert all("[Music]" not in c.text for c in cues)


def test_group_cues_into_segments_breaks_cleanly_at_sentence_boundaries() -> None:
    cues = fetch_transcript_cues("dQw4w9WgXcQ", api_cls=_FakeV1TimedApi)
    segments = group_cues_into_segments(cues, min_window_sec=12.0, max_window_sec=22.0)

    assert len(segments) >= 2
    assert segments[0].index == 0
    assert segments[0].start == 0.0
    assert "AI Agents" in segments[0].text
    for prev, nxt in zip(segments, segments[1:]):
        assert prev.end <= nxt.start + 1e-6
        assert nxt.end > nxt.start


def test_group_cues_splits_on_long_silence_gap() -> None:
    cues = [
        TranscriptCue(text="Part one explains Prompt design.", start=0.0, duration=5.0),
        TranscriptCue(text="Part two starts after a pause.", start=12.0, duration=5.0),
    ]
    segments = group_cues_into_segments(cues, min_window_sec=14.0, max_window_sec=24.0, silence_gap_sec=3.0)
    assert len(segments) == 2
    assert segments[0].end <= segments[1].start


def test_build_live_segment_prompts_includes_pacing_context_and_english_rule() -> None:
    sys_p, usr_p = build_live_segment_prompts(
        "We route Prompts via MCP.",
        ArabicStyle.EGYPTIAN,
        duration_sec=16.0,
        previous_context="Earlier we configured Docker.",
    )
    assert "16.0 seconds" in sys_p
    assert "NEVER translate OR transliterate" in sys_p
    assert "Earlier we configured Docker." in usr_p
    assert "We route Prompts via MCP." in usr_p


# ---------------------------------------------------------------------------
# 2. Audio probing & duration fitting
# ---------------------------------------------------------------------------


def test_probe_audio_duration_reads_wav_header(tmp_path: Path) -> None:
    wav_file = tmp_path / "sample.wav"
    with wave.open(str(wav_file), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(b"\x00\x00" * 24000)  # exactly 1.0s

    assert probe_audio_duration(wav_file) == pytest.approx(1.0, abs=0.02)


def test_fit_audio_to_window_skips_when_within_tolerance(tmp_path: Path) -> None:
    wav_file = tmp_path / "short.wav"
    with wave.open(str(wav_file), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(b"\x00\x00" * 24000)  # 1.0s

    dur = fit_audio_to_window(wav_file, target_duration=2.0)
    assert dur == pytest.approx(1.0, abs=0.02)


# ---------------------------------------------------------------------------
# 3. LiveSessionManager rolling buffer, caching, and FastAPI server routes
# ---------------------------------------------------------------------------


def test_live_session_dubs_caches_and_reuses_disk_cache(tmp_path: Path) -> None:
    tts_calls: list[int] = []
    adapter_a = _FakeStubAdapter("gemini", fail_once_rate_limit=True)
    adapter_b = _FakeStubAdapter("groq")

    manager = LiveSessionManager(
        router_factory=lambda: LLMRouter({"gemini": adapter_a, "groq": adapter_b}),
        transcript_api_cls=_FakeV1TimedApi,
        http_get_json=lambda _u, _t: {"title": "Live Agents Demo"},
        communicator_factory=lambda text, voice, rate: _FakeWavCommunicator(
            text, voice, rate=rate, counter=tts_calls
        ),
        cache_root=tmp_path / "cache",
        auto_fit_duration=False,
    )
    try:
        session = manager.create_or_get_session(
            url="https://youtu.be/dQw4w9WgXcQ",
            provider=ProviderName.AUTO,
            style=ArabicStyle.EGYPTIAN,
            tts_engine=TTSEngine.EDGE,
            voice="ar-EG-ShakirNeural",
            rate="+5%",
        )
        seg0 = session.get_segment(0, timeout=15.0)
        assert seg0.index == 0
        assert "**" not in seg0.arabic_text  # sanitized plain text
        assert "AI Agents" in seg0.arabic_text
        assert seg0.provider == "groq"  # recovered from gemini 429
        assert seg0.audio_path.exists()

        # Deduplication: requesting same video/settings returns the same live session
        same_session = manager.create_or_get_session(
            url="https://youtu.be/dQw4w9WgXcQ",
            provider=ProviderName.AUTO,
            style=ArabicStyle.EGYPTIAN,
            tts_engine=TTSEngine.EDGE,
            voice="ar-EG-ShakirNeural",
            rate="+5%",
        )
        assert same_session.session_id == session.session_id

        # Ensure all segments in this small fixture are dubbed & flushed to disk before closing
        for idx in range(len(session.segments)):
            session.get_segment(idx, timeout=15.0)

        manager.close_all()
        calls_before_reload = adapter_b.calls
        tts_before_reload = len(tts_calls)

        manager2 = LiveSessionManager(
            router_factory=lambda: LLMRouter({"groq": adapter_b}),
            transcript_api_cls=_FakeV1TimedApi,
            http_get_json=lambda _u, _t: {"title": "Live Agents Demo"},
            communicator_factory=lambda text, voice, rate: _FakeWavCommunicator(
                text, voice, rate=rate, counter=tts_calls
            ),
            cache_root=tmp_path / "cache",
            auto_fit_duration=False,
        )
        try:
            session2 = manager2.create_or_get_session(
                url="https://youtu.be/dQw4w9WgXcQ",
                provider=ProviderName.AUTO,
                style=ArabicStyle.EGYPTIAN,
                tts_engine=TTSEngine.EDGE,
                voice="ar-EG-ShakirNeural",
                rate="+5%",
            )
            for idx in range(len(session2.segments)):
                cached_seg = session2.get_segment(idx, timeout=5.0)
                assert cached_seg.audio_path.exists()
            assert session2.get_segment(0, timeout=5.0).arabic_text == seg0.arabic_text
            assert session2.status_snapshot()["segments"][0]["status"] == SegmentStatus.READY.value
            assert adapter_b.calls == calls_before_reload
            assert len(tts_calls) == tts_before_reload
        finally:
            manager2.close_all()
    finally:
        manager.close_all()


def test_fastapi_live_server_endpoints_end_to_end(tmp_path: Path) -> None:
    tts_calls: list[int] = []
    adapter = _FakeStubAdapter("gemini")
    manager = LiveSessionManager(
        router_factory=lambda: LLMRouter({"gemini": adapter}),
        transcript_api_cls=_FakeV1TimedApi,
        http_get_json=lambda _u, _t: {"title": "MCP Deep Dive"},
        communicator_factory=lambda text, voice, rate: _FakeWavCommunicator(
            text, voice, rate=rate, counter=tts_calls
        ),
        cache_root=tmp_path / "api_cache",
        auto_fit_duration=False,
    )
    app = create_live_app(manager=manager)

    with TestClient(app) as client:
        # 1. Local Live Synced Player HTML + JS module
        home = client.get("/")
        assert home.status_code == 200
        assert "Live Synced Player" in home.text
        assert "/static/app.js" in home.text
        assert home.headers.get("Access-Control-Allow-Private-Network") == "true"

        app_js = client.get("/static/app.js")
        assert app_js.status_code == 200
        assert "cueVideoById" in app_js.text
        assert "${seg.text}" not in app_js.text  # ensure no raw caption HTML interpolation

        # 2. Health endpoint
        health = client.get("/api/health")
        assert health.status_code == 200
        hdata = health.json()
        assert hdata["status"] == "ok"
        assert len(hdata["voices"]) >= 5

        # 3. Invalid URL -> 400
        bad = client.post("/api/sessions", json={"url": "https://example.com/not-youtube"})
        assert bad.status_code == 400

        # 4. Create live session
        created = client.post(
            "/api/sessions",
            json={
                "url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                "style": "egyptian",
                "tts_engine": "edge",
                "voice": "ar-EG-ShakirNeural",
                "rate": "+5%",
            },
        )
        assert created.status_code == 200
        sdata = created.json()
        sid = sdata["session_id"]
        assert sdata["video_id"] == "dQw4w9WgXcQ"
        assert sdata["title"] == "MCP Deep Dive"
        assert sdata["total_segments"] >= 2

        # 5. Fetch dubbed segment metadata + MP3 audio bytes
        seg_meta = client.get(f"/api/sessions/{sid}/segments/0")
        assert seg_meta.status_code == 200
        mdata = seg_meta.json()
        assert "AI Agents" in mdata["arabic_text"]
        assert mdata["audio_url"] == f"/api/sessions/{sid}/segments/0/audio"

        audio_resp = client.get(mdata["audio_url"])
        assert audio_resp.status_code == 200
        assert audio_resp.headers["content-type"].startswith("audio/")
        assert len(audio_resp.content) > 100

        # 6. Prefetch & status endpoints
        pf = client.post(f"/api/sessions/{sid}/prefetch?start_index=1&count=2")
        assert pf.status_code == 200
        assert 1 in pf.json()["queued"]

        status = client.get(f"/api/sessions/{sid}/status")
        assert status.status_code == 200
        assert status.json()["ready_segments"] >= 1

        # 7. Client-supplied browser cues bypass youtube-transcript-api (Chrome Extension anti-IP-block path)
        browser_sess = client.post(
            "/api/sessions",
            json={
                "url": "https://youtu.be/kS_BTQhGmbM",
                "title": "Browser Extracted Video",
                "style": "egyptian",
                "tts_engine": "edge",
                "voice": "ar-EG-ShakirNeural",
                "cues": [
                    {"text": "Hello from browser extracted AI Agent captions.", "start": 0.0, "duration": 6.0},
                    {"text": "This works even when Python IP is rate limited.", "start": 6.0, "duration": 6.0},
                ],
            },
        )
        assert browser_sess.status_code == 200
        bdata = browser_sess.json()
        assert bdata["title"] == "Browser Extracted Video"
        assert bdata["total_segments"] == 1
        assert "AI Agent" in bdata["segments"][0]["text"]


# ---------------------------------------------------------------------------
# 4. Chrome Extension Manifest V3 asset integrity check
# ---------------------------------------------------------------------------


def test_chrome_extension_manifest_and_assets_are_valid() -> None:
    ext_dir = Path(__file__).resolve().parent.parent / "chrome_extension"
    manifest_path = ext_dir / "manifest.json"
    assert manifest_path.exists()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["manifest_version"] == 3
    assert (ext_dir / manifest["background"]["service_worker"]).exists()
    assert (ext_dir / manifest["action"]["default_popup"]).exists()

    for cs in manifest["content_scripts"]:
        for js_file in cs.get("js", []):
            assert (ext_dir / js_file).exists()
        for css_file in cs.get("css", []):
            assert (ext_dir / css_file).exists()

    for icon_rel in manifest["icons"].values():
        icon_file = ext_dir / icon_rel
        assert icon_file.exists()
        assert icon_file.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_live_session_locks_edge_voice_after_failover_and_never_flips_back(tmp_path: Path) -> None:
    calls: list[tuple[int, str]] = []
    call_counter = {"n": 0}

    class _ThreeSegApi:
        def fetch(self, video_id: str, languages: list[str] | None = None) -> list[Any]:
            return [
                TranscriptCue(text="Segment one explains AI Agents clearly.", start=0.0, duration=15.0),
                TranscriptCue(text="Segment two covers MCP workflows.", start=15.0, duration=15.0),
                TranscriptCue(text="Segment three deploys with Docker.", start=30.0, duration=15.0),
            ]

    def _recording_comm(text: str, voice: str, *, rate: str = "+0%"):
        call_counter["n"] += 1
        idx = call_counter["n"]
        calls.append((idx, voice))

        class _Comm:
            async def stream(self):
                # Only Shakir fails; Hamdan succeeds immediately on segment 0
                if voice == "ar-EG-ShakirNeural":
                    raise RuntimeError("close code 1006")
                yield {"type": "audio", "data": b"ID3" + b"\x00" * 512}

        return _Comm()

    manager = LiveSessionManager(
        router_factory=lambda: LLMRouter({"gemini": _FakeStubAdapter("gemini")}),
        transcript_api_cls=_ThreeSegApi,
        http_get_json=lambda _u, _t: {"title": "Voice Lock Demo"},
        communicator_factory=_recording_comm,
        cache_root=tmp_path / "voice_lock_cache",
        auto_fit_duration=False,
    )
    try:
        session = manager.create_or_get_session(
            url="https://youtu.be/dQw4w9WgXcQ",
            tts_engine=TTSEngine.EDGE,
            voice="ar-EG-ShakirNeural",
        )
        assert len(session.segments) == 3
        session.get_segment(0, timeout=15.0, lookahead=0)
        hamdan_calls_seg0 = len([v for _, v in calls if v == "ar-AE-HamdanNeural"])
        assert hamdan_calls_seg0 >= 1

        calls.clear()
        session.get_segment(1, timeout=15.0, lookahead=0)
        session.get_segment(2, timeout=15.0, lookahead=0)
        # Segments 1 & 2 MUST stay locked on Hamdan and NEVER retry Shakir
        voices_after = [v for _, v in calls]
        assert voices_after
        assert all(v == "ar-AE-HamdanNeural" for v in voices_after), voices_after

        # Verify voice lock persisted to disk across reload
        lock_file = session.cache_dir / "voice_lock.json"
        assert lock_file.exists()
        lock_data = json.loads(lock_file.read_text(encoding="utf-8"))
        assert lock_data["engine"] == "edge"
        assert lock_data["voice"] == "ar-AE-HamdanNeural"
    finally:
        manager.close_all()


def test_live_session_locks_onto_edge_after_gemini_fails_in_auto_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gemini_attempts: list[int] = []
    edge_attempts: list[str] = []

    class _TwoSegApi:
        def fetch(self, video_id: str, languages: list[str] | None = None) -> list[Any]:
            return [
                TranscriptCue(text="First segment covers AI Agents.", start=0.0, duration=15.0),
                TranscriptCue(text="Second segment covers MCP routing.", start=15.0, duration=15.0),
            ]

    def _fake_gemini_fail(*_args, **_kwargs):
        gemini_attempts.append(1)
        raise RuntimeError("429 GenerateRequestsPerDay quota exceeded")

    def _fake_edge_ok(_text, output_mp3, *, voice: str, result_meta=None, **_kwargs):
        edge_attempts.append(voice)
        if result_meta is not None:
            result_meta["engine"] = "edge"
            result_meta["voice"] = voice
        p = Path(output_mp3)
        p.write_bytes(b"ID3" + b"\x00" * 512)
        return p

    monkeypatch.setattr("src.tts._has_gemini_api_key", lambda: True)
    monkeypatch.setattr("src.tts.synthesize_speech_gemini", _fake_gemini_fail)
    monkeypatch.setattr("src.tts.synthesize_speech_edge", _fake_edge_ok)

    from src.tts import reset_tts_runtime_state

    reset_tts_runtime_state()
    manager = LiveSessionManager(
        router_factory=lambda: LLMRouter({"gemini": _FakeStubAdapter("gemini")}),
        transcript_api_cls=_TwoSegApi,
        http_get_json=lambda _u, _t: {"title": "Gemini Fallback Lock"},
        cache_root=tmp_path / "gem_lock_cache",
        auto_fit_duration=False,
    )
    try:
        session = manager.create_or_get_session(
            url="https://youtu.be/dQw4w9WgXcQ",
            tts_engine=TTSEngine.AUTO,
            voice="Charon",
        )
        session.get_segment(0, timeout=15.0, lookahead=0)
        assert len(gemini_attempts) == 1
        # Simulate cooldown expiring between segments — session lock must STILL keep Edge!
        reset_tts_runtime_state()
        session.get_segment(1, timeout=15.0, lookahead=0)
        assert len(gemini_attempts) == 1
        assert len(edge_attempts) == 2
        assert edge_attempts[0] == edge_attempts[1]
    finally:
        reset_tts_runtime_state()
        manager.close_all()
