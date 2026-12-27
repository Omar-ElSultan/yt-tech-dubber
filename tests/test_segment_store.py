"""Unit tests for crash-safe lossless SegmentStore, WAV TTS output, and PCM decode paths."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import live_server
import src.pipeline.segment_store as segment_store_mod
from src.providers.llm_router import LLMProvider, LLMRouter
from src.media.merger import MergeError, TIMELINE_SAMPLE_RATE, _decode_segment_pcm
from src.domain.models import TimedSegment, TranscriptCue
from src.pipeline.realtime import LiveSessionManager
from src.pipeline.segment_store import (
    SEGMENT_SCHEMA_VERSION,
    SegmentStore,
    atomic_write_bytes,
    atomic_write_text,
)
from src.providers.tts import GEMINI_PCM_SAMPLE_RATE, synthesize_speech_gemini
from tests.conftest import FakeGeminiTTSClient


def _sample_segment(index: int = 0, text: str = "Hello AI Agents and MCP.") -> TimedSegment:
    return TimedSegment(index=index, start=0.0, end=5.0, text=text)


def _sample_pcm(duration_sec: float = 0.5, sample_rate: int = GEMINI_PCM_SAMPLE_RATE) -> bytes:
    frames = int(round(duration_sec * sample_rate))
    return (b"\x01\x00" * frames)


def test_segment_store_save_and_load_round_trip(tmp_path: Path) -> None:
    store = SegmentStore(tmp_path / "cache")
    seg = _sample_segment(index=7)
    pcm = _sample_pcm(duration_sec=0.5)

    saved = store.save(
        seg,
        arabic_text="أهلاً بيك في شرح AI Agents و MCP.",
        pcm=pcm,
        sample_rate=GEMINI_PCM_SAMPLE_RATE,
        provider="gemini",
        tts_model="gemini-2.5-flash-preview-tts",
        voice="Charon",
    )

    assert saved.audio_path == store.audio_path(7)
    assert saved.audio_path.name == "seg_0007.wav"
    assert saved.audio_path.exists()
    assert saved.audio_duration == pytest.approx(0.5, abs=0.002)

    meta = json.loads(store.meta_path(7).read_text(encoding="utf-8"))
    assert meta["schema_version"] == SEGMENT_SCHEMA_VERSION == 2
    assert meta["audio_filename"] == "seg_0007.wav"
    assert meta["audio_frames"] == 12000
    assert meta["sample_rate"] == GEMINI_PCM_SAMPLE_RATE
    assert meta["voice"] == "Charon"
    assert meta["tts_model"] == "gemini-2.5-flash-preview-tts"
    assert meta["audio_sha256"] == hashlib.sha256(saved.audio_path.read_bytes()).hexdigest()

    loaded = store.load(seg)
    assert loaded is not None
    assert loaded.index == 7
    assert loaded.arabic_text == saved.arabic_text
    assert loaded.audio_path == saved.audio_path
    assert loaded.audio_duration == pytest.approx(0.5, abs=0.002)
    assert loaded.provider == "gemini"


def test_segment_store_invalidates_truncated_wav(tmp_path: Path) -> None:
    store = SegmentStore(tmp_path / "cache")
    seg = _sample_segment(index=0)
    saved = store.save(
        seg,
        arabic_text="شرح عربي",
        pcm=_sample_pcm(0.5),
        sample_rate=GEMINI_PCM_SAMPLE_RATE,
        provider="gemini",
        tts_model="gemini-2.5-flash-preview-tts",
        voice="Charon",
    )

    raw = saved.audio_path.read_bytes()
    saved.audio_path.write_bytes(raw[:-200])

    assert store.load(seg) is None
    assert not saved.audio_path.exists()
    assert not store.meta_path(0).exists()


def test_segment_store_invalidates_tampered_sha256(tmp_path: Path) -> None:
    store = SegmentStore(tmp_path / "cache")
    seg = _sample_segment(index=1)
    saved = store.save(
        seg,
        arabic_text="شرح عربي",
        pcm=_sample_pcm(0.5),
        sample_rate=GEMINI_PCM_SAMPLE_RATE,
        provider="gemini",
        tts_model="gemini-2.5-flash-preview-tts",
        voice="Charon",
    )

    # Flip a byte inside the PCM payload without changing file length or WAV header
    tampered = bytearray(saved.audio_path.read_bytes())
    tampered[-10] ^= 0xFF
    saved.audio_path.write_bytes(bytes(tampered))

    assert store.load(seg) is None
    assert not saved.audio_path.exists()
    assert not store.meta_path(1).exists()


def test_segment_store_invalidates_frame_count_mismatch(tmp_path: Path) -> None:
    store = SegmentStore(tmp_path / "cache")
    seg = _sample_segment(index=2)
    saved = store.save(
        seg,
        arabic_text="شرح عربي",
        pcm=_sample_pcm(0.5),
        sample_rate=GEMINI_PCM_SAMPLE_RATE,
        provider="gemini",
        tts_model="gemini-2.5-flash-preview-tts",
        voice="Charon",
    )

    meta_file = store.meta_path(2)
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    meta["audio_frames"] = meta["audio_frames"] - 10
    meta_file.write_text(json.dumps(meta), encoding="utf-8")

    assert store.load(seg) is None
    assert not saved.audio_path.exists()
    assert not meta_file.exists()


def test_segment_store_invalidates_when_source_text_changes(tmp_path: Path) -> None:
    store = SegmentStore(tmp_path / "cache")
    seg_v1 = _sample_segment(index=3, text="Original English transcript text.")
    saved = store.save(
        seg_v1,
        arabic_text="ترجمة النص الأصلي",
        pcm=_sample_pcm(0.5),
        sample_rate=GEMINI_PCM_SAMPLE_RATE,
        provider="gemini",
        tts_model="gemini-2.5-flash-preview-tts",
        voice="Charon",
    )

    seg_v2 = _sample_segment(index=3, text="Updated English transcript text.")
    assert store.load(seg_v2) is None
    assert not saved.audio_path.exists()
    assert not store.meta_path(3).exists()


def test_segment_store_invalidates_legacy_v1_mp3_meta(tmp_path: Path) -> None:
    store = SegmentStore(tmp_path / "cache")
    seg = _sample_segment(index=4)

    legacy_mp3 = store.cache_dir / "seg_0004.mp3"
    legacy_mp3.write_bytes(b"ID3-fake-mp3-bytes")
    legacy_meta = store.meta_path(4)
    legacy_meta.write_text(
        json.dumps(
            {
                "index": 4,
                "start": 0.0,
                "end": 5.0,
                "arabic_text": "نص قديم",
                "audio_filename": "seg_0004.mp3",
                "audio_duration": 4.2,
                "provider": "gemini",
            }
        ),
        encoding="utf-8",
    )

    assert store.load(seg) is None
    assert not legacy_meta.exists()
    assert not legacy_mp3.exists()


def test_segment_store_simulated_crash_between_wav_and_meta_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = SegmentStore(tmp_path / "cache")
    seg = _sample_segment(index=5)

    def _crash_on_meta(_path: Path, _text: str) -> None:
        raise OSError("Simulated crash after WAV write before meta commit")

    monkeypatch.setattr(segment_store_mod, "atomic_write_text", _crash_on_meta)
    with pytest.raises(OSError, match="Simulated crash"):
        store.save(
            seg,
            arabic_text="شرح قبل الانهيار",
            pcm=_sample_pcm(0.5),
            sample_rate=GEMINI_PCM_SAMPLE_RATE,
            provider="gemini",
            tts_model="gemini-2.5-flash-preview-tts",
            voice="Charon",
        )

    # WAV was written, meta commit marker was never written
    assert store.audio_path(5).exists()
    assert not store.meta_path(5).exists()

    # Subsequent load rejects the uncommitted WAV and cleans it up
    assert store.load(seg) is None
    assert not store.audio_path(5).exists()


def test_atomic_write_helpers_preserve_existing_on_failure_and_clean_tmp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "state.json"
    atomic_write_text(target, '{"ok": true}')
    assert target.read_text(encoding="utf-8") == '{"ok": true}'
    assert list(tmp_path.glob(".*.tmp")) == []

    def _boom_replace(_src: Path | str, _dst: Path | str) -> None:
        raise OSError("replace failed")

    monkeypatch.setattr(os, "replace", _boom_replace)
    with pytest.raises(OSError, match="replace failed"):
        atomic_write_bytes(target, b'{"ok": false}')

    assert target.read_text(encoding="utf-8") == '{"ok": true}'
    assert list(tmp_path.glob(".*.tmp")) == []


def test_synthesize_speech_gemini_return_pcm_and_atomic_wav_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_pcm = _sample_pcm(0.25)
    client = FakeGeminiTTSClient(pcm_bytes=fake_pcm)

    pcm_out, sr, meta = synthesize_speech_gemini(
        "اختبار إرجاع PCM خام.",
        voice="Charon",
        client=client,
        return_pcm=True,
    )
    assert pcm_out == fake_pcm
    assert sr == GEMINI_PCM_SAMPLE_RATE
    assert meta["engine"] == "gemini"
    assert meta["voice"] == "Charon"
    assert meta["model"]
    assert list(tmp_path.iterdir()) == []

    # Even without ffmpeg installed, return_pcm=False writes a valid lossless WAV atomically
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    out_path = synthesize_speech_gemini(
        "اختبار حفظ WAV مباشر.",
        tmp_path / "clip.mp3",
        voice="Charon",
        client=client,
        return_pcm=False,
    )
    assert out_path.suffix == ".wav"
    assert out_path.exists()
    with wave.open(str(out_path), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == GEMINI_PCM_SAMPLE_RATE
        assert wf.readframes(wf.getnframes()) == fake_pcm


def test_decode_segment_pcm_fast_path_and_sample_rate_resample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Matching 24kHz WAV uses wave fast-path without needing ffmpeg
    wav_24k = tmp_path / "match_24k.wav"
    t24 = np.linspace(0.0, 0.25, int(TIMELINE_SAMPLE_RATE * 0.25), endpoint=False)
    samples_24k = (np.sin(2.0 * np.pi * 440.0 * t24) * 16000).astype(np.int16)
    with wave.open(str(wav_24k), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(TIMELINE_SAMPLE_RATE)
        wf.writeframes(samples_24k.tobytes())

    monkeypatch.setattr(shutil, "which", lambda _name: None)
    decoded = _decode_segment_pcm(wav_24k, sample_rate=TIMELINE_SAMPLE_RATE)
    assert np.array_equal(decoded, samples_24k)

    # 2. Mismatched sample rate without ffmpeg raises MergeError
    wav_16k = tmp_path / "mismatch_16k.wav"
    with wave.open(str(wav_16k), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes((b"\x10\x00") * 4000)  # 0.25s @ 16kHz

    with pytest.raises(MergeError):
        _decode_segment_pcm(wav_16k, sample_rate=TIMELINE_SAMPLE_RATE)

    # 3. With real ffmpeg, mismatched sample rate resamples to 24kHz cleanly
    monkeypatch.undo()
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is not None:
        resampled = _decode_segment_pcm(wav_16k, sample_rate=TIMELINE_SAMPLE_RATE, ffmpeg_bin=ffmpeg)
        assert len(resampled) == pytest.approx(int(0.25 * TIMELINE_SAMPLE_RATE), abs=256)


def test_media_type_for_wav_returns_audio_wav(tmp_path: Path) -> None:
    assert live_server._media_type_for(Path("seg_0000.wav")) == "audio/wav"

    from fastapi.testclient import TestClient

    class _StubLLM(LLMProvider):
        name = "gemini"
        model = "gemini-test"

        def generate(self, system_prompt: str, user_prompt: str) -> str:
            return "شرح سريع لملف WAV."

    mgr = LiveSessionManager(
        router_factory=lambda: LLMRouter({"gemini": _StubLLM()}),
        http_get_json=lambda _u, _t: {"title": "WAV Route Test"},
        gemini_tts_client=FakeGeminiTTSClient(pcm_bytes=_sample_pcm(0.25)),
        cache_root=tmp_path / "wav_route_cache",
        auto_fit_duration=False,
    )
    app = live_server.create_live_app(manager=mgr)
    with TestClient(app) as client:
        created = client.post(
            "/api/sessions",
            json={
                "url": "https://youtu.be/dQw4w9WgXcQ",
                "cues": [{"text": "Hello WAV test.", "start": 0.0, "duration": 3.0}],
            },
        )
        assert created.status_code == 200
        sid = created.json()["session_id"]
        resp = client.get(f"/api/sessions/{sid}/segments/0/audio")
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("audio/wav")
        assert resp.content[:4] == b"RIFF"
        assert resp.content[8:12] == b"WAVE"


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg required")
def test_live_session_auto_fit_recomputes_store_integrity_and_hits_cache_on_reload(
    tmp_path: Path,
) -> None:
    class _StubLLM(LLMProvider):
        name = "gemini"
        model = "gemini-test"

        def __init__(self) -> None:
            self.calls = 0

        def generate(self, system_prompt: str, user_prompt: str) -> str:
            self.calls += 1
            return "شرح طويل نسبياً عشان يتم تسريعه بواسطة fit_audio_to_window."

    # 2.4s audio for a 2.0s segment window -> triggers single-pass fit_pcm_to_window atempo
    # without crossing the 2.0 * 1.25 * 1.05 = 2.625s shortened re-translation threshold.
    long_pcm = _sample_pcm(duration_sec=2.4)
    tts_calls: list[int] = []
    llm = _StubLLM()
    cues = [TranscriptCue(text="Short two second cue.", start=0.0, duration=2.0)]

    mgr1 = LiveSessionManager(
        router_factory=lambda: LLMRouter({"gemini": llm}),
        http_get_json=lambda _u, _t: {"title": "Fit Integrity"},
        gemini_tts_client=FakeGeminiTTSClient(pcm_bytes=long_pcm, counter=tts_calls),
        cache_root=tmp_path / "fit_cache",
        auto_fit_duration=True,
    )
    try:
        sess1 = mgr1.create_or_get_session(
            url="https://youtu.be/dQw4w9WgXcQ",
            cues=cues,
            voice="Charon",
        )
        seg1 = sess1.get_segment(0, timeout=15.0)
        assert seg1.audio_path.suffix == ".wav"
        assert seg1.audio_duration < 2.30
        assert len(tts_calls) == 1
    finally:
        mgr1.close_all()

    # Reload from disk: must be a verified cache hit (zero extra LLM or TTS calls)
    mgr2 = LiveSessionManager(
        router_factory=lambda: LLMRouter({"gemini": llm}),
        http_get_json=lambda _u, _t: {"title": "Fit Integrity"},
        gemini_tts_client=FakeGeminiTTSClient(pcm_bytes=long_pcm, counter=tts_calls),
        cache_root=tmp_path / "fit_cache",
        auto_fit_duration=True,
    )
    try:
        sess2 = mgr2.create_or_get_session(
            url="https://youtu.be/dQw4w9WgXcQ",
            cues=cues,
            voice="Charon",
        )
        seg2 = sess2.get_segment(0, timeout=5.0)
        assert seg2.audio_path == seg1.audio_path
        assert seg2.audio_duration == pytest.approx(seg1.audio_duration, abs=0.01)
        assert llm.calls == 1
        assert len(tts_calls) == 1
    finally:
        mgr2.close_all()
