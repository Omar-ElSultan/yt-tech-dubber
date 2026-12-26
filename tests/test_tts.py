"""Tests at the TTS synthesis and output persistence seam (src/tts.py)."""

from __future__ import annotations

from pathlib import Path

import pytest

from types import SimpleNamespace

from src.models import DEFAULT_VOICE_ID, EDGE_VOICE_PRESETS, GEMINI_VOICE_PRESETS, TTSEngine, VOICE_PRESETS
from src.tts import (
    build_output_paths,
    format_speech_rate,
    reset_tts_runtime_state,
    save_dubbing_output,
    synthesize_speech,
    synthesize_speech_edge,
    synthesize_speech_gemini,
)


@pytest.mark.parametrize(
    ("raw_rate", "expected"),
    [
        (5, "+5%"),
        (0, "+0%"),
        (-10, "-10%"),
        (30, "+30%"),
        ("+5%", "+5%"),
        ("5%", "+5%"),
        ("0%", "+0%"),
        ("-10%", "-10%"),
        ("+30%", "+30%"),
    ],
)
def test_format_speech_rate_normalizes_for_edge_tts_v7(raw_rate: int | str, expected: str) -> None:
    assert format_speech_rate(raw_rate) == expected


@pytest.mark.parametrize("bad_rate", [-15, 35, "-20%", "+50%", "fast", ""])
def test_format_speech_rate_rejects_out_of_range_or_malformed(bad_rate: int | str) -> None:
    with pytest.raises(ValueError):
        format_speech_rate(bad_rate)


def test_voice_presets_include_all_required_edge_and_gemini_voices() -> None:
    assert DEFAULT_VOICE_ID == "ar-EG-ShakirNeural"
    assert {
        "ar-EG-ShakirNeural",
        "ar-EG-SalmaNeural",
        "ar-SA-HamedNeural",
        "ar-SA-ZariyahNeural",
    }.issubset(EDGE_VOICE_PRESETS.keys())
    assert {"Charon", "Orus", "Puck", "Kore", "Aoede"}.issubset(GEMINI_VOICE_PRESETS.keys())
    assert set(VOICE_PRESETS.keys()) == set(GEMINI_VOICE_PRESETS.keys()) | set(EDGE_VOICE_PRESETS.keys())


def test_synthesize_speech_gemini_encodes_pcm_and_sets_ar_eg_language(tmp_path: Path) -> None:
    captured_calls: list[dict] = []
    # 0.1s of 24kHz 16-bit mono silence PCM (4800 bytes)
    fake_pcm = b"\x00\x00" * 2400

    class StubModels:
        def generate_content(self, **kwargs):
            captured_calls.append(kwargs)
            part = SimpleNamespace(inline_data=SimpleNamespace(data=fake_pcm))
            cand = SimpleNamespace(content=SimpleNamespace(parts=[part]))
            return SimpleNamespace(candidates=[cand])

    out = synthesize_speech_gemini(
        "النهارده هنتكلم عن Google Antigravity و MCP.",
        tmp_path / "gemini_out.mp3",
        voice="Charon",
        rate="+5%",
        client=SimpleNamespace(models=StubModels()),
    )

    assert out.exists()
    assert out.stat().st_size > 0
    assert captured_calls[0]["config"].speech_config.language_code == "ar-EG"
    assert (
        captured_calls[0]["config"].speech_config.voice_config.prebuilt_voice_config.voice_name
        == "Charon"
    )


def test_synthesize_speech_auto_falls_back_to_edge_when_gemini_fails(tmp_path: Path) -> None:
    class FailingModels:
        def generate_content(self, **kwargs):
            raise RuntimeError("503 unavailable")

    class FallbackEdge:
        def __init__(self, text: str, voice: str, *, rate: str = "+0%") -> None:
            pass

        def save_sync(self, path: str) -> None:
            Path(path).write_bytes(b"EDGE-FALLBACK-MP3")

    out = synthesize_speech(
        "شرح سريع عن RAG.",
        tmp_path / "fallback.mp3",
        voice="Charon",
        tts_engine=TTSEngine.AUTO,
        gemini_client=SimpleNamespace(models=FailingModels()),
        communicator_factory=FallbackEdge,
    )
    assert out.read_bytes() == b"EDGE-FALLBACK-MP3"


def test_build_output_paths_creates_windows_safe_names_with_title_and_id(tmp_path: Path) -> None:
    txt_path, mp3_path = build_output_paths(
        title='How AI Agents Work: MCP / RAG? <2026> "Deep Dive" | Part *1*',
        video_id="dQw4w9WgXcQ",
        output_dir=tmp_path,
    )
    assert txt_path.parent == tmp_path
    assert mp3_path.parent == tmp_path
    assert txt_path.suffix == ".txt"
    assert mp3_path.suffix == ".mp3"
    assert txt_path.stem == mp3_path.stem
    assert txt_path.stem.endswith("_dQw4w9WgXcQ")
    for illegal in '<>:"/\\|?*':
        assert illegal not in txt_path.name


def test_build_output_paths_avoids_duplicate_id_when_title_equals_id(tmp_path: Path) -> None:
    txt_path, _ = build_output_paths(title="dQw4w9WgXcQ", video_id="dQw4w9WgXcQ", output_dir=tmp_path)
    assert txt_path.stem == "dQw4w9WgXcQ"


def test_synthesize_speech_and_save_dubbing_output_writes_txt_and_mp3(tmp_path: Path) -> None:
    captured: dict[str, str] = {}

    class RecordingCommunicate:
        def __init__(self, text: str, voice: str, *, rate: str = "+0%") -> None:
            captured["text"] = text
            captured["voice"] = voice
            captured["rate"] = rate

        def save_sync(self, audio_fname: str) -> None:
            Path(audio_fname).write_bytes(b"ID3-fake-mp3-data")

    txt_path, mp3_path = save_dubbing_output(
        script_text="أهلاً بكم، النهارده هنتكلم عن MCP و AI Agents.",
        title="MCP Deep Dive",
        video_id="abc123XYZ89",
        output_dir=tmp_path,
        voice="ar-EG-SalmaNeural",
        rate=10,
        communicator_factory=RecordingCommunicate,
    )

    assert txt_path.exists()
    assert mp3_path.exists()
    assert txt_path.read_text(encoding="utf-8") == "أهلاً بكم، النهارده هنتكلم عن MCP و AI Agents."
    assert mp3_path.read_bytes() == b"ID3-fake-mp3-data"
    assert captured == {
        "text": "أهلاً بكم، النهارده هنتكلم عن MCP و AI Agents.",
        "voice": "ar-EG-SalmaNeural",
        "rate": "+10%",
    }


def test_synthesize_speech_supports_async_save_fallback(tmp_path: Path) -> None:
    class AsyncOnlyCommunicate:
        def __init__(self, text: str, voice: str, *, rate: str = "+0%") -> None:
            pass

        async def save(self, audio_fname: str) -> None:
            Path(audio_fname).write_bytes(b"ASYNC-MP3")

    out = synthesize_speech(
        "مرحباً بكم في عالم RAG.",
        tmp_path / "async.mp3",
        communicator_factory=AsyncOnlyCommunicate,
    )
    assert out.read_bytes() == b"ASYNC-MP3"


def test_save_dubbing_output_leaves_no_orphan_txt_when_rate_invalid(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        save_dubbing_output(
            script_text="نص عربي سليم.",
            title="Should Not Write",
            video_id="dQw4w9WgXcQ",
            output_dir=tmp_path,
            rate="+99%",
        )
    assert list(tmp_path.iterdir()) == []


def test_synthesize_speech_rejects_empty_text(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        synthesize_speech("   ", tmp_path / "empty.mp3")


def test_synthesize_speech_chunks_long_scripts_and_preserves_order(tmp_path: Path) -> None:
    seen: list[str] = []

    class ChunkedStreamCommunicate:
        def __init__(self, text: str, voice: str, *, rate: str = "+0%") -> None:
            self._text = text
            seen.append(text)

        async def stream(self):
            yield {"type": "audio", "data": f"[{self._text}]".encode("utf-8")}

    long_script = "الجملة الأولى عن MCP. الجملة الثانية عن AI Agents. الجملة الثالثة عن Docker."
    out = synthesize_speech(
        long_script,
        tmp_path / "long.mp3",
        communicator_factory=ChunkedStreamCommunicate,
        max_chunk_chars=30,
        max_concurrency=3,
    )

    assert len(seen) >= 3
    assert out.read_bytes() == "".join(f"[{p}]" for p in seen).encode("utf-8")


def test_synthesize_speech_edge_retries_single_piece_transient_1006(tmp_path: Path) -> None:
    calls: list[tuple[str, str]] = []

    class FlakySinglePieceEdge:
        def __init__(self, text: str, voice: str, *, rate: str = "+0%") -> None:
            calls.append((voice, text))
            self._attempt = len(calls)

        async def stream(self):
            if self._attempt == 1:
                raise RuntimeError(
                    "The service closed the connection before sending any audio "
                    "(close code 1006, received: turn.start, response)."
                )
            yield {"type": "audio", "data": b"OK-ON-RETRY"}

    out = synthesize_speech_edge(
        "مقطع واحد قصير للاختبار.",
        tmp_path / "retry_single.mp3",
        voice="ar-EG-ShakirNeural",
        communicator_factory=FlakySinglePieceEdge,
    )
    assert out.read_bytes() == b"OK-ON-RETRY"
    assert len(calls) == 2
    assert calls[0][0] == "ar-EG-ShakirNeural"
    assert calls[1][0] == "ar-EG-ShakirNeural"


def test_synthesize_speech_edge_falls_back_to_alternate_arabic_voice_on_1006(tmp_path: Path) -> None:
    seen_voices: list[str] = []

    class FailingShakirEdge:
        def __init__(self, text: str, voice: str, *, rate: str = "+0%") -> None:
            seen_voices.append(voice)
            self._voice = voice

        async def stream(self):
            if self._voice == "ar-EG-ShakirNeural":
                raise RuntimeError("close code 1006, received: turn.start, response")
            yield {"type": "audio", "data": b"HAMDAN-MP3"}

    out = synthesize_speech_edge(
        "اختبار التحويل التلقائي بين الأصوات العربية.",
        tmp_path / "voice_failover.mp3",
        voice="ar-EG-ShakirNeural",
        communicator_factory=FailingShakirEdge,
    )
    assert out.read_bytes() == b"HAMDAN-MP3"
    assert "ar-EG-ShakirNeural" in seen_voices
    assert "ar-AE-HamdanNeural" in seen_voices


def test_synthesize_speech_edge_formats_friendly_arabic_error_when_all_voices_fail(tmp_path: Path) -> None:
    class Always1006Edge:
        def __init__(self, text: str, voice: str, *, rate: str = "+0%") -> None:
            pass

        async def stream(self):
            raise RuntimeError("close code 1006, received: turn.start, response")
            yield  # pragma: no cover

    with pytest.raises(RuntimeError) as exc_info:
        synthesize_speech_edge(
            "نص سيفشل على كل الأصوات.",
            tmp_path / "all_fail.mp3",
            voice="ar-EG-ShakirNeural",
            communicator_factory=Always1006Edge,
        )
    msg = str(exc_info.value)
    assert "Gemini" in msg
    assert "إعادة المحاولة" in msg


def test_synthesize_speech_gemini_retries_429_and_auto_cooldown_skips_dead_gemini(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reset_tts_runtime_state()
    try:
        # Part 1: Gemini retries transient 429 and succeeds
        attempts: list[str] = []
        fake_pcm = b"\x00\x00" * 2400

        class Flaky429Models:
            def generate_content(self, **kwargs):
                attempts.append(kwargs["model"])
                if len(attempts) == 1:
                    raise RuntimeError("429 RESOURCE_EXHAUSTED: rate limit exceeded")
                part = SimpleNamespace(inline_data=SimpleNamespace(data=fake_pcm))
                cand = SimpleNamespace(content=SimpleNamespace(parts=[part]))
                return SimpleNamespace(candidates=[cand])

        out = synthesize_speech_gemini(
            "تجربة إعادة المحاولة على Gemini.",
            tmp_path / "gemini_429_ok.mp3",
            voice="Charon",
            client=SimpleNamespace(models=Flaky429Models()),
            retry_base_delay=0.0,
        )
        assert out.exists() and out.stat().st_size > 0
        assert len(attempts) == 2

        # Part 2: AUTO mode sets cooldown after quota failure and skips Gemini until reset
        gemini_calls: list[int] = []
        edge_calls: list[int] = []

        def fake_gemini_fail(*_args, **_kwargs):
            gemini_calls.append(1)
            raise RuntimeError("429 GenerateRequestsPerDay quota exceeded")

        def fake_edge_ok(_text, output_mp3, **_kwargs):
            edge_calls.append(1)
            p = Path(output_mp3)
            p.write_bytes(b"EDGE-AFTER-COOLDOWN")
            return p

        monkeypatch.setattr("src.tts._has_gemini_api_key", lambda: True)
        monkeypatch.setattr("src.tts.synthesize_speech_gemini", fake_gemini_fail)
        monkeypatch.setattr("src.tts.synthesize_speech_edge", fake_edge_ok)

        p1 = synthesize_speech("أول جملة.", tmp_path / "cd1.mp3", voice="Charon", tts_engine=TTSEngine.AUTO)
        p2 = synthesize_speech("تاني جملة.", tmp_path / "cd2.mp3", voice="Charon", tts_engine=TTSEngine.AUTO)
        assert p1.read_bytes() == b"EDGE-AFTER-COOLDOWN"
        assert p2.read_bytes() == b"EDGE-AFTER-COOLDOWN"
        assert len(gemini_calls) == 1
        assert len(edge_calls) == 2

        reset_tts_runtime_state()
        synthesize_speech("تالت جملة.", tmp_path / "cd3.mp3", voice="Charon", tts_engine=TTSEngine.AUTO)
        assert len(gemini_calls) == 2
    finally:
        reset_tts_runtime_state()


def test_edge_voice_fallback_chains_strictly_preserve_gender() -> None:
    from src.tts import EDGE_VOICE_FALLBACKS, resolve_voice

    male_voices = {"ar-EG-ShakirNeural", "ar-AE-HamdanNeural", "ar-SA-HamedNeural"}
    female_voices = {"ar-EG-SalmaNeural", "ar-SA-ZariyahNeural"}

    for voice in male_voices:
        chain = EDGE_VOICE_FALLBACKS[voice]
        assert chain[0] == voice
        assert set(chain).issubset(male_voices), f"Male voice {voice} leaked female fallback: {chain}"

    for voice in female_voices:
        chain = EDGE_VOICE_FALLBACKS[voice]
        assert chain[0] == voice
        assert set(chain).issubset(female_voices), f"Female voice {voice} leaked male fallback: {chain}"

    # Gemini female voices must resolve to a female Edge voice on fallback
    assert resolve_voice("Kore", engine=TTSEngine.EDGE) in female_voices
    assert resolve_voice("Aoede", engine=TTSEngine.EDGE) in female_voices
    assert resolve_voice("Charon", engine=TTSEngine.EDGE) in male_voices


def test_synthesize_speech_populates_result_meta_with_winning_voice(tmp_path: Path) -> None:
    class HamdanWinsEdge:
        def __init__(self, text: str, voice: str, *, rate: str = "+0%") -> None:
            self._voice = voice

        async def stream(self):
            if self._voice == "ar-EG-ShakirNeural":
                raise RuntimeError("close code 1006")
            yield {"type": "audio", "data": b"OK-HAMDAN"}

    meta: dict[str, str] = {}
    out = synthesize_speech(
        "اختبار تثبيت الصوت الفائز.",
        tmp_path / "meta_edge.mp3",
        voice="ar-EG-ShakirNeural",
        tts_engine=TTSEngine.EDGE,
        communicator_factory=HamdanWinsEdge,
        result_meta=meta,
    )
    assert out.read_bytes() == b"OK-HAMDAN"
    assert meta["engine"] == "edge"
    assert meta["voice"] == "ar-AE-HamdanNeural"
