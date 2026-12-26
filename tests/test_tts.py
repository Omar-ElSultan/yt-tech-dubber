"""Tests at the TTS synthesis and output persistence seam (src/tts.py)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.models import DEFAULT_VOICE_ID, VOICE_PRESETS
from src.tts import (
    build_output_paths,
    format_speech_rate,
    save_dubbing_output,
    synthesize_speech,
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


def test_voice_presets_include_all_four_required_arabic_neural_voices() -> None:
    assert DEFAULT_VOICE_ID == "ar-EG-ShakirNeural"
    assert set(VOICE_PRESETS.keys()) == {
        "ar-EG-ShakirNeural",
        "ar-EG-SalmaNeural",
        "ar-SA-HamedNeural",
        "ar-SA-ZariyahNeural",
    }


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
