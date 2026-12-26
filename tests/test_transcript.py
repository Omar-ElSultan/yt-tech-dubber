"""Tests at the public transcript extraction and chunking seam (src/transcript.py)."""

from __future__ import annotations

import pytest

from src.transcript import (
    chunk_transcript,
    extract_video_id,
    fetch_transcript_text,
    fetch_video_title,
    load_source_video,
)
from tests.conftest import FakeSnippet


@pytest.mark.parametrize(
    ("url", "expected_id"),
    [
        ("https://www.youtube.com/watch?v=dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://youtube.com/watch?v=dQw4w9WgXcQ&t=42s&list=PL123", "dQw4w9WgXcQ"),
        ("https://m.youtube.com/watch?v=dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://youtu.be/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://youtu.be/dQw4w9WgXcQ?si=abcdef", "dQw4w9WgXcQ"),
        ("https://www.youtube.com/shorts/dQw4w9WgXcQ?feature=share", "dQw4w9WgXcQ"),
        ("https://www.youtube.com/embed/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://www.youtube.com/live/dQw4w9WgXcQ?feature=shared", "dQw4w9WgXcQ"),
        ("dQw4w9WgXcQ", "dQw4w9WgXcQ"),
    ],
)
def test_extract_video_id_accepts_all_youtube_formats(url: str, expected_id: str) -> None:
    assert extract_video_id(url) == expected_id


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "   ",
        "https://vimeo.com/123456789",
        "https://www.youtube.com/watch?v=too_short",
        "https://www.youtube.com/channel/UC1234567890",
    ],
)
def test_extract_video_id_rejects_invalid_inputs(bad_url: str) -> None:
    with pytest.raises(ValueError):
        extract_video_id(bad_url)


def test_fetch_transcript_supports_v1_instance_api() -> None:
    class FakeV1Api:
        def fetch(self, video_id: str, languages: list[str] | tuple[str, ...] = ("en",)):
            assert video_id == "dQw4w9WgXcQ"
            return [
                FakeSnippet(text="Hello agents.", start=0.0, duration=1.5),
                FakeSnippet(text="[Music]", start=1.5, duration=0.5),
                FakeSnippet(text="Today we build MCP tools.", start=2.0, duration=2.0),
            ]

    text = fetch_transcript_text("dQw4w9WgXcQ", api_cls=FakeV1Api)
    assert text == "Hello agents. Today we build MCP tools."


def test_fetch_transcript_falls_back_to_regional_english_track_on_no_transcript_found() -> None:
    class NoTranscriptFound(Exception):
        pass

    class RegionalTrack:
        language_code = "en-AU"

        def fetch(self):
            return [FakeSnippet(text="Australian English AI talk.")]

    class FakeV1ApiWithRegional:
        def fetch(self, video_id: str, languages: list[str]):
            raise NoTranscriptFound("no exact en match")

        def list(self, video_id: str):
            return [RegionalTrack()]

    assert fetch_transcript_text("dQw4w9WgXcQ", api_cls=FakeV1ApiWithRegional) == "Australian English AI talk."


def test_fetch_transcript_supports_legacy_static_api() -> None:
    class FakeLegacyApi:
        @staticmethod
        def get_transcript(video_id: str, languages: list[str]):
            assert video_id == "dQw4w9WgXcQ"
            assert "en" in languages
            return [
                {"text": "Prompt engineering matters.\n", "start": 0.0, "duration": 2.0},
                {"text": "Model routing saves tokens.", "start": 2.0, "duration": 2.0},
            ]

    text = fetch_transcript_text("dQw4w9WgXcQ", api_cls=FakeLegacyApi)
    assert text == "Prompt engineering matters. Model routing saves tokens."


def test_fetch_video_title_handles_oembed_success_null_title_and_failure() -> None:
    assert (
        fetch_video_title(
            "dQw4w9WgXcQ",
            http_get_json=lambda url, timeout: {"title": "Building AI Agents with MCP"},
        )
        == "Building AI Agents with MCP"
    )
    assert (
        fetch_video_title("dQw4w9WgXcQ", http_get_json=lambda url, timeout: {"title": None})
        == "dQw4w9WgXcQ"
    )
    assert (
        fetch_video_title("dQw4w9WgXcQ", http_get_json=lambda url, timeout: (_ for _ in ()).throw(OSError("offline")))
        == "dQw4w9WgXcQ"
    )


def test_chunk_transcript_splits_at_sentence_boundaries_without_dropping_text() -> None:
    sentences = [
        "AI Agents orchestrate complex workflows.",
        "They call external tools through MCP servers.",
        "Prompt caching reduces token latency significantly!",
        "Does model routing handle rate limits automatically?",
        "Docker containers keep local environments reproducible.",
    ]
    transcript = " ".join(sentences)

    chunks = chunk_transcript(transcript, max_chars=95)

    assert len(chunks) >= 3
    assert all(len(c) <= 95 for c in chunks)
    assert all(c[-1] in ".!?" for c in chunks)
    assert " ".join(chunks) == transcript


def test_chunk_transcript_handles_unpunctuated_long_transcript_at_word_boundaries() -> None:
    # Auto-generated YouTube Transcripts often lack periods for long stretches
    long_sentence = " ".join(f"token{i}" for i in range(60))
    chunks = chunk_transcript(long_sentence, max_chars=100)

    assert len(chunks) > 1
    assert all(len(c) <= 100 for c in chunks)
    assert " ".join(chunks) == long_sentence


def test_load_source_video_combines_id_title_and_transcript() -> None:
    class FakeApi:
        def fetch(self, video_id: str, languages=("en",)):
            return [FakeSnippet(text="Docker and RAG in production.")]

    video = load_source_video(
        "https://youtu.be/dQw4w9WgXcQ",
        api_cls=FakeApi,
        http_get_json=lambda url, timeout: {"title": "RAG in Docker"},
    )
    assert video.video_id == "dQw4w9WgXcQ"
    assert video.title == "RAG in Docker"
    assert video.transcript == "Docker and RAG in production."
