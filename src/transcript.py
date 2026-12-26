"""YouTube URL parsing, title lookup, English Transcript extraction, and chunking."""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Iterable
from urllib.parse import parse_qs, quote, urlparse
from urllib.request import Request, urlopen

from src.models import SourceVideo

_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
    "www.youtu.be",
    "youtube-nocookie.com",
    "www.youtube-nocookie.com",
}
_PATH_PREFIXES = ("shorts", "embed", "live", "v")
_NOISE_CUE_RE = re.compile(r"\[(?:music|applause|laughter|cheering|silence)\]", re.IGNORECASE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

DEFAULT_ENGLISH_LANGUAGES: tuple[str, ...] = ("en", "en-US", "en-GB")
OEMBED_ENDPOINT = "https://www.youtube.com/oembed"


class TranscriptExtractionError(RuntimeError):
    """Raised when an English Transcript cannot be retrieved for a Source Video."""


def extract_video_id(url_or_id: str) -> str:
    """Extract and validate an 11-character YouTube video ID from any URL format."""
    raw = (url_or_id or "").strip()
    if not raw:
        raise ValueError("YouTube URL or video ID cannot be empty.")

    if _VIDEO_ID_RE.match(raw):
        return raw

    candidate = raw if "://" in raw else f"https://{raw}"
    parsed = urlparse(candidate)
    host = (parsed.hostname or "").lower()
    if host not in _YOUTUBE_HOSTS:
        raise ValueError(f"Unsupported URL host '{host}': expected a YouTube link.")

    path_parts = [part for part in parsed.path.split("/") if part]
    video_id: str | None = None

    if host.endswith("youtu.be"):
        if path_parts:
            video_id = path_parts[0]
    elif path_parts and path_parts[0] == "watch":
        query_v = parse_qs(parsed.query).get("v", [])
        if query_v:
            video_id = query_v[0]
    elif len(path_parts) >= 2 and path_parts[0] in _PATH_PREFIXES:
        video_id = path_parts[1]
    else:
        query_v = parse_qs(parsed.query).get("v", [])
        if query_v:
            video_id = query_v[0]

    if not video_id or not _VIDEO_ID_RE.match(video_id):
        raise ValueError(f"Could not extract a valid 11-character YouTube video ID from: {url_or_id!r}")

    return video_id


def _default_http_get_json(url: str, timeout: float = 5.0) -> dict[str, Any]:
    req = Request(url, headers={"User-Agent": "yt-tech-dubber/1.0"})
    with urlopen(req, timeout=timeout) as resp:  # noqa: S310 - fixed HTTPS YouTube oEmbed host
        return json.loads(resp.read().decode("utf-8"))


def fetch_video_title(
    video_id: str,
    *,
    http_get_json: Callable[[str, float], dict[str, Any]] | None = None,
    timeout: float = 5.0,
) -> str:
    """Fetch the YouTube video title via oEmbed (no API key needed); fall back to video_id."""
    fetcher = http_get_json or _default_http_get_json
    watch_url = quote(f"https://www.youtube.com/watch?v={video_id}", safe="")
    oembed_url = f"{OEMBED_ENDPOINT}?url={watch_url}&format=json"
    try:
        payload = fetcher(oembed_url, timeout)
        title = str(payload.get("title", "")).strip()
        return title or video_id
    except Exception:
        return video_id


def _extract_snippet_text(snippet: Any) -> str:
    if isinstance(snippet, dict):
        return str(snippet.get("text", ""))
    return str(getattr(snippet, "text", ""))


def _normalize_transcript_snippets(snippets: Iterable[Any]) -> str:
    parts: list[str] = []
    for snippet in snippets:
        raw_text = _extract_snippet_text(snippet)
        cleaned = _NOISE_CUE_RE.sub(" ", raw_text)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if cleaned:
            parts.append(cleaned)
    return re.sub(r"\s+", " ", " ".join(parts)).strip()


def _fetch_raw_snippets(
    video_id: str,
    languages: tuple[str, ...],
    api_cls: Any,
) -> Iterable[Any]:
    """Support both youtube-transcript-api v1.x (instance) and legacy (static) signatures."""
    lang_list = list(languages)

    # Prefer v1.x instance API (`YouTubeTranscriptApi().fetch(...)` / `.list(...)`)
    if callable(getattr(api_cls, "fetch", None)):
        api = api_cls()
        try:
            return api.fetch(video_id, languages=lang_list)
        except Exception as fetch_err:
            if callable(getattr(api, "list", None)):
                try:
                    transcript_list = api.list(video_id)
                    transcript = transcript_list.find_transcript(lang_list)
                    return transcript.fetch()
                except Exception:
                    pass
            raise fetch_err

    # Fallback to legacy static API (`YouTubeTranscriptApi.get_transcript(...)`)
    if callable(getattr(api_cls, "get_transcript", None)):
        try:
            return api_cls.get_transcript(video_id, languages=lang_list)
        except Exception as legacy_err:
            if callable(getattr(api_cls, "list_transcripts", None)):
                try:
                    transcript_list = api_cls.list_transcripts(video_id)
                    transcript = transcript_list.find_transcript(lang_list)
                    return transcript.fetch()
                except Exception:
                    pass
            raise legacy_err

    raise TranscriptExtractionError(
        "Unsupported youtube-transcript-api interface: expected 'fetch' (v1+) or 'get_transcript' (legacy)."
    )


def fetch_transcript_text(
    video_id: str,
    *,
    languages: tuple[str, ...] = DEFAULT_ENGLISH_LANGUAGES,
    api_cls: Any = None,
) -> str:
    """Fetch and normalize the English Transcript for a YouTube video ID."""
    if api_cls is None:
        from youtube_transcript_api import YouTubeTranscriptApi  # local import keeps startup fast

        api_cls = YouTubeTranscriptApi

    try:
        snippets = _fetch_raw_snippets(video_id, languages, api_cls)
    except TranscriptExtractionError:
        raise
    except Exception as exc:
        raise TranscriptExtractionError(
            f"Failed to fetch English transcript for video '{video_id}': {exc}"
        ) from exc

    text = _normalize_transcript_snippets(snippets)
    if not text:
        raise TranscriptExtractionError(f"English transcript for video '{video_id}' is empty.")
    return text


def _split_long_unit(unit: str, max_chars: int) -> list[str]:
    """Split a single oversized sentence cleanly at word boundaries."""
    words = unit.split()
    pieces: list[str] = []
    current = ""
    for word in words:
        if len(word) > max_chars:
            if current:
                pieces.append(current)
                current = ""
            for i in range(0, len(word), max_chars):
                pieces.append(word[i : i + max_chars])
            continue
        candidate = f"{current} {word}".strip() if current else word
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                pieces.append(current)
            current = word
    if current:
        pieces.append(current)
    return pieces


def chunk_transcript(text: str, max_chars: int = 6000) -> list[str]:
    """Split a Transcript into sentence-boundary-aligned Transcript Chunks."""
    if max_chars <= 0:
        raise ValueError("max_chars must be a positive integer.")

    cleaned = re.sub(r"\s+", " ", (text or "")).strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
    chunks: list[str] = []
    current = ""

    for sentence in sentences:
        if len(sentence) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_split_long_unit(sentence, max_chars))
            continue

        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = sentence

    if current:
        chunks.append(current)

    return chunks


def load_source_video(
    url: str,
    *,
    languages: tuple[str, ...] = DEFAULT_ENGLISH_LANGUAGES,
    api_cls: Any = None,
    http_get_json: Callable[[str, float], dict[str, Any]] | None = None,
) -> SourceVideo:
    """Extract video ID, title, and English Transcript for any YouTube URL."""
    video_id = extract_video_id(url)
    title = fetch_video_title(video_id, http_get_json=http_get_json)
    transcript = fetch_transcript_text(video_id, languages=languages, api_cls=api_cls)
    canonical_url = f"https://www.youtube.com/watch?v={video_id}"
    return SourceVideo(
        video_id=video_id,
        title=title,
        transcript=transcript,
        url=canonical_url,
    )
