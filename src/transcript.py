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
    """Extract and validate an 11-character YouTube video ID from any YouTube URL format."""
    raw = (url_or_id or "").strip()
    if not raw:
        raise ValueError("YouTube URL cannot be empty.")

    if _VIDEO_ID_RE.match(raw):
        return raw

    candidate = raw if "://" in raw else f"https://{raw}"
    parsed = urlparse(candidate)
    host = (parsed.hostname or "").lower()
    if host not in _YOUTUBE_HOSTS:
        raise ValueError(f"Unsupported URL host '{host}': expected a YouTube URL.")

    path_parts = [part for part in parsed.path.split("/") if part]
    video_id: str | None = None

    if host.endswith("youtu.be"):
        if path_parts:
            video_id = path_parts[0]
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
    """Fetch the Source Video title via oEmbed (no API key needed); fall back to video_id."""
    fetcher = http_get_json or _default_http_get_json
    watch_url = quote(f"https://www.youtube.com/watch?v={video_id}", safe="")
    oembed_url = f"{OEMBED_ENDPOINT}?url={watch_url}&format=json"
    try:
        payload = fetcher(oembed_url, timeout)
        raw_title = payload.get("title") if isinstance(payload, dict) else None
        title = str(raw_title).strip() if raw_title is not None else ""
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


def _find_any_english_track(transcript_list: Any) -> Iterable[Any] | None:
    """Fallback for regional or auto-generated English tracks (e.g. en-AU, en-CA, en-orig)."""
    for track in transcript_list:
        lang_code = str(getattr(track, "language_code", "") or "").lower()
        if lang_code == "en" or lang_code.startswith("en-"):
            return track.fetch()
    return None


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
            if callable(getattr(api, "list", None)) and type(fetch_err).__name__ == "NoTranscriptFound":
                try:
                    fallback = _find_any_english_track(api.list(video_id))
                    if fallback is not None:
                        return fallback
                except Exception:
                    pass
            raise fetch_err

    # Fallback to legacy static API (`YouTubeTranscriptApi.get_transcript(...)`)
    if callable(getattr(api_cls, "get_transcript", None)):
        try:
            return api_cls.get_transcript(video_id, languages=lang_list)
        except Exception as legacy_err:
            if callable(getattr(api_cls, "list_transcripts", None)) and type(legacy_err).__name__ == "NoTranscriptFound":
                try:
                    fallback = _find_any_english_track(api_cls.list_transcripts(video_id))
                    if fallback is not None:
                        return fallback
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
    """Fetch and normalize the English Transcript for a Source Video ID."""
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


def _pack_units(
    units: Iterable[str],
    max_chars: int,
    *,
    on_oversized: Callable[[str], list[str]],
) -> list[str]:
    """Greedily pack text units into bounded chunks, delegating oversized items."""
    packed: list[str] = []
    current = ""
    for unit in units:
        if len(unit) > max_chars:
            if current:
                packed.append(current)
                current = ""
            packed.extend(on_oversized(unit))
            continue

        candidate = f"{current} {unit}" if current else unit
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                packed.append(current)
            current = unit

    if current:
        packed.append(current)
    return packed


def _hard_split(word: str, max_chars: int) -> list[str]:
    return [word[i : i + max_chars] for i in range(0, len(word), max_chars)]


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
    return _pack_units(
        sentences,
        max_chars,
        on_oversized=lambda sentence: _pack_units(
            sentence.split(),
            max_chars,
            on_oversized=lambda word: _hard_split(word, max_chars),
        ),
    )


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
