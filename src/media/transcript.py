"""YouTube URL parsing, title lookup, and timestamped English Transcript cue extraction."""

from __future__ import annotations

import json
import math
import re
from typing import Any, Callable, Iterable
from urllib.parse import parse_qs, quote, urlparse
from urllib.request import Request, urlopen

from src.domain.models import TimedSegment, TranscriptCue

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
_JSON_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL | re.IGNORECASE)
_NO_CAPTIONS_ERROR_NAMES: frozenset[str] = frozenset({"NoTranscriptFound", "TranscriptsDisabled"})

DEFAULT_ENGLISH_LANGUAGES: tuple[str, ...] = ("en", "en-US", "en-GB")
OEMBED_ENDPOINT = "https://www.youtube.com/oembed"


class TranscriptExtractionError(RuntimeError):
    """Raised when an English Transcript cannot be retrieved for a Source Video."""


class NoCaptionsError(TranscriptExtractionError):
    """Raised when a Source Video has no usable English captions available."""


def _is_no_captions_exception(exc: BaseException) -> bool:
    return any(cls.__name__ in _NO_CAPTIONS_ERROR_NAMES for cls in type(exc).__mro__)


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


def _extract_snippet_float(snippet: Any, field_name: str, default: float = 0.0) -> float:
    raw = snippet.get(field_name, default) if isinstance(snippet, dict) else getattr(snippet, field_name, default)
    try:
        val = float(raw)
        return val if val >= 0.0 else default
    except (TypeError, ValueError):
        return default


def _clean_cue_text(raw_text: str) -> str:
    cleaned = _NOISE_CUE_RE.sub(" ", raw_text or "")
    return re.sub(r"\s+", " ", cleaned).strip()


def _normalize_transcript_cues(snippets: Iterable[Any]) -> list[TranscriptCue]:
    cues: list[TranscriptCue] = []
    for snippet in snippets:
        cleaned = _clean_cue_text(_extract_snippet_text(snippet))
        if not cleaned:
            continue
        start = _extract_snippet_float(snippet, "start", 0.0)
        duration = _extract_snippet_float(snippet, "duration", 0.0)
        cues.append(TranscriptCue(text=cleaned, start=start, duration=duration))
    cues.sort(key=lambda c: c.start)
    return cues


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


def fetch_transcript_cues(
    video_id: str,
    *,
    languages: tuple[str, ...] = DEFAULT_ENGLISH_LANGUAGES,
    api_cls: Any = None,
) -> list[TranscriptCue]:
    """Fetch timestamped English TranscriptCues for real-time synced dubbing."""
    if api_cls is None:
        from youtube_transcript_api import YouTubeTranscriptApi

        api_cls = YouTubeTranscriptApi

    try:
        snippets = _fetch_raw_snippets(video_id, languages, api_cls)
    except TranscriptExtractionError:
        raise
    except Exception as exc:
        if _is_no_captions_exception(exc):
            raise NoCaptionsError(
                f"No English captions available for video '{video_id}': {exc}"
            ) from exc
        raise TranscriptExtractionError(
            f"Failed to fetch English transcript for video '{video_id}': {exc}"
        ) from exc

    cues = _normalize_transcript_cues(snippets)
    if not cues:
        raise NoCaptionsError(f"English transcript for video '{video_id}' is empty.")
    return cues


def build_transcription_response_schema() -> Any:
    """Return the google-genai structured output Schema for [{start, duration, text}] cues."""
    from google.genai import types

    return types.Schema(
        type=types.Type.ARRAY,
        items=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "start": types.Schema(type=types.Type.NUMBER),
                "duration": types.Schema(type=types.Type.NUMBER),
                "text": types.Schema(type=types.Type.STRING),
            },
            required=["start", "duration", "text"],
        ),
    )


def _require_finite_number(value: Any, *, field_name: str, index: int) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TranscriptExtractionError(
            f"Transcription cue {index} field '{field_name}' must be a number, got {type(value).__name__}."
        )
    num = float(value)
    if not math.isfinite(num):
        raise TranscriptExtractionError(
            f"Transcription cue {index} field '{field_name}' must be finite."
        )
    return num


def parse_transcription_cues_json(raw_json: str) -> list[TranscriptCue]:
    """Parse and strictly validate Gemini JSON transcription output [{start, duration, text}]."""
    payload_str = (raw_json or "").strip()
    if not payload_str:
        raise TranscriptExtractionError("Gemini audio transcription returned empty JSON.")

    fence_match = _JSON_FENCE_RE.match(payload_str)
    if fence_match:
        payload_str = fence_match.group(1).strip()

    try:
        parsed = json.loads(payload_str)
    except json.JSONDecodeError as exc:
        raise TranscriptExtractionError(
            f"Gemini audio transcription returned invalid JSON: {exc}"
        ) from exc

    if not isinstance(parsed, list) or not parsed:
        raise TranscriptExtractionError(
            "Gemini audio transcription JSON must be a non-empty list of cues."
        )

    cues: list[TranscriptCue] = []
    prev_start: float | None = None

    for idx, item in enumerate(parsed):
        if not isinstance(item, dict):
            raise TranscriptExtractionError(
                f"Transcription cue {idx} must be a JSON object."
            )
        if "start" not in item or "duration" not in item or "text" not in item:
            raise TranscriptExtractionError(
                f"Transcription cue {idx} missing required keys (start, duration, text)."
            )

        start = _require_finite_number(item["start"], field_name="start", index=idx)
        duration = _require_finite_number(item["duration"], field_name="duration", index=idx)

        if start < 0.0:
            raise TranscriptExtractionError(
                f"Transcription cue {idx} has negative start timestamp ({start})."
            )
        if duration <= 0.0:
            raise TranscriptExtractionError(
                f"Transcription cue {idx} has non-positive duration ({duration})."
            )
        if prev_start is not None and start < prev_start:
            raise TranscriptExtractionError(
                f"Transcription cue {idx} has non-monotonic timestamp ({start} < {prev_start})."
            )
        prev_start = start

        raw_text = item["text"]
        if not isinstance(raw_text, str):
            raise TranscriptExtractionError(
                f"Transcription cue {idx} field 'text' must be a string."
            )
        cleaned = _clean_cue_text(raw_text)
        if not cleaned:
            continue

        cues.append(TranscriptCue(text=cleaned, start=start, duration=duration))

    if not cues:
        raise TranscriptExtractionError(
            "Gemini audio transcription JSON contained no usable speech cues."
        )
    return cues


def group_cues_into_segments(
    cues: list[TranscriptCue],
    *,
    min_window_sec: float = 14.0,
    max_window_sec: float = 24.0,
    max_chars: int = 550,
    silence_gap_sec: float = 2.5,
) -> list[TimedSegment]:
    """Group timestamped TranscriptCues into natural ~14-24s speech windows for live dubbing."""
    if not cues:
        return []
    if min_window_sec <= 0 or max_window_sec < min_window_sec:
        raise ValueError("Window bounds must satisfy 0 < min_window_sec <= max_window_sec.")
    if max_chars <= 0:
        raise ValueError("max_chars must be positive.")

    ordered = sorted(cues, key=lambda c: c.start)
    raw_groups: list[tuple[float, float, list[str]]] = []

    buf_texts: list[str] = []
    buf_chars = 0
    win_start = ordered[0].start
    win_end = ordered[0].end if ordered[0].end > ordered[0].start else ordered[0].start + 2.0

    def _flush() -> None:
        nonlocal buf_texts, buf_chars
        if buf_texts:
            merged = re.sub(r"\s+", " ", " ".join(buf_texts)).strip()
            if merged:
                raw_groups.append((win_start, max(win_end, win_start + 1.0), [merged]))
            buf_texts = []
            buf_chars = 0

    for idx, cue in enumerate(ordered):
        cue_end = cue.end if cue.end > cue.start else cue.start + max(1.5, len(cue.text) / 14.0)

        if not buf_texts:
            win_start = cue.start
            win_end = cue_end
            buf_texts = [cue.text]
            buf_chars = len(cue.text)
        else:
            gap = cue.start - win_end
            projected_span = cue_end - win_start
            projected_chars = buf_chars + 1 + len(cue.text)
            prev_ended_sentence = bool(re.search(r"[.!?]$", buf_texts[-1]))
            current_span = win_end - win_start

            should_split_before = (
                (gap >= silence_gap_sec and current_span >= 4.0)
                or projected_span > max_window_sec
                or projected_chars > max_chars
                or (prev_ended_sentence and current_span >= min_window_sec)
            )
            if should_split_before:
                _flush()
                win_start = cue.start
                win_end = cue_end
                buf_texts = [cue.text]
                buf_chars = len(cue.text)
            else:
                buf_texts.append(cue.text)
                buf_chars = projected_chars
                win_end = max(win_end, cue_end)

        # If this cue ends a sentence and we've already reached min_window_sec, flush cleanly
        if idx + 1 < len(ordered):
            cur_span = win_end - win_start
            if cur_span >= min_window_sec and re.search(r"[.!?]$", cue.text):
                _flush()

    _flush()

    # Ensure strictly monotonic non-overlapping segment boundaries
    segments: list[TimedSegment] = []
    for i, (start, end, texts) in enumerate(raw_groups):
        if i + 1 < len(raw_groups):
            next_start = raw_groups[i + 1][0]
            if next_start > start:
                end = min(end, next_start)
        end = max(end, start + 0.5)
        segments.append(
            TimedSegment(
                index=i,
                start=round(start, 3),
                end=round(end, 3),
                text=texts[0],
            )
        )
    return segments
