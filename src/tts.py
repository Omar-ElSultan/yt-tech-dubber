"""Free natural Arabic speech synthesis via edge-tts and output file persistence."""

from __future__ import annotations

import asyncio
import re
import tempfile
from pathlib import Path
from typing import Any, Callable

from src.models import (
    DEFAULT_SPEECH_RATE,
    DEFAULT_VOICE_ID,
    MAX_SPEECH_RATE_PCT,
    MIN_SPEECH_RATE_PCT,
    VOICE_PRESETS,
)

_WINDOWS_ILLEGAL_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_RATE_RE = re.compile(r"^([+-]?\d+)%?$")
_TTS_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!؟?\n])\s+")

DEFAULT_TTS_CHUNK_CHARS = 500
DEFAULT_TTS_CONCURRENCY = 1
DEFAULT_TTS_CHUNK_TIMEOUT = 90.0
DEFAULT_TTS_MAX_RETRIES = 3


def format_speech_rate(rate: int | str) -> str:
    """Validate and format speech rate for edge-tts v7 (`^[+-]\\d+%$`, -10%..+30%)."""
    if isinstance(rate, bool):
        raise ValueError("Speech rate must be an integer percentage or percentage string.")
    if isinstance(rate, int):
        pct = rate
    else:
        raw = str(rate).strip()
        match = _RATE_RE.match(raw)
        if not match:
            raise ValueError(
                f"Invalid speech rate {rate!r}. Expected a percentage between "
                f"{MIN_SPEECH_RATE_PCT}% and +{MAX_SPEECH_RATE_PCT}% (e.g. '+5%')."
            )
        pct = int(match.group(1))

    if pct < MIN_SPEECH_RATE_PCT or pct > MAX_SPEECH_RATE_PCT:
        raise ValueError(
            f"Speech rate {pct}% out of supported range "
            f"[{MIN_SPEECH_RATE_PCT}%, +{MAX_SPEECH_RATE_PCT}%]."
        )
    return f"{pct:+d}%"


def resolve_voice(voice: str) -> str:
    """Normalize a voice ID, falling back to DEFAULT_VOICE_ID when blank."""
    cleaned = (voice or "").strip()
    return cleaned or DEFAULT_VOICE_ID


def _slugify_filename(title: str, max_len: int = 72) -> str:
    cleaned = _WINDOWS_ILLEGAL_RE.sub(" ", (title or "").strip())
    cleaned = re.sub(r"\s+", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip("._ ")
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip("._ ")
    return cleaned


def build_output_paths(
    title: str,
    video_id: str,
    output_dir: Path | str = Path("outputs"),
) -> tuple[Path, Path]:
    """Build clean, Windows-safe (.txt, .mp3) output paths inside outputs/."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    safe_title = _slugify_filename(title)
    if not safe_title or safe_title == video_id:
        base_name = video_id
    else:
        base_name = f"{safe_title}_{video_id}"

    return out_dir / f"{base_name}.txt", out_dir / f"{base_name}.mp3"


def split_tts_text(text: str, max_chars: int = DEFAULT_TTS_CHUNK_CHARS) -> list[str]:
    """Split Arabic Dubbing Script into sentence-bounded pieces for fast concurrent TTS."""
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    units = [u.strip() for u in _TTS_SENTENCE_SPLIT_RE.split(cleaned) if u.strip()]
    chunks: list[str] = []
    current = ""
    for unit in units:
        if len(unit) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            words = unit.split()
            word_buf = ""
            for w in words:
                cand = f"{word_buf} {w}" if word_buf else w
                if len(cand) <= max_chars:
                    word_buf = cand
                else:
                    if word_buf:
                        chunks.append(word_buf)
                    word_buf = w
            if word_buf:
                chunks.append(word_buf)
            continue

        candidate = f"{current} {unit}" if current else unit
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = unit

    if current:
        chunks.append(current)
    return chunks


def _default_communicator_factory(text: str, voice: str, *, rate: str) -> Any:
    import edge_tts

    return edge_tts.Communicate(
        text=text,
        voice=voice,
        rate=rate,
        connect_timeout=15,
        receive_timeout=30,
    )


async def _synthesize_piece_bytes(
    piece: str,
    voice: str,
    rate: str,
    factory: Callable[..., Any],
    semaphore: asyncio.Semaphore,
    *,
    max_retries: int = DEFAULT_TTS_MAX_RETRIES,
) -> bytes:
    """Synthesize a single TTS piece to raw MP3 bytes with backoff retry on transient errors."""
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            async with semaphore:
                communicator = factory(piece, voice, rate=rate)
                if callable(getattr(communicator, "stream", None)):
                    buf = bytearray()

                    async def _collect() -> bytes:
                        async for msg in communicator.stream():
                            if msg.get("type") == "audio":
                                buf.extend(msg["data"])
                        return bytes(buf)

                    audio = await asyncio.wait_for(_collect(), timeout=DEFAULT_TTS_CHUNK_TIMEOUT)
                    if audio:
                        return audio
                    raise RuntimeError("edge-tts returned 0 audio bytes for segment.")

                # Fallback for test doubles implementing save() or save_sync()
                with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
                    tmp_path = Path(tmp.name)
                try:
                    if callable(getattr(communicator, "save_sync", None)):
                        await asyncio.to_thread(communicator.save_sync, str(tmp_path))
                    else:
                        await asyncio.wait_for(
                            communicator.save(str(tmp_path)),
                            timeout=DEFAULT_TTS_CHUNK_TIMEOUT,
                        )
                    return tmp_path.read_bytes()
                finally:
                    tmp_path.unlink(missing_ok=True)
        except Exception as exc:
            msg = str(exc).strip() or f"{type(exc).__name__} while synthesizing TTS audio"
            last_exc = RuntimeError(msg) if not str(exc).strip() else exc
            if attempt + 1 < max_retries:
                await asyncio.sleep(1.5 * (attempt + 1))
    assert last_exc is not None
    raise last_exc


async def _synthesize_all_chunks(
    pieces: list[str],
    voice: str,
    rate: str,
    factory: Callable[..., Any],
    max_concurrency: int,
) -> bytes:
    semaphore = asyncio.Semaphore(max(1, max_concurrency))
    if max_concurrency <= 1:
        audio_segments: list[bytes] = []
        for idx, piece in enumerate(pieces):
            if idx > 0:
                await asyncio.sleep(0.35)
            audio_segments.append(
                await _synthesize_piece_bytes(piece, voice, rate, factory, semaphore)
            )
        return b"".join(audio_segments)

    tasks = [
        _synthesize_piece_bytes(piece, voice, rate, factory, semaphore)
        for piece in pieces
    ]
    audio_segments = await asyncio.gather(*tasks)
    return b"".join(audio_segments)


def synthesize_speech(
    text: str,
    output_mp3: Path | str,
    *,
    voice: str = DEFAULT_VOICE_ID,
    rate: int | str = DEFAULT_SPEECH_RATE,
    communicator_factory: Callable[..., Any] | None = None,
    max_chunk_chars: int = DEFAULT_TTS_CHUNK_CHARS,
    max_concurrency: int = DEFAULT_TTS_CONCURRENCY,
) -> Path:
    """Synthesize plain-text Arabic Dubbing Script into an MP3 audio file using edge-tts."""
    cleaned_text = (text or "").strip()
    if not cleaned_text:
        raise ValueError("Cannot synthesize speech from an empty script.")

    formatted_rate = format_speech_rate(rate)
    chosen_voice = resolve_voice(voice)
    mp3_path = Path(output_mp3)
    mp3_path.parent.mkdir(parents=True, exist_ok=True)

    factory = communicator_factory or _default_communicator_factory
    pieces = split_tts_text(cleaned_text, max_chars=max_chunk_chars)

    if len(pieces) == 1:
        communicator = factory(pieces[0], chosen_voice, rate=formatted_rate)
        if callable(getattr(communicator, "save_sync", None)):
            communicator.save_sync(str(mp3_path))
        else:
            asyncio.run(communicator.save(str(mp3_path)))
        return mp3_path

    audio_bytes = asyncio.run(
        _synthesize_all_chunks(pieces, chosen_voice, formatted_rate, factory, max_concurrency)
    )
    mp3_path.write_bytes(audio_bytes)
    return mp3_path


def save_dubbing_output(
    *,
    script_text: str,
    title: str,
    video_id: str,
    output_dir: Path | str = Path("outputs"),
    voice: str = DEFAULT_VOICE_ID,
    rate: int | str = DEFAULT_SPEECH_RATE,
    communicator_factory: Callable[..., Any] | None = None,
) -> tuple[Path, Path]:
    """Validate inputs, synthesize audio (.mp3), and persist the cleaned script (.txt)."""
    cleaned_text = (script_text or "").strip()
    if not cleaned_text:
        raise ValueError("Cannot save dubbing output from an empty script.")
    formatted_rate = format_speech_rate(rate)

    txt_path, mp3_path = build_output_paths(title=title, video_id=video_id, output_dir=output_dir)
    # Persist the validated script before TTS so a transient TTS network failure never loses LLM work.
    txt_path.write_text(cleaned_text, encoding="utf-8")
    synthesize_speech(
        cleaned_text,
        mp3_path,
        voice=voice,
        rate=formatted_rate,
        communicator_factory=communicator_factory,
    )
    return txt_path, mp3_path


def list_voice_choices() -> list[tuple[str, str]]:
    """Return (label, voice_id) tuples for Gradio Dropdowns and CLI help."""
    return [(preset.label, preset.voice_id) for preset in VOICE_PRESETS.values()]
