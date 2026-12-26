"""Arabic speech synthesis via Gemini Native TTS (primary) and edge-tts (fallback)."""

from __future__ import annotations

import asyncio
import os
import random
import re
import shutil
import subprocess
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Any, Callable

from src.diagnostics import log_event, log_issue
from src.models import (
    ArabicStyle,
    DEFAULT_EDGE_VOICE_ID,
    DEFAULT_GEMINI_VOICE_ID,
    DEFAULT_SPEECH_RATE,
    DEFAULT_VOICE_ID,
    EDGE_VOICE_PRESETS,
    GEMINI_VOICE_PRESETS,
    MAX_SPEECH_RATE_PCT,
    MIN_SPEECH_RATE_PCT,
    TTSEngine,
    VOICE_PRESETS,
)
from src import paths as _paths
from src.secrets_store import load_app_env

_WINDOWS_ILLEGAL_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_RATE_RE = re.compile(r"^([+-]?\d+)%?$")
_TTS_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!؟?\n])\s+")

DEFAULT_TTS_CHUNK_CHARS = 500
DEFAULT_GEMINI_TTS_CHUNK_CHARS = 1800
DEFAULT_TTS_CONCURRENCY = 1
DEFAULT_TTS_CHUNK_TIMEOUT = 90.0
DEFAULT_TTS_MAX_RETRIES = 4

DEFAULT_GEMINI_TTS_MODEL = "gemini-2.5-flash-preview-tts"
GEMINI_TTS_FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-2.5-flash-preview-tts",
    "gemini-3.8-flash-tts",
)
GEMINI_PCM_SAMPLE_RATE = 24000

# Strictly preserve speaker gender across fallback voices so a video never flips male <-> female.
EDGE_VOICE_FALLBACKS: dict[str, tuple[str, ...]] = {
    "ar-EG-ShakirNeural": (
        "ar-EG-ShakirNeural",
        "ar-AE-HamdanNeural",
        "ar-SA-HamedNeural",
    ),
    "ar-AE-HamdanNeural": (
        "ar-AE-HamdanNeural",
        "ar-SA-HamedNeural",
        "ar-EG-ShakirNeural",
    ),
    "ar-SA-HamedNeural": (
        "ar-SA-HamedNeural",
        "ar-AE-HamdanNeural",
        "ar-EG-ShakirNeural",
    ),
    "ar-EG-SalmaNeural": (
        "ar-EG-SalmaNeural",
        "ar-SA-ZariyahNeural",
    ),
    "ar-SA-ZariyahNeural": (
        "ar-SA-ZariyahNeural",
        "ar-EG-SalmaNeural",
    ),
}

_BASE_EDGE_PACE_GAP = 0.40
_MAX_EDGE_PACE_GAP = 2.5
_EDGE_PACE_LOCK = threading.Lock()
_edge_next_allowed_ts = 0.0
_edge_adaptive_gap = _BASE_EDGE_PACE_GAP

_GEMINI_COOLDOWN_LOCK = threading.Lock()
_gemini_tts_cooldown_until = 0.0

_CONTROL_BIDI_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff\x00-\x1f]")
_FANCY_PUNCT_RE = re.compile(r"[—–“”‘’•·…]")
_NON_SIMPLE_TTS_CHARS_RE = re.compile(r"[^\u0600-\u06ffA-Za-z0-9\s.,!?،؟:\-]")
_RETRY_DELAY_RE = re.compile(
    r"(?:retryDelay['\":\s]+|retry in\s+)(\d+(?:\.\d+)?)s",
    re.IGNORECASE,
)


def reset_tts_runtime_state() -> None:
    """Reset adaptive Edge pacing and Gemini cooldown timers (e.g. after updating API keys)."""
    global _edge_next_allowed_ts, _edge_adaptive_gap, _gemini_tts_cooldown_until
    with _EDGE_PACE_LOCK:
        _edge_next_allowed_ts = 0.0
        _edge_adaptive_gap = _BASE_EDGE_PACE_GAP
    with _GEMINI_COOLDOWN_LOCK:
        _gemini_tts_cooldown_until = 0.0


def _edge_voice_candidates(primary_voice: str) -> list[str]:
    if primary_voice in EDGE_VOICE_FALLBACKS:
        return list(EDGE_VOICE_FALLBACKS[primary_voice])
    defaults = (
        "ar-AE-HamdanNeural",
        "ar-SA-HamedNeural",
        "ar-EG-ShakirNeural",
    )
    return [primary_voice] + [v for v in defaults if v != primary_voice]


def _wait_edge_pace() -> None:
    global _edge_next_allowed_ts
    with _EDGE_PACE_LOCK:
        now = time.monotonic()
        wait_for = max(0.0, _edge_next_allowed_ts - now)
        _edge_next_allowed_ts = max(now, _edge_next_allowed_ts) + _edge_adaptive_gap
    if wait_for > 0:
        time.sleep(wait_for)


def _bump_edge_pace(hit_rate_limit: bool) -> None:
    global _edge_next_allowed_ts, _edge_adaptive_gap
    with _EDGE_PACE_LOCK:
        if hit_rate_limit:
            _edge_adaptive_gap = min(_MAX_EDGE_PACE_GAP, max(1.2, _edge_adaptive_gap * 1.5))
            _edge_next_allowed_ts = max(_edge_next_allowed_ts, time.monotonic() + _edge_adaptive_gap)
        else:
            _edge_adaptive_gap = max(_BASE_EDGE_PACE_GAP, _edge_adaptive_gap * 0.85)


def _simplify_tts_text(text: str) -> str:
    raw = (text or "").strip()
    if not raw:
        return ""
    cleaned = _CONTROL_BIDI_RE.sub("", raw)
    cleaned = _FANCY_PUNCT_RE.sub(" ", cleaned)
    cleaned = _NON_SIMPLE_TTS_CHARS_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned or raw


def _is_edge_connection_or_rate_error(exc: Exception) -> bool:
    haystack = f"{type(exc).__name__} {exc}".lower()
    markers = (
        "1006",
        "connectionclosedbeforeaudio",
        "noaudioreceived",
        "incompleteaudio",
        "websocket",
        "rate limit",
        "timed out",
        "timeout",
        "429",
        "503",
        "403",
        "clienterror",
        "closed the connection",
    )
    return any(m in haystack for m in markers)


def _format_edge_failure_message(exc: Exception) -> str:
    if _is_edge_connection_or_rate_error(exc):
        return (
            "تعذّر توليد الصوت عبر Microsoft Edge TTS بعد عدة محاولات وتبديل الأصوات "
            "بسبب ضغط أو حظر مؤقت على الخدمة (close code 1006). "
            "أضف مفتاح Google Gemini المجاني من الإعدادات لصوت مصري أثبت، "
            "أو اضغط «إعادة المحاولة» بعد دقيقة — المقاطع المنجزة محفوظة ولن تُعاد من الصفر."
        )
    return str(exc).strip() or type(exc).__name__


def _is_gemini_hard_quota_or_auth_error(exc: Exception) -> bool:
    haystack = f"{type(exc).__name__} {exc}".lower()
    markers = (
        "api_key_invalid",
        "permission_denied",
        "unauthenticated",
        "401",
        "403",
        "generaterequestsperday",
        "per_day",
        "per day",
        "daily",
    )
    return any(m in haystack for m in markers)


def _is_gemini_transient_error(exc: Exception) -> bool:
    haystack = f"{type(exc).__name__} {exc}".lower()
    markers = (
        "429",
        "resource_exhausted",
        "503",
        "unavailable",
        "deadline_exceeded",
        "500",
        "internal",
        "timeout",
        "timed out",
        "connection",
    )
    return any(m in haystack for m in markers)


def _parse_retry_delay_seconds(exc: Exception) -> float | None:
    match = _RETRY_DELAY_RE.search(str(exc))
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def parse_speech_rate_pct(rate: int | str) -> int:
    """Validate and return integer speech rate percentage in [-10, +30]."""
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
    return pct


def format_speech_rate(rate: int | str) -> str:
    """Validate and format speech rate for edge-tts v7 (`^[+-]\\d+%$`, -10%..+30%)."""
    pct = parse_speech_rate_pct(rate)
    return f"{pct:+d}%"


_GEMINI_FEMALE_VOICES = frozenset({"Kore", "Aoede"})


def resolve_voice(voice: str, *, engine: TTSEngine = TTSEngine.EDGE) -> str:
    """Normalize a voice ID to match the active TTS engine and preserve speaker gender."""
    cleaned = (voice or "").strip()
    if engine == TTSEngine.GEMINI:
        if cleaned in GEMINI_VOICE_PRESETS:
            return cleaned
        if cleaned and not cleaned.startswith("ar-"):
            return cleaned
        return DEFAULT_GEMINI_VOICE_ID
    if cleaned in EDGE_VOICE_PRESETS or cleaned.startswith("ar-"):
        return cleaned
    if cleaned in _GEMINI_FEMALE_VOICES:
        return "ar-EG-SalmaNeural"
    return DEFAULT_EDGE_VOICE_ID


def slugify_filename(title: str, max_len: int = 72) -> str:
    """Convert an arbitrary video title into a clean, Windows-safe filename stem."""
    cleaned = _WINDOWS_ILLEGAL_RE.sub(" ", (title or "").strip())
    cleaned = re.sub(r"\s+", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip("._ ")
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip("._ ")
    return cleaned


_slugify_filename = slugify_filename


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
    """Split Arabic Dubbing Script into sentence-bounded pieces for TTS synthesis."""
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


# ---------------------------------------------------------------------------
# Gemini Native TTS (Authentic Egyptian Arabic + native English code-switching)
# ---------------------------------------------------------------------------


def _build_gemini_tts_contents(piece: str, model: str, style: ArabicStyle) -> str:
    """Apply natural style framing for Gemini 2.5 TTS; keep raw text for 3.8 TTS."""
    if "2.5" not in model:
        return piece
    if style == ArabicStyle.EGYPTIAN:
        return (
            "Speak naturally like a charismatic Egyptian tech podcaster in authentic spoken "
            "Egyptian Arabic (عامية مصرية طبيعية وواضحة), pronouncing every English technical "
            f"term in crisp natural English:\n\n{piece}"
        )
    return (
        "Speak naturally like a clear, engaging Arabic technical podcast narrator in smooth "
        "Modern Standard Arabic (فصحى بسيطة وسلسة), pronouncing every English technical term "
        f"in crisp natural English:\n\n{piece}"
    )


def _encode_pcm_to_audio(
    pcm_bytes: bytes,
    output_mp3: Path,
    *,
    rate_pct: int = 0,
    ffmpeg_bin: str | None = None,
) -> Path:
    """Encode 24kHz 16-bit mono PCM bytes to MP3 via ffmpeg (or WAV fallback if ffmpeg missing)."""
    ffmpeg = ffmpeg_bin or shutil.which("ffmpeg")
    if ffmpeg:
        cmd = [
            ffmpeg,
            "-y",
            "-f",
            "s16le",
            "-ar",
            str(GEMINI_PCM_SAMPLE_RATE),
            "-ac",
            "1",
            "-i",
            "-",
        ]
        if rate_pct != 0:
            tempo = max(0.5, min(2.0, 1.0 + (rate_pct / 100.0)))
            cmd.extend(["-filter:a", f"atempo={tempo:.3f}"])
        cmd.extend(["-codec:a", "libmp3lame", "-qscale:a", "2", str(output_mp3)])
        subprocess.run(
            cmd,
            input=pcm_bytes,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return output_mp3

    wav_path = output_mp3.with_suffix(".wav")
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(GEMINI_PCM_SAMPLE_RATE)
        wf.writeframes(pcm_bytes)
    return wav_path


def synthesize_speech_gemini(
    text: str,
    output_mp3: Path | str,
    *,
    voice: str = DEFAULT_GEMINI_VOICE_ID,
    rate: int | str = DEFAULT_SPEECH_RATE,
    style: ArabicStyle = ArabicStyle.EGYPTIAN,
    api_key: str | None = None,
    model: str | None = None,
    client: Any = None,
    max_chunk_chars: int = DEFAULT_GEMINI_TTS_CHUNK_CHARS,
    max_retries: int = 3,
    retry_base_delay: float | None = None,
    result_meta: dict[str, str] | None = None,
) -> Path:
    """Synthesize natural Egyptian/MSA Arabic + crisp English tech terms via Gemini Native TTS."""
    from google import genai
    from google.genai import types

    cleaned_text = (text or "").strip()
    if not cleaned_text:
        raise ValueError("Cannot synthesize speech from an empty script.")

    rate_pct = parse_speech_rate_pct(rate)
    chosen_voice = resolve_voice(voice, engine=TTSEngine.GEMINI)
    mp3_path = Path(output_mp3)
    mp3_path.parent.mkdir(parents=True, exist_ok=True)

    effective_retry_delay = (
        (2.0 if client is None else 0.0) if retry_base_delay is None else retry_base_delay
    )

    if client is None:
        load_app_env(env_path=_paths.get_env_file_path(), override=False)
        key = (api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not configured for Gemini Native TTS.")
        client = genai.Client(api_key=key, http_options={"api_version": "v1beta"})

    primary_model = (model or os.environ.get("GEMINI_TTS_MODEL") or DEFAULT_GEMINI_TTS_MODEL).strip()
    model_chain = [primary_model] + [m for m in GEMINI_TTS_FALLBACK_MODELS if m != primary_model]
    lang_code = "ar-EG" if style == ArabicStyle.EGYPTIAN else "ar-XA"

    pieces = split_tts_text(cleaned_text, max_chars=max_chunk_chars)
    pcm_buffer = bytearray()
    winning_model = primary_model

    for piece in pieces:
        piece_pcm: bytes | None = None
        last_err: Exception | None = None
        for candidate_model in model_chain:
            contents = _build_gemini_tts_contents(piece, candidate_model, style)
            for attempt in range(max(0, max_retries) + 1):
                try:
                    response = client.models.generate_content(
                        model=candidate_model,
                        contents=contents,
                        config=types.GenerateContentConfig(
                            response_modalities=["AUDIO"],
                            speech_config=types.SpeechConfig(
                                language_code=lang_code,
                                voice_config=types.VoiceConfig(
                                    prebuilt_voice_config=types.PrebuiltVoiceConfig(
                                        voice_name=chosen_voice
                                    )
                                ),
                            ),
                        ),
                    )
                    candidates = getattr(response, "candidates", None) or []
                    parts = getattr(candidates[0].content, "parts", None) if candidates else None
                    inline = getattr(parts[0], "inline_data", None) if parts else None
                    data = getattr(inline, "data", None)
                    if not data:
                        raise RuntimeError(f"Gemini TTS ({candidate_model}) returned empty audio data.")
                    piece_pcm = data
                    winning_model = candidate_model
                    break
                except Exception as exc:
                    last_err = exc
                    if _is_gemini_hard_quota_or_auth_error(exc):
                        log_event(
                            "tts_gemini",
                            f"Gemini hard quota/auth error on {candidate_model}: {exc}",
                            level="WARNING",
                        )
                        break
                    if _is_gemini_transient_error(exc) and attempt < max_retries:
                        if effective_retry_delay > 0:
                            parsed_delay = _parse_retry_delay_seconds(exc)
                            delay = (
                                parsed_delay
                                if (parsed_delay is not None and parsed_delay <= 25.0)
                                else effective_retry_delay * (attempt + 1) + random.uniform(0.1, 0.6)
                            )
                            time.sleep(delay)
                        continue
                    break
            if piece_pcm is not None:
                break
        if piece_pcm is None:
            assert last_err is not None
            err = RuntimeError(f"Gemini Native TTS failed: {last_err}")
            log_issue("tts_gemini", str(err), exc=last_err, context={"voice": chosen_voice})
            raise err from last_err
        pcm_buffer.extend(piece_pcm)

    if result_meta is not None:
        result_meta["engine"] = TTSEngine.GEMINI.value
        result_meta["voice"] = chosen_voice
        result_meta["model"] = winning_model

    return _encode_pcm_to_audio(bytes(pcm_buffer), mp3_path, rate_pct=rate_pct)


# ---------------------------------------------------------------------------
# Microsoft Edge TTS (Free fallback, zero API keys required)
# ---------------------------------------------------------------------------


def _default_communicator_factory(text: str, voice: str, *, rate: str) -> Any:
    import edge_tts

    return edge_tts.Communicate(
        text=text,
        voice=voice,
        rate=rate,
        connect_timeout=15,
        receive_timeout=45,
        max_retries=1,
        retry_delay=1.5,
    )


async def _synthesize_piece_bytes(
    piece: str,
    voice_candidates: list[str],
    rate: str,
    factory: Callable[..., Any],
    semaphore: asyncio.Semaphore,
    *,
    is_real_edge: bool = False,
    primary_retries: int = DEFAULT_TTS_MAX_RETRIES,
    fallback_retries: int = 2,
    retry_base_delay: float | None = None,
) -> tuple[bytes, str]:
    """Synthesize one edge-tts piece with pacing, retries, text cleanup, and voice failover."""
    effective_delay = (
        (1.2 if is_real_edge else 0.0) if retry_base_delay is None else retry_base_delay
    )
    last_exc: Exception | None = None
    last_was_conn_or_no_audio = False
    _retry_delays = (1.2, 2.4, 4.2)

    for voice_idx, candidate_voice in enumerate(voice_candidates[:4]):
        attempts = max(1, primary_retries if voice_idx == 0 else fallback_retries)
        if voice_idx > 0:
            log_event(
                "tts_edge",
                f"Switching Edge voice {voice_candidates[0]} -> {candidate_voice} after retries",
                level="WARNING",
            )
        for attempt in range(attempts):
            if is_real_edge:
                await asyncio.to_thread(_wait_edge_pace)
            piece_text = (
                _simplify_tts_text(piece)
                if (attempt >= 1 and last_was_conn_or_no_audio)
                else piece
            )
            try:
                async with semaphore:
                    communicator = factory(piece_text, candidate_voice, rate=rate)
                    if callable(getattr(communicator, "stream", None)):
                        buf = bytearray()

                        async def _collect() -> bytes:
                            async for msg in communicator.stream():
                                if msg.get("type") == "audio":
                                    buf.extend(msg["data"])
                            return bytes(buf)

                        audio = await asyncio.wait_for(_collect(), timeout=DEFAULT_TTS_CHUNK_TIMEOUT)
                        if audio:
                            if is_real_edge:
                                _bump_edge_pace(False)
                            return audio, candidate_voice
                        raise RuntimeError("edge-tts returned 0 audio bytes for segment.")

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
                        audio = tmp_path.read_bytes()
                        if not audio:
                            raise RuntimeError("edge-tts returned 0 audio bytes for segment.")
                        if is_real_edge:
                            _bump_edge_pace(False)
                        return audio, candidate_voice
                    finally:
                        tmp_path.unlink(missing_ok=True)
            except Exception as exc:
                msg = str(exc).strip() or f"{type(exc).__name__} while synthesizing TTS audio"
                last_exc = RuntimeError(msg) if not str(exc).strip() else exc
                last_was_conn_or_no_audio = _is_edge_connection_or_rate_error(last_exc)
                if is_real_edge and last_was_conn_or_no_audio:
                    _bump_edge_pace(True)
                if attempt + 1 < attempts and effective_delay > 0:
                    base_wait = (
                        _retry_delays[attempt]
                        if (is_real_edge and attempt < len(_retry_delays))
                        else effective_delay * (1.8 ** attempt)
                    )
                    await asyncio.sleep(base_wait + random.uniform(0.15, 0.55))

    assert last_exc is not None
    if _is_edge_connection_or_rate_error(last_exc):
        friendly = _format_edge_failure_message(last_exc)
        log_issue("tts_edge", friendly, exc=last_exc, context={"primary_voice": voice_candidates[0]})
        raise RuntimeError(friendly) from last_exc
    log_issue("tts_edge", str(last_exc), exc=last_exc, context={"primary_voice": voice_candidates[0]})
    raise last_exc


async def _synthesize_all_chunks(
    pieces: list[str],
    voice: str,
    rate: str,
    factory: Callable[..., Any],
    max_concurrency: int,
    *,
    is_real_edge: bool = False,
) -> tuple[bytes, str]:
    semaphore = asyncio.Semaphore(max(1, max_concurrency))
    candidates = _edge_voice_candidates(voice)
    if max_concurrency <= 1:
        active_voice = voice
        audio_segments: list[bytes] = []
        for idx, piece in enumerate(pieces):
            if idx > 0:
                await asyncio.sleep(0.25)
            ordered = [active_voice] + [v for v in candidates if v != active_voice]
            seg_audio, winning_voice = await _synthesize_piece_bytes(
                piece,
                ordered,
                rate,
                factory,
                semaphore,
                is_real_edge=is_real_edge,
            )
            active_voice = winning_voice
            audio_segments.append(seg_audio)
        return b"".join(audio_segments), active_voice

    tasks = [
        _synthesize_piece_bytes(
            piece,
            candidates,
            rate,
            factory,
            semaphore,
            is_real_edge=is_real_edge,
        )
        for piece in pieces
    ]
    results = await asyncio.gather(*tasks)
    winning_voice = results[0][1] if results else voice
    return b"".join(audio for audio, _voice in results), winning_voice


def synthesize_speech_edge(
    text: str,
    output_mp3: Path | str,
    *,
    voice: str = DEFAULT_EDGE_VOICE_ID,
    rate: int | str = DEFAULT_SPEECH_RATE,
    communicator_factory: Callable[..., Any] | None = None,
    max_chunk_chars: int = DEFAULT_TTS_CHUNK_CHARS,
    max_concurrency: int = DEFAULT_TTS_CONCURRENCY,
    result_meta: dict[str, str] | None = None,
) -> Path:
    """Synthesize plain-text Arabic Dubbing Script into an MP3 file using edge-tts."""
    cleaned_text = (text or "").strip()
    if not cleaned_text:
        raise ValueError("Cannot synthesize speech from an empty script.")

    formatted_rate = format_speech_rate(rate)
    chosen_voice = resolve_voice(voice, engine=TTSEngine.EDGE)
    mp3_path = Path(output_mp3)
    mp3_path.parent.mkdir(parents=True, exist_ok=True)

    is_real_edge = communicator_factory is None
    factory = communicator_factory or _default_communicator_factory
    pieces = split_tts_text(cleaned_text, max_chars=max_chunk_chars)

    audio_bytes, winning_voice = asyncio.run(
        _synthesize_all_chunks(
            pieces,
            chosen_voice,
            formatted_rate,
            factory,
            max_concurrency,
            is_real_edge=is_real_edge,
        )
    )
    mp3_path.write_bytes(audio_bytes)
    if result_meta is not None:
        result_meta["engine"] = TTSEngine.EDGE.value
        result_meta["voice"] = winning_voice
    return mp3_path


def _has_gemini_api_key() -> bool:
    load_app_env(env_path=_paths.get_env_file_path(), override=False)
    return bool((os.environ.get("GEMINI_API_KEY") or "").strip())


def _should_use_gemini(
    tts_engine: TTSEngine,
    voice: str,
    *,
    gemini_client: Any = None,
    communicator_factory: Callable[..., Any] | None = None,
) -> bool:
    if tts_engine == TTSEngine.GEMINI:
        return True
    if tts_engine == TTSEngine.EDGE:
        return False
    # AUTO mode: if caller injected an edge communicator_factory explicitly (e.g. unit tests),
    # honor it unless a Gemini client was also injected.
    if communicator_factory is not None and gemini_client is None:
        return False
    if voice in EDGE_VOICE_PRESETS or voice.startswith("ar-"):
        return False
    return gemini_client is not None or _has_gemini_api_key()


def synthesize_speech(
    text: str,
    output_mp3: Path | str,
    *,
    voice: str = DEFAULT_VOICE_ID,
    rate: int | str = DEFAULT_SPEECH_RATE,
    tts_engine: TTSEngine = TTSEngine.AUTO,
    style: ArabicStyle = ArabicStyle.EGYPTIAN,
    communicator_factory: Callable[..., Any] | None = None,
    gemini_client: Any = None,
    max_chunk_chars: int | None = None,
    max_concurrency: int = DEFAULT_TTS_CONCURRENCY,
    preferred_model: str | None = None,
    result_meta: dict[str, str] | None = None,
) -> Path:
    """Unified TTS entry point: Gemini Native TTS (studio Egyptian Arabic) with edge-tts fallback."""
    global _gemini_tts_cooldown_until
    if _should_use_gemini(
        tts_engine,
        voice,
        gemini_client=gemini_client,
        communicator_factory=communicator_factory,
    ):
        in_cooldown = False
        if tts_engine == TTSEngine.AUTO and gemini_client is None:
            with _GEMINI_COOLDOWN_LOCK:
                in_cooldown = time.monotonic() < _gemini_tts_cooldown_until

        if in_cooldown:
            return synthesize_speech_edge(
                text,
                output_mp3,
                voice=voice,
                rate=rate,
                communicator_factory=communicator_factory,
                max_chunk_chars=max_chunk_chars or DEFAULT_TTS_CHUNK_CHARS,
                max_concurrency=max_concurrency,
                result_meta=result_meta,
            )

        try:
            return synthesize_speech_gemini(
                text,
                output_mp3,
                voice=voice,
                rate=rate,
                style=style,
                model=preferred_model,
                client=gemini_client,
                max_chunk_chars=max_chunk_chars or DEFAULT_GEMINI_TTS_CHUNK_CHARS,
                result_meta=result_meta,
            )
        except Exception as exc:
            if tts_engine == TTSEngine.GEMINI:
                raise
            log_event(
                "tts",
                f"Gemini TTS failed in AUTO mode; falling back to Edge TTS: {exc}",
                level="WARNING",
            )
            if gemini_client is None:
                if _is_gemini_hard_quota_or_auth_error(exc):
                    with _GEMINI_COOLDOWN_LOCK:
                        _gemini_tts_cooldown_until = time.monotonic() + 180.0
                elif _is_gemini_transient_error(exc):
                    with _GEMINI_COOLDOWN_LOCK:
                        _gemini_tts_cooldown_until = time.monotonic() + 60.0
            # AUTO mode falls back gracefully to edge-tts
            return synthesize_speech_edge(
                text,
                output_mp3,
                voice=voice,
                rate=rate,
                communicator_factory=communicator_factory,
                max_chunk_chars=max_chunk_chars or DEFAULT_TTS_CHUNK_CHARS,
                max_concurrency=max_concurrency,
                result_meta=result_meta,
            )

    return synthesize_speech_edge(
        text,
        output_mp3,
        voice=voice,
        rate=rate,
        communicator_factory=communicator_factory,
        max_chunk_chars=max_chunk_chars or DEFAULT_TTS_CHUNK_CHARS,
        max_concurrency=max_concurrency,
        result_meta=result_meta,
    )


def save_dubbing_output(
    *,
    script_text: str,
    title: str,
    video_id: str,
    output_dir: Path | str = Path("outputs"),
    voice: str = DEFAULT_VOICE_ID,
    rate: int | str = DEFAULT_SPEECH_RATE,
    tts_engine: TTSEngine = TTSEngine.AUTO,
    style: ArabicStyle = ArabicStyle.EGYPTIAN,
    communicator_factory: Callable[..., Any] | None = None,
    gemini_client: Any = None,
) -> tuple[Path, Path]:
    """Validate inputs, persist the cleaned script (.txt), and synthesize audio (.mp3)."""
    cleaned_text = (script_text or "").strip()
    if not cleaned_text:
        raise ValueError("Cannot save dubbing output from an empty script.")
    formatted_rate = format_speech_rate(rate)

    txt_path, mp3_path = build_output_paths(title=title, video_id=video_id, output_dir=output_dir)
    txt_path.write_text(cleaned_text, encoding="utf-8")
    actual_audio_path = synthesize_speech(
        cleaned_text,
        mp3_path,
        voice=voice,
        rate=formatted_rate,
        tts_engine=tts_engine,
        style=style,
        communicator_factory=communicator_factory,
        gemini_client=gemini_client,
    )
    return txt_path, actual_audio_path


def list_voice_choices() -> list[tuple[str, str]]:
    """Return (label, voice_id) tuples for Gradio Dropdowns and CLI help."""
    return [(preset.label, preset.voice_id) for preset in VOICE_PRESETS.values()]


def default_voice_for_env() -> str:
    """Pick Gemini Charon when GEMINI_API_KEY is configured, otherwise Edge Arabic default."""
    return DEFAULT_GEMINI_VOICE_ID if _has_gemini_api_key() else DEFAULT_EDGE_VOICE_ID


def probe_audio_duration(
    audio_path: Path | str,
    *,
    ffprobe_bin: str | None = None,
) -> float:
    """Return audio duration in seconds using ffprobe, WAV header, or size fallback."""
    path = Path(audio_path)
    if not path.exists():
        return 0.0

    if path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path), "rb") as wf:
                frames = wf.getnframes()
                rate = wf.getframerate() or GEMINI_PCM_SAMPLE_RATE
                return round(frames / float(rate), 3)
        except Exception:
            pass

    ffprobe = ffprobe_bin or shutil.which("ffprobe")
    if ffprobe:
        try:
            proc = subprocess.run(
                [
                    ffprobe,
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    str(path),
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
            )
            val = float(proc.stdout.strip())
            if val > 0:
                return round(val, 3)
        except Exception:
            pass

    # Fallback heuristic for ~64-128kbps MP3 if ffprobe is unavailable
    size_bytes = path.stat().st_size
    return round(max(0.5, size_bytes / 12000.0), 3)


def fit_audio_to_window(
    audio_path: Path | str,
    target_duration: float,
    *,
    max_speedup: float = 1.16,
    tolerance_ratio: float = 1.06,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
) -> float:
    """Gently time-stretch audio with ffmpeg atempo if it significantly exceeds target_duration."""
    path = Path(audio_path)
    actual_duration = probe_audio_duration(path, ffprobe_bin=ffprobe_bin)
    if actual_duration <= 0 or target_duration <= 0:
        return actual_duration

    if actual_duration <= target_duration * tolerance_ratio:
        return actual_duration

    ffmpeg = ffmpeg_bin or shutil.which("ffmpeg")
    if not ffmpeg:
        return actual_duration

    ratio = min(max_speedup, actual_duration / target_duration)
    if ratio <= 1.02:
        return actual_duration

    tmp_path = path.with_name(f"{path.stem}.fit{path.suffix}")
    try:
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(path),
            "-filter:a",
            f"atempo={ratio:.3f}",
        ]
        if path.suffix.lower() == ".mp3":
            cmd.extend(["-codec:a", "libmp3lame", "-qscale:a", "2"])
        cmd.append(str(tmp_path))
        subprocess.run(
            cmd,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=30,
        )
        tmp_path.replace(path)
        return probe_audio_duration(path, ffprobe_bin=ffprobe_bin)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        return actual_duration
