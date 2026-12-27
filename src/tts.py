"""Arabic speech synthesis via Google AI Studio Gemini Native TTS with multi-key rotation."""

from __future__ import annotations

import hashlib
import os
import random
import re
import shutil
import subprocess
import threading
import time
import wave
from pathlib import Path
from typing import Any, Literal, Sequence, overload

from src.diagnostics import log_event, log_issue
from src.models import (
    ArabicStyle,
    DEFAULT_GEMINI_VOICE_ID,
    DEFAULT_SPEECH_RATE,
    DEFAULT_VOICE_ID,
    GEMINI_VOICE_PRESETS,
    MAX_SPEECH_RATE_PCT,
    MIN_SPEECH_RATE_PCT,
    VOICE_PRESETS,
)
from src.secrets_store import get_gemini_api_keys
from src.segment_store import atomic_write_bytes, encode_pcm_wav_bytes

_WINDOWS_ILLEGAL_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_RATE_RE = re.compile(r"^([+-]?\d+)%?$")
_TTS_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!؟?\n])\s+")
_RETRY_DELAY_RE = re.compile(
    r"(?:retryDelay['\":\s]+|retry in\s+)(\d+(?:\.\d+)?)s",
    re.IGNORECASE,
)

# Fits a full ~2-minute Arabic export batch into a single Gemini TTS request (~6x quota savings).
DEFAULT_GEMINI_TTS_CHUNK_CHARS = 2800
DEFAULT_GEMINI_TTS_MODEL = "gemini-2.5-flash-preview-tts"
GEMINI_TTS_FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-2.5-flash-preview-tts",
    "gemini-3.8-flash-tts",
)
GEMINI_PCM_SAMPLE_RATE = 24000

_GEMINI_QUOTA_LOCK = threading.Lock()
# Maps (slot_cooldown_id, model_name) -> (expiry_monotonic, reason) where reason is "auth" or "daily_quota"
_gemini_slot_cooldowns: dict[tuple[str, str], tuple[float, str]] = {}
_GEMINI_CLIENT_CACHE: dict[str, Any] = {}


def reset_tts_runtime_state() -> None:
    """Clear per-key/model cooldown timers and cached Gemini SDK clients (e.g. after key updates)."""
    with _GEMINI_QUOTA_LOCK:
        _gemini_slot_cooldowns.clear()
        _GEMINI_CLIENT_CACHE.clear()


def _key_fingerprint(api_key: str) -> str:
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:12]


def _get_or_create_client(api_key: str) -> tuple[str, Any]:
    from google import genai

    fp = f"key_{_key_fingerprint(api_key)}"
    with _GEMINI_QUOTA_LOCK:
        existing = _GEMINI_CLIENT_CACHE.get(fp)
        if existing is not None:
            return fp, existing
        client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
        _GEMINI_CLIENT_CACHE[fp] = client
        return fp, client


def _format_arabic_wait(seconds: float | None) -> str:
    if seconds is None or seconds <= 0:
        return ""
    total = int(round(seconds))
    if total >= 3600:
        hrs, rem = divmod(total, 3600)
        mins = rem // 60
        if mins > 0:
            return f"{hrs} ساعة و{mins} دقيقة"
        return f"{hrs} ساعة"
    if total >= 60:
        mins = max(1, total // 60)
        return f"{mins} دقيقة"
    return f"{max(1, total)} ثانية"


def _parse_retry_delay_seconds(exc: Exception) -> float | None:
    match = _RETRY_DELAY_RE.search(str(exc))
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def _is_gemini_auth_error(exc: Exception) -> bool:
    code = getattr(exc, "code", None)
    if code in (401, 403):
        return True
    haystack = f"{type(exc).__name__} {exc}".lower()
    if any(m in haystack for m in ("api_key_invalid", "permission_denied", "unauthenticated")):
        return True
    return bool(re.search(r"(?<![a-z0-9])40[13](?![a-z0-9])", haystack))


def _is_gemini_daily_quota_error(exc: Exception) -> bool:
    haystack = f"{type(exc).__name__} {exc}".lower()
    if any(
        m in haystack
        for m in ("generaterequestsperday", "per_day", "per day", "daily", "limit: 10")
    ):
        return True
    delay = _parse_retry_delay_seconds(exc)
    return delay is not None and delay > 120.0


def _is_gemini_transient_error(exc: Exception) -> bool:
    code = getattr(exc, "code", None)
    if code in (429, 500, 503, 504):
        return True
    haystack = f"{type(exc).__name__} {exc}".lower()
    if any(
        m in haystack
        for m in (
            "resource_exhausted",
            "unavailable",
            "deadline_exceeded",
            "internal",
            "timeout",
            "timed out",
            "connection",
        )
    ):
        return True
    return bool(re.search(r"(?<![a-z0-9])(?:429|500|503|504)(?![a-z0-9])", haystack))


def _format_gemini_tts_error(
    exc: Exception | None,
    *,
    key_count: int,
    min_wait_sec: float | None,
    saw_daily_quota: bool,
    saw_auth_error: bool,
) -> str:
    if saw_auth_error and not saw_daily_quota:
        return (
            "مفتاح Google AI Studio غير صالح أو منتهي الصلاحية أو غير مفعّل. "
            "افتح الإعدادات -> مفاتيح Google AI Studio وتأكد من المفتاح من aistudio.google.com/apikey."
        )
    if saw_daily_quota:
        wait_ar = _format_arabic_wait(min_wait_sec)
        wait_clause = f" تتجدد الحصة بعد حوالي {wait_ar}." if wait_ar else ""
        return (
            f"انتهت الحصة اليومية المجانية لصوت Google AI Studio على {key_count} مفتاح/مفاتيح "
            f"(10 طلبات يومياً لكل موديل صوت).{wait_clause} "
            "افتح الإعدادات وأضف مفتاح احتياطي (المفتاح 2 أو 3 من مشروع آخر في Google AI Studio) "
            "لمضاعفة الحصة والتبديل التلقائي، ثم اضغط «إعادة المحاولة»."
        )
    raw = str(exc).strip() if exc is not None else "خطأ غير معروف"
    compact = raw.split("{", 1)[0].strip() or raw[:180]
    return (
        f"تعذّر توليد الصوت عبر Google AI Studio ({compact}). "
        "انتظر لحظات واضغط «إعادة المحاولة»، أو أضف مفتاح Google AI Studio احتياطي في الإعدادات."
    )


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
    """Validate and format speech rate percentage string (`^[+-]\\d+%$`, -10%..+30%)."""
    pct = parse_speech_rate_pct(rate)
    return f"{pct:+d}%"


def resolve_voice(voice: str) -> str:
    """Normalize a voice ID to a supported Google AI Studio voice."""
    cleaned = (voice or "").strip()
    if cleaned in GEMINI_VOICE_PRESETS:
        return cleaned
    return DEFAULT_GEMINI_VOICE_ID


def slugify_filename(title: str, max_len: int = 72) -> str:
    """Convert an arbitrary video title into a clean, Windows-safe filename stem."""
    cleaned = _WINDOWS_ILLEGAL_RE.sub(" ", (title or "").strip())
    cleaned = re.sub(r"\s+", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip("._ ")
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip("._ ")
    return cleaned


def split_tts_text(text: str, max_chars: int = DEFAULT_GEMINI_TTS_CHUNK_CHARS) -> list[str]:
    """Split Arabic Dubbing Script into sentence-bounded pieces for Gemini TTS synthesis."""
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
    sample_rate: int = GEMINI_PCM_SAMPLE_RATE,
    rate_pct: int = 0,
    ffmpeg_bin: str | None = None,
) -> Path:
    """Write 16-bit mono PCM bytes to a lossless WAV file atomically (no lossy encode or atempo)."""
    _ = rate_pct, ffmpeg_bin
    wav_path = Path(output_mp3).with_suffix(".wav")
    wav_bytes = encode_pcm_wav_bytes(pcm_bytes, sample_rate)
    atomic_write_bytes(wav_path, wav_bytes)
    return wav_path


def _resolve_tts_slots(
    *,
    api_key: str | None,
    api_keys: Sequence[str] | None,
    client: Any,
    clients: Sequence[Any] | None,
) -> list[tuple[str, Any]]:
    if clients:
        return [(f"client_{i}", c) for i, c in enumerate(clients)]
    if client is not None:
        return [("client_0", client)]

    if api_keys:
        keys = [k.strip() for k in api_keys if k and k.strip()]
    elif api_key and api_key.strip():
        keys = [api_key.strip()]
    else:
        keys = get_gemini_api_keys(load_env=True)

    if not keys:
        raise RuntimeError(
            "لا يوجد مفتاح Google AI Studio (GEMINI_API_KEY). "
            "افتح الإعدادات وأضف مفتاحك المجاني من aistudio.google.com/apikey."
        )
    return [_get_or_create_client(k) for k in keys]


@overload
def synthesize_speech_gemini(
    text: str,
    output_mp3: Path | str | None = None,
    *,
    voice: str = DEFAULT_GEMINI_VOICE_ID,
    rate: int | str = DEFAULT_SPEECH_RATE,
    style: ArabicStyle = ArabicStyle.EGYPTIAN,
    api_key: str | None = None,
    api_keys: Sequence[str] | None = None,
    model: str | None = None,
    client: Any = None,
    clients: Sequence[Any] | None = None,
    max_chunk_chars: int = DEFAULT_GEMINI_TTS_CHUNK_CHARS,
    max_retries: int = 3,
    retry_base_delay: float | None = None,
    result_meta: dict[str, str] | None = None,
    return_pcm: Literal[True],
) -> tuple[bytes, int, dict[str, str]]: ...


@overload
def synthesize_speech_gemini(
    text: str,
    output_mp3: Path | str,
    *,
    voice: str = DEFAULT_GEMINI_VOICE_ID,
    rate: int | str = DEFAULT_SPEECH_RATE,
    style: ArabicStyle = ArabicStyle.EGYPTIAN,
    api_key: str | None = None,
    api_keys: Sequence[str] | None = None,
    model: str | None = None,
    client: Any = None,
    clients: Sequence[Any] | None = None,
    max_chunk_chars: int = DEFAULT_GEMINI_TTS_CHUNK_CHARS,
    max_retries: int = 3,
    retry_base_delay: float | None = None,
    result_meta: dict[str, str] | None = None,
    return_pcm: Literal[False] = False,
) -> Path: ...


def synthesize_speech_gemini(
    text: str,
    output_mp3: Path | str | None = None,
    *,
    voice: str = DEFAULT_GEMINI_VOICE_ID,
    rate: int | str = DEFAULT_SPEECH_RATE,
    style: ArabicStyle = ArabicStyle.EGYPTIAN,
    api_key: str | None = None,
    api_keys: Sequence[str] | None = None,
    model: str | None = None,
    client: Any = None,
    clients: Sequence[Any] | None = None,
    max_chunk_chars: int = DEFAULT_GEMINI_TTS_CHUNK_CHARS,
    max_retries: int = 3,
    retry_base_delay: float | None = None,
    result_meta: dict[str, str] | None = None,
    return_pcm: bool = False,
) -> Path | tuple[bytes, int, dict[str, str]]:
    """Synthesize Arabic + English tech terms via Google AI Studio TTS with multi-key rotation."""
    from google.genai import types

    cleaned_text = (text or "").strip()
    if not cleaned_text:
        raise ValueError("Cannot synthesize speech from an empty script.")
    if not return_pcm and output_mp3 is None:
        raise ValueError("output_mp3 is required when return_pcm is False.")

    parse_speech_rate_pct(rate)
    chosen_voice = resolve_voice(voice)
    out_path = Path(output_mp3) if output_mp3 is not None else None
    if not return_pcm and out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)

    is_injected_client = client is not None or bool(clients)
    effective_retry_delay = (
        (0.0 if is_injected_client else 2.0) if retry_base_delay is None else retry_base_delay
    )

    slot_entries = _resolve_tts_slots(
        api_key=api_key,
        api_keys=api_keys,
        client=client,
        clients=clients,
    )

    primary_model = (model or os.environ.get("GEMINI_TTS_MODEL") or DEFAULT_GEMINI_TTS_MODEL).strip()
    model_chain = [primary_model] + [m for m in GEMINI_TTS_FALLBACK_MODELS if m != primary_model]
    lang_code = "ar-EG" if style == ArabicStyle.EGYPTIAN else "ar-XA"

    pieces = split_tts_text(cleaned_text, max_chars=max_chunk_chars)
    pcm_buffer = bytearray()
    winning_model = primary_model
    winning_slot = slot_entries[0][0]

    for piece in pieces:
        piece_pcm: bytes | None = None
        last_err: Exception | None = None
        min_wait_sec: float | None = None
        saw_daily_quota = False
        saw_auth_error = False

        total_combos = len(slot_entries) * len(model_chain)
        attempted_combos = 0
        for slot_id, slot_client in slot_entries:
            cd_slot = f"{slot_id}#{id(slot_client)}" if is_injected_client else slot_id
            key_auth_failed = False
            for candidate_model in model_chain:
                attempted_combos += 1
                if key_auth_failed:
                    break
                now = time.monotonic()
                with _GEMINI_QUOTA_LOCK:
                    cd_entry = _gemini_slot_cooldowns.get((cd_slot, candidate_model))
                if cd_entry is not None and cd_entry[0] > now:
                    cd_until, cd_reason = cd_entry
                    if cd_reason == "auth":
                        saw_auth_error = True
                    else:
                        rem = cd_until - now
                        min_wait_sec = rem if min_wait_sec is None else min(min_wait_sec, rem)
                        saw_daily_quota = True
                    continue

                contents = _build_gemini_tts_contents(piece, candidate_model, style)
                has_more_combos = attempted_combos < total_combos
                for attempt in range(max(0, max_retries) + 1):
                    try:
                        response = slot_client.models.generate_content(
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
                        winning_slot = slot_id
                        break
                    except Exception as exc:
                        last_err = exc
                        if _is_gemini_auth_error(exc):
                            saw_auth_error = True
                            key_auth_failed = True
                            with _GEMINI_QUOTA_LOCK:
                                for m in model_chain:
                                    _gemini_slot_cooldowns[(cd_slot, m)] = (
                                        time.monotonic() + 300.0,
                                        "auth",
                                    )
                            log_event(
                                "tts_gemini",
                                f"Auth error on slot {slot_id}; skipping to next Google AI Studio key",
                                level="WARNING",
                            )
                            break
                        if _is_gemini_daily_quota_error(exc):
                            saw_daily_quota = True
                            parsed_daily = _parse_retry_delay_seconds(exc)
                            wait_s = 3600.0 if parsed_daily is None else max(60.0, parsed_daily)
                            clamped_wait = min(wait_s, 86400.0)
                            with _GEMINI_QUOTA_LOCK:
                                _gemini_slot_cooldowns[(cd_slot, candidate_model)] = (
                                    time.monotonic() + clamped_wait,
                                    "daily_quota",
                                )
                            min_wait_sec = (
                                clamped_wait
                                if min_wait_sec is None
                                else min(min_wait_sec, clamped_wait)
                            )
                            log_event(
                                "tts_gemini",
                                f"Daily quota hit on {slot_id}/{candidate_model} (retry in {_format_arabic_wait(clamped_wait)}); rotating",
                                level="WARNING",
                            )
                            break
                        if _is_gemini_transient_error(exc):
                            is_rpm = bool(
                                "resource_exhausted" in str(exc).lower()
                                or re.search(r"(?<![a-z0-9])429(?![a-z0-9])", str(exc).lower())
                            )
                            # On RPM 429, rotate straight to another healthy key/model before sleeping.
                            if is_rpm and has_more_combos:
                                break
                            if attempt < max_retries:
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
            if piece_pcm is not None:
                break

        if piece_pcm is None:
            friendly = _format_gemini_tts_error(
                last_err,
                key_count=len(slot_entries),
                min_wait_sec=min_wait_sec,
                saw_daily_quota=saw_daily_quota,
                saw_auth_error=saw_auth_error,
            )
            log_issue(
                "tts_gemini",
                friendly,
                exc=last_err,
                context={"voice": chosen_voice, "keys": len(slot_entries)},
            )
            raise RuntimeError(friendly) from last_err
        pcm_buffer.extend(piece_pcm)

    meta = {
        "engine": "gemini",
        "voice": chosen_voice,
        "model": winning_model,
        "key_slot": winning_slot,
    }
    if result_meta is not None:
        result_meta.update(meta)

    raw_pcm = bytes(pcm_buffer)
    if return_pcm:
        return raw_pcm, GEMINI_PCM_SAMPLE_RATE, meta

    assert out_path is not None
    return _encode_pcm_to_audio(raw_pcm, out_path, sample_rate=GEMINI_PCM_SAMPLE_RATE)


@overload
def synthesize_speech(
    text: str,
    output_mp3: Path | str | None = None,
    *,
    voice: str = DEFAULT_VOICE_ID,
    rate: int | str = DEFAULT_SPEECH_RATE,
    style: ArabicStyle = ArabicStyle.EGYPTIAN,
    gemini_client: Any = None,
    gemini_clients: Sequence[Any] | None = None,
    max_chunk_chars: int | None = None,
    preferred_model: str | None = None,
    result_meta: dict[str, str] | None = None,
    return_pcm: Literal[True],
) -> tuple[bytes, int, dict[str, str]]: ...


@overload
def synthesize_speech(
    text: str,
    output_mp3: Path | str,
    *,
    voice: str = DEFAULT_VOICE_ID,
    rate: int | str = DEFAULT_SPEECH_RATE,
    style: ArabicStyle = ArabicStyle.EGYPTIAN,
    gemini_client: Any = None,
    gemini_clients: Sequence[Any] | None = None,
    max_chunk_chars: int | None = None,
    preferred_model: str | None = None,
    result_meta: dict[str, str] | None = None,
    return_pcm: Literal[False] = False,
) -> Path: ...


def synthesize_speech(
    text: str,
    output_mp3: Path | str | None = None,
    *,
    voice: str = DEFAULT_VOICE_ID,
    rate: int | str = DEFAULT_SPEECH_RATE,
    style: ArabicStyle = ArabicStyle.EGYPTIAN,
    gemini_client: Any = None,
    gemini_clients: Sequence[Any] | None = None,
    max_chunk_chars: int | None = None,
    preferred_model: str | None = None,
    result_meta: dict[str, str] | None = None,
    return_pcm: bool = False,
) -> Path | tuple[bytes, int, dict[str, str]]:
    """Unified TTS entry point backed exclusively by Google AI Studio Gemini Native TTS."""
    return synthesize_speech_gemini(
        text,
        output_mp3,
        voice=voice,
        rate=rate,
        style=style,
        model=preferred_model,
        client=gemini_client,
        clients=gemini_clients,
        max_chunk_chars=max_chunk_chars or DEFAULT_GEMINI_TTS_CHUNK_CHARS,
        result_meta=result_meta,
        return_pcm=return_pcm,
    )


def list_voice_choices() -> list[tuple[str, str]]:
    """Return (label, voice_id) tuples for Google AI Studio Studio voices."""
    return [(preset.label, preset.voice_id) for preset in VOICE_PRESETS.values()]


def default_voice_for_env() -> str:
    """Return default Google AI Studio voice (Charon)."""
    return DEFAULT_GEMINI_VOICE_ID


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
