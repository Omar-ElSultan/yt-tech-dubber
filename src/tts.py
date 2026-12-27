"""Arabic speech synthesis via Google AI Studio Gemini Native TTS backed by GeminiGateway."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import threading
import wave
from pathlib import Path
from typing import Any, Literal, Sequence, overload

from src.diagnostics import log_issue
from src.gemini_gateway import (
    GatewayExhaustedError,
    GeminiGateway,
    RetryPolicy,
    UsageLedger,
)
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

# Fits a full ~2-minute Arabic export batch into a single Gemini TTS request (~6x quota savings).
DEFAULT_GEMINI_TTS_CHUNK_CHARS = 2800
DEFAULT_GEMINI_TTS_MODEL = "gemini-2.5-flash-preview-tts"
GEMINI_TTS_FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-2.5-flash-preview-tts",
    "gemini-3.8-flash-tts",
)
GEMINI_PCM_SAMPLE_RATE = 24000

_GATEWAY_LOCK = threading.Lock()
_DEFAULT_TTS_GATEWAY: GeminiGateway | None = None
# Bounded cache of gateways created for ad-hoc injected test clients (cleared by reset_tts_runtime_state).
_INJECTED_CLIENT_GATEWAYS: list[tuple[tuple[Any, ...], GeminiGateway]] = []
_MAX_INJECTED_GATEWAYS = 16


def reset_tts_runtime_state() -> None:
    """Clear default TTS gateway cooldowns and cached SDK clients (e.g. after key updates)."""
    global _DEFAULT_TTS_GATEWAY
    with _GATEWAY_LOCK:
        if _DEFAULT_TTS_GATEWAY is not None:
            _DEFAULT_TTS_GATEWAY.reset()
        _DEFAULT_TTS_GATEWAY = None
        _INJECTED_CLIENT_GATEWAYS.clear()


def _get_default_tts_gateway() -> GeminiGateway:
    global _DEFAULT_TTS_GATEWAY
    with _GATEWAY_LOCK:
        if _DEFAULT_TTS_GATEWAY is None:
            _DEFAULT_TTS_GATEWAY = GeminiGateway(
                keys=get_gemini_api_keys(load_env=True),
                keys_provider=lambda: get_gemini_api_keys(load_env=True),
                ledger=UsageLedger(persist=False),
            )
        return _DEFAULT_TTS_GATEWAY


def _get_or_create_injected_gateway(
    injected: Sequence[Any],
    *,
    max_retries: int,
    retry_base_delay: float,
) -> GeminiGateway:
    clients_tuple = tuple(injected)
    with _GATEWAY_LOCK:
        for existing_clients, existing_gw in _INJECTED_CLIENT_GATEWAYS:
            if len(existing_clients) == len(clients_tuple) and all(
                a is b for a, b in zip(existing_clients, clients_tuple)
            ):
                return existing_gw

        slot_names = [f"client_{i}" for i in range(len(clients_tuple))]
        client_map = dict(zip(slot_names, clients_tuple))
        gw = GeminiGateway(
            keys=slot_names,
            slot_names=slot_names,
            client_factory=lambda k: client_map[k],
            policy=RetryPolicy(
                max_attempts_per_slot=max(1, max_retries),
                base_delay_s=max(0.0, retry_base_delay),
            ),
            ledger=UsageLedger(persist=False),
        )
        _INJECTED_CLIENT_GATEWAYS.append((clients_tuple, gw))
        if len(_INJECTED_CLIENT_GATEWAYS) > _MAX_INJECTED_GATEWAYS:
            _INJECTED_CLIENT_GATEWAYS.pop(0)
        return gw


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


def _format_gemini_tts_error(
    exc: BaseException | None,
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


def _resolve_tts_gateway(
    *,
    gateway: GeminiGateway | None,
    api_key: str | None,
    api_keys: Sequence[str] | None,
    client: Any,
    clients: Sequence[Any] | None,
    max_retries: int,
    retry_base_delay: float | None,
) -> GeminiGateway:
    if gateway is not None:
        return gateway

    if clients:
        eff_delay = 0.0 if retry_base_delay is None else retry_base_delay
        return _get_or_create_injected_gateway(
            clients,
            max_retries=max_retries,
            retry_base_delay=eff_delay,
        )
    if client is not None:
        eff_delay = 0.0 if retry_base_delay is None else retry_base_delay
        return _get_or_create_injected_gateway(
            [client],
            max_retries=max_retries,
            retry_base_delay=eff_delay,
        )

    if api_keys:
        keys = [k.strip() for k in api_keys if k and k.strip()]
        if not keys:
            raise RuntimeError(
                "لا يوجد مفتاح Google AI Studio (GEMINI_API_KEY). "
                "افتح الإعدادات وأضف مفتاحك المجاني من aistudio.google.com/apikey."
            )
        eff_delay = 2.0 if retry_base_delay is None else retry_base_delay
        return GeminiGateway(
            keys=keys,
            policy=RetryPolicy(
                max_attempts_per_slot=max(1, max_retries),
                base_delay_s=max(0.0, eff_delay),
            ),
            ledger=UsageLedger(persist=False),
        )
    if api_key and api_key.strip():
        eff_delay = 2.0 if retry_base_delay is None else retry_base_delay
        return GeminiGateway(
            keys=[api_key.strip()],
            policy=RetryPolicy(
                max_attempts_per_slot=max(1, max_retries),
                base_delay_s=max(0.0, eff_delay),
            ),
            ledger=UsageLedger(persist=False),
        )

    gw = _get_default_tts_gateway()
    if gw.key_count() == 0:
        gw.reset()
    if gw.key_count() == 0:
        raise RuntimeError(
            "لا يوجد مفتاح Google AI Studio (GEMINI_API_KEY). "
            "افتح الإعدادات وأضف مفتاحك المجاني من aistudio.google.com/apikey."
        )
    return gw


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
    gateway: GeminiGateway | None = None,
    cancel_event: threading.Event | None = None,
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
    gateway: GeminiGateway | None = None,
    cancel_event: threading.Event | None = None,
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
    gateway: GeminiGateway | None = None,
    cancel_event: threading.Event | None = None,
    max_chunk_chars: int = DEFAULT_GEMINI_TTS_CHUNK_CHARS,
    max_retries: int = 3,
    retry_base_delay: float | None = None,
    result_meta: dict[str, str] | None = None,
    return_pcm: bool = False,
) -> Path | tuple[bytes, int, dict[str, str]]:
    """Synthesize Arabic + English tech terms via Google AI Studio TTS through GeminiGateway."""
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

    active_gateway = _resolve_tts_gateway(
        gateway=gateway,
        api_key=api_key,
        api_keys=api_keys,
        client=client,
        clients=clients,
        max_retries=max_retries,
        retry_base_delay=retry_base_delay,
    )

    primary_model = (model or os.environ.get("GEMINI_TTS_MODEL") or DEFAULT_GEMINI_TTS_MODEL).strip()
    model_chain = [primary_model] + [m for m in GEMINI_TTS_FALLBACK_MODELS if m != primary_model]
    lang_code = "ar-EG" if style == ArabicStyle.EGYPTIAN else "ar-XA"

    pieces = split_tts_text(cleaned_text, max_chars=max_chunk_chars)
    pcm_buffer = bytearray()
    winning_model = primary_model
    winning_slot = ""

    for piece in pieces:
        try:
            result = active_gateway.generate_speech(
                models=model_chain,
                contents_for_model=lambda m, p=piece: _build_gemini_tts_contents(p, m, style),
                voice=chosen_voice,
                language_code=lang_code,
                cancel_event=cancel_event,
            )
        except GatewayExhaustedError as exc:
            if active_gateway.key_count() == 0:
                raise RuntimeError(str(exc)) from exc
            friendly = _format_gemini_tts_error(
                exc.last_error or exc,
                key_count=max(1, active_gateway.key_count()),
                min_wait_sec=exc.min_wait_s,
                saw_daily_quota=exc.saw_daily_quota,
                saw_auth_error=exc.saw_auth,
            )
            log_issue(
                "tts_gemini",
                friendly,
                exc=exc.last_error or exc,
                context={"voice": chosen_voice, "keys": active_gateway.key_count()},
            )
            raise RuntimeError(friendly) from (exc.last_error or exc)

        pcm_buffer.extend(result.value)
        winning_model = result.model
        winning_slot = result.key_slot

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
    gateway: GeminiGateway | None = None,
    cancel_event: threading.Event | None = None,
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
    gateway: GeminiGateway | None = None,
    cancel_event: threading.Event | None = None,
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
    gateway: GeminiGateway | None = None,
    cancel_event: threading.Event | None = None,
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
        gateway=gateway,
        cancel_event=cancel_event,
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
