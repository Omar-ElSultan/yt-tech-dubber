"""Arabic speech synthesis via Gemini Native TTS (primary) and edge-tts (fallback)."""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any, Callable

from dotenv import load_dotenv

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

_WINDOWS_ILLEGAL_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_RATE_RE = re.compile(r"^([+-]?\d+)%?$")
_TTS_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!؟?\n])\s+")

DEFAULT_TTS_CHUNK_CHARS = 500
DEFAULT_GEMINI_TTS_CHUNK_CHARS = 1800
DEFAULT_TTS_CONCURRENCY = 1
DEFAULT_TTS_CHUNK_TIMEOUT = 90.0
DEFAULT_TTS_MAX_RETRIES = 3

DEFAULT_GEMINI_TTS_MODEL = "gemini-2.5-flash-preview-tts"
GEMINI_TTS_FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-2.5-flash-preview-tts",
    "gemini-3.8-flash-tts",
)
GEMINI_PCM_SAMPLE_RATE = 24000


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


def resolve_voice(voice: str, *, engine: TTSEngine = TTSEngine.EDGE) -> str:
    """Normalize a voice ID to match the active TTS engine cleanly."""
    cleaned = (voice or "").strip()
    if engine == TTSEngine.GEMINI:
        if cleaned in GEMINI_VOICE_PRESETS:
            return cleaned
        if cleaned and not cleaned.startswith("ar-"):
            return cleaned
        return DEFAULT_GEMINI_VOICE_ID
    if cleaned in EDGE_VOICE_PRESETS or cleaned.startswith("ar-"):
        return cleaned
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

    if client is None:
        env_path = _paths.get_env_file_path()
        if env_path.exists():
            load_dotenv(dotenv_path=env_path, override=False)
        else:
            load_dotenv(override=False)
        key = (api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not configured for Gemini Native TTS.")
        client = genai.Client(api_key=key, http_options={"api_version": "v1beta"})

    primary_model = (model or os.environ.get("GEMINI_TTS_MODEL") or DEFAULT_GEMINI_TTS_MODEL).strip()
    model_chain = [primary_model] + [m for m in GEMINI_TTS_FALLBACK_MODELS if m != primary_model]
    lang_code = "ar-EG" if style == ArabicStyle.EGYPTIAN else "ar-XA"

    pieces = split_tts_text(cleaned_text, max_chars=max_chunk_chars)
    pcm_buffer = bytearray()

    for piece in pieces:
        piece_pcm: bytes | None = None
        last_err: Exception | None = None
        for candidate_model in model_chain:
            try:
                contents = _build_gemini_tts_contents(piece, candidate_model, style)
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
                break
            except Exception as exc:
                last_err = exc
        if piece_pcm is None:
            assert last_err is not None
            raise RuntimeError(f"Gemini Native TTS failed: {last_err}") from last_err
        pcm_buffer.extend(piece_pcm)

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
    """Synthesize a single edge-tts piece to raw MP3 bytes with backoff retry."""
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


def synthesize_speech_edge(
    text: str,
    output_mp3: Path | str,
    *,
    voice: str = DEFAULT_EDGE_VOICE_ID,
    rate: int | str = DEFAULT_SPEECH_RATE,
    communicator_factory: Callable[..., Any] | None = None,
    max_chunk_chars: int = DEFAULT_TTS_CHUNK_CHARS,
    max_concurrency: int = DEFAULT_TTS_CONCURRENCY,
) -> Path:
    """Synthesize plain-text Arabic Dubbing Script into an MP3 file using edge-tts."""
    cleaned_text = (text or "").strip()
    if not cleaned_text:
        raise ValueError("Cannot synthesize speech from an empty script.")

    formatted_rate = format_speech_rate(rate)
    chosen_voice = resolve_voice(voice, engine=TTSEngine.EDGE)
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


def _has_gemini_api_key() -> bool:
    env_path = _paths.get_env_file_path()
    if env_path.exists():
        load_dotenv(dotenv_path=env_path, override=False)
    else:
        load_dotenv(override=False)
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
) -> Path:
    """Unified TTS entry point: Gemini Native TTS (studio Egyptian Arabic) with edge-tts fallback."""
    if _should_use_gemini(
        tts_engine,
        voice,
        gemini_client=gemini_client,
        communicator_factory=communicator_factory,
    ):
        try:
            return synthesize_speech_gemini(
                text,
                output_mp3,
                voice=voice,
                rate=rate,
                style=style,
                client=gemini_client,
                max_chunk_chars=max_chunk_chars or DEFAULT_GEMINI_TTS_CHUNK_CHARS,
            )
        except Exception:
            if tts_engine == TTSEngine.GEMINI:
                raise
            # AUTO mode falls back gracefully to edge-tts
            return synthesize_speech_edge(
                text,
                output_mp3,
                voice=voice,
                rate=rate,
                communicator_factory=communicator_factory,
                max_chunk_chars=max_chunk_chars or DEFAULT_TTS_CHUNK_CHARS,
                max_concurrency=max_concurrency,
            )

    return synthesize_speech_edge(
        text,
        output_mp3,
        voice=voice,
        rate=rate,
        communicator_factory=communicator_factory,
        max_chunk_chars=max_chunk_chars or DEFAULT_TTS_CHUNK_CHARS,
        max_concurrency=max_concurrency,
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
    max_speedup: float = 1.30,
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
