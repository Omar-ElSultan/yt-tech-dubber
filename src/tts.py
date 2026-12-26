"""Free natural Arabic speech synthesis via edge-tts and output file persistence."""

from __future__ import annotations

import asyncio
import re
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


def _default_communicator_factory(text: str, voice: str, *, rate: str) -> Any:
    import edge_tts

    return edge_tts.Communicate(text=text, voice=voice, rate=rate)


def synthesize_speech(
    text: str,
    output_mp3: Path | str,
    *,
    voice: str = DEFAULT_VOICE_ID,
    rate: int | str = DEFAULT_SPEECH_RATE,
    communicator_factory: Callable[..., Any] | None = None,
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
    communicator = factory(cleaned_text, chosen_voice, rate=formatted_rate)

    if callable(getattr(communicator, "save_sync", None)):
        communicator.save_sync(str(mp3_path))
    else:
        asyncio.run(communicator.save(str(mp3_path)))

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
    synthesize_speech(
        cleaned_text,
        mp3_path,
        voice=voice,
        rate=formatted_rate,
        communicator_factory=communicator_factory,
    )
    txt_path.write_text(cleaned_text, encoding="utf-8")
    return txt_path, mp3_path


def list_voice_choices() -> list[tuple[str, str]]:
    """Return (label, voice_id) tuples for Gradio Dropdowns and CLI help."""
    return [(preset.label, preset.voice_id) for preset in VOICE_PRESETS.values()]
