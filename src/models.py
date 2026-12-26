"""Core domain models for yt-tech-dubber.

Vocabulary follows GLOSSARY.md strictly:
SourceVideo, DubbingMode, ArabicStyle, AIProviderName, VoicePreset,
ProviderFailure, TranslationResult, ProgressUpdate, DubbingOutput.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path


class DubbingMode(str, Enum):
    """Editorial transformation applied to a Transcript."""

    FULL = "full"
    SUMMARY = "summary"


class ArabicStyle(str, Enum):
    """Spoken Arabic register for the Dubbing Script."""

    EGYPTIAN = "egyptian"
    MSA = "msa"


class ProviderName(str, Enum):
    """Supported AI Provider identifiers."""

    AUTO = "auto"
    GEMINI = "gemini"
    GROQ = "groq"
    OPENROUTER = "openrouter"
    CUSTOM = "custom"


@dataclass(frozen=True)
class VoicePreset:
    """Curated edge-tts Arabic neural voice configuration."""

    voice_id: str
    label: str
    style: ArabicStyle
    gender: str


DEFAULT_VOICE_ID = "ar-EG-ShakirNeural"
DEFAULT_SPEECH_RATE = "+5%"
MIN_SPEECH_RATE_PCT = -10
MAX_SPEECH_RATE_PCT = 30

VOICE_PRESETS: dict[str, VoicePreset] = {
    "ar-EG-ShakirNeural": VoicePreset(
        voice_id="ar-EG-ShakirNeural",
        label="Egyptian Male — Shakir (ar-EG-ShakirNeural)",
        style=ArabicStyle.EGYPTIAN,
        gender="male",
    ),
    "ar-EG-SalmaNeural": VoicePreset(
        voice_id="ar-EG-SalmaNeural",
        label="Egyptian Female — Salma (ar-EG-SalmaNeural)",
        style=ArabicStyle.EGYPTIAN,
        gender="female",
    ),
    "ar-SA-HamedNeural": VoicePreset(
        voice_id="ar-SA-HamedNeural",
        label="MSA Male — Hamed (ar-SA-HamedNeural)",
        style=ArabicStyle.MSA,
        gender="male",
    ),
    "ar-SA-ZariyahNeural": VoicePreset(
        voice_id="ar-SA-ZariyahNeural",
        label="MSA Female — Zariyah (ar-SA-ZariyahNeural)",
        style=ArabicStyle.MSA,
        gender="female",
    ),
}


@dataclass(frozen=True)
class SourceVideo:
    """A YouTube video with its extracted ID, title, and English Transcript."""

    video_id: str
    title: str
    transcript: str
    url: str


@dataclass(frozen=True)
class ProviderFailure:
    """Recorded failure from a single AI Provider attempt in the Fallback Chain."""

    provider: str
    error: str
    is_rate_limit: bool = False


@dataclass(frozen=True)
class TranslationResult:
    """Output of a single AI Provider generation call."""

    text: str
    provider: str
    model: str
    failures: tuple[ProviderFailure, ...] = ()


@dataclass(frozen=True)
class ProgressUpdate:
    """Structured pipeline progress event shared by Gradio UI and CLI."""

    stage: str  # "fetching" | "translating" | "synthesizing" | "done"
    message: str
    progress: float  # 0.0 .. 1.0


@dataclass(frozen=True)
class DubbingRequest:
    """User parameters for a dubbing run."""

    url: str
    provider: ProviderName = ProviderName.AUTO
    mode: DubbingMode = DubbingMode.FULL
    style: ArabicStyle = ArabicStyle.EGYPTIAN
    voice: str = DEFAULT_VOICE_ID
    rate: int | str = DEFAULT_SPEECH_RATE
    output_dir: Path = Path("outputs")
    max_chunk_chars: int = 6000


@dataclass(frozen=True)
class DubbingOutput:
    """Paired Dubbing Script (.txt) and synthesized audio (.mp3) saved to outputs/."""

    source_video: SourceVideo
    script_text: str
    script_path: Path
    audio_path: Path
    providers_used: tuple[str, ...]
    failures: tuple[ProviderFailure, ...] = field(default_factory=tuple)
