"""Core domain models for yt-tech-dubber.

Vocabulary follows GLOSSARY.md:
SourceVideo, DubbingMode, ArabicStyle, ProviderName, TTSEngine, VoicePreset,
PipelineStage, ProviderFailure, TranslationResult, ProgressUpdate,
DubbingRequest, DubbingOutput.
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
    NVIDIA = "nvidia"
    OPENROUTER = "openrouter"
    FREEAI = "freeai"
    CUSTOM = "custom"


class TTSEngine(str, Enum):
    """Speech synthesis engine selection."""

    AUTO = "auto"
    GEMINI = "gemini"
    EDGE = "edge"


class PipelineStage(str, Enum):
    """Lifecycle stage emitted by the dubbing pipeline."""

    IDLE = "idle"
    FETCHING = "fetching"
    TRANSLATING = "translating"
    SYNTHESIZING = "synthesizing"
    DONE = "done"


@dataclass(frozen=True)
class VoicePreset:
    """Curated Arabic neural voice configuration (Gemini Native TTS or edge-tts)."""

    voice_id: str
    label: str
    engine: TTSEngine = TTSEngine.EDGE


DEFAULT_GEMINI_VOICE_ID = "Charon"
DEFAULT_EDGE_VOICE_ID = "ar-EG-ShakirNeural"
DEFAULT_VOICE_ID = DEFAULT_EDGE_VOICE_ID
DEFAULT_SPEECH_RATE_PCT = 5
DEFAULT_SPEECH_RATE = "+5%"
MIN_SPEECH_RATE_PCT = -10
MAX_SPEECH_RATE_PCT = 30

GEMINI_VOICE_PRESETS: dict[str, VoicePreset] = {
    "Charon": VoicePreset(
        voice_id="Charon",
        label="Gemini Studio — Charon (Egyptian/Arabic Male — Recommended)",
        engine=TTSEngine.GEMINI,
    ),
    "Orus": VoicePreset(
        voice_id="Orus",
        label="Gemini Studio — Orus (Warm Male Narrator)",
        engine=TTSEngine.GEMINI,
    ),
    "Puck": VoicePreset(
        voice_id="Puck",
        label="Gemini Studio — Puck (Energetic Male Podcaster)",
        engine=TTSEngine.GEMINI,
    ),
    "Kore": VoicePreset(
        voice_id="Kore",
        label="Gemini Studio — Kore (Clear Female Host)",
        engine=TTSEngine.GEMINI,
    ),
    "Aoede": VoicePreset(
        voice_id="Aoede",
        label="Gemini Studio — Aoede (Warm Female Narrator)",
        engine=TTSEngine.GEMINI,
    ),
}

EDGE_VOICE_PRESETS: dict[str, VoicePreset] = {
    "ar-EG-ShakirNeural": VoicePreset(
        voice_id="ar-EG-ShakirNeural",
        label="Edge TTS — Shakir (ar-EG-ShakirNeural)",
        engine=TTSEngine.EDGE,
    ),
    "ar-EG-SalmaNeural": VoicePreset(
        voice_id="ar-EG-SalmaNeural",
        label="Edge TTS — Salma (ar-EG-SalmaNeural)",
        engine=TTSEngine.EDGE,
    ),
    "ar-SA-HamedNeural": VoicePreset(
        voice_id="ar-SA-HamedNeural",
        label="Edge TTS — Hamed MSA (ar-SA-HamedNeural)",
        engine=TTSEngine.EDGE,
    ),
    "ar-AE-HamdanNeural": VoicePreset(
        voice_id="ar-AE-HamdanNeural",
        label="Edge TTS — Hamdan MSA (ar-AE-HamdanNeural)",
        engine=TTSEngine.EDGE,
    ),
    "ar-SA-ZariyahNeural": VoicePreset(
        voice_id="ar-SA-ZariyahNeural",
        label="Edge TTS — Zariyah MSA (ar-SA-ZariyahNeural)",
        engine=TTSEngine.EDGE,
    ),
}

VOICE_PRESETS: dict[str, VoicePreset] = {
    **GEMINI_VOICE_PRESETS,
    **EDGE_VOICE_PRESETS,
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

    stage: PipelineStage
    message: str
    progress: float  # 0.0 .. 1.0


@dataclass(frozen=True)
class DubbingRequest:
    """User parameters for a dubbing run."""

    url: str
    provider: ProviderName = ProviderName.AUTO
    mode: DubbingMode = DubbingMode.FULL
    style: ArabicStyle = ArabicStyle.EGYPTIAN
    tts_engine: TTSEngine = TTSEngine.AUTO
    voice: str = DEFAULT_GEMINI_VOICE_ID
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


class SegmentStatus(str, Enum):
    """Lifecycle status of a single real-time dubbed segment."""

    PENDING = "pending"
    PROCESSING = "processing"
    READY = "ready"
    ERROR = "error"


@dataclass(frozen=True)
class TranscriptCue:
    """A single timestamped caption snippet returned by YouTube."""

    text: str
    start: float
    duration: float

    @property
    def end(self) -> float:
        return self.start + max(0.0, self.duration)


@dataclass(frozen=True)
class TimedSegment:
    """A natural ~15-24s speech window grouped from consecutive TranscriptCues."""

    index: int
    start: float
    end: float
    text: str

    @property
    def duration(self) -> float:
        return max(0.5, self.end - self.start)


@dataclass(frozen=True)
class DubbedSegment:
    """A synthesized real-time Arabic audio segment aligned to a TimedSegment."""

    index: int
    start: float
    end: float
    source_text: str
    arabic_text: str
    audio_path: Path
    audio_duration: float
    provider: str
