"""Core domain models for yt-tech-dubber.

Vocabulary follows GLOSSARY.md:
SourceVideo, ArabicStyle, ProviderName, VoicePreset, ProviderFailure,
TranslationResult, TranscriptCue, TimedSegment, DubbedSegment,
DownloadMergeRequest, VideoProbeInfo.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path


class ArabicStyle(str, Enum):
    """Spoken Arabic register for the Dubbing Script."""

    EGYPTIAN = "egyptian"
    MSA = "msa"


class ProviderName(str, Enum):
    """Supported AI Provider identifiers (Google AI Studio only)."""

    GEMINI = "gemini"


@dataclass(frozen=True)
class VoicePreset:
    """Curated Arabic neural voice configuration (Google AI Studio Gemini Native TTS)."""

    voice_id: str
    label: str


DEFAULT_GEMINI_VOICE_ID = "Charon"
DEFAULT_VOICE_ID = DEFAULT_GEMINI_VOICE_ID
DEFAULT_SPEECH_RATE_PCT = 5
DEFAULT_SPEECH_RATE = "+5%"
MIN_SPEECH_RATE_PCT = -10
MAX_SPEECH_RATE_PCT = 30

GEMINI_VOICE_PRESETS: dict[str, VoicePreset] = {
    "Charon": VoicePreset(
        voice_id="Charon",
        label="Gemini Studio — Charon (Egyptian/Arabic Male — Recommended)",
    ),
    "Orus": VoicePreset(
        voice_id="Orus",
        label="Gemini Studio — Orus (Warm Male Narrator)",
    ),
    "Puck": VoicePreset(
        voice_id="Puck",
        label="Gemini Studio — Puck (Energetic Male Podcaster)",
    ),
    "Kore": VoicePreset(
        voice_id="Kore",
        label="Gemini Studio — Kore (Clear Female Host)",
    ),
    "Aoede": VoicePreset(
        voice_id="Aoede",
        label="Gemini Studio — Aoede (Warm Female Narrator)",
    ),
}

VOICE_PRESETS: dict[str, VoicePreset] = dict(GEMINI_VOICE_PRESETS)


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


class ExportKind(str, Enum):
    """Kind of downloadable output produced by a Download Merge Job."""

    VIDEO_DUBBED = "video_dubbed"
    VIDEO_ONLY = "video_only"
    AUDIO_DUBBED = "audio_dubbed"


class OutputFormat(str, Enum):
    """Supported Export Formats for video and audio-only outputs."""

    MP4 = "mp4"
    MKV = "mkv"
    WEBM = "webm"
    MP3 = "mp3"
    M4A = "m4a"
    WAV = "wav"
    OPUS = "opus"


VIDEO_OUTPUT_FORMATS: frozenset[OutputFormat] = frozenset(
    {OutputFormat.MP4, OutputFormat.MKV, OutputFormat.WEBM}
)
AUDIO_OUTPUT_FORMATS: frozenset[OutputFormat] = frozenset(
    {OutputFormat.MP3, OutputFormat.M4A, OutputFormat.WAV, OutputFormat.OPUS}
)


class AudioMixMode(str, Enum):
    """How the Arabic dubbing track combines with the source video's English audio."""

    VOICEOVER_DUCK = "voiceover_duck"
    REPLACE = "replace"
    DUAL_TRACK = "dual_track"


class JobStage(str, Enum):
    """Lifecycle stage for a background Download Merge Job."""

    QUEUED = "queued"
    PROBING = "probing"
    DOWNLOADING = "downloading"
    DUBBING = "dubbing"
    MERGING = "merging"
    PAUSED_QUOTA = "paused_quota"
    DONE = "done"
    ERROR = "error"
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class VideoFormatOption:
    """A single selectable resolution tier reported by yt-dlp probing."""

    height: int
    label: str
    fps: int | None
    ext: str
    vcodec: str
    filesize_approx: int | None
    format_selector: str


@dataclass(frozen=True)
class VideoProbeInfo:
    """Metadata and available quality tiers extracted from a Source Video."""

    video_id: str
    title: str
    channel: str
    duration: float
    thumbnail_url: str
    qualities: tuple[VideoFormatOption, ...]
    has_english_captions: bool


@dataclass(frozen=True)
class DownloadMergeRequest:
    """Parameters for a background Download Merge Job."""

    url: str
    export_kind: ExportKind = ExportKind.VIDEO_DUBBED
    quality_height: int = 1080
    output_format: OutputFormat = OutputFormat.MP4
    audio_mix_mode: AudioMixMode = AudioMixMode.VOICEOVER_DUCK
    duck_volume_pct: int = 12
    embed_subtitles: bool = True
    provider: ProviderName = ProviderName.GEMINI
    style: ArabicStyle = ArabicStyle.EGYPTIAN
    voice: str = DEFAULT_GEMINI_VOICE_ID
    rate: int | str = DEFAULT_SPEECH_RATE
    output_dir: Path = Path("outputs")
