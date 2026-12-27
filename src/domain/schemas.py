"""Unified Pydantic v2 schemas for API requests, responses, and persisted JobManifest."""

from __future__ import annotations

import time
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.domain.models import (
    ArabicStyle,
    AudioMixMode,
    DEFAULT_SPEECH_RATE,
    ExportKind,
    JobStage,
    OutputFormat,
)

MANIFEST_SCHEMA_VERSION = 1


# ---------------------------------------------------------------------------
# Request payloads (shared across FastAPI routers)
# ---------------------------------------------------------------------------


class ProbePayload(BaseModel):
    """Request body for POST /api/probe."""

    url: str = Field(..., min_length=3)


class DownloadMergeJobPayload(BaseModel):
    """Request body for POST /api/jobs and POST /api/jobs/preflight."""

    url: str = Field(..., min_length=3)
    export_kind: ExportKind = ExportKind.VIDEO_DUBBED
    quality_height: int = Field(default=1080, ge=144, le=4320)
    output_format: OutputFormat = OutputFormat.MP4
    audio_mix_mode: AudioMixMode = AudioMixMode.VOICEOVER_DUCK
    duck_volume_pct: int = Field(default=12, ge=0, le=100)
    embed_subtitles: bool = True
    provider: str | None = None
    style: ArabicStyle = ArabicStyle.EGYPTIAN
    tts_engine: str | None = None
    voice: str = ""
    rate: int | str = DEFAULT_SPEECH_RATE


class CuePayload(BaseModel):
    """Single caption cue provided by Chrome Extension or Studio Live client."""

    text: str
    start: float = Field(ge=0.0)
    duration: float = Field(default=0.0, ge=0.0)


class CreateSessionPayload(BaseModel):
    """Request body for POST /api/sessions."""

    url: str = Field(..., min_length=3)
    provider: str | None = None
    style: ArabicStyle = ArabicStyle.EGYPTIAN
    tts_engine: str | None = None
    voice: str = ""
    rate: int | str = DEFAULT_SPEECH_RATE
    start_time: float = Field(default=0.0, ge=0.0)
    title: str | None = None
    cues: list[CuePayload] | None = None


class SystemConfigPayload(BaseModel):
    """Request body for POST /api/system/config."""

    output_dir: str = Field(..., min_length=1)


class RevealPayload(BaseModel):
    """Request body for POST /api/system/reveal."""

    filename: str | None = None
    open_folder: bool = False


class SystemKeysPayload(BaseModel):
    """Request body for POST /api/system/keys."""

    values: dict[str, str] = Field(default_factory=dict)
    clear: list[str] = Field(default_factory=list)


class ClientErrorPayload(BaseModel):
    """Request body for POST /api/system/client-error."""

    source: str = Field(default="window", max_length=64)
    message: str = Field(..., min_length=1, max_length=1000)
    stack: str = Field(default="", max_length=4000)
    url: str = Field(default="", max_length=500)
    line: int | None = None
    col: int | None = None
    context: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Response schemas (OpenAPI contracts matching existing JSON payloads 1:1)
# ---------------------------------------------------------------------------


class VideoQualityResponse(BaseModel):
    height: int
    label: str
    fps: float | int | None = None
    ext: str
    vcodec: str
    filesize_approx: int | None = None
    format_selector: str


class ProbeResponse(BaseModel):
    video_id: str
    title: str
    channel: str
    duration: float | int | None = None
    thumbnail_url: str
    has_english_captions: bool
    qualities: list[VideoQualityResponse]


class QuotaPreflightResponse(BaseModel):
    segments_total: int
    segments_cached: int
    tts_requests_needed: int
    tts_capacity_remaining: int
    sufficient: bool
    message_ar: str


class JobResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    job_id: str
    video_id: str
    url: str
    title: str
    export_kind: str
    quality_height: int
    output_format: str
    audio_mix_mode: str
    duck_volume_pct: int
    embed_subtitles: bool
    style: str
    voice: str
    stage: str
    progress: float
    message: str
    output_path: str | None = None
    output_filename: str | None = None
    stream_url: str | None = None
    srt_path: str | None = None
    script_path: str | None = None
    filesize_bytes: int | None = None
    duration: float | None = None
    error: str | None = None
    resumable: bool = False
    created_at: float
    updated_at: float


class JobListResponse(BaseModel):
    jobs: list[JobResponse]


class VoiceOptionResponse(BaseModel):
    label: str
    id: str


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    status: str
    app: str
    name: str
    version: str
    default_voice: str
    voices: list[VoiceOptionResponse]
    configured_providers: list[str]
    configured_key_count: int
    providers: list[str]
    output_dir: str
    ffmpeg_available: bool
    ffprobe_available: bool
    ytdlp_available: bool
    all_deps_ready: bool
    missing_deps: list[str]
    usage_ledger: dict[str, Any]


# ---------------------------------------------------------------------------
# Persisted JobManifest schema
# ---------------------------------------------------------------------------


class JobManifestSchema(BaseModel):
    """Strict validated schema for <output_dir>/_jobs/<job_id>/manifest.json."""

    model_config = ConfigDict(extra="ignore")

    schema_version: int = MANIFEST_SCHEMA_VERSION
    job_id: str
    request: dict[str, Any]
    video_id: str
    stage: str = JobStage.QUEUED.value
    segments_total: int = Field(default=0, ge=0)
    segments_done: list[int] = Field(default_factory=list)
    source_video_path: str | None = None
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)
    error: str | None = None
    title: str = ""
    message: str = ""
    progress: float = 0.0
    output_path: str | None = None
    output_filename: str | None = None
    srt_path: str | None = None
    script_path: str | None = None
    filesize_bytes: int | None = None
    duration: float | None = None

    @field_validator("job_id", "video_id", mode="before")
    @classmethod
    def _non_empty_id(cls, value: Any) -> str:
        cleaned = str(value or "").strip()
        if not cleaned:
            raise ValueError("Manifest identifier must be non-empty.")
        return cleaned

    @field_validator("request", mode="before")
    @classmethod
    def _validate_request_dict(cls, value: Any) -> dict[str, Any]:
        if not isinstance(value, dict) or not str(value.get("url") or "").strip():
            raise ValueError("Manifest request must be a JSON object with a non-empty url.")
        return dict(value)

    @field_validator("stage", mode="before")
    @classmethod
    def _coerce_stage(cls, value: Any) -> str:
        return str(value or JobStage.QUEUED.value)

    @field_validator("segments_total", mode="before")
    @classmethod
    def _coerce_segments_total(cls, value: Any) -> int:
        try:
            return max(0, int(value or 0))
        except (TypeError, ValueError):
            return 0

    @field_validator("segments_done", mode="before")
    @classmethod
    def _clean_segments_done(cls, value: Any) -> list[int]:
        if not isinstance(value, list):
            return []
        return sorted({int(i) for i in value if isinstance(i, int) and not isinstance(i, bool)})

    @field_validator("created_at", "updated_at", mode="before")
    @classmethod
    def _coerce_timestamp(cls, value: Any) -> float:
        if value is None or value == "":
            return time.time()
        return float(value)

    @field_validator("progress", mode="before")
    @classmethod
    def _coerce_progress(cls, value: Any) -> float:
        if value is None or value == "":
            return 0.0
        return float(value)

    @field_validator("title", "message", mode="before")
    @classmethod
    def _coerce_text(cls, value: Any) -> str:
        return str(value or "")

    @field_validator(
        "source_video_path",
        "output_path",
        "output_filename",
        "srt_path",
        "script_path",
        mode="before",
    )
    @classmethod
    def _coerce_optional_path(cls, value: Any) -> str | None:
        return str(value) if value else None

    @field_validator("error", mode="before")
    @classmethod
    def _coerce_optional_error(cls, value: Any) -> str | None:
        return str(value) if value is not None else None

    @field_validator("filesize_bytes", mode="before")
    @classmethod
    def _coerce_optional_int(cls, value: Any) -> int | None:
        return int(value) if isinstance(value, int) and not isinstance(value, bool) else None

    @field_validator("duration", mode="before")
    @classmethod
    def _coerce_optional_float(cls, value: Any) -> float | None:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        return None

    @field_validator("schema_version", mode="before")
    @classmethod
    def _coerce_schema_version(cls, value: Any) -> int:
        try:
            return int(value or MANIFEST_SCHEMA_VERSION)
        except (TypeError, ValueError):
            return MANIFEST_SCHEMA_VERSION
