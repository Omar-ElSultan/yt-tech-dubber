"""Background Download + Dub + Merge job manager delegating to ExportJobRunner."""

from __future__ import annotations

import fnmatch
import os
import shutil
import threading
import time
import uuid
from collections.abc import Collection
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote

from src.infra.diagnostics import log_event
from src.media.downloader import download_audio_for_transcription, download_source_video
from src.pipeline.export_job import (
    EXPORT_WINDOW_PROFILE,
    ExportCancelledError,
    ExportJobRunner,
    JOBS_DIR_NAME,
    JobManifest,
    NON_TERMINAL_STAGES,
    TMP_DIR_NAME,
    build_export_stem,
    deserialize_request,
    export_cache_dir,
    load_manifest,
    save_manifest,
    scan_manifests,
    serialize_request,
)
from src.providers.gemini_gateway import GeminiGateway, UsageLedger
from src.providers.llm_router import LLMRouter
from src.media.merger import (
    AlignReport,
    build_aligned_dub_track,
    export_dubbed_audio,
    merge_video_and_dub,
    probe_media_streams,
    remux_video_container,
)
from src.domain.models import (
    AUDIO_OUTPUT_FORMATS,
    ArabicStyle,
    AudioMixMode,
    DownloadMergeRequest,
    ExportKind,
    JobStage,
    OutputFormat,
    TranscriptCue,
    VIDEO_OUTPUT_FORMATS,
)
from src.pipeline.realtime import DEFAULT_LIVE_CACHE_DIR, LiveSessionManager
from src.infra.secrets_store import get_gemini_api_keys
from src.pipeline.segment_store import SegmentStore, evict_cache
from src.media.transcript import (
    NoCaptionsError,
    extract_video_id,
    fetch_transcript_cues,
    fetch_video_title,
    group_cues_into_segments,
)
from src.providers.tts import (
    DEFAULT_GEMINI_TTS_MODEL,
    GEMINI_TTS_FALLBACK_MODELS,
    default_voice_for_env,
    format_speech_rate,
    parse_speech_rate_pct,
)

LIBRARY_MEDIA_EXTENSIONS: frozenset[str] = frozenset(
    {".mp4", ".mkv", ".webm", ".mp3", ".m4a", ".wav", ".opus", ".srt", ".txt"}
)
_VIDEO_EXTS = frozenset({".mp4", ".mkv", ".webm"})
_AUDIO_EXTS = frozenset({".mp3", ".m4a", ".wav", ".opus"})
_MAX_RETAINED_JOBS = 100
DEFAULT_GEMINI_TTS_DAILY_LIMIT = 10
DEFAULT_TERMINAL_JOB_TTL_S = 24 * 3600.0
_RUNNING_JOB_STAGES: frozenset[JobStage] = frozenset(
    {
        JobStage.QUEUED,
        JobStage.PROBING,
        JobStage.DOWNLOADING,
        JobStage.DUBBING,
        JobStage.MERGING,
    }
)
_TERMINAL_JOB_STAGES: frozenset[str] = frozenset(
    {
        JobStage.DONE.value,
        JobStage.CANCELLED.value,
        JobStage.ERROR.value,
    }
)


@dataclass(frozen=True)
class HygieneSweepReport:
    """Summary of stale temp dirs, old terminal jobs, stray tmp files, and cache bytes swept."""

    tmp_entries_removed: int = 0
    job_dirs_removed: int = 0
    stray_tmp_files_removed: int = 0
    cache_bytes_freed: int = 0


class JobCancelledError(ExportCancelledError):
    """Internal signal raised when a running Download Merge Job is cancelled."""


@dataclass(frozen=True)
class QuotaPreflight:
    """Estimated TTS request demand versus remaining daily capacity for an export job."""

    segments_total: int
    segments_cached: int
    tts_requests_needed: int
    tts_capacity_remaining: int
    sufficient: bool
    message_ar: str


def get_tts_daily_limit() -> int:
    """Read GEMINI_TTS_DAILY_LIMIT from the environment (default 10)."""
    raw = (os.environ.get("GEMINI_TTS_DAILY_LIMIT") or "").strip()
    if not raw:
        return DEFAULT_GEMINI_TTS_DAILY_LIMIT
    try:
        return max(0, int(raw))
    except ValueError:
        return DEFAULT_GEMINI_TTS_DAILY_LIMIT


def _tts_model_chain() -> list[str]:
    primary = (os.environ.get("GEMINI_TTS_MODEL") or DEFAULT_GEMINI_TTS_MODEL).strip()
    return [primary] + [m for m in GEMINI_TTS_FALLBACK_MODELS if m != primary]


def _export_cache_dir(
    cache_root: Path,
    video_id: str,
    style: ArabicStyle,
    voice: str,
    formatted_rate: str,
) -> Path:
    return export_cache_dir(cache_root, video_id, style, voice, formatted_rate)


def _build_export_stem(title: str, video_id: str, request: DownloadMergeRequest) -> str:
    return build_export_stem(title, video_id, request)


def _build_preflight_message_ar(
    *,
    segments_total: int,
    segments_cached: int,
    tts_requests_needed: int,
    tts_capacity_remaining: int,
    sufficient: bool,
) -> str:
    if segments_total == 0:
        return "لم يتم العثور على مقاطع قابلة للدبلجة لهذا الفيديو."
    if tts_requests_needed == 0:
        return (
            f"جميع المقاطع ({segments_cached} من {segments_total}) محفوظة مسبقاً — "
            "لن يتم استهلاك أي طلبات صوت جديدة."
        )
    cached_clause = (
        f" ({segments_cached} من {segments_total} محفوظ مسبقاً)" if segments_cached > 0 else ""
    )
    if sufficient:
        return (
            f"الحصة المتبقية كافية: يحتاج الفيديو {tts_requests_needed} طلب صوت"
            f"{cached_clause}، والمتبقي اليوم {tts_capacity_remaining} طلب."
        )
    if tts_capacity_remaining <= 0:
        return (
            f"تحذير الحصة: يحتاج الفيديو {tts_requests_needed} طلب صوت{cached_clause}، "
            "لكن المتبقي اليوم 0 طلب. أضف مفتاح Google AI Studio احتياطي من الإعدادات "
            "أو أعد المحاولة بعد تجديد الحصة."
        )
    return (
        f"تحذير الحصة: يحتاج الفيديو {tts_requests_needed} طلب صوت{cached_clause}، "
        f"لكن المتبقي اليوم {tts_capacity_remaining} طلب فقط. "
        "قد يتوقف التصدير قبل الاكتمال — أضف مفتاح Google AI Studio احتياطي لمضاعفة الحصة."
    )


def _library_stream_url(filename: str) -> str:
    return f"/api/library/file/{quote(filename, safe='')}"


@dataclass
class _JobRecord:
    job_id: str
    request: DownloadMergeRequest
    stage: JobStage = JobStage.QUEUED
    progress: float = 0.0
    message: str = "في قائمة الانتظار"
    video_id: str = ""
    title: str = ""
    output_path: str | None = None
    output_filename: str | None = None
    srt_path: str | None = None
    script_path: str | None = None
    filesize_bytes: int | None = None
    duration: float | None = None
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    cancel_event: threading.Event = field(default_factory=threading.Event)
    preflight_warning: str | None = None
    prefetched_cues: list[TranscriptCue] | None = None
    resumable: bool = False
    manifest: JobManifest | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "video_id": self.video_id,
            "url": self.request.url,
            "title": self.title or self.video_id,
            "export_kind": self.request.export_kind.value,
            "quality_height": self.request.quality_height,
            "output_format": self.request.output_format.value,
            "audio_mix_mode": self.request.audio_mix_mode.value,
            "duck_volume_pct": self.request.duck_volume_pct,
            "embed_subtitles": self.request.embed_subtitles,
            "style": self.request.style.value,
            "voice": self.request.voice,
            "stage": self.stage.value,
            "progress": round(max(0.0, min(1.0, self.progress)), 3),
            "message": self.message,
            "output_path": self.output_path,
            "output_filename": self.output_filename,
            "stream_url": (
                _library_stream_url(self.output_filename) if self.output_filename else None
            ),
            "srt_path": self.srt_path,
            "script_path": self.script_path,
            "filesize_bytes": self.filesize_bytes,
            "duration": self.duration,
            "error": self.error,
            "resumable": bool(self.resumable),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


def validate_export_request(request: DownloadMergeRequest) -> None:
    """Validate export kind, container format, mix mode, ducking range, and speech rate."""
    extract_video_id(request.url)
    if request.export_kind in (ExportKind.VIDEO_DUBBED, ExportKind.VIDEO_ONLY):
        if request.output_format not in VIDEO_OUTPUT_FORMATS:
            raise ValueError(
                f"Format '{request.output_format.value}' is not valid for video export. "
                "Choose mp4, mkv, or webm."
            )
    elif request.export_kind == ExportKind.AUDIO_DUBBED:
        if request.output_format not in AUDIO_OUTPUT_FORMATS:
            raise ValueError(
                f"Format '{request.output_format.value}' is not valid for audio export. "
                "Choose mp3, m4a, wav, or opus."
            )
    if (
        request.export_kind == ExportKind.VIDEO_DUBBED
        and request.audio_mix_mode == AudioMixMode.DUAL_TRACK
        and request.output_format == OutputFormat.WEBM
    ):
        raise ValueError("dual_track audio mode is supported only for MP4 and MKV containers.")
    if not (0 <= int(request.duck_volume_pct) <= 100):
        raise ValueError("duck_volume_pct must be between 0 and 100.")
    parse_speech_rate_pct(request.rate)


class DownloadJobManager:
    """Thin manager tracking background export jobs backed by ExportJobRunner and JobManifest."""

    def __init__(
        self,
        *,
        session_manager: LiveSessionManager | None = None,
        gateway: GeminiGateway | None = None,
        cache_root: Path | str | None = None,
        output_dir: Path | str | None = None,
        router_factory: Callable[[], LLMRouter] | None = None,
        transcript_api_cls: Any = None,
        auto_fit_duration: bool | None = None,
        download_fn: Callable[..., Path] = download_source_video,
        download_audio_fn: Callable[..., Path] = download_audio_for_transcription,
        remux_fn: Callable[..., Path] = remux_video_container,
        build_track_fn: Callable[..., AlignReport | Path] = build_aligned_dub_track,
        merge_fn: Callable[..., Path] = merge_video_and_dub,
        export_audio_fn: Callable[..., Path] = export_dubbed_audio,
        probe_media_fn: Callable[[Path | str], dict[str, Any]] = probe_media_streams,
        title_fn: Callable[[str], str] = fetch_video_title,
    ) -> None:
        self._session_manager = session_manager
        self._gateway = gateway
        self._cache_root: Path | None = Path(cache_root) if cache_root is not None else None
        self._router_factory = router_factory
        self._transcript_api_cls = transcript_api_cls
        self._auto_fit_duration = auto_fit_duration
        self._download_fn = download_fn
        self._download_audio_fn = download_audio_fn
        self._remux_fn = remux_fn
        self._build_track_fn = build_track_fn
        self._merge_fn = merge_fn
        self._export_audio_fn = export_audio_fn
        self._probe_media_fn = probe_media_fn
        self._title_fn = title_fn

        self._lock = threading.Lock()
        self._jobs: dict[str, _JobRecord] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._reserved_stems: set[Path] = set()
        self._pending_cues: dict[str, list[TranscriptCue]] = {}

        if output_dir is not None:
            self.load_manifests_from_disk(output_dir)

    def _active_gateway(self) -> GeminiGateway:
        if self._gateway is not None:
            return self._gateway
        if self._session_manager is not None and self._session_manager.gateway is not None:
            return self._session_manager.gateway
        return GeminiGateway(
            keys=get_gemini_api_keys(load_env=False),
            ledger=UsageLedger(persist=False),
        )

    def _effective_cache_root(self, fallback_output_dir: Path | None = None) -> Path:
        if self._cache_root is not None:
            return self._cache_root
        if self._session_manager is not None:
            sm_root = getattr(self._session_manager, "_cache_root", None)
            if sm_root is not None:
                return Path(sm_root)
        if fallback_output_dir is not None:
            return Path(fallback_output_dir) / "_live_cache"
        return DEFAULT_LIVE_CACHE_DIR

    def _effective_router_factory(self) -> Callable[[], LLMRouter] | None:
        if self._router_factory is not None:
            return self._router_factory
        if self._session_manager is not None and getattr(
            self._session_manager, "_has_custom_router_factory", False
        ):
            return getattr(self._session_manager, "_router_factory", None)
        return None

    def _effective_transcript_api_cls(self) -> Any:
        if self._transcript_api_cls is not None:
            return self._transcript_api_cls
        if self._session_manager is not None:
            return getattr(self._session_manager, "_transcript_api_cls", None)
        return None

    def _effective_auto_fit(self) -> bool:
        if self._auto_fit_duration is not None:
            return self._auto_fit_duration
        if self._session_manager is not None:
            return bool(getattr(self._session_manager, "_auto_fit_duration", True))
        return True

    def load_manifests_from_disk(self, output_dir: Path | str) -> int:
        """Scan <output_dir>/_jobs/*/manifest.json and load non-terminal jobs as resumable."""
        out_path = Path(output_dir)
        loaded = 0
        for manifest in scan_manifests(out_path):
            if manifest.stage not in NON_TERMINAL_STAGES:
                continue
            try:
                req = deserialize_request(manifest.request, fallback_output_dir=out_path)
            except Exception as exc:
                log_event(
                    "jobs",
                    f"Skipping manifest {manifest.job_id} with invalid request: {exc}",
                    level="WARNING",
                )
                continue

            if manifest.stage == JobStage.PAUSED_QUOTA.value:
                restored_stage = JobStage.PAUSED_QUOTA
                restored_msg = (
                    manifest.message
                    or manifest.error
                    or "توقف التصدير مؤقتاً بسبب الحصة اليومية — اضغط «إعادة المحاولة» للاستئناف."
                )
                restored_err = manifest.error or restored_msg
            else:
                restored_stage = JobStage.ERROR
                restored_err = manifest.error or "توقفت المهمة قبل الاكتمال."
                restored_msg = "توقفت المهمة قبل الاكتمال — اضغط «إعادة المحاولة» للاستئناف."

            progress = manifest.progress
            if manifest.segments_total > 0 and manifest.segments_done:
                seg_frac = len(manifest.segments_done) / float(manifest.segments_total)
                progress = max(progress, min(0.85, 0.05 + 0.80 * seg_frac))

            record = _JobRecord(
                job_id=manifest.job_id,
                request=req,
                stage=restored_stage,
                progress=progress,
                message=restored_msg,
                video_id=manifest.video_id,
                title=manifest.title or manifest.video_id,
                output_path=manifest.output_path,
                output_filename=manifest.output_filename,
                srt_path=manifest.srt_path,
                script_path=manifest.script_path,
                filesize_bytes=manifest.filesize_bytes,
                duration=manifest.duration,
                error=restored_err,
                created_at=manifest.created_at,
                updated_at=manifest.updated_at,
                resumable=True,
                manifest=manifest,
            )
            with self._lock:
                if manifest.job_id not in self._jobs:
                    self._jobs[manifest.job_id] = record
                    loaded += 1
        return loaded

    def preflight(self, request: DownloadMergeRequest) -> QuotaPreflight:
        """Estimate required TTS requests vs remaining daily capacity without burning quota."""
        validate_export_request(request)
        daily_limit = get_tts_daily_limit()
        capacity = self._active_gateway().available_tts_capacity(
            _tts_model_chain(), daily_limit
        )

        if request.export_kind == ExportKind.VIDEO_ONLY:
            return QuotaPreflight(
                segments_total=0,
                segments_cached=0,
                tts_requests_needed=0,
                tts_capacity_remaining=capacity,
                sufficient=True,
                message_ar="تصدير الفيديو الأصلي لا يستهلك من حصة توليد الصوت.",
            )

        video_id = extract_video_id(request.url)
        resolved_voice = (request.voice or "").strip() or default_voice_for_env()
        formatted_rate = format_speech_rate(request.rate)

        api_cls = self._effective_transcript_api_cls()
        fetched_cues = fetch_transcript_cues(video_id, api_cls=api_cls)
        with self._lock:
            if len(self._pending_cues) >= 8:
                self._pending_cues.clear()
            self._pending_cues[video_id] = list(fetched_cues)

        segments = group_cues_into_segments(
            fetched_cues,
            min_window_sec=float(EXPORT_WINDOW_PROFILE["min_window_sec"]),
            max_window_sec=float(EXPORT_WINDOW_PROFILE["max_window_sec"]),
            max_chars=int(EXPORT_WINDOW_PROFILE["max_chars"]),
        )
        cache_root = self._effective_cache_root(Path(request.output_dir))
        cache_dir = export_cache_dir(
            cache_root, video_id, request.style, resolved_voice, formatted_rate
        )

        segments_total = len(segments)
        segments_cached = 0
        if segments_total > 0 and cache_dir.exists():
            store = SegmentStore(cache_dir)
            for seg in segments:
                # Only validate segments whose commit marker exists; never touch in-flight WAV writes.
                if store.meta_path(seg.index).exists() and store.load(seg) is not None:
                    segments_cached += 1

        tts_requests_needed = max(0, segments_total - segments_cached)
        sufficient = (tts_requests_needed == 0) or (capacity >= tts_requests_needed)
        message_ar = _build_preflight_message_ar(
            segments_total=segments_total,
            segments_cached=segments_cached,
            tts_requests_needed=tts_requests_needed,
            tts_capacity_remaining=capacity,
            sufficient=sufficient,
        )
        return QuotaPreflight(
            segments_total=segments_total,
            segments_cached=segments_cached,
            tts_requests_needed=tts_requests_needed,
            tts_capacity_remaining=capacity,
            sufficient=sufficient,
            message_ar=message_ar,
        )

    def _prune_old_jobs_locked(self) -> None:
        if len(self._jobs) <= _MAX_RETAINED_JOBS:
            return
        terminal = sorted(
            (
                r
                for r in self._jobs.values()
                if r.stage in (JobStage.DONE, JobStage.ERROR, JobStage.CANCELLED)
                and not r.resumable
            ),
            key=lambda r: r.created_at,
        )
        while len(self._jobs) > _MAX_RETAINED_JOBS and terminal:
            victim = terminal.pop(0)
            self._jobs.pop(victim.job_id, None)
            self._threads.pop(victim.job_id, None)

    def _reserve_unique_stem(
        self, output_dir: Path, base_stem: str, ext: str, job_id: str
    ) -> Path:
        """Guarantee concurrent jobs for the same video never clobber each other's outputs."""
        with self._lock:
            candidate = output_dir / f"{base_stem}.{ext}"
            if candidate in self._reserved_stems:
                candidate = output_dir / f"{base_stem}_{job_id[:6]}.{ext}"
            self._reserved_stems.add(candidate)
            return candidate

    def _release_reserved_stem(self, path: Path | None) -> None:
        if path is None:
            return
        with self._lock:
            self._reserved_stems.discard(path)

    def _build_runner(self, output_dir: Path) -> ExportJobRunner:
        return ExportJobRunner(
            gateway=self._active_gateway(),
            cache_root=self._effective_cache_root(output_dir),
            router_factory=self._effective_router_factory(),
            transcript_api_cls=self._effective_transcript_api_cls(),
            download_fn=self._download_fn,
            download_audio_fn=self._download_audio_fn,
            remux_fn=self._remux_fn,
            build_track_fn=self._build_track_fn,
            merge_fn=self._merge_fn,
            export_audio_fn=self._export_audio_fn,
            probe_media_fn=self._probe_media_fn,
            title_fn=self._title_fn,
            auto_fit_duration=self._effective_auto_fit(),
            reserve_output_path_fn=self._reserve_unique_stem,
            release_output_path_fn=self._release_reserved_stem,
        )

    def start_job(self, request: DownloadMergeRequest) -> dict[str, Any]:
        validate_export_request(request)
        video_id = extract_video_id(request.url)
        job_id = uuid.uuid4().hex[:12]

        initial_message = "في قائمة الانتظار"
        preflight_warning: str | None = None
        prefetched_cues: list[TranscriptCue] | None = None
        try:
            pf = self.preflight(request)
            with self._lock:
                prefetched_cues = self._pending_cues.pop(video_id, None)
            if not pf.sufficient and pf.message_ar:
                preflight_warning = pf.message_ar
                initial_message = pf.message_ar
        except NoCaptionsError:
            with self._lock:
                self._pending_cues.pop(video_id, None)
            initial_message = "لا توجد ترجمة نصية — سيتم التفريغ الصوتي عبر Gemini"
        except Exception:
            with self._lock:
                self._pending_cues.pop(video_id, None)

        manifest = JobManifest(
            job_id=job_id,
            request=serialize_request(request),
            video_id=video_id,
            stage=JobStage.QUEUED.value,
            message=initial_message,
        )
        try:
            save_manifest(manifest, Path(request.output_dir))
        except Exception:
            pass

        record = _JobRecord(
            job_id=job_id,
            request=request,
            video_id=video_id,
            message=initial_message,
            preflight_warning=preflight_warning,
            prefetched_cues=prefetched_cues,
            resumable=False,
            manifest=manifest,
        )

        with self._lock:
            self._prune_old_jobs_locked()
            self._jobs[job_id] = record
            initial_snapshot = record.to_dict()

        self._spawn_worker(record)
        return initial_snapshot

    def _spawn_worker(self, record: _JobRecord) -> None:
        worker = threading.Thread(
            target=self._run_job,
            args=(record,),
            name=f"dl-merge-{record.video_id}-{record.job_id[:6]}",
            daemon=True,
        )
        with self._lock:
            self._threads[record.job_id] = worker
        worker.start()

    def _sync_record_from_manifest(self, record: _JobRecord, manifest: JobManifest) -> None:
        with self._lock:
            if record.cancel_event.is_set() and manifest.stage != JobStage.CANCELLED.value:
                return
            try:
                stage = JobStage(manifest.stage)
            except ValueError:
                stage = JobStage.ERROR
            record.stage = stage
            record.progress = manifest.progress
            record.message = manifest.message
            if manifest.title:
                record.title = manifest.title
            record.output_path = manifest.output_path
            record.output_filename = manifest.output_filename
            record.srt_path = manifest.srt_path
            record.script_path = manifest.script_path
            record.filesize_bytes = manifest.filesize_bytes
            record.duration = manifest.duration
            record.error = manifest.error
            record.resumable = stage in (JobStage.PAUSED_QUOTA, JobStage.ERROR)
            record.manifest = manifest
            record.updated_at = manifest.updated_at

    def _run_job(self, record: _JobRecord) -> None:
        req = record.request
        output_dir = Path(req.output_dir)
        manifest = record.manifest or JobManifest(
            job_id=record.job_id,
            request=serialize_request(req),
            video_id=record.video_id,
            stage=JobStage.QUEUED.value,
            title=record.title,
            created_at=record.created_at,
        )
        runner = self._build_runner(output_dir)

        def _on_progress(progress: float, message: str) -> None:
            with self._lock:
                if record.cancel_event.is_set() or record.stage == JobStage.CANCELLED:
                    return
                record.progress = progress
                record.message = message
                record.updated_at = time.time()

        final_manifest = runner.run(
            manifest,
            on_progress=_on_progress,
            cancel_event=record.cancel_event,
            on_stage_change=lambda mf: self._sync_record_from_manifest(record, mf),
            prefetched_cues=record.prefetched_cues,
            preflight_warning=record.preflight_warning,
        )
        self._sync_record_from_manifest(record, final_manifest)

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            record = self._jobs.get(job_id)
            return record.to_dict() if record is not None else None

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            records = sorted(self._jobs.values(), key=lambda r: r.created_at, reverse=True)
            return [r.to_dict() for r in records]

    def retry_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                return None
            if record.stage not in (
                JobStage.PAUSED_QUOTA,
                JobStage.ERROR,
                JobStage.CANCELLED,
                JobStage.DONE,
            ):
                raise ValueError("المهمة قيد التنفيذ بالفعل.")
            is_done = record.stage == JobStage.DONE
            req = record.request
            prev_thread = self._threads.get(job_id)

        if is_done:
            if not (req.voice or "").strip():
                req = replace(req, voice=default_voice_for_env())
            return self.start_job(req)

        if prev_thread is not None and prev_thread.is_alive():
            prev_thread.join(timeout=3.0)

        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                return None
            if record.stage not in (
                JobStage.PAUSED_QUOTA,
                JobStage.ERROR,
                JobStage.CANCELLED,
            ):
                raise ValueError("المهمة قيد التنفيذ بالفعل.")
            if not (record.request.voice or "").strip():
                record.request = replace(record.request, voice=default_voice_for_env())

            resume_msg = "جاري استئناف المهمة من آخر مقطع محفوظ"
            record.cancel_event = threading.Event()
            record.stage = JobStage.QUEUED
            record.message = resume_msg
            record.error = None
            record.resumable = False
            record.preflight_warning = None
            record.prefetched_cues = None
            record.updated_at = time.time()

            manifest = record.manifest or JobManifest(
                job_id=record.job_id,
                request=serialize_request(record.request),
                video_id=record.video_id,
                stage=JobStage.QUEUED.value,
                title=record.title,
                created_at=record.created_at,
            )
            manifest.request = serialize_request(record.request)
            manifest.stage = JobStage.QUEUED.value
            manifest.message = resume_msg
            manifest.error = None
            record.manifest = manifest
            try:
                save_manifest(manifest, Path(record.request.output_dir))
            except Exception:
                pass
            snapshot = record.to_dict()

        self._spawn_worker(record)
        return snapshot

    def cancel_job(self, job_id: str) -> dict[str, Any] | None:
        manifest_to_save: tuple[JobManifest, Path] | None = None
        tmp_to_clean: Path | None = None
        src_to_clean: Path | None = None
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                return None
            if record.stage not in (JobStage.DONE, JobStage.CANCELLED):
                was_idle = record.stage in (JobStage.PAUSED_QUOTA, JobStage.ERROR)
                record.cancel_event.set()
                record.stage = JobStage.CANCELLED
                record.resumable = False
                record.message = "تم إلغاء المهمة"
                record.error = None
                record.updated_at = time.time()
                if was_idle and record.manifest is not None:
                    if record.manifest.source_video_path:
                        src_to_clean = Path(record.manifest.source_video_path)
                        record.manifest.source_video_path = None
                    record.manifest.stage = JobStage.CANCELLED.value
                    record.manifest.message = record.message
                    record.manifest.error = None
                    manifest_to_save = (record.manifest, Path(record.request.output_dir))
                    tmp_to_clean = Path(record.request.output_dir) / TMP_DIR_NAME / job_id
            snapshot = record.to_dict()

        if src_to_clean is not None:
            try:
                src_to_clean.unlink(missing_ok=True)
            except Exception:
                pass
        if tmp_to_clean is not None:
            shutil.rmtree(tmp_to_clean, ignore_errors=True)
        if manifest_to_save is not None:
            try:
                save_manifest(manifest_to_save[0], manifest_to_save[1])
            except Exception:
                pass
        return snapshot

    def active_job_ids(self) -> set[str]:
        """Return job IDs for currently running (in-flight) export jobs."""
        with self._lock:
            return {
                record.job_id
                for record in self._jobs.values()
                if record.stage in _RUNNING_JOB_STAGES
            }

    def active_cache_dirs(self, *, include_paused: bool = True) -> set[Path]:
        """Return resolved SegmentStore cache dirs referenced by running or resumable jobs."""
        protected: set[Path] = set()
        with self._lock:
            records = list(self._jobs.values())
        for record in records:
            is_running = record.stage in _RUNNING_JOB_STAGES
            is_resumable = include_paused and (
                record.stage == JobStage.PAUSED_QUOTA or record.resumable
            )
            if not (is_running or is_resumable):
                continue
            if record.request.export_kind == ExportKind.VIDEO_ONLY:
                continue
            cache_root = self._effective_cache_root(Path(record.request.output_dir))
            resolved_voice = (record.request.voice or "").strip() or default_voice_for_env()
            formatted_rate = format_speech_rate(record.request.rate)
            protected.add(
                export_cache_dir(
                    cache_root,
                    record.video_id,
                    record.request.style,
                    resolved_voice,
                    formatted_rate,
                ).resolve()
            )
        return protected

    def is_session_referenced(self, session: Any) -> bool:
        """Return True if any currently running export job references this session's video or cache."""
        sess_video_id = getattr(session, "video_id", None)
        sess_cache_dir = getattr(session, "cache_dir", None)
        sess_cache_norm = (
            os.path.normcase(str(Path(sess_cache_dir).resolve()))
            if sess_cache_dir is not None
            else None
        )
        with self._lock:
            running = [
                record for record in self._jobs.values() if record.stage in _RUNNING_JOB_STAGES
            ]
        for record in running:
            if sess_video_id and record.video_id == sess_video_id:
                return True
            if sess_cache_norm and record.request.export_kind != ExportKind.VIDEO_ONLY:
                cache_root = self._effective_cache_root(Path(record.request.output_dir))
                resolved_voice = (record.request.voice or "").strip() or default_voice_for_env()
                formatted_rate = format_speech_rate(record.request.rate)
                job_cache = export_cache_dir(
                    cache_root,
                    record.video_id,
                    record.request.style,
                    resolved_voice,
                    formatted_rate,
                )
                if os.path.normcase(str(job_cache.resolve())) == sess_cache_norm:
                    return True
        return False

    def close_all(self) -> None:
        with self._lock:
            for record in self._jobs.values():
                record.cancel_event.set()
            threads = list(self._threads.values())
        for thread in threads:
            if thread.is_alive():
                thread.join(timeout=3.5)


def sweep_stale_artifacts(
    output_dir: Path | str,
    *,
    cache_root: Path | str | None = None,
    now: float | None = None,
    max_terminal_job_age_s: float = DEFAULT_TERMINAL_JOB_TTL_S,
    protected_cache_dirs: Collection[Path | str] = (),
    active_job_ids: Collection[str] = (),
    max_cache_bytes: int | None = None,
) -> HygieneSweepReport:
    """Clean startup temp artifacts, expired terminal job dirs (>24h), stray .*.tmp* files, and LRU cache."""
    root = Path(output_dir)
    current_time = time.time() if now is None else float(now)
    use_fs_mtime_floor = (now is None) or (abs(current_time - time.time()) <= 3600.0)
    active_ids = set(active_job_ids)

    tmp_removed = 0
    jobs_removed = 0
    stray_removed = 0

    if root.exists() and root.is_dir():
        # 1. Remove stale _tmp/* entries (never touching currently active job IDs)
        tmp_root = root / TMP_DIR_NAME
        if tmp_root.exists() and tmp_root.is_dir() and not tmp_root.is_symlink():
            try:
                tmp_entries = list(tmp_root.iterdir())
            except OSError:
                tmp_entries = []
            for entry in tmp_entries:
                if entry.name in active_ids:
                    continue
                try:
                    if entry.is_dir() and not entry.is_symlink():
                        shutil.rmtree(entry, ignore_errors=True)
                    else:
                        entry.unlink(missing_ok=True)
                    if not entry.exists():
                        tmp_removed += 1
                except OSError:
                    continue

        # 2. Remove terminal _jobs/* directories older than max_terminal_job_age_s (default 24h)
        jobs_root = root / JOBS_DIR_NAME
        if jobs_root.exists() and jobs_root.is_dir() and not jobs_root.is_symlink():
            try:
                job_entries = list(jobs_root.iterdir())
            except OSError:
                job_entries = []
            for entry in job_entries:
                try:
                    if entry.is_symlink() or not entry.is_dir():
                        continue
                except OSError:
                    continue
                if entry.name in active_ids:
                    continue
                mf_path = entry / "manifest.json"
                manifest = load_manifest(mf_path) if mf_path.is_file() else None
                if manifest is not None:
                    if manifest.stage in NON_TERMINAL_STAGES:
                        continue
                    if manifest.stage not in _TERMINAL_JOB_STAGES:
                        continue
                    try:
                        dir_mtime = entry.stat().st_mtime
                        mf_mtime = mf_path.stat().st_mtime
                    except OSError:
                        continue
                    effective_ts = (
                        min(manifest.updated_at, dir_mtime, mf_mtime)
                        if use_fs_mtime_floor
                        else manifest.updated_at
                    )
                    if (current_time - effective_ts) > max_terminal_job_age_s:
                        shutil.rmtree(entry, ignore_errors=True)
                        if not entry.exists():
                            jobs_removed += 1
                else:
                    try:
                        dir_mtime = entry.stat().st_mtime
                    except OSError:
                        continue
                    if (current_time - dir_mtime) > max_terminal_job_age_s:
                        shutil.rmtree(entry, ignore_errors=True)
                        if not entry.exists():
                            jobs_removed += 1

        # 3. Remove stray .*.tmp* files directly inside output_dir
        try:
            root_entries = list(root.iterdir())
        except OSError:
            root_entries = []
        for entry in root_entries:
            try:
                if entry.is_symlink() or not entry.is_file():
                    continue
                if fnmatch.fnmatch(entry.name, ".*.tmp*"):
                    entry.unlink(missing_ok=True)
                    if not entry.exists():
                        stray_removed += 1
            except OSError:
                continue

    # 4. Evict LRU cache directories above size budget while protecting active sessions/jobs
    resolved_cache_root = Path(cache_root) if cache_root is not None else (root / "_live_cache")
    freed_bytes = evict_cache(
        resolved_cache_root,
        max_bytes=max_cache_bytes,
        protected_dirs=protected_cache_dirs,
    )

    return HygieneSweepReport(
        tmp_entries_removed=tmp_removed,
        job_dirs_removed=jobs_removed,
        stray_tmp_files_removed=stray_removed,
        cache_bytes_freed=freed_bytes,
    )


def resolve_library_file(output_dir: Path | str, filename: str) -> Path:
    """Safely resolve a top-level library media filename inside output_dir."""
    if (
        not filename
        or filename in (".", "..")
        or filename.startswith(".")
        or "/" in filename
        or "\\" in filename
        or "\x00" in filename
    ):
        raise ValueError("Invalid filename.")
    root = Path(output_dir).resolve()
    candidate = (root / filename).resolve()
    if candidate.parent != root:
        raise ValueError("Access outside output directory is forbidden.")
    if candidate.suffix.lower() not in LIBRARY_MEDIA_EXTENSIONS:
        raise ValueError("File type is not allowed in the library.")
    return candidate


def list_library_files(output_dir: Path | str) -> list[dict[str, Any]]:
    """List exported video, audio, subtitle, and script files at the top level of output_dir."""
    root = Path(output_dir)
    if not root.exists():
        return []
    items: list[dict[str, Any]] = []
    for entry in root.iterdir():
        if entry.name.startswith("."):
            continue
        ext = entry.suffix.lower()
        if ext not in LIBRARY_MEDIA_EXTENSIONS:
            continue
        try:
            if not entry.is_file():
                continue
            stat = entry.stat()
        except FileNotFoundError:
            continue
        kind = "video" if ext in _VIDEO_EXTS else ("audio" if ext in _AUDIO_EXTS else "text")
        items.append(
            {
                "filename": entry.name,
                "ext": ext.lstrip("."),
                "kind": kind,
                "size_bytes": stat.st_size,
                "modified_at": stat.st_mtime,
                "stream_url": _library_stream_url(entry.name),
            }
        )
    items.sort(key=lambda item: item["modified_at"], reverse=True)
    return items


def delete_library_file(output_dir: Path | str, filename: str) -> bool:
    """Safely delete a top-level exported file inside output_dir."""
    path = resolve_library_file(output_dir, filename)
    if not path.exists() or not path.is_file():
        return False
    path.unlink()
    return True
