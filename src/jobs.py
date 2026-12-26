"""Background Download + Dub + Merge job orchestration and safe local library helpers."""

from __future__ import annotations

import shutil
import threading
import time
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote

from src.diagnostics import log_event, log_issue
from src.downloader import DownloadCancelledError, download_source_video
from src.merger import (
    MergeCancelledError,
    build_aligned_dub_track,
    export_dubbed_audio,
    generate_srt,
    merge_video_and_dub,
    probe_media_streams,
    remux_video_container,
)
from src.models import (
    AUDIO_OUTPUT_FORMATS,
    AudioMixMode,
    DownloadMergeRequest,
    DubbedSegment,
    ExportKind,
    JobStage,
    OutputFormat,
    VIDEO_OUTPUT_FORMATS,
)
from src.realtime import LiveSessionManager
from src.transcript import extract_video_id, fetch_video_title
from src.tts import default_voice_for_env, parse_speech_rate_pct, slugify_filename

LIBRARY_MEDIA_EXTENSIONS: frozenset[str] = frozenset(
    {".mp4", ".mkv", ".webm", ".mp3", ".m4a", ".wav", ".opus", ".srt", ".txt"}
)
_VIDEO_EXTS = frozenset({".mp4", ".mkv", ".webm"})
_AUDIO_EXTS = frozenset({".mp3", ".m4a", ".wav", ".opus"})
_MAX_RETAINED_JOBS = 100


class JobCancelledError(RuntimeError):
    """Internal signal raised when a running Download Merge Job is cancelled."""


class _CompositeCancelEvent:
    """Thread-safe cancellation view triggered when either parent or peer branch cancels."""

    def __init__(self, primary: threading.Event, peer: threading.Event) -> None:
        self._primary = primary
        self._peer = peer

    def is_set(self) -> bool:
        return self._primary.is_set() or self._peer.is_set()

    def set(self) -> None:
        self._peer.set()

    def wait(self, timeout: float | None = None) -> bool:
        if self.is_set():
            return True
        deadline = None if timeout is None else (time.monotonic() + timeout)
        while not self.is_set():
            if deadline is not None and time.monotonic() >= deadline:
                return False
            time.sleep(0.05)
        return True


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


def _build_export_stem(title: str, video_id: str, request: DownloadMergeRequest) -> str:
    safe_title = slugify_filename(title, max_len=64)
    base = video_id if (not safe_title or safe_title == video_id) else f"{safe_title}_{video_id}"
    if request.export_kind == ExportKind.VIDEO_ONLY:
        return f"{base}_{request.quality_height}p"
    if request.export_kind == ExportKind.AUDIO_DUBBED:
        return f"{base}_ar"
    return f"{base}_{request.quality_height}p_ar"


class DownloadJobManager:
    """Runs background Download + Dub + Merge jobs sharing LiveSessionManager's cache."""

    def __init__(
        self,
        *,
        session_manager: LiveSessionManager,
        download_fn: Callable[..., Path] = download_source_video,
        remux_fn: Callable[..., Path] = remux_video_container,
        build_track_fn: Callable[..., Path] = build_aligned_dub_track,
        merge_fn: Callable[..., Path] = merge_video_and_dub,
        export_audio_fn: Callable[..., Path] = export_dubbed_audio,
        probe_media_fn: Callable[[Path | str], dict[str, Any]] = probe_media_streams,
        title_fn: Callable[[str], str] = fetch_video_title,
    ) -> None:
        self._session_manager = session_manager
        self._download_fn = download_fn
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

    def _prune_old_jobs_locked(self) -> None:
        if len(self._jobs) <= _MAX_RETAINED_JOBS:
            return
        terminal = sorted(
            (r for r in self._jobs.values() if r.stage in (JobStage.DONE, JobStage.ERROR, JobStage.CANCELLED)),
            key=lambda r: r.created_at,
        )
        while len(self._jobs) > _MAX_RETAINED_JOBS and terminal:
            victim = terminal.pop(0)
            self._jobs.pop(victim.job_id, None)
            self._threads.pop(victim.job_id, None)

    def _reserve_unique_stem(self, output_dir: Path, base_stem: str, ext: str, job_id: str) -> Path:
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

    def start_job(self, request: DownloadMergeRequest) -> dict[str, Any]:
        validate_export_request(request)
        video_id = extract_video_id(request.url)
        job_id = uuid.uuid4().hex[:12]
        record = _JobRecord(job_id=job_id, request=request, video_id=video_id)

        with self._lock:
            self._prune_old_jobs_locked()
            self._jobs[job_id] = record

        worker = threading.Thread(
            target=self._run_job,
            args=(record,),
            name=f"dl-merge-{video_id}-{job_id[:6]}",
            daemon=True,
        )
        with self._lock:
            self._threads[job_id] = worker
        worker.start()
        return record.to_dict()

    def _update(
        self,
        record: _JobRecord,
        *,
        stage: JobStage | None = None,
        progress: float | None = None,
        message: str | None = None,
        title: str | None = None,
    ) -> None:
        with self._lock:
            # Never overwrite terminal cancelled state with late worker callbacks
            if record.cancel_event.is_set() or record.stage == JobStage.CANCELLED:
                return
            if stage is not None:
                record.stage = stage
            if progress is not None:
                record.progress = progress
            if message is not None:
                record.message = message
            if title is not None:
                record.title = title
            record.updated_at = time.time()

    def _check_cancel(self, record: _JobRecord) -> None:
        if record.cancel_event.is_set():
            raise JobCancelledError("تم إلغاء المهمة.")

    def _dub_all_segments(
        self,
        record: _JobRecord,
        *,
        progress_start: float,
        progress_end: float,
        on_progress: Callable[[float, str], None] | None = None,
        cancel_check: Callable[[], None] | None = None,
        cancel_event: Any = None,
    ) -> tuple[str, list[DubbedSegment], float]:
        req = record.request
        check = cancel_check or (lambda: self._check_cancel(record))
        wait_cancel = cancel_event if cancel_event is not None else record.cancel_event
        check()
        session = self._session_manager.create_or_get_session(
            url=req.url,
            provider=req.provider,
            style=req.style,
            tts_engine=req.tts_engine,
            voice=req.voice or None,
            rate=req.rate,
            start_time=0.0,
            window_profile="export",
        )
        self._update(record, title=session.title)
        total = len(session.segments)
        if total == 0:
            raise RuntimeError("لم يتم العثور على مقاطع قابلة للدبلجة لهذا الفيديو.")

        dubbed_segments: list[DubbedSegment] = []
        span = max(0.05, progress_end - progress_start)
        for idx in range(total):
            check()
            lookahead = 0 if wait_cancel.is_set() else 2
            try:
                dubbed = session.get_segment(
                    idx, timeout=180.0, lookahead=lookahead, cancel_event=wait_cancel
                )
            except InterruptedError:
                check()
                raise JobCancelledError("تم إلغاء المهمة.")
            except Exception:
                check()
                # One outer retry in case a transient TTS/network drop occurred
                for _ in range(10):
                    check()
                    time.sleep(0.2)
                try:
                    dubbed = session.get_segment(
                        idx, timeout=180.0, lookahead=lookahead, cancel_event=wait_cancel
                    )
                except InterruptedError:
                    check()
                    raise JobCancelledError("تم إلغاء المهمة.")
            check()
            dubbed_segments.append(dubbed)
            frac_local = (idx + 1) / float(total)
            msg = f"دبلجة المقطع {idx + 1} من {total}"
            if on_progress is not None:
                on_progress(frac_local, msg)
            else:
                self._update(
                    record,
                    stage=JobStage.DUBBING,
                    progress=progress_start + span * frac_local,
                    message=msg,
                )
        return session.title, dubbed_segments, session.total_duration

    def _run_job(self, record: _JobRecord) -> None:
        req = record.request
        output_dir = Path(req.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        temp_dir = output_dir / "_tmp" / record.job_id
        temp_dir.mkdir(parents=True, exist_ok=True)
        reserved_final: Path | None = None
        dl_thread_ref: threading.Thread | None = None
        started_at = time.monotonic()

        log_event(
            "jobs",
            f"Starting job {record.job_id} ({record.video_id})",
            extra={
                "kind": req.export_kind.value,
                "height": req.quality_height,
                "format": req.output_format.value,
                "mix": req.audio_mix_mode.value,
            },
        )

        try:
            self._check_cancel(record)
            resolved_title = record.video_id
            try:
                resolved_title = self._title_fn(record.video_id)
            except Exception:
                pass
            self._update(record, stage=JobStage.PROBING, progress=0.03, message="تجهيز المهمة", title=resolved_title)

            source_video_path: Path | None = None
            source_duration = 0.0
            audio_needed = (
                req.export_kind == ExportKind.VIDEO_ONLY
                or (
                    req.audio_mix_mode != AudioMixMode.REPLACE
                    and not (
                        req.audio_mix_mode == AudioMixMode.VOICEOVER_DUCK
                        and int(req.duck_volume_pct) == 0
                    )
                )
            )

            def _invoke_download(
                on_dl_cb: Callable[[float, str], None],
                dl_cancel: Any,
            ) -> Path:
                kwargs: dict[str, Any] = {
                    "quality_height": req.quality_height,
                    "output_format": req.output_format,
                    "dest_dir": temp_dir,
                    "on_progress": on_dl_cb,
                    "cancel_event": dl_cancel,
                }
                if self._download_fn is download_source_video:
                    kwargs["audio_needed"] = audio_needed
                return self._download_fn(req.url, **kwargs)

            if req.export_kind == ExportKind.VIDEO_ONLY:
                dl_start = 0.05
                dl_end = 0.90

                def _on_dl_only(frac: float, msg: str) -> None:
                    self._update(
                        record,
                        stage=JobStage.DOWNLOADING,
                        progress=dl_start + (dl_end - dl_start) * frac,
                        message=msg,
                    )

                self._update(record, stage=JobStage.DOWNLOADING, progress=dl_start, message="بدء تحميل الفيديو")
                source_video_path = _invoke_download(_on_dl_only, record.cancel_event)
                self._check_cancel(record)
                try:
                    media_info = self._probe_media_fn(source_video_path)
                    source_duration = float(media_info.get("duration") or 0.0)
                except Exception:
                    source_duration = 0.0

                base_stem = _build_export_stem(resolved_title, record.video_id, req)
                final_path = self._reserve_unique_stem(output_dir, base_stem, req.output_format.value, record.job_id)
                reserved_final = final_path
                self._update(record, stage=JobStage.MERGING, progress=0.94, message="تجهيز الملف النهائي")
                self._remux_fn(
                    source_video_path,
                    final_path,
                    output_format=req.output_format,
                    cancel_event=record.cancel_event,
                )
                self._check_cancel(record)
                self._finalize_done(
                    record,
                    final_path=final_path,
                    srt_path=None,
                    script_path=None,
                    duration=source_duration or None,
                )
                log_event(
                    "jobs",
                    f"Completed job {record.job_id}",
                    extra={"elapsed_s": round(time.monotonic() - started_at, 2), "file": final_path.name},
                )
                return

            if req.export_kind == ExportKind.VIDEO_DUBBED:
                # Run video download and Arabic dubbing in parallel to cut total wait time sharply
                peer_cancel = threading.Event()
                composite_cancel = _CompositeCancelEvent(record.cancel_event, peer_cancel)
                prog_lock = threading.Lock()
                prog_state: dict[str, Any] = {
                    "dl": 0.0,
                    "dub": 0.0,
                    "dl_msg": "بدء تحميل الفيديو",
                    "dub_msg": "تجهيز المقاطع العربية",
                }
                dl_result: dict[str, Any] = {"path": None, "duration": 0.0, "error": None}

                def _emit_combined() -> None:
                    with prog_lock:
                        combined = 0.05 + (0.30 * prog_state["dl"]) + (0.50 * prog_state["dub"])
                        stage = JobStage.DUBBING if prog_state["dl"] >= 1.0 else JobStage.DOWNLOADING
                        msg = f"{prog_state['dl_msg']} | {prog_state['dub_msg']}"
                    self._update(record, stage=stage, progress=combined, message=msg)

                def _on_dl_par(frac: float, msg: str) -> None:
                    with prog_lock:
                        prog_state["dl"] = max(prog_state["dl"], max(0.0, min(1.0, frac)))
                        prog_state["dl_msg"] = msg
                    _emit_combined()

                def _on_dub_par(frac: float, msg: str) -> None:
                    with prog_lock:
                        prog_state["dub"] = max(prog_state["dub"], max(0.0, min(1.0, frac)))
                        prog_state["dub_msg"] = msg
                    _emit_combined()

                def _download_worker() -> None:
                    try:
                        path = _invoke_download(_on_dl_par, composite_cancel)
                        dur = 0.0
                        try:
                            media_info = self._probe_media_fn(path)
                            dur = float(media_info.get("duration") or 0.0)
                        except Exception:
                            dur = 0.0
                        dl_result["path"] = path
                        dl_result["duration"] = dur
                    except BaseException as exc:
                        dl_result["error"] = exc
                        peer_cancel.set()

                def _check_par_cancel() -> None:
                    if record.cancel_event.is_set():
                        raise JobCancelledError("تم إلغاء المهمة.")
                    if peer_cancel.is_set() and dl_result["error"] is not None:
                        raise dl_result["error"]

                _emit_combined()
                dl_thread = threading.Thread(
                    target=_download_worker,
                    name=f"dl-par-{record.video_id}-{record.job_id[:6]}",
                    daemon=True,
                )
                dl_thread_ref = dl_thread
                dl_thread.start()
                dub_error: BaseException | None = None
                session_title = ""
                dubbed_segments: list[DubbedSegment] = []
                segments_duration = 0.0
                try:
                    session_title, dubbed_segments, segments_duration = self._dub_all_segments(
                        record,
                        progress_start=0.05,
                        progress_end=0.85,
                        on_progress=_on_dub_par,
                        cancel_check=_check_par_cancel,
                        cancel_event=composite_cancel,
                    )
                except BaseException as exc:
                    dub_error = exc
                    peer_cancel.set()
                finally:
                    if dub_error is None:
                        # Dubbing finished cleanly; keep waiting for download until done or cancelled.
                        while dl_thread.is_alive():
                            if record.cancel_event.is_set():
                                peer_cancel.set()
                                break
                            dl_thread.join(timeout=0.15)
                    if dl_thread.is_alive():
                        peer_cancel.set()
                        dl_thread.join(timeout=30.0)

                if dub_error is not None:
                    raise dub_error
                self._check_cancel(record)
                if dl_result["error"] is not None:
                    raise dl_result["error"]
                source_video_path = dl_result["path"]
                source_duration = float(dl_result["duration"] or 0.0)
                if source_video_path is None:
                    raise RuntimeError("تعذّر الحصول على ملف الفيديو المحمّل.")
                if session_title:
                    resolved_title = session_title
            else:
                dub_start = 0.08
                dub_end = 0.86
                self._update(record, stage=JobStage.DUBBING, progress=dub_start, message="تجهيز المقاطع العربية")
                session_title, dubbed_segments, segments_duration = self._dub_all_segments(
                    record,
                    progress_start=dub_start,
                    progress_end=dub_end,
                )
                if session_title:
                    resolved_title = session_title

            self._check_cancel(record)
            base_stem = _build_export_stem(resolved_title, record.video_id, req)
            final_ext = req.output_format.value
            final_path = self._reserve_unique_stem(output_dir, base_stem, final_ext, record.job_id)
            reserved_final = final_path
            actual_stem = final_path.stem

            # Stage .txt and .srt inside temp_dir so failed merges leave zero orphan files in outputs/
            script_text = "\n\n".join(s.arabic_text.strip() for s in dubbed_segments if s.arabic_text.strip())
            tmp_script_path = temp_dir / f"{actual_stem}.txt"
            tmp_script_path.write_text(script_text, encoding="utf-8")

            tmp_srt_path: Path | None = None
            if req.embed_subtitles:
                tmp_srt_path = temp_dir / f"{actual_stem}.srt"
                generate_srt(dubbed_segments, tmp_srt_path)

            self._update(record, stage=JobStage.MERGING, progress=0.86, message="تجميع المسار الصوتي المتزامن")
            total_duration = max(source_duration, segments_duration)
            dub_wav = temp_dir / "dub_aligned.wav"
            self._build_track_fn(dubbed_segments, total_duration, dub_wav, cancel_event=record.cancel_event)
            self._check_cancel(record)

            if req.export_kind == ExportKind.AUDIO_DUBBED:
                self._update(record, stage=JobStage.MERGING, progress=0.93, message=f"تصدير الصوت ({final_ext.upper()})")
                self._export_audio_fn(
                    dub_wav,
                    final_path,
                    output_format=req.output_format,
                    cancel_event=record.cancel_event,
                )
            else:
                assert source_video_path is not None
                self._update(
                    record,
                    stage=JobStage.MERGING,
                    progress=0.93,
                    message=f"دمج الفيديو مع الدبلجة ({final_ext.upper()})",
                )
                self._merge_fn(
                    source_video_path=source_video_path,
                    dub_wav_path=dub_wav,
                    output_path=final_path,
                    output_format=req.output_format,
                    audio_mix_mode=req.audio_mix_mode,
                    duck_volume_pct=req.duck_volume_pct,
                    srt_path=tmp_srt_path,
                    cancel_event=record.cancel_event,
                )

            self._check_cancel(record)

            # Promote staged .txt and .srt atomically only after FFmpeg succeeds
            final_script_path = output_dir / f"{actual_stem}.txt"
            shutil.move(str(tmp_script_path), str(final_script_path))
            final_srt_path: Path | None = None
            if tmp_srt_path is not None and tmp_srt_path.exists():
                final_srt_path = output_dir / f"{actual_stem}.srt"
                shutil.move(str(tmp_srt_path), str(final_srt_path))

            final_duration = total_duration
            try:
                final_duration = float(self._probe_media_fn(final_path).get("duration") or total_duration)
            except Exception:
                pass

            self._finalize_done(
                record,
                final_path=final_path,
                srt_path=final_srt_path,
                script_path=final_script_path,
                duration=final_duration or None,
            )
            log_event(
                "jobs",
                f"Completed job {record.job_id}",
                extra={"elapsed_s": round(time.monotonic() - started_at, 2), "file": final_path.name},
            )
        except (JobCancelledError, DownloadCancelledError, MergeCancelledError):
            log_event("jobs", f"Cancelled job {record.job_id}", level="WARNING")
            with self._lock:
                record.stage = JobStage.CANCELLED
                record.message = "تم إلغاء المهمة"
                record.error = None
                record.updated_at = time.time()
        except Exception as exc:
            err_msg = str(exc) or type(exc).__name__
            log_issue(
                "jobs",
                f"Job {record.job_id} ({record.video_id}) failed: {err_msg}",
                exc=exc,
                context={"video_id": record.video_id, "kind": req.export_kind.value, "height": req.quality_height},
            )
            with self._lock:
                if record.cancel_event.is_set() or record.stage == JobStage.CANCELLED:
                    record.stage = JobStage.CANCELLED
                    record.message = "تم إلغاء المهمة"
                    record.error = None
                else:
                    record.stage = JobStage.ERROR
                    record.error = err_msg
                    record.message = f"فشلت المهمة: {record.error}"
                record.updated_at = time.time()
        finally:
            self._release_reserved_stem(reserved_final)
            if dl_thread_ref is None or not dl_thread_ref.is_alive():
                shutil.rmtree(temp_dir, ignore_errors=True)

    def _finalize_done(
        self,
        record: _JobRecord,
        *,
        final_path: Path,
        srt_path: Path | None,
        script_path: Path | None,
        duration: float | None,
    ) -> None:
        size_bytes = final_path.stat().st_size if final_path.exists() else None
        with self._lock:
            if record.cancel_event.is_set() or record.stage == JobStage.CANCELLED:
                return
            record.stage = JobStage.DONE
            record.progress = 1.0
            record.message = "اكتمل التصدير"
            record.output_path = str(final_path.resolve())
            record.output_filename = final_path.name
            record.srt_path = str(srt_path.resolve()) if srt_path and srt_path.exists() else None
            record.script_path = str(script_path.resolve()) if script_path and script_path.exists() else None
            record.filesize_bytes = size_bytes
            record.duration = round(duration, 2) if duration else None
            record.error = None
            record.updated_at = time.time()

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
            if record.stage not in (JobStage.ERROR, JobStage.CANCELLED, JobStage.DONE):
                raise ValueError("المهمة قيد التنفيذ بالفعل.")
            req = record.request
        if not (req.voice or "").strip():
            req = replace(req, voice=default_voice_for_env())
        return self.start_job(req)

    def cancel_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                return None
            if record.stage not in (JobStage.DONE, JobStage.ERROR, JobStage.CANCELLED):
                record.cancel_event.set()
                record.stage = JobStage.CANCELLED
                record.message = "تم إلغاء المهمة"
                record.updated_at = time.time()
            return record.to_dict()

    def close_all(self) -> None:
        with self._lock:
            for record in self._jobs.values():
                record.cancel_event.set()
            threads = list(self._threads.values())
        for thread in threads:
            if thread.is_alive():
                thread.join(timeout=3.5)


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
