"""Dedicated batch export job runner with persistent crash-safe JobManifest."""

from __future__ import annotations

import hashlib
import json
import shutil
import threading
import time
from concurrent.futures import CancelledError as FutureCancelledError, Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from src.diagnostics import log_event, log_issue, log_json
from src.downloader import (
    DownloadCancelledError,
    download_audio_for_transcription,
    download_source_video,
)
from src.gemini_gateway import GatewayExhaustedError, GeminiGateway, UsageLedger
from src.llm_router import AllProvidersFailedError, LLMRouter, ProviderRateLimitError
from src.merger import (
    AlignReport,
    MergeCancelledError,
    build_aligned_dub_track,
    export_dubbed_audio,
    generate_srt,
    merge_video_and_dub,
    probe_media_streams,
    remux_video_container,
)
from src.models import (
    ArabicStyle,
    AudioMixMode,
    DownloadMergeRequest,
    DubbedSegment,
    ExportKind,
    JobStage,
    OutputFormat,
    ProviderFailure,
    ProviderName,
    TimedSegment,
    TranscriptCue,
)
from src.prompts import build_audio_transcription_prompts
from src.secrets_store import get_gemini_api_keys
from src.segment_dubber import SegmentDubber, default_text_models, default_tts_models
from src.segment_store import SegmentStore, atomic_write_text
from src.transcript import (
    NoCaptionsError,
    build_transcription_response_schema,
    extract_video_id,
    fetch_transcript_cues,
    fetch_video_title,
    group_cues_into_segments,
    parse_transcription_cues_json,
)
from src.tts import (
    _format_arabic_wait,
    default_voice_for_env,
    format_speech_rate,
    parse_speech_rate_pct,
    slugify_filename,
)

EXPORT_WINDOW_PROFILE: dict[str, float | int] = {
    "min_window_sec": 95.0,
    "max_window_sec": 125.0,
    "max_chars": 2400,
}

MANIFEST_SCHEMA_VERSION = 1
JOBS_DIR_NAME = "_jobs"
TMP_DIR_NAME = "_tmp"

NON_TERMINAL_STAGES: frozenset[str] = frozenset(
    {
        JobStage.QUEUED.value,
        JobStage.PROBING.value,
        JobStage.DOWNLOADING.value,
        JobStage.DUBBING.value,
        JobStage.MERGING.value,
        JobStage.PAUSED_QUOTA.value,
    }
)


class ExportCancelledError(RuntimeError):
    """Internal signal raised when an export job is cancelled."""


def export_cache_dir(
    cache_root: Path | str,
    video_id: str,
    style: ArabicStyle,
    voice: str,
    formatted_rate: str,
) -> Path:
    """Compute the deterministic SegmentStore directory shared across retries & preflight."""
    fingerprint = hashlib.sha1(
        f"{video_id}|export|{style.value}|{voice}|{formatted_rate}".encode("utf-8")
    ).hexdigest()[:12]
    return Path(cache_root) / f"{video_id}_{fingerprint}"


def build_export_stem(title: str, video_id: str, request: DownloadMergeRequest) -> str:
    """Build a Windows-safe output filename stem for an export request."""
    safe_title = slugify_filename(title, max_len=64)
    base = video_id if (not safe_title or safe_title == video_id) else f"{safe_title}_{video_id}"
    if request.export_kind == ExportKind.VIDEO_ONLY:
        return f"{base}_{request.quality_height}p"
    if request.export_kind == ExportKind.AUDIO_DUBBED:
        return f"{base}_ar"
    return f"{base}_{request.quality_height}p_ar"


def serialize_request(request: DownloadMergeRequest) -> dict[str, Any]:
    """Serialize a DownloadMergeRequest to JSON-safe dict for manifest persistence."""
    return {
        "url": request.url,
        "export_kind": request.export_kind.value,
        "quality_height": int(request.quality_height),
        "output_format": request.output_format.value,
        "audio_mix_mode": request.audio_mix_mode.value,
        "duck_volume_pct": int(request.duck_volume_pct),
        "embed_subtitles": bool(request.embed_subtitles),
        "provider": request.provider.value,
        "style": request.style.value,
        "voice": request.voice,
        "rate": format_speech_rate(request.rate),
        "output_dir": str(Path(request.output_dir)),
    }


def deserialize_request(
    data: dict[str, Any],
    *,
    fallback_output_dir: Path | None = None,
) -> DownloadMergeRequest:
    """Reconstruct a DownloadMergeRequest from persisted manifest dict."""
    raw_out = str(data.get("output_dir") or "").strip()
    out_dir = Path(raw_out) if raw_out else (fallback_output_dir or Path("outputs"))
    raw_voice = str(data.get("voice") or "").strip() or default_voice_for_env()
    return DownloadMergeRequest(
        url=str(data["url"]),
        export_kind=ExportKind(str(data.get("export_kind", ExportKind.VIDEO_DUBBED.value))),
        quality_height=int(data.get("quality_height", 1080)),
        output_format=OutputFormat(str(data.get("output_format", OutputFormat.MP4.value))),
        audio_mix_mode=AudioMixMode(
            str(data.get("audio_mix_mode", AudioMixMode.VOICEOVER_DUCK.value))
        ),
        duck_volume_pct=int(data.get("duck_volume_pct", 12)),
        embed_subtitles=bool(data.get("embed_subtitles", True)),
        provider=ProviderName.GEMINI,
        style=ArabicStyle(str(data.get("style", ArabicStyle.EGYPTIAN.value))),
        voice=raw_voice,
        rate=format_speech_rate(data.get("rate", "+5%")),
        output_dir=out_dir,
    )


@dataclass
class JobManifest:
    """Persistent export job state stored atomically at <output_dir>/_jobs/<job_id>/manifest.json."""

    job_id: str
    request: dict[str, Any]
    video_id: str
    stage: str
    segments_total: int = 0
    segments_done: list[int] = field(default_factory=list)
    source_video_path: str | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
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
    schema_version: int = MANIFEST_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "job_id": self.job_id,
            "request": dict(self.request),
            "video_id": self.video_id,
            "stage": self.stage,
            "segments_total": int(self.segments_total),
            "segments_done": sorted(int(i) for i in set(self.segments_done)),
            "source_video_path": self.source_video_path,
            "created_at": float(self.created_at),
            "updated_at": float(self.updated_at),
            "error": self.error,
            "title": self.title,
            "message": self.message,
            "progress": float(self.progress),
            "output_path": self.output_path,
            "output_filename": self.output_filename,
            "srt_path": self.srt_path,
            "script_path": self.script_path,
            "filesize_bytes": self.filesize_bytes,
            "duration": self.duration,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> JobManifest:
        if not isinstance(data, dict):
            raise ValueError("Manifest payload must be a JSON object.")
        job_id = str(data.get("job_id") or "").strip()
        video_id = str(data.get("video_id") or "").strip()
        req = data.get("request")
        if not job_id or not video_id or not isinstance(req, dict) or not req.get("url"):
            raise ValueError("Manifest missing required job_id, video_id, or request.url.")
        raw_done = data.get("segments_done") or []
        segments_done = sorted(int(i) for i in raw_done if isinstance(i, int))
        now = time.time()
        return cls(
            job_id=job_id,
            request=dict(req),
            video_id=video_id,
            stage=str(data.get("stage") or JobStage.QUEUED.value),
            segments_total=max(0, int(data.get("segments_total") or 0)),
            segments_done=segments_done,
            source_video_path=(
                str(data["source_video_path"]) if data.get("source_video_path") else None
            ),
            created_at=float(data.get("created_at") or now),
            updated_at=float(data.get("updated_at") or now),
            error=str(data["error"]) if data.get("error") is not None else None,
            title=str(data.get("title") or ""),
            message=str(data.get("message") or ""),
            progress=float(data.get("progress") or 0.0),
            output_path=str(data["output_path"]) if data.get("output_path") else None,
            output_filename=(
                str(data["output_filename"]) if data.get("output_filename") else None
            ),
            srt_path=str(data["srt_path"]) if data.get("srt_path") else None,
            script_path=str(data["script_path"]) if data.get("script_path") else None,
            filesize_bytes=(
                int(data["filesize_bytes"])
                if isinstance(data.get("filesize_bytes"), int)
                else None
            ),
            duration=(
                float(data["duration"])
                if isinstance(data.get("duration"), (int, float))
                else None
            ),
            schema_version=int(data.get("schema_version") or MANIFEST_SCHEMA_VERSION),
        )


def manifest_dir(output_dir: Path | str, job_id: str) -> Path:
    return Path(output_dir) / JOBS_DIR_NAME / job_id


def manifest_path(output_dir: Path | str, job_id: str) -> Path:
    return manifest_dir(output_dir, job_id) / "manifest.json"


_MANIFEST_IO_LOCK = threading.RLock()


def save_manifest(manifest: JobManifest, output_dir: Path | str) -> Path:
    """Atomically write JobManifest JSON to <output_dir>/_jobs/<job_id>/manifest.json."""
    target = manifest_path(output_dir, manifest.job_id)
    with _MANIFEST_IO_LOCK:
        manifest.updated_at = time.time()
        payload = json.dumps(manifest.to_dict(), ensure_ascii=False, indent=2)
        atomic_write_text(target, payload)
    return target


def load_manifest(path: Path) -> JobManifest | None:
    """Safely load and validate a persisted JobManifest; return None if unreadable."""
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return JobManifest.from_dict(raw)
    except Exception as exc:
        log_event(
            "export_job",
            f"Ignoring unreadable manifest at {path}: {exc}",
            level="WARNING",
        )
        return None


def scan_manifests(output_dir: Path | str) -> list[JobManifest]:
    """Scan <output_dir>/_jobs/*/manifest.json and return all valid manifests."""
    jobs_root = Path(output_dir) / JOBS_DIR_NAME
    if not jobs_root.exists() or not jobs_root.is_dir():
        return []
    found: list[JobManifest] = []
    for entry in jobs_root.iterdir():
        if not entry.is_dir():
            continue
        mf_path = entry / "manifest.json"
        if not mf_path.is_file():
            continue
        manifest = load_manifest(mf_path)
        if manifest is not None:
            found.append(manifest)
    return found


def _save_job_cues(job_dir: Path, cues: list[TranscriptCue]) -> None:
    payload = [
        {"text": c.text, "start": float(c.start), "duration": float(c.duration)}
        for c in cues
    ]
    atomic_write_text(
        job_dir / "cues.json",
        json.dumps(payload, ensure_ascii=False),
    )


def _load_job_cues(job_dir: Path) -> list[TranscriptCue] | None:
    cues_file = job_dir / "cues.json"
    if not cues_file.is_file():
        return None
    try:
        raw = json.loads(cues_file.read_text(encoding="utf-8"))
        if not isinstance(raw, list) or not raw:
            return None
        cues = [
            TranscriptCue(
                text=str(item["text"]),
                start=float(item["start"]),
                duration=float(item["duration"]),
            )
            for item in raw
            if isinstance(item, dict) and str(item.get("text") or "").strip()
        ]
        return cues or None
    except Exception:
        return None


def _load_voice_lock(cache_dir: Path) -> tuple[str | None, str | None]:
    lock_file = cache_dir / "voice_lock.json"
    if not lock_file.is_file():
        return None, None
    try:
        data = json.loads(lock_file.read_text(encoding="utf-8"))
        voice = str(data.get("voice") or "").strip() or None
        model = str(data.get("model") or "").strip() or None
        return voice, model
    except Exception:
        return None, None


def _save_voice_lock(cache_dir: Path, voice: str | None, model: str | None) -> None:
    if not voice and not model:
        return
    try:
        atomic_write_text(
            cache_dir / "voice_lock.json",
            json.dumps(
                {"engine": "gemini", "voice": voice or "", "model": model or ""},
                ensure_ascii=False,
                indent=2,
            ),
        )
    except Exception:
        pass


def _extract_daily_quota(exc: BaseException) -> tuple[bool, float | None]:
    """Inspect an exception and its cause chain for DAILY_QUOTA exhaustion metadata."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    for _ in range(8):
        if cur is None or id(cur) in seen:
            break
        seen.add(id(cur))
        if isinstance(cur, GatewayExhaustedError) and cur.saw_daily_quota:
            return True, cur.min_wait_s
        if isinstance(cur, (ProviderRateLimitError, AllProvidersFailedError)) and getattr(
            cur, "saw_daily_quota", False
        ):
            return True, getattr(cur, "min_wait_s", None)
        cur = cur.__cause__ or cur.__context__
    return False, None


def _format_quota_pause_message(exc: BaseException, min_wait_s: float | None) -> str:
    raw_msg = (str(exc) or "").strip()
    wait_ar = _format_arabic_wait(min_wait_s)
    if "الحصة اليومية" in raw_msg and (not wait_ar or wait_ar in raw_msg):
        return raw_msg
    wait_clause = f" تتجدد الحصة بعد حوالي {wait_ar}." if wait_ar else ""
    return (
        f"توقف التصدير مؤقتاً بسبب انتهاء الحصة اليومية لـ Google AI Studio.{wait_clause} "
        "أضف مفتاح احتياطي من الإعدادات أو اضغط «إعادة المحاولة» للاستئناف من آخر مقطع محفوظ."
    )


def _cleanup_job_source(manifest: JobManifest) -> None:
    src = manifest.source_video_path
    manifest.source_video_path = None
    if not src:
        return
    try:
        p = Path(src)
        if p.is_file():
            p.unlink(missing_ok=True)
    except Exception:
        pass


def _existing_valid_source(manifest: JobManifest) -> Path | None:
    src = manifest.source_video_path
    if not src:
        return None
    p = Path(src)
    try:
        if p.is_file() and p.stat().st_size > 0:
            return p
    except OSError:
        return None
    return None


class ExportJobRunner:
    """Runs one export job through explicit idempotent stages:
    PROBE -> DOWNLOAD || DUB -> ALIGN -> MUX -> DONE.
    """

    def __init__(
        self,
        *,
        gateway: GeminiGateway | None = None,
        cache_root: Path | str | None = None,
        router_factory: Callable[[], LLMRouter] | None = None,
        transcript_api_cls: Any = None,
        download_fn: Callable[..., Path] = download_source_video,
        download_audio_fn: Callable[..., Path] = download_audio_for_transcription,
        remux_fn: Callable[..., Path] = remux_video_container,
        build_track_fn: Callable[..., AlignReport | Path] = build_aligned_dub_track,
        merge_fn: Callable[..., Path] = merge_video_and_dub,
        export_audio_fn: Callable[..., Path] = export_dubbed_audio,
        probe_media_fn: Callable[[Path | str], dict[str, Any]] = probe_media_streams,
        title_fn: Callable[[str], str] = fetch_video_title,
        auto_fit_duration: bool = True,
        reserve_output_path_fn: Callable[[Path, str, str, str], Path] | None = None,
        release_output_path_fn: Callable[[Path | None], None] | None = None,
    ) -> None:
        self._gateway = gateway
        self._cache_root = Path(cache_root) if cache_root is not None else None
        self._router_factory = router_factory
        self._transcript_api_cls = transcript_api_cls
        self._download_fn = download_fn
        self._download_audio_fn = download_audio_fn
        self._remux_fn = remux_fn
        self._build_track_fn = build_track_fn
        self._merge_fn = merge_fn
        self._export_audio_fn = export_audio_fn
        self._probe_media_fn = probe_media_fn
        self._title_fn = title_fn
        self._auto_fit_duration = auto_fit_duration
        self._reserve_output_path_fn = reserve_output_path_fn
        self._release_output_path_fn = release_output_path_fn

    def _active_gateway(self) -> GeminiGateway:
        if self._gateway is not None:
            return self._gateway
        return GeminiGateway(
            keys=get_gemini_api_keys(load_env=True),
            keys_provider=lambda: get_gemini_api_keys(load_env=True),
            ledger=UsageLedger(persist=False),
        )

    @staticmethod
    def _check_cancel(cancel_event: threading.Event) -> None:
        if cancel_event.is_set():
            raise ExportCancelledError("تم إلغاء المهمة.")

    def _transcribe_captionless_video(
        self,
        *,
        manifest: JobManifest,
        req: DownloadMergeRequest,
        video_id: str,
        temp_dir: Path,
        on_status: Callable[[float, str], None],
        cancel_event: threading.Event,
    ) -> list[TranscriptCue]:
        """Fallback for videos without English captions: download <=64kbps opus & transcribe via Gemini."""
        self._check_cancel(cancel_event)
        audio_dl_dir = temp_dir / "captionless_audio"
        audio_dl_dir.mkdir(parents=True, exist_ok=True)
        audio_path: Path | None = None
        try:
            on_status(0.035, "لا توجد ترجمة نصية — جاري تحميل الصوت للتفريغ عبر Gemini")
            audio_path = Path(
                self._download_audio_fn(
                    req.url,
                    dest_dir=audio_dl_dir,
                    max_bitrate_kbps=64,
                    cancel_event=cancel_event,
                )
            )
            self._check_cancel(cancel_event)
            on_status(0.045, "جاري استخراج النص الزمني من الصوت عبر Gemini")
            system_prompt, user_prompt = build_audio_transcription_prompts()
            active_gw = self._active_gateway()
            result = active_gw.generate_text(
                models=default_text_models(),
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=0.1,
                response_mime_type="application/json",
                response_schema=build_transcription_response_schema(),
                audio_file=audio_path,
                cancel_event=cancel_event,
            )
            cues = parse_transcription_cues_json(result.value)
            log_json(
                "export_job",
                "captionless_transcription_ok",
                job_id=manifest.job_id,
                video_id=video_id,
                cues_count=len(cues),
                model=result.model,
                key_slot=result.key_slot,
            )
            return cues
        except Exception as exc:
            if not cancel_event.is_set():
                log_json(
                    "export_job",
                    "captionless_transcription_error",
                    job_id=manifest.job_id,
                    video_id=video_id,
                    error=str(exc) or type(exc).__name__,
                )
            raise
        finally:
            if audio_path is not None:
                try:
                    audio_path.unlink(missing_ok=True)
                except Exception:
                    pass
            shutil.rmtree(audio_dl_dir, ignore_errors=True)

    def _stage_download(
        self,
        *,
        manifest: JobManifest,
        req: DownloadMergeRequest,
        job_dir: Path,
        temp_dir: Path,
        output_dir: Path,
        audio_needed: bool,
        on_dl_progress: Callable[[float, str], None],
        cancel_event: threading.Event,
    ) -> tuple[Path, float]:
        """Idempotent DOWNLOAD stage: reuses persisted source file if valid, else downloads."""
        existing = _existing_valid_source(manifest)
        if existing is not None:
            on_dl_progress(1.0, "استخدام الفيديو المحمّل مسبقاً")
            dur = 0.0
            try:
                dur = float(self._probe_media_fn(existing).get("duration") or 0.0)
            except Exception:
                dur = 0.0
            return existing, dur

        self._check_cancel(cancel_event)
        kwargs: dict[str, Any] = {
            "quality_height": req.quality_height,
            "output_format": req.output_format,
            "dest_dir": temp_dir,
            "on_progress": on_dl_progress,
            "cancel_event": cancel_event,
        }
        if self._download_fn is download_source_video:
            kwargs["audio_needed"] = audio_needed
        downloaded = Path(self._download_fn(req.url, **kwargs))
        self._check_cancel(cancel_event)

        # Promote completed source video out of _tmp/<job_id> into _jobs/<job_id>/ so it
        # survives crashes, quota pauses, and _tmp sweeps while _tmp/<job_id> stays clean.
        suffix = downloaded.suffix or f".{req.output_format.value}"
        persisted_source = job_dir / f"source{suffix}"
        if downloaded.resolve() != persisted_source.resolve():
            shutil.move(str(downloaded), str(persisted_source))
        manifest.source_video_path = str(persisted_source.resolve())
        save_manifest(manifest, output_dir)

        dur = 0.0
        try:
            dur = float(self._probe_media_fn(persisted_source).get("duration") or 0.0)
        except Exception:
            dur = 0.0
        return persisted_source, dur

    def _stage_dub(
        self,
        *,
        manifest: JobManifest,
        req: DownloadMergeRequest,
        segments: list[TimedSegment],
        cache_root: Path,
        output_dir: Path,
        on_dub_progress: Callable[[float, str], None],
        cancel_event: threading.Event,
        peer_error_check: Callable[[], None] | None = None,
    ) -> list[DubbedSegment]:
        """Idempotent DUB stage: 2-worker translation look-ahead + 1 quota-bound TTS worker."""
        resolved_voice = (req.voice or "").strip() or default_voice_for_env()
        formatted_rate = format_speech_rate(req.rate)
        rate_pct = parse_speech_rate_pct(req.rate)

        cdir = export_cache_dir(
            cache_root,
            manifest.video_id,
            req.style,
            resolved_voice,
            formatted_rate,
        )
        store = SegmentStore(cdir)
        active_gw = self._active_gateway()
        custom_router = self._router_factory() if self._router_factory is not None else None
        dubber = SegmentDubber(
            gateway=active_gw,
            store=store,
            style=req.style,
            voice=resolved_voice,
            rate_pct=rate_pct,
            text_models=default_text_models(),
            tts_models=default_tts_models(),
            router=custom_router,
            auto_fit_duration=self._auto_fit_duration,
        )

        dubbed_by_index: dict[int, DubbedSegment] = {}
        pending: list[int] = []
        for seg in segments:
            self._check_cancel(cancel_event)
            cached = store.load(seg)
            if cached is not None:
                dubbed_by_index[seg.index] = cached
            else:
                pending.append(seg.index)

        total = len(segments)
        manifest.segments_total = total
        manifest.segments_done = sorted(dubbed_by_index.keys())
        save_manifest(manifest, output_dir)

        if dubbed_by_index:
            done_count = len(dubbed_by_index)
            on_dub_progress(
                done_count / float(total),
                f"تم استرجاع {done_count} من {total} مقطع محفوظ",
            )

        if not pending:
            return [dubbed_by_index[seg.index] for seg in segments]

        locked_voice, locked_model = _load_voice_lock(cdir)
        demoted_providers: list[str] = []

        # Strict concurrency contract: max 2 translation look-ahead workers, 1 TTS worker (this loop).
        llm_pool = ThreadPoolExecutor(
            max_workers=2,
            thread_name_prefix=f"export-llm-{manifest.job_id[:6]}",
        )
        futures: dict[int, Future[tuple[str, str, tuple[ProviderFailure, ...]]]] = {}
        try:
            def _schedule(seg_idx: int) -> None:
                if seg_idx in futures or cancel_event.is_set():
                    return
                seg_obj = segments[seg_idx]
                prev_txt = segments[seg_idx - 1].text if seg_idx > 0 else ""
                demoted_snap = list(demoted_providers)
                futures[seg_idx] = llm_pool.submit(
                    dubber.translate,
                    seg_obj,
                    previous_text=prev_txt,
                    demoted_providers=demoted_snap,
                    cancel_event=cancel_event,
                )

            # Prime up to 2 translations immediately (never more than 2 workers).
            for init_idx in pending[:2]:
                _schedule(init_idx)

            for pos, seg_idx in enumerate(pending):
                self._check_cancel(cancel_event)
                if peer_error_check is not None:
                    peer_error_check()

                seg_obj = segments[seg_idx]
                prev_txt = segments[seg_idx - 1].text if seg_idx > 0 else ""

                # Keep look-ahead window filled up to 2 pending translations ahead.
                if pos + 1 < len(pending):
                    _schedule(pending[pos + 1])

                trans_future = futures.pop(seg_idx, None)
                if trans_future is not None:
                    pretranslated = trans_future.result()
                else:
                    pretranslated = dubber.translate(
                        seg_obj,
                        previous_text=prev_txt,
                        demoted_providers=demoted_providers,
                        cancel_event=cancel_event,
                    )

                for failure in pretranslated[2]:
                    if failure.provider not in demoted_providers:
                        demoted_providers.append(failure.provider)

                self._check_cancel(cancel_event)
                if peer_error_check is not None:
                    peer_error_check()

                # Schedule the next translation while the single TTS worker runs on seg_idx.
                if pos + 2 < len(pending):
                    _schedule(pending[pos + 2])

                dub_meta: dict[str, str] = {}
                dubbed = dubber.dub(
                    seg_obj,
                    previous_text=prev_txt,
                    cancel_event=cancel_event,
                    pretranslated=pretranslated,
                    preferred_voice=locked_voice,
                    preferred_model=locked_model,
                    demoted_providers=demoted_providers,
                    meta_out=dub_meta,
                )

                winning_voice = (dub_meta.get("voice") or "").strip()
                winning_model = (dub_meta.get("model") or "").strip()
                if (winning_voice and winning_voice != locked_voice) or (
                    winning_model and winning_model != locked_model
                ):
                    if winning_voice:
                        locked_voice = winning_voice
                    if winning_model:
                        locked_model = winning_model
                    _save_voice_lock(cdir, locked_voice, locked_model)

                dubbed_by_index[seg_idx] = dubbed
                manifest.segments_done = sorted(dubbed_by_index.keys())
                save_manifest(manifest, output_dir)

                done_count = len(dubbed_by_index)
                on_dub_progress(
                    done_count / float(total),
                    f"دبلجة المقطع {done_count} من {total}",
                )
        finally:
            for fut in futures.values():
                fut.cancel()
            llm_pool.shutdown(wait=False, cancel_futures=True)

        return [dubbed_by_index[seg.index] for seg in segments]

    def run(
        self,
        manifest: JobManifest,
        *,
        on_progress: Callable[[float, str], None],
        cancel_event: threading.Event,
        on_stage_change: Callable[[JobManifest], None] | None = None,
        prefetched_cues: list[TranscriptCue] | None = None,
        preflight_warning: str | None = None,
    ) -> JobManifest:
        """Execute (or resume) the job described by `manifest` through completion."""
        req = deserialize_request(manifest.request)
        video_id = manifest.video_id or extract_video_id(req.url)
        manifest.video_id = video_id
        output_dir = Path(req.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        job_dir = manifest_dir(output_dir, manifest.job_id)
        job_dir.mkdir(parents=True, exist_ok=True)
        temp_dir = output_dir / TMP_DIR_NAME / manifest.job_id
        temp_dir.mkdir(parents=True, exist_ok=True)
        cache_root = self._cache_root if self._cache_root is not None else (output_dir / "_live_cache")

        reserved_final: Path | None = None
        dl_thread_ref: threading.Thread | None = None
        started_at = time.monotonic()
        manifest.error = None
        last_logged_stage: list[str | None] = [None]

        def _emit_stage_log(stage_val: str, **extra_fields: Any) -> None:
            with _MANIFEST_IO_LOCK:
                prev_stage = last_logged_stage[0]
                if prev_stage == stage_val and not extra_fields:
                    return
                last_logged_stage[0] = stage_val
                progress_snap = round(float(manifest.progress), 3)
                done_snap = len(manifest.segments_done)
                total_snap = int(manifest.segments_total)
            log_json(
                "export_job",
                "stage_transition",
                job_id=manifest.job_id,
                video_id=video_id,
                stage=stage_val,
                previous_stage=prev_stage,
                export_kind=req.export_kind.value,
                progress=progress_snap,
                segments_done=done_snap,
                segments_total=total_snap,
                **extra_fields,
            )

        def _notify(
            stage: JobStage | None,
            progress: float,
            message: str,
            *,
            persist: bool = False,
        ) -> None:
            if cancel_event.is_set() and stage not in (JobStage.CANCELLED, None):
                return
            stage_to_log: str | None = None
            with _MANIFEST_IO_LOCK:
                if stage is not None:
                    manifest.stage = stage.value
                    if stage.value != last_logged_stage[0]:
                        stage_to_log = stage.value
                manifest.progress = max(0.0, min(1.0, float(progress)))
                manifest.message = message
                manifest.updated_at = time.time()
                if persist:
                    save_manifest(manifest, output_dir)
                prog_val = manifest.progress
            if stage_to_log is not None:
                _emit_stage_log(stage_to_log)
            if on_stage_change is not None:
                on_stage_change(manifest)
            on_progress(prog_val, message)

        log_event(
            "jobs",
            f"Starting job {manifest.job_id} ({video_id})",
            extra={
                "kind": req.export_kind.value,
                "height": req.quality_height,
                "format": req.output_format.value,
                "mix": req.audio_mix_mode.value,
            },
        )

        try:
            self._check_cancel(cancel_event)

            # --------------------------------------------------------------
            # Stage 1: PROBE (title + transcript cues/segments)
            # --------------------------------------------------------------
            resolved_title = manifest.title.strip()
            if not resolved_title or resolved_title == video_id:
                try:
                    resolved_title = self._title_fn(video_id) or video_id
                except Exception:
                    resolved_title = video_id
            manifest.title = resolved_title

            probing_msg = (
                f"تجهيز المهمة — {preflight_warning}"
                if preflight_warning
                else "تجهيز المهمة"
            )
            _notify(JobStage.PROBING, 0.03, probing_msg, persist=True)

            segments: list[TimedSegment] = []
            segments_duration = 0.0
            if req.export_kind != ExportKind.VIDEO_ONLY:
                cues = _load_job_cues(job_dir)
                if cues is None:
                    if prefetched_cues:
                        cues = list(prefetched_cues)
                    else:
                        try:
                            cues = fetch_transcript_cues(
                                video_id, api_cls=self._transcript_api_cls
                            )
                        except NoCaptionsError:
                            log_event(
                                "export_job",
                                f"No English captions for {video_id}; running Gemini audio transcription fallback",
                            )
                            cues = self._transcribe_captionless_video(
                                manifest=manifest,
                                req=req,
                                video_id=video_id,
                                temp_dir=temp_dir,
                                on_status=lambda prog, msg: _notify(JobStage.PROBING, prog, msg),
                                cancel_event=cancel_event,
                            )
                    _save_job_cues(job_dir, cues)
                segments = group_cues_into_segments(
                    cues,
                    min_window_sec=float(EXPORT_WINDOW_PROFILE["min_window_sec"]),
                    max_window_sec=float(EXPORT_WINDOW_PROFILE["max_window_sec"]),
                    max_chars=int(EXPORT_WINDOW_PROFILE["max_chars"]),
                )
                if not segments:
                    raise RuntimeError("لم يتم العثور على مقاطع قابلة للدبلجة لهذا الفيديو.")
                segments_duration = segments[-1].end
                manifest.segments_total = len(segments)
                save_manifest(manifest, output_dir)

            self._check_cancel(cancel_event)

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

            # --------------------------------------------------------------
            # Path A: VIDEO_ONLY (DOWNLOAD -> MUX -> DONE)
            # --------------------------------------------------------------
            if req.export_kind == ExportKind.VIDEO_ONLY:
                dl_start = 0.05
                dl_end = 0.90

                def _on_dl_only(frac: float, msg: str) -> None:
                    _notify(JobStage.DOWNLOADING, dl_start + (dl_end - dl_start) * frac, msg)

                _notify(JobStage.DOWNLOADING, dl_start, "بدء تحميل الفيديو", persist=True)
                source_video_path, source_duration = self._stage_download(
                    manifest=manifest,
                    req=req,
                    job_dir=job_dir,
                    temp_dir=temp_dir,
                    output_dir=output_dir,
                    audio_needed=audio_needed,
                    on_dl_progress=_on_dl_only,
                    cancel_event=cancel_event,
                )
                self._check_cancel(cancel_event)

                base_stem = build_export_stem(resolved_title, video_id, req)
                final_path = self._reserve_path(
                    output_dir, base_stem, req.output_format.value, manifest.job_id
                )
                reserved_final = final_path

                _notify(JobStage.MERGING, 0.94, "تجهيز الملف النهائي", persist=True)
                self._remux_fn(
                    source_video_path,
                    final_path,
                    output_format=req.output_format,
                    cancel_event=cancel_event,
                )
                self._check_cancel(cancel_event)

                _cleanup_job_source(manifest)
                shutil.rmtree(temp_dir, ignore_errors=True)
                self._mark_done(
                    manifest,
                    output_dir=output_dir,
                    final_path=final_path,
                    srt_path=None,
                    script_path=None,
                    duration=source_duration or None,
                    on_progress=on_progress,
                    on_stage_change=on_stage_change,
                )
                elapsed_s = round(time.monotonic() - started_at, 2)
                _emit_stage_log(
                    JobStage.DONE.value,
                    elapsed_s=elapsed_s,
                    output_filename=final_path.name,
                )
                log_event(
                    "jobs",
                    f"Completed job {manifest.job_id}",
                    extra={
                        "elapsed_s": elapsed_s,
                        "file": final_path.name,
                    },
                )
                return manifest

            # --------------------------------------------------------------
            # Stage 2: DOWNLOAD || DUB (for VIDEO_DUBBED) or DUB (for AUDIO_DUBBED)
            # --------------------------------------------------------------
            source_video_path: Path | None = None
            source_duration = 0.0
            dubbed_segments: list[DubbedSegment] = []

            if req.export_kind == ExportKind.VIDEO_DUBBED:
                prog_lock = threading.Lock()
                prog_state: dict[str, Any] = {
                    "dl": 0.0,
                    "dub": 0.0,
                    "dl_msg": "بدء تحميل الفيديو",
                    "dub_msg": "تجهيز المقاطع العربية",
                }
                dl_result: dict[str, Any] = {"path": None, "duration": 0.0, "error": None}
                dub_aborted = threading.Event()

                def _emit_combined(*, persist: bool = False) -> None:
                    with prog_lock:
                        combined = 0.05 + (0.30 * prog_state["dl"]) + (0.50 * prog_state["dub"])
                        stage = (
                            JobStage.DUBBING
                            if prog_state["dl"] >= 1.0
                            else JobStage.DOWNLOADING
                        )
                        msg = f"{prog_state['dl_msg']} | {prog_state['dub_msg']}"
                    _notify(stage, combined, msg, persist=persist)

                def _on_dl_par(frac: float, msg: str) -> None:
                    if dub_aborted.is_set():
                        raise DownloadCancelledError("Aborted after peer dubbing stop.")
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
                        path, dur = self._stage_download(
                            manifest=manifest,
                            req=req,
                            job_dir=job_dir,
                            temp_dir=temp_dir,
                            output_dir=output_dir,
                            audio_needed=audio_needed,
                            on_dl_progress=_on_dl_par,
                            cancel_event=cancel_event,
                        )
                        dl_result["path"] = path
                        dl_result["duration"] = dur
                    except BaseException as exc:
                        dl_result["error"] = exc

                def _peer_error_check() -> None:
                    err = dl_result["error"]
                    if err is not None:
                        raise err

                _emit_combined(persist=True)
                dl_thread = threading.Thread(
                    target=_download_worker,
                    name=f"dl-par-{video_id}-{manifest.job_id[:6]}",
                    daemon=True,
                )
                dl_thread_ref = dl_thread
                dl_thread.start()

                dub_error: BaseException | None = None
                try:
                    dubbed_segments = self._stage_dub(
                        manifest=manifest,
                        req=req,
                        segments=segments,
                        cache_root=cache_root,
                        output_dir=output_dir,
                        on_dub_progress=_on_dub_par,
                        cancel_event=cancel_event,
                        peer_error_check=_peer_error_check,
                    )
                except BaseException as exc:
                    dub_error = exc
                    dub_aborted.set()
                finally:
                    if dub_error is None:
                        while dl_thread.is_alive():
                            if cancel_event.is_set():
                                break
                            dl_thread.join(timeout=0.15)
                    if dl_thread.is_alive():
                        dl_thread.join(timeout=30.0)

                if dub_error is not None:
                    raise dub_error
                self._check_cancel(cancel_event)
                if dl_result["error"] is not None:
                    raise dl_result["error"]
                source_video_path = dl_result["path"]
                source_duration = float(dl_result["duration"] or 0.0)
                if source_video_path is None:
                    raise RuntimeError("تعذّر الحصول على ملف الفيديو المحمّل.")
            else:
                dub_start = 0.08
                dub_end = 0.86

                def _on_dub_only(frac: float, msg: str) -> None:
                    _notify(JobStage.DUBBING, dub_start + (dub_end - dub_start) * frac, msg)

                _notify(JobStage.DUBBING, dub_start, "تجهيز المقاطع العربية", persist=True)
                dubbed_segments = self._stage_dub(
                    manifest=manifest,
                    req=req,
                    segments=segments,
                    cache_root=cache_root,
                    output_dir=output_dir,
                    on_dub_progress=_on_dub_only,
                    cancel_event=cancel_event,
                )

            self._check_cancel(cancel_event)

            # --------------------------------------------------------------
            # Stage 3: ALIGN + Stage 4: MUX -> DONE
            # --------------------------------------------------------------
            base_stem = build_export_stem(resolved_title, video_id, req)
            final_ext = req.output_format.value
            final_path = self._reserve_path(output_dir, base_stem, final_ext, manifest.job_id)
            reserved_final = final_path
            actual_stem = final_path.stem

            # Stage .txt and .srt inside temp_dir so failed merges leave zero orphan files.
            script_text = "\n\n".join(
                s.arabic_text.strip() for s in dubbed_segments if s.arabic_text.strip()
            )
            tmp_script_path = temp_dir / f"{actual_stem}.txt"
            tmp_script_path.write_text(script_text, encoding="utf-8")

            tmp_srt_path: Path | None = None
            if req.embed_subtitles:
                tmp_srt_path = temp_dir / f"{actual_stem}.srt"
                generate_srt(dubbed_segments, tmp_srt_path)

            _notify(JobStage.MERGING, 0.86, "تجميع المسار الصوتي المتزامن", persist=True)
            total_duration = max(source_duration, segments_duration)
            dub_wav = temp_dir / "dub_aligned.wav"
            self._build_track_fn(
                dubbed_segments,
                total_duration,
                dub_wav,
                cancel_event=cancel_event,
            )
            self._check_cancel(cancel_event)

            if req.export_kind == ExportKind.AUDIO_DUBBED:
                _notify(JobStage.MERGING, 0.93, f"تصدير الصوت ({final_ext.upper()})")
                self._export_audio_fn(
                    dub_wav,
                    final_path,
                    output_format=req.output_format,
                    cancel_event=cancel_event,
                )
            else:
                assert source_video_path is not None
                _notify(JobStage.MERGING, 0.93, f"دمج الفيديو مع الدبلجة ({final_ext.upper()})")
                self._merge_fn(
                    source_video_path=source_video_path,
                    dub_wav_path=dub_wav,
                    output_path=final_path,
                    output_format=req.output_format,
                    audio_mix_mode=req.audio_mix_mode,
                    duck_volume_pct=req.duck_volume_pct,
                    srt_path=tmp_srt_path,
                    cancel_event=cancel_event,
                )

            self._check_cancel(cancel_event)

            # Promote staged .txt and .srt atomically only after FFmpeg succeeds.
            final_script_path = output_dir / f"{actual_stem}.txt"
            shutil.move(str(tmp_script_path), str(final_script_path))
            final_srt_path: Path | None = None
            if tmp_srt_path is not None and tmp_srt_path.exists():
                final_srt_path = output_dir / f"{actual_stem}.srt"
                shutil.move(str(tmp_srt_path), str(final_srt_path))

            final_duration = total_duration
            try:
                final_duration = float(
                    self._probe_media_fn(final_path).get("duration") or total_duration
                )
            except Exception:
                pass

            _cleanup_job_source(manifest)
            shutil.rmtree(temp_dir, ignore_errors=True)
            self._mark_done(
                manifest,
                output_dir=output_dir,
                final_path=final_path,
                srt_path=final_srt_path,
                script_path=final_script_path,
                duration=final_duration or None,
                on_progress=on_progress,
                on_stage_change=on_stage_change,
            )
            elapsed_s = round(time.monotonic() - started_at, 2)
            _emit_stage_log(
                JobStage.DONE.value,
                elapsed_s=elapsed_s,
                output_filename=final_path.name,
            )
            log_event(
                "jobs",
                f"Completed job {manifest.job_id}",
                extra={
                    "elapsed_s": elapsed_s,
                    "file": final_path.name,
                },
            )
            return manifest

        except (
            ExportCancelledError,
            DownloadCancelledError,
            MergeCancelledError,
            InterruptedError,
            FutureCancelledError,
        ):
            log_event("jobs", f"Cancelled job {manifest.job_id}", level="WARNING")
            _cleanup_job_source(manifest)
            if dl_thread_ref is None or not dl_thread_ref.is_alive():
                shutil.rmtree(temp_dir, ignore_errors=True)
            manifest.stage = JobStage.CANCELLED.value
            manifest.message = "تم إلغاء المهمة"
            manifest.error = None
            save_manifest(manifest, output_dir)
            _emit_stage_log(
                JobStage.CANCELLED.value,
                elapsed_s=round(time.monotonic() - started_at, 2),
            )
            if on_stage_change is not None:
                on_stage_change(manifest)
            on_progress(manifest.progress, manifest.message)
            return manifest

        except Exception as exc:
            if cancel_event.is_set():
                log_event("jobs", f"Cancelled job {manifest.job_id}", level="WARNING")
                _cleanup_job_source(manifest)
                if dl_thread_ref is None or not dl_thread_ref.is_alive():
                    shutil.rmtree(temp_dir, ignore_errors=True)
                manifest.stage = JobStage.CANCELLED.value
                manifest.message = "تم إلغاء المهمة"
                manifest.error = None
                save_manifest(manifest, output_dir)
                _emit_stage_log(
                    JobStage.CANCELLED.value,
                    elapsed_s=round(time.monotonic() - started_at, 2),
                )
                if on_stage_change is not None:
                    on_stage_change(manifest)
                on_progress(manifest.progress, manifest.message)
                return manifest

            is_daily_quota, min_wait_s = _extract_daily_quota(exc)
            if is_daily_quota:
                pause_msg = _format_quota_pause_message(exc, min_wait_s)
                log_event(
                    "jobs",
                    f"Paused job {manifest.job_id} ({video_id}) on daily quota: {pause_msg}",
                    level="WARNING",
                    extra={"video_id": video_id, "min_wait_s": min_wait_s},
                )
                if dl_thread_ref is None or not dl_thread_ref.is_alive():
                    shutil.rmtree(temp_dir, ignore_errors=True)
                manifest.stage = JobStage.PAUSED_QUOTA.value
                manifest.error = pause_msg
                manifest.message = pause_msg
                save_manifest(manifest, output_dir)
                _emit_stage_log(
                    JobStage.PAUSED_QUOTA.value,
                    elapsed_s=round(time.monotonic() - started_at, 2),
                    min_wait_s=min_wait_s,
                    error=pause_msg,
                )
                if on_stage_change is not None:
                    on_stage_change(manifest)
                on_progress(manifest.progress, pause_msg)
                return manifest

            err_msg = str(exc) or type(exc).__name__
            log_issue(
                "jobs",
                f"Job {manifest.job_id} ({video_id}) failed: {err_msg}",
                exc=exc,
                context={
                    "video_id": video_id,
                    "kind": req.export_kind.value,
                    "height": req.quality_height,
                },
            )
            if dl_thread_ref is None or not dl_thread_ref.is_alive():
                shutil.rmtree(temp_dir, ignore_errors=True)
            manifest.stage = JobStage.ERROR.value
            manifest.error = err_msg
            manifest.message = f"فشلت المهمة: {err_msg}"
            save_manifest(manifest, output_dir)
            _emit_stage_log(
                JobStage.ERROR.value,
                elapsed_s=round(time.monotonic() - started_at, 2),
                error=err_msg,
            )
            if on_stage_change is not None:
                on_stage_change(manifest)
            on_progress(manifest.progress, manifest.message)
            return manifest

        finally:
            if self._release_output_path_fn is not None:
                self._release_output_path_fn(reserved_final)
            if dl_thread_ref is None or not dl_thread_ref.is_alive():
                shutil.rmtree(temp_dir, ignore_errors=True)

    def _reserve_path(self, output_dir: Path, base_stem: str, ext: str, job_id: str) -> Path:
        if self._reserve_output_path_fn is not None:
            return self._reserve_output_path_fn(output_dir, base_stem, ext, job_id)
        return output_dir / f"{base_stem}.{ext}"

    def _mark_done(
        self,
        manifest: JobManifest,
        *,
        output_dir: Path,
        final_path: Path,
        srt_path: Path | None,
        script_path: Path | None,
        duration: float | None,
        on_progress: Callable[[float, str], None],
        on_stage_change: Callable[[JobManifest], None] | None,
    ) -> None:
        size_bytes = final_path.stat().st_size if final_path.exists() else None
        manifest.stage = JobStage.DONE.value
        manifest.progress = 1.0
        manifest.message = "اكتمل التصدير"
        manifest.output_path = str(final_path.resolve())
        manifest.output_filename = final_path.name
        manifest.srt_path = str(srt_path.resolve()) if srt_path and srt_path.exists() else None
        manifest.script_path = (
            str(script_path.resolve()) if script_path and script_path.exists() else None
        )
        manifest.filesize_bytes = size_bytes
        manifest.duration = round(duration, 2) if duration else None
        manifest.error = None
        save_manifest(manifest, output_dir)
        if on_stage_change is not None:
            on_stage_change(manifest)
        on_progress(1.0, manifest.message)
