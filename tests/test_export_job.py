"""Tests for Task 6: SegmentDubber, ExportJobRunner, persistent JobManifest, quota pause/resume, and cancel hygiene."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from cli import main as cli_main
from live_server import create_live_app
from src.pipeline.export_job import (
    ExportJobRunner,
    JobManifest,
    manifest_path,
    save_manifest,
    serialize_request,
)
from src.providers.gemini_gateway import GeminiGateway, RetryPolicy, UsageLedger
from src.pipeline.jobs import DownloadJobManager
from src.domain.models import (
    ArabicStyle,
    DownloadMergeRequest,
    ExportKind,
    JobStage,
    OutputFormat,
    TimedSegment,
)
from src.pipeline.segment_dubber import SegmentDubber
from src.pipeline.segment_store import SegmentStore
from tests.fakes import FakeGeminiClient


def _make_export_cues(num_segments: int) -> list[Any]:
    """Create timestamped cues that group into `num_segments` export windows (~110s each)."""
    return [
        SimpleNamespace(
            text=f"Segment {i} explains Docker containers, Kubernetes pods, and API gateways.",
            start=float(i * 110),
            duration=105.0,
        )
        for i in range(num_segments)
    ]


class _ScriptedTranscriptApi:
    def __init__(self, num_segments: int) -> None:
        self._num_segments = num_segments
        self.fetch_calls = 0

    def __call__(self) -> "_ScriptedTranscriptApi":
        return self

    def fetch(self, video_id: str, languages: list[str] | None = None) -> list[Any]:
        self.fetch_calls += 1
        return _make_export_cues(self._num_segments)


def _pcm_bytes(duration_s: float = 0.5, sample_rate: int = 24000) -> bytes:
    return b"\x02\x00" * int(round(duration_s * sample_rate))


def _fake_build_track(segs: Any, dur: float, out_wav: Path, cancel_event: Any = None) -> Path:
    if cancel_event is not None and cancel_event.is_set():
        from src.media.merger import MergeCancelledError

        raise MergeCancelledError("Cancelled in align")
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    out_wav.write_bytes(b"RIFF-ALIGNED-WAV")
    return out_wav


def _fake_merge(
    *,
    source_video_path: Path,
    dub_wav_path: Path,
    output_path: Path,
    cancel_event: Any = None,
    **_kwargs: Any,
) -> Path:
    if cancel_event is not None and cancel_event.is_set():
        from src.media.merger import MergeCancelledError

        raise MergeCancelledError("Cancelled in mux")
    assert source_video_path.exists()
    assert dub_wav_path.exists()
    output_path.write_bytes(b"FAKE-MERGED-MP4")
    return output_path


def _fake_export_audio(
    dub_wav_path: Path,
    output_path: Path,
    *,
    output_format: OutputFormat,
    cancel_event: Any = None,
) -> Path:
    if cancel_event is not None and cancel_event.is_set():
        from src.media.merger import MergeCancelledError

        raise MergeCancelledError("Cancelled in audio mux")
    assert dub_wav_path.exists()
    output_path.write_bytes(b"FAKE-EXPORTED-AUDIO")
    return output_path


def _wait_job_manager(
    mgr: DownloadJobManager,
    job_id: str,
    *,
    stop_stages: tuple[str, ...] = (
        JobStage.DONE.value,
        JobStage.ERROR.value,
        JobStage.CANCELLED.value,
        JobStage.PAUSED_QUOTA.value,
    ),
    timeout: float = 15.0,
) -> dict[str, Any]:
    deadline = time.time() + timeout
    while time.time() < deadline:
        snap = mgr.get_job(job_id)
        if snap is not None and snap["stage"] in stop_stages:
            return snap
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} did not reach {stop_stages} within {timeout}s")


# ---------------------------------------------------------------------------
# 1. Stateless SegmentDubber contract & cache hit
# ---------------------------------------------------------------------------


def test_segment_dubber_stateless_dub_cache_hit_and_cancel(tmp_path: Path) -> None:
    fake_client = FakeGeminiClient(
        default_text="شرح عربي واضح لـ Docker و API.",
        default_pcm=_pcm_bytes(0.5),
    )
    gw = GeminiGateway(
        keys=["key-dubber-1"],
        client_factory=lambda _k: fake_client,
        policy=RetryPolicy(base_delay_s=0.0),
        ledger=UsageLedger(persist=False),
    )
    store = SegmentStore(tmp_path / "seg_cache")
    dubber = SegmentDubber(
        gateway=gw,
        store=store,
        style=ArabicStyle.EGYPTIAN,
        voice="Charon",
        rate_pct=5,
        text_models=("gemini-3.5-flash-lite",),
        tts_models=("gemini-2.5-flash-preview-tts",),
        auto_fit_duration=False,
    )
    seg = TimedSegment(index=0, start=0.0, end=5.0, text="Docker and API architecture.")

    # Pre-cancelled event aborts before any API calls
    cancelled = threading.Event()
    cancelled.set()
    with pytest.raises(InterruptedError):
        dubber.dub(seg, previous_text="", cancel_event=cancelled)
    assert len(fake_client.calls) == 0

    # First dub runs 1 text + 1 TTS call and saves lossless WAV
    first = dubber.dub(seg, previous_text="")
    assert first.audio_path.exists()
    assert first.audio_path.suffix == ".wav"
    assert "Docker" in first.arabic_text
    assert len(fake_client.calls) == 2

    # Second dub hits SegmentStore cache with 0 additional API calls
    second = dubber.dub(seg, previous_text="")
    assert second.audio_path == first.audio_path
    assert second.arabic_text == first.arabic_text
    assert len(fake_client.calls) == 2


# ---------------------------------------------------------------------------
# 2. Simulated crash mid-DUB -> restart -> resume skips completed segments & source
# ---------------------------------------------------------------------------


def test_resume_after_simulated_crash_mid_dub_skips_done_segments_and_source(
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "outputs"
    cache_root = out_dir / "_live_cache"
    video_id = "dQw4w9WgXcQ"
    pcm = _pcm_bytes(0.5)

    # Run 1 client: succeeds for 2 TTS calls (segments 0 & 1), then simulates crash on 3rd TTS
    tts_counter_run1 = {"n": 0}
    text_counter_run1 = {"n": 0}

    class _CrashMidDubModels:
        def generate_content(self, **kwargs: Any) -> Any:
            cfg = kwargs.get("config")
            modalities = getattr(cfg, "response_modalities", None) or []
            if "AUDIO" in modalities:
                tts_counter_run1["n"] += 1
                if tts_counter_run1["n"] >= 3:
                    raise RuntimeError("Simulated hard crash mid-DUB")
                part = SimpleNamespace(inline_data=SimpleNamespace(data=pcm))
                cand = SimpleNamespace(content=SimpleNamespace(parts=[part]))
                return SimpleNamespace(candidates=[cand])
            text_counter_run1["n"] += 1
            return SimpleNamespace(text=f"ترجمة المقطع رقم {text_counter_run1['n']} عن Docker.")

    gw1 = GeminiGateway(
        keys=["key-crash-1"],
        client_factory=lambda _k: SimpleNamespace(models=_CrashMidDubModels()),
        policy=RetryPolicy(max_attempts_per_slot=1, base_delay_s=0.0),
        ledger=UsageLedger(persist=False),
    )

    download_calls = {"count": 0}

    def _counting_download(
        url: str,
        *,
        quality_height: int,
        output_format: OutputFormat,
        dest_dir: Path,
        on_progress: Any,
        cancel_event: Any,
    ) -> Path:
        download_calls["count"] += 1
        src = dest_dir / "source.mp4"
        src.write_bytes(b"FAKE-SOURCE-MP4-BYTES")
        on_progress(1.0, "done")
        return src

    req = DownloadMergeRequest(
        url=f"https://youtu.be/{video_id}",
        export_kind=ExportKind.VIDEO_DUBBED,
        quality_height=720,
        output_format=OutputFormat.MP4,
        voice="Charon",
        output_dir=out_dir,
    )

    # Run 1 directly through ExportJobRunner to simulate an unclean mid-DUB interruption
    job_id = "crashjob0001"
    manifest1 = JobManifest(
        job_id=job_id,
        request=serialize_request(req),
        video_id=video_id,
        stage=JobStage.QUEUED.value,
    )
    runner1 = ExportJobRunner(
        gateway=gw1,
        cache_root=cache_root,
        transcript_api_cls=_ScriptedTranscriptApi(4),
        download_fn=_counting_download,
        build_track_fn=_fake_build_track,
        merge_fn=_fake_merge,
        probe_media_fn=lambda _p: {"duration": 440.0},
        title_fn=lambda _v: "Crash Recovery Lab",
        auto_fit_duration=False,
    )
    res1 = runner1.run(
        manifest1,
        on_progress=lambda _p, _m: None,
        cancel_event=threading.Event(),
    )
    assert res1.stage == JobStage.ERROR.value
    assert res1.segments_total == 4
    assert res1.segments_done == [0, 1]
    assert download_calls["count"] == 1
    assert res1.source_video_path is not None and Path(res1.source_video_path).exists()
    assert not (out_dir / "_tmp" / job_id).exists()

    # Simulate an abrupt kill mid-DUB where manifest on disk was still in non-terminal "dubbing"
    res1.stage = JobStage.DUBBING.value
    res1.error = None
    save_manifest(res1, out_dir)
    mf_file = manifest_path(out_dir, job_id)
    assert mf_file.exists()

    # Restart: new DownloadJobManager with healthy gateway scans disk manifests
    run2_text_calls: list[dict[str, Any]] = []
    run2_tts_calls: list[dict[str, Any]] = []

    class _HealthyRun2Models:
        def generate_content(self, **kwargs: Any) -> Any:
            cfg = kwargs.get("config")
            modalities = getattr(cfg, "response_modalities", None) or []
            if "AUDIO" in modalities:
                run2_tts_calls.append(kwargs)
                part = SimpleNamespace(inline_data=SimpleNamespace(data=pcm))
                cand = SimpleNamespace(content=SimpleNamespace(parts=[part]))
                return SimpleNamespace(candidates=[cand])
            run2_text_calls.append(kwargs)
            return SimpleNamespace(text="ترجمة المقطع المستأنف عن Docker.")

    gw2 = GeminiGateway(
        keys=["key-crash-2"],
        client_factory=lambda _k: SimpleNamespace(models=_HealthyRun2Models()),
        policy=RetryPolicy(max_attempts_per_slot=1, base_delay_s=0.0),
        ledger=UsageLedger(persist=False),
    )
    mgr2 = DownloadJobManager(
        gateway=gw2,
        cache_root=cache_root,
        output_dir=out_dir,
        transcript_api_cls=_ScriptedTranscriptApi(4),
        download_fn=_counting_download,
        build_track_fn=_fake_build_track,
        merge_fn=_fake_merge,
        probe_media_fn=lambda _p: {"duration": 440.0},
        title_fn=lambda _v: "Crash Recovery Lab",
        auto_fit_duration=False,
    )
    try:
        listed = mgr2.list_jobs()
        assert len(listed) == 1
        assert listed[0]["job_id"] == job_id
        assert listed[0]["stage"] == JobStage.ERROR.value
        assert listed[0]["resumable"] is True

        # Resume the crashed job
        resumed = mgr2.retry_job(job_id)
        assert resumed is not None
        assert resumed["job_id"] == job_id

        finished = _wait_job_manager(mgr2, job_id)
        assert finished["stage"] == JobStage.DONE.value, finished
        assert finished["resumable"] is False
        assert Path(finished["output_path"]).exists()

        # Proof of idempotency: ONLY the 2 remaining segments (2 & 3) called gateway,
        # and download_fn was NEVER called a second time!
        assert len(run2_text_calls) == 2
        assert len(run2_tts_calls) == 2
        assert download_calls["count"] == 1
        assert not (out_dir / "_tmp" / job_id).exists()
        # Persisted source video cleaned up once DONE
        saved_final = json.loads(mf_file.read_text(encoding="utf-8"))
        assert saved_final["stage"] == JobStage.DONE.value
        assert saved_final["segments_done"] == [0, 1, 2, 3]
        assert saved_final["source_video_path"] is None
    finally:
        mgr2.close_all()


# ---------------------------------------------------------------------------
# 3. DAILY_QUOTA exhaustion -> PAUSED_QUOTA with wait time -> restart -> retry completes
# ---------------------------------------------------------------------------


def test_daily_quota_pauses_job_persists_manifest_and_resumes_via_api(
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "quota_outputs"
    cache_root = out_dir / "_live_cache"
    pcm = _pcm_bytes(0.5)
    tts_attempts_run1 = {"n": 0}

    class _QuotaOnSecondSegmentModels:
        def generate_content(self, **kwargs: Any) -> Any:
            cfg = kwargs.get("config")
            modalities = getattr(cfg, "response_modalities", None) or []
            if "AUDIO" in modalities:
                tts_attempts_run1["n"] += 1
                if tts_attempts_run1["n"] == 1:
                    part = SimpleNamespace(inline_data=SimpleNamespace(data=pcm))
                    cand = SimpleNamespace(content=SimpleNamespace(parts=[part]))
                    return SimpleNamespace(candidates=[cand])
                raise RuntimeError(
                    "429 RESOURCE_EXHAUSTED GenerateRequestsPerDayPerProjectPerModel-FreeTier "
                    "limit: 10 retryDelay: '7200s'"
                )
            return SimpleNamespace(text="شرح تقني عن Docker و Kubernetes.")

    gw1 = GeminiGateway(
        keys=["key-quota-1"],
        client_factory=lambda _k: SimpleNamespace(models=_QuotaOnSecondSegmentModels()),
        policy=RetryPolicy(max_attempts_per_slot=1, base_delay_s=0.0),
        ledger=UsageLedger(persist=False),
    )
    mgr1 = DownloadJobManager(
        gateway=gw1,
        cache_root=cache_root,
        output_dir=out_dir,
        transcript_api_cls=_ScriptedTranscriptApi(3),
        build_track_fn=_fake_build_track,
        export_audio_fn=_fake_export_audio,
        probe_media_fn=lambda _p: {"duration": 330.0},
        title_fn=lambda _v: "Quota Pause Video",
        auto_fit_duration=False,
    )

    try:
        req = DownloadMergeRequest(
            url="https://youtu.be/dQw4w9WgXcQ",
            export_kind=ExportKind.AUDIO_DUBBED,
            output_format=OutputFormat.MP3,
            voice="Charon",
            output_dir=out_dir,
        )
        started = mgr1.start_job(req)
        job_id = started["job_id"]
        paused = _wait_job_manager(mgr1, job_id)
        assert paused["stage"] == JobStage.PAUSED_QUOTA.value, paused
        assert paused["resumable"] is True
        # Wait time (7200s -> 2 ساعة) must be included in message/error
        assert "ساعة" in paused["message"]
        assert "الحصة اليومية" in paused["message"]

        mf_data = json.loads(manifest_path(out_dir, job_id).read_text(encoding="utf-8"))
        assert mf_data["stage"] == JobStage.PAUSED_QUOTA.value
        assert mf_data["segments_done"] == [0]
    finally:
        mgr1.close_all()

    # Simulate server restart with a fresh backup key in gateway
    run2_text = {"n": 0}
    run2_tts = {"n": 0}

    class _FreshKeyModels:
        def generate_content(self, **kwargs: Any) -> Any:
            cfg = kwargs.get("config")
            modalities = getattr(cfg, "response_modalities", None) or []
            if "AUDIO" in modalities:
                run2_tts["n"] += 1
                part = SimpleNamespace(inline_data=SimpleNamespace(data=pcm))
                cand = SimpleNamespace(content=SimpleNamespace(parts=[part]))
                return SimpleNamespace(candidates=[cand])
            run2_text["n"] += 1
            return SimpleNamespace(text="استكمال الشرح التقني عن Kubernetes.")

    gw2 = GeminiGateway(
        keys=["key-quota-backup-2"],
        client_factory=lambda _k: SimpleNamespace(models=_FreshKeyModels()),
        policy=RetryPolicy(max_attempts_per_slot=1, base_delay_s=0.0),
        ledger=UsageLedger(persist=False),
    )
    mgr2 = DownloadJobManager(
        gateway=gw2,
        cache_root=cache_root,
        output_dir=out_dir,
        transcript_api_cls=_ScriptedTranscriptApi(3),
        build_track_fn=_fake_build_track,
        export_audio_fn=_fake_export_audio,
        probe_media_fn=lambda _p: {"duration": 330.0},
        title_fn=lambda _v: "Quota Pause Video",
        auto_fit_duration=False,
    )
    app = create_live_app(job_manager=mgr2, gateway=gw2, output_dir=out_dir)

    with TestClient(app) as client:
        # GET /api/jobs exposes the persisted resumable job from disk
        jobs_resp = client.get("/api/jobs")
        assert jobs_resp.status_code == 200
        jobs = jobs_resp.json()["jobs"]
        assert len(jobs) == 1
        assert jobs[0]["job_id"] == job_id
        assert jobs[0]["stage"] == JobStage.PAUSED_QUOTA.value
        assert jobs[0]["resumable"] is True
        assert "ساعة" in jobs[0]["message"]

        # POST /api/jobs/{job_id}/retry resumes in-place and skips already-dubbed segment 0
        retry_resp = client.post(f"/api/jobs/{job_id}/retry")
        assert retry_resp.status_code == 200
        assert retry_resp.json()["job_id"] == job_id

        deadline = time.time() + 15.0
        final: dict[str, Any] = retry_resp.json()
        while time.time() < deadline:
            final = client.get(f"/api/jobs/{job_id}").json()
            if final["stage"] in (JobStage.DONE.value, JobStage.ERROR.value, JobStage.PAUSED_QUOTA.value):
                break
            time.sleep(0.05)

        assert final["stage"] == JobStage.DONE.value, final
        assert final["resumable"] is False
        assert Path(final["output_path"]).exists()
        # Segment 0 was cached; only segments 1 and 2 hit the gateway
        assert run2_text["n"] == 2
        assert run2_tts["n"] == 2

    # Third startup must NOT resurrect the completed (terminal) job as resumable
    mgr3 = DownloadJobManager(gateway=gw2, cache_root=cache_root, output_dir=out_dir)
    try:
        assert mgr3.list_jobs() == []
    finally:
        mgr3.close_all()


# ---------------------------------------------------------------------------
# 4. Cancel during each stage cleans _tmp/<job_id> and leaves no orphans
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cancel_stage", ["download", "dub", "align", "mux"])
def test_cancel_during_each_stage_cleans_tmp_and_marks_cancelled(
    tmp_path: Path, cancel_stage: str
) -> None:
    out_dir = tmp_path / f"cancel_{cancel_stage}"
    cache_root = out_dir / "_live_cache"
    pcm = _pcm_bytes(0.4)
    stage_entered = threading.Event()
    proceed_cancel = threading.Event()

    def _download_hook(
        url: str,
        *,
        quality_height: int,
        output_format: OutputFormat,
        dest_dir: Path,
        on_progress: Any,
        cancel_event: threading.Event,
    ) -> Path:
        (dest_dir / "partial.part").write_bytes(b"partial-download")
        if cancel_stage == "download":
            stage_entered.set()
            cancel_event.wait(timeout=5.0)
            from src.media.downloader import DownloadCancelledError

            raise DownloadCancelledError("Cancelled during download")
        src = dest_dir / "source.mp4"
        src.write_bytes(b"SOURCE-MP4")
        on_progress(1.0, "done")
        return src

    class _CancelAwareModels:
        def generate_content(self, **kwargs: Any) -> Any:
            cfg = kwargs.get("config")
            modalities = getattr(cfg, "response_modalities", None) or []
            if "AUDIO" in modalities:
                if cancel_stage == "dub":
                    stage_entered.set()
                    proceed_cancel.wait(timeout=5.0)
                part = SimpleNamespace(inline_data=SimpleNamespace(data=pcm))
                cand = SimpleNamespace(content=SimpleNamespace(parts=[part]))
                return SimpleNamespace(candidates=[cand])
            return SimpleNamespace(text="مقطع تجريبي لاختبار الإلغاء.")

    def _align_hook(segs: Any, dur: float, out_wav: Path, cancel_event: threading.Event | None = None) -> Path:
        out_wav.write_bytes(b"PARTIAL-ALIGN")
        if cancel_stage == "align":
            stage_entered.set()
            assert cancel_event is not None
            cancel_event.wait(timeout=5.0)
            from src.media.merger import MergeCancelledError

            raise MergeCancelledError("Cancelled during align")
        return out_wav

    def _merge_hook(
        *,
        source_video_path: Path,
        dub_wav_path: Path,
        output_path: Path,
        cancel_event: threading.Event | None = None,
        **_kwargs: Any,
    ) -> Path:
        if cancel_stage == "mux":
            stage_entered.set()
            assert cancel_event is not None
            cancel_event.wait(timeout=5.0)
            from src.media.merger import MergeCancelledError

            raise MergeCancelledError("Cancelled during mux")
        output_path.write_bytes(b"MERGED")
        return output_path

    gw = GeminiGateway(
        keys=["key-cancel-1"],
        client_factory=lambda _k: SimpleNamespace(models=_CancelAwareModels()),
        policy=RetryPolicy(max_attempts_per_slot=1, base_delay_s=0.0),
        ledger=UsageLedger(persist=False),
    )
    mgr = DownloadJobManager(
        gateway=gw,
        cache_root=cache_root,
        output_dir=out_dir,
        transcript_api_cls=_ScriptedTranscriptApi(2),
        download_fn=_download_hook,
        build_track_fn=_align_hook,
        merge_fn=_merge_hook,
        probe_media_fn=lambda _p: {"duration": 220.0},
        title_fn=lambda _v: "Cancel Stage Lab",
        auto_fit_duration=False,
    )
    try:
        req = DownloadMergeRequest(
            url="https://youtu.be/dQw4w9WgXcQ",
            export_kind=ExportKind.VIDEO_DUBBED,
            quality_height=720,
            output_format=OutputFormat.MP4,
            voice="Charon",
            output_dir=out_dir,
        )
        started = mgr.start_job(req)
        job_id = started["job_id"]

        assert stage_entered.wait(timeout=8.0), f"Never entered stage {cancel_stage}"
        cancelled = mgr.cancel_job(job_id)
        proceed_cancel.set()
        assert cancelled is not None
        assert cancelled["stage"] == JobStage.CANCELLED.value

        # Wait for worker thread cleanup
        mgr.close_all()

        # _tmp/<job_id> MUST be deleted cleanly
        assert not (out_dir / "_tmp" / job_id).exists()
        # No orphan output files (.mp4, .srt, .txt) left at top level of out_dir
        top_files = [p for p in out_dir.iterdir() if p.is_file()]
        assert top_files == []
        # Persisted manifest marks CANCELLED (terminal, not resumable on restart)
        mf = json.loads(manifest_path(out_dir, job_id).read_text(encoding="utf-8"))
        assert mf["stage"] == JobStage.CANCELLED.value
        assert mf["source_video_path"] is None
    finally:
        proceed_cancel.set()
        mgr.close_all()


# ---------------------------------------------------------------------------
# 5. Concurrency bounds: <= 2 translation look-ahead workers, strictly 1 TTS worker
# ---------------------------------------------------------------------------


def test_dub_stage_bounds_translation_lookahead_to_2_and_tts_to_1(tmp_path: Path) -> None:
    out_dir = tmp_path / "conc_out"
    pcm = _pcm_bytes(0.4)
    lock = threading.Lock()
    stats = {
        "text_active": 0,
        "text_max": 0,
        "tts_active": 0,
        "tts_max": 0,
        "text_total": 0,
        "tts_total": 0,
    }
    two_text_barrier = threading.Barrier(2, timeout=3.0)
    barrier_passed = {"ok": False}

    class _ConcurrencyModels:
        def generate_content(self, **kwargs: Any) -> Any:
            cfg = kwargs.get("config")
            modalities = getattr(cfg, "response_modalities", None) or []
            if "AUDIO" in modalities:
                with lock:
                    stats["tts_active"] += 1
                    stats["tts_max"] = max(stats["tts_max"], stats["tts_active"])
                    stats["tts_total"] += 1
                try:
                    time.sleep(0.03)
                    part = SimpleNamespace(inline_data=SimpleNamespace(data=pcm))
                    cand = SimpleNamespace(content=SimpleNamespace(parts=[part]))
                    return SimpleNamespace(candidates=[cand])
                finally:
                    with lock:
                        stats["tts_active"] -= 1
            else:
                with lock:
                    stats["text_active"] += 1
                    stats["text_max"] = max(stats["text_max"], stats["text_active"])
                    stats["text_total"] += 1
                    idx = stats["text_total"]
                try:
                    if idx <= 2:
                        try:
                            two_text_barrier.wait()
                            barrier_passed["ok"] = True
                        except threading.BrokenBarrierError:
                            pass
                    time.sleep(0.02)
                    return SimpleNamespace(text=f"ترجمة مقطع رقم {idx} بنجاح.")
                finally:
                    with lock:
                        stats["text_active"] -= 1

    gw = GeminiGateway(
        keys=["key-conc-1"],
        client_factory=lambda _k: SimpleNamespace(models=_ConcurrencyModels()),
        policy=RetryPolicy(max_attempts_per_slot=1, base_delay_s=0.0),
        ledger=UsageLedger(persist=False),
    )
    req = DownloadMergeRequest(
        url="https://youtu.be/dQw4w9WgXcQ",
        export_kind=ExportKind.AUDIO_DUBBED,
        output_format=OutputFormat.MP3,
        voice="Charon",
        output_dir=out_dir,
    )
    manifest = JobManifest(
        job_id="concjob00001",
        request=serialize_request(req),
        video_id="dQw4w9WgXcQ",
        stage=JobStage.QUEUED.value,
    )
    runner = ExportJobRunner(
        gateway=gw,
        cache_root=out_dir / "_live_cache",
        transcript_api_cls=_ScriptedTranscriptApi(5),
        build_track_fn=_fake_build_track,
        export_audio_fn=_fake_export_audio,
        probe_media_fn=lambda _p: {"duration": 550.0},
        title_fn=lambda _v: "Concurrency Test",
        auto_fit_duration=False,
    )
    final = runner.run(
        manifest,
        on_progress=lambda _p, _m: None,
        cancel_event=threading.Event(),
    )
    assert final.stage == JobStage.DONE.value
    assert stats["text_total"] == 5
    assert stats["tts_total"] == 5
    # Strictly 1 TTS worker, at most 2 concurrent look-ahead translation workers
    assert stats["tts_max"] == 1
    assert stats["text_max"] == 2
    assert barrier_passed["ok"] is True


# ---------------------------------------------------------------------------
# 6. Guardrails: standalone manager without LiveSessionManager, corrupt manifest resilience, CLI PAUSED_QUOTA
# ---------------------------------------------------------------------------


def test_corrupt_manifest_is_ignored_and_record_dict_is_superset(tmp_path: Path) -> None:
    out_dir = tmp_path / "corrupt_out"
    bad_dir = out_dir / "_jobs" / "broken999"
    bad_dir.mkdir(parents=True)
    (bad_dir / "manifest.json").write_text("{not valid json", encoding="utf-8")

    # Also write a valid paused manifest alongside the corrupt one
    req = DownloadMergeRequest(
        url="https://youtu.be/dQw4w9WgXcQ",
        export_kind=ExportKind.AUDIO_DUBBED,
        output_format=OutputFormat.MP3,
        output_dir=out_dir,
    )
    good = JobManifest(
        job_id="goodpaused01",
        request=serialize_request(req),
        video_id="dQw4w9WgXcQ",
        stage=JobStage.PAUSED_QUOTA.value,
        segments_total=4,
        segments_done=[0, 1],
        message="توقف مؤقت — تتجدد الحصة بعد 1 ساعة.",
        error="توقف مؤقت — تتجدد الحصة بعد 1 ساعة.",
    )
    save_manifest(good, out_dir)

    mgr = DownloadJobManager(output_dir=out_dir)
    try:
        jobs = mgr.list_jobs()
        assert len(jobs) == 1
        snap = jobs[0]
        assert snap["job_id"] == "goodpaused01"
        assert snap["stage"] == JobStage.PAUSED_QUOTA.value
        assert snap["resumable"] is True
        # Strict superset of legacy _JobRecord.to_dict() keys
        expected_legacy_keys = {
            "job_id",
            "video_id",
            "url",
            "title",
            "export_kind",
            "quality_height",
            "output_format",
            "audio_mix_mode",
            "duck_volume_pct",
            "embed_subtitles",
            "style",
            "voice",
            "stage",
            "progress",
            "message",
            "output_path",
            "output_filename",
            "stream_url",
            "srt_path",
            "script_path",
            "filesize_bytes",
            "duration",
            "error",
            "created_at",
            "updated_at",
            "resumable",
        }
        assert expected_legacy_keys.issubset(set(snap.keys()))

        # Cancelling a loaded resumable paused job clears it from future restarts
        cancelled = mgr.cancel_job("goodpaused01")
        assert cancelled is not None
        assert cancelled["stage"] == JobStage.CANCELLED.value
        assert cancelled["resumable"] is False
    finally:
        mgr.close_all()

    mgr_reloaded = DownloadJobManager(output_dir=out_dir)
    try:
        assert mgr_reloaded.list_jobs() == []
    finally:
        mgr_reloaded.close_all()


def test_cli_exits_nonzero_on_paused_quota(capsys: pytest.CaptureFixture[str]) -> None:
    class _PausedJobMgr:
        def start_job(self, _req: DownloadMergeRequest) -> dict[str, Any]:
            return {"job_id": "j1", "stage": "queued", "progress": 0.0, "message": "Queued"}

        def get_job(self, _job_id: str) -> dict[str, Any]:
            return {
                "job_id": "j1",
                "stage": JobStage.PAUSED_QUOTA.value,
                "progress": 0.3,
                "message": "توقف مؤقت بسبب الحصة اليومية — تتجدد بعد 2 ساعة",
                "error": "توقف مؤقت بسبب الحصة اليومية — تتجدد بعد 2 ساعة",
            }

        def cancel_job(self, _job_id: str) -> dict[str, Any]:
            return {"job_id": "j1", "stage": "cancelled"}

    code = cli_main(
        ["https://youtu.be/dQw4w9WgXcQ"],
        job_manager=_PausedJobMgr(),  # type: ignore[arg-type]
        poll_interval=0.0,
    )
    err = capsys.readouterr().err
    assert code == 1
    assert "الحصة اليومية" in err
