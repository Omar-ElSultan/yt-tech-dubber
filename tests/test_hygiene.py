"""Tests for Task 7 resource hygiene: LRU cache eviction, session idle reaper, and startup sweeps."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from live_server import create_live_app
from src.pipeline.export_job import (
    JOBS_DIR_NAME,
    TMP_DIR_NAME,
    JobManifest,
    export_cache_dir,
    manifest_dir,
    serialize_request,
)
from src.pipeline.jobs import (
    DownloadJobManager,
    HygieneSweepReport,
    _JobRecord,
    sweep_stale_artifacts,
)
from src.providers.llm_router import LLMProvider, LLMRouter
from src.domain.models import (
    ArabicStyle,
    DownloadMergeRequest,
    ExportKind,
    JobStage,
    OutputFormat,
    TimedSegment,
)
from src.pipeline.realtime import LiveSessionManager
from src.pipeline.segment_store import (
    DEFAULT_CACHE_MAX_GB,
    SegmentStore,
    evict_cache,
    get_cache_max_bytes,
)
from src.providers.tts import format_speech_rate
from tests.conftest import FakeGeminiTTSClient


class _FakeClock:
    def __init__(self, initial: float = 1000.0) -> None:
        self.now = float(initial)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += float(seconds)
        return self.now


class _StubTranscriptApi:
    def fetch(self, video_id: str, languages: list[str] | None = None) -> list[Any]:
        return [
            SimpleNamespace(text="Hello world from Python.", start=0.0, duration=5.0),
            SimpleNamespace(text="Today we check resource hygiene.", start=5.0, duration=5.0),
        ]


class _StubLLM(LLMProvider):
    name = "gemini"
    model = "gemini-2.5-flash"

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        return "أهلاً بيك في اختبار التنظيف."


def _make_cache_entry(cache_root: Path, name: str, size_bytes: int, mtime: float) -> Path:
    entry = cache_root / name
    entry.mkdir(parents=True, exist_ok=True)
    payload = entry / "seg_0000.wav"
    payload.write_bytes(b"\x00" * size_bytes)
    os.utime(payload, (mtime, mtime))
    os.utime(entry, (mtime, mtime))
    return entry


def _write_manifest(
    output_dir: Path,
    *,
    job_id: str,
    stage: str,
    updated_at: float,
    video_id: str = "dQw4w9WgXcQ",
    voice: str = "Kore",
    style: ArabicStyle = ArabicStyle.EGYPTIAN,
    rate: str = "+10%",
    backdate_fs: bool = False,
) -> Path:
    req = DownloadMergeRequest(
        url=f"https://www.youtube.com/watch?v={video_id}",
        export_kind=ExportKind.VIDEO_DUBBED,
        output_format=OutputFormat.MP4,
        style=style,
        voice=voice,
        rate=rate,
        output_dir=output_dir,
    )
    mf = JobManifest(
        job_id=job_id,
        request=serialize_request(req),
        video_id=video_id,
        stage=stage,
        created_at=updated_at - 60.0,
        updated_at=updated_at,
        title="Sample Video",
        message="status",
    )
    jdir = manifest_dir(output_dir, job_id)
    jdir.mkdir(parents=True, exist_ok=True)
    mf_file = jdir / "manifest.json"
    mf_file.write_text(json.dumps(mf.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    if backdate_fs:
        os.utime(mf_file, (updated_at, updated_at))
        os.utime(jdir, (updated_at, updated_at))
    return jdir


# ---------------------------------------------------------------------------
# 1. LRU cache eviction (src/pipeline/segment_store.py)
# ---------------------------------------------------------------------------


def test_evict_cache_lru_by_mtime_and_respects_budget(tmp_path: Path) -> None:
    cache_root = tmp_path / "_live_cache"
    t0 = 1_700_000_000.0
    oldest = _make_cache_entry(cache_root, "vid_old", 400, t0 - 300)
    middle = _make_cache_entry(cache_root, "vid_mid", 400, t0 - 200)
    newest = _make_cache_entry(cache_root, "vid_new", 400, t0 - 100)

    # Budget holds 2 entries (800 bytes); only the oldest must be evicted.
    freed = evict_cache(cache_root, max_bytes=850)
    assert freed == 400
    assert not oldest.exists()
    assert middle.exists()
    assert newest.exists()

    # Running again when already within budget frees nothing.
    assert evict_cache(cache_root, max_bytes=850) == 0
    assert middle.exists()
    assert newest.exists()


def test_evict_cache_skips_protected_dirs(tmp_path: Path) -> None:
    cache_root = tmp_path / "_live_cache"
    t0 = 1_700_000_000.0
    protected = _make_cache_entry(cache_root, "vid_protected", 500, t0 - 500)
    older_free = _make_cache_entry(cache_root, "vid_free_old", 500, t0 - 300)
    newer_free = _make_cache_entry(cache_root, "vid_free_new", 500, t0 - 100)

    freed = evict_cache(cache_root, max_bytes=1000, protected_dirs=[protected])
    assert freed == 500
    assert protected.exists()
    assert not older_free.exists()
    assert newer_free.exists()

    # Even with max_bytes=0, protected directories are never removed.
    freed_all = evict_cache(cache_root, max_bytes=0, protected_dirs=[protected])
    assert freed_all == 500
    assert protected.exists()
    assert not newer_free.exists()


def test_evict_cache_honors_dubber_cache_max_gb_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DUBBER_CACHE_MAX_GB", raising=False)
    assert get_cache_max_bytes() == int(DEFAULT_CACHE_MAX_GB * (1024**3))

    monkeypatch.setenv("DUBBER_CACHE_MAX_GB", "0.5")
    assert get_cache_max_bytes() == int(0.5 * (1024**3))

    for bad in ("-1", "not-a-number", "nan", "inf"):
        monkeypatch.setenv("DUBBER_CACHE_MAX_GB", bad)
        assert get_cache_max_bytes() == int(DEFAULT_CACHE_MAX_GB * (1024**3))

    monkeypatch.setenv("DUBBER_CACHE_MAX_GB", "0")
    assert get_cache_max_bytes() == 0

    cache_root = tmp_path / "_live_cache"
    entry = _make_cache_entry(cache_root, "vid_any", 256, 1_700_000_000.0)
    freed = evict_cache(cache_root)
    assert freed == 256
    assert not entry.exists()


def test_segment_store_load_refreshes_dir_mtime_for_lru(tmp_path: Path) -> None:
    cache_root = tmp_path / "_live_cache"
    dir_a = cache_root / "vid_a"
    dir_b = cache_root / "vid_b"
    seg = TimedSegment(index=0, start=0.0, end=2.0, text="Hello cache LRU.")
    pcm = b"\x01\x00" * 2400

    store_a = SegmentStore(dir_a)
    store_b = SegmentStore(dir_b)
    store_a.save(
        seg,
        arabic_text="أهلاً",
        pcm=pcm,
        sample_rate=24000,
        provider="gemini",
        tts_model="gemini-2.5-flash-preview-tts",
        voice="Kore",
    )
    store_b.save(
        seg,
        arabic_text="أهلاً",
        pcm=pcm,
        sample_rate=24000,
        provider="gemini",
        tts_model="gemini-2.5-flash-preview-tts",
        voice="Kore",
    )

    # Make dir_a older than dir_b, then read dir_a to mark it most-recently-used.
    old_t = time.time() - 5000.0
    mid_t = time.time() - 2500.0
    os.utime(dir_a, (old_t, old_t))
    os.utime(dir_b, (mid_t, mid_t))

    assert store_a.load(seg) is not None
    assert dir_a.stat().st_mtime > dir_b.stat().st_mtime

    # Evict down to roughly one directory's size -> dir_b (now LRU) should be evicted, dir_a kept.
    size_a = sum(p.stat().st_size for p in dir_a.rglob("*") if p.is_file())
    freed = evict_cache(cache_root, max_bytes=size_a + 10)
    assert freed > 0
    assert dir_a.exists()
    assert not dir_b.exists()


# ---------------------------------------------------------------------------
# 2. LiveSessionManager last_access & idle reaper (src/pipeline/realtime.py)
# ---------------------------------------------------------------------------


def _make_session_manager(
    tmp_path: Path,
    *,
    clock: _FakeClock,
    idle_timeout_s: float = 600.0,
    reaper_interval_s: float = 0.0,
    active_job_check: Any = None,
) -> LiveSessionManager:
    return LiveSessionManager(
        router_factory=lambda: LLMRouter(providers={"gemini": _StubLLM()}),
        transcript_api_cls=_StubTranscriptApi,
        http_get_json=lambda _url, _t: {"title": "Test Title"},
        gemini_tts_client=FakeGeminiTTSClient(),
        cache_root=tmp_path / "_live_cache",
        auto_fit_duration=False,
        idle_timeout_s=idle_timeout_s,
        reaper_interval_s=reaper_interval_s,
        clock=clock,
        active_job_check=active_job_check,
    )


def test_session_manager_tracks_last_access_and_reaps_idle_with_fake_clock(
    tmp_path: Path,
) -> None:
    clock = _FakeClock(1000.0)
    mgr = _make_session_manager(tmp_path, clock=clock, idle_timeout_s=600.0, reaper_interval_s=0.0)
    try:
        sess_a = mgr.create_or_get_session(url="https://youtu.be/dQw4w9WgXcQ")
        assert mgr.get_last_access(sess_a.session_id) == 1000.0

        clock.advance(400.0)  # t = 1400
        sess_b = mgr.create_or_get_session(url="https://youtu.be/jNQXAC9IVRw")
        assert mgr.get_last_access(sess_b.session_id) == 1400.0

        # Accessing sess_a via get_session refreshes its last_access to 1400.
        assert mgr.get_session(sess_a.session_id) is sess_a
        assert mgr.get_last_access(sess_a.session_id) == 1400.0

        # Touching sess_b via status_snapshot refreshes sess_b to 1800 while sess_a stays 1400.
        clock.advance(400.0)  # t = 1800
        sess_b.status_snapshot()
        assert mgr.get_last_access(sess_b.session_id) == 1800.0
        assert mgr.get_last_access(sess_a.session_id) == 1400.0

        # At t = 2000, sess_a has been idle for exactly 600s (not strictly > 600s).
        clock.advance(200.0)  # t = 2000
        assert mgr.reap_idle_sessions() == []
        assert sess_a.session_id in mgr._sessions

        # At t = 2001, sess_a has been idle 601s (> 600s) while sess_b is idle 201s.
        clock.advance(1.0)  # t = 2001
        reaped = mgr.reap_idle_sessions()
        assert reaped == [sess_a.session_id]
        assert sess_a._stop_event.is_set()
        assert mgr.get_session(sess_a.session_id) is None
        assert sess_b.session_id in mgr._sessions
        assert mgr.active_cache_dirs() == {sess_b.cache_dir.resolve()}
    finally:
        mgr.close_all()


def test_session_reaper_skips_session_referenced_by_running_job(tmp_path: Path) -> None:
    clock = _FakeClock(1000.0)
    referenced = {"flag": True}
    mgr = _make_session_manager(
        tmp_path,
        clock=clock,
        idle_timeout_s=600.0,
        reaper_interval_s=0.0,
        active_job_check=lambda _sess: referenced["flag"],
    )
    try:
        sess = mgr.create_or_get_session(url="https://youtu.be/dQw4w9WgXcQ")
        clock.advance(1000.0)  # idle 1000s > 600s

        # While referenced by a running job, reaper must NOT close it.
        assert mgr.reap_idle_sessions() == []
        assert not sess._stop_event.is_set()

        # Once the job finishes, reaper closes the idle session immediately.
        referenced["flag"] = False
        reaped = mgr.reap_idle_sessions()
        assert reaped == [sess.session_id]
        assert sess._stop_event.is_set()
    finally:
        mgr.close_all()


def test_session_reaper_background_thread_closes_idle_and_stops_cleanly(tmp_path: Path) -> None:
    clock = _FakeClock(500.0)
    mgr = _make_session_manager(
        tmp_path,
        clock=clock,
        idle_timeout_s=600.0,
        reaper_interval_s=0.02,
    )
    try:
        sess = mgr.create_or_get_session(url="https://youtu.be/dQw4w9WgXcQ")
        reaper_thread = mgr._reaper_thread
        assert reaper_thread is not None
        assert reaper_thread.is_alive()

        # Advance fake clock past idle threshold and wait for background thread tick.
        clock.advance(650.0)
        deadline = time.monotonic() + 2.0
        while not sess._stop_event.is_set() and time.monotonic() < deadline:
            time.sleep(0.02)

        assert sess._stop_event.is_set()
        assert sess.session_id not in mgr._sessions

        # Closing all sessions stops the reaper; opening a new session restarts it cleanly.
        mgr.close_all()
        assert not reaper_thread.is_alive()

        sess_2 = mgr.create_or_get_session(url="https://youtu.be/jNQXAC9IVRw")
        reaper_2 = mgr._reaper_thread
        assert reaper_2 is not None
        assert reaper_2.is_alive()
        clock.advance(650.0)
        deadline = time.monotonic() + 2.0
        while not sess_2._stop_event.is_set() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert sess_2._stop_event.is_set()
    finally:
        reaper_ref = mgr._reaper_thread
        mgr.close_all()
        if reaper_ref is not None:
            assert not reaper_ref.is_alive()


def test_download_job_manager_is_session_referenced_only_for_running_jobs(
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "outputs"
    cache_root = out_dir / "_live_cache"
    job_mgr = DownloadJobManager(cache_root=cache_root)
    req = DownloadMergeRequest(
        url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        output_dir=out_dir,
        voice="Kore",
    )
    fake_session = SimpleNamespace(
        video_id="dQw4w9WgXcQ",
        cache_dir=cache_root / "dQw4w9WgXcQ_live12345678",
    )

    rec = _JobRecord(
        job_id="job_run",
        request=req,
        video_id="dQw4w9WgXcQ",
        stage=JobStage.DUBBING,
    )
    job_mgr._jobs["job_run"] = rec
    assert job_mgr.is_session_referenced(fake_session) is True

    # Paused / finished jobs should not keep an idle live session pinned in memory.
    rec.stage = JobStage.PAUSED_QUOTA
    assert job_mgr.is_session_referenced(fake_session) is False
    # ...but their cache directory IS still protected against disk eviction!
    assert len(job_mgr.active_cache_dirs(include_paused=True)) == 1
    assert len(job_mgr.active_cache_dirs(include_paused=False)) == 0

    rec.stage = JobStage.DONE
    rec.resumable = False
    assert job_mgr.is_session_referenced(fake_session) is False
    assert len(job_mgr.active_cache_dirs(include_paused=True)) == 0


# ---------------------------------------------------------------------------
# 3. Startup hygiene sweeps & FastAPI lifespan (src/pipeline/jobs.py + live_server.py)
# ---------------------------------------------------------------------------


def test_sweep_stale_artifacts_removes_tmp_expired_terminal_jobs_stray_tmps_and_evicts(
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    fake_now = 2_000_000_000.0
    hour = 3600.0

    # _tmp entries: stale dir + stale file + one active job dir
    tmp_root = out_dir / TMP_DIR_NAME
    stale_tmp_dir = tmp_root / "old_job_tmp"
    stale_tmp_dir.mkdir(parents=True)
    (stale_tmp_dir / "partial.wav").write_bytes(b"123")
    stale_tmp_file = tmp_root / "orphan.part"
    stale_tmp_file.write_bytes(b"456")
    active_tmp_dir = tmp_root / "running_job_1"
    active_tmp_dir.mkdir(parents=True)
    (active_tmp_dir / "working.wav").write_bytes(b"789")

    # _jobs entries: terminal > 24h (delete), terminal < 24h (keep), non-terminal > 24h (keep)
    done_old = _write_manifest(out_dir, job_id="done_old", stage="done", updated_at=fake_now - 25 * hour)
    cancel_old = _write_manifest(
        out_dir, job_id="cancel_old", stage="cancelled", updated_at=fake_now - 30 * hour
    )
    err_old = _write_manifest(out_dir, job_id="err_old", stage="error", updated_at=fake_now - 48 * hour)
    done_recent = _write_manifest(
        out_dir, job_id="done_recent", stage="done", updated_at=fake_now - 2 * hour
    )
    paused_old = _write_manifest(
        out_dir, job_id="paused_old", stage="paused_quota", updated_at=fake_now - 72 * hour
    )
    crashed_old = _write_manifest(
        out_dir, job_id="crashed_old", stage="dubbing", updated_at=fake_now - 72 * hour
    )

    # Stray .*.tmp* files vs legitimate top-level files in output_dir
    stray_1 = out_dir / ".video.mp4.abc123.tmp"
    stray_1.write_bytes(b"tmp1")
    stray_2 = out_dir / ".export.tmp.mp4"
    stray_2.write_bytes(b"tmp2")
    good_video = out_dir / "final_dub.mp4"
    good_video.write_bytes(b"real video")
    studio_cfg = out_dir / "_studio_config.json"
    studio_cfg.write_text('{"output_dir": "."}', encoding="utf-8")

    # Cache entries for LRU eviction
    cache_root = out_dir / "_live_cache"
    protected_cache = _make_cache_entry(cache_root, "protected_vid", 500, fake_now - 900)
    old_cache = _make_cache_entry(cache_root, "old_vid", 500, fake_now - 500)
    new_cache = _make_cache_entry(cache_root, "new_vid", 500, fake_now - 100)

    report = sweep_stale_artifacts(
        out_dir,
        cache_root=cache_root,
        now=fake_now,
        protected_cache_dirs=[protected_cache],
        active_job_ids={"running_job_1"},
        max_cache_bytes=1000,
    )

    assert isinstance(report, HygieneSweepReport)
    assert report.tmp_entries_removed == 2
    assert report.job_dirs_removed == 3
    assert report.stray_tmp_files_removed == 2
    assert report.cache_bytes_freed == 500

    # Verify _tmp state
    assert not stale_tmp_dir.exists()
    assert not stale_tmp_file.exists()
    assert active_tmp_dir.exists()

    # Verify _jobs state
    assert not done_old.exists()
    assert not cancel_old.exists()
    assert not err_old.exists()
    assert done_recent.exists()
    assert paused_old.exists()
    assert crashed_old.exists()

    # Verify output_dir top-level files
    assert not stray_1.exists()
    assert not stray_2.exists()
    assert good_video.exists()
    assert studio_cfg.exists()

    # Verify cache eviction state
    assert protected_cache.exists()
    assert not old_cache.exists()
    assert new_cache.exists()


def test_lifespan_startup_runs_hygiene_sweep_and_protects_paused_job_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = tmp_path / "studio_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("DUBBER_CACHE_MAX_GB", "0")

    old_ts = time.time() - (30 * 3600.0)

    # Seed _tmp junk
    crashed_tmp = out_dir / TMP_DIR_NAME / "abandoned"
    crashed_tmp.mkdir(parents=True)
    (crashed_tmp / "chunk.wav").write_bytes(b"junk")

    # Seed old terminal job (>24h) and old paused_quota job (>24h)
    old_done = _write_manifest(
        out_dir,
        job_id="old_done",
        stage="done",
        updated_at=old_ts,
        backdate_fs=True,
    )
    paused_dir = _write_manifest(
        out_dir,
        job_id="paused_1",
        stage="paused_quota",
        updated_at=old_ts,
        video_id="dQw4w9WgXcQ",
        voice="Kore",
        style=ArabicStyle.EGYPTIAN,
        rate="+10%",
        backdate_fs=True,
    )

    # Seed stray tmp and real exported media
    stray = out_dir / ".dub.mp4.9999.tmp"
    stray.write_bytes(b"partial")
    real_media = out_dir / "kept_video.mp4"
    real_media.write_bytes(b"valid")

    # Seed cache dir belonging to paused_1 (must be protected!) + unrelated cache dir (evicted!)
    cache_root = out_dir / "_live_cache"
    paused_cache = export_cache_dir(
        cache_root,
        "dQw4w9WgXcQ",
        ArabicStyle.EGYPTIAN,
        "Kore",
        format_speech_rate("+10%"),
    )
    paused_cache.mkdir(parents=True, exist_ok=True)
    (paused_cache / "seg_0000.wav").write_bytes(b"cached_audio")
    unrelated_cache = _make_cache_entry(cache_root, "unrelated_old", 1024, old_ts)

    app = create_live_app(output_dir=out_dir)
    with TestClient(app) as client:
        assert client.get("/api/health").status_code == 200
        # Paused job should still be loaded and visible in /api/jobs
        jobs_resp = client.get("/api/jobs").json()["jobs"]
        assert any(j["job_id"] == "paused_1" and j["resumable"] is True for j in jobs_resp)

    assert not crashed_tmp.exists()
    assert not old_done.exists()
    assert not stray.exists()
    assert not unrelated_cache.exists()
    assert paused_dir.exists()
    assert paused_cache.exists()
    assert real_media.exists()
