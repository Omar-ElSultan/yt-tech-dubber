"""Tests for v2 DownloadJobManager, FastAPI v2 endpoints, library security, and unslop UI guards."""

from __future__ import annotations

import re
import shutil
import subprocess
import time
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from live_server import create_live_app
from src.pipeline.jobs import DownloadJobManager, resolve_library_file
from src.providers.llm_router import LLMProvider, LLMRouter
from src.domain.models import (
    AudioMixMode,
    DownloadMergeRequest,
    ExportKind,
    JobStage,
    OutputFormat,
    VideoFormatOption,
    VideoProbeInfo,
)
from src.pipeline.realtime import LiveSessionManager
from tests.conftest import FakeGeminiTTSClient


class _TimedFakeApi:
    def fetch(self, video_id: str, languages: list[str] | None = None) -> list[Any]:
        return [
            SimpleNamespace(text="Welcome to our AI Agents walkthrough.", start=0.0, duration=1.5),
            SimpleNamespace(text="Now we connect MCP and Docker.", start=1.5, duration=1.5),
        ]


class _FakeLLM(LLMProvider):
    name = "gemini"
    model = "gemini-test"

    def __init__(self) -> None:
        self.calls = 0

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.calls += 1
        return "أهلاً بيكم في شرح AI Agents و MCP مع Docker."


class _FakeWavEdge:
    def __init__(self, text: str, voice: str, *, rate: str, calls: list[int]) -> None:
        self._calls = calls

    def save_sync(self, out_path: str) -> None:
        self._calls.append(1)
        with wave.open(out_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(24000)
            wf.writeframes(b"\x01\x00" * 12000)


def _make_tiny_mp4(path: Path) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=2.5:size=320x180:rate=15",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=330:duration=2.5",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return path


def _wait_job(client: TestClient, job_id: str, timeout: float = 20.0) -> dict[str, Any]:
    deadline = time.time() + timeout
    while time.time() < deadline:
        data = client.get(f"/api/jobs/{job_id}").json()
        if data["stage"] in ("done", "error", "cancelled"):
            return data
        time.sleep(0.15)
    raise AssertionError(f"Job {job_id} did not finish within {timeout}s")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg required")
def test_v2_job_manager_and_api_end_to_end_reuses_cache_and_cleans_tmp(tmp_path: Path) -> None:
    out_dir = tmp_path / "outputs"
    cache_dir = out_dir / "_live_cache"
    llm = _FakeLLM()
    tts_calls: list[int] = []

    def _fake_probe(url: str) -> VideoProbeInfo:
        return VideoProbeInfo(
            video_id="dQw4w9WgXcQ",
            title="Agents & MCP Lab",
            channel="Dev Studio",
            duration=125.0,
            thumbnail_url="https://example.com/thumb.jpg",
            qualities=(
                VideoFormatOption(1080, "1080p (Full HD)", 30, "mp4", "avc1", 15_000_000, "best"),
                VideoFormatOption(720, "720p (HD)", 30, "mp4", "avc1", 8_000_000, "best"),
            ),
            has_english_captions=True,
        )

    def _fake_download(url: str, *, quality_height: int, output_format: OutputFormat, dest_dir: Path, on_progress: Any, cancel_event: Any) -> Path:
        on_progress(0.5, "halfway")
        return _make_tiny_mp4(dest_dir / "source.mp4")

    sess_mgr = LiveSessionManager(
        router_factory=lambda: LLMRouter({"gemini": llm}),
        transcript_api_cls=_TimedFakeApi,
        http_get_json=lambda _u, _t: {"title": "Agents & MCP Lab"},
        gemini_tts_client=FakeGeminiTTSClient(counter=tts_calls),
        cache_root=cache_dir,
        auto_fit_duration=False,
    )
    job_mgr = DownloadJobManager(
        session_manager=sess_mgr,
        download_fn=_fake_download,
        title_fn=lambda _vid: "Agents & MCP Lab",
    )
    app = create_live_app(sess_mgr, job_manager=job_mgr, output_dir=out_dir, probe_fn=_fake_probe)

    with TestClient(app) as client:
        # Health reports v2.2.0
        health = client.get("/api/health").json()
        assert health["version"] == "2.2.0"
        assert health["name"] == "Omar ElSultan dubber"
        assert health["ffmpeg_available"] is True

        # Probe endpoint returns structured qualities
        probe_resp = client.post("/api/probe", json={"url": "https://youtu.be/dQw4w9WgXcQ"})
        assert probe_resp.status_code == 200
        assert probe_resp.json()["qualities"][0]["height"] == 1080

        # Invalid kind/format mismatch -> 400
        bad_job = client.post(
            "/api/jobs",
            json={
                "url": "https://youtu.be/dQw4w9WgXcQ",
                "export_kind": "video_dubbed",
                "output_format": "mp3",
            },
        )
        assert bad_job.status_code == 400

        # DUAL_TRACK + WEBM -> 400
        bad_webm = client.post(
            "/api/jobs",
            json={
                "url": "https://youtu.be/dQw4w9WgXcQ",
                "export_kind": "video_dubbed",
                "output_format": "webm",
                "audio_mix_mode": "dual_track",
            },
        )
        assert bad_webm.status_code == 400

        # Origin guard blocks cross-origin access to local system/library/jobs routes
        yt_origin = {"Origin": "https://www.youtube.com"}
        assert client.get("/api/system/config", headers=yt_origin).status_code == 403
        assert client.get("/api/library", headers=yt_origin).status_code == 403
        assert client.get("/api/jobs", headers=yt_origin).status_code == 403
        # While keeping /api/health and /api/sessions accessible to extension
        assert client.get("/api/health", headers=yt_origin).status_code == 200

        # Start real video+dub merge job (MP4, ducked voice-over, embedded SRT)
        start = client.post(
            "/api/jobs",
            json={
                "url": "https://youtu.be/dQw4w9WgXcQ",
                "export_kind": "video_dubbed",
                "quality_height": 720,
                "output_format": "mp4",
                "audio_mix_mode": "voiceover_duck",
                "duck_volume_pct": 12,
                "embed_subtitles": True,
                "tts_engine": "edge",
                "voice": "Charon",
            },
        )
        assert start.status_code == 200
        job_id = start.json()["job_id"]
        finished = _wait_job(client, job_id)
        assert finished["stage"] == JobStage.DONE.value, finished
        assert finished["output_filename"].endswith("_720p_ar.mp4")
        assert Path(finished["output_path"]).exists()
        assert Path(finished["srt_path"]).exists()
        assert Path(finished["script_path"]).exists()
        # Temp dir cleaned up
        assert not (out_dir / "_tmp" / job_id).exists()

        # Run second job (audio-only MP3) and verify cache reuse (zero extra LLM/TTS calls)
        llm_before = llm.calls
        tts_before = len(tts_calls)
        start_audio = client.post(
            "/api/jobs",
            json={
                "url": "https://youtu.be/dQw4w9WgXcQ",
                "export_kind": "audio_dubbed",
                "output_format": "mp3",
                "tts_engine": "gemini",
                "voice": "Charon",
            },
        )
        audio_done = _wait_job(client, start_audio.json()["job_id"])
        assert audio_done["stage"] == JobStage.DONE.value, audio_done
        assert audio_done["output_filename"].endswith("_ar.mp3")
        assert llm.calls == llm_before
        assert len(tts_calls) == tts_before

        # Library lists exported files and serves/deletes safely
        lib = client.get("/api/library").json()
        names = [f["filename"] for f in lib["files"]]
        assert finished["output_filename"] in names
        assert audio_done["output_filename"] in names

        # GET /api/jobs returns both completed jobs
        jobs_list = client.get("/api/jobs").json()["jobs"]
        assert len(jobs_list) >= 2

        # VIDEO_ONLY export remuxes container cleanly
        vo_start = client.post(
            "/api/jobs",
            json={
                "url": "https://youtu.be/dQw4w9WgXcQ",
                "export_kind": "video_only",
                "quality_height": 720,
                "output_format": "mkv",
            },
        )
        assert vo_start.status_code == 200
        vo_done = _wait_job(client, vo_start.json()["job_id"])
        assert vo_done["stage"] == JobStage.DONE.value, vo_done
        assert vo_done["output_filename"].endswith("_720p.mkv")

        # Cancel endpoint marks job cancelled cleanly
        cancel_resp = client.post(f"/api/jobs/{vo_done['job_id']}/cancel")
        assert cancel_resp.status_code == 200

        # System config GET matches updated dir
        stream = client.get(f"/api/library/file/{audio_done['output_filename']}")
        assert stream.status_code == 200
        assert "attachment" not in (stream.headers.get("content-disposition") or "").lower()
        assert len(stream.content) > 100

        # Path traversal & dotfile protection
        assert client.get("/api/library/file/..%2F.env").status_code in (400, 404)
        assert client.get("/api/library/file/.env").status_code == 400
        assert client.delete("/api/library/file/..%2F.env").status_code in (400, 404)
        assert client.post("/api/system/reveal", json={"filename": "../.env"}).status_code == 400

        # Delete works
        del_resp = client.delete(f"/api/library/file/{audio_done['output_filename']}")
        assert del_resp.status_code == 200
        assert del_resp.json()["deleted"] is True

        # System config updates and reads output_dir
        alt_dir = tmp_path / "alt_exports"
        cfg = client.post("/api/system/config", json={"output_dir": str(alt_dir)})
        assert cfg.status_code == 200
        assert Path(cfg.json()["output_dir"]) == alt_dir.resolve()
        assert Path(client.get("/api/system/config").json()["output_dir"]) == alt_dir.resolve()


def test_resolve_library_file_blocks_traversal_and_dotfiles_but_allows_ellipsis(tmp_path: Path) -> None:
    root = tmp_path / "out"
    root.mkdir()
    with pytest.raises(ValueError):
        resolve_library_file(root, "../secret.env")
    with pytest.raises(ValueError):
        resolve_library_file(root, ".env")
    with pytest.raises(ValueError):
        resolve_library_file(root, "script.py")
    with pytest.raises(ValueError):
        resolve_library_file(root, "sub/file.mp4")
    with pytest.raises(ValueError):
        resolve_library_file(root, "..\\secret.env")
    assert resolve_library_file(root, "ok_video.mp4") == (root / "ok_video.mp4").resolve()
    ellipsis_name = "Wait..._What_dQw4w9WgXcQ_1080p_ar.mp4"
    assert resolve_library_file(root, ellipsis_name) == (root / ellipsis_name).resolve()


def test_desktop_app_helpers() -> None:
    import desktop_app

    assert desktop_app._normalize_client_host("0.0.0.0") == "127.0.0.1"
    assert desktop_app._normalize_client_host("::") == "127.0.0.1"
    assert desktop_app._normalize_client_host("127.0.0.1") == "127.0.0.1"

    free_port = desktop_app._pick_free_port("127.0.0.1")
    assert isinstance(free_port, int) and free_port > 0
    assert desktop_app._probe_existing_dubber("127.0.0.1", free_port, timeout=0.3) is False
    browser = desktop_app._find_chromium_app_browser()
    assert browser is None or Path(browser).exists()


def test_failed_merge_leaves_no_orphan_script_or_srt(tmp_path: Path) -> None:
    out_dir = tmp_path / "orphan_test"
    llm = _FakeLLM()
    tts_calls: list[int] = []

    def _boom_merge(**_kwargs: Any) -> Path:
        raise RuntimeError("Simulated FFmpeg failure")

    sess_mgr = LiveSessionManager(
        router_factory=lambda: LLMRouter({"gemini": llm}),
        transcript_api_cls=_TimedFakeApi,
        http_get_json=lambda _u, _t: {"title": "Fail Merge"},
        gemini_tts_client=FakeGeminiTTSClient(counter=tts_calls),
        cache_root=out_dir / "_live_cache",
        auto_fit_duration=False,
    )
    job_mgr = DownloadJobManager(
        session_manager=sess_mgr,
        download_fn=lambda url, *, quality_height, output_format, dest_dir, on_progress, cancel_event: _make_tiny_mp4(dest_dir / "source.mp4"),
        merge_fn=_boom_merge,
        title_fn=lambda _vid: "Fail Merge",
    )
    app = create_live_app(sess_mgr, job_manager=job_mgr, output_dir=out_dir)
    with TestClient(app) as client:
        start = client.post(
            "/api/jobs",
            json={
                "url": "https://youtu.be/dQw4w9WgXcQ",
                "export_kind": "video_dubbed",
                "output_format": "mp4",
                "tts_engine": "gemini",
                "voice": "Charon",
            },
        )
        done = _wait_job(client, start.json()["job_id"])
        assert done["stage"] == JobStage.ERROR.value
        assert client.get("/api/library").json()["files"] == []


def test_unslop_ui_static_guards_for_studio_and_extension() -> None:
    repo = Path(__file__).resolve().parent.parent
    targets = [
        repo / "web" / "index.html",
        repo / "web" / "styles.css",
        repo / "web" / "app.js",
        repo / "chrome_extension" / "popup.html",
        repo / "chrome_extension" / "popup.js",
        repo / "chrome_extension" / "content.js",
        repo / "chrome_extension" / "styles.css",
    ]

    emoji_re = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")
    slop_colors = ("#0284c7", "#2563eb", "violet-", "indigo-", "fuchsia-", "linear-gradient")

    for path in targets:
        text = path.read_text(encoding="utf-8")
        assert not emoji_re.search(text), f"Found emoji in {path.name}"
        assert "backdrop-filter" not in text, f"Found backdrop-filter slop in {path.name}"
        for banned in slop_colors:
            assert banned not in text.lower(), f"Found banned slop token '{banned}' in {path.name}"

    styles = (repo / "web" / "styles.css").read_text(encoding="utf-8")
    assert "letter-spacing: 0" in styles
    assert "#111110" in styles
    assert "#d97706" in styles
    assert "Dubai" in styles

    index_html = (repo / "web" / "index.html").read_text(encoding="utf-8")
    assert 'dir="ltr"' in index_html
    assert "<bdi" in index_html
    assert "Live Synced Player" in index_html


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg required")
def test_job_retry_endpoint_resumes_from_cache_and_keys_reset_sessions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import live_server as ls

    out_dir = tmp_path / "retry_outputs"
    fake_env = tmp_path / "isolated.env"
    monkeypatch.setattr(ls, "get_env_file_path", lambda: fake_env)
    monkeypatch.setattr("src.infra.paths.get_env_file_path", lambda: fake_env)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY_2", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY_3", raising=False)

    llm = _FakeLLM()
    tts_calls: list[int] = []
    merge_attempts = {"count": 0}

    def _flaky_merge(
        *,
        source_video_path: Path,
        dub_wav_path: Path,
        output_path: Path,
        **_kwargs: Any,
    ) -> Path:
        merge_attempts["count"] += 1
        if merge_attempts["count"] == 1:
            raise RuntimeError("Transient first failure")
        output_path.write_bytes(b"FAKE-MERGED-MP4")
        return output_path

    sess_mgr = LiveSessionManager(
        router_factory=lambda: LLMRouter({"gemini": llm}),
        transcript_api_cls=_TimedFakeApi,
        http_get_json=lambda _u, _t: {"title": "Retry Lab"},
        gemini_tts_client=FakeGeminiTTSClient(counter=tts_calls),
        cache_root=out_dir / "_live_cache",
        auto_fit_duration=False,
    )
    job_mgr = DownloadJobManager(
        session_manager=sess_mgr,
        download_fn=lambda url, *, quality_height, output_format, dest_dir, on_progress, cancel_event: _make_tiny_mp4(dest_dir / "source.mp4"),
        merge_fn=_flaky_merge,
        title_fn=lambda _vid: "Retry Lab",
    )
    app = create_live_app(sess_mgr, job_manager=job_mgr, output_dir=out_dir)

    with TestClient(app) as client:
        start = client.post(
            "/api/jobs",
            json={
                "url": "https://youtu.be/dQw4w9WgXcQ",
                "export_kind": "video_dubbed",
                "output_format": "mp4",
                "tts_engine": "gemini",
                "voice": "Charon",
            },
        )
        assert start.status_code == 200
        job_id = start.json()["job_id"]
        failed = _wait_job(client, job_id)
        assert failed["stage"] == JobStage.ERROR.value

        llm_after_first = llm.calls
        tts_after_first = len(tts_calls)
        # Export runs on dedicated ExportJobRunner, never polluting LiveSessionManager
        assert len(sess_mgr._sessions) == 0

        # Retry resumes the same job in-place directly from cached dubbed segments
        retry = client.post(f"/api/jobs/{job_id}/retry")
        assert retry.status_code == 200
        retried_id = retry.json()["job_id"]
        assert retried_id == job_id
        retried_done = _wait_job(client, retried_id)
        assert retried_done["stage"] == JobStage.DONE.value
        assert llm.calls == llm_after_first
        assert len(tts_calls) == tts_after_first

        # Unknown job retry -> 404
        assert client.post("/api/jobs/nonexistent99/retry").status_code == 404

        # Open a live session so we can verify /api/system/keys closes stale live sessions
        live_resp = client.post(
            "/api/sessions",
            json={
                "url": "https://youtu.be/dQw4w9WgXcQ",
                "style": "egyptian",
                "voice": "Charon",
            },
        )
        assert live_resp.status_code == 200
        assert len(sess_mgr._sessions) == 1

        # Saving multiple Google AI Studio keys closes stale sessions, encrypts at rest, and updates count
        key_resp = client.post(
            "/api/system/keys",
            json={
                "values": {
                    "GEMINI_API_KEY": "test-dummy-value-12345",
                    "GEMINI_API_KEY_2": "test-backup-key-67890",
                }
            },
        )
        assert key_resp.status_code == 200
        key_data = key_resp.json()
        assert key_data["default_voice"] == "Charon"
        assert key_data["configured_key_count"] == 2
        assert key_data["encryption_backend"]
        assert key_data["keys"]["GEMINI_API_KEY"]["encrypted"] is True
        assert key_data["keys"]["GEMINI_API_KEY_2"]["encrypted"] is True
        raw_env = fake_env.read_text(encoding="utf-8")
        assert "test-dummy-value-12345" not in raw_env
        assert "test-backup-key-67890" not in raw_env
        assert ("enc:dpapi:" in raw_env) or ("enc:fernet:" in raw_env)
        assert len(sess_mgr._sessions) == 0


def test_reveal_in_file_manager_handles_spaces_commas_and_percent(tmp_path: Path, monkeypatch) -> None:
    import sys
    from unittest.mock import patch
    import live_server as ls

    weird_dir = tmp_path / "Omar ElSultan dubber"
    weird_dir.mkdir(parents=True, exist_ok=True)
    weird_file = weird_dir / "Master_95%_AI,Agents.mp4"
    weird_file.write_bytes(b"mp4")

    monkeypatch.setattr(sys, "platform", "win32")

    with patch("live_server._win32_open_and_select", return_value=True) as mock_select:
        ls._reveal_in_file_manager(weird_file, is_folder=False)
        mock_select.assert_called_once_with(weird_file.resolve())

    # If SHOpenFolderAndSelectItems returns False and path contains a comma, open parent folder via os.startfile
    with (
        patch("live_server._win32_open_and_select", return_value=False),
        patch("live_server.os.startfile", create=True) as mock_startfile,
    ):
        ls._reveal_in_file_manager(weird_file, is_folder=False)
        mock_startfile.assert_called_once_with(str(weird_file.parent.resolve()))

    # Without a comma, fallback uses single quoted explorer.exe /select,"<path>" string
    no_comma_file = weird_dir / "Master_95%_AI_Agents.mp4"
    no_comma_file.write_bytes(b"mp4")
    with (
        patch("live_server._win32_open_and_select", return_value=False),
        patch("live_server.subprocess.Popen") as mock_popen,
    ):
        ls._reveal_in_file_manager(no_comma_file, is_folder=False)
        mock_popen.assert_called_once()
        cmd = mock_popen.call_args[0][0]
        assert isinstance(cmd, str)
        assert cmd == f'explorer.exe /select,"{no_comma_file.resolve()}"'


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg required")
def test_video_dubbed_runs_download_and_dubbing_in_parallel(tmp_path: Path) -> None:
    import threading

    both_started = threading.Event()
    dl_entered = threading.Event()
    dub_entered = threading.Event()

    class _BarrierLLM(LLMProvider):
        name = "gemini"
        model = "gemini-test"

        def generate(self, system_prompt: str, user_prompt: str) -> str:
            dub_entered.set()
            if dl_entered.wait(timeout=3.0):
                both_started.set()
            return "شرح متوازي سريع عن AI Agents."

    def _barrier_download(url: str, *, quality_height: int, output_format: OutputFormat, dest_dir: Path, on_progress: Any, cancel_event: Any) -> Path:
        dl_entered.set()
        if dub_entered.wait(timeout=3.0):
            both_started.set()
        on_progress(1.0, "done")
        return _make_tiny_mp4(dest_dir / "source.mp4")

    out_dir = tmp_path / "par_out"
    tts_calls: list[int] = []
    sess_mgr = LiveSessionManager(
        router_factory=lambda: LLMRouter({"gemini": _BarrierLLM()}),
        transcript_api_cls=_TimedFakeApi,
        http_get_json=lambda _u, _t: {"title": "Parallel Lab"},
        gemini_tts_client=FakeGeminiTTSClient(counter=tts_calls),
        cache_root=out_dir / "_live_cache",
        auto_fit_duration=False,
    )
    job_mgr = DownloadJobManager(
        session_manager=sess_mgr,
        download_fn=_barrier_download,
        title_fn=lambda _vid: "Parallel Lab",
    )
    app = create_live_app(sess_mgr, job_manager=job_mgr, output_dir=out_dir)

    with TestClient(app) as client:
        start = client.post(
            "/api/jobs",
            json={
                "url": "https://youtu.be/dQw4w9WgXcQ",
                "export_kind": "video_dubbed",
                "output_format": "mp4",
                "tts_engine": "gemini",
                "voice": "Charon",
            },
        )
        assert start.status_code == 200
        done = _wait_job(client, start.json()["job_id"])
        assert done["stage"] == JobStage.DONE.value, done
        assert both_started.is_set(), "Download and dubbing did NOT run concurrently!"
