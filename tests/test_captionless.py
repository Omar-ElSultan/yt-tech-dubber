"""Tests for Task 9: Caption-less video fallback via Gemini audio transcription."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.media.downloader import (
    DownloadCancelledError,
    DownloadError,
    download_audio_for_transcription,
)
from src.pipeline.export_job import (
    ExportJobRunner,
    JobManifest,
    manifest_dir,
    serialize_request,
)
from src.providers.gemini_gateway import (
    GatewayExhaustedError,
    GeminiGateway,
    RetryPolicy,
    UsageLedger,
)
from src.pipeline.jobs import DownloadJobManager
from src.domain.models import (
    DownloadMergeRequest,
    ExportKind,
    JobStage,
    OutputFormat,
)
from src.media.transcript import (
    NoCaptionsError,
    TranscriptExtractionError,
    build_transcription_response_schema,
    fetch_transcript_cues,
    parse_transcription_cues_json,
)
from tests.fakes import FakeGeminiClient


def _pcm_bytes(duration_s: float = 0.4, sample_rate: int = 24000) -> bytes:
    return b"\x02\x00" * int(round(duration_s * sample_rate))


class TranscriptsDisabled(Exception):
    pass


class NoTranscriptFound(Exception):
    pass


class VideoUnavailable(Exception):
    pass


class _DisabledCaptionsApi:
    def fetch(self, video_id: str, languages: list[str] | None = None) -> list[Any]:
        raise TranscriptsDisabled(f"Subtitles disabled for {video_id}")


class _NoEnglishCaptionsApi:
    def fetch(self, video_id: str, languages: list[str] | None = None) -> list[Any]:
        raise NoTranscriptFound("No English track")

    def list(self, video_id: str) -> list[Any]:
        return [SimpleNamespace(language_code="fr", fetch=lambda: [])]


class _UnavailableVideoApi:
    def fetch(self, video_id: str, languages: list[str] | None = None) -> list[Any]:
        raise VideoUnavailable("Video is private or unavailable")


class _EmptyCaptionsApi:
    def fetch(self, video_id: str, languages: list[str] | None = None) -> list[Any]:
        return [SimpleNamespace(text="[Music]", start=0.0, duration=4.0)]


class _FakeAudioYDL:
    def __init__(
        self,
        opts: dict[str, Any],
        *,
        write_file: bool = True,
        ext: str = "opus",
    ) -> None:
        self.opts = opts
        self._write_file = write_file
        self._ext = ext

    def __enter__(self) -> "_FakeAudioYDL":
        return self

    def __exit__(self, *_args: Any) -> bool:
        return False

    def extract_info(self, url: str, download: bool = False) -> dict[str, Any]:
        assert "youtube.com/watch?v=" in url
        assert download is True
        for hook in self.opts.get("progress_hooks") or []:
            hook({"status": "downloading", "downloaded_bytes": 512, "total_bytes": 1024})
            hook({"status": "finished"})
        if not self._write_file:
            return {"title": "Missing audio"}
        target = Path(str(self.opts["outtmpl"]).replace("%(ext)s", self._ext))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"OggS" + b"\x00" * 512)
        return {"title": "Audio Track", "filepath": str(target)}


def _fake_build_track(segs: Any, dur: float, out_wav: Path, cancel_event: Any = None) -> Path:
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    out_wav.write_bytes(b"RIFF-ALIGNED-WAV")
    return out_wav


def _fake_export_audio(
    dub_wav_path: Path,
    output_path: Path,
    *,
    output_format: OutputFormat,
    cancel_event: Any = None,
) -> Path:
    assert dub_wav_path.exists()
    output_path.write_bytes(b"FAKE-MP3-OUT")
    return output_path


# ---------------------------------------------------------------------------
# 1. NoCaptionsError detection vs non-caption errors
# ---------------------------------------------------------------------------


def test_fetch_transcript_cues_raises_no_captions_error_for_missing_or_empty() -> None:
    for api_cls in (_DisabledCaptionsApi, _NoEnglishCaptionsApi, _EmptyCaptionsApi):
        with pytest.raises(NoCaptionsError) as exc_info:
            fetch_transcript_cues("dQw4w9WgXcQ", api_cls=api_cls)
        assert isinstance(exc_info.value, TranscriptExtractionError)


def test_fetch_transcript_cues_does_not_classify_unavailable_video_as_no_captions() -> None:
    with pytest.raises(TranscriptExtractionError) as exc_info:
        fetch_transcript_cues("dQw4w9WgXcQ", api_cls=_UnavailableVideoApi)
    assert not isinstance(exc_info.value, NoCaptionsError)


# ---------------------------------------------------------------------------
# 2. JSON transcription parser & monotonic timestamp validation
# ---------------------------------------------------------------------------


def test_parse_transcription_cues_json_valid_fenced_and_noise_filtered() -> None:
    raw = """```json
    [
      {"start": 0, "duration": 5.2, "text": "Welcome to our Docker deep dive."},
      {"start": 5.2, "duration": 2.0, "text": "[Music]"},
      {"start": 7.2, "duration": 6.5, "text": "Today we inspect Kubernetes networking."},
      {"start": 7.2, "duration": 4.0, "text": "And service meshes."}
    ]
    ```"""
    cues = parse_transcription_cues_json(raw)
    assert len(cues) == 3
    assert [c.text for c in cues] == [
        "Welcome to our Docker deep dive.",
        "Today we inspect Kubernetes networking.",
        "And service meshes.",
    ]
    assert [c.start for c in cues] == [0.0, 7.2, 7.2]
    assert [c.duration for c in cues] == [5.2, 6.5, 4.0]


@pytest.mark.parametrize(
    "bad_payload",
    [
        "",
        "not valid json {{{",
        '{"start": 0.0, "duration": 2.0, "text": "object not list"}',
        "[]",
        '["not-an-object"]',
        '[{"start": 0.0, "text": "missing duration"}]',
        '[{"start": true, "duration": 2.0, "text": "bool start"}]',
        '[{"start": 0.0, "duration": false, "text": "bool duration"}]',
        '[{"start": NaN, "duration": 2.0, "text": "nan start"}]',
        '[{"start": 0.0, "duration": Infinity, "text": "inf duration"}]',
        '[{"start": -1.0, "duration": 2.0, "text": "negative start"}]',
        '[{"start": 0.0, "duration": 0.0, "text": "zero duration"}]',
        '[{"start": 0.0, "duration": -2.0, "text": "negative duration"}]',
        '[{"start": 0.0, "duration": 2.0, "text": 12345}]',
        '[{"start": 0.0, "duration": 2.0, "text": "[Music]"}]',
        # Non-monotonic timestamps (10.0 -> 4.5)
        '[{"start": 10.0, "duration": 3.0, "text": "Later"}, {"start": 4.5, "duration": 3.0, "text": "Earlier"}]',
        # Non-monotonic even when out-of-order entry is noise
        '[{"start": 10.0, "duration": 3.0, "text": "Valid"}, {"start": 2.0, "duration": 1.0, "text": "[Music]"}]',
    ],
)
def test_parse_transcription_cues_json_rejects_invalid_and_non_monotonic(bad_payload: str) -> None:
    with pytest.raises(TranscriptExtractionError):
        parse_transcription_cues_json(bad_payload)


# ---------------------------------------------------------------------------
# 3. Audio-only downloader (bestaudio, <=64kbps opus)
# ---------------------------------------------------------------------------


def test_download_audio_for_transcription_configures_opus_64kbps_and_honors_cancel(
    tmp_path: Path,
) -> None:
    captured_opts: dict[str, Any] = {}
    progress_events: list[float] = []

    def _factory(opts: dict[str, Any]) -> _FakeAudioYDL:
        captured_opts.update(opts)
        return _FakeAudioYDL(opts, write_file=True, ext="opus")

    audio_file = download_audio_for_transcription(
        "https://youtu.be/dQw4w9WgXcQ",
        dest_dir=tmp_path / "audio_dl",
        max_bitrate_kbps=64,
        on_progress=lambda frac, _msg: progress_events.append(frac),
        ytdlp_factory=_factory,
    )
    assert audio_file.exists()
    assert audio_file.name == "transcript_audio.opus"
    assert "bestaudio[acodec*=opus][abr<=64]" in captured_opts["format"]
    assert captured_opts["postprocessors"] == [
        {
            "key": "FFmpegExtractAudio",
            "preferredcodec": "opus",
            "preferredquality": "64",
        }
    ]
    assert progress_events[-1] == 1.0

    # Pre-set cancel event aborts immediately
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(DownloadCancelledError):
        download_audio_for_transcription(
            "https://youtu.be/dQw4w9WgXcQ",
            dest_dir=tmp_path / "audio_cancel",
            cancel_event=cancel,
            ytdlp_factory=_factory,
        )

    # Missing output file raises DownloadError
    with pytest.raises(DownloadError):
        download_audio_for_transcription(
            "https://youtu.be/dQw4w9WgXcQ",
            dest_dir=tmp_path / "audio_empty",
            ytdlp_factory=lambda opts: _FakeAudioYDL(opts, write_file=False),
        )


# ---------------------------------------------------------------------------
# 4. GeminiGateway Files API upload, polling, schema, cleanup & text-only quota
# ---------------------------------------------------------------------------


def test_gateway_generate_text_audio_upload_polls_deletes_and_bills_text_quota_only(
    tmp_path: Path,
) -> None:
    audio_path = tmp_path / "sample.opus"
    audio_path.write_bytes(b"OggS" + b"\x00" * 256)

    canned_json = json.dumps(
        [
            {"start": 0.0, "duration": 4.0, "text": "Hello from Gemini audio."},
            {"start": 4.0, "duration": 5.0, "text": "Structured JSON works cleanly."},
        ]
    )
    fake_client = FakeGeminiClient(
        responses=[canned_json],
        file_processing_polls=2,
    )
    ledger = UsageLedger(persist=False)
    sleeps: list[float] = []
    gw = GeminiGateway(
        keys=["key-audio-1"],
        client_factory=lambda _k: fake_client,
        policy=RetryPolicy(max_attempts_per_slot=1, base_delay_s=0.0),
        ledger=ledger,
        sleep=sleeps.append,
    )

    tts_models = ("gemini-2.5-flash-preview-tts", "gemini-2.5-pro-preview-tts")
    tts_cap_before = gw.available_tts_capacity(tts_models, daily_limit=10)

    res = gw.generate_text(
        models=("gemini-3.5-flash-lite",),
        system_prompt="Transcribe audio.",
        user_prompt="Return JSON cues.",
        temperature=0.1,
        response_mime_type="application/json",
        response_schema=build_transcription_response_schema(),
        audio_file=audio_path,
    )

    assert res.value == canned_json
    assert len(fake_client.uploaded_files) == 1
    assert fake_client.uploaded_files[0]["file"] == str(audio_path)
    assert fake_client.uploaded_files[0]["config"].mime_type == "audio/ogg"
    assert len(fake_client.polled_files) == 2
    assert fake_client.deleted_files == [fake_client.uploaded_files[0]["name"]]
    assert len(fake_client.calls) == 1

    call_kwargs = fake_client.calls[0]
    assert isinstance(call_kwargs["contents"], list)
    assert len(call_kwargs["contents"]) == 2
    assert call_kwargs["contents"][0].name == fake_client.uploaded_files[0]["name"]
    assert call_kwargs["contents"][1] == "Return JSON cues."
    assert call_kwargs["config"].response_mime_type == "application/json"
    assert call_kwargs["config"].response_schema is not None

    # Costs text quota ONLY — zero TTS quota consumed!
    snap = ledger.snapshot()
    assert snap["by_kind"]["text"]["ok"] == 1
    assert snap["by_kind"]["tts"]["attempts"] == 0
    assert gw.available_tts_capacity(tts_models, daily_limit=10) == tts_cap_before


def test_gateway_generate_text_deletes_remote_file_even_when_generate_fails(
    tmp_path: Path,
) -> None:
    audio_path = tmp_path / "fail.opus"
    audio_path.write_bytes(b"OggS" + b"\x00" * 128)

    fake_client = FakeGeminiClient(
        responses=[RuntimeError("400 INVALID_ARGUMENT malformed request")]
    )
    gw = GeminiGateway(
        keys=["key-cleanup-1"],
        client_factory=lambda _k: fake_client,
        policy=RetryPolicy(max_attempts_per_slot=1, base_delay_s=0.0),
        ledger=UsageLedger(persist=False),
    )

    with pytest.raises(GatewayExhaustedError):
        gw.generate_text(
            models=("gemini-3.5-flash-lite",),
            system_prompt="sys",
            user_prompt="usr",
            audio_file=audio_path,
        )

    assert len(fake_client.uploaded_files) == 1
    assert fake_client.deleted_files == [fake_client.uploaded_files[0]["name"]]


# ---------------------------------------------------------------------------
# 5. ExportJobRunner end-to-end caption-less fallback, persistence, resume & errors
# ---------------------------------------------------------------------------


def test_export_job_captionless_fallback_end_to_end_and_resume_reuses_persisted_cues(
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "outputs"
    cache_root = out_dir / "_live_cache"
    canned_cues = [
        {
            "start": 0.0,
            "duration": 100.0,
            "text": "First segment discusses Docker containers and OCI images.",
        },
        {
            "start": 105.0,
            "duration": 100.0,
            "text": "Second segment explains Kubernetes scheduling and API gateways.",
        },
    ]
    canned_json = json.dumps(canned_cues)
    pcm = _pcm_bytes(0.4)

    def _router_response(kwargs: dict[str, Any]) -> Any:
        cfg = kwargs.get("config")
        modalities = getattr(cfg, "response_modalities", None) or []
        if "AUDIO" in modalities:
            return pcm
        if isinstance(kwargs.get("contents"), list):
            return canned_json
        return "شرح تقني سلس عن Docker و Kubernetes."

    fake_client = FakeGeminiClient(
        responses=[_router_response for _ in range(20)],
    )
    ledger = UsageLedger(persist=False)
    gw = GeminiGateway(
        keys=["key-capless-1"],
        client_factory=lambda _k: fake_client,
        policy=RetryPolicy(max_attempts_per_slot=1, base_delay_s=0.0),
        ledger=ledger,
    )

    audio_dl_calls = {"count": 0}
    created_audio_paths: list[Path] = []

    def _fake_download_audio(
        url: str,
        *,
        dest_dir: Path,
        max_bitrate_kbps: int = 64,
        cancel_event: Any = None,
    ) -> Path:
        assert max_bitrate_kbps <= 64
        audio_dl_calls["count"] += 1
        dest_dir.mkdir(parents=True, exist_ok=True)
        p = dest_dir / "transcript_audio.opus"
        p.write_bytes(b"OggS" + b"\x00" * 512)
        created_audio_paths.append(p)
        return p

    req = DownloadMergeRequest(
        url="https://youtu.be/dQw4w9WgXcQ",
        export_kind=ExportKind.AUDIO_DUBBED,
        output_format=OutputFormat.MP3,
        voice="Charon",
        output_dir=out_dir,
    )
    job_id = "capless00001"
    manifest = JobManifest(
        job_id=job_id,
        request=serialize_request(req),
        video_id="dQw4w9WgXcQ",
        stage=JobStage.QUEUED.value,
    )

    runner = ExportJobRunner(
        gateway=gw,
        cache_root=cache_root,
        transcript_api_cls=_DisabledCaptionsApi,
        download_audio_fn=_fake_download_audio,
        build_track_fn=_fake_build_track,
        export_audio_fn=_fake_export_audio,
        probe_media_fn=lambda _p: {"duration": 205.0},
        title_fn=lambda _v: "Captionless Tech Talk",
        auto_fit_duration=False,
    )
    done_mf = runner.run(
        manifest,
        on_progress=lambda _p, _m: None,
        cancel_event=threading.Event(),
    )

    assert done_mf.stage == JobStage.DONE.value, done_mf
    assert done_mf.segments_total == 2
    assert done_mf.segments_done == [0, 1]
    assert done_mf.output_path is not None and Path(done_mf.output_path).exists()
    assert audio_dl_calls["count"] == 1
    assert len(fake_client.uploaded_files) == 1
    assert fake_client.deleted_files == [fake_client.uploaded_files[0]["name"]]
    # Temp audio file and temp job directory cleaned up
    assert all(not p.exists() for p in created_audio_paths)
    assert not (out_dir / "_tmp" / job_id).exists()

    # Cues persisted in _jobs/<job_id>/cues.json
    cues_file = manifest_dir(out_dir, job_id) / "cues.json"
    assert cues_file.is_file()
    persisted = json.loads(cues_file.read_text(encoding="utf-8"))
    assert len(persisted) == 2

    # Quota accounting: 1 transcription + 2 translations = 3 text calls; exactly 2 TTS calls
    snap = ledger.snapshot()
    assert snap["by_kind"]["text"]["ok"] == 3
    assert snap["by_kind"]["tts"]["ok"] == 2

    # Re-running the same job_id reuses persisted cues.json with ZERO extra audio download/upload
    manifest_resume = JobManifest(
        job_id=job_id,
        request=serialize_request(req),
        video_id="dQw4w9WgXcQ",
        stage=JobStage.QUEUED.value,
    )
    resumed_mf = runner.run(
        manifest_resume,
        on_progress=lambda _p, _m: None,
        cancel_event=threading.Event(),
    )
    assert resumed_mf.stage == JobStage.DONE.value
    assert audio_dl_calls["count"] == 1
    assert len(fake_client.uploaded_files) == 1


@pytest.mark.parametrize(
    "bad_transcription_text",
    [
        "this is not valid json at all {{{",
        json.dumps(
            [
                {"start": 25.0, "duration": 5.0, "text": "Out of order first"},
                {"start": 10.0, "duration": 5.0, "text": "Backwards timestamp"},
            ]
        ),
    ],
)
def test_export_job_captionless_invalid_json_or_non_monotonic_fails_cleanly(
    tmp_path: Path, bad_transcription_text: str
) -> None:
    out_dir = tmp_path / "bad_capless"
    fake_client = FakeGeminiClient(responses=[bad_transcription_text])
    gw = GeminiGateway(
        keys=["key-badjson-1"],
        client_factory=lambda _k: fake_client,
        policy=RetryPolicy(max_attempts_per_slot=1, base_delay_s=0.0),
        ledger=UsageLedger(persist=False),
    )

    audio_paths: list[Path] = []

    def _fake_download_audio(
        url: str,
        *,
        dest_dir: Path,
        max_bitrate_kbps: int = 64,
        cancel_event: Any = None,
    ) -> Path:
        dest_dir.mkdir(parents=True, exist_ok=True)
        p = dest_dir / "transcript_audio.opus"
        p.write_bytes(b"OggS" + b"\x00" * 128)
        audio_paths.append(p)
        return p

    req = DownloadMergeRequest(
        url="https://youtu.be/dQw4w9WgXcQ",
        export_kind=ExportKind.AUDIO_DUBBED,
        output_format=OutputFormat.MP3,
        voice="Charon",
        output_dir=out_dir,
    )
    job_id = "badcap00001"
    manifest = JobManifest(
        job_id=job_id,
        request=serialize_request(req),
        video_id="dQw4w9WgXcQ",
        stage=JobStage.QUEUED.value,
    )
    runner = ExportJobRunner(
        gateway=gw,
        cache_root=out_dir / "_live_cache",
        transcript_api_cls=_NoEnglishCaptionsApi,
        download_audio_fn=_fake_download_audio,
        build_track_fn=_fake_build_track,
        export_audio_fn=_fake_export_audio,
        title_fn=lambda _v: "Invalid JSON Test",
        auto_fit_duration=False,
    )
    result = runner.run(
        manifest,
        on_progress=lambda _p, _m: None,
        cancel_event=threading.Event(),
    )

    assert result.stage == JobStage.ERROR.value
    assert result.error is not None
    # Remote file AND local temp audio cleaned up; no invalid cues.json persisted
    assert len(fake_client.uploaded_files) == 1
    assert fake_client.deleted_files == [fake_client.uploaded_files[0]["name"]]
    assert all(not p.exists() for p in audio_paths)
    assert not (out_dir / "_tmp" / job_id).exists()
    assert not (manifest_dir(out_dir, job_id) / "cues.json").exists()


def test_export_job_unavailable_video_does_not_trigger_captionless_fallback(
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "unavail_out"
    audio_dl_called = {"n": 0}

    def _never_called_download_audio(*_args: Any, **_kwargs: Any) -> Path:
        audio_dl_called["n"] += 1
        raise AssertionError("Audio fallback must not run for unavailable video errors")

    gw = GeminiGateway(
        keys=["key-unavail-1"],
        client_factory=lambda _k: FakeGeminiClient(),
        policy=RetryPolicy(max_attempts_per_slot=1, base_delay_s=0.0),
        ledger=UsageLedger(persist=False),
    )
    req = DownloadMergeRequest(
        url="https://youtu.be/dQw4w9WgXcQ",
        export_kind=ExportKind.AUDIO_DUBBED,
        output_format=OutputFormat.MP3,
        output_dir=out_dir,
    )
    manifest = JobManifest(
        job_id="unavail00001",
        request=serialize_request(req),
        video_id="dQw4w9WgXcQ",
        stage=JobStage.QUEUED.value,
    )
    runner = ExportJobRunner(
        gateway=gw,
        cache_root=out_dir / "_live_cache",
        transcript_api_cls=_UnavailableVideoApi,
        download_audio_fn=_never_called_download_audio,
        title_fn=lambda _v: "Unavailable Video",
    )
    res = runner.run(
        manifest,
        on_progress=lambda _p, _m: None,
        cancel_event=threading.Event(),
    )
    assert res.stage == JobStage.ERROR.value
    assert audio_dl_called["n"] == 0


def test_download_job_manager_start_job_handles_captionless_video_end_to_end(
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "mgr_capless"
    canned_json = json.dumps(
        [{"start": 0.0, "duration": 20.0, "text": "Building AI agents with Python and FastAPI."}]
    )
    pcm = _pcm_bytes(0.4)

    def _respond(kwargs: dict[str, Any]) -> Any:
        cfg = kwargs.get("config")
        modalities = getattr(cfg, "response_modalities", None) or []
        if "AUDIO" in modalities:
            return pcm
        if isinstance(kwargs.get("contents"), list):
            return canned_json
        return "بناء AI Agents باستخدام Python و FastAPI."

    fake_client = FakeGeminiClient(responses=[_respond for _ in range(10)])
    gw = GeminiGateway(
        keys=["key-mgr-1"],
        client_factory=lambda _k: fake_client,
        policy=RetryPolicy(max_attempts_per_slot=1, base_delay_s=0.0),
        ledger=UsageLedger(persist=False),
    )

    def _fake_audio(
        url: str,
        *,
        dest_dir: Path,
        max_bitrate_kbps: int = 64,
        cancel_event: Any = None,
    ) -> Path:
        dest_dir.mkdir(parents=True, exist_ok=True)
        p = dest_dir / "transcript_audio.opus"
        p.write_bytes(b"OggS" + b"\x00" * 256)
        return p

    mgr = DownloadJobManager(
        gateway=gw,
        cache_root=out_dir / "_live_cache",
        output_dir=out_dir,
        transcript_api_cls=_DisabledCaptionsApi,
        download_audio_fn=_fake_audio,
        build_track_fn=_fake_build_track,
        export_audio_fn=_fake_export_audio,
        probe_media_fn=lambda _p: {"duration": 20.0},
        title_fn=lambda _v: "Manager Captionless",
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
        started = mgr.start_job(req)
        assert "Gemini" in started["message"]
        job_id = started["job_id"]

        deadline = time.time() + 10.0
        final = started
        while time.time() < deadline:
            snap = mgr.get_job(job_id)
            assert snap is not None
            final = snap
            if snap["stage"] in (JobStage.DONE.value, JobStage.ERROR.value):
                break
            time.sleep(0.05)

        assert final["stage"] == JobStage.DONE.value, final
        assert Path(final["output_path"]).exists()
    finally:
        mgr.close_all()


def test_gateway_audio_upload_rotates_keys_on_rate_limit_and_cleans_up_both_slots(
    tmp_path: Path,
) -> None:
    audio_path = tmp_path / "rotate.opus"
    audio_path.write_bytes(b"OggS" + b"\x00" * 128)

    canned_json = json.dumps([{"start": 0.0, "duration": 3.0, "text": "Rotated key succeeded."}])
    client_1 = FakeGeminiClient(responses=[RuntimeError("429 RESOURCE_EXHAUSTED rate limit")])
    client_2 = FakeGeminiClient(responses=[canned_json])
    clients_by_key = {"key-rot-1": client_1, "key-rot-2": client_2}

    gw = GeminiGateway(
        keys=["key-rot-1", "key-rot-2"],
        client_factory=lambda k: clients_by_key[k],
        policy=RetryPolicy(max_attempts_per_slot=1, base_delay_s=0.0),
        ledger=UsageLedger(persist=False),
    )
    res = gw.generate_text(
        models=("gemini-3.5-flash-lite",),
        system_prompt="sys",
        user_prompt="usr",
        response_mime_type="application/json",
        response_schema=build_transcription_response_schema(),
        audio_file=audio_path,
    )
    assert res.value == canned_json
    assert len(client_1.uploaded_files) == 1
    assert client_1.deleted_files == [client_1.uploaded_files[0]["name"]]
    assert len(client_2.uploaded_files) == 1
    assert client_2.deleted_files == [client_2.uploaded_files[0]["name"]]


def test_export_job_captionless_cancel_during_audio_download_cleans_up(
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "cancel_capless"
    cancel_ev = threading.Event()

    def _cancelling_audio_dl(
        url: str,
        *,
        dest_dir: Path,
        max_bitrate_kbps: int = 64,
        cancel_event: threading.Event | None = None,
    ) -> Path:
        dest_dir.mkdir(parents=True, exist_ok=True)
        (dest_dir / "partial.part").write_bytes(b"partial")
        cancel_ev.set()
        raise DownloadCancelledError("User cancelled during audio download")

    gw = GeminiGateway(
        keys=["key-cancel-cap-1"],
        client_factory=lambda _k: FakeGeminiClient(),
        policy=RetryPolicy(max_attempts_per_slot=1, base_delay_s=0.0),
        ledger=UsageLedger(persist=False),
    )
    req = DownloadMergeRequest(
        url="https://youtu.be/dQw4w9WgXcQ",
        export_kind=ExportKind.AUDIO_DUBBED,
        output_format=OutputFormat.MP3,
        output_dir=out_dir,
    )
    job_id = "capcancel01"
    manifest = JobManifest(
        job_id=job_id,
        request=serialize_request(req),
        video_id="dQw4w9WgXcQ",
        stage=JobStage.QUEUED.value,
    )
    runner = ExportJobRunner(
        gateway=gw,
        cache_root=out_dir / "_live_cache",
        transcript_api_cls=_DisabledCaptionsApi,
        download_audio_fn=_cancelling_audio_dl,
        title_fn=lambda _v: "Cancel Captionless",
    )
    res = runner.run(
        manifest,
        on_progress=lambda _p, _m: None,
        cancel_event=cancel_ev,
    )
    assert res.stage == JobStage.CANCELLED.value
    assert not (out_dir / "_tmp" / job_id).exists()
    assert not (manifest_dir(out_dir, job_id) / "cues.json").exists()
