"""Behavior tests for the thin-client CLI (cli.py) backed by DownloadJobManager."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from cli import main as cli_main
from cli import parse_request
from src.domain.models import ArabicStyle, DownloadMergeRequest, ExportKind, OutputFormat, ProviderName


class _FakeJobManager:
    """Deterministic DownloadJobManager stub returning scripted job snapshots."""

    def __init__(
        self,
        snapshots: list[dict[str, Any]] | None = None,
        *,
        start_error: Exception | None = None,
        interrupt_on_poll: int | None = None,
    ) -> None:
        self._snapshots = list(snapshots or [])
        self._start_error = start_error
        self._interrupt_on_poll = interrupt_on_poll
        self.started_requests: list[DownloadMergeRequest] = []
        self.cancelled_jobs: list[str] = []
        self._poll_count = 0

    def start_job(self, request: DownloadMergeRequest) -> dict[str, Any]:
        self.started_requests.append(request)
        if self._start_error is not None:
            raise self._start_error
        return {"job_id": "job-test-01", "stage": "queued", "progress": 0.0, "message": "Queued"}

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        self._poll_count += 1
        if self._interrupt_on_poll is not None and self._poll_count >= self._interrupt_on_poll:
            raise KeyboardInterrupt()
        if not self._snapshots:
            return None
        if len(self._snapshots) == 1:
            return self._snapshots[0]
        return self._snapshots.pop(0)

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        self.cancelled_jobs.append(job_id)
        return {"job_id": job_id, "stage": "cancelled", "progress": 0.0, "message": "Cancelled"}


def test_cli_parse_request_maps_audio_and_video_formats_and_normalizes_rate() -> None:
    audio_req = parse_request(
        [
            "https://youtu.be/dQw4w9WgXcQ",
            "--dialect",
            "msa",
            "--voice",
            "Kore",
            "--rate",
            "10%",
        ]
    )
    assert audio_req.provider == ProviderName.GEMINI
    assert audio_req.export_kind == ExportKind.AUDIO_DUBBED
    assert audio_req.output_format == OutputFormat.MP3
    assert audio_req.style == ArabicStyle.MSA
    assert audio_req.voice == "Kore"
    assert audio_req.rate == "+10%"

    video_req = parse_request(
        [
            "https://youtu.be/dQw4w9WgXcQ",
            "--format",
            "mp4",
            "--output-dir",
            "custom_out",
        ]
    )
    assert video_req.export_kind == ExportKind.VIDEO_DUBBED
    assert video_req.output_format == OutputFormat.MP4
    assert video_req.output_dir == Path("custom_out")


def test_cli_main_polls_job_until_done_and_exits_zero(tmp_path: Path, capsys) -> None:
    fake_mgr = _FakeJobManager(
        snapshots=[
            {"job_id": "job-test-01", "stage": "dubbing", "progress": 0.5, "message": "Dubbing 1/2"},
            {
                "job_id": "job-test-01",
                "stage": "done",
                "progress": 1.0,
                "message": "Done",
                "title": "Prompt RAG",
                "video_id": "dQw4w9WgXcQ",
                "output_path": str(tmp_path / "Prompt_RAG_dQw4w9WgXcQ_ar.mp3"),
                "script_path": str(tmp_path / "Prompt_RAG_dQw4w9WgXcQ_ar.txt"),
            },
        ]
    )
    code = cli_main(
        ["https://youtu.be/dQw4w9WgXcQ", "--output-dir", str(tmp_path)],
        job_manager=fake_mgr,  # type: ignore[arg-type]
        poll_interval=0.0,
    )
    captured = capsys.readouterr()

    assert code == 0
    assert len(fake_mgr.started_requests) == 1
    assert fake_mgr.started_requests[0].export_kind == ExportKind.AUDIO_DUBBED
    assert "dubbing 50% Dubbing 1/2" in captured.out
    assert "done 100% Done" in captured.out
    assert "Prompt RAG" in captured.out


def test_cli_main_returns_one_on_job_error_or_start_failure(capsys) -> None:
    err_mgr = _FakeJobManager(
        snapshots=[
            {
                "job_id": "job-test-01",
                "stage": "error",
                "progress": 0.4,
                "message": "Failed",
                "error": "Quota exhausted",
            }
        ]
    )
    code = cli_main(
        ["https://youtu.be/dQw4w9WgXcQ"],
        job_manager=err_mgr,  # type: ignore[arg-type]
        poll_interval=0.0,
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "Quota exhausted" in captured.err

    bad_start_mgr = _FakeJobManager(start_error=ValueError("Unsupported URL host"))
    assert (
        cli_main(
            ["https://vimeo.com/12345"],
            job_manager=bad_start_mgr,  # type: ignore[arg-type]
            poll_interval=0.0,
        )
        == 1
    )


def test_cli_main_returns_two_on_invalid_rate() -> None:
    assert cli_main(["https://youtu.be/dQw4w9WgXcQ", "--rate", "+99%"]) == 2


def test_cli_main_cancels_job_and_exits_130_on_keyboard_interrupt() -> None:
    fake_mgr = _FakeJobManager(
        snapshots=[
            {"job_id": "job-test-01", "stage": "dubbing", "progress": 0.2, "message": "Working"},
        ],
        interrupt_on_poll=2,
    )
    code = cli_main(
        ["https://youtu.be/dQw4w9WgXcQ"],
        job_manager=fake_mgr,  # type: ignore[arg-type]
        poll_interval=0.0,
    )
    assert code == 130
    assert fake_mgr.cancelled_jobs == ["job-test-01"]
