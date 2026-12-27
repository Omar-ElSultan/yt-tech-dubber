"""Unit tests for yt-dlp probing and multi-quality downloading."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest

from src.media.downloader import (
    DownloadCancelledError,
    DownloadError,
    _build_format_sort,
    _score_video_format,
    build_format_selector,
    download_source_video,
    probe_video_formats,
)
from src.domain.models import OutputFormat


class _FakeYDL:
    def __init__(self, opts: dict[str, Any], info: dict[str, Any], *, write_file: bool = False) -> None:
        self.opts = opts
        self._info = info
        self._write_file = write_file

    def __enter__(self) -> _FakeYDL:
        return self

    def __exit__(self, *_args: Any) -> bool:
        return False

    def extract_info(self, url: str, download: bool = False) -> dict[str, Any]:
        assert "youtube.com/watch?v=" in url
        if download:
            hooks = self.opts.get("progress_hooks") or []
            for hook in hooks:
                hook({"status": "downloading", "downloaded_bytes": 500, "total_bytes": 1000, "speed": 250000, "eta": 2})
                hook({"status": "finished"})
            if self._write_file:
                target = Path(str(self.opts["outtmpl"]).replace("%(ext)s", "mp4"))
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 1024)
                return {**self._info, "filepath": str(target)}
        return self._info


def _sample_info() -> dict[str, Any]:
    return {
        "title": "Deep Dive into MCP",
        "uploader": "Tech Channel",
        "duration": 120,
        "thumbnail": "https://i.ytimg.com/vi/dQw4w9WgXcQ/hqdefault.jpg",
        "subtitles": {"en-US": [{"ext": "vtt"}]},
        "automatic_captions": {},
        "formats": [
            {"height": 2160, "fps": 60, "ext": "webm", "vcodec": "vp9", "acodec": "none", "tbr": 12000},
            {"height": 1080, "fps": 30, "ext": "mp4", "vcodec": "avc1", "acodec": "none", "filesize": 18_000_000},
            {"height": 1080, "fps": 30, "ext": "webm", "vcodec": "vp9", "acodec": "none", "tbr": 2200},
            {"height": 720, "fps": 30, "ext": "mp4", "vcodec": "avc1", "acodec": "mp4a.40.2", "filesize": 10_000_000},
            {"height": 360, "fps": 30, "ext": "mp4", "vcodec": "avc1", "acodec": "none", "filesize": 4_000_000},
            {"height": None, "ext": "m4a", "vcodec": "none", "acodec": "mp4a.40.2", "abr": 128, "filesize": 2_000_000},
        ],
    }


def test_build_format_selector_never_downgrades_by_ext() -> None:
    mp4_sel = build_format_selector(2160, OutputFormat.MP4)
    mp4_video_only = build_format_selector(1080, OutputFormat.MP4, audio_needed=False)
    webm_sel = build_format_selector(1440, OutputFormat.WEBM)
    mkv_sel = build_format_selector(1080, OutputFormat.MKV)

    # Height cap must not be constrained by [ext=...] so 4K/2K WebM streams aren't downgraded to 1080p MP4
    assert "height<=2160" in mp4_sel and "[ext=" not in mp4_sel
    assert "+bestaudio" in mp4_sel
    assert "height<=1080" in mp4_video_only and "+bestaudio" not in mp4_video_only
    assert "height<=1440" in webm_sel and "[ext=" not in webm_sel
    assert "height<=1080" in mkv_sel

    mp4_sort = _build_format_sort(2160, OutputFormat.MP4)
    assert mp4_sort[0] == "res:2160"
    assert "ext:mp4:m4a" in mp4_sort
    assert "vcodec:h264" in mp4_sort
    assert mp4_sort.index("vcodec:h264") < mp4_sort.index("fps")
    assert "ext:webm:opus" in _build_format_sort(1440, OutputFormat.WEBM)


def test_download_source_video_passes_parallel_fragment_options(tmp_path: Path) -> None:
    captured_opts: dict[str, Any] = {}

    def _capture_ydl(opts: dict[str, Any]) -> _FakeYDL:
        captured_opts.update(opts)
        return _FakeYDL(opts, _sample_info(), write_file=True)

    download_source_video(
        "https://youtu.be/dQw4w9WgXcQ",
        quality_height=1080,
        output_format=OutputFormat.MP4,
        dest_dir=tmp_path / "dl_fast",
        audio_needed=False,
        ytdlp_factory=_capture_ydl,
    )
    assert captured_opts["concurrent_fragment_downloads"] == 8
    assert captured_opts["http_chunk_size"] == 10 * 1024 * 1024
    assert "+bestaudio" not in captured_opts["format"]


def test_score_video_format_ranks_60fps_above_30fps_mp4() -> None:
    webm_60 = {"ext": "webm", "fps": 60, "tbr": 4000, "acodec": "none"}
    mp4_30 = {"ext": "mp4", "fps": 30, "tbr": 4500, "acodec": "none"}
    assert _score_video_format(webm_60) > _score_video_format(mp4_30)


def test_download_progress_is_monotonic_across_video_and_audio_streams(tmp_path: Path) -> None:
    events: list[float] = []

    class _DualStreamYDL(_FakeYDL):
        def extract_info(self, url: str, download: bool = False) -> dict[str, Any]:
            hooks = self.opts.get("progress_hooks") or []
            for hook in hooks:
                hook({"status": "downloading", "downloaded_bytes": 500, "total_bytes": 1000})
                hook({"status": "downloading", "downloaded_bytes": 1000, "total_bytes": 1000})
                hook({"status": "finished"})
                # Second stream (audio) starts from 0 bytes — progress must NOT jump backwards!
                hook({"status": "downloading", "downloaded_bytes": 100, "total_bytes": 1000})
                hook({"status": "downloading", "downloaded_bytes": 1000, "total_bytes": 1000})
                hook({"status": "finished"})
            target = Path(str(self.opts["outtmpl"]).replace("%(ext)s", "mp4"))
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 512)
            return {**self._info, "filepath": str(target)}

    download_source_video(
        "https://youtu.be/dQw4w9WgXcQ",
        quality_height=2160,
        output_format=OutputFormat.MP4,
        dest_dir=tmp_path / "dl_dual",
        on_progress=lambda frac, _msg: events.append(frac),
        ytdlp_factory=lambda opts: _DualStreamYDL(opts, _sample_info(), write_file=True),
    )
    assert events
    assert events == sorted(events)
    assert events[-1] == 1.0


def test_download_source_video_cancels_mid_download_hook(tmp_path: Path) -> None:
    cancel = threading.Event()

    class _MidCancelYDL(_FakeYDL):
        def extract_info(self, url: str, download: bool = False) -> dict[str, Any]:
            hooks = self.opts.get("progress_hooks") or []
            cancel.set()
            for hook in hooks:
                hook({"status": "downloading", "downloaded_bytes": 100, "total_bytes": 1000})
            return self._info

    with pytest.raises(DownloadCancelledError):
        download_source_video(
            "https://youtu.be/dQw4w9WgXcQ",
            quality_height=720,
            output_format=OutputFormat.MP4,
            dest_dir=tmp_path / "dl_mid",
            cancel_event=cancel,
            ytdlp_factory=lambda opts: _MidCancelYDL(opts, _sample_info()),
        )


def test_probe_video_formats_dedupes_sorts_and_detects_captions() -> None:
    info = probe_video_formats(
        "https://youtu.be/dQw4w9WgXcQ",
        ytdlp_factory=lambda opts: _FakeYDL(opts, _sample_info()),
    )
    assert info.video_id == "dQw4w9WgXcQ"
    assert info.title == "Deep Dive into MCP"
    assert info.channel == "Tech Channel"
    assert info.has_english_captions is True

    heights = [q.height for q in info.qualities]
    assert heights == [2160, 1080, 720, 360]
    assert "4K" in info.qualities[0].label
    assert "60fps" in info.qualities[0].label
    # 1080p prefers mp4 over webm and adds best audio size
    q1080 = info.qualities[1]
    assert q1080.ext == "mp4"
    assert q1080.filesize_approx == 20_000_000
    # 720p has embedded audio, does not double-count audio size
    q720 = info.qualities[2]
    assert q720.filesize_approx == 10_000_000


def test_probe_video_formats_rejects_invalid_url() -> None:
    with pytest.raises(ValueError):
        probe_video_formats("https://example.com/not-youtube")


def test_download_source_video_reports_progress_and_returns_file(tmp_path: Path) -> None:
    events: list[tuple[float, str]] = []
    out_file = download_source_video(
        "https://youtu.be/dQw4w9WgXcQ",
        quality_height=1080,
        output_format=OutputFormat.MP4,
        dest_dir=tmp_path / "dl",
        on_progress=lambda frac, msg: events.append((frac, msg)),
        ytdlp_factory=lambda opts: _FakeYDL(opts, _sample_info(), write_file=True),
    )
    assert out_file.exists()
    assert out_file.stat().st_size > 100
    assert any(0.4 <= frac <= 0.6 for frac, _ in events)
    assert events[-1][0] == 1.0


def test_download_source_video_honors_cancel_event(tmp_path: Path) -> None:
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(DownloadCancelledError):
        download_source_video(
            "https://youtu.be/dQw4w9WgXcQ",
            quality_height=720,
            output_format=OutputFormat.MP4,
            dest_dir=tmp_path / "dl_cancel",
            cancel_event=cancel,
            ytdlp_factory=lambda opts: _FakeYDL(opts, _sample_info(), write_file=True),
        )


def test_download_source_video_raises_when_file_missing(tmp_path: Path) -> None:
    with pytest.raises(DownloadError):
        download_source_video(
            "https://youtu.be/dQw4w9WgXcQ",
            quality_height=720,
            output_format=OutputFormat.MP4,
            dest_dir=tmp_path / "dl_empty",
            ytdlp_factory=lambda opts: _FakeYDL(opts, _sample_info(), write_file=False),
        )
