"""Tests for runtime dependency detection, zip-slip-safe FFmpeg install, and v2.1 APIs."""

from __future__ import annotations

import os
import threading
import time
import zipfile
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

import live_server
from src.infra import dependencies as deps
from src.infra.dependencies import DependencyManager, ToolStatus


def _make_fake_ffmpeg_zip(zip_path: Path, *, include_zipslip: bool = False) -> Path:
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("ffmpeg-7.1/bin/ffmpeg.exe", b"MZ" + b"\x00" * 4096)
        zf.writestr("ffmpeg-7.1/bin/ffprobe.exe", b"MZ" + b"\x00" * 4096)
        zf.writestr("ffmpeg-7.1/README.txt", b"readme")
        if include_zipslip:
            zf.writestr("../../evil.exe", b"MZevil")
    return zip_path


def test_parse_ffmpeg_version_line() -> None:
    assert deps._parse_ffmpeg_version_line("ffmpeg version 9.1-full_build Copyright") == "9.1-full_build"
    assert deps._parse_ffmpeg_version_line("ffprobe version 7.1-essentials") == "7.1-essentials"
    assert deps._parse_ffmpeg_version_line("") == ""


def test_scan_dependencies_reports_missing_ffmpeg_when_isolated_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty_bin = tmp_path / "empty_bin"
    empty_bin.mkdir()
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(
        deps,
        "detect_webview2",
        lambda: ToolStatus("webview2", "Edge WebView2", True, True, "130.0", "", "system", True),
    )

    report = deps.scan_dependencies(managed_bin_dir=empty_bin)
    assert report["all_ready"] is False
    assert "ffmpeg" in report["missing_ids"]
    assert "ffprobe" in report["missing_ids"]
    assert "webview2" not in report["missing_ids"]


def test_extract_ffmpeg_binaries_is_zip_slip_immune(tmp_path: Path) -> None:
    archive = _make_fake_ffmpeg_zip(tmp_path / "ff.zip", include_zipslip=True)
    bin_dir = tmp_path / "managed_bin"
    ffmpeg_exe, ffprobe_exe = deps._extract_ffmpeg_binaries(
        archive, bin_dir, verify_binaries=False
    )
    assert ffmpeg_exe == bin_dir / "ffmpeg.exe"
    assert ffprobe_exe == bin_dir / "ffprobe.exe"
    assert ffmpeg_exe.exists() and ffprobe_exe.exists()
    # Ensure zip-slip entry was NOT written outside or inside bin_dir
    assert not (tmp_path / "evil.exe").exists()
    assert not (bin_dir / "evil.exe").exists()
    assert not (bin_dir / "README.txt").exists()


def test_install_ffmpeg_suite_falls_back_across_mirrors_and_updates_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bin_dir = tmp_path / "managed_bin"
    monkeypatch.setattr(deps._paths, "get_managed_bin_dir", lambda: bin_dir)
    monkeypatch.setenv("PATH", r"C:\Windows\System32")

    calls: list[str] = []

    def _fake_downloader(url: str, dest: Path, *, on_progress: Any, cancel_event: Any) -> Path:
        calls.append(url)
        if "mirror1" in url:
            raise deps.DependencyInstallError("mirror1 timeout")
        on_progress(1.0, "done")
        return _make_fake_ffmpeg_zip(dest)

    deps.install_ffmpeg_suite(
        bin_dir,
        mirrors=("https://mirror1.invalid/ff.zip", "https://mirror2.invalid/ff.zip"),
        downloader=_fake_downloader,
        verify_binaries=False,
    )
    assert len(calls) == 2
    assert (bin_dir / "ffmpeg.exe").exists()
    assert (bin_dir / "ffprobe.exe").exists()
    assert str(bin_dir.resolve()) in os.environ["PATH"]


def test_dependency_manager_runs_background_install_and_api_enforces_origin(tmp_path: Path) -> None:
    state = {"ready": False}

    def _fake_scan(*, managed_bin_dir: Path | None = None) -> dict[str, Any]:
        missing = [] if state["ready"] else ["ffmpeg", "ffprobe"]
        return {
            "all_ready": state["ready"],
            "missing_ids": missing,
            "tools": [
                {"id": "ffmpeg", "name": "FFmpeg", "required": True, "installed": state["ready"], "version": "9.1" if state["ready"] else "", "path": "", "source": "managed" if state["ready"] else "missing", "auto_installable": True, "note": ""},
                {"id": "ffprobe", "name": "FFprobe", "required": True, "installed": state["ready"], "version": "9.1" if state["ready"] else "", "path": "", "source": "managed" if state["ready"] else "missing", "auto_installable": True, "note": ""},
            ],
            "managed_bin_dir": str(tmp_path / "bin"),
        }

    def _fake_ffmpeg_install(bin_dir: Path, *, on_progress: Any, cancel_event: threading.Event) -> tuple[Path, Path]:
        on_progress("downloading", 0.5, "downloading test")
        time.sleep(0.05)
        state["ready"] = True
        return bin_dir / "ffmpeg.exe", bin_dir / "ffprobe.exe"

    dep_mgr = DependencyManager(
        managed_bin_dir=tmp_path / "bin",
        scan_fn=_fake_scan,
        ffmpeg_installer=_fake_ffmpeg_install,
    )
    app = live_server.create_live_app(dependency_manager=dep_mgr, output_dir=tmp_path / "out")

    with TestClient(app) as client:
        # Cross-origin blocked (403)
        yt = {"Origin": "https://www.youtube.com"}
        assert client.get("/api/system/dependencies", headers=yt).status_code == 403
        assert client.post("/api/system/dependencies/install", headers=yt).status_code == 403
        assert client.post("/api/system/open-extension-folder", headers=yt).status_code == 403

        # Rebranded v2.1 health endpoint
        health = client.get("/api/health").json()
        assert health["name"] == "Omar ElSultan dubber"
        assert health["version"] == "2.2.0"
        assert health["all_deps_ready"] is False

        # Trigger auto-install and poll until complete
        started = client.post("/api/system/dependencies/install")
        assert started.status_code == 200
        deadline = time.time() + 5.0
        snap: dict[str, Any] = {}
        while time.time() < deadline:
            snap = client.get("/api/system/dependencies").json()
            if not snap["install"]["running"]:
                break
            time.sleep(0.05)
        assert snap["install"]["stage"] == "done"
        assert snap["all_ready"] is True
        assert client.get("/api/health").json()["all_deps_ready"] is True
