"""Tests for frozen-safe path discovery, bundled binary setup, and /api/system/keys."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

import live_server
from src.infra import paths


def test_configure_bundled_binaries_prepends_bin_without_duplicating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app_dir = tmp_path / "app"
    bin_dir = app_dir / "bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "ffmpeg.exe").write_bytes(b"stub")

    monkeypatch.setattr(paths, "get_app_dir", lambda: app_dir)
    monkeypatch.setattr(paths, "get_bundle_dir", lambda: app_dir)
    monkeypatch.setattr(paths, "get_env_file_path", lambda: app_dir / ".env")
    monkeypatch.setenv("PATH", r"C:\Windows\System32")

    added_first = paths.configure_bundled_binaries()
    assert added_first == [bin_dir.resolve()]
    parts_first = os.environ["PATH"].split(os.pathsep)
    assert parts_first[0] == str(bin_dir.resolve())

    # Calling twice must not duplicate bin/ on PATH
    paths.configure_bundled_binaries()
    parts_second = os.environ["PATH"].split(os.pathsep)
    assert parts_second.count(str(bin_dir.resolve())) == 1


def test_get_user_data_dir_falls_back_to_localappdata_when_frozen_dir_readonly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ro_dir = tmp_path / "program_files_app"
    ro_dir.mkdir()
    local_app = tmp_path / "localappdata"
    local_app.mkdir()

    monkeypatch.setattr(paths, "is_frozen", lambda: True)
    monkeypatch.setattr(paths, "get_app_dir", lambda: ro_dir)
    monkeypatch.setattr(paths, "_is_dir_writable", lambda _p: False)
    monkeypatch.setenv("LOCALAPPDATA", str(local_app))

    chosen = paths.get_user_data_dir()
    assert chosen == local_app / paths.APP_FOLDER_NAME
    assert chosen.exists()


def test_system_keys_endpoints_mask_secrets_persist_env_and_enforce_origin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("# unrelated comment\nCUSTOM_KEEP=1\n", encoding="utf-8")
    monkeypatch.setattr(paths, "get_env_file_path", lambda: env_file)
    monkeypatch.setattr(live_server, "get_env_file_path", lambda: env_file)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY_2", raising=False)

    app = live_server.create_live_app(output_dir=tmp_path / "out")
    with TestClient(app) as client:
        # Cross-origin blocked (403)
        yt_origin = {"Origin": "https://www.youtube.com"}
        assert client.get("/api/system/keys", headers=yt_origin).status_code == 403
        assert (
            client.post("/api/system/keys", json={"values": {"GEMINI_API_KEY": "abc"}}, headers=yt_origin).status_code
            == 403
        )

        # Reject arbitrary env var name
        bad = client.post("/api/system/keys", json={"values": {"PATH": "hack"}})
        assert bad.status_code == 400

        # Save a secret key -> persisted to .env, reflected in os.environ & health, NEVER returned raw
        secret = "AQ.FAKE_TEST_SECRET_VALUE_9876"
        saved = client.post("/api/system/keys", json={"values": {"GEMINI_API_KEY": secret}})
        assert saved.status_code == 200
        body: dict[str, Any] = saved.json()
        assert secret not in saved.text
        assert body["keys"]["GEMINI_API_KEY"]["configured"] is True
        assert body["keys"]["GEMINI_API_KEY"]["masked"] == "AQ.F...876"
        assert "gemini" in body["configured_providers"]

        env_text = env_file.read_text(encoding="utf-8")
        assert secret not in env_text
        assert ("GEMINI_API_KEY=enc:dpapi:" in env_text) or ("GEMINI_API_KEY=enc:fernet:" in env_text)
        assert body["keys"]["GEMINI_API_KEY"]["encrypted"] is True
        assert body["encryption_backend"]
        assert os.environ["GEMINI_API_KEY"] == secret
        assert "CUSTOM_KEEP=1" in env_text
        assert "# unrelated comment" in env_text

        # GET /api/system/keys also masks secret
        fetched = client.get("/api/system/keys")
        assert fetched.status_code == 200
        assert secret not in fetched.text
        assert fetched.json()["keys"]["GEMINI_API_KEY"]["configured"] is True

        # Clearing removes key from .env and os.environ
        cleared = client.post("/api/system/keys", json={"clear": ["GEMINI_API_KEY"]})
        assert cleared.status_code == 200
        assert cleared.json()["keys"]["GEMINI_API_KEY"]["configured"] is False
        assert "GEMINI_API_KEY=" not in env_file.read_text(encoding="utf-8")
        assert "GEMINI_API_KEY" not in os.environ
        assert "CUSTOM_KEEP=1" in env_file.read_text(encoding="utf-8")
