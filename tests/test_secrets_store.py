"""Unit tests for at-rest Google AI Studio API key encryption (Windows DPAPI & Fernet)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from src.infra.secrets_store import (
    DPAPI_PREFIX,
    FERNET_PREFIX,
    decrypt_secret,
    encrypt_secret,
    get_gemini_api_keys,
    is_encrypted_value,
    load_app_env,
    read_env_encryption_map,
    update_encrypted_env_file,
)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows DPAPI test")
def test_dpapi_encrypt_decrypt_round_trip() -> None:
    secret = "AQ.Ab8RN6TestSecretValue_1234567890"
    enc = encrypt_secret(secret)
    assert enc.startswith(DPAPI_PREFIX)
    assert secret not in enc
    assert is_encrypted_value(enc) is True
    assert decrypt_secret(enc) == secret
    assert encrypt_secret(enc) == enc


def test_fernet_encrypt_decrypt_round_trip(tmp_path: Path) -> None:
    secret = "AIzaSyFernetTestSecret1234567890"
    enc = encrypt_secret(secret, key_dir=tmp_path, force_fernet=True)
    assert enc.startswith(FERNET_PREFIX)
    assert secret not in enc
    assert is_encrypted_value(enc) is True
    assert (tmp_path / ".secrets_key").exists()
    assert decrypt_secret(enc, key_dir=tmp_path) == secret


def test_update_and_load_encrypted_env_migrates_plaintext_and_preserves_non_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# User comment\n"
        "GEMINI_API_KEY_2=AIzaSyLegacyPlaintextKey12345\n"
        "GEMINI_MODEL=gemini-3.5-flash-lite\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY_2", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)

    loaded = load_app_env(env_path=env_file, override=True, migrate_plaintext=True, key_dir=tmp_path)
    assert loaded["GEMINI_API_KEY_2"] == "AIzaSyLegacyPlaintextKey12345"
    assert os.environ["GEMINI_API_KEY_2"] == "AIzaSyLegacyPlaintextKey12345"
    assert os.environ["GEMINI_MODEL"] == "gemini-3.5-flash-lite"

    raw_after_migrate = env_file.read_text(encoding="utf-8")
    assert "AIzaSyLegacyPlaintextKey12345" not in raw_after_migrate
    assert "# User comment" in raw_after_migrate
    assert "GEMINI_MODEL=gemini-3.5-flash-lite" in raw_after_migrate

    update_encrypted_env_file(
        env_file,
        {"GEMINI_API_KEY": "AIzaSyFakeKeyForUnitTest12345"},
        set(),
        key_dir=tmp_path,
    )
    raw_after_update = env_file.read_text(encoding="utf-8")
    assert "AIzaSyFakeKeyForUnitTest12345" not in raw_after_update
    enc_map = read_env_encryption_map(env_file)
    assert enc_map["GEMINI_API_KEY"] is True
    assert enc_map["GEMINI_API_KEY_2"] is True
    assert enc_map["GEMINI_MODEL"] is False


def test_get_gemini_api_keys_deduplicates_and_decrypts() -> None:
    enc_k2 = encrypt_secret("AIzaKeyTwo")
    keys = get_gemini_api_keys(
        env={
            "GEMINI_API_KEY": "AIzaKeyOne",
            "GEMINI_API_KEY_2": enc_k2,
            "GEMINI_API_KEY_3": "AIzaKeyOne",  # duplicate ignored
            "GEMINI_API_KEYS": "AIzaKeyTwo, AIzaKeyThree\nAIzaKeyFour",
        },
        load_env=False,
    )
    assert keys == ["AIzaKeyOne", "AIzaKeyTwo", "AIzaKeyThree", "AIzaKeyFour"]


def test_corrupt_ciphertext_does_not_crash_load_app_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        f"GEMINI_API_KEY={DPAPI_PREFIX}NOT_VALID_BASE64!!!\n"
        "GEMINI_MODEL=ok-model\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)

    loaded = load_app_env(env_path=env_file, override=True, key_dir=tmp_path)
    assert "GEMINI_API_KEY" not in loaded
    assert loaded["GEMINI_MODEL"] == "ok-model"
    assert os.environ["GEMINI_MODEL"] == "ok-model"
