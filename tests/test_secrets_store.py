"""Unit tests for at-rest API key encryption (Windows DPAPI & Fernet fallback)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from src.secrets_store import (
    DPAPI_PREFIX,
    FERNET_PREFIX,
    decrypt_secret,
    encrypt_secret,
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
    # Idempotent: encrypting an already encrypted value returns it unchanged
    assert encrypt_secret(enc) == enc


def test_fernet_encrypt_decrypt_round_trip(tmp_path: Path) -> None:
    secret = "sk-or-v1-abcdef0123456789abcdef"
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
        "GROQ_API_KEY=gsk_legacyplaintext123456\n"
        "CUSTOM_OPENAI_MODEL=llama-3.3-70b\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("CUSTOM_OPENAI_MODEL", raising=False)

    # First load with migration upgrades legacy plaintext GROQ_API_KEY on disk
    loaded = load_app_env(env_path=env_file, override=True, migrate_plaintext=True, key_dir=tmp_path)
    assert loaded["GROQ_API_KEY"] == "gsk_legacyplaintext123456"
    assert os.environ["GROQ_API_KEY"] == "gsk_legacyplaintext123456"
    assert os.environ["CUSTOM_OPENAI_MODEL"] == "llama-3.3-70b"

    raw_after_migrate = env_file.read_text(encoding="utf-8")
    assert "gsk_legacyplaintext123456" not in raw_after_migrate
    assert "# User comment" in raw_after_migrate
    assert "CUSTOM_OPENAI_MODEL=llama-3.3-70b" in raw_after_migrate

    # Updating adds a new encrypted key without losing comments or non-secrets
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
    assert enc_map["GROQ_API_KEY"] is True
    assert enc_map["CUSTOM_OPENAI_MODEL"] is False


def test_corrupt_ciphertext_does_not_crash_load_app_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        f"GEMINI_API_KEY={DPAPI_PREFIX}NOT_VALID_BASE64!!!\n"
        "CUSTOM_OPENAI_MODEL=ok-model\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("CUSTOM_OPENAI_MODEL", raising=False)

    loaded = load_app_env(env_path=env_file, override=True, key_dir=tmp_path)
    assert "GEMINI_API_KEY" not in loaded
    assert loaded["CUSTOM_OPENAI_MODEL"] == "ok-model"
    assert os.environ["CUSTOM_OPENAI_MODEL"] == "ok-model"
