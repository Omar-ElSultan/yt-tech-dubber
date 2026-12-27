"""At-rest encryption for stored API keys (Windows DPAPI primary, Fernet fallback)."""

from __future__ import annotations

import base64
import ctypes
import os
import re
import sys
import threading
import uuid
from pathlib import Path
from typing import Any, Mapping

from dotenv import dotenv_values

DPAPI_PREFIX = "enc:dpapi:"
FERNET_PREFIX = "enc:fernet:"
_DPAPI_ENTROPY = b"OmarElSultanDubber-API-Vault-v1"
_CRYPTPROTECT_UI_FORBIDDEN = 0x01
_FERNET_KEY_FILENAME = ".secrets_key"
_FERNET_KEY_LOCK = threading.Lock()
_REPORTED_CORRUPT_KEYS: set[tuple[str, str]] = set()

GEMINI_KEY_ENV_VARS: tuple[str, ...] = (
    "GEMINI_API_KEY",
    "GEMINI_API_KEY_2",
    "GEMINI_API_KEY_3",
)

SECRET_ENV_VARS: frozenset[str] = frozenset(
    {
        *GEMINI_KEY_ENV_VARS,
        "GEMINI_API_KEYS",
    }
)


def is_encrypted_value(value: str) -> bool:
    """Return True when a stored env value is already encrypted with a supported scheme."""
    cleaned = (value or "").strip()
    return cleaned.startswith(DPAPI_PREFIX) or cleaned.startswith(FERNET_PREFIX)


if sys.platform == "win32":
    from ctypes import wintypes

    class _DATA_BLOB(ctypes.Structure):
        _fields_ = [
            ("cbData", wintypes.DWORD),
            ("pbData", ctypes.POINTER(ctypes.c_char)),
        ]

    _crypt32 = ctypes.windll.crypt32
    _kernel32 = ctypes.windll.kernel32
    _crypt32.CryptProtectData.argtypes = [
        ctypes.POINTER(_DATA_BLOB),
        wintypes.LPCWSTR,
        ctypes.POINTER(_DATA_BLOB),
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(_DATA_BLOB),
    ]
    _crypt32.CryptProtectData.restype = wintypes.BOOL
    _crypt32.CryptUnprotectData.argtypes = [
        ctypes.POINTER(_DATA_BLOB),
        ctypes.POINTER(wintypes.LPWSTR),
        ctypes.POINTER(_DATA_BLOB),
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(_DATA_BLOB),
    ]
    _crypt32.CryptUnprotectData.restype = wintypes.BOOL
    _kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    _kernel32.LocalFree.restype = ctypes.c_void_p


def _bytes_to_blob(raw: bytes) -> tuple[_DATA_BLOB, Any]:
    buf = ctypes.create_string_buffer(raw, len(raw))
    blob = _DATA_BLOB(len(raw), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char)))
    return blob, buf


def _dpapi_encrypt(plaintext_bytes: bytes) -> bytes:
    if sys.platform != "win32":
        raise OSError("Windows DPAPI is only available on win32.")
    in_blob, _in_buf = _bytes_to_blob(plaintext_bytes)
    entropy_blob, _ent_buf = _bytes_to_blob(_DPAPI_ENTROPY)
    out_blob = _DATA_BLOB()
    ok = _crypt32.CryptProtectData(
        ctypes.byref(in_blob),
        "Omar ElSultan dubber API Key",
        ctypes.byref(entropy_blob),
        None,
        None,
        _CRYPTPROTECT_UI_FORBIDDEN,
        ctypes.byref(out_blob),
    )
    if not ok:
        raise OSError(f"CryptProtectData failed (winerr={ctypes.GetLastError()})")
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        if out_blob.pbData:
            _kernel32.LocalFree(out_blob.pbData)


def _dpapi_decrypt(cipher_bytes: bytes) -> bytes:
    if sys.platform != "win32":
        raise OSError("Windows DPAPI is only available on win32.")
    in_blob, _in_buf = _bytes_to_blob(cipher_bytes)
    entropy_blob, _ent_buf = _bytes_to_blob(_DPAPI_ENTROPY)
    out_blob = _DATA_BLOB()
    ok = _crypt32.CryptUnprotectData(
        ctypes.byref(in_blob),
        None,
        ctypes.byref(entropy_blob),
        None,
        None,
        _CRYPTPROTECT_UI_FORBIDDEN,
        ctypes.byref(out_blob),
    )
    if not ok:
        raise OSError(f"CryptUnprotectData failed (winerr={ctypes.GetLastError()})")
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        if out_blob.pbData:
            _kernel32.LocalFree(out_blob.pbData)


def _default_key_dir() -> Path:
    from src.infra.paths import get_user_data_dir

    return get_user_data_dir()


def _load_or_create_fernet_key(
    key_dir: Path | None = None,
    *,
    create_if_missing: bool = True,
) -> bytes:
    from cryptography.fernet import Fernet

    target_dir = Path(key_dir) if key_dir is not None else _default_key_dir()
    key_path = target_dir / _FERNET_KEY_FILENAME
    with _FERNET_KEY_LOCK:
        if key_path.exists():
            raw = key_path.read_bytes().strip()
            if raw:
                return raw
        if not create_if_missing:
            raise ValueError("Missing Fernet encryption key file (.secrets_key).")

        target_dir.mkdir(parents=True, exist_ok=True)
        generated = Fernet.generate_key()
        tmp_path = key_path.with_name(f".secrets_key.{uuid.uuid4().hex}.tmp")
        try:
            fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as fh:
                fh.write(generated)
            tmp_path.replace(key_path)
        finally:
            tmp_path.unlink(missing_ok=True)
        return generated


def _fernet_encrypt(plaintext_bytes: bytes, *, key_dir: Path | None = None) -> str:
    from cryptography.fernet import Fernet

    cipher = Fernet(_load_or_create_fernet_key(key_dir=key_dir, create_if_missing=True))
    return cipher.encrypt(plaintext_bytes).decode("ascii")


def _fernet_decrypt(token: str, *, key_dir: Path | None = None) -> bytes:
    from cryptography.fernet import Fernet

    cipher = Fernet(_load_or_create_fernet_key(key_dir=key_dir, create_if_missing=False))
    return cipher.decrypt(token.encode("ascii"))


def _can_use_dpapi() -> bool:
    if sys.platform != "win32":
        return False
    try:
        probe = b"oes-dpapi-probe"
        return _dpapi_decrypt(_dpapi_encrypt(probe)) == probe
    except Exception:
        return False


def encryption_backend_name() -> str:
    """Return the human-readable name of the active at-rest encryption backend."""
    return "Windows DPAPI" if _can_use_dpapi() else "Fernet AES-128"


def encrypt_secret(
    plaintext: str,
    *,
    key_dir: Path | None = None,
    force_fernet: bool = False,
) -> str:
    """Encrypt a plaintext API key for safe storage inside .env."""
    cleaned = (plaintext or "").strip()
    if not cleaned:
        return ""
    if is_encrypted_value(cleaned):
        return cleaned

    raw = cleaned.encode("utf-8")
    if not force_fernet and sys.platform == "win32":
        try:
            protected = _dpapi_encrypt(raw)
            return DPAPI_PREFIX + base64.b64encode(protected).decode("ascii")
        except Exception:
            pass

    return FERNET_PREFIX + _fernet_encrypt(raw, key_dir=key_dir)


def decrypt_secret(stored_value: str, *, key_dir: Path | None = None) -> str:
    """Decrypt an enc:dpapi: or enc:fernet: secret; pass through legacy plaintext values."""
    cleaned = (stored_value or "").strip()
    if not cleaned:
        return ""

    if cleaned.startswith(DPAPI_PREFIX):
        payload = cleaned[len(DPAPI_PREFIX) :]
        try:
            cipher_bytes = base64.b64decode(payload.encode("ascii"), validate=True)
            return _dpapi_decrypt(cipher_bytes).decode("utf-8")
        except Exception as exc:
            raise ValueError(f"Failed to decrypt DPAPI secret: {exc}") from exc

    if cleaned.startswith(FERNET_PREFIX):
        token = cleaned[len(FERNET_PREFIX) :]
        try:
            return _fernet_decrypt(token, key_dir=key_dir).decode("utf-8")
        except Exception as exc:
            raise ValueError(f"Failed to decrypt Fernet secret: {exc}") from exc

    return cleaned


def _resolve_env_path(env_path: Path | None = None) -> Path:
    if env_path is not None:
        return Path(env_path)
    from src.infra.paths import get_env_file_path

    return get_env_file_path()


def read_env_encryption_map(env_path: Path | None = None) -> dict[str, bool]:
    """Inspect .env on disk and report which variables are stored as encrypted ciphertext."""
    target = _resolve_env_path(env_path)
    if not target.exists():
        return {}
    raw_map = dotenv_values(target)
    return {
        str(k): is_encrypted_value(str(v or ""))
        for k, v in raw_map.items()
        if k
    }


def update_encrypted_env_file(
    env_path: Path,
    updates: Mapping[str, str],
    clears: set[str],
    *,
    secret_keys: frozenset[str] = SECRET_ENV_VARS,
    key_dir: Path | None = None,
) -> None:
    """Atomically update .env, encrypting all secret_keys and migrating legacy plaintext ones."""
    target = Path(env_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    effective_key_dir = key_dir if key_dir is not None else target.parent

    lines: list[str] = []
    if target.exists():
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()

    def _encode_value(var_name: str, raw_val: str) -> str:
        val = str(raw_val or "").strip()
        if not val:
            return ""
        if var_name == "GEMINI_API_KEYS":
            val = ",".join(part.strip() for part in re.split(r"[,\r\n]+", val) if part.strip())
        if var_name in secret_keys:
            return encrypt_secret(val, key_dir=effective_key_dir)
        return val

    seen_keys: set[str] = set()
    new_lines: list[str] = []
    idx = 0
    while idx < len(lines):
        line = lines[idx]
        idx += 1
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in line:
            new_lines.append(line)
            continue
        key_part, existing_raw = line.split("=", 1)
        key_name = key_part.strip()

        # Consume multiline quoted values (e.g. GEMINI_API_KEYS="key1\nkey2") as one logical entry
        raw_val_buf = existing_raw.strip()
        if raw_val_buf and raw_val_buf[0] in ('"', "'"):
            quote_char = raw_val_buf[0]
            if len(raw_val_buf) == 1 or not raw_val_buf.endswith(quote_char):
                parts = [raw_val_buf[1:]]
                while idx < len(lines):
                    cont = lines[idx]
                    idx += 1
                    cont_stripped = cont.strip()
                    if cont_stripped.endswith(quote_char):
                        parts.append(cont_stripped[:-1])
                        break
                    parts.append(cont_stripped)
                existing_val = "\n".join(parts).strip()
            else:
                existing_val = raw_val_buf[1:-1].strip()
        else:
            existing_val = raw_val_buf

        if key_name in clears:
            continue
        if key_name in updates:
            encoded = _encode_value(key_name, updates[key_name])
            new_lines.append(f"{key_name}={encoded}")
            seen_keys.add(key_name)
            continue
        # Upgrade any existing plaintext secret entry while rewriting .env
        if key_name in secret_keys and existing_val and not is_encrypted_value(existing_val):
            new_lines.append(f"{key_name}={_encode_value(key_name, existing_val)}")
            continue
        new_lines.append(line)

    for key_name, raw_val in updates.items():
        if key_name not in seen_keys and key_name not in clears:
            encoded = _encode_value(key_name, raw_val)
            if encoded:
                new_lines.append(f"{key_name}={encoded}")

    content = "\n".join(new_lines).rstrip() + ("\n" if new_lines else "")
    tmp_path = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp_path.write_text(content, encoding="utf-8")
        tmp_path.replace(target)
    finally:
        tmp_path.unlink(missing_ok=True)


def load_app_env(
    env_path: Path | None = None,
    *,
    override: bool = False,
    migrate_plaintext: bool = False,
    key_dir: Path | None = None,
) -> dict[str, str]:
    """Load and decrypt .env into os.environ without leaking ciphertext into runtime vars."""
    target = _resolve_env_path(env_path)
    if not target.exists():
        return {}

    effective_key_dir = key_dir if key_dir is not None else target.parent
    raw_values = dotenv_values(target)
    loaded: dict[str, str] = {}
    plaintext_to_migrate: dict[str, str] = {}

    for key, raw in raw_values.items():
        if not key or raw is None:
            continue
        raw_str = str(raw).strip()
        try:
            plain = decrypt_secret(raw_str, key_dir=effective_key_dir)
        except ValueError as exc:
            report_key = (str(target), key)
            if report_key not in _REPORTED_CORRUPT_KEYS:
                _REPORTED_CORRUPT_KEYS.add(report_key)
                try:
                    from src.infra.diagnostics import log_issue

                    log_issue(
                        "secrets",
                        f"تعذّر فك تشفير المتغير {key}: {exc}",
                        context={"var": key, "env_path": str(target)},
                    )
                except Exception:
                    pass
            continue

        loaded[key] = plain
        if override or not os.environ.get(key):
            os.environ[key] = plain

        if migrate_plaintext and key in SECRET_ENV_VARS and plain and not is_encrypted_value(raw_str):
            plaintext_to_migrate[key] = plain

    if plaintext_to_migrate:
        try:
            update_encrypted_env_file(
                target,
                plaintext_to_migrate,
                set(),
                key_dir=effective_key_dir,
            )
            try:
                from src.infra.diagnostics import log_event

                log_event(
                    "secrets",
                    f"Migrated {len(plaintext_to_migrate)} plaintext API key(s) to encrypted storage.",
                    extra={"keys": sorted(plaintext_to_migrate.keys())},
                )
            except Exception:
                pass
        except Exception:
            pass

    return loaded


def get_gemini_api_keys(
    env: Mapping[str, str] | None = None,
    *,
    load_env: bool = True,
) -> list[str]:
    """Return deduplicated Google AI Studio API keys from slots 1..3 and GEMINI_API_KEYS."""
    if load_env and env is None:
        load_app_env(override=False)
    source = env if env is not None else os.environ

    raw_candidates: list[str] = []
    for var in GEMINI_KEY_ENV_VARS:
        val = (source.get(var) or "").strip()
        if val:
            raw_candidates.append(val)

    bulk = (source.get("GEMINI_API_KEYS") or "").strip()
    if bulk:
        for part in re.split(r"[,\r\n]+", bulk):
            cleaned = part.strip()
            if cleaned:
                raw_candidates.append(cleaned)

    keys: list[str] = []
    seen: set[str] = set()
    for raw in raw_candidates:
        try:
            plain = decrypt_secret(raw) if is_encrypted_value(raw) else raw
        except ValueError:
            continue
        plain = plain.strip()
        if plain and plain not in seen:
            seen.add(plain)
            keys.append(plain)
    return keys
