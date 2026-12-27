"""Unified Google AI Studio (Gemini) gateway: error classification, retry/cooldown, timeout, and usage ledger."""

from __future__ import annotations

import hashlib
import json
import random
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Generic, Literal, Sequence, TypeVar
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from src.infra.diagnostics import log_event, log_json, redact_secrets
from src.domain.models import ProviderFailure
from src.infra.paths import get_user_data_dir
from src.pipeline.segment_store import atomic_write_text

T = TypeVar("T")

AUTH_COOLDOWN_S = 300.0
MIN_DAILY_COOLDOWN_S = 60.0
MAX_DAILY_COOLDOWN_S = 86400.0
DEFAULT_DAILY_COOLDOWN_S = 3600.0
MAX_RATE_LIMIT_HONOR_S = 30.0
CANCEL_SLEEP_SLICE_S = 0.25
_LEDGER_SCHEMA_VERSION = 1
_LEDGER_RETENTION_DAYS = 14

_RETRY_DELAY_RE = re.compile(
    r"(?:retryDelay['\":\s]+|retry in\s+)(\d+(?:\.\d+)?)s",
    re.IGNORECASE,
)
_AUDIO_MIME_BY_EXT: dict[str, str] = {
    ".opus": "audio/ogg",
    ".ogg": "audio/ogg",
    ".webm": "audio/webm",
    ".m4a": "audio/m4a",
    ".mp3": "audio/mp3",
    ".wav": "audio/wav",
    ".aac": "audio/aac",
    ".flac": "audio/flac",
}


def _infer_audio_mime_type(audio_path: Path) -> str:
    return _AUDIO_MIME_BY_EXT.get(audio_path.suffix.lower(), "audio/ogg")
_AUTH_CODE_RE = re.compile(r"(?<![a-z0-9])40[13](?![a-z0-9])")
_RATE_CODE_RE = re.compile(r"(?<![a-z0-9])429(?![a-z0-9])")
_TRANSIENT_CODE_RE = re.compile(r"(?<![a-z0-9])50[0234](?![a-z0-9])")
_BAD_REQ_CODE_RE = re.compile(r"(?<![a-z0-9])40[04](?![a-z0-9])")

try:
    _PACIFIC_TZ: timezone | ZoneInfo = ZoneInfo("America/Los_Angeles")
except ZoneInfoNotFoundError:
    _PACIFIC_TZ = timezone(timedelta(hours=-8))


class EmptyResponseError(RuntimeError):
    """Raised internally when Gemini returns an empty text or audio payload."""


class ErrorKind(str, Enum):
    AUTH = "auth"
    DAILY_QUOTA = "daily_quota"
    RATE_LIMIT = "rate_limit"
    TRANSIENT = "transient"
    BAD_REQUEST = "bad_request"
    EMPTY = "empty"


@dataclass(frozen=True)
class ClassifiedError:
    kind: ErrorKind
    retry_after_s: float | None
    raw: str  # redacted


@dataclass
class RetryPolicy:
    max_attempts_per_slot: int = 3
    base_delay_s: float = 2.0
    max_delay_s: float = 30.0  # full jitter: uniform(0, min(max, base*2**n))
    request_timeout_s: float = 120.0


@dataclass(frozen=True)
class GatewayResult(Generic[T]):
    value: T
    key_slot: str
    model: str
    attempts: int
    failures: tuple[ProviderFailure, ...]


class GatewayExhaustedError(RuntimeError):
    """Raised when every configured Gemini key/model combination has failed or is in cooldown."""

    def __init__(
        self,
        message: str,
        *,
        failures: Sequence[ProviderFailure],
        min_wait_s: float | None = None,
        saw_auth: bool = False,
        saw_daily_quota: bool = False,
        last_error: BaseException | None = None,
    ) -> None:
        super().__init__(message)
        self.failures: tuple[ProviderFailure, ...] = tuple(failures)
        self.min_wait_s: float | None = min_wait_s
        self.saw_auth: bool = saw_auth
        self.saw_daily_quota: bool = saw_daily_quota
        self.last_error: BaseException | None = last_error


def key_fingerprint(api_key: str) -> str:
    """Return a non-reversible 12-hex-char fingerprint suitable for logs and usage ledgers."""
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:12]


def _extract_retry_delay_from_obj(obj: Any) -> float | None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() == "retrydelay":
                if isinstance(v, (int, float)):
                    return float(v)
                if isinstance(v, str):
                    m = re.match(r"^\s*(\d+(?:\.\d+)?)s?\s*$", v, re.IGNORECASE)
                    if m:
                        return float(m.group(1))
            nested = _extract_retry_delay_from_obj(v)
            if nested is not None:
                return nested
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            nested = _extract_retry_delay_from_obj(item)
            if nested is not None:
                return nested
    return None


def _parse_retry_after_seconds(exc: BaseException) -> float | None:
    resp = getattr(exc, "response", None)
    headers = getattr(resp, "headers", None)
    if headers is not None:
        try:
            header_val = headers.get("retry-after") or headers.get("Retry-After")
            if header_val is not None:
                return float(str(header_val).strip())
        except Exception:
            pass

    details = getattr(exc, "details", None)
    if details is not None:
        found = _extract_retry_delay_from_obj(details)
        if found is not None:
            return found

    match = _RETRY_DELAY_RE.search(str(exc))
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def _has_daily_quota_marker(haystack: str, retry_after_s: float | None) -> bool:
    if any(
        marker in haystack
        for marker in (
            "generaterequestsperday",
            "perday",
            "per_day",
            "per day",
            "daily",
            "limit: 10",
        )
    ):
        return True
    return retry_after_s is not None and retry_after_s > 120.0


def _is_httpx_transient(exc: BaseException) -> bool:
    try:
        import httpx
    except ImportError:
        return False
    return isinstance(exc, (httpx.TimeoutException, httpx.TransportError))


def classify_error(exc: BaseException) -> ClassifiedError:
    """Classify a Gemini SDK, transport, or generic exception into a canonical ErrorKind.

    Order:
    1. EmptyResponseError -> EMPTY
    2. google.genai.errors.APIError (code/status)
    3. httpx / stdlib TimeoutError & ConnectionError
    4. Redacted string fallback
    """
    raw = redact_secrets(str(exc).strip() or type(exc).__name__)
    if isinstance(exc, EmptyResponseError):
        return ClassifiedError(kind=ErrorKind.EMPTY, retry_after_s=None, raw=raw)

    retry_after_s = _parse_retry_after_seconds(exc)
    haystack = f"{type(exc).__name__} {raw}".lower()

    # Google AI Studio returns HTTP 400 INVALID_ARGUMENT with API_KEY_INVALID for invalid keys.
    if any(m in haystack for m in ("api_key_invalid", "api key not valid", "invalid api key")):
        return ClassifiedError(kind=ErrorKind.AUTH, retry_after_s=None, raw=raw)

    # 1. Structured APIError check (google.genai.errors.APIError or duck-typed .code/.status)
    code: int | None = None
    status = ""
    try:
        from google.genai import errors as genai_errors

        is_api_error = isinstance(exc, genai_errors.APIError)
    except ImportError:
        is_api_error = False

    if is_api_error or isinstance(getattr(exc, "code", None), int):
        raw_code = getattr(exc, "code", None)
        if isinstance(raw_code, int):
            code = raw_code
        status = str(getattr(exc, "status", "") or "").upper()

    if code is not None or status:
        if code in (401, 403) or status in ("UNAUTHENTICATED", "PERMISSION_DENIED"):
            return ClassifiedError(kind=ErrorKind.AUTH, retry_after_s=None, raw=raw)
        if code == 429 or status == "RESOURCE_EXHAUSTED":
            kind = (
                ErrorKind.DAILY_QUOTA
                if _has_daily_quota_marker(haystack, retry_after_s)
                else ErrorKind.RATE_LIMIT
            )
            return ClassifiedError(kind=kind, retry_after_s=retry_after_s, raw=raw)
        if code in (500, 502, 503, 504) or status in ("INTERNAL", "UNAVAILABLE", "DEADLINE_EXCEEDED"):
            return ClassifiedError(kind=ErrorKind.TRANSIENT, retry_after_s=retry_after_s, raw=raw)
        if code in (400, 404) or status in ("INVALID_ARGUMENT", "NOT_FOUND"):
            return ClassifiedError(kind=ErrorKind.BAD_REQUEST, retry_after_s=None, raw=raw)

    # 2. Transport / timeout types
    if isinstance(exc, (TimeoutError, ConnectionError)) or _is_httpx_transient(exc):
        return ClassifiedError(kind=ErrorKind.TRANSIENT, retry_after_s=retry_after_s, raw=raw)

    # 3. String fallback (strict numeric boundaries prevent e.g. '40321s' matching '403')
    if any(m in haystack for m in ("permission_denied", "unauthenticated")) or _AUTH_CODE_RE.search(
        haystack
    ):
        return ClassifiedError(kind=ErrorKind.AUTH, retry_after_s=None, raw=raw)

    if (
        any(
            m in haystack
            for m in (
                "resource_exhausted",
                "rate limit",
                "rate-limit",
                "generaterequestsperday",
                "per_day",
                "per day",
                "daily",
                "limit: 10",
            )
        )
        or _RATE_CODE_RE.search(haystack)
    ):
        kind = (
            ErrorKind.DAILY_QUOTA
            if _has_daily_quota_marker(haystack, retry_after_s)
            else ErrorKind.RATE_LIMIT
        )
        return ClassifiedError(kind=kind, retry_after_s=retry_after_s, raw=raw)

    if (
        any(
            m in haystack
            for m in (
                "unavailable",
                "deadline_exceeded",
                "internal",
                "timeout",
                "timed out",
                "connection",
                "bad gateway",
                "service unavailable",
                "gateway timeout",
            )
        )
        or _TRANSIENT_CODE_RE.search(haystack)
    ):
        return ClassifiedError(kind=ErrorKind.TRANSIENT, retry_after_s=retry_after_s, raw=raw)

    if any(m in haystack for m in ("invalid_argument", "bad request")) or _BAD_REQ_CODE_RE.search(
        haystack
    ):
        return ClassifiedError(kind=ErrorKind.BAD_REQUEST, retry_after_s=None, raw=raw)

    return ClassifiedError(kind=ErrorKind.BAD_REQUEST, retry_after_s=None, raw=raw)


class UsageLedger:
    """Thread-safe, atomically persisted daily usage tracker keyed by Pacific Time day."""

    def __init__(
        self,
        path: Path | None = None,
        *,
        persist: bool = True,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self._path: Path | None = (
            Path(path) if path is not None else (get_user_data_dir() / "usage_ledger.json" if persist else None)
        )
        self._persist = bool(persist and self._path is not None)
        self._now_fn = now_fn or (lambda: datetime.now(timezone.utc))
        self._lock = threading.Lock()
        self._days: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
        if self._persist and self._path is not None:
            self._load_unlocked()

    @property
    def path(self) -> Path | None:
        return self._path

    def _today_key(self) -> str:
        dt = self._now_fn()
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(_PACIFIC_TZ).strftime("%Y-%m-%d")

    def _load_unlocked(self) -> None:
        if self._path is None or not self._path.exists():
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("days"), dict):
                self._days = raw["days"]
        except Exception as exc:
            log_event(
                "usage_ledger",
                f"Ignoring unreadable usage ledger at {self._path.name}: {exc}",
                level="WARNING",
            )
            self._days = {}

    def _prune_old_days_unlocked(self, today_key: str) -> None:
        if len(self._days) <= _LEDGER_RETENTION_DAYS:
            return
        try:
            today_dt = datetime.strptime(today_key, "%Y-%m-%d")
            cutoff = (today_dt - timedelta(days=_LEDGER_RETENTION_DAYS)).strftime("%Y-%m-%d")
            for day_k in list(self._days.keys()):
                if day_k < cutoff:
                    self._days.pop(day_k, None)
        except Exception:
            pass

    def _save_unlocked(self) -> None:
        if not self._persist or self._path is None:
            return
        payload = {
            "schema_version": _LEDGER_SCHEMA_VERSION,
            "timezone": "America/Los_Angeles",
            "days": self._days,
        }
        try:
            atomic_write_text(
                self._path,
                json.dumps(payload, ensure_ascii=False, indent=2),
            )
        except Exception as exc:
            log_event(
                "usage_ledger",
                f"Failed to persist usage ledger: {exc}",
                level="WARNING",
            )

    def record(
        self,
        *,
        key_fp: str,
        model: str,
        kind: Literal["text", "tts"],
        ok: bool,
        latency_ms: int,
        error_kind: ErrorKind | None,
    ) -> None:
        day_key = self._today_key()
        with self._lock:
            day_bucket = self._days.setdefault(day_key, {})
            key_bucket = day_bucket.setdefault(key_fp, {})
            entry = key_bucket.setdefault(
                model,
                {
                    "kind": kind,
                    "ok": 0,
                    "errors": 0,
                    "attempts": 0,
                    "total_latency_ms": 0,
                    "error_counts": {},
                    "daily_quota_hit": False,
                },
            )
            entry["kind"] = kind
            entry["attempts"] = int(entry.get("attempts", 0)) + 1
            entry["total_latency_ms"] = int(entry.get("total_latency_ms", 0)) + max(0, int(latency_ms))
            if ok:
                entry["ok"] = int(entry.get("ok", 0)) + 1
            else:
                entry["errors"] = int(entry.get("errors", 0)) + 1
                if error_kind is not None:
                    ec = entry.setdefault("error_counts", {})
                    ec[error_kind.value] = int(ec.get(error_kind.value, 0)) + 1
                    if error_kind == ErrorKind.DAILY_QUOTA:
                        entry["daily_quota_hit"] = True
            self._prune_old_days_unlocked(day_key)
            self._save_unlocked()

    def requests_today(self, key_fp: str, model: str) -> int:
        day_key = self._today_key()
        with self._lock:
            entry = self._days.get(day_key, {}).get(key_fp, {}).get(model)
            if not isinstance(entry, dict):
                return 0
            return int(entry.get("ok", 0))

    def is_daily_quota_hit_today(self, key_fp: str, model: str) -> bool:
        day_key = self._today_key()
        with self._lock:
            entry = self._days.get(day_key, {}).get(key_fp, {}).get(model)
            if not isinstance(entry, dict):
                return False
            return bool(entry.get("daily_quota_hit", False))

    def snapshot(self) -> dict[str, Any]:
        day_key = self._today_key()
        with self._lock:
            day_bucket = self._days.get(day_key, {})
            total_attempts = 0
            total_ok = 0
            total_errors = 0
            by_kind: dict[str, dict[str, int]] = {
                "text": {"ok": 0, "errors": 0, "attempts": 0},
                "tts": {"ok": 0, "errors": 0, "attempts": 0},
            }
            by_key: dict[str, dict[str, Any]] = {}
            error_totals: dict[str, int] = {}

            for key_fp, models_map in day_bucket.items():
                key_summary: dict[str, Any] = {}
                for model_name, entry in models_map.items():
                    ok_cnt = int(entry.get("ok", 0))
                    err_cnt = int(entry.get("errors", 0))
                    att_cnt = int(entry.get("attempts", ok_cnt + err_cnt))
                    lat_ms = int(entry.get("total_latency_ms", 0))
                    kind = str(entry.get("kind", "text"))
                    err_map = dict(entry.get("error_counts") or {})

                    total_attempts += att_cnt
                    total_ok += ok_cnt
                    total_errors += err_cnt
                    kb = by_kind.setdefault(kind, {"ok": 0, "errors": 0, "attempts": 0})
                    kb["ok"] += ok_cnt
                    kb["errors"] += err_cnt
                    kb["attempts"] += att_cnt
                    for ek, ev in err_map.items():
                        error_totals[ek] = error_totals.get(ek, 0) + int(ev)

                    key_summary[model_name] = {
                        "kind": kind,
                        "ok": ok_cnt,
                        "errors": err_cnt,
                        "attempts": att_cnt,
                        "avg_latency_ms": int(round(lat_ms / att_cnt)) if att_cnt > 0 else 0,
                        "daily_quota_hit": bool(entry.get("daily_quota_hit", False)),
                        "error_counts": err_map,
                    }
                by_key[key_fp] = key_summary

            return {
                "day_pacific": day_key,
                "timezone": "America/Los_Angeles",
                "totals": {
                    "attempts": total_attempts,
                    "ok": total_ok,
                    "errors": total_errors,
                    "error_counts": error_totals,
                },
                "by_kind": by_kind,
                "by_key": by_key,
            }


@dataclass(frozen=True)
class _SlotSpec:
    slot_id: str
    key_fp: str
    raw_key: str


class GeminiGateway:
    """Single gateway owning Google AI Studio clients, retry/cooldown policy, timeouts, and usage ledger."""

    def __init__(
        self,
        keys: Sequence[str],
        *,
        client_factory: Callable[[str], Any] | None = None,
        policy: RetryPolicy = RetryPolicy(),
        ledger: UsageLedger | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        slot_names: Sequence[str] | None = None,
        keys_provider: Callable[[], Sequence[str]] | None = None,
        uniform: Callable[[float, float], float] = random.uniform,
    ) -> None:
        self._keys_provider = keys_provider
        self._keys: tuple[str, ...] = tuple(k.strip() for k in keys if k and k.strip())
        self._slot_names: tuple[str, ...] | None = tuple(slot_names) if slot_names is not None else None
        self._client_factory = client_factory
        self._policy = policy
        self._ledger = ledger if ledger is not None else UsageLedger(persist=False)
        self._clock = clock
        self._sleep = sleep
        self._uniform = uniform

        self._lock = threading.Lock()
        self._clients: dict[str, Any] = {}
        # Maps key_fp -> expiry monotonic timestamp
        self._auth_cooldowns: dict[str, float] = {}
        # Maps (key_fp, model) -> expiry monotonic timestamp
        self._daily_cooldowns: dict[tuple[str, str], float] = {}

    @property
    def ledger(self) -> UsageLedger:
        return self._ledger

    @property
    def policy(self) -> RetryPolicy:
        return self._policy

    def key_count(self) -> int:
        with self._lock:
            return len(self._keys)

    def reset(self) -> None:
        """Clear cooldown timers and cached SDK clients; reload keys if keys_provider is configured."""
        with self._lock:
            self._clients.clear()
            self._auth_cooldowns.clear()
            self._daily_cooldowns.clear()
            if self._keys_provider is not None:
                fresh = self._keys_provider()
                self._keys = tuple(k.strip() for k in fresh if k and k.strip())

    def _default_client_factory(self, api_key: str) -> Any:
        from google import genai
        from google.genai import types

        # Verified against google-genai 3.12.0 (_api_client.get_timeout_in_seconds):
        # HttpOptions.timeout is expressed in milliseconds (converted via timeout / 1000.0 for httpx).
        timeout_ms = max(1000, int(round(self._policy.request_timeout_s * 1000.0)))
        return genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(api_version="v1beta", timeout=timeout_ms),
        )

    def _resolve_slots(self, *, only_key: str | None = None) -> list[_SlotSpec]:
        with self._lock:
            keys = list(self._keys)
            slot_names = self._slot_names

        specs: list[_SlotSpec] = []
        for idx, raw_key in enumerate(keys):
            fp = key_fingerprint(raw_key)
            if slot_names is not None and idx < len(slot_names):
                slot_id = slot_names[idx]
            else:
                slot_id = f"key_{fp}"
            specs.append(_SlotSpec(slot_id=slot_id, key_fp=fp, raw_key=raw_key))

        if only_key is not None:
            cleaned = only_key.strip()
            matched = [s for s in specs if s.raw_key == cleaned]
            if matched:
                return matched
            if cleaned:
                fp = key_fingerprint(cleaned)
                return [_SlotSpec(slot_id=f"key_{fp}", key_fp=fp, raw_key=cleaned)]
            return []

        return specs

    def _get_or_create_client(self, slot: _SlotSpec) -> Any:
        with self._lock:
            existing = self._clients.get(slot.key_fp)
            if existing is not None:
                return existing
        factory = self._client_factory or self._default_client_factory
        client = factory(slot.raw_key)
        with self._lock:
            existing = self._clients.get(slot.key_fp)
            if existing is not None:
                return existing
            self._clients[slot.key_fp] = client
            return client

    def _jitter_delay(self, attempt_index: int) -> float:
        base = max(0.0, float(self._policy.base_delay_s))
        cap = min(max(0.0, float(self._policy.max_delay_s)), base * (2 ** max(0, attempt_index)))
        if cap <= 0.0:
            return 0.0
        return max(0.0, float(self._uniform(0.0, cap)))

    def _sleep_cancellable(self, seconds: float, cancel_event: threading.Event | None) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Gemini request cancelled.")
        remaining = float(seconds)
        if remaining <= 0.0:
            return
        while remaining > 0.0:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Gemini request cancelled.")
            step = min(CANCEL_SLEEP_SLICE_S, remaining)
            self._sleep(step)
            remaining -= step
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Gemini request cancelled.")

    def _execute(
        self,
        *,
        kind: Literal["text", "tts"],
        models: Sequence[str],
        call_fn: Callable[[Any, str], T],
        cancel_event: threading.Event | None = None,
        only_key: str | None = None,
    ) -> GatewayResult[T]:
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Gemini request cancelled.")

        unique_models: list[str] = []
        seen_models: set[str] = set()
        for m in models:
            cleaned = (m or "").strip()
            if cleaned and cleaned not in seen_models:
                seen_models.add(cleaned)
                unique_models.append(cleaned)
        if not unique_models:
            raise ValueError("At least one Gemini model must be specified.")

        slots = self._resolve_slots(only_key=only_key)
        if not slots:
            raise GatewayExhaustedError(
                "لا يوجد مفتاح Google AI Studio (GEMINI_API_KEY). "
                "افتح الإعدادات وأضف مفتاحك المجاني من aistudio.google.com/apikey.",
                failures=(),
                min_wait_s=None,
                saw_auth=False,
                saw_daily_quota=False,
            )

        combos = [(slot, model) for slot in slots for model in unique_models]
        max_attempts = max(1, int(self._policy.max_attempts_per_slot))

        failures: list[ProviderFailure] = []
        combo_attempts: dict[tuple[str, str], int] = {}
        combo_dead: set[tuple[str, str]] = set()
        dead_slots: set[str] = set()
        total_attempts = 0
        min_wait_s: float | None = None
        saw_auth = False
        saw_daily_quota = False
        last_error: BaseException | None = None

        for pass_idx in range(max_attempts):
            rate_limited_this_pass: list[tuple[_SlotSpec, str]] = []
            pass_retry_afters: list[float] = []

            for slot, model in combos:
                combo_key = (slot.slot_id, model)
                if slot.slot_id in dead_slots or combo_key in combo_dead:
                    continue

                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("Gemini request cancelled.")

                now = self._clock()
                with self._lock:
                    auth_until = self._auth_cooldowns.get(slot.key_fp)
                    daily_until = self._daily_cooldowns.get((slot.key_fp, model))

                if auth_until is not None and auth_until > now:
                    saw_auth = True
                    dead_slots.add(slot.slot_id)
                    failures.append(
                        ProviderFailure(
                            provider=f"{slot.slot_id}/{model}",
                            error="slot in auth cooldown",
                            is_rate_limit=False,
                        )
                    )
                    continue

                if daily_until is not None and daily_until > now:
                    rem = daily_until - now
                    min_wait_s = rem if min_wait_s is None else min(min_wait_s, rem)
                    saw_daily_quota = True
                    combo_dead.add(combo_key)
                    failures.append(
                        ProviderFailure(
                            provider=f"{slot.slot_id}/{model}",
                            error="slot/model in daily quota cooldown",
                            is_rate_limit=True,
                        )
                    )
                    continue

                client = self._get_or_create_client(slot)

                while combo_attempts.get(combo_key, 0) < max_attempts:
                    if cancel_event is not None and cancel_event.is_set():
                        raise InterruptedError("Gemini request cancelled.")

                    attempt_num = combo_attempts.get(combo_key, 0)
                    combo_attempts[combo_key] = attempt_num + 1
                    total_attempts += 1

                    t0 = self._clock()
                    try:
                        value = call_fn(client, model)
                        latency_ms = max(0, int(round((self._clock() - t0) * 1000.0)))
                        self._ledger.record(
                            key_fp=slot.key_fp,
                            model=model,
                            kind=kind,
                            ok=True,
                            latency_ms=latency_ms,
                            error_kind=None,
                        )
                        log_json(
                            "gemini_gateway",
                            "request_ok",
                            kind=kind,
                            latency_ms=latency_ms,
                            key_slot=slot.slot_id,
                            model=model,
                            error_kind=None,
                            attempt=attempt_num + 1,
                        )
                        return GatewayResult(
                            value=value,
                            key_slot=slot.slot_id,
                            model=model,
                            attempts=total_attempts,
                            failures=tuple(failures),
                        )
                    except InterruptedError:
                        raise
                    except Exception as exc:
                        latency_ms = max(0, int(round((self._clock() - t0) * 1000.0)))
                        classified = classify_error(exc)
                        last_error = exc
                        self._ledger.record(
                            key_fp=slot.key_fp,
                            model=model,
                            kind=kind,
                            ok=False,
                            latency_ms=latency_ms,
                            error_kind=classified.kind,
                        )
                        log_json(
                            "gemini_gateway",
                            "request_error",
                            kind=kind,
                            latency_ms=latency_ms,
                            key_slot=slot.slot_id,
                            model=model,
                            error_kind=classified.kind.value,
                            attempt=attempt_num + 1,
                        )
                        failures.append(
                            ProviderFailure(
                                provider=f"{slot.slot_id}/{model}",
                                error=classified.raw,
                                is_rate_limit=classified.kind
                                in (ErrorKind.RATE_LIMIT, ErrorKind.DAILY_QUOTA),
                            )
                        )

                        if classified.kind == ErrorKind.AUTH:
                            saw_auth = True
                            dead_slots.add(slot.slot_id)
                            with self._lock:
                                self._auth_cooldowns[slot.key_fp] = self._clock() + AUTH_COOLDOWN_S
                            log_event(
                                "gemini_gateway",
                                f"Auth error on key {slot.key_fp}; cooling slot for {int(AUTH_COOLDOWN_S)}s across all models",
                                level="WARNING",
                            )
                            break

                        if classified.kind == ErrorKind.DAILY_QUOTA:
                            saw_daily_quota = True
                            wait_s = (
                                DEFAULT_DAILY_COOLDOWN_S
                                if classified.retry_after_s is None
                                else max(
                                    MIN_DAILY_COOLDOWN_S,
                                    min(MAX_DAILY_COOLDOWN_S, classified.retry_after_s),
                                )
                            )
                            with self._lock:
                                self._daily_cooldowns[(slot.key_fp, model)] = self._clock() + wait_s
                            min_wait_s = wait_s if min_wait_s is None else min(min_wait_s, wait_s)
                            combo_dead.add(combo_key)
                            log_event(
                                "gemini_gateway",
                                f"Daily quota hit on key {slot.key_fp}/{model}; cooling for {int(round(wait_s))}s",
                                level="WARNING",
                            )
                            break

                        if classified.kind == ErrorKind.RATE_LIMIT:
                            if combo_attempts[combo_key] < max_attempts:
                                rate_limited_this_pass.append((slot, model))
                                if (
                                    classified.retry_after_s is not None
                                    and 0.0 < classified.retry_after_s <= MAX_RATE_LIMIT_HONOR_S
                                ):
                                    pass_retry_afters.append(classified.retry_after_s)
                            else:
                                combo_dead.add(combo_key)
                            log_event(
                                "gemini_gateway",
                                f"Rate limit (429) on key {slot.key_fp}/{model}; rotating immediately",
                                level="WARNING",
                            )
                            break

                        if classified.kind == ErrorKind.TRANSIENT:
                            if combo_attempts[combo_key] < max_attempts:
                                delay = self._jitter_delay(attempt_num)
                                log_event(
                                    "gemini_gateway",
                                    f"Transient error on key {slot.key_fp}/{model} (attempt {attempt_num + 1}/{max_attempts}); sleeping {delay:.2f}s",
                                    level="WARNING",
                                )
                                self._sleep_cancellable(delay, cancel_event)
                                continue
                            combo_dead.add(combo_key)
                            break

                        # BAD_REQUEST or EMPTY: fail fast for this (slot, model) combo
                        combo_dead.add(combo_key)
                        break

            if not rate_limited_this_pass:
                break
            if pass_idx + 1 < max_attempts:
                if pass_retry_afters:
                    delay = min(MAX_RATE_LIMIT_HONOR_S, min(pass_retry_afters))
                else:
                    delay = self._jitter_delay(pass_idx)
                self._sleep_cancellable(delay, cancel_event)

        summary = "; ".join(f"{f.provider}: {f.error}" for f in failures[-4:]) or "all combos exhausted"
        raise GatewayExhaustedError(
            f"All Gemini key/model combinations failed: {summary}",
            failures=failures,
            min_wait_s=min_wait_s,
            saw_auth=saw_auth,
            saw_daily_quota=saw_daily_quota,
            last_error=last_error,
        )

    def generate_text(
        self,
        *,
        models: Sequence[str],
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.4,
        response_mime_type: str | None = None,
        response_schema: Any = None,
        audio_file: Path | str | None = None,
        audio_mime_type: str | None = None,
        cancel_event: threading.Event | None = None,
        only_key: str | None = None,
    ) -> GatewayResult[str]:
        """Generate text through the configured Gemini key/model chain.

        Optionally uploads `audio_file` via the Gemini Files API (and deletes the remote
        file in a `finally:` block) and applies structured JSON output schema config.
        Always billed against text quota (`kind="text"`).
        """
        from google.genai import types

        resolved_audio: Path | None = None
        resolved_mime: str | None = None
        if audio_file is not None:
            resolved_audio = Path(audio_file)
            if not resolved_audio.is_file():
                raise FileNotFoundError(
                    f"Audio file for Gemini upload not found: {resolved_audio}"
                )
            resolved_mime = (audio_mime_type or "").strip() or _infer_audio_mime_type(
                resolved_audio
            )

        def _build_config() -> Any:
            cfg_kwargs: dict[str, Any] = {
                "system_instruction": system_prompt,
                "temperature": temperature,
            }
            if response_mime_type is not None:
                cfg_kwargs["response_mime_type"] = response_mime_type
            if response_schema is not None:
                cfg_kwargs["response_schema"] = response_schema
            return types.GenerateContentConfig(**cfg_kwargs)

        def _call(client: Any, model: str) -> str:
            uploaded: Any = None
            uploaded_name: str | None = None
            try:
                contents: Any = user_prompt
                if resolved_audio is not None:
                    upload_cfg = (
                        types.UploadFileConfig(mime_type=resolved_mime)
                        if resolved_mime
                        else None
                    )
                    uploaded = client.files.upload(
                        file=str(resolved_audio),
                        config=upload_cfg,
                    )
                    uploaded_name = getattr(uploaded, "name", None)
                    wait_deadline = self._clock() + min(
                        120.0, max(10.0, float(self._policy.request_timeout_s))
                    )
                    while True:
                        state_obj = getattr(uploaded, "state", None)
                        state_name = (
                            getattr(state_obj, "name", None) or str(state_obj or "")
                        ).upper()
                        if state_name.endswith("PROCESSING"):
                            if cancel_event is not None and cancel_event.is_set():
                                raise InterruptedError("Gemini request cancelled.")
                            if self._clock() >= wait_deadline:
                                raise TimeoutError(
                                    "Timed out waiting for Gemini Files API audio processing."
                                )
                            self._sleep_cancellable(1.0, cancel_event)
                            if uploaded_name and hasattr(client.files, "get"):
                                uploaded = client.files.get(name=uploaded_name)
                            else:
                                break
                        elif state_name.endswith("FAILED"):
                            raise RuntimeError(
                                "Gemini Files API failed while processing uploaded audio."
                            )
                        else:
                            break
                    if cancel_event is not None and cancel_event.is_set():
                        raise InterruptedError("Gemini request cancelled.")
                    contents = [uploaded, user_prompt]

                response = client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=_build_config(),
                )
                text = (getattr(response, "text", None) or "").strip()
                if not text:
                    raise EmptyResponseError(f"Gemini ({model}) returned an empty response.")
                return text
            finally:
                if uploaded_name and hasattr(client, "files") and hasattr(client.files, "delete"):
                    try:
                        client.files.delete(name=uploaded_name)
                    except Exception as cleanup_exc:
                        log_event(
                            "gemini_gateway",
                            f"Failed to delete uploaded Gemini file '{uploaded_name}': {cleanup_exc}",
                            level="WARNING",
                        )

        return self._execute(
            kind="text",
            models=models,
            call_fn=_call,
            cancel_event=cancel_event,
            only_key=only_key,
        )

    def generate_speech(
        self,
        *,
        models: Sequence[str],
        contents_for_model: Callable[[str], str],
        voice: str,
        language_code: str,
        cancel_event: threading.Event | None = None,
    ) -> GatewayResult[bytes]:
        """Generate raw 16-bit mono PCM speech bytes through the configured Gemini key/model chain."""
        from google.genai import types

        def _call(client: Any, model: str) -> bytes:
            response = client.models.generate_content(
                model=model,
                contents=contents_for_model(model),
                config=types.GenerateContentConfig(
                    response_modalities=["AUDIO"],
                    speech_config=types.SpeechConfig(
                        language_code=language_code,
                        voice_config=types.VoiceConfig(
                            prebuilt_voice_config=types.PrebuiltVoiceConfig(
                                voice_name=voice
                            )
                        ),
                    ),
                ),
            )
            candidates = getattr(response, "candidates", None) or []
            parts = getattr(candidates[0].content, "parts", None) if candidates else None
            inline = getattr(parts[0], "inline_data", None) if parts else None
            data = getattr(inline, "data", None)
            if not data:
                raise EmptyResponseError(f"Gemini TTS ({model}) returned empty audio data.")
            return bytes(data)

        return self._execute(
            kind="tts",
            models=models,
            call_fn=_call,
            cancel_event=cancel_event,
        )

    def available_tts_capacity(self, models: Sequence[str], daily_limit: int) -> int:
        """Estimate remaining TTS requests available today across healthy keys and models."""
        if daily_limit <= 0:
            return 0
        unique_models: list[str] = []
        seen: set[str] = set()
        for m in models:
            cleaned = (m or "").strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                unique_models.append(cleaned)
        if not unique_models:
            return 0

        slots = self._resolve_slots()
        if not slots:
            return 0

        now = self._clock()
        remaining_total = 0
        for slot in slots:
            with self._lock:
                auth_until = self._auth_cooldowns.get(slot.key_fp)
            if auth_until is not None and auth_until > now:
                continue
            for model in unique_models:
                with self._lock:
                    daily_until = self._daily_cooldowns.get((slot.key_fp, model))
                if daily_until is not None and daily_until > now:
                    continue
                if self._ledger.is_daily_quota_hit_today(slot.key_fp, model):
                    continue
                used = self._ledger.requests_today(slot.key_fp, model)
                remaining_total += max(0, daily_limit - used)
        return remaining_total
