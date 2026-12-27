"""Persistent redacted runtime logging and Arabic issues/solutions diagnostic journal."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import sys
import threading
import traceback
import uuid
from datetime import datetime, timezone
from enum import Enum
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from src.infra import paths as _paths

_MAX_APP_LOG_BYTES = 5 * 1024 * 1024
_APP_LOG_BACKUP_COUNT = 3
_MAX_EVENTS_LOG_BYTES = 5 * 1024 * 1024
_EVENTS_LOG_BACKUP_COUNT = 3
_MAX_ISSUES_LOG_BYTES = 2 * 1024 * 1024
_MAX_REGISTRY_ENTRIES = 100

_LOG_LOCK = threading.Lock()
_HANDLERS_BY_PATH: dict[str, logging.Logger] = {}
_JSON_LOGGERS_BY_PATH: dict[str, logging.Logger] = {}
_HOOKS_INSTALLED = False
_PREV_SYS_EXCEPTHOOK: Any = None
_PREV_THREADING_EXCEPTHOOK: Any = None

_UUID_RE = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.IGNORECASE)
_HEX_ID_RE = re.compile(r"\b[0-9a-f]{8,}\b", re.IGNORECASE)
_ISO_TS_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?\b")
_WIN_PATH_RE = re.compile(r"[A-Za-z]:\\(?:[^\\/:*?\"<>|\r\n]+\\)*[^\\/:*?\"<>|\r\n]*")
_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"AIza[0-9A-Za-z_\-]{10,}"), "[REDACTED]"),
    (re.compile(r"AQ\.[0-9A-Za-z_.\-]{12,}"), "[REDACTED]"),
    (re.compile(r"sk-or-v1-[0-9a-fA-F]{10,}"), "[REDACTED]"),
    (re.compile(r"gsk_[0-9A-Za-z_\-]{10,}"), "[REDACTED]"),
    (re.compile(r"nvapi-[0-9A-Za-z_\-]{10,}"), "[REDACTED]"),
    (re.compile(r"fai_[0-9A-Za-z_\-]{10,}"), "[REDACTED]"),
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}"), "[REDACTED]"),
    (re.compile(r"enc:(?:dpapi|fernet):[A-Za-z0-9+/=_\-]{8,}"), "[REDACTED]"),
    (re.compile(r"([?&]key=)[^&\s\"']+", re.IGNORECASE), r"\1[REDACTED]"),
    (re.compile(r"(x-goog-api-key['\":\s]+)[^\s'\",}]+", re.IGNORECASE), r"\1[REDACTED]"),
    (re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]{8,}", re.IGNORECASE), r"\1[REDACTED]"),
)


def redact_secrets(text: str) -> str:
    """Strip API keys, Bearer tokens, and encrypted secret blobs before logging."""
    cleaned = str(text or "")
    for pattern, repl in _SECRET_PATTERNS:
        cleaned = pattern.sub(repl, cleaned)
    return cleaned


def diagnose_error(component: str, error_text: str) -> tuple[str, str]:
    """Return (possible_cause_ar, suggested_solution_ar) matched from the error details."""
    haystack = f"{component} {error_text}".lower()

    if any(
        m in haystack
        for m in (
            "generaterequestsperday",
            "per day",
            "per_day",
            "limit: 10",
            "gemini-2.5-flash-tts",
            "gemini-3.8-flash-tts",
            "انتهت الحصة اليومية",
        )
    ):
        return (
            "انتهت الحصة اليومية المجانية لصوت Google AI Studio (10 طلبات يومياً لكل موديل على كل مفتاح).",
            "افتح الإعدادات وأضف مفتاح Google AI Studio احتياطي (المفتاح 2 أو 3 من مشروع آخر في aistudio.google.com) لمضاعفة الحصة والتبديل التلقائي، أو انتظر تجديد الحصة اليومية.",
        )
    if any(
        m in haystack
        for m in (
            "api_key_invalid",
            "unauthenticated",
            "invalid api key",
            "مفتاح google ai studio غير صالح",
        )
    ) or (("401" in haystack or "403" in haystack) and any(p in haystack for p in ("gemini", "google", "keys", "tts"))):
        return (
            "مفتاح Google AI Studio غير صحيح أو منتهي الصلاحية أو غير مفعّل.",
            "افتح الإعدادات -> مفاتيح Google AI Studio وتأكد من نسخ المفتاح الصحيح من aistudio.google.com/apikey ثم اضغط «حفظ المفاتيح».",
        )
    if any(m in haystack for m in ("429", "resource_exhausted", "rate limit", "rate-limit", "quota")):
        return (
            "تم تجاوز حد الطلبات في الدقيقة (RPM) على Google AI Studio مؤقتاً.",
            "انتظر بضع ثوانٍ واضغط «إعادة المحاولة»، أو أضف مفتاح Google AI Studio احتياطي في الإعدادات للتبديل التلقائي.",
        )
    if any(m in haystack for m in ("transcriptsdisabled", "notranscriptfound", "videounavailable", "no playable timestamped transcript")):
        return (
            "الفيديو لا يحتوي على ترجمة نصية إنجليزية (Captions) متاحة أو غير متاح للعامة.",
            "تأكد أن الفيديو عام ويحتوي على ترجمة إنجليزية (ولو تلقائية) على YouTube.",
        )
    if any(
        m in haystack
        for m in (
            "no ai providers are configured",
            "لا يوجد مفتاح google ai studio",
            "gemini_api_key",
        )
    ):
        return (
            "لم يتم إعداد أي مفتاح Google AI Studio (GEMINI_API_KEY).",
            "افتح الإعدادات وأضف مفتاح Google AI Studio المجاني من aistudio.google.com/apikey.",
        )
    if any(m in haystack for m in ("dpapi", "fernet", "decrypt", "secrets")):
        return (
            "تعذّر فك تشفير أحد مفاتيح الـ API المحفوظة (غالباً بسبب نقله من حساب Windows آخر أو تلف ملف .env).",
            "افتح الإعدادات وأعد إدخال مفاتيح الـ API ثم اضغط «حفظ المفاتيح» لإعادة تشفيرها للجهاز الحالي.",
        )
    if any(m in haystack for m in ("reveal", "explorer", "shopenfolderandselectitems", "startfile")):
        return (
            "تعذّر فتح مستكشف ملفات Windows أو تحديد الملف المطلوب.",
            "تأكد أن الملف ما زال موجوداً في مجلد الحفظ وأنك تملك صلاحية فتح المجلد، أو افتح مجلد الحفظ يدوياً من زر «فتح المجلد».",
        )
    if any(m in haystack for m in ("ffmpeg", "ffprobe", "mergeerror", "codec")):
        return (
            "خطأ أثناء فحص أو دمج ملفات الصوت والفيديو عبر FFmpeg/FFprobe.",
            "تحقق من اكتمال تثبيت FFmpeg و FFprobe من زر «فحص وتثبيت الأدوات» في الإعدادات، ثم اضغط «إعادة المحاولة».",
        )
    if any(m in haystack for m in ("yt-dlp", "ytdlp", "downloaderror", "fragment", "timed out", "timeout", "connection")):
        return (
            "بطء أو انقطاع في الاتصال أثناء تحميل الفيديو من YouTube أو تقييد مؤقت.",
            "تأكد من استقرار الإنترنت، أو اختر جودة أقل مؤقتاً، ثم اضغط «إعادة المحاولة».",
        )
    return (
        "حدث خطأ غير متوقع أثناء تنفيذ العملية.",
        "راجع تفاصيل الخطأ الكاملة في ملف logs/app.log وجرّب «إعادة المحاولة».",
    )


def classify_issue_category(component: str, error_text: str) -> str:
    """Return a stable short category tag for grouping and improving recurring issues."""
    haystack = f"{component} {error_text}".lower()

    if any(
        m in haystack
        for m in (
            "generaterequestsperday",
            "per day",
            "per_day",
            "limit: 10",
            "gemini-2.5-flash-tts",
            "gemini-3.8-flash-tts",
            "انتهت الحصة اليومية",
            "paused_quota",
        )
    ):
        return "daily_quota"
    if any(
        m in haystack
        for m in (
            "api_key_invalid",
            "unauthenticated",
            "invalid api key",
            "مفتاح google ai studio غير صالح",
        )
    ) or (("401" in haystack or "403" in haystack) and any(p in haystack for p in ("gemini", "google", "keys", "tts"))):
        return "auth_key"
    if any(m in haystack for m in ("429", "resource_exhausted", "rate limit", "rate-limit", "quota")):
        return "rate_limit"
    if any(
        m in haystack
        for m in ("nocaptionserror", "transcriptsdisabled", "notranscriptfound", "videounavailable", "no playable timestamped transcript")
    ):
        return "no_captions"
    if any(
        m in haystack
        for m in ("no ai providers are configured", "لا يوجد مفتاح google ai studio", "gemini_api_key")
    ):
        return "missing_key"
    if any(m in haystack for m in ("dpapi", "fernet", "decrypt", "secrets")):
        return "secrets_crypto"
    if any(m in haystack for m in ("reveal", "explorer", "shopenfolderandselectitems", "startfile")):
        return "reveal_shell"
    if any(m in haystack for m in ("ffmpeg", "ffprobe", "mergeerror", "codec")):
        return "ffmpeg_media"
    if any(m in haystack for m in ("yt-dlp", "ytdlp", "downloaderror", "fragment", "timed out", "timeout", "connection")):
        return "network_ytdlp"
    if component.lower().startswith("ui_"):
        return "ui_runtime"
    return "unknown"


def _normalize_for_fingerprint(text: str) -> str:
    """Strip ephemeral tokens (UUIDs, hex IDs, timestamps, paths, numbers) to group same root causes."""
    cleaned = redact_secrets(text or "").splitlines()[0] if (text or "").strip() else ""
    cleaned = _ISO_TS_RE.sub("<ts>", cleaned)
    cleaned = _UUID_RE.sub("<uuid>", cleaned)
    cleaned = _WIN_PATH_RE.sub("<path>", cleaned)
    cleaned = _HEX_ID_RE.sub("<hex>", cleaned)
    cleaned = _NUM_RE.sub("<n>", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
    return cleaned[:180]


def issue_fingerprint(component: str, category: str, message: str) -> str:
    """Return a stable 12-char sha1 fingerprint identifying a recurring issue signature."""
    raw = f"{component.strip().lower()}|{category.strip().lower()}|{_normalize_for_fingerprint(message)}"
    return hashlib.sha1(raw.encode("utf-8", errors="ignore")).hexdigest()[:12]


def _resolve_log_paths(
    log_path: Path | None = None,
    issues_path: Path | None = None,
) -> tuple[Path, Path]:
    resolved_app = Path(log_path) if log_path is not None else _paths.get_log_file_path()
    resolved_issues = (
        Path(issues_path)
        if issues_path is not None
        else (resolved_app.parent / "issues.log" if log_path is not None else _paths.get_issues_log_path())
    )
    return resolved_app, resolved_issues


def _resolve_registry_path(issues_log: Path) -> Path:
    if issues_log == _paths.get_issues_log_path():
        return _paths.get_issue_registry_path()
    return issues_log.parent / "issue_registry.json"


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _read_registry_unlocked(registry_path: Path) -> dict[str, dict[str, Any]]:
    if not registry_path.exists():
        return {}
    try:
        raw = json.loads(registry_path.read_text(encoding="utf-8"))
        entries = raw.get("issues") if isinstance(raw, dict) else None
        if isinstance(entries, dict):
            return {str(k): v for k, v in entries.items() if isinstance(v, dict)}
        if isinstance(entries, list):
            return {str(item.get("fingerprint")): item for item in entries if isinstance(item, dict) and item.get("fingerprint")}
    except Exception:
        return {}
    return {}


def _upsert_registry_unlocked(
    registry_path: Path,
    *,
    fingerprint: str,
    component: str,
    category: str,
    message: str,
    context: dict[str, Any] | None,
    tb_tail: str,
    cause_ar: str,
    solution_ar: str,
    ts_iso: str,
) -> dict[str, Any]:
    entries = _read_registry_unlocked(registry_path)
    safe_ctx = _sanitize_json_value(context) if isinstance(context, dict) else {}
    existing = entries.get(fingerprint)
    if existing is not None:
        entry = dict(existing)
        entry["count"] = int(entry.get("count") or 0) + 1
        entry["last_seen"] = ts_iso
        entry["app_version"] = _paths.APP_VERSION
        entry["sample_message"] = message[:400]
        if safe_ctx:
            entry["sample_context"] = safe_ctx
        if tb_tail:
            entry["sample_traceback_tail"] = tb_tail
        entry["cause_ar"] = cause_ar
        entry["solution_ar"] = solution_ar
    else:
        entry = {
            "fingerprint": fingerprint,
            "component": redact_secrets(component),
            "category": category,
            "count": 1,
            "first_seen": ts_iso,
            "last_seen": ts_iso,
            "app_version": _paths.APP_VERSION,
            "sample_message": message[:400],
            "sample_context": safe_ctx,
            "sample_traceback_tail": tb_tail,
            "cause_ar": cause_ar,
            "solution_ar": solution_ar,
        }
    entries[fingerprint] = entry

    if len(entries) > _MAX_REGISTRY_ENTRIES:
        sorted_items = sorted(
            entries.values(),
            key=lambda item: (int(item.get("count") or 0), str(item.get("last_seen") or "")),
            reverse=True,
        )[:_MAX_REGISTRY_ENTRIES]
        entries = {str(item["fingerprint"]): item for item in sorted_items}

    _atomic_write_json(
        registry_path,
        {
            "schema_version": 1,
            "updated_at": ts_iso,
            "issues": entries,
        },
    )
    return entry


def _get_logger(log_path: Path) -> logging.Logger:
    key = str(log_path.resolve())
    with _LOG_LOCK:
        existing = _HANDLERS_BY_PATH.get(key)
        if existing is not None:
            return existing

        log_path.parent.mkdir(parents=True, exist_ok=True)
        logger_name = f"oes_dubber.{abs(hash(key))}"
        logger = logging.getLogger(logger_name)
        logger.setLevel(logging.INFO)
        logger.propagate = False
        if not logger.handlers:
            handler = RotatingFileHandler(
                str(log_path),
                maxBytes=_MAX_APP_LOG_BYTES,
                backupCount=_APP_LOG_BACKUP_COUNT,
                encoding="utf-8",
            )
            formatter = logging.Formatter(
                fmt="%(asctime)s | %(levelname)s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        _HANDLERS_BY_PATH[key] = logger
        return logger


def _get_json_logger(events_path: Path) -> logging.Logger:
    key = str(events_path.resolve())
    with _LOG_LOCK:
        existing = _JSON_LOGGERS_BY_PATH.get(key)
        if existing is not None:
            return existing

        events_path.parent.mkdir(parents=True, exist_ok=True)
        logger_name = f"oes_dubber.events.{abs(hash(key))}"
        logger = logging.getLogger(logger_name)
        logger.setLevel(logging.INFO)
        logger.propagate = False
        if not logger.handlers:
            handler = RotatingFileHandler(
                str(events_path),
                maxBytes=_MAX_EVENTS_LOG_BYTES,
                backupCount=_EVENTS_LOG_BACKUP_COUNT,
                encoding="utf-8",
            )
            handler.setFormatter(logging.Formatter("%(message)s"))
            logger.addHandler(handler)
        _JSON_LOGGERS_BY_PATH[key] = logger
        return logger


def _sanitize_json_value(value: Any) -> Any:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Enum):
        return _sanitize_json_value(value.value)
    if isinstance(value, Path):
        return redact_secrets(str(value))
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, dict):
        return {redact_secrets(str(k)): _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_sanitize_json_value(item) for item in value]
    return redact_secrets(str(value))


def log_json(component: str, event: str, **fields: Any) -> dict[str, Any]:
    """Append a redacted structured JSON line to logs/events.jsonl (rotating 5MB x 3)."""
    record: dict[str, Any] = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "component": redact_secrets(component),
        "event": redact_secrets(event),
    }
    for k, v in fields.items():
        if k in ("ts", "component", "event"):
            continue
        record[redact_secrets(str(k))] = _sanitize_json_value(v)

    try:
        events_path = _paths.get_events_log_path()
        logger = _get_json_logger(events_path)
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
        logger.info(line)
    except Exception:
        pass
    return record


def _format_extra(extra: dict[str, Any] | None) -> str:
    if not extra:
        return ""
    parts = [f"{k}={redact_secrets(str(v))}" for k, v in extra.items()]
    return " | " + ", ".join(parts)


def log_event(
    component: str,
    message: str,
    *,
    level: str = "INFO",
    extra: dict[str, Any] | None = None,
    log_path: Path | None = None,
) -> None:
    """Append a redacted runtime event to logs/app.log."""
    try:
        app_log, _ = _resolve_log_paths(log_path=log_path)
        logger = _get_logger(app_log)
        lvl = getattr(logging, str(level or "INFO").upper(), logging.INFO)
        safe_msg = f"[{component}] {redact_secrets(message)}{_format_extra(extra)}"
        logger.log(lvl, safe_msg)
    except Exception:
        pass


def _rotate_issues_if_needed(issues_path: Path) -> None:
    try:
        if issues_path.exists() and issues_path.stat().st_size > _MAX_ISSUES_LOG_BYTES:
            backup = issues_path.with_name(f"{issues_path.name}.1")
            if backup.exists():
                backup.unlink(missing_ok=True)
            issues_path.replace(backup)
    except Exception:
        pass


def log_issue(
    component: str,
    message: str,
    *,
    exc: BaseException | None = None,
    context: dict[str, Any] | None = None,
    log_path: Path | None = None,
    issues_path: Path | None = None,
) -> dict[str, str]:
    """Record a redacted error in app.log, issues.log, events.jsonl, and issue_registry.json."""
    safe_msg = redact_secrets(message)
    exc_text = ""
    tb_tail = ""
    if exc is not None:
        tb_str = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        exc_text = redact_secrets(tb_str.strip() or f"{type(exc).__name__}: {exc}")
        tail_lines = [line for line in exc_text.splitlines() if line.strip()][-6:]
        tb_tail = "\n".join(tail_lines)[:800]

    combined = f"{safe_msg}\n{exc_text}"
    cause_ar, solution_ar = diagnose_error(component, combined)
    category = classify_issue_category(component, combined)
    fp = issue_fingerprint(component, category, safe_msg)
    ts_iso = datetime.now(timezone.utc).isoformat()

    try:
        app_log, issues_log = _resolve_log_paths(log_path=log_path, issues_path=issues_path)
        log_event(
            component,
            f"{safe_msg}" + (f"\n{exc_text}" if exc_text else ""),
            level="ERROR",
            extra=context,
            log_path=app_log,
        )

        with _LOG_LOCK:
            issues_log.parent.mkdir(parents=True, exist_ok=True)
            _rotate_issues_if_needed(issues_log)
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            ctx_line = f"السياق: {_format_extra(context).lstrip(' |')}\n" if context else ""
            block = (
                "============================================================\n"
                f"الوقت: {ts}\n"
                f"البصمة: {fp} | التصنيف: {category}\n"
                f"المكوّن: {component}\n"
                f"المشكلة: {safe_msg}\n"
                f"{ctx_line}"
                f"السبب المحتمل: {cause_ar}\n"
                f"الحل المقترح: {solution_ar}\n"
            )
            with issues_log.open("a", encoding="utf-8") as fh:
                fh.write(block)
            registry_path = _resolve_registry_path(issues_log)
            _upsert_registry_unlocked(
                registry_path,
                fingerprint=fp,
                component=component,
                category=category,
                message=safe_msg,
                context=context,
                tb_tail=tb_tail,
                cause_ar=cause_ar,
                solution_ar=solution_ar,
                ts_iso=ts_iso,
            )

        if log_path is None and issues_path is None:
            log_json(
                component,
                "issue",
                category=category,
                fingerprint=fp,
                message=safe_msg[:300],
                context=context or {},
            )
    except Exception:
        pass

    return {
        "cause": cause_ar,
        "solution": solution_ar,
        "category": category,
        "fingerprint": fp,
    }


def _tail_lines(path: Path, max_lines: int) -> list[str]:
    if not path.exists() or not path.is_file():
        return []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        return [redact_secrets(line) for line in lines[-max(1, max_lines) :]]
    except Exception:
        return []


def _read_recent_events(events_path: Path, max_lines: int = 80) -> list[dict[str, Any]]:
    raw_lines = _tail_lines(events_path, max_lines)
    parsed: list[dict[str, Any]] = []
    for line in raw_lines:
        try:
            item = json.loads(line)
            if isinstance(item, dict):
                parsed.append(item)
        except Exception:
            continue
    return parsed


def get_issues_summary(
    *,
    max_issues: int = 50,
    issues_path: Path | None = None,
) -> dict[str, Any]:
    """Return aggregated recurring-issue analytics for UI viewing and continuous improvement."""
    resolved_issues = Path(issues_path) if issues_path is not None else _paths.get_issues_log_path()
    registry_path = _resolve_registry_path(resolved_issues)
    with _LOG_LOCK:
        entries = list(_read_registry_unlocked(registry_path).values())

    entries.sort(
        key=lambda item: (int(item.get("count") or 0), str(item.get("last_seen") or "")),
        reverse=True,
    )
    by_category: dict[str, int] = {}
    by_component: dict[str, int] = {}
    total_occurrences = 0
    for item in entries:
        cnt = int(item.get("count") or 1)
        total_occurrences += cnt
        cat = str(item.get("category") or "unknown")
        comp = str(item.get("component") or "unknown")
        by_category[cat] = by_category.get(cat, 0) + cnt
        by_component[comp] = by_component.get(comp, 0) + cnt

    top_category = max(by_category.items(), key=lambda kv: kv[1])[0] if by_category else None
    return {
        "app_version": _paths.APP_VERSION,
        "logs_dir": str(resolved_issues.parent),
        "registry_path": str(registry_path),
        "total_occurrences": total_occurrences,
        "unique_issues": len(entries),
        "top_category": top_category,
        "by_category": dict(sorted(by_category.items(), key=lambda kv: kv[1], reverse=True)),
        "by_component": dict(sorted(by_component.items(), key=lambda kv: kv[1], reverse=True)),
        "top_issues": entries[: max(1, max_issues)],
    }


def build_improvement_report_markdown(
    *,
    max_issues: int = 30,
    issues_path: Path | None = None,
) -> dict[str, Any]:
    """Generate a sanitized Markdown error/improvement report ready for debugging iterations."""
    summary = get_issues_summary(max_issues=max_issues, issues_path=issues_path)
    generated_at = datetime.now(timezone.utc).isoformat()
    lines: list[str] = [
        f"# {_paths.APP_DISPLAY_NAME} — Error & Improvement Report",
        "",
        f"- **Generated:** `{generated_at}`",
        f"- **App Version:** `{summary['app_version']}`",
        f"- **Total Occurrences:** `{summary['total_occurrences']}`",
        f"- **Unique Issues:** `{summary['unique_issues']}`",
        f"- **Top Category:** `{summary['top_category'] or 'none'}`",
        "",
    ]
    if summary["by_category"]:
        lines.append("## Breakdown by Category")
        lines.append("")
        lines.append("| Category | Occurrences |")
        lines.append("| --- | ---: |")
        for cat, cnt in summary["by_category"].items():
            lines.append(f"| `{cat}` | {cnt} |")
        lines.append("")

    if summary["by_component"]:
        lines.append("## Breakdown by Component")
        lines.append("")
        lines.append("| Component | Occurrences |")
        lines.append("| --- | ---: |")
        for comp, cnt in summary["by_component"].items():
            lines.append(f"| `{comp}` | {cnt} |")
        lines.append("")

    lines.append("## Top Recurring Issues")
    lines.append("")
    if not summary["top_issues"]:
        lines.append("_No recorded issues yet._")
    else:
        for idx, item in enumerate(summary["top_issues"], start=1):
            lines.append(
                f"### {idx}. `{item.get('component')}` / `{item.get('category')}` "
                f"(×{item.get('count', 1)}, id: `{item.get('fingerprint')}`)"
            )
            lines.append(f"- **First seen:** `{item.get('first_seen', '')}`")
            lines.append(f"- **Last seen:** `{item.get('last_seen', '')}`")
            lines.append(f"- **Message:** {redact_secrets(str(item.get('sample_message') or ''))}")
            if item.get("sample_context"):
                ctx_str = json.dumps(item["sample_context"], ensure_ascii=False)
                lines.append(f"- **Context:** `{redact_secrets(ctx_str)}`")
            lines.append(f"- **Likely cause (AR):** {item.get('cause_ar', '')}")
            lines.append(f"- **Suggested fix (AR):** {item.get('solution_ar', '')}")
            tb_tail = str(item.get("sample_traceback_tail") or "").strip()
            if tb_tail:
                lines.append("```text")
                lines.append(redact_secrets(tb_tail))
                lines.append("```")
            lines.append("")

    markdown = "\n".join(lines).strip() + "\n"
    return {
        "generated_at": generated_at,
        "total_occurrences": summary["total_occurrences"],
        "unique_issues": summary["unique_issues"],
        "markdown": markdown,
    }


def write_improvement_report(
    *,
    max_issues: int = 30,
    issues_path: Path | None = None,
) -> dict[str, Any]:
    """Build and atomically write logs/improvement_report.md."""
    report = build_improvement_report_markdown(max_issues=max_issues, issues_path=issues_path)
    out_path = (
        Path(issues_path).parent / "improvement_report.md"
        if issues_path is not None
        else _paths.get_improvement_report_path()
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp_path.write_text(report["markdown"], encoding="utf-8")
        os.replace(tmp_path, out_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    report["path"] = str(out_path)
    return report


def clear_logs(
    *,
    log_path: Path | None = None,
    issues_path: Path | None = None,
) -> dict[str, Any]:
    """Safely close cached handlers and clear app.log, issues.log, events.jsonl, and registry."""
    app_log, issues_log = _resolve_log_paths(log_path=log_path, issues_path=issues_path)
    events_log = app_log.parent / "events.jsonl"
    registry_path = _resolve_registry_path(issues_log)

    with _LOG_LOCK:
        for mapping in (_HANDLERS_BY_PATH, _JSON_LOGGERS_BY_PATH):
            for key in list(mapping.keys()):
                if Path(key).parent == app_log.parent.resolve():
                    logger = mapping.pop(key)
                    for handler in list(logger.handlers):
                        try:
                            handler.close()
                        except Exception:
                            pass
                        logger.removeHandler(handler)

        removed: list[str] = []
        for target in (app_log, issues_log, events_log, registry_path):
            for candidate in (
                target,
                target.with_name(f"{target.name}.1"),
                target.with_name(f"{target.name}.2"),
                target.with_name(f"{target.name}.3"),
            ):
                try:
                    if candidate.exists():
                        candidate.unlink()
                        removed.append(candidate.name)
                except Exception:
                    pass
    return {"cleared": True, "removed_files": sorted(set(removed)), "logs_dir": str(app_log.parent)}


def install_global_exception_hooks() -> None:
    """Install idempotent sys/threading excepthooks so uncaught crashes hit the issue journal."""
    global _HOOKS_INSTALLED, _PREV_SYS_EXCEPTHOOK, _PREV_THREADING_EXCEPTHOOK
    if _HOOKS_INSTALLED:
        return
    _HOOKS_INSTALLED = True
    _PREV_SYS_EXCEPTHOOK = sys.excepthook
    _PREV_THREADING_EXCEPTHOOK = threading.excepthook

    def _sys_hook(exc_type: type[BaseException], exc_value: BaseException, exc_tb: Any) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            if _PREV_SYS_EXCEPTHOOK is not None:
                _PREV_SYS_EXCEPTHOOK(exc_type, exc_value, exc_tb)
            return
        log_issue(
            "uncaught_main",
            f"Uncaught {exc_type.__name__}: {exc_value}",
            exc=exc_value,
        )
        if _PREV_SYS_EXCEPTHOOK is not None:
            _PREV_SYS_EXCEPTHOOK(exc_type, exc_value, exc_tb)

    def _thread_hook(args: threading.ExceptHookArgs) -> None:
        if args.exc_type is not None and issubclass(args.exc_type, SystemExit):
            return
        thread_name = args.thread.name if args.thread is not None else "unknown"
        exc_val = args.exc_value
        exc_name = args.exc_type.__name__ if args.exc_type is not None else "Exception"
        log_issue(
            f"thread:{thread_name}",
            f"Uncaught {exc_name} in thread '{thread_name}': {exc_val}",
            exc=exc_val,
            context={"thread": thread_name},
        )
        if _PREV_THREADING_EXCEPTHOOK is not None:
            _PREV_THREADING_EXCEPTHOOK(args)

    sys.excepthook = _sys_hook
    threading.excepthook = _thread_hook


def read_recent_logs(
    *,
    max_lines: int = 120,
    log_path: Path | None = None,
    issues_path: Path | None = None,
) -> dict[str, Any]:
    """Return paths, redacted tail lines, recent JSONL events, and recurring-issue summary."""
    app_log, issues_log = _resolve_log_paths(log_path=log_path, issues_path=issues_path)
    events_log = app_log.parent / "events.jsonl"
    registry_path = _resolve_registry_path(issues_log)
    return {
        "logs_dir": str(app_log.parent),
        "app_log_path": str(app_log),
        "issues_log_path": str(issues_log),
        "events_log_path": str(events_log),
        "issue_registry_path": str(registry_path),
        "app_log_lines": _tail_lines(app_log, max_lines),
        "issues_log_lines": _tail_lines(issues_log, max_lines),
        "events_lines": _read_recent_events(events_log, min(max_lines, 100)),
        "summary": get_issues_summary(max_issues=50, issues_path=issues_log),
    }
