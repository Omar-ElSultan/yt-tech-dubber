"""Persistent redacted runtime logging and Arabic issues/solutions diagnostic journal."""

from __future__ import annotations

import json
import logging
import math
import re
import threading
import traceback
from datetime import datetime, timezone
from enum import Enum
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from src import paths as _paths

_MAX_APP_LOG_BYTES = 5 * 1024 * 1024
_APP_LOG_BACKUP_COUNT = 3
_MAX_EVENTS_LOG_BYTES = 5 * 1024 * 1024
_EVENTS_LOG_BACKUP_COUNT = 3
_MAX_ISSUES_LOG_BYTES = 2 * 1024 * 1024

_LOG_LOCK = threading.Lock()
_HANDLERS_BY_PATH: dict[str, logging.Logger] = {}
_JSON_LOGGERS_BY_PATH: dict[str, logging.Logger] = {}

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
    """Record a redacted error in logs/app.log and append cause+solution to logs/issues.log."""
    safe_msg = redact_secrets(message)
    exc_text = ""
    if exc is not None:
        tb_str = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        exc_text = redact_secrets(tb_str.strip() or f"{type(exc).__name__}: {exc}")

    cause_ar, solution_ar = diagnose_error(component, f"{safe_msg}\n{exc_text}")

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
                f"المكوّن: {component}\n"
                f"المشكلة: {safe_msg}\n"
                f"{ctx_line}"
                f"السبب المحتمل: {cause_ar}\n"
                f"الحل المقترح: {solution_ar}\n"
            )
            with issues_log.open("a", encoding="utf-8") as fh:
                fh.write(block)
    except Exception:
        pass

    return {"cause": cause_ar, "solution": solution_ar}


def _tail_lines(path: Path, max_lines: int) -> list[str]:
    if not path.exists() or not path.is_file():
        return []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        return [redact_secrets(line) for line in lines[-max(1, max_lines) :]]
    except Exception:
        return []


def read_recent_logs(
    *,
    max_lines: int = 120,
    log_path: Path | None = None,
    issues_path: Path | None = None,
) -> dict[str, Any]:
    """Return paths and redacted tail lines for both app.log and issues.log."""
    app_log, issues_log = _resolve_log_paths(log_path=log_path, issues_path=issues_path)
    return {
        "logs_dir": str(app_log.parent),
        "app_log_path": str(app_log),
        "issues_log_path": str(issues_log),
        "app_log_lines": _tail_lines(app_log, max_lines),
        "issues_log_lines": _tail_lines(issues_log, max_lines),
    }
