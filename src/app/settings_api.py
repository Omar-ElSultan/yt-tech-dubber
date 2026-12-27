"""Health, system configuration, encrypted API keys, dependencies, and logs router."""

from __future__ import annotations

import asyncio
import json
import os
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from src.app import ALLOWED_API_KEY_VARS, AppContext, STUDIO_CONFIG_FILENAME
from src.diagnostics import (
    build_improvement_report_markdown,
    clear_logs,
    get_issues_summary,
    log_event,
    log_issue,
    read_recent_logs,
    write_improvement_report,
)
from src.jobs import resolve_library_file
from src.llm_router import RouterConfig
from src.models import ProviderName
from src.paths import (
    APP_DISPLAY_NAME,
    APP_SLUG,
    APP_VERSION,
    get_chrome_extension_dir,
)
from src.secrets_store import (
    SECRET_ENV_VARS,
    encryption_backend_name,
    get_gemini_api_keys,
    is_encrypted_value,
    read_env_encryption_map,
    update_encrypted_env_file,
)
from src.tts import default_voice_for_env, list_voice_choices

_SECRET_KEY_VARS = SECRET_ENV_VARS


class SystemConfigPayload(BaseModel):
    output_dir: str = Field(..., min_length=1)


class RevealPayload(BaseModel):
    filename: str | None = None
    open_folder: bool = False


class SystemKeysPayload(BaseModel):
    values: dict[str, str] = Field(default_factory=dict)
    clear: list[str] = Field(default_factory=list)


class ClientErrorPayload(BaseModel):
    source: str = Field(default="window", max_length=64)
    message: str = Field(..., min_length=1, max_length=1000)
    stack: str = Field(default="", max_length=4000)
    url: str = Field(default="", max_length=500)
    line: int | None = None
    col: int | None = None
    context: dict[str, Any] = Field(default_factory=dict)


def _mask_key_value(name: str, value: str) -> str:
    cleaned = (value or "").strip()
    if not cleaned:
        return ""
    if name not in _SECRET_KEY_VARS:
        return cleaned
    if len(cleaned) <= 8:
        return "*" * len(cleaned)
    return f"{cleaned[:4]}...{cleaned[-3:]}"


def _read_keys_status(env_path: Path) -> dict[str, Any]:
    enc_map = read_env_encryption_map(env_path)
    keys_info: dict[str, dict[str, Any]] = {}
    for var in ALLOWED_API_KEY_VARS:
        raw = (os.environ.get(var) or "").strip()
        is_secret = var in _SECRET_KEY_VARS
        keys_info[var] = {
            "configured": bool(raw),
            "masked": _mask_key_value(var, raw),
            "is_secret": is_secret,
            "encrypted": bool(enc_map.get(var, False)) if is_secret else False,
        }
    return {
        "keys": keys_info,
        "env_path": str(env_path),
        "encryption_backend": encryption_backend_name(),
        "configured_key_count": len(get_gemini_api_keys(load_env=False)),
    }


def _update_env_file(env_path: Path, updates: dict[str, str], clears: set[str]) -> None:
    """Atomically update or remove allowlisted keys in .env with at-rest encryption for secrets."""
    update_encrypted_env_file(
        env_path,
        updates,
        clears,
        secret_keys=_SECRET_KEY_VARS,
    )


def _load_persisted_output_dir(default_dir: Path) -> Path:
    cfg_path = default_dir / STUDIO_CONFIG_FILENAME
    if cfg_path.exists():
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            saved = str(data.get("output_dir") or "").strip()
            if saved:
                candidate = Path(saved).expanduser().resolve()
                if candidate.exists() and candidate.is_dir():
                    return candidate
        except Exception:
            pass
    return default_dir.resolve()


def _persist_output_dir(default_dir: Path, chosen: Path) -> None:
    try:
        default_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = default_dir / STUDIO_CONFIG_FILENAME
        cfg_path.write_text(
            json.dumps({"output_dir": str(chosen)}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass


def build_settings_router(ctx: AppContext) -> APIRouter:
    """Build the FastAPI APIRouter for health, config, keys, deps, logs, and reveal actions."""
    router = APIRouter()

    @router.get("/api/health")
    async def health() -> dict[str, Any]:
        cfg = RouterConfig.from_env()
        configured = [p.value for p in cfg.configured_providers()]
        dep_report = await asyncio.to_thread(ctx.deps.get_snapshot)
        tools_by_id = {t["id"]: t for t in dep_report.get("tools", [])}
        return {
            "status": "ok",
            "app": APP_SLUG,
            "name": APP_DISPLAY_NAME,
            "version": APP_VERSION,
            "default_voice": default_voice_for_env(),
            "voices": [{"label": label, "id": vid} for label, vid in list_voice_choices()],
            "configured_providers": configured,
            "configured_key_count": cfg.configured_key_count(),
            "providers": [ProviderName.GEMINI.value],
            "output_dir": str(ctx.current_output_dir()),
            "ffmpeg_available": bool(tools_by_id.get("ffmpeg", {}).get("installed")),
            "ffprobe_available": bool(tools_by_id.get("ffprobe", {}).get("installed")),
            "ytdlp_available": bool(tools_by_id.get("ytdlp", {}).get("installed")),
            "all_deps_ready": bool(dep_report.get("all_ready")),
            "missing_deps": dep_report.get("missing_ids", []),
            "usage_ledger": ctx.active_gateway.ledger.snapshot(),
        }

    @router.get("/api/system/config")
    async def get_system_config() -> dict[str, Any]:
        return {"output_dir": str(ctx.current_output_dir())}

    @router.post("/api/system/config")
    async def update_system_config(payload: SystemConfigPayload) -> dict[str, Any]:
        raw = payload.output_dir.strip()
        if not raw:
            raise HTTPException(status_code=400, detail="Output directory cannot be empty.")
        candidate = Path(raw).expanduser().resolve()
        probe_file = candidate / f".ytd_write_test_{uuid.uuid4().hex}"
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            probe_file.write_text("ok", encoding="utf-8")
            probe_file.unlink(missing_ok=True)
        except Exception as exc:
            probe_file.unlink(missing_ok=True)
            raise HTTPException(
                status_code=400,
                detail=f"Output directory is not writable: {exc}",
            ) from exc
        ctx.set_output_dir(candidate)
        ctx.jobs.load_manifests_from_disk(candidate)
        return {"output_dir": str(candidate)}

    @router.post("/api/system/pick-folder")
    async def pick_folder() -> dict[str, Any]:
        selected, err = await asyncio.to_thread(ctx.pick_folder_fn, ctx.current_output_dir())
        if err:
            return {"path": None, "error": err}
        return {"path": selected}

    @router.get("/api/system/keys")
    async def get_system_keys() -> dict[str, Any]:
        return _read_keys_status(ctx.env_path_fn())

    @router.post("/api/system/keys")
    async def update_system_keys(payload: SystemKeysPayload) -> dict[str, Any]:
        allowed = set(ALLOWED_API_KEY_VARS)
        updates: dict[str, str] = {}
        for k, v in (payload.values or {}).items():
            if k not in allowed:
                raise HTTPException(status_code=400, detail=f"Unsupported key variable: {k}")
            cleaned = str(v or "").strip()
            if "\n" in cleaned or "\r" in cleaned:
                raise HTTPException(status_code=400, detail=f"Invalid characters in {k}")
            if k in _SECRET_KEY_VARS and is_encrypted_value(cleaned):
                raise HTTPException(status_code=400, detail="Enter the raw API key, not an encrypted blob.")
            if cleaned:
                updates[k] = cleaned

        clears: set[str] = set()
        for k in payload.clear or []:
            if k not in allowed:
                raise HTTPException(status_code=400, detail=f"Unsupported key variable: {k}")
            clears.add(k)
            updates.pop(k, None)

        env_path = ctx.env_path_fn()
        try:
            _update_env_file(env_path, updates, clears)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Failed to save API keys: {exc}") from exc

        for k in clears:
            os.environ.pop(k, None)
        for k, v in updates.items():
            os.environ[k] = v

        log_event(
            "keys",
            "Updated encrypted API keys",
            extra={
                "updated": sorted(updates.keys()),
                "cleared": sorted(clears),
                "backend": encryption_backend_name(),
            },
        )

        # Force live sessions, gateway cooldowns/keys & router lookup to pick up newly saved keys cleanly
        ctx.active_gateway.reset()
        ctx.session_manager.close_all()
        cfg = RouterConfig.from_env(load_dotenv_file=False)
        status = _read_keys_status(env_path)
        status["configured_providers"] = [p.value for p in cfg.configured_providers()]
        status["default_voice"] = default_voice_for_env()
        return status

    @router.get("/api/system/logs")
    async def get_system_logs(max_lines: int = Query(default=150, ge=10, le=500)) -> dict[str, Any]:
        return await asyncio.to_thread(read_recent_logs, max_lines=max_lines)

    @router.get("/api/system/issues/summary")
    async def get_system_issues_summary(
        max_issues: int = Query(default=50, ge=1, le=100),
    ) -> dict[str, Any]:
        return await asyncio.to_thread(get_issues_summary, max_issues=max_issues)

    @router.get("/api/system/issues/report")
    async def get_system_issues_report(
        max_issues: int = Query(default=30, ge=1, le=100),
    ) -> dict[str, Any]:
        return await asyncio.to_thread(build_improvement_report_markdown, max_issues=max_issues)

    @router.post("/api/system/issues/report")
    async def save_system_issues_report(
        max_issues: int = Query(default=30, ge=1, le=100),
    ) -> dict[str, Any]:
        return await asyncio.to_thread(write_improvement_report, max_issues=max_issues)

    @router.post("/api/system/logs/clear")
    async def clear_system_logs() -> dict[str, Any]:
        return await asyncio.to_thread(clear_logs)

    @router.post("/api/system/client-error")
    async def report_client_error(payload: ClientErrorPayload) -> dict[str, Any]:
        source = (payload.source or "window").strip() or "window"
        ctx_data: dict[str, Any] = {
            "source": source,
            "url": payload.url[:300],
        }
        if payload.line is not None:
            ctx_data["line"] = payload.line
        if payload.col is not None:
            ctx_data["col"] = payload.col
        if payload.context:
            for k, v in list(payload.context.items())[:10]:
                ctx_data[str(k)[:40]] = str(v)[:200]
        msg = payload.message.strip()
        if payload.stack.strip():
            stack_tail = "\n".join(payload.stack.strip().splitlines()[:6])
            msg = f"{msg}\n{stack_tail}"
        result = await asyncio.to_thread(
            log_issue,
            f"ui_{source}",
            msg,
            context=ctx_data,
        )
        return {"logged": True, "fingerprint": result.get("fingerprint"), "category": result.get("category")}

    @router.post("/api/system/open-logs-folder")
    async def open_logs_folder() -> dict[str, Any]:
        logs_dir = ctx.logs_dir_fn()
        logs_dir.mkdir(parents=True, exist_ok=True)
        try:
            await asyncio.to_thread(ctx.reveal_fn, logs_dir, is_folder=True)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"تعذّر فتح مجلد السجلات: {exc}") from exc
        return {"ok": True, "path": str(logs_dir)}

    @router.get("/api/system/dependencies")
    async def get_dependencies() -> dict[str, Any]:
        return await asyncio.to_thread(ctx.deps.get_snapshot)

    @router.post("/api/system/dependencies/install")
    async def install_dependencies() -> dict[str, Any]:
        return await asyncio.to_thread(ctx.deps.start_install_missing)

    @router.post("/api/system/dependencies/cancel")
    async def cancel_dependencies() -> dict[str, Any]:
        return await asyncio.to_thread(ctx.deps.cancel)

    @router.post("/api/system/open-extension-folder")
    async def open_extension_folder() -> dict[str, Any]:
        ext_dir = get_chrome_extension_dir()
        if not ext_dir.exists():
            raise HTTPException(status_code=404, detail="chrome_extension folder not found.")
        try:
            await asyncio.to_thread(ctx.reveal_fn, ext_dir, is_folder=True)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"تعذّر فتح مجلد إضافة Chrome: {exc}") from exc
        return {"ok": True, "path": str(ext_dir)}

    @router.post("/api/system/reveal")
    async def reveal_path(payload: RevealPayload) -> dict[str, Any]:
        out_dir = ctx.current_output_dir()
        if payload.open_folder or not payload.filename:
            out_dir.mkdir(parents=True, exist_ok=True)
            try:
                await asyncio.to_thread(ctx.reveal_fn, out_dir, is_folder=True)
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"تعذّر فتح مجلد الحفظ: {exc}") from exc
            return {"ok": True, "path": str(out_dir)}
        try:
            target = resolve_library_file(out_dir, payload.filename)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail="File not found.")
        try:
            await asyncio.to_thread(ctx.reveal_fn, target, is_folder=False)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"تعذّر فتح موقع الملف: {exc}") from exc
        return {"ok": True, "path": str(target)}

    return router
