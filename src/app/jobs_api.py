"""Video probe, batch export/merge jobs, quota preflight, and local library API router."""

from __future__ import annotations

import asyncio
from dataclasses import asdict
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from src.app import AppContext, _media_type_for
from src.media.downloader import DownloadError
from src.pipeline.jobs import delete_library_file, list_library_files, resolve_library_file
from src.domain.models import DownloadMergeRequest, ProviderName
from src.domain.schemas import (
    DownloadMergeJobPayload,
    JobListResponse,
    JobResponse,
    ProbePayload,
    ProbeResponse,
    QuotaPreflightResponse,
)
from src.media.transcript import TranscriptExtractionError
from src.providers.tts import default_voice_for_env


def build_jobs_router(ctx: AppContext) -> APIRouter:
    """Build the FastAPI APIRouter for probing, batch jobs, and local library endpoints."""
    router = APIRouter()

    def _build_job_request(payload: DownloadMergeJobPayload) -> DownloadMergeRequest:
        return DownloadMergeRequest(
            url=payload.url,
            export_kind=payload.export_kind,
            quality_height=payload.quality_height,
            output_format=payload.output_format,
            audio_mix_mode=payload.audio_mix_mode,
            duck_volume_pct=payload.duck_volume_pct,
            embed_subtitles=payload.embed_subtitles,
            provider=ProviderName.GEMINI,
            style=payload.style,
            voice=payload.voice or default_voice_for_env(),
            rate=payload.rate,
            output_dir=ctx.current_output_dir(),
        )

    @router.post("/api/probe", response_model=ProbeResponse)
    async def probe_video(payload: ProbePayload) -> dict[str, Any]:
        try:
            info = await asyncio.to_thread(ctx.probe_fn, payload.url)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except DownloadError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        return {
            "video_id": info.video_id,
            "title": info.title,
            "channel": info.channel,
            "duration": info.duration,
            "thumbnail_url": info.thumbnail_url,
            "has_english_captions": info.has_english_captions,
            "qualities": [
                {
                    "height": q.height,
                    "label": q.label,
                    "fps": q.fps,
                    "ext": q.ext,
                    "vcodec": q.vcodec,
                    "filesize_approx": q.filesize_approx,
                    "format_selector": q.format_selector,
                }
                for q in info.qualities
            ],
        }

    @router.post("/api/jobs/preflight", response_model=QuotaPreflightResponse)
    async def preflight_job(payload: DownloadMergeJobPayload) -> dict[str, Any]:
        req = _build_job_request(payload)
        try:
            result = await asyncio.to_thread(ctx.jobs.preflight, req)
            return asdict(result)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except TranscriptExtractionError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @router.post("/api/jobs", response_model=JobResponse)
    async def create_job(payload: DownloadMergeJobPayload) -> dict[str, Any]:
        req = _build_job_request(payload)
        try:
            return await asyncio.to_thread(ctx.jobs.start_job, req)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/api/jobs", response_model=JobListResponse)
    async def list_jobs() -> dict[str, Any]:
        return {"jobs": ctx.jobs.list_jobs()}

    @router.get("/api/jobs/{job_id}", response_model=JobResponse)
    async def get_job(job_id: str) -> dict[str, Any]:
        item = ctx.jobs.get_job(job_id)
        if item is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        return item

    @router.post("/api/jobs/{job_id}/retry", response_model=JobResponse)
    async def retry_job(job_id: str) -> dict[str, Any]:
        try:
            item = ctx.jobs.retry_job(job_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if item is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        return item

    @router.post("/api/jobs/{job_id}/cancel", response_model=JobResponse)
    async def cancel_job(job_id: str) -> dict[str, Any]:
        item = ctx.jobs.cancel_job(job_id)
        if item is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        return item

    @router.get("/api/library")
    async def list_library() -> dict[str, Any]:
        out_dir = ctx.current_output_dir()
        return {
            "output_dir": str(out_dir),
            "files": list_library_files(out_dir),
        }

    @router.get("/api/library/file/{filename}")
    async def serve_library_file(filename: str) -> FileResponse:
        try:
            path = resolve_library_file(ctx.current_output_dir(), filename)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not path.exists() or not path.is_file():
            raise HTTPException(status_code=404, detail="Library file not found.")
        return FileResponse(path=str(path), media_type=_media_type_for(path))

    @router.delete("/api/library/file/{filename}")
    async def remove_library_file(filename: str) -> dict[str, Any]:
        try:
            deleted = delete_library_file(ctx.current_output_dir(), filename)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not deleted:
            raise HTTPException(status_code=404, detail="Library file not found.")
        return {"deleted": True, "filename": filename}

    return router
