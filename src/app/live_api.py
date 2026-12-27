"""Real-time synced live dubbing session API router (Chrome Extension & Studio Live Watch)."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.app import AppContext, _media_type_for
from src.models import ArabicStyle, DEFAULT_SPEECH_RATE, ProviderName, TranscriptCue
from src.transcript import TranscriptExtractionError


class CuePayload(BaseModel):
    text: str
    start: float = Field(ge=0.0)
    duration: float = Field(default=0.0, ge=0.0)


class CreateSessionPayload(BaseModel):
    url: str = Field(..., min_length=3)
    provider: str | None = None
    style: ArabicStyle = ArabicStyle.EGYPTIAN
    tts_engine: str | None = None
    voice: str = ""
    rate: int | str = DEFAULT_SPEECH_RATE
    start_time: float = Field(default=0.0, ge=0.0)
    title: str | None = None
    cues: list[CuePayload] | None = None


def build_live_router(ctx: AppContext) -> APIRouter:
    """Build the FastAPI APIRouter for v1 real-time synced live dubbing endpoints."""
    router = APIRouter()

    @router.post("/api/sessions")
    async def create_session(payload: CreateSessionPayload) -> dict[str, Any]:
        provided_cues = (
            [
                TranscriptCue(text=c.text.strip(), start=c.start, duration=c.duration)
                for c in payload.cues
                if c.text and c.text.strip()
            ]
            if payload.cues
            else None
        )
        try:
            session = await asyncio.to_thread(
                ctx.session_manager.create_or_get_session,
                url=payload.url,
                provider=ProviderName.GEMINI,
                style=payload.style,
                voice=payload.voice or None,
                rate=payload.rate,
                start_time=payload.start_time,
                cues=provided_cues,
                title=payload.title,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except TranscriptExtractionError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        return {
            "session_id": session.session_id,
            "video_id": session.video_id,
            "title": session.title,
            "total_segments": len(session.segments),
            "duration": session.total_duration,
            "style": session.style.value,
            "voice": session.voice,
            "rate": session.rate,
            "segments": [
                {
                    "index": seg.index,
                    "start": seg.start,
                    "end": seg.end,
                    "duration": seg.duration,
                    "text": seg.text,
                }
                for seg in session.segments
            ],
        }

    @router.get("/api/sessions/{session_id}/status")
    async def session_status(session_id: str) -> dict[str, Any]:
        session = ctx.session_manager.get_session(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Live dubbing session not found.")
        return session.status_snapshot()

    @router.post("/api/sessions/{session_id}/prefetch")
    async def prefetch_segments(
        session_id: str,
        start_index: int | None = Query(default=None, ge=0),
        time_sec: float | None = Query(default=None, ge=0.0),
        count: int = Query(default=3, ge=1, le=8),
    ) -> dict[str, Any]:
        session = ctx.session_manager.get_session(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Live dubbing session not found.")

        if start_index is None:
            start_index = session.find_segment_index_for_time(time_sec or 0.0)
        queued = session.prefetch(start_index, count=count)
        return {"session_id": session_id, "start_index": start_index, "queued": queued}

    @router.get("/api/sessions/{session_id}/segments/{index}")
    async def get_segment_metadata(session_id: str, index: int) -> dict[str, Any]:
        session = ctx.session_manager.get_session(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Live dubbing session not found.")
        try:
            dubbed = await asyncio.to_thread(session.get_segment, index)
        except IndexError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except TimeoutError as exc:
            raise HTTPException(status_code=504, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        return {
            "index": dubbed.index,
            "start": dubbed.start,
            "end": dubbed.end,
            "source_text": dubbed.source_text,
            "arabic_text": dubbed.arabic_text,
            "audio_url": f"/api/sessions/{session_id}/segments/{index}/audio",
            "audio_duration": dubbed.audio_duration,
            "provider": dubbed.provider,
        }

    @router.get("/api/sessions/{session_id}/segments/{index}/audio")
    async def get_segment_audio(session_id: str, index: int) -> FileResponse:
        session = ctx.session_manager.get_session(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Live dubbing session not found.")
        try:
            dubbed = await asyncio.to_thread(session.get_segment, index)
        except IndexError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except TimeoutError as exc:
            raise HTTPException(status_code=504, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        media_type = _media_type_for(dubbed.audio_path)
        return FileResponse(
            path=str(dubbed.audio_path),
            media_type=media_type,
            headers={"Cache-Control": "public, max-age=3600"},
        )

    return router
