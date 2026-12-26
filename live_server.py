"""Local FastAPI server powering Real-Time Synced YouTube Dubbing (Live Player + Chrome Extension)."""

from __future__ import annotations

import argparse
import asyncio
import os
import threading
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from src.llm_router import RouterConfig
from src.models import (
    ArabicStyle,
    DEFAULT_SPEECH_RATE,
    ProviderName,
    TTSEngine,
    TranscriptCue,
)
from src.realtime import LiveSessionManager
from src.transcript import TranscriptExtractionError
from src.tts import default_voice_for_env, list_voice_choices

DEFAULT_LIVE_HOST = "127.0.0.1"
DEFAULT_LIVE_PORT = 8765
WEB_PLAYER_PATH = Path(__file__).resolve().parent / "web" / "player.html"


class CuePayload(BaseModel):
    text: str
    start: float = Field(ge=0.0)
    duration: float = Field(default=0.0, ge=0.0)


class CreateSessionPayload(BaseModel):
    url: str = Field(..., min_length=3)
    provider: ProviderName = ProviderName.AUTO
    style: ArabicStyle = ArabicStyle.EGYPTIAN
    tts_engine: TTSEngine = TTSEngine.AUTO
    voice: str = ""
    rate: int | str = DEFAULT_SPEECH_RATE
    start_time: float = Field(default=0.0, ge=0.0)
    title: str | None = None
    cues: list[CuePayload] | None = None


def create_live_app(manager: LiveSessionManager | None = None) -> FastAPI:
    """Create the FastAPI app for live synced dubbing without starting uvicorn."""
    session_manager = manager or LiveSessionManager()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        session_manager.close_all()

    app = FastAPI(
        title="yt-tech-dubber Live Server",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.session_manager = session_manager

    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=(
            r"^(https://(www\.|m\.)?youtube\.com"
            r"|http://(127\.0\.0\.1|localhost)(:\d+)?"
            r"|chrome-extension://[a-z0-9]+)$"
        ),
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def add_private_network_header(request: Request, call_next: Any):
        response = await call_next(request)
        response.headers["Access-Control-Allow-Private-Network"] = "true"
        return response

    @app.get("/", response_class=HTMLResponse)
    @app.get("/player", response_class=HTMLResponse)
    async def serve_live_player() -> HTMLResponse:
        if not WEB_PLAYER_PATH.exists():
            raise HTTPException(status_code=500, detail="web/player.html not found.")
        return HTMLResponse(WEB_PLAYER_PATH.read_text(encoding="utf-8"))

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        cfg = RouterConfig.from_env()
        configured = [p.value for p in cfg.configured_providers()]
        return {
            "status": "ok",
            "default_voice": default_voice_for_env(),
            "voices": [{"label": label, "id": vid} for label, vid in list_voice_choices()],
            "configured_providers": configured,
            "providers": [p.value for p in ProviderName],
        }

    @app.post("/api/sessions")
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
                session_manager.create_or_get_session,
                url=payload.url,
                provider=payload.provider,
                style=payload.style,
                tts_engine=payload.tts_engine,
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

    @app.get("/api/sessions/{session_id}/status")
    async def session_status(session_id: str) -> dict[str, Any]:
        session = session_manager.get_session(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Live dubbing session not found.")
        return session.status_snapshot()

    @app.post("/api/sessions/{session_id}/prefetch")
    async def prefetch_segments(
        session_id: str,
        start_index: int | None = Query(default=None, ge=0),
        time_sec: float | None = Query(default=None, ge=0.0),
        count: int = Query(default=3, ge=1, le=8),
    ) -> dict[str, Any]:
        session = session_manager.get_session(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Live dubbing session not found.")

        if start_index is None:
            start_index = session.find_segment_index_for_time(time_sec or 0.0)
        queued = session.prefetch(start_index, count=count)
        return {"session_id": session_id, "start_index": start_index, "queued": queued}

    @app.get("/api/sessions/{session_id}/segments/{index}")
    async def get_segment_metadata(session_id: str, index: int) -> dict[str, Any]:
        session = session_manager.get_session(session_id)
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

    @app.get("/api/sessions/{session_id}/segments/{index}/audio")
    async def get_segment_audio(session_id: str, index: int) -> FileResponse:
        session = session_manager.get_session(session_id)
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

        media_type = "audio/wav" if dubbed.audio_path.suffix.lower() == ".wav" else "audio/mpeg"
        return FileResponse(
            path=str(dubbed.audio_path),
            media_type=media_type,
            headers={"Cache-Control": "public, max-age=3600"},
        )

    return app


app = create_live_app()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="live_server.py",
        description="Run the local yt-tech-dubber Real-Time Synced YouTube Dubbing server.",
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("YT_DUBBER_LIVE_HOST", DEFAULT_LIVE_HOST),
        help=f"Bind host (default: {DEFAULT_LIVE_HOST}).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("YT_DUBBER_LIVE_PORT", str(DEFAULT_LIVE_PORT))),
        help=f"Bind port (default: {DEFAULT_LIVE_PORT}).",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        help="Automatically open the Local Live Synced Player in your browser.",
    )
    args = parser.parse_args(argv)

    url = f"http://{args.host}:{args.port}"
    print(f"\n[yt-tech-dubber Live Server] Running at {url}")
    print(f"  - Local Live Synced Player : {url}")
    print("  - Chrome Extension Backend : Ready (load 'chrome_extension/' in chrome://extensions)\n")

    if args.open:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
