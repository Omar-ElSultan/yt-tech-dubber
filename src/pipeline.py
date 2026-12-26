"""Unified dubbing pipeline shared by the Gradio Web UI and CLI."""

from __future__ import annotations

from typing import Any, Callable

from src.llm_router import LLMRouter
from src.models import DubbingOutput, DubbingRequest, ProgressUpdate
from src.transcript import chunk_transcript, load_source_video
from src.tts import save_dubbing_output


class DubbingPipeline:
    """Orchestrates Fetching -> Translating -> Generating Audio with live progress callbacks."""

    def __init__(
        self,
        *,
        router: LLMRouter | None = None,
        transcript_api_cls: Any = None,
        http_get_json: Callable[[str, float], dict[str, Any]] | None = None,
        communicator_factory: Callable[..., Any] | None = None,
    ) -> None:
        self._router = router
        self._transcript_api_cls = transcript_api_cls
        self._http_get_json = http_get_json
        self._communicator_factory = communicator_factory

    def _get_router(self) -> LLMRouter:
        if self._router is None:
            self._router = LLMRouter.from_env()
        return self._router

    def run(
        self,
        request: DubbingRequest,
        *,
        on_progress: Callable[[ProgressUpdate], None] | None = None,
    ) -> DubbingOutput:
        def _emit(stage: str, message: str, progress: float) -> None:
            if on_progress is not None:
                on_progress(ProgressUpdate(stage=stage, message=message, progress=progress))

        # 1. Fetching
        _emit("fetching", "Fetching YouTube video metadata and English transcript...", 0.08)
        source_video = load_source_video(
            request.url,
            api_cls=self._transcript_api_cls,
            http_get_json=self._http_get_json,
        )
        chunks = chunk_transcript(source_video.transcript, max_chars=request.max_chunk_chars)
        _emit(
            "fetching",
            f"Fetched '{source_video.title}' ({len(chunks)} chunk{'s' if len(chunks) != 1 else ''}).",
            0.20,
        )

        # 2. Translating
        _emit(
            "translating",
            f"Translating {len(chunks)} chunk(s) into {request.style.value.upper()} ({request.mode.value})...",
            0.25,
        )
        router = self._get_router()

        def _chunk_progress(idx: int, total: int, provider_name: str) -> None:
            pct = 0.25 + (0.55 * (idx / max(total, 1)))
            _emit(
                "translating",
                f"Translated chunk {idx}/{total} via {provider_name}.",
                pct,
            )

        script_text, providers_used, failures = router.translate_chunks(
            chunks=chunks,
            mode=request.mode,
            style=request.style,
            preferred_provider=request.provider,
            on_progress=_chunk_progress,
        )

        # 3. Generating Audio
        _emit(
            "synthesizing",
            f"Generating Arabic MP3 audio with {request.voice} ({request.rate})...",
            0.85,
        )
        script_path, audio_path = save_dubbing_output(
            script_text=script_text,
            title=source_video.title,
            video_id=source_video.video_id,
            output_dir=request.output_dir,
            voice=request.voice,
            rate=request.rate,
            communicator_factory=self._communicator_factory,
        )

        _emit(
            "done",
            f"Done! Saved audio & script for '{source_video.title}'.",
            1.0,
        )
        return DubbingOutput(
            source_video=source_video,
            script_text=script_text,
            script_path=script_path,
            audio_path=audio_path,
            providers_used=providers_used,
            failures=failures,
        )
