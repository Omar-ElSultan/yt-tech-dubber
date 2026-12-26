"""Unified dubbing pipeline shared by the Gradio Web UI and CLI."""

from __future__ import annotations

from typing import Any, Callable

from src.llm_router import LLMRouter
from src.models import (
    ArabicStyle,
    DubbingMode,
    DubbingOutput,
    DubbingRequest,
    PipelineStage,
    ProgressUpdate,
    ProviderFailure,
    ProviderName,
    TranslationResult,
)
from src.prompts import build_synthesis_prompts, build_translation_prompts
from src.sanitizer import sanitize_for_tts
from src.transcript import chunk_transcript, load_source_video
from src.tts import save_dubbing_output


def translate_chunks(
    router: LLMRouter,
    chunks: list[str],
    mode: DubbingMode,
    style: ArabicStyle,
    *,
    preferred_provider: ProviderName | str = ProviderName.AUTO,
    on_chunk_progress: Callable[[int, int, str], None] | None = None,
    on_synthesizing_summary: Callable[[], None] | None = None,
) -> tuple[str, tuple[str, ...], tuple[ProviderFailure, ...]]:
    """Translate Transcript Chunks, demote failed providers within a run, stitch, and sanitize."""
    if not chunks:
        raise ValueError("Cannot translate an empty transcript.")

    translated_chunks: list[str] = []
    providers_used: list[str] = []
    all_failures: list[ProviderFailure] = []
    seen_failure_keys: set[tuple[str, str]] = set()
    demoted: list[str] = []

    def _record_result(result: TranslationResult) -> None:
        if result.provider not in providers_used:
            providers_used.append(result.provider)
        for failure in result.failures:
            key = (failure.provider, failure.error)
            if key not in seen_failure_keys:
                seen_failure_keys.add(key)
                all_failures.append(failure)
            if failure.provider not in demoted:
                demoted.append(failure.provider)

    total = len(chunks)
    for idx, chunk in enumerate(chunks, start=1):
        sys_prompt, usr_prompt = build_translation_prompts(
            chunk=chunk,
            mode=mode,
            style=style,
            chunk_index=idx,
            total_chunks=total,
        )
        result = router.generate(
            sys_prompt,
            usr_prompt,
            preferred_provider=preferred_provider,
            demoted_providers=demoted,
        )
        translated_chunks.append(result.text)
        _record_result(result)
        if on_chunk_progress is not None:
            on_chunk_progress(idx, total, result.provider)

    if mode == DubbingMode.SUMMARY and len(translated_chunks) > 1:
        if on_synthesizing_summary is not None:
            on_synthesizing_summary()
        synth_sys, synth_usr = build_synthesis_prompts(translated_chunks, style=style)
        synth_result = router.generate(
            synth_sys,
            synth_usr,
            preferred_provider=preferred_provider,
            demoted_providers=demoted,
        )
        raw_script = synth_result.text
        _record_result(synth_result)
    else:
        raw_script = "\n\n".join(text.strip() for text in translated_chunks if text.strip())

    clean_script = sanitize_for_tts(raw_script)
    return clean_script, tuple(providers_used), tuple(all_failures)


class DubbingPipeline:
    """Orchestrates Fetching -> Translating -> Generating Audio with live progress callbacks."""

    def __init__(
        self,
        *,
        router: LLMRouter | None = None,
        transcript_api_cls: Any = None,
        http_get_json: Callable[[str, float], dict[str, Any]] | None = None,
        communicator_factory: Callable[..., Any] | None = None,
        gemini_tts_client: Any = None,
    ) -> None:
        self._router = router
        self._transcript_api_cls = transcript_api_cls
        self._http_get_json = http_get_json
        self._communicator_factory = communicator_factory
        self._gemini_tts_client = gemini_tts_client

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
        def _emit(stage: PipelineStage, message: str, progress: float) -> None:
            if on_progress is not None:
                on_progress(ProgressUpdate(stage=stage, message=message, progress=progress))

        # 1. Fetching
        _emit(PipelineStage.FETCHING, "Fetching YouTube video metadata and English transcript...", 0.08)
        source_video = load_source_video(
            request.url,
            api_cls=self._transcript_api_cls,
            http_get_json=self._http_get_json,
        )
        chunks = chunk_transcript(source_video.transcript, max_chars=request.max_chunk_chars)
        _emit(
            PipelineStage.FETCHING,
            f"Fetched '{source_video.title}' ({len(chunks)} chunk{'s' if len(chunks) != 1 else ''}).",
            0.20,
        )

        # 2. Translating
        _emit(
            PipelineStage.TRANSLATING,
            f"Translating {len(chunks)} chunk(s) into {request.style.value.upper()} ({request.mode.value})...",
            0.25,
        )
        router = self._get_router()

        def _chunk_progress(idx: int, total: int, provider_name: str) -> None:
            pct = 0.25 + (0.50 * (idx / max(total, 1)))
            _emit(
                PipelineStage.TRANSLATING,
                f"Translated chunk {idx}/{total} via {provider_name}.",
                pct,
            )

        def _summary_synthesis_progress() -> None:
            _emit(
                PipelineStage.TRANSLATING,
                "Synthesizing final cohesive Arabic Audio Summary...",
                0.80,
            )

        script_text, providers_used, failures = translate_chunks(
            router=router,
            chunks=chunks,
            mode=request.mode,
            style=request.style,
            preferred_provider=request.provider,
            on_chunk_progress=_chunk_progress,
            on_synthesizing_summary=_summary_synthesis_progress,
        )

        # 3. Generating Audio
        _emit(
            PipelineStage.SYNTHESIZING,
            f"Generating Arabic MP3 audio ({request.tts_engine.value}: {request.voice}, {request.rate})...",
            0.85,
        )
        script_path, audio_path = save_dubbing_output(
            script_text=script_text,
            title=source_video.title,
            video_id=source_video.video_id,
            output_dir=request.output_dir,
            voice=request.voice,
            rate=request.rate,
            tts_engine=request.tts_engine,
            style=request.style,
            communicator_factory=self._communicator_factory,
            gemini_client=self._gemini_tts_client,
        )

        _emit(
            PipelineStage.DONE,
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
