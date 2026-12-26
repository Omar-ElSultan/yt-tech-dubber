"""End-to-end tests at the unified pipeline and multi-chunk translation seam (src/pipeline.py)."""

from __future__ import annotations

from pathlib import Path

from src.llm_router import LLMRouter, ProviderRateLimitError
from src.models import (
    ArabicStyle,
    DubbingMode,
    DubbingRequest,
    PipelineStage,
    ProgressUpdate,
    ProviderName,
)
from src.pipeline import DubbingPipeline, translate_chunks
from tests.conftest import FakeCommunicate, FakeProvider, FakeSnippet


def test_translate_chunks_demotes_rate_limited_provider_across_remaining_chunks() -> None:
    # Chunk 1 hits 429 on Gemini -> falls back to Groq.
    # Chunks 2 & 3 should go straight to Groq without hammering Gemini again!
    gemini = FakeProvider(
        "gemini",
        "gemini-2.5-flash",
        [ProviderRateLimitError("429 quota exceeded")],
    )
    groq = FakeProvider(
        "groq",
        "llama-3.3-70b-versatile",
        [
            "**الجزء الأول** عن `AI Agents`.",
            "- الجزء الثاني عن `Docker`.",
            "الجزء الثالث عن `MCP`.",
        ],
    )
    router = LLMRouter(providers={"gemini": gemini, "groq": groq})

    progress_events: list[tuple[int, int, str]] = []
    script, providers_used, failures = translate_chunks(
        router=router,
        chunks=["Chunk 1.", "Chunk 2.", "Chunk 3."],
        mode=DubbingMode.FULL,
        style=ArabicStyle.EGYPTIAN,
        preferred_provider=ProviderName.GEMINI,
        on_chunk_progress=lambda i, total, provider: progress_events.append((i, total, provider)),
    )

    assert len(gemini.calls) == 1  # Not hammered on chunks 2 and 3!
    assert len(groq.calls) == 3
    assert len(failures) == 1
    assert providers_used == ("groq",)
    assert progress_events == [(1, 3, "groq"), (2, 3, "groq"), (3, 3, "groq")]
    assert "*" not in script and "`" not in script
    assert "AI Agents" in script and "Docker" in script and "MCP" in script


def test_translate_chunks_runs_synthesis_pass_and_emits_callback_for_multi_chunk_summary() -> None:
    groq = FakeProvider(
        "groq",
        "llama-3.3-70b-versatile",
        [
            "ملخص الجزء الأول عن Prompt و RAG.",
            "ملخص الجزء الثاني عن Model Routing.",
            "الملخص النهائي الشامل عن Prompt و RAG و Model Routing.",
        ],
    )
    router = LLMRouter(providers={"groq": groq})
    synthesis_notified = False

    def _on_synth() -> None:
        nonlocal synthesis_notified
        synthesis_notified = True

    script, providers_used, _ = translate_chunks(
        router=router,
        chunks=["Chunk 1.", "Chunk 2."],
        mode=DubbingMode.SUMMARY,
        style=ArabicStyle.MSA,
        preferred_provider=ProviderName.GROQ,
        on_synthesizing_summary=_on_synth,
    )

    assert synthesis_notified is True
    assert len(groq.calls) == 3
    assert script == "الملخص النهائي الشامل عن Prompt و RAG و Model Routing."
    assert providers_used == ("groq",)


def test_pipeline_runs_fetching_translating_synthesizing_and_persists_outputs(tmp_path: Path) -> None:
    class FakeTranscriptApi:
        def fetch(self, video_id: str, languages=("en",)):
            return [FakeSnippet(text="MCP makes AI Agents work with local CLI workflows.")]

    router = LLMRouter(
        providers={
            "gemini": FakeProvider(
                "gemini",
                "gemini-2.5-flash",
                ["**النهارده** هنتكلم عن `MCP` و `AI Agents` مع `CLI` Workflow."],
            )
        }
    )

    pipeline = DubbingPipeline(
        router=router,
        transcript_api_cls=FakeTranscriptApi,
        http_get_json=lambda url, timeout: {"title": "MCP Agents Explained"},
        communicator_factory=FakeCommunicate,
    )

    updates: list[ProgressUpdate] = []
    request = DubbingRequest(
        url="https://youtu.be/dQw4w9WgXcQ",
        provider=ProviderName.AUTO,
        mode=DubbingMode.FULL,
        style=ArabicStyle.EGYPTIAN,
        voice="ar-EG-ShakirNeural",
        rate="+5%",
        output_dir=tmp_path,
    )

    output = pipeline.run(request, on_progress=updates.append)

    stages = [u.stage for u in updates]
    assert PipelineStage.FETCHING in stages
    assert PipelineStage.TRANSLATING in stages
    assert PipelineStage.SYNTHESIZING in stages
    assert stages[-1] == PipelineStage.DONE

    assert output.source_video.video_id == "dQw4w9WgXcQ"
    assert output.source_video.title == "MCP Agents Explained"
    assert output.script_path.exists()
    assert output.audio_path.exists()
    assert "*" not in output.script_text
    assert "`" not in output.script_text
    assert "MCP" in output.script_text
    assert "AI Agents" in output.script_text
    assert output.providers_used == ("gemini",)
