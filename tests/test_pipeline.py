"""End-to-end tests at the unified pipeline seam (src/pipeline.py)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.llm_router import LLMRouter
from src.models import (
    ArabicStyle,
    DubbingMode,
    DubbingRequest,
    ProgressUpdate,
    ProviderName,
)
from src.pipeline import DubbingPipeline


class _StubProvider:
    def __init__(self, name: str, model: str, text: str) -> None:
        self.name = name
        self.model = model
        self._text = text

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        return self._text


class _StubCommunicate:
    def __init__(self, text: str, voice: str, *, rate: str = "+0%") -> None:
        self.text = text
        self.voice = voice
        self.rate = rate

    def save_sync(self, path: str) -> None:
        Path(path).write_bytes(b"FAKE-MP3-BYTES")


def test_pipeline_runs_fetching_translating_synthesizing_and_persists_outputs(tmp_path: Path) -> None:
    @dataclass
    class FakeSnippet:
        text: str

    class FakeTranscriptApi:
        def fetch(self, video_id: str, languages=("en",)):
            return [FakeSnippet(text="MCP makes AI Agents work with local CLI workflows.")]

    router = LLMRouter(
        providers={
            "gemini": _StubProvider(
                "gemini",
                "gemini-2.5-flash",
                "**النهارده** هنتكلم عن `MCP` و `AI Agents` مع `CLI` Workflow.",
            )
        }
    )

    pipeline = DubbingPipeline(
        router=router,
        transcript_api_cls=FakeTranscriptApi,
        http_get_json=lambda url, timeout: {"title": "MCP Agents Explained"},
        communicator_factory=_StubCommunicate,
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
    assert "fetching" in stages
    assert "translating" in stages
    assert "synthesizing" in stages
    assert stages[-1] == "done"

    assert output.source_video.video_id == "dQw4w9WgXcQ"
    assert output.source_video.title == "MCP Agents Explained"
    assert output.script_path.exists()
    assert output.audio_path.exists()
    assert "*" not in output.script_text
    assert "`" not in output.script_text
    assert "MCP" in output.script_text
    assert "AI Agents" in output.script_text
    assert output.providers_used == ("gemini",)
