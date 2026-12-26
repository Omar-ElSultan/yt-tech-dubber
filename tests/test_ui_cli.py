"""Smoke and behavior tests for the CLI and Gradio 6 Web UI."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import gradio as gr

from app import build_app
from cli import main as cli_main
from cli import parse_request
from src.llm_router import LLMRouter
from src.models import ArabicStyle, DubbingMode, ProviderName
from src.pipeline import DubbingPipeline


def test_cli_parse_request_accepts_flags_and_normalizes_rate() -> None:
    req = parse_request(
        [
            "https://youtu.be/dQw4w9WgXcQ",
            "--provider",
            "groq",
            "--mode",
            "summary",
            "--style",
            "msa",
            "--voice",
            "ar-SA-HamedNeural",
            "--rate",
            "10%",
        ]
    )
    assert req.provider == ProviderName.GROQ
    assert req.mode == DubbingMode.SUMMARY
    assert req.style == ArabicStyle.MSA
    assert req.voice == "ar-SA-HamedNeural"
    assert req.rate == "+10%"


def test_cli_main_runs_pipeline_and_exits_zero(tmp_path: Path, capsys) -> None:
    @dataclass
    class FakeSnippet:
        text: str

    class FakeApi:
        def fetch(self, video_id: str, languages=("en",)):
            return [FakeSnippet(text="Prompt routing with RAG.")]

    class FakeProvider:
        name = "groq"
        model = "llama-3.3-70b-versatile"

        def generate(self, system_prompt: str, user_prompt: str) -> str:
            return "شرح مبسط عن Prompt و RAG."

    class FakeCommunicate:
        def __init__(self, text: str, voice: str, *, rate: str = "+0%") -> None:
            pass

        def save_sync(self, path: str) -> None:
            Path(path).write_bytes(b"MP3")

    pipeline = DubbingPipeline(
        router=LLMRouter(providers={"groq": FakeProvider()}),
        transcript_api_cls=FakeApi,
        http_get_json=lambda url, timeout: {"title": "Prompt RAG"},
        communicator_factory=FakeCommunicate,
    )

    code = cli_main(
        ["https://youtu.be/dQw4w9WgXcQ", "--output-dir", str(tmp_path)],
        pipeline=pipeline,
    )
    captured = capsys.readouterr()

    assert code == 0
    assert "Prompt RAG" in captured.out
    assert (tmp_path / "Prompt_RAG_dQw4w9WgXcQ.txt").exists()
    assert (tmp_path / "Prompt_RAG_dQw4w9WgXcQ.mp3").exists()


def test_gradio_ui_builds_cleanly() -> None:
    demo = build_app()
    assert isinstance(demo, gr.Blocks)
