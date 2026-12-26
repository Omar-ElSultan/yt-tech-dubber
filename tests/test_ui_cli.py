"""Smoke and behavior tests for the CLI and Gradio 6 Web UI."""

from __future__ import annotations

from pathlib import Path

import gradio as gr
import pytest

from app import _run_dubbing_stream, build_app
from cli import main as cli_main
from cli import parse_request
from src.llm_router import LLMRouter
from src.models import ArabicStyle, DubbingMode, ProviderName
from src.pipeline import DubbingPipeline
from tests.conftest import FakeCommunicate, FakeProvider, FakeSnippet


def _make_stub_pipeline() -> DubbingPipeline:
    class FakeApi:
        def fetch(self, video_id: str, languages=("en",)):
            return [FakeSnippet(text="Prompt routing with RAG.")]

    return DubbingPipeline(
        router=LLMRouter(
            providers={
                "groq": FakeProvider(
                    "groq",
                    "llama-3.3-70b-versatile",
                    ["شرح مبسط عن Prompt و RAG."],
                )
            }
        ),
        transcript_api_cls=FakeApi,
        http_get_json=lambda url, timeout: {"title": "Prompt RAG"},
        communicator_factory=FakeCommunicate,
    )


def test_cli_parse_request_accepts_dialect_alias_and_normalizes_rate() -> None:
    req = parse_request(
        [
            "https://youtu.be/dQw4w9WgXcQ",
            "--provider",
            "groq",
            "--mode",
            "summary",
            "--dialect",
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
    code = cli_main(
        ["https://youtu.be/dQw4w9WgXcQ", "--output-dir", str(tmp_path)],
        pipeline=_make_stub_pipeline(),
    )
    captured = capsys.readouterr()

    assert code == 0
    assert "Prompt RAG" in captured.out
    assert (tmp_path / "Prompt_RAG_dQw4w9WgXcQ.txt").exists()
    assert (tmp_path / "Prompt_RAG_dQw4w9WgXcQ.mp3").exists()


def test_cli_main_returns_exit_code_2_on_invalid_args_and_1_on_runtime_error() -> None:
    assert cli_main(["https://youtu.be/dQw4w9WgXcQ", "--rate", "+99%"]) == 2
    assert cli_main(["https://youtu.be/dQw4w9WgXcQ", "--max-chunk-chars", "0"]) == 2
    assert cli_main(["https://vimeo.com/12345"], pipeline=_make_stub_pipeline()) == 1


def test_gradio_ui_builds_cleanly_with_gradio_6_schema() -> None:
    demo = build_app()
    assert isinstance(demo, gr.Blocks)

    files = [c for c in demo.blocks.values() if isinstance(c, gr.File)]
    audios = [c for c in demo.blocks.values() if isinstance(c, gr.Audio)]
    rtl_boxes = [c for c in demo.blocks.values() if isinstance(c, gr.Textbox) and getattr(c, "rtl", False)]

    assert len(files) == 1
    assert files[0].file_count == "multiple"
    assert files[0].interactive is False

    assert len(audios) == 1
    assert audios[0].type == "filepath"
    assert audios[0].interactive is False

    assert len(rtl_boxes) == 1
    assert rtl_boxes[0].interactive is False
    assert "copy" in (rtl_boxes[0].buttons or [])


def test_gradio_stream_yields_progress_and_final_outputs(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    progress_calls: list[tuple[float, str | None]] = []

    def fake_progress(val: float, desc: str | None = None) -> None:
        progress_calls.append((val, desc))

    updates = list(
        _run_dubbing_stream(
            url="https://youtu.be/dQw4w9WgXcQ",
            provider="auto",
            mode="full",
            style="egyptian",
            tts_engine="auto",
            voice="ar-EG-ShakirNeural",
            speed_pct=5,
            progress=fake_progress,  # type: ignore[arg-type]
            pipeline_factory=_make_stub_pipeline,
        )
    )

    assert len(updates) >= 3
    status_md, audio_path, script_text, file_list = updates[-1]
    assert "Prompt RAG" in status_md
    assert Path(audio_path).exists()
    assert script_text == "شرح مبسط عن Prompt و RAG."
    assert len(file_list) == 2
    assert all(Path(p).exists() for p in file_list)
    assert progress_calls[-1][0] == 1.0


def test_gradio_stream_raises_error_on_blank_url() -> None:
    with pytest.raises(gr.Error):
        list(
            _run_dubbing_stream(
                url="   ",
                provider="auto",
                mode="full",
                style="egyptian",
                tts_engine="auto",
                voice="ar-EG-ShakirNeural",
                speed_pct=5,
                progress=lambda *_a, **_k: None,  # type: ignore[arg-type]
            )
        )
