"""Sleek local Gradio 6 Web UI for yt-tech-dubber."""

from __future__ import annotations

import queue
import threading
from pathlib import Path
from typing import Any, Callable, Iterator

import gradio as gr

from src.llm_router import (
    DEFAULT_FREEAI_MODEL,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GROQ_MODEL,
    DEFAULT_NVIDIA_MODEL,
    DEFAULT_OPENROUTER_MODEL,
    RouterConfig,
)
from src.models import (
    ArabicStyle,
    DEFAULT_SPEECH_RATE_PCT,
    DubbingMode,
    DubbingOutput,
    DubbingRequest,
    MAX_SPEECH_RATE_PCT,
    MIN_SPEECH_RATE_PCT,
    PipelineStage,
    ProgressUpdate,
    ProviderName,
    TTSEngine,
)
from src.pipeline import DubbingPipeline
from src.tts import default_voice_for_env, format_speech_rate, list_voice_choices

APP_CSS = """
.arabic-script textarea {
    direction: rtl;
    text-align: right;
    font-size: 1.05rem;
    line-height: 1.85;
}
.status-banner {
    padding: 0.75rem 1rem;
    border-radius: 10px;
    border: 1px solid var(--border-color-primary);
    background: var(--background-fill-secondary);
}
"""

_PROVIDER_CHOICES: list[tuple[str, str]] = [
    ("Auto-Fallback (Recommended)", ProviderName.AUTO.value),
    (f"Google Gemini ({DEFAULT_GEMINI_MODEL})", ProviderName.GEMINI.value),
    (f"Groq ({DEFAULT_GROQ_MODEL})", ProviderName.GROQ.value),
    (f"NVIDIA NIM ({DEFAULT_NVIDIA_MODEL})", ProviderName.NVIDIA.value),
    (f"OpenRouter ({DEFAULT_OPENROUTER_MODEL})", ProviderName.OPENROUTER.value),
    (f"FreeAI ({DEFAULT_FREEAI_MODEL})", ProviderName.FREEAI.value),
    ("Custom OpenAI-Compatible Endpoint", ProviderName.CUSTOM.value),
]

_MODE_CHOICES: list[tuple[str, str]] = [
    ("Full Translation (Complete Technical Details)", DubbingMode.FULL.value),
    ("Audio Summary (Structured Breakdown, No Filler)", DubbingMode.SUMMARY.value),
]

_STYLE_CHOICES: list[tuple[str, str]] = [
    ("Egyptian Tech Arabic (عامية مصرية منظمة)", ArabicStyle.EGYPTIAN.value),
    ("Clean Modern Standard Arabic (فصحى بسيطة)", ArabicStyle.MSA.value),
]

_TTS_ENGINE_CHOICES: list[tuple[str, str]] = [
    ("Auto — Gemini Studio TTS (Egyptian/MSA) -> Edge Fallback", TTSEngine.AUTO.value),
    ("Gemini Native TTS (Best Egyptian Arabic + English Terms)", TTSEngine.GEMINI.value),
    ("Edge TTS (Free, No Key Required — Best with MSA)", TTSEngine.EDGE.value),
]


def _configured_providers_badge() -> str:
    cfg = RouterConfig.from_env()
    configured = [p.value for p in cfg.configured_providers()]
    if not configured:
        return (
            "**Active AI Providers:** None detected in `.env`. "
            "Copy `.env.example` to `.env` and add at least one free API key."
        )
    formatted = " -> ".join(f"`{name}`" for name in configured)
    return f"**Active Fallback Chain:** {formatted}"


def _format_step_status(stage: PipelineStage, message: str) -> str:
    stages = [
        (PipelineStage.FETCHING, "1. Fetching"),
        (PipelineStage.TRANSLATING, "2. Translating"),
        (PipelineStage.SYNTHESIZING, "3. Generating Audio"),
    ]
    order = {
        PipelineStage.IDLE: -1,
        PipelineStage.FETCHING: 0,
        PipelineStage.TRANSLATING: 1,
        PipelineStage.SYNTHESIZING: 2,
        PipelineStage.DONE: 3,
    }
    current_idx = order[stage]

    pills: list[str] = []
    for key, label in stages:
        idx = order[key]
        if current_idx > idx or stage == PipelineStage.DONE:
            pills.append(f"[Done] {label}")
        elif current_idx == idx:
            pills.append(f"**>> {label}**")
        else:
            pills.append(label)

    return f"{'  |  '.join(pills)}\n\n{message}"


def _run_dubbing_stream(
    url: str,
    provider: str,
    mode: str,
    style: str,
    tts_engine: str,
    voice: str,
    speed_pct: int,
    progress: gr.Progress = gr.Progress(),
    *,
    pipeline_factory: Callable[[], DubbingPipeline] = DubbingPipeline,
) -> Iterator[tuple[Any, Any, Any, Any]]:
    if not (url or "").strip():
        raise gr.Error("Please paste a valid YouTube URL first.")

    rate_str = format_speech_rate(int(speed_pct))
    request = DubbingRequest(
        url=url.strip(),
        provider=ProviderName(provider),
        mode=DubbingMode(mode),
        style=ArabicStyle(style),
        tts_engine=TTSEngine(tts_engine),
        voice=voice,
        rate=rate_str,
        output_dir=Path("outputs"),
    )

    events: queue.Queue[ProgressUpdate | DubbingOutput | Exception] = queue.Queue()

    def _worker() -> None:
        try:
            pipeline = pipeline_factory()
            output = pipeline.run(request, on_progress=events.put)
            events.put(output)
        except Exception as exc:
            events.put(exc)

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()

    progress(0.02, desc="Starting yt-tech-dubber...")
    yield (
        _format_step_status(PipelineStage.FETCHING, "Starting dubbing pipeline..."),
        gr.skip(),
        gr.skip(),
        gr.skip(),
    )

    while True:
        item = events.get()
        if isinstance(item, ProgressUpdate):
            progress(item.progress, desc=item.message)
            if item.stage != PipelineStage.DONE:
                yield (
                    _format_step_status(item.stage, item.message),
                    gr.skip(),
                    gr.skip(),
                    gr.skip(),
                )
        elif isinstance(item, Exception):
            raise gr.Error(str(item))
        else:
            output: DubbingOutput = item
            providers_line = ", ".join(output.providers_used)
            fallback_note = ""
            if output.failures:
                unique_failed = ", ".join(dict.fromkeys(f.provider for f in output.failures))
                fallback_note = f"\n- **Auto-Fallback recovered from:** {unique_failed}"

            summary_md = (
                f"{_format_step_status(PipelineStage.DONE, f'Completed: **{output.source_video.title}**')}\n"
                f"- **Video ID:** `{output.source_video.video_id}`\n"
                f"- **Provider(s) Used:** `{providers_line}`{fallback_note}\n"
                f"- **Saved Files:** `{output.audio_path}` & `{output.script_path}`"
            )
            progress(1.0, desc="Done!")
            yield (
                summary_md,
                str(output.audio_path),
                output.script_text,
                [str(output.audio_path), str(output.script_path)],
            )
            break


def build_app() -> gr.Blocks:
    """Construct the Gradio 6 application without starting a server."""
    with gr.Blocks(title="Omar ElSultan dubber — Arabic Tech YouTube Dubbing") as demo:
        gr.Markdown(
            "# Omar ElSultan dubber v2.1\n"
            "Convert English technical & AI YouTube videos into natural spoken Arabic podcast audio "
            "while keeping every English technical term intact.\n\n"
            "> **Desktop App:** Install `OmarElSultanDubber-v2.1-Setup.exe` or run `python desktop_app.py` "
            "for Live Synced Watching, multi-quality Download & Dub Merge (`MP4`/`MKV`/`WEBM`/`MP3`/`M4A`/`WAV`/`OPUS`), "
            "Local Library, automatic tool installation, and Chrome Extension backend."
        )
        provider_badge = gr.Markdown(_configured_providers_badge())

        with gr.Row():
            with gr.Column(scale=5):
                url_input = gr.Textbox(
                    label="YouTube URL",
                    placeholder="https://www.youtube.com/watch?v=... or https://youtu.be/...",
                    lines=1,
                )
                provider_dropdown = gr.Dropdown(
                    label="AI Provider",
                    choices=_PROVIDER_CHOICES,
                    value=ProviderName.AUTO.value,
                )
                mode_radio = gr.Radio(
                    label="Dubbing Mode",
                    choices=_MODE_CHOICES,
                    value=DubbingMode.FULL.value,
                )
                style_radio = gr.Radio(
                    label="Arabic Style",
                    choices=_STYLE_CHOICES,
                    value=ArabicStyle.EGYPTIAN.value,
                )
                tts_engine_dropdown = gr.Dropdown(
                    label="TTS Voice Engine",
                    choices=_TTS_ENGINE_CHOICES,
                    value=TTSEngine.AUTO.value,
                )
                voice_dropdown = gr.Dropdown(
                    label="Arabic Neural Voice",
                    choices=list_voice_choices(),
                    value=default_voice_for_env(),
                )
                speed_slider = gr.Slider(
                    label="Speech Speed (%)",
                    minimum=MIN_SPEECH_RATE_PCT,
                    maximum=MAX_SPEECH_RATE_PCT,
                    step=5,
                    value=DEFAULT_SPEECH_RATE_PCT,
                    info=f"Range: {MIN_SPEECH_RATE_PCT}% to +{MAX_SPEECH_RATE_PCT}% (default: +{DEFAULT_SPEECH_RATE_PCT}%)",
                )
                run_button = gr.Button("Generate Arabic Dub", variant="primary", size="lg")

            with gr.Column(scale=7):
                status_box = gr.Markdown(
                    value=_format_step_status(
                        PipelineStage.IDLE,
                        "Ready. Paste a YouTube URL and click **Generate Arabic Dub**.",
                    ),
                    elem_classes=["status-banner"],
                )
                audio_player = gr.Audio(
                    label="Generated Arabic Audio (MP3)",
                    type="filepath",
                    interactive=False,
                    buttons=["download"],
                )
                script_output = gr.Textbox(
                    label="Cleaned Arabic Dubbing Script (Plain Text)",
                    lines=14,
                    rtl=True,
                    interactive=False,
                    buttons=["copy"],
                    elem_classes=["arabic-script"],
                )
                downloads = gr.File(
                    label="Download Output Files (.mp3 & .txt)",
                    file_count="multiple",
                    interactive=False,
                )

        demo.load(fn=_configured_providers_badge, outputs=[provider_badge])

        run_button.click(
            fn=_run_dubbing_stream,
            inputs=[
                url_input,
                provider_dropdown,
                mode_radio,
                style_radio,
                tts_engine_dropdown,
                voice_dropdown,
                speed_slider,
            ],
            outputs=[status_box, audio_player, script_output, downloads],
        )

    return demo


def main() -> None:
    demo = build_app()
    demo.launch(
        theme=gr.themes.Soft(),
        css=APP_CSS,
    )


if __name__ == "__main__":
    main()
