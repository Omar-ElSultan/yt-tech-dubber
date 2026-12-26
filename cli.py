"""Command-line interface for yt-tech-dubber."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from src.models import (
    ArabicStyle,
    DEFAULT_SPEECH_RATE,
    DubbingMode,
    DubbingRequest,
    ProgressUpdate,
    ProviderName,
    TTSEngine,
    VOICE_PRESETS,
)
from src.pipeline import DubbingPipeline
from src.tts import default_voice_for_env, format_speech_rate


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="yt-tech-dubber",
        description="Convert English technical/AI YouTube videos into natural Arabic audio.",
    )
    parser.add_argument(
        "url",
        help="YouTube video URL (watch, youtu.be, shorts, embed, live) or 11-char video ID.",
    )
    parser.add_argument(
        "--provider",
        choices=[p.value for p in ProviderName],
        default=ProviderName.AUTO.value,
        help="Primary AI provider (automatic fallback chain runs on error/429). Default: auto.",
    )
    parser.add_argument(
        "--mode",
        choices=[m.value for m in DubbingMode],
        default=DubbingMode.FULL.value,
        help="Dubbing mode: full (complete translation) or summary (structured audio breakdown).",
    )
    parser.add_argument(
        "--style",
        "--dialect",
        dest="style",
        choices=[s.value for s in ArabicStyle],
        default=ArabicStyle.EGYPTIAN.value,
        help="Arabic style / dialect: egyptian (عامية مصرية منظمة) or msa (فصحى بسيطة).",
    )
    parser.add_argument(
        "--tts-engine",
        choices=[e.value for e in TTSEngine],
        default=TTSEngine.AUTO.value,
        help="TTS engine: auto (Gemini Studio -> Edge fallback), gemini, or edge. Default: auto.",
    )
    parser.add_argument(
        "--voice",
        default=None,
        help=f"Voice ID (Gemini: Charon/Orus/Puck/Kore/Aoede; Edge: ar-EG-*/ar-SA-*/ar-AE-*). Available: {', '.join(VOICE_PRESETS.keys())}.",
    )
    parser.add_argument(
        "--rate",
        default=DEFAULT_SPEECH_RATE,
        help="Speech rate between -10%% and +30%% (e.g. +5%%, -5%%, +15%%). Default: +5%%.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory where .txt and .mp3 outputs are saved. Default: outputs/.",
    )
    parser.add_argument(
        "--max-chunk-chars",
        type=int,
        default=6000,
        help="Maximum characters per Transcript Chunk (positive integer). Default: 6000.",
    )
    return parser


def parse_request(argv: Sequence[str] | None = None) -> DubbingRequest:
    args = build_parser().parse_args(argv)
    if args.max_chunk_chars <= 0:
        raise ValueError("--max-chunk-chars must be a positive integer.")
    return DubbingRequest(
        url=args.url,
        provider=ProviderName(args.provider),
        mode=DubbingMode(args.mode),
        style=ArabicStyle(args.style),
        tts_engine=TTSEngine(args.tts_engine),
        voice=args.voice or default_voice_for_env(),
        rate=format_speech_rate(args.rate),
        output_dir=args.output_dir,
        max_chunk_chars=args.max_chunk_chars,
    )


def _print_progress(update: ProgressUpdate) -> None:
    pct = int(update.progress * 100)
    print(f"[{pct:3d}% | {update.stage.value.upper()}] {update.message}", flush=True)


def main(argv: Sequence[str] | None = None, *, pipeline: DubbingPipeline | None = None) -> int:
    try:
        request = parse_request(argv)
    except ValueError as exc:
        print(f"Argument error: {exc}", file=sys.stderr)
        return 2

    runner = pipeline or DubbingPipeline()
    try:
        output = runner.run(request, on_progress=_print_progress)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print("\n--- Output Summary ---")
    print(f"Title     : {output.source_video.title}")
    print(f"Video ID  : {output.source_video.video_id}")
    print(f"Providers : {', '.join(output.providers_used)}")
    if output.failures:
        unique_failed = ", ".join(
            dict.fromkeys(
                f"{f.provider} ({'429' if f.is_rate_limit else 'err'})"
                for f in output.failures
            )
        )
        print(f"Fallbacks : {unique_failed}")
    print(f"Script    : {output.script_path}")
    print(f"Audio     : {output.audio_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
