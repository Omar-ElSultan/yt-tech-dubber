"""Command-line interface for yt-tech-dubber (thin client over DownloadJobManager)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Sequence

from src.jobs import DownloadJobManager
from src.models import (
    AUDIO_OUTPUT_FORMATS,
    ArabicStyle,
    DEFAULT_SPEECH_RATE,
    DownloadMergeRequest,
    ExportKind,
    JobStage,
    OutputFormat,
    ProviderName,
    VOICE_PRESETS,
)
from src.realtime import LiveSessionManager
from src.tts import default_voice_for_env, format_speech_rate

_FORMAT_CHOICES: tuple[str, ...] = (
    OutputFormat.MP3.value,
    OutputFormat.M4A.value,
    OutputFormat.WAV.value,
    OutputFormat.OPUS.value,
    OutputFormat.MP4.value,
    OutputFormat.MKV.value,
    OutputFormat.WEBM.value,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="yt-tech-dubber",
        description="Export YouTube videos with synced Arabic technical dubbing via Google AI Studio.",
    )
    parser.add_argument(
        "url",
        help="YouTube video URL (watch, youtu.be, shorts, embed, live) or 11-char video ID.",
    )
    parser.add_argument(
        "--format",
        dest="output_format",
        choices=_FORMAT_CHOICES,
        default=OutputFormat.MP3.value,
        help="Output format: audio (mp3, m4a, wav, opus) or video (mp4, mkv, webm). Default: mp3.",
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
        "--voice",
        default=None,
        help=f"Google AI Studio voice ID. Available: {', '.join(VOICE_PRESETS.keys())}.",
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
        help="Directory where exported outputs are saved. Default: outputs/.",
    )
    return parser


def parse_request(argv: Sequence[str] | None = None) -> DownloadMergeRequest:
    args = build_parser().parse_args(argv)
    output_format = OutputFormat(args.output_format)
    export_kind = (
        ExportKind.AUDIO_DUBBED
        if output_format in AUDIO_OUTPUT_FORMATS
        else ExportKind.VIDEO_DUBBED
    )
    return DownloadMergeRequest(
        url=args.url,
        export_kind=export_kind,
        output_format=output_format,
        provider=ProviderName.GEMINI,
        style=ArabicStyle(args.style),
        voice=args.voice or default_voice_for_env(),
        rate=format_speech_rate(args.rate),
        output_dir=args.output_dir,
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    job_manager: DownloadJobManager | None = None,
    poll_interval: float = 1.0,
) -> int:
    try:
        request = parse_request(argv)
    except ValueError as exc:
        print(f"Argument error: {exc}", file=sys.stderr)
        return 2

    owned_session_manager: LiveSessionManager | None = None
    manager = job_manager
    if manager is None:
        owned_session_manager = LiveSessionManager(
            cache_root=request.output_dir / "_live_cache"
        )
        manager = DownloadJobManager(session_manager=owned_session_manager)

    job_id: str | None = None
    try:
        try:
            started = manager.start_job(request)
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

        job_id = str(started["job_id"])
        last_line: tuple[str, int, str] | None = None

        while True:
            job = manager.get_job(job_id)
            if job is None:
                print(f"Error: Job '{job_id}' disappeared.", file=sys.stderr)
                return 1

            stage = str(job.get("stage", ""))
            pct = int(round(float(job.get("progress", 0.0)) * 100))
            message = str(job.get("message", ""))
            line_key = (stage, pct, message)
            if line_key != last_line:
                print(f"{stage} {pct}% {message}", flush=True)
                last_line = line_key

            if stage == JobStage.DONE.value:
                print("\n--- Export Summary ---")
                if job.get("title"):
                    print(f"Title     : {job['title']}")
                if job.get("video_id"):
                    print(f"Video ID  : {job['video_id']}")
                if job.get("output_path"):
                    print(f"Output    : {job['output_path']}")
                if job.get("srt_path"):
                    print(f"Subtitles : {job['srt_path']}")
                if job.get("script_path"):
                    print(f"Script    : {job['script_path']}")
                return 0

            if stage == JobStage.ERROR.value:
                err_msg = job.get("error") or message or "Export failed."
                print(f"Error: {err_msg}", file=sys.stderr)
                return 1

            if stage == JobStage.CANCELLED.value:
                print("Cancelled.", file=sys.stderr)
                return 130

            if poll_interval > 0:
                time.sleep(poll_interval)
    except KeyboardInterrupt:
        if job_id is not None:
            try:
                manager.cancel_job(job_id)
            except Exception:
                pass
        print("\nCancelled by user.", file=sys.stderr)
        return 130
    finally:
        if owned_session_manager is not None:
            manager.close_all()
            owned_session_manager.close_all()


if __name__ == "__main__":
    raise SystemExit(main())
