"""Unit and real-FFmpeg integration tests for timeline assembly, SRT, and muxing."""

from __future__ import annotations

import shutil
import subprocess
import threading
import wave
from pathlib import Path

import numpy as np
import pytest

from src.media.merger import (
    AlignReport,
    MergeCancelledError,
    TIMELINE_SAMPLE_RATE,
    build_aligned_dub_track,
    export_dubbed_audio,
    format_srt_timestamp,
    generate_srt,
    merge_video_and_dub,
    probe_media_streams,
    remux_video_container,
)
from src.domain.models import AudioMixMode, DubbedSegment, OutputFormat


def _write_tone_wav(path: Path, duration_sec: float, freq_hz: float = 440.0, amp: float = 0.5) -> Path:
    t = np.linspace(0.0, duration_sec, int(TIMELINE_SAMPLE_RATE * duration_sec), endpoint=False)
    samples = (np.sin(2.0 * np.pi * freq_hz * t) * (32767.0 * amp)).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(TIMELINE_SAMPLE_RATE)
        wf.writeframes(samples.tobytes())
    return path


def _make_synthetic_mp4(path: Path, duration_sec: float = 3.0) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=duration={duration_sec}:size=320x180:rate=15",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=220:duration={duration_sec}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return path


def test_format_srt_timestamp_and_generate_srt(tmp_path: Path) -> None:
    assert format_srt_timestamp(0.0) == "00:00:00,000"
    assert format_srt_timestamp(65.432) == "00:01:05,432"
    assert format_srt_timestamp(3723.005) == "01:02:03,005"

    seg_a = DubbedSegment(
        index=0,
        start=0.5,
        end=2.0,
        source_text="Intro",
        arabic_text="أهلاً بيكم في شرح MCP.",
        audio_path=tmp_path / "a.wav",
        audio_duration=1.2,
        provider="gemini",
    )
    seg_b = DubbedSegment(
        index=1,
        start=2.5,
        end=4.0,
        source_text="Next",
        arabic_text="هنا بنربط AI Agents.",
        audio_path=tmp_path / "b.wav",
        audio_duration=1.1,
        provider="gemini",
    )
    srt_file = generate_srt([seg_b, seg_a], tmp_path / "subs.srt")
    text = srt_file.read_text(encoding="utf-8")
    assert text.startswith("1\n00:00:00,500 --> 00:00:02,000\nأهلاً بيكم في شرح MCP.")
    assert "2\n00:00:02,500 --> 00:00:04,000\nهنا بنربط AI Agents." in text


def test_generate_srt_splits_long_export_batch_proportionally(tmp_path: Path) -> None:
    long_arabic = (
        "أهلاً بيكم النهارده هنتكلم بالتفصيل عن Google AI Studio وكيفية تشغيله على المشاريع العملية. "
        "أول خطوة بنعملها هي تجهيز مفتاح API وتأمينه بشكل مشفر على الجهاز. "
        "بعد كده بنقسّم الفيديو لمقاطع متوازنة لمدة دقيقتين عشان نقلل استهلاك الحصة اليومية 6 أضعاف. "
        "وفي النهاية بنركّب الصوت مع الفيديو وبنطلع ملف ترجمة عربي واضح ومقسم على جمل قصيرة وسهلة القراءة."
    )
    seg = DubbedSegment(
        index=0,
        start=10.0,
        end=110.0,
        source_text="Long export batch",
        arabic_text=long_arabic,
        audio_path=tmp_path / "batch.wav",
        audio_duration=95.0,
        provider="gemini",
    )
    srt_path = generate_srt([seg], tmp_path / "batch.srt")
    blocks = [b for b in srt_path.read_text(encoding="utf-8").strip().split("\n\n") if b.strip()]
    assert len(blocks) >= 3
    assert blocks[0].splitlines()[1].startswith("00:00:10,000 --> ")
    assert blocks[-1].splitlines()[1].endswith("--> 00:01:50,000")


def _parse_srt_ms(ts: str) -> int:
    hms, ms = ts.split(",")
    hh, mm, ss = (int(part) for part in hms.split(":"))
    return ((hh * 3600) + (mm * 60) + ss) * 1000 + int(ms)


def test_generate_srt_clamps_overlaps_and_keeps_all_dense_text_strictly_increasing(
    tmp_path: Path,
) -> None:
    dense_text = " ".join(f"كلمة{i}." for i in range(1, 22))
    segs = [
        DubbedSegment(0, 1.0, 5.0, "a", "أول مقطع متداخل", tmp_path / "a.wav", 4.0, "gemini"),
        DubbedSegment(1, 3.0, 3.01, "b", dense_text, tmp_path / "b.wav", 0.01, "gemini"),
    ]
    srt_path = generate_srt(segs, tmp_path / "clamped.srt")
    blocks = [b for b in srt_path.read_text(encoding="utf-8").strip().split("\n\n") if b.strip()]
    assert len(blocks) >= 2

    prev_end = -1
    all_cue_texts: list[str] = []
    for block in blocks:
        lines = block.splitlines()
        start_s, end_s = lines[1].split(" --> ")
        start_ms, end_ms = _parse_srt_ms(start_s), _parse_srt_ms(end_s)
        assert start_ms >= prev_end
        assert end_ms > start_ms
        prev_end = end_ms
        all_cue_texts.append(" ".join(lines[2:]))

    combined = " ".join(all_cue_texts)
    assert "أول مقطع متداخل" in combined
    for i in range(1, 22):
        assert f"كلمة{i}." in combined


def test_build_aligned_dub_track_preserves_timing_and_pushes_overlap_without_mixing(
    tmp_path: Path,
) -> None:
    seg0_wav = _write_tone_wav(tmp_path / "s0.wav", 1.0, freq_hz=440.0, amp=0.6)
    seg1_wav = _write_tone_wav(tmp_path / "s1.wav", 1.0, freq_hz=660.0, amp=0.6)

    segs = [
        DubbedSegment(0, 0.5, 1.5, "a", "أول مقطع", seg0_wav, 1.0, "gemini"),
        # Deliberately overlaps seg0 tail by 0.2s (starts at 1.3s while seg0 ends at 1.5s)
        DubbedSegment(1, 1.3, 2.3, "b", "تاني مقطع", seg1_wav, 1.0, "gemini"),
    ]
    report = build_aligned_dub_track(segs, total_duration=3.5, output_wav=tmp_path / "aligned.wav")
    assert isinstance(report, AlignReport)
    assert report.path == tmp_path / "aligned.wav"
    assert report.pushed_segments == 1
    assert report.truncated_segments == 0
    assert report.max_drift_s == pytest.approx(0.25, abs=0.01)

    with wave.open(str(report.path), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == TIMELINE_SAMPLE_RATE
        data = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)

    assert len(data) == int(round(3.5 * TIMELINE_SAMPLE_RATE))
    # Silence before 0.50s
    assert int(np.max(np.abs(data[: int(0.45 * TIMELINE_SAMPLE_RATE)]))) == 0
    # seg0 active at [0.50s, 1.50s)
    assert int(np.max(np.abs(data[int(0.75 * TIMELINE_SAMPLE_RATE) : int(0.85 * TIMELINE_SAMPLE_RATE)]))) > 1000
    assert int(np.max(np.abs(data[int(1.35 * TIMELINE_SAMPLE_RATE) : int(1.45 * TIMELINE_SAMPLE_RATE)]))) > 1000
    # Strict 50ms silence gap [1.50s, 1.55s) proving zero overlap-add mixing
    assert int(np.max(np.abs(data[int(1.505 * TIMELINE_SAMPLE_RATE) : int(1.545 * TIMELINE_SAMPLE_RATE)]))) == 0
    # seg1 pushed cleanly to [1.55s, 2.55s)
    assert int(np.max(np.abs(data[int(1.95 * TIMELINE_SAMPLE_RATE) : int(2.05 * TIMELINE_SAMPLE_RATE)]))) > 1000
    assert int(np.max(np.abs(data[int(2.40 * TIMELINE_SAMPLE_RATE) : int(2.50 * TIMELINE_SAMPLE_RATE)]))) > 1000
    # Trailing silence after 2.60s
    assert int(np.max(np.abs(data[int(2.60 * TIMELINE_SAMPLE_RATE) :]))) == 0


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg required")
def test_merge_video_and_dub_mp4_mkv_webm_real_ffmpeg(tmp_path: Path) -> None:
    src_mp4 = _make_synthetic_mp4(tmp_path / "src.mp4", duration_sec=3.0)
    seg_wav = _write_tone_wav(tmp_path / "seg.wav", 1.5, freq_hz=520.0, amp=0.5)
    dub_wav = build_aligned_dub_track(
        [DubbedSegment(0, 0.5, 2.0, "hi", "شرح عربي تجريبي", seg_wav, 1.5, "gemini")],
        total_duration=3.0,
        output_wav=tmp_path / "dub.wav",
    ).path
    srt_file = generate_srt(
        [DubbedSegment(0, 0.5, 2.0, "hi", "شرح عربي تجريبي", seg_wav, 1.5, "gemini")],
        tmp_path / "sub.srt",
    )

    # 1. MP4 + VOICEOVER_DUCK + embedded mov_text subtitle
    out_mp4 = merge_video_and_dub(
        source_video_path=src_mp4,
        dub_wav_path=dub_wav,
        output_path=tmp_path / "out.mp4",
        output_format=OutputFormat.MP4,
        audio_mix_mode=AudioMixMode.VOICEOVER_DUCK,
        duck_volume_pct=15,
        srt_path=srt_file,
    )
    mp4_info = probe_media_streams(out_mp4)
    assert mp4_info["has_video"] is True
    assert mp4_info["audio_stream_count"] == 1
    assert mp4_info["subtitle_stream_count"] == 1
    assert mp4_info["duration"] == pytest.approx(3.0, abs=0.4)

    # 2. MKV + DUAL_TRACK + embedded subrip subtitle
    out_mkv = merge_video_and_dub(
        source_video_path=src_mp4,
        dub_wav_path=dub_wav,
        output_path=tmp_path / "out.mkv",
        output_format=OutputFormat.MKV,
        audio_mix_mode=AudioMixMode.DUAL_TRACK,
        srt_path=srt_file,
    )
    mkv_info = probe_media_streams(out_mkv)
    assert mkv_info["has_video"] is True
    assert mkv_info["audio_stream_count"] == 2
    assert mkv_info["subtitle_stream_count"] == 1

    # 3. WEBM + REPLACE (no embedded sub, sidecar stays intact)
    out_webm = merge_video_and_dub(
        source_video_path=src_mp4,
        dub_wav_path=dub_wav,
        output_path=tmp_path / "out.webm",
        output_format=OutputFormat.WEBM,
        audio_mix_mode=AudioMixMode.REPLACE,
        srt_path=srt_file,
    )
    webm_info = probe_media_streams(out_webm)
    assert webm_info["has_video"] is True
    assert webm_info["audio_codec"] == "opus"
    assert webm_info["subtitle_stream_count"] == 0
    assert srt_file.exists()


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg required")
@pytest.mark.parametrize(
    "fmt,expected_codec",
    [
        (OutputFormat.MP3, "mp3"),
        (OutputFormat.M4A, "aac"),
        (OutputFormat.WAV, "pcm_s16le"),
        (OutputFormat.OPUS, "opus"),
    ],
)
def test_export_dubbed_audio_supports_all_audio_formats(
    tmp_path: Path, fmt: OutputFormat, expected_codec: str
) -> None:
    dub_wav = _write_tone_wav(tmp_path / "dub_src.wav", 1.2, freq_hz=440.0, amp=0.4)
    out_file = export_dubbed_audio(dub_wav, tmp_path / f"exported.{fmt.value}", output_format=fmt)
    assert out_file.exists() and out_file.stat().st_size > 200
    info = probe_media_streams(out_file)
    assert info["has_audio"] is True
    assert info["audio_codec"] == expected_codec


def test_generate_srt_collapses_internal_blank_lines(tmp_path: Path) -> None:
    seg = DubbedSegment(
        index=0,
        start=0.0,
        end=2.5,
        source_text="Hi",
        arabic_text="سطر أول\n\n\nسطر تاني",
        audio_path=tmp_path / "x.wav",
        audio_duration=2.0,
        provider="gemini",
    )
    text = generate_srt([seg], tmp_path / "clean.srt").read_text(encoding="utf-8")
    assert "سطر أول\nسطر تاني" in text
    assert "\n\n\n" not in text


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg required")
def test_merger_no_audio_source_remux_mp3_decode_and_cancel(tmp_path: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None
    # Create silent video-only MP4 (no audio track)
    silent_mp4 = tmp_path / "silent.mp4"
    subprocess.run(
        [
            ffmpeg, "-y",
            "-f", "lavfi", "-i", "testsrc=duration=2.5:size=320x180:rate=15",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an", str(silent_mp4),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    # Create MP3 segment to exercise non-WAV FFmpeg decode path
    seg_wav = _write_tone_wav(tmp_path / "seg_mp3_src.wav", 1.0, freq_hz=440.0, amp=0.5)
    seg_mp3 = export_dubbed_audio(seg_wav, tmp_path / "seg.mp3", output_format=OutputFormat.MP3)
    dub_wav = build_aligned_dub_track(
        [DubbedSegment(0, 0.2, 1.2, "hi", "شرح صوتي", seg_mp3, 1.0, "gemini")],
        total_duration=2.5,
        output_wav=tmp_path / "dub_from_mp3.wav",
    ).path
    assert probe_media_streams(dub_wav)["duration"] == pytest.approx(2.5, abs=0.1)

    # DUAL_TRACK & VOICEOVER_DUCK gracefully fall back to REPLACE when source has no audio
    out_mp4 = merge_video_and_dub(
        source_video_path=silent_mp4,
        dub_wav_path=dub_wav,
        output_path=tmp_path / "silent_dub.mp4",
        output_format=OutputFormat.MP4,
        audio_mix_mode=AudioMixMode.DUAL_TRACK,
    )
    assert probe_media_streams(out_mp4)["audio_stream_count"] == 1

    # Remux MP4 -> MKV cleanly for VIDEO_ONLY
    remuxed_mkv = remux_video_container(silent_mp4, tmp_path / "remuxed.mkv", output_format=OutputFormat.MKV)
    assert remuxed_mkv.exists() and probe_media_streams(remuxed_mkv)["has_video"] is True

    # Cancelled event stops assembly immediately
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(MergeCancelledError):
        build_aligned_dub_track(
            [DubbedSegment(0, 0.0, 1.0, "hi", "تست", seg_mp3, 1.0, "gemini")],
            total_duration=2.0,
            output_wav=tmp_path / "cancelled.wav",
            cancel_event=cancel,
        )
