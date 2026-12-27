"""Tests for Task 5 audio sync: single-pass tempo, push aligner, drift truncation, and loudnorm."""

from __future__ import annotations

import math
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.media import audio as audio_mod
from src.media import merger as merger_mod
from src.providers import tts as tts_mod
from src.media.audio import (
    DEFAULT_MAX_SPEEDUP,
    build_atempo_filter,
    compute_combined_tempo,
    fit_pcm_to_window,
    probe_audio_duration,
)
from src.providers.gemini_gateway import GeminiGateway, RetryPolicy, UsageLedger
from src.providers.llm_router import LLMProvider, LLMRouter
from src.media.merger import (
    AlignReport,
    DUB_LOUDNORM_FILTER,
    MergeError,
    TIMELINE_SAMPLE_RATE,
    build_aligned_dub_track,
    export_dubbed_audio,
    merge_video_and_dub,
)
from src.domain.models import ArabicStyle, AudioMixMode, DubbedSegment, OutputFormat, TranscriptCue
from src.providers.prompts import build_live_segment_prompts
from src.pipeline.realtime import LiveSessionManager
from tests.fakes import FakeGeminiClient


def _make_sine_pcm(
    duration_s: float,
    *,
    freq_hz: float = 440.0,
    amp: float = 0.5,
    sample_rate: int = TIMELINE_SAMPLE_RATE,
) -> bytes:
    n_samples = int(round(duration_s * sample_rate))
    t = np.arange(n_samples, dtype=np.float64) / float(sample_rate)
    samples = np.rint(np.sin(2.0 * np.pi * freq_hz * t) * (32767.0 * amp)).astype(np.int16)
    return samples.tobytes()


def _write_pcm_wav(
    path: Path,
    pcm: bytes,
    *,
    sample_rate: int = TIMELINE_SAMPLE_RATE,
) -> Path:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return path


def _read_wav_samples(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        data = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).copy()
    return data, sr


# ---------------------------------------------------------------------------
# 1. Tempo combination math & atempo chain splitting
# ---------------------------------------------------------------------------


def test_compute_combined_tempo_combines_user_rate_and_bounded_fit() -> None:
    # Within window at 0% rate -> exact 1.0 (no-op)
    assert compute_combined_tempo(8.0, target_s=10.0, user_rate_pct=0) == pytest.approx(1.0)
    # Overflow within max_speedup at 0% rate -> exact ratio
    assert compute_combined_tempo(12.0, target_s=10.0, user_rate_pct=0) == pytest.approx(1.2)
    # Overflow beyond max_speedup -> capped at max_speedup (1.25)
    assert compute_combined_tempo(18.0, target_s=10.0, user_rate_pct=0) == pytest.approx(1.25)
    # User +10% already fits 10.5s into 10.0s -> only 1.10 (no double speedup)
    assert compute_combined_tempo(10.5, target_s=10.0, user_rate_pct=10) == pytest.approx(1.10)
    # User +15% still overflows 16s into 10s -> 1.15 * 1.25 = 1.4375
    assert compute_combined_tempo(16.0, target_s=10.0, user_rate_pct=15) == pytest.approx(
        1.15 * DEFAULT_MAX_SPEEDUP
    )
    # User -10% on short clip stays 0.90; on full-window clip pulls back to 1.0 to fit window
    assert compute_combined_tempo(8.0, target_s=10.0, user_rate_pct=-10) == pytest.approx(0.90)
    assert compute_combined_tempo(10.0, target_s=10.0, user_rate_pct=-10) == pytest.approx(1.0)


@pytest.mark.parametrize("tempo", [0.25, 0.4, 0.5, 0.9, 1.25, 2.0, 2.5, 3.6, 4.0, 5.25])
def test_build_atempo_filter_splits_out_of_range_factors_accurately(tempo: float) -> None:
    expr = build_atempo_filter(tempo)
    stages = expr.split(",")
    product = 1.0
    for stage in stages:
        assert stage.startswith("atempo=")
        val = float(stage.split("=", 1)[1])
        assert 0.5 <= val <= 2.0
        product *= val
    assert product == pytest.approx(tempo, rel=1e-3)


def test_build_atempo_filter_rejects_non_positive() -> None:
    with pytest.raises(ValueError):
        build_atempo_filter(0.0)
    with pytest.raises(ValueError):
        build_atempo_filter(-1.2)


def test_fit_pcm_to_window_noop_skips_ffmpeg(monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("FFmpeg should not be called when tempo == 1.0")

    monkeypatch.setattr(subprocess, "run", _boom)
    pcm = _make_sine_pcm(1.0)
    out_pcm, dur = fit_pcm_to_window(pcm, TIMELINE_SAMPLE_RATE, target_s=2.0, user_rate_pct=0)
    assert out_pcm == pcm
    assert dur == pytest.approx(1.0, abs=0.005)


# ---------------------------------------------------------------------------
# 2. Strict probe_audio_duration (no size/12000 fallback) + tts re-exports
# ---------------------------------------------------------------------------


def test_probe_audio_duration_removes_size_fallback_and_raises_merge_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert tts_mod.probe_audio_duration is audio_mod.probe_audio_duration
    assert tts_mod.fit_audio_to_window is audio_mod.fit_audio_to_window

    # Missing file -> MergeError
    with pytest.raises(MergeError):
        probe_audio_duration(tmp_path / "does_not_exist.wav")

    # Valid WAV works even with ffprobe absent
    valid_wav = _write_pcm_wav(tmp_path / "valid.wav", _make_sine_pcm(1.25))
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    assert probe_audio_duration(valid_wav) == pytest.approx(1.25, abs=0.005)

    # Corrupt WAV with no ffprobe -> MergeError (no size/12000 guess)
    corrupt_wav = tmp_path / "corrupt.wav"
    corrupt_wav.write_bytes(b"NOT_A_WAV_HEADER" * 1000)
    with pytest.raises(MergeError):
        probe_audio_duration(corrupt_wav)

    # Non-WAV MP3 bytes with no ffprobe -> MergeError (no size/12000 guess)
    fake_mp3 = tmp_path / "fake.mp3"
    fake_mp3.write_bytes(b"\xff\xfb\x90\x00" * 4000)
    with pytest.raises(MergeError):
        probe_audio_duration(fake_mp3)


# ---------------------------------------------------------------------------
# 3. Push aligner: zero overlap & cumulative drift > 2.0s truncation + fade-out
# ---------------------------------------------------------------------------


def test_push_aligner_eliminates_overlap_and_matches_original_waveforms_exactly(
    tmp_path: Path,
) -> None:
    sr = TIMELINE_SAMPLE_RATE
    pcm0 = _make_sine_pcm(1.0, freq_hz=440.0, amp=0.5, sample_rate=sr)
    pcm1 = _make_sine_pcm(1.0, freq_hz=880.0, amp=0.5, sample_rate=sr)
    wav0 = _write_pcm_wav(tmp_path / "s0.wav", pcm0, sample_rate=sr)
    wav1 = _write_pcm_wav(tmp_path / "s1.wav", pcm1, sample_rate=sr)

    # seg1 ideally starts at 0.80s, heavily overlapping seg0 [0.50s, 1.50s]
    segs = [
        DubbedSegment(0, 0.5, 1.5, "a", "أول", wav0, 1.0, "gemini"),
        DubbedSegment(1, 0.8, 1.8, "b", "تاني", wav1, 1.0, "gemini"),
    ]
    report = build_aligned_dub_track(segs, total_duration=3.0, output_wav=tmp_path / "out.wav")
    assert isinstance(report, AlignReport)
    assert report.pushed_segments == 1
    assert report.truncated_segments == 0
    # seg1 pushed from 0.80s to 1.55s -> drift = 0.75s
    assert report.max_drift_s == pytest.approx(0.75, abs=0.005)

    out_samples, out_sr = _read_wav_samples(report.path)
    assert out_sr == sr
    arr0 = np.frombuffer(pcm0, dtype=np.int16)
    arr1 = np.frombuffer(pcm1, dtype=np.int16)

    s0_start = int(round(0.5 * sr))
    s0_end = s0_start + arr0.size
    gap_end = s0_end + int(round(0.05 * sr))
    s1_end = gap_end + arr1.size

    # Zero overlap: exact sample-for-sample identity for seg0, silence gap, and seg1
    assert np.all(out_samples[:s0_start] == 0)
    assert np.array_equal(out_samples[s0_start:s0_end], arr0)
    assert np.all(out_samples[s0_end:gap_end] == 0)
    assert np.array_equal(out_samples[gap_end:s1_end], arr1)
    assert np.all(out_samples[s1_end:] == 0)


def test_push_aligner_truncates_with_150ms_fade_out_when_cumulative_drift_exceeds_2s(
    tmp_path: Path,
) -> None:
    sr = TIMELINE_SAMPLE_RATE
    # Use DC-like high-amplitude constant or sine wave so fade-out envelope is unambiguous
    pcm0 = _make_sine_pcm(3.2, freq_hz=440.0, amp=0.6, sample_rate=sr)
    pcm1 = _make_sine_pcm(3.2, freq_hz=550.0, amp=0.6, sample_rate=sr)
    pcm2 = _make_sine_pcm(1.0, freq_hz=770.0, amp=0.6, sample_rate=sr)
    wav0 = _write_pcm_wav(tmp_path / "d0.wav", pcm0, sample_rate=sr)
    wav1 = _write_pcm_wav(tmp_path / "d1.wav", pcm1, sample_rate=sr)
    wav2 = _write_pcm_wav(tmp_path / "d2.wav", pcm2, sample_rate=sr)

    # seg0 [0.0, 2.0] runs 3.2s -> seg1 [2.0, 4.0] pushed to 3.25s (drift 1.25s <= 2.0s)
    # seg1 runs 3.2s -> would push seg2 [4.0, 6.0] to 6.50s (drift 2.50s > 2.0s!)
    # -> seg1 truncated to end at 3.95s (0.70s kept) with 150ms fade-out so seg2 re-syncs at 4.00s!
    segs = [
        DubbedSegment(0, 0.0, 2.0, "a", "أول", wav0, 3.2, "gemini"),
        DubbedSegment(1, 2.0, 4.0, "b", "تاني", wav1, 3.2, "gemini"),
        DubbedSegment(2, 4.0, 6.0, "c", "تالت", wav2, 1.0, "gemini"),
    ]
    report = build_aligned_dub_track(segs, total_duration=6.0, output_wav=tmp_path / "drift.wav")
    assert report.pushed_segments == 1
    assert report.truncated_segments == 1
    assert report.max_drift_s == pytest.approx(1.25, abs=0.01)

    data, _ = _read_wav_samples(report.path)
    arr2 = np.frombuffer(pcm2, dtype=np.int16)

    # Gap [3.20s, 3.25s) between seg0 and seg1 is pure silence
    assert np.all(data[int(3.20 * sr) : int(3.25 * sr)] == 0)
    # Gap [3.95s, 4.00s) between truncated seg1 and re-synced seg2 is pure silence
    assert np.all(data[int(3.95 * sr) : int(4.00 * sr)] == 0)
    # Last 150ms of seg1 [3.80s, 3.95s) fades smoothly to 0
    pre_fade_peak = int(np.max(np.abs(data[int(3.60 * sr) : int(3.75 * sr)])))
    tail_end_peak = int(np.max(np.abs(data[int(3.94 * sr) : int(3.95 * sr)])))
    assert pre_fade_peak > 15000
    assert tail_end_peak < pre_fade_peak * 0.12
    assert data[int(3.95 * sr) - 1] == 0
    # seg2 starts exactly at 4.00s (re-synced!) with exact waveform identity
    s2_start = int(4.00 * sr)
    assert np.array_equal(data[s2_start : s2_start + arr2.size], arr2)


def test_aligner_explicit_mix_policy_and_invalid_policy(tmp_path: Path) -> None:
    sr = TIMELINE_SAMPLE_RATE
    wav0 = _write_pcm_wav(tmp_path / "m0.wav", _make_sine_pcm(1.0, freq_hz=440.0, amp=0.3), sample_rate=sr)
    wav1 = _write_pcm_wav(tmp_path / "m1.wav", _make_sine_pcm(1.0, freq_hz=440.0, amp=0.3), sample_rate=sr)
    segs = [
        DubbedSegment(0, 0.0, 1.0, "a", "أول", wav0, 1.0, "gemini"),
        DubbedSegment(1, 0.5, 1.5, "b", "تاني", wav1, 1.0, "gemini"),
    ]
    mix_report = build_aligned_dub_track(
        segs, total_duration=2.0, output_wav=tmp_path / "mix.wav", overlap_policy="mix"
    )
    assert mix_report.pushed_segments == 0
    assert mix_report.truncated_segments == 0

    with pytest.raises(ValueError):
        build_aligned_dub_track(
            segs,
            total_duration=2.0,
            output_wav=tmp_path / "bad.wav",
            overlap_policy="invalid",  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------------
# 4. Prompt target_chars & single shortened re-translation retry in LiveDubbingSession
# ---------------------------------------------------------------------------


def test_build_live_segment_prompts_supports_target_chars_budget() -> None:
    sys_plain, usr_plain = build_live_segment_prompts(
        "We route Prompts via MCP.",
        ArabicStyle.EGYPTIAN,
        duration_sec=10.0,
    )
    assert "STRICT LENGTH BUDGET" not in sys_plain
    assert "concise version" not in usr_plain

    sys_short, usr_short = build_live_segment_prompts(
        "We route Prompts via MCP.",
        ArabicStyle.EGYPTIAN,
        duration_sec=10.0,
        target_chars=120,
    )
    assert "STRICT LENGTH BUDGET" in sys_short
    assert "120" in sys_short
    assert "120" in usr_short
    assert "NEVER translate OR transliterate" in sys_short


def test_live_session_shortens_and_resynthesizes_once_when_audio_exceeds_window_budget(
    tmp_path: Path,
) -> None:
    seen_prompts: list[tuple[str, str]] = []
    long_arabic = "أهلاً بيكم في شرح مطول جداً عن AI Agents و MCP وكيفية بنائها وتشغيلها خطوة بخطوة على Docker."
    short_arabic = "شرح مختصر عن AI Agents و MCP على Docker."

    class _ShorteningLLM(LLMProvider):
        name = "gemini"
        model = "gemini-test"

        def generate(self, system_prompt: str, user_prompt: str) -> str:
            seen_prompts.append((system_prompt, user_prompt))
            if len(seen_prompts) == 1:
                return long_arabic
            return short_arabic

    # Window = 2.0s -> threshold = 2.0 * 1.25 * 1.05 = 2.625s
    # Call 1 returns 3.2s PCM (triggers 1 shortened retry); Call 2 returns 1.8s PCM (fits cleanly).
    pcm_long = _make_sine_pcm(3.2, freq_hz=440.0)
    pcm_short = _make_sine_pcm(1.8, freq_hz=520.0)
    fake_tts = FakeGeminiClient(responses=[pcm_long, pcm_short])
    gw = GeminiGateway(
        keys=["k1"],
        client_factory=lambda _k: fake_tts,
        policy=RetryPolicy(base_delay_s=0.0),
        ledger=UsageLedger(persist=False),
    )

    mgr = LiveSessionManager(
        router_factory=lambda: LLMRouter({"gemini": _ShorteningLLM()}),
        http_get_json=lambda _u, _t: {"title": "Shorten Retry"},
        gateway=gw,
        cache_root=tmp_path / "shorten_cache",
        auto_fit_duration=True,
    )
    try:
        sess = mgr.create_or_get_session(
            url="https://youtu.be/dQw4w9WgXcQ",
            cues=[TranscriptCue(text="Short English segment.", start=0.0, duration=2.0)],
            voice="Charon",
            rate="+0%",
        )
        seg = sess.get_segment(0, timeout=15.0)
        assert len(seen_prompts) == 2
        assert len(fake_tts.calls) == 2
        expected_budget = int(len(long_arabic) * (2.0 / 3.2) * 0.9)
        assert str(expected_budget) in seen_prompts[1][0]
        assert seg.arabic_text == short_arabic
        assert seg.audio_duration == pytest.approx(1.8, abs=0.05)
    finally:
        mgr.close_all()


def test_live_session_caps_shortening_retry_at_one_and_falls_back_if_retry_errors(
    tmp_path: Path,
) -> None:
    llm_calls = 0

    class _FixedLLM(LLMProvider):
        name = "gemini"
        model = "gemini-test"

        def generate(self, system_prompt: str, user_prompt: str) -> str:
            nonlocal llm_calls
            llm_calls += 1
            return f"شرح طويل نسبياً عن AI Agents رقم {llm_calls} مع MCP و Docker."

    # Case A: Both TTS calls return 3.2s -> must NOT loop a 3rd time
    pcm_long = _make_sine_pcm(3.2, freq_hz=440.0)
    fake_tts_still_long = FakeGeminiClient(responses=[pcm_long, pcm_long, pcm_long])
    gw_a = GeminiGateway(
        keys=["k1"],
        client_factory=lambda _k: fake_tts_still_long,
        policy=RetryPolicy(base_delay_s=0.0),
        ledger=UsageLedger(persist=False),
    )
    mgr_a = LiveSessionManager(
        router_factory=lambda: LLMRouter({"gemini": _FixedLLM()}),
        http_get_json=lambda _u, _t: {"title": "Cap Retry"},
        gateway=gw_a,
        cache_root=tmp_path / "cap_cache",
        auto_fit_duration=True,
    )
    try:
        sess = mgr_a.create_or_get_session(
            url="https://youtu.be/dQw4w9WgXcQ",
            cues=[TranscriptCue(text="Two sec cue.", start=0.0, duration=2.0)],
            voice="Charon",
            rate="+0%",
        )
        seg = sess.get_segment(0, timeout=15.0)
        assert llm_calls == 2
        assert len(fake_tts_still_long.calls) == 2
        assert seg.audio_path.exists()
    finally:
        mgr_a.close_all()

    # Case B: Retry TTS hits quota error -> keeps already-synthesized 1st audio cleanly
    llm_calls = 0
    fake_tts_quota_on_retry = FakeGeminiClient(
        responses=[
            pcm_long,
            RuntimeError("429 RESOURCE_EXHAUSTED PerDay limit: 10 retryDelay: '36000s'"),
            RuntimeError("429 RESOURCE_EXHAUSTED PerDay limit: 10 retryDelay: '36000s'"),
        ]
    )
    gw_b = GeminiGateway(
        keys=["k1"],
        client_factory=lambda _k: fake_tts_quota_on_retry,
        policy=RetryPolicy(base_delay_s=0.0),
        ledger=UsageLedger(persist=False),
    )
    mgr_b = LiveSessionManager(
        router_factory=lambda: LLMRouter({"gemini": _FixedLLM()}),
        http_get_json=lambda _u, _t: {"title": "Retry Fallback"},
        gateway=gw_b,
        cache_root=tmp_path / "fallback_cache",
        auto_fit_duration=True,
    )
    try:
        sess_b = mgr_b.create_or_get_session(
            url="https://youtu.be/dQw4w9WgXcQ",
            cues=[TranscriptCue(text="Two sec cue.", start=0.0, duration=2.0)],
            voice="Charon",
            rate="+0%",
        )
        seg_b = sess_b.get_segment(0, timeout=15.0)
        assert seg_b.audio_path.exists()
        assert "رقم 1" in seg_b.arabic_text
    finally:
        mgr_b.close_all()


# ---------------------------------------------------------------------------
# 5. Loudnorm command wiring (unit, no ffmpeg needed) + real FFmpeg integration
# ---------------------------------------------------------------------------


def test_loudnorm_filter_present_in_export_and_all_merge_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured_cmds: list[list[str]] = []

    def _fake_atomic(cmd_prefix: list[str], output_path: Path, **_kwargs: Any) -> Path:
        captured_cmds.append(list(cmd_prefix))
        output_path.write_bytes(b"FAKE")
        return output_path

    monkeypatch.setattr(merger_mod, "_run_ffmpeg_atomic", _fake_atomic)
    monkeypatch.setattr(
        merger_mod,
        "probe_media_streams",
        lambda *_a, **_kw: {
            "duration": 5.0,
            "video_codec": "h264",
            "audio_codec": "aac",
            "has_video": True,
            "has_audio": True,
        },
    )

    src_video = tmp_path / "src.mp4"
    src_video.write_bytes(b"MP4")
    dub_wav = _write_pcm_wav(tmp_path / "dub.wav", _make_sine_pcm(1.0))

    for fmt in (OutputFormat.MP3, OutputFormat.M4A, OutputFormat.OPUS, OutputFormat.WAV):
        export_dubbed_audio(
            dub_wav,
            tmp_path / f"out.{fmt.value}",
            output_format=fmt,
            ffmpeg_bin="ffmpeg",
        )
        assert any(DUB_LOUDNORM_FILTER in arg for arg in captured_cmds[-1])

    for mode in (AudioMixMode.VOICEOVER_DUCK, AudioMixMode.DUAL_TRACK, AudioMixMode.REPLACE):
        merge_video_and_dub(
            source_video_path=src_video,
            dub_wav_path=dub_wav,
            output_path=tmp_path / f"merged_{mode.value}.mp4",
            output_format=OutputFormat.MP4,
            audio_mix_mode=mode,
            ffmpeg_bin="ffmpeg",
        )
        assert any(DUB_LOUDNORM_FILTER in arg for arg in captured_cmds[-1])


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg required")
def test_fit_pcm_to_window_real_ffmpeg_single_pass_and_multi_stage_atempo() -> None:
    # Single-pass combined tempo: actual=3.0s, target=2.0s, user_rate=+10%, max_speedup=1.25
    # tempo = 1.10 * 1.25 = 1.375 -> expected duration ~= 3.0 / 1.375 = 2.182s
    pcm = _make_sine_pcm(3.0, freq_hz=440.0, amp=0.5)
    fitted_pcm, dur = fit_pcm_to_window(
        pcm,
        TIMELINE_SAMPLE_RATE,
        target_s=2.0,
        user_rate_pct=10,
        max_speedup=1.25,
    )
    assert len(fitted_pcm) % 2 == 0
    assert dur == pytest.approx(3.0 / (1.10 * 1.25), abs=0.15)
    samples = np.frombuffer(fitted_pcm, dtype=np.int16)
    assert int(np.max(np.abs(samples))) > 5000

    # Multi-stage atempo (> 2.0x): actual=4.0s, target=1.0s, user_rate=+30%, max_speedup=2.0
    # tempo = 1.30 * 2.0 = 2.60 -> chained atempo=2.0,atempo=1.3000 -> expected ~= 1.538s
    pcm_long = _make_sine_pcm(4.0, freq_hz=440.0, amp=0.5)
    fast_pcm, fast_dur = fit_pcm_to_window(
        pcm_long,
        TIMELINE_SAMPLE_RATE,
        target_s=1.0,
        user_rate_pct=30,
        max_speedup=2.0,
    )
    assert len(fast_pcm) % 2 == 0
    assert fast_dur == pytest.approx(4.0 / 2.60, abs=0.18)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg required")
def test_export_dubbed_audio_real_ffmpeg_loudnorm_boosts_quiet_dub(tmp_path: Path) -> None:
    # Quiet -30 dBFS tone -> loudnorm=I=-16 should measurably increase RMS level
    quiet_pcm = _make_sine_pcm(3.0, freq_hz=440.0, amp=0.03)
    in_wav = _write_pcm_wav(tmp_path / "quiet.wav", quiet_pcm)
    out_wav = export_dubbed_audio(in_wav, tmp_path / "norm.wav", output_format=OutputFormat.WAV)

    in_samples, _ = _read_wav_samples(in_wav)
    out_samples, out_sr = _read_wav_samples(out_wav)
    assert out_sr == TIMELINE_SAMPLE_RATE
    in_rms = math.sqrt(float(np.mean(in_samples.astype(np.float64) ** 2)))
    out_rms = math.sqrt(float(np.mean(out_samples.astype(np.float64) ** 2)))
    assert out_rms > in_rms * 2.0
