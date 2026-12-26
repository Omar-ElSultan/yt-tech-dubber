"""Tests for Google AI Studio Gemini Native TTS synthesis and multi-key rotation (src/tts.py)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from src.models import (
    DEFAULT_GEMINI_VOICE_ID,
    DEFAULT_VOICE_ID,
    GEMINI_VOICE_PRESETS,
    TTSEngine,
    VOICE_PRESETS,
)
from src.tts import (
    build_output_paths,
    format_speech_rate,
    reset_tts_runtime_state,
    resolve_voice,
    save_dubbing_output,
    synthesize_speech,
    synthesize_speech_gemini,
)


@pytest.mark.parametrize(
    ("raw_rate", "expected"),
    [
        (5, "+5%"),
        (0, "+0%"),
        (-10, "-10%"),
        (30, "+30%"),
        ("+5%", "+5%"),
        ("5%", "+5%"),
        ("0%", "+0%"),
        ("-10%", "-10%"),
        ("+30%", "+30%"),
    ],
)
def test_format_speech_rate_normalizes_percentages(raw_rate: int | str, expected: str) -> None:
    assert format_speech_rate(raw_rate) == expected


@pytest.mark.parametrize("bad_rate", [-15, 35, "-20%", "+50%", "fast", ""])
def test_format_speech_rate_rejects_out_of_range_or_malformed(bad_rate: int | str) -> None:
    with pytest.raises(ValueError):
        format_speech_rate(bad_rate)


def test_voice_presets_contain_only_google_ai_studio_voices() -> None:
    assert DEFAULT_VOICE_ID == DEFAULT_GEMINI_VOICE_ID == "Charon"
    assert set(VOICE_PRESETS.keys()) == {"Charon", "Orus", "Puck", "Kore", "Aoede"}
    assert set(VOICE_PRESETS.keys()) == set(GEMINI_VOICE_PRESETS.keys())
    assert all(p.engine == TTSEngine.GEMINI for p in VOICE_PRESETS.values())


def test_resolve_voice_preserves_gender_for_legacy_names() -> None:
    assert resolve_voice("Kore") == "Kore"
    assert resolve_voice("ar-EG-SalmaNeural") == "Kore"
    assert resolve_voice("ar-SA-ZariyahNeural") == "Kore"
    assert resolve_voice("ar-EG-ShakirNeural") == "Charon"
    assert resolve_voice("unknown-voice") == "Charon"


def test_synthesize_speech_gemini_encodes_pcm_and_sets_ar_eg_language(tmp_path: Path) -> None:
    captured_calls: list[dict] = []
    fake_pcm = b"\x00\x00" * 2400

    class StubModels:
        def generate_content(self, **kwargs):
            captured_calls.append(kwargs)
            part = SimpleNamespace(inline_data=SimpleNamespace(data=fake_pcm))
            cand = SimpleNamespace(content=SimpleNamespace(parts=[part]))
            return SimpleNamespace(candidates=[cand])

    meta: dict[str, str] = {}
    out = synthesize_speech_gemini(
        "النهارده هنتكلم عن Google Antigravity و MCP.",
        tmp_path / "gemini_out.mp3",
        voice="Charon",
        rate="+5%",
        client=SimpleNamespace(models=StubModels()),
        result_meta=meta,
    )

    assert out.exists() and out.stat().st_size > 0
    assert meta["engine"] == "gemini"
    assert meta["voice"] == "Charon"
    assert captured_calls[0]["config"].speech_config.language_code == "ar-EG"
    assert (
        captured_calls[0]["config"].speech_config.voice_config.prebuilt_voice_config.voice_name
        == "Charon"
    )


def test_synthesize_speech_gemini_rotates_to_second_key_on_daily_quota_and_cools_key1(
    tmp_path: Path,
) -> None:
    reset_tts_runtime_state()
    try:
        key1_calls: list[str] = []
        key2_calls: list[str] = []
        fake_pcm = b"\x01\x00" * 2400

        class ExhaustedKey1:
            def generate_content(self, **kwargs):
                key1_calls.append(kwargs["model"])
                raise RuntimeError(
                    "429 RESOURCE_EXHAUSTED GenerateRequestsPerDayPerProjectPerModel-FreeTier "
                    "limit: 10 retryDelay: '45809s'"
                )

        class HealthyKey2:
            def generate_content(self, **kwargs):
                key2_calls.append(kwargs["model"])
                part = SimpleNamespace(inline_data=SimpleNamespace(data=fake_pcm))
                cand = SimpleNamespace(content=SimpleNamespace(parts=[part]))
                return SimpleNamespace(candidates=[cand])

        clients = [
            SimpleNamespace(models=ExhaustedKey1()),
            SimpleNamespace(models=HealthyKey2()),
        ]
        meta: dict[str, str] = {}
        out1 = synthesize_speech(
            "اختبار التبديل بين مفاتيح Google AI Studio.",
            tmp_path / "rot1.mp3",
            voice="Charon",
            tts_engine=TTSEngine.GEMINI,
            gemini_clients=clients,
            result_meta=meta,
        )
        assert out1.exists() and out1.stat().st_size > 0
        assert meta["voice"] == "Charon"
        assert meta["key_slot"] == "client_1"
        assert len(key1_calls) == 2  # cooled both TTS models on key 1
        assert len(key2_calls) == 1

        # Second call MUST skip cooled key 1 immediately without wasting requests
        synthesize_speech(
            "تاني جملة على نفس المفتاح.",
            tmp_path / "rot2.mp3",
            voice="Charon",
            tts_engine=TTSEngine.GEMINI,
            gemini_clients=clients,
        )
        assert len(key1_calls) == 2
        assert len(key2_calls) == 2
    finally:
        reset_tts_runtime_state()


def test_synthesize_speech_gemini_formats_clear_arabic_error_when_all_keys_exhausted(
    tmp_path: Path,
) -> None:
    reset_tts_runtime_state()
    try:
        class ExhaustedModels:
            def generate_content(self, **kwargs):
                raise RuntimeError(
                    "429 RESOURCE_EXHAUSTED {'error': {'code': 429, "
                    "'quotaId': 'GenerateRequestsPerDayPerProjectPerModel-FreeTier', "
                    "'retryDelay': '45809s'}}"
                )

        with pytest.raises(RuntimeError) as exc_info:
            synthesize_speech_gemini(
                "تجربة نفاد الحصة اليومية.",
                tmp_path / "quota_fail.mp3",
                voice="Charon",
                clients=[SimpleNamespace(models=ExhaustedModels())],
                retry_base_delay=0.0,
            )
        msg = str(exc_info.value)
        assert "Google AI Studio" in msg
        assert "المفتاح 2 أو 3" in msg
        assert "ساعة" in msg
        assert "{'error':" not in msg
    finally:
        reset_tts_runtime_state()


def test_synthesize_speech_gemini_does_not_misclassify_retry_delay_40321_as_auth_error(
    tmp_path: Path,
) -> None:
    reset_tts_runtime_state()
    try:
        class QuotaWith403Substring:
            def generate_content(self, **kwargs):
                raise RuntimeError(
                    "429 RESOURCE_EXHAUSTED GenerateRequestsPerDayPerProjectPerModel-FreeTier "
                    "retryDelay: '40321s'"
                )

        with pytest.raises(RuntimeError) as exc_info:
            synthesize_speech_gemini(
                "تجربة عدم الخلط بين رقم الانتظار وخطأ 403.",
                tmp_path / "quota_40321.mp3",
                voice="Charon",
                clients=[SimpleNamespace(models=QuotaWith403Substring())],
                retry_base_delay=0.0,
            )
        msg = str(exc_info.value)
        assert "الحصة اليومية" in msg
        assert "غير صالح" not in msg
    finally:
        reset_tts_runtime_state()


def test_synthesize_speech_gemini_cooled_auth_error_stays_auth_error(tmp_path: Path) -> None:
    reset_tts_runtime_state()
    try:
        calls = 0

        class InvalidKeyModels:
            def generate_content(self, **kwargs):
                nonlocal calls
                calls += 1
                raise RuntimeError("401 API_KEY_INVALID: API key not valid.")

        client = SimpleNamespace(models=InvalidKeyModels())
        with pytest.raises(RuntimeError) as first_exc:
            synthesize_speech_gemini(
                "أول محاولة بمفتاح غير صالح.",
                tmp_path / "auth_fail_1.mp3",
                voice="Charon",
                clients=[client],
                retry_base_delay=0.0,
            )
        assert "غير صالح" in str(first_exc.value)
        assert "10 طلبات يومياً" not in str(first_exc.value)
        first_call_count = calls

        with pytest.raises(RuntimeError) as second_exc:
            synthesize_speech_gemini(
                "تاني محاولة بنفس المفتاح المبرّد.",
                tmp_path / "auth_fail_2.mp3",
                voice="Charon",
                clients=[client],
                retry_base_delay=0.0,
            )
        assert "غير صالح" in str(second_exc.value)
        assert "10 طلبات يومياً" not in str(second_exc.value)
        assert calls == first_call_count
    finally:
        reset_tts_runtime_state()


def test_synthesize_speech_gemini_retries_transient_429(tmp_path: Path) -> None:
    reset_tts_runtime_state()
    try:
        attempts: list[str] = []
        fake_pcm = b"\x00\x00" * 2400

        class Flaky429Models:
            def generate_content(self, **kwargs):
                attempts.append(kwargs["model"])
                if len(attempts) == 1:
                    raise RuntimeError("429 RESOURCE_EXHAUSTED: rate limit exceeded")
                part = SimpleNamespace(inline_data=SimpleNamespace(data=fake_pcm))
                cand = SimpleNamespace(content=SimpleNamespace(parts=[part]))
                return SimpleNamespace(candidates=[cand])

        out = synthesize_speech_gemini(
            "تجربة إعادة المحاولة المؤقتة على Gemini.",
            tmp_path / "gemini_429_ok.mp3",
            voice="Charon",
            client=SimpleNamespace(models=Flaky429Models()),
            retry_base_delay=0.0,
        )
        assert out.exists() and out.stat().st_size > 0
        assert len(attempts) == 2
    finally:
        reset_tts_runtime_state()


def test_build_output_paths_creates_windows_safe_names_with_title_and_id(tmp_path: Path) -> None:
    txt_path, mp3_path = build_output_paths(
        title='How AI Agents Work: MCP / RAG? <2026> "Deep Dive" | Part *1*',
        video_id="dQw4w9WgXcQ",
        output_dir=tmp_path,
    )
    assert txt_path.parent == tmp_path
    assert mp3_path.parent == tmp_path
    assert txt_path.suffix == ".txt"
    assert mp3_path.suffix == ".mp3"
    assert txt_path.stem == mp3_path.stem
    assert txt_path.stem.endswith("_dQw4w9WgXcQ")
    for illegal in '<>:"/\\|?*':
        assert illegal not in txt_path.name


def test_build_output_paths_avoids_duplicate_id_when_title_equals_id(tmp_path: Path) -> None:
    txt_path, _ = build_output_paths(title="dQw4w9WgXcQ", video_id="dQw4w9WgXcQ", output_dir=tmp_path)
    assert txt_path.stem == "dQw4w9WgXcQ"


def test_save_dubbing_output_writes_txt_and_audio(tmp_path: Path) -> None:
    fake_pcm = b"\x02\x00" * 2400

    class StubModels:
        def generate_content(self, **kwargs):
            part = SimpleNamespace(inline_data=SimpleNamespace(data=fake_pcm))
            cand = SimpleNamespace(content=SimpleNamespace(parts=[part]))
            return SimpleNamespace(candidates=[cand])

    txt_path, audio_path = save_dubbing_output(
        script_text="أهلاً بكم، النهارده هنتكلم عن MCP و AI Agents.",
        title="MCP Deep Dive",
        video_id="abc123XYZ89",
        output_dir=tmp_path,
        voice="Charon",
        rate=10,
        gemini_client=SimpleNamespace(models=StubModels()),
    )
    assert txt_path.exists()
    assert audio_path.exists() and audio_path.stat().st_size > 0
    assert txt_path.read_text(encoding="utf-8") == "أهلاً بكم، النهارده هنتكلم عن MCP و AI Agents."


def test_save_dubbing_output_leaves_no_orphan_txt_when_rate_invalid(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        save_dubbing_output(
            script_text="نص عربي سليم.",
            title="Should Not Write",
            video_id="dQw4w9WgXcQ",
            output_dir=tmp_path,
            rate="+99%",
        )
    assert list(tmp_path.iterdir()) == []


def test_synthesize_speech_rejects_empty_text(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        synthesize_speech("   ", tmp_path / "empty.mp3")
