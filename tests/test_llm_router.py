"""Tests at the multi-provider LLM router and fallback-chain seam (src/llm_router.py)."""

from __future__ import annotations

import pytest

from src.llm_router import (
    AllProvidersFailedError,
    LLMRouter,
    ProviderRateLimitError,
    RouterConfig,
)
from src.models import ArabicStyle, DubbingMode, ProviderName


class FakeProvider:
    def __init__(
        self,
        name: str,
        model: str,
        responses: list[str | Exception],
    ) -> None:
        self.name = name
        self.model = model
        self._responses = list(responses)
        self.calls: list[tuple[str, str]] = []

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        if not self._responses:
            raise RuntimeError("No more fake responses configured")
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


def test_router_config_from_env_reads_all_four_providers_and_defaults() -> None:
    env = {
        "GEMINI_API_KEY": "gem-key",
        "GROQ_API_KEY": "groq-key",
        "OPENROUTER_API_KEY": "or-key",
        "CUSTOM_OPENAI_BASE_URL": "http://localhost:11434/v1",
        "CUSTOM_OPENAI_API_KEY": "ollama",
        "CUSTOM_OPENAI_MODEL": "qwen2.5:14b",
    }
    cfg = RouterConfig.from_env(env=env, load_dotenv_file=False)

    assert cfg.configured_providers() == [
        ProviderName.GEMINI,
        ProviderName.GROQ,
        ProviderName.OPENROUTER,
        ProviderName.CUSTOM,
    ]
    assert cfg.gemini_model == "gemini-2.5-flash"
    assert cfg.groq_model == "llama-3.3-70b-versatile"
    assert cfg.custom_model == "qwen2.5:14b"


def test_router_prefers_selected_provider_and_falls_back_on_429() -> None:
    gemini = FakeProvider("gemini", "gemini-2.5-flash", [ProviderRateLimitError("429 quota exceeded")])
    groq = FakeProvider("groq", "llama-3.3-70b-versatile", ["أهلاً بكم في شرح MCP و AI Agents."])
    openrouter = FakeProvider("openrouter", "free-model", ["fallback 3"])

    router = LLMRouter(providers={"gemini": gemini, "groq": groq, "openrouter": openrouter})

    result = router.generate(
        system_prompt="sys",
        user_prompt="usr",
        preferred_provider=ProviderName.GEMINI,
    )

    assert result.provider == "groq"
    assert result.text == "أهلاً بكم في شرح MCP و AI Agents."
    assert len(result.failures) == 1
    assert result.failures[0].provider == "gemini"
    assert result.failures[0].is_rate_limit is True
    assert len(openrouter.calls) == 0


def test_router_respects_non_default_primary_provider_selection() -> None:
    gemini = FakeProvider("gemini", "gemini-2.5-flash", ["from gemini"])
    groq = FakeProvider("groq", "llama-3.3-70b-versatile", ["from groq"])

    router = LLMRouter(providers={"gemini": gemini, "groq": groq})

    result = router.generate("sys", "usr", preferred_provider=ProviderName.GROQ)
    assert result.provider == "groq"
    assert result.text == "from groq"
    assert len(gemini.calls) == 0


def test_router_raises_aggregated_error_when_all_providers_fail() -> None:
    gemini = FakeProvider("gemini", "gemini-2.5-flash", [ProviderRateLimitError("429")])
    groq = FakeProvider("groq", "llama-3.3-70b-versatile", [RuntimeError("503 service unavailable")])
    router = LLMRouter(providers={"gemini": gemini, "groq": groq})

    with pytest.raises(AllProvidersFailedError) as exc_info:
        router.generate("sys", "usr", preferred_provider=ProviderName.AUTO)

    assert len(exc_info.value.failures) == 2
    assert "gemini" in str(exc_info.value)
    assert "groq" in str(exc_info.value)


def test_translate_chunks_handles_mid_video_fallback_and_sanitizes_output() -> None:
    # Chunk 1 succeeds on Gemini, Chunk 2 hits 429 on Gemini and falls back to Groq
    gemini = FakeProvider(
        "gemini",
        "gemini-2.5-flash",
        ["**الجزء الأول** عن `AI Agents`.", ProviderRateLimitError("429 mid-video")],
    )
    groq = FakeProvider(
        "groq",
        "llama-3.3-70b-versatile",
        ["- الجزء الثاني عن `Docker` و `MCP`."],
    )
    router = LLMRouter(providers={"gemini": gemini, "groq": groq})

    progress_events: list[tuple[int, int, str]] = []
    script, providers_used, failures = router.translate_chunks(
        chunks=["Chunk one text.", "Chunk two text."],
        mode=DubbingMode.FULL,
        style=ArabicStyle.EGYPTIAN,
        preferred_provider=ProviderName.GEMINI,
        on_progress=lambda i, total, provider: progress_events.append((i, total, provider)),
    )

    assert "*" not in script
    assert "`" not in script
    assert "AI Agents" in script
    assert "Docker" in script and "MCP" in script
    assert providers_used == ("gemini", "groq")
    assert len(failures) == 1
    assert progress_events == [(1, 2, "gemini"), (2, 2, "groq")]


def test_translate_chunks_runs_synthesis_pass_for_multi_chunk_summary() -> None:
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

    script, providers_used, _ = router.translate_chunks(
        chunks=["Part 1.", "Part 2."],
        mode=DubbingMode.SUMMARY,
        style=ArabicStyle.MSA,
        preferred_provider=ProviderName.GROQ,
    )

    assert len(groq.calls) == 3  # 2 chunks + 1 synthesis pass
    assert script == "الملخص النهائي الشامل عن Prompt و RAG و Model Routing."
    assert providers_used == ("groq",)
