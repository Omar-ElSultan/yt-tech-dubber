"""Tests at the multi-provider LLM router and provider-adapter seams (src/llm_router.py)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from google.genai import errors as genai_errors

from src.llm_router import (
    AllProvidersFailedError,
    GeminiProvider,
    LLMRouter,
    OpenAICompatibleProvider,
    ProviderError,
    ProviderRateLimitError,
    RouterConfig,
    build_providers_from_config,
)
from src.models import ProviderName
from tests.conftest import FakeProvider


def test_router_config_from_env_reads_all_providers_including_nvidia_freeai_and_keyless_custom() -> None:
    env = {
        "GEMINI_API_KEY": "gem-key",
        "GROQ_API_KEY": "groq-key",
        "NVIDIA_API_KEY": "nv-key",
        "OPENROUTER_API_KEY": "or-key",
        "FREEAI_API_KEY": "fai-key",
        "CUSTOM_OPENAI_BASE_URL": "http://localhost:11434/v1",
        "CUSTOM_OPENAI_MODEL": "qwen2.5:14b",
    }
    cfg = RouterConfig.from_env(env=env, load_dotenv_file=False)

    assert cfg.configured_providers() == [
        ProviderName.GEMINI,
        ProviderName.GROQ,
        ProviderName.NVIDIA,
        ProviderName.OPENROUTER,
        ProviderName.FREEAI,
        ProviderName.CUSTOM,
    ]
    assert cfg.gemini_model == "gemini-3.5-flash-lite"
    assert cfg.groq_model == "llama-3.3-70b-versatile"
    assert cfg.nvidia_model == "nvidia/nemotron-3.5-super-vl-120b-a12b"
    assert cfg.openrouter_model == "nvidia/nemotron-3.5-lightning:free"
    assert cfg.freeai_model == "cheaperinference/nemotron-3.5-lightning-free"
    assert cfg.custom_model == "qwen2.5:14b"

    providers = build_providers_from_config(cfg)
    assert isinstance(providers["gemini"], GeminiProvider)
    assert isinstance(providers["groq"], OpenAICompatibleProvider)
    assert isinstance(providers["nvidia"], OpenAICompatibleProvider)
    assert isinstance(providers["openrouter"], OpenAICompatibleProvider)
    assert isinstance(providers["freeai"], OpenAICompatibleProvider)
    assert isinstance(providers["custom"], OpenAICompatibleProvider)
    assert providers["openrouter"]._default_headers["X-Title"] == "yt-tech-dubber"
    assert providers["custom"]._api_key == "local-no-key"


def test_llm_router_from_env_raises_clear_setup_error_when_zero_providers_configured() -> None:
    router = LLMRouter.from_env(env={}, load_dotenv_file=False)
    assert router.available_providers == []

    with pytest.raises(AllProvidersFailedError) as exc_info:
        router.generate("sys", "usr", preferred_provider=ProviderName.GEMINI)

    assert "No AI providers are configured" in str(exc_info.value)


def test_gemini_provider_maps_429_and_empty_responses_cleanly() -> None:
    class StubModels:
        def __init__(self, behavior):
            self._behavior = behavior
            self.last_kwargs = None

        def generate_content(self, **kwargs):
            self.last_kwargs = kwargs
            return self._behavior()

    # Happy path
    ok_models = StubModels(lambda: SimpleNamespace(text="  شرح واضح عن MCP.  "))
    provider = GeminiProvider(api_key="k", model="gemini-2.5-flash", client=SimpleNamespace(models=ok_models))
    assert provider.generate("sys prompt", "user prompt") == "شرح واضح عن MCP."
    assert ok_models.last_kwargs["model"] == "gemini-2.5-flash"
    assert ok_models.last_kwargs["config"].system_instruction == "sys prompt"

    # 429 ClientError -> ProviderRateLimitError
    err_429 = genai_errors.ClientError(
        429,
        {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "quota hit"}},
    )
    rl_models = StubModels(lambda: (_ for _ in ()).throw(err_429))
    rl_provider = GeminiProvider(api_key="k", client=SimpleNamespace(models=rl_models))
    with pytest.raises(ProviderRateLimitError):
        rl_provider.generate("sys", "usr")

    # Empty text -> ProviderError
    empty_models = StubModels(lambda: SimpleNamespace(text="   "))
    empty_provider = GeminiProvider(api_key="k", client=SimpleNamespace(models=empty_models))
    with pytest.raises(ProviderError):
        empty_provider.generate("sys", "usr")


def test_openai_compatible_provider_maps_429_and_respects_adr_invariants() -> None:
    from openai import RateLimitError
    import httpx

    captured: dict = {}

    class StubCompletions:
        def __init__(self, behavior):
            self._behavior = behavior

        def create(self, **kwargs):
            captured["kwargs"] = kwargs
            return self._behavior()

    ok_resp = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=" شرح AI Agent "))])
    ok_client = SimpleNamespace(chat=SimpleNamespace(completions=StubCompletions(lambda: ok_resp)))
    provider = OpenAICompatibleProvider(
        name="groq",
        api_key="g-key",
        base_url="https://api.groq.com/openai/v1",
        model="llama-3.3-70b-versatile",
        client=ok_client,
    )
    assert provider.generate("sys", "usr") == "شرح AI Agent"
    # ADR 0001: never pass Groq-incompatible fields
    assert "logprobs" not in captured["kwargs"]
    assert "logit_bias" not in captured["kwargs"]

    # RateLimitError -> ProviderRateLimitError
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp = httpx.Response(429, request=req)
    rl_err = RateLimitError("Too many requests", response=resp, body={"error": "rate_limit"})
    rl_client = SimpleNamespace(chat=SimpleNamespace(completions=StubCompletions(lambda: (_ for _ in ()).throw(rl_err))))
    rl_provider = OpenAICompatibleProvider(
        name="groq",
        api_key="g-key",
        base_url="https://api.groq.com/openai/v1",
        model="llama-3.3-70b-versatile",
        client=rl_client,
    )
    with pytest.raises(ProviderRateLimitError):
        rl_provider.generate("sys", "usr")

    # Real OpenAI client wiring enforces ADR 0001 max_retries=1
    real_wired = OpenAICompatibleProvider(
        name="groq",
        api_key="test-key",
        base_url="https://api.groq.com/openai/v1",
        model="llama-3.3-70b-versatile",
    )
    assert real_wired._get_client().max_retries == 1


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


def test_router_respects_non_default_primary_and_demoted_providers() -> None:
    gemini = FakeProvider("gemini", "gemini-2.5-flash", ["from gemini"])
    groq = FakeProvider("groq", "llama-3.3-70b-versatile", ["from groq"])
    router = LLMRouter(providers={"gemini": gemini, "groq": groq})

    assert router.resolve_chain(ProviderName.GROQ) == ["groq", "gemini"]
    assert router.resolve_chain(ProviderName.GEMINI, demoted_providers=["gemini"]) == ["groq", "gemini"]

    result = router.generate("sys", "usr", preferred_provider=ProviderName.GROQ)
    assert result.provider == "groq"
    assert len(gemini.calls) == 0


def test_router_records_unconfigured_preferred_provider_and_falls_back() -> None:
    groq = FakeProvider("groq", "llama-3.3-70b-versatile", ["fallback ok"])
    router = LLMRouter(providers={"groq": groq})

    result = router.generate("sys", "usr", preferred_provider=ProviderName.GEMINI)
    assert result.provider == "groq"
    assert len(result.failures) == 1
    assert result.failures[0].provider == "gemini"


def test_router_raises_aggregated_error_when_all_providers_fail() -> None:
    gemini = FakeProvider("gemini", "gemini-2.5-flash", [ProviderRateLimitError("429")])
    groq = FakeProvider("groq", "llama-3.3-70b-versatile", [RuntimeError("503 service unavailable")])
    router = LLMRouter(providers={"gemini": gemini, "groq": groq})

    with pytest.raises(AllProvidersFailedError) as exc_info:
        router.generate("sys", "usr", preferred_provider=ProviderName.AUTO)

    assert len(exc_info.value.failures) == 2
    assert "gemini" in str(exc_info.value)
    assert "groq" in str(exc_info.value)
