"""Tests for the Google AI Studio-only LLM router and multi-key rotation (src/llm_router.py)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from google.genai import errors as genai_errors

from src.llm_router import (
    AllProvidersFailedError,
    DEFAULT_GEMINI_MODEL,
    GeminiProvider,
    LLMRouter,
    ProviderError,
    ProviderRateLimitError,
    RouterConfig,
    build_providers_from_config,
)
from src.models import ProviderName
from tests.conftest import FakeProvider


def test_router_config_from_env_reads_multiple_google_ai_studio_keys() -> None:
    env = {
        "GEMINI_API_KEY": "key-one",
        "GEMINI_API_KEY_2": "key-two",
        "GEMINI_API_KEY_3": "key-three",
        "GEMINI_API_KEYS": "key-two, key-four",
    }
    cfg = RouterConfig.from_env(env=env, load_dotenv_file=False)

    assert cfg.gemini_api_keys == ("key-one", "key-two", "key-three", "key-four")
    assert cfg.gemini_api_key == "key-one"
    assert cfg.configured_providers() == [ProviderName.GEMINI]
    assert cfg.configured_key_count() == 4
    assert cfg.gemini_model == DEFAULT_GEMINI_MODEL

    providers = build_providers_from_config(cfg)
    assert list(providers.keys()) == ["gemini", "gemini_key2", "gemini_key3", "gemini_key4"]
    assert all(isinstance(p, GeminiProvider) for p in providers.values())


def test_llm_router_from_env_raises_clear_setup_error_when_zero_keys_configured() -> None:
    router = LLMRouter.from_env(env={}, load_dotenv_file=False)
    assert router.available_providers == []

    with pytest.raises(AllProvidersFailedError) as exc_info:
        router.generate("sys", "usr", preferred_provider=ProviderName.GEMINI)

    assert "Google AI Studio" in str(exc_info.value)


def test_gemini_provider_falls_back_across_models_and_maps_errors() -> None:
    calls: list[str] = []

    class StubModels:
        def __init__(self, behavior):
            self._behavior = behavior
            self.last_kwargs = None

        def generate_content(self, **kwargs):
            calls.append(kwargs["model"])
            self.last_kwargs = kwargs
            return self._behavior(kwargs["model"])

    # Happy path
    ok_models = StubModels(lambda _m: SimpleNamespace(text="  شرح واضح عن MCP.  "))
    provider = GeminiProvider(api_key="k", model="gemini-2.5-flash", client=SimpleNamespace(models=ok_models))
    assert provider.generate("sys prompt", "user prompt") == "شرح واضح عن MCP."
    assert ok_models.last_kwargs["model"] == "gemini-2.5-flash"
    assert ok_models.last_kwargs["config"].system_instruction == "sys prompt"

    # First model hits 429, second Google AI Studio model succeeds
    calls.clear()
    err_429 = genai_errors.ClientError(
        429,
        {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "quota hit"}},
    )

    def _first_429(model_name: str):
        if model_name == "gemini-3.5-flash-lite":
            raise err_429
        return SimpleNamespace(text="نجح على الموديل الاحتياطي")

    fb_provider = GeminiProvider(
        api_key="k",
        model="gemini-3.5-flash-lite",
        fallback_models=("gemini-3.5-flash-lite", "gemini-2.5-flash"),
        client=SimpleNamespace(models=StubModels(_first_429)),
    )
    assert fb_provider.generate("sys", "usr") == "نجح على الموديل الاحتياطي"
    assert calls == ["gemini-3.5-flash-lite", "gemini-2.5-flash"]

    # All models hit 429 -> ProviderRateLimitError so router rotates to next key
    rl_provider = GeminiProvider(
        api_key="k",
        model="gemini-3.5-flash-lite",
        fallback_models=("gemini-3.5-flash-lite", "gemini-2.5-flash"),
        client=SimpleNamespace(models=StubModels(lambda _m: (_ for _ in ()).throw(err_429))),
    )
    with pytest.raises(ProviderRateLimitError):
        rl_provider.generate("sys", "usr")

    # Empty text -> ProviderError
    empty_provider = GeminiProvider(
        api_key="k",
        client=SimpleNamespace(models=StubModels(lambda _m: SimpleNamespace(text="   "))),
    )
    with pytest.raises(ProviderError):
        empty_provider.generate("sys", "usr")


def test_router_rotates_across_multiple_gemini_keys_on_429() -> None:
    key1 = FakeProvider("gemini", DEFAULT_GEMINI_MODEL, [ProviderRateLimitError("429 quota exceeded")])
    key2 = FakeProvider("gemini_key2", DEFAULT_GEMINI_MODEL, ["أهلاً بكم في شرح MCP و AI Agents."])
    key3 = FakeProvider("gemini_key3", DEFAULT_GEMINI_MODEL, ["unused"])

    router = LLMRouter(providers={"gemini": key1, "gemini_key2": key2, "gemini_key3": key3})

    result = router.generate("sys", "usr", preferred_provider=ProviderName.GEMINI)
    assert result.provider == "gemini_key2"
    assert result.text == "أهلاً بكم في شرح MCP و AI Agents."
    assert len(result.failures) == 1
    assert result.failures[0].provider == "gemini"
    assert result.failures[0].is_rate_limit is True
    assert len(key3.calls) == 0


def test_router_demotes_rate_limited_key_and_aggregates_all_failures() -> None:
    key1 = FakeProvider("gemini", DEFAULT_GEMINI_MODEL, [ProviderRateLimitError("429")])
    key2 = FakeProvider("gemini_key2", DEFAULT_GEMINI_MODEL, ["from key2"])
    router = LLMRouter(providers={"gemini": key1, "gemini_key2": key2})

    assert router.resolve_chain(ProviderName.GEMINI, demoted_providers=["gemini"]) == [
        "gemini_key2",
        "gemini",
    ]
    res = router.generate("sys", "usr", demoted_providers=["gemini"])
    assert res.provider == "gemini_key2"
    assert len(key1.calls) == 0

    fail_router = LLMRouter(
        providers={
            "gemini": FakeProvider("gemini", DEFAULT_GEMINI_MODEL, [ProviderRateLimitError("429")]),
            "gemini_key2": FakeProvider("gemini_key2", DEFAULT_GEMINI_MODEL, [RuntimeError("503 down")]),
        }
    )
    with pytest.raises(AllProvidersFailedError) as exc_info:
        fail_router.generate("sys", "usr")
    assert "gemini" in str(exc_info.value)
    assert "gemini_key2" in str(exc_info.value)
