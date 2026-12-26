"""Google AI Studio-only LLM router with multi-key and multi-model fallback rotation."""

from __future__ import annotations

import os
import re
import threading
from dataclasses import dataclass
from typing import Iterable, Mapping, Protocol

from src.diagnostics import log_event, log_issue
from src.models import ProviderFailure, ProviderName, TranslationResult
from src.secrets_store import get_gemini_api_keys

PROVIDER_PRIORITY: tuple[ProviderName, ...] = (ProviderName.GEMINI,)

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_TEXT_FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
)


class ProviderError(RuntimeError):
    """Base error raised by the Google AI Studio Gemini adapter."""


class ProviderRateLimitError(ProviderError):
    """Raised when Google AI Studio returns HTTP 429 / quota exhaustion across models on a key."""


class AllProvidersFailedError(RuntimeError):
    """Raised when every configured Google AI Studio key fails."""

    def __init__(self, failures: list[ProviderFailure], *, no_configured_providers: bool = False) -> None:
        self.failures = tuple(failures)
        if no_configured_providers or not failures:
            msg = (
                "لا يوجد مفتاح Google AI Studio (GEMINI_API_KEY) مهيأ. "
                "افتح الإعدادات وأضف مفتاحك المجاني من https://aistudio.google.com/apikey."
            )
        else:
            details = "; ".join(
                f"{f.provider} ({'429 rate-limit' if f.is_rate_limit else 'error'}): {f.error}"
                for f in failures
            )
            msg = f"فشلت جميع مفاتيح Google AI Studio المهيأة: {details}"
        super().__init__(msg)


class LLMProvider(Protocol):
    """Minimal external-boundary protocol for an AI Provider adapter."""

    name: str
    model: str

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        ...


@dataclass(frozen=True)
class RouterConfig:
    """Environment configuration for Google AI Studio (1..3+ rotated API keys)."""

    gemini_api_keys: tuple[str, ...] = ()
    gemini_model: str = DEFAULT_GEMINI_MODEL

    @property
    def gemini_api_key(self) -> str:
        return self.gemini_api_keys[0] if self.gemini_api_keys else ""

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        load_dotenv_file: bool = True,
    ) -> RouterConfig:
        keys = get_gemini_api_keys(env=env, load_env=load_dotenv_file)
        source = env if env is not None else os.environ
        model = (source.get("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
        return cls(gemini_api_keys=tuple(keys), gemini_model=model)

    def build_providers(self) -> dict[str, LLMProvider]:
        """Instantiate one GeminiProvider slot per configured Google AI Studio key."""
        providers: dict[str, LLMProvider] = {}
        for idx, key in enumerate(self.gemini_api_keys):
            slot_name = ProviderName.GEMINI.value if idx == 0 else f"gemini_key{idx + 1}"
            providers[slot_name] = GeminiProvider(
                api_key=key,
                model=self.gemini_model,
                name=slot_name,
                fallback_models=GEMINI_TEXT_FALLBACK_MODELS,
            )
        return providers

    def configured_providers(self) -> list[ProviderName]:
        return [ProviderName.GEMINI] if self.gemini_api_keys else []

    def configured_key_count(self) -> int:
        return len(self.gemini_api_keys)


class GeminiProvider:
    """Google AI Studio adapter using the official google-genai SDK with model fallback."""

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_GEMINI_MODEL,
        *,
        name: str = ProviderName.GEMINI.value,
        fallback_models: tuple[str, ...] = (),
        client: object | None = None,
    ) -> None:
        self.name = name
        self._api_key = api_key
        self.model = model
        self._fallback_models = tuple(fallback_models)
        self._client = client
        self._client_lock = threading.Lock()

    def _get_client(self):
        if self._client is None:
            with self._client_lock:
                if self._client is None:
                    from google import genai

                    self._client = genai.Client(
                        api_key=self._api_key,
                        http_options={"api_version": "v1beta"},
                    )
        return self._client

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        from google.genai import errors as genai_errors
        from google.genai import types

        client = self._get_client()
        model_chain = [self.model] + [m for m in self._fallback_models if m != self.model]
        last_rate_err: Exception | None = None
        last_err: Exception | None = None

        for candidate_model in model_chain:
            try:
                response = client.models.generate_content(
                    model=candidate_model,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        temperature=0.4,
                    ),
                )
            except genai_errors.APIError as exc:
                code = getattr(exc, "code", None)
                status = str(getattr(exc, "status", "") or "")
                low = str(exc).lower()
                if code in (401, 403) or "api_key_invalid" in low or status == "UNAUTHENTICATED":
                    raise ProviderError(
                        f"مفتاح Google AI Studio غير صالح أو غير مفعّل ({self.name}): {exc}"
                    ) from exc
                if code == 429 or status == "RESOURCE_EXHAUSTED" or re.search(r"(?<![a-z0-9])429(?![a-z0-9])", low):
                    last_rate_err = exc
                    log_event(
                        "llm_router",
                        f"{self.name} hit 429 on {candidate_model}; trying next Gemini model",
                        level="WARNING",
                    )
                    continue
                last_err = exc
                continue
            except Exception as exc:
                low = str(exc).lower()
                if "api_key_invalid" in low or "unauthenticated" in low:
                    raise ProviderError(
                        f"مفتاح Google AI Studio غير صالح أو غير مفعّل ({self.name}): {exc}"
                    ) from exc
                if "resource_exhausted" in low or re.search(r"(?<![a-z0-9])429(?![a-z0-9])", low):
                    last_rate_err = exc
                    log_event(
                        "llm_router",
                        f"{self.name} hit 429 on {candidate_model}; trying next Gemini model",
                        level="WARNING",
                    )
                    continue
                last_err = exc
                continue

            text = (getattr(response, "text", None) or "").strip()
            if not text:
                last_err = ProviderError(f"Gemini ({candidate_model}) returned an empty response.")
                continue
            return text

        if last_rate_err is not None:
            raise ProviderRateLimitError(
                f"Gemini rate limit (429) on {self.name}: {last_rate_err}"
            ) from last_rate_err
        if last_err is not None:
            raise ProviderError(f"Gemini request failed on {self.name}: {last_err}") from last_err
        raise ProviderError(f"Gemini request failed on {self.name}.")


def build_providers_from_config(config: RouterConfig) -> dict[str, LLMProvider]:
    """Instantiate configured Google AI Studio provider slots."""
    return config.build_providers()


def _normalize_provider_name(provider: ProviderName | str) -> str:
    if isinstance(provider, ProviderName):
        return provider.value
    return str(provider).strip().lower()


class LLMRouter:
    """Routes prompts across configured Google AI Studio API keys with automatic rotation."""

    def __init__(self, providers: Mapping[str, LLMProvider]) -> None:
        self._providers: dict[str, LLMProvider] = dict(providers)

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        load_dotenv_file: bool = True,
    ) -> LLMRouter:
        config = RouterConfig.from_env(env=env, load_dotenv_file=load_dotenv_file)
        return cls(config.build_providers())

    @property
    def available_providers(self) -> list[str]:
        ordered: list[str] = []
        if ProviderName.GEMINI.value in self._providers:
            ordered.append(ProviderName.GEMINI.value)
        rotated = sorted(
            (name for name in self._providers if name.startswith("gemini_key")),
            key=lambda s: int(s[len("gemini_key") :]) if s[len("gemini_key") :].isdigit() else 999,
        )
        ordered.extend(rotated)
        extras = [name for name in self._providers if name not in ordered]
        return ordered + extras

    def resolve_chain(
        self,
        preferred_provider: ProviderName | str = ProviderName.GEMINI,
        *,
        demoted_providers: Iterable[str] = (),
    ) -> list[str]:
        pref = _normalize_provider_name(preferred_provider)
        chain = list(self.available_providers)
        if pref and pref not in (ProviderName.AUTO.value, ProviderName.GEMINI.value) and pref in chain:
            chain.remove(pref)
            chain.insert(0, pref)

        demoted = [name for name in demoted_providers if name in chain]
        if demoted:
            healthy = [name for name in chain if name not in demoted]
            chain = healthy + demoted
        return chain

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        preferred_provider: ProviderName | str = ProviderName.GEMINI,
        demoted_providers: Iterable[str] = (),
    ) -> TranslationResult:
        pref = _normalize_provider_name(preferred_provider)
        chain = self.resolve_chain(pref, demoted_providers=demoted_providers)
        failures: list[ProviderFailure] = []

        if not chain:
            err = AllProvidersFailedError([], no_configured_providers=True)
            log_issue("llm_router", str(err), exc=err)
            raise err

        for provider_name in chain:
            adapter = self._providers[provider_name]
            try:
                text = adapter.generate(system_prompt, user_prompt)
                return TranslationResult(
                    text=text,
                    provider=provider_name,
                    model=adapter.model,
                    failures=tuple(failures),
                )
            except ProviderRateLimitError as exc:
                log_event(
                    "llm_router",
                    f"Key slot {provider_name} hit 429 rate limit: {exc}",
                    level="WARNING",
                )
                failures.append(
                    ProviderFailure(provider=provider_name, error=str(exc), is_rate_limit=True)
                )
            except Exception as exc:
                log_event(
                    "llm_router",
                    f"Key slot {provider_name} failed: {exc}",
                    level="WARNING",
                )
                is_429 = "429" in str(exc) or "rate limit" in str(exc).lower()
                failures.append(
                    ProviderFailure(provider=provider_name, error=str(exc), is_rate_limit=is_429)
                )

        err = AllProvidersFailedError(failures)
        log_issue("llm_router", str(err), exc=err, context={"preferred": pref})
        raise err
