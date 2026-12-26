"""Multi-provider free AI Router with automatic Fallback Chain (Gemini, Groq, OpenRouter, Custom)."""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from typing import Iterable, Mapping, Protocol

from src.diagnostics import log_event, log_issue
from src.models import ProviderFailure, ProviderName, TranslationResult
from src.paths import get_env_file_path
from src.secrets_store import decrypt_secret, is_encrypted_value, load_app_env

PROVIDER_PRIORITY: tuple[ProviderName, ...] = (
    ProviderName.GEMINI,
    ProviderName.GROQ,
    ProviderName.NVIDIA,
    ProviderName.OPENROUTER,
    ProviderName.FREEAI,
    ProviderName.CUSTOM,
)

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
DEFAULT_OPENROUTER_MODEL = "nvidia/nemotron-3.5-lightning:free"
DEFAULT_NVIDIA_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
DEFAULT_FREEAI_MODEL = "cheaperinference/nemotron-3.5-lightning-free"

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
FREEAI_BASE_URL = "https://www.freeai.com/api/v1"
LOCAL_ENDPOINT_FALLBACK_KEY = "local-no-key"


class ProviderError(RuntimeError):
    """Base error raised by an AI Provider adapter."""


class ProviderRateLimitError(ProviderError):
    """Raised when an AI Provider returns HTTP 429 / quota exhaustion."""


class AllProvidersFailedError(RuntimeError):
    """Raised when every AI Provider in the Fallback Chain fails."""

    def __init__(self, failures: list[ProviderFailure], *, no_configured_providers: bool = False) -> None:
        self.failures = tuple(failures)
        if no_configured_providers or not failures:
            msg = (
                "No AI providers are configured. Copy .env.example to .env and add at least one "
                "API key (GEMINI_API_KEY, GROQ_API_KEY, NVIDIA_API_KEY, OPENROUTER_API_KEY, "
                "FREEAI_API_KEY, or CUSTOM_OPENAI_BASE_URL + CUSTOM_OPENAI_MODEL)."
            )
        else:
            details = "; ".join(
                f"{f.provider} ({'429 rate-limit' if f.is_rate_limit else 'error'}): {f.error}"
                for f in failures
            )
            msg = f"All configured AI providers failed: {details}"
        super().__init__(msg)


class LLMProvider(Protocol):
    """Minimal external-boundary protocol for an AI Provider adapter."""

    name: str
    model: str

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        ...


@dataclass(frozen=True)
class RouterConfig:
    """Environment configuration for all supported AI Providers."""

    gemini_api_key: str = ""
    gemini_model: str = DEFAULT_GEMINI_MODEL
    groq_api_key: str = ""
    groq_model: str = DEFAULT_GROQ_MODEL
    nvidia_api_key: str = ""
    nvidia_model: str = DEFAULT_NVIDIA_MODEL
    nvidia_base_url: str = NVIDIA_BASE_URL
    openrouter_api_key: str = ""
    openrouter_model: str = DEFAULT_OPENROUTER_MODEL
    openrouter_site_url: str = "http://localhost:7860"
    openrouter_app_name: str = "yt-tech-dubber"
    freeai_api_key: str = ""
    freeai_model: str = DEFAULT_FREEAI_MODEL
    freeai_base_url: str = FREEAI_BASE_URL
    custom_base_url: str = ""
    custom_api_key: str = ""
    custom_model: str = ""

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        load_dotenv_file: bool = True,
    ) -> RouterConfig:
        if load_dotenv_file and env is None:
            load_app_env(env_path=get_env_file_path(), override=False)
        source = env if env is not None else os.environ

        def _get(key: str, default: str = "") -> str:
            raw = (source.get(key) or default).strip()
            if raw and is_encrypted_value(raw):
                try:
                    return decrypt_secret(raw)
                except ValueError:
                    return ""
            return raw

        return cls(
            gemini_api_key=_get("GEMINI_API_KEY"),
            gemini_model=_get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
            groq_api_key=_get("GROQ_API_KEY"),
            groq_model=_get("GROQ_MODEL", DEFAULT_GROQ_MODEL),
            nvidia_api_key=_get("NVIDIA_API_KEY"),
            nvidia_model=_get("NVIDIA_MODEL", DEFAULT_NVIDIA_MODEL),
            nvidia_base_url=_get("NVIDIA_BASE_URL", NVIDIA_BASE_URL),
            openrouter_api_key=_get("OPENROUTER_API_KEY"),
            openrouter_model=_get("OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL),
            openrouter_site_url=_get("OPENROUTER_SITE_URL", "http://localhost:7860"),
            openrouter_app_name=_get("OPENROUTER_APP_NAME", "yt-tech-dubber"),
            freeai_api_key=_get("FREEAI_API_KEY"),
            freeai_model=_get("FREEAI_MODEL", DEFAULT_FREEAI_MODEL),
            freeai_base_url=_get("FREEAI_BASE_URL", FREEAI_BASE_URL),
            custom_base_url=_get("CUSTOM_OPENAI_BASE_URL"),
            custom_api_key=_get("CUSTOM_OPENAI_API_KEY"),
            custom_model=_get("CUSTOM_OPENAI_MODEL"),
        )

    def build_providers(self) -> dict[str, LLMProvider]:
        """Instantiate adapters for every configured AI Provider."""
        providers: dict[str, LLMProvider] = {}
        if self.gemini_api_key:
            providers[ProviderName.GEMINI.value] = GeminiProvider(
                api_key=self.gemini_api_key,
                model=self.gemini_model,
            )
        if self.groq_api_key:
            providers[ProviderName.GROQ.value] = OpenAICompatibleProvider(
                name=ProviderName.GROQ.value,
                api_key=self.groq_api_key,
                base_url=GROQ_BASE_URL,
                model=self.groq_model,
            )
        if self.nvidia_api_key:
            providers[ProviderName.NVIDIA.value] = OpenAICompatibleProvider(
                name=ProviderName.NVIDIA.value,
                api_key=self.nvidia_api_key,
                base_url=self.nvidia_base_url,
                model=self.nvidia_model,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
        if self.openrouter_api_key:
            headers = {
                "HTTP-Referer": self.openrouter_site_url,
                "X-Title": self.openrouter_app_name,
            }
            providers[ProviderName.OPENROUTER.value] = OpenAICompatibleProvider(
                name=ProviderName.OPENROUTER.value,
                api_key=self.openrouter_api_key,
                base_url=OPENROUTER_BASE_URL,
                model=self.openrouter_model,
                default_headers=headers,
                extra_body={"reasoning": {"effort": "none"}},
            )
        if self.freeai_api_key:
            providers[ProviderName.FREEAI.value] = OpenAICompatibleProvider(
                name=ProviderName.FREEAI.value,
                api_key=self.freeai_api_key,
                base_url=self.freeai_base_url,
                model=self.freeai_model,
            )
        if self.custom_base_url and self.custom_model:
            providers[ProviderName.CUSTOM.value] = OpenAICompatibleProvider(
                name=ProviderName.CUSTOM.value,
                api_key=self.custom_api_key or LOCAL_ENDPOINT_FALLBACK_KEY,
                base_url=self.custom_base_url,
                model=self.custom_model,
            )
        return providers

    def configured_providers(self) -> list[ProviderName]:
        built = self.build_providers()
        return [p for p in PROVIDER_PRIORITY if p.value in built]


class GeminiProvider:
    """Google Gemini adapter using the official google-genai SDK."""

    name = ProviderName.GEMINI.value

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_GEMINI_MODEL,
        *,
        client: object | None = None,
    ) -> None:
        self._api_key = api_key
        self.model = model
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
        try:
            response = client.models.generate_content(
                model=self.model,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.4,
                ),
            )
        except genai_errors.APIError as exc:
            code = getattr(exc, "code", None)
            status = str(getattr(exc, "status", "") or "")
            if code == 429 or status == "RESOURCE_EXHAUSTED" or "429" in str(exc):
                raise ProviderRateLimitError(f"Gemini rate limit (429): {exc}") from exc
            raise ProviderError(f"Gemini API error ({code}): {exc}") from exc
        except Exception as exc:
            if "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc):
                raise ProviderRateLimitError(f"Gemini rate limit: {exc}") from exc
            raise ProviderError(f"Gemini request failed: {exc}") from exc

        text = (getattr(response, "text", None) or "").strip()
        if not text:
            raise ProviderError("Gemini returned an empty response.")
        return text


class OpenAICompatibleProvider:
    """Unified adapter for Groq, OpenRouter, and custom OpenAI-compatible endpoints."""

    def __init__(
        self,
        *,
        name: str,
        api_key: str,
        base_url: str,
        model: str,
        default_headers: dict[str, str] | None = None,
        extra_body: dict[str, object] | None = None,
        timeout: float = 45.0,
        client: object | None = None,
    ) -> None:
        self.name = name
        self.model = model
        self._api_key = api_key
        self._base_url = base_url
        self._default_headers = default_headers or {}
        self._extra_body = extra_body
        self._timeout = timeout
        self._client = client
        self._client_lock = threading.Lock()

    def _get_client(self):
        if self._client is None:
            with self._client_lock:
                if self._client is None:
                    from openai import OpenAI

                    self._client = OpenAI(
                        api_key=self._api_key,
                        base_url=self._base_url,
                        default_headers=self._default_headers or None,
                        max_retries=1,
                        timeout=self._timeout,
                    )
        return self._client

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        from openai import APIStatusError, RateLimitError

        client = self._get_client()
        request_kwargs: dict[str, object] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.4,
        }
        if self._extra_body:
            request_kwargs["extra_body"] = self._extra_body
        try:
            # Guard against keepalive whitespace streams that defeat per-read socket timeouts.
            from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError

            pool = ThreadPoolExecutor(max_workers=1)
            try:
                future = pool.submit(client.chat.completions.create, **request_kwargs)
                response = future.result(timeout=self._timeout + 10.0)
            except FutureTimeoutError as exc:
                raise ProviderError(
                    f"{self.name} exceeded wall-clock timeout ({self._timeout + 10.0:.0f}s)."
                ) from exc
            finally:
                pool.shutdown(wait=False, cancel_futures=True)
        except RateLimitError as exc:
            raise ProviderRateLimitError(f"{self.name} rate limit (429): {exc}") from exc
        except APIStatusError as exc:
            if exc.status_code == 429:
                raise ProviderRateLimitError(f"{self.name} rate limit (429): {exc}") from exc
            raise ProviderError(f"{self.name} API error ({exc.status_code}): {exc}") from exc
        except Exception as exc:
            if "429" in str(exc):
                raise ProviderRateLimitError(f"{self.name} rate limit: {exc}") from exc
            raise ProviderError(f"{self.name} request failed: {exc}") from exc

        choices = getattr(response, "choices", None) or []
        content = (choices[0].message.content if choices else "") or ""
        text = content.strip()
        if not text:
            raise ProviderError(f"{self.name} returned an empty response.")
        return text


def build_providers_from_config(config: RouterConfig) -> dict[str, LLMProvider]:
    """Instantiate configured provider adapters according to RouterConfig."""
    return config.build_providers()


def _normalize_provider_name(provider: ProviderName | str) -> str:
    if isinstance(provider, ProviderName):
        return provider.value
    return str(provider).strip().lower()


class LLMRouter:
    """Routes prompts across configured AI Providers with automatic Fallback Chain."""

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
        ordered = [p.value for p in PROVIDER_PRIORITY if p.value in self._providers]
        extras = [name for name in self._providers if name not in ordered]
        return ordered + extras

    def resolve_chain(
        self,
        preferred_provider: ProviderName | str = ProviderName.AUTO,
        *,
        demoted_providers: Iterable[str] = (),
    ) -> list[str]:
        pref = _normalize_provider_name(preferred_provider)
        chain = list(self.available_providers)
        if pref and pref != ProviderName.AUTO.value and pref in chain:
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
        preferred_provider: ProviderName | str = ProviderName.AUTO,
        demoted_providers: Iterable[str] = (),
    ) -> TranslationResult:
        pref = _normalize_provider_name(preferred_provider)
        chain = self.resolve_chain(pref, demoted_providers=demoted_providers)
        failures: list[ProviderFailure] = []

        if not chain:
            err = AllProvidersFailedError([], no_configured_providers=True)
            log_issue("llm_router", str(err), exc=err)
            raise err

        if pref and pref != ProviderName.AUTO.value and pref not in self._providers:
            failures.append(
                ProviderFailure(
                    provider=pref,
                    error=f"Provider '{pref}' is not configured in .env.",
                    is_rate_limit=False,
                )
            )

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
                log_event("llm_router", f"Provider {provider_name} hit 429 rate limit: {exc}", level="WARNING")
                failures.append(
                    ProviderFailure(provider=provider_name, error=str(exc), is_rate_limit=True)
                )
            except Exception as exc:
                log_event("llm_router", f"Provider {provider_name} failed: {exc}", level="WARNING")
                is_429 = "429" in str(exc) or "rate limit" in str(exc).lower()
                failures.append(
                    ProviderFailure(provider=provider_name, error=str(exc), is_rate_limit=is_429)
                )

        err = AllProvidersFailedError(failures)
        log_issue("llm_router", str(err), exc=err, context={"preferred": pref})
        raise err
