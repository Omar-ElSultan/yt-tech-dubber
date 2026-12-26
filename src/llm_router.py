"""Multi-provider free AI Router with automatic Fallback Chain (Gemini, Groq, OpenRouter, Custom)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, Mapping, Protocol

from dotenv import load_dotenv

from src.models import (
    ArabicStyle,
    DubbingMode,
    ProviderFailure,
    ProviderName,
    TranslationResult,
)
from src.prompts import build_synthesis_prompts, build_translation_prompts
from src.sanitizer import sanitize_for_tts

PROVIDER_PRIORITY: tuple[ProviderName, ...] = (
    ProviderName.GEMINI,
    ProviderName.GROQ,
    ProviderName.OPENROUTER,
    ProviderName.CUSTOM,
)

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
DEFAULT_OPENROUTER_MODEL = "meta-llama/llama-3.3-70b-instruct:free"

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


class ProviderError(RuntimeError):
    """Base error raised by an AI Provider adapter."""


class ProviderRateLimitError(ProviderError):
    """Raised when an AI Provider returns HTTP 429 / quota exhaustion."""


class AllProvidersFailedError(RuntimeError):
    """Raised when every AI Provider in the Fallback Chain fails."""

    def __init__(self, failures: list[ProviderFailure]) -> None:
        self.failures = tuple(failures)
        if not failures:
            msg = (
                "No AI providers are configured. Copy .env.example to .env and add at least one "
                "API key (GEMINI_API_KEY, GROQ_API_KEY, OPENROUTER_API_KEY, or CUSTOM_OPENAI_*)."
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
    openrouter_api_key: str = ""
    openrouter_model: str = DEFAULT_OPENROUTER_MODEL
    openrouter_site_url: str = "http://localhost:7860"
    openrouter_app_name: str = "yt-tech-dubber"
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
            load_dotenv(override=False)
        source = env if env is not None else os.environ

        def _get(key: str, default: str = "") -> str:
            return (source.get(key) or default).strip()

        return cls(
            gemini_api_key=_get("GEMINI_API_KEY"),
            gemini_model=_get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
            groq_api_key=_get("GROQ_API_KEY"),
            groq_model=_get("GROQ_MODEL", DEFAULT_GROQ_MODEL),
            openrouter_api_key=_get("OPENROUTER_API_KEY"),
            openrouter_model=_get("OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL),
            openrouter_site_url=_get("OPENROUTER_SITE_URL", "http://localhost:7860"),
            openrouter_app_name=_get("OPENROUTER_APP_NAME", "yt-tech-dubber"),
            custom_base_url=_get("CUSTOM_OPENAI_BASE_URL"),
            custom_api_key=_get("CUSTOM_OPENAI_API_KEY"),
            custom_model=_get("CUSTOM_OPENAI_MODEL"),
        )

    def configured_providers(self) -> list[ProviderName]:
        available: list[ProviderName] = []
        if self.gemini_api_key:
            available.append(ProviderName.GEMINI)
        if self.groq_api_key:
            available.append(ProviderName.GROQ)
        if self.openrouter_api_key:
            available.append(ProviderName.OPENROUTER)
        if self.custom_base_url and self.custom_api_key and self.custom_model:
            available.append(ProviderName.CUSTOM)
        return available


class GeminiProvider:
    """Google Gemini adapter using the official google-genai SDK."""

    name = ProviderName.GEMINI.value

    def __init__(self, api_key: str, model: str = DEFAULT_GEMINI_MODEL) -> None:
        self._api_key = api_key
        self.model = model
        self._client = None

    def _get_client(self):
        if self._client is None:
            from google import genai

            self._client = genai.Client(api_key=self._api_key)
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
        timeout: float = 90.0,
    ) -> None:
        self.name = name
        self.model = model
        self._api_key = api_key
        self._base_url = base_url
        self._default_headers = default_headers or {}
        self._timeout = timeout
        self._client = None

    def _get_client(self):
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
        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.4,
            )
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
    providers: dict[str, LLMProvider] = {}
    if config.gemini_api_key:
        providers[ProviderName.GEMINI.value] = GeminiProvider(
            api_key=config.gemini_api_key,
            model=config.gemini_model,
        )
    if config.groq_api_key:
        providers[ProviderName.GROQ.value] = OpenAICompatibleProvider(
            name=ProviderName.GROQ.value,
            api_key=config.groq_api_key,
            base_url=GROQ_BASE_URL,
            model=config.groq_model,
        )
    if config.openrouter_api_key:
        headers = {
            "HTTP-Referer": config.openrouter_site_url,
            "X-Title": config.openrouter_app_name,
        }
        providers[ProviderName.OPENROUTER.value] = OpenAICompatibleProvider(
            name=ProviderName.OPENROUTER.value,
            api_key=config.openrouter_api_key,
            base_url=OPENROUTER_BASE_URL,
            model=config.openrouter_model,
            default_headers=headers,
        )
    if config.custom_base_url and config.custom_api_key and config.custom_model:
        providers[ProviderName.CUSTOM.value] = OpenAICompatibleProvider(
            name=ProviderName.CUSTOM.value,
            api_key=config.custom_api_key,
            base_url=config.custom_base_url,
            model=config.custom_model,
        )
    return providers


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
        return cls(build_providers_from_config(config))

    @property
    def available_providers(self) -> list[str]:
        ordered = [p.value for p in PROVIDER_PRIORITY if p.value in self._providers]
        extras = [name for name in self._providers if name not in ordered]
        return ordered + extras

    def resolve_chain(self, preferred_provider: ProviderName | str = ProviderName.AUTO) -> list[str]:
        pref = (
            preferred_provider.value
            if isinstance(preferred_provider, ProviderName)
            else str(preferred_provider).strip().lower()
        )
        chain = list(self.available_providers)
        if pref and pref != ProviderName.AUTO.value and pref in chain:
            chain.remove(pref)
            chain.insert(0, pref)
        return chain

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        preferred_provider: ProviderName | str = ProviderName.AUTO,
    ) -> TranslationResult:
        pref = (
            preferred_provider.value
            if isinstance(preferred_provider, ProviderName)
            else str(preferred_provider).strip().lower()
        )
        chain = self.resolve_chain(pref)
        failures: list[ProviderFailure] = []

        if pref and pref != ProviderName.AUTO.value and pref not in self._providers:
            failures.append(
                ProviderFailure(
                    provider=pref,
                    error=f"Provider '{pref}' is not configured in .env.",
                    is_rate_limit=False,
                )
            )

        if not chain:
            raise AllProvidersFailedError(failures)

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
                failures.append(
                    ProviderFailure(provider=provider_name, error=str(exc), is_rate_limit=True)
                )
            except Exception as exc:
                is_429 = "429" in str(exc) or "rate limit" in str(exc).lower()
                failures.append(
                    ProviderFailure(provider=provider_name, error=str(exc), is_rate_limit=is_429)
                )

        raise AllProvidersFailedError(failures)

    def translate_chunks(
        self,
        chunks: list[str],
        mode: DubbingMode,
        style: ArabicStyle,
        *,
        preferred_provider: ProviderName | str = ProviderName.AUTO,
        on_progress: Callable[[int, int, str], None] | None = None,
    ) -> tuple[str, tuple[str, ...], tuple[ProviderFailure, ...]]:
        """Translate all Transcript Chunks, stitch seamlessly, and sanitize for TTS."""
        if not chunks:
            raise ValueError("Cannot translate an empty transcript.")

        translated_parts: list[str] = []
        providers_used: list[str] = []
        all_failures: list[ProviderFailure] = []
        total = len(chunks)

        for idx, chunk in enumerate(chunks, start=1):
            sys_prompt, usr_prompt = build_translation_prompts(
                chunk=chunk,
                mode=mode,
                style=style,
                chunk_index=idx,
                total_chunks=total,
            )
            result = self.generate(
                sys_prompt,
                usr_prompt,
                preferred_provider=preferred_provider,
            )
            translated_parts.append(result.text)
            if result.provider not in providers_used:
                providers_used.append(result.provider)
            all_failures.extend(result.failures)
            if on_progress is not None:
                on_progress(idx, total, result.provider)

        if mode == DubbingMode.SUMMARY and len(translated_parts) > 1:
            synth_sys, synth_usr = build_synthesis_prompts(translated_parts, style=style)
            synth_result = self.generate(
                synth_sys,
                synth_usr,
                preferred_provider=preferred_provider,
            )
            raw_script = synth_result.text
            if synth_result.provider not in providers_used:
                providers_used.append(synth_result.provider)
            all_failures.extend(synth_result.failures)
        else:
            raw_script = "\n\n".join(part.strip() for part in translated_parts if part.strip())

        clean_script = sanitize_for_tts(raw_script)
        return clean_script, tuple(providers_used), tuple(all_failures)
