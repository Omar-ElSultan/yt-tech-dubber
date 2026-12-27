"""Google AI Studio-only LLM router with multi-key and multi-model fallback via GeminiGateway."""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from typing import Iterable, Mapping, Protocol

from src.infra.diagnostics import log_event, log_issue
from src.providers.gemini_gateway import (
    GatewayExhaustedError,
    GeminiGateway,
    RetryPolicy,
    UsageLedger,
)
from src.domain.models import ProviderFailure, ProviderName, TranslationResult
from src.infra.secrets_store import get_gemini_api_keys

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

    def __init__(
        self,
        message: str,
        *,
        saw_daily_quota: bool = False,
        min_wait_s: float | None = None,
    ) -> None:
        super().__init__(message)
        self.saw_daily_quota: bool = saw_daily_quota
        self.min_wait_s: float | None = min_wait_s


class AllProvidersFailedError(RuntimeError):
    """Raised when every configured Google AI Studio key fails."""

    def __init__(
        self,
        failures: list[ProviderFailure],
        *,
        no_configured_providers: bool = False,
        saw_daily_quota: bool = False,
        min_wait_s: float | None = None,
    ) -> None:
        self.failures = tuple(failures)
        self.saw_daily_quota: bool = saw_daily_quota
        self.min_wait_s: float | None = min_wait_s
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

    def build_providers(
        self,
        *,
        gateway: GeminiGateway | None = None,
    ) -> dict[str, LLMProvider]:
        """Instantiate one GeminiProvider slot per configured Google AI Studio key."""
        providers: dict[str, LLMProvider] = {}
        for idx, key in enumerate(self.gemini_api_keys):
            slot_name = ProviderName.GEMINI.value if idx == 0 else f"gemini_key{idx + 1}"
            providers[slot_name] = GeminiProvider(
                api_key=key,
                model=self.gemini_model,
                name=slot_name,
                fallback_models=GEMINI_TEXT_FALLBACK_MODELS,
                gateway=gateway,
            )
        return providers

    def configured_providers(self) -> list[ProviderName]:
        return [ProviderName.GEMINI] if self.gemini_api_keys else []

    def configured_key_count(self) -> int:
        return len(self.gemini_api_keys)


class GeminiProvider:
    """Google AI Studio adapter delegating text generation and fallback to GeminiGateway."""

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_GEMINI_MODEL,
        *,
        name: str = ProviderName.GEMINI.value,
        fallback_models: tuple[str, ...] = (),
        client: object | None = None,
        gateway: GeminiGateway | None = None,
    ) -> None:
        self.name = name
        self._api_key = api_key
        self.model = model
        self._fallback_models = tuple(fallback_models)
        self._client = client
        self._gateway = gateway
        self._local_gateway: GeminiGateway | None = None
        self._gateway_lock = threading.Lock()

    def _get_gateway(self) -> tuple[GeminiGateway, str | None]:
        if self._gateway is not None:
            return self._gateway, self._api_key
        if self._local_gateway is None:
            with self._gateway_lock:
                if self._local_gateway is None:
                    if self._client is not None:
                        injected = self._client
                        self._local_gateway = GeminiGateway(
                            keys=[self._api_key],
                            slot_names=[self.name],
                            client_factory=lambda _k: injected,
                            policy=RetryPolicy(max_attempts_per_slot=1, base_delay_s=0.0),
                            ledger=UsageLedger(persist=False),
                        )
                    else:
                        self._local_gateway = GeminiGateway(
                            keys=[self._api_key],
                            slot_names=[self.name],
                            ledger=UsageLedger(persist=False),
                        )
        return self._local_gateway, None

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        cancel_event: threading.Event | None = None,
    ) -> str:
        gw, only_key = self._get_gateway()
        model_chain = [self.model] + [m for m in self._fallback_models if m != self.model]
        try:
            result = gw.generate_text(
                models=model_chain,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=0.4,
                cancel_event=cancel_event,
                only_key=only_key,
            )
            return result.value
        except GatewayExhaustedError as exc:
            has_rate_limit = exc.saw_daily_quota or any(f.is_rate_limit for f in exc.failures)
            if exc.saw_auth and not has_rate_limit:
                raise ProviderError(
                    f"مفتاح Google AI Studio غير صالح أو غير مفعّل ({self.name}): {exc}"
                ) from (exc.last_error or exc)
            if has_rate_limit:
                raise ProviderRateLimitError(
                    f"Gemini rate limit (429) on {self.name}: {exc}",
                    saw_daily_quota=exc.saw_daily_quota,
                    min_wait_s=exc.min_wait_s,
                ) from (exc.last_error or exc)
            raise ProviderError(
                f"Gemini request failed on {self.name}: {exc}"
            ) from (exc.last_error or exc)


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
        gateway: GeminiGateway | None = None,
    ) -> LLMRouter:
        config = RouterConfig.from_env(env=env, load_dotenv_file=load_dotenv_file)
        return cls(config.build_providers(gateway=gateway))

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
        *,
        demoted_providers: Iterable[str] = (),
    ) -> list[str]:
        chain = list(self.available_providers)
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
        demoted_providers: Iterable[str] = (),
    ) -> TranslationResult:
        chain = self.resolve_chain(demoted_providers=demoted_providers)
        failures: list[ProviderFailure] = []
        saw_daily_quota = False
        min_wait_s: float | None = None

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
                if exc.saw_daily_quota:
                    saw_daily_quota = True
                if exc.min_wait_s is not None:
                    min_wait_s = (
                        exc.min_wait_s
                        if min_wait_s is None
                        else min(min_wait_s, exc.min_wait_s)
                    )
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

        err = AllProvidersFailedError(
            failures,
            saw_daily_quota=saw_daily_quota,
            min_wait_s=min_wait_s,
        )
        log_issue("llm_router", str(err), exc=err)
        raise err
