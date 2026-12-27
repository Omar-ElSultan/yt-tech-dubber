"""Stateless-per-call segment dubber shared by live playback and batch export engines."""

from __future__ import annotations

import os
import threading
from concurrent.futures import CancelledError as FutureCancelledError
from typing import Sequence

from src.media.audio import DEFAULT_MAX_SPEEDUP, fit_pcm_to_window
from src.infra.diagnostics import log_event
from src.providers.gemini_gateway import GeminiGateway
from src.providers.llm_router import DEFAULT_GEMINI_MODEL, GEMINI_TEXT_FALLBACK_MODELS, LLMRouter
from src.domain.models import (
    ArabicStyle,
    DEFAULT_GEMINI_VOICE_ID,
    DEFAULT_SPEECH_RATE_PCT,
    DubbedSegment,
    ProviderFailure,
    TimedSegment,
)
from src.providers.prompts import build_live_segment_prompts
from src.providers.sanitizer import sanitize_for_tts
from src.pipeline.segment_store import SegmentStore
from src.providers.tts import (
    DEFAULT_GEMINI_TTS_MODEL,
    GEMINI_TTS_FALLBACK_MODELS,
    default_voice_for_env,
    format_speech_rate,
    parse_speech_rate_pct,
    resolve_voice,
    synthesize_speech,
)


def default_text_models() -> tuple[str, ...]:
    """Return ordered Google AI Studio text translation models from env + fallbacks."""
    primary = (os.environ.get("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    return tuple([primary] + [m for m in GEMINI_TEXT_FALLBACK_MODELS if m != primary])


def default_tts_models() -> tuple[str, ...]:
    """Return ordered Google AI Studio TTS models from env + fallbacks."""
    primary = (
        os.environ.get("GEMINI_TTS_MODEL") or DEFAULT_GEMINI_TTS_MODEL
    ).strip() or DEFAULT_GEMINI_TTS_MODEL
    return tuple([primary] + [m for m in GEMINI_TTS_FALLBACK_MODELS if m != primary])


class SegmentDubber:
    """Stateless-per-call translator, TTS synthesizer, tempo fitter, and cache committer.

    Shared by both ``LiveDubbingSession`` (real-time rolling playback) and
    ``ExportJobRunner`` (persistent batch export).
    """

    def __init__(
        self,
        *,
        gateway: GeminiGateway | None,
        store: SegmentStore,
        style: ArabicStyle = ArabicStyle.EGYPTIAN,
        voice: str = DEFAULT_GEMINI_VOICE_ID,
        rate_pct: int = DEFAULT_SPEECH_RATE_PCT,
        text_models: Sequence[str] = (),
        tts_models: Sequence[str] = (),
        router: LLMRouter | None = None,
        auto_fit_duration: bool = True,
        max_speedup: float = DEFAULT_MAX_SPEEDUP,
    ) -> None:
        self.gateway = gateway
        self.store = store
        self.style = style
        self.voice = resolve_voice((voice or "").strip() or default_voice_for_env())
        self.rate_pct = parse_speech_rate_pct(rate_pct)
        self.rate = format_speech_rate(self.rate_pct)
        cleaned_text = tuple(m.strip() for m in text_models if m and m.strip())
        cleaned_tts = tuple(m.strip() for m in tts_models if m and m.strip())
        self.text_models: tuple[str, ...] = cleaned_text or default_text_models()
        self.tts_models: tuple[str, ...] = cleaned_tts or default_tts_models()
        self.router = router
        self.auto_fit_duration = auto_fit_duration
        self.max_speedup = max_speedup

    @staticmethod
    def _check_cancel(cancel_event: threading.Event | None) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Segment dubbing cancelled.")

    def translate(
        self,
        seg: TimedSegment,
        *,
        previous_text: str = "",
        target_chars: int | None = None,
        demoted_providers: Sequence[str] = (),
        cancel_event: threading.Event | None = None,
    ) -> tuple[str, str, tuple[ProviderFailure, ...]]:
        """Translate one timed English segment into sanitized plain-text Arabic."""
        self._check_cancel(cancel_event)
        sys_prompt, usr_prompt = build_live_segment_prompts(
            segment_text=seg.text,
            style=self.style,
            duration_sec=seg.duration,
            previous_context=previous_text,
            target_chars=target_chars,
        )
        if self.router is not None:
            translation = self.router.generate(
                sys_prompt,
                usr_prompt,
                demoted_providers=demoted_providers,
            )
            raw_text = translation.text
            provider_name = translation.provider
            failures = translation.failures
        else:
            if self.gateway is None:
                raise RuntimeError("GeminiGateway is required for translation when no router is provided.")
            result = self.gateway.generate_text(
                models=self.text_models,
                system_prompt=sys_prompt,
                user_prompt=usr_prompt,
                temperature=0.4,
                cancel_event=cancel_event,
            )
            raw_text = result.value
            provider_name = result.key_slot
            failures = result.failures

        self._check_cancel(cancel_event)
        arabic_text = sanitize_for_tts(raw_text)
        if not arabic_text:
            raise RuntimeError(f"Empty Arabic translation returned for segment {seg.index}.")
        return arabic_text, provider_name, failures

    def _effective_tts_models(self, preferred_model: str | None) -> tuple[str, ...]:
        pref = (preferred_model or "").strip()
        if not pref:
            return self.tts_models
        return tuple([pref] + [m for m in self.tts_models if m != pref])

    def dub(
        self,
        seg: TimedSegment,
        *,
        previous_text: str = "",
        cancel_event: threading.Event | None = None,
        pretranslated: tuple[str, str, tuple[ProviderFailure, ...]] | None = None,
        preferred_voice: str | None = None,
        preferred_model: str | None = None,
        demoted_providers: Sequence[str] = (),
        meta_out: dict[str, str] | None = None,
    ) -> DubbedSegment:
        """Return cached segment if valid; otherwise translate, synthesize, fit, and commit."""
        self._check_cancel(cancel_event)
        cached = self.store.load(seg)
        if cached is not None:
            return cached

        if pretranslated is not None:
            arabic_text, provider_name, _failures = pretranslated
        else:
            arabic_text, provider_name, _failures = self.translate(
                seg,
                previous_text=previous_text,
                demoted_providers=demoted_providers,
                cancel_event=cancel_event,
            )

        self._check_cancel(cancel_event)
        eff_voice = (preferred_voice or "").strip() or self.voice
        eff_models = self._effective_tts_models(preferred_model)

        pcm_bytes, sample_rate, tts_meta = synthesize_speech(
            arabic_text,
            voice=eff_voice,
            rate=self.rate,
            style=self.style,
            gateway=self.gateway,
            cancel_event=cancel_event,
            preferred_model=preferred_model,
            models=eff_models,
            return_pcm=True,
        )
        self._check_cancel(cancel_event)

        winning_voice = (tts_meta.get("voice") or "").strip() or eff_voice
        winning_model = (tts_meta.get("model") or "").strip()

        raw_duration = (
            (len(pcm_bytes) // 2) / float(sample_rate) if sample_rate > 0 else 0.0
        )
        window = seg.duration
        if (
            self.auto_fit_duration
            and window > 0.0
            and raw_duration > window * self.max_speedup * 1.05
            and (cancel_event is None or not cancel_event.is_set())
        ):
            target_chars = max(1, int(len(arabic_text) * (window / raw_duration) * 0.9))
            try:
                short_text, short_provider, _short_failures = self.translate(
                    seg,
                    previous_text=previous_text,
                    target_chars=target_chars,
                    demoted_providers=demoted_providers,
                    cancel_event=cancel_event,
                )
                self._check_cancel(cancel_event)
                short_pcm, short_sr, short_meta = synthesize_speech(
                    short_text,
                    voice=winning_voice,
                    rate=self.rate,
                    style=self.style,
                    gateway=self.gateway,
                    cancel_event=cancel_event,
                    preferred_model=winning_model or preferred_model,
                    models=self._effective_tts_models(winning_model or preferred_model),
                    return_pcm=True,
                )
                self._check_cancel(cancel_event)
                short_duration = (
                    (len(short_pcm) // 2) / float(short_sr) if short_sr > 0 else 0.0
                )
                if short_pcm and (short_duration <= raw_duration or raw_duration <= 0.0):
                    arabic_text = short_text
                    provider_name = short_provider
                    pcm_bytes = short_pcm
                    sample_rate = short_sr
                    tts_meta = short_meta
                    winning_voice = (tts_meta.get("voice") or "").strip() or winning_voice
                    winning_model = (tts_meta.get("model") or "").strip() or winning_model
            except (FutureCancelledError, InterruptedError):
                raise
            except Exception as exc:
                log_event(
                    "segment_dubber",
                    f"Shortened re-synthesis skipped for segment {seg.index}: {exc}",
                    level="WARNING",
                    extra={"segment": seg.index},
                )

        if self.auto_fit_duration and pcm_bytes:
            self._check_cancel(cancel_event)
            pcm_bytes, _fitted_duration = fit_pcm_to_window(
                pcm_bytes,
                sample_rate,
                target_s=window,
                user_rate_pct=self.rate_pct,
                max_speedup=self.max_speedup,
            )

        self._check_cancel(cancel_event)

        if meta_out is not None:
            meta_out.update(
                {
                    "engine": "gemini",
                    "voice": winning_voice,
                    "model": winning_model,
                    "key_slot": tts_meta.get("key_slot", ""),
                }
            )

        return self.store.save(
            seg,
            arabic_text=arabic_text,
            pcm=pcm_bytes,
            sample_rate=sample_rate,
            provider=provider_name,
            tts_model=winning_model,
            voice=winning_voice,
        )
