"""Opt-in paid-tier Google AI Studio Batch API runner built on GeminiGateway primitives."""

from __future__ import annotations

import os
import time
import threading
from dataclasses import dataclass
from typing import Any, Callable, Generic, Sequence, TypeVar

from src.infra.diagnostics import log_event, log_json, redact_secrets
from src.providers.gemini_gateway import GeminiGateway, classify_error

T = TypeVar("T")

_TERMINAL_STATES: frozenset[str] = frozenset(
    {
        "JOB_STATE_SUCCEEDED",
        "JOB_STATE_PARTIALLY_SUCCEEDED",
        "JOB_STATE_FAILED",
        "JOB_STATE_CANCELLED",
        "JOB_STATE_EXPIRED",
    }
)


def is_batch_api_enabled() -> bool:
    """Return True when paid-tier Gemini Batch API mode is explicitly opted in."""
    raw = (os.environ.get("GEMINI_USE_BATCH_API") or "").strip().lower()
    return raw in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class BatchItemResult(Generic[T]):
    """Outcome for a single request within a Gemini Batch API job."""

    index: int
    value: T | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and self.value is not None


class BatchJobError(RuntimeError):
    """Raised when a Gemini Batch API job fails, expires, or cannot be started."""

    def __init__(self, message: str, *, job_name: str | None = None, state: str | None = None) -> None:
        super().__init__(redact_secrets(message))
        self.job_name = job_name
        self.state = state


def _state_name(job: Any) -> str:
    state = getattr(job, "state", None)
    if state is None:
        return "JOB_STATE_UNSPECIFIED"
    if isinstance(state, str):
        return state
    return str(getattr(state, "name", state))


def _extract_text(response: Any) -> str | None:
    text = getattr(response, "text", None)
    if isinstance(text, str) and text.strip():
        return text.strip()
    return None


def _extract_pcm(response: Any) -> bytes | None:
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return None
    parts = getattr(getattr(candidates[0], "content", None), "parts", None) or []
    if not parts:
        return None
    inline = getattr(parts[0], "inline_data", None)
    data = getattr(inline, "data", None)
    return bytes(data) if data else None


class GeminiBatchRunner:
    """Submit, poll, and cancel inline Gemini Batch API jobs for paid-tier bulk exports."""

    def __init__(
        self,
        gateway: GeminiGateway,
        *,
        poll_interval_s: float = 5.0,
        max_wait_s: float = 1800.0,
        clock: Callable[[], float] | None = None,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        self._gateway = gateway
        self._poll_interval_s = max(0.05, float(poll_interval_s))
        self._max_wait_s = max(1.0, float(max_wait_s))
        self._clock = clock or getattr(gateway, "_clock", time.monotonic)
        self._sleep = sleep or getattr(gateway, "_sleep", time.sleep)

    def _sleep_cancelable(self, seconds: float, cancel_event: threading.Event | None) -> None:
        remaining = max(0.0, seconds)
        while remaining > 0.0:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Gemini batch job cancelled.")
            slice_s = min(0.25, remaining)
            self._sleep(slice_s)
            remaining -= slice_s

    def _acquire_client(self) -> tuple[str, Any]:
        slots = self._gateway._resolve_slots()
        if not slots:
            raise BatchJobError("No Google AI Studio API keys configured for Batch API.")
        slot = slots[0]
        client = self._gateway._get_or_create_client(slot)
        if not hasattr(client, "batches") or not hasattr(client.batches, "create"):
            raise BatchJobError("Configured Gemini client does not expose the Batches API.")
        return slot.key_fp, client

    def _run_inline_batch(
        self,
        *,
        kind: str,
        model: str,
        requests: list[Any],
        display_name: str,
        extractor: Callable[[Any], T | None],
        cancel_event: threading.Event | None = None,
    ) -> list[BatchItemResult[T]]:
        from google.genai import types

        if not requests:
            return []
        key_fp, client = self._acquire_client()
        started = self._clock()
        job_name: str | None = None

        try:
            job = client.batches.create(
                model=model,
                src=requests,
                config=types.CreateBatchJobConfig(display_name=display_name),
            )
            job_name = str(getattr(job, "name", "") or "")
            log_json(
                "gemini_batch",
                "batch_created",
                job_name=job_name,
                kind=kind,
                model=model,
                key_slot=key_fp,
                count=len(requests),
            )
        except Exception as exc:
            classified = classify_error(exc)
            self._gateway.ledger.record(
                key_fp=key_fp,
                model=model,
                kind="tts" if kind == "tts" else "text",
                ok=False,
                latency_ms=int((self._clock() - started) * 1000),
                error_kind=classified.kind,
            )
            log_json(
                "gemini_batch",
                "batch_create_error",
                kind=kind,
                model=model,
                key_slot=key_fp,
                error_kind=classified.kind.value,
                error=classified.raw,
            )
            raise BatchJobError(f"Failed to create Gemini batch job: {classified.raw}") from exc

        deadline = started + self._max_wait_s
        while True:
            if cancel_event is not None and cancel_event.is_set():
                self._try_cancel(client, job_name)
                raise InterruptedError("Gemini batch job cancelled.")
            state = _state_name(job)
            if state in _TERMINAL_STATES:
                break
            if self._clock() >= deadline:
                self._try_cancel(client, job_name)
                raise TimeoutError(f"Gemini batch job '{job_name}' timed out after {self._max_wait_s:.0f}s.")
            self._sleep_cancelable(self._poll_interval_s, cancel_event)
            job = client.batches.get(name=job_name)

        latency_ms = int((self._clock() - started) * 1000)
        final_state = _state_name(job)
        if final_state not in ("JOB_STATE_SUCCEEDED", "JOB_STATE_PARTIALLY_SUCCEEDED"):
            err_text = redact_secrets(str(getattr(job, "error", None) or final_state))
            self._gateway.ledger.record(
                key_fp=key_fp,
                model=model,
                kind="tts" if kind == "tts" else "text",
                ok=False,
                latency_ms=latency_ms,
                error_kind=None,
            )
            log_json(
                "gemini_batch",
                "batch_error",
                job_name=job_name,
                kind=kind,
                model=model,
                state=final_state,
                latency_ms=latency_ms,
                error=err_text,
            )
            raise BatchJobError(
                f"Gemini batch job '{job_name}' ended in state {final_state}: {err_text}",
                job_name=job_name,
                state=final_state,
            )

        dest = getattr(job, "dest", None)
        inlined_responses = getattr(dest, "inlined_responses", None) or []
        results: list[BatchItemResult[T]] = []
        ok_count = 0
        for idx in range(len(requests)):
            if idx >= len(inlined_responses):
                results.append(BatchItemResult(index=idx, error="Missing batch response entry."))
                continue
            item = inlined_responses[idx]
            item_err = getattr(item, "error", None)
            if item_err:
                results.append(BatchItemResult(index=idx, error=redact_secrets(str(item_err))))
                continue
            val = extractor(getattr(item, "response", None))
            if val is None:
                results.append(BatchItemResult(index=idx, error="Empty batch response payload."))
                continue
            ok_count += 1
            results.append(BatchItemResult(index=idx, value=val))

        self._gateway.ledger.record(
            key_fp=key_fp,
            model=model,
            kind="tts" if kind == "tts" else "text",
            ok=ok_count > 0,
            latency_ms=latency_ms,
            error_kind=None,
        )
        log_json(
            "gemini_batch",
            "batch_completed",
            job_name=job_name,
            kind=kind,
            model=model,
            state=final_state,
            ok_count=ok_count,
            total=len(requests),
            latency_ms=latency_ms,
        )
        return results

    @staticmethod
    def _try_cancel(client: Any, job_name: str | None) -> None:
        if not job_name or not hasattr(client.batches, "cancel"):
            return
        try:
            client.batches.cancel(name=job_name)
        except Exception as exc:
            log_event("gemini_batch", f"Failed to cancel batch job '{job_name}': {exc}", level="WARNING")

    def generate_text_batch(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompts: Sequence[str],
        temperature: float = 0.4,
        display_name: str = "yt-tech-dubber-text-batch",
        cancel_event: threading.Event | None = None,
    ) -> list[BatchItemResult[str]]:
        """Run a sequence of translation/text prompts as a single Gemini Batch API job."""
        from google.genai import types

        requests = [
            types.InlinedRequest(
                contents=prompt,
                metadata={"index": str(idx)},
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=temperature,
                ),
            )
            for idx, prompt in enumerate(user_prompts)
        ]
        return self._run_inline_batch(
            kind="text",
            model=model,
            requests=requests,
            display_name=display_name,
            extractor=_extract_text,
            cancel_event=cancel_event,
        )

    def generate_speech_batch(
        self,
        *,
        model: str,
        contents_list: Sequence[str],
        voice: str,
        language_code: str = "ar-EG",
        display_name: str = "yt-tech-dubber-tts-batch",
        cancel_event: threading.Event | None = None,
    ) -> list[BatchItemResult[bytes]]:
        """Run a sequence of TTS prompts as a single Gemini Batch API job returning PCM bytes."""
        from google.genai import types

        requests = [
            types.InlinedRequest(
                contents=content,
                metadata={"index": str(idx)},
                config=types.GenerateContentConfig(
                    response_modalities=["AUDIO"],
                    speech_config=types.SpeechConfig(
                        language_code=language_code,
                        voice_config=types.VoiceConfig(
                            prebuilt_voice_config=types.PrebuiltVoiceConfig(
                                voice_name=voice
                            )
                        ),
                    ),
                ),
            )
            for idx, content in enumerate(contents_list)
        ]
        return self._run_inline_batch(
            kind="tts",
            model=model,
            requests=requests,
            display_name=display_name,
            extractor=_extract_pcm,
            cancel_event=cancel_event,
        )
