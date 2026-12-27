"""Reusable deterministic fake clients for Google AI Studio (Gemini) tests."""

from __future__ import annotations

from collections import deque
from types import SimpleNamespace
from typing import Any, Callable, Iterable


def make_text_response(text: str) -> Any:
    """Build a minimal google-genai-compatible text response object."""
    return SimpleNamespace(text=text)


def make_audio_response(pcm_bytes: bytes) -> Any:
    """Build a minimal google-genai-compatible inline AUDIO response object."""
    part = SimpleNamespace(inline_data=SimpleNamespace(data=pcm_bytes))
    cand = SimpleNamespace(content=SimpleNamespace(parts=[part]))
    return SimpleNamespace(candidates=[cand])


class FakeGeminiClient:
    """Scriptable stub for google.genai.Client supporting text, PCM audio, callables, and errors.

    Each item in `responses` may be:
    - BaseException: raised when called
    - bytes / bytearray: returned as an AUDIO inline_data response
    - str: returned as a `.text` response
    - callable(kwargs) -> Any: invoked dynamically; its return value is converted by the rules above
    - any other object: returned directly as the raw response
    """

    def __init__(
        self,
        responses: Iterable[Any] = (),
        *,
        default_text: str | None = None,
        default_pcm: bytes | None = None,
    ) -> None:
        self._responses: deque[Any] = deque(responses)
        self._default_text = default_text
        self._default_pcm = default_pcm
        self.calls: list[dict[str, Any]] = []
        self.models = SimpleNamespace(generate_content=self._generate_content)

    def _coerce_response(self, item: Any, kwargs: dict[str, Any]) -> Any:
        if callable(item) and not isinstance(item, type):
            item = item(kwargs)
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, (bytes, bytearray)):
            return make_audio_response(bytes(item))
        if isinstance(item, str):
            return make_text_response(item)
        return item

    def _generate_content(self, **kwargs: Any) -> Any:
        self.calls.append(dict(kwargs))
        if self._responses:
            nxt = self._responses.popleft()
            return self._coerce_response(nxt, kwargs)

        config = kwargs.get("config")
        modalities = getattr(config, "response_modalities", None) or []
        if "AUDIO" in modalities and self._default_pcm is not None:
            return make_audio_response(self._default_pcm)
        if self._default_text is not None:
            return make_text_response(self._default_text)
        raise RuntimeError("FakeGeminiClient has no more scripted responses.")
