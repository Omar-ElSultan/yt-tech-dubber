"""Shared lightweight boundary stubs for Omar ElSultan dubber tests (Google AI Studio only)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.infra import paths


@pytest.fixture(autouse=True)
def _isolate_test_logs(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Redirect diagnostic log root into an isolated temp dir so pytest never pollutes repo logs/."""
    logs_dir = tmp_path_factory.mktemp("ytd_test_logs")
    monkeypatch.setattr(paths, "get_logs_dir", lambda: logs_dir)
    return logs_dir


@dataclass
class FakeSnippet:
    text: str
    start: float = 0.0
    duration: float = 1.0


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


class FakeGeminiTTSClient:
    """Stub google-genai Client returning 0.5s of 24kHz 16-bit mono PCM audio."""

    def __init__(self, *, pcm_bytes: bytes | None = None, counter: list[int] | None = None) -> None:
        self._pcm = pcm_bytes if pcm_bytes is not None else (b"\x01\x00" * 12000)
        self._counter = counter
        self.models = SimpleNamespace(generate_content=self._generate_content)
        self.calls: list[dict] = []

    def _generate_content(self, **kwargs):
        self.calls.append(kwargs)
        if self._counter is not None:
            self._counter.append(1)
        part = SimpleNamespace(inline_data=SimpleNamespace(data=self._pcm))
        cand = SimpleNamespace(content=SimpleNamespace(parts=[part]))
        return SimpleNamespace(candidates=[cand])
