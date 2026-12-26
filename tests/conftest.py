"""Shared lightweight boundary stubs for yt-tech-dubber tests."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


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


class FakeCommunicate:
    def __init__(self, text: str, voice: str, *, rate: str = "+0%") -> None:
        self.text = text
        self.voice = voice
        self.rate = rate

    def save_sync(self, path: str) -> None:
        Path(path).write_bytes(b"ID3-fake-mp3-data")
