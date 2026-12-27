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
    """Scriptable stub for google.genai.Client supporting text, PCM audio, Files API, callables, and errors.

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
        file_processing_polls: int = 0,
        file_final_state: str = "ACTIVE",
        upload_error: BaseException | None = None,
        delete_error: BaseException | None = None,
    ) -> None:
        self._responses: deque[Any] = deque(responses)
        self._default_text = default_text
        self._default_pcm = default_pcm
        self._file_processing_polls = max(0, int(file_processing_polls))
        self._file_final_state = file_final_state
        self._upload_error = upload_error
        self._delete_error = delete_error
        self._file_counter = 0
        self._remaining_polls: dict[str, int] = {}
        self.calls: list[dict[str, Any]] = []
        self.uploaded_files: list[dict[str, Any]] = []
        self.polled_files: list[str] = []
        self.deleted_files: list[str] = []
        self.batch_jobs: dict[str, dict[str, Any]] = {}
        self.cancelled_batches: list[str] = []
        self._batch_counter = 0
        self._batch_states: deque[str] = deque()
        self._batch_inlined_responses: list[Any] = []
        self._batch_error: str | None = None
        self.models = SimpleNamespace(generate_content=self._generate_content)
        self.files = SimpleNamespace(
            upload=self._upload_file,
            get=self._get_file,
            delete=self._delete_file,
        )
        self.batches = SimpleNamespace(
            create=self._create_batch,
            get=self._get_batch,
            cancel=self._cancel_batch,
        )

    def configure_batch(
        self,
        *,
        states: Iterable[str] = ("JOB_STATE_SUCCEEDED",),
        inlined_responses: Iterable[Any] = (),
        error: str | None = None,
    ) -> None:
        """Configure deterministic Batch API state progression and responses for tests."""
        self._batch_states = deque(states)
        self._batch_inlined_responses = list(inlined_responses)
        self._batch_error = error

    def _create_batch(self, *, model: str, src: Any, config: Any = None) -> Any:
        self._batch_counter += 1
        name = f"batches/fake-{self._batch_counter}"
        initial_state = self._batch_states.popleft() if self._batch_states else "JOB_STATE_PENDING"
        self.batch_jobs[name] = {"model": model, "src": list(src), "config": config}
        dest = SimpleNamespace(inlined_responses=self._batch_inlined_responses)
        return SimpleNamespace(
            name=name,
            state=SimpleNamespace(name=initial_state),
            dest=dest,
            error=self._batch_error,
        )

    def _get_batch(self, *, name: str, config: Any = None) -> Any:
        _ = config
        state = self._batch_states.popleft() if self._batch_states else "JOB_STATE_SUCCEEDED"
        dest = SimpleNamespace(inlined_responses=self._batch_inlined_responses)
        return SimpleNamespace(
            name=name,
            state=SimpleNamespace(name=state),
            dest=dest,
            error=self._batch_error,
        )

    def _cancel_batch(self, *, name: str, config: Any = None) -> Any:
        _ = config
        self.cancelled_batches.append(name)
        return SimpleNamespace(name=name, state=SimpleNamespace(name="JOB_STATE_CANCELLED"))

    def _upload_file(self, *, file: Any, config: Any = None) -> Any:
        if self._upload_error is not None:
            raise self._upload_error
        self._file_counter += 1
        name = f"files/fake-{self._file_counter}"
        self.uploaded_files.append({"file": str(file), "config": config, "name": name})
        if self._file_processing_polls > 0:
            self._remaining_polls[name] = self._file_processing_polls
            return SimpleNamespace(name=name, state=SimpleNamespace(name="PROCESSING"))
        return SimpleNamespace(name=name, state=SimpleNamespace(name=self._file_final_state))

    def _get_file(self, *, name: str, config: Any = None) -> Any:
        _ = config
        self.polled_files.append(name)
        rem = self._remaining_polls.get(name, 0) - 1
        self._remaining_polls[name] = max(0, rem)
        state = "PROCESSING" if rem > 0 else self._file_final_state
        return SimpleNamespace(name=name, state=SimpleNamespace(name=state))

    def _delete_file(self, *, name: str, config: Any = None) -> Any:
        _ = config
        self.deleted_files.append(name)
        if self._delete_error is not None:
            raise self._delete_error
        return SimpleNamespace()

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
