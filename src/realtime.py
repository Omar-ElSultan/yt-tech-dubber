"""Real-time rolling-buffer YouTube dubbing engine shared by Live Player & Chrome Extension."""

from __future__ import annotations

import hashlib
import itertools
import json
import queue
import threading
import time
import uuid
from concurrent.futures import CancelledError as FutureCancelledError, Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from src.audio import DEFAULT_MAX_SPEEDUP, fit_pcm_to_window
from src.diagnostics import log_event, log_issue
from src.gemini_gateway import GeminiGateway, RetryPolicy, UsageLedger
from src.llm_router import LLMRouter
from src.models import (
    ArabicStyle,
    DEFAULT_SPEECH_RATE,
    DubbedSegment,
    ProviderFailure,
    ProviderName,
    SegmentStatus,
    TimedSegment,
    TranscriptCue,
)
from src.prompts import build_live_segment_prompts
from src.sanitizer import sanitize_for_tts
from src.segment_store import SegmentStore, atomic_write_text
from src.transcript import (
    extract_video_id,
    fetch_transcript_cues,
    fetch_video_title,
    group_cues_into_segments,
)
from src.tts import (
    default_voice_for_env,
    format_speech_rate,
    parse_speech_rate_pct,
    synthesize_speech,
)

DEFAULT_LIVE_CACHE_DIR = Path("outputs") / "_live_cache"
DEFAULT_LOOKAHEAD_SEGMENTS = 2

WINDOW_PROFILES: dict[str, dict[str, float | int]] = {
    "live": {"min_window_sec": 32.0, "max_window_sec": 48.0, "max_chars": 1100},
    "export": {"min_window_sec": 95.0, "max_window_sec": 125.0, "max_chars": 2400},
}


def _wrap_injected_tts_clients(
    gemini_tts_client: Any = None,
    gemini_tts_clients: Sequence[Any] | None = None,
) -> GeminiGateway | None:
    """Wrap legacy injected test TTS client(s) in a GeminiGateway via client_factory."""
    if gemini_tts_clients:
        injected = list(gemini_tts_clients)
    elif gemini_tts_client is not None:
        injected = [gemini_tts_client]
    else:
        return None
    slot_names = [f"client_{i}" for i in range(len(injected))]
    client_map = dict(zip(slot_names, injected))
    return GeminiGateway(
        keys=slot_names,
        slot_names=slot_names,
        client_factory=lambda k: client_map[k],
        policy=RetryPolicy(base_delay_s=0.0),
        ledger=UsageLedger(persist=False),
    )


@dataclass
class _SegmentSlot:
    status: SegmentStatus = SegmentStatus.PENDING
    result: DubbedSegment | None = None
    error: str | None = None
    event: threading.Event | None = None
    enqueued: bool = False


class LiveDubbingSession:
    """Manages timestamped segments, disk caching, and priority prefetching for one video."""

    def __init__(
        self,
        *,
        session_id: str,
        video_id: str,
        title: str,
        segments: list[TimedSegment],
        router: LLMRouter,
        provider: ProviderName = ProviderName.GEMINI,
        style: ArabicStyle = ArabicStyle.EGYPTIAN,
        voice: str | None = None,
        rate: int | str = DEFAULT_SPEECH_RATE,
        window_profile: str = "live",
        cache_root: Path = DEFAULT_LIVE_CACHE_DIR,
        gateway: GeminiGateway | None = None,
        gemini_tts_client: Any = None,
        gemini_tts_clients: Sequence[Any] | None = None,
        auto_fit_duration: bool = True,
    ) -> None:
        self.session_id = session_id
        self.video_id = video_id
        self.title = title
        self.segments = segments
        self.provider = provider
        self.style = style
        self.voice = (voice or "").strip() or default_voice_for_env()
        self.rate = format_speech_rate(rate)
        self.window_profile = window_profile if window_profile in WINDOW_PROFILES else "live"
        self._router = router
        self._gateway: GeminiGateway | None = (
            gateway
            if gateway is not None
            else _wrap_injected_tts_clients(gemini_tts_client, gemini_tts_clients)
        )
        self._auto_fit_duration = auto_fit_duration

        cache_fingerprint = hashlib.sha1(
            f"{video_id}|{self.window_profile}|{style.value}|{self.voice}|{self.rate}".encode("utf-8")
        ).hexdigest()[:12]
        self.cache_dir = Path(cache_root) / f"{video_id}_{cache_fingerprint}"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._store = SegmentStore(self.cache_dir)

        self._lock = threading.Lock()
        self._demoted_providers: list[str] = []
        self._locked_voice: str | None = None
        self._locked_gemini_model: str | None = None
        self._load_voice_lock()
        self._llm_pool = ThreadPoolExecutor(
            max_workers=3,
            thread_name_prefix=f"live-llm-{video_id[:6]}",
        )
        self._translation_futures: dict[
            int, Future[tuple[str, str, tuple[ProviderFailure, ...]]]
        ] = {}
        self._llm_primed = False
        self._slots: dict[int, _SegmentSlot] = {}
        for seg in segments:
            ev = threading.Event()
            cached = self._store.load(seg)
            if cached is not None:
                ev.set()
                self._slots[seg.index] = _SegmentSlot(
                    status=SegmentStatus.READY,
                    result=cached,
                    event=ev,
                    enqueued=True,
                )
            else:
                self._slots[seg.index] = _SegmentSlot(status=SegmentStatus.PENDING, event=ev)

        self._queue: queue.PriorityQueue[tuple[int, int, int | None]] = queue.PriorityQueue()
        self._seq = itertools.count()
        self._stop_event = threading.Event()
        self._worker = threading.Thread(
            target=self._worker_loop,
            name=f"live-dub-{video_id}-{session_id[:6]}",
            daemon=True,
        )
        self._worker.start()

    @property
    def total_duration(self) -> float:
        return self.segments[-1].end if self.segments else 0.0

    def _voice_lock_path(self) -> Path:
        return self.cache_dir / "voice_lock.json"

    def _load_voice_lock(self) -> None:
        lock_file = self._voice_lock_path()
        if not lock_file.exists():
            return
        try:
            data = json.loads(lock_file.read_text(encoding="utf-8"))
            voice_raw = str(data.get("voice") or "").strip()
            if voice_raw:
                self._locked_voice = voice_raw
            model_raw = str(data.get("model") or "").strip()
            if model_raw:
                self._locked_gemini_model = model_raw
        except Exception:
            pass

    def _save_voice_lock_locked(self) -> None:
        if not self._locked_voice and not self._locked_gemini_model:
            return
        try:
            payload = {
                "engine": "gemini",
                "voice": self._locked_voice or "",
                "model": self._locked_gemini_model or "",
            }
            atomic_write_text(
                self._voice_lock_path(),
                json.dumps(payload, ensure_ascii=False, indent=2),
            )
        except Exception:
            pass

    def find_segment_index_for_time(self, time_sec: float) -> int:
        """Return the segment index covering time_sec (or nearest upcoming segment)."""
        if not self.segments:
            return 0
        t = max(0.0, float(time_sec))
        for seg in self.segments:
            if t < seg.end:
                return seg.index
        return self.segments[-1].index

    def _translate_segment(
        self,
        index: int,
        *,
        target_chars: int | None = None,
    ) -> tuple[str, str, tuple[ProviderFailure, ...]]:
        seg = self.segments[index]
        with self._lock:
            demoted_snapshot = list(self._demoted_providers)
        prev_context = self.segments[index - 1].text if index > 0 else ""
        sys_prompt, usr_prompt = build_live_segment_prompts(
            segment_text=seg.text,
            style=self.style,
            duration_sec=seg.duration,
            previous_context=prev_context,
            target_chars=target_chars,
        )
        translation = self._router.generate(
            sys_prompt,
            usr_prompt,
            demoted_providers=demoted_snapshot,
        )
        arabic_text = sanitize_for_tts(translation.text)
        if not arabic_text:
            raise RuntimeError(f"Empty Arabic translation returned for segment {index}.")
        return arabic_text, translation.provider, translation.failures

    def _schedule_translation_locked(self, index: int) -> None:
        if index < 0 or index >= len(self.segments) or self._stop_event.is_set():
            return
        slot = self._slots[index]
        if (
            slot.status in (SegmentStatus.READY, SegmentStatus.PROCESSING)
            or index in self._translation_futures
        ):
            return
        try:
            self._translation_futures[index] = self._llm_pool.submit(
                self._translate_segment, index
            )
        except RuntimeError:
            pass

    def _enqueue(self, index: int, priority: int) -> None:
        if index < 0 or index >= len(self.segments):
            return
        with self._lock:
            slot = self._slots[index]
            if slot.status == SegmentStatus.READY:
                return
            if slot.status == SegmentStatus.ERROR:
                # Allow retrying a failed segment when explicitly requested
                slot.status = SegmentStatus.PENDING
                slot.error = None
                slot.enqueued = False
                stale_future = self._translation_futures.pop(index, None)
                if stale_future is not None:
                    stale_future.cancel()
                if slot.event is not None:
                    slot.event.clear()
            if self._llm_primed:
                self._schedule_translation_locked(index)
            if slot.enqueued and priority > 0:
                return
            slot.enqueued = True
        self._queue.put((priority, next(self._seq), index))

    def prefetch(self, start_index: int, count: int = DEFAULT_LOOKAHEAD_SEGMENTS + 1) -> list[int]:
        """Prioritize start_index and queue the next few segments for background buffering."""
        if not self.segments:
            return []
        clamped_start = max(0, min(start_index, len(self.segments) - 1))
        queued: list[int] = []
        for offset in range(max(1, count)):
            idx = clamped_start + offset
            if idx >= len(self.segments):
                break
            self._enqueue(idx, priority=offset + 1)
            queued.append(idx)
        return queued

    def get_segment(
        self,
        index: int,
        *,
        timeout: float = 120.0,
        lookahead: int = DEFAULT_LOOKAHEAD_SEGMENTS,
        cancel_event: Any = None,
    ) -> DubbedSegment:
        """Block until segment `index` is dubbed and cached, while prefetching ahead."""
        if index < 0 or index >= len(self.segments):
            raise IndexError(f"Segment index {index} out of range (0..{len(self.segments) - 1}).")

        self._enqueue(index, priority=0)
        for offset in range(1, max(0, lookahead) + 1):
            self._enqueue(index + offset, priority=offset)

        slot = self._slots[index]
        assert slot.event is not None
        deadline = None if timeout is None else (time.monotonic() + timeout)
        while not slot.event.wait(timeout=0.25):
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Cancelled while waiting for dubbed segment.")
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for dubbed segment {index}.")

        with self._lock:
            if slot.status == SegmentStatus.READY and slot.result is not None:
                return slot.result
            raise RuntimeError(slot.error or f"Segment {index} failed to synthesize.")

    def status_snapshot(self) -> dict[str, Any]:
        """Return lightweight status for every segment in this session."""
        with self._lock:
            items = []
            ready_count = 0
            for seg in self.segments:
                slot = self._slots[seg.index]
                if slot.status == SegmentStatus.READY:
                    ready_count += 1
                items.append(
                    {
                        "index": seg.index,
                        "start": seg.start,
                        "end": seg.end,
                        "status": slot.status.value,
                        "arabic_text": slot.result.arabic_text if slot.result else None,
                        "audio_duration": slot.result.audio_duration if slot.result else None,
                        "error": slot.error,
                    }
                )
        return {
            "session_id": self.session_id,
            "video_id": self.video_id,
            "title": self.title,
            "total_segments": len(self.segments),
            "ready_segments": ready_count,
            "duration": self.total_duration,
            "style": self.style.value,
            "voice": self.voice,
            "rate": self.rate,
            "segments": items,
        }

    def _process_segment(self, index: int) -> None:
        if self._stop_event.is_set():
            return
        seg = self.segments[index]
        with self._lock:
            slot = self._slots[index]
            if slot.status == SegmentStatus.READY:
                return
            slot.status = SegmentStatus.PROCESSING
            trans_future = self._translation_futures.pop(index, None)
            locked_voice = self._locked_voice
            locked_model = self._locked_gemini_model

        try:
            if trans_future is not None:
                arabic_text, provider_name, failures = trans_future.result()
            else:
                arabic_text, provider_name, failures = self._translate_segment(index)

            if self._stop_event.is_set():
                return

            with self._lock:
                for failure in failures:
                    if failure.provider not in self._demoted_providers:
                        self._demoted_providers.append(failure.provider)
                # Once the first segment succeeds (provider demotions learned),
                # translate the next few segments in parallel while TTS runs.
                self._llm_primed = True
                for ahead in range(index + 1, min(len(self.segments), index + 4)):
                    self._schedule_translation_locked(ahead)

            eff_voice = locked_voice or self.voice
            eff_model = locked_model

            if self._stop_event.is_set():
                return

            pcm_bytes, sample_rate, tts_meta = synthesize_speech(
                arabic_text,
                voice=eff_voice,
                rate=self.rate,
                style=self.style,
                gateway=self._gateway,
                cancel_event=self._stop_event,
                preferred_model=eff_model,
                return_pcm=True,
            )

            if self._stop_event.is_set():
                return

            winning_voice = (tts_meta.get("voice") or "").strip() or eff_voice
            winning_model = (tts_meta.get("model") or "").strip()

            raw_duration = (
                (len(pcm_bytes) // 2) / float(sample_rate) if sample_rate > 0 else 0.0
            )
            window = seg.duration
            if (
                self._auto_fit_duration
                and window > 0.0
                and raw_duration > window * DEFAULT_MAX_SPEEDUP * 1.05
                and not self._stop_event.is_set()
            ):
                target_chars = max(1, int(len(arabic_text) * (window / raw_duration) * 0.9))
                try:
                    short_text, short_provider, _short_failures = self._translate_segment(
                        index,
                        target_chars=target_chars,
                    )
                    if self._stop_event.is_set():
                        return
                    short_pcm, short_sr, short_meta = synthesize_speech(
                        short_text,
                        voice=winning_voice,
                        rate=self.rate,
                        style=self.style,
                        gateway=self._gateway,
                        cancel_event=self._stop_event,
                        preferred_model=winning_model or eff_model,
                        return_pcm=True,
                    )
                    if self._stop_event.is_set():
                        return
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
                        "realtime",
                        f"Shortened re-synthesis skipped for segment {index}: {exc}",
                        level="WARNING",
                        extra={"video_id": self.video_id, "segment": index},
                    )

            with self._lock:
                lock_changed = False
                if winning_voice and self._locked_voice != winning_voice:
                    lock_changed = True
                    log_event(
                        "realtime_voice",
                        f"Locked session {self.session_id} voice",
                        extra={
                            "video_id": self.video_id,
                            "segment": index,
                            "engine": "gemini",
                            "voice": winning_voice,
                            "model": winning_model or "default",
                        },
                    )
                    self._locked_voice = winning_voice
                if winning_model and self._locked_gemini_model != winning_model:
                    self._locked_gemini_model = winning_model
                    lock_changed = True
                if lock_changed:
                    self._save_voice_lock_locked()

            if self._auto_fit_duration and pcm_bytes and not self._stop_event.is_set():
                user_rate_pct = parse_speech_rate_pct(self.rate)
                pcm_bytes, _fitted_duration = fit_pcm_to_window(
                    pcm_bytes,
                    sample_rate,
                    target_s=window,
                    user_rate_pct=user_rate_pct,
                    max_speedup=DEFAULT_MAX_SPEEDUP,
                )

            if self._stop_event.is_set():
                return

            dubbed = self._store.save(
                seg,
                arabic_text=arabic_text,
                pcm=pcm_bytes,
                sample_rate=sample_rate,
                provider=provider_name,
                tts_model=winning_model,
                voice=winning_voice,
            )

            with self._lock:
                slot = self._slots[index]
                slot.status = SegmentStatus.READY
                slot.result = dubbed
                slot.error = None
                if slot.event is not None:
                    slot.event.set()
        except (FutureCancelledError, InterruptedError):
            with self._lock:
                slot = self._slots[index]
                if slot.status == SegmentStatus.PROCESSING:
                    slot.status = SegmentStatus.PENDING
                if slot.event is not None:
                    slot.event.set()
        except Exception as exc:
            if self._stop_event.is_set():
                with self._lock:
                    slot = self._slots[index]
                    if slot.event is not None:
                        slot.event.set()
                return
            log_issue(
                "realtime",
                f"Failed segment {index} for video {self.video_id}: {exc}",
                exc=exc,
                context={"video_id": self.video_id, "segment": index, "session_id": self.session_id},
            )
            with self._lock:
                slot = self._slots[index]
                slot.status = SegmentStatus.ERROR
                slot.error = str(exc) or type(exc).__name__
                if slot.event is not None:
                    slot.event.set()

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                _priority, _seq, index = self._queue.get(timeout=0.25)
            except queue.Empty:
                continue
            if index is None:
                break
            self._process_segment(index)

    def close(self) -> None:
        """Stop the background prefetch worker and LLM pool cleanly."""
        self._stop_event.set()
        self._llm_pool.shutdown(wait=False, cancel_futures=True)
        self._queue.put((-1, next(self._seq), None))
        if self._worker.is_alive():
            self._worker.join(timeout=2.0)


class LiveSessionManager:
    """Creates, deduplicates, and looks up active LiveDubbingSession instances."""

    def __init__(
        self,
        *,
        router_factory: Callable[[], LLMRouter] | None = None,
        transcript_api_cls: Any = None,
        http_get_json: Callable[[str, float], dict[str, Any]] | None = None,
        gateway: GeminiGateway | None = None,
        gemini_tts_client: Any = None,
        gemini_tts_clients: Sequence[Any] | None = None,
        cache_root: Path = DEFAULT_LIVE_CACHE_DIR,
        auto_fit_duration: bool = True,
    ) -> None:
        self._gateway: GeminiGateway | None = (
            gateway
            if gateway is not None
            else _wrap_injected_tts_clients(gemini_tts_client, gemini_tts_clients)
        )
        self._router_factory: Callable[[], LLMRouter] = (
            router_factory
            if router_factory is not None
            else (lambda: LLMRouter.from_env(gateway=self._gateway))
        )
        self._transcript_api_cls = transcript_api_cls
        self._http_get_json = http_get_json
        self._cache_root = cache_root
        self._auto_fit_duration = auto_fit_duration

        self._lock = threading.Lock()
        self._sessions: dict[str, LiveDubbingSession] = {}
        self._key_to_session_id: dict[tuple[str, str, str, str, str], str] = {}

    @property
    def gateway(self) -> GeminiGateway | None:
        return self._gateway

    def create_or_get_session(
        self,
        *,
        url: str,
        provider: ProviderName = ProviderName.GEMINI,
        style: ArabicStyle = ArabicStyle.EGYPTIAN,
        voice: str | None = None,
        rate: int | str = DEFAULT_SPEECH_RATE,
        start_time: float = 0.0,
        window_profile: str = "live",
        cues: list[TranscriptCue] | None = None,
        title: str | None = None,
    ) -> LiveDubbingSession:
        video_id = extract_video_id(url)
        resolved_voice = (voice or "").strip() or default_voice_for_env()
        formatted_rate = format_speech_rate(rate)
        resolved_profile = window_profile if window_profile in WINDOW_PROFILES else "live"
        dedup_key = (
            video_id,
            resolved_profile,
            style.value,
            resolved_voice,
            formatted_rate,
        )

        with self._lock:
            existing_id = self._key_to_session_id.get(dedup_key)
            if existing_id and existing_id in self._sessions:
                session = self._sessions[existing_id]
                start_idx = session.find_segment_index_for_time(start_time)
                session.prefetch(start_idx)
                return session

        resolved_title = (title or "").strip() or fetch_video_title(
            video_id, http_get_json=self._http_get_json
        )
        resolved_cues = (
            cues
            if cues
            else fetch_transcript_cues(video_id, api_cls=self._transcript_api_cls)
        )
        profile_cfg = WINDOW_PROFILES[resolved_profile]
        segments = group_cues_into_segments(
            resolved_cues,
            min_window_sec=float(profile_cfg["min_window_sec"]),
            max_window_sec=float(profile_cfg["max_window_sec"]),
            max_chars=int(profile_cfg["max_chars"]),
        )
        if not segments:
            raise RuntimeError(f"No playable timestamped transcript segments found for '{video_id}'.")

        session_id = uuid.uuid4().hex[:12]
        session = LiveDubbingSession(
            session_id=session_id,
            video_id=video_id,
            title=resolved_title,
            segments=segments,
            router=self._router_factory(),
            provider=provider,
            style=style,
            voice=resolved_voice,
            rate=formatted_rate,
            window_profile=resolved_profile,
            cache_root=self._cache_root,
            gateway=self._gateway,
            auto_fit_duration=self._auto_fit_duration,
        )

        duplicate_to_close: LiveDubbingSession | None = None
        with self._lock:
            existing_id = self._key_to_session_id.get(dedup_key)
            if existing_id and existing_id in self._sessions:
                duplicate_to_close = session
                session = self._sessions[existing_id]
            else:
                self._sessions[session_id] = session
                self._key_to_session_id[dedup_key] = session_id

        if duplicate_to_close is not None:
            duplicate_to_close.close()

        start_idx = session.find_segment_index_for_time(start_time)
        session.prefetch(start_idx)
        return session

    def get_session(self, session_id: str) -> LiveDubbingSession | None:
        with self._lock:
            return self._sessions.get(session_id)

    def close_all(self) -> None:
        with self._lock:
            sessions = list(self._sessions.values())
            self._sessions.clear()
            self._key_to_session_id.clear()
        for session in sessions:
            session.close()
