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

from src.infra.diagnostics import log_event, log_issue
from src.providers.gemini_gateway import GeminiGateway, RetryPolicy, UsageLedger
from src.providers.llm_router import LLMRouter
from src.domain.models import (
    ArabicStyle,
    DEFAULT_SPEECH_RATE,
    DubbedSegment,
    ProviderFailure,
    ProviderName,
    SegmentStatus,
    TimedSegment,
    TranscriptCue,
)
from src.pipeline.segment_dubber import SegmentDubber
from src.pipeline.segment_store import SegmentStore, atomic_write_text
from src.media.transcript import (
    extract_video_id,
    fetch_transcript_cues,
    fetch_video_title,
    group_cues_into_segments,
)
from src.providers.tts import (
    default_voice_for_env,
    format_speech_rate,
    parse_speech_rate_pct,
)

DEFAULT_LIVE_CACHE_DIR = Path("outputs") / "_live_cache"
DEFAULT_LOOKAHEAD_SEGMENTS = 2
DEFAULT_SESSION_IDLE_TIMEOUT_S = 600.0
DEFAULT_SESSION_REAPER_INTERVAL_S = 60.0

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
        on_access: Callable[[], None] | None = None,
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
        self._on_access = on_access

        cache_fingerprint = hashlib.sha1(
            f"{video_id}|{self.window_profile}|{style.value}|{self.voice}|{self.rate}".encode("utf-8")
        ).hexdigest()[:12]
        self.cache_dir = Path(cache_root) / f"{video_id}_{cache_fingerprint}"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._store = SegmentStore(self.cache_dir)
        self._dubber = SegmentDubber(
            gateway=self._gateway,
            store=self._store,
            style=self.style,
            voice=self.voice,
            rate_pct=parse_speech_rate_pct(self.rate),
            router=self._router,
            auto_fit_duration=self._auto_fit_duration,
        )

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

    def _touch(self) -> None:
        cb = self._on_access
        if cb is not None:
            cb()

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
        return self._dubber.translate(
            seg,
            previous_text=prev_context,
            target_chars=target_chars,
            demoted_providers=demoted_snapshot,
            cancel_event=self._stop_event,
        )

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
        self._touch()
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
        self._touch()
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

        self._touch()
        with self._lock:
            if slot.status == SegmentStatus.READY and slot.result is not None:
                return slot.result
            raise RuntimeError(slot.error or f"Segment {index} failed to synthesize.")

    def status_snapshot(self) -> dict[str, Any]:
        """Return lightweight status for every segment in this session."""
        self._touch()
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
                demoted_snapshot = list(self._demoted_providers)
                # Once the first segment succeeds (provider demotions learned),
                # translate the next few segments in parallel while TTS runs.
                self._llm_primed = True
                for ahead in range(index + 1, min(len(self.segments), index + 4)):
                    self._schedule_translation_locked(ahead)

            if self._stop_event.is_set():
                return

            prev_context = self.segments[index - 1].text if index > 0 else ""
            dub_meta: dict[str, str] = {}
            dubbed = self._dubber.dub(
                seg,
                previous_text=prev_context,
                cancel_event=self._stop_event,
                pretranslated=(arabic_text, provider_name, failures),
                preferred_voice=locked_voice,
                preferred_model=locked_model,
                demoted_providers=demoted_snapshot,
                meta_out=dub_meta,
            )

            if self._stop_event.is_set():
                return

            winning_voice = (dub_meta.get("voice") or "").strip()
            winning_model = (dub_meta.get("model") or "").strip()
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
    """Creates, deduplicates, tracks last_access, and reaps idle LiveDubbingSession instances."""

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
        idle_timeout_s: float = DEFAULT_SESSION_IDLE_TIMEOUT_S,
        reaper_interval_s: float = DEFAULT_SESSION_REAPER_INTERVAL_S,
        clock: Callable[[], float] = time.monotonic,
        active_job_check: Callable[[LiveDubbingSession], bool] | None = None,
    ) -> None:
        self._gateway: GeminiGateway | None = (
            gateway
            if gateway is not None
            else _wrap_injected_tts_clients(gemini_tts_client, gemini_tts_clients)
        )
        self._has_custom_router_factory = router_factory is not None
        self._router_factory: Callable[[], LLMRouter] = (
            router_factory
            if router_factory is not None
            else (lambda: LLMRouter.from_env(gateway=self._gateway))
        )
        self._transcript_api_cls = transcript_api_cls
        self._http_get_json = http_get_json
        self._cache_root = cache_root
        self._auto_fit_duration = auto_fit_duration
        self._idle_timeout_s = max(0.0, float(idle_timeout_s))
        self._reaper_interval_s = max(0.0, float(reaper_interval_s))
        self._clock = clock
        self._active_job_check = active_job_check

        self._lock = threading.RLock()
        self._sessions: dict[str, LiveDubbingSession] = {}
        self._key_to_session_id: dict[tuple[str, str, str, str, str], str] = {}
        self._last_access: dict[str, float] = {}
        self._reaper_stop = threading.Event()
        self._reaper_thread: threading.Thread | None = None

    @property
    def gateway(self) -> GeminiGateway | None:
        return self._gateway

    def set_active_job_check(
        self, check: Callable[[LiveDubbingSession], bool] | None
    ) -> None:
        """Register a predicate returning True when a session is referenced by a running job."""
        with self._lock:
            self._active_job_check = check

    def touch_session(self, session_id: str) -> None:
        """Update last_access timestamp for an open session."""
        with self._lock:
            if session_id in self._sessions:
                self._last_access[session_id] = float(self._clock())

    def get_last_access(self, session_id: str) -> float | None:
        """Return the last recorded access timestamp for session_id, or None."""
        with self._lock:
            return self._last_access.get(session_id)

    def active_cache_dirs(self) -> set[Path]:
        """Return resolved cache directories of all currently open live sessions."""
        with self._lock:
            return {session.cache_dir.resolve() for session in self._sessions.values()}

    def _ensure_reaper_started_locked(self) -> None:
        if self._reaper_interval_s <= 0.0:
            return
        if self._reaper_thread is not None and self._reaper_thread.is_alive():
            return
        stop_ev = threading.Event()
        self._reaper_stop = stop_ev
        thread = threading.Thread(
            target=self._reaper_loop,
            args=(stop_ev,),
            name="live-session-reaper",
            daemon=True,
        )
        self._reaper_thread = thread
        thread.start()

    def _reaper_loop(self, stop_event: threading.Event) -> None:
        while not stop_event.wait(timeout=self._reaper_interval_s):
            try:
                self.reap_idle_sessions()
            except Exception as exc:
                log_issue("realtime", f"Idle session reaper error: {exc}", exc=exc)

    def reap_idle_sessions(self) -> list[str]:
        """Close and remove sessions idle longer than idle_timeout_s unless referenced by a running job."""
        now = float(self._clock())
        with self._lock:
            check = self._active_job_check
            candidates = [
                (sid, session)
                for sid, session in self._sessions.items()
                if (now - self._last_access.get(sid, now)) > self._idle_timeout_s
            ]

        if not candidates:
            return []

        eligible: list[tuple[str, LiveDubbingSession]] = []
        for sid, session in candidates:
            if check is not None:
                try:
                    if check(session):
                        continue
                except Exception as exc:
                    log_issue(
                        "realtime",
                        f"Active job check failed for session {sid}: {exc}",
                        exc=exc,
                    )
                    continue
            eligible.append((sid, session))

        if not eligible:
            return []

        recheck_now = float(self._clock())
        to_close: list[LiveDubbingSession] = []
        closed_ids: list[str] = []
        with self._lock:
            for sid, session in eligible:
                if self._sessions.get(sid) is not session:
                    continue
                if (recheck_now - self._last_access.get(sid, recheck_now)) <= self._idle_timeout_s:
                    continue
                self._sessions.pop(sid, None)
                self._last_access.pop(sid, None)
                stale_keys = [k for k, v in self._key_to_session_id.items() if v == sid]
                for k in stale_keys:
                    self._key_to_session_id.pop(k, None)
                to_close.append(session)
                closed_ids.append(sid)

        for session in to_close:
            session.close()
            log_event(
                "realtime",
                f"Reaped idle live session {session.session_id}",
                extra={
                    "video_id": session.video_id,
                    "idle_timeout_s": self._idle_timeout_s,
                },
            )
        return closed_ids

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

        existing_session: LiveDubbingSession | None = None
        with self._lock:
            existing_id = self._key_to_session_id.get(dedup_key)
            if existing_id and existing_id in self._sessions:
                existing_session = self._sessions[existing_id]
                self._last_access[existing_id] = float(self._clock())

        if existing_session is not None:
            start_idx = existing_session.find_segment_index_for_time(start_time)
            existing_session.prefetch(start_idx)
            return existing_session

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
            on_access=lambda sid=session_id: self.touch_session(sid),
        )

        duplicate_to_close: LiveDubbingSession | None = None
        with self._lock:
            existing_id = self._key_to_session_id.get(dedup_key)
            if existing_id and existing_id in self._sessions:
                duplicate_to_close = session
                session = self._sessions[existing_id]
                self._last_access[existing_id] = float(self._clock())
            else:
                self._sessions[session_id] = session
                self._key_to_session_id[dedup_key] = session_id
                self._last_access[session_id] = float(self._clock())
                self._ensure_reaper_started_locked()

        if duplicate_to_close is not None:
            duplicate_to_close.close()

        start_idx = session.find_segment_index_for_time(start_time)
        session.prefetch(start_idx)
        return session

    def get_session(self, session_id: str) -> LiveDubbingSession | None:
        with self._lock:
            session = self._sessions.get(session_id)
            if session is not None:
                self._last_access[session_id] = float(self._clock())
            return session

    def close_all(self) -> None:
        with self._lock:
            sessions = list(self._sessions.values())
            self._sessions.clear()
            self._key_to_session_id.clear()
            self._last_access.clear()
            self._reaper_stop.set()
            reaper = self._reaper_thread
            self._reaper_thread = None
        if reaper is not None and reaper.is_alive() and reaper is not threading.current_thread():
            reaper.join(timeout=2.0)
        for session in sessions:
            session.close()
