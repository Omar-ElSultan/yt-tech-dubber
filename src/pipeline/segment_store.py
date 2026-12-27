"""Crash-safe, lossless WAV segment cache with atomic writes and integrity validation."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import shutil
import uuid
import wave
from collections.abc import Collection
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.domain.models import DubbedSegment, TimedSegment

SEGMENT_SCHEMA_VERSION = 2
DEFAULT_CACHE_MAX_GB = 2.0
_BYTES_PER_GB = 1024**3
_PCM_CHANNELS = 1
_PCM_SAMPLE_WIDTH = 2


@dataclass(frozen=True)
class SegmentRecord:
    """Versioned on-disk metadata commit marker for a cached lossless WAV segment."""

    index: int
    start: float
    end: float
    source_text_sha1: str
    arabic_text: str
    audio_filename: str
    audio_sha256: str
    audio_frames: int
    sample_rate: int
    audio_duration: float
    provider: str
    tts_model: str
    voice: str
    schema_version: int = SEGMENT_SCHEMA_VERSION


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Atomically write bytes via a same-directory temp file, fsync, and os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text via a same-directory temp file and os.replace."""
    atomic_write_bytes(path, text.encode("utf-8"))


def encode_pcm_wav_bytes(pcm: bytes, sample_rate: int) -> bytes:
    """Wrap mono 16-bit little-endian PCM frames in a lossless RIFF/WAVE container."""
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate!r}.")
    if not pcm:
        raise ValueError("Cannot encode empty PCM buffer to WAV.")
    frame_bytes = _PCM_CHANNELS * _PCM_SAMPLE_WIDTH
    if len(pcm) % frame_bytes != 0:
        raise ValueError(
            f"PCM byte length ({len(pcm)}) must be a multiple of frame size ({frame_bytes})."
        )
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(_PCM_CHANNELS)
        wf.setsampwidth(_PCM_SAMPLE_WIDTH)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


def _sha1_text(text: str) -> str:
    return hashlib.sha1((text or "").encode("utf-8")).hexdigest()


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _parse_record(data: Any) -> SegmentRecord | None:
    if not isinstance(data, dict):
        return None
    schema_version = data.get("schema_version")
    if not _is_strict_int(schema_version) or schema_version != SEGMENT_SCHEMA_VERSION:
        return None

    index = data.get("index")
    audio_frames = data.get("audio_frames")
    sample_rate = data.get("sample_rate")
    if (
        not _is_strict_int(index)
        or not _is_strict_int(audio_frames)
        or audio_frames <= 0
        or not _is_strict_int(sample_rate)
        or sample_rate <= 0
    ):
        return None

    try:
        start = float(data["start"])
        end = float(data["end"])
        audio_duration = float(data["audio_duration"])
    except (KeyError, TypeError, ValueError):
        return None
    if audio_duration <= 0.0:
        return None

    source_text_sha1 = data.get("source_text_sha1")
    arabic_text = data.get("arabic_text")
    audio_filename = data.get("audio_filename")
    audio_sha256 = data.get("audio_sha256")
    provider = data.get("provider")
    tts_model = data.get("tts_model")
    voice = data.get("voice")
    if not all(
        isinstance(v, str)
        for v in (
            source_text_sha1,
            arabic_text,
            audio_filename,
            audio_sha256,
            provider,
            tts_model,
            voice,
        )
    ):
        return None
    if not source_text_sha1 or not arabic_text or not audio_filename or not audio_sha256:
        return None

    return SegmentRecord(
        index=index,
        start=start,
        end=end,
        source_text_sha1=source_text_sha1,
        arabic_text=arabic_text,
        audio_filename=audio_filename,
        audio_sha256=audio_sha256,
        audio_frames=audio_frames,
        sample_rate=sample_rate,
        audio_duration=audio_duration,
        provider=provider,
        tts_model=tts_model,
        voice=voice,
        schema_version=SEGMENT_SCHEMA_VERSION,
    )


class SegmentStore:
    """Stores and validates dubbed audio segments as lossless WAV + atomic JSON metadata."""

    def __init__(self, cache_dir: Path | str) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def meta_path(self, index: int) -> Path:
        return self.cache_dir / f"seg_{index:04d}.json"

    def audio_path(self, index: int) -> Path:
        return self.cache_dir / f"seg_{index:04d}.wav"

    def _legacy_mp3_path(self, index: int) -> Path:
        return self.cache_dir / f"seg_{index:04d}.mp3"

    def invalidate(self, index: int) -> None:
        """Delete metadata, WAV audio, and any legacy MP3 artifact for segment `index`."""
        meta_file = self.meta_path(index)
        referenced_audio: Path | None = None
        if meta_file.exists():
            try:
                raw = json.loads(meta_file.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    fname = raw.get("audio_filename")
                    if isinstance(fname, str) and fname and Path(fname).name == fname:
                        referenced_audio = self.cache_dir / fname
            except Exception:
                pass

        for candidate in (
            meta_file,
            self.audio_path(index),
            self._legacy_mp3_path(index),
            referenced_audio,
        ):
            if candidate is not None:
                try:
                    candidate.unlink(missing_ok=True)
                except OSError:
                    pass

    def load(self, seg: TimedSegment) -> DubbedSegment | None:
        """Load and fully verify a cached segment; invalidates and returns None on any defect."""
        meta_file = self.meta_path(seg.index)
        if not meta_file.exists():
            self.invalidate(seg.index)
            return None

        try:
            raw = json.loads(meta_file.read_text(encoding="utf-8"))
        except Exception:
            self.invalidate(seg.index)
            return None

        record = _parse_record(raw)
        if record is None:
            self.invalidate(seg.index)
            return None

        if record.index != seg.index:
            self.invalidate(seg.index)
            return None

        if record.source_text_sha1 != _sha1_text(seg.text):
            self.invalidate(seg.index)
            return None

        if (
            Path(record.audio_filename).name != record.audio_filename
            or not record.audio_filename.lower().endswith(".wav")
        ):
            self.invalidate(seg.index)
            return None

        audio_file = self.cache_dir / record.audio_filename
        if not audio_file.exists() or not audio_file.is_file():
            self.invalidate(seg.index)
            return None

        try:
            wav_bytes = audio_file.read_bytes()
        except OSError:
            self.invalidate(seg.index)
            return None

        if not wav_bytes:
            self.invalidate(seg.index)
            return None

        if hashlib.sha256(wav_bytes).hexdigest() != record.audio_sha256:
            self.invalidate(seg.index)
            return None

        try:
            with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
                if (
                    wf.getnchannels() != _PCM_CHANNELS
                    or wf.getsampwidth() != _PCM_SAMPLE_WIDTH
                    or wf.getframerate() != record.sample_rate
                ):
                    self.invalidate(seg.index)
                    return None
                header_frames = wf.getnframes()
                if header_frames != record.audio_frames:
                    self.invalidate(seg.index)
                    return None
                pcm_payload = wf.readframes(header_frames)
        except Exception:
            self.invalidate(seg.index)
            return None

        expected_pcm_bytes = record.audio_frames * _PCM_CHANNELS * _PCM_SAMPLE_WIDTH
        if len(pcm_payload) != expected_pcm_bytes:
            self.invalidate(seg.index)
            return None

        _touch_dir_mtime(self.cache_dir)
        return DubbedSegment(
            index=seg.index,
            start=seg.start,
            end=seg.end,
            source_text=seg.text,
            arabic_text=record.arabic_text,
            audio_path=audio_file,
            audio_duration=record.audio_duration,
            provider=record.provider,
        )

    def save(
        self,
        seg: TimedSegment,
        *,
        arabic_text: str,
        pcm: bytes,
        sample_rate: int,
        provider: str,
        tts_model: str,
        voice: str,
    ) -> DubbedSegment:
        """Persist WAV audio first, then atomically write metadata JSON as commit marker."""
        wav_bytes = encode_pcm_wav_bytes(pcm, sample_rate)
        audio_file = self.audio_path(seg.index)
        audio_frames = len(pcm) // (_PCM_CHANNELS * _PCM_SAMPLE_WIDTH)
        audio_duration = round(audio_frames / float(sample_rate), 3)

        record = SegmentRecord(
            index=seg.index,
            start=seg.start,
            end=seg.end,
            source_text_sha1=_sha1_text(seg.text),
            arabic_text=arabic_text,
            audio_filename=audio_file.name,
            audio_sha256=hashlib.sha256(wav_bytes).hexdigest(),
            audio_frames=audio_frames,
            sample_rate=sample_rate,
            audio_duration=audio_duration,
            provider=provider,
            tts_model=tts_model,
            voice=voice,
            schema_version=SEGMENT_SCHEMA_VERSION,
        )

        # Commit protocol: WAV payload first, metadata JSON second (commit marker).
        atomic_write_bytes(audio_file, wav_bytes)
        atomic_write_text(
            self.meta_path(seg.index),
            json.dumps(asdict(record), ensure_ascii=False, indent=2),
        )
        try:
            self._legacy_mp3_path(seg.index).unlink(missing_ok=True)
        except OSError:
            pass
        _touch_dir_mtime(self.cache_dir)

        return DubbedSegment(
            index=seg.index,
            start=seg.start,
            end=seg.end,
            source_text=seg.text,
            arabic_text=arabic_text,
            audio_path=audio_file,
            audio_duration=audio_duration,
            provider=provider,
        )


def _touch_dir_mtime(path: Path) -> None:
    """Refresh directory mtime for LRU tracking without raising on transient OS errors."""
    try:
        os.utime(path, None)
    except OSError:
        pass


def _norm_path(path: Path | str) -> str:
    return os.path.normcase(str(Path(path).resolve()))


def _dir_size_bytes(directory: Path) -> int:
    total = 0
    try:
        for root_dir, _dirnames, filenames in os.walk(directory, followlinks=False):
            root_path = Path(root_dir)
            for fname in filenames:
                fpath = root_path / fname
                try:
                    if not fpath.is_symlink():
                        total += fpath.stat().st_size
                except OSError:
                    continue
    except OSError:
        return total
    return total


def get_cache_max_bytes() -> int:
    """Read DUBBER_CACHE_MAX_GB from the environment and return the limit in bytes (default 2 GiB)."""
    raw = (os.environ.get("DUBBER_CACHE_MAX_GB") or "").strip()
    if not raw:
        return int(DEFAULT_CACHE_MAX_GB * _BYTES_PER_GB)
    try:
        gb = float(raw)
    except ValueError:
        return int(DEFAULT_CACHE_MAX_GB * _BYTES_PER_GB)
    if not math.isfinite(gb) or gb < 0.0:
        return int(DEFAULT_CACHE_MAX_GB * _BYTES_PER_GB)
    return int(gb * _BYTES_PER_GB)


def evict_cache(
    cache_root: Path | str,
    *,
    max_bytes: int | None = None,
    protected_dirs: Collection[Path | str] = (),
) -> int:
    """Evict least-recently-used cache subdirectories by mtime until total size <= max_bytes.

    Directories matching ``protected_dirs`` (active live sessions or jobs) are never deleted.
    Returns the total number of bytes freed.
    """
    root = Path(cache_root)
    if not root.exists() or not root.is_dir():
        return 0

    limit = get_cache_max_bytes() if max_bytes is None else max(0, int(max_bytes))
    protected_norm = {_norm_path(p) for p in protected_dirs}

    total_bytes = 0
    evictable: list[tuple[float, str, Path, int]] = []

    try:
        entries = list(root.iterdir())
    except OSError:
        return 0

    for entry in entries:
        try:
            if entry.is_symlink() or not entry.is_dir():
                continue
            stat = entry.stat()
        except OSError:
            continue
        size = _dir_size_bytes(entry)
        total_bytes += size
        if _norm_path(entry) not in protected_norm:
            evictable.append((stat.st_mtime, entry.name, entry, size))

    if total_bytes <= limit:
        return 0

    # Oldest directory mtime first (LRU), with name tie-breaker for deterministic eviction.
    evictable.sort(key=lambda item: (item[0], item[1]))

    bytes_freed = 0
    for _mtime, _name, entry, size in evictable:
        if total_bytes <= limit:
            break
        shutil.rmtree(entry, ignore_errors=True)
        remaining = _dir_size_bytes(entry) if entry.exists() else 0
        freed = max(0, size - remaining)
        total_bytes -= freed
        bytes_freed += freed

    return bytes_freed
