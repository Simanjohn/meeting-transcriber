"""Local Whisper transcription: live chunks and post-meeting Second Pass."""

from __future__ import annotations

import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
from faster_whisper import WhisperModel

from .words import WordList, apply_corrections

# ---------- Settings ----------
MODEL_SIZE = "base.en"  # accurate model: Second Pass (and fallback for live)
LIVE_MODEL_SIZE = "tiny.en"  # fast model for live captions (about 2x faster)
BUNDLED_MODEL_NAMES = (MODEL_SIZE, LIVE_MODEL_SIZE)
# Optional override for tests/portable runs: folder holding base.en/ tiny.en/.
ENV_MODELS_DIR = "MEETING_TRANSCRIBER_MODELS_DIR"
DEVICE = "cpu"
COMPUTE_TYPE = "int8"
LANGUAGE = "en"
USE_VAD = True
LIVE_BEAM_SIZE = 1  # greedy search for live chunks (fast; Second Pass refines it)
LIVE_CONDITION_ON_PREVIOUS_TEXT = False  # live chunks are independent; no drift
# Single temperature = no retry loop. On a quiet or awkward live chunk the
# retries produced the same text but stalled captions for 5-6 seconds.
LIVE_TEMPERATURE = 0.0
SECOND_PASS_BEAM_SIZE = 5  # decoding search width for the accurate second pass
# ------------------------------


class ModelNotLoadedError(RuntimeError):
    """Raised when transcription is requested before the model is loaded."""


def physical_core_count() -> int | None:
    """Number of physical CPU cores on Windows (ignores hyper-threading).

    CTranslate2 runs fastest on physical cores. On the i7-7600U this is 2,
    while ``os.cpu_count()`` reports 4 logical processors.
    """
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class _InfoUnion(ctypes.Union):
            _fields_ = [
                ("Flags", ctypes.c_ubyte),
                ("Reserved", ctypes.c_uint64 * 2),
            ]

        class SystemLogicalProcessorInformation(ctypes.Structure):
            _fields_ = [
                ("ProcessorMask", ctypes.c_size_t),
                ("Relationship", ctypes.c_int),
                ("u", _InfoUnion),
            ]

        kernel32 = ctypes.windll.kernel32
        length = wintypes.DWORD(0)
        kernel32.GetLogicalProcessorInformation(None, ctypes.byref(length))
        if length.value == 0:
            return None
        buffer = (ctypes.c_byte * length.value)()
        if not kernel32.GetLogicalProcessorInformation(
            buffer, ctypes.byref(length)
        ):
            return None
        entry_size = ctypes.sizeof(SystemLogicalProcessorInformation)
        cores = 0
        for offset in range(0, length.value, entry_size):
            info = SystemLogicalProcessorInformation.from_buffer(buffer, offset)
            if info.Relationship == 0:  # RelationProcessorCore
                cores += 1
        return cores or None
    except Exception:
        return None


def default_cpu_threads() -> int:
    """Threads for the local model: physical cores, fallback to half the logical."""
    logical = os.cpu_count() or 2
    cores = physical_core_count()
    if not cores or cores < 1:
        cores = max(1, logical // 2)
    return max(1, min(int(cores), logical))


# ------------------------------------------------- bundled speech models
def app_dir() -> Path:
    """Folder that holds the app: next to the .exe when packaged, else the project."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[1]


def models_directory() -> Path:
    """Folder holding bundled speech models (``base.en/`` and ``tiny.en/``).

    ``MEETING_TRANSCRIBER_MODELS_DIR`` wins when set. Otherwise the installer
    places the models in a ``models`` folder next to ``MeetingTranscriber.exe``.
    """
    override = os.environ.get(ENV_MODELS_DIR)
    if override and override.strip():
        return Path(override).expanduser()
    return app_dir() / "models"


def bundled_model_path(
    name: str, models_dir: str | os.PathLike | None = None
) -> Path | None:
    """Return the bundled model folder when it contains ``model.bin``."""
    base = (
        Path(models_dir).expanduser()
        if models_dir is not None
        else models_directory()
    )
    candidate = base / str(name)
    if (candidate / "model.bin").is_file():
        return candidate
    return None


def default_transcriber(
    fast_live: bool = True, *, models_dir: str | os.PathLike | None = None
) -> "Transcriber":
    """Build the Transcriber the app uses at startup.

    Packaged installs ship both models in a ``models`` folder, so they are
    loaded straight from disk and never from the Hugging Face cache or network.
    When no bundled models exist (development runs), the normal model names are
    used, which picks up the local Hugging Face cache just as before.
    """
    base_path = bundled_model_path(MODEL_SIZE, models_dir)
    if base_path is None:
        return Transcriber(fast_live=fast_live)
    tiny_path = bundled_model_path(LIVE_MODEL_SIZE, models_dir)
    return Transcriber(
        model_size=MODEL_SIZE,
        model_path=base_path,
        live_model_size=LIVE_MODEL_SIZE,
        live_model_path=tiny_path,
        fast_live=fast_live,
    )


class SecondPassCancelled(Exception):
    """Raised inside the second pass when the user cancels it."""


@dataclass(frozen=True)
class TranscriptSegment:
    start: float
    end: float
    text: str
    speaker: int | None = None


def format_transcript(
    segments: Iterable[TranscriptSegment], start_wall: float | None = None
) -> str:
    """Format second-pass segments as ``[HH:MM:SS] text`` lines.

    Cloud Second Pass segments can carry a ``speaker`` number; those are shown
    as ``Speaker 1``, ``Speaker 2`` (and so on). Offline segments leave it
    unset and keep the original ``[HH:MM:SS] text`` format.
    """
    if start_wall is None:
        start_wall = time.time()
    lines: list[str] = []
    for seg in segments:
        ts = time.strftime("%H:%M:%S", time.localtime(start_wall + seg.start))
        speaker = getattr(seg, "speaker", None)
        if speaker is not None:
            try:
                label = f"Speaker {int(speaker) + 1}: "
            except (TypeError, ValueError):
                label = ""
            lines.append(f"[{ts}] {label}{seg.text}")
        else:
            lines.append(f"[{ts}] {seg.text}")
    return "\n".join(lines)


def decode_audio_file(
    audio_path: str | Path, sampling_rate: int = 16000
) -> np.ndarray:
    """Decode an audio file to mono float32 samples at ``sampling_rate``.

    Decoding uses PyAV's bundled FFmpeg directly. faster-whisper's own
    ``decode_audio`` cannot be used here: it passes ``metadata_errors`` to
    ``av.open``, which PyAV 19 no longer accepts.
    """
    path = Path(audio_path)
    if not path.exists():
        raise FileNotFoundError(f"Recording not found: {path}")
    try:
        import av

        resampler = av.audio.resampler.AudioResampler(
            format="s16", layout="mono", rate=sampling_rate
        )
        chunks: list[np.ndarray] = []
        with av.open(str(path), mode="r") as container:
            iterator = container.decode(audio=0)
            while True:
                try:
                    frame = next(iterator)
                except StopIteration:
                    break
                except av.error.InvalidDataError:
                    continue
                frame.pts = None
                for resampled in resampler.resample(frame):
                    chunks.append(np.asarray(resampled.to_ndarray()).reshape(-1))
        for resampled in resampler.resample(None):
            chunks.append(np.asarray(resampled.to_ndarray()).reshape(-1))
    except Exception as exc:
        raise ValueError(
            f"Could not read audio from “{path.name}”: {exc}"
        ) from exc
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32) / 32768.0


class Transcriber:
    """Wraps local faster-whisper models with approved-word corrections.

    Two models can be loaded, both from local files only (no network):

    * ``base.en`` (``model_size``) for the accurate Second Pass, and as the
      live model when fast live captions are switched off or unavailable;
    * ``tiny.en`` (``live_model_size``) for fast live captions when
      ``fast_live`` is on. About twice as fast as ``base.en`` on this CPU.

    If ``tiny.en`` is not present locally, loading still succeeds and live
    captions fall back to ``base.en`` (``fast_live_error`` records why).
    """

    def __init__(
        self,
        model_size: str = MODEL_SIZE,
        model_path: str | Path | None = None,
        *,
        live_model_size: str | None = LIVE_MODEL_SIZE,
        live_model_path: str | Path | None = None,
        fast_live: bool = True,
        device: str = DEVICE,
        compute_type: str = COMPUTE_TYPE,
        use_vad: bool = USE_VAD,
        beam_size: int = SECOND_PASS_BEAM_SIZE,
        cpu_threads: int | None = None,
        local_files_only: bool = True,
    ) -> None:
        self.model_size = model_size
        self.model_path = Path(model_path) if model_path is not None else None
        self.live_model_size = live_model_size
        self.live_model_path = (
            Path(live_model_path) if live_model_path is not None else None
        )
        self.fast_live = bool(fast_live)
        self.device = device
        self.compute_type = compute_type
        self.use_vad = bool(use_vad)
        self.beam_size = int(beam_size)
        self.cpu_threads = (
            int(cpu_threads)
            if cpu_threads is not None and int(cpu_threads) > 0
            else default_cpu_threads()
        )
        self.local_files_only = bool(local_files_only)
        self._model: WhisperModel | None = None  # accurate (base.en)
        self._live_model: WhisperModel | None = None  # fast (tiny.en), optional
        self._live_model_error: str | None = None
        self._live_load_attempted = False
        self._load_lock = threading.Lock()
        self._transcribe_lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def fast_live_available(self) -> bool:
        """True when the fast live model is loaded and can be used."""
        return self._live_model is not None

    @property
    def fast_live_active(self) -> bool:
        """True when live captions currently use the fast (tiny.en) model."""
        return self.fast_live and self._live_model is not None

    @property
    def live_model_name(self) -> str:
        """Model live captions use right now (``tiny.en`` or fallback)."""
        if self.fast_live_active and self.live_model_size:
            return str(self.live_model_size)
        return self.model_size

    @property
    def fast_live_error(self) -> str | None:
        """Why the optional fast live model could not be loaded, if it failed."""
        return self._live_model_error

    def set_fast_live(self, enabled: bool) -> None:
        """Choose fast (tiny.en) live captions or accurate (base.en) live."""
        self.fast_live = bool(enabled)

    @staticmethod
    def _resolve_source(
        model_size: str, model_path: Path | None
    ) -> str:
        if model_path is not None:
            if not model_path.exists():
                raise FileNotFoundError(
                    f"Whisper model folder not found: {model_path}"
                )
            return str(model_path)
        return model_size

    def _source(self) -> str:
        return self._resolve_source(self.model_size, self.model_path)

    def _live_source(self) -> str:
        return self._resolve_source(
            str(self.live_model_size or self.model_size), self.live_model_path
        )

    def _needs_separate_live_model(self) -> bool:
        if not self.live_model_size:
            return False
        return bool(
            self.live_model_path is not None
            or self.live_model_size != self.model_size
        )

    def load(self) -> None:
        """Load the local model(s) (idempotent, thread-safe).

        The accurate ``base.en`` model is required. The optional fast live
        model is loaded too when available; if it is missing, loading still
        succeeds so live captions work with ``base.en``.
        """
        if self._model is not None and self._live_load_attempted:
            return
        with self._load_lock:
            if self._model is None:
                self._model = WhisperModel(
                    self._source(),
                    device=self.device,
                    compute_type=self.compute_type,
                    cpu_threads=self.cpu_threads,
                    local_files_only=self.local_files_only,
                )
            if not self._live_load_attempted:
                self._live_load_attempted = True
                if self._needs_separate_live_model():
                    try:
                        self._live_model = WhisperModel(
                            self._live_source(),
                            device=self.device,
                            compute_type=self.compute_type,
                            cpu_threads=self.cpu_threads,
                            local_files_only=self.local_files_only,
                        )
                    except Exception as exc:
                        # Fast live captions are optional: fall back to base.en.
                        self._live_model = None
                        self._live_model_error = str(exc)

    def _require_model(self) -> WhisperModel:
        if self._model is None:
            raise ModelNotLoadedError("The transcription model is not loaded yet.")
        return self._model

    def transcribe_chunk(
        self, audio: np.ndarray, words: WordList | None = None
    ) -> list[str]:
        """Transcribe one live audio chunk; returns corrected segment texts.

        Live chunks use the fast ``tiny.en`` model (when loaded and enabled),
        greedy decoding, and never retry at higher temperatures (fast,
        predictable latency). Second Pass re-transcribes the whole recording
        with the accurate ``base.en`` model, beam search and retries.
        """
        if audio is None or len(audio) == 0:
            return []
        words = words or WordList()
        terms = list(words.terms)
        corrections = dict(words.corrections)
        hot = ", ".join(terms) if terms else None
        model = self._require_model()
        use_fast_live = self.fast_live and self._live_model is not None
        live_model = self._live_model if use_fast_live else model

        result: list[str] = []
        with self._transcribe_lock:
            segments, _info = live_model.transcribe(
                audio,
                language=LANGUAGE,
                beam_size=LIVE_BEAM_SIZE,
                condition_on_previous_text=LIVE_CONDITION_ON_PREVIOUS_TEXT,
                temperature=LIVE_TEMPERATURE,
                vad_filter=self.use_vad,
                hotwords=hot,
            )
            for seg in segments:
                txt = apply_corrections(seg.text.strip(), terms, corrections)
                if txt:
                    result.append(txt)
        return result

    def transcribe_second_pass(
        self,
        audio_path: str | Path,
        words: WordList | None = None,
        *,
        cancel_event: threading.Event | None = None,
        on_progress: Callable[[int], None] | None = None,
    ) -> list[TranscriptSegment]:
        """Re-transcribe a whole recording with full context and beam search.

        Raises ``SecondPassCancelled`` if ``cancel_event`` is set while running.
        ``on_progress`` receives integer percentages from 0 to 100.
        """
        path = Path(audio_path)
        if not path.exists():
            raise FileNotFoundError(f"Recording not found: {path}")
        if cancel_event is not None and cancel_event.is_set():
            raise SecondPassCancelled()

        words = words or WordList()
        terms = list(words.terms)
        corrections = dict(words.corrections)
        hot = ", ".join(terms) if terms else None
        model = self._require_model()

        # Decode ourselves (PyAV 19 broke faster-whisper's own path decoding)
        # and hand the model 16 kHz mono float32 samples.
        audio = decode_audio_file(path)
        if audio.size == 0:
            raise ValueError(f"The recording “{path.name}” contains no audio.")

        result: list[TranscriptSegment] = []
        with self._transcribe_lock:
            segments, info = model.transcribe(
                audio,
                language=LANGUAGE,
                vad_filter=self.use_vad,
                hotwords=hot,
                beam_size=self.beam_size,
                condition_on_previous_text=True,
            )
            total = max(float(getattr(info, "duration", 0) or 0), 0.01)
            last_pct = -1
            for seg in segments:
                if cancel_event is not None and cancel_event.is_set():
                    raise SecondPassCancelled()
                txt = apply_corrections(seg.text.strip(), terms, corrections)
                if txt:
                    result.append(
                        TranscriptSegment(
                            start=float(seg.start),
                            end=float(seg.end),
                            text=txt,
                        )
                    )
                pct = min(99, int(100 * float(seg.end) / total))
                if pct != last_pct:
                    last_pct = pct
                    if on_progress is not None:
                        on_progress(pct)
            if cancel_event is not None and cancel_event.is_set():
                raise SecondPassCancelled()
            if on_progress is not None:
                on_progress(100)
        return result
