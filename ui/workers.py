"""Background Qt threads for model loading, audio capture and transcription.

The UI thread never blocks on the microphone or Whisper: it only reacts to
signals emitted here.
"""

from __future__ import annotations

import json
import queue
import threading
import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import QThread, Signal

from core.ai import AICancelled
from core.audio import (
    TARGET_RATE,
    AudioCapture,
    AudioError,
    SpeechChunker,
    WavRecorder,
)
from core.cloud import (
    CloudError,
    build_stream_url,
    close_stream_quietly,
    float32_to_pcm16,
    keyterms_from_words,
    open_stream,
    parse_stream_payload,
    stream_connect_error,
    stream_exception_message,
)
from core.transcriber import (
    SecondPassCancelled,
    Transcriber,
    format_transcript,
)
from core.words import WordList, apply_corrections

_STOP = object()
_FLUSH = object()
_FINALIZE = object()
_ABORT = object()
# If several live chunks are already waiting, join up to this much audio
# (about two forced chunks) into one model call instead of falling behind.
MAX_LIVE_BATCH_SECONDS = 8.0


class ModelLoadWorker(QThread):
    """Loads the local Whisper model once, off the UI thread."""

    loaded = Signal()
    failed = Signal(str)

    def __init__(self, transcriber: Transcriber, parent=None) -> None:
        super().__init__(parent)
        self._transcriber = transcriber

    def run(self) -> None:  # noqa: D102
        try:
            self._transcriber.load()
        except Exception as exc:  # pragma: no cover - depends on local install
            self.failed.emit(str(exc))
            return
        self.loaded.emit()


class CaptureWorker(QThread):
    """Captures mic + loopback, records WAV, and emits finished speech chunks."""

    started_ok = Signal(list)      # source labels e.g. ["microphone (you)"]
    chunk_ready = Signal(object)   # np.ndarray (16 kHz mono float32)
    level_changed = Signal(float)  # 0..1 display level
    warning = Signal(str)          # non-fatal, e.g. Bluetooth has no loopback
    error = Signal(str)
    finished_ok = Signal(object)   # Path to WAV, or None when not recording

    def __init__(
        self,
        recording_path: Path | None = None,
        parent=None,
        *,
        capture_factory=None,
    ) -> None:
        super().__init__(parent)
        self._recording_path = Path(recording_path) if recording_path else None
        self._capture_factory = capture_factory or AudioCapture
        self._stop = threading.Event()
        self._capture: AudioCapture | None = None
        self._capture_lock = threading.Lock()
        self._decision = threading.Event()
        self._mic_only_answer: bool | None = None

    def request_stop(self) -> None:
        self._stop.set()

    def answer_warning(self, mic_only: bool) -> None:
        """Answer the Bluetooth/no-loopback question: mic only, or cancel."""
        self._mic_only_answer = bool(mic_only)
        self._decision.set()

    def force_close(self) -> None:
        """Emergency fallback: close device streams if stopping takes too long."""
        with self._capture_lock:
            cap = self._capture
        if cap is not None:
            try:
                cap.close()
            except Exception:
                pass

    def run(self) -> None:  # noqa: D102
        cap = self._capture_factory()
        with self._capture_lock:
            self._capture = cap
        recorder: WavRecorder | None = None
        wav_path: Path | None = None
        chunker = SpeechChunker()
        try:
            discovery = cap.open()
            proceed = True
            if discovery.output_warning:
                # Ask the user before capturing: Windows is playing to an
                # output (e.g. Bluetooth earbuds) that has no loopback.
                self.warning.emit(discovery.output_warning)
                while not self._decision.wait(0.05):
                    if self._stop.is_set():
                        break
                if self._stop.is_set() or self._mic_only_answer is not True:
                    proceed = False
                else:
                    cap.drop_loopback()
                    if not getattr(cap, "has_mic", True):
                        raise AudioError(
                            "No microphone is available. Connect a microphone, or "
                            "switch Windows sound to laptop speakers or wired "
                            "headphones, then press Start listening."
                        )
            if not proceed:
                return

            self.started_ok.emit(cap.source_labels)

            if self._recording_path is not None:
                recorder = WavRecorder(self._recording_path)
                recorder.open()
                wav_path = self._recording_path

            while not self._stop.is_set():
                audio = cap.read_slice()
                if audio is None:
                    break
                if recorder is not None:
                    recorder.write(audio)
                if len(audio):
                    peak = float(np.abs(audio).max())
                    self.level_changed.emit(min(1.0, peak ** 0.5))
                chunk = chunker.feed(audio)
                if chunk is not None:
                    self.chunk_ready.emit(chunk)

            # Stop pressed: send whatever speech is still buffered.
            leftover = chunker.flush()
            if leftover is not None:
                self.chunk_ready.emit(leftover)
        except Exception as exc:
            self.error.emit(str(exc))
        finally:
            try:
                self.level_changed.emit(0.0)
            except Exception:
                pass
            if recorder is not None:
                recorder.close()
            with self._capture_lock:
                self._capture = None
            try:
                cap.close()
            except Exception:
                pass
            self.finished_ok.emit(wav_path)


class TranscribeWorker(QThread):
    """Transcribes queued chunks in order; word list is re-read for every batch.

    The approved word list therefore takes effect from the very next chunk.
    When the model is behind (several chunks already queued), chunks are
    joined oldest-first so short utterances cannot build up a growing lag.
    """

    lines_ready = Signal(list)
    error = Signal(str)
    flushed = Signal()

    def __init__(self, transcriber: Transcriber, parent=None) -> None:
        super().__init__(parent)
        self._transcriber = transcriber
        self._queue: "queue.Queue[object]" = queue.Queue()
        self._words = WordList()
        self._words_lock = threading.Lock()

    def set_words(self, words: WordList) -> None:
        """Replace the snapshot used for all chunks processed from now on."""
        with self._words_lock:
            self._words = WordList(
                terms=list(words.terms), corrections=dict(words.corrections)
            )

    def _words_snapshot(self) -> WordList:
        with self._words_lock:
            return self._words

    def submit(self, audio: np.ndarray) -> None:
        self._queue.put(audio)

    def request_flush(self) -> None:
        self._queue.put(_FLUSH)

    def request_stop(self) -> None:
        self._queue.put(_STOP)

    def pending_count(self) -> int:
        return self._queue.qsize()

    def _take_batch(
        self, first: np.ndarray
    ) -> tuple[np.ndarray, list[object]]:
        """Join ``first`` with audio already queued behind it (oldest first).

        Stops at the batch size limit or at the first control marker
        (``_STOP`` / ``_FLUSH``). A marker is returned instead of a later
        chunk so control signals stay in order; it is handled after this
        audio has been transcribed.
        """
        parts: list[np.ndarray] = [first]
        total = len(first)
        limit = max(1, int(MAX_LIVE_BATCH_SECONDS * TARGET_RATE))
        markers: list[object] = []
        while total < limit:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            if isinstance(item, np.ndarray):
                parts.append(item)
                total += len(item)
            else:
                markers.append(item)
                break
        if len(parts) == 1:
            return first, markers
        return np.concatenate(parts), markers

    def run(self) -> None:  # noqa: D102
        while True:
            item = self._queue.get()
            if item is _STOP:
                break
            if item is _FLUSH:
                self.flushed.emit()
                continue
            batch, markers = self._take_batch(item)
            try:
                lines = self._transcriber.transcribe_chunk(
                    batch, self._words_snapshot()
                )
            except Exception as exc:
                self.error.emit(str(exc))
            else:
                if lines:
                    self.lines_ready.emit(list(lines))
            stopped = False
            for marker in markers:
                if marker is _STOP:
                    stopped = True
                    break
                if marker is _FLUSH:
                    self.flushed.emit()
            if stopped:
                break


class _Configure:
    """Internal queue marker: send new keyterms to the live stream."""

    __slots__ = ("keyterms",)

    def __init__(self, keyterms: list[str]) -> None:
        self.keyterms = keyterms


class CloudLiveWorker(QThread):
    """Streams small audio slices to Deepgram Nova-3 and emits live text.

    Signals
    -------
    connected : the WebSocket is open and audio can flow
    partial_line : the interim line (replaces the previous interim line)
    final_line : one finalized piece of speech (append it)
    failed : a readable, key-free explanation; the caller may fall back offline

    The API key is only placed in the ``Authorization`` header. It is never
    logged, emitted, or put into the request URL.
    """

    connected = Signal()
    partial_line = Signal(str)
    final_line = Signal(str)
    failed = Signal(str)

    def __init__(
        self,
        api_key: str,
        words: WordList | None = None,
        parent=None,
        *,
        connector=None,
        finalize_timeout: float = 2.0,
    ) -> None:
        super().__init__(parent)
        key = (api_key or "").strip()
        if not key:
            raise ValueError("A Deepgram API key is required for Cloud captions.")
        self._api_key = key
        self._words = self._copy_words(words)
        self._words_lock = threading.Lock()
        self._connector = connector or open_stream
        self._finalize_timeout = max(0.1, float(finalize_timeout))
        self._queue: "queue.Queue[object]" = queue.Queue()
        self._stop_requested = threading.Event()
        self._abort_requested = threading.Event()
        self._finalize_sent = threading.Event()
        self._queue_lock = threading.Lock()
        self._abort_queued = False
        self._ws = None
        self._ws_lock = threading.Lock()
        self._sender_error: str | None = None
        self._sender: threading.Thread | None = None

    @staticmethod
    def _copy_words(words: WordList | None) -> WordList:
        if words is None:
            return WordList()
        return WordList(terms=list(words.terms), corrections=dict(words.corrections))

    # ------------------------------------------------------------ public API
    def submit(self, audio: np.ndarray) -> None:
        """Queue one audio slice (converted to 16 kHz mono PCM16)."""
        if self._stop_requested.is_set() or self._abort_requested.is_set():
            return
        pcm = float32_to_pcm16(audio)
        if pcm:
            self._queue.put(pcm)

    def set_words(self, words: WordList) -> None:
        """Update corrections now and keyterms from the next stream update."""
        snapshot = self._copy_words(words)
        with self._words_lock:
            self._words = snapshot
        if not self._stop_requested.is_set() and not self._abort_requested.is_set():
            self._queue.put(_Configure(keyterms_from_words(snapshot)))

    def request_stop(self) -> None:
        """Ask the stream to flush buffered audio (Finalize) and finish."""
        if self._stop_requested.is_set():
            return
        self._stop_requested.set()
        self._queue.put(_FINALIZE)

    def abort(self) -> None:
        """Immediately close the connection (used when the app closes)."""
        self._abort_requested.set()
        self._stop_requested.set()
        with self._queue_lock:
            if not self._abort_queued:
                self._abort_queued = True
                self._queue.put(_ABORT)
        with self._ws_lock:
            ws = self._ws
        close_stream_quietly(ws)

    # ----------------------------------------------------------- thread body
    def run(self) -> None:  # noqa: D102
        ws = None
        sender: threading.Thread | None = None
        try:
            with self._words_lock:
                words = self._words
            url = build_stream_url(words)
            try:
                ws = self._connector(self._api_key, url)
            except CloudError as exc:
                if not self._abort_requested.is_set():
                    self.failed.emit(str(exc))
                return
            except Exception as exc:
                if not self._abort_requested.is_set():
                    self.failed.emit(stream_connect_error(exc))
                return
            with self._ws_lock:
                self._ws = ws
            if self._abort_requested.is_set():
                return
            self.connected.emit()

            sender = threading.Thread(
                target=self._send_loop,
                args=(ws,),
                name="DeepgramAudioSender",
                daemon=True,
            )
            self._sender = sender
            sender.start()
            self._recv_loop(ws)
        finally:
            with self._ws_lock:
                self._ws = None
            close_stream_quietly(ws)
            # Wake the sender if it is still waiting for more audio.
            self._queue.put(_ABORT)
            if sender is None:
                sender = self._sender
            if sender is not None and sender is not threading.current_thread():
                sender.join(timeout=1.0)

    # -------------------------------------------------------------- sending
    def _record_sender_error(self, ws, exc: BaseException) -> None:
        if self._sender_error is None and not self._abort_requested.is_set():
            self._sender_error = stream_exception_message(exc)
        close_stream_quietly(ws)

    def _send_loop(self, ws) -> None:
        while True:
            item = self._queue.get()
            if item is _ABORT or self._abort_requested.is_set():
                return
            if item is _FINALIZE:
                try:
                    ws.send(json.dumps({"type": "Finalize"}))
                except Exception as exc:
                    self._record_sender_error(ws, exc)
                finally:
                    self._finalize_sent.set()
                return
            if isinstance(item, _Configure):
                try:
                    ws.send(
                        json.dumps({"type": "Configure", "keyterms": item.keyterms})
                    )
                except Exception as exc:
                    self._record_sender_error(ws, exc)
                    return
                continue
            if isinstance(item, (bytes, bytearray)):
                try:
                    # opcode 2 = binary frame (raw PCM16, no container).
                    ws.send(bytes(item), opcode=2)
                except Exception as exc:
                    self._record_sender_error(ws, exc)
                    return

    # -------------------------------------------------------------- receiving
    @staticmethod
    def _is_timeout(exc: BaseException) -> bool:
        return isinstance(exc, TimeoutError) or "Timeout" in type(exc).__name__

    @staticmethod
    def _is_closed(exc: BaseException) -> bool:
        name = type(exc).__name__
        return (
            "ConnectionClosed" in name
            or isinstance(exc, (ConnectionError, BrokenPipeError))
        )

    def _apply_words(self, text: str) -> str:
        with self._words_lock:
            words = self._words
        return apply_corrections(text.strip(), words.terms, words.corrections)

    @staticmethod
    def _send_control(ws, payload: dict) -> None:
        try:
            ws.send(json.dumps(payload))
        except Exception:
            pass

    def _recv_loop(self, ws) -> None:
        deadline: float | None = None
        while not self._abort_requested.is_set():
            if self._finalize_sent.is_set():
                if deadline is None:
                    deadline = time.monotonic() + self._finalize_timeout
                elif time.monotonic() >= deadline:
                    # Deepgram does not always send from_finalize (for example
                    # when no audio was buffered). All earlier finals are
                    # already delivered, so finish cleanly.
                    self._send_control(ws, {"type": "CloseStream"})
                    return
            if self._sender_error is not None:
                self.failed.emit(self._sender_error)
                return
            try:
                raw = ws.recv()
            except Exception as exc:
                if self._abort_requested.is_set():
                    return
                if self._is_timeout(exc):
                    continue
                if self._sender_error is not None:
                    self.failed.emit(self._sender_error)
                elif self._is_closed(exc):
                    self.failed.emit(
                        "The live connection to Deepgram was closed unexpectedly."
                    )
                else:
                    self.failed.emit(stream_exception_message(exc))
                return
            if raw is None or raw == b"":
                continue
            try:
                if isinstance(raw, (bytes, bytearray)):
                    raw = bytes(raw).decode("utf-8", "replace")
                payload = json.loads(raw)
            except Exception:
                continue
            try:
                update = parse_stream_payload(payload)
            except CloudError as exc:
                if not self._abort_requested.is_set():
                    self.failed.emit(str(exc))
                return
            if update is None:
                continue
            text = self._apply_words(update.text)
            if update.from_finalize:
                if text:
                    self.final_line.emit(text)
                else:
                    self.partial_line.emit("")
                self._send_control(ws, {"type": "CloseStream"})
                return
            if update.is_final:
                if text:
                    self.final_line.emit(text)
                else:
                    self.partial_line.emit("")
            elif text:
                self.partial_line.emit(text)


class AIWorker(QThread):
    """Runs one Gemini summary or question request off the UI thread."""

    done = Signal(str, str)       # kind ("summary"/"ask"), text
    failed = Signal(str, str)     # kind, readable key-free message
    cancelled = Signal(str)       # kind

    KINDS = ("summary", "ask")

    def __init__(
        self,
        client,
        kind: str,
        transcript: str,
        question: str = "",
        parent=None,
    ) -> None:
        super().__init__(parent)
        if kind not in self.KINDS:
            raise ValueError(f"Unknown AI request kind: {kind!r}")
        self._client = client
        self._kind = kind
        self._transcript = str(transcript or "")
        self._question = str(question or "")
        self._cancel = threading.Event()

    @property
    def kind(self) -> str:
        return self._kind

    def cancel(self) -> None:
        """Stop the request and close the in-flight HTTP connection."""
        self._cancel.set()
        abort = getattr(self._client, "abort", None)
        if callable(abort):
            try:
                abort()
            except Exception:
                pass

    def run(self) -> None:  # noqa: D102
        try:
            if self._kind == "summary":
                text = self._client.summarize(
                    self._transcript, cancel_event=self._cancel
                )
            else:
                text = self._client.answer(
                    self._transcript,
                    self._question,
                    cancel_event=self._cancel,
                )
        except AICancelled:
            self.cancelled.emit(self._kind)
            return
        except Exception as exc:
            if self._cancel.is_set():
                self.cancelled.emit(self._kind)
            else:
                self.failed.emit(
                    self._kind, str(exc) or "The AI request failed. Try again."
                )
            return
        if self._cancel.is_set():
            self.cancelled.emit(self._kind)
            return
        self.done.emit(self._kind, str(text or ""))


class SecondPassWorker(QThread):
    """Re-transcribes one saved recording with full context (Second Pass)."""

    progress = Signal(int)
    done = Signal(str)
    cancelled = Signal()
    failed = Signal(str)

    def __init__(
        self,
        transcriber: Transcriber,
        audio_path: str | Path,
        words: WordList,
        start_wall: float,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._transcriber = transcriber
        self._audio_path = Path(audio_path)
        self._words = WordList(
            terms=list(words.terms), corrections=dict(words.corrections)
        )
        self._start_wall = float(start_wall)
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()
        # Cloud Second Pass: close the in-flight HTTP request so it unblocks.
        abort = getattr(self._transcriber, "abort", None)
        if callable(abort):
            try:
                abort()
            except Exception:
                pass

    def _on_progress(self, pct: int) -> None:
        try:
            self.progress.emit(int(pct))
        except Exception:
            pass

    def run(self) -> None:  # noqa: D102
        try:
            segments = self._transcriber.transcribe_second_pass(
                self._audio_path,
                self._words,
                cancel_event=self._cancel,
                on_progress=self._on_progress,
            )
        except SecondPassCancelled:
            self.cancelled.emit()
            return
        except Exception as exc:
            if self._cancel.is_set():
                self.cancelled.emit()
            else:
                self.failed.emit(str(exc))
            return
        if self._cancel.is_set():
            self.cancelled.emit()
            return
        text = format_transcript(segments, self._start_wall)
        self.done.emit(text)
