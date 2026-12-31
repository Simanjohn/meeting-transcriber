"""Deepgram cloud speech-to-text helpers (Nova-3 live stream + Second Pass).

This module has no Qt dependencies. It builds Deepgram requests, converts
microphone chunks to raw PCM, parses Deepgram replies, and implements the
pre-recorded (Second Pass) HTTP call with speaker labels. The API key is only
sent in the ``Authorization`` header and is never placed in URLs or messages.
"""

from __future__ import annotations

import http.client
import json
import socket
import ssl
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable
from urllib.parse import urlencode, urlsplit

import numpy as np

from .transcriber import SecondPassCancelled, TranscriptSegment
from .words import WordList, apply_corrections

# ---------- Settings ----------
DEEPGRAM_STREAM_URL = "wss://api.deepgram.com/v1/listen"
DEEPGRAM_REST_URL = "https://api.deepgram.com/v1/listen"
CLOUD_MODEL = "nova-3"
CLOUD_LANGUAGE = "en"
CLOUD_SAMPLE_RATE = 16000
CLOUD_ENCODING = "linear16"
CLOUD_MAX_KEYTERMS = 100
# ------------------------------

_AUDIO_TYPES = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".mp4": "audio/mp4",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".webm": "audio/webm",
}


class CloudError(RuntimeError):
    """A cloud transcription problem with a user-readable, key-free message."""


@dataclass(frozen=True)
class StreamUpdate:
    """One Deepgram live-stream ``Results`` message."""

    text: str
    is_final: bool = False
    speech_final: bool = False
    from_finalize: bool = False


def auth_headers(api_key: str, content_type: str | None = None) -> dict[str, str]:
    """Headers for Deepgram. The key goes only in Authorization."""
    headers = {"Authorization": f"Token {api_key}"}
    if content_type:
        headers["Content-Type"] = content_type
    return headers


def keyterms_from_words(words: WordList | None) -> list[str]:
    """Approved names/terms as plain Deepgram keyterms (no weights)."""
    if words is None:
        return []
    result: list[str] = []
    seen: set[str] = set()
    for raw in words.terms:
        term = " ".join(str(raw).split())
        if not term:
            continue
        lower = term.lower()
        if lower in seen:
            continue
        seen.add(lower)
        result.append(term)
        if len(result) >= CLOUD_MAX_KEYTERMS:
            break
    return result


def _query_url(
    base_url: str,
    defaults: tuple[tuple[str, str], ...],
    words: WordList | None,
) -> str:
    params = list(defaults)
    for term in keyterms_from_words(words):
        params.append(("keyterm", term))
    return f"{base_url}?{urlencode(params)}"


def build_stream_url(
    words: WordList | None = None, *, base_url: str = DEEPGRAM_STREAM_URL
) -> str:
    """Deepgram WebSocket URL for 16 kHz mono linear16 live captions."""
    defaults = (
        ("model", CLOUD_MODEL),
        ("language", CLOUD_LANGUAGE),
        ("encoding", CLOUD_ENCODING),
        ("sample_rate", str(CLOUD_SAMPLE_RATE)),
        ("channels", "1"),
        ("interim_results", "true"),
        ("smart_format", "true"),
        ("punctuate", "true"),
        ("endpointing", "300"),
        ("utterance_end_ms", "1000"),
        ("vad_events", "true"),
        ("redact_usage", "true"),
    )
    return _query_url(base_url, defaults, words)


def build_rest_url(
    words: WordList | None = None, *, base_url: str = DEEPGRAM_REST_URL
) -> str:
    """Deepgram pre-recorded URL: smart formatting + speaker diarization."""
    defaults = (
        ("model", CLOUD_MODEL),
        ("language", CLOUD_LANGUAGE),
        ("smart_format", "true"),
        ("punctuate", "true"),
        ("diarize_model", "latest"),
        ("utterances", "true"),
        ("redact_usage", "true"),
    )
    return _query_url(base_url, defaults, words)


def float32_to_pcm16(audio: np.ndarray) -> bytes:
    """Convert 16 kHz mono float32 samples in [-1, 1] to little-endian PCM16."""
    if audio is None or len(audio) == 0:
        return b""
    samples = np.asarray(audio, dtype=np.float32).reshape(-1)
    samples = np.clip(samples, -1.0, 1.0)
    return (samples * 32767.0).astype("<i2").tobytes()


def parse_stream_payload(payload: object) -> StreamUpdate | None:
    """Parse one Deepgram WebSocket JSON message.

    Returns ``None`` for non-transcript events (metadata, keep-alive, speech
    started, utterance end). Raises ``CloudError`` for server error messages.
    """
    if not isinstance(payload, dict):
        return None
    kind = str(payload.get("type") or "")
    if kind == "Error":
        detail = str(
            payload.get("description")
            or payload.get("message")
            or "Deepgram reported a stream error."
        ).strip()
        raise CloudError(detail)
    if kind == "ConfigureFailure":
        # A rejected mid-stream update (for example a new keyterm list) must
        # not stop live captions that are already working.
        return None
    if kind and kind not in ("Results",):
        return None
    channel = payload.get("channel")
    if not isinstance(channel, dict):
        if not kind:
            return None
        channel = {}
    alternatives = channel.get("alternatives")
    transcript = ""
    if isinstance(alternatives, list) and alternatives:
        first = alternatives[0]
        if isinstance(first, dict):
            transcript = str(first.get("transcript") or "").strip()
    return StreamUpdate(
        text=transcript,
        is_final=bool(payload.get("is_final")),
        speech_final=bool(payload.get("speech_final")),
        from_finalize=bool(payload.get("from_finalize")),
    )


def _speaker_number(value: object) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def parse_second_pass_payload(payload: object) -> list[TranscriptSegment]:
    """Turn a Deepgram pre-recorded response into transcript segments."""
    if not isinstance(payload, dict):
        raise CloudError("Deepgram returned a response that could not be read.")
    if "err_code" in payload or "err_msg" in payload:
        detail = str(
            payload.get("err_msg") or payload.get("err_code") or ""
        ).strip()
        raise CloudError(detail or "Deepgram could not transcribe this recording.")
    results = payload.get("results")
    if not isinstance(results, dict):
        raise CloudError("Deepgram returned a response without transcript results.")

    segments: list[TranscriptSegment] = []

    utterances = results.get("utterances")
    if isinstance(utterances, list) and utterances:
        for item in utterances:
            if not isinstance(item, dict):
                continue
            text = str(item.get("transcript") or "").strip()
            if not text:
                continue
            try:
                start = float(item.get("start") or 0.0)
            except (TypeError, ValueError):
                start = 0.0
            try:
                end = float(item.get("end") or start)
            except (TypeError, ValueError):
                end = start
            if end < start:
                end = start
            segments.append(
                TranscriptSegment(
                    start=start,
                    end=end,
                    text=text,
                    speaker=_speaker_number(item.get("speaker")),
                )
            )
        if segments:
            return segments

    # Fallback: group the word list by speaker when utterances are missing.
    channels = results.get("channels")
    alternative: dict = {}
    if isinstance(channels, list) and channels and isinstance(channels[0], dict):
        alternatives = channels[0].get("alternatives")
        if isinstance(alternatives, list) and alternatives:
            if isinstance(alternatives[0], dict):
                alternative = alternatives[0]
    words = alternative.get("words")
    if isinstance(words, list) and words:
        current_speaker: int | None = None
        current: list[str] = []
        start = 0.0
        end = 0.0

        def flush() -> None:
            nonlocal current, start, end
            if not current:
                return
            segments.append(
                TranscriptSegment(
                    start=start,
                    end=end,
                    text=" ".join(current).strip(),
                    speaker=current_speaker,
                )
            )
            current = []

        for raw in words:
            if not isinstance(raw, dict):
                continue
            token = str(raw.get("punctuated_word") or raw.get("word") or "").strip()
            if not token:
                continue
            speaker = _speaker_number(raw.get("speaker"))
            if current and speaker != current_speaker:
                flush()
            if not current:
                current_speaker = speaker
                try:
                    start = float(raw.get("start") or 0.0)
                except (TypeError, ValueError):
                    start = 0.0
            try:
                token_end = float(raw.get("end") or start)
            except (TypeError, ValueError):
                token_end = start
            end = max(end if current else start, token_end)
            current.append(token)
        flush()
        if segments:
            return segments

    transcript = str(alternative.get("transcript") or "").strip()
    if transcript:
        metadata = payload.get("metadata")
        duration = 0.0
        if isinstance(metadata, dict):
            try:
                duration = float(metadata.get("duration") or 0.0)
            except (TypeError, ValueError):
                duration = 0.0
        segments.append(
            TranscriptSegment(start=0.0, end=duration, text=transcript, speaker=None)
        )
    return segments


def _response_detail(data: bytes) -> str:
    text = data.decode("utf-8", errors="replace").strip()
    try:
        parsed = json.loads(text)
    except Exception:
        parsed = None
    if isinstance(parsed, dict):
        for key in ("err_msg", "message", "error", "detail", "description"):
            value = parsed.get(key)
            if isinstance(value, str) and value.strip():
                text = value
                break
            if isinstance(value, dict):
                for inner in ("message", "err_msg", "description"):
                    inner_value = value.get(inner)
                    if isinstance(inner_value, str) and inner_value.strip():
                        text = inner_value
                        break
                if text != data.decode("utf-8", errors="replace").strip():
                    break
    return " ".join(str(text).split())[:220]


def http_error_message(status: int, data: bytes = b"") -> str:
    """Friendly explanation for a Deepgram HTTP error (never includes a key)."""
    detail = _response_detail(data) if data else ""
    if status == 400:
        base = "Deepgram could not process the request (400)"
    elif status == 401:
        return "Deepgram rejected the API key (401). Check the key in Settings."
    elif status == 402:
        return "Deepgram says there is no credit left on this account (402)."
    elif status == 403:
        return (
            "Deepgram refused this request (403). Check that your API key is "
            "active and has speech-to-text access."
        )
    elif status == 404:
        base = "Deepgram could not find that resource (404)"
    elif status == 429:
        return "Deepgram's rate limit was reached (429). Wait a moment and try again."
    elif status >= 500:
        base = f"Deepgram had a server problem ({status})"
    else:
        base = f"Deepgram returned an error ({status})"
    return f"{base}: {detail}" if detail else base + "."


def network_error_message(exc: BaseException | None = None) -> str:
    """Friendly network error text without leaking internal details."""
    if isinstance(exc, ssl.SSLError):
        return (
            "Could not make a secure connection to Deepgram. Check your internet "
            "connection and try again."
        )
    if isinstance(exc, (socket.timeout, TimeoutError)):
        return (
            "Deepgram took too long to answer. Check your internet connection and "
            "try again."
        )
    return (
        "Could not reach Deepgram. Check your internet connection and try again."
    )


def stream_connect_error(exc: BaseException) -> str:
    """Friendly message for a failed live-stream connection (key-free)."""
    status = getattr(exc, "status_code", None)
    if isinstance(status, int) and status > 0:
        return http_error_message(status)
    name = type(exc).__name__
    if "Timeout" in name or isinstance(exc, (socket.timeout, TimeoutError)):
        return network_error_message(TimeoutError())
    if isinstance(exc, (OSError, ssl.SSLError)):
        return network_error_message(exc)
    return (
        "Could not connect to Deepgram for live captions. Check your internet "
        "connection and try again."
    )


def stream_exception_message(exc: BaseException) -> str:
    """Friendly message for a live-stream failure after connecting."""
    name = type(exc).__name__
    if "ConnectionClosed" in name or isinstance(
        exc, (ConnectionError, BrokenPipeError)
    ):
        return "The live connection to Deepgram was closed unexpectedly."
    if "Timeout" in name or isinstance(exc, (socket.timeout, TimeoutError)):
        return network_error_message(TimeoutError())
    if isinstance(exc, (OSError, ssl.SSLError)):
        return network_error_message(exc)
    return "The live connection to Deepgram was interrupted."


def open_stream(api_key: str, url: str, *, timeout: float = 10.0):
    """Open the Deepgram WebSocket with the API key only in the header."""
    try:
        import websocket
    except Exception as exc:  # pragma: no cover - installed in the app venv
        raise CloudError(
            "Live Cloud captions need the websocket-client package. Install it "
            "with: pip install websocket-client"
        ) from exc
    try:
        ws = websocket.create_connection(
            url,
            header=[f"Authorization: Token {api_key}"],
            timeout=timeout,
            enable_multithread=True,
        )
    except Exception as exc:
        raise CloudError(stream_connect_error(exc)) from exc
    try:
        # Short receive timeout so the reader can poll Stop/Abort requests.
        ws.settimeout(0.25)
    except Exception:
        pass
    return ws


def close_stream_quietly(ws) -> None:
    if ws is None:
        return
    try:
        ws.close()
    except Exception:
        pass


def _open_connection(url: str, timeout: float):
    """Open an HTTP(S) connection for ``url`` (separate for easy testing)."""
    parts = urlsplit(url)
    if parts.scheme == "https":
        return http.client.HTTPSConnection(
            parts.hostname,
            parts.port or 443,
            timeout=timeout,
            context=ssl.create_default_context(),
        )
    if parts.scheme == "http":
        return http.client.HTTPConnection(
            parts.hostname, parts.port or 80, timeout=timeout
        )
    raise CloudError("Deepgram is only available over HTTP(S).")


class DeepgramClient:
    """Second Pass and request helpers for Deepgram's pre-recorded API.

    The class implements the same ``transcribe_second_pass`` signature as the
    local ``Transcriber`` so ``SecondPassWorker`` can use either one.
    """

    def __init__(
        self,
        api_key: str,
        *,
        timeout: float = 300.0,
        model: str = CLOUD_MODEL,
    ) -> None:
        key = (api_key or "").strip()
        if not key:
            raise CloudError("No Deepgram API key is saved. Add one in Settings.")
        self._api_key = key
        self.timeout = float(timeout)
        self.model = model
        self._conn_lock = threading.Lock()
        self._active_conn = None

    def __repr__(self) -> str:  # never show the key
        return f"DeepgramClient(model={self.model!r})"

    def rest_url(self, words: WordList | None = None) -> str:
        return build_rest_url(words)

    def abort(self) -> None:
        """Close an in-flight request (used when Cancel is pressed)."""
        with self._conn_lock:
            conn = self._active_conn
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def transcribe_second_pass(
        self,
        audio_path: str | Path,
        words: WordList | None = None,
        *,
        cancel_event: threading.Event | None = None,
        on_progress: Callable[[int], None] | None = None,
    ) -> list[TranscriptSegment]:
        """Transcribe a whole recording with Deepgram (speaker labels)."""
        path = Path(audio_path)
        if not path.exists():
            raise FileNotFoundError(f"Recording not found: {path}")
        if cancel_event is not None and cancel_event.is_set():
            raise SecondPassCancelled()

        def progress(value: int) -> None:
            if on_progress is not None:
                try:
                    on_progress(int(value))
                except Exception:
                    pass

        words = words or WordList()
        terms = list(words.terms)
        corrections = dict(words.corrections)
        progress(3)
        try:
            audio_bytes = path.read_bytes()
        except OSError as exc:
            raise CloudError(f"Could not read the recording: {exc}") from exc
        if not audio_bytes:
            raise ValueError(f"The recording “{path.name}” contains no audio.")
        if cancel_event is not None and cancel_event.is_set():
            raise SecondPassCancelled()
        progress(10)

        url = self.rest_url(words)
        parts = urlsplit(url)
        target = parts.path or "/"
        if parts.query:
            target += "?" + parts.query
        content_type = _AUDIO_TYPES.get(path.suffix.lower(), "application/octet-stream")
        headers = auth_headers(self._api_key, content_type)
        headers["Accept"] = "application/json"
        headers["Connection"] = "close"

        conn = None
        status = 0
        data = b""
        try:
            conn = _open_connection(url, self.timeout)
            with self._conn_lock:
                self._active_conn = conn
            if cancel_event is not None and cancel_event.is_set():
                raise SecondPassCancelled()
            conn.request("POST", target, body=audio_bytes, headers=headers)
            progress(25)
            response = conn.getresponse()
            status = int(getattr(response, "status", 0) or 0)
            progress(60)
            chunks: list[bytes] = []
            while True:
                chunk = response.read(65536)
                if not chunk:
                    break
                chunks.append(chunk)
                if cancel_event is not None and cancel_event.is_set():
                    raise SecondPassCancelled()
            data = b"".join(chunks)
            progress(95)
        except SecondPassCancelled:
            raise
        except CloudError:
            raise
        except Exception as exc:
            if cancel_event is not None and cancel_event.is_set():
                raise SecondPassCancelled() from exc
            raise CloudError(network_error_message(exc)) from exc
        finally:
            with self._conn_lock:
                self._active_conn = None
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

        if cancel_event is not None and cancel_event.is_set():
            raise SecondPassCancelled()
        if status < 200 or status >= 300:
            raise CloudError(http_error_message(status, data))
        try:
            payload = json.loads(data.decode("utf-8"))
        except Exception as exc:
            raise CloudError(
                "Deepgram returned a response that could not be read."
            ) from exc

        segments = parse_second_pass_payload(payload)
        result: list[TranscriptSegment] = []
        for segment in segments:
            text = apply_corrections(segment.text.strip(), terms, corrections)
            if text:
                result.append(
                    TranscriptSegment(
                        start=segment.start,
                        end=segment.end,
                        text=text,
                        speaker=segment.speaker,
                    )
                )
        progress(100)
        return result
