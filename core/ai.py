"""Google Gemini helpers for AI meeting summaries and questions (no Qt).

The API key is only sent in the ``x-goog-api-key`` header. It is never placed
in a URL, log, or error message. Missing keys, bad models, network problems and
Gemini errors are turned into short, readable messages.
"""

from __future__ import annotations

import http.client
import json
import re
import socket
import ssl
import threading
from urllib.parse import quote, urlsplit

# ---------- Settings ----------
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_AI_MODEL = "gemini-3.5-flash-lite"
AI_REQUEST_TIMEOUT = 120.0
AI_MAX_QUESTION_CHARS = 500
AI_MAX_TRANSCRIPT_CHARS = 400_000
AI_SUMMARY_MAX_OUTPUT_TOKENS = 2048
AI_ANSWER_MAX_OUTPUT_TOKENS = 2048
AI_TEMPERATURE = 0.2
# ------------------------------

_MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")

AI_SYSTEM_INSTRUCTION = (
    "You are a careful meeting assistant inside Meeting Transcriber. "
    "Use only the transcript provided by the user; do not use outside knowledge "
    "about the people, company, or project. The transcript comes from speech "
    "recognition, so names and words may be wrong and speaker labels may be "
    "missing or shifted. If the transcript does not contain an answer, say so "
    "clearly instead of guessing. Write plain text for a desktop text box: no "
    "Markdown tables, no code blocks, and no **bold** markers."
)

SUMMARY_INSTRUCTIONS = (
    "Summarize the meeting transcript below for someone who needs a quick, "
    "accurate recap.\n\n"
    "Use these short sections:\n"
    "Overview: 2-3 sentences on what the meeting was about.\n"
    "Key points: 3-6 bullet points, each starting with \"- \".\n"
    "Decisions: bullet points, or \"None noted\".\n"
    "Action items: bullet points with the owner and deadline only when the "
    "transcript states them; otherwise \"None noted\".\n"
    "Open questions: bullet points, or \"None noted\".\n\n"
    "Only include facts that appear in the transcript. Keep the whole summary "
    "under 300 words."
)

ANSWER_INSTRUCTIONS = (
    "Answer the question at the end using only the meeting transcript below. "
    "Answer in 1-3 short paragraphs or a few \"- \" bullet points. If the "
    "transcript does not contain the answer, say \"The transcript does not "
    "say.\" and then add anything related that the transcript does confirm. "
    "Do not guess."
)


class AIError(RuntimeError):
    """An AI problem with a user-readable, key-free message."""


class AICancelled(RuntimeError):
    """Raised when the user cancels an AI request."""


def normalize_model_name(model: str | None) -> str:
    """Return a safe Gemini model name; blank means the default model.

    A copied ``models/`` prefix is accepted and removed. Other values may only
    contain letters, numbers, dots, dashes and underscores so the name is safe
    to put in the request path.
    """
    value = str(model or "").strip()
    if value.startswith("models/"):
        value = value[len("models/") :]
    if not value:
        return DEFAULT_AI_MODEL
    if not _MODEL_RE.match(value):
        raise AIError(
            "The Gemini model name can only contain letters, numbers, dots, "
            "dashes and underscores (for example gemini-3.5-flash-lite)."
        )
    return value


def build_generate_url(
    model: str = DEFAULT_AI_MODEL, *, base_url: str = GEMINI_API_BASE
) -> str:
    """Gemini generateContent URL for ``model`` (never contains the key)."""
    name = normalize_model_name(model)
    return f"{base_url.rstrip('/')}/models/{quote(name, safe='')}:generateContent"


def _require_transcript(transcript: str, *, action: str) -> str:
    text = str(transcript or "").strip()
    if not text:
        if action == "summary":
            raise AIError("There is no transcript text to summarize yet.")
        raise AIError("There is no transcript text to answer questions about yet.")
    if len(text) > AI_MAX_TRANSCRIPT_CHARS:
        raise AIError(
            "This transcript is too long for AI "
            f"(over {AI_MAX_TRANSCRIPT_CHARS:,} characters)."
        )
    return text


def build_summary_prompt(transcript: str) -> str:
    """User message that asks Gemini for a structured meeting summary."""
    text = _require_transcript(transcript, action="summary")
    return f"{SUMMARY_INSTRUCTIONS}\n\nTRANSCRIPT:\n{text}"


def build_answer_prompt(transcript: str, question: str) -> str:
    """User message for a question about the transcript (question last)."""
    text = _require_transcript(transcript, action="answer")
    clean_question = " ".join(str(question or "").split())
    if not clean_question:
        raise AIError("Type a question about the meeting first.")
    if len(clean_question) > AI_MAX_QUESTION_CHARS:
        raise AIError(
            f"Please keep the question under {AI_MAX_QUESTION_CHARS} characters."
        )
    return f"{ANSWER_INSTRUCTIONS}\n\nTRANSCRIPT:\n{text}\n\nQUESTION:\n{clean_question}"


def build_request_body(
    prompt: str,
    *,
    system_instruction: str = AI_SYSTEM_INSTRUCTION,
    max_output_tokens: int = AI_ANSWER_MAX_OUTPUT_TOKENS,
    temperature: float = AI_TEMPERATURE,
) -> dict:
    """JSON body for ``models/{model}:generateContent``."""
    return {
        "systemInstruction": {"parts": [{"text": system_instruction}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": float(temperature),
            "maxOutputTokens": int(max_output_tokens),
        },
    }


def _blocked_reason(reason: object) -> str:
    text = " ".join(str(reason or "").split())
    return text[:80] if text else ""


def parse_generate_response(payload: object) -> str:
    """Extract plain answer text from a Gemini generateContent reply."""
    if not isinstance(payload, dict):
        raise AIError("Google Gemini returned a response that could not be read.")
    error = payload.get("error")
    if isinstance(error, dict):
        detail = str(error.get("message") or "").strip()
        raise AIError(
            "Google Gemini reported an error"
            + (f": {detail[:220]}" if detail else ".")
        )
    if isinstance(error, str) and error.strip():
        raise AIError(f"Google Gemini reported an error: {error.strip()[:220]}")

    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        feedback = payload.get("promptFeedback")
        if isinstance(feedback, dict):
            reason = _blocked_reason(feedback.get("blockReason"))
            if reason and reason.upper() != "BLOCK_REASON_UNSPECIFIED":
                raise AIError(
                    "Google Gemini blocked this request "
                    f"({reason}). Try a different question or transcript."
                )
        raise AIError("Google Gemini returned an empty answer. Try again.")

    texts: list[str] = []
    finish_reason = ""
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        finish_reason = finish_reason or str(candidate.get("finishReason") or "")
        content = candidate.get("content")
        if not isinstance(content, dict):
            continue
        parts = content.get("parts")
        if not isinstance(parts, list):
            continue
        for part in parts:
            if not isinstance(part, dict):
                continue
            # Thinking models may return hidden reasoning parts; never show them.
            if part.get("thought") is True:
                continue
            value = part.get("text")
            if isinstance(value, str) and value.strip():
                texts.append(value.strip())
        if texts:
            break

    text = "\n".join(texts).strip()
    if text:
        return text

    if finish_reason == "MAX_TOKENS":
        raise AIError(
            "Google Gemini ran out of output space before it could finish. "
            "Try again or ask a shorter question."
        )
    if finish_reason in {
        "SAFETY",
        "RECITATION",
        "BLOCKLIST",
        "PROHIBITED_CONTENT",
        "SPII",
        "IMAGE_SAFETY",
    }:
        raise AIError(
            "Google Gemini blocked this answer "
            f"({finish_reason}). Try asking in a different way."
        )
    raise AIError("Google Gemini returned an empty answer. Try again.")


def _response_detail(data: bytes, api_key: str = "") -> str:
    text = data.decode("utf-8", errors="replace").strip()
    try:
        parsed = json.loads(text)
    except Exception:
        parsed = None
    if isinstance(parsed, dict):
        error = parsed.get("error")
        if isinstance(error, dict):
            message = error.get("message")
            if isinstance(message, str) and message.strip():
                text = message
        elif isinstance(error, str) and error.strip():
            text = error
        else:
            for key in ("message", "detail", "description"):
                value = parsed.get(key)
                if isinstance(value, str) and value.strip():
                    text = value
                    break
    text = " ".join(text.split())
    if api_key:
        text = text.replace(api_key, "[hidden]")
    return text[:220]


def http_error_message(
    status: int,
    data: bytes = b"",
    *,
    model: str = "",
    api_key: str = "",
) -> str:
    """Friendly explanation for a Gemini HTTP error (never includes the key)."""
    detail = _response_detail(data, api_key) if data else ""
    lowered = detail.lower()
    if status == 400:
        if "api key" in lowered or "api_key" in lowered:
            return "Google Gemini rejected the API key (400). Check the key in Settings."
        if model and ("model" in lowered or "not found" in lowered):
            base = (
                f"Google Gemini could not use the model “{model}” (400). "
                "Check the model name in Settings."
            )
            return f"{base} ({detail})" if detail else base
        base = "Google Gemini could not process the request (400)"
        return f"{base}: {detail}" if detail else base + "."
    if status == 401:
        return "Google Gemini rejected the API key (401). Check the key in Settings."
    if status == 403:
        return (
            "Google Gemini refused this request (403). Check the key in Settings "
            "and that the Gemini API is enabled for your Google AI Studio project."
        )
    if status == 404:
        if model:
            return (
                f"Google Gemini could not find the model “{model}” (404). "
                "Check the model name in Settings."
            )
        return "Google Gemini could not find that resource (404)."
    if status == 429:
        return (
            "Google Gemini's rate limit or free-tier quota was reached (429). "
            "Wait a minute and try again, or choose a different model in Settings."
        )
    if status >= 500:
        base = f"Google Gemini had a server problem ({status})"
    else:
        base = f"Google Gemini returned an error ({status})"
    return f"{base}: {detail}" if detail else base + "."


def network_error_message(exc: BaseException | None = None) -> str:
    """Friendly network error text without leaking internal details."""
    if isinstance(exc, ssl.SSLError):
        return (
            "Could not make a secure connection to Google Gemini. Check your "
            "internet connection and try again."
        )
    if isinstance(exc, (socket.timeout, TimeoutError)):
        return (
            "Google Gemini took too long to answer. Check your internet "
            "connection and try again."
        )
    return "Could not reach Google Gemini. Check your internet connection and try again."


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
    raise AIError("Google Gemini is only available over HTTP(S).")


class GeminiClient:
    """Small REST client for Gemini summary and Q&A requests.

    The key is kept in memory only for the request header. ``abort`` can be
    called from another thread (Cancel or app shutdown) to unblock a request.
    """

    def __init__(
        self,
        api_key: str,
        *,
        model: str = DEFAULT_AI_MODEL,
        timeout: float = AI_REQUEST_TIMEOUT,
        base_url: str = GEMINI_API_BASE,
        connection_factory=None,
    ) -> None:
        key = (api_key or "").strip()
        if not key:
            raise AIError(
                "No Google Gemini API key is saved. Add one in Settings to use AI."
            )
        if any(ch.isspace() or ord(ch) < 32 for ch in key):
            raise AIError(
                "The Google Gemini API key is not valid. Enter it again in Settings."
            )
        self._api_key = key
        self.model = normalize_model_name(model)
        self.timeout = max(1.0, float(timeout))
        self._base_url = base_url
        self._connect = connection_factory or _open_connection
        self._conn_lock = threading.Lock()
        self._active_conn = None

    def __repr__(self) -> str:  # never show the key
        return f"GeminiClient(model={self.model!r})"

    def generate_url(self) -> str:
        return build_generate_url(self.model, base_url=self._base_url)

    def abort(self) -> None:
        """Close an in-flight request (used when Cancel is pressed)."""
        with self._conn_lock:
            conn = self._active_conn
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    # ----------------------------------------------------------- public API
    def summarize(
        self, transcript: str, *, cancel_event: threading.Event | None = None
    ) -> str:
        """Return a structured plain-text summary of ``transcript``."""
        prompt = build_summary_prompt(transcript)
        return self._generate(
            prompt,
            max_output_tokens=AI_SUMMARY_MAX_OUTPUT_TOKENS,
            cancel_event=cancel_event,
        )

    def answer(
        self,
        transcript: str,
        question: str,
        *,
        cancel_event: threading.Event | None = None,
    ) -> str:
        """Answer ``question`` using only ``transcript``."""
        prompt = build_answer_prompt(transcript, question)
        return self._generate(
            prompt,
            max_output_tokens=AI_ANSWER_MAX_OUTPUT_TOKENS,
            cancel_event=cancel_event,
        )

    # ------------------------------------------------------------- internals
    def _generate(
        self,
        prompt: str,
        *,
        max_output_tokens: int,
        cancel_event: threading.Event | None = None,
    ) -> str:
        if cancel_event is not None and cancel_event.is_set():
            raise AICancelled()
        url = self.generate_url()
        parts = urlsplit(url)
        target = parts.path or "/"
        if parts.query:
            target += "?" + parts.query
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "x-goog-api-key": self._api_key,
            "Connection": "close",
        }
        body = json.dumps(
            build_request_body(prompt, max_output_tokens=max_output_tokens),
            ensure_ascii=False,
        ).encode("utf-8")

        conn = None
        status = 0
        data = b""
        try:
            conn = self._connect(url, self.timeout)
            with self._conn_lock:
                self._active_conn = conn
            if cancel_event is not None and cancel_event.is_set():
                raise AICancelled()
            conn.request("POST", target, body=body, headers=headers)
            response = conn.getresponse()
            status = int(getattr(response, "status", 0) or 0)
            chunks: list[bytes] = []
            while True:
                chunk = response.read(65536)
                if not chunk:
                    break
                chunks.append(chunk)
                if cancel_event is not None and cancel_event.is_set():
                    raise AICancelled()
            data = b"".join(chunks)
        except AICancelled:
            raise
        except AIError:
            raise
        except Exception as exc:
            if cancel_event is not None and cancel_event.is_set():
                raise AICancelled() from exc
            raise AIError(network_error_message(exc)) from exc
        finally:
            with self._conn_lock:
                self._active_conn = None
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

        if cancel_event is not None and cancel_event.is_set():
            raise AICancelled()
        if status < 200 or status >= 300:
            raise AIError(
                http_error_message(
                    status, data, model=self.model, api_key=self._api_key
                )
            )
        try:
            payload = json.loads(data.decode("utf-8"))
        except Exception as exc:
            raise AIError(
                "Google Gemini returned a response that could not be read."
            ) from exc
        return parse_generate_response(payload)
