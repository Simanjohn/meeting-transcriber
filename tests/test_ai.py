"""Tests for AI summary and Q&A (Google Gemini) with fake replies.

Nothing here contacts Google. Requests are checked against fake HTTP
connections and a local loopback server only.
"""

from __future__ import annotations

import json
import os
import socket
import ssl
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

APP_ROOT = Path(__file__).resolve().parents[1]
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from core import ai, history, paths as core_paths, secrets  # noqa: E402
from core.ai import (  # noqa: E402
    AI_MAX_QUESTION_CHARS,
    AI_MAX_TRANSCRIPT_CHARS,
    DEFAULT_AI_MODEL,
    AICancelled,
    AIError,
    GeminiClient,
    build_answer_prompt,
    build_generate_url,
    build_request_body,
    build_summary_prompt,
    http_error_message,
    network_error_message,
    normalize_model_name,
    parse_generate_response,
)
from core.secrets import SecretStoreError  # noqa: E402
from core.settings import (  # noqa: E402
    MODE_CLOUD,
    MODE_OFFLINE,
    THEME_DARK,
    THEME_LIGHT,
    AppSettings,
)

try:
    from PySide6.QtCore import QThread, Signal  # noqa: E402
    from PySide6.QtWidgets import QApplication, QDialog, QLineEdit  # noqa: E402

    from ui import dialogs as ui_dialogs  # noqa: E402
    from ui import main_window as ui_main_window  # noqa: E402
    from ui.main_window import STATE_LISTENING, STATE_READY, MainWindow  # noqa: E402
    from ui.workers import AIWorker  # noqa: E402

    HAVE_QT = True
except Exception:  # pragma: no cover - system Python without PySide6
    HAVE_QT = False


KEY = "AIzaSyTEST_KEY_NOT_REAL_1234567890"
DG_KEY = "dg_test_key_NOT_REAL_1234567890"
MODEL = DEFAULT_AI_MODEL


def _make_paths(base: Path) -> core_paths.AppPaths:
    docs = base / "docs"
    appdata = base / "appdata"
    return core_paths.AppPaths(
        documents_root=docs,
        transcripts_dir=docs / "Transcripts",
        recordings_dir=docs / "Recordings",
        wordlist_file=docs / "wordlist.json",
        appdata_root=appdata,
        settings_file=appdata / "settings.ini",
        history_db=appdata / "meetings.db",
    ).ensure()


def _ok_payload(text: str) -> dict:
    return {
        "candidates": [
            {
                "content": {"role": "model", "parts": [{"text": text}]},
                "finishReason": "STOP",
            }
        ]
    }


# ======================================================================
# Pure helpers: model names, prompts, parsing, errors
# ======================================================================
class GeminiHelperTests(unittest.TestCase):
    def test_model_name_defaults_prefix_and_validation(self):
        self.assertEqual(DEFAULT_AI_MODEL, "gemini-3.5-flash-lite")
        self.assertEqual(normalize_model_name(""), DEFAULT_AI_MODEL)
        self.assertEqual(normalize_model_name(None), DEFAULT_AI_MODEL)
        self.assertEqual(normalize_model_name("  gemini-3.1-flash-lite "), "gemini-3.1-flash-lite")
        self.assertEqual(normalize_model_name("models/gemini-3.5-flash-lite"), DEFAULT_AI_MODEL)
        for bad in ("bad model", "../other", "gemini/flash", "x" * 81, "a?b=c", "-leading"):
            with self.subTest(bad=bad):
                with self.assertRaises(AIError) as caught:
                    normalize_model_name(bad)
                self.assertIn("model name", str(caught.exception))

    def test_generate_url_is_safe_and_never_has_a_key(self):
        url = build_generate_url("gemini-3.1-flash-lite")
        self.assertEqual(
            url,
            "https://generativelanguage.googleapis.com/v1beta/models/"
            "gemini-3.1-flash-lite:generateContent",
        )
        self.assertNotIn("key=", url)
        self.assertTrue(
            build_generate_url("", base_url="https://example.test/v1beta/").endswith(
                f"/models/{MODEL}:generateContent"
            )
        )

    def test_summary_prompt_sections_and_limits(self):
        prompt = build_summary_prompt("Alice: We decided to ship on Friday.")
        for piece in (
            "Overview:",
            "Key points:",
            "Decisions:",
            "Action items:",
            "Open questions:",
            "TRANSCRIPT:",
            "Alice: We decided to ship on Friday.",
        ):
            self.assertIn(piece, prompt)
        with self.assertRaises(AIError) as caught:
            build_summary_prompt("   ")
        self.assertIn("no transcript text to summarize", str(caught.exception).lower())
        with self.assertRaises(AIError) as caught:
            build_summary_prompt("x" * (AI_MAX_TRANSCRIPT_CHARS + 1))
        self.assertIn("too long", str(caught.exception))

    def test_answer_prompt_has_question_last_and_validates_it(self):
        prompt = build_answer_prompt("Alice: The launch is Friday.", "When is the launch?")
        self.assertIn("TRANSCRIPT:\nAlice: The launch is Friday.", prompt)
        self.assertIn("QUESTION:\nWhen is the launch?", prompt)
        self.assertLess(prompt.index("TRANSCRIPT:"), prompt.index("QUESTION:"))
        for blank in ("", "   ", None):
            with self.subTest(blank=blank):
                with self.assertRaises(AIError) as caught:
                    build_answer_prompt("some transcript", blank)
                self.assertIn("Type a question", str(caught.exception))
        with self.assertRaises(AIError) as caught:
            build_answer_prompt("some transcript", "q" * (AI_MAX_QUESTION_CHARS + 1))
        self.assertIn("under", str(caught.exception))
        with self.assertRaises(AIError) as caught:
            build_answer_prompt("  ", "What happened?")
        self.assertIn("no transcript text", str(caught.exception).lower())

    def test_request_body_shape(self):
        body = build_request_body("hello", max_output_tokens=321, temperature=0.1)
        self.assertEqual(body["contents"], [{"role": "user", "parts": [{"text": "hello"}]}])
        self.assertIn("systemInstruction", body)
        self.assertIn("Use only the transcript", body["systemInstruction"]["parts"][0]["text"])
        self.assertEqual(body["generationConfig"]["maxOutputTokens"], 321)
        self.assertEqual(body["generationConfig"]["temperature"], 0.1)

    def test_parse_response_joins_text_and_skips_thoughts(self):
        payload = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"text": "hidden reasoning", "thought": True},
                            {"text": "Overview: We met."},
                            {"text": "Key points:\n- One"},
                        ]
                    },
                    "finishReason": "STOP",
                }
            ]
        }
        self.assertEqual(
            parse_generate_response(payload),
            "Overview: We met.\nKey points:\n- One",
        )

    def test_parse_response_blocked_empty_and_error_shapes(self):
        with self.assertRaises(AIError) as caught:
            parse_generate_response(
                {"promptFeedback": {"blockReason": "SAFETY"}}
            )
        self.assertIn("blocked", str(caught.exception).lower())
        with self.assertRaises(AIError) as caught:
            parse_generate_response({"candidates": [{"finishReason": "MAX_TOKENS"}]})
        self.assertIn("ran out of output space", str(caught.exception))
        with self.assertRaises(AIError) as caught:
            parse_generate_response(
                {"candidates": [{"content": {"parts": [{"text": " "}]}, "finishReason": "RECITATION"}]}
            )
        self.assertIn("RECITATION", str(caught.exception))
        with self.assertRaises(AIError) as caught:
            parse_generate_response({"candidates": []})
        self.assertIn("empty answer", str(caught.exception))
        with self.assertRaises(AIError) as caught:
            parse_generate_response({"error": {"message": "quota exhausted"}})
        self.assertIn("quota exhausted", str(caught.exception))
        with self.assertRaises(AIError):
            parse_generate_response("not a dict")

    def test_http_error_messages_are_friendly_and_key_free(self):
        self.assertIn("API key", http_error_message(401))
        self.assertIn("Settings", http_error_message(401))
        self.assertIn("API key", http_error_message(400, b'{"error":{"message":"API key not valid"}}'))
        self.assertIn("403", http_error_message(403))
        self.assertIn("rate limit", http_error_message(429))
        self.assertIn("server problem", http_error_message(503))
        self.assertIn("quota", http_error_message(429))
        self.assertIn("bad thing", http_error_message(400, b'{"error":{"message":"bad thing"}}'))
        model_msg = http_error_message(404, b"{}", model="gemini-old")
        self.assertIn("gemini-old", model_msg)
        self.assertIn("Settings", model_msg)
        model_400 = http_error_message(
            400, b'{"error":{"message":"models/gemini-old is not found"}}', model="gemini-old"
        )
        self.assertIn("could not use the model", model_400)
        for status in (400, 401, 403, 404, 429, 500):
            message = http_error_message(
                status,
                json.dumps({"error": {"message": f"bad key {KEY}"}}).encode(),
                api_key=KEY,
            )
            self.assertNotIn(KEY, message)
            if status in (400, 500):
                self.assertIn("[hidden]", message)

    def test_network_error_messages(self):
        self.assertIn("secure connection", network_error_message(ssl.SSLError("x")))
        self.assertIn("too long", network_error_message(socket.timeout("x")))
        self.assertIn("Could not reach Google Gemini", network_error_message(OSError("x")))


# ======================================================================
# GeminiClient with fake HTTP connections and a local loopback server
# ======================================================================
class GeminiClientTests(unittest.TestCase):
    def _run(self, call, *, payload=None, status=200, raw=None, model=MODEL, before=None, on_read=None):
        captured = {}
        body_bytes = raw if raw is not None else json.dumps(payload if payload is not None else _ok_payload("answer")).encode()

        class FakeResponse:
            def __init__(self):
                self._chunks = [body_bytes]

            def read(self, _n=-1):
                if on_read is not None:
                    on_read()
                return self._chunks.pop(0) if self._chunks else b""

            @property
            def status(self):
                return status

        class FakeConn:
            def __init__(self):
                self.closed = False

            def request(self, method, target, body=None, headers=None):
                captured["method"] = method
                captured["target"] = target
                captured["body"] = body
                captured["headers"] = headers

            def getresponse(self):
                return FakeResponse()

            def close(self):
                self.closed = True

        conn = FakeConn()

        def opener(url, timeout):
            captured["url"] = url
            captured["timeout"] = timeout
            if isinstance(opener_exc, BaseException):
                raise opener_exc
            return conn

        opener_exc = None
        client = GeminiClient(KEY, model=model, timeout=45.0, connection_factory=opener)
        if before is not None:
            before(client)
        try:
            result = call(client)
        except BaseException as exc:
            if isinstance(exc, Exception):
                result = exc
            else:
                raise
        return result, captured, conn, client

    def test_summary_sends_key_only_in_header_and_prompt_in_body(self):
        result, captured, conn, client = self._run(
            lambda c: c.summarize("Alice: Ship it Friday."),
            payload=_ok_payload("Overview: Shipping Friday."),
        )
        self.assertEqual(result, "Overview: Shipping Friday.")
        url = captured["url"]
        self.assertTrue(url.startswith("https://generativelanguage.googleapis.com/v1beta/models/"))
        self.assertTrue(url.endswith(f"/{MODEL}:generateContent"))
        self.assertNotIn(KEY, url)
        self.assertEqual(captured["method"], "POST")
        self.assertEqual(
            captured["target"],
            f"/v1beta/models/{MODEL}:generateContent",
        )
        headers = captured["headers"]
        self.assertEqual(headers["x-goog-api-key"], KEY)
        self.assertNotIn("Authorization", headers)
        self.assertEqual(headers["Content-Type"], "application/json")
        self.assertEqual(headers["Connection"], "close")
        self.assertNotIn(KEY, captured["body"].decode("utf-8"))
        sent = json.loads(captured["body"].decode("utf-8"))
        self.assertIn("Alice: Ship it Friday.", sent["contents"][0]["parts"][0]["text"])
        self.assertIn("Summarize", sent["contents"][0]["parts"][0]["text"])
        self.assertEqual(captured["timeout"], 45.0)
        self.assertTrue(conn.closed)
        self.assertEqual(client._active_conn, None)
        self.assertNotIn(KEY, repr(client))

    def test_question_request_and_custom_model(self):
        result, captured, conn, client = self._run(
            lambda c: c.answer("Alice: Launch is Friday.", "When is launch?"),
            payload=_ok_payload("Friday."),
            model="gemini-3.1-flash-lite",
        )
        self.assertEqual(result, "Friday.")
        self.assertIn("/models/gemini-3.1-flash-lite:generateContent", captured["url"])
        sent = json.loads(captured["body"].decode("utf-8"))
        prompt = sent["contents"][0]["parts"][0]["text"]
        self.assertIn("QUESTION:\nWhen is launch?", prompt)
        self.assertEqual(captured["headers"]["x-goog-api-key"], KEY)
        self.assertTrue(conn.closed)

    def test_http_errors_become_readable_key_free_errors(self):
        cases = {
            400: "400",
            401: "API key",
            403: "403",
            404: "model",
            429: "rate limit",
            500: "server problem",
        }
        for status, expected in cases.items():
            with self.subTest(status=status):
                body = json.dumps({"error": {"message": f"detail for {KEY}"}}).encode()
                result, captured, conn, _client = self._run(
                    lambda c: c.summarize("hello"), status=status, raw=body
                )
                self.assertIsInstance(result, AIError)
                message = str(result)
                self.assertIn(expected, message)
                self.assertNotIn(KEY, message)
                self.assertTrue(conn.closed)

    def test_network_failure_is_explained(self):
        result, captured, conn, _client = self._run(
            lambda c: c.summarize("hello"), before=None
        )
        # Re-run with an opener that raises, using the same helper pattern.
        captured.clear()

        def opener(url, timeout):
            raise OSError("offline")

        client = GeminiClient(KEY, connection_factory=opener)
        with self.assertRaises(AIError) as caught:
            client.summarize("hello")
        self.assertIn("Could not reach Google Gemini", str(caught.exception))
        self.assertNotIn(KEY, str(caught.exception))

    def test_cancel_before_start_and_during_read(self):
        client = GeminiClient(KEY, connection_factory=lambda url, timeout: None)
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(AICancelled):
            client.summarize("hello", cancel_event=cancel)

        cancel = threading.Event()
        result, captured, conn, _client = self._run(
            lambda c: c.summarize("hello", cancel_event=cancel),
            on_read=cancel.set,
        )
        self.assertIsInstance(result, AICancelled)
        self.assertTrue(conn.closed)

    def test_invalid_responses_and_bad_key(self):
        result, _captured, _conn, _client = self._run(
            lambda c: c.summarize("hello"), raw=b"not json"
        )
        self.assertIsInstance(result, AIError)
        self.assertIn("could not be read", str(result))
        result, _captured, _conn, _client = self._run(
            lambda c: c.summarize("hello"), payload={"candidates": []}
        )
        self.assertIsInstance(result, AIError)
        with self.assertRaises(AIError):
            GeminiClient("   ")
        with self.assertRaises(AIError):
            GeminiClient("key with spaces")
        with self.assertRaises(AIError):
            GeminiClient(KEY, model="bad model name")

    def test_abort_closes_active_connection(self):
        client = GeminiClient(KEY)

        class Conn:
            closed = False

            def close(self):
                self.closed = True

        conn = Conn()
        client._active_conn = conn
        client.abort()
        self.assertTrue(conn.closed)
        client._active_conn = None

    def test_real_local_http_round_trip(self):
        captured = {}

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802 (http.server name)
                length = int(self.headers.get("Content-Length", "0"))
                captured["path"] = self.path
                captured["key"] = self.headers.get("x-goog-api-key")
                captured["authorization"] = self.headers.get("Authorization")
                captured["body"] = self.rfile.read(length)
                payload = json.dumps(_ok_payload("Overview: local reply.")).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *_args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = GeminiClient(
                KEY,
                model="gemini-3.5-flash-lite",
                timeout=10.0,
                base_url=f"http://127.0.0.1:{port}/v1beta",
            )
            result = client.summarize("Alice: local test transcript.")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3.0)
        self.assertEqual(result, "Overview: local reply.")
        self.assertEqual(
            captured["path"],
            "/v1beta/models/gemini-3.5-flash-lite:generateContent",
        )
        self.assertEqual(captured["key"], KEY)
        self.assertIsNone(captured["authorization"])
        self.assertNotIn(KEY.encode(), captured["body"])
        self.assertIn(b"Alice: local test transcript.", captured["body"])


# ======================================================================
# Encrypted AI key storage and settings persistence
# ======================================================================
class AIKeyStoreTests(unittest.TestCase):
    def test_ai_key_file_is_gemini_key_inside_appdata(self):
        with tempfile.TemporaryDirectory() as td:
            paths = _make_paths(Path(td))
            self.assertEqual(paths.ai_key_file, paths.appdata_root / "gemini.key")
            self.assertEqual(paths.api_key_file, paths.appdata_root / "deepgram.key")

    @unittest.skipUnless(os.name == "nt", "DPAPI is Windows-only")
    def test_ai_key_round_trip_is_encrypted_and_separate_from_deepgram(self):
        with tempfile.TemporaryDirectory() as td:
            paths = _make_paths(Path(td))
            secrets.save_ai_key(paths.ai_key_file, "  " + KEY + "  ")
            raw = paths.ai_key_file.read_bytes()
            self.assertTrue(raw.startswith(b"MTAI1\n"))
            self.assertNotIn(KEY.encode("utf-8"), raw)
            self.assertEqual(secrets.load_ai_key(paths.ai_key_file), KEY)
            self.assertTrue(secrets.has_ai_key(paths.ai_key_file))
            # The Deepgram key file is independent.
            self.assertEqual(secrets.load_api_key(paths.api_key_file), "")
            self.assertEqual(secrets.load_ai_key(paths.api_key_file), "")
            secrets.save_api_key(paths.api_key_file, DG_KEY)
            self.assertEqual(secrets.load_api_key(paths.api_key_file), DG_KEY)
            self.assertEqual(secrets.load_ai_key(paths.api_key_file), "")
            self.assertEqual(secrets.load_ai_key(paths.ai_key_file), KEY)
            # Replacing and removing work.
            secrets.save_ai_key(paths.ai_key_file, "AIzaSySECOND_000")
            self.assertEqual(secrets.load_ai_key(paths.ai_key_file), "AIzaSySECOND_000")
            secrets.delete_ai_key(paths.ai_key_file)
            secrets.delete_ai_key(paths.ai_key_file)
            self.assertFalse(paths.ai_key_file.exists())
            self.assertEqual(secrets.load_ai_key(paths.ai_key_file), "")

    def test_missing_and_corrupt_ai_key_files_never_raise(self):
        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / "gemini.key"
            self.assertEqual(secrets.load_ai_key(missing), "")
            self.assertEqual(secrets.load_ai_key(None), "")
            corrupt = Path(td) / "corrupt.key"
            corrupt.write_bytes(b"MTAI1\nnot-really-encrypted")
            self.assertEqual(secrets.load_ai_key(corrupt), "")
            corrupt.write_bytes(b"plain text key")
            self.assertEqual(secrets.load_ai_key(corrupt), "")
            corrupt.write_bytes(b"MTDG1\nwrong-magic")
            self.assertEqual(secrets.load_ai_key(corrupt), "")
            secrets.delete_ai_key(None)


class AISettingsTests(unittest.TestCase):
    def test_defaults_and_custom_model_round_trip(self):
        self.assertEqual(AppSettings().ai_model, DEFAULT_AI_MODEL)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "settings.ini"
            s = AppSettings(theme=THEME_DARK, ai_model="models/gemini-3.1-flash-lite")
            s.save(path)
            loaded = AppSettings.load(path)
            self.assertEqual(loaded.ai_model, "gemini-3.1-flash-lite")
            self.assertEqual(loaded.theme, THEME_DARK)
            self.assertIn("model = gemini-3.1-flash-lite", path.read_text(encoding="utf-8"))
            self.assertNotIn(KEY, path.read_text(encoding="utf-8"))

    def test_invalid_saved_model_falls_back_without_losing_settings(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "settings.ini"
            path.write_text(
                "[general]\nwelcome_seen = true\n"
                "[transcription]\nmode = cloud\nfast_live = false\n"
                "[ai]\nmodel = bad model/name\n",
                encoding="utf-8",
            )
            loaded = AppSettings.load(path)
            self.assertEqual(loaded.ai_model, DEFAULT_AI_MODEL)
            self.assertEqual(loaded.transcription_mode, MODE_CLOUD)
            self.assertFalse(loaded.fast_live)
            self.assertTrue(loaded.welcome_seen)
            # Saving an invalid in-memory value normalizes it too.
            loaded.ai_model = "not valid!"
            loaded.save(path)
            self.assertIn(f"model = {DEFAULT_AI_MODEL}", path.read_text(encoding="utf-8"))


# ======================================================================
# Worker
# ======================================================================
@unittest.skipUnless(HAVE_QT, "PySide6 not installed")
class AIWorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def _wait_until(self, predicate, timeout=5.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.app.processEvents()
            if predicate():
                return True
            time.sleep(0.01)
        self.app.processEvents()
        return bool(predicate())

    def test_summary_and_question_done_signals(self):
        class FakeClient:
            def __init__(self):
                self.calls = []
                self.aborted = False

            def summarize(self, transcript, *, cancel_event=None):
                self.calls.append(("summary", transcript))
                return "Overview: All good."

            def answer(self, transcript, question, *, cancel_event=None):
                self.calls.append(("ask", transcript, question))
                return "Friday."

            def abort(self):
                self.aborted = True

        client = FakeClient()
        events = []
        worker = AIWorker(client, "summary", "hello transcript")
        worker.done.connect(lambda kind, text: events.append(("done", kind, text)))
        worker.failed.connect(lambda kind, msg: events.append(("failed", kind, msg)))
        worker.start()
        self.assertTrue(self._wait_until(lambda: len(events) == 1 and worker.isFinished()))
        worker.wait(2000)
        self.assertEqual(events, [("done", "summary", "Overview: All good.")])

        events.clear()
        worker = AIWorker(client, "ask", "hello transcript", "When?")
        worker.done.connect(lambda kind, text: events.append(("done", kind, text)))
        worker.start()
        self.assertTrue(self._wait_until(lambda: len(events) == 1 and worker.isFinished()))
        worker.wait(2000)
        self.assertEqual(events, [("done", "ask", "Friday.")])
        self.assertEqual(client.calls[1], ("ask", "hello transcript", "When?"))
        with self.assertRaises(ValueError):
            AIWorker(client, "other", "x")

    def test_failure_emits_failed_message(self):
        class FailingClient:
            def summarize(self, transcript, *, cancel_event=None):
                raise AIError("Google Gemini rejected the API key (401). Check the key in Settings.")

        events = []
        worker = AIWorker(FailingClient(), "summary", "hello")
        worker.failed.connect(lambda kind, msg: events.append((kind, msg)))
        worker.done.connect(lambda *_a: events.append(("done",)))
        worker.start()
        self.assertTrue(self._wait_until(lambda: len(events) == 1 and worker.isFinished()))
        worker.wait(2000)
        self.assertEqual(events[0][0], "summary")
        self.assertIn("401", events[0][1])

    def test_cancel_calls_abort_and_emits_cancelled(self):
        class BlockingClient:
            def __init__(self):
                self.started = threading.Event()
                self.release = threading.Event()
                self.aborted = False

            def summarize(self, transcript, *, cancel_event=None):
                self.started.set()
                self.release.wait(5)
                if cancel_event is not None and cancel_event.is_set():
                    raise AICancelled()
                return "too late"

            def abort(self):
                self.aborted = True
                self.release.set()

        client = BlockingClient()
        events = []
        worker = AIWorker(client, "summary", "hello")
        worker.cancelled.connect(lambda kind: events.append(("cancelled", kind)))
        worker.done.connect(lambda *_a: events.append(("done",)))
        worker.start()
        self.assertTrue(client.started.wait(3))
        worker.cancel()
        self.assertTrue(self._wait_until(lambda: len(events) == 1 and worker.isFinished()))
        worker.wait(2000)
        self.assertTrue(client.aborted)
        self.assertEqual(events, [("cancelled", "summary")])


# ======================================================================
# Settings dialog AI section and AI assistant dialog
# ======================================================================
class _BlockingClient:
    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()
        self.aborted = False
        self.calls = []

    def summarize(self, transcript, *, cancel_event=None):
        self.calls.append(("summary", transcript))
        self.started.set()
        self.release.wait(6)
        if cancel_event is not None and cancel_event.is_set():
            raise AICancelled()
        return "late summary"

    def answer(self, transcript, question, *, cancel_event=None):
        self.calls.append(("ask", transcript, question))
        self.started.set()
        self.release.wait(6)
        if cancel_event is not None and cancel_event.is_set():
            raise AICancelled()
        return "late answer"

    def abort(self):
        self.aborted = True
        self.release.set()


class _ImmediateClient:
    def __init__(self, result="", error=None):
        self.result = result
        self.error = error
        self.calls = []
        self.aborted = False

    def summarize(self, transcript, *, cancel_event=None):
        self.calls.append(("summary", transcript))
        if self.error is not None:
            raise self.error
        return self.result

    def answer(self, transcript, question, *, cancel_event=None):
        self.calls.append(("ask", transcript, question))
        if self.error is not None:
            raise self.error
        return self.result

    def abort(self):
        self.aborted = True


@unittest.skipUnless(HAVE_QT, "PySide6 not installed")
class AISettingsDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.paths = _make_paths(Path(self._td.name))
        self.store = history.MeetingStore(self.paths.history_db)

    def tearDown(self):
        self._td.cleanup()

    def test_ai_fields_are_optional_and_shown_in_settings(self):
        dlg = ui_dialogs.SettingsDialog(AppSettings(theme=THEME_LIGHT), self.paths, self.store)
        self.assertEqual(dlg.ai_key_edit.echoMode(), QLineEdit.EchoMode.Password)
        self.assertEqual(dlg.ai_model_edit.text(), MODEL)
        self.assertEqual(dlg.ai_key_status_label.text(), "No AI key saved yet. AI summary and Q&A are optional.")
        self.assertTrue(dlg.ai_remove_key_btn.isHidden())
        self.assertTrue(dlg.ai_error_label.isHidden())
        result = dlg.result_settings()
        self.assertEqual(result.ai_model, MODEL)
        self.assertEqual(result.transcription_mode, MODE_OFFLINE)
        labels = " ".join(label.text() for label in dlg.findChildren(type(dlg.cloud_notice)))
        self.assertIn("Google Gemini", labels)
        self.assertIn("aistudio.google.com/apikey", labels)
        self.assertFalse(self.paths.ai_key_file.exists())

    def test_invalid_ai_key_and_model_are_refused_inline(self):
        dlg = ui_dialogs.SettingsDialog(AppSettings(theme=THEME_LIGHT), self.paths, self.store)
        dlg.ai_key_edit.setText("key with spaces")
        dlg.accept()
        self.assertNotEqual(dlg.result(), QDialog.Accepted)
        self.assertFalse(dlg.ai_error_label.isHidden())
        self.assertIn("Google Gemini API key", dlg.ai_error_label.text())
        self.assertIn("without spaces", dlg.ai_error_label.text())
        self.assertFalse(self.paths.ai_key_file.exists())

        dlg.ai_key_edit.setText("")
        dlg.ai_model_edit.setText("bad model/name")
        dlg.accept()
        self.assertNotEqual(dlg.result(), QDialog.Accepted)
        self.assertIn("Gemini model name", dlg.ai_error_label.text())
        self.assertFalse(self.paths.ai_key_file.exists())
        # A blank model means the default and accepts.
        dlg.ai_model_edit.setText("   ")
        dlg.accept()
        self.assertEqual(dlg.result(), QDialog.Accepted)
        self.assertEqual(dlg.result_settings().ai_model, MODEL)

    @unittest.skipUnless(os.name == "nt", "DPAPI is Windows-only")
    def test_save_ai_key_encrypted_and_model_returned(self):
        dlg = ui_dialogs.SettingsDialog(AppSettings(theme=THEME_LIGHT), self.paths, self.store)
        dlg.ai_key_edit.setText("  " + KEY + "  ")
        self.assertIn("new AI key will be saved", dlg.ai_key_status_label.text())
        self.assertTrue(dlg.ai_key_toggle_btn.isEnabled())
        dlg.ai_key_toggle_btn.click()
        self.assertEqual(dlg.ai_key_edit.echoMode(), QLineEdit.EchoMode.Normal)
        dlg.ai_key_toggle_btn.click()
        self.assertEqual(dlg.ai_key_edit.echoMode(), QLineEdit.EchoMode.Password)
        dlg.ai_model_edit.setText("models/gemini-3.1-flash-lite")
        dlg.accept()
        self.assertEqual(dlg.result(), QDialog.Accepted)
        self.assertEqual(dlg.ai_key_edit.text(), "")
        raw = self.paths.ai_key_file.read_bytes()
        self.assertTrue(raw.startswith(b"MTAI1\n"))
        self.assertNotIn(KEY.encode("utf-8"), raw)
        self.assertEqual(secrets.load_ai_key(self.paths.ai_key_file), KEY)
        self.assertFalse(self.paths.api_key_file.exists())
        result = dlg.result_settings()
        self.assertEqual(result.ai_model, "gemini-3.1-flash-lite")
        self.assertEqual(result.transcription_mode, MODE_OFFLINE)

    def test_ai_key_save_failure_is_explained(self):
        dlg = ui_dialogs.SettingsDialog(AppSettings(theme=THEME_LIGHT), self.paths, self.store)
        dlg.ai_key_edit.setText(KEY)
        with patch(
            "ui.dialogs.save_ai_key",
            side_effect=SecretStoreError("Could not save the AI key: disk full"),
        ):
            dlg.accept()
        self.assertNotEqual(dlg.result(), QDialog.Accepted)
        self.assertFalse(dlg.ai_error_label.isHidden())
        self.assertIn("disk full", dlg.ai_error_label.text())
        self.assertFalse(self.paths.ai_key_file.exists())

    @unittest.skipUnless(os.name == "nt", "DPAPI is Windows-only")
    def test_saved_ai_key_can_be_removed_and_deepgram_key_stays(self):
        secrets.save_api_key(self.paths.api_key_file, DG_KEY)
        secrets.save_ai_key(self.paths.ai_key_file, KEY)
        dlg = ui_dialogs.SettingsDialog(AppSettings(theme=THEME_LIGHT), self.paths, self.store)
        self.assertFalse(dlg.ai_remove_key_btn.isHidden())
        self.assertIn("An AI key is saved", dlg.ai_key_status_label.text())
        dlg.ai_remove_key_btn.click()
        self.assertEqual(dlg.ai_remove_key_btn.text(), "Keep saved key")
        self.assertIn("removed when you press Save", dlg.ai_key_status_label.text())
        self.assertTrue(self.paths.ai_key_file.exists())
        dlg.accept()
        self.assertEqual(dlg.result(), QDialog.Accepted)
        self.assertFalse(self.paths.ai_key_file.exists())
        self.assertEqual(secrets.load_ai_key(self.paths.ai_key_file), "")
        self.assertEqual(secrets.load_api_key(self.paths.api_key_file), DG_KEY)


@unittest.skipUnless(HAVE_QT, "PySide6 not installed")
class AIAssistantDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.dialogs = []

    def tearDown(self):
        for dlg in self.dialogs:
            try:
                dlg.close()
                dlg.deleteLater()
            except Exception:
                pass
        self.app.processEvents()

    def _wait_until(self, predicate, timeout=5.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.app.processEvents()
            if predicate():
                return True
            time.sleep(0.01)
        self.app.processEvents()
        return bool(predicate())

    def _make(self, *, key="", transcript="Alice: We decided to ship Friday.", model=MODEL, source="Client Sync", factory=None):
        if factory is None:
            factory = lambda api_key, model=None: GeminiClient(api_key, model=model)
        dlg = ui_dialogs.AIAssistantDialog(
            key, model, transcript, source_label=source, client_factory=factory
        )
        self.dialogs.append(dlg)
        return dlg

    def test_notice_model_source_and_no_key_state(self):
        dlg = self._make(key="", source="Client Sync")
        self.assertEqual(dlg.notice.text(), ui_dialogs.AI_NOTICE)
        self.assertIn("Google Gemini", dlg.notice.text())
        self.assertIn("only use it when you are allowed", dlg.notice.text())
        self.assertIn("Client Sync", dlg.source_label.text())
        self.assertEqual(dlg.model_label.text(), MODEL)
        self.assertIn("Google Gemini API key", dlg.summary_view.placeholderText())
        self.assertIn("Google Gemini API key", dlg.qa_view.placeholderText())
        self.assertIn("No AI key saved", dlg.status_label.text())
        self.assertFalse(dlg.copy_btn.isEnabled())
        self.assertTrue(dlg.summary_tab_btn.isChecked())
        dlg.summarize_btn.click()
        self.assertFalse(dlg.error_label.isHidden())
        self.assertIn("No Google Gemini API key", dlg.error_label.text())
        self.assertIn("Settings", dlg.error_label.text())
        self.assertIsNone(dlg._worker)
        # Asking without a question is caught before the missing key.
        dlg._show_tab(1)
        dlg.ask_btn.click()
        self.assertIn("Type a question", dlg.error_label.text())
        dlg.question_edit.setText("What happened?")
        dlg.ask_btn.click()
        self.assertIn("No Google Gemini API key", dlg.error_label.text())
        self.assertIsNone(dlg._worker)

    def test_empty_transcript_is_refused_without_starting_worker(self):
        started = []
        dlg = self._make(key=KEY, transcript="   ", factory=lambda k, model=None: started.append((k, model)))
        dlg._start_request("summary")
        self.assertIn("no transcript text", dlg.error_label.text().lower())
        self.assertEqual(started, [])
        self.assertIsNone(dlg._worker)

    def test_summary_success_copy_and_new_request(self):
        client = _ImmediateClient("Overview: We met.\n- Ship Friday.")
        dlg = self._make(key=KEY, factory=lambda k, model=None: client)
        dlg.summarize_btn.click()
        self.assertTrue(
            self._wait_until(lambda: "Overview: We met." in dlg.summary_view.toPlainText())
        )
        self.assertEqual(dlg._worker, None)
        self.assertIn("Summary ready", dlg.status_label.text())
        self.assertTrue(dlg.error_label.isHidden())
        self.assertTrue(dlg.copy_btn.isEnabled())
        self.assertEqual(client.calls, [("summary", "Alice: We decided to ship Friday.")])
        dlg.copy_btn.click()
        self.assertEqual(self.app.clipboard().text(), "Overview: We met.\n- Ship Friday.")
        self.assertIn("Copied", dlg.status_label.text())
        self.assertEqual(dlg._api_key, KEY)

    def test_ask_success_echoes_question_and_clears_input(self):
        client = _ImmediateClient("Friday.")
        dlg = self._make(key=KEY, factory=lambda k, model=None: client)
        dlg._show_tab(1)
        dlg.question_edit.setText("When do we ship?")
        dlg.ask_btn.click()
        self.assertTrue(
            self._wait_until(lambda: "A: Friday." in dlg.qa_view.toPlainText())
        )
        self.assertEqual(
            dlg.qa_view.toPlainText(), "Q: When do we ship?\n\nA: Friday."
        )
        self.assertEqual(dlg.question_edit.text(), "")
        self.assertEqual(client.calls, [("ask", "Alice: We decided to ship Friday.", "When do we ship?")])
        self.assertTrue(dlg.copy_btn.isEnabled())
        dlg.copy_btn.click()
        self.assertEqual(
            self.app.clipboard().text(), "Q: When do we ship?\n\nA: Friday."
        )
        # Switching to the empty Summary tab disables Copy and keeps the answer.
        dlg._show_tab(0)
        self.assertFalse(dlg.copy_btn.isEnabled())
        self.assertEqual(dlg.qa_view.toPlainText(), "Q: When do we ship?\n\nA: Friday.")
        dlg._show_tab(1)
        self.assertTrue(dlg.copy_btn.isEnabled())

    def test_failure_is_inline_and_controls_return(self):
        client = _ImmediateClient(error=AIError("Google Gemini rejected the API key (401). Check the key in Settings."))
        dlg = self._make(key=KEY, factory=lambda k, model=None: client)
        dlg.summarize_btn.click()
        self.assertTrue(self._wait_until(lambda: not dlg.error_label.isHidden()))
        self.assertIn("rejected the API key", dlg.error_label.text())
        self.assertNotIn(KEY, dlg.error_label.text())
        self.assertTrue(dlg.summarize_btn.isEnabled())
        self.assertTrue(dlg.ask_btn.isEnabled())
        self.assertTrue(dlg.cancel_btn.isHidden())
        self.assertIsNone(dlg._worker)
        self.assertEqual(dlg.summary_view.toPlainText(), "")
        # Factory problems (for example an invalid key/model) are shown too.
        def bad_factory(api_key, model=None):
            raise AIError("The Gemini model name is not valid.")

        dlg2 = self._make(key=KEY, factory=bad_factory)
        dlg2.summarize_btn.click()
        self.assertFalse(dlg2.error_label.isHidden())
        self.assertIn("model name", dlg2.error_label.text())
        self.assertIsNone(dlg2._worker)

    def test_cancel_while_running_aborts_and_restores_buttons(self):
        client = _BlockingClient()
        dlg = self._make(key=KEY, factory=lambda k, model=None: client)
        dlg.summarize_btn.click()
        self.assertTrue(client.started.wait(3))
        self.assertFalse(dlg.summarize_btn.isEnabled())
        self.assertFalse(dlg.ask_btn.isEnabled())
        self.assertFalse(dlg.cancel_btn.isHidden())
        dlg.cancel_btn.click()
        self.assertTrue(
            self._wait_until(lambda: "cancelled" in dlg.status_label.text().lower())
        )
        self.assertTrue(client.aborted)
        self.assertIsNone(dlg._worker)
        self.assertTrue(dlg.summarize_btn.isEnabled())
        self.assertTrue(dlg.cancel_btn.isHidden())
        self.assertEqual(dlg.summary_view.toPlainText(), "")
        self.assertTrue(dlg.error_label.isHidden())

    def test_close_while_running_cancels_and_waits(self):
        client = _BlockingClient()
        dlg = self._make(key=KEY, factory=lambda k, model=None: client)
        dlg._show_tab(1)
        dlg.question_edit.setText("What is the plan?")
        dlg.ask_btn.click()
        self.assertTrue(client.started.wait(3))
        worker = dlg._worker
        self.assertIsNotNone(worker)
        dlg.close()
        self.assertTrue(client.aborted)
        self.assertIsNone(dlg._worker)
        self.assertTrue(worker.isFinished())
        self.assertFalse(worker.isRunning())
        self.app.processEvents()

    def test_settings_button_emits_request(self):
        dlg = self._make(key="")
        seen = []
        dlg.settings_requested.connect(lambda: seen.append(True))
        dlg.ai_settings_btn.click()
        self.assertEqual(seen, [True])
        dlg.reject()
        self.app.processEvents()


# ======================================================================
# Main window integration
# ======================================================================
if HAVE_QT:

    class _FakeTranscriber:
        def __init__(self):
            self.loaded = False

        def load(self):
            time.sleep(0.01)
            self.loaded = True

        def transcribe_chunk(self, audio, words=None):
            return ["hello world"]

        def transcribe_second_pass(self, audio_path, words=None, **kwargs):
            return []


@unittest.skipUnless(HAVE_QT, "PySide6 not installed")
class AIMainWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        base = Path(self._td.name)
        self._env = patch.dict(
            os.environ,
            {
                core_paths.ENV_DATA_DIR: str(base / "docs"),
                core_paths.ENV_APPDATA_DIR: str(base / "appdata"),
                core_paths.ENV_LEGACY_WORDLIST: str(base / "legacy.json"),
            },
            clear=False,
        )
        self._env.start()
        self.paths = core_paths.get_paths().ensure()
        self.fake = _FakeTranscriber()
        self.window = None
        self.dialog = None

    def tearDown(self):
        try:
            win = self.window
            if win is not None:
                win.close()
            if self.dialog is not None:
                try:
                    self.dialog.close()
                except Exception:
                    pass
            self.app.processEvents()
        finally:
            self._env.stop()
            self._td.cleanup()

    def _wait_until(self, predicate, timeout=6.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.app.processEvents()
            if predicate():
                return True
            time.sleep(0.01)
        self.app.processEvents()
        return bool(predicate())

    def _make_window(self, settings: AppSettings | None = None):
        self.window = MainWindow(
            self.paths, settings or AppSettings(theme=THEME_LIGHT), transcriber=self.fake
        )
        self.assertTrue(self._wait_until(lambda: self.window._state == STATE_READY))
        return self.window

    def _load_meeting(self, text="Alice: We decided to ship Friday.", title="Client Sync"):
        store = history.MeetingStore(self.paths.history_db)
        meeting = store.add_meeting(title, transcript=text)
        win = self.window
        win._refresh_history(select_id=meeting.id)
        win._load_meeting_into_view(meeting, "Saved transcript")
        return meeting

    def test_ai_button_tracks_transcript_and_idle_state(self):
        win = self._make_window()
        self.assertFalse(win.ai_btn.isEnabled())
        self.assertIn("after you have a transcript", win.ai_btn.toolTip())
        self._load_meeting()
        self.assertTrue(win.ai_btn.isEnabled())
        self.assertIn("Google Gemini", win.ai_btn.toolTip())
        # Listening / finishing disables AI; returning to Ready enables it again.
        win._set_state(STATE_LISTENING)
        self.assertFalse(win.ai_btn.isEnabled())
        self.assertIn("Stop listening", win.ai_btn.toolTip())
        win._set_state(STATE_READY)
        self.assertTrue(win.ai_btn.isEnabled())
        # A running Second Pass disables AI too.
        win._second_pass_worker = object()
        try:
            win._refresh_ai_button()
            self.assertFalse(win.ai_btn.isEnabled())
            self.assertIn("Second Pass", win.ai_btn.toolTip())
        finally:
            win._second_pass_worker = None
        win._refresh_ai_button()
        self.assertTrue(win.ai_btn.isEnabled())
        # Clearing the transcript disables it.
        win._live_lines.clear()
        win._refresh_ai_button()
        self.assertFalse(win.ai_btn.isEnabled())

    def test_open_without_transcript_explains_and_does_not_open(self):
        win = self._make_window()
        win._open_ai_assistant()
        self.assertIsNone(win._ai_dialog)
        self.assertIn("No transcript text yet", win._last_status)
        self.assertIsNone(self.dialog)

    @unittest.skipUnless(os.name == "nt", "DPAPI is Windows-only")
    def test_open_uses_saved_key_model_and_meeting_title(self):
        secrets.save_ai_key(self.paths.ai_key_file, KEY)
        win = self._make_window(AppSettings(theme=THEME_LIGHT, ai_model="gemini-3.1-flash-lite"))
        meeting = self._load_meeting(title="Client Sync")
        win.ai_btn.click()
        dlg = win._ai_dialog
        self.dialog = dlg
        self.assertIsNotNone(dlg)
        self.assertEqual(dlg._api_key, KEY)
        self.assertEqual(dlg.model_label.text(), "gemini-3.1-flash-lite")
        self.assertIn("Client Sync", dlg.source_label.text())
        self.assertIn("Alice: We decided to ship Friday.", dlg._transcript)
        self.assertEqual(dlg.notice.text(), ui_dialogs.AI_NOTICE)
        self.assertEqual(win.transcript.toPlainText(), meeting.transcript)
        # The key is never printed in visible text or status.
        for label in dlg.findChildren(type(dlg.source_label)):
            self.assertNotIn(KEY, label.text())
        self.assertNotIn(KEY, win._last_status)
        self.assertNotIn(KEY, win.ai_btn.toolTip())
        # Closing clears the window's reference.
        dlg.close()
        self.app.processEvents()
        self.assertIsNone(win._ai_dialog)

    def test_open_dialog_with_no_key_shows_missing_key_message(self):
        win = self._make_window()
        self._load_meeting()
        with patch("ui.main_window.load_ai_key", return_value=""):
            win.ai_btn.click()
        dlg = win._ai_dialog
        self.dialog = dlg
        self.assertIsNotNone(dlg)
        self.assertEqual(dlg._api_key, "")
        dlg.summarize_btn.click()
        self.assertIn("No Google Gemini API key", dlg.error_label.text())
        dlg.close()

    def test_ai_settings_button_closes_dialog_and_opens_settings(self):
        win = self._make_window()
        self._load_meeting()
        calls = []

        class FakeSettings:
            def __init__(self, *args, **kwargs):
                calls.append((args, kwargs))

            def exec(self):
                return QDialog.Rejected

        with patch("ui.main_window.load_ai_key", return_value=""):
            win._open_ai_assistant()
        dlg = win._ai_dialog
        self.dialog = dlg
        self.assertIsNotNone(dlg)
        with patch("ui.main_window.SettingsDialog", FakeSettings):
            dlg.ai_settings_btn.click()
            self.app.processEvents()
        self.assertEqual(len(calls), 1)
        self.assertIsNone(win._ai_dialog)
        self.assertTrue(dlg._closing)

    def test_settings_apply_ai_model_and_reload_key(self):
        win = self._make_window()

        class NewSettings:
            def __init__(self, *args, **kwargs):
                pass

            def exec(self):
                return QDialog.Accepted

            def result_settings(self):
                return AppSettings(
                    theme=THEME_LIGHT,
                    transcription_mode=MODE_OFFLINE,
                    ai_model="gemini-3.1-flash-lite",
                )

        with patch("ui.main_window.SettingsDialog", NewSettings):
            with patch.object(win, "_reload_ai_key") as reloaded:
                win._open_settings()
        self.assertEqual(win._settings.ai_model, "gemini-3.1-flash-lite")
        self.assertEqual(
            AppSettings.load(self.paths.settings_file).ai_model, "gemini-3.1-flash-lite"
        )
        reloaded.assert_called_once()
        self.assertEqual(win._last_status, "Settings saved.")

    def test_close_window_while_ai_request_is_running_cancels_it(self):
        win = self._make_window()
        self._load_meeting()
        with patch("ui.main_window.load_ai_key", return_value=KEY):
            win.ai_btn.click()
        dlg = win._ai_dialog
        self.dialog = dlg
        self.assertIsNotNone(dlg)
        client = _BlockingClient()
        dlg._client_factory = lambda api_key, model=None: client
        dlg.summarize_btn.click()
        self.assertTrue(client.started.wait(3))
        win.close()
        self.assertTrue(client.aborted)
        self.assertIsNone(win._ai_dialog)
        self.assertTrue(self._wait_until(lambda: dlg._worker is None))
        self.window = None
        self.dialog = None
        self.app.processEvents()


if __name__ == "__main__":
    unittest.main()
