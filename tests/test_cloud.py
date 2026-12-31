"""Tests for Cloud mode (Deepgram Nova-3) with fake cloud replies.

Nothing here contacts Deepgram. A real-key test is run separately by the user.
"""

from __future__ import annotations

import json
import os
import queue
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

APP_ROOT = Path(__file__).resolve().parents[1]
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from core import cloud, history, paths as core_paths, secrets  # noqa: E402
from core.cloud import (  # noqa: E402
    CloudError,
    DeepgramClient,
    build_rest_url,
    build_stream_url,
    float32_to_pcm16,
    http_error_message,
    parse_second_pass_payload,
    parse_stream_payload,
)
from core.secrets import SecretStoreError  # noqa: E402
from core.settings import (  # noqa: E402
    MODE_CLOUD,
    MODE_OFFLINE,
    THEME_DARK,
    THEME_LIGHT,
    AppSettings,
)
from core.transcriber import (  # noqa: E402
    SecondPassCancelled,
    TranscriptSegment,
    format_transcript,
)
from core.words import WordList  # noqa: E402

try:
    from PySide6.QtCore import QThread, Signal  # noqa: E402
    from PySide6.QtWidgets import QApplication, QDialog, QLineEdit  # noqa: E402

    from ui import dialogs as ui_dialogs  # noqa: E402
    from ui import main_window as ui_main_window  # noqa: E402
    from ui import workers as ui_workers  # noqa: E402
    from ui.main_window import (  # noqa: E402
        STATE_LISTENING,
        STATE_READY,
        MainWindow,
    )
    from ui.workers import CloudLiveWorker, SecondPassWorker  # noqa: E402

    HAVE_QT = True
except Exception:  # pragma: no cover - system Python without PySide6
    HAVE_QT = False


KEY = "dg_test_key_NOT_REAL_1234567890"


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


# ======================================================================
# Encrypted key storage
# ======================================================================
class SecretStoreTests(unittest.TestCase):
    def test_normalize_rejects_empty_and_spaces(self):
        self.assertEqual(secrets.normalize_api_key("  abc123  "), "abc123")
        with self.assertRaises(ValueError):
            secrets.normalize_api_key("   ")
        with self.assertRaises(ValueError):
            secrets.normalize_api_key("abc 123")
        with self.assertRaises(ValueError):
            secrets.normalize_api_key("abc\n123")

    @unittest.skipUnless(os.name == "nt", "DPAPI is Windows-only")
    def test_dpapi_round_trip_never_stores_plaintext(self):
        with tempfile.TemporaryDirectory() as td:
            key_file = Path(td) / "deepgram.key"
            self.assertEqual(secrets.load_api_key(key_file), "")
            self.assertFalse(secrets.has_api_key(key_file))
            secrets.save_api_key(key_file, "  " + KEY + "  ")
            raw = key_file.read_bytes()
            self.assertNotIn(KEY.encode("utf-8"), raw)
            self.assertTrue(raw.startswith(b"MTDG1\n"))
            self.assertEqual(secrets.load_api_key(key_file), KEY)
            self.assertTrue(secrets.has_api_key(key_file))
            # Replacing the saved key works.
            secrets.save_api_key(key_file, "dg_second_key_000")
            self.assertEqual(secrets.load_api_key(key_file), "dg_second_key_000")
            # Remove works and is safe when repeated.
            secrets.delete_api_key(key_file)
            secrets.delete_api_key(key_file)
            self.assertFalse(key_file.exists())
            self.assertEqual(secrets.load_api_key(key_file), "")

    def test_missing_and_corrupt_files_give_empty_key_never_raise(self):
        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / "missing.key"
            self.assertEqual(secrets.load_api_key(missing), "")
            self.assertEqual(secrets.load_api_key(None), "")
            corrupt = Path(td) / "corrupt.key"
            corrupt.write_bytes(b"MTDG1\nnot-really-encrypted")
            self.assertEqual(secrets.load_api_key(corrupt), "")
            corrupt.write_bytes(b"plain text key")
            self.assertEqual(secrets.load_api_key(corrupt), "")
            secrets.delete_api_key(None)

    @unittest.skipUnless(os.name == "nt", "DPAPI is Windows-only")
    def test_api_key_file_is_inside_appdata_folder(self):
        with tempfile.TemporaryDirectory() as td:
            paths = _make_paths(Path(td))
            self.assertEqual(
                paths.api_key_file, paths.appdata_root / "deepgram.key"
            )
            secrets.save_api_key(paths.api_key_file, KEY)
            self.assertTrue(
                (paths.appdata_root / "deepgram.key").is_file()
            )


# ======================================================================
# Deepgram request building, parsing and errors (no network)
# ======================================================================
class CloudParsingTests(unittest.TestCase):
    def test_stream_url_has_nova3_and_live_parameters_and_keyterms(self):
        words = WordList(
            terms=["Priya", "Roadmap", "priya", "  "],
            corrections={"caren": "Karen", "roadmp": "Roadmap"},
        )
        url = build_stream_url(words)
        self.assertTrue(url.startswith("wss://api.deepgram.com/v1/listen?"))
        query = parse_qs(urlsplit(url).query)
        self.assertEqual(query["model"], ["nova-3"])
        self.assertEqual(query["language"], ["en"])
        self.assertEqual(query["encoding"], ["linear16"])
        self.assertEqual(query["sample_rate"], ["16000"])
        self.assertEqual(query["channels"], ["1"])
        self.assertEqual(query["interim_results"], ["true"])
        self.assertEqual(query["smart_format"], ["true"])
        self.assertEqual(query["punctuate"], ["true"])
        self.assertEqual(query["endpointing"], ["300"])
        self.assertEqual(query["utterance_end_ms"], ["1000"])
        self.assertEqual(query["vad_events"], ["true"])
        self.assertEqual(query["redact_usage"], ["true"])
        # Only approved terms (deduped, no corrections, no weights).
        self.assertEqual(query["keyterm"], ["Priya", "Roadmap"])
        self.assertNotIn("caren", url)
        self.assertNotIn("keyword", url)

    def test_keyterms_are_capped(self):
        words = WordList(terms=[f"Term{i}" for i in range(250)])
        url = build_stream_url(words)
        query = parse_qs(urlsplit(url).query)
        self.assertEqual(len(query["keyterm"]), cloud.CLOUD_MAX_KEYTERMS)

    def test_rest_url_asks_for_speakers_and_formatting(self):
        words = WordList(terms=["Priya"])
        url = build_rest_url(words)
        self.assertTrue(url.startswith("https://api.deepgram.com/v1/listen?"))
        query = parse_qs(urlsplit(url).query)
        self.assertEqual(query["model"], ["nova-3"])
        self.assertEqual(query["language"], ["en"])
        self.assertEqual(query["smart_format"], ["true"])
        self.assertEqual(query["punctuate"], ["true"])
        self.assertEqual(query["diarize_model"], ["latest"])
        self.assertEqual(query["utterances"], ["true"])
        self.assertEqual(query["redact_usage"], ["true"])
        self.assertEqual(query["keyterm"], ["Priya"])

    def test_auth_headers_keep_key_out_of_url(self):
        headers = cloud.auth_headers(KEY, "audio/wav")
        self.assertEqual(headers["Authorization"], f"Token {KEY}")
        self.assertEqual(headers["Content-Type"], "audio/wav")
        self.assertNotIn(KEY, build_stream_url(WordList(terms=["Priya"])))
        self.assertNotIn(KEY, build_rest_url(WordList(terms=["Priya"])))

    def test_float32_to_pcm16_is_little_endian_clipped_pcm(self):
        samples = np.array([0.0, 1.0, -1.0, 2.0, -2.0], dtype=np.float32)
        raw = float32_to_pcm16(samples)
        self.assertEqual(len(raw), 10)
        values = np.frombuffer(raw, dtype="<i2")
        self.assertEqual(
            list(values), [0, 32767, -32767, 32767, -32767]
        )
        self.assertEqual(float32_to_pcm16(np.array([], dtype=np.float32)), b"")

    def test_parse_stream_payload_results_interim_final_and_events(self):
        interim = parse_stream_payload(
            {
                "type": "Results",
                "is_final": False,
                "speech_final": False,
                "channel": {"alternatives": [{"transcript": "hello wor"}]},
            }
        )
        self.assertEqual(interim.text, "hello wor")
        self.assertFalse(interim.is_final)
        final = parse_stream_payload(
            {
                "type": "Results",
                "is_final": True,
                "speech_final": True,
                "from_finalize": True,
                "channel": {"alternatives": [{"transcript": " hello world "}]},
            }
        )
        self.assertEqual(final.text, "hello world")
        self.assertTrue(final.is_final and final.speech_final)
        self.assertTrue(final.from_finalize)
        for event in (
            {"type": "Metadata"},
            {"type": "UtteranceEnd"},
            {"type": "SpeechStarted"},
            {"type": "KeepAlive"},
            {"type": "ConfigureFailure", "description": "bad keyterm"},
            "not a dict",
        ):
            self.assertIsNone(parse_stream_payload(event))

    def test_parse_stream_error_message(self):
        with self.assertRaises(CloudError) as caught:
            parse_stream_payload(
                {"type": "Error", "description": "Deepgram stream failed"}
            )
        self.assertIn("Deepgram stream failed", str(caught.exception))
        with self.assertRaises(CloudError):
            parse_stream_payload({"type": "Error"})

    def test_parse_second_pass_utterances_with_speakers(self):
        payload = {
            "results": {
                "utterances": [
                    {
                        "start": 0.4,
                        "end": 2.5,
                        "transcript": "Hello everyone",
                        "speaker": 0,
                    },
                    {
                        "start": 2.8,
                        "end": 5.1,
                        "transcript": " Thanks Priya",
                        "speaker": 1,
                    },
                ],
                "channels": [],
            },
            "metadata": {"duration": 5.1},
        }
        segments = parse_second_pass_payload(payload)
        self.assertEqual(len(segments), 2)
        self.assertEqual(segments[0].speaker, 0)
        self.assertEqual(segments[1].speaker, 1)
        self.assertEqual(segments[1].text, "Thanks Priya")
        self.assertAlmostEqual(segments[1].start, 2.8)

    def test_parse_second_pass_word_fallback_groups_by_speaker(self):
        payload = {
            "results": {
                "channels": [
                    {
                        "alternatives": [
                            {
                                "transcript": "Hello there general",
                                "words": [
                                    {
                                        "punctuated_word": "Hello",
                                        "word": "hello",
                                        "start": 0.0,
                                        "end": 0.3,
                                        "speaker": 0,
                                    },
                                    {
                                        "punctuated_word": "there",
                                        "word": "there",
                                        "start": 0.3,
                                        "end": 0.6,
                                        "speaker": 0,
                                    },
                                    {
                                        "punctuated_word": "general.",
                                        "word": "general",
                                        "start": 1.0,
                                        "end": 1.5,
                                        "speaker": 1,
                                    },
                                ],
                            }
                        ]
                    }
                ]
            }
        }
        segments = parse_second_pass_payload(payload)
        self.assertEqual(
            [(s.speaker, s.text, s.start, s.end) for s in segments],
            [(0, "Hello there", 0.0, 0.6), (1, "general.", 1.0, 1.5)],
        )

    def test_parse_second_pass_plain_transcript_fallback(self):
        payload = {
            "results": {
                "channels": [
                    {"alternatives": [{"transcript": "Just one block"}]}
                ]
            },
            "metadata": {"duration": 3.25},
        }
        segments = parse_second_pass_payload(payload)
        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0].text, "Just one block")
        self.assertIsNone(segments[0].speaker)
        self.assertAlmostEqual(segments[0].end, 3.25)

    def test_parse_second_pass_errors(self):
        with self.assertRaises(CloudError):
            parse_second_pass_payload({"err_code": "E1", "err_msg": "Bad audio"})
        with self.assertRaises(CloudError):
            parse_second_pass_payload({"unexpected": True})
        with self.assertRaises(CloudError):
            parse_second_pass_payload("nope")

    def test_format_transcript_keeps_offline_format_and_adds_speakers(self):
        start = 1_700_000_000.0
        offline = [TranscriptSegment(0.0, 1.0, "plain line")]
        cloud_segments = [
            TranscriptSegment(0.0, 1.0, "first", speaker=0),
            TranscriptSegment(1.0, 2.0, "second", speaker=1),
        ]
        ts0 = time.strftime("%H:%M:%S", time.localtime(start))
        ts1 = time.strftime("%H:%M:%S", time.localtime(start + 1.0))
        self.assertEqual(format_transcript(offline, start), f"[{ts0}] plain line")
        text = format_transcript(cloud_segments, start)
        self.assertEqual(
            text, f"[{ts0}] Speaker 1: first\n[{ts1}] Speaker 2: second"
        )

    def test_http_error_messages_are_friendly_and_key_free(self):
        self.assertIn("API key", http_error_message(401))
        self.assertIn("Settings", http_error_message(401))
        self.assertIn("credit", http_error_message(402))
        self.assertIn("403", http_error_message(403))
        self.assertIn("rate limit", http_error_message(429))
        self.assertIn("oops", http_error_message(500, b'{"err_msg":"oops"}'))
        self.assertIn("bad thing", http_error_message(400, b'{"err_msg":"bad thing"}'))
        for status in (400, 401, 402, 403, 404, 429, 500):
            self.assertNotIn(KEY, http_error_message(status, b"{}"))


class DeepgramRestTests(unittest.TestCase):
    def _run_second_pass(self, payload, *, status=200, words=None, before=None):
        captured = {}

        class FakeResponse:
            def __init__(self):
                self._chunks = [
                    json.dumps(payload).encode("utf-8")
                ] if status == 200 else [payload]

            def read(self, _n=-1):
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
            return conn

        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "meeting.wav"
            wav.write_bytes(b"RIFFfake-wave-bytes")
            client = DeepgramClient(KEY, timeout=60.0)
            progress: list[int] = []
            with patch("core.cloud._open_connection", side_effect=opener):
                if before is not None:
                    before(client)
                result = client.transcribe_second_pass(
                    wav, words, on_progress=progress.append
                )
        return result, captured, progress, conn

    def test_second_pass_sends_wav_with_diarization_and_keyterms(self):
        payload = {
            "results": {
                "utterances": [
                    {
                        "start": 0.0,
                        "end": 2.0,
                        "transcript": "hello caren",
                        "speaker": 0,
                    },
                    {
                        "start": 2.0,
                        "end": 4.0,
                        "transcript": "hi priya",
                        "speaker": 1,
                    },
                ]
            },
            "metadata": {"duration": 4.0},
        }
        words = WordList(terms=["Priya"], corrections={"caren": "Karen"})
        result, captured, progress, conn = self._run_second_pass(
            payload, words=words
        )
        self.assertEqual(captured["method"], "POST")
        self.assertTrue(captured["target"].startswith("/v1/listen?"))
        query = parse_qs(urlsplit(captured["url"]).query)
        self.assertEqual(query["model"], ["nova-3"])
        self.assertEqual(query["diarize_model"], ["latest"])
        self.assertEqual(query["utterances"], ["true"])
        self.assertEqual(query["keyterm"], ["Priya"])
        self.assertEqual(query["redact_usage"], ["true"])
        self.assertNotIn(KEY, captured["url"])
        self.assertEqual(captured["headers"]["Authorization"], f"Token {KEY}")
        self.assertEqual(captured["headers"]["Content-Type"], "audio/wav")
        self.assertEqual(captured["body"], b"RIFFfake-wave-bytes")
        self.assertEqual(captured["timeout"], 60.0)
        self.assertTrue(conn.closed)
        self.assertEqual(progress[0], 3)
        self.assertEqual(progress[-1], 100)
        # Approved corrections are applied to cloud text.
        self.assertEqual([s.text for s in result], ["hello Karen", "hi Priya"])
        self.assertEqual([s.speaker for s in result], [0, 1])

    def test_second_pass_http_errors_become_readable_cloud_errors(self):
        cases = {
            401: "API key",
            402: "credit",
            403: "403",
            429: "rate limit",
            500: "server problem",
        }
        for status, expected in cases.items():
            with self.subTest(status=status):
                with self.assertRaises(CloudError) as caught:
                    self._run_second_pass(b'{"err_msg":"detail"}', status=status)
                self.assertIn(expected, str(caught.exception))
                self.assertNotIn(KEY, str(caught.exception))

    def test_second_pass_network_error_and_cancel(self):
        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "a.wav"
            wav.write_bytes(b"RIFF")
            client = DeepgramClient(KEY)
            with patch(
                "core.cloud._open_connection", side_effect=OSError("offline")
            ):
                with self.assertRaises(CloudError) as caught:
                    client.transcribe_second_pass(wav)
            self.assertIn("Could not reach Deepgram", str(caught.exception))
            cancel = threading.Event()
            cancel.set()
            with self.assertRaises(SecondPassCancelled):
                client.transcribe_second_pass(wav, cancel_event=cancel)

    def test_client_never_requires_or_leaks_key(self):
        with self.assertRaises(CloudError):
            DeepgramClient("  ")
        client = DeepgramClient(KEY)
        self.assertNotIn(KEY, repr(client))
        self.assertNotIn(KEY, client.rest_url(WordList(terms=["Priya"])))

    def test_abort_closes_active_connection(self):
        client = DeepgramClient(KEY)

        class Conn:
            closed = False

            def close(self):
                self.closed = True

        conn = Conn()
        client._active_conn = conn
        client.abort()
        self.assertTrue(conn.closed)
        client._active_conn = None


# ======================================================================
# Live streaming worker with a fake WebSocket
# ======================================================================
class _FakeWS:
    def __init__(self, on_send=None):
        self.incoming: "queue.Queue[object]" = queue.Queue()
        self.sent: list[tuple[object, int]] = []
        self.closed = False
        self.timeout = None
        self.on_send = on_send
        self._lock = threading.Lock()

    def settimeout(self, value):
        self.timeout = value

    def push(self, payload):
        if isinstance(payload, (str, bytes)):
            self.incoming.put(payload)
        else:
            self.incoming.put(json.dumps(payload))

    def send(self, payload, opcode=1):
        with self._lock:
            self.sent.append((payload, opcode))
        if self.on_send is not None:
            self.on_send(self, payload)

    def recv(self):
        try:
            return self.incoming.get(timeout=0.05)
        except queue.Empty:
            raise TimeoutError("recv timed out")

    def close(self):
        self.closed = True

    def controls(self):
        result = []
        for payload, opcode in self.sent:
            if isinstance(payload, str):
                try:
                    item = json.loads(payload)
                except Exception:
                    continue
                if isinstance(item, dict) and "type" in item:
                    result.append(item)
        return result

    def binary_frames(self):
        return [payload for payload, opcode in self.sent if opcode == 2]


def _results(transcript, *, is_final=False, from_finalize=False):
    return {
        "type": "Results",
        "is_final": is_final,
        "speech_final": is_final,
        "from_finalize": from_finalize,
        "channel": {"alternatives": [{"transcript": transcript}]},
    }


@unittest.skipUnless(HAVE_QT, "PySide6 not installed")
class CloudLiveWorkerTests(unittest.TestCase):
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

    def _make_worker(self, ws, words=None, *, finalize_timeout=1.0, key=KEY):
        calls = []

        def connector(api_key, url):
            calls.append((api_key, url))
            return ws

        worker = CloudLiveWorker(
            key,
            words,
            connector=connector,
            finalize_timeout=finalize_timeout,
        )
        events = {
            "connected": 0,
            "partials": [],
            "finals": [],
            "errors": [],
        }
        worker.connected.connect(
            lambda: events.__setitem__("connected", events["connected"] + 1)
        )
        worker.partial_line.connect(lambda text: events["partials"].append(text))
        worker.final_line.connect(lambda text: events["finals"].append(text))
        worker.failed.connect(lambda message: events["errors"].append(message))
        return worker, events, calls

    def test_streams_audio_applies_words_and_finalizes(self):
        words = WordList(
            terms=["Priya"], corrections={"caren": "Karen", "roadmp": "Roadmap"}
        )

        def on_send(sock, payload):
            try:
                data = json.loads(payload)
            except Exception:
                return
            if data.get("type") == "Finalize":
                sock.push(_results("last caren words", is_final=True, from_finalize=True))

        ws = _FakeWS(on_send=on_send)
        worker, events, calls = self._make_worker(ws, words)
        worker.start()
        try:
            self.assertTrue(self._wait_until(lambda: events["connected"] == 1))
            self.assertEqual(len(calls), 1)
            api_key_seen, url = calls[0]
            self.assertEqual(api_key_seen, KEY)
            query = parse_qs(urlsplit(url).query)
            self.assertEqual(query["keyterm"], ["Priya"])
            self.assertEqual(query["model"], ["nova-3"])
            self.assertNotIn(KEY, url)

            # Submit a 0.2 s slice: sent as raw PCM16 binary.
            slice_audio = np.full(3200, 1.0, dtype=np.float32)
            worker.submit(slice_audio)
            self.assertTrue(
                self._wait_until(lambda: len(ws.binary_frames()) == 1)
            )
            frame = ws.binary_frames()[0]
            self.assertEqual(frame, float32_to_pcm16(slice_audio))
            self.assertEqual(len(frame), 6400)

            # Interim line updates; corrections are already applied.
            ws.push(_results("hello caren"))
            self.assertTrue(
                self._wait_until(lambda: events["partials"] == ["hello Karen"])
            )
            # Final replaces it.
            ws.push(_results("hello caren there", is_final=True))
            self.assertTrue(
                self._wait_until(
                    lambda: events["finals"] == ["hello Karen there"]
                )
            )

            # New approved words update corrections and send Configure keyterms.
            worker.set_words(
                WordList(
                    terms=["Roadmap"],
                    corrections={"roadmp": "Roadmap", "caren": "Karen"},
                )
            )
            self.assertTrue(
                self._wait_until(
                    lambda: any(
                        c.get("type") == "Configure"
                        and c.get("keyterms") == ["Roadmap"]
                        for c in ws.controls()
                    )
                )
            )
            ws.push(_results("the roadmp plan"))
            self.assertTrue(
                self._wait_until(
                    lambda: events["partials"][-1] == "the Roadmap plan"
                )
            )

            # Stop: Finalize, wait for from_finalize, then CloseStream.
            worker.request_stop()
            self.assertTrue(self._wait_until(lambda: worker.isFinished()))
            worker.wait(2000)
            types = [c.get("type") for c in ws.controls()]
            self.assertIn("Finalize", types)
            self.assertIn("CloseStream", types)
            self.assertLess(types.index("Finalize"), types.index("CloseStream"))
            self.assertEqual(events["finals"][-1], "last Karen words")
            self.assertEqual(events["errors"], [])
            # The key never appears in any stream payload or URL.
            for payload, _op in ws.sent:
                self.assertNotIn(KEY, str(payload))
        finally:
            worker.abort()
            worker.wait(2000)

    def test_finalize_without_server_reply_still_finishes_cleanly(self):
        ws = _FakeWS()
        worker, events, _calls = self._make_worker(
            ws, finalize_timeout=0.2
        )
        worker.start()
        self.assertTrue(self._wait_until(lambda: events["connected"] == 1))
        worker.request_stop()
        self.assertTrue(self._wait_until(lambda: worker.isFinished(), 4.0))
        worker.wait(2000)
        types = [c.get("type") for c in ws.controls()]
        self.assertIn("Finalize", types)
        self.assertIn("CloseStream", types)
        self.assertEqual(events["errors"], [])

    def test_empty_final_clears_interim_line(self):
        ws = _FakeWS()
        worker, events, _calls = self._make_worker(ws)
        worker.start()
        try:
            self.assertTrue(self._wait_until(lambda: events["connected"] == 1))
            ws.push(_results("temporary words"))
            self.assertTrue(
                self._wait_until(lambda: events["partials"] == ["temporary words"])
            )
            ws.push(_results("", is_final=True))
            self.assertTrue(self._wait_until(lambda: events["partials"][-1] == ""))
            worker.request_stop()
            worker.abort()
            self.assertTrue(self._wait_until(lambda: worker.isFinished()))
        finally:
            worker.abort()
            worker.wait(2000)

    def test_error_message_from_server_is_reported(self):
        ws = _FakeWS()
        worker, events, _calls = self._make_worker(ws)
        worker.start()
        self.assertTrue(self._wait_until(lambda: events["connected"] == 1))
        ws.push({"type": "Error", "description": "Deepgram stream quota exceeded"})
        self.assertTrue(self._wait_until(lambda: worker.isFinished()))
        worker.wait(2000)
        self.assertEqual(events["errors"], ["Deepgram stream quota exceeded"])

    def test_connection_failure_is_reported_without_key(self):
        def connector(api_key, url):
            raise CloudError(
                "Deepgram rejected the API key (401). Check the key in Settings."
            )

        worker = CloudLiveWorker(KEY, connector=connector)
        errors = []
        connected = []
        worker.failed.connect(errors.append)
        worker.connected.connect(lambda: connected.append(True))
        worker.start()
        self.assertTrue(self._wait_until(lambda: worker.isFinished()))
        worker.wait(2000)
        self.assertEqual(connected, [])
        self.assertEqual(len(errors), 1)
        self.assertIn("rejected the API key (401)", errors[0])
        self.assertNotIn(KEY, errors[0])

    def test_open_stream_uses_header_and_friendly_errors(self):
        ws = _FakeWS()
        url = build_stream_url(WordList(terms=["Priya"]))
        with patch("websocket.create_connection", return_value=ws) as create:
            result = cloud.open_stream(KEY, url)
        self.assertIs(result, ws)
        args, kwargs = create.call_args
        self.assertEqual(args[0], url)
        self.assertEqual(kwargs["header"], [f"Authorization: Token {KEY}"])
        self.assertTrue(kwargs["enable_multithread"])
        self.assertEqual(ws.timeout, 0.25)
        self.assertNotIn(KEY, args[0])

        class BadStatus(Exception):
            status_code = 401

        with patch(
            "websocket.create_connection", side_effect=BadStatus("handshake 401")
        ):
            with self.assertRaises(CloudError) as caught:
                cloud.open_stream(KEY, url)
        self.assertIn("API key", str(caught.exception))
        self.assertIn("401", str(caught.exception))
        self.assertNotIn(KEY, str(caught.exception))

        with patch(
            "websocket.create_connection", side_effect=OSError("no network")
        ):
            with self.assertRaises(CloudError) as caught:
                cloud.open_stream(KEY, url)
        self.assertIn("Could not reach Deepgram", str(caught.exception))
        self.assertNotIn(KEY, str(caught.exception))

    def test_worker_requires_a_key(self):
        with self.assertRaises(ValueError):
            CloudLiveWorker("   ")

    def test_second_pass_worker_cancel_aborts_cloud_request(self):
        class Engine:
            cancelled = False

            def abort(self):
                self.cancelled = True

            def transcribe_second_pass(self, *args, **kwargs):
                self.cancelled = True
                return []

        engine = Engine()
        worker = SecondPassWorker(
            engine, Path("recording.wav"), WordList(), time.time()
        )
        worker.cancel()
        self.assertTrue(engine.cancelled)


# ======================================================================
# Settings dialog and main window with fake cloud replies
# ======================================================================
@unittest.skipUnless(HAVE_QT, "PySide6 not installed")
class CloudDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.paths = _make_paths(Path(self._td.name))
        self.store = history.MeetingStore(self.paths.history_db)

    def tearDown(self):
        self._td.cleanup()

    def test_offline_is_default_and_dialog_shows_cloud_choice_and_notice(self):
        dlg = ui_dialogs.SettingsDialog(
            AppSettings(theme=THEME_LIGHT), self.paths, self.store
        )
        self.assertTrue(dlg.offline_radio.isChecked())
        self.assertFalse(dlg.cloud_radio.isChecked())
        self.assertEqual(dlg.result_settings().transcription_mode, MODE_OFFLINE)
        self.assertEqual(dlg.api_key_edit.echoMode(), QLineEdit.EchoMode.Password)
        self.assertEqual(dlg.cloud_notice.text(), ui_dialogs.CLOUD_NOTICE)
        self.assertIn("audio is sent to Deepgram", dlg.cloud_notice.text())
        self.assertIn("Tell participants", dlg.cloud_notice.text())
        labels = [label.text() for label in dlg.findChildren(type(dlg.cloud_notice))]
        self.assertTrue(
            any("tiny.en" in text for text in labels),
            "offline fast-live hint should still be present",
        )
        self.assertEqual(dlg.key_error_label.text(), "")
        self.assertTrue(dlg.key_error_label.isHidden())

    def test_cloud_without_key_is_refused_inline(self):
        dlg = ui_dialogs.SettingsDialog(
            AppSettings(theme=THEME_LIGHT), self.paths, self.store
        )
        dlg.cloud_radio.setChecked(True)
        dlg.accept()
        self.assertNotEqual(dlg.result(), QDialog.Accepted)
        self.assertFalse(dlg.key_error_label.isHidden())
        self.assertIn("Enter a Deepgram API key", dlg.key_error_label.text())
        self.assertFalse(self.paths.api_key_file.exists())
        # Choosing Offline again accepts without a key.
        dlg.offline_radio.setChecked(True)
        dlg.accept()
        self.assertEqual(dlg.result(), QDialog.Accepted)
        self.assertEqual(dlg.result_settings().transcription_mode, MODE_OFFLINE)

    @unittest.skipUnless(os.name == "nt", "DPAPI is Windows-only")
    def test_cloud_with_key_saves_key_encrypted_and_returns_cloud_mode(self):
        dlg = ui_dialogs.SettingsDialog(
            AppSettings(theme=THEME_LIGHT), self.paths, self.store
        )
        dlg.cloud_radio.setChecked(True)
        dlg.api_key_edit.setText("  " + KEY + "  ")
        self.assertIn("new key will be saved", dlg.key_status_label.text())
        # Show/Hide toggles the password masking for what is being typed.
        self.assertTrue(dlg.key_toggle_btn.isEnabled())
        dlg.key_toggle_btn.click()
        self.assertEqual(dlg.api_key_edit.echoMode(), QLineEdit.EchoMode.Normal)
        dlg.key_toggle_btn.click()
        self.assertEqual(dlg.api_key_edit.echoMode(), QLineEdit.EchoMode.Password)

        dlg.accept()
        self.assertEqual(dlg.result(), QDialog.Accepted)
        self.assertEqual(dlg.api_key_edit.text(), "")
        self.assertTrue(self.paths.api_key_file.exists())
        raw = self.paths.api_key_file.read_bytes()
        self.assertNotIn(KEY.encode("utf-8"), raw)
        self.assertEqual(secrets.load_api_key(self.paths.api_key_file), KEY)
        result = dlg.result_settings()
        self.assertEqual(result.transcription_mode, MODE_CLOUD)
        self.assertEqual(result.theme, THEME_LIGHT)

    def test_bad_key_shows_error_and_does_not_accept(self):
        dlg = ui_dialogs.SettingsDialog(
            AppSettings(theme=THEME_LIGHT), self.paths, self.store
        )
        dlg.cloud_radio.setChecked(True)
        dlg.api_key_edit.setText("key with spaces")
        dlg.accept()
        self.assertNotEqual(dlg.result(), QDialog.Accepted)
        self.assertIn("without spaces", dlg.key_error_label.text())
        self.assertFalse(self.paths.api_key_file.exists())

    def test_key_save_failure_is_explained(self):
        dlg = ui_dialogs.SettingsDialog(
            AppSettings(theme=THEME_LIGHT), self.paths, self.store
        )
        dlg.cloud_radio.setChecked(True)
        dlg.api_key_edit.setText(KEY)
        with patch(
            "ui.dialogs.save_api_key",
            side_effect=SecretStoreError("Could not save the API key: disk full"),
        ):
            dlg.accept()
        self.assertNotEqual(dlg.result(), QDialog.Accepted)
        self.assertIn("disk full", dlg.key_error_label.text())
        self.assertFalse(self.paths.api_key_file.exists())

    @unittest.skipUnless(os.name == "nt", "DPAPI is Windows-only")
    def test_saved_key_can_be_removed_only_after_save_and_checked(self):
        secrets.save_api_key(self.paths.api_key_file, KEY)
        dlg = ui_dialogs.SettingsDialog(
            AppSettings(theme=THEME_LIGHT), self.paths, self.store
        )
        self.assertFalse(dlg.remove_key_btn.isHidden())
        self.assertIn("encrypted", dlg.key_status_label.text())
        # Pending removal is not applied until Save is pressed.
        dlg.remove_key_btn.click()
        self.assertEqual(dlg.remove_key_btn.text(), "Keep saved key")
        self.assertIn("removed when you press Save", dlg.key_status_label.text())
        self.assertTrue(self.paths.api_key_file.exists())
        # Cloud mode with the key pending removal and nothing typed is refused,
        # and the key file must still be there.
        dlg.cloud_radio.setChecked(True)
        dlg.accept()
        self.assertNotEqual(dlg.result(), QDialog.Accepted)
        self.assertIn("Enter a Deepgram API key", dlg.key_error_label.text())
        self.assertTrue(self.paths.api_key_file.exists())
        # Switching to Offline and saving removes the key.
        dlg.offline_radio.setChecked(True)
        dlg.accept()
        self.assertEqual(dlg.result(), QDialog.Accepted)
        self.assertFalse(self.paths.api_key_file.exists())
        self.assertEqual(secrets.load_api_key(self.paths.api_key_file), "")

    @unittest.skipUnless(os.name == "nt", "DPAPI is Windows-only")
    def test_existing_cloud_setting_is_shown_checked(self):
        secrets.save_api_key(self.paths.api_key_file, KEY)
        settings = AppSettings(
            theme=THEME_DARK, welcome_seen=True, transcription_mode=MODE_CLOUD
        )
        dlg = ui_dialogs.SettingsDialog(settings, self.paths, self.store)
        self.assertTrue(dlg.cloud_radio.isChecked())
        self.assertTrue(dlg.dark_radio.isChecked())
        self.assertEqual(dlg.result_settings(), settings)


# ---------------------------------------------------------------- fakes
class _FakeTranscriber:
    def __init__(self):
        self.loaded = False
        self.chunk_calls: list = []
        self.second_pass_calls: list = []
        self.second_pass_result = [
            TranscriptSegment(0.0, 2.0, "improved hello"),
            TranscriptSegment(2.0, 4.0, "second line"),
        ]

    def load(self):
        time.sleep(0.01)
        self.loaded = True

    def transcribe_chunk(self, audio, words=None):
        self.chunk_calls.append((audio, words))
        return ["hello world"]

    def transcribe_second_pass(
        self, audio_path, words=None, *, cancel_event=None, on_progress=None
    ):
        self.second_pass_calls.append((Path(audio_path), words))
        for pct in (25, 60):
            if on_progress is not None:
                on_progress(pct)
            if cancel_event is not None and cancel_event.is_set():
                raise SecondPassCancelled()
        if cancel_event is not None and cancel_event.is_set():
            raise SecondPassCancelled()
        return list(self.second_pass_result)


if HAVE_QT:

    class _FakeCapture(QThread):
        started_ok = Signal(list)
        chunk_ready = Signal(object)
        level_changed = Signal(float)
        warning = Signal(str)
        error = Signal(str)
        finished_ok = Signal(object)

        def __init__(self, recording_path=None, parent=None, **kwargs):
            super().__init__(parent)
            self.recording_path = recording_path
            self.stop_requested = False
            self._stop = threading.Event()

        def request_stop(self):
            self.stop_requested = True
            self._stop.set()

        def force_close(self):
            self._stop.set()

        def answer_warning(self, mic_only):
            pass

        def run(self):
            self.started_ok.emit(["microphone (you)"])
            self._stop.wait(5)
            self.finished_ok.emit(None)


    class _FakeCloud(QThread):
        connected = Signal()
        partial_line = Signal(str)
        final_line = Signal(str)
        failed = Signal(str)

        instances: list = []
        on_stop_lines: list = ["goodbye from cloud"]

        def __init__(self, api_key, words=None, parent=None, **kwargs):
            super().__init__(parent)
            self.api_key = api_key
            self.words = words
            self.submitted: list = []
            self.words_updates: list = []
            self.stop_called = False
            self.aborted = False
            self._go = threading.Event()
            type(self).instances.append(self)

        def submit(self, audio):
            self.submitted.append(np.array(audio, copy=True))

        def set_words(self, words):
            self.words_updates.append(words)

        def request_stop(self):
            self.stop_called = True
            self._go.set()

        def abort(self):
            self.aborted = True
            self._go.set()

        def run(self):
            self.connected.emit()
            self._go.wait(10)
            if not self.aborted:
                for line in list(type(self).on_stop_lines):
                    self.final_line.emit(line)


@unittest.skipUnless(HAVE_QT, "PySide6 not installed")
class CloudMainWindowTests(unittest.TestCase):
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
        _FakeCloud.instances = []
        _FakeCloud.on_stop_lines = ["goodbye from cloud"]
        self.fake = _FakeTranscriber()
        self.window = None

    def tearDown(self):
        win = self.window
        if win is not None:
            win.close()
        self.app.processEvents()
        self._env.stop()
        self._td.cleanup()

    def _make_window(self, settings: AppSettings):
        self.window = MainWindow(self.paths, settings, transcriber=self.fake)
        self.assertTrue(self._wait_until(lambda: self.window._state == STATE_READY))
        return self.window

    def _wait_until(self, predicate, timeout=6.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.app.processEvents()
            if predicate():
                return True
            time.sleep(0.01)
        self.app.processEvents()
        return bool(predicate())

    def _patch_workers(self):
        return (
            patch.object(ui_main_window, "CaptureWorker", _FakeCapture),
            patch.object(ui_main_window, "CloudLiveWorker", _FakeCloud),
        )

    # -------------------------------------------------------- mode display
    def test_offline_default_shows_local_badge_and_hides_cloud_notice(self):
        win = self._make_window(AppSettings(theme=THEME_LIGHT))
        self.assertEqual(win.mode_badge.text(), "100% local  ·  Offline")
        self.assertIn("everything stays on this PC", win.header_subtitle.text())
        self.assertTrue(win.cloud_notice.isHidden())
        self.assertNotIn("Deepgram", win.model_status.text())

    @unittest.skipUnless(os.name == "nt", "DPAPI is Windows-only")
    def test_settings_switch_shows_cloud_notice_badge_and_model_status(self):
        secrets.save_api_key(self.paths.api_key_file, KEY)
        win = self._make_window(AppSettings(theme=THEME_LIGHT))

        class ToCloud:
            def __init__(self, *args, **kwargs):
                pass

            def exec(self):
                return QDialog.Accepted

            def result_settings(self):
                return AppSettings(
                    theme=THEME_LIGHT, transcription_mode=MODE_CLOUD
                )

        with patch("ui.main_window.SettingsDialog", ToCloud):
            win.settings_btn.click()
        self.assertEqual(win._settings.transcription_mode, MODE_CLOUD)
        self.assertTrue(AppSettings.load(self.paths.settings_file).transcription_mode == MODE_CLOUD)
        self.assertEqual(win.mode_badge.text(), "Cloud  ·  Deepgram Nova-3")
        self.assertFalse(win.cloud_notice.isHidden())
        self.assertEqual(win.cloud_notice.text(), ui_dialogs.CLOUD_NOTICE)
        self.assertIn("Deepgram", win.model_status.text())
        self.assertIn("Cloud", win.model_status.text())
        self.assertIn("Cloud mode is on", win.toast.message())
        self.assertNotIn(KEY, win._last_status)
        self.assertNotIn(KEY, win.toast.message())

        class ToOffline:
            def __init__(self, *args, **kwargs):
                pass

            def exec(self):
                return QDialog.Accepted

            def result_settings(self):
                return AppSettings(theme=THEME_LIGHT, transcription_mode=MODE_OFFLINE)

        with patch("ui.main_window.SettingsDialog", ToOffline):
            win.settings_btn.click()
        self.assertEqual(win._settings.transcription_mode, MODE_OFFLINE)
        self.assertEqual(win.mode_badge.text(), "100% local  ·  Offline")
        self.assertTrue(win.cloud_notice.isHidden())
        self.assertEqual(win.model_status.text(), "Model loaded")
        self.assertNotIn("Deepgram", win.model_status.text())
        self.assertIn("Offline mode is on", win.toast.message())

    def test_cloud_mode_selected_without_key_stays_offline_and_explains(self):
        win = self._make_window(AppSettings(theme=THEME_LIGHT))

        class CloudNoKey:
            def __init__(self, *args, **kwargs):
                pass

            def exec(self):
                return QDialog.Accepted

            def result_settings(self):
                return AppSettings(
                    theme=THEME_LIGHT, transcription_mode=MODE_CLOUD
                )

        with patch("ui.main_window.SettingsDialog", CloudNoKey):
            win.settings_btn.click()
        self.assertEqual(win._settings.transcription_mode, MODE_OFFLINE)
        self.assertEqual(win.mode_badge.text(), "100% local  ·  Offline")
        self.assertIn("Cloud mode needs a Deepgram API key", win.toast.message())
        self.assertIn("Offline mode stays on", win._last_status)
        self.assertTrue(win.cloud_notice.isHidden())

    # ------------------------------------------------------ live cloud flow
    @unittest.skipUnless(os.name == "nt", "DPAPI is Windows-only")
    def test_cloud_live_partial_final_stop_and_history(self):
        secrets.save_api_key(self.paths.api_key_file, KEY)
        win = self._make_window(
            AppSettings(theme=THEME_LIGHT, transcription_mode=MODE_CLOUD)
        )
        self.assertFalse(win.cloud_notice.isHidden())
        self.assertIn("Cloud", win.model_status.text())
        win.term_input.setText("Priya")
        win.add_term_btn.click()
        win.wrong_input.setText("caren")
        win.right_input.setText("Karen")
        win.add_corr_btn.click()

        capture_patch, cloud_patch = self._patch_workers()
        with capture_patch, cloud_patch:
            win._start_listening()
            self.assertTrue(self._wait_until(lambda: bool(_FakeCloud.instances)))
            cloud_worker = _FakeCloud.instances[0]
            self.assertEqual(cloud_worker.api_key, KEY)
            self.assertEqual(list(cloud_worker.words.terms), ["Priya"])
            self.assertEqual(cloud_worker.words.corrections, {"caren": "Karen"})
            self.assertEqual(win._state, STATE_LISTENING)
            self.assertTrue(win._session_cloud)
            self.assertIn("Listening · Cloud", win.windowTitle())
            self.assertIn("Cloud mode", win._last_status)
            self.assertIn("audio is sent to Deepgram", win._last_status)
            self.assertTrue(self._wait_until(lambda: cloud_worker.isRunning()))

            # Audio slices go to the cloud worker, not the local model.
            chunk = np.ones(3200, dtype=np.float32)
            win._on_chunk(chunk)
            self.assertTrue(
                self._wait_until(lambda: len(cloud_worker.submitted) == 1)
            )
            self.assertEqual(len(cloud_worker.submitted[0]), 3200)
            self.assertEqual(self.fake.chunk_calls, [])

            # Interim line appears and is replaced in place as words change.
            cloud_worker.partial_line.emit("hello caren")
            self.assertTrue(
                self._wait_until(
                    lambda: "hello caren" in win.transcript.toPlainText()
                )
            )
            cloud_worker.partial_line.emit("hello caren welco")
            self.assertTrue(
                self._wait_until(
                    lambda: "welco" in win.transcript.toPlainText()
                )
            )
            text = win.transcript.toPlainText()
            self.assertEqual(text.count("hello caren"), 1)
            self.assertNotIn("welco\n", text)
            self.assertEqual(win._live_lines, [])
            self.assertFalse(win.clear_btn.isEnabled())

            # Final line replaces the interim line and is saved to history.
            cloud_worker.final_line.emit("hello caren welcome")
            self.assertTrue(
                self._wait_until(
                    lambda: len(win._live_lines) == 1
                    and win._current_meeting_id is not None
                )
            )
            self.assertRegex(
                win._live_lines[0], r"^\[\d\d:\d\d:\d\d\] hello caren welcome$"
            )
            self.assertEqual(win.transcript.toPlainText(), win._live_lines[0])
            self.assertIsNotNone(win._current_meeting_id)

            # Adding an approved term updates the live stream too.
            win.term_input.setText("Roadmap")
            win.add_term_btn.click()
            self.assertTrue(cloud_worker.words_updates)
            self.assertEqual(
                list(cloud_worker.words_updates[-1].terms), ["Priya", "Roadmap"]
            )

            # Interim after final adds a second provisional line below.
            cloud_worker.partial_line.emit("one more thing")
            self.assertTrue(
                self._wait_until(
                    lambda: win.transcript.toPlainText().count("\n") == 1
                )
            )
            # Stop: capture stops, cloud finalizes, interim is replaced.
            win._stop_listening()
            self.assertTrue(
                self._wait_until(lambda: win._state == STATE_READY)
            )
            self.assertTrue(cloud_worker.stop_called)
            self.assertFalse(win._session_cloud)
            self.assertEqual(len(win._live_lines), 2)
            self.assertIn("goodbye from cloud", win._live_lines[1])
            self.assertNotIn("one more thing", win.transcript.toPlainText())
            self.assertEqual(win.transcript.toPlainText(), "\n".join(win._live_lines))
            self.assertIn("Stopped. Transcript updated", win._last_status)
            meeting = win._store.get_meeting(win._current_meeting_id)
            self.assertIn("hello caren welcome", meeting.transcript)
            self.assertIn("goodbye from cloud", meeting.transcript)
            # The key never appears anywhere user-visible.
            self.assertNotIn(KEY, win.transcript.toPlainText())
            self.assertNotIn(KEY, win._last_status)
            self.assertNotIn(KEY, win.toast.message())

    def test_cloud_missing_key_starts_offline_with_explanation(self):
        win = self._make_window(
            AppSettings(theme=THEME_LIGHT, transcription_mode=MODE_CLOUD)
        )
        self.assertEqual(win.mode_badge.text(), "Cloud  ·  API key needed")
        self.assertIn("Cloud key needed", win.model_status.text())
        capture_patch, cloud_patch = self._patch_workers()
        with capture_patch, cloud_patch:
            with patch.object(ui_main_window, "CaptureWorker", _FakeCapture):
                win._start_listening()
                self.assertTrue(self._wait_until(lambda: win._state == STATE_LISTENING))
                self.assertFalse(win._session_cloud)
                self.assertEqual(_FakeCloud.instances, [])
                self.assertIn("needs a Deepgram API key", win._last_status)
                self.assertIn("Started in Offline mode", win._last_status)
                self.assertIn("No Deepgram API key", win.toast.message())
                win._on_chunk(np.ones(1600, dtype=np.float32))
                self.assertTrue(
                    self._wait_until(lambda: len(self.fake.chunk_calls) == 1)
                )
                win._stop_listening()
                self.assertTrue(
                    self._wait_until(lambda: win._state == STATE_READY)
                )
                self.assertIn("hello world", win.transcript.toPlainText())

    @unittest.skipUnless(os.name == "nt", "DPAPI is Windows-only")
    def test_cloud_failure_clears_interim_and_switches_to_offline_backup(self):
        secrets.save_api_key(self.paths.api_key_file, KEY)
        win = self._make_window(
            AppSettings(theme=THEME_LIGHT, transcription_mode=MODE_CLOUD)
        )
        capture_patch, cloud_patch = self._patch_workers()
        with capture_patch, cloud_patch:
            win._start_listening()
            self.assertTrue(self._wait_until(lambda: bool(_FakeCloud.instances)))
            cloud_worker = _FakeCloud.instances[0]
            self.assertTrue(self._wait_until(lambda: cloud_worker.isRunning()))
            cloud_worker.partial_line.emit("half a sentence")
            self.assertTrue(
                self._wait_until(
                    lambda: "half a sentence" in win.transcript.toPlainText()
                )
            )
            cloud_worker.final_line.emit("first cloud line")
            self.assertTrue(
                self._wait_until(lambda: len(win._live_lines) == 1)
            )
            cloud_worker.partial_line.emit("broken interim")
            self.assertTrue(
                self._wait_until(
                    lambda: "broken interim" in win.transcript.toPlainText()
                )
            )

            cloud_worker.failed.emit(
                "Deepgram rejected the API key (401). Check the key in Settings."
            )
            self.assertTrue(
                self._wait_until(lambda: not win._session_cloud)
            )
            self.assertNotIn("broken interim", win.transcript.toPlainText())
            self.assertEqual(win.transcript.toPlainText(), win._live_lines[0])
            self.assertIn("Cloud captions stopped", win._last_status)
            self.assertIn("rejected the API key (401)", win._last_status)
            self.assertIn("Switched to Offline mode", win._last_status)
            self.assertIn("Cloud unavailable", win.toast.message())
            self.assertNotIn(KEY, win._last_status)

            # Capture is still running; new audio now goes to the local model.
            win._on_chunk(np.ones(1600, dtype=np.float32))
            self.assertTrue(
                self._wait_until(lambda: len(self.fake.chunk_calls) == 1)
            )
            self.assertEqual(len(cloud_worker.submitted), 0)
            # Late cloud lines are ignored after falling back.
            cloud_worker.final_line.emit("late cloud text")
            self.app.processEvents()
            self.assertNotIn("late cloud text", win.transcript.toPlainText())

            win._stop_listening()
            self.assertTrue(
                self._wait_until(lambda: win._state == STATE_READY)
            )
            self.assertIn("first cloud line", win.transcript.toPlainText())
            self.assertIn("hello world", win.transcript.toPlainText())
            self.assertIn("Stopped. Transcript updated", win._last_status)

    @unittest.skipUnless(os.name == "nt", "DPAPI is Windows-only")
    def test_cloud_failure_during_finalize_still_finishes_with_offline(self):
        secrets.save_api_key(self.paths.api_key_file, KEY)
        win = self._make_window(
            AppSettings(theme=THEME_LIGHT, transcription_mode=MODE_CLOUD)
        )
        capture_patch, cloud_patch = self._patch_workers()
        with capture_patch, cloud_patch:
            win._start_listening()
            self.assertTrue(self._wait_until(lambda: bool(_FakeCloud.instances)))
            cloud_worker = _FakeCloud.instances[0]
            self.assertTrue(self._wait_until(lambda: cloud_worker.isRunning()))
            cloud_worker.final_line.emit("already saved")
            self.assertTrue(
                self._wait_until(lambda: len(win._live_lines) == 1)
            )
            cloud_worker.partial_line.emit("tail words")
            self.assertTrue(
                self._wait_until(
                    lambda: "tail words" in win.transcript.toPlainText()
                )
            )
            # Stop request goes out, but the cloud stream fails before finalizing.
            _FakeCloud.on_stop_lines = []
            win._stop_listening()
            self.assertTrue(
                self._wait_until(lambda: win._state == "finishing")
            )
            cloud_worker.failed.emit("Deepgram took too long to answer.")
            self.assertTrue(
                self._wait_until(lambda: win._state == STATE_READY)
            )
            self.assertIn("already saved", win.transcript.toPlainText())
            self.assertNotIn("tail words", win.transcript.toPlainText())
            self.assertEqual(len(win._live_lines), 1)
            self.assertIn("Switched to Offline mode", win._last_status)
            self.assertIn("Stopped. Transcript updated", win._last_status)

    # ------------------------------------------------------ cloud Second Pass
    def _add_meeting_with_recording(self, win, title="Weekly"):
        wav = self.paths.recordings_dir / f"{title}.wav"
        wav.write_bytes(b"RIFFfake")
        meeting = win._store.add_meeting(
            title,
            created_at=time.time() - 600,
            duration_seconds=60,
            recording_path=str(wav),
            transcript="[old] live text",
        )
        win._refresh_history(select_id=meeting.id)
        return meeting, wav

    def test_cloud_second_pass_missing_key_uses_offline_and_explains(self):
        win = self._make_window(
            AppSettings(theme=THEME_LIGHT, transcription_mode=MODE_CLOUD)
        )
        meeting, _wav = self._add_meeting_with_recording(win)
        win._start_second_pass()
        self.assertTrue(
            self._wait_until(lambda: win._second_pass_worker is None)
        )
        self.assertEqual(len(self.fake.second_pass_calls), 1)
        self.assertIn("No Deepgram API key", win._last_status)
        updated = win._store.get_meeting(meeting.id)
        self.assertIn("improved hello", updated.transcript)
        self.assertTrue(updated.second_pass_done)

    @unittest.skipUnless(os.name == "nt", "DPAPI is Windows-only")
    def test_cloud_second_pass_formats_speaker_labels(self):
        secrets.save_api_key(self.paths.api_key_file, KEY)
        win = self._make_window(
            AppSettings(theme=THEME_LIGHT, transcription_mode=MODE_CLOUD)
        )
        meeting, _wav = self._add_meeting_with_recording(win)
        calls = []

        class FakeCloudEngine:
            def __init__(self, api_key):
                calls.append(api_key)

            def transcribe_second_pass(
                self, audio_path, words=None, *, cancel_event=None, on_progress=None
            ):
                if on_progress:
                    on_progress(50)
                return [
                    TranscriptSegment(0.0, 1.0, "Hello all", speaker=0),
                    TranscriptSegment(1.0, 2.0, "Hi Priya", speaker=1),
                ]

        with patch.object(ui_main_window, "DeepgramClient", FakeCloudEngine):
            win._start_second_pass()
            self.assertTrue(
                self._wait_until(lambda: win._second_pass_worker is None)
            )
        self.assertEqual(calls, [KEY])
        self.assertEqual(self.fake.second_pass_calls, [])
        updated = win._store.get_meeting(meeting.id)
        self.assertIn("Speaker 1: Hello all", updated.transcript)
        self.assertIn("Speaker 2: Hi Priya", updated.transcript)
        self.assertTrue(updated.second_pass_done)

    @unittest.skipUnless(os.name == "nt", "DPAPI is Windows-only")
    def test_cloud_second_pass_failure_auto_retries_offline(self):
        secrets.save_api_key(self.paths.api_key_file, KEY)
        win = self._make_window(
            AppSettings(theme=THEME_LIGHT, transcription_mode=MODE_CLOUD)
        )
        meeting, _wav = self._add_meeting_with_recording(win)
        cloud_calls = []

        class FailingCloudEngine:
            def __init__(self, api_key):
                cloud_calls.append(api_key)

            def transcribe_second_pass(
                self, audio_path, words=None, *, cancel_event=None, on_progress=None
            ):
                raise CloudError(
                    "Deepgram says there is no credit left on this account (402)."
                )

        with patch.object(ui_main_window, "DeepgramClient", FailingCloudEngine):
            win._start_second_pass()
            self.assertTrue(
                self._wait_until(lambda: win._second_pass_worker is None, 8.0)
            )
        self.assertEqual(cloud_calls, [KEY])
        # Offline Second Pass ran as the backup.
        self.assertEqual(len(self.fake.second_pass_calls), 1)
        updated = win._store.get_meeting(meeting.id)
        self.assertIn("improved hello", updated.transcript)
        self.assertTrue(updated.second_pass_done)
        # The explanation is kept in the status bar (not overwritten).
        self.assertIn("Cloud Second Pass failed", win._last_status)
        self.assertIn("no credit left", win._last_status)
        self.assertIn("Using Offline Second Pass", win._last_status)
        self.assertIn("Cloud Second Pass failed", win.toast.message())
        self.assertNotIn(KEY, win._last_status)


if __name__ == "__main__":
    unittest.main()
