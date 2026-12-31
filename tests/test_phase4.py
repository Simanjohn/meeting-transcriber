"""Tests for Phase 4 polish: screen fit, state title, recording note, focus."""

from __future__ import annotations

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

APP_ROOT = Path(__file__).resolve().parents[1]
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from core import history, paths as core_paths  # noqa: E402
from core.settings import THEME_DARK, THEME_LIGHT, AppSettings  # noqa: E402
from core.transcriber import TranscriptSegment  # noqa: E402

try:
    from PySide6.QtCore import QPoint, QRect  # noqa: E402
    from PySide6.QtWidgets import QApplication, QDialog  # noqa: E402

    from ui import theme as ui_theme  # noqa: E402
    from ui import workers as ui_workers  # noqa: E402
    from ui.main_window import (  # noqa: E402
        MIN_WINDOW_HEIGHT,
        MIN_WINDOW_WIDTH,
        STATE_ERROR,
        STATE_FINISHING,
        STATE_LISTENING,
        STATE_READY,
        WINDOW_TITLE,
        MainWindow,
        _history_item_text,
        centered_position,
        fit_window_size,
        recording_exists,
    )
    from ui.workers import TranscribeWorker  # noqa: E402

    HAVE_QT = True
except Exception:  # pragma: no cover - system Python without PySide6
    HAVE_QT = False


class FakeTranscriber:
    def load(self) -> None:
        time.sleep(0.01)

    def transcribe_chunk(self, audio, words=None):
        return ["hello"]

    def transcribe_second_pass(
        self, audio_path, words=None, *, cancel_event=None, on_progress=None
    ):
        return [TranscriptSegment(0.0, 1.0, "improved")]


# ======================================================================
# Pure helpers (no QApplication needed)
# ======================================================================
@unittest.skipUnless(HAVE_QT, "PySide6 not installed (run with .venv\\Scripts\\python.exe)")
class WindowFitTests(unittest.TestCase):
    def test_fit_window_size_on_common_screens(self):
        # Big desktop: preferred size, no bigger than the defaults.
        self.assertEqual(fit_window_size(2560, 1400), (1160, 700))
        # 1920x1080 at 150% Windows scaling (~1280x680 logical work area):
        # must stay inside the work area instead of hiding under the taskbar.
        self.assertEqual(fit_window_size(1280, 680), (1160, 624))
        # 1366x768 laptop at 100% (taskbar takes ~40 px).
        self.assertEqual(fit_window_size(1366, 728), (1160, 672))
        # Never smaller than the usable minimum layout.
        self.assertEqual(
            fit_window_size(800, 500), (MIN_WINDOW_WIDTH, MIN_WINDOW_HEIGHT)
        )
        for avail in ((1920, 1100), (1280, 680), (1024, 560), (640, 400)):
            w, h = fit_window_size(*avail)
            self.assertGreaterEqual(w, MIN_WINDOW_WIDTH)
            self.assertGreaterEqual(h, MIN_WINDOW_HEIGHT)
            self.assertLessEqual(w, 1160)
            self.assertLessEqual(h, 700)

    def test_centered_position(self):
        self.assertEqual(centered_position(0, 0, 1280, 680, 1160, 624), (60, 28))
        self.assertEqual(centered_position(100, 50, 1280, 680, 1160, 624), (160, 78))
        # Small screen: clamped to the top-left, never negative / off-screen.
        self.assertEqual(centered_position(0, 0, 800, 500, 980, 620), (0, 0))

    def test_recording_exists_handles_empty_and_missing(self):
        self.assertFalse(recording_exists(None))
        self.assertFalse(recording_exists(""))
        self.assertFalse(recording_exists(r"C:\definitely\not\here\a.wav"))
        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "a.wav"
            wav.write_bytes(b"RIFF")
            self.assertTrue(recording_exists(str(wav)))

    def test_history_item_text_marks_recording_state(self):
        base = dict(
            id=1,
            title="Sync",
            created_at=1700000000.0,
            updated_at=1700000000.0,
            duration_seconds=65.0,
            transcript="text",
            live_transcript="text",
        )
        no_rec = history.Meeting(**base, recording_path=None, second_pass_done=False)
        self.assertIn("Sync\n", _history_item_text(no_rec))
        self.assertIn("no recording", _history_item_text(no_rec))

        missing = history.Meeting(
            **base, recording_path=r"C:\gone\a.wav", second_pass_done=False
        )
        self.assertIn("recording missing", _history_item_text(missing))

        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "a.wav"
            wav.write_bytes(b"RIFF")
            present = history.Meeting(
                **base, recording_path=str(wav), second_pass_done=False
            )
            text = _history_item_text(present)
            self.assertNotIn("missing", text)
            self.assertNotIn("no recording", text)

            improved = history.Meeting(
                **base, recording_path=str(wav), second_pass_done=True
            )
            self.assertIn("Second Pass \u2713", _history_item_text(improved))


# ======================================================================
# Main window polish
# ======================================================================
@unittest.skipUnless(HAVE_QT, "PySide6 not installed (run with .venv\\Scripts\\python.exe)")
class MainWindowPolishTests(unittest.TestCase):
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
        self.settings = AppSettings(theme=THEME_LIGHT)
        self.window = MainWindow(
            self.paths, self.settings, transcriber=FakeTranscriber()
        )
        self.assertTrue(self._wait_until(lambda: self.window._state == STATE_READY))

    def tearDown(self):
        try:
            self.window.close()
        finally:
            self.app.processEvents()
            self._env.stop()
            self._td.cleanup()

    def _wait_until(self, predicate, timeout: float = 5.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.app.processEvents()
            if predicate():
                return True
            time.sleep(0.01)
        self.app.processEvents()
        return bool(predicate())

    # -------------------------------------------------------- window fit
    def test_window_is_fitted_and_centred_in_available_area(self):
        class FakeScreen:
            def __init__(self, rect):
                self._rect = rect

            def availableGeometry(self):
                return self._rect

        class FakeApp:
            screen = FakeScreen(QRect(0, 0, 1280, 680))

            @classmethod
            def primaryScreen(cls):
                return cls.screen

            @staticmethod
            def instance():
                return QApplication.instance()

        win = None
        try:
            with patch("ui.main_window.QApplication", FakeApp):
                win = MainWindow(
                    self.paths, AppSettings(theme=THEME_LIGHT), transcriber=FakeTranscriber()
                )
            geo = win.geometry()
            self.assertEqual((geo.x(), geo.y()), (60, 28))
            self.assertEqual((geo.width(), geo.height()), (1160, 624))
            self.assertTrue(self._wait_until(lambda: win._state == STATE_READY))

            # Smaller screen: clamped to the top-left at the minimum size.
            win.close()
            self.app.processEvents()
            FakeApp.screen = FakeScreen(QRect(0, 0, 800, 500))
            with patch("ui.main_window.QApplication", FakeApp):
                win = MainWindow(
                    self.paths, AppSettings(theme=THEME_LIGHT), transcriber=FakeTranscriber()
                )
            geo = win.geometry()
            self.assertEqual((geo.x(), geo.y()), (0, 0))
            self.assertEqual(
                (geo.width(), geo.height()), (MIN_WINDOW_WIDTH, MIN_WINDOW_HEIGHT)
            )
            self.assertTrue(self._wait_until(lambda: win._state == STATE_READY))
        finally:
            if win is not None:
                win.close()
                self.app.processEvents()

    # -------------------------------------------------------- window title
    def test_window_title_reflects_state_and_second_pass(self):
        win = self.window
        self.assertEqual(win.windowTitle(), WINDOW_TITLE)

        win._set_state(STATE_LISTENING)
        self.assertEqual(win.windowTitle(), f"{WINDOW_TITLE} \u2014 Listening")
        win._set_state(STATE_FINISHING)
        self.assertEqual(win.windowTitle(), f"{WINDOW_TITLE} \u2014 Finishing\u2026")
        win._set_state(STATE_ERROR)
        self.assertEqual(win.windowTitle(), f"{WINDOW_TITLE} \u2014 Not ready")
        win._set_state(STATE_READY)
        self.assertEqual(win.windowTitle(), WINDOW_TITLE)

        win._second_pass_worker = SimpleNamespace()
        win._second_pass_meeting = SimpleNamespace(title="Weekly")
        win._set_second_pass_busy(True)
        self.assertEqual(
            win.windowTitle(), f"{WINDOW_TITLE} \u2014 Second Pass 0%"
        )
        win._on_second_pass_progress(42)
        self.assertEqual(
            win.windowTitle(), f"{WINDOW_TITLE} \u2014 Second Pass 42%"
        )
        win._sp_cancelling = True
        win._update_window_title()
        self.assertEqual(
            win.windowTitle(), f"{WINDOW_TITLE} \u2014 Cancelling Second Pass\u2026"
        )
        # Clean up the stand-in worker before tearDown (closeEvent touches it).
        win._second_pass_worker = None
        win._second_pass_meeting = None
        win._sp_cancelling = False
        win._set_second_pass_busy(False)
        self.assertEqual(win.windowTitle(), WINDOW_TITLE)
        self.assertTrue(win.start_btn.isEnabled())

    # ------------------------------------------------------ recording note
    def test_recording_note_reflects_setting(self):
        win = self.window
        self.assertIn("get their agreement", win.capture_note.text())
        self.assertNotIn("Recording is off", win.capture_note.text())

        class OffDialog:
            def __init__(self, *args, **kwargs):
                pass

            def exec(self):
                return QDialog.Accepted

            def result_settings(self):
                return AppSettings(
                    theme=THEME_LIGHT, record_audio=False, retention_days=0
                )

        with patch("ui.main_window.SettingsDialog", OffDialog):
            win.settings_btn.click()
        self.assertFalse(self.settings.record_audio)
        self.assertIn("Recording is off", win.capture_note.text())
        self.assertIn("only the live transcript", win.capture_note.text())

        class OnDialog(OffDialog):
            def result_settings(self):
                return AppSettings(
                    theme=THEME_LIGHT, record_audio=True, retention_days=0
                )

        with patch("ui.main_window.SettingsDialog", OnDialog):
            win.settings_btn.click()
        self.assertTrue(self.settings.record_audio)
        self.assertIn("get their agreement", win.capture_note.text())
        self.assertNotIn("Recording is off", win.capture_note.text())

    # ----------------------------------------------------------- clear flow
    def test_clear_button_and_confirmation_for_saved_meeting(self):
        win = self.window
        self.assertFalse(win.clear_btn.isEnabled())

        win._session_wall_start = time.time() - 5.0
        win._on_lines_ready(["hello there"])
        self.assertTrue(win.clear_btn.isEnabled())
        self.assertIsNotNone(win._current_meeting_id)

        # While listening the transcript cannot be cleared from the button.
        win._set_state(STATE_LISTENING)
        self.assertFalse(win.clear_btn.isEnabled())
        win._clear_transcript()
        self.assertIn("Stop listening before clearing", win._last_status)
        self.assertEqual(len(win._live_lines), 1)

        win._set_state(STATE_READY)
        self.assertTrue(win.clear_btn.isEnabled())

        # Declining the confirmation keeps the transcript on screen.
        with patch.object(win, "_confirm_clear_transcript", return_value=False):
            win._clear_transcript()
        self.assertEqual(len(win._live_lines), 1)
        self.assertIsNotNone(win._current_meeting_id)

        with patch.object(win, "_confirm_clear_transcript", return_value=True) as ask:
            win._clear_transcript()
        ask.assert_called_once()
        self.assertEqual(win._live_lines, [])
        self.assertEqual(win.transcript.toPlainText(), "")
        self.assertIsNone(win._current_meeting_id)
        self.assertFalse(win.clear_btn.isEnabled())
        self.assertIn("saved meetings stay in History", win.toast.message())
        self.assertEqual(win.transcript_title.text(), "Transcript")

    def test_remove_buttons_need_a_selection(self):
        win = self.window
        win._show_sidebar_page(0)
        win.term_input.setText("Priya")
        win.add_term_btn.click()
        self.assertFalse(win.remove_term_btn.isEnabled())
        win.terms_list.setCurrentRow(0)
        self.assertTrue(win.remove_term_btn.isEnabled())
        win.remove_term_btn.click()
        self.assertFalse(win.remove_term_btn.isEnabled())

        win.wrong_input.setText("caren")
        win.right_input.setText("Karen")
        win.add_corr_btn.click()
        self.assertFalse(win.remove_corr_btn.isEnabled())
        win.corr_list.setCurrentRow(0)
        self.assertTrue(win.remove_corr_btn.isEnabled())
        win.remove_corr_btn.click()
        self.assertFalse(win.remove_corr_btn.isEnabled())

    # -------------------------------------------------------- focus styles
    def test_focus_styles_are_visible_in_both_themes(self):
        required = (
            "QPushButton#ghostButton:focus",
            "QPushButton#secondaryButton:focus",
            "QPushButton#primaryButton:focus",
            "QPushButton#tabButton:focus",
            "QPushButton#startButton:focus",
            "QPlainTextEdit#transcript:focus",
            "QListWidget:focus",
            "QDialog QPushButton:focus",
            "QMessageBox QPushButton:focus",
        )
        for theme in (THEME_LIGHT, THEME_DARK):
            qss = ui_theme.build_stylesheet(theme)
            for selector in required:
                self.assertIn(selector, qss, f"{selector} missing in {theme}")
            # Focus rings use the accent colour rather than a dotted default.
            self.assertNotIn("outline: none; border: 1px", qss)
            accent = ui_theme.PALETTES[theme]["accent"]
            self.assertIn(accent, qss)
        ui_theme.apply_theme(self.app, THEME_LIGHT)
        self.assertIn(
            "QPushButton#ghostButton:focus", self.app.styleSheet()
        )


# ======================================================================
# Fast live model (tiny.en) status and Settings toggle
# ======================================================================
class _LiveModelTranscriber:
    """Fake Transcriber exposing the same two-model attributes as the real one."""

    def __init__(self, *, fast_live: bool = True, tiny_available: bool = True):
        self.loaded = False
        self.fast_live = bool(fast_live)
        self.model_size = "base.en"
        self.live_model_size = "tiny.en"
        self.cpu_threads = 2
        self.fast_live_available = bool(tiny_available)
        self.fast_live_error = (
            None if tiny_available else "tiny.en is not cached locally"
        )
        self.fast_live_calls: list[bool] = []

    def load(self) -> None:
        self.loaded = True

    @property
    def fast_live_active(self) -> bool:
        return self.fast_live and self.fast_live_available

    @property
    def live_model_name(self) -> str:
        return "tiny.en" if self.fast_live_active else "base.en"

    def set_fast_live(self, enabled: bool) -> None:
        self.fast_live = bool(enabled)
        self.fast_live_calls.append(self.fast_live)

    def transcribe_chunk(self, audio, words=None):
        return ["hello"]

    def transcribe_second_pass(
        self, audio_path, words=None, *, cancel_event=None, on_progress=None
    ):
        return [TranscriptSegment(0.0, 1.0, "improved")]


@unittest.skipUnless(HAVE_QT, "PySide6 not installed (run with .venv\\Scripts\\python.exe)")
class TinyLiveModeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def _make_window(self, fake, settings=None):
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
        self.settings = settings or AppSettings(theme=THEME_LIGHT)
        self.fake = fake
        self.window = MainWindow(self.paths, self.settings, transcriber=fake)
        self.assertTrue(self._wait_until(lambda: self.window._state == STATE_READY))
        return self.window

    def tearDown(self):
        win = getattr(self, "window", None)
        if win is not None:
            win.close()
        if hasattr(self, "app"):
            self.app.processEvents()
        env = getattr(self, "_env", None)
        if env is not None:
            env.stop()
        td = getattr(self, "_td", None)
        if td is not None:
            td.cleanup()

    def _wait_until(self, predicate, timeout: float = 5.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.app.processEvents()
            if predicate():
                return True
            time.sleep(0.01)
        self.app.processEvents()
        return bool(predicate())

    @staticmethod
    def _settings_dialog(fast_live: bool, seen: list | None = None):
        class Dialog:
            def __init__(self, *args, **kwargs):
                if seen is not None:
                    seen.append((args, kwargs))

            def exec(self):
                return QDialog.Accepted

            def result_settings(self):
                return AppSettings(theme=THEME_LIGHT, fast_live=fast_live)

        return Dialog

    def test_status_shows_tiny_live_and_settings_toggle_switches_models(self):
        fake = _LiveModelTranscriber(fast_live=True, tiny_available=True)
        win = self._make_window(fake)
        self.assertEqual(
            win.model_status.text(), "Live tiny.en · Second Pass base.en · loaded"
        )
        tip = win.model_status.toolTip()
        self.assertIn("Live captions: tiny.en", tip)
        self.assertIn("Second Pass: base.en", tip)
        self.assertIn("2 CPU threads", tip)
        self.assertIn("tiny.en for live captions", win._last_status)

        seen: list = []
        with patch(
            "ui.main_window.SettingsDialog", self._settings_dialog(False, seen)
        ):
            win.settings_btn.click()
        self.assertTrue(seen)
        self.assertIs(seen[0][1].get("fast_live_available"), True)
        self.assertEqual(fake.fast_live_calls, [False])
        self.assertFalse(self.settings.fast_live)
        self.assertFalse(AppSettings.load(self.paths.settings_file).fast_live)
        self.assertEqual(
            win.model_status.text(), "Model base.en · CPU · offline · loaded"
        )
        self.assertIn("Live captions now use base.en", win.toast.message())

        with patch("ui.main_window.SettingsDialog", self._settings_dialog(True)):
            win.settings_btn.click()
        self.assertEqual(fake.fast_live_calls, [False, True])
        self.assertTrue(self.settings.fast_live)
        self.assertTrue(AppSettings.load(self.paths.settings_file).fast_live)
        self.assertEqual(
            win.model_status.text(), "Live tiny.en · Second Pass base.en · loaded"
        )
        self.assertIn("Live captions now use tiny.en", win.toast.message())

    def test_long_sources_and_live_status_share_full_width_row(self):
        fake = _LiveModelTranscriber(fast_live=True, tiny_available=True)
        win = self._make_window(fake)
        win.show()
        win.resize(MIN_WINDOW_WIDTH, MIN_WINDOW_HEIGHT)
        win.sources_label.setText(
            "Sources: call audio (others)  +  microphone (you)"
        )
        win._set_state(STATE_LISTENING)
        for _ in range(10):
            self.app.processEvents()
            time.sleep(0.01)
        self.assertEqual(
            win.model_status.text(), "Live tiny.en · Second Pass base.en · loaded"
        )

        def top_left(widget):
            return widget.mapTo(win, QPoint(0, 0))

        sources_at = top_left(win.sources_label)
        status_at = top_left(win.model_status)
        start_at = top_left(win.start_btn)
        note_at = top_left(win.capture_note)
        # Both labels own a row that spans the whole card (aligned with the
        # Start button and the note below), instead of sitting in the narrow
        # column right of Start where their long texts collided.
        self.assertEqual(sources_at.x(), start_at.x())
        self.assertEqual(sources_at.y(), status_at.y())
        self.assertGreaterEqual(
            sources_at.y(), start_at.y() + win.start_btn.height()
        )
        self.assertEqual(
            status_at.x() + win.model_status.width(),
            note_at.x() + win.capture_note.width(),
        )
        self.assertLessEqual(
            sources_at.x() + win.sources_label.width(), status_at.x()
        )

    def test_missing_tiny_falls_back_in_status_and_settings_hint(self):
        fake = _LiveModelTranscriber(fast_live=True, tiny_available=False)
        win = self._make_window(fake)
        self.assertEqual(
            win.model_status.text(), "Model base.en · CPU · offline · loaded"
        )
        tip = win.model_status.toolTip()
        self.assertIn("tiny.en could not be loaded", tip)
        self.assertIn("tiny.en is not cached locally", tip)
        self.assertIn("tiny.en was not found", win._last_status)

        seen: list = []
        with patch(
            "ui.main_window.SettingsDialog", self._settings_dialog(True, seen)
        ):
            win.settings_btn.click()
        self.assertTrue(seen)
        self.assertIs(seen[0][1].get("fast_live_available"), False)
        # Saving without changing the option must not claim tiny.en became active.
        self.assertIn("Settings saved", win.toast.message())
        self.assertNotIn("Live captions now use tiny.en", win.toast.message())
        self.assertEqual(
            win.model_status.text(), "Model base.en · CPU · offline · loaded"
        )
        # Turning it off then on again reports that tiny.en is still unavailable.
        with patch(
            "ui.main_window.SettingsDialog", self._settings_dialog(False)
        ):
            win.settings_btn.click()
        self.assertIn("Live captions now use base.en", win.toast.message())
        with patch(
            "ui.main_window.SettingsDialog", self._settings_dialog(True)
        ):
            win.settings_btn.click()
        self.assertIn("tiny.en is unavailable", win.toast.message())
        self.assertEqual(
            win.model_status.text(), "Model base.en · CPU · offline · loaded"
        )


# ======================================================================
# Live transcription: queued chunks are merged instead of falling behind
# ======================================================================
@unittest.skipUnless(HAVE_QT, "PySide6 not installed (run with .venv\\Scripts\\python.exe)")
class LiveTranscribeWorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def _wait_until(self, predicate, timeout: float = 5.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.app.processEvents()
            if predicate():
                return True
            time.sleep(0.01)
        self.app.processEvents()
        return bool(predicate())

    def _run_worker(self, transcriber, setup):
        worker = TranscribeWorker(transcriber)
        events: list = []
        worker.lines_ready.connect(
            lambda lines: events.append(("lines", list(lines)))
        )
        worker.flushed.connect(lambda: events.append(("flushed",)))
        worker.error.connect(lambda message: events.append(("error", message)))
        setup(worker)
        worker.start()
        try:
            self.assertTrue(
                self._wait_until(lambda: ("flushed",) in events or ("error",) in events)
            )
        finally:
            worker.request_stop()
            self.assertTrue(self._wait_until(lambda: worker.isFinished()))
            worker.wait(2000)
        return worker, events

    def test_queued_chunks_are_merged_into_one_faster_call(self):
        class Recording:
            def __init__(self):
                self.calls = []

            def transcribe_chunk(self, audio, words=None):
                self.calls.append(np.array(audio, dtype=np.float32, copy=True))
                return ["hello"]

        fake = Recording()

        def setup(worker):
            worker.submit(np.full(1600, 1.0, dtype=np.float32))
            worker.submit(np.full(1600, 2.0, dtype=np.float32))
            worker.submit(np.full(1600, 3.0, dtype=np.float32))
            worker.request_flush()

        _worker, events = self._run_worker(fake, setup)
        # Three waiting chunks -> one model call, audio kept in order.
        self.assertEqual(len(fake.calls), 1)
        merged = fake.calls[0]
        self.assertEqual(len(merged), 4800)
        self.assertTrue(np.all(merged[:1600] == 1.0))
        self.assertTrue(np.all(merged[1600:3200] == 2.0))
        self.assertTrue(np.all(merged[3200:] == 3.0))
        self.assertEqual(events[0], ("lines", ["hello"]))
        self.assertIn(("flushed",), events)

    def test_merge_respects_the_batch_limit(self):
        class Recording:
            def __init__(self):
                self.calls = []

            def transcribe_chunk(self, audio, words=None):
                self.calls.append(len(audio))
                return ["ok"]

        fake = Recording()

        def setup(worker):
            for value in (1.0, 2.0, 3.0, 4.0):
                worker.submit(np.full(6400, value, dtype=np.float32))
            worker.request_flush()

        with patch.object(ui_workers, "MAX_LIVE_BATCH_SECONDS", 0.9):
            # 0.9 s = 14400 samples: first batch takes three 6400-sample chunks
            # (19200) and stops; the last chunk goes in a second call.
            _worker, events = self._run_worker(fake, setup)
        self.assertEqual(fake.calls, [19200, 6400])
        self.assertIn(("flushed",), events)

    def test_control_markers_stay_in_order(self):
        fake = FakeTranscriber()
        worker = TranscribeWorker(fake)
        first = np.full(800, 1.0, dtype=np.float32)
        second = np.full(800, 2.0, dtype=np.float32)
        after = np.full(800, 3.0, dtype=np.float32)
        worker.submit(first)
        worker.submit(second)
        worker.request_flush()
        worker.submit(after)

        taken = worker._queue.get_nowait()
        self.assertIs(taken, first)
        merged, markers = worker._take_batch(taken)
        self.assertEqual(len(merged), 1600)
        self.assertEqual(markers, [ui_workers._FLUSH])
        # The chunk queued after the flush marker is still waiting untouched.
        self.assertIs(worker._queue.get_nowait(), after)

        worker2 = TranscribeWorker(fake)
        worker2.submit(first)
        worker2.request_stop()
        taken2 = worker2._queue.get_nowait()
        merged2, markers2 = worker2._take_batch(taken2)
        self.assertEqual(len(merged2), 800)
        self.assertEqual(markers2, [ui_workers._STOP])

    def test_flush_is_still_emitted_when_a_batch_fails(self):
        class Failing:
            def transcribe_chunk(self, audio, words=None):
                raise RuntimeError("model hiccup")

        def setup(worker):
            worker.submit(np.ones(800, dtype=np.float32))
            worker.request_flush()

        _worker, events = self._run_worker(Failing(), setup)
        self.assertIn(("error", "model hiccup"), events)
        self.assertIn(("flushed",), events)


# ======================================================================
# Entry point: crisp 150% scaling policy set before QApplication exists
# ======================================================================
class EntryPointTests(unittest.TestCase):
    def test_main_sets_hidpi_rounding_policy_before_creating_app(self):
        source = (APP_ROOT / "main.py").read_text(encoding="utf-8")
        policy_at = source.index("setHighDpiScaleFactorRoundingPolicy")
        app_at = source.index("QApplication(sys.argv)")
        self.assertLess(policy_at, app_at)
        self.assertIn("PassThrough", source)


if __name__ == "__main__":
    unittest.main()
