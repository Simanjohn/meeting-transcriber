"""Tests for settings, theme and the Phase 2 window shell (headless, no audio)."""

from __future__ import annotations

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

APP_ROOT = Path(__file__).resolve().parents[1]
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from core import paths as core_paths  # noqa: E402
from core.settings import (  # noqa: E402
    THEME_DARK,
    THEME_LIGHT,
    AppSettings,
)
from core.words import WordList  # noqa: E402

try:
    from PySide6.QtWidgets import QApplication

    from ui import theme as ui_theme
    from ui.main_window import MainWindow, format_elapsed
    from ui.widgets import LevelMeter, StatusPill

    HAVE_QT = True
except Exception:  # pragma: no cover - system Python without PySide6
    HAVE_QT = False


class SettingsTests(unittest.TestCase):
    def test_defaults_and_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "sub" / "settings.ini"
            s = AppSettings.load(path)
            self.assertEqual(s.theme, "")
            self.assertTrue(s.record_audio)
            self.assertTrue(s.fast_live)

            s.theme = THEME_DARK
            s.record_audio = False
            s.fast_live = False
            s.save(path)
            self.assertTrue(path.exists())
            loaded = AppSettings.load(path)
            self.assertEqual(loaded.theme, THEME_DARK)
            self.assertFalse(loaded.record_audio)
            self.assertFalse(loaded.fast_live)

    def test_invalid_values_fall_back_to_defaults(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "settings.ini"
            path.write_text(
                "[appearance]\ntheme = neon\n[recording]\nrecord_audio = maybe\n"
                "[transcription]\nfast_live = perhaps\n",
                encoding="utf-8",
            )
            s = AppSettings.load(path)
            self.assertEqual(s.theme, "")
            self.assertTrue(s.record_audio)

    def test_invalid_fast_live_falls_back_on_without_losing_other_settings(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "settings.ini"
            path.write_text(
                "[appearance]\ntheme = dark\n"
                "[transcription]\nfast_live = perhaps\n",
                encoding="utf-8",
            )
            s = AppSettings.load(path)
            self.assertEqual(s.theme, THEME_DARK)
            self.assertTrue(s.fast_live)

    def test_missing_file_and_none(self):
        self.assertEqual(AppSettings.load(None), AppSettings())
        self.assertEqual(
            AppSettings.load(Path(tempfile.gettempdir()) / "no_such_mt.ini"),
            AppSettings(),
        )

    def test_detect_system_theme_returns_valid(self):
        from core.settings import detect_system_theme

        self.assertIn(detect_system_theme(), (THEME_LIGHT, THEME_DARK))


@unittest.skipUnless(HAVE_QT, "PySide6 not installed (run with .venv\\Scripts\\python.exe)")
class ThemeWidgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_stylesheets_differ_and_contain_palette_colours(self):
        dark = ui_theme.build_stylesheet(THEME_DARK)
        light = ui_theme.build_stylesheet(THEME_LIGHT)
        self.assertNotEqual(dark, light)
        self.assertIn(ui_theme.PALETTES[THEME_DARK]["bg"], dark)
        self.assertIn(ui_theme.PALETTES[THEME_LIGHT]["bg"], light)
        self.assertNotIn("$", dark)
        self.assertNotIn("$", light)

    def test_unknown_theme_falls_back_to_light(self):
        self.assertEqual(
            ui_theme.build_stylesheet("bogus"), ui_theme.build_stylesheet(THEME_LIGHT)
        )

    def test_level_meter_clamps_level(self):
        meter = LevelMeter()
        meter.set_level(5.0)
        self.assertEqual(meter.level(), 1.0)
        meter.set_level(-2.0)
        self.assertEqual(meter.level(), 0.0)
        meter.set_level(0.5)
        self.assertEqual(meter.level(), 0.5)
        self.assertGreater(meter.sizeHint().width(), 0)

    def test_status_pill_updates_state(self):
        pill = StatusPill("x")
        pill.set_state("Ready", "ready")
        self.assertEqual(pill.text(), "Ready")
        self.assertEqual(pill.state, "ready")
        pill.set_state("Listening", "listening")
        self.assertEqual(pill.state, "listening")

    def test_format_elapsed(self):
        self.assertEqual(format_elapsed(0), "00:00:00")
        self.assertEqual(format_elapsed(65.9), "00:01:05")
        self.assertEqual(format_elapsed(3661), "01:01:01")
        self.assertEqual(format_elapsed(-5), "00:00:00")


class FakeTranscriber:
    """Instant stand-in for the Whisper wrapper (no model, no audio)."""

    def __init__(self) -> None:
        self.loaded = False
        self.chunk_calls: list = []

    def load(self) -> None:
        time.sleep(0.01)
        self.loaded = True

    def transcribe_chunk(self, audio, words=None):
        self.chunk_calls.append((audio, words))
        return ["hello world"]


@unittest.skipUnless(HAVE_QT, "PySide6 not installed (run with .venv\\Scripts\\python.exe)")
class MainWindowTests(unittest.TestCase):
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
        self.fake = FakeTranscriber()
        self.window = MainWindow(self.paths, self.settings, transcriber=self.fake)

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

    def test_window_reaches_ready_after_model_load(self):
        self.assertTrue(self._wait_until(lambda: self.window._state == "ready"))
        self.assertTrue(self.fake.loaded)
        self.assertIsNotNone(self.window._transcribe_worker)
        self.assertTrue(self.window.start_btn.isEnabled())
        self.assertEqual(self.window.start_btn.text(), "Start listening")
        self.assertEqual(self.window.status_pill.state, "ready")
        self.assertEqual(self.window.status_pill.text(), "Ready")
        self.assertIn("loaded", self.window.model_status.text())

    def test_theme_toggle_persists_and_updates_button(self):
        self._wait_until(lambda: self.window._state == "ready")
        self.assertEqual(self.window.theme_btn.text(), "Dark mode")
        self.window.theme_btn.click()
        self.assertEqual(self.settings.theme, THEME_DARK)
        self.assertEqual(self.window.theme_btn.text(), "Light mode")
        saved = AppSettings.load(self.paths.settings_file)
        self.assertEqual(saved.theme, THEME_DARK)
        self.assertIn(ui_theme.PALETTES[THEME_DARK]["bg"], self.app.styleSheet())

        self.window.theme_btn.click()
        self.assertEqual(self.settings.theme, THEME_LIGHT)
        self.assertIn(ui_theme.PALETTES[THEME_LIGHT]["bg"], self.app.styleSheet())

    def test_add_and_remove_approved_terms(self):
        self._wait_until(lambda: self.window._state == "ready")
        self.window.term_input.setText("  Priya  ")
        self.window.add_term_btn.click()
        self.assertEqual(self.window.term_input.text(), "")
        self.assertEqual(self.window.terms_list.count(), 1)
        self.assertEqual(self.window.terms_list.item(0).text(), "Priya")
        self.assertTrue(self.window.terms_list.isVisibleTo(self.window))
        self.assertFalse(self.window.terms_empty.isVisibleTo(self.window))
        self.assertEqual(self.window.word_count.text(), "1 term · 0 corrections")

        loaded = WordList.load(self.paths.wordlist_file)
        self.assertEqual(loaded.terms, ["Priya"])
        # The next chunk snapshot must already carry the new term.
        self.assertTrue(
            self._wait_until(
                lambda: "Priya" in self.window._transcribe_worker._words.terms
            )
        )

        # Duplicates are rejected.
        self.window.term_input.setText("priya")
        self.window.add_term_btn.click()
        self.assertEqual(self.window.terms_list.count(), 1)
        self.window.term_input.clear()

        self.window.terms_list.setCurrentRow(0)
        self.window.remove_term_btn.click()
        self.assertEqual(self.window.terms_list.count(), 0)
        self.assertTrue(self.window.terms_empty.isVisibleTo(self.window))
        self.assertEqual(
            WordList.load(self.paths.wordlist_file).terms, []
        )

    def test_add_and_remove_corrections(self):
        self.window.wrong_input.setText("caren")
        self.window.right_input.setText("Karen")
        self.window.add_corr_btn.click()
        self.assertEqual(self.window.corr_list.count(), 1)
        self.assertEqual(
            self.window.corr_list.item(0).text(), "caren  →  Karen"
        )
        self.assertEqual(self.window.wrong_input.text(), "")
        self.assertEqual(
            WordList.load(self.paths.wordlist_file).corrections,
            {"caren": "Karen"},
        )

        # Same word on both sides is rejected.
        self.window.wrong_input.setText("api")
        self.window.right_input.setText("API")
        self.window.add_corr_btn.click()
        self.assertEqual(self.window.corr_list.count(), 1)
        self.window.wrong_input.clear()
        self.window.right_input.clear()

        # Re-adding the same wrong word with a new fix updates it.
        self.window.wrong_input.setText("Caren")
        self.window.right_input.setText("Karin")
        self.window.add_corr_btn.click()
        self.assertEqual(self.window.corr_list.count(), 1)
        self.assertEqual(
            self.window.corr_list.item(0).text(), "Caren  →  Karin"
        )

        self.window.corr_list.setCurrentRow(0)
        self.window.remove_corr_btn.click()
        self.assertEqual(self.window.corr_list.count(), 0)
        self.assertEqual(
            WordList.load(self.paths.wordlist_file).corrections, {}
        )

    def test_transcript_pipeline_append_copy_clear(self):
        self.assertTrue(self._wait_until(lambda: self.window._state == "ready"))

        self.window._set_state("listening")
        self.window._on_chunk(np.ones(1600, dtype=np.float32))
        self.window._on_capture_finished(None)

        self.assertTrue(
            self._wait_until(
                lambda: self.window._state == "ready"
                and self.window.transcript.toPlainText() != ""
            ),
            "chunk was not transcribed and flushed back to Ready",
        )
        text = self.window.transcript.toPlainText()
        self.assertRegex(text, r"^\[\d\d:\d\d:\d\d\] hello world$")
        self.assertEqual(len(self.fake.chunk_calls), 1)
        words_passed = self.fake.chunk_calls[0][1]
        self.assertEqual(list(words_passed.terms), [])

        self.window.copy_btn.click()
        self.assertEqual(self.app.clipboard().text(), text)

        self.window.clear_btn.click()
        self.assertEqual(self.window.transcript.toPlainText(), "")
        self.assertEqual(self.window._live_lines, [])

    def test_chunk_uses_latest_words(self):
        self._wait_until(lambda: self.window._state == "ready")
        self.window.term_input.setText("Priya")
        self.window.add_term_btn.click()
        self.window.wrong_input.setText("caren")
        self.window.right_input.setText("Karen")
        self.window.add_corr_btn.click()

        self.window._on_chunk(np.ones(1600, dtype=np.float32))
        self.assertTrue(self._wait_until(lambda: len(self.fake.chunk_calls) == 1))
        words_passed = self.fake.chunk_calls[0][1]
        self.assertEqual(words_passed.terms, ["Priya"])
        self.assertEqual(words_passed.corrections, {"caren": "Karen"})


if __name__ == "__main__":
    unittest.main()
