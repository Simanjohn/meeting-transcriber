"""Tests for Phase 3: history, word sharing, settings, dialogs, Second Pass."""

from __future__ import annotations

import json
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

from core import history, paths as core_paths, words  # noqa: E402
from core.settings import (  # noqa: E402
    RETENTION_CHOICES,
    THEME_DARK,
    THEME_LIGHT,
    AppSettings,
)
from core.transcriber import SecondPassCancelled, TranscriptSegment  # noqa: E402
from core.words import WordList  # noqa: E402

try:
    from PySide6.QtWidgets import QApplication, QDialog, QLabel  # noqa: E402

    from ui import dialogs as ui_dialogs  # noqa: E402
    from ui import theme as ui_theme  # noqa: E402
    from ui.main_window import (  # noqa: E402
        STATE_FINISHING,
        STATE_LISTENING,
        STATE_READY,
        MainWindow,
    )
    from ui.workers import CaptureWorker, SecondPassWorker  # noqa: E402

    HAVE_QT = True
except Exception:  # pragma: no cover - system Python without PySide6
    HAVE_QT = False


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
# Core tests (no Qt needed)
# ======================================================================
class MeetingStoreTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.base = Path(self._td.name)
        self.store = history.MeetingStore(self.base / "appdata" / "meetings.db")

    def tearDown(self):
        self._td.cleanup()

    def test_add_list_get_update_rename_delete(self):
        meeting = self.store.add_meeting(
            "Standup",
            created_at=1700000000.0,
            duration_seconds=75.0,
            recording_path=r"C:\rec\a.wav",
            transcript="[10:00:00] hello",
        )
        self.assertGreater(meeting.id, 0)
        self.assertEqual(meeting.title, "Standup")
        self.assertEqual(meeting.duration_seconds, 75.0)
        self.assertEqual(meeting.recording_path, r"C:\rec\a.wav")
        self.assertEqual(meeting.transcript, "[10:00:00] hello")
        self.assertEqual(meeting.live_transcript, "[10:00:00] hello")
        self.assertFalse(meeting.second_pass_done)

        later = self.store.add_meeting("Later", created_at=1700000100.0)
        self.assertEqual(
            [m.title for m in self.store.list_meetings()], ["Later", "Standup"]
        )

        self.assertTrue(
            self.store.update_transcript(
                meeting.id,
                "line 1\nline 2",
                duration_seconds=90.0,
                recording_path=None,
            )
        )
        updated = self.store.get_meeting(meeting.id)
        self.assertEqual(updated.transcript, "line 1\nline 2")
        self.assertEqual(updated.live_transcript, "line 1\nline 2")
        self.assertEqual(updated.duration_seconds, 90.0)
        self.assertIsNone(updated.recording_path)

        self.assertTrue(self.store.update_second_pass(meeting.id, "improved"))
        improved = self.store.get_meeting(meeting.id)
        self.assertEqual(improved.transcript, "improved")
        self.assertEqual(improved.live_transcript, "line 1\nline 2")
        self.assertTrue(improved.second_pass_done)

        self.assertTrue(self.store.rename_meeting(meeting.id, "  Board meeting  "))
        self.assertEqual(self.store.get_meeting(meeting.id).title, "Board meeting")
        self.assertFalse(self.store.rename_meeting(meeting.id, "   "))
        self.assertFalse(self.store.rename_meeting(99999, "Nope"))

        # Persistence: a fresh store on the same file sees the same data.
        self.assertEqual(
            history.MeetingStore(self.store.db_path).get_meeting(meeting.id).title,
            "Board meeting",
        )

        self.assertTrue(self.store.delete_meeting(meeting.id))
        self.assertIsNone(self.store.get_meeting(meeting.id))
        self.assertFalse(self.store.delete_meeting(meeting.id))
        self.assertEqual(self.store.count(), 1)

    def test_default_title_and_formatting(self):
        title = history.default_meeting_title(1700000000.0)
        self.assertTrue(title.startswith("Meeting "))
        self.assertIn(str(time.localtime(1700000000.0).tm_year), title)
        self.assertEqual(history.format_duration(0), "00:00")
        self.assertEqual(history.format_duration(65.9), "01:05")
        self.assertEqual(history.format_duration(3661), "1:01:01")
        self.assertEqual(history.format_duration(-4), "00:00")
        label = history.format_meeting_time(1700000000.0)
        self.assertIn(",", label)
        self.assertIn(str(time.localtime(1700000000.0).tm_year), label)

    def test_clear_missing_recordings(self):
        existing = self.base / "keep.wav"
        existing.write_bytes(b"RIFF")
        kept = self.store.add_meeting("Kept", recording_path=str(existing))
        missing = self.store.add_meeting("Missing", recording_path=str(self.base / "gone.wav"))
        self.assertEqual(self.store.clear_missing_recordings(), 1)
        self.assertEqual(self.store.get_meeting(kept.id).recording_path, str(existing))
        self.assertIsNone(self.store.get_meeting(missing.id).recording_path)

    def test_cleanup_old_recordings_respects_retention(self):
        paths = _make_paths(self.base)
        now = time.time()
        old = paths.recordings_dir / "old.wav"
        mid = paths.recordings_dir / "mid.wav"
        new = paths.recordings_dir / "new.wav"
        for p, age_days in ((old, 40), (mid, 20), (new, 1)):
            p.write_bytes(b"RIFF")
            stamp = now - age_days * 86400
            os.utime(p, (stamp, stamp))
        m_old = self.store.add_meeting("Old", recording_path=str(old))
        m_mid = self.store.add_meeting("Mid", recording_path=str(mid))

        # 0 = never delete.
        self.assertEqual(history.cleanup_old_recordings(paths, 0, self.store, now=now), 0)
        self.assertTrue(old.exists())

        removed = history.cleanup_old_recordings(paths, 30, self.store, now=now)
        self.assertEqual(removed, 1)
        self.assertFalse(old.exists())
        self.assertTrue(mid.exists())
        self.assertTrue(new.exists())
        self.assertIsNone(self.store.get_meeting(m_old.id).recording_path)
        self.assertEqual(self.store.get_meeting(m_mid.id).recording_path, str(mid))

        # 7 days catches the 20-day-old file too.
        self.assertEqual(history.cleanup_old_recordings(paths, 7, self.store, now=now), 1)
        self.assertFalse(mid.exists())
        self.assertTrue(new.exists())


class WordsSharingTests(unittest.TestCase):
    def test_export_import_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "team.json"
            wl = WordList(terms=["Priya", "API"], corrections={"caren": "Karen"})
            wl.export_json(path)
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(
                data, {"terms": ["Priya", "API"], "corrections": {"caren": "Karen"}}
            )
            self.assertEqual(WordList.import_json(path), wl)

    def test_import_json_rejects_bad_files_with_clear_errors(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            with self.assertRaises(ValueError):
                WordList.import_json(base / "missing.json")
            bad = base / "bad.json"
            bad.write_text("{not json", encoding="utf-8")
            with self.assertRaises(ValueError):
                WordList.import_json(bad)
            for payload in ('["Priya"]', '{"foo": 1}', '{"terms": "Priya"}', '{"corrections": []}'):
                f = base / "shape.json"
                f.write_text(payload, encoding="utf-8")
                with self.assertRaises(ValueError):
                    WordList.import_json(f)

    def test_from_dict_normalises_corrections(self):
        wl = WordList.from_dict(
            {
                "terms": ["Priya", "priya", "", "API"],
                "corrections": {
                    "caren": "Karen",
                    "Caren": "Karin",
                    "same": "same",
                    " ": "x",
                    "ok": "",
                },
            }
        )
        self.assertEqual(wl.terms, ["Priya", "API"])
        self.assertEqual(wl.corrections, {"Caren": "Karin"})

    def test_merge_skips_duplicates_and_updates_changed(self):
        base = WordList(terms=["Priya"], corrections={"caren": "Karen"})
        incoming = WordList(
            terms=["priya", "Roadmap"],
            corrections={"Caren": "Karin", "new": "New"},
        )
        added_terms, changed_corr = base.merge(incoming)
        self.assertEqual(added_terms, 1)
        self.assertEqual(changed_corr, 2)
        self.assertEqual(base.terms, ["Priya", "Roadmap"])
        self.assertEqual(base.corrections, {"caren": "Karin", "new": "New"})
        self.assertEqual(base.merge(incoming), (0, 0))


class SettingsPhase3Tests(unittest.TestCase):
    def test_new_fields_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "sub" / "settings.ini"
            s = AppSettings(
                theme=THEME_DARK,
                record_audio=False,
                retention_days=30,
                welcome_seen=True,
            )
            s.save(path)
            loaded = AppSettings.load(path)
            self.assertEqual(loaded, s)

    def test_defaults_and_invalid_retention(self):
        self.assertEqual(AppSettings().retention_days, 0)
        self.assertFalse(AppSettings().welcome_seen)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "settings.ini"
            path.write_text(
                "[general]\nwelcome_seen = true\n"
                "[appearance]\ntheme = dark\n"
                "[recording]\nrecord_audio = false\nretention_days = 15\n",
                encoding="utf-8",
            )
            loaded = AppSettings.load(path)
            self.assertTrue(loaded.welcome_seen)
            self.assertEqual(loaded.theme, THEME_DARK)
            self.assertFalse(loaded.record_audio)
            self.assertEqual(loaded.retention_days, 0)
            self.assertIn(30, RETENTION_CHOICES)


# ======================================================================
# Qt UI tests
# ======================================================================
@unittest.skipUnless(HAVE_QT, "PySide6 not installed (run with .venv\\Scripts\\python.exe)")
class DialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.base = Path(self._td.name)
        self.paths = _make_paths(self.base)
        self.store = history.MeetingStore(self.paths.history_db)

    def tearDown(self):
        self._td.cleanup()

    def test_settings_dialog_reflects_and_returns_values(self):
        settings = AppSettings(
            theme=THEME_DARK,
            record_audio=True,
            retention_days=0,
            welcome_seen=True,
            fast_live=False,
        )
        dlg = ui_dialogs.SettingsDialog(settings, self.paths, self.store)
        self.assertTrue(dlg.dark_radio.isChecked())
        self.assertTrue(dlg.record_check.isChecked())
        self.assertTrue(dlg.retention_buttons[0].isChecked())
        self.assertFalse(dlg.fast_live_check.isChecked())
        self.assertEqual(dlg.result_settings(), settings)

        dlg.light_radio.setChecked(True)
        dlg.record_check.setChecked(False)
        dlg.retention_buttons[30].setChecked(True)
        dlg.fast_live_check.setChecked(True)
        result = dlg.result_settings()
        self.assertEqual(
            result,
            AppSettings(
                theme=THEME_LIGHT,
                record_audio=False,
                retention_days=30,
                welcome_seen=True,
                fast_live=True,
            ),
        )

        # When tiny.en is not installed the dialog says live falls back to base.en.
        fallback = ui_dialogs.SettingsDialog(
            AppSettings(theme=THEME_LIGHT),
            self.paths,
            self.store,
            fast_live_available=False,
        )
        self.assertTrue(fallback.fast_live_check.isChecked())
        texts = [label.text() for label in fallback.findChildren(QLabel)]
        self.assertTrue(
            any("tiny.en model was not found" in text for text in texts), texts
        )

    def test_settings_cleanup_button_removes_old_recordings(self):
        old = self.paths.recordings_dir / "old.wav"
        old.write_bytes(b"RIFF")
        stamp = time.time() - 40 * 86400
        os.utime(old, (stamp, stamp))
        meeting = self.store.add_meeting("Old", recording_path=str(old))
        dlg = ui_dialogs.SettingsDialog(
            AppSettings(theme=THEME_LIGHT), self.paths, self.store
        )
        # "Never" selected: nothing is removed and the user is told why.
        dlg.cleanup_btn.click()
        self.assertTrue(old.exists())
        self.assertIn("Never", dlg.cleanup_status.text())
        # Pick 7 days and clean up.
        dlg.retention_buttons[7].setChecked(True)
        dlg.cleanup_btn.click()
        self.assertFalse(old.exists())
        self.assertIn("Deleted 1 old recording", dlg.cleanup_status.text())
        self.assertIsNone(self.store.get_meeting(meeting.id).recording_path)
        # Nothing else to remove a second time.
        dlg.cleanup_btn.click()
        self.assertIn("No recordings were older than 7 days", dlg.cleanup_status.text())

    def test_suggestions_dialog_only_ticked_words_are_selected(self):
        dlg = ui_dialogs.SuggestionsDialog([("Priya", 3), ("Roadmap", 2), ("API", 2)])
        self.assertEqual(len(dlg.rows), 3)
        self.assertFalse(dlg.add_btn.isEnabled())
        self.assertEqual(dlg.selected_terms(), [])

        check0, edit0 = dlg.rows[0]
        check0.setChecked(True)
        self.assertTrue(dlg.add_btn.isEnabled())
        self.assertEqual(dlg.selected_terms(), ["Priya"])

        # Fixing the spelling uses the edited text.
        edit0.setText("  Priyanka  ")
        self.assertEqual(dlg.selected_terms(), ["Priyanka"])

        # Tick "Roadmap" then rename it to a duplicate (case-insensitive).
        check1, edit1 = dlg.rows[1]
        check1.setChecked(True)
        edit1.setText("priyanka")
        self.assertEqual(dlg.selected_terms(), ["Priyanka"])

        dlg.add_btn.click()
        self.assertEqual(dlg.result(), QDialog.Accepted)

    def test_suggestions_dialog_typing_ticks_the_row_and_not_now_rejects(self):
        dlg = ui_dialogs.SuggestionsDialog([("Roadmap", 2)])
        check, edit = dlg.rows[0]
        self.assertFalse(check.isChecked())
        edit.textEdited.emit("Roadmap")
        self.assertTrue(check.isChecked())
        self.assertEqual(dlg.selected_terms(), ["Roadmap"])
        dlg.not_now_btn.click()
        self.assertEqual(dlg.result(), QDialog.Rejected)

    def test_welcome_dialog_get_started_accepts(self):
        dlg = ui_dialogs.WelcomeDialog()
        self.assertIn("Welcome", dlg.windowTitle())
        dlg.start_btn.click()
        self.assertEqual(dlg.result(), QDialog.Accepted)


class FakeTranscriber:
    """Instant stand-in for the Whisper wrapper (no model, no audio)."""

    def __init__(self) -> None:
        self.loaded = False
        self.chunk_calls: list = []
        self.second_pass_calls: list = []

    def load(self) -> None:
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
        return [
            TranscriptSegment(0.0, 2.0, "improved hello"),
            TranscriptSegment(2.0, 4.0, "second line"),
        ]


@unittest.skipUnless(HAVE_QT, "PySide6 not installed (run with .venv\\Scripts\\python.exe)")
class MainWindowPhase3Tests(unittest.TestCase):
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
        self.assertTrue(self._wait_until(lambda: self.window._state == STATE_READY))
        # Work on the History tab (the word list lives on the other tab).
        self.window._show_sidebar_page(1)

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

    def _add_meeting_with_recording(
        self, title: str = "Weekly", transcript: str = "[old] live text"
    ) -> tuple[history.Meeting, Path]:
        wav = self.paths.recordings_dir / f"{title.replace(' ', '_')}.wav"
        wav.write_bytes(b"RIFF")
        meeting = self.window._store.add_meeting(
            title,
            created_at=time.time() - 600,
            duration_seconds=60,
            recording_path=str(wav),
            transcript=transcript,
        )
        self.window._refresh_history(select_id=meeting.id)
        return meeting, wav

    # ------------------------------------------------------------ history
    def test_live_lines_auto_save_and_finalize_meeting(self):
        win = self.window
        wav = self.paths.recordings_dir / "auto.wav"
        wav.write_bytes(b"RIFF")
        win._session_wall_start = time.time() - 12.0
        win._last_wav = wav

        win._on_lines_ready(["hello there"])
        meetings = win._store.list_meetings()
        self.assertEqual(len(meetings), 1)
        meeting = meetings[0]
        self.assertIn("hello there", meeting.transcript)
        self.assertEqual(meeting.live_transcript, meeting.transcript)
        self.assertTrue(meeting.title.startswith("Meeting "))
        self.assertGreaterEqual(meeting.duration_seconds, 11.0)
        self.assertEqual(meeting.recording_path, str(wav))
        self.assertEqual(win._current_meeting_id, meeting.id)
        self.assertEqual(win.history_list.count(), 1)
        self.assertIn(meeting.title, win.history_list.item(0).text())
        self.assertTrue(win.history_list.isVisibleTo(win))
        self.assertFalse(win.history_empty.isVisibleTo(win))

        win._on_lines_ready(["second line"])
        meetings = win._store.list_meetings()
        self.assertEqual(len(meetings), 1)  # updated, not duplicated
        self.assertIn("second line", meetings[0].transcript)
        self.assertIn("hello there", meetings[0].transcript)
        self.assertEqual(win.history_list.count(), 1)

        win._set_state(STATE_FINISHING)
        win._on_transcribe_flushed()
        self.assertEqual(win._state, STATE_READY)
        self.assertIsNone(win._session_wall_start)
        self.assertIn("Saved to history", win.toast.message())
        self.assertEqual(win._store.count(), 1)
        # Suggestions are offered only if a word repeats; these lines have none.
        self.assertIsNone(win._suggest_dialog)

    def test_open_rename_delete_from_history(self):
        win = self.window
        meeting, wav = self._add_meeting_with_recording(
            "Client Sync", "[10:00:00] hello\n[10:00:05] world"
        )
        self.assertEqual(win._selected_meeting().id, meeting.id)
        self.assertTrue(win.open_meeting_btn.isEnabled())
        self.assertTrue(win.rename_meeting_btn.isEnabled())
        self.assertTrue(win.delete_meeting_btn.isEnabled())
        self.assertTrue(win.second_pass_btn.isEnabled())

        # Actions are disabled while listening.
        win._set_state(STATE_LISTENING)
        self.assertFalse(win.open_meeting_btn.isEnabled())
        self.assertFalse(win.rename_meeting_btn.isEnabled())
        self.assertFalse(win.delete_meeting_btn.isEnabled())
        self.assertFalse(win.second_pass_btn.isEnabled())
        win._set_state(STATE_READY)
        self.assertTrue(win.open_meeting_btn.isEnabled())

        win.open_meeting_btn.click()
        self.assertEqual(win._current_meeting_id, meeting.id)
        self.assertEqual(
            win.transcript.toPlainText(), "[10:00:00] hello\n[10:00:05] world"
        )
        self.assertEqual(win.transcript_title.text(), "Saved transcript")
        self.assertEqual(win.transcript_hint.text(), "Client Sync")
        self.assertTrue(win.suggest_btn.isEnabled())

        with patch.object(MainWindow, "_ask_meeting_title", return_value="Renamed Sync"):
            win.rename_meeting_btn.click()
        self.assertEqual(win._store.get_meeting(meeting.id).title, "Renamed Sync")
        self.assertTrue(win.history_list.currentItem().text().startswith("Renamed Sync\n"))
        self.assertEqual(win.transcript_hint.text(), "Renamed Sync")

        with patch.object(MainWindow, "_confirm_delete_meeting", return_value=False):
            win.delete_meeting_btn.click()
        self.assertIsNotNone(win._store.get_meeting(meeting.id))

        with patch.object(MainWindow, "_confirm_delete_meeting", return_value=True):
            win.delete_meeting_btn.click()
        self.assertIsNone(win._store.get_meeting(meeting.id))
        self.assertEqual(win.history_list.count(), 0)
        self.assertFalse(win.history_list.isVisibleTo(win))
        self.assertTrue(win.history_empty.isVisibleTo(win))
        self.assertTrue(wav.exists())  # recording file is kept on disk
        self.assertEqual(win.transcript.toPlainText(), "")
        self.assertIsNone(win._current_meeting_id)
        self.assertEqual(win._live_lines, [])
        self.assertFalse(win.suggest_btn.isEnabled())
        self.assertFalse(win.open_meeting_btn.isEnabled())
        self.assertIn("Removed from history", win.toast.message())

    # --------------------------------------------------------- Second Pass
    def test_second_pass_success_updates_history_and_view(self):
        win = self.window
        meeting, wav = self._add_meeting_with_recording()
        win.term_input.setText("Priya")
        win.add_term_btn.click()

        win.second_pass_btn.click()
        self.assertIsNotNone(win._second_pass_worker)
        self.assertFalse(win.start_btn.isEnabled())
        self.assertFalse(win.second_pass_btn.isEnabled())
        self.assertTrue(win.sp_bar.isVisibleTo(win))
        self.assertTrue(win.cancel_sp_btn.isVisibleTo(win))

        self.assertTrue(self._wait_until(lambda: win._second_pass_worker is None))
        updated = win._store.get_meeting(meeting.id)
        self.assertTrue(updated.second_pass_done)
        self.assertRegex(updated.transcript, r"^\[\d\d:\d\d:\d\d\] improved hello")
        self.assertIn("second line", updated.transcript)
        self.assertEqual(updated.live_transcript, "[old] live text")

        self.assertEqual(win._current_meeting_id, meeting.id)
        self.assertEqual(win.transcript_title.text(), "Second Pass transcript")
        self.assertIn("improved hello", win.transcript.toPlainText())
        self.assertIn("Second Pass", win.history_list.currentItem().text())
        self.assertTrue(win.start_btn.isEnabled())
        self.assertFalse(win.sp_bar.isVisibleTo(win))
        self.assertFalse(win.cancel_sp_btn.isVisibleTo(win))
        self.assertIn("Second Pass finished", win.toast.message())
        self.assertTrue(win.history_list.currentItem().text().startswith("Weekly\n"))

        path_arg, words_arg = self.fake.second_pass_calls[0]
        self.assertEqual(path_arg, wav)
        self.assertEqual(words_arg.terms, ["Priya"])

    def test_second_pass_cancel_and_failure_leave_history_unchanged(self):
        win = self.window
        meeting, _wav = self._add_meeting_with_recording()

        entered = []

        def slow_second_pass(path, words=None, *, cancel_event=None, on_progress=None):
            entered.append(Path(path))
            if on_progress is not None:
                on_progress(5)
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if cancel_event is not None and cancel_event.is_set():
                    raise SecondPassCancelled()
                time.sleep(0.01)
            return []

        self.fake.transcribe_second_pass = slow_second_pass
        win.second_pass_btn.click()
        self.assertTrue(self._wait_until(lambda: "Second Pass:" in win.sp_label.text()))
        self.assertTrue(self._wait_until(lambda: len(entered) == 1))
        win.cancel_sp_btn.click()
        self.assertTrue(self._wait_until(lambda: win._second_pass_worker is None))
        self.assertEqual(win.toast.message(), "Second Pass cancelled.")
        self.assertTrue(win.start_btn.isEnabled())
        self.assertFalse(win.sp_bar.isVisibleTo(win))
        unchanged = win._store.get_meeting(meeting.id)
        self.assertFalse(unchanged.second_pass_done)
        self.assertEqual(unchanged.transcript, "[old] live text")
        self.assertIn("Transcript unchanged", win._last_status)

        def failing_second_pass(path, words=None, *, cancel_event=None, on_progress=None):
            raise RuntimeError("boom")

        self.fake.transcribe_second_pass = failing_second_pass
        with patch("ui.main_window.QMessageBox.warning") as warn:
            win.second_pass_btn.click()
            self.assertTrue(self._wait_until(lambda: win._second_pass_worker is None))
            self.assertTrue(warn.called)
        self.assertIn("boom", win._last_status)
        self.assertEqual(win.toast.message(), "Second Pass failed.")
        self.assertTrue(win.start_btn.isEnabled())
        still = win._store.get_meeting(meeting.id)
        self.assertFalse(still.second_pass_done)
        self.assertEqual(still.transcript, "[old] live text")

    def test_second_pass_disabled_without_recording(self):
        win = self.window
        meeting = win._store.add_meeting("No audio", transcript="[x] text")
        win._refresh_history(select_id=meeting.id)
        self.assertFalse(win.second_pass_btn.isEnabled())
        self.assertIn("No recording", win.second_pass_btn.toolTip())
        self.assertTrue(win.open_meeting_btn.isEnabled())

    # ------------------------------------------------- word list import/export
    def test_export_and_import_team_word_list(self):
        win = self.window
        win.term_input.setText("Priya")
        win.add_term_btn.click()
        win.wrong_input.setText("caren")
        win.right_input.setText("Karen")
        win.add_corr_btn.click()

        export_path = Path(self._td.name) / "team-export.json"
        with patch(
            "ui.main_window.QFileDialog.getSaveFileName",
            return_value=(str(export_path), "JSON files (*.json)"),
        ):
            win.export_words_btn.click()
        data = json.loads(export_path.read_text(encoding="utf-8"))
        self.assertEqual(data["terms"], ["Priya"])
        self.assertEqual(data["corrections"], {"caren": "Karen"})
        self.assertIn("Word list exported", win.toast.message())

        incoming = Path(self._td.name) / "colleague.json"
        incoming.write_text(
            json.dumps(
                {
                    "terms": ["Priya", "Roadmap"],
                    "corrections": {"caren": "Karin", "api": "API"},
                }
            ),
            encoding="utf-8",
        )
        with patch(
            "ui.main_window.QFileDialog.getOpenFileName",
            return_value=(str(incoming), "JSON files (*.json)"),
        ):
            win.import_words_btn.click()
        saved = WordList.load(self.paths.wordlist_file)
        self.assertEqual(saved.terms, ["Priya", "Roadmap"])
        self.assertEqual(saved.corrections, {"caren": "Karin", "api": "API"})
        self.assertIn(
            "Imported 1 term and 2 corrections", win.toast.message()
        )
        self.assertEqual(win.terms_list.count(), 2)
        self.assertEqual(win.corr_list.count(), 2)
        self.assertTrue(
            self._wait_until(
                lambda: "Roadmap" in win._transcribe_worker._words.terms
            )
        )

        # Importing the same file again changes nothing.
        with patch(
            "ui.main_window.QFileDialog.getOpenFileName",
            return_value=(str(incoming), "JSON files (*.json)"),
        ):
            win.import_words_btn.click()
        self.assertIn("already up to date", win.toast.message())

        # A broken file warns and leaves the approved list untouched.
        broken = Path(self._td.name) / "broken.json"
        broken.write_text("{not json", encoding="utf-8")
        with patch(
            "ui.main_window.QFileDialog.getOpenFileName",
            return_value=(str(broken), "JSON files (*.json)"),
        ), patch("ui.main_window.QMessageBox.warning") as warn:
            win.import_words_btn.click()
            self.assertTrue(warn.called)
        self.assertEqual(WordList.load(self.paths.wordlist_file), saved)

    # ---------------------------------------------------------- suggestions
    def test_suggestions_dialog_adds_only_approved_words(self):
        win = self.window
        win._live_lines = [
            "[10:00:00] Priya reviewed the roadmap",
            "[10:00:05] Priya will update the roadmap",
        ]
        win._refresh_suggest_button()
        self.assertTrue(win.suggest_btn.isEnabled())
        win.suggest_btn.click()
        dialog = win._suggest_dialog
        self.assertIsNotNone(dialog)
        self.assertFalse(dialog.isHidden())
        self.assertEqual(win._words.terms, [])  # nothing learned automatically
        self.assertEqual(WordList.load(self.paths.wordlist_file).terms, [])

        words_in_order = [edit.text() for _check, edit in dialog.rows]
        self.assertEqual(sorted(w.lower() for w in words_in_order), ["priya", "roadmap"])
        # Tick only Priya, then add.
        for check, edit in dialog.rows:
            if edit.text().lower() == "priya":
                check.setChecked(True)
        dialog.add_btn.click()
        self.app.processEvents()
        self.assertEqual(win._words.terms, ["Priya"])
        self.assertEqual(WordList.load(self.paths.wordlist_file).terms, ["Priya"])
        self.assertEqual(win.terms_list.count(), 1)
        self.assertIn("Added 1 approved word", win.toast.message())
        self.assertTrue(
            self._wait_until(lambda: "Priya" in win._transcribe_worker._words.terms)
        )
        self.assertTrue(self._wait_until(lambda: win._suggest_dialog is None))

    def test_no_suggestions_when_nothing_repeats(self):
        win = self.window
        win._live_lines = ["[10:00:00] one unique sentence"]
        win._refresh_suggest_button()
        win.suggest_btn.click()
        self.assertIsNone(win._suggest_dialog)
        self.assertIn("No new frequent words", win._last_status)

    def test_auto_suggestions_open_after_meeting_but_do_not_learn(self):
        win = self.window
        win._session_wall_start = time.time() - 3.0
        win._on_lines_ready(["Priya shared the roadmap"])
        win._on_lines_ready(["Priya updated the roadmap"])
        self.assertEqual(win._store.count(), 1)
        self.assertEqual(win._words.terms, [])

        win._set_state(STATE_FINISHING)
        win._on_transcribe_flushed()
        dialog = win._suggest_dialog
        self.assertIsNotNone(dialog)
        self.assertEqual(dialog.selected_terms(), [])
        self.assertEqual(WordList.load(self.paths.wordlist_file).terms, [])
        self.assertEqual(win._words.terms, [])
        names = [edit.text().lower() for _check, edit in dialog.rows]
        self.assertIn("priya", names)
        self.assertIn("roadmap", names)
        dialog.close()
        self.app.processEvents()
        self.assertIsNone(win._suggest_dialog)

    # ------------------------------------------------------------- settings
    def test_settings_dialog_applies_theme_and_recording_preference(self):
        win = self.window

        class FakeSettingsDialog:
            def __init__(self, *args, **kwargs):
                pass

            def exec(self):
                return QDialog.Accepted

            def result_settings(self):
                return AppSettings(
                    theme=THEME_DARK,
                    record_audio=False,
                    retention_days=30,
                    welcome_seen=True,
                    fast_live=False,
                )

        with patch("ui.main_window.SettingsDialog", FakeSettingsDialog):
            win.settings_btn.click()
        self.assertEqual(win._theme, THEME_DARK)
        self.assertEqual(win.theme_btn.text(), "Light mode")
        self.assertFalse(self.settings.record_audio)
        self.assertEqual(self.settings.retention_days, 30)
        self.assertFalse(self.settings.fast_live)
        self.assertIn("Live captions now use base.en", win.toast.message())
        saved = AppSettings.load(self.paths.settings_file)
        self.assertEqual(saved.theme, THEME_DARK)
        self.assertFalse(saved.record_audio)
        self.assertEqual(saved.retention_days, 30)
        self.assertFalse(saved.fast_live)
        self.assertIn(ui_theme.PALETTES[THEME_DARK]["bg"], self.app.styleSheet())
        self.assertIn("Settings saved", win.toast.message())

        # Settings are blocked while listening.
        win._set_state(STATE_LISTENING)
        with patch("ui.main_window.SettingsDialog") as dialog_cls:
            win.settings_btn.click()
            self.assertFalse(dialog_cls.called)
        self.assertIn("Stop listening before opening Settings", win._last_status)
        win._set_state(STATE_READY)

        # Cancelling keeps the old settings.
        class CancelDialog(FakeSettingsDialog):
            def exec(self):
                return QDialog.Rejected

        with patch("ui.main_window.SettingsDialog", CancelDialog):
            win.settings_btn.click()
        self.assertEqual(self.settings.theme, THEME_DARK)

    def test_welcome_dialog_marks_seen_once(self):
        win = self.window
        self.assertFalse(self.settings.welcome_seen)

        class FakeWelcome:
            def __init__(self, parent=None):
                pass

            def exec(self):
                return QDialog.Accepted

        with patch("ui.main_window.WelcomeDialog", FakeWelcome):
            win.show_welcome()
        self.assertTrue(self.settings.welcome_seen)
        self.assertTrue(AppSettings.load(self.paths.settings_file).welcome_seen)

    def test_toast_shows_message(self):
        self.window._toast("Hello toast")
        self.assertEqual(self.window.toast.message(), "Hello toast")
        self.assertFalse(self.window.toast.isHidden())

    def test_shortcuts_are_registered_and_toggle_respects_state(self):
        win = self.window
        self.assertEqual(win.toggle_shortcut.key().toString(), "Ctrl+Space")
        self.assertEqual(win.save_shortcut.key().toString(), "Ctrl+S")
        self.assertEqual(win.copy_shortcut.key().toString(), "Ctrl+Shift+C")
        self.assertEqual(win.settings_shortcut.key().toString(), "Ctrl+,")

        # Ctrl+Space while a Second Pass is running must not start listening.
        started = []
        win._start_listening = lambda: started.append(True)
        win.toggle_shortcut.activated.emit()
        self.assertEqual(started, [True])

        win._start_listening = MainWindow._start_listening.__get__(win, MainWindow)
        win._state = STATE_LISTENING
        stopped = []
        win._stop_listening = lambda: stopped.append(True)
        win.toggle_shortcut.activated.emit()
        self.assertEqual(stopped, [True])

        win._state = STATE_FINISHING
        win.toggle_shortcut.activated.emit()
        self.assertEqual(stopped, [True])  # nothing while finishing


# ======================================================================
# CaptureWorker: Bluetooth / no-loopback decision (fake audio device)
# ======================================================================
class _FakeCapture:
    def __init__(self, warning: str | None = None, mic: bool = True) -> None:
        self.warning = warning
        self.mic = mic
        self.dropped = False
        self.closed = False
        self.labels = ["call audio (others)", "microphone (you)"]

    def open(self):
        if not self.mic and self.warning:
            self.labels = ["call audio (others)"]
        return SimpleNamespace(output_warning=self.warning)

    def drop_loopback(self) -> None:
        self.dropped = True

    @property
    def has_mic(self) -> bool:
        return self.mic

    @property
    def source_labels(self) -> list[str]:
        if self.dropped:
            return ["microphone (you)"]
        return list(self.labels)

    def read_slice(self):
        time.sleep(0.01)
        return np.zeros(3200, dtype=np.float32)

    def close(self) -> None:
        self.closed = True


@unittest.skipUnless(HAVE_QT, "PySide6 not installed (run with .venv\\Scripts\\python.exe)")
class CaptureWarningTests(unittest.TestCase):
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

    def _start(self, fake: _FakeCapture):
        worker = CaptureWorker(None, capture_factory=lambda: fake)
        events = {"warnings": [], "started": [], "finished": [], "errors": []}
        worker.warning.connect(events["warnings"].append)
        worker.started_ok.connect(events["started"].append)
        worker.finished_ok.connect(events["finished"].append)
        worker.error.connect(events["errors"].append)
        worker.start()
        return worker, events

    def test_bluetooth_warning_waits_then_mic_only_continues(self):
        fake = _FakeCapture(warning="Bluetooth earbuds have no loopback", mic=True)
        worker, events = self._start(fake)
        try:
            self.assertTrue(self._wait_until(lambda: len(events["warnings"]) == 1))
            time.sleep(0.05)
            self.app.processEvents()
            # Still waiting for the user's choice: nothing started yet.
            self.assertTrue(worker.isRunning())
            self.assertEqual(events["started"], [])
            self.assertFalse(fake.dropped)

            worker.answer_warning(True)  # use microphone only
            self.assertTrue(self._wait_until(lambda: len(events["started"]) == 1))
            self.assertTrue(fake.dropped)
            self.assertEqual(events["started"][0], ["microphone (you)"])

            worker.request_stop()
            self.assertTrue(worker.wait(3000))
            self.app.processEvents()
            self.assertEqual(events["finished"], [None])
            self.assertEqual(events["errors"], [])
            self.assertTrue(fake.closed)
        finally:
            worker.request_stop()
            if worker.isRunning():
                worker.answer_warning(False)
            worker.wait(3000)

    def test_bluetooth_warning_cancel_stops_without_capture(self):
        fake = _FakeCapture(warning="Bluetooth earbuds have no loopback", mic=True)
        worker, events = self._start(fake)
        self.assertTrue(self._wait_until(lambda: len(events["warnings"]) == 1))
        worker.answer_warning(False)  # cancel
        self.assertTrue(worker.wait(3000))
        self.app.processEvents()
        self.assertEqual(events["started"], [])
        self.assertEqual(events["finished"], [None])
        self.assertEqual(events["errors"], [])
        self.assertFalse(fake.dropped)
        self.assertTrue(fake.closed)

    def test_bluetooth_warning_mic_only_without_microphone_reports_error(self):
        fake = _FakeCapture(warning="Bluetooth earbuds have no loopback", mic=False)
        worker, events = self._start(fake)
        self.assertTrue(self._wait_until(lambda: len(events["warnings"]) == 1))
        worker.answer_warning(True)
        self.assertTrue(worker.wait(3000))
        self.app.processEvents()
        self.assertEqual(events["started"], [])
        self.assertEqual(len(events["errors"]), 1)
        self.assertIn("No microphone", events["errors"][0])
        self.assertEqual(events["finished"], [None])
        self.assertTrue(fake.dropped and fake.closed)

    def test_no_warning_captures_normally_without_waiting(self):
        fake = _FakeCapture(warning=None, mic=True)
        worker, events = self._start(fake)
        try:
            self.assertTrue(self._wait_until(lambda: len(events["started"]) == 1))
            self.assertEqual(
                events["started"][0], ["call audio (others)", "microphone (you)"]
            )
            self.assertFalse(fake.dropped)
            worker.request_stop()
            self.assertTrue(worker.wait(3000))
            self.app.processEvents()
            self.assertEqual(events["errors"], [])
            self.assertEqual(events["finished"], [None])
            self.assertTrue(fake.closed)
        finally:
            worker.request_stop()
            worker.wait(3000)


@unittest.skipUnless(HAVE_QT, "PySide6 not installed (run with .venv\\Scripts\\python.exe)")
class SecondPassWorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_worker_formats_lines_with_recording_start_time(self):
        class Fake:
            def transcribe_second_pass(self, path, words=None, *, cancel_event=None, on_progress=None):
                if on_progress:
                    on_progress(50)
                return [
                    TranscriptSegment(0.0, 1.0, "first"),
                    TranscriptSegment(1.5, 2.0, "second"),
                ]

        start_wall = 1700000000.0
        worker = SecondPassWorker(Fake(), Path("rec.wav"), WordList(), start_wall)
        done, progress, cancelled, failed = [], [], [], []
        worker.done.connect(done.append)
        worker.progress.connect(progress.append)
        worker.cancelled.connect(lambda: cancelled.append(True))
        worker.failed.connect(failed.append)
        worker.start()
        self.assertTrue(worker.wait(3000))
        for _ in range(20):
            self.app.processEvents()
            if done:
                break
            time.sleep(0.01)
        self.assertEqual(progress, [50])
        self.assertTrue(cancelled == [] and failed == [])
        self.assertEqual(len(done), 1)
        lines = done[0].splitlines()
        self.assertEqual(len(lines), 2)
        self.assertRegex(lines[0], r"^\[\d\d:\d\d:\d\d\] first$")
        self.assertTrue(lines[1].endswith(" second"))

    def test_worker_maps_cancel_exception(self):
        class Fake:
            def transcribe_second_pass(self, path, words=None, *, cancel_event=None, on_progress=None):
                raise SecondPassCancelled()

        worker = SecondPassWorker(Fake(), Path("rec.wav"), WordList(), time.time())
        cancelled, failed, done = [], [], []
        worker.cancelled.connect(lambda: cancelled.append(True))
        worker.failed.connect(failed.append)
        worker.done.connect(done.append)
        worker.start()
        self.assertTrue(worker.wait(3000))
        for _ in range(20):
            self.app.processEvents()
            if cancelled:
                break
            time.sleep(0.01)
        self.assertEqual(cancelled, [True])
        self.assertEqual(failed, [])
        self.assertEqual(done, [])


if __name__ == "__main__":
    unittest.main()
