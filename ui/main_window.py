"""Main window for Meeting Transcriber (history, settings, Second Pass)."""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from core.ai import AIError, normalize_model_name
from core.audio import new_recording_path
from core.cloud import CloudError, DeepgramClient
from core.history import (
    Meeting,
    MeetingStore,
    cleanup_old_recordings,
    default_meeting_title,
    format_duration,
    format_meeting_time,
)
from core.paths import AppPaths
from core.secrets import load_ai_key, load_api_key
from core.settings import (
    MODE_CLOUD,
    MODE_OFFLINE,
    THEME_DARK,
    THEME_LIGHT,
    VALID_MODES,
    VALID_THEMES,
    AppSettings,
)
from core.transcriber import Transcriber, default_transcriber
from core.words import WordList

from .dialogs import (
    CLOUD_NOTICE,
    AIAssistantDialog,
    SettingsDialog,
    SuggestionsDialog,
    WelcomeDialog,
)
from .icons import make_app_icon
from .theme import apply_theme, meter_colors
from .widgets import LevelMeter, StatusPill, Toast
from .workers import (
    CaptureWorker,
    CloudLiveWorker,
    ModelLoadWorker,
    SecondPassWorker,
    TranscribeWorker,
)

STATE_LOADING = "loading"
STATE_READY = "ready"
STATE_LISTENING = "listening"
STATE_FINISHING = "finishing"
STATE_ERROR = "error"

WINDOW_TITLE = "Meeting Transcriber"
MIN_WINDOW_WIDTH = 980
MIN_WINDOW_HEIGHT = 620
DEFAULT_WINDOW_WIDTH = 1160
DEFAULT_WINDOW_HEIGHT = 690
MAX_WINDOW_WIDTH = 1160
MAX_WINDOW_HEIGHT = 700


def fit_window_size(avail_width: int, avail_height: int) -> tuple[int, int]:
    """Window inner size that fits the screen's available area (work area).

    At 1920x1080 with 150% Windows scaling the logical work area is only
    about 1280x680, so the old 1160x690 default could run under the taskbar.
    """
    width = min(MAX_WINDOW_WIDTH, max(MIN_WINDOW_WIDTH, int(avail_width) - 32))
    height = min(MAX_WINDOW_HEIGHT, max(MIN_WINDOW_HEIGHT, int(avail_height) - 56))
    return width, height


def centered_position(
    avail_x: int, avail_y: int, avail_width: int, avail_height: int, width: int, height: int
) -> tuple[int, int]:
    """Top-left so the window is centred in the available area (never off-edge)."""
    x = int(avail_x) + max(0, (int(avail_width) - width) // 2)
    y = int(avail_y) + max(0, (int(avail_height) - height) // 2)
    return x, y


def recording_exists(recording_path: str | None) -> bool:
    if not recording_path:
        return False
    try:
        return Path(recording_path).exists()
    except OSError:
        return False


def _repolish(widget: QWidget) -> None:
    style = widget.style()
    style.unpolish(widget)
    style.polish(widget)
    widget.update()


def format_elapsed(seconds: float) -> str:
    total = max(0, int(seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _history_item_text(meeting: Meeting) -> str:
    meta = (
        f"{format_meeting_time(meeting.created_at)} · "
        f"{format_duration(meeting.duration_seconds)}"
    )
    if meeting.second_pass_done:
        meta += " · Second Pass ✓"
    elif not meeting.recording_path:
        meta += " · no recording"
    elif not recording_exists(meeting.recording_path):
        meta += " · recording missing"
    return f"{meeting.title}\n{meta}"


class MainWindow(QMainWindow):
    def __init__(
        self,
        paths: AppPaths,
        settings: AppSettings,
        transcriber: Transcriber | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._paths = paths
        self._settings = settings
        self._theme = settings.theme if settings.theme in VALID_THEMES else THEME_LIGHT
        self._transcriber = (
            transcriber
            if transcriber is not None
            else default_transcriber(fast_live=settings.fast_live)
        )
        self._store: MeetingStore | None
        try:
            self._store = MeetingStore(paths.history_db)
        except Exception:
            self._store = None
        self._words = WordList()
        self._live_lines: list[str] = []
        self._state = STATE_LOADING
        self._capture_worker: CaptureWorker | None = None
        self._transcribe_worker: TranscribeWorker | None = None
        self._cloud_worker: CloudLiveWorker | None = None
        self._model_worker: ModelLoadWorker | None = None
        self._second_pass_worker: SecondPassWorker | None = None
        self._second_pass_meeting: Meeting | None = None
        self._suggest_dialog: SuggestionsDialog | None = None
        self._ai_dialog: AIAssistantDialog | None = None
        self._session_start: float | None = None
        self._session_wall_start: float | None = None
        self._current_meeting_id: int | None = None
        self._last_wav: Path | None = None
        self._capture_cancelled = False
        self._last_status = ""
        self._closing = False
        self._sp_cancelling = False
        self._api_key = ""
        self._ai_key = ""
        self._session_cloud = False
        self._cloud_stop_requested = False
        self._cloud_capture_done = False
        self._cloud_partial = ""
        self._partial_stamp = ""
        self._local_flush_requested = False
        self._cloud_fallback_note = ""
        self._second_pass_cloud = False
        self._second_pass_note = ""
        self._second_pass_note_toast = ""
        self._reload_api_key()
        self._reload_ai_key()

        self.setWindowTitle(WINDOW_TITLE)
        self.setWindowIcon(make_app_icon())
        self.setMinimumSize(MIN_WINDOW_WIDTH, MIN_WINDOW_HEIGHT)
        self._fit_to_screen()

        self._build_ui()
        self._build_shortcuts()
        self.toast = Toast(self)
        self._apply_theme()

        self._timer = QTimer(self)
        self._timer.setInterval(200)
        self._timer.timeout.connect(self._tick)

        self._load_words()
        self._refresh_history(keep_selection=False)
        self._set_state(STATE_LOADING)
        self._status("Opening the local speech model…")
        self._start_model_load()

    # ------------------------------------------------------------------ UI
    def _fit_to_screen(self) -> None:
        screen = QApplication.primaryScreen()
        if screen is None:
            self.resize(DEFAULT_WINDOW_WIDTH, DEFAULT_WINDOW_HEIGHT)
            return
        avail = screen.availableGeometry()
        width, height = fit_window_size(avail.width(), avail.height())
        x, y = centered_position(
            avail.x(), avail.y(), avail.width(), avail.height(), width, height
        )
        self.setGeometry(x, y, width, height)

    def _build_ui(self) -> None:
        root = QWidget(self)
        root.setObjectName("root")
        self.setCentralWidget(root)

        layout = QVBoxLayout(root)
        layout.setContentsMargins(18, 14, 18, 12)
        layout.setSpacing(12)
        layout.addLayout(self._build_header())

        body = QHBoxLayout()
        body.setSpacing(14)

        left = QVBoxLayout()
        left.setSpacing(12)
        left.addWidget(self._build_capture_card())
        left.addWidget(self._build_transcript_card(), 1)
        body.addLayout(left, 1)
        body.addWidget(self._build_sidebar(), 0)
        layout.addLayout(body, 1)

        bar = self.statusBar()
        bar.setSizeGripEnabled(False)
        bar.showMessage("Starting…")
        self._refresh_mode_ui()

    def _build_shortcuts(self) -> None:
        """Keyboard shortcuts for the most common actions."""
        self.toggle_shortcut = QShortcut(QKeySequence("Ctrl+Space"), self)
        self.toggle_shortcut.setContext(Qt.ApplicationShortcut)
        self.toggle_shortcut.activated.connect(self._on_shortcut_toggle)

        self.save_shortcut = QShortcut(QKeySequence("Ctrl+S"), self)
        self.save_shortcut.setContext(Qt.ApplicationShortcut)
        self.save_shortcut.activated.connect(self._save_transcript)

        self.copy_shortcut = QShortcut(QKeySequence("Ctrl+Shift+C"), self)
        self.copy_shortcut.setContext(Qt.ApplicationShortcut)
        self.copy_shortcut.activated.connect(self._copy_transcript)

        self.settings_shortcut = QShortcut(QKeySequence("Ctrl+,"), self)
        self.settings_shortcut.setContext(Qt.ApplicationShortcut)
        self.settings_shortcut.activated.connect(self._open_settings)

    def _on_shortcut_toggle(self) -> None:
        if (
            self._state == STATE_READY
            and self._second_pass_worker is None
            and self.start_btn.isEnabled()
        ):
            self._start_listening()
        elif self._state == STATE_LISTENING:
            self._stop_listening()

    def _build_header(self) -> QHBoxLayout:
        header = QHBoxLayout()
        header.setSpacing(10)

        icon = QLabel()
        icon.setPixmap(make_app_icon().pixmap(36, 36))
        icon.setFixedSize(36, 36)
        header.addWidget(icon)

        titles = QVBoxLayout()
        titles.setSpacing(0)
        title = QLabel("Meeting Transcriber")
        title.setObjectName("appTitle")
        self.header_subtitle = QLabel(
            "Private meeting transcription — everything stays on this PC"
        )
        self.header_subtitle.setObjectName("appSubtitle")
        titles.addWidget(title)
        titles.addWidget(self.header_subtitle)
        header.addLayout(titles)
        header.addStretch(1)

        self.mode_badge = QLabel("100% local  ·  Offline")
        self.mode_badge.setObjectName("badge")
        self.mode_badge.setToolTip(
            "Audio, transcripts, the word list and settings are stored only on this "
            "computer. Meeting Transcriber does not use the network."
        )
        header.addWidget(self.mode_badge)

        # "&&" escapes the ampersand so Qt shows "AI summary & Q&A" (no Alt+Q mnemonic).
        self.ai_btn = QPushButton("AI summary && Q&&A")
        self.ai_btn.setObjectName("secondaryButton")
        self.ai_btn.setCursor(Qt.PointingHandCursor)
        self.ai_btn.setEnabled(False)
        self.ai_btn.setToolTip(
            "AI summary & Q&A will be available after you have a transcript."
        )
        self.ai_btn.clicked.connect(self._open_ai_assistant)
        header.addWidget(self.ai_btn)

        self.settings_btn = QPushButton("Settings")
        self.settings_btn.setObjectName("secondaryButton")
        self.settings_btn.setCursor(Qt.PointingHandCursor)
        self.settings_btn.setToolTip(
            "Transcription mode (Cloud/Offline), API key, recording, cleanup and "
            "appearance (Ctrl+,)"
        )
        self.settings_btn.clicked.connect(self._open_settings)
        header.addWidget(self.settings_btn)

        self.theme_btn = QPushButton("Dark mode")
        self.theme_btn.setObjectName("secondaryButton")
        self.theme_btn.setCursor(Qt.PointingHandCursor)
        self.theme_btn.clicked.connect(self._toggle_theme)
        header.addWidget(self.theme_btn)
        return header

    def _build_capture_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("card")
        v = QVBoxLayout(card)
        v.setContentsMargins(16, 14, 16, 12)
        v.setSpacing(10)

        row = QHBoxLayout()
        row.setSpacing(16)

        self.start_btn = QPushButton("Start listening")
        self.start_btn.setObjectName("startButton")
        self.start_btn.setCursor(Qt.PointingHandCursor)
        self.start_btn.setToolTip(
            "Start capturing microphone + meeting audio (Ctrl+Space to start / stop)"
        )
        self.start_btn.clicked.connect(self._on_start_clicked)
        row.addWidget(self.start_btn, 0, Qt.AlignVCenter)

        info = QVBoxLayout()
        info.setSpacing(7)

        line1 = QHBoxLayout()
        self.status_pill = StatusPill("Loading model…")
        line1.addWidget(self.status_pill)
        line1.addStretch(1)
        self.timer_label = QLabel("00:00:00")
        self.timer_label.setObjectName("timer")
        line1.addWidget(self.timer_label)
        info.addLayout(line1)

        self.meter = LevelMeter()
        info.addWidget(self.meter)

        def build_line2() -> QHBoxLayout:
            # Full-width row below the button so both long labels fit at the
            # minimum window size (e.g. "call audio (others) + microphone").
            line2 = QHBoxLayout()
            line2.setSpacing(10)
            self.sources_label = QLabel("Sources: idle")
            self.sources_label.setObjectName("muted")
            self.model_status = QLabel("Model: loading…")
            self.model_status.setObjectName("modelStatus")
            line2.addWidget(self.sources_label)
            line2.addStretch(1)
            line2.addWidget(self.model_status)
            return line2

        row.addLayout(info, 1)
        v.addLayout(row)
        v.addLayout(build_line2())

        self.cloud_notice = QLabel(CLOUD_NOTICE)
        self.cloud_notice.setObjectName("cloudNotice")
        self.cloud_notice.setWordWrap(True)
        self.cloud_notice.setVisible(False)
        v.addWidget(self.cloud_notice)

        self.capture_note = QLabel(self._recording_note())
        self.capture_note.setObjectName("hint")
        self.capture_note.setWordWrap(True)
        v.addWidget(self.capture_note)
        return card

    def _recording_note(self) -> str:
        if self._settings.record_audio:
            return (
                "Tell participants before you start, and get their agreement "
                "before saving recordings."
            )
        return (
            "Recording is off — only the live transcript will be kept on this PC. "
            "Tell participants before you start."
        )

    def _refresh_recording_note(self) -> None:
        if hasattr(self, "capture_note"):
            self.capture_note.setText(self._recording_note())

    # ----------------------------------------------------------- mode / key
    def _is_cloud_mode(self) -> bool:
        return self._settings.transcription_mode == MODE_CLOUD

    def _reload_api_key(self) -> None:
        """Read the encrypted key from disk (never logs or displays it)."""
        try:
            self._api_key = load_api_key(self._paths.api_key_file)
        except Exception:
            self._api_key = ""

    def _reload_ai_key(self) -> None:
        """Read the optional encrypted Gemini key (never logs or displays it)."""
        try:
            self._ai_key = load_ai_key(self._paths.ai_key_file)
        except Exception:
            self._ai_key = ""

    def _refresh_mode_ui(self) -> None:
        """Header badge, subtitle, Cloud notice and placeholder for the mode."""
        cloud = self._is_cloud_mode()
        if hasattr(self, "header_subtitle"):
            if cloud:
                self.header_subtitle.setText(
                    "Cloud live captions — audio is sent to Deepgram while Cloud mode is on"
                )
            else:
                self.header_subtitle.setText(
                    "Private meeting transcription — everything stays on this PC"
                )
        if hasattr(self, "mode_badge"):
            if cloud and self._api_key:
                self.mode_badge.setText("Cloud  ·  Deepgram Nova-3")
                self.mode_badge.setToolTip(
                    "Cloud mode sends microphone and meeting audio to Deepgram for "
                    "live captions and Second Pass. Switch to Offline in Settings to "
                    "keep everything on this PC."
                )
            elif cloud:
                self.mode_badge.setText("Cloud  ·  API key needed")
                self.mode_badge.setToolTip(
                    "No Deepgram API key is saved. Cloud mode will use Offline mode "
                    "instead until you add a key in Settings."
                )
            else:
                self.mode_badge.setText("100% local  ·  Offline")
                self.mode_badge.setToolTip(
                    "Audio, transcripts, the word list and settings are stored only "
                    "on this computer. Meeting Transcriber does not use the network."
                )
        if hasattr(self, "cloud_notice"):
            self.cloud_notice.setVisible(cloud)
        if hasattr(self, "transcript"):
            if cloud:
                self.transcript.setPlaceholderText(
                    "Your live Cloud captions will appear here when you press Start "
                    "listening.\n\nCloud mode sends audio to Deepgram for transcription."
                )
            else:
                self.transcript.setPlaceholderText(
                    "Your live transcript will appear here when you press Start listening.\n\n"
                    "Only this PC hears and stores it — nothing is uploaded."
                )
        self._refresh_recording_note()
        self._refresh_ai_button()

    def _build_transcript_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("card")
        v = QVBoxLayout(card)
        v.setContentsMargins(14, 12, 14, 12)
        v.setSpacing(8)

        head = QHBoxLayout()
        head.setSpacing(8)
        self.transcript_title = QLabel("Live transcript")
        self.transcript_title.setObjectName("sectionTitle")
        head.addWidget(self.transcript_title)
        self.transcript_hint = QLabel("updates as people speak")
        self.transcript_hint.setObjectName("hint")
        head.addWidget(self.transcript_hint)
        head.addStretch(1)

        self.copy_btn = QPushButton("Copy")
        self.copy_btn.setObjectName("secondaryButton")
        self.copy_btn.setToolTip("Copy the whole transcript to the clipboard (Ctrl+Shift+C)")
        self.copy_btn.clicked.connect(self._copy_transcript)
        head.addWidget(self.copy_btn)

        self.save_btn = QPushButton("Save .txt")
        self.save_btn.setObjectName("secondaryButton")
        self.save_btn.setToolTip("Save the transcript as a text file (Ctrl+S)")
        self.save_btn.clicked.connect(self._save_transcript)
        head.addWidget(self.save_btn)

        self.clear_btn = QPushButton("Clear")
        self.clear_btn.setObjectName("ghostButton")
        self.clear_btn.setToolTip(
            "Clear the transcript from the screen (saved meetings stay in History)"
        )
        self.clear_btn.setEnabled(False)
        self.clear_btn.clicked.connect(self._clear_transcript)
        head.addWidget(self.clear_btn)
        v.addLayout(head)

        self.transcript = QPlainTextEdit()
        self.transcript.setObjectName("transcript")
        self.transcript.setReadOnly(True)
        self.transcript.setLineWrapMode(QPlainTextEdit.WidgetWidth)
        self.transcript.setMinimumHeight(150)
        self.transcript.setPlaceholderText(
            "Your live transcript will appear here when you press Start listening.\n\n"
            "Only this PC hears and stores it — nothing is uploaded."
        )
        v.addWidget(self.transcript, 1)
        return card

    # ------------------------------------------------------------- sidebar
    def _build_sidebar(self) -> QFrame:
        card = QFrame()
        card.setObjectName("card")
        card.setFixedWidth(326)
        outer = QVBoxLayout(card)
        outer.setContentsMargins(14, 12, 14, 12)
        outer.setSpacing(10)

        tabs = QHBoxLayout()
        tabs.setSpacing(6)
        self.words_tab_btn = QPushButton("Word list")
        self.words_tab_btn.setObjectName("tabButton")
        self.words_tab_btn.setCheckable(True)
        self.words_tab_btn.setChecked(True)
        self.words_tab_btn.setCursor(Qt.PointingHandCursor)
        self.words_tab_btn.clicked.connect(lambda: self._show_sidebar_page(0))
        self.history_tab_btn = QPushButton("History")
        self.history_tab_btn.setObjectName("tabButton")
        self.history_tab_btn.setCheckable(True)
        self.history_tab_btn.setCursor(Qt.PointingHandCursor)
        self.history_tab_btn.clicked.connect(lambda: self._show_sidebar_page(1))
        tabs.addWidget(self.words_tab_btn, 1)
        tabs.addWidget(self.history_tab_btn, 1)
        outer.addLayout(tabs)

        self.sidebar_stack = QStackedWidget()
        self.sidebar_stack.addWidget(self._build_words_page())
        self.sidebar_stack.addWidget(self._build_history_page())
        outer.addWidget(self.sidebar_stack, 1)
        return card

    def _show_sidebar_page(self, index: int) -> None:
        index = 1 if index else 0
        self.words_tab_btn.setChecked(index == 0)
        self.history_tab_btn.setChecked(index == 1)
        self.sidebar_stack.setCurrentIndex(index)
        if index == 1:
            self._refresh_history()

    def _build_words_page(self) -> QWidget:
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(8)

        head = QHBoxLayout()
        title = QLabel("Word list")
        title.setObjectName("sectionTitle")
        head.addWidget(title)
        head.addStretch(1)
        self.word_count = QLabel("0 terms")
        self.word_count.setObjectName("muted")
        head.addWidget(self.word_count)
        v.addLayout(head)

        intro = QLabel(
            "Only words you approve are used. Nothing is learned automatically."
        )
        intro.setObjectName("hint")
        intro.setWordWrap(True)
        v.addWidget(intro)

        # ---- approved terms ----
        terms_label = QLabel("Approved names & terms")
        terms_label.setObjectName("fieldLabel")
        v.addWidget(terms_label)

        self.terms_list = QListWidget()
        self.terms_list.setSelectionMode(QListWidget.SingleSelection)
        self.terms_list.setMinimumHeight(70)
        self.terms_list.setToolTip("These names and terms are used as hints for Whisper")
        self.terms_list.itemSelectionChanged.connect(self._refresh_word_actions)
        v.addWidget(self.terms_list, 1)

        self.terms_empty = QLabel(
            "No approved names yet.\nAdd colleagues' names or product terms below."
        )
        self.terms_empty.setObjectName("hint")
        self.terms_empty.setWordWrap(True)
        self.terms_empty.setAlignment(Qt.AlignCenter)
        self.terms_empty.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        v.addWidget(self.terms_empty, 1)

        term_row = QHBoxLayout()
        term_row.setSpacing(6)
        self.term_input = QLineEdit()
        self.term_input.setPlaceholderText("Add a name or term…")
        self.term_input.setMaxLength(80)
        self.term_input.returnPressed.connect(self._add_term)
        term_row.addWidget(self.term_input, 1)
        self.add_term_btn = QPushButton("Add")
        self.add_term_btn.setObjectName("secondaryButton")
        self.add_term_btn.clicked.connect(self._add_term)
        term_row.addWidget(self.add_term_btn)
        v.addLayout(term_row)

        term_actions = QHBoxLayout()
        self.remove_term_btn = QPushButton("Remove selected")
        self.remove_term_btn.setObjectName("ghostButton")
        self.remove_term_btn.setToolTip("Select a word in the list above first")
        self.remove_term_btn.clicked.connect(self._remove_term)
        term_actions.addWidget(self.remove_term_btn)
        term_actions.addStretch(1)
        v.addLayout(term_actions)

        divider = QFrame()
        divider.setObjectName("divider")
        v.addWidget(divider)

        # ---- corrections ----
        corr_label = QLabel("Corrections (wrong → right)")
        corr_label.setObjectName("fieldLabel")
        v.addWidget(corr_label)

        self.corr_list = QListWidget()
        self.corr_list.setSelectionMode(QListWidget.SingleSelection)
        self.corr_list.setMinimumHeight(64)
        self.corr_list.setToolTip("Fixed words are replaced in the next chunk")
        self.corr_list.itemSelectionChanged.connect(self._refresh_word_actions)
        v.addWidget(self.corr_list, 1)

        self.corr_empty = QLabel(
            "No corrections yet.\nFix a word Whisper keeps hearing wrong."
        )
        self.corr_empty.setObjectName("hint")
        self.corr_empty.setWordWrap(True)
        self.corr_empty.setAlignment(Qt.AlignCenter)
        self.corr_empty.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        v.addWidget(self.corr_empty, 1)

        corr_row = QHBoxLayout()
        corr_row.setSpacing(6)
        self.wrong_input = QLineEdit()
        self.wrong_input.setPlaceholderText("Heard as")
        self.wrong_input.setMaxLength(80)
        self.right_input = QLineEdit()
        self.right_input.setPlaceholderText("Should be")
        self.right_input.setMaxLength(80)
        self.right_input.returnPressed.connect(self._add_correction)
        arrow = QLabel("→")
        arrow.setObjectName("muted")
        corr_row.addWidget(self.wrong_input, 1)
        corr_row.addWidget(arrow)
        corr_row.addWidget(self.right_input, 1)
        v.addLayout(corr_row)

        corr_actions = QHBoxLayout()
        self.add_corr_btn = QPushButton("Add correction")
        self.add_corr_btn.setObjectName("secondaryButton")
        self.add_corr_btn.clicked.connect(self._add_correction)
        corr_actions.addWidget(self.add_corr_btn)
        self.remove_corr_btn = QPushButton("Remove selected")
        self.remove_corr_btn.setObjectName("ghostButton")
        self.remove_corr_btn.setToolTip("Select a correction in the list above first")
        self.remove_corr_btn.clicked.connect(self._remove_correction)
        corr_actions.addWidget(self.remove_corr_btn)
        corr_actions.addStretch(1)
        v.addLayout(corr_actions)

        divider2 = QFrame()
        divider2.setObjectName("divider")
        v.addWidget(divider2)

        # ---- team sharing + suggestions ----
        share_row = QHBoxLayout()
        share_row.setSpacing(4)
        self.import_words_btn = QPushButton("Import")
        self.import_words_btn.setObjectName("ghostButton")
        self.import_words_btn.setToolTip(
            "Import a colleague's word list (JSON) and merge it with yours"
        )
        self.import_words_btn.clicked.connect(self._import_words)
        self.export_words_btn = QPushButton("Export")
        self.export_words_btn.setObjectName("ghostButton")
        self.export_words_btn.setToolTip(
            "Export your approved word list as JSON to share with the team"
        )
        self.export_words_btn.clicked.connect(self._export_words)
        self.suggest_btn = QPushButton("Suggest words…")
        self.suggest_btn.setObjectName("ghostButton")
        self.suggest_btn.setToolTip(
            "Find frequent words in the current transcript and choose which to approve"
        )
        self.suggest_btn.clicked.connect(self._suggest_from_transcript)
        self.suggest_btn.setEnabled(False)
        share_row.addWidget(self.import_words_btn)
        share_row.addWidget(self.export_words_btn)
        share_row.addWidget(self.suggest_btn)
        share_row.addStretch(1)
        v.addLayout(share_row)
        return page

    def _build_history_page(self) -> QWidget:
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(8)

        head = QHBoxLayout()
        title = QLabel("Meeting history")
        title.setObjectName("sectionTitle")
        head.addWidget(title)
        head.addStretch(1)
        self.history_count = QLabel("0 saved")
        self.history_count.setObjectName("muted")
        head.addWidget(self.history_count)
        v.addLayout(head)

        intro = QLabel(
            "Meetings with speech are saved here automatically on this PC. Open one "
            "to read it again, or run Second Pass on its recording."
        )
        intro.setObjectName("hint")
        intro.setWordWrap(True)
        v.addWidget(intro)

        self.history_list = QListWidget()
        self.history_list.setSelectionMode(QListWidget.SingleSelection)
        self.history_list.setMinimumHeight(110)
        self.history_list.setToolTip(
            "Double-click a meeting to open its saved transcript"
        )
        self.history_list.currentItemChanged.connect(
            lambda *_: self._refresh_history_actions()
        )
        self.history_list.itemDoubleClicked.connect(
            lambda *_: self._open_selected_meeting()
        )
        v.addWidget(self.history_list, 1)

        self.history_empty = QLabel(
            "No saved meetings yet.\nStop a session with speech and it will appear here."
        )
        self.history_empty.setObjectName("hint")
        self.history_empty.setWordWrap(True)
        self.history_empty.setAlignment(Qt.AlignCenter)
        self.history_empty.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        v.addWidget(self.history_empty, 1)

        actions = QHBoxLayout()
        actions.setSpacing(6)
        self.open_meeting_btn = QPushButton("Open")
        self.open_meeting_btn.setObjectName("secondaryButton")
        self.open_meeting_btn.clicked.connect(self._open_selected_meeting)
        self.rename_meeting_btn = QPushButton("Rename")
        self.rename_meeting_btn.setObjectName("secondaryButton")
        self.rename_meeting_btn.clicked.connect(self._rename_selected_meeting)
        self.delete_meeting_btn = QPushButton("Delete")
        self.delete_meeting_btn.setObjectName("ghostButton")
        self.delete_meeting_btn.clicked.connect(self._delete_selected_meeting)
        actions.addWidget(self.open_meeting_btn)
        actions.addWidget(self.rename_meeting_btn)
        actions.addWidget(self.delete_meeting_btn)
        actions.addStretch(1)
        v.addLayout(actions)

        divider = QFrame()
        divider.setObjectName("divider")
        v.addWidget(divider)

        sp_row = QHBoxLayout()
        sp_row.setSpacing(6)
        self.second_pass_btn = QPushButton("Run Second Pass")
        self.second_pass_btn.setObjectName("secondaryButton")
        self.second_pass_btn.setToolTip(
            "Re-transcribe the saved recording with full context for a more accurate "
            "transcript"
        )
        self.second_pass_btn.clicked.connect(lambda: self._start_second_pass())
        sp_row.addWidget(self.second_pass_btn)
        sp_row.addStretch(1)
        v.addLayout(sp_row)

        self.sp_label = QLabel("")
        self.sp_label.setObjectName("hint")
        self.sp_label.setWordWrap(True)
        self.sp_label.setVisible(False)
        v.addWidget(self.sp_label)

        self.sp_bar = QProgressBar()
        self.sp_bar.setRange(0, 100)
        self.sp_bar.setValue(0)
        self.sp_bar.setTextVisible(False)
        self.sp_bar.setFixedHeight(10)
        self.sp_bar.setVisible(False)
        v.addWidget(self.sp_bar)

        self.cancel_sp_btn = QPushButton("Cancel Second Pass")
        self.cancel_sp_btn.setObjectName("ghostButton")
        self.cancel_sp_btn.clicked.connect(self._cancel_second_pass)
        self.cancel_sp_btn.setVisible(False)
        v.addWidget(self.cancel_sp_btn, 0, Qt.AlignLeft)

        hint = QLabel(
            "Second Pass listens to the whole saved recording again with wider search "
            "and full context. It replaces the transcript in history; the original "
            "live version is kept in the database."
        )
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        v.addWidget(hint)
        return page

    # --------------------------------------------------------------- theme
    def _apply_theme(self) -> None:
        app = QApplication.instance()
        if app is not None:
            apply_theme(app, self._theme)
        bg, bar, hot, clip = meter_colors(self._theme)
        self.meter.set_colors(bg, bar, hot, clip)
        if self._theme == THEME_DARK:
            self.theme_btn.setText("Light mode")
            self.theme_btn.setToolTip("Switch to light theme")
        else:
            self.theme_btn.setText("Dark mode")
            self.theme_btn.setToolTip("Switch to dark theme")

    def _toggle_theme(self) -> None:
        new_theme = THEME_LIGHT if self._theme == THEME_DARK else THEME_DARK
        self._theme = new_theme
        self._settings.theme = new_theme
        self._settings.save(self._paths.settings_file)
        self._apply_theme()
        self._status(
            "Dark theme applied." if new_theme == THEME_DARK else "Light theme applied."
        )

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt name)
        super().resizeEvent(event)
        toast = getattr(self, "toast", None)
        if toast is not None and not toast.isHidden():
            toast.reposition()

    # --------------------------------------------------------------- state
    def _status(self, message: str, timeout: int = 0) -> None:
        self._last_status = message
        self.statusBar().showMessage(message, timeout)

    def _toast(self, message: str, timeout_ms: int = 4200) -> None:
        if self._closing:
            return
        try:
            self.toast.show_message(message, timeout_ms)
        except Exception:
            pass

    def _set_state(self, state: str) -> None:
        self._state = state
        if state == STATE_LOADING:
            self.status_pill.set_state("Loading model…", "loading")
            self.start_btn.setText("Start listening")
            self.start_btn.setEnabled(False)
            self._set_listening_property(False)
        elif state == STATE_READY:
            self.status_pill.set_state("Ready", "ready")
            self.start_btn.setText("Start listening")
            self.start_btn.setEnabled(True)
            self._set_listening_property(False)
        elif state == STATE_LISTENING:
            self.status_pill.set_state("Listening", "listening")
            self.start_btn.setText("Stop")
            self.start_btn.setEnabled(True)
            self._set_listening_property(True)
        elif state == STATE_FINISHING:
            self.status_pill.set_state("Finishing…", "busy")
            self.start_btn.setText("Finishing…")
            self.start_btn.setEnabled(False)
            self._set_listening_property(False)
        else:
            self.status_pill.set_state("Not ready", "error")
            self.start_btn.setText("Start listening")
            self.start_btn.setEnabled(False)
            self._set_listening_property(False)
        if state == STATE_READY and self._second_pass_worker is not None:
            self.start_btn.setEnabled(False)
        self._refresh_history_actions()
        self._refresh_clear_button()
        self._update_window_title()

    def _update_window_title(self) -> None:
        """Show the current activity in the taskbar title."""
        if self._second_pass_worker is not None:
            if self._sp_cancelling:
                suffix = "Cancelling Second Pass…"
            else:
                value = self.sp_bar.value() if hasattr(self, "sp_bar") else 0
                suffix = f"Second Pass {value}%"
            self.setWindowTitle(f"{WINDOW_TITLE} — {suffix}")
            return
        suffixes = {
            STATE_LOADING: "Loading model…",
            STATE_READY: "",
            STATE_LISTENING: (
                "Listening · Cloud" if self._session_cloud else "Listening"
            ),
            STATE_FINISHING: "Finishing…",
            STATE_ERROR: "Not ready",
        }
        suffix = suffixes.get(self._state, "")
        self.setWindowTitle(f"{WINDOW_TITLE} — {suffix}" if suffix else WINDOW_TITLE)

    def _refresh_clear_button(self) -> None:
        if not hasattr(self, "clear_btn"):
            return
        self.clear_btn.setEnabled(
            bool(self._live_lines) and self._state == STATE_READY
        )

    def _set_listening_property(self, listening: bool) -> None:
        self.start_btn.setProperty("listening", "true" if listening else "false")
        _repolish(self.start_btn)

    # ------------------------------------------------------------ model load
    def _start_model_load(self) -> None:
        worker = ModelLoadWorker(self._transcriber, self)
        worker.loaded.connect(self._on_model_loaded)
        worker.failed.connect(self._on_model_failed)
        self._model_worker = worker
        worker.start()

    def _on_model_loaded(self) -> None:
        if self._closing:
            return
        self._transcribe_worker = TranscribeWorker(self._transcriber, self)
        self._transcribe_worker.lines_ready.connect(self._on_lines_ready)
        self._transcribe_worker.error.connect(self._on_transcribe_error)
        self._transcribe_worker.flushed.connect(self._on_transcribe_flushed)
        self._transcribe_worker.set_words(self._words)
        self._transcribe_worker.start()
        self._refresh_model_status()
        self._set_state(STATE_READY)
        if self._is_cloud_mode():
            if self._api_key:
                self._status(
                    "Models loaded. Cloud mode ready: live audio goes to Deepgram "
                    "when you start; Offline backup is ready."
                )
            else:
                self._status(
                    "Models loaded. Cloud mode needs a Deepgram API key in Settings — "
                    "Offline mode will be used until then."
                )
            return
        live = getattr(self._transcriber, "live_model_name", None)
        second = getattr(self._transcriber, "model_size", None)
        if live and second and live != second:
            self._status(
                f"Models loaded: {live} for live captions, {second} for Second "
                "Pass. Ready to transcribe."
            )
        elif getattr(self._transcriber, "fast_live_error", None) and getattr(
            self._transcriber, "fast_live", False
        ):
            self._status(
                "Model loaded. tiny.en was not found, so live captions use base.en."
            )
        else:
            self._status("Model loaded. Ready to transcribe.")

    def _refresh_model_status(self) -> None:
        """Show which local models are active (live vs accurate Second Pass)."""
        if not hasattr(self, "model_status"):
            return
        live = getattr(self._transcriber, "live_model_name", None)
        second = getattr(self._transcriber, "model_size", None)
        threads = getattr(self._transcriber, "cpu_threads", None)
        if self._is_cloud_mode():
            if self._api_key:
                self.model_status.setText(
                    "Live: Deepgram Nova-3 (Cloud) · offline backup ready"
                )
                tip = (
                    "Cloud live captions: Deepgram Nova-3 using your own API key.\n"
                    "Offline backup: local speech models are loaded and ready if "
                    "the cloud is unavailable."
                )
            else:
                self.model_status.setText(
                    "Cloud key needed · offline backup ready"
                )
                tip = (
                    "No Deepgram API key is saved, so Offline mode will be used "
                    "until you add one in Settings."
                )
            if live and second:
                tip += f"\nLocal backup: live {live}, Second Pass {second}."
            if isinstance(threads, int) and threads > 0:
                tip += f" {threads} CPU threads."
            self.model_status.setToolTip(tip)
            return
        detail = "CPU only on this PC; nothing leaves the computer."
        if isinstance(threads, int) and threads > 0:
            detail += f" {threads} CPU threads."
        if live and second:
            if live != second:
                self.model_status.setText(
                    f"Live {live} · Second Pass {second} · loaded"
                )
                tip = (
                    f"Live captions: {live} (fast).\n"
                    f"Second Pass: {second} (accurate saved transcript).\n"
                    + detail
                )
            else:
                self.model_status.setText(
                    f"Model {second} · CPU · offline · loaded"
                )
                tip = f"Live captions and Second Pass: {second}.\n" + detail
            error = getattr(self._transcriber, "fast_live_error", None)
            if error and getattr(self._transcriber, "fast_live", False):
                tip += (
                    "\nFast live model tiny.en could not be loaded; live "
                    f"captions use {second}.\n{error}"
                )
            self.model_status.setToolTip(tip)
        else:
            self.model_status.setText("Model loaded")
            self.model_status.setToolTip(detail)

    def _on_model_failed(self, message: str) -> None:
        if self._closing:
            return
        self._set_state(STATE_ERROR)
        self.model_status.setText("Model not loaded")
        self._status("The speech model could not be loaded.")
        model_name = getattr(self._transcriber, "model_size", "base.en")
        QMessageBox.warning(
            self,
            "Could not load the speech model",
            f"Meeting Transcriber could not open the local {model_name} model.\n\n"
            f"{message}\n\n"
            "Check that the model is present on this PC, then restart the app.",
        )

    # -------------------------------------------------------------- capture
    def _on_start_clicked(self) -> None:
        if self._state == STATE_READY:
            self._start_listening()
        elif self._state == STATE_LISTENING:
            self._stop_listening()

    def _start_listening(self) -> None:
        if (
            self._state != STATE_READY
            or self._transcribe_worker is None
            or self._second_pass_worker is not None
        ):
            return

        cloud_requested = self._is_cloud_mode()
        cloud_key = self._api_key
        if cloud_requested and not cloud_key:
            # The key file may have been added or removed outside the app.
            self._reload_api_key()
            cloud_key = self._api_key
        notice = ""
        toast = ""
        if cloud_requested and not cloud_key:
            cloud_requested = False
            notice = (
                "Cloud mode needs a Deepgram API key in Settings. Started in "
                "Offline mode for this meeting."
            )
            toast = "No Deepgram API key — using Offline mode."

        wav_path: Path | None = None
        if self._settings.record_audio:
            try:
                wav_path = new_recording_path(self._paths.recordings_dir)
            except Exception:
                wav_path = None
        self._last_wav = wav_path
        self._current_meeting_id = None
        self._session_wall_start = time.time()
        self._capture_cancelled = False
        self._live_lines.clear()
        self.transcript.clear()
        self._cloud_partial = ""
        self._partial_stamp = ""
        self._cloud_stop_requested = False
        self._cloud_capture_done = False
        self._local_flush_requested = False
        self._cloud_fallback_note = ""
        self._session_cloud = False
        self._refresh_suggest_button()
        self._refresh_clear_button()
        self._set_transcript_header(
            "Live transcript",
            (
                "Cloud live captions · Deepgram Nova-3"
                if cloud_requested
                else "updates as people speak"
            ),
        )

        capture = CaptureWorker(wav_path, self)
        capture.started_ok.connect(self._on_capture_started)
        capture.chunk_ready.connect(self._on_chunk)
        capture.level_changed.connect(self.meter.set_level)
        capture.warning.connect(self._on_capture_warning)
        capture.error.connect(self._on_capture_error)
        capture.finished_ok.connect(self._on_capture_finished)
        self._capture_worker = capture

        cloud_worker: CloudLiveWorker | None = None
        if cloud_requested:
            try:
                words = WordList(
                    terms=list(self._words.terms),
                    corrections=dict(self._words.corrections),
                )
                cloud_worker = CloudLiveWorker(cloud_key, words, self)
                cloud_worker.connected.connect(self._on_cloud_connected)
                cloud_worker.partial_line.connect(self._on_cloud_partial)
                cloud_worker.final_line.connect(self._on_cloud_final)
                cloud_worker.failed.connect(self._on_cloud_failed)
                cloud_worker.finished.connect(self._on_cloud_thread_finished)
                self._cloud_worker = cloud_worker
                self._session_cloud = True
            except Exception as exc:
                cloud_worker = None
                self._cloud_worker = None
                self._session_cloud = False
                cloud_requested = False
                notice = (
                    f"Cloud live captions could not start ({exc}). Using Offline "
                    "mode for this meeting."
                )
                toast = "Cloud unavailable — using Offline mode."
                self._set_transcript_header(
                    "Live transcript", "updates as people speak"
                )

        self._session_start = time.monotonic()
        self.timer_label.setText("00:00:00")
        self.meter.set_level(0.0)
        self.sources_label.setToolTip("")
        self._set_state(STATE_LISTENING)
        self._timer.start()
        if cloud_worker is not None:
            cloud_worker.start()
        capture.start()
        if notice:
            self._status(notice)
            self._toast(toast or notice, 6500)
        elif cloud_requested:
            self._status(
                "Listening in Cloud mode — audio is sent to Deepgram. Speak normally."
            )
        else:
            self._status("Listening… speak normally, or play the meeting audio.")

    def _stop_listening(self) -> None:
        worker = self._capture_worker
        if self._state != STATE_LISTENING or worker is None:
            return
        self._set_state(STATE_FINISHING)
        self._status("Finishing the last words…")
        worker.request_stop()
        cloud = self._cloud_worker
        if self._session_cloud and cloud is not None:
            self._cloud_stop_requested = True
            try:
                cloud.request_stop()
            except Exception:
                pass

    def _on_capture_started(self, labels: list) -> None:
        if labels:
            self.sources_label.setText("Sources: " + "  +  ".join(labels))
        else:
            self.sources_label.setText("Sources: none")

    def _on_capture_warning(self, message: str) -> None:
        worker = self._capture_worker
        self.sources_label.setToolTip(message)
        if worker is None:
            return
        if self._closing or self._state != STATE_LISTENING:
            worker.answer_warning(False)
            return
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Warning)
        box.setWindowTitle("Call audio cannot be captured")
        box.setText("Windows is playing sound to a device that cannot be captured.")
        box.setInformativeText(
            message
            + "\n\nSwitch Windows sound to laptop speakers or wired headphones, "
            "cancel, then press Start listening again. Or continue now with only your "
            "microphone (you will still hear the meeting, but only your own voice is "
            "transcribed)."
        )
        mic_btn = box.addButton("Use microphone only", QMessageBox.AcceptRole)
        cancel_btn = box.addButton("Cancel", QMessageBox.RejectRole)
        box.setDefaultButton(mic_btn)
        box.setEscapeButton(cancel_btn)
        box.exec()
        mic_only = box.clickedButton() is mic_btn
        self._capture_cancelled = not mic_only
        worker.answer_warning(mic_only)
        if mic_only:
            self._status("Continuing with microphone only (call audio is not captured).")
        else:
            self._status(
                "Capture cancelled. Switch output to speakers or wired headphones, "
                "then press Start listening."
            )

    def _on_capture_error(self, message: str) -> None:
        if self._closing:
            return
        if self._state in (STATE_LOADING, STATE_ERROR):
            return
        self._status("Audio problem: " + message)
        QMessageBox.warning(
            self,
            "Audio capture problem",
            "Meeting Transcriber could not keep capturing audio.\n\n" + message,
        )

    def _on_capture_finished(self, wav_path: object) -> None:
        self._timer.stop()
        self._capture_worker = None
        if self._session_start is not None:
            self.timer_label.setText(
                format_elapsed(time.monotonic() - self._session_start)
            )
        self.meter.set_level(0.0)
        if self._state == STATE_ERROR or self._state == STATE_LOADING:
            return
        if wav_path:
            self._last_wav = Path(str(wav_path))
            self._status(f"Recording saved locally: {self._last_wav}")
        if self._capture_cancelled:
            self._last_wav = None
            self._session_wall_start = None
        self.sources_label.setText("Sources: idle")
        self._session_start = None
        self._cloud_capture_done = True
        self._set_state(STATE_FINISHING)
        if self._session_cloud and self._cloud_worker is not None:
            # Cloud mode: wait for the stream to deliver the last words, then
            # _on_cloud_thread_finished completes the stop.
            if not self._cloud_stop_requested:
                self._cloud_stop_requested = True
                try:
                    self._cloud_worker.request_stop()
                except Exception:
                    pass
            return
        self._request_local_flush()

    def _request_local_flush(self) -> None:
        if self._local_flush_requested:
            return
        self._local_flush_requested = True
        if self._transcribe_worker is not None:
            self._transcribe_worker.request_flush()
        else:
            self._set_state(STATE_READY)

    def _on_chunk(self, audio: object) -> None:
        cloud = self._cloud_worker
        if self._session_cloud and cloud is not None:
            try:
                cloud.submit(audio)
            except Exception:
                pass
            return
        if self._transcribe_worker is None:
            return
        self._transcribe_worker.submit(audio)

    def _on_lines_ready(self, lines: list) -> None:
        stamp = time.strftime("%H:%M:%S")
        for text in lines:
            line = f"[{stamp}] {text}"
            self._live_lines.append(line)
            self.transcript.appendPlainText(line)
        bar = self.transcript.verticalScrollBar()
        bar.setValue(bar.maximum())
        self._refresh_suggest_button()
        self._refresh_clear_button()
        self._autosave_live()

    # ------------------------------------------------------------ cloud live
    def _partial_transcript_text(self) -> str:
        lines = list(self._live_lines)
        if self._cloud_partial:
            stamp = self._partial_stamp or time.strftime("%H:%M:%S")
            lines.append(f"[{stamp}] {self._cloud_partial}")
        return "\n".join(lines)

    def _render_transcript_view(self) -> None:
        self.transcript.setPlainText(self._partial_transcript_text())
        bar = self.transcript.verticalScrollBar()
        bar.setValue(bar.maximum())

    def _clear_cloud_partial(self) -> None:
        had_partial = bool(self._cloud_partial)
        self._cloud_partial = ""
        self._partial_stamp = ""
        if had_partial:
            self._render_transcript_view()

    def _on_cloud_connected(self) -> None:
        if self._closing or not self._session_cloud:
            return
        if self._state == STATE_LISTENING:
            self._status(
                "Cloud live captions connected (Deepgram Nova-3). Speak normally."
            )

    def _on_cloud_partial(self, text: str) -> None:
        if self._closing or not self._session_cloud:
            return
        if self._state not in (STATE_LISTENING, STATE_FINISHING):
            return
        clean = " ".join(str(text or "").split())
        if clean:
            if not self._partial_stamp:
                self._partial_stamp = time.strftime("%H:%M:%S")
            self._cloud_partial = clean
        else:
            self._cloud_partial = ""
            self._partial_stamp = ""
        self._render_transcript_view()

    def _on_cloud_final(self, text: str) -> None:
        if self._closing or not self._session_cloud:
            return
        clean = " ".join(str(text or "").split())
        stamp = self._partial_stamp or time.strftime("%H:%M:%S")
        self._cloud_partial = ""
        self._partial_stamp = ""
        if clean:
            line = f"[{stamp}] {clean}"
            self._live_lines.append(line)
            self._refresh_suggest_button()
            self._refresh_clear_button()
            self._autosave_live()
        self._render_transcript_view()

    def _on_cloud_failed(self, message: str) -> None:
        if self._closing or not self._session_cloud:
            return
        self._session_cloud = False
        self._cloud_stop_requested = False
        self._clear_cloud_partial()
        self._cloud_fallback_note = (
            f"Cloud captions stopped: {message} Switched to Offline mode for the "
            "rest of this meeting."
        )
        self._status(self._cloud_fallback_note, 0)
        self._toast("Cloud unavailable — switched to Offline backup.", 7000)
        if self._state == STATE_FINISHING and self._capture_worker is None:
            self._request_local_flush()

    def _on_cloud_thread_finished(self) -> None:
        worker = self._cloud_worker
        if worker is not None:
            try:
                worker.wait(500)
            except Exception:
                pass
        self._cloud_worker = None
        self._cloud_stop_requested = False
        if self._closing:
            return
        if self._session_cloud:
            if self._cloud_capture_done and self._state == STATE_FINISHING:
                self._complete_stop()
            return
        # Fell back to Offline mid-meeting: finish through the local transcriber.
        if self._cloud_capture_done and self._state == STATE_FINISHING:
            self._request_local_flush()

    def _on_transcribe_error(self, message: str) -> None:
        self._status("Transcription error: " + message, 8000)

    def _complete_stop(self) -> None:
        if self._state != STATE_FINISHING:
            return
        cancelled = self._capture_cancelled
        if self._cloud_partial:
            self._cloud_partial = ""
            self._partial_stamp = ""
            self._render_transcript_view()
        else:
            self._partial_stamp = ""
        self._session_cloud = False
        self._set_state(STATE_READY)
        fallback_note = self._cloud_fallback_note
        self._cloud_fallback_note = ""
        if cancelled:
            self._capture_cancelled = False
            status = "Capture cancelled. Nothing was recorded."
            if fallback_note:
                status += " " + fallback_note
            self._status(status)
            return
        self._finalize_live_meeting()
        if self._last_wav is not None and self._last_wav.exists():
            status = (
                "Stopped. Transcript updated — recording saved to "
                f"{self._last_wav}"
            )
        else:
            status = "Stopped. Transcript updated."
        if fallback_note:
            status += " " + fallback_note
        self._status(status)

    def _on_transcribe_flushed(self) -> None:
        if self._state != STATE_FINISHING:
            return
        self._complete_stop()

    def _tick(self) -> None:
        if self._session_start is None:
            return
        self.timer_label.setText(
            format_elapsed(time.monotonic() - self._session_start)
        )

    # -------------------------------------------------------- auto-save/history
    def _autosave_live(self) -> None:
        if self._store is None or self._session_wall_start is None:
            return
        text = "\n".join(self._live_lines)
        if not text.strip():
            return
        duration = max(0.0, time.time() - self._session_wall_start)
        recording = None
        if self._last_wav is not None:
            try:
                if self._last_wav.exists():
                    recording = str(self._last_wav)
            except OSError:
                recording = None
        try:
            if self._current_meeting_id is None:
                meeting = self._store.add_meeting(
                    default_meeting_title(self._session_wall_start),
                    created_at=self._session_wall_start,
                    duration_seconds=duration,
                    recording_path=recording,
                    transcript=text,
                )
                self._current_meeting_id = meeting.id
            else:
                self._store.update_transcript(
                    self._current_meeting_id,
                    text,
                    duration_seconds=duration,
                    recording_path=recording,
                )
        except Exception:
            return
        self._refresh_history(select_id=self._current_meeting_id)

    def _finalize_live_meeting(self) -> None:
        if self._session_wall_start is None:
            return
        self._autosave_live()
        saved_id = self._current_meeting_id
        self._session_wall_start = None
        if self._store is None or saved_id is None or not self._live_lines:
            return
        try:
            meeting = self._store.get_meeting(saved_id)
        except Exception:
            meeting = None
        if meeting is None:
            return
        self._set_transcript_header("Live transcript", meeting.title)
        self._refresh_history(select_id=meeting.id)
        self._toast(f"Saved to history: {meeting.title}")
        self._maybe_suggest_words(auto=True)

    def _selected_meeting_id(self) -> int | None:
        item = self.history_list.currentItem()
        if item is None:
            return None
        value = item.data(Qt.UserRole)
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    def _selected_meeting(self) -> Meeting | None:
        if self._store is None:
            return None
        meeting_id = self._selected_meeting_id()
        if meeting_id is None:
            return None
        try:
            return self._store.get_meeting(meeting_id)
        except Exception:
            return None

    def _refresh_history(
        self, select_id: int | None = None, *, keep_selection: bool = True
    ) -> None:
        if not hasattr(self, "history_list"):
            return
        if self._store is None:
            meetings: list[Meeting] = []
        else:
            try:
                meetings = self._store.list_meetings()
            except Exception:
                meetings = []
        if select_id is None and keep_selection:
            current_id = self._selected_meeting_id()
        else:
            current_id = select_id
        self.history_list.blockSignals(True)
        self.history_list.clear()
        for meeting in meetings:
            item = QListWidgetItem(_history_item_text(meeting))
            item.setData(Qt.UserRole, meeting.id)
            tip = (
                f"{meeting.title}\n{format_meeting_time(meeting.created_at)} · "
                f"{format_duration(meeting.duration_seconds)}"
            )
            if meeting.recording_path:
                if recording_exists(meeting.recording_path):
                    tip += f"\nRecording: {meeting.recording_path}"
                else:
                    tip += (
                        "\nRecording file missing (moved or deleted outside the "
                        f"app): {meeting.recording_path}"
                    )
            else:
                tip += "\nNo recording saved"
            item.setToolTip(tip)
            self.history_list.addItem(item)
            if meeting.id == current_id:
                self.history_list.setCurrentItem(item)
        self.history_list.blockSignals(False)
        has_any = bool(meetings)
        self.history_list.setVisible(has_any)
        self.history_empty.setVisible(not has_any)
        self.history_count.setText(f"{len(meetings)} saved")
        self._refresh_history_actions()

    def _refresh_history_actions(self) -> None:
        if not hasattr(self, "open_meeting_btn"):
            return
        meeting = self._selected_meeting()
        has_sel = meeting is not None
        idle = self._state == STATE_READY and self._second_pass_worker is None
        self.open_meeting_btn.setEnabled(has_sel and idle)
        self.rename_meeting_btn.setEnabled(has_sel and idle)
        self.delete_meeting_btn.setEnabled(has_sel and idle)
        recording = meeting.recording_path if meeting is not None else None
        recording_ok = recording_exists(recording)
        can_second_pass = has_sel and idle and recording_ok
        self.second_pass_btn.setEnabled(can_second_pass)
        if has_sel:
            if can_second_pass or not idle:
                tip = (
                    "Re-transcribe the saved recording with full context and wider "
                    "search for a more accurate transcript"
                )
            elif not recording:
                tip = "No recording was saved for this meeting"
            else:
                tip = f"The recording file was not found:\n{recording}"
            self.second_pass_btn.setToolTip(tip)
        self._refresh_ai_button()

    def _set_transcript_header(self, title: str, subtitle: str) -> None:
        self.transcript_title.setText(title)
        self.transcript_hint.setText(subtitle)
        self.transcript_hint.setToolTip(subtitle)

    def _load_meeting_into_view(
        self, meeting: Meeting, header_title: str = "Saved transcript"
    ) -> None:
        self._session_wall_start = None
        self._current_meeting_id = meeting.id
        text = meeting.transcript or ""
        self._live_lines = text.splitlines() if text.strip() else []
        self.transcript.setPlainText("\n".join(self._live_lines))
        bar = self.transcript.verticalScrollBar()
        bar.setValue(0)
        self._set_transcript_header(header_title, meeting.title)
        self._refresh_suggest_button()
        self._refresh_clear_button()

    def _open_selected_meeting(self) -> None:
        if self._state != STATE_READY or self._second_pass_worker is not None:
            self._status("Stop listening (or wait for Second Pass) before opening a saved meeting.")
            return
        meeting = self._selected_meeting()
        if meeting is None:
            self._status("Select a meeting in History first.")
            return
        self._load_meeting_into_view(meeting, "Saved transcript")
        self._refresh_history(select_id=meeting.id)
        self._status(f"Opened “{meeting.title}” from history.")

    def _ask_meeting_title(self, current: str) -> str | None:
        text, ok = QInputDialog.getText(
            self, "Rename meeting", "Meeting title:", QLineEdit.Normal, current
        )
        if not ok:
            return None
        clean = str(text).strip()
        return clean[:120] if clean else None

    def _rename_selected_meeting(self) -> None:
        if self._state != STATE_READY or self._second_pass_worker is not None:
            self._status("Rename is available when not listening or running Second Pass.")
            return
        meeting = self._selected_meeting()
        if meeting is None or self._store is None:
            self._status("Select a meeting in History first.")
            return
        new_title = self._ask_meeting_title(meeting.title)
        if not new_title or new_title == meeting.title:
            return
        try:
            renamed = self._store.rename_meeting(meeting.id, new_title)
        except Exception as exc:
            QMessageBox.warning(
                self, "Could not rename meeting", f"Could not update history:\n{exc}"
            )
            return
        if not renamed:
            return
        if self._current_meeting_id == meeting.id:
            self.transcript_hint.setText(new_title)
            self.transcript_hint.setToolTip(new_title)
        self._refresh_history(select_id=meeting.id)
        self._status(f"Renamed meeting to “{new_title}”.")
        self._toast(f"Renamed to “{new_title}”")

    def _confirm_delete_meeting(self, meeting: Meeting) -> bool:
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Question)
        box.setWindowTitle("Delete meeting")
        box.setText(f"Delete “{meeting.title}” from history?")
        info = "The transcript saved in history will be removed."
        if meeting.recording_path:
            info += (
                "\n\nThe audio recording file stays in your Recordings folder on this "
                "PC (you can delete old recordings in Settings)."
            )
        box.setInformativeText(info)
        delete_btn = box.addButton("Delete", QMessageBox.DestructiveRole)
        cancel_btn = box.addButton("Cancel", QMessageBox.RejectRole)
        box.setDefaultButton(cancel_btn)
        box.setEscapeButton(cancel_btn)
        box.exec()
        return box.clickedButton() is delete_btn

    def _delete_selected_meeting(self) -> None:
        if self._state != STATE_READY or self._second_pass_worker is not None:
            self._status("Delete is available when not listening or running Second Pass.")
            return
        meeting = self._selected_meeting()
        if meeting is None or self._store is None:
            self._status("Select a meeting in History first.")
            return
        if not self._confirm_delete_meeting(meeting):
            return
        try:
            deleted = self._store.delete_meeting(meeting.id)
        except Exception as exc:
            QMessageBox.warning(
                self, "Could not delete meeting", f"Could not update history:\n{exc}"
            )
            return
        if not deleted:
            return
        if self._current_meeting_id == meeting.id:
            self._current_meeting_id = None
            self._session_wall_start = None
            self._live_lines.clear()
            self.transcript.clear()
            self._set_transcript_header("Transcript", "open a saved meeting or start listening")
            self._refresh_suggest_button()
        self._refresh_history(keep_selection=False)
        self._status(f"Removed “{meeting.title}” from history.")
        self._toast("Removed from history. Recording file (if any) was kept.")

    # ----------------------------------------------------------- AI assistant
    def _refresh_ai_button(self) -> None:
        if not hasattr(self, "ai_btn"):
            return
        has_text = bool("\n".join(self._live_lines).strip())
        idle = self._state == STATE_READY and self._second_pass_worker is None
        self.ai_btn.setEnabled(has_text and idle)
        if not has_text:
            tip = (
                "AI summary & Q&A will be available after you have a transcript."
            )
        elif self._state in (STATE_LISTENING, STATE_FINISHING):
            tip = "Stop listening first to use AI summary & Q&A."
        elif self._second_pass_worker is not None:
            tip = "Wait for Second Pass to finish before using AI summary & Q&A."
        elif self._ai_key:
            tip = (
                "Summarize the transcript or ask questions about it using your "
                "saved Google Gemini key. The transcript is sent to Google Gemini "
                "only when you press Summarize or Ask."
            )
        else:
            tip = (
                "Summarize the transcript or ask questions about it. Add a free "
                "Google Gemini API key in Settings to use AI summary & Q&A."
            )
        self.ai_btn.setToolTip(tip)

    def _open_ai_assistant(self) -> None:
        if self._state != STATE_READY or self._second_pass_worker is not None:
            self._status(
                "AI summary & Q&A is available when not listening or running "
                "Second Pass."
            )
            return
        existing = self._ai_dialog
        if existing is not None:
            try:
                existing.raise_()
                existing.activateWindow()
            except Exception:
                pass
            return
        text = "\n".join(self._live_lines).strip()
        if not text:
            self._status(
                "No transcript text yet. Start listening or open a saved meeting first."
            )
            self._toast("No transcript text for AI summary or Q&A yet.")
            return
        source = "Current transcript"
        meeting_id = self._current_meeting_id
        if meeting_id is not None and self._store is not None:
            try:
                meeting = self._store.get_meeting(meeting_id)
            except Exception:
                meeting = None
            if meeting is not None and meeting.title.strip():
                source = meeting.title.strip()
        self._reload_ai_key()
        dialog = AIAssistantDialog(
            self._ai_key,
            self._settings.ai_model,
            text,
            source_label=source,
            parent=self,
        )
        dialog.settings_requested.connect(self._open_ai_settings)
        dialog.finished.connect(lambda _result, d=dialog: self._ai_dialog_closed(d))
        self._ai_dialog = dialog
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        self._status(
            "AI summary & Q&A opened. The transcript goes to Google Gemini only "
            "when you press Summarize or Ask."
        )

    def _open_ai_settings(self) -> None:
        dialog = self._ai_dialog
        if dialog is not None:
            try:
                dialog.close()
            except Exception:
                pass
        self._open_settings()

    def _ai_dialog_closed(self, dialog: AIAssistantDialog) -> None:
        if self._ai_dialog is dialog:
            self._ai_dialog = None
        try:
            dialog.deleteLater()
        except Exception:
            pass

    # ----------------------------------------------------------- suggestions
    def _refresh_suggest_button(self) -> None:
        if hasattr(self, "suggest_btn"):
            self.suggest_btn.setEnabled(bool(self._live_lines))
        self._refresh_ai_button()

    def _suggest_from_transcript(self) -> None:
        if not self._live_lines:
            self._status("No transcript text to suggest words from yet.")
            return
        self._maybe_suggest_words(auto=False)

    def _maybe_suggest_words(self, auto: bool) -> None:
        text = "\n".join(self._live_lines)
        items = self._words.suggest(text) if text else []
        if not items:
            if not auto:
                self._status("No new frequent words to suggest.")
            return
        old = self._suggest_dialog
        self._suggest_dialog = None
        if old is not None:
            try:
                old.close()
                old.deleteLater()
            except Exception:
                pass
        dialog = SuggestionsDialog(items, self)
        dialog.accepted.connect(lambda d=dialog: self._apply_suggestions(d))
        dialog.finished.connect(lambda _r, d=dialog: self._suggestion_dialog_closed(d))
        self._suggest_dialog = dialog
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        if not auto:
            self._status(f"Suggested {len(items)} word(s) — tick the ones to approve.")

    def _suggestion_dialog_closed(self, dialog: SuggestionsDialog) -> None:
        if self._suggest_dialog is dialog:
            self._suggest_dialog = None
        try:
            dialog.deleteLater()
        except Exception:
            pass

    def _apply_suggestions(self, dialog: SuggestionsDialog) -> None:
        terms = dialog.selected_terms()
        added = 0
        for term in terms:
            if self._words.add_term(term):
                added += 1
        if not added:
            self._status("No new words added.")
            return
        if self._save_words():
            self._refresh_words()
            msg = f"Added {added} approved word{'s' if added != 1 else ''} from suggestions."
            self._status(msg)
            self._toast(msg)

    # -------------------------------------------------------------- settings
    def _open_settings(self) -> None:
        if (
            self._state in (STATE_LISTENING, STATE_FINISHING)
            or self._second_pass_worker is not None
        ):
            self._status("Stop listening before opening Settings.")
            return
        dialog = SettingsDialog(
            self._settings,
            self._paths,
            self._store,
            self,
            fast_live_available=bool(
                getattr(self._transcriber, "fast_live_available", True)
            ),
        )
        result = dialog.exec()
        # Cleanup may have run while the dialog was open.
        self._refresh_history()
        if result != QDialog.Accepted:
            return
        new = dialog.result_settings()
        theme_changed = new.theme != self._theme
        fast_changed = new.fast_live != self._settings.fast_live
        # The dialog saved/removed the keys itself; reload what is really stored.
        self._reload_api_key()
        self._reload_ai_key()
        new_ai_model = getattr(new, "ai_model", self._settings.ai_model)
        try:
            new_ai_model = normalize_model_name(new_ai_model)
        except AIError:
            new_ai_model = self._settings.ai_model
        new_mode = getattr(new, "transcription_mode", MODE_OFFLINE)
        if new_mode not in VALID_MODES:
            new_mode = MODE_OFFLINE
        old_mode = (
            self._settings.transcription_mode
            if self._settings.transcription_mode in VALID_MODES
            else MODE_OFFLINE
        )
        mode_changed = new_mode != old_mode
        cloud_key_missing = False
        if new_mode == MODE_CLOUD and not self._api_key:
            new_mode = MODE_OFFLINE
            cloud_key_missing = True
            mode_changed = old_mode != MODE_OFFLINE
        self._settings.theme = new.theme
        self._settings.record_audio = new.record_audio
        self._settings.retention_days = new.retention_days
        self._settings.fast_live = new.fast_live
        self._settings.transcription_mode = new_mode
        self._settings.ai_model = new_ai_model
        self._settings.save(self._paths.settings_file)
        setter = getattr(self._transcriber, "set_fast_live", None)
        if callable(setter):
            setter(new.fast_live)
        self._refresh_model_status()
        self._refresh_mode_ui()
        if theme_changed:
            self._theme = new.theme
            self._apply_theme()
        removed = 0
        if self._settings.retention_days > 0:
            removed = cleanup_old_recordings(
                self._paths, self._settings.retention_days, self._store
            )
        if removed:
            self._refresh_history()
        message = "Settings saved."
        if cloud_key_missing:
            message += " Cloud mode needs a Deepgram API key, so Offline mode stays on."
        elif mode_changed:
            if new_mode == MODE_CLOUD:
                message += " Cloud mode is on: audio will be sent to Deepgram."
            else:
                message += " Offline mode is on: nothing is uploaded."
        if fast_changed:
            if getattr(self._transcriber, "fast_live_active", False):
                live = getattr(self._transcriber, "live_model_name", "tiny.en")
                message += f" Live captions now use {live}."
            elif new.fast_live:
                message += (
                    " tiny.en is unavailable, so live captions still use base.en."
                )
            else:
                message += " Live captions now use base.en."
        if removed:
            message += f" Removed {removed} old recording{'s' if removed != 1 else ''}."
        self._status(message)
        self._toast(message)

    def show_welcome(self) -> None:
        """Show the first-run welcome and remember that it was seen."""
        if self._closing:
            return
        dialog = WelcomeDialog(self)
        dialog.exec()
        self._settings.welcome_seen = True
        self._settings.save(self._paths.settings_file)

    # ------------------------------------------------------------ Second Pass
    def _set_second_pass_busy(self, busy: bool) -> None:
        self._sp_cancelling = False
        if busy:
            meeting = self._second_pass_meeting
            title = meeting.title if meeting is not None else ""
            self.sp_label.setText(f"Second Pass: 0% · {title}")
            self.sp_bar.setValue(0)
            self.sp_label.setVisible(True)
            self.sp_bar.setVisible(True)
            self.cancel_sp_btn.setVisible(True)
            self.cancel_sp_btn.setEnabled(True)
            self.start_btn.setEnabled(False)
        else:
            self.sp_label.setVisible(False)
            self.sp_bar.setVisible(False)
            self.cancel_sp_btn.setVisible(False)
            if self._state == STATE_READY:
                self.start_btn.setEnabled(True)
        self._refresh_history_actions()
        self._update_window_title()

    def _start_second_pass(
        self,
        *,
        force_offline: bool = False,
        meeting: Meeting | None = None,
        note: str = "",
        note_toast: str = "",
    ) -> None:
        if (
            self._state != STATE_READY
            or self._second_pass_worker is not None
            or self._store is None
        ):
            self._status("Second Pass is available when not listening.")
            return
        if meeting is None:
            meeting = self._selected_meeting()
        if meeting is None:
            self._status("Select a meeting in History first.")
            return
        recording = meeting.recording_path
        if not recording or not Path(recording).exists():
            self._status("No recording is available for this meeting.")
            self._toast("No recording available for Second Pass.")
            return
        words = WordList(
            terms=list(self._words.terms), corrections=dict(self._words.corrections)
        )
        use_cloud = (not force_offline) and self._is_cloud_mode()
        engine = self._transcriber
        notice = ""
        if use_cloud:
            if not self._api_key:
                self._reload_api_key()
            if not self._api_key:
                use_cloud = False
                notice = "No Deepgram API key is saved — using Offline Second Pass."
            else:
                try:
                    engine = DeepgramClient(self._api_key)
                except CloudError as exc:
                    use_cloud = False
                    engine = self._transcriber
                    notice = (
                        f"Cloud Second Pass could not start ({exc}) — using "
                        "Offline Second Pass."
                    )
        worker = SecondPassWorker(
            engine, Path(recording), words, meeting.created_at, self
        )
        worker.progress.connect(self._on_second_pass_progress)
        worker.done.connect(self._on_second_pass_done)
        worker.cancelled.connect(self._on_second_pass_cancelled)
        worker.failed.connect(self._on_second_pass_failed)
        self._second_pass_worker = worker
        self._second_pass_meeting = meeting
        self._second_pass_cloud = use_cloud
        self._second_pass_note = note or notice
        self._second_pass_note_toast = note_toast or notice
        self._set_second_pass_busy(True)
        worker.start()
        if use_cloud:
            self._status(
                f"Cloud Second Pass: re-transcribing “{meeting.title}” with "
                "Deepgram Nova-3…"
            )
            self._toast("Cloud Second Pass started — audio is sent to Deepgram.")
        else:
            lead = self._second_pass_note
            prefix = (lead + " ") if lead else ""
            self._status(prefix + f"Second Pass: re-transcribing “{meeting.title}”…")
            self._toast(
                self._second_pass_note_toast
                or "Second Pass started — you can keep using the app."
            )

    def _on_second_pass_progress(self, pct: int) -> None:
        if self._second_pass_worker is None:
            return
        value = max(0, min(100, int(pct)))
        self.sp_bar.setValue(value)
        meeting = self._second_pass_meeting
        title = meeting.title if meeting is not None else ""
        self.sp_label.setText(f"Second Pass: {value}% · {title}")
        self._update_window_title()

    def _release_second_pass(self) -> tuple[SecondPassWorker | None, Meeting | None]:
        worker = self._second_pass_worker
        meeting = self._second_pass_meeting
        self._second_pass_worker = None
        self._second_pass_meeting = None
        self._second_pass_cloud = False
        if worker is not None:
            try:
                if worker.isRunning():
                    worker.wait(3000)
            except Exception:
                pass
        self._set_second_pass_busy(False)
        return worker, meeting

    def _on_second_pass_done(self, text: str) -> None:
        if self._second_pass_worker is None:
            return
        _worker, meeting = self._release_second_pass()
        note = self._second_pass_note
        note_toast = self._second_pass_note_toast
        self._second_pass_note = ""
        self._second_pass_note_toast = ""
        if meeting is None:
            return
        text = (text or "").strip()
        if not text:
            message = "Second Pass finished, but found no speech. Transcript unchanged."
            if note:
                message += " " + note
            self._status(message)
            self._toast(note_toast or "Second Pass found no speech.")
            return
        updated: Meeting = replace(meeting, transcript=text, second_pass_done=True)
        if self._store is not None:
            try:
                self._store.update_second_pass(meeting.id, text)
                stored = self._store.get_meeting(meeting.id)
                if stored is not None:
                    updated = stored
            except Exception as exc:
                self._status(f"Second Pass finished, but history could not be updated: {exc}")
                self._toast("Second Pass finished, but saving failed.")
                return
        self._load_meeting_into_view(updated, "Second Pass transcript")
        self._refresh_history(select_id=updated.id)
        message = f"Second Pass finished — improved transcript saved: “{updated.title}”"
        if note:
            message += " " + note
        self._status(message)
        self._toast(note_toast or "Second Pass finished — improved transcript saved.")
        self._maybe_suggest_words(auto=True)

    def _on_second_pass_cancelled(self) -> None:
        if self._second_pass_worker is None:
            return
        self._release_second_pass()
        note = self._second_pass_note
        self._second_pass_note = ""
        self._second_pass_note_toast = ""
        message = "Second Pass cancelled. Transcript unchanged."
        if note:
            message += " " + note
        self._status(message)
        self._toast("Second Pass cancelled.")

    def _on_second_pass_failed(self, message: str) -> None:
        if self._second_pass_worker is None:
            return
        was_cloud = self._second_pass_cloud
        _worker, meeting = self._release_second_pass()
        if was_cloud:
            explanation = (
                f"Cloud Second Pass failed: {message} Using Offline Second Pass "
                "instead."
            )
            if not self._closing and meeting is not None:
                # Fall back to the local model automatically so the user still
                # gets an accurate transcript.
                self._start_second_pass(
                    force_offline=True,
                    meeting=meeting,
                    note=explanation,
                    note_toast="Cloud Second Pass failed — using Offline Second Pass.",
                )
                if self._second_pass_worker is None:
                    self._status(explanation, 0)
                    self._toast(
                        "Cloud Second Pass failed — using Offline Second Pass.",
                        7000,
                    )
            else:
                self._status(explanation, 0)
            return
        note = self._second_pass_note
        self._second_pass_note = ""
        self._second_pass_note_toast = ""
        fail_message = "Second Pass failed: " + message
        if note:
            fail_message += " " + note
        self._status(fail_message)
        self._toast("Second Pass failed.")
        if not self._closing:
            QMessageBox.warning(
                self,
                "Second Pass failed",
                "The saved recording could not be re-transcribed.\n\n" + message,
            )

    def _cancel_second_pass(self) -> None:
        worker = self._second_pass_worker
        if worker is None:
            return
        worker.cancel()
        self._sp_cancelling = True
        self.cancel_sp_btn.setEnabled(False)
        meeting = self._second_pass_meeting
        title = meeting.title if meeting is not None else ""
        self.sp_label.setText(f"Cancelling Second Pass… · {title}")
        self._update_window_title()
        self._status("Cancelling Second Pass…")

    # ----------------------------------------------------------- transcript
    def _copy_transcript(self) -> None:
        text = "\n".join(self._live_lines)
        if not text:
            self._status("Nothing to copy yet.")
            return
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(text)
        self._status("Transcript copied to the clipboard.")

    def _save_transcript(self) -> None:
        text = "\n".join(self._live_lines)
        if not text:
            self._status("Nothing to save yet.")
            return
        try:
            self._paths.transcripts_dir.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass
        default = self._paths.transcripts_dir / time.strftime("meeting_%Y%m%d_%H%M%S.txt")
        path, _selected = QFileDialog.getSaveFileName(
            self,
            "Save transcript",
            str(default),
            "Text files (*.txt);;All files (*.*)",
        )
        if not path:
            return
        target = Path(path)
        if not target.suffix:
            target = target.with_suffix(".txt")
        try:
            target.write_text(text + "\n", encoding="utf-8")
        except Exception as exc:
            QMessageBox.warning(
                self, "Could not save transcript", f"Could not write:\n{target}\n\n{exc}"
            )
            return
        self._status(f"Transcript saved to {target}")
        self._toast(f"Transcript saved: {target.name}")

    def _confirm_clear_transcript(self) -> bool:
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Question)
        box.setWindowTitle("Clear transcript")
        box.setText("Clear the transcript from the screen?")
        box.setInformativeText(
            "Saved meetings stay in History and nothing is deleted."
        )
        clear_button = box.addButton("Clear screen", QMessageBox.AcceptRole)
        cancel_button = box.addButton("Cancel", QMessageBox.RejectRole)
        box.setDefaultButton(cancel_button)
        box.setEscapeButton(cancel_button)
        box.exec()
        return box.clickedButton() is clear_button

    def _clear_transcript(self) -> None:
        if self._state != STATE_READY:
            self._status("Stop listening before clearing the transcript.")
            return
        if not self._live_lines and not self.transcript.toPlainText():
            return
        saved_meeting = self._current_meeting_id is not None
        if saved_meeting and not self._confirm_clear_transcript():
            return
        self._live_lines.clear()
        self.transcript.clear()
        self._current_meeting_id = None
        self._session_wall_start = None
        self._set_transcript_header(
            "Transcript", "open a saved meeting or start listening"
        )
        self._refresh_suggest_button()
        self._refresh_clear_button()
        if saved_meeting:
            message = "Transcript cleared from the screen — saved meetings stay in History."
            self._status(message)
            self._toast(message)
        else:
            self._status("Transcript cleared.")

    # ------------------------------------------------------------- words
    def _load_words(self) -> None:
        try:
            self._words = WordList.load(self._paths.wordlist_file)
        except Exception:
            self._words = WordList()
        self._refresh_words()

    def _refresh_words(self) -> None:
        self.terms_list.clear()
        for term in sorted(self._words.terms, key=str.lower):
            item = QListWidgetItem(term)
            item.setData(Qt.UserRole, term)
            self.terms_list.addItem(item)

        self.corr_list.clear()
        for wrong in sorted(self._words.corrections, key=str.lower):
            item = QListWidgetItem(f"{wrong}  →  {self._words.corrections[wrong]}")
            item.setData(Qt.UserRole, wrong)
            self.corr_list.addItem(item)

        has_terms = bool(self._words.terms)
        has_corr = bool(self._words.corrections)
        self.terms_list.setVisible(has_terms)
        self.terms_empty.setVisible(not has_terms)
        self.corr_list.setVisible(has_corr)
        self.corr_empty.setVisible(not has_corr)
        self._refresh_word_actions()

        nt, nc = len(self._words.terms), len(self._words.corrections)
        self.word_count.setText(
            f"{nt} term{'s' if nt != 1 else ''} · "
            f"{nc} correction{'s' if nc != 1 else ''}"
        )

    def _refresh_word_actions(self) -> None:
        if not hasattr(self, "remove_corr_btn"):
            return
        self.remove_term_btn.setEnabled(self.terms_list.currentItem() is not None)
        self.remove_corr_btn.setEnabled(self.corr_list.currentItem() is not None)

    def _save_words(self) -> bool:
        try:
            self._words.save(self._paths.wordlist_file)
        except Exception as exc:
            QMessageBox.warning(
                self,
                "Could not save the word list",
                f"Could not write:\n{self._paths.wordlist_file}\n\n{exc}",
            )
            return False
        self._push_words()
        return True

    def _push_words(self) -> None:
        """Make the approved list available to the next transcription chunk."""
        if self._transcribe_worker is not None:
            self._transcribe_worker.set_words(self._words)
        cloud = self._cloud_worker
        if cloud is not None:
            setter = getattr(cloud, "set_words", None)
            if callable(setter):
                try:
                    setter(self._words)
                except Exception:
                    pass

    def _add_term(self) -> None:
        term = self.term_input.text().strip()
        if not term:
            self._status("Type a name or term first.")
            self.term_input.setFocus()
            return
        if not self._words.add_term(term):
            self._status(f"\u201c{term}\u201d is already in the approved list.")
            return
        self.term_input.clear()
        if self._save_words():
            self._refresh_words()
            self._status(f"Added \u201c{term}\u201d — used from the next chunk.")
        self.term_input.setFocus()

    def _remove_term(self) -> None:
        item = self.terms_list.currentItem()
        if item is None:
            self._status("Select a word to remove first.")
            return
        term = str(item.data(Qt.UserRole))
        if not self._words.remove_term(term):
            return
        if self._save_words():
            self._refresh_words()
            self._status(f"Removed \u201c{term}\u201d from the approved list.")

    def _add_correction(self) -> None:
        wrong = self.wrong_input.text().strip()
        right = self.right_input.text().strip()
        if not wrong or not right:
            self._status("Enter both what was heard and what it should be.")
            return
        if wrong.lower() == right.lower():
            self._status("The heard text and the correction are the same.")
            return
        existing = [k for k in self._words.corrections if k.lower() == wrong.lower()]
        replaced = bool(existing)
        for key in existing:
            self._words.remove_correction(key)
        self._words.add_correction(wrong, right)
        self.wrong_input.clear()
        self.right_input.clear()
        if self._save_words():
            self._refresh_words()
            verb = "Updated" if replaced else "Added"
            self._status(f"{verb} correction: {wrong} → {right}")
        self.wrong_input.setFocus()

    def _remove_correction(self) -> None:
        item = self.corr_list.currentItem()
        if item is None:
            self._status("Select a correction to remove first.")
            return
        wrong = str(item.data(Qt.UserRole))
        if not self._words.remove_correction(wrong):
            return
        if self._save_words():
            self._refresh_words()
            self._status(f"Removed correction \u201c{wrong}\u201d.")

    def _import_words(self) -> None:
        path, _selected = QFileDialog.getOpenFileName(
            self,
            "Import word list (JSON)",
            str(self._paths.documents_root),
            "JSON files (*.json);;All files (*.*)",
        )
        if not path:
            return
        try:
            incoming = WordList.import_json(path)
        except Exception as exc:
            QMessageBox.warning(
                self,
                "Could not import the word list",
                f"That file could not be imported:\n{path}\n\n{exc}",
            )
            return
        added_terms, changed_corr = self._words.merge(incoming)
        if not added_terms and not changed_corr:
            self._status("Word list already up to date. Nothing to import.")
            self._toast("Word list already up to date.")
            return
        if not self._save_words():
            return
        self._refresh_words()
        parts: list[str] = []
        if added_terms:
            parts.append(f"{added_terms} term{'s' if added_terms != 1 else ''}")
        if changed_corr:
            parts.append(
                f"{changed_corr} correction{'s' if changed_corr != 1 else ''}"
            )
        message = "Imported " + " and ".join(parts) + " — used from the next chunk."
        self._status(message)
        self._toast(message)

    def _export_words(self) -> None:
        default = self._paths.documents_root / "meeting-transcriber-wordlist.json"
        path, _selected = QFileDialog.getSaveFileName(
            self,
            "Export word list (JSON)",
            str(default),
            "JSON files (*.json);;All files (*.*)",
        )
        if not path:
            return
        target = Path(path)
        if not target.suffix:
            target = target.with_suffix(".json")
        try:
            self._words.export_json(target)
        except Exception as exc:
            QMessageBox.warning(
                self,
                "Could not export the word list",
                f"Could not write:\n{target}\n\n{exc}",
            )
            return
        self._status(f"Word list exported to {target}")
        self._toast(f"Word list exported: {target.name}")

    # -------------------------------------------------------------- closing
    def closeEvent(self, event) -> None:  # noqa: N802 (Qt name)
        self._closing = True
        self._timer.stop()

        ai = self._ai_dialog
        self._ai_dialog = None
        if ai is not None:
            for signal in (ai.finished, ai.settings_requested):
                try:
                    signal.disconnect()
                except Exception:
                    pass
            try:
                ai.close()
            except Exception:
                pass

        suggest = self._suggest_dialog
        self._suggest_dialog = None
        if suggest is not None:
            try:
                suggest.close()
            except Exception:
                pass

        sp = self._second_pass_worker
        if sp is not None:
            for signal in (sp.progress, sp.done, sp.cancelled, sp.failed):
                try:
                    signal.disconnect()
                except Exception:
                    pass
            sp.cancel()
            if not sp.wait(4000):
                sp.terminate()
                sp.wait(1000)
            self._second_pass_worker = None
            self._second_pass_meeting = None

        mw = self._model_worker
        if mw is not None:
            # A model that finishes loading during shutdown must not start a
            # transcription worker on the closing window.
            for signal in (mw.loaded, mw.failed):
                try:
                    signal.disconnect()
                except Exception:
                    pass
            mw.wait(2000)

        cloud = self._cloud_worker
        if cloud is not None:
            for signal in (
                cloud.connected,
                cloud.partial_line,
                cloud.final_line,
                cloud.failed,
                cloud.finished,
            ):
                try:
                    signal.disconnect()
                except Exception:
                    pass
            try:
                cloud.abort()
            except Exception:
                pass
            if not cloud.wait(2500):
                cloud.terminate()
                cloud.wait(1000)
            self._cloud_worker = None
        self._session_cloud = False

        worker = self._capture_worker
        if worker is not None:
            for signal in (
                worker.started_ok,
                worker.chunk_ready,
                worker.level_changed,
                worker.warning,
                worker.error,
                worker.finished_ok,
            ):
                try:
                    signal.disconnect()
                except Exception:
                    pass
            worker.request_stop()
            if not worker.wait(1500):
                worker.force_close()
                worker.wait(2000)

        tw = self._transcribe_worker
        if tw is not None:
            for signal in (tw.lines_ready, tw.error, tw.flushed):
                try:
                    signal.disconnect()
                except Exception:
                    pass
            tw.request_stop()
            if not tw.wait(8000):
                tw.terminate()
                tw.wait(1000)

        self._capture_worker = None
        self._transcribe_worker = None
        self._model_worker = None
        self._settings.save(self._paths.settings_file)
        super().closeEvent(event)
