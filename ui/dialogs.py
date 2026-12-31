"""Dialogue windows: welcome, settings, word suggestions.

All of them follow the app theme (the stylesheet lives on QApplication).
"""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from core import __version__
from core.ai import (
    AI_MAX_QUESTION_CHARS,
    DEFAULT_AI_MODEL,
    AIError,
    GeminiClient,
    normalize_model_name,
)
from core.history import MeetingStore, cleanup_old_recordings
from core.paths import AppPaths
from core.secrets import (
    SecretStoreError,
    delete_ai_key,
    delete_api_key,
    load_ai_key,
    load_api_key,
    normalize_api_key,
    save_ai_key,
    save_api_key,
)
from core.settings import (
    MODE_CLOUD,
    MODE_OFFLINE,
    RETENTION_CHOICES,
    THEME_DARK,
    THEME_LIGHT,
    VALID_THEMES,
    AppSettings,
    detect_system_theme,
)

from .icons import make_app_icon
from .workers import AIWorker

_RETENTION_LABELS = {
    0: "Never — keep recordings until I delete them",
    7: "Delete recordings older than 7 days",
    30: "Delete recordings older than 30 days",
    90: "Delete recordings older than 90 days",
}

CLOUD_NOTICE = (
    "Cloud mode: audio is sent to Deepgram. Tell participants before you start."
)

AI_NOTICE = (
    "AI summary and Q&A send the transcript to Google Gemini. The free tier may "
    "use content to improve Google products — only use it when you are allowed "
    "to share this meeting."
)

AI_NO_KEY_MESSAGE = (
    "No Google Gemini API key is saved. Add a free key in Settings to use AI "
    "summary and Q&A."
)


def _heading(text: str, object_name: str = "fieldLabel") -> QLabel:
    label = QLabel(text)
    label.setObjectName(object_name)
    return label


def _hint(text: str, wrap: bool = True) -> QLabel:
    label = QLabel(text)
    label.setObjectName("hint")
    label.setWordWrap(wrap)
    return label


# --------------------------------------------------------------------- welcome
class WelcomeDialog(QDialog):
    """First-run introduction: privacy, consent, and how the word list works."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Welcome to Meeting Transcriber")
        self.setModal(True)
        self.setMinimumWidth(560)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(24, 22, 24, 20)
        outer.setSpacing(12)

        head = QHBoxLayout()
        head.setSpacing(12)
        icon = QLabel()
        icon.setPixmap(make_app_icon().pixmap(46, 46))
        icon.setFixedSize(46, 46)
        head.addWidget(icon, 0, Qt.AlignTop)
        titles = QVBoxLayout()
        titles.setSpacing(2)
        title = QLabel("Welcome to Meeting Transcriber")
        title.setObjectName("dialogTitle")
        subtitle = _hint("Private, local live captions for your meetings.", wrap=False)
        titles.addWidget(title)
        titles.addWidget(subtitle)
        head.addLayout(titles)
        head.addStretch(1)
        outer.addLayout(head)

        points = [
            (
                "Stays on this PC by default",
                "Offline mode (the default) keeps audio, transcripts, the word list and "
                "settings on this computer. If you turn on Cloud mode in Settings, audio "
                "is sent to Deepgram for transcription.",
            ),
            (
                "Tell participants first",
                "Let everyone know you are transcribing, and get their agreement before "
                "saving a recording. In Cloud mode, tell them audio is sent to Deepgram "
                "before you start. Follow your company policy.",
            ),
            (
                "Your word list only learns from you",
                "Names, terms and corrections are used only when you approve them, and "
                "take effect from the next chunk. Suggestions are never added on their own.",
            ),
            (
                "Made for this laptop",
                "Offline mode runs on the CPU with tiny.en (fast live captions) and "
                "base.en (accurate Second Pass). Cloud mode is optional and uses your "
                "own Deepgram API key.",
            ),
        ]
        for heading, body in points:
            card = QFrame()
            card.setObjectName("infoCard")
            cv = QVBoxLayout(card)
            cv.setContentsMargins(12, 9, 12, 9)
            cv.setSpacing(2)
            cv.addWidget(_heading(heading, "infoTitle"))
            cv.addWidget(_hint(body))
            outer.addWidget(card)

        footer = QHBoxLayout()
        self.version_label = QLabel(
            f"Version {__version__} · Offline by default · Cloud optional"
        )
        self.version_label.setObjectName("muted")
        footer.addWidget(self.version_label)
        footer.addStretch(1)
        self.start_btn = QPushButton("Get started")
        self.start_btn.setObjectName("primaryButton")
        self.start_btn.setDefault(True)
        self.start_btn.clicked.connect(self.accept)
        footer.addWidget(self.start_btn)
        outer.addLayout(footer)


# -------------------------------------------------------------------- settings
class SettingsDialog(QDialog):
    """Transcription mode, API key, appearance, recording and cleanup."""

    def __init__(
        self,
        settings: AppSettings,
        paths: AppPaths,
        store: MeetingStore | None = None,
        parent: QWidget | None = None,
        *,
        fast_live_available: bool = True,
    ) -> None:
        super().__init__(parent)
        self._original = settings
        self._paths = paths
        self._store = store
        self._fast_live_available = bool(fast_live_available)
        self._has_stored_key = bool(load_api_key(paths.api_key_file))
        self._key_remove_pending = False
        self._has_stored_ai_key = bool(load_ai_key(paths.ai_key_file))
        self._ai_key_remove_pending = False
        self.setWindowTitle("Settings")
        self.setModal(True)
        self.setMinimumWidth(560)
        self.resize(600, 620)
        self.setMaximumHeight(640)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(22, 20, 22, 18)
        outer.setSpacing(10)

        title_row = QHBoxLayout()
        title = QLabel("Settings")
        title.setObjectName("dialogTitle")
        title_row.addWidget(title)
        title_row.addStretch(1)
        version = QLabel(f"Meeting Transcriber v{__version__}")
        version.setObjectName("muted")
        title_row.addWidget(version, 0, Qt.AlignVCenter)
        outer.addLayout(title_row)
        outer.addWidget(
            _hint("Preferences are stored only on this PC. API keys are encrypted.")
        )

        # Scrollable options so the dialog still fits a 1280x680 work area.
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        inner = QWidget()
        inner.setObjectName("scrollInner")
        body = QVBoxLayout(inner)
        body.setContentsMargins(0, 0, 10, 0)
        body.setSpacing(10)

        # -- transcription mode (Cloud live captions or offline backup)
        body.addWidget(_heading("TRANSCRIPTION MODE"))
        mode_card = QFrame()
        mode_card.setObjectName("infoCard")
        mc = QVBoxLayout(mode_card)
        mc.setContentsMargins(12, 10, 12, 10)
        mc.setSpacing(6)
        self.cloud_radio = QRadioButton("Cloud — fast live captions (Deepgram Nova-3)")
        self.offline_radio = QRadioButton(
            "Offline — private, no internet (backup on this PC)"
        )
        self._mode_group = QButtonGroup(self)
        self._mode_group.addButton(self.cloud_radio)
        self._mode_group.addButton(self.offline_radio)
        current_mode = (
            settings.transcription_mode
            if settings.transcription_mode in (MODE_CLOUD, MODE_OFFLINE)
            else MODE_OFFLINE
        )
        if current_mode == MODE_CLOUD:
            self.cloud_radio.setChecked(True)
        else:
            self.offline_radio.setChecked(True)
        mc.addWidget(self.cloud_radio)
        mc.addWidget(self.offline_radio)
        self.cloud_notice = QLabel(CLOUD_NOTICE)
        self.cloud_notice.setObjectName("cloudNotice")
        self.cloud_notice.setWordWrap(True)
        mc.addWidget(self.cloud_notice)
        self.cloud_hint = _hint(
            "Cloud sends live captions and Second Pass to Deepgram using your own "
            "API key. Offline keeps everything on this PC and works without internet."
        )
        mc.addWidget(self.cloud_hint)
        body.addWidget(mode_card)

        # API key (never shown after saving; stored encrypted with Windows DPAPI)
        key_row = QHBoxLayout()
        key_row.setSpacing(6)
        self.api_key_edit = QLineEdit()
        self.api_key_edit.setEchoMode(QLineEdit.Password)
        self.api_key_edit.setPlaceholderText("Paste your Deepgram API key")
        self.api_key_edit.setMaxLength(200)
        self.api_key_edit.setToolTip(
            "Your Deepgram API key. It is saved encrypted for your Windows user "
            "and is never written to logs or transcripts."
        )
        self.api_key_edit.textChanged.connect(self._refresh_key_state)
        self.api_key_edit.returnPressed.connect(self.accept)
        key_row.addWidget(self.api_key_edit, 1)
        self.key_toggle_btn = QPushButton("Show")
        self.key_toggle_btn.setObjectName("ghostButton")
        self.key_toggle_btn.setCheckable(True)
        self.key_toggle_btn.setToolTip("Show or hide the key you are typing")
        self.key_toggle_btn.setEnabled(False)
        self.key_toggle_btn.toggled.connect(self._toggle_key_visibility)
        key_row.addWidget(self.key_toggle_btn)
        body.addLayout(key_row)

        key_actions = QHBoxLayout()
        key_actions.setSpacing(8)
        self.key_status_label = _hint("")
        key_actions.addWidget(self.key_status_label, 1)
        self.remove_key_btn = QPushButton("Remove saved key")
        self.remove_key_btn.setObjectName("ghostButton")
        self.remove_key_btn.clicked.connect(self._toggle_remove_key)
        self.remove_key_btn.setVisible(self._has_stored_key)
        key_actions.addWidget(self.remove_key_btn)
        body.addLayout(key_actions)
        self.key_error_label = QLabel("")
        self.key_error_label.setObjectName("errorText")
        self.key_error_label.setWordWrap(True)
        self.key_error_label.setVisible(False)
        body.addWidget(self.key_error_label)
        self._refresh_key_state()

        # -- optional AI summary/Q&A (Google Gemini, separate free key)
        body.addWidget(_heading("AI SUMMARY & Q&A (OPTIONAL)"))
        ai_hint = _hint(
            "Optional. Summaries and answers use Google Gemini's free tier with "
            "your own API key. The transcript is sent to Google only when you "
            "press Summarize or Ask, and free-tier content may be used to improve "
            "Google products. Get a key at aistudio.google.com/apikey."
        )
        ai_hint.setMinimumHeight(max(34, ai_hint.heightForWidth(450)))
        body.addWidget(ai_hint)

        ai_key_row = QHBoxLayout()
        ai_key_row.setSpacing(6)
        self.ai_key_edit = QLineEdit()
        self.ai_key_edit.setEchoMode(QLineEdit.Password)
        self.ai_key_edit.setPlaceholderText("Paste your Google Gemini API key")
        self.ai_key_edit.setMaxLength(200)
        self.ai_key_edit.setToolTip(
            "Your Google Gemini API key (optional). It is saved encrypted for your "
            "Windows user and is never written to logs or transcripts."
        )
        self.ai_key_edit.textChanged.connect(self._refresh_ai_key_state)
        ai_key_row.addWidget(self.ai_key_edit, 1)
        self.ai_key_toggle_btn = QPushButton("Show")
        self.ai_key_toggle_btn.setObjectName("ghostButton")
        self.ai_key_toggle_btn.setCheckable(True)
        self.ai_key_toggle_btn.setToolTip("Show or hide the AI key you are typing")
        self.ai_key_toggle_btn.setEnabled(False)
        self.ai_key_toggle_btn.toggled.connect(self._toggle_ai_key_visibility)
        ai_key_row.addWidget(self.ai_key_toggle_btn)
        body.addLayout(ai_key_row)

        ai_key_actions = QHBoxLayout()
        ai_key_actions.setSpacing(8)
        self.ai_key_status_label = _hint("")
        ai_key_actions.addWidget(self.ai_key_status_label, 1)
        self.ai_remove_key_btn = QPushButton("Remove saved key")
        self.ai_remove_key_btn.setObjectName("ghostButton")
        self.ai_remove_key_btn.clicked.connect(self._toggle_remove_ai_key)
        self.ai_remove_key_btn.setVisible(self._has_stored_ai_key)
        ai_key_actions.addWidget(self.ai_remove_key_btn)
        body.addLayout(ai_key_actions)

        ai_model_row = QHBoxLayout()
        ai_model_row.setSpacing(8)
        ai_model_label = _hint("Gemini model:", wrap=False)
        ai_model_row.addWidget(ai_model_label)
        self.ai_model_edit = QLineEdit()
        self.ai_model_edit.setText(settings.ai_model or DEFAULT_AI_MODEL)
        self.ai_model_edit.setPlaceholderText(DEFAULT_AI_MODEL)
        self.ai_model_edit.setMaxLength(80)
        self.ai_model_edit.setToolTip(
            f"Gemini model name. The default is {DEFAULT_AI_MODEL}. Change it if "
            "Google retires this model or you want a different Gemini model."
        )
        ai_model_row.addWidget(self.ai_model_edit, 1)
        body.addLayout(ai_model_row)

        self.ai_error_label = QLabel("")
        self.ai_error_label.setObjectName("errorText")
        self.ai_error_label.setWordWrap(True)
        self.ai_error_label.setVisible(False)
        body.addWidget(self.ai_error_label)
        self._refresh_ai_key_state()

        # -- appearance
        body.addWidget(_heading("APPEARANCE"))
        appearance = QHBoxLayout()
        appearance.setSpacing(18)
        self.light_radio = QRadioButton("Light")
        self.dark_radio = QRadioButton("Dark")
        self._theme_group = QButtonGroup(self)
        self._theme_group.addButton(self.light_radio)
        self._theme_group.addButton(self.dark_radio)
        current_theme = (
            settings.theme if settings.theme in VALID_THEMES else detect_system_theme()
        )
        if current_theme == THEME_DARK:
            self.dark_radio.setChecked(True)
        else:
            self.light_radio.setChecked(True)
        appearance.addWidget(self.light_radio)
        appearance.addWidget(self.dark_radio)
        appearance.addStretch(1)
        body.addLayout(appearance)

        # -- live captions (fast tiny.en preview, accurate base.en Second Pass)
        body.addWidget(_heading("OFFLINE LIVE CAPTIONS"))
        self.fast_live_check = QCheckBox(
            "Fast live captions with tiny.en (about 2x faster, recommended)"
        )
        self.fast_live_check.setChecked(bool(settings.fast_live))
        self.fast_live_check.setToolTip(
            "Use the smaller tiny.en speech model for the live captions only. "
            "Second Pass still uses the accurate base.en model."
        )
        body.addWidget(self.fast_live_check)
        live_hint_text = (
            "tiny.en powers the captions on screen while people speak. Second "
            "Pass still re-transcribes the saved recording with the more accurate "
            "base.en model."
        )
        if not self._fast_live_available:
            live_hint_text += (
                " The tiny.en model was not found on this PC, so base.en is used "
                "for live captions too."
            )
        live_hint = _hint(live_hint_text)
        live_hint.setMinimumHeight(max(34, live_hint.heightForWidth(450)))
        body.addWidget(live_hint)

        # -- recording
        body.addWidget(_heading("RECORDING"))
        rec_card = QFrame()
        rec_card.setObjectName("infoCard")
        rc = QVBoxLayout(rec_card)
        rc.setContentsMargins(12, 10, 12, 10)
        rc.setSpacing(6)
        self.record_check = QCheckBox(
            "Save audio recordings locally (needed for Second Pass)"
        )
        self.record_check.setChecked(bool(settings.record_audio))
        rc.addWidget(self.record_check)
        rec_hint = _hint(
            "Recordings are saved in Documents\\MeetingTranscriber\\Recordings on this "
            "PC only. Ask participants before recording. Existing recordings stay until "
            "you clean them up."
        )
        rec_hint.setMinimumHeight(max(34, rec_hint.heightForWidth(450)))
        rc.addWidget(rec_hint)
        body.addWidget(rec_card)

        # -- cleanup / retention
        body.addWidget(_heading("RECORDING CLEANUP"))
        self.retention_group = QButtonGroup(self)
        self.retention_buttons: dict[int, QRadioButton] = {}
        chosen_days = (
            settings.retention_days
            if settings.retention_days in RETENTION_CHOICES
            else 0
        )
        for days in RETENTION_CHOICES:
            rb = QRadioButton(_RETENTION_LABELS[days])
            self.retention_group.addButton(rb, days)
            self.retention_buttons[days] = rb
            rb.setChecked(days == chosen_days)
            body.addWidget(rb)

        body.addWidget(
            _hint(
                "Cleanup deletes old .wav files from this PC's Recordings folder and "
                "removes their link from history. Transcripts are never deleted "
                "automatically."
            )
        )
        cleanup_row = QHBoxLayout()
        cleanup_row.setSpacing(10)
        self.cleanup_btn = QPushButton("Clean up old recordings now")
        self.cleanup_btn.setObjectName("secondaryButton")
        self.cleanup_btn.clicked.connect(self._cleanup_now)
        cleanup_row.addWidget(self.cleanup_btn)
        self.cleanup_status = QLabel("")
        self.cleanup_status.setObjectName("hint")
        self.cleanup_status.setWordWrap(True)
        cleanup_row.addWidget(self.cleanup_status, 1)
        body.addLayout(cleanup_row)
        body.addStretch(1)

        scroll.setWidget(inner)
        outer.addWidget(scroll, 1)

        # -- footer (always visible below the scrolling options)
        footer = QHBoxLayout()
        footer.setSpacing(8)
        self.open_folder_btn = QPushButton("Open data folder")
        self.open_folder_btn.setObjectName("ghostButton")
        self.open_folder_btn.setToolTip(
            f"Open {paths.documents_root} in File Explorer"
        )
        self.open_folder_btn.clicked.connect(self._open_data_folder)
        footer.addWidget(self.open_folder_btn)
        footer.addStretch(1)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setObjectName("secondaryButton")
        self.cancel_btn.clicked.connect(self.reject)
        footer.addWidget(self.cancel_btn)
        self.save_btn = QPushButton("Save settings")
        self.save_btn.setObjectName("primaryButton")
        self.save_btn.setDefault(True)
        self.save_btn.clicked.connect(self.accept)
        footer.addWidget(self.save_btn)
        outer.addLayout(footer)

    # ------------------------------------------------------------ key helpers
    def _toggle_key_visibility(self, checked: bool) -> None:
        self.api_key_edit.setEchoMode(QLineEdit.Normal if checked else QLineEdit.Password)
        self.key_toggle_btn.setText("Hide" if checked else "Show")

    def _show_key_error(self, message: str) -> None:
        self.key_error_label.setText(message)
        self.key_error_label.setVisible(bool(message))

    def _toggle_remove_key(self) -> None:
        if not self._has_stored_key:
            return
        self._key_remove_pending = not self._key_remove_pending
        self._show_key_error("")
        self._refresh_key_state()

    def _refresh_key_state(self, *_args) -> None:
        typed = bool(self.api_key_edit.text().strip())
        self.key_toggle_btn.setEnabled(bool(self.api_key_edit.text()))
        self.key_toggle_btn.blockSignals(True)
        if not self.api_key_edit.text():
            self.key_toggle_btn.setChecked(False)
            self.key_toggle_btn.setText("Show")
            self.api_key_edit.setEchoMode(QLineEdit.Password)
        self.key_toggle_btn.blockSignals(False)
        self.remove_key_btn.setVisible(self._has_stored_key)
        self.remove_key_btn.setText(
            "Keep saved key" if self._key_remove_pending else "Remove saved key"
        )
        if typed and self._key_remove_pending:
            text = "A new key will replace the saved key when you press Save settings."
        elif typed:
            text = (
                "A new key will be saved (encrypted for your Windows user) when you "
                "press Save settings."
            )
        elif self._key_remove_pending:
            text = "The saved key will be removed when you press Save settings."
        elif self._has_stored_key:
            text = "A key is saved on this PC, encrypted for your Windows user."
        else:
            text = "No key saved yet. Cloud mode needs a free Deepgram API key."
        self.key_status_label.setText(text)

    # ------------------------------------------------------------ AI helpers
    def _toggle_ai_key_visibility(self, checked: bool) -> None:
        self.ai_key_edit.setEchoMode(
            QLineEdit.Normal if checked else QLineEdit.Password
        )
        self.ai_key_toggle_btn.setText("Hide" if checked else "Show")

    def _show_ai_error(self, message: str) -> None:
        self.ai_error_label.setText(message)
        self.ai_error_label.setVisible(bool(message))

    def _toggle_remove_ai_key(self) -> None:
        if not self._has_stored_ai_key:
            return
        self._ai_key_remove_pending = not self._ai_key_remove_pending
        self._show_ai_error("")
        self._refresh_ai_key_state()

    def _refresh_ai_key_state(self, *_args) -> None:
        typed = bool(self.ai_key_edit.text().strip())
        self.ai_key_toggle_btn.setEnabled(bool(self.ai_key_edit.text()))
        self.ai_key_toggle_btn.blockSignals(True)
        if not self.ai_key_edit.text():
            self.ai_key_toggle_btn.setChecked(False)
            self.ai_key_toggle_btn.setText("Show")
            self.ai_key_edit.setEchoMode(QLineEdit.Password)
        self.ai_key_toggle_btn.blockSignals(False)
        self.ai_remove_key_btn.setVisible(self._has_stored_ai_key)
        self.ai_remove_key_btn.setText(
            "Keep saved key" if self._ai_key_remove_pending else "Remove saved key"
        )
        if typed and self._ai_key_remove_pending:
            text = (
                "A new AI key will replace the saved key when you press Save settings."
            )
        elif typed:
            text = (
                "A new AI key will be saved (encrypted for your Windows user) when "
                "you press Save settings."
            )
        elif self._ai_key_remove_pending:
            text = "The saved AI key will be removed when you press Save settings."
        elif self._has_stored_ai_key:
            text = "An AI key is saved on this PC, encrypted for your Windows user."
        else:
            text = "No AI key saved yet. AI summary and Q&A are optional."
        self.ai_key_status_label.setText(text)

    def accept(self) -> None:  # noqa: D102 (Qt override)
        self._show_key_error("")
        self._show_ai_error("")
        raw = self.api_key_edit.text()
        typed = raw.strip()
        key = ""
        if typed:
            try:
                key = normalize_api_key(raw)
            except ValueError as exc:
                self._show_key_error(str(exc))
                self.api_key_edit.setFocus()
                return
        will_have_key = bool(key) or (
            self._has_stored_key and not self._key_remove_pending
        )
        if self.cloud_radio.isChecked() and not will_have_key:
            self._show_key_error(
                "Enter a Deepgram API key to use Cloud mode, or choose Offline mode."
            )
            self.api_key_edit.setFocus()
            return

        ai_raw = self.ai_key_edit.text()
        ai_typed = ai_raw.strip()
        ai_key = ""
        if ai_typed:
            try:
                ai_key = normalize_api_key(ai_raw)
            except ValueError as exc:
                message = str(exc).replace("API key", "Google Gemini API key")
                self._show_ai_error(message)
                self.ai_key_edit.setFocus()
                return
        try:
            ai_model = normalize_model_name(self.ai_model_edit.text())
        except AIError as exc:
            self._show_ai_error(str(exc))
            self.ai_model_edit.setFocus()
            return
        self.ai_model_edit.setText(ai_model)

        if key:
            try:
                save_api_key(self._paths.api_key_file, key)
            except SecretStoreError as exc:
                self._show_key_error(str(exc))
                self.api_key_edit.setFocus()
                return
            self._key_remove_pending = False
            self._has_stored_key = True
            self.api_key_edit.blockSignals(True)
            self.api_key_edit.clear()
            self.api_key_edit.blockSignals(False)
            self._refresh_key_state()
        elif self._key_remove_pending:
            delete_api_key(self._paths.api_key_file)
            self._key_remove_pending = False
            self._has_stored_key = False
            self._refresh_key_state()

        if ai_key:
            try:
                save_ai_key(self._paths.ai_key_file, ai_key)
            except SecretStoreError as exc:
                self._show_ai_error(str(exc))
                self.ai_key_edit.setFocus()
                return
            self._ai_key_remove_pending = False
            self._has_stored_ai_key = True
            self.ai_key_edit.blockSignals(True)
            self.ai_key_edit.clear()
            self.ai_key_edit.blockSignals(False)
            self._refresh_ai_key_state()
        elif self._ai_key_remove_pending:
            delete_ai_key(self._paths.ai_key_file)
            self._ai_key_remove_pending = False
            self._has_stored_ai_key = False
            self._refresh_ai_key_state()
        super().accept()

    # ------------------------------------------------------------ actions
    def _selected_retention(self) -> int:
        days = int(self.retention_group.checkedId())
        return days if days in RETENTION_CHOICES else 0

    def selected_mode(self) -> str:
        return MODE_CLOUD if self.cloud_radio.isChecked() else MODE_OFFLINE

    def selected_ai_model(self) -> str:
        """Return the validated Gemini model name (default when blank)."""
        try:
            return normalize_model_name(self.ai_model_edit.text())
        except AIError:
            return DEFAULT_AI_MODEL

    def result_settings(self) -> AppSettings:
        """Build the settings shown in the dialog (does not save them)."""
        return AppSettings(
            theme=THEME_DARK if self.dark_radio.isChecked() else THEME_LIGHT,
            record_audio=self.record_check.isChecked(),
            retention_days=self._selected_retention(),
            welcome_seen=bool(self._original.welcome_seen),
            fast_live=self.fast_live_check.isChecked(),
            transcription_mode=self.selected_mode(),
            ai_model=self.selected_ai_model(),
        )

    def _cleanup_now(self) -> None:
        days = self._selected_retention()
        if days <= 0:
            self.cleanup_status.setText(
                "Choose a cleanup period above (not Never) to remove old recordings."
            )
            return
        removed = cleanup_old_recordings(self._paths, days, self._store)
        if removed:
            self.cleanup_status.setText(
                f"Deleted {removed} old recording{'s' if removed != 1 else ''}."
            )
        else:
            self.cleanup_status.setText(
                f"No recordings were older than {days} days."
            )

    def _open_data_folder(self) -> None:
        try:
            folder = Path(self._paths.documents_root)
            folder.mkdir(parents=True, exist_ok=True)
            if hasattr(os, "startfile"):
                os.startfile(str(folder))  # noqa: S606 (local folder only)
                return
        except Exception:
            pass
        self.cleanup_status.setText(f"Data folder: {self._paths.documents_root}")


# ----------------------------------------------------------------- suggestions
class SuggestionsDialog(QDialog):
    """Review frequent words from a transcript; only ticked ones are added."""

    def __init__(
        self,
        candidates: list[tuple[str, int]],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Suggested words from this meeting")
        self.setModal(False)
        self.setMinimumSize(480, 420)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(20, 18, 20, 16)
        outer.setSpacing(8)

        title = QLabel("Suggested words from this meeting")
        title.setObjectName("dialogTitle")
        outer.addWidget(title)
        outer.addWidget(
            _hint(
                "These words appeared often in the transcript. Nothing is learned or "
                "added automatically: tick the names or terms you want, fix the spelling "
                "if needed, then press Add selected."
            )
        )

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        inner = QWidget()
        inner.setObjectName("scrollInner")
        rows_layout = QVBoxLayout(inner)
        rows_layout.setContentsMargins(2, 4, 6, 4)
        rows_layout.setSpacing(6)

        self.rows: list[tuple[QCheckBox, QLineEdit]] = []
        for word, count in candidates:
            row = QHBoxLayout()
            row.setSpacing(8)
            check = QCheckBox()
            check.setToolTip(f"Approve “{word}”")
            edit = QLineEdit(word)
            edit.setMaxLength(80)
            edit.setPlaceholderText("Word or name")
            count_label = QLabel(f"{count}×")
            count_label.setObjectName("muted")
            count_label.setMinimumWidth(34)
            count_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            check.toggled.connect(self._update_add_enabled)
            edit.textEdited.connect(lambda _t, c=check: c.setChecked(True))
            row.addWidget(check)
            row.addWidget(edit, 1)
            row.addWidget(count_label)
            rows_layout.addLayout(row)
            self.rows.append((check, edit))
        rows_layout.addStretch(1)
        scroll.setWidget(inner)
        scroll.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        outer.addWidget(scroll, 1)

        footer = QHBoxLayout()
        footer.setSpacing(8)
        note = _hint("Only ticked words are added to your approved list.", wrap=False)
        footer.addWidget(note)
        footer.addStretch(1)
        self.not_now_btn = QPushButton("Not now")
        self.not_now_btn.setObjectName("ghostButton")
        self.not_now_btn.clicked.connect(self.reject)
        footer.addWidget(self.not_now_btn)
        self.add_btn = QPushButton("Add selected")
        self.add_btn.setObjectName("primaryButton")
        self.add_btn.clicked.connect(self.accept)
        self.add_btn.setEnabled(False)
        footer.addWidget(self.add_btn)
        outer.addLayout(footer)

    def _update_add_enabled(self) -> None:
        self.add_btn.setEnabled(bool(self.selected_terms()))

    def selected_terms(self) -> list[str]:
        """Ticked, non-empty words in display order (case-insensitive dedupe)."""
        result: list[str] = []
        seen: set[str] = set()
        for check, edit in self.rows:
            if not check.isChecked():
                continue
            word = edit.text().strip()
            if word and word.lower() not in seen:
                seen.add(word.lower())
                result.append(word)
        return result


# --------------------------------------------------------------- AI assistant
class AIAssistantDialog(QDialog):
    """Summary and Q&A over one transcript using Google Gemini (optional key)."""

    settings_requested = Signal()

    def __init__(
        self,
        api_key: str,
        model: str,
        transcript: str,
        *,
        source_label: str = "Current transcript",
        parent: QWidget | None = None,
        client_factory=None,
    ) -> None:
        super().__init__(parent)
        self._api_key = str(api_key or "").strip()
        try:
            self._model = normalize_model_name(model)
        except AIError:
            self._model = DEFAULT_AI_MODEL
        self._transcript = str(transcript or "")
        self._source_label = str(source_label or "Current transcript")
        self._client_factory = client_factory or GeminiClient
        self._worker: AIWorker | None = None
        self._busy_kind = ""
        self._pending_question = ""
        self._summary_text = ""
        self._qa_text = ""
        self._active_tab = 0
        self._closing = False

        self.setWindowTitle("AI summary & Q&A")
        self.setModal(False)
        self.setWindowModality(Qt.WindowModal)
        self.setMinimumSize(620, 500)
        self.resize(720, 580)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(20, 18, 20, 16)
        outer.setSpacing(9)

        title_row = QHBoxLayout()
        title = QLabel("AI summary & Q&A")
        title.setObjectName("dialogTitle")
        title_row.addWidget(title)
        title_row.addStretch(1)
        self.model_label = QLabel(self._model)
        self.model_label.setObjectName("badge")
        self.model_label.setToolTip("The Gemini model used for summaries and answers.")
        title_row.addWidget(self.model_label)
        outer.addLayout(title_row)

        self.source_label = _hint(
            f"Transcript: {self._source_label} · sends only when you press a button"
        )
        self.source_label.setTextFormat(Qt.PlainText)
        outer.addWidget(self.source_label)

        self.notice = QLabel(AI_NOTICE)
        self.notice.setObjectName("cloudNotice")
        self.notice.setWordWrap(True)
        self.notice.setTextFormat(Qt.PlainText)
        outer.addWidget(self.notice)

        tabs = QHBoxLayout()
        tabs.setSpacing(6)
        self.summary_tab_btn = QPushButton("Summary")
        self.summary_tab_btn.setObjectName("tabButton")
        self.summary_tab_btn.setCheckable(True)
        self.ask_tab_btn = QPushButton("Ask a question")
        self.ask_tab_btn.setObjectName("tabButton")
        self.ask_tab_btn.setCheckable(True)
        self._tab_group = QButtonGroup(self)
        self._tab_group.setExclusive(True)
        self._tab_group.addButton(self.summary_tab_btn)
        self._tab_group.addButton(self.ask_tab_btn)
        self.summary_tab_btn.setChecked(True)
        self.summary_tab_btn.clicked.connect(lambda _checked=False: self._show_tab(0))
        self.ask_tab_btn.clicked.connect(lambda _checked=False: self._show_tab(1))
        tabs.addWidget(self.summary_tab_btn)
        tabs.addWidget(self.ask_tab_btn)
        tabs.addStretch(1)
        outer.addLayout(tabs)

        self.stack = QStackedWidget()

        # -- Summary page
        summary_page = QWidget()
        sv = QVBoxLayout(summary_page)
        sv.setContentsMargins(0, 0, 0, 0)
        sv.setSpacing(8)
        summary_actions = QHBoxLayout()
        summary_actions.setSpacing(8)
        self.summarize_btn = QPushButton("Summarize meeting")
        self.summarize_btn.setObjectName("primaryButton")
        self.summarize_btn.setToolTip(
            "Ask Google Gemini for an overview, key points, decisions and action "
            "items from this transcript"
        )
        self.summarize_btn.clicked.connect(lambda: self._start_request("summary"))
        summary_actions.addWidget(self.summarize_btn)
        summary_actions.addStretch(1)
        sv.addLayout(summary_actions)
        self.summary_view = QPlainTextEdit()
        self.summary_view.setObjectName("aiOutput")
        self.summary_view.setReadOnly(True)
        self.summary_view.setMinimumHeight(200)
        self.summary_view.setLineWrapMode(QPlainTextEdit.WidgetWidth)
        sv.addWidget(self.summary_view, 1)
        self.stack.addWidget(summary_page)

        # -- Ask page
        ask_page = QWidget()
        qv = QVBoxLayout(ask_page)
        qv.setContentsMargins(0, 0, 0, 0)
        qv.setSpacing(8)
        ask_row = QHBoxLayout()
        ask_row.setSpacing(8)
        self.question_edit = QLineEdit()
        self.question_edit.setObjectName("aiQuestion")
        self.question_edit.setPlaceholderText("Ask a question about this meeting…")
        self.question_edit.setMaxLength(AI_MAX_QUESTION_CHARS)
        self.question_edit.setClearButtonEnabled(True)
        self.question_edit.setToolTip(
            "For example: What decisions were made? What are the next steps?"
        )
        self.question_edit.returnPressed.connect(lambda: self._start_request("ask"))
        ask_row.addWidget(self.question_edit, 1)
        self.ask_btn = QPushButton("Ask")
        self.ask_btn.setObjectName("primaryButton")
        self.ask_btn.setToolTip("Ask Google Gemini using only this transcript")
        self.ask_btn.clicked.connect(lambda: self._start_request("ask"))
        ask_row.addWidget(self.ask_btn)
        qv.addLayout(ask_row)
        self.qa_view = QPlainTextEdit()
        self.qa_view.setObjectName("aiOutput")
        self.qa_view.setReadOnly(True)
        self.qa_view.setMinimumHeight(185)
        self.qa_view.setLineWrapMode(QPlainTextEdit.WidgetWidth)
        qv.addWidget(self.qa_view, 1)
        self.stack.addWidget(ask_page)

        outer.addWidget(self.stack, 1)

        self.error_label = QLabel("")
        self.error_label.setObjectName("errorText")
        self.error_label.setWordWrap(True)
        self.error_label.setTextFormat(Qt.PlainText)
        self.error_label.setVisible(False)
        outer.addWidget(self.error_label)

        self.status_label = QLabel("")
        self.status_label.setObjectName("hint")
        self.status_label.setWordWrap(True)
        self.status_label.setTextFormat(Qt.PlainText)
        outer.addWidget(self.status_label)

        footer = QHBoxLayout()
        footer.setSpacing(8)
        self.ai_settings_btn = QPushButton("AI settings…")
        self.ai_settings_btn.setObjectName("ghostButton")
        self.ai_settings_btn.setToolTip(
            "Open Settings to add or change the Google Gemini API key and model"
        )
        self.ai_settings_btn.clicked.connect(self._request_settings)
        footer.addWidget(self.ai_settings_btn)
        footer.addStretch(1)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setObjectName("secondaryButton")
        self.cancel_btn.setVisible(False)
        self.cancel_btn.clicked.connect(self._cancel_request)
        footer.addWidget(self.cancel_btn)
        self.copy_btn = QPushButton("Copy")
        self.copy_btn.setObjectName("secondaryButton")
        self.copy_btn.setToolTip("Copy the summary or answer to the clipboard")
        self.copy_btn.setEnabled(False)
        self.copy_btn.clicked.connect(self._copy_output)
        footer.addWidget(self.copy_btn)
        self.close_btn = QPushButton("Close")
        self.close_btn.setObjectName("secondaryButton")
        self.close_btn.clicked.connect(self.close)
        footer.addWidget(self.close_btn)
        outer.addLayout(footer)

        self._refresh_placeholders()
        if not self._transcript.strip():
            self._set_status("No transcript text yet.")
        elif not self._api_key:
            self._set_status(
                "No AI key saved yet — add a free Google Gemini API key in Settings."
            )
        else:
            self._set_status(
                "Ready. The transcript is sent to Google Gemini only when you press "
                "Summarize or Ask."
            )

    # ------------------------------------------------------------ view state
    def _show_tab(self, index: int) -> None:
        self._active_tab = 0 if int(index) == 0 else 1
        self.stack.setCurrentIndex(self._active_tab)
        self.summary_tab_btn.setChecked(self._active_tab == 0)
        self.ask_tab_btn.setChecked(self._active_tab == 1)
        self._refresh_copy()

    def _refresh_placeholders(self) -> None:
        has_text = bool(self._transcript.strip())
        has_key = bool(self._api_key)
        if not has_text:
            summary_tip = (
                "No transcript text yet. Start listening or open a saved meeting first."
            )
            ask_tip = summary_tip
        elif not has_key:
            summary_tip = (
                "Add a free Google Gemini API key in Settings, then press "
                "Summarize meeting."
            )
            ask_tip = (
                "Add a free Google Gemini API key in Settings to ask questions "
                "about this meeting."
            )
        else:
            summary_tip = (
                "Press Summarize meeting for an overview, key points, decisions and "
                "action items."
            )
            ask_tip = (
                "Ask something like: What decisions were made? What are the next steps?"
            )
        if not self._summary_text:
            self.summary_view.setPlaceholderText(summary_tip)
        if not self._qa_text:
            self.qa_view.setPlaceholderText(ask_tip)

    def _set_status(self, message: str) -> None:
        self.status_label.setText(message)
        self.status_label.setVisible(bool(message))

    def _show_error(self, message: str) -> None:
        self.error_label.setText(message)
        self.error_label.setVisible(bool(message))

    def _refresh_copy(self) -> None:
        text = self._summary_text if self._active_tab == 0 else self._qa_text
        self.copy_btn.setEnabled(bool(text))

    def _set_busy(self, busy: bool) -> None:
        self.summarize_btn.setEnabled(not busy)
        self.ask_btn.setEnabled(not busy)
        self.question_edit.setEnabled(not busy)
        self.summary_tab_btn.setEnabled(True)
        self.ask_tab_btn.setEnabled(True)
        self.cancel_btn.setVisible(busy)
        self.cancel_btn.setEnabled(busy)
        self._refresh_copy()

    # -------------------------------------------------------------- requests
    def _start_request(self, kind: str) -> None:
        if self._closing or self._worker is not None:
            return
        self._show_error("")
        if not self._transcript.strip():
            self._set_status("")
            self._show_error(
                "There is no transcript text yet. Start listening or open a saved "
                "meeting first."
            )
            return
        question = ""
        if kind == "ask":
            question = self.question_edit.text().strip()
            if not question:
                self._set_status("")
                self._show_error("Type a question about the meeting first.")
                self.question_edit.setFocus()
                return
        if not self._api_key:
            self._set_status("")
            self._show_error(AI_NO_KEY_MESSAGE)
            self.ai_settings_btn.setFocus()
            return
        try:
            client = self._client_factory(self._api_key, model=self._model)
        except AIError as exc:
            self._set_status("")
            self._show_error(str(exc))
            return
        except Exception:
            self._set_status("")
            self._show_error(
                "The AI request could not start. Check the AI settings and try again."
            )
            return

        worker = AIWorker(client, kind, self._transcript, question, self)
        worker.done.connect(self._on_ai_done)
        worker.failed.connect(self._on_ai_failed)
        worker.cancelled.connect(self._on_ai_cancelled)
        self._worker = worker
        self._busy_kind = kind
        self._pending_question = question
        self._set_busy(True)
        if kind == "summary":
            self._set_status("Summarizing with Google Gemini…")
        else:
            self._set_status("Asking Google Gemini…")
        worker.start()

    def _release_worker(self, worker: AIWorker) -> None:
        if self._worker is worker:
            self._worker = None
        self._busy_kind = ""
        self._pending_question = ""
        try:
            if worker.isRunning():
                worker.wait(2000)
        except Exception:
            pass
        try:
            worker.deleteLater()
        except Exception:
            pass
        self._set_busy(False)

    def _on_ai_done(self, kind: str, text: str) -> None:
        worker = self._worker
        if self._closing or worker is None:
            return
        question = self._pending_question
        self._release_worker(worker)
        answer = str(text or "").strip()
        if kind == "summary":
            self._summary_text = answer
            self.summary_view.setPlainText(answer)
            bar = self.summary_view.verticalScrollBar()
            bar.setValue(0)
            self._set_status("Summary ready.")
        else:
            self._qa_text = f"Q: {question}\n\nA: {answer}" if question else answer
            self.qa_view.setPlainText(self._qa_text)
            bar = self.qa_view.verticalScrollBar()
            bar.setValue(0)
            self.question_edit.clear()
            self._set_status("Answer ready.")
            self.question_edit.setFocus()
        self._refresh_copy()

    def _on_ai_failed(self, kind: str, message: str) -> None:
        worker = self._worker
        if self._closing or worker is None:
            return
        self._release_worker(worker)
        self._set_status("")
        self._show_error(str(message or "The AI request failed. Try again."))

    def _on_ai_cancelled(self, kind: str) -> None:
        worker = self._worker
        if self._closing or worker is None:
            return
        self._release_worker(worker)
        self._show_error("")
        self._set_status("AI request cancelled. Nothing was changed.")

    def _cancel_request(self) -> None:
        worker = self._worker
        if worker is None:
            return
        self.cancel_btn.setEnabled(False)
        self._set_status("Cancelling…")
        try:
            worker.cancel()
        except Exception:
            pass

    # --------------------------------------------------------------- actions
    def _copy_output(self) -> None:
        text = self._summary_text if self._active_tab == 0 else self._qa_text
        if not text:
            self._set_status("Nothing to copy yet.")
            return
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(text)
        self._set_status("Copied to the clipboard.")

    def _request_settings(self) -> None:
        self.settings_requested.emit()

    # -------------------------------------------------------------- shutdown
    def _shutdown_worker(self) -> None:
        self._closing = True
        worker = self._worker
        self._worker = None
        self._busy_kind = ""
        if worker is None:
            return
        for signal in (worker.done, worker.failed, worker.cancelled):
            try:
                signal.disconnect()
            except Exception:
                pass
        try:
            worker.cancel()
        except Exception:
            pass
        try:
            if not worker.wait(4000):
                worker.terminate()
                worker.wait(1000)
        except Exception:
            pass
        try:
            worker.deleteLater()
        except Exception:
            pass

    def done(self, result: int) -> None:  # noqa: D102 (Qt override)
        self._shutdown_worker()
        super().done(result)

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt name)
        self._shutdown_worker()
        super().closeEvent(event)
