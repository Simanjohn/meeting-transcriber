"""Light and dark palettes plus the Qt stylesheet."""

from __future__ import annotations

from pathlib import Path
from string import Template

from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication

from core.settings import THEME_DARK, THEME_LIGHT, VALID_THEMES

_ASSETS = Path(__file__).resolve().parent / "assets"
CHECK_ICON = (_ASSETS / "check.svg").as_posix()
RADIO_ICON = (_ASSETS / "radio_dot.svg").as_posix()

PALETTES: dict[str, dict[str, str]] = {
    THEME_DARK: {
        "bg": "#0B1220",
        "surface": "#111A2E",
        "surface_alt": "#17233B",
        "border": "#24324C",
        "border_strong": "#33476B",
        "text": "#E6EDF7",
        "muted": "#93A4BF",
        "faint": "#6B7C96",
        "accent": "#4F8CFF",
        "accent_hover": "#6BA1FF",
        "accent_pressed": "#3B76E6",
        "accent_text": "#FFFFFF",
        "chip_bg": "#1B2A46",
        "chip_border": "#2C4168",
        "success": "#34D399",
        "success_bg": "rgba(52, 211, 153, 0.14)",
        "warning": "#FBBF24",
        "warning_bg": "rgba(251, 191, 36, 0.13)",
        "info": "#93C5FD",
        "info_bg": "rgba(96, 165, 250, 0.15)",
        "danger": "#F87171",
        "danger_bg": "rgba(248, 113, 113, 0.15)",
        "danger_solid": "#EF4444",
        "danger_solid_hover": "#F87171",
        "input_bg": "#0E1729",
        "selection": "#2B4A7D",
        "scroll_handle": "#2E4266",
        "scroll_handle_hover": "#405A8A",
        "meter_bg": "#1E2C46",
        "meter_bar": "#4F8CFF",
        "meter_hot": "#FBBF24",
        "meter_clip": "#F87171",
    },
    THEME_LIGHT: {
        "bg": "#F3F6FB",
        "surface": "#FFFFFF",
        "surface_alt": "#F5F8FC",
        "border": "#DFE6F0",
        "border_strong": "#C6D2E2",
        "text": "#0F1B2D",
        "muted": "#5B6B82",
        "faint": "#8C9AAE",
        "accent": "#2563EB",
        "accent_hover": "#1D4ED8",
        "accent_pressed": "#1E40AF",
        "accent_text": "#FFFFFF",
        "chip_bg": "#EEF4FF",
        "chip_border": "#CFE0FF",
        "success": "#0F9F6E",
        "success_bg": "rgba(16, 185, 129, 0.12)",
        "warning": "#B45309",
        "warning_bg": "rgba(245, 158, 11, 0.14)",
        "info": "#1D4ED8",
        "info_bg": "rgba(37, 99, 235, 0.10)",
        "danger": "#DC2626",
        "danger_bg": "rgba(239, 68, 68, 0.10)",
        "danger_solid": "#DC2626",
        "danger_solid_hover": "#B91C1C",
        "input_bg": "#FFFFFF",
        "selection": "#BFDBFE",
        "scroll_handle": "#C6D2E2",
        "scroll_handle_hover": "#9FB0C7",
        "meter_bg": "#E3EAF4",
        "meter_bar": "#2563EB",
        "meter_hot": "#D97706",
        "meter_clip": "#DC2626",
    },
}

_STYLESHEET = Template(
    """
* { font-family: "Segoe UI", "Segoe UI Variable", sans-serif; }
QMainWindow, QWidget#root { background: $bg; color: $text; }
QLabel { color: $text; background: transparent; }
QLabel#muted { color: $muted; }
QLabel#hint { color: $muted; font-size: 12px; }
QLabel#appTitle { font-size: 18px; font-weight: 700; }
QLabel#appSubtitle { color: $muted; font-size: 12px; }
QLabel#sectionTitle { font-size: 13px; font-weight: 700; }
QLabel#fieldLabel { color: $muted; font-size: 11px; font-weight: 700; }
QLabel#cloudNotice {
    background: $warning_bg; color: $warning; border: 1px solid $warning;
    border-radius: 8px; padding: 7px 10px; font-size: 12px; font-weight: 600;
}
QLabel#errorText { color: $danger; font-size: 12px; font-weight: 600; }
QLabel#timer { font-size: 28px; font-weight: 700; font-family: "Cascadia Mono", Consolas, monospace; }
QLabel#modelStatus { color: $muted; font-size: 11px; }
QLabel#badge {
    background: $chip_bg; border: 1px solid $chip_border; border-radius: 11px;
    padding: 4px 11px; color: $text; font-size: 11px; font-weight: 600;
}
QLabel#pill {
    border-radius: 11px; padding: 4px 12px; font-size: 12px; font-weight: 700;
    background: $chip_bg; color: $muted; border: 1px solid $chip_border;
}
QLabel#pill[state="ready"] { background: $success_bg; color: $success; border: 1px solid $success; }
QLabel#pill[state="listening"] { background: $danger_bg; color: $danger; border: 1px solid $danger; }
QLabel#pill[state="loading"], QLabel#pill[state="busy"] { background: $info_bg; color: $info; border: 1px solid $info; }
QLabel#pill[state="error"] { background: $danger_bg; color: $danger; border: 1px solid $danger; }

QFrame#card { background: $surface; border: 1px solid $border; border-radius: 14px; }
QFrame#divider { background: $border; border: none; max-height: 1px; min-height: 1px; }

QPushButton { font-family: "Segoe UI", sans-serif; }
QPushButton:focus { outline: none; }
QPushButton#startButton {
    background: $accent; color: $accent_text; border: 1px solid transparent;
    border-radius: 12px; padding: 13px 26px; font-size: 15px; font-weight: 700; min-width: 148px;
}
QPushButton#startButton:hover { background: $accent_hover; }
QPushButton#startButton:pressed { background: $accent_pressed; }
QPushButton#startButton:focus { border: 1px solid $accent_text; }
QPushButton#startButton[listening="true"] { background: $danger_solid; }
QPushButton#startButton[listening="true"]:hover { background: $danger_solid_hover; }
QPushButton#startButton:disabled { background: $surface_alt; color: $faint; border: 1px solid $border; }
QPushButton#startButton:disabled:focus { border: 1px solid $border; }

QPushButton#secondaryButton {
    background: $surface_alt; color: $text; border: 1px solid $border_strong;
    border-radius: 8px; padding: 7px 13px; font-size: 12px; font-weight: 600;
}
QPushButton#secondaryButton:hover { background: $chip_bg; }
QPushButton#secondaryButton:pressed { background: $border; }
QPushButton#secondaryButton:focus { border: 1px solid $accent; }
QPushButton#secondaryButton:disabled { color: $faint; border-color: $border; background: transparent; }

QPushButton#ghostButton {
    background: transparent; color: $muted; border: 1px solid transparent;
    border-radius: 8px; padding: 6px 10px; font-size: 12px; font-weight: 600;
}
QPushButton#ghostButton:hover { background: $surface_alt; color: $text; }
QPushButton#ghostButton:pressed { background: $border; }
QPushButton#ghostButton:focus { border: 1px solid $accent; color: $text; }
QPushButton#ghostButton:disabled { color: $faint; border-color: transparent; }

QLineEdit {
    background: $input_bg; color: $text; border: 1px solid $border_strong;
    border-radius: 8px; padding: 7px 10px; font-size: 12px;
    selection-background-color: $accent; selection-color: $accent_text;
}
QLineEdit:focus { border: 1px solid $accent; }
QLineEdit:disabled { color: $faint; background: $surface_alt; }

QPlainTextEdit#transcript {
    background: $input_bg; color: $text; border: 1px solid $border;
    border-radius: 10px; padding: 12px; font-size: 14px;
    selection-background-color: $selection; selection-color: $text;
}
QPlainTextEdit#transcript:focus { border: 1px solid $accent; }

QPlainTextEdit#aiOutput {
    background: $input_bg; color: $text; border: 1px solid $border;
    border-radius: 10px; padding: 11px 12px; font-size: 13px;
    selection-background-color: $selection; selection-color: $text;
}
QPlainTextEdit#aiOutput:focus { border: 1px solid $accent; }
QLineEdit#aiQuestion { padding: 8px 10px; font-size: 13px; }

QListWidget {
    background: $input_bg; color: $text; border: 1px solid $border;
    border-radius: 10px; padding: 4px; outline: none; font-size: 12px;
    selection-background-color: $selection; selection-color: $text;
}
QListWidget:focus { border: 1px solid $accent; }
QListWidget::item { padding: 6px 8px; border-radius: 6px; }
QListWidget::item:hover { background: $surface_alt; }
QListWidget::item:selected { background: $chip_bg; color: $text; }

QScrollBar:vertical { background: transparent; width: 10px; margin: 2px; }
QScrollBar::handle:vertical { background: $scroll_handle; border-radius: 4px; min-height: 24px; }
QScrollBar::handle:vertical:hover { background: $scroll_handle_hover; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
QScrollBar:horizontal { background: transparent; height: 10px; margin: 2px; }
QScrollBar::handle:horizontal { background: $scroll_handle; border-radius: 4px; min-width: 24px; }
QScrollBar::handle:horizontal:hover { background: $scroll_handle_hover; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal { background: transparent; }

QToolTip { background: $surface_alt; color: $text; border: 1px solid $border_strong; padding: 4px 7px; }
QStatusBar { background: $surface; color: $muted; border-top: 1px solid $border; font-size: 11px; }
QStatusBar::item { border: none; }

QDialog { background: $bg; color: $text; }
QLabel#dialogTitle { font-size: 19px; font-weight: 700; }
QLabel#infoTitle { font-size: 13px; font-weight: 700; }
QFrame#infoCard { background: $surface; border: 1px solid $border; border-radius: 10px; }
QCheckBox, QRadioButton { color: $text; font-size: 12px; spacing: 8px; }
QCheckBox:disabled, QRadioButton:disabled { color: $faint; }
QCheckBox::indicator {
    width: 16px; height: 16px; border: 1px solid $border_strong;
    border-radius: 4px; background: $input_bg;
}
QCheckBox::indicator:hover { border-color: $accent; }
QCheckBox::indicator:checked {
    background: $accent; border-color: $accent; image: url($check_icon);
}
QCheckBox::indicator:disabled { background: $surface_alt; border-color: $border; }
QRadioButton::indicator {
    width: 16px; height: 16px; border: 1px solid $border_strong;
    border-radius: 9px; background: $input_bg;
}
QRadioButton::indicator:hover { border-color: $accent; }
QRadioButton::indicator:checked {
    background: $accent; border-color: $accent; image: url($radio_icon);
}
QRadioButton::indicator:disabled { background: $surface_alt; border-color: $border; }
QProgressBar {
    background: $surface_alt; border: 1px solid $border_strong; border-radius: 5px;
    min-height: 8px; max-height: 8px;
}
QProgressBar::chunk { background: $accent; border-radius: 4px; }
QScrollArea { background: transparent; border: none; }
QWidget#scrollInner { background: transparent; }

QDialog QPushButton {
    background: $surface_alt; color: $text; border: 1px solid $border_strong;
    border-radius: 8px; padding: 7px 14px; font-size: 12px; font-weight: 600;
}
QDialog QPushButton:hover { background: $chip_bg; }
QDialog QPushButton:pressed { background: $border; }
QDialog QPushButton:focus { border: 1px solid $accent; }
QDialog QPushButton:disabled { color: $faint; border-color: $border; background: transparent; }
QMessageBox QPushButton {
    background: $surface_alt; color: $text; border: 1px solid $border_strong;
    border-radius: 8px; padding: 7px 14px; font-size: 12px; font-weight: 600; min-width: 72px;
}
QMessageBox QPushButton:hover { background: $chip_bg; }
QMessageBox QPushButton:focus { border: 1px solid $accent; }

QPushButton#primaryButton {
    background: $accent; color: $accent_text; border: 1px solid transparent;
    border-radius: 8px; padding: 8px 18px; font-size: 12px; font-weight: 700;
}
QPushButton#primaryButton:hover { background: $accent_hover; }
QPushButton#primaryButton:pressed { background: $accent_pressed; }
QPushButton#primaryButton:focus { border: 1px solid $accent_text; }
QPushButton#primaryButton:disabled { background: $surface_alt; color: $faint; border: 1px solid $border; }

QPushButton#tabButton {
    background: transparent; color: $muted; border: 1px solid transparent;
    border-radius: 8px; padding: 7px 10px; font-size: 12px; font-weight: 700;
}
QPushButton#tabButton:hover { background: $surface_alt; color: $text; }
QPushButton#tabButton:focus { border: 1px solid $accent; color: $text; }
QPushButton#tabButton:checked { background: $chip_bg; color: $text; border: 1px solid $chip_border; }

QLabel#toast {
    background: $surface_alt; color: $text; border: 1px solid $border_strong;
    border-radius: 10px; padding: 9px 14px; font-size: 12px; font-weight: 600;
}
"""
)


def palette(theme: str) -> dict[str, str]:
    return PALETTES.get(theme, PALETTES[THEME_LIGHT])


def build_stylesheet(theme: str) -> str:
    """Return the full Qt stylesheet for 'light' or 'dark'."""
    if theme not in VALID_THEMES:
        theme = THEME_LIGHT
    values = dict(palette(theme))
    values["check_icon"] = CHECK_ICON
    values["radio_icon"] = RADIO_ICON
    return _STYLESHEET.substitute(values)


def meter_colors(theme: str) -> tuple[QColor, QColor, QColor, QColor]:
    """(background, bar, hot, clip) colours for the level meter."""
    p = palette(theme)
    return (
        QColor(p["meter_bg"]),
        QColor(p["meter_bar"]),
        QColor(p["meter_hot"]),
        QColor(p["meter_clip"]),
    )


def apply_theme(app: QApplication, theme: str) -> None:
    """Apply a theme to the whole application (no restart needed)."""
    if theme not in VALID_THEMES:
        theme = THEME_LIGHT
    app.setStyleSheet(build_stylesheet(theme))
