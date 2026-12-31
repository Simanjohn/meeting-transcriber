"""Entry point for Meeting Transcriber.

Run from the project folder:

    .venv\\Scripts\\python.exe main.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running as ``python main.py`` from anywhere.
APP_ROOT = Path(__file__).resolve().parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))


def _set_windows_app_id() -> None:
    """Give the app its own taskbar identity and icon grouping on Windows."""
    try:
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
            "MeetingTranscriber.App"
        )
    except Exception:
        pass


def main() -> int:
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QGuiApplication

    from core.paths import get_paths
    from core.settings import (
        VALID_THEMES,
        AppSettings,
        detect_system_theme,
    )
    from core.words import migrate_legacy_wordlist
    from ui.icons import make_app_icon
    from ui.main_window import MainWindow

    paths = get_paths().ensure()
    try:
        migrate_legacy_wordlist(paths)
    except Exception:
        pass

    settings = AppSettings.load(paths.settings_file)
    if settings.theme not in VALID_THEMES:
        # First run (or cleared settings): follow Windows' light/dark setting.
        settings.theme = detect_system_theme()
        settings.save(paths.settings_file)

    if settings.retention_days > 0:
        # Privacy-friendly startup cleanup: remove recordings past the chosen age.
        try:
            from core.history import MeetingStore, cleanup_old_recordings

            cleanup_old_recordings(
                paths, settings.retention_days, MeetingStore(paths.history_db)
            )
        except Exception:
            pass

    _set_windows_app_id()
    # Keep fractional Windows scaling (e.g. 150% on this laptop) crisp and
    # let the UI use the full logical work area.
    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    from PySide6.QtWidgets import QApplication

    app = QApplication(sys.argv)
    app.setApplicationName("Meeting Transcriber")
    app.setApplicationDisplayName("Meeting Transcriber")
    app.setOrganizationName("MeetingTranscriber")
    app.setWindowIcon(make_app_icon())

    window = MainWindow(paths, settings)
    window.show()
    if not settings.welcome_seen:
        # First run: explain privacy + consent once, after the window appears.
        from PySide6.QtCore import QTimer

        QTimer.singleShot(0, window.show_welcome)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
