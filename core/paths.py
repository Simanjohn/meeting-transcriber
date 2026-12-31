"""Filesystem locations for Meeting Transcriber.

User-visible data lives in ``Documents\\MeetingTranscriber`` and app-level data
in ``%LOCALAPPDATA%\\MeetingTranscriber``.

For tests or portable runs, the roots can be overridden with environment
variables (see ``ENV_*`` constants below).
"""

from __future__ import annotations

import os
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path

APP_NAME = "MeetingTranscriber"
ENV_DATA_DIR = "MEETING_TRANSCRIBER_DATA_DIR"
ENV_APPDATA_DIR = "MEETING_TRANSCRIBER_APPDATA_DIR"
ENV_LEGACY_WORDLIST = "MEETING_TRANSCRIBER_LEGACY_WORDLIST"

# Windows Known Folder ID for the user's Documents folder.
_FOLDERID_DOCUMENTS = "FDD39AD0-238F-46AF-ADB4-6C85480369C7"


def _windows_known_folder(folder_id: str) -> Path | None:
    """Resolve a Windows Known Folder, following OneDrive/redirection."""
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        shell32 = ctypes.windll.shell32
        ole32 = ctypes.windll.ole32

        shell32.SHGetKnownFolderPath.argtypes = [
            ctypes.c_void_p,
            wintypes.DWORD,
            wintypes.HANDLE,
            ctypes.POINTER(ctypes.c_wchar_p),
        ]
        shell32.SHGetKnownFolderPath.restype = ctypes.c_long
        ole32.CoTaskMemFree.argtypes = [ctypes.c_void_p]
        ole32.CoTaskMemFree.restype = None

        guid_buf = (ctypes.c_char * 16).from_buffer_copy(
            uuid.UUID(folder_id).bytes_le
        )
        path_ptr = ctypes.c_wchar_p()
        hr = shell32.SHGetKnownFolderPath(
            ctypes.cast(guid_buf, ctypes.c_void_p),
            0,
            None,
            ctypes.byref(path_ptr),
        )
        if hr != 0 or not path_ptr.value:
            return None
        try:
            return Path(path_ptr.value)
        finally:
            ole32.CoTaskMemFree(ctypes.cast(path_ptr, ctypes.c_void_p))
    except Exception:
        return None


def documents_directory() -> Path:
    """Return the user's real Documents folder (respects Windows redirection)."""
    found = _windows_known_folder(_FOLDERID_DOCUMENTS)
    if found is not None:
        return found
    return Path.home() / "Documents"


def local_appdata_directory() -> Path:
    """Return the current user's Local AppData folder."""
    value = os.environ.get("LOCALAPPDATA")
    if value:
        return Path(value)
    return Path.home() / "AppData" / "Local"


def _project_root() -> Path:
    # Packaged builds have no old prototype folder next to the app; only the
    # installed folder (never the user's Documents) is checked for a legacy list.
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    # core/paths.py -> project root (never look outside the project folder)
    return Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class AppPaths:
    """All locations the app reads or writes."""

    documents_root: Path
    transcripts_dir: Path
    recordings_dir: Path
    wordlist_file: Path
    appdata_root: Path
    settings_file: Path
    history_db: Path
    legacy_wordlist_file: Path | None = None

    @property
    def api_key_file(self) -> Path:
        """Encrypted Deepgram API key file (Windows DPAPI, per user)."""
        return self.appdata_root / "deepgram.key"

    @property
    def ai_key_file(self) -> Path:
        """Encrypted optional Google Gemini API key file (Windows DPAPI)."""
        return self.appdata_root / "gemini.key"

    def ensure(self) -> "AppPaths":
        """Create all data folders if missing (safe to call repeatedly)."""
        self.documents_root.mkdir(parents=True, exist_ok=True)
        self.transcripts_dir.mkdir(parents=True, exist_ok=True)
        self.recordings_dir.mkdir(parents=True, exist_ok=True)
        self.appdata_root.mkdir(parents=True, exist_ok=True)
        return self


def get_paths() -> AppPaths:
    """Build the paths for the current user (or test overrides)."""
    data_override = os.environ.get(ENV_DATA_DIR)
    if data_override:
        documents_root = Path(data_override).expanduser()
    else:
        documents_root = documents_directory() / APP_NAME

    appdata_override = os.environ.get(ENV_APPDATA_DIR)
    if appdata_override:
        appdata_root = Path(appdata_override).expanduser()
    else:
        appdata_root = local_appdata_directory() / APP_NAME

    legacy_override = os.environ.get(ENV_LEGACY_WORDLIST)
    if legacy_override:
        legacy_wordlist: Path | None = Path(legacy_override).expanduser()
    else:
        candidate = _project_root() / "wordlist.json"
        legacy_wordlist = candidate if candidate.exists() else None

    return AppPaths(
        documents_root=documents_root,
        transcripts_dir=documents_root / "Transcripts",
        recordings_dir=documents_root / "Recordings",
        wordlist_file=documents_root / "wordlist.json",
        appdata_root=appdata_root,
        settings_file=appdata_root / "settings.ini",
        history_db=appdata_root / "meetings.db",
        legacy_wordlist_file=legacy_wordlist,
    )
