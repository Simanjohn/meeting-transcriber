"""Meeting history (local SQLite) and old-recording cleanup.

History lives in ``%LOCALAPPDATA%\\MeetingTranscriber\\meetings.db``.
Nothing here ever touches the network or learns anything automatically.
"""

from __future__ import annotations

import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from .paths import AppPaths

_MONTHS = (
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)

_UNSET = object()


def default_meeting_title(when: float | None = None) -> str:
    """Readable default title for a meeting started at ``when`` (epoch seconds)."""
    t = time.localtime(time.time() if when is None else when)
    return (
        f"Meeting {t.tm_mday} {_MONTHS[t.tm_mon - 1]} {t.tm_year}, "
        f"{t.tm_hour:02d}:{t.tm_min:02d}"
    )


def format_meeting_time(when: float) -> str:
    """Short local date/time label, e.g. ``23 Dec 2026, 10:00``."""
    t = time.localtime(when)
    return (
        f"{t.tm_mday} {_MONTHS[t.tm_mon - 1]} {t.tm_year}, "
        f"{t.tm_hour:02d}:{t.tm_min:02d}"
    )


def format_duration(seconds: float) -> str:
    """Compact duration for history rows: ``12:34`` or ``1:02:03``."""
    total = int(max(0.0, float(seconds or 0)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


@dataclass(frozen=True)
class Meeting:
    id: int
    title: str
    created_at: float
    updated_at: float
    duration_seconds: float
    recording_path: str | None
    transcript: str
    live_transcript: str
    second_pass_done: bool


_SCHEMA = """
CREATE TABLE IF NOT EXISTS meetings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    duration_seconds REAL NOT NULL DEFAULT 0,
    recording_path TEXT,
    transcript TEXT NOT NULL DEFAULT '',
    live_transcript TEXT NOT NULL DEFAULT '',
    second_pass_done INTEGER NOT NULL DEFAULT 0
);
"""


def _row_to_meeting(row: sqlite3.Row) -> Meeting:
    return Meeting(
        id=int(row["id"]),
        title=str(row["title"]),
        created_at=float(row["created_at"]),
        updated_at=float(row["updated_at"]),
        duration_seconds=float(row["duration_seconds"]),
        recording_path=row["recording_path"],
        transcript=str(row["transcript"] or ""),
        live_transcript=str(row["live_transcript"] or ""),
        second_pass_done=bool(row["second_pass_done"]),
    )


class MeetingStore:
    """Small SQLite-backed history of saved meetings (local only)."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with closing(self._connect()) as conn:
            with conn:
                conn.executescript(_SCHEMA)

    # -------------------------------------------------------------- writing
    def add_meeting(
        self,
        title: str,
        *,
        created_at: float | None = None,
        duration_seconds: float = 0.0,
        recording_path: str | None = None,
        transcript: str = "",
    ) -> Meeting:
        now = time.time()
        created = now if created_at is None else float(created_at)
        clean_title = str(title).strip() or default_meeting_title(created)
        with closing(self._connect()) as conn:
            with conn:
                cur = conn.execute(
                    "INSERT INTO meetings (title, created_at, updated_at, "
                    "duration_seconds, recording_path, transcript, live_transcript, "
                    "second_pass_done) VALUES (?, ?, ?, ?, ?, ?, ?, 0)",
                    (
                        clean_title,
                        created,
                        now,
                        max(0.0, float(duration_seconds)),
                        str(recording_path) if recording_path else None,
                        str(transcript or ""),
                        str(transcript or ""),
                    ),
                )
                new_id = int(cur.lastrowid)
        meeting = self.get_meeting(new_id)
        assert meeting is not None
        return meeting

    def update_transcript(
        self,
        meeting_id: int,
        transcript: str,
        *,
        duration_seconds: float | None = None,
        recording_path: object = _UNSET,
    ) -> bool:
        """Update the live transcript (and optionally duration/recording)."""
        sets = [
            "transcript = ?",
            "live_transcript = ?",
            "updated_at = ?",
        ]
        params: list[object] = [
            str(transcript or ""),
            str(transcript or ""),
            time.time(),
        ]
        if duration_seconds is not None:
            sets.append("duration_seconds = ?")
            params.append(max(0.0, float(duration_seconds)))
        if recording_path is not _UNSET:
            sets.append("recording_path = ?")
            params.append(str(recording_path) if recording_path else None)
        params.append(int(meeting_id))
        with closing(self._connect()) as conn:
            with conn:
                cur = conn.execute(
                    f"UPDATE meetings SET {', '.join(sets)} WHERE id = ?", params
                )
                return cur.rowcount > 0

    def update_second_pass(self, meeting_id: int, transcript: str) -> bool:
        """Replace the transcript with the Second Pass text (live copy kept)."""
        with closing(self._connect()) as conn:
            with conn:
                cur = conn.execute(
                    "UPDATE meetings SET transcript = ?, second_pass_done = 1, "
                    "updated_at = ? WHERE id = ?",
                    (str(transcript or ""), time.time(), int(meeting_id)),
                )
                return cur.rowcount > 0

    def rename_meeting(self, meeting_id: int, title: str) -> bool:
        clean = str(title).strip()
        if not clean:
            return False
        with closing(self._connect()) as conn:
            with conn:
                cur = conn.execute(
                    "UPDATE meetings SET title = ?, updated_at = ? WHERE id = ?",
                    (clean[:120], time.time(), int(meeting_id)),
                )
                return cur.rowcount > 0

    def delete_meeting(self, meeting_id: int) -> bool:
        """Remove a history entry. Recording files on disk are left alone."""
        with closing(self._connect()) as conn:
            with conn:
                cur = conn.execute(
                    "DELETE FROM meetings WHERE id = ?", (int(meeting_id),)
                )
                return cur.rowcount > 0

    def clear_missing_recordings(self) -> int:
        """Forget recording links whose WAV file no longer exists on disk."""
        changed = 0
        with closing(self._connect()) as conn:
            with conn:
                rows = conn.execute(
                    "SELECT id, recording_path FROM meetings "
                    "WHERE recording_path IS NOT NULL"
                ).fetchall()
                for row in rows:
                    path = row["recording_path"]
                    if path and not Path(path).exists():
                        conn.execute(
                            "UPDATE meetings SET recording_path = NULL, "
                            "updated_at = ? WHERE id = ?",
                            (time.time(), int(row["id"])),
                        )
                        changed += 1
        return changed

    # -------------------------------------------------------------- reading
    def get_meeting(self, meeting_id: int) -> Meeting | None:
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT * FROM meetings WHERE id = ?", (int(meeting_id),)
            ).fetchone()
        return _row_to_meeting(row) if row is not None else None

    def list_meetings(self) -> list[Meeting]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM meetings ORDER BY created_at DESC, id DESC"
            ).fetchall()
        return [_row_to_meeting(row) for row in rows]

    def count(self) -> int:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT COUNT(*) FROM meetings").fetchone()
        return int(row[0]) if row is not None else 0


def cleanup_old_recordings(
    paths: AppPaths,
    retention_days: int,
    store: MeetingStore | None = None,
    *,
    now: float | None = None,
) -> int:
    """Delete ``.wav`` recordings older than ``retention_days`` (0 = never).

    Only audio files inside the app's Recordings folder are touched.
    Transcripts are never deleted automatically. Returns files removed.
    """
    days = int(retention_days or 0)
    if days <= 0:
        return 0
    cutoff = (time.time() if now is None else float(now)) - days * 86400.0
    removed = 0
    folder = Path(paths.recordings_dir)
    if folder.is_dir():
        for wav in folder.glob("*.wav"):
            try:
                if wav.is_file() and wav.stat().st_mtime < cutoff:
                    wav.unlink()
                    removed += 1
            except OSError:
                pass
    if store is not None:
        try:
            store.clear_missing_recordings()
        except Exception:
            pass
    return removed
