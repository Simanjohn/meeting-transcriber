"""User preferences stored in ``%LOCALAPPDATA%\\MeetingTranscriber\\settings.ini``."""

from __future__ import annotations

import configparser
import os
from dataclasses import dataclass
from pathlib import Path

from .ai import DEFAULT_AI_MODEL, AIError, normalize_model_name

THEME_LIGHT = "light"
THEME_DARK = "dark"
VALID_THEMES = (THEME_LIGHT, THEME_DARK)
MODE_OFFLINE = "offline"
MODE_CLOUD = "cloud"
VALID_MODES = (MODE_OFFLINE, MODE_CLOUD)
RETENTION_CHOICES = (0, 7, 30, 90)  # days; 0 = keep until deleted by hand


def detect_system_theme() -> str:
    """Return Windows' app theme ('light' or 'dark'); falls back to light."""
    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize",
        ) as key:
            value, _ = winreg.QueryValueEx(key, "AppsUseLightTheme")
        return THEME_LIGHT if int(value) else THEME_DARK
    except Exception:
        return THEME_LIGHT


@dataclass
class AppSettings:
    """App preferences. An empty ``theme`` means 'not chosen yet, follow Windows'."""

    theme: str = ""
    record_audio: bool = True
    retention_days: int = 0
    welcome_seen: bool = False
    fast_live: bool = True  # use tiny.en for live captions (base.en for Second Pass)
    # Offline is the default. Cloud mode sends audio to Deepgram when selected.
    transcription_mode: str = MODE_OFFLINE
    # Optional AI summary/Q&A model (Google Gemini; key is stored separately).
    ai_model: str = DEFAULT_AI_MODEL

    @classmethod
    def load(cls, path: str | os.PathLike | None) -> "AppSettings":
        settings = cls()
        try:
            if path is None or not Path(path).exists():
                return settings
            cp = configparser.ConfigParser()
            cp.read(path, encoding="utf-8")
            if cp.has_section("general"):
                settings.welcome_seen = cp.getboolean(
                    "general", "welcome_seen", fallback=False
                )
            if cp.has_section("appearance"):
                theme = cp.get("appearance", "theme", fallback="").strip().lower()
                if theme in VALID_THEMES:
                    settings.theme = theme
            if cp.has_section("recording"):
                settings.record_audio = cp.getboolean(
                    "recording", "record_audio", fallback=True
                )
                days = cp.getint("recording", "retention_days", fallback=0)
                settings.retention_days = days if days in RETENTION_CHOICES else 0
            if cp.has_section("transcription"):
                try:
                    settings.fast_live = cp.getboolean(
                        "transcription", "fast_live", fallback=True
                    )
                except ValueError:
                    settings.fast_live = True
                mode = (
                    cp.get("transcription", "mode", fallback=MODE_OFFLINE)
                    .strip()
                    .lower()
                )
                settings.transcription_mode = (
                    mode if mode in VALID_MODES else MODE_OFFLINE
                )
            if cp.has_section("ai"):
                raw_model = cp.get("ai", "model", fallback=DEFAULT_AI_MODEL)
                try:
                    settings.ai_model = normalize_model_name(raw_model)
                except AIError:
                    settings.ai_model = DEFAULT_AI_MODEL
        except Exception:
            return cls()
        return settings

    def save(self, path: str | os.PathLike | None) -> None:
        """Write settings atomically. Failures are ignored (preferences are optional)."""
        if path is None:
            return
        p = Path(path)
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            cp = configparser.ConfigParser()
            cp["general"] = {"welcome_seen": "true" if self.welcome_seen else "false"}
            cp["appearance"] = {"theme": self.theme if self.theme in VALID_THEMES else ""}
            days = (
                int(self.retention_days)
                if int(self.retention_days) in RETENTION_CHOICES
                else 0
            )
            cp["recording"] = {
                "record_audio": "true" if self.record_audio else "false",
                "retention_days": str(days),
            }
            mode = (
                self.transcription_mode
                if self.transcription_mode in VALID_MODES
                else MODE_OFFLINE
            )
            cp["transcription"] = {
                "fast_live": "true" if self.fast_live else "false",
                "mode": mode,
            }
            try:
                ai_model = normalize_model_name(self.ai_model)
            except AIError:
                ai_model = DEFAULT_AI_MODEL
            cp["ai"] = {"model": ai_model}
            tmp = p.with_name(p.name + ".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                cp.write(f)
            os.replace(tmp, p)
        except Exception:
            pass
