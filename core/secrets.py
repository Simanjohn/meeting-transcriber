"""Encrypted storage for optional API keys on Windows (Deepgram and Gemini).

Keys are encrypted with Windows DPAPI (``CryptProtectData``), tied to the
current Windows user account. The encrypted files live in
``%LOCALAPPDATA%\\MeetingTranscriber`` (``deepgram.key`` and ``gemini.key``).
Plaintext is never written to disk, settings or logs.
"""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path


class SecretStoreError(RuntimeError):
    """Raised when the API key cannot be encrypted or decrypted safely."""


_MAGIC = b"MTDG1\n"
_ENTROPY = b"MeetingTranscriber.Deepgram.v1"
_AI_MAGIC = b"MTAI1\n"
_AI_ENTROPY = b"MeetingTranscriber.Gemini.v1"
_CRYPTPROTECT_UI_FORBIDDEN = 0x1


class _DataBlob(ctypes.Structure):
    _fields_ = [
        ("cbData", ctypes.c_uint32),
        ("pbData", ctypes.POINTER(ctypes.c_char)),
    ]


def _make_blob(data: bytes) -> tuple[_DataBlob, ctypes.Array]:
    buffer = ctypes.create_string_buffer(data, len(data))
    blob = _DataBlob(
        len(data),
        ctypes.cast(buffer, ctypes.POINTER(ctypes.c_char)),
    )
    return blob, buffer


def _dpapi(
    data: bytes,
    *,
    protect: bool,
    entropy: bytes = _ENTROPY,
    description: str = "Meeting Transcriber Deepgram API key",
) -> bytes:
    if os.name != "nt":
        raise SecretStoreError(
            "Encrypted API key storage uses Windows DPAPI and only works on Windows."
        )
    try:
        from ctypes import wintypes

        crypt32 = ctypes.windll.crypt32
        kernel32 = ctypes.windll.kernel32

        blob_ptr = ctypes.POINTER(_DataBlob)
        crypt32.CryptProtectData.argtypes = [
            blob_ptr,
            wintypes.LPCWSTR,
            blob_ptr,
            ctypes.c_void_p,
            ctypes.c_void_p,
            wintypes.DWORD,
            blob_ptr,
        ]
        crypt32.CryptProtectData.restype = wintypes.BOOL
        crypt32.CryptUnprotectData.argtypes = [
            blob_ptr,
            ctypes.c_void_p,
            blob_ptr,
            ctypes.c_void_p,
            ctypes.c_void_p,
            wintypes.DWORD,
            blob_ptr,
        ]
        crypt32.CryptUnprotectData.restype = wintypes.BOOL
        kernel32.LocalFree.argtypes = [ctypes.c_void_p]
        kernel32.LocalFree.restype = ctypes.c_void_p

        in_blob, _in_buffer = _make_blob(data)
        entropy_blob, _entropy_buffer = _make_blob(entropy)
        out_blob = _DataBlob()
        if protect:
            ok = crypt32.CryptProtectData(
                ctypes.byref(in_blob),
                description,
                ctypes.byref(entropy_blob),
                None,
                None,
                _CRYPTPROTECT_UI_FORBIDDEN,
                ctypes.byref(out_blob),
            )
        else:
            ok = crypt32.CryptUnprotectData(
                ctypes.byref(in_blob),
                None,
                ctypes.byref(entropy_blob),
                None,
                None,
                _CRYPTPROTECT_UI_FORBIDDEN,
                ctypes.byref(out_blob),
            )
        if not ok:
            raise OSError(ctypes.get_last_error(), "Windows DPAPI call failed")
        try:
            return ctypes.string_at(out_blob.pbData, out_blob.cbData)
        finally:
            if out_blob.pbData:
                kernel32.LocalFree(ctypes.cast(out_blob.pbData, ctypes.c_void_p))
    except SecretStoreError:
        raise
    except Exception as exc:
        raise SecretStoreError(
            "Windows could not encrypt or decrypt the API key for this user."
        ) from exc


def normalize_api_key(api_key: str) -> str:
    """Trim outer spaces and reject multi-line or spaced keys."""
    key = (api_key or "").strip()
    if not key:
        raise ValueError("The API key is empty.")
    if any(ch.isspace() or ord(ch) < 32 for ch in key):
        raise ValueError("The API key must be one line without spaces.")
    return key


def save_api_key(path: str | os.PathLike, api_key: str) -> None:
    """Encrypt and save the API key for the current Windows user."""
    key = normalize_api_key(api_key)
    target = Path(path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        encrypted = _MAGIC + _dpapi(key.encode("utf-8"), protect=True)
        tmp = target.with_name(target.name + ".tmp")
        with open(tmp, "wb") as handle:
            handle.write(encrypted)
        os.replace(tmp, target)
    except SecretStoreError:
        raise
    except Exception as exc:
        raise SecretStoreError(f"Could not save the API key: {exc}") from exc


def load_api_key(path: str | os.PathLike | None) -> str:
    """Return the saved API key, or ``""`` if missing/unreadable.

    Never raises on a missing or corrupt file so the app can fall back to
    Offline mode cleanly.
    """
    if path is None:
        return ""
    target = Path(path)
    try:
        if not target.exists():
            return ""
        data = target.read_bytes()
        if not data.startswith(_MAGIC):
            return ""
        plain = _dpapi(data[len(_MAGIC) :], protect=False)
        key = plain.decode("utf-8").strip()
        if not key or any(ch.isspace() or ord(ch) < 32 for ch in key):
            return ""
        return key
    except Exception:
        return ""


def has_api_key(path: str | os.PathLike | None) -> bool:
    """True when a readable, non-empty encrypted API key is stored."""
    return bool(load_api_key(path))


def delete_api_key(path: str | os.PathLike | None) -> None:
    """Remove the saved key file if it exists (never fails for a missing file)."""
    if path is None:
        return
    try:
        Path(path).unlink(missing_ok=True)
    except OSError:
        pass


# ------------------------------------------------------- optional AI key
def save_ai_key(path: str | os.PathLike, api_key: str) -> None:
    """Encrypt and save the optional Google Gemini API key for this user."""
    key = normalize_api_key(api_key)
    target = Path(path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        encrypted = _AI_MAGIC + _dpapi(
            key.encode("utf-8"),
            protect=True,
            entropy=_AI_ENTROPY,
            description="Meeting Transcriber Google Gemini API key",
        )
        tmp = target.with_name(target.name + ".tmp")
        with open(tmp, "wb") as handle:
            handle.write(encrypted)
        os.replace(tmp, target)
    except SecretStoreError:
        raise
    except Exception as exc:
        raise SecretStoreError(f"Could not save the AI key: {exc}") from exc


def load_ai_key(path: str | os.PathLike | None) -> str:
    """Return the saved Gemini key, or ``""`` if missing/unreadable.

    Never raises on a missing or corrupt file so AI features can simply show
    their "add a key" message.
    """
    if path is None:
        return ""
    target = Path(path)
    try:
        if not target.exists():
            return ""
        data = target.read_bytes()
        if not data.startswith(_AI_MAGIC):
            return ""
        plain = _dpapi(
            data[len(_AI_MAGIC) :],
            protect=False,
            entropy=_AI_ENTROPY,
        )
        key = plain.decode("utf-8").strip()
        if not key or any(ch.isspace() or ord(ch) < 32 for ch in key):
            return ""
        return key
    except Exception:
        return ""


def has_ai_key(path: str | os.PathLike | None) -> bool:
    """True when a readable, non-empty encrypted AI key is stored."""
    return bool(load_ai_key(path))


def delete_ai_key(path: str | os.PathLike | None) -> None:
    """Remove the saved AI key file if it exists (safe to repeat)."""
    if path is None:
        return
    try:
        Path(path).unlink(missing_ok=True)
    except OSError:
        pass
