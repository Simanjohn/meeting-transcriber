"""Generate build assets for the Windows package (icon + version resource).

Creates:
  packaging/generated/MeetingTranscriber.ico   multi-size app/installer icon
  packaging/generated/version_info.txt         Windows version info for the .exe

Run with the project virtual environment:

    .venv\\Scripts\\python.exe packaging\\make_assets.py
"""

from __future__ import annotations

import os
import struct
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PACKAGING_DIR = Path(__file__).resolve().parent
APP_ROOT = PACKAGING_DIR.parent
GENERATED = PACKAGING_DIR / "generated"
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

ICON_SIZES = (16, 24, 32, 48, 64, 128, 256)


def _png_bytes(image) -> bytes:
    from PySide6.QtCore import QBuffer, QByteArray, QIODevice

    data = QByteArray()
    buffer = QBuffer(data)
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    if not image.save(buffer, "PNG"):
        raise RuntimeError("Could not encode the icon as PNG.")
    buffer.close()
    return bytes(data)


def _dib_bytes(image) -> bytes:
    """32-bit bottom-up BMP with an empty AND mask (classic .ico image data)."""
    from PySide6.QtGui import QImage

    image = image.convertToFormat(QImage.Format.Format_ARGB32)
    width, height = image.width(), image.height()
    stride = image.bytesPerLine()
    raw = image.constBits().tobytes()
    pixels = b"".join(
        raw[row * stride : row * stride + width * 4]
        for row in range(height - 1, -1, -1)
    )
    mask_stride = ((width + 31) // 32) * 4
    mask = b"\x00" * (mask_stride * height)
    header = struct.pack(
        "<IiiHHIIiiII",
        40,  # BITMAPINFOHEADER size
        width,
        height * 2,  # height includes the AND mask
        1,  # planes
        32,  # bits per pixel
        0,  # BI_RGB
        width * height * 4,
        0,
        0,
        0,
        0,
    )
    return header + pixels + mask


def build_icon(path: Path) -> None:
    """Render the app icon at several sizes into one Windows .ico file."""
    from PySide6.QtGui import QImage, QGuiApplication

    from ui.icons import _draw_icon

    app = QGuiApplication.instance() or QGuiApplication([])  # noqa: F841
    images: list[tuple[int, bytes]] = []
    for size in ICON_SIZES:
        image = _draw_icon(size).toImage().convertToFormat(QImage.Format.Format_ARGB32)
        data = _png_bytes(image) if size >= 256 else _dib_bytes(image)
        images.append((size, data))

    header = struct.pack("<HHH", 0, 1, len(images))
    offset = 6 + 16 * len(images)
    entries = bytearray()
    body = bytearray()
    for size, data in images:
        dimension = 0 if size >= 256 else size
        entries += struct.pack(
            "<BBBBHHII", dimension, dimension, 0, 0, 1, 32, len(data), offset
        )
        body += data
        offset += len(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + bytes(entries) + bytes(body))


def build_version_info(path: Path, version: str) -> None:
    """Write the PyInstaller ``version=`` resource file for the .exe."""
    numbers = [int(part) for part in version.split(".") if part.isdigit()]
    while len(numbers) < 4:
        numbers.append(0)
    file_version = ", ".join(str(n) for n in numbers[:4])
    text = f"""# UTF-8
VSVersionInfo(
  ffi=FixedFileInfo(
    filevers=({file_version}),
    prodvers=({file_version}),
    mask=0x3f,
    flags=0x0,
    OS=0x40004,
    fileType=0x1,
    subtype=0x0,
    date=(0, 0)
  ),
  kids=[
    StringFileInfo(
      [
        StringTable(
          '040904B0',
          [
            StringStruct('CompanyName', 'MeetingTranscriber'),
            StringStruct('FileDescription', 'Meeting Transcriber'),
            StringStruct('FileVersion', '{version}'),
            StringStruct('InternalName', 'MeetingTranscriber'),
            StringStruct('LegalCopyright', 'Meeting Transcriber'),
            StringStruct('OriginalFilename', 'MeetingTranscriber.exe'),
            StringStruct('ProductName', 'Meeting Transcriber'),
            StringStruct('ProductVersion', '{version}')
          ]
        )
      ]
    ),
    VarFileInfo([VarStruct('Translation', [1033, 1200])])
  ]
)
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def main() -> int:
    from core import __version__

    icon_path = GENERATED / "MeetingTranscriber.ico"
    version_path = GENERATED / "version_info.txt"
    build_icon(icon_path)
    build_version_info(version_path, __version__)
    print(f"version={__version__}")
    print(f"icon={icon_path} ({icon_path.stat().st_size} bytes)")
    print(f"version_info={version_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
