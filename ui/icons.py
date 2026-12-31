"""Programmatically drawn app icon (no binary asset files needed)."""

from __future__ import annotations

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QIcon, QLinearGradient, QPainter, QPixmap


def _draw_icon(size: int) -> QPixmap:
    pix = QPixmap(size, size)
    pix.fill(Qt.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing, True)
    p.setPen(Qt.NoPen)

    s = float(size)
    r = s * 0.22
    grad = QLinearGradient(0, 0, s, s)
    grad.setColorAt(0.0, QColor("#3B82F6"))
    grad.setColorAt(1.0, QColor("#4338CA"))
    p.setBrush(QBrush(grad))
    p.drawRoundedRect(QRectF(0.0, 0.0, s, s), r, r)

    # Centered waveform bars (relative heights, symmetric around the middle).
    heights = [0.22, 0.42, 0.68, 0.46, 0.86, 0.58, 0.30]
    n = len(heights)
    cx = s / 2.0
    cy = s / 2.0
    total_w = s * 0.64
    gap = total_w / (n * 2.2)
    bar_w = (total_w - gap * (n - 1)) / n
    p.setBrush(QColor("#FFFFFF"))
    for i, h in enumerate(heights):
        x = cx - total_w / 2.0 + i * (bar_w + gap)
        bh = s * 0.5 * h
        p.drawRoundedRect(
            QRectF(x, cy - bh / 2.0, bar_w, bh), bar_w / 2.0, bar_w / 2.0
        )
    p.end()
    return pix


def make_app_icon() -> QIcon:
    """A rounded indigo-blue square with a white waveform (crisp at any size)."""
    icon = QIcon()
    for size in (16, 24, 32, 48, 64, 128, 256):
        icon.addPixmap(_draw_icon(size))
    return icon
