"""Small custom-painted widgets."""

from __future__ import annotations

from PySide6.QtCore import QRectF, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QLabel, QSizePolicy, QWidget


class LevelMeter(QWidget):
    """A compact segmented audio level meter (0.0 .. 1.0)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._level = 0.0
        self._segments = 40
        self._bg = QColor("#1E2C46")
        self._bar = QColor("#4F8CFF")
        self._hot = QColor("#FBBF24")
        self._clip = QColor("#F87171")
        self.setMinimumWidth(140)
        self.setFixedHeight(24)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setToolTip("Input level — microphone + call audio")

    def sizeHint(self) -> QSize:
        return QSize(320, 24)

    def set_level(self, level: float) -> None:
        level = max(0.0, min(1.0, float(level)))
        if abs(level - self._level) > 0.004 or (level == 0.0 and self._level != 0.0):
            self._level = level
            self.update()

    def level(self) -> float:
        return self._level

    def set_colors(
        self, background: QColor, bar: QColor, hot: QColor, clip: QColor
    ) -> None:
        self._bg = QColor(background)
        self._bar = QColor(bar)
        self._hot = QColor(hot)
        self._clip = QColor(clip)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 (Qt name)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setPen(Qt.NoPen)

        w = float(self.width())
        h = float(self.height())
        n = self._segments
        gap = 3.0
        seg_w = max(2.0, (w - gap * (n - 1)) / n)
        bar_h = min(10.0, h * 0.42)
        y = (h - bar_h) / 2.0
        radius = min(2.5, seg_w / 2.2, bar_h / 2.2)

        lit = int(round(self._level * n))
        if self._level > 0.002 and lit == 0:
            lit = 1

        for i in range(n):
            x = i * (seg_w + gap)
            rect = QRectF(x, y, seg_w, bar_h)
            if i < lit:
                # Colour shifts from accent -> hot -> clip near the top of the range.
                frac = (i + 1) / n
                if frac > 0.90:
                    painter.setBrush(self._clip)
                elif frac > 0.72:
                    painter.setBrush(self._hot)
                else:
                    painter.setBrush(self._bar)
            else:
                painter.setBrush(self._bg)
            painter.drawRoundedRect(rect, radius, radius)
        painter.end()


class StatusPill(QLabel):
    """Rounded status label whose colours follow a ``state`` property."""

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setObjectName("pill")
        self.setProperty("state", "loading")
        self.setAlignment(Qt.AlignCenter)

    def set_state(self, text: str, state: str) -> None:
        self.setText(text)
        if self.property("state") != state:
            self.setProperty("state", state)
            style = self.style()
            style.unpolish(self)
            style.polish(self)
        self.update()

    @property
    def state(self) -> str:
        value = self.property("state")
        return str(value) if value is not None else ""


class Toast(QLabel):
    """Transient notification pill shown over the bottom-right of the window."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("toast")
        self.setAlignment(Qt.AlignCenter)
        self.setWordWrap(True)
        self.setMaximumWidth(460)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self._message = ""
        self.hide()
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.hide)

    def show_message(self, message: str, timeout_ms: int = 4200) -> None:
        self._message = str(message)
        self.setText(self._message)
        self.adjustSize()
        self.reposition()
        self.raise_()
        self.show()
        self._timer.start(max(800, int(timeout_ms)))

    def message(self) -> str:
        return self._message

    def reposition(self) -> None:
        parent = self.parentWidget()
        if parent is None:
            return
        margin = 22
        x = max(8, parent.width() - self.width() - margin)
        y = max(8, parent.height() - self.height() - 48)
        self.move(x, y)
