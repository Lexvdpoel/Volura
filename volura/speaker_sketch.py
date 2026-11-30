"""Sketches of the speaker cabinet types: a cut through the side, front at the left.

The cabinet type of the speaker dialog is a word - sealed, vented, front loaded horn, tapped
horn, top - and these pictures show what the word means: where the driver sits, where the air
goes and where it comes out. They are drawn with QPainter in the colours of the theme, so they
follow a dark theme and need no image files; `draw` paints one in any rectangle, `icon` makes
the small one for the combo box and `CabinetSketch` is the widget under it.
"""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QSizePolicy, QWidget

from . import theme

#: the kinds the dialog offers, as its combo box names them
KINDS = ("sealed", "vented", "front_horn", "tapped_horn", "top")


def _colours():
    dark = theme.is_dark()
    return {"wood": QColor("#c08a55" if dark else "#b9844f"),
            "edge": QColor("#e2c39c" if dark else "#6b4a2b"),
            "air": QColor("#3a4250" if dark else "#e7f0fa"),
            "flow": theme.qcolor("info"),
            "cone": QColor("#d5d8dd" if dark else "#3b4048"),
            "magnet": QColor("#8a9099" if dark else "#6b7280")}


def _box(p: QPainter, r: QRectF, c: dict, wall: float) -> QRectF:
    """The walls of a cabinet in `r`, and the inside they leave."""
    p.setPen(QPen(c["edge"], 1.0))
    p.setBrush(c["wood"])
    p.drawRect(r)
    inner = r.adjusted(wall, wall, -wall, -wall)
    p.setBrush(c["air"])
    p.drawRect(inner)
    return inner


def _driver(p: QPainter, x: float, y: float, size: float, c: dict, facing: float = 1.0):
    """A cone driver seen from the side, its front at `x`, firing towards `facing` (-1 left)."""
    depth = 0.45 * size
    cone = QPolygonF([QPointF(x, y - size / 2), QPointF(x, y + size / 2),
                      QPointF(x + facing * depth, y + size / 6),
                      QPointF(x + facing * depth, y - size / 6)])
    p.setPen(QPen(c["edge"], 1.0))
    p.setBrush(c["cone"])
    p.drawPolygon(cone)
    p.setBrush(c["magnet"])
    m = size / 3
    left = x + facing * depth if facing > 0 else x + facing * (depth + m * 0.8)
    p.drawRect(QRectF(left, y - m / 2, m * 0.8, m))


def _opening(p: QPainter, r: QRectF, wall: float, y_top: float, y_bottom: float, c: dict):
    """A hole in the front wall from `y_top` to `y_bottom`: where the air comes out."""
    p.setPen(Qt.NoPen)
    p.setBrush(c["air"])
    p.drawRect(QRectF(r.left() - 0.5, y_top, wall + 1.0, y_bottom - y_top))


def _arrow(p: QPainter, pts: list, c: dict, width: float):
    """The way the air goes: a line through `pts` with a head at the end."""
    pen = QPen(c["flow"], width, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)
    path = QPainterPath(QPointF(*pts[0]))
    for x, y in pts[1:]:
        path.lineTo(QPointF(x, y))
    p.drawPath(path)
    (x0, y0), (x1, y1) = pts[-2], pts[-1]
    dx, dy = x1 - x0, y1 - y0
    n = max(1e-6, (dx * dx + dy * dy) ** 0.5)
    ux, uy = dx / n, dy / n
    h = 3.0 * width
    p.setBrush(c["flow"])
    p.setPen(Qt.NoPen)
    p.drawPolygon(QPolygonF([QPointF(x1 + ux * h, y1 + uy * h),
                             QPointF(x1 - uy * h, y1 + ux * h),
                             QPointF(x1 + uy * h, y1 - ux * h)]))


def _shelf(p: QPainter, x0: float, x1: float, y: float, wall: float, c: dict):
    p.setPen(QPen(c["edge"], 1.0))
    p.setBrush(c["wood"])
    p.drawRect(QRectF(min(x0, x1), y - wall / 2, abs(x1 - x0), wall))


def draw(p: QPainter, rect: QRectF, kind: str):
    """Paint the cut through a cabinet of `kind` into `rect` (front at the left)."""
    c = _colours()
    p.save()
    p.setRenderHint(QPainter.Antialiasing, True)
    side = min(rect.width(), rect.height() * 1.25)
    w, h = side * 0.78, side * 0.78 / 1.25 * (1.25 if kind in ("front_horn", "tapped_horn",
                                                               "top") else 1.0)
    h = min(h, rect.height() * 0.92)
    r = QRectF(rect.center().x() - w / 2, rect.center().y() - h / 2, w, h)
    wall = max(1.5, 0.06 * min(w, h))
    lw = max(1.0, 0.025 * min(w, h))
    inner = _box(p, r, c, wall)
    x0, x1, y0, y1 = inner.left(), inner.right(), inner.top(), inner.bottom()
    iw, ih = inner.width(), inner.height()
    if kind == "sealed":
        _driver(p, r.left() + wall, r.center().y(), 0.55 * ih, c)
    elif kind == "vented":
        _driver(p, r.left() + wall, y0 + 0.38 * ih, 0.5 * ih, c)
        ty, tube = y0 + 0.82 * ih, 0.16 * ih         # a tube through the front, low down
        _opening(p, r, wall, ty - tube / 2, ty + tube / 2, c)
        p.setPen(QPen(c["edge"], 1.0))
        p.setBrush(c["wood"])
        p.drawRect(QRectF(r.left(), ty - tube / 2 - wall / 3, 0.55 * iw + wall, wall / 3))
        p.drawRect(QRectF(r.left(), ty + tube / 2, 0.55 * iw + wall, wall / 3))
        _arrow(p, [(x0 + 0.6 * iw, ty), (r.left() - 0.04 * w, ty)], c, lw)
    elif kind == "front_horn":
        # the driver in a closed chamber at the top front, firing back into the throat; the
        # horn runs back over the top, turns at the back wall and grows to its mouth, the
        # whole lower front
        mid = y0 + 0.42 * ih
        _shelf(p, x0, x1 - 0.22 * iw, mid, wall, c)
        p.setPen(QPen(c["edge"], 1.0))
        p.setBrush(c["wood"])
        p.drawRect(QRectF(x0 + 0.26 * iw, y0, wall, mid - y0))       # the chamber's wall
        _driver(p, x0 + 0.26 * iw + wall, y0 + 0.21 * ih, 0.28 * ih, c, facing=1.0)
        _opening(p, r, wall, mid + wall, y1, c)
        _arrow(p, [(x0 + 0.5 * iw, y0 + 0.21 * ih), (x1 - 0.1 * iw, y0 + 0.21 * ih),
                   (x1 - 0.1 * iw, y0 + 0.7 * ih), (r.left() - 0.04 * w, y0 + 0.7 * ih)], c, lw)
    elif kind == "tapped_horn":
        # a folded pipe closed at the top back; the driver in the first shelf drives it from
        # both sides of the cone, and the mouth is the lower front
        for k, yy in enumerate((0.3, 0.62)):
            if k % 2 == 0:
                _shelf(p, x0 + 0.2 * iw, x1, y0 + yy * ih, wall, c)
            else:
                _shelf(p, x0, x1 - 0.2 * iw, y0 + yy * ih, wall, c)
        _driver(p, x0 + 0.55 * iw, y0 + 0.3 * ih, 0.24 * iw, c, facing=1.0)
        _opening(p, r, wall, y0 + 0.62 * ih + wall, y1, c)
        _arrow(p, [(x1 - 0.08 * iw, y0 + 0.12 * ih), (x0 + 0.1 * iw, y0 + 0.12 * ih),
                   (x0 + 0.1 * iw, y0 + 0.46 * ih), (x1 - 0.1 * iw, y0 + 0.46 * ih),
                   (x1 - 0.1 * iw, y0 + 0.82 * ih), (r.left() - 0.04 * w, y0 + 0.82 * ih)],
               c, lw)
    elif kind == "top":
        # the woofer low, the waveguide above it with the horn driver behind its throat
        _driver(p, r.left() + wall, y0 + 0.68 * ih, 0.42 * ih, c)
        gy, gh = y0 + 0.2 * ih, 0.3 * ih
        throat = x0 + 0.42 * iw
        guide = QPainterPath(QPointF(r.left() + wall, gy - gh / 2))
        guide.cubicTo(QPointF(x0 + 0.2 * iw, gy - gh / 2), QPointF(throat - 0.1 * iw, gy - 0.04 * ih),
                      QPointF(throat, gy - 0.03 * ih))
        guide.lineTo(QPointF(throat, gy + 0.03 * ih))
        guide.cubicTo(QPointF(throat - 0.1 * iw, gy + 0.04 * ih), QPointF(x0 + 0.2 * iw, gy + gh / 2),
                      QPointF(r.left() + wall, gy + gh / 2))
        guide.closeSubpath()
        p.setPen(QPen(c["edge"], 1.0))
        p.setBrush(c["cone"].lighter(150) if theme.is_dark() else c["cone"].lighter(250))
        p.drawPath(guide)
        p.setBrush(c["magnet"])
        p.drawRect(QRectF(throat, gy - 0.07 * ih, 0.16 * iw, 0.14 * ih))
    p.restore()


def icon(kind: str, size: QSize = QSize(40, 32)) -> QIcon:
    """The small picture of a cabinet type, for the combo box."""
    pix = QPixmap(size)
    pix.fill(Qt.transparent)
    p = QPainter(pix)
    draw(p, QRectF(0, 0, size.width(), size.height()), kind)
    p.end()
    return QIcon(pix)


class CabinetSketch(QWidget):
    """The cut through the cabinet type that is chosen, under the combo box that chooses it."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.kind = "vented"
        self.setMinimumHeight(110)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setAccessibleName("cabinet sketch")

    def set_kind(self, kind: str):
        self.kind = kind if kind in KINDS else "vented"
        self.update()

    def sizeHint(self) -> QSize:
        return QSize(200, 120)

    def paintEvent(self, _event):
        p = QPainter(self)
        draw(p, QRectF(self.rect()), self.kind)
        p.end()
