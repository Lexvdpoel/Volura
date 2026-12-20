"""The "Set Bed Corners…" dialog: where the bed is in the photo.

The photo of the laser bed is shown scaled to fit and the user clicks the four
corners of the bed in order - front-left, front-right, back-right, back-left -
while a line above the photo says which corner comes next. The clicked points
are drawn as numbered dots joined by lines, so the quad can be checked before
OK is pressed. The dialog gives the corners back in pixels of the photo and the
bed size in millimetres; the window remembers them as fractions of the photo,
so the next photo from the same fixed camera is straightened without this
dialog.
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout,
                               QHBoxLayout, QLabel, QPushButton, QVBoxLayout)

from . import bed_photo, sheet_image, theme
from .i18n import tr

#: the photo is scaled to fit at most this much of the window, in pixels
MAX_W = 900
MAX_H = 650

#: the four corners in the order they are clicked, with the text that names each
CORNER_TEXTS = (
    tr("Click the front-left corner of the bed"),
    tr("Click the front-right corner of the bed"),
    tr("Click the back-right corner of the bed"),
    tr("Click the back-left corner of the bed"),
)


class CornerView(QLabel):
    """The photo scaled to fit, with the four bed corners clicked in.

    The points are kept in pixels of the photo, so the view can show the photo
    at any size; `clicked` comes after every click and after a reset, because
    the dialog only has to look at the points then.
    """

    clicked = Signal()

    #: the radius of a corner dot, in pixels of the view
    DOT = 7

    def __init__(self, image):
        super().__init__()
        self.image = np.asarray(image)
        self.rows, self.cols = self.image.shape[:2]
        self.scale = min(MAX_W / float(self.cols), MAX_H / float(self.rows))
        self.pixels = sheet_image.qimage_of(self.image).scaled(
            max(1, int(round(self.cols * self.scale))),
            max(1, int(round(self.rows * self.scale))),
            Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.points: list = []
        self.setFixedSize(self.pixels.size())
        self.setToolTip(tr("Click the four corners of the bed, in order"))

    def add_point(self, x, y):
        """One more corner, in pixels of the photo; a fifth click does nothing."""
        if len(self.points) >= 4:
            return
        self.points.append((float(x), float(y)))
        self.update()
        self.clicked.emit()

    def reset(self):
        """Start over: no corners are set."""
        self.points = []
        self.update()
        self.clicked.emit()

    def corners(self):
        """The points as a (4, 2) array, or None when fewer than four are set."""
        if len(self.points) < 4:
            return None
        return np.array(self.points, dtype=float)

    def mousePressEvent(self, event):
        if event.button() != Qt.LeftButton:
            return
        self.add_point(event.position().x() / self.scale, event.position().y() / self.scale)
        event.accept()

    def paintEvent(self, event):
        p = QPainter(self)
        p.drawImage(0, 0, self.pixels)
        pen = QPen(theme.qcolor("info"))
        pen.setWidth(2)
        p.setPen(pen)
        pts = [QPointF(pt[0] * self.scale, pt[1] * self.scale) for pt in self.points]
        if len(pts) >= 2:
            p.drawPolyline(*([pts + pts[:1]] if len(pts) == 4 else [pts]))
        for i, pt in enumerate(pts):
            p.setBrush(theme.qcolor("info"))
            p.drawEllipse(pt, self.DOT, self.DOT)
            p.setPen(QPen(QColor("#ffffff")))
            font = p.font()
            font.setBold(True)
            p.setFont(font)
            p.drawText(QPointF(pt.x() - self.DOT, pt.y() + self.DOT * 0.4), str(i + 1))
            p.setPen(pen)
        p.end()


class BedCornersDialog(QDialog):
    """The dialog of View > Bed Photo > Set Bed Corners….

    The four corners of the bed are clicked in the photo and the width and
    depth of the bed are said in millimetres. OK is only enabled when four
    points are set and they form a convex quadrilateral.
    """

    def __init__(self, win, image, corners=None, bed_w=None, bed_h=None):
        super().__init__(win)
        sheet = win.doc.sheet
        self.setWindowTitle(tr("Bed Corners"))
        self.setToolTip(tr("Point out the bed in the photo: its four corners and its size"))
        lay = QVBoxLayout(self)

        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setTextFormat(Qt.PlainText)
        lay.addWidget(self.note)

        self.view = CornerView(image)
        lay.addWidget(self.view, alignment=Qt.AlignLeft | Qt.AlignTop)
        if corners is not None:
            found = np.asarray(corners, dtype=float)
            if found.shape == (4, 2):
                self.view.points = [tuple(pt) for pt in np.clip(
                    found, 0.0, [self.view.cols - 1.0, self.view.rows - 1.0])]

        form = QFormLayout()

        def spin(value):
            sp = QDoubleSpinBox()
            sp.setRange(50.0, 2000.0)
            sp.setDecimals(1)
            sp.setSuffix(" mm")
            sp.setValue(max(50.0, min(2000.0, float(value or 0.0))))
            sp.setMaximumWidth(150)
            sp.valueChanged.connect(self._state)
            return sp

        self.width_sp = spin(bed_w or sheet.sheet_w or 400.0)
        self.width_sp.setToolTip(tr("How wide the bed is, from left to right"))
        form.addRow(tr("Bed width"), self.width_sp)
        self.depth_sp = spin(bed_h or sheet.sheet_h or 300.0)
        self.depth_sp.setToolTip(tr("How deep the bed is, from front to back"))
        form.addRow(tr("Bed depth"), self.depth_sp)
        lay.addLayout(form)

        row = QHBoxLayout()
        reset = QPushButton(tr("Reset"))
        reset.setToolTip(tr("Start over with the four corners"))
        reset.clicked.connect(self.view.reset)
        row.addWidget(reset)
        row.addStretch(1)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, self)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        row.addWidget(self.buttons)
        lay.addLayout(row)

        self.view.clicked.connect(self._state)
        self._state()

    def values(self):
        """What the dialog gives back: the corners in pixels of the photo and the bed size."""
        return self.view.corners(), float(self.width_sp.value()), float(self.depth_sp.value())

    def _state(self):
        """The line of text above the photo and whether OK may be pressed."""
        n = len(self.view.points)
        if n < 4:
            self.note.setText(CORNER_TEXTS[n])
        else:
            self.note.setText(tr("All four corners are set; press OK to use the photo."))
        corners = self.view.corners()
        ok = corners is not None and bed_photo.corners_ok(corners, self.view.cols, self.view.rows)
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(ok)

    def accept(self):
        corners = self.view.corners()
        if corners is None or not bed_photo.corners_ok(corners, self.view.cols, self.view.rows):
            return
        super().accept()