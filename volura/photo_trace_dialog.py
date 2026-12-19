"""The "Trace Tools on Photo…" dialog: where the paper is and what the tools come out as.

The photo of tools on a sheet of paper is shown on the left with the four corners of the
paper as handles that can be dragged, because a photo is rarely taken square on the sheet:
the paper is what makes the picture a ruler, and when its corners are wrong every tool is
the wrong size. On the right the paper is shown as it looks from above with the outlines
that are traced in it, so the size and the shape of a tool can be checked before anything
goes on the worksheet. The tracing is done again when a handle is let go and when a field
is left, and not on every pixel the mouse moves over.

The grey values are the ones `laser_image.to_gray` gives: 1.0 is dark, so the paper is
light on the screen and a tool is dark, as it is on the sheet.
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                               QFormLayout, QHBoxLayout, QLabel, QSlider, QVBoxLayout, QWidget)

from . import photo_trace, theme
from .i18n import tr, trn

#: the part of the photo the handles start on when no paper is found in it
INSET = 0.10

#: the colour of the outlines in the preview: the red of the cut layer they go on
CUT = QColor("#ff0000")


def image_of(gray) -> QImage:
    """The grey values (1.0 = dark) as a QImage to show: dark stays dark on the screen."""
    values = np.atleast_2d(np.asarray(gray, dtype=float))
    rows, cols = values.shape
    data = np.ascontiguousarray(np.rint((1.0 - np.clip(values, 0.0, 1.0)) * 255.0), dtype=np.uint8)
    line = (cols + 3) // 4 * 4              # QImage wants every row on four bytes
    if line > cols:
        padded = np.zeros((rows, line), dtype=np.uint8)
        padded[:, :cols] = data
        data = padded
    # a copy, so the array may go: the QImage owns its pixels then
    return QImage(data, cols, rows, line, QImage.Format_Grayscale8).copy()


class PhotoView(QWidget):
    """The photo with the four corners of the paper as handles.

    The corners are dragged in pixels of the photo and the view only shows them scaled to
    fit; `cornersMoved` comes when a handle is let go, because tracing a photo is far too
    slow to do while the mouse moves.
    """

    cornersMoved = Signal()

    #: the radius of a handle, in pixels of the view
    HANDLE = 7

    def __init__(self, gray):
        super().__init__()
        self.gray = np.atleast_2d(np.asarray(gray, dtype=float))
        self.rows, self.cols = self.gray.shape
        self.pixels = image_of(self.gray)
        self.corners = np.array([[self.cols * INSET, self.rows * INSET],
                                 [self.cols * (1.0 - INSET), self.rows * INSET],
                                 [self.cols * (1.0 - INSET), self.rows * (1.0 - INSET)],
                                 [self.cols * INSET, self.rows * (1.0 - INSET)]], dtype=float)
        self._drag = -1
        self.setMinimumSize(360, 260)
        self.setToolTip(tr("Drag the four handles to the four corners of the paper"))

    def set_corners(self, corners):
        """The corners as they were found, in pixels of the photo."""
        found = np.asarray(corners, dtype=float)
        if found.shape == (4, 2):
            self.corners = np.clip(found, 0.0, [self.cols - 1.0, self.rows - 1.0])
            self.update()

    def _fit(self) -> tuple:
        """Where the photo is drawn and how big it is there: a scale and the top left."""
        scale = min(self.width() / float(self.cols), self.height() / float(self.rows))
        if scale <= 0.0:
            return 1.0, 0.0, 0.0
        return scale, 0.5 * (self.width() - self.cols * scale), \
            0.5 * (self.height() - self.rows * scale)

    def _to_view(self, point) -> QPointF:
        scale, ox, oy = self._fit()
        return QPointF(ox + float(point[0]) * scale, oy + float(point[1]) * scale)

    def _to_photo(self, point) -> np.ndarray:
        scale, ox, oy = self._fit()
        if scale <= 0.0:
            return np.zeros(2)
        return np.array([(float(point.x()) - ox) / scale, (float(point.y()) - oy) / scale])

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(theme.color("sheet_desk")))
        scale, ox, oy = self._fit()
        painter.drawImage(QRectF(ox, oy, self.cols * scale, self.rows * scale), self.pixels)
        pen = QPen(theme.qcolor("info"))
        pen.setWidth(2)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        painter.drawPolygon(QPolygonF([self._to_view(p) for p in self.corners]))
        painter.setBrush(theme.qcolor("info"))
        for corner in self.corners:
            painter.drawEllipse(self._to_view(corner), self.HANDLE, self.HANDLE)

    def mousePressEvent(self, event):
        if event.button() != Qt.LeftButton:
            return
        reach = (self.HANDLE + 4.0) ** 2
        best, near = -1, reach
        for i, corner in enumerate(self.corners):
            here = self._to_view(corner)
            d = (here.x() - event.position().x()) ** 2 + (here.y() - event.position().y()) ** 2
            if d < near:
                best, near = i, d
        if best >= 0:
            self._drag = best
            event.accept()

    def mouseMoveEvent(self, event):
        if self._drag < 0:
            return
        self.corners[self._drag] = np.clip(self._to_photo(event.position()), 0.0,
                                           [self.cols - 1.0, self.rows - 1.0])
        self.update()
        event.accept()

    def mouseReleaseEvent(self, event):
        if self._drag < 0:
            return
        self._drag = -1
        self.cornersMoved.emit()
        event.accept()


class TracePreview(QWidget):
    """The paper as it looks from above, with the outlines that are traced in it over it."""

    def __init__(self):
        super().__init__()
        self.pixels = None
        self.loops: list = []
        self.size_mm = (0.0, 0.0)
        self.setMinimumSize(360, 260)
        self.setToolTip(tr("The tools at the size they have on the paper"))

    def set_result(self, rect, loops, paper) -> None:
        """The rectified paper, the outlines in it and the paper they are in millimetres of."""
        self.pixels = image_of(rect) if rect is not None else None
        self.loops = list(loops)
        self.size_mm = photo_trace.paper_size(paper)
        self.update()

    def _fit(self) -> tuple:
        width_mm, height_mm = self.size_mm
        if width_mm <= 0.0 or height_mm <= 0.0:
            return 1.0, 0.0, 0.0
        scale = min(self.width() / width_mm, self.height() / height_mm)
        if scale <= 0.0:
            return 1.0, 0.0, 0.0
        return scale, 0.5 * (self.width() - width_mm * scale), \
            0.5 * (self.height() - height_mm * scale)

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(theme.color("sheet_desk")))
        scale, ox, oy = self._fit()
        width_mm, height_mm = self.size_mm
        if self.pixels is not None:
            painter.drawImage(QRectF(ox, oy, width_mm * scale, height_mm * scale), self.pixels)
        pen = QPen(CUT)
        pen.setWidth(2)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        for loop in self.loops:
            points = [QPointF(ox + float(p[0]) * scale,
                              oy + (height_mm - float(p[1])) * scale) for p in loop]
            painter.drawPolygon(QPolygonF(points))


class TracePhotoDialog(QDialog):
    """The dialog of File > Import > Trace Tools on Photo…: the corners and the tracing.

    The paper is a size of `photo_trace.PAPERS` and the tools are traced at four pixels to
    the millimetre, which is finer than a laser or a mill can follow and still quick enough
    to redraw when a corner moves. The level of the trace is the level the photo itself
    asks for as long as "Automatic" is ticked; a photo in poor light may need one of its
    own. Everything that is chosen here is remembered in the settings of the window.
    """

    def __init__(self, win, gray, corners=None, name=""):
        super().__init__(win)
        s = win.settings
        self.gray = np.atleast_2d(np.asarray(gray, dtype=float))
        self.name = str(name)
        self.loops: list = []
        self.rect = None
        self.setWindowTitle(tr("Trace Tools on Photo"))
        self.setToolTip(tr("Lay the tools on a sheet of paper and photograph it from above: "
                           "the paper is the ruler that makes the outlines true to size"))
        lay = QVBoxLayout(self)

        panes = QHBoxLayout()
        self.view = PhotoView(self.gray)
        self.preview = TracePreview()
        panes.addWidget(self.view, 3)
        panes.addWidget(self.preview, 2)
        lay.addLayout(panes, 1)

        fields = QFormLayout()
        self.paper = QComboBox()
        for paper in photo_trace.PAPERS:
            self.paper.addItem(paper, paper)
        self.paper.setCurrentIndex(max(0, self.paper.findData(str(s.photo_trace_paper))))
        self.paper.setMaximumWidth(150)
        self.paper.setToolTip(tr("The paper the tools are laid on: it is what gives the "
                                 "outlines their size"))
        self.paper.currentIndexChanged.connect(self._changed)
        fields.addRow(tr("Paper"), self.paper)

        level_row = QHBoxLayout()
        self.auto = QCheckBox(tr("Automatic"))
        self.auto.setChecked(bool(s.photo_trace_auto))
        self.auto.setToolTip(tr("Take the level from the photo itself: the split between light "
                                "and dark that divides the paper from the tools"))
        self.auto.toggled.connect(self._automatic)
        self.level = QSlider(Qt.Horizontal)
        self.level.setRange(1, 254)
        self.level.setValue(max(1, min(254, int(round(float(s.photo_trace_level) * 255.0)))))
        self.level.setToolTip(tr("How dark a pixel has to be to be a tool"))
        self.level.valueChanged.connect(self._changed)
        self.level.sliderReleased.connect(self._changed)
        level_row.addWidget(self.auto)
        level_row.addWidget(self.level, 1)
        fields.addRow(tr("Level"), level_row)

        def spin(lo, hi, value, step, decimals, suffix):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(decimals)
            sp.setSingleStep(step)
            sp.setSuffix(suffix)
            sp.setValue(float(value))
            sp.setMaximumWidth(150)
            sp.valueChanged.connect(self._changed)
            sp.editingFinished.connect(self._changed)
            return sp

        self.clearance = spin(0.0, 5.0, s.photo_trace_clearance, 0.1, 1, " mm")
        self.clearance.setToolTip(tr("The room every tool gets all around, so that it drops "
                                     "into its pocket and comes out again"))
        fields.addRow(tr("Clearance"), self.clearance)
        self.simplify = spin(0.1, 2.0, s.photo_trace_simplify, 0.1, 1, " mm")
        self.simplify.setToolTip(tr("How far an outline may stray from the tool it traces: a "
                                    "smaller number keeps more of its curve"))
        fields.addRow(tr("Simplify"), self.simplify)
        self.min_area = spin(0.0, 10000.0, s.photo_trace_min_area, 10.0, 0, " mm²")
        self.min_area.setToolTip(tr("The smallest tool that is traced: a speck of dirt on the "
                                    "paper is no tool"))
        fields.addRow(tr("Smallest tool"), self.min_area)
        lay.addLayout(fields)

        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setTextFormat(Qt.PlainText)
        lay.addWidget(self.note)
        self.howto = QLabel(tr("Select them and use Draw > Parts > Storage > Tool Insert… with "
                               "source: Selected shapes on the worksheet"))
        self.howto.setWordWrap(True)
        self.howto.setTextFormat(Qt.PlainText)
        self.howto.setStyleSheet("color: %s" % theme.color("muted"))
        lay.addWidget(self.howto)

        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, self)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        lay.addWidget(self.buttons)

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(80)
        self._timer.timeout.connect(self._trace)
        self.view.cornersMoved.connect(self._changed)
        if corners is not None:
            self.view.set_corners(corners)
        self._automatic(self.auto.isChecked())
        self._trace()

    # -- what the user chose -----------------------------------------------
    def options(self) -> dict:
        """What the dialog gives back: the outlines and the choices they were made with."""
        return {"loops": list(self.loops), "paper": str(self.paper.currentData()),
                "level": None if self.auto.isChecked() else self.level.value() / 255.0,
                "clearance": float(self.clearance.value()),
                "simplify": float(self.simplify.value()),
                "min_area": float(self.min_area.value())}

    def _automatic(self, automatic: bool):
        self.level.setEnabled(not automatic)
        self._changed()

    def _changed(self, *_args):
        self._timer.start()

    def _trace(self):
        """Trace again and show it; a photo without a paper in it says so instead."""
        try:
            self.rect = photo_trace.rectify(self.gray, self.view.corners,
                                            self.paper.currentData(), photo_trace.PPM)
            self.loops = photo_trace.trace(self.rect, photo_trace.PPM,
                                           level=None if self.auto.isChecked()
                                           else self.level.value() / 255.0,
                                           min_area=self.min_area.value(),
                                           simplify=self.simplify.value(),
                                           clearance=self.clearance.value())
        except ValueError as exc:
            self.rect = None
            self.loops = []
            self.note.setText(str(exc))
        else:
            n = len(photo_trace.tools_of(self.loops))     # a ring with its hole is one tool
            self.note.setText(trn("{n} tool traced from the photo",
                                  "{n} tools traced from the photo", n).format(n=n))
        ok = bool(self.loops)
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(ok)
        self.preview.set_result(self.rect, self.loops, self.paper.currentData())

    def accept(self):
        if self.loops:
            super().accept()