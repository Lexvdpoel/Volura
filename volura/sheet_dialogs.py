"""The dialogs of the 2D worksheet: the exports, the sheet and the cut generators.

The vector export of the 3D model and the export for laser and mill, the size of the
sheet, the auto arrange, and the dialogs of the Laser and Mill menu: the box with finger
joints, the living hinge, the vent pattern, the fit test, the material test, the jigsaw
puzzle, the topographic map, names from a list, the Christmas ornament, the kumiko pattern,
holding tabs, splitting into tiles, the stencil, the edge-lit sign, round and dogbone
corners and the job estimate. `volura/app.py` builds the actions that open them.
"""
from __future__ import annotations

import math
import os
import random

import numpy as np
from PySide6.QtCore import QLocale, QPointF, QRectF, QSize, Qt
from PySide6.QtGui import (QBrush, QColor, QFont, QImage, QPainter, QPainterPath, QPen,
                           QPolygonF, QStandardItem, QStandardItemModel)
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog,
                               QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFontComboBox,
                               QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QHeaderView,
                               QLabel, QLineEdit, QListWidget, QListWidgetItem, QPlainTextEdit,
                               QPushButton, QRadioButton, QSizePolicy, QSpinBox, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

from . import (abacus, advent, automaton, bat_box, birdhouse, bird_feeder, bookend, boxgen, calendar_discs,
               cabinet, celtic, chess_pieces,
               clock_face, dice_tower,
               doll_furniture, edge_lit, egg_crate, flatpack, fold_box, fonts,
               game_board, inlay, insect_hotel, jigsaw,
               key_rack, kumiko, lantern, layered_sign, material_test, marble_run, maze,
               mobile, name_list,
               name_train, napkin_holder, nesting,
               ops,
               ornament, pen_plot, picture_frame, pinhole_camera, periscope, polygon_box,
               print_cut,
               puzzles, ring_bowl, rotary,
               shadow_box, slice_stack,
               sliceform, spice_rack, spiro, sundial,
               stamp,
               stencil, theme, tiling, tissue_box, topo_map, toy_car, trebuchet, truss_bridge,
               vector_export,
               wine_rack, xylophone)
from .i18n import tr, trn
from .panels import note, swatch
from .settings import qsettings
from .tools import format_length, parse_length
from .vector2d import MILL_OPS, OP_LABELS, layer_param


def fmt_time(seconds) -> str:
    """A duration as m:ss, and as h:mm:ss from an hour onwards; a dash when there is no estimate."""
    if seconds is None:
        return "—"
    h, rest = divmod(int(round(float(seconds))), 3600)
    m, s = divmod(rest, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


class VectorPreview(QWidget):
    """A small preview of a 2D drawing (millimetres, Y up) for the export dialog."""

    MARGIN = 8

    def __init__(self, parent=None):
        super().__init__(parent)
        self.drawing = None
        self.setMinimumSize(220, 170)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_drawing(self, drawing):
        self.drawing = drawing
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#ffffff"))
        box = self.rect().adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        p.setPen(QPen(QColor("#c8c8c8")))
        p.drawRect(box)
        bounds = self.drawing.bounds() if self.drawing is not None else None
        if bounds is None or box.width() <= 0 or box.height() <= 0:
            p.setPen(QColor("#808080"))
            p.drawText(box, Qt.AlignCenter, tr("no outlines"))
            return
        w = max(bounds[2] - bounds[0], 1e-6)
        h = max(bounds[3] - bounds[1], 1e-6)
        scale = min(box.width() / w, box.height() / h)
        ox = box.x() + 0.5 * (box.width() - w * scale)
        oy = box.y() + 0.5 * (box.height() - h * scale)

        def point(xy):
            return QPointF(ox + (float(xy[0]) - bounds[0]) * scale,
                           box.bottom() - (float(xy[1]) - bounds[1]) * scale)

        for path in self.drawing.paths:
            if len(path.pts) < 2:
                continue
            layer = self.drawing.layers.get(path.layer)
            pen = QPen(QColor((layer.color if layer else "") or "#000000"))
            pen.setWidthF(1.2)
            p.setPen(pen)
            if len(path.pts) == 2 and not path.closed:
                p.drawLine(point(path.pts[0]), point(path.pts[1]))
                continue
            line = QPainterPath(point(path.pts[0]))
            for xy in path.pts[1:]:
                line.lineTo(point(xy))
            if path.closed:
                line.closeSubpath()
            p.drawPath(line)


class VectorExportDialog(QDialog):
    """The 'Export 2D Vector' dialog: what to export and a small preview.

    The choices: the selected faces (only when there are faces), the top view or a
    section at height Z -- of the selection or of everything. The height is a number
    with a unit as in the Measurements box (12 or 0.5 in) and starts halfway up the
    model. The preview shows what will be written.
    """

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.setWindowTitle(tr("Export 2D Vector"))
        form = QFormLayout(self)
        faces = [i for i in win.doc.selection if i[0] == "f"]

        self.b_faces = QRadioButton(tr("Selected faces ({n})").format(n=len(faces)))
        self.b_faces.setEnabled(bool(faces))
        self.b_faces.setToolTip(tr("Every face at true size, in its own plane"))
        self.b_top = QRadioButton(tr("Top view (the outline from above)"))
        self.b_section = QRadioButton(tr("Section at height Z"))
        (self.b_faces if faces else self.b_top).setChecked(True)
        box = QGroupBox(tr("What to export"))
        col = QVBoxLayout(box)
        for b in (self.b_faces, self.b_top, self.b_section):
            col.addWidget(b)

        self.z_edit = QLineEdit(format_length(vector_export.section_z_default(win.doc)))
        self.z_edit.setToolTip(tr("Height of the section, for example 12 or 0.5 in"))
        self.z_edit.setFixedWidth(90)

        self.only = QCheckBox(tr("Selection only"))
        self.only.setToolTip(tr("Only the selected groups; otherwise the whole model"))

        self.preview = VectorPreview()

        form.addRow(box)
        form.addRow(tr("Height Z"), self.z_edit)
        form.addRow("", self.only)
        form.addRow(tr("Preview"), self.preview)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        form.addRow(bb)

        for b in (self.b_faces, self.b_top, self.b_section):
            b.toggled.connect(self.refresh)
        self.only.toggled.connect(self.refresh)
        self.z_edit.textEdited.connect(self.refresh)
        self.refresh()

    def options(self):
        """The choices as a dict: source, selection only and the height of the section."""
        source = ("faces" if self.b_faces.isChecked()
                  else "section" if self.b_section.isChecked() else "top")
        try:
            z = parse_length(self.z_edit.text())
        except ValueError:
            z = vector_export.section_z_default(self.win.doc)
        return {"source": source, "only_selected": self.only.isChecked(), "z": z}

    def refresh(self, *_):
        faces = self.b_faces.isChecked()
        self.z_edit.setEnabled(self.b_section.isChecked())
        self.only.setEnabled(not faces and bool(self.win.doc.selected_groups()))
        try:
            parse_length(self.z_edit.text())
            self.z_edit.setStyleSheet("")
        except ValueError:
            self.z_edit.setStyleSheet(f"border: 1px solid {theme.color('invalid')};")
        self.preview.set_drawing(self.win.vector_export_drawing(self.options()))


#: what the worksheet can be written as, and the file filter of each of those kinds
SHEET_EXPORT_KINDS = ("svg", "dxf", "gcode", "mill", "vinyl", "pen")
EXPORT_FILTERS = {"svg": "SVG (*.svg)", "dxf": "DXF (*.dxf)",
                  "gcode": "G-code (*.gcode *.nc *.gc)",
                  "mill": "G-code for a mill (*.nc *.gcode *.gc)",
                  "vinyl": "HPGL for a vinyl cutter (*.plt *.hpgl)",
                  "pen": "Pen plotter (*.plt *.gcode)"}
#: the extension every kind is written with: a mill usually wants .nc, a pen plotter the
#: one of its format (see `pen_export_ext`)
EXPORT_EXT = {"svg": "svg", "dxf": "dxf", "gcode": "gcode", "mill": "nc", "vinyl": "plt",
              "pen": "plt"}
#: the S word maximum and M4 of the G-code export: keys of the machine, not of the drawing
GCODE_S_MAX_KEY = "gcode_s_max"
GCODE_DYNAMIC_KEY = "gcode_dynamic"
GCODE_S_MAX_DEFAULT = 1000         # $30 of a modern 32-bit board, 255 on an old 8-bit one
#: the rotary attachment of the G-code export, remembered like the power: the next cup is
#: often the same size, and the roller and the chuck stay where they are wired
ROTARY_ON_KEY = "rotary_on"
ROTARY_KIND_KEY = "rotary_kind"
ROTARY_AXIS_KEY = "rotary_axis"
ROTARY_MM_KEY = "rotary_mm_per_rotation"
ROTARY_ROLLER_D_KEY = "rotary_roller_diameter"
ROTARY_OBJECT_D_KEY = "rotary_object_diameter"
#: what the fields of the rotary allow, mm
ROTARY_MM_RANGE = (1.0, 400.0)     # the Y travel of one turn of the Y motor
ROTARY_ROLLER_RANGE = (5.0, 100.0)  # the rollers of a roller rotary
ROTARY_OBJECT_RANGE = (10.0, 300.0)  # a cup, a bottle, a glass
#: the drag-knife choices of the vinyl export: keys of the machine, not of the drawing
VINYL_OFFSET_KEY = "vinyl_offset"
VINYL_SWIVEL_KEY = "vinyl_swivel_angle"
VINYL_OVERCUT_KEY = "vinyl_overcut"
VINYL_WEED_BOX_KEY = "vinyl_weed_box"
VINYL_WEED_MARGIN_KEY = "vinyl_weed_margin"
VINYL_WEED_LINES_KEY = "vinyl_weed_lines"
VINYL_MIRROR_KEY = "vinyl_mirror"
#: the choices of the pen plotter export, remembered like those of the vinyl cutter
PEN_FORMAT_KEY = "pen_format"
PEN_UP_KEY = "pen_up"
PEN_DOWN_KEY = "pen_down"
PEN_FEED_KEY = "pen_feed"
PEN_DWELL_KEY = "pen_dwell"
PEN_HATCH_KEY = "pen_hatch"
PEN_SPACING_KEY = "pen_spacing"
PEN_ANGLE_KEY = "pen_angle"


def sheet_export_kind(kind) -> str:
    """The kind of a worksheet export: "svg", "dxf", "gcode", "mill", "vinyl" or "pen"; else SVG."""
    kind = str(kind).lower()
    return kind if kind in SHEET_EXPORT_KINDS else "svg"


def pen_export_ext(fmt) -> str:
    """The extension of a pen plotter export: HPGL is .plt, G-code .gcode."""
    return "gcode" if str(fmt).lower() == "gcode" else "plt"


def gcode_export_defaults() -> dict:
    """The S maximum and M4 choice of the last G-code export, as the dialog starts them."""
    q = qsettings()
    try:
        s_max = int(q.value(GCODE_S_MAX_KEY, GCODE_S_MAX_DEFAULT))
    except (TypeError, ValueError):
        s_max = GCODE_S_MAX_DEFAULT
    return {"s_max": min(100000, max(1, s_max)),
            "dynamic": q.value(GCODE_DYNAMIC_KEY, True) in (True, "true", "1", 1)}


def _remembered(key, low, high, default):
    """A millimetres field of the settings: a number within its range, else the default."""
    q = qsettings()
    try:
        value = float(q.value(key, default))
    except (TypeError, ValueError):
        return float(default)
    return min(float(high), max(float(low), value))


def _remembered_choice(key, choices, default):
    """A choice of the settings that only allows the words it knows."""
    value = str(qsettings().value(key, default))
    for choice in choices:
        if value.lower() == str(choice).lower():
            return choice
    return default


def rotary_defaults() -> dict:
    """The rotary of the last G-code export, as the dialog starts it: off until it is asked."""
    return {"on": qsettings().value(ROTARY_ON_KEY, False) in (True, "true", "1", 1),
            "kind": _remembered_choice(ROTARY_KIND_KEY, rotary.KINDS, "roller"),
            "axis": _remembered_choice(ROTARY_AXIS_KEY, rotary.AXES, "Y"),
            "mm_per_rotation": _remembered(ROTARY_MM_KEY, *ROTARY_MM_RANGE,
                                           rotary.DEFAULT_MM_PER_ROTATION),
            "roller_d": _remembered(ROTARY_ROLLER_D_KEY, *ROTARY_ROLLER_RANGE,
                                    rotary.DEFAULT_ROLLER_D),
            "object_d": _remembered(ROTARY_OBJECT_D_KEY, *ROTARY_OBJECT_RANGE,
                                    rotary.DEFAULT_OBJECT_D)}

def vinyl_export_defaults() -> dict:
    """The drag-knife choices of the last vinyl export, as the dialog starts them."""
    q = qsettings()

    def number(key, default, low, high):
        try:
            return min(high, max(low, float(q.value(key, default))))
        except (TypeError, ValueError):
            return default

    return {"offset": number(VINYL_OFFSET_KEY, 0.25, 0.0, 2.0),
            "swivel_angle": number(VINYL_SWIVEL_KEY, 30.0, 5.0, 90.0),
            "overcut": number(VINYL_OVERCUT_KEY, 1.0, 0.0, 5.0),
            "weed_box": q.value(VINYL_WEED_BOX_KEY, False) in (True, "true", "1", 1),
            "weed_margin": number(VINYL_WEED_MARGIN_KEY, 3.0, 0.0, 20.0),
            "weed_lines": q.value(VINYL_WEED_LINES_KEY, False) in (True, "true", "1", 1),
            "mirror": q.value(VINYL_MIRROR_KEY, False) in (True, "true", "1", 1)}


def pen_export_defaults() -> dict:
    """The pen plotter choices of the last export, as the dialog starts them."""
    q = qsettings()
    return {"format": _remembered_choice(PEN_FORMAT_KEY, ("hpgl", "gcode"), "hpgl"),
            "up": str(q.value(PEN_UP_KEY, pen_plot.PEN_UP)),
            "down": str(q.value(PEN_DOWN_KEY, pen_plot.PEN_DOWN)),
            "feed": _remembered(PEN_FEED_KEY, 1.0, 100000.0, pen_plot.FEED),
            "dwell": _remembered(PEN_DWELL_KEY, 0.0, 10.0, pen_plot.DWELL),
            "hatch": q.value(PEN_HATCH_KEY, False) in (True, "true", "1", 1),
            "spacing": _remembered(PEN_SPACING_KEY, pen_plot.MIN_SPACING, pen_plot.MAX_SPACING,
                                   1.0),
            "angle": _remembered(PEN_ANGLE_KEY, 0.0, 180.0, 45.0)}


class SheetExportDialog(QDialog):
    """The "Export for Laser/Mill" dialog: which layers may go and which compensation.

    By default the visible layers that mean something to the machine go along (except
    "None", which is for information only). The kerf/cutter compensation is on as soon
    as a mill layer goes along — a cutter has its own diameter — and off for laser,
    because laser software often does that compensation itself. With "a separate file
    per layer" every layer gets its own file, as some cutting software likes. The
    preview shows what will be written.

    For G-code the dialog also asks what the machine understands of the power: the
    highest S word (`$30`) and whether the beam follows the feed (M4) or burns at a fixed
    power (M3). Both come back next time, since they belong to the machine and not to the
    drawing. The same goes for the rotary: a roller or a chuck on the Y axis or on an A
    axis, with the diameters of the rollers and of the object, and the worksheet stays
    flat - its Y is the surface of the object, unrolled (`volura/rotary.py`).

    For a vinyl cutter it asks about the drag knife instead: the blade offset, the swivel
    angle, the overcut, the weed box and the weeding lines, and whether the job is cut
    mirrored for heat-transfer vinyl. Those come back next time too.

    For a pen plotter it asks what the machine draws with: HPGL with a pen per layer or G-code
    with a servo pen lift, the words that lift and press that pen, the feed and the dwell, and
    whether the closed shapes are hatched. The layers that draw get their pen in the order of
    the list, and the dialog says how much the pen draws and how far it travels.
    """

    def __init__(self, win, kind="svg"):
        super().__init__(win)
        self.win = win
        self.kind = sheet_export_kind(kind)
        self._busy = False
        self.setWindowTitle(tr("Export for Laser/Mill"))
        self.resize(430, 520)
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel(tr("Layers that go to the machine:")))
        self.list = QListWidget()
        self.list.setIconSize(QSize(16, 16))
        lay.addWidget(self.list, 1)
        self.compensate = QCheckBox(tr("Apply kerf/cutter compensation"))
        self.compensate.setToolTip(tr("Move outlines sideways by half the kerf or the cutter "
                                      "radius, so the workpiece gets the drawn size"))
        self.per_layer = QCheckBox(tr("A separate file per layer"))
        self.per_layer.setToolTip(tr("Every layer gets its own file: name_layername.{ext}")
                                  .format(ext=EXPORT_EXT[self.kind]))
        self.per_sheet = QCheckBox(tr("A separate file per sheet"))
        self.per_sheet.setToolTip(tr("Every sheet becomes its own file with that sheet as the page "
                                     "and its origin as the zero point: name_sheet1.svg ..."))
        lay.addWidget(self.compensate)
        lay.addWidget(self.per_layer)
        lay.addWidget(self.per_sheet)
        self.s_max = self.dynamic = self.rotary = None
        self.vinyl_offset = self.vinyl_swivel = self.vinyl_overcut = None
        self.vinyl_weed = self.vinyl_weed_margin = None
        self.vinyl_weed_lines = self.vinyl_mirror = None
        self.pen_format = self.pen_up = self.pen_down = None
        self.pen_feed = self.pen_dwell = self.pen_hatch = None
        self.pen_spacing = self.pen_angle = self.pen_info = None
        if self.kind == "gcode":
            power = QHBoxLayout()
            power.addWidget(QLabel(tr("Max power (S)")))
            self.s_max = QSpinBox()
            self.s_max.setRange(1, 100000)
            self.s_max.setToolTip(tr("The highest S word the controller understands ($30)"))
            self.dynamic = QCheckBox(tr("Dynamic power (M4)"))
            self.dynamic.setToolTip(tr("The beam gives way where the head slows down in a "
                                       "corner, so it burns less there"))
            defaults = gcode_export_defaults()
            self.s_max.setValue(int(defaults["s_max"]))
            self.dynamic.setChecked(bool(defaults["dynamic"]))
            power.addWidget(self.s_max)
            power.addStretch(1)
            lay.addLayout(power)
            lay.addWidget(self.dynamic)
            self.rotary = self._rotary_box()
            lay.addWidget(self.rotary)
        if self.kind == "vinyl":
            defaults = vinyl_export_defaults()
            knife = QFormLayout()
            knife.setLabelAlignment(Qt.AlignRight)
            self.vinyl_offset = QDoubleSpinBox()
            self.vinyl_offset.setRange(0.0, 2.0)
            self.vinyl_offset.setSingleStep(0.05)
            self.vinyl_offset.setDecimals(2)
            self.vinyl_offset.setSuffix(" mm")
            self.vinyl_offset.setToolTip(tr("How far the tip of the blade trails behind the "
                                            "holder; 0.25 or 0.5 mm on most cutters"))
            self.vinyl_offset.setValue(defaults["offset"])
            knife.addRow(tr("Blade offset"), self.vinyl_offset)
            self.vinyl_swivel = QSpinBox()
            self.vinyl_swivel.setRange(5, 90)
            self.vinyl_swivel.setSuffix(" °")
            self.vinyl_swivel.setToolTip(tr("At a sharper corner the holder swivels around the "
                                            "corner instead of cutting through it"))
            self.vinyl_swivel.setValue(int(defaults["swivel_angle"]))
            knife.addRow(tr("Swivel angle"), self.vinyl_swivel)
            self.vinyl_overcut = QDoubleSpinBox()
            self.vinyl_overcut.setRange(0.0, 5.0)
            self.vinyl_overcut.setSingleStep(0.1)
            self.vinyl_overcut.setDecimals(2)
            self.vinyl_overcut.setSuffix(" mm")
            self.vinyl_overcut.setToolTip(tr("How far a closed shape is cut past its start, so "
                                             "the seam is cut through"))
            self.vinyl_overcut.setValue(defaults["overcut"])
            knife.addRow(tr("Overcut"), self.vinyl_overcut)
            self.vinyl_weed = QCheckBox(tr("Weed box"))
            self.vinyl_weed.setToolTip(tr("A rectangle around everything, cut last, so the "
                                          "pieces stay held in the sheet"))
            self.vinyl_weed_margin = QDoubleSpinBox()
            self.vinyl_weed_margin.setRange(0.0, 20.0)
            self.vinyl_weed_margin.setSingleStep(0.5)
            self.vinyl_weed_margin.setDecimals(2)
            self.vinyl_weed_margin.setSuffix(" mm")
            self.vinyl_weed_margin.setToolTip(tr("The distance of the weed box from the shapes"))
            self.vinyl_weed_margin.setValue(defaults["weed_margin"])
            self.vinyl_weed.toggled.connect(self.vinyl_weed_margin.setEnabled)
            self.vinyl_weed.setChecked(bool(defaults["weed_box"]))
            self.vinyl_weed_margin.setEnabled(self.vinyl_weed.isChecked())
            weed = QHBoxLayout()
            weed.addWidget(self.vinyl_weed)
            weed.addWidget(self.vinyl_weed_margin)
            weed.addStretch(1)
            knife.addRow("", weed)
            self.vinyl_weed_lines = QCheckBox(tr("Weeding lines"))
            self.vinyl_weed_lines.setToolTip(tr("Vertical lines in the gaps between the shapes, "
                                                "to peel the waste away"))
            self.vinyl_weed_lines.setChecked(bool(defaults["weed_lines"]))
            knife.addRow("", self.vinyl_weed_lines)
            self.vinyl_mirror = QCheckBox(tr("Mirror"))
            self.vinyl_mirror.setToolTip(tr("For heat transfer vinyl, which is cut mirrored"))
            self.vinyl_mirror.setChecked(bool(defaults["mirror"]))
            knife.addRow("", self.vinyl_mirror)
            lay.addLayout(knife)
        if self.kind == "pen":
            defaults = pen_export_defaults()
            pen = QFormLayout()
            pen.setLabelAlignment(Qt.AlignRight)
            self.pen_format = QComboBox()
            self.pen_format.addItem(tr("HPGL"), "hpgl")
            self.pen_format.addItem(tr("G-code"), "gcode")
            self.pen_format.setToolTip(tr("HPGL for a classic plotter with eight pens, G-code "
                                          "for a pen on a servo"))
            self.pen_format.setCurrentIndex([self.pen_format.itemData(i)
                                             for i in range(self.pen_format.count())]
                                            .index(defaults["format"]))
            self.pen_format.currentIndexChanged.connect(self._pen_changed)
            pen.addRow(tr("Format"), self.pen_format)
            self.pen_up = QLineEdit(defaults["up"])
            self.pen_up.setToolTip(tr("The word that lifts the pen, before every rapid move"))
            pen.addRow(tr("Pen up"), self.pen_up)
            self.pen_down = QLineEdit(defaults["down"])
            self.pen_down.setToolTip(tr("The word that puts the pen down, before every draw"))
            pen.addRow(tr("Pen down"), self.pen_down)
            self.pen_feed = QDoubleSpinBox()
            self.pen_feed.setRange(1.0, 100000.0)
            self.pen_feed.setSuffix(" mm/min")
            self.pen_feed.setToolTip(tr("How fast the pen draws"))
            self.pen_feed.setValue(defaults["feed"])
            pen.addRow(tr("Drawing speed"), self.pen_feed)
            self.pen_dwell = QDoubleSpinBox()
            self.pen_dwell.setRange(0.0, 10.0)
            self.pen_dwell.setSingleStep(0.05)
            self.pen_dwell.setDecimals(2)
            self.pen_dwell.setSuffix(" s")
            self.pen_dwell.setToolTip(tr("How long the pen waits after it is down, so the ink "
                                         "reaches the paper"))
            self.pen_dwell.setValue(defaults["dwell"])
            pen.addRow(tr("Dwell"), self.pen_dwell)
            lay.addLayout(pen)
            self.pen_hatch = QCheckBox(tr("Hatch filled shapes"))
            self.pen_hatch.setToolTip(tr("Fill the closed shapes with parallel pen strokes; a "
                                         "hole of a shape stays empty"))
            self.pen_spacing = QDoubleSpinBox()
            self.pen_spacing.setRange(pen_plot.MIN_SPACING, pen_plot.MAX_SPACING)
            self.pen_spacing.setSingleStep(0.1)
            self.pen_spacing.setDecimals(2)
            self.pen_spacing.setSuffix(" mm")
            self.pen_spacing.setToolTip(tr("The distance between the hatch lines"))
            self.pen_spacing.setValue(defaults["spacing"])
            self.pen_angle = QSpinBox()
            self.pen_angle.setRange(0, 180)
            self.pen_angle.setSuffix(" °")
            self.pen_angle.setToolTip(tr("The direction of the hatch lines over X"))
            self.pen_angle.setValue(int(defaults["angle"]))
            self.pen_hatch.toggled.connect(self.pen_spacing.setEnabled)
            self.pen_hatch.toggled.connect(self.pen_angle.setEnabled)
            self.pen_hatch.setChecked(bool(defaults["hatch"]))
            self.pen_spacing.setEnabled(self.pen_hatch.isChecked())
            self.pen_angle.setEnabled(self.pen_hatch.isChecked())
            hatch_row = QHBoxLayout()
            hatch_row.addWidget(self.pen_hatch)
            hatch_row.addWidget(self.pen_spacing)
            hatch_row.addWidget(self.pen_angle)
            hatch_row.addStretch(1)
            lay.addLayout(hatch_row)
            self.pen_info = QLabel("")
            self.pen_info.setWordWrap(True)
            lay.addWidget(self.pen_info)
        self.warning = QLabel("")
        self.warning.setWordWrap(True)
        self.warning.setStyleSheet(f"color: {theme.color('invalid')};")
        lay.addWidget(self.warning)
        self.preview = VectorPreview()
        lay.addWidget(QLabel(tr("Preview of what is exported:")))
        lay.addWidget(self.preview, 1)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

        sheet = win.doc.sheet
        default = win.default_sheet_export_options()
        self._busy = True
        for name, layer in sheet.layers.items():
            it = QListWidgetItem(swatch(layer.color or "#000000", 16),
                                 f"{name}   —   {OP_LABELS.get(layer.op, layer.op)}")
            it.setData(Qt.UserRole, name)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if name in default["layers"] else Qt.Unchecked)
            if layer.op == "none":
                it.setToolTip(tr("This layer is for information only and normally does not go along"))
            self.list.addItem(it)
        self._busy = False
        self.compensate.setChecked(bool(default["compensate"]))
        self.per_layer.setChecked(bool(default["per_layer"]))
        self.per_sheet.setChecked(bool(default.get("per_sheet", False)))
        self.list.itemChanged.connect(self.refresh)
        self.compensate.toggled.connect(self.refresh)
        self.refresh()

    def _rotary_box(self) -> QGroupBox:
        """The rotary group of the G-code export: off until it is checked, and it remembers."""
        box = QGroupBox(tr("Rotary"))
        box.setCheckable(True)
        box.setToolTip(tr("The object turns on a roller or a chuck; the worksheet stays flat "
                          "and its Y is the surface of the object"))
        outer = QVBoxLayout(box)
        form = QFormLayout()
        outer.addLayout(form)
        remembered = rotary_defaults()
        self.rotary_kind = QComboBox()
        self.rotary_kind.addItem(tr("Roller"), "roller")
        self.rotary_kind.addItem(tr("Chuck"), "chuck")
        self.rotary_kind.setToolTip(tr("The object lies on two driven rollers, or it is clamped "
                                       "in a chuck and turned with it"))
        self.rotary_axis = QComboBox()
        self.rotary_axis.addItem(tr("Y axis"), "Y")
        self.rotary_axis.addItem(tr("A axis"), "A")
        self.rotary_axis.setToolTip(tr("The rotary takes the place of the Y motor, or it drives "
                                       "an A axis of the controller"))
        self.rotary_mm = QDoubleSpinBox()
        self.rotary_mm.setRange(*ROTARY_MM_RANGE)
        self.rotary_mm.setSuffix(" mm")
        self.rotary_mm.setToolTip(tr("What the Y axis travels per turn of the Y motor as it is "
                                     "configured, with the gear ratio of the rotary folded in: "
                                     "40 mm for a 20-tooth GT2 pulley"))
        self.rotary_roller = QDoubleSpinBox()
        self.rotary_roller.setRange(*ROTARY_ROLLER_RANGE)
        self.rotary_roller.setSuffix(" mm")
        self.rotary_roller.setToolTip(tr("The diameter of the rollers the object lies on"))
        self.rotary_object = QDoubleSpinBox()
        self.rotary_object.setRange(*ROTARY_OBJECT_RANGE)
        self.rotary_object.setSuffix(" mm")
        self.rotary_object.setToolTip(tr("The diameter of the object at the place it is engraved"))
        self.rotary_info = note("")
        for widget, key in ((self.rotary_kind, "kind"), (self.rotary_axis, "axis")):
            widget.setCurrentIndex([widget.itemData(i) for i in range(widget.count())]
                                   .index(remembered[key]))
            widget.currentIndexChanged.connect(self._rotary_changed)
        self.rotary_mm.setValue(float(remembered["mm_per_rotation"]))
        self.rotary_roller.setValue(float(remembered["roller_d"]))
        self.rotary_object.setValue(float(remembered["object_d"]))
        form.addRow(tr("Kind"), self.rotary_kind)
        form.addRow(tr("Drives"), self.rotary_axis)
        form.addRow(tr("mm per rotation"), self.rotary_mm)
        form.addRow(tr("Roller diameter"), self.rotary_roller)
        form.addRow(tr("Object diameter"), self.rotary_object)
        # under the form, not in a row of it: a wrapped label in a QFormLayout loses its
        # last line when the warnings grow
        outer.addWidget(self.rotary_info)
        for widget in (self.rotary_mm, self.rotary_roller, self.rotary_object):
            widget.valueChanged.connect(self._rotary_changed)
        box.toggled.connect(self._rotary_changed)
        box.setChecked(bool(remembered["on"]))   # a checkable group starts checked
        self.rotary = box
        self._rotary_changed()
        return box

    def _rotary_changed(self, *_):
        """What the rotary fields need of each other, and what the drawing says of it."""
        if self.rotary is None:
            return
        on = self.rotary.isChecked()
        self.rotary_mm.setEnabled(on and self.rotary_axis.currentData() == "Y")
        self.rotary_roller.setEnabled(on and self.rotary_kind.currentData() == "roller")
        self.rotary_object.setEnabled(on)
        self.rotary_info.setEnabled(on)
        self.rotary_info.setText(self._rotary_text() if on else "")

    def rotary_setup(self) -> dict | None:
        """The rotary of these choices as the fields of one, or None when it is off."""
        if self.kind != "gcode" or self.rotary is None or not self.rotary.isChecked():
            return None
        return {"kind": self.rotary_kind.currentData(), "axis": self.rotary_axis.currentData(),
                "mm_per_rotation": float(self.rotary_mm.value()),
                "roller_d": float(self.rotary_roller.value()),
                "object_d": float(self.rotary_object.value())}

    def _rotary_text(self) -> str:
        """The circumference of the object, the height of the drawing and what is wrong with it."""
        setup = rotary.setup_of({"rotary": self.rotary_setup()})
        preview = getattr(self, "preview", None)     # not built yet while the dialog is built
        bounds = rotary.drawing_bounds(getattr(preview, "drawing", None))
        if bounds is None:
            text = tr("circumference {c} mm").format(c=rotary.mm(setup.circumference()))
        else:
            text = tr("circumference {c} mm; the drawing is {h} mm high").format(
                c=rotary.mm(setup.circumference()), h=rotary.mm(bounds[3] - bounds[1]))
        warnings = rotary.check(bounds, setup)
        return text if not warnings else text + "\n" + "\n".join(warnings)

    def _checked(self) -> list:
        """The names of the layers that are checked in the list, in the order of the list."""
        return [str(self.list.item(i).data(Qt.UserRole)) for i in range(self.list.count())
                if self.list.item(i).checkState() == Qt.Checked]

    def _pen_changed(self, *_):
        """The fields the format needs, and what the pen will draw and how far it travels."""
        if self.pen_format is None:
            return
        gcode = self.pen_format.currentData() == "gcode"
        for widget in (self.pen_up, self.pen_down, self.pen_feed, self.pen_dwell):
            widget.setEnabled(gcode)
        self.per_layer.setToolTip(tr("Every layer gets its own file: name_layername.{ext}")
                                  .format(ext=pen_export_ext(self.pen_format.currentData())))
        if self.pen_info is not None:
            self.pen_info.setText(self._pen_text())

    def _pen_text(self) -> str:
        """The pen of every chosen layer that draws and how much the pen draws and travels."""
        drawing = self.preview.drawing
        paths = list(getattr(drawing, "paths", None) or ())
        names = [n for n in self._checked()
                 if any(p.layer == n and len(np.asarray(p.pts, dtype=float)) >= 2 for p in paths)]
        parts = []
        if self.pen_format is not None and self.pen_format.currentData() == "hpgl":
            parts.append(", ".join(tr("Pen {n}: {layer}").format(n=n, layer=name)
                                   for n, name in enumerate(names, start=1)))
        hatch = names if self.pen_hatch.isChecked() else ()
        try:
            draw, travel = pen_plot.job_lengths(drawing, names, hatch,
                                                float(self.pen_spacing.value()),
                                                float(self.pen_angle.value()))
        except Exception:                       # the numbers must never break a dialog
            draw = travel = 0.0
        loc = QLocale()
        parts.append(tr("Drawing {d} mm, travel {t} mm").format(
            d=loc.toString(float(draw), "f", 0), t=loc.toString(float(travel), "f", 0)))
        return "\n".join(parts)

    def options(self) -> dict:
        names = self._checked()
        out = {"layers": names, "compensate": self.compensate.isChecked(),
               "per_layer": self.per_layer.isChecked(), "per_sheet": self.per_sheet.isChecked()}
        if self.kind == "gcode":
            out["s_max"] = int(self.s_max.value())
            out["dynamic"] = self.dynamic.isChecked()
            out["rotary"] = self.rotary_setup()
        if self.kind == "vinyl":
            out["offset"] = float(self.vinyl_offset.value())
            out["swivel_angle"] = float(self.vinyl_swivel.value())
            out["overcut"] = float(self.vinyl_overcut.value())
            out["weed_margin"] = (float(self.vinyl_weed_margin.value())
                                  if self.vinyl_weed.isChecked() else None)
            out["weed_lines"] = self.vinyl_weed_lines.isChecked()
            out["mirror"] = self.vinyl_mirror.isChecked()
        if self.kind == "pen":
            out["format"] = str(self.pen_format.currentData())
            out["up"] = self.pen_up.text()
            out["down"] = self.pen_down.text()
            out["feed"] = float(self.pen_feed.value())
            out["dwell"] = float(self.pen_dwell.value())
            out["hatch"] = self.pen_hatch.isChecked()
            out["spacing"] = float(self.pen_spacing.value())
            out["angle"] = float(self.pen_angle.value())
        return out

    def accept(self):
        if self.kind == "gcode":
            q = qsettings()
            q.setValue(GCODE_S_MAX_KEY, int(self.s_max.value()))
            q.setValue(GCODE_DYNAMIC_KEY, bool(self.dynamic.isChecked()))
            q.setValue(ROTARY_ON_KEY, bool(self.rotary.isChecked()))
            q.setValue(ROTARY_KIND_KEY, str(self.rotary_kind.currentData()))
            q.setValue(ROTARY_AXIS_KEY, str(self.rotary_axis.currentData()))
            q.setValue(ROTARY_MM_KEY, float(self.rotary_mm.value()))
            q.setValue(ROTARY_ROLLER_D_KEY, float(self.rotary_roller.value()))
            q.setValue(ROTARY_OBJECT_D_KEY, float(self.rotary_object.value()))
            q.sync()
        if self.kind == "vinyl":
            q = qsettings()
            q.setValue(VINYL_OFFSET_KEY, float(self.vinyl_offset.value()))
            q.setValue(VINYL_SWIVEL_KEY, int(self.vinyl_swivel.value()))
            q.setValue(VINYL_OVERCUT_KEY, float(self.vinyl_overcut.value()))
            q.setValue(VINYL_WEED_BOX_KEY, bool(self.vinyl_weed.isChecked()))
            q.setValue(VINYL_WEED_MARGIN_KEY, float(self.vinyl_weed_margin.value()))
            q.setValue(VINYL_WEED_LINES_KEY, bool(self.vinyl_weed_lines.isChecked()))
            q.setValue(VINYL_MIRROR_KEY, bool(self.vinyl_mirror.isChecked()))
            q.sync()
        if self.kind == "pen":
            q = qsettings()
            q.setValue(PEN_FORMAT_KEY, str(self.pen_format.currentData()))
            q.setValue(PEN_UP_KEY, self.pen_up.text())
            q.setValue(PEN_DOWN_KEY, self.pen_down.text())
            q.setValue(PEN_FEED_KEY, float(self.pen_feed.value()))
            q.setValue(PEN_DWELL_KEY, float(self.pen_dwell.value()))
            q.setValue(PEN_HATCH_KEY, bool(self.pen_hatch.isChecked()))
            q.setValue(PEN_SPACING_KEY, float(self.pen_spacing.value()))
            q.setValue(PEN_ANGLE_KEY, float(self.pen_angle.value()))
            q.sync()
        super().accept()

    def refresh(self, *_):
        if self._busy:
            return
        try:
            self.preview.set_drawing(self.win.sheet_export_drawing(self.options()))
        except Exception:                       # the preview must never break a dialog
            self.preview.set_drawing(None)
        self._rotary_changed()
        self._pen_changed()
        try:
            n = len(nesting.outside_paths(self.win.doc.sheet))
        except Exception:
            n = 0
        self.warning.setText("" if not n else
                             tr("Note: {n} paths lie outside the sheet or in the margin and go "
                                "to the machine like that.").format(n=n))


class SheetSettingsDialog(QDialog):
    """The "Sheet…" dialog: preset sizes or custom, plus thickness, margin, gap and count."""

    PRESETS = [("A4 — 297 × 210", 297.0, 210.0),
               ("A3 — 420 × 297", 420.0, 297.0),
               ("300 × 200", 300.0, 200.0),
               ("400 × 300", 400.0, 300.0),
               ("600 × 400", 600.0, 400.0),
               (tr("1220 × 610 (half sheet)"), 1220.0, 610.0),
               (tr("2440 × 1220 (full sheet)"), 2440.0, 1220.0),
               (tr("Custom size"), None, None)]

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.setWindowTitle(tr("Sheet"))
        sheet = win.doc.sheet
        lay = QFormLayout(self)
        self.preset = QComboBox()
        for label, *_ in self.PRESETS:
            self.preset.addItem(label)
        self.w = QDoubleSpinBox()
        self.h = QDoubleSpinBox()
        for spin in (self.w, self.h):
            spin.setRange(1.0, 100000.0)
            spin.setDecimals(2)
            spin.setSuffix(" mm")
        self.thickness = QDoubleSpinBox()
        self.thickness.setRange(0.0, 500.0)
        self.thickness.setDecimals(2)
        self.thickness.setSuffix(" mm")
        self.thickness.setToolTip(tr("Thickness of the material (used by the milling paths)"))
        self.margin = QDoubleSpinBox()
        self.margin.setRange(0.0, 1000.0)
        self.margin.setDecimals(2)
        self.margin.setSuffix(" mm")
        self.margin.setToolTip(tr("Distance that stays free along the edge of the sheet"))
        self.gap = QDoubleSpinBox()
        self.gap.setRange(0.0, 1000.0)
        self.gap.setDecimals(2)
        self.gap.setSuffix(" mm")
        self.gap.setToolTip(tr("Minimum distance between two parts"))
        self.count = QSpinBox()
        self.count.setRange(1, 99)
        self.count.setToolTip(tr("Number of sheets side by side on the worksheet"))
        thick_row = QHBoxLayout()
        self.thick_off = QCheckBox(tr("no thickness"))
        self.thick_off.toggled.connect(self.thickness.setDisabled)
        thick_row.addWidget(self.thickness)
        thick_row.addWidget(self.thick_off)
        lay.addRow(tr("Preset"), self.preset)
        lay.addRow(tr("Width"), self.w)
        lay.addRow(tr("Height"), self.h)
        lay.addRow(tr("Material thickness"), thick_row)
        lay.addRow(tr("Margin along the edge"), self.margin)
        lay.addRow(tr("Gap"), self.gap)
        lay.addRow(tr("Number of sheets"), self.count)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)
        self._busy = True
        self.w.setValue(float(sheet.sheet_w or 300.0))
        self.h.setValue(float(sheet.sheet_h or 200.0))
        self.thickness.setValue(float(sheet.sheet_thickness or 0.0))
        self.thick_off.setChecked(sheet.sheet_thickness is None)
        self.thickness.setDisabled(self.thick_off.isChecked())
        self.margin.setValue(float(sheet.sheet_margin))
        self.gap.setValue(float(sheet.sheet_gap))
        self.count.setValue(int(sheet.sheet_count or 1))
        idx = next((i for i, (_l, pw, ph) in enumerate(self.PRESETS)
                    if pw and abs(pw - self.w.value()) < 1e-6 and abs(ph - self.h.value()) < 1e-6),
                   len(self.PRESETS) - 1)
        self.preset.setCurrentIndex(idx)
        self._busy = False
        self.preset.currentIndexChanged.connect(self._pick_preset)

    def _pick_preset(self, index):
        if self._busy:
            return
        _label, pw, ph = self.PRESETS[index]
        if pw is None:
            return
        self._busy = True
        self.w.setValue(pw)
        self.h.setValue(ph)
        self._busy = False

    def values(self) -> dict:
        return {"w": round(self.w.value(), 6), "h": round(self.h.value(), 6),
                "thickness": None if self.thick_off.isChecked() else round(self.thickness.value(), 6),
                "margin": round(self.margin.value(), 6), "gap": round(self.gap.value(), 6),
                "count": int(self.count.value())}


class AutoArrangeDialog(QDialog):
    """The "Auto Arrange" dialog: rotation, gap, margin and new sheets."""

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        sheet = win.doc.sheet
        self.setWindowTitle(tr("Auto Arrange"))
        lay = QFormLayout(self)
        self.rot_all = QRadioButton(tr("0°, 90°, 180° and 270°"))
        self.rot_none = QRadioButton(tr("0° only (do not rotate)"))
        self.rot_all.setChecked(True)
        rot_row = QHBoxLayout()
        rot_row.addWidget(self.rot_all)
        rot_row.addWidget(self.rot_none)
        lay.addRow(tr("Allow rotation"), rot_row)
        self.gap = QDoubleSpinBox()
        self.gap.setRange(0.0, 1000.0)
        self.gap.setDecimals(2)
        self.gap.setSuffix(" mm")
        self.gap.setValue(float(sheet.sheet_gap))
        self.margin = QDoubleSpinBox()
        self.margin.setRange(0.0, 1000.0)
        self.margin.setDecimals(2)
        self.margin.setSuffix(" mm")
        self.margin.setValue(float(sheet.sheet_margin))
        self.add_sheets = QCheckBox(tr("add new sheets if it does not fit"))
        self.add_sheets.setChecked(True)
        lay.addRow(tr("Gap"), self.gap)
        lay.addRow(tr("Margin"), self.margin)
        lay.addRow(tr("Sheets"), self.add_sheets)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)

    def options(self) -> dict:
        return {"rotations": (0, 90, 180, 270) if self.rot_all.isChecked() else (0,),
                "gap": round(self.gap.value(), 6), "margin": round(self.margin.value(), 6),
                "add_sheets": self.add_sheets.isChecked()}


class BoxJointDialog(QDialog):
    """The "Box with Finger Joints…" dialog: sizes, material, fingers, kerf and lid.

    The two buttons at the bottom both do something with the sizes: "On Worksheet" puts
    the cutting outlines on the 2D worksheet and arranges them on the sheet, "Preview in
    3D" puts the panels extruded into the model. The thickness comes from the sheet
    settings and the kerf from the "Cut" layer; the finger width follows the thickness
    (2.5 ×) as long as it was not chosen by the user. The "Pin diameter" is only on with
    the hinged lid, whose hinge turns on a pin of that size; it is remembered.
    """

    SHEET = "sheet"
    MODEL = "model"

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.mode = self.SHEET
        self._sync = False
        self._finger_fixed = False
        self.setWindowTitle(tr("Box with Finger Joints"))
        sheet = win.doc.sheet
        t = float(sheet.sheet_thickness or 0.0) or boxgen.DEFAULT_THICKNESS
        kerf = float(layer_param(sheet.layers.get(sheet.default_layer("cut")), "kerf") or 0.0)
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=0.5):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(2)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.w = spin(1.0, 5000.0, 100.0)
        self.d = spin(1.0, 5000.0, 60.0)
        self.h = spin(1.0, 5000.0, 40.0)
        self.kind = QComboBox()
        self.kind.addItem(tr("inside dimensions (the space inside the box)"), True)
        self.kind.addItem(tr("outside dimensions (the size of the box)"), False)
        self.t = spin(0.1, 100.0, t, 0.1)
        self.t.setToolTip(tr("Thickness of the panel; the fingers are as deep as the thickness"))
        self.finger = spin(0.5, 200.0, boxgen.FINGER_FACTOR * t, 0.1)
        self.finger.setToolTip(tr("Desired finger width; the number of fingers becomes the "
                                  "largest odd number that fits"))
        self.kerf = spin(0.0, 5.0, kerf, 0.05)
        self.kerf.setToolTip(tr("Width of the cut gap: it makes the fingers wider and the "
                                "slots narrower, so the joint fits tightly"))
        self.lid = QComboBox()
        for label, key in ((tr("no lid (open box)"), "none"), (tr("fixed lid"), "closed"),
                           (tr("sliding lid (glued rails)"), "sliding"),
                           (tr("Hinged lid"), "hinged")):
            self.lid.addItem(label, key)
        self.lid.setToolTip(tr("A sliding lid slides in from the front between two glued "
                               "strips on each side: glue the spacer strips on top of the "
                               "walls and the cover strips on the spacers, then slide the "
                               "lid in between them"))
        s = win.settings
        self.pin = spin(0.5, 10.0, float(getattr(s, "box_pin_d", boxgen.HINGE_PIN_D)), 0.05)
        self.pin.setToolTip(tr("a piece of filament, a nail or a dowel"))
        self.labels = QCheckBox(tr("engrave the panel name small in the middle"))
        self.labels.setChecked(True)
        self.info = QLabel()
        self.info.setWordWrap(True)
        lay.addRow(tr("Width"), self.w)
        lay.addRow(tr("Depth"), self.d)
        lay.addRow(tr("Height"), self.h)
        lay.addRow(tr("Sizes"), self.kind)
        lay.addRow(tr("Material thickness"), self.t)
        lay.addRow(tr("Finger width"), self.finger)
        lay.addRow(tr("Kerf"), self.kerf)
        lay.addRow(tr("Lid"), self.lid)
        lay.addRow(tr("Pin diameter"), self.pin)
        lay.addRow("", self.labels)
        lay.addRow(self.info)
        bb = QDialogButtonBox(QDialogButtonBox.Cancel)
        to_sheet = QPushButton(tr("On Worksheet"))
        to_sheet.setToolTip(tr("Cut the panels on the worksheet and arrange them on the sheet "
                               "automatically"))
        to_model = QPushButton(tr("Preview in 3D"))
        to_model.setToolTip(tr("Put the panels extruded into the model, the way the glued box "
                               "looks"))
        bb.addButton(to_sheet, QDialogButtonBox.AcceptRole)
        bb.addButton(to_model, QDialogButtonBox.AcceptRole)
        bb.rejected.connect(self.reject)
        to_sheet.clicked.connect(lambda checked=False: self._choose(self.SHEET))
        to_model.clicked.connect(lambda checked=False: self._choose(self.MODEL))
        lay.addRow(bb)
        self.t.valueChanged.connect(self._follow_thickness)
        self.finger.valueChanged.connect(self._finger_chosen)
        for sp in (self.w, self.d, self.h, self.t, self.finger, self.kerf):
            sp.valueChanged.connect(self._refresh)
        self.kind.currentIndexChanged.connect(self._refresh)
        self.lid.currentIndexChanged.connect(self._refresh)
        self._refresh()

    def _choose(self, mode):
        self.mode = mode
        s = self.win.settings
        s.box_pin_d = float(self.pin.value())
        s.save()
        self.accept()

    def _finger_chosen(self, _value):
        if not self._sync:
            self._finger_fixed = True

    def _follow_thickness(self, value):
        """The finger width follows 2.5 × the thickness, unless the user chose it."""
        if self._sync or self._finger_fixed:
            return
        self._sync = True
        self.finger.setValue(boxgen.FINGER_FACTOR * float(value))
        self._sync = False

    def _refresh(self, *_args):
        # the pin diameter only matters with the hinged lid
        self.pin.setEnabled(self.lid.currentData() == "hinged")
        o = self.options()
        try:
            W, D, H = boxgen.box_size(o["w"], o["d"], o["h"], o["t"], o["inner"], o["lid"])
            n = boxgen.finger_count(max(o["w"], o["d"], o["h"]), o["finger_w"])
            step = max(o["w"], o["d"], o["h"]) / n
            self.info.setText(tr("Box of {w:g} × {d:g} × {h:g} mm, fingers of {step:.2f} mm "
                                 "({n} along the longest edge).").format(w=W, d=D, h=H, step=step,
                                                                          n=n))
        except (ValueError, ZeroDivisionError) as e:
            self.info.setText(str(e))

    def options(self) -> dict:
        return {"w": round(self.w.value(), 6), "d": round(self.d.value(), 6),
                "h": round(self.h.value(), 6), "inner": bool(self.kind.currentData()),
                "t": round(self.t.value(), 6), "finger_w": round(self.finger.value(), 6),
                "kerf": round(self.kerf.value(), 6), "lid": str(self.lid.currentData()),
                "pin_d": round(self.pin.value(), 6),
                "labels": self.labels.isChecked(), "mode": self.mode}


class LanternPreview(QWidget):
    """The lantern as it will be cut, for the "Lantern…" dialog: one wall with its pattern
    on the left and the flat parts side by side on the right, what is cut through in red
    and the slits of the hinges in blue."""

    MARGIN = 10

    def __init__(self, parent=None):
        super().__init__(parent)
        self.wall = None
        self.made = None
        self.setMinimumSize(300, 210)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_parts(self, wall, made):
        """What to draw: the wall preview `(outline, holes)` and the parts of
        `lantern.lantern`, or None when the fields are not yet right."""
        self.wall = wall
        self.made = made
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#ffffff"))
        box = self.rect().adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        p.setPen(QPen(QColor("#c8c8c8")))
        p.drawRect(box)
        if box.width() <= 0 or box.height() <= 0:
            return
        if self.wall is None and self.made is None:
            p.setPen(QColor("#808080"))
            p.drawText(box, Qt.AlignCenter, tr("no cut lines"))
            return
        half = int(0.36 * box.width())
        left = QRectF(box.x(), box.y(), half - self.MARGIN, box.height())
        right = QRectF(box.x() + half, box.y(), box.width() - half, box.height())
        p.setPen(QPen(QColor("#e0e0e0")))
        p.drawLine(int(box.x() + half), int(box.y()), int(box.x() + half), int(box.bottom()))

        def draw(loops, area, color, close=True):
            loops = [np.asarray(q, dtype=float) for q in loops if len(q)]
            if not loops or area.width() <= 0 or area.height() <= 0:
                return
            pts = np.vstack(loops)
            lo, hi = pts.min(axis=0), pts.max(axis=0)
            w = max(float(hi[0] - lo[0]), 1e-6)
            h = max(float(hi[1] - lo[1]), 1e-6)
            scale = min(area.width() / w, area.height() / h)
            ox = area.x() + 0.5 * (area.width() - w * scale)
            oy = area.bottom() - 0.5 * (area.height() - h * scale)

            def point(xy):
                return QPointF(ox + (float(xy[0]) - float(lo[0])) * scale,
                               oy - (float(xy[1]) - float(lo[1])) * scale)
            pen = QPen(QColor(color))
            pen.setWidthF(1.1)
            p.setPen(pen)
            for q in loops:
                path = QPainterPath(point(q[0]))
                for xy in q[1:]:
                    path.lineTo(point(xy))
                if close:
                    path.closeSubpath()
                p.drawPath(path)

        if self.wall is not None:
            outline, holes = self.wall
            draw([outline] + list(holes), left, "#d02020")
        if self.made is not None:
            draw(self.made["cut"], right, "#d02020")
            draw(self.made["slits"], right, "#1f4fd8", close=False)


class LanternDialog(QDialog):
    """The "Lantern…" dialog: a lantern for a tealight or an LED candle, from one sheet.

    The sides say which lantern it is: four is the finger-jointed box of the "Box with
    Finger Joints…" command with its lid turned into a top frame, six is the strip that
    bends on living hinges. The pattern of openings sits inside the face of every wall,
    the holder ring holds the tealight on the bottom and the top hole lets the heat out -
    a real flame only with walls of at least 3 mm of wood and the top open, an LED
    tealight is the safer choice. The dialog draws one wall with its pattern and the flat
    parts on every change, says how many parts there are and how much of the walls is
    open or what the sizes cannot do, and remembers the last settings.
    """

    SHEET = "sheet"
    MODEL = "model"

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.mode = self.SHEET
        self.setWindowTitle(tr("Lantern"))
        s = win.settings
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=0.5):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(2)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.sides = QComboBox()
        self.sides.addItem(tr("Square (4 sides)"), 4)
        self.sides.addItem(tr("Hexagonal (6 sides)"), 6)
        self.sides.setCurrentIndex(0 if int(s.lantern_sides) == 4 else 1)
        self.sides.setToolTip(tr("The square lantern is a finger-jointed box; the hexagonal "
                                 "one is a strip of wall that bends on living hinges"))
        self.w = spin(lantern.W_MIN, lantern.W_MAX, s.lantern_w, 5.0)
        self.w.setToolTip(tr("The width of the lantern; for the hexagonal one the inside, "
                             "from corner to corner"))
        self.h = spin(lantern.H_MIN, lantern.H_MAX, s.lantern_h, 5.0)
        self.h.setToolTip(tr("The height of the lantern"))
        self.t = spin(lantern.T_MIN, lantern.T_MAX, s.lantern_t, 0.1)
        self.t.setToolTip(tr("Thickness of the sheet; a real flame needs walls of 3 mm of "
                             "wood or more"))
        self.pattern = QComboBox()
        for key in lantern.PATTERNS:
            self.pattern.addItem(lantern.PATTERN_LABELS[key], key)
        self.pattern.setCurrentIndex(max(0, self.pattern.findData(str(s.lantern_pattern))))
        self.pattern.setToolTip(tr("Honeycomb and round holes stand on a triangular grid, "
                                   "Voronoi cells scatter like a mosaic, slots are the long "
                                   "holes of a machine guard, stars stand on the grid of the "
                                   "honeycomb and a word is cut as a stencil"))
        self.size = spin(1.0, 50.0, s.lantern_size, 0.5)
        self.size.setToolTip(tr("Width of one hole: across the flats for a hexagon, the "
                                "diameter of a circle, the width of a slot, across the "
                                "points of a star"))
        self.web = spin(0.5, 20.0, s.lantern_web, 0.5)
        self.web.setToolTip(tr("Width of the material between two holes; too thin and it "
                               "warps or tears out"))
        self.margin = spin(0.0, 50.0, s.lantern_margin, 0.5)
        self.margin.setToolTip(tr("Material that stays free of holes around the edge of a "
                                  "wall, so the wall keeps its strength"))
        self.seed = QSpinBox()
        self.seed.setRange(1, 999999)
        self.seed.setValue(int(s.lantern_seed))
        self.seed.setToolTip(tr("The draw of the scatter: the same seed gives the same "
                                "pattern, so a pattern can be made again exactly"))
        shuffle = QPushButton(tr("New Pattern"))
        shuffle.setToolTip(tr("Pick a new seed at random, for a different draw"))
        shuffle.clicked.connect(lambda: self.seed.setValue(
            random.randint(self.seed.minimum(), self.seed.maximum())))
        seedbox = QWidget()
        seedrow = QHBoxLayout(seedbox)
        seedrow.setContentsMargins(0, 0, 0, 0)
        seedrow.addWidget(self.seed, 1)
        seedrow.addWidget(shuffle)
        self.word = QLineEdit(str(s.lantern_word))
        self.word.setToolTip(tr("The word cut as a stencil in every wall; the counters of an "
                                "O or an A stay attached to the wall by bridges"))
        self.tealight = spin(0.0, 200.0, s.lantern_tealight, 1.0)
        self.tealight.setToolTip(tr("The diameter of the tealight that the holder ring holds; "
                                    "0 leaves the ring out"))
        self.top = QDoubleSpinBox()
        self.top.setRange(30.0, 90.0)
        self.top.setDecimals(0)
        self.top.setSingleStep(5.0)
        self.top.setSuffix(" %")
        self.top.setValue(round(100.0 * float(s.lantern_top_hole)))
        self.top.setToolTip(tr("The opening in the middle of the top frame, as a fraction of "
                               "its width: the heat and the smoke out"))
        self.preview = LanternPreview()
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setToolTip(tr("How many parts there are and how much of the walls is open"))
        self.note = QLabel(tr("Use an LED tealight; a real flame only with walls of 3 mm wood "
                              "or more and the top open."))
        self.note.setWordWrap(True)
        self.note.setTextFormat(Qt.PlainText)
        lay.addRow(tr("Sides"), self.sides)
        lay.addRow(tr("Width"), self.w)
        lay.addRow(tr("Height"), self.h)
        lay.addRow(tr("Sheet thickness"), self.t)
        lay.addRow(tr("Pattern"), self.pattern)
        lay.addRow(tr("Hole size"), self.size)
        lay.addRow(tr("Web"), self.web)
        lay.addRow(tr("Margin"), self.margin)
        lay.addRow(tr("Seed"), seedbox)
        lay.addRow(tr("Word"), self.word)
        lay.addRow(tr("Tealight diameter"), self.tealight)
        lay.addRow(tr("Top hole"), self.top)
        lay.addRow(tr("Preview"), self.preview)
        lay.addRow(self.info)
        lay.addRow(self.note)
        bb = QDialogButtonBox(QDialogButtonBox.Cancel)
        to_sheet = QPushButton(tr("On Worksheet"))
        to_sheet.setToolTip(tr("Cut the flat parts on the worksheet, in the free place next "
                               "to the drawing"))
        to_model = QPushButton(tr("Preview in 3D"))
        to_model.setToolTip(tr("Put the panels of the lantern into the model, the way the "
                               "glued lantern looks"))
        bb.addButton(to_sheet, QDialogButtonBox.AcceptRole)
        bb.addButton(to_model, QDialogButtonBox.AcceptRole)
        bb.rejected.connect(self.reject)
        to_sheet.clicked.connect(lambda checked=False: self._choose(self.SHEET))
        to_model.clicked.connect(lambda checked=False: self._choose(self.MODEL))
        lay.addRow(bb)
        self.to_sheet, self.to_model = to_sheet, to_model

        def sync(_=None):
            key = str(self.pattern.currentData())
            lay.setRowVisible(seedbox, key == "voronoi")
            lay.setRowVisible(self.word, key == "word")

        for sp in (self.w, self.h, self.t, self.size, self.web, self.margin, self.tealight,
                   self.top):
            sp.valueChanged.connect(self._refresh)
        self.sides.currentIndexChanged.connect(self._refresh)
        self.pattern.currentIndexChanged.connect(sync)
        self.pattern.currentIndexChanged.connect(self._refresh)
        self.seed.valueChanged.connect(self._refresh)
        self.word.textChanged.connect(self._refresh)
        sync()
        self._refresh()

    def _choose(self, mode):
        self.mode = mode
        self.accept()

    def options(self) -> dict:
        key = str(self.pattern.currentData())
        return {"sides": int(self.sides.currentData()),
                "w": round(self.w.value(), 6), "h": round(self.h.value(), 6),
                "t": round(self.t.value(), 6), "pattern": key,
                "size": round(self.size.value(), 6), "web": round(self.web.value(), 6),
                "margin": round(self.margin.value(), 6), "seed": int(self.seed.value()),
                "word": self.word.text().strip() if key == "word" else "",
                "tealight_d": round(self.tealight.value(), 6),
                "top_hole": round(self.top.value() / 100.0, 6),
                "mode": self.mode}

    def _refresh(self, *_args):
        """The preview of one wall and the flat parts, and the line under it: how many
        parts and how much is open, or what the sizes cannot do."""
        o = self.options()
        try:
            made = lantern.lantern(o["w"], o["h"], o["t"], o["pattern"], o["size"],
                                   o["web"], o["margin"], o["seed"], o["word"], o["sides"],
                                   o["tealight_d"], o["top_hole"])
        except ValueError as e:                 # sizes that cannot work: say so
            self.preview.set_parts(None, None)
            self.info.setStyleSheet(f"color: {theme.color('invalid')};")
            self.info.setText(str(e))
            self.to_sheet.setEnabled(False)
            self.to_model.setEnabled(False)
            return
        self.preview.set_parts(made["wall_preview"], made)
        self.info.setStyleSheet("")
        self.to_sheet.setEnabled(True)
        self.to_model.setEnabled(True)
        loc = QLocale()                         # 26,5 in Dutch, like the spin boxes
        self.info.setText(tr("{n} parts, {p} % open")
                          .format(n=made["parts"],
                                  p=loc.toString(100.0 * made["open_area"], "f", 1)))


class NapkinHolderDialog(QDialog):
    """The "Napkin Holder…" dialog: a holder for paper napkins for the laser, from one
    sheet.

    The napkins lie flat on the base, a stack up to the stack height high, between the two
    sides; the pattern of openings of the lantern stands in each side and the weighted arm
    lies on the napkins with its ends in the guide slots of the sides, so it stays put but
    can be lifted off with one finger. The dialog draws one side with its pattern and the
    flat parts on every change, says how many parts there are and how much of the sides is
    open or what the sizes cannot do, and remembers the last settings.
    """

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.setWindowTitle(tr("Napkin Holder"))
        s = win.settings
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=0.5):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(2)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.napkin = spin(napkin_holder.NAPKIN_MIN, napkin_holder.NAPKIN_MAX,
                           s.napkin_size, 5.0)
        self.napkin.setToolTip(tr("The size of the square a napkin folds to, lying flat on "
                                  "the base: 165 is the common 33 cm napkin in four"))
        self.stack = spin(napkin_holder.STACK_MIN, napkin_holder.STACK_MAX,
                          s.napkin_stack, 5.0)
        self.stack.setToolTip(tr("How high a stack of napkins the sides hold down"))
        self.t = spin(napkin_holder.T_MIN, napkin_holder.T_MAX, s.napkin_t, 0.1)
        self.t.setToolTip(tr("Thickness of the sheet the holder is cut from"))
        self.wall = spin(0.0, napkin_holder.WALL_MAX, s.napkin_wall, 5.0)
        self.wall.setToolTip(tr("The height of the sides; 0 takes three fifths of the napkin"))
        self.pattern = QComboBox()
        for key in lantern.PATTERNS:
            self.pattern.addItem(lantern.PATTERN_LABELS[key], key)
        self.pattern.setCurrentIndex(max(0, self.pattern.findData(str(s.napkin_pattern))))
        self.pattern.setToolTip(tr("Honeycomb and round holes stand on a triangular grid, "
                                   "Voronoi cells scatter like a mosaic, slots are the long "
                                   "holes of a machine guard, stars stand on the grid of the "
                                   "honeycomb and a word is cut as a stencil"))
        self.size = spin(1.0, 50.0, s.napkin_hole, 0.5)
        self.size.setToolTip(tr("Width of one hole: across the flats for a hexagon, the "
                                "diameter of a circle, the width of a slot, across the "
                                "points of a star"))
        self.web = spin(0.5, 20.0, s.napkin_web, 0.5)
        self.web.setToolTip(tr("Width of the material between two holes; too thin and it "
                               "warps or tears out"))
        self.seed = QSpinBox()
        self.seed.setRange(1, 999999)
        self.seed.setValue(int(s.napkin_seed))
        self.seed.setToolTip(tr("The draw of the scatter: the same seed gives the same "
                                "pattern, so a pattern can be made again exactly"))
        shuffle = QPushButton(tr("New Pattern"))
        shuffle.setToolTip(tr("Pick a new seed at random, for a different draw"))
        shuffle.clicked.connect(lambda: self.seed.setValue(
            random.randint(self.seed.minimum(), self.seed.maximum())))
        seedbox = QWidget()
        seedrow = QHBoxLayout(seedbox)
        seedrow.setContentsMargins(0, 0, 0, 0)
        seedrow.addWidget(self.seed, 1)
        seedrow.addWidget(shuffle)
        self.word = QLineEdit(str(s.napkin_word))
        self.word.setToolTip(tr("The word cut as a stencil beside the guide slot; the "
                                "counters of an O or an A stay attached to the side by "
                                "bridges"))
        self.fit = spin(napkin_holder.FIT_MIN, napkin_holder.FIT_MAX, s.napkin_fit, 0.05)
        self.fit.setToolTip(tr("Clearance between tab and slot: 0 for a press fit, up to "
                               "half a millimetre for a joint that comes apart by hand"))
        self.preview = LanternPreview()
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setToolTip(tr("How many parts there are and how much of the sides is open"))
        lay.addRow(tr("Napkin size"), self.napkin)
        lay.addRow(tr("Stack height"), self.stack)
        lay.addRow(tr("Sheet thickness"), self.t)
        lay.addRow(tr("Wall height"), self.wall)
        lay.addRow(tr("Pattern"), self.pattern)
        lay.addRow(tr("Hole size"), self.size)
        lay.addRow(tr("Web"), self.web)
        lay.addRow(tr("Seed"), seedbox)
        lay.addRow(tr("Word"), self.word)
        lay.addRow(tr("Fit"), self.fit)
        lay.addRow(tr("Preview"), self.preview)
        lay.addRow(self.info)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)
        self.ok = bb.button(QDialogButtonBox.Ok)

        def sync(_=None):
            lay.setRowVisible(self.word, str(self.pattern.currentData()) == "word")

        for sp in (self.napkin, self.stack, self.t, self.wall, self.size, self.web, self.fit):
            sp.valueChanged.connect(self._refresh)
        self.pattern.currentIndexChanged.connect(sync)
        self.pattern.currentIndexChanged.connect(self._refresh)
        self.seed.valueChanged.connect(self._refresh)
        self.word.textChanged.connect(self._refresh)
        sync()
        self._refresh()

    def options(self) -> dict:
        key = str(self.pattern.currentData())
        return {"napkin": round(self.napkin.value(), 6),
                "stack": round(self.stack.value(), 6),
                "t": round(self.t.value(), 6),
                "wall_h": round(self.wall.value(), 6),
                "pattern": key,
                "size": round(self.size.value(), 6), "web": round(self.web.value(), 6),
                "seed": int(self.seed.value()),
                "word": self.word.text().strip() if key == "word" else "",
                "fit": round(self.fit.value(), 6)}

    def _refresh(self, *_args):
        """The preview of one side and the flat parts, and the line under it: how many
        parts and how much is open, or what the sizes cannot do."""
        o = self.options()
        try:
            made = napkin_holder.napkin_holder(o["napkin"], o["stack"], o["t"], o["wall_h"],
                                               o["pattern"], o["size"], o["web"], o["seed"],
                                               o["word"], o["fit"])
        except ValueError as e:                 # sizes that cannot work: say so
            self.preview.set_parts(None, None)
            self.info.setStyleSheet(f"color: {theme.color('invalid')};")
            self.info.setText(str(e))
            self.ok.setEnabled(False)
            return
        self.preview.set_parts(made["side_preview"], made)
        self.info.setStyleSheet("")
        self.ok.setEnabled(True)
        loc = QLocale()                         # 26,5 in Dutch, like the spin boxes
        self.info.setText(tr("{n} parts, {p} % open")
                          .format(n=len(made["parts"]),
                                  p=loc.toString(100.0 * made["open_area"], "f", 1)))


class TissueBoxDialog(QDialog):
    """The "Tissue Box Cover…" dialog: a sleeve that slides down over a box of tissues.

    The cover is the sleeve of a box with finger joints with its bottom dropped: the top
    carries the slot the tissue is pulled through - a stadium or, for the cube boxes, a
    round opening - the four walls carry the pattern of openings of the lantern and the
    short walls a half-round finger notch to lift the cover off. The dialog draws the
    flat parts on every change, says how many parts there are and how big the cover is
    or what the sizes cannot do, and remembers the last settings.
    """

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.setWindowTitle(tr("Tissue Box Cover"))
        s = win.settings
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=0.5):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(2)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.box_w = spin(tissue_box.BOX_MIN, tissue_box.BOX_MAX, s.tissuebox_w, 5.0)
        self.box_w.setToolTip(tr("The width of the box of tissues the cover goes over"))
        self.box_d = spin(tissue_box.BOX_MIN, tissue_box.BOX_MAX, s.tissuebox_d, 5.0)
        self.box_d.setToolTip(tr("The depth of that box"))
        self.box_h = spin(tissue_box.HEIGHT_MIN, tissue_box.HEIGHT_MAX, s.tissuebox_h, 5.0)
        self.box_h.setToolTip(tr("The height of that box"))
        self.play = spin(tissue_box.PLAY_MIN, tissue_box.PLAY_MAX, s.tissuebox_play, 0.5)
        self.play.setToolTip(tr("The room the cover leaves around the box, on every side and "
                                "on top, so it slides over it"))
        self.t = spin(tissue_box.T_MIN, tissue_box.T_MAX, s.tissuebox_t, 0.1)
        self.t.setToolTip(tr("Thickness of the sheet the cover is cut from"))
        self.slot_w = spin(tissue_box.SLOT_W_MIN, 200.0, s.tissuebox_slot_w, 1.0)
        self.slot_w.setToolTip(tr("The width of the slot the tissue is pulled through"))
        self.slot_l = spin(0.0, 400.0, s.tissuebox_slot_l, 5.0)
        self.slot_l.setSpecialValueText(tr("Automatic"))
        self.slot_l.setToolTip(tr("The length of the slot along the long side of the box; "
                                  "Automatic takes 55 % of the top"))
        self.round = QCheckBox()
        self.round.setChecked(bool(s.tissuebox_round))
        self.round.setToolTip(tr("A round opening instead of the slot, for the cube boxes"))
        self.pattern = QComboBox()
        self.pattern.addItem(tr("None"), "none")
        for key in lantern.PATTERNS:
            self.pattern.addItem(lantern.PATTERN_LABELS[key], key)
        self.pattern.setCurrentIndex(max(0, self.pattern.findData(str(s.tissuebox_pattern))))
        self.pattern.setToolTip(tr("Honeycomb and round holes stand on a triangular grid, "
                                   "Voronoi cells scatter like a mosaic, slots are the long "
                                   "holes of a machine guard, stars stand on the grid of the "
                                   "honeycomb and a word is cut as a stencil"))
        self.size = spin(tissue_box.SIZE_MIN, tissue_box.SIZE_MAX, s.tissuebox_size, 0.5)
        self.size.setToolTip(tr("Width of one hole: across the flats for a hexagon, the "
                                "diameter of a circle, the width of a slot, across the "
                                "points of a star"))
        self.web = spin(0.5, 20.0, s.tissuebox_web, 0.5)
        self.web.setToolTip(tr("Width of the material between two holes; too thin and it "
                               "warps or tears out"))
        self.word = QLineEdit(str(s.tissuebox_word))
        self.word.setToolTip(tr("The word cut as a stencil; the counters of an O or an A stay "
                                "attached to the wall by bridges"))
        self.notch = QCheckBox()
        self.notch.setChecked(bool(s.tissuebox_notch))
        self.notch.setToolTip(tr("A half-round notch in the bottom edge of both short walls, "
                                 "to lift the cover off the box"))
        self.preview = LanternPreview()
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setToolTip(tr("How many parts there are and how big the cover is"))
        lay.addRow(tr("Box width"), self.box_w)
        lay.addRow(tr("Box depth"), self.box_d)
        lay.addRow(tr("Box height"), self.box_h)
        lay.addRow(tr("Clearance"), self.play)
        lay.addRow(tr("Sheet thickness"), self.t)
        lay.addRow(tr("Slot width"), self.slot_w)
        lay.addRow(tr("Slot length"), self.slot_l)
        lay.addRow(tr("Round opening"), self.round)
        lay.addRow(tr("Pattern"), self.pattern)
        lay.addRow(tr("Hole size"), self.size)
        lay.addRow(tr("Web"), self.web)
        lay.addRow(tr("Word"), self.word)
        lay.addRow(tr("Finger notch"), self.notch)
        lay.addRow(tr("Preview"), self.preview)
        lay.addRow(self.info)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)
        self.ok = bb.button(QDialogButtonBox.Ok)

        def sync(_=None):
            self.word.setEnabled(str(self.pattern.currentData()) == "word")

        for sp in (self.box_w, self.box_d, self.box_h, self.play, self.t,
                   self.slot_w, self.slot_l, self.size, self.web):
            sp.valueChanged.connect(self._refresh)
        self.round.toggled.connect(self._refresh)
        self.notch.toggled.connect(self._refresh)
        self.pattern.currentIndexChanged.connect(sync)
        self.pattern.currentIndexChanged.connect(self._refresh)
        self.word.textChanged.connect(self._refresh)
        sync()
        self._refresh()

    def options(self) -> dict:
        key = str(self.pattern.currentData())
        return {"box_w": round(self.box_w.value(), 6),
                "box_d": round(self.box_d.value(), 6),
                "box_h": round(self.box_h.value(), 6),
                "play": round(self.play.value(), 6),
                "t": round(self.t.value(), 6),
                "slot_w": round(self.slot_w.value(), 6),
                "slot_l": round(self.slot_l.value(), 6) or None,
                "round_top": bool(self.round.isChecked()),
                "pattern": key,
                "size": round(self.size.value(), 6),
                "web": round(self.web.value(), 6),
                "word": self.word.text().strip() if key == "word" else "",
                "notch": bool(self.notch.isChecked())}

    def _refresh(self, *_args):
        """The preview of the flat parts and the line under it: how many parts and how
        big the cover is, or what the sizes cannot do."""
        o = self.options()
        try:
            made = tissue_box.tissue_box(**o)
        except ValueError as e:                 # sizes that cannot work: say so
            self.preview.set_parts(None, None)
            self.info.setStyleSheet(f"color: {theme.color('invalid')};")
            self.info.setText(str(e))
            self.ok.setEnabled(False)
            return
        # one long wall with its pattern on the left, all the flat parts on the right
        wall = next((part["cut"] for part in made["parts"]
                     if part["name"] == tr("Long wall")), made["parts"][-1]["cut"])
        self.preview.set_parts((wall[0], wall[1:]), {"cut": made["cut"], "slits": []})
        self.info.setStyleSheet("")
        self.ok.setEnabled(True)
        W, D, H = made["size"]
        self.info.setText(tr("{n} parts, {w} × {d} × {h} mm")
                          .format(n=len(made["parts"]), w=f"{W:g}", d=f"{D:g}", h=f"{H:g}"))


class PinholeCameraPreview(QWidget):
    """The flat parts of the camera as they will be cut, for the "Pinhole Camera…" dialog.

    The cut outlines and the holes in red, the parts in the rows they were laid out in.
    """

    MARGIN = 12

    def __init__(self, parent=None):
        super().__init__(parent)
        self.cut = []
        self.setMinimumSize(280, 180)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_parts(self, cut):
        """What to draw: the cut loops of `pinhole_camera.pinhole_camera`, or none."""
        self.cut = list(cut or ())
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#ffffff"))
        box = self.rect().adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        p.setPen(QPen(QColor("#c8c8c8")))
        p.drawRect(box)
        allp = [np.asarray(q, dtype=float) for q in self.cut]
        if not allp or box.width() <= 0 or box.height() <= 0:
            p.setPen(QColor("#808080"))
            p.drawText(box, Qt.AlignCenter, tr("no parts yet"))
            return
        pts = np.vstack(allp)
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        w = max(float(hi[0] - lo[0]), 1e-6)
        h = max(float(hi[1] - lo[1]), 1e-6)
        scale = min(box.width() / w, box.height() / h)
        ox = box.x() + 0.5 * (box.width() - w * scale)
        oy = box.bottom() - 0.5 * (box.height() - h * scale)

        def point(xy):
            return QPointF(ox + (float(xy[0]) - float(lo[0])) * scale,
                           oy - (float(xy[1]) - float(lo[1])) * scale)

        p.setPen(QPen(QColor("#ff0000")))
        for q in allp:
            if len(q) < 2:
                continue
            path = QPainterPath(point(q[0]))
            for xy in q[1:]:
                path.lineTo(point(xy))
            path.closeSubpath()
            p.drawPath(path)


class PinholeCameraDialog(QDialog):
    """The "Pinhole Camera…" dialog: a light-tight box for a sheet of photo paper.

    The camera is a box with finger joints with its back wall dropped: the front carries
    the opening and the plate the pinhole is pierced in, a shutter slides on rails outside
    it, and the back plate closes the opening at the depth the stop frame sets, so the
    paper taped to it always lies where the picture is sharp. The dialog draws the flat
    parts and the exposure times for the f-number that comes out, and the line under them
    what the camera is or why there is none; it starts where the user left the numbers
    (Settings) and remembers the new ones.
    """

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.setWindowTitle(tr("Pinhole Camera"))
        s = win.settings
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=0.5):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(2)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            sp.valueChanged.connect(self.refresh)
            return sp

        self.paper = QComboBox()
        for key in pinhole_camera.FORMATS:
            self.paper.addItem(key, key)
        self.paper.addItem(tr("Custom"), "custom")
        self.paper.setCurrentIndex(max(0, self.paper.findData(str(s.pinhole_paper))))
        self.paper.setToolTip(tr("The size of the sheet of photo paper in the camera"))
        self.paper.currentIndexChanged.connect(self.refresh)
        self.width = spin(pinhole_camera.PAPER_MIN, pinhole_camera.PAPER_MAX, s.pinhole_w, 5.0)
        self.width.setToolTip(tr("The width of a sheet of your own"))
        self.height = spin(pinhole_camera.PAPER_MIN, pinhole_camera.PAPER_MAX, s.pinhole_h, 5.0)
        self.height.setToolTip(tr("The height of a sheet of your own"))
        self.focal = spin(0.0, pinhole_camera.FOCAL_MAX, s.pinhole_focal, 5.0)
        self.focal.setSpecialValueText(tr("Automatic"))
        self.focal.setToolTip(tr("The inner depth of the box, from the pinhole to the paper; "
                                 "Automatic takes half the diagonal, for a wide view"))
        self.t = spin(pinhole_camera.T_MIN, pinhole_camera.T_MAX, s.pinhole_t, 0.1)
        self.t.setToolTip(tr("The thickness of the sheet the camera is cut from"))
        self.fit = spin(pinhole_camera.FIT_MIN, pinhole_camera.FIT_MAX, s.pinhole_fit, 0.05)
        self.fit.setToolTip(tr("The play of the back plate and of the shutter"))
        self.tripod = QCheckBox(tr("Tripod nut"))
        self.tripod.setChecked(bool(s.pinhole_tripod))
        self.tripod.setToolTip(tr("A hole in the bottom for a 1/4 inch tripod nut"))
        self.tripod.toggled.connect(self.refresh)
        self.preview = PinholeCameraPreview()
        self.table = QTableWidget(len(pinhole_camera.ISOS), 4)
        self.table.setHorizontalHeaderLabels(
            [tr("ISO"), tr("Sun"), tr("Cloudy"), tr("Indoors")])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.NoSelection)
        self.table.setFocusPolicy(Qt.NoFocus)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setToolTip(tr("How long an exposure takes for the f-number of this pinhole"))
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setToolTip(tr("What the camera comes out at, or why there is none"))
        lay.addRow(tr("Paper size"), self.paper)
        lay.addRow(tr("Width"), self.width)
        lay.addRow(tr("Height"), self.height)
        lay.addRow(tr("Focal length"), self.focal)
        lay.addRow(tr("Sheet thickness"), self.t)
        lay.addRow(tr("Fit"), self.fit)
        lay.addRow("", self.tripod)
        lay.addRow(tr("Preview"), self.preview)
        lay.addRow(tr("Exposure"), self.table)
        lay.addRow(self.info)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)
        self.ok = bb.button(QDialogButtonBox.Ok)
        self.refresh()

    def options(self) -> dict:
        custom = str(self.paper.currentData()) == "custom"
        return {"paper": None if custom else str(self.paper.currentData()),
                "paper_w": round(self.width.value(), 3),
                "paper_h": round(self.height.value(), 3),
                "focal": round(self.focal.value(), 3) or None,
                "t": round(self.t.value(), 3),
                "fit": round(self.fit.value(), 3),
                "tripod": bool(self.tripod.isChecked())}

    def _fill_table(self, made):
        """The exposure table: one row per ISO speed and the times for the f-number that
        came out, or a dash where there is no camera."""
        rows = made["exposure"] if made else [(iso, None, None, None)
                                              for iso in pinhole_camera.ISOS]
        for r, row in enumerate(rows):
            for c in range(4):
                if row[c] is None:
                    text = "—"
                elif c == 0:
                    text = f"{int(row[c])}"
                else:
                    text = pinhole_camera.exposure_text(row[c])
                item = QTableWidgetItem(text)
                if c:
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.table.setItem(r, c, item)

    def refresh(self, *_):
        """The preview, the exposure table and the line under them: what the camera comes
        out at, or why there is none."""
        custom = str(self.paper.currentData()) == "custom"
        self.width.setEnabled(custom)
        self.height.setEnabled(custom)
        try:
            made = pinhole_camera.pinhole_camera(**self.options())
        except ValueError as e:                 # a dial out of range: say so
            self.preview.set_parts(None)
            self._fill_table(None)
            self.info.setStyleSheet(f"color: {theme.color('invalid')};")
            self.info.setText(str(e))
            self.ok.setEnabled(False)
            return
        self.preview.set_parts(made["cut"])
        self._fill_table(made)
        self.info.setStyleSheet("")
        self.ok.setEnabled(True)
        W, H, D = made["size"]
        self.info.setText(f"{made['note']}\n" + tr("{n} parts, {w} × {h} × {d} mm")
                          .format(n=len(made["parts"]), w=f"{round(W, 1):g}",
                                  h=f"{round(H, 1):g}", d=f"{round(D, 1):g}"))


class PeriscopePreview(QWidget):
    """The periscope from the side, cut open, for the "Periscope…" dialog.

    The tube in grey, the two mirrors at 45° in blue, and the light ray - in at the top
    window on the front, down the tube, out at the bottom window on the back - as a
    dashed line.
    """

    MARGIN = 12

    def __init__(self, parent=None):
        super().__init__(parent)
        self.made = None
        self.setMinimumSize(200, 280)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_made(self, made):
        """What to draw: `periscope.periscope`, or none."""
        self.made = made
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#ffffff"))
        box = self.rect().adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        p.setPen(QPen(QColor("#c8c8c8")))
        p.drawRect(box)
        made = self.made
        if not made or box.width() <= 0 or box.height() <= 0:
            p.setPen(QColor("#808080"))
            p.drawText(box, Qt.AlignCenter, tr("no parts yet"))
            return
        D, H = float(made["size"][1]), float(made["size"][2])
        scale = min(box.width() / D, box.height() / H)
        ox = box.x() + 0.5 * (box.width() - D * scale)
        oy = box.bottom() - 0.5 * (box.height() - H * scale)

        def point(y, z):
            return QPointF(ox + float(y) * scale, oy - float(z) * scale)

        front = next(pp for pp in made["panels"] if pp.name == tr("Front"))
        back = next(pp for pp in made["panels"] if pp.name == tr("Back"))

        def window(pp):
            q = np.asarray(pp.placed(np.asarray(pp.holes[0])), dtype=float)
            return float(q[:, 2].min()), float(q[:, 2].max())

        # the tube, cut open: its outline in grey
        p.setPen(QPen(QColor("#808080"), 2))
        tube = QPainterPath(point(0.0, 0.0))
        for y, z in ((D, 0.0), (D, H), (0.0, H), (0.0, 0.0)):
            tube.lineTo(point(y, z))
        p.drawPath(tube)
        # the windows: gaps in the front (left) near the top and the back (right) near
        # the bottom, painted white over the tube
        p.setPen(QPen(QColor("#ffffff"), 3))
        for pp, y in ((front, 0.0), (back, D)):
            z0, z1 = window(pp)
            p.drawLine(point(y, z0), point(y, z1))
        # the two mirrors at 45°, in blue: their middle and their ends along the slope
        p.setPen(QPen(QColor("#0000ff"), 3))
        for pp in made["panels"]:
            if pp.name != tr("Mirror"):
                continue
            M = np.asarray(pp.matrix(), dtype=float)
            q = np.asarray(pp.placed(), dtype=float)
            c = q.mean(axis=0) + 0.5 * float(pp.thickness) * M[:3, 2]
            half = 0.5 * (q[3] - q[0])
            a, b = c + half, c - half
            p.drawLine(point(a[1], a[2]), point(b[1], b[2]))
        # the light ray: in at the top window, down the tube, out at the bottom window
        pen = QPen(QColor("#404040"))
        pen.setStyle(Qt.DashLine)
        p.setPen(pen)
        zt = window(front)
        zb = window(back)
        ray = QPainterPath(point(0.0, 0.5 * (zt[0] + zt[1])))
        ray.lineTo(point(0.5 * D, 0.5 * (zt[0] + zt[1])))
        ray.lineTo(point(0.5 * D, 0.5 * (zb[0] + zb[1])))
        ray.lineTo(point(D, 0.5 * (zb[0] + zb[1])))
        p.drawPath(ray)


class PeriscopeDialog(QDialog):
    """The "Periscope…" dialog: a tall tube that lets you look over a wall.

    The periscope is a box with finger joints with a window near the top at the front
    and the same window near the bottom at the back, and two mirrors at 45° inside
    that carry the view over a wall; the mirror holders are cut from the same sheet.
    The dialog draws the periscope from the side, cut open, with the light ray, and the
    line under it what the periscope is or why there is none; it starts where the user
    left the numbers (Settings) and remembers the new ones.
    """

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.setWindowTitle(tr("Periscope"))
        s = win.settings
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=0.5):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(2)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            sp.valueChanged.connect(self.refresh)
            return sp

        self.mirror_w = spin(periscope.MIRROR_MIN, periscope.MIRROR_MAX,
                             s.periscope_mirror_w, 5.0)
        self.mirror_w.setToolTip(tr("The width of one of the two mirrors"))
        self.mirror_h = spin(periscope.MIRROR_MIN, periscope.MIRROR_MAX,
                             s.periscope_mirror_h, 5.0)
        self.mirror_h.setToolTip(tr("The height of one of the two mirrors, the side that "
                                    "lies along the slope of 45°"))
        self.mirror_t = spin(periscope.MIRROR_T_MIN, periscope.MIRROR_T_MAX,
                             s.periscope_mirror_t, 0.1)
        self.mirror_t.setToolTip(tr("The thickness of the mirror glass or acrylic"))
        self.length = spin(periscope.LENGTH_MIN, periscope.LENGTH_MAX,
                           s.periscope_length, 10.0)
        self.length.setToolTip(tr("The outer height of the tube"))
        self.t = spin(periscope.T_MIN, periscope.T_MAX, s.periscope_t, 0.1)
        self.t.setToolTip(tr("The thickness of the sheet the periscope is cut from"))
        self.fit = spin(periscope.FIT_MIN, periscope.FIT_MAX, s.periscope_fit, 0.05)
        self.fit.setToolTip(tr("The play of the mirrors in the tube"))
        self.cut_mirrors = QCheckBox(tr("Cut the mirrors too"))
        self.cut_mirrors.setChecked(bool(s.periscope_mirrors))
        self.cut_mirrors.setToolTip(tr("Two mirror-sized rectangles on a layer of their "
                                       "own, for those who laser their mirrors from "
                                       "acrylic"))
        self.cut_mirrors.toggled.connect(self.refresh)
        self.preview = PeriscopePreview()
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setToolTip(tr("What the periscope comes out at, or why there is none"))
        lay.addRow(tr("Mirror width"), self.mirror_w)
        lay.addRow(tr("Mirror height"), self.mirror_h)
        lay.addRow(tr("Mirror thickness"), self.mirror_t)
        lay.addRow(tr("Length"), self.length)
        lay.addRow(tr("Sheet thickness"), self.t)
        lay.addRow(tr("Fit"), self.fit)
        lay.addRow("", self.cut_mirrors)
        lay.addRow(tr("Preview"), self.preview)
        lay.addRow(self.info)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)
        self.ok = bb.button(QDialogButtonBox.Ok)
        self.refresh()

    def options(self) -> dict:
        return {"mirror_w": round(self.mirror_w.value(), 3),
                "mirror_h": round(self.mirror_h.value(), 3),
                "mirror_t": round(self.mirror_t.value(), 3),
                "length": round(self.length.value(), 3),
                "t": round(self.t.value(), 3),
                "fit": round(self.fit.value(), 3),
                "cut_mirrors": bool(self.cut_mirrors.isChecked())}

    def refresh(self, *_):
        """The preview and the line under it: what the periscope comes out at, or why
        there is none."""
        try:
            made = periscope.periscope(**self.options())
        except ValueError as e:                 # a dial out of range: say so
            self.preview.set_made(None)
            self.info.setStyleSheet(f"color: {theme.color('invalid')};")
            self.info.setText(str(e))
            self.ok.setEnabled(False)
            return
        self.preview.set_made(made)
        self.info.setStyleSheet("")
        self.ok.setEnabled(True)
        W, D, H = made["size"]
        self.info.setText(f"{made['note']}\n" + tr("{n} parts, {w} × {d} × {h} mm, "
                                                   "the view rises {o} mm")
                          .format(n=len(made["parts"]) + len(made["mirrors"]),
                                  w=f"{round(W, 1):g}", d=f"{round(D, 1):g}",
                                  h=f"{round(H, 1):g}",
                                  o=f"{round(made['offset']):g}"))


class BirdhousePreview(QWidget):
    """The flat parts of the birdhouse as they will be cut, for the "Birdhouse…" dialog.

    The cut outlines in red and the pilot-hole marks in blue, the way the layers of the
    worksheet show them; the parts sit in the row they were laid out in, with the holes
    of each panel inside its outline.
    """

    MARGIN = 12
    SIDE = 250

    def __init__(self, parent=None):
        super().__init__(parent)
        self.cut = []
        self.marks = []
        self.setFixedSize(self.SIDE, self.SIDE)

    def set_parts(self, cut, marks):
        """What to draw: the cut loops and the mark loops of `birdhouse.parts`, or none."""
        self.cut = list(cut or ())
        self.marks = list(marks or ())
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#ffffff"))
        box = self.rect().adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        p.setPen(QPen(QColor("#c8c8c8")))
        p.drawRect(box)
        allp = [np.asarray(q, dtype=float) for q in list(self.cut) + list(self.marks)]
        if not allp or box.width() <= 0 or box.height() <= 0:
            p.setPen(QColor("#808080"))
            p.drawText(box, Qt.AlignCenter, tr("no parts yet"))
            return
        pts = np.vstack(allp)
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        w = max(float(hi[0] - lo[0]), 1e-6)
        h = max(float(hi[1] - lo[1]), 1e-6)
        scale = min(box.width() / w, box.height() / h)
        ox = box.x() + 0.5 * (box.width() - w * scale)
        oy = box.bottom() - 0.5 * (box.height() - h * scale)

        def point(xy):
            return QPointF(ox + (float(xy[0]) - float(lo[0])) * scale,
                           oy - (float(xy[1]) - float(lo[1])) * scale)

        for loops, color in ((self.cut, "#ff0000"), (self.marks, "#0000ff")):
            p.setPen(QPen(QColor(color)))
            for q in loops:
                q = np.asarray(q, dtype=float)
                if len(q) < 2:
                    continue
                path = QPainterPath(point(q[0]))
                for xy in q[1:]:
                    path.lineTo(point(xy))
                path.closeSubpath()
                p.drawPath(path)


class BirdhouseDialog(QDialog):
    """The "Birdhouse…" dialog: the bird, the board and the roof of a nesting box.

    The bird decides the entrance hole and the inner floor; Custom lets you set them
    yourself. The preview shows the flat parts as they will be cut — the outlines in
    red, the pilot-hole marks in blue — and the line under it says how many parts there
    are and what the entrance is, or why the sizes cannot work. "On Worksheet" puts the
    parts on the cut layer (the marks on the engrave layer) in the free place, "In the
    model" places the assembled house.
    """

    SHEET = "sheet"
    MODEL = "model"

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.mode = self.SHEET
        self.setWindowTitle(tr("Birdhouse"))
        s = win.settings
        lay = QFormLayout(self)
        self.form = lay

        def spin(lo, hi, value, step=0.5):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.bird = QComboBox()
        for key, (label, _hole, _floor, _height) in birdhouse.BIRDS.items():
            self.bird.addItem(label, key)
        self.bird.setCurrentIndex(max(0, self.bird.findData(str(s.birdhouse_bird))))
        self.bird.setToolTip(tr("The bird the house is for; the hole and the floor follow it"))
        self.t = spin(birdhouse.THICKNESS_MIN, birdhouse.THICKNESS_MAX, s.birdhouse_t)
        self.t.setToolTip(tr("Board thickness: thin plywood for the laser, thicker boards "
                             "for the mill"))
        self.hole = spin(10.0, 100.0, s.birdhouse_hole)
        self.hole.setToolTip(tr("The entrance hole; only for Custom, the birds have their own"))
        self.floor_w = spin(birdhouse.FLOOR_MIN, birdhouse.FLOOR_MAX, s.birdhouse_floor_w, 5.0)
        self.floor_w.setToolTip(tr("The width of the inner floor"))
        self.floor_d = spin(birdhouse.FLOOR_MIN, birdhouse.FLOOR_MAX, s.birdhouse_floor_d, 5.0)
        self.floor_d.setToolTip(tr("The depth of the inner floor"))
        self.overhang = spin(birdhouse.ROOF_OVERHANG_MIN, birdhouse.ROOF_OVERHANG_MAX,
                             s.birdhouse_overhang, 5.0)
        self.overhang.setToolTip(tr("How far the roof reaches over the front"))
        self.slope = spin(birdhouse.SLOPE_MIN, birdhouse.SLOPE_MAX, s.birdhouse_slope, 1.0)
        self.slope.setSuffix(" °")
        self.slope.setToolTip(tr("The degrees the roof slopes down to the front"))
        self.drain = QCheckBox(tr("Drain holes"))
        self.drain.setToolTip(tr("Four drain holes in the floor, so rain that gets in can run "
                                 "off"))
        self.drain.setChecked(bool(s.birdhouse_drain))
        self.marks = QCheckBox(tr("Mark the pilot holes"))
        self.marks.setToolTip(tr("Put the pilot holes for the screws or nails on the engrave "
                                 "layer, so you can drill them or let the laser mark them"))
        self.marks.setChecked(bool(s.birdhouse_marks))
        self.preview = BirdhousePreview()
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setToolTip(tr("How many parts there are and what the entrance is"))
        self.note = QLabel(tr("Hang it 2 to 4 m high, the hole facing north-east, away from "
                              "the afternoon sun."))
        self.note.setWordWrap(True)
        lay.addRow(tr("Bird"), self.bird)
        lay.addRow(tr("Board thickness"), self.t)
        lay.addRow(tr("Entrance hole"), self.hole)
        lay.addRow(tr("Floor width"), self.floor_w)
        lay.addRow(tr("Floor depth"), self.floor_d)
        lay.addRow(tr("Roof overhang"), self.overhang)
        lay.addRow(tr("Roof slope"), self.slope)
        lay.addRow("", self.drain)
        lay.addRow("", self.marks)
        lay.addRow(tr("Preview"), self.preview)
        lay.addRow(self.info)
        lay.addRow(self.note)
        bb = QDialogButtonBox(QDialogButtonBox.Cancel)
        to_sheet = QPushButton(tr("On Worksheet"))
        to_sheet.setToolTip(tr("Put the flat parts on the worksheet and the pilot marks on "
                               "the engrave layer, in the free place"))
        to_model = QPushButton(tr("In the model"))
        to_model.setToolTip(tr("Place the assembled house in the model, the way it looks "
                               "in the garden"))
        bb.addButton(to_sheet, QDialogButtonBox.AcceptRole)
        bb.addButton(to_model, QDialogButtonBox.AcceptRole)
        bb.rejected.connect(self.reject)
        to_sheet.clicked.connect(lambda checked=False: self._choose(self.SHEET))
        to_model.clicked.connect(lambda checked=False: self._choose(self.MODEL))
        lay.addRow(bb)
        self.bb = bb
        self.to_sheet, self.to_model = to_sheet, to_model
        self.bird.currentIndexChanged.connect(self._bird_changed)
        for sp in (self.t, self.hole, self.floor_w, self.floor_d, self.overhang, self.slope):
            sp.valueChanged.connect(self._refresh)
        self.drain.toggled.connect(self._refresh)
        self._bird_changed()
        self._refresh()

    def _choose(self, mode):
        self.mode = mode
        self.accept()

    def _bird_changed(self, *_args):
        """The hole and the floor belong to the bird, unless Custom is chosen."""
        custom = str(self.bird.currentData()) == "custom"
        self.hole.setEnabled(custom)
        self.floor_w.setEnabled(custom)
        self.floor_d.setEnabled(custom)
        if not custom:
            _label, hole_d, (fw, fd), _height = birdhouse.BIRDS[str(self.bird.currentData())]
            self.hole.setValue(float(np.clip(hole_d, self.hole.minimum(),
                                             self.hole.maximum())))
            self.floor_w.setValue(float(np.clip(fw, self.floor_w.minimum(),
                                                self.floor_w.maximum())))
            self.floor_d.setValue(float(np.clip(fd, self.floor_d.minimum(),
                                                self.floor_d.maximum())))

    def options(self) -> dict:
        return {"bird": str(self.bird.currentData()), "t": round(self.t.value(), 3),
                "hole": round(self.hole.value(), 3),
                "floor_w": round(self.floor_w.value(), 3),
                "floor_d": round(self.floor_d.value(), 3),
                "overhang": round(self.overhang.value(), 3),
                "slope": round(self.slope.value(), 3),
                "drain": bool(self.drain.isChecked()), "marks": bool(self.marks.isChecked()),
                "mode": self.mode}

    def _refresh(self, *_args):
        """The preview of the flat parts and the line under it."""
        o = self.options()
        custom = o["bird"] == "custom"
        try:
            made = birdhouse.parts(o["bird"], o["t"],
                                   o["hole"] if custom else None,
                                   (o["floor_w"], o["floor_d"]) if custom else None,
                                   None, o["overhang"], o["slope"], o["drain"])
        except ValueError as e:                 # sizes that cannot work: say so
            self.preview.set_parts([], [])
            self.info.setStyleSheet(f"color: {theme.color('invalid')};")
            self.info.setText(str(e))
            self.to_sheet.setEnabled(False)
            self.to_model.setEnabled(False)
            return
        self.preview.set_parts([m["loop"] for m in made["cut"]],
                               [m["loop"] for m in made["marks"]])
        self.info.setStyleSheet("")
        self.to_sheet.setEnabled(True)
        self.to_model.setEnabled(True)
        if made["hole"] > 0.0:
            self.info.setText(tr("{n} parts, entrance {d} mm")
                              .format(n=len(made["panels"]), d=f"{made['hole']:g}"))
        else:
            self.info.setText(tr("{n} parts, open front").format(n=len(made["panels"])))


class BirdFeederDialog(QDialog):
    """The "Bird Feeder…" dialog: the sizes of a seed feeder for the garden.

    The feeder is a tray with a raised rim, two gables with a pitched roof, a seed hopper
    and perch rails. The preview shows the flat parts as they will be cut — the outlines in
    red, the pilot-hole marks in blue — and the line under it says how many parts there are,
    or why the sizes cannot work. "On Worksheet" puts the parts on the cut layer (the marks
    on the engrave layer) in the free place, "In the model" places the assembled feeder.
    """

    SHEET = "sheet"
    MODEL = "model"

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.mode = self.SHEET
        self.setWindowTitle(tr("Bird Feeder"))
        s = win.settings
        lay = QFormLayout(self)
        self.form = lay

        def spin(lo, hi, value, step=0.5):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.w = spin(bird_feeder.WIDTH_MIN, bird_feeder.WIDTH_MAX, s.feeder_w, 5.0)
        self.w.setToolTip(tr("The width of the tray"))
        self.d = spin(bird_feeder.DEPTH_MIN, bird_feeder.DEPTH_MAX, s.feeder_d, 5.0)
        self.d.setToolTip(tr("The depth of the tray"))
        self.h = spin(bird_feeder.HEIGHT_MIN, bird_feeder.HEIGHT_MAX, s.feeder_h, 5.0)
        self.h.setToolTip(tr("The height of the gables at the ridge, above the tray"))
        self.t = spin(bird_feeder.THICKNESS_MIN, bird_feeder.THICKNESS_MAX, s.feeder_t)
        self.t.setToolTip(tr("Board thickness: thin plywood for the laser, thicker boards "
                             "for the mill"))
        self.pitch = spin(bird_feeder.PITCH_MIN, bird_feeder.PITCH_MAX, s.feeder_pitch, 1.0)
        self.pitch.setSuffix(" °")
        self.pitch.setToolTip(tr("The degrees the roof slopes down from the ridge"))
        self.overhang = spin(bird_feeder.OVERHANG_MIN, bird_feeder.OVERHANG_MAX,
                             s.feeder_overhang, 5.0)
        self.overhang.setToolTip(tr("How far the roof reaches over the gables and the eaves"))
        self.rim = spin(bird_feeder.RIM_MIN, bird_feeder.RIM_MAX, s.feeder_rim)
        self.rim.setToolTip(tr("The height of the rim that holds the seed; the long sides are "
                               "10 mm taller, so the birds can perch on them"))
        self.hopper = QCheckBox(tr("Seed hopper"))
        self.hopper.setToolTip(tr("Two walls between the gables that let the seed trickle out "
                                  "under their bottom edge; lift the loose roof plate to fill "
                                  "them"))
        self.hopper.setChecked(bool(s.feeder_hopper))
        self.gap = spin(bird_feeder.HOPPER_GAP_MIN, bird_feeder.HOPPER_GAP_MAX, s.feeder_gap)
        self.gap.setToolTip(tr("The gap under the hopper walls, above the tray floor, so the "
                               "seed runs out onto the tray"))
        self.gap.setEnabled(self.hopper.isChecked())
        self.marks = QCheckBox(tr("Mark the pilot holes"))
        self.marks.setToolTip(tr("Put the pilot holes for the screws on the engrave layer, so "
                                 "you can drill them or let the laser mark them"))
        self.marks.setChecked(bool(s.feeder_marks))
        self.preview = BirdhousePreview()
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setToolTip(tr("How many parts there are"))
        self.note = QLabel(tr("Hang it where cats cannot reach it, and clean the tray now and "
                              "then."))
        self.note.setWordWrap(True)
        lay.addRow(tr("Width"), self.w)
        lay.addRow(tr("Depth"), self.d)
        lay.addRow(tr("Height"), self.h)
        lay.addRow(tr("Board thickness"), self.t)
        lay.addRow(tr("Roof pitch"), self.pitch)
        lay.addRow(tr("Roof overhang"), self.overhang)
        lay.addRow(tr("Rim height"), self.rim)
        lay.addRow("", self.hopper)
        lay.addRow(tr("Gap under the hopper walls"), self.gap)
        lay.addRow("", self.marks)
        lay.addRow(tr("Preview"), self.preview)
        lay.addRow(self.info)
        lay.addRow(self.note)
        bb = QDialogButtonBox(QDialogButtonBox.Cancel)
        to_sheet = QPushButton(tr("On Worksheet"))
        to_sheet.setToolTip(tr("Put the flat parts on the worksheet and the pilot marks on "
                               "the engrave layer, in the free place"))
        to_model = QPushButton(tr("In the model"))
        to_model.setToolTip(tr("Place the assembled feeder in the model, the way it looks "
                               "in the garden"))
        bb.addButton(to_sheet, QDialogButtonBox.AcceptRole)
        bb.addButton(to_model, QDialogButtonBox.AcceptRole)
        bb.rejected.connect(self.reject)
        to_sheet.clicked.connect(lambda checked=False: self._choose(self.SHEET))
        to_model.clicked.connect(lambda checked=False: self._choose(self.MODEL))
        lay.addRow(bb)
        self.bb = bb
        self.to_sheet, self.to_model = to_sheet, to_model
        for sp in (self.w, self.d, self.h, self.t, self.pitch, self.overhang, self.rim,
                   self.gap):
            sp.valueChanged.connect(self._refresh)
        self.hopper.toggled.connect(self._hopper_toggled)
        self._refresh()

    def _choose(self, mode):
        self.mode = mode
        self.accept()

    def _hopper_toggled(self, *_args):
        self.gap.setEnabled(self.hopper.isChecked())
        self._refresh()

    def options(self) -> dict:
        return {"w": round(self.w.value(), 3), "d": round(self.d.value(), 3),
                "h": round(self.h.value(), 3), "t": round(self.t.value(), 3),
                "pitch": round(self.pitch.value(), 3),
                "overhang": round(self.overhang.value(), 3),
                "hopper": bool(self.hopper.isChecked()),
                "gap": round(self.gap.value(), 3), "rim": round(self.rim.value(), 3),
                "marks": bool(self.marks.isChecked()), "mode": self.mode}

    def _refresh(self, *_args):
        """The preview of the flat parts and the line under it."""
        o = self.options()
        try:
            made = bird_feeder.bird_feeder(o["w"], o["d"], o["h"], o["t"], o["pitch"],
                                           o["overhang"], o["hopper"], o["gap"], o["rim"])
        except ValueError as e:                 # sizes that cannot work: say so
            self.preview.set_parts([], [])
            self.info.setStyleSheet(f"color: {theme.color('invalid')};")
            self.info.setText(str(e))
            self.to_sheet.setEnabled(False)
            self.to_model.setEnabled(False)
            return
        self.preview.set_parts([m["loop"] for m in made["cut"]],
                               [m["loop"] for m in made["marks"]])
        self.info.setStyleSheet("")
        self.to_sheet.setEnabled(True)
        self.to_model.setEnabled(True)
        self.info.setText(tr("{n} parts").format(n=len(made["panels"])))


class BatBoxDialog(QDialog):
    """The "Bat Box…" dialog: the sizes of a crevice box for bats.

    The box is tall and narrow and open at the bottom: a back that reaches below the box
    as the landing board, two sides, a front in two plates with a ventilation slot between
    them and a roof that slopes to the front. The inside of the back carries the grooves
    the bats grip. The preview shows the flat parts as they will be cut — the outlines in
    red, the grooves and the pilot-hole marks in blue — and the line under it says how
    many parts there are and how wide the chamber is, or why the sizes cannot work. "On
    Worksheet" puts the parts on the cut layer (the grooves and the marks on the engrave
    layer) in the free place, "In the model" places the assembled box.
    """

    SHEET = "sheet"
    MODEL = "model"

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.mode = self.SHEET
        self.setWindowTitle(tr("Bat Box"))
        s = win.settings
        lay = QFormLayout(self)
        self.form = lay

        def spin(lo, hi, value, step=0.5):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.w = spin(bat_box.WIDTH_MIN, bat_box.WIDTH_MAX, s.batbox_w, 5.0)
        self.w.setToolTip(tr("The width of the chamber between the back and the front"))
        self.h = spin(bat_box.HEIGHT_MIN, bat_box.HEIGHT_MAX, s.batbox_h, 5.0)
        self.h.setToolTip(tr("The height of the back at the top of the sides"))
        self.gap = spin(bat_box.GAP_MIN, bat_box.GAP_MAX, s.batbox_gap, 1.0)
        self.gap.setToolTip(tr("The crevice the bats cling in; they like 15 to 25 mm"))
        self.t = spin(bat_box.THICKNESS_MIN, bat_box.THICKNESS_MAX, s.batbox_t)
        self.t.setToolTip(tr("Board thickness: thin plywood for the laser, thicker boards "
                             "for the mill"))
        self.landing = spin(bat_box.LANDING_MIN, bat_box.LANDING_MAX, s.batbox_landing, 5.0)
        self.landing.setToolTip(tr("How far the back reaches below the box as the landing "
                                   "board the bats climb down over"))
        self.vent = spin(bat_box.VENT_MIN, bat_box.VENT_MAX, s.batbox_vent, 1.0)
        self.vent.setToolTip(tr("The slot between the two front plates, for the air"))
        self.pitch = spin(bat_box.PITCH_MIN, bat_box.PITCH_MAX, s.batbox_pitch, 1.0)
        self.pitch.setToolTip(tr("The distance of the grooves on the inside of the back and "
                                 "of the landing board"))
        self.marks = QCheckBox(tr("Mark the pilot holes"))
        self.marks.setToolTip(tr("Put the pilot holes for the screws or nails on the engrave "
                                 "layer, so you can drill them or let the laser mark them"))
        self.marks.setChecked(bool(s.batbox_marks))
        self.preview = BirdhousePreview()
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setToolTip(tr("How many parts there are and how wide the chamber is"))
        self.note = QLabel(tr("Use rough-sawn, untreated wood; hang it 3 to 5 m high in the "
                              "sun, facing south to west, with a free flight path below it."))
        self.note.setWordWrap(True)
        lay.addRow(tr("Inner width"), self.w)
        lay.addRow(tr("Height"), self.h)
        lay.addRow(tr("Chamber gap"), self.gap)
        lay.addRow(tr("Board thickness"), self.t)
        lay.addRow(tr("Landing board"), self.landing)
        lay.addRow(tr("Ventilation slot"), self.vent)
        lay.addRow(tr("Groove pitch"), self.pitch)
        lay.addRow("", self.marks)
        lay.addRow(tr("Preview"), self.preview)
        lay.addRow(self.info)
        lay.addRow(self.note)
        bb = QDialogButtonBox(QDialogButtonBox.Cancel)
        to_sheet = QPushButton(tr("On Worksheet"))
        to_sheet.setToolTip(tr("Put the flat parts on the worksheet and the grooves and the "
                               "pilot marks on the engrave layer, in the free place"))
        to_model = QPushButton(tr("In the model"))
        to_model.setToolTip(tr("Place the assembled box in the model, the way it hangs on "
                               "the wall"))
        bb.addButton(to_sheet, QDialogButtonBox.AcceptRole)
        bb.addButton(to_model, QDialogButtonBox.AcceptRole)
        bb.rejected.connect(self.reject)
        to_sheet.clicked.connect(lambda checked=False: self._choose(self.SHEET))
        to_model.clicked.connect(lambda checked=False: self._choose(self.MODEL))
        lay.addRow(bb)
        self.bb = bb
        self.to_sheet, self.to_model = to_sheet, to_model
        for sp in (self.w, self.h, self.gap, self.t, self.landing, self.vent, self.pitch):
            sp.valueChanged.connect(self._refresh)
        self._refresh()

    def _choose(self, mode):
        self.mode = mode
        self.accept()

    def options(self) -> dict:
        return {"w": round(self.w.value(), 3), "h": round(self.h.value(), 3),
                "gap": round(self.gap.value(), 3), "t": round(self.t.value(), 3),
                "landing": round(self.landing.value(), 3),
                "vent": round(self.vent.value(), 3), "pitch": round(self.pitch.value(), 3),
                "marks": bool(self.marks.isChecked()), "mode": self.mode}

    def _refresh(self, *_args):
        """The preview of the flat parts and the line under it."""
        o = self.options()
        try:
            made = bat_box.bat_box(o["w"], o["h"], o["gap"], o["t"], o["landing"], o["vent"],
                                   o["pitch"])
        except ValueError as e:                 # sizes that cannot work: say so
            self.preview.set_parts([], [])
            self.info.setStyleSheet(f"color: {theme.color('invalid')};")
            self.info.setText(str(e))
            self.to_sheet.setEnabled(False)
            self.to_model.setEnabled(False)
            return
        self.preview.set_parts([m["loop"] for m in made["cut"]],
                               [m["loop"] for m in made["engrave"]]
                               + [m["loop"] for m in made["marks"]])
        self.info.setStyleSheet("")
        self.to_sheet.setEnabled(True)
        self.to_model.setEnabled(True)
        self.info.setText(tr("{n} parts, chamber {g} mm")
                          .format(n=len(made["panels"]), g=f"{o['gap']:g}"))


class InsectHotelPreview(QWidget):
    """The front view of the assembled insect hotel, for the "Insect Hotel…" dialog.

    Every panel projected onto the plane of the front: the frame, the compartments, the
    bars of the grille and the holes of the bee blocks, the way the hotel looks in the
    garden when you stand in front of it.
    """

    MARGIN = 12
    SIDE = 250

    def __init__(self, parent=None):
        super().__init__(parent)
        self.panels = []
        self.setFixedSize(self.SIDE, self.SIDE)

    def set_parts(self, panels):
        """What to draw: the panels of `insect_hotel.insect_hotel`, or none."""
        self.panels = list(panels or ())
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#ffffff"))
        box = self.rect().adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        p.setPen(QPen(QColor("#c8c8c8")))
        p.drawRect(box)
        loops = []
        for panel in self.panels:
            pts = np.asarray(panel.placed(np.asarray(panel.points, dtype=float)), dtype=float)
            loops.append(pts[:, [0, 2]])
            for hole in getattr(panel, "holes", ()):
                q = np.asarray(panel.placed(np.asarray(hole, dtype=float)), dtype=float)
                loops.append(q[:, [0, 2]])
        if not loops or box.width() <= 0 or box.height() <= 0:
            p.setPen(QColor("#808080"))
            p.drawText(box, Qt.AlignCenter, tr("no parts yet"))
            return
        pts = np.vstack(loops)
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        w = max(float(hi[0] - lo[0]), 1e-6)
        h = max(float(hi[1] - lo[1]), 1e-6)
        scale = min(box.width() / w, box.height() / h)
        ox = box.x() + 0.5 * (box.width() - w * scale)
        oy = box.bottom() - 0.5 * (box.height() - h * scale)

        def point(xy):
            return QPointF(ox + (float(xy[0]) - float(lo[0])) * scale,
                           oy - (float(xy[1]) - float(lo[1])) * scale)

        p.setPen(QPen(QColor("#404040")))
        for q in loops:
            if len(q) < 2:
                continue
            path = QPainterPath(point(q[0]))
            for xy in q[1:]:
                path.lineTo(point(xy))
            path.closeSubpath()
            p.drawPath(path)


class InsectHotelDialog(QDialog):
    """The "Insect Hotel…" dialog: the sizes of a bug house for the garden.

    The hotel is a house-shaped frame with shelves and dividers inside, a bar grille in
    front and drilled-hole bee blocks in part of the compartments. The previews show the
    hotel from the front — the frame, the compartments, the bars, the bee blocks' holes —
    and the flat parts as they will be cut, the outlines in red and the pilot-hole marks
    in blue; the line under them says how many parts and compartments there are, or why
    the sizes cannot work. "On Worksheet" puts the parts on the cut layer (the marks on
    the engrave layer) in the free place, "In the model" places the assembled hotel.
    """

    SHEET = "sheet"
    MODEL = "model"

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.mode = self.SHEET
        self.setWindowTitle(tr("Insect Hotel"))
        s = win.settings
        lay = QFormLayout(self)
        self.form = lay

        def spin(lo, hi, value, step=0.5):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        def count(lo, hi, value):
            sp = QSpinBox()
            sp.setRange(lo, hi)
            sp.setValue(int(value))
            return sp

        self.w = spin(insect_hotel.WIDTH_MIN, insect_hotel.WIDTH_MAX, s.insecthotel_w, 5.0)
        self.w.setToolTip(tr("The width of the house"))
        self.h = spin(insect_hotel.HEIGHT_MIN, insect_hotel.HEIGHT_MAX, s.insecthotel_h, 5.0)
        self.h.setToolTip(tr("The height of the house at the ridge"))
        self.d = spin(insect_hotel.DEPTH_MIN, insect_hotel.DEPTH_MAX, s.insecthotel_d, 5.0)
        self.d.setToolTip(tr("The depth of the house"))
        self.t = spin(insect_hotel.THICKNESS_MIN, insect_hotel.THICKNESS_MAX, s.insecthotel_t)
        self.t.setToolTip(tr("Board thickness: thin plywood for the laser, thicker boards "
                             "for the mill"))
        self.pitch = spin(insect_hotel.PITCH_MIN, insect_hotel.PITCH_MAX,
                          s.insecthotel_pitch, 1.0)
        self.pitch.setSuffix(" °")
        self.pitch.setToolTip(tr("The degrees of the roof and of the gable of the back"))
        self.overhang = spin(insect_hotel.OVERHANG_MIN, insect_hotel.OVERHANG_MAX,
                             s.insecthotel_overhang, 5.0)
        self.overhang.setToolTip(tr("How far the roof reaches past the front edge of the "
                                    "house"))
        self.rows = count(insect_hotel.ROWS_MIN, insect_hotel.ROWS_MAX, s.insecthotel_rows)
        self.rows.setToolTip(tr("The rows of compartments, plus the gable above the top "
                                "shelf"))
        self.cols = count(insect_hotel.COLS_MIN, insect_hotel.COLS_MAX, s.insecthotel_cols)
        self.cols.setToolTip(tr("The columns of compartments"))
        self.bar_gap = spin(insect_hotel.BAR_GAP_MIN, insect_hotel.BAR_GAP_MAX,
                            s.insecthotel_bar_gap)
        self.bar_gap.setToolTip(tr("The space between the bars of the grille"))
        self.bee_cells = count(0, insect_hotel.ROWS_MAX * insect_hotel.COLS_MAX,
                               s.insecthotel_bee_cells)
        self.bee_cells.setToolTip(tr("How many compartments get a stack of drilled-hole "
                                     "bee blocks, the two bottom corners first"))
        self.marks = QCheckBox(tr("Mark the pilot holes"))
        self.marks.setToolTip(tr("Put the pilot holes for the screws on the engrave layer, "
                                 "so you can drill them or let the laser mark them"))
        self.marks.setChecked(bool(s.insecthotel_marks))
        self.preview = InsectHotelPreview()
        self.parts_preview = BirdhousePreview()
        pair = QHBoxLayout()
        pair.addWidget(self.preview)
        pair.addWidget(self.parts_preview)
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setToolTip(tr("How many parts and compartments there are"))
        self.note = QLabel(tr("Hang it in a sunny, sheltered spot facing south-east; fill "
                              "the open compartments with pine cones, straw or hollow "
                              "stems."))
        self.note.setWordWrap(True)
        lay.addRow(tr("Width"), self.w)
        lay.addRow(tr("Height"), self.h)
        lay.addRow(tr("Depth"), self.d)
        lay.addRow(tr("Board thickness"), self.t)
        lay.addRow(tr("Roof pitch"), self.pitch)
        lay.addRow(tr("Roof overhang"), self.overhang)
        lay.addRow(tr("Rows"), self.rows)
        lay.addRow(tr("Columns"), self.cols)
        lay.addRow(tr("Bar spacing"), self.bar_gap)
        lay.addRow(tr("Bee blocks"), self.bee_cells)
        lay.addRow("", self.marks)
        lay.addRow(tr("Preview"), pair)
        lay.addRow(self.info)
        lay.addRow(self.note)
        bb = QDialogButtonBox(QDialogButtonBox.Cancel)
        to_sheet = QPushButton(tr("On Worksheet"))
        to_sheet.setToolTip(tr("Put the flat parts on the worksheet and the pilot marks on "
                               "the engrave layer, in the free place"))
        to_model = QPushButton(tr("In the model"))
        to_model.setToolTip(tr("Place the assembled hotel in the model, the way it looks "
                               "in the garden"))
        bb.addButton(to_sheet, QDialogButtonBox.AcceptRole)
        bb.addButton(to_model, QDialogButtonBox.AcceptRole)
        bb.rejected.connect(self.reject)
        to_sheet.clicked.connect(lambda checked=False: self._choose(self.SHEET))
        to_model.clicked.connect(lambda checked=False: self._choose(self.MODEL))
        lay.addRow(bb)
        self.bb = bb
        self.to_sheet, self.to_model = to_sheet, to_model
        for sp in (self.w, self.h, self.d, self.t, self.pitch, self.overhang, self.bar_gap):
            sp.valueChanged.connect(self._refresh)
        for sp in (self.rows, self.cols, self.bee_cells):
            sp.valueChanged.connect(self._refresh)
        self._refresh()

    def _choose(self, mode):
        self.mode = mode
        self.accept()

    def options(self) -> dict:
        return {"w": round(self.w.value(), 3), "h": round(self.h.value(), 3),
                "d": round(self.d.value(), 3), "t": round(self.t.value(), 3),
                "pitch": round(self.pitch.value(), 3),
                "overhang": round(self.overhang.value(), 3),
                "rows": int(self.rows.value()), "cols": int(self.cols.value()),
                "bar_gap": round(self.bar_gap.value(), 3),
                "bee_cells": int(self.bee_cells.value()),
                "marks": bool(self.marks.isChecked()), "mode": self.mode}

    def _refresh(self, *_args):
        """The previews and the line under them."""
        o = self.options()
        try:
            made = insect_hotel.insect_hotel(o["w"], o["h"], o["d"], o["t"], o["pitch"],
                                             o["overhang"], o["rows"], o["cols"],
                                             o["bar_gap"], o["bee_cells"])
        except ValueError as e:                 # sizes that cannot work: say so
            self.preview.set_parts([])
            self.parts_preview.set_parts([], [])
            self.info.setStyleSheet(f"color: {theme.color('invalid')};")
            self.info.setText(str(e))
            self.to_sheet.setEnabled(False)
            self.to_model.setEnabled(False)
            return
        self.preview.set_parts(made["panels"])
        self.parts_preview.set_parts([m["loop"] for m in made["cut"]],
                                     [m["loop"] for m in made["marks"]])
        self.info.setStyleSheet("")
        self.to_sheet.setEnabled(True)
        self.to_model.setEnabled(True)
        self.info.setText(tr("{n} parts, {c} compartments")
                          .format(n=len(made["panels"]), c=len(made["cells"])))


class CabinetDialog(QDialog):
    """The "Cabinet…" dialog: a carcass from sheet material, glued and screwed.

    The two buttons at the bottom both do something with the sizes: "On Worksheet"
    puts the panels with their rabbets, holes and marks on the 2D worksheet and
    arranges them on the sheet, "Preview in 3D" puts the panels into the model. The
    cut list under the fields shows every panel of `cabinet.cut_list` and Copy puts
    it on the clipboard; an impossible size shows its reason and disables both
    buttons. The values are remembered in the settings, so the dialog starts where
    the user left them.

    **Front** says what closes the cabinet: nothing, doors or drawers. The fields of
    the front that is not chosen stay off, and with drawers the fixed shelves and their
    pin holes are left out - a drawer takes their place - while the line under the
    fields names the runners the boxes run on."""

    SHEET = "sheet"
    MODEL = "model"

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.mode = self.SHEET
        s = win.settings
        self.setWindowTitle(tr("Cabinet"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=0.5):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(2)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.w = spin(1.0, 5000.0, s.cabinet_width)
        self.h = spin(1.0, 5000.0, s.cabinet_height)
        self.d = spin(1.0, 5000.0, s.cabinet_depth)
        self.t = spin(cabinet.MIN_THICKNESS, cabinet.MAX_THICKNESS, s.cabinet_t, 0.5)
        self.t.setToolTip(tr("Thickness of the sheet the cabinet is cut from"))
        self.back = QComboBox()
        self.back.addItem(tr("inset (in a rabbet)"), "inset")
        self.back.addItem(tr("none (no back)"), "none")
        self.back.setCurrentIndex(max(0, self.back.findData(str(s.cabinet_back))))
        self.back.setToolTip(tr("The back closes the carcass, in a rabbet along its back edge"))
        self.back_t = spin(0.1, 40.0, s.cabinet_back_t, 0.5)
        self.back_t.setToolTip(tr("Thickness of the back; it must be thinner than the panels"))
        self.shelves = QSpinBox()
        self.shelves.setRange(0, cabinet.MAX_SHELVES)
        self.shelves.setValue(int(s.cabinet_shelves))
        self.shelves.setToolTip(tr("Fixed shelves between the two sides, evenly spaced"))
        self.pins = QCheckBox(tr("shelf-pin holes on the 32 mm system"))
        self.pins.setChecked(bool(s.cabinet_shelf_pins))
        self.pins.setToolTip(tr("Holes for shelf pins in the two columns 37 mm from the edges"))
        self.plinth = spin(0.0, cabinet.MAX_PLINTH, s.cabinet_plinth, 5.0)
        self.plinth.setToolTip(tr("A board under the bottom raises the cabinet off the floor"))
        self.joint = QComboBox()
        self.joint.addItem(tr("dowels (8 mm)"), "dowel")
        self.joint.addItem(tr("confirmat screws"), "screw")
        self.joint.setCurrentIndex(max(0, self.joint.findData(str(s.cabinet_joint))))
        self.joint.setToolTip(tr("How the boards are joined to the sides"))
        self.tool = spin(0.5, 50.0, s.cabinet_tool_d, 0.5)
        self.tool.setToolTip(tr("Diameter of the router bit; the cut and drill layers carry it"))
        self.front = QComboBox()
        self.front.addItem(tr("none (nothing in front)"), "none")
        self.front.addItem(tr("doors"), "doors")
        self.front.addItem(tr("drawers"), "drawers")
        self.front.setCurrentIndex(max(0, self.front.findData(str(s.cabinet_front))))
        self.front.setToolTip(tr("What closes the front of the cabinet"))
        self.doors = QSpinBox()
        self.doors.setRange(1, 2)
        self.doors.setValue(int(s.cabinet_doors) or (2 if s.cabinet_width > cabinet.TWO_DOORS
                                                     else 1))
        self.doors.setToolTip(tr("The number of doors: full overlay, on cup hinges"))
        self.drawers = QSpinBox()
        self.drawers.setRange(1, cabinet.MAX_DRAWERS)
        self.drawers.setValue(int(s.cabinet_drawers))
        self.drawers.setToolTip(tr("The number of drawers, of equal height"))
        self.front_t = spin(0.0, cabinet.MAX_THICKNESS, s.cabinet_front_t, 0.5)
        self.front_t.setToolTip(tr("Thickness of a door or of a drawer front; 0 takes the "
                                   "thickness of the panels"))
        self.drawer_t = spin(cabinet.MIN_THICKNESS, cabinet.MAX_THICKNESS, s.cabinet_drawer_t,
                             0.5)
        self.front_t.setSpecialValueText(tr("as the panels"))
        self.drawer_t.setToolTip(tr("Thickness of the box of a drawer"))
        lay.addRow(tr("Width"), self.w)
        lay.addRow(tr("Height"), self.h)
        lay.addRow(tr("Depth"), self.d)
        lay.addRow(tr("Material thickness"), self.t)
        lay.addRow(tr("Back"), self.back)
        lay.addRow(tr("Back thickness"), self.back_t)
        lay.addRow(tr("Fixed shelves"), self.shelves)
        lay.addRow("", self.pins)
        lay.addRow(tr("Front"), self.front)
        lay.addRow(tr("Doors"), self.doors)
        lay.addRow(tr("Drawers"), self.drawers)
        lay.addRow(tr("Front thickness"), self.front_t)
        lay.addRow(tr("Drawer box thickness"), self.drawer_t)
        lay.addRow(tr("Plinth"), self.plinth)
        lay.addRow(tr("Joint"), self.joint)
        lay.addRow(tr("Router bit"), self.tool)
        self.info = QLabel()
        self.info.setWordWrap(True)
        lay.addRow(self.info)
        self.cuts = QTableWidget(0, 6)
        self.cuts.setMinimumHeight(170)
        self.cuts.setHorizontalHeaderLabels((tr("Panel"), tr("Length"), tr("Width"),
                                             tr("Thickness"), tr("Count"), tr("Note")))
        self.cuts.verticalHeader().setVisible(False)
        self.cuts.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.cuts.setEditTriggers(QTableWidget.NoEditTriggers)
        for col, width in enumerate((110, 70, 70, 70, 40, 210)):
            self.cuts.setColumnWidth(col, width)
        self.cuts.horizontalHeader().setSectionResizeMode(5, QHeaderView.Stretch)
        lay.addRow(self.cuts)
        self.setMinimumWidth(640)
        b_copy = QPushButton(tr("Copy"))
        b_copy.setToolTip(tr("Put the cut list on the clipboard, with a tab between the "
                             "columns, so it is a table in a spreadsheet"))
        self.copy_note = note("")
        b_copy.clicked.connect(self._copy_cuts)
        row = QHBoxLayout()
        row.addWidget(b_copy)
        row.addWidget(self.copy_note, 1)
        lay.addRow(row)
        bb = QDialogButtonBox(QDialogButtonBox.Cancel)
        self.to_sheet = QPushButton(tr("On Worksheet"))
        self.to_sheet.setToolTip(tr("Cut the panels on the worksheet and arrange them on the "
                                    "sheet automatically"))
        self.to_model = QPushButton(tr("Preview in 3D"))
        self.to_model.setToolTip(tr("Put the panels into the model, the way the carcass looks"))
        bb.addButton(self.to_sheet, QDialogButtonBox.AcceptRole)
        bb.addButton(self.to_model, QDialogButtonBox.AcceptRole)
        bb.rejected.connect(self.reject)
        self.to_sheet.clicked.connect(lambda checked=False: self._choose(self.SHEET))
        self.to_model.clicked.connect(lambda checked=False: self._choose(self.MODEL))
        lay.addRow(bb)
        for widget in (self.w, self.h, self.d, self.t, self.back_t, self.shelves, self.plinth,
                       self.tool, self.doors, self.drawers, self.front_t, self.drawer_t):
            widget.valueChanged.connect(self._refresh)
        self.back.currentIndexChanged.connect(self._refresh)
        self.joint.currentIndexChanged.connect(self._refresh)
        self.front.currentIndexChanged.connect(self._front_changed)
        self.pins.toggled.connect(self._refresh)
        self._front_changed()

    def spec(self) -> cabinet.Spec:
        """The sizes of the fields as a `cabinet.Spec`."""
        return cabinet.Spec(width=round(self.w.value(), 6), height=round(self.h.value(), 6),
                            depth=round(self.d.value(), 6), t=round(self.t.value(), 6),
                            back=str(self.back.currentData()),
                            back_t=round(self.back_t.value(), 6),
                            shelves=int(self.shelves.value()),
                            shelf_pins=self.pins.isChecked(),
                            plinth=round(self.plinth.value(), 6),
                            joint=str(self.joint.currentData()),
                            tool_d=round(self.tool.value(), 6),
                            front=str(self.front.currentData()),
                            doors=int(self.doors.value()),
                            drawers=int(self.drawers.value()),
                            front_t=round(self.front_t.value(), 6),
                            drawer_t=round(self.drawer_t.value(), 6))

    def _front_changed(self, *_args):
        """Which of the fields of the front belong to the front that is chosen."""
        front = str(self.front.currentData())
        self.doors.setEnabled(front == "doors")
        self.drawers.setEnabled(front == "drawers")
        self.front_t.setEnabled(front != "none")
        self.drawer_t.setEnabled(front == "drawers")
        self.shelves.setEnabled(front != "drawers")
        self.pins.setEnabled(front != "drawers")
        self._refresh()

    def _rows(self) -> list:
        """The cut list of the current fields; `ValueError` for an impossible carcass."""
        return cabinet.cut_list(self.spec())

    def _choose(self, mode):
        self.mode = mode
        self.accept()

    def _refresh(self, *_args):
        try:
            rows = self._rows()
        except ValueError as e:
            self.info.setText(str(e))
            self.cuts.setRowCount(0)
            self.to_sheet.setEnabled(False)
            self.to_model.setEnabled(False)
            return
        self.to_sheet.setEnabled(True)
        self.to_model.setEnabled(True)
        text = tr("Cabinet of {w:g} × {d:g} × {h:g} mm, {n} panels.").format(
            w=self.w.value(), d=self.d.value(), h=self.h.value(), n=len(rows))
        front = str(self.front.currentData())
        if front == "doors":
            text += " " + tr("Doors on cup hinges, closed in front of the carcass.")
        elif front == "drawers":
            text += " " + tr("Drawers on {d:g} mm runners; the fixed shelves are left out.") \
                .format(d=cabinet.runner_length(self.spec()))
        self.info.setText(text)
        self.cuts.setRowCount(len(rows))
        for r, row in enumerate(rows):
            for c, key in enumerate(("name", "length", "width", "thickness", "count", "notes")):
                value = cabinet.panel_label(row[key]) if key == "name" else row[key]
                text = f"{value:g}" if isinstance(value, float) else str(value)
                self.cuts.setItem(r, c, QTableWidgetItem(text))

    def _copy_cuts(self):
        """Copy: the cut list on the clipboard, a tab between the columns."""
        try:
            rows = self._rows()
        except ValueError as e:
            self.info.setText(str(e))
            return
        head = (tr("Panel"), tr("Length"), tr("Width"), tr("Thickness"), tr("Count"), tr("Note"))
        lines = ["\t".join(head)]
        for row in rows:
            lines.append("\t".join(cabinet.panel_label(row[key]) if key == "name"
                                   else str(row[key]) for key in
                                   ("name", "length", "width", "thickness", "count", "notes")))
        QApplication.clipboard().setText("\n".join(lines))
        self.copy_note.setText(tr("the cut list is on the clipboard"))

    def options(self) -> dict:
        return {**vars(self.spec()), "mode": self.mode}


class LivingHingeDialog(QDialog):
    """The "Living Hinge…" dialog: the slits of a bendable cut in plywood.

    A living hinge is a field of straight slits in a panel: the laser cuts them full
    through and the panel bends there. The values are the same for the same plywood, so
    the dialog starts where the user left them (Settings) and remembers the new ones.
    The direction says around which axis the panel has to bend: with slits along Y the
    hinge is a vertical line in the drawing and the panel bends around a vertical axis.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Living Hinge"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=0.5):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(2)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.slit = spin(5.0, 100.0, s.hinge_slit, 1.0)
        self.slit.setToolTip(tr("Length of one slit; the longer the slits, the easier the "
                                "panel bends"))
        self.gap = spin(1.0, 20.0, s.hinge_gap, 0.5)
        self.gap.setToolTip(tr("Width of the material between two slits; too thin and it "
                               "tears out"))
        self.pitch = spin(0.5, 10.0, s.hinge_pitch, 0.5)
        self.pitch.setToolTip(tr("Distance from one column of slits to the next"))
        self.margin = spin(0.0, 20.0, s.hinge_margin, 0.5)
        self.margin.setToolTip(tr("Material that stays free of slits along the edge, so the "
                                  "pattern cannot cut the panel loose"))
        self.vertical = QComboBox()
        self.vertical.addItem(tr("Bend around a vertical axis"), True)
        self.vertical.addItem(tr("Bend around a horizontal axis"), False)
        self.vertical.setCurrentIndex(0 if s.hinge_vertical else 1)
        lay.addRow(tr("Slit length"), self.slit)
        lay.addRow(tr("Bridge"), self.gap)
        lay.addRow(tr("Column spacing"), self.pitch)
        lay.addRow(tr("Edge margin"), self.margin)
        lay.addRow(tr("Direction"), self.vertical)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)

    def options(self) -> dict:
        return {"slit": round(self.slit.value(), 6), "gap": round(self.gap.value(), 6),
                "pitch": round(self.pitch.value(), 6), "margin": round(self.margin.value(), 6),
                "vertical": bool(self.vertical.currentData())}


class VentPatternDialog(QDialog):
    """The "Vent Pattern…" dialog: the holes of a grille or a speaker cover.

    Hexagons and circles stand on a triangular grid, `web` millimetres of material between
    two neighbours; Voronoi cells scatter their seeds over the contour, the same scatter
    for the same seed, and slots are long holes in rows that alternate half a slot; in all
    of them only holes that lie whole inside the contour survive the edge margin.
    Hexagons pack tightest, circles are the classic speaker cover; the values depend on the
    project and the machine, so the dialog starts where the user left them (Settings) and
    remembers the new ones.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Vent Pattern"))
        lay = QFormLayout(self)
        intro = QLabel(tr("Fills the selected closed contour with a pattern of holes, for "
                          "a ventilation grille or a speaker cover. The holes go on the cut "
                          "layer."))
        intro.setWordWrap(True)
        lay.addRow(intro)

        def spin(lo, hi, value, step=0.5):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(2)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.shape = QComboBox()
        self.shape.addItem(tr("Hexagons"), "hex")
        self.shape.addItem(tr("Circles"), "round")
        self.shape.addItem(tr("Voronoi cells"), "voronoi")
        self.shape.addItem(tr("Slots"), "slots")
        self.shape.setCurrentIndex(max(0, self.shape.findData(s.vent_shape)))
        self.shape.setToolTip(tr("Hexagons pack tightest in the material, circles are the "
                                 "classic speaker cover, Voronoi cells fill the panel like "
                                 "a mosaic and slots are the long holes of a machine guard"))
        self.size = spin(1.0, 50.0, s.vent_size, 1.0)
        self.size.setToolTip(tr("Width of one hole: across the flats for a hexagon, the "
                                "diameter of a circle, the width of a slot"))
        self.web = spin(0.5, 20.0, s.vent_web, 0.5)
        self.web.setToolTip(tr("Width of the material between two holes; too thin and it "
                               "warps or tears out"))
        self.margin = spin(0.0, 50.0, s.vent_margin, 0.5)
        self.margin.setToolTip(tr("Material that stays free of holes along the edge, so the "
                                  "grille keeps its place in the panel"))
        self.seed = QSpinBox()
        self.seed.setRange(1, 999999)
        self.seed.setValue(int(s.vent_seed))
        self.seed.setToolTip(tr("The draw of the scatter: the same seed gives the same "
                                "pattern, so a pattern can be made again exactly"))
        shuffle = QPushButton(tr("Shuffle"))
        shuffle.setToolTip(tr("Pick a new seed at random, for a different draw"))
        shuffle.clicked.connect(lambda: self.seed.setValue(
            random.randint(self.seed.minimum(), self.seed.maximum())))
        seedbox = QWidget()
        seedrow = QHBoxLayout(seedbox)
        seedrow.setContentsMargins(0, 0, 0, 0)
        seedrow.addWidget(self.seed, 1)
        seedrow.addWidget(shuffle)
        self.slotlen = QSpinBox()
        self.slotlen.setRange(0, 500)
        self.slotlen.setSuffix(" mm")
        self.slotlen.setSpecialValueText(tr("Automatic"))
        self.slotlen.setValue(int(round(s.vent_slot_length)) if s.vent_slot_length > 0 else 0)
        self.slotlen.setToolTip(tr("Length of a slot from end to end; automatic is four "
                                   "times the width of the hole"))
        self.angle = QComboBox()
        self.angle.addItem(tr("0°"), 0.0)
        self.angle.addItem(tr("45°"), 45.0)
        self.angle.addItem(tr("90°"), 90.0)
        self.angle.setCurrentIndex(max(0, self.angle.findData(float(s.vent_angle))))
        self.angle.setToolTip(tr("Turn the rows of slots; the slots keep their length along "
                                 "the turn, so 90° stands the rows upright"))
        lay.addRow(tr("Shape"), self.shape)
        lay.addRow(tr("Hole size"), self.size)
        lay.addRow(tr("Web"), self.web)
        lay.addRow(tr("Edge margin"), self.margin)
        lay.addRow(tr("Seed"), seedbox)
        lay.addRow(tr("Slot length"), self.slotlen)
        lay.addRow(tr("Angle"), self.angle)

        def sync(_=None):
            key = self.shape.currentData()
            lay.setRowVisible(seedbox, key == "voronoi")
            lay.setRowVisible(self.slotlen, key == "slots")
            lay.setRowVisible(self.angle, key == "slots")

        self.shape.currentIndexChanged.connect(sync)
        sync()
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)

    def options(self) -> dict:
        key = str(self.shape.currentData())
        return {"shape": key, "size": round(self.size.value(), 6),
                "web": round(self.web.value(), 6), "margin": round(self.margin.value(), 6),
                "seed": int(self.seed.value()),
                "slot_length": float(self.slotlen.value()) if key == "slots" else 0.0,
                "angle": float(self.angle.currentData()) if key == "slots" else 0.0}


class FitTestDialog(QDialog):
    """The "Fit Test…" dialog: the slots of a press-fit test for the sheet in use.

    A fit test is a comb of slots, one per offset on the thickness of the sheet: the user
    cuts it from the same plywood, pushes an offcut in every slot and keeps the offset of
    the slot that holds best. That offset comes back in the kerf and the finger width of a
    box, so the dialog starts at the last values (Settings) and remembers the new ones.
    The thickness is not remembered: it is a property of the sheet on the table, and the
    worksheet already knows that.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Fit Test"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=0.5):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(2)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.t = spin(0.5, 20.0, win.doc.sheet.sheet_thickness or boxgen.DEFAULT_THICKNESS, 0.5)
        self.t.setToolTip(tr("Thickness of the sheet you are cutting"))
        self.first = spin(-1.0, 0.0, s.fit_test_first, 0.05)
        self.first.setToolTip(tr("Offset of the first slot: a negative offset makes a slot "
                                 "tighter than the sheet"))
        self.step = spin(0.02, 0.5, s.fit_test_step, 0.05)
        self.step.setToolTip(tr("How much wider every next slot is than the one before it"))
        self.count = QSpinBox()
        self.count.setRange(2, 10)
        self.count.setValue(s.fit_test_count)
        self.count.setToolTip(tr("Number of slots, narrow on the left and wide on the right"))
        lay.addRow(tr("Sheet thickness"), self.t)
        lay.addRow(tr("First offset"), self.first)
        lay.addRow(tr("Step"), self.step)
        lay.addRow(tr("Number of slots"), self.count)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)

    def options(self) -> dict:
        return {"t": round(self.t.value(), 6), "first": round(self.first.value(), 6),
                "step": round(self.step.value(), 6), "count": int(self.count.value())}


class MaterialTestDialog(QDialog):
    """The "Material Test…" dialog: a grid of squares, one per power and speed.

    What power and what speed a material takes depends on the material, on the laser and on
    the lens, and the only honest answer is a test on a scrap of that material: so Volura
    lays a grid of squares over the range you ask for, the power rising from left to right
    and the speed from bottom to top, every square on a layer of its own. The dialog shows
    how many squares that is, how big the grid comes out and roughly how long it burns, and
    it starts where the user left it (Settings) and remembers the new values.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Material Test"))
        lay = QFormLayout(self)

        def percent(value):
            sp = QDoubleSpinBox()
            sp.setRange(0.0, 100.0)
            sp.setDecimals(1)
            sp.setSingleStep(5.0)
            sp.setSuffix(" %")
            sp.setValue(float(value))
            return sp

        def millimetres(lo, hi, value, step):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(2)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        def per_second(value):
            sp = QDoubleSpinBox()
            sp.setRange(0.1, 1000.0)
            sp.setDecimals(1)
            sp.setSingleStep(5.0)
            sp.setSuffix(" mm/s")
            sp.setValue(float(value))
            return sp

        def count(value):
            sp = QSpinBox()
            sp.setRange(2, material_test.MAX_CELLS)
            sp.setValue(int(value))
            return sp

        self.kind = QComboBox()
        self.kind.addItem(tr("Engrave (filled squares)"), "engrave")
        self.kind.addItem(tr("Cut (outlines)"), "cut")
        self.kind.setCurrentIndex(1 if str(s.material_test_kind) == "cut" else 0)
        self.kind.setToolTip(tr("Filled squares show how dark a fill burns; outlines show "
                                "whether the beam cuts through"))
        self.power_from = percent(s.material_test_power_from)
        self.power_from.setToolTip(tr("Power of the squares on the left"))
        self.power_to = percent(s.material_test_power_to)
        self.power_to.setToolTip(tr("Power of the squares on the right"))
        self.speed_from = per_second(s.material_test_speed_from)
        self.speed_from.setToolTip(tr("Speed of the squares at the bottom"))
        self.speed_to = per_second(s.material_test_speed_to)
        self.speed_to.setToolTip(tr("Speed of the squares at the top"))
        self.cols = count(s.material_test_cols)
        self.cols.setToolTip(tr("Columns of squares: the power rises from left to right"))
        self.rows = count(s.material_test_rows)
        self.rows.setToolTip(tr("Rows of squares: the speed rises from bottom to top"))
        self.cell = millimetres(material_test.MIN_CELL, 200.0, s.material_test_cell, 1.0)
        self.cell.setToolTip(tr("Width of one square"))
        self.gap = millimetres(0.0, 50.0, s.material_test_gap, 0.5)
        self.gap.setToolTip(tr("Space between two squares"))
        self.passes = QSpinBox()
        self.passes.setRange(1, 10)
        self.passes.setValue(int(s.material_test_passes))
        self.passes.setToolTip(tr("How often the beam runs over every square"))
        self.note = QLabel()
        self.note.setToolTip(tr("How big the grid is and how long the run takes"))

        for widget in (self.power_from, self.power_to, self.speed_from, self.speed_to,
                       self.cols, self.rows, self.cell, self.gap, self.passes):
            widget.valueChanged.connect(self.refresh)
        self.kind.currentIndexChanged.connect(self.refresh)

        lay.addRow(tr("Kind"), self.kind)
        lay.addRow(tr("Power from"), self.power_from)
        lay.addRow(tr("Power to"), self.power_to)
        lay.addRow(tr("Speed from"), self.speed_from)
        lay.addRow(tr("Speed to"), self.speed_to)
        lay.addRow(tr("Columns"), self.cols)
        lay.addRow(tr("Rows"), self.rows)
        lay.addRow(tr("Square size"), self.cell)
        lay.addRow(tr("Gap"), self.gap)
        lay.addRow(tr("Passes"), self.passes)
        lay.addRow("", self.note)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)
        self.refresh()

    def options(self) -> dict:
        return {"kind": str(self.kind.currentData()),
                "power_from": round(self.power_from.value(), 3),
                "power_to": round(self.power_to.value(), 3),
                "speed_from": round(self.speed_from.value(), 3),
                "speed_to": round(self.speed_to.value(), 3),
                "cols": int(self.cols.value()), "rows": int(self.rows.value()),
                "cell": round(self.cell.value(), 3), "gap": round(self.gap.value(), 3),
                "passes": int(self.passes.value())}

    def refresh(self, *_):
        """How many squares, how big the grid and how long it burns, as the fields stand."""
        try:
            made = material_test.of(self.options())
            drawing = material_test.test_drawing(made)
        except ValueError as e:                 # a field the test does not take: say so
            self.note.setText(str(e))
            return
        box = drawing.bounds()
        loc = QLocale()                         # 49,5 in Dutch, like the spin boxes
        self.note.setText(tr("{n} squares, {w} × {h} mm, about {t} to burn").format(
            n=len(made["cells"]), w=loc.toString(box[2] - box[0], "f", 1),
            h=loc.toString(box[3] - box[1], "f", 1),
            t=fmt_time(material_test.burn_seconds(drawing))))


class JigsawPreview(QWidget):
    """The cut lines of a puzzle as they will be cut, for the "Jigsaw Puzzle…" dialog."""

    MARGIN = 10

    def __init__(self, parent=None):
        super().__init__(parent)
        self.border = None
        self.lines = []
        self.setMinimumSize(260, 190)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_puzzle(self, made):
        """What to draw: the border of the puzzle (None over a shape) and its inner lines."""
        self.border = None if made is None else made["border"]
        self.lines = [] if made is None else list(made["edges"])
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#ffffff"))
        box = self.rect().adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        p.setPen(QPen(QColor("#c8c8c8")))
        p.drawRect(box)
        lines = ([self.border] if self.border is not None else []) + list(self.lines)
        if not lines or box.width() <= 0 or box.height() <= 0:
            p.setPen(QColor("#808080"))
            p.drawText(box, Qt.AlignCenter, tr("no cut lines"))
            return
        pts = np.vstack([np.asarray(q, dtype=float) for q in lines])
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        w = max(float(hi[0] - lo[0]), 1e-6)
        h = max(float(hi[1] - lo[1]), 1e-6)
        scale = min(box.width() / w, box.height() / h)
        ox = box.x() + 0.5 * (box.width() - w * scale)
        oy = box.bottom() - 0.5 * (box.height() - h * scale)

        def point(xy):
            return QPointF(ox + (float(xy[0]) - float(lo[0])) * scale,
                           oy - (float(xy[1]) - float(lo[1])) * scale)

        for q in ([self.border] if self.border is not None else []):
            pen = QPen(QColor("#808080"))
            pen.setWidthF(1.0)
            p.setPen(pen)
            p.drawPolygon(QPolygonF([point(xy) for xy in np.asarray(q, dtype=float)]))
        pen = QPen(QColor("#d23b3b"))
        pen.setWidthF(1.2)
        p.setPen(pen)
        for q in self.lines:
            q = np.asarray(q, dtype=float)
            if len(q) < 2:
                continue
            line = QPainterPath(point(q[0]))
            for xy in q[1:]:
                line.lineTo(point(xy))
            p.drawPath(line)


class JigsawDialog(QDialog):
    """The "Jigsaw Puzzle…" dialog: the cut lines of a puzzle for the laser.

    A photo engraved on plywood becomes a puzzle when the lines of the pieces run over
    it: the grid lies over a rectangle of the size you give or over a selected closed
    shape, every inner edge is cut once and over a shape the shape itself stays as it is
    on the worksheet. The knobs, the jitter and the seed decide how the puzzle looks, so
    the dialog redraws a small preview on every change and remembers the last settings.
    """

    KNOBS = (("Small", 0.18), ("Normal", 0.22), ("Large", 0.26))

    def __init__(self, win, shapes=None):
        super().__init__(win)
        s = win.settings
        self.shapes = list(shapes or ())
        self.setWindowTitle(tr("Jigsaw Puzzle"))
        lay = QFormLayout(self)

        self.over = QComboBox()
        if self.shapes:
            self.over.addItem(tr("A selected shape"), "shape")
        self.over.addItem(tr("A rectangle"), "rect")
        if str(s.jigsaw_over) == "shape" and self.shapes:
            self.over.setCurrentIndex(0)
        self.over.setToolTip(tr("Over a shape the outline of that shape is the border of the "
                                "puzzle and stays as it is"))
        self.over.currentIndexChanged.connect(self.refresh)

        def size(value):
            sp = QDoubleSpinBox()
            sp.setRange(10.0, 2000.0)
            sp.setDecimals(1)
            sp.setSingleStep(1.0)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.width = size(s.jigsaw_width)
        self.width.setToolTip(tr("Width of the puzzle"))
        self.height = size(s.jigsaw_height)
        self.height.setToolTip(tr("Height of the puzzle"))
        self.rows = QSpinBox()
        self.rows.setRange(2, jigsaw.MAX_LINES)
        self.rows.setValue(int(s.jigsaw_rows))
        self.rows.setToolTip(tr("Rows of pieces, counted from the bottom up"))
        self.cols = QSpinBox()
        self.cols.setRange(2, jigsaw.MAX_LINES)
        self.cols.setValue(int(s.jigsaw_cols))
        self.cols.setToolTip(tr("Columns of pieces, counted from the left"))
        self.rows.valueChanged.connect(self.refresh)
        self.cols.valueChanged.connect(self.refresh)
        self.width.valueChanged.connect(self.refresh)
        self.height.valueChanged.connect(self.refresh)

        self.note = QLabel()
        self.note.setToolTip(tr("The size of one piece of the puzzle"))

        self.knob = QComboBox()
        for name, value in self.KNOBS:
            self.knob.addItem(tr(name), value)
        want = float(s.jigsaw_knob)
        self.knob.setCurrentIndex(min(range(len(self.KNOBS)),
                                      key=lambda i: abs(self.KNOBS[i][1] - want)))
        self.knob.setToolTip(tr("How big the knob of an edge is, as a fraction of that edge"))
        self.knob.currentIndexChanged.connect(self.refresh)

        self.jitter = QDoubleSpinBox()
        self.jitter.setRange(0.0, 0.3)
        self.jitter.setDecimals(2)
        self.jitter.setSingleStep(0.05)
        self.jitter.setValue(float(s.jigsaw_jitter))
        self.jitter.setToolTip(tr("How much every knob moves along its edge, varies in size and "
                                  "bends the straight parts: 0 gives identical knobs"))
        self.jitter.valueChanged.connect(self.refresh)

        self.seed = QSpinBox()
        self.seed.setRange(1, 999999)
        self.seed.setValue(int(s.jigsaw_seed))
        self.seed.setToolTip(tr("The knobs of the same seed are the same every time"))
        self.seed.valueChanged.connect(self.refresh)
        self.new_seed = QPushButton(tr("New Pattern"))
        self.new_seed.setToolTip(tr("Another set of knobs"))
        self.new_seed.clicked.connect(self._new_pattern)
        seed_row = QHBoxLayout()
        seed_row.addWidget(self.seed)
        seed_row.addWidget(self.new_seed)
        seed_row.addStretch(1)

        self.preview = JigsawPreview()

        lay.addRow(tr("Over"), self.over)
        lay.addRow(tr("Width"), self.width)
        lay.addRow(tr("Height"), self.height)
        lay.addRow(tr("Rows"), self.rows)
        lay.addRow(tr("Columns"), self.cols)
        lay.addRow("", self.note)
        lay.addRow(tr("Knob size"), self.knob)
        lay.addRow(tr("Jitter"), self.jitter)
        lay.addRow(tr("Seed"), seed_row)
        lay.addRow(tr("Preview"), self.preview)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)
        self.refresh()

    def _new_pattern(self):
        """Another set of knobs: a new seed, and the preview with it."""
        self.seed.setValue(random.randint(1, 999999))

    def loops(self) -> list:
        """The loops of the selected shape the puzzle can be laid over."""
        return [np.asarray(p.pts, dtype=float) for p in self.shapes]

    def options(self) -> dict:
        return {"over": str(self.over.currentData()),
                "width": round(self.width.value(), 3), "height": round(self.height.value(), 3),
                "rows": int(self.rows.value()), "cols": int(self.cols.value()),
                "knob": float(self.knob.currentData()),
                "jitter": round(self.jitter.value(), 3), "seed": int(self.seed.value())}

    def refresh(self, *_):
        """The preview and the size of a piece of the puzzle of the settings as they are."""
        shape = str(self.over.currentData()) == "shape"
        self.width.setEnabled(not shape)
        self.height.setEnabled(not shape)
        made, note = self._made()
        self.preview.set_puzzle(made)
        self.note.setText(note)

    def _made(self):
        """The puzzle of the current settings, or the text that says why there is none."""
        o = self.options()
        try:
            if o["over"] == "shape":
                loops = self.loops()
                pts = np.vstack(loops)
                made = jigsaw.clip(jigsaw.puzzle(float(pts[:, 0].max() - pts[:, 0].min()),
                                                 float(pts[:, 1].max() - pts[:, 1].min()),
                                                 o["rows"], o["cols"], o["seed"], o["knob"],
                                                 o["jitter"]), loops)
            else:
                made = jigsaw.puzzle(o["width"], o["height"], o["rows"], o["cols"], o["seed"],
                                     o["knob"], o["jitter"])
        except ValueError as e:                 # too many pieces for the size: say so
            return None, str(e)
        loc = QLocale()                         # 49,5 in Dutch, like the spin boxes
        note = tr("{w} × {h} mm per piece").format(
            w=loc.toString(made['width'] / made['cols'], "f", 1),
            h=loc.toString(made['height'] / made['rows'], "f", 1))
        return made, note


class PuzzlePreview(QWidget):
    """The puzzle as it will be cut, for the "Puzzle…" dialog.

    The loops filled with the colour of plywood with their cut lines stroked over them in
    red: the assembled view shows how the pieces lie in the tray, the flat one what the
    laser gets - the pieces, the tray frame with its opening and the base plate side by
    side, laid out as `puzzles.puzzle_job` lays them.
    """

    MARGIN = 10

    def __init__(self, parent=None):
        super().__init__(parent)
        self.fills = []
        self.outlines = []
        self.setMinimumSize(170, 150)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_puzzle(self, fills, outlines):
        """What to draw: the loops filled as wood and the loops stroked as cut lines."""
        self.fills = list(fills or ())
        self.outlines = list(outlines or ())
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#ffffff"))
        box = self.rect().adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        p.setPen(QPen(QColor("#c8c8c8")))
        p.drawRect(box)
        loops = list(self.fills) + list(self.outlines)
        if not loops or box.width() <= 0 or box.height() <= 0:
            p.setPen(QColor("#808080"))
            p.drawText(box, Qt.AlignCenter, tr("no puzzle"))
            return
        pts = np.vstack([np.asarray(q, dtype=float) for q in loops])
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        w = max(float(hi[0] - lo[0]), 1e-6)
        h = max(float(hi[1] - lo[1]), 1e-6)
        scale = min(box.width() / w, box.height() / h)
        ox = box.x() + 0.5 * (box.width() - w * scale)
        oy = box.bottom() - 0.5 * (box.height() - h * scale)

        def point(xy):
            return QPointF(ox + (float(xy[0]) - float(lo[0])) * scale,
                           oy - (float(xy[1]) - float(lo[1])) * scale)

        def poly(loop):
            return QPolygonF([point(xy) for xy in np.asarray(loop, dtype=float)])

        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(QColor("#dcb98a")))               # the plywood of the pieces
        for q in self.fills:
            p.drawPolygon(poly(q))
        pen = QPen(QColor("#d23b3b"))
        pen.setWidthF(1.0)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        for q in loops:
            p.drawPolygon(poly(q))


class PuzzleDialog(QDialog):
    """The "Puzzle…" dialog: a wooden puzzle for the laser.

    A tangram of the seven classic pieces from a square, the twelve free pentominoes or
    the letters of a name as solid pieces that stand in a tray, each with a tray and a
    base plate so the pieces have a floor and the puzzle becomes a box that holds them.
    The dialog shows the pieces as they lie in the tray and the flat parts on every
    change, says how many pieces the puzzle has and how big it is, and remembers the
    last settings.
    """

    KINDS = ((tr("Tangram"), "tangram"), (tr("Pentominoes"), "pentomino"),
             (tr("Name puzzle"), "name"))
    #: mm, the height of the letters of a name puzzle the spin box allows
    HEIGHT_MIN, HEIGHT_MAX = 10.0, 300.0

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Puzzle"))
        lay = QFormLayout(self)
        self.form = lay

        def millimetres(lo, hi, value, step=1.0, decimals=1):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(decimals)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.kind = QComboBox()
        for label, key in self.KINDS:
            self.kind.addItem(label, key)
        self.kind.setCurrentIndex(max(0, self.kind.findData(str(s.puzzle_kind))))
        self.kind.setToolTip(tr("A tangram of seven pieces from a square, the twelve "
                                "pentominoes or the letters of a name"))

        self.size = millimetres(puzzles.SIZE_MIN, puzzles.SIZE_MAX, s.puzzle_size, 5.0)
        self.size.setToolTip(tr("The side of the square of the tangram"))
        self.size.valueChanged.connect(self.refresh)

        self.unit = millimetres(puzzles.UNIT_MIN, puzzles.UNIT_MAX, s.puzzle_unit)
        self.unit.setToolTip(tr("The side of one cell of a pentomino"))
        self.unit.valueChanged.connect(self.refresh)

        self.tray = QComboBox()
        for key in puzzles.TRAY_KEYS:
            self.tray.addItem(key, key)
        self.tray.setCurrentIndex(max(0, self.tray.findData(str(s.puzzle_tray))))
        self.tray.setToolTip(tr("The cells of the tray of the pentomino set"))
        self.tray.currentIndexChanged.connect(self.refresh)

        self.name = QLineEdit(str(s.puzzle_name))
        self.name.setToolTip(tr("The letters of the name puzzle, spaces are gaps"))
        self.name.textChanged.connect(self.refresh)

        self.height = millimetres(self.HEIGHT_MIN, self.HEIGHT_MAX, s.puzzle_height, 5.0)
        self.height.setToolTip(tr("The height of the letters of the name"))
        self.height.valueChanged.connect(self.refresh)

        self.family = QFontComboBox()
        if str(s.puzzle_family):
            self.family.setCurrentFont(QFont(str(s.puzzle_family)))
        self.family.setToolTip(tr("The font of the letters of the name"))
        self.family.currentFontChanged.connect(self.refresh)

        self.fit = millimetres(0.0, 1.0, s.puzzle_fit, 0.05, decimals=2)
        self.fit.setToolTip(tr("The play a piece has in its pocket of the tray"))
        self.fit.valueChanged.connect(self.refresh)

        self.tray_on = QCheckBox(tr("With a tray and a base"))
        self.tray_on.setToolTip(tr("Cut a frame plate with the pockets or the opening and a "
                                   "base plate, glued under it, so the pieces stand in a box"))
        self.tray_on.setChecked(bool(s.puzzle_tray_on))
        self.tray_on.toggled.connect(self.refresh)

        self.assembled = PuzzlePreview()
        self.flat = PuzzlePreview()
        views = QHBoxLayout()
        views.addWidget(self.assembled)
        views.addWidget(self.flat)

        self.info = QLabel()
        self.info.setToolTip(tr("How many pieces the puzzle has and how big it comes to"))

        lay.addRow(tr("Kind"), self.kind)
        lay.addRow(tr("Size"), self.size)
        lay.addRow(tr("Unit"), self.unit)
        lay.addRow(tr("Tray size"), self.tray)
        lay.addRow(tr("Name"), self.name)
        lay.addRow(tr("Letter height"), self.height)
        lay.addRow(tr("Font"), self.family)
        lay.addRow(tr("Fit"), self.fit)
        lay.addRow(self.tray_on)
        lay.addRow(tr("Assembled"), self.assembled)
        lay.addRow(tr("Flat parts"), self.flat)
        lay.addRow(self.info)
        self.bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.bb.accepted.connect(self.accept)
        self.bb.rejected.connect(self.reject)
        lay.addRow(self.bb)
        self.kind.currentIndexChanged.connect(self.refresh)
        self.refresh()

    def options(self) -> dict:
        return {"kind": str(self.kind.currentData()),
                "size": round(self.size.value(), 3), "unit": round(self.unit.value(), 3),
                "tray": str(self.tray.currentData()), "name": self.name.text(),
                "height": round(self.height.value(), 3),
                "family": self.family.currentFont().family(),
                "fit": round(self.fit.value(), 3), "tray_on": bool(self.tray_on.isChecked())}

    def _letters(self):
        """The `letters(text, height)` callable of the chosen font, for the name puzzle."""
        family = self.family.currentFont().family()

        def letters(text, height):
            return fonts.text_loops(str(text), family, float(height))

        return letters

    def piece_count(self) -> int:
        """How many pieces the puzzle of the settings as they are has."""
        kind = str(self.kind.currentData())
        if kind == "tangram":
            return 7
        if kind == "pentomino":
            return len(puzzles.PENTOMINO_NAMES)
        return sum(1 for ch in self.name.text() if ch.strip())

    def refresh(self, *_):
        """The fields of the kind that is chosen, the two previews and the line under them."""
        kind = str(self.kind.currentData())
        # the whole row - label and field - so no label of another kind is left behind
        self.form.setRowVisible(self.size, kind == "tangram")
        for widget in (self.unit, self.tray):
            self.form.setRowVisible(widget, kind == "pentomino")
        for widget in (self.name, self.height, self.family):
            self.form.setRowVisible(widget, kind == "name")
        o = self.options()
        try:
            made = puzzles.puzzle_job(kind=o["kind"], size=o["size"], unit=o["unit"],
                                      tray=o["tray"], name=o["name"], height=o["height"],
                                      fit=o["fit"], letters=self._letters(),
                                      tray_on=o["tray_on"])
            fills, outlines = self._assembled(kind, o)
        except ValueError as e:                 # a name that falls apart: say so
            self.assembled.set_puzzle([], [])
            self.flat.set_puzzle([], [])
            self.info.setStyleSheet(f"color: {theme.color('invalid')};")
            self.info.setText(str(e))
            self.bb.button(QDialogButtonBox.Ok).setEnabled(False)
            return
        n = self.piece_count()
        cut = made["cut"]
        self.flat.set_puzzle(cut[:n], cut[n:])
        self.assembled.set_puzzle(fills, outlines)
        self.info.setStyleSheet("")
        self.bb.button(QDialogButtonBox.Ok).setEnabled(True)
        w, h = made["size"]
        self.info.setText(tr("{n} pieces, {w} x {h} mm").format(n=n, w=f"{w:g}", h=f"{h:g}"))

    def _assembled(self, kind, o):
        """The pieces as they lie in the tray: the loops to fill and the ones to stroke."""
        if kind == "tangram":
            return puzzles.tangram(o["size"], assembled=True), []
        if kind == "pentomino":
            rows, cols = (int(v) for v in str(o["tray"]).split("x"))
            pack = [q for _name, q in puzzles.pentomino_pack(rows, cols, o["unit"])]
            opening = puzzles.pentomino_tray(rows, cols, o["unit"], fit=0.0)["frame"][1]
            return pack, [opening]
        made = puzzles.name_puzzle(o["name"], o["height"], self._letters(), fit=o["fit"],
                                   base=False)
        return [q for _ch, q in made["pieces"]], made["tray"][:1]


class FoldBoxPreview(QWidget):
    """The flat layout of a folding box or card as it will be cut, for the dialog."""

    MARGIN = 10

    def __init__(self, parent=None):
        super().__init__(parent)
        self.made = None
        self.perforated = False
        self.setMinimumSize(260, 190)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_layout(self, made, perforated=False):
        """What to draw: the layout (None when the fields are not yet right) and whether the
        folds go as a perforation, which is cut and not scored."""
        self.made = made
        self.perforated = bool(perforated)
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#ffffff"))
        box = self.rect().adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        p.setPen(QPen(QColor("#c8c8c8")))
        p.drawRect(box)
        made = self.made
        if made is None or box.width() <= 0 or box.height() <= 0:
            p.setPen(QColor("#808080"))
            p.drawText(box, Qt.AlignCenter, tr("no cut lines"))
            return
        lines = list(made["cut"]) + list(made["score"])
        pts = np.vstack([np.asarray(q, dtype=float) for q in lines if len(q)])
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        w = max(float(hi[0] - lo[0]), 1e-6)
        h = max(float(hi[1] - lo[1]), 1e-6)
        scale = min(box.width() / w, box.height() / h)
        ox = box.x() + 0.5 * (box.width() - w * scale)
        oy = box.bottom() - 0.5 * (box.height() - h * scale)

        def point(xy):
            return QPointF(ox + (float(xy[0]) - float(lo[0])) * scale,
                           oy - (float(xy[1]) - float(lo[1])) * scale)

        def draw(q, pen, close=False):
            q = np.asarray(q, dtype=float)
            if len(q) < 2:
                return
            path = QPainterPath(point(q[0]))
            for xy in q[1:]:
                path.lineTo(point(xy))
            if close:
                path.closeSubpath()
            p.drawPath(path)

        pen = QPen(QColor("#303030"))          # what is cut through
        pen.setWidthF(1.2)
        p.setPen(pen)
        for k, q in enumerate(made["cut"]):
            draw(q, pen, close=(k == 0))       # the outline is the closed loop
        pen = QPen(QColor("#1f4fd8"))          # what folds, or what perforates it
        pen.setWidthF(1.0)
        if not self.perforated:
            pen.setDashPattern([4.0, 3.0])
        p.setPen(pen)
        for q in made["score"]:
            draw(q, pen)


class FoldBoxDialog(QDialog):
    """The "Folding Box or Card…" dialog: the flat layout of a carton or of a card.

    A carton is cut from one flat piece of board: the inner size, the thickness of the
    board and the width of the glue flap decide where every fold lands, and the dust
    flaps can stay out. A card is the same with fewer panels: in half, in three or as a
    gatefold, lying or standing. The folds go on a layer of their own that the laser
    burns lightly - or, for thick card, as a perforation of dashes - and the dialog
    draws the layout on every change, says how big it comes out or what the board cannot
    do, and remembers the last settings.
    """

    TYPES = ((tr("Tuck end box"), "box"), (tr("Folded card"), "card"))
    FOLDS = ((tr("In half"), "half"), (tr("Tri-fold"), "tri"), (tr("Gatefold"), "gate"))
    LINES = ((tr("Scored (burnt lightly)"), "score"), (tr("Perforated (dashed cut)"), "perf"))
    ORIENTATIONS = ((tr("Landscape"), "landscape"), (tr("Portrait"), "portrait"))

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Folding Box or Card"))
        lay = QFormLayout(self)

        def mm(lo, hi, value, step=1.0):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        def choices(combo, items, want, tip):
            for label, key in items:
                combo.addItem(label, key)
            combo.setCurrentIndex(max(0, combo.findData(str(want))))
            combo.setToolTip(tip)
            combo.currentIndexChanged.connect(self.refresh)
            return combo

        self.kind = choices(QComboBox(), self.TYPES, s.foldbox_kind,
                            tr("A carton with a tuck flap on top and on the bottom, "
                               "or a folded card"))
        self.length = mm(10.0, 1000.0, s.foldbox_length)
        self.length.setToolTip(tr("The inside length of the box, over the first panel"))
        self.width = mm(10.0, 1000.0, s.foldbox_width)
        self.width.setToolTip(tr("The inside width of the box, over the narrow panels"))
        self.height = mm(10.0, 1000.0, s.foldbox_height)
        self.height.setToolTip(tr("The inside height of the box, the body between the two "
                                  "closures"))
        self.thick = mm(0.0, 3.0, s.foldbox_thick, 0.1)
        self.thick.setToolTip(tr("The thickness of the board; every panel is that much wider "
                                 "than the box it folds around"))
        self.glue = mm(5.0, 60.0, s.foldbox_glue)
        self.glue.setToolTip(tr("The width of the glue flap that closes the tube"))
        self.dust = QCheckBox(tr("Dust flaps"))
        self.dust.setToolTip(tr("Flaps on the narrow panels at the top and the bottom, that "
                                "fold over the contents"))
        self.dust.setChecked(bool(s.foldbox_dust))
        self.dust.toggled.connect(self.refresh)

        self.card_w = mm(10.0, 1000.0, s.foldbox_card_w)
        self.card_w.setToolTip(tr("The width of the card when it is folded"))
        self.card_h = mm(10.0, 1000.0, s.foldbox_card_h)
        self.card_h.setToolTip(tr("The height of the card"))
        self.folds = choices(QComboBox(), self.FOLDS, s.foldbox_folds,
                             tr("How the card folds"))
        self.orient = choices(QComboBox(), self.ORIENTATIONS, s.foldbox_orientation,
                              tr("Whether the folds run up and down or side to side"))

        self.lines = choices(QComboBox(), self.LINES, s.foldbox_lines,
                             tr("Scored: the laser burns the fold lightly. Perforated: the "
                                "fold is a line of short dashes that cuts through, for thick "
                                "card"))
        self.dash = mm(0.5, 20.0, s.foldbox_dash, 0.5)
        self.dash.setToolTip(tr("How long every dash of the perforation is"))
        self.gap = mm(0.0, 10.0, s.foldbox_gap, 0.5)
        self.gap.setToolTip(tr("How much board stays between two dashes"))

        self.preview = FoldBoxPreview()
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setTextFormat(Qt.PlainText)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)

        for sp in (self.length, self.width, self.height, self.thick, self.glue,
                   self.card_w, self.card_h, self.dash, self.gap):
            sp.valueChanged.connect(self.refresh)

        self.box_fields = [self.length, self.width, self.height, self.thick, self.glue,
                           self.dust]
        self.card_fields = [self.card_w, self.card_h, self.folds, self.orient]

        self.form = lay
        lay.addRow(tr("Type"), self.kind)
        lay.addRow(tr("Inner length"), self.length)
        lay.addRow(tr("Inner width"), self.width)
        lay.addRow(tr("Inner height"), self.height)
        lay.addRow(tr("Board thickness"), self.thick)
        lay.addRow(tr("Glue flap"), self.glue)
        lay.addRow("", self.dust)
        lay.addRow(tr("Finished width"), self.card_w)
        lay.addRow(tr("Finished height"), self.card_h)
        lay.addRow(tr("Folds"), self.folds)
        lay.addRow(tr("Orientation"), self.orient)
        lay.addRow(tr("Fold lines"), self.lines)
        lay.addRow(tr("Dash"), self.dash)
        lay.addRow(tr("Gap"), self.gap)
        lay.addRow(tr("Preview"), self.preview)
        lay.addRow("", self.note)
        lay.addRow(self.buttons)
        self.refresh()

    def options(self) -> dict:
        """What the dialog gives back: the kind, its fields and how the folds go."""
        return {"kind": str(self.kind.currentData()),
                "length": round(self.length.value(), 3),
                "width": round(self.width.value(), 3),
                "height": round(self.height.value(), 3),
                "thick": round(self.thick.value(), 3),
                "glue": round(self.glue.value(), 3),
                "dust": bool(self.dust.isChecked()),
                "card_w": round(self.card_w.value(), 3),
                "card_h": round(self.card_h.value(), 3),
                "folds": str(self.folds.currentData()),
                "orientation": str(self.orient.currentData()),
                "lines": str(self.lines.currentData()),
                "dash": round(self.dash.value(), 3),
                "gap": round(self.gap.value(), 3)}

    def made(self):
        """The layout of the settings as they are, with the folds as the dialog says."""
        o = self.options()
        if o["kind"] == "card":
            made = fold_box.card(o["card_w"], o["card_h"], folds=o["folds"],
                                 orientation=o["orientation"])
        else:
            made = fold_box.tuck_end(o["length"], o["width"], o["height"], t=o["thick"],
                                     glue=o["glue"], dust=o["dust"])
        if o["lines"] == "perf":
            made["score"] = fold_box.perforate(made["score"], cut=o["dash"], gap=o["gap"])
        return made

    def refresh(self, *_):
        """The fields of the kind that is chosen, the preview and the line under it."""
        box = str(self.kind.currentData()) == "box"
        # the whole row - label and field - so no label of the other kind is left behind
        for w in self.box_fields:
            self.form.setRowVisible(w, box)
        for w in self.card_fields:
            self.form.setRowVisible(w, not box)
        perf = str(self.lines.currentData()) == "perf"
        self.dash.setEnabled(perf)
        self.gap.setEnabled(perf)
        try:
            made = self.made()
        except ValueError as e:                 # the board cannot do it: say so
            self.note.setStyleSheet(f"color: {theme.color('invalid')};")
            self.note.setText(str(e))
            self.preview.set_layout(None, perf)
            self.buttons.button(QDialogButtonBox.Ok).setEnabled(False)
            return
        self.note.setStyleSheet("")
        w, h = made["size"]
        loc = QLocale()                         # 49,5 in Dutch, like the spin boxes
        self.note.setText(tr("{w} x {h} mm flat").format(w=loc.toString(w, "f", 1),
                                                         h=loc.toString(h, "f", 1)))
        self.preview.set_layout(made, perf)
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(True)


class PolygonBoxPreview(QWidget):
    """The flat parts of a polygon box as they will be cut, for the dialog: what is cut
    through in red and the slits of the hinges in blue."""

    MARGIN = 10

    def __init__(self, parent=None):
        super().__init__(parent)
        self.made = None
        self.setMinimumSize(260, 190)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_parts(self, made):
        """What to draw: the parts of the box, or None when the fields are not yet right."""
        self.made = made
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#ffffff"))
        box = self.rect().adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        p.setPen(QPen(QColor("#c8c8c8")))
        p.drawRect(box)
        made = self.made
        if made is None or box.width() <= 0 or box.height() <= 0:
            p.setPen(QColor("#808080"))
            p.drawText(box, Qt.AlignCenter, tr("no cut lines"))
            return
        lines = list(made["cut"]) + list(made["slits"])
        pts = np.vstack([np.asarray(q, dtype=float) for q in lines if len(q)])
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        w = max(float(hi[0] - lo[0]), 1e-6)
        h = max(float(hi[1] - lo[1]), 1e-6)
        scale = min(box.width() / w, box.height() / h)
        ox = box.x() + 0.5 * (box.width() - w * scale)
        oy = box.bottom() - 0.5 * (box.height() - h * scale)

        def point(xy):
            return QPointF(ox + (float(xy[0]) - float(lo[0])) * scale,
                           oy - (float(xy[1]) - float(lo[1])) * scale)

        def draw(q, close=False):
            q = np.asarray(q, dtype=float)
            if len(q) < 2:
                return
            path = QPainterPath(point(q[0]))
            for xy in q[1:]:
                path.lineTo(point(xy))
            if close:
                path.closeSubpath()
            p.drawPath(path)

        pen = QPen(QColor("#d02020"))          # what is cut through
        pen.setWidthF(1.2)
        p.setPen(pen)
        for q in made["cut"]:
            draw(q, close=True)
        pen = QPen(QColor("#1f4fd8"))          # the slits of the hinges
        pen.setWidthF(1.0)
        p.setPen(pen)
        for q in made["slits"]:
            draw(q)


class PolygonBoxDialog(QDialog):
    """The "Polygon Box…" dialog: a box of five to twelve sides, cut from one sheet.

    The box has an N-gon bottom and lid and one strip of wall that wraps around them and
    bends at every corner on a living hinge. You set the number of sides, the across
    corners diameter of the inside, the height of the walls and the thickness of the
    sheet, and whether the lid comes with a lip that centres it on the walls. The dialog
    draws the flat parts on every change, says how long the strip comes out or what the
    sheet cannot do, and remembers the last settings.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Polygon Box"))
        lay = QFormLayout(self)

        def mm(lo, hi, value, step=1.0):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.sides = QSpinBox()
        self.sides.setRange(polygon_box.SIDES_MIN, polygon_box.SIDES_MAX)
        self.sides.setValue(int(s.polybox_sides))
        self.sides.setToolTip(tr("How many sides the box has: five is a pentagon and twelve "
                                 "is nearly round"))
        self.diameter = mm(polygon_box.DIAMETER_MIN, 1000.0, s.polybox_diameter)
        self.diameter.setToolTip(tr("The inside of the box, from corner to corner"))
        self.height = mm(polygon_box.HEIGHT_MIN, 500.0, s.polybox_height)
        self.height.setToolTip(tr("How high the walls of the box are"))
        self.thick = mm(polygon_box.THICKNESS_MIN, polygon_box.THICKNESS_MAX,
                        s.polybox_thick, 0.1)
        self.thick.setToolTip(tr("The thickness of the sheet; the walls bend on a living "
                                 "hinge, so 3 mm or thinner is best"))
        self.lid = QCheckBox(tr("Lid with a centring lip"))
        self.lid.setToolTip(tr("A lid that sits on the walls, with a lip underneath that is a "
                               "little smaller, so the lid centres itself"))
        self.lid.setChecked(bool(s.polybox_lid))

        self.preview = PolygonBoxPreview()
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setTextFormat(Qt.PlainText)
        self.hinge_note = QLabel(tr("The corners bend on a living hinge: plywood of 3 mm or "
                                    "thinner bends best."))
        self.hinge_note.setWordWrap(True)
        self.hinge_note.setTextFormat(Qt.PlainText)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)

        for w in (self.sides, self.diameter, self.height, self.thick):
            w.valueChanged.connect(self.refresh)
        self.lid.toggled.connect(self.refresh)

        lay.addRow(tr("Sides"), self.sides)
        lay.addRow(tr("Inner diameter"), self.diameter)
        lay.addRow(tr("Wall height"), self.height)
        lay.addRow(tr("Sheet thickness"), self.thick)
        lay.addRow("", self.lid)
        lay.addRow(tr("Preview"), self.preview)
        lay.addRow("", self.note)
        lay.addRow("", self.hinge_note)
        lay.addRow(self.buttons)
        self.refresh()

    def options(self) -> dict:
        """What the dialog gives back: the sides, the size of the box and the lid."""
        return {"sides": int(self.sides.value()),
                "diameter": round(self.diameter.value(), 3),
                "height": round(self.height.value(), 3),
                "thick": round(self.thick.value(), 3),
                "lid": bool(self.lid.isChecked())}

    def made(self):
        """The flat parts of the box of the settings as they are."""
        o = self.options()
        return polygon_box.polygon_box(o["sides"], o["diameter"], o["height"], o["thick"],
                                       lid=o["lid"])

    def refresh(self, *_):
        """The preview and the line under it: how long the strip is, or what is wrong."""
        try:
            made = self.made()
        except ValueError as e:                 # the sheet cannot do it: say so
            self.note.setStyleSheet(f"color: {theme.color('invalid')};")
            self.note.setText(str(e))
            self.preview.set_parts(None)
            self.buttons.button(QDialogButtonBox.Ok).setEnabled(False)
            return
        self.note.setStyleSheet("")
        loc = QLocale()                         # 49,5 in Dutch, like the spin boxes
        self.note.setText(tr("{n} sides, strip {l} mm long")
                          .format(n=int(self.sides.value()),
                                  l=loc.toString(made["strip_length"], "f", 1)))
        self.preview.set_parts(made)
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(True)


def height_data(path) -> np.ndarray:
    """The heights of a file as grey values with white high: a picture or an ASCII grid.

    A picture is read with QImage, so it takes every format a user can drop on the window;
    a `.asc` file is read as text and the cells of the ESRI ASCII grid become the heights,
    north row first. A file that cannot be read or is not a height file is a `ValueError`
    with what is wrong with it.
    """
    path = str(path)
    if os.path.splitext(path)[1].lower() == ".asc":
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                heights, _cell = topo_map.read_asc(f.read())
        except OSError:
            raise ValueError(tr("The height file could not be read.")) from None
        return heights
    image = QImage()
    if not image.load(path):
        raise ValueError(tr("The height file could not be read as a picture."))
    if max(image.width(), image.height()) > 1024:
        image = image.scaled(1024, 1024, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    image = image.convertToFormat(QImage.Format_Grayscale8)
    rows, cols = image.height(), image.width()
    line = image.bytesPerLine()
    data = np.frombuffer(image.constBits(), dtype=np.uint8,
                         count=line * rows).reshape(rows, line)[:, :cols]
    return data.astype(float) / 255.0            # white is the high of a height map


class TopoPreview(QWidget):
    """The levels of a height map as nested shades, for the "Topographic Map…" dialog."""

    MARGIN = 10

    def __init__(self, parent=None):
        super().__init__(parent)
        self.made = None
        self.step = 1.0
        self.setMinimumSize(260, 190)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_map(self, made, step):
        """What to draw: the stack of layers (None when there is none) and the millimetres
        one layer stands from the next, to lay them over each other again."""
        self.made = made
        self.step = float(step)
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#ffffff"))
        box = self.rect().adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        p.setPen(QPen(QColor("#c8c8c8")))
        p.drawRect(box)
        if self.made is None or box.width() <= 0 or box.height() <= 0:
            p.setPen(QColor("#808080"))
            p.drawText(box, Qt.AlignCenter, tr("no height data"))
            return
        w, h = self.made["size"]
        scale = min(box.width() / w, box.height() / h)
        ox = box.x() + 0.5 * (box.width() - w * scale)
        oy = box.bottom() - 0.5 * (box.height() - h * scale)
        n = len(self.made["layers"])
        for k, layer in enumerate(self.made["layers"]):
            t = k / float(n - 1) if n > 1 else 1.0     # 0 at the base, 1 at the top
            color = QColor(int(120 + 115 * t), int(90 + 135 * t), int(60 + 145 * t))
            dx = -k * self.step                        # the layers stand on each other here
            path = QPainterPath()
            path.setFillRule(Qt.OddEvenFill)
            for loop in layer["cut"]:
                q = np.asarray(loop, dtype=float)
                path.addPolygon(QPolygonF([QPointF(ox + (float(pt[0]) + dx) * scale,
                                                   oy - float(pt[1]) * scale) for pt in q]))
            p.fillPath(path, color)


class TopoMapDialog(QDialog):
    """The "Topographic Map…" dialog: a height map as a stack of relief layers for the laser.

    Pick the height data - a greyscale picture, white = high, or an ESRI ASCII grid - and
    the map is cut at evenly spaced levels: every level is one layer on its own sheet,
    with the two registration holes where the layer has room for them and its number
    engraved inside it, so the layers glue up in order. The preview shows the levels as
    nested shades while the fields are turned, the line under them says how many layers of
    what size come out or what is wrong, and the settings - and the last file - are
    remembered in the window.
    """

    #: mm between two layers on the worksheet
    GAP = 5.0

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.heights = None
        self.path_text = ""
        self.error = ""
        self.setWindowTitle(tr("Topographic Map"))
        lay = QFormLayout(self)

        file_row = QHBoxLayout()
        self.file_label = QLabel()
        self.file_label.setToolTip(tr("The height data the layers are cut from"))
        self.pick = QPushButton(tr("Height data…"))
        self.pick.setToolTip(tr("A greyscale picture - white is the high - or an ESRI ASCII "
                                "grid (.asc)"))
        self.pick.clicked.connect(self._pick)
        file_row.addWidget(self.file_label, 1)
        file_row.addWidget(self.pick)
        lay.addRow(tr("Height data"), file_row)

        self.layers = QSpinBox()
        self.layers.setRange(topo_map.MIN_LAYERS, topo_map.MAX_LAYERS)
        self.layers.setValue(int(s.topo_layers))
        self.layers.setToolTip(tr("How many sheets the map is stacked on"))
        self.layers.valueChanged.connect(self.refresh)

        self.width = QDoubleSpinBox()
        self.width.setRange(20.0, 1000.0)
        self.width.setDecimals(0)
        self.width.setSingleStep(10.0)
        self.width.setSuffix(" mm")
        self.width.setValue(float(s.topo_width))
        self.width.setToolTip(tr("The width of one layer of the map; the height follows from "
                                 "the shape of the height data"))
        self.width.valueChanged.connect(self.refresh)

        self.smooth = QDoubleSpinBox()
        self.smooth.setRange(0.0, 5.0)
        self.smooth.setDecimals(1)
        self.smooth.setSingleStep(0.5)
        self.smooth.setSuffix(" mm")
        self.smooth.setValue(float(s.topo_smooth))
        self.smooth.setToolTip(tr("How far a contour may stray from the height it follows: "
                                  "less keeps more of the curve"))
        self.smooth.valueChanged.connect(self.refresh)

        self.min_area = QDoubleSpinBox()
        self.min_area.setRange(0.0, 100.0)
        self.min_area.setDecimals(0)
        self.min_area.setSingleStep(1.0)
        self.min_area.setSuffix(" mm²")
        self.min_area.setValue(float(s.topo_min_area))
        self.min_area.setToolTip(tr("The smallest island and hole of a layer: a speck on a "
                                    "contour map is no hill"))
        self.min_area.valueChanged.connect(self.refresh)

        self.hole = QDoubleSpinBox()
        self.hole.setRange(0.0, 8.0)
        self.hole.setDecimals(1)
        self.hole.setSingleStep(0.5)
        self.hole.setSuffix(" mm")
        self.hole.setValue(float(s.topo_hole))
        self.hole.setToolTip(tr("The diameter of the two registration holes near two opposite "
                                "corners, for a skewer or a dowel; 0 leaves them out"))
        self.hole.valueChanged.connect(self.refresh)

        self.numbers = QCheckBox(tr("Engrave the layer numbers"))
        self.numbers.setChecked(bool(s.topo_numbers))
        self.numbers.setToolTip(tr("The number of every layer inside it, at the place of the "
                                   "layer farthest from its edge"))
        self.numbers.toggled.connect(self.refresh)

        self.preview = TopoPreview()
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setTextFormat(Qt.PlainText)

        lay.addRow(tr("Number of layers"), self.layers)
        lay.addRow(tr("Width of the map"), self.width)
        lay.addRow(tr("Smoothing"), self.smooth)
        lay.addRow(tr("Smallest island"), self.min_area)
        lay.addRow(tr("Registration holes"), self.hole)
        lay.addRow("", self.numbers)
        lay.addRow(tr("Preview"), self.preview)
        lay.addRow("", self.note)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        lay.addRow(self.buttons)

        # the last file, when it is still there and still readable
        want = str(s.topo_file or "")
        if want:
            try:
                self.heights = height_data(want)
                self.path_text = want
            except (ValueError, OSError):
                self.heights = None
                self.path_text = ""
        self.refresh()

    def _pick(self):
        """The file chooser of the height data; a file that cannot be read says why."""
        path, _filter = QFileDialog.getOpenFileName(
            self, tr("Height data"), self.path_text or "",
            "Height maps (*.png *.jpg *.jpeg *.tif *.tiff *.bmp);;"
            "ESRI ASCII grid (*.asc);;All files (*)")
        if not path:
            return
        try:
            self.heights = height_data(path)
        except ValueError as e:
            self.heights = None
            self.error = str(e)
            self.refresh()
            return
        self.path_text = str(path)
        self.error = ""
        self.refresh()

    def options(self) -> dict:
        """What the dialog gives back: the height data and the choices they are cut with."""
        return {"path": self.path_text, "heights": self.heights,
                "layers": int(self.layers.value()),
                "width": round(float(self.width.value()), 3),
                "smooth": round(float(self.smooth.value()), 3),
                "min_area": round(float(self.min_area.value()), 3),
                "hole": round(float(self.hole.value()), 3),
                "numbers": bool(self.numbers.isChecked())}

    def made(self):
        """The stack of layers of the settings as they are, or None when there is no data."""
        if self.heights is None:
            return None
        o = self.options()
        return topo_map.topo_map(self.heights, n_layers=o["layers"], width_mm=o["width"],
                                 smooth=o["smooth"], min_area=o["min_area"],
                                 hole_d=o["hole"], numbers=o["numbers"], gap=self.GAP)

    def refresh(self, *_):
        """The preview and the line under it: how many layers come out, or what is wrong."""
        self.file_label.setText(os.path.basename(self.path_text) if self.path_text
                                else tr("no file yet"))
        self.file_label.setToolTip(self.path_text
                                   or tr("The height data the layers are cut from"))
        made, error = None, self.error
        if made is None and not error:
            try:
                made = self.made()
            except ValueError as e:
                error = str(e)
        if error:
            self.note.setStyleSheet(f"color: {theme.color('invalid')};")
            self.note.setText(error)
            self.preview.set_map(None, 1.0)
            self.buttons.button(QDialogButtonBox.Ok).setEnabled(False)
            return
        if made is None:
            self.note.setStyleSheet("")
            self.note.setText(tr("Choose the height data first: a greyscale picture or an "
                                 "ESRI ASCII grid."))
            self.preview.set_map(None, 1.0)
            self.buttons.button(QDialogButtonBox.Ok).setEnabled(False)
            return
        self.note.setStyleSheet("")
        n = len(made["layers"])
        w, h = made["size"]
        loc = QLocale()                         # 49,5 in Dutch, like the spin boxes
        self.note.setText(trn("{n} layer of {w} x {h} mm", "{n} layers of {w} x {h} mm", n)
                          .format(n=n, w=loc.toString(w, "f", 0), h=loc.toString(h, "f", 0)))
        self.preview.set_map(made, w + self.GAP)
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(True)

    def accept(self):
        if self.heights is not None:
            super().accept()


class SlicePreview(QWidget):
    """The layers of a stack over each other, as a contour map, for the
    "Slice Model into Layers…" dialog."""

    MARGIN = 10

    def __init__(self, parent=None):
        super().__init__(parent)
        self.made = None
        self.setMinimumSize(260, 190)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_model(self, made):
        """What to draw: the stack of layers (None when there is none)."""
        self.made = made
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#ffffff"))
        box = self.rect().adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        p.setPen(QPen(QColor("#c8c8c8")))
        p.drawRect(box)
        layers = (self.made or {}).get("model") or []
        loops = [np.asarray(loop, dtype=float) for layer in layers for loop in layer["cut"]]
        if not loops or box.width() <= 0 or box.height() <= 0:
            p.setPen(QColor("#808080"))
            p.drawText(box, Qt.AlignCenter, tr("no 3D model"))
            return
        pts = np.vstack(loops)
        x0, y0 = pts.min(axis=0)
        x1, y1 = pts.max(axis=0)
        w, h = max(float(x1 - x0), 1e-6), max(float(y1 - y0), 1e-6)
        scale = min(box.width() / w, box.height() / h)
        ox = box.x() + 0.5 * (box.width() - w * scale)
        oy = box.bottom() - 0.5 * (box.height() - h * scale)
        n = len(layers)
        for k, layer in enumerate(layers):
            t = k / float(n - 1) if n > 1 else 1.0     # 0 at the bottom, 1 at the top
            shade = int(200 - 170 * t)                 # lighter is lower, like a contour map
            path = QPainterPath()
            for loop in layer["cut"]:
                q = np.asarray(loop, dtype=float)
                path.addPolygon(QPolygonF([QPointF(ox + (float(pt[0]) - float(x0)) * scale,
                                                   oy - (float(pt[1]) - float(y0)) * scale)
                                           for pt in q]))
                path.closeSubpath()
            p.setPen(QPen(QColor(shade, shade, shade), 1.0))
            p.drawPath(path)


class SliceStackDialog(QDialog):
    """The "Slice Model into Layers…" dialog: the 3D model as flat layers of one sheet.

    The model is cut at the middle of every sheet of the thickness you pick: every layer is
    a board of its own, with the alignment holes where the layer has material there and its
    number engraved inside it, so the layers glue up into the shape again. The preview lays
    the outlines over each other like a contour map while the fields are turned, the line
    under them says how many layers of what sheet come out or what is wrong, and the
    settings are remembered in the window.
    """

    #: mm between two layers on the worksheet
    GAP = 5.0

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        s = win.settings
        self.setWindowTitle(tr("Slice Model into Layers"))
        lay = QFormLayout(self)

        self.selected = QCheckBox(tr("Only the selected parts"))
        self.selected.setToolTip(tr("The parts you selected in 3D; otherwise the whole model"))
        self.selected.setChecked(bool(s.slicestack_selected))
        self.selected.toggled.connect(self.refresh)

        self.sheet = QDoubleSpinBox()
        self.sheet.setRange(0.5, 30.0)
        self.sheet.setDecimals(1)
        self.sheet.setSingleStep(0.5)
        self.sheet.setSuffix(" mm")
        self.sheet.setValue(float(s.slicestack_sheet))
        self.sheet.setToolTip(tr("The thickness of the board every layer is cut from"))
        self.sheet.valueChanged.connect(self.refresh)

        self.scale = QSpinBox()
        self.scale.setRange(1, 1000)
        self.scale.setSingleStep(10)
        self.scale.setSuffix(" %")
        self.scale.setValue(int(round(100.0 * float(s.slicestack_scale))))
        self.scale.setToolTip(tr("How big the layers are cut: the same model bigger or smaller"))
        self.scale.valueChanged.connect(self.refresh)

        self.row = QSpinBox()
        self.row.setRange(0, 50)
        self.row.setValue(int(s.slicestack_row))
        self.row.setToolTip(tr("How many layers stand in one row; 0 lays them out in a "
                               "square-ish grid"))
        self.row.valueChanged.connect(self.refresh)

        self.numbers = QCheckBox(tr("Engrave the layer numbers"))
        self.numbers.setChecked(bool(s.slicestack_numbers))
        self.numbers.setToolTip(tr("The number of every layer inside it, at the place of the "
                                   "layer farthest from its edge"))
        self.numbers.toggled.connect(self.refresh)

        self.hole = QDoubleSpinBox()
        self.hole.setRange(0.0, 10.0)
        self.hole.setDecimals(1)
        self.hole.setSingleStep(0.5)
        self.hole.setSuffix(" mm")
        self.hole.setValue(float(s.slicestack_hole))
        self.hole.setToolTip(tr("The diameter of the two alignment holes through the whole "
                                "stack, for a skewer or a dowel; 0 leaves them out"))
        self.hole.valueChanged.connect(self.refresh)

        self.preview = SlicePreview()
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setTextFormat(Qt.PlainText)

        lay.addRow("", self.selected)
        lay.addRow(tr("Sheet thickness"), self.sheet)
        lay.addRow(tr("Scale"), self.scale)
        lay.addRow(tr("Layers per row"), self.row)
        lay.addRow("", self.numbers)
        lay.addRow(tr("Alignment holes"), self.hole)
        lay.addRow(tr("Preview"), self.preview)
        lay.addRow("", self.note)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        lay.addRow(self.buttons)
        self.refresh()

    def manifolds(self):
        """The solids of the model as they are sliced: the selected parts or all of them."""
        parts = ops.parts(self.win.doc, only_selected=bool(self.selected.isChecked()))
        return [p.manifold for p in parts if p.manifold is not None]

    def options(self) -> dict:
        """What the dialog gives back: the choices the stack is cut with."""
        return {"selected": bool(self.selected.isChecked()),
                "sheet": round(float(self.sheet.value()), 3),
                "scale": round(float(self.scale.value()) / 100.0, 4),
                "per_row": int(self.row.value()),
                "numbers": bool(self.numbers.isChecked()),
                "hole": round(float(self.hole.value()), 3)}

    def made(self):
        """The stack of layers of the choices as they are, or None when there is no model."""
        manifolds = self.manifolds()
        if not manifolds:
            return None
        o = self.options()
        return slice_stack.stack(manifolds, sheet=o["sheet"], scale=o["scale"],
                                 numbers=o["numbers"], hole_d=o["hole"], gap=self.GAP,
                                 per_row=o["per_row"])

    def refresh(self, *_):
        """The preview and the line under it: how many layers come out, or what is wrong."""
        has = bool(self.win.doc.selected_groups())
        if not has and self.selected.isChecked():
            self.selected.blockSignals(True)     # no selection: nothing to select parts of
            self.selected.setChecked(False)
            self.selected.blockSignals(False)
        self.selected.setEnabled(has)
        try:
            made = self.made()
        except ValueError as e:
            self.note.setStyleSheet(f"color: {theme.color('invalid')};")
            self.note.setText(str(e))
            self.preview.set_model(None)
            self.buttons.button(QDialogButtonBox.Ok).setEnabled(False)
            return
        if made is None:
            self.note.setStyleSheet(f"color: {theme.color('invalid')};")
            self.note.setText(tr("There is no 3D model to slice."))
            self.preview.set_model(None)
            self.buttons.button(QDialogButtonBox.Ok).setEnabled(False)
            return
        self.note.setStyleSheet("")
        n = made["count"]
        w, d = made["size"]
        loc = QLocale()                         # 49,5 in Dutch, like the spin boxes
        self.note.setText(trn("{n} layer of {t} mm, {h} mm high, {w} x {d} mm",
                              "{n} layers of {t} mm, {h} mm high, {w} x {d} mm", n)
                          .format(n=n, t=loc.toString(self.sheet.value(), "f", 1),
                                  h=loc.toString(made["height"], "f", 0),
                                  w=loc.toString(w, "f", 0), d=loc.toString(d, "f", 0)))
        self.preview.set_model(made)
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(True)

    def accept(self):
        try:
            enough = self.made() is not None
        except ValueError:
            enough = False
        if enough:
            super().accept()


class RingBowlPreview(QWidget):
    """The half-section of a ring bowl with its rings as steps around the profile, and the
    flat nested rings, for the "Ring Bowl…" dialog."""

    MARGIN = 10
    SPLIT = 0.5                    # the part of the preview the half-section takes

    def __init__(self, parent=None):
        super().__init__(parent)
        self.made = None
        self.setMinimumSize(300, 200)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_made(self, made):
        """What to draw: the rings of the bowl (None when there are none)."""
        self.made = made
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#ffffff"))
        box = self.rect().adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        p.setPen(QPen(QColor("#c8c8c8")))
        p.drawRect(box)
        made = self.made
        if not made or box.width() <= 0 or box.height() <= 0:
            p.setPen(QColor("#808080"))
            p.drawText(box, Qt.AlignCenter, tr("no bowl"))
            return
        sect = QRectF(box.x(), box.y(), box.width() * self.SPLIT - 2.0, box.height())
        flat = QRectF(box.x() + box.width() * self.SPLIT + 2.0, box.y(),
                      box.width() * (1.0 - self.SPLIT) - 2.0, box.height())
        self._section(p, sect, made)
        self._flat(p, flat, made)

    def _section(self, p, sect, made):
        """The profile cut in half - z up, r to the sides - with the rings as steps around
        it: every ring a band of wall over its height of the bowl."""
        prof = made["profile"]["outer"]
        zs = [float(z) for _r, z in prof]
        big = max((float(r) for r, _z in prof), default=0.0)
        z0, z1 = min(zs), max(zs)
        if z1 <= z0 or big <= 0.0:
            return
        s = min((sect.width() * 0.5 - 6.0) / big, (sect.height() - 12.0) / (z1 - z0))
        cx = sect.center().x()

        def point(r, z, side):
            return QPointF(cx + side * float(r) * s, sect.bottom() - 6.0 - (float(z) - z0) * s)

        for ring in made["rings"]:
            za, zb = ring["span"]
            inner = ring["inner"] or 0.0
            for side in (1.0, -1.0):
                x = min(point(inner, zb, side).x(), point(ring["outer"], zb, side).x())
                y = point(0.0, zb, side).y()
                p.fillRect(QRectF(x, y, (ring["outer"] - inner) * s, (zb - za) * s),
                           QColor("#e6d3ae"))
        p.setPen(QPen(QColor("#b0b0b0"), 1.0, Qt.DashLine))
        for side in (1.0, -1.0):
            path = QPainterPath(point(float(made["profile"]["inner"][0][0]),
                                      float(made["profile"]["inner"][0][1]), side))
            for r, z in made["profile"]["inner"][1:]:
                path.lineTo(point(float(r), float(z), side))
            p.drawPath(path)
        p.setPen(QPen(QColor("#606060"), 1.4))
        for side in (1.0, -1.0):
            path = QPainterPath(point(float(prof[0][0]), float(prof[0][1]), side))
            for r, z in prof[1:]:
                path.lineTo(point(float(r), float(z), side))
            p.drawPath(path)
        p.setPen(QPen(QColor("#c8c8c8"), 1.0))
        p.drawLine(sect.bottomLeft(), sect.bottomRight())

    def _flat(self, p, flat, made):
        """The rings as they are cut, nested in each other: the cut red, the engrave blue."""
        loops = [np.asarray(q, dtype=float) for q in made["cut"]]
        if not loops or flat.width() <= 0 or flat.height() <= 0:
            return
        pts = np.vstack(loops)
        x0, y0 = pts.min(axis=0)
        x1, y1 = pts.max(axis=0)
        w, h = max(float(x1 - x0), 1e-6), max(float(y1 - y0), 1e-6)
        s = min((flat.width() - 8.0) / w, (flat.height() - 8.0) / h)
        ox = flat.x() + 0.5 * (flat.width() - w * s) - float(x0) * s
        oy = flat.y() + 0.5 * (flat.height() - h * s) + float(y1) * s

        def draw(loops, color):
            p.setPen(QPen(QColor(color), 1.0))
            for loop in loops:
                path = QPainterPath()
                for i, pt in enumerate(loop):
                    at = QPointF(ox + float(pt[0]) * s, oy - float(pt[1]) * s)
                    if i == 0:
                        path.moveTo(at)
                    else:
                        path.lineTo(at)
                path.closeSubpath()
                p.drawPath(path)

        draw(made["cut"], "#d23b3b")
        draw(made["engrave"], "#2f6fd6")


class RingBowlDialog(QDialog):
    """The "Ring Bowl…" dialog: a bowl profile as a stack of rings of one sheet.

    The outer profile of the bowl - a preset or points of your own - is cut into rings of
    the sheet thickness you pick: every ring contains the bowl wall over its whole height,
    so the glued stack sanded smooth reaches the profile from both sides, the bottom layers
    are solid discs, every ring gets its number and a registration tick engraved, and the
    smaller rings nest inside the cut-outs of the larger ones. The preview shows the
    profile cut in half with the rings as steps around it and the flat nested rings while
    the fields are turned, the line under them says how many rings and how much material
    the nesting saves or what is wrong, and the settings are remembered in the window.
    """

    SHAPES = ((tr("Bowl"), "bowl"), (tr("Dish"), "dish"), (tr("Vase"), "vase"),
              (tr("Cylinder"), "cylinder"), (tr("Cone"), "cone"))

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.win = win
        self.setWindowTitle(tr("Ring Bowl"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=1.0, decimals=1):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(decimals)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            sp.valueChanged.connect(self.refresh)
            return sp

        self.shape = QComboBox()
        for label, key in self.SHAPES:
            self.shape.addItem(label, key)
        self.shape.setCurrentIndex(max(0, self.shape.findData(str(s.ringbowl_shape))))
        self.shape.setToolTip(tr("The shape of the bowl: a round bowl, a shallow dish, a "
                                 "vase, a cylinder or a cone"))
        self.shape.currentIndexChanged.connect(self.refresh)

        self.diameter = spin(40.0, 600.0, s.ringbowl_diameter, 10.0)
        self.diameter.setToolTip(tr("The diameter over the rim of the bowl"))
        self.height = spin(10.0, 400.0, s.ringbowl_height, 5.0)
        self.height.setToolTip(tr("How high the bowl is; a dish is always shallow"))
        self.sheet = spin(2.0, 25.0, s.ringbowl_t, 0.5)
        self.sheet.setToolTip(tr("The thickness of the board every ring is cut from"))
        self.wall = spin(3.0, 50.0, s.ringbowl_wall, 0.5)
        self.wall.setToolTip(tr("The thickness of the bowl wall, measured horizontally"))
        self.sand = spin(0.0, 10.0, s.ringbowl_sand, 0.25, 2)
        self.sand.setToolTip(tr("The wood extra on every ring, to sand the glued stack "
                                "smooth to the profile"))
        self.base = QSpinBox()
        self.base.setRange(0, 12)
        self.base.setValue(int(s.ringbowl_base))
        self.base.setToolTip(tr("How many solid discs the bottom of the bowl is"))
        self.base.valueChanged.connect(self.refresh)

        self.faceted = QCheckBox(tr("Faceted"))
        self.faceted.setChecked(bool(s.ringbowl_faceted))
        self.faceted.setToolTip(tr("Cut the rings as polygons instead of circles"))
        self.faceted.toggled.connect(self.refresh)
        self.sides = QSpinBox()
        self.sides.setRange(6, 24)
        self.sides.setValue(int(s.ringbowl_sides))
        self.sides.setToolTip(tr("How many sides the faceted rings have"))
        self.sides.valueChanged.connect(self.refresh)

        self.nest = QCheckBox(tr("Nest the rings"))
        self.nest.setChecked(bool(s.ringbowl_nest))
        self.nest.setToolTip(tr("Lay the smaller rings inside the cut-outs of the larger "
                                "ones to save material"))
        self.nest.toggled.connect(self.refresh)
        self.gap = spin(0.0, 20.0, s.ringbowl_gap, 0.5)
        self.gap.setToolTip(tr("The clearance between a nested ring and the ring that "
                               "holds it"))

        self.numbers = QCheckBox(tr("Engrave the layer numbers"))
        self.numbers.setChecked(bool(s.ringbowl_label))
        self.numbers.setToolTip(tr("The number of every ring near its outer edge, so the "
                                   "stack can be put back in order"))
        self.numbers.toggled.connect(self.refresh)

        self.family = QFontComboBox()
        self.family.setCurrentFont(QFont(s.ringbowl_family or fonts.default_family()))
        self.family.setToolTip(tr("The font of the numbers"))
        self.family.currentFontChanged.connect(self.refresh)

        self.preview = RingBowlPreview()
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setTextFormat(Qt.PlainText)

        lay.addRow(tr("Shape"), self.shape)
        lay.addRow(tr("Diameter"), self.diameter)
        lay.addRow(tr("Height"), self.height)
        lay.addRow(tr("Sheet thickness"), self.sheet)
        lay.addRow(tr("Wall thickness"), self.wall)
        lay.addRow(tr("Sanding allowance"), self.sand)
        lay.addRow(tr("Base layers"), self.base)
        lay.addRow("", self.faceted)
        lay.addRow(tr("Sides"), self.sides)
        lay.addRow("", self.nest)
        lay.addRow(tr("Gap"), self.gap)
        lay.addRow("", self.numbers)
        lay.addRow(tr("Font"), self.family)
        lay.addRow(tr("Preview"), self.preview)
        lay.addRow("", self.note)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        lay.addRow(self.buttons)
        self.ok = self.buttons.button(QDialogButtonBox.Ok)
        self.refresh()

    def options(self) -> dict:
        """What the dialog gives back: the choices the bowl is cut with."""
        return {"shape": str(self.shape.currentData()),
                "diameter": round(float(self.diameter.value()), 3),
                "height": round(float(self.height.value()), 3),
                "t": round(float(self.sheet.value()), 3),
                "wall": round(float(self.wall.value()), 3),
                "sand": round(float(self.sand.value()), 3),
                "base": int(self.base.value()),
                "faceted": bool(self.faceted.isChecked()),
                "sides": int(self.sides.value()) if self.faceted.isChecked() else 0,
                "nest": bool(self.nest.isChecked()),
                "gap": round(float(self.gap.value()), 3),
                "label": bool(self.numbers.isChecked()),
                "family": self.family.currentFont().family()}

    def letters(self):
        """The `letters` callable of `ring_bowl.ring_bowl`: the numbers in this font."""
        family = str(self.family.currentFont().family()) or None

        def letters(text, height):
            return fonts.text_loops(str(text or ""), family, float(height), False)

        return letters

    def made(self):
        """The rings of the choices as they are, or the ValueError that says why there are
        none."""
        o = self.options()
        return ring_bowl.ring_bowl(shape=o["shape"], diameter=o["diameter"],
                                   height=o["height"], t=o["t"], wall=o["wall"],
                                   sand=o["sand"], base=o["base"], sides=o["sides"],
                                   nest=o["nest"], gap=o["gap"], label=o["label"],
                                   letters=self.letters())

    def refresh(self, *_):
        """The preview and the line under it: how many rings come out, or what is wrong."""
        self.height.setEnabled(str(self.shape.currentData()) != "dish")
        self.sides.setEnabled(self.faceted.isChecked())
        self.gap.setEnabled(self.nest.isChecked())
        try:
            made = self.made()
        except ValueError as e:
            self.note.setStyleSheet(f"color: {theme.color('invalid')};")
            self.note.setText(str(e))
            self.preview.set_made(None)
            self.ok.setEnabled(False)
            return
        self.note.setStyleSheet("")
        n = len(made["rings"])
        loc = QLocale()                         # 49,5 in Dutch, like the spin boxes
        self.note.setText(trn("{n} ring, {s} % material saved",
                              "{n} rings, {s} % material saved", n)
                          .format(n=n, s=loc.toString(100.0 * made["saved"], "f", 0)))
        self.preview.set_made(made)
        self.ok.setEnabled(True)

    def accept(self):
        try:
            self.made()
        except ValueError:
            return
        super().accept()


class SliceformPreview(QWidget):
    """The slice lines over the top view of the model, for the "Interlocking Slices…"
    dialog: the X positions as vertical lines and the Y positions as horizontal ones,
    over the outline of the model seen from above."""

    MARGIN = 10

    def __init__(self, parent=None):
        super().__init__(parent)
        self.top = None
        self.x_pos = []
        self.y_pos = []
        self.setMinimumSize(260, 190)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_view(self, top, x_pos, y_pos):
        """What to draw: the top-view outline (None when there is none) and the slice
        positions along X and along Y."""
        self.top = top or None
        self.x_pos = list(x_pos)
        self.y_pos = list(y_pos)
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#ffffff"))
        box = self.rect().adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        p.setPen(QPen(QColor("#c8c8c8")))
        p.drawRect(box)
        if not self.top or box.width() <= 0 or box.height() <= 0:
            p.setPen(QColor("#808080"))
            p.drawText(box, Qt.AlignCenter, tr("no 3D model"))
            return
        pts = np.vstack([np.asarray(loop, dtype=float) for loop in self.top])
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        w = max(float(hi[0] - lo[0]), 1e-6)
        h = max(float(hi[1] - lo[1]), 1e-6)
        scale = min(box.width() / w, box.height() / h)
        ox = box.x() + 0.5 * (box.width() - w * scale) - float(lo[0]) * scale
        oy = box.y() + 0.5 * (box.height() - h * scale) + float(hi[1]) * scale

        def point(x, y):
            return QPointF(ox + x * scale, oy - y * scale)

        path = QPainterPath()
        for loop in self.top:
            q = np.asarray(loop, dtype=float)
            path.addPolygon(QPolygonF([point(float(pt[0]), float(pt[1])) for pt in q]))
        p.setPen(QPen(QColor("#606060"), 1.4))
        p.drawPath(path)
        p.setPen(QPen(QColor("#2f6fd6"), 1.0, Qt.DashLine))
        for x in self.x_pos:
            p.drawLine(point(float(x), float(lo[1])), point(float(x), float(hi[1])))
        p.setPen(QPen(QColor("#d23b3b"), 1.0, Qt.DashLine))
        for y in self.y_pos:
            p.drawLine(point(float(lo[0]), float(y)), point(float(hi[0]), float(y)))


class SliceformDialog(QDialog):
    """The "Interlocking Slices…" dialog: the 3D model as two sets of slices that slot
    into each other.

    The selected parts - or the whole model - are cut into two sets of flat slices, one
    set along X and one along Y, that slide into each other at right angles so the shape
    can be rebuilt without glue: the slices are cut from sheet of the thickness you
    choose, with a little clearance on every slot, the number of every slice engraved
    inside it, and the whole layout lands on the worksheet in one undo step. The preview
    shows the slice lines over the top view of the model while the fields are turned,
    the line under them says how many slices on how big a sheet come out or what is
    wrong, and the settings are remembered in the window.
    """

    #: mm between two slices on the worksheet
    GAP = 5.0

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.win = win
        self.setWindowTitle(tr("Interlocking Slices"))
        lay = QFormLayout(self)

        self.selected = QCheckBox(tr("Only the selected parts"))
        self.selected.setChecked(bool(s.sliceform_selected))
        self.selected.setToolTip(tr("Slice only the parts you selected in the 3D model; "
                                    "without it the whole model is sliced"))
        self.selected.toggled.connect(self.refresh)

        self.nx = QSpinBox()
        self.nx.setRange(sliceform.MIN_SLICES, sliceform.MAX_SLICES)
        self.nx.setValue(int(s.sliceform_nx))
        self.nx.setToolTip(tr("How many slices the model is cut into along X"))
        self.nx.valueChanged.connect(self.refresh)

        self.ny = QSpinBox()
        self.ny.setRange(sliceform.MIN_SLICES, sliceform.MAX_SLICES)
        self.ny.setValue(int(s.sliceform_ny))
        self.ny.setToolTip(tr("How many slices the model is cut into along Y"))
        self.ny.valueChanged.connect(self.refresh)

        self.thickness = QDoubleSpinBox()
        self.thickness.setRange(0.5, 20.0)
        self.thickness.setDecimals(1)
        self.thickness.setSingleStep(0.5)
        self.thickness.setSuffix(" mm")
        self.thickness.setValue(float(s.sliceform_t))
        self.thickness.setToolTip(tr("The thickness of the sheet the slices are cut from"))
        self.thickness.valueChanged.connect(self.refresh)

        self.clearance = QDoubleSpinBox()
        self.clearance.setRange(0.0, 1.0)
        self.clearance.setDecimals(2)
        self.clearance.setSingleStep(0.05)
        self.clearance.setSuffix(" mm")
        self.clearance.setValue(float(s.sliceform_clearance))
        self.clearance.setToolTip(tr("The room on every slot, so the slices slide into each "
                                     "other without forcing"))
        self.clearance.valueChanged.connect(self.refresh)

        self.numbers = QCheckBox(tr("Engrave the numbers"))
        self.numbers.setChecked(bool(s.sliceform_numbers))
        self.numbers.setToolTip(tr("The number of every slice inside it, at the place of the "
                                   "slice farthest from its edge"))
        self.numbers.toggled.connect(self.refresh)

        self.preview = SliceformPreview()
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setTextFormat(Qt.PlainText)

        lay.addRow("", self.selected)
        lay.addRow(tr("Slices along X"), self.nx)
        lay.addRow(tr("Slices along Y"), self.ny)
        lay.addRow(tr("Sheet thickness"), self.thickness)
        lay.addRow(tr("Clearance"), self.clearance)
        lay.addRow("", self.numbers)
        lay.addRow(tr("Preview"), self.preview)
        lay.addRow("", self.note)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        lay.addRow(self.buttons)
        self.refresh()

    def manifolds(self):
        """The solids to slice: the selected parts, or the whole model."""
        return self.win.sliceform_manifolds(self.selected.isChecked())

    def made(self):
        """The sliceform of the solids as they are, or None when there is no model."""
        manifolds = self.manifolds()
        if not manifolds:
            return None
        return sliceform.sliceform(manifolds, nx=int(self.nx.value()), ny=int(self.ny.value()),
                                   t=float(self.thickness.value()),
                                   clearance=float(self.clearance.value()),
                                   numbers=bool(self.numbers.isChecked()), gap=self.GAP)

    def options(self) -> dict:
        """What the dialog gives back: the choices the slices are cut with."""
        return {"selected": bool(self.selected.isChecked()),
                "nx": int(self.nx.value()),
                "ny": int(self.ny.value()),
                "t": round(float(self.thickness.value()), 3),
                "clearance": round(float(self.clearance.value()), 3),
                "numbers": bool(self.numbers.isChecked())}

    def refresh(self, *_):
        """The preview and the line under it: how many slices come out, or what is wrong."""
        manifolds = self.manifolds()
        made, error = None, ""
        if not manifolds:
            error = tr("There is no 3D model to slice.")
        else:
            try:
                made = self.made()
            except ValueError as e:
                error = str(e)
        if error:
            self.note.setStyleSheet(f"color: {theme.color('invalid')};")
            self.note.setText(error)
            self.preview.set_view(None, [], [])
            self.buttons.button(QDialogButtonBox.Ok).setEnabled(False)
            return
        self.note.setStyleSheet("")
        loc = QLocale()                         # 49,5 in Dutch, like the spin boxes
        w, h = made["size"]
        self.note.setText(tr("{n} slices, {w} x {h} mm on the sheet")
                          .format(n=made["count"], w=loc.toString(w, "f", 0),
                                  h=loc.toString(h, "f", 0)))
        top, x_pos, y_pos = sliceform.top_view(manifolds, int(self.nx.value()),
                                               int(self.ny.value()))
        self.preview.set_view(top, x_pos, y_pos)
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(True)

    def accept(self):
        if self.manifolds():
            super().accept()


class EggCratePreview(QWidget):
    """The drawer dividers as they come out, for the "Drawer Dividers…" dialog.

    The insert seen from above - the compartments with the strips between them, in the
    light brown of plywood and the drawer around it in grey - and beside it the strips as
    they are cut from the sheet.
    """

    MARGIN = 10
    GAP = 14.0

    def __init__(self, parent=None):
        super().__init__(parent)
        self.made = None
        self.setMinimumSize(300, 200)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_view(self, made):
        """What to draw: the result of `egg_crate.dividers`, or None when there is none."""
        self.made = made
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#ffffff"))
        box = self.rect().adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        p.setPen(QPen(QColor("#c8c8c8")))
        p.drawRect(box)
        if not self.made or box.width() <= 0 or box.height() <= 0:
            p.setPen(QColor("#808080"))
            p.drawText(box, Qt.AlignCenter, tr("no dividers"))
            return
        left = QRectF(box.x(), box.y(), 0.5 * (box.width() - self.GAP), box.height())
        right = QRectF(left.right() + self.GAP, box.y(),
                       box.width() - left.width() - self.GAP, box.height())
        self._top_view(p, left)
        self._flat(p, right)

    def _top_view(self, p, box):
        """The insert seen from above: the strips and the drawer they drop into."""
        strips = self.made["strips"]
        pts = []
        for s in strips:
            half = 0.5 * float(s["t"])
            if s["axis"] == "x":
                pts += [(float(s["start"]), float(s["at"]) - half),
                        (float(s["end"]), float(s["at"]) + half)]
            else:
                pts += [(float(s["at"]) - half, float(s["start"])),
                        (float(s["at"]) + half, float(s["end"]))]
        w, d = (float(self.made["outer"][0]), float(self.made["outer"][1]))
        pts += [(0.0, 0.0), (w, d)]
        arr = np.array(pts, dtype=float)
        lo, hi = arr.min(axis=0), arr.max(axis=0)
        scale = min(box.width() / max(float(hi[0] - lo[0]), 1e-6),
                    box.height() / max(float(hi[1] - lo[1]), 1e-6))
        ox = box.x() + 0.5 * (box.width() - (float(hi[0] - lo[0])) * scale) - float(lo[0]) * scale
        oy = box.y() + 0.5 * (box.height() - (float(hi[1] - lo[1])) * scale) + float(hi[1]) * scale

        def point(x, y):
            return QPointF(ox + float(x) * scale, oy - float(y) * scale)

        def rect(x0, y0, x1, y1):
            return QRectF(point(x0, y1), point(x1, y0))

        p.setPen(QPen(QColor("#b0b0b0"), 1.0, Qt.DashLine))       # the drawer it drops into
        p.setBrush(Qt.NoBrush)
        p.drawRect(rect(0.0, 0.0, w, d))
        p.setPen(QPen(QColor("#6b4a22"), 0.8))
        p.setBrush(QBrush(QColor("#dcb98a")))                     # the strips
        for s in strips:
            half = 0.5 * float(s["t"])
            if s["axis"] == "x":
                p.drawRect(rect(float(s["start"]), float(s["at"]) - half,
                                float(s["end"]), float(s["at"]) + half))
            else:
                p.drawRect(rect(float(s["at"]) - half, float(s["start"]),
                                float(s["at"]) + half, float(s["end"])))

    def _flat(self, p, box):
        """The strips as they are cut from the sheet, laid out in rows."""
        loops = [np.asarray(loop, dtype=float) for loop in self.made["cut"]]
        if not loops:
            return
        arr = np.vstack(loops)
        lo, hi = arr.min(axis=0), arr.max(axis=0)
        scale = min(box.width() / max(float(hi[0] - lo[0]), 1e-6),
                    box.height() / max(float(hi[1] - lo[1]), 1e-6))
        ox = box.x() + 0.5 * (box.width() - (float(hi[0] - lo[0])) * scale) - float(lo[0]) * scale
        oy = box.y() + 0.5 * (box.height() - (float(hi[1] - lo[1])) * scale) + float(hi[1]) * scale
        p.setPen(QPen(QColor("#6b4a22"), 0.8))
        p.setBrush(QBrush(QColor("#dcb98a")))
        for loop in loops:
            path = QPainterPath()
            path.addPolygon(QPolygonF([QPointF(ox + float(q[0]) * scale,
                                               oy - float(q[1]) * scale) for q in loop]))
            p.drawPath(path)


class DrawerDividersDialog(QDialog):
    """The "Drawer Dividers…" dialog: an egg-crate insert for a drawer or a box.

    The inside of the drawer - width, depth and height - divided into compartments by
    strips of sheet that slide into each other at right angles, the long set slotted from
    the top and the short one from the bottom, so the insert stands up on its own without
    glue. The compartments are of equal size or of the widths and depths you type, the
    insert may get a frame around them and a finger notch in every strip, and the whole
    layout lands on the worksheet in one undo step with the name of every strip engraved
    beside it. The preview shows the compartments from above and the strips as they are
    cut, the line under them says how many strips and how small the compartments are or
    what is wrong, and the settings are remembered in the window.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.win = win
        self.setWindowTitle(tr("Drawer Dividers"))
        lay = QFormLayout(self)

        def millimetres(lo, hi, value, step=1.0, decimals=1):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(decimals)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.width = millimetres(egg_crate.MIN_SPAN, egg_crate.MAX_SPAN, s.eggcrate_w)
        self.width.setToolTip(tr("The inside width of the drawer, across the columns"))
        self.depth = millimetres(egg_crate.MIN_SPAN, egg_crate.MAX_SPAN, s.eggcrate_d)
        self.depth.setToolTip(tr("The inside depth of the drawer, from wall to wall"))
        self.height = millimetres(egg_crate.MIN_HIGH, egg_crate.MAX_HIGH, s.eggcrate_h)
        self.height.setToolTip(tr("How high the drawer is; the strips stand 5 mm lower"))

        self.cols = QSpinBox()
        self.cols.setRange(egg_crate.MIN_COUNT, egg_crate.MAX_COUNT)
        self.cols.setValue(int(s.eggcrate_cols))
        self.cols.setToolTip(tr("How many compartments across the width of the drawer"))
        self.rows = QSpinBox()
        self.rows.setRange(egg_crate.MIN_COUNT, egg_crate.MAX_COUNT)
        self.rows.setValue(int(s.eggcrate_rows))
        self.rows.setToolTip(tr("How many compartments along the depth of the drawer"))

        sizes = QGroupBox(tr("Sizes"))
        slay = QFormLayout(sizes)
        self.col_sizes = QLineEdit(str(s.eggcrate_col_sizes))
        self.col_sizes.setToolTip(tr("The width of every column in millimetres, as in "
                                     "\"60, 0, 0\"; empty takes them equal, and a 0 is the "
                                     "rest, shared equally"))
        self.row_sizes = QLineEdit(str(s.eggcrate_row_sizes))
        self.row_sizes.setToolTip(tr("The depth of every row in millimetres, as in \"60, 0\"; "
                                     "empty takes them equal, and a 0 is the rest, shared "
                                     "equally"))
        slay.addRow(tr("Column widths"), self.col_sizes)
        slay.addRow(tr("Row depths"), self.row_sizes)

        self.thickness = millimetres(egg_crate.MIN_T, egg_crate.MAX_T, s.eggcrate_t, 0.5)
        self.thickness.setToolTip(tr("The thickness of the sheet the strips are cut from"))
        self.fit = millimetres(0.0, 1.0, s.eggcrate_fit, 0.05, 2)
        self.fit.setToolTip(tr("The room on every slot, so the strips slide into each other "
                               "without forcing"))
        self.clearance = millimetres(0.0, 20.0, s.eggcrate_clearance, 0.5)
        self.clearance.setToolTip(tr("The room the insert keeps to the drawer on every side, "
                                     "so it drops in"))

        self.frame = QCheckBox(tr("Frame around the dividers"))
        self.frame.setChecked(bool(s.eggcrate_frame))
        self.frame.setToolTip(tr("A border of strips around the compartments; the strips then "
                                 "run two sheet thicknesses beyond it at both ends"))
        self.notch = QCheckBox(tr("Finger notches"))
        self.notch.setChecked(bool(s.eggcrate_notch))
        self.notch.setToolTip(tr("A rounded notch in the top edge of every strip above a "
                                 "compartment wider than 40 mm, so a finger reaches into it"))
        self.names = QCheckBox(tr("Engrave the strip names"))
        self.names.setChecked(bool(s.eggcrate_names))
        self.names.setToolTip(tr("The name of every strip - A1, B2 and so on - engraved on "
                                 "the sheet beside it"))

        self.preview = EggCratePreview()
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setTextFormat(Qt.PlainText)

        for widget in (self.width, self.depth, self.height, self.thickness, self.fit,
                       self.clearance):
            widget.valueChanged.connect(self.refresh)
        for widget in (self.cols, self.rows):
            widget.valueChanged.connect(self.refresh)
        for widget in (self.col_sizes, self.row_sizes):
            widget.textChanged.connect(self.refresh)
        for box in (self.frame, self.notch, self.names):
            box.toggled.connect(self.refresh)

        lay.addRow(tr("Inner width"), self.width)
        lay.addRow(tr("Inner depth"), self.depth)
        lay.addRow(tr("Inner height"), self.height)
        lay.addRow(tr("Columns"), self.cols)
        lay.addRow(tr("Rows"), self.rows)
        lay.addRow(sizes)
        lay.addRow(tr("Sheet thickness"), self.thickness)
        lay.addRow(tr("Fit"), self.fit)
        lay.addRow(tr("Room to the drawer"), self.clearance)
        lay.addRow("", self.frame)
        lay.addRow("", self.notch)
        lay.addRow("", self.names)
        lay.addRow(tr("Preview"), self.preview)
        lay.addRow("", self.note)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        lay.addRow(self.buttons)
        self.refresh()

    def made(self):
        """The insert of the fields as they are, or the error the user has to act on."""
        return egg_crate.dividers(
            self.width.value(), self.depth.value(), self.height.value(),
            cols=int(self.cols.value()), rows=int(self.rows.value()),
            t=float(self.thickness.value()), fit=float(self.fit.value()),
            clearance=float(self.clearance.value()),
            col_sizes=egg_crate.parse_sizes(self.col_sizes.text()),
            row_sizes=egg_crate.parse_sizes(self.row_sizes.text()),
            frame=bool(self.frame.isChecked()),
            finger_notch=bool(self.notch.isChecked()))

    def options(self) -> dict:
        """What the dialog gives back: the choices the strips are cut with."""
        return {"w": round(float(self.width.value()), 3),
                "d": round(float(self.depth.value()), 3),
                "h": round(float(self.height.value()), 3),
                "cols": int(self.cols.value()), "rows": int(self.rows.value()),
                "col_sizes": self.col_sizes.text().strip()[:200],
                "row_sizes": self.row_sizes.text().strip()[:200],
                "t": round(float(self.thickness.value()), 3),
                "fit": round(float(self.fit.value()), 3),
                "clearance": round(float(self.clearance.value()), 3),
                "frame": bool(self.frame.isChecked()),
                "notch": bool(self.notch.isChecked()),
                "names": bool(self.names.isChecked())}

    def refresh(self, *_):
        """The preview and the line under it: how many strips, or what is wrong."""
        try:
            made = self.made()
        except ValueError as e:                 # a drawer too small, a compartment too narrow
            self.preview.set_view(None)
            self.note.setStyleSheet(f"color: {theme.color('invalid')};")
            self.note.setText(str(e))
            self.buttons.button(QDialogButtonBox.Ok).setEnabled(False)
            return
        self.preview.set_view(made)
        self.note.setStyleSheet("")
        loc = QLocale()                         # 49,5 in Dutch, like the spin boxes
        cw = min(x1 - x0 for x0, _y0, x1, _y1 in made["compartments"])
        cd = min(y1 - y0 for _x0, y0, _x1, y1 in made["compartments"])
        self.note.setText(tr("{n} strips, compartments {cw} x {cd} mm")
                          .format(n=len(made["strips"]), cw=loc.toString(cw, "f", 1),
                                  cd=loc.toString(cd, "f", 1)))
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(True)


class WineRackPreview(QWidget):
    """The wine rack as it comes out, for the "Wine Rack…" dialog.

    The rack seen from the front - the boards with their holes, a grey circle for every
    bottle that lies in it and the side panels at its sides - and beside it the parts as
    they are cut from the sheet.
    """

    MARGIN = 10
    GAP = 14.0

    def __init__(self, parent=None):
        super().__init__(parent)
        self.made = None
        self.body_d = 80.0
        self.setMinimumSize(300, 200)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_view(self, made, body_d=None):
        """What to draw: the result of `wine_rack.wine_rack`, or None when there is none."""
        self.made = made
        if body_d is not None:
            self.body_d = float(body_d)
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#ffffff"))
        box = self.rect().adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        p.setPen(QPen(QColor("#c8c8c8")))
        p.drawRect(box)
        if not self.made or box.width() <= 0 or box.height() <= 0:
            p.setPen(QColor("#808080"))
            p.drawText(box, Qt.AlignCenter, tr("no rack"))
            return
        left = QRectF(box.x(), box.y(), 0.5 * (box.width() - self.GAP), box.height())
        right = QRectF(left.right() + self.GAP, box.y(),
                       box.width() - left.width() - self.GAP, box.height())
        self._front(p, left)
        self._flat(p, right)

    def _front(self, p, box):
        """The rack seen from the front, with the bottles that lie in it."""
        front = wine_rack.PANEL_LABELS["front"]
        pts, circles = [], []
        for panel in self.made["panels"]:
            pts.append(np.asarray(panel.placed(), dtype=float))
            for hole in getattr(panel, "holes", ()):
                q = np.asarray(panel.placed(np.asarray(hole, dtype=float)), dtype=float)
                pts.append(q)
                if str(panel.name) == front:
                    circles.append((q.mean(axis=0), 0.5 * self.body_d))
        arr = np.vstack(pts)
        lo = arr.min(axis=0)
        hi = arr.max(axis=0)
        for centre, radius in circles:
            lo = np.minimum(lo, np.array([centre[0] - radius, centre[1], centre[2] - radius]))
            hi = np.maximum(hi, np.array([centre[0] + radius, centre[1], centre[2] + radius]))
        span = np.maximum(hi[[0, 2]] - lo[[0, 2]], 1e-6)
        scale = min(box.width() / float(span[0]), box.height() / float(span[1]))
        # point() measures from the corner lo, so the corner is all ox and oy hold
        ox = box.x() + 0.5 * (box.width() - float(span[0]) * scale)
        oy = box.y() + 0.5 * (box.height() + float(span[1]) * scale)

        def point(x, z):
            return QPointF(ox + (float(x) - float(lo[0])) * scale,
                           oy - (float(z) - float(lo[2])) * scale)

        p.setPen(QPen(QColor("#6b4a22"), 0.8))
        p.setBrush(QBrush(QColor("#dcb98a")))
        for q in pts:
            p.drawPolygon(QPolygonF([point(qi[0], qi[2]) for qi in q]))
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor("#808080"), 1.0, Qt.DotLine))     # the bottles that lie in it
        for centre, radius in circles:
            p.drawEllipse(point(centre[0], centre[2]), radius * scale, radius * scale)

    def _flat(self, p, box):
        """The parts as they are cut from the sheet, laid out in rows."""
        loops = [np.asarray(loop, dtype=float) for loop in self.made["cut"]]
        if not loops:
            return
        arr = np.vstack(loops)
        lo, hi = arr.min(axis=0), arr.max(axis=0)
        scale = min(box.width() / max(float(hi[0] - lo[0]), 1e-6),
                    box.height() / max(float(hi[1] - lo[1]), 1e-6))
        ox = box.x() + 0.5 * (box.width() - (float(hi[0] - lo[0])) * scale) - float(lo[0]) * scale
        oy = box.y() + 0.5 * (box.height() - (float(hi[1] - lo[1])) * scale) + float(hi[1]) * scale
        p.setPen(QPen(QColor("#6b4a22"), 0.8))
        p.setBrush(QBrush(QColor("#dcb98a")))
        for loop in loops:
            path = QPainterPath()
            path.addPolygon(QPolygonF([QPointF(ox + float(q[0]) * scale,
                                               oy - float(q[1]) * scale) for q in loop]))
            p.drawPath(path)


class WineRackDialog(QDialog):
    """The "Wine Rack…" dialog: a rack for bottles that lie down, for the laser or the mill.

    Every row is a pair of boards - a front board with a hole for the neck of a bottle and
    a back board with a hole for its body, held apart by two side panels with finger joints
    - stacked in rows, for a cupboard shelf or for the wall. The bottle lies level with its
    neck out, so the cork stays wet; the preview shows the rack from the front with a bottle
    in every hole and the parts as they are cut. "On Worksheet" puts the parts on the cut
    layer in the free place, "In the model" places the assembled rack, and the line under
    the preview says how many bottles it holds and how big it is, or what is wrong.
    """

    SHEET = "sheet"
    MODEL = "model"

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.win = win
        self.mode = self.SHEET
        self.setWindowTitle(tr("Wine Rack"))
        lay = QFormLayout(self)

        def millimetres(lo, hi, value, step=1.0, decimals=1):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(decimals)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.cols = QSpinBox()
        self.cols.setRange(wine_rack.COL_MIN, wine_rack.COL_MAX)
        self.cols.setValue(int(s.winerack_cols))
        self.cols.setToolTip(tr("How many bottles lie side by side in one row"))
        self.rows = QSpinBox()
        self.rows.setRange(wine_rack.ROW_MIN, wine_rack.ROW_MAX)
        self.rows.setValue(int(s.winerack_rows))
        self.rows.setToolTip(tr("How many rows of bottles there are, one above the other"))

        self.body_d = millimetres(wine_rack.BODY_MIN, wine_rack.BODY_MAX, s.winerack_body_d)
        self.body_d.setToolTip(tr("The diameter of the body of a bottle; a standard 75 cl "
                                  "bottle is 73 to 78 mm"))
        self.neck_d = millimetres(wine_rack.NECK_MIN, wine_rack.NECK_MAX, s.winerack_neck_d)
        self.neck_d.setToolTip(tr("The diameter of the neck of a bottle under its lip, about "
                                  "30 mm"))
        self.body_len = millimetres(wine_rack.BODY_LEN_MIN, wine_rack.BODY_LEN_MAX,
                                    s.winerack_body_len)
        self.body_len.setToolTip(tr("The length from the neck to the shoulder of the bottle; "
                                    "the boards stand 0.6 of it apart"))
        self.thickness = millimetres(wine_rack.T_MIN, wine_rack.T_MAX, s.winerack_t, 0.5)
        self.thickness.setToolTip(tr("The thickness of the sheet the rack is cut from"))
        self.fit = millimetres(0.0, 1.0, s.winerack_fit, 0.05, 2)
        self.fit.setToolTip(tr("The room on every slot, so the boards slide into the side "
                               "panels without forcing"))

        self.top = QCheckBox(tr("Top shelf"))
        self.top.setChecked(bool(s.winerack_top))
        self.top.setToolTip(tr("A plate on the sides of the rack, to put things on"))
        self.wall = QCheckBox(tr("Keyholes to hang it on the wall"))
        self.wall.setChecked(bool(s.winerack_wall))
        self.wall.setToolTip(tr("Two keyholes in the back boards of the top row, so the rack "
                                "hangs on two screws"))

        self.preview = WineRackPreview()
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setTextFormat(Qt.PlainText)

        for widget in (self.cols, self.rows):
            widget.valueChanged.connect(self.refresh)
        for widget in (self.body_d, self.neck_d, self.body_len, self.thickness, self.fit):
            widget.valueChanged.connect(self.refresh)
        for box in (self.top, self.wall):
            box.toggled.connect(self.refresh)

        lay.addRow(tr("Columns"), self.cols)
        lay.addRow(tr("Rows"), self.rows)
        lay.addRow(tr("Body diameter"), self.body_d)
        lay.addRow(tr("Neck diameter"), self.neck_d)
        lay.addRow(tr("Length to the shoulder"), self.body_len)
        lay.addRow(tr("Sheet thickness"), self.thickness)
        lay.addRow(tr("Fit"), self.fit)
        lay.addRow("", self.top)
        lay.addRow("", self.wall)
        lay.addRow(tr("Preview"), self.preview)
        lay.addRow("", self.note)
        bb = QDialogButtonBox(QDialogButtonBox.Cancel)
        to_sheet = QPushButton(tr("On Worksheet"))
        to_sheet.setToolTip(tr("Put the parts of the rack on the worksheet, in the free place "
                               "next to the drawing"))
        to_model = QPushButton(tr("In the model"))
        to_model.setToolTip(tr("Place the assembled rack in the model, the way it looks in a "
                               "cupboard"))
        bb.addButton(to_sheet, QDialogButtonBox.AcceptRole)
        bb.addButton(to_model, QDialogButtonBox.AcceptRole)
        bb.rejected.connect(self.reject)
        to_sheet.clicked.connect(lambda checked=False: self._choose(self.SHEET))
        to_model.clicked.connect(lambda checked=False: self._choose(self.MODEL))
        lay.addRow(bb)
        self.to_sheet, self.to_model = to_sheet, to_model
        self.refresh()

    def _choose(self, mode):
        self.mode = mode
        self.accept()

    def made(self):
        """The rack of the fields as they are, or the error the user has to act on."""
        return wine_rack.wine_rack(
            cols=int(self.cols.value()), rows=int(self.rows.value()),
            body_d=float(self.body_d.value()), neck_d=float(self.neck_d.value()),
            body_len=float(self.body_len.value()), t=float(self.thickness.value()),
            fit=float(self.fit.value()), top=bool(self.top.isChecked()),
            wall=bool(self.wall.isChecked()))

    def options(self) -> dict:
        """What the dialog gives back: the choices the rack is cut with."""
        return {"cols": int(self.cols.value()), "rows": int(self.rows.value()),
                "body_d": round(float(self.body_d.value()), 3),
                "neck_d": round(float(self.neck_d.value()), 3),
                "body_len": round(float(self.body_len.value()), 3),
                "t": round(float(self.thickness.value()), 3),
                "fit": round(float(self.fit.value()), 3),
                "top": bool(self.top.isChecked()), "wall": bool(self.wall.isChecked()),
                "mode": self.mode}

    def refresh(self, *_):
        """The preview and the line under it: how many bottles, or what is wrong."""
        try:
            made = self.made()
        except ValueError as e:                 # a bottle too fat, a rack too wide
            self.preview.set_view(None)
            self.note.setStyleSheet(f"color: {theme.color('invalid')};")
            self.note.setText(str(e))
            self.to_sheet.setEnabled(False)
            self.to_model.setEnabled(False)
            return
        self.preview.set_view(made, float(self.body_d.value()))
        self.note.setStyleSheet("")
        w, d, h = made["size"]
        loc = QLocale()                         # 49,5 in Dutch, like the spin boxes
        self.note.setText(tr("{n} bottles, {w} x {d} x {h} mm")
                          .format(n=made["bottles"],
                                  w=loc.toString(float(w), "f", 1),
                                  d=loc.toString(float(d), "f", 1),
                                  h=loc.toString(float(h), "f", 1)))
        self.to_sheet.setEnabled(True)
        self.to_model.setEnabled(True)


class SpiceRackPreview(QWidget):
    """The spice rack as it comes out, for the "Spice Rack…" dialog.

    The rack seen from the side - the side panel with its staircase, the shelves with
    their rails and a dotted rectangle for every jar that stands in it - and beside it
    the parts as they are cut from the sheet.
    """

    MARGIN = 10
    GAP = 14.0

    def __init__(self, parent=None):
        super().__init__(parent)
        self.made = None
        self.jar_d = 50.0
        self.jar_h = 100.0
        self.setMinimumSize(300, 200)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_view(self, made, jar_d=None, jar_h=None):
        """What to draw: the result of `spice_rack.spice_rack`, or None when there is none."""
        self.made = made
        if jar_d is not None:
            self.jar_d = float(jar_d)
        if jar_h is not None:
            self.jar_h = float(jar_h)
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#ffffff"))
        box = self.rect().adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        p.setPen(QPen(QColor("#c8c8c8")))
        p.drawRect(box)
        if not self.made or box.width() <= 0 or box.height() <= 0:
            p.setPen(QColor("#808080"))
            p.drawText(box, Qt.AlignCenter, tr("no rack"))
            return
        left = QRectF(box.x(), box.y(), 0.5 * (box.width() - self.GAP), box.height())
        right = QRectF(left.right() + self.GAP, box.y(),
                       box.width() - left.width() - self.GAP, box.height())
        self._side(p, left)
        self._flat(p, right)

    def _side(self, p, box):
        """The rack seen from the side, with the jars that stand in it."""
        shelf = spice_rack.PANEL_LABELS["shelf"]
        pts, jars = [], []
        for panel in self.made["panels"]:
            q = np.asarray(panel.placed(), dtype=float)
            pts.append(q[:, 1:3])
            if str(panel.name) == shelf:
                # the jar stands on the top of the shelf, a room from its front edge
                y0 = float(q[:, 1].min()) + spice_rack.DEPTH_ROOM / 2.0
                z0 = float(q[:, 2].max())
                jars.append((y0, z0))
        arr = np.vstack(pts)
        lo = arr.min(axis=0)
        hi = arr.max(axis=0)
        for y0, z0 in jars:
            lo = np.minimum(lo, np.array([y0, z0]))
            hi = np.maximum(hi, np.array([y0 + self.jar_d, z0 + self.jar_h]))
        span = np.maximum(hi - lo, 1e-6)
        scale = min(box.width() / float(span[0]), box.height() / float(span[1]))
        # point() measures from the corner lo, so the corner is all ox and oy hold
        ox = box.x() + 0.5 * (box.width() - float(span[0]) * scale)
        oy = box.y() + 0.5 * (box.height() + float(span[1]) * scale)

        def point(y, z):
            return QPointF(ox + (float(y) - float(lo[0])) * scale,
                           oy - (float(z) - float(lo[1])) * scale)

        p.setPen(QPen(QColor("#6b4a22"), 0.8))
        p.setBrush(QBrush(QColor("#dcb98a")))
        for q in pts:
            p.drawPolygon(QPolygonF([point(qi[0], qi[1]) for qi in q]))
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor("#808080"), 1.0, Qt.DotLine))     # the jars that stand in it
        for y0, z0 in jars:
            a = point(y0, z0 + self.jar_h)
            b = point(y0 + self.jar_d, z0)
            p.drawRect(QRectF(a.x(), a.y(), b.x() - a.x(), b.y() - a.y()))

    def _flat(self, p, box):
        """The parts as they are cut from the sheet, laid out in rows."""
        loops = [np.asarray(loop, dtype=float) for loop in self.made["cut"]]
        if not loops:
            return
        arr = np.vstack(loops)
        lo, hi = arr.min(axis=0), arr.max(axis=0)
        scale = min(box.width() / max(float(hi[0] - lo[0]), 1e-6),
                    box.height() / max(float(hi[1] - lo[1]), 1e-6))
        ox = box.x() + 0.5 * (box.width() - (float(hi[0] - lo[0])) * scale) - float(lo[0]) * scale
        oy = box.y() + 0.5 * (box.height() - (float(hi[1] - lo[1])) * scale) + float(hi[1]) * scale
        p.setPen(QPen(QColor("#6b4a22"), 0.8))
        p.setBrush(QBrush(QColor("#dcb98a")))
        for loop in loops:
            path = QPainterPath()
            path.addPolygon(QPolygonF([QPointF(ox + float(q[0]) * scale,
                                               oy - float(q[1]) * scale) for q in loop]))
            p.drawPath(path)


class SpiceRackDialog(QDialog):
    """The "Spice Rack…" dialog: a rack for spice jars that stand up, for the laser or the mill.

    Shelves for the jars of the size you have, held by two side panels with finger joints,
    a rail in front of every shelf so the jars cannot fall off, and the choice between
    straight shelves and shelves that step back so the jars behind show their labels. The
    preview shows the rack from the side with a jar on every shelf and the parts as they
    are cut. "On Worksheet" puts the parts on the cut layer in the free place, "In the
    model" places the assembled rack, and the line under the preview says how many jars it
    holds and how big it is, or what is wrong.
    """

    SHEET = "sheet"
    MODEL = "model"

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.win = win
        self.mode = self.SHEET
        self.setWindowTitle(tr("Spice Rack"))
        lay = QFormLayout(self)

        def millimetres(lo, hi, value, step=1.0, decimals=1):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(decimals)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.cols = QSpinBox()
        self.cols.setRange(spice_rack.COL_MIN, spice_rack.COL_MAX)
        self.cols.setValue(int(s.spicerack_cols))
        self.cols.setToolTip(tr("How many jars stand side by side on one shelf"))
        self.rows = QSpinBox()
        self.rows.setRange(spice_rack.ROW_MIN, spice_rack.ROW_MAX)
        self.rows.setValue(int(s.spicerack_rows))
        self.rows.setToolTip(tr("How many shelves there are, one above the other"))

        self.jar_d = millimetres(spice_rack.JAR_D_MIN, spice_rack.JAR_D_MAX, s.spicerack_jar_d)
        self.jar_d.setToolTip(tr("The diameter of a spice jar"))
        self.jar_h = millimetres(spice_rack.JAR_H_MIN, spice_rack.JAR_H_MAX, s.spicerack_jar_h)
        self.jar_h.setToolTip(tr("The height of a spice jar"))
        self.thickness = millimetres(spice_rack.T_MIN, spice_rack.T_MAX, s.spicerack_t, 0.5)
        self.thickness.setToolTip(tr("The thickness of the sheet the rack is cut from"))
        self.rail = millimetres(spice_rack.RAIL_MIN, 0.5 * float(s.spicerack_jar_h),
                                s.spicerack_rail)
        self.rail.setToolTip(tr("The height of the rail in front of every shelf, so the jars "
                                "cannot fall off"))
        self.style = QComboBox()
        self.style.addItem(tr("Straight"), "straight")
        self.style.addItem(tr("Stepped"), "step")
        self.style.setToolTip(tr("Stepped puts every shelf half a jar further back, so the "
                                 "jars behind show their labels"))
        kind = str(s.spicerack_style or "straight")
        self.style.setCurrentIndex(1 if kind == "step" else 0)

        self.wall = QCheckBox(tr("For the wall"))
        self.wall.setChecked(bool(s.spicerack_wall))
        self.wall.setToolTip(tr("A back board with two keyholes behind the top shelf, so the "
                                "rack hangs on the wall"))

        self.preview = SpiceRackPreview()
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setTextFormat(Qt.PlainText)

        for widget in (self.cols, self.rows):
            widget.valueChanged.connect(self.refresh)
        for widget in (self.jar_d, self.jar_h, self.thickness, self.rail):
            widget.valueChanged.connect(self.refresh)
        self.style.currentIndexChanged.connect(self.refresh)
        self.wall.toggled.connect(self.refresh)

        lay.addRow(tr("Jars per shelf"), self.cols)
        lay.addRow(tr("Shelves"), self.rows)
        lay.addRow(tr("Jar diameter"), self.jar_d)
        lay.addRow(tr("Jar height"), self.jar_h)
        lay.addRow(tr("Sheet thickness"), self.thickness)
        lay.addRow(tr("Rail height"), self.rail)
        lay.addRow(tr("Style"), self.style)
        lay.addRow("", self.wall)
        lay.addRow(tr("Preview"), self.preview)
        lay.addRow("", self.note)
        bb = QDialogButtonBox(QDialogButtonBox.Cancel)
        to_sheet = QPushButton(tr("On Worksheet"))
        to_sheet.setToolTip(tr("Put the parts of the rack on the worksheet, in the free place "
                               "next to the drawing"))
        to_model = QPushButton(tr("In the model"))
        to_model.setToolTip(tr("Place the assembled rack in the model, the way it looks in a "
                               "cupboard"))
        bb.addButton(to_sheet, QDialogButtonBox.AcceptRole)
        bb.addButton(to_model, QDialogButtonBox.AcceptRole)
        bb.rejected.connect(self.reject)
        to_sheet.clicked.connect(lambda checked=False: self._choose(self.SHEET))
        to_model.clicked.connect(lambda checked=False: self._choose(self.MODEL))
        lay.addRow(bb)
        self.to_sheet, self.to_model = to_sheet, to_model
        self.refresh()

    def _choose(self, mode):
        self.mode = mode
        self.accept()

    def made(self):
        """The rack of the fields as they are, or the error the user has to act on."""
        return spice_rack.spice_rack(
            cols=int(self.cols.value()), rows=int(self.rows.value()),
            jar_d=float(self.jar_d.value()), jar_h=float(self.jar_h.value()),
            t=float(self.thickness.value()), rail=float(self.rail.value()),
            style=self.style.currentData(), wall=bool(self.wall.isChecked()))

    def options(self) -> dict:
        """What the dialog gives back: the choices the rack is cut with."""
        return {"cols": int(self.cols.value()), "rows": int(self.rows.value()),
                "jar_d": round(float(self.jar_d.value()), 3),
                "jar_h": round(float(self.jar_h.value()), 3),
                "t": round(float(self.thickness.value()), 3),
                "rail": round(float(self.rail.value()), 3),
                "style": str(self.style.currentData()),
                "wall": bool(self.wall.isChecked()), "mode": self.mode}

    def refresh(self, *_):
        """The preview and the line under it: how many jars, or what is wrong."""
        hi = 0.5 * float(self.jar_h.value())     # the rail is at most half a jar high
        if self.rail.maximum() != hi:
            self.rail.setRange(spice_rack.RAIL_MIN, hi)
        try:
            made = self.made()
        except ValueError as e:                 # a jar too fat, a rack too wide
            self.preview.set_view(None)
            self.note.setStyleSheet(f"color: {theme.color('invalid')};")
            self.note.setText(str(e))
            self.to_sheet.setEnabled(False)
            self.to_model.setEnabled(False)
            return
        self.preview.set_view(made, float(self.jar_d.value()), float(self.jar_h.value()))
        self.note.setStyleSheet("")
        w, _d, h = made["size"]
        loc = QLocale()                         # 49,5 in Dutch, like the spin boxes
        self.note.setText(tr("{n} jars, {w} × {h} mm")
                          .format(n=made["jars"],
                                  w=loc.toString(float(w), "f", 1),
                                  h=loc.toString(float(h), "f", 1)))
        self.to_sheet.setEnabled(True)
        self.to_model.setEnabled(True)


class TrebuchetPreview(QWidget):
    """The trebuchet as it comes out, for the "Trebuchet…" dialog.

    The trebuchet seen from the side - the base with its crossbars, the two A-frames, the
    arm on the axle and the counterweight box hanging below it, with the arm in grey at
    the moment of the throw - and beside it the parts as they are cut from the sheet.
    """

    MARGIN = 10
    GAP = 14.0
    #: degrees past horizontal the grey arm shows: the throw itself
    THROW = 45.0

    def __init__(self, parent=None):
        super().__init__(parent)
        self.made = None
        self.setMinimumSize(300, 200)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_view(self, made):
        """What to draw: the result of `trebuchet.trebuchet`, or None when there is none."""
        self.made = made
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#ffffff"))
        box = self.rect().adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        p.setPen(QPen(QColor("#c8c8c8")))
        p.drawRect(box)
        if not self.made or box.width() <= 0 or box.height() <= 0:
            p.setPen(QColor("#808080"))
            p.drawText(box, Qt.AlignCenter, tr("no trebuchet"))
            return
        left = QRectF(box.x(), box.y(), 0.5 * (box.width() - self.GAP), box.height())
        right = QRectF(left.right() + self.GAP, box.y(),
                       box.width() - left.width() - self.GAP, box.height())
        self._side(p, left)
        self._flat(p, right)

    def _axle(self):
        """The axle of the arm, as (y, z) in the world: the centre of the hole in the top
        of an A-frame."""
        frame = trebuchet.PANEL_LABELS["frame"]
        best = None
        for panel in self.made["panels"]:
            if str(panel.name) != frame:
                continue
            M = np.asarray(panel.matrix(), dtype=float)
            for hole in getattr(panel, "holes", ()):
                q = np.asarray(hole, dtype=float)
                w = (np.column_stack([q, np.zeros(len(q)), np.ones(len(q))]) @ M.T)[:, :3]
                z = float(w[:, 2].mean())
                if best is None or z > best[1]:
                    best = (float(w[:, 1].mean()), z)
        return best

    def _side(self, p, box):
        """The trebuchet seen from the side, with the arm grey at the throw."""
        pts = [np.asarray(panel.placed(), dtype=float)[:, 1:3]
               for panel in self.made["panels"]]
        arr = np.vstack(pts)
        lo = arr.min(axis=0)
        hi = arr.max(axis=0)
        axle = self._axle()
        if axle is not None:
            lo = np.minimum(lo, np.array(axle))
            hi = np.maximum(hi, np.array(axle))
        span = np.maximum(hi - lo, 1e-6)
        scale = min(box.width() / float(span[0]), box.height() / float(span[1]))
        ox = box.x() + 0.5 * (box.width() - float(span[0]) * scale)
        oy = box.y() + 0.5 * (box.height() - float(span[1]) * scale)

        def point(y, z):
            return QPointF(ox + (float(y) - float(lo[0])) * scale,
                           oy + (float(hi[1]) - float(z)) * scale)

        arm = trebuchet.PANEL_LABELS["arm"]
        if axle is not None:                       # the arm grey at the moment of the throw
            th = math.radians(self.THROW)
            co, si = math.cos(th), math.sin(th)
            p.setPen(QPen(QColor("#b4b4b4"), 0.8))
            p.setBrush(QBrush(QColor("#e2e2e2")))
            for panel, q in zip(self.made["panels"], pts):
                if str(panel.name) == arm:
                    rot = np.column_stack([q[:, 0] * co - (q[:, 1] - axle[1]) * si,
                                           axle[1] + q[:, 0] * si + (q[:, 1] - axle[1]) * co])
                    p.drawPolygon(QPolygonF([point(qi[0], qi[1]) for qi in rot]))
        p.setPen(QPen(QColor("#6b4a22"), 0.8))
        p.setBrush(QBrush(QColor("#dcb98a")))
        for q in pts:
            p.drawPolygon(QPolygonF([point(qi[0], qi[1]) for qi in q]))

    def _flat(self, p, box):
        """The parts as they are cut from the sheet, laid out in rows."""
        loops = [np.asarray(loop, dtype=float) for loop in self.made["cut"]]
        if not loops:
            return
        arr = np.vstack(loops)
        lo, hi = arr.min(axis=0), arr.max(axis=0)
        scale = min(box.width() / max(float(hi[0] - lo[0]), 1e-6),
                    box.height() / max(float(hi[1] - lo[1]), 1e-6))
        ox = box.x() + 0.5 * (box.width() - (float(hi[0] - lo[0])) * scale) - float(lo[0]) * scale
        oy = box.y() + 0.5 * (box.height() - (float(hi[1] - lo[1])) * scale) + float(hi[1]) * scale
        p.setPen(QPen(QColor("#6b4a22"), 0.8))
        p.setBrush(QBrush(QColor("#dcb98a")))
        for loop in loops:
            path = QPainterPath()
            path.addPolygon(QPolygonF([QPointF(ox + float(q[0]) * scale,
                                               oy - float(q[1]) * scale) for q in loop]))
            p.drawPath(path)


class TrebuchetDialog(QDialog):
    """The "Trebuchet…" dialog: a desk trebuchet for the laser or the mill.

    The length of the arm and where it turns, the width of the base, the sheet, the axle
    and the fit on the mortises; the preview shows the trebuchet from the side with the arm
    grey at the throw and the parts as they are cut. "On Worksheet" puts the parts on the
    cut layer in the free place, "In the model" places the assembled trebuchet, and the
    line under the preview says how many parts it has, how big it is and which dowels it
    needs, or what is wrong.
    """

    SHEET = "sheet"
    MODEL = "model"

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.win = win
        self.mode = self.SHEET
        self.setWindowTitle(tr("Trebuchet"))
        lay = QFormLayout(self)

        def millimetres(lo, hi, value, step=1.0, decimals=1):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(decimals)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.arm = millimetres(trebuchet.ARM_MIN, trebuchet.ARM_MAX, s.trebuchet_arm, 10.0)
        self.arm.setToolTip(tr("The length of the throwing arm"))
        self.ratio = QDoubleSpinBox()
        self.ratio.setRange(trebuchet.RATIO_MIN, trebuchet.RATIO_MAX)
        self.ratio.setDecimals(2)
        self.ratio.setSingleStep(0.05)
        self.ratio.setValue(float(s.trebuchet_ratio))
        self.ratio.setToolTip(tr("The part of the arm the axle stands from the "
                                 "counterweight end"))
        self.width = millimetres(trebuchet.WIDTH_MIN, trebuchet.WIDTH_MAX,
                                 s.trebuchet_width, 5.0)
        self.width.setToolTip(tr("The width between the two side beams of the base"))
        self.thickness = millimetres(trebuchet.T_MIN, trebuchet.T_MAX, s.trebuchet_t, 0.5)
        self.thickness.setToolTip(tr("The thickness of the sheet the trebuchet is cut from"))
        self.axle = millimetres(trebuchet.AXLE_MIN, trebuchet.AXLE_MAX, s.trebuchet_axle, 0.5)
        self.axle.setToolTip(tr("The diameter of the axle dowel the arm turns on"))
        self.fit = millimetres(trebuchet.FIT_MIN, trebuchet.FIT_MAX, s.trebuchet_fit, 0.05, 2)
        self.fit.setToolTip(tr("The room on every mortise, so the parts slide in"))

        self.preview = TrebuchetPreview()
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setTextFormat(Qt.PlainText)

        for widget in (self.arm, self.ratio, self.width, self.thickness, self.axle, self.fit):
            widget.valueChanged.connect(self.refresh)

        lay.addRow(tr("Arm length"), self.arm)
        lay.addRow(tr("Axle position"), self.ratio)
        lay.addRow(tr("Inner width"), self.width)
        lay.addRow(tr("Sheet thickness"), self.thickness)
        lay.addRow(tr("Axle diameter"), self.axle)
        lay.addRow(tr("Fit"), self.fit)
        lay.addRow(tr("Preview"), self.preview)
        lay.addRow("", self.note)
        bb = QDialogButtonBox(QDialogButtonBox.Cancel)
        to_sheet = QPushButton(tr("On Worksheet"))
        to_sheet.setToolTip(tr("Put the parts of the trebuchet on the worksheet, in the "
                               "free place next to the drawing"))
        to_model = QPushButton(tr("In the model"))
        to_model.setToolTip(tr("Place the assembled trebuchet in the model"))
        bb.addButton(to_sheet, QDialogButtonBox.AcceptRole)
        bb.addButton(to_model, QDialogButtonBox.AcceptRole)
        bb.rejected.connect(self.reject)
        to_sheet.clicked.connect(lambda checked=False: self._choose(self.SHEET))
        to_model.clicked.connect(lambda checked=False: self._choose(self.MODEL))
        lay.addRow(bb)
        self.to_sheet, self.to_model = to_sheet, to_model
        self.refresh()

    def _choose(self, mode):
        self.mode = mode
        self.accept()

    def made(self):
        """The trebuchet of the fields as they are, or the error the user has to act on."""
        return trebuchet.trebuchet(
            arm=float(self.arm.value()), ratio=float(self.ratio.value()),
            width=float(self.width.value()), t=float(self.thickness.value()),
            axle_d=float(self.axle.value()), fit=float(self.fit.value()))

    def options(self) -> dict:
        """What the dialog gives back: the choices the trebuchet is cut with."""
        return {"arm": round(float(self.arm.value()), 3),
                "ratio": round(float(self.ratio.value()), 3),
                "width": round(float(self.width.value()), 3),
                "t": round(float(self.thickness.value()), 3),
                "axle_d": round(float(self.axle.value()), 3),
                "fit": round(float(self.fit.value()), 3), "mode": self.mode}

    def refresh(self, *_):
        """The preview and the line under it: how many parts, or what is wrong."""
        try:
            made = self.made()
        except ValueError as e:                 # a base too narrow for the box
            self.preview.set_view(None)
            self.note.setStyleSheet(f"color: {theme.color('invalid')};")
            self.note.setText(str(e))
            self.to_sheet.setEnabled(False)
            self.to_model.setEnabled(False)
            return
        self.preview.set_view(made)
        self.note.setStyleSheet("")
        w, d, h = made["size"]
        dowels = made["dowels"]
        self.note.setText(
            tr("{n} parts, {w} × {d} × {h} mm, {a} and {b}\n{note}").format(
                n=len(made["parts"]), w=_mm1(w), d=_mm1(d), h=_mm1(h),
                a=f"{dowels[0][0]} {_mm1(dowels[0][1])} mm",
                b=f"{dowels[1][0]} {_mm1(dowels[1][1])} mm",
                note=made["note"]))
        self.to_sheet.setEnabled(True)
        self.to_model.setEnabled(True)


class SundialPreview(QWidget):
    """The sundial as it comes out, for the "Sundial…" dialog.

    The plate from above - the outline and the slots in red, the hour lines, the numbers
    and the latitude mark in blue - with the footprint of the gnomon in grey where it
    stands on the noon line.
    """

    MARGIN = 10

    def __init__(self, parent=None):
        super().__init__(parent)
        self.made = None
        self.setMinimumSize(240, 220)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_view(self, made):
        """What to draw: the result of `sundial.sundial`, or None when there is none."""
        self.made = made
        self.update()

    def _footprint(self):
        """The rectangle the gnomon stands in, as (x0, y0, x1, y1) on the plate."""
        gnomon = sundial.PANEL_LABELS["gnomon"]
        for panel in self.made["panels"]:
            if str(panel.name) != gnomon:
                continue
            q = np.asarray(panel.placed(), dtype=float)[:, :2]
            lo, hi = q.min(axis=0), q.max(axis=0)
            return (float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]))
        return None

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#ffffff"))
        box = self.rect().adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        p.setPen(QPen(QColor("#c8c8c8")))
        p.drawRect(box)
        loops = [] if self.made is None else list(self.made["cut"]) + list(self.made["engrave"])
        if not loops or box.width() <= 0 or box.height() <= 0:
            p.setPen(QColor("#808080"))
            p.drawText(box, Qt.AlignCenter, tr("no sundial"))
            return
        pts = np.vstack([np.asarray(q, dtype=float) for q in loops])
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        w = max(float(hi[0] - lo[0]), 1e-6)
        h = max(float(hi[1] - lo[1]), 1e-6)
        scale = min(box.width() / w, box.height() / h)
        ox = box.x() + 0.5 * (box.width() - w * scale)
        oy = box.bottom() - 0.5 * (box.height() - h * scale)

        def point(xy):
            return QPointF(ox + (float(xy[0]) - float(lo[0])) * scale,
                           oy - (float(xy[1]) - float(lo[1])) * scale)

        foot = self._footprint()
        if foot is not None:
            p.setPen(Qt.NoPen)
            p.setBrush(QBrush(QColor("#d8d8d8")))
            p.drawRect(QRectF(point((foot[0], foot[1])), point((foot[2], foot[3]))))
        for q, colour in ([(q, "#d23b3b") for q in self.made["cut"]]
                          + [(q, "#2f6fd6") for q in self.made["engrave"]]):
            q = np.asarray(q, dtype=float)
            if len(q) < 2:
                continue
            pen = QPen(QColor(colour))
            pen.setWidthF(1.2)
            p.setPen(pen)
            path = QPainterPath(point(q[0]))
            for xy in q[1:]:
                path.lineTo(point(xy))
            path.closeSubpath()                 # the loops are closed: draw the last edge
            p.drawPath(path)


class SundialDialog(QDialog):
    """The "Sundial…" dialog: a horizontal garden sundial for the laser or the mill.

    The latitude with its N/S sign and the longitude correction, the shape and the size
    of the plate, the sheet, the hours from and to and the Roman numerals; the preview
    shows the plate from above with the hour lines and the numbers and the footprint of
    the gnomon, and the line under it says how many hour lines there are, how high the
    gnomon stands and how big the plate is, or what is wrong.
    """

    SHAPES = ((tr("Round"), "round"), (tr("Square"), "square"))

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.win = win
        self.setWindowTitle(tr("Sundial"))
        lay = QFormLayout(self)

        def millimetres(lo, hi, value, step=1.0):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.latitude = QDoubleSpinBox()
        self.latitude.setRange(-sundial.LAT_MAX, sundial.LAT_MAX)
        self.latitude.setDecimals(1)
        self.latitude.setSingleStep(1.0)
        self.latitude.setSuffix(" °")
        self.latitude.setValue(float(s.sundial_latitude))
        self.latitude.setToolTip(tr("Degrees of latitude; negative = southern hemisphere"))
        self.longitude = QDoubleSpinBox()
        self.longitude.setRange(sundial.LON_MIN, sundial.LON_MAX)
        self.longitude.setDecimals(1)
        self.longitude.setSingleStep(1.0)
        self.longitude.setSuffix(" °")
        self.longitude.setValue(float(s.sundial_longitude))
        self.longitude.setToolTip(tr("The difference between your longitude and your time "
                                     "zone meridian, in degrees; the dial reads the clock "
                                     "time of your zone with it"))
        self.shape = QComboBox()
        for label, key in self.SHAPES:
            self.shape.addItem(label, key)
        self.shape.setCurrentIndex(max(0, self.shape.findData(str(s.sundial_shape))))
        self.shape.setToolTip(tr("The outline of the plate"))
        self.size = millimetres(sundial.SIZE_MIN, sundial.SIZE_MAX, s.sundial_size, 10.0)
        self.size.setToolTip(tr("The diameter of the plate, or the side of a square plate"))
        self.thickness = millimetres(sundial.T_MIN, sundial.T_MAX, s.sundial_t, 0.5)
        self.thickness.setToolTip(tr("The thickness of the sheet the sundial is cut from"))
        self.first = QSpinBox()
        self.first.setRange(sundial.HOUR_MIN, sundial.HOUR_MAX)
        self.first.setValue(int(s.sundial_first))
        self.first.setToolTip(tr("The first hour the dial shows"))
        self.last = QSpinBox()
        self.last.setRange(sundial.HOUR_MIN, sundial.HOUR_MAX)
        self.last.setValue(int(s.sundial_last))
        self.last.setToolTip(tr("The last hour the dial shows"))
        self.roman = QCheckBox(tr("Roman numerals"))
        self.roman.setToolTip(tr("The hour numbers as Roman numerals, 13 as I"))
        self.roman.setChecked(bool(s.sundial_roman))
        self.preview = SundialPreview()
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setTextFormat(Qt.PlainText)

        for widget in (self.latitude, self.longitude, self.size, self.thickness,
                       self.first, self.last):
            widget.valueChanged.connect(self.refresh)
        self.shape.currentIndexChanged.connect(self.refresh)
        self.roman.toggled.connect(self.refresh)

        lay.addRow(tr("Latitude"), self.latitude)
        lay.addRow(tr("Longitude correction"), self.longitude)
        lay.addRow(tr("Shape"), self.shape)
        lay.addRow(tr("Size"), self.size)
        lay.addRow(tr("Sheet thickness"), self.thickness)
        lay.addRow(tr("First hour"), self.first)
        lay.addRow(tr("Last hour"), self.last)
        lay.addRow("", self.roman)
        lay.addRow(tr("Preview"), self.preview)
        lay.addRow("", self.note)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)
        self.ok = bb.button(QDialogButtonBox.Ok)
        self.refresh()

    def made(self):
        """The sundial of the fields as they are, or the error the user has to act on."""
        return sundial.sundial(
            latitude=float(self.latitude.value()),
            longitude_offset=float(self.longitude.value()),
            shape=str(self.shape.currentData()), size=float(self.size.value()),
            t=float(self.thickness.value()), first=int(self.first.value()),
            last=int(self.last.value()), roman=bool(self.roman.isChecked()))

    def options(self) -> dict:
        """What the dialog gives back: the choices the sundial is cut with."""
        return {"latitude": round(float(self.latitude.value()), 3),
                "longitude_offset": round(float(self.longitude.value()), 3),
                "shape": str(self.shape.currentData()),
                "size": round(float(self.size.value()), 3),
                "t": round(float(self.thickness.value()), 3),
                "first": int(self.first.value()), "last": int(self.last.value()),
                "roman": bool(self.roman.isChecked())}

    def stats_line(self, made) -> str:
        """The line under the preview: how many hour lines, how high the gnomon and how
        big the plate."""
        return tr("{n} hour lines, gnomon {a}° high, {w} × {d} mm").format(
            n=len(made["hours"]), a=f"{abs(float(self.latitude.value())):g}",
            w=f"{float(self.size.value()):g}", d=f"{float(self.size.value()):g}")

    def refresh(self, *_):
        """The preview and the line under it: the numbers, or what is wrong."""
        try:
            made = self.made()
        except ValueError as e:                 # a latitude too close to the equator
            self.preview.set_view(None)
            self.note.setStyleSheet(f"color: {theme.color('invalid')};")
            self.note.setText(str(e))
            self.ok.setEnabled(False)
            return
        self.preview.set_view(made)
        self.note.setStyleSheet("")
        self.note.setText(f"{self.stats_line(made)}\n{made['note']}")
        self.ok.setEnabled(True)


class DollFurniturePreview(QWidget):
    """The piece of dollhouse furniture as it comes out, for the "Dollhouse Furniture…" dialog.

    The piece in an isometric view - every part in the place it has in it, with the front,
    the right side and the top showing - and beside it the parts as they are cut from the
    sheet, the way they go on the worksheet.
    """

    MARGIN = 10
    GAP = 14.0
    #: the view looks along the diagonal of a cube, so the three axes of the model come out
    #: 120 degrees apart on the screen and none of them is foreshortened more than another
    COS30 = 0.8660254037844386
    SIN30 = 0.5

    def __init__(self, parent=None):
        super().__init__(parent)
        self.made = None
        self.setMinimumSize(300, 200)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_view(self, made):
        """What to draw: the result of `doll_furniture.doll_furniture`, or None when there
        is none."""
        self.made = made
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#ffffff"))
        box = self.rect().adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        p.setPen(QPen(QColor("#c8c8c8")))
        p.drawRect(box)
        if not self.made or box.width() <= 0 or box.height() <= 0:
            p.setPen(QColor("#808080"))
            p.drawText(box, Qt.AlignCenter, tr("no furniture"))
            return
        left = QRectF(box.x(), box.y(), 0.5 * (box.width() - self.GAP), box.height())
        right = QRectF(left.right() + self.GAP, box.y(),
                       box.width() - left.width() - self.GAP, box.height())
        self._solid(p, left)
        self._flat(p, right)

    def _iso(self, q):
        """The points of one part on the screen, and how far away it is. The view looks
        along the diagonal of a cube at the front right of the piece, so the front, the
        right side and the top are the faces that show."""
        x, y, z = q[:, 0], q[:, 1], q[:, 2]
        return np.column_stack([(x + y) * self.COS30, (x - y) * self.SIN30 - z, x - y + z])

    def _solid(self, p, box):
        """The piece in the isometric view, the parts farthest away first."""
        polys = [self._iso(np.asarray(part.placed(), dtype=float))
                 for part in self.made["panels"]]
        arr = np.vstack([q[:, :2] for q in polys])
        lo, hi = arr.min(axis=0), arr.max(axis=0)
        span = np.maximum(hi - lo, 1e-6)
        scale = min(box.width() / float(span[0]), box.height() / float(span[1]))
        ox = box.x() + 0.5 * (box.width() - float(span[0]) * scale) - float(lo[0]) * scale
        oy = box.y() + 0.5 * (box.height() - float(span[1]) * scale) - float(lo[1]) * scale
        p.setPen(QPen(QColor("#6b4a22"), 0.8))
        p.setBrush(QBrush(QColor("#dcb98a")))
        for i in sorted(range(len(polys)), key=lambda k: float(polys[k][:, 2].mean())):
            p.drawPolygon(QPolygonF([QPointF(ox + float(a) * scale, oy + float(b) * scale)
                                     for a, b in polys[i][:, :2]]))

    def _flat(self, p, box):
        """The parts as they are cut from the sheet, laid out in rows."""
        loops = [np.asarray(loop, dtype=float) for loop in self.made["cut"]]
        if not loops:
            return
        arr = np.vstack(loops)
        lo, hi = arr.min(axis=0), arr.max(axis=0)
        scale = min(box.width() / max(float(hi[0] - lo[0]), 1e-6),
                    box.height() / max(float(hi[1] - lo[1]), 1e-6))
        ox = box.x() + 0.5 * (box.width() - (float(hi[0] - lo[0])) * scale) - float(lo[0]) * scale
        oy = box.y() + 0.5 * (box.height() - (float(hi[1] - lo[1])) * scale) + float(hi[1]) * scale
        p.setPen(QPen(QColor("#6b4a22"), 0.8))
        p.setBrush(QBrush(QColor("#dcb98a")))
        for loop in loops:
            path = QPainterPath()
            path.addPolygon(QPolygonF([QPointF(ox + float(q[0]) * scale,
                                               oy - float(q[1]) * scale) for q in loop]))
            p.drawPath(path)


class DollFurnitureDialog(QDialog):
    """The "Dollhouse Furniture…" dialog: a table, a chair, a bed or a cupboard for the
    dollhouse, cut from sheet and slotted together.

    Every piece is furniture of the size its full-size brother has - a table top of 1200 by
    800 millimetres at 750 high - drawn at the scale of the dollhouse, and held together
    with tabs in slots, so there is no glue. The preview shows the piece in an isometric
    view and the parts as they are cut. "On Worksheet" puts the parts on the cut layer in
    the free place, "In the model" places the assembled piece, and the line under the
    preview says how big it is and how it goes together, or what is wrong.
    """

    SHEET = "sheet"
    MODEL = "model"
    #: the pieces of furniture, as the combo box offers them
    KINDS = (("table", "Table"), ("chair", "Chair"), ("bed", "Bed"), ("cupboard", "Cupboard"))

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.win = win
        self.mode = self.SHEET
        self.setWindowTitle(tr("Dollhouse Furniture"))
        lay = QFormLayout(self)

        self.kind = QComboBox()
        for key, label in self.KINDS:
            self.kind.addItem(tr(label), key)
        index = self.kind.findData(str(s.dollfurniture_kind))
        self.kind.setCurrentIndex(index if index >= 0 else 0)
        self.kind.setToolTip(tr("The piece of furniture: a table, a chair, a bed or a cupboard"))

        self.scale = QComboBox()
        for value in doll_furniture.SCALES:
            self.scale.addItem(f"1:{value}", value)
        index = self.scale.findData(int(s.dollfurniture_scale))
        self.scale.setCurrentIndex(index if index >= 0 else 0)
        self.scale.setToolTip(tr("The scale of the dollhouse the piece is made for"))

        def millimetres(lo, hi, value, step=1.0, decimals=1):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(decimals)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.thickness = millimetres(doll_furniture.T_MIN, doll_furniture.T_MAX,
                                     s.dollfurniture_t, 0.5)
        self.thickness.setToolTip(tr("The thickness of the sheet the piece is cut from"))
        self.fit = millimetres(doll_furniture.FIT_MIN, doll_furniture.FIT_MAX,
                               s.dollfurniture_fit, 0.05, 2)
        self.fit.setToolTip(tr("The room on a slot, so a tab drops in and still holds"))

        self.preview = DollFurniturePreview()
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setTextFormat(Qt.PlainText)

        self.kind.currentIndexChanged.connect(self.refresh)
        self.scale.currentIndexChanged.connect(self.refresh)
        self.thickness.valueChanged.connect(self.refresh)
        self.fit.valueChanged.connect(self.refresh)

        lay.addRow(tr("Piece"), self.kind)
        lay.addRow(tr("Dollhouse scale"), self.scale)
        lay.addRow(tr("Sheet thickness"), self.thickness)
        lay.addRow(tr("Fit"), self.fit)
        lay.addRow(tr("Preview"), self.preview)
        lay.addRow("", self.note)
        bb = QDialogButtonBox(QDialogButtonBox.Cancel)
        to_sheet = QPushButton(tr("On Worksheet"))
        to_sheet.setToolTip(tr("Put the parts of the piece on the worksheet, in the free place "
                               "next to the drawing"))
        to_model = QPushButton(tr("In the model"))
        to_model.setToolTip(tr("Place the assembled piece in the model, the way it stands in a "
                               "dollhouse"))
        bb.addButton(to_sheet, QDialogButtonBox.AcceptRole)
        bb.addButton(to_model, QDialogButtonBox.AcceptRole)
        bb.rejected.connect(self.reject)
        to_sheet.clicked.connect(lambda checked=False: self._choose(self.SHEET))
        to_model.clicked.connect(lambda checked=False: self._choose(self.MODEL))
        lay.addRow(bb)
        self.to_sheet, self.to_model = to_sheet, to_model
        self.refresh()

    def _choose(self, mode):
        self.mode = mode
        self.accept()

    def made(self):
        """The piece of the fields as they are, or the error the user has to act on."""
        return doll_furniture.doll_furniture(
            kind=str(self.kind.currentData()), scale=int(self.scale.currentData()),
            t=float(self.thickness.value()), fit=float(self.fit.value()))

    def options(self) -> dict:
        """What the dialog gives back: the choices the piece is cut with."""
        return {"kind": str(self.kind.currentData()), "scale": int(self.scale.currentData()),
                "t": round(float(self.thickness.value()), 3),
                "fit": round(float(self.fit.value()), 3), "mode": self.mode}

    def refresh(self, *_):
        """The preview and the line under it: how big the piece is and how it goes
        together, or what is wrong."""
        try:
            made = self.made()
        except ValueError as e:                 # a sheet too thick for the piece
            self.preview.set_view(None)
            self.note.setStyleSheet(f"color: {theme.color('invalid')};")
            self.note.setText(str(e))
            self.to_sheet.setEnabled(False)
            self.to_model.setEnabled(False)
            return
        self.preview.set_view(made)
        self.note.setStyleSheet("")
        w, d, h = (float(v) for v in made["size"])
        loc = QLocale()                         # 49,5 in Dutch, like the spin boxes
        self.note.setText(tr("{w} × {d} × {h} mm at 1:{scale}, {n} parts\n{note}")
                          .format(w=loc.toString(w, "f", 1), d=loc.toString(d, "f", 1),
                                  h=loc.toString(h, "f", 1), scale=self.scale.currentData(),
                                  n=len(made["panels"]), note=made["note"]))
        self.to_sheet.setEnabled(True)
        self.to_model.setEnabled(True)


class DiceTowerPreview(QWidget):
    """The dice tower as it comes out, for the "Dice Tower…" dialog.

    The tower seen from the side - the side panel with the baffles and the ramp, the
    exit under the front and the tray in front of it, with the dotted path a die takes
    down it - and beside it the parts as they are cut from the sheet.
    """

    MARGIN = 10
    GAP = 14.0

    def __init__(self, parent=None):
        super().__init__(parent)
        self.made = None
        self.path = None
        self.setMinimumSize(300, 200)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_view(self, made, path=None):
        """What to draw: the result of `dice_tower.dice_tower`, the points of the path a
        die takes from `dice_tower.die_path`, or None when there is none."""
        self.made = made
        self.path = None if path is None else [(float(y), float(z)) for y, z in path]
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#ffffff"))
        box = self.rect().adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        p.setPen(QPen(QColor("#c8c8c8")))
        p.drawRect(box)
        if not self.made or box.width() <= 0 or box.height() <= 0:
            p.setPen(QColor("#808080"))
            p.drawText(box, Qt.AlignCenter, tr("no tower"))
            return
        left = QRectF(box.x(), box.y(), 0.5 * (box.width() - self.GAP), box.height())
        right = QRectF(left.right() + self.GAP, box.y(),
                       box.width() - left.width() - self.GAP, box.height())
        self._side(p, left)
        self._flat(p, right)

    def _side(self, p, box):
        """The tower seen from the side, with the path a die takes down it."""
        pts = [np.asarray(panel.placed(), dtype=float)[:, 1:3]
               for panel in self.made["panels"]]
        arr = np.vstack(pts)
        lo, hi = arr.min(axis=0), arr.max(axis=0)
        if self.path:
            on = np.asarray(self.path, dtype=float)
            r = 0.5 * dice_tower.DIE                     # the die drawn round both ends
            ends = np.vstack([on[[0, -1]] - r, on[[0, -1]] + r])
            lo = np.minimum(lo, np.vstack([on, ends]).min(axis=0))
            hi = np.maximum(hi, np.vstack([on, ends]).max(axis=0))
        span = np.maximum(hi - lo, 1e-6)
        scale = min(box.width() / float(span[0]), box.height() / float(span[1]))
        # point() measures from the corner lo, so the corner is all ox and oy hold
        ox = box.x() + 0.5 * (box.width() - float(span[0]) * scale)
        oy = box.y() + 0.5 * (box.height() + float(span[1]) * scale)

        def point(y, z):
            return QPointF(ox + (float(y) - float(lo[0])) * scale,
                           oy - (float(z) - float(lo[1])) * scale)

        p.setPen(QPen(QColor("#6b4a22"), 0.8))
        p.setBrush(QBrush(QColor("#dcb98a")))
        for q in pts:
            p.drawPolygon(QPolygonF([point(qi[0], qi[1]) for qi in q]))
        p.setBrush(Qt.NoBrush)
        if self.path:
            p.setPen(QPen(QColor("#808080"), 1.0, Qt.DotLine))     # the path of a die
            p.drawPolyline(QPolygonF([point(y, z) for y, z in self.path]))
            r = 0.5 * dice_tower.DIE * scale                       # the die itself
            for y, z in (self.path[0], self.path[-1]):
                c = point(y, z)
                p.drawEllipse(c, r, r)

    def _flat(self, p, box):
        """The parts as they are cut from the sheet, laid out in rows."""
        loops = [np.asarray(loop, dtype=float) for loop in self.made["cut"]]
        if not loops:
            return
        arr = np.vstack(loops)
        lo, hi = arr.min(axis=0), arr.max(axis=0)
        scale = min(box.width() / max(float(hi[0] - lo[0]), 1e-6),
                    box.height() / max(float(hi[1] - lo[1]), 1e-6))
        ox = box.x() + 0.5 * (box.width() - (float(hi[0] - lo[0])) * scale) - float(lo[0]) * scale
        oy = box.y() + 0.5 * (box.height() - (float(hi[1] - lo[1])) * scale) + float(hi[1]) * scale
        p.setPen(QPen(QColor("#6b4a22"), 0.8))
        p.setBrush(QBrush(QColor("#dcb98a")))
        for loop in loops:
            path = QPainterPath()
            path.addPolygon(QPolygonF([QPointF(ox + float(q[0]) * scale,
                                               oy - float(q[1]) * scale) for q in loop]))
            p.drawPath(path)


class DiceTowerDialog(QDialog):
    """The "Dice Tower…" dialog: a tower that tumbles dice down to a tray.

    A tall box open at the top: two side panels hold the front, the back and the
    baffles with finger joints, every baffle slopes down to the other side so the dice
    change side at every plate, the front starts above the exit where the dice come
    out, and a ramp at the bottom rolls them into the tray in front. The preview shows
    the tower from the side with the path a die takes and the parts as they are cut.
    "On Worksheet" puts the parts on the cut layer in the free place, "In the model"
    places the assembled tower, and the line under the preview says how big it is or
    what is wrong.
    """

    SHEET = "sheet"
    MODEL = "model"

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.win = win
        self.mode = self.SHEET
        self.setWindowTitle(tr("Dice Tower"))
        lay = QFormLayout(self)

        def millimetres(lo, hi, value, step=1.0, decimals=1):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(decimals)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.width = millimetres(dice_tower.W_MIN, dice_tower.W_MAX, s.dicetower_w)
        self.width.setToolTip(tr("The width of the tower from the inside, the room for the dice"))
        self.depth = millimetres(dice_tower.D_MIN, dice_tower.D_MAX, s.dicetower_d)
        self.depth.setToolTip(tr("The depth of the tower from the inside, front to back"))
        self.height = millimetres(dice_tower.H_MIN, dice_tower.H_MAX, s.dicetower_h)
        self.height.setToolTip(tr("How tall the tower is"))
        self.thickness = millimetres(dice_tower.T_MIN, dice_tower.T_MAX, s.dicetower_t, 0.5)
        self.thickness.setToolTip(tr("The thickness of the sheet the tower is cut from"))
        self.baffles = QSpinBox()
        self.baffles.setRange(dice_tower.BAF_MIN, dice_tower.BAF_MAX)
        self.baffles.setValue(int(s.dicetower_baffles))
        self.baffles.setToolTip(tr("How many plates the dice tumble over, one below the other"))
        self.angle = QDoubleSpinBox()
        self.angle.setRange(dice_tower.ANG_MIN, dice_tower.ANG_MAX)
        self.angle.setDecimals(0)
        self.angle.setSingleStep(5.0)
        self.angle.setSuffix(" °")
        self.angle.setValue(float(s.dicetower_angle))
        self.angle.setToolTip(tr("The degrees a baffle slopes down"))
        self.exit = millimetres(dice_tower.EXIT_MIN, dice_tower.H_MAX / 3.0, s.dicetower_exit_h)
        self.exit.setToolTip(tr("The opening under the front where the dice come out"))
        self.tray = QCheckBox(tr("With a tray"))
        self.tray.setChecked(bool(s.dicetower_tray))
        self.tray.setToolTip(tr("A tray in front of the tower that catches the dice"))
        self.tray_d = millimetres(dice_tower.TRAY_MIN, dice_tower.TRAY_MAX, s.dicetower_tray_d)
        self.tray_d.setToolTip(tr("How deep the tray is, front to back"))
        self.rim = millimetres(dice_tower.RIM_MIN, dice_tower.RIM_MAX, s.dicetower_rim)
        self.rim.setToolTip(tr("The height of the rim around the tray, so the dice stay in it"))

        self.preview = DiceTowerPreview()
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setTextFormat(Qt.PlainText)

        for widget in (self.width, self.depth, self.height, self.thickness, self.angle,
                       self.exit):
            widget.valueChanged.connect(self.refresh)
        self.baffles.valueChanged.connect(self.refresh)
        self.tray.toggled.connect(self.refresh)
        self.tray_d.valueChanged.connect(self.refresh)
        self.rim.valueChanged.connect(self.refresh)

        lay.addRow(tr("Inner width"), self.width)
        lay.addRow(tr("Inner depth"), self.depth)
        lay.addRow(tr("Height"), self.height)
        lay.addRow(tr("Sheet thickness"), self.thickness)
        lay.addRow(tr("Baffles"), self.baffles)
        lay.addRow(tr("Baffle angle"), self.angle)
        lay.addRow(tr("Exit height"), self.exit)
        lay.addRow("", self.tray)
        lay.addRow(tr("Tray depth"), self.tray_d)
        lay.addRow(tr("Rim height"), self.rim)
        lay.addRow(tr("Preview"), self.preview)
        lay.addRow("", self.note)
        bb = QDialogButtonBox(QDialogButtonBox.Cancel)
        to_sheet = QPushButton(tr("On Worksheet"))
        to_sheet.setToolTip(tr("Put the parts of the tower on the worksheet, in the free place "
                               "next to the drawing"))
        to_model = QPushButton(tr("In the model"))
        to_model.setToolTip(tr("Place the assembled tower in the model, the way it stands on a "
                               "table"))
        bb.addButton(to_sheet, QDialogButtonBox.AcceptRole)
        bb.addButton(to_model, QDialogButtonBox.AcceptRole)
        bb.rejected.connect(self.reject)
        to_sheet.clicked.connect(lambda checked=False: self._choose(self.SHEET))
        to_model.clicked.connect(lambda checked=False: self._choose(self.MODEL))
        lay.addRow(bb)
        self.to_sheet, self.to_model = to_sheet, to_model
        self.refresh()

    def _choose(self, mode):
        self.mode = mode
        self.accept()

    def made(self):
        """The tower of the fields as they are, or the error the user has to act on."""
        return dice_tower.dice_tower(
            w=float(self.width.value()), d=float(self.depth.value()),
            h=float(self.height.value()), t=float(self.thickness.value()),
            baffles=int(self.baffles.value()), angle=float(self.angle.value()),
            exit_h=float(self.exit.value()), tray=bool(self.tray.isChecked()),
            d_tray=float(self.tray_d.value()), rim=float(self.rim.value()))

    def options(self) -> dict:
        """What the dialog gives back: the choices the tower is cut with."""
        return {"w": round(float(self.width.value()), 3),
                "d": round(float(self.depth.value()), 3),
                "h": round(float(self.height.value()), 3),
                "t": round(float(self.thickness.value()), 3),
                "baffles": int(self.baffles.value()),
                "angle": round(float(self.angle.value()), 3),
                "exit_h": round(float(self.exit.value()), 3),
                "tray": bool(self.tray.isChecked()),
                "d_tray": round(float(self.tray_d.value()), 3),
                "rim": round(float(self.rim.value()), 3), "mode": self.mode}

    def refresh(self, *_):
        """The preview and the line under it: how big the tower is, or what is wrong."""
        self.tray_d.setEnabled(self.tray.isChecked())
        self.rim.setEnabled(self.tray.isChecked())
        hi = float(self.height.value()) / 3.0      # the exit is at most a third of the height
        if self.exit.maximum() != hi:
            self.exit.setRange(dice_tower.EXIT_MIN, hi)
        try:
            made = self.made()
        except ValueError as e:                 # a die that gets stuck, a tower too small
            self.preview.set_view(None)
            self.note.setStyleSheet(f"color: {theme.color('invalid')};")
            self.note.setText(str(e))
            self.to_sheet.setEnabled(False)
            self.to_model.setEnabled(False)
            return
        w, d, h = made["size"]
        loc = QLocale()                         # 49,5 in Dutch, like the spin boxes
        size = tr("{w} × {d} × {h} mm")
        size = size.format(w=loc.toString(float(w), "f", 1),
                           d=loc.toString(float(d), "f", 1),
                           h=loc.toString(float(h), "f", 1))
        self.preview.set_view(made, dice_tower.die_path(
            w=float(self.width.value()), d=float(self.depth.value()),
            h=float(self.height.value()), t=float(self.thickness.value()),
            baffles=int(self.baffles.value()), angle=float(self.angle.value()),
            exit_h=float(self.exit.value()), tray=bool(self.tray.isChecked()),
            d_tray=float(self.tray_d.value())) if made["path_ok"] else None)
        self.to_sheet.setEnabled(True)
        self.to_model.setEnabled(True)
        if made["path_ok"]:
            self.note.setStyleSheet("")
            self.note.setText(size + "\n" + made["note"])
        else:                                   # a die that barely fits gets stuck on the ramp
            self.note.setStyleSheet(f"color: {theme.color('invalid')};")
            self.note.setText(size + "\n"
                              + tr("A d20 would get stuck: make the tower deeper or use "
                                   "fewer baffles."))


class AutomatonPreview(QWidget):
    """The automaton as it comes out, for the "Automaton…" dialog.

    The automaton seen from the front at angle 0 - the open frame with the cams, the
    followers and the crank - and beneath it the height of every follower over one turn
    of the shaft, as a small graph per cam.
    """

    MARGIN = 10
    GAP = 14.0
    #: the part of the height the graphs of the followers take
    GRAPH_F = 0.38

    def __init__(self, parent=None):
        super().__init__(parent)
        self.made = None
        self.setMinimumSize(300, 240)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_view(self, made):
        """What to draw: the result of `automaton.automaton`, or None when there is none."""
        self.made = made
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#ffffff"))
        box = self.rect().adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        p.setPen(QPen(QColor("#c8c8c8")))
        p.drawRect(box)
        if not self.made or box.width() <= 0 or box.height() <= 0:
            p.setPen(QColor("#808080"))
            p.drawText(box, Qt.AlignCenter, tr("no automaton"))
            return
        motions = self.made["motion"]
        high = box.height() - (box.height() * self.GRAPH_F if motions else 0.0)
        top = QRectF(box.x(), box.y(), box.width(), high - 0.5 * self.GAP)
        bottom = QRectF(box.x(), top.bottom() + self.GAP, box.width(),
                        box.height() - top.height() - self.GAP)
        self._front(p, top)
        self._graphs(p, bottom, motions)

    def _front(self, p, box):
        """The automaton from the front, the parts farthest away first."""
        polys = []
        for panel in self.made["panels"]:
            q = np.asarray(panel.placed(), dtype=float)
            polys.append((float(q[:, 1].mean()), q[:, [0, 2]]))
        arr = np.vstack([q for _y, q in polys])
        lo, hi = arr.min(axis=0), arr.max(axis=0)
        span = np.maximum(hi - lo, 1e-6)
        scale = min(box.width() / float(span[0]), box.height() / float(span[1]))
        ox = box.x() + 0.5 * (box.width() - float(span[0]) * scale)
        oy = box.y() + 0.5 * (box.height() + float(span[1]) * scale)

        def point(x, z):
            return QPointF(ox + (float(x) - float(lo[0])) * scale,
                           oy - (float(z) - float(lo[1])) * scale)

        p.setPen(QPen(QColor("#6b4a22"), 0.8))
        p.setBrush(QBrush(QColor("#dcb98a")))
        for _y, q in sorted(polys, key=lambda pq: -pq[0]):
            p.drawPolygon(QPolygonF([point(a, b) for a, b in q]))

    def _graphs(self, p, box, motions):
        """The height of every follower over one turn of the shaft, one graph per cam."""
        n = len(motions)
        if not n:
            return
        band = box.height() / n
        p.setBrush(Qt.NoBrush)
        for k, m in enumerate(motions):
            h = np.asarray(m, dtype=float)
            rect = QRectF(box.x(), box.y() + k * band + 2.0, box.width(), band - 4.0)
            p.setPen(QPen(QColor("#c8c8c8"), 0.5))
            p.drawLine(rect.topLeft(), rect.bottomLeft())        # the axis of the graph
            p.drawLine(rect.bottomLeft(), rect.bottomRight())
            hi = max(float(h.max()), 1e-6)
            pts = [QPointF(rect.x() + float(i) / max(len(h) - 1, 1) * rect.width(),
                           rect.bottom() - float(v) / hi * (rect.height() - 2.0))
                   for i, v in enumerate(h)]
            p.setPen(QPen(QColor("#6b4a22"), 1.2))
            p.drawPolyline(QPolygonF(pts))


class AutomatonDialog(QDialog):
    """The "Automaton…" dialog: a crank-driven automaton box for the laser.

    The size of the open frame, the sheet, the crankshaft and the cams: how many there
    are, which kind every one is, how big they are and how far the followers rise; the
    preview shows the automaton from the front at angle 0 with the follower heights over
    one turn beneath it. "On Worksheet" puts the parts on the cut layer in the free
    place, "In the model" places the assembled automaton, and the line under the preview
    says how many cams, the lift and the size, or what is wrong.
    """

    SHEET = "sheet"
    MODEL = "model"
    #: the cam kinds, as the combo boxes offer them
    KIND_ITEMS = (("eccentric", "Eccentric"), ("snail", "Snail"), ("egg", "Egg"),
                  ("double", "Double"))

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.win = win
        self.mode = self.SHEET
        self.setWindowTitle(tr("Automaton"))
        lay = QFormLayout(self)

        def millimetres(lo, hi, value, step=1.0, decimals=1):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(decimals)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.width = millimetres(automaton.SIZE_MIN, automaton.SIZE_MAX, s.automaton_w, 10.0)
        self.width.setToolTip(tr("The width of the box from the outside"))
        self.depth = millimetres(automaton.SIZE_MIN, automaton.SIZE_MAX, s.automaton_d, 10.0)
        self.depth.setToolTip(tr("The depth of the box from the outside, front to back"))
        self.height = millimetres(automaton.SIZE_MIN, automaton.SIZE_MAX, s.automaton_h, 10.0)
        self.height.setToolTip(tr("How tall the box is"))
        self.thickness = millimetres(automaton.T_MIN, automaton.T_MAX, s.automaton_t, 0.5)
        self.thickness.setToolTip(tr("The thickness of the sheet the automaton is cut from"))
        self.shaft = millimetres(automaton.SHAFT_MIN, automaton.SHAFT_MAX, s.automaton_shaft,
                                 0.5)
        self.shaft.setToolTip(tr("The diameter of the crankshaft dowel the cams turn on"))
        self.cams = QSpinBox()
        self.cams.setRange(automaton.CAMS_MIN, automaton.CAMS_MAX)
        self.cams.setValue(int(s.automaton_cams))
        self.cams.setToolTip(tr("How many cams the crankshaft carries"))
        saved = [str(k).strip() for k in str(s.automaton_kinds).split(",") if str(k).strip()]
        saved += [automaton.KINDS_DEFAULT[i % len(automaton.KINDS_DEFAULT)]
                  for i in range(len(saved), automaton.CAMS_MAX)]
        self.kind_boxes = []
        for i in range(automaton.CAMS_MAX):
            box = QComboBox()
            for key, label in self.KIND_ITEMS:
                box.addItem(tr(label), key)
            index = box.findData(saved[i])
            box.setCurrentIndex(index if index >= 0 else 0)
            box.setToolTip(tr("The kind of cam {n}: how the follower walks")
                           .format(n=i + 1))
            box.currentIndexChanged.connect(self.refresh)
            self.kind_boxes.append(box)
        self.cam = millimetres(automaton.CAM_MIN, automaton.CAM_MAX, s.automaton_cam, 5.0)
        self.cam.setToolTip(tr("The diameter of the cams"))
        self.lift = millimetres(automaton.LIFT_MIN, automaton.LIFT_MAX, s.automaton_lift, 1.0)
        self.lift.setToolTip(tr("How far the followers rise over one turn of the shaft"))

        self.preview = AutomatonPreview()
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setTextFormat(Qt.PlainText)

        for widget in (self.width, self.depth, self.height, self.thickness, self.shaft,
                       self.cam, self.lift):
            widget.valueChanged.connect(self.refresh)
        self.cams.valueChanged.connect(self._cams_changed)

        lay.addRow(tr("Width"), self.width)
        lay.addRow(tr("Depth"), self.depth)
        lay.addRow(tr("Height"), self.height)
        lay.addRow(tr("Sheet thickness"), self.thickness)
        lay.addRow(tr("Shaft diameter"), self.shaft)
        lay.addRow(tr("Number of cams"), self.cams)
        for i, box in enumerate(self.kind_boxes):
            lay.addRow(tr("Cam {n}").format(n=i + 1), box)
        lay.addRow(tr("Cam size"), self.cam)
        lay.addRow(tr("Lift"), self.lift)
        lay.addRow(tr("Preview"), self.preview)
        lay.addRow("", self.note)
        bb = QDialogButtonBox(QDialogButtonBox.Cancel)
        to_sheet = QPushButton(tr("On Worksheet"))
        to_sheet.setToolTip(tr("Put the parts of the automaton on the worksheet, in the "
                               "free place next to the drawing"))
        to_model = QPushButton(tr("In the model"))
        to_model.setToolTip(tr("Place the assembled automaton in the model"))
        bb.addButton(to_sheet, QDialogButtonBox.AcceptRole)
        bb.addButton(to_model, QDialogButtonBox.AcceptRole)
        bb.rejected.connect(self.reject)
        to_sheet.clicked.connect(lambda checked=False: self._choose(self.SHEET))
        to_model.clicked.connect(lambda checked=False: self._choose(self.MODEL))
        lay.addRow(bb)
        self.to_sheet, self.to_model = to_sheet, to_model
        self._cams_changed()

    def _choose(self, mode):
        self.mode = mode
        self.accept()

    def _cams_changed(self, *_):
        """The kind combo boxes of the cams that are not there are disabled."""
        n = int(self.cams.value())
        for i, box in enumerate(self.kind_boxes):
            box.setEnabled(i < n)
        self.refresh()

    def kinds(self) -> list:
        """The cam kind of every cam, in the order of the shaft."""
        return [str(box.currentData()) for box in self.kind_boxes[:int(self.cams.value())]]

    def made(self):
        """The automaton of the fields as they are, or the error the user has to act on."""
        return automaton.automaton(
            width=float(self.width.value()), depth=float(self.depth.value()),
            height=float(self.height.value()), t=float(self.thickness.value()),
            shaft=float(self.shaft.value()), cams=int(self.cams.value()),
            kinds=self.kinds(), cam=float(self.cam.value()), lift=float(self.lift.value()))

    def options(self) -> dict:
        """What the dialog gives back: the choices the automaton is cut with."""
        return {"width": round(float(self.width.value()), 3),
                "depth": round(float(self.depth.value()), 3),
                "height": round(float(self.height.value()), 3),
                "t": round(float(self.thickness.value()), 3),
                "shaft": round(float(self.shaft.value()), 3),
                "cams": int(self.cams.value()), "kinds": self.kinds(),
                "cam": round(float(self.cam.value()), 3),
                "lift": round(float(self.lift.value()), 3), "mode": self.mode}

    def refresh(self, *_):
        """The preview and the line under it: how many cams, the lift and the size, or
        what is wrong."""
        try:
            made = self.made()
        except ValueError as e:                 # cams too big for the frame
            self.preview.set_view(None)
            self.note.setStyleSheet(f"color: {theme.color('invalid')};")
            self.note.setText(str(e))
            self.to_sheet.setEnabled(False)
            self.to_model.setEnabled(False)
            return
        self.preview.set_view(made)
        self.note.setStyleSheet("")
        self.note.setText(tr("{n} cams, lift {l} mm, {w} × {d} × {h} mm\n{note}").format(
            n=int(self.cams.value()), l=_mm1(float(self.lift.value())),
            w=_mm1(float(self.width.value())), d=_mm1(float(self.depth.value())),
            h=_mm1(float(self.height.value())), note=made["note"]))
        self.to_sheet.setEnabled(True)
        self.to_model.setEnabled(True)


class TrussBridgePreview(QWidget):
    """The truss bridge as it comes out, for the "Truss Bridge…" dialog.

    The bridge seen from the side - a side frame with the triangles of its truss as
    openings, the cross beams at the nodes and the deck that lies on them - and beside it
    the parts as they are cut from the sheet.
    """

    MARGIN = 10
    GAP = 14.0

    def __init__(self, parent=None):
        super().__init__(parent)
        self.made = None
        self.setMinimumSize(300, 200)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_view(self, made):
        """What to draw: the result of `truss_bridge.truss_bridge`, or None when there is none."""
        self.made = made
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#ffffff"))
        box = self.rect().adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        p.setPen(QPen(QColor("#c8c8c8")))
        p.drawRect(box)
        if not self.made or box.width() <= 0 or box.height() <= 0:
            p.setPen(QColor("#808080"))
            p.drawText(box, Qt.AlignCenter, tr("no bridge"))
            return
        left = QRectF(box.x(), box.y(), 0.5 * (box.width() - self.GAP), box.height())
        right = QRectF(left.right() + self.GAP, box.y(),
                       box.width() - left.width() - self.GAP, box.height())
        self._side(p, left)
        self._flat(p, right)

    def _side(self, p, box):
        """The bridge seen from the side: x to the right and z up. The frame comes from its
        own contour, with the triangles of the truss as openings; the beams and the deck
        are the silhouettes of the panels in their place - a panel seen edge-on is a line
        from the side, so its silhouette grows by the sheet thickness."""
        truss = truss_bridge.PANEL_LABELS["truss"]
        frames = [panel for panel in self.made["panels"] if str(panel.name) == truss]
        sil = []
        for panel in self.made["panels"]:
            q = np.asarray(panel.placed(), dtype=float)
            n = np.asarray(panel.matrix(), dtype=float)[:3, 2] * float(panel.thickness)
            xlo, xhi = float(q[:, 0].min()), float(q[:, 0].max())
            zlo, zhi = float(q[:, 2].min()), float(q[:, 2].max())
            if xhi - xlo < 1e-6:
                xlo, xhi = (xlo + n[0], xhi) if n[0] < 0.0 else (xlo, xhi + n[0])
            if zhi - zlo < 1e-6:
                zlo, zhi = (zlo + n[2], zhi) if n[2] < 0.0 else (zlo, zhi + n[2])
            sil.append((panel, xlo, xhi, zlo, zhi))
        corners = np.array([[s[1], s[3]] for s in sil] + [[s[2], s[4]] for s in sil])
        for panel in frames:
            corners = np.vstack([corners, np.asarray(panel.points, dtype=float)])
        lo, hi = corners.min(axis=0), corners.max(axis=0)
        scale = min(box.width() / max(float(hi[0] - lo[0]), 1e-6),
                    box.height() / max(float(hi[1] - lo[1]), 1e-6))
        ox = box.x() + 0.5 * (box.width() - float(hi[0] - lo[0]) * scale) - float(lo[0]) * scale
        oy = box.y() + 0.5 * (box.height() - float(hi[1] - lo[1]) * scale) + float(hi[1]) * scale

        def point(x, z):
            return QPointF(ox + (float(x) - float(lo[0])) * scale,
                           oy - (float(z) - float(lo[1])) * scale)

        wood, line = QBrush(QColor("#dcb98a")), QPen(QColor("#6b4a22"), 0.8)
        for panel in frames:
            p.setPen(line)
            p.setBrush(wood)
            p.drawPolygon(QPolygonF([point(qi[0], qi[1])
                                     for qi in np.asarray(panel.points, dtype=float)]))
            p.setBrush(QBrush(QColor("#ffffff")))     # the triangles of the truss
            for hole in getattr(panel, "holes", ()):
                p.drawPolygon(QPolygonF([point(qi[0], qi[1])
                                         for qi in np.asarray(hole, dtype=float)]))
        for panel, xlo, xhi, zlo, zhi in sil:         # the beams and the deck
            if str(panel.name) == truss:
                continue
            p.setPen(Qt.NoPen)
            p.setBrush(wood)
            p.drawPolygon(QPolygonF([point(xlo, zlo), point(xhi, zlo),
                                     point(xhi, zhi), point(xlo, zhi)]))

    def _flat(self, p, box):
        """The parts as they are cut from the sheet, laid out in rows."""
        parts = self.made["parts"]
        if not parts:
            return
        loops = [np.asarray(loop, dtype=float)
                 for part in parts for loop in [part["loop"]] + list(part["holes"])]
        arr = np.vstack(loops)
        lo, hi = arr.min(axis=0), arr.max(axis=0)
        scale = min(box.width() / max(float(hi[0] - lo[0]), 1e-6),
                    box.height() / max(float(hi[1] - lo[1]), 1e-6))
        ox = box.x() + 0.5 * (box.width() - (float(hi[0] - lo[0])) * scale) - float(lo[0]) * scale
        oy = box.y() + 0.5 * (box.height() - (float(hi[1] - lo[1])) * scale) + float(hi[1]) * scale
        p.setPen(QPen(QColor("#6b4a22"), 0.8))
        for part in parts:
            p.setBrush(QBrush(QColor("#dcb98a")))
            p.drawPolygon(QPolygonF([QPointF(ox + float(q[0]) * scale, oy - float(q[1]) * scale)
                                     for q in np.asarray(part["loop"], dtype=float)]))
            p.setBrush(QBrush(QColor("#ffffff")))       # the holes of the frame
            for hole in part["holes"]:
                p.drawPolygon(QPolygonF([QPointF(ox + float(q[0]) * scale, oy - float(q[1]) * scale)
                                         for q in np.asarray(hole, dtype=float)]))


class TrussBridgeDialog(QDialog):
    """The "Truss Bridge…" dialog: a bridge of flat plywood parts, for the laser or the mill.

    Two side frames hold the bridge apart: the bars of the truss - Warren, Pratt or Howe -
    with the triangles of the truss as openings, cross beams that slide into slots of the
    chords and a deck that lies on the bottom beams. The preview shows the bridge from the
    side and the parts as they are cut. "On Worksheet" puts the parts on the cut layer in
    the free place, "In the model" places the assembled bridge, and the line under the
    preview says how much plywood the bridge weighs and how big it is, or what is wrong.
    """

    SHEET = "sheet"
    MODEL = "model"

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.win = win
        self.mode = self.SHEET
        self.setWindowTitle(tr("Truss Bridge"))
        lay = QFormLayout(self)

        def millimetres(lo, hi, value, step=1.0, decimals=1):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(decimals)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.kind = QComboBox()
        for label, key in ((tr("Warren"), "warren"), (tr("Pratt"), "pratt"),
                           (tr("Howe"), "howe")):
            self.kind.addItem(label, key)
        self.kind.setToolTip(tr("The kind of truss: Warren, Pratt or Howe"))
        kind = str(s.trussbridge_kind or "warren")
        self.kind.setCurrentIndex(truss_bridge.KINDS.index(kind) if kind in
                                  truss_bridge.KINDS else 0)

        self.span = millimetres(truss_bridge.SPAN_MIN, truss_bridge.SPAN_MAX,
                                s.trussbridge_span, 10.0, 0)
        self.span.setToolTip(tr("The distance the bridge spans between its two supports"))
        self.height = millimetres(truss_bridge.HEIGHT_MIN, 0.5 * truss_bridge.SPAN_MAX,
                                  s.trussbridge_height, 5.0, 0)
        self.height.setToolTip(tr("How high the truss is at its middle"))
        self.bays = QSpinBox()
        self.bays.setRange(truss_bridge.BAYS_MIN, truss_bridge.BAYS_MAX)
        self.bays.setValue(int(s.trussbridge_bays))
        self.bays.setToolTip(tr("How many bays the truss has along its length"))
        self.member = millimetres(truss_bridge.MEMBER_MIN, truss_bridge.MEMBER_MAX,
                                  s.trussbridge_member, 0.5)
        self.member.setToolTip(tr("The width of the bars of the truss"))
        self.width = millimetres(truss_bridge.WIDTH_MIN, truss_bridge.WIDTH_MAX,
                                 s.trussbridge_width, 5.0, 0)
        self.width.setToolTip(tr("The clear width between the two frames"))
        self.thickness = millimetres(truss_bridge.T_MIN, truss_bridge.T_MAX,
                                     s.trussbridge_t, 0.5)
        self.thickness.setToolTip(tr("The thickness of the sheet the bridge is cut from"))

        self.preview = TrussBridgePreview()
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setTextFormat(Qt.PlainText)

        for widget in (self.span, self.height, self.bays, self.member, self.width,
                       self.thickness):
            widget.valueChanged.connect(self.refresh)
        self.kind.currentIndexChanged.connect(self.refresh)

        lay.addRow(tr("Kind"), self.kind)
        lay.addRow(tr("Span"), self.span)
        lay.addRow(tr("Height"), self.height)
        lay.addRow(tr("Bays"), self.bays)
        lay.addRow(tr("Bar width"), self.member)
        lay.addRow(tr("Width"), self.width)
        lay.addRow(tr("Sheet thickness"), self.thickness)
        lay.addRow(tr("Preview"), self.preview)
        lay.addRow("", self.note)
        bb = QDialogButtonBox(QDialogButtonBox.Cancel)
        to_sheet = QPushButton(tr("On Worksheet"))
        to_sheet.setToolTip(tr("Put the parts of the bridge on the worksheet, in the free "
                               "place next to the drawing"))
        to_model = QPushButton(tr("In the model"))
        to_model.setToolTip(tr("Place the assembled bridge in the model, the way it stands"))
        bb.addButton(to_sheet, QDialogButtonBox.AcceptRole)
        bb.addButton(to_model, QDialogButtonBox.AcceptRole)
        bb.rejected.connect(self.reject)
        to_sheet.clicked.connect(lambda checked=False: self._choose(self.SHEET))
        to_model.clicked.connect(lambda checked=False: self._choose(self.MODEL))
        lay.addRow(bb)
        self.to_sheet, self.to_model = to_sheet, to_model
        self.refresh()

    def _choose(self, mode):
        self.mode = mode
        self.accept()

    def made(self):
        """The bridge of the fields as they are, or the error the user has to act on."""
        return truss_bridge.truss_bridge(
            kind=str(self.kind.currentData()), span=float(self.span.value()),
            height=float(self.height.value()), bays=int(self.bays.value()),
            member=float(self.member.value()), width=float(self.width.value()),
            t=float(self.thickness.value()))

    def options(self) -> dict:
        """What the dialog gives back: the choices the bridge is cut with."""
        return {"kind": str(self.kind.currentData()),
                "span": round(float(self.span.value()), 3),
                "height": round(float(self.height.value()), 3),
                "bays": int(self.bays.value()),
                "member": round(float(self.member.value()), 3),
                "width": round(float(self.width.value()), 3),
                "t": round(float(self.thickness.value()), 3), "mode": self.mode}

    def refresh(self, *_):
        """The preview and the line under it: how much plywood, or what is wrong."""
        hi = 0.5 * float(self.span.value())     # the truss is at most half the span high
        if self.height.maximum() != hi:
            self.height.setRange(truss_bridge.HEIGHT_MIN, hi)
        try:
            made = self.made()
        except ValueError as e:                 # odd bays, bays too short for the bars
            self.preview.set_view(None)
            self.note.setStyleSheet(f"color: {theme.color('invalid')};")
            self.note.setText(str(e))
            self.to_sheet.setEnabled(False)
            self.to_model.setEnabled(False)
            return
        self.preview.set_view(made)
        self.note.setStyleSheet("")
        w, d, h = made["size"]
        loc = QLocale()                         # 49,5 in Dutch, like the spin boxes
        self.note.setText(tr("{note}, {w} × {d} × {h} mm")
                          .format(note=made["note"],
                                  w=loc.toString(float(w), "f", 1),
                                  d=loc.toString(float(d), "f", 1),
                                  h=loc.toString(float(h), "f", 1)))
        self.to_sheet.setEnabled(True)
        self.to_model.setEnabled(True)


class XylophonePreview(QWidget):
    """The xylophone as it comes out, for the "Xylophone…" dialog.

    The xylophone seen from above - the bars with their note names, the two rails under
    them and the spacers at the ends - and beside it the parts as they are cut from the
    sheet, the engraving in blue.
    """

    MARGIN = 10
    GAP = 14.0

    def __init__(self, parent=None):
        super().__init__(parent)
        self.made = None
        self.setMinimumSize(300, 200)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_view(self, made):
        """What to draw: the result of `xylophone.xylophone`, or None when there is none."""
        self.made = made
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#ffffff"))
        box = self.rect().adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        p.setPen(QPen(QColor("#c8c8c8")))
        p.drawRect(box)
        if not self.made or box.width() <= 0 or box.height() <= 0:
            p.setPen(QColor("#808080"))
            p.drawText(box, Qt.AlignCenter, tr("no xylophone"))
            return
        left = QRectF(box.x(), box.y(), 0.5 * (box.width() - self.GAP), box.height())
        right = QRectF(left.right() + self.GAP, box.y(),
                       box.width() - left.width() - self.GAP, box.height())
        self._top(p, left)
        self._flat(p, right)

    def _top(self, p, box):
        """The xylophone seen from above: x to the right and y up. The rails and the
        spacers come first and the bars lie on top of them, with the note name of every
        bar in the middle of the bar."""
        bar = xylophone.PANEL_LABELS["bar"]
        below, bars = [], []
        for panel in self.made["panels"]:
            q = np.asarray(panel.placed(), dtype=float)
            (bars if str(panel.name) == bar else below).append((panel, q))
        arr = np.vstack([q[:, :2] for _panel, q in below + bars])
        lo, hi = arr.min(axis=0), arr.max(axis=0)
        span = np.maximum(hi - lo, 1e-6)
        scale = min(box.width() / float(span[0]), box.height() / float(span[1]))
        ox = box.x() + 0.5 * (box.width() - float(span[0]) * scale)
        oy = box.y() + 0.5 * (box.height() + float(span[1]) * scale)

        def point(x, y):
            return QPointF(ox + (float(x) - float(lo[0])) * scale,
                           oy - (float(y) - float(lo[1])) * scale)

        for panel, q in below:
            p.setPen(QPen(QColor("#6b4a22"), 0.8))
            p.setBrush(QBrush(QColor("#dcb98a")))
            p.drawPolygon(QPolygonF([point(qi[0], qi[1]) for qi in q]))
            self._holes(p, panel, point)
        for (panel, q), note in zip(bars, self.made["bars"]):
            p.setPen(QPen(QColor("#6b4a22"), 0.8))
            p.setBrush(QBrush(QColor("#dcb98a")))
            p.drawPolygon(QPolygonF([point(qi[0], qi[1]) for qi in q]))
            self._holes(p, panel, point)
            w = float(q[:, 0].max() - q[:, 0].min()) * scale
            a = point(float(q[:, 0].min()), float(q[:, 1].max()))
            f = QFont()
            f.setPixelSize(max(7, int(0.4 * w)))
            p.setFont(f)
            p.setPen(QPen(QColor("#6b4a22")))
            p.drawText(QRectF(a.x(), a.y(), w,
                              float(q[:, 1].max() - q[:, 1].min()) * scale),
                       Qt.AlignCenter, str(note["note"]))

    def _holes(self, p, panel, point):
        """The holes of one panel, in its place in the instrument."""
        p.setPen(QPen(QColor("#6b4a22"), 0.8))
        p.setBrush(QBrush(QColor("#ffffff")))
        for hole in getattr(panel, "holes", ()):
            q = np.asarray(panel.placed(np.asarray(hole, dtype=float)), dtype=float)
            p.drawPolygon(QPolygonF([point(qi[0], qi[1]) for qi in q]))

    def _flat(self, p, box):
        """The parts as they are cut from the sheet, laid out in rows: the contours in
        wood, the holes white and the engraving in blue."""
        parts = self.made["parts"]
        if not parts:
            return
        loops = [np.asarray(loop, dtype=float)
                 for part in parts for loop in [part["loop"]] + list(part["holes"])]
        arr = np.vstack(loops)
        lo, hi = arr.min(axis=0), arr.max(axis=0)
        scale = min(box.width() / max(float(hi[0] - lo[0]), 1e-6),
                    box.height() / max(float(hi[1] - lo[1]), 1e-6))
        ox = box.x() + 0.5 * (box.width() - (float(hi[0] - lo[0])) * scale) - float(lo[0]) * scale
        oy = box.y() + 0.5 * (box.height() - (float(hi[1] - lo[1])) * scale) + float(hi[1]) * scale

        def point(q):
            return QPointF(ox + float(q[0]) * scale, oy - float(q[1]) * scale)

        for part in parts:
            p.setPen(QPen(QColor("#6b4a22"), 0.8))
            p.setBrush(QBrush(QColor("#dcb98a")))
            p.drawPolygon(QPolygonF([point(q) for q in np.asarray(part["loop"], dtype=float)]))
            p.setBrush(QBrush(QColor("#ffffff")))       # the holes of the parts
            for hole in part["holes"]:
                p.drawPolygon(QPolygonF([point(q) for q in np.asarray(hole, dtype=float)]))
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor("#0000ff"), 0.8))          # the engraving of the bars
        for part in parts:
            for loop in part["engrave"]:
                p.drawPolygon(QPolygonF([point(q) for q in np.asarray(loop, dtype=float)]))


class XylophoneDialog(QDialog):
    """The "Xylophone…" dialog: a xylophone of flat wooden bars, for the laser or the mill.

    The bars run from the lowest note you pick up over a major, pentatonic or chromatic
    scale; their lengths follow the thickness of the sheet and the speed of sound in the
    material - measured, or taken from the table of materials. The preview shows the
    xylophone from above with the note names and the parts as they are cut. "On Worksheet"
    puts the parts on the cut layer in the free place, "In the model" places the assembled
    xylophone, and the line under the preview says how many bars there are and how long
    they are, or what is wrong.
    """

    SHEET = "sheet"
    MODEL = "model"

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.win = win
        self.mode = self.SHEET
        self.setWindowTitle(tr("Xylophone"))
        lay = QFormLayout(self)

        def millimetres(lo, hi, value, step=1.0, decimals=1):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(decimals)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.low = QComboBox()
        self.low.setEditable(True)
        self.low.addItems(xylophone.all_notes())
        self.low.setCurrentText(str(s.xylophone_low or "C5"))
        self.low.setToolTip(tr("The lowest bar of the xylophone, from C3 to B7"))
        self.count = QSpinBox()
        self.count.setRange(xylophone.COUNT_MIN, xylophone.COUNT_MAX)
        self.count.setValue(int(s.xylophone_count))
        self.count.setToolTip(tr("How many bars the xylophone has"))
        self.scale = QComboBox()
        for label, key in ((tr("Major"), "major"), (tr("Pentatonic"), "pentatonic"),
                           (tr("Chromatic"), "chromatic")):
            self.scale.addItem(label, key)
        self.scale.setToolTip(tr("The steps between the bars: major, pentatonic or chromatic"))
        kind = str(s.xylophone_scale or "major")
        self.scale.setCurrentIndex(xylophone.SCALES.index(kind) if kind in
                                  xylophone.SCALES else 0)
        self.material = QComboBox()
        for key in xylophone.MATERIALS:
            self.material.addItem(tr(key), key)
        self.material.setToolTip(tr("The material the bars are cut from"))
        mat = str(s.xylophone_material or "birch plywood")
        self.material.setCurrentIndex(list(xylophone.MATERIALS).index(mat)
                                      if mat in xylophone.MATERIALS else 0)
        self.speed = QDoubleSpinBox()
        self.speed.setRange(0.0, xylophone.SPEED_MAX)
        self.speed.setDecimals(0)
        self.speed.setSingleStep(10.0)
        self.speed.setSuffix(" m/s")
        self.speed.setValue(float(s.xylophone_speed))
        self.speed.setToolTip(tr("The speed of sound measured in your material, or 0 to take "
                                 "the material above"))
        self.thickness = millimetres(xylophone.T_MIN, xylophone.T_MAX, s.xylophone_t, 0.5)
        self.thickness.setToolTip(tr("The thickness of the sheet the xylophone is cut from"))
        self.width = millimetres(xylophone.WIDTH_MIN, xylophone.WIDTH_MAX,
                                 s.xylophone_width, 1.0, 0)
        self.width.setToolTip(tr("The width of the bars"))

        self.preview = XylophonePreview()
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setTextFormat(Qt.PlainText)

        for widget in (self.count, self.thickness, self.width, self.speed):
            widget.valueChanged.connect(self.refresh)
        self.scale.currentIndexChanged.connect(self.refresh)
        self.material.currentIndexChanged.connect(self.refresh)
        self.low.currentTextChanged.connect(self.refresh)

        lay.addRow(tr("Lowest note"), self.low)
        lay.addRow(tr("Number of bars"), self.count)
        lay.addRow(tr("Note scale"), self.scale)
        lay.addRow(tr("Material"), self.material)
        lay.addRow(tr("Measured speed of sound"), self.speed)
        lay.addRow(tr("Sheet thickness"), self.thickness)
        lay.addRow(tr("Bar width"), self.width)
        lay.addRow(tr("Preview"), self.preview)
        lay.addRow("", self.note)
        bb = QDialogButtonBox(QDialogButtonBox.Cancel)
        to_sheet = QPushButton(tr("On Worksheet"))
        to_sheet.setToolTip(tr("Put the parts of the xylophone on the worksheet, in the free "
                               "place next to the drawing"))
        to_model = QPushButton(tr("In the model"))
        to_model.setToolTip(tr("Place the assembled xylophone in the model, the way a player "
                               "sees it"))
        bb.addButton(to_sheet, QDialogButtonBox.AcceptRole)
        bb.addButton(to_model, QDialogButtonBox.AcceptRole)
        bb.rejected.connect(self.reject)
        to_sheet.clicked.connect(lambda checked=False: self._choose(self.SHEET))
        to_model.clicked.connect(lambda checked=False: self._choose(self.MODEL))
        lay.addRow(bb)
        self.to_sheet, self.to_model = to_sheet, to_model
        self.refresh()

    def _choose(self, mode):
        self.mode = mode
        self.accept()

    def made(self):
        """The xylophone of the fields as they are, or the error the user has to act on."""
        return xylophone.xylophone(
            low=str(self.low.currentText()), count=int(self.count.value()),
            scale=str(self.scale.currentData()), material=str(self.material.currentData()),
            speed=float(self.speed.value()), t=float(self.thickness.value()),
            width=float(self.width.value()))

    def options(self) -> dict:
        """What the dialog gives back: the choices the xylophone is cut with."""
        return {"low": str(self.low.currentText()), "count": int(self.count.value()),
                "scale": str(self.scale.currentData()),
                "material": str(self.material.currentData()),
                "speed": round(float(self.speed.value()), 3),
                "t": round(float(self.thickness.value()), 3),
                "width": round(float(self.width.value()), 3), "mode": self.mode}

    def refresh(self, *_):
        """The preview and the line under it: how many bars, or what is wrong."""
        try:
            made = self.made()
        except ValueError as e:                 # an odd note, bars too long or too short
            self.preview.set_view(None)
            self.note.setStyleSheet(f"color: {theme.color('invalid')};")
            self.note.setText(str(e))
            self.to_sheet.setEnabled(False)
            self.to_model.setEnabled(False)
            return
        self.preview.set_view(made)
        self.note.setStyleSheet("")
        w, d, _h = made["size"]
        loc = QLocale()                         # 49,5 in Dutch, like the spin boxes
        self.note.setText(tr("{n} bars, {a} – {b} mm long, {w} × {d} mm")
                          .format(n=len(made["bars"]),
                                  a=loc.toString(float(made["bars"][-1]["length"]), "f", 1),
                                  b=loc.toString(float(made["bars"][0]["length"]), "f", 1),
                                  w=loc.toString(float(w), "f", 1),
                                  d=loc.toString(float(d), "f", 1)))
        self.to_sheet.setEnabled(True)
        self.to_model.setEnabled(True)


class NameListDialog(QDialog):
    """The "Names from a List…" dialog: place cards, name tags, key rings, drawer labels.

    Paste a list of names - one per line - and every name becomes a tag with the same
    outline: a rounded rectangle, an ellipse or the one closed shape you selected. The name
    is fitted inside the tag as letters to engrave, and the tags are laid out in a grid over
    the sheet in use, left to right and bottom to top; the tags that do not fit go on the
    next sheet to the right. The line under the dials says how many tags on how many sheets
    while you turn them, or why there are none. The values come from Settings and are
    remembered, the list text too.
    """

    def __init__(self, win, shapes=None):
        super().__init__(win)
        s = win.settings
        self.sheet = win.doc.sheet
        self.shapes = [np.asarray(p.pts, dtype=float) for p in (shapes or ())
                       if p.closed and len(p.pts) >= 3]
        self.setWindowTitle(tr("Names from a List"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=1.0):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            sp.valueChanged.connect(self.refresh)
            return sp

        self.names = QPlainTextEdit()
        self.names.setPlaceholderText(tr("One name per line"))
        self.names.setPlainText(str(s.name_list_names or ""))
        self.names.setTabChangesFocus(True)
        self.names.setToolTip(tr("The names, one per line; a line that starts with # is a "
                                 "comment"))

        self.kind = QComboBox()
        model = QStandardItemModel()
        for label, key in ((tr("Rounded Rectangle"), "rounded"), (tr("Ellipse"), "ellipse"),
                           (tr("The selected shape"), "shape")):
            item = QStandardItem(label)
            item.setEditable(False)
            model.appendRow(item)
            item.setData(key, Qt.ItemDataRole.UserRole)
        self.kind.setModel(model)
        self.kind.model().item(2).setEnabled(len(self.shapes) == 1)
        self.kind.setToolTip(tr("The outline every tag gets"))
        kind = str(s.name_list_kind)
        if kind == "shape" and len(self.shapes) != 1:
            kind = "rounded"
        self.kind.setCurrentIndex({"rounded": 0, "ellipse": 1, "shape": 2}[kind])
        self.kind.currentIndexChanged.connect(self.refresh)

        self.width = spin(10.0, 300.0, s.name_list_w)
        self.width.setToolTip(tr("Width of one tag"))
        self.height = spin(10.0, 300.0, s.name_list_h)
        self.height.setToolTip(tr("Height of one tag"))
        self.radius = spin(0.0, 150.0, s.name_list_radius, 0.5)
        self.radius.setToolTip(tr("The rounding of the corners of the tag"))
        self.margin = spin(0.0, 50.0, s.name_list_margin, 0.5)
        self.margin.setToolTip(tr("The band of the tag around the name"))
        self.hole = spin(0.0, 10.0, s.name_list_hole, 0.5)
        self.hole.setToolTip(tr("A round hole through the tag, left of the name, for a key "
                                "ring or a lanyard; 0 leaves it out"))
        self.family = QFontComboBox()
        self.family.setCurrentFont(QFont(s.name_list_family or fonts.default_family()))
        self.family.setToolTip(tr("The font of the letters"))
        self.family.currentFontChanged.connect(self.refresh)
        self.bold = QCheckBox(tr("Bold"))
        self.bold.setChecked(bool(s.name_list_bold))
        self.bold.setToolTip(tr("Thicker strokes, which read from further away"))
        self.bold.toggled.connect(self.refresh)
        self.info = QLabel()
        self.info.setWordWrap(True)

        lay.addRow(tr("Names"), self.names)
        lay.addRow(tr("Outline"), self.kind)
        lay.addRow(tr("Width"), self.width)
        lay.addRow(tr("Height"), self.height)
        lay.addRow(tr("Corner radius"), self.radius)
        lay.addRow(tr("Margin"), self.margin)
        lay.addRow(tr("Hole"), self.hole)
        lay.addRow(tr("Font"), self.family)
        lay.addRow("", self.bold)
        lay.addRow("", self.info)
        self.bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.bb.accepted.connect(self.accept)
        self.bb.rejected.connect(self.reject)
        lay.addRow(self.bb)
        self.names.textChanged.connect(self.refresh)
        self.refresh()

    def _kind(self) -> str:
        return str(self.kind.currentData())

    def _area(self):
        """The sheet the tags are laid out on, when the worksheet knows one."""
        sheet = self.sheet
        if sheet.sheet_w and sheet.sheet_h:
            return float(sheet.sheet_w), float(sheet.sheet_h)
        return None

    def options(self) -> dict:
        kind = self._kind()
        return {"names": self.names.toPlainText(), "kind": kind,
                "w": round(self.width.value(), 3), "h": round(self.height.value(), 3),
                "radius": round(self.radius.value(), 3), "margin": round(self.margin.value(), 3),
                "hole_d": round(self.hole.value(), 3),
                "family": self.family.currentFont().family(), "bold": bool(self.bold.isChecked()),
                "custom": np.asarray(self.shapes[0], dtype=float).copy()
                          if kind == "shape" and self.shapes else None}

    def refresh(self, *_):
        """The line under the dials: how many tags on how many sheets, or why there are none."""
        shape = self._kind() == "shape"
        self.width.setEnabled(not shape)
        self.height.setEnabled(not shape)
        self.radius.setEnabled(not shape)
        try:
            made = self._made()
        except ValueError as e:                 # too many names, or one too long: say so
            self.names.setStyleSheet(f"border: 1px solid {theme.color('invalid')};")
            self.info.setStyleSheet(f"color: {theme.color('warn')};")
            self.info.setText(str(e))
            self.bb.button(QDialogButtonBox.Ok).setEnabled(False)
            return
        self.names.setStyleSheet("")
        self.info.setStyleSheet("")
        n = len(made["names"])
        s = int(made["sheets"])
        # the tags and the sheets each take their own singular or plural
        self.info.setText(trn("{n} tag", "{n} tags", n).format(n=n) + " "
                          + trn("on {s} sheet", "on {s} sheets", s).format(s=s))
        self.bb.button(QDialogButtonBox.Ok).setEnabled(n > 0)

    def _made(self):
        """The tags of the current settings, or the ValueError that says why there are none."""
        o = self.options()
        return name_list.name_tags(o["names"], kind=o["kind"], w=o["w"], h=o["h"],
                                   radius=o["radius"], margin=o["margin"], hole_d=o["hole_d"],
                                   family=o["family"] or None, bold=o["bold"],
                                   custom=o["custom"], area=self._area())


def sign_loops(options) -> list:
    """The artwork of a layered sign: the selected shapes, or the text in its font."""
    if options.get("use_shape") and options.get("custom"):
        return [np.asarray(q, dtype=float) for q in options["custom"]]
    return fonts.text_loops(str(options.get("text") or ""), options.get("family") or None,
                            float(options.get("h", 50.0)), bool(options.get("bold")))


class LayeredSignPreview(QWidget):
    """The stacked sign as it will be, for the "Layered Sign…" dialog.

    Every plate of the stack filled: the backing the lightest, the top the darkest, so
    the halos show as borders of the colour of the plate below the letters, and the
    counters of the letters show the plate below through them.
    """

    MARGIN = 10
    LIGHT = np.array([238.0, 226.0, 202.0])     # the backing: light plywood
    DARK = np.array([72.0, 52.0, 34.0])         # the top plate: dark plywood

    def __init__(self, parent=None):
        super().__init__(parent)
        self.stack = None
        self.setMinimumSize(240, 200)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_stack(self, stack):
        """What to draw: the `stack` of `layered_sign.sign_job`, or None."""
        self.stack = stack
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#ffffff"))
        box = self.rect().adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        p.setPen(QPen(QColor("#c8c8c8")))
        p.drawRect(box)
        stack = self.stack
        if not stack or box.width() <= 0 or box.height() <= 0:
            p.setPen(QColor("#808080"))
            p.drawText(box, Qt.AlignCenter, tr("no cut lines"))
            return
        pts = np.vstack([np.asarray(q, dtype=float) for plate in stack for q in plate["loops"]])
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        w = max(float(hi[0] - lo[0]), 1e-6)
        h = max(float(hi[1] - lo[1]), 1e-6)
        scale = min(box.width() / w, box.height() / h)
        ox = box.x() + 0.5 * (box.width() - w * scale)
        oy = box.bottom() - 0.5 * (box.height() - h * scale)

        def point(xy):
            return QPointF(ox + (float(xy[0]) - float(lo[0])) * scale,
                           oy - (float(xy[1]) - float(lo[1])) * scale)

        steps = max(1, len(stack) - 1)
        for i, plate in reversed(list(enumerate(stack))):
            shade = self.DARK + (self.LIGHT - self.DARK) * (i / steps)
            colour = QColor(int(shade[0]), int(shade[1]), int(shade[2]))
            p.setPen(QPen(colour.darker(130)))
            p.setBrush(colour)
            path = QPainterPath()
            path.setFillRule(Qt.OddEvenFill)
            for q in plate["loops"]:
                q = np.asarray(q, dtype=float)
                if len(q) < 3:
                    continue
                path.moveTo(point(q[0]))
                for xy in q[1:]:
                    path.lineTo(point(xy))
                path.closeSubpath()
            p.drawPath(path)


class LayeredSignDialog(QDialog):
    """The "Layered Sign…" dialog: a sign of 2 to 5 stacked plates for the laser.

    The text - or the shape you selected - is the top plate; every plate under it is
    its outline grown by a step, a halo in another colour of plywood or acrylic, and
    the bottom plate is the backing: the last halo, a rounded rectangle or an ellipse
    around everything. Two alignment holes hold the plates in register while the glue
    sets. The preview shows the stack as it will be and the line under it what came
    out of it, or why there is none; the dialog starts where the user left the numbers
    (Settings) and remembers the new ones.
    """

    BACKINGS = ((tr("Halo"), "halo"), (tr("Rounded Rectangle"), "rounded"),
                (tr("Ellipse"), "ellipse"))

    def __init__(self, win, shapes=None):
        super().__init__(win)
        s = win.settings
        self.shapes = [np.asarray(p.pts, dtype=float) for p in (shapes or ())
                       if p.closed and len(p.pts) >= 3]
        self.setWindowTitle(tr("Layered Sign"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=1.0):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            sp.valueChanged.connect(self.refresh)
            return sp

        self.text = QLineEdit(str(s.lsign_text or "Volura"))
        self.text.setToolTip(tr("The text of the sign"))
        self.text.textChanged.connect(self.refresh)
        self.family = QFontComboBox()
        self.family.setCurrentFont(QFont(s.lsign_family or fonts.default_family()))
        self.family.setToolTip(tr("The font of the letters"))
        self.family.currentFontChanged.connect(self.refresh)
        self.bold = QCheckBox(tr("Bold"))
        self.bold.setChecked(bool(s.lsign_bold))
        self.bold.setToolTip(tr("Thicker strokes, which read from further away"))
        self.bold.toggled.connect(self.refresh)
        self.height = spin(10.0, 300.0, s.lsign_h)
        self.height.setToolTip(tr("The height of the letters"))
        self.use_shape = QCheckBox(tr("Use the selected shape"))
        self.use_shape.setEnabled(bool(self.shapes))
        self.use_shape.setToolTip(tr("The top plate is the selected shape instead of the text"))
        self.use_shape.toggled.connect(self.refresh)
        self.count = QSpinBox()
        self.count.setRange(layered_sign.MIN_PLATES, layered_sign.MAX_PLATES)
        self.count.setValue(int(s.lsign_count))
        self.count.setToolTip(tr("How many plates the sign has: the top, the halos and the backing"))
        self.count.valueChanged.connect(self.refresh)
        self.step = spin(layered_sign.STEP_MIN, layered_sign.STEP_MAX, s.lsign_step)
        self.step.setToolTip(tr("How much wider every plate is than the plate above it"))
        self.backing = QComboBox()
        for label, key in self.BACKINGS:
            self.backing.addItem(label, key)
        self.backing.setCurrentIndex(max(0, self.backing.findData(str(s.lsign_backing))))
        self.backing.setToolTip(tr("The bottom plate: the last halo, a rounded rectangle or "
                                   "an ellipse around everything"))
        self.backing.currentIndexChanged.connect(self.refresh)
        self.margin = spin(0.0, 100.0, s.lsign_margin, 0.5)
        self.margin.setToolTip(tr("The band of the backing around the plate above it"))
        self.radius = spin(0.0, 150.0, s.lsign_radius, 0.5)
        self.radius.setToolTip(tr("The rounding of the corners of the backing"))
        self.pins = QCheckBox(tr("Alignment holes"))
        self.pins.setChecked(bool(s.lsign_pins))
        self.pins.setToolTip(tr("Two holes through the plates below the top, for a toothpick "
                                "or a dowel to line them up with"))
        self.pins.toggled.connect(self.refresh)
        self.pin_d = spin(0.5, 10.0, s.lsign_pin_d, 0.5)
        self.pin_d.setToolTip(tr("The diameter of the alignment holes"))
        self.preview = LayeredSignPreview()
        self.info = QLabel()
        self.info.setWordWrap(True)
        lay.addRow(tr("Text"), self.text)
        lay.addRow(tr("Font"), self.family)
        lay.addRow("", self.bold)
        lay.addRow(tr("Letter height"), self.height)
        lay.addRow("", self.use_shape)
        lay.addRow(tr("Plates"), self.count)
        lay.addRow(tr("Step"), self.step)
        lay.addRow(tr("Backing"), self.backing)
        lay.addRow(tr("Margin"), self.margin)
        lay.addRow(tr("Corner radius"), self.radius)
        lay.addRow("", self.pins)
        lay.addRow(tr("Hole diameter"), self.pin_d)
        lay.addRow(tr("Preview"), self.preview)
        lay.addRow(self.info)
        self.bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.bb.accepted.connect(self.accept)
        self.bb.rejected.connect(self.reject)
        lay.addRow(self.bb)
        self.ok = self.bb.button(QDialogButtonBox.Ok)
        self.refresh()

    def options(self) -> dict:
        return {"text": self.text.text(),
                "family": self.family.currentFont().family(),
                "bold": bool(self.bold.isChecked()),
                "h": round(self.height.value(), 3),
                "use_shape": bool(self.use_shape.isChecked() and self.shapes),
                "custom": [np.asarray(q, dtype=float).copy() for q in self.shapes],
                "count": int(self.count.value()),
                "step": round(self.step.value(), 3),
                "backing": str(self.backing.currentData()),
                "margin": round(self.margin.value(), 3),
                "radius": round(self.radius.value(), 3),
                "pins": bool(self.pins.isChecked()),
                "pin_d": round(self.pin_d.value(), 3)}

    def _made(self):
        """The sign of the current settings, or the ValueError that says why there is none."""
        o = self.options()
        return layered_sign.sign_job(sign_loops(o), count=o["count"], step=o["step"],
                                     backing=o["backing"], margin=o["margin"],
                                     radius=o["radius"], pins=o["pins"], pin_d=o["pin_d"],
                                     gap=layered_sign.GAP)

    def refresh(self, *_):
        """The preview and the line under the dials: what the sign comes out at."""
        shape = self.use_shape.isChecked()
        for dial in (self.text, self.family, self.bold, self.height):
            dial.setEnabled(not shape)
        halo = self.backing.currentData() == "halo"
        self.margin.setEnabled(not halo)
        self.radius.setEnabled(not halo)
        try:
            made = self._made()
        except ValueError as e:                 # no artwork or a dial out of range: say so
            self.preview.set_stack(None)
            self.info.setStyleSheet(f"color: {theme.color('invalid')};")
            self.info.setText(str(e))
            self.ok.setEnabled(False)
            return
        self.preview.set_stack(made["stack"])
        self.info.setStyleSheet("")
        n, (w, h) = len(made["plates"]), made["size"]
        self.info.setText(tr("{n} plates, {w} x {h} mm").format(n=n, w=_mm1(w), h=_mm1(h)))
        for k, plate in enumerate(made["plates"]):
            if k and plate["pieces"] > 1:       # a halo that fell apart: a hint, not a block
                self.info.setStyleSheet(f"color: {theme.color('warn')};")
                self.info.setText(tr("Plate {k} falls apart into {n} pieces: make the step "
                                     "bigger.").format(k=k + 1, n=plate["pieces"]))
                break
        self.ok.setEnabled(True)


class PictureFramePreview(QWidget):
    """The stacked frame as it will be, for the "Picture Frame…" dialog.

    Every plate filled, the back the lightest and the front the darkest, so the plates
    read as the edges around the window and as the border of the passe-partout; the grey
    area behind them is the photo, which shows through the window of the front and, with
    a passe-partout, through its smaller window.
    """

    MARGIN = 10
    LIGHT = np.array([238.0, 226.0, 202.0])     # the back: light plywood
    DARK = np.array([72.0, 52.0, 34.0])         # the front: dark plywood
    PHOTO = QColor("#b0b0b0")                   # the photo in the frame

    def __init__(self, parent=None):
        super().__init__(parent)
        self.made = None
        self.setMinimumSize(240, 200)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_made(self, made):
        """What to draw: the frame of `picture_frame.frame`, or None."""
        self.made = made
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#ffffff"))
        box = self.rect().adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        p.setPen(QPen(QColor("#c8c8c8")))
        p.drawRect(box)
        made = self.made
        if not made or box.width() <= 0 or box.height() <= 0:
            p.setPen(QColor("#808080"))
            p.drawText(box, Qt.AlignCenter, tr("no cut lines"))
            return
        w, h = (float(v) for v in made["size"])
        scale = min(box.width() / max(w, 1e-6), box.height() / max(h, 1e-6))
        ox = box.x() + 0.5 * (box.width() - w * scale)
        oy = box.bottom() - 0.5 * (box.height() - h * scale)

        def point(xy):
            return QPointF(ox + float(xy[0]) * scale, oy - float(xy[1]) * scale)

        stack = made["stack"]
        steps = max(1, len(stack) - 1)
        for j in range(len(stack) - 1, -1, -1):
            plate = stack[j]
            shade = self.DARK + (self.LIGHT - self.DARK) * (j / steps)
            colour = QColor(int(shade[0]), int(shade[1]), int(shade[2]))
            p.setPen(QPen(colour.darker(130)))
            p.setBrush(colour)
            path = QPainterPath()
            path.setFillRule(Qt.OddEvenFill)
            for q in plate["cut"]:
                q = np.asarray(q, dtype=float)
                if len(q) < 3:
                    continue
                path.moveTo(point(q[0]))
                for xy in q[1:]:
                    path.lineTo(point(xy))
                path.closeSubpath()
            p.drawPath(path)
            if j == len(stack) - 1:             # the photo lies in the frame, behind all
                pw, ph = (float(v) for v in made["window"])
                tl = point((0.5 * w - 0.5 * pw, 0.5 * h + 0.5 * ph))
                p.setPen(Qt.NoPen)
                p.setBrush(self.PHOTO)
                p.drawRect(QRectF(tl.x(), tl.y(), pw * scale, ph * scale))


class PictureFrameDialog(QDialog):
    """The "Picture Frame…" dialog: a layered picture frame for the laser.

    A photo of a size you choose - a print or a piece of paper - in a frame of plates cut
    from the same sheet and glued up: the front with the window for it, a passe-partout
    that reads as a border around the photo, one or two spacers with a pocket the photo
    slides into from the top and a back with a keyhole to hang it on and a fold-out stand
    to put it on a shelf. Two alignment holes hold the plates in register while the glue
    sets. The preview shows the stack as it will be and the line under it what came out of
    it, or why there is none; the dialog starts where the user left the numbers
    (Settings) and remembers the new ones.
    """

    WINDOWS = ((tr("Rectangle"), "rect"), (tr("Rounded"), "rounded"), (tr("Oval"), "oval"))

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Picture Frame"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=1.0):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            sp.valueChanged.connect(self.refresh)
            return sp

        self.photo = QComboBox()
        for key, (label, _w, _h) in picture_frame.PHOTOS.items():
            self.photo.addItem(label, key)
        self.photo.setCurrentIndex(max(0, self.photo.findData(str(s.pframe_photo))))
        self.photo.setToolTip(tr("The size of the photo in the frame"))
        self.photo.currentIndexChanged.connect(self.refresh)
        self.width = spin(picture_frame.PHOTO_MIN, picture_frame.PHOTO_MAX, s.pframe_w)
        self.width.setToolTip(tr("The width of a photo of your own"))
        self.height = spin(picture_frame.PHOTO_MIN, picture_frame.PHOTO_MAX, s.pframe_h)
        self.height.setToolTip(tr("The height of a photo of your own"))
        self.portrait = QRadioButton(tr("Portrait"))
        self.landscape = QRadioButton(tr("Landscape"))
        self.portrait.setToolTip(tr("The photo stands taller than it is wide"))
        self.landscape.setToolTip(tr("The photo lies wider than it is tall"))
        (self.landscape if s.pframe_landscape else self.portrait).setChecked(True)
        self.portrait.toggled.connect(self.refresh)
        self.landscape.toggled.connect(self.refresh)
        round_row = QHBoxLayout()
        round_row.addWidget(self.portrait)
        round_row.addWidget(self.landscape)
        self.border = spin(picture_frame.BORDER_MIN, picture_frame.BORDER_MAX, s.pframe_border)
        self.border.setToolTip(tr("The width of the border around the window"))
        self.window = QComboBox()
        for label, key in self.WINDOWS:
            self.window.addItem(label, key)
        self.window.setCurrentIndex(max(0, self.window.findData(str(s.pframe_window))))
        self.window.setToolTip(tr("The opening the photo shows through"))
        self.window.currentIndexChanged.connect(self.refresh)
        self.radius = spin(0.0, 150.0, s.pframe_radius, 0.5)
        self.radius.setToolTip(tr("The rounding of the corners of a rounded window"))
        self.mat = spin(0.0, picture_frame.MAT_MAX, s.pframe_mat, 0.5)
        self.mat.setToolTip(tr("The passe-partout around the photo; 0 mm makes none"))
        self.thick = spin(picture_frame.T_MIN, picture_frame.T_MAX, s.pframe_t)
        self.thick.setToolTip(tr("The thickness of the sheet the plates are cut from"))
        self.spacers = QSpinBox()
        self.spacers.setRange(1, 2)
        self.spacers.setValue(int(s.pframe_spacers))
        self.spacers.setToolTip(tr("Two spacers when the photo is a print on thick card"))
        self.spacers.valueChanged.connect(self.refresh)
        self.hanger = QCheckBox(tr("Keyhole to hang it"))
        self.hanger.setChecked(bool(s.pframe_hanger))
        self.hanger.setToolTip(tr("A keyhole in the back, 25 mm below the top"))
        self.hanger.toggled.connect(self.refresh)
        self.stand = QCheckBox(tr("Fold-out stand"))
        self.stand.setChecked(bool(s.pframe_stand))
        self.stand.setToolTip(tr("A tongue cut in the back that bends out, so the frame "
                                 "stands on a shelf"))
        self.stand.toggled.connect(self.refresh)
        self.pins = QCheckBox(tr("Alignment holes"))
        self.pins.setChecked(bool(s.pframe_pins))
        self.pins.setToolTip(tr("Two holes through every plate, for a toothpick or a dowel to "
                                "line them up with"))
        self.pins.toggled.connect(self.refresh)
        self.preview = PictureFramePreview()
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setToolTip(tr("How many plates the frame has and how big it is"))
        lay.addRow(tr("Photo size"), self.photo)
        lay.addRow(tr("Width"), self.width)
        lay.addRow(tr("Height"), self.height)
        lay.addRow(tr("Way round"), round_row)
        lay.addRow(tr("Border width"), self.border)
        lay.addRow(tr("Window"), self.window)
        lay.addRow(tr("Corner radius"), self.radius)
        lay.addRow(tr("Mat"), self.mat)
        lay.addRow(tr("Sheet thickness"), self.thick)
        lay.addRow(tr("Spacers"), self.spacers)
        lay.addRow("", self.hanger)
        lay.addRow("", self.stand)
        lay.addRow("", self.pins)
        lay.addRow(tr("Preview"), self.preview)
        lay.addRow(self.info)
        self.bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.bb.accepted.connect(self.accept)
        self.bb.rejected.connect(self.reject)
        lay.addRow(self.bb)
        self.ok = self.bb.button(QDialogButtonBox.Ok)
        self.refresh()

    def options(self) -> dict:
        return {"photo": str(self.photo.currentData()),
                "w": round(self.width.value(), 3),
                "h": round(self.height.value(), 3),
                "landscape": bool(self.landscape.isChecked()),
                "border": round(self.border.value(), 3),
                "window": str(self.window.currentData()),
                "radius": round(self.radius.value(), 3),
                "mat": round(self.mat.value(), 3),
                "t": round(self.thick.value(), 3),
                "spacers": int(self.spacers.value()),
                "hanger": bool(self.hanger.isChecked()),
                "stand": bool(self.stand.isChecked()),
                "pins": bool(self.pins.isChecked())}

    def _made(self):
        """The frame of the current settings, or the ValueError that says why there is
        none."""
        o = self.options()
        return picture_frame.frame(
            photo=picture_frame.photo_size(o["photo"], o["w"], o["h"]), border=o["border"],
            window=o["window"], radius=o["radius"], mat=o["mat"], landscape=o["landscape"],
            t=o["t"], spacers=o["spacers"], stand=o["stand"], hanger=o["hanger"],
            pins=o["pins"])

    def refresh(self, *_):
        """The preview and the line under the dials: what the frame comes out at."""
        custom = str(self.photo.currentData()) == "custom"
        self.width.setEnabled(custom)
        self.height.setEnabled(custom)
        self.radius.setEnabled(str(self.window.currentData()) == "rounded")
        try:
            made = self._made()
        except ValueError as e:                 # a dial out of range: say so
            self.preview.set_made(None)
            self.info.setStyleSheet(f"color: {theme.color('invalid')};")
            self.info.setText(str(e))
            self.ok.setEnabled(False)
            return
        self.preview.set_made(made)
        self.info.setStyleSheet("")
        n, (w, h) = len(made["plates"]), made["size"]
        self.info.setText(tr("{n} plates, frame {w} x {h} mm")
                          .format(n=n, w=_mm1(w), h=_mm1(h)))
        self.ok.setEnabled(True)


class ShadowBoxPreview(QWidget):
    """The stacked scene as it will be, for the "Shadow Box…" dialog.

    Every plate filled, the back the lightest and the front the darkest, so the scene
    plates read as a landscape with depth: through the window of the front frame and the
    spacers the sky of every scene plate shows the plate behind it.
    """

    MARGIN = 10
    LIGHT = np.array([238.0, 226.0, 202.0])     # the back: light plywood
    DARK = np.array([72.0, 52.0, 34.0])         # the front: dark plywood

    def __init__(self, parent=None):
        super().__init__(parent)
        self.made = None
        self.setMinimumSize(240, 200)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_made(self, made):
        """What to draw: the box of `shadow_box.shadow_box`, or None."""
        self.made = made
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#ffffff"))
        box = self.rect().adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        p.setPen(QPen(QColor("#c8c8c8")))
        p.drawRect(box)
        made = self.made
        if not made or box.width() <= 0 or box.height() <= 0:
            p.setPen(QColor("#808080"))
            p.drawText(box, Qt.AlignCenter, tr("no cut lines"))
            return
        w, h = (float(v) for v in made["size"])
        scale = min(box.width() / max(w, 1e-6), box.height() / max(h, 1e-6))
        ox = box.x() + 0.5 * (box.width() - w * scale)
        oy = box.bottom() - 0.5 * (box.height() - h * scale)

        def point(xy):
            return QPointF(ox + float(xy[0]) * scale, oy - float(xy[1]) * scale)

        stack = made["stack"]
        steps = max(1, len(stack) - 1)
        for j in range(len(stack) - 1, -1, -1):
            plate = stack[j]
            shade = self.DARK + (self.LIGHT - self.DARK) * (j / steps)
            colour = QColor(int(shade[0]), int(shade[1]), int(shade[2]))
            p.setPen(QPen(colour.darker(130)))
            p.setBrush(colour)
            path = QPainterPath()
            path.setFillRule(Qt.OddEvenFill)
            for q in plate["cut"]:
                q = np.asarray(q, dtype=float)
                if len(q) < 3:
                    continue
                path.moveTo(point(q[0]))
                for xy in q[1:]:
                    path.lineTo(point(xy))
                path.closeSubpath()
            p.drawPath(path)


class ShadowBoxDialog(QDialog):
    """The "Shadow Box…" dialog: a layered shadow box for the laser.

    A scene in depth - rolling hills, jagged mountains, a forest of fir trees, a city
    skyline or rolling waves - on 3 to 8 scene plates that get lower and more detailed
    towards the front, stacked with spacer frames between them inside a frame with a
    window and a back with a keyhole and a slot for the cable of an LED strip, all from
    one sheet. The preview shows the stack as it will be and the line under it what came
    out of it, or why there is none; the dialog starts where the user left the numbers
    (Settings) and remembers the new ones.
    """

    SCENES = ((tr("Hills"), "hills"), (tr("Mountains"), "mountains"),
              (tr("Forest"), "forest"), (tr("City skyline"), "skyline"),
              (tr("Waves"), "waves"), (tr("Mixed"), "mixed"))

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Shadow Box"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=1.0):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            sp.valueChanged.connect(self.refresh)
            return sp

        self.width = spin(shadow_box.W_MIN, shadow_box.W_MAX, s.shadowbox_w)
        self.width.setToolTip(tr("The width of the window of the scene"))
        self.height = spin(shadow_box.W_MIN, shadow_box.W_MAX, s.shadowbox_h)
        self.height.setToolTip(tr("The height of the window of the scene"))
        self.layers = QSpinBox()
        self.layers.setRange(shadow_box.LAYERS_MIN, shadow_box.LAYERS_MAX)
        self.layers.setValue(int(s.shadowbox_layers))
        self.layers.setToolTip(tr("The scene plates, from high and faint in the back to low "
                                  "and bold in front"))
        self.layers.valueChanged.connect(self.refresh)
        self.scene = QComboBox()
        for label, key in self.SCENES:
            self.scene.addItem(label, key)
        self.scene.setCurrentIndex(max(0, self.scene.findData(str(s.shadowbox_scene))))
        self.scene.setToolTip(tr("What the layers of the box show"))
        self.scene.currentIndexChanged.connect(self.refresh)
        self.seed = QSpinBox()
        self.seed.setRange(1, 99999)
        self.seed.setValue(int(s.shadowbox_seed))
        self.seed.setToolTip(tr("The same seed gives the same scene"))
        self.seed.valueChanged.connect(self.refresh)
        self.new_scene = QPushButton(tr("New scene"))
        self.new_scene.setToolTip(tr("Roll a new scene"))
        self.new_scene.clicked.connect(self._roll)
        seed_row = QHBoxLayout()
        seed_row.addWidget(self.seed)
        seed_row.addWidget(self.new_scene)
        self.thick = spin(shadow_box.T_MIN, shadow_box.T_MAX, s.shadowbox_t)
        self.thick.setToolTip(tr("The thickness of the sheet the plates are cut from"))
        self.border = spin(shadow_box.BORDER_MIN, shadow_box.BORDER_MAX, s.shadowbox_border)
        self.border.setToolTip(tr("The width of the border around the scene"))
        self.spacers = QSpinBox()
        self.spacers.setRange(shadow_box.SPACERS_MIN, shadow_box.SPACERS_MAX)
        self.spacers.setValue(int(s.shadowbox_spacers))
        self.spacers.setToolTip(tr("Spacer frames between two scene plates"))
        self.spacers.valueChanged.connect(self.refresh)
        self.led = QCheckBox(tr("Slot for an LED strip"))
        self.led.setChecked(bool(s.shadowbox_led))
        self.led.setToolTip(tr("A 6 mm slot at the bottom of the back for the cable of an LED "
                               "strip"))
        self.led.toggled.connect(self.refresh)
        self.pins = QCheckBox(tr("Alignment holes"))
        self.pins.setChecked(bool(s.shadowbox_pins))
        self.pins.setToolTip(tr("Two holes through every plate, for a toothpick or a dowel to "
                                "line them up with"))
        self.pins.toggled.connect(self.refresh)
        self.preview = ShadowBoxPreview()
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setToolTip(tr("How many plates the box has and how deep it is"))
        lay.addRow(tr("Width"), self.width)
        lay.addRow(tr("Height"), self.height)
        lay.addRow(tr("Layers"), self.layers)
        lay.addRow(tr("Scene"), self.scene)
        lay.addRow(tr("Seed"), seed_row)
        lay.addRow(tr("Sheet thickness"), self.thick)
        lay.addRow(tr("Border width"), self.border)
        lay.addRow(tr("Spacers"), self.spacers)
        lay.addRow("", self.led)
        lay.addRow("", self.pins)
        lay.addRow(tr("Preview"), self.preview)
        lay.addRow(self.info)
        self.bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.bb.accepted.connect(self.accept)
        self.bb.rejected.connect(self.reject)
        lay.addRow(self.bb)
        self.ok = self.bb.button(QDialogButtonBox.Ok)
        self.refresh()

    def _roll(self):
        """The "New scene" button: a seed of its own, so the scene comes out new."""
        self.seed.setValue(random.randint(1, 99999))

    def options(self) -> dict:
        return {"w": round(self.width.value(), 3),
                "h": round(self.height.value(), 3),
                "layers": int(self.layers.value()),
                "scene": str(self.scene.currentData()),
                "seed": int(self.seed.value()),
                "t": round(self.thick.value(), 3),
                "border": round(self.border.value(), 3),
                "spacing": int(self.spacers.value()),
                "led": bool(self.led.isChecked()),
                "pins": bool(self.pins.isChecked())}

    def _made(self):
        """The box of the current settings, or the ValueError that says why there is
        none."""
        o = self.options()
        return shadow_box.shadow_box(w=o["w"], h=o["h"], layers=o["layers"],
                                     scene=o["scene"], seed=o["seed"], t=o["t"],
                                     border=o["border"], spacing=o["spacing"],
                                     back_led=o["led"], pins=o["pins"])

    def refresh(self, *_):
        """The preview and the line under the dials: what the box comes out at."""
        try:
            made = self._made()
        except ValueError as e:                 # a dial out of range: say so
            self.preview.set_made(None)
            self.info.setStyleSheet(f"color: {theme.color('invalid')};")
            self.info.setText(str(e))
            self.ok.setEnabled(False)
            return
        self.preview.set_made(made)
        self.info.setStyleSheet("")
        n, d = len(made["plates"]), made["depth"]
        self.info.setText(tr("{n} plates, {d} mm deep").format(n=n, d=_mm1(d)))
        self.ok.setEnabled(True)


#: mm, the height the text of a bookend is drawn at before the upright scales it to its own
#: height: the letters are only a shape until then, so the size of the text does not matter
BOOKEND_TEXT_H = 50.0


def bookend_loops(options) -> list:
    """The artwork of an upright: the selected shapes, or the text in its font."""
    kind = str(options.get("kind") or "plain")
    if kind == "shape":
        return [np.asarray(q, dtype=float) for q in (options.get("custom") or ())]
    if kind != "text":
        return []
    return fonts.text_loops(str(options.get("text") or ""), options.get("family") or None,
                            BOOKEND_TEXT_H, False)


class BookendPreview(QWidget):
    """One assembled bookend from the side and its flat parts, for the "Bookends…" dialog.

    On the left the three panels of one bookend as they stand: the foot flat, the upright on
    it and the brace at the back of the upright, seen from the side - the silhouette of
    every panel on the YZ plane. On the right every part as it is cut, the slots of the
    joints in the part they belong to, side by side in the row they are laid out in.
    """

    MARGIN = 10
    SPLIT = 0.32                   # the part of the preview the side view takes
    LIGHT = np.array([228.0, 208.0, 172.0])     # the upright: light plywood
    MID = np.array([205.0, 178.0, 134.0])       # the foot: a shade darker
    DARK = np.array([168.0, 136.0, 98.0])       # the brace: the darkest

    def __init__(self, parent=None):
        super().__init__(parent)
        self.made = None
        self.setMinimumSize(320, 200)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_made(self, made):
        """What to draw: the `pair` of `bookend.pair`, or None."""
        self.made = made
        self.update()

    @staticmethod
    def _silhouette(man) -> np.ndarray:
        """The outline of a manifold from the side: its hull, on the YZ plane, in order -
        the depth (z, towards the books) across and the height (y) up, so the upright stands
        up in the preview instead of lying on its side."""
        pts = np.asarray(man.hull().to_mesh().vert_properties, dtype=float)[:, [2, 1]]
        if len(pts) < 3:
            return np.zeros((0, 2), dtype=float)
        centre = pts.mean(axis=0)
        order = np.argsort(np.arctan2(pts[:, 1] - centre[1], pts[:, 0] - centre[0]))
        return pts[order]

    @staticmethod
    def _colour(i) -> QColor:
        """The wood of part `i` of a bookend: the upright, the foot and the brace."""
        shade = (BookendPreview.LIGHT, BookendPreview.MID, BookendPreview.DARK)[i % 3]
        return QColor(int(shade[0]), int(shade[1]), int(shade[2]))

    @staticmethod
    def _fit(box, lo, hi) -> tuple:
        """The scale and the offset that put the box (lo, hi) of millimetres in `box`."""
        w = max(float(hi[0] - lo[0]), 1e-6)
        h = max(float(hi[1] - lo[1]), 1e-6)
        scale = min(box.width() / w, box.height() / h)
        ox = box.x() + 0.5 * (box.width() - w * scale)
        oy = box.bottom() - 0.5 * (box.height() - h * scale)
        return scale, ox, oy

    @staticmethod
    def _point(ox, oy, scale, lo, xy) -> QPointF:
        """A point of millimetres to a point of the widget."""
        return QPointF(ox + (float(xy[0]) - float(lo[0])) * scale,
                       oy - (float(xy[1]) - float(lo[1])) * scale)

    def _draw_side(self, p, box, made) -> None:
        """The side view: every panel of one bookend on the YZ plane."""
        shapes = [self._silhouette(m) for m in boxgen.panels_to_manifolds(made["assembled"])]
        shapes = [q for q in shapes if len(q) >= 3]
        if not shapes:
            return
        pts = np.vstack(shapes)
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        scale, ox, oy = self._fit(box, lo, hi)
        for i, q in enumerate(shapes):
            colour = self._colour(i)
            p.setPen(QPen(colour.darker(140)))
            p.setBrush(colour)
            path = QPainterPath()
            path.moveTo(self._point(ox, oy, scale, lo, q[0]))
            for xy in q[1:]:
                path.lineTo(self._point(ox, oy, scale, lo, xy))
            path.closeSubpath()
            p.drawPath(path)

    def _draw_flat(self, p, box, made) -> None:
        """The parts as they are cut, side by side, their slots as holes of their part."""
        cut = bookend.layout(made)["cut"]
        if not cut:
            return
        pts = np.vstack([np.asarray(q, dtype=float) for q in cut])
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        scale, ox, oy = self._fit(box, lo, hi)
        i = 0
        for k, part in enumerate(made["parts"]):
            loops = cut[i:i + len(part["cut"])]
            i += len(part["cut"])
            if not loops:
                continue
            colour = self._colour(k // 2)       # two parts of a kind: uprights, feet, braces
            p.setPen(QPen(colour.darker(140)))
            p.setBrush(colour)
            path = QPainterPath()
            path.setFillRule(Qt.OddEvenFill)
            for q in loops:
                q = np.asarray(q, dtype=float)
                if len(q) < 3:
                    continue
                path.moveTo(self._point(ox, oy, scale, lo, q[0]))
                for xy in q[1:]:
                    path.lineTo(self._point(ox, oy, scale, lo, xy))
                path.closeSubpath()
            p.drawPath(path)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#ffffff"))
        box = self.rect().adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        p.setPen(QPen(QColor("#c8c8c8")))
        p.drawRect(box)
        made = self.made
        if not made or box.width() <= 40 or box.height() <= 40:
            p.setPen(QColor("#808080"))
            p.drawText(box, Qt.AlignCenter, tr("no cut lines"))
            return
        split = box.x() + int(self.SPLIT * box.width())
        self._draw_side(p, QRectF(box.x(), box.y(), split - box.x(), box.height()), made)
        flat = QRectF(split + 8, box.y(), box.right() - split - 8, box.height())
        if flat.width() > 20:
            self._draw_flat(p, flat, made)


class BookendDialog(QDialog):
    """The "Bookends…" dialog: a pair of bookends for the laser or the mill.

    The upright of a bookend is a plain panel with its top corners rounded, a word in a
    font or the shape you selected, made solid and standing on a bar that holds every
    letter; the foot is the plate that slides under the books. The upright goes down into
    the foot on two tabs and the brace, when you ask for one, holds the corner square. The
    preview shows one bookend from the side and its flat parts, and the line under the
    fields says how many parts come out and how much sheet they need, or why there are
    none; the dialog starts where the user left the numbers (Settings) and remembers the
    new ones. A plain pair is mirrored left to right, an "art" pair never is, because a
    mirrored word reads backwards.
    """

    KINDS = ((tr("Plain"), "plain"), (tr("Text"), "text"), (tr("Selected shape"), "shape"))

    def __init__(self, win, shapes=None):
        super().__init__(win)
        s = win.settings
        self.shapes = [np.asarray(p.pts, dtype=float) for p in (shapes or ())
                       if p.closed and len(p.pts) >= 3]
        self.setWindowTitle(tr("Bookends"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=1.0, decimals=1):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(decimals)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            sp.valueChanged.connect(self.refresh)
            return sp

        self.kind = QComboBox()
        for label, key in self.KINDS:
            self.kind.addItem(label, key)
        self.kind.setCurrentIndex(max(0, self.kind.findData(str(s.bookend_kind))))
        self.kind.model().item(2).setEnabled(bool(self.shapes))
        self.kind.setToolTip(tr("The shape of the upright: a plain panel, a word or the shape "
                                "you selected"))
        self.kind.currentIndexChanged.connect(self.refresh)
        self.text = QLineEdit(str(s.bookend_text or "Volura"))
        self.text.setToolTip(tr("The word of the upright"))
        self.text.textChanged.connect(self.refresh)
        self.family = QFontComboBox()
        self.family.setCurrentFont(QFont(s.bookend_family or fonts.default_family()))
        self.family.setToolTip(tr("The font of the letters"))
        self.family.currentFontChanged.connect(self.refresh)
        self.width = spin(bookend.W_MIN, bookend.W_MAX, s.bookend_w)
        self.width.setToolTip(tr("The width of a plain upright"))
        self.height = spin(bookend.H_MIN, bookend.H_MAX, s.bookend_h)
        self.height.setToolTip(tr("The height of the upright"))
        self.thickness = spin(bookend.T_MIN, bookend.T_MAX, s.bookend_t, 0.5)
        self.thickness.setToolTip(tr("The thickness of the sheet"))
        self.foot = spin(0.0, bookend.FOOT_MAX, s.bookend_foot, 5.0)
        self.foot.setToolTip(tr("How deep the foot is; 0 takes four fifths of the height"))
        self.brace = QCheckBox(tr("Brace"))
        self.brace.setChecked(bool(s.bookend_brace))
        self.brace.setToolTip(tr("A triangular gusset at the back of the upright"))
        self.brace.toggled.connect(self.refresh)
        self.fit = spin(bookend.FIT_MIN, bookend.FIT_MAX, s.bookend_fit, 0.05, 2)
        self.fit.setToolTip(tr("The clearance between a tab and its slot"))
        self.preview = BookendPreview()
        self.info = QLabel()
        self.info.setWordWrap(True)
        lay.addRow(tr("Shape"), self.kind)
        lay.addRow(tr("Text"), self.text)
        lay.addRow(tr("Font"), self.family)
        lay.addRow(tr("Width"), self.width)
        lay.addRow(tr("Height"), self.height)
        lay.addRow(tr("Sheet thickness"), self.thickness)
        lay.addRow(tr("Foot depth"), self.foot)
        lay.addRow("", self.brace)
        lay.addRow(tr("Fit"), self.fit)
        lay.addRow(tr("Preview"), self.preview)
        lay.addRow(self.info)
        self.bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.bb.accepted.connect(self.accept)
        self.bb.rejected.connect(self.reject)
        lay.addRow(self.bb)
        self.ok = self.bb.button(QDialogButtonBox.Ok)
        self.refresh()

    def options(self) -> dict:
        return {"kind": str(self.kind.currentData()),
                "text": self.text.text(),
                "family": self.family.currentFont().family(),
                "w": round(self.width.value(), 3),
                "h": round(self.height.value(), 3),
                "t": round(self.thickness.value(), 3),
                "foot_d": round(self.foot.value(), 3),
                "brace": bool(self.brace.isChecked()),
                "fit": round(self.fit.value(), 3),
                "custom": [np.asarray(q, dtype=float).copy() for q in self.shapes]}

    def _made(self):
        """The pair of the current settings, or the ValueError that says why there is none."""
        o = self.options()
        # the core knows a plain panel and an artwork; the dialog tells a word from a shape
        kind = "plain" if o["kind"] == "plain" else "art"
        return bookend.pair(kind=kind, w=o["w"], h=o["h"], t=o["t"],
                            loops=bookend_loops(o),
                            foot_d=None if o["foot_d"] <= 0.0 else o["foot_d"],
                            brace=o["brace"], fit=o["fit"])

    def refresh(self, *_):
        """The preview and the line under the dials: what the pair comes out at."""
        kind = str(self.kind.currentData())
        for dial in (self.text, self.family):
            dial.setEnabled(kind == "text")
        self.width.setEnabled(kind == "plain")
        try:
            made = self._made()
        except ValueError as e:                 # no artwork or a dial out of range: say so
            self.preview.set_made(None)
            self.info.setStyleSheet(f"color: {theme.color('invalid')};")
            self.info.setText(str(e))
            self.ok.setEnabled(False)
            return
        self.preview.set_made(made)
        self.info.setStyleSheet("")
        laid = bookend.layout(made)
        w, h = laid["size"]
        self.info.setText(tr("2 bookends, {n} parts, {w} x {h} mm")
                          .format(n=len(made["parts"]), w=_mm1(w), h=_mm1(h)))
        self.ok.setEnabled(True)


class AbacusPreview(QWidget):
    """The abacus from the front and its flat parts, for the "Abacus…" dialog.

    On the left the abacus as it stands: the frame from the front - the two end posts and
    the rails and the beam between them - with the beads on their rods where they rest
    when it shows zero, every ring of a bead its own rectangle, so the middle ring of the
    stack shows as the widest. On the right every part as it is cut, the frame first and
    the rings in the grid they are laid out in, with the engraved unit dots in blue.
    """

    MARGIN = 10
    SPLIT = 0.5                    # the part of the preview the front view takes
    POST = np.array([168.0, 136.0, 98.0])       # the end posts: the darkest wood
    RAIL = np.array([205.0, 178.0, 134.0])      # the rails and the beam: a shade lighter
    BEAD = np.array([228.0, 208.0, 172.0])      # the beads: light plywood
    BLUE = QColor("#2244cc")

    def __init__(self, parent=None):
        super().__init__(parent)
        self.made = None
        self.setMinimumSize(320, 200)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_made(self, made):
        """What to draw: the `abacus` of `volura.abacus`, or None."""
        self.made = made
        self.update()

    @staticmethod
    def _colour(name) -> QColor:
        """The wood of a part: the posts, the rails and the beam or a bead."""
        ring = str(abacus.PANEL_LABELS["ring"])
        if str(name) == ring:
            return QColor(*[int(c) for c in AbacusPreview.BEAD])
        if str(name) == str(abacus.PANEL_LABELS["post"]):
            return QColor(*[int(c) for c in AbacusPreview.POST])
        return QColor(*[int(c) for c in AbacusPreview.RAIL])

    @staticmethod
    def _fit(box, lo, hi) -> tuple:
        """The scale and the offset that put the box (lo, hi) of millimetres in `box`."""
        w = max(float(hi[0] - lo[0]), 1e-6)
        h = max(float(hi[1] - lo[1]), 1e-6)
        scale = min(box.width() / w, box.height() / h)
        ox = box.x() + 0.5 * (box.width() - w * scale)
        oy = box.bottom() - 0.5 * (box.height() - h * scale)
        return scale, ox, oy

    @staticmethod
    def _point(ox, oy, scale, lo, xy) -> QPointF:
        """A point of millimetres to a point of the widget."""
        return QPointF(ox + (float(xy[0]) - float(lo[0])) * scale,
                       oy - (float(xy[1]) - float(lo[1])) * scale)

    @staticmethod
    def _front(panel) -> tuple:
        """The rectangle a panel covers as it is seen from the front: its x and its z, the
        thickness of the sheet taken along the way it stands."""
        q = np.asarray(panel.placed(), dtype=float)
        up = np.asarray(panel.matrix(), dtype=float)[:3, 2] * float(panel.thickness)
        r = np.vstack([q, q + up])
        return (float(r[:, 0].min()), float(r[:, 0].max()),
                float(r[:, 2].min()), float(r[:, 2].max()))

    def _draw_front(self, p, box, made) -> None:
        """The abacus from the front: every panel as the rectangle it covers there."""
        rects = [(self._colour(panel.name), self._front(panel)) for panel in made["panels"]]
        lo = np.array([min(r[0] for _c, r in rects), min(r[2] for _c, r in rects)])
        hi = np.array([max(r[1] for _c, r in rects), max(r[3] for _c, r in rects)])
        scale, ox, oy = self._fit(box, lo, hi)
        for colour, (x0, x1, z0, z1) in rects:
            p.setPen(QPen(colour.darker(140)))
            p.setBrush(colour)
            a = self._point(ox, oy, scale, lo, [x0, z0])
            b = self._point(ox, oy, scale, lo, [x1, z1])
            p.drawRect(QRectF(a, b))

    def _draw_path(self, p, loops, lo, scale, ox, oy, colour) -> None:
        """One part as a path of millimetres: its contour and its holes as holes."""
        path = QPainterPath()
        path.setFillRule(Qt.OddEvenFill)
        for q in loops:
            q = np.asarray(q, dtype=float)
            if len(q) < 3:
                continue
            path.moveTo(self._point(ox, oy, scale, lo, q[0]))
            for xy in q[1:]:
                path.lineTo(self._point(ox, oy, scale, lo, xy))
            path.closeSubpath()
        p.setBrush(colour)
        p.setPen(QPen(colour.darker(140)))
        p.drawPath(path)

    def _draw_flat(self, p, box, made) -> None:
        """The parts as they are cut: the frame first, then the rings in their grid."""
        parts = made["parts"]
        if not parts:
            return
        pts = np.vstack([np.asarray(q, dtype=float) for part in parts
                         for q in [part["loop"]] + list(part["holes"])])
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        scale, ox, oy = self._fit(box, lo, hi)
        for part in parts:
            self._draw_path(p, [part["loop"]] + list(part["holes"]), lo, scale, ox, oy,
                            self._colour(part["name"]))
        self._draw_path(p, made["engrave"], lo, scale, ox, oy, self.BLUE)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#ffffff"))
        box = self.rect().adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        p.setPen(QPen(QColor("#c8c8c8")))
        p.drawRect(box)
        made = self.made
        if not made or box.width() <= 40 or box.height() <= 40:
            p.setPen(QColor("#808080"))
            p.drawText(box, Qt.AlignCenter, tr("no cut lines"))
            return
        split = box.x() + int(self.SPLIT * box.width())
        self._draw_front(p, QRectF(box.x(), box.y(), split - box.x(), box.height()), made)
        flat = QRectF(split + 8, box.y(), box.right() - split - 8, box.height())
        if flat.width() > 20:
            self._draw_flat(p, flat, made)


class AbacusDialog(QDialog):
    """The "Abacus…" dialog: a counting frame for the laser or the mill.

    The frame is cut from the sheet you are working in: two end posts that stand on their
    feet and carry the rails in through-slots, the top rail, the bottom rail and - for a
    soroban or a suanpan - the reckoning bar between them, and a hole for every rod in
    every one of them. The beads are stacks of rings glued into a bicone that slides on
    the rods. The preview shows the abacus from the front, showing zero, and its flat
    parts; the line under the fields says how many rods, beads and rings come out and how
    big the abacus is, or why there is none. The base and the beads per rod belong to a
    school abacus alone: a soroban and a suanpan always count in ten.
    """

    KINDS = ((tr("Soroban"), "soroban"), (tr("Suanpan"), "suanpan"),
             (tr("School abacus"), "school"))

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Abacus"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=1.0, decimals=1):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(decimals)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        def count(lo, hi, value):
            sp = QSpinBox()
            sp.setRange(lo, hi)
            sp.setValue(int(value))
            return sp

        self.kind = QComboBox()
        for label, key in self.KINDS:
            self.kind.addItem(label, key)
        self.kind.setCurrentIndex(max(0, self.kind.findData(str(s.abacus_kind))))
        self.kind.setToolTip(tr("The kind of abacus: a soroban, a suanpan or a school "
                                "abacus"))
        self.rods = count(abacus.RODS_MIN, abacus.RODS_MAX, s.abacus_rods)
        self.rods.setToolTip(tr("How many rods the abacus has"))
        self._beads_auto = True
        self._moving = False
        self.base = count(abacus.BASE_MIN, abacus.BASE_MAX, s.abacus_base)
        self.base.setToolTip(tr("The number a school abacus counts in"))
        self.beads = count(abacus.BEADS_MIN, abacus.BEADS_MAX, s.abacus_beads)
        self.beads.setToolTip(tr("How many beads a rod of a school abacus carries"))
        self.thickness = spin(abacus.T_MIN, abacus.T_MAX, s.abacus_t, 0.5)
        self.thickness.setToolTip(tr("The thickness of the sheet"))
        self.rod = spin(abacus.ROD_MIN, abacus.ROD_MAX, s.abacus_rod, 0.5)
        self.rod.setToolTip(tr("The diameter of the rods the beads slide on"))
        self.bead = spin(abacus.BEAD_MIN, abacus.BEAD_MAX, s.abacus_bead, 1.0)
        self.bead.setToolTip(tr("The outside of a bead"))
        self.layers = count(abacus.LAYERS_MIN, abacus.LAYERS_MAX, s.abacus_layers)
        self.layers.setToolTip(tr("How many rings every bead is cut from"))
        self.preview = AbacusPreview()
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.kind.currentIndexChanged.connect(self.refresh)
        self.rods.valueChanged.connect(self.refresh)
        self.base.valueChanged.connect(self._base_moved)
        self.beads.valueChanged.connect(self._beads_moved)
        self.thickness.valueChanged.connect(self.refresh)
        self.rod.valueChanged.connect(self.refresh)
        self.bead.valueChanged.connect(self.refresh)
        self.layers.valueChanged.connect(self.refresh)
        lay.addRow(tr("Kind"), self.kind)
        lay.addRow(tr("Rods"), self.rods)
        lay.addRow(tr("Counting base"), self.base)
        lay.addRow(tr("Beads per rod"), self.beads)
        lay.addRow(tr("Sheet thickness"), self.thickness)
        lay.addRow(tr("Rod diameter"), self.rod)
        lay.addRow(tr("Bead diameter"), self.bead)
        lay.addRow(tr("Rings per bead"), self.layers)
        lay.addRow(tr("Preview"), self.preview)
        lay.addRow(self.info)
        self.bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.bb.accepted.connect(self.accept)
        self.bb.rejected.connect(self.reject)
        lay.addRow(self.bb)
        self.ok = self.bb.button(QDialogButtonBox.Ok)
        self.refresh()

    def _base_moved(self, _value):
        """The beads per rod follow the base of a school abacus until the user sets them
        of their own hand."""
        if self._beads_auto:
            self._moving = True
            self.beads.setValue(int(self.base.value()))
            self._moving = False
        self.refresh()

    def _beads_moved(self, _value):
        if not self._moving:
            self._beads_auto = False
        self.refresh()

    def options(self) -> dict:
        return {"kind": str(self.kind.currentData()),
                "rods": int(self.rods.value()),
                "base": int(self.base.value()),
                "beads": int(self.beads.value()),
                "t": round(self.thickness.value(), 3),
                "rod": round(self.rod.value(), 3),
                "bead": round(self.bead.value(), 3),
                "layers": int(self.layers.value())}

    def _made(self):
        """The abacus of the current settings, or the ValueError that says why there is
        none."""
        o = self.options()
        return abacus.abacus(kind=o["kind"], rods=o["rods"], base=o["base"],
                             beads=o["beads"], t=o["t"], rod=o["rod"], bead=o["bead"],
                             layers=o["layers"])

    def refresh(self, *_):
        """The preview and the line under the dials: what the abacus comes out at."""
        school = str(self.kind.currentData()) == "school"
        for dial in (self.base, self.beads):
            dial.setEnabled(school)
        try:
            made = self._made()
        except ValueError as e:                 # a dial out of range: say so
            self.preview.set_made(None)
            self.info.setStyleSheet(f"color: {theme.color('invalid')};")
            self.info.setText(str(e))
            self.ok.setEnabled(False)
            return
        self.preview.set_made(made)
        self.info.setStyleSheet("")
        w, _d, h = made["size"]
        self.info.setText(tr("{n} rods, {b} beads ({r} rings), {w} × {h} mm")
                          .format(n=made["dowels"][0]["count"], b=made["beads"],
                                  r=made["rings"], w=_mm1(w), h=_mm1(h)))
        self.ok.setEnabled(True)


def key_rack_letters(options):
    """The `letters` callable of `key_rack.key_rack`: the text in the font of the dialog."""
    family = str(options.get("family") or "") or None

    def letters(text, _family, height):
        return fonts.text_loops(str(text or ""), family, float(height), False)

    return letters


class KeyRackPreview(QWidget):
    """The board of a key rack from the front and its flat parts, for the "Key Rack…" dialog.

    On the left the board as it hangs on the wall: the outline with its slots and the two
    keyholes, the hooks standing out of it, the shelf and its brackets in front of it and
    the engraved text. On the right every part as it is cut, side by side in the row they
    are laid out in, with the text next to the board it belongs to.
    """

    MARGIN = 10
    SPLIT = 0.5                    # the part of the preview the front view takes
    LIGHT = np.array([228.0, 208.0, 172.0])     # the board: light plywood
    MID = np.array([205.0, 178.0, 134.0])       # the hooks: a shade darker
    DARK = np.array([168.0, 136.0, 98.0])       # the shelf and the brackets: the darkest
    GREY = QColor("#9a9a9a")
    BLUE = QColor("#2244cc")

    def __init__(self, parent=None):
        super().__init__(parent)
        self.made = None
        self.setMinimumSize(320, 200)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_made(self, made):
        """What to draw: the `key_rack` of `volura.key_rack`, or None."""
        self.made = made
        self.update()

    @staticmethod
    def _fit(box, lo, hi) -> tuple:
        """The scale and the offset that put the box (lo, hi) of millimetres in `box`."""
        w = max(float(hi[0] - lo[0]), 1e-6)
        h = max(float(hi[1] - lo[1]), 1e-6)
        scale = min(box.width() / w, box.height() / h)
        ox = box.x() + 0.5 * (box.width() - w * scale)
        oy = box.bottom() - 0.5 * (box.height() - h * scale)
        return scale, ox, oy

    @staticmethod
    def _point(ox, oy, scale, lo, xy) -> QPointF:
        """A point of millimetres to a point of the widget."""
        return QPointF(ox + (float(xy[0]) - float(lo[0])) * scale,
                       oy - (float(xy[1]) - float(lo[1])) * scale)

    def _draw_path(self, p, loops, lo, scale, ox, oy, colour, fill=True) -> None:
        """One part as a path of millimetres: every loop, the holes as holes."""
        path = QPainterPath()
        if fill:
            path.setFillRule(Qt.OddEvenFill)
        for q in loops:
            q = np.asarray(q, dtype=float)
            if len(q) < 3:
                continue
            path.moveTo(self._point(ox, oy, scale, lo, q[0]))
            for xy in q[1:]:
                path.lineTo(self._point(ox, oy, scale, lo, xy))
            path.closeSubpath()
        if fill:
            p.setBrush(colour)
        else:
            p.setBrush(Qt.NoBrush)
        p.setPen(QPen(colour.darker(140) if fill else colour))
        p.drawPath(path)

    def _draw_front(self, p, box, made) -> None:
        """The board from the front: the outline with its slots and keyholes, the hooks,
        the shelf and its brackets, and the engraved text."""
        board = made["parts"][0]["cut"]
        pts = np.vstack([np.asarray(q, dtype=float) for q in board])
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        scale, ox, oy = self._fit(box, lo, hi)
        self._draw_path(p, board, lo, scale, ox, oy, QColor(*[int(c) for c in self.LIGHT]))
        t = float(made["t"])
        grey = QBrush(self.GREY)
        p.setPen(QPen(self.GREY.darker(140)))
        p.setBrush(grey)
        hook_h = key_rack.HOOK_BAR_H + key_rack.HOOK_TIP_H
        for cx in made["hook_x"]:                     # the hooks, seen from the front
            rect = QRectF(self._point(ox, oy, scale, lo, [cx - 0.5 * t, key_rack.HOOK_ROW]),
                          QPointF(self._point(ox, oy, scale, lo,
                                              [cx + 0.5 * t, key_rack.HOOK_ROW + hook_h])))
            p.drawRect(rect)
        if made["shelf_w"] > 0.0:                     # the shelf and its brackets
            shelf_top = float(made["shelf_top"])
            rect = QRectF(self._point(ox, oy, scale, lo,
                                      [made["shelf_x"], shelf_top - t]),
                          QPointF(self._point(ox, oy, scale, lo,
                                              [made["shelf_x"] + made["shelf_w"], shelf_top])))
            p.drawRect(rect)
            leg = key_rack.BRACKET_PART * float(made["shelf_d"])
            for bx in made["bracket_x"]:
                rect = QRectF(self._point(ox, oy, scale, lo,
                                          [bx - 0.5 * t, shelf_top - t - leg]),
                              QPointF(self._point(ox, oy, scale, lo,
                                                  [bx + 0.5 * t, shelf_top - t])))
                p.drawRect(rect)
        self._draw_path(p, made["engrave"], lo, scale, ox, oy, self.BLUE)

    def _draw_flat(self, p, box, made) -> None:
        """The parts as they are cut, side by side, their slots as holes of their part,
        and the engraved text next to the board."""
        laid = key_rack.layout(made)
        cut = laid["cut"]
        if not cut:
            return
        pts = np.vstack([np.asarray(q, dtype=float) for q in cut])
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        scale, ox, oy = self._fit(box, lo, hi)
        n_hooks = len(made["hook_x"])
        i = 0
        for k, part in enumerate(made["parts"]):
            loops = cut[i:i + len(part["cut"])]
            i += len(part["cut"])
            if not loops:
                continue
            shade = self.LIGHT if k == 0 else self.MID if k <= n_hooks else self.DARK
            self._draw_path(p, loops, lo, scale, ox, oy,
                            QColor(*[int(c) for c in shade]))
        self._draw_path(p, laid["engrave"], lo, scale, ox, oy, self.BLUE)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#ffffff"))
        box = self.rect().adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        p.setPen(QPen(QColor("#c8c8c8")))
        p.drawRect(box)
        made = self.made
        if not made or box.width() <= 40 or box.height() <= 40:
            p.setPen(QColor("#808080"))
            p.drawText(box, Qt.AlignCenter, tr("no cut lines"))
            return
        split = box.x() + int(self.SPLIT * box.width())
        self._draw_front(p, QRectF(box.x(), box.y(), split - box.x(), box.height()), made)
        flat = QRectF(split + 8, box.y(), box.right() - split - 8, box.height())
        if flat.width() > 20:
            self._draw_flat(p, flat, made)


class KeyRackDialog(QDialog):
    """The "Key Rack…" dialog: a key rack for the wall, for the laser or the mill.

    The back board is a rounded rectangle or the outline of a house, with the name or the
    house number engraved and two keyhole hangers to hang it on two screws; a row of flat
    J-hooks stands out of it on tabs through slots, and an optional shelf for the letters
    hangs on two tabs with two triangular brackets under it. The preview shows the board
    from the front and the flat parts, and the line under the fields says how many parts
    come out and how much sheet they need, or why there are none; the dialog starts where
    the user left the numbers (Settings) and remembers the new ones.
    """

    SHAPES = ((tr("Rounded"), "rounded"), (tr("House"), "house"))

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Key Rack"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=1.0, decimals=1):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(decimals)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            sp.valueChanged.connect(self.refresh)
            return sp

        self.shape = QComboBox()
        for label, key in self.SHAPES:
            self.shape.addItem(label, key)
        self.shape.setCurrentIndex(max(0, self.shape.findData(str(s.keyrack_shape))))
        self.shape.setToolTip(tr("The shape of the board: a rounded rectangle or the "
                                 "outline of a house"))
        self.shape.currentIndexChanged.connect(self.refresh)
        self.width = spin(key_rack.W_MIN, key_rack.W_MAX, s.keyrack_w)
        self.width.setToolTip(tr("The width of the board"))
        self.height = spin(key_rack.H_MIN, key_rack.H_MAX, s.keyrack_h)
        self.height.setToolTip(tr("The height of the board"))
        self.thickness = spin(key_rack.T_MIN, key_rack.T_MAX, s.keyrack_t, 0.5)
        self.thickness.setToolTip(tr("The thickness of the sheet"))
        self.hooks = QSpinBox()
        self.hooks.setRange(key_rack.HOOKS_MIN, key_rack.HOOKS_MAX)
        self.hooks.setValue(int(s.keyrack_hooks))
        self.hooks.setToolTip(tr("How many hooks the rack has"))
        self.hooks.valueChanged.connect(self.refresh)
        self.hook_len = spin(key_rack.HOOK_LEN_MIN, key_rack.HOOK_LEN_MAX,
                             s.keyrack_hook_len, 5.0)
        self.hook_len.setToolTip(tr("How far a hook stands out of the board"))
        self.shelf = QCheckBox(tr("Shelf for letters"))
        self.shelf.setChecked(bool(s.keyrack_shelf))
        self.shelf.setToolTip(tr("A shelf for the letters on two brackets under it"))
        self.shelf.toggled.connect(self.refresh)
        self.shelf_d = spin(key_rack.SHELF_D_MIN, key_rack.SHELF_D_MAX, s.keyrack_shelf_d,
                            5.0)
        self.shelf_d.setToolTip(tr("How deep the shelf is"))
        self.shelf_d.valueChanged.connect(self.refresh)
        self.text = QLineEdit(str(s.keyrack_text or ""))
        self.text.setToolTip(tr("The name or house number on the board"))
        self.text.textChanged.connect(self.refresh)
        self.family = QFontComboBox()
        self.family.setCurrentFont(QFont(s.keyrack_family or fonts.default_family()))
        self.family.setToolTip(tr("The font of the letters"))
        self.family.currentFontChanged.connect(self.refresh)
        self.fit = spin(bookend.FIT_MIN, bookend.FIT_MAX, s.keyrack_fit, 0.05, 2)
        self.fit.setToolTip(tr("The clearance between a tab and its slot"))
        self.preview = KeyRackPreview()
        self.info = QLabel()
        self.info.setWordWrap(True)
        lay.addRow(tr("Shape"), self.shape)
        lay.addRow(tr("Width"), self.width)
        lay.addRow(tr("Height"), self.height)
        lay.addRow(tr("Sheet thickness"), self.thickness)
        lay.addRow(tr("Hooks"), self.hooks)
        lay.addRow(tr("Hook length"), self.hook_len)
        lay.addRow("", self.shelf)
        lay.addRow(tr("Shelf depth"), self.shelf_d)
        lay.addRow(tr("Text"), self.text)
        lay.addRow(tr("Font"), self.family)
        lay.addRow(tr("Fit"), self.fit)
        lay.addRow(tr("Preview"), self.preview)
        lay.addRow(self.info)
        self.bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.bb.accepted.connect(self.accept)
        self.bb.rejected.connect(self.reject)
        lay.addRow(self.bb)
        self.ok = self.bb.button(QDialogButtonBox.Ok)
        self.shelf_d.setEnabled(bool(s.keyrack_shelf))
        self.shelf.toggled.connect(self.shelf_d.setEnabled)
        self.refresh()

    def options(self) -> dict:
        return {"shape": str(self.shape.currentData()),
                "w": round(self.width.value(), 3),
                "h": round(self.height.value(), 3),
                "t": round(self.thickness.value(), 3),
                "hooks": int(self.hooks.value()),
                "hook_len": round(self.hook_len.value(), 3),
                "shelf": bool(self.shelf.isChecked()),
                "shelf_d": round(self.shelf_d.value(), 3),
                "text": self.text.text(),
                "family": self.family.currentFont().family(),
                "fit": round(self.fit.value(), 3)}

    def _made(self):
        """The rack of the current settings, or the ValueError that says why there is none."""
        o = self.options()
        return key_rack.key_rack(w=o["w"], h=o["h"], t=o["t"], shape=o["shape"],
                                 hooks=o["hooks"], hook_len=o["hook_len"],
                                 shelf=o["shelf"], shelf_d=o["shelf_d"], text=o["text"],
                                 fit=o["fit"], letters=key_rack_letters(o))

    def refresh(self, *_):
        """The preview and the line under the dials: what the rack comes out at."""
        self.shelf_d.setEnabled(bool(self.shelf.isChecked()))
        try:
            made = self._made()
        except ValueError as e:                 # a dial out of range: say so
            self.preview.set_made(None)
            self.info.setStyleSheet(f"color: {theme.color('invalid')};")
            self.info.setText(str(e))
            self.ok.setEnabled(False)
            return
        self.preview.set_made(made)
        self.info.setStyleSheet("")
        laid = key_rack.layout(made)
        w, h = laid["size"]
        self.info.setText(tr("{n} parts, {w} x {h} mm")
                          .format(n=len(made["parts"]), w=_mm1(w), h=_mm1(h)))
        self.ok.setEnabled(True)


def name_train_letters(options):
    """The `letters` callable of `name_train.name_train`: the character in the font of the
    dialog, drawn at the height the train asks for."""
    family = str(options.get("family") or "") or None
    bold = bool(options.get("bold"))

    def letters(text, height):
        return fonts.text_loops(str(text or ""), family, float(height), bold)

    return letters


class NameTrainPreview(QWidget):
    """The assembled train from the side and its flat parts, for the "Name Train…" dialog.

    On the left the train as it stands on the table: the locomotive and the wagons of the
    name, seen from the side - the silhouette of every part on the XZ plane. On the right
    every part as it is cut, side by side in the row it is laid out in.
    """

    MARGIN = 10
    SPLIT = 0.6                    # the part of the preview the side view takes
    LIGHT = np.array([228.0, 208.0, 172.0])     # the letters: light plywood
    MID = np.array([205.0, 178.0, 134.0])       # the bases: a shade darker
    DARK = np.array([168.0, 136.0, 98.0])       # the side plates and the wheels: the darkest

    def __init__(self, parent=None):
        super().__init__(parent)
        self.made = None
        self.setMinimumSize(320, 200)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_made(self, made):
        """What to draw: the `name_train` of `volura.name_train`, or None."""
        self.made = made
        self.update()

    @staticmethod
    def _silhouette(man) -> np.ndarray:
        """The outline of a manifold from the side: its hull, on the XZ plane, in order - the
        length of the train (x) across and the height (z) up, so the train stands up in the
        preview instead of lying on its side."""
        pts = np.asarray(man.hull().to_mesh().vert_properties, dtype=float)[:, [0, 2]]
        if len(pts) < 3:
            return np.zeros((0, 2), dtype=float)
        centre = pts.mean(axis=0)
        order = np.argsort(np.arctan2(pts[:, 1] - centre[1], pts[:, 0] - centre[0]))
        return pts[order]

    @staticmethod
    def _colour(shade) -> QColor:
        """The wood of one part: the shade of it, a shade darker for its edge."""
        return QColor(int(shade[0]), int(shade[1]), int(shade[2]))

    @staticmethod
    def _fit(box, lo, hi) -> tuple:
        """The scale and the offset that put the box (lo, hi) of millimetres in `box`."""
        w = max(float(hi[0] - lo[0]), 1e-6)
        h = max(float(hi[1] - lo[1]), 1e-6)
        scale = min(box.width() / w, box.height() / h)
        ox = box.x() + 0.5 * (box.width() - w * scale)
        oy = box.bottom() - 0.5 * (box.height() - h * scale)
        return scale, ox, oy

    @staticmethod
    def _point(ox, oy, scale, lo, xy) -> QPointF:
        """A point of millimetres to a point of the widget."""
        return QPointF(ox + (float(xy[0]) - float(lo[0])) * scale,
                       oy - (float(xy[1]) - float(lo[1])) * scale)

    @staticmethod
    def _kind(i, per_unit) -> np.ndarray:
        """The wood of part `i` of the train: the letter of a wagon, its base, or the side
        plates and the wheels."""
        k = i % per_unit
        return NameTrainPreview.LIGHT if k == 0 else NameTrainPreview.MID if k == 1 \
            else NameTrainPreview.DARK

    def _draw_side(self, p, box, made) -> None:
        """The side view: every panel of the train on the XZ plane."""
        shapes = [self._silhouette(m) for m in boxgen.panels_to_manifolds(made["panels"])]
        shapes = [q for q in shapes if len(q) >= 3]
        if not shapes:
            return
        pts = np.vstack(shapes)
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        scale, ox, oy = self._fit(box, lo, hi)
        for i, q in enumerate(shapes):
            colour = self._colour(self._kind(i, self._per_unit(made)))
            p.setPen(QPen(colour.darker(140)))
            p.setBrush(colour)
            path = QPainterPath()
            path.moveTo(self._point(ox, oy, scale, lo, q[0]))
            for xy in q[1:]:
                path.lineTo(self._point(ox, oy, scale, lo, xy))
            path.closeSubpath()
            p.drawPath(path)

    def _draw_flat(self, p, box, made) -> None:
        """The parts as they are cut, side by side, their slots as holes of their part."""
        cut = name_train.layout(made)["cut"]
        if not cut:
            return
        pts = np.vstack([np.asarray(q, dtype=float) for q in cut])
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        scale, ox, oy = self._fit(box, lo, hi)
        i = 0
        for k, part in enumerate(made["parts"]):
            loops = cut[i:i + len(part["cut"])]
            i += len(part["cut"])
            if not loops:
                continue
            colour = self._colour(self._kind(k, self._per_unit(made)))
            p.setPen(QPen(colour.darker(140)))
            p.setBrush(colour)
            path = QPainterPath()
            path.setFillRule(Qt.OddEvenFill)
            for q in loops:
                q = np.asarray(q, dtype=float)
                if len(q) < 3:
                    continue
                path.moveTo(self._point(ox, oy, scale, lo, q[0]))
                for xy in q[1:]:
                    path.lineTo(self._point(ox, oy, scale, lo, xy))
                path.closeSubpath()
            p.drawPath(path)

    @staticmethod
    def _per_unit(made) -> int:
        """How many parts one wagon or the locomotive has: the letter or the boiler, the base,
        two side plates and four wheels."""
        units = made["wagons"] + 1
        return max(1, len(made["parts"]) // units) if units else 1

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#ffffff"))
        box = self.rect().adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        p.setPen(QPen(QColor("#c8c8c8")))
        p.drawRect(box)
        made = self.made
        if not made or box.width() <= 40 or box.height() <= 40:
            p.setPen(QColor("#808080"))
            p.drawText(box, Qt.AlignCenter, tr("no cut lines"))
            return
        split = box.x() + int(self.SPLIT * box.width())
        self._draw_side(p, QRectF(box.x(), box.y(), split - box.x(), box.height()), made)
        flat = QRectF(split + 8, box.y(), box.right() - split - 8, box.height())
        if flat.width() > 20:
            self._draw_flat(p, flat, made)


class NameTrainDialog(QDialog):
    """The "Name Train…" dialog: a toy train of a name for the laser or the mill.

    The name gives one wagon per letter and a locomotive in front of them: every wagon is a
    base plate with the letter standing in it on two tabs, two side plates with the axle
    holes and four wheels on 4 mm dowels, and a hook at the back and an eye at the front, so
    a twist tie links the wagons. The preview shows the train from the side and its flat parts,
    and the line under the fields says how many wagons and parts come out, or why there are
    none; the dialog starts where the user left the numbers (Settings) and remembers the new
    ones.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Name Train"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=1.0, decimals=1):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(decimals)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            sp.valueChanged.connect(self.refresh)
            return sp

        self.name = QLineEdit(str(s.nametrain_name or "Volura"))
        self.name.setToolTip(tr("The name the train rides on: one wagon per letter"))
        self.name.textChanged.connect(self.refresh)
        self.family = QFontComboBox()
        self.family.setCurrentFont(QFont(s.nametrain_family or fonts.default_family()))
        self.family.setToolTip(tr("The font of the letters"))
        self.family.currentFontChanged.connect(self.refresh)
        self.bold = QCheckBox(tr("Bold"))
        self.bold.setChecked(bool(s.nametrain_bold))
        self.bold.setToolTip(tr("The letters in bold"))
        self.bold.toggled.connect(self.refresh)
        self.height = spin(name_train.LETTER_H_MIN, name_train.LETTER_H_MAX, s.nametrain_h)
        self.height.setToolTip(tr("The height of a letter"))
        self.thickness = spin(name_train.T_MIN, name_train.T_MAX, s.nametrain_t, 0.5)
        self.thickness.setToolTip(tr("The thickness of the sheet"))
        self.wheel = spin(name_train.WHEEL_D_MIN, name_train.WHEEL_D_MAX, s.nametrain_wheel)
        self.wheel.setToolTip(tr("The diameter of the wheels"))
        self.axle = spin(name_train.AXLE_D_MIN, name_train.AXLE_D_MAX, s.nametrain_axle, 0.2)
        self.axle.setToolTip(tr("The diameter of the axle: the dowel the wheels turn on"))
        self.fit = spin(bookend.FIT_MIN, bookend.FIT_MAX, s.nametrain_fit, 0.05, 2)
        self.fit.setToolTip(tr("The clearance between a tab and its slot"))
        self.preview = NameTrainPreview()
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.note = QLabel(tr("Wheels turn on 4 mm dowels; a twist tie through the hook and the "
                              "eye links the wagons; sand the letters' edges for little hands."))
        self.note.setWordWrap(True)
        lay.addRow(tr("Name"), self.name)
        lay.addRow(tr("Font"), self.family)
        lay.addRow("", self.bold)
        lay.addRow(tr("Letter height"), self.height)
        lay.addRow(tr("Sheet thickness"), self.thickness)
        lay.addRow(tr("Wheel diameter"), self.wheel)
        lay.addRow(tr("Axle diameter"), self.axle)
        lay.addRow(tr("Fit"), self.fit)
        lay.addRow(tr("Preview"), self.preview)
        lay.addRow(self.info)
        lay.addRow(self.note)
        self.bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.bb.accepted.connect(self.accept)
        self.bb.rejected.connect(self.reject)
        lay.addRow(self.bb)
        self.ok = self.bb.button(QDialogButtonBox.Ok)
        self.refresh()

    def options(self) -> dict:
        return {"name": self.name.text(),
                "family": self.family.currentFont().family(),
                "bold": bool(self.bold.isChecked()),
                "h": round(self.height.value(), 3),
                "t": round(self.thickness.value(), 3),
                "wheel": round(self.wheel.value(), 3),
                "axle": round(self.axle.value(), 3),
                "fit": round(self.fit.value(), 3)}

    def _made(self):
        """The train of the current settings, or the ValueError that says why there is none."""
        o = self.options()
        return name_train.name_train(name=o["name"], letter_h=o["h"], t=o["t"],
                                     wheel_d=o["wheel"], axle_d=o["axle"], fit=o["fit"],
                                     letters=name_train_letters(o))

    def refresh(self, *_):
        """The preview and the line under the dials: what the train comes out at."""
        try:
            made = self._made()
        except ValueError as e:                 # no name or a dial out of range: say so
            self.preview.set_made(None)
            self.info.setStyleSheet(f"color: {theme.color('invalid')};")
            self.info.setText(str(e))
            self.ok.setEnabled(False)
            return
        self.preview.set_made(made)
        self.info.setStyleSheet("")
        self.info.setText(tr("{n} wagons, {k} parts")
                          .format(n=made["wagons"], k=len(made["parts"])))
        self.ok.setEnabled(True)


class MarbleRunPreview(QWidget):
    """The board of a marble run from the front and its flat parts, for the "Marble Run…"
    dialog.

    On the left the run as it hangs on the wall: the board with its slots and the two
    keyholes, the zigzag of ramps standing out of it with their guards and end walls, the
    funnel above the first ramp and the catch cup under the last, and the way of the marble
    down through all of it. On the right every part as it is cut, side by side in the row
    they are laid out in.
    """

    MARGIN = 10
    SPLIT = 0.5                    # the part of the preview the front view takes
    LIGHT = np.array([228.0, 208.0, 172.0])     # the board: light plywood
    MID = np.array([205.0, 178.0, 134.0])       # the ramps: a shade darker
    DARK = np.array([168.0, 136.0, 98.0])       # the guards, walls, funnel and cup: darkest
    BLUE = QColor("#2244cc")

    def __init__(self, parent=None):
        super().__init__(parent)
        self.made = None
        self.setMinimumSize(320, 200)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_made(self, made):
        """What to draw: the `marble_run` of `volura.marble_run`, or None."""
        self.made = made
        self.update()

    @staticmethod
    def _fit(box, lo, hi) -> tuple:
        """The scale and the offset that put the box (lo, hi) of millimetres in `box`."""
        w = max(float(hi[0] - lo[0]), 1e-6)
        h = max(float(hi[1] - lo[1]), 1e-6)
        scale = min(box.width() / w, box.height() / h)
        ox = box.x() + 0.5 * (box.width() - w * scale)
        oy = box.bottom() - 0.5 * (box.height() - h * scale)
        return scale, ox, oy

    @staticmethod
    def _point(ox, oy, scale, lo, xy) -> QPointF:
        """A point of millimetres to a point of the widget."""
        return QPointF(ox + (float(xy[0]) - float(lo[0])) * scale,
                       oy - (float(xy[1]) - float(lo[1])) * scale)

    def _draw_path(self, p, loops, lo, scale, ox, oy, colour) -> None:
        """One part as a path of millimetres: every loop, the holes as holes."""
        path = QPainterPath()
        path.setFillRule(Qt.OddEvenFill)
        for q in loops:
            q = np.asarray(q, dtype=float)
            if len(q) < 3:
                continue
            path.moveTo(self._point(ox, oy, scale, lo, q[0]))
            for xy in q[1:]:
                path.lineTo(self._point(ox, oy, scale, lo, xy))
            path.closeSubpath()
        p.setBrush(colour)
        p.setPen(QPen(colour.darker(140)))
        p.drawPath(path)

    def _draw_band(self, p, lo, scale, ox, oy, a, b, width, colour) -> None:
        """A stroke of `width` millimetres from `a` to `b`: how a ramp, a guard, a wall or
        a plate of the funnel looks from the front, where it stands on its edge."""
        pen = QPen(colour.darker(140))
        pen.setWidthF(max(1.0, float(width) * scale))
        pen.setCapStyle(Qt.FlatCap)
        p.setPen(pen)
        p.drawLine(self._point(ox, oy, scale, lo, a), self._point(ox, oy, scale, lo, b))

    def _draw_front(self, p, box, made) -> None:
        """The run from the front: the board with its slots and keyholes, the ramps with
        their guards and end walls, the funnel, the cup and the way of the marble."""
        board = made["parts"][0]["cut"]
        pts = np.vstack([np.asarray(q, dtype=float) for q in board])
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        scale, ox, oy = self._fit(box, lo, hi)
        self._draw_path(p, board, lo, scale, ox, oy, QColor(*[int(c) for c in self.LIGHT]))
        t = float(made["t"])
        marble = float(made["marble"])
        channel = float(made["channel"])
        mid = QColor(*[int(c) for c in self.MID])
        dark = QColor(*[int(c) for c in self.DARK])
        for k, info in enumerate(made["ramps"]):
            top = np.array([info["x0"], info["y0"]], dtype=float)
            low = np.array([info["x1"], info["y1"]], dtype=float)
            run = low - top
            run /= max(float(np.hypot(run[0], run[1])), 1e-9)
            side = float(info["dir"]) * np.array([-run[1], run[0]])   # the side of the marble
            back = top - t * side                                    # the ramp's back edge
            over = (0.5 * channel - t) * side                        # its middle
            self._draw_band(p, lo, scale, ox, oy, back + over, low + over, channel, mid)
            if k:                                    # the end wall across its upper end
                self._draw_band(p, lo, scale, ox, oy, back, top + marble * side, t, dark)
        for (x0, y0), (x1, y1) in made["funnel"]["plates"]:          # the two plates
            self._draw_band(p, lo, scale, ox, oy, [x0, y0], [x1, y1], t, dark)
        x_left, x_right, y_floor, y_top = made["cup"]                # the catch cup
        self._draw_band(p, lo, scale, ox, oy, [x_left, y_floor - 0.5 * t],
                        [x_right, y_floor - 0.5 * t], t, dark)
        for x in (x_left + 0.5 * t, x_right - 0.5 * t):
            self._draw_band(p, lo, scale, ox, oy, [x, y_floor - t], [x, y_top], t, dark)
        path = np.asarray(made["path"], dtype=float)                 # and the way down
        pen = QPen(self.BLUE)
        pen.setWidthF(2.0)
        pen.setCapStyle(Qt.RoundCap)
        pen.setJoinStyle(Qt.RoundJoin)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        p.drawPolyline(QPolygonF([self._point(ox, oy, scale, lo, xy)
                                  for xy in path[:, :2]]))

    def _draw_flat(self, p, box, made) -> None:
        """The parts as they are cut, side by side: the board, the ramps and the rest."""
        laid = marble_run.layout(made)
        cut = laid["cut"]
        if not cut:
            return
        pts = np.vstack([np.asarray(q, dtype=float) for q in cut])
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        scale, ox, oy = self._fit(box, lo, hi)
        ramps = len(made["ramps"])
        i = 0
        for k, part in enumerate(made["parts"]):
            loops = cut[i:i + len(part["cut"])]
            i += len(part["cut"])
            if not loops:
                continue
            shade = self.LIGHT if k == 0 else self.MID if k <= ramps else self.DARK
            self._draw_path(p, loops, lo, scale, ox, oy, QColor(*[int(c) for c in shade]))

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#ffffff"))
        box = self.rect().adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        p.setPen(QPen(QColor("#c8c8c8")))
        p.drawRect(box)
        made = self.made
        if not made or box.width() <= 40 or box.height() <= 40:
            p.setPen(QColor("#808080"))
            p.drawText(box, Qt.AlignCenter, tr("no cut lines"))
            return
        split = box.x() + int(self.SPLIT * box.width())
        self._draw_front(p, QRectF(box.x(), box.y(), split - box.x(), box.height()), made)
        flat = QRectF(split + 8, box.y(), box.right() - split - 8, box.height())
        if flat.width() > 20:
            self._draw_flat(p, flat, made)


class MarbleRunDialog(QDialog):
    """The "Marble Run…" dialog: a marble run for the wall, for the laser or the mill.

    A rounded back board with the two keyhole hangers, a zigzag of ramps that stand out of
    it on tabs through slots - every ramp with a guard strip along its front edge and, after
    the first, an end wall so a marble that drops on it does not bounce off backwards - a V
    shaped funnel above the first ramp to drop the marbles in and a catch cup under the last
    to collect them. The ramps stand as far apart as the marble needs to fall from the end
    of one onto the next, so the spacing follows from the slope and the marble unless the
    user sets it; the preview shows the board from the front with the way of the marble and
    the flat parts, and the dialog starts where the user left the numbers (Settings) and
    remembers the new ones.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Marble Run"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=1.0, decimals=1, suffix=" mm"):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(decimals)
            sp.setSingleStep(step)
            sp.setSuffix(suffix)
            sp.setValue(float(value))
            sp.valueChanged.connect(self.refresh)
            return sp

        self.width = spin(marble_run.W_MIN, marble_run.W_MAX, s.marblerun_w, 10.0)
        self.width.setToolTip(tr("The width of the board"))
        self.ramps = QSpinBox()
        self.ramps.setRange(marble_run.RAMPS_MIN, marble_run.RAMPS_MAX)
        self.ramps.setValue(int(s.marblerun_ramps))
        self.ramps.setToolTip(tr("How many ramps the run has"))
        self.ramps.valueChanged.connect(self.refresh)
        self.marble = spin(marble_run.MARBLE_MIN, marble_run.MARBLE_MAX,
                           s.marblerun_marble, 2.0)
        self.marble.setToolTip(tr("The diameter of the marble"))
        self.slope = spin(marble_run.SLOPE_MIN, marble_run.SLOPE_MAX, s.marblerun_slope,
                          0.5, suffix="°")
        self.slope.setToolTip(tr("How steep the ramps are"))
        self.spacing = spin(0.0, marble_run.W_MAX, s.marblerun_spacing, 5.0, 0)
        self.spacing.setSpecialValueText(tr("Automatic"))
        self.spacing.setToolTip(tr("The space between two ramps, measured down the board; "
                                   "0 takes it from the slope and the marble"))
        self.thickness = spin(marble_run.T_MIN, marble_run.T_MAX, s.marblerun_t, 0.5)
        self.thickness.setToolTip(tr("The thickness of the sheet"))
        self.fit = spin(bookend.FIT_MIN, bookend.FIT_MAX, s.marblerun_fit, 0.05, 2)
        self.fit.setToolTip(tr("The clearance between a tab and its slot"))
        self.preview = MarbleRunPreview()
        self.info = QLabel()
        self.info.setWordWrap(True)
        lay.addRow(tr("Width"), self.width)
        lay.addRow(tr("Ramps"), self.ramps)
        lay.addRow(tr("Marble diameter"), self.marble)
        lay.addRow(tr("Slope"), self.slope)
        lay.addRow(tr("Ramp spacing"), self.spacing)
        lay.addRow(tr("Sheet thickness"), self.thickness)
        lay.addRow(tr("Fit"), self.fit)
        lay.addRow(tr("Preview"), self.preview)
        lay.addRow(self.info)
        self.bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.bb.accepted.connect(self.accept)
        self.bb.rejected.connect(self.reject)
        lay.addRow(self.bb)
        self.ok = self.bb.button(QDialogButtonBox.Ok)
        self.refresh()

    def options(self) -> dict:
        return {"w": round(self.width.value(), 3),
                "ramps": int(self.ramps.value()),
                "marble": round(self.marble.value(), 3),
                "slope": round(self.slope.value(), 3),
                "spacing": round(self.spacing.value(), 3) or None,
                "t": round(self.thickness.value(), 3),
                "fit": round(self.fit.value(), 3)}

    def _made(self):
        """The run of the current settings, or the ValueError that says why there is none."""
        o = self.options()
        return marble_run.marble_run(w=o["w"], ramps=o["ramps"], marble=o["marble"],
                                     slope=o["slope"], spacing=o["spacing"], t=o["t"],
                                     fit=o["fit"])

    def refresh(self, *_):
        """The preview and the line under the dials: what the run comes out at."""
        try:
            made = self._made()
        except ValueError as e:                 # a dial out of range: say so
            self.preview.set_made(None)
            self.info.setStyleSheet(f"color: {theme.color('invalid')};")
            self.info.setText(str(e))
            self.ok.setEnabled(False)
            return
        self.preview.set_made(made)
        self.info.setStyleSheet("")
        w, h = made["size"]
        self.info.setText(tr("{n} ramps, {k} parts, board {w} x {h} mm")
                          .format(n=len(made["ramps"]), k=len(made["parts"]),
                                  w=_mm1(w), h=_mm1(h)))
        self.ok.setEnabled(True)


class ToyCarPreview(QWidget):
    """The toy car from the side and its flat parts, for the "Toy Car…" dialog.

    On the left the car as it stands: the profile of the kind with its windows as holes and
    the wheels drawn in grey in their arches. On the right every part as it is cut, side by
    side in the row it is laid out in, the rings of hub engraving in blue on the wheels.
    """

    MARGIN = 10
    SPLIT = 0.55                    # the part of the preview the side view takes
    BODY = np.array([228.0, 208.0, 172.0])     # the body: light plywood
    WHEEL = np.array([150.0, 150.0, 150.0])    # the wheels: grey
    PART = np.array([205.0, 178.0, 134.0])     # the flat parts: a shade darker

    def __init__(self, parent=None):
        super().__init__(parent)
        self.made = None
        self.wheels = ()
        self.setMinimumSize(320, 200)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_car(self, made, wheels):
        """What to draw: the `toy_car` of `volura.toy_car` or None, and the (centre x, centre
        y, radius) of the wheels drawn in their arches."""
        self.made = made
        self.wheels = tuple(wheels)
        self.update()

    @staticmethod
    def _fit(box, lo, hi) -> tuple:
        """The scale and the offset that put the box (lo, hi) of millimetres in `box`."""
        w = max(float(hi[0] - lo[0]), 1e-6)
        h = max(float(hi[1] - lo[1]), 1e-6)
        scale = min(box.width() / w, box.height() / h)
        ox = box.x() + 0.5 * (box.width() - w * scale)
        oy = box.bottom() - 0.5 * (box.height() - h * scale)
        return scale, ox, oy

    @staticmethod
    def _point(ox, oy, scale, lo, xy) -> QPointF:
        """A point of millimetres to a point of the widget."""
        return QPointF(ox + (float(xy[0]) - float(lo[0])) * scale,
                       oy - (float(xy[1]) - float(lo[1])) * scale)

    @staticmethod
    def _loops(path, ox, oy, scale, lo, loop) -> None:
        """One closed loop of millimetres added to a path."""
        q = np.asarray(loop, dtype=float)
        if len(q) < 3:
            return
        path.moveTo(ToyCarPreview._point(ox, oy, scale, lo, q[0]))
        for xy in q[1:]:
            path.lineTo(ToyCarPreview._point(ox, oy, scale, lo, xy))
        path.closeSubpath()

    def _draw_side(self, p, box, made) -> None:
        """The side view: the wheels in grey first, then the profile with its windows."""
        wheels = [self._circle(cx, cy, r) for cx, cy, r in self.wheels]
        shapes = [np.asarray(made["profile"], dtype=float)] + wheels
        pts = np.vstack(shapes)
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        scale, ox, oy = self._fit(box, lo, hi)
        for q in wheels:
            colour = QColor(int(self.WHEEL[0]), int(self.WHEEL[1]), int(self.WHEEL[2]))
            p.setPen(QPen(colour.darker(140)))
            p.setBrush(colour)
            path = QPainterPath()
            self._loops(path, ox, oy, scale, lo, q)
            p.drawPath(path)
        colour = QColor(int(self.BODY[0]), int(self.BODY[1]), int(self.BODY[2]))
        p.setPen(QPen(colour.darker(140)))
        p.setBrush(colour)
        path = QPainterPath()
        path.setFillRule(Qt.OddEvenFill)
        for loop in made["parts"][0]["cut"]:
            self._loops(path, ox, oy, scale, lo, loop)
        p.drawPath(path)

    @staticmethod
    def _circle(cx, cy, r) -> np.ndarray:
        """A circle of radius `r` about (cx, cy) as a closed loop."""
        a = np.linspace(0.0, 2.0 * np.pi, 49)[:-1]
        return np.column_stack([float(cx) + float(r) * np.cos(a),
                                float(cy) + float(r) * np.sin(a)])

    def _draw_flat(self, p, box, made) -> None:
        """The parts as they are cut, side by side, their holes as holes of their part, and
        the rings of hub engraving in blue on the wheels."""
        cut = made["cut"]
        if not cut:
            return
        pts = np.vstack([np.asarray(q, dtype=float) for q in cut])
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        scale, ox, oy = self._fit(box, lo, hi)
        i = 0
        for part in made["parts"]:
            loops = cut[i:i + len(part["cut"])]
            i += len(part["cut"])
            if not loops:
                continue
            colour = QColor(int(self.PART[0]), int(self.PART[1]), int(self.PART[2]))
            p.setPen(QPen(colour.darker(140)))
            p.setBrush(colour)
            path = QPainterPath()
            path.setFillRule(Qt.OddEvenFill)
            for q in loops:
                self._loops(path, ox, oy, scale, lo, q)
            p.drawPath(path)
        blue = QColor("#0000ff")
        p.setPen(QPen(blue))
        p.setBrush(Qt.NoBrush)
        for ring in made["engrave"]:
            path = QPainterPath()
            self._loops(path, ox, oy, scale, lo, ring)
            p.drawPath(path)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#ffffff"))
        box = self.rect().adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        p.setPen(QPen(QColor("#c8c8c8")))
        p.drawRect(box)
        made = self.made
        if not made or box.width() <= 40 or box.height() <= 40:
            p.setPen(QColor("#808080"))
            p.drawText(box, Qt.AlignCenter, tr("no cut lines"))
            return
        split = box.x() + int(self.SPLIT * box.width())
        self._draw_side(p, QRectF(box.x(), box.y(), split - box.x(), box.height()), made)
        flat = QRectF(split + 8, box.y(), box.right() - split - 8, box.height())
        if flat.width() > 20:
            self._draw_flat(p, flat, made)


class ToyCarDialog(QDialog):
    """The "Toy Car…" dialog: a little toy car or truck for the laser or the mill.

    The body is the profile of the kind - a car, a pickup, a bus or a truck, seen from the
    side - cut as many times as the layers you ask for and glued as a stack, with the
    windows in the outer two layers only, four wheels on two dowels and four washers that
    keep them off the body. The preview shows the car from the side and its flat parts, and
    the line under the fields says how many parts and which dowel come out, or why there are
    none; the dialog starts where the user left the numbers (Settings) and remembers the new
    ones.
    """

    KINDS = ((tr("Car"), "car"), (tr("Pickup"), "pickup"), (tr("Bus"), "bus"),
             (tr("Truck"), "truck"))

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Toy Car"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=1.0, decimals=1):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(decimals)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            sp.valueChanged.connect(self.refresh)
            return sp

        self.kind = QComboBox()
        for label, key in self.KINDS:
            self.kind.addItem(label, key)
        self.kind.setCurrentIndex(max(0, self.kind.findData(str(s.toycar_kind or "car"))))
        self.kind.setToolTip(tr("The kind of the toy car"))
        self.kind.currentIndexChanged.connect(self.refresh)
        self.length = spin(toy_car.LENGTH_MIN, toy_car.LENGTH_MAX, s.toycar_length)
        self.length.setToolTip(tr("The length of the car, from its nose to its tail"))
        self.height = spin(toy_car.HEIGHT_MIN, 200.0, s.toycar_height)
        self.height.setToolTip(tr("The height of the car: at most a length of 1.5 times it"))
        self.layers = QSpinBox()
        self.layers.setRange(toy_car.LAYERS_MIN, toy_car.LAYERS_MAX)
        self.layers.setValue(int(s.toycar_layers))
        self.layers.setToolTip(tr("How many layers of the profile the body is cut from"))
        self.layers.valueChanged.connect(self.refresh)
        self.thickness = spin(toy_car.T_MIN, toy_car.T_MAX, s.toycar_t, 0.5)
        self.thickness.setToolTip(tr("The thickness of the sheet"))
        self.wheel = spin(toy_car.WHEEL_D_MIN, 100.0, s.toycar_wheel)
        self.wheel.setToolTip(tr("The diameter of the wheels: at most the height of the car"))
        self.axle = spin(toy_car.AXLE_D_MIN, toy_car.AXLE_D_MAX, s.toycar_axle, 0.2)
        self.axle.setToolTip(tr("The diameter of the dowel hole: the dowel the wheels stand on"))
        self.hubs = QCheckBox(tr("Hub circles on the wheels"))
        self.hubs.setChecked(bool(s.toycar_hubs))
        self.hubs.setToolTip(tr("A ring engraved on every wheel, at 0.6 of its radius"))
        self.hubs.toggled.connect(self.refresh)
        self.preview = ToyCarPreview()
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.note = QLabel()
        self.note.setWordWrap(True)
        lay.addRow(tr("Kind"), self.kind)
        lay.addRow(tr("Length"), self.length)
        lay.addRow(tr("Height"), self.height)
        lay.addRow(tr("Layers"), self.layers)
        lay.addRow(tr("Sheet thickness"), self.thickness)
        lay.addRow(tr("Wheel diameter"), self.wheel)
        lay.addRow(tr("Dowel hole"), self.axle)
        lay.addRow("", self.hubs)
        lay.addRow(tr("Preview"), self.preview)
        lay.addRow(self.info)
        lay.addRow(self.note)
        self.bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.bb.accepted.connect(self.accept)
        self.bb.rejected.connect(self.reject)
        lay.addRow(self.bb)
        self.ok = self.bb.button(QDialogButtonBox.Ok)
        self.refresh()

    def options(self) -> dict:
        return {"kind": str(self.kind.currentData()),
                "length": round(self.length.value(), 3),
                "height": round(self.height.value(), 3),
                "layers": int(self.layers.value()),
                "t": round(self.thickness.value(), 3),
                "wheel": round(self.wheel.value(), 3),
                "axle": round(self.axle.value(), 3),
                "hubs": bool(self.hubs.isChecked())}

    def _made(self):
        """The car of the current settings, or the ValueError that says why there is none."""
        o = self.options()
        return toy_car.toy_car(kind=o["kind"], length=o["length"], height=o["height"],
                               layers=o["layers"], t=o["t"], wheel_d=o["wheel"],
                               axle_d=o["axle"], hubs=o["hubs"])

    def refresh(self, *_):
        """The preview and the line under the dials: what the car comes out at."""
        try:
            made = self._made()
        except ValueError as e:                 # a dial out of range or no room: say so
            self.preview.set_car(None, ())
            self.info.setStyleSheet(f"color: {theme.color('invalid')};")
            self.info.setText(str(e))
            self.note.setText("")
            self.ok.setEnabled(False)
            return
        o = self.options()
        arches = toy_car.arches(o["kind"], o["length"], o["wheel"])
        self.preview.set_car(made, [(cx, cy, 0.5 * o["wheel"]) for cx, cy, _r in arches])
        self.info.setStyleSheet("")
        self.info.setText(tr("{n} parts, a dowel of {d} mm twice")
                          .format(n=len(made["parts"]), d=f"{made['dowel']:g}"))
        self.note.setText(made["note"])
        self.ok.setEnabled(True)


class OrnamentDialog(QDialog):
    """The "Christmas Ornament…" dialog: flat ornaments for the tree, for the laser.

    Paste a list of names - one per line, and {year} stands for the current year - and
    every name becomes one ornament of the shape you choose: a star, a bauble, a
    snowflake, a tree, a bell or a heart, with a hole for the ribbon at the top, the name
    engraved inside it and an optional pattern of cut-outs. The ornaments are laid out in
    a grid over the sheet in use, like the tags of the name list; an empty list makes one
    blank ornament. The preview shows the first ornament as it will be cut - the cutting
    in red, the engraving in blue - and the line under the fields says how many ornaments
    of what size come out while you turn them, or why there are none. The values come
    from Settings and are remembered, the list text too.
    """

    KINDS = ((tr("Star"), "star"), (tr("Bauble"), "bauble"),
             (tr("Snowflake"), "snowflake"), (tr("Tree"), "tree"),
             (tr("Bell"), "bell"), (tr("Heart"), "heart"))
    STYLES = ((tr("None"), "none"), (tr("Dots"), "dots"), (tr("Stars"), "stars"),
              (tr("Snowflake"), "snowflake"))

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.sheet = win.doc.sheet
        self.setWindowTitle(tr("Christmas Ornament"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=1.0):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            sp.valueChanged.connect(self.refresh)
            return sp

        self.names = QPlainTextEdit()
        self.names.setPlaceholderText(tr("One name per line"))
        self.names.setPlainText(str(s.ornament_names or ""))
        self.names.setTabChangesFocus(True)
        self.names.setToolTip(tr("The names, one per line; {year} stands for the current "
                                 "year; an empty list makes one blank ornament"))

        self.kind = QComboBox()
        for label, key in self.KINDS:
            self.kind.addItem(label, key)
        self.kind.setCurrentIndex(max(0, self.kind.findData(str(s.ornament_kind))))
        self.kind.setToolTip(tr("The shape of the ornament"))
        self.kind.currentIndexChanged.connect(self._kind_changed)

        self.size = spin(ornament.SIZE_MIN, ornament.SIZE_MAX, s.ornament_size)
        self.size.setToolTip(tr("The overall height of the ornament"))
        self.hole = spin(ornament.HOLE_MIN, ornament.HOLE_MAX, s.ornament_hole, 0.5)
        self.hole.setToolTip(tr("The hole at the top for the ribbon"))

        self.style = QComboBox()
        model = QStandardItemModel()
        for label, key in self.STYLES:
            item = QStandardItem(label)
            item.setEditable(False)
            model.appendRow(item)
            item.setData(key, Qt.ItemDataRole.UserRole)
        self.style.setModel(model)
        self.style.setCurrentIndex(max(0, self.style.findData(str(s.ornament_style))))
        self.style.setToolTip(tr("The pattern of cut-outs inside the ornament"))
        self.style.currentIndexChanged.connect(self.refresh)

        self.family = QFontComboBox()
        self.family.setCurrentFont(QFont(s.ornament_family or fonts.default_family()))
        self.family.setToolTip(tr("The font of the letters"))
        self.family.currentFontChanged.connect(self.refresh)
        self.bold = QCheckBox(tr("Bold"))
        self.bold.setChecked(bool(s.ornament_bold))
        self.bold.setToolTip(tr("Thicker strokes, which read from further away"))
        self.bold.toggled.connect(self.refresh)

        self.preview = ClockFacePreview()
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setToolTip(tr("How many ornaments of what size come out"))

        lay.addRow(tr("Names"), self.names)
        lay.addRow(tr("Shape"), self.kind)
        lay.addRow(tr("Size"), self.size)
        lay.addRow(tr("Hole diameter"), self.hole)
        lay.addRow(tr("Cut-outs"), self.style)
        lay.addRow(tr("Font"), self.family)
        lay.addRow("", self.bold)
        lay.addRow(tr("Preview"), self.preview)
        lay.addRow("", self.info)
        self.bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.bb.accepted.connect(self.accept)
        self.bb.rejected.connect(self.reject)
        lay.addRow(self.bb)
        self.names.textChanged.connect(self.refresh)
        self._kind_changed()
        self.refresh()

    @staticmethod
    def names_of(text, year=None) -> list[str]:
        """The names of the text box: one per line, blank lines out and {year} standing
        for the year - the current one, or `year` - so "{year}" engraves next year's too.
        An empty list makes one blank ornament."""
        names = [line.strip() for line in ornament.expand_year(text, year).splitlines()
                 if line.strip()]
        return names or [""]

    def _kind_changed(self, *_):
        """The snowflake cut-out only makes sense on the bauble."""
        bauble = str(self.kind.currentData()) == "bauble"
        self.style.model().item(3).setEnabled(bauble)
        if not bauble and str(self.style.currentData()) == "snowflake":
            self.style.setCurrentIndex(0)

    def _area(self):
        """The sheet the ornaments are laid out on, when the worksheet knows one."""
        sheet = self.sheet
        if sheet.sheet_w and sheet.sheet_h:
            return float(sheet.sheet_w), float(sheet.sheet_h)
        return None

    def options(self) -> dict:
        return {"kind": str(self.kind.currentData()),
                "size": round(self.size.value(), 3),
                "names": self.names.toPlainText(),
                "hole_d": round(self.hole.value(), 3),
                "style": str(self.style.currentData()),
                "family": self.family.currentFont().family(),
                "bold": bool(self.bold.isChecked())}

    def refresh(self, *_):
        """The preview of the first ornament and the line under the fields: how many
        ornaments of what size, or why there are none."""
        try:
            made = self._made()
        except ValueError as e:                 # a name too long or no room: say so
            self.preview.set_face(None)
            self.info.setStyleSheet(f"color: {theme.color('invalid')};")
            self.info.setText(str(e))
            self.bb.button(QDialogButtonBox.Ok).setEnabled(False)
            return
        self.info.setStyleSheet("")
        # the size of one ornament, not of the whole sheet of them
        pts = np.vstack([np.asarray(L, dtype=float) for L in made[0]["cut"]])
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        loc = QLocale()                         # 49,5 in Dutch, like the spin boxes
        text = (tr("1 ornament of {w} x {h} mm") if len(made) == 1
                else tr("{n} ornaments of {w} x {h} mm"))
        self.info.setText(text.format(
            n=len(made), w=loc.toString(float(hi[0] - lo[0]), "f", 0),
            h=loc.toString(float(hi[1] - lo[1]), "f", 0)))
        self.preview.set_face(made[0])
        self.bb.button(QDialogButtonBox.Ok).setEnabled(True)

    def _made(self):
        """The ornaments of the current settings, or the ValueError that says why there
        are none."""
        o = self.options()
        return ornament.sheet(o["kind"], self.names_of(o["names"]), o["size"], gap=4.0,
                              area=self._area(), hole_d=o["hole_d"], style=o["style"],
                              family=o["family"] or None, bold=o["bold"])


class MobilePreview(QWidget):
    """The mobile as it will hang and as it will be cut, for the "Mobile…" dialog.

    The same small painter as the clock face preview, twice in one box: the assembled
    mobile on the left - the arms, the shapes and the threads between them as thin
    lines - and the flat parts on the right, the cutting in red, as they stand on
    their layer.
    """

    MARGIN = 10

    def __init__(self, parent=None):
        super().__init__(parent)
        self.tree = None
        self.flat = None
        self.setMinimumSize(300, 240)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_mobile(self, made, laid):
        """What to draw: the mobile of `mobile.mobile` and its flat layout of
        `mobile.flat`, or None."""
        self.tree = None if made is None else made["tree"]
        self.flat = None if laid is None else laid
        self.update()

    def _panel(self, p, box, colours, threads=()):
        """One half of the preview: the loops fitted in `box`, `threads` as thin grey
        lines, the loops by colour - `colours` a list of (loop, colour)."""
        all_loops = [q for q, _ in colours]
        if threads:
            all_loops = all_loops + [np.array([t[0], t[1]], dtype=float)
                                     for t in threads]
        if not all_loops or box.width() <= 0 or box.height() <= 0:
            return
        pts = np.vstack(all_loops)
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        w = max(float(hi[0] - lo[0]), 1e-6)
        h = max(float(hi[1] - lo[1]), 1e-6)
        scale = min(box.width() / w, box.height() / h)
        ox = box.x() + 0.5 * (box.width() - w * scale)
        oy = box.bottom() - 0.5 * (box.height() - h * scale)

        def point(xy):
            return QPointF(ox + (float(xy[0]) - float(lo[0])) * scale,
                           oy - (float(xy[1]) - float(lo[1])) * scale)

        for t in threads:
            pen = QPen(QColor("#9a9a9a"))
            pen.setWidthF(0.8)
            p.setPen(pen)
            p.drawLine(point(t[0]), point(t[1]))
        for q, colour in colours:
            q = np.asarray(q, dtype=float)
            if len(q) < 2:
                continue
            pen = QPen(QColor(colour))
            pen.setWidthF(1.2)
            p.setPen(pen)
            path = QPainterPath(point(q[0]))
            for xy in q[1:]:
                path.lineTo(point(xy))
            path.closeSubpath()                 # the loops are closed: draw the last edge
            p.drawPath(path)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#ffffff"))
        box = self.rect().adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        p.setPen(QPen(QColor("#c8c8c8")))
        p.drawRect(box)
        if self.tree is None or self.flat is None or box.width() <= 0 \
                or box.height() <= 0:
            p.setPen(QColor("#808080"))
            p.drawText(box, Qt.AlignCenter, tr("no cut lines"))
            return
        half = 0.5 * (box.width() - 6.0)
        left = QRectF(box.left(), box.top(), half, box.height())
        right = QRectF(box.left() + half + 6.0, box.top(), half, box.height())
        # the assembled mobile: the arms in dark grey, the shapes in red, the threads
        # between them
        arms, shapes, threads = [], [], []

        def walk(node):
            if node["kind"] == "arm":
                arms.append(node)
            else:
                shapes.append(node)
            threads.extend(node["threads"])
            for child in node.get("children", []):
                walk(child)

        walk(self.tree)
        self._panel(p, left,
                    [(q, "#3c3c3c") for n in arms for q in n["loops"]]
                    + [(q, "#d23b3b") for n in shapes for q in n["loops"]],
                    threads)
        # the flat parts, the cutting in red
        self._panel(p, right,
                    [(q, "#d23b3b") for part in self.flat["parts"]
                     for q in part["cut"]])


class MobileDialog(QDialog):
    """The "Mobile…" dialog: a hanging mobile for the laser, from one sheet.

    Shapes - a star, a heart, a moon, a cloud, a bird, a fish or a circle, or the
    selected shapes - hang from balanced arms in a tree: "balanced" a full binary tree
    of 2^levels shapes, "cascade" the classic Calder cascade. Volura works out where
    the hanging hole of every arm goes so the mobile hangs level - the balance point
    of everything hanging from it, the arm's own weight included - and the parts, the
    arms with their three holes and the shapes with theirs, are cut flat from one
    sheet with small holes for the thread. The preview shows the assembled mobile with
    its threads and the flat parts; the line under the fields says how many parts come
    out and how wide they are, or why there are none. The values come from Settings
    and are remembered.
    """

    LAYOUTS = ((tr("Balanced"), "balanced"), (tr("Cascade"), "cascade"))
    KINDS = ((tr("Star"), "star"), (tr("Heart"), "heart"), (tr("Moon"), "moon"),
             (tr("Cloud"), "cloud"), (tr("Bird"), "bird"), (tr("Fish"), "fish"),
             (tr("Circle"), "circle"))

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Mobile"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=1.0):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            sp.valueChanged.connect(self.refresh)
            return sp

        self.levels = QSpinBox()
        self.levels.setRange(mobile.LEVELS_MIN, mobile.LEVELS_MAX)
        self.levels.setValue(int(s.mobile_levels))
        self.levels.setToolTip(tr("The levels of arms: one arm at the top, a full tree below it"))
        self.levels.valueChanged.connect(self.refresh)

        self.arrangement = QComboBox()
        for label, key in self.LAYOUTS:
            self.arrangement.addItem(label, key)
        self.arrangement.setCurrentIndex(max(0, self.arrangement.findData(str(s.mobile_layout))))
        self.arrangement.setToolTip(tr("Balanced: a full tree of shapes; cascade: the classic Calder cascade"))
        self.arrangement.currentIndexChanged.connect(self.refresh)

        grid = QGridLayout()
        grid.setSpacing(2)
        self.checks = {}
        for i, (label, key) in enumerate(self.KINDS):
            check = QCheckBox(label)
            check.setChecked(key in (s.mobile_kinds or []))
            check.toggled.connect(self.refresh)
            self.checks[key] = check
            grid.addWidget(check, i // 4, i % 4)
        self.shapes = QWidget()
        self.shapes.setLayout(grid)
        self.shapes.setToolTip(tr("The shapes the mobile hangs, cycled over the arms"))

        self.size = spin(mobile.SIZE_MIN, mobile.SIZE_MAX, s.mobile_size)
        self.size.setToolTip(tr("The height of the shapes"))
        self.vary = QCheckBox(tr("Vary the sizes"))
        self.vary.setChecked(bool(s.mobile_vary))
        self.vary.setToolTip(tr("The sizes differ by up to 20 %, so the shapes are not all the same"))
        self.vary.toggled.connect(self.refresh)
        self.seed = QSpinBox()
        self.seed.setRange(0, 999999)
        self.seed.setValue(int(s.mobile_seed))
        self.seed.setToolTip(tr("The pattern number of the random sizes; the same number gives the same mobile"))
        self.seed.valueChanged.connect(self.refresh)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.vary)
        row.addWidget(self.seed)
        row.addStretch(1)
        vary_row = QWidget()
        vary_row.setLayout(row)

        self.span = spin(mobile.SPAN_MIN, mobile.SPAN_MAX, s.mobile_span)
        self.span.setToolTip(tr("The length of the top arm; each arm down is 65 % of the one above"))
        self.arm_w = spin(mobile.ARM_W_MIN, mobile.ARM_W_MAX, s.mobile_arm_w)
        self.arm_w.setToolTip(tr("The width of the arms, with round ends"))
        self.hole = spin(1.0, 6.0, s.mobile_hole, 0.5)
        self.hole.setToolTip(tr("The hole for the thread at the ends of the arms and at the top of the shapes"))

        self.preview = MobilePreview()
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setToolTip(tr("How many parts come out and how wide they are"))

        lay.addRow(tr("Levels"), self.levels)
        lay.addRow(tr("Layout"), self.arrangement)
        lay.addRow(tr("Shapes"), self.shapes)
        lay.addRow(tr("Size"), self.size)
        lay.addRow("", vary_row)
        lay.addRow(tr("Span"), self.span)
        lay.addRow(tr("Arm width"), self.arm_w)
        lay.addRow(tr("Thread hole"), self.hole)
        lay.addRow(tr("Preview"), self.preview)
        lay.addRow("", self.info)
        self.bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.bb.accepted.connect(self.accept)
        self.bb.rejected.connect(self.reject)
        lay.addRow(self.bb)
        self.refresh()

    def options(self) -> dict:
        return {"levels": int(self.levels.value()),
                "layout": str(self.arrangement.currentData()),
                "kinds": [key for key, check in self.checks.items() if check.isChecked()],
                "size": round(self.size.value(), 3),
                "vary": bool(self.vary.isChecked()),
                "seed": int(self.seed.value()),
                "span": round(self.span.value(), 3),
                "arm_w": round(self.arm_w.value(), 3),
                "hole_d": round(self.hole.value(), 3)}

    def refresh(self, *_):
        """The preview of the assembled mobile and of the flat parts, and the line
        under the fields: how many parts of how wide, or why there are none."""
        o = self.options()
        try:
            made = mobile.mobile(levels=o["levels"], layout=o["layout"],
                                 kinds=tuple(o["kinds"]), size=o["size"],
                                 span=o["span"], arm_w=o["arm_w"], hole_d=o["hole_d"],
                                 vary=o["vary"], seed=o["seed"])
            laid = mobile.flat(made["parts"])
        except ValueError as e:                 # an arm too short: say so
            self.preview.set_mobile(None, None)
            self.info.setStyleSheet(f"color: {theme.color('invalid')};")
            self.info.setText(str(e))
            self.bb.button(QDialogButtonBox.Ok).setEnabled(False)
            return
        self.info.setStyleSheet("")
        loc = QLocale()                         # 49,5 in Dutch, like the spin boxes
        self.info.setText(tr("{n} parts, {w} mm wide").format(
            n=len(made["parts"]), w=loc.toString(float(laid["size"][0]), "f", 0)))
        self.preview.set_mobile(made, laid)
        self.bb.button(QDialogButtonBox.Ok).setEnabled(True)


class ClockFacePreview(QWidget):
    """The clock face as it will be cut, for the "Clock Face…" dialog.

    The same small painter as the jigsaw preview: the face fitted in the box, the cut
    loops in red and the engrave loops in blue, as they stand on their layers.
    """

    MARGIN = 10

    def __init__(self, parent=None):
        super().__init__(parent)
        self.cut = []
        self.engrave = []
        self.setMinimumSize(240, 220)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_face(self, made):
        """What to draw: the cut and engrave loops of `clock_face.clock_face`, or None."""
        self.cut = [] if made is None else list(made["cut"])
        self.engrave = [] if made is None else list(made["engrave"])
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#ffffff"))
        box = self.rect().adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        p.setPen(QPen(QColor("#c8c8c8")))
        p.drawRect(box)
        loops = list(self.cut) + list(self.engrave)
        if not loops or box.width() <= 0 or box.height() <= 0:
            p.setPen(QColor("#808080"))
            p.drawText(box, Qt.AlignCenter, tr("no cut lines"))
            return
        pts = np.vstack([np.asarray(q, dtype=float) for q in loops])
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        w = max(float(hi[0] - lo[0]), 1e-6)
        h = max(float(hi[1] - lo[1]), 1e-6)
        scale = min(box.width() / w, box.height() / h)
        ox = box.x() + 0.5 * (box.width() - w * scale)
        oy = box.bottom() - 0.5 * (box.height() - h * scale)

        def point(xy):
            return QPointF(ox + (float(xy[0]) - float(lo[0])) * scale,
                           oy - (float(xy[1]) - float(lo[1])) * scale)

        for q, colour in ([(q, "#d23b3b") for q in self.cut]
                          + [(q, "#2f6fd6") for q in self.engrave]):
            q = np.asarray(q, dtype=float)
            if len(q) < 2:
                continue
            pen = QPen(QColor(colour))
            pen.setWidthF(1.2)
            p.setPen(pen)
            path = QPainterPath(point(q[0]))
            for xy in q[1:]:
                path.lineTo(point(xy))
            path.closeSubpath()                 # the loops are closed: draw the last edge
            p.drawPath(path)


class ClockFaceDialog(QDialog):
    """The "Clock Face…" dialog: a face for a quartz clock movement, for the laser.

    The outline (a round or a rounded square face), the hour and minute marks, the
    numerals (Arabic, Roman or none) and the centre hole for the spindle of a
    standard quartz movement, with an optional keyhole hanger at the back-top. The
    dialog draws a small preview on every change - the cut loops in red, the engrave
    loops in blue - says when the numerals do not fit, and remembers the last
    settings.
    """

    SHAPES = ((tr("Round"), "round"), (tr("Square"), "square"))
    MARKS = ((tr("Tick lines"), "lines"), (tr("Dots"), "dots"), (tr("None"), "none"))
    NUMERALS = ((tr("Arabic"), "arabic"), (tr("Roman"), "roman"), (tr("None"), "none"))

    def __init__(self, win):
        super().__init__(win)
        from .fonts import PREFERRED
        s = win.settings
        self.setWindowTitle(tr("Clock Face"))
        lay = QFormLayout(self)

        def millimetres(lo, hi, value, step=1.0):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.shape = QComboBox()
        for label, key in self.SHAPES:
            self.shape.addItem(label, key)
        self.shape.setCurrentIndex(max(0, self.shape.findData(str(s.clock_face_shape))))
        self.shape.setToolTip(tr("The outline of the face"))
        self.size = millimetres(clock_face.SIZE_MIN, clock_face.SIZE_MAX, s.clock_face_size)
        self.size.setToolTip(tr("The diameter of the face, or the side of a square face"))
        self.radius = millimetres(0.0, 300.0, s.clock_face_radius)
        self.radius.setToolTip(tr("The radius of the rounded corners of a square face"))
        self.marks = QComboBox()
        for label, key in self.MARKS:
            self.marks.addItem(label, key)
        self.marks.setCurrentIndex(max(0, self.marks.findData(str(s.clock_face_marks))))
        self.marks.setToolTip(tr("The hour and minute marks at the edge of the face"))
        self.minutes = QCheckBox(tr("Minute marks"))
        self.minutes.setToolTip(tr("Also the 48 minute marks between the hour marks"))
        self.minutes.setChecked(bool(s.clock_face_minutes))
        self.numerals = QComboBox()
        for label, key in self.NUMERALS:
            self.numerals.addItem(label, key)
        self.numerals.setCurrentIndex(max(0, self.numerals.findData(str(s.clock_face_numerals))))
        self.numerals.setToolTip(tr("The hour numbers on the face"))
        self.quarters = QCheckBox(tr("Only 12, 3, 6 and 9"))
        self.quarters.setToolTip(tr("Leave the other hour numbers out"))
        self.quarters.setChecked(bool(s.clock_face_only_quarters))
        self.num_height = millimetres(0.0, 200.0, s.clock_face_height)
        self.num_height.setSpecialValueText(tr("Automatic"))
        self.num_height.setToolTip(tr("The height of the numerals; 0 lets them fit the face"))
        self.family = QComboBox()
        self.family.addItems(PREFERRED)
        if str(s.clock_face_family) in PREFERRED:
            self.family.setCurrentText(str(s.clock_face_family))
        self.family.setToolTip(tr("The font of the numerals"))
        self.bold = QCheckBox(tr("Bold"))
        self.bold.setToolTip(tr("The numerals in a bold font"))
        self.bold.setChecked(bool(s.clock_face_bold))
        self.hole = millimetres(clock_face.HOLE_MIN, clock_face.HOLE_MAX, s.clock_face_hole, 0.5)
        self.hole.setToolTip(tr("The hole for the spindle of the quartz movement"))
        self.keyhole = QCheckBox(tr("Keyhole hanger"))
        self.keyhole.setToolTip(tr("A keyhole-shaped cut-out at the back-top, to hang the face "
                                   "on a screw"))
        self.keyhole.setChecked(bool(s.clock_face_keyhole))
        self.preview = ClockFacePreview()
        self.error = QLabel()
        self.error.setStyleSheet(f"color: {theme.color('invalid')};")

        for widget in (self.size, self.radius, self.num_height, self.hole):
            widget.valueChanged.connect(self.refresh)
        for combo in (self.shape, self.marks, self.numerals):
            combo.currentIndexChanged.connect(self.refresh)
        for check in (self.minutes, self.quarters, self.bold, self.keyhole):
            check.toggled.connect(self.refresh)

        lay.addRow(tr("Shape"), self.shape)
        lay.addRow(tr("Size"), self.size)
        lay.addRow(tr("Corner radius"), self.radius)
        lay.addRow(tr("Marks"), self.marks)
        lay.addRow("", self.minutes)
        lay.addRow(tr("Numerals"), self.numerals)
        lay.addRow("", self.quarters)
        lay.addRow(tr("Numeral height"), self.num_height)
        lay.addRow(tr("Font"), self.family)
        lay.addRow("", self.bold)
        lay.addRow(tr("Centre hole"), self.hole)
        lay.addRow("", self.keyhole)
        lay.addRow(tr("Preview"), self.preview)
        lay.addRow(self.error)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)
        self.refresh()

    def options(self) -> dict:
        return {"shape": str(self.shape.currentData()), "size": round(self.size.value(), 3),
                "radius": round(self.radius.value(), 3), "marks": str(self.marks.currentData()),
                "minutes": bool(self.minutes.isChecked()),
                "numerals": str(self.numerals.currentData()),
                "only_quarters": bool(self.quarters.isChecked()),
                "num_height": round(self.num_height.value(), 3),
                "family": self.family.currentText(), "bold": bool(self.bold.isChecked()),
                "hole_d": round(self.hole.value(), 3), "keyhole": bool(self.keyhole.isChecked())}

    def refresh(self, *_):
        """The preview and the error of the settings as they are."""
        self.radius.setEnabled(self.shape.currentData() == "square")
        o = self.options()
        try:
            made = clock_face.clock_face(
                shape=o["shape"], size=o["size"], radius=o["radius"], marks_style=o["marks"],
                minutes=o["minutes"], numerals=o["numerals"], only_quarters=o["only_quarters"],
                family=o["family"], bold=o["bold"], hole_d=o["hole_d"], keyhole=o["keyhole"],
                num_height=o["num_height"] or None)
        except ValueError as e:                 # numerals that do not fit: say so
            self.preview.set_face(None)
            self.error.setText(str(e))
            return
        self.preview.set_face(made)
        self.error.setText("")


class CalendarPreview(QWidget):
    """The perpetual calendar as it will be cut, for the "Perpetual Calendar…" dialog.

    The same small painter as the clock face preview, over every part of the calendar as
    it is assembled: the front plate with the three discs behind it and their grips out
    of the plate, the cut loops in red and the labels of the discs in blue, as they stand
    on their layers.
    """

    MARGIN = 10

    def __init__(self, parent=None):
        super().__init__(parent)
        self.parts = []
        self.setMinimumSize(240, 220)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_calendar(self, made):
        """What to draw: the parts of `calendar_discs.calendar`, or None."""
        self.parts = [] if made is None else [
            (list(part["cut"]), list(part["engrave"])) for part in made["parts"]]
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#ffffff"))
        box = self.rect().adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        p.setPen(QPen(QColor("#c8c8c8")))
        p.drawRect(box)
        loops = [q for cut, engrave in self.parts for q in list(cut) + list(engrave)]
        if not loops or box.width() <= 0 or box.height() <= 0:
            p.setPen(QColor("#808080"))
            p.drawText(box, Qt.AlignCenter, tr("no cut lines"))
            return
        pts = np.vstack([np.asarray(q, dtype=float) for q in loops])
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        w = max(float(hi[0] - lo[0]), 1e-6)
        h = max(float(hi[1] - lo[1]), 1e-6)
        scale = min(box.width() / w, box.height() / h)
        ox = box.x() + 0.5 * (box.width() - w * scale)
        oy = box.bottom() - 0.5 * (box.height() - h * scale)

        def point(xy):
            return QPointF(ox + (float(xy[0]) - float(lo[0])) * scale,
                           oy - (float(xy[1]) - float(lo[1])) * scale)

        for cut, engrave in self.parts:
            for kind, loops, colour in (("cut", cut, "#d23b3b"), ("engrave", engrave, "#2f6fd6")):
                for q in loops:
                    q = np.asarray(q, dtype=float)
                    if len(q) < 2:
                        continue
                    pen = QPen(QColor(colour))
                    pen.setWidthF(1.2)
                    p.setPen(pen)
                    path = QPainterPath(point(q[0]))
                    for xy in q[1:]:
                        path.lineTo(point(xy))
                    path.closeSubpath()          # the loops are closed: draw the last edge
                    p.drawPath(path)


class PerpetualCalendarDialog(QDialog):
    """The "Perpetual Calendar…" dialog: a calendar of turning discs for the laser.

    A plate with three windows - the day of the week, the date and the month - and three
    discs behind it that turn on pins and carry their names engraved round their rim, a
    spacer that holds the discs and a back plate to hang it on. The dialog draws a small
    preview of the assembled calendar on every change, says how many parts it is or why
    there are none, and remembers the last settings.
    """

    def __init__(self, win):
        super().__init__(win)
        from .fonts import PREFERRED
        s = win.settings
        self.setWindowTitle(tr("Perpetual Calendar"))
        lay = QFormLayout(self)

        def millimetres(lo, hi, value, step=1.0):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.width = millimetres(calendar_discs.W_MIN, calendar_discs.W_MAX, s.pcal_w)
        self.width.setToolTip(tr("The width of the plate"))
        self.height = millimetres(calendar_discs.H_MIN, calendar_discs.H_MAX, s.pcal_h)
        self.height.setToolTip(tr("The height of the plate"))
        self.thickness = millimetres(calendar_discs.T_MIN, calendar_discs.T_MAX, s.pcal_t)
        self.thickness.setToolTip(tr("The sheet every part of the calendar is cut from"))
        self.pin = millimetres(calendar_discs.PIN_MIN, calendar_discs.PIN_MAX, s.pcal_pin, 0.5)
        self.pin.setToolTip(tr("The pin the discs turn on"))
        self.grip = millimetres(calendar_discs.GRIP_MIN, calendar_discs.GRIP_MAX, s.pcal_grip)
        self.grip.setToolTip(tr("How far a disc sticks out of the plate, to turn it with a "
                                "finger"))
        self.short = QCheckBox(tr("Short names"))
        self.short.setToolTip(tr("MON and JAN instead of Monday and January"))
        self.short.setChecked(bool(s.pcal_short))
        self.ridges = QCheckBox(tr("Grip ridges on the discs"))
        self.ridges.setToolTip(tr("A small V in the rim of every disc between two labels, to "
                                  "grip it"))
        self.ridges.setChecked(bool(s.pcal_ridges))
        self.family = QComboBox()
        self.family.addItems(PREFERRED)
        if str(s.pcal_family) in PREFERRED:
            self.family.setCurrentText(str(s.pcal_family))
        self.family.setToolTip(tr("The font of the labels"))
        self.bold = QCheckBox(tr("Bold"))
        self.bold.setToolTip(tr("The labels in a bold font"))
        self.bold.setChecked(bool(s.pcal_bold))
        self.preview = CalendarPreview()
        # no colour up front: a label that starts in the invalid colour kept it on screen
        # after refresh cleared its style sheet - refresh sets the colour when it is needed
        self.info = QLabel()

        for widget in (self.width, self.height, self.thickness, self.pin, self.grip):
            widget.valueChanged.connect(self.refresh)
        for check in (self.short, self.ridges, self.bold):
            check.toggled.connect(self.refresh)
        self.family.currentTextChanged.connect(self.refresh)

        lay.addRow(tr("Width"), self.width)
        lay.addRow(tr("Height"), self.height)
        lay.addRow(tr("Sheet thickness"), self.thickness)
        lay.addRow(tr("Pin diameter"), self.pin)
        lay.addRow(tr("Grip"), self.grip)
        lay.addRow("", self.short)
        lay.addRow("", self.ridges)
        lay.addRow(tr("Font"), self.family)
        lay.addRow("", self.bold)
        lay.addRow(tr("Preview"), self.preview)
        lay.addRow(self.info)
        self.bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.bb.accepted.connect(self.accept)
        self.bb.rejected.connect(self.reject)
        lay.addRow(self.bb)
        self.refresh()

    def options(self) -> dict:
        return {"w": round(self.width.value(), 3), "h": round(self.height.value(), 3),
                "t": round(self.thickness.value(), 3), "pin_d": round(self.pin.value(), 3),
                "grip": round(self.grip.value(), 3), "short": bool(self.short.isChecked()),
                "ridges": bool(self.ridges.isChecked()),
                "family": self.family.currentText(), "bold": bool(self.bold.isChecked())}

    def letters(self):
        """The `letters` callable of the font and the weight chosen here."""
        return calendar_discs.font_letters(family=self.family.currentText(),
                                           bold=self.bold.isChecked())

    def refresh(self, *_):
        """The preview and the line under the fields: how many parts of what size, or why
        there are none."""
        o = self.options()
        try:
            made = calendar_discs.calendar(w=o["w"], h=o["h"], t=o["t"], pin_d=o["pin_d"],
                                           grip=o["grip"], short=o["short"],
                                           letters=self.letters(), ridges=o["ridges"])
        except ValueError as e:                 # the labels do not fit: say so
            self.preview.set_calendar(None)
            self.info.setStyleSheet(f"color: {theme.color('invalid')};")
            self.info.setText(str(e))
            self.bb.button(QDialogButtonBox.Ok).setEnabled(False)
            return
        self.preview.set_calendar(made)
        self.info.setStyleSheet("")
        loc = QLocale()                         # 120,0 in Dutch, like the spin boxes
        w, h = made["size"]
        self.info.setText(tr("{n} parts, {w} x {h} mm").format(
            n=len(made["parts"]), w=loc.toString(float(w), "f", 0),
            h=loc.toString(float(h), "f", 0)))
        self.bb.button(QDialogButtonBox.Ok).setEnabled(True)


class AdventPreview(QWidget):
    """The front of an advent calendar as it will be cut, for the "Advent Calendar…" dialog.

    The same small painter as the clock face preview: the plate fitted in the box with the
    doors in it, the cut loops and the three cut sides of every door in red, the slits of
    their hinges and the numbers in blue, as they stand on their layers.
    """

    MARGIN = 10

    def __init__(self, parent=None):
        super().__init__(parent)
        self.plate = None
        self.setMinimumSize(240, 220)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_calendar(self, made):
        """What to draw: the front plate of `advent.advent`, or None."""
        self.plate = None if made is None else [
            list(made["plates"][0][kind]) for kind in ("cut", "open", "slits", "engrave")]
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#ffffff"))
        box = self.rect().adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        p.setPen(QPen(QColor("#c8c8c8")))
        p.drawRect(box)
        plate = self.plate or [[], [], [], []]
        loops = [q for kind in plate for q in kind]
        if not loops or box.width() <= 0 or box.height() <= 0:
            p.setPen(QColor("#808080"))
            p.drawText(box, Qt.AlignCenter, tr("no cut lines"))
            return
        pts = np.vstack([np.asarray(q, dtype=float) for q in loops])
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        w = max(float(hi[0] - lo[0]), 1e-6)
        h = max(float(hi[1] - lo[1]), 1e-6)
        scale = min(box.width() / w, box.height() / h)
        ox = box.x() + 0.5 * (box.width() - w * scale)
        oy = box.bottom() - 0.5 * (box.height() - h * scale)

        def point(xy):
            return QPointF(ox + (float(xy[0]) - float(lo[0])) * scale,
                           oy - (float(xy[1]) - float(lo[1])) * scale)

        for kind, colour, closed in ((0, "#d23b3b", True), (1, "#d23b3b", False),
                                     (2, "#2f6fd6", False), (3, "#2f6fd6", True)):
            pen = QPen(QColor(colour))
            pen.setWidthF(1.2)
            p.setPen(pen)
            for q in plate[kind]:
                q = np.asarray(q, dtype=float)
                if len(q) < 2:
                    continue
                path = QPainterPath(point(q[0]))
                for xy in q[1:]:
                    path.lineTo(point(xy))
                if closed:
                    path.closeSubpath()          # a cut loop is closed: draw the last edge
                p.drawPath(path)


class AdventCalendarDialog(QDialog):
    """The "Advent Calendar…" dialog: a flat layered advent calendar for the laser.

    A front plate - a house front with a pitched roof, a fir tree or a plain rectangle - with
    24 numbered doors cut on three sides and hanging on a living hinge, a spacer with a pocket
    behind every door for a small gift and a back plate to hang it on. The dialog draws a
    preview of the front on every change, says how many doors and plates it is or why there
    are none, and remembers the last settings.
    """

    SHAPES = ((tr("Rectangle"), "rect"), (tr("House"), "house"), (tr("Fir tree"), "tree"))

    def __init__(self, win):
        super().__init__(win)
        from .fonts import PREFERRED
        s = win.settings
        self.setWindowTitle(tr("Advent Calendar"))
        lay = QFormLayout(self)

        def millimetres(lo, hi, value, step=1.0):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.shape = QComboBox()
        for label, key in self.SHAPES:
            self.shape.addItem(label, key)
        self.shape.setCurrentIndex(max(0, self.shape.findData(str(s.advent_shape))))
        self.shape.setToolTip(tr("The shape of the front of the calendar"))
        self.width = millimetres(advent.W_MIN, advent.W_MAX, s.advent_w, 10.0)
        self.width.setToolTip(tr("The width of the plate"))
        self.height = millimetres(advent.H_MIN, advent.H_MAX, s.advent_h, 10.0)
        self.height.setToolTip(tr("The height of the plate"))
        self.border = millimetres(advent.BORDER_MIN, advent.BORDER_MAX, s.advent_border)
        self.border.setToolTip(tr("The border between the outline of the plate and its doors"))
        self.gap = millimetres(advent.GAP_MIN, advent.GAP_MAX, s.advent_gap)
        self.gap.setToolTip(tr("The air between two doors"))
        self.thickness = millimetres(advent.T_MIN, advent.T_MAX, s.advent_t, 0.5)
        self.thickness.setToolTip(tr("The sheet every plate is cut from"))
        self.spacers = QSpinBox()
        self.spacers.setRange(advent.SPACERS_MIN, advent.SPACERS_MAX)
        self.spacers.setValue(int(s.advent_spacers))
        self.spacers.setToolTip(tr("How many spacer plates there are, for a deeper pocket"))
        self.shuffle = QCheckBox(tr("Shuffle the numbers"))
        self.shuffle.setToolTip(tr("The days are not in reading order, so every morning is a "
                                   "surprise"))
        self.shuffle.setChecked(bool(s.advent_shuffle))
        self.seed = QSpinBox()
        self.seed.setRange(1, 999999)
        self.seed.setValue(int(s.advent_seed))
        self.seed.setToolTip(tr("The same seed gives the same order of the days"))
        self.new_order = QPushButton(tr("New order"))
        self.new_order.setToolTip(tr("Another order of the days"))
        self.new_order.clicked.connect(self._new_order)
        self.family = QComboBox()
        self.family.addItems(PREFERRED)
        if str(s.advent_family) in PREFERRED:
            self.family.setCurrentText(str(s.advent_family))
        self.family.setToolTip(tr("The font of the numbers"))
        self.bold = QCheckBox(tr("Bold"))
        self.bold.setToolTip(tr("The numbers in a bold font"))
        self.bold.setChecked(bool(s.advent_bold))
        self.preview = AdventPreview()
        # no colour up front: a line that starts in the invalid colour kept it on screen after
        # refresh cleared its style sheet - refresh sets the colour when it needs it
        self.info = QLabel()
        seed_row = QHBoxLayout()
        seed_row.addWidget(self.seed)
        seed_row.addWidget(self.new_order)
        seed_row.addStretch(1)

        for widget in (self.width, self.height, self.border, self.gap, self.thickness):
            widget.valueChanged.connect(self.refresh)
        self.spacers.valueChanged.connect(self.refresh)
        self.shape.currentIndexChanged.connect(self.refresh)
        self.seed.valueChanged.connect(self.refresh)
        for check in (self.shuffle, self.bold):
            check.toggled.connect(self.refresh)
        self.family.currentTextChanged.connect(self.refresh)

        lay.addRow(tr("Shape"), self.shape)
        lay.addRow(tr("Width"), self.width)
        lay.addRow(tr("Height"), self.height)
        lay.addRow(tr("Border"), self.border)
        lay.addRow(tr("Gap between the doors"), self.gap)
        lay.addRow(tr("Sheet thickness"), self.thickness)
        lay.addRow(tr("Spacers"), self.spacers)
        lay.addRow("", self.shuffle)
        lay.addRow(tr("Seed"), seed_row)
        lay.addRow(tr("Font"), self.family)
        lay.addRow("", self.bold)
        lay.addRow(tr("Preview"), self.preview)
        lay.addRow(self.info)
        self.bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.bb.accepted.connect(self.accept)
        self.bb.rejected.connect(self.reject)
        lay.addRow(self.bb)
        self.refresh()

    def _new_order(self):
        """Another order of the days: a new seed, and the preview with it."""
        self.seed.setValue(random.randint(self.seed.minimum(), self.seed.maximum()))

    def options(self) -> dict:
        return {"shape": str(self.shape.currentData()), "w": round(self.width.value(), 3),
                "h": round(self.height.value(), 3), "border": round(self.border.value(), 3),
                "gap": round(self.gap.value(), 3), "t": round(self.thickness.value(), 3),
                "spacers": int(self.spacers.value()), "shuffle": bool(self.shuffle.isChecked()),
                "seed": int(self.seed.value()), "family": self.family.currentText(),
                "bold": bool(self.bold.isChecked())}

    def letters(self):
        """The `letters` callable of the font and the weight chosen here."""
        return advent.font_letters(family=self.family.currentText(),
                                   bold=self.bold.isChecked())

    def refresh(self, *_):
        """The preview and the line under the fields: how many doors and plates, or why there
        are none."""
        o = self.options()
        try:
            made = advent.advent(shape=o["shape"], w=o["w"], h=o["h"], border=o["border"],
                                 gap=o["gap"], t=o["t"], spacers=o["spacers"], seed=o["seed"],
                                 shuffle=o["shuffle"], letters=self.letters())
        except ValueError as e:                 # the doors do not fit: say so
            self.preview.set_calendar(None)
            self.info.setStyleSheet(f"color: {theme.color('invalid')};")
            self.info.setText(str(e))
            self.bb.button(QDialogButtonBox.Ok).setEnabled(False)
            return
        self.preview.set_calendar(made)
        self.info.setStyleSheet("")
        loc = QLocale()                         # 300,0 in Dutch, like the spin boxes
        w, h = made["size"]
        self.info.setText(tr("24 doors of {w} x {h} mm, {n} plates").format(
            w=loc.toString(float(w), "f", 0), h=loc.toString(float(h), "f", 0),
            n=len(made["plates"])))
        self.bb.button(QDialogButtonBox.Ok).setEnabled(True)


class GameBoardPreview(QWidget):
    """The game board as it will be cut, for the "Game Board…" dialog.

    The same small painter as the clock face preview with one colour more: the board
    fitted in the box, the fills of the dark squares and the pieces in dark grey, the
    lines in blue and the cut in red, as they stand on their layers.
    """

    MARGIN = 10

    def __init__(self, parent=None):
        super().__init__(parent)
        self.made = None
        self.setMinimumSize(240, 220)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_board(self, made):
        """What to draw: the loops of `game_board.board`, or None."""
        self.made = None if made is None else dict(made)
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#ffffff"))
        box = self.rect().adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        p.setPen(QPen(QColor("#c8c8c8")))
        p.drawRect(box)
        made = self.made or {}
        loops = [q for kind in ("cut", "engrave_fill", "engrave_line") for q in made.get(kind, [])]
        if not loops or box.width() <= 0 or box.height() <= 0:
            p.setPen(QColor("#808080"))
            p.drawText(box, Qt.AlignCenter, tr("no cut lines"))
            return
        pts = np.vstack([np.asarray(q, dtype=float) for q in loops])
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        w = max(float(hi[0] - lo[0]), 1e-6)
        h = max(float(hi[1] - lo[1]), 1e-6)
        scale = min(box.width() / w, box.height() / h)
        ox = box.x() + 0.5 * (box.width() - w * scale)
        oy = box.bottom() - 0.5 * (box.height() - h * scale)

        def point(xy):
            return QPointF(ox + (float(xy[0]) - float(lo[0])) * scale,
                           oy - (float(xy[1]) - float(lo[1])) * scale)

        for kind, colour in (("engrave_fill", "#5a5a5a"), ("engrave_line", "#2f6fd6"),
                             ("cut", "#d23b3b")):
            for q in made.get(kind, []):
                q = np.asarray(q, dtype=float)
                if len(q) < 2:
                    continue
                path = QPainterPath(point(q[0]))
                for xy in q[1:]:
                    path.lineTo(point(xy))
                path.closeSubpath()
                p.setPen(QPen(QColor(colour)))
                if kind == "engrave_fill":
                    p.setBrush(QColor(colour))
                else:
                    p.setBrush(Qt.NoBrush)
                p.drawPath(path)


class GameBoardDialog(QDialog):
    """The "Game Board…" dialog: a chess, draughts or backgammon board for the laser.

    The board of the game you choose - the squares of a chess or a draughts board, the
    field, the bar and the points of a backgammon one - with its border, its rounded
    corners, the coordinates of a chess board and, if you like, the pieces of both sides
    to cut from the same sheet. The dialog draws a small preview on every change, says
    how big the board is or why it cannot be made, and remembers the last settings.
    """

    GAMES = ((tr("Chess"), "chess"), (tr("Draughts"), "draughts"),
             (tr("Backgammon"), "backgammon"))

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Game Board"))
        lay = QFormLayout(self)

        def millimetres(lo, hi, value, step=1.0):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.game = QComboBox()
        for label, key in self.GAMES:
            self.game.addItem(label, key)
        self.game.setCurrentIndex(max(0, self.game.findData(str(s.board_kind))))
        self.game.setToolTip(tr("The game the board is for"))
        self.square = millimetres(game_board.SQUARE_MIN, game_board.SQUARE_MAX, s.board_square)
        self.square.setToolTip(tr("The side of one square of a chess or a draughts board"))
        self.width = millimetres(50.0, 2000.0, s.board_width)
        self.width.setToolTip(tr("The width of the whole board"))
        self.height = millimetres(50.0, 2000.0, s.board_height)
        self.height.setToolTip(tr("The height of the whole board"))
        self.bar = millimetres(0.0, 200.0, s.board_bar)
        self.bar.setToolTip(tr("The width of the bar in the middle of a backgammon board"))
        self.border = millimetres(0.0, 200.0, s.board_border)
        self.border.setToolTip(tr("The plain border around the playing area"))
        self.radius = millimetres(0.0, 50.0, s.board_radius)
        self.radius.setToolTip(tr("The radius of the rounded corners of the board"))
        self.coords = QCheckBox(tr("Coordinates"))
        self.coords.setToolTip(tr("The letters a to h and the numbers 1 to 8 in the border"))
        self.coords.setChecked(bool(s.board_coords))
        self.pieces = QCheckBox(tr("Also cut the pieces"))
        self.pieces.setToolTip(tr("The discs of both sides, beside the board"))
        self.pieces.setChecked(bool(s.board_pieces))
        self.diameter = millimetres(0.0, 200.0, s.board_diameter)
        self.diameter.setSpecialValueText(tr("Automatic"))
        self.diameter.setToolTip(tr("The diameter of a piece; Automatic takes the usual one"))
        self.preview = GameBoardPreview()
        self.info = QLabel()

        for widget in (self.square, self.width, self.height, self.bar, self.border, self.radius,
                       self.diameter):
            widget.valueChanged.connect(self.refresh)
        self.game.currentIndexChanged.connect(self.refresh)
        for check in (self.coords, self.pieces):
            check.toggled.connect(self.refresh)

        lay.addRow(tr("Game"), self.game)
        lay.addRow(tr("Square size"), self.square)
        lay.addRow(tr("Width"), self.width)
        lay.addRow(tr("Height"), self.height)
        lay.addRow(tr("Middle bar"), self.bar)
        lay.addRow(tr("Border"), self.border)
        lay.addRow(tr("Corner radius"), self.radius)
        lay.addRow("", self.coords)
        lay.addRow("", self.pieces)
        lay.addRow(tr("Piece diameter"), self.diameter)
        lay.addRow(tr("Preview"), self.preview)
        lay.addRow(self.info)
        self.bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.bb.accepted.connect(self.accept)
        self.bb.rejected.connect(self.reject)
        lay.addRow(self.bb)
        self.refresh()

    def _kind(self) -> str:
        return str(self.game.currentData())

    def options(self) -> dict:
        return {"kind": self._kind(), "square": round(self.square.value(), 3),
                "width": round(self.width.value(), 3), "height": round(self.height.value(), 3),
                "bar": round(self.bar.value(), 3), "border": round(self.border.value(), 3),
                "radius": round(self.radius.value(), 3), "coords": bool(self.coords.isChecked()),
                "pieces": bool(self.pieces.isChecked()),
                "diameter": round(self.diameter.value(), 3)}

    def refresh(self, *_):
        """The preview and the line under the dials: the size of the board, or why not."""
        kind = self._kind()
        for widget, on in ((self.square, kind != "backgammon"), (self.coords, kind == "chess"),
                           (self.width, kind == "backgammon"),
                           (self.height, kind == "backgammon"),
                           (self.bar, kind == "backgammon"),
                           (self.diameter, self.pieces.isChecked())):
            widget.setEnabled(on)
        o = self.options()
        try:
            made = game_board.board(
                o["kind"], square=o["square"], width=o["width"], height=o["height"],
                bar=o["bar"], border=o["border"], radius=o["radius"], coords=o["coords"],
                pieces=o["pieces"], diameter=o["diameter"])
        except ValueError as e:                 # a board that cannot be made: say so
            self.preview.set_board(None)
            self.info.setStyleSheet(f"color: {theme.color('invalid')};")
            self.info.setText(str(e))
            self.bb.button(QDialogButtonBox.Ok).setEnabled(False)
            return
        self.preview.set_board(made)
        self.info.setStyleSheet("")
        w, h = made["size"]
        line = tr("{w} x {h} mm").format(w=f"{w:g}", h=f"{h:g}")
        if o["pieces"]:
            n = len(made["cut"]) - 1              # the outline is the first cut loop
            line += " " + trn("{n} piece", "{n} pieces", n).format(n=n)
        self.info.setText(line)
        self.bb.button(QDialogButtonBox.Ok).setEnabled(True)


class ChessPiecesPreview(QWidget):
    """The chess pieces as they come out, for the "Chess Pieces…" dialog.

    The set standing in an isometric view - every piece its two halves crossed at right
    angles, in its place in the set - and beside it the halves as they are cut from the
    sheet, the way they go on the worksheet, with the band of the dark side across the
    foot of every one of them.
    """

    MARGIN = 10
    GAP = 14.0
    #: the view looks along the diagonal of a cube, so the three axes of the model come out
    #: 120 degrees apart on the screen and none of them is foreshortened more than another
    COS30 = 0.8660254037844386
    SIN30 = 0.5

    def __init__(self, parent=None):
        super().__init__(parent)
        self.made = None
        self.setMinimumSize(300, 200)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_view(self, made):
        """What to draw: the result of `chess_pieces.chess_pieces`, or None when there is
        none."""
        self.made = made
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#ffffff"))
        box = self.rect().adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        p.setPen(QPen(QColor("#c8c8c8")))
        p.drawRect(box)
        if not self.made or box.width() <= 0 or box.height() <= 0:
            p.setPen(QColor("#808080"))
            p.drawText(box, Qt.AlignCenter, tr("no pieces"))
            return
        left = QRectF(box.x(), box.y(), 0.5 * (box.width() - self.GAP), box.height())
        right = QRectF(left.right() + self.GAP, box.y(),
                       box.width() - left.width() - self.GAP, box.height())
        self._solid(p, left)
        self._flat(p, right)

    def _iso(self, q):
        """The points of one half on the screen, and how far away it is. The view looks
        along the diagonal of a cube at the front right of the set, so the front, the
        right side and the top are the faces that show."""
        x, y, z = q[:, 0], q[:, 1], q[:, 2]
        return np.column_stack([(x + y) * self.COS30, (x - y) * self.SIN30 - z, x - y + z])

    def _solid(self, p, box):
        """The set in the isometric view, the halves farthest away first."""
        polys = [self._iso(np.asarray(part.placed(), dtype=float))
                 for part in self.made["panels"]]
        arr = np.vstack([q[:, :2] for q in polys])
        lo, hi = arr.min(axis=0), arr.max(axis=0)
        span = np.maximum(hi - lo, 1e-6)
        scale = min(box.width() / float(span[0]), box.height() / float(span[1]))
        ox = box.x() + 0.5 * (box.width() - float(span[0]) * scale) - float(lo[0]) * scale
        oy = box.y() + 0.5 * (box.height() - float(span[1]) * scale) - float(lo[1]) * scale
        p.setPen(QPen(QColor("#6b4a22"), 0.8))
        p.setBrush(QBrush(QColor("#dcb98a")))
        for i in sorted(range(len(polys)), key=lambda k: float(polys[k][:, 2].mean())):
            p.drawPolygon(QPolygonF([QPointF(ox + float(a) * scale, oy + float(b) * scale)
                                     for a, b in polys[i][:, :2]]))

    def _flat(self, p, box):
        """The halves as they are cut from the sheet, laid out in rows, with the band of
        the dark side across the foot of every one of them."""
        loops = [np.asarray(loop, dtype=float) for loop in self.made["cut"]]
        bands = [np.asarray(loop, dtype=float) for loop in self.made["engrave"]]
        if not loops:
            return
        arr = np.vstack(loops + bands)
        lo, hi = arr.min(axis=0), arr.max(axis=0)
        scale = min(box.width() / max(float(hi[0] - lo[0]), 1e-6),
                    box.height() / max(float(hi[1] - lo[1]), 1e-6))
        ox = box.x() + 0.5 * (box.width() - (float(hi[0] - lo[0])) * scale) - float(lo[0]) * scale
        oy = box.y() + 0.5 * (box.height() - (float(hi[1] - lo[1])) * scale) + float(hi[1]) * scale

        def point(q):
            return QPointF(ox + float(q[0]) * scale, oy - float(q[1]) * scale)

        p.setPen(QPen(QColor("#6b4a22"), 0.8))
        p.setBrush(QBrush(QColor("#dcb98a")))
        for loop in loops:
            path = QPainterPath()
            path.addPolygon(QPolygonF([point(q) for q in loop]))
            p.drawPath(path)
        p.setPen(QPen(QColor("#6b4a22"), 0.4))
        p.setBrush(QBrush(QColor("#8a6234")))
        for loop in bands:
            path = QPainterPath()
            path.addPolygon(QPolygonF([point(q) for q in loop]))
            p.drawPath(path)


class ChessPiecesDialog(QDialog):
    """The "Chess Pieces…" dialog: a set of standing chess pieces for the laser.

    A set for the board of your choice - the square of the board, the sheet it is cut from
    and the room on the slots - with both colours or one, the band of the dark side and
    the kinds of piece you want. The dialog draws a small preview on every change, says
    how big the set is or why it cannot be made, and remembers the last settings.
    """

    COLOURS = ((tr("Both colours"), "both"), (tr("One colour"), "one"))

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Chess Pieces"))
        lay = QFormLayout(self)

        def millimetres(lo, hi, value, step=1.0):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.square = millimetres(game_board.SQUARE_MIN, game_board.SQUARE_MAX,
                                  s.chesspieces_square)
        self.square.setToolTip(tr("The side of one square of the board the pieces stand on"))
        self.t = millimetres(chess_pieces.T_MIN, chess_pieces.T_MAX, s.chesspieces_t)
        self.t.setToolTip(tr("The thickness of the sheet the pieces are cut from"))
        self.fit = millimetres(chess_pieces.FIT_MIN, chess_pieces.FIT_MAX, s.chesspieces_fit,
                               0.05)
        self.fit.setToolTip(tr("The room the other half of a piece has extra on a slot"))
        self.colours = QComboBox()
        for label, key in self.COLOURS:
            self.colours.addItem(label, key)
        self.colours.setCurrentIndex(max(0, self.colours.findData(str(s.chesspieces_colours))))
        self.colours.setToolTip(tr("The colours of the set: both sides of a game, or a single set"))
        self.marks = QCheckBox(tr("Mark the dark side"))
        self.marks.setToolTip(tr("A band across the foot of every piece of the dark side"))
        self.marks.setChecked(bool(s.chesspieces_marks))
        grid = QGridLayout()
        grid.setSpacing(2)
        self.checks = {}
        for i, kind in enumerate(chess_pieces.KINDS):
            check = QCheckBox(chess_pieces.PIECE_LABELS[kind])
            check.setChecked(kind in (s.chesspieces_kinds or []))
            check.toggled.connect(self.refresh)
            self.checks[kind] = check
            grid.addWidget(check, i // 3, i % 3)
        self.pieces = QWidget()
        self.pieces.setLayout(grid)
        self.pieces.setToolTip(tr("The kinds of piece the set is cut from"))
        self.preview = ChessPiecesPreview()
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setToolTip(tr("How many pieces come out and how big the set is"))

        for widget in (self.square, self.t, self.fit):
            widget.valueChanged.connect(self.refresh)
        self.colours.currentIndexChanged.connect(self.refresh)
        self.marks.toggled.connect(self.refresh)

        lay.addRow(tr("Square size"), self.square)
        lay.addRow(tr("Sheet"), self.t)
        lay.addRow(tr("Room on a slot"), self.fit)
        lay.addRow(tr("Colours"), self.colours)
        lay.addRow("", self.marks)
        lay.addRow(tr("Pieces"), self.pieces)
        lay.addRow(tr("Preview"), self.preview)
        lay.addRow("", self.info)
        self.bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.bb.accepted.connect(self.accept)
        self.bb.rejected.connect(self.reject)
        lay.addRow(self.bb)
        self.refresh()

    def options(self) -> dict:
        return {"square": round(self.square.value(), 3), "t": round(self.t.value(), 3),
                "fit": round(self.fit.value(), 3), "colours": str(self.colours.currentData()),
                "marks": bool(self.marks.isChecked()),
                "kinds": [kind for kind, check in self.checks.items() if check.isChecked()]}

    def refresh(self, *_):
        """The preview and the line under the dials: the size of the set, or why not."""
        o = self.options()
        for widget, on in ((self.marks, o["colours"] == "both"),):
            widget.setEnabled(on)
        try:
            made = chess_pieces.chess_pieces(square=o["square"], t=o["t"], fit=o["fit"],
                                             colours=o["colours"], marks=o["marks"],
                                             kinds=o["kinds"])
        except ValueError as e:                 # a set that cannot be made: say so
            self.preview.set_view(None)
            self.info.setStyleSheet(f"color: {theme.color('invalid')};")
            self.info.setText(str(e))
            self.bb.button(QDialogButtonBox.Ok).setEnabled(False)
            return
        self.preview.set_view(made)
        self.info.setStyleSheet("")
        w, _d, h = made["size"]
        self.info.setText(tr("{w} x {h} mm").format(w=f"{w:g}", h=f"{h:g}") + " "
                          + trn("{n} piece", "{n} pieces", made["count"]).format(
                              n=made["count"]))
        self.bb.button(QDialogButtonBox.Ok).setEnabled(True)


class KumikoPreview(QWidget):
    """A kumiko panel as it comes out of the sheet, for the "Kumiko Pattern…" dialog.

    The panel of laths in its frame, in the light brown of plywood, with the openings cut
    out of it in white; when the lines are only engraved the panel stays in one piece and
    the centre lines of the laths are drawn on it.
    """

    MARGIN = 10

    def __init__(self, parent=None):
        super().__init__(parent)
        self.made = None
        self.setMinimumSize(240, 240)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_panel(self, made):
        """What to draw: the panel of `kumiko.panel`, or None when there is no panel yet."""
        self.made = None if made is None else made
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#ffffff"))
        box = self.rect().adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        p.setPen(QPen(QColor("#c8c8c8")))
        p.drawRect(box)
        if self.made is None or box.width() <= 0 or box.height() <= 0:
            p.setPen(QColor("#808080"))
            p.drawText(box, Qt.AlignCenter, tr("no panel"))
            return
        w, h = (float(self.made["size"][0]), float(self.made["size"][1]))
        scale = min(box.width() / max(w, 1e-6), box.height() / max(h, 1e-6))
        ox = box.x() + 0.5 * (box.width() - w * scale)
        oy = box.bottom() - 0.5 * (box.height() - h * scale)

        def point(xy):
            return QPointF(ox + float(xy[0]) * scale, oy - float(xy[1]) * scale)

        def poly(loop):
            return QPolygonF([point(xy) for xy in np.asarray(loop, dtype=float)])

        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(QColor("#dcb98a")))               # the material of the panel
        p.drawPolygon(poly(self.made["cut"][0]))
        if self.made["openings"]:
            p.setBrush(QBrush(QColor("#ffffff")))           # the openings cut out of it
            for loop in self.made["cut"][1:]:
                p.drawPolygon(poly(loop))
        if self.made["engrave"]:
            pen = QPen(QColor("#6b4a22"))
            pen.setWidthF(1.0)
            p.setPen(pen)
            for seg in self.made["engrave"]:
                seg = np.asarray(seg, dtype=float)
                line = QPainterPath(point(seg[0]))
                line.lineTo(point(seg[1]))
                p.drawPath(line)


class KumikoDialog(QDialog):
    """The "Kumiko Pattern…" dialog: a Japanese lattice panel, cut from one sheet.

    Kumiko is the craft of fitting laths of wood together without glue: a panel of asanoha
    (hemp leaf), goma (sesame) or kikko (tortoise shell) laths in a frame, with the
    openings between the laths cut out, so the panel comes out of one sheet in one piece.
    The dialog draws the panel as it will come out on every change, says how many openings
    that is, and remembers the last settings.
    """

    PATTERNS = ((tr("Asanoha (hemp leaf)"), "asanoha"), (tr("Goma (sesame)"), "goma"),
                (tr("Kikko (tortoise shell)"), "kikko"), (tr("Triangles"), "grid"))

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Kumiko Pattern"))
        lay = QFormLayout(self)

        def millimetres(lo, hi, value, step=1.0):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.pattern = QComboBox()
        for label, key in self.PATTERNS:
            self.pattern.addItem(label, key)
        self.pattern.setCurrentIndex(max(0, self.pattern.findData(str(s.kumiko_kind))))
        self.pattern.setToolTip(tr("The pattern of the laths"))
        self.width = millimetres(kumiko.PANEL_MIN, kumiko.PANEL_MAX, s.kumiko_w)
        self.width.setToolTip(tr("The width of the panel"))
        self.height = millimetres(kumiko.PANEL_MIN, kumiko.PANEL_MAX, s.kumiko_h)
        self.height.setToolTip(tr("The height of the panel"))
        self.cell = millimetres(kumiko.CELL_MIN, kumiko.CELL_MAX, s.kumiko_cell)
        self.cell.setToolTip(tr("The side of one cell of the pattern"))
        self.lath = millimetres(kumiko.LATH_MIN, kumiko.LATH_MAX, s.kumiko_lath, 0.1)
        self.lath.setToolTip(tr("The width of the laths: the material that stays"))
        self.frame = millimetres(kumiko.FRAME_MIN, kumiko.FRAME_MAX, s.kumiko_frame, 0.5)
        self.frame.setToolTip(tr("The width of the frame the lattice hangs in"))
        row = QHBoxLayout()
        self.cut = QRadioButton(tr("Cut the openings"))
        self.cut.setToolTip(tr("Cut the openings between the laths out of the sheet"))
        self.engrave = QRadioButton(tr("Engrave the lines"))
        self.engrave.setToolTip(tr("Leave the panel in one piece and engrave the centre lines "
                                   "of the laths"))
        self.engrave.setChecked(bool(s.kumiko_engrave))
        self.cut.setChecked(not self.engrave.isChecked())
        row.addWidget(self.cut)
        row.addWidget(self.engrave)
        self.preview = KumikoPreview()
        self.info = QLabel()
        self.info.setToolTip(tr("How many openings the panel has, and how big it is"))

        for widget in (self.width, self.height, self.cell, self.lath, self.frame):
            widget.valueChanged.connect(self.refresh)
        self.pattern.currentIndexChanged.connect(self.refresh)
        self.cut.toggled.connect(self.refresh)

        lay.addRow(tr("Pattern"), self.pattern)
        lay.addRow(tr("Width"), self.width)
        lay.addRow(tr("Height"), self.height)
        lay.addRow(tr("Cell size"), self.cell)
        lay.addRow(tr("Lath width"), self.lath)
        lay.addRow(tr("Frame width"), self.frame)
        lay.addRow(tr("Work"), row)
        lay.addRow(tr("Preview"), self.preview)
        lay.addRow(self.info)
        self.bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.bb.accepted.connect(self.accept)
        self.bb.rejected.connect(self.reject)
        lay.addRow(self.bb)
        self.refresh()

    def options(self) -> dict:
        return {"kind": str(self.pattern.currentData()),
                "w": round(self.width.value(), 3), "h": round(self.height.value(), 3),
                "cell": round(self.cell.value(), 3), "lath": round(self.lath.value(), 3),
                "frame": round(self.frame.value(), 3),
                "mode": "engrave" if self.engrave.isChecked() else "cut"}

    def refresh(self, *_):
        """The preview and the line under it: what the panel comes to, or why there is none."""
        o = self.options()
        try:
            made = kumiko.pattern(o["kind"], o["w"], o["h"], o["cell"], lath=o["lath"],
                                  frame=o["frame"], mode=o["mode"])
        except ValueError as e:                 # a cell or a frame that leaves no panel: say so
            self.preview.set_panel(None)
            self.info.setStyleSheet(f"color: {theme.color('invalid')};")
            self.info.setText(str(e))
            self.bb.button(QDialogButtonBox.Ok).setEnabled(False)
            return
        self.preview.set_panel(made)
        self.info.setStyleSheet("")
        self.bb.button(QDialogButtonBox.Ok).setEnabled(True)
        w, h = made["size"]
        n = int(made["openings"])
        if n:
            self.info.setText(trn("{n} opening to cut, {w} x {h} mm",
                                  "{n} openings to cut, {w} x {h} mm", n)
                              .format(n=n, w=f"{w:g}", h=f"{h:g}"))
        else:
            self.info.setText(tr("{w} x {h} mm").format(w=f"{w:g}", h=f"{h:g}"))


class CelticKnotPreview(QWidget):
    """A Celtic knot as it comes out of the sheet, for the "Celtic Knot…" dialog.

    The plait in the light brown of plywood: in cut mode the band of the knot and the frame
    with the openings between the cords cut out of them in white, in engrave mode the sheet
    left in one piece with the outlines of the bands drawn on it.
    """

    MARGIN = 10

    def __init__(self, parent=None):
        super().__init__(parent)
        self.made = None
        self.setMinimumSize(240, 240)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_knot(self, made):
        """What to draw: the job of `celtic.knot_job`, or None when there is no knot yet."""
        self.made = None if made is None else made
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#ffffff"))
        box = self.rect().adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        p.setPen(QPen(QColor("#c8c8c8")))
        p.drawRect(box)
        if self.made is None or box.width() <= 0 or box.height() <= 0:
            p.setPen(QColor("#808080"))
            p.drawText(box, Qt.AlignCenter, tr("no knot"))
            return
        w, h = (float(self.made["size"][0]), float(self.made["size"][1]))
        scale = min(box.width() / max(w, 1e-6), box.height() / max(h, 1e-6))
        ox = box.x() + 0.5 * (box.width() - w * scale)
        oy = box.bottom() - 0.5 * (box.height() - h * scale)

        def point(xy):
            return QPointF(ox + float(xy[0]) * scale, oy - float(xy[1]) * scale)

        def poly(loop):
            return QPolygonF([point(xy) for xy in np.asarray(loop, dtype=float)])

        cut = self.made["cut"]
        if cut:
            p.setPen(Qt.NoPen)
            p.setBrush(QBrush(QColor("#dcb98a")))               # the material of the sheet
            p.drawPolygon(poly(cut[0]))
            p.setBrush(QBrush(QColor("#ffffff")))               # the openings cut out of it
            for loop in cut[1:]:
                p.drawPolygon(poly(loop))
        if self.made["engrave"]:
            pen = QPen(QColor("#6b4a22"))                       # the bands engraved on it
            pen.setWidthF(1.0)
            p.setPen(pen)
            p.setBrush(Qt.NoBrush)
            for band in self.made["engrave"]:
                for loop in band:
                    p.drawPolygon(poly(loop))


class CelticKnotDialog(QDialog):
    """The "Celtic Knot…" dialog: a plaited knot panel, border or ring, cut or engraved.

    Celtic knotwork is a plait of cords that pass over and under each other. The dialog draws
    a panel or a border on a grid of cells, or a round knot, as it will come out on every
    change - the background cut away so the knot stays in one piece, or only the bands
    engraved - says how many cords and crossings that is, and remembers the last settings.
    """

    SHAPES = ((tr("Panel or border"), "rect"), (tr("Ring"), "ring"))
    KINDS = ((tr("Plait"), "plait"), (tr("Border"), "border"), (tr("Panel"), "panel"))

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Celtic Knot"))
        self._busy = False
        lay = QFormLayout(self)

        def millimetres(lo, hi, value, step=1.0):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.shape = QComboBox()
        for label, key in self.SHAPES:
            self.shape.addItem(label, key)
        self.shape.setCurrentIndex(max(0, self.shape.findData(str(s.celtic_shape))))
        self.shape.setToolTip(tr("A knot panel or border on a grid, or a round knot"))
        self.kind = QComboBox()
        for label, key in self.KINDS:
            self.kind.addItem(label, key)
        self.kind.setCurrentIndex(max(0, self.kind.findData(str(s.celtic_kind))))
        self.kind.setToolTip(tr("The kind of plait: a plain plait, a plait in a border, or a panel"))
        self.width = millimetres(celtic.KNOT_MIN, celtic.KNOT_MAX, s.celtic_w)
        self.width.setToolTip(tr("The width of the knot"))
        self.height = millimetres(celtic.KNOT_MIN, celtic.KNOT_MAX, s.celtic_h)
        self.height.setToolTip(tr("The height of the knot"))
        self.diameter = millimetres(celtic.KNOT_MIN, celtic.KNOT_MAX, s.celtic_w)
        self.diameter.setToolTip(tr("The outer diameter of the ring knot"))
        self.cols = QSpinBox()
        self.cols.setRange(celtic.COLS_MIN, celtic.COLS_MAX)
        self.cols.setValue(int(s.celtic_cols))
        self.cols.setToolTip(tr("The cells across the knot; more cells is a finer plait"))
        self.rows = QSpinBox()
        self.rows.setRange(celtic.COLS_MIN, celtic.COLS_MAX)
        self.rows.setValue(int(s.celtic_rows))
        self.rows.setToolTip(tr("The cells down the knot; more cells is a finer plait"))
        self.crossings = QSpinBox()
        self.crossings.setRange(celtic.RING_MIN, celtic.RING_MAX)
        self.crossings.setSingleStep(2)
        self.crossings.setValue(int(s.celtic_crossings))
        self.crossings.setToolTip(tr("The crossings of the ring knot; an even number"))
        self.band = millimetres(celtic.BAND_MIN, 0.6 * celtic.CELL_MAX,
                                max(celtic.BAND_MIN, min(0.6 * celtic.CELL_MAX,
                                                         float(s.celtic_band) or
                                                         celtic.BAND_FRACTION * min(
                                                             s.celtic_w / s.celtic_cols,
                                                             s.celtic_h / s.celtic_rows))),
                                0.1)
        self.band.setToolTip(tr("The width of the cords: the material that stays"))
        self.frame = millimetres(celtic.FRAME_MIN, celtic.FRAME_MAX, s.celtic_frame, 0.5)
        self.frame.setToolTip(tr("The width of the frame the knot hangs in when it is cut"))
        row = QHBoxLayout()
        self.cut = QRadioButton(tr("Cut out the background"))
        self.cut.setToolTip(tr("Cut the background away so the knot stays in one piece in its "
                               "frame"))
        self.engrave = QRadioButton(tr("Engrave the bands"))
        self.engrave.setToolTip(tr("Leave the sheet in one piece and engrave the outlines of "
                                   "the bands"))
        self.engrave.setChecked(not bool(s.celtic_cut))
        self.cut.setChecked(bool(s.celtic_cut))
        row.addWidget(self.cut)
        row.addWidget(self.engrave)
        self.slots = QCheckBox(tr("Engrave the crossings"))
        self.slots.setToolTip(tr("When the background is cut, engrave a short line at every "
                                 "crossing where the cord goes under as well, so the plait "
                                 "still shows"))
        self.slots.setChecked(bool(s.celtic_slots))
        self.preview = CelticKnotPreview()
        self.info = QLabel()
        self.info.setToolTip(tr("How many cords and crossings the knot has, and how big it is"))

        for widget in (self.width, self.height, self.diameter, self.cols, self.rows,
                       self.crossings, self.band, self.frame):
            widget.valueChanged.connect(self.refresh)
        self.shape.currentIndexChanged.connect(self._shape_changed)
        self.kind.currentIndexChanged.connect(self.refresh)
        self.cut.toggled.connect(self.refresh)
        self.slots.toggled.connect(self.refresh)

        lay.addRow(tr("Shape"), self.shape)
        lay.addRow(tr("Plait"), self.kind)
        lay.addRow(tr("Width"), self.width)
        lay.addRow(tr("Height"), self.height)
        lay.addRow(tr("Diameter"), self.diameter)
        lay.addRow(tr("Cells across"), self.cols)
        lay.addRow(tr("Cells down"), self.rows)
        lay.addRow(tr("Crossings"), self.crossings)
        lay.addRow(tr("Band width"), self.band)
        lay.addRow(tr("Frame width"), self.frame)
        lay.addRow(tr("Work"), row)
        lay.addRow(self.slots)
        lay.addRow(tr("Preview"), self.preview)
        lay.addRow(self.info)
        self.bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.bb.accepted.connect(self.accept)
        self.bb.rejected.connect(self.reject)
        lay.addRow(self.bb)
        self._shape_changed()
        self.refresh()

    def _kind(self) -> str:
        return str(self.kind.currentData())

    def _shape_changed(self, *_):
        """Which fields the shape uses: the grid for a panel or border, the crossings for a ring."""
        ring = self.shape.currentData() == "ring"
        for widget in (self.kind, self.width, self.height, self.cols, self.rows, self.frame,
                       self.slots):
            widget.setEnabled(not ring)
        self.diameter.setEnabled(ring)
        self.crossings.setEnabled(ring)
        self.refresh()

    def options(self) -> dict:
        return {"shape": str(self.shape.currentData()), "kind": self._kind(),
                "w": round(self.width.value(), 3), "h": round(self.height.value(), 3),
                "d": round(self.diameter.value(), 3),
                "cols": int(self.cols.value()), "rows": int(self.rows.value()),
                "crossings": int(self.crossings.value()),
                "band": round(self.band.value(), 3), "frame": round(self.frame.value(), 3),
                "mode": "engrave" if self.engrave.isChecked() else "cut",
                "slots": bool(self.slots.isChecked())}

    def _cell(self, o) -> float:
        """The size of one cell the band is measured against: the grid cell or the ring's.
        When the knot is cut the lattice lies inside the frame, so the frame comes off the
        sheet before the cell is measured."""
        if o["shape"] == "ring":
            return 0.5 * (0.5 * o["d"] - 0.25 * o["d"])
        w, h = float(o["w"]), float(o["h"])
        if o["mode"] == "cut":
            w, h = w - 2.0 * float(o["frame"]), h - 2.0 * float(o["frame"])
        return min(w / max(o["cols"], 1), h / max(o["rows"], 1))

    def refresh(self, *_):
        """The preview and the line under it: what the knot comes to, or why there is none."""
        if self._busy:
            return
        self._busy = True
        try:
            o = self.options()
            cell = self._cell(o)
            hi = max(celtic.BAND_MIN, celtic.BAND_MAX_FRACTION * cell)
            self.band.setRange(celtic.BAND_MIN, hi)
            self.band.setValue(max(celtic.BAND_MIN, min(hi, self.band.value())))
            try:
                if o["shape"] == "ring":
                    made = celtic.knot_job("ring", o["d"], o["crossings"], mode=o["mode"],
                                           band=o["band"], frame=o["frame"], slots=o["slots"])
                else:
                    made = celtic.knot_job("rect", (o["w"], o["h"]), (o["cols"], o["rows"]),
                                           kind=o["kind"], mode=o["mode"], band=o["band"],
                                           frame=o["frame"], slots=o["slots"])
            except ValueError as e:             # a knot that cannot be made: say so
                self.preview.set_knot(None)
                self.info.setStyleSheet(f"color: {theme.color('invalid')};")
                self.info.setText(str(e))
                self.bb.button(QDialogButtonBox.Ok).setEnabled(False)
                return
            self.preview.set_knot(made)
            self.info.setStyleSheet("")
            self.bb.button(QDialogButtonBox.Ok).setEnabled(True)
            w, h = made["size"]
            n, c = len(made["cords"]), int(made.get("crossings", 0))
            self.info.setText(tr("{n} cords, {c} crossings, {w} x {h} mm").format(
                n=n, c=c, w=f"{w:g}", h=f"{h:g}"))
        finally:
            self._busy = False


class MazePreview(QWidget):
    """A maze as it comes out of the sheet, for the "Maze…" dialog.

    The walls in the light brown of plywood with the corridors cut out of them in white, or -
    when the lines are only engraved - the wall lines drawn on the sheet; over either the way
    out of the maze in green, the colour of the layer it goes on.
    """

    MARGIN = 10

    def __init__(self, parent=None):
        super().__init__(parent)
        self.made = None
        self.setMinimumSize(240, 240)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_maze(self, made):
        """What to draw: the job of `maze.maze_job`, or None when there is no maze yet."""
        self.made = None if made is None else made
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#ffffff"))
        box = self.rect().adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        p.setPen(QPen(QColor("#c8c8c8")))
        p.drawRect(box)
        if self.made is None or box.width() <= 0 or box.height() <= 0:
            p.setPen(QColor("#808080"))
            p.drawText(box, Qt.AlignCenter, tr("no maze"))
            return
        w, h = (float(self.made["size"][0]), float(self.made["size"][1]))
        scale = min(box.width() / max(w, 1e-6), box.height() / max(h, 1e-6))
        ox = box.x() + 0.5 * (box.width() - w * scale)
        oy = box.bottom() - 0.5 * (box.height() - h * scale)

        def point(xy):
            return QPointF(ox + float(xy[0]) * scale, oy - float(xy[1]) * scale)

        def poly(loop):
            return QPolygonF([point(xy) for xy in np.asarray(loop, dtype=float)])

        def stroke(lines, colour, width):
            """One path over every polyline, so a maze of thousands of walls stays quick."""
            path = QPainterPath()
            for line in lines:
                line = np.asarray(line, dtype=float)
                if len(line) < 2:
                    continue
                path.moveTo(point(line[0]))
                for xy in line[1:]:
                    path.lineTo(point(xy))
            pen = QPen(QColor(colour))
            pen.setWidthF(width)
            p.setPen(pen)
            p.setBrush(Qt.NoBrush)
            p.drawPath(path)

        if self.made["cut"]:
            p.setPen(Qt.NoPen)
            p.setBrush(QBrush(QColor("#dcb98a")))               # the material of the maze
            p.drawPolygon(poly(self.made["cut"][0]))
            p.setBrush(QBrush(QColor("#ffffff")))               # the corridors cut out of it
            for loop in self.made["cut"][1:]:
                p.drawPolygon(poly(loop))
        stroke(self.made["engrave"], "#6b4a22", 1.0)            # the walls that are engraved
        stroke(self.made["solution"], "#00b000", 1.6)           # the way out of the maze


class MazeDialog(QDialog):
    """The "Maze…" dialog: a maze on a grid of cells or on a disc of rings.

    A maze is a perfect maze - one way to any cell and one way out of every dead end - with
    an entrance and an exit. The dialog draws it as it will come out on every change: the
    walls cut as material with the corridors open between them, or engraved as their centre
    lines, and the way out of it over the top in green. It says what the maze comes to and
    refuses a cell that is too fine for its walls or a frame that covers them.
    """

    SHAPES = ((tr("Grid"), "grid"), (tr("Circular"), "theta"))

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Maze"))
        lay = QFormLayout(self)
        self.form = lay

        def millimetres(lo, hi, value, step=1.0):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        def whole(lo, hi, value):
            sp = QSpinBox()
            sp.setRange(lo, hi)
            sp.setValue(int(value))
            return sp

        self.shape = QComboBox()
        for label, key in self.SHAPES:
            self.shape.addItem(label, key)
        self.shape.setCurrentIndex(max(0, self.shape.findData(str(s.maze_kind))))
        self.shape.setToolTip(tr("A maze on a grid of cells, or on a disc of rings"))
        self.width = millimetres(maze.MAZE_MIN, maze.MAZE_MAX, s.maze_w)
        self.width.setToolTip(tr("The width of the maze"))
        self.height = millimetres(maze.MAZE_MIN, maze.MAZE_MAX, s.maze_h)
        self.height.setToolTip(tr("The height of the maze"))
        self.diameter = millimetres(maze.MAZE_MIN, maze.MAZE_MAX, s.maze_d)
        self.diameter.setToolTip(tr("The diameter of the maze"))
        self.cols = whole(maze.CELLS_MIN, maze.CELLS_MAX, s.maze_cols)
        self.cols.setToolTip(tr("The cells across the maze; more cells is a harder maze"))
        self.rows = whole(maze.CELLS_MIN, maze.CELLS_MAX, s.maze_rows)
        self.rows.setToolTip(tr("The cells down the maze; more cells is a harder maze"))
        self.rings = whole(maze.RINGS_MIN, maze.RINGS_MAX, s.maze_rings)
        self.rings.setToolTip(tr("The rings of the disc; more rings is a harder maze"))
        self.sectors = whole(maze.SECTORS_MIN, maze.SECTORS_MAX, s.maze_sectors)
        self.sectors.setToolTip(tr("The cells of the ring around the middle of the disc"))
        self.wall = millimetres(maze.WALL_MIN, maze.WALL_MAX, s.maze_wall, 0.1)
        self.wall.setToolTip(tr("The width of the walls: the material that stays"))
        self.frame = millimetres(maze.FRAME_MIN, maze.FRAME_MAX, s.maze_frame, 0.5)
        self.frame.setToolTip(tr("The width of the frame the maze hangs in when its walls are "
                                 "cut"))
        self.seed = whole(1, 999999, s.maze_seed)
        self.seed.setToolTip(tr("The same seed gives the same maze every time"))
        self.new_seed = QPushButton(tr("New Maze"))
        self.new_seed.setToolTip(tr("Another maze"))
        self.new_seed.clicked.connect(self._new_maze)
        seed_row = QHBoxLayout()
        seed_row.addWidget(self.seed)
        seed_row.addWidget(self.new_seed)
        seed_row.addStretch(1)
        self.braid = QSpinBox()
        self.braid.setRange(0, 100)
        self.braid.setSuffix(" %")
        self.braid.setValue(int(round(100.0 * float(s.maze_braid))))
        self.braid.setToolTip(tr("How many of the dead ends are opened up: 0 % is a maze with "
                                 "one way out of every dead end, 100 % leaves hardly any"))
        row = QHBoxLayout()
        self.cut = QRadioButton(tr("Cut the openings"))
        self.cut.setToolTip(tr("Cut the corridors of the maze out of the sheet, so the walls "
                               "stand in their frame"))
        self.engrave = QRadioButton(tr("Engrave the lines"))
        self.engrave.setToolTip(tr("Leave the sheet in one piece and engrave the walls of the "
                                   "maze"))
        self.engrave.setChecked(bool(s.maze_engrave))
        self.cut.setChecked(not self.engrave.isChecked())
        row.addWidget(self.cut)
        row.addWidget(self.engrave)
        self.solution = QCheckBox(tr("Put the way out on a layer of its own"))
        self.solution.setToolTip(tr("Add the solution of the maze on a layer the laser burns "
                                    "lightly, so it can be left out or seen only in the file"))
        self.solution.setChecked(bool(s.maze_solution))
        self.preview = MazePreview()
        self.info = QLabel()
        self.info.setToolTip(tr("How big the maze is and what is cut or engraved of it"))

        for widget in (self.width, self.height, self.diameter, self.cols, self.rows,
                       self.rings, self.sectors, self.wall, self.frame, self.seed, self.braid):
            widget.valueChanged.connect(self.refresh)
        self.shape.currentIndexChanged.connect(self.refresh)
        self.cut.toggled.connect(self.refresh)
        self.solution.toggled.connect(self.refresh)

        lay.addRow(tr("Shape"), self.shape)
        lay.addRow(tr("Width"), self.width)
        lay.addRow(tr("Height"), self.height)
        lay.addRow(tr("Diameter"), self.diameter)
        lay.addRow(tr("Cells across"), self.cols)
        lay.addRow(tr("Cells down"), self.rows)
        lay.addRow(tr("Rings"), self.rings)
        lay.addRow(tr("Cells in the first ring"), self.sectors)
        lay.addRow(tr("Wall width"), self.wall)
        lay.addRow(tr("Frame width"), self.frame)
        lay.addRow(tr("Seed"), seed_row)
        lay.addRow(tr("Open dead ends"), self.braid)
        lay.addRow(tr("Work"), row)
        lay.addRow(self.solution)
        lay.addRow(tr("Preview"), self.preview)
        lay.addRow(self.info)
        self.bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.bb.accepted.connect(self.accept)
        self.bb.rejected.connect(self.reject)
        lay.addRow(self.bb)
        self.refresh()

    def _new_maze(self):
        """Another maze: a new seed, and the preview with it."""
        self.seed.setValue(random.randint(1, 999999))

    def options(self) -> dict:
        return {"kind": str(self.shape.currentData()),
                "w": round(self.width.value(), 3), "h": round(self.height.value(), 3),
                "d": round(self.diameter.value(), 3),
                "cols": int(self.cols.value()), "rows": int(self.rows.value()),
                "rings": int(self.rings.value()), "sectors": int(self.sectors.value()),
                "wall": round(self.wall.value(), 3), "frame": round(self.frame.value(), 3),
                "seed": int(self.seed.value()),
                "braid": round(self.braid.value() / 100.0, 3),
                "mode": "engrave" if self.engrave.isChecked() else "cut",
                "solution": bool(self.solution.isChecked())}

    def size_and_cells(self, o) -> tuple:
        """The size and the cells of `maze.maze_job` from the settings as they are."""
        if str(o["kind"]) == "grid":
            return (o["w"], o["h"]), (o["cols"], o["rows"])
        return (o["d"],), (o["rings"],)

    def refresh(self, *_):
        """The fields of the shape that is chosen, the preview and the line under it."""
        grid = str(self.shape.currentData()) == "grid"
        # the whole row - label and field - so no label of the other shape is left behind
        for widget in (self.width, self.height, self.cols, self.rows):
            self.form.setRowVisible(widget, grid)
        for widget in (self.diameter, self.rings, self.sectors):
            self.form.setRowVisible(widget, not grid)
        o = self.options()
        size, cells = self.size_and_cells(o)
        try:
            made = maze.maze_job(str(o["kind"]), size, cells, seed=o["seed"], braid=o["braid"],
                                 mode=o["mode"], wall=o["wall"], frame=o["frame"],
                                 sectors=o["sectors"], solution=o["solution"])
        except ValueError as e:                 # cells too fine for their walls: say so
            self.preview.set_maze(None)
            self.info.setStyleSheet(f"color: {theme.color('invalid')};")
            self.info.setText(str(e))
            self.bb.button(QDialogButtonBox.Ok).setEnabled(False)
            return
        self.preview.set_maze(made)
        self.info.setStyleSheet("")
        self.bb.button(QDialogButtonBox.Ok).setEnabled(True)
        w, h = made["size"]
        if made["cut"]:
            n = int(made["openings"])
            self.info.setText(trn("{n} opening to cut, {w} x {h} mm",
                                  "{n} openings to cut, {w} x {h} mm", n)
                              .format(n=n, w=f"{w:g}", h=f"{h:g}"))
        else:
            n = len(made["engrave"])
            self.info.setText(trn("{n} line to engrave, {w} x {h} mm",
                                  "{n} lines to engrave, {w} x {h} mm", n)
                              .format(n=n, w=f"{w:g}", h=f"{h:g}"))


def spiro_pattern(options) -> list:
    """The polylines of the settings of the "Spirograph Pattern…" dialog.

    The dial asks how far the pen stands from the centre of the rolling wheel as a
    percentage of that wheel, which is what stays the same when the teeth change: here
    it becomes the millimetres `spiro.pattern` works with.
    """
    o = dict(options)
    kind = str(o.pop("kind", "hypo"))
    r = int(o.get("r", 1) or 1)
    o["d"] = float(o.pop("pen_pct", 0.0)) / 100.0 * r
    return spiro.pattern(kind, **o)


class SpiroPreview(QWidget):
    """The spirograph pattern as it will be engraved, for the "Spirograph Pattern…" dialog.

    A square box with the lines of the pattern in it, thin and dark: the pattern is
    centred on the origin, so the box is fitted around what is there and the whole
    rosette or the whole stack of guilloché rings stays in it.
    """

    MARGIN = 12
    SIDE = 250

    def __init__(self, parent=None):
        super().__init__(parent)
        self.lines = []
        self.setFixedSize(self.SIDE, self.SIDE)

    def set_pattern(self, lines):
        """What to draw: the closed polylines of `spiro_pattern`, or None."""
        self.lines = [] if lines is None else list(lines)
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#ffffff"))
        box = self.rect().adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        p.setPen(QPen(QColor("#c8c8c8")))
        p.drawRect(box)
        if not self.lines or box.width() <= 0 or box.height() <= 0:
            p.setPen(QColor("#808080"))
            p.drawText(box, Qt.AlignCenter, tr("no lines to engrave"))
            return
        pts = np.vstack([np.asarray(q, dtype=float) for q in self.lines])
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        w = max(float(hi[0] - lo[0]), 1e-6)
        h = max(float(hi[1] - lo[1]), 1e-6)
        scale = min(box.width() / w, box.height() / h)
        ox = box.x() + 0.5 * (box.width() - w * scale)
        oy = box.bottom() - 0.5 * (box.height() - h * scale)
        pen = QPen(QColor("#303030"))
        pen.setWidthF(0.8)
        p.setPen(pen)
        for q in self.lines:
            q = np.asarray(q, dtype=float)
            if len(q) < 2:
                continue
            path = QPainterPath(self._point(q[0], lo, scale, ox, oy))
            for xy in q[1:]:
                path.lineTo(self._point(xy, lo, scale, ox, oy))
            path.closeSubpath()
            p.drawPath(path)

    @staticmethod
    def _point(xy, lo, scale, ox, oy) -> QPointF:
        return QPointF(ox + (float(xy[0]) - float(lo[0])) * scale,
                       oy - (float(xy[1]) - float(lo[1])) * scale)


class SpiroDialog(QDialog):
    """The "Spirograph Pattern…" dialog: a rosette or guilloché rings to engrave.

    A spirograph is a pen in a wheel that rolls inside a ring or around it: the ring and
    the wheel have whole numbers of teeth and the pen stands a distance from the centre
    of the wheel, so every combination of teeth and pen distance is another rosette, and
    a few rosettes turned into each other fill the disc. Guilloché rings are the waves of
    a banknote, each ring a little out of step with the one before it.

    The dialog draws the pattern in a square preview on every change and says how many
    lines and how many metres of line it is - or why it cannot be made, in red - and
    remembers the last settings.
    """

    KINDS = ((tr("Inside a ring (hypotrochoid)"), "hypo"),
             (tr("Around a wheel (epitrochoid)"), "epi"),
             (tr("Guilloché rings"), "guilloche"))

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Spirograph Pattern"))
        lay = QFormLayout(self)

        def teeth(lo, hi, value):
            sp = QSpinBox()
            sp.setRange(lo, hi)
            sp.setValue(int(value))
            return sp

        def millimetres(lo, hi, value, step=1.0):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(2)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.kind = QComboBox()
        for label, key in self.KINDS:
            self.kind.addItem(label, key)
        self.kind.setCurrentIndex(max(0, self.kind.findData(str(s.spiro_kind))))
        self.kind.setToolTip(tr("A rosette inside a ring, a rosette around a wheel, or the "
                                "waves of a guilloché"))
        self.R = teeth(spiro.FIXED_TEETH_MIN, spiro.FIXED_TEETH_MAX, s.spiro_fixed)
        self.R.setToolTip(tr("The teeth of the ring the wheel rolls in or around"))
        self.r = teeth(spiro.ROLL_TEETH_MIN, spiro.ROLL_TEETH_MAX, s.spiro_rolling)
        self.r.setToolTip(tr("The teeth of the rolling wheel"))
        self.pen = QDoubleSpinBox()
        self.pen.setRange(0.0, 200.0)
        self.pen.setDecimals(1)
        self.pen.setSingleStep(5.0)
        self.pen.setSuffix(" %")
        self.pen.setValue(float(s.spiro_pen))
        self.pen.setToolTip(tr("How far the pen stands from the centre of the wheel, as a "
                               "part of that wheel"))
        self.copies = teeth(1, spiro.COPIES_MAX, s.spiro_copies)
        self.copies.setToolTip(tr("How many rosettes, every one turned a little further so "
                                  "they lie between each other"))
        self.waves = teeth(3, spiro.WAVES_MAX, s.spiro_waves)
        self.waves.setToolTip(tr("The waves of one guilloché ring over a full turn"))
        self.amplitude = millimetres(0.2, 20.0, s.spiro_amplitude, 0.5)
        self.amplitude.setToolTip(tr("How far a ring waves in and out of its base circle"))
        self.rings = teeth(1, spiro.RINGS_MAX, s.spiro_rings)
        self.rings.setToolTip(tr("How many rings the guilloché has"))
        self.spacing = millimetres(0.2, 10.0, s.spiro_spacing, 0.5)
        self.spacing.setToolTip(tr("The space between two rings, from base circle to base "
                                   "circle"))
        self.phase = QDoubleSpinBox()
        self.phase.setRange(0.0, 1.0)
        self.phase.setDecimals(2)
        self.phase.setSingleStep(0.05)
        self.phase.setValue(float(s.spiro_phase))
        self.phase.setToolTip(tr("How much of a wave the next ring is out of step with the one "
                                 "before it"))
        self.diameter = millimetres(spiro.DIAMETER_MIN, spiro.DIAMETER_MAX, s.spiro_diameter,
                                    10.0)
        self.diameter.setToolTip(tr("The diameter of the whole pattern"))
        self.preview = SpiroPreview()
        self.note = QLabel()

        for widget in (self.kind, self.R, self.r, self.pen, self.copies, self.waves,
                       self.amplitude, self.rings, self.spacing, self.phase, self.diameter):
            if isinstance(widget, QComboBox):
                widget.currentIndexChanged.connect(self.refresh)
            else:
                widget.valueChanged.connect(self.refresh)

        lay.addRow(tr("Pattern"), self.kind)
        lay.addRow(tr("Fixed teeth"), self.R)
        lay.addRow(tr("Rolling teeth"), self.r)
        lay.addRow(tr("Pen distance"), self.pen)
        lay.addRow(tr("Copies"), self.copies)
        lay.addRow(tr("Waves"), self.waves)
        lay.addRow(tr("Amplitude"), self.amplitude)
        lay.addRow(tr("Rings"), self.rings)
        lay.addRow(tr("Ring spacing"), self.spacing)
        lay.addRow(tr("Wave phase"), self.phase)
        lay.addRow(tr("Diameter"), self.diameter)
        lay.addRow(tr("Preview"), self.preview)
        lay.addRow(self.note)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)
        self.refresh()

    def options(self) -> dict:
        return {"kind": str(self.kind.currentData()), "R": int(self.R.value()),
                "r": int(self.r.value()), "pen_pct": round(self.pen.value(), 3),
                "copies": int(self.copies.value()), "waves": int(self.waves.value()),
                "amplitude": round(self.amplitude.value(), 3), "rings": int(self.rings.value()),
                "spacing": round(self.spacing.value(), 3), "phase": round(self.phase.value(), 3),
                "diameter": round(self.diameter.value(), 3)}

    def refresh(self, *_):
        """The preview and the line under it, as the settings are now."""
        rosette = self.kind.currentData() in ("hypo", "epi")
        for widget in (self.R, self.r, self.pen, self.copies):
            widget.setEnabled(rosette)
        for widget in (self.waves, self.amplitude, self.rings, self.spacing, self.phase):
            widget.setEnabled(not rosette)
        o = self.options()
        try:
            lines = spiro_pattern(o)
        except ValueError as e:                 # teeth that do not close: say so
            self.preview.set_pattern(None)
            self.note.setText(str(e))
            self.note.setStyleSheet(f"color: {theme.color('invalid')};")
            return
        self.preview.set_pattern(lines)
        metres = sum(spiro.path_length(q) for q in lines) / 1000.0
        self.note.setText(trn("{n} line, {l} m of line", "{n} lines, {l} m of line", len(lines))
                          .format(n=len(lines), l=QLocale().toString(metres, "f", 1)))
        self.note.setStyleSheet("")


class HoldingTabsDialog(QDialog):
    """The "Holding Tabs…" dialog: the small bridges that keep a part in the sheet.

    A laser or mill that cuts a contour clean through lets the part fall out of the sheet
    or come loose in the clamp before the job is done: it tips into the beam or rattles
    under the cutter. Holding tabs are a few gaps left uncut in the contour, evenly
    spread, that you snap off afterwards. How many and how wide depends on the machine and
    the material, so the dialog starts where the user left them (Settings) and remembers
    the new ones; one millimetre is about the width of a laser beam, a few for a mill.

    The scrap of a hole has nowhere to hang, so it falls out on its own: by default only
    the outer contours get tabs and the holes are left alone ("Outer contours only").
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Holding Tabs"))
        lay = QFormLayout(self)
        self.count = QSpinBox()
        self.count.setRange(1, 20)
        self.count.setValue(s.tab_count)
        self.count.setToolTip(tr("Number of tabs spread evenly around each contour"))
        self.width = QDoubleSpinBox()
        self.width.setRange(0.2, 20.0)
        self.width.setDecimals(2)
        self.width.setSingleStep(0.1)
        self.width.setSuffix(" mm")
        self.width.setValue(float(s.tab_width))
        self.width.setToolTip(tr("Width of one tab: about the laser beam for a laser, a few "
                                 "millimetres for a mill"))
        self.outer_only = QCheckBox(tr("Outer contours only"))
        self.outer_only.setToolTip(tr("Leave the holes alone: their scrap falls out of the sheet"))
        self.outer_only.setChecked(bool(s.tab_outer_only))
        lay.addRow(tr("Tabs per contour"), self.count)
        lay.addRow(tr("Tab width"), self.width)
        lay.addRow("", self.outer_only)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)

    def options(self) -> dict:
        return {"count": int(self.count.value()), "width": round(self.width.value(), 6),
                "outer_only": bool(self.outer_only.isChecked())}


class TilingDialog(QDialog):
    """The "Split into Tiles…" dialog: a sign bigger than the bed, cut into tiles.

    A sign of a metre wide does not fit on a 300 x 200 bed, so it is cut along a grid
    of seams into pieces that do, and the seams get interlocking joints - dovetails or
    puzzle knobs - so the sign goes back together and gets glued. The tile starts at
    the sheet in use when the worksheet knows it, and the line under the dials says
    what the selection becomes: how many tiles of what size. How the joints look and
    how much play they get depends on the machine and the material, so the dialog
    starts where the user left them (Settings) and remembers the new ones.
    """

    JOINT_LABELS = (("straight", tr("Straight")), ("dovetail", tr("Dovetail")),
                    ("puzzle", tr("Puzzle")))

    def __init__(self, win, paths=None):
        super().__init__(win)
        s = win.settings
        sheet = win.doc.sheet
        self.loops = [np.asarray(p.pts, dtype=float) for p in (paths or ())
                      if p.closed and len(p.pts) >= 3]
        self.setWindowTitle(tr("Split into Tiles"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=1.0):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(2)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.w = spin(10.0, 10000.0, s.tiling_tile_w or float(sheet.sheet_w or 300.0), 10.0)
        self.w.setToolTip(tr("Width of one tile: the bed or the sheet you cut on"))
        self.h = spin(10.0, 10000.0, s.tiling_tile_h or float(sheet.sheet_h or 200.0), 10.0)
        self.h.setToolTip(tr("Height of one tile"))
        self.margin = spin(0.0, 500.0, s.tiling_margin, 1.0)
        self.margin.setToolTip(tr("Keep-out along the edge of the tile, on each side"))
        self.joint = QComboBox()
        for key, label in self.JOINT_LABELS:
            self.joint.addItem(label, key)
        want = s.tiling_joint if s.tiling_joint in tiling.JOINTS else "dovetail"
        self.joint.setCurrentIndex(max(0, self.joint.findData(want)))
        self.joint.setToolTip(tr("How the seams between two tiles lock together"))
        self.joint_size = spin(tiling.SIZE_MIN, tiling.SIZE_MAX, s.tiling_joint_size, 1.0)
        self.joint_size.setToolTip(tr("Width and depth of one joint"))
        self.fit = spin(0.0, 0.5, s.tiling_fit, 0.05)
        self.fit.setToolTip(tr("Play between tail and socket, so the tiles slide together"))
        self.labels = QCheckBox(tr("Engrave labels"))
        self.labels.setToolTip(tr("Engrave A1, A2 … small in the middle of every tile"))
        self.labels.setChecked(bool(s.tiling_labels))
        self.report = QLabel()
        for dial in (self.w, self.h, self.margin, self.joint_size, self.fit):
            dial.valueChanged.connect(self.refresh)
        self.joint.currentIndexChanged.connect(self.refresh)
        lay.addRow(tr("Tile width"), self.w)
        lay.addRow(tr("Tile height"), self.h)
        lay.addRow(tr("Margin"), self.margin)
        lay.addRow(tr("Joint"), self.joint)
        lay.addRow(tr("Joint size"), self.joint_size)
        lay.addRow(tr("Fit"), self.fit)
        lay.addRow("", self.labels)
        lay.addRow(self.report)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)
        self.refresh()

    def refresh(self):
        """The line under the dials: what the selection becomes with the numbers as they are."""
        try:
            cols, rows = tiling.plan_grid(self.loops, self.w.value(), self.h.value(),
                                          str(self.joint.currentData()), self.joint_size.value(),
                                          self.margin.value())
        except ValueError as e:                 # the dialog never blocks on a strange shape
            self.report.setText(str(e))
            return
        self.report.setText(
            tr("{cols} x {rows} tiles of at most {w} x {h} mm")
            .format(cols=cols, rows=rows, w=f"{self.w.value():g}", h=f"{self.h.value():g}"))

    def options(self) -> dict:
        return {"w": round(self.w.value(), 6), "h": round(self.h.value(), 6),
                "margin": round(self.margin.value(), 6),
                "joint": str(self.joint.currentData()),
                "size": round(self.joint_size.value(), 6), "fit": round(self.fit.value(), 6),
                "labels": bool(self.labels.isChecked())}


class FlatPackJointDialog(QDialog):
    """The "Flat-Pack Joint…" dialog: a shelf into a side, a leg into a top.

    Two panels of sheet material meet at right angles: the one that is selected as a closed
    shape gets tabs on one of its edges, the other gets a slot in the line that was drawn
    across it, where the middle of the thickness of the first will sit. A **tab and slot**
    is glued or pinned; a **wedged through tenon** sticks further out and is locked by a
    wedge of the same sheet driven through it, which pulls the joint tight and comes loose
    again - a flat pack that stays flat.

    The numbers: the thickness of the sheet decides how far the tabs stick out and how wide
    they are (three times the thickness is the classic proportion), the fit is the
    clearance between tab and slot, and the machine does the rest - the kerf of a laser
    layer or the cutter of a mill layer is read from the layer of the panel, and the line
    under the dials says what that means for this joint. The dialog starts where the user
    left the numbers (Settings) and remembers the new ones.
    """

    def __init__(self, win, shape=None, line=None):
        super().__init__(win)
        s = win.settings
        self.outline = np.asarray(shape.pts, dtype=float).reshape(-1, 2) if shape is not None \
            else np.zeros((0, 2))
        self.line = np.asarray(line.pts, dtype=float).reshape(-1, 2) if line is not None \
            else np.zeros((0, 2))
        self.kerf, self.tool_d = win._flatpack_machine(getattr(shape, "layer", None))
        thick = float(win.doc.sheet.sheet_thickness or boxgen.DEFAULT_THICKNESS)
        self.setWindowTitle(tr("Flat-Pack Joint"))
        lay = QFormLayout(self)
        self.kind = QComboBox()
        for key, label in ((key, tr(label)) for key, label in
                           (("tab", "Tab and slot"), ("wedge", "Wedged through tenon"))):
            self.kind.addItem(label, key)
        self.kind.setToolTip(tr("A tab and slot is glued or pinned; a wedged through tenon is "
                                "locked by a wedge of the same sheet and comes loose again"))
        at = self.kind.findData(str(s.flatpack_kind))
        self.kind.setCurrentIndex(at if at >= 0 else 0)
        self.edge = QComboBox()
        self.edge.addItem(tr("Closest to the line"), "")
        for name, _dx, _dy in flatpack.EDGES:
            self.edge.addItem(tr(name.capitalize()), name)
        self.edge.setToolTip(tr("The edge of the panel that gets the tabs: the side that "
                                "meets the other panel"))
        self.thickness = QDoubleSpinBox()
        self.thickness.setRange(flatpack.THICKNESS_MIN, flatpack.THICKNESS_MAX)
        self.thickness.setDecimals(2)
        self.thickness.setSingleStep(0.5)
        self.thickness.setSuffix(" mm")
        self.thickness.setValue(float(s.flatpack_t or thick))
        self.thickness.setToolTip(tr("Thickness of the sheet: the tabs stick out this far"))
        self.tab_w = QDoubleSpinBox()
        self.tab_w.setRange(0.5, 200.0)
        self.tab_w.setDecimals(2)
        self.tab_w.setSingleStep(1.0)
        self.tab_w.setSuffix(" mm")
        self.tab_w.setValue(float(s.flatpack_tab_w or 3.0 * self.thickness.value()))
        self.tab_w.setToolTip(tr("Width of one tab: three times the thickness is the classic "
                                 "proportion of a joint in plywood"))
        self.count = QSpinBox()
        self.count.setRange(0, 20)
        self.count.setSpecialValueText(tr("Automatic"))
        self.count.setValue(int(s.flatpack_count))
        self.count.setToolTip(tr("Tabs on the edge; 0 lets the length of the edge decide"))
        self.fit = QDoubleSpinBox()
        self.fit.setRange(flatpack.FIT_MIN, flatpack.FIT_MAX)
        self.fit.setDecimals(2)
        self.fit.setSingleStep(0.05)
        self.fit.setSuffix(" mm")
        self.fit.setValue(float(s.flatpack_fit))
        self.fit.setToolTip(tr("Clearance between tab and slot: 0 for a press fit, up to half "
                               "a millimetre for a joint that comes apart by hand"))
        self.report = QLabel()
        self.last_t = self.thickness.value()
        self.kind.currentIndexChanged.connect(self.refresh)
        self.edge.currentIndexChanged.connect(self.refresh)
        self.thickness.valueChanged.connect(self.follow_thickness)
        for dial in (self.tab_w, self.count, self.fit):
            dial.valueChanged.connect(self.refresh)
        lay.addRow(tr("Joint"), self.kind)
        lay.addRow(tr("Edge of the panel"), self.edge)
        lay.addRow(tr("Sheet thickness"), self.thickness)
        lay.addRow(tr("Width of a tab"), self.tab_w)
        lay.addRow(tr("Tabs"), self.count)
        lay.addRow(tr("Fit"), self.fit)
        lay.addRow(self.report)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)
        self._select_default_edge()
        self.refresh()

    def _select_default_edge(self):
        """The edge that was chosen before, or the one closest to the line."""
        settings = getattr(self.parent(), "settings", None)
        wanted = str(getattr(settings, "flatpack_edge", "") or "")
        at = self.edge.findData(wanted)
        self.edge.setCurrentIndex(at if at >= 0 else 0)

    def follow_thickness(self, value):
        """The tab width follows the thickness until the user gives it a width of its own."""
        if abs(self.tab_w.value() - 3.0 * self.last_t) < 1e-6:
            self.tab_w.blockSignals(True)
            self.tab_w.setValue(3.0 * value)
            self.tab_w.blockSignals(False)
        self.last_t = value
        self.refresh()

    def plan(self):
        """What the joint will be with the numbers as they are, or None when it does not fit."""
        edge = str(self.edge.currentData() or "")
        try:
            at = (flatpack.pick_edge(self.outline, edge) if edge
                  else flatpack.pick_edge(self.outline, line=self.line))
            return flatpack.joint(self.outline, at, self.line, self.thickness.value(),
                                  kind=str(self.kind.currentData()), tab_w=self.tab_w.value(),
                                  count=int(self.count.value()) or None, fit=self.fit.value(),
                                  kerf=self.kerf, tool_d=self.tool_d)
        except Exception:                       # the dialog never blocks on a strange drawing
            return None

    def refresh(self):
        """The line under the dials: what the machine will cut with these numbers."""
        plan = self.plan()
        if plan is None:
            self.report.setText(tr("This panel has no straight edge for these tabs."))
            return
        def num(x):                     # 3,175 in Dutch: the decimal sign of the language
            return QLocale().toString(float(x), "g", 6)
        n, w = len(plan["tabs"]), num(plan["tab_w"])
        if self.kerf > 0.0:
            self.report.setText(trn("{n} tab of {w} mm, kerf {k} mm.",
                                    "{n} tabs of {w} mm, kerf {k} mm.", n)
                                .format(n=n, w=w, k=num(self.kerf)))
        elif self.tool_d > 0.0:
            self.report.setText(trn("{n} tab of {w} mm, dogbones for a {d} mm cutter.",
                                    "{n} tabs of {w} mm, dogbones for a {d} mm cutter.", n)
                                .format(n=n, w=w, d=num(self.tool_d)))
        else:
            self.report.setText(trn("{n} tab of {w} mm.", "{n} tabs of {w} mm.", n)
                                .format(n=n, w=w))

    def options(self) -> dict:
        return {"kind": str(self.kind.currentData()), "edge": str(self.edge.currentData()),
                "t": round(self.thickness.value(), 6), "tab_w": round(self.tab_w.value(), 6),
                "count": int(self.count.value()), "fit": round(self.fit.value(), 6)}


class StencilDialog(QDialog):
    """The "Make Stencil…" dialog: bridges that hold the islands of a letter in the plate.

    A stencil is the other way round to a part: the shape of the letter is what gets cut
    and the plate is what stays, so the middle of an O, A, B, D, P, R, 0, 4, 6, 8 or 9 is
    an island of plate with nothing holding it. A bridge is a strip of plate across the
    cut that joins such an island to the plate around it. How wide and how many depends on
    the machine and the material - a laser beam is about a millimetre, a mill needs a few -
    so the dialog starts where the user left them (Settings) and remembers the new ones.

    The line under the dials says what the selection holds: how many islands get bridges
    and how many are too small to hold and drop out of the sheet on their own.
    """

    def __init__(self, win, paths=None):
        super().__init__(win)
        s = win.settings
        self.loops = [np.asarray(p.pts, dtype=float) for p in (paths or ())
                      if p.closed and len(p.pts) >= 3]
        self.setWindowTitle(tr("Make Stencil"))
        lay = QFormLayout(self)
        self.bridge = QDoubleSpinBox()
        self.bridge.setRange(stencil.BRIDGE_MIN, stencil.BRIDGE_MAX)
        self.bridge.setDecimals(2)
        self.bridge.setSingleStep(0.1)
        self.bridge.setSuffix(" mm")
        self.bridge.setValue(float(s.stencil_bridge))
        self.bridge.setToolTip(tr("Width of one bridge: about the laser beam for a laser, a "
                                  "few millimetres for a mill"))
        self.count = QSpinBox()
        self.count.setRange(stencil.COUNT_MIN, stencil.COUNT_MAX)
        self.count.setValue(int(s.stencil_count))
        self.count.setToolTip(tr("Bridges per island, spread over it"))
        self.angle = QDoubleSpinBox()
        self.angle.setRange(0.0, 180.0)
        self.angle.setDecimals(1)
        self.angle.setSingleStep(15.0)
        self.angle.setSuffix(" °")
        self.angle.setValue(float(s.stencil_angle))
        self.angle.setToolTip(tr("The direction the bridges run in: 90 degrees is vertical, "
                                 "the classic stencil look"))
        self.small = QDoubleSpinBox()
        self.small.setRange(0.0, stencil.ISLAND_MAX)
        self.small.setDecimals(2)
        self.small.setSingleStep(0.5)
        self.small.setSuffix(" mm²")
        self.small.setValue(float(s.stencil_min_island))
        self.small.setToolTip(tr("Islands smaller than this are left to fall out of the sheet"))
        self.report = QLabel()
        for dial in (self.bridge, self.count, self.angle, self.small):
            dial.valueChanged.connect(self.refresh)
        lay.addRow(tr("Bridge width"), self.bridge)
        lay.addRow(tr("Bridges per island"), self.count)
        lay.addRow(tr("Bridge angle"), self.angle)
        lay.addRow(tr("Smallest island"), self.small)
        lay.addRow(self.report)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)
        self.refresh()

    def refresh(self):
        """The line under the dials: what the selection holds with the numbers as they are."""
        try:
            held, small = stencil.island_count(self.loops, self.small.value())
        except Exception:                       # the dialog never blocks on a strange shape
            held = small = 0
        self.report.setText(
            trn("{n} island gets bridges, {k} too small for a bridge.",
                "{n} islands get bridges, {k} too small for a bridge.", held)
            .format(n=held, k=small))

    def options(self) -> dict:
        return {"bridge": round(self.bridge.value(), 6), "count": int(self.count.value()),
                "angle": round(self.angle.value(), 6),
                "min_island": round(self.small.value(), 6)}


class PrintCutMarksDialog(QDialog):
    """The "Add Registration Marks…" dialog: how far out and how big the three marks are.

    The marks print with the artwork and carry the cut onto the paper: three of them
    around the corners of the selection, at the bottom left, the top left and the bottom
    right - never at the top right, so a sheet fed the wrong way round cannot fit them.
    The offset is how far the centre of a mark stands outside the corner of the drawing,
    the size the diameter of its circle; both start where the user left them (Settings)
    and the new ones are remembered.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Add Registration Marks"))
        lay = QFormLayout(self)
        self.offset = QDoubleSpinBox()
        self.offset.setRange(print_cut.OFFSET_MIN, print_cut.OFFSET_MAX)
        self.offset.setDecimals(1)
        self.offset.setSingleStep(0.5)
        self.offset.setSuffix(" mm")
        self.offset.setValue(float(s.printcut_offset))
        self.offset.setToolTip(tr("How far the centre of a mark stands outside the corner "
                                  "of the drawing"))
        self.size = QDoubleSpinBox()
        self.size.setRange(print_cut.SIZE_MIN, print_cut.SIZE_MAX)
        self.size.setDecimals(1)
        self.size.setSingleStep(0.5)
        self.size.setSuffix(" mm")
        self.size.setValue(float(s.printcut_size))
        self.size.setToolTip(tr("The diameter of the circle of a mark"))
        lay.addRow(tr("Offset"), self.offset)
        lay.addRow(tr("Mark size"), self.size)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)

    def options(self) -> dict:
        return {"offset": round(self.offset.value(), 6), "size": round(self.size.value(), 6)}


class PrintCutExportDialog(QDialog):
    """The "Export for Printing…" dialog: the page the 1:1 PDF is written on.

    The paper carries the artwork at its true size - the marks in black, the shapes in
    the colour of their layer - so the printer has nothing to guess and the cut can run
    over the print. A4 is the usual sticker sheet; "Fit the drawing" cuts the page to
    the drawing with ten millimetres around it, for a sheet cutter. The line under the
    combo says what the printer must not do, and the drawing that does not fit the page
    is refused in the invalid colour before anything is written.
    """

    PAGES = ((tr("A4"), "a4"), (tr("A3"), "a3"), (tr("Letter"), "letter"),
             (tr("Fit the drawing"), print_cut.FIT_PAGE))

    def __init__(self, win):
        super().__init__(win)
        self.bounds = print_cut.print_bounds(win.doc.sheet)
        self.setWindowTitle(tr("Export for Printing"))
        lay = QFormLayout(self)
        self.page = QComboBox()
        for label, key in self.PAGES:
            self.page.addItem(label, key)
        self.page.setToolTip(tr("The paper the PDF is written for"))
        self.note = QLabel(tr("Print at 100 %, not 'fit to page'."))
        self.error = QLabel()
        self.error.setWordWrap(True)
        self.error.setStyleSheet(f"color: {theme.color('invalid')};")
        self.page.currentIndexChanged.connect(self.refresh)
        lay.addRow(tr("Page"), self.page)
        lay.addRow(self.note)
        lay.addRow(self.error)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)
        self.ok = bb.button(QDialogButtonBox.Ok)
        self.refresh()

    def refresh(self):
        """The error under the combo: nothing to print, or the drawing too big for the page."""
        try:
            if self.bounds is None:
                raise ValueError(tr("There is nothing to print: draw a filled shape first."))
            if not print_cut.fits(self.page.currentData(), self.bounds):
                raise ValueError(tr("The drawing is too big for the page: choose a bigger "
                                    "page, or 'Fit the drawing'."))
        except ValueError as e:
            self.error.setText(str(e))
            self.ok.setEnabled(False)
            return
        self.error.setText("")
        self.ok.setEnabled(True)

    def page_key(self) -> str:
        return str(self.page.currentData())


class AlignMarksDialog(QDialog):
    """The "Align to the Marks…" dialog: where the laser pointer found the marks.

    Jog the laser pointer onto the centre of every registration mark and type the
    machine position of that centre; from the three positions Volura works out the
    transform - scale, turn, shear and shift - that takes the drawing to the sheet as it
    lies on the bed, and shows what it found: the scale per axis, the turn, and the
    things worth checking (a printer that does not print at 100 %, a sheet that looks
    skewed or is fed the wrong way round). The numbers belong to this sheet on this
    machine and are remembered nowhere; OK is out of reach while the three positions
    cannot say where the sheet lies.
    """

    ROWS = (tr("Bottom left"), tr("Top left"), tr("Bottom right"))

    def __init__(self, win, design=None):
        super().__init__(win)
        self.design = [tuple(map(float, c)) for c in (design or ((0.0, 0.0),) * 3)]
        self.setWindowTitle(tr("Align to the Marks"))
        lay = QFormLayout(self)
        self.spins = []
        for label in self.ROWS:
            row = QHBoxLayout()
            pair = []
            for axis in ("X", "Y"):
                sp = QDoubleSpinBox()
                sp.setRange(-100000.0, 100000.0)
                sp.setDecimals(3)
                sp.setSingleStep(0.1)
                sp.setSuffix(" mm")
                sp.setToolTip(tr("The machine position of the centre of the mark, "
                                 "as the laser pointer found it"))
                pair.append(sp)
                row.addWidget(sp)
                row.addWidget(QLabel(axis))
            self.spins.append(tuple(pair))
            lay.addRow(label, row)
        self.result = QLabel()
        self.warn = QLabel()
        self.warn.setWordWrap(True)
        self.warn.setStyleSheet(f"color: {theme.color('warn')};")
        self.error = QLabel()
        self.error.setWordWrap(True)
        self.error.setStyleSheet(f"color: {theme.color('invalid')};")
        for x, y in self.spins:
            x.valueChanged.connect(self.refresh)
            y.valueChanged.connect(self.refresh)
        lay.addRow(self.result)
        lay.addRow(self.warn)
        lay.addRow(self.error)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)
        self.ok = bb.button(QDialogButtonBox.Ok)
        for (x, y), (cx, cy) in zip(self.spins, self.design):
            x.setValue(cx)
            y.setValue(cy)
        self.refresh()

    def positions(self) -> list:
        """The six machine positions as `(x, y)` per mark, in the order of the rows."""
        return [(x.value(), y.value()) for x, y in self.spins]

    def matrix(self):
        """The fitted transform and its report; ValueError while the marks cannot say."""
        return print_cut.fit(self.design, self.positions())

    def refresh(self):
        """The result line and the warnings, or the error that keeps OK out of reach."""
        try:
            _m, info = self.matrix()
        except ValueError as e:
            self.error.setText(str(e))
            self.result.setText("")
            self.warn.setText("")
            self.ok.setEnabled(False)
            return
        self.error.setText("")
        self.ok.setEnabled(True)
        turn = float(info["rotation"])
        turn = 0.0 if abs(turn) < 0.05 else turn     # no "-0.0°" on a straight sheet
        self.result.setText(
            tr("Scale {x} % x {y} %, turned {r}°")
            .format(x=QLocale().toString(info['scale_x'] * 100.0, "f", 1),
                    y=QLocale().toString(info['scale_y'] * 100.0, "f", 1),
                    r=QLocale().toString(turn, "f", 1)))
        self.warn.setText(" ".join(print_cut.warnings(info)))


class RubberStampDialog(QDialog):
    """The "Rubber Stamp…" dialog: the selected shapes as a stamp the laser burns.

    A stamp is the letters of a drawing standing on a plate, with the background around them
    burnt away and a shoulder around every letter: a slope of a few rings that rise from the
    background to the letter, so the edge of a letter does not break off under the pad. A
    stamp prints the other way round, so the letters are mirrored before they go on the
    worksheet.

    The dialog says where the outline of the stamp comes from - a rectangle with a corner
    radius, or the contour of the letters themselves - how wide and how many rings the
    shoulder has, and with what power the background burns. The rings get evenly less power,
    down to 30% of that, so the shoulder stays a slope and not a step. It starts where the
    user left the numbers (Settings) and remembers the new ones.
    """

    def __init__(self, win, paths=None):
        super().__init__(win)
        s = win.settings
        self.loops = [np.asarray(p.pts, dtype=float) for p in (paths or ())
                      if p.closed and len(p.pts) >= 3]
        self.setWindowTitle(tr("Rubber Stamp"))
        lay = QFormLayout(self)
        self.margin = QDoubleSpinBox()
        self.margin.setRange(stamp.MARGIN_MIN, stamp.MARGIN_MAX)
        self.margin.setDecimals(2)
        self.margin.setSingleStep(0.5)
        self.margin.setSuffix(" mm")
        self.margin.setValue(float(s.stamp_margin))
        self.margin.setToolTip(tr("Millimetres of plate around the letters"))
        self.shape = QComboBox()
        self.shape.addItem(tr("Rectangle"), "rect")
        self.shape.addItem(tr("Follow the contour"), "contour")
        self.shape.setCurrentIndex(max(0, stamp.SHAPES.index(str(s.stamp_shape))))
        self.shape.setToolTip(tr("Where the outline of the stamp comes from: a rectangle, or "
                                 "the letters themselves"))
        self.radius = QDoubleSpinBox()
        self.radius.setRange(stamp.CORNER_MIN, stamp.CORNER_MAX)
        self.radius.setDecimals(2)
        self.radius.setSingleStep(0.5)
        self.radius.setSuffix(" mm")
        self.radius.setValue(float(s.stamp_radius))
        self.radius.setToolTip(tr("Radius of the corners of the rectangle, as far as the "
                                  "stamp allows"))
        self.mirror = QCheckBox()
        self.mirror.setChecked(bool(s.stamp_mirror))
        self.mirror.setToolTip(tr("A stamp prints mirrored"))
        self.shoulder = QDoubleSpinBox()
        self.shoulder.setRange(stamp.SHOULDER_MIN, stamp.SHOULDER_MAX)
        self.shoulder.setDecimals(2)
        self.shoulder.setSingleStep(0.1)
        self.shoulder.setSuffix(" mm")
        self.shoulder.setValue(float(s.stamp_shoulder))
        self.shoulder.setToolTip(tr("Width of the shoulder around the letters: wider holds "
                                    "better, but it eats into the letters"))
        self.steps = QSpinBox()
        self.steps.setRange(stamp.STEPS_MIN, stamp.STEPS_MAX)
        self.steps.setValue(int(s.stamp_steps))
        self.steps.setToolTip(tr("Rings the shoulder is made of: more rings, a softer slope"))
        self.power = QSpinBox()
        self.power.setRange(stamp.POWER_MIN, stamp.POWER_MAX)
        self.power.setValue(int(s.stamp_power))
        self.power.setSuffix(" %")
        self.power.setToolTip(tr("With what power the background burns away"))
        lay.addRow(tr("Margin"), self.margin)
        lay.addRow(tr("Shape"), self.shape)
        lay.addRow(tr("Corner radius"), self.radius)
        lay.addRow(tr("Mirror"), self.mirror)
        lay.addRow(tr("Shoulder width"), self.shoulder)
        lay.addRow(tr("Shoulder steps"), self.steps)
        lay.addRow(tr("Power of the background"), self.power)
        lay.addRow(note(tr("The rings of the shoulder burn with evenly less power, down to "
                           "30% of it.")))
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)
        self.ok = bb.button(QDialogButtonBox.Ok)
        self.ok.setEnabled(bool(self.loops))
        self.shape.currentIndexChanged.connect(self.refresh)
        self.refresh()

    def refresh(self):
        """The corner radius belongs to the rectangle alone."""
        self.radius.setEnabled(self.shape.currentData() == "rect")

    def options(self) -> dict:
        return {"margin": round(self.margin.value(), 6), "shape": self.shape.currentData(),
                "radius": round(self.radius.value(), 6), "mirror": bool(self.mirror.isChecked()),
                "shoulder": round(self.shoulder.value(), 6), "steps": int(self.steps.value()),
                "power": int(self.power.value())}


class EdgeLitPreview(QWidget):
    """The sign as it will be, for the "Edge-Lit Sign…" dialog.

    The panel front-on - the cut in red, the engraving in blue, as they stand on their
    layers - with the base below it seen from the front: every layer of the stack one
    band, on the same scale as the panel.
    """

    MARGIN = 10
    WOOD = "#e6d7b8"
    WOOD_EDGE = "#9c8659"

    def __init__(self, parent=None):
        super().__init__(parent)
        self.made = None
        self.sheet = 3.0
        self.setMinimumSize(240, 200)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_sign(self, made, sheet):
        """What to draw: `edge_lit.edge_lit`, the thickness of the sheet of the base, or None."""
        self.made = made
        self.sheet = max(0.1, float(sheet))
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#ffffff"))
        box = self.rect().adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        p.setPen(QPen(QColor("#c8c8c8")))
        p.drawRect(box)
        made = self.made
        if not made or box.width() <= 0 or box.height() <= 0:
            p.setPen(QColor("#808080"))
            p.drawText(box, Qt.AlignCenter, tr("no cut lines"))
            return
        panel, size = made["panel"], made["size"]
        lo, hi = panel["body_lo"], panel["body_hi"]
        cx = 0.5 * (lo[0] + hi[0])
        top = float(hi[1] - lo[1])               # the panel above the base
        wide = max(float(size["base_l"]), float(panel["w"]), 1e-6)
        tall = max(top + len(made["base"]) * self.sheet, 1e-6)
        scale = min(box.width() / wide, box.height() / tall)
        ox = box.x() + 0.5 * box.width()          # the middle of the panel
        oy = box.y() + 0.5 * (box.height() - tall * scale)

        def point(x, y):
            """Millimetres of the sign to pixels: across the middle of the panel, up from
            the bottom edge of the panel, where the base starts."""
            return QPointF(ox + float(x) * scale, oy + (top - float(y)) * scale)

        # the base from the front: one band per layer, the stack below the panel
        left = point(-0.5 * float(size["base_l"]), 0.0).x()
        for i in range(len(made["base"])):
            high = point(0.0, -i * self.sheet).y()
            p.setPen(QPen(QColor(self.WOOD_EDGE)))
            p.setBrush(QColor(self.WOOD))
            p.drawRect(QRectF(left, high, float(size["base_l"]) * scale, self.sheet * scale))
        p.setBrush(Qt.NoBrush)
        for q, colour in ([(q, "#d23b3b") for q in panel["outline"]]
                          + [(q, "#2f6fd6") for q in panel["engrave"]]):
            q = np.asarray(q, dtype=float)
            if len(q) < 2:
                continue
            pen = QPen(QColor(colour))
            pen.setWidthF(1.2)
            p.setPen(pen)
            curve = QPainterPath(point(q[0][0] - cx, q[0][1] - lo[1]))
            for xy in q[1:]:
                curve.lineTo(point(xy[0] - cx, xy[1] - lo[1]))
            p.drawPath(curve)


def _mm1(value) -> str:
    """A length with at most one decimal in the numbers of the locale: 129,5 in Dutch."""
    v = round(float(value), 1)
    return QLocale().toString(v, "f", 0 if v == int(v) else 1)


class EdgeLitDialog(QDialog):
    """The "Edge-Lit Sign…" dialog: the acrylic panel and the base of a sign.

    An edge-lit sign is clear acrylic with the artwork engraved in it - text turned into
    paths, a logo - standing in a base of flat sheet with a channel for an LED strip. The
    engraving goes on the back, mirrored, so the front stays smooth and the light of the
    strip catches it. Here is the panel (the margin around the artwork, its shape and the
    radius of its corners) and the base (the sheet it is cut from, the LED strip and the
    cable that feeds it); the sign is drawn as it will be and the line under it says what
    came out of it. The dialog starts where the user left the numbers (Settings) and
    remembers the new ones.
    """

    SHAPES = ((tr("Rectangle"), "rect"), (tr("Follow the contour"), "contour"))

    def __init__(self, win, paths=None):
        super().__init__(win)
        s = win.settings
        self.loops = [np.asarray(p.pts, dtype=float) for p in (paths or ())
                      if p.closed and len(p.pts) >= 3]
        self.setWindowTitle(tr("Edge-Lit Sign"))
        lay = QFormLayout(self)

        def millimetres(lo, hi, value, step=0.5):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(2)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.margin = millimetres(0.5, 100.0, s.edgelit_margin)
        self.margin.setToolTip(tr("Acrylic between the artwork and the edge of the panel"))
        self.shape = QComboBox()
        for label, key in self.SHAPES:
            self.shape.addItem(label, key)
        self.shape.setCurrentIndex(max(0, self.shape.findData(str(s.edgelit_shape))))
        self.shape.setToolTip(tr("The outline of the panel: a rectangle, or the contour of the "
                                 "artwork itself grown by the margin"))
        self.radius = millimetres(0.0, 100.0, s.edgelit_radius)
        self.radius.setToolTip(tr("The radius of the corners of a rectangular panel"))
        self.mirror = QCheckBox(tr("Engrave the back (mirrored)"))
        self.mirror.setToolTip(tr("Engrave the back of the panel, mirrored, so the front stays "
                                  "smooth and the light catches the engraving"))
        self.mirror.setChecked(bool(s.edgelit_mirror))
        self.acrylic = millimetres(edge_lit.ACRYLIC_MIN, edge_lit.ACRYLIC_MAX,
                                   s.edgelit_acrylic)
        self.acrylic.setToolTip(tr("The thickness of the clear acrylic panel"))
        self.base_sheet = millimetres(edge_lit.SHEET_MIN, edge_lit.SHEET_MAX, s.edgelit_sheet)
        self.base_sheet.setToolTip(tr("The thickness of the sheet the base is cut from, "
                                      "e.g. plywood"))
        self.led_w = millimetres(1.0, 100.0, s.edgelit_led_w, 1.0)
        self.led_w.setToolTip(tr("The width of the LED strip in the channel of the base"))
        self.led_h = millimetres(0.5, 50.0, s.edgelit_led_h)
        self.led_h.setToolTip(tr("The height of the LED strip: the frames of the base are "
                                 "stacked until they are as high as it"))
        self.cable = millimetres(edge_lit.CABLE_MIN, edge_lit.CABLE_MAX, s.edgelit_cable)
        self.cable.setToolTip(tr("The diameter of the cable: the channel out of the back of "
                                 "the base is that wide"))
        self.preview = EdgeLitPreview()
        self.info = QLabel()
        for dial in (self.margin, self.radius, self.acrylic, self.base_sheet, self.led_w,
                     self.led_h, self.cable):
            dial.valueChanged.connect(self.refresh)
        self.shape.currentIndexChanged.connect(self.refresh)
        self.mirror.toggled.connect(self.refresh)
        lay.addRow(tr("Panel margin"), self.margin)
        lay.addRow(tr("Panel shape"), self.shape)
        lay.addRow(tr("Corner radius"), self.radius)
        lay.addRow("", self.mirror)
        lay.addRow(tr("Acrylic thickness"), self.acrylic)
        lay.addRow(tr("Base sheet thickness"), self.base_sheet)
        lay.addRow(tr("LED strip width"), self.led_w)
        lay.addRow(tr("LED strip height"), self.led_h)
        lay.addRow(tr("Cable diameter"), self.cable)
        lay.addRow(tr("Preview"), self.preview)
        lay.addRow(self.info)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)
        self.ok = bb.button(QDialogButtonBox.Ok)
        self.ok.setEnabled(bool(self.loops))
        self.refresh()

    def refresh(self, *_):
        """The preview and the line under the dials: what the sign comes out at."""
        self.radius.setEnabled(self.shape.currentData() == "rect")
        try:
            made = edge_lit.edge_lit(self.loops, margin=self.margin.value(),
                                     shape=str(self.shape.currentData()),
                                     radius=self.radius.value(),
                                     mirror=bool(self.mirror.isChecked()),
                                     acrylic=self.acrylic.value(),
                                     sheet=self.base_sheet.value(), led_w=self.led_w.value(),
                                     led_h=self.led_h.value(), cable_d=self.cable.value())
        except Exception as e:                 # the dialog never blocks on a strange shape
            self.preview.set_sign(None, self.base_sheet.value())
            self.info.setStyleSheet(f"color: {theme.color('invalid')};")
            self.info.setText(str(e))
            self.ok.setEnabled(False)
            return
        self.preview.set_sign(made, self.base_sheet.value())
        self.info.setStyleSheet("")
        size = made["size"]
        self.info.setText(tr("Panel {w} x {h} mm, base {l} x {d} x {s} mm").format(
            w=_mm1(size['panel_w']), h=_mm1(size['panel_h']), l=_mm1(size['base_l']),
            d=_mm1(size['base_d']), s=_mm1(size['base_h'])))
        self.ok.setEnabled(bool(self.loops))

    def options(self) -> dict:
        return {"margin": round(self.margin.value(), 6),
                "shape": str(self.shape.currentData()),
                "radius": round(self.radius.value(), 6),
                "mirror": bool(self.mirror.isChecked()),
                "acrylic": round(self.acrylic.value(), 6),
                "sheet": round(self.base_sheet.value(), 6),
                "led_w": round(self.led_w.value(), 6),
                "led_h": round(self.led_h.value(), 6),
                "cable_d": round(self.cable.value(), 6)}


class RoundCornersDialog(QDialog):
    """The "Round Corners…" dialog: the radius that takes the sharp corners out of a panel.

    A panel that comes off the laser or the mill with its corners still sharp cuts into
    your hand and chips whatever it rubs against. One radius is not one radius everywhere:
    a corner of which the two segments are shorter than the radius needs is rounded as far
    as they let it, and a corner without room stays sharp. Where the sheet is milled the
    radius is that of the cutter, so the dialog starts where the user left it (Settings)
    and remembers the new radius.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Round Corners"))
        lay = QFormLayout(self)
        self.radius = QDoubleSpinBox()
        self.radius.setRange(0.1, 100.0)
        self.radius.setDecimals(2)
        self.radius.setSingleStep(0.1)
        self.radius.setSuffix(" mm")
        self.radius.setValue(float(s.corner_radius))
        self.radius.setToolTip(tr("Radius of the arc in every corner, as far as the "
                                  "segments next to it allow"))
        lay.addRow(tr("Radius"), self.radius)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)

    def options(self) -> dict:
        return {"radius": round(self.radius.value(), 6)}


class DogboneCornersDialog(QDialog):
    """The "Dogbone Corners…" dialog: the diameter of the mill whose corners must be cleared.

    A round cutter cannot mill a sharp inside corner: it leaves a fillet of its own radius
    standing there, so a square tab does not fit into a milled square slot. The relief that
    clears the corner is a circle of the cutter itself, so the only number here is the
    diameter of the cutter that will run the job. Where the sheet is milled that is the
    diameter in the tool table, so the dialog starts where the user left it (Settings) and
    remembers the new one.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Dogbone Corners"))
        lay = QFormLayout(self)
        self.tool = QDoubleSpinBox()
        self.tool.setRange(0.5, 25.0)
        self.tool.setDecimals(3)
        self.tool.setSingleStep(0.5)
        self.tool.setSuffix(" mm")
        self.tool.setValue(float(s.dogbone_tool_d))
        self.tool.setToolTip(tr("Diameter of the round cutter: it leaves a fillet of half "
                                "this diameter in every inside corner"))
        lay.addRow(tr("Cutter diameter"), self.tool)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)

    def options(self) -> dict:
        return {"tool_d": round(self.tool.value(), 6)}


class InlayDialog(QDialog):
    """The "Make Inlay…" dialog: the pocket and the plug of the selected closed shapes.

    An inlay lets a shape of one board into a board of its own: a pocket is milled into the
    base board and a plug of the same shape is let into it from an inlay board. A round
    cutter cannot make a sharp corner and the two machines round the corners of a shape in
    another way, so both come from one profile in which every corner is rounded with the
    radius of the cutter; the plug is that profile a little smaller, and that little is the
    gap. The dialog shows how much area the cutter rounds away, so the cutter is a choice
    about detail as much as about the machine.

    It starts where the user left the numbers (Settings), or with the cutter of the layer
    the shapes are on when that layer mills, and remembers the new ones.
    """

    #: above this many points the loss is not measured here, but with the inlay itself
    MEASURE_POINTS = 2000

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.win = win
        self.loops = [p.pts for p in win.sheet_view.selected_paths()
                      if p.closed and len(p.pts) >= 3]
        self.setWindowTitle(tr("Make Inlay"))
        lay = QFormLayout(self)
        self.tool = QDoubleSpinBox()
        self.tool.setRange(0.5, 12.7)
        self.tool.setDecimals(3)
        self.tool.setSingleStep(0.1)
        self.tool.setSuffix(" mm")
        self.tool.setValue(self.cutter(s))
        self.tool.setToolTip(tr("Diameter of the round cutter: it rounds every corner of the "
                                "shape with half of it"))
        self.gap = QDoubleSpinBox()
        self.gap.setRange(0.0, 0.5)
        self.gap.setDecimals(3)
        self.gap.setSingleStep(0.05)
        self.gap.setSuffix(" mm")
        self.gap.setValue(float(s.inlay_gap))
        self.gap.setToolTip(tr("The space between the plug and the pocket, on every side"))
        self.depth = QDoubleSpinBox()
        self.depth.setRange(0.5, 20.0)
        self.depth.setDecimals(2)
        self.depth.setSingleStep(0.5)
        self.depth.setSuffix(" mm")
        self.depth.setValue(float(s.inlay_depth))
        self.depth.setToolTip(tr("How deep the pocket goes into the base board"))
        self.lost = QLabel()
        self.lost.setWordWrap(True)
        lay.addRow(tr("Cutter diameter"), self.tool)
        lay.addRow(tr("Fit gap"), self.gap)
        lay.addRow(tr("Depth"), self.depth)
        lay.addRow(self.lost)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)
        for spin in (self.tool, self.gap, self.depth):
            spin.valueChanged.connect(self.show_lost)
        self.show_lost()

    def cutter(self, settings) -> float:
        """The cutter to start with: the one of the layer the selection is on when that is
        a mill layer, else the last one used for an inlay."""
        for p in self.win.sheet_view.selected_paths():
            layer = self.win.doc.sheet.layers.get(p.layer)
            if layer is not None and layer.op in MILL_OPS:
                return float(layer_param(layer, "tool_d"))
        return float(settings.inlay_tool_d)

    def show_lost(self, *args):
        """How much area the cutter rounds away with the numbers on the screen now."""
        if sum(len(q) for q in self.loops) > self.MEASURE_POINTS:
            self.lost.setText(tr("Too many points to measure the loss here; the inlay says "
                                 "how much area the cutter rounds away."))
            return
        try:
            made = inlay.inlay(self.loops, self.tool.value(), self.gap.value(),
                               self.depth.value())
        except ValueError as e:
            self.lost.setText(str(e))
            return
        except Exception:                      # a shape manifold3d cannot read
            self.lost.setText(tr("The area the cutter rounds away cannot be measured."))
            return
        self.lost.setText(tr("The cutter rounds {lost} mm² of the shape away.")
                          .format(lost=f"{made['lost_area']:.1f}"))

    def options(self) -> dict:
        return {"tool_d": round(self.tool.value(), 6), "gap": round(self.gap.value(), 6),
                "depth": round(self.depth.value(), 6)}


class JobEstimateDialog(QDialog):
    """The "Job Estimate…" dialog: what the worksheet takes on the laser.

    Read-only. One row per layer that the beam follows, with the length of its paths, the
    number of pierces, the passes and the speed, and below them the rapid moves between the
    paths and the total. Times stand as m:ss, and as h:mm:ss from an hour onwards. A layer
    without a usable speed gets a dash instead of a time, and a raster or mill layer is only
    named under the table, since its time does not follow from the layer.
    """

    WIDTHS = (120, 70, 60, 55, 80, 60)

    def __init__(self, estimate, parent=None):
        super().__init__(parent)
        self.estimate = estimate
        self.setWindowTitle(tr("Job Estimate"))
        lay = QVBoxLayout(self)
        rows = list(estimate["layers"])
        self.table = QTableWidget(len(rows) + 2, 6)
        self.table.setHorizontalHeaderLabels(
            [tr("Layer"), tr("Length (m)"), tr("Pierces"), tr("Passes"),
             tr("Speed (mm/s)"), tr("Time")])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.NoSelection)
        self.table.setFocusPolicy(Qt.NoFocus)
        for col, width in enumerate(self.WIDTHS):
            self.table.setColumnWidth(col, width)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        for r, row in enumerate(rows):
            self._cell(r, 0, row["layer"])
            self._cell(r, 1, f'{row["length"] / 1000.0:.3f}')
            self._cell(r, 2, row["pierces"])
            self._cell(r, 3, f'{row["passes"]}×')
            self._cell(r, 4, f'{row["speed"]:g}')
            self._cell(r, 5, fmt_time(row["time"]))
        self._cell(len(rows), 0, tr("Travel"))
        self._cell(len(rows), 1, f'{estimate["travel"] / 1000.0:.3f}')
        self._cell(len(rows), 5, fmt_time(estimate["travel_time"]))
        self._cell(len(rows) + 1, 0, tr("Total"))
        self._cell(len(rows) + 1, 5, fmt_time(estimate["total"]))
        bold = self.table.item(len(rows) + 1, 0)
        font = QFont()
        font.setBold(True)
        bold.setFont(font)
        lay.addWidget(self.table)
        if estimate["skipped"]:
            lay.addWidget(note(tr("Not included: {names}.").format(
                names=", ".join(estimate["skipped"]))))
        row = QHBoxLayout()
        row.addStretch(1)
        b = QPushButton(tr("Close"))
        b.clicked.connect(self.accept)
        row.addWidget(b)
        lay.addLayout(row)

    def _cell(self, r, c, text):
        """One read-only cell of the table; the numbers line up on the right."""
        it = QTableWidgetItem(str(text))
        if c:
            it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.table.setItem(r, c, it)
