"""The panels of the Default Tray: what sits under the collapsible headers.

Entity Info, Materials, Outliner, Print Check and the Layers of the 2D worksheet.
Every panel takes the main window, reads and changes `win.doc` and is asked to
`refresh()` when the document changes; `volura/tray.py` builds the dock that holds
them.
"""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np
from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import (QColor, QFont, QIcon, QKeySequence, QPainter, QPen, QPixmap,
                           QShortcut)
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QColorDialog, QComboBox, QDialog,
                               QDialogButtonBox, QDoubleSpinBox, QFormLayout, QHBoxLayout,
                               QHeaderView, QLabel, QLineEdit, QListWidget, QListWidgetItem,
                               QMessageBox, QPushButton, QSlider, QSpinBox, QTableWidget,
                               QTableWidgetItem, QToolButton, QTreeWidget, QTreeWidgetItem,
                               QVBoxLayout, QWidget)

from . import background, laser_image, ops, seam, section, theme, tray
from .i18n import tr, tr_noop, trn
from .icons import icon
from .model import ROOT
from .vector2d import (CORNER_LABELS, CORNER_STYLES, DEFAULT_IMAGE_INTERVAL, LASER_OPS,
                       LASER_PARAMS, MILL_OPS, MILL_PARAMS, OP_LABELS, OPS, PARAM_LABELS,
                       VCARVE_PARAMS, layer_param)


def note(text):
    """An explanatory line under the fields of a dialog page."""
    label = QLabel(text)
    label.setWordWrap(True)
    return label


def swatch(color, size=16):
    """A color square with a gray border: black and white stay visible in both themes."""
    pm = QPixmap(size, size)
    pm.fill(QColor(color))
    p = QPainter(pm)
    p.setPen(QPen(QColor("#808080"), 1.0))
    p.drawRect(0, 0, size - 1, size - 1)
    p.end()
    return QIcon(pm)


# ---------------------------------------------------------------- panels

#: the colors to paint with in the Design tab, from light to dark per hue
PALETTE = (
    (tr("White"), "#f2f2f2"), (tr("Light gray"), "#c8c8c8"), (tr("Gray"), "#9a9a9a"),
    (tr("Dark gray"), "#5a5a5a"), (tr("Black"), "#2b2b2b"), (tr("Beige"), "#e8d8b0"),
    (tr("Brown"), "#8a5a33"), (tr("Pink"), "#f2a0c0"), (tr("Red"), "#d23b3b"),
    (tr("Dark red"), "#8e1f1f"), (tr("Orange"), "#f08a24"), (tr("Gold"), "#d4a52a"),
    (tr("Yellow"), "#f2c230"), (tr("Lime"), "#a6d53a"), (tr("Green"), "#3fa34d"),
    (tr("Dark green"), "#1f6b33"), (tr("Teal"), "#1f9e9a"), (tr("Cyan"), "#3cc4e0"),
    (tr("Light blue"), "#8fbfee"), (tr("Blue"), "#2f6fd6"), (tr("Navy"), "#1e3370"),
    (tr("Purple"), "#7a4bc2"), (tr("Magenta"), "#c43cb4"), (tr("Olive"), "#7d7a2e"),
)


class ColorsPanel(QWidget):
    """Tray panel "Colors" in the Design tab: the colors to paint the model with.

    One click on a color picks it and takes the paint bucket, as in SketchUp. The colors
    the model already uses come first, then a fixed palette, and *Other color…* opens the
    color dialog for anything else. Which color becomes which filament is a matter of the
    Print tab, so this panel does not number them; a color that is used ends up in the
    filaments there by itself (`select_color`).
    """

    SIZE = 26

    def __init__(self, win):
        super().__init__()
        self.win = win
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        head = QLabel(tr("Click a color, then a face or a part to paint it:"))
        head.setWordWrap(True)
        lay.addWidget(head)
        self.list = QListWidget()
        self.list.setAccessibleName(tr("Colors"))
        self.list.setViewMode(QListWidget.IconMode)
        self.list.setMovement(QListWidget.Static)
        self.list.setResizeMode(QListWidget.Adjust)
        self.list.setWrapping(True)
        self.list.setSpacing(2)
        self.list.setIconSize(QSize(self.SIZE, self.SIZE))
        self.list.setGridSize(QSize(self.SIZE + 8, self.SIZE + 8))
        self.list.setMinimumHeight(4 * (self.SIZE + 8) + 8)
        self.list.itemClicked.connect(self.pick)
        lay.addWidget(self.list)
        self.b_other = QPushButton(tr("Other color…"))
        self.b_other.setToolTip(tr("Choose any color to paint with"))
        self.b_other.clicked.connect(self.other)
        lay.addWidget(self.b_other)
        self.refresh()

    def colors(self) -> list:
        """(name, color) of the swatches: the colors of the model first, then the palette,
        every color once."""
        out, seen = [], set()
        for name, color in list(self.win.doc.materials) + list(PALETTE):
            key = str(color).lower()
            if key not in seen:
                seen.add(key)
                out.append((name, color))
        return out

    def refresh(self):
        cur = str(self.win.settings.current_color).lower()
        self.list.clear()
        for name, color in self.colors():
            it = QListWidgetItem(swatch(color, self.SIZE), "")
            it.setData(Qt.UserRole, color)
            it.setToolTip(f"{name} ({color})")
            it.setData(Qt.AccessibleTextRole, name)
            self.list.addItem(it)
            if str(color).lower() == cur:
                self.list.setCurrentItem(it)

    def pick(self, it):
        self.win.select_color(it.data(Qt.UserRole))
        self.win.set_tool("paint")

    def other(self):
        c = QColorDialog.getColor(QColor(self.win.settings.current_color), self,
                                  tr("Color to paint with"))
        if not c.isValid():
            return
        self.win.select_color(c.name())
        self.win.set_tool("paint")
        self.refresh()


class MaterialsPanel(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        head = QLabel(tr("Filaments (the colors you use get filament 1, 2, 3… in this order):"))
        head.setWordWrap(True)
        lay.addWidget(head)
        self.list = QListWidget()
        self.list.setAccessibleName(tr("Filaments"))
        self.list.setIconSize(QSize(22, 22))
        self.list.itemClicked.connect(self.pick)
        self.list.itemDoubleClicked.connect(lambda it: self.edit())
        lay.addWidget(self.list)
        row = QHBoxLayout()
        for text, fn in ((tr("New"), self.add), (tr("Edit"), self.edit), (tr("Remove"), self.remove)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        lay.addLayout(row)
        self.refresh()

    def refresh(self):
        doc = self.win.doc
        self.list.clear()
        cur = self.win.settings.current_color.lower()
        for i, (name, color) in enumerate(doc.materials, 1):
            it = QListWidgetItem(swatch(color, 22), f"{i}: {name}")
            it.setData(Qt.UserRole, color)
            self.list.addItem(it)
            if color.lower() == cur:
                self.list.setCurrentItem(it)

    def pick(self, it):
        self.win.settings.current_color = it.data(Qt.UserRole)
        self.win.set_tool("paint")

    def add(self):
        c = QColorDialog.getColor(QColor("#888888"), self, tr("New filament color"))
        if not c.isValid():
            return
        doc = self.win.doc
        doc.checkpoint()
        doc.materials.append([tr("Color {n}").format(n=len(doc.materials) + 1), c.name()])
        self.win.settings.current_color = c.name()
        doc.notify()

    def edit(self):
        row = self.list.currentRow()
        doc = self.win.doc
        if row < 0:
            return
        name, color = doc.materials[row]
        dlg = QDialog(self)
        dlg.setWindowTitle(tr("Edit Filament"))
        form = QFormLayout(dlg)
        ed = QLineEdit(name)
        btn = QPushButton()
        state = {"color": color}
        btn.setIcon(swatch(color, 20))
        btn.setText(color)

        def choose():
            c = QColorDialog.getColor(QColor(state["color"]), dlg)
            if c.isValid():
                state["color"] = c.name()
                btn.setIcon(swatch(c.name(), 20))
                btn.setText(c.name())
        btn.clicked.connect(choose)
        form.addRow(tr("Name"), ed)
        form.addRow(tr("Color"), btn)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        form.addRow(bb)
        if dlg.exec() != QDialog.Accepted:
            return
        doc.checkpoint()
        new = state["color"]
        doc.materials[row] = [ed.text() or name, new]
        if new.lower() != color.lower():
            for g in doc.groups:
                if g.color.lower() == color.lower():
                    g.color = new
            for ents in [doc.root] + [g.ents for g in doc.groups]:
                for f, face in list(ents.F.items()):
                    if face.color and face.color.lower() == color.lower():
                        ents.set_face_color(f, new)
            if self.win.settings.current_color.lower() == color.lower():
                self.win.settings.current_color = new
        doc.notify()

    def remove(self):
        row = self.list.currentRow()
        doc = self.win.doc
        if row < 0 or len(doc.materials) <= 1:
            return
        doc.checkpoint()
        doc.materials.pop(row)
        doc.notify()


# Entity Info checks a group with fewer faces than this right away; a bigger one (an
# imported scan) in the background, so selecting it does not freeze the window.
PART_INFO_BACKGROUND_FACES = 5000

#: behind the name of a part that slices with settings of its own, in the Outliner and in the
#: header of the section that holds those settings in Entity Info
OWN_MARKER = " ⚙"

#: The slice settings a single part can have on its own, in the order Entity Info shows them: the
#: CuraEngine key, the label of the row, and for a number the field with its range, its step, its
#: decimals, its suffix and what the row starts with when you switch it on and the part has no
#: value of its own yet. That last one is either a number or the setting the slice dialog last used
#: for the whole print, with the fallback the part gets when that was never filled in; four layers
#: is the 0.8 mm skin a plain print has of a 0.2 mm layer.
PART_SLICE_SETTINGS = (
    {"key": "infill_sparse_density", "label": tr_noop("Infill"),
     "spin": (0.0, 100.0, 1.0, 0), "suffix": " %", "start": ("slice_infill", 20.0)},
    {"key": "infill_pattern", "label": tr_noop("Infill pattern")},
    {"key": "wall_line_count", "label": tr_noop("Wall lines"),
     "spin": (0.0, 100.0, 1.0, 0), "start": ("slice_walls", 2.0)},
    {"key": "top_layers", "label": tr_noop("Top layers"),
     "spin": (0.0, 1000.0, 1.0, 0), "start": 4.0},
    {"key": "bottom_layers", "label": tr_noop("Bottom layers"),
     "spin": (0.0, 1000.0, 1.0, 0), "start": 4.0},
    {"key": "material_flow", "label": tr_noop("Flow"),
     "spin": (10.0, 400.0, 0.5, 1), "suffix": " %", "start": 100.0},
)


def own_slice_settings(g) -> dict:
    """The slice settings the group `g` carries on its own, as `ops.parts` hands them to the slice.

    Kept in `g.meta["mesh_settings"]` under their CuraEngine key; anything in there that this panel
    does not show - the flow a flow rate test wrote, a setting an imported file brought along -
    simply stays."""
    got = g.meta.get("mesh_settings") if isinstance(g.meta, dict) else None
    return dict(got) if isinstance(got, dict) else {}


def own_slice_value(field):
    """The value of one field of the Slice Settings section, the way CuraEngine wants it: a count
    is a whole number, a pattern is the name of the pattern, the rest is a number."""
    if isinstance(field, QComboBox):
        return field.currentData()
    return int(round(field.value())) if field.decimals() == 0 else float(field.value())


def outliner_text(name, own) -> str:
    """The name of a part in the Outliner: with a gear behind it when it slices on its own."""
    return name + (OWN_MARKER if own else "")


def outliner_name(text) -> str:
    """The name of a part from the text the Outliner shows it with, gear and all."""
    return text[:-len(OWN_MARKER)] if text.endswith(OWN_MARKER) else text


class EntityInfoPanel(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        self.lay = QVBoxLayout(self)
        self.lay.setContentsMargins(6, 6, 6, 6)
        self.lay.addStretch(1)
        self.body = None
        self._slice_open = False      # the Slice Settings section stays as the user left it
        self._part_cache = {}           # id(ents) -> (ents, version, (name, color), summary)
        self._part_pending = set()      # (id(ents), version, (name, color)) being checked

    def refresh(self):
        if self.body is not None:
            self.lay.removeWidget(self.body)
            self.body.hide()
            self.body.deleteLater()
        self.body = QWidget()
        form = QFormLayout(self.body)
        form.setContentsMargins(0, 0, 0, 0)
        doc = self.win.doc
        if getattr(self.win, "mode", "3d") == "2d":
            self._sheet_form(form)
            self.lay.insertWidget(0, self.body)
            return
        sel = doc.selection
        groups = doc.selected_groups()
        faces = [(c, i) for k, c, i in sel if k == "f"]
        edges = [(c, i) for k, c, i in sel if k == "e"]
        guides = [(c, i) for k, c, i in sel if k == "guide"]
        if doc.active != ROOT and doc.group(doc.active):
            form.addRow(QLabel(tr("<i>Editing: {name}</i>").format(name=doc.group(doc.active).name)))
        if not sel:
            form.addRow(QLabel(tr("<b>No selection</b>")))
            form.addRow(tr("Groups"), QLabel(str(len(doc.groups))))
            form.addRow(tr("Loose faces"), QLabel(str(len(doc.root.F))))
            form.addRow(tr("Loose edges"), QLabel(str(len(doc.root.E))))
            form.addRow(tr("Guides"), QLabel(str(len(doc.guides))))
        elif len(sel) == 1 and groups:
            self._group_form(form, groups[0])
        elif len(sel) == 1 and guides:
            g = doc.guide(guides[0][1])
            if g is not None:
                form.addRow(QLabel(tr("<b>Guide</b>") if g.is_line else tr("<b>Guide Point</b>")))
                form.addRow(tr("Point"), QLabel(f"{g.point[0]:.2f}, {g.point[1]:.2f}, {g.point[2]:.2f} mm"))
                if g.is_line:
                    d = g.direction
                    form.addRow(tr("Direction"), QLabel(f"{d[0]:.3f}, {d[1]:.3f}, {d[2]:.3f}"))
        elif len(sel) == 1 and faces:
            c, f = faces[0]
            ents = doc.ents(c)
            tri, _ = ents.face_triangles(f)
            area = float(np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum() / 2)
            form.addRow(QLabel(tr("<b>Face</b>")))
            form.addRow(tr("Area"), QLabel(f"{area:.2f} mm²"))
            form.addRow(tr("Color"), QLabel(ents.F[f].color or tr("default")))
        elif len(sel) == 1 and edges:
            c, e = edges[0]
            ents = doc.ents(c)
            A, B = ents.edge_points(e)
            form.addRow(QLabel(tr("<b>Edge</b>")))
            form.addRow(tr("Length"), QLabel(f"{np.linalg.norm(B - A):.3f} mm"))
            form.addRow(tr("Faces"), QLabel(str(len(ents.e2f.get(e, ())))))
            form.addRow(tr("Softened"), QLabel(tr("yes") if e in ents.soft else tr("no")))
        else:
            form.addRow(QLabel(tr("<b>{count} items selected</b>").format(count=len(sel))))
            form.addRow(tr("Groups"), QLabel(str(len(groups))))
            form.addRow(tr("Faces"), QLabel(str(len(faces))))
            form.addRow(tr("Edges"), QLabel(str(len(edges))))
            if guides:
                form.addRow(tr("Guides"), QLabel(str(len(guides))))
            bb = ops.selection_bbox(doc)
            if bb is not None:
                d = bb[1] - bb[0]
                form.addRow(tr("Dimensions"), QLabel(f"{d[0]:.2f} × {d[1]:.2f} × {d[2]:.2f} mm"))
            if len(groups) > 1:
                self._totals_form(form, groups)
        self.lay.insertWidget(0, self.body)

    def _sheet_form(self, form):
        """Entity Info on the worksheet: the selected outlines and the sheet."""
        sheet = self.win.doc.sheet
        sel = self.win.sheet_view.selected_paths()
        paths = sel or sheet.paths
        if sel:
            form.addRow(QLabel(tr("<b>1 outline selected</b>") if len(sel) == 1
                               else tr("<b>{count} outlines selected</b>").format(count=len(sel))))
        else:
            form.addRow(QLabel(tr("<b>No selection</b>")))
            form.addRow(tr("Outlines"), QLabel(str(len(sheet.paths))))
        layers = sorted({p.layer for p in paths})
        if sel and len(layers) == 1:
            lay = sheet.layers.get(layers[0])
            op = OP_LABELS.get(lay.op, lay.op) if lay else ""
            form.addRow(tr("Layer"), QLabel(f"{layers[0]} ({op})" if op else layers[0]))
        elif layers:
            form.addRow(tr("Layers"), QLabel(str(len(layers))))
        if sel:
            closed = sum(1 for p in sel if p.closed)
            form.addRow(tr("Closed"), QLabel(tr("{closed} of {total}").format(closed=closed,
                                                                            total=len(sel))))
            pts = [p.pts for p in sel if len(p.pts)]
            if pts:
                P = np.vstack(pts)
                lo, hi = P.min(axis=0), P.max(axis=0)
                form.addRow(tr("Dimensions"), QLabel(f"{hi[0] - lo[0]:.2f} × {hi[1] - lo[1]:.2f} mm"))
                form.addRow(tr("Position"), QLabel(f"{lo[0]:.2f}, {lo[1]:.2f} mm"))
        form.addRow(QLabel(tr("<b>Sheet</b>")))
        if sheet.sheet_w and sheet.sheet_h:
            form.addRow(tr("Size"), QLabel(f"{sheet.sheet_w:g} × {sheet.sheet_h:g} mm"))
            form.addRow(tr("Count"), QLabel(str(int(sheet.sheet_count or 1))))
        else:
            form.addRow(tr("Size"), QLabel(tr("not set")))
        form.addRow(tr("Thickness"), QLabel(f"{sheet.sheet_thickness:g} mm" if sheet.sheet_thickness
                                            else tr("not set")))

    def _group_form(self, form, g):
        doc = self.win.doc
        role = ops.group_role(g)             # junk in a file reads as a printed part
        form.addRow(QLabel(tr("<b>Group (printable part)</b>") if role == ops.ROLE_PART else
                           tr("<b>Group ({role})</b>").format(role=tr(ops.ROLE_LABELS[role]))))
        name = QLineEdit(g.name)

        def rename():
            if name.text() and name.text() != g.name:
                self._apply(lambda: setattr(doc.group(g.id), "name", name.text()))
        name.editingFinished.connect(rename)
        form.addRow(tr("Name"), name)
        combo = QComboBox()
        idx = -1
        for i, (mname, color) in enumerate(doc.materials):
            combo.addItem(swatch(color), f"{i + 1}: {mname}", color)
            if color.lower() == g.color.lower():
                idx = i
        if idx < 0:
            combo.addItem(swatch(g.color), g.color, g.color)
            idx = combo.count() - 1
        combo.setCurrentIndex(idx)

        def recolor(i):
            c = combo.itemData(i)
            if c and c.lower() != g.color.lower():
                self._apply(lambda: setattr(doc.group(g.id), "color", c))
        combo.currentIndexChanged.connect(recolor)
        form.addRow(tr("Filament"), combo)
        # what the group is in the print; a support volume is no part: the slicer only looks at the
        # settings of its role (see `ops.ROLE_SETTINGS`) and exports nothing of it
        roles = QComboBox()
        for value in ops.ROLES:
            roles.addItem(tr(ops.ROLE_LABELS[value]), value)
        roles.setCurrentIndex(max(0, roles.findData(role)))
        roles.setToolTip(tr("Part: this group prints. Support blocker: the support of the print may "
                            "not come in this volume. Support enforcer: this volume becomes support, "
                            "also when the print has support switched off. Modifier volume: the "
                            "parts inside this volume slice with its Slice Settings."))

        def retype(i):
            group, value = doc.group(g.id), roles.itemData(i)
            if group is not None and value and value != ops.group_role(group):
                self._apply(lambda: ops.set_group_role(group, value))
        roles.currentIndexChanged.connect(retype)
        form.addRow(tr("Role"), roles)
        if role == ops.ROLE_MODIFIER:
            form.addRow(note(tr("Not printed: the parts inside it slice with its Slice Settings.")))
        bb = g.bbox()
        if bb is None:
            return
        lo, hi = bb
        size = hi - lo
        spins = []
        for label, v in zip((tr("Width (X)"), tr("Depth (Y)"), tr("Height (Z)")), size):
            sp = QDoubleSpinBox()
            sp.setRange(0.01, 100000)
            sp.setDecimals(2)
            sp.setSuffix(" mm")
            sp.setValue(v)
            spins.append(sp)
            form.addRow(label, sp)
        lock = QCheckBox(tr("Keep proportions"))
        lock.setChecked(True)
        form.addRow(lock)

        def resize(changed):
            new = np.array([s.value() for s in spins])
            if np.allclose(new, size, atol=1e-3):
                return
            if lock.isChecked() and size[changed] > 1e-9:
                new = size * (new[changed] / size[changed])
            self._apply(lambda: ops.resize_group(doc, doc.group(g.id), new))
        for i, sp in enumerate(spins):
            sp.editingFinished.connect(lambda i=i: resize(i))
        form.addRow(tr("Position"), QLabel(", ".join(f"{round(v, 2) + 0.0:.2f}" for v in lo) + " mm"))
        form.addRow(tr("Seam"), QLabel(tr(seam.label_of(seam.seam_of(g)[0]))))
        summary = self._summary(g)
        if summary is None:
            form.addRow(tr("Printable"), QLabel(tr("Calculating…")))
        else:
            self._part_rows(form, summary)
        self._slice_section(form, g)

    def _slice_section(self, form, g):
        """The collapsible Slice Settings section: the settings this part slices with on its own.

        A row is a check box with a CuraEngine setting behind it: off, the part takes what the print
        uses; on, this part alone gets the value of the field. `g.meta["mesh_settings"]` keeps them
        under their CuraEngine key, which is what the slice hands to CuraEngine for that one mesh
        (see `slicer.per_mesh_settings`), so a flow rate test writes the same rows it reads.
        """
        got = own_slice_settings(g)
        body = QWidget()
        rows = QFormLayout(body)
        rows.setContentsMargins(14, 4, 0, 4)
        rows.setSpacing(4)
        tip = tr("Off: this part slices with the settings of the print. On: this part alone.")
        for spec in PART_SLICE_SETTINGS:
            key = spec["key"]
            check = QCheckBox(tr(spec["label"]))
            field = self._slice_field(spec, got.get(key), self.win.settings)
            check.setChecked(key in got)         # before the signals are connected
            check.setToolTip(tip)
            field.setEnabled(check.isChecked())
            check.toggled.connect(lambda on, f=field: f.setEnabled(on))
            check.toggled.connect(lambda on, k=key, f=field: self._own_setting(g, k, on, f))
            if isinstance(field, QComboBox):
                field.currentIndexChanged.connect(
                    lambda _i, k=key, c=check, f=field: self._own_setting(g, k, c.isChecked(), f))
            else:
                field.editingFinished.connect(
                    lambda k=key, c=check, f=field: self._own_setting(g, k, c.isChecked(), f))
            rows.addRow(check, field)
        rows.addRow(note(tr("A part that has none of these slices with the settings of the print; "
                            "here a single part gets values of its own.")))
        head = tray.TraySection(tr("Slice Settings") + (OWN_MARKER if got else ""),
                                body, self._slice_open)
        head.header.setStyleSheet(tray.header_style())
        head.toggled.connect(self._slice_shown)
        form.addRow(head)

    def _slice_shown(self, _title, is_open):
        """The section is remembered open or closed across the refreshes of the panel."""
        self._slice_open = is_open

    def _slice_field(self, spec, value, settings):
        """The field of one slice setting: a choice for a pattern, a number for the rest, with the
        value of the part or what the row starts with when the part has none."""
        if "spin" not in spec:
            from . import slice_dialog as sd        # the dialog builds on this module
            field = QComboBox()
            for label, kind in sd.INFILL_PATTERNS[1:]:     # the profile's own is no value here
                field.addItem(tr(label), kind)
            field.setCurrentIndex(max(0, field.findData(value)))
            return field
        lo, hi, step, decimals = spec["spin"]
        field = QDoubleSpinBox()
        field.setRange(lo, hi)
        field.setSingleStep(step)
        field.setDecimals(decimals)
        field.setSuffix(spec.get("suffix", ""))
        start = spec["start"]
        start = start if not isinstance(start, tuple) \
            else (getattr(settings, start[0], 0) or start[1])
        try:
            field.setValue(float(start if value is None else value))
        except (TypeError, ValueError):
            field.setValue(float(start))     # a file can hold anything under a key
        return field

    def _own_setting(self, g, key, on, field):
        """Write one row of the Slice Settings section: on it holds the value of the field, off the
        setting is gone again. A part that ends up with nothing leaves no empty dict behind, so the
        Outliner and the slice see it as a part that never had a setting."""
        doc = self.win.doc
        group = doc.group(g.id)
        if group is None:                 # the part is gone; the panel refreshes anyway
            return
        was = own_slice_settings(group)
        now = dict(was)
        if on:
            now[key] = own_slice_value(field)
        else:
            now.pop(key, None)
        if now == was:
            return

        def change(group=group, keep=now):
            if keep:
                group.meta["mesh_settings"] = keep
            else:
                group.meta.pop("mesh_settings", None)
        self._apply(change)

    def _summary(self, g):
        """``(volume, surface, problem)`` of the group `g`, from the cache or checked now.

        None means the group is too big to check on the GUI thread: the check runs in the
        background and refreshes the panel when it is done."""
        ents, version, key = g.ents, g.ents.version, (g.name, g.color)
        cached = self._part_cache.get(id(ents))
        if cached is not None and cached[0] is ents and cached[1:3] == (version, key):
            return cached[3]
        if len(ents.F) < PART_INFO_BACKGROUND_FACES:
            summary = ops.part_summary(g.name, g.color, ents)
            self._remember_part(ents, version, key, summary)
            return summary
        # a big group: the check triangulates every face, seconds on an imported scan, so
        # it runs in a worker process and the panel is refreshed when it is done
        if (id(ents), version, key) in self._part_pending:
            return None                    # already on its way
        self._part_pending.add((id(ents), version, key))
        body, name, color = self.body, g.name, g.color

        def task(report):
            return ops.part_summary(name, color, ents, pool=True)

        def finish():
            self._part_pending.discard((id(ents), version, key))

        def done(summary):
            finish()
            if ents.version != version:
                return                   # edited meanwhile: a newer refresh follows
            self._remember_part(ents, version, key, summary)
            if background.alive(self.body) and not self.body.isHidden():
                self.refresh()           # shows it now, if this group is still selected

        background.run(None, task, text=tr("Calculating…"), can_cancel=False,
                       show_dialog=False, on_done=done, on_error=lambda e: finish())
        return None

    def remember_part(self, g, summary):
        """The Entity Info check of `g` as a background task already made it (an import,
        a simplify), so selecting the group needs no second check."""
        self._remember_part(g.ents, g.ents.version, (g.name, g.color), summary)

    def _remember_part(self, ents, version, key, summary):
        self._part_cache[id(ents)] = (ents, version, key, summary)
        while len(self._part_cache) > 16:          # it holds the geometry: only a few
            del self._part_cache[next(iter(self._part_cache))]

    def _part_rows(self, form, summary):
        """Volume, surface, filament and whether the group prints, as `summary` gives them."""
        vol, area, problem = summary
        if problem is None:
            form.addRow(tr("Volume"), QLabel(f"{vol / 1000:.3f} cm³"))
            form.addRow(tr("Surface"), QLabel(f"{area / 100:.2f} cm²"))
            self._filament_rows(form, [(vol, area)])
            ok = QLabel(tr("✔ closed volume (solid)"))
            ok.setStyleSheet(f"color: {theme.color('ok')}; font-weight: bold;")
        else:
            ok = QLabel(f"✖ {problem}")
            ok.setStyleSheet(f"color: {theme.color('error')}; font-weight: bold;")
            ok.setWordWrap(True)
        form.addRow(tr("Printable"), ok)

    def _filament_rows(self, form, parts):
        """The weight and the filament a print of ``[(volume, area)]`` parts takes here.

        The rows show what a slicer lays down with the walls and the infill of the
        Printer Setup page; every part gets its own skin. The weight of a solid print
        stays under it, small, because that is the most these parts can use."""
        s = self.win.settings
        vol = sum(v for v, _ in parts)
        print_vol = sum(ops.print_volume(v, a, s.print_shell, s.print_infill / 100.0)
                        for v, a in parts)
        solid = ops.filament_use(vol, s.filament_density, s.filament_diameter, s.filament_price)
        grams, metres, cost = ops.filament_use(print_vol, s.filament_density,
                                               s.filament_diameter, s.filament_price)
        weight = QLabel(f"≈ {grams:.1f} g ({tr(s.filament_material)}, "
                        f"{tr('{n} % infill').format(n=s.print_infill)})"
                        f"<br><span style='font-size: small; color:{theme.color('muted')}'>"
                        f"{tr('solid')}: {solid[0]:.1f} g</span>")
        weight.setTextFormat(Qt.RichText)
        form.addRow(tr("Weight"), weight)
        form.addRow(tr("Filament"), QLabel(f"≈ {metres:.2f} m · {cost:.2f}"))

    def _totals_form(self, form, groups):
        """What a whole print job takes: the volume, weight, filament and cost of all the
        closed groups of the selection together."""
        summaries = [self._summary(g) for g in groups]
        if any(s is None for s in summaries):
            form.addRow(tr("Total volume"), QLabel(tr("Calculating…")))
            return
        closed = [s for s in summaries if s[2] is None]
        skipped = len(summaries) - len(closed)
        vol = sum(s[0] for s in closed)
        form.addRow(tr("Total volume"), QLabel(f"{vol / 1000:.3f} cm³"))
        if closed:
            self._filament_rows(form, [(s[0], s[1]) for s in closed])
        if skipped:
            text = trn("{n} part is not closed", "{n} parts are not closed", skipped)
            form.addRow(tr("Not counted"), QLabel(text.format(n=skipped)))

    def _apply(self, fn):
        doc = self.win.doc
        doc.checkpoint()
        fn()
        QTimer.singleShot(0, doc.notify)


class OutlinerPanel(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        self.list = QListWidget()
        self.list.setAccessibleName(tr("Parts of the model"))
        self.list.setSelectionMode(QListWidget.ExtendedSelection)
        self.list.itemSelectionChanged.connect(self.on_select)
        self.list.itemChanged.connect(self.on_changed)
        self.list.itemDoubleClicked.connect(self.on_double)
        lay.addWidget(self.list)
        self._updating = False

    def refresh(self):
        self._updating = True
        doc = self.win.doc
        self.list.clear()
        sel = {i for k, _, i in doc.selection if k == "g"}
        for g in doc.groups:
            own = own_slice_settings(g)
            it = QListWidgetItem(swatch(g.color), outliner_text(g.name, bool(own)))
            it.setData(Qt.UserRole, g.id)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable | Qt.ItemIsEditable)
            it.setCheckState(Qt.Checked if g.visible else Qt.Unchecked)
            if own:
                it.setToolTip(tr("Slices with settings of its own"))
            self.list.addItem(it)
            it.setSelected(g.id in sel)
        if doc.root.F or doc.root.E:
            it = QListWidgetItem(tr("Loose geometry ({n} faces)").format(n=len(doc.root.F)))
            it.setData(Qt.UserRole, None)
            it.setFlags(it.flags() & ~Qt.ItemIsSelectable)
            self.list.addItem(it)
        self._updating = False

    def on_select(self):
        if self._updating:
            return
        doc = self.win.doc
        if doc.active != ROOT:
            return
        ids = [it.data(Qt.UserRole) for it in self.list.selectedItems() if it.data(Qt.UserRole)]
        keep = [s for s in doc.selection if s[0] != "g"]
        doc.set_selection(keep + [("g", i, i) for i in ids])

    def on_double(self, it):
        gid = it.data(Qt.UserRole)
        if gid and not self.win.doc.enter_group(gid):
            self.win.warn_locked()      # a locked group does not open

    def on_changed(self, it):
        if self._updating:
            return
        doc = self.win.doc
        g = doc.group(it.data(Qt.UserRole)) if it.data(Qt.UserRole) else None
        if g is None:
            return
        vis = it.checkState() == Qt.Checked
        name = outliner_name(it.text())         # the gear behind it is not part of the name
        if vis != g.visible or name != g.name:
            doc.checkpoint()
            g.visible = vis
            g.name = name or g.name
            QTimer.singleShot(0, doc.notify)


class PrintCheckPanel(QWidget):
    """Tray panel "Print Check": why something is not a valid volume (Solid Inspector).

    One row per part with its problems underneath, one row per spot: every hole, every
    chain of loose edges, every patch of reversed faces on its own (`ops.spots`). Clicking a
    spot selects the geometry involved and marks it red in the viewport; double clicking
    zooms on it. Previous and Next walk through the spots one by one and zoom on each, and
    Repair tries to close or clean the spot that is shown (`ops.repair_spot`)."""

    def __init__(self, win):
        super().__init__()
        self.win = win
        self.problems = []
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(4)
        self.tree = QTreeWidget()
        self.tree.setAccessibleName(tr("Problems of the parts"))
        self.tree.setHeaderHidden(True)
        self.tree.setUniformRowHeights(True)
        self.tree.currentItemChanged.connect(self.on_current)
        self.tree.itemDoubleClicked.connect(self.on_double)
        lay.addWidget(self.tree, 1)
        walk = QHBoxLayout()
        self.b_prev = QPushButton(tr("◀ Previous"))
        self.b_prev.setToolTip(tr("Show the previous spot (Shift+F3)"))
        self.b_prev.clicked.connect(lambda: self.step(-1))
        self.where = QLabel("")
        self.where.setAlignment(Qt.AlignCenter)
        self.b_next = QPushButton(tr("Next ▶"))
        self.b_next.setToolTip(tr("Show the next spot (F3)"))
        self.b_next.clicked.connect(lambda: self.step(1))
        walk.addWidget(self.b_prev)
        walk.addWidget(self.where, 1)
        walk.addWidget(self.b_next)
        lay.addLayout(walk)
        row = QHBoxLayout()
        self.b_check = QPushButton(tr("Check"))
        self.b_check.clicked.connect(self.refresh)
        self.b_spot = QPushButton(tr("Repair"))
        self.b_spot.setToolTip(tr("Try to close or clean the spot that is shown"))
        self.b_spot.clicked.connect(self.repair_current)
        self.b_fix = QPushButton(tr("Repair All"))
        self.b_fix.clicked.connect(self.repair)
        row.addWidget(self.b_check)
        row.addWidget(self.b_spot)
        row.addWidget(self.b_fix)
        lay.addLayout(row)
        for key, step in (("F3", 1), ("Shift+F3", -1)):
            sc = QShortcut(QKeySequence(key), self, context=Qt.WidgetWithChildrenShortcut)
            sc.activated.connect(lambda s=step: self.step(s))
        self.rows = []
        self._walk_buttons()
        self.summary = QLabel(tr("Click Check to test every part for a closed volume."))
        self.summary.setWordWrap(True)
        lay.addWidget(self.summary)

    # ------------------------------------------------------------ checking
    def refresh(self, checked=False):
        self.problems = ops.spots(self.win.doc)
        self.rows = [None] * len(self.problems)
        by_part, order = {}, []
        for n, p in enumerate(self.problems):
            key = (p.ctx, p.part)
            if key not in by_part:
                by_part[key] = []
                order.append(key)
            by_part[key].append(n)
        self.tree.blockSignals(True)
        self.tree.clear()
        for key in order:
            head = QTreeWidgetItem([f"{key[1]}  ({len(by_part[key])})"])
            head.setForeground(0, theme.qcolor("error"))
            self.tree.addTopLevelItem(head)
            for n in by_part[key]:
                p = self.problems[n]
                it = QTreeWidgetItem([p.text()])
                it.setData(0, Qt.UserRole, n)
                it.setToolTip(0, tr("{kind}: {detail}\n{faces} faces, {edges} edges").format(
                    kind=p.kind, detail=p.detail, faces=len(p.faces), edges=len(p.edges)))
                head.addChild(it)
                self.rows[n] = it
            head.setExpanded(True)
        if not order:
            ok = QTreeWidgetItem([tr("✔ every part is a closed volume")])
            ok.setForeground(0, theme.qcolor("ok"))
            self.tree.addTopLevelItem(ok)
        self.tree.blockSignals(False)
        if order:
            bad = len({p.part for p in self.problems})
            self.summary.setText(trn("{count} part with problems. Click a problem to see it; "
                                     "double-click zooms to it.",
                                     "{count} parts with problems. Click a problem to see it; "
                                     "double-click zooms to it.", bad).format(count=bad))
        else:
            self.summary.setText(tr("All parts are closed volumes and can be printed."))
        self.win.view.problem_items = []
        self.win.view.update()
        self._walk_buttons()

    # ------------------------------------------------------------ one spot at a time
    def current(self):
        """The index of the spot that is shown, or -1."""
        n = None if self.tree.currentItem() is None else self.tree.currentItem().data(
            0, Qt.UserRole)
        return n if isinstance(n, int) and 0 <= n < len(self.problems) else -1

    def _walk_buttons(self):
        have = bool(self.problems)
        for b in (self.b_prev, self.b_next, self.b_spot):
            b.setEnabled(have)
        n = self.current()
        if not have:
            self.where.setText("")
        elif n < 0:
            self.where.setText(trn("{count} spot", "{count} spots",
                                   len(self.problems)).format(count=len(self.problems)))
        else:
            self.where.setText(tr("Spot {n} of {count}").format(n=n + 1,
                                                                count=len(self.problems)))

    def show_spot(self, n):
        """Select spot `n`, mark it red and zoom on it with some of the part around it."""
        if not self.problems:
            return
        n %= len(self.problems)
        self.tree.setCurrentItem(self.rows[n])
        self.tree.scrollToItem(self.rows[n])
        spot = self.problems[n]
        ents = self.win.doc.ents(spot.ctx)
        bb = None if ents is None else ents.bbox()
        size = 0.0 if bb is None else 0.2 * float(np.linalg.norm(bb[1] - bb[0]))
        self.win.view.zoom_items(spot.items(), at_least=size)
        self._walk_buttons()

    def step(self, direction=1):
        """Previous / Next: the spot before or after the one shown, round the list."""
        if not self.problems:
            return
        n = self.current()
        if n < 0:
            n = 0 if direction > 0 else len(self.problems) - 1
        else:
            n += direction
        self.show_spot(n)

    def repair_current(self, checked=False):
        """Repair: try to close or clean the spot that is shown, then show the next one."""
        n = self.current()
        if n < 0:
            if not self.problems:
                return
            n = 0
        ok = ops.repair_spot(self.win.doc, self.problems[n])
        self.refresh()
        self.win.hint.setText(tr("Spot repaired (Undo reverts it).") if ok
                              else tr("This spot could not be repaired automatically."))
        if self.problems:
            self.show_spot(min(n, len(self.problems) - 1) if ok else n)

    def repair(self, checked=False):
        """Repair All: one undo step that closes and orients the parts."""
        fixed = ops.repair_all(self.win.doc)
        self.refresh()
        self.win.hint.setText(tr("Print Check: parts repaired (Undo reverts it).")
                              if fixed else tr("Print Check: there was nothing to repair."))

    # ------------------------------------------------------------ picking
    def _problem(self, it):
        n = None if it is None else it.data(0, Qt.UserRole)
        if n is None or n >= len(self.problems):
            return None
        return self.problems[n]

    def on_current(self, cur, prev=None):
        p = self._problem(cur)
        if p is None:
            self.win.view.problem_items = []
            self.win.view.update()
            return
        items = p.items()
        self.win.view.problem_items = items
        self.win.doc.set_selection(items)
        self.win.view.update()
        self._walk_buttons()

    def on_double(self, it, column=0):
        p = self._problem(it)
        if p is None:
            return
        items = p.items()
        self.win.view.problem_items = items
        self.win.doc.set_selection(items)
        self.win.view.zoom_items(items)

    def clear_marks(self):
        self.win.view.problem_items = []


# ---------------------------------------------------------------- layers of the 2D worksheet

class LayerParamsDialog(QDialog):
    """The "Layer settings" dialog: what the machine should do with that layer.

    A laser layer gets power, speed, number of passes and the kerf; a mill layer the
    tool diameter, the depth, the step depth, the stepover and the corner relief for the
    inside corners, and the feed, the plunge feed and the revolutions of the spindle the
    G-code runs on. The values are stored in `Layer.params` and so travel along in
    the file and in the SVG export.
    """

    SUFFIX = {"power": " %", "stepover": " %", "speed": " mm/s",
              "feed": " mm/min", "plunge": " mm/min", "rpm": " rpm"}

    def __init__(self, layer, parent=None):
        super().__init__(parent)
        self.layer = layer
        self.op = getattr(layer, "op", "cut")
        self.fields = {}
        self.setWindowTitle(tr("Settings of Layer {name}").format(name=layer.name))
        form = QFormLayout(self)
        form.addRow(QLabel(tr("Operation: {op}").format(op=OP_LABELS.get(self.op, self.op))))
        keys = (LASER_PARAMS if self.op in LASER_OPS
                else VCARVE_PARAMS if self.op == "vcarve"
                else MILL_PARAMS if self.op in MILL_OPS else ())
        for key, default in keys:
            value = layer_param(layer, key, default)
            if key == "passes":
                w = QSpinBox()
                w.setRange(1, 50)
                w.setSuffix("×")
                w.setValue(int(value))
            elif key == "corner":
                w = QComboBox()
                for style in CORNER_STYLES:
                    w.addItem(CORNER_LABELS[style], style)
                w.setCurrentIndex(max(0, list(CORNER_STYLES).index(
                    value if value in CORNER_STYLES else "none")))
            elif key == "angle":
                w = QDoubleSpinBox()
                w.setDecimals(1)
                w.setRange(20.0, 150.0)
                w.setSingleStep(5.0)
                w.setSuffix(" °")
                w.setValue(float(value))
            elif key in ("feed", "plunge"):
                w = QDoubleSpinBox()
                w.setDecimals(0)
                w.setRange(1.0, 20000.0)
                w.setSingleStep(50.0)
                w.setSuffix(self.SUFFIX[key])
                w.setValue(float(value))
            elif key == "rpm":
                w = QSpinBox()
                w.setRange(0, 60000)
                w.setSingleStep(500)
                w.setSuffix(self.SUFFIX[key])
                w.setValue(int(round(float(value))))
            else:
                w = QDoubleSpinBox()
                w.setDecimals(3)
                w.setRange(0.0, 100000.0)
                w.setSingleStep(0.05 if key in ("kerf", "tool_d", "step_depth", "depth",
                                                "tip_d") else 1.0)
                w.setSuffix(self.SUFFIX.get(key, " mm"))
                w.setValue(float(value))
            w.setToolTip(PARAM_LABELS.get(key, key))
            form.addRow(PARAM_LABELS.get(key, key), w)
            self.fields[key] = w
        if self.op == "raster":
            self._raster_rows(form)
        if not keys:
            form.addRow(note(tr("This layer is for information only and is not exported.")))
        elif self.op == "vcarve":
            form.addRow(note(tr("The V-bit carves the closed shapes: the depth follows the "
                                "width of the shape, up to the maximum depth, and a flat "
                                "pocket clears the bottom where the shape is wider than "
                                "the cone.")))
        elif self.op in MILL_OPS:
            form.addRow(note(tr("The compensation shifts the outline sideways by half the tool "
                                "diameter. A pocket runs concentric paths with the stepover until "
                                "the area is cleared. A corner relief gives the cutter room in the "
                                "inside corners.")))
        else:
            form.addRow(note(tr("The kerf compensation moves outer edges out by half the kerf and "
                                "makes holes smaller by the same amount, so the part has the drawn "
                                "size after cutting.")))
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        form.addRow(bb)

    def _raster_rows(self, form):
        """A raster layer also says what a pixel of a picture becomes and how far the
        rows of the engraving are apart."""
        mode = QComboBox()
        for key, label in laser_image.MODES:
            mode.addItem(label, key)
        want = str(dict(self.layer.params or {}).get("image_mode") or "dither")
        keys = [key for key, _label in laser_image.MODES]
        mode.setCurrentIndex(keys.index(want) if want in keys else keys.index("dither"))
        mode.setToolTip(tr("What a pixel of the picture becomes on the sheet"))
        form.addRow(tr("Mode"), mode)
        self.fields["image_mode"] = mode
        interval = QDoubleSpinBox()
        interval.setDecimals(3)
        interval.setRange(0.03, 1.0)
        interval.setSingleStep(0.01)
        interval.setSuffix(" mm")
        interval.setValue(float(layer_param(self.layer, "interval", DEFAULT_IMAGE_INTERVAL)))
        interval.setToolTip(tr("The distance between two rows of the engraving: how big one "
                               "dot of the picture becomes on the sheet"))
        form.addRow(tr("Line interval"), interval)
        self.fields["interval"] = interval

    def values(self) -> dict:
        out = {}
        for key, w in self.fields.items():
            if isinstance(w, QSpinBox):
                out[key] = int(w.value())
            elif isinstance(w, QComboBox):
                out[key] = str(w.currentData())
            else:
                out[key] = float(w.value())
        return out


class LayersPanel(QWidget):
    """Tray panel "Layers": color, name, operation, visibility and settings per layer.

    One row per layer of the 2D worksheet. Click the color box to choose a color (red
    cuts, blue engraves, as laser software expects), double-click the name to rename,
    choose the operation in the combo box, and turn a layer off with the eye or lock it
    with the padlock. New paths go on the active layer; you choose it by clicking a row.
    """

    COLS = 6
    WIDTHS = (26, 26, 30, 90, 116, 36)

    def __init__(self, win):
        super().__init__()
        self.win = win
        self.names: list[str] = []
        self._busy = False
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(4)
        self.title = QLabel(tr("Layers of the 2D worksheet (click a row for the active layer):"))
        self.title.setWordWrap(True)
        lay.addWidget(self.title)
        self.table = QTableWidget(0, self.COLS)
        self.table.setAccessibleName(tr("Layers of the worksheet"))
        self.table.setHorizontalHeaderLabels(["", "", "", tr("Layer"), tr("Operation"), ""])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QTableWidget.DoubleClicked | QTableWidget.EditKeyPressed)
        self.table.setIconSize(QSize(16, 16))
        for col, width in enumerate(self.WIDTHS):
            self.table.setColumnWidth(col, width)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.table.itemSelectionChanged.connect(self.on_row)
        self.table.itemChanged.connect(self.on_rename)
        lay.addWidget(self.table, 1)
        row = QHBoxLayout()
        self.b_add = QPushButton(tr("Add"))
        self.b_add.clicked.connect(self.add_layer)
        self.b_remove = QPushButton(tr("Delete Layer"))
        self.b_remove.clicked.connect(self.remove_layer)
        row.addWidget(self.b_add)
        row.addWidget(self.b_remove)
        lay.addLayout(row)
        row = QHBoxLayout()
        self.b_active = QPushButton(tr("Active Layer"))
        self.b_active.clicked.connect(self.pick_active)
        self.b_params = QPushButton(tr("Settings…"))
        self.b_params.clicked.connect(self.edit_params)
        row.addWidget(self.b_active)
        row.addWidget(self.b_params)
        lay.addLayout(row)
        self.info = QLabel("")
        self.info.setWordWrap(True)
        lay.addWidget(self.info)
        self.refresh()

    # ------------------------------------------------------------ building

    @contextmanager
    def _quiet(self):
        """No reaction to our own changes in the table (they come from the model)."""
        saved, self._busy = self._busy, True
        try:
            yield
        finally:
            self._busy = saved

    def ops(self) -> tuple:
        """The operations of the tab under the viewer: the Laser tab only shows the layers
        of the laser, the CNC tab only those of the mill, Design shows everything."""
        workspace = getattr(self.win, "workspace", "design")
        if workspace == "laser":
            return LASER_OPS + ("none",)
        if workspace == "cnc":
            return MILL_OPS + ("drill", "none")
        return OPS

    def refresh(self, checked=False):
        sheet = self.win.doc.sheet
        active = self.win.sheet_view.current_layer
        ops = self.ops()
        workspace = getattr(self.win, "workspace", "design")
        self.title.setText(
            tr("Laser layers of the worksheet (click a row for the active layer):")
            if workspace == "laser" else
            tr("Mill layers of the worksheet (click a row for the active layer):")
            if workspace == "cnc" else
            tr("Layers of the 2D worksheet (click a row for the active layer):"))
        with self._quiet():
            self.names = list(sheet.layers)
            self.table.clearContents()
            self.table.setRowCount(len(self.names))
            for row, name in enumerate(self.names):
                lay = sheet.layers[name]
                it = QTableWidgetItem(name)
                if name == active:
                    font = QFont()
                    font.setBold(True)
                    it.setFont(font)
                it.setToolTip(tr("Double-click to rename"))
                self.table.setItem(row, 3, it)
                self.table.setCellWidget(row, 0, self._button(
                    row, "eye" if lay.visible else "eye_off",
                    tr("Hide layer (is not exported)") if lay.visible
                    else tr("Show layer"), self.toggle_visible))
                self.table.setCellWidget(row, 1, self._button(
                    row, "lock" if lay.locked else "unlock",
                    tr("Lock layer (can no longer be selected)") if not lay.locked
                    else tr("Unlock layer"), self.toggle_locked))
                self.table.setCellWidget(row, 2, self._button(
                    row, "paint", tr("Layer color ({color})").format(color=lay.color), self.pick_color))
                self.table.setCellWidget(row, 4, self._op_box(row, lay))
                self.table.setCellWidget(row, 5, self._button(
                    row, "check", tr("Settings of this layer"), self.edit_params))
                self.table.setRowHidden(row, lay.op not in ops)
            shown = [row for row in range(len(self.names)) if not self.table.isRowHidden(row)]
            if shown and (active not in self.names or self.names.index(active) not in shown):
                # the active layer belongs to another tab: new outlines go to one of this tab
                active = self.names[shown[0]]
                self.win.sheet_view.current_layer = active
                font = QFont()
                font.setBold(True)
                self.table.item(shown[0], 3).setFont(font)
            if active in self.names:
                self.table.selectRow(self.names.index(active))
        hidden = len(self.names) - len(shown)
        text = self._summary(sheet, active)
        if hidden:
            text += " " + trn("{n} layer of another tab is not shown here.",
                              "{n} layers of another tab are not shown here.", hidden).format(n=hidden)
        self.info.setText(text.strip())

    def _summary(self, sheet, active) -> str:
        lay = sheet.layers.get(active)
        if lay is None:
            return ""
        n = sum(1 for p in sheet.paths if p.layer == active)
        if lay.op == "vcarve":
            details = tr("V-bit {angle:g}°, max depth {depth:g} mm").format(
                angle=layer_param(lay, 'angle'), depth=layer_param(lay, 'depth'))
        elif lay.op in MILL_OPS:
            details = tr("cutter Ø{tool:g} mm, depth {depth:g} mm").format(
                tool=layer_param(lay, 'tool_d'), depth=layer_param(lay, 'depth'))
        elif lay.op in LASER_OPS:
            details = tr("{power:g} %, {speed:g} mm/s, {passes}×, kerf {kerf:g} mm").format(
                power=layer_param(lay, 'power'), speed=layer_param(lay, 'speed'),
                passes=layer_param(lay, 'passes'), kerf=layer_param(lay, 'kerf'))
        else:
            details = tr("not exported")
        return tr("Active layer: {name} — {op}; {n} outlines; {details}.").format(
            name=active, op=OP_LABELS.get(lay.op, lay.op), n=n, details=details)

    def _button(self, row, name, tip, slot):
        b = QToolButton()
        b.setIcon(icon(name, 16))
        b.setIconSize(QSize(16, 16))
        b.setAutoRaise(True)
        b.setToolTip(tip)
        b.clicked.connect(lambda checked=False, r=row: slot(r))
        return b

    def _op_box(self, row, lay):
        box = QComboBox()
        ops = self.ops()
        if lay.op not in ops and lay.op in OPS:
            ops = ops + (lay.op,)
        for op in ops:
            box.addItem(OP_LABELS[op], op)
        box.setCurrentIndex(max(0, box.findData(lay.op)))
        box.setToolTip(tr("What the machine does with this layer"))
        box.currentIndexChanged.connect(lambda _=0, r=row, b=box: self.set_op(r, b))
        return box

    def _layer(self, row):
        try:
            return self.win.doc.sheet.layers[self.names[row]]
        except (IndexError, KeyError):
            return None

    def _edit(self, change, message):
        """One undo step on the worksheet, then update everything."""
        self.win.doc.checkpoint()
        change()
        self.win.doc.notify()
        self.refresh()
        self.win.hint.setText(message)

    # ------------------------------------------------------------ buttons

    def on_row(self):
        if self._busy:
            return
        row = self.table.currentRow()
        if 0 <= row < len(self.names):
            self.win.sheet_view.set_current_layer(self.names[row])
            self.refresh()

    def pick_active(self):
        row = self.table.currentRow()
        lay = self._layer(row)
        if lay is None:
            return
        if lay.locked:
            self.win.hint.setText(tr("Layer {name} is locked; it cannot be the active layer now.")
                                  .format(name=lay.name))
            return
        self.win.sheet_view.set_current_layer(lay.name)
        self.refresh()
        self.win.hint.setText(tr("New outlines go to layer {name}.").format(name=lay.name))

    def on_rename(self, item):
        if self._busy or item is None or item.column() != 3:
            return
        sheet = self.win.doc.sheet
        old = self.names[item.row()] if item.row() < len(self.names) else None
        new = item.text().strip()
        if old is None or not new or new == old:
            self.refresh()
            return
        if new in sheet.layers:
            self.win.hint.setText(tr("There is already a layer named {name}.").format(name=new))
            self.refresh()
            return
        with self._quiet():
            self.win.doc.checkpoint()
            sheet.rename_layer(old, new)
            if self.win.sheet_view.current_layer == old:
                self.win.sheet_view.current_layer = new
            self.win.doc.notify()
        self.refresh()
        self.win.hint.setText(tr("Layer {old} is now called {new}.").format(old=old, new=new))

    def add_layer(self):
        sheet = self.win.doc.sheet
        name = sheet.free_layer_name()
        color = ["#00a0a0", "#a000a0", "#0000a0", "#a0a000", "#00a000"][len(sheet.layers) % 5]

        op = self.ops()[0]

        def change():
            sheet.ensure_layer(name, color, op)
        self._edit(change, tr("Layer {name} added; draw or move outlines onto it.").format(name=name))
        if name in self.names:
            self.table.selectRow(self.names.index(name))
            self.win.sheet_view.set_current_layer(name)
            self.refresh()

    def remove_layer(self):
        row = self.table.currentRow()
        lay = self._layer(row)
        if lay is None:
            return
        if lay.name == "0":
            self.win.hint.setText(tr("Layer 0 is the base layer and cannot be removed."))
            return
        sheet = self.win.doc.sheet
        n = sum(1 for p in sheet.paths if p.layer == lay.name)
        if n:
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Question)
            box.setWindowTitle(tr("Delete Layer {name}").format(name=lay.name))
            box.setText(tr("Layer {name} has {n} outlines.").format(name=lay.name, n=n))
            b_move = box.addButton(tr("Paths to layer 0"), QMessageBox.AcceptRole)
            b_del = box.addButton(tr("Delete paths too"), QMessageBox.DestructiveRole)
            box.addButton(QMessageBox.Cancel)
            box.exec()
            clicked = box.clickedButton()
            if clicked not in (b_move, b_del):
                return
            move = clicked is b_move
        else:
            move = True
        active = self.win.sheet_view.current_layer

        def change():
            sheet.remove_layer(lay.name, move_paths=move)
            if active == lay.name:
                self.win.sheet_view.current_layer = "0"
        if move and n:
            message = tr("Layer {name} deleted ({n} outlines to layer 0).")
        elif n:
            message = tr("Layer {name} deleted with {n} outlines.")
        else:
            message = tr("Layer {name} deleted.")
        self._edit(change, message.format(name=lay.name, n=n))

    def toggle_visible(self, row):
        lay = self._layer(row)
        if lay is None:
            return
        new = not lay.visible

        def change():
            lay.visible = new
        self._edit(change, (tr("Layer {name} visible again.") if new
                            else tr("Layer {name} hidden; it does not go to the machine."))
                   .format(name=lay.name))

    def toggle_locked(self, row):
        lay = self._layer(row)
        if lay is None:
            return
        new = not lay.locked

        def change():
            lay.locked = new
        self._edit(change, (tr("Layer {name} locked: you can no longer click its outlines.") if new
                            else tr("Layer {name} unlocked.")).format(name=lay.name))

    def pick_color(self, row):
        lay = self._layer(row)
        if lay is None:
            return
        color = QColorDialog.getColor(QColor(lay.color or "#000000"), self,
                                      tr("Color of Layer {name}").format(name=lay.name))
        if not color.isValid():
            return

        new = color.name().lower()

        def change():
            lay.color = new
        self._edit(change, tr("Layer {name} is now {color}.").format(name=lay.name, color=new))

    def set_op(self, row, box):
        lay = self._layer(row)
        if lay is None or self._busy:
            return
        op = box.currentData()
        if op == lay.op:
            return

        def change():
            lay.op = op
        self._edit(change, tr("Layer {name}: {op}.").format(name=lay.name, op=OP_LABELS.get(op, op)))

    def edit_params(self, row=None):
        if row is None:
            row = self.table.currentRow()
        lay = self._layer(row)
        if lay is None:
            return
        dlg = LayerParamsDialog(lay, self)
        if dlg.exec() != QDialog.Accepted:
            self.refresh()
            return
        values = dlg.values()

        def change():
            lay.params = {**dict(lay.params or {}), **values}
        self._edit(change, tr("Settings of layer {name} changed.").format(name=lay.name))


class SectionPanel(QWidget):
    """Tray panel "Section": the plane with which View > Section cuts the view open.

    The plane stands along one of the three axes and slides through the model; everything on
    the far side of it is gone from the view, while the model itself is not touched. The plane
    stands on the model, so the range of the position is that of the model along the chosen
    axis, and without a position of its own the plane stands in the middle of it (see
    :func:`section.view_position`).
    """

    #: how many places the slider has between the two ends of the model
    STEPS = 1000

    def __init__(self, win):
        super().__init__()
        self.win = win
        self._busy = False            # no reaction to the changes the panel makes itself
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(6)
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        self.axis = QComboBox()
        self.axis.addItems(list(section.AXES))     # x, y and z: the names of the axes, not of words
        self.axis.setToolTip(tr("The direction the cut plane stands in"))
        self.axis.currentIndexChanged.connect(self.set_axis)
        form.addRow(tr("Cut along"), self.axis)
        place = QWidget()
        row = QHBoxLayout(place)
        row.setContentsMargins(0, 0, 0, 0)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, self.STEPS)
        self.slider.setToolTip(tr("Slide the cut plane through the model"))
        self.slider.valueChanged.connect(self.set_from_slider)
        self.pos = QDoubleSpinBox()
        self.pos.setDecimals(1)
        self.pos.setSuffix(" mm")
        self.pos.setToolTip(tr("How far the cut plane stands along its axis"))
        self.pos.valueChanged.connect(self.set_position)
        row.addWidget(self.slider, 1)
        row.addWidget(self.pos)
        form.addRow(tr("Position"), place)
        lay.addLayout(form)
        self.flip = QCheckBox(tr("Keep the other half"))
        self.flip.setToolTip(tr("Cut away the other side of the plane"))
        self.flip.toggled.connect(self.set_flip)
        lay.addWidget(self.flip)
        self.note = note(tr("The cut is only in the view: the model itself is not changed."))
        lay.addWidget(self.note)
        self.centre = QPushButton(tr("Middle of the model"))
        self.centre.setToolTip(tr("Put the cut plane back in the middle of the model"))
        self.centre.clicked.connect(self.go_middle)
        lay.addWidget(self.centre)
        self.off = QLabel(tr("<i>View &gt; Section is off.</i>"))
        self.off.setWordWrap(True)
        lay.addWidget(self.off)
        self.refresh()

    @contextmanager
    def _quiet(self):
        """No reaction to our own changes: they come from the model or from the view."""
        saved, self._busy = self._busy, True
        try:
            yield
        finally:
            self._busy = saved

    def limits(self):
        """The low and the high of the model along the axis of the plane, or None without one."""
        return section.span(self.win.doc.model_bbox(), self.win.settings.section_axis)

    def refresh(self, checked=False):
        """The plane as the view cuts with it now, and the range of the model around it.

        The panel shows what is really cut (see :func:`section.cut_of`), so a position that
        stands beside the model after an edit appears at the edge it was moved to."""
        settings = self.win.settings
        box = self.win.doc.model_bbox()
        axis = getattr(settings, "section_axis", "z")
        axis = axis if axis in section.AXES else "z"
        limits = section.span(box, axis)
        at = section.view_position(getattr(settings, "section_pos", None), *limits) \
            if limits else 0.0
        with self._quiet():
            on = bool(getattr(settings, "section_on", False))
            self.axis.setCurrentIndex(section.AXES.index(axis))
            self.flip.setChecked(bool(getattr(settings, "section_flip", False)))
            self.flip.setEnabled(on)
            self.centre.setEnabled(limits is not None and on)
            self.pos.setEnabled(limits is not None and on)
            # a slider needs a stretch to slide over: a flat model has one position only
            self.slider.setEnabled(limits is not None and limits[1] > limits[0] and on)
            self.pos.setRange(*(limits if limits else (0.0, 0.0)))
            self.pos.setValue(at)
            self.slider.setValue(self._slider_value(at, limits))
            self.off.setVisible(not on)

    def _slider_value(self, at, limits):
        """Where the slider stands for the millimetres `at`, between the ends of the model."""
        if not limits or limits[1] <= limits[0]:
            return 0
        return int(round((at - limits[0]) / (limits[1] - limits[0]) * self.STEPS))

    # ------------------------------------------------------------ changes

    def set_axis(self, index):
        """A plane along another axis cuts another model: the position of the old axis means
        nothing here, so the plane goes back to the middle."""
        if self._busy:
            return
        self.win.settings.section_axis = section.AXES[max(0, min(len(section.AXES) - 1, index))]
        self.win.settings.section_pos = None
        self.refresh()
        self.apply()

    def set_flip(self, on):
        if self._busy:
            return
        self.win.settings.section_flip = bool(on)
        self.apply()

    def set_from_slider(self, at):
        """The slider runs over the whole model; the field holds the millimetres."""
        if self._busy:
            return
        limits = self.limits()
        if not limits:
            return
        self.set_position(limits[0] + (limits[1] - limits[0]) * at / self.STEPS)

    def set_position(self, value):
        """The plane goes where the field or the slider puts it, and the other one follows.

        What stands beside the model is moved to the nearest edge (see
        :func:`section.view_position`), so the plane never wanders off out of the model."""
        if self._busy:
            return
        limits = self.limits()
        if not limits:
            return
        at = section.view_position(value, *limits)
        self.win.settings.section_pos = at
        with self._quiet():
            self.slider.setValue(self._slider_value(at, limits))
            if abs(self.pos.value() - at) > 1e-9:
                self.pos.setValue(at)
        self.apply()

    def go_middle(self):
        """The plane back to the middle of the model, whatever the model is now."""
        if self._busy:
            return
        self.win.settings.section_pos = None
        self.refresh()
        self.apply()

    def apply(self):
        """The view cuts with the new plane and the bar says where it stands."""
        self.win.view.update()
        self.win.view.update_view_status()
