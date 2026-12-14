"""The CAM workspace: the job of a mill on the screen - the stock, the cutters and the passes.

`volura/cam_job.py` holds the job as data; this window is where that data is changed. On the
left the tree of the job - **Stock**, the **Cutters** that stand in the mill and the
**Operations** in the order they are cut, each with a tick to switch it off and a **!** when
its toolpaths are no longer the ones of the model - and on the right the numbers of
whatever is selected there. **Compute** runs every operation that is on and out of date in
the background (`volura/background.py`, as the 3D mill dialog does), draws the paths over
the model - roughing gray, finishing blue - **Simulate** shows the stock as the job leaves
it (`volura/cam_sim.py`) in their place, and **Save G-code…** writes the whole job as one
program for the machine.

The job lives in the document (`doc.cam`) and travels with the .volura file, so every change
here marks the document dirty like any other edit does. The toolpaths themselves are never
saved: they are computed again from the model, which is what a changed number owes the user.
Undo does not reach into the job yet.
"""
from __future__ import annotations

import os

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog,
                               QFormLayout, QGroupBox, QHBoxLayout, QLineEdit, QListWidget,
                               QMenu, QMessageBox, QPushButton, QScrollArea, QSpinBox,
                               QSplitter, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from . import background, cam_job, cam_sim, cam_tools, ops, panels, theme, toolpath3d
from .geom import MeshData, manifold_from_mesh, mesh_arrays
from .i18n import tr, tr_noop
from .mill3d_dialog import DIRECTIONS, FINISH_COLOR, FIELDS, RESOLUTIONS, ROUGH_COLOR
from .sheet_dialogs import EXPORT_FILTERS, fmt_time

#: what a stock can be, as the window says it
STOCK_KINDS = (("box_around", tr_noop("Box around the model")),
               ("box", tr_noop("Box of its own")))

#: where a box stock stands on the model
STOCK_ORIGINS = (("stock_top_corner", tr_noop("Top corner over the model")),
                 ("stock_top_centre", tr_noop("Top middle over the model")))

#: what a cutter is
TOOL_KINDS = (("flat", tr_noop("Flat end mill")), ("ball", tr_noop("Ball nose")))

#: what a library cutter is, with the one a CAM job has no field for yet
LIBRARY_TOOL_KINDS = (("flat", tr_noop("Flat end mill")), ("ball", tr_noop("Ball nose")),
                      ("vbit", tr_noop("V-bit")))

#: what an operation does, in the "Add operation" menu
OPERATION_KINDS = ((cam_job.ROUGH_3D, tr_noop("Rough 3D")),
                   (cam_job.OFFSET_3D, tr_noop("Offset roughing")),
                   (cam_job.ADAPTIVE_3D, tr_noop("Adaptive clearing")),
                   (cam_job.FINISH_3D, tr_noop("Finish 3D")),
                   (cam_job.WATERLINE_3D, tr_noop("Waterline")),
                   (cam_job.REST_3D, tr_noop("Rest roughing")),
                   (cam_job.PENCIL_3D, tr_noop("Pencil")),
                   (cam_job.MILL_2D, tr_noop("2.5D from the worksheet")))

#: the sides of a box stock, in millimetres: which one, lowest, highest and the step of the wheel
STOCK_SIDES = (("x", 1.0, 2000.0, 5.0), ("y", 1.0, 2000.0, 5.0), ("z", 1.0, 500.0, 1.0))

#: the cutter a new operation gets when the mill is still empty
NEW_CUTTER = ("flat", 6.0)

#: the colour of the simulated stock over the model: the brown of wood
SIM_STOCK_COLOR = (0.76, 0.60, 0.42)

#: the stock above this in X or Y is simulated on coarser cells, so the field stays small
SIM_LARGE_STOCK_MM = 300.0


def _clear(lay):
    """Every row of a layout is gone, so a panel can be filled again for another item."""
    while lay.count():
        item = lay.takeAt(0)
        widget = item.widget()
        if widget is not None:
            widget.hide()                   # gone from the screen now, not at the next loop
            widget.setParent(None)
            widget.deleteLater()
        elif item.layout() is not None:     # a row that is a layout of its own: its fields too
            _clear(item.layout())
            item.layout().deleteLater()


def _model_heights(doc, stock, res):
    """The height map of the model on the grid of the simulation, as the operations read
    it; None when the model has no solid left in it."""
    parts = [p for p in ops.parts(doc) if getattr(p, "manifold", None) is not None]
    if not parts:
        return None
    vertices, triangles = mesh_arrays(ops.union_all([p.manifold for p in parts]))
    if not len(vertices):
        return None
    return toolpath3d.height_map(vertices, triangles, stock.x0, stock.y0,
                                 stock.x1, stock.y1, res)


def _stock_solid(sim):
    """The simulated stock as the see-through solid of the viewport, or None when there
    is no stock left to draw."""
    vertices, triangles = cam_sim.stock_mesh(sim)
    if not len(triangles):
        return None
    return MeshData(manifold_from_mesh(vertices, triangles))


class CamWorkspace(QDialog):
    """CNC > CAM Workspace…: the stock, the cutters and the operations of one mill job."""

    #: what an item of the tree is, in its first column: ("stock"|"tool"|"op", id)
    ROLE = Qt.UserRole

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.selected = None            # what the tree shows: ("stock"|"tool"|"op", id) or None
        self.items = {}                 # the same, to the items of the tree
        self.notes = []                 # what the last Compute had to say
        self._closed = False
        self._building = False          # the fields are being filled: no edit comes from them
        self._sim = None                # what the last Simulate computed, or None
        self._sim_summary = None        # the summary of that simulation
        self._sim_res = None            # the cell size that simulation ran on
        self._sim_solid = None          # that stock as the solid of the viewport
        self._sim_job = None            # the background job of a simulation that still runs
        self._solid_shown = False       # the viewport shows the solid of this window
        self.setWindowTitle(tr("CAM Workspace"))
        lay = QVBoxLayout(self)
        lay.addWidget(panels.note(tr("The job is kept with the model. A number you change marks "
                                     "the operations that use it out of date, and Compute runs "
                                     "them again over the model.")))
        split = QSplitter(self)
        split.addWidget(self._tree())
        split.addWidget(self._properties())
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 2)
        lay.addWidget(split, 1)
        self.summary = panels.note(tr("Nothing is computed yet."))
        lay.addWidget(self.summary)
        lay.addLayout(self._buttons())
        self.refresh()

    @property
    def job(self) -> cam_job.CamJob:
        """The job of the document, so a file that is opened under the window is the one that
        is edited and the one that is saved."""
        return self.win.doc.cam

    # ------------------------------------------------------------------ the tree
    def _tree(self):
        """The job on the left: the stock, the cutters and the operations."""
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setMinimumWidth(220)
        self.tree.itemSelectionChanged.connect(self._selected)
        self.tree.itemChanged.connect(self._checked)
        return self.tree

    def refresh(self, select=None):
        """The tree from the job; `select` says what the property panel shows afterwards."""
        keep = select or self.selected
        self._building = True
        self.items = {}
        self.tree.clear()
        self._top(tr("Stock"), "stock")
        cutters = self._top(tr("Cutters"), "cutters")
        operations = self._top(tr("Operations"), "operations")
        for tool in self.job.tools:
            item = QTreeWidgetItem([tool.name or tr("Cutter")])
            item.setData(0, CamWorkspace.ROLE, ("tool", tool.id))
            item.setToolTip(0, tr("{kind} cutter, {d} mm, {n} flutes").format(
                kind=tr(dict(TOOL_KINDS).get(tool.kind, tool.kind)), d=f"{tool.diameter:g}",
                n=tool.flutes))
            self.items[("tool", tool.id)] = item
            cutters.addChild(item)
        for op in self.job.operations:
            item = QTreeWidgetItem([op.name or tr("Operation")])
            item.setData(0, CamWorkspace.ROLE, ("op", op.id))
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(0, Qt.Checked if op.enabled else Qt.Unchecked)
            self._mark(item, op)
            self.items[("op", op.id)] = item
            operations.addChild(item)
        self.tree.expandAll()
        self._building = False
        self._select(keep)
        self._state()

    def _top(self, label, kind):
        """One of the three top items of the tree."""
        item = QTreeWidgetItem([label])
        item.setData(0, CamWorkspace.ROLE, (kind, None))
        self.items[(kind, None)] = item
        self.tree.addTopLevelItem(item)
        return item

    def _mark(self, item, op):
        """What an operation is: switched off, out of date, or both."""
        name = op.name or tr("Operation")
        dull = op.stale or not op.enabled
        item.setText(0, tr("! {name}").format(name=name) if op.stale else name)
        colour = theme.color("muted") if dull else self.tree.palette().text().color()
        item.setForeground(0, QBrush(QColor(colour)))

    # ------------------------------------------------------------------ the properties
    def _properties(self):
        """The numbers of what is selected, in a panel of its own per kind of thing."""
        area = QScrollArea()
        area.setWidgetResizable(True)
        page = QWidget()
        lay = QVBoxLayout(page)
        self.stock_box = self._stock_panel()
        self.tool_box = self._tool_panel()
        self.op_box = self._operation_panel()
        for box in (self.stock_box, self.tool_box, self.op_box):
            lay.addWidget(box)
        lay.addStretch(1)
        area.setWidget(page)
        return area

    def _spin(self, field, decimals=2, suffix=" mm"):
        """A number box with the range and the default of its field of the 3D mill dialog."""
        default, lo, hi, step = FIELDS[field]
        box = QSpinBox() if isinstance(default, int) else QDoubleSpinBox()
        if isinstance(box, QDoubleSpinBox):
            box.setDecimals(decimals)
        box.setRange(lo, hi)
        box.setSingleStep(step)
        box.setSuffix(suffix)
        return box

    def _number(self, value, lo, hi, step, decimals=2, suffix=" mm"):
        """A number box of its own, for the numbers the 3D mill dialog has no field for."""
        box = self._spin("safe_z", decimals=decimals, suffix=suffix)
        box.setRange(lo, hi)
        box.setSingleStep(step)
        box.setValue(value)
        return box

    def _combo(self, table):
        """A combo box of (data, label) pairs, in the words of the user."""
        box = QComboBox()
        for data, label in table:
            box.addItem(tr(label), data)
        return box

    def _choose(self, box, data):
        """The choice of a combo box that stands on `data`, or on its first one."""
        index = box.findData(data)
        box.setCurrentIndex(index if index >= 0 else 0)

    def _stock_panel(self):
        """The block of material: what it is, what it is made of, how much wider than the
        model, its size, its zero."""
        box = QGroupBox(tr("Stock"))
        lay = QFormLayout(box)
        self.s_kind = self._combo(STOCK_KINDS)
        self.s_material = self._combo(tuple(cam_tools.material_names().items()))
        self.s_material.setToolTip(tr("What the block is made of; the feeds and speeds of "
                                      "the operations start from it"))
        self.s_margin = self._spin("margin")
        self.s_margin.setToolTip(tr("How much wider than the model the stock is"))
        self.s_origin = self._combo(STOCK_ORIGINS)
        self.s_size = {side: self._number(100.0, lo, hi, step)
                       for side, lo, hi, step in STOCK_SIDES}
        lay.addRow(tr("Stock"), self.s_kind)
        lay.addRow(tr("Material"), self.s_material)
        lay.addRow(tr("Margin"), self.s_margin)
        for side, _lo, _hi, _step in STOCK_SIDES:
            lay.addRow(tr("Size {side}").format(side=side.upper()), self.s_size[side])
        lay.addRow(tr("Zero of the stock"), self.s_origin)
        self.s_kind.currentIndexChanged.connect(self._stock_changed)
        self.s_material.currentIndexChanged.connect(self._stock_changed)
        self.s_margin.valueChanged.connect(self._stock_changed)
        self.s_origin.currentIndexChanged.connect(self._stock_changed)
        for widget in self.s_size.values():
            widget.valueChanged.connect(self._stock_changed)
        return box

    def _tool_panel(self):
        """A cutter in the mill: its name, its shape and its numbers."""
        box = QGroupBox(tr("Cutter"))
        lay = QFormLayout(box)
        self.t_name = QLineEdit()
        self.t_kind = self._combo(TOOL_KINDS)
        self.t_diameter = self._number(6.0, 0.1, 32.0, 0.1)
        self.t_flutes = self._number(4, 1, 20, 1, decimals=0, suffix="")
        self.t_length = self._number(20.0, 1.0, 500.0, 1.0)
        lay.addRow(tr("Name"), self.t_name)
        lay.addRow(tr("Cutter"), self.t_kind)
        lay.addRow(tr("Diameter"), self.t_diameter)
        lay.addRow(tr("Flutes"), self.t_flutes)
        lay.addRow(tr("Length"), self.t_length)
        self.t_save = QPushButton(tr("Save to library"))
        self.t_save.setToolTip(tr("Keep this cutter on the shelf between jobs"))
        self.t_save.clicked.connect(self._save_to_library)
        lay.addRow(self.t_save)
        self.t_name.editingFinished.connect(self._tool_changed)
        self.t_kind.currentIndexChanged.connect(self._tool_changed)
        for widget in (self.t_diameter, self.t_flutes, self.t_length):
            widget.valueChanged.connect(self._tool_changed)
        return box

    def _operation_panel(self):
        """One operation; its rows are filled again for whichever operation is selected."""
        self.op_lay = QVBoxLayout()
        box = QGroupBox(tr("Operation"))
        box.setLayout(self.op_lay)
        return box

    def _fill(self, op):
        """The rows of one operation: its name, its cutter, the parts it mills and its numbers."""
        _clear(self.op_lay)
        form = QFormLayout()
        self.op_lay.addLayout(form)
        self.o_name = QLineEdit(op.name)
        self.o_kind = QLineEdit(tr(dict(OPERATION_KINDS).get(op.kind, op.kind)))
        self.o_kind.setReadOnly(True)
        self.o_kind.setToolTip(tr("The kind of an operation is fixed when it is made."))
        self.o_tool = self._combo([(t.id, t.name) for t in self.job.tools])
        self.o_parts = QComboBox()
        self.o_parts.addItem(tr("All parts"), "all")
        for g in self.win.doc.groups:
            self.o_parts.addItem(g.name or str(g.id), str(g.id))
        form.addRow(tr("Name"), self.o_name)
        form.addRow(tr("Kind"), self.o_kind)
        form.addRow(tr("Cutter"), self.o_tool)
        form.addRow(tr("Parts"), self.o_parts)
        self.o_feeds = QPushButton(tr("Feeds and speeds from the material"))
        self.o_feeds.setToolTip(tr("The numbers of the material chart on this operation, "
                                   "for the cutter that is on it"))
        self.o_feeds.clicked.connect(lambda: self._feeds_speeds(op))
        self.op_lay.addWidget(self.o_feeds)
        self.o_name.editingFinished.connect(lambda: self._renamed(op))
        self.o_tool.currentIndexChanged.connect(lambda: self._cutter(op))
        self.o_parts.currentIndexChanged.connect(lambda: self._parts(op))
        self._rows(form, op)
        self.o_name.setText(op.name)
        self._choose(self.o_tool, op.tool_id)
        self._choose(self.o_parts, "all" if "all" in (op.parts or []) else str(op.parts[0]))

    def _rows(self, form, op):
        """The numbers of the kind of this operation, in the units of the 3D mill dialog."""
        p = {**cam_job.DEFAULT_PARAMS.get(op.kind, {}), **op.params}
        if op.kind == cam_job.MILL_2D:
            self.o_safe_z = self._spin("safe_z")
            self.o_safe_z.setValue(p["safe_z"])
            self.o_safe_z.valueChanged.connect(lambda v: self._recut(op, "safe_z", v))
            self.o_compensate = QCheckBox()
            self.o_compensate.setChecked(bool(p["compensate"]))
            self.o_compensate.toggled.connect(lambda on: self._recut(op, "compensate", bool(on)))
            form.addRow(tr("Safe height"), self.o_safe_z)
            form.addRow(tr("Compensate"), self.o_compensate)
            return
        self.o_res = self._combo(RESOLUTIONS)
        self._choose(self.o_res, p["res"])
        self.o_res.currentIndexChanged.connect(lambda: self._recut(op, "res",
                                                                   self.o_res.currentData()))
        form.addRow(tr("Resolution"), self.o_res)
        if op.kind in (cam_job.ROUGH_3D, cam_job.OFFSET_3D, cam_job.ADAPTIVE_3D,
                       cam_job.REST_3D):
            self.o_step_down = self._spin("step_down")
            self.o_stepover = self._spin("rough_stepover", suffix=" %")
            self.o_leave = self._spin("leave")
            self.o_step_down.setValue(p["step_down"])
            self.o_stepover.setValue(p["stepover"] * 100.0)
            self.o_leave.setValue(p["leave"])
            self.o_step_down.valueChanged.connect(lambda v: self._recut(op, "step_down", v))
            self.o_stepover.valueChanged.connect(lambda v: self._recut(op, "stepover", v / 100.0))
            self.o_leave.valueChanged.connect(lambda v: self._recut(op, "leave", v))
            form.addRow(tr("Step down"), self.o_step_down)
            form.addRow(tr("Roughing stepover"), self.o_stepover)
            form.addRow(tr("Stock to leave"), self.o_leave)
            if op.kind == cam_job.ADAPTIVE_3D:
                self.o_engagement = self._number(float(p["max_engagement"]) * 100.0, 0.0,
                                                 100.0, 5.0, decimals=0, suffix=" %")
                self.o_engagement.setToolTip(
                    tr("The largest share of the cutter's edge that may be in material; 0 "
                       "picks the engagement of a straight cut at the stepover"))
                self.o_engagement.valueChanged.connect(
                    lambda v: self._recut(op, "max_engagement", v / 100.0))
                form.addRow(tr("Max engagement"), self.o_engagement)
            if op.kind == cam_job.REST_3D:
                self.o_before = self._combo([(0, tr_noop("Earlier roughing"))]
                                            + [(t.id, t.name) for t in self.job.tools])
                self.o_before.setToolTip(
                    tr("The cutter that made the rest this operation mills; the nearest "
                       "earlier roughing operation when none is chosen"))
                self._choose(self.o_before, p["previous_tool"])
                self.o_before.currentIndexChanged.connect(
                    lambda: self._recut(op, "previous_tool", self.o_before.currentData()))
                form.addRow(tr("Rest from"), self.o_before)
        elif op.kind == cam_job.WATERLINE_3D:
            self.o_step_down = self._spin("step_down")
            self.o_slope = self._number(p["min_slope"], 0.0, 89.0, 5.0,
                                        decimals=0, suffix=" °")
            self.o_slope.setToolTip(
                tr("Only the walls steeper than this are milled; a waterline stands still on "
                   "a flat surface"))
            self.o_step_down.setValue(p["step_down"])
            self.o_step_down.valueChanged.connect(lambda v: self._recut(op, "step_down", v))
            self.o_slope.valueChanged.connect(lambda v: self._recut(op, "min_slope", v))
            form.addRow(tr("Step down"), self.o_step_down)
            form.addRow(tr("Minimum slope"), self.o_slope)
        elif op.kind == cam_job.PENCIL_3D:
            self.o_stepover = self._spin("finish_stepover")
            self.o_stepover.setValue(p["stepover"])
            self.o_stepover.valueChanged.connect(lambda v: self._recut(op, "stepover", v))
            form.addRow(tr("Finishing stepover"), self.o_stepover)
            self.o_before = self._combo([(0, tr_noop("Earlier finishing"))]
                                        + [(t.id, t.name) for t in self.job.tools])
            self.o_before.setToolTip(
                tr("The cutter this pass follows; the nearest earlier finishing operation "
                   "when none is chosen"))
            self._choose(self.o_before, p["previous_tool"])
            self.o_before.currentIndexChanged.connect(
                lambda: self._recut(op, "previous_tool", self.o_before.currentData()))
            form.addRow(tr("Pencil from"), self.o_before)
            self.o_tol = self._number(p["tol"], 0.0, 2.0, 0.01)
            self.o_tol.setToolTip(
                tr("How much material the previous cutter may leave in a corner before this "
                   "pass comes for it"))
            self.o_tol.valueChanged.connect(lambda v: self._recut(op, "tol", v))
            form.addRow(tr("Tolerance"), self.o_tol)
        else:
            self.o_stepover = self._spin("finish_stepover")
            self.o_angle = self._combo(DIRECTIONS)
            self.o_stepover.setValue(p["stepover"])
            self._choose(self.o_angle, p["angle"])
            self.o_stepover.valueChanged.connect(lambda v: self._recut(op, "stepover", v))
            self.o_angle.currentIndexChanged.connect(lambda: self._recut(
                op, "angle", self.o_angle.currentData()))
            form.addRow(tr("Finishing stepover"), self.o_stepover)
            form.addRow(tr("Finishing lines"), self.o_angle)
        self.o_feed = self._spin("feed", decimals=0, suffix=" mm/min")
        self.o_plunge = self._spin("plunge", decimals=0, suffix=" mm/min")
        self.o_rpm = self._spin("rpm", decimals=0, suffix=" rpm")
        self.o_safe_z = self._spin("safe_z")
        for key, widget in (("feed", self.o_feed), ("plunge", self.o_plunge),
                            ("rpm", self.o_rpm), ("safe_z", self.o_safe_z)):
            widget.setValue(p[key])
            widget.valueChanged.connect(lambda v, key=key: self._recut(op, key, v))
        form.addRow(tr("Feed"), self.o_feed)
        form.addRow(tr("Plunge feed"), self.o_plunge)
        form.addRow(tr("Spindle"), self.o_rpm)
        form.addRow(tr("Safe height"), self.o_safe_z)

    # ------------------------------------------------------------------ the buttons
    def _buttons(self):
        """What one does with the job: what to add, what to take away, and the result."""
        top = QHBoxLayout()
        self.b_cutter = QPushButton(tr("Add cutter"))
        self.b_operation = QPushButton(tr("Add operation"))
        self.b_library = QPushButton(tr("Cutter library…"))
        self.b_duplicate = QPushButton(tr("Duplicate"))
        self.b_up = QPushButton(tr("Up"))
        self.b_down = QPushButton(tr("Down"))
        self.b_remove = QPushButton(tr("Remove"))
        for button in (self.b_cutter, self.b_operation, self.b_library, self.b_duplicate,
                       self.b_up, self.b_down, self.b_remove):
            top.addWidget(button)
        top.addStretch(1)
        menu = QMenu(self.b_operation)
        for kind, label in OPERATION_KINDS:
            menu.addAction(tr(label), lambda checked=False, k=kind: self.add_operation(k))
        self.b_operation.setMenu(menu)
        self.cutter_menu = QMenu(self.b_cutter)
        self.cutter_menu.addAction(tr("New cutter"),
                                   lambda checked=False: self.add_cutter())
        self.library_menu = self.cutter_menu.addMenu(tr("From library…"))
        self.b_cutter.setMenu(self.cutter_menu)
        self._fill_library_menu()
        self.b_cutter.setToolTip(tr("A cutter in the mill, with the numbers you give it, or "
                                    "one from the library"))
        self.b_operation.setToolTip(tr("A pass over the model or over the worksheet"))
        self.b_library.setToolTip(tr("The cutters you keep between jobs"))
        self.b_duplicate.setToolTip(tr("A copy of the selected operation, right behind it"))
        self.b_up.setToolTip(tr("One place earlier in the job"))
        self.b_down.setToolTip(tr("One place later in the job"))
        self.b_remove.setToolTip(tr("The selected operation or cutter out of the job"))
        self.b_library.clicked.connect(self.tool_library)
        self.b_duplicate.clicked.connect(self.duplicate)
        self.b_up.clicked.connect(self.move_up)
        self.b_down.clicked.connect(self.move_down)
        self.b_remove.clicked.connect(self.remove)

        bottom = QHBoxLayout()
        self.b_compute = QPushButton(tr("Compute"))
        self.b_compute.setToolTip(tr("Follow the model with every cutter that is on"))
        self.b_save = QPushButton(tr("Save G-code…"))
        self.b_save.setToolTip(tr("Write the job to a .nc file"))
        self.b_show_all = QCheckBox(tr("Show all"))
        self.b_show_all.setToolTip(tr("The paths of every operation over the model, not only of "
                                      "the one that is selected"))
        self.b_simulate = QCheckBox(tr("Simulate"))
        self.b_simulate.setToolTip(tr("The stock as the job leaves it, over the model, instead "
                                      "of the paths"))
        bottom.addWidget(self.b_compute)
        bottom.addWidget(self.b_save)
        bottom.addWidget(self.b_show_all)
        bottom.addWidget(self.b_simulate)
        bottom.addStretch(1)
        self.b_save.setEnabled(False)
        self.b_simulate.setEnabled(False)
        self.b_compute.clicked.connect(self.compute)
        self.b_save.clicked.connect(self.save)
        self.b_show_all.toggled.connect(self._preview)
        self.b_simulate.toggled.connect(self._simulate)

        lay = QVBoxLayout()
        lay.addLayout(top)
        lay.addLayout(bottom)
        return lay

    # ------------------------------------------------------------------ the job
    def add_cutter(self, kind=None, diameter=None, name=None) -> cam_job.CamTool:
        """The "Add cutter" button: a cutter in the mill, and the panel of the new one."""
        kind, diameter = kind or NEW_CUTTER[0], diameter or NEW_CUTTER[1]
        tool = self.job.add_tool(name, kind, diameter=diameter)
        self._changed(select=("tool", tool.id))
        return tool

    def _fill_library_menu(self):
        """The "From library…" submenu: the cutters on the shelf, and a note when loading
        the shelf had to say something."""
        self.library_menu.clear()
        library = cam_tools.Library.load()
        if library.note:
            note = self.library_menu.addAction(library.note)
            note.setEnabled(False)
        if not library.tools:
            empty = self.library_menu.addAction(tr("The library is empty"))
            empty.setEnabled(False)
            return
        for tool in library.tools:
            self.library_menu.addAction(
                tr("{name} ({d} mm)").format(name=tool.name or tr("Cutter"),
                                             d=f"{tool.diameter:g}"),
                lambda checked=False, t=tool: self.add_library_cutter(t))

    def add_library_cutter(self, lib_tool) -> cam_job.CamTool:
        """Pick a cutter from the library: it stands in the mill with its numbers. A V-bit
        is a flat end mill to the job, which has no shape for it yet."""
        kind = "ball" if lib_tool.kind == "ball" else "flat"
        tool = self.job.add_tool(lib_tool.name, kind, diameter=lib_tool.diameter,
                                 flutes=lib_tool.flutes, length=lib_tool.length)
        self._changed(select=("tool", tool.id))
        return tool

    def tool_library(self):
        """The "Cutter library…" button: the shelf of cutters between jobs."""
        dialog = CamToolLibraryDialog(self)
        dialog.exec()
        self._fill_library_menu()
        return dialog.library

    def _save_to_library(self):
        """The "Save to library" button of the cutter panel: the selected cutter goes on
        the shelf, with the numbers it has now."""
        key = self.selected
        if key is None or key[0] != "tool":
            return None
        tool = self.job.tool(key[1])
        if tool is None:
            return None
        library = cam_tools.Library.load()
        entry = library.add(cam_tools.LibraryTool(name=tool.name, kind=tool.kind,
                                                  diameter=tool.diameter, flutes=tool.flutes,
                                                  length=tool.length))
        library.save()
        self._fill_library_menu()
        self.win.hint.setText(tr("{name} saved to the cutter library.").format(name=tool.name))
        return entry

    def _feeds_speeds(self, op):
        """The "Feeds and speeds from the material" button: the numbers of the material
        chart on the selected operation, and why they are what they are."""
        tool = self.job.tool(op.tool_id)
        if tool is None:
            return None
        got = cam_tools.apply_to_operation(self.job, op.id, tool, self.job.stock.material)
        if got is None:
            return None
        self._changed(select=("op", op.id))
        self.win.hint.setText(got["why"])
        return got

    def add_operation(self, kind) -> cam_job.CamOperation:
        """The "Add operation" menu: a pass at the end of the job, with the last cutter on it."""
        tool = self.job.tools[-1] if self.job.tools else self.add_cutter()
        op = self.job.add_operation(kind, tool.id)
        self._changed(select=("op", op.id))
        return op

    def duplicate(self):
        """The "Duplicate" button: a copy of the selected operation right behind it."""
        key = self.selected
        if key is None or key[0] != "op":
            return None
        op = self.job.duplicate_operation(key[1])
        if op is not None:
            self._changed(select=("op", op.id))
        return op

    def move_up(self) -> bool:
        """The "Up" button: one place earlier in the job."""
        return self._move(up=True)

    def move_down(self) -> bool:
        """The "Down" button: one place later in the job."""
        return self._move(up=False)

    def _move(self, up) -> bool:
        key = self.selected
        if key is None or key[0] != "op":
            return False
        moved = self.job.move_operation(key[1], up=up)
        if moved:
            self._changed(select=key)
        return moved

    def remove(self):
        """The "Remove" button; a cutter an operation still uses stays, and says why."""
        key = self.selected
        if key is None or key[0] not in ("tool", "op"):
            return False
        try:
            gone = (self.job.remove_tool(key[1]) if key[0] == "tool"
                    else self.job.remove_operation(key[1]))
        except ValueError as e:
            QMessageBox.warning(self, tr("CAM Workspace"), str(e))
            return False
        if gone:
            self._changed()
        return gone

    # ------------------------------------------------------------------ the changes
    def _changed(self, select=None):
        """A change here is a change in the document: it has to be saved with the model.
        `select` says what the tree picks afterwards, for the ones that make a new thing."""
        self.win.doc.dirty = True
        self.win.update_title()
        self.refresh(select=select)

    def _selected(self):
        """What the tree selects decides what the panel on the right shows and what is drawn."""
        if self._building:
            return
        items = self.tree.selectedItems()
        self.selected = items[0].data(0, CamWorkspace.ROLE) if items else None
        self._show_panel()
        self._preview()

    def _select(self, key):
        item = self.items.get(key) if key else None
        if item is not None:
            self.tree.setCurrentItem(item)
        else:
            self.tree.clearSelection()

    def _checked(self, item, column):
        """The tick of an operation: it is cut or it is not, and the job follows.

        The tree is not built again here: Qt is still inside this item, and taking it away
        from under it would leave a dangling pointer. The mark and the rest follow at once.
        """
        if self._building or column != 0:
            return
        key = item.data(0, CamWorkspace.ROLE)
        op = self.job.operation(key[1]) if key and key[0] == "op" else None
        if op is None or op.enabled == (item.checkState(0) == Qt.Checked):
            return
        op.enabled = item.checkState(0) == Qt.Checked
        self.win.doc.dirty = True
        self.win.update_title()
        self._mark(item, op)
        self._state()

    def _show_panel(self):
        """Fill and show the panel of what is selected; nothing when there is nothing to show."""
        key = self.selected or ("stock", None)
        op = self.job.operation(key[1]) if key[0] == "op" else None
        self.stock_box.setVisible(key == ("stock", None))
        self.tool_box.setVisible(key[0] == "tool")
        self.op_box.setVisible(op is not None)
        self._building = True
        try:
            if key[0] == "stock":
                self._fill_stock()
            elif key[0] == "tool":
                self._fill_tool(self.job.tool(key[1]))
            elif op is not None:
                self._fill(op)
        finally:
            self._building = False

    def _fill_stock(self):
        stock = self.job.stock
        self._choose(self.s_kind, stock.kind)
        self._choose(self.s_material, stock.material)
        self._choose(self.s_origin, stock.origin)
        self.s_margin.setValue(stock.margin)
        for (side, _lo, _hi, _step), value in zip(STOCK_SIDES, stock.size):
            self.s_size[side].setValue(float(value))
        box = stock.kind == "box"
        self.s_margin.setEnabled(not box)
        self.s_origin.setEnabled(box)
        for widget in self.s_size.values():
            widget.setEnabled(box)

    def _fill_tool(self, tool):
        if tool is None:
            return
        self.t_name.setText(tool.name)
        self._choose(self.t_kind, tool.kind)
        self.t_diameter.setValue(tool.diameter)
        self.t_flutes.setValue(tool.flutes)
        self.t_length.setValue(tool.length)

    def _stock_changed(self, *_):
        """A change of the stock: every operation cuts that block, so all of them are stale."""
        if self._building:
            return
        self.job.set_stock(kind=self.s_kind.currentData(), margin=self.s_margin.value(),
                           size=tuple(self.s_size[side].value() for side, *_ in STOCK_SIDES),
                           origin=self.s_origin.currentData(),
                           material=self.s_material.currentData())
        self._changed()

    def _tool_changed(self, *_):
        """A change of a cutter: the operations that use it were cut with the old one."""
        if self._building or self.selected is None or self.selected[0] != "tool":
            return
        self.job.update_tool(self.selected[1], name=self.t_name.text(),
                             kind=self.t_kind.currentData(), diameter=self.t_diameter.value(),
                             flutes=int(self.t_flutes.value()), length=self.t_length.value())
        self._changed()

    def _renamed(self, op):
        """The name of an operation is no number: it changes nothing about its paths."""
        if self._building:
            return
        op.name = self.o_name.text()
        self._changed()

    def _cutter(self, op):
        """Another cutter for an operation: its paths were cut with the old one."""
        if self._building:
            return
        self.job.set_tool(op.id, self.o_tool.currentData())
        self._changed()

    def _recut(self, op, key, value):
        """One number of an operation: its toolpaths are out of date afterwards."""
        if self._building:
            return
        self.job.set_param(op.id, key, value)
        self._changed()

    def _parts(self, op):
        """The parts of the model an operation mills: all of them, or the group that is chosen."""
        if self._building:
            return
        chosen = self.o_parts.currentData()
        self.job.set_parts(op.id, ["all"] if chosen == "all" else [chosen])
        self._changed()

    # ------------------------------------------------------------------ the state
    def operation(self):
        """The operation that is selected, or None."""
        key = self.selected
        return self.job.operation(key[1]) if key and key[0] == "op" else None

    def out_of_date(self) -> bool:
        """Whether an operation that is on still has toolpaths that are not the ones of now."""
        return any(op.enabled and (op.stale or op.result is None) for op in self.job.operations)

    def can_save(self) -> bool:
        """Whether there is a program to write: something computed and nothing out of date."""
        return bool(cam_job.gcode(self.job)) and not self.out_of_date()

    def _state(self):
        """What the buttons may do, what the job costs and what stands over the model."""
        key = self.selected
        an_op = key is not None and key[0] == "op"
        self.b_duplicate.setEnabled(an_op)
        self.b_up.setEnabled(an_op)
        self.b_down.setEnabled(an_op)
        self.b_remove.setEnabled(key is not None and key[0] in ("tool", "op"))
        self.b_save.setEnabled(self.can_save())
        self.b_simulate.setEnabled(any(op.result is not None for op in self.job.operations))
        if self.b_simulate.isChecked() and self.out_of_date():
            self.b_simulate.setChecked(False)   # the paths under it are out of date now
        self._summary()
        self._preview()

    def _summary(self):
        """What the job costs, and what the last Compute had to say about it."""
        got = cam_job.estimate(self.job)
        text = []
        if got["operations"]:
            text.append(tr("About {t} of cutting, {cut} m of path").format(
                t=fmt_time(got["seconds"]), cut=f"{got['cut_mm'] / 1000.0:.2f}"))
        if self.job.operations and self.out_of_date():
            text.append(tr("Some operations are out of date; compute them again."))
        text += self.notes
        if self._sim_summary is not None:
            sim_sum = self._sim_summary
            text.append("\n" + tr("Removed {v} cm3 - {r} mm left above the model at most - "
                           "{g} gouges").format(
                               v=f"{sim_sum['removed_mm3'] / 1000.0:.1f}",
                               r=f"{sim_sum['left_peak_mm']:.1f}", g=sim_sum["gouges"]))
            if sim_sum["gouges"] > 0:
                text.append(tr("{g} places cut into the part, up to {d} mm deep").format(
                    g=sim_sum["gouges"], d=f"{sim_sum['gouge_depth_mm']:.1f}"))
            if self._sim_res and self._sim_res > 0.5:
                text.append(tr("The stock is large: simulated on {res} mm cells.").format(
                    res=f"{self._sim_res:g}"))
        self.summary.setText(" ".join(text).replace(" \n", "\n") if text
                             else tr("Nothing is computed yet."))
        tips = [tr("{name}: {t}").format(name=op.name, t=fmt_time(got["operations"][op.id]))
                for op in self.job.operations if got["operations"].get(op.id)]
        self.summary.setToolTip("\n".join(tips))

    # ------------------------------------------------------------------ the work
    def compute(self):
        """Every operation that is on and out of date, in the background; the tree follows."""
        def prepare(report):
            report(0.0, tr("Reading the model…"))
            parts = ops.parts(self.win.doc)
            report(0.05, tr("Computing the toolpaths…"))
            return cam_job.compute(self.job, parts,
                                   report=lambda part: report(0.05 + 0.9 * part),
                                   drawing=self.win.doc.sheet)

        self.b_compute.setEnabled(False)
        return background.run(self.win, prepare, text=tr("Computing the toolpaths…"),
                              on_done=self._computed, on_error=self._failed)

    def _computed(self, notes):
        """The paths are there: the tree loses its marks and the model gets them drawn."""
        if not background.alive(self):
            return
        self.b_compute.setEnabled(True)
        self.notes = list(notes or [])
        if self.b_simulate.isChecked():
            self.b_simulate.setChecked(False)   # a simulation is of the paths from before
        self.refresh()
        self.win.hint.setText(self.notes[0] if self.notes
                              else tr("The toolpaths of the job are computed."))

    def _failed(self, exc):
        if not background.alive(self):
            return
        self.b_compute.setEnabled(True)
        QMessageBox.critical(self, tr("CAM Workspace"), str(exc))

    # ------------------------------------------------------------------ the simulation
    def simulate(self):
        """The Simulate tick: what is left of the stock after the job, in the background,
        as Compute runs the toolpaths. The job is returned, so a caller can wait for it."""
        def prepare(report):
            report(0.0, tr("Simulating the stock…"))
            stock = next((op.result["stock"] for op in self.job.operations
                          if op.enabled and op.result and op.result.get("stock") is not None),
                         None)
            if stock is None:
                return None
            res = (1.0 if stock.x1 - stock.x0 > SIM_LARGE_STOCK_MM
                   or stock.y1 - stock.y0 > SIM_LARGE_STOCK_MM else 0.5)
            sim = cam_sim.simulate(self.job, res)
            report(0.4, tr("Reading the model…"))
            heights = _model_heights(self.win.doc, stock, res)
            report(0.7, tr("Simulating the stock…"))
            return sim, cam_sim.summary(sim, heights, self.job), res

        self.b_simulate.setEnabled(False)
        self._sim_job = background.run(self.win, prepare, text=tr("Simulating the stock…"),
                                       on_done=self._simulated, on_error=self._sim_failed,
                                       on_cancel=self._sim_cancelled)
        return self._sim_job

    def _simulate(self, checked):
        """The Simulate tick: the stock as the job leaves it over the model, or the paths
        again when it goes off."""
        if checked:
            self.simulate()
            return
        self._sim = None
        self._sim_summary = None
        self._sim_res = None
        self._sim_solid = None
        self._preview()
        self._summary()

    def _simulated(self, result):
        """The simulation is there: the stock stands over the model in the colour of wood,
        instead of the paths."""
        if not background.alive(self):
            return
        self.b_simulate.setEnabled(True)
        self._sim_job = None
        if result is None:
            self.b_simulate.setChecked(False)   # a job without a 3D stock has nothing to show
            return
        if not self.b_simulate.isChecked():
            return                      # switched off or cancelled while it ran: nothing to show
        sim, summary, res = result
        self._sim = sim
        self._sim_summary = summary
        self._sim_res = res
        self._sim_solid = _stock_solid(sim)
        self._preview()
        self._summary()

    def _sim_failed(self, exc):
        if not background.alive(self):
            return
        self.b_simulate.setEnabled(True)
        self._sim_job = None
        QMessageBox.critical(self, tr("CAM Workspace"), str(exc))

    def _sim_cancelled(self):
        if not background.alive(self):
            return
        self.b_simulate.setEnabled(True)
        self._sim_job = None
        self.b_simulate.setChecked(False)

    # ------------------------------------------------------------------ the preview
    def _preview(self, *_):
        """The paths over the model, the way the 3D mill dialog draws them: the selected
        operation, or all of them with "Show all". With Simulate on it is the stock as the
        job leaves it instead: one see-through solid in the colour of wood."""
        if self._sim_solid is not None:
            self.win.view.set_overlay_lines(())
            self.win.view.set_overlay_solid(self._sim_solid, color=SIM_STOCK_COLOR, alpha=0.85)
            self._solid_shown = True
            return
        if self._solid_shown:           # only the solid this window put there goes away
            self.win.view.set_overlay_solid(None)
            self._solid_shown = False
        whole = self.b_show_all.isChecked()
        chosen = self.operation()
        lines = []
        for op in self.job.operations:
            if not op.result or not (whole or op is chosen):
                continue
            rough = op.kind in (cam_job.ROUGH_3D, cam_job.OFFSET_3D, cam_job.ADAPTIVE_3D,
                                cam_job.REST_3D)
            colour = ROUGH_COLOR if rough else FINISH_COLOR
            lines += [(path, colour, 1.2) for path in (op.result.get("paths") or ())]
        self.win.view.set_overlay_lines(lines)

    def clear_preview(self):
        """What this window drew over the model is gone again."""
        self._sim = None
        self._sim_summary = None
        self._sim_solid = None
        self.win.view.clear_overlay_lines()
        if self._solid_shown:
            self.win.view.clear_overlay_solid()
            self._solid_shown = False

    # ------------------------------------------------------------------ the result
    def save(self):
        """Save G-code…: the whole job as one program, named after the model."""
        if not self.can_save():
            return None
        path, _ = QFileDialog.getSaveFileName(self, tr("Save G-code"),
                                              self.win.export_name(".nc"),
                                              EXPORT_FILTERS["mill"])
        if not path:
            return None
        if not os.path.splitext(path)[1]:
            path += ".nc"
        try:
            with open(path, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(cam_job.gcode(self.job))
        except OSError as e:
            QMessageBox.critical(self, tr("CAM Workspace"), str(e))
            return None
        self.win.hint.setText(tr("G-code for the mill written to {path}").format(path=path))
        return path

    # ------------------------------------------------------------------ closing
    def done(self, result):
        self._leave()
        super().done(result)

    def closeEvent(self, event):
        self._leave()
        super().closeEvent(event)

    def _leave(self):
        """Once, by any road: what was drawn over the model goes away with the window."""
        if self._closed:
            return
        self._closed = True
        self.clear_preview()
        if getattr(self.win, "_cam_workspace", None) is self:
            self.win._cam_workspace = None


class CamToolLibraryDialog(QDialog):
    """Cutter library…: the cutters you keep between jobs (volura/cam_tools.py).

    The list on the left is the shelf, the fields on the right the cutter that is picked;
    **Add** puts the fields on the shelf as a new cutter, **Duplicate** copies the picked
    one and **Remove** takes it away. What is changed here is written to the library file
    when the dialog closes.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.library = cam_tools.Library.load()
        self._building = False
        self.setWindowTitle(tr("Cutter library"))
        lay = QVBoxLayout(self)
        split = QSplitter(self)
        split.addWidget(self._list())
        split.addWidget(self._fields())
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 1)
        lay.addWidget(split, 1)
        lay.addLayout(self._buttons())
        self._reload()

    def _list(self):
        """The shelf: every cutter on it, in its own line."""
        self.list = QListWidget()
        self.list.setAccessibleName(tr("Cutter library"))
        self.list.currentRowChanged.connect(self._picked)
        return self.list

    def _fields(self):
        """The numbers of the cutter that is picked, editable."""
        box = QGroupBox(tr("Cutter"))
        form = QFormLayout(box)
        self.f_name = QLineEdit()
        self.f_kind = self._kind_combo()
        self.f_diameter = self._spin(0.1, 50.0, 0.1, 2)
        self.f_flutes = self._spin(1, 20, 1, 0)
        self.f_length = self._spin(1.0, 500.0, 1.0, 1)
        self.f_stickout = self._spin(0.0, 500.0, 1.0, 1)
        self.f_holder = self._spin(0.0, 100.0, 0.1, 2)
        self.f_notes = QLineEdit()
        form.addRow(tr("Name"), self.f_name)
        form.addRow(tr("Cutter"), self.f_kind)
        form.addRow(tr("Diameter"), self.f_diameter)
        form.addRow(tr("Flutes"), self.f_flutes)
        form.addRow(tr("Length"), self.f_length)
        form.addRow(tr("Stickout"), self.f_stickout)
        form.addRow(tr("Holder"), self.f_holder)
        form.addRow(tr("Notes"), self.f_notes)
        for widget in (self.f_diameter, self.f_flutes, self.f_length, self.f_stickout,
                       self.f_holder):
            widget.valueChanged.connect(self._edited)
        self.f_name.editingFinished.connect(self._edited)
        self.f_kind.currentIndexChanged.connect(self._edited)
        self.f_notes.editingFinished.connect(self._edited)
        return box

    @staticmethod
    def _kind_combo() -> QComboBox:
        """The shapes a library cutter can have, in the words of the user."""
        box = QComboBox()
        for data, label in LIBRARY_TOOL_KINDS:
            box.addItem(tr(label), data)
        return box

    @staticmethod
    def _spin(lo, hi, step, decimals) -> QDoubleSpinBox:
        """A number box of the dialog, with the range of the field it keeps."""
        box = QDoubleSpinBox()
        box.setDecimals(decimals)
        box.setRange(lo, hi)
        box.setSingleStep(step)
        return box

    def _buttons(self):
        """What one does with the shelf: add, copy, take away, and go."""
        row = QHBoxLayout()
        self.b_add = QPushButton(tr("Add"))
        self.b_duplicate = QPushButton(tr("Duplicate"))
        self.b_remove = QPushButton(tr("Remove"))
        self.b_add.setToolTip(tr("The numbers in the fields as a new cutter on the shelf"))
        self.b_duplicate.setToolTip(tr("A copy of the picked cutter, right behind it"))
        self.b_remove.setToolTip(tr("The picked cutter off the shelf"))
        for button in (self.b_add, self.b_duplicate, self.b_remove):
            row.addWidget(button)
        row.addStretch(1)
        self.b_close = QPushButton(tr("Close"))
        self.b_close.setToolTip(tr("The shelf as it is now, back in the library file"))
        row.addWidget(self.b_close)
        self.b_add.clicked.connect(self.add_picked)
        self.b_duplicate.clicked.connect(self.duplicate_picked)
        self.b_remove.clicked.connect(self.remove_picked)
        self.b_close.clicked.connect(self.accept)
        return row

    # ------------------------------------------------------------ the shelf, changed
    def picked(self):
        """The cutter that is picked, or None when the list is empty."""
        row = self.list.currentRow()
        return self.library.tools[row] if 0 <= row < len(self.library.tools) else None

    def add_picked(self):
        """The "Add" button: the fields as a new cutter on the shelf."""
        tool = self.library.add(self._from_fields())
        self._reload(select=tool.id)
        self.library.save()
        return tool

    def duplicate_picked(self):
        """The "Duplicate" button: a copy of the picked cutter, with a name of its own."""
        tool = self.picked()
        copy = self.library.duplicate(tool.id) if tool is not None else None
        if copy is not None:
            self._reload(select=copy.id)
            self.library.save()
        return copy

    def remove_picked(self):
        """The "Remove" button: the picked cutter off the shelf."""
        tool = self.picked()
        gone = self.library.remove(tool.id) if tool is not None else False
        if gone:
            self._reload()
            self.library.save()
        return gone

    def _from_fields(self) -> cam_tools.LibraryTool:
        """What the fields say, as a cutter of the library."""
        return cam_tools.LibraryTool(
            name=self.f_name.text().strip(), kind=self.f_kind.currentData(),
            diameter=self.f_diameter.value(), flutes=int(self.f_flutes.value()),
            length=self.f_length.value(), stickout=self.f_stickout.value(),
            holder_d=self.f_holder.value(), notes=self.f_notes.text())

    def _edited(self, *_):
        """A change of the fields of the picked cutter: the shelf follows right away."""
        if self._building:
            return
        tool = self.picked()
        if tool is None:
            return
        self.library.update(tool.id, **vars(self._from_fields()))
        self._reload()

    # ------------------------------------------------------------ the list, kept in step
    def _reload(self, select=None):
        """The list from the shelf, with the fields of the picked cutter in them; `select`
        says which cutter the list picks afterwards."""
        self._building = True
        try:
            keep = self.list.currentRow()
            self.list.clear()
            for tool in self.library.tools:
                self.list.addItem(tr("{name} ({d} mm)").format(
                    name=tool.name or tr("Cutter"), d=f"{tool.diameter:g}"))
            row = next((n for n, t in enumerate(self.library.tools)
                        if select is not None and t.id == select), keep)
            self.list.setCurrentRow(max(0, min(row, len(self.library.tools) - 1))
                                    if self.library.tools else -1)
        finally:
            self._building = False
        self._show_fields()

    def _picked(self, *_):
        """Another cutter picked: the fields show it."""
        if not self._building:
            self._show_fields()

    def _show_fields(self):
        """The fields from the picked cutter."""
        tool = self.picked()
        self._building = True
        try:
            empty = tool is None
            self.f_name.setEnabled(not empty)
            self.f_kind.setEnabled(not empty)
            for box in (self.f_diameter, self.f_flutes, self.f_length, self.f_stickout,
                        self.f_holder, self.f_notes):
                box.setEnabled(not empty)
            if not empty:
                self.f_name.setText(tool.name)
                index = self.f_kind.findData(tool.kind)
                self.f_kind.setCurrentIndex(index if index >= 0 else 0)
                self.f_diameter.setValue(tool.diameter)
                self.f_flutes.setValue(tool.flutes)
                self.f_length.setValue(tool.length)
                self.f_stickout.setValue(tool.stickout)
                self.f_holder.setValue(tool.holder_d)
                self.f_notes.setText(tool.notes)
        finally:
            self._building = False

    def done(self, result):
        """Going away with the shelf: what is on it is written back to the library file."""
        self.library.save()
        super().done(result)