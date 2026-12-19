"""The general dialogs of the window: Simplify Model, Lattice Infill, Seam Position, Model Info and
Preferences.

The quality slider of Tools > Simplify Model and the cell, the walls and the shell of
3D Printing > Lattice Infill, both with a live estimate of what they do; the seam of one part of
Tools > Seam Position…; the pages of Window > Model Info (units, statistics and print bed) and of
Window > Preferences (general, display, drawing, printers, 3D mouse, AI assistant and the editable
shortcuts). The window they talk to and the actions that open them live in `volura/app.py`.
"""
from __future__ import annotations

import threading

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox,
                               QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout,
                               QHeaderView, QInputDialog, QLabel, QLineEdit, QKeySequenceEdit,
                               QListWidget, QListWidgetItem, QProgressBar, QPushButton,
                               QSlider, QSpinBox, QStackedWidget, QTreeWidget,
                               QTreeWidgetItem, QVBoxLayout, QWidget)

from . import ai_models, background, i18n, keyschemes, lattice, ops, part_favourites, seam
from . import printer_link, theme
from .i18n import tr, tr_noop
from .panels import note
from .tools import format_length, set_length_precision


PRINTERS = [
    ("Bambu Lab X1 / P1 / A1", (256, 256, 256)),
    ("Bambu Lab A1 mini", (180, 180, 180)),
    ("Prusa MK4 / MK3S", (250, 210, 220)),
    ("Prusa MINI", (180, 180, 180)),
    ("Prusa XL", (360, 360, 360)),
    ("Creality Ender 3", (220, 220, 250)),
    ("Creality K1", (220, 220, 250)),
    ("Voron 2.4 (350)", (350, 350, 340)),
]

# The materials on the Printer Setup page: name and density in g/cm³. The dialog adds a
# "Custom" choice with an editable density, so an unusual spool is not left out.
FILAMENT_MATERIALS = [
    ("PLA", 1.24),
    ("PETG", 1.27),
    ("ABS", 1.04),
    ("ASA", 1.07),
    ("TPU", 1.21),
    ("Nylon", 1.14),
]


# The choices of Preferences > Display > Line width: text and factor of the drawn widths.
LINE_WIDTHS = [(tr_noop("Normal"), 1.0), (tr_noop("Thick"), 1.5),
               (tr_noop("Thicker"), 2.0), (tr_noop("Thickest"), 3.0)]


class SimplifyDialog(QDialog):
    """Tools > Simplify Model: a quality slider and a live estimate of the result.

    The slider has the fixed steps of ops.SIMPLIFY_STEPS; under it the maximum deviation
    in mm and what that step does. The "N triangles -> M triangles" estimate runs in the
    background (no progress dialog, so the slider never stutters on a big model) and only
    the last calculation counts: an older one that finishes later is ignored. OK returns
    the chosen tolerance; the window does the actual simplification."""

    def __init__(self, win, groups):
        super().__init__(win)
        self.win = win
        self.groups = list(groups)
        self.tolerance = ops.SIMPLIFY_DEFAULT_TOLERANCE
        self.preview_before = self.preview_after = None
        self.manifolds = {}             # group id -> its closed manifold (None: not closed)
        self._manifold_lock = threading.Lock()
        self._token = 0
        self._job = None
        self.setWindowTitle(tr("Simplify Model"))
        lay = QVBoxLayout(self)

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, len(ops.SIMPLIFY_STEPS) - 1)
        self.slider.setPageStep(1)
        self.slider.setValue(self._default_index())
        lay.addWidget(self.slider)

        self.tol_label = QLabel()
        lay.addWidget(self.tol_label)
        self.desc_label = QLabel()
        self.desc_label.setWordWrap(True)
        lay.addWidget(self.desc_label)
        self.preview_label = QLabel()
        self.preview_label.setWordWrap(True)
        lay.addWidget(self.preview_label)
        if any(ops.has_painted_faces(g) for g in self.groups):
            warn = QLabel(tr("Painted face colors are lost; the parts keep the group color."))
            warn.setWordWrap(True)
            lay.addWidget(warn)

        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

        self.slider.valueChanged.connect(self._step_changed)
        self._step_changed(self.slider.value())

    @staticmethod
    def _default_index():
        for i, (tol, _d) in enumerate(ops.SIMPLIFY_STEPS):
            if tol == ops.SIMPLIFY_DEFAULT_TOLERANCE:
                return i
        return len(ops.SIMPLIFY_STEPS) // 2

    def _step_changed(self, index):
        tol, desc = ops.SIMPLIFY_STEPS[index]
        self.tolerance = tol
        self.tol_label.setText(tr("Maximum deviation: {tol} mm").format(tol=tol))
        self.desc_label.setText(tr(desc))
        self._estimate()

    def _estimate(self):
        """Estimate the triangle count after simplifying, off the GUI thread."""
        if self._job is not None and not self._job.done:
            self._job.cancel()
        self._token += 1
        token = self._token
        self.preview_before = self.preview_after = None
        self.preview_label.setText(tr("Calculating…"))
        groups, tol = list(self.groups), self.tolerance
        manifolds, lock = self.manifolds, self._manifold_lock

        def task(report):
            report(0.0)
            before = after = 0
            for g in groups:
                # the manifold of a group is made once (seconds on a big model); every
                # step of the slider after that is only manifold's own simplify
                with lock:              # a quick second step waits instead of doing it again
                    if g.id not in manifolds:
                        try:
                            manifolds[g.id] = ops.closed_manifold(g)
                        except ValueError:
                            manifolds[g.id] = None
                m = manifolds[g.id]
                if m is None:
                    continue
                before += m.num_tri()
                after += m.simplify(tol).num_tri()
            return before, after

        def done(result):
            # the dialog may be closed and deleted while the estimate was on its way
            if token == self._token and background.alive(self.preview_label):
                self._show_estimate(*result)

        self._job = background.run(None, task, text=tr("Calculating…"), can_cancel=False,
                                   show_dialog=False, on_done=done)

    def _show_estimate(self, before, after):
        self.preview_before, self.preview_after = before, after
        if before <= 0:
            self.preview_label.setText(tr("Nothing to simplify."))
            return
        pct = round(100 * (before - after) / before)
        self.preview_label.setText(
            tr("{before} triangles -> {after} triangles ({pct} % fewer)")
            .format(before=before, after=after, pct=pct))


class LatticeDialog(QDialog):
    """3D Printing > Lattice Infill: the cell of the lattice, its walls and its shell.

    Under the spin boxes and the "open bottom" switch a line says what the lattice does to
    the parts - "about 35 % of the solid part, 42 g of filament less". That line runs in the
    background (no progress dialog, so the spin boxes never stutter on a big model) and only
    the last calculation counts: an older one that finishes later is ignored. A part too big
    for a lattice answers with the advice of `lattice.estimate` in that same line. OK returns
    the choices and the manifolds it has read already; the window does the filling.
    """

    def __init__(self, win, groups):
        super().__init__(win)
        self.win = win
        self.groups = list(groups)
        self.manifolds = {}                   # group id -> its closed manifold (None: not one)
        self._lock = threading.Lock()
        self._token = 0
        self._job = None
        s = win.settings
        self.cell = float(s.lattice_cell)
        self.thickness = float(s.lattice_thickness)
        self.shell = float(s.lattice_shell)
        self.open_bottom = bool(s.lattice_open_bottom)
        self.setWindowTitle(tr("Lattice Infill"))
        self.setMinimumWidth(340)
        form = QFormLayout(self)
        self.cell_sp = self._spin(lattice.CELL_MIN, lattice.CELL_MAX, self.cell, 0.5)
        self.thickness_sp = self._spin(lattice.THICKNESS_MIN, lattice.THICKNESS_MAX,
                                       self.thickness, 0.1)
        self.shell_sp = self._spin(lattice.SHELL_MIN, lattice.SHELL_MAX, self.shell, 0.2)
        self.open_cb = QCheckBox(tr("Open bottom"))
        self.open_cb.setChecked(self.open_bottom)
        self.preview_label = QLabel()
        self.preview_label.setWordWrap(True)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        form.addRow(tr("Cell size"), self.cell_sp)
        form.addRow(tr("Wall thickness"), self.thickness_sp)
        form.addRow(tr("Shell"), self.shell_sp)
        form.addRow(self.open_cb)
        form.addRow(self.preview_label)
        form.addRow(bb)
        self.cell_sp.valueChanged.connect(self._changed)
        self.thickness_sp.valueChanged.connect(self._changed)
        self.shell_sp.valueChanged.connect(self._changed)
        self.open_cb.toggled.connect(lambda _on: self._changed())
        self._estimate()

    @staticmethod
    def _spin(lo, hi, value, step):
        sp = QDoubleSpinBox()
        sp.setRange(lo, hi)
        sp.setDecimals(2)
        sp.setSuffix(" mm")
        sp.setSingleStep(step)
        sp.setValue(value)
        return sp

    def _changed(self):
        """Take the choices as they are now and ask for a new estimate of the weight."""
        self.cell = float(self.cell_sp.value())
        self.thickness = float(self.thickness_sp.value())
        self.shell = float(self.shell_sp.value())
        self.open_bottom = self.open_cb.isChecked()
        self._estimate()

    def _estimate(self):
        """What the parts weigh with this lattice, off the GUI thread."""
        if self._job is not None and not self._job.done:
            self._job.cancel()
        self._token += 1
        token = self._token
        self.preview_label.setText(tr("Calculating…"))
        groups = list(self.groups)
        cell, thickness, shell = self.cell, self.thickness, self.shell
        manifolds, lock = self.manifolds, self._lock

        def task(report):
            report(0.0)
            solid = filled = 0.0
            for g in groups:
                # the manifold of a group is read once (seconds on a big model); every turn
                # of a spin box after that only measures the lattice in a piece of it
                with lock:              # a quick second step waits instead of doing it again
                    if g.id not in manifolds:
                        try:
                            manifolds[g.id] = ops.closed_manifold(g)
                        except ValueError:
                            manifolds[g.id] = None
                m = manifolds[g.id]
                if m is None or m.is_empty():
                    continue
                try:
                    solid += m.volume()
                    filled += lattice.estimate(m, cell, thickness, shell)["volume"]
                except ValueError as e:      # too big for a lattice: the line says so
                    return solid, filled, str(e)
            return solid, filled, None

        def done(result):
            # the dialog may be closed and deleted while the estimate was on its way
            if token == self._token and background.alive(self.preview_label):
                self._show_estimate(*result)

        self._job = background.run(None, task, text=tr("Calculating…"), can_cancel=False,
                                   show_dialog=False, on_done=done)

    def _show_estimate(self, solid, filled, error):
        if error:
            self.preview_label.setText(error)
            return
        if solid <= 0.0:
            self.preview_label.setText(tr("These parts are not closed volumes."))
            return
        density = float(self.win.settings.filament_density)
        grams = (solid - filled) / 1000.0 * density
        self.preview_label.setText(
            tr("About {pct} % of the solid part: {grams:.0f} g of filament less.")
            .format(pct=round(100 * filled / solid), grams=grams))


class SeamDialog(QDialog):
    """Tools > Seam Position…: where the Z seam of one part sits, on its own.

    The choices are the ones of the Seam of the slice dialog, plus the face the part is asked
    about: "At the selected face" puts the seam of this part alone at the side face that is
    selected, while the rest of the print keeps the seam of the slice dialog. The point itself is
    where the face says (see `seam.point_from_face`); without a side face of the part selected
    there is no point to go at, and OK waits for one."""

    def __init__(self, win, mode, point=None):
        super().__init__(win)
        self.setWindowTitle(tr("Seam Position…"))
        self._point = point
        form = QFormLayout(self)
        self.modes = QComboBox()
        for m in seam.MODES:
            self.modes.addItem(tr(seam.label_of(m)), m)
        self.modes.setCurrentIndex(max(0, self.modes.findData(mode if mode in seam.MODES
                                                             else "profile")))
        form.addRow(tr("Seam"), self.modes)
        self.info = QLabel("")
        form.addRow(self.info)
        self.bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, self)
        self.bb.accepted.connect(self.accept)
        self.bb.rejected.connect(self.reject)
        form.addRow(self.bb)
        self.modes.currentIndexChanged.connect(self._check)
        self._check()

    def _check(self):
        """OK only when the chosen seam has a point to go at: a seam at the selected face needs
        that face, and the note says where the seam will run."""
        mode = self.modes.currentData()
        if mode == "point" and self._point is None:
            self.info.setText(tr("First select one side face of the part."))
            self.bb.button(QDialogButtonBox.Ok).setEnabled(False)
            return
        self.info.setText(tr("The seam runs up the side of the selected face.")
                          if mode == "point" else "")
        self.bb.button(QDialogButtonBox.Ok).setEnabled(True)

    def picked_mode(self):
        """The seam mode the dialog was accepted with."""
        return self.modes.currentData()

    def picked_point(self):
        """The point of a seam at the selected face, None for every other mode."""
        return self._point if self.modes.currentData() == "point" else None


class PageDialog(QDialog):
    """A dialog with the pages on the left and their content on the right, like SketchUp."""
    SIZE = (640, 440)

    def __init__(self, win, title, pages, page=0):
        super().__init__(win)
        self.win = win
        self.page_titles = list(pages)
        self.setWindowTitle(title)
        self.resize(*self.SIZE)
        lay = QVBoxLayout(self)
        body = QHBoxLayout()
        self.pages_list = QListWidget()
        self.pages_list.setFixedWidth(140)
        for name in pages:
            QListWidgetItem(name, self.pages_list)
        self.stack = QStackedWidget()
        body.addWidget(self.pages_list)
        body.addWidget(self.stack, 1)
        lay.addLayout(body)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self.pages_list.currentRowChanged.connect(self.stack.setCurrentIndex)
        self.select_page(page)

    def add_page(self, widget):
        index = self.stack.addWidget(widget)
        if index == self.pages_list.currentRow():
            # the page asked for was chosen before the subclass built its pages
            self.stack.setCurrentIndex(index)
        return widget

    def select_page(self, page):
        if isinstance(page, str):
            if page not in self.page_titles:     # the English title, or one in another language
                english = [i18n.source_text(t) for t in self.page_titles]
                page = (tr(page) if tr(page) in self.page_titles
                        else self.page_titles[english.index(i18n.source_text(page))])
            page = self.page_titles.index(page)
        page = max(0, min(len(self.page_titles) - 1, int(page)))
        self.pages_list.setCurrentRow(page)
        self.stack.setCurrentIndex(page)

    def accept(self):
        self.apply()
        super().accept()

    def apply(self):
        """Subclasses store what is on their pages here."""


class ModelInfoDialog(PageDialog):
    """Window > Model Info: Units, Statistics and Print Bed (SketchUp 2017)."""

    PAGES = (tr("Units"), tr("Statistics"), tr("Print Bed"))
    SIZE = (660, 430)

    def __init__(self, win, page=0):
        super().__init__(win, tr("Model Info"), self.PAGES, page)
        self._build_units()
        self._build_statistics()
        self._build_bed()
        self.refresh_statistics()
        self.pages_list.currentRowChanged.connect(self._page_shown)
        self._page_shown(self.pages_list.currentRow())

    def _page_shown(self, row):
        if row == 1:
            self.refresh_statistics()

    def _build_units(self):
        page = QWidget()
        form = QFormLayout(page)
        snap = self.win.settings.length_snap
        box = QGroupBox(tr("Length"))
        inner = QFormLayout(box)
        self.snap_on = QCheckBox(tr("Enable length snapping"))
        self.snap_on.setChecked(snap > 0)
        self.snap = QDoubleSpinBox()
        self.snap.setRange(0.01, 100)
        self.snap.setDecimals(2)
        self.snap.setSingleStep(0.5)
        self.snap.setSuffix(" mm")
        self.snap.setValue(snap or 1.0)
        self.snap.setEnabled(snap > 0)
        self.snap_on.toggled.connect(self.snap.setEnabled)
        self.snap.setToolTip(tr("Lengths that do not snap to a point or edge are rounded to this, "
                                "like 'Length Snapping' in SketchUp."))
        inner.addRow(self.snap_on)
        inner.addRow(tr("Round to"), self.snap)
        self.precision = QComboBox()
        self.precision.addItems(["0", "0.0", "0.00"])
        self.precision.setCurrentIndex(min(self.win.settings.length_precision, 2))
        self.sample = QLabel()
        self.precision.currentIndexChanged.connect(self._show_sample)
        self._show_sample()
        inner.addRow(tr("Display precision"), self.precision)
        inner.addRow(tr("Sample"), self.sample)
        form.addRow(box)
        form.addRow(note(tr("The display precision is the number of decimals of the Measurements "
                            "input and of the dimensions in the drawing window, like 'Precision' "
                            "in SketchUp.")))
        form.addRow(note(tr("The print bed and the printer are on the Print Bed page.")))
        self.add_page(page)

    def _show_sample(self):
        self.sample.setText(format_length(123.456, self.precision.currentIndex()))

    def _build_statistics(self):
        page = QWidget()
        form = QFormLayout(page)
        self.stats = {}
        # keyed by the English label, shown translated
        for label in (tr_noop("Groups"), tr_noop("Loose faces"), tr_noop("Loose edges"),
                      tr_noop("Total volume")):
            value = QLabel()
            form.addRow(tr(label), value)
            self.stats[label] = value
        form.addRow(note(tr("The volume is the sum of all closed parts: every group and every "
                            "loose shape that forms a closed volume.")))
        self.add_page(page)

    def refresh_statistics(self):
        doc = self.win.doc
        self.stats["Groups"].setText(str(len(doc.groups)))
        self.stats["Loose faces"].setText(str(len(doc.root.F)))
        self.stats["Loose edges"].setText(str(len(doc.root.E)))
        volume = sum(p.manifold.volume() for p in ops.parts(doc) if p.manifold is not None)
        self.stats["Total volume"].setText(f"{volume / 1000:.3f} cm³")

    def _build_bed(self):
        page = QWidget()
        form = QFormLayout(page)
        self.printer = QComboBox()
        self.printer.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.printer.addItem(tr("Custom"), None)
        for name, size in PRINTERS:
            self.printer.addItem(f"{name}  ({size[0]}×{size[1]}×{size[2]})", size)
        self.bed_spins = []
        for label, v in zip((tr("Bed X"), tr("Bed Y"), tr("Height Z")), self.win.settings.bed_size):
            sp = QDoubleSpinBox()
            sp.setRange(10, 2000)
            sp.setSuffix(" mm")
            sp.setValue(v)
            self.bed_spins.append(sp)
            form.addRow(label, sp)

        def preset(i):
            size = self.printer.itemData(i)
            if size:
                for sp, v in zip(self.bed_spins, size):
                    sp.setValue(v)
        self.printer.currentIndexChanged.connect(preset)
        form.insertRow(0, tr("Printer"), self.printer)
        form.addRow(note(tr("The bed sets the grid of the drawing area and the limits of the "
                            "print check.")))
        box = QGroupBox(tr("Filament"))
        inner = QFormLayout(box)
        self.filament = QComboBox()
        for name, density in FILAMENT_MATERIALS:
            self.filament.addItem(f"{name} ({density} g/cm³)", (name, density))
        self.filament.addItem(tr("Custom"), ("Custom", None))
        self.filament_density = QDoubleSpinBox()
        self.filament_density.setRange(0.1, 20.0)
        self.filament_density.setDecimals(2)
        self.filament_density.setSuffix(" g/cm³")
        self.filament_diameter = QDoubleSpinBox()
        self.filament_diameter.setRange(0.5, 5.0)
        self.filament_diameter.setDecimals(2)
        self.filament_diameter.setSingleStep(0.05)
        self.filament_diameter.setSuffix(" mm")
        self.filament_price = QDoubleSpinBox()
        self.filament_price.setRange(0.0, 100000.0)
        self.filament_price.setDecimals(2)
        self.filament_price.setSuffix(" " + tr("per kg"))
        self.print_shell = QDoubleSpinBox()
        self.print_shell.setRange(0.0, 5.0)
        self.print_shell.setDecimals(2)
        self.print_shell.setSingleStep(0.2)
        self.print_shell.setSuffix(" mm")
        self.print_shell.setToolTip(tr("Thickness of the walls and of the top and bottom "
                                       "of a print, as your slicer prints them."))
        self.print_infill = QSpinBox()
        self.print_infill.setRange(0, 100)
        self.print_infill.setSuffix(" %")
        self.print_infill.setToolTip(tr("How much of the inside of a print is filled; the "
                                        "rest is empty space."))
        s = self.win.settings
        self.filament.setCurrentIndex(max(
            (i for i in range(self.filament.count())
             if self.filament.itemData(i)[0] == s.filament_material),
            default=self.filament.count() - 1))
        self.filament_density.setValue(s.filament_density)
        self.filament_diameter.setValue(s.filament_diameter)
        self.filament_price.setValue(s.filament_price)
        self.print_shell.setValue(s.print_shell)
        self.print_infill.setValue(s.print_infill)

        def pick_material(i):
            density = self.filament.itemData(i)[1]
            self.filament_density.setEnabled(density is None)
            if density is not None:
                self.filament_density.setValue(density)
        self.filament.currentIndexChanged.connect(pick_material)
        pick_material(self.filament.currentIndex())
        inner.addRow(tr("Material"), self.filament)
        inner.addRow(tr("Density"), self.filament_density)
        inner.addRow(tr("Filament diameter"), self.filament_diameter)
        inner.addRow(tr("Price"), self.filament_price)
        inner.addRow(tr("Walls and top/bottom"), self.print_shell)
        inner.addRow(tr("Infill"), self.print_infill)
        form.addRow(box)
        form.addRow(note(tr("Entity Info shows the weight and cost of a selected part with "
                            "these walls and this infill; a print that is solid uses the most.")))
        self.add_page(page)

    def apply(self):
        s = self.win.settings
        s.length_snap = self.snap.value() if self.snap_on.isChecked() else 0.0
        s.length_precision = self.precision.currentIndex()
        s.bed_size = tuple(sp.value() for sp in self.bed_spins)
        name, density = self.filament.currentData()
        s.filament_material = name
        s.filament_density = density if density is not None else self.filament_density.value()
        s.filament_diameter = self.filament_diameter.value()
        s.filament_price = self.filament_price.value()
        s.print_shell = self.print_shell.value()
        s.print_infill = self.print_infill.value()
        s.save()
        set_length_precision(s.length_precision)
        self.win.view.update()


class PreferencesDialog(PageDialog):
    """Window > Preferences: General, Display, Drawing, Printers, 3D Mouse, AI assistant
    and Shortcuts.

    The four first pages hold what SketchUp 2017 has there; Printers is Volura's own: the
    printers on the network that File > Slice can send a G-code straight to."""

    PAGES = (tr("General"), tr("Display"), tr("Drawing"), tr("Printers"), tr("3D Mouse"),
             tr("AI assistant"), tr("Shortcuts"))
    SIZE = (680, 470)
    SPEED_STEPS = 20                       # slider 1..40 = speed 0.05..2 times

    def __init__(self, win, page=0):
        super().__init__(win, tr("Preferences"), self.PAGES, page)
        self._build_general()
        self._build_looks()
        self._build_drawing()
        self._build_printers()
        self._build_spacemouse()
        self._build_ai()
        self.shortcuts = ShortcutsPanel(win)
        self.add_page(self.shortcuts)
        self.pages_list.currentRowChanged.connect(self._page_shown)
        self._page_shown(self.pages_list.currentRow())

    def _page_shown(self, row):
        if row == self._ai_page and self._ai_job is None:
            self._refresh_ai()          # only this page wants the hardware scan

    def _build_general(self):
        page = QWidget()
        form = QFormLayout(page)
        self.segments = QSpinBox()
        self.segments.setRange(8, 512)
        self.segments.setValue(self.win.settings.circle_segments)
        self.segments.setToolTip(tr("Number of segments of a circle, arc or polygon. While "
                                    "drawing, type for example 32s to change it for that shape."))
        form.addRow(tr("Circle segments"), self.segments)
        form.addRow(note(tr("The more segments, the rounder a circle looks and the longer "
                            "drawing and exporting take.")))
        self.updates = QCheckBox(tr("Check for updates at startup"))
        self.updates.setChecked(self.win.settings.check_updates)
        self.updates.setToolTip(tr("Once a day Volura checks on GitHub whether there is a newer "
                                   "version."))
        form.addRow(self.updates)
        self.ask_simplify = QCheckBox(tr("Ask to simplify a large import"))
        self.ask_simplify.setChecked(self.win.settings.ask_simplify_import)
        self.ask_simplify.setToolTip(tr("After importing a model with many triangles, ask "
                                        "whether to simplify it to keep Volura fast."))
        form.addRow(self.ask_simplify)
        self.language = QComboBox()
        self.language.addItem(tr("System"), i18n.SYSTEM)
        for code, name in i18n.LANGUAGES:       # language names stay in their own language
            self.language.addItem(name, code)
        self.language.setCurrentIndex(max(0, self.language.findData(i18n.saved_choice())))
        self.language.setToolTip(tr("System uses the language of Windows (English if Volura "
                                    "does not have it)."))
        form.addRow(tr("Language"), self.language)
        form.addRow(note(tr("Takes effect after restarting Volura.")))
        self.scheme = QComboBox()
        self.scheme.addItem(tr("SketchUp (default)"), keyschemes.SKETCHUP)
        self.scheme.addItem(tr("Fusion"), keyschemes.FUSION_SCHEME)
        self.scheme.setCurrentIndex(max(0, self.scheme.findData(self.win.settings.key_scheme)))
        self.scheme.setToolTip(tr("The keys of the commands and what the middle mouse button "
                                  "does in the 3D view."))
        form.addRow(tr("Keyboard and mouse:"), self.scheme)
        form.addRow(note(tr("Fusion has the keys and the middle mouse button of Autodesk "
                            "Fusion; the shortcuts you changed yourself stay as they are.")))
        self.add_page(page)

    def _build_looks(self):
        page = QWidget()
        form = QFormLayout(page)
        self.theme = QComboBox()
        for key, label in theme.CHOICES:
            self.theme.addItem(label, key)
        self.theme.setCurrentIndex(max(0, self.theme.findData(self.win.settings.theme)))
        self.theme.setToolTip(tr("System follows the Windows setting (light or dark)."))
        form.addRow(tr("Theme"), self.theme)
        form.addRow(note(tr("In the dark theme the sheet on the 2D worksheet stays light, so the "
                            "layer colors stay readable, and the 3D window gets a muted gray "
                            "background.")))
        self.colour_blind = QCheckBox(tr("Colour-blind friendly colours"))
        self.colour_blind.setChecked(self.win.settings.colour_blind)
        self.colour_blind.setToolTip(tr("Colours in the print preview that people with red-green "
                                        "colour blindness can tell apart"))
        form.addRow(self.colour_blind)
        self.line_width = QComboBox()
        for label, scale in LINE_WIDTHS:
            self.line_width.addItem(tr(label), scale)
        self.line_width.setCurrentIndex(max(
            0, self.line_width.findData(self.win.settings.line_scale)))
        self.line_width.setToolTip(tr("How thick the edges and guides are drawn, for screens or "
                                      "eyes on which thin lines are hard to see"))
        form.addRow(tr("Line width"), self.line_width)
        self.add_page(page)

    def _build_spacemouse(self):
        page = QWidget()
        form = QFormLayout(page)
        s = self.win.settings
        self.sm_on = QCheckBox(tr("Use a 3Dconnexion 3D mouse"))
        self.sm_on.setChecked(s.spacemouse)
        form.addRow(self.sm_on)
        self.sm_speed = QSlider(Qt.Horizontal)
        self.sm_speed.setRange(1, 2 * self.SPEED_STEPS)
        self.sm_speed.setValue(round(s.spacemouse_speed * self.SPEED_STEPS))
        self.sm_speed.setToolTip(tr("How fast the model moves with the cap."))
        form.addRow(tr("Speed"), self.sm_speed)
        form.addRow(tr("Connection"), QLabel(self.win.spacemouse_status()))
        self.sm_live = QLabel(tr("move the cap to test"))
        form.addRow(tr("Motion"), self.sm_live)
        self.win.spacemouse.motion.connect(self._show_motion)
        self.win.spacemouse.command.connect(self._show_command)
        self.finished.connect(self._stop_live)
        form.addRow(note(tr("Works with the SpaceMouse (Wireless, Pro, Compact, Enterprise) and "
                            "older devices such as SpaceNavigator, SpaceExplorer and SpacePilot. "
                            "With 3DxWare installed you set up buttons and axes in the Volura "
                            "profile in 3DxWare; without a driver Volura reads the device itself.\n"
                            "Sliding the cap pans the model, pulling or pushing zooms, twisting and "
                            "tilting rotates the model. In 2D the cap pans and zooms the "
                            "worksheet.")))
        self.add_page(page)

    def _show_motion(self, m):
        self.sm_live.setText(tr("pan {tx:+.2f} {ty:+.2f} {tz:+.2f}   rotate {rx:+.2f} {ry:+.2f} "
                                "{rz:+.2f}").format(tx=m.tx, ty=m.ty, tz=m.tz,
                                                    rx=m.rx, ry=m.ry, rz=m.rz))

    def _show_command(self, name):
        self.sm_live.setText(tr("button: {name}").format(name=name))

    def _stop_live(self, *args):
        for signal, slot in ((self.win.spacemouse.motion, self._show_motion),
                             (self.win.spacemouse.command, self._show_command)):
            try:
                signal.disconnect(slot)
            except (RuntimeError, TypeError):
                pass

    def _build_drawing(self):
        page = QWidget()
        form = QFormLayout(page)
        self.split_lines = QCheckBox(tr("Split lines automatically"))
        self.split_lines.setChecked(True)
        self.split_lines.setEnabled(False)
        self.split_lines.setToolTip(tr("As in SketchUp: edges that cross always split each other, "
                                       "and a line across a face splits that face."))
        form.addRow(self.split_lines)
        form.addRow(note(tr("Volura always does this, like SketchUp; it is only shown here.")))
        self.overhang_limit = QSpinBox()
        self.overhang_limit.setRange(0, 89)
        self.overhang_limit.setSuffix("°")
        self.overhang_limit.setValue(self.win.settings.overhang_limit)
        self.overhang_limit.setToolTip(tr("Faces that hang over more steeply than this from the "
                                          "vertical need support; View > Face Style > Overhangs "
                                          "marks them."))
        form.addRow(tr("Overhang limit"), self.overhang_limit)
        self.min_wall = QDoubleSpinBox()
        self.min_wall.setRange(0.1, 10.0)
        self.min_wall.setSingleStep(0.1)
        self.min_wall.setDecimals(2)
        self.min_wall.setSuffix(" mm")
        self.min_wall.setValue(self.win.settings.min_wall)
        self.min_wall.setToolTip(tr("The thinnest wall your printer can lay down; View > Face "
                                    "Style > Thin Walls marks the faces that are thinner."))
        form.addRow(tr("Thinnest wall"), self.min_wall)
        self.add_page(page)

    # ------------------------------------------------------------------ printers
    def _build_printers(self):
        """Preferences > Printers: the printers a slice can go straight to."""
        page = QWidget()
        lay = QVBoxLayout(page)
        row = QHBoxLayout()
        self.printer_list = QListWidget()
        self.printer_list.setAccessibleName(tr("Printers"))
        self.printer_list.currentRowChanged.connect(self._show_printer)
        row.addWidget(self.printer_list, 1)
        side = QVBoxLayout()
        self.printer_add = QPushButton(tr("Add"))
        self.printer_add.setToolTip(tr("Put a new printer under the ones there are"))
        self.printer_add.clicked.connect(self._add_printer)
        self.printer_remove = QPushButton(tr("Remove"))
        self.printer_remove.setToolTip(tr("Take the chosen printer off the list"))
        self.printer_remove.clicked.connect(self._remove_printer)
        side.addWidget(self.printer_add)
        side.addWidget(self.printer_remove)
        side.addStretch(1)
        row.addLayout(side)
        lay.addLayout(row, 1)
        form = QFormLayout()
        self.p_name = QLineEdit()
        self.p_kind = QComboBox()
        for kind in printer_link.KINDS:
            self.p_kind.addItem(printer_link.kind_label(kind), kind)
        self.p_url = QLineEdit()
        self.p_url.setPlaceholderText("192.168.1.20:5000")
        self.p_key = QLineEdit()
        self.p_key.setEchoMode(QLineEdit.PasswordEchoOnEdit)
        self.p_key.setToolTip(tr("The key the printer wants; OctoPrint makes one under "
                                 "Settings > API, PrusaLink shows it on the printer itself"))
        form.addRow(tr("Name"), self.p_name)
        form.addRow(tr("Kind"), self.p_kind)
        form.addRow(tr("Address"), self.p_url)
        form.addRow(tr("API key"), self.p_key)
        lay.addLayout(form)
        under = QHBoxLayout()
        self.p_test = QPushButton(tr("Test connection"))
        self.p_test.clicked.connect(self._test_printer)
        under.addWidget(self.p_test)
        self.p_answer = QLabel()
        self.p_answer.setWordWrap(True)
        under.addWidget(self.p_answer, 1)
        lay.addLayout(under)
        self.p_notify = QCheckBox(tr("Tell me when a print finishes, stops or waits"))
        self.p_notify.setChecked(self.win.settings.print_notifications)
        self.p_notify.setToolTip(tr("A message on your desktop when a printer is done, stopped "
                                    "with an error or stands waiting for you; Volura asks every "
                                    "printer every thirty seconds, also when Window > Printer "
                                    "Status is closed"))
        lay.addWidget(self.p_notify)
        lay.addWidget(note(tr("OctoPrint, Klipper (Moonraker) and PrusaLink take their G-code "
                              "over the network; add one of them here and the print preview can "
                              "send a slice straight to it with Send to printer…. A printer is "
                              "kept once it has a name and an address.")))
        self.printers = list(self.win.settings.printers)
        self._printer_job = None
        self._printer_filling = True             # what is typed stays out of the list for now
        for field in (self.p_name, self.p_url, self.p_key):
            field.textChanged.connect(self._edit_printer)
        self.p_kind.currentIndexChanged.connect(self._edit_printer)
        self._reload_printers(0)
        self.add_page(page)

    def _reload_printers(self, row):
        """Fill the list with the names of the printers again and show the one at `row`."""
        row = max(-1, min(int(row), len(self.printers) - 1))
        self.printer_list.blockSignals(True)
        self.printer_list.clear()
        for conn in self.printers:
            QListWidgetItem(conn.name, self.printer_list)
        self.printer_list.setCurrentRow(row)
        self.printer_list.blockSignals(False)
        self._show_printer(row)

    def _chosen_printer(self) -> int:
        """The row of the printer the fields stand on, or -1 when there is none."""
        return self.printer_list.currentRow()

    def _printer_fields(self) -> printer_link.Connection:
        """What stands in the fields, as a connection."""
        return printer_link.Connection(self.p_name.text().strip(), self.p_kind.currentData(),
                                       self.p_url.text().strip(), self.p_key.text())

    def _show_printer(self, row):
        """The fields show the chosen printer; nothing chosen means nothing to type in."""
        conn = self.printers[row] if 0 <= row < len(self.printers) else None
        self._printer_filling = True
        kind = conn.kind if conn else "octoprint"
        self.p_name.setText(conn.name if conn else "")
        self.p_kind.setCurrentIndex(max(0, self.p_kind.findData(kind)))
        self.p_url.setText(conn.url if conn else "")
        self.p_key.setText(conn.api_key if conn else "")
        self._printer_filling = False
        for field in (self.p_name, self.p_kind, self.p_url, self.p_key):
            field.setEnabled(conn is not None)
        self.p_test.setEnabled(conn is not None)
        self.p_answer.clear()

    def _edit_printer(self, *_ignored):
        """What is typed goes into the chosen printer right away, its list line along."""
        row = self._chosen_printer()
        if self._printer_filling or not 0 <= row < len(self.printers):
            return
        self.printers[row] = self._printer_fields()
        item = self.printer_list.item(row)
        if item is not None and item.text() != self.printers[row].name:
            self.printer_list.blockSignals(True)
            item.setText(self.printers[row].name)
            self.printer_list.blockSignals(False)

    def _add_printer(self):
        """Add: an empty printer under the ones there are, ready to fill in."""
        self.printers.append(printer_link.Connection(tr("New printer"), "octoprint", ""))
        self._reload_printers(len(self.printers) - 1)
        self.p_url.setFocus()

    def _remove_printer(self):
        """Remove: the chosen printer out of the list; the fields follow."""
        row = self._chosen_printer()
        if not 0 <= row < len(self.printers):
            return
        del self.printers[row]
        self._reload_printers(row)

    def _test_printer(self):
        """Test connection: ask the printer what it is; the answer stands under the fields."""
        conn = self._printer_fields()
        if not conn.url:
            self.p_answer.setText(tr("Fill in the address of the printer first."))
            return
        self.p_answer.setText(tr("Speaking to the printer…"))
        self.p_test.setEnabled(False)

        def work(report):
            return printer_link.check(conn)

        def answered(what):
            self._printer_job = None
            self._show_answer(str(what))

        def failed(exc):
            self._printer_job = None
            self._show_answer(str(exc))

        self._printer_job = background.run(self, work, text=tr("Speaking to the printer…"),
                                           can_cancel=False, show_dialog=False,
                                           on_done=answered, on_error=failed)

    def _show_answer(self, text):
        """What the printer answered, or what went wrong; the button works again."""
        self.p_answer.setText(text)
        self.p_test.setEnabled(self._chosen_printer() >= 0)

    # ----------------------------------------------------------------- AI
    def _build_ai(self):
        """Preferences > AI assistant: the optional local model behind the AI."""
        page = QWidget()
        form = QFormLayout(page)
        self.ai_status = QLabel()
        self.ai_status.setWordWrap(True)
        self.ai_advice = QLabel()
        self.ai_advice.setWordWrap(True)
        self.ai_choice = QComboBox()
        self.ai_choice.setToolTip(tr("Which model to put on this computer, with its size "
                                     "and licence"))
        self.ai_download = QPushButton(tr("Download"))
        self.ai_download.clicked.connect(self._download_ai)
        self.ai_cancel = QPushButton(tr("Cancel"))
        self.ai_cancel.clicked.connect(self._cancel_ai)
        self.ai_cancel.hide()
        self.ai_remove = QPushButton(tr("Remove"))
        self.ai_remove.setToolTip(tr("Take the model and the runtime out of the AI folder "
                                     "again"))
        self.ai_remove.clicked.connect(self._remove_ai)
        buttons = QHBoxLayout()
        buttons.addWidget(self.ai_download)
        buttons.addWidget(self.ai_cancel)
        buttons.addWidget(self.ai_remove)
        buttons.addStretch(1)
        self.ai_progress = QProgressBar()
        self.ai_progress.setRange(0, 1000)
        self.ai_progress.setValue(0)
        self.ai_progress.setTextVisible(False)
        self.ai_progress.hide()
        form.addRow(tr("Status"), self.ai_status)
        form.addRow(tr("Advice"), self.ai_advice)
        form.addRow(tr("Model"), self.ai_choice)
        form.addRow(buttons)
        form.addRow(self.ai_progress)
        form.addRow(note(tr("The AI assistant thinks along while you work and can draw "
                            "what you describe. It runs completely locally with llama.cpp "
                            "and does not come with Volura: download it here when your "
                            "computer can run it. Nothing leaves your computer during the "
                            "download or afterwards.")))
        try:
            self._ai_data = ai_models.load_manifest()
        except (OSError, ValueError):
            self._ai_data = {}
        self._ai_root = ai_models.ai_dir()
        self._ai_page = self.PAGES.index(tr("AI assistant"))
        self._ai_installed = None
        self._ai_rec = None
        self._ai_job = None
        self._ai_permille = 0
        self._ai_timer = QTimer(self)                    # keeps the bar honest
        self._ai_timer.setInterval(200)
        self._ai_timer.timeout.connect(self._tick_ai)
        self._fill_ai_choices()
        self.add_page(page)

    def _fill_ai_choices(self):
        """The options of the manifest in the box; unpublished ones are listed too, so
        the user sees that they are coming."""
        self.ai_choice.clear()
        for name in (self._ai_data.get("options") or {}):
            self.ai_choice.addItem(name, name)
        self._fit_ai_sizes()

    def _fit_ai_sizes(self):
        """The text per option: label with its model size and licence."""
        for i in range(self.ai_choice.count()):
            name = self.ai_choice.itemData(i)
            entry = (self._ai_data.get("options") or {}).get(name) or {}
            label = str(entry.get("label") or name)
            if ai_models.published(self._ai_data, option=name):
                size = sum(int(f.get("size") or 0)
                           for f in ai_models.files_of(self._ai_data, "options", name))
                text = "{} · {} · {}".format(label, ai_models.size_text(size),
                                             entry.get("licence") or "")
            else:
                text = label + tr(" — not published yet")
            self.ai_choice.setItemText(i, text)

    def _refresh_ai(self):
        """What this PC can run and what is installed, without blocking the page."""
        self.ai_status.setText(tr("Checking the computer…"))

        def scan(report):
            return {"installed": ai_models.installed(self._ai_root),
                    "recommend": ai_models.recommend(ai_models.detect())}

        self._ai_job = background.run(self, scan, text=tr("Checking the computer…"),
                                      can_cancel=False, show_dialog=False,
                                      on_done=self._show_ai,
                                      on_error=lambda exc: self._show_ai(None))

    def _ai_label(self, option):
        entry = (self._ai_data.get("options") or {}).get(option) or {}
        return str(entry.get("label") or option or "")

    def _show_ai(self, state):
        """The scan is over: status, advice and the buttons follow (GUI thread)."""
        if not background.alive(self):
            return
        self._ai_job = None
        state = state or {}
        self._ai_installed = state.get("installed")
        self._ai_rec = state.get("recommend")
        if self._ai_installed:
            self.ai_status.setText(tr("Installed: {option}").format(
                option=self._ai_label(self._ai_installed["option"])))
        else:
            self.ai_status.setText(tr("Not installed."))
        if self._ai_rec:
            self.ai_advice.setText(tr("Recommended for this computer: {option} "
                                      "({reason})").format(
                                          option=self._ai_label(self._ai_rec["option"]),
                                          reason=self._ai_rec["reason"]))
        else:
            self.ai_advice.setText(tr("This computer cannot run a local model; Volura "
                                      "works normally without it."))
        for i in range(self.ai_choice.count()):
            published = bool(self._ai_data) and ai_models.published(
                self._ai_data, option=self.ai_choice.itemData(i))
            item = self.ai_choice.model().item(i)
            if item is not None:
                item.setEnabled(published)
            if self._ai_rec and self.ai_choice.itemData(i) == self._ai_rec["option"]:
                self.ai_choice.setCurrentIndex(i)
        self.ai_remove.setEnabled(self._ai_installed is not None)
        self._set_ai_busy(False)

    def _set_ai_busy(self, busy):
        """While a download runs the box and the other button stand aside."""
        self.ai_download.setEnabled(not busy)
        self.ai_choice.setEnabled(not busy)
        self.ai_remove.setEnabled(not busy and self._ai_installed is not None)
        self.ai_cancel.setVisible(busy)
        self.ai_progress.setVisible(busy)

    def _tick_ai(self):
        if self._ai_job is not None:
            self.ai_progress.setValue(self._ai_permille)

    def _download_ai(self):
        """Download: the chosen option with the runtime for this system, in the
        background, resumable; the page stays usable and Cancel stays possible."""
        option = self.ai_choice.currentData()
        if option is None or self._ai_job is not None:
            return
        runtime = ai_models.default_runtime(option)
        if not ai_models.published(self._ai_data, option=option, runtime=runtime):
            self.ai_status.setText(tr("This model is not published yet."))
            return
        if self._ai_installed and self._ai_installed["option"] != option:
            ai_models.remove(self._ai_root)          # the old model makes room
        total = ai_models.total_size(self._ai_data, option, runtime)

        def task(report):
            def progress(done, _total):
                self._ai_permille = round(1000 * done / total) if total else 0
            ai_models.download(option, progress=progress, cancelled=report,
                               root=self._ai_root)
            return option

        def done(result):
            if not background.alive(self):
                return
            self._ai_job = None
            self._ai_timer.stop()
            self._ai_installed = ai_models.installed(self._ai_root)
            self.ai_status.setText(tr("Installed: {option}").format(
                option=self._ai_label(result)))
            self._set_ai_busy(False)

        def failed(exc):
            if not background.alive(self):
                return
            self._ai_job = None
            self._ai_timer.stop()
            self.ai_status.setText(str(exc))
            self._set_ai_busy(False)

        def cancelled():
            if not background.alive(self):
                return
            self._ai_job = None
            self._ai_timer.stop()
            self.ai_status.setText(tr("The download was stopped; the rest comes down "
                                      "when you download again."))
            self._set_ai_busy(False)

        self._ai_permille = 0
        self.ai_progress.setValue(0)
        self.ai_status.setText(tr("Downloading {label}…").format(
            label=self._ai_label(option)))
        self._set_ai_busy(True)
        self._ai_timer.start()
        self._ai_job = background.run(self, task, text=tr("Downloading {label}…").format(
            label=self._ai_label(option)), on_done=done, on_error=failed,
            on_cancel=cancelled, show_dialog=False)

    def _cancel_ai(self):
        if self._ai_job is not None:
            self._ai_job.cancel()                    # the partial file stays for resume

    def _remove_ai(self):
        """Remove: the whole AI folder out again, in the background like the download."""
        if self._ai_job is not None:
            return

        def task(report):
            return ai_models.remove(self._ai_root)

        def done(_result):
            if not background.alive(self):
                return
            self._ai_job = None
            self._ai_installed = None
            self.ai_status.setText(tr("Not installed."))
            self._set_ai_busy(False)

        def failed(exc):
            if not background.alive(self):
                return
            self._ai_job = None
            self.ai_status.setText(str(exc))
            self._set_ai_busy(False)

        self._set_ai_busy(True)
        self._ai_job = background.run(self, task, text=tr("Removing…"), can_cancel=False,
                                      on_done=done, on_error=failed, show_dialog=False)

    def apply(self):
        s = self.win.settings
        s.circle_segments = self.segments.value()
        s.check_updates = self.updates.isChecked()
        s.ask_simplify_import = self.ask_simplify.isChecked()
        s.overhang_limit = self.overhang_limit.value()
        s.min_wall = self.min_wall.value()
        s.spacemouse_speed = self.sm_speed.value() / self.SPEED_STEPS
        s.printers = [conn for conn in self.printers if conn.name and conn.url]
        s.print_notifications = self.p_notify.isChecked()
        sm_changed = s.spacemouse != self.sm_on.isChecked()
        s.spacemouse = self.sm_on.isChecked()
        theme_changed = s.theme != self.theme.currentData()
        s.theme = self.theme.currentData()
        s.colour_blind = self.colour_blind.isChecked()
        s.line_scale = float(self.line_width.currentData())
        scheme = keyschemes.scheme_of(str(self.scheme.currentData() or keyschemes.SKETCHUP))
        scheme_changed = s.key_scheme != scheme
        # the language is read once at startup (i18n.saved_choice), so it applies after a restart
        s.q.setValue(i18n.SETTINGS_KEY, str(self.language.currentData() or i18n.SYSTEM))
        s.save()
        # also when the choice did not change: the windows can still show another theme
        if theme_changed or theme.wants_dark(s.theme) != theme.is_dark():
            self.win.apply_theme()
        if sm_changed:
            self.win.start_spacemouse()
        if scheme_changed:
            self.win.set_key_scheme(scheme)
        self.win.refresh_printer_status()   # the printers of this page may have changed
        self.win.refresh_bed_mesh()         # and so did the Klipper printers with a bed mesh
        self.win.refresh_print_queue()      # and so did the printers the queue can use
        self.win.print_watch.follow()       # and so did the watching for the desktop messages
        self.win.view.tools["circle"].segments = s.circle_segments
        self.win.view.update()
        self.win.sheet_view.update()      # the line width also changes the worksheet
        self.win.view.update_view_status()


class ShortcutsPanel(QWidget):
    """Preferences > Shortcuts: filter, the commands per menu, and add/remove a shortcut."""

    def __init__(self, win):
        super().__init__()
        self.win = win
        self.items = {}
        lay = QVBoxLayout(self)
        top = QHBoxLayout()
        top.addWidget(QLabel(tr("Filter")))
        self.filter = QLineEdit()
        self.filter.setPlaceholderText(tr("Type to search"))
        self.filter.textChanged.connect(self._filter)
        top.addWidget(self.filter, 1)
        lay.addLayout(top)
        self.tree = QTreeWidget()
        self.tree.setColumnCount(2)
        self.tree.setHeaderLabels([tr("Command"), tr("Shortcut")])
        self.tree.header().setSectionResizeMode(0, QHeaderView.Stretch)
        self.tree.setColumnWidth(1, 150)
        lay.addWidget(self.tree, 1)
        row = QHBoxLayout()
        row.addWidget(QLabel(tr("Add shortcut")))
        self.key_edit = QKeySequenceEdit()
        row.addWidget(self.key_edit, 1)
        self.add_button = QPushButton("+")
        self.add_button.setToolTip(tr("Puts the typed shortcut on the chosen command"))
        self.add_button.clicked.connect(self.add_shortcut)
        self.remove_button = QPushButton("−")
        self.remove_button.setToolTip(tr("Removes the shortcut from the chosen command"))
        self.remove_button.clicked.connect(self.remove_shortcut)
        self.restore_button = QPushButton(tr("Reset All"))
        self.restore_button.setToolTip(tr("Puts all shortcuts back to their defaults"))
        self.restore_button.clicked.connect(self.restore_all)
        for b in (self.add_button, self.remove_button, self.restore_button):
            b.setMinimumWidth(40)
            row.addWidget(b)
        lay.addLayout(row)
        self.reload()

    def reload(self, keep=None):
        """Every command of the menus, grouped per menu, with the shortcut it has now.

        The paths are the English ones (the settings keys); the tree shows the menu texts."""
        keep = keep or self.selected_path()
        self.tree.blockSignals(True)
        self.tree.clear()
        self.items = {}
        self.labels = {}
        groups = {}
        for path, action in self.win.command_paths().items():
            label = self.win.command_label(path)
            self.labels[path] = label
            menu, _, name = label.partition("/")
            groups.setdefault(menu, []).append((name, path, action))
        for menu, rows in groups.items():
            head = QTreeWidgetItem([menu, ""])
            head.setFlags(head.flags() & ~Qt.ItemIsSelectable)
            self.tree.addTopLevelItem(head)
            for name, path, action in sorted(rows, key=lambda r: r[0].lower()):
                it = QTreeWidgetItem([name, self.win.shortcut_text(action)])
                it.setData(0, Qt.UserRole, path)
                head.addChild(it)
                self.items[path] = it
            head.setExpanded(True)
        self.tree.blockSignals(False)
        if keep in self.items:
            self.tree.setCurrentItem(self.items[keep])

    def selected_path(self):
        it = self.tree.currentItem()
        if it is None:
            return None
        return it.data(0, Qt.UserRole) or None

    def select_command(self, path):
        it = self.items.get(path)
        if it is None:
            return False
        self.tree.setCurrentItem(it)
        return True

    def add_shortcut(self, checked=False):
        """The "+" button: the typed shortcut goes to the chosen command."""
        path = self.selected_path()
        seq = QKeySequence(self.key_edit.keySequence())
        if not path or seq.isEmpty() or not self.win.assign_shortcut(path, seq):
            return False
        self.key_edit.clear()
        self._show(path)
        return True

    def remove_shortcut(self, checked=False):
        """The "−" button: the typed shortcut, or all shortcuts, off the chosen command."""
        path = self.selected_path()
        if not path:
            return False
        seq = QKeySequence(self.key_edit.keySequence())
        if not self.win.remove_shortcut(path, None if seq.isEmpty() else seq):
            return False
        self._show(path)
        return True

    def restore_all(self, checked=False):
        """Reset All: back to the defaults of the scheme that is on."""
        self.win.restore_shortcuts()
        self.reload()

    def _show(self, path):
        action = self.win.command_paths().get(path)
        it = self.items.get(path)
        if action is not None and it is not None:
            it.setText(1, self.win.shortcut_text(action))

    def _filter(self, text):
        text = text.strip().lower()
        for path, it in self.items.items():
            label = self.labels.get(path, path)
            it.setHidden(bool(text) and text not in label.lower() and text not in path.lower())
        for i in range(self.tree.topLevelItemCount()):
            head = self.tree.topLevelItem(i)
            found = any(not head.child(j).isHidden() for j in range(head.childCount()))
            head.setHidden(bool(text) and not found)


class FavouritesDialog(QDialog):
    """Draw > Parts > Favourites > Manage Favourites…: the parts that are kept for later,
    with the commands to rename them, take them off and put them in another order.

    The list is worked on as a copy (volura.part_favourites), so Cancel leaves the menu exactly
    as it was; `favourites()` is what the window writes back in the settings on OK.
    """

    def __init__(self, win):
        super().__init__()
        self.win = win
        self.setWindowTitle(tr("Manage Favourites"))
        self.resize(440, 380)
        self.items = [part_favourites.copy(i) for i in win.settings.part_favourites]

        lay = QVBoxLayout(self)
        lay.addWidget(note(tr("The parts you make often stand here, in the order the Favourites "
                              "menu shows them. Making one places it again with the settings it "
                              "was saved with; a part Volura does not know anymore stays on the "
                              "list until you take it off.")))
        row = QHBoxLayout()
        self.list = QListWidget()
        self.list.setAccessibleName(tr("Favourites"))
        self.list.currentRowChanged.connect(self._buttons)
        self.list.itemDoubleClicked.connect(lambda *_ignored: self._rename())
        row.addWidget(self.list, 1)
        side = QVBoxLayout()
        self.btn_rename = QPushButton(tr("Rename"))
        self.btn_rename.setToolTip(tr("The name the part stands under in the Favourites menu"))
        self.btn_rename.clicked.connect(self._rename)
        self.btn_up = QPushButton(tr("Up"))
        self.btn_up.setToolTip(tr("One place higher in the Favourites menu"))
        self.btn_up.clicked.connect(lambda: self._move(-1))
        self.btn_down = QPushButton(tr("Down"))
        self.btn_down.setToolTip(tr("One place lower in the Favourites menu"))
        self.btn_down.clicked.connect(lambda: self._move(1))
        self.btn_remove = QPushButton(tr("Remove"))
        self.btn_remove.setToolTip(tr("Take the chosen part off the favourites"))
        self.btn_remove.clicked.connect(self._remove)
        for b in (self.btn_rename, self.btn_up, self.btn_down, self.btn_remove):
            side.addWidget(b)
        side.addStretch(1)
        row.addLayout(side)
        lay.addLayout(row, 1)

        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self._reload(-1)

    def favourites(self) -> list:
        """The favourites in the order of the list, as copies of their own."""
        return [part_favourites.copy(i) for i in self.items]

    @staticmethod
    def _line(item) -> str:
        """One favourite on the list: the name it stands under, with the kind of part beside it.
        A favourite of a part Volura does not know anymore only shows its name."""
        what = item["title"] or part_favourites.part_name(item["method"])
        return f"{item['name']}  ({what})" if what else item["name"]

    def _reload(self, row):
        """Fill the list with the names again and choose `row`."""
        row = max(-1, min(int(row), len(self.items) - 1))
        self.list.blockSignals(True)
        self.list.clear()
        for item in self.items:
            QListWidgetItem(self._line(item), self.list)
        self.list.setCurrentRow(row)
        self.list.blockSignals(False)
        self._buttons(row)

    def _buttons(self, row):
        """Which commands make sense with the part at `row` chosen - none of them without one."""
        chosen = 0 <= row < len(self.items)
        self.btn_rename.setEnabled(chosen)
        self.btn_remove.setEnabled(chosen)
        self.btn_up.setEnabled(0 < row < len(self.items))
        self.btn_down.setEnabled(0 <= row < len(self.items) - 1)

    def _rename(self, *_ignored):
        row = self.list.currentRow()
        if not 0 <= row < len(self.items):
            return
        name, ok = QInputDialog.getText(self, tr("Rename Favourite"), tr("New name"),
                                        QLineEdit.Normal, self.items[row]["name"])
        name = name.strip()[:part_favourites.MAX_NAME]
        if ok and name:
            self.items[row]["name"] = name
            self._reload(row)

    def _move(self, step):
        row = self.list.currentRow()
        to = row + step
        if not (0 <= row < len(self.items) and 0 <= to < len(self.items)):
            return
        self.items[row], self.items[to] = self.items[to], self.items[row]
        self._reload(to)

    def _remove(self):
        row = self.list.currentRow()
        if 0 <= row < len(self.items):
            del self.items[row]
            self._reload(row - 1)
