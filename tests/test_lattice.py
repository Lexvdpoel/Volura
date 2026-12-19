"""Lattice Infill: a gyroid sheet inside a shell of a part, for 3D Printing > Lattice Infill.

A part that is solid inside spends three times the filament and warps while it cools. A shell
of a couple of millimetres around a gyroid sheet - the one surface that twists through every
direction - takes a fraction of the plastic and is strong in every direction, and needs no
support to print. `volura.lattice` makes that part: shell = the part minus the part eroded by
the shell thickness (approximated by intersecting the part with its copies moved along the 26
directions of a 3 x 3 x 3 grid), lattice = the gyroid of `cell` and `thickness` cut to that core.

These tests check, on a cube of 40 mm with the defaults (cell 10, walls 1.2, shell 1.6):

* the result is a valid closed manifold with the bounding box of the part, and holds between
  15 % and 60 % of its volume;
* the outer 1.5 mm of every face is solid - that is the shell - and the middle is a lattice
  of 20 % to 70 %;
* the walls of the sheet are what they say: the fill of a slice through the middle rises with
  the thickness and falls with the cell;
* the erosion really leaves a wall of the shell thickness, on a cube and on a cylinder;
* a plate of 2 mm has no core and comes back as it was, with the flag;
* the limits and a part too big for the grid raise a ValueError that advises a bigger cell;
* `open_bottom` takes the bottom face away, so the lattice shows from below;
* a ring, whose middle is its hole, still gets a lattice and an estimate that says so;
* `estimate` says what the run will do, before it runs;
* the command: one undo step for the selected parts, the hint when nothing is selected.

Run with:  python -m pytest tests/test_lattice.py
"""
import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import manifold3d as mf  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QDoubleSpinBox  # noqa: E402

from volura import app as app_module, lattice, ops  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

SIZE = 40.0
CUBE = mf.Manifold.cube((SIZE, SIZE, SIZE))
VOLUME = SIZE ** 3
#: mm: the slab just inside a face that the shell of 1.6 mm has to fill
SKIN = 1.5


class FakeBox:
    """Stands in for QMessageBox: remembers what the window asked."""

    def __init__(self):
        self.asked = []

    def warning(self, *args, **kwargs):
        self.asked.append(args[1:])


@pytest.fixture()
def win(monkeypatch, tmp_path):
    """A window that logs into the folder of the test and never shows a message box."""
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    monkeypatch.setattr(app_module, "autosave_path", lambda: str(tmp_path / "autosave.volura"))
    monkeypatch.setattr(app_module, "QMessageBox", FakeBox())
    w = app_module.MainWindow()
    w.doc.dirty = False
    yield w
    w.doc.dirty = False
    w.close()


def pump_until(predicate, timeout_ms=60000):
    """Spin the event loop until `predicate()` holds or the time is up; returns its value."""
    deadline = time.monotonic() + timeout_ms / 1000.0
    while not predicate() and time.monotonic() < deadline:
        _app.processEvents()
        time.sleep(0.005)
    return predicate()


def add_cube(doc, name="cube", size=SIZE):
    """A closed cube standing on the bed, as its own group."""
    return ops.group_from_manifold(doc, mf.Manifold.cube((size, size, size)), "#cccccc", name)


def slab_fill(result, box):
    """The share of `box` that the lattice part fills: 1.0 solid, 0.0 air."""
    probe = result ^ box
    full = box.bounding_box()
    want = (full[3] - full[0]) * (full[4] - full[1]) * (full[5] - full[2])
    return probe.volume() / want


def clean(text):
    return text.replace("&", "").replace("…", "").replace("...", "").strip()


@pytest.fixture(scope="module")
def filled():
    """The 40 mm cube of the defaults, filled once: a couple of seconds of marching."""
    return lattice.lattice_part(CUBE).manifold


# ---------------------------------------------------------------- the shape of the result

def test_a_cube_becomes_shell_and_lattice(filled):
    """One closed, valid manifold, of the size it was, and a fraction of its volume."""
    assert filled.status() == mf.Error.NoError
    assert not filled.is_empty()
    assert [round(x, 6) for x in filled.bounding_box()] == [0.0, 0.0, 0.0, SIZE, SIZE, SIZE]
    ratio = filled.volume() / VOLUME
    assert 0.15 < ratio < 0.6, ratio


def test_the_shell_is_solid_just_inside_every_face(filled):
    """The outside of the part is the shell: a slab of 1.5 mm under a face is solid."""
    faces = [mf.Manifold.cube((SKIN, SIZE, SIZE)),
             mf.Manifold.cube((SIZE, SKIN, SIZE)).translate((0.0, SIZE - SKIN, 0.0)),
             mf.Manifold.cube((SIZE, SIZE, SKIN)).translate((0.0, 0.0, SIZE - SKIN))]
    for face in faces:
        assert slab_fill(filled, face) == pytest.approx(1.0, abs=0.01)


def test_the_middle_is_a_lattice(filled):
    """A probe of 10 mm in the middle of the cube is not solid: it is the sheet."""
    probe = mf.Manifold.cube((10.0, 10.0, 10.0)).translate((15.0, 15.0, 15.0))
    assert 0.2 < slab_fill(filled, probe) < 0.7


def test_the_walls_are_thicker_with_the_thickness_and_sparser_with_the_cell():
    """A slice through the middle of a 20 mm cube: more plastic in the walls, less over a
    wider cell, which is what the two numbers of the dialog mean."""
    small = mf.Manifold.cube((20.0, 20.0, 20.0))
    slice_box = mf.Manifold.cube((20.0, 20.0, 0.2)).translate((0.0, 0.0, 9.9))

    def fill(cell, thickness):
        return slab_fill(lattice.lattice_part(small, cell=cell, thickness=thickness).manifold,
                         slice_box)

    thin, thick = fill(8.0, 0.8), fill(8.0, 2.0)
    small_cell, big_cell = fill(6.0, 1.2), fill(12.0, 1.2)
    assert thin < thick, (thin, thick)
    assert small_cell > big_cell, (small_cell, big_cell)


def test_the_shell_keeps_its_thickness_on_a_cylinder():
    """The 26 steps leave at least the whole shell on a round part, not only where the
    surface faces an axis."""
    cylinder = mf.Manifold.cylinder(40.0, 20.0, 20.0, 64)
    result = lattice.lattice_part(cylinder).manifold
    inner = 20.0 - lattice.SHELL
    ring = cylinder - mf.Manifold.cylinder(40.0, inner, inner, 64)
    assert ring.volume() > 0.0
    assert (result ^ ring).volume() == pytest.approx(ring.volume(), rel=0.01)


def test_the_shell_keeps_its_thickness_where_a_face_looks_at_a_corner():
    """The worst case of steps along the axes alone: a face whose normal is (1, 1, 1) kept
    only shell / sqrt(3). A cube turned so a face looks that way still gets the whole shell
    under that face."""
    turned = mf.Manifold.cube((40.0, 40.0, 40.0), True).rotate((0.0, -35.26439, 45.0))
    result = lattice.lattice_part(turned).manifold
    assert result.volume() < turned.volume()            # there is a lattice inside
    inner = mf.Manifold.cube((40.0 - 2 * lattice.SHELL,) * 3, True).rotate(
        (0.0, -35.26439, 45.0))
    skin = turned - inner
    assert (result ^ skin).volume() == pytest.approx(skin.volume(), rel=0.01)


def test_a_ring_gets_a_lattice_too():
    """The middle of a ring is its hole, so the piece the estimate measures grows until it
    holds something: the ring still comes out lighter, and the estimate says by how much."""
    ring = (mf.Manifold.cylinder(40.0, 20.0, 20.0, 64)
            - mf.Manifold.cylinder(40.0, 12.0, 12.0, 64))
    result = lattice.lattice_part(ring)
    assert not result.too_thin
    assert result.manifold.status() == mf.Error.NoError
    assert result.manifold.volume() < ring.volume()
    assert lattice.estimate(ring)["ratio"] == pytest.approx(
        result.manifold.volume() / ring.volume(), rel=0.05)


# ---------------------------------------------------------------- what a part may not be

def test_a_plate_thin_for_a_core_comes_back_as_it_was():
    """A plate of 2 mm with a shell of 1.6 mm has no core at all: nothing to fill."""
    plate = mf.Manifold.cube((40.0, 40.0, 2.0))
    result = lattice.lattice_part(plate)
    assert result.too_thin
    assert result.manifold.volume() == pytest.approx(plate.volume())
    assert lattice.estimate(plate)["ratio"] == pytest.approx(1.0)


@pytest.mark.parametrize("cell,thickness,shell", [
    (3.0, 1.2, 1.6), (41.0, 1.2, 1.6),                 # the cell
    (10.0, 0.5, 1.6), (10.0, 5.5, 1.6),                # the walls
    (10.0, 4.0, 1.6),                                  # walls of a third of the cell
    (10.0, 1.2, 0.5), (10.0, 1.2, 11.0),               # the shell
])
def test_a_value_outside_the_limits_raises(cell, thickness, shell):
    with pytest.raises(ValueError):
        lattice.lattice_part(CUBE, cell, thickness, shell)
    with pytest.raises(ValueError):
        lattice.estimate(CUBE, cell, thickness, shell)


def test_a_part_too_big_for_the_grid_raises_and_advises_a_bigger_cell():
    """At a cell of 10 mm a cube of 120 mm needs far more grid points than the run takes."""
    big = mf.Manifold.cube((120.0, 120.0, 120.0))
    with pytest.raises(ValueError) as raised:
        lattice.lattice_part(big)
    assert "bigger cell" in str(raised.value)
    with pytest.raises(ValueError):
        lattice.estimate(big)


# ---------------------------------------------------------------- open bottom

def test_open_bottom_leaves_the_bottom_face_away():
    """The bottom of the shell is cut away, so a lamp shows its lattice from below; a probe
    just above that opening is no longer the solid part."""
    closed = lattice.lattice_part(CUBE, open_bottom=True).manifold
    assert closed.status() == mf.Error.NoError
    assert closed.volume() < VOLUME
    bottom = mf.Manifold.cube((SIZE, SIZE, lattice.SHELL - 0.1))
    assert slab_fill(closed, bottom) == pytest.approx(0.0, abs=0.01)
    above = mf.Manifold.cube((10.0, 10.0, 1.0)).translate((15.0, 15.0, lattice.SHELL + 0.1))
    assert 0.0 < slab_fill(closed, above) < 0.7


# ---------------------------------------------------------------- the estimate

def test_the_estimate_says_what_the_run_makes(filled):
    """The line of the dialog is filled before the run: the same volume, to a few percent."""
    estimate = lattice.estimate(CUBE)
    assert set(estimate) == {"volume", "ratio"}
    assert estimate["ratio"] == pytest.approx(filled.volume() / VOLUME, rel=0.05)
    assert estimate["volume"] == pytest.approx(filled.volume(), rel=0.05)


# ---------------------------------------------------------------- the command

def test_the_action_is_in_the_3d_printing_menu_after_the_mouse_ears(win):
    labels = [clean(a.text()) for a in win.print_tools_menu.actions() if not a.isSeparator()]
    assert labels.index("Mouse Ears") == labels.index("Lattice Infill") - 1


def test_the_command_fills_the_selected_cube_in_one_undo_step(win, monkeypatch):
    monkeypatch.setattr(app_module.QDialog, "exec", lambda dlg: QDialog.Accepted)
    win.settings.lattice_cell = 10.0
    win.settings.lattice_thickness = 1.2
    win.settings.lattice_shell = 1.6
    win.settings.lattice_open_bottom = False
    g = add_cube(win.doc, size=20.0)
    before = g.ents.to_manifold().volume()
    steps = len(win.doc.undo_stack)
    win.doc.set_selection([("g", g.id, g.id)])
    win.a_lattice.trigger()
    assert pump_until(lambda: g.ents.to_manifold().volume() < before * 0.9), win.hint.text()
    after = g.ents.to_manifold().volume()
    # the share of the plastic is what the cube of 40 mm above checks; here only that the
    # part is lighter than it was and still stands
    assert 0.15 < after / before < 0.75, after / before
    assert "Filled 1 part with a lattice." in win.hint.text()
    assert len(win.doc.undo_stack) == steps + 1, "not one undo step"
    win.doc.undo()
    assert g.ents.to_manifold().volume() == pytest.approx(before), "undo did not restore it"


def test_the_dialog_starts_at_the_settings_and_remembers_the_new_ones(win, monkeypatch):
    seen = {}

    def accept(dlg):
        spins = [sp for sp in dlg.findChildren(QDoubleSpinBox)]
        seen["start"] = [sp.value() for sp in spins]
        spins[0].setValue(14.0)
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", accept)
    win.settings.lattice_cell = 8.0
    win.settings.lattice_thickness = 1.0
    win.settings.lattice_shell = 2.0
    win.settings.lattice_open_bottom = True
    g = add_cube(win.doc, size=20.0)
    win.doc.set_selection([("g", g.id, g.id)])
    win.lattice_dialog()
    assert seen["start"] == [pytest.approx(8.0), pytest.approx(1.0), pytest.approx(2.0)]
    assert pump_until(lambda: win.settings.lattice_cell == pytest.approx(14.0)), "not remembered"
    assert win.settings.lattice_thickness == pytest.approx(1.0)
    assert win.settings.lattice_shell == pytest.approx(2.0)
    assert win.settings.lattice_open_bottom is True


def test_without_a_selection_it_is_a_hint_and_nothing_changes(win):
    g = add_cube(win.doc, size=20.0)
    before = g.ents.to_manifold().volume()
    steps = len(win.doc.undo_stack)
    win.doc.set_selection([])
    win.a_lattice.trigger()
    assert "Select the part(s)" in win.hint.text()
    assert g.ents.to_manifold().volume() == pytest.approx(before)
    assert len(win.doc.undo_stack) == steps, "nothing changed: there is nothing to undo"


def test_a_plate_of_the_model_is_left_as_it_is(win, monkeypatch):
    """A part too thin for a core stays solid and the window says so, without an undo step."""
    monkeypatch.setattr(app_module.QDialog, "exec", lambda dlg: QDialog.Accepted)
    plate = ops.group_from_manifold(win.doc, mf.Manifold.cube((40.0, 40.0, 2.0)),
                                    "#cccccc", "plate")
    before = plate.ents.to_manifold().volume()
    steps = len(win.doc.undo_stack)
    win.doc.set_selection([("g", plate.id, plate.id)])
    win.a_lattice.trigger()
    assert pump_until(lambda: "thinner than twice the shell" in win.hint.text()), win.hint.text()
    assert plate.ents.to_manifold().volume() == pytest.approx(before)
    assert len(win.doc.undo_stack) == steps, "nothing changed: there is nothing to undo"