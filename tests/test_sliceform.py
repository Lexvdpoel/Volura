"""Interlocking Slices: the 3D model as two sets of slices that slot into each other.

`volura.sliceform` cuts the solids of the model into two sets of flat slices - one set
along X, one along Y - and cuts a slot into each where the two sets cross, the X-slices
from the top down and the Y-slices from the bottom up, so the sheets slide together and
the shape stands without glue. These tests measure the positions, the cross-sections of
a cube and of a sphere, the slots and how they pair up, the crossings that get none, and
the command end to end: the dialog, the slices on the worksheet in one undo step and the
settings that come back.

Run with:  python -m pytest tests/test_sliceform.py
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import manifold3d as mf  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtGui import QImage  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QDialogButtonBox, QMenu  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import ops, sliceform  # noqa: E402
from volura.sheet_dialogs import SliceformDialog  # noqa: E402
from volura.topo_map import _inside_many  # noqa: E402
from volura.vector2d import polygon_area  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])


def cube(w=40.0, d=40.0, h=20.0):
    """A closed box of `w` x `d` x `h` mm with its corner in the origin."""
    return mf.Manifold.cube([float(w), float(d), float(h)])


def in_material(region, point) -> bool:
    """Whether `point` (in the coordinates of the slice) is in the material of `region`."""
    p = np.array([point], dtype=float)
    inside = np.zeros(1, dtype=bool)
    for loop in region:
        inside ^= _inside_many(p, loop)
    return bool(inside[0])


def bbox(region):
    """The (min, max) corners of the loops of a slice."""
    pts = np.vstack(region)
    return pts.min(axis=0), pts.max(axis=0)


@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()            # handle the deferred initial view now
    w.resize(900, 600)
    w.settings.sliceform_selected = False
    w.settings.sliceform_nx = 6
    w.settings.sliceform_ny = 6
    w.settings.sliceform_t = 3.0
    w.settings.sliceform_clearance = 0.1
    w.settings.sliceform_numbers = True
    yield w
    w.doc.dirty = False
    w.close()


def clean(text):
    return text.replace("&", "").replace("…", "").replace("...", "").strip()


def menu_labels(win, title):
    for m in win.menuBar().findChildren(QMenu):
        if clean(m.title()) == title:
            return [clean(a.text()) for a in m.actions() if not a.isSeparator()]
    raise AssertionError(f"no menu {title}")


def box_part(win, size=(40.0, 40.0, 20.0)):
    """A cube of `size` mm in the model of `win`, as its own group."""
    return ops.group_from_manifold(win.doc, mf.Manifold.cube(list(size)), "#cccccc", "box")


# ------------------------------------------------------------------ the positions

def test_the_positions_lie_evenly_strictly_inside():
    assert sliceform.positions(0.0, 40.0, 3) == [10.0, 20.0, 30.0]
    pos = sliceform.positions(-5.0, 5.0, 4)
    assert len(pos) == 4 and all(-5.0 < p < 5.0 for p in pos), "none at the ends"
    assert sliceform.positions(0.0, 10.0, 1) == [5.0]


# ------------------------------------------------------------------ the sections of a cube

def test_the_x_slices_of_a_cube_are_rectangles_in_y_and_z():
    pos = sliceform.positions(0.0, 40.0, 3)
    secs = sliceform.sections([cube()], "x", pos)
    assert len(secs) == 3
    for region in secs:
        lo, hi = bbox(region)
        assert np.allclose(lo, (0.0, 0.0)) and np.allclose(hi, (40.0, 20.0)), \
            "the slice is not the 40 x 20 rectangle of the cube"
        assert all(polygon_area(loop) > 0 for loop in region), "the outer loop runs CCW"


def test_the_y_slices_of_a_cube_are_rectangles_in_x_and_z():
    pos = sliceform.positions(0.0, 40.0, 3)
    secs = sliceform.sections([cube()], "y", pos)
    for region in secs:
        lo, hi = bbox(region)
        assert np.allclose(lo, (0.0, 0.0)) and np.allclose(hi, (40.0, 20.0))
        assert all(polygon_area(loop) > 0 for loop in region)


# ------------------------------------------------------------------ the slots of a cube

def test_the_cube_slices_get_three_slots_each_from_the_right_side():
    pos = [10.0, 20.0, 30.0]
    t, c = 3.0, 0.1
    w = t + c
    xs, ys = sliceform.slotted(sliceform.sections([cube()], "x", pos),
                               sliceform.sections([cube()], "y", pos), pos, pos, t, c)
    for region in xs:
        for y in pos:
            assert not in_material(region, (y, 15.0)), "the slot is not open at the top"
            assert not in_material(region, (y - w / 2.0 + 0.05, 15.0))
            assert not in_material(region, (y + w / 2.0 - 0.05, 15.0))
            assert in_material(region, (y - w / 2.0 - 0.2, 15.0)), "just beside the slot"
            assert in_material(region, (y + w / 2.0 + 0.2, 15.0))
            assert in_material(region, (y, 5.0)), "below the middle the slice is whole"
    for region in ys:
        for x in pos:
            assert not in_material(region, (x, 5.0)), "the slot is not open at the bottom"
            assert not in_material(region, (x - w / 2.0 + 0.05, 5.0))
            assert not in_material(region, (x + w / 2.0 - 0.05, 5.0))
            assert in_material(region, (x - w / 2.0 - 0.2, 5.0))
            assert in_material(region, (x + w / 2.0 + 0.2, 5.0))
            assert in_material(region, (x, 15.0)), "above the middle the slice is whole"


def test_the_slots_of_the_two_sets_pair_up_over_the_full_height():
    pos = [10.0, 20.0, 30.0]
    xs, ys = sliceform.slotted(sliceform.sections([cube()], "x", pos),
                               sliceform.sections([cube()], "y", pos), pos, pos, 3.0, 0.1)
    for i in range(3):
        for j in range(3):
            for z in (2.0, 8.0, 12.0, 18.0):
                top = in_material(xs[i], (pos[j], z))     # the X-slice on the line y = pos[j]
                bottom = in_material(ys[j], (pos[i], z))  # the Y-slice on the line x = pos[i]
                assert top != bottom, \
                    f"crossing ({i}, {j}) at z = {z}: neither or both hold the line"


def test_the_longest_stretch_of_a_crossing_takes_the_slot():
    # two plates with a gap: at every crossing the slices meet in two stretches, and the
    # tall one (z 10..30) takes the slot, not the thin one (z 0..4)
    low = cube(40.0, 40.0, 4.0)
    high = mf.Manifold.translate(cube(40.0, 40.0, 20.0), [0.0, 0.0, 10.0])
    pos = sliceform.positions(0.0, 40.0, 2)
    xs, ys = sliceform.slotted(sliceform.sections([low, high], "x", pos),
                               sliceform.sections([low, high], "y", pos), pos, pos, 3.0, 0.1)
    for region in xs:
        assert in_material(region, (pos[0], 2.0)), "the thin plate is untouched"
        assert in_material(region, (pos[0], 15.0)), "the slot starts in the tall plate"
        assert not in_material(region, (pos[0], 25.0)), "above the middle the slot is open"
    for region in ys:
        assert not in_material(region, (pos[0], 2.0)), "the thin plate is slotted through"
        assert not in_material(region, (pos[0], 15.0)), "up to the middle the slot is open"
        assert in_material(region, (pos[0], 25.0)), "above the middle the tall plate holds"


# ------------------------------------------------------------------ a sphere and an L

def test_the_sphere_gets_smaller_slices_further_out():
    sph = mf.Manifold.sphere(40.0)
    pos = sliceform.positions(-40.0, 40.0, 5)
    secs = sliceform.sections([sph], "x", pos)
    areas = [sum(abs(polygon_area(loop)) for loop in region) for region in secs]
    assert areas[2] > areas[1] > areas[0], "the slices grow towards the middle"
    assert areas[0] == pytest.approx(areas[4]) and areas[1] == pytest.approx(areas[3])
    # every crossing of the sphere meets, and the middle slices slot through their middle
    xs, ys = sliceform.slotted(secs, sliceform.sections([sph], "y", pos), pos, pos, 3.0, 0.1)
    assert all(region for region in xs + ys), "a slice of the sphere came out empty"
    assert not in_material(xs[2], (0.0, 20.0)) and in_material(xs[2], (0.0, -20.0)), \
        "the middle X-slice is not slotted from the top"
    assert not in_material(ys[2], (0.0, -20.0)) and in_material(ys[2], (0.0, 20.0)), \
        "the middle Y-slice is not slotted from the bottom"


def test_a_crossing_where_the_slices_do_not_meet_gets_no_slot():
    # an L in plan: a strip along X (y 0..20) and a strip along Y (x 20..40), both
    # 20 high; the crossing at (x 13.3, y 26.7) is in neither, so it gets no slot
    along_x = cube(40.0, 20.0, 20.0)
    along_y = mf.Manifold.translate(cube(20.0, 20.0, 20.0), [20.0, 20.0, 0.0])
    pos = sliceform.positions(0.0, 40.0, 2)
    xsecs = sliceform.sections([along_x, along_y], "x", pos)
    ysecs = sliceform.sections([along_x, along_y], "y", pos)
    _lo, hi = bbox(xsecs[0])
    assert np.allclose(hi[:1], (20.0,)), "the X-slice near the edge is the strip only"
    lo, _hi = bbox(ysecs[1])
    assert np.allclose(lo[:1], (20.0,)), "the Y-slice near the edge is the strip only"
    xs, ys = sliceform.slotted(xsecs, ysecs, pos, pos, 3.0, 0.1)
    # the X-slice near the edge meets only the Y-slice of the strip: one slot, at y = 13.3
    assert not in_material(xs[0], (pos[0], 15.0)) and in_material(xs[0], (pos[0], 5.0))
    assert not in_material(xs[0], (pos[1], 5.0)) and not in_material(xs[0], (pos[1], 15.0)), \
        "the X-slice does not even reach the crossing that gets no slot"
    # the X-slice further in meets both: two slots
    assert not in_material(xs[1], (pos[0], 15.0)) and not in_material(xs[1], (pos[1], 15.0))
    assert in_material(xs[1], (pos[0], 5.0)) and in_material(xs[1], (pos[1], 5.0))
    # the Y-slice of the strip meets both X-slices, the one near the edge only one
    assert not in_material(ys[0], (pos[0], 5.0)) and not in_material(ys[0], (pos[1], 5.0))
    assert not in_material(ys[1], (pos[1], 5.0)) and in_material(ys[1], (pos[1], 15.0))
    assert not in_material(ys[1], (pos[0], 5.0)), "no slot where the slices do not meet"


# ------------------------------------------------------------------ what is refused

def test_the_sliceform_refuses_what_it_cannot_cut():
    with pytest.raises(ValueError, match="between"):
        sliceform.sliceform([cube()], nx=1)
    with pytest.raises(ValueError, match="between"):
        sliceform.sliceform([cube()], ny=31)
    with pytest.raises(ValueError, match="bigger than nothing"):
        sliceform.sliceform([cube()], t=0.0)
    with pytest.raises(ValueError, match="no 3D model"):
        sliceform.sliceform([])
    # two rods far apart: no X-slice cuts anything, so the slices never cross
    rod = mf.Manifold.cylinder(40.0, 2.0, 2.0, 32)
    far = mf.Manifold.translate(mf.Manifold.cylinder(40.0, 2.0, 2.0, 32), [60.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="cross anywhere"):
        sliceform.sliceform([rod, far], nx=3, ny=3)


def test_the_sliceform_lays_the_slices_out_in_rows():
    made = sliceform.sliceform([cube()], nx=3, ny=3, t=3.0, numbers=False)
    assert made["count"] == 6
    assert made["size"] == pytest.approx((130.0, 45.0)), \
        "two rows of three 40 x 20 slices with 5 mm between"
    assert all(slice_["engrave"] == [] for slice_ in made["x"] + made["y"])
    pts = np.vstack([loop for slice_ in made["x"] for loop in slice_["cut"]])
    assert pts[:, 1].max() > 20.0, "the X-slices do not stand in the top row"
    made = sliceform.sliceform([cube()], nx=3, ny=3, t=3.0)
    assert all(len(slice_["engrave"]) >= 2 for slice_ in made["x"] + made["y"]), \
        "every slice with room has its number"


# ------------------------------------------------------------------ in the window

def test_the_interlocking_slices_follow_the_topographic_map_in_the_laser_menu(win):
    labels = menu_labels(win, "Laser and Mill")
    assert labels.index("Interlocking Slices") == labels.index("Slice Model into Layers") + 1


def test_the_command_puts_the_slices_on_the_worksheet_in_one_undo_step(win, monkeypatch):
    box_part(win)
    seen = {}

    def fill(dlg):
        seen["title"] = dlg.windowTitle()
        seen["start"] = (dlg.nx.value(), dlg.ny.value(), dlg.thickness.value(),
                         dlg.clearance.value(), dlg.numbers.isChecked(),
                         dlg.selected.isChecked())
        dlg.nx.setValue(3)
        dlg.ny.setValue(3)
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    sheet = win.doc.sheet
    before = list(sheet.paths)
    steps = len(win.doc.undo_stack)
    added = win.sliceform_dialog()
    assert seen["title"] == "Interlocking Slices"
    assert seen["start"] == (6, 6, 3.0, 0.1, True, False)
    assert added, "the command added nothing"
    assert len(win.doc.undo_stack) == steps + 1, "the slices are not one undo step"
    cut = sheet.default_layer("cut")
    engrave = sheet.default_layer("engrave")
    cut_paths = [p for p in added if p.layer == cut]
    engr_paths = [p for p in added if p.layer == engrave]
    assert len(cut_paths) == 6, "the six slices are not all on the cut layer"
    assert len(engr_paths) >= 6, "the numbers are not on the engrave layer"
    assert all(p in win.sheet_view.selected_paths() for p in added), "nothing is selected"
    assert "6 slices" in win.hint.text()
    win.doc.undo()
    assert win.doc.sheet.paths == before, "one undo step does not undo all"


def test_the_settings_come_back(win, monkeypatch):
    box_part(win)
    seen = {}

    def fill(dlg):
        dlg.nx.setValue(4)
        dlg.ny.setValue(5)
        dlg.thickness.setValue(6.0)
        dlg.clearance.setValue(0.25)
        dlg.numbers.setChecked(False)
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.sliceform_dialog()
    s = app_module.Settings()
    assert s.sliceform_nx == 4
    assert s.sliceform_ny == 5
    assert s.sliceform_t == 6.0
    assert s.sliceform_clearance == 0.25
    assert s.sliceform_numbers is False
    assert s.sliceform_selected is False

    def look(dlg):
        seen["start"] = (dlg.nx.value(), dlg.ny.value(), dlg.thickness.value(),
                         dlg.clearance.value(), dlg.numbers.isChecked(),
                         dlg.selected.isChecked())
        return QDialog.Rejected

    monkeypatch.setattr(app_module.QDialog, "exec", look)
    assert win.sliceform_dialog() is None
    assert seen["start"] == (4, 5, 6.0, 0.25, False, False), seen


def test_the_dialog_without_a_model_says_so_and_disables_ok(win):
    from volura import theme
    dlg = SliceformDialog(win)
    assert dlg.note.text() == "There is no 3D model to slice."
    assert theme.color("invalid") in dlg.note.styleSheet()
    assert not dlg.buttons.button(QDialogButtonBox.Ok).isEnabled()


def test_the_command_without_a_model_says_so(win, monkeypatch):
    monkeypatch.setattr(app_module.QDialog, "exec", lambda dlg: QDialog.Accepted)
    assert win.sliceform_dialog() is None
    assert "no 3D model" in win.hint.text()


def test_the_dialog_shows_the_slices_and_their_size(win):
    box_part(win)
    dlg = SliceformDialog(win)
    assert dlg.note.text() == "12 slices, 265 x 45 mm on the sheet"
    assert dlg.buttons.button(QDialogButtonBox.Ok).isEnabled()
    dlg.nx.setValue(3)
    dlg.ny.setValue(3)
    assert dlg.note.text() == "6 slices, 130 x 45 mm on the sheet"


def test_the_preview_draws_the_model_and_the_slice_lines(win):
    box_part(win)
    dlg = SliceformDialog(win)
    dlg.show()
    QCoreApplication.processEvents()
    img = dlg.preview.grab().toImage().convertToFormat(QImage.Format_ARGB32)
    a = np.frombuffer(img.bits(), dtype=np.uint8).reshape(img.height(), img.width(), 4)
    assert int(np.count_nonzero(a[:, :, :3].min(axis=2) < 200)) > 500, "the preview drew none"


def test_only_the_selected_parts_slices_what_is_selected(win):
    box_part(win, (40.0, 40.0, 20.0))
    small_man = mf.Manifold.translate(mf.Manifold.cube([10.0, 10.0, 10.0]), [60.0, 0.0, 0.0])
    small = ops.group_from_manifold(win.doc, small_man, "#cccccc", "small")
    win.doc.set_selection([("g", small.id, small.id)])
    dlg = SliceformDialog(win)
    dlg.selected.setChecked(True)
    made = dlg.made()
    alone = sliceform.sliceform([small_man], nx=6, ny=6, t=3.0, numbers=False)
    assert made["count"] == alone["count"] == 12, "the selection did not change what is sliced"
    assert made["size"] == pytest.approx(alone["size"]), "it sliced more than the selection"
    dlg.selected.setChecked(False)
    assert dlg.made()["size"] != pytest.approx(alone["size"]), "the whole model is the same"
    win.doc.set_selection([])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))

def test_the_numbers_stay_on_the_material_and_off_the_slots(qapp_for_numbers):
    from volura.photo_trace import _inside
    made = sliceform.sliceform([mf.Manifold.sphere(40, 96)], nx=5, ny=5, t=3.0)
    for piece in made["x"] + made["y"]:
        for loop in piece["engrave"]:
            for p in np.asarray(loop)[::3]:
                hits = sum(_inside(p, q) for q in piece["cut"])
                assert hits % 2 == 1, "a number hangs over a slot or the edge"


@pytest.fixture()
def qapp_for_numbers():
    """The numbers are text, and text needs a Qt application."""
    return QApplication.instance() or QApplication([])
