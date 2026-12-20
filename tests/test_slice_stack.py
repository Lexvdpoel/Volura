"""Stacked slice sculptures: the 3D model as flat layers of one sheet thickness.

`volura.slice_stack` cuts the manifolds of the model at the middle of every sheet of a
chosen thickness, turns every slice into closed loops - outer ones counter-clockwise, the
holes within them clockwise - and lays the layers out on the worksheet in rows, with the
two alignment holes where a layer has material and the number of the layer engraved inside
it, both as `volura.topo_map` does for a height map. These tests measure the heights, the
discs of a sphere, the hole of a hollow box, the scale, the layout and the command end to
end: the dialog, the layers on the worksheet in one undo step and the settings that come
back.

Run with:  python -m pytest tests/test_slice_stack.py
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
from volura import ops, slice_stack, topo_map  # noqa: E402
from volura.photo_trace import _inside  # noqa: E402
from volura.sheet_dialogs import SliceStackDialog  # noqa: E402
from volura.vector2d import polygon_area  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

CUBE = (40.0, 30.0, 9.0)


@pytest.fixture()
def win(monkeypatch, tmp_path):
    """A window that logs into the folder of the test, with the settings of this command."""
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()            # handle the deferred initial view now
    w.resize(900, 600)
    w.settings.slicestack_selected = False
    w.settings.slicestack_sheet = 3.0
    w.settings.slicestack_scale = 1.0
    w.settings.slicestack_row = 0
    w.settings.slicestack_numbers = True
    w.settings.slicestack_hole = 3.0
    yield w
    w.doc.dirty = False
    w.close()


def add_cube(doc, size=CUBE, at=(0.0, 0.0, 0.0), name="cube"):
    """A closed box standing in the model, as its own group."""
    return ops.group_from_manifold(doc, mf.Manifold.cube(size).translate(at), "#cccccc", name)


def outers(layer):
    """The outer loops of a layer's cut: the regions, without the holes within them."""
    return [q for q in layer["cut"] if polygon_area(q) > 0]


def holes_of(layer):
    """The hole loops of a layer's cut, clockwise."""
    return [q for q in layer["cut"] if polygon_area(q) < 0]


def bbox(layer, key="cut"):
    """(xmin, ymin, xmax, ymax) of the loops of one kind of a layer."""
    pts = np.vstack([np.asarray(q, dtype=float) for q in layer[key]])
    return (float(pts[:, 0].min()), float(pts[:, 1].min()),
            float(pts[:, 0].max()), float(pts[:, 1].max()))


def clean(text):
    return text.replace("&", "").replace("…", "").replace("...", "").strip()


def menu_labels(win, title):
    for m in win.menuBar().findChildren(QMenu):
        if clean(m.title()) == title:
            return [clean(a.text()) for a in m.actions() if not a.isSeparator()]
    raise AssertionError(f"no menu {title}")


# ------------------------------------------------------------------ where the model is cut

def test_a_model_of_thirty_mm_is_cut_at_the_middle_of_every_sheet():
    heights = slice_stack.slice_heights(0.0, 30.0, 3.0)
    assert len(heights) == 10
    assert heights[0] == pytest.approx(1.5)
    assert heights[-1] == pytest.approx(28.5)
    assert heights == [1.5 + 3.0 * k for k in range(10)]


def test_a_sheet_needs_a_thickness_and_a_model_may_need_so_many_layers():
    with pytest.raises(ValueError, match="thickness bigger than nothing"):
        slice_stack.slice_heights(0.0, 30.0, 0.0)
    with pytest.raises(ValueError, match="1000 layers"):
        slice_stack.slice_heights(0.0, 3000.0, 3.0)
    assert len(slice_stack.slice_heights(0.0, 0.001, 3.0)) == 1, "a flat model is one layer"


def test_there_is_nothing_to_slice_when_there_is_no_solid():
    with pytest.raises(ValueError, match="no 3D model"):
        slice_stack.layers_of([], 3.0)
    with pytest.raises(ValueError, match="no 3D model"):
        slice_stack.layers_of([mf.Manifold(), None], 3.0)


# ------------------------------------------------------------------ the layers themselves

def test_a_cube_becomes_flat_layers_of_its_own_footprint():
    made = slice_stack.stack([mf.Manifold.cube(CUBE)], sheet=3.0, numbers=False)
    assert len(made["layers"]) == 3
    assert made["count"] == 3 and made["height"] == pytest.approx(9.0)
    for layer in made["layers"]:
        assert len(outers(layer)) == 1
        assert abs(abs(polygon_area(outers(layer)[0])) - 40.0 * 30.0) <= 0.01 * 40.0 * 30.0


def test_a_sphere_becomes_discs_that_grow_and_shrink_again():
    made = slice_stack.stack([mf.Manifold.sphere(20.0, 96)], sheet=4.0, numbers=False)
    assert len(made["layers"]) == 10 and made["count"] == 10
    areas = [abs(polygon_area(outers(layer)[0])) for layer in made["layers"]]
    assert areas.index(max(areas)) in (4, 5), "the middle of a sphere is its widest"
    for k, layer in enumerate(made["layers"]):
        z = -20.0 + 4.0 * (k + 0.5)                  # the height of this slice
        want = np.pi * (20.0 ** 2 - z * z)
        assert abs(areas[k] - want) <= 0.03 * want, f"layer {k + 1} is no disc of {want:g} mm²"


def test_a_hollow_box_has_a_hole_in_its_middle_layers():
    box = mf.Manifold.cube((40.0, 40.0, 20.0)) - mf.Manifold.cube((30.0, 30.0, 12.0)) \
        .translate((5.0, 5.0, 4.0))
    made = slice_stack.stack([box], sheet=3.0, numbers=False)
    assert not holes_of(made["layers"][0]), "the bottom is solid"
    middle = made["layers"][3]
    assert len(outers(middle)) == 1 and len(holes_of(middle)) == 1
    assert polygon_area(outers(middle)[0]) > 0.0 and polygon_area(holes_of(middle)[0]) < 0.0, \
        "the outer loop runs counter-clockwise and the hole within it clockwise"
    assert not holes_of(made["layers"][-1]), "the top is solid"


def test_the_scale_cuts_the_same_model_bigger():
    made = slice_stack.stack([mf.Manifold.cube((10.0, 10.0, 10.0))], sheet=5.0, scale=2.0,
                             numbers=False)
    assert made["count"] == 4, "the sheets keep their real thickness on the bigger model"
    for layer in made["layers"]:
        x0, y0, x1, y1 = bbox(layer)
        assert (x1 - x0, y1 - y0) == pytest.approx((20.0, 20.0))


def test_the_layers_stand_at_the_lowest_left_corner_of_the_model():
    loops = slice_stack.layers_of([mf.Manifold.cube(CUBE).translate((10.0, 20.0, 5.0))], 3.0)
    for layer in loops:
        x0, y0, _, _ = bbox({"cut": layer})
        assert (x0, y0) == pytest.approx((0.0, 0.0))


def test_a_layer_without_material_keeps_its_place_in_the_stack():
    low = mf.Manifold.cube((20.0, 20.0, 6.0))
    high = mf.Manifold.cube((20.0, 20.0, 6.0)).translate((0.0, 0.0, 24.0))
    made = slice_stack.stack([low, high], sheet=3.0, numbers=True)
    assert len(made["layers"]) == 10 and made["count"] == 4
    assert made["layers"][2]["cut"] == [] and made["layers"][7]["cut"] == []
    top, here = made["layers"][8], made["model"][8]
    assert top["engrave"], "the layer above the gap is still numbered"
    shift = np.array([bbox(top)[0] - bbox(here)[0], bbox(top)[1] - bbox(here)[1]])
    back = [np.asarray(q, dtype=float) - shift for q in top["engrave"]]
    want = topo_map.number_loops(here["cut"], 9)         # the ninth layer, not the ninth of four
    assert np.allclose(np.vstack(back), np.vstack(want))


# ------------------------------------------------------------------ the alignment holes

def test_the_alignment_holes_are_at_the_same_place_on_every_layer():
    made = slice_stack.stack([mf.Manifold.cube(CUBE)], sheet=3.0, numbers=False, hole_d=3.0)
    want = [(10.0, 7.5), (30.0, 22.5)]              # a quarter and three quarters of 40 x 30
    for layer in made["model"]:                     # before the layers are laid out side by side
        found = sorted((round(float(q.mean(axis=0)[0]), 2), round(float(q.mean(axis=0)[1]), 2))
                       for q in holes_of(layer))
        assert found == sorted(want), found


def test_a_small_layer_gets_no_hole_where_there_is_no_material():
    made = slice_stack.stack([mf.Manifold.sphere(20.0, 96)], sheet=4.0, numbers=False,
                             hole_d=3.0)
    assert len(holes_of(made["layers"][4])) == 2, "the middle of the sphere is wide enough"
    assert holes_of(made["layers"][0]) == [], "a disc of 17 mm has no room at a quarter"
    assert holes_of(made["layers"][-1]) == []


def test_no_hole_diameter_leaves_the_layers_alone():
    made = slice_stack.stack([mf.Manifold.cube(CUBE)], sheet=3.0, numbers=False, hole_d=0.0)
    assert not any(holes_of(layer) for layer in made["layers"])


# ------------------------------------------------------------------ the numbers and the layout

def test_every_number_stands_inside_its_own_layer():
    made = slice_stack.stack([mf.Manifold.cylinder(21.0, 15.0)], sheet=3.0)
    for layer in made["layers"]:
        assert layer["engrave"], "a disc of 30 mm has room for its number"
        region = outers(layer)[0]
        for loop in layer["engrave"]:
            for point in np.asarray(loop, dtype=float):
                assert _inside(point, region), "the number hangs over the edge of the layer"


def test_the_numbers_can_be_left_out():
    made = slice_stack.stack([mf.Manifold.cube(CUBE)], sheet=3.0, numbers=False)
    assert all(layer["engrave"] == [] for layer in made["layers"])


def test_the_layers_stand_in_rows_and_never_over_each_other():
    made = slice_stack.stack([mf.Manifold.cylinder(21.0, 15.0)], sheet=3.0, numbers=True,
                             per_row=3)
    boxes = [bbox(layer) for layer in made["layers"]]
    rows = sorted({round(b[1], 3) for b in boxes})
    assert len(rows) == 3, "seven layers in rows of three are three rows"
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i], boxes[j]
            apart = (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])
            assert apart, f"layers {i + 1} and {j + 1} overlap on the worksheet"
    w, h = made["size"]
    assert w == pytest.approx(3 * 30.0 + 2 * 5.0) and h > 30.0
    assert [round(b[0], 3) for b in boxes[:3]] == [0.0, 35.0, 70.0], "the bottom row goes first"


def test_the_layers_cannot_stand_closer_than_nothing_apart():
    with pytest.raises(ValueError, match="closer together"):
        slice_stack.stack([mf.Manifold.cube(CUBE)], sheet=3.0, gap=-1.0)


def test_a_sheet_too_thick_for_the_model_says_so():
    plate = mf.Manifold.cube((40.0, 30.0, 1.0))       # its one slice would land above it
    with pytest.raises(ValueError, match="too thick"):
        slice_stack.stack([plate], sheet=3.0)
    assert slice_stack.stack([plate], sheet=0.5)["count"] == 2, "a thinner sheet does cut it"


# ------------------------------------------------------------------ in the window

def test_the_slice_command_follows_the_topographic_map_in_the_laser_menu(win):
    labels = menu_labels(win, "Laser and Mill")
    assert labels.index("Slice Model into Layers") == labels.index("Topographic Map") + 1


def test_the_command_lays_the_layers_out_in_one_undo_step(win, monkeypatch):
    add_cube(win.doc)
    seen = {}

    def fill(dlg):
        seen["title"] = dlg.windowTitle()
        seen["start"] = (dlg.sheet.value(), dlg.scale.value(), dlg.row.value())
        dlg.sheet.setValue(3.0)
        dlg.hole.setValue(3.0)
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    sheet = win.doc.sheet
    before = list(sheet.paths)
    steps = len(win.doc.undo_stack)
    added = win.slice_stack_dialog()
    assert seen["title"] == "Slice Model into Layers"
    assert seen["start"] == (3.0, 100, 0)
    assert added, "the command added nothing"
    assert len(win.doc.undo_stack) == steps + 1, "the stack is not one undo step"
    cut = sheet.default_layer("cut")
    engrave = sheet.default_layer("engrave")
    frames = [p for p in added if p.layer == cut and polygon_area(p.pts) > 0]
    holes = [p for p in added if p.layer == cut and polygon_area(p.pts) < 0]
    assert len(frames) == 3, "the three layers are not laid out"
    assert len(holes) == 6, "every layer has its two alignment holes"
    numbers = [p for p in added if p.layer == engrave]
    assert len(numbers) >= 3, "the numbers are not on the engrave layer"
    assert all(p in win.sheet_view.selected_paths() for p in added), "nothing is selected"
    assert "3 layers of 3 mm, 9 mm high" in win.hint.text()
    win.doc.undo()
    assert win.doc.sheet.paths == before, "one undo step does not undo all"


def test_the_settings_come_back_on_the_next_dialog(win, monkeypatch):
    add_cube(win.doc)

    def fill(dlg):
        dlg.sheet.setValue(4.0)
        dlg.scale.setValue(150)
        dlg.row.setValue(2)
        dlg.numbers.setChecked(False)
        dlg.hole.setValue(0.0)
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.slice_stack_dialog()
    s = app_module.Settings()
    assert s.slicestack_sheet == 4.0
    assert s.slicestack_scale == 1.5
    assert s.slicestack_row == 2
    assert s.slicestack_numbers is False
    assert s.slicestack_hole == 0.0

    again = {}

    def look(dlg):
        again["sheet"] = dlg.sheet.value()
        again["scale"] = dlg.scale.value()
        again["row"] = dlg.row.value()
        again["numbers"] = dlg.numbers.isChecked()
        again["hole"] = dlg.hole.value()
        return QDialog.Rejected

    monkeypatch.setattr(app_module.QDialog, "exec", look)
    assert win.slice_stack_dialog() is None
    assert again == {"sheet": 4.0, "scale": 150, "row": 2, "numbers": False, "hole": 0.0}, again


def test_the_dialog_of_an_empty_document_says_there_is_no_model(win):
    dlg = SliceStackDialog(win)
    assert dlg.note.text() == "There is no 3D model to slice."
    assert not dlg.buttons.button(QDialogButtonBox.Ok).isEnabled()
    assert win.make_slice_stack_sheet({"selected": False, "sheet": 3.0, "scale": 1.0,
                                       "per_row": 0, "numbers": True, "hole": 3.0}) is None
    assert win.hint.text() == "There is no 3D model to slice."


def test_the_preview_draws_the_layers_over_each_other(win):
    add_cube(win.doc)
    dlg = SliceStackDialog(win)
    dlg.show()
    QCoreApplication.processEvents()
    img = dlg.preview.grab().toImage().convertToFormat(QImage.Format_ARGB32)
    a = np.frombuffer(img.bits(), dtype=np.uint8).reshape(img.height(), img.width(), 4)
    assert int(np.count_nonzero(a[:, :, :3].min(axis=2) < 200)) > 500, "the preview drew none"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))