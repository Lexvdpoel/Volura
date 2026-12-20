"""Topographic Map: height data as a stack of relief layers for the laser.

`volura.topo_map` reads a greyscale heightmap or an ESRI ASCII grid, cuts it at evenly
spaced levels and turns every level into closed loops - the marching squares of
`photo_trace` over the mask of the heights - with the two registration holes where a
layer has material and the number of the layer engraved inside it. These tests measure
the reader, the levels, the discs of a cone, the holes and the numbers, and the command
end to end: the dialog, the layers on the worksheet in one undo step and the settings
that come back.

Run with:  python -m pytest tests/test_topo_map.py
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtGui import QImage  # noqa: E402
from PySide6.QtWidgets import (QApplication, QDialog, QDialogButtonBox, QMenu)  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import sheet_dialogs, topo_map  # noqa: E402
from volura.photo_trace import _inside  # noqa: E402
from volura.sheet_dialogs import TopoMapDialog  # noqa: E402
from volura.vector2d import polygon_area  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

N = 101
YY, XX = np.mgrid[0:N, 0:N]


def cone():
    """A cone of one height at the middle, falling to nothing at half the width."""
    r = np.hypot(XX - 50.0, YY - 50.0) / 50.0
    return np.maximum(0.0, 1.0 - r)


def peaks():
    """Two hills that meet in a saddle: above the saddle the map is two regions."""
    a = np.exp(-((XX - 30.0) ** 2 + (YY - 30.0) ** 2) / 200.0)
    b = np.exp(-((XX - 70.0) ** 2 + (YY - 70.0) ** 2) / 200.0)
    return np.maximum(a, b)


def plateau():
    """A flat map with a hill in the middle: the low corner gives the map its floor."""
    h = 0.75 + 0.25 * cone()
    h[0:3, 0:3] = 0.0
    return h


def outers(layer):
    """The outer loops of a layer's cut: the regions, without the holes within them."""
    return [q for q in layer["cut"] if polygon_area(q) > 0]


def holes_at(layer, centres, reach=2.0):
    """The hole loops of a layer whose middle is within `reach` mm of one of `centres`."""
    found = []
    for q in layer["cut"]:
        if polygon_area(q) >= 0:
            continue
        c = q.mean(axis=0)
        for cx, cy in centres:
            if abs(c[0] - cx) < reach and abs(c[1] - cy) < reach:
                found.append((cx, cy))
    return sorted(found)


def cone_png(path, n=N):
    """A greyscale PNG of the cone, white = high, written with QImage."""
    data = np.rint(cone() * 255.0).astype(np.uint8)
    line = (n + 3) // 4 * 4              # QImage wants every row on four bytes
    if line > n:
        padded = np.zeros((n, line), dtype=np.uint8)
        padded[:, :n] = data
        data = padded
    image = QImage(data, n, n, line, QImage.Format_Grayscale8)
    assert image.save(str(path), "PNG")
    return path


@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()            # handle the deferred initial view now
    w.resize(900, 600)
    w.settings.topo_file = ""
    w.settings.topo_layers = 8
    w.settings.topo_width = 200.0
    w.settings.topo_smooth = 1.0
    w.settings.topo_min_area = 4.0
    w.settings.topo_hole = 3.0
    w.settings.topo_numbers = True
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


# ------------------------------------------------------------------ the height data

def test_read_asc_parses_a_grid_with_a_nodata_cell():
    text = ("ncols 3\nnrows 2\nxllcorner 0.0\nyllcorner 0.0\ncellsize 10.0\n"
            "NODATA_value -9999\n1 2 3\n4 -9999 6\n")
    heights, cell = topo_map.read_asc(text)
    assert heights.shape == (2, 3)
    assert cell == 10.0
    assert heights[0].tolist() == [1.0, 2.0, 3.0], "the north row comes first"
    assert np.isnan(heights[1, 1]), "the NODATA cell is NaN"
    assert heights[1, 2] == 6.0


def test_read_asc_without_nodata_is_all_numbers():
    heights, cell = topo_map.read_asc("ncols 2\nnrows 2\ncellsize 5\n1 2\n3 4\n")
    assert heights.tolist() == [[1.0, 2.0], [3.0, 4.0]]
    assert cell == 5.0
    assert not np.isnan(heights).any()


def test_read_asc_refuses_a_short_value_list():
    with pytest.raises(ValueError, match="do not match"):
        topo_map.read_asc("ncols 3\nnrows 2\ncellsize 10\n1 2 3\n")


def test_read_asc_refuses_a_broken_header():
    with pytest.raises(ValueError, match="ESRI ASCII grid"):
        topo_map.read_asc("hello there\n1 2 3\n")
    with pytest.raises(ValueError, match="ESRI ASCII grid"):
        topo_map.read_asc("")


def test_normalise_spreads_over_zero_to_one():
    heights = np.array([[0.0, 5.0], [np.nan, 10.0]])
    out = topo_map.normalise(heights)
    assert float(np.nanmin(out)) == 0.0
    assert float(np.nanmax(out)) == 1.0
    assert np.isnan(out[1, 0]), "the NaN stays NaN"


def test_a_flat_grid_has_nothing_to_stack():
    with pytest.raises(ValueError, match="flat"):
        topo_map.normalise(np.full((4, 4), 3.0))
    with pytest.raises(ValueError, match="flat"):
        topo_map.normalise(np.full((4, 4), np.nan))


def test_the_levels_run_from_the_base_up():
    assert topo_map.levels(5) == [0.0, 0.2, 0.4, 0.6, 0.8]
    with pytest.raises(ValueError, match="between"):
        topo_map.levels(1)
    with pytest.raises(ValueError, match="between"):
        topo_map.levels(41)


# ------------------------------------------------------------------ the layers of a cone

def test_the_layers_of_a_cone_are_nested_discs():
    width = 100.0
    gap = 5.0
    made = topo_map.topo_map(cone(), n_layers=5, width_mm=width, gap=gap)
    assert made["size"] == (width, width)
    below = None
    for k, layer in enumerate(made["layers"]):
        region = outers(layer)
        assert len(region) == 1, f"layer {k + 1} is not one region"
        # the layers stand side by side on the worksheet: take one back to its own place
        here = np.asarray(region[0], dtype=float) - np.array([k * (width + gap), 0.0])
        if k == 0:
            assert abs(polygon_area(here) - width * width) < 1e-6, \
                "the base layer is the full rectangle"
            below = here
            continue
        radius = (1.0 - k / 5.0) * width / 2.0
        want = np.pi * radius * radius
        assert abs(polygon_area(here) - want) <= 0.05 * want, \
            f"layer {k + 1} is not a disc of radius {radius:g} mm"
        # every layer lies inside the one below: sample points of its boundary
        for point in here[::7]:
            assert _inside(point, below), f"layer {k + 1} sticks out of the one below"
        below = here


def test_a_hole_in_the_data_is_a_hole_in_every_layer():
    heights = cone()
    heights[np.hypot(XX - 50.0, YY - 50.0) < 8] = np.nan
    loops = topo_map.layer_loops(topo_map.normalise(heights), 0.4, 100.0)
    assert sum(1 for q in loops if polygon_area(q) > 0) == 1, "the disc is there"
    assert sum(1 for q in loops if polygon_area(q) < 0) == 1, "the NaN is a hole"


def test_a_map_with_two_peaks_splits_above_the_saddle():
    made = topo_map.topo_map(peaks(), n_layers=8, width_mm=100.0, numbers=False)
    assert len(outers(made["layers"][0])) == 1, "the base is the full rectangle"
    assert len(outers(made["layers"][2])) == 2, "above the saddle there are two hills"
    assert len(outers(made["layers"][-1])) == 2


# ------------------------------------------------------------------ registration holes

def test_the_registration_holes_sit_at_the_two_corners():
    holes = topo_map.registration_holes(200.0, 150.0, d=3.0)
    assert len(holes) == 2
    for hole, (cx, cy) in zip(holes, ((6.0, 6.0), (194.0, 144.0))):
        c = hole.mean(axis=0)
        assert np.allclose(c, (cx, cy), atol=0.01)
        assert abs(float(np.hypot(*(hole - c).T).max()) - 1.5) < 0.01
        assert polygon_area(hole) < 0, "a hole runs clockwise"


def test_the_base_layer_has_both_corner_holes_and_the_top_does_not():
    made = topo_map.topo_map(cone(), n_layers=5, width_mm=100.0, numbers=False)
    corners = [(6.0, 6.0), (94.0, 94.0)]
    assert holes_at(made["layers"][0], corners) == sorted(corners)
    assert holes_at(made["layers"][-1], corners) == [], \
        "a small disc in the middle has no corner to hold a hole"


def test_the_holes_stay_at_the_same_place_on_every_layer_that_has_them():
    width, gap = 100.0, 5.0
    made = topo_map.topo_map(plateau(), n_layers=5, width_mm=width, gap=gap, numbers=False)
    have = []
    for k, layer in enumerate(made["layers"]):
        # the corners of one layer, where it stands on the worksheet, and the holes back
        # at the place they have on every layer
        dx = k * (width + gap)
        corners = [(dx + 6.0, 6.0), (dx + width - 6.0, width - 6.0)]
        have.append([(cx - dx, cy) for cx, cy in holes_at(layer, corners)])
    assert have[0] == [(6.0, 6.0), (94.0, 94.0)], "the base layer is the full rectangle"
    assert have[1] == have[2] == have[3] == have[0], "the holes are at one place"
    assert have[4] == [], "the top layer does not reach the corners"


def test_no_hole_diameter_leaves_the_layers_alone():
    made = topo_map.topo_map(cone(), n_layers=3, width_mm=100.0, numbers=False, hole_d=0.0)
    assert not any(polygon_area(q) < 0 for layer in made["layers"] for q in layer["cut"])


# ------------------------------------------------------------------ the numbers

def test_every_layer_with_room_gets_its_number_inside_it():
    made = topo_map.topo_map(cone(), n_layers=5, width_mm=100.0)
    for k, layer in enumerate(made["layers"]):
        assert layer["engrave"], f"layer {k + 1} has no number"
        region = max(outers(layer), key=lambda q: abs(polygon_area(q)))
        pts = np.vstack(layer["engrave"])
        x0, y0 = pts.min(axis=0)
        x1, y1 = pts.max(axis=0)
        for cx in np.linspace(x0, x1, 5):
            for cy in np.linspace(y0, y1, 5):
                assert _inside((cx, cy), region), \
                    f"layer {k + 1}: the number hangs over the edge of the layer"


def test_a_layer_of_two_hills_gets_its_number_on_one_of_them():
    made = topo_map.topo_map(peaks(), n_layers=8, width_mm=200.0)
    for k, layer in enumerate(made["layers"]):
        hills = outers(layer)
        if len(hills) < 2:
            continue
        assert layer["engrave"], f"layer {k + 1} of two hills has no number"
        pts = np.vstack(layer["engrave"])
        x0, y0 = pts.min(axis=0)
        x1, y1 = pts.max(axis=0)
        corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        assert any(all(_inside(c, hill) for c in corners) for hill in hills),             f"layer {k + 1}: the number is not inside one hill"


def test_a_tiny_top_layer_gets_no_number():
    made = topo_map.topo_map(cone(), n_layers=5, width_mm=30.0)
    assert made["layers"][0]["engrave"], "the base layer is big enough"
    assert made["layers"][-1]["engrave"] == [], "a disc of 6 mm has no room for a number"


def test_the_numbers_can_be_left_out():
    made = topo_map.topo_map(cone(), n_layers=4, width_mm=100.0, numbers=False)
    assert all(layer["engrave"] == [] for layer in made["layers"])


# ------------------------------------------------------------------ what is refused

def test_a_map_needs_a_width_and_room_for_its_layers():
    with pytest.raises(ValueError, match="width bigger than nothing"):
        topo_map.topo_map(cone(), width_mm=0.0)
    with pytest.raises(ValueError, match="closer together"):
        topo_map.topo_map(cone(), gap=-1.0)


# ------------------------------------------------------------------ in the window

def test_the_topographic_map_follows_the_folding_box_in_the_laser_menu(win):
    labels = menu_labels(win, "Laser and Mill")
    assert labels.index("Topographic Map") == labels.index("Folding Box or Card") + 1


def test_the_command_stacks_the_map_in_one_undo_step(win, monkeypatch, tmp_path):
    png = cone_png(tmp_path / "cone.png")
    monkeypatch.setattr(sheet_dialogs.QFileDialog, "getOpenFileName",
                        lambda *a, **k: (str(png), ""))
    seen = {}

    def fill(dlg):
        seen["title"] = dlg.windowTitle()
        seen["start"] = (dlg.layers.value(), dlg.width.value(), dlg.path_text)
        dlg.pick.click()
        dlg.layers.setValue(4)
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    sheet = win.doc.sheet
    before = list(sheet.paths)
    b = sheet.bounds()
    steps = len(win.doc.undo_stack)
    added = win.topo_map_dialog()
    assert seen["title"] == "Topographic Map"
    assert seen["start"] == (8, 200.0, "")
    assert added, "the command added nothing"
    assert len(win.doc.undo_stack) == steps + 1, "the map is not one undo step"
    cut = sheet.default_layer("cut")
    engrave = sheet.default_layer("engrave")
    cut_paths = [p for p in added if p.layer == cut]
    engr_paths = [p for p in added if p.layer == engrave]
    frames = [p for p in cut_paths if polygon_area(p.pts) > 0]
    assert len(frames) == 4, "the four layers are not laid out side by side"
    dx = float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0)) if b is not None else 0.0
    step = 200.0 + sheet_dialogs.TopoMapDialog.GAP
    for k, frame in enumerate(sorted(frames,
                                     key=lambda p: float(np.asarray(p.pts)[:, 0].min()))):
        q = np.asarray(frame.pts, dtype=float)
        lo, hi = float(q[:, 0].min()), float(q[:, 0].max())
        assert lo >= dx + k * step - 0.01 and hi <= dx + k * step + 200.0 + 0.01, \
            f"layer {k + 1} does not stand in its place of {step:g} mm"
    base = np.asarray(frames[0].pts, dtype=float)
    assert abs(float(base[:, 0].min()) - dx) < 1e-6 and abs(float(base[:, 1].min())) < 1e-6, \
        "the base layer is the full rectangle at the start of the stack"
    assert len(engr_paths) >= 4, "the numbers are not on the engrave layer"
    assert all(p in win.sheet_view.selected_paths() for p in added), "nothing is selected"
    assert "4 layers of 200 x 200 mm" in win.hint.text()
    win.doc.undo()
    assert win.doc.sheet.paths == before, "one undo step does not undo all"


def test_the_settings_and_the_last_file_come_back(win, monkeypatch, tmp_path):
    png = cone_png(tmp_path / "cone.png")
    monkeypatch.setattr(sheet_dialogs.QFileDialog, "getOpenFileName",
                        lambda *a, **k: (str(png), ""))
    seen = {}

    def fill(dlg):
        dlg.pick.click()
        dlg.layers.setValue(4)
        dlg.width.setValue(150.0)
        dlg.hole.setValue(0.0)
        dlg.numbers.setChecked(False)
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.topo_map_dialog()
    s = app_module.Settings()
    assert s.topo_layers == 4
    assert s.topo_width == 150.0
    assert s.topo_hole == 0.0
    assert s.topo_numbers is False
    assert s.topo_file == str(png)

    again = {}

    def look(dlg):
        again["layers"] = dlg.layers.value()
        again["width"] = dlg.width.value()
        again["hole"] = dlg.hole.value()
        again["numbers"] = dlg.numbers.isChecked()
        again["path"] = dlg.path_text
        again["heights"] = dlg.heights is not None
        return QDialog.Rejected

    monkeypatch.setattr(app_module.QDialog, "exec", look)
    assert win.topo_map_dialog() is None
    assert again == {"layers": 4, "width": 150.0, "hole": 0.0, "numbers": False,
                     "path": str(png), "heights": True}, again


def test_the_dialog_starts_without_data_and_says_what_it_wants(win):
    dlg = TopoMapDialog(win)
    assert dlg.path_text == ""
    assert "Choose the height data" in dlg.note.text()
    assert not dlg.buttons.button(QDialogButtonBox.Ok).isEnabled()


def test_the_dialog_reads_the_picture_and_shows_the_note(win, monkeypatch, tmp_path):
    png = cone_png(tmp_path / "cone.png")
    monkeypatch.setattr(sheet_dialogs.QFileDialog, "getOpenFileName",
                        lambda *a, **k: (str(png), ""))
    dlg = TopoMapDialog(win)
    dlg.pick.click()
    assert dlg.path_text == str(png)
    assert dlg.note.text() == "8 layers of 200 x 200 mm"
    assert dlg.buttons.button(QDialogButtonBox.Ok).isEnabled()
    dlg.layers.setValue(4)
    assert dlg.note.text() == "4 layers of 200 x 200 mm"
    dlg.show()
    QCoreApplication.processEvents()
    img = dlg.preview.grab().toImage().convertToFormat(QImage.Format_ARGB32)
    a = np.frombuffer(img.bits(), dtype=np.uint8).reshape(img.height(), img.width(), 4)
    assert int(np.count_nonzero(a[:, :, :3].min(axis=2) < 200)) > 500, "the preview drew none"


def test_a_flat_map_says_why_in_the_invalid_colour(win):
    from volura import theme
    dlg = TopoMapDialog(win)
    dlg.heights = np.full((20, 20), 0.5)
    dlg.refresh()
    assert "flat" in dlg.note.text()
    assert theme.color("invalid") in dlg.note.styleSheet()
    assert not dlg.buttons.button(QDialogButtonBox.Ok).isEnabled()


def test_a_file_that_is_no_height_map_says_so(win, monkeypatch, tmp_path):
    junk = tmp_path / "junk.png"
    junk.write_bytes(b"not a picture")
    monkeypatch.setattr(sheet_dialogs.QFileDialog, "getOpenFileName",
                        lambda *a, **k: (str(junk), ""))
    dlg = TopoMapDialog(win)
    dlg.pick.click()
    assert dlg.heights is None
    assert "picture" in dlg.note.text()
    assert not dlg.buttons.button(QDialogButtonBox.Ok).isEnabled()


def test_the_command_without_height_data_says_so(win):
    assert win.make_topo_map_sheet({"heights": None}) is None
    assert "Choose the height data" in win.hint.text()


def test_the_preview_paints_the_words_when_there_is_no_map(win):
    dlg = TopoMapDialog(win)
    dlg.show()
    QCoreApplication.processEvents()
    img = dlg.preview.grab().toImage().convertToFormat(QImage.Format_ARGB32)
    a = np.frombuffer(img.bits(), dtype=np.uint8).reshape(img.height(), img.width(), 4)
    ink = int(np.count_nonzero(a[:, :, :3].min(axis=2) < 200))
    assert ink > 0, "the words for no height data are not drawn"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))