"""Material Test: a grid of squares, every one burned with its own power and speed.

`volura.material_test` lays a grid of `cols` x `rows` squares on the worksheet: the power
rises from left to right, the speed from bottom to top (row 0 at the bottom), and every
square burns on a layer of its own, named after its power and its speed. An engrave test
fills the squares on raster layers, a cut test draws their outline on cut layers, and along
the axes stand the numbers of the powers and the speeds, engraved on one layer of their own
at a low power, so the labels never burn through. One run on a scrap then shows which square
burns darkest or cuts clean through.

These tests (Qt offscreen) measure the grid, check the labels, the rounding, the refused
input, the G-code of a cut test and the place in the interface (Laser and Mill menu next to
the jigsaw puzzle, the grid on the worksheet in one undo step, layers made or reused).

Run with:  python -m pytest tests/test_material_test.py
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QMenu  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import fonts, gcode, material_test  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

CELL, GAP = 10.0, 3.0
PITCH = CELL + GAP
POWERS, SPEEDS = (10.0, 100.0), (5.0, 50.0)
OPTIONS = {"kind": "engrave", "power_from": POWERS[0], "power_to": POWERS[1],
           "speed_from": SPEEDS[0], "speed_to": SPEEDS[1], "cols": 5, "rows": 5,
           "cell": CELL, "gap": GAP, "passes": 1}


def clean(text):
    return text.replace("&", "").replace("…", "").replace("...", "").strip()


def grid(**kw):
    """A material test of the options of the dialog; the keywords are the fields that change."""
    o = {"kind": "engrave", "power_from": POWERS[0], "power_to": POWERS[1],
         "speed_from": SPEEDS[0], "speed_to": SPEEDS[1], "cols": 5, "rows": 5,
         "cell": CELL, "gap": GAP, "passes": 1}
    o.update(kw)
    return material_test.of(o)


def label_name(made):
    """The name of the layer the letters stand on: the one no square burns on."""
    used = {c.layer for c in made["cells"]}
    return next(n for n, _op, _params in made["layers"] if n not in used)


def box(pts):
    """(xmin, ymin, xmax, ymax) of a loop."""
    q = np.asarray(pts, dtype=float)
    return (float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()),
            float(q[:, 1].max()))


def centre(pts):
    b = box(pts)
    return 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])


def menu_labels(win, title):
    for m in win.menuBar().findChildren(QMenu):
        if clean(m.title()) == title:
            return [clean(a.text()) for a in m.actions() if not a.isSeparator()]
    raise AssertionError(f"no menu {title}")


@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()            # handle the deferred initial view now
    w.resize(900, 600)
    yield w
    w.doc.dirty = False
    w.close()


# ------------------------------------------------------------------ the grid

def test_the_grid_is_a_square_per_power_and_speed_with_a_layer_of_its_own():
    made = grid()
    assert len(made["cells"]) == 25
    assert len(made["layers"]) == 26, "25 squares and one layer for the labels"
    names = [n for n, _op, _params in made["layers"]]
    assert len(set(names)) == 26
    dr = material_test.test_drawing(made)
    for c in made["cells"]:
        lay = dr.layers[c.layer]
        assert lay.op == "raster", "an engrave test is about how dark a fill burns"
        assert (lay.params["power"], lay.params["speed"]) == (c.power, c.speed)
        assert lay.params["passes"] == 1
    assert len([p for p in dr.paths if p.layer in {c.layer for c in made["cells"]}]) == 25


def test_the_power_rises_to_the_right_and_the_speed_upwards():
    made = grid()
    cols = sorted({c.col for c in made["cells"]})
    rows = sorted({c.row for c in made["cells"]})
    powers = {c.col: c.power for c in made["cells"]}
    speeds = {c.row: c.speed for c in made["cells"]}
    assert [powers[i] for i in cols] == [10.0, 32.0, 55.0, 78.0, 100.0]
    assert [speeds[j] for j in rows] == [5.0, 16.0, 28.0, 39.0, 50.0]
    assert powers[0] == POWERS[0] and powers[cols[-1]] == POWERS[1]
    assert speeds[0] == SPEEDS[0] and speeds[rows[-1]] == SPEEDS[1]
    # row 0 stands at the bottom of the grid
    low = min(made["cells"], key=lambda c: (c.row, c.col))
    high = max(made["cells"], key=lambda c: (c.row, c.col))
    assert box(low.loop)[1] < box(high.loop)[1]
    assert low.speed < high.speed


def test_the_squares_keep_their_gap_and_never_touch():
    made = grid()
    cells = [(c.col, c.row, box(c.loop)) for c in made["cells"]]
    for _c, _r, (x0, y0, x1, y1) in cells:
        assert (x1 - x0, y1 - y0) == pytest.approx((CELL, CELL))
    for a, b in zip(cells, cells[1:]):
        if a[1] == b[1]:                        # side by side in one row
            assert b[2][0] - a[2][2] == pytest.approx(GAP)
    for i in range(5):                          # one above the other in one column
        ys = sorted(b[1] for c, _r, b in cells if c == i)
        assert [round(y - x, 6) for x, y in zip(ys, ys[1:])] == [PITCH] * 4


def test_a_cut_test_draws_outlines_on_cut_layers():
    made = grid(kind="cut")
    dr = material_test.test_drawing(made)
    assert all(op == "cut" for _n, op, _p in made["layers"] if _n != label_name(made))
    for c in made["cells"]:
        assert not c.filled
        assert dr.layers[c.layer].op == "cut"
    for p in dr.paths:
        if p.layer == label_name(made):
            continue
        assert p.closed, "a square that is cut is a closed outline"
        assert len(p.pts) == 4


def test_the_values_are_rounded_to_sensible_steps():
    narrow = grid(cols=3, power_from=10.0, power_to=20.0)
    assert sorted({c.power for c in narrow["cells"]}) == [10.0, 15.0, 20.0]
    fine = grid(rows=3, speed_from=5.0, speed_to=6.0)
    assert sorted({c.speed for c in fine["cells"]}) == [5.0, 5.5, 6.0]


def test_the_number_of_passes_goes_on_every_square():
    made = grid(passes=3)
    dr = material_test.test_drawing(made)
    assert {dr.layers[c.layer].params["passes"] for c in made["cells"]} == {3}


def test_the_names_stay_unique_when_the_rounding_puts_squares_together():
    made = grid(cols=10, rows=10, power_from=10.0, power_to=11.0,
                   speed_from=5.0, speed_to=5.5)
    names = [n for n, _op, _params in made["layers"]]
    assert len(names) == 101 and len(set(names)) == 101


# ------------------------------------------------------------------ the labels

def test_the_numbers_stand_beside_the_grid_and_never_on_a_square():
    if not fonts.has_fonts():
        pytest.skip("this system has no fonts, so there are no labels to test")
    made = grid()
    dr = material_test.test_drawing(made)
    name = label_name(made)
    assert dr.layers[name].op == "engrave"
    assert dr.layers[name].params["power"] == pytest.approx(15.0), "the labels stay light"
    assert dr.layers[name].params["speed"] == pytest.approx(SPEEDS[1]), "and run fast"
    squares = [box(c.loop) for c in made["cells"]]
    letters = [p for p in dr.paths if p.layer == name]
    assert letters, "the grid should carry its numbers"
    for p in letters:
        b = box(p.pts)
        assert b[2] <= 1e-9 or b[3] <= 1e-9, "a label lies on a square"
        for s in squares:
            assert (b[2] < s[0] - 1e-9 or s[2] < b[0] - 1e-9
                    or b[3] < s[1] - 1e-9 or s[3] < b[1] - 1e-9), "a label lies on a square"
    low = [p for p in letters if box(p.pts)[3] < -1e-9]
    left = [p for p in letters if box(p.pts)[2] < -1e-9]
    # the numbers stand next to the grid, the title of an axis further out of it
    lh = 3.0
    number_y = -(material_test.LABEL_ROOM + 0.5 * lh)
    title_y = -(material_test.LABEL_ROOM + lh + material_test.TITLE_ROOM + 0.4 * lh)
    number_x = -(material_test.LABEL_ROOM + 0.5 * material_test.LABEL_WIDTH * lh)
    title_x = number_x - (material_test.LABEL_WIDTH * lh + material_test.TITLE_ROOM)
    numbers = [p for p in low if centre(p.pts)[1] > 0.5 * (number_y + title_y)]
    titles = [p for p in low if centre(p.pts)[1] <= 0.5 * (number_y + title_y)]
    speeds = [p for p in left if centre(p.pts)[0] > 0.5 * (number_x + title_x)]
    for i in range(5):                          # a number under every column
        at = i * PITCH + 0.5 * CELL
        assert any(abs(centre(p.pts)[0] - at) <= 0.5 * PITCH for p in numbers), f"column {i}"
    for j in range(5):                          # and one left of every row
        at = j * PITCH + 0.5 * CELL
        assert any(abs(centre(p.pts)[1] - at) <= 0.5 * PITCH for p in speeds), f"row {j}"
    assert titles and len(left) > len(speeds), "and the two axis titles"


def test_without_fonts_the_grid_has_no_labels(monkeypatch):
    monkeypatch.setattr(fonts, "has_fonts", lambda: False)
    monkeypatch.setattr(fonts, "text_loops", lambda *a, **kw: [])
    made = grid()
    assert made["labels"] == []
    assert len(made["cells"]) == 25
    assert len(material_test.test_drawing(made).paths) == 25


# ------------------------------------------------------------------ the errors

def test_a_grid_that_no_machine_can_burn_is_refused():
    with pytest.raises(ValueError, match="columns and rows"):
        grid(cols=1)
    with pytest.raises(ValueError, match="columns and rows"):
        grid(rows=11)
    with pytest.raises(ValueError, match="start at"):
        material_test.material_test(powers=(50.0,))
    with pytest.raises(ValueError, match="start at"):
        material_test.material_test(speeds=())
    with pytest.raises(ValueError, match="0 and 100"):
        grid(power_to=120.0)
    with pytest.raises(ValueError, match="greater than zero"):
        grid(speed_from=0.0)
    with pytest.raises(ValueError, match="at least"):
        grid(cell=2.0)
    with pytest.raises(ValueError, match="not negative"):
        grid(gap=-1.0)
    with pytest.raises(ValueError, match="at least once"):
        grid(passes=0)
    with pytest.raises(ValueError, match="engraves or cuts"):
        material_test.material_test(op="print")


# ------------------------------------------------------------------ the G-code

def test_the_g_code_of_a_cut_test_carries_the_power_and_the_speed_of_every_square():
    made = grid(kind="cut", cols=3, rows=2)
    text = gcode.grbl_laser(material_test.test_drawing(made), s_max=1000)
    powers = {c.power for c in made["cells"]}
    assert len(powers) == 3, "every column burns at its own power"
    for power in powers:
        assert f"S{round(power * 1000 / 100)}" in text
    for speed in {c.speed for c in made["cells"]}:
        assert f"F{speed * 60:g}" in text
    assert "M5" in text


# ------------------------------------------------------------------ in the window

def test_the_command_adds_the_grid_in_one_undo_step(win):
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    added = win.make_material_test_sheet(OPTIONS)
    assert added, "nothing on the worksheet"
    assert len(win.doc.undo_stack) == steps + 1, "the grid is not one undo step"
    assert len(win.doc.sheet.paths) == len(before) + len(added)
    made = grid()
    names = {n for n, _op, _params in made["layers"]}
    assert len(names) == 26 and names <= set(win.doc.sheet.layers)
    assert all(int(p.src) == int(added[0].src) for p in added), "the grid is one part"
    assert all(p in win.sheet_view.selected_paths() for p in added)
    assert win.hint.text() == ("Burn it on a scrap, pick the best square, and set that power "
                               "and speed on your own layer.")
    win.doc.undo()
    assert win.doc.sheet.paths == before
    assert not any(n in win.doc.sheet.layers for n in names), "undo leaves the layers behind"


def test_the_grid_lands_to_the_right_of_what_is_already_on_the_sheet(win):
    sheet = win.doc.sheet
    sheet.add_path([[0.0, 0.0], [40.0, 0.0], [40.0, 30.0], [0.0, 30.0]], closed=True,
                   layer=sheet.default_layer("cut"))
    added = win.make_material_test_sheet(OPTIONS)
    label = label_name(grid())
    pts = np.vstack([np.asarray(p.pts, dtype=float) for p in added if p.layer != label])
    assert float(pts[:, 0].min()) == pytest.approx(40.0 + sheet.sheet_gap)
    assert float(pts[:, 1].min()) == pytest.approx(0.0)


def test_an_empty_worksheet_gets_the_grid_at_its_origin(win):
    added = win.make_material_test_sheet(OPTIONS)
    label = label_name(grid())
    pts = np.vstack([np.asarray(p.pts, dtype=float) for p in added if p.layer != label])
    assert float(pts[:, 0].min()) == pytest.approx(0.0)
    assert float(pts[:, 1].min()) == pytest.approx(0.0)


def test_a_layer_of_that_name_is_reused_and_comes_back_on_undo(win):
    sheet = win.doc.sheet
    lay = sheet.ensure_layer("Test 10% 5 mm/s", "#123456", "cut")
    lay.params = {"power": 1.0, "speed": 2.0, "passes": 9, "kerf": 0.5}
    win.make_material_test_sheet(OPTIONS)
    lay = sheet.layers["Test 10% 5 mm/s"]
    assert lay.color == "#123456", "the colour of a layer that was there stays"
    assert lay.op == "raster"
    assert (lay.params["power"], lay.params["speed"], lay.params["passes"]) == (10.0, 5.0, 1)
    assert lay.params["kerf"] == pytest.approx(0.5), "what the test does not say stays"
    assert len([p for p in sheet.paths if p.layer == "Test 10% 5 mm/s"]) == 1
    win.doc.undo()
    lay = sheet.layers["Test 10% 5 mm/s"]
    assert (lay.op, lay.color) == ("cut", "#123456")
    assert (lay.params["power"], lay.params["passes"]) == (1.0, 9)


def test_the_dialog_starts_at_the_last_values_and_remembers_the_new_ones(win, monkeypatch):
    seen = {}

    def fill(dlg):
        seen["title"] = dlg.windowTitle()
        seen["kind"] = dlg.kind.currentData()
        seen["start"] = (dlg.power_from.value(), dlg.power_to.value(), dlg.speed_from.value(),
                         dlg.speed_to.value(), dlg.cols.value(), dlg.rows.value())
        seen["note"] = dlg.note.text()
        dlg.power_from.setValue(20.0)
        dlg.cols.setValue(4)
        dlg.passes.setValue(2)
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.settings.material_test_kind = "engrave"
    win.settings.material_test_power_from = 15.0
    win.settings.material_test_power_to = 90.0
    win.settings.material_test_speed_from = 8.0
    win.settings.material_test_speed_to = 40.0
    win.settings.material_test_cols = 3
    win.settings.material_test_rows = 4
    win.material_test_dialog()
    assert seen["title"] == "Material Test"
    assert seen["kind"] == "engrave"
    assert seen["start"] == (15.0, 90.0, 8.0, 40.0, 3, 4)
    assert "squares" in seen["note"]
    assert win.settings.material_test_power_from == pytest.approx(20.0)
    assert win.settings.material_test_cols == 4
    assert win.settings.material_test_passes == 2
    s = app_module.Settings()
    assert (s.material_test_power_to, s.material_test_rows) == (90.0, 4)


def test_the_kind_of_the_dialog_comes_from_the_settings(win):
    from volura.sheet_dialogs import MaterialTestDialog
    win.settings.material_test_kind = "cut"
    dlg = MaterialTestDialog(win)
    assert dlg.options()["kind"] == "cut"
    win.settings.material_test_kind = "engrave"


def test_the_material_test_follows_the_clock_face_in_the_laser_menu(win):
    labels = menu_labels(win, "Laser and Mill")
    # the jigsaw, the puzzle, the folding box or card, the topographic map, the slice
    # command, the ring bowl, the drawer dividers, the dice tower, the xylophone, the
    # names from a list, the layered sign, the Christmas ornament, the clock face, then
    # the test
    assert labels.index("Puzzle") == labels.index("Jigsaw Puzzle") + 1
    assert labels.index("Folding Box or Card") == labels.index("Puzzle") + 1
    assert labels.index("Topographic Map") == labels.index("Folding Box or Card") + 1
    assert labels.index("Slice Model into Layers") == labels.index("Topographic Map") + 1
    assert labels.index("Ring Bowl") == labels.index("Slice Model into Layers") + 1
    assert labels.index("Interlocking Slices") == labels.index("Ring Bowl") + 1
    assert labels.index("Drawer Dividers") == labels.index("Interlocking Slices") + 1
    assert labels.index("Wine Rack") == labels.index("Drawer Dividers") + 1
    assert labels.index("Spice Rack") == labels.index("Wine Rack") + 1
    assert labels.index("Dollhouse Furniture") == labels.index("Spice Rack") + 1
    assert labels.index("Dice Tower") == labels.index("Dollhouse Furniture") + 1
    assert labels.index("Truss Bridge") == labels.index("Automaton") + 1
    assert labels.index("Xylophone") == labels.index("Truss Bridge") + 1
    assert labels.index("Names from a List") == labels.index("Xylophone") + 1
    assert labels.index("Layered Sign") == labels.index("Names from a List") + 1
    assert labels.index("Bookends") == labels.index("Layered Sign") + 1
    assert labels.index("Abacus") == labels.index("Bookends") + 1
    assert labels.index("Key Rack") == labels.index("Abacus") + 1
    assert labels.index("Name Train") == labels.index("Key Rack") + 1
    assert labels.index("Toy Car") == labels.index("Name Train") + 1
    assert labels.index("Marble Run") == labels.index("Toy Car") + 1
    assert labels.index("Trebuchet") == labels.index("Marble Run") + 1
    assert labels.index("Sundial") == labels.index("Trebuchet") + 1
    assert labels.index("Picture Frame") == labels.index("Sundial") + 1
    assert labels.index("Pinhole Camera") == labels.index("Picture Frame") + 1
    assert labels.index("Periscope") == labels.index("Pinhole Camera") + 1
    assert labels.index("Shadow Box") == labels.index("Periscope") + 1
    assert labels.index("Christmas Ornament") == labels.index("Shadow Box") + 1
    assert labels.index("Mobile") == labels.index("Christmas Ornament") + 1
    assert labels.index("Clock Face") == labels.index("Mobile") + 1
    # the perpetual calendar, the advent calendar, the game board, the chess pieces, the
    # kumiko pattern, the celtic knot and the maze stand between the clock face and the test
    assert labels.index("Perpetual Calendar") == labels.index("Clock Face") + 1
    assert labels.index("Advent Calendar") == labels.index("Perpetual Calendar") + 1
    assert labels.index("Kumiko Pattern") == labels.index("Perpetual Calendar") + 4
    assert labels.index("Celtic Knot") == labels.index("Kumiko Pattern") + 1
    assert labels.index("Maze") == labels.index("Celtic Knot") + 1
    assert labels.index("Material Test") == labels.index("Perpetual Calendar") + 7


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))