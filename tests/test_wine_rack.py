"""Wine racks: a rack for bottles that lie down, cut on the laser or milled.

`volura.wine_rack` draws a rack of rows of bottles: every row a front board with a hole for
the neck of a bottle and a back board with a hole for its body, held apart by two side
panels with finger joints, stacked in rows for a cupboard shelf or for the wall. These
tests measure the boards and their holes, the joint between a board and a side panel, the
rack in 3D with a bottle in every hole, the rows, the top plate and the keyholes, what the
rack refuses, and the command end to end: the dialog, the parts on the worksheet in one
undo step and the settings that come back.

Run with:  python -m pytest tests/test_wine_rack.py
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import manifold3d as mf  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication, QLocale  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QMenu  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import boxgen, wine_rack  # noqa: E402
from volura.sheet_dialogs import WineRackDialog  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

T = 6.0
FIT = 0.1
BODY_D = 80.0
NECK_D = 32.0
BODY_LEN = 210.0
PITCH = BODY_D + 12.0                 # the distance from one hole to the next
WIDTH = 4 * PITCH + 40.0              # the boards between the two side panels
HEIGHT = BODY_D + 30.0                # one row of bottles
GAP = 0.6 * BODY_LEN                  # the two boards of a row
DEPTH = GAP + 2.0 * T                 # the side panels reach over both
HIGH = 3 * HEIGHT                     # the side panels hold three rows


@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()            # handle the deferred initial view now
    w.resize(900, 600)
    w.settings.winerack_cols = 4
    w.settings.winerack_rows = 3
    w.settings.winerack_body_d = 80.0
    w.settings.winerack_neck_d = 32.0
    w.settings.winerack_body_len = 210.0
    w.settings.winerack_t = 6.0
    w.settings.winerack_fit = 0.1
    w.settings.winerack_top = False
    w.settings.winerack_wall = False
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


def rack(**kw):
    """A rack of 4 by 3 bottles, unless a test says otherwise."""
    kw.setdefault("t", T)
    return wine_rack.wine_rack(**kw)


def of_kind(made, kind):
    """The panels of one kind, in the order of the rack."""
    return [p for p in made["panels"] if str(p.name) == kind]


def centre(loop):
    """The middle of a closed loop of a hole."""
    return np.asarray(loop, dtype=float).mean(axis=0)


def spans_at(pts, u):
    """The spans of the contour of a part at one u, as (start, end) pairs."""
    q = np.asarray(pts, dtype=float)
    at = q[np.isclose(q[:, 0], u, rtol=0.0, atol=1e-9), 1]
    return sorted(tuple(sorted((float(a), float(b)))) for a, b in zip(at[::2], at[1::2]))


def ink(widget):
    """How many dark pixels the preview drew."""
    img = widget.grab().toImage()
    a = np.frombuffer(img.bits(), dtype=np.uint8).reshape(img.height(), img.width(), 4)
    return int(np.count_nonzero(a[:, :, :3].min(axis=2) < 200))


# ------------------------------------------------------------------ the boards

def test_every_row_has_a_front_and_a_back_board_and_two_sides():
    made = rack()
    fronts, backs = of_kind(made, wine_rack.PANEL_LABELS["front"]), \
        of_kind(made, wine_rack.PANEL_LABELS["back"])
    sides = of_kind(made, wine_rack.PANEL_LABELS["side"])
    assert len(made["panels"]) == 8 and len(sides) == 2
    assert len(fronts) == 3 and len(backs) == 3
    assert made["bottles"] == 12
    for p in fronts:
        assert len(p.holes) == 4, "a front board has a hole for every bottle"
    for p in backs:
        assert len(p.holes) == 4, "a back board has a hole for every bottle"
    for p in sides:
        assert not getattr(p, "holes", ())
    # the holes are the size they must be: the neck of the bottle and its body, each with
    # room around it, and they are in line with each other
    for f, b in zip(fronts, backs):
        for neck, body in zip(f.holes, b.holes):
            assert np.allclose(centre(neck)[:2], centre(body)[:2])
            # the holes are circles, drawn with a finite number of sides, so they are a
            # hair under their diameter
            r_neck = 0.5 * (np.asarray(neck)[:, 0].max() - np.asarray(neck)[:, 0].min())
            r_body = 0.5 * (np.asarray(body)[:, 0].max() - np.asarray(body)[:, 0].min())
            assert r_neck == pytest.approx(0.5 * (NECK_D + 4.0), abs=0.05)
            assert r_body == pytest.approx(0.5 * (BODY_D + 4.0), abs=0.05)


def test_the_holes_are_pitched_and_centred_in_the_board():
    made = rack()
    front = of_kind(made, wine_rack.PANEL_LABELS["front"])[0]
    xs = sorted(centre(h)[0] for h in front.holes)
    assert xs == pytest.approx([20.0 + 0.5 * PITCH + k * PITCH for k in range(4)])
    for h in front.holes:
        assert centre(h)[1] == pytest.approx(0.5 * HEIGHT), "the holes are centred in height"
    pts = np.asarray(front.points)
    assert pts[:, 0].min() == pytest.approx(-T) and pts[:, 0].max() == pytest.approx(WIDTH + T)
    assert pts[:, 1].max() == pytest.approx(HEIGHT)


# ------------------------------------------------------------------ the joint

def test_every_tab_of_a_board_end_fits_a_slot_of_the_side_panel():
    made = rack()
    board = of_kind(made, wine_rack.PANEL_LABELS["front"])[0]
    side = of_kind(made, wine_rack.PANEL_LABELS["side"])[0]
    tabs = spans_at(board.points, -T)              # the fingers on the end of the board
    slots = spans_at(side.points, T + FIT)         # the slots at the front edge of the side
    assert len(tabs) == 3 and len(slots) == 3 * 3, "three fingers per board, one row of them"
    for k in range(3):
        for a, b in tabs:
            # the slot is the tab a fit wider, at the height of the board in its row
            want = (k * HEIGHT + a - 0.5 * FIT, k * HEIGHT + b + 0.5 * FIT)
            assert any(np.allclose(s, want, atol=1e-9) for s in slots), (k, a, b)
    # and the slot runs past the tab of the board: the tab is a sheet thick and the slot a
    # sheet plus the fit deep, so it comes out flush with the outer face of the side
    assert np.any(np.isclose(side.points[:, 0], T + FIT))
    assert not np.any(np.isclose(side.points[:, 0], T))
    # the back boards have their slots at the back edge of the side, the same way round
    back = spans_at(side.points, DEPTH - T - FIT)
    assert len(back) == len(slots)
    for (a0, b0), (a1, b1) in zip(back, slots):
        assert a0 == pytest.approx(a1, abs=1e-9) and b0 == pytest.approx(b1, abs=1e-9)


def test_the_fingers_keep_the_corners_of_the_board():
    made = rack()
    board = of_kind(made, wine_rack.PANEL_LABELS["front"])[0]
    pts = np.asarray(board.points)
    # the corners of the board are material of the board: the first finger starts above the
    # bottom of the board and the last one ends below its top
    tabs = spans_at(pts, -T)
    assert tabs[0][0] > 1.0 and tabs[-1][1] < HEIGHT - 1.0
    # the slots of two rows never run together: a slot of one row stops below the board
    # above it and the next one starts above the board below it
    slots = sorted(spans_at(pts, -T) + [(k * HEIGHT + a - 0.5 * FIT, k * HEIGHT + b + 0.5 * FIT)
                                        for k in range(1, 3) for a, b in tabs])
    for (a0, b0), (a1, _b1) in zip(slots, slots[1:]):
        assert a1 > b0, "two slots of the side panel run together"


# ------------------------------------------------------------------ in 3D

def test_the_parts_do_not_touch_each_other():
    made = rack()
    mans = boxgen.panels_to_manifolds(made["panels"])
    assert len(mans) == len(made["panels"])
    for i in range(len(mans)):
        for j in range(i + 1, len(mans)):
            assert (mans[i] ^ mans[j]).volume() < 1.0, f"panels {i} and {j} overlap"


def test_a_bottle_lies_in_every_hole_pair_without_touching_a_panel():
    made = rack()
    mans = boxgen.panels_to_manifolds(made["panels"])
    worst = 0.0
    for k in range(3):
        z = k * HEIGHT + 0.5 * HEIGHT
        for j in range(4):
            x = 20.0 + 0.5 * PITCH + j * PITCH
            # the body from the back board to the front one, the neck through the front one
            body = mf.Manifold.cylinder(GAP + T, 0.5 * BODY_D, circular_segments=64) \
                .rotate([-90.0, 0.0, 0.0]).translate([x, T, z])
            neck = mf.Manifold.cylinder(T + 20.0, 0.5 * NECK_D, circular_segments=48) \
                .rotate([-90.0, 0.0, 0.0]).translate([x, -20.0, z])
            bottle = body + neck
            for panel, man in zip(made["panels"], mans):
                got = (bottle ^ man).volume()
                worst = max(worst, got)
                assert got < 0.5, f"the bottle of row {k} hole {j} touches {panel.name}"
    assert worst == pytest.approx(0.0, abs=0.5)


# ------------------------------------------------------------------ the rows

def test_the_rows_stack_and_the_sides_hold_them_all():
    made = rack(rows=3)
    fronts = of_kind(made, wine_rack.PANEL_LABELS["front"])
    backs = of_kind(made, wine_rack.PANEL_LABELS["back"])
    for k, (f, b) in enumerate(zip(fronts, backs)):
        for panel in (f, b):
            pts = np.asarray(panel.placed(), dtype=float)
            assert float(pts[:, 2].min()) == pytest.approx(k * HEIGHT)
            assert float(pts[:, 2].max()) == pytest.approx((k + 1) * HEIGHT)
    for panel in made["panels"]:
        pts = np.asarray(panel.placed(), dtype=float)
        assert float(pts[:, 2].min()) >= -1e-9
        assert float(pts[:, 2].max()) <= HIGH + 1e-9, "a part stands above the side panels"
    for side in of_kind(made, wine_rack.PANEL_LABELS["side"]):
        pts = np.asarray(side.placed(), dtype=float)
        assert float(pts[:, 2].min()) == pytest.approx(0.0)
        assert float(pts[:, 2].max()) == pytest.approx(HIGH)
    w, d, h = made["size"]
    assert (w, d, h) == pytest.approx((WIDTH + 2 * T, DEPTH, HIGH))


# ------------------------------------------------------------------ the top and the wall

def test_a_top_plate_lies_in_the_fingers_of_both_sides():
    made = rack(top=True)
    assert len(made["panels"]) == 9
    top = made["panels"][-1]
    assert str(top.name) == wine_rack.PANEL_LABELS["top"]
    pts = np.asarray(top.placed(), dtype=float)
    # it lies at the top of the rack, and its tabs reach over both side panels
    assert float(pts[:, 2].min()) == pytest.approx(HIGH)
    assert float(pts[:, 2].max()) == pytest.approx(HIGH)
    assert float(pts[:, 0].min()) == pytest.approx(-T)
    assert float(pts[:, 0].max()) == pytest.approx(WIDTH + T)
    top_man = boxgen.panels_to_manifolds([top])[0]
    assert float(np.asarray(top_man.bounding_box(), dtype=float)[5]) == \
        pytest.approx(HIGH + T), "the plate is not as thick as the sheet"
    for side in of_kind(made, wine_rack.PANEL_LABELS["side"]):
        q = np.asarray(side.placed(), dtype=float)
        assert float(q[:, 2].max()) == pytest.approx(HIGH + T), "the sides do not carry it"
        assert np.any(np.isclose(q[:, 2], HIGH)), "the top edge has no recesses for it"
    # and nothing touches: the plate lies in the recesses of both sides
    mans = boxgen.panels_to_manifolds(made["panels"])
    for i in range(len(mans)):
        for j in range(i + 1, len(mans)):
            assert (mans[i] ^ mans[j]).volume() < 1.0, f"panels {i} and {j} overlap"


def test_keyholes_hang_the_top_row_on_the_wall():
    made = rack(wall=True)
    backs = of_kind(made, wine_rack.PANEL_LABELS["back"])
    assert [len(p.holes) for p in backs] == [4, 4, 6], "only the top row gets keyholes"
    for hole in backs[2].holes[4:]:
        q = np.asarray(hole, dtype=float)
        # a keyhole: a circle for the head of the screw with a slot up from it
        assert float(q[:, 0].max() - q[:, 0].min()) == pytest.approx(wine_rack.KEYHOLE_D,
                                                                     abs=0.05)
        assert float(q[:, 1].max()) == pytest.approx(0.5 * HEIGHT + wine_rack.KEYHOLE_L,
                                                     abs=0.05)
        assert float(q[:, 1].min()) == pytest.approx(0.5 * HEIGHT - 0.5 * wine_rack.KEYHOLE_D,
                                                     abs=0.05)
        # it stands in the margin of the board, beside the holes of the bottles
        lo, hi = float(q[:, 0].min()), float(q[:, 0].max())
        assert (lo >= 0.0 and hi <= wine_rack.MARGIN) or \
            (lo >= WIDTH - wine_rack.MARGIN and hi <= WIDTH)
    # the bottles still lie in the holes of that board
    mans = boxgen.panels_to_manifolds(made["panels"])
    for i in range(len(mans)):
        for j in range(i + 1, len(mans)):
            assert (mans[i] ^ mans[j]).volume() < 1.0


# ------------------------------------------------------------------ what it refuses

def test_the_rack_refuses_what_it_cannot_cut():
    with pytest.raises(ValueError) as got:
        rack(cols=0)
    assert "12" in str(got.value)
    with pytest.raises(ValueError) as got:
        rack(rows=9)
    assert "8" in str(got.value)
    with pytest.raises(ValueError) as got:
        rack(neck_d=45.0, body_d=50.0)
    assert "20" in str(got.value)
    with pytest.raises(ValueError) as got:
        rack(t=2.0)
    assert "3" in str(got.value)
    with pytest.raises(ValueError) as got:
        rack(body_d=130.0)
    assert "120" in str(got.value)
    # twelve columns of fat bottles are wider than a rack may be
    with pytest.raises(ValueError) as got:
        rack(cols=12, body_d=120.0)
    assert "1200" in str(got.value)
    # twelve columns of small ones are not
    assert rack(cols=12, body_d=60.0, neck_d=30.0)["bottles"] == 36


def test_the_parts_lie_out_on_the_worksheet():
    made = rack(cols=2, rows=2, top=True)
    arr = np.vstack([np.asarray(loop, dtype=float) for loop in made["cut"]])
    assert float(arr[:, 0].min()) == pytest.approx(0.0)
    assert float(arr[:, 1].min()) == pytest.approx(0.0)
    # every part lies out as one loop with its holes as loops of their own
    assert len(made["parts"]) == len(made["panels"])
    assert sum(1 + len(part["holes"]) for part in made["parts"]) == len(made["cut"])
    for part in made["parts"]:
        assert part["name"]
        assert any(np.array_equal(q, part["loop"]) for q in made["cut"]), "a part is missing"
        for hole in part["holes"]:
            assert any(np.array_equal(q, hole) for q in made["cut"]), "a hole is missing"


# ------------------------------------------------------------------ in the window

def test_the_wine_rack_follows_the_drawer_dividers_in_the_laser_menu(win):
    labels = menu_labels(win, "Laser and Mill")
    assert labels.index("Wine Rack") == labels.index("Drawer Dividers") + 1


def test_the_command_puts_the_parts_on_the_worksheet_in_one_undo_step(win, monkeypatch):
    seen = {}

    def fill(dlg):
        seen["title"] = dlg.windowTitle()
        seen["start"] = (dlg.cols.value(), dlg.rows.value(), dlg.body_d.value(),
                         dlg.neck_d.value(), dlg.body_len.value(), dlg.thickness.value(),
                         dlg.fit.value(), dlg.top.isChecked(), dlg.wall.isChecked())
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    made = rack()
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    added = win.wine_rack_dialog()
    assert seen["title"] == "Wine Rack"
    assert seen["start"] == (4, 3, 80.0, 32.0, 210.0, 6.0, 0.1, False, False)
    assert added, "the command added nothing"
    assert len(win.doc.undo_stack) == steps + 1, "the rack is not one undo step"
    sheet = win.doc.sheet
    cut = sheet.default_layer("cut")
    cut_paths = [p for p in added if p.layer == cut]
    # the outlines and the holes of every part, and nothing else
    assert len(cut_paths) == len(made["cut"])
    assert all(p.closed and p.filled for p in added)
    assert all(p.src for p in added), "every part keeps its source number"
    assert {p.src for p in added} == set(range(1, len(made["parts"]) + 1))
    assert all(p in win.sheet_view.selected_paths() for p in added), "nothing is selected"
    assert "12 bottles" in win.hint.text()
    win.doc.undo()
    assert win.doc.sheet.paths == before, "one undo step does not undo all"


def test_the_command_places_the_rack_in_the_model(win, monkeypatch):
    def fill(dlg):
        dlg.to_model.click()
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    before = list(win.doc.groups)
    groups = win.wine_rack_dialog()
    assert groups and len(groups) == 8, "every part of the rack is its own group"
    assert win.mode == "3d"
    assert all(str(g.name).startswith("Wine rack - ") for g in groups)
    assert [g for g in win.doc.groups if g not in before] == groups
    assert "12 bottles" in win.hint.text()
    win.doc.undo()
    assert win.doc.groups == before, "one undo step does not undo all"


def test_the_settings_come_back(win, monkeypatch):
    seen = {}

    def fill(dlg):
        dlg.cols.setValue(3)
        dlg.rows.setValue(2)
        dlg.body_d.setValue(90.0)
        dlg.neck_d.setValue(30.0)
        dlg.body_len.setValue(250.0)
        dlg.thickness.setValue(9.0)
        dlg.fit.setValue(0.3)
        dlg.top.setChecked(True)
        dlg.wall.setChecked(True)
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.wine_rack_dialog()
    s = app_module.Settings()
    assert s.winerack_cols == 3 and s.winerack_rows == 2
    assert s.winerack_body_d == 90.0 and s.winerack_neck_d == 30.0
    assert s.winerack_body_len == 250.0 and s.winerack_t == 9.0 and s.winerack_fit == 0.3
    assert s.winerack_top is True and s.winerack_wall is True

    def look(dlg):
        seen["start"] = (dlg.cols.value(), dlg.rows.value(), dlg.body_d.value(),
                         dlg.neck_d.value(), dlg.body_len.value(), dlg.thickness.value(),
                         dlg.fit.value(), dlg.top.isChecked(), dlg.wall.isChecked())
        return QDialog.Rejected

    monkeypatch.setattr(app_module.QDialog, "exec", look)
    assert win.wine_rack_dialog() is None
    assert seen["start"] == (3, 2, 90.0, 30.0, 250.0, 9.0, 0.3, True, True), seen


def mm(value):
    """A length the way the dialog writes it, in the locale of this computer."""
    return QLocale().toString(float(value), "f", 1)


def test_the_dialog_says_how_many_bottles_and_how_big_the_rack_is(win):
    dlg = WineRackDialog(win)
    w, d, h = rack()["size"]
    assert dlg.note.text() == f"12 bottles, {mm(w)} x {mm(d)} x {mm(h)} mm"
    assert dlg.to_sheet.isEnabled() and dlg.to_model.isEnabled()
    dlg.rows.setValue(1)
    assert dlg.note.text().startswith("4 bottles,")
    dlg.top.setChecked(True)
    assert dlg.note.text() == \
        f"4 bottles, {mm(w)} x {mm(d)} x {mm(HEIGHT + T)} mm"
    dlg.close()


def test_the_dialog_shows_what_is_wrong(win):
    from volura import theme
    dlg = WineRackDialog(win)
    # a neck that is not at least 20 mm smaller than the body of the bottle
    dlg.body_d.setValue(50.0)
    dlg.neck_d.setValue(35.0)
    assert "20" in dlg.note.text()
    assert theme.color("invalid") in dlg.note.styleSheet()
    assert not dlg.to_sheet.isEnabled() and not dlg.to_model.isEnabled()
    # a rack wider than a rack may be
    dlg.body_d.setValue(120.0)
    dlg.neck_d.setValue(32.0)
    dlg.cols.setValue(12)
    assert "1200" in dlg.note.text()
    assert not dlg.to_model.isEnabled()
    dlg.close()


def test_the_preview_draws_the_rack_and_the_parts(win):
    dlg = WineRackDialog(win)
    dlg.show()
    QCoreApplication.processEvents()
    assert ink(dlg.preview) > 500, "the preview drew nothing"
    dlg.rows.setValue(1)
    QCoreApplication.processEvents()
    assert ink(dlg.preview) > 200
    dlg.close()


def test_the_preview_shows_the_bottles_that_lie_in_the_rack(win):
    dlg = WineRackDialog(win)
    dlg.show()
    QCoreApplication.processEvents()
    img = dlg.preview.grab().toImage()
    a = np.frombuffer(img.bits(), dtype=np.uint8).reshape(img.height(), img.width(), 4)
    rgb = a[:, :, :3].astype(int)
    # the bottles are the grey dotted circles over the boards
    grey = np.count_nonzero((np.abs(rgb - 128).max(axis=2) < 40) & (rgb.min(axis=2) > 80))
    assert grey > 50, "the preview drew no bottles"
    dlg.rows.setValue(1)
    QCoreApplication.processEvents()
    img = dlg.preview.grab().toImage()
    a = np.frombuffer(img.bits(), dtype=np.uint8).reshape(img.height(), img.width(), 4)
    rgb = a[:, :, :3].astype(int)
    few = np.count_nonzero((np.abs(rgb - 128).max(axis=2) < 40) & (rgb.min(axis=2) > 80))
    assert few < grey, "one row shows no fewer bottles than three"
    dlg.close()