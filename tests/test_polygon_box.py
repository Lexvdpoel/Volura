"""A polygon box for the laser: five to twelve sides, an N-gon bottom and lid and the
walls as one strip that bends on a living hinge.

`volura.polygon_box` draws the flat parts - the strip of wall with its tabs and the slits
of its hinges, the bottom plate with the slots the tabs drop into, the lid and its lip -
and these tests measure them: the length of the strip, the tabs in the slots, the hinge in
every flex zone, what is refused, and the command end to end: the dialog, the parts on the
cut layer in one undo step and the settings that come back.

Run with:  python -m pytest tests/test_polygon_box.py
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication, QLocale  # noqa: E402
from PySide6.QtGui import QImage  # noqa: E402
from PySide6.QtWidgets import (QApplication, QDialog, QDialogButtonBox, QMenu, QSpinBox) \
    # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import errors, polygon_box  # noqa: E402
from volura.sheet_dialogs import PolygonBoxDialog  # noqa: E402
from volura.vector2d import polygon_area  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

N, D, H, T = 6, 100.0, 60.0, 3.0


def strip(**kw):
    """The strip of the test box, with what the test asks for."""
    kw.setdefault("N", N)
    kw.setdefault("D", D)
    kw.setdefault("H", H)
    kw.setdefault("t", T)
    return polygon_box.strip(**kw)


def inside(loop, q):
    """Whether the point `q` lies in the area enclosed by the closed loop `loop`."""
    p = np.asarray(loop, dtype=float)
    x, y = float(q[0]), float(q[1])
    hit = False
    for a, b in zip(p, np.roll(p, -1, axis=0)):
        if (float(a[1]) > y) != (float(b[1]) > y):
            x0 = float(a[0]) + (y - float(a[1])) * (float(b[0]) - float(a[0])) \
                / (float(b[1]) - float(a[1]))
            if x < x0:
                hit = not hit
    return hit


def tabs(outline):
    """The (centre, width) of every tab of the strip along its bottom edge."""
    p = np.asarray(outline, dtype=float)
    below = p[p[:, 1] < -1e-9]
    assert len(below) % 2 == 0
    return [(float(0.5 * (below[k, 0] + below[k + 1, 0])),
             float(below[k + 1, 0] - below[k, 0])) for k in range(0, len(below), 2)]


def on_neutral(N_, D_, t_, s):
    """The point of the neutral line of the walls at arc length `s` along the strip."""
    pts = polygon_box.polygon_points(N_, polygon_box.neutral_radius(N_, D_, t_))
    side = polygon_box.wall_side(N_, D_, t_)
    k = int(s // side)
    a, b = pts[k % N_], pts[(k + 1) % N_]
    return a + (b - a) * ((s - k * side) / side)


# ------------------------------------------------------------------ the strip

def test_the_strip_is_one_closed_loop_with_a_tab_and_a_hinge_per_side():
    made = strip()
    assert polygon_area(made["outline"]) > 0.0, "the outline runs counter-clockwise"
    assert len(tabs(made["outline"])) == N, "one tab per panel"
    assert len(made["flex"]) == N, "one flex zone per corner"
    assert made["slits"], "no slits at all"
    assert len(made["slits"]) % N == 0, "every flex zone has its slits"


def test_the_strip_is_as_long_as_its_panels_and_its_glue_overlap():
    made = strip()
    side = polygon_box.wall_side(N, D, T)
    assert made["length"] == pytest.approx(N * side + polygon_box.GLUE_OVERLAP, abs=1e-9)
    assert made["outline"][:, 0].max() == pytest.approx(made["length"], abs=1e-9)
    assert made["outline"][:, 1].max() == pytest.approx(H, abs=1e-9)


def test_every_tab_stands_in_the_flat_part_of_its_panel():
    made = strip()
    flat = polygon_box.wall_side(N, D, T) - polygon_box.bend_length(T)
    for k, (centre, width) in enumerate(tabs(made["outline"])):
        assert centre == pytest.approx(k * polygon_box.wall_side(N, D, T) + 0.5 * flat,
                                       abs=1e-9), "the tab is not in the middle of the panel"
        assert width == pytest.approx(min(0.5 * flat, polygon_box.TAB_MAX), abs=1e-9)
        assert width < flat, "the tab runs into a hinge"


def test_the_slits_stay_in_their_flex_zone_and_in_the_strip():
    made = strip()
    outline = made["outline"]
    assert [b - a for a, b in made["flex"]] == pytest.approx([polygon_box.bend_length(T)] * N)
    for q in made["slits"]:
        assert len(q) == 2, "a slit is a straight line"
        x = float(q[:, 0].mean())
        assert any(a - 1e-9 <= x <= b + 1e-9 for a, b in made["flex"]), \
            "a slit lies outside every flex zone"
        for pt in q:
            assert inside(outline, pt), f"the slit at {pt} is outside the strip"
            assert 0.0 <= float(pt[1]) <= H, "a slit runs out of the height of the wall"
    for x0, x1 in made["flex"]:
        in_zone = [q for q in made["slits"] if x0 - 1e-9 <= float(q[:, 0].mean()) <= x1 + 1e-9]
        assert in_zone, f"the flex zone at {x0:g} mm has no slits"


def test_the_glue_overlap_carries_no_slits():
    made = strip()
    end = made["length"] - polygon_box.GLUE_OVERLAP
    for q in made["slits"]:
        assert float(q[:, 0].max()) <= end + 1e-9, "a slit lies in the glue overlap"


# ------------------------------------------------------------------ the bottom plate

def test_the_bottom_plate_is_a_convex_N_gon_with_a_rim():
    loops = polygon_box.bottom(N, D, T, tab_w=20.0)
    assert len(loops) == N + 1, "the plate and its slots"
    outer = np.asarray(loops[0], dtype=float)
    assert len(outer) == N, "the plate has as many corners as the box has sides"
    radius = 0.5 * D + (T + polygon_box.RIM) / math.cos(math.pi / N)
    assert np.hypot(outer[:, 0], outer[:, 1]) == pytest.approx([radius] * N, abs=1e-9)
    nxt = np.roll(outer, -1, axis=0)
    turn = (nxt[:, 0] - outer[:, 0]) * (np.roll(nxt, -1, axis=0)[:, 1] - nxt[:, 1]) \
        - (nxt[:, 1] - outer[:, 1]) * (np.roll(nxt, -1, axis=0)[:, 0] - nxt[:, 0])
    assert np.all(turn > 0.0), "the plate is not convex"
    assert polygon_area(outer) > 0.0


def test_every_slot_of_the_bottom_is_inside_the_plate_and_on_a_side():
    loops = polygon_box.bottom(N, D, T, tab_w=20.0)
    outer = np.asarray(loops[0], dtype=float)
    side = polygon_box.wall_side(N, D, T)
    flat = side - polygon_box.bend_length(T)
    for k, slot in enumerate(loops[1:]):
        pts = np.asarray(slot, dtype=float)
        assert len(pts) == 4
        for pt in pts:
            assert inside(outer, pt), f"the slot of side {k} lies outside the plate"
        # the slot stands on the neutral line of the walls, under the middle of the flat
        # part of the panel that leads to its corner
        want = on_neutral(N, D, T, k * side + 0.5 * flat)
        assert np.hypot(*(pts.mean(axis=0) - want)) < 1e-6, "the slot is not on its side"
        assert float(np.hypot(*(pts[1] - pts[0]))) == pytest.approx(
            20.0 + polygon_box.TAB_CLEARANCE, abs=1e-9), "the slot is not as long as a tab"
        assert float(np.hypot(*(pts[2] - pts[1]))) == pytest.approx(
            T + polygon_box.TAB_CLEARANCE, abs=1e-9), "the slot is not as wide as the sheet"


def test_the_tabs_drop_into_the_slots():
    made = strip()
    slots = np.asarray(polygon_box.bottom(N, D, T, tab_w=made["tab_w"])[1:], dtype=float)
    run = N * polygon_box.wall_side(N, D, T)
    for k, (centre, width) in enumerate(tabs(made["outline"])):
        point = on_neutral(N, D, T, centre % run)
        want = slots[k].mean(axis=0)
        assert np.hypot(*(point - want)) < 0.5, f"the tab of panel {k} is not over its slot"
        slot = np.asarray(slots[k], dtype=float)
        length = float(np.hypot(*(slot[1] - slot[0])))
        assert width < length, "the tab is not narrower than its slot"
        assert length - width == pytest.approx(polygon_box.TAB_CLEARANCE, abs=1e-9)


# ------------------------------------------------------------------ the lid

def test_the_lid_has_the_outline_of_the_bottom_and_a_lip_that_fits_inside():
    lid_loops, lip_loops = polygon_box.lid(N, D, T)
    outer = np.asarray(lid_loops[0], dtype=float)
    assert len(lid_loops) == 1 and len(lip_loops) == 1
    assert outer == pytest.approx(np.asarray(polygon_box.bottom(N, D, T, tab_w=20.0)[0],
                                             dtype=float))
    lip = np.asarray(lip_loops[0], dtype=float)
    inner = polygon_box.polygon_points(N, 0.5 * D)
    apothem = 0.5 * D * math.cos(math.pi / N)
    radius = 0.5 * D - polygon_box.LIP_CLEARANCE / math.cos(math.pi / N)
    assert np.hypot(lip[:, 0], lip[:, 1]) == pytest.approx([radius] * N, abs=1e-9)
    assert float(np.hypot(*lip[0])) * math.cos(math.pi / N) == pytest.approx(
        apothem - polygon_box.LIP_CLEARANCE, abs=1e-9), "the lip is not that much smaller"
    for pt in lip:
        assert inside(inner, pt), "the lip does not fit inside the walls"


def test_the_lid_can_come_without_its_lip():
    lid_loops, lip_loops = polygon_box.lid(N, D, T, lip=False)
    assert len(lid_loops) == 1 and lip_loops == []


# ------------------------------------------------------------------ the whole box

def test_the_parts_are_laid_out_side_by_side_and_do_not_overlap():
    made = polygon_box.polygon_box(N, D, H, T)
    assert made["strip_length"] == pytest.approx(strip()["length"], abs=1e-9)
    # the strip, the bottom plate with its slots, the lid and the lip, in that order
    spans, at = [], 0
    for part in (1, N + 1, 1, 1):
        loops = made["cut"][at:at + part]
        pts = np.vstack([np.asarray(q, dtype=float) for q in loops])
        spans.append((float(pts[:, 0].min()), float(pts[:, 0].max())))
        at += part
    assert at == len(made["cut"])
    assert spans[0][0] == pytest.approx(0.0, abs=1e-9), "the layout does not start at the origin"
    for (a0, a1), (b0, _) in zip(spans, spans[1:]):
        assert b0 >= a1, "two parts lie on top of each other"
    assert len(made["slits"]) == len(strip()["slits"])
    w, h = made["size"]
    pts = np.vstack([np.asarray(q, dtype=float) for q in made["cut"]])
    assert w == pytest.approx(float(pts[:, 0].max()), abs=1e-9)
    assert h == pytest.approx(float(pts[:, 1].max()), abs=1e-9)


def test_a_box_without_a_lid_has_three_parts_fewer():
    made = polygon_box.polygon_box(N, D, H, T, lid=False)
    assert len(made["cut"]) == 1 + (N + 1) + 1


def test_a_thin_sheet_and_a_few_sides_still_bend():
    for sides, thick in ((5, 1.0), (12, 2.0), (8, 3.0)):
        made = polygon_box.strip(sides, 200.0, 40.0, thick)
        assert len(made["flex"]) == sides
        assert made["slits"], f"the box of {sides} sides does not bend"


def test_a_short_wall_still_gets_a_hinge():
    """A wall of the least height: the slits are shorter than the wall, so the hinge still
    has bridges of material between them."""
    made = polygon_box.strip(N, D, 10.0, T)
    assert made["slits"], "the short wall has no slits at all"
    for q in made["slits"]:
        assert 0.0 <= float(q[:, 1].min()) and float(q[:, 1].max()) <= 10.0
        assert float(q[:, 1].max()) - float(q[:, 1].min()) > 0.0
    for x0, x1 in made["flex"]:
        assert [q for q in made["slits"] if x0 <= float(q[:, 0].mean()) <= x1]


def test_a_big_box_and_a_thick_sheet_stay_within_the_sheet():
    made = polygon_box.polygon_box(12, 1000.0, 500.0, 10.0)
    assert made["slits"]
    assert made["strip_length"] > 2000.0
    w, h = made["size"]
    assert w > h > 0.0


# ------------------------------------------------------------------ what is refused

@pytest.mark.parametrize("kw", [dict(N=4), dict(N=13), dict(D=20.0), dict(H=5.0),
                                dict(t=0.5), dict(t=11.0), dict(N=12, D=30.0, t=6.0)])
def test_what_the_box_cannot_do_is_a_clear_error(kw):
    args = dict(N=N, D=D, H=H, t=T)
    args.update(kw)
    with pytest.raises(ValueError) as err:
        polygon_box.polygon_box(**args)
    assert str(err.value), "the error says nothing"
    with pytest.raises(ValueError):
        polygon_box.strip(**args)


# ------------------------------------------------------------------ in the window

@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()
    w.resize(900, 600)
    w.settings.polybox_sides = 6
    w.settings.polybox_diameter = 120.0
    w.settings.polybox_height = 60.0
    w.settings.polybox_thick = 3.0
    w.settings.polybox_lid = True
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


def long_strip(sides, length):
    """The line under the fields of the dialog: how long the strip is, as it says it."""
    loc = QLocale()
    return "{} sides, strip {} mm long".format(sides, loc.toString(length, "f", 1))


def accept_with(**kw):
    """Patch `exec` so the dialog is filled with `kw` and accepted."""
    def fill(dlg):
        for key, value in kw.items():
            widget = getattr(dlg, key)
            if hasattr(widget, "setChecked"):
                widget.setChecked(bool(value))
            elif isinstance(widget, QSpinBox):
                widget.setValue(int(value))
            else:
                widget.setValue(float(value))
        return QDialog.Accepted
    return fill


def test_the_dialog_says_how_long_the_strip_is(win):
    dlg = PolygonBoxDialog(win)
    made = polygon_box.polygon_box(6, 120.0, 60.0, 3.0)
    assert dlg.note.text() == long_strip(6, made["strip_length"])
    assert dlg.hinge_note.text() == "The corners bend on a living hinge: plywood of 3 mm or " \
                                    "thinner bends best."
    assert dlg.buttons.button(QDialogButtonBox.Ok).isEnabled()
    dlg.diameter.setValue(200.0)
    assert dlg.note.text() == long_strip(6, polygon_box.polygon_box(6, 200.0, 60.0, 3.0)
                                         ["strip_length"])
    dlg.sides.setValue(12)
    dlg.thick.setValue(6.0)
    dlg.diameter.setValue(30.0)
    assert dlg.note.text() == "The sides are too short for a bend: make the box bigger or use " \
                              "fewer sides."
    assert not dlg.buttons.button(QDialogButtonBox.Ok).isEnabled()
    dlg.reject()


def test_the_preview_draws_the_parts(win):
    dlg = PolygonBoxDialog(win)
    dlg.show()
    QCoreApplication.processEvents()
    img = dlg.preview.grab().toImage().convertToFormat(QImage.Format_ARGB32)
    a = np.frombuffer(img.bits(), dtype=np.uint8).reshape(img.height(), img.width(), 4)
    rgb = a[:, :, [2, 1, 0]].astype(int)            # ARGB32 in memory is blue first
    red = (rgb[:, :, 0] > rgb[:, :, 1] + 25) & (rgb[:, :, 0] > rgb[:, :, 2] + 25)
    blue = (rgb[:, :, 2] > rgb[:, :, 0] + 25) & (rgb[:, :, 2] > rgb[:, :, 1] + 25)
    assert int(red.sum()) > 500, "the cut lines are not drawn"
    assert int(blue.sum()) > 150, "the slits of the hinges are not drawn"
    dlg.reject()


def test_the_command_puts_the_parts_of_the_box_on_the_cut_layer(win, monkeypatch):
    sheet = win.doc.sheet
    before = list(sheet.paths)
    steps = len(win.doc.undo_stack)
    monkeypatch.setattr(app_module.QDialog, "exec",
                        accept_with(sides=8, diameter=120.0, height=60.0, thick=3.0))
    added = win.polygon_box_dialog()
    made = polygon_box.polygon_box(8, 120.0, 60.0, 3.0)
    assert added and len(added) == len(made["cut"]) + len(made["slits"])
    assert len(win.doc.undo_stack) == steps + 1, "the box is not one undo step"
    cut = sheet.default_layer("cut")
    assert all(p.layer == cut for p in added), "the slits are cuts too"
    assert all(p.closed for p in added[:len(made["cut"])])
    assert not any(p.closed for p in added[len(made["cut"]):])
    assert all(len(p.pts) == 2 for p in added[len(made["cut"]):]), "a slit is a straight line"
    assert all(p in win.sheet_view.selected_paths() for p in added), "nothing is selected"
    assert "8 sides, strip" in win.hint.text()
    win.doc.undo()
    assert win.doc.sheet.paths == before, "one undo step does not undo all"


def test_the_settings_come_back_on_the_next_dialog(win, monkeypatch):
    monkeypatch.setattr(app_module.QDialog, "exec",
                        accept_with(sides=9, diameter=180.0, height=90.0, thick=2.0,
                                    lid=False))
    win.polygon_box_dialog()
    s = app_module.Settings()
    assert s.polybox_sides == 9
    assert s.polybox_diameter == pytest.approx(180.0)
    assert s.polybox_height == pytest.approx(90.0)
    assert s.polybox_thick == pytest.approx(2.0)
    assert s.polybox_lid is False

    seen = {}

    def look(dlg):
        seen["sides"] = dlg.sides.value()
        seen["diameter"] = dlg.diameter.value()
        seen["lid"] = dlg.lid.isChecked()
        return QDialog.Rejected

    monkeypatch.setattr(app_module.QDialog, "exec", look)
    assert win.polygon_box_dialog() is None
    assert seen == {"sides": 9, "diameter": 180.0, "lid": False}, seen


def test_the_polygon_box_follows_the_spirograph_in_the_laser_menu(win):
    labels = menu_labels(win, "Laser and Mill")
    assert labels.index("Polygon Box") == labels.index("Spirograph Pattern") + 1


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))