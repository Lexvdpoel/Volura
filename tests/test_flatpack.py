"""Flat-pack joints: a shelf into a side, a leg into a top, on the worksheet.

`volura/flatpack.py` is the core without Qt: `tab_layout` says where the tabs sit along an
edge, `joint` turns the outline of one panel and the line on the other into the tabbed
panel, the slots, the wedge holes and the wedges. Here the tabs are checked for their
symmetry and their margins, the panel for the area its tabs add, the slots for the fit
around a tab, the kerf for the way it widens the tabs and narrows the slots, the mill for
the dogbones in the roots of the tabs and in the corners of the slots, and the wedge for
the tenon that sticks out and the wedge that locks it.

In the window (Qt offscreen) the command needs exactly one closed shape and one two-point
line, replaces both in one undo step on their own layers and undoes again, and remembers
the numbers in the Settings.

Run with:  python -m pytest tests/test_flatpack.py
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtWidgets import (QApplication, QComboBox, QDialog, QDoubleSpinBox,  # noqa: E402
                               QSpinBox)

import volura.app as app_module  # noqa: E402
from volura import flatpack  # noqa: E402
from volura.sheettools import circle_loop  # noqa: E402
from volura.vector2d import next_src, polygon_area  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

SHELF = np.array([[0.0, 0.0], [300.0, 0.0], [300.0, 200.0], [0.0, 200.0]])
LINE = np.array([[0.0, 100.0], [300.0, 100.0]])
T = 6.0                       # the thickness of the sheet
FIT = 0.1                     # the clearance between tab and slot
TOOL_D = 6.0                  # the cutter of the mill


def bbox(loop):
    """(xmin, ymin, xmax, ymax) of a loop."""
    q = np.asarray(loop, dtype=float)
    return float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max())


def has_point(loop, p, tol=1e-6):
    """True when the loop runs through the point `p`."""
    return bool(np.all(np.abs(np.asarray(loop, float) - np.asarray(p, float)) <= tol,
                       axis=1).any())


def joint(kind="tab", fit=FIT, kerf=0.0, tool_d=0.0, **kw):
    """The joint of the shelf on the line, with the numbers of the test."""
    return flatpack.joint(SHELF, flatpack.pick_edge(SHELF, "bottom"), LINE, T, kind=kind,
                          fit=fit, kerf=kerf, tool_d=tool_d, **kw)


# ------------------------------------------------------------------ the layout of the tabs

def test_the_tabs_are_even_and_symmetric_about_the_middle():
    spans = flatpack.tab_layout(300.0, T)
    tab_w = 3.0 * T
    assert len(spans) == 6, "one tab every three tab widths"
    for a, b in spans:
        assert b - a == pytest.approx(tab_w)
        assert a >= tab_w and 300.0 - b >= tab_w, "a margin of one tab at both ends"
    ends = {(round(a, 6), round(b, 6)) for a, b in spans}
    for a, b in spans:
        assert (round(300.0 - b, 6), round(300.0 - a, 6)) in ends, "symmetric about 150"
    gaps = [spans[i + 1][0] - spans[i][1] for i in range(len(spans) - 1)]
    for gap in gaps:
        assert 1.5 * tab_w <= gap <= 2.5 * tab_w, "the gaps are about twice a tab"


def test_a_count_of_zero_or_one_still_gives_tabs():
    assert len(flatpack.tab_layout(300.0, T, count=1)) == 1
    assert flatpack.tab_layout(300.0, T, count=3)[1][0] - \
        flatpack.tab_layout(300.0, T, count=3)[0][1] > 3.0 * T


def test_a_short_edge_gets_its_tab_with_smaller_margins():
    """A shelf of 100 mm deep in 12 mm plywood: a tab of 36 mm, margins of 32 mm each."""
    assert flatpack.tab_layout(100.0, 12.0) == [(32.0, 68.0)]
    assert flatpack.tab_layout(60.0, 12.0) == [(12.0, 48.0)]     # margins of t, no less
    # wide margins come back as soon as the edge has room for them
    assert flatpack.tab_layout(300.0, T)[0][0] >= 3.0 * T - 1e-9


def test_an_edge_too_short_for_a_tab_is_refused():
    with pytest.raises(ValueError):
        flatpack.tab_layout(29.0, T)          # a tab of 18 mm and two margins of 6
    with pytest.raises(ValueError):
        flatpack.tab_layout(300.0, 0.0)


# ------------------------------------------------------------------ the joint of two panels

def test_the_panel_grows_by_the_area_of_its_tabs():
    plan = joint()
    assert len(plan["tabs"]) == 6
    assert polygon_area(plan["panel"]) == pytest.approx(300.0 * 200.0 + 6 * 18.0 * T)


def test_every_slot_is_a_tab_plus_the_fit():
    plan = joint()
    assert len(plan["slots"]) == 6
    for slot in plan["slots"]:
        x0, y0, x1, y1 = bbox(slot)
        assert x1 - x0 == pytest.approx(18.0 + FIT)
        assert y1 - y0 == pytest.approx(T + FIT)


def test_every_tab_lies_centred_in_its_slot():
    """The tabs of the panel and the slots of the other panel are measured from the middle
    of the edge and of the line, and the slot is the fit larger all round the tab."""
    plan = joint()
    line_mid = 0.5 * (LINE[0][0] + LINE[1][0])
    edge_mid = 150.0
    for a, b in plan["tabs"]:
        along = 0.5 * (a + b) - edge_mid            # where the tab sits on the edge
        near = min(plan["slots"], key=lambda s: abs(0.5 * (bbox(s)[0] + bbox(s)[2])
                                                    - line_mid - along))
        x0, y0, x1, y1 = bbox(near)
        assert 0.5 * (x0 + x1) - line_mid == pytest.approx(along, abs=1e-9)
        assert 0.5 * (x1 - x0) - 0.5 * (b - a) == pytest.approx(0.5 * FIT)
        assert 0.5 * (y1 - y0) - 0.5 * T == pytest.approx(0.5 * FIT)


def test_the_kerf_widens_the_tabs_and_narrows_the_slots():
    plain, kerfed = joint(), joint(kerf=0.2)
    for a, b in plain["tabs"]:
        assert has_point(kerfed["panel"], (a - 0.1, -T)), "the tab is kerf/2 wider"
        assert has_point(kerfed["panel"], (b + 0.1, -T))
        assert not has_point(plain["panel"], (a - 0.1, -T))
    assert polygon_area(kerfed["panel"]) - polygon_area(plain["panel"]) == \
        pytest.approx(len(plain["tabs"]) * 0.2 * T)
    for one, two in zip(plain["slots"], kerfed["slots"]):
        x0, y0, x1, y1 = bbox(one)
        r0, r1, r2, r3 = bbox(two)
        assert (x1 - x0) - (r2 - r0) == pytest.approx(0.2)
        assert (y1 - y0) - (r3 - r1) == pytest.approx(0.2)


def test_a_mill_gets_dogbones_in_the_roots_and_in_the_slots():
    plain, milled = joint(), joint(tool_d=TOOL_D)
    r = 0.5 * TOOL_D
    assert len(milled["panel"]) > len(plain["panel"]), "the roots are cut round"
    for a, b in plain["tabs"]:
        assert has_point(milled["panel"], (a, 0.0)), "the loop runs through the corner"
        assert has_point(milled["panel"], (b, 0.0))
    bite = polygon_area(plain["panel"]) - polygon_area(milled["panel"])
    assert 0.0 < bite < 2 * len(plain["tabs"]) * 3.14159 * r * r, "the relief bites in"
    for one, two in zip(plain["slots"], milled["slots"]):
        assert polygon_area(two) > polygon_area(one), "the corner of the slot is cleared"
        x0, y0 = bbox(one)[0:2]
        assert has_point(two, (x0, y0)), "and it runs through the corner of the slot"


def test_a_laser_layer_gets_no_dogbones():
    plan = joint(kerf=0.2)
    assert len(plan["panel"]) == len(joint()["panel"]), "no arcs on a laser layer"


def test_the_tabs_go_outward_on_every_side_and_both_ways_round():
    where = {"bottom": (0.0, -T, 300.0, 200.0), "top": (0.0, 0.0, 300.0, 200.0 + T),
             "left": (-T, 0.0, 300.0, 200.0), "right": (0.0, 0.0, 300.0 + T, 200.0)}
    for name, box in where.items():
        for outline in (SHELF, np.ascontiguousarray(SHELF[::-1])):
            plan = flatpack.joint(outline, flatpack.pick_edge(outline, name), LINE, T)
            assert bbox(plan["panel"]) == pytest.approx(box), name
            assert len(plan["slots"]) == len(plan["tabs"])


def test_the_fit_is_the_clearance_and_stays_within_its_range():
    for fit, grown in ((0.0, 0.0), (0.5, 0.5)):
        plan = joint(fit=fit)
        x0, y0, x1, y1 = bbox(plan["slots"][0])
        assert x1 - x0 == pytest.approx(18.0 + grown)
        assert y1 - y0 == pytest.approx(T + grown)
    assert bbox(joint(fit=2.0)["slots"][0]) == pytest.approx(bbox(joint(fit=0.5)["slots"][0]))


def test_a_thin_and_a_thick_sheet_both_work():
    for thick in (1.0, 3.0, 12.0):
        plan = flatpack.joint(SHELF, flatpack.pick_edge(SHELF, "bottom"), LINE, thick)
        assert polygon_area(plan["panel"]) == pytest.approx(
            300.0 * 200.0 + len(plan["tabs"]) * plan["tab_w"] * thick)
        if thick >= 3.0:                    # a tab of three times the thickness is wide
            wedge = flatpack.joint(SHELF, flatpack.pick_edge(SHELF, "bottom"), LINE, thick,
                                   kind="wedge")
            assert bbox(wedge["panel"])[1] == pytest.approx(
                -(thick + flatpack.wedge_dims(thick)["room"]))
        else:
            with pytest.raises(ValueError):
                flatpack.joint(SHELF, 0, LINE, thick, kind="wedge")
            flatpack.joint(SHELF, 0, LINE, thick, kind="wedge", tab_w=8.0)


# ------------------------------------------------------------------ the wedged through tenon

def test_a_wedged_tenon_sticks_out_and_comes_with_its_wedges():
    plan = joint(kind="wedge")
    room = flatpack.wedge_dims(T)["room"]
    assert room == 2.0 * T
    x0, y0, x1, y1 = bbox(plan["panel"])
    assert -y0 == pytest.approx(T + room), "the tab sticks out by the thickness plus the room"
    assert len(plan["holes"]) == len(plan["tabs"])
    assert len(plan["wedges"]) == len(plan["tabs"])


def test_the_wedge_hole_lies_in_the_tab_that_sticks_out():
    plan = joint(kind="wedge")
    dims = flatpack.wedge_dims(T)
    for (a, b), hole in zip(plan["tabs"], plan["holes"]):
        hx0, hy0, hx1, hy1 = bbox(hole)
        assert hx0 > a and hx1 < b, "the hole is inside the width of the tab"
        assert -hy0 >= T - 0.5 - 1e-9, "the hole starts half a millimetre inside the other " \
                                       "panel"
        assert -hy1 <= T + dims["room"], "and it ends before the end of the tab"
        assert hx1 - hx0 == pytest.approx(T + FIT)


def test_the_wedge_is_narrower_than_the_hole_and_wider_again():
    plan = joint(kind="wedge")
    dims = flatpack.wedge_dims(T)
    hole_w = T + FIT
    for wedge in plan["wedges"]:
        q = np.asarray(wedge, dtype=float)
        x0, y0, x1, y1 = bbox(wedge)
        left = abs(float(q[0][1] - q[3][1]))       # the two ends, across the wedge
        right = abs(float(q[1][1] - q[2][1]))
        assert x1 - x0 == pytest.approx(dims["length"])
        assert left == pytest.approx(dims["narrow"])
        assert right == pytest.approx(dims["wide"])
        assert left < hole_w, "the narrow end goes through the hole"
        assert right > hole_w, "the wide end jams in it"


def test_the_wedges_lie_in_a_row_below_the_panel():
    plan = joint(kind="wedge")
    x0, y0, x1, y1 = bbox(plan["panel"])
    for wedge in plan["wedges"]:
        wx0, wy0, wx1, wy1 = bbox(wedge)
        assert wy1 <= y0 - 5.0 + 1e-9, "below the panel, with a gap"
        assert wx0 >= x0 - 1e-9
    lefts = sorted(bbox(w)[0] for w in plan["wedges"])
    for a, b in zip(lefts, lefts[1:]):
        assert b - a >= (lefts[1] - lefts[0]) - 1e-9
        assert b - a - (bbox(plan["wedges"][0])[2] - lefts[0]) >= 5.0 - 1e-9


def test_a_tab_that_is_too_narrow_for_a_wedge_is_refused():
    with pytest.raises(ValueError):
        joint(kind="wedge", tab_w=8.0)


# ------------------------------------------------------------------ what is refused

def test_a_line_that_is_too_short_is_refused():
    with pytest.raises(ValueError):
        flatpack.joint(SHELF, flatpack.pick_edge(SHELF, "bottom"),
                       np.array([[0.0, 100.0], [40.0, 100.0]]), T)


def test_an_edge_that_is_not_straight_is_refused():
    kink = np.array([[0.0, 0.0], [100.0, 0.0], [200.0, 8.0], [200.0, 100.0], [0.0, 100.0]])
    runs = flatpack.edges_of(kink)
    bent = [k for k, run in enumerate(runs) if not flatpack.edge_is_straight(kink, run)]
    assert bent, "the side with the kink is not straight"
    with pytest.raises(ValueError):
        flatpack.joint(kink, bent[0], LINE, T)
    circle = circle_loop((0.0, 0.0), 100.0, segments=64)
    with pytest.raises(ValueError):
        flatpack.pick_edge(circle, "bottom")       # a circle has no straight side


def test_a_selection_that_is_no_panel_is_refused():
    with pytest.raises(ValueError):
        flatpack.joint(np.array([[0.0, 0.0], [10.0, 0.0]]), 0, LINE, T)
    with pytest.raises(ValueError):
        flatpack.joint(SHELF, 0, np.array([[0.0, 100.0]]), T)
    with pytest.raises(ValueError):
        flatpack.joint(SHELF, 0, LINE, 0.0)


# ------------------------------------------------------------------ in the window

@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()
    w.resize(900, 600)
    yield w
    w.doc.dirty = False
    w.close()


def accept_dialog(monkeypatch):
    monkeypatch.setattr(app_module.QDialog, "exec", lambda dlg: QDialog.Accepted)


def on_sheet(win, pts, op, closed, select=True):
    """A path on a layer of the worksheet by operation, and selected."""
    sheet = win.doc.sheet
    layer = sheet.default_layer(op) or sheet.free_layer_name(op)
    p = sheet.add_path(pts, closed=closed, layer=layer, src=next_src(sheet.paths))
    win.set_mode("2d")
    if select:
        win.sheet_view.add_to_selection([p])
    return p


def shelf(win, op="mill_outside", select=True):
    return on_sheet(win, SHELF, op, True, select)


def line(win, op="cut", select=True):
    return on_sheet(win, LINE, op, False, select)


def spin_box(dlg, low, high):
    """The double spin box of the dialog whose range is `low` to `high`."""
    for w in dlg.findChildren(QDoubleSpinBox):
        if abs(w.minimum() - low) < 1e-9 and abs(w.maximum() - high) < 1e-9:
            return w
    raise AssertionError(f"no spin box from {low} to {high}")


def combo_box(dlg, items):
    for w in dlg.findChildren(QComboBox):
        if w.count() == items:
            return w
    raise AssertionError(f"no combo box with {items} items")


def test_the_action_waits_for_one_panel_and_one_line(win):
    shelf(win)
    line(win)
    assert win.a_flatpack.isEnabled(), "one closed shape and one two-point line"
    win.sheet_view.clear_selection()
    win.sheet_view.add_to_selection([shelf(win, select=False)])
    assert not win.a_flatpack.isEnabled(), "a shape without a line"
    win.sheet_view.clear_selection()
    win.sheet_view.add_to_selection([line(win, select=False)])
    assert not win.a_flatpack.isEnabled(), "a line without a shape"
    win.sheet_view.clear_selection()
    win.sheet_view.add_to_selection([on_sheet(win, [[0.0, 250.0], [100.0, 250.0]], "cut", False),
                                     on_sheet(win, [[120.0, 250.0], [220.0, 250.0]], "cut",
                                              False, select=False)])
    assert not win.a_flatpack.isEnabled(), "two lines and no panel"


def test_the_joint_is_one_undo_step_and_keeps_the_layers(win, monkeypatch):
    accept_dialog(monkeypatch)
    win.doc.sheet.sheet_thickness = T
    a = shelf(win)
    b = line(win)
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    made = win.flatpack_dialog()
    assert made is not None and len(made) == 6 + 1, "the slots and the panel"
    assert len(win.doc.undo_stack) == steps + 1, "one undo step for the whole joint"
    assert a not in win.doc.sheet.paths and b not in win.doc.sheet.paths
    panel = [p for p in win.doc.sheet.paths if p.layer == a.layer and p.src == a.src]
    slots = [p for p in win.doc.sheet.paths if p.layer == b.layer]
    assert len(panel) == 1 and panel[0].closed
    assert len(slots) == 6 and all(p.closed and p.filled for p in slots)
    kerf, tool = win._flatpack_machine(a.layer)
    plan = flatpack.joint(SHELF, flatpack.pick_edge(SHELF, "bottom"), LINE, T,
                          kerf=kerf, tool_d=tool)
    assert polygon_area(panel[0].pts) == pytest.approx(polygon_area(plan["panel"]))
    win.doc.undo()
    assert win.doc.sheet.paths == before, "undo puts the two paths back"


def test_a_wedged_joint_also_brings_the_wedges(win, monkeypatch):
    accept_dialog(monkeypatch)
    win.doc.sheet.sheet_thickness = T
    win.settings.flatpack_kind = "wedge"
    a = shelf(win)
    line(win)
    before = list(win.doc.sheet.paths)
    made = win.flatpack_dialog()
    assert len(made) == 1 + 6 + 6 + 6, "the panel, the holes in it, the slots and the wedges"
    assert all(p.layer == a.layer for p in made[:7])
    holes = [p for p in made if abs(polygon_area(p.pts)) < 100.0]
    assert len(holes) == 6
    win.doc.undo()
    assert win.doc.sheet.paths == before


def test_a_line_that_is_too_short_says_so_and_changes_nothing(win, monkeypatch):
    accept_dialog(monkeypatch)
    win.doc.sheet.sheet_thickness = T
    shelf(win)
    b = line(win)
    b.pts = np.array([[0.0, 100.0], [40.0, 100.0]])
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    assert win.flatpack_dialog() is None
    assert len(win.doc.undo_stack) == steps, "nothing changed, so no undo step"
    assert win.doc.sheet.paths == before
    assert "too short" in win.hint.text()


def test_the_dialog_starts_at_the_last_values_and_remembers_the_new_ones(win, monkeypatch):
    win.settings.flatpack_kind = "wedge"
    win.settings.flatpack_edge = "top"
    win.settings.flatpack_t = 9.0
    win.settings.flatpack_tab_w = 27.0
    win.settings.flatpack_count = 3
    win.settings.flatpack_fit = 0.25
    shelf(win)
    line(win)
    seen = {}

    def fill(dlg):
        seen["start"] = dlg.options()
        spin_box(dlg, flatpack.FIT_MIN, flatpack.FIT_MAX).setValue(0.15)
        dlg.findChildren(QSpinBox)[0].setValue(2)
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.flatpack_dialog()
    assert seen["start"]["kind"] == "wedge"
    assert seen["start"]["edge"] == "top"
    assert seen["start"]["t"] == pytest.approx(9.0)
    assert seen["start"]["tab_w"] == pytest.approx(27.0)
    assert seen["start"]["count"] == 3
    assert seen["start"]["fit"] == pytest.approx(0.25)
    assert win.settings.flatpack_fit == pytest.approx(0.15)
    assert win.settings.flatpack_count == 2


def test_the_dialog_shows_what_the_machine_will_cut(win, monkeypatch):
    win.doc.sheet.sheet_thickness = T
    shelf(win, "mill_outside")
    line(win)
    seen = {}

    def look(dlg):
        seen["report"] = dlg.report.text()
        seen["kerf"], seen["tool_d"] = dlg.kerf, dlg.tool_d
        return QDialog.Rejected

    monkeypatch.setattr(app_module.QDialog, "exec", look)
    win.flatpack_dialog()
    assert seen["kerf"] == 0.0 and seen["tool_d"] == pytest.approx(3.175), "a mill layer"
    assert "dogbones" in seen["report"]