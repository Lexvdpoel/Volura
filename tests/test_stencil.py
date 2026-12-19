"""Stencils for the laser: the letters cut out, the islands of plate held by bridges.

`stencil.stencil` turns closed loops into the loops to cut: the region of the letters with
the even-odd rule, less the bridges that hold every island - the middle of an O, A, B, D,
P, R, 0, 4, 6, 8 or 9 - to the plate around it, so the plate comes off the machine in one
piece. `stencil_plan` does the same and reports the islands: how many got bridges, which
ones are too small and fall out, and whether the plate really is one piece.

In the window (Qt offscreen) the selected closed shapes are replaced by the cut loops of
their stencil in one undo step, on their own layer with their own source number; the dialog
starts at the values of the settings and remembers the new ones.

Run with:  python -m pytest tests/test_stencil.py
"""
import math
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import manifold3d as mf  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtWidgets import (QApplication, QDialog, QDoubleSpinBox,  # noqa: E402
                               QSpinBox)

import volura.app as app_module  # noqa: E402
from volura import fonts, stencil  # noqa: E402
from volura.sheet_dialogs import StencilDialog  # noqa: E402
from volura.vector2d import next_src  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])


def circle(r, segments=96, at=(0.0, 0.0)):
    """A circle as a closed loop of points, Y up."""
    a = np.arange(segments) * (2.0 * math.pi / segments)
    return np.column_stack([np.cos(a) * r + at[0], np.sin(a) * r + at[1]])


def square(lo, hi):
    """A square from `lo` to `hi` as a closed loop."""
    return np.array([[lo, lo], [hi, lo], [hi, hi], [lo, hi]], dtype=float)


#: an O: two circles, the plate between them is what the laser cuts away
O = [circle(10.0), circle(6.0)]


def cut_of(loops):
    """The region the loops cut: the even-odd region of them."""
    return mf.CrossSection([np.ascontiguousarray(np.asarray(q, dtype=float)) for q in loops],
                           mf.FillRule.EvenOdd)


def plate_of(loops, margin=20.0):
    """The pieces of plate: a rectangle around the loops with the cut taken out of it."""
    pts = np.vstack([np.asarray(q, dtype=float) for q in loops])
    lo, hi = pts.min(axis=0) - margin, pts.max(axis=0) + margin
    box = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])
    return (mf.CrossSection([np.ascontiguousarray(box)]) - cut_of(loops)).decompose()


def band(y, lo, hi):
    """A thin horizontal strip, for measuring what the plate and the cut do at one height."""
    return np.array([[lo, y - 0.05], [hi, y - 0.05], [hi, y + 0.05], [lo, y + 0.05]])


def gaps_in(cs, y, lo, hi):
    """The widths of the gaps a bridge leaves in `cs` on the horizontal line at `y`."""
    strip = mf.CrossSection([np.ascontiguousarray(band(y, lo, hi))])
    pieces = mf.CrossSection.batch_boolean([cs, strip], mf.OpType.Intersect).decompose()
    spans = sorted((p.bounds()[0], p.bounds()[2]) for p in pieces)
    return [b[0] - a[1] for a, b in zip(spans, spans[1:])]


# ------------------------------------------------------------------ the core

def test_the_plate_of_an_O_is_one_piece():
    loops = stencil.stencil(O, 1.5, 2, 90.0)
    assert len(plate_of(loops)) == 1, "the middle of the O hangs on its bridges"
    assert stencil.stencil_plan(O, 1.5, 2, 90.0, 1.0).bridged == 1


def test_the_O_is_cut_into_a_left_and_a_right_half():
    loops = stencil.stencil(O, 1.5, 2, 90.0)
    # two vertical bridges cross the ring at the top and at the bottom, so the ring falls
    # apart in a left half, a right half and a small piece above and below them
    assert len(loops) == 4
    left = [q for q in loops if np.asarray(q)[:, 0].max() < 0.0]
    right = [q for q in loops if np.asarray(q)[:, 0].min() > 0.0]
    assert len(left) == 1 and len(right) == 1, "the two halves of the O"
    assert len(stencil.stencil(O, 1.5, 1, 90.0)) == 2, "one bridge: just the two halves"


def test_every_bridge_is_as_wide_as_asked():
    cut = cut_of(stencil.stencil(O, 1.5, 2, 90.0))
    for y in (8.0, -8.0):                        # the top and the bottom of the ring
        assert gaps_in(cut, y, -6.0, 6.0) == pytest.approx([1.5, 1.5], abs=1e-6)
    cut = cut_of(stencil.stencil(O, 3.0, 1, 90.0))
    assert gaps_in(cut, 8.0, -6.0, 6.0) == pytest.approx([3.0], abs=1e-6)


def test_the_text_AB80_holds_six_islands():
    loops = fonts.text_loops("AB80", None, 20.0, False)
    assert loops, "the text tool needs a font"
    report = stencil.stencil_plan(loops, 1.5, 2, 90.0, 1.0)
    assert report.bridged == 6, "A 1, B 2, 8 2 and 0 1"
    assert not report.too_small
    assert len(plate_of(report.loops)) == 1, "the whole line of text is one piece of plate"


def test_a_hole_in_a_hole_is_held_at_every_depth():
    deep = [square(0.0, 40.0), square(10.0, 30.0), square(16.0, 24.0)]
    for count, angle in ((1, 90.0), (2, 90.0), (3, 0.0), (2, 45.0)):
        loops = stencil.stencil(deep, 1.5, count, angle)
        assert len(plate_of(loops)) == 1, f"count {count} at {angle} degrees"
        assert stencil.stencil_plan(deep, 1.5, count, angle, 1.0).bridged == 1


def test_a_tiny_island_is_left_to_fall_out():
    tiny = [square(0.0, 40.0), circle(0.4, at=(20.0, 20.0))]      # a hole of 0.5 mm²
    report = stencil.stencil_plan(tiny, 1.5, 2, 90.0, 1.0)
    assert report.bridged == 0 and len(report.too_small) == 1
    assert len(plate_of(report.loops)) == 2, "the sheet and the island that fell out"
    assert stencil.stencil_plan(tiny, 1.5, 2, 90.0, 0.0).bridged == 1


def test_one_three_bridges_and_any_angle_still_hold_the_plate():
    for count in (1, 3):
        for angle in (0.0, 45.0, 90.0, 180.0):
            loops = stencil.stencil(O, 1.5, count, angle)
            assert len(plate_of(loops)) == 1, f"{count} bridges at {angle} degrees"


def test_a_shape_without_holes_is_left_alone():
    loops = stencil.stencil([square(0.0, 40.0)], 1.5, 2, 90.0)
    assert len(loops) == 1 and stencil.stencil_plan([square(0.0, 40.0)]).bridged == 0


def test_a_loop_without_an_area_is_left_out():
    """Three points on one line bound nothing: the stencil of the shape around it stands."""
    flat = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]])
    loops = [square(0.0, 40.0), circle(6.0, at=(20.0, 20.0)), flat]
    report = stencil.stencil_plan(loops, 1.5, 2, 90.0, 1.0)
    assert report.bridged == 1 and report.connected
    assert len(plate_of(report.loops)) == 1


def test_nothing_at_all_gives_nothing():
    assert stencil.stencil([]) == []
    report = stencil.stencil_plan([])
    assert report.loops == [] and report.connected


def test_a_bridge_that_wins_nothing_is_an_error():
    with pytest.raises(ValueError):
        stencil.stencil_plan(O, 0.0, 2, 90.0)
    with pytest.raises(ValueError):
        stencil.stencil_plan(O, -1.0, 2, 90.0)
    with pytest.raises(ValueError):
        stencil.stencil_plan(O, 1.5, 0, 90.0)
    with pytest.raises(ValueError):
        stencil.stencil_plan(O, 1.5, 2, 90.0, -1.0)


def test_an_island_that_no_bridge_reaches_is_reported(monkeypatch):
    """A bridge that misses the plate around an island: the stencil says so, with a count."""
    monkeypatch.setattr(stencil, "_bridge", lambda *a, **kw: [])
    with pytest.raises(ValueError) as excinfo:
        stencil.stencil_plan(O, 1.5, 2, 90.0, 1.0)
    assert "1 island could not be joined to the plate with bridges." in str(excinfo.value)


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


def settings(win, bridge=1.5, count=2, angle=90.0, smallest=1.0):
    win.settings.stencil_bridge, win.settings.stencil_count = bridge, count
    win.settings.stencil_angle, win.settings.stencil_min_island = angle, smallest


def shape(win, pts, src=None, op="cut"):
    """A closed path on a layer of the worksheet by operation; selected."""
    sheet = win.doc.sheet
    layer = sheet.default_layer(op) or sheet.free_layer_name(op)
    p = sheet.add_path(pts, closed=True, layer=layer, src=next_src(sheet.paths)
                       if src is None else src)
    win.set_mode("2d")
    win.sheet_view.add_to_selection([p])
    return p


def letter(win, loops):
    """A shape made of loops: one source element, as the text tool puts it on the sheet."""
    src = next_src(win.doc.sheet.paths)
    return [shape(win, q, src=src) for q in loops]


def test_make_stencil_is_one_undo_step_and_keeps_layer_and_src(win, monkeypatch):
    accept_dialog(monkeypatch)
    settings(win)
    outer, hole = letter(win, [square(0.0, 40.0), square(10.0, 30.0)])
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    made = win.stencil_dialog()
    assert len(win.doc.undo_stack) == steps + 1, "one undo step for all the cut loops"
    assert made and all(q.closed for q in made)
    assert all(q.layer == outer.layer and int(q.src) == int(outer.src) for q in made), \
        "the same layer and source, so the stencil still nests as the shape it came from"
    assert len(plate_of([q.pts for q in made])) == 1
    win.doc.undo()
    assert win.doc.sheet.paths == before, "undo puts the shapes back as they were"


def test_the_stencil_keeps_the_selection(win, monkeypatch):
    accept_dialog(monkeypatch)
    settings(win)
    letter(win, [square(0.0, 40.0), square(10.0, 30.0)])
    made = win.stencil_dialog()
    assert made and win.sheet_view.selected_paths() == made


def test_the_dialog_starts_at_the_last_values_and_remembers_the_new_ones(win, monkeypatch):
    settings(win, bridge=2.5, count=3, angle=45.0, smallest=4.0)
    letter(win, [square(0.0, 40.0), square(10.0, 30.0)])
    seen = {}

    def fill(dlg):
        seen["start"] = (round(dlg.bridge.value(), 2), dlg.count.value(),
                         round(dlg.angle.value(), 1), round(dlg.small.value(), 2))
        dlg.bridge.setValue(1.5)
        dlg.count.setValue(2)
        dlg.angle.setValue(90.0)
        dlg.small.setValue(1.0)
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.stencil_dialog()
    assert seen["start"] == (2.5, 3, 45.0, 4.0)
    assert win.settings.stencil_bridge == pytest.approx(1.5)
    assert win.settings.stencil_count == 2
    assert win.settings.stencil_angle == pytest.approx(90.0)
    assert win.settings.stencil_min_island == pytest.approx(1.0)


def test_the_dialog_says_what_the_selection_holds(win):
    letter(win, fonts.text_loops("AB80", None, 20.0, False))
    dlg = StencilDialog(win, win.sheet_view.selected_paths())
    assert dlg.report.text() == "6 islands get bridges, 0 too small for a bridge."
    win.sheet_view.set_selection([])
    letter(win, [square(0.0, 40.0), circle(0.4, at=(20.0, 20.0))])
    dlg = StencilDialog(win, win.sheet_view.selected_paths())
    assert dlg.report.text() == "0 islands get bridges, 1 too small for a bridge."


def test_a_shape_without_holes_changes_nothing(win, monkeypatch):
    accept_dialog(monkeypatch)
    settings(win)
    shape(win, square(0.0, 40.0))
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    assert win.stencil_dialog() is None
    assert len(win.doc.undo_stack) == steps, "nothing to hold, so no undo step"
    assert win.doc.sheet.paths == before
    assert win.hint.text() == "These shapes have no holes: nothing to hold."


def test_nothing_selected_is_no_undo_step(win, monkeypatch):
    def no_dialog(dlg):
        raise AssertionError("nothing selected: the dialog should not open")

    monkeypatch.setattr(app_module.QDialog, "exec", no_dialog)
    win.set_mode("2d")
    win.sheet_view.clear_selection()
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    assert win.stencil_dialog() is None
    assert len(win.doc.undo_stack) == steps
    assert win.doc.sheet.paths == before
    assert win.hint.text() == "Select the closed shapes to make a stencil of first."


def test_the_command_is_out_of_reach_without_closed_shapes(win):
    win.set_mode("2d")
    win.sheet_view.clear_selection()
    assert not win.a_stencil.isEnabled()
    shape(win, square(0.0, 40.0))
    assert win.a_stencil.isEnabled()
    open_line = win.doc.sheet.add_path([[0.0, 50.0], [20.0, 50.0]], closed=False)
    win.sheet_view.set_selection([open_line])
    assert not win.a_stencil.isEnabled()


def test_two_shapes_of_their_own_are_stencilled_apart(win, monkeypatch):
    accept_dialog(monkeypatch)
    settings(win)
    first = letter(win, [square(0.0, 30.0), square(8.0, 22.0)])
    second = letter(win, [square(40.0, 70.0), square(48.0, 62.0)])
    made = win.stencil_dialog()
    assert made is not None
    assert len({int(q.src) for q in made}) == 2, "each source element on its own"
    for group, (lo, hi) in ((first, (0.0, 30.0)), (second, (40.0, 70.0))):
        own = [q for q in made if int(q.src) == int(group[0].src)]
        assert own, "the shape is still on the sheet"
        pts = np.vstack([q.pts for q in own])
        assert pts.min() >= lo - 1e-6 and pts.max() <= hi + 1e-6, "each in its own place"