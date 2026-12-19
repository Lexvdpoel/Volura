"""Inlay work: a pocket and a plug that fit each other, from one closed shape.

`volura.inlay.inlay` makes both from one profile F = close_r(open_r(shape)): a pocket of a
round cutter removes open_r(shape) and an outside contour keeps close_r(shape), so the two
machines round the corners of a shape in another way and a pocket and a plug cut from the
same outline do not fit. F has every corner rounded with the radius of the cutter, which
both can make exactly; the tests check that with open_r(F) == F and close_r(F) == F, as the
area of the symmetric difference.

The plug is F a little smaller (the gap), mirrored in X because it is cut face down and
flipped into the pocket, and put to the right of the pocket. In the window (Qt offscreen)
the command replaces the selected shapes by the profile on the layer "Inlay pocket" and the
plug on the layer "Inlay plug" in one undo step, with the cutter and the depth of the dialog
on those layers.

Run with:  python -m pytest tests/test_inlay.py
"""
import math
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtWidgets import (QApplication, QDialog, QDoubleSpinBox)  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import inlay  # noqa: E402
from volura.vector2d import next_src  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

RECT = [[[0.0, 0.0], [30.0, 0.0], [30.0, 20.0], [0.0, 20.0]]]
L_SHAPE = [[[0.0, 0.0], [30.0, 0.0], [30.0, 10.0], [10.0, 10.0], [10.0, 30.0], [0.0, 30.0]]]


def star(points=5, outer=12.0, inner=5.0):
    """A five-pointed star with sharp points and sharp notches between them."""
    loop = []
    for i in range(2 * points):
        angle = math.pi / 2.0 + i * math.pi / points
        r = outer if i % 2 == 0 else inner
        loop.append([r * math.cos(angle), r * math.sin(angle)])
    return [loop]


# ------------------------------------------------------------------ helpers

def sym_diff(a, b) -> float:
    """The area in mm^2 that the two shapes do not have in common (0 when they are alike)."""
    cs_a, cs_b = inlay._section(a), inlay._section(b)
    return float((cs_a - cs_b).area() + (cs_b - cs_a).area())


def distance(points, loops) -> np.ndarray:
    """The smallest distance from every point to the outline of the loops."""
    edges, steps = [], []
    for loop in loops:
        q = np.asarray(loop, dtype=float)
        edges.append(q)
        steps.append(np.roll(q, -1, axis=0) - q)
    a, d = np.vstack(edges), np.vstack(steps)
    len2 = np.maximum(np.sum(d * d, axis=1), 1e-30)
    out = np.empty(len(points))
    for i, q in enumerate(np.asarray(points, dtype=float)):
        t = np.clip(np.sum((q[None, :] - a) * d, axis=1) / len2, 0.0, 1.0)
        out[i] = float(np.min(np.linalg.norm(a + t[:, None] * d - q[None, :], axis=1)))
    return out


def at_pocket(plug, pocket):
    """The plug flipped back into the pocket: mirrored once more and put on its place."""
    made = [np.asarray(q, dtype=float).copy() for q in plug]
    for q in made:
        q[:, 0] = -q[:, 0]
    box, mine = inlay.bbox(pocket), inlay.bbox(made)
    off = np.array([0.5 * (box[0] + box[2]) - 0.5 * (mine[0] + mine[2]),
                    0.5 * (box[1] + box[3]) - 0.5 * (mine[1] + mine[3])])
    return [q + off for q in made]


# ------------------------------------------------------------------ the geometry

def test_a_rectangle_gets_the_round_corners_of_the_cutter():
    made = inlay.inlay(RECT, 6.0)
    profile = made["profile"]
    assert len(profile) == 1
    pts = np.vstack(profile)
    box = inlay.bbox(profile)
    assert box == pytest.approx((0.0, 0.0, 30.0, 20.0), abs=0.01), "the sides stay where they are"
    # every corner is an arc of the cutter radius around a centre 3 mm in from the corner
    for corner, centre in ((((0.0, 3.0), (3.0, 3.0))), (((30.0, 3.0), (27.0, 3.0))),
                           (((30.0, 17.0), (27.0, 17.0))), (((0.0, 17.0), (3.0, 17.0)))):
        near = pts[(np.abs(pts[:, 0] - corner[0]) <= 3.0 + 1e-6)
                   & (np.abs(pts[:, 1] - corner[1]) <= 3.0 + 1e-6)]
        assert len(near) >= 4, "a corner is an arc, not a point"
        d = np.hypot(near[:, 0] - centre[0], near[:, 1] - centre[1])
        assert np.all(np.abs(d - 3.0) < 0.01), "the arc has the radius of the cutter"
    # and the sharp corner itself is gone: the closest point of the profile lies on the arc
    assert float(np.min(np.hypot(pts[:, 0], pts[:, 1]))) == pytest.approx(
        3.0 * (math.sqrt(2.0) - 1.0), abs=0.01)


def test_the_plug_of_a_rectangle_is_the_profile_inset_by_the_gap():
    gap = 0.2
    made = inlay.inlay(RECT, 6.0, gap=gap)
    plug = at_pocket(made["plug"], made["profile"])
    inset = inlay.offset(made["profile"], -gap)
    assert inlay.area_of(plug) == pytest.approx(inlay.area_of(inset), rel=1e-3)


def test_the_plug_fits_the_pocket_with_the_gap_all_round():
    for gap in (0.0, 0.05, 0.3):
        made = inlay.inlay(L_SHAPE, 6.0, gap=gap)
        plug = at_pocket(made["plug"], made["profile"])
        far = distance(np.vstack(plug), made["profile"])
        assert far.min() >= gap - 0.005, f"the plug touches the pocket at gap {gap}"
        assert far.max() <= gap + 0.005, f"the plug is loose at gap {gap}"
        assert float((inlay._section(plug) - inlay._section(made["profile"])).area()) < 1e-6, \
            "the plug lies inside the pocket"


def test_an_L_shape_gets_its_concave_corner_rounded_too():
    made = inlay.inlay(L_SHAPE, 6.0)
    pts = np.vstack(made["profile"])
    # the notch of the L is closed with an arc of the cutter radius, centre 3 mm into it
    near = pts[(pts[:, 0] > 10.0 + 1e-6) & (pts[:, 1] > 10.0 + 1e-6)
               & (pts[:, 0] < 13.0) & (pts[:, 1] < 13.0)]
    assert len(near) >= 4, "the concave corner is an arc"
    d = np.hypot(near[:, 0] - 13.0, near[:, 1] - 13.0)
    assert np.all(np.abs(d - 3.0) < 0.01), "the arc has the radius of the cutter"


@pytest.mark.parametrize("shape, name", ((L_SHAPE, "L"), (star(), "star")))
def test_both_machines_can_make_the_profile(shape, name):
    """The pocket can make F (F == open_r(F)) and the plug can make it (F == close_r(F))."""
    made = inlay.inlay(shape, 6.0)
    profile, r = made["profile"], 3.0
    assert sym_diff(profile, inlay.open_r(profile, r)) < 0.01, f"the pocket of a {name}"
    assert sym_diff(profile, inlay.close_r(profile, r)) < 0.01, f"the plug of a {name}"


def test_a_star_loses_detail_to_the_cutter():
    made = inlay.inlay(star(), 6.0)
    assert made["lost_area"] > 0.0
    net = inlay.area_of(star()) - inlay.area_of(made["profile"])
    assert made["lost_area"] >= net - 1e-6      # the changed area, not only the net change


def test_a_shape_with_a_hole_keeps_it_when_the_cutter_reaches():
    shape = [RECT[0], [[8.0, 5.0], [22.0, 5.0], [22.0, 15.0], [8.0, 15.0]]]
    made = inlay.inlay(shape, 3.0)
    assert len(made["profile"]) == 2, "the hole is still a hole"
    assert inlay.area_of(made["profile"]) < inlay.area_of(shape)


def test_a_hole_the_cutter_cannot_reach_is_filled():
    """A 2 mm hole with a 6 mm cutter: the cutter cannot get into it, so it is filled - which
    is what the machine does with it, so the inlay says the same."""
    shape = [RECT[0], [[14.0, 9.0], [16.0, 9.0], [16.0, 11.0], [14.0, 11.0]]]
    made = inlay.inlay(shape, 6.0)
    assert len(made["profile"]) == 1, "the hole is filled"
    assert sym_diff(made["profile"], inlay.inlay(RECT, 6.0)["profile"]) < 0.01


def test_a_cutter_wider_than_the_walls_makes_the_shape_in_pieces():
    """A 14 x 10 hole in a 30 x 20 rectangle with a 6 mm cutter: the walls are thinner than
    the cutter, so the shape comes out in two pieces, and the plug of each still fits."""
    shape = [RECT[0], [[8.0, 5.0], [22.0, 5.0], [22.0, 15.0], [8.0, 15.0]]]
    made = inlay.inlay(shape, 6.0)
    assert len(made["profile"]) == 2, "the two pieces of material"
    plug = at_pocket(made["plug"], made["profile"])
    assert len(plug) == 2, "and the plug comes in two pieces as well"
    assert inlay.area_of(plug) == pytest.approx(inlay.area_of(inlay.offset(made["profile"], -0.1)),
                                                rel=1e-3)
    far = distance(np.vstack(plug), made["profile"])
    assert far.min() >= 0.1 - 0.005 and far.max() <= 0.1 + 0.005


def test_a_shape_narrower_than_the_cutter_is_an_error():
    narrow = [[[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0]]]
    with pytest.raises(ValueError) as err:
        inlay.inlay(narrow, 6.0)
    assert "too narrow" in str(err.value)
    for tool_d, gap in ((0.0, 0.1), (-1.0, 0.1), (3.0, -0.1)):
        with pytest.raises(ValueError):
            inlay.inlay(RECT, tool_d, gap=gap)
    with pytest.raises(ValueError):
        inlay.inlay([], 3.0)


def test_no_gap_makes_the_plug_the_profile_itself():
    made = inlay.inlay(star(), 6.0, gap=0.0)
    plug = at_pocket(made["plug"], made["profile"])
    assert sym_diff(plug, made["profile"]) < 1e-6


def test_the_plug_is_mirrored_and_put_to_the_right_of_the_pocket():
    made = inlay.inlay(L_SHAPE, 6.0, gap=0.1)
    pocket, plug = made["profile"], made["plug"]
    box, mine = inlay.bbox(pocket), inlay.bbox(plug)
    assert mine[0] == pytest.approx(box[2] + inlay.SPACING, abs=1e-6), "10 mm of space"
    assert 0.5 * (mine[1] + mine[3]) == pytest.approx(0.5 * (box[1] + box[3]), abs=1e-6), \
        "the two are centred on each other"
    # mirrored: flipped back it is the inset profile, and not the profile itself
    back = at_pocket(plug, pocket)
    assert sym_diff(back, inlay.offset(pocket, -0.1)) < 1e-6
    flipped = [q.copy() for q in plug]
    for q in flipped:
        q[:, 0] = -q[:, 0]
    box2 = inlay.bbox(flipped)
    off = np.array([0.5 * (box[0] + box[2]) - 0.5 * (box2[0] + box2[2]),
                    0.5 * (box[1] + box[3]) - 0.5 * (box2[1] + box2[3])])
    assert sym_diff([q + off for q in flipped], pocket) > 1.0, \
        "an L is not alike in its mirror image"


# ------------------------------------------------------------------ in the window

@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()
    w.resize(900, 600)
    # every setting this test file relies on, so no other test can leave one behind
    w.settings.inlay_tool_d, w.settings.inlay_gap, w.settings.inlay_depth = 6.0, 0.1, 3.0
    yield w
    w.doc.dirty = False
    w.close()


def accept_dialog(monkeypatch):
    monkeypatch.setattr(app_module.QDialog, "exec", lambda dlg: QDialog.Accepted)


def contour(win, pts, op="cut", closed=True, src=None):
    """A path on a layer of the worksheet by operation, selected."""
    sheet = win.doc.sheet
    layer = sheet.default_layer(op) or sheet.free_layer_name(op)
    p = sheet.add_path(pts, closed=closed, layer=layer,
                       src=next_src(sheet.paths) if src is None else src)
    win.set_mode("2d")
    win.sheet_view.add_to_selection([p])
    return p


def test_the_inlay_is_made_in_one_undo_step(win, monkeypatch):
    accept_dialog(monkeypatch)
    p = contour(win, [[0, 0], [30, 0], [30, 20], [0, 20]])
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    made = win.inlay_dialog()
    assert len(win.doc.undo_stack) == steps + 1, "one undo step for the pocket and the plug"
    assert made and p not in win.doc.sheet.paths, "the shape is replaced"
    pocket = [q for q in made if q.layer == "Inlay pocket"]
    plug = [q for q in made if q.layer == "Inlay plug"]
    assert pocket and plug, "both layers get their paths"
    assert all(q.closed and q.filled for q in made)
    assert len({int(q.src) for q in made}) == 2, "the pocket and the plug are two shapes"
    assert "Inlay made" in win.hint.text()
    win.doc.undo()
    assert win.doc.sheet.paths == before, "undo puts the shape back"
    assert "Inlay pocket" not in win.doc.sheet.layers, "undo takes the layers back"


def test_the_two_layers_get_the_right_operations_and_settings(win):
    contour(win, [[0, 0], [30, 0], [30, 20], [0, 20]])
    win.apply_inlay({"tool_d": 6.35, "gap": 0.15, "depth": 4.0})
    sheet = win.doc.sheet
    pocket, plug = sheet.layers["Inlay pocket"], sheet.layers["Inlay plug"]
    assert pocket.op == "pocket" and plug.op == "mill_outside"
    assert pocket.color != plug.color, "two layers of their own"
    assert pocket.params["tool_d"] == pytest.approx(6.35)
    assert pocket.params["depth"] == pytest.approx(4.0)
    assert plug.params["tool_d"] == pytest.approx(6.35)
    assert plug.params["depth"] == pytest.approx(4.0 + inlay.PLUG_STAND), \
        "the plug stands proud, so it can be sanded flush"


def test_layers_of_that_name_are_reused(win):
    sheet = win.doc.sheet
    sheet.ensure_layer("Inlay pocket", "#123456", "pocket")
    sheet.ensure_layer("Inlay plug", "#654321", "mill_outside")
    names = list(sheet.layers)
    contour(win, [[0, 0], [30, 0], [30, 20], [0, 20]])
    win.apply_inlay({"tool_d": 3.0, "gap": 0.1, "depth": 2.0})
    assert [n for n in sheet.layers if n in ("Inlay pocket", "Inlay plug")] == \
        [n for n in names if n in ("Inlay pocket", "Inlay plug")], "no second layer"
    assert sheet.layers["Inlay pocket"].color == "#123456", "the colour of an old layer stays"
    assert sheet.layers["Inlay pocket"].params["tool_d"] == pytest.approx(3.0), \
        "but the settings follow the dialog"
    assert any(q.layer == "Inlay pocket" for q in sheet.paths)
    assert any(q.layer == "Inlay plug" for q in sheet.paths)


def test_the_action_only_works_with_a_closed_shape(win):
    win.set_mode("2d")
    win.sheet_view.clear_selection()
    assert not win.a_make_inlay.isEnabled()
    contour(win, [[0, 30], [20, 30], [20, 40]], closed=False)
    assert not win.a_make_inlay.isEnabled(), "an open line is no shape"
    win.sheet_view.clear_selection()
    contour(win, [[0, 0], [30, 0], [30, 20], [0, 20]])
    assert win.a_make_inlay.isEnabled()


def test_nothing_selected_leaves_the_sheet_alone(win, monkeypatch):
    def no_dialog(dlg):
        raise AssertionError("nothing selected: the dialog should not open")

    monkeypatch.setattr(app_module.QDialog, "exec", no_dialog)
    win.set_mode("2d")
    win.sheet_view.clear_selection()
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    assert win.inlay_dialog() is None
    assert len(win.doc.undo_stack) == steps
    assert win.doc.sheet.paths == before
    assert win.hint.text() == "Select the closed contours to make an inlay of first."


def test_a_shape_too_narrow_says_why(win):
    contour(win, [[0, 0], [2, 0], [2, 1], [0, 1]])
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    assert win.apply_inlay({"tool_d": win.settings.inlay_tool_d, "gap": 0.1, "depth": 3.0}) is None
    assert len(win.doc.undo_stack) == steps, "nothing changed, so no undo step"
    assert win.doc.sheet.paths == before
    assert "too narrow" in win.hint.text()


def test_a_big_selection_is_made_in_the_background(win, monkeypatch):
    """From BACKGROUND_INLAY_POINTS on the inlay is made off the GUI thread, like the dogbones
    of the same selection. The line is pushed down here, so the test stays fast."""
    from volura import background
    twelve = [[20.0 * math.cos(i * math.tau / 12.0), 20.0 * math.sin(i * math.tau / 12.0)]
              for i in range(12)]
    contour(win, twelve)
    win.BACKGROUND_INLAY_POINTS = 10      # the line of the real worksheet, pushed down
    seen = {}
    real = background.run

    def spy(window, task, **kw):
        seen["wait"] = kw.get("wait")
        return real(window, task, **kw)

    monkeypatch.setattr(background, "run", spy)
    made = win.apply_inlay({"tool_d": 6.0, "gap": 0.1, "depth": 3.0})
    assert seen.get("wait") is True, "the window waits for the inlay before it goes on"
    assert made and len(made) == 2, "the pocket and the plug are on the sheet"
    assert "Inlay pocket" in win.doc.sheet.layers
    assert "Inlay made" in win.hint.text()


def test_the_dialog_starts_at_the_last_values_and_remembers_the_new_ones(win, monkeypatch):
    win.settings.inlay_tool_d, win.settings.inlay_gap, win.settings.inlay_depth = 4.0, 0.2, 5.0
    contour(win, [[0, 0], [30, 0], [30, 20], [0, 20]])
    seen = {}

    def fill(dlg):
        tool, gap, depth = dlg.findChildren(QDoubleSpinBox)
        seen["start"] = (tool.value(), gap.value(), depth.value())
        seen["lost"] = dlg.lost.text()
        tool.setValue(6.0)
        gap.setValue(0.05)
        depth.setValue(2.5)
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.inlay_dialog()
    assert seen["start"] == (4.0, 0.2, 5.0)
    assert "3.4" in seen["lost"], "the dialog says how much area the cutter rounds away"
    assert win.settings.inlay_tool_d == pytest.approx(6.0)
    assert win.settings.inlay_gap == pytest.approx(0.05)
    assert win.settings.inlay_depth == pytest.approx(2.5)


def test_the_dialog_takes_the_cutter_of_a_mill_layer(win, monkeypatch):
    win.settings.inlay_tool_d = 4.0
    sheet = win.doc.sheet
    layer = sheet.default_layer("mill_outside")
    sheet.layers[layer].params["tool_d"] = 6.35
    contour(win, [[0, 0], [30, 0], [30, 20], [0, 20]], op="mill_outside")
    seen = {}

    def fill(dlg):
        seen["tool"] = dlg.tool.value()
        return QDialog.Rejected

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    assert win.inlay_dialog() is None
    assert seen["tool"] == pytest.approx(6.35)
    assert win.settings.inlay_tool_d == pytest.approx(4.0), "cancelling remembers nothing"

def test_the_lost_area_counts_the_corners_of_a_hole_too():
    """A square frame: the cutter rounds the outer corners off and leaves material in the
    inner corners; both are detail lost, they must not cancel out."""
    outer = np.array([[0.0, 0.0], [40.0, 0.0], [40.0, 40.0], [0.0, 40.0]])
    hole = np.array([[10.0, 10.0], [10.0, 30.0], [30.0, 30.0], [30.0, 10.0]])
    r = 3.0
    corner = (1.0 - math.pi / 4.0) * r * r     # one square corner outside its fillet
    res = inlay.inlay([outer, hole], 2 * r, gap=0.0)
    assert res["lost_area"] == pytest.approx(8 * corner, rel=0.01)
