"""A box with a hinged lid: a knuckle hinge of the same sheet, on a pin.

`boxgen.box_panels(..., lid="hinged")` gives the bottom and the four walls of an open box,
of which the two side walls carry an **ear** at the top back corner, and on top of them a
loose **lid** with two slots and two **cheeks** that stand in those slots around the pin.
The pin runs through ear, cheek, cheek and ear on one axis parallel to X, at the height of
the top edge, and the lid swings open on it - no hardware, everything cut from the sheet.

These tests look at the panels and their names, at the ears and their holes, at the axis in
3D, at the lid that lies on the walls without touching them, at the swing (which is what
proves the lid can open), at the tabs that fill the slots, at the sizes that are too small
for a hinge, and at the other lids, which stay as they were.

Run with:  python -m pytest tests/test_boxgen_hinge.py
"""
import math
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import boxgen  # noqa: E402
from test_boxgen_sliding import STRIPS, top_edge_is_straight  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

#: the box the tests build: inside 100 × 80 × 60 in 3 mm material, so 106 × 86 × 63 outside
W_IN, D_IN, H_IN, T = 100.0, 80.0, 60.0, 3.0
W, D, H = 106.0, 86.0, 63.0
WALL = H - T                            # the walls run up to the top edge, as in an open box
R = max(2.0 * T, boxgen.HINGE_PIN_D)    # the radius of the ear and of the cheek
Y_A, Z_A = D - T - R, H                 # the hinge axis: parallel to X, in front of the back wall

#: the panels of a hinged box, in the order they are made
HINGED = ["base", "front", "back", "left", "right", "lid", "cheek left", "cheek right"]


def panels(lid="hinged", **kw):
    """The panels of the test box, with the lid `lid`."""
    o = dict(w=W_IN, d=D_IN, h=H_IN, t=T, lid=lid)
    o.update(kw)
    return boxgen.box_panels(**o)


def named(ps=None):
    """The panels `ps`, or the panels of the test box, by name."""
    return {p.name: p for p in (panels() if ps is None else ps)}


def bbox(solid):
    """The bounding box of a manifold as (low, high), each three floats."""
    lo, hi = np.asarray(solid.bounding_box(), dtype=float).reshape(2, 3)
    return lo, hi


def hole_centre(panel):
    """The centre of the first hole of a panel, in the world of the 3D model."""
    loop = np.asarray(panel.holes[0], dtype=float)
    return panel.placed(loop.mean(axis=0)[None, :])[0]


def hole_radius(panel):
    """The radius of the first hole of a panel, in the plane of the panel."""
    loop = np.asarray(panel.holes[0], dtype=float)
    return float(np.hypot(*(loop - loop.mean(axis=0)).T).max())


def back_slots(pts):
    """The slots on the back edge of a lid: [(x0, x1, length), ...] in its own plane."""
    pts = np.asarray(pts, dtype=float)
    d = float(pts[:, 1].max())
    deeper = sorted({round(float(y), 9) for y in pts[:, 1] if y < d - 1e-9}, reverse=True)
    floor = deeper[0]
    xs = sorted(float(x) for x, y in pts if abs(y - floor) < 1e-9)
    assert len(xs) == 4, f"the back edge of the lid does not carry two slots: {xs}"
    return [(xs[0], xs[1], d - floor), (xs[2], xs[3], d - floor)]


def tab(panel):
    """The tab of a cheek, as (thickness, length) in the world of the model.

    The tab is the part of a cheek that runs to the front of the box at the height of the
    lid: it is `thickness` high at its front edge and reaches from the hinge axis to that
    edge, where it is glued into the slot of the lid.
    """
    world = panel.placed(np.asarray(panel.points, dtype=float))
    axis = panel.placed(np.asarray(panel.holes[0], dtype=float).mean(axis=0)[None, :])[0]
    front = float(world[:, 1].min())                # the front of the box is at the smallest y
    edge = world[np.isclose(world[:, 1], front)]
    return float(edge[:, 2].max() - edge[:, 2].min()), abs(front - float(axis[1]))


def turn(angle, axis=(Y_A, Z_A)):
    """A 4×4 matrix that turns about the hinge axis `axis` by `angle` degrees around X."""
    y_a, z_a = axis
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    M = np.eye(4, dtype=float)
    M[1, 1] = M[2, 2] = c
    M[1, 2], M[2, 1] = -s, s
    M[1, 3] = y_a - c * y_a + s * z_a
    M[2, 3] = z_a - s * y_a - c * z_a
    return M


def swung(solid, angle, axis=(Y_A, Z_A)):
    """The manifold `solid`, turned about the hinge axis by `angle` degrees."""
    M = turn(angle, axis)
    return solid.transform(np.ascontiguousarray(M[:3], dtype=np.float64))


# -------------------------------------------------------------------- the panels

def test_a_hinged_box_has_eight_panels():
    assert [p.name for p in panels()] == HINGED


def test_the_side_walls_carry_an_ear_above_the_top_edge():
    """The ear of a side wall: a half disc of radius r above the top edge, with a pin hole."""
    for name in ("left", "right"):
        wall = named()[name]
        pts = np.asarray(wall.points, dtype=float)
        axis = np.asarray(wall.holes[0], dtype=float).mean(axis=0)
        assert float(pts[:, 1].max()) > WALL + 1e-6, f"the {name} wall has no ear"
        above = pts[pts[:, 1] > float(axis[1]) + 1e-9]
        assert len(above) > 3, f"the ear of the {name} wall is not an arc"
        reach = np.hypot(*(above - axis).T)
        assert reach.max() == pytest.approx(R, abs=0.01), \
            f"the ear of the {name} wall is the wrong radius"
        assert hole_radius(wall) == pytest.approx(
            0.5 * (boxgen.HINGE_PIN_D + boxgen.HINGE_EAR_FIT), abs=1e-6), \
            "the pin hole of the ear is the wrong size"
    assert getattr(named()["lid"], "holes", []) == [], "the lid has no hole: it is a plain plate"


def test_the_four_pin_holes_stand_on_one_axis():
    """Ear, cheek, cheek and ear: one line parallel to X at the height of the top edge."""
    ps = named()
    got = [hole_centre(ps[name]) for name in ("left", "cheek left", "cheek right", "right")]
    for centre in got:
        assert centre[1] == pytest.approx(Y_A, abs=0.01)
        assert centre[2] == pytest.approx(Z_A, abs=0.01), "the axis is not at the top edge"
    across = [float(c[0]) for c in got]
    assert across == sorted(across), f"the holes do not lie in the order of the box: {across}"
    assert len(set(round(a, 6) for a in across)) == 4, "two holes stand at the same place"
    for name in ("cheek left", "cheek right"):
        assert hole_radius(ps[name]) == pytest.approx(0.5 * boxgen.HINGE_PIN_D, abs=1e-6), \
            f"the hole of the {name} is not the size of the pin: the pin would fall out"


# -------------------------------------------------------------------- the 3D model

#: how far the lid turns when it opens: the front of the lid goes up and back over the box
OPEN = -100.0


def test_the_lid_lies_on_the_walls_without_touching_them():
    mans = boxgen.panels_to_manifolds(panels())
    lid = mans[HINGED.index("lid")]
    lo, _hi = bbox(lid)
    assert lo[2] == pytest.approx(H, abs=0.01), "the lid does not lie on the top edge of the walls"
    for name in ("base", "front", "back", "left", "right"):
        shared = (lid ^ mans[HINGED.index(name)]).volume()
        assert shared < 1.0, f"the lid lies in the {name} by {shared} mm³"


def test_the_cheeks_stand_free_of_the_walls_and_of_the_bottom():
    mans = boxgen.panels_to_manifolds(panels())
    for name in ("cheek left", "cheek right"):
        cheek = mans[HINGED.index(name)]
        for other in ("base", "front", "back", "left", "right"):
            shared = (cheek ^ mans[HINGED.index(other)]).volume()
            assert shared < 1.0, f"the {name} lies in the {other} by {shared} mm³"


def test_the_lid_swing_open_on_the_pin():
    """Turn the lid and its cheeks about the axis: on the way they must clear the box.

    This is what proves the lid can open: the back edge of the lid stops short of the back
    wall, so the wall never comes between the lid and the axis while it turns.
    """
    mans = boxgen.panels_to_manifolds(panels())
    lid = swung(mans[HINGED.index("lid")], OPEN)
    _lo, hi = bbox(lid)
    assert hi[2] > H + 1.0, "the lid did not swing up: it is turned the wrong way round"
    # every 10 degrees of the way, not only where it ends: a lid that clears the box when
    # open can still catch on it half way
    for angle in np.arange(10.0, -OPEN + 0.1, 10.0):
        for name in ("lid", "cheek left", "cheek right"):
            moving = swung(mans[HINGED.index(name)], -angle)
            for other in ("base", "front", "back", "left", "right"):
                shared = (moving ^ mans[HINGED.index(other)]).volume()
                assert shared < 1.0, \
                    f"at {angle:g} degrees the {name} lies in the {other} by {shared} mm³"


@pytest.mark.parametrize("t", [3.0, 6.0])
def test_the_slots_of_the_lid_keep_a_sheet_of_wood_to_its_edge(t):
    """The slots are open at the back edge of the lid: with only the play beside them
    (half a millimetre) the strip of wood next to a slot breaks off."""
    lid = named(panels(t=t))["lid"]
    pts = np.asarray(lid.outline.pts, dtype=float)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    back = pts[np.abs(pts[:, 1] - hi[1]) < 1e-6]        # the corners on the back edge
    xs = np.sort(back[:, 0])
    # the back edge runs: corner, slot, ..., slot, corner - the first and the last step
    # in from each side are the wood beside the slots
    assert xs[1] - xs[0] >= t - 1e-6, "the wood beside the left slot is too thin"
    assert xs[-1] - xs[-2] >= t - 1e-6, "the wood beside the right slot is too thin"


def test_the_tabs_of_the_cheeks_fill_the_slots_of_the_lid():
    """The tab of a cheek is the sheet in the slot of the lid: as wide, as long, in its place."""
    ps = named()
    mans = boxgen.panels_to_manifolds(panels())
    lid = ps["lid"]
    slots = back_slots(lid.points)
    assert len(slots) == 2, "the lid has a slot at each back corner"
    for name, (x0, x1, length) in zip(("cheek left", "cheek right"), slots):
        thick, reach = tab(ps[name])
        assert thick == pytest.approx(x1 - x0, abs=0.01), \
            f"the tab of the {name} is not as thick as its slot"
        assert reach == pytest.approx(length, abs=0.01), \
            f"the tab of the {name} is not as long as its slot"
        assert thick == pytest.approx(T, abs=0.01) and reach == pytest.approx(3.0 * R, abs=0.01)
        near = lid.placed(np.array([[x0, 0.0], [x1, 0.0]], dtype=float))[:, 0]
        lo, hi = bbox(mans[HINGED.index(name)])
        assert lo[0] >= min(near) - 1e-6 and hi[0] <= max(near) + 1e-6, \
            f"the {name} does not stand in its slot"


# ------------------------------------------------------- sizes too small for a hinge

@pytest.mark.parametrize("inner", (True, False))
def test_a_box_too_shallow_for_a_hinge(inner):
    """A depth of 20 mm in 3 mm material: no room in front of the back wall for the ears."""
    with pytest.raises(ValueError, match="too shallow for a hinged lid"):
        boxgen.box_panels(100.0, 20.0, 60.0, 3.0, inner=inner, lid="hinged")


@pytest.mark.parametrize("inner", (True, False))
def test_a_box_too_low_for_a_hinge(inner):
    """The ears stand a radius above the top edge and the cheeks as far below it."""
    with pytest.raises(ValueError, match="too low for a hinged lid"):
        boxgen.box_panels(100.0, 80.0, 8.0, 3.0, inner=inner, lid="hinged")


def test_a_pin_thicker_than_the_sheet_widens_the_hinge():
    """A pin of 10 mm is thicker than twice the sheet: it sets the radius of the hinge."""
    pin = 10.0
    made = boxgen.box_panels(W_IN, D_IN, H_IN, T, lid="hinged", pin_d=pin)
    ps = named(made)
    r = max(2.0 * T, pin)
    assert hole_radius(ps["cheek left"]) == pytest.approx(0.5 * pin, abs=1e-6)
    assert hole_radius(ps["left"]) == pytest.approx(0.5 * (pin + boxgen.HINGE_EAR_FIT), abs=1e-6)
    assert float(np.asarray(ps["left"].points, dtype=float)[:, 1].max()) == \
        pytest.approx(WALL + r, abs=0.01), "the ear does not stand a radius above the top edge"
    assert back_slots(ps["lid"].points)[0][2] == pytest.approx(3.0 * r, abs=0.01)
    mans = boxgen.panels_to_manifolds(made)
    lid = swung(mans[HINGED.index("lid")], OPEN, (D - T - r, H))
    for name in ("back", "left", "right"):
        shared = (lid ^ mans[HINGED.index(name)]).volume()
        assert shared < 1.0, f"the open lid lies in the {name} by {shared} mm³"


# --------------------------------------------------- the other lids stay as they were

def test_the_other_lids_give_the_panels_they_always_gave():
    assert len(panels("none")) == 5
    assert len(panels("closed")) == 6
    assert [p.name for p in panels("sliding")] == \
        ["base", "front", "back", "left", "right", *STRIPS, "lid"]


def test_only_the_hinged_box_carries_an_ear():
    """The side walls of the other lids are the walls they have always been: no ear, no hole."""
    #: their height: an open box runs up to its top edge, a fixed one to the lid layer and a
    #: sliding one stops below the lid layer and the cover layer on top of it
    walls = {"none": H_IN, "closed": H_IN + T, "sliding": H_IN}
    for kind, high in walls.items():
        for name in ("left", "right"):
            wall = named(panels(kind))[name]
            assert getattr(wall, "holes", []) == [], \
                f"the {kind} box has a hole in its {name} wall"
            assert float(np.asarray(wall.points, dtype=float)[:, 1].max()) == \
                pytest.approx(high), f"the {name} wall of the {kind} box is not as high as ever"
    open_walls = named(panels("none"))
    for name in ("left", "right"):
        assert top_edge_is_straight(open_walls[name], D), \
            f"the top of the {name} wall of an open box is no longer straight"


def test_the_size_of_the_box_knows_the_ears_of_the_hinge():
    assert boxgen.box_size(W_IN, D_IN, H_IN, T, lid="closed") == (W, D, H_IN + 2.0 * T), \
        "the fixed lid is still two layers on top of the walls"
    assert boxgen.box_size(W_IN, D_IN, H_IN, T, lid="hinged") == (W, D, H + R)
    outside = boxgen.box_size(W_IN, D_IN, H_IN, T, inner=False, lid="hinged")
    assert outside == (W_IN, D_IN, H_IN + R)
    big = boxgen.box_size(W_IN, D_IN, H_IN, T, lid="hinged", pin_d=10.0)
    assert big == (W, D, H_IN + T + 10.0), "a pin larger than 2t sets the radius of the hinge"


# ---------------------------------------------------------------------- in the window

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


def test_the_pin_spin_box_is_only_on_with_a_hinged_lid(win, monkeypatch):
    seen = {}

    def fill(dlg):
        seen["none"] = dlg.pin.isEnabled()
        dlg.lid.setCurrentIndex(dlg.lid.findData("hinged"))
        seen["hinged"] = dlg.pin.isEnabled()
        dlg.lid.setCurrentIndex(dlg.lid.findData("closed"))
        seen["closed"] = dlg.pin.isEnabled()
        dlg.lid.setCurrentIndex(dlg.lid.findData("sliding"))
        seen["sliding"] = dlg.pin.isEnabled()
        dlg.lid.setCurrentIndex(dlg.lid.findData("hinged"))
        seen["back"] = dlg.pin.isEnabled()
        return QDialog.Rejected

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    assert win.box_joint_dialog() is None
    assert seen["hinged"] and seen["back"], "the pin diameter is off with a hinged lid"
    assert not seen["none"] and not seen["closed"] and not seen["sliding"], \
        "the pin diameter is on without a hinge"


def test_the_dialog_with_a_hinged_lid_puts_eight_panels_on_the_worksheet(win, monkeypatch):
    seen = {}

    def fill(dlg):
        dlg.w.setValue(W_IN)
        dlg.d.setValue(D_IN)
        dlg.h.setValue(H_IN)
        dlg.t.setValue(T)
        dlg.labels.setChecked(False)
        dlg.lid.setCurrentIndex(dlg.lid.findData("hinged"))
        if seen.get("again"):
            seen["pin"] = dlg.pin.value()
            return QDialog.Rejected
        dlg.pin.setValue(3.0)
        seen["info"] = dlg.info.text()
        dlg._choose(dlg.SHEET)                  # the way the button does it: remember and accept
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    steps = len(win.doc.undo_stack)
    added = win.box_joint_dialog()
    assert added is not None
    assert "106 × 86 × 69 mm" in seen["info"], "the size line does not know the ears"
    assert len({int(p.src) for p in added}) == 8, \
        "eight panels: the ears and the cheeks with their holes"
    assert len(added) == 12, "eight outlines and the four pin holes"
    assert len(win.doc.undo_stack) == steps + 1, "the box is not one undo step"
    assert win.hint.text().startswith("8 panels of the box on the worksheet (106 × 86 × 69 mm")
    seen["again"] = True
    assert win.box_joint_dialog() is None
    assert seen["pin"] == pytest.approx(3.0), "the pin diameter is not remembered"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))