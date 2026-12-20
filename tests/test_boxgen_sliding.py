"""A box with a sliding lid: the groove a laser cannot cut is built from glued strips.

`boxgen.box_panels(..., lid="sliding")` gives the bottom and the four walls of an open
box and, on top of the walls, three spacer strips (left, right and back), two cover
strips that reach over the inside and the lid itself, which slides in from the front
between them. These tests look at the panels and their names, at the height of the box,
at the lid with its finger hole, and at the 3D model: nothing overlaps, the lid lies
between the spacers and the covers, the covers hold it down and it can slide out.

The open and the fixed box are checked as they were before: the same panels, with the
same number of points and the same area.

Run with:  python -m pytest tests/test_boxgen_sliding.py
"""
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

_app = QApplication.instance() or QApplication(sys.argv[:1])

#: the box the tests build: inside 120 × 80 × 50 in 3 mm material, so 126 × 86 × 59 outside
W_IN, D_IN, H_IN, T = 120.0, 80.0, 50.0, 3.0
W, D, H = 126.0, 86.0, 59.0
WALL = H_IN                       # the walls are as high as the space under the lid
IW, ID = W - 2.0 * T, D - 2.0 * T
LIP = max(boxgen.LIP_MIN, boxgen.LIP_FACTOR * T)

#: the panels of a sliding box, in the order they are made
STRIPS = ("left spacer", "right spacer", "back spacer", "left cover", "right cover")


def panels(lid="sliding", **kw):
    """The panels of the test box, with the lid `lid`."""
    o = dict(w=W_IN, d=D_IN, h=H_IN, t=T, lid=lid)
    o.update(kw)
    return boxgen.box_panels(**o)


def bbox(solid):
    """The bounding box of a manifold as (low, high), each three floats."""
    lo, hi = np.asarray(solid.bounding_box(), dtype=float).reshape(2, 3)
    return lo, hi


def top_edge_is_straight(panel, width):
    """The top edge of a wall is one straight segment of `width`: no fingers in it."""
    pts = np.asarray(panel.points, dtype=float)
    hi = float(pts[:, 1].max())
    n = len(pts)
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        if (np.isclose(a[1], hi) and np.isclose(b[1], hi)
                and abs(float(np.hypot(*(b - a)))) > width - 1e-9):
            return True
    return False


# -------------------------------------------------------------------- the panels

def test_a_sliding_box_has_eleven_panels():
    got = [p.name for p in panels()]
    assert got == ["base", "front", "back", "left", "right", *STRIPS, "lid"]


def test_the_walls_are_as_high_as_the_space_under_the_lid():
    ps = panels()
    for panel in ps[1:5]:
        assert float(np.asarray(panel.points, dtype=float)[:, 1].max()) == \
            pytest.approx(WALL), "the wall is not as high as the space under the lid"
    assert top_edge_is_straight(ps[1], IW), "the top of the front wall is not straight"
    assert top_edge_is_straight(ps[2], IW), "the top of the back wall is not straight"
    assert top_edge_is_straight(ps[3], D), "the top of the left wall is not straight"
    assert top_edge_is_straight(ps[4], D), "the top of the right wall is not straight"


def test_the_top_of_a_fixed_lid_is_not_straight():
    """The check above means something: with a fixed lid the top edge carries fingers."""
    assert not top_edge_is_straight(panels("closed")[1], IW)


def test_the_strips_are_plain_rectangles_of_the_size_they_are_given():
    ps = {p.name: p for p in panels()}
    room = {"left spacer": (T, D), "right spacer": (T, D), "back spacer": (IW, T),
            "left cover": (T + LIP, D), "right cover": (T + LIP, D)}
    for name, (a, b) in room.items():
        pts = np.asarray(ps[name].points, dtype=float)
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        assert tuple(np.round(hi - lo, 9)) == (a, b), name
        assert len(pts) == 4 and not ps[name].edges, f"{name} is not a plain rectangle"
    assert not hasattr(ps["left spacer"], "holes"), "a strip has no hole"


def test_the_layers_stand_on_each_other():
    """Bottom, walls, lid layer and cover layer: four layers of t, in that order."""
    ps = panels()
    z = {p.name: bbox(m)[0][2] for p, m in zip(ps, boxgen.panels_to_manifolds(ps))}
    assert z["base"] == pytest.approx(0.0)
    for name in STRIPS[:3]:
        assert z[name] == pytest.approx(T + WALL), f"{name} does not stand on the walls"
    for name in STRIPS[3:]:
        assert z[name] == pytest.approx(2.0 * T + WALL), f"{name} does not stand on the spacers"


# ------------------------------------------------------------------------ the size

def test_the_size_of_the_box_knows_the_lid_layer_and_the_covers():
    got = boxgen.box_size(W_IN, D_IN, H_IN, T, lid="sliding")
    assert got == (W, D, H), "the inside sizes with the lid layer and the cover layer"
    assert got[2] == pytest.approx(H_IN + 3.0 * T)
    assert boxgen.box_size(W_IN, D_IN, H_IN, T, inner=False, lid="sliding") == \
        (W_IN, D_IN, H_IN), "outside sizes stay as they are asked"


# ------------------------------------------------------------------ the lid itself

def test_the_lid_is_the_size_that_slides_between_the_strips():
    lid = panels()[-1]
    pts = np.asarray(lid.points, dtype=float)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    assert tuple(np.round(hi - lo, 9)) == (round(W - 2.0 * T - boxgen.SLIDE_FIT, 9),
                                           round(D - T - boxgen.SLIDE_FIT / 2.0, 9))
    assert lo == pytest.approx([0.0, 0.0]), "the front edge of the lid is flush with the box"


def test_the_lid_has_one_finger_hole_with_material_around_it():
    lid = panels()[-1]
    assert len(lid.holes) == 1, "the lid has exactly one hole: the finger hole"
    hole = np.asarray(lid.holes[0], dtype=float)
    pts = np.asarray(lid.points, dtype=float)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    centre = hole.mean(axis=0)
    radius = float(np.hypot(*(hole - centre).T).max())
    assert radius == pytest.approx(min(boxgen.SLIDE_HOLE, IW / 3.0) / 2.0, abs=1e-6)
    assert centre == pytest.approx([0.5 * (hi[0] - lo[0]), boxgen.SLIDE_HOLE_IN]), \
        "the hole stands on the centre line, behind the front edge"
    around = min(centre[0] - lo[0], hi[0] - centre[0], centre[1] - lo[1], hi[1] - centre[1])
    assert around - radius >= boxgen.SLIDE_HOLE_ROOM - 1e-6, "the hole is too near an edge"


def test_a_short_lid_gets_its_hole_at_a_third_of_its_depth():
    """A lid of 32.8 mm is shorter than 3 × 14 mm: the hole moves forward with it."""
    lid = boxgen.box_panels(W_IN, 30.0, H_IN, T, lid="sliding")[-1]
    hole = np.asarray(lid.holes[0], dtype=float)
    depth = float(np.asarray(lid.points, dtype=float)[:, 1].max())
    assert depth == pytest.approx(30.0 + T - boxgen.SLIDE_FIT / 2.0)
    assert hole.mean(axis=0)[1] == pytest.approx(depth / 3.0)


def test_a_lid_too_shallow_for_a_hole_gets_none():
    """A hole that would run out of the lid is no hole: the lid stays a plain rectangle."""
    lid = boxgen.box_panels(60.0, 4.0, 40.0, T, lid="sliding")[-1]
    assert getattr(lid, "holes", []) == []
    assert len(np.asarray(lid.points, dtype=float)) == 4


# -------------------------------------------------------------------- the 3D model

def test_no_two_parts_of_a_sliding_box_overlap():
    mans = boxgen.panels_to_manifolds(panels())
    for i in range(len(mans)):
        for j in range(i + 1, len(mans)):
            shared = (mans[i] ^ mans[j]).volume()
            assert shared < 1e-6, f"panels {i} and {j} overlap by {shared} mm³"


def test_the_lid_lies_between_the_spacers_and_the_covers_hold_it_down():
    ps = panels()
    mans = boxgen.panels_to_manifolds(ps)
    lid_lo, lid_hi = bbox(mans[-1])
    assert lid_lo[2] == pytest.approx(T + WALL) and lid_hi[2] == pytest.approx(2.0 * T + WALL)
    for name, solid in zip([p.name for p in ps], mans):
        if name not in STRIPS[3:]:
            continue
        lo, hi = bbox(solid)
        assert lo[2] == pytest.approx(2.0 * T + WALL) and hi[2] == pytest.approx(3.0 * T + WALL)
        over = min(hi[0], lid_hi[0]) - max(lo[0], lid_lo[0])
        assert over == pytest.approx(LIP - boxgen.SLIDE_FIT / 2.0, abs=1e-6)
        assert over > 1.0, "the cover does not hold the lid down"


def test_the_lid_can_slide_out_to_the_front():
    ps = panels()
    mans = boxgen.panels_to_manifolds(ps)
    lid = mans[-1].translate((0.0, -D / 2.0, 0.0))
    for name, other in zip(ps[:-1], mans[:-1]):
        assert (lid ^ other).volume() < 1e-6, f"the lid cannot slide out past the {name}"


def test_the_lid_hole_is_cut_through_the_lid():
    ps = panels()
    lid = boxgen.panels_to_manifolds(ps)[-1]
    area = abs(boxgen.polygon_area(np.asarray(ps[-1].points, dtype=float)))
    hole = abs(boxgen.polygon_area(np.asarray(ps[-1].holes[0], dtype=float)))
    assert lid.volume() == pytest.approx((area - hole) * T, rel=1e-6), "the hole is not a hole"


# ------------------------------------------- the open and the fixed box are as they were

#: the panels of the two older lids, as they were before the sliding lid: name, number of
#: points and area, for the box 100 × 60 × 40 in 3 mm with fingers of 7.5 mm
AS_IT_WAS = {
    ("none", True, 0.0): [("base", 84, 6564.791209), ("front", 48, 4282.461538),
                          ("back", 48, 4282.461538), ("left", 34, 2573.142857),
                          ("right", 34, 2573.142857)],
    ("closed", True, 0.0): [("base", 84, 6564.791209), ("front", 74, 4431.723077),
                            ("back", 74, 4431.723077), ("left", 46, 2657.485714),
                            ("right", 46, 2657.485714), ("lid", 84, 6528.791209)],
    ("none", False, 0.15): [("base", 76, 5611.979221), ("front", 36, 3757.331818),
                            ("back", 36, 3757.331818), ("left", 26, 2143.678571),
                            ("right", 26, 2143.678571)],
    ("closed", False, 0.15): [("base", 76, 5611.979221), ("front", 58, 3605.763636),
                              ("back", 58, 3605.763636), ("left", 38, 2052.457143),
                              ("right", 38, 2052.457143), ("lid", 76, 5575.979221)],
}


@pytest.mark.parametrize("lid", ("none", "closed"))
@pytest.mark.parametrize("inner,kerf", ((True, 0.0), (False, 0.15)))
def test_the_other_lids_give_the_panels_they_always_gave(lid, inner, kerf):
    ps = boxgen.box_panels(100.0, 60.0, 40.0, T, finger_w=7.5, inner=inner, lid=lid, kerf=kerf)
    got = [(p.name, len(p.points), round(boxgen.polygon_area(p.points), 6)) for p in ps]
    assert got == AS_IT_WAS[(lid, inner, kerf)]


# --------------------------------------------------------------- sizes without a lid

def test_a_box_too_low_for_bottom_walls_and_a_lid():
    with pytest.raises(ValueError, match="too low for bottom, walls and a sliding lid"):
        boxgen.box_panels(100.0, 60.0, 4.0 * T, T, inner=False, lid="sliding")


@pytest.mark.parametrize("t", (3.0, 6.0))
def test_a_box_too_narrow_for_a_lid_between_two_covers(t):
    lip = max(boxgen.LIP_MIN, boxgen.LIP_FACTOR * t)
    with pytest.raises(ValueError, match="too narrow for a sliding lid"):
        boxgen.box_panels(2.0 * lip, 60.0, 40.0, t, lid="sliding")


def test_the_error_for_an_unknown_lid_names_the_kinds():
    with pytest.raises(ValueError) as err:
        boxgen.box_panels(100.0, 60.0, 40.0, T, lid="lifting")
    text = str(err.value)
    for kind in boxgen.LID_KINDS:
        assert kind in text, text
    assert boxgen.LID_LABELS["sliding"] == "Sliding lid" and len(boxgen.LID_LABELS) == 4
    assert boxgen.LID_LABELS["hinged"] == "Hinged lid"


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


def test_the_dialog_with_a_sliding_lid_puts_eleven_panels_on_the_worksheet(win, monkeypatch):
    seen = {}

    def fill(dlg):
        dlg.w.setValue(W_IN)
        dlg.d.setValue(D_IN)
        dlg.h.setValue(H_IN)
        dlg.t.setValue(T)
        dlg.labels.setChecked(False)
        dlg.lid.setCurrentIndex(dlg.lid.findData("sliding"))
        seen["info"] = dlg.info.text()
        seen["tooltip"] = dlg.lid.toolTip()
        seen["options"] = dlg.options()
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    added = win.box_joint_dialog()
    assert seen["options"]["lid"] == "sliding"
    assert "126 × 86 × 59 mm" in seen["info"], "the size line does not know the lid layer"
    assert "glue" in seen["tooltip"], "the lid explains how the rails are glued"
    assert added is not None
    assert len({int(p.src) for p in added}) == 11, "eleven panels, the hole with its lid"
    assert len(added) == 12, "eleven outlines and the finger hole"
    assert win.hint.text().startswith("11 panels of the box on the worksheet "
                                      "(126 × 86 × 59 mm")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))