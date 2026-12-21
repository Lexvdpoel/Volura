"""Birdhouses: the flat parts of a nesting box for the garden, for the laser and the mill.

`volura.birdhouse` draws a nesting box as six flat panels — front with the entrance hole,
back with the hanging tab, two sides with the sloping top, a floor with drain holes and a
roof that overhangs — joined with plain butt joints and marked with pilot holes, on the
panels of `volura.boxgen`, so the parts land on the worksheet and the assembled house
shows in the 3D model the same way the box with finger joints does.

These tests (Qt offscreen) measure the panels of every bird, the assembled house in 3D —
no overlap, the floor on its drip edge, the roof on the walls — the pilot holes of the
joints, the refusals (a thickness, a floor or a slope out of range, a hole that does not
fit) and the place in the interface (the dialog that remembers its settings, the layers in
one undo step).

Run with:  python -m pytest tests/test_birdhouse.py
"""
import math
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import manifold3d as mf  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtGui import QImage  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QMenu  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import birdhouse, boxgen  # noqa: E402
from volura.vector2d import polygon_area  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

T = 12.0
HOLED_BIRDS = [key for key in birdhouse.BIRDS if key not in ("robin", "custom")]
OPTIONS = {"bird": "great_tit", "t": T, "hole": 32.0, "floor_w": 130.0, "floor_d": 130.0,
           "overhang": 30.0, "slope": 15.0, "drain": True, "marks": True, "mode": "sheet"}


def hole_of(loop):
    """(centre, diameter) of a circular hole loop: the mean of its points and their mean
    distance to it - the points of `arc_points` stand at equal angles, so the mean is the
    centre exactly."""
    pts = np.asarray(loop, dtype=float)
    c = pts.mean(axis=0)
    return c, 2.0 * float(np.mean(np.hypot(*(pts - c).T)))


def inside(loop, p):
    """Whether the point p lies inside the closed loop: a ray to the right over its edges."""
    x, y = float(p[0]), float(p[1])
    hit = False
    n = len(loop)
    for i in range(n):
        x0, y0 = float(loop[i][0]), float(loop[i][1])
        x1, y1 = float(loop[(i + 1) % n][0]), float(loop[(i + 1) % n][1])
        if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
            hit = not hit
    return hit


def side_heights(left, right):
    """The two heights of a side panel: at its front edge (u = 0) and at its back edge."""
    lp = np.asarray(left.points, dtype=float)
    rp = np.asarray(right.points, dtype=float)
    front = float(lp[np.isclose(lp[:, 0], 0.0), 1].max())
    back = float(rp[:, 1].max())
    return front, back


def ink(widget):
    """How many pixels of a widget are not white: what its paintEvent drew."""
    img = widget.grab().toImage().convertToFormat(QImage.Format_ARGB32)
    a = np.frombuffer(img.bits(), dtype=np.uint8).reshape(img.height(), img.width(), 4)
    return int(np.count_nonzero(a[:, :, :3].min(axis=2) < 200))


def clean(text):
    return text.replace("&", "").replace("…", "").replace("...", "").strip()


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
    QCoreApplication.processEvents()
    # every setting the birdhouse tests rely on, whatever an earlier test stored
    w.settings.birdhouse_bird = "great_tit"
    w.settings.birdhouse_t = T
    w.settings.birdhouse_hole = 32.0
    w.settings.birdhouse_floor_w = 130.0
    w.settings.birdhouse_floor_d = 130.0
    w.settings.birdhouse_overhang = 30.0
    w.settings.birdhouse_slope = 15.0
    w.settings.birdhouse_drain = True
    w.settings.birdhouse_marks = True
    yield w
    w.doc.dirty = False
    w.close()


# ------------------------------------------------------------------ the panels

@pytest.mark.parametrize("key", list(birdhouse.BIRDS))
def test_every_bird_gets_six_panels(key):
    panels = birdhouse.birdhouse(key)
    labels = boxgen.PANEL_LABELS
    assert [p.name for p in panels] == [labels["front"], labels["back"], labels["left"],
                                        labels["right"], labels["bottom"], labels["lid"]]
    assert all(len(p.points) >= 4 for p in panels)


@pytest.mark.parametrize("key", HOLED_BIRDS)
def test_the_front_carries_the_hole_of_the_bird(key):
    label, hole_d, (fw, fd), hole_h = birdhouse.BIRDS[key]
    panels = birdhouse.birdhouse(key, t=T)
    front = panels[0]
    holes = getattr(front, "holes", ())
    assert len(holes) == 1, "the front has exactly the entrance hole"
    centre, dia = hole_of(holes[0])
    assert dia == pytest.approx(hole_d), "the hole is exactly the diameter of the bird"
    W = float(front.points[:, 0].max())
    assert centre[0] == pytest.approx(0.5 * W), "the hole is centred on the front"
    # the centre lies at the hole height of the bird above the top of the floor: the
    # floor sits on the drip edge, so its top is DRIP + t above the bottom of the walls
    assert centre[1] == pytest.approx(birdhouse.DRIP + T + hole_h)


def test_the_robin_front_is_open_and_half_height():
    panels = birdhouse.birdhouse("robin", t=T)
    front = panels[0]
    assert not getattr(front, "holes", ()), "the robin has no entrance hole"
    assert float(front.points[:, 1].max()) == pytest.approx(0.5 * (birdhouse.DRIP + T + 200.0))


def test_the_floor_is_the_inner_floor_between_the_walls():
    panels = birdhouse.birdhouse("great_tit", t=T)
    front, floorp = panels[0], panels[4]
    assert float(front.points[:, 0].max()) == pytest.approx(130.0 + 2.0 * T)
    assert float(floorp.points[:, 0].max()) == pytest.approx(130.0)
    assert float(floorp.points[:, 1].max()) == pytest.approx(130.0)


# ------------------------------------------------------------------ the assembled house

@pytest.mark.parametrize("key", list(birdhouse.BIRDS))
def test_no_two_panels_of_the_house_overlap(key):
    panels = birdhouse.birdhouse(key)
    mans = boxgen.panels_to_manifolds(panels)
    for a in range(len(mans)):
        for b in range(a + 1, len(mans)):
            hit = mf.Manifold.batch_boolean([mans[a], mans[b]], mf.OpType.Intersect)
            assert hit.volume() < 1.0, f"{panels[a].name} and {panels[b].name} overlap"


def test_the_floor_sits_six_mm_above_the_bottom_edge_of_the_walls():
    panels = birdhouse.birdhouse("great_tit", t=T)
    mans = boxgen.panels_to_manifolds(panels)
    lo, hi = np.asarray(mans[4].bounding_box(), dtype=float).reshape(2, 3)
    assert lo[2] == pytest.approx(birdhouse.DRIP), "the floor is on the drip edge"
    assert hi[2] == pytest.approx(birdhouse.DRIP + T)
    for i in (0, 1, 2, 3):
        assert float(np.asarray(mans[i].bounding_box(), dtype=float)[2]) == pytest.approx(0.0)


def test_the_roof_touches_the_top_of_the_front_and_the_roof_line_of_the_back():
    panels = birdhouse.birdhouse("great_tit", t=T)
    front, back, left, _right, _floor, roof = panels
    M = np.asarray(roof.matrix(), dtype=float)
    origin = roof.placed([[0.0, 0.0]])[0]
    normal = M[:3, 2]
    # the whole top edge of the front wall lies in the plane of the roof underside
    fp = np.asarray(front.points, dtype=float)
    top = front.placed(fp[np.isclose(fp[:, 1], fp[:, 1].max())])
    assert float(np.abs((top - origin) @ normal).max()) < 0.5
    # the back edge of the roof meets the inner face of the back at its roof line
    rp = np.asarray(roof.points, dtype=float)
    rear = roof.placed(rp[np.isclose(rp[:, 1], rp[:, 1].max())])
    roof_line = float(back.points[:, 1].max()) - birdhouse.TAB
    d = float(left.points[:, 0].max())
    assert float(np.abs(rear[:, 1] - (d + T)).max()) < 0.5
    assert float(np.abs(rear[:, 2] - roof_line).max()) < 0.5


def test_the_roof_overhangs_the_front_and_the_sides():
    oh, d, t = 30.0, 130.0, T
    panels = birdhouse.birdhouse("great_tit", t=t, roof_overhang=oh)
    front, _back, left, _right, _floor, roof = panels
    lo, hi = roof.points.min(axis=0), roof.points.max(axis=0)
    W = float(front.points[:, 0].max())
    assert float(hi[0] - lo[0]) == pytest.approx(W + 2.0 * birdhouse.ROOF_SIDE_OVERHANG)
    assert float(hi[1] - lo[1]) == pytest.approx(
        (d + t + oh) / math.cos(math.radians(15.0)))
    # the front edge of the roof lies roof_overhang in front of the front wall
    edge = roof.placed(np.array([[lo[0], lo[1]], [hi[0], lo[1]]], dtype=float))
    assert float(edge[:, 1].min()) == pytest.approx(-oh, abs=1.0)
    assert float(edge[:, 1].max()) == pytest.approx(-oh, abs=1.0)


@pytest.mark.parametrize("slope", (5.0, 15.0, 40.0))
def test_the_sides_are_trapezoids_of_the_right_rise(slope):
    panels = birdhouse.birdhouse("great_tit", t=T, slope=slope)
    left, right = panels[2], panels[3]
    front, back = side_heights(left, right)
    d = float(left.points[:, 0].max())
    assert abs((back - front) - d * math.tan(math.radians(slope))) < 0.1
    # both sides carry the same two heights: the right side is the left side turned around
    rp = np.asarray(right.points, dtype=float)
    assert float(rp[:, 1].max()) == pytest.approx(back, abs=1e-9)
    assert float(rp[np.isclose(rp[:, 0], d), 1].max()) == pytest.approx(front, abs=1e-9)


@pytest.mark.parametrize("key", HOLED_BIRDS)
def test_the_hole_fits_in_the_front_for_every_bird(key):
    panels = birdhouse.birdhouse(key, t=12.0)
    front = panels[0]
    W = float(front.points[:, 0].max())
    fh = float(front.points[:, 1].max())
    centre, dia = hole_of(front.holes[0])
    assert 0.5 * (W - dia) >= birdhouse.HOLE_ROOM_SIDE - 1e-9, "wood to the sides of the hole"
    assert fh - (centre[1] + 0.5 * dia) >= birdhouse.HOLE_ROOM_TOP - 1e-9, "under the roof line"


def test_a_hole_that_does_not_fit_is_refused():
    with pytest.raises(ValueError):
        birdhouse.birdhouse("custom", t=T, hole=80.0, floor=(100.0, 100.0))


@pytest.mark.parametrize("kwargs", [{"t": 2.0}, {"t": 30.0}, {"floor": (50.0, 130.0)},
                                    {"slope": 60.0}, {"slope": 1.0}, {"roof_overhang": 90.0}])
def test_the_sizes_out_of_range_are_refused(kwargs):
    with pytest.raises(ValueError):
        birdhouse.birdhouse("great_tit", **kwargs)


# ------------------------------------------------------------------ the pilot holes

def test_the_pilot_holes_lie_at_half_the_thickness_from_the_edge_of_what_they_screw_into():
    t = T
    panels = birdhouse.birdhouse("great_tit", t=t)
    marks = birdhouse.pilot_marks(panels, t)
    front, back, left, _right, _floor, roof = panels
    W = float(front.points[:, 0].max())
    d = float(left.points[:, 0].max())
    roof_line_back = float(back.points[:, 1].max()) - birdhouse.TAB
    tab_v = roof_line_back + 0.5 * t * float(np.asarray(roof.matrix())[1, 1])
    floor_v = birdhouse.DRIP + 0.5 * t
    roof_w = float(roof.points[:, 0].max())
    side_over = birdhouse.ROOF_SIDE_OVERHANG
    groups = {name: [] for name in ("front-left", "front-right", "back-left", "back-right",
                                    "floor-front", "floor-back", "roof-back", "roof-left",
                                    "roof-right", "door")}
    for (pi, centre, dia) in marks:
        c = np.asarray(centre, dtype=float)
        panel = panels[pi]
        assert inside(np.asarray(panel.points, dtype=float), c), "a pilot hole outside its panel"
        assert dia == pytest.approx(3.0)
        if pi == 2:
            groups["door"].append(c)
        elif pi in (0, 1):
            wall = "front" if pi == 0 else "back"
            if abs(c[1] - floor_v) < 0.01:
                groups[f"floor-{wall}"].append(c)
            elif pi == 1 and abs(c[1] - tab_v) < 0.01:
                groups["roof-back"].append(c)
            elif abs(c[0] - 0.5 * t) < 0.01:
                groups[f"{wall}-left"].append(c)
            elif abs(c[0] - (W - 0.5 * t)) < 0.01:
                groups[f"{wall}-right"].append(c)
            else:
                pytest.fail(f"a pilot hole on the {wall} at {c} fits no joint")
        elif pi == 5:
            if abs(c[0] - (side_over + 0.5 * t)) < 0.01:
                groups["roof-left"].append(c)
            elif abs(c[0] - (roof_w - side_over - 0.5 * t)) < 0.01:
                groups["roof-right"].append(c)
            else:
                pytest.fail(f"a pilot hole on the roof at {c} fits no joint")
        else:
            pytest.fail(f"a pilot hole on {panel.name}: the joints are screwed from the other side")
    # the left side is the cleaning door: on the front its column (u = t/2) holds only
    # the pivot and the lock, on the mirrored back (u = W - t/2) only the pivot, and the
    # roof is not screwed onto it
    assert len(groups["front-left"]) == 2, "the door column of the front: pivot and lock"
    assert len(groups["back-right"]) == 1, "the door column of the back: the pivot"
    assert groups["roof-left"] == [], "the roof is screwed onto the door"
    assert groups["door"] == [], "pilot holes in the face of the door"
    for name in ("front-right", "back-left", "floor-front", "floor-back", "roof-back",
                 "roof-right"):
        assert len(groups[name]) >= 2, f"{name}: fewer than two pilot holes"
    # the back's run into the right side stays below the roof line, not in the tab
    for c in groups["back-left"]:
        assert c[1] <= roof_line_back, "a pilot hole in the tab, above the side"
    # every hole at t / 2 from the edge of the panel the screw lands in
    for c in groups["front-left"]:
        assert abs(c[0] - 0.5 * t) < 0.01
    for c in groups["front-right"]:
        assert abs(c[0] - (W - 0.5 * t)) < 0.01
    for c in groups["back-left"]:
        assert abs(c[0] - 0.5 * t) < 0.01
    for c in groups["back-right"]:
        assert abs(c[0] - (W - 0.5 * t)) < 0.01
    for c in groups["floor-front"] + groups["floor-back"]:
        assert abs(c[1] - floor_v) < 0.01, "not at the mid-height of the floor"
    for c in groups["roof-back"]:
        assert abs(c[1] - tab_v) < 0.01, "not at the mid-height of the end grain of the roof"
    for c in groups["roof-left"]:
        assert abs(c[0] - (side_over + 0.5 * t)) < 0.01, "not on the centre line of the side"
    for c in groups["roof-right"]:
        assert abs(c[0] - (roof_w - side_over - 0.5 * t)) < 0.01


def test_the_cleaning_door_turns_on_two_pivots_and_is_not_screwed_shut():
    """The door is the left side: a nail through the front and one through the back
    into its edges near the top let it swing, one screw low in the front holds it shut.
    Nothing else may go into it - a run of screws along it fixes the door for good."""
    panels = birdhouse.birdhouse("great_tit", t=T)
    front, back, left, right = panels[:4]
    W = float(front.points[:, 0].max())
    marks = birdhouse.pilot_marks(panels, T)
    on_front = [np.asarray(c) for pi, c, _ in marks if pi == 0 and abs(c[0] - 0.5 * T) < 0.01]
    on_back = [np.asarray(c) for pi, c, _ in marks if pi == 1 and abs(c[0] - (W - 0.5 * T)) < 0.01]
    assert len(on_front) == 2 and len(on_back) == 1
    f_side, b_side = side_heights(left, right)
    pivot_front = max(on_front, key=lambda c: c[1])
    lock = min(on_front, key=lambda c: c[1])
    assert pivot_front[1] > 0.5 * f_side and on_back[0][1] > 0.5 * b_side, \
        "the pivots lie near the top"
    assert lock[1] < 0.25 * f_side, "the lock screw lies low"
    assert not [m for m in marks if m[0] in (2, 3)], \
        "no pilot holes in the faces of the sides: the joints are screwed from the other side"


# ------------------------------------------------------------------ floor and tab

def test_the_floor_has_its_corners_cut_and_four_drain_holes():
    panels = birdhouse.birdhouse("great_tit", t=T)
    floorp = panels[4]
    pts = np.asarray(floorp.points, dtype=float)
    w = d = 130.0
    c = birdhouse.CORNER_CUT
    assert len(pts) == 8, "the four corners are cut off"
    for corner in ((0.0, 0.0), (w, 0.0), (w, d), (0.0, d)):
        assert not np.any(np.all(np.isclose(pts, corner, atol=1e-9), axis=1))
    assert polygon_area(pts) == pytest.approx(w * d - 2.0 * c * c, abs=0.1)
    holes = getattr(floorp, "holes", ())
    assert len(holes) == 4, "four drain holes"
    for hole in holes:
        centre, dia = hole_of(hole)
        assert dia == pytest.approx(birdhouse.DRAIN_D)
        assert inside(pts, centre)
    no_drain = birdhouse.birdhouse("great_tit", t=T, drain=False)[4]
    assert not getattr(no_drain, "holes", ()), "drain=False leaves the floor in one piece"


def test_the_back_tab_carries_two_mounting_holes_above_the_roof():
    panels = birdhouse.birdhouse("great_tit", t=T)
    back = panels[1]
    holes = getattr(back, "holes", ())
    assert len(holes) == 2
    centres = sorted((hole_of(h) for h in holes), key=lambda cd: cd[0][0])
    (c1, d1), (c2, d2) = centres
    assert d1 == pytest.approx(5.0) and d2 == pytest.approx(5.0)
    assert c2[0] - c1[0] == pytest.approx(25.0), "25 mm apart"
    assert c1[1] == pytest.approx(c2[1])
    W = float(back.points[:, 0].max())
    back_h = float(back.points[:, 1].max())
    roof_line = back_h - birdhouse.TAB
    assert c1[1] == pytest.approx(roof_line + 0.5 * birdhouse.TAB)
    assert c1[1] > roof_line, "above the roof"
    assert 0.5 * (c1[0] + c2[0]) == pytest.approx(0.5 * W), "centred on the back"


# ------------------------------------------------------------------ the parts

def test_parts_lays_the_panels_out_in_a_row_with_the_gap():
    made = birdhouse.parts("great_tit", T)
    assert set(made) >= {"panels", "cut", "marks", "size", "hole", "note"}
    assert len(made["panels"]) == 6
    assert made["hole"] == pytest.approx(32.0)
    assert "Great tit" in made["note"] and "32" in made["note"]
    W, D, H = made["size"]
    assert W == pytest.approx(130.0 + 2.0 * T)
    assert D == pytest.approx(130.0 + 2.0 * T)
    assert H == pytest.approx(float(made["panels"][1].points[:, 1].max()))
    spans = []
    for i in range(6):
        pts = np.vstack([np.asarray(part["loop"], dtype=float)
                         for part in made["cut"] if part["panel"] == i])
        spans.append((float(pts[:, 0].min()), float(pts[:, 0].max())))
    for (_x0, x1), (nx0, _nx1) in zip(spans, spans[1:]):
        assert nx0 - x1 == pytest.approx(5.0, abs=1e-6), "the parts stand in a row with a gap"
    for part in made["marks"]:
        x0, x1 = spans[part["panel"]]
        centre = np.asarray(part["loop"], dtype=float)
        assert float(centre[:, 0].min()) >= x0 - 1e-9
        assert float(centre[:, 0].max()) <= x1 + 1e-9, "the marks lie with their panel"


def test_parts_of_the_robin_say_so():
    made = birdhouse.parts("robin", T)
    assert made["hole"] == 0.0
    assert "Robin" in made["note"]
    assert not getattr(made["panels"][0], "holes", ())


# ------------------------------------------------------------------ the command

def test_the_command_puts_the_birdhouse_on_the_layers_in_one_undo_step(win, monkeypatch):
    def fill(dlg):
        dlg.bird.setCurrentIndex(dlg.bird.findData("great_tit"))
        dlg.marks.setChecked(True)
        dlg.drain.setChecked(True)
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    made = birdhouse.parts("great_tit", T, None, None, None, 30.0, 15.0, True)
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    added = win.birdhouse_dialog()
    assert added and len(added) == len(made["cut"]) + len(made["marks"])
    assert len(win.doc.undo_stack) == steps + 1, "the birdhouse is not one undo step"
    sheet = win.doc.sheet
    cut = sheet.default_layer("cut")
    engrave = sheet.default_layer("engrave")
    cut_paths = [p for p in sheet.paths if p.layer == cut]
    eng_paths = [p for p in sheet.paths if p.layer == engrave]
    # six outlines, the entrance hole, the two mounting holes and the four drain holes
    assert len(cut_paths) == 6 + 1 + 2 + 4
    assert len(eng_paths) == len(made["marks"]), "the pilot marks go on the engrave layer"
    assert all(p.closed and p.filled for p in added)
    assert all(p in win.sheet_view.selected_paths() for p in added)
    assert "birdhouse" in win.hint.text()
    win.doc.undo()
    assert sheet.paths == before, "one undo step takes the whole birdhouse away"


def test_with_the_marks_off_the_engrave_layer_gets_nothing(win):
    win.make_birdhouse_sheet({**OPTIONS, "marks": False})
    sheet = win.doc.sheet
    cut = sheet.default_layer("cut")
    engrave = sheet.default_layer("engrave")
    assert len([p for p in sheet.paths if p.layer == cut]) == 13
    assert len([p for p in sheet.paths if p.layer == engrave]) == 0


def test_the_dialog_starts_at_the_last_values_and_remembers_the_new_ones(win, monkeypatch):
    seen = []

    def fill(dlg):
        seen.append((dlg.bird.currentData(), dlg.t.value(), dlg.hole.value(),
                     dlg.floor_w.value(), dlg.overhang.value(), dlg.slope.value(),
                     dlg.drain.isChecked(), dlg.marks.isChecked()))
        if len(seen) == 1:
            dlg.bird.setCurrentIndex(dlg.bird.findData("starling"))
            dlg.t.setValue(9.0)
            dlg.slope.setValue(20.0)
            dlg.marks.setChecked(False)
            return QDialog.Accepted
        return QDialog.Rejected

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.birdhouse_dialog()
    assert seen[0] == ("great_tit", pytest.approx(T), pytest.approx(32.0),
                       pytest.approx(130.0), pytest.approx(30.0), pytest.approx(15.0),
                       True, True)
    assert (win.settings.birdhouse_bird, win.settings.birdhouse_t,
            win.settings.birdhouse_slope, win.settings.birdhouse_marks) == \
        ("starling", pytest.approx(9.0), pytest.approx(20.0), False)
    s = app_module.Settings()
    assert (s.birdhouse_bird, s.birdhouse_t) == ("starling", pytest.approx(9.0))
    win.birdhouse_dialog()
    assert seen[1] == ("starling", pytest.approx(9.0), pytest.approx(45.0),
                       pytest.approx(160.0), pytest.approx(30.0), pytest.approx(20.0),
                       True, False), "the next dialog starts where the last one left off"


def test_the_dialog_says_what_it_cuts_and_when_it_cannot(win):
    from volura.sheet_dialogs import BirdhouseDialog
    dlg = BirdhouseDialog(win)
    QCoreApplication.processEvents()
    assert dlg.info.text() == "6 parts, entrance 32 mm"
    assert dlg.note.text().startswith("Hang it 2 to 4 m high")
    assert ink(dlg.preview) > 100, "the preview drew nothing"
    assert not dlg.hole.isEnabled(), "the hole belongs to the bird, not to the user"
    dlg.bird.setCurrentIndex(dlg.bird.findData("custom"))
    QCoreApplication.processEvents()
    assert dlg.hole.isEnabled() and dlg.floor_w.isEnabled()
    dlg.hole.setValue(80.0)
    dlg.floor_w.setValue(100.0)
    dlg.floor_d.setValue(100.0)
    QCoreApplication.processEvents()
    assert "does not fit" in dlg.info.text()
    assert not dlg.to_sheet.isEnabled() and not dlg.to_model.isEnabled()
    dlg.hole.setValue(32.0)
    QCoreApplication.processEvents()
    assert dlg.info.text() == "6 parts, entrance 32 mm"
    assert dlg.to_sheet.isEnabled()
    dlg.close()


def test_birdhouse_sits_with_the_box_commands_in_the_laser_and_mill_menu(win):
    labels = menu_labels(win, "Laser and Mill")
    assert labels.index("Birdhouse") == labels.index("Polygon Box") + 1


def test_birdhouse_follows_the_box_on_the_laser_toolbar(win):
    labels = [clean(a.text()) for a in win.tb_laser.actions() if not a.isSeparator()]
    assert "Birdhouse" in labels
    assert labels.index("Birdhouse") > labels.index("Box with Finger Joints")
    assert labels.index("Lantern") == labels.index("Box with Finger Joints") + 1, \
        "the lantern stands next to the box"
    assert labels.index("Spur Gear") == labels.index("Lantern") + 1, \
        "the spur gear still follows the box, with the lantern between them"