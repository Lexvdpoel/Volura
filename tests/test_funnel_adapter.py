"""Funnel adapters: a hollow loft between two closed outlines that joins one opening to another.

`loft.loft` gives the funnel as one closed volume that stands on `z = 0` with its axis along Z: a
wall of `wall` millimetres that follows the bottom outline at the bottom and the top outline at the
top, open through both ends. The wall can ease through the height or run straight, the top outline
can be moved sideways or turned round the axis, and either end can be given a straight spigot of its
own outline. Each outline may be a circle, a rectangle or a closed shape from the worksheet.

These tests weigh the part against that: it is one open tube that stands on the bed, a rectangle
keeps its shape and a drawn shape keeps its size, spigots make the whole height longer, the numbers
that do not print are clamped or refused, and the window takes the two ends it is asked for - two
drawn ends following the order in which their worksheet shapes were picked.

Run with:  python -m pytest tests/test_funnel_adapter.py
"""
import math
import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import manifold3d as mf  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QDialogButtonBox  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import loft  # noqa: E402
from volura.part_dialogs import FunnelAdapterDialog  # noqa: E402
from volura.vector2d import VPath, next_src, polygon_area  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])       # the dialogs need Qt

#: the outlines and numbers the part ships with
BASE = dict(bottom_diameter=20.0, top_diameter=40.0, height=50.0)
#: the resampled outlines are polygons, so a part is at most this far off
ABS = 0.1
DEFAULTS = {
    "loft_bottom_kind": "circle", "loft_bottom_diameter": 20.0,
    "loft_bottom_width": 20.0, "loft_bottom_height": 20.0,
    "loft_top_kind": "circle", "loft_top_diameter": 40.0,
    "loft_top_width": 40.0, "loft_top_height": 40.0,
    "loft_height": 50.0, "loft_wall": loft.WALL_DEFAULT,
    "loft_offset_x": 0.0, "loft_offset_y": 0.0, "loft_angle": 0.0,
    "loft_spigot_bottom": 0.0, "loft_spigot_top": 0.0, "loft_flare": "smooth",
}


def bbox(m):
    """The bounding box of a manifold as (low, high)."""
    b = np.asarray(m.bounding_box(), dtype=float)
    return b[:3], b[3:]


def funnel(bottom, top, **kw):
    """A funnel as the core builds it, with the sizes this file does not name."""
    kw.setdefault("height", BASE["height"])
    return loft.loft(bottom, top, **kw)


def centered_square(side: float) -> np.ndarray:
    pts = np.array([[-0.5 * side, -0.5 * side], [0.5 * side, -0.5 * side],
                    [0.5 * side, 0.5 * side], [-0.5 * side, 0.5 * side]], dtype=float)
    return pts


def select_centered_squares(win, *sides):
    """Closed worksheet squares on top of one another, selected in the order they are given."""
    sheet = win.doc.sheet
    paths = []
    for side in sides:
        paths.append(sheet.add_path(centered_square(side), closed=True,
                                     layer=sheet.default_layer("cut"), src=next_src(sheet.paths)))
    win.set_mode("2d")
    win.sheet_view.set_selection(paths)
    return paths


def select_open_line(win):
    """One open worksheet shape, selected as the dialog will find it."""
    path = win.doc.sheet.add_path(np.array([[0.0, 0.0], [30.0, 0.0]], dtype=float),
                                   closed=False, layer=win.doc.sheet.default_layer("cut"),
                                   src=next_src(win.doc.sheet.paths))
    win.set_mode("2d")
    win.sheet_view.set_selection([path])
    return path


def wait_for_groups(w, count=1, seconds=20.0):
    """Wait for the funnel the window is still building in the background."""
    deadline = time.monotonic() + seconds
    while len(w.doc.groups) < count and time.monotonic() < deadline:
        _app.processEvents()
        time.sleep(0.005)


def loop_area(poly) -> float:
    """The area of a slice loop, whichever way the slicer chose to turn it."""
    return abs(float(polygon_area(np.asarray(poly, dtype=float))))


def inner_loop(polys) -> np.ndarray:
    """The loop of a slice that bounds the opening, not the one around the wall."""
    return min((np.asarray(p, dtype=float) for p in polys), key=loop_area)


def loop_distance(a, b) -> float:
    """The shortest distance between the points of two slice loops."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return float(np.min(np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)))


def loop_centroid(poly) -> np.ndarray:
    """The centre of area of a slice loop."""
    q = np.asarray(poly, dtype=float)
    x, y = q[:, 0], q[:, 1]
    n, e = np.roll(q, -1, axis=0)[:, 0], np.roll(q, -1, axis=0)[:, 1]
    cross = x * e - y * n
    twice = float(cross.sum())
    if abs(twice) <= 1e-12:
        return q.mean(axis=0)
    return np.array([float(((x + n) * cross).sum()),
                     float(((y + e) * cross).sum())], dtype=float) / (3.0 * twice)


def long_side_angle(poly) -> float:
    """The angle the long side of a slice loop makes with the x axis, as an acute angle."""
    q = np.asarray(poly, dtype=float) - np.asarray(poly, dtype=float).mean(axis=0)
    axis = np.linalg.svd(q, full_matrices=False)[2][0]
    return abs((math.degrees(math.atan2(axis[1], axis[0])) + 45.0) % 90.0 - 45.0)


def _cross_section(poly) -> mf.CrossSection:
    q = np.asarray(poly, dtype=float)
    if polygon_area(q) < 0.0:
        q = q[::-1]
    return mf.CrossSection([q])


def sym_difference_area(a, b) -> float:
    """The area that belongs to one of two slice loops but not to both."""
    ca, cb = _cross_section(a), _cross_section(b)
    union = mf.CrossSection.batch_boolean([ca, cb], mf.OpType.Add)
    shared = mf.CrossSection.batch_boolean([ca, cb], mf.OpType.Intersect)
    only = mf.CrossSection.batch_boolean([union, shared], mf.OpType.Subtract)
    return abs(float(only.area()))


def assert_open_funnel(m: mf.Manifold, height: float):
    """One valid volume that goes through from the bed to its top opening."""
    assert m.status() == mf.Error.NoError and not m.is_empty()
    assert m.genus() == 1, "the funnel does not go through from end to end"
    for z in (0.05, height - 0.05):
        assert len(m.slice(z).to_polygons()) == 2, f"the funnel is closed at z={z:g}"


def concave_l(scale: float = 1.0) -> np.ndarray:
    """A concave L of 60 by 60 mm with arms 20 mm wide, centred on the origin."""
    pts = np.array([[-30.0, -30.0], [30.0, -30.0], [30.0, -10.0],
                    [-10.0, -10.0], [-10.0, 30.0], [-30.0, 30.0]], dtype=float)
    return loft.outline("drawn", points=pts * float(scale))


# ------------------------------------------------------------------ the part

def test_the_default_funnel_is_one_open_tube():
    p = loft.plan(loft.outline("circle", diameter=BASE["bottom_diameter"]),
                  loft.outline("circle", diameter=BASE["top_diameter"]))
    m = p["manifold"]
    assert m.status() == mf.Error.NoError and not m.is_empty()
    assert m.genus() == 1, "the funnel does not go through from end to end"
    lo, hi = bbox(m)
    assert lo[2] == pytest.approx(0.0), "the funnel does not stand on the bed"
    assert hi[2] - lo[2] == pytest.approx(BASE["height"], abs=1e-6)
    assert hi[0] - lo[0] == pytest.approx(BASE["top_diameter"] + 2 * loft.WALL_DEFAULT, abs=ABS)
    assert hi[1] - lo[1] == pytest.approx(BASE["top_diameter"] + 2 * loft.WALL_DEFAULT, abs=ABS)
    probe = mf.Manifold.cylinder(BASE["height"] + 2.0, 0.2, 0.2, 16).translate((0.0, 0.0, -1.0))
    assert (m ^ probe).volume() == pytest.approx(0.0, abs=1e-6), "the bore is blocked"
    assert p["volume"] > 0.0 and p["grams"] > 0.0


def test_rectangular_ends_keep_their_shape():
    bottom = loft.outline("rect", width=30.0, height=10.0)
    top = loft.outline("rect", width=50.0, height=20.0)
    m = funnel(bottom, top, height=30.0, wall=1.0)
    lo, hi = bbox(m)
    assert hi[0] - lo[0] == pytest.approx(52.0, abs=ABS), "the top end is not as wide as asked"
    assert hi[1] - lo[1] == pytest.approx(22.0, abs=ABS), "the top end is not as deep as asked"
    assert hi[2] - lo[2] == pytest.approx(30.0, abs=1e-6)


def test_a_drawn_end_keeps_the_shape_it_was_drawn_as():
    m = funnel(loft.outline("drawn", points=centered_square(20.0)),
               loft.outline("drawn", points=centered_square(40.0)), height=30.0, wall=1.0)
    lo, hi = bbox(m)
    assert hi[0] - lo[0] == pytest.approx(42.0, abs=ABS)
    assert hi[1] - lo[1] == pytest.approx(42.0, abs=ABS)
    assert m.genus() == 1


@pytest.mark.parametrize("spigots", ((0.0, 0.0), (5.0, 0.0), (0.0, 8.0), (4.0, 6.0)))
def test_spigots_make_the_whole_funnel_taller(spigots):
    sb, st = spigots
    p = loft.plan(loft.outline("circle", diameter=20.0), loft.outline("circle", diameter=40.0),
                  height=20.0, spigot_bottom=sb, spigot_top=st)
    assert p["loft_height"] == pytest.approx(20.0)
    assert p["height"] == pytest.approx(20.0 + sb + st)
    lo, hi = bbox(p["manifold"])
    assert hi[2] - lo[2] == pytest.approx(20.0 + sb + st, abs=1e-6)


@pytest.mark.parametrize("flare", ("smooth", "linear", "SMOOTH"))
def test_the_wall_eases_or_runs_straight(flare):
    m = funnel(loft.outline("circle", diameter=20.0), loft.outline("circle", diameter=40.0),
               height=30.0, wall=1.0, flare=flare)
    assert m.status() == mf.Error.NoError and m.genus() == 1


def test_the_top_outline_can_move_and_turn():
    bottom = loft.outline("circle", diameter=20.0)
    top = loft.outline("circle", diameter=40.0)
    straight = loft.validate(bottom, top, height=30.0, wall=1.0)
    moved = loft.validate(bottom, top, height=30.0, wall=1.0, offset=(10.0, -8.0), angle=30.0)
    assert np.allclose(moved["offset"], (10.0, -8.0))
    assert moved["angle"] == pytest.approx(30.0)
    assert straight["offset"].tolist() == [0.0, 0.0]


# ------------------------------------------------------------------ the numbers

@pytest.mark.parametrize("bad", (float("nan"), float("inf"), None, "wide"))
def test_a_number_that_is_no_number_is_refused(bad):
    bottom = loft.outline("circle", diameter=20.0)
    top = loft.outline("circle", diameter=40.0)
    for key in ("height", "wall", "angle", "spigot_bottom", "spigot_top"):
        kw = {"spigot_bottom": 0.0, "spigot_top": 0.0}
        kw[key] = bad
        with pytest.raises(ValueError, match="funnel"):
            loft.validate(bottom, top, **kw)


def test_the_height_must_stand_out_from_the_bed():
    bottom = loft.outline("circle", diameter=20.0)
    top = loft.outline("circle", diameter=40.0)
    with pytest.raises(ValueError, match="positive"):
        loft.validate(bottom, top, height=0.0)
    with pytest.raises(ValueError, match="positive"):
        loft.validate(bottom, top, height=-5.0)


def test_numbers_are_clamped_to_what_prints():
    bottom = loft.outline("circle", diameter=20.0)
    top = loft.outline("circle", diameter=40.0)
    g = loft.validate(bottom, top, height=10000.0, wall=0.0, offset=(1000.0, -1000.0),
                      angle=540.0, spigot_bottom=-5.0, spigot_top=999.0)
    assert g["height"] == pytest.approx(loft.HEIGHT_MAX)
    assert g["wall"] == pytest.approx(loft.WALL_MIN)
    assert np.allclose(g["offset"], (loft.OFFSET_MAX, -loft.OFFSET_MAX))
    assert g["angle"] == pytest.approx(loft.ANGLE_MAX)
    assert g["spigot_bottom"] == pytest.approx(loft.SPIGOT_MIN)
    assert g["spigot_top"] == pytest.approx(loft.SPIGOT_MAX)


def test_the_outline_kinds_are_the_three_the_dialog_offers():
    assert loft.OUTLINE_KINDS == ("circle", "rect", "drawn")
    assert loft.outline("circle", radius=5.0).shape == (loft.POINTS, 2)
    assert loft.outline("RECT", width=2.0, height=3.0).shape == (loft.POINTS, 2)
    assert loft.outline("drawn", points=centered_square(10.0)).shape == (loft.POINTS, 2)


def test_an_outline_that_is_none_of_those_three_is_refused():
    with pytest.raises(ValueError, match="circles"):
        loft.outline("hexagon", diameter=20.0)


@pytest.mark.parametrize("kw", (
    {}, {"d": None}, {"diameter": "wide"},
))
def test_a_round_end_needs_a_real_diameter(kw):
    with pytest.raises(ValueError, match="diameter|numbers"):
        loft.outline("circle", **kw)


@pytest.mark.parametrize("kw", (
    {}, {"width": 20.0}, {"height": 20.0},
))
def test_a_rectangular_end_needs_both_of_its_sizes(kw):
    with pytest.raises(ValueError, match="width and a height"):
        loft.outline("rect", **kw)


def test_a_drawn_end_needs_a_real_shape():
    with pytest.raises(ValueError, match="three points"):
        loft.outline("drawn")
    with pytest.raises(ValueError, match="three points"):
        loft.outline("drawn", points=np.array([[0.0, 0.0], [10.0, 0.0]]))
    with pytest.raises(ValueError, match="three points"):
        loft.outline("drawn", path=None)


def test_a_drawn_end_may_not_cross_itself():
    bowtie = np.array([[0.0, 0.0], [20.0, 20.0], [20.0, 0.0], [0.0, 20.0]], dtype=float)
    with pytest.raises(ValueError, match="crosses"):
        loft.outline("drawn", points=bowtie)


def test_a_twist_that_squeezes_the_loft_to_nothing_is_a_crossing():
    circle = loft.outline("circle", diameter=20.0)
    with pytest.raises(ValueError, match="crosses"):
        loft.loft(circle, circle, height=10.0, angle=180.0)


def test_the_funnel_is_stood_on_the_end_that_prints():
    up = loft.plan(loft.outline("circle", diameter=20.0),
                   loft.outline("circle", diameter=70.0), height=30.0)
    down = loft.plan(loft.outline("circle", diameter=40.0),
                     loft.outline("circle", diameter=20.0), height=30.0)
    assert up["down"] == "top", "a steep funnel should be stood on the end that prints"
    assert down["down"] == "bottom", "a gentle funnel keeps the end the user gave it"
    assert up["steepest_angle"] <= loft.OVERHANG_LIMIT
    assert down["steepest_angle"] <= loft.OVERHANG_LIMIT


def test_the_summary_reports_the_openings_wall_and_weight():
    p = loft.plan(loft.outline("circle", diameter=20.0),
                  loft.outline("circle", diameter=40.0), height=30.0, wall=2.0)
    s = loft.summary(loft.outline("circle", diameter=20.0),
                     loft.outline("circle", diameter=40.0), height=30.0, wall=2.0)
    assert s["open_bottom"] and s["open_top"]
    assert s["height"] == pytest.approx(30.0)
    assert s["loft_height"] == pytest.approx(30.0)
    assert s["volume"] == pytest.approx(p["volume"])
    assert s["grams"] == pytest.approx(s["volume"] / 1000.0 * loft.GRAMS_PER_CM3)
    assert s["steepest_angle"] <= loft.OVERHANG_LIMIT
    assert len(loft.summary_text(s).splitlines()) == 5


def test_a_funnel_that_overhangs_whichever_way_it_stands_is_built_with_a_warning():
    bottom = loft.outline("circle", diameter=20.0)
    top = loft.outline("circle", diameter=120.0)
    p = loft.plan(bottom, top, height=10.0, spigot_bottom=8.0, spigot_top=8.0)
    m = p["manifold"]
    assert m.status() == mf.Error.NoError and not m.is_empty()
    assert m.genus() == 1, "the funnel does not go through from end to end"
    assert p["down"] == "top", "a funnel that needs support stands on its wider opening"
    assert p["steepest_angle"] <= loft.OVERHANG_LIMIT
    assert p["needs_support"]
    assert p["overhang_angle"] > loft.OVERHANG_LIMIT
    assert p["overhang_location"][2] == pytest.approx(13.0, abs=1.0)
    assert p["overhang_location"][2] < p["height"], "the warning is above the funnel"

    s = loft.summary(bottom, top, height=10.0, spigot_bottom=8.0, spigot_top=8.0)
    assert s["needs_support"]
    text = loft.summary_text(s)
    assert len(text.splitlines()) == 5
    assert "mm above the bed" in text
    assert f"{s['overhang_angle']:.1f}" in text


def test_a_linear_circle_funnel_holds_the_wall_area_it_should():
    bottom = loft.outline("circle", diameter=20.0)
    top = loft.outline("circle", diameter=40.0)
    h, w = 50.0, 1.6
    p = loft.plan(bottom, top, height=h, wall=w, flare="linear")
    m = p["manifold"]
    assert_open_funnel(m, p["height"])
    r1, r2 = 10.0, 20.0
    inner = math.pi * h / 3.0 * (r1 * r1 + r1 * r2 + r2 * r2)
    outer = math.pi * h / 3.0 * ((r1 + w) ** 2 + (r1 + w) * (r2 + w) + (r2 + w) ** 2)
    assert p["volume"] == pytest.approx(outer - inner, rel=0.005)
    for z, diameter in ((0.01, 20.0), (h - 0.01, 40.0)):
        polys = m.slice(z).to_polygons()
        assert len(polys) == 2
        assert loop_area(inner_loop(polys)) == pytest.approx(
            math.pi * (0.5 * diameter) ** 2, rel=0.005)


def test_a_circle_to_a_rectangle_keeps_one_wall_through_the_loft():
    bottom = loft.outline("circle", diameter=60.0)
    top = loft.outline("rect", width=80.0, height=40.0)
    p = loft.plan(bottom, top, height=60.0)
    m = p["manifold"]
    assert_open_funnel(m, p["height"])
    for z, opening in ((0.1, math.pi * 30.0 ** 2), (59.9, 80.0 * 40.0)):
        polys = m.slice(z).to_polygons()
        assert len(polys) == 2
        assert loop_area(inner_loop(polys)) == pytest.approx(opening, rel=0.005)
    for z in [0.1, *[float(v) for v in range(5, 60, 5)], 59.9]:
        polys = m.slice(z).to_polygons()
        assert len(polys) == 2, f"the loft is not a single tube at z={z:g}"
        bore, outside = sorted((np.asarray(q, dtype=float) for q in polys), key=loop_area)
        assert loop_distance(bore, outside) >= loft.WALL_DEFAULT - 0.1, \
            f"the wall closes up at z={z:g}"


def test_a_shape_to_itself_keeps_its_inner_outline_all_the_way_through():
    square = loft.outline("drawn", points=centered_square(40.0))
    m = funnel(square, square, height=45.0, wall=1.6)
    assert_open_funnel(m, 45.0)
    middle = inner_loop(m.slice(22.6).to_polygons())
    assert sym_difference_area(middle, square) < 0.005 * loop_area(square)


def test_the_top_outline_can_move_the_inner_opening_with_it():
    m = funnel(loft.outline("circle", diameter=40.0),
               loft.outline("circle", diameter=60.0),
               height=60.0, wall=1.6, offset=(10.0, -8.0), flare="linear")
    assert_open_funnel(m, 60.0)
    centre = loop_centroid(inner_loop(m.slice(59.9).to_polygons()))
    assert centre[0] == pytest.approx(10.0, abs=0.2)
    assert centre[1] == pytest.approx(-8.0, abs=0.2)


def test_a_twisted_rectangle_turns_the_top_opening():
    rect = loft.outline("rect", width=60.0, height=20.0)
    m = funnel(rect, rect, height=100.0, wall=1.6, angle=30.0, flare="linear")
    assert_open_funnel(m, 100.0)
    top = inner_loop(m.slice(99.9).to_polygons())
    assert long_side_angle(top) == pytest.approx(30.0, abs=0.5)


def test_a_wide_shallow_funnel_warns_about_the_end_it_would_have_to_stand_on():
    bottom = loft.outline("circle", diameter=20.0)
    top = loft.outline("circle", diameter=90.0)
    p = loft.plan(bottom, top, height=20.0)
    assert p["down"] == "top"
    assert p["steepest_angle"] <= loft.OVERHANG_LIMIT
    assert p["needs_support"]
    assert p["overhang_angle"] > loft.OVERHANG_LIMIT
    assert p["overhang_location"][2] == pytest.approx(10.0, abs=0.2)

    g = loft._geometry(bottom, top, 20.0, loft.WALL_DEFAULT, (0.0, 0.0), 0.0,
                       0.0, 0.0, "smooth")
    _, faces = loft._build(g, True)
    narrow_end_down = loft._overhang_faces(faces, (loft.K_OUTSIDE, loft.K_BORE))
    assert narrow_end_down["angle"] > loft.OVERHANG_LIMIT
    assert narrow_end_down["location"][2] == pytest.approx(10.0, abs=0.2)


def test_a_concave_blend_that_crosses_itself_is_refused():
    with pytest.raises(ValueError, match="crosses"):
        loft.plan(concave_l(), loft.outline("circle", diameter=60.0),
                  height=30.0, angle=100.0, flare="linear")


def test_a_concave_shape_to_a_smaller_copy_of_itself_works():
    large = concave_l()
    small = concave_l(0.8)
    p = loft.plan(large, small, height=30.0, flare="linear")
    assert_open_funnel(p["manifold"], p["height"])
    assert p["volume"] > 0.0


# ------------------------------------------------------------------ the window

@pytest.fixture()
def win(monkeypatch, tmp_path):
    """A window that starts from the funnel this part ships with, whatever a test before left."""
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    w = app_module.MainWindow()
    # what the person running the tests had is put back afterwards, not the defaults
    before = {key: getattr(w.settings, key) for key in DEFAULTS}
    for key, value in DEFAULTS.items():
        setattr(w.settings, key, value)
    w.settings.save()
    w.doc.dirty = False
    QCoreApplication.processEvents()
    yield w
    for key, value in before.items():
        setattr(w.settings, key, value)
    w.settings.save()
    w.doc.dirty = False
    w.close()


def test_the_dialog_opens_on_the_saved_round_ends(win):
    win.settings.loft_bottom_kind = "rect"
    win.settings.loft_top_diameter = 35.0
    dlg = FunnelAdapterDialog(win)
    try:
        assert dlg.bottom_kind.currentData() == "rect"
        assert dlg.top_kind.currentData() == "circle"
        assert dlg.top_diameter.value() == pytest.approx(35.0)
        assert dlg.bb.button(QDialogButtonBox.Ok).isEnabled()
        summary_shown(dlg)
        assert "mm" in dlg.info.text()
    finally:
        dlg.deleteLater()


def summary_shown(dlg, seconds=10.0):
    """Wait for the summary the dialog shows once the typing has stopped."""
    deadline = time.monotonic() + seconds
    while dlg._summary_timer.isActive() and time.monotonic() < deadline:
        _app.processEvents()
        time.sleep(0.01)
    _app.processEvents()


def test_the_dialog_shows_the_whole_summary_and_warns_when_the_funnel_needs_support(win):
    """The line under the fields is the summary of the funnel: open at both ends, the height,
    the steepest wall, the end that goes down and the plastic. A funnel that overhangs whichever
    way it stands says where, in the warning colour, and can still be made."""
    dlg = FunnelAdapterDialog(win)
    try:
        summary_shown(dlg)
        text = dlg.info.text()
        assert "Plastic" in text and "Open at both ends" in text, text
        assert "Needs support" not in text, "the funnel this part ships with prints as it is"
        assert dlg.info.styleSheet() == ""
        dlg.bottom_diameter.setValue(20.0)
        dlg.top_diameter.setValue(120.0)
        dlg.height.setValue(10.0)
        summary_shown(dlg)
        text = dlg.info.text()
        assert "Needs support" in text, text
        assert "color" in dlg.info.styleSheet(), "the warning is not in the warning colour"
        height = float(text.split(" mm above the bed")[0].rsplit(" ", 1)[-1])
        assert 0.0 < height < 10.0, "the warning names a height inside the funnel"
        assert len(text.split(" mm above the bed")[0].rsplit(" ", 1)[-1].split(".")[-1]) == 1, \
            "the height is rounded to a tenth of a millimetre"
        assert dlg.bb.button(QDialogButtonBox.Ok).isEnabled(), "a warning does not forbid it"
    finally:
        dlg.deleteLater()


def test_a_drawn_end_needs_a_closed_shape_from_the_worksheet(win):
    dlg = FunnelAdapterDialog(win)
    try:
        dlg.bottom_kind.setCurrentIndex(dlg.bottom_kind.findData("drawn"))
        assert not dlg.bb.button(QDialogButtonBox.Ok).isEnabled(), \
            "a drawn end is accepted while nothing is selected"
        assert "closed shape" in dlg.info.text().lower(), dlg.info.text()
        with pytest.raises(ValueError, match="one closed shape"):
            dlg.options()
    finally:
        dlg.deleteLater()


def test_an_open_worksheet_shape_is_not_an_outline(win):
    select_open_line(win)
    dlg = FunnelAdapterDialog(win)
    try:
        assert dlg.sheet_paths == (), "an open worksheet line counts as a closed outline"
        dlg.bottom_kind.setCurrentIndex(dlg.bottom_kind.findData("drawn"))
        assert not dlg.bb.button(QDialogButtonBox.Ok).isEnabled()
    finally:
        dlg.deleteLater()


def test_two_drawn_ends_follow_the_order_the_shapes_were_picked(win):
    bottom, top = select_centered_squares(win, 20.0, 40.0)
    dlg = FunnelAdapterDialog(win)
    try:
        dlg.bottom_kind.setCurrentIndex(dlg.bottom_kind.findData("drawn"))
        dlg.top_kind.setCurrentIndex(dlg.top_kind.findData("drawn"))
        assert dlg.bb.button(QDialogButtonBox.Ok).isEnabled(), dlg.info.text()
        options = dlg.options()
        assert options["bottom_path"] is bottom
        assert options["top_path"] is top
    finally:
        dlg.deleteLater()


def test_two_drawn_ends_need_two_closed_shapes(win):
    select_centered_squares(win, 20.0)
    dlg = FunnelAdapterDialog(win)
    try:
        dlg.bottom_kind.setCurrentIndex(dlg.bottom_kind.findData("drawn"))
        dlg.top_kind.setCurrentIndex(dlg.top_kind.findData("drawn"))
        assert not dlg.bb.button(QDialogButtonBox.Ok).isEnabled(), \
            "two drawn ends are accepted while only one shape is selected"
        with pytest.raises(ValueError, match="two closed shapes"):
            dlg.options()
    finally:
        dlg.deleteLater()


def test_the_dialog_builds_a_funnel_and_remembers_it(win, monkeypatch):
    def fill(dlg):
        dlg.wall.setValue(2.0)
        dlg.spigot_top.setValue(5.0)
        assert dlg.bb.button(QDialogButtonBox.Ok).isEnabled()
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.funnel_adapter_dialog()
    wait_for_groups(win)
    assert len(win.doc.groups) == 1, "no funnel in the model"
    group = win.doc.groups[0]
    assert group.name == "Funnel adapter", "the group is not named after the part"
    lo, hi = np.asarray(group.bbox(), dtype=float)
    assert lo[2] == pytest.approx(0.0, abs=1e-6), "the funnel does not stand on the bed"
    assert hi[2] - lo[2] == pytest.approx(55.0, abs=1e-6)
    assert hi[0] - lo[0] == pytest.approx(44.0, abs=ABS)

    saved = app_module.Settings()
    assert saved.loft_bottom_kind == "circle"
    assert saved.loft_top_kind == "circle"
    assert saved.loft_wall == pytest.approx(2.0)
    assert saved.loft_spigot_top == pytest.approx(5.0)

    win.doc.undo()
    assert not win.doc.groups, "one undo did not take the funnel away again"


def test_a_selected_worksheet_outline_becomes_the_bottom_of_the_funnel(win, monkeypatch):
    select_centered_squares(win, 30.0)

    def fill(dlg):
        dlg.bottom_kind.setCurrentIndex(dlg.bottom_kind.findData("drawn"))
        dlg.top_kind.setCurrentIndex(dlg.top_kind.findData("circle"))
        dlg.top_diameter.setValue(20.0)
        assert dlg.bb.button(QDialogButtonBox.Ok).isEnabled(), dlg.info.text()
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.funnel_adapter_dialog()
    wait_for_groups(win)
    assert len(win.doc.groups) == 1, "no funnel from the selected worksheet outline"
    m = win.doc.groups[0].ents.to_manifold()
    assert_open_funnel(m, 50.0)
    opening = inner_loop(m.slice(0.1).to_polygons())
    assert loop_area(opening) == pytest.approx(900.0, rel=0.01)

    win.doc.undo()
    assert not win.doc.groups, "one undo did not take the funnel away again"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
