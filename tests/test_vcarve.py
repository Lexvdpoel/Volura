"""V-carving on the worksheet: the depth of the cut follows the width of the shape.

`volura/vcarve.py` walks the region of the closed paths of a layer inward, step by
step, and gives every inset loop the Z at which a V-bit of its angle touches the
original outline there: shallow to deep, from the outside in, with a flat pocket
where the shape is wider than the cone at the maximum depth. `gcode_mill.grbl_mill`
writes those loops as G-code between the holes and the pockets, with no cutter
compensation, because the loops are the centre of the bit already.

Run with:  python -m pytest tests/test_vcarve.py
"""
import math
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from volura import fonts  # noqa: E402
from volura.gcode_mill import MILL_ORDER, grbl_mill, mill_estimate  # noqa: E402
from volura.vector2d import (Drawing, Layer, VPath, default_params,  # noqa: E402
                             layer_param)
from volura.vcarve import vcarve_paths  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])


# ------------------------------------------------------------------ helpers

def rect(w, h, x=0.0, y=0.0) -> VPath:
    return VPath(np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=float),
                 True, "V", True, "nonzero", 1)


def circle(cx, cy, r, n=96, ccw=True) -> VPath:
    t = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    pts = np.column_stack([cx + r * np.cos(t), cy + r * np.sin(t)])
    return VPath(pts if ccw else pts[::-1].copy(), True, "V", True, "nonzero", 1)


def dist_to_rect(q, w, h) -> float:
    """How far a point lies from the boundary of a rectangle at the origin."""
    return min(q[0], w - q[0], q[1], h - q[1])


def point_in_poly(poly, q) -> bool:
    x, y = float(q[0]), float(q[1])
    inside = False
    n = len(poly)
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[(i + 1) % n]
        if (yi > y) != (yj > y):
            if x < xi + (y - yi) * (xj - xi) / (yj - yi):
                inside = not inside
    return inside


# ------------------------------------------------------------------ the depth of the passes

def test_the_deepest_pass_of_a_bar_lands_on_its_centre_line():
    """A 4 mm wide bar with a 90° bit: the groove ends 2 mm down, half the width."""
    paths = vcarve_paths([rect(20, 4)], angle=90.0, max_depth=5.0)
    assert paths, "a bar is carved"
    assert min(z for _pts, z in paths) == pytest.approx(-2.0, abs=0.05)


def test_every_pass_lies_at_the_inset_its_depth_asks_for():
    """At depth z the centre of the bit runs |z| tan(45°) inside the outline."""
    paths = vcarve_paths([rect(20, 4)], angle=90.0, max_depth=5.0)
    for pts, z in paths:
        r = abs(z) * math.tan(math.radians(90.0) / 2.0)
        for q in np.asarray(pts, dtype=float):
            assert dist_to_rect(q, 20.0, 4.0) == pytest.approx(r, abs=0.02)


def test_the_passes_run_from_the_outside_in_and_shallow_to_deep():
    paths = vcarve_paths([rect(20, 4)], angle=90.0, max_depth=5.0)
    assert paths[0][1] == pytest.approx(0.0), "the first pass scores the outline"
    zs = [z for _pts, z in paths]
    assert all(a >= b for a, b in zip(zs, zs[1:])), "never deeper first"


def test_a_square_wider_than_the_cone_ends_flat_at_the_max_depth():
    """A 40 mm square with a 60° bit at 2 mm: the passes stop at -2 and the middle
    is cleared flat, so some path at -2 crosses the centre."""
    paths = vcarve_paths([rect(40, 40)], angle=60.0, max_depth=2.0)
    assert min(z for _pts, z in paths) == pytest.approx(-2.0, abs=1e-6)
    deep = [pts for pts, z in paths if z == -2.0]
    assert deep, "the flat bottom is written"
    assert any(point_in_poly(p, (20.0, 20.0)) for p in deep), "the middle is cleared"


def test_a_ring_is_carved_between_its_two_circles():
    """Outer r 10, inner r 6: nothing outside the ring, and the deepest point at the
    middle radius 8, at the depth of the centre line, clipped by the max depth."""
    ring = [circle(0, 0, 10), circle(0, 0, 6, ccw=False)]
    paths = vcarve_paths(ring, angle=60.0, max_depth=5.0)
    want = -2.0 / math.tan(math.radians(30.0))
    assert min(z for _pts, z in paths) == pytest.approx(want, abs=0.01)
    for pts, _z in paths:
        for q in np.asarray(pts, dtype=float):
            r = float(np.hypot(*q))
            assert 6.0 - 1e-6 <= r <= 10.0 + 1e-6, "carved between the two circles only"
    deepest = min(z for _pts, z in paths)
    mid = [q for pts, z in paths if z == deepest for q in np.asarray(pts, dtype=float)]
    radii = [float(np.hypot(*q)) for q in mid]
    assert max(abs(r - 8.0) for r in radii) < 0.1, "the middle radius 8"
    clipped = vcarve_paths(ring, angle=60.0, max_depth=2.0)
    assert min(z for _pts, z in clipped) == pytest.approx(-2.0, abs=1e-6)


def test_a_letter_from_the_font_engine_carves():
    if not fonts.has_fonts():
        pytest.skip("this system has no fonts, so there are no letters to test")
    loops = fonts.text_loops("R", height=10.0)          # R has a hole
    assert loops, "the font engine gave a letter"
    paths = vcarve_paths([VPath(L, True, "V", True, "nonzero", 1) for L in loops],
                         angle=60.0, max_depth=2.0)
    assert paths, "the letter is carved"
    for pts, z in paths:
        assert -2.0 - 1e-9 <= z <= 0.0
        assert np.asarray(pts, dtype=float).shape[1] == 2 and len(pts) >= 3


def test_a_flat_tip_lifts_every_depth():
    """tip_d 0.5 at 90° lifts every depth by 0.25 / tan(45°): the tip stands on the
    outline at the surface instead of in its middle."""
    flat = vcarve_paths([rect(20, 4)], angle=90.0, max_depth=5.0)
    tip = vcarve_paths([rect(20, 4)], angle=90.0, max_depth=5.0, tip_d=0.5)
    assert tip[0][1] == pytest.approx(0.0, abs=1e-6)
    assert (min(z for _p, z in flat) - min(z for _p, z in tip)
            == pytest.approx(-0.25 / math.tan(math.radians(45.0)), abs=1e-3))


# ------------------------------------------------------------------ the input it refuses

@pytest.mark.parametrize("kw", [{"angle": 10.0}, {"angle": 160.0},
                                {"max_depth": 0.0}, {"max_depth": -1.0}, {"tip_d": -0.5}])
def test_a_choice_that_cannot_cut_is_refused(kw):
    with pytest.raises(ValueError):
        vcarve_paths([rect(20, 4)], angle=kw.get("angle", 60.0),
                     max_depth=kw.get("max_depth", 3.0), tip_d=kw.get("tip_d", 0.0))


def test_what_is_not_a_closed_shape_is_not_carved():
    assert vcarve_paths([]) == []
    open_line = VPath(np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]]), False, "V")
    assert vcarve_paths([open_line]) == []


# ------------------------------------------------------------------ the G-code

def vcarve_drawing(**params) -> Drawing:
    d = Drawing.new_sheet()
    lay = d.ensure_layer("V", "#ff00ff", "vcarve")
    lay.params.update({"angle": 90.0, "depth": 5.0, **params})
    d.add_path(rect(20, 4).pts, closed=True, layer="V", src=1, filled=True)
    return d


def test_a_vcarve_layer_writes_its_loops_at_their_depths():
    d = vcarve_drawing()
    text = grbl_mill(d, safe_z=5.0)
    lines = text.splitlines()
    made = {round(z, 3) for _pts, z in vcarve_paths([rect(20, 4)], angle=90.0, max_depth=5.0)}
    written = {w for w in (float(line.split("Z")[1].split()[0])
                           for line in lines if line.startswith("G1 Z"))}
    assert written == made
    assert "M3 S16000" in lines and lines[lines.index("M3 S16000") + 1] == "G4 P2"
    assert lines[4] == "G0 Z5.000" and lines[-3:] == ["G0 Z5.000", "M5", "G0 X0 Y0"]
    assert any(line.startswith("G1 X") and line.endswith("F600") for line in lines)


def test_the_vcarve_comes_after_the_holes_and_before_the_pockets():
    assert MILL_ORDER == ("drill", "vcarve", "pocket", "mill_inside", "mill_outside")
    d = Drawing.new_sheet()
    for name, op, pts in (("D", "drill", circle(5, 5, 2)),
                          ("V", "vcarve", rect(20, 4)),
                          ("P", "pocket", rect(60, 20)),
                          ("M", "mill_outside", rect(90, 20))):
        d.ensure_layer(name, "#000000", op)
        d.add_path(pts.pts, closed=True, layer=name, src=1, filled=True)
    lines = grbl_mill(d).splitlines()
    where = {name: next(i for i, line in enumerate(lines)
                        if line == f"; layer {name}") for name in ("D", "V", "P", "M")}
    assert where["D"] < where["V"] < where["P"] < where["M"]


def test_the_estimate_counts_the_vcarve():
    info = mill_estimate(vcarve_drawing())
    assert info["cut_mm"] > 0.0 and info["seconds"] > 0.0


# ------------------------------------------------------------------ the layer and its settings

def test_an_old_layer_without_settings_uses_the_defaults():
    lay = Layer("V", "#ff00ff", "vcarve", params={})
    assert layer_param(lay, "angle") == 60.0
    assert layer_param(lay, "depth") == 3.0
    assert layer_param(lay, "tip_d") == 0.0
    assert layer_param(lay, "feed") == 600.0
    assert layer_param(lay, "plunge") == 200.0
    assert layer_param(lay, "rpm") == 16000.0
    assert default_params("vcarve") == {"angle": 60.0, "depth": 3.0, "tip_d": 0.0,
                                        "feed": 600.0, "plunge": 200.0, "rpm": 16000}


def test_the_layer_settings_ask_for_the_angle_and_the_tip():
    from volura.panels import LayerParamsDialog
    dlg = LayerParamsDialog(Layer("V", "#ff00ff", "vcarve"))
    assert "angle" in dlg.fields and "tip_d" in dlg.fields
    assert "tool_d" not in dlg.fields, "a V-carve has no cutter diameter of its own"
    values = dlg.values()
    assert values["angle"] == 60.0 and values["tip_d"] == 0.0
    assert values["depth"] == 3.0 and values["feed"] == 600.0


def test_a_vcarve_layer_keeps_its_settings_in_a_file():
    d = Drawing.new_sheet()
    lay = d.ensure_layer("V", "#ff00ff", "vcarve")
    lay.params["angle"] = 120.0
    back = Drawing.from_json(d.to_json())
    again = back.layers["V"]
    assert again.op == "vcarve"
    assert layer_param(again, "angle") == 120.0
    assert layer_param(again, "tip_d") == 0.0