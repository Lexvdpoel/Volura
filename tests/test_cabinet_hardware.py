"""Hardware for a speaker cabinet: the corner protector and the foot, weighed as solids.

`cabinet_hardware.corner` gives the cap that goes over the outer corner of a box and
`cabinet_hardware.foot` the puck the cabinet stands on; both come back as one closed volume that
stands on `z = 0`. These tests weigh them against what they promise: one valid piece each, the box
really does fit between the three walls of the cap and really does keep its clearance, the walls
really are that thick and the outer corner really is rounded, all three screw holes really do go
through and really are countersunk on the outside, and the foot really has its chamfer, its hole
and its pad recess where they belong. The input that cannot be printed is taken as the nearest
input that can.

Run with:  python -m pytest tests/test_cabinet_hardware.py
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import manifold3d as mf  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from volura import cabinet_hardware  # noqa: E402

EDGE, WALL, RADIUS, CLEARANCE = 40.0, 3.0, 6.0, 0.2
SCREW, HEAD = 3.5, 7.0
FOOT_D, FOOT_H, CHAMFER, PAD = 40.0, 12.0, 2.0, 1.0
#: the little cube a point is weighed with, in mm
PROBE = 0.2
#: the sizes of a part are right to within this, mm: the rounding and the polygons are approximations
ABOUT = 0.05
#: the corner is rounded, so its bounding box is this far off `edge + wall` at most, mm
ROUNDING = 0.5

PARTS = [("corner", cabinet_hardware.corner), ("foot", cabinet_hardware.foot)]


def bbox(solid):
    """The bounding box of a manifold as (low, high), each three numpy floats."""
    x0, y0, z0, x1, y1, z1 = solid.bounding_box()
    return np.array([x0, y0, z0]), np.array([x1, y1, z1])


def sizes(solid):
    """The three sizes of the bounding box of a manifold, along x, y and z."""
    low, high = bbox(solid)
    return high - low


def plastic(solid, point, probe=PROBE):
    """How much of the little cube of `probe` millimetres around `point` is inside `solid`, in mm3."""
    cube = mf.Manifold.cube([probe] * 3, center=True).translate(tuple(point))
    return (solid ^ cube).volume()


def inside(solid, point, probe=PROBE):
    """True if the little cube around `point` is more than half in the plastic."""
    return plastic(solid, point, probe) > 0.5 * probe ** 3


def outside(solid, point, probe=PROBE):
    """True if the little cube around `point` is clear of the plastic."""
    return plastic(solid, point, probe) < 1e-9


def box_corner(edge=EDGE, wall=WALL):
    """The corner of the box the cap goes over: `edge` millimetres, its corner at (`wall`,)³."""
    return mf.Manifold.cube([edge, edge, edge]).translate((wall, wall, wall))


@pytest.mark.parametrize("name,make", PARTS, ids=[name for name, _ in PARTS])
def test_both_parts_are_one_valid_solid(name, make):
    solid = make()
    assert solid.status() == mf.Error.NoError
    assert solid.volume() > 0.0
    assert len(solid.decompose()) == 1
    low, _ = bbox(solid)
    assert low[2] == pytest.approx(0.0, abs=1e-6)


def test_corner_is_edge_plus_wall_wide():
    got = sizes(cabinet_hardware.corner(oriented=False))
    assert np.all(got <= EDGE + WALL + 1e-6)
    assert np.allclose(got, EDGE + WALL, atol=ROUNDING)


def test_oriented_is_the_same_solid_laid_on_the_bed():
    raw = cabinet_hardware.corner(oriented=False)
    laid = cabinet_hardware.corner()
    assert laid.volume() == pytest.approx(raw.volume(), rel=1e-9)
    assert bbox(laid)[1] == pytest.approx(bbox(raw)[1], abs=1e-6)


def test_the_box_fits_in_the_corner():
    cap = cabinet_hardware.corner(oriented=False)
    assert (cap ^ box_corner()).volume() < 1e-3


def test_the_wall_is_as_thick_as_it_promises():
    for clearance in (0.0, CLEARANCE, 0.8):
        cap = cabinet_hardware.corner(clearance=clearance, oriented=False)
        assert (cap ^ box_corner()).volume() < 1e-3
        # along x, away from the screw, the plastic runs from the outside to the inner face
        assert inside(cap, (WALL - clearance - 0.2, 10.0, 10.0))
        assert outside(cap, (WALL - clearance + 0.2, 10.0, 10.0))


def test_the_outer_corner_is_rounded():
    cap = cabinet_hardware.corner(oriented=False)
    assert outside(cap, (0.2, 0.2, 0.2))
    # the ball that rounds the corner touches the three faces at their middle of `radius`
    assert inside(cap, (1.0, RADIUS, RADIUS))


def test_a_corner_that_is_not_rounded_is_a_cube():
    cap = cabinet_hardware.corner(radius=0.0, oriented=False)
    assert inside(cap, (0.2, 0.2, 0.2))


def test_the_three_screw_holes_go_through():
    cap = cabinet_hardware.corner(oriented=False)
    mid = 0.5 * (EDGE + WALL)
    for axis in range(3):
        for t in np.linspace(0.4, EDGE + WALL - 0.4, 9):
            point = [mid, mid, mid]
            point[axis] = float(t)
            assert outside(cap, point), "axis %d at %.2f mm" % (axis, t)


def test_the_screw_head_sinks_into_the_outside():
    cap = cabinet_hardware.corner(oriented=False)
    mid = 0.5 * (EDGE + WALL)
    face = 0.15                       # just inside the outer face, where the head is widest
    assert outside(cap, (face, mid + HEAD / 2 - 0.5, mid))
    assert inside(cap, (face, mid + HEAD / 2 + 0.1, mid))


def test_foot_is_the_puck_it_promises():
    assert np.allclose(sizes(cabinet_hardware.foot()), [FOOT_D, FOOT_D, FOOT_H], atol=ABOUT)


def test_the_foot_hole_goes_through():
    foot = cabinet_hardware.foot()
    for z in np.linspace(0.4, FOOT_H - 0.4, 9):
        assert outside(foot, (0.0, 0.0, float(z)))


def test_the_foot_has_a_recess_for_the_pad():
    foot = cabinet_hardware.foot()
    pad_r = 0.5 * (FOOT_D - 2 * cabinet_hardware.PAD_RIM)
    # the pad side is up: the recess is a millimetre deep over most of the foot ...
    assert outside(foot, (0.5 * pad_r, 0.0, FOOT_H - 0.5))
    # ... its floor is `pad` millimetres down, and the rim is left to stand on
    assert inside(foot, (0.5 * pad_r, 0.0, FOOT_H - PAD - 0.2))
    assert inside(foot, (pad_r + 1.5, 0.0, FOOT_H - 0.5))


def test_the_chamfer_is_on_the_rim_that_meets_the_cabinet():
    foot = cabinet_hardware.foot()
    # the chamfer is on the bed: at 0.2 millimetres up it is still CHAMFER - 0.2 in from the rim
    assert inside(foot, (FOOT_D / 2 - CHAMFER - 0.5, 0.0, 0.2))
    assert outside(foot, (FOOT_D / 2 - CHAMFER + 0.5, 0.0, 0.2))
    assert inside(foot, (FOOT_D / 2 - 0.5, 0.0, CHAMFER + 0.5))


def test_the_screw_hole_is_countered_sunk_towards_the_pad():
    foot = cabinet_hardware.foot()
    floor = FOOT_H - PAD              # the floor of the recess, where the head starts to sink
    # a 90 degree countersink loses one millimetre of radius per millimetre of depth
    for drop in (0.25, 0.75):
        radius = HEAD / 2 - PAD - drop
        assert outside(foot, (radius - 0.5, 0.0, floor - drop), probe=0.1)
        assert inside(foot, (radius + 0.5, 0.0, floor - drop), probe=0.1)


@pytest.mark.parametrize("kwargs", [
    dict(),
    dict(edge_mm=10.0),
    dict(wall=6.0),
    dict(radius=0.0),
    dict(radius=40.0),
    dict(clearance=0.0),
    dict(clearance=1.5),
    dict(clearance=9.0),
    dict(head=SCREW),
    dict(head=3.0),
    dict(screw=1.0),
])
def test_a_corner_that_cannot_be_refused_is_still_one_piece(kwargs):
    solid = cabinet_hardware.corner(**kwargs)
    assert solid.status() == mf.Error.NoError
    assert solid.volume() > 0.0
    assert len(solid.decompose()) == 1
    assert bbox(solid)[0][2] == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("kwargs", [
    dict(),
    dict(diameter=10.0, height=3.0),
    dict(chamfer=0.0),
    dict(chamfer=9.0),
    dict(pad_depth=0.0),
    dict(pad_depth=-1.0),
    dict(head=SCREW),
    dict(head=3.0),
    dict(diameter=5.0),
])
def test_a_foot_that_cannot_be_refused_is_still_one_piece(kwargs):
    solid = cabinet_hardware.foot(**kwargs)
    assert solid.status() == mf.Error.NoError
    assert solid.volume() > 0.0
    assert len(solid.decompose()) == 1
    assert bbox(solid)[0][2] == pytest.approx(0.0, abs=1e-6)