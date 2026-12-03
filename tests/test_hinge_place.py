"""A print-in-place hinge placed between two faces of two parts.

`hinge_place.hinge_frame` reads the line the hinge has to turn on, and
`hinge_place.placed_hinge` puts the hinge halves of :mod:`volura.hinge` on that line. The core is
Qt-free, so it can be read straight from two face outlines: coplanar faces hinge along their seam,
faces at an angle hinge where their planes meet, and faces that cannot take a hinge are refused.

These tests check the places a hinge makes sense: a box and a lid in one plane, a panel and a flap
at 90 and 135 degrees, and the cases the command has to refuse. They also check what a print-in-place
hinge promises: the halves do not stand in one another, they can be fused into two boxes without
becoming one part, and the half that moves still misses the other one while it turns.

Run with:  python -m pytest tests/test_hinge_place.py
"""
import math
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import manifold3d as mf  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from volura import collisions, geom, hinge  # noqa: E402
from volura import hinge_place as hp  # noqa: E402

OPTS = dict(length=30.0, width=10.0, thickness=2.0, knuckles=3, clearance=0.3, pin_d=3.0)


def face(part, pts, normal):
    return hp.Face(part, [np.asarray(pts, dtype=float)], normal=np.asarray(normal, dtype=float))


def top(part, x0, x1, y0=0.0, y1=20.0, z=0.0):
    return face(part, [[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]], [0, 0, 1])


def coplanar():
    return top("a", -50.0, -1.0), top("b", 1.0, 50.0)


def right_angle():
    a = face("a", [[0, 0, 0], [50, 0, 0], [50, 20, 0], [0, 20, 0]], [0, 0, 1])
    b = face("b", [[0, 0, 0], [0, 0, -50], [0, 20, -50], [0, 20, 0]], [1, 0, 0])
    return a, b


def obtuse():
    axis = np.array([0.0, 1.0, 0.0])
    reach = np.array([-math.cos(math.radians(45)), 0.0, math.sin(math.radians(45))])
    normal = np.cross(axis, reach)
    a = face("a", [[0, 0, 0], [50, 0, 0], [50, 20, 0], [0, 20, 0]], [0, 0, 1])
    far = reach * 50.0
    b = face("b", [[0, 0, 0], far, far + [0, 20, 0], [0, 20, 0]], normal)
    return a, b


def rotate(m, deg, point, axis):
    R = geom.rotation_matrix(np.asarray(axis, dtype=float), math.radians(float(deg)))
    t = np.asarray(point, dtype=float) - R @ np.asarray(point, dtype=float)
    return m.transform(np.asarray(geom.affine(R, t), dtype=np.float64))


def box(x0, x1, y0, y1, z0, z1):
    return mf.Manifold.cube([x1 - x0, y1 - y0, z1 - z0]).translate((x0, y0, z0))


def no_collision(*solids):
    hits = collisions.collisions([(str(i), m) for i, m in enumerate(solids)])
    assert hits == [], "overlapping volume: " + str([(h["a"], h["b"], h["volume"]) for h in hits])


def valid(m, name):
    assert not m.is_empty(), f"{name} is empty"
    assert m.status() == mf.Error.NoError, f"{name} is not a valid volume"
    assert m.volume() > 0.0, f"{name} has no volume"


def assert_axis_on_planes(f):
    for side in (0, 1):
        normal = f.normal_a if side == 0 else f.normal_b
        reach = f.reach_a if side == 0 else f.reach_b
        assert abs(float(f.point @ normal)) <= 1e-7, "the hinge point is not on the face plane"
        assert abs(float(f.axis @ normal)) <= 1e-7, "the hinge axis is not in the face plane"
        assert abs(float(f.axis @ reach)) <= 1e-7, "the hinge axis is not along the face"


def assert_hinge_halves(frame, **over):
    a, b, cut_a, cut_b = hp.placed_hinge(frame, **dict(OPTS, **over))
    valid(a, "hinge half a")
    valid(b, "hinge half b")
    valid(cut_a, "cut for part a")
    valid(cut_b, "cut for part b")
    no_collision(a, b)
    return a, b, cut_a, cut_b


# ------------------------------------------------------------------ faces that can be hinged

def test_coplanar_faces_hinge_on_their_seam():
    fa, fb = coplanar()
    f = hp.hinge_frame(fa, fb)
    assert_axis_on_planes(f)
    assert np.linalg.norm(f.axis) == pytest.approx(1.0)
    assert abs(float(np.dot(f.axis, [0.0, 1.0, 0.0]))) == pytest.approx(1.0)
    assert f.point[0] == pytest.approx(0.0)
    assert f.point[2] == pytest.approx(0.0)
    assert f.angle == pytest.approx(180.0, abs=1e-6)
    assert f.span[1] - f.span[0] == pytest.approx(20.0)
    assert_hinge_halves(f)


def test_faces_at_a_right_angle_hinge_where_their_planes_meet():
    fa, fb = right_angle()
    f = hp.hinge_frame(fa, fb)
    assert_axis_on_planes(f)
    assert abs(float(np.dot(f.axis, [0.0, 1.0, 0.0]))) == pytest.approx(1.0)
    assert f.point.tolist() == pytest.approx([0.0, 0.0, 0.0], abs=1e-7)
    assert f.angle == pytest.approx(90.0, abs=1e-6)
    assert f.turn[0] == pytest.approx(0.0)
    assert f.turn[1] == pytest.approx(90.0)
    assert_hinge_halves(f)


def test_faces_at_an_obtuse_angle_have_less_room_to_open():
    fa, fb = obtuse()
    f = hp.hinge_frame(fa, fb)
    assert_axis_on_planes(f)
    assert abs(float(np.dot(f.axis, [0.0, 1.0, 0.0]))) == pytest.approx(1.0)
    assert f.angle == pytest.approx(135.0, abs=1e-6)
    assert f.turn[0] == pytest.approx(-45.0)
    assert f.turn[1] == pytest.approx(0.0)
    assert_hinge_halves(f)


def test_a_placed_hinge_turns_without_colliding_with_the_other_half():
    for factory in (coplanar, right_angle, obtuse):
        f = hp.hinge_frame(*factory())
        a, b, _, _ = assert_hinge_halves(f)
        lo, hi = f.turn
        steps = [lo, 0.5 * (lo + hi), hi] if hi - lo > 1e-6 else [lo]
        for deg in steps:
            no_collision(a, rotate(b, deg, f.point, f.axis))


def test_halves_fused_into_two_boxes_stay_two_parts():
    fa, fb = coplanar()
    f = hp.hinge_frame(fa, fb)
    a, b, cut_a, cut_b = assert_hinge_halves(f)
    part_a = (box(-50.0, -1.0, 0.0, 20.0, -5.0, 0.0) + a) - cut_a
    part_b = (box(1.0, 50.0, 0.0, 20.0, -5.0, 0.0) + b) - cut_b
    valid(part_a, "part a")
    valid(part_b, "part b")
    no_collision(part_a, part_b)
    parts = (part_a + part_b).decompose()
    assert len(parts) == 2, "the hinge fused the box and the lid into one part"
    for p in parts:
        valid(p, "part after the hinge")


def test_a_box_and_its_closed_lid_open_on_their_back_faces():
    """The use the hinge on faces is made for: a box and the lid closed on it, a hinge on their two
    back faces, which lie in one plane. Fused and cut, the lid swings open over its back edge to
    well past upright without touching the box - the two leaves only meet beyond that."""
    gap = 0.3
    fa = face("box", [[0, 40, 0], [60, 40, 0], [60, 40, 30], [0, 40, 30]], [0, 1, 0])
    fb = face("lid", [[0, 40, 30 + gap], [60, 40, 30 + gap], [60, 40, 38 + gap],
                      [0, 40, 38 + gap]], [0, 1, 0])
    f = hp.hinge_frame(fa, fb)
    assert f.angle == pytest.approx(180.0)
    a, b, cut_a, cut_b = assert_hinge_halves(f, length=40.0, width=8.0, knuckles=5)
    part_a = (box(0.0, 60.0, 0.0, 40.0, 0.0, 30.0) + a) - cut_a
    part_b = (box(0.0, 60.0, 0.0, 40.0, 30.0 + gap, 38.0 + gap) + b) - cut_b
    assert len(part_a.decompose()) == 1 and len(part_b.decompose()) == 1
    for deg in range(0, 121, 20):
        no_collision(part_a, rotate(part_b, deg, f.point, f.axis))


# ------------------------------------------------------------------ refused faces

def test_two_faces_of_one_part_are_refused():
    fa, fb = coplanar()
    fb.part = fa.part
    with pytest.raises(ValueError, match="same part"):
        hp.hinge_frame(fa, fb)


def test_a_face_without_a_normal_is_refused():
    fa, fb = coplanar()
    fa.normal = None
    with pytest.raises(ValueError, match="no normal"):
        hp.hinge_frame(fa, fb)


def test_a_face_with_a_zero_normal_is_refused():
    fa, fb = coplanar()
    fa.normal = np.zeros(3)
    with pytest.raises(ValueError, match="no normal"):
        hp.hinge_frame(fa, fb)


def test_an_empty_face_is_refused():
    fa, fb = coplanar()
    fa.loops = []
    with pytest.raises(ValueError, match="no outline"):
        hp.hinge_frame(fa, fb)


def test_a_face_without_real_coordinates_is_refused():
    fa, fb = coplanar()
    fa.loops = [np.array([[0, 0, 0], [np.nan, 10, 0], [10, 10, 0]])]
    with pytest.raises(ValueError, match="no real coordinates"):
        hp.hinge_frame(fa, fb)


def test_a_nonflat_face_is_refused():
    fa, fb = coplanar()
    fa.loops = [np.array([[0, 0, 0], [10, 0, 0], [10, 10, 1.0], [0, 10, 0]])]
    with pytest.raises(ValueError, match="not flat"):
        hp.hinge_frame(fa, fb)


def test_two_faces_in_parallel_planes_are_refused():
    fa = top("a", -50.0, -1.0, z=0.0)
    fb = top("b", 1.0, 50.0, z=5.0)
    with pytest.raises(ValueError, match="parallel planes"):
        hp.hinge_frame(fa, fb)


def test_coplanar_faces_that_are_too_far_apart_are_refused():
    fa = top("a", -50.0, -1.0)
    fb = top("b", 150.0, 200.0)
    with pytest.raises(ValueError, match="wider than a leaf"):
        hp.hinge_frame(fa, fb)


def test_coplanar_faces_without_seam_edges_are_refused():
    fa = face("a", [[0, 0, 0], [10, 0, 0], [0, 10, 0]], [0, 0, 1])
    fb = face("b", [[11, 0, 0], [21, 3, 0], [15, 12, 0]], [0, 0, 1])
    with pytest.raises(ValueError, match="no edges"):
        hp.hinge_frame(fa, fb)


def test_faces_that_do_not_come_near_the_hinge_line_are_refused():
    fa = top("a", 150.0, 170.0, y0=0.0, y1=20.0)
    fb = face("b", [[0, 0, -150.0], [0, 0, -170.0], [0, 20, -170.0], [0, 20, -150.0]], [1, 0, 0])
    with pytest.raises(ValueError, match="further away than a leaf"):
        hp.hinge_frame(fa, fb)


def test_faces_that_do_not_overlap_along_the_hinge_line_are_refused():
    fa = face("a", [[0, 0, 0], [50, 0, 0], [50, 20, 0], [0, 20, 0]], [0, 0, 1])
    fb = face("b", [[0, 30, 0], [0, 30, -50], [0, 50, -50], [0, 50, 0]], [1, 0, 0])
    with pytest.raises(ValueError, match="come past one another"):
        hp.hinge_frame(fa, fb)


def test_a_seam_shorter_than_a_printable_hinge_is_refused():
    fa = top("a", -50.0, -1.0, y0=0.0, y1=5.0)
    fb = top("b", 1.0, 50.0, y0=0.0, y1=5.0)
    f = hp.hinge_frame(fa, fb)
    with pytest.raises(ValueError, match="do not overlap enough"):
        hp.placed_hinge(f, **OPTS)


def test_a_face_without_width_along_the_hinge_is_refused():
    fa = face("a", [[0, 0, 0], [0, 50, 0], [0, 50, 0.0], [0, 0, 0.0]], [0, 0, 1])
    fb = face("b", [[0, 0, 0], [0, 50, 0], [10, 50, 0], [10, 0, 0]], [0, 0, 1])
    with pytest.raises(ValueError, match="no width"):
        hp.hinge_frame(fa, fb)


def test_sizes_that_cannot_be_printed_are_clamped_to_the_hinge_limits():
    f = hp.hinge_frame(*coplanar())
    a, b, _, _ = hp.placed_hinge(f, length=900.0, width=900.0, thickness=900.0, knuckles=99,
                                 clearance=0.0, pin_d=90.0)
    valid(a, "clamped hinge half a")
    valid(b, "clamped hinge half b")
    lo = np.asarray(a.bounding_box(), dtype=float)[:3]
    hi = np.asarray(a.bounding_box(), dtype=float)[3:]
    assert hi[1] - lo[1] <= hinge.WIDTH_MAX + 2 * hinge.MARGIN + 1e-6


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
