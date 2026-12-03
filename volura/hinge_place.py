"""A print-in-place hinge ON the model: the core of a hinge between two faces of two parts.

No Qt in this file. It reads two faces, finds the line a hinge has to turn on and builds the two
halves of the hinge where they belong, so they can be fused into the parts they hang on. The loose
hinge of :mod:`volura.hinge` prints on the bed as one piece of its own; this is the same hinge
between a box and its lid, a case and its cover, a flap on a panel: box and lid come off the
printer as one print-in-place assembly.

A **face** is read as the part it belongs to, the plane it lies in, its outline and the side its
material is on - see :class:`Face`. The **hinge axis** is the line the two face planes meet in, and
for two faces in one plane it is the line along the seam between them, in the middle of the gap.
The **hinge angle** is the angle between the two faces measured along the faces from that line.

A half of the placed hinge is the leaf of :mod:`volura.hinge` stood on its face instead of on the
bed: the plate of the leaf lies against the face, the knuckles stand on the pin axis, and the pin
runs along that axis. The axis lies *in* both face planes, so the knuckles of both halves need a
round channel in the part they turn against: that channel is what the cuts take away. The inner
corner of a leaf is relieved too, by the room the other leaf takes as the hinge turns.

The two halves are returned apart, together with the room each one needs in the other part, because
they are fused into two different groups: what carries the pin also carries its end knuckles, and
what has the hole in its knuckles turns on it with the play that was asked for.
"""
from __future__ import annotations

import math

import manifold3d as mf
import numpy as np

from . import geom, hinge
from .hinge import _clamp, _knuckles, _rod
from .i18n import tr

#: below this distance two face planes with parallel normals are one plane
PLANE_TOL = 1e-6
#: how far a face outline may stand from the hinge line and still take a leaf
FLAT_TOL = 1e-5
#: mm: the two outline edges that are closer than this are taken to touch
TOUCH_TOL = 1e-6
#: an edge shorter than this is not a seam
EDGE_TOL = 1e-7
#: relative cross product under which two outline edges are parallel
PARALLEL_EDGE = 1e-4
#: degrees: one step of the turn a leaf is swept over when the room it needs is built
SWEEP_STEP_DEG = 10.0
#: how many placed hinges can be put along one seam, and how far they may be moved along it
COUNT_MIN, COUNT_MAX = 1, 9
OFFSET_MAX = 500.0


class Face:
    """One flat face of a part, as a hinge reads it.

    `part` is whatever the caller uses to know the part again - in the model it is the id of the
    group. `loops` is the outline of the face and the holes in it, each an (n, 3) array of points
    that lie in the plane of the face. `normal` is the normal of the face as the model has it, which
    for a closed part points away from its material: the side a leaf lies on. A face without a
    normal is refused, because a hinge cannot know which way round to stand on it.
    """

    def __init__(self, part, loops, normal=None):
        self.part = part
        self.loops = [np.asarray(lp, dtype=float).reshape(-1, 3) for lp in loops if len(lp)]
        self.normal = None if normal is None else np.asarray(normal, dtype=float).reshape(3)


def face_of(ents, fid, part=None) -> Face:
    """The face `fid` of `Entities` `ents`, ready to be hinged on.

    The one place the core looks at the geometry of the model, so that the hinge itself can be read,
    built and tested without a document around it. Pass `part` to say which group the face belongs
    to; without it the entities themselves stand for the part.
    """
    return Face(part if part is not None else id(ents), ents.face_points(fid), ents.F[fid].normal)


class Frame:
    """Where the hinge goes: the axis it turns on, the two faces it hangs on and how far it runs.

    `point` and `axis` are the pin axis, `angle` is the hinge angle in degrees, `span` is the part
    of the axis the two faces have in common in the direction of the axis (measured from `point`),
    and `reach_a` and `reach_b` are how far each face reaches from the axis. `turn` is the range of
    relative rotation, in degrees from the position the model is in, for which the hinge is cut.
    """

    def __init__(self, face_a, face_b, point, axis, normal_a, normal_b, reach_a, reach_b, span,
                 angle, turn):
        self.face_a, self.face_b = face_a, face_b
        self.point = np.asarray(point, dtype=float)
        self.axis = np.asarray(axis, dtype=float)
        self.normal_a = np.asarray(normal_a, dtype=float)
        self.normal_b = np.asarray(normal_b, dtype=float)
        self.reach_a, self.reach_b = np.asarray(reach_a, dtype=float), np.asarray(reach_b, dtype=float)
        self.span = (float(span[0]), float(span[1]))
        self.angle = float(angle)
        self.turn = (float(turn[0]), float(turn[1]))

    def half_basis(self, side) -> np.ndarray:
        """The matrix of one half: X along the pin, Y over the face it lies on, Z off that face.

        The X is chosen from the face, not from the frame, so that the half is a right-handed set of
        axes. It still runs along the hinge line: it is either the frame axis or the other way round
        along it, and `_place` puts the local hinge segment on the right part of the line either
        way.
        """
        normal = self.normal_a if side == 0 else self.normal_b
        reach = self.reach_a if side == 0 else self.reach_b
        x = _unit(np.cross(np.asarray(reach, dtype=float), np.asarray(normal, dtype=float)))
        if x is None:
            raise ValueError(tr("one of the two faces has no width along the hinge."))
        return np.column_stack([x, np.asarray(reach, dtype=float), np.asarray(normal, dtype=float)])


def _unit(v):
    """`v` as a unit vector, or None when it is too short to have a direction."""
    v = np.asarray(v, dtype=float).reshape(3)
    n = float(np.linalg.norm(v))
    return None if not n > 1e-12 else v / n


def _points(face) -> np.ndarray:
    pts = [lp.reshape(-1, 3) for lp in face.loops if len(lp)]
    return np.concatenate(pts) if pts else np.zeros((0, 3), dtype=float)


def _normal(face):
    if face.normal is None:
        raise ValueError(tr("one of the two faces has no normal: a hinge cannot know "
                            "which way round to stand on it."))
    n = _unit(face.normal)
    if n is None:
        raise ValueError(tr("one of the two faces has no normal: a hinge cannot know "
                            "which way round to stand on it."))
    return n


def _flat(face, n):
    """Refuse a face whose outline does not lie in the plane its normal says."""
    pts = _points(face)
    if len(pts) < 3:
        raise ValueError(tr("one of the two faces has no outline."))
    if not np.all(np.isfinite(pts)):
        raise ValueError(tr("one of the two faces has no real coordinates."))
    if float(np.max(np.abs((pts - pts.mean(axis=0)) @ n))) > FLAT_TOL:
        raise ValueError(tr("one of the two faces is not flat."))


def _edges(loops):
    out = [np.stack([lp, np.roll(lp, -1, axis=0)], axis=1) for lp in loops if len(lp) > 1]
    return np.concatenate(out) if out else np.zeros((0, 2, 3), dtype=float)


def _near_line(pts, point, axis):
    if not len(pts):
        return math.inf
    v = np.asarray(pts, dtype=float) - np.asarray(point, dtype=float)
    return float(np.min(np.linalg.norm(v - np.outer(v @ axis, axis), axis=1)))


def _far_line(pts, point, axis):
    if not len(pts):
        return 0.0
    v = np.asarray(pts, dtype=float) - np.asarray(point, dtype=float)
    return float(np.max(np.linalg.norm(v - np.outer(v @ axis, axis), axis=1)))


def _span(pts, point, axis):
    if not len(pts):
        return -math.inf, math.inf
    s = (np.asarray(pts, dtype=float) - np.asarray(point, dtype=float)) @ axis
    return float(s.min()), float(s.max())


def _line_point(na, pa, nb, pb):
    """The point of the line where two planes meet that is nearest the origin."""
    c = float(na @ nb)
    den = 1.0 - c * c
    if den <= 1e-12:
        return None
    d1, d2 = float(na @ np.asarray(pa, dtype=float)), float(nb @ np.asarray(pb, dtype=float))
    a = (d1 - c * d2) / den
    b = (d2 - c * d1) / den
    return a * na + b * nb


def _seam_axis(face_a, face_b):
    """The line along the seam of two faces in one plane: a point on it and its direction.

    The closest parallel pair of outline edges is the seam. Edges that do not run past one another
    are answered by their closest ends, which is cheap and leaves a hinge that is too short fall
    out through the span check.
    """
    ea, eb = _edges(face_a.loops), _edges(face_b.loops)
    best = None
    for p0, p1 in ea:
        u = p1 - p0
        lu = float(np.linalg.norm(u))
        if lu <= EDGE_TOL:
            continue
        ua = u / lu
        ta0, ta1 = float(p0 @ ua), float(p1 @ ua)
        mina, maxa = min(ta0, ta1), max(ta0, ta1)
        for q0, q1 in eb:
            v = q1 - q0
            lv = float(np.linalg.norm(v))
            if lv <= EDGE_TOL or float(np.linalg.norm(np.cross(u, v))) > PARALLEL_EDGE * lu * lv:
                continue
            tb0, tb1 = float(q0 @ ua), float(q1 @ ua)
            minb, maxb = min(tb0, tb1), max(tb0, tb1)
            lo, hi = max(mina, minb), min(maxa, maxb)
            if hi + TOUCH_TOL < lo:
                pa, pb = min(((pa, pb) for pa, pb in ((p0, q0), (p0, q1), (p1, q0), (p1, q1))),
                             key=lambda pp: float(np.linalg.norm(pp[0] - pp[1])))
                overlap = 0.0
            else:
                t = 0.5 * (lo + hi)
                pa = p0 + ua * (min(max(t, mina), maxa) - ta0)
                pb = q0 + ua * (min(max(t, minb), maxb) - tb0)
                overlap = max(0.0, hi - lo)
            dist = float(np.linalg.norm(pa - pb))
            key = (0.0 if overlap > EDGE_TOL else 1.0, -overlap, dist)
            if best is None or key < best[0]:
                best = (key, 0.5 * (pa + pb), ua, dist)
    if best is None:
        raise ValueError(tr("the two faces in one plane have no edges that run past one another, "
                            "so there is no seam to hinge on."))
    _, point, axis, dist = best
    if dist > hinge.WIDTH_MAX:
        raise ValueError(tr("the two faces lie in one plane but do not come near one another: "
                            "the gap between them is wider than a leaf."))
    return point, axis


def _reach(face, n, axis, point):
    """The way over a face, seen from the hinge axis: the side of the axis the face lies on."""
    u = _unit(np.cross(n, axis))
    if u is None:
        raise ValueError(tr("one of the two faces has no width along the hinge."))
    q = (_points(face) - point) @ u
    avg = float(q.mean())
    if abs(avg) > 1e-9:
        return u if avg > 0.0 else -u
    i = int(np.argmax(np.abs(q)))
    if abs(float(q[i])) > 1e-9:
        return u if q[i] > 0.0 else -u
    raise ValueError(tr("one of the two faces has no width along the hinge."))


def _turn_range(phi):
    """The range of rotation (degrees) that keeps the hinge from cutting away a leaf.

    A hinge that is not yet flat is cut for opening to flat. A flat hinge has no room left to open:
    closing it would swing one leaf straight through the other one, and that would cut away the leaf
    that holds the hinge to its part.
    """
    pi = math.pi
    if phi >= pi - 1e-9 or phi <= -pi + 1e-9:
        return 0.0, 0.0
    if phi > 0.0:
        return 0.0, math.degrees(pi - phi)
    if phi < 0.0:
        return math.degrees(-pi - phi), 0.0
    return 0.0, math.degrees(pi)


def hinge_frame(face_a, face_b) -> Frame:
    """The line a hinge between the two faces has to turn on, and what it has to work with.

    The axis is the line the two face planes meet in when they are not parallel, and the line along
    the seam between them when they lie in one plane. The hinge angle is the angle between the two
    faces, measured from that line along the faces.

    A face that is not flat, two faces of one part, two planes that are parallel but not one plane,
    two faces that do not come near the line their planes meet in, and two faces that do not come
    past one another along that line are all refused with a word about it. A face that is narrower
    than its leaf is not refused - the leaf simply stands out over the edge of the face.
    """
    if face_a.part == face_b.part:
        raise ValueError(tr("the two faces belong to the same part: a hinge needs two parts "
                            "that turn against one another."))
    na, nb = _normal(face_a), _normal(face_b)
    _flat(face_a, na)
    _flat(face_b, nb)
    pa, pb = _points(face_a), _points(face_b)
    cross = np.cross(na, nb)
    if float(np.linalg.norm(cross)) < 1e-9:
        if abs(float((pa[0] - pb[0]) @ na)) > PLANE_TOL:
            raise ValueError(tr("the two faces lie in parallel planes that are not one plane."))
        point, axis = _seam_axis(face_a, face_b)
    else:
        axis = cross / float(np.linalg.norm(cross))
        point = _line_point(na, pa.mean(axis=0), nb, pb.mean(axis=0))
        if point is None:
            raise ValueError(tr("the two faces do not lie in planes that meet somewhere."))
    axis = _unit(np.asarray(axis, dtype=float) - na * float(np.asarray(axis, dtype=float) @ na))
    if axis is None:
        raise ValueError(tr("the two faces do not lie in planes that meet somewhere."))
    if _near_line(pa, point, axis) > hinge.WIDTH_MAX or _near_line(pb, point, axis) > hinge.WIDTH_MAX:
        raise ValueError(tr("the two faces do not come near one another: their planes meet "
                            "further away than a leaf is wide."))
    sa, sb = _span(pa, point, axis), _span(pb, point, axis)
    lo, hi = max(sa[0], sb[0]), min(sa[1], sb[1])
    if hi - lo <= 0.0:
        raise ValueError(tr("the two faces do not come past one another along that line."))
    reach_a = _reach(face_a, na, axis, point)
    reach_b = _reach(face_b, nb, axis, point)
    dot = float(np.clip(reach_a @ reach_b, -1.0, 1.0))
    angle = math.degrees(math.acos(dot))
    phi = math.atan2(float(np.cross(reach_a, reach_b) @ axis), dot)
    return Frame(face_a, face_b, point, axis, na, nb, reach_a, reach_b, (lo, hi), angle,
                 _turn_range(phi))


def _union(parts):
    parts = [p for p in parts if p is not None and not p.is_empty()]
    if not parts:
        return mf.Manifold()
    if len(parts) == 1:
        return parts[0]
    return mf.Manifold.batch_boolean(parts, mf.OpType.Add)


def _place(m, frame, side, lo, hi):
    """Put a local hinge segment of a half into the model, along the part `lo` to `hi` of the line."""
    basis = frame.half_basis(side)
    origin = np.asarray(frame.point, dtype=float).copy()
    if float(basis[:, 0] @ frame.axis) < 0.0:
        origin += float(hi) * np.asarray(frame.axis, dtype=float)
    else:
        origin += float(lo) * np.asarray(frame.axis, dtype=float)
    return m.transform(np.asarray(geom.affine(basis, origin), dtype=np.float64))


def _rotate(m, deg, point, axis):
    R = geom.rotation_matrix(np.asarray(axis, dtype=float), math.radians(float(deg)))
    origin = np.asarray(point, dtype=float)
    t = origin - R @ origin
    return m.transform(np.asarray(geom.affine(R, t), dtype=np.float64))


def _sweep(m, lo, hi, sign, point, axis):
    """Everything `m` takes up while it turns over the angle range `lo` to `hi` about the hinge line."""
    if m.is_empty():
        return m
    lo, hi = sorted((float(lo), float(hi)))
    if hi - lo <= 0.0:
        return m
    steps = max(1, int(math.ceil((hi - lo) / SWEEP_STEP_DEG)))
    made = [m]
    for i in range(1, steps + 1):
        made.append(_rotate(m, sign * (lo + (hi - lo) * i / steps), point, axis))
    return _union(made)


def _leaf_base(ln, w, t, relief):
    """The leaf plate, with its inner edge rounded away from the pin."""
    plate = mf.Manifold.cube([ln, w, t])
    if relief > 0.0:
        plate = plate - _rod(-hinge.MARGIN, ln + hinge.MARGIN, relief, relief)
    return plate


def _own_barrels(spans, r, side, margins=False):
    parts = []
    for i, (x0, x1) in enumerate(spans):
        if i % 2 == side:
            parts.append(_rod(x0 - hinge.MARGIN if margins else x0,
                              x1 + hinge.MARGIN if margins else x1, r, r))
    return _union(parts)


def _other_barrels(spans, r, side):
    parts = [_rod(x0 - hinge.MARGIN, x1 + hinge.MARGIN, r, r)
             for i, (x0, x1) in enumerate(spans) if i % 2 != side]
    return _union(parts)


def _pin(ln, rp, ch):
    if ch <= 0.0 or ln <= 2.0 * ch:
        return _rod(0.0, ln, rp, rp)
    return _union([_rod(0.0, ch, rp - ch, rp), _rod(ch, ln - ch, rp, rp),
                   _rod(ln - ch, ln, rp, rp - ch)])


def _hole(ln, rh, ch):
    if ch <= 0.0 or ln <= 2.0 * ch:
        return _rod(-hinge.MARGIN, ln + hinge.MARGIN, rh, rh)
    return _union([_rod(-hinge.MARGIN, 0.0, rh + ch, rh + ch), _rod(0.0, ch, rh + ch, rh),
                   _rod(ch, ln - ch, rh, rh), _rod(ln - ch, ln, rh, rh + ch),
                   _rod(ln, ln + hinge.MARGIN, rh + ch, rh + ch)])


def _knuckle_count(ln, c, knuckles):
    room = int((ln + c) // (hinge.KNUCKLE_MIN + c))
    n = max(hinge.KNUCKLES_MIN, min(int(knuckles), hinge.KNUCKLES_MAX, room if room % 2 else room - 1))
    if n % 2 == 0:
        n -= 1
    return max(1, n)


def placed_hinge(frame: Frame, length=40.0, width=15.0, thickness=2.0, knuckles=5, clearance=0.3,
                 pin_d=3.0, offset=0.0, count=1):
    """The two halves of a hinge placed on a frame, and the room each one needs in the other part.

    The hinge is the print-in-place hinge of :mod:`volura.hinge`, but stood up on the two faces of
    `frame` instead of lying on the bed: the pin runs along the hinge line, the leaves lie against
    the faces and the knuckles turn about the pin. The returned solids are meant to be unioned into
    the two parts; the cuts are meant to be subtracted from them afterwards, so that the two parts
    can still turn. A hinge that is smaller than the shortest one that prints, or a seam that is too
    short for it, is refused with a word about it.
    """
    lo, hi = frame.span
    if hi - lo <= 0.0:
        raise ValueError(tr("the two faces do not come past one another along that line."))
    ln = min(_clamp(length, hinge.LENGTH_MIN, hinge.LENGTH_MAX), hi - lo)
    if ln < hinge.LENGTH_MIN:
        raise ValueError(tr("the two faces do not overlap enough along the hinge for a hinge "
                            "that still prints."))
    start = lo + _clamp(offset, -OFFSET_MAX, OFFSET_MAX)
    start = max(lo, min(start, hi - ln))
    n_count = max(COUNT_MIN, min(int(count), COUNT_MAX))
    seg = ln / n_count
    while n_count > 1 and seg < hinge.LENGTH_MIN:
        n_count -= 1
        seg = ln / n_count
    if seg + 1e-9 < hinge.LENGTH_MIN:
        n_count = 1
        seg = ln

    w = _clamp(width, hinge.WIDTH_MIN, hinge.WIDTH_MAX)
    t = _clamp(thickness, hinge.THICKNESS_MIN, hinge.THICKNESS_MAX)
    c = _clamp(clearance, hinge.CLEARANCE_MIN, hinge.CLEARANCE_MAX)
    rp = 0.5 * _clamp(pin_d, hinge.PIN_MIN, hinge.PIN_MAX)
    rh = rp + c
    ro = rh + t
    ch = min(hinge.CHAMFER, 0.5 * t, 0.5 * rp)
    relief = rh + min(c, 0.5 * t)

    sol_a = sol_b = cut_a = cut_b = mf.Manifold()
    t_lo, t_hi = frame.turn
    for i in range(n_count):
        s0 = start + i * seg
        s1 = min(s0 + seg, hi)
        if s1 - s0 < 1e-9:
            break
        seg_len = s1 - s0
        spans = _knuckles(seg_len, c, _knuckle_count(seg_len, c, knuckles))
        base_a = _leaf_base(seg_len, w, t, relief)
        base_b = _leaf_base(seg_len, w, t, relief)
        if base_a.is_empty() or base_b.is_empty():
            raise ValueError(tr("the leaf is too narrow for a pin of this size."))
        base_a = _place(base_a, frame, 0, s0, s1)
        base_b = _place(base_b, frame, 1, s0, s1)
        sweep_b = _sweep(base_b, t_lo, t_hi, 1.0, frame.point, frame.axis)
        sweep_a = _sweep(base_a, t_lo, t_hi, -1.0, frame.point, frame.axis)

        a = base_a - sweep_b
        a = a - _place(_other_barrels(spans, ro + c, 0), frame, 0, s0, s1)
        a = a + _place(_own_barrels(spans, ro, 0), frame, 0, s0, s1)
        a = a - sweep_b
        a = a + _place(_pin(seg_len, rp, ch), frame, 0, s0, s1)

        b = base_b - sweep_a
        b = b - _place(_other_barrels(spans, ro + c, 1), frame, 1, s0, s1)
        b = b + _place(_own_barrels(spans, ro, 1), frame, 1, s0, s1)
        b = b - sweep_a
        b = b - _place(_hole(seg_len, rh, ch), frame, 1, s0, s1)

        if a.is_empty() or b.is_empty():
            raise ValueError(tr("the placed hinge does not become two solids."))
        if a.status() != mf.Error.NoError or b.status() != mf.Error.NoError:
            raise ValueError(tr("the placed hinge is not a valid volume."))

        cut_a = _union([cut_a, sweep_b, _place(_own_barrels(spans, ro + c, 1, True),
                                               frame, 1, s0, s1)])
        cut_b = _union([cut_b, sweep_a, _place(_own_barrels(spans, ro + c, 0, True),
                                               frame, 0, s0, s1),
                        _place(_hole(seg_len, rh, ch), frame, 0, s0, s1)])
        sol_a = _union([sol_a, a])
        sol_b = _union([sol_b, b])

    if sol_a.is_empty() or sol_b.is_empty():
        raise ValueError(tr("the placed hinge does not become two solids."))
    if sol_a.status() != mf.Error.NoError or sol_b.status() != mf.Error.NoError:
        raise ValueError(tr("the placed hinge is not a valid volume."))
    return sol_a, sol_b, cut_a, cut_b
