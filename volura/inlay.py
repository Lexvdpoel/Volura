"""Inlay work: a pocket and a plug that fit each other, from one closed shape.

An inlay lets a shape of one board into a board of its own: a POCKET is milled into the
base board and a PLUG of the same shape is let into it from an inlay board, with a little
gap so that the two still fit after machining. The trouble is that a round cutter cannot
make a sharp corner, and the two machines round the corners of a shape in different ways.

The geometry (flat-bottom inlay, end mill of diameter d, radius r = d/2):

- A pocket milled with a round cutter removes open_r(shape): erode by r and then dilate by
  r. Its convex corners come out rounded with radius r, its concave corners stay sharp.
- A plug milled as an outside contour keeps close_r(shape): dilate by r and then erode by
  r. Its concave corners come out rounded with radius r, its convex corners stay sharp.
- So a pocket and a plug cut from the same outline do not fit. Both are therefore made from
  one profile F = close_r(open_r(shape)), which has every corner rounded with radius r and
  which both machines can make exactly. The pocket is the pocket operation on F; the plug is
  the outside contour on F, inset by the gap.

The plug is drawn mirrored in X: it is cut face down from the inlay board and flipped into
the pocket, and it is put on the worksheet to the right of the pocket with a little space
between the two. Its depth is the depth of the pocket plus `PLUG_STAND`, so the plug stands
proud of the board and can be sanded flush.

`inlay(loops, tool_d, gap=0.1, depth=3.0)` does that with the closed loops of one shape in
millimetres (a loop is an (N, 2) array; a hole is a loop inside another one) and returns
{"profile", "pocket", "plug", "lost_area"}: the loops of F, the loops of the pocket (F
itself, the machine moves them inwards by the cutter radius on its own), the loops of the
mirrored and placed plug, and the area in mm^2 that the cutter rounds away
(area(shape) - area(F)), so a dialog can say how much detail is lost. The depth is not part
of the geometry of a flat-bottom inlay; it is checked here and used for the layers.

No Qt in this file: the offsets are manifold3d cross-sections with round joins, exactly the
ones the mill follows, flattened finely enough (deviation at most `CURVE_TOL`).
"""
from __future__ import annotations

import math

import manifold3d as mf
import numpy as np

from .i18n import tr
from .vector2d import _point_in_poly, polygon_area

#: the deviation of a circular segment of an offset from the true circle, in mm. Fine,
#: because the profile goes through four offsets and every one of them rounds a little:
#: at 0.002 the pocket and the plug no longer agree to a hundredth of a square millimetre.
CURVE_TOL = 1e-4
#: the space between the pocket and the plug on the worksheet, in mm
SPACING = 10.0
#: how much proud of the pocket the plug stands, so it can be sanded flush, in mm
PLUG_STAND = 0.5


# --------------------------------------------------------------------------
#  helpers
# --------------------------------------------------------------------------

def _segments(r) -> int:
    """The number of segments per 360 degrees of a round join of radius `r` whose chord
    stays within `CURVE_TOL` of the circle: chord height r(1 - cos(pi/n)) <= CURVE_TOL."""
    r = max(abs(float(r)), 1e-9)
    ratio = min(1.0, max(-1.0, 1.0 - CURVE_TOL / r))
    step = 2.0 * math.acos(ratio) if ratio > -1.0 else math.pi
    return max(3, int(math.ceil(2.0 * math.pi / step)))


def _section(loops):
    """The cross-section of the loops (a hole inside another loop is a hole), or None.

    EvenOdd, so the winding of the loops does not matter: what the worksheet, the 3D sheet
    and the export all use.
    """
    made = []
    for loop in loops or ():
        q = np.asarray(loop, dtype=float).reshape(-1, 2)
        if len(q) >= 3:
            made.append(np.ascontiguousarray(q))
    if not made:
        return None
    try:
        return mf.CrossSection(made, mf.FillRule.EvenOdd)
    except Exception:                       # manifold3d rejects a loop it cannot read
        return None


def _orient(loops) -> list[np.ndarray]:
    """The loops as faces: outer boundaries counter-clockwise, holes clockwise.

    That is the way `vector2d.regions` returns them, and then
    `sum(polygon_area(loop) for loop in shape)` is the area of the shape.
    """
    made = [np.asarray(q, dtype=float) for q in loops if len(np.asarray(q)) >= 3]
    out: list[np.ndarray] = []
    for i, poly in enumerate(made):
        depth = sum(1 for j, other in enumerate(made)
                    if j != i and _point_in_poly(other, poly[0]))
        inside = depth % 2 == 0
        area = polygon_area(poly)
        q = poly if (area > 0.0) == inside else poly[::-1].copy()
        out.append(np.ascontiguousarray(q))
    return out


def loops_of(cs) -> list[np.ndarray]:
    """The loops of a cross-section, outer boundaries counter-clockwise and holes clockwise."""
    made = []
    for part in cs.decompose():
        made.extend(q for q in part.to_polygons() if len(q) >= 3)
    return _orient(made)


def offset(loops, delta) -> list[np.ndarray]:
    """The loops of the shape of `loops`, moved `delta` millimetres sideways.

    Round joins, because a mill turns; a shape that is too small for the offset gives
    nothing back.
    """
    delta = float(delta)
    cs = _section(loops)
    if cs is None or abs(delta) < 1e-12:
        return _orient([q for q in loops or ()])
    try:
        made = cs.offset(delta, mf.JoinType.Round, 2.0, _segments(delta))
    except Exception:                       # manifold3d sometimes rejects a jump
        return []
    return [] if made.is_empty() else loops_of(made)


def open_r(loops, r) -> list[np.ndarray]:
    """Erode by r and dilate by r again: what a pocket of a round cutter leaves.

    Every convex corner of the result is rounded with radius r; concave corners stay sharp.
    """
    return offset(offset(loops, -abs(float(r))), abs(float(r)))


def close_r(loops, r) -> list[np.ndarray]:
    """Dilate by r and erode by r again: what an outside contour of a round cutter keeps.

    Every concave corner of the result is rounded with radius r; convex corners stay sharp.
    """
    return offset(offset(loops, abs(float(r))), -abs(float(r)))


def area_of(loops) -> float:
    """The area in mm^2 that the closed loops enclose (holes taken out)."""
    cs = _section(loops)
    return 0.0 if cs is None else float(cs.area())


def bbox(loops):
    """(xmin, ymin, xmax, ymax) of the loops, or None when there is nothing."""
    pts = [np.asarray(q, dtype=float) for q in loops if len(np.asarray(q)) >= 1]
    if not pts:
        return None
    whole = np.vstack(pts)
    lo, hi = whole.min(axis=0), whole.max(axis=0)
    return float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])


# --------------------------------------------------------------------------
#  the inlay
# --------------------------------------------------------------------------

def inlay(loops, tool_d, gap=0.1, depth=3.0) -> dict:
    """The pocket and the plug of one closed shape, with the gap between them.

    `loops` are the closed loops of the shape in millimetres, `tool_d` the diameter of the
    round cutter, `gap` the space between the plug and the pocket and `depth` how deep the
    pocket goes. See the module docstring for why both come from one profile F.

    The plug is mirrored in X (it is cut face down and flipped into the pocket) and put to
    the right of the pocket with `SPACING` millimetres between the two, centred in Y.
    `lost_area` is the area in mm^2 where the profile differs from the shape:
    what the cutter rounds off plus what it leaves standing in the corners of holes.
    """
    tool_d = float(tool_d)
    if tool_d <= 0.0:
        raise ValueError(tr("The cutter diameter must be greater than zero."))
    gap = float(gap)
    if gap < 0.0:
        raise ValueError(tr("The gap cannot be negative."))
    depth = float(depth)
    if depth <= 0.0:
        raise ValueError(tr("The depth must be greater than zero."))
    r = 0.5 * tool_d
    shape = _section(loops)
    if shape is None or shape.is_empty():
        raise ValueError(tr("There is no closed shape to make an inlay of."))
    before = float(shape.area())
    profile = close_r(open_r(_orient([q for q in loops if len(np.asarray(q)) >= 3]), r), r)
    if not profile:
        raise ValueError(tr("The shape is too narrow for this cutter: there is nothing left "
                            "to mill."))
    plug = offset(profile, -gap) if gap > 0.0 else [q.copy() for q in profile]
    if not plug:
        raise ValueError(tr("The gap is too large for this shape: nothing is left of the plug."))
    return {"profile": profile,
            "pocket": [q.copy() for q in profile],
            "plug": _beside(plug, profile, SPACING),
            "lost_area": _changed(shape, profile, before)}


def _changed(shape, profile, before) -> float:
    """The area in mm^2 where the profile differs from the shape.

    Not area(shape) - area(F): the material the cutter rounds off at the outer corners and
    the material it leaves standing in the corners of a hole (the counter of an A) would
    cancel out. The two parts of the symmetric difference are added instead.
    """
    f = _section(profile)
    if f is None:
        return max(0.0, before)
    return float((shape - f).area()) + float((f - shape).area())


def _beside(plug, pocket, spacing=SPACING) -> list[np.ndarray]:
    """The plug mirrored in X and put to the right of the pocket, `spacing` millimetres clear.

    Mirrored because the plug is cut face down from the inlay board and flipped into the
    pocket; the two are then centred on each other in Y.
    """
    made = []
    for q in plug:
        mirror = np.asarray(q, dtype=float).copy()
        mirror[:, 0] = -mirror[:, 0]
        made.append(mirror)
    made = _orient(made)
    box = bbox(pocket)
    mine = bbox(made)
    if box is None or mine is None:
        return made
    dx = box[2] + float(spacing) - mine[0]
    dy = 0.5 * (box[1] + box[3]) - 0.5 * (mine[1] + mine[3])
    off = np.array([dx, dy])
    return [np.ascontiguousarray(q + off) for q in made]