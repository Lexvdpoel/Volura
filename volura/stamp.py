"""Rubber stamps for the laser: the letters standing, the background burnt away.

A stamp is the letters of a drawing - a line of text, a logo - standing proud of a plate,
with the background around them engraved away and the outline of the stamp cut. Two things
make it a stamp and not an engraving of the same letters:

- the letters are mirrored, because a stamp prints the other way round;
- the shoulder: a slope around every letter, made here of a few rings that each burn a
  little less, so the edge of a letter does not break off under the pressure of the pad.

`stamp(loops, ...)` works on the closed loops of one shape in millimetres and hands back the
parts of the job: the `"outline"` to cut, the `"background"` to burn away at full depth, the
`"shoulder"` rings and the `"letters"` themselves, which are not engraved at all but are
what the whole is made of. `mirror` and `shoulder` are the two steps of it on their own.

No Qt in this file: the offsets are manifold3d cross-sections with round joins, the ones the
laser and the mill follow, and the union of all the loops is grown at once, so two letters
that almost touch grow into one shoulder instead of two that cross.
"""
from __future__ import annotations

import math

import manifold3d as mf
import numpy as np

from .i18n import tr
from .vector2d import arc_points, polygon_area

#: mm of plate around the letters, what the dialog offers
MARGIN_MIN, MARGIN_MAX = 1.0, 20.0
#: mm, the width of a shoulder the dialog offers
SHOULDER_MIN, SHOULDER_MAX = 0.0, 3.0
#: the rings of a shoulder the dialog offers
STEPS_MIN, STEPS_MAX = 1, 10
#: per cent, the power of the background the dialog offers
POWER_MIN, POWER_MAX = 1, 100
#: mm, the corner radius of the rectangle of a stamp the dialog offers
CORNER_MIN, CORNER_MAX = 0.0, 20.0
#: the two shapes the outline of a stamp can be
SHAPES = ("rect", "contour")
#: the power of the ring nearest the letters, as a fraction of the power of the background:
#: the shoulder is a slope, and a letter breaks off at its edge when the whole shoulder
#: burns as deep as the background does
SHOULDER_LOW = 0.30
#: mm of air between the shapes a stamp is made of and the stamp itself on the worksheet
SPACING = 10.0
#: mm, the deviation an offset may keep of the true curve: a round join leaves thousands of
#: tiny segments behind, and Simplify takes the ones smaller than this away
SIMPLIFY = 1e-3
#: mm, how far a round join of an offset may cut the corner: fine enough that the shoulder of
#: a letter looks round and the letters of a stamp stay the shape they were
CURVE_TOL = 0.01


# --------------------------------------------------------------------------
#  helpers
# --------------------------------------------------------------------------

def _loop(q) -> np.ndarray:
    """One loop as a flat array of points: a path with points, or the points themselves."""
    return np.ascontiguousarray(np.asarray(getattr(q, "pts", q), dtype=float).reshape(-1, 2))


def _loops_of(loops) -> list:
    """The loops of the selection: closed, at least three points and an area of their own."""
    out = []
    for q in loops:
        p = _loop(q)
        if len(p) >= 3 and abs(polygon_area(p)) > 1e-9:
            out.append(p)
    return out


def _section(loops) -> mf.CrossSection:
    """The region a set of loops bounds, with the even-odd rule: a hole stays a hole and an
    island inside a hole is filled again, whatever the winding of the loops is."""
    made = [np.ascontiguousarray(np.asarray(q, dtype=float)) for q in loops if len(q) >= 3]
    return mf.CrossSection(made, mf.FillRule.EvenOdd) if made else mf.CrossSection()


def _inside(loops, pts) -> np.ndarray:
    """Which of the points lie inside the loops, with the even-odd rule: a hole is outside.

    The loops of a stamp of a big drawing run to thousands of points, so this works on all the
    points at once; one point at a time in Python is what makes a stamp of a logo take minutes.
    """
    pts = np.asarray(pts, dtype=float).reshape(-1, 2)
    hits = np.zeros(len(pts), dtype=np.int32)
    for loop in loops:
        p = np.asarray(loop, dtype=float)
        x, y = p[:, 0], p[:, 1]
        x2, y2 = np.roll(x, -1), np.roll(y, -1)
        across = (y[None, :] > pts[:, 1][:, None]) != (y2[None, :] > pts[:, 1][:, None])
        with np.errstate(divide="ignore", invalid="ignore"):
            edge = (x[None, :] + (pts[:, 1][:, None] - y[None, :])
                    * (x2[None, :] - x[None, :]) / (y2[None, :] - y[None, :]))
        hits += (across & (pts[:, 0][:, None] < edge)).sum(axis=1)
    return (hits % 2) == 1


def _faces(cs: mf.CrossSection) -> list:
    """The loops of a cross-section as filled faces: the outer boundary of a region counter
    clockwise and a hole in it clockwise, so a nonzero fill of them is that region again."""
    made = [np.asarray(q, dtype=float) for q in cs.to_polygons() if len(q) >= 3]
    out: list = []
    for i, poly in enumerate(made):
        others = made[:i] + made[i + 1:]
        depth = int(_inside(others, [poly[0]]).sum())
        inside = depth % 2 == 0
        q = poly if (polygon_area(poly) > 0.0) == inside else poly[::-1].copy()
        out.append(np.ascontiguousarray(q))
    return out


def _segments(r) -> int:
    """The number of segments per 360 degrees of a round join of radius `r` whose chord stays
    within `CURVE_TOL` of the circle: chord height r(1 - cos(pi/n)) <= CURVE_TOL."""
    r = max(abs(float(r)), 1e-9)
    ratio = min(1.0, max(-1.0, 1.0 - CURVE_TOL / r))
    step = 2.0 * math.acos(ratio) if ratio > -1.0 else math.pi
    return max(3, int(math.ceil(2.0 * math.pi / step)))


def _grow(loops, delta) -> mf.CrossSection:
    """The region `loops` bound, grown by `delta` millimetres with round joins.

    The union of all the loops is grown at once, so the growth of two letters that almost
    touch merges into one; a hole shrinks with it, and that is the shoulder of the inside of
    an O. Nothing when the region is too small for the offset.
    """
    cs = _section(loops)
    delta = float(delta)
    if cs.is_empty() or delta <= 1e-12:
        return cs
    try:
        return cs.offset(delta, mf.JoinType.Round, 2.0, _segments(delta))
    except Exception:                       # manifold3d sometimes rejects a jump
        return mf.CrossSection()


def _offsets(loops, width, steps) -> list:
    """The steps of a shoulder: the region grown by 0, width/steps, 2*width/steps … width,
    so `steps + 1` regions of which every pair of neighbours is one ring apart."""
    made = _loops_of(loops)
    if not made or steps < 1:
        return []
    step = float(width) / int(steps)
    return [_grow(made, k * step) for k in range(int(steps) + 1)]


def _rings(grown) -> list:
    """The area between two neighbouring grown regions of `_offsets`, as filled loops."""
    out = []
    for k in range(len(grown) - 1):
        ring = grown[k + 1] - grown[k]
        out.append([] if ring.is_empty() else _faces(ring))
    return out


def _box(loops) -> tuple:
    """The bounding box of the loops as `(lo, hi)`."""
    pts = np.vstack(loops)
    return pts.min(axis=0), pts.max(axis=0)


def _clipped(rings, plate: mf.CrossSection) -> list:
    """The rings of a shoulder that lie inside the plate: a shoulder wider than the margin of
    the stamp would otherwise burn past the edge of the stamp, and what burns outside the
    outline is scrap."""
    out = []
    for ring in rings:
        if not ring:
            out.append(ring)
            continue
        cut = mf.CrossSection.batch_boolean([_section(ring), plate], mf.OpType.Intersect)
        out.append([] if cut.is_empty() else _faces(cut))
    return out


def _rounded_rect(lo, hi, radius) -> np.ndarray:
    """A rectangle from `lo` to `hi` with its four corners rounded with `radius`, as a closed
    loop counter clockwise. A radius that does not fit halves the short side is taken as far
    as the rectangle allows, and no radius at all gives the sharp rectangle."""
    r = float(radius)
    r = min(r, 0.5 * min(float(hi[0] - lo[0]), float(hi[1] - lo[1])))
    if r <= 1e-9:
        return np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]],
                        dtype=float)
    corners = ((hi[0] - r, hi[1] - r, 0.0), (lo[0] + r, hi[1] - r, 90.0),
               (lo[0] + r, lo[1] + r, 180.0), (hi[0] - r, lo[1] + r, 270.0))
    arcs = [arc_points(np.array([cx, cy]), r, math.radians(a0), math.radians(a0 + 90.0))
            for cx, cy, a0 in corners]
    return np.ascontiguousarray(np.vstack(arcs))


# --------------------------------------------------------------------------
#  the stamp
# --------------------------------------------------------------------------

def mirror(loops) -> list:
    """The loops mirrored left and right about the vertical centre line of their bounding box.

    A stamp prints the other way round, so the letters of a stamp are turned over before
    they go on the worksheet. Every loop keeps its area and its direction: a mirror turns a
    loop the other way round, so the points come back the other order.
    """
    made = _loops_of(loops)
    if not made:
        return []
    lo, hi = _box(made)
    mid = 0.5 * (lo[0] + hi[0])
    out = []
    for q in made:
        turned = q.copy()
        turned[:, 0] = 2.0 * mid - turned[:, 0]
        out.append(np.ascontiguousarray(turned[::-1].copy()))
    return out


def shoulder(loops, width=0.8, steps=4) -> list:
    """The shoulder around the letters as `steps` rings, ring 1 the one nearest the letters.

    Ring k is the area between the letters grown by (k-1)/steps * `width` and by k/steps *
    `width`, so the whole shoulder is `width` millimetres wide and every ring is one step of
    that slope. A ring is a list of closed loops - the outer boundary of every piece of it
    and its holes - to be filled; a ring that has nowhere to grow is empty, and a shoulder of
    nothing at all is `steps` empty rings.
    """
    return _rings(_offsets(loops, width, steps))


def ring_powers(power, steps) -> list:
    """The power of every ring of the shoulder, ring 1 first, as per cent of the maximum.

    The ring nearest the letters burns with the least - `SHOULDER_LOW` of the power of the
    background - and the power rises evenly towards the background, so the shoulder is a
    slope and not a step: ring 1 at exactly that low, every next ring one step higher.
    """
    power = float(power)
    steps = max(1, int(steps))
    rise = 1.0 - SHOULDER_LOW
    return [round(power * (SHOULDER_LOW + rise * k / steps), 3) for k in range(steps)]


def stamp(loops, margin=3.0, shoulder_w=0.8, steps=4, mirror_it=True, shape="rect",
          radius=2.0) -> dict:
    """The parts of a rubber stamp of the closed loops `loops`, in millimetres.

    `margin` is the millimetres of plate around the letters, `shoulder_w` the width of the
    shoulder in millimetres, `steps` the rings it is made of, `mirror_it` turns the letters
    over, `shape` is the outline of the stamp - a `"rect"` angle with the corner `radius`, or
    a `"contour"` that follows the letters - and the result is:

    - `"outline"`: the loops to cut, `margin` millimetres from the letters;
    - `"background"`: the loops to burn away at full depth, inside the outline and outside
      the letters grown by the whole shoulder;
    - `"shoulder"`: the rings of `shoulder`, ring 1 nearest the letters;
    - `"letters"`: the letters themselves, which stand and are not engraved.

    The four parts cover the outline without overlapping: the background, the rings and the
    letters together are everything inside the outline that is not another of them, and a
    shoulder wider than the margin stays inside the outline instead of burning past it.
    """
    made = _loops_of(loops)
    if not made:
        raise ValueError(tr("There is no closed shape to make a stamp of."))
    margin = float(margin)
    if not MARGIN_MIN <= margin <= MARGIN_MAX:
        raise ValueError(tr("The margin around the letters must be between {lo} and {hi} mm.")
                         .format(lo=f"{MARGIN_MIN:g}", hi=f"{MARGIN_MAX:g}"))
    shoulder_w = float(shoulder_w)
    if not SHOULDER_MIN <= shoulder_w <= SHOULDER_MAX:
        raise ValueError(tr("The shoulder is between {lo} and {hi} millimetres wide.")
                         .format(lo=f"{SHOULDER_MIN:g}", hi=f"{SHOULDER_MAX:g}"))
    steps = int(steps)
    if not STEPS_MIN <= steps <= STEPS_MAX:
        raise ValueError(tr("A shoulder has between {lo} and {hi} steps.")
                         .format(lo=STEPS_MIN, hi=STEPS_MAX))
    shape = str(shape)
    if shape not in SHAPES:
        raise ValueError(tr("The outline of a stamp is a rectangle or it follows the letters."))
    letters = mirror(made) if mirror_it else made
    grown = _offsets(letters, shoulder_w, steps)
    if shape == "rect":
        lo, hi = _box(letters)
        outline = [_rounded_rect(lo - margin, hi + margin, radius)]
    else:
        cs = _grow(letters, margin).simplify(SIMPLIFY)
        # only the outer boundaries: the inside of an O wider than the margin is plate to
        # burn away, not a hole to cut through the stamp
        outline = [] if cs.is_empty() else [q for q in _faces(cs) if polygon_area(q) > 0.0]
    # the background: the outline with the letters grown by the whole shoulder taken out of
    # it, so a hole of the letters that is wider than the shoulder stays background too, and
    # nothing is left outside the outline when the shoulder is wider than the margin
    plate = _section(outline)
    deep = _section([q for q in (grown[-1].to_polygons() if grown else ()) if len(q) >= 3])
    return {"outline": outline,
            "background": _faces(plate - deep),
            "shoulder": _clipped(_rings(grown), plate),
            "letters": letters}