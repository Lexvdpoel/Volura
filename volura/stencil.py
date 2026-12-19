"""Stencils for the laser and the mill: the letters cut out, the islands held by bridges.

A stencil is the other way round to a part: the CUT is the shape of the letter and the
plate is what stays. The outline of a letter (nesting depth 0) is cut clean through, the
plate around it stays, and the hole of that letter - the middle of an O, A, B, D, P, R, 0,
4, 6, 8 or 9 - is an island of plate with nothing holding it: it drops out of the sheet in
the middle of the job. A bridge is a strip of plate across the cut that joins such an
island to the plate around it, so the stencil comes off the machine in one piece.

`stencil` works on point loops in millimetres and has no Qt in it: the loops of one shape
or of a whole line of text become the region to cut with the even-odd rule, every hole of
that region is an island, and the islands get `count` bridges of `bridge` millimetres at
`angle` degrees. `stencil_plan` does the same and hands back the report: how many islands
got bridges, which islands were too small and are left to fall out, and whether the plate
really came out in one piece.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import manifold3d as mf
import numpy as np

from .i18n import tr, trn
from .vector2d import polygon_area

#: mm, the width of a bridge the dialog offers
BRIDGE_MIN, BRIDGE_MAX = 0.3, 10.0
#: bridges per island the dialog offers
COUNT_MIN, COUNT_MAX = 1, 4
#: mm², the largest smallest island the dialog offers
ISLAND_MAX = 20.0

#: mm of plate around the drawing, for the check that nothing falls out
PLATE_MARGIN = 10.0
#: mm a bridge may reach past the letter it belongs to and past the cut around it
REACH = 1.0
#: mm along a bridge where the first edge of the cut is looked for
EDGE = 1e-6
#: mm, further than any sheet: the start of a ray that crosses a whole letter
FAR = 1.0e6
#: the angles a bridge turns to when the first one leaves an island loose
TURNS = (90.0, 45.0)


@dataclass
class StencilReport:
    """What `stencil_plan` found and did with it.

    `loops` are the closed loops to cut, `bridged` the islands that got bridges and
    `too_small` the loops of the islands that are smaller than `min_island` and are left
    to fall out. `pieces` is the number of pieces the plate came out in and `connected`
    says whether that is all right: one piece for the sheet itself, plus one for every
    island that was left to fall out.
    """

    loops: list = field(default_factory=list)
    bridged: int = 0
    too_small: list = field(default_factory=list)
    angle: float = 90.0
    pieces: int = 1
    connected: bool = True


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


def _section(loops, rule=mf.FillRule.EvenOdd) -> mf.CrossSection:
    """The region a set of loops bounds. With the even-odd rule a hole stays a hole and an
    island inside a hole is filled again, at every depth; the bridges are united with the
    non-zero rule so that two that overlap stay one piece of plate."""
    return mf.CrossSection(list(loops), rule)


def _box(loops, margin=0.0):
    """The bounding box of the loops, grown by `margin` on every side."""
    pts = np.vstack(loops)
    return pts.min(axis=0) - margin, pts.max(axis=0) + margin


def _rect(lo, hi) -> np.ndarray:
    """A closed rectangle as a loop, counter clockwise."""
    return np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]],
                    dtype=float)


def _area(loop) -> float:
    return abs(polygon_area(loop))


def _centroid(loop) -> np.ndarray:
    """The middle of the area of a closed loop, not the mean of its points."""
    p = np.asarray(loop, dtype=float)
    x, y = p[:, 0], p[:, 1]
    cross = x * np.roll(y, -1) - np.roll(x, -1) * y
    a = 0.5 * float(cross.sum())
    if abs(a) < 1e-12:
        return p.mean(axis=0)
    return np.array([float(((x + np.roll(x, -1)) * cross).sum()) / (6.0 * a),
                     float(((y + np.roll(y, -1)) * cross).sum()) / (6.0 * a)])


def _crossings(loop, p0, d) -> np.ndarray:
    """Where the ray `p0 + t*d` (t > 0) meets the edges of a closed loop, as distances."""
    a, b = loop, np.roll(loop, -1, axis=0)
    e = b - a
    den = d[0] * e[:, 1] - d[1] * e[:, 0]
    keep = np.abs(den) > 1e-12
    if not keep.any():
        return np.empty(0)
    r = a[keep] - p0
    t = (r[:, 0] * e[keep, 1] - r[:, 1] * e[keep, 0]) / den[keep]
    s = (r[:, 0] * d[1] - r[:, 1] * d[0]) / den[keep]
    return t[(s >= 0.0) & (s <= 1.0) & (t > EDGE)]


def _first_edge(loops, p0, d):
    """How far the ray from `p0` in direction `d` runs before it meets the first edge.

    The ray starts just outside an island, so that first edge is where the cut around the
    island ends: a bridge that reaches it has crossed the cut. None when the ray meets no
    edge at all and runs out of the letter.
    """
    best = None
    for loop in loops:
        t = _crossings(loop, p0, d)
        if len(t) and (best is None or float(t.min()) < best):
            best = float(t.min())
    return best


# --------------------------------------------------------------------------
#  the islands: the plate the cut would set free
# --------------------------------------------------------------------------

def _plate(cs: mf.CrossSection, box) -> list:
    """The pieces of plate: a rectangle around the drawing with the cut taken out of it."""
    lo, hi = box
    whole = _section([_rect(lo, hi)], mf.FillRule.NonZero)
    return [whole] if cs.is_empty() else (whole - cs).decompose()


def _is_outer(comp, box) -> bool:
    """Whether a piece of plate is the sheet itself: it reaches to every side of the box."""
    lo, hi = box
    b = comp.bounds()
    return (abs(b[0] - lo[0]) < 1e-6 and abs(b[1] - lo[1]) < 1e-6
            and abs(b[2] - hi[0]) < 1e-6 and abs(b[3] - hi[1]) < 1e-6)


def _islands(cs: mf.CrossSection, box) -> list:
    """The islands of the plate as `(loop, area)`: the holes of the region, the sheet
    itself left out. The loop is the outer boundary of the island, the area its own."""
    out = []
    for comp in _plate(cs, box):
        if _is_outer(comp, box):
            continue
        polys = [np.asarray(q, dtype=float) for q in comp.to_polygons() if len(q) >= 3]
        if not polys:
            continue
        out.append((max(polys, key=_area), float(comp.area())))
    return out


def _letter_of(comps, island) -> mf.CrossSection:
    """The letter an island lies in: the piece of the cut whose box holds the island.

    That box is what a bridge may reach to and no further; an island in a hole of a hole
    lies in the piece of the cut around it, not in the island that was cut out of it.
    """
    lo, hi = island.min(axis=0), island.max(axis=0)
    best, best_key = None, None
    for comp in comps:
        b = comp.bounds()
        dx = max(b[0] - hi[0], lo[0] - b[2], 0.0)
        dy = max(b[1] - hi[1], lo[1] - b[3], 0.0)
        key = (math.hypot(dx, dy), -comp.area())
        if best_key is None or key < best_key:
            best, best_key = comp, key
    return best


# --------------------------------------------------------------------------
#  the bridges
# --------------------------------------------------------------------------

def _direction(angle) -> np.ndarray:
    """The unit vector a bridge runs along: 90 degrees is vertical, the classic look."""
    a = math.radians(float(angle) % 180.0)
    return np.array([math.cos(a), math.sin(a)])


def _bridge(island, letter, angle, bridge, count) -> list:
    """The `count` strips of plate that hold one island.

    Every strip runs at `angle` degrees and sits at `(i + 1) / (count + 1)` of the extent
    of the island across that direction, so two of them sit at a third and at two thirds
    and one in the middle. A strip runs from inside the island, across the cut around it
    and into the plate beyond, and never further than the letter itself plus a
    millimetre; a strip that finds no way out of the letter is left out.
    """
    u = _direction(angle)
    n = np.array([-u[1], u[0]])
    across = np.asarray(island, dtype=float) @ n
    lo, hi = float(across.min()), float(across.max())
    span = hi - lo
    if span <= 1e-9:
        return []
    b = letter.bounds()
    along = np.array([[b[0], b[1]], [b[2], b[3]]]) @ u
    letter_lo, letter_hi = float(along.min()), float(along.max())
    loops = [np.asarray(q, dtype=float) for q in letter.to_polygons() if len(q) >= 3]
    out = []
    for i in range(int(count)):
        pos = lo + (i + 1) * span / (int(count) + 1)
        base = pos * n
        t = _crossings(np.asarray(island, dtype=float), base - u * FAR, u)
        if not len(t):
            continue
        low, high = float(t.min()) - FAR, float(t.max()) - FAR
        ends = []
        for sign, at in ((1.0, high), (-1.0, low)):
            d = sign * u
            start = base + u * (at + sign * EDGE)
            reach = _first_edge(loops, start, d)
            ends.append(None if reach is None else at + sign * (reach + REACH))
        if ends[0] is None and ends[1] is None:
            continue
        a = low - REACH if ends[1] is None else min(ends[1], low - REACH)
        b = high + REACH if ends[0] is None else max(ends[0], high + REACH)
        a, b = max(a, letter_lo - REACH), min(b, letter_hi + REACH)
        if b - a <= 1e-9:
            continue
        p0, p1 = base + u * a, base + u * b
        w = 0.5 * float(bridge)
        rect = np.array([p0 - n * w, p1 - n * w, p1 + n * w, p0 + n * w], dtype=float)
        if polygon_area(rect) < 0.0:
            rect = rect[::-1].copy()
        out.append(np.ascontiguousarray(rect))
    return out


# --------------------------------------------------------------------------
#  the stencil
# --------------------------------------------------------------------------

def _plan(loops, bridge, count, angle, min_island) -> StencilReport:
    """The cut and its report at one angle: the loops to cut and the plate they leave."""
    cs = _section(loops)
    if cs.is_empty():
        return StencilReport()
    box = _box(loops, PLATE_MARGIN)
    islands = _islands(cs, box)
    small = [q for q, a in islands if a < float(min_island)]
    big = [q for q, a in islands if a >= float(min_island)]
    comps = cs.decompose()
    bridges = []
    for island in big:
        letter = _letter_of(comps, island)
        if letter is not None:
            bridges.extend(_bridge(island, letter, angle, bridge, count))
    cut = cs if not bridges else cs - _section(bridges, mf.FillRule.NonZero)
    pieces = len(_plate(cut, box))
    return StencilReport([np.ascontiguousarray(np.asarray(q, dtype=float))
                          for q in cut.to_polygons()],
                         len(big), small, float(angle), pieces,
                         pieces == 1 + len(small))


def _checked(loops, bridge, count, angle, min_island) -> StencilReport:
    """The stencil at `angle`, and at the two angles a bridge turns to when it misses.

    A bridge across an island at a bad angle can miss the plate around it: an island that
    is huge or oddly shaped needs the bridges the other way round. Then the whole stencil
    is made again at +90 and at +45 degrees, and only when no angle holds every island is
    there nothing to be done about it.
    """
    report = _plan(loops, bridge, count, angle, min_island)
    for turn in TURNS:
        if report.connected:
            break
        report = _plan(loops, bridge, count, float(angle) + turn, min_island)
    if not report.connected:
        raise ValueError(trn("{n} island could not be joined to the plate with bridges.",
                             "{n} islands could not be joined to the plate with bridges.",
                             report.bridged).format(n=report.bridged))
    return report


def island_count(loops, min_island=1.0) -> tuple:
    """How many islands the loops have, as `(held, small)`: the ones that get a bridge and
    the ones below `min_island` that are left to fall out. Only the holes are looked at,
    so the dialog can say it while the user turns the dials."""
    loops = _loops_of(loops)
    if not loops:
        return 0, 0
    cs = _section(loops)
    if cs.is_empty():
        return 0, 0
    islands = _islands(cs, _box(loops, PLATE_MARGIN))
    small = sum(1 for _q, a in islands if a < float(min_island))
    return len(islands) - small, small


def stencil(loops, bridge=1.5, count=2, angle=90.0, min_island=1.0) -> list:
    """The loops to cut for a stencil of `loops`: the letters, less the bridges.

    The result is the closed loops of the region that goes away; the plate is what is
    left. Use `stencil_plan` when the report of the islands belongs to it as well.
    """
    return _checked(_loops_of(loops), float(bridge), int(count), float(angle),
                    float(min_island)).loops


def stencil_plan(loops, bridge=1.5, count=2, angle=90.0, min_island=1.0) -> StencilReport:
    """The same as `stencil`, with the report: the loops, the islands that got bridges,
    the islands that are too small and fall out, and the pieces of plate that came out."""
    loops = _loops_of(loops)
    bridge, count, min_island = float(bridge), int(count), float(min_island)
    if bridge <= 0.0:
        raise ValueError(tr("A bridge must be wider than nothing."))
    if count < 1:
        raise ValueError(tr("An island needs at least one bridge."))
    if min_island < 0.0:
        raise ValueError(tr("The smallest island cannot be negative."))
    return _checked(loops, bridge, count, float(angle) % 180.0, min_island)