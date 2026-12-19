"""The cut lines of a jigsaw puzzle for the laser: knob-and-socket edges.

A photo engraved on plywood becomes a puzzle when the lines of the pieces run over it.
`puzzle` lays a grid of `rows` x `cols` pieces over a rectangle; `clip` lays the same
grid over a selected closed shape and cuts the inner lines off at its outline, so the
shape stays on the worksheet as it is. Everything is in millimetres, with the origin at
the bottom left and Y up, like every other 2D drawing of Volura.

Every inner edge between two neighbouring pieces is one open polyline that is cut once:
a laser that cut a shared edge twice would burn the wood and waste time. It runs
straight from corner to corner with one knob in the middle, on a random side, made of
six cubic Beziers sampled so the chords stay within 0.02 mm of the curve. `jitter`
moves the knob along its edge, varies its size and bends the straight parts a little, so
the pieces do not all look alike; `jitter` 0 gives identical, symmetric knobs.

The knobs stay in the middle 60 % of their edge and below 0.35 of its length, so two
neighbouring knobs can never touch or cross each other, and the corners of the grid are
shared exactly by the four edges that meet there: the pieces come apart as closed loops
whose areas add up to the whole.

`kerf` is deliberately not offset: a puzzle must come apart easily and the kerf of the
laser is the play that makes it so.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import manifold3d as mf
import numpy as np

from .i18n import tr
from .vector2d import MAX_DEPTH, polygon_area

#: the knob may use at most this fraction of the length of its edge, and stay in the middle
KNOB_SPAN = 0.6
#: ... and reach at most this fraction of it, so two knobs on neighbouring edges keep apart
KNOB_RISE = 0.34
#: the neck of the knob is this fraction of the width of its head
KNOB_NECK = 0.6
#: the straight parts bend by at most this fraction of the edge, at the largest jitter
KNOB_BEND = 0.02
#: mm, the deviation of the chords of the flattened knob curve from the true curve
CURVE_TOL = 0.02
#: mm, a piece smaller than this in either direction is too small to cut or to hold
MIN_PIECE = 8.0
#: the most rows and columns of a puzzle
MAX_LINES = 60
#: a piece under this fraction of a full one at the outline goes into its largest neighbour
SMALL_PIECE = 0.15

#: the sides of a cell that can carry an inner edge, and the edge of the grid that carries it
SIDES = ("bottom", "right", "top", "left")


def _arr(pts) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(pts, dtype=float).reshape(-1, 2))


# --------------------------------------------------------------------------
#  one edge
# --------------------------------------------------------------------------

def _cubic(p0, p1, p2, p3, tol, out):
    """The points of the cubic Bezier p0-p1-p2-p3, after p0 and up to p3, in `out`.

    The same adaptive subdivision and the same bound as `vector2d.flatten_cubic` (the
    chord stays within `tol` of the curve), but in plain floats: a puzzle has hundreds of
    knobs and the preview of the dialog redraws them all over again on every change.
    """
    ax, ay = p0
    bx, by = p1
    cx, cy = p2
    dx, dy = p3

    def rec(ax, ay, bx, by, cx, cy, dx, dy, depth):
        d1x = bx - (2.0 * ax + dx) / 3.0
        d1y = by - (2.0 * ay + dy) / 3.0
        d2x = cx - (ax + 2.0 * dx) / 3.0
        d2y = cy - (ay + 2.0 * dy) / 3.0
        if depth <= 0 or 0.75 * max(math.hypot(d1x, d1y), math.hypot(d2x, d2y)) <= tol:
            out.append((dx, dy))
            return
        abx, aby = 0.5 * (ax + bx), 0.5 * (ay + by)
        bcx, bcy = 0.5 * (bx + cx), 0.5 * (by + cy)
        cdx, cdy = 0.5 * (cx + dx), 0.5 * (cy + dy)
        mx = 0.25 * (abx + bcx) + 0.25 * (bcx + cdx)
        my = 0.25 * (aby + bcy) + 0.25 * (bcy + cdy)
        rec(ax, ay, abx, aby, 0.5 * (abx + bcx), 0.5 * (aby + bcy), mx, my, depth - 1)
        rec(mx, my, 0.5 * (bcx + cdx), 0.5 * (bcy + cdy), cdx, cdy, dx, dy, depth - 1)

    rec(ax, ay, bx, by, cx, cy, dx, dy, MAX_DEPTH)


def _knob(cx, span, rise) -> np.ndarray:
    """The curve of one knob in the frame of its edge: (u, v), v over the head.

    A neck narrower than the head, the head `span` wide and `rise` high: the neck runs
    straight up from the edge, flares out to the head and the head closes round on top.
    Six cubic Beziers meet with a vertical tangent in the neck and a horizontal one on
    top of the head, so the knob has no corner of its own; v only grows from the neck to
    the top of the head and falls again, so the curve cannot cross itself.
    """
    hh, h = 0.5 * span, rise
    nh = KNOB_NECK * hh
    a = (cx - nh, 0.0)
    b = (cx - nh, 0.15 * h)
    c = (cx - hh, 0.45 * h)
    d = (cx, h)
    pts = [a]
    for p0, p1, p2, p3 in (
            (a, (cx - nh, 0.05 * h), (cx - nh, 0.10 * h), b),
            (b, (cx - nh, 0.27 * h), (cx - hh, 0.33 * h), c),
            (c, (cx - hh, 0.70 * h), (cx - 0.42 * hh, h), d),
            (d, (cx + 0.42 * hh, h), (cx + hh, 0.70 * h), (cx + hh, 0.45 * h)),
            ((cx + hh, 0.45 * h), (cx + hh, 0.33 * h), (cx + nh, 0.27 * h), (cx + nh, 0.15 * h)),
            ((cx + nh, 0.15 * h), (cx + nh, 0.10 * h), (cx + nh, 0.05 * h), (cx + nh, 0.0))):
        _cubic(p0, p1, p2, p3, CURVE_TOL, pts)
    return _arr(pts)


def _bent(p, q, n, bend) -> np.ndarray:
    """The straight part of an edge from `p` to `q`, bent a little to one side of `n`."""
    p, q = (float(p[0]), float(p[1])), (float(q[0]), float(q[1]))
    dx, dy = (q[0] - p[0]) / 3.0, (q[1] - p[1]) / 3.0
    out = [p]
    _cubic(p, (p[0] + dx + n[0] * bend, p[1] + dy + n[1] * bend),
           (p[0] + 2.0 * dx + n[0] * bend, p[1] + 2.0 * dy + n[1] * bend), q, CURVE_TOL, out)
    return _arr(out)


def _edge(length, rnd, knob, jitter):
    """One inner edge in its own frame, from (0, 0) to (length, 0), with one knob on it.

    The knob sits in the middle 60 % of the edge and reaches at most 0.34 of its length,
    so no two neighbouring edges can touch or cross. Returns the points, the side of the
    edge (+v) the knob is on and the width of its neck.
    """
    size = knob * (1.0 + jitter * rnd.uniform(-1.0, 1.0))
    span = min(max(size, 0.05), KNOB_SPAN) * length
    rise = min(max(size, 0.05), KNOB_RISE) * length
    lo = 0.5 * (1.0 - KNOB_SPAN) * length + 0.5 * span
    cx = 0.5 * length + jitter * 0.5 * length * rnd.uniform(-1.0, 1.0)
    cx = min(max(cx, lo), length - lo)
    side = 1.0 if rnd.random() < 0.5 else -1.0
    bend = jitter * KNOB_BEND * length * (1.0 if rnd.random() < 0.5 else -1.0)
    neck = KNOB_NECK * 0.5 * span
    knob_pts = _knob(cx, span, rise)
    knob_pts[:, 1] *= side
    n = np.array([0.0, 1.0])
    out = _arr(np.vstack([_bent((0.0, 0.0), (cx - neck, 0.0), n, bend)[:-1],
                          knob_pts,
                          _bent((cx + neck, 0.0), (length, 0.0), n, bend)[1:]]))
    return out, side


def _place(pts, origin, direction) -> np.ndarray:
    """An edge from its own frame to the worksheet: `origin`, and the direction along it."""
    d = np.asarray(direction, dtype=float)
    n = np.array([-d[1], d[0]])
    return _arr(np.asarray(origin, dtype=float)[None, :]
                + pts[:, 0:1] * d[None, :] + pts[:, 1:2] * n[None, :])


@dataclass
class _Line:
    """One inner edge: its points, the side its knob is on and the two pieces it divides."""
    pts: np.ndarray
    side: float
    a: tuple
    b: tuple
    parts: list = field(default_factory=list)


@dataclass
class _Grid:
    """A whole puzzle: its size and place, every inner edge and every piece."""
    width: float
    height: float
    rows: int
    cols: int
    seed: int
    knob: float
    jitter: float
    origin: tuple = (0.0, 0.0)
    horizontal: dict = field(default_factory=dict)
    vertical: dict = field(default_factory=dict)
    edges: list = field(default_factory=list)
    pieces: list = field(default_factory=list)

    @property
    def cw(self) -> float:
        return self.width / self.cols

    @property
    def ch(self) -> float:
        return self.height / self.rows

    def corner(self, r, c) -> tuple:
        """The bottom left corner of the cell (r, c) of the grid."""
        x, y = self.origin
        return (x + c * self.cw, y + r * self.ch)

    def side(self, cell, which) -> "_Line | None":
        """The inner edge of one side of a cell, or None when that side is the outline."""
        r, c = cell
        if which == "bottom":
            return self.horizontal.get((r, c))
        if which == "right":
            return self.vertical.get((r, c + 1))
        if which == "top":
            return self.horizontal.get((r + 1, c))
        return self.vertical.get((r, c))


def _line(a, b) -> np.ndarray:
    return _arr([a, b])


def _join(*parts) -> np.ndarray:
    """One polyline out of parts that meet point to point; the shared points drop out."""
    out = [np.asarray(parts[0], dtype=float)]
    for part in parts[1:]:
        q = np.asarray(part, dtype=float)
        if not len(q):
            continue
        if len(out[-1]) and np.allclose(q[0], out[-1][-1], atol=1e-9):
            q = q[1:]
        out.append(q)
    return _arr(np.vstack(out))


def _cell_rect(grid, cell) -> np.ndarray:
    """The rectangle of one cell of the grid, counter-clockwise."""
    x0, y0 = grid.corner(*cell)
    return _arr([(x0, y0), (x0 + grid.cw, y0), (x0 + grid.cw, y0 + grid.ch), (x0, y0 + grid.ch)])


def _build(width, height, rows, cols, seed, knob, jitter, origin=(0.0, 0.0)) -> _Grid:
    """The grid of a puzzle: every inner edge once, every piece as a closed loop."""
    rnd = random.Random(int(seed))
    grid = _Grid(width, height, rows, cols, int(seed), knob, jitter, tuple(origin))
    for r in range(1, rows):
        for c in range(cols):
            pts, side = _edge(grid.cw, rnd, knob, jitter)
            line = _Line(_place(pts, grid.corner(r, c), (1.0, 0.0)), side,
                         (r - 1, c), (r, c))
            grid.horizontal[(r, c)] = line
            grid.edges.append(line)
    for r in range(rows):
        for c in range(1, cols):
            pts, side = _edge(grid.ch, rnd, knob, jitter)
            line = _Line(_place(pts, grid.corner(r, c), (0.0, 1.0)), side,
                         (r, c - 1), (r, c))
            grid.vertical[(r, c)] = line
            grid.edges.append(line)
    for r in range(rows):
        for c in range(cols):
            grid.pieces.append(((r, c), _piece(grid, r, c)))
    return grid


def _piece(grid, r, c) -> np.ndarray:
    """One piece as a closed loop, counter-clockwise, out of its four edges.

    The bottom and the right edge are walked the way the grid lays them out (to the right
    and up), the top and the left the other way round, so two neighbours walk a shared
    edge in opposite directions and their areas add up to the whole. A side on the
    outline of the puzzle is the straight side of the rectangle.
    """
    x0, y0 = grid.corner(r, c)
    x1, y1 = x0 + grid.cw, y0 + grid.ch
    bottom = grid.side((r, c), "bottom")
    right = grid.side((r, c), "right")
    top = grid.side((r, c), "top")
    left = grid.side((r, c), "left")
    loop = _join(bottom.pts if bottom else _line((x0, y0), (x1, y0)),
                 right.pts if right else _line((x1, y0), (x1, y1)),
                 top.pts[::-1] if top else _line((x1, y1), (x0, y1)),
                 left.pts[::-1] if left else _line((x0, y1), (x0, y0)))
    return loop[::-1].copy() if polygon_area(loop) < 0.0 else loop


def _border(grid) -> np.ndarray:
    """The rectangle of the puzzle as a closed loop, counter-clockwise."""
    x, y = grid.origin
    return _arr([(x, y), (x + grid.width, y), (x + grid.width, y + grid.height),
                 (x, y + grid.height)])


def _result(grid, edges, pieces, border) -> dict:
    """The puzzle as the worksheet and the tests read it."""
    return {"width": grid.width, "height": grid.height, "rows": grid.rows,
            "cols": grid.cols, "seed": grid.seed, "knob": grid.knob, "jitter": grid.jitter,
            "edges": [e.pts for e in edges],
            "edge_cells": [(e.a, e.b) for e in edges],
            "border": border,
            "pieces": [p for _cell, p in pieces]}


def puzzle(width, height, rows, cols, seed=1, knob=0.22, jitter=0.15, kerf=0.0) -> dict:
    """A jigsaw puzzle over a rectangle: its edges, its border and its pieces.

    `rows` x `cols` pieces over `width` x `height` mm. `edges` are the inner lines, one
    open polyline per shared edge, each with one knob on it; `border` is the rectangle as
    a closed loop; `pieces` are the pieces as closed loops, counter-clockwise, whose
    areas add up to `width` x `height`. `edge_cells` tells which two pieces every edge
    divides, and `seed`, `knob` and `jitter` the settings that made it.

    `seed` makes the knobs reproducible, `knob` is the size of a knob as a fraction of the
    length of its edge and `jitter` (0 .. 0.3) moves it along the edge, varies its size
    and bends the straight parts, so the pieces do not all look alike. `kerf` is accepted
    and ignored: the lines are not offset, a puzzle needs the play of the kerf to come
    apart.
    """
    rows, cols = int(rows), int(cols)
    if not 2 <= rows <= MAX_LINES or not 2 <= cols <= MAX_LINES:
        raise ValueError(tr("A jigsaw puzzle needs between {n} and {m} rows and columns.")
                         .format(n=2, m=MAX_LINES))
    width, height = float(width), float(height)
    if width <= 0.0 or height <= 0.0:
        raise ValueError(tr("A jigsaw puzzle needs a width and a height."))
    if width / cols < MIN_PIECE or height / rows < MIN_PIECE:
        raise ValueError(tr("A piece of this jigsaw puzzle is smaller than {s} mm: take fewer "
                            "rows or columns, or a larger puzzle.").format(s=MIN_PIECE))
    grid = _build(width, height, rows, cols, seed, min(max(float(knob), 0.05), KNOB_RISE),
                  min(max(float(jitter), 0.0), 0.3))
    return _result(grid, grid.edges, grid.pieces, _border(grid))


# --------------------------------------------------------------------------
#  over a selected shape
# --------------------------------------------------------------------------

def _shape_polys(loops) -> list:
    """The loops of a selected shape as polygons; a selection that is not closed is refused."""
    out = []
    for item in loops or ():
        pts = _arr(getattr(item, "pts", item))
        if not bool(getattr(item, "closed", True)) or len(pts) < 3 or abs(polygon_area(pts)) < 1e-9:
            raise ValueError(tr("A jigsaw puzzle over a shape needs closed contours."))
        out.append(pts)
    if not out:
        raise ValueError(tr("A jigsaw puzzle over a shape needs closed contours."))
    return out


def _outline_edges(polys) -> np.ndarray:
    """The segments of the outline of a shape as an (N, 2, 2) array, for the clip below."""
    out = []
    for poly in polys:
        q = _arr(poly)
        out.append(np.stack([q, np.roll(q, -1, axis=0)], axis=1))
    return np.vstack(out) if out else np.empty((0, 2, 2))


def _inside(q, polys) -> bool:
    """Is `q` inside the shape: the even-odd rule over its loops."""
    x, y = float(q[0]), float(q[1])
    n = 0
    for poly in polys:
        xi, yi = poly[:, 0], poly[:, 1]
        xj, yj = np.roll(xi, -1), np.roll(yi, -1)
        cross = (yi > y) != (yj > y)
        if not cross.any():
            continue
        dx, dy = xj - xi, yj - yi
        tx = xi + (y - yi) * dx / np.where(dy == 0.0, 1.0, dy)
        n += int(np.count_nonzero(cross & (x < tx)))
    return n % 2 == 1


def _crossings(a, b, edges) -> np.ndarray:
    """Where the segment a-b crosses the segments of `edges`, as fractions along a-b."""
    r = b - a
    c, d = edges[:, 0, :], edges[:, 1, :]
    s = d - c
    den = r[0] * s[:, 1] - r[1] * s[:, 0]
    good = np.abs(den) > 1e-12
    if not good.any():
        return np.empty(0)
    safe = np.where(good, den, 1.0)
    w = c - a
    t = (w[:, 0] * s[:, 1] - w[:, 1] * s[:, 0]) / safe
    u = (w[:, 0] * r[1] - w[:, 1] * r[0]) / safe
    ok = good & (t >= -1e-9) & (t <= 1.0 + 1e-9) & (u >= -1e-9) & (u <= 1.0 + 1e-9)
    return np.clip(t[ok], 0.0, 1.0)


def _at(p, cut, s) -> np.ndarray:
    """The point of a polyline at the distance `s` along it."""
    i = int(np.searchsorted(cut, s, side="right")) - 1
    i = min(max(i, 0), len(p) - 2)
    span = float(cut[i + 1] - cut[i])
    t = 0.0 if span <= 1e-15 else (s - float(cut[i])) / span
    return p[i] + t * (p[i + 1] - p[i])


def _dedupe(pts, tol=1e-9) -> np.ndarray:
    """A polyline without the same point twice after another."""
    keep = np.concatenate([[True], np.hypot(*(pts[1:] - pts[:-1]).T) > tol])
    return _arr(pts[keep])


def _cut_polyline(pts, polys, edges=None) -> list:
    """The parts of an open polyline that lie inside the shape, as polylines of their own.

    The polyline is cut where it crosses the outline of the shape and the parts inside
    stay; `edges` are the segments of that outline, made once with `_outline_edges`.
    """
    p = _arr(pts)
    if len(p) < 2:
        return []
    edges = _outline_edges(polys) if edges is None else edges
    seg = p[1:] - p[:-1]
    step = np.hypot(seg[:, 0], seg[:, 1])
    cut = np.concatenate([[0.0], np.cumsum(step)])
    if float(cut[-1]) <= 1e-12:
        return []
    marks = [0.0, float(cut[-1])]
    for i in range(len(seg)):
        for t in _crossings(p[i], p[i + 1], edges):
            marks.append(float(cut[i] + t * step[i]))
    ordered = np.unique(np.asarray(marks, dtype=float))
    out, run = [], []
    for s0, s1 in zip(ordered, ordered[1:]):
        if s1 - s0 <= 1e-9:
            continue
        if _inside(_at(p, cut, 0.5 * (s0 + s1)), polys):
            if not run:
                run = [float(s0)]
            run.append(float(s1))
        elif run:
            out.append(run)
            run = []
    if run:
        out.append(run)
    lines = []
    for part in out:
        inside = (cut > part[0] + 1e-12) & (cut < part[1] - 1e-12)
        pts_of = np.vstack([_at(p, cut, part[0])[None, :], p[inside], _at(p, cut, part[1])[None, :]])
        line = _dedupe(pts_of)
        if len(line) >= 2:
            lines.append(line)
    return lines


def _length(line) -> float:
    d = line[1:] - line[:-1]
    return float(np.hypot(d[:, 0], d[:, 1]).sum())


def _lobes(grid, cell) -> list:
    """The knobs of the four sides of a cell: the polygon of the knob, and whether it is a tab.

    A knob that bulges into this cell is a socket and is taken out of the cell, the one
    that bulges away from it is a tab and is added to it. A side on the outline of the
    puzzle has no knob and no lobe.
    """
    out = []
    for which in SIDES:
        line = grid.side(cell, which)
        if line is None:
            continue
        # the knob of a horizontal edge is on +y for side +1, of a vertical one on -x
        into = (line.side > 0.0) if which in ("bottom", "right") else (line.side < 0.0)
        out.append((line.pts, into))
    return out


def _region(rect, lobes, shape) -> mf.CrossSection:
    """One piece: its cell with its knobs, cut off at the outline of the shape."""
    reg = mf.CrossSection([rect], mf.FillRule.EvenOdd)
    for poly, tab in lobes:
        reg = mf.CrossSection.batch_boolean(
            [reg, mf.CrossSection([poly], mf.FillRule.EvenOdd)],
            mf.OpType.Add if tab else mf.OpType.Subtract)
    return mf.CrossSection.batch_boolean([reg, shape], mf.OpType.Intersect)


def _loops_of(cs) -> list:
    """The loops of a cross-section, the largest first, counter-clockwise."""
    out = []
    for poly in cs.to_polygons():
        p = _arr(poly)
        if len(p) >= 3 and abs(polygon_area(p)) > 1e-9:
            out.append(p if polygon_area(p) > 0 else p[::-1].copy())
    out.sort(key=lambda p: -abs(polygon_area(p)))
    return out


def _pair(a, b) -> tuple:
    return (a, b) if a <= b else (b, a)


def _neighbours(cell, grid) -> list:
    r, c = cell
    out = []
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        rr, cc = r + dr, c + dc
        if 0 <= rr < grid.rows and 0 <= cc < grid.cols:
            out.append((rr, cc))
    return out


def _merge_small(regions, between, grid, full) -> tuple:
    """The slivers at the outline go into their largest neighbour, and their edge goes too.

    A piece under `SMALL_PIECE` of a full one would fall out of the puzzle: it goes into
    the neighbour it shares the most cut line with, which makes the edge between them go
    as well. An island, with no neighbour to go into, stays as it is.
    """
    while True:
        small = [cell for cell, reg in regions.items() if reg.area() < SMALL_PIECE * full]
        if not small:
            return regions, between
        cell = min(small, key=lambda k: regions[k].area())
        best, longest = None, 0.0
        for nb in _neighbours(cell, grid):
            length = between.get(_pair(cell, nb), 0.0) if nb in regions else 0.0
            if length > longest:
                best, longest = nb, length
        if best is None:
            return regions, between
        regions[cell] = mf.CrossSection.batch_boolean([regions[cell], regions[best]],
                                                      mf.OpType.Add)
        del regions[best]
        for key in [k for k in between if best in k]:
            del between[key]


def clip(result, loops) -> dict:
    """The same puzzle over a selected closed shape, in the shape of `puzzle`.

    The grid of `result` (its rows, columns, seed, knob and jitter) is laid over the
    bounding box of `loops`, the inner edges are cut off at the outline of the shape and
    only the parts inside stay. The border is the outline of the shape itself, which is
    already on the worksheet and is not cut twice. A piece under 15 % of a full piece at
    the outline is merged into its largest neighbour by dropping the inner edge between
    them, so no sliver falls out of the puzzle; the pieces then add up to the shape.
    """
    polys = _shape_polys(loops)
    pts = np.vstack(polys)
    x, y = float(pts[:, 0].min()), float(pts[:, 1].min())
    width, height = float(pts[:, 0].max()) - x, float(pts[:, 1].max()) - y
    rows, cols = int(result["rows"]), int(result["cols"])
    if width <= 0.0 or height <= 0.0:
        raise ValueError(tr("A jigsaw puzzle needs a width and a height."))
    if width / cols < MIN_PIECE or height / rows < MIN_PIECE:
        raise ValueError(tr("A jigsaw puzzle over a shape needs pieces of at least {s} mm: take "
                            "fewer rows or columns.").format(s=MIN_PIECE))
    grid = _build(width, height, rows, cols, int(result.get("seed", 1)),
                  float(result.get("knob", 0.22)), float(result.get("jitter", 0.15)), (x, y))
    shape = mf.CrossSection(polys, mf.FillRule.EvenOdd)
    if shape.is_empty():
        raise ValueError(tr("A jigsaw puzzle over a shape needs closed contours."))

    regions = {}
    for r in range(rows):
        for c in range(cols):
            cell = (r, c)
            reg = _region(_cell_rect(grid, cell), _lobes(grid, cell), shape)
            if not reg.is_empty() and reg.area() > 1e-9:
                regions[cell] = reg
    between = {}
    for line in grid.edges:
        line.parts = _cut_polyline(line.pts, polys)
        if line.a in regions and line.b in regions and line.parts:
            between[_pair(line.a, line.b)] = sum(_length(p) for p in line.parts)
    _merge_small(regions, between, grid, width * height / float(rows * cols))

    edges = []
    for line in grid.edges:
        if _pair(line.a, line.b) not in between:
            continue
        for part in line.parts:
            edges.append(_Line(part, line.side, line.a, line.b))
    pieces = []
    for cell in sorted(regions):
        loops = _loops_of(regions[cell])
        if loops:
            pieces.append((cell, loops[0]))
    outline = _loops_of(shape)
    return _result(grid, edges, pieces, outline[0] if outline else None)