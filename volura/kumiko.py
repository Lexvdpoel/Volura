"""Kumiko patterns for the laser and the mill: Japanese lattice panels, cut from one sheet.

Kumiko is the Japanese craft of fitting thin laths of wood together without glue or nails.
A kumiko panel is a frame with a lattice of laths inside it and the openings between the
laths cut away, so the panel comes out of one sheet in one piece. `kumiko` draws three of
the classic patterns - asanoha (hemp leaf), goma (sesame) and kikko (tortoise shell) - and
the plain triangle grid they are built on, in millimetres with the bottom-left of the panel
at the origin and Y up.

The pattern functions hand back the CENTRE LINES of the laths as two-point segments,
clipped to the rectangle and with the duplicates out, so the same lines can be drawn
cheaply; `panel` turns them into the job for the machine: the frame and the laths are
material and the openings between them are cut out, or - when the panel is to stay in one
piece - only the centre lines are engraved.
"""
from __future__ import annotations

import math

import manifold3d as mf
import numpy as np

from .i18n import tr
from .vector2d import polygon_area

#: mm, the width and the height of a panel the dialog offers
PANEL_MIN, PANEL_MAX = 20.0, 1000.0
#: mm, the side of a cell of the triangle grid the dialog offers
CELL_MIN, CELL_MAX = 5.0, 200.0
#: mm, the width of a lath the dialog offers
LATH_MIN, LATH_MAX = 0.3, 20.0
#: mm, the width of the frame around the panel the dialog offers
FRAME_MIN, FRAME_MAX = 0.0, 100.0
#: mm², an opening smaller than this is a sliver and stays in the sheet
MIN_OPENING = 1.0
#: mm, two ends closer than this are the same end
EPS = 1e-6

#: the patterns the dialog offers, in the order it offers them
KINDS = ("asanoha", "goma", "kikko", "grid")


# --------------------------------------------------------------------------
#  helpers
# --------------------------------------------------------------------------

def _rect(x0, y0, x1, y1) -> np.ndarray:
    """A closed rectangle from (x0, y0) to (x1, y1), counter clockwise."""
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)


def _array(segments) -> np.ndarray:
    """Segments of every shape as one (n, 2, 2) array of two-point segments."""
    return np.asarray(segments, dtype=float).reshape(-1, 2, 2)


def _size(w, h, cell) -> tuple:
    """The panel and its cell as floats, and an error when there is no panel to draw."""
    w, h, cell = float(w), float(h), float(cell)
    if not (w > 0.0 and h > 0.0):
        raise ValueError(tr("A panel must have a width and a height."))
    if not (cell > 0.0):
        raise ValueError(tr("A cell must be wider than nothing."))
    return w, h, cell


def _checked(w, h, cell, lath, frame) -> None:
    """The refusals of the whole job: a cell too fine, a lath too wide, a frame too big."""
    w, h, cell = float(w), float(h), float(cell)
    lath, frame = float(lath), float(frame)
    if frame < 0.0:
        raise ValueError(tr("The frame cannot be narrower than nothing."))
    if cell < CELL_MIN:
        raise ValueError(tr("A cell of {c} mm is finer than the {m} mm a pattern takes."
                            ).format(c=f"{cell:g}", m=f"{CELL_MIN:g}"))
    if lath <= 0.0:
        raise ValueError(tr("A lath must be wider than nothing."))
    if lath >= cell / 3.0:
        raise ValueError(tr("A lath of {l} mm is too wide for a cell of {c} mm: keep the "
                            "laths under a third of a cell.").format(l=f"{lath:g}",
                                                                     c=f"{cell:g}"))
    if w <= 2.0 * frame + cell or h <= 2.0 * frame + cell:
        raise ValueError(tr("The panel of {w} x {h} mm leaves no room for a cell of {c} mm "
                            "inside a frame of {f} mm.").format(w=f"{w:g}", h=f"{h:g}",
                                                                c=f"{cell:g}", f=f"{frame:g}"))


def _clipped(segments, x0, y0, x1, y1) -> np.ndarray:
    """The segments clipped to the rectangle (x0, y0) to (x1, y1), as an (n, 2, 2) array.

    A segment that lies wholly outside the rectangle is gone; the others may come out
    shorter than they went in.
    """
    pts = _array(segments)
    if not len(pts):
        return pts
    a, b = pts[:, 0, :], pts[:, 1, :]
    d = b - a
    t0 = np.zeros(len(pts))
    t1 = np.ones(len(pts))
    gone = np.zeros(len(pts), dtype=bool)
    for p, q in ((-d[:, 0], a[:, 0] - x0), (d[:, 0], x1 - a[:, 0]),
                 (-d[:, 1], a[:, 1] - y0), (d[:, 1], y1 - a[:, 1])):
        flat = np.abs(p) < 1e-15
        r = np.divide(q, p, out=np.zeros_like(q), where=~flat)
        gone |= flat & (q < 0.0)                  # parallel to the edge and beyond it
        t0 = np.where((~flat) & (p < 0.0), np.maximum(t0, r), t0)
        t1 = np.where((~flat) & (p > 0.0), np.minimum(t1, r), t1)
    keep = ~gone & (t1 - t0 > 1e-12)
    return np.stack([a + t0[:, None] * d, a + t1[:, None] * d], axis=1)[keep]


def _clean(segments) -> list:
    """The segments with the duplicates out: the same two ends, in either order, once.

    The ends are rounded to a hundredth of a micron, so two segments that meet at a corner
    of the grid count once even when each was drawn from one side of it.
    """
    pts = _array(segments)
    if not len(pts):
        return []
    long = np.linalg.norm(pts[:, 1, :] - pts[:, 0, :], axis=1) > EPS
    pts = pts[np.all(np.isfinite(pts), axis=(1, 2)) & long]
    a, b = np.round(pts[:, 0, :], 6), np.round(pts[:, 1, :], 6)
    turn = (b[:, 0] < a[:, 0]) | ((b[:, 0] == a[:, 0]) & (b[:, 1] < a[:, 1]))
    a[turn], b[turn] = b[turn].copy(), a[turn].copy()      # the same key for both ways round
    _ends, first = np.unique(np.concatenate([a, b], axis=1), axis=0, return_index=True)
    n = len(pts)
    return [pts[i if i < n else i - n] for i in np.sort(first)]


def _triangles(w, h, cell) -> np.ndarray:
    """The triangles of the grid whose middle lies in the rectangle, as an (n, 3, 2) array.

    The rows of the grid are `cell * sqrt(3) / 2` high and every other row is shifted half
    a cell to the right, so between two rows the triangles come in pairs: one pointing up
    and one pointing down. Only the rows and the columns that reach into the rectangle are
    looked at, one further on every side.
    """
    row = cell * math.sqrt(3.0) / 2.0
    out = []
    for j in range(-1, int(math.ceil(h / row)) + 2):
        y, top = j * row, (j + 1) * row
        step = j * cell / 2.0
        i = np.arange(int(math.floor(-step / cell)) - 1,
                      int(math.ceil((w - step) / cell)) + 1)
        x = i * cell + step
        low, high = np.full_like(x, y), np.full_like(x, top)
        p0 = np.stack([x, low], axis=1)                    # the row below, on the left
        p1 = np.stack([x + cell, low], axis=1)             # the row below, on the right
        p2 = np.stack([x + cell / 2.0, high], axis=1)      # the row above, between them
        p3 = np.stack([x + 1.5 * cell, high], axis=1)      # the row above, on the right
        out.append(np.stack([np.stack([p0, p1, p2], axis=1),
                             np.stack([p1, p2, p3], axis=1)], axis=1).reshape(-1, 3, 2))
    tri = np.concatenate(out) if out else np.empty((0, 3, 2))
    mid = tri.mean(axis=1)
    keep = ((mid[:, 0] >= -EPS) & (mid[:, 0] <= w + EPS)
            & (mid[:, 1] >= -EPS) & (mid[:, 1] <= h + EPS))
    return tri[keep]


# --------------------------------------------------------------------------
#  the patterns
# --------------------------------------------------------------------------

def grid_lines(w, h, cell):
    """The three families of lines of the triangle grid: 0, 60 and 120 degrees.

    Every line of the three families is one segment clipped to the rectangle, so a line
    that runs out of the panel is one segment and not three. The lines of a family are
    `cell * sqrt(3) / 2` apart, which is the height of a triangle of side `cell`.
    """
    w, h, cell = _size(w, h, cell)
    row = cell * math.sqrt(3.0) / 2.0
    reach = w + h + 2.0 * row
    out = []
    for nx, ny in ((0.0, 1.0), (-math.sqrt(3.0) / 2.0, 0.5), (math.sqrt(3.0) / 2.0, 0.5)):
        dx, dy = -ny, nx
        span = abs(nx) * w + abs(ny) * h
        k = np.arange(int(math.floor(-span / row)) - 1, int(math.ceil(span / row)) + 2)
        p0 = np.stack([k * row * nx, k * row * ny], axis=1)
        out.append(np.stack([p0 - np.array([dx, dy]) * reach,
                             p0 + np.array([dx, dy]) * reach], axis=1))
    return _clean(_clipped(np.concatenate(out), 0.0, 0.0, w, h))


def asanoha(w, h, cell):
    """Asanoha, the hemp leaf: the triangle grid with a star in every triangle.

    In every triangle of the grid three lines run from a corner to its middle, so the six
    halves of the triangle meet in one point and the leaves of the hemp seem to grow out
    of every corner of the grid.
    """
    w, h, cell = _size(w, h, cell)
    tri = _triangles(w, h, cell)
    if len(tri):
        mid = np.repeat(tri.mean(axis=1), 3, axis=0)
        segs = _clipped(np.stack([tri.reshape(-1, 2), mid], axis=1), 0.0, 0.0, w, h)
    else:
        segs = np.empty((0, 2, 2))
    return _clean(np.concatenate([grid_lines(w, h, cell), segs]))


def goma(w, h, cell):
    """Goma, the sesame: the triangle grid with a small triangle in every triangle.

    In every triangle a line runs from a corner to the point a third of the way along the
    side opposite to it, always the same way round; the three lines cross and leave a
    small triangle in the middle of every triangle of the grid, like sesame seeds.
    """
    w, h, cell = _size(w, h, cell)
    tri = _triangles(w, h, cell)
    if len(tri):
        a, b, c = tri[:, 0, :], tri[:, 1, :], tri[:, 2, :]
        twice = ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1])
                 - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
        turn = twice < 0.0                        # the same way round in every triangle
        tri[turn] = tri[turn][:, [0, 2, 1]]
        first, second = np.roll(tri, -1, axis=1), np.roll(tri, -2, axis=1)
        ends = first + (second - first) / 3.0
        segs = _clipped(np.stack([tri, ends], axis=2).reshape(-1, 2, 2), 0.0, 0.0, w, h)
    else:
        segs = np.empty((0, 2, 2))
    return _clean(np.concatenate([grid_lines(w, h, cell), segs]))


def kikko(w, h, cell):
    """Kikko, the tortoise shell: a grid of regular hexagons with flat tops.

    The hexagons have the side `cell` and tile the rectangle; only their edges are drawn,
    so the edge two hexagons share is drawn once. The corners stand on the lattice of the
    grid itself and are drawn from that lattice, so a shared edge is the very same segment
    for both hexagons and the duplicate falls out.
    """
    w, h, cell = _size(w, h, cell)
    s = float(cell)
    wide, tall = 1.5 * s, math.sqrt(3.0) * s
    half = math.sqrt(3.0) / 2.0
    out = []
    for i in range(int(math.floor(-s / wide)) - 1, int(math.ceil(w / wide)) + 2):
        cx = i * wide
        if cx + s < 0.0 or cx - s > w:
            continue
        oy = tall / 2.0 if i % 2 else 0.0
        for j in range(int(math.floor((-tall / 2.0 - oy) / tall)) - 1,
                       int(math.ceil((h - oy) / tall)) + 2):
            cy = oy + j * tall
            if cy + tall / 2.0 < 0.0 or cy - tall / 2.0 > h:
                continue
            b = int(round(cy / (tall / 2.0)))
            a = int(round((cx - b * s / 2.0) / s))
            corners = np.array([[(a + da) * s + (b + db) * s / 2.0, (b + db) * s * half]
                                for da, db in ((1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1),
                                               (1, -1))])
            out.append(np.stack([corners, np.roll(corners, -1, axis=0)], axis=1))
    return _clean(_clipped(_array(out) if out else np.empty((0, 2, 2)), 0.0, 0.0, w, h))


# --------------------------------------------------------------------------
#  the panel
# --------------------------------------------------------------------------

def _laths(segments, x0, y0, x1, y1, lath) -> np.ndarray:
    """Every segment of the pattern inside the frame as a rectangle of width `lath`."""
    segs = _clipped(segments, x0, y0, x1, y1)
    if not len(segs):
        return np.empty((0, 4, 2))
    d = segs[:, 1, :] - segs[:, 0, :]
    n = np.stack([-d[:, 1], d[:, 0]], axis=1) / np.linalg.norm(d, axis=1)[:, None]
    n *= 0.5 * float(lath)
    a, b = segs[:, 0, :], segs[:, 1, :]
    return np.stack([a - n, b - n, b + n, a + n], axis=1)


def _loop(loop) -> np.ndarray:
    """A closed loop the way round the worksheet fills it, counter clockwise."""
    loop = np.asarray(loop, dtype=float)
    return loop[::-1].copy() if polygon_area(loop) < 0.0 else loop


def _openings(segments, w, h, lath, frame) -> list:
    """The openings of the panel: the inside of the frame less the laths, in closed loops.

    The laths are clipped to the inside of the frame, so they run into it and the whole
    lattice hangs on the frame. The loops smaller than `MIN_OPENING` are the slivers where
    a lath almost touches the frame: they stay in the sheet, so the panel comes out of the
    machine in one piece.
    """
    x0, y0, x1, y1 = frame, frame, w - frame, h - frame
    rects = _laths(segments, x0, y0, x1, y1, lath)
    inner = mf.CrossSection([_rect(x0, y0, x1, y1)], mf.FillRule.NonZero)
    holes = inner if not len(rects) else inner - mf.CrossSection(
        [np.ascontiguousarray(r) for r in rects], mf.FillRule.NonZero)
    out = []
    for poly in holes.to_polygons():
        poly = np.asarray(poly, dtype=float)
        if len(poly) >= 3 and abs(polygon_area(poly)) >= MIN_OPENING:
            out.append(_loop(poly))
    return out


def _engrave(segments, w, h, frame) -> list:
    """The centre lines of the pattern, clipped to the inside of the frame."""
    return list(_clipped(segments, frame, frame, w - frame, h - frame))


def panel(segments, w, h, lath=1.5, frame=8.0, mode="cut") -> dict:
    """The job for the machine: a kumiko panel of `segments` in a rectangle of w x h.

    The frame and the laths are the material and the openings between them are cut out:
    `cut` holds the outer rectangle and the closed loop of every opening, and `openings`
    says how many there are. With mode "engrave" nothing is cut out of the panel - `cut`
    is then only the outer rectangle - and the centre lines of the laths are engraved
    instead, clipped to the inside of the frame.

    Returns `{"cut": loops, "engrave": segments, "openings": count, "size": (w, h)}`.
    """
    w, h, lath, frame = float(w), float(h), float(lath), float(frame)
    mode = str(mode)
    if w <= 0.0 or h <= 0.0:
        raise ValueError(tr("A panel must have a width and a height."))
    if frame < 0.0:
        raise ValueError(tr("The frame cannot be narrower than nothing."))
    if lath <= 0.0:
        raise ValueError(tr("A lath must be wider than nothing."))
    if 2.0 * frame >= min(w, h):
        raise ValueError(tr("The frame leaves no room for the pattern."))
    if mode not in ("cut", "engrave"):
        raise ValueError(tr("There is no way of working a panel like that."))
    outer = _rect(0.0, 0.0, w, h)
    if mode == "engrave":
        return {"cut": [outer], "engrave": _engrave(segments, w, h, frame), "openings": 0,
                "size": (w, h)}
    loops = _openings(segments, w, h, lath, frame)
    return {"cut": [outer] + loops, "engrave": [], "openings": len(loops), "size": (w, h)}


def pattern(kind, w, h, cell, **opts) -> dict:
    """A kumiko panel of one of the patterns: `asanoha`, `goma`, `kikko` or `grid`.

    The keywords are the ones of `panel`: `lath`, `frame` and `mode`.
    """
    kind = str(kind)
    if kind not in KINDS:
        raise ValueError(tr("There is no pattern called {k}.").format(k=kind))
    lath, frame = float(opts.get("lath", 1.5)), float(opts.get("frame", 8.0))
    mode = str(opts.get("mode", "cut"))
    _checked(w, h, cell, lath, frame)
    lines = {"asanoha": asanoha, "goma": goma, "kikko": kikko,
             "grid": grid_lines}[kind](w, h, cell)
    return panel(lines, w, h, lath=lath, frame=frame, mode=mode)