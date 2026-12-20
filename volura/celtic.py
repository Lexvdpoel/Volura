"""Celtic knotwork for the laser and the mill: plaited panels, borders and round knots.

Celtic knotwork is a plait of cords that pass over and under each other. This module draws
that plait on a grid, in millimetres with the bottom-left at the origin and Y up, and shows
the crossings with a gap in the cord that goes under, the way a plait is drawn.

The construction (one consistent rule, stated here so the tests can check it):

- The grid is `cols` x `rows` cells of size `cell`, and a crossing sits in the middle of
  every cell: C(i, j) = ((i + 1/2) cell, (j + 1/2) cell). Two families of cords run through
  those centres - one family straight across along each row, one straight down along each
  column - so they cross each other at right angles in the middle of every cell and nowhere
  else. A diagonal lattice cannot do this: a line at 45 degrees through one cell centre
  never meets another cell centre, so the crossings of a plaid sit on the rows and columns.
- Walking along any cord its crossings go over, under, over, under: the cord of row j is
  over at the cell (i, j) when i + j is even and under when it is odd, and the cord of
  column i does the opposite. That checkerboard is what makes it a plait, and `knot` asserts
  the alternation.
- The number of cords of a plaid is `cols + rows` - one across and one down - and a plaid of
  n crossings has two cords (a ring of n crossings is a plait of two strands).
- The cords run on to the frame: in cut mode the background between them is cut away and the
  cords hang on the frame, so the knot comes out of the machine in one piece. "border" adds a
  round knot border - a rounded rectangle of half a cell in from the grid with corners of at
  least a quarter of a cell - that the outer cords run into.
- A ring is two cords that wind around a middle radius and cross n times, alternating over
  and under; the disc in the middle is left in one piece so the plait stays connected.

The band is `cell * 0.35` wide by default. `knot` hands back the cords, the crossings with
over and under, and the bands with the gaps cut at the under-crossings; `ring` does the same
for a round knot; and `knot_job` turns either into the loops for the machine: the band
outlines to engrave, or - in cut mode - the background cut away so the knot stays as one
piece in its frame.
"""
from __future__ import annotations

import math

import manifold3d as mf
import numpy as np

from .i18n import tr
from .vector2d import polygon_area

#: mm, the width and the height (or the diameter) of a knot the dialog offers
KNOT_MIN, KNOT_MAX = 20.0, 1000.0
#: mm, the size of one cell the dialog offers
CELL_MIN, CELL_MAX = 2.0, 200.0
#: mm, the width of the frame around a knot the dialog offers
FRAME_MAX = 100.0
#: the kinds of knot the dialog offers, in the order it offers them
KINDS = ("plait", "border", "panel")
#: mm, the narrowest band the dialog offers; the widest is 0.6 of a cell
BAND_MIN = 0.6
#: mm, the default width of a band: a fraction of a cell
BAND_FRACTION = 0.35
#: mm, the widest band as a fraction of a cell
BAND_MAX_FRACTION = 0.6
#: mm, the narrowest frame the dialog offers
FRAME_MIN = 0.0
#: the number of cells across and down the dialog offers
COLS_MIN, COLS_MAX = 2, 40
#: the number of crossings of a ring the dialog offers, even numbers only
RING_MIN, RING_MAX = 6, 64
#: mm, the step at which a cord is sampled, fine enough for a laser
SAMPLE = 0.5
#: mm², an opening smaller than this is a sliver and stays in the sheet
MIN_OPENING = 0.5
#: mm, the arc a border turns on is at least a quarter of a cell
TURN_FRACTION = 0.25
#: mm, two points closer than this are the same point
EPS = 1e-9


# --------------------------------------------------------------------------
#  small helpers
# --------------------------------------------------------------------------

def _rect(x0, y0, x1, y1) -> np.ndarray:
    """A closed rectangle from (x0, y0) to (x1, y1), counter clockwise."""
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)


def _circle(r: float, n: int = 128) -> np.ndarray:
    """A closed polygon approximating a circle of radius r with n points."""
    a = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    return np.stack([r * np.cos(a), r * np.sin(a)], axis=1)


def _loop(loop) -> np.ndarray:
    """A closed loop the way round the worksheet fills it, counter clockwise."""
    loop = np.asarray(loop, dtype=float)
    return loop[::-1].copy() if polygon_area(loop) < 0.0 else loop


def _resample(line: np.ndarray, step: float = SAMPLE) -> np.ndarray:
    """A polyline sampled about every `step` mm, so a cord is fine enough for a laser."""
    line = np.asarray(line, dtype=float)
    if len(line) < 2:
        return line
    d = np.linalg.norm(np.diff(line, axis=0), axis=1)
    total = float(np.sum(d))
    if total <= 0.0:
        return line[:1]
    n = max(2, int(math.ceil(total / step)) + 1)
    t = np.linspace(0.0, total, n)
    s = np.concatenate([[0.0], np.cumsum(d)])
    return np.stack([np.interp(t, s, line[:, 0]), np.interp(t, s, line[:, 1])], axis=1)


def _band_poly(a, b, width: float) -> np.ndarray:
    """The closed rectangle of a cord band from point a to point b, `width` wide."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = b - a
    long = float(np.linalg.norm(d))
    if long < EPS:
        return np.empty((0, 2))
    nrm = np.array([-d[1], d[0]]) / long * (0.5 * float(width))
    return np.array([a - nrm, b - nrm, b + nrm, a + nrm], dtype=float)


def _rounded_rect(x0, y0, x1, y1, r: float, per: int = 16) -> np.ndarray:
    """A closed rounded rectangle from (x0, y0) to (x1, y1) with corner radius r."""
    r = min(float(r), 0.5 * min(x1 - x0, y1 - y0))
    if r <= 0.0:
        return _rect(x0, y0, x1, y1)
    centres = [(x1 - r, y0 + r, -0.5 * math.pi), (x1 - r, y1 - r, 0.0),
               (x0 + r, y1 - r, 0.5 * math.pi), (x0 + r, y0 + r, math.pi)]
    pts = []
    for cx, cy, a0 in centres:
        for t in np.linspace(a0, a0 + 0.5 * math.pi, per, endpoint=False):
            pts.append([cx + r * math.cos(t), cy + r * math.sin(t)])
    return np.array(pts, dtype=float)


# --------------------------------------------------------------------------
#  the refusals
# --------------------------------------------------------------------------

def _check_grid(cols: int, rows: int, cell: float) -> None:
    """The refusals of the grid: too few or too many cells, or a cell that is too fine."""
    if not (COLS_MIN <= cols <= COLS_MAX):
        raise ValueError(tr("A knot takes from {a} to {b} cells across; {c} is not one of "
                            "them.").format(a=COLS_MIN, b=COLS_MAX, c=cols))
    if not (COLS_MIN <= rows <= COLS_MAX):
        raise ValueError(tr("A knot takes from {a} to {b} cells down; {c} is not one of "
                            "them.").format(a=COLS_MIN, b=COLS_MAX, c=rows))
    if not (cell > 0.0):
        raise ValueError(tr("A cell must be wider than nothing."))


def _check_band(band, cell: float) -> float:
    """The refusals of the band: too narrow to engrave or too wide to plait."""
    band = float(cell * BAND_FRACTION) if band is None else float(band)
    if band < BAND_MIN:
        raise ValueError(tr("A band of {b} mm is narrower than the {m} mm a knot takes."
                            ).format(b=f"{band:g}", m=f"{BAND_MIN:g}"))
    if band > BAND_MAX_FRACTION * cell:
        raise ValueError(tr("A band of {b} mm is too wide for a cell of {c} mm: keep the "
                            "bands under {f} of a cell.").format(b=f"{band:g}", c=f"{cell:g}",
                                                                  f=f"{BAND_MAX_FRACTION:g}"))
    return band


def _check_frame(frame, w: float, h: float, mode: str) -> float:
    """The refusals of the frame: too wide for the sheet, or nothing at all when cutting."""
    frame = float(frame)
    if frame < FRAME_MIN:
        raise ValueError(tr("The frame cannot be narrower than nothing."))
    if frame > 0.25 * min(w, h):
        raise ValueError(tr("The frame of {f} mm is too wide for a piece of {w} x {h} mm: keep "
                            "it under a quarter of it.").format(f=f"{frame:g}", w=f"{w:g}",
                                                                 h=f"{h:g}"))
    if mode == "cut" and frame <= 0.0:
        raise ValueError(tr("A knot that is cut out of the sheet needs a frame to hang on."))
    return frame


# --------------------------------------------------------------------------
#  the plait on the grid
# --------------------------------------------------------------------------

def pattern_breaks(kind: str, cols: int, rows: int) -> set:
    """The breaks of a preset: the grid edges where the cords turn back instead of crossing.

    A break is a grid edge, ("h" or "v", i, j), the classic way to vary a plait. "plait" has
    no breaks, "border" breaks every 2 cells along the middle line and "panel" breaks the
    four edges around the middle of the panel. The plaid of this module does not turn its
    cords back at a break - it runs them on to the frame - but the presets are here to vary
    a plait by hand.
    """
    kind = str(kind)
    if kind not in KINDS:
        raise ValueError(tr("There is no knot called {k}.").format(k=kind))
    cols, rows = int(cols), int(rows)
    out = set()
    if kind == "border":
        mid = rows // 2
        for i in range(1, cols - 1, 2):
            out.add(("h", i, mid))
    elif kind == "panel":
        ci, cj = cols // 2, rows // 2
        for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            i, j = ci + di, cj + dj
            if 0 <= i < cols - 1 and 0 <= j < rows - 1:
                out.add(("h" if dj else "v", i, j))
    return out


def _crossing_points(cols: int, rows: int, cell: float) -> np.ndarray:
    """The crossings: the centre of every cell of the grid, in row-major order."""
    i, j = np.meshgrid(np.arange(cols), np.arange(rows), indexing="ij")
    return np.stack([(i + 0.5) * cell, (j + 0.5) * cell], axis=-1).reshape(-1, 2)


def _cords(cols: int, rows: int, cell: float, x0, y0, x1, y1) -> list:
    """The cords of the plaid: one across along every row and one down along every column.

    The cords run from one side of the frame to the other, so they hang on it when the
    background is cut away. A cord is [(point, point)], the two ends of its centre line.
    """
    out = []
    for j in range(rows):
        y = (j + 0.5) * cell
        out.append([(x0, y), (x1, y)])
    for i in range(cols):
        x = (i + 0.5) * cell
        out.append([(x, y0), (x, y1)])
    return out


def _crossings(cols: int, rows: int, cell: float, cords: list) -> list:
    """The crossings of the plaid, one in the middle of every cell.

    Every crossing is [point, over cord, under cord]. The cord of a row is over when i + j
    is even and the cord of a column is over when i + j is odd, so walking along any cord the
    crossings go over, under, over, under.
    """
    out = []
    for j in range(rows):
        for i in range(cols):
            p = np.array([(i + 0.5) * cell, (j + 0.5) * cell])
            h, v = j, rows + i
            if (i + j) % 2 == 0:
                out.append((p, h, v))
            else:
                out.append((p, v, h))
    return out


def _gap_poly(p, direction, width: float, length: float) -> np.ndarray:
    """The rectangle cut out of a cord at a crossing where it goes under.

    `p` is the crossing, `direction` the unit vector along the cord that goes under and
    `width` the width of that cord; the gap is `width` across the cord (so the cord over runs
    through) and `length` along it.
    """
    p = np.asarray(p, dtype=float)
    d = np.asarray(direction, dtype=float)
    d = d / np.linalg.norm(d)
    nrm = np.array([-d[1], d[0]])
    a = p - d * (0.5 * length) - nrm * (0.5 * width)
    b = p + d * (0.5 * length) - nrm * (0.5 * width)
    c = p + d * (0.5 * length) + nrm * (0.5 * width)
    e = p - d * (0.5 * length) + nrm * (0.5 * width)
    return np.array([a, b, c, e], dtype=float)


def _gap_length(band: float) -> float:
    """How far a cord stops at a crossing where it goes under: its own width plus a margin."""
    return band * 1.3


def _bands(cords: list, crossings: list, band: float, x0, y0, x1, y1, gaps: bool = True) -> list:
    """The band of every cord, with a gap cut where it goes under when `gaps`.

    A cord is a band of `band` wide running from one side of the frame to the other. With
    `gaps` a gap is cut out at every crossing where the cord goes under, `band * 1.3` long, so
    the cord over runs through and the plait shows; the result is one list of closed polygons
    per cord - the band before and after each gap, the segments of the plait. Without `gaps`
    the cord stays joined: one closed rectangle per cord, the plait shown by engraved gap
    lines instead of cut ones.
    """
    length = _gap_length(band)
    out = []
    for n, (a, b) in enumerate(cords):
        polys = [np.ascontiguousarray(_band_poly(a, b, band))]
        if gaps:
            for (p, over, under) in crossings:
                if under != n:
                    continue
                a = np.asarray(a, dtype=float)
                b = np.asarray(b, dtype=float)
                d = b - a
                gap = _gap_poly(p, d / np.linalg.norm(d), band, length)
                polys = _subtract_all(polys, gap)
        out.append([_loop(lp) for lp in polys])
    return out


def _subtract_all(polys: list, gap: np.ndarray) -> list:
    """Every band polygon with a gap rectangle cut out of it, as the pieces that are left.

    The gap sits inside the band, so it cuts the band it crosses in two; both pieces are kept,
    for the plait is the cord with a gap in it, not the cord with a piece missing.
    """
    out = []
    for poly in polys:
        a = mf.CrossSection([np.ascontiguousarray(poly)], mf.FillRule.NonZero)
        b = mf.CrossSection([np.ascontiguousarray(gap)], mf.FillRule.NonZero)
        for p in (a - b).to_polygons():
            p = np.asarray(p, dtype=float)
            if len(p) >= 3 and abs(polygon_area(p)) >= MIN_OPENING:
                out.append(p)
    return out


def _border_band(cell: float, band: float, x0, y0, x1, y1) -> np.ndarray:
    """The border cord: a rounded rectangle of half a cell in from the grid, as a band.

    The centre line runs half a cell in from the grid with corners of at least a quarter of a
    cell, so the outer cords run into it and the border hangs on the plait. The band is
    `band` wide round that centre line.
    """
    inset = 0.5 * cell
    r = max(TURN_FRACTION * cell, band)
    outer = _rounded_rect(x0 + inset, y0 + inset, x1 - inset, y1 - inset, r + 0.5 * band)
    inner = _rounded_rect(x0 + inset, y0 + inset, x1 - inset, y1 - inset, max(r - 0.5 * band, EPS))
    return np.concatenate([outer, inner[::-1]], axis=0)


def knot(cols: int, rows: int, cell: float, kind: str = "plait", band=None,
         gaps: bool = True) -> dict:
    """The plait on a grid of `cols` x `rows` cells of size `cell`.

    Returns `{"cords": the cords, "crossings": [(point, over, under)], "bands": the band of
    every cord, "size": (w, h)}`. The band is `cell * 0.35` wide by default. The cords run
    across and down through the middle of every cell, there are `cols + rows` of them, and
    over and under alternate along every cord. With `gaps` (the default) the band of each cord
    has a gap cut where it goes under; without it the cords stay joined. "border" adds the
    border cord to `bands`.
    """
    cols, rows, cell = int(cols), int(rows), float(cell)
    kind = str(kind)
    if kind not in KINDS:
        raise ValueError(tr("There is no knot called {k}.").format(k=kind))
    _check_grid(cols, rows, cell)
    band = _check_band(band, cell)
    w, h = cols * cell, rows * cell
    cords = _cords(cols, rows, cell, 0.0, 0.0, w, h)
    crossings = _crossings(cols, rows, cell, cords)
    _check_alternation(cords, crossings)
    bands = _bands(cords, crossings, band, 0.0, 0.0, w, h, gaps=gaps)
    if kind == "border":
        bands = bands + [[_border_band(cell, band, 0.0, 0.0, w, h)]]
    return {"cords": cords, "crossings": crossings, "bands": bands, "size": (w, h)}


def _check_alternation(cords: list, crossings: list) -> None:
    """Check that the over and under alternate along every cord, as the plait demands.

    Walking along a cord its crossings go over, under, over, under. The checkerboard of
    `_crossings` does this by construction - the cord of a row is over at i + j even and the
    cord of a column at i + j odd, and both flip as you step along - so this only checks it:
    a cord that crossed itself, or two crossings in a row that agreed, would mean the plait
    was drawn wrong.
    """
    along = {n: [] for n in range(len(cords))}
    for k, (p, a, b) in enumerate(crossings):
        along[a].append(k)
        along[b].append(k)
    for n in along:
        seq = sorted(along[n], key=lambda k: _along_param(cords[n], crossings[k][0]))
        states = ["O" if crossings[k][1] == n else "U" for k in seq]
        assert all(s != t for s, t in zip(states, states[1:])), \
            "the over and under do not alternate along a cord"
    assert all(a != b for (p, a, b) in crossings), "a cord crosses itself at a crossing"


def _along_param(cord, p: np.ndarray) -> float:
    """Where the point p sits along the cord: the parameter of the nearest end."""
    a = np.asarray(cord[0], dtype=float)
    b = np.asarray(cord[1], dtype=float)
    d = b - a
    long = float(np.linalg.norm(d))
    if long < EPS:
        return 0.0
    return float(np.dot(np.asarray(p, dtype=float) - a, d / long))


# --------------------------------------------------------------------------
#  the round knot
# --------------------------------------------------------------------------

def ring(n: int, r_in: float, r_out: float, band=None) -> dict:
    """A round knot: a plait of 2 strands around a ring with n crossings.

    n is even and at least 6. The two strands wind around the middle radius between r_in and
    r_out and cross n times, alternating over and under. Returns the same keys as `knot`; the
    cords are closed and there are two of them.
    """
    n = int(n)
    r_in, r_out = float(r_in), float(r_out)
    if not (RING_MIN <= n <= RING_MAX) or n % 2:
        raise ValueError(tr("A ring knot takes an even number of crossings from {a} to {b}; "
                            "{c} is not one.").format(a=RING_MIN, b=RING_MAX, c=n))
    if not (r_in > 0.0 and r_out > r_in):
        raise ValueError(tr("A ring must have an inner and an outer radius, the outer the "
                            "larger."))
    cell = r_out - r_in
    band = _check_band(band, 2.0 * cell)
    r_mid = 0.5 * (r_in + r_out)
    amp = 0.5 * (r_out - r_in)
    k = n // 2
    cords = []
    for phase in (0.0, math.pi):
        t = np.linspace(0.0, 2.0 * math.pi, 720, endpoint=False)
        r = r_mid + amp * np.cos(k * t + phase)
        cords.append(np.stack([r * np.cos(t), r * np.sin(t)], axis=1))
    crossings = _ring_crossings(n, r_mid, amp, k)
    bands = _ring_bands(cords, crossings, band, r_mid)
    return {"cords": cords, "crossings": crossings, "bands": bands,
            "size": (2.0 * r_out, 2.0 * r_out)}


def _ring_crossings(n: int, r_mid: float, amp: float, k: int) -> list:
    """The n crossings of the ring, where the two strands meet at the middle radius.

    The strands meet where cos(k t) = 0, so at t = (pi/2 + m pi) / k for m in 0..n-1; the
    first strand is over at the even ones and under at the odd, so they alternate.
    """
    out = []
    for m in range(n):
        t = (math.pi / 2.0 + m * math.pi) / k
        p = np.array([r_mid * math.cos(t), r_mid * math.sin(t)])
        out.append((p, 0, 1) if m % 2 == 0 else (p, 1, 0))
    return out


def _ring_bands(cords: list, crossings: list, band: float, r_mid: float) -> list:
    """The band of each strand of the ring, with the gaps cut where it goes under.

    The strand is a band of `band` wide round its winding; at a crossing where it goes under
    a gap is cut out of it, so the strand over runs through. The band is sampled along the
    winding and offset to both sides, which keeps it `band` wide however the strand turns.
    """
    out = []
    for n, cord in enumerate(cords):
        left, right = _offset_ring(cord, band)
        poly = np.concatenate([left, right[::-1]], axis=0)
        polys = [np.ascontiguousarray(poly)]
        for (p, over, under) in crossings:
            if under != n:
                continue
            polys = _subtract_all(polys, _ring_gap(p, band, r_mid))
        out.append([_loop(lp) for lp in polys])
    return out


def _offset_ring(cord: np.ndarray, band: float) -> tuple:
    """The two sides of a band of `band` wide round a closed winding."""
    cord = np.asarray(cord, dtype=float)
    d = np.gradient(cord, axis=0)
    nrm = np.stack([-d[:, 1], d[:, 0]], axis=1)
    nrm /= np.linalg.norm(nrm, axis=1)[:, None]
    half = 0.5 * float(band)
    return cord + nrm * half, cord - nrm * half


def _ring_gap(p: np.ndarray, band: float, r_mid: float) -> np.ndarray:
    """The rectangle cut out of a strand of the ring at a crossing where it goes under."""
    p = np.asarray(p, dtype=float)
    rad = p / max(np.linalg.norm(p), EPS)
    tan = np.array([-rad[1], rad[0]])
    length = _gap_length(band)
    a = p - tan * (0.5 * length) - rad * (0.5 * band)
    b = p + tan * (0.5 * length) - rad * (0.5 * band)
    c = p + tan * (0.5 * length) + rad * (0.5 * band)
    e = p - tan * (0.5 * length) + rad * (0.5 * band)
    return np.array([a, b, c, e], dtype=float)


# --------------------------------------------------------------------------
#  the job for the machine
# --------------------------------------------------------------------------

def knot_job(shape: str, size, cells, kind: str = "plait", mode: str = "engrave",
             band=None, frame: float = 4.0, slots: bool = False) -> dict:
    """The job for the machine: a Celtic knot to engrave or to cut from one sheet.

    shape is "rect" (size (w, h), cells (cols, rows), the cell the largest that fits, the
    knot centred) or "ring" (size the outer diameter, cells the crossings, the inner
    diameter half of the outer). mode "engrave" engraves the outlines of the bands; mode
    "cut" cuts the background away so the knot stays as one piece in its frame. Returns
    `{"cut": loops, "engrave": loops, "size": (w, h), "cords": the cords, "crossings": count}`.
    """
    shape = str(shape)
    mode = str(mode)
    kind = str(kind)
    if kind not in KINDS:
        raise ValueError(tr("There is no knot called {k}.").format(k=kind))
    if mode not in ("cut", "engrave"):
        raise ValueError(tr("A knot is either cut or engraved, not both."))
    if shape == "rect":
        return _rect_job(size, cells, kind, mode, band, frame, slots)
    if shape == "ring":
        return _ring_job(size, cells, mode, band, frame, slots)
    raise ValueError(tr("There is no knot of that shape."))


def _rect_job(size, cells, kind, mode, band, frame, slots) -> dict:
    """A rectangular knot panel or border, centred in the rectangle, in a frame if cut.

    The engraved knot shows the plait by cutting the gaps out of the cords; the cut one keeps
    its cords joined, so the knot hangs on the frame in one piece.
    """
    w, h = float(size[0]), float(size[1])
    cols, rows = int(cells[0]), int(cells[1])
    if w <= 0.0 or h <= 0.0:
        raise ValueError(tr("A knot must have a width and a height."))
    _check_grid(cols, rows, 1.0)
    cell = min(w / cols, h / rows)
    _check_grid(cols, rows, cell)
    frame = _check_frame(frame, w, h, mode)
    band = _check_band(band, cell)
    ox, oy = 0.5 * (w - cols * cell), 0.5 * (h - rows * cell)
    if mode == "engrave":
        made = _shift(knot(cols, rows, cell, kind=kind, band=band), ox, oy)
        return {"cut": [], "engrave": made["bands"], "size": (w, h), "cords": made["cords"],
                "crossings": len(made["crossings"])}
    made = _shift(knot(cols, rows, cell, kind=kind, band=band, gaps=False), ox, oy)
    return _cut_job(made, w, h, frame, slots, band)


def _shift(made: dict, dx: float, dy: float) -> dict:
    """The knot moved by (dx, dy), so it can be centred in the rectangle."""
    d = np.array([dx, dy])
    cords = [[np.asarray(a, dtype=float) + d, np.asarray(b, dtype=float) + d]
             for (a, b) in made["cords"]]
    return {"cords": cords,
            "crossings": [(np.asarray(p, dtype=float) + d, a, b)
                          for (p, a, b) in made["crossings"]],
            "bands": [[np.asarray(lp, dtype=float) + d for lp in pieces]
                      for pieces in made["bands"]],
            "size": made["size"]}


def _cut_job(made: dict, w: float, h: float, frame: float, slots: bool,
             band: float) -> dict:
    """The rectangular knot with its background cut away: the frame and the knot as one
    piece, the openings between the cords cut out.

    The cords run on to the frame and stay joined, so the background is the clean cells between
    them and the knot hangs on the frame in one piece. With `slots` the gaps at the crossings
    are engraved to show the plait instead of being left blank.
    """
    x0, y0, x1, y1 = frame, frame, w - frame, h - frame
    inner = mf.CrossSection([_rect(x0, y0, x1, y1)], mf.FillRule.NonZero)
    material = _union(made["bands"])
    holes = inner - material
    out = [_rect(0.0, 0.0, w, h)] + _loops(holes)
    engrave = _gap_loops(made, band) if slots else []
    return {"cut": out, "engrave": engrave, "size": (w, h), "cords": made["cords"],
            "crossings": len(made["crossings"])}


def _ring_job(size, cells, mode, band, frame, slots) -> dict:
    """A round knot of `cells` crossings in a disc of the outer diameter `size`.

    `size` is the outer diameter and `cells` the number of crossings; either may be given as
    a single number or as a sequence whose first item it is.
    """
    d = float(size[0] if isinstance(size, (list, tuple)) else size)
    n = int(cells[0] if isinstance(cells, (list, tuple)) else cells)
    if d <= 0.0:
        raise ValueError(tr("A ring must have a diameter."))
    r_out = 0.5 * d
    r_in = 0.25 * d
    made = ring(n, r_in, r_out, band=band)
    if mode == "engrave":
        return {"cut": [], "engrave": made["bands"], "size": (d, d), "cords": made["cords"],
                "crossings": n}
    return _ring_cut_job(made, d, r_in, slots)


def _ring_cut_job(made: dict, d: float, r_in: float, slots: bool) -> dict:
    """The round knot with its background cut away: the plait as one piece in its ring.

    The disc in the middle is left in one piece, so the strands - which wind from the inner
    radius to the outer - hang on it and the knot comes out in one piece.
    """
    r_out = 0.5 * d
    annulus = mf.CrossSection([_circle(r_out), _circle(r_in)], mf.FillRule.NonZero)
    material = _union(made["bands"])
    holes = annulus - material
    out = [_circle(r_out), _circle(r_in)] + _loops(holes)
    return {"cut": out, "engrave": [], "size": (d, d), "cords": made["cords"],
            "crossings": len(made["crossings"])}


def _union(bands: list) -> mf.CrossSection:
    """The union of all the band polygons as one cross-section (the material of the knot).

    `bands` is one list of polygons per cord; every polygon of every cord is material.
    """
    polys = []
    for pieces in bands:
        for lp in pieces:
            lp = np.asarray(lp, dtype=float)
            if len(lp) >= 3:
                polys.append(np.ascontiguousarray(lp))
    if not polys:
        return mf.CrossSection([], mf.FillRule.NonZero)
    return mf.CrossSection(polys, mf.FillRule.NonZero)


def _loops(cs: mf.CrossSection) -> list:
    """The polygons of a cross-section as closed loops, the slivers left out."""
    out = []
    for poly in cs.to_polygons():
        poly = np.asarray(poly, dtype=float)
        if len(poly) >= 3 and abs(polygon_area(poly)) >= MIN_OPENING:
            out.append(_loop(poly))
    return out


def _gap_loops(made: dict, band: float) -> list:
    """The gap lines at the under-crossings, engraved so the plait shows in cut mode.

    A gap is the rectangle that would be cut out of the cord under at a crossing; with `slots`
    the cords stay joined and these rectangles are engraved instead, one per crossing, each as
    its own band the way the engrave loops are. The crossings of `made` are already in sheet
    coordinates, so they are used as they are.
    """
    gap = _gap_length(band)
    out = []
    for (p, a, b) in made["crossings"]:
        cord = made["cords"][b]
        d = np.asarray(cord[1], dtype=float) - np.asarray(cord[0], dtype=float)
        poly = _gap_poly(np.asarray(p, dtype=float), d / np.linalg.norm(d), band, gap)
        out.append([poly])
    return out