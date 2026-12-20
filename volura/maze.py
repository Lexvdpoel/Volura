"""Mazes for the laser and the mill: a maze on a grid or on a disc, cut or engraved.

A maze is a perfect maze - every cell reachable from every other, one way out of every
dead end - drawn in millimetres with the bottom-left at the origin and Y up. `grid_maze`
walks a rectangular grid with an iterative recursive backtracker (a randomised depth first
search with an explicit stack, so a 200 x 200 maze builds without recursion) and
`theta_maze` the same walk on a circular maze whose rings keep the cell width roughly
constant: a ring doubles its sectors when its sectors grow wider than twice the ring width.

The entrance sits in the middle of the bottom edge cell (grid) or of the outer ring
(theta), the exit in the middle of the top edge cell or of the innermost ring, whose gap
leads to the middle of the disc. `grid_lines` and `theta_lines` hand back the wall centre
lines - the frame with the entrance and exit gaps open - and `maze_job` turns them into the
job for the machine: the lines engraved as they are, or - when the walls are to be cut - the
walls as material of a width and the corridors between them as the openings that are cut
out, the frame holding the walls together as the maze comes out of the sheet. Both shapes
come out with their bottom-left at the origin: a grid maze in its width and height, a disc
maze in the square of its diameter.
"""
from __future__ import annotations

import math
import random
from collections import deque

import manifold3d as mf
import numpy as np

from .i18n import tr
from .vector2d import polygon_area

#: the number of cells a side of a grid maze may have at most, and at least
CELLS_MIN, CELLS_MAX = 2, 200
#: the number of rings a circular maze may have at most, and at least
RINGS_MIN, RINGS_MAX = 2, 60
#: mm, the width and the height of a grid maze and the diameter of a circular one
MAZE_MIN, MAZE_MAX = 20.0, 1000.0
#: mm, the width of a wall the dialog offers
WALL_MIN, WALL_MAX = 0.3, 20.0
#: mm, the width of the frame around the maze the dialog offers
FRAME_MIN, FRAME_MAX = 0.0, 100.0
#: the number of sectors the innermost ring of a circular maze starts with
SECTORS_MIN, SECTORS_MAX = 1, 24
#: mm², an opening smaller than this is a sliver and stays in the sheet
MIN_OPENING = 1.0
#: mm, two ends closer than this are the same end
EPS = 1e-6
#: degrees, an arc is sampled every this many degrees
ARC_STEP = 3.0
#: the sides of the polygon that stands in for a disc at a joint of the walls
DISC_SIDES = 16
#: the shapes of a maze the dialog offers, in the order it offers them
KINDS = ("grid", "theta")


# --------------------------------------------------------------------------
#  the grid maze
# --------------------------------------------------------------------------

def _neighbours(cell, cols, rows):
    """The cells next to `cell` and the wall record between them and each of them.

    A wall record names the cell edge that stands between two cells: ("h", x, y) between
    (x, y) and (x, y + 1), ("v", x, y) between (x, y) and (x + 1, y).
    """
    x, y = cell
    out = []
    if x + 1 < cols:
        out.append(((x + 1, y), ("v", x, y)))
    if x > 0:
        out.append(((x - 1, y), ("v", x - 1, y)))
    if y + 1 < rows:
        out.append(((x, y + 1), ("h", x, y)))
    if y > 0:
        out.append(((x, y - 1), ("h", x, y - 1)))
    return out


def grid_maze(cols, rows, seed=1, braid=0.0) -> dict:
    """A perfect maze on a grid of cols x rows cells, as cell-edge records of its walls.

    The walk is an iterative recursive backtracker over `random.Random(seed)`, so the same
    start gives the same maze and a 200 x 200 grid builds without recursion. `braid` (0 to
    1) removes that part of the dead ends by knocking out one of their walls: 0 is the
    perfect maze with one solution, 1 leaves hardly any dead end at all. The entrance is in
    the middle of the bottom edge cell, the exit in the middle of the top edge cell.

    Returns `{"cols", "rows", "walls", "entrance", "exit"}`; `walls` is the set of the
    interior walls that remain, as the cell-edge records of `_neighbours`.
    """
    cols, rows = int(cols), int(rows)
    if not (CELLS_MIN <= cols <= CELLS_MAX and CELLS_MIN <= rows <= CELLS_MAX):
        raise ValueError(tr("A maze has between {a} and {b} cells on a side.")
                         .format(a=CELLS_MIN, b=CELLS_MAX))
    braid = min(1.0, max(0.0, float(braid)))
    rng = random.Random(int(seed))
    walls = {("h", x, y) for x in range(cols) for y in range(rows - 1)}
    walls |= {("v", x, y) for x in range(cols - 1) for y in range(rows)}
    entrance, exit_ = (cols // 2, 0), (cols // 2, rows - 1)
    visited = {entrance}
    stack = [entrance]
    while stack:                                # the walk: depth first, never recursing
        cell = stack[-1]
        options = [(n, e) for n, e in _neighbours(cell, cols, rows) if n not in visited]
        if not options:
            stack.pop()
            continue
        nxt, edge = options[rng.randrange(len(options))]
        walls.discard(edge)
        visited.add(nxt)
        stack.append(nxt)
    if braid > 0.0:                             # knock the dead ends open, some of them
        dead = [c for c in ((x, y) for x in range(cols) for y in range(rows))
                if sum(1 for _, e in _neighbours(c, cols, rows) if e not in walls) == 1]
        rng.shuffle(dead)
        for cell in dead:
            if rng.random() < braid:
                closed = [e for _, e in _neighbours(cell, cols, rows) if e in walls]
                if closed:
                    walls.discard(closed[rng.randrange(len(closed))])
    return {"cols": cols, "rows": rows, "walls": walls, "entrance": entrance, "exit": exit_}


def solve(maze) -> list:
    """The shortest way from the entrance to the exit of `maze`, as the cells it walks.

    A breadth first search over the open edges - the interior walls that do not remain -
    so the path is the one with the fewest steps; an empty list when there is none. It
    walks a grid maze and a circular maze alike, the neighbours of a cell coming from
    `_neighbours` or `_tnighbours`.
    """
    if "cols" in maze:
        cols, rows, walls = int(maze["cols"]), int(maze["rows"]), maze["walls"]
        near = lambda cell: _neighbours(cell, cols, rows)  # noqa: E731
    else:
        counts, walls = list(maze["counts"]), maze["walls"]
        near = lambda cell: _tnighbours(cell, counts)  # noqa: E731
    entrance, exit_ = tuple(maze["entrance"]), tuple(maze["exit"])
    before = {entrance: None}
    queue = deque([entrance])
    while queue:
        cell = queue.popleft()
        if cell == exit_:
            break
        for nxt, edge in near(cell):
            if edge not in walls and nxt not in before:
                before[nxt] = cell
                queue.append(nxt)
    if exit_ not in before:
        return []
    path = [exit_]
    while before[path[-1]] is not None:
        path.append(before[path[-1]])
    path.reverse()
    return path


def _grid_segments(maze, cx, cy):
    """The wall centre lines of `maze` as two-point tuples, the cell `cx` by `cy` mm.

    The outer frame is there with the entrance and exit gaps open - a gap as wide as the
    cell it stands in - and the interior walls that remain as the records of the maze.
    """
    cols, rows = int(maze["cols"]), int(maze["rows"])
    w, h = cols * cx, rows * cy
    bx0, bx1 = maze["entrance"][0] * cx, (maze["entrance"][0] + 1) * cx
    tx0, tx1 = maze["exit"][0] * cx, (maze["exit"][0] + 1) * cx
    segs = [(0.0, 0.0, bx0, 0.0), (bx1, 0.0, w, 0.0),          # the bottom with its gap
            (0.0, h, tx0, h), (tx1, h, w, h),                  # the top with its gap
            (0.0, 0.0, 0.0, h), (w, 0.0, w, h)]                # the two sides
    for kind, x, y in maze["walls"]:
        if kind == "h":
            segs.append((x * cx, (y + 1) * cy, (x + 1) * cx, (y + 1) * cy))
        else:
            segs.append(((x + 1) * cx, y * cy, (x + 1) * cx, (y + 1) * cy))
    return segs


def _merged(segs):
    """The segments as (2, 2) arrays, collinear neighbours joined into one longer one."""
    groups = {}
    for x0, y0, x1, y1 in segs:
        if abs(x0 - x1) < EPS:
            key, lo, hi = ("v", round(x0, 6)), min(y0, y1), max(y0, y1)
        else:
            key, lo, hi = ("h", round(y0, 6)), min(x0, x1), max(x0, x1)
        if hi - lo > EPS:
            groups.setdefault(key, []).append((lo, hi))
    out = []
    for (kind, fixed), runs in groups.items():
        runs.sort()
        start, end = runs[0]
        for lo, hi in runs[1:]:
            if lo <= end + EPS:
                end = max(end, hi)
            else:
                out.append((kind, fixed, start, end))
                start, end = lo, hi
        out.append((kind, fixed, start, end))
    segs = []
    for kind, fixed, start, end in out:
        segs.append(np.array([[fixed, start], [fixed, end]]) if kind == "v"
                    else np.array([[start, fixed], [end, fixed]]))
    return segs


def grid_lines(maze, cell) -> list:
    """The wall centre lines of `maze` in mm, the cell `cell` mm wide.

    The outer frame is there with the entrance and exit gaps open; walls that lie in the
    same line and touch are merged into one longer segment, so the machine cuts fewer,
    longer lines than there are walls.
    """
    cell = float(cell)
    if cell <= 0.0:
        raise ValueError(tr("A cell must be wider than nothing."))
    return _merged(_grid_segments(maze, cell, cell))


# --------------------------------------------------------------------------
#  the circular maze
# --------------------------------------------------------------------------

def _ring_counts(rings, sectors0):
    """The sectors of every ring: a ring doubles when its sectors grow too wide.

    Ring k (0 the innermost) has n_k sectors with n_0 = sectors0; the mid radius of ring k
    is (k + 0.5) ring widths from the centre, so its sectors are wider than twice the ring
    width exactly when pi * (k + 0.5) > n_{k-1} - the ring width cancels and the counts do
    not depend on it.
    """
    counts = [int(sectors0)]
    for k in range(1, rings):
        counts.append(counts[-1] * 2 if math.pi * (k + 0.5) > counts[-1] else counts[-1])
    return counts


def _tnighbours(cell, counts):
    """The cells next to `cell` of the circular maze and the wall record between them.

    A cell stands next to the two cells of the same ring and to the overlapping cells of
    the next ring out; a ring of the next size up has one or two cells per cell here. The
    records: ("s", k, i) the spoke between the sectors i and i + 1 of ring k, ("r", k, j)
    the arc of sector j of ring k + 1 on the circle between the rings.
    """
    k, i = cell
    n = counts[k]
    out = [((k, (i + 1) % n), ("s", k, i)), ((k, (i - 1) % n), ("s", k, (i - 1) % n))]
    if k + 1 < len(counts):
        m = counts[k + 1] // counts[k]
        for t in range(m):
            out.append(((k + 1, i * m + t), ("r", k, i * m + t)))
    if k > 0:
        out.append(((k - 1, i // (counts[k] // counts[k - 1])), ("r", k - 1, i)))
    return out


def theta_maze(rings, sectors0=6, seed=1, braid=0.0) -> dict:
    """A perfect maze on a disc of `rings` rings, as wall records like `grid_maze`.

    The innermost ring has `sectors0` sectors and every ring out has the sectors of the
    ring before it or twice as many, so the cells keep roughly the same width; the same
    backtracker as the grid maze walks it, and the same `braid` that opens that part of the
    dead ends. The entrance is a cell of the outer ring, the exit a cell of the innermost
    ring: a gap in the circle around the middle leads to it.

    Returns `{"rings", "counts", "walls", "entrance", "exit"}` with `counts` the sectors of
    every ring.
    """
    rings = int(rings)
    if not (RINGS_MIN <= rings <= RINGS_MAX):
        raise ValueError(tr("A circular maze has between {a} and {b} rings.")
                         .format(a=RINGS_MIN, b=RINGS_MAX))
    sectors0 = int(sectors0)
    if not (SECTORS_MIN <= sectors0 <= SECTORS_MAX):
        raise ValueError(tr("A ring of the maze has between {a} and {b} cells.")
                         .format(a=SECTORS_MIN, b=SECTORS_MAX))
    braid = min(1.0, max(0.0, float(braid)))
    counts = _ring_counts(rings, sectors0)
    rng = random.Random(int(seed))
    walls = {("s", k, i) for k in range(rings) for i in range(counts[k])}
    walls |= {("r", k, j) for k in range(rings - 1) for j in range(counts[k + 1])}
    visited = {(0, 0)}
    stack = [(0, 0)]
    while stack:
        cell = stack[-1]
        options = [(n, e) for n, e in _tnighbours(cell, counts) if n not in visited]
        if not options:
            stack.pop()
            continue
        nxt, edge = options[rng.randrange(len(options))]
        walls.discard(edge)
        visited.add(nxt)
        stack.append(nxt)
    if braid > 0.0:                             # knock the dead ends open, some of them
        cells = [(k, i) for k in range(rings) for i in range(counts[k])]
        dead = [c for c in cells
                if sum(1 for _, e in _tnighbours(c, counts) if e not in walls) == 1]
        rng.shuffle(dead)
        for cell in dead:
            if rng.random() < braid:
                closed = [e for _, e in _tnighbours(cell, counts) if e in walls]
                if closed:
                    walls.discard(closed[rng.randrange(len(closed))])
    return {"rings": rings, "counts": counts, "walls": walls,
            "entrance": (rings - 1, 0), "exit": (0, 0)}


def _arc_points(r, a0, a1) -> np.ndarray:
    """An arc of radius `r` from angle `a0` to `a1` (radians), sampled every ARC_STEP."""
    steps = max(2, int(math.ceil(abs(a1 - a0) / math.radians(ARC_STEP))))
    t = np.linspace(a0, a1, steps + 1)
    return np.stack([r * np.cos(t), r * np.sin(t)], axis=1)


def _arc_polys(r, n, open_sectors):
    """The wall arcs of the circle of radius `r` in `n` sectors: the sectors that are not
    open, merged into runs, so a wall is one arc and not one per sector."""
    if n <= 0 or len(open_sectors) >= n:
        return []
    wall = set(range(n)) - set(open_sectors)
    if len(wall) == n:
        return [_arc_points(r, 0.0, 2.0 * math.pi)]
    after = min(set(range(n)) - wall)            # an open sector: the runs never wrap it
    out, start, run = [], None, 0
    for k in range(1, n + 1):
        j = (after + k) % n
        if j in wall:
            if run == 0:
                start = j
            run += 1
        elif run:
            out.append((start, run))
            run = 0
    if run:
        out.append((start, run))
    return [_arc_points(r, s * 2.0 * math.pi / n, (s + run) * 2.0 * math.pi / n)
            for s, run in out]


def theta_lines(maze, ring_w) -> list:
    """The wall lines of `theta_maze` as polylines in mm, the ring `ring_w` mm wide.

    The arcs are sampled every ARC_STEP degrees and the radial walls are two-point
    segments; the outermost circle is the frame and has the entrance gap open, the small
    circle around the centre has the exit gap open.
    """
    ring_w = float(ring_w)
    if ring_w <= 0.0:
        raise ValueError(tr("A ring must be wider than nothing."))
    rings, counts, walls = int(maze["rings"]), list(maze["counts"]), maze["walls"]

    def radius(k):
        return 0.5 * ring_w + k * ring_w

    polys = []
    for k in range(rings + 1):                  # the circle at every radius, gaps open
        if k == 0:
            n, open_ = counts[0], {maze["exit"][1] % counts[0]}
        elif k == rings:
            n, open_ = counts[rings - 1], {maze["entrance"][1] % counts[rings - 1]}
        else:
            n = counts[k]
            open_ = {j for j in range(n) if ("r", k - 1, j) not in walls}
        polys += _arc_polys(radius(k), n, open_)
    for k in range(rings):                      # the spokes between the sectors
        n = counts[k]
        for i in range(n):
            if ("s", k, i) in walls:
                a = (i + 1) * 2.0 * math.pi / n
                polys.append(np.array([[radius(k) * math.cos(a), radius(k) * math.sin(a)],
                                       [radius(k + 1) * math.cos(a),
                                        radius(k + 1) * math.sin(a)]]))
    return polys


def _theta_path(path, ring_w, counts) -> np.ndarray:
    """The way out of a circular maze as a polyline that follows its corridors.

    A step along a ring follows the arc of that ring the short way round; a step to the
    next ring goes radially, at the middle of the smaller (outer) of the two cells, after
    an arc to that angle - so the line never cuts through a curved wall the way a chord
    between two cell centres does.
    """
    def rad(k):
        return 0.5 * ring_w + (k + 0.5) * ring_w

    def mid(k, i):
        return (i + 0.5) * 2.0 * math.pi / counts[k]

    def arc(r, a0, a1):
        da = math.remainder(a1 - a0, 2.0 * math.pi)
        n = max(1, int(abs(math.degrees(da)) / ARC_STEP))
        return [(r * math.cos(a0 + da * s / n), r * math.sin(a0 + da * s / n))
                for s in range(1, n + 1)]

    if not path:
        return np.zeros((0, 2))
    k, i = path[0]
    ang = mid(k, i)
    pts = [(rad(k) * math.cos(ang), rad(k) * math.sin(ang))]
    for k2, i2 in path[1:]:
        if k2 == k:
            pts += arc(rad(k), ang, mid(k2, i2))
            ang = mid(k2, i2)
        else:
            outer = (k2, i2) if k2 > k else (k, i)
            a = mid(*outer)
            pts += arc(rad(k), ang, a)          # along the ring to the radial door
            pts.append((rad(k2) * math.cos(a), rad(k2) * math.sin(a)))
            ang = a
            pts += arc(rad(k2), ang, mid(k2, i2))
            ang = mid(k2, i2)
        k, i = k2, i2
    return np.array(pts, dtype=float)


# --------------------------------------------------------------------------
#  the job for the machine
# --------------------------------------------------------------------------

def check_job(kind, size, cells, mode="engrave", wall=1.5, frame=3.0, sectors=6) -> None:
    """The refusals of `maze_job` without building the maze, so the dialog shows them too.

    A cell smaller than twice the wall leaves a corridor too narrow to walk, and a frame of
    half a cell or more stands over the middle of the edge cells; both are refused in cut
    mode, where the walls are material and the frame is the outer wall of the maze.
    """
    kind, mode = str(kind), str(mode)
    if kind not in KINDS:
        raise ValueError(tr("There is no maze of that shape."))
    if mode not in ("cut", "engrave"):
        raise ValueError(tr("There is no way of working a maze like that."))
    wall, frame = float(wall), float(frame)
    if wall <= 0.0:
        raise ValueError(tr("A wall must be wider than nothing."))
    if frame < 0.0:
        raise ValueError(tr("The frame cannot be narrower than nothing."))
    if kind == "grid":
        w, h = float(size[0]), float(size[1])
        cols, rows = int(cells[0]), int(cells[1])
        if not (w > 0.0 and h > 0.0):
            raise ValueError(tr("A maze must have a width and a height."))
        if not (CELLS_MIN <= cols <= CELLS_MAX and CELLS_MIN <= rows <= CELLS_MAX):
            raise ValueError(tr("A maze has between {a} and {b} cells on a side.")
                             .format(a=CELLS_MIN, b=CELLS_MAX))
        if mode == "cut":
            _frame_room(frame, min(w, h))
            cell = min((w - 2.0 * frame) / cols, (h - 2.0 * frame) / rows)
            _cut_room(cell, wall)
    else:
        d = float(size[0])
        rings = int(cells[0])
        sectors = int(sectors)
        if not d > 0.0:
            raise ValueError(tr("A maze must have a diameter."))
        if not (RINGS_MIN <= rings <= RINGS_MAX):
            raise ValueError(tr("A circular maze has between {a} and {b} rings.")
                             .format(a=RINGS_MIN, b=RINGS_MAX))
        if not (SECTORS_MIN <= sectors <= SECTORS_MAX):
            raise ValueError(tr("A ring of the maze has between {a} and {b} cells.")
                             .format(a=SECTORS_MIN, b=SECTORS_MAX))
        if mode == "cut":
            _frame_room(frame, d)
            _cut_room((d - 2.0 * frame) / (2.0 * rings + 1.0), wall)


def _frame_room(frame, side) -> None:
    """The refusal of a frame that takes more than a quarter of the shortest side away
    from each edge: the maze would be lost in it."""
    if frame >= 0.25 * float(side):
        raise ValueError(tr("A frame of {f} mm is too wide for a maze of {s} mm: keep it under "
                            "a quarter of the size.")
                         .format(f=f"{frame:g}", s=f"{float(side):g}"))


def _cut_room(cell, wall) -> None:
    """The refusal of cut mode: a cell too fine for its walls.

    The frame stands outside the cells - the cells fill the size less the frame - so every
    corridor, the ones along the edge too, is a cell less one wall wide.
    """
    if cell < 2.0 * wall:
        raise ValueError(tr("A cell of {c} mm is too small for walls of {w} mm: a cell must "
                            "be at least twice as wide as a wall.")
                         .format(c=f"{cell:.3g}", w=f"{wall:g}"))


def _loop(loop) -> np.ndarray:
    """A closed loop the way round the worksheet fills it, counter clockwise."""
    loop = np.asarray(loop, dtype=float)
    return loop[::-1].copy() if polygon_area(loop) < 0.0 else loop


def _disc(cx, cy, r):
    """A regular polygon of DISC_SIDES sides that stands in for a disc of radius `r`."""
    t = np.arange(DISC_SIDES) * (2.0 * math.pi / DISC_SIDES)
    return np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], axis=1)


def _buffered(segs, wall):
    """The segments as material of width `wall`: a rectangle per segment and a disc at
    every end, so the corners and the joints where walls meet close up round."""
    half = 0.5 * float(wall)
    shapes, ends = [], []
    for a, b in segs:
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        ends += [a, b]
        d = b - a
        length = float(np.hypot(*d))
        if length <= EPS:
            continue
        nx, ny = -d[1] / length * half, d[0] / length * half
        shapes.append(np.array([a - (nx, ny), b - (nx, ny), b + (nx, ny), a + (nx, ny)]))
    seen = set()
    for x, y in ends:
        key = (round(float(x), 4), round(float(y), 4))
        if key not in seen:
            seen.add(key)
            shapes.append(_disc(float(x), float(y), half))
    return shapes


def _cross(shapes):
    """The shapes as one cross-section: the overlapping ones united by the nonzero rule."""
    return mf.CrossSection([np.ascontiguousarray(s) for s in shapes], mf.FillRule.NonZero)


def _openings(region, walls):
    """The openings of the maze: the region less the walls, in closed loops.

    The loops smaller than `MIN_OPENING` are slivers where walls almost meet: they stay
    in the sheet, so the maze comes out of the machine in one piece.
    """
    holes = region if not walls else region - walls
    out = []
    for poly in holes.to_polygons():
        poly = np.asarray(poly, dtype=float)
        if len(poly) >= 3 and abs(polygon_area(poly)) >= MIN_OPENING:
            out.append(_loop(poly))
    return out


def _notched_rect(w, h, frame, gap_b, gap_t=None):
    """The outer rectangle with the entrance gap (and, given, the exit gap) cut through the
    frame."""
    bx0, bx1 = gap_b
    pts = [(0.0, 0.0)]
    if bx0 > 0.0:
        pts.append((bx0, 0.0))
    pts += [(bx0, frame), (bx1, frame)]
    if bx1 < w:
        pts += [(bx1, 0.0), (w, 0.0)]
    pts.append((w, h))
    if gap_t is not None:
        tx0, tx1 = gap_t
        if tx1 < w:
            pts += [(tx1, h), (tx1, h - frame)]
        pts += [(tx0, h - frame), (tx0, h)]
    pts.append((0.0, h))
    out = []
    for p in pts:
        if not out or abs(p[0] - out[-1][0]) > EPS or abs(p[1] - out[-1][1]) > EPS:
            out.append(p)
    if len(out) > 1 and abs(out[0][0] - out[-1][0]) < EPS and abs(out[0][1] - out[-1][1]) < EPS:
        out.pop()
    return np.array(out)


def _notched_disc(r, frame, a0, a1):
    """The outer disc with the entrance gap cut through the frame: a wedge out of it."""
    if frame <= EPS:
        return _arc_points(r, 0.0, 2.0 * math.pi)
    pts = [tuple(p) for p in _arc_points(r, a1, a0 + 2.0 * math.pi)]
    pts += [tuple(p) for p in _arc_points(r - frame, a0, a1)[1:]]
    out = []
    for p in pts:
        if not out or abs(p[0] - out[-1][0]) > EPS or abs(p[1] - out[-1][1]) > EPS:
            out.append(p)
    return np.array(out)


def maze_job(kind, size, cells, seed=1, braid=0.0, mode="engrave", wall=1.5, frame=3.0,
             sectors=6, solution=False) -> dict:
    """The job for the machine: a maze of one of the shapes, cut or engraved.

    `size` is (w, h) for "grid" - the cells follow from `cells` = (cols, rows) - or the
    diameter for "theta", with `cells` = (rings,) and `sectors` the cells of the ring around
    the middle. With mode "engrave" the wall lines are engraved as they are. With mode "cut"
    the walls become material of width `wall`, united with a frame of width `frame`: `cut`
    then holds the outer outline with the entrance and exit gaps and the closed loop of every
    opening between the walls, and `openings` says how many there are, the frame holding the
    walls together as the maze comes out of the sheet.

    `solution` adds the way out of the maze as one polyline through the middle of the
    cells, for a layer of its own. Returns `{"cut", "engrave", "solution", "openings",
    "size"}`.
    """
    kind = str(kind)
    check_job(kind, size, cells, mode=mode, wall=wall, frame=frame, sectors=sectors)
    mode = str(mode)
    wall, frame = float(wall), float(frame)
    if kind == "grid":
        w, h = float(size[0]), float(size[1])
        cols, rows = int(cells[0]), int(cells[1])
        cx, cy = w / cols, h / rows
        mz = grid_maze(cols, rows, seed, braid)
        lines = _merged(_grid_segments(mz, cx, cy))
        path = solve(mz)
        sol = ([np.array([((x + 0.5) * cx, (y + 0.5) * cy) for x, y in path])]) \
            if solution and len(path) else []
        if mode == "engrave":
            return {"cut": [], "engrave": lines, "solution": sol, "openings": 0,
                    "size": (w, h)}
        # the cells fill the size less the frame, so the corridors along the edge are as
        # wide as the others; the outer wall lines stay and merge with the frame
        cx, cy = (w - 2.0 * frame) / cols, (h - 2.0 * frame) / rows
        # the way out of a grid maze ends at the top: cutting it through the frame as well
        # would cut the sheet in two along the solution, so the exit stays a niche in the
        # frame - open to the frame when the frame is at least a wall wide, else closed
        top = rows * cy
        segs = _merged(_grid_segments(mz, cx, cy))
        if frame < wall:                        # no gap at the top: close the top line
            segs = [s for s in segs if not (abs(s[0][1] - top) < EPS and abs(s[1][1] - top) < EPS)]
            segs.append(((0.0, top), (cols * cx, top)))
        segs = [((a[0] + frame, a[1] + frame), (b[0] + frame, b[1] + frame)) for a, b in segs]
        shapes = _buffered(segs, wall)
        inner = _cross([[(frame, frame), (w - frame, frame),
                         (w - frame, h - frame), (frame, h - frame)]])
        loops = _openings(inner, _cross(shapes))
        half = 0.5 * wall
        ex = mz["entrance"][0]
        outline = _notched_rect(w, h, frame,
                                (frame + ex * cx + half, frame + (ex + 1) * cx - half), None)
        sol = ([np.array([(frame + (x + 0.5) * cx, frame + (y + 0.5) * cy) for x, y in path])]
               if solution and len(path) else [])
        return {"cut": [outline] + loops, "engrave": [], "solution": sol,
                "openings": len(loops), "size": (w, h)}
    d = float(size[0])
    rings = int(cells[0])
    # cut: the rings fill the disc less the frame, so the outer ring is as wide as the rest
    ring_w = (d - (2.0 * frame if mode == "cut" else 0.0)) / (2.0 * rings + 1.0)
    mz = theta_maze(rings, sectors0=int(sectors), seed=int(seed), braid=braid)
    lines = theta_lines(mz, ring_w)
    path = solve(mz)
    sol = [_theta_path(path, ring_w, mz["counts"])] if solution and len(path) else []
    at = np.array([0.5 * d, 0.5 * d], dtype=float)   # a disc maze is drawn round the origin
    if mode == "engrave":
        return {"cut": [], "engrave": [q + at for q in lines], "solution": [q + at for q in sol],
                "openings": 0, "size": (d, d)}
    r = d / 2.0
    ri = r - frame                              # the outer circle of the walls
    segs = []
    for poly in lines:
        pts = np.asarray(poly, dtype=float)
        segs += [(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
    shapes = _buffered(segs, wall)
    t = np.linspace(0.0, 2.0 * math.pi, 361)[:-1]
    inner = _cross([np.stack([ri * np.cos(t), ri * np.sin(t)], axis=1)])
    loops = _openings(inner, _cross(shapes))
    n = mz["counts"][rings - 1]
    a0 = mz["entrance"][1] * 2.0 * math.pi / n
    da = 0.5 * wall / max(ri, EPS)              # the gap less half a wall at each side
    cut = [_notched_disc(r, frame, a0 + da, a0 + 2.0 * math.pi / n - da)] + loops
    return {"cut": [q + at for q in cut], "engrave": [], "solution": [q + at for q in sol],
            "openings": len(loops), "size": (d, d)}