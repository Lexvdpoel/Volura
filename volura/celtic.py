"""Celtic knotwork for the laser and the mill: plaited panels, borders and round knots.

Celtic knotwork is a plait of cords that pass over and under each other. This module draws it
the classic way, on a lattice of nodes, in millimetres with the bottom-left at the origin and
Y up, and shows the crossings with a gap in the cord that goes under, the way a plait is
drawn.

The construction (one consistent rule, stated here so the tests can check it):

- The lattice has a node at every (x, y) with 0 <= x <= 2 * cols and 0 <= y <= 2 * rows, half
  a cell apart. A node with x + y odd inside the lattice is a crossing; a node with x + y odd
  on the border is a reflection point; the nodes with x + y even are never visited.
- A cord walks diagonally from node to node. At a crossing it goes straight on; at a
  reflection it bounces off the border: dx flips at x = 0 or 2 * cols, dy at y = 0 or
  2 * rows. A break is a crossing turned into a reflection by the pattern: an "h" break flips
  dy there, a "v" break flips dx. `pattern_breaks` gives the breaks of the presets - none for
  a plain plait, "h" breaks along the middle row for a border, both for a panel - and a cord
  walks on until it is back where it started, so every cord is closed.
- At a crossing the two passes - the one with dx * dy = +1 and the one with dx * dy = -1 -
  cross at right angles. The "/" pass is over when x is even and under when x is odd, the
  "\\" pass the other way round, so over and under alternate along every cord: a straight
  step flips the parity of x and a reflection keeps it. A cord may cross itself - then it is
  over at one of its own passes and under at the other - and a plain plait of cols x rows has
  gcd(cols, rows) of cords, the two passes of a crossing sitting on two cords where it does
  not cross itself.
- The corners at the reflections and the breaks are rounded: at each of them a cubic Bezier
  from the midpoint of the incoming step to the midpoint of the outgoing step that runs on
  along those steps and touches the node, sampled about every 0.5 mm; the crossings lie in
  the middle of the straight runs and stay exactly on their nodes. The cord touching its
  nodes is what makes the band at a border reflection reach half a band into the frame, so a
  cut knot hangs on it however narrow the band is.
- The band is `cell * 0.35` wide by default, the cord as material: the rectangle of every
  segment plus a round disc at the joints, united with manifold3d. At a crossing the cord
  that goes under gets a gap: the local stretch of the cord over - from the midpoint of its
  incoming step to the midpoint of its outgoing step - buffered by band / 2 + gap (gap =
  0.3 * band) is taken out of it, and the cord over runs through.
- A ring is the same lattice as a strip, periodic in x - there is no reflection in x - with
  the crossings at the middle and the reflections at the inner and the outer edge; the
  mapping to the ring sends a node to angle 2 * pi * x / (2 * n) and radius r_in + (r_out -
  r_in) * y / 2, and the bands curve with it.
- `knot` hands back the cords, the crossings with over and under, and the bands with the
  gaps; `ring` does the same for a round knot; `knot_job` turns either into the loops for the
  machine: the band outlines to engrave, or - in cut mode - the background cut away so the
  knot stays as one piece in its frame: the lattice border lies on the inner edge of the
  frame so the bands at the reflections hold on to it, and the gap lines at the under-
  crossings go on the engrave list when the crossings are engraved.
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
#: the gap the cord over keeps clear of the cord under at a crossing, a part of a band
GAP_FRACTION = 0.3
#: mm, two points closer than this are the same point
EPS = 1e-9
#: mm, the thickness of the engraved gap lines in cut mode
GAP_LINE = 0.2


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


def _disc(p, r: float, n: int = 24) -> np.ndarray:
    """A closed polygon approximating a disc of radius r round the point p."""
    return _circle(r, n) + np.asarray(p, dtype=float)


def _loop(loop) -> np.ndarray:
    """A closed loop the way round the worksheet fills it, counter clockwise."""
    loop = np.asarray(loop, dtype=float)
    return loop[::-1].copy() if polygon_area(loop) < 0.0 else loop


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


def _capsule(a, b, r: float) -> list:
    """The pieces of the capsule round the segment a - b: the rectangle and the round ends."""
    return [_band_poly(a, b, 2.0 * r), _disc(a, r), _disc(b, r)]


def _push(pts: list, p) -> None:
    """The point p at the end of the polyline, unless it is the point that is already there."""
    p = np.asarray(p, dtype=float)
    if not pts or float(np.linalg.norm(pts[-1] - p)) > EPS:
        pts.append(p)


def _push_line(pts: list, points: list, step: float) -> None:
    """The straight run through the points, sampled about every `step` mm."""
    for i in range(len(points) - 1):
        a, b = np.asarray(points[i], dtype=float), np.asarray(points[i + 1], dtype=float)
        _push(pts, a)
        d = b - a
        long = float(np.linalg.norm(d))
        if long <= EPS:
            continue
        k = max(1, int(math.ceil(long / step)))
        for t in range(1, k + 1):
            _push(pts, a + d * (t / k))


def _push_corner(pts: list, a: np.ndarray, cur: np.ndarray, b: np.ndarray,
                 step: float, pull: float = 0.0) -> None:
    """The corner of the cord at its node: the cubic Bezier from a to b that leaves a on along
    the step it comes in and arrives at b on along the step it goes out by, and touches the
    node - the control points (4 * node - a) / 3 and (4 * node - b) / 3 put the curve through
    the node at its middle - sampled about every `step` mm. The curve stays inside the lattice:
    at a 90 degree corner it never gets further from the node than the half steps around it.

    With `pull` the curve passes that far from the node instead of through it, towards the
    chord between a and b: at a break two cords turn back at the same node, and through the
    node they would touch.
    """
    if pull > 0.0:
        towards = 0.5 * (a + b) - cur
        room = float(np.linalg.norm(towards))
        if room > EPS:
            cur = cur + towards * (min(pull, 0.9 * room) / room)
    p = (4.0 * cur - a) / 3.0
    q = (4.0 * cur - b) / 3.0
    t = np.linspace(0.0, 1.0, 33)[:, None]
    rough = ((1.0 - t) ** 3 * a + 3.0 * (1.0 - t) ** 2 * t * p
             + 3.0 * (1.0 - t) * t ** 2 * q + t ** 3 * b)
    total = float(np.sum(np.linalg.norm(np.diff(rough, axis=0), axis=1)))
    k = max(2, int(math.ceil(total / step)))
    t = np.linspace(0.0, 1.0, k + 1)[:, None]
    for point in ((1.0 - t) ** 3 * a + 3.0 * (1.0 - t) ** 2 * t * p
                  + 3.0 * (1.0 - t) * t ** 2 * q + t ** 3 * b):
        _push(pts, point)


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
#  the lattice and the breaks of the patterns
# --------------------------------------------------------------------------

def _crossing(x: int, y: int, cols: int, rows: int) -> bool:
    """Whether the lattice node (x, y) is a crossing: inside the lattice, x + y odd."""
    return (x + y) % 2 == 1 and 0 < x < 2 * cols and 0 < y < 2 * rows


def _reflection(x: int, y: int, cols: int, rows: int) -> bool:
    """Whether the lattice node (x, y) is a reflection point: on the border, x + y odd."""
    return (x + y) % 2 == 1 and (x == 0 or x == 2 * cols or y == 0 or y == 2 * rows)


def _node_pos(x, y, cell: float, ox: float = 0.0, oy: float = 0.0) -> np.ndarray:
    """The position in mm of the lattice node (x, y), half a cell per step."""
    return np.array([ox + 0.5 * cell * x, oy + 0.5 * cell * y])


def pattern_breaks(kind: str, cols: int, rows: int) -> set:
    """The breaks of a preset: the crossings the cords turn back at instead of crossing.

    A break is a crossing node turned into a reflection, ("h", x, y) or ("v", x, y): an "h"
    break makes the cord bounce off a horizontal wall through the node (dy flips), a "v" break
    off a vertical wall (dx flips). "plait" has no breaks; "border" puts "h" breaks at every
    second crossing of the middle lattice row; "panel" puts "v" breaks at every second
    crossing of the middle column and "h" breaks at every second crossing of the middle row.
    Every set gives closed cords: a cord walks on until it is back at
    the state it started with.
    """
    kind = str(kind)
    if kind not in KINDS:
        raise ValueError(tr("There is no knot called {k}.").format(k=kind))
    cols, rows = int(cols), int(rows)
    if kind == "border":
        return _row_breaks(cols, rows)
    if kind == "panel":
        vbreaks = _col_breaks(cols, rows)
        vnodes = {(x, y) for (_, x, y) in vbreaks}
        return vbreaks | {b for b in _row_breaks(cols, rows)
                          if (b[1], b[2]) not in vnodes}
    return set()


def _row_breaks(cols: int, rows: int) -> set:
    """The "h" breaks at every second crossing of the middle lattice row y = rows."""
    xs = [x for x in range(1, 2 * cols) if (x + rows) % 2 == 1]
    return {("h", x, rows) for x in xs[1::2]}


def _col_breaks(cols: int, rows: int) -> set:
    """The "v" breaks at every second crossing of the middle lattice column x = cols."""
    ys = [y for y in range(1, 2 * rows) if (y + cols) % 2 == 1]
    return {("v", cols, y) for y in ys[1::2]}


def _break_sets(breaks: set) -> tuple:
    """The break nodes of each kind, as the sets the walk works with."""
    return ({(x, y) for (k, x, y) in breaks if k == "h"},
            {(x, y) for (k, x, y) in breaks if k == "v"})


# --------------------------------------------------------------------------
#  the walk of the cords
# --------------------------------------------------------------------------

def _leave(x: int, y: int, dx: int, dy: int, cols: int, rows: int,
           hbreak: set, vbreak: set) -> tuple:
    """The direction a cord leaves the node (x, y) with when it comes in along (dx, dy):
    straight on at a crossing, bounced at a reflection point or a break."""
    if _reflection(x, y, cols, rows):
        if x == 0 or x == 2 * cols:
            dx = -dx
        if y == 0 or y == 2 * rows:
            dy = -dy
    if (x, y) in hbreak:
        dy = -dy
    if (x, y) in vbreak:
        dx = -dx
    return dx, dy


def _reverse(x: int, y: int, dx: int, dy: int, cols: int, rows: int,
             hbreak: set, vbreak: set) -> tuple:
    """The state the walk back along the same steps uses at the node (x, y): the cord that
    comes in along the direction the cord goes out with walks the same cord the other way."""
    odx, ody = _leave(x, y, dx, dy, cols, rows, hbreak, vbreak)
    return (x, y, -odx, -ody)


def _rev_groups(count: int, state_at: dict, reverse) -> list:
    """The cord index of every walk: the walk that follows the same steps back is the same
    cord the other way round, so the walks pair up through the reversed states."""
    parent = list(range(count))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for s, i in state_at.items():
        j = state_at.get(reverse(s))
        if j is not None:
            a, b = find(i), find(j)
            parent[a] = b
    group, out = {}, []
    for i in range(count):
        g = find(i)
        if g not in group:
            group[g] = len(group)
        out.append(group[g])
    return out


def _walk(cols: int, rows: int, breaks: set):
    """Trace every cord of the knot on the lattice and return them as walks of the nodes.

    A cord starts at an unused (crossing, direction) pair and walks diagonally until it is
    back at the start state; the walk back along the same steps is the same cord, so the
    walks pair up into the cords. Returns (cords, crossings): every cord is the list of the
    nodes it walks through, closed, and every crossing is (node, over, under, direction) -
    the node in lattice steps, the index of the cord of the "/" and the "\\" pass, and the
    direction the cord over comes in with, so its gap can be cut from the midpoint of the
    incoming step to the midpoint of the outgoing step. Over and under alternate along every
    cord - a straight step flips the parity of x and a reflection keeps it - and that is
    asserted here.
    """
    hbreak, vbreak = _break_sets(breaks)
    seen = set()
    orbits = []                                   # (states, nodes, flags) per directed walk
    limit = 8 * 4 * cols * rows + 100
    for y0 in range(1, 2 * rows):
        for x0 in range(1, 2 * cols):
            if not _crossing(x0, y0, cols, rows) or (x0, y0) in hbreak or (x0, y0) in vbreak:
                continue
            for dx, dy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                start = (x0, y0, dx, dy)
                if start in seen:
                    continue
                states, nodes, flags = set(), [], []
                state = start
                for _ in range(limit):
                    x, y, dx, dy = state
                    states.add(state)
                    seen.add(state)
                    nodes.append((x, y))
                    if _crossing(x, y, cols, rows) and (x, y) not in hbreak \
                            and (x, y) not in vbreak:
                        slash = 1 if dx * dy > 0 else -1
                        flags.append((slash > 0) == (x % 2 == 0))
                    odx, ody = _leave(x, y, dx, dy, cols, rows, hbreak, vbreak)
                    state = (x + odx, y + ody, odx, ody)
                    if state == start:
                        break
                else:
                    raise AssertionError("a cord does not close")
                orbits.append((states, nodes, flags))
    state_at = {}
    for i, (states, _, _) in enumerate(orbits):
        for s in states:
            state_at[s] = i
    cord_of = _rev_groups(len(orbits), state_at,
                          lambda s: _reverse(*s, cols, rows, hbreak, vbreak))
    first = {}
    for i in range(len(orbits)):
        g = cord_of[i]
        if g not in first:
            first[g] = i
            flags = orbits[i][2]
            assert flags, "a cord has no crossings"
            for k in range(len(flags)):
                assert flags[k] != flags[(k + 1) % len(flags)], \
                    "over and under do not alternate along a cord"
    cords = [orbits[first[g]][1] for g in range(len(first))]
    # the two passes of every crossing, and the cord of each of them
    passes = {}
    for i, (states, _, _) in enumerate(orbits):
        g = cord_of[i]
        for s in states:
            x, y, dx, dy = s
            if not _crossing(x, y, cols, rows) or (x, y) in hbreak or (x, y) in vbreak:
                continue
            slash = 1 if dx * dy > 0 else -1
            both = passes.setdefault((x, y), {})
            assert slash not in both or both[slash][0] == g, "a pass sits on two cords"
            both[slash] = (g, (dx, dy))
    crossings = []
    for (x, y) in sorted(passes):
        both = passes[(x, y)]
        assert len(both) == 2, "a crossing has a pass missing"
        over, under = (both[1], both[-1]) if x % 2 == 0 else (both[-1], both[1])
        crossings.append(((x, y), over[0], under[0], over[1]))
    return cords, crossings


def _cord_polyline(nodes: list, corners: list, cell: float, step: float,
                   run_nodes: bool, pull: float = 0.0) -> np.ndarray:
    """The cord as a closed polyline in mm: through the node positions, the corners at the
    reflections and the breaks rounded by the curve that runs on along the steps it comes and
    goes by and touches the node - `_push_corner` - sampled about every `step` mm. With
    `run_nodes` the crossings of a straight run are pushed as they are walked - they stay
    exactly on their nodes - without them the run is a single segment, which is what the band
    is built from. The cord touching its nodes is what makes the band at a border reflection
    reach half a band into the frame, so a cut knot hangs on it however narrow the band is."""
    pos = [_node_pos(x, y, cell) for (x, y) in nodes]
    n = len(nodes)
    idx = [i for i in range(n) if corners[i]]
    pts = []
    if not idx:                                   # a cord without a corner: never, but stay safe
        for p in pos:
            _push(pts, p)
        return np.array(pts)
    for k, ci in enumerate(idx):
        prev, cur, nxt = pos[(ci - 1) % n], pos[ci], pos[(ci + 1) % n]
        a = 0.5 * (prev + cur)
        b = 0.5 * (cur + nxt)
        # a corner of 2 is a break: the curve keeps `pull` from the node, so the cord turning
        # back on the other side of the break stays clear of it
        _push_corner(pts, a, cur, b, step, pull if corners[ci] == 2 else 0.0)
        cj = idx[(k + 1) % len(idx)]
        if run_nodes:
            run = [b]
            j = (ci + 1) % n
            while j != cj:
                run.append(pos[j])
                j = (j + 1) % n
            run.append(0.5 * (pos[cj] + pos[(cj - 1) % n]))
            _push_line(pts, run, step)
        else:
            _push(pts, 0.5 * (pos[cj] + pos[(cj - 1) % n]))
    if len(pts) > 1 and float(np.linalg.norm(pts[-1] - pts[0])) <= EPS:
        pts.pop()
    return np.array(pts)


def _stroke_polys(verts: np.ndarray, band: float) -> list:
    """The cord as material: the rectangle of every segment plus a round disc at every joint -
    the stroke of the polyline with the band as its width, without gaps however it turns."""
    verts = np.asarray(verts, dtype=float)
    polys = []
    m = len(verts)
    for i in range(m):
        a, b = verts[i], verts[(i + 1) % m]
        if float(np.linalg.norm(b - a)) > EPS:
            polys.append(_band_poly(a, b, band))
        polys.append(_disc(a, 0.5 * band))
    return polys


def _dense(verts: np.ndarray, step: float) -> np.ndarray:
    """The closed polyline with every segment split into pieces no longer than `step`: a
    straight run of a cord is one long segment over several crossings, and the gaps are
    cut piece by piece."""
    out = []
    m = len(verts)
    for i in range(m):
        a, b = verts[i], verts[(i + 1) % m]
        k = max(1, int(math.ceil(float(np.linalg.norm(b - a)) / max(step, EPS))))
        out += [a + (b - a) * (j / k) for j in range(k)]
    return np.asarray(out, dtype=float)


def _bands_of(verts_list: list, crossings: list, band: float, gaps: bool) -> list:
    """The band of every cord, with a gap where it goes under at a crossing.

    The band is the stroke of the cord's polyline: a rectangle per segment and a disc at
    each end of it. At a crossing where the cord goes under, the segments of its UNDER pass
    that come closer to the node than band + gap along the pass are left out - a segment of
    the under pass runs along the under direction `u` and lies on the line through the node,
    the over pass runs across it - so the band stops `gap` short of the edge of the band
    over (the round end of the stroke takes band / 2 of the band + gap). That works when the
    cord crosses itself too: the over pass of the same cord runs along `o` and keeps its
    segments, so the cord goes under itself the way a knot of one cord must.
    """
    gap = GAP_FRACTION * band
    reach = band + gap                       # along the under pass, from the node
    side = 0.5 * band                        # across it: the under pass lies on the line
    out = []
    for n, verts in enumerate(verts_list):
        verts = _dense(np.asarray(verts, dtype=float), 0.25 * band)
        a_all = verts
        b_all = np.roll(verts, -1, axis=0)
        d_all = b_all - a_all
        lengths = np.linalg.norm(d_all, axis=1)
        keep = lengths > EPS
        t_all = d_all / np.maximum(lengths, EPS)[:, None]
        mid = 0.5 * (a_all + b_all)
        mine = [(p, o, u) for (p, over, under, o, u) in crossings if gaps and under == n]
        if mine:
            P = np.asarray([c[0] for c in mine], dtype=float)
            O = np.asarray([c[1] for c in mine], dtype=float)
            U = np.asarray([c[2] for c in mine], dtype=float)
            # every segment against every crossing where this cord goes under, at once
            rel = mid[:, None, :] - P[None, :, :]
            along_u = np.abs(np.einsum("mkj,kj->mk", rel, U))
            across = np.abs(np.einsum("mkj,kj->mk", rel, O))
            parallel = np.abs(t_all @ U.T)
            drop = ((parallel > 0.7) & (across < side) & (along_u < reach)).any(axis=1)
            keep &= ~drop
        polys = []
        m = len(verts)
        for i in np.nonzero(keep)[0]:
            a, b = a_all[i], b_all[i]
            polys.append(_band_poly(a, b, band))
            # a disc where the band ends or turns: a straight run of short pieces needs
            # none between them, and the union of thousands of discs is what is slow
            prev_kept = keep[(i - 1) % m]
            next_kept = keep[(i + 1) % m]
            if not prev_kept or float(t_all[i] @ t_all[(i - 1) % m]) < 0.9995:
                polys.append(_disc(a, 0.5 * band))
            if not next_kept:
                polys.append(_disc(b, 0.5 * band))
        cs = mf.CrossSection([np.ascontiguousarray(p) for p in polys if len(p) >= 3],
                             mf.FillRule.NonZero)
        out.append([np.asarray(p, dtype=float) for p in cs.to_polygons()
                    if len(p) >= 3 and abs(polygon_area(p)) >= MIN_OPENING])
    return out


def knot(cols: int, rows: int, cell: float, kind: str = "plait", band=None,
         gaps: bool = True) -> dict:
    """The knot on a lattice of `cols` x `rows` cells of size `cell`.

    Returns `{"cords": the cords, "crossings": [(point, over, under)], "bands": the band of
    every cord, "size": (w, h)}`. The band is `cell * 0.35` wide by default. The cords are
    closed walks of the lattice, sampled smooth: rounded where they turn at the border and
    at the breaks of the kind - `pattern_breaks` - and exactly on their nodes at the
    crossings, of which there are gcd(cols, rows) cords in a plain plait, with over and under
    alternating along every cord. With `gaps` (the default) the band of each cord has a gap
    cut where it goes under at a crossing of another cord; without it the cords stay joined.
    """
    cols, rows, cell = int(cols), int(rows), float(cell)
    kind = str(kind)
    if kind not in KINDS:
        raise ValueError(tr("There is no knot called {k}.").format(k=kind))
    _check_grid(cols, rows, cell)
    band = _check_band(band, cell)
    breaks = pattern_breaks(kind, cols, rows)
    hbreak, vbreak = _break_sets(breaks)
    walks, cross = _walk(cols, rows, breaks)
    # 1 for a reflection at the border, 2 for a break: the curve of a break keeps half a
    # band and half a gap from its node, so the two cords that turn back there do not touch
    corners = [[1 if _reflection(x, y, cols, rows) else
                (2 if (x, y) in hbreak or (x, y) in vbreak else 0)
                for (x, y) in nodes] for nodes in walks]
    pull = 0.5 * band * (1.0 + GAP_FRACTION)
    cords = [_cord_polyline(nodes, cs, cell, SAMPLE, True, pull)
             for nodes, cs in zip(walks, corners)]
    verts = [_cord_polyline(nodes, cs, cell, max(SAMPLE, band / 6.0), False, pull)
             for nodes, cs in zip(walks, corners)]
    crossings = [(_node_pos(x, y, cell), over, under) for ((x, y), over, under, _) in cross]
    passes = []
    for ((x, y), over, under, (dx, dy)) in cross:
        o = np.array([dx, dy], dtype=float) / math.sqrt(2.0)      # the pass over
        u = np.array([dx, -dy], dtype=float) / math.sqrt(2.0)     # the pass under, across it
        passes.append((_node_pos(x, y, cell), over, under, o, u))
    bands = _bands_of(verts, passes, band, gaps)
    return {"cords": cords, "crossings": crossings, "bands": bands,
            "size": (cols * cell, rows * cell)}


# --------------------------------------------------------------------------
#  the round knot
# --------------------------------------------------------------------------

def _ring_map(x, y, n: int, r_in: float, r_out: float) -> np.ndarray:
    """The position in mm of the lattice node (x, y) - fractions allowed - on the ring:
    angle 2 * pi * x / (2 * n), radius r_in + (r_out - r_in) * y / 2."""
    a = 2.0 * math.pi * x / (2.0 * n)
    r = r_in + (r_out - r_in) * y / 2.0
    return np.array([r * math.cos(a), r * math.sin(a)])


def _ring_walk(n: int):
    """Trace the cords of the ring: the same walk as `_walk` on the strip lattice, periodic
    in x - there is no reflection in x - with the crossings at y = 1 and the reflections at
    y = 0 and y = 2, the inner and the outer edge. Returns (cords, crossings) the way
    `_walk` does; the direction of the pass over is a lattice direction, and the gap of a
    crossing is cut between the midpoints of the steps around its node."""
    seen = set()
    orbits = []
    limit = 16 * n + 100
    for x0 in range(0, 2 * n, 2):
        for dx, dy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            start = (x0, 1, dx, dy)
            if start in seen:
                continue
            states, nodes, flags = set(), [], []
            state = start
            for _ in range(limit):
                x, y, dx, dy = state
                states.add(state)
                seen.add(state)
                nodes.append((x, y))
                if y == 1:
                    slash = 1 if dx * dy > 0 else -1
                    flags.append((slash > 0) == (x % 2 == 0))
                ody = -dy if (y == 0 or y == 2) else dy
                state = ((x + dx) % (2 * n), y + ody, dx, ody)
                if state == start:
                    break
            else:
                raise AssertionError("a cord of the ring does not close")
            orbits.append((states, nodes, flags))
    state_at = {}
    for i, (states, _, _) in enumerate(orbits):
        for s in states:
            state_at[s] = i

    def reverse(s):
        x, y, dx, dy = s
        ody = -dy if (y == 0 or y == 2) else dy
        return (x, y, -dx, -ody)

    cord_of = _rev_groups(len(orbits), state_at, reverse)
    first = {}
    for i in range(len(orbits)):
        g = cord_of[i]
        if g not in first:
            first[g] = i
            flags = orbits[i][2]
            for k in range(len(flags)):
                assert flags[k] != flags[(k + 1) % len(flags)], \
                    "over and under do not alternate along a cord"
    cords = [orbits[first[g]][1] for g in range(len(first))]
    # the two passes of every crossing; x is even, so the "/" pass is over
    passes = {}
    for i, (states, _, _) in enumerate(orbits):
        g = cord_of[i]
        for s in states:
            x, y, dx, dy = s
            if y != 1:
                continue
            slash = 1 if dx * dy > 0 else -1
            both = passes.setdefault((x, y), {})
            assert slash not in both or both[slash][0] == g, "a pass sits on two cords"
            both[slash] = (g, (dx, dy))
    crossings = []
    for (x, y) in sorted(passes):
        both = passes[(x, y)]
        assert len(both) == 2, "a crossing has a pass missing"
        over, under = both[1], both[-1]
        crossings.append(((x, y), over[0], under[0], over[1]))
    return cords, crossings


def _ring_polyline(nodes: list, n: int, r_in: float, r_out: float, step: float) -> np.ndarray:
    """The cord of the ring in mm: the straight steps of the lattice sampled about every
    `step` mm and mapped onto the ring, so the bands curve with it."""
    pts = []
    m = len(nodes)
    dA = 2.0 * math.pi / (2.0 * n)
    dr = 0.5 * (r_out - r_in)
    for i in range(m):
        x0, y0 = nodes[i]
        x1, y1 = nodes[(i + 1) % m]
        dxx = x1 - x0
        if dxx > n:
            dxx -= 2 * n
        elif dxx < -n:
            dxx += 2 * n
        r0 = r_in + (r_out - r_in) * y0 / 2.0
        r1 = r_in + (r_out - r_in) * y1 / 2.0
        length = math.hypot(0.5 * (r0 + r1) * dA, dr)
        k = max(1, int(math.ceil(length / step)))
        for t in range(k):
            pts.append(_ring_map(x0 + dxx * t / k, y0 + (y1 - y0) * t / k, n, r_in, r_out))
    return np.array(pts)


def ring(n: int, r_in: float, r_out: float, band=None, gaps: bool = True) -> dict:
    """A round knot: the plait on a strip of the lattice wound round a ring with n crossings.

    n is even and at least 6. The strip is periodic in x - there is no reflection in x - and
    runs from the inner to the outer radius: the crossings sit at the middle of the strip,
    the reflections at its edges, and the mapping to the ring sends a node to angle
    2 * pi * x / (2 * n) and radius r_in + (r_out - r_in) * y / 2. Returns the same keys as
    `knot`; there are two cords, they cross n times, and over and under alternate. With
    `gaps` the band of each cord has a gap cut where it goes under at a crossing of the
    other cord; without it the cords stay joined.
    """
    n = int(n)
    r_in, r_out = float(r_in), float(r_out)
    if not (RING_MIN <= n <= RING_MAX) or n % 2:
        raise ValueError(tr("A ring knot takes an even number of crossings from {a} to {b}; "
                            "{c} is not one.").format(a=RING_MIN, b=RING_MAX, c=n))
    if not (r_in > 0.0 and r_out > r_in):
        raise ValueError(tr("A ring must have an inner and an outer radius, the outer the "
                            "larger."))
    cell = r_out - r_in                      # the strip holds one cell of the lattice
    band = _check_band(band, cell)
    walks, cross = _ring_walk(n)
    cords = [_ring_polyline(nodes, n, r_in, r_out, SAMPLE) for nodes in walks]
    verts = [_ring_polyline(nodes, n, r_in, r_out, max(SAMPLE, band / 6.0)) for nodes in walks]
    crossings = [(_ring_map(x, y, n, r_in, r_out), over, under)
                 for ((x, y), over, under, _) in cross]

    def unit(v):
        return v / max(float(np.linalg.norm(v)), EPS)

    passes = []
    for ((x, y), over, under, (dx, dy)) in cross:
        p = _ring_map(x, y, n, r_in, r_out)
        o = unit(_ring_map(x + 0.05 * dx, y + 0.05 * dy, n, r_in, r_out)
                 - _ring_map(x - 0.05 * dx, y - 0.05 * dy, n, r_in, r_out))
        u = unit(_ring_map(x + 0.05 * dx, y - 0.05 * dy, n, r_in, r_out)
                 - _ring_map(x - 0.05 * dx, y + 0.05 * dy, n, r_in, r_out))
        passes.append((p, over, under, o, u))
    bands = _bands_of(verts, passes, band, gaps)
    return {"cords": cords, "crossings": crossings, "bands": bands,
            "size": (2.0 * r_out, 2.0 * r_out)}


# --------------------------------------------------------------------------
#  the job for the machine
# --------------------------------------------------------------------------

def knot_job(shape: str, size, cells, kind: str = "plait", mode: str = "engrave",
             band=None, frame: float = 4.0, slots: bool = False) -> dict:
    """The job for the machine: a Celtic knot to engrave or to cut from one sheet.

    shape is "rect" (size (w, h), cells (cols, rows), the cell the largest that fits, the
    knot centred) or "ring" (size the outer diameter, cells the crossings, the inner
    diameter half of the outer). mode "engrave" engraves the outlines of the bands; mode
    "cut" cuts the background away so the knot stays as one piece in its frame, the lattice
    border on the inner edge of the frame so the bands hold on to it. Returns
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

    The engraved knot shows the plait by cutting the gaps out of the cords; the cut one
    keeps its cords joined, so the knot hangs on the frame in one piece: when it is cut the
    lattice lies inside the frame, its border on the inner edge of it, so the bands at the
    reflections overlap the frame by half a band and hold on to it.
    """
    w, h = float(size[0]), float(size[1])
    cols, rows = int(cells[0]), int(cells[1])
    if w <= 0.0 or h <= 0.0:
        raise ValueError(tr("A knot must have a width and a height."))
    _check_grid(cols, rows, 1.0)
    frame = _check_frame(frame, w, h, mode)
    if mode == "cut":
        cell = min((w - 2.0 * frame) / cols, (h - 2.0 * frame) / rows)
    else:
        cell = min(w / cols, h / rows)
    _check_grid(cols, rows, cell)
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
    cords = [np.asarray(cord, dtype=float) + d for cord in made["cords"]]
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

    The lattice border lies on the inner edge of the frame, so the bands at the reflections
    overlap the frame and the knot hangs on it in one piece. With `slots` the gap lines at
    the under-crossings are engraved to show the plait instead of being left blank.
    """
    x0, y0, x1, y1 = frame, frame, w - frame, h - frame
    inner = mf.CrossSection([_rect(x0, y0, x1, y1)], mf.FillRule.NonZero)
    holes = inner - _union(made["bands"])
    out = [_rect(0.0, 0.0, w, h)] + _loops(holes)
    engrave = _gap_loops(made, band) if slots else []
    return {"cut": out, "engrave": engrave, "size": (w, h), "cords": made["cords"],
            "crossings": len(made["crossings"])}


def _gap_loops(made: dict, band: float) -> list:
    """The gap lines at the under-crossings, engraved so the plait shows in cut mode.

    The cords stay joined, so these short lines are the only trace of the crossings: one
    across the under band on each side of the over band, where the under cord dives under
    the over one. A cord that crosses itself keeps its own crossings - it cannot go under
    itself - so they get no line. The crossings of `made` are already in sheet coordinates.
    """
    out = []
    for (p, over, under) in made["crossings"]:
        if over == under:
            continue
        cord = np.asarray(made["cords"][under], dtype=float)
        p = np.asarray(p, dtype=float)
        i = int(np.argmin(np.linalg.norm(cord - p, axis=1)))
        d = cord[(i + 1) % len(cord)] - cord[(i - 1) % len(cord)]
        d = d / max(float(np.linalg.norm(d)), EPS)
        nrm = np.array([-d[1], d[0]])
        for s in (-1.0, 1.0):
            c = p + d * (s * 0.5 * band)
            poly = np.array([c - nrm * (0.5 * band) - d * (0.5 * GAP_LINE),
                             c + nrm * (0.5 * band) - d * (0.5 * GAP_LINE),
                             c + nrm * (0.5 * band) + d * (0.5 * GAP_LINE),
                             c - nrm * (0.5 * band) + d * (0.5 * GAP_LINE)], dtype=float)
            out.append([_loop(poly)])
    return out


def _ring_job(size, cells, mode, band, frame, slots) -> dict:
    """A round knot of `cells` crossings wound round a disc of the outer diameter `size`.

    `size` is the outer diameter of the plait and `cells` the number of crossings; either
    may be given as a single number or as a sequence whose first item it is. When it is cut,
    the rim of `frame` around the plait and the disc in the middle are the material that
    holds it, and the piece comes to the diameter of the plait plus the frame.
    """
    d = float(size[0] if isinstance(size, (list, tuple)) else size)
    n = int(cells[0] if isinstance(cells, (list, tuple)) else cells)
    if d <= 0.0:
        raise ValueError(tr("A ring must have a diameter."))
    r_out = 0.5 * d
    r_in = 0.25 * d
    if mode == "engrave":
        made = ring(n, r_in, r_out, band=band)
        return {"cut": [], "engrave": made["bands"], "size": (d, d), "cords": made["cords"],
                "crossings": n}
    frame = _check_frame(frame, d, d, "cut")
    made = ring(n, r_in, r_out, band=band, gaps=False)
    return _ring_cut_job(made, r_in, r_out, frame, band, slots)


def _ring_cut_job(made: dict, r_in: float, r_out: float, frame: float, band: float,
                  slots: bool) -> dict:
    """The round knot with its background cut away: the plait, the disc in the middle and
    the rim around it as one piece, the openings of the strip cut out.

    The cords wind from the inner to the outer radius and hang on the disc and the rim at
    their reflections, so the knot comes out in one piece. With `slots` the gap lines at the
    under-crossings are engraved to show the plait.
    """
    strip = mf.CrossSection([_circle(r_out), _circle(r_in)], mf.FillRule.NonZero)
    holes = strip - _union(made["bands"])
    out = [_circle(r_out + frame)] + _loops(holes)
    engrave = _gap_loops(made, band) if slots else []
    return {"cut": out, "engrave": engrave, "size": (2.0 * (r_out + frame),) * 2,
            "cords": made["cords"], "crossings": len(made["crossings"])}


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