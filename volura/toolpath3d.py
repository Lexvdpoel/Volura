"""G-code for a 3D mill: roughing and finishing of the model, and indexed 4th-axis work.

No Qt in this file. The solids of the model (`volura/ops.py`) become the plain text a
hobby mill understands, so it can be tested on its own and reused by the dialog in
`volura/mill3d_dialog.py` and by the CNC Controller (`volura/laser_window.py`).

A **3D mill** does not follow drawn contours but the surface of the model itself. That
surface is read into a **height map**: the highest point of the model in every cell of a
grid, which is all a 3-axis machine with a vertical spindle can reach anyway. From the
height map the tool path follows with a **drop cutter**: the tool is slid downwards over
the map until its shape touches the model, which for every cell gives the highest Z the
**tip** of the tool may go to without cutting into the model. `tool_surface` is that map,
and every path here is written on top of it.

**Z = 0 is the top of the material**, exactly as for the 2.5D mill of
`volura/gcode_mill.py`, because a mill is zeroed on the material and not on some
theoretical plane of the model. The stock is the box around the model, its top 1 mm above
the highest point, so everything that cuts stands negative in the G-code and `safe_z` is
the height above the stock the cutter travels at.

**Roughing** takes the stock away level by level, from the top down to the bottom of the
model, and leaves a skin of `stock_to_leave` for the finishing pass; **finishing** runs
parallel lines over the surface at a small stepover and follows every bump in it. A flat
end mill cannot stand in a corner, so it stays as high as the highest model point inside
its own circle; a ball nose follows the shape and leaves a scallop between the lines.

The spindle is the word of the laser turned motor: **M3** starts it at the revolutions of
the `S` word, **G4 P2** gives it the time to come up to speed before the cutter touches
anything, and **M5** stops it at the end of the job.

The first step towards the axes a mill does not have is the **indexed 4th axis**: the A
axis of a 3+1 machine lies along X, so `indexed` turns the model about X to the angles it
should be milled from - 0 and 180 for a part that is milled on both sides - and writes
**G0 A** before the paths of every side. The machine then stops, the part is turned to
that angle, and the same program goes on.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import __version__
from .gcode import _num

#: how far a point may stand off a straight line before it is kept in the G-code (mm)
COLLINEAR_TOL = 0.01

#: how far a straight move may pass below the tool surface before the path gets a point
#: there to lift it back above (mm)
SURFACE_TOL = 0.01

#: the height of the stock above the highest point of the model (mm)
STOCK_TOP_CLEARANCE = 1.0


# --------------------------------------------------------------------------
#  the tool and the stock
# --------------------------------------------------------------------------

@dataclass
class Tool:
    """The cutter: `kind` is "flat" (an end mill) or "ball" (a ball nose)."""

    kind: str = "flat"
    diameter: float = 6.0
    flute_length: float = 20.0

    @property
    def radius(self) -> float:
        return self.diameter / 2.0


@dataclass
class Stock:
    """The block of material around the model; `z1` is the top the mill zeroes on."""

    x0: float = 0.0
    y0: float = 0.0
    z0: float = 0.0
    x1: float = 100.0
    y1: float = 100.0
    z1: float = 0.0


def stock_around(vertices, margin=2.0) -> Stock:
    """The bounding box of the model, grown by `margin` in X and Y.

    The bottom of the stock is the bottom of the model - a part is milled flat on the
    waste board or on a spoil board - and the top is 1 mm above the highest point, so the
    cutter has room to travel and there is a little material left to face off.
    """
    v = np.asarray(vertices, dtype=np.float64)
    if v.size == 0:
        return Stock()
    return Stock(x0=float(v[:, 0].min()) - margin,
                 y0=float(v[:, 1].min()) - margin,
                 z0=float(v[:, 2].min()),
                 x1=float(v[:, 0].max()) + margin,
                 y1=float(v[:, 1].max()) + margin,
                 z1=float(v[:, 2].max()) + STOCK_TOP_CLEARANCE)


# --------------------------------------------------------------------------
#  the height map
# --------------------------------------------------------------------------

def height_map(vertices, triangles, x0, y0, x1, y1, res):
    """The top surface Z of the model on a grid of `res` millimetre cells.

    Every triangle is rasterised into the grid and the highest Z in a cell wins, so an
    overhang cannot fool the tool: what hangs above is what the cutter meets first. A
    triangle that is seen exactly from the side is a wall and gives no top surface, and a
    cell without any model keeps the bottom of the model, because that is as deep as the
    cutter may go there.

    (xs, ys, Z) with Z shaped (len(ys), len(xs))
    """
    v = np.asarray(vertices, dtype=np.float64)
    tri = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    z0 = float(v[:, 2].min()) if len(v) else 0.0
    nx = int((x1 - x0) / res) + 1
    ny = int((y1 - y0) / res) + 1
    xs = x0 + np.arange(nx, dtype=np.float64) * res
    ys = y0 + np.arange(ny, dtype=np.float64) * res
    Z = np.full((ny, nx), z0, dtype=np.float64)
    if len(tri) == 0 or nx < 2 or ny < 2:
        return xs, ys, Z

    a = v[tri[:, 0]].tolist()
    b = v[tri[:, 1]].tolist()
    c = v[tri[:, 2]].tolist()
    for k in range(len(tri)):
        ax, ay, az = a[k]
        bx, by, bz = b[k]
        cx, cy, cz = c[k]
        det = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        if abs(det) < 1e-12:
            continue                        # a wall seen from the side: no top here
        i0 = max(int(math.floor((min(ax, bx, cx) - x0) / res)), 0)
        i1 = min(int(math.ceil((max(ax, bx, cx) - x0) / res)), nx - 1)
        j0 = max(int(math.floor((min(ay, by, cy) - y0) / res)), 0)
        j1 = min(int(math.ceil((max(ay, by, cy) - y0) / res)), ny - 1)
        if i1 < i0 or j1 < j0:
            continue
        px = xs[i0:i1 + 1][None, :]
        py = ys[j0:j1 + 1][:, None]
        u = ((px - ax) * (cy - ay) - (py - ay) * (cx - ax)) / det
        w = ((bx - ax) * (py - ay) - (by - ay) * (px - ax)) / det
        hit = (u >= -1e-9) & (w >= -1e-9) & (u + w <= 1.0 + 1e-9)
        if not hit.any():
            continue
        zc = az + u * (bz - az) + w * (cz - az)
        block = Z[j0:j1 + 1, i0:i1 + 1]
        np.maximum(block, np.where(hit, zc, -np.inf), out=block)
    return xs, ys, Z


# --------------------------------------------------------------------------
#  the drop cutter
# --------------------------------------------------------------------------

def tool_offsets(res, tool, reach=None):
    """The grid offsets inside the footprint of the tool, with the profile height at r.

    A flat end mill has no profile: its tip stays level. A ball nose is a sphere, so at
    the distance r from the axis the ball already touches the model `R - sqrt(R^2 - r^2)`
    higher up, and the tip has to go that much higher to clear the model there.

    `reach` is how far a cell centre may stand from the axis and still be in the list, the
    radius of the tool by default. A point of a path stands between the cell centres, at
    most half a diagonal of a cell from the centre it rounds to, so `Surface` asks for the
    cells that reach that much further out; the true distance of every cell from the point
    decides there whether it is in the footprint or not, not this list.
    """
    r = tool.radius
    limit = r if reach is None else reach
    n = max(int(math.ceil(limit / res)), 0)
    ball = tool.kind == "ball"
    offsets = []
    for dj in range(-n, n + 1):
        for di in range(-n, n + 1):
            d = math.hypot(di * res, dj * res)
            if d > limit + 1e-9:
                continue
            offsets.append((di, dj, r - math.sqrt(max(r * r - d * d, 0.0)) if ball else 0.0))
    return offsets


def _max_filter(Z, offsets):
    """The maximum of Z over the given (di, dj, drop) offsets, one shifted maximum each.

    The whole footprint at once, per offset: a loop over the offsets of the tool and not
    over the cells of the map, so a 50 000 triangle model with a 0.5 mm grid stays a
    fraction of a second.
    """
    ny, nx = Z.shape
    n = max(max(abs(di) for di, _, _ in offsets), max(abs(dj) for _, dj, _ in offsets))
    pad = np.full((ny + 2 * n, nx + 2 * n), -np.inf, dtype=np.float64)
    pad[n:n + ny, n:n + nx] = Z
    out = np.full(Z.shape, -np.inf, dtype=np.float64)
    for di, dj, drop in offsets:
        np.maximum(out, pad[n + dj:n + dj + ny, n + di:n + di + nx] - drop, out=out)
    return out


def _min_filter(Z, offsets):
    """The minimum of Z over the given (di, dj, drop) offsets, one shifted minimum each.

    The mirror of `_max_filter`, with the same loop over the offsets of the tool and not over
    the cells of the map. Where the drop cutter asks how high the tip has to stay, this asks
    how low the surface of the tool comes: what a cutter leaves on the model is not the
    surface of its tip but the surface it lays down over it. The padding is `+inf`, so a cell
    near the edge of the map takes the minimum over the offsets that stay on it and no more.
    """
    ny, nx = Z.shape
    n = max(max(abs(di) for di, _, _ in offsets), max(abs(dj) for _, dj, _ in offsets))
    pad = np.full((ny + 2 * n, nx + 2 * n), np.inf, dtype=np.float64)
    pad[n:n + ny, n:n + nx] = Z
    out = np.full(Z.shape, np.inf, dtype=np.float64)
    for di, dj, drop in offsets:
        np.minimum(out, pad[n + dj:n + dj + ny, n + di:n + di + nx] + drop, out=out)
    return out


def _dilate(mask, offsets):
    """The mask grown by the footprint of the tool: every True cell and the cells within the
    footprint of it.

    The whole footprint at once, per offset, the way `_max_filter` does it: a loop over the
    offsets of the tool and not over the cells of the map, so the dilation of a big map stays
    a fraction of a second. The offsets carry a drop for a ball nose, but a mask has no height
    and the drop is not asked for here.
    """
    ny, nx = mask.shape
    n = max(max(abs(di) for di, _, _ in offsets), max(abs(dj) for _, dj, _ in offsets))
    pad = np.zeros((ny + 2 * n, nx + 2 * n), dtype=bool)
    pad[n:n + ny, n:n + nx] = mask
    out = np.zeros(mask.shape, dtype=bool)
    for di, dj, _ in offsets:
        out |= pad[n + dj:n + dj + ny, n + di:n + di + nx]
    return out


def tool_surface(Z, res, tool):
    """The highest tool tip Z per cell that keeps the tool out of the model.

    The drop cutter on the height map: for every cell the maximum over the footprint of
    the tool of Z(there) minus the profile of the tool at that distance. The cell itself
    is always part of the footprint, so the surface never stands below the model.
    """
    return _max_filter(Z, tool_offsets(res, tool))


def envelope(Z, res, tool):
    """The surface a cutter leaves on the model: the material that still stands after it.

    `tool_surface` says how high the tip of the cutter may go, the envelope what is left
    under it: at every cell the lowest point the footprint of the cutter can lay down over
    the whole surface it is allowed to stand on. On a flat floor and on any slope that is the
    model itself, because the cutter touches it there; only in a concave corner tighter than
    the radius of the cutter - the foot of a wall, the inside of a slot - does it stand above
    the model. The rest between two cutters, the material only the smaller one can take, is
    the difference of their envelopes (`pencil`).
    """
    return _min_filter(tool_surface(Z, res, tool), tool_offsets(res, tool))


@dataclass
class Surface:
    """The tool surface as data: the height map, its grid and the cutter it belongs to.

    `tool_surface` gives the highest tip Z per cell, but a mill moves in a straight line
    between two points of a path and that line can pass below the surface in between,
    where the surface rises steeply - the convex edge of a box, for one - and cut the
    part. `tip_floor` answers that question at any point, also between the cells, the
    same way the drop cutter does at the cell centres: the maximum over the footprint of
    the tool of the model Z minus the profile of the tool at the true distance of the
    cell centre from the point. `roughing` and `finishing` keep their paths above it and
    `to_gcode` keeps the points that do when it drops the collinear ones.
    """

    Z: np.ndarray
    res: float
    x0: float
    y0: float
    tool: Tool

    def __post_init__(self):
        self.Z = np.asarray(self.Z, dtype=np.float64)
        # A point of a path stands between the cell centres, at most half a diagonal of a
        # cell from the centre it rounds to, so the footprint of the tool at that point
        # reaches one cell further out than the footprint of a cell centre does. The window
        # is that much wider and `tip_floor` asks the true distance of every cell from the
        # point: a corner the tool really touches is not missed between two cells, and at
        # the centres themselves the extra cells stand outside the radius and drop out.
        offsets = tool_offsets(self.res, self.tool,
                               self.tool.radius + self.res * math.sqrt(2.0) / 2.0 + 1e-9)
        self.di = np.array([o[0] for o in offsets], dtype=np.int64)
        self.dj = np.array([o[1] for o in offsets], dtype=np.int64)
        self.drop = np.array([o[2] for o in offsets], dtype=np.float64)

    def tip_floor(self, x, y):
        """The highest tool tip Z at the points (x, y) that keeps the tool out of the model.

        The drop cutter evaluated between the cells: for every point the maximum over the
        cells of the footprint of the tool - the cell centres within its radius of the
        point, at their true distance from it - of the model Z minus the profile of the
        tool at that distance. The window of cells is the one `__post_init__` lists, which
        is the footprint of a point between two cells and not only of a cell centre.
        """
        x = np.atleast_1d(np.asarray(x, dtype=np.float64))
        y = np.atleast_1d(np.asarray(y, dtype=np.float64))
        i = np.round((x - self.x0) / self.res).astype(np.int64)
        j = np.round((y - self.y0) / self.res).astype(np.int64)
        radius = self.tool.radius
        ny, nx = self.Z.shape
        ii = i[:, None] + self.di[None, :]
        jj = j[:, None] + self.dj[None, :]
        dx = ii * self.res - (x - self.x0)[:, None]
        dy = jj * self.res - (y - self.y0)[:, None]
        d2 = dx * dx + dy * dy
        near = ((ii >= 0) & (ii < nx) & (jj >= 0) & (jj < ny)
                & (d2 <= (radius + 1e-9) ** 2))
        z = self.Z[np.clip(jj, 0, ny - 1), np.clip(ii, 0, nx - 1)]
        if self.tool.kind == "ball":
            z = z - radius + np.sqrt(np.maximum(radius * radius - d2, 0.0))
        else:
            z = z - self.drop[None, :]
        return np.where(near, z, -np.inf).max(axis=1)


def _chord_safe(a, b, surf, tol=SURFACE_TOL):
    """Whether the straight move from a to b stays above the tool surface within `tol`.

    The move is sampled along the straight line in steps of at most res/10 millimetres -
    the length of the move in three dimensions, as the machine travels it - and at every
    sample the tip floor is asked; the move is safe when the floor never stands more than
    `tol` above the tip.
    A cheap bound saves the sampling for the moves over flat ground: when the highest
    model point in the cells around the move stands no more than `tol` above the lowest
    tip of the move, no sample of it can violate.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    Z = surf.Z
    if Z.size == 0:
        return True
    radius = surf.tool.radius
    ny, nx = Z.shape
    i0 = max(int(math.floor((min(a[0], b[0]) - radius - surf.x0) / surf.res)), 0)
    i1 = min(int(math.ceil((max(a[0], b[0]) + radius - surf.x0) / surf.res)), nx - 1)
    j0 = max(int(math.floor((min(a[1], b[1]) - radius - surf.y0) / surf.res)), 0)
    j1 = min(int(math.ceil((max(a[1], b[1]) + radius - surf.y0) / surf.res)), ny - 1)
    if i1 < i0 or j1 < j0:
        return True
    if float(Z[j0:j1 + 1, i0:i1 + 1].max()) <= min(a[2], b[2]) + tol:
        return True
    step = max(surf.res / 10.0, 1e-9)
    length = math.sqrt(float((b - a) @ (b - a)))
    n = max(int(math.ceil(length / step)), 1)
    t = np.arange(1, n, dtype=np.float64) / n
    if not t.size:
        return True
    px = a[0] + t * (b[0] - a[0])
    py = a[1] + t * (b[1] - a[1])
    pz = a[2] + t * (b[2] - a[2])
    return bool(np.all(surf.tip_floor(px, py) - pz <= tol))


def _lift_segment(a, b, surf, tol=SURFACE_TOL, budget=64):
    """The points of the move a -> b, with the points inserted where it cuts the part.

    The move is sampled along the straight line in steps of at most res/10 millimetres;
    where the tool surface stands more than `tol` above the straight tip, the sample with
    the highest surface goes in as a new point at that surface, and both halves are
    checked the same way until the whole move stays above the surface. `budget` caps the
    insertions of one move, so a path of any shape still ends.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if budget <= 0 or surf.Z.size == 0:
        return [a, b]
    step = max(surf.res / 10.0, 1e-9)
    length = math.sqrt(float((b - a) @ (b - a)))
    n = max(int(math.ceil(length / step)), 1)
    t = np.arange(1, n, dtype=np.float64) / n
    if not t.size:
        return [a, b]
    px = a[0] + t * (b[0] - a[0])
    py = a[1] + t * (b[1] - a[1])
    pz = a[2] + t * (b[2] - a[2])
    viol = surf.tip_floor(px, py) - pz
    k = int(np.argmax(viol))
    if not float(viol[k]) > tol:
        return [a, b]
    mid = np.array([px[k], py[k], float(pz[k] + viol[k])])
    return (_lift_segment(a, mid, surf, tol, budget - 1)[:-1]
            + _lift_segment(mid, b, surf, tol, budget - 1))


def _lift_path(path, surf, tol=SURFACE_TOL):
    """The polyline with the points inserted where a straight move would pass below the surface.

    A mill moves in a straight line from one point of a path to the next, and between two
    points of the tool surface that line can pass below the surface where it rises steeply
    and cut the part. Every segment of the path is checked here and gets the points it
    needs to stay above the surface, so the machine follows a path that cuts what it
    should and nothing of the model.
    """
    pts = np.asarray(path, dtype=np.float64)
    if len(pts) < 2 or surf.Z.size == 0:
        return pts
    out = [pts[0]]
    for k in range(len(pts) - 1):
        a, b = pts[k], pts[k + 1]
        if _chord_safe(a, b, surf, tol):
            out.append(b)
        else:
            out.extend(_lift_segment(a, b, surf, tol)[1:])
    return np.array(out)


# --------------------------------------------------------------------------
#  the lines
# --------------------------------------------------------------------------

def _runs(mask, shortest=2):
    """The inclusive (start, stop) index ranges of the True runs in a 1D mask, each of at
    least `shortest` cells."""
    edges = np.diff(np.concatenate(([False], mask, [False])).astype(np.int8))
    return [(int(a), int(b) - 1) for a, b in zip(np.flatnonzero(edges == 1),
                                                 np.flatnonzero(edges == -1))
            if b - a >= shortest]


def _zigzag(allowed, xs, ys, rows, level):
    """The parallel lines of one level, over the cells where the tool may go.

    `allowed` says per cell whether the tool may cut there at this level; the lines run in X
    over the `rows` the stepover picked, and a line is split where the tool has to stop, so
    every piece comes out as its own polyline. The direction turns with every line, so the
    mill does not lift between two lines that follow each other.
    """
    paths = []
    forward = True
    for j in rows:
        for i0, i1 in _runs(allowed[j]):
            cells = slice(i0, i1 + 1)
            line = np.stack([xs[cells], np.full(i1 - i0 + 1, ys[j]),
                             np.full(i1 - i0 + 1, level)], axis=1)
            paths.append(np.ascontiguousarray(line[::-1] if not forward else line))
        forward = not forward
    return paths


def _steps(first, last, step):
    """The levels of a level-by-level pass: `first` and then one `step` lower each time, the
    last one exactly on `last`, so the mill ends where the model ends and not halfway through
    a step."""
    step = max(float(step), 1e-6)
    levels = []
    z = float(first)
    while z > float(last) + 1e-9:
        levels.append(z)
        z -= step
    levels.append(float(last))
    return levels


#: how many flat cells of one height make a floor that `_floor_levels` gives a level of its own
FLOOR_CELLS = 4


def _floor_levels(surface, stock_to_leave, z0, z1):
    """The heights of the flat floors of the tool surface, with the skin left over.

    A flat floor is a height the surface keeps over an area: the floor of a slot, a shelf,
    the top of a part - and a level-by-level pass walks past those, so a floor that stands
    between two levels keeps up to a whole `step_down` of material above the model. A cell
    is flat when both its neighbours along X or along Y stand at its own height and none of
    the four stands lower, so a ramp, which falls on one side, gives no floors; every height (rounded to a thousandth of a
    millimetre) that at least `FLOOR_CELLS` flat cells share is a floor. The floor plus
    `stock_to_leave` is the level, and only the levels between `z0` and `z1` are kept,
    because the bottom and the top of the stock bound the pass.
    """
    surface = np.asarray(surface, dtype=np.float64)
    if surface.ndim != 2 or min(surface.shape) < 3:
        return []
    mid = surface[1:-1, 1:-1]
    near = [surface[:-2, 1:-1], surface[2:, 1:-1], surface[1:-1, :-2], surface[1:-1, 2:]]
    same = [np.abs(n - mid) < 1e-6 for n in near]
    lower = np.zeros(mid.shape, dtype=bool)
    for n, s in zip(near, same):
        lower |= (n < mid) & ~s
    # level along Y or along X, and nothing around it lower: a floor, the bottom of a narrow
    # slot whose walls rise on both sides included, but no ramp, which falls on one side
    flat = ((same[0] & same[1]) | (same[2] & same[3])) & ~lower
    unique, counts = np.unique(np.round(mid[flat], 3), return_counts=True)
    levels = set()
    for v, n in zip(unique, counts):
        if int(n) < FLOOR_CELLS:               # a spot is no floor
            continue
        h = round(float(v) + float(stock_to_leave), 3)
        if z0 < h < z1:
            levels.add(h)
    return sorted(levels, reverse=True)        # top to bottom


def _line_indices(n, res, spacing):
    """The grid indices of the parallel lines, `spacing` millimetres apart over the grid.

    The lines are taken on the exact spacing and land on the nearest cell, so a stepover
    that does not divide the grid still gives evenly spaced cuts and not a drift that
    grows with every line.
    """
    spacing = max(float(spacing), res)
    count = int(math.floor((n - 1) * res / spacing + 1e-9))
    return [min(int(round(k * spacing / res)), n - 1) for k in range(count + 1)]


def roughing(Z, xs, ys, res, stock, tool, step_down=2.0, stepover=0.4,
             stock_to_leave=0.3):
    """The stock away, level by level: parallel zig-zag lines in X.

    The levels run from the top of the stock down to the bottom of the model in
    `step_down` steps, and the last one lands exactly on the bottom. At a level the tool
    may go down at a cell as soon as the tool surface plus `stock_to_leave` stands at or
    below that level: everything higher is still in the way and the tool would break
    itself against it. `stepover` is a fraction of the diameter, so a wide cutter makes
    wide lines.

    A line is split where the tool has to stop, and every piece comes out as its own
    polyline, in the order the mill visits them; `to_gcode` brings the cutter up to the
    safe height between the pieces.

    A mill moves in a straight line between two points of a line, and that line can pass
    below the tool surface where the surface rises steeply - so after a pass is built
    every segment is checked against the surface (`Surface`) and gets the points it
    needs to stay above it within `SURFACE_TOL`, also where it stays inside one cell.

    The levels are the step-down levels plus the flat floors of the tool surface, because a
    floor between two levels keeps up to a whole `step_down` of material and the step-down
    levels alone walk past it (`_floor_levels`).
    """
    surface = tool_surface(Z, res, tool)
    rows = _line_indices(len(ys), res, stepover * tool.diameter)
    steps = _steps(stock.z1 - step_down, stock.z0, step_down)
    floors = [h for h in _floor_levels(surface, stock_to_leave, stock.z0, stock.z1)
              if all(abs(h - s) >= 0.05 for s in steps)]   # a floor on a level is a step
    paths = []
    for level in sorted(set(steps + floors), reverse=True):     # top to bottom
        allowed = surface + stock_to_leave <= level + 1e-9
        if not allowed.any():
            continue
        paths += _zigzag(allowed, xs, ys, rows, level)
    if Z.size and len(xs) and len(ys):
        surf = Surface(Z, res, float(xs[0]), float(ys[0]), tool)
        paths = [_lift_path(p, surf) for p in paths]
    return paths


def _disc(res, radius):
    """The cell offsets within `radius` millimetres of the centre, for `_dilate`."""
    return tool_offsets(res, Tool("flat", 2.0 * max(float(radius), 0.0)))


def _in_stock(points, stock):
    """Whether the points (x, y) stand inside the stock rectangle."""
    return ((points[:, 0] >= stock.x0) & (points[:, 0] <= stock.x1)
            & (points[:, 1] >= stock.y0) & (points[:, 1] <= stock.y1))


def _clip_to_stock(loop, stock):
    """The pieces of a closed loop that stand inside the stock, cut off where it leaves it;
    a piece of one point is no piece."""
    points = np.asarray(loop, dtype=np.float64)
    return [piece for piece in _pieces(points, _in_stock(points, stock))
            if len(piece) >= 2]


def _climbing(points, free, xs, ys, res):
    """The points of a ring the way the cutter climbs it: with the free side on its left.

    A spindle turns clockwise seen from above, so the cutter climbs when the material stands
    on the right of its way. What is still to come off a ring lies on its blocked side - the
    part side round a boss, the wall side in a pocket - so a ring runs clockwise round a
    boss and counter-clockwise in a pocket. Which side is free is read off the grid a little
    to the left and to the right of a few of its segments; a vote, so a segment along the
    stock edge or through a corner of a cell does not decide alone.
    """
    a, b = points[:-1], points[1:]
    d = b - a
    length = np.hypot(d[:, 0], d[:, 1])
    keep = length > 1e-12
    if not keep.any():
        return points
    a, d, length = a[keep], d[keep], length[keep]
    pick = np.linspace(0, len(a) - 1, min(len(a), 16)).round().astype(int)
    mid = a[pick] + 0.5 * d[pick]
    left = np.column_stack([-d[pick, 1], d[pick, 0]]) / length[pick, None] * (0.75 * res)
    ny, nx = free.shape

    def free_at(p):
        i = np.clip(np.round((p[:, 0] - xs[0]) / res).astype(int), 0, nx - 1)
        j = np.clip(np.round((p[:, 1] - ys[0]) / res).astype(int), 0, ny - 1)
        return free[j, i]

    vote = int(np.sum(free_at(mid + left) & ~free_at(mid - left))) \
        - int(np.sum(free_at(mid - left) & ~free_at(mid + left)))
    return points if vote >= 0 else points[::-1]


def _rings(free, xs, ys, res, stock):
    """The outlines of the free cells of one ring: the loops of the grid at 0.5, clipped to
    the stock and turned so the cutter climbs them (`_climbing`).

    The grid gets one row and one column of 1.0 on every side, and the axes one cell more,
    so a ring that runs off the stock closes there instead of breaking open at its edge;
    what stands outside the stock is cut off again afterwards, and the pieces of a
    ring that runs off it are the part of it that is still over the material.
    """
    pad = np.ones((free.shape[0] + 2, free.shape[1] + 2), dtype=np.float64)
    pad[1:-1, 1:-1] = free.astype(np.float64)
    pxs = np.concatenate(([float(xs[0]) - res], np.asarray(xs, dtype=np.float64),
                          [float(xs[-1]) + res]))
    pys = np.concatenate(([float(ys[0]) - res], np.asarray(ys, dtype=np.float64),
                          [float(ys[-1]) + res]))
    out = []
    for loop in _contours(pad, pxs, pys, 0.5):
        for piece in _clip_to_stock(loop, stock):
            out.append(_climbing(piece, free, xs, ys, res))
    return out


def offset_roughing(Z, xs, ys, res, stock, tool, step_down=2.0, stepover=0.4,
                    stock_to_leave=0.3):
    """The stock away, level by level: closed rings that follow the part instead of lines.

    The levels are the ones of `roughing` - the step-down levels down to the bottom of the
    model plus the flat floors of the tool surface - and so is the test of the cells the
    tool may cut at a level: the tool surface plus `stock_to_leave` at or below it. What
    may not be cut there is blocked, and **ring k** is the outline of the cells that stand
    `k` stepovers of the diameter further away from it: the loops at 0.5 of the free cells
    once the blocked cells have grown by one cell and then by the stepover k times (each
    ring grows the one before it, so a ring costs the same however far out it lies),
    clipped to the stock. The
    rings are cut from the outside in, the largest `k` first down to the ring that hugs the
    part, so the cutter takes about the same width all the way round. A level where nothing
    may be cut is skipped; a level where everything may - an open floor - takes its rings
    inward from the edge of the map instead, blocked being a one-cell border.

    Every loop is one polyline at its level, turned so the cutter climbs it, and
    every one goes through `_lift_path` with the surface of the tool, as `roughing` does.
    """
    Z = np.asarray(Z, dtype=np.float64)
    if Z.ndim != 2 or min(Z.shape) < 2 or not len(xs) or not len(ys):
        return []
    surface = tool_surface(Z, res, tool)
    steps = _steps(stock.z1 - step_down, stock.z0, step_down)
    floors = [h for h in _floor_levels(surface, stock_to_leave, stock.z0, stock.z1)
              if all(abs(h - s) >= 0.05 for s in steps)]
    paths = []
    spacing = max(float(stepover) * float(tool.diameter), res)   # a ring grows a cell
    for level in sorted(set(steps + floors), reverse=True):     # top to bottom
        rings = _level_rings(surface, Z, xs, ys, res, stock, spacing, level, stock_to_leave)
        paths += [np.column_stack([ring[:, 0], ring[:, 1],
                                   np.full(len(ring), float(level))])
                  for _grown, ring in rings]
    if Z.size and len(xs) and len(ys):
        surf = Surface(Z, res, float(xs[0]), float(ys[0]), tool)
        paths = [_lift_path(p, surf) for p in paths]
    return paths


def _level_rings(surface, Z, xs, ys, res, stock, spacing, level, stock_to_leave):
    """The rings of one level of the ring roughing, the outermost first, each with the mask
    of blocked cells it stands on.

    The rings of `offset_roughing` and of `adaptive_roughing` are the same ones, so they are
    built here once. **Ring k** is the outline of the free cells once the blocked cells have
    grown by one cell and then by the stepover k times, each ring growing the one before it,
    so a ring costs the same however far out it lies. The mask comes back with every ring:
    `offset_roughing` needs nothing of it, but adaptive clearing puts a piece in between two
    rings where one would bite too deep, and the outline of the free cells halfway between
    two rings is the mask of the one inside grown by half a step.
    """
    allowed = surface + stock_to_leave <= level + 1e-9
    if not allowed.any():
        return []
    if allowed.all():                       # an open level: rings in from the map edge
        blocked = np.zeros(Z.shape, dtype=bool)
        blocked[0, :] = blocked[-1, :] = True
        blocked[:, 0] = blocked[:, -1] = True
    else:
        blocked = ~allowed
    grown = _dilate(blocked, _disc(res, res))
    step = _disc(res, spacing)
    rings = []
    while True:
        free = ~grown
        if not free.any():
            break
        rings += [(grown, ring) for ring in _rings(free, xs, ys, res, stock)]
        grown = _dilate(grown, step)
    return list(reversed(rings))            # the outermost ring first


def _stock_cells(xs, ys, stock):
    """The cells whose centre stands inside the rectangle of the stock: the material and
    nothing else of the map."""
    x = np.asarray(xs, dtype=np.float64)[None, :]
    y = np.asarray(ys, dtype=np.float64)[:, None]
    return (x >= stock.x0) & (x <= stock.x1) & (y >= stock.y0) & (y <= stock.y1)


def _straight_engagement(stepover):
    """The share of the rim of the cutter in material on a straight wall at this stepover:
    the arc of its footprint the next ring overlaps with the one before it."""
    return math.acos(min(max(1.0 - 2.0 * float(stepover), -1.0), 1.0)) / math.pi


def _rim(res, radius):
    """The offsets of the footprint of the cutter that stand on its rim - the cells at least
    `res` inside the radius - the ones the engagement of a cut is measured over."""
    return [(di, dj) for di, dj, _ in _disc(res, radius)
            if math.hypot(di * res, dj * res) >= radius - res]


def _at(grid, points, xs, ys, res):
    """The values of a grid at the points (x, y), a point off the grid taking the cell of the
    edge nearest to it."""
    i = np.clip(np.round((points[:, 0] - float(xs[0])) / res).astype(np.int64),
                0, grid.shape[1] - 1)
    j = np.clip(np.round((points[:, 1] - float(ys[0])) / res).astype(np.int64),
                0, grid.shape[0] - 1)
    return grid[j, i]


def _engagement(points, cut, material, xs, ys, res, rim):
    """The share of the rim of the cutter in material at every point of a path: how much of
    its rim stands outside what is cleared already and inside the stock."""
    busy = np.zeros(len(points), dtype=np.int64)
    i = np.round((points[:, 0] - float(xs[0])) / res).astype(np.int64)
    j = np.round((points[:, 1] - float(ys[0])) / res).astype(np.int64)
    for di, dj in rim:
        ii, jj = i + di, j + dj
        on = (ii >= 0) & (ii < cut.shape[1]) & (jj >= 0) & (jj < cut.shape[0])
        ii = np.clip(ii, 0, cut.shape[1] - 1)
        jj = np.clip(jj, 0, cut.shape[0] - 1)
        busy += on & ~cut[jj, ii] & material[jj, ii]        # off the map is air
    return busy / float(len(rim))


def _cells_under(path, xs, ys, res):
    """The cells a path stands over: its points with a point at most a cell after another,
    each of them rounded to the cell it is nearest to."""
    pts = np.asarray(path, dtype=np.float64)
    if len(pts) < 2:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    out = [pts[:1]]
    for a, b in zip(pts[:-1], pts[1:]):
        d = b - a
        n = int(math.ceil(math.hypot(d[0], d[1]) / res))
        if n < 1:
            continue
        t = np.arange(1, n + 1, dtype=np.float64) / n
        out.append(a[None, :] + t[:, None] * d[None, :])
    pts = np.concatenate(out)
    return (np.round((pts[:, 0] - float(xs[0])) / res).astype(np.int64),
            np.round((pts[:, 1] - float(ys[0])) / res).astype(np.int64))


def _mask_of(shape, i, j):
    """The grid that is True on the cells (i, j) and nowhere else; the ones off the grid are
    left out."""
    keep = (i >= 0) & (i < shape[1]) & (j >= 0) & (j < shape[0])
    out = np.zeros(shape, dtype=bool)
    out[j[keep], i[keep]] = True
    return out


def _clear(cut, path, xs, ys, res, footprint):
    """The map of what is cleared after the cutter has run over `path`: the cells under it
    grown by the footprint of the tool, joined to what was cleared before."""
    i, j = _cells_under(path, xs, ys, res)
    return cut | _dilate(_mask_of(cut.shape, i, j), footprint)


def _stretches(line, keep):
    """The runs of a ring where `keep` holds. A closed ring may wrap round its seam
    (`_pieces`); a ring the stock edge cut open may not, or its last point would be joined
    straight to its first, right through the material."""
    pts = np.asarray(line, dtype=np.float64)
    if len(pts) >= 2 and np.allclose(pts[0], pts[-1]):
        return _pieces(pts, keep)
    return [pts[a:b + 1] for a, b in _runs(np.asarray(keep, dtype=bool))]


def adaptive_roughing(Z, xs, ys, res, stock, tool, step_down=2.0, stepover=0.4,
                      stock_to_leave=0.3, max_engagement=None):
    """The stock away, level by level in rings, and never more of the cutter in material
    than asked for.

    The levels and the rings are the ones of `offset_roughing` - `_level_rings` builds them
    for both - and they are cut in the same order, the outermost ring first. A ring alone
    takes one stepover along a straight wall but a much wider bite where it turns round an
    inside corner of the material, the ring bending towards the part. **The engagement** of
    a point of a ring is the share of the rim of the cutter - the cells of its footprint on
    its rim - that stands in material and is not cleared yet, and `max_engagement` says how
    much of it a cut may take; None takes the engagement of a straight cut at the stepover,
    `acos(1 - 2 * stepover) / pi`. Where a ring runs over that, a piece is cut first along
    the outline of the free cells halfway between this ring and the one outside it - the mask
    of it grown by half a step - over the over-engaged stretch alone, and the ring follows;
    that piece is halved again at most three times and never finer than a cell.

    What a piece or a ring clears is remembered per level: the cells under the path grown by
    the footprint of the tool, on top of the cells outside the stock, so the engagement of
    the next cut reads what is left and not what stood there at the start of the level.
    Every path climbs (`_climbing`) and goes through `_lift_path`, as in `offset_roughing`.
    """
    Z = np.asarray(Z, dtype=np.float64)
    if Z.ndim != 2 or min(Z.shape) < 2 or not len(xs) or not len(ys):
        return []
    surface = tool_surface(Z, res, tool)
    steps = _steps(stock.z1 - step_down, stock.z0, step_down)
    floors = [h for h in _floor_levels(surface, stock_to_leave, stock.z0, stock.z1)
              if all(abs(h - s) >= 0.05 for s in steps)]
    spacing = max(float(stepover) * float(tool.diameter), res)   # a ring grows a cell
    limit = (_straight_engagement(stepover) if max_engagement is None
             else float(max_engagement))
    material = _stock_cells(xs, ys, stock)
    rim = _rim(res, tool.radius)
    footprint = _disc(res, tool.radius)
    reach = _disc(res, tool.radius + spacing)
    paths = []
    for level in sorted(set(steps + floors), reverse=True):     # top to bottom
        rings = _level_rings(surface, Z, xs, ys, res, stock, spacing, level, stock_to_leave)
        if not rings:
            continue
        cut = ~material                                         # nothing is cleared yet
        for grown, ring in rings:
            ring = np.asarray(ring, dtype=np.float64)
            busy = _engagement(ring, cut, material, xs, ys, res, rim)
            half = spacing / 2.0
            for _ in range(4):                      # the piece, and three halvings of it
                over = busy > limit + 1e-12
                if not over.any() or half < res:
                    break
                i = np.round((ring[over, 0] - float(xs[0])) / res).astype(np.int64)
                j = np.round((ring[over, 1] - float(ys[0])) / res).astype(np.int64)
                near = _dilate(_mask_of(cut.shape, i, j), reach)
                for loop in _rings(~_dilate(grown, _disc(res, half)), xs, ys, res, stock):
                    for piece in _stretches(loop, _at(near, loop, xs, ys, res)):
                        if len(piece) < 2:
                            continue
                        piece_path = np.column_stack([piece[:, 0], piece[:, 1],
                                                      np.full(len(piece), float(level))])
                        paths.append(piece_path)
                        cut = _clear(cut, piece_path, xs, ys, res, footprint)
                busy = _engagement(ring, cut, material, xs, ys, res, rim)
                half /= 2.0
            path = np.column_stack([ring[:, 0], ring[:, 1],
                                    np.full(len(ring), float(level))])
            paths.append(path)
            cut = _clear(cut, path, xs, ys, res, footprint)
    if Z.size and len(xs) and len(ys):
        surf = Surface(Z, res, float(xs[0]), float(ys[0]), tool)
        paths = [_lift_path(p, surf) for p in paths]
    return paths


def _regions(mask):
    """The connected regions of a 2D True mask, each a (mask, i0, i1, j0, j1) of its cells.

    A flood fill in numpy and nothing else: one region at a time, the frontier of the region
    stands as the cells still to visit, and every round the whole frontier is expanded at
    once - the four neighbours of every frontier cell are checked against the mask and the
    True ones that are not seen yet join the region, until the region has all it can reach.
    Each region comes out with its bounding box and the True cells of it, so a region that
    stands alone is cut on its own and a slot is one region of its own. `scipy` is not a
    dependency and not needed here.
    """
    ny, nx = mask.shape
    seen = np.zeros(mask.shape, dtype=bool)
    out = []
    for seed in np.argwhere(mask):
        j, i = int(seed[0]), int(seed[1])
        if seen[j, i]:
            continue
        seen[j, i] = True
        front = np.array([[j, i]], dtype=np.int64)       # the cells still to visit
        cells = np.array([[j, i]], dtype=np.int64)       # the cells of this region
        while front.size:
            hits = []
            for dj, di in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                jj = front[:, 0] + dj
                ii = front[:, 1] + di
                ok = (jj >= 0) & (jj < ny) & (ii >= 0) & (ii < nx)
                jc = np.clip(jj, 0, ny - 1)
                ic = np.clip(ii, 0, nx - 1)
                hit = mask[jc, ic] & ~seen[jc, ic] & ok
                new = front[hit] + np.array([dj, di], dtype=np.int64)
                seen[new[:, 0], new[:, 1]] = True
                cells = np.concatenate((cells, new))
                hits.append(new)
            front = np.concatenate(hits)
        lo_j, hi_j = int(cells[:, 0].min()), int(cells[:, 0].max())
        lo_i, hi_i = int(cells[:, 1].min()), int(cells[:, 1].max())
        sub = np.zeros((hi_j - lo_j + 1, hi_i - lo_i + 1), dtype=bool)
        sub[cells[:, 0] - lo_j, cells[:, 1] - lo_i] = True
        out.append((sub, lo_i, hi_i, lo_j, hi_j))
    return out


def rest_roughing(Z, xs, ys, res, stock, tool, prev_tool, step_down, stepover,
                  stock_to_leave=0.3):
    """The rest the previous cutter left, roughed with a smaller cutter.

    The rest is the material the previous cutter left behind: at every level the cells the
    new surface allows are grown by its footprint and the ones the previous surface allows
    are grown by its own, and what only the new one may go to is the rest. The rest is cut
    as the connected regions of it, along the longer side of the bounding box of each
    region, with lines a stepover of the diameter apart and a zig-zag as `roughing` does.
    Nothing comes out when `prev_tool` is not larger than `tool`, because then there is no
    rest at all. The levels are the step-down levels plus the flat floors of the tool
    surface, the same as in `roughing`, because a floor between two levels keeps up to a
    whole `step_down` of material of the rest (`_floor_levels`).
    """
    if prev_tool is None or float(prev_tool.diameter) <= float(tool.diameter) + 1e-9:
        return []
    surface = tool_surface(Z, res, tool)
    before = tool_surface(Z, res, prev_tool)
    tool_off = tool_offsets(res, tool)
    prev_off = tool_offsets(res, prev_tool)
    steps = _steps(stock.z1 - step_down, stock.z0, step_down)
    floors = [h for h in _floor_levels(surface, stock_to_leave, stock.z0, stock.z1)
              if all(abs(h - s) >= 0.05 for s in steps)]
    paths = []
    for level in sorted(set(steps + floors), reverse=True):
        new = surface + stock_to_leave <= level + 1e-9
        old = before + stock_to_leave <= level + 1e-9
        rest = _dilate(new, tool_off) & ~_dilate(old, prev_off)
        cut = new & _dilate(rest, tool_off)
        if not cut.any():
            continue
        for sub, i0, i1, j0, j1 in _regions(cut):
            width, height = i1 - i0 + 1, j1 - j0 + 1
            forward = True
            if height >= width:                         # the longer side is Y: lines in Y
                for i in _line_indices(width, res, stepover * tool.diameter):
                    col = i0 + i
                    for r0, r1 in _runs(sub[:, i], shortest=1):
                        n = r1 - r0 + 1
                        line = np.stack([np.full(n, xs[col]),
                                        ys[j0 + r0:j0 + r1 + 1],
                                        np.full(n, level)], axis=1)
                        paths.append(np.ascontiguousarray(line[::-1] if not forward else line))
                    forward = not forward
            else:                                       # the longer side is X: lines in X
                for j in _line_indices(height, res, stepover * tool.diameter):
                    row = j0 + j
                    for c0, c1 in _runs(sub[j], shortest=1):
                        n = c1 - c0 + 1
                        line = np.stack([xs[i0 + c0:i0 + c1 + 1],
                                        np.full(n, ys[row]),
                                        np.full(n, level)], axis=1)
                        paths.append(np.ascontiguousarray(line[::-1] if not forward else line))
                    forward = not forward
    if Z.size and len(xs) and len(ys):
        surf = Surface(Z, res, float(xs[0]), float(ys[0]), tool)
        paths = [_lift_path(p, surf) for p in paths]
    return paths


def finishing(Z, xs, ys, res, tool, angle=0, stepover=None):
    """Parallel raster finishing: lines in X, or in Y at `angle` 90, over the tool surface.

    Every line follows the tool tip Z along its way, so a ball nose stays on the model
    also over a dome; the lines are cut zig-zag and split where the model runs out,
    because a line that goes on over the waste board burns nothing but time. `stepover`
    is in millimetres here and not a fraction of the diameter: it is the scallop that
    stands between two lines, and a tenth of the diameter is what a ball nose leaves.

    A mill moves in a straight line between two points of a line, and where the surface
    rises steeply - the convex edge of a box - that line passes below the surface and
    cuts the part; so after a pass is built every segment is checked against the surface
    (`Surface`) and gets the points it needs to stay above it within `SURFACE_TOL`.
    """
    if stepover is None:
        stepover = max(tool.diameter * 0.1, 0.3)
    surface = tool_surface(Z, res, tool)
    floor = float(Z.min())
    solid = surface > floor + 1e-9
    stepover = max(float(stepover), res)
    paths = []
    for n, line in enumerate(_line_indices(len(xs if angle == 90 else ys), res, stepover)):
        forward = n % 2 == 0
        if angle == 90:
            for j0, j1 in _runs(solid[:, line]):
                cells = slice(j0, j1 + 1)
                seg = np.stack([np.full(j1 - j0 + 1, xs[line]), ys[cells],
                                surface[cells, line]], axis=1)
                paths.append(np.ascontiguousarray(seg[::-1] if not forward else seg))
        else:
            for i0, i1 in _runs(solid[line]):
                cells = slice(i0, i1 + 1)
                seg = np.stack([xs[cells], np.full(i1 - i0 + 1, ys[line]),
                                surface[line, cells]], axis=1)
                paths.append(np.ascontiguousarray(seg[::-1] if not forward else seg))
    if Z.size and len(xs) and len(ys):
        surf = Surface(Z, res, float(xs[0]), float(ys[0]), tool)
        paths = [_lift_path(p, surf) for p in paths]
    return paths


def _band_lines(sub, i0, j0, xs, ys, surface, res, spacing, shortest, along_y):
    """The lines of `pencil` over one region `sub` of the band, whose corner is cell (i0, j0):
    in Y when `along_y`, else in X, `spacing` millimetres apart, every run of at least
    `shortest` cells at the tool surface of its cells, zig-zag."""
    paths = []
    forward = True
    height, width = sub.shape
    if along_y:
        for i in _line_indices(width, res, spacing):
            col = i0 + i
            for r0, r1 in _runs(sub[:, i], shortest=shortest):
                cells = slice(j0 + r0, j0 + r1 + 1)
                line = np.stack([np.full(r1 - r0 + 1, xs[col]), ys[cells],
                                 surface[cells, col]], axis=1)
                paths.append(np.ascontiguousarray(line if forward else line[::-1]))
            forward = not forward
    else:
        for j in _line_indices(height, res, spacing):
            row = j0 + j
            for c0, c1 in _runs(sub[j], shortest=shortest):
                cells = slice(i0 + c0, i0 + c1 + 1)
                line = np.stack([xs[cells], np.full(c1 - c0 + 1, ys[row]),
                                 surface[row, cells]], axis=1)
                paths.append(np.ascontiguousarray(line if forward else line[::-1]))
            forward = not forward
    return paths


def pencil(Z, xs, ys, res, tool, prev_tool, tol=0.05, stepover=None):
    """The corners a ball nose leaves: a smaller ball along the inside corners it cannot reach.

    A finishing pass leaves material in every concave corner and fillet that is tighter than
    its radius - the foot of a wall, the inside of a slot - because a ball cannot come down
    into it. What it leaves is the difference of the two envelopes (`envelope`): the surface
    the previous cutter lays down minus the one this cutter lays down, and the cells where
    that stands more than `tol` above are the material only the smaller cutter can take.

    Those bands are cut per connected region of the mask with lines in X and in Y, keeping
    only the runs longer than the previous cutter is wide: so a band along a wall is cut
    along it, and no line crosses a band and leaves a bead between two crossings. A small
    region with no such run is cut along the longer side of its bounding box. Every point of
    a line stands at the tool surface of this cutter and follows it, as `finishing` does,
    and not at one flat level. Every path goes through `_lift_path` with
    the surface of this cutter, so a straight move between two points of a band never dips
    into the part where the surface rises steeply.

    Nothing comes out when `prev_tool` is no end mill or ball nose, when it is not larger than
    `tool` - then there is no rest at all - or when no cell has material left for this
    cutter. `stepover` is the distance between the lines in millimetres and a fraction of the
    diameter when it is left out.
    """
    if prev_tool is None or tool is None or prev_tool.kind not in ("flat", "ball"):
        return []
    if float(prev_tool.diameter) <= float(tool.diameter) + 1e-9:
        return []
    Z = np.asarray(Z, dtype=np.float64)
    if Z.ndim != 2 or min(Z.shape) < 2 or not len(xs) or not len(ys):
        return []
    band = envelope(Z, res, prev_tool) - envelope(Z, res, tool) > float(tol)
    if not band.any():
        return []
    surface = tool_surface(Z, res, tool)
    spacing = max(float(stepover) if stepover else float(tool.diameter) * 0.4, res)
    long_run = max(2, int(math.ceil(float(prev_tool.diameter) / res)))
    paths = []
    for sub, i0, i1, j0, j1 in _regions(band):
        width, height = i1 - i0 + 1, j1 - j0 + 1
        # a band along a wall is cut along it: lines in Y keep only the runs longer than the
        # wider cutter, lines in X the same, so no line crosses a band and leaves a bead
        # between two crossings; a small region with no such run is cut along its longer side
        region = (_band_lines(sub, i0, j0, xs, ys, surface, res, spacing, long_run, True)
                  + _band_lines(sub, i0, j0, xs, ys, surface, res, spacing, long_run, False))
        if not region:
            region = _band_lines(sub, i0, j0, xs, ys, surface, res, spacing, 1,
                                 height >= width)
        paths += region
    surf = Surface(Z, res, float(xs[0]), float(ys[0]), tool)
    return [_lift_path(p, surf) for p in paths]


# --------------------------------------------------------------------------
#  waterline finishing
# --------------------------------------------------------------------------

#: the marching squares table: per case - the four corners of a cell above the level, counted
#: as 1, 2, 4 and 8 from the corner under and to the left - the pairs of cell edges the
#: contour runs through that cell, numbered 0 under, 1 to the right, 2 above and 3 to the left.
_MARCHING = {1: ((3, 0),), 2: ((0, 1),), 3: ((3, 1),), 4: ((1, 2),), 6: ((0, 2),),
             7: ((3, 2),), 8: ((2, 3),), 9: ((0, 2),), 11: ((1, 2),), 12: ((3, 1),),
             13: ((0, 1),), 14: ((3, 0),)}

#: the two cases where the level touches two opposite corners are a saddle and have two ways
#: round the cell: the first pairs the corners that stand above the level, which is what the
#: middle of the cell does when it stands above the level too, and the second pairs the ones
#: below it. `_contours` takes the one the middle of the cell agrees with.
_SADDLE = {5: (((0, 1), (2, 3)), ((3, 0), (1, 2))),
           10: (((3, 0), (1, 2)), ((0, 1), (2, 3)))}


def _contours(grid, xs, ys, level):
    """The closed loops where `grid` crosses `level`, each a list of (x, y) that ends where
    it began.

    Marching squares over the grid and nothing else: in every cell the edges the level
    crosses get a point on them by linear interpolation between the two corners of that edge,
    and the points of a cell are joined as the table above says the surface runs through it.
    A point on an edge is the same point seen from both cells that share it, so the segments
    chain into loops on their own. A grid with less than two rows or columns has no cell to
    cross and gives nothing.
    """
    Z = np.asarray(grid, dtype=np.float64)
    if Z.ndim != 2 or Z.shape[0] < 2 or Z.shape[1] < 2:
        return []
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    z00, z10 = Z[:-1, :-1], Z[:-1, 1:]
    z01, z11 = Z[1:, :-1], Z[1:, 1:]
    case = ((z00 >= level).astype(np.int64) + 2 * (z10 >= level).astype(np.int64)
            + 4 * (z11 >= level).astype(np.int64) + 8 * (z01 >= level).astype(np.int64))
    high = 0.25 * (z00 + z10 + z01 + z11) >= level        # the saddle cases
    dx, dy = xs[1:] - xs[:-1], ys[1:] - ys[:-1]

    def along(a, b):
        """Where the straight line from a to b crosses the level, as a fraction of the way."""
        step = b - a
        return np.clip((level - a) / np.where(step == 0, 1.0, step), 0.0, 1.0)

    cut_x0 = xs[:-1][None, :] + along(z00, z10) * dx[None, :]    # the point on the edge below
    cut_x1 = xs[:-1][None, :] + along(z01, z11) * dx[None, :]    # the one on the edge above
    cut_y0 = ys[:-1][:, None] + along(z00, z01) * dy[:, None]    # the one on the edge left
    cut_y1 = ys[:-1][:, None] + along(z10, z11) * dy[:, None]    # the one on the edge right

    def key(edge, j, i):
        """The crossing of one edge of the cell (j, i), named as the cell next to it names it."""
        if edge in (0, 2):
            return ("h", j if edge == 0 else j + 1, i)
        return ("v", j, i if edge == 3 else i + 1)

    def point(edge, j, i):
        """The (x, y) of that crossing."""
        if edge == 0:
            return (float(cut_x0[j, i]), float(ys[j]))
        if edge == 2:
            return (float(cut_x1[j, i]), float(ys[j + 1]))
        if edge == 3:
            return (float(xs[i]), float(cut_y0[j, i]))
        return (float(xs[i + 1]), float(cut_y1[j, i]))

    points, links = {}, {}
    for n in range(1, 15):
        where = np.argwhere(case == n)
        if not len(where):
            continue
        for j, i in where:
            pairs = _SADDLE[n][0 if bool(high[j, i]) else 1] if n in _SADDLE else _MARCHING[n]
            for a, b in pairs:
                ka, kb = key(a, int(j), int(i)), key(b, int(j), int(i))
                points.setdefault(ka, point(a, int(j), int(i)))
                points.setdefault(kb, point(b, int(j), int(i)))
                links.setdefault(ka, []).append(kb)
                links.setdefault(kb, []).append(ka)
    loops, seen = [], set()
    for start in links:
        if start in seen:
            continue
        seen.add(start)
        loop = [start]
        while True:
            nxt = next((k for k in links[loop[-1]] if k not in seen), None)
            if nxt is None:
                break
            seen.add(nxt)
            loop.append(nxt)
        if len(loop) >= 3:
            pts = [points[k] for k in loop]
            loops.append(pts + [pts[0]])
    return loops


def _slope(surface, res):
    """The slope of the tool surface in every cell, in degrees from the horizontal."""
    dz_dy, dz_dx = np.gradient(surface, float(res), float(res))
    return np.degrees(np.arctan(np.hypot(dz_dx, dz_dy)))


def _pieces(loop, keep):
    """The runs of consecutive points of a closed loop where `keep` holds, cut off where it
    does not; a loop that is kept whole comes out whole and one that is nowhere kept comes out
    empty. The seam is the first point that is not kept, so no run wraps around the loop."""
    pts = np.asarray(loop, dtype=np.float64)
    keep = np.asarray(keep, dtype=bool)
    if not keep.any():
        return []
    if keep.all():
        return [pts]
    first = int(np.flatnonzero(~keep)[0])
    order = np.concatenate((np.arange(first, len(pts)), np.arange(first)))
    return [pts[order[a:b + 1]] for a, b in _runs(keep[order])]


def _steep(loop, slope, xs, ys, res, min_slope_deg):
    """The pieces of a contour loop that run down a wall steeper than `min_slope_deg`.

    A contour crosses the flat top of a model as well as its walls, and the flat parts are
    what the raster finish is for; only the pieces where the surface stands at least
    `min_slope_deg` from the horizontal are kept, cut off where the contour turns flat again.
    The slope is read at the cell the point stands in, the nearest one to it.
    """
    pts = np.asarray(loop, dtype=np.float64)
    i = np.clip(np.round((pts[:, 0] - float(xs[0])) / res).astype(np.int64),
                0, slope.shape[1] - 1)
    j = np.clip(np.round((pts[:, 1] - float(ys[0])) / res).astype(np.int64),
                0, slope.shape[0] - 1)
    return _pieces(pts, slope[j, i] >= min_slope_deg)


def _move_safe(a, b, surf, tol=SURFACE_TOL):
    """Whether the straight move from a to b stays above the tool surface within `tol`.

    The move is sampled along the straight line in steps of at most res/10 millimetres -
    the length of the move in three dimensions, as the machine travels it - and *at its two
    ends as well*, so a move shorter than a step is still asked about: the tip of a path
    that stands below the surface cuts the model however short the move to its neighbour is.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if surf.Z.size == 0:
        return True
    step = max(surf.res / 10.0, 1e-9)
    length = math.sqrt(float((b - a) @ (b - a)))
    n = max(int(math.ceil(length / step)), 1)
    t = np.arange(0, n + 1, dtype=np.float64) / n
    px = a[0] + t * (b[0] - a[0])
    py = a[1] + t * (b[1] - a[1])
    pz = a[2] + t * (b[2] - a[2])
    return bool(np.all(surf.tip_floor(px, py) - pz <= tol))


def _on_top(piece, surf, level):
    """The pieces of a contour where the cutter can be at `level`: the tool surface at the
    point stands at or below it, so the tip at that level is on top of the model and not in
    it. Where the surface stands above the level the mill would cut what is still there, and
    that is the work of the roughing and of the pass below, not of a finishing contour.

    This takes the points away, not the moves between them: a move from one point of a piece
    to the next can still pass through the model, which is what `_cut_safe` is for.
    """
    pts = np.asarray(piece, dtype=np.float64)
    return _pieces(pts, surf.tip_floor(pts[:, 0], pts[:, 1]) <= level + SURFACE_TOL)


def _cut_safe(path, surf, tol=SURFACE_TOL):
    """The polyline cut into the parts whose straight moves stay above the tool surface.

    A mill moves in a straight line from one point of a path to the next, and where the
    surface rises steeply that line goes through the model and cuts it, however high the two
    points stand. Every segment of a path is therefore asked here - `_move_safe` samples it
    at res/10 and at its ends - and a pass that a segment cannot follow is cut in two there:
    one polyline ends before the move that goes into the model and the next begins after it,
    so the machine retracts between the two instead of plunging through the wall. A point
    that stands below the surface on its own comes out with the moves around it.
    """
    pts = np.asarray(path, dtype=np.float64)
    if len(pts) < 2 or surf.Z.size == 0:
        return [pts] if len(pts) else []
    out, run = [], [pts[0]]
    for k in range(len(pts) - 1):
        if _move_safe(pts[k], pts[k + 1], surf, tol):
            run.append(pts[k + 1])
        else:
            if len(run) > 1:
                out.append(np.array(run))
            run = [pts[k + 1]]
    if len(run) > 1:
        out.append(np.array(run))
    return out


def waterline(Z, xs, ys, res, tool, step_down=0.5, min_slope_deg=30, z_top=None, z_bottom=None):
    """Constant-Z contour passes over the steep walls, where a raster leaves scallops.

    Parallel finishing lines running along a wall leave a scallop between every line; a
    waterline pass follows the wall at one height instead, so the mill takes the same depth
    out of the whole wall. The levels run from the top of the tool surface - the highest point
    the cutter can reach - down to the bottom of the model in `step_down` steps and the last
    one exactly on the bottom, unless `z_top` and `z_bottom` say otherwise, and at a level the
    contour of the tool surface where it crosses that level is traced (`_contours`).

    Only the pieces of a contour that the mill can cut are kept: the surface has to stand at
    least `min_slope_deg` from the horizontal there, because the flat top is what the raster
    finish is for. Every point of a pass gets the Z of its level, and the pieces of a level
    are visited nearest-neighbour from the point the previous one ended - but a piece is
    never joined to another one with a straight cut, because such a move goes through the
    model where the surface rises steeply; every piece is its own polyline and the machine
    retracts between them. A pass that even `_lift_path` cannot keep above the tool surface
    - the lift of a straight move over a wall would stand too high to be a cut - is cut in
    two by `_cut_safe` at the move that goes into the part, so no straight move of a waterline
    passes below the tool surface within `SURFACE_TOL`.
    """
    Z = np.asarray(Z, dtype=np.float64)
    if Z.ndim != 2 or min(Z.shape) < 2:
        return []
    surface = tool_surface(Z, res, tool)
    if z_top is None:
        z_top = float(surface.max())
    if z_bottom is None:
        z_bottom = float(Z.min())
    slope = _slope(surface, res)
    surf = Surface(Z, res, float(xs[0]), float(ys[0]), tool)
    paths, end = [], None
    for level in _steps(z_top, z_bottom, step_down):
        pieces = []
        for loop in _contours(surface, xs, ys, level):
            for piece in _steep(loop, slope, xs, ys, res, min_slope_deg):
                pieces += _on_top(piece, surf, level)
        while pieces:
            if end is None:                     # the first piece of the job: the longest one
                pick = max(range(len(pieces)), key=lambda k: len(pieces[k]))
            else:
                pick = min(range(len(pieces)),
                           key=lambda k: math.hypot(pieces[k][0, 0] - end[0],
                                                    pieces[k][0, 1] - end[1]))
            piece = pieces.pop(pick)
            end = piece[-1]
            pts = np.column_stack([piece[:, 0], piece[:, 1], np.full(len(piece), float(level))])
            paths += _cut_safe(_lift_path(pts, surf), surf)
    return paths


# --------------------------------------------------------------------------
#  the text for the machine
# --------------------------------------------------------------------------

def _drop_collinear(points, surface=None):
    """The points that are not on a straight line, within COLLINEAR_TOL millimetres.

    A finishing line over a flat top is thousands of points that all say the same thing;
    the machine does not need them and the file becomes needlessly big with them in it.
    A point is only dropped against the last point that was kept, so a gentle curve keeps
    the points it needs even when every three of them look like a straight line. With a
    `surface` given, a point is only dropped when it is collinear *and* not needed: the
    straight line from the kept point before it to the point after it is checked against
    the tool surface too, so the points `Surface` lifted a path above the surface stay in
    the G-code.
    """
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 3:
        return pts
    coords = pts.tolist()
    keep = [0]
    ax, ay, az = coords[0]
    for i in range(1, len(coords) - 1):
        bx, by, bz = coords[i]
        cx, cy, cz = coords[i + 1]
        ex, ey, ez = cx - ax, cy - ay, cz - az
        length = math.sqrt(ex * ex + ey * ey + ez * ez)
        if length <= 1e-9:
            continue
        ux, uy, uz = bx - ax, by - ay, bz - az
        gx, gy, gz = uy * ez - uz * ey, uz * ex - ux * ez, ux * ey - uy * ex
        straight = math.sqrt(gx * gx + gy * gy + gz * gz) / length <= COLLINEAR_TOL
        if not straight or (surface is not None
                            and not _chord_safe((ax, ay, az), (cx, cy, cz), surface)):
            keep.append(i)
            ax, ay, az = coords[i]
    keep.append(len(coords) - 1)
    return pts[keep]


def to_gcode(paths, tool, feed, plunge, rpm, safe_z, stock, angles=None, surface=None):
    """The toolpaths as G-code for a GRBL mill, with Z = 0 on the top of the stock.

    Between two polylines the cutter goes up to `safe_z`, travels and plunges at the
    plunge feed; along a polyline it cuts at `feed`. `angles` holds the A angle of every
    polyline for indexed 4th-axis work, and a `G0 A` line is written whenever that angle
    changes - the machine stops there and waits for the part to be turned. `surface` is
    the `Surface` of the cutter over the model, or a list with the `Surface` of every
    polyline when they belong to different cutters or sides (see `indexed`); with it, the
    collinear points that the straight moves need to stay above the tool surface are kept in
    the program.
    """
    lines = [f"; Volura {__version__}",
             f"; {tool.kind} tool {_num(tool.diameter)} mm",
             "G21", "G90", "G17", f"G0 Z{_num(safe_z)}",
             f"M3 S{int(round(rpm))}", "G4 P2"]
    last_angle = None
    for n, path in enumerate(paths):
        own = surface[n] if isinstance(surface, (list, tuple)) else surface
        pts = _drop_collinear(path, own)
        if len(pts) < 2:
            continue
        if angles is not None:
            a = float(angles[n])
            if a != last_angle and not (a == 0.0 and last_angle is None):
                lines.append(f"G0 A{_num(a)}")
            last_angle = a
        lines.append(f"G0 Z{_num(safe_z)}")
        lines.append(f"G0 X{_num(pts[0][0])} Y{_num(pts[0][1])}")
        lines.append(f"G1 Z{_num(pts[0][2] - stock.z1)} F{plunge:g}")
        for p in pts[1:]:
            lines.append(f"G1 X{_num(p[0])} Y{_num(p[1])} Z{_num(p[2] - stock.z1)} "
                         f"F{feed:g}")
    lines += [f"G0 Z{_num(safe_z)}", "M5", "G0 X0 Y0"]
    return "\n".join(lines) + "\n"


def estimate(paths, feed, plunge, rapid):
    """What the mill takes for the toolpaths: the millimetres and the seconds.

    A cut goes at `feed`, a plunge - a move that changes nothing but Z - at `plunge`, and
    the travel between two polylines at `rapid`, all in millimetres per minute, so the
    length of a move divided by its speed is the fraction of a minute it takes.

    {"cut_mm", "travel_mm", "seconds"}
    """
    cut = travel = seconds = 0.0
    previous = None
    for path in paths:
        pts = np.asarray(path, dtype=np.float64)
        if len(pts) < 2:
            continue
        if previous is not None:
            move = float(math.hypot(pts[0, 0] - previous[0], pts[0, 1] - previous[1]))
            travel += move
            seconds += move / float(rapid) * 60.0 if rapid > 0 else 0.0
        previous = pts[-1]
        step = np.diff(pts, axis=0)
        seg = np.sqrt((step ** 2).sum(axis=1))
        cut += float(seg.sum())
        speed = np.where(np.abs(step[:, 0]) + np.abs(step[:, 1]) < 1e-9, plunge, feed)
        seconds += 60.0 * float(np.sum(np.divide(seg, speed, out=np.zeros_like(seg),
                                                where=speed > 0)))
    return {"cut_mm": cut, "travel_mm": travel, "seconds": seconds}


# --------------------------------------------------------------------------
#  the indexed 4th axis
# --------------------------------------------------------------------------

def rotate_about_x(vertices, degrees):
    """The model turned about the X axis: the A axis of a 3+1 mill, through its middle.

    The axis runs along X at the height of the middle of the model, so a part that is
    milled on both sides stays in the same box between the two sides and the stock does
    not have to be re-measured.
    """
    v = np.asarray(vertices, dtype=np.float64)
    if len(v) == 0:
        return v.copy()
    cy = float(v[:, 1].min() + v[:, 1].max()) / 2.0
    cz = float(v[:, 2].min() + v[:, 2].max()) / 2.0
    cos, sin = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    y, z = v[:, 1] - cy, v[:, 2] - cz
    out = v.copy()
    out[:, 1] = cy + y * cos - z * sin
    out[:, 2] = cz + y * sin + z * cos
    return out


def indexed(vertices, triangles, angles, rough_tool=None, finish_tool=None, res=0.5,
            step_down=2.0, stepover=0.4, stock_to_leave=0.3, finish_stepover=None,
            finish_angle=0, margin=2.0, report=None, surfaces=None):
    """One side per A angle, each milled from the top: the first step towards multi-axis.

    The model is turned about the X axis to every angle in `angles` - 0 and 180 for a
    part that is milled on both sides - and roughed and finished from above there. The
    stock is the box around the model in **all** of its positions, so Z = 0 stays the
    same top for every side and the operator only zeroes once.

    `report(fraction)` may be given to follow the sides on a progress bar. A list given as
    `surfaces` is filled with the `Surface` of every polyline - the cutter and the side it was
    computed for - so `to_gcode` keeps the points that hold the moves above the model.

    (paths, angles, stock, kinds) with one A angle and one kind per polyline
    """
    v = np.asarray(vertices, dtype=np.float64)
    sides = [(float(a), rotate_about_x(v, a)) for a in angles]
    stock = stock_around(np.concatenate([s for _, s in sides]), margin) if sides else Stock()
    paths: list = []
    path_angles: list = []
    kinds: list = []
    for n, (a, rotated) in enumerate(sides):
        xs, ys, Z = height_map(rotated, triangles, stock.x0, stock.y0,
                               stock.x1, stock.y1, res)
        for kind, tool in (("rough", rough_tool), ("finish", finish_tool)):
            if tool is None:
                continue
            if kind == "rough":
                side = roughing(Z, xs, ys, res, stock, tool, step_down, stepover,
                                stock_to_leave)
            else:
                side = finishing(Z, xs, ys, res, tool, finish_angle, finish_stepover)
            paths += side
            path_angles += [a] * len(side)
            kinds += [kind] * len(side)
            if surfaces is not None:
                surfaces += [Surface(Z, res, float(xs[0]), float(ys[0]), tool)] * len(side)
        if report is not None:
            report((n + 1) / len(sides))
    return paths, path_angles, stock, kinds
