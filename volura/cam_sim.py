"""Stock removal simulation: what is left of the stock after the toolpaths of a CAM job.

No Qt in this file. The model is a **height field**: the stock is a grid of heights over
its footprint, starting flat at the top of the stock, and every move of every computed
operation of the job stamps the cutter into it - a cell under the cutter goes to the
minimum of what stands there and the bottom of the cutter at that cell. The stamp shapes
are the ones of `volura/toolpath3d.py` (`tool_offsets`): a flat end mill is a disc at its
tip Z, a ball nose a hemisphere, so the simulation and the toolpaths cannot disagree
about what a cutter is.

From the height field three questions are asked, all of them against the height map of
the model (`toolpath3d.height_map`):

- `remaining` says what material still stands above the model - the rest the finishing
  pass or rest machining has to take;
- `gouges` says where the cutter went into the part, which a correct job never does;
- `holder_crashes` walks the moves again and asks whether the holder - a cylinder above
  the cutter tip - ever meets stock or model that still stands at that moment.

`stock_mesh` builds the stock that stands after the job as one closed solid to draw, and
`summary` puts the answers of all of them in one dict for the CAM workspace to show.

Z = 0 stays the top of the stock, as everywhere in this program (see `toolpath3d.py`);
the heights in and out of here are absolute, like the Z of the toolpaths.
"""
from __future__ import annotations

import math

import numpy as np

from . import toolpath3d

#: how many crashes `holder_crashes` names; the count of all of them comes with them
_MAX_REPORTED = 10


# --------------------------------------------------------------------------
#  the stock as a height field
# --------------------------------------------------------------------------

def _stock_of_job(job):
    """The stock the operations cut: the one of the first enabled operation that is computed.

    Every operation of a job is computed over the same block, so the first result that
    carries a stock is the stock of the job; a job without a computed operation has none.
    """
    for op in job.operations:
        if not op.enabled or not op.result:
            continue
        stock = op.result.get("stock")
        if stock is not None:
            return stock
    return None


def _footprint(res, cutter):
    """The shape of the stamp of a cutter: the radius in cells `n`, the radius in
    millimetres, whether it is a ball, and the cell offsets in millimetres.

    The shape is the one of `toolpath3d.tool_offsets`: a flat end mill is a disc at the
    tip Z, a ball nose a hemisphere whose bottom stands `R - sqrt(R^2 - d^2)` above the
    tip at the distance d from the axis. The stamp evaluates that profile at the true
    distance of every cell centre from the sample; on the grid the toolpaths stand on
    that is exactly the offset of `tool_offsets`, so the simulation and the toolpaths
    agree about what a cutter is.
    """
    offsets = toolpath3d.tool_offsets(res, cutter)
    n = max(max(abs(di) for di, _, _ in offsets), max(abs(dj) for _, dj, _ in offsets))
    return (n, cutter.radius, cutter.kind == "ball",
            np.arange(-n, n + 1, dtype=np.float64) * res)


def _stamp(z, res, x0, y0, shape, x, y, tip):
    """One cutter position stamped into the stock heights; the cubic millimetres it took.

    Every cell under the footprint goes to the minimum of what stands there and the
    bottom of the cutter at that cell - the tip Z plus the profile of the tool at the
    distance of the cell centre from the axis - and the cells that go down report what
    they gave.
    """
    n, radius, ball, offs = shape
    i = int(round((x - x0) / res))
    j = int(round((y - y0) / res))
    j0, j1 = max(j - n, 0), min(j + n, z.shape[0] - 1)
    i0, i1 = max(i - n, 0), min(i + n, z.shape[1] - 1)
    if j1 < j0 or i1 < i0:
        return 0.0
    dx = offs[i0 - i + n:i1 - i + n + 1] - (x - (x0 + i * res))
    dy = offs[j0 - j + n:j1 - j + n + 1] - (y - (y0 + j * res))
    d2 = dx[None, :] ** 2 + dy[:, None] ** 2
    near = d2 <= (radius + 1e-9) ** 2
    if not near.any():
        return 0.0
    if ball:
        bottom = tip + radius - np.sqrt(np.maximum(radius * radius - d2, 0.0))
    else:
        bottom = np.full(d2.shape, tip)
    bottom = np.where(near, bottom, np.inf)
    region = z[j0:j1 + 1, i0:i1 + 1]
    new = np.minimum(region, bottom)
    removed = float(np.sum(region - new))
    region[:] = new
    return removed


def _walk(job, res):
    """The moves of every enabled operation that is computed, in the order of the job:
    (operation, move index, cutter, x, y, tip Z) per sample point.

    A move is a segment between two points of a polyline and the machine cuts it as a
    straight line, so every segment is swept in steps of at most res/2 millimetres - also
    when it stays inside one cell - with the tip interpolated linearly along the way. A
    straight move between two points of the tool surface can pass below the surface where
    it rises steeply (the convex edge of a box), and that is a real cut into the part:
    the simulator shows it, which is why `toolpath3d` lifts its paths back above the
    surface between the points too. The move index counts the segments of an operation
    from 0, so a caller can say which move of which pass did what.
    """
    step = max(res / 2.0, 1e-9)
    for op in job.operations:
        if not op.enabled or not op.result:
            continue
        tool = op.result.get("tool")
        if tool is None:
            tool = job.tool(op.tool_id)
        if tool is None:
            continue
        cutter = toolpath3d.Tool(tool.kind, tool.diameter)
        move = 0
        for path in op.result.get("paths") or []:
            pts = np.asarray(path, dtype=np.float64)
            if len(pts) < 2:
                continue
            for k in range(len(pts) - 1):
                p0 = pts[k]
                delta = pts[k + 1] - p0
                length = float(np.sqrt(delta @ delta))
                steps = max(int(math.ceil(length / step)), 1)
                for t in np.linspace(0.0, 1.0, steps + 1):
                    point = p0 + t * delta
                    yield op, move, cutter, float(point[0]), float(point[1]), float(point[2])
                move += 1


def simulate(job, res=0.5) -> dict:
    """What is left of the stock after the toolpaths of the job: the heights that remain.

    The stock starts flat at its top Z everywhere on a grid of `res` millimetre cells over
    its footprint, and every move of every enabled, computed operation stamps its cutter
    into it, in the order of the job.

    {"xs", "ys", "z", "removed_mm3", "operations", "stock"} with `z` the remaining stock
    heights shaped (len(ys), len(xs)), `removed_mm3` the cubic millimetres the whole job
    took, `operations` that volume per operation id and `stock` the block the job cuts,
    for `stock_mesh` to build a solid of. A job without a computed operation comes back
    as an empty field that nothing was removed from and without a stock.
    """
    stock = _stock_of_job(job)
    sim = {"xs": np.empty(0), "ys": np.empty(0), "z": np.empty((0, 0)),
           "removed_mm3": 0.0, "operations": {}, "stock": None}
    if stock is None:
        return sim
    nx = int((stock.x1 - stock.x0) / res) + 1
    ny = int((stock.y1 - stock.y0) / res) + 1
    xs = stock.x0 + np.arange(nx, dtype=np.float64) * res
    ys = stock.y0 + np.arange(ny, dtype=np.float64) * res
    z = np.full((ny, nx), float(stock.z1), dtype=np.float64)
    shapes: dict = {}
    per_op: dict = {}
    removed = 0.0
    for op, _move, cutter, x, y, tip in _walk(job, res):
        shape = shapes.get(op.id)
        if shape is None:
            shape = shapes[op.id] = _footprint(res, cutter)
        took = _stamp(z, res, stock.x0, stock.y0, shape, x, y, tip)
        if took:
            removed += took
            per_op[op.id] = per_op.get(op.id, 0.0) + took
    sim.update(xs=xs, ys=ys, z=z, removed_mm3=removed * res * res,
               operations={op_id: took * res * res for op_id, took in per_op.items()},
               stock=stock)
    return sim


# --------------------------------------------------------------------------
#  the model under the stock
# --------------------------------------------------------------------------

def _model_grid(sim, model_heights):
    """The model heights on the grid of the simulation, as a (ny, nx) array.

    `model_heights` is what `toolpath3d.height_map` returns - (xs, ys, Z) - or the bare Z
    array of a map that was made on the same grid as the simulation; a map on another grid
    is taken nearest neighbour, cell by cell.
    """
    if not isinstance(model_heights, tuple):
        return np.asarray(model_heights, dtype=np.float64)
    mxs, mys, mz = model_heights
    zs = np.asarray(mz, dtype=np.float64)
    xs = np.asarray(sim["xs"], dtype=np.float64)
    ys = np.asarray(sim["ys"], dtype=np.float64)
    mxs = np.asarray(mxs, dtype=np.float64)
    mys = np.asarray(mys, dtype=np.float64)
    if zs.size == 0:
        return np.zeros((len(ys), len(xs)), dtype=np.float64)
    if len(xs) == 0 or len(ys) == 0:
        return np.zeros((len(ys), len(xs)), dtype=np.float64)
    if (len(xs) == len(mxs) and len(ys) == len(mys)
            and np.array_equal(xs, mxs) and np.array_equal(ys, mys)):
        return zs
    ix = np.clip(np.round((xs[None, :] - mxs[0]) / (mxs[1] - mxs[0])), 0, len(mxs) - 1) \
        if len(mxs) > 1 else np.zeros(len(xs), dtype=int)
    jy = np.clip(np.round((ys[:, None] - mys[0]) / (mys[1] - mys[0])), 0, len(mys) - 1) \
        if len(mys) > 1 else np.zeros(len(ys), dtype=int)
    return zs[np.ix_(jy.astype(int).ravel(), ix.astype(int).ravel())].reshape(len(ys), len(xs))


def remaining(sim, model_heights):
    """The material that still stands above the model: (heights, maximum, mean).

    The heights are the stock minus the model, clipped at 0, on the grid of the
    simulation - the rest a finishing pass or rest machining has to take; the maximum is
    the worst of it and the mean its average over the cells where it stands.
    """
    model = _model_grid(sim, model_heights)
    left = np.maximum(np.asarray(sim["z"], dtype=np.float64) - model, 0.0)
    if left.size == 0:
        return left, 0.0, 0.0
    peak = float(left.max())
    standing = left[left > 0.0]
    mean = float(standing.mean()) if standing.size else 0.0
    return left, peak, mean


def gouges(sim, model_heights, tol=0.05):
    """Where the cutter went into the part: (count, worst depth in millimetres).

    A cell is a gouge when the stock stands more than `tol` below the model surface
    there; the worst depth is the deepest of them. A correct job gives none.
    """
    model = _model_grid(sim, model_heights)
    below = model - np.asarray(sim["z"], dtype=np.float64)
    deep = below[below > tol]
    if deep.size == 0:
        return 0, 0.0
    return int(deep.size), float(deep.max())


# --------------------------------------------------------------------------
#  the holder against the stock
# --------------------------------------------------------------------------

def holder_crashes(job, model_heights, holder_d, stickout, res=0.5, max_report=_MAX_REPORTED):
    """Where the holder meets what still stands: (crashes, total count).

    The holder is a cylinder of `holder_d` millimetres that starts `stickout` millimetres
    above the cutter tip and runs up from there. Every move of every enabled, computed
    operation is walked again over the stock as it stands at that moment of the
    simulation; a move crashes where that cylinder reaches stock or model above its own
    bottom. The crashes name up to `max_report` of them - (operation id, move index,
    (x, y, z), depth) - and `total` says how many there are in all. The stock is walked
    on a grid of `res` millimetre cells, as in `simulate`.
    """
    stock = _stock_of_job(job)
    if stock is None:
        return [], 0
    nx = int((stock.x1 - stock.x0) / res) + 1
    ny = int((stock.y1 - stock.y0) / res) + 1
    xs = stock.x0 + np.arange(nx, dtype=np.float64) * res
    ys = stock.y0 + np.arange(ny, dtype=np.float64) * res
    z = np.full((ny, nx), float(stock.z1), dtype=np.float64)
    model = _model_grid({"xs": xs, "ys": ys, "z": z}, model_heights)
    shapes: dict = {}
    half = max(float(holder_d) / 2.0, 0.0)
    nh = int(math.ceil(half / res))
    hx = np.arange(-nh, nh + 1) * res
    in_holder = (hx[None, :] ** 2 + hx[:, None] ** 2) <= half * half + 1e-9
    holder = np.where(in_holder, 0.0, np.inf)
    crashes: list = []
    total = 0
    for op, move, cutter, x, y, tip in _walk(job, res):
        shape = shapes.get(op.id)
        if shape is None:
            shape = shapes[op.id] = _footprint(res, cutter)
        _stamp(z, res, stock.x0, stock.y0, shape, x, y, tip)
        i = int(round((x - stock.x0) / res))
        j = int(round((y - stock.y0) / res))
        j0, j1 = max(j - nh, 0), min(j + nh, ny - 1)
        i0, i1 = max(i - nh, 0), min(i + nh, nx - 1)
        if j1 < j0 or i1 < i0:
            continue
        stand = np.maximum(z[j0:j1 + 1, i0:i1 + 1], model[j0:j1 + 1, i0:i1 + 1])
        hold = stand - holder[j0 - j + nh:j1 - j + nh + 1, i0 - i + nh:i1 - i + nh + 1]
        depth = float(np.max(hold)) - (tip + float(stickout))
        if depth > 1e-9:
            total += 1
            if len(crashes) < max_report:
                crashes.append((op.id, move, (x, y, tip), depth))
    return crashes, total


# --------------------------------------------------------------------------
#  the stock as a solid
# --------------------------------------------------------------------------

#: at most this many cells per side that the solid of `stock_mesh` carries; a wider field
#: is downsampled by the minimum per block of cells, so a thin cut stays a thin cut
_MAX_CELLS = 200


def _blocks(n, limit):
    """The index groups that bring `n` points of a grid down to at most `limit + 1`, the
    first and the last point kept as points of their own, so the solid reaches the same
    bounds as the field it comes from. A field that already fits keeps every point."""
    if n <= limit + 1:
        return [np.arange(k, k + 1) for k in range(n)]
    inner = limit - 1
    step = int(math.ceil((n - 2) / float(inner)))
    middle = [np.arange(a, min(a + step, n - 1)) for a in range(1, n - 1, step)]
    return [np.arange(1)] + middle + [np.arange(n - 1, n)]


def stock_mesh(sim):
    """The simulated stock as one closed solid: (vertices, triangles).

    The top surface is the height field of `simulate` over its grid - the heights clipped
    at the bottom of the stock, where a cut went through what there was - the four side
    walls pull that surface straight down to the bottom of the stock and the bottom closes
    it, so the solid is the material that stands after the job and a viewer can draw it
    over the model. A field wider than `_MAX_CELLS` cells per side is downsampled by the
    minimum per block of cells, so a thin cut stays visible in the solid instead of being
    averaged away; the bounds of the solid are the bounds of the stock. A simulation
    without a stock gives empty arrays back.
    """
    z = np.asarray(sim["z"], dtype=np.float64)
    stock = sim.get("stock")
    if z.size == 0 or stock is None or len(sim["xs"]) < 2 or len(sim["ys"]) < 2:
        return np.empty((0, 3)), np.empty((0, 3), dtype=np.int64)
    xs = np.asarray(sim["xs"], dtype=np.float64)
    ys = np.asarray(sim["ys"], dtype=np.float64)
    zb = float(stock.z0)
    xb = _blocks(len(xs), _MAX_CELLS)
    yb = _blocks(len(ys), _MAX_CELLS)
    zs = np.empty((len(yb), len(xb)))
    for a, jb in enumerate(yb):
        for b, ib in enumerate(xb):
            zs[a, b] = z[np.ix_(jb, ib)].min()
    zs = np.maximum(zs, zb)
    gx = np.array([xs[ib[0]] for ib in xb])
    gy = np.array([ys[jb[0]] for jb in yb])
    gx[-1], gy[-1] = float(stock.x1), float(stock.y1)
    ny, nx = zs.shape
    verts = np.empty((ny * nx + 4, 3))
    verts[:ny * nx, 0] = np.tile(gx, ny)
    verts[:ny * nx, 1] = np.repeat(gy, nx)
    verts[:ny * nx, 2] = zs.ravel()
    x0, y0 = float(stock.x0), float(stock.y0)
    verts[ny * nx:] = ((x0, y0, zb), (float(stock.x1), y0, zb),
                       (float(stock.x1), float(stock.y1), zb), (x0, float(stock.y1), zb))
    tris = []
    for j in range(ny - 1):                                   # the top surface
        for i in range(nx - 1):
            v = j * nx + i
            tris += [(v, v + 1, v + nx + 1), (v, v + nx + 1, v + nx)]
    b00, b10, b11, b01 = ny * nx, ny * nx + 1, ny * nx + 2, ny * nx + 3
    tris += [(b00, b11, b10), (b00, b01, b11)]                # the bottom, seen from below
    for i in range(nx - 1):                                   # the wall at y = y0
        tris.append((b10, i + 1, i))
    tris.append((b00, b10, 0))
    for j in range(ny - 1):                                   # the wall at x = x1
        e0, e1 = j * nx + nx - 1, (j + 1) * nx + nx - 1
        tris.append((b10, e1, e0))
    tris.append((b10, b11, (ny - 1) * nx + nx - 1))
    for i in range(nx - 1):                                   # the wall at y = y1
        tris.append((b01, (ny - 1) * nx + i, (ny - 1) * nx + i + 1))
    tris.append((b01, (ny - 1) * nx + nx - 1, b11))
    for j in range(ny - 1):                                   # the wall at x = x0
        tris.append((b00, j * nx, (j + 1) * nx))
    tris.append((b00, (ny - 1) * nx, b01))
    return verts, np.array(tris, dtype=np.int64)


# --------------------------------------------------------------------------
#  the summary of a simulation
# --------------------------------------------------------------------------

def _cell(sim):
    """The size of one cell of the simulation grid in millimetres, 0.0 when there is none."""
    xs = np.asarray(sim["xs"], dtype=np.float64)
    return float(xs[1] - xs[0]) if len(xs) > 1 else 0.0


def _holder(job):
    """The holder of the first cutter of the job that carries one: (diameter, stickout),
    both 0.0 when no cutter knows a holder, and the crash check is skipped then."""
    for op in job.operations:
        tool = (op.result or {}).get("tool")
        if tool is None:
            tool = job.tool(op.tool_id)
        if tool is None:
            continue
        holder_d = float(getattr(tool, "holder_d", 0.0) or 0.0)
        stickout = float(getattr(tool, "stickout", 0.0) or 0.0)
        if holder_d > 0.0 and stickout > 0.0:
            return holder_d, stickout
    return 0.0, 0.0


def summary(sim, model_heights, job) -> dict:
    """What the simulation says about the job in one dict, for the window to show.

    `removed_mm3` the cubic millimetres the job took, `left_mm3` and `left_peak_mm` the
    stock that still stands above the model in cubic millimetres and at its thickest
    point, `gouges` and `gouge_depth_mm` how many cells the cutter cut into the part and
    how deep the worst of them is, and `holder_crashes` how often the holder met what
    still stands - the last only when the cutters of the job carry a holder diameter and
    a stickout, and 0 when they do not. A `model_heights` of None stands for no model at
    all, a flat one.
    """
    if model_heights is None:
        model_heights = np.zeros(np.shape(sim["z"]))
    res = _cell(sim)
    left, peak, _mean = remaining(sim, model_heights)
    count, worst = gouges(sim, model_heights)
    holder_d, stickout = _holder(job)
    crashes = 0
    if holder_d > 0.0 and stickout > 0.0:
        crashes = holder_crashes(job, model_heights, holder_d, stickout, res=res)[1]
    return {"removed_mm3": float(sim.get("removed_mm3", 0.0)),
            "left_mm3": float(left.sum()) * res * res,
            "left_peak_mm": float(peak),
            "gouges": int(count),
            "gouge_depth_mm": float(worst),
            "holder_crashes": int(crashes)}