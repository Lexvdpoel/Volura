"""A height map - a greyscale picture or an ESRI ASCII grid - as stacked relief layers.

A hill or a real landscape becomes a stack of contour layers for the laser: the heights
are cut at evenly spaced levels, every level is the region above it as one or more closed
loops, and every level is cut from its own sheet. The outlines are the marching squares
that `photo_trace` walks over the mask of the heights, so a layer is the same kind of
outline as a tool on a sheet of paper: outer loops counter-clockwise, the holes within
them clockwise, in millimetres with the bottom left of the map at the origin.

Two registration holes near two opposite corners go on every layer that has room for
them - the base layer is the full rectangle, so they are there at least - and a skewer
or a dowel through them lines the layers up in order. The number of every layer is
engraved inside its region, small, at the place of the region farthest from its edge, so
the stack can be put back in order after the glue.

What goes wrong is a `ValueError` with a word the user can act on: a flat grid has
nothing to stack, a header that is not an ESRI ASCII grid says so, and a file that holds
another number of values than its header says names the count it missed.
"""
from __future__ import annotations

import numpy as np

from .i18n import tr
from .photo_trace import _contours, _depths, _inside, _orient, _simplify
from .vector2d import polygon_area

#: the number of layers a map may be cut at
MIN_LAYERS = 2
MAX_LAYERS = 40

#: the height of the engraved layer number in millimetres
NUMBER_HEIGHT = 5.0
#: the spot the number needs on the sheet, in millimetres
NUMBER_W, NUMBER_H = 8.0, 6.0
#: the step of the grid the place for the number is looked for on, in millimetres
NUMBER_STEP = 1.0

#: the keywords of the header of an ESRI ASCII grid, in lower case
ASC_KEYS = ("ncols", "nrows", "xllcorner", "xllcenter", "yllcorner", "yllcenter",
            "cellsize", "nodata_value")


# --------------------------------------------------------------------------
#  the height data
# --------------------------------------------------------------------------

def read_asc(text) -> tuple:
    """An ESRI ASCII grid as `(heights, cellsize)`, the heights in the array it lies in.

    The rows come north to south, so row 0 is the top of the map; `cellsize` is the size
    of one cell in the units of the grid. Cells the header marks `NODATA_value` are NaN,
    and a NaN is below every threshold of a layer. A header without `ncols`, `nrows` or
    `cellsize`, or a file that holds another number of values than the header says, is a
    `ValueError` that names what was expected.
    """
    lines = str(text).splitlines()
    header = {}
    at = 0
    while at < len(lines):
        parts = lines[at].split()
        if len(parts) == 2 and parts[0].lower() in ASC_KEYS:
            header[parts[0].lower()] = parts[1]
            at += 1
        else:
            break
    try:
        cols = int(header["ncols"])
        rows = int(header["nrows"])
        cellsize = float(header["cellsize"])
    except (KeyError, TypeError, ValueError):
        raise ValueError(tr("This is not an ESRI ASCII grid: its header needs ncols, nrows "
                            "and cellsize.")) from None
    if cols <= 0 or rows <= 0 or cellsize <= 0.0:
        raise ValueError(tr("The header of the height file needs whole rows and columns "
                            "and a cell size bigger than nothing."))
    try:
        nodata = float(header["nodata_value"]) if "nodata_value" in header else None
    except (TypeError, ValueError):
        raise ValueError(tr("The NODATA_value of the height file is not a number.")) from None
    values = []
    for line in lines[at:]:
        values.extend(line.split())
    if len(values) != cols * rows:
        raise ValueError(tr("The height file says {c} by {r} cells but holds {n}: the header "
                            "and the rows do not match.").format(c=cols, r=rows, n=len(values)))
    heights = np.array([float(v) for v in values], dtype=float).reshape(rows, cols)
    if nodata is not None:
        heights[heights == nodata] = np.nan
    return heights, float(cellsize)


def normalise(heights) -> np.ndarray:
    """The heights as 0..1 over their finite values; NaN stays NaN.

    A grid of one height - or one without a single finite value - has no steps to stack
    and is refused, because every layer would be the whole area or nothing at all.
    """
    values = np.atleast_2d(np.asarray(heights, dtype=float))
    if values.ndim != 2 or not values.size:
        raise ValueError(tr("The height data is empty: there is nothing to stack."))
    finite = values[np.isfinite(values)]
    if finite.size == 0 or float(finite.max()) <= float(finite.min()):
        raise ValueError(tr("The height data is flat: there is nothing to stack."))
    low, high = float(finite.min()), float(finite.max())
    return (values - low) / (high - low)


def levels(n_layers) -> list:
    """The thresholds of `n_layers` layers, evenly spaced over 0..1.

    Layer k (counting from 1) holds every cell with a height of at least k/n, so the
    first layer, the base of the stack, is the whole area and every layer above it is a
    smaller region within the one below. Between `MIN_LAYERS` and `MAX_LAYERS` layers.
    """
    n = int(n_layers)
    if n < MIN_LAYERS or n > MAX_LAYERS:
        raise ValueError(tr("A height map needs between {lo} and {hi} layers."
                            ).format(lo=MIN_LAYERS, hi=MAX_LAYERS))
    return [k / float(n) for k in range(n)]


# --------------------------------------------------------------------------
#  from the heights to closed outlines
# --------------------------------------------------------------------------

def layer_loops(h01, threshold, width_mm, smooth=1.0, min_area=4.0) -> list:
    """The region `h01 >= threshold` as closed loops in millimetres, `width_mm` wide.

    The grid is scaled so the map is `width_mm` wide and keeps its aspect ratio, with
    row 0 - the north of the grid - at the top, so Y up turns the rows over. The loops
    are straightened with `smooth` millimetres and the islands and holes under `min_area`
    mm² are dropped: a speck on a contour map is not a hill. NaN cells count as below
    every threshold, so a hole in the data is a hole in every layer.
    """
    values = np.atleast_2d(np.asarray(h01, dtype=float))
    rows, cols = values.shape
    cell = float(width_mm) / cols
    mask = np.where(np.isfinite(values), values >= float(threshold), False)
    loops = []
    for loop in _contours(mask):
        pts = np.asarray(loop, dtype=float)
        mm = np.column_stack([pts[:, 0] * cell, (rows - pts[:, 1]) * cell])
        if len(mm) < 3 or abs(polygon_area(mm)) < float(min_area):
            continue                            # a speck: not worth straightening
        mm = _simplify(mm, float(smooth))
        if len(mm) >= 3 and abs(polygon_area(mm)) >= float(min_area):
            loops.append(mm)
    return _orient(loops)


#: the most cells across a map is traced at; finer pictures are averaged down to it
MAX_CELLS = 400


def _coarse(values) -> np.ndarray:
    """The grid averaged down to at most `MAX_CELLS` columns and rows (NaN where all NaN).

    A photo of 1000 pixels across has cells far finer than a laser layer needs, and
    tracing every speck of its noise costs seconds; blocks of cells are averaged instead.
    """
    rows, cols = values.shape
    f = int(np.ceil(max(rows, cols) / float(MAX_CELLS)))
    if f <= 1:
        return values
    r, c = rows // f * f, cols // f * f
    blocks = values[:r, :c].reshape(r // f, f, c // f, f)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmean(blocks, axis=(1, 3))


def registration_holes(width_mm, height_mm, d=3.0, inset=6.0) -> list:
    """Two registration holes of diameter `d`, at the bottom left and the top right.

    They lie `inset` millimetres in from the two corners, so a skewer or a dowel through
    them lines the layers up in order; every layer gets them at the same place, but only
    where it has material there. The loops are round and, as holes run, clockwise.
    """
    radius = float(d) / 2.0
    holes = []
    for x, y in ((float(inset), float(inset)),
                 (float(width_mm) - float(inset), float(height_mm) - float(inset))):
        t = np.linspace(0.0, 2.0 * np.pi, 25)[:-1]
        loop = np.column_stack([x + radius * np.cos(t), y + radius * np.sin(t)])
        if polygon_area(loop) > 0.0:                    # a hole runs clockwise
            loop = loop[::-1]
        holes.append(np.ascontiguousarray(loop, dtype=float))
    return holes


def _hole_fits(hole, region) -> bool:
    """Whether a registration hole lies wholly in the material of a region.

    The hole goes where it can: its centre and its rim must all be in an outer loop of
    the region and in none of its holes, so a hole that would break the edge of a layer
    is left out of that layer.
    """
    n = len(hole)
    centre = hole.mean(axis=0)
    rim = [hole[int(round(f * n)) % n] for f in np.linspace(0.0, 1.0, 9)[:-1]]
    depth = _depths(region)
    outers = [loop for loop, d in zip(region, depth) if d % 2 == 0]
    holes = [loop for loop, d in zip(region, depth) if d % 2]
    for point in [centre] + rim:
        if not any(_inside(point, loop) for loop in outers):
            return False
        if any(_inside(point, loop) for loop in holes):
            return False
    return True


# --------------------------------------------------------------------------
#  the number inside a layer
# --------------------------------------------------------------------------

def number_loops(region, label, height=NUMBER_HEIGHT) -> list:
    """The loops of the number of a layer, engraved inside its region.

    The number stands at the place of the region farthest from its edge - found on a grid
    over the bounding box of the region, the point with the most room around it where the
    whole spot of the number lies in the material - and only when that spot fits: a small
    top layer gets no number rather than one that hangs over the edge. `height` is the
    height of the number in millimetres, 5 by default.
    """
    from . import fonts
    glyphs = fonts.text_loops(str(label), height=height)
    if not glyphs:
        return []
    pts = np.vstack(glyphs)
    low, high = pts.min(axis=0), pts.max(axis=0)
    if float(high[0] - low[0]) > NUMBER_W:
        return []
    at = _place(region)
    if at is None:
        return []
    shift = np.asarray(at) - 0.5 * (low + high)
    return [np.ascontiguousarray(loop + shift, dtype=float) for loop in glyphs]


def _inside_many(points, poly) -> np.ndarray:
    """Whether each of `points` (N x 2) is within the closed polygon `poly`, even-odd."""
    pts = np.asarray(points, dtype=float)
    a = np.asarray(poly, dtype=float)
    b = np.roll(a, -1, axis=0)
    x, y = pts[:, 0:1], pts[:, 1:2]
    crosses = (a[None, :, 1] > y) != (b[None, :, 1] > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        cut = a[None, :, 0] + (y - a[None, :, 1]) * (b[None, :, 0] - a[None, :, 0])             / (b[None, :, 1] - a[None, :, 1])
    return (np.count_nonzero(crosses & (x < cut), axis=1) % 2) == 1


def _in_material(points, outers, holes) -> np.ndarray:
    """For each point the index of the outer loop it lies in (outside every hole), else -1."""
    pts = np.asarray(points, dtype=float)
    owner = np.full(len(pts), -1, dtype=int)
    for j, loop in enumerate(outers):
        owner[(owner < 0) & _inside_many(pts, loop)] = j
    for loop in holes:
        owner[_inside_many(pts, loop)] = -1
    return owner


def _place(region) -> np.ndarray | None:
    """The point of a region with the most room around it that the spot of the number fits.

    The candidates are the points of a grid over the bounding box of the region; of those
    where the whole spot (8 x 6 mm) lies in the material of one island - in its outer
    loop, in none of the holes - the one with the greatest distance to the boundary of
    the region wins. None when the region is too narrow for the spot anywhere.
    """
    half = np.array([NUMBER_W, NUMBER_H]) / 2.0
    depth = _depths(region)
    outers = [np.asarray(loop, dtype=float) for loop, d in zip(region, depth) if d % 2 == 0]
    holes = [np.asarray(loop, dtype=float) for loop, d in zip(region, depth) if d % 2]
    if not outers:
        return None
    pts = np.vstack(region)
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    step = max(NUMBER_STEP, float(np.sqrt((x1 - x0) * (y1 - y0) / 4000.0)))
    xs = np.arange(x0, x1 + 1e-9, step)
    ys = np.arange(y0, y1 + 1e-9, step)
    grid = np.stack(np.meshgrid(xs, ys, indexing="ij"), axis=-1).reshape(-1, 2)
    owner = _in_material(grid, outers, holes)
    # a grid of probes over the spot, no more than 2 mm apart, so a narrow slot or gap
    # in the material cannot slip between them
    probes = [(dx, dy) for dx in np.linspace(-1.0, 1.0, 5) for dy in np.linspace(-1.0, 1.0, 4)]
    for dx, dy in probes:
        keep = owner >= 0
        probe = _in_material(grid[keep] + np.array([dx, dy]) * half, outers, holes)
        sub = owner[keep]
        sub[probe != sub] = -1
        owner[keep] = sub
    good = grid[owner >= 0]
    if not len(good):
        return None
    # the distance to the boundary, as the distance to its nearest point, in blocks
    edge = pts[::max(1, len(pts) // 4000)]
    reach = np.empty(len(good))
    for i in range(0, len(good), 1024):
        g = good[i:i + 1024]
        reach[i:i + 1024] = np.hypot(g[:, None, 0] - edge[None, :, 0],
                                     g[:, None, 1] - edge[None, :, 1]).min(axis=1)
    return good[int(np.argmax(reach))]


# --------------------------------------------------------------------------
#  the stack of layers
# --------------------------------------------------------------------------

def topo_map(h01, n_layers=8, width_mm=200.0, smooth=1.0, min_area=4.0,
             hole_d=3.0, numbers=True, gap=5.0) -> dict:
    """A height map as a stack of cut layers, laid out side by side on the worksheet.

    `h01` is the normalised height array, `n_layers` the number of levels (2..40),
    `width_mm` the width one layer is cut at - every layer has the same size and keeps
    the aspect ratio of the grid - and `gap` the millimetres between two layers, layer 1
    (the base, the full rectangle) leftmost. Every layer is `{"cut": …, "engrave": …}`:

    - "cut": the region of its level as closed loops, with the holes within it, plus the
      two registration holes where they lie in the material of that layer - the base
      layer is the full rectangle, so they are on it at least;
    - "engrave": the loops of the number of the layer, when `numbers` is on and the
      region has a spot the number fits in.

    "size" is the (width, height) of one layer in millimetres.
    """
    values = _coarse(normalise(h01))
    rows, cols = values.shape
    width_mm = float(width_mm)
    if width_mm <= 0.0:
        raise ValueError(tr("The height map needs a width bigger than nothing."))
    gap = float(gap)
    if gap < 0.0:
        raise ValueError(tr("The layers of a height map cannot stand closer together "
                            "than nothing apart."))
    height_mm = width_mm * rows / float(cols)
    frame = np.array([[0.0, 0.0], [width_mm, 0.0], [width_mm, height_mm], [0.0, height_mm]],
                     dtype=float)
    holes = registration_holes(width_mm, height_mm, hole_d) if float(hole_d) > 0.0 else []
    layers = []
    for k, threshold in enumerate(levels(n_layers)):
        region = [frame] if k == 0 else layer_loops(values, threshold, width_mm, smooth,
                                                    min_area)
        engrave = number_loops(region, k + 1) if numbers and region else []
        shift = np.array([k * (width_mm + gap), 0.0])
        cut = [np.ascontiguousarray(loop + shift, dtype=float) for loop in region]
        for hole in holes:
            if region and _hole_fits(hole, region):
                cut.append(np.ascontiguousarray(hole + shift, dtype=float))
        engrave = [np.ascontiguousarray(loop + shift, dtype=float) for loop in engrave]
        layers.append({"cut": cut, "engrave": engrave})
    return {"layers": layers, "size": (width_mm, height_mm)}