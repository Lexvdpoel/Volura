"""A 3D model as a stack of flat layers of one sheet thickness, for the laser.

A model that is too tall for the board you have - a figure, a house, a bracket - is cut
into layers of that board: every layer is one sheet, sliced at its own middle height, and
a slice is one or more closed loops - outer ones counter-clockwise, the holes within them
clockwise - in millimetres with the lowest left corner of the model at the origin, the
same kind of outline a contour layer of `topo_map` is. The layers are laid out on the
worksheet in rows, the bottom one first, so the whole stack is cut in one go and glues up
into the shape again.

Two alignment holes - a quarter and three quarters along the diagonal of the whole stack -
go on every layer that has material there, and the number of every layer is engraved at
the roomiest spot of it, both as `topo_map` does for a height map, so the stack can be put
back in order after the glue. `scale` makes the same model cut bigger or smaller: the
outlines are scaled with it and the sheets keep their real thickness.

What goes wrong is a `ValueError` with a word the user can act on: a sheet without a
thickness, a model that would need more layers than the stack may hold, a sheet too thick
for the model to cut, and a document without a solid to slice.
"""
from __future__ import annotations

import math

import manifold3d as mf
import numpy as np

from .i18n import tr
from .photo_trace import _orient
from .topo_map import _hole_fits, number_loops
from .vector2d import polygon_area
from .vector_export import _bbox, clean_loop

#: the most layers one model is cut into
MAX_LAYERS = 400
#: mm²: a loop of less is a sliver of a slice and not a layer
MIN_LOOP_AREA = 1e-6


# --------------------------------------------------------------------------
#  where the model is cut
# --------------------------------------------------------------------------

def slice_heights(z0, z1, sheet) -> list:
    """The heights at which a model is cut: the middle of every sheet, from the bottom up.

    `z0` and `z1` are the bottom and the top of the model in millimetres and `sheet` the
    thickness of one sheet; the heights are `z0 + sheet * (k + 0.5)`, so a model of 30 mm
    on a 3 mm sheet is cut at 1.5, 4.5 … 28.5. A sheet without a thickness, or a model
    that would need more than `MAX_LAYERS` layers, is a `ValueError` that says how many.
    """
    z0, z1, sheet = float(z0), float(z1), float(sheet)
    if sheet <= 0.0:
        raise ValueError(tr("The sheet needs a thickness bigger than nothing."))
    n = max(1, int(round((z1 - z0) / sheet)))
    if n > MAX_LAYERS:
        raise ValueError(tr("That makes {n} layers: choose a thicker sheet or a smaller "
                            "model.").format(n=n))
    return [z0 + sheet * (k + 0.5) for k in range(n)]


def _union(manifolds):
    """The manifolds as one solid, or None when there is nothing in them to slice."""
    ms = []
    for man in manifolds or []:
        if man is None:
            continue
        try:
            if man.is_empty():
                continue
        except Exception:                          # a broken solid must never crash
            continue
        ms.append(man)
    if not ms:
        return None
    return ms[0] if len(ms) == 1 else mf.Manifold.batch_boolean(ms, mf.OpType.Add)


def _slice_at(whole, z, factor, corner) -> list:
    """One slice of the model as oriented loops on the worksheet, [] when it has no material.

    The slice of the model at height `z` (in model millimetres) is cleaned, scaled by
    `factor` about the lowest left corner of the model and read by `photo_trace._orient`,
    so an outer loop runs counter-clockwise and a hole within it clockwise.
    """
    try:
        polys = whole.slice(float(z)).to_polygons()
    except Exception:                              # a broken solid must never crash
        return []
    loops = []
    for poly in polys:
        q = clean_loop(poly)
        if len(q) >= 3 and abs(polygon_area(q)) >= MIN_LOOP_AREA:
            loops.append(np.ascontiguousarray((q - corner) * factor, dtype=float))
    return _orient(loops) if loops else []


def layers_of(manifolds, sheet, scale=1.0) -> list:
    """The manifolds as one list of closed loops per sheet, in millimetres.

    The heights come from `slice_heights` over the model as `scale` makes it, so the
    sheets keep their real thickness when the model is cut bigger or smaller; every height
    gives the slice of the union of the manifolds, scaled about the lowest left corner of
    the model. A layer without material stays an empty list, so the numbering of the stack
    does not shift.
    """
    whole = _union(manifolds)
    if whole is None:
        raise ValueError(tr("There is no 3D model to slice."))
    factor = float(scale)
    if factor <= 0.0:
        raise ValueError(tr("The scale must be bigger than nothing."))
    box = whole.bounding_box()
    heights = slice_heights(float(box[2]) * factor, float(box[5]) * factor, sheet)
    corner = np.array([float(box[0]), float(box[1])], dtype=float)
    return [_slice_at(whole, z / factor, factor, corner) for z in heights]


# --------------------------------------------------------------------------
#  the stack on the worksheet
# --------------------------------------------------------------------------

def _circle(x, y, d, steps=25) -> np.ndarray:
    """A round loop of diameter `d` about (x, y), clockwise, as a hole runs."""
    radius = float(d) / 2.0
    t = np.linspace(0.0, 2.0 * np.pi, int(steps))[:-1]
    loop = np.column_stack([x + radius * np.cos(t), y + radius * np.sin(t)])
    if polygon_area(loop) > 0.0:
        loop = loop[::-1]
    return np.ascontiguousarray(loop, dtype=float)


def alignment_holes(box, d) -> list:
    """The two alignment holes of a stack, or none when there is no hole diameter.

    They lie a quarter and three quarters along the diagonal of the bounding box `box` of
    all the layers, so a skewer or a dowel through them lines the stack up; every layer
    that has material there is bored at the same place and the rest is left alone.
    """
    if box is None or float(d) <= 0.0:
        return []
    x0, y0, x1, y1 = box
    w, h = float(x1) - float(x0), float(y1) - float(y0)
    return [_circle(x0 + t * w, y0 + t * h, d) for t in (0.25, 0.75)]


def _grid(boxes, cols, gap) -> tuple:
    """Where the layers stand on the worksheet, and the size of the whole layout.

    `boxes` are the (xmin, ymin, xmax, ymax) of the layers in the order they are glued,
    None for a layer without material, which stands nowhere: `cols` layers in a row, the
    bottom layer leftmost in the bottom row, `gap` millimetres between two layers and
    between two rows. The result is the shift of every layer - None for one that has no
    box - and the (width, height) of the layout.
    """
    cols = max(1, int(cols))
    where = [None] * len(boxes)
    live = [i for i, box in enumerate(boxes) if box is not None]
    width = 0.0
    y = 0.0
    for start in range(0, len(live), cols):
        row = live[start:start + cols]
        row_h = max(float(boxes[i][3]) - float(boxes[i][1]) for i in row)
        x = 0.0
        for i in row:
            x0, y0, x1, y1 = boxes[i]
            where[i] = np.array([x - float(x0), y - float(y0)], dtype=float)
            x += float(x1) - float(x0) + gap
        width = max(width, x - gap)
        y += row_h + gap
    height = max(0.0, y - gap) if live else 0.0
    return where, (width, height)


def stack(manifolds, sheet=3.0, scale=1.0, numbers=True, hole_d=0.0, gap=5.0,
          per_row=0) -> dict:
    """A 3D model as a stack of cut layers, laid out on the worksheet in rows.

    `sheet` is the thickness of one sheet in millimetres, `scale` the share of the model
    the layers are cut at (1.0 as it is), `gap` the millimetres between two layers on the
    worksheet and `per_row` the layers of one row (0 a square-ish grid). Every layer is
    `{"cut": …, "engrave": …}`, as `topo_map.topo_map` gives them: the region of its slice
    with the alignment holes that fit in it, and the loops of its number, engraved inside
    it. A layer without material keeps its place in the list, with nothing in it, so the
    numbers stay the ones of the layers they belong to.

    "size" is the (width, height) of the whole layout, "count" the number of layers that
    have material, "height" the height of the glued stack and "model" the loops of every
    layer where the model has them, before the layout, for a preview that lays them over
    each other. A sheet too thick for the model - one slice that misses it - is a
    `ValueError` rather than a stack of nothing.
    """
    sheet = float(sheet)
    gap = float(gap)
    if gap < 0.0:
        raise ValueError(tr("The layers cannot stand closer together than nothing apart."))
    layers = layers_of(manifolds, sheet, scale)
    whole = _bbox([loop for layer in layers for loop in layer])
    holes = alignment_holes(whole, hole_d)
    made = []
    for k, loops in enumerate(layers):
        cut = list(loops)
        for hole in holes:
            if cut and _hole_fits(hole, cut):
                cut.append(hole)
        made.append({"cut": cut,
                     "engrave": number_loops(cut, k + 1) if numbers and cut else []})
    if not any(layer["cut"] for layer in made):
        raise ValueError(tr("The sheet is too thick for this model: choose a thinner one."))
    boxes = [_bbox(layer["cut"]) for layer in made]
    model = [{"cut": list(layer["cut"]), "engrave": list(layer["engrave"])} for layer in made]
    cols = int(per_row) if int(per_row) > 0 else max(1, int(math.ceil(math.sqrt(len(made)))))
    where, size = _grid(boxes, cols, gap)
    for layer, shift in zip(made, where):
        if shift is None:
            continue
        layer["cut"] = [np.ascontiguousarray(loop + shift, dtype=float) for loop in layer["cut"]]
        layer["engrave"] = [np.ascontiguousarray(loop + shift, dtype=float)
                            for loop in layer["engrave"]]
    return {"layers": made, "size": size, "count": sum(1 for b in boxes if b is not None),
            "height": len(layers) * sheet, "model": model}