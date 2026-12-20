"""Interlocking slice models - sliceforms - from the solids of the 3D model.

A sliceform is the classic egg-crate that stands on its own without glue: the solid is
cut into two sets of flat slices, one set along X and one along Y, and where a slice of
one set crosses a slice of the other the two share a slot - the X-slices slotted from
the top down to the middle of what they share, the Y-slices from the bottom up - so
the sheets slide into each other at right angles and the shape stands up.

The slices are cut from sheet of a chosen thickness, every slice a set of closed loops -
outer loops counter-clockwise, the holes within them clockwise - in millimetres, the X
slices in the (y, z) plane and the Y slices in the (x, z) plane. Where an X-slice and a
Y-slice do not meet there is no slot; where they share more than one stretch of height
the longest one takes the slot. The number of every slice, X1 up and Y1 up, is engraved
at the place of the slice farthest from its edge, so the set can be put back in order.

The slices are laid out on the worksheet in rows of at most eight, the X-slices first
and the Y-slices in the rows below, `gap` millimetres apart, with the bottom left of the
whole layout at the origin. What goes wrong is a `ValueError` with a word the user can
act on: too few or too many slices, a sheet thickness of nothing, no 3D model, or a
model whose slices never cross.
"""
from __future__ import annotations

import manifold3d as mf
import numpy as np

from .i18n import tr
from .topo_map import number_loops, _inside_many

#: the fewest and the most slices along one axis
MIN_SLICES = 2
MAX_SLICES = 30

#: the most slices in one row on the worksheet
ROW = 8

#: the height of the slice number in millimetres: a label like "X12" must stay within
#: the 8 x 6 mm spot `number_loops` looks for, so it is a little smaller than there
NUMBER_HEIGHT = 4.0


# --------------------------------------------------------------------------
#  the slice positions and the cross-sections
# --------------------------------------------------------------------------

def positions(lo, hi, count) -> list:
    """`count` slice positions evenly spaced strictly inside (lo, hi)."""
    lo, hi = float(lo), float(hi)
    count = int(count)
    if count < 1 or hi <= lo:
        return []
    return [lo + (hi - lo) * (k + 1) / float(count + 1) for k in range(count)]


def _union(manifolds):
    """The union of `manifolds` as one Manifold, or None when there is nothing."""
    items = [m for m in (manifolds or []) if m is not None]
    if not items:
        return None
    return items[0] if len(items) == 1 else mf.Manifold.batch_boolean(items, mf.OpType.Add)


def sections(manifolds, axis, positions) -> list:
    """The cross-sections of the union of `manifolds` along `axis`, one loop list each.

    For axis "x" the cross-section at x = p is the outline of the solid in the Y-Z
    plane, as loops in the coordinates (y, z); for "y" at y = p in (x, z). Outer loops
    run counter-clockwise and the holes within them clockwise; a position where the
    solid has no material keeps an empty list.
    """
    axis = str(axis).lower()
    if axis not in ("x", "y"):
        raise ValueError(tr("Slices can only run along X or along Y."))
    whole = _union(manifolds)
    if whole is None or whole.is_empty():
        return [[] for _ in positions]
    if axis == "x":
        whole = whole.rotate([0.0, -90.0, 0.0])       # X becomes Z; the slice lies in (-z, y)
    else:
        whole = whole.rotate([90.0, 0.0, 0.0])        # Y becomes Z; the slice lies in (x, -z)
    out = []
    for p in positions:
        cs = whole.slice(float(p))
        loops = []
        if not cs.is_empty():
            for q in cs.to_polygons():
                a = np.asarray(q, dtype=float)
                if axis == "x":
                    loops.append(np.column_stack([a[:, 1], -a[:, 0]]))
                else:
                    # (x, -z) turns the winding over; walking it back puts CCW out again
                    loops.append(np.column_stack([a[:, 0], -a[:, 1]])[::-1])
        out.append([np.ascontiguousarray(q, dtype=float) for q in loops if len(q) >= 3])
    return out


# --------------------------------------------------------------------------
#  where the two sets cross, and the slots
# --------------------------------------------------------------------------

def _parity(points, loops) -> np.ndarray:
    """Whether each of `points` (N x 2) is in the material of the region, even-odd."""
    inside = np.zeros(len(points), dtype=bool)
    for loop in loops:
        inside ^= _inside_many(points, loop)
    return inside


def _spans(loops, value) -> list:
    """The spans along the second axis where the line at `value` of the first is material.

    The crossings of the line with every edge of the region cut it into stretches; of
    those the ones whose middle is in the material - in an outer loop, in none of the
    holes - are the spans, merged where two touch.
    """
    ts = []
    for loop in loops:
        a = np.asarray(loop, dtype=float)
        b = np.roll(a, -1, axis=0)
        q0, q1 = a[:, 0], b[:, 0]
        t0, t1 = a[:, 1], b[:, 1]
        # half-open, so a vertex on the line is counted once and never twice
        m = (q0 <= value) != (q1 <= value)
        if m.any():
            cut = t0[m] + (value - q0[m]) * (t1[m] - t0[m]) / (q1[m] - q0[m])
            ts.extend(cut.tolist())
    ts.sort()
    keep = []
    for t in ts:
        if not keep or t - keep[-1] > 1e-9:
            keep.append(t)
    spans = []
    for lo, hi in zip(keep[:-1], keep[1:]):
        if not _parity(np.array([[value, 0.5 * (lo + hi)]]), loops)[0]:
            continue
        if spans and abs(spans[-1][1] - lo) < 1e-9:
            spans[-1][1] = hi
        else:
            spans.append([lo, hi])
    return [(float(a), float(b)) for a, b in spans]


#: mm, the shortest stretch two slices must share to get a slot: less than that is a graze
#: at the edge of the model, where a slot would only leave a thin hook of sheet
MIN_SHARED = 6.0


def _crossings(x_sections, y_sections, x_pos, y_pos) -> list:
    """The crossings of the two sets: `(i, j, z0, z1)` per pair of slices that meet.

    An X-slice at x = `x_pos[i]` and a Y-slice at y = `y_pos[j]` cross where they share
    material on the vertical line through (x_pos[i], y_pos[j]); of the stretches they
    share the longest one is the crossing, so a pair that meets in several places takes
    one slot and a pair that does not meet at all is no crossing.
    """
    out = []
    for i, region in enumerate(x_sections):
        if not region:
            continue
        for j, other in enumerate(y_sections):
            if not other:
                continue
            xs = _spans(region, float(y_pos[j]))
            if not xs:
                continue
            ys = _spans(other, float(x_pos[i]))
            if not ys:
                continue
            shared = [(max(a0, b0), min(a1, b1)) for a0, a1 in xs for b0, b1 in ys
                      if min(a1, b1) > max(a0, b0)]
            if not shared:
                continue
            z0, z1 = max(shared, key=lambda s: s[1] - s[0])
            if z1 - z0 < MIN_SHARED:
                continue                  # a graze at the edge: a slot there leaves a thin hook
            out.append((i, j, z0, z1))
    return out


def _cut_slot(region, value, width, z_mid, above) -> list:
    """A slice with a slot of `width` cut along the line at `value` of its first axis.

    The slot runs from `z_mid` to above the top of the slice when `above`, else from
    below its bottom up to `z_mid`, so the two sets of slices slide past each other;
    the cut is a manifold3d CrossSection difference, and a slice the slot would take
    whole comes back empty.
    """
    pts = np.vstack(region)
    lo, hi = float(pts[:, 1].min()), float(pts[:, 1].max())
    q0, q1 = value - 0.5 * width, value + 0.5 * width
    z0, z1 = (z_mid, hi + 1.0) if above else (lo - 1.0, z_mid)
    rect = np.array([[q0, z0], [q1, z0], [q1, z1], [q0, z1]], dtype=float)
    piece = mf.CrossSection(region, mf.FillRule.NonZero)
    slot = mf.CrossSection([rect], mf.FillRule.NonZero)
    out = mf.CrossSection.batch_boolean([piece, slot], mf.OpType.Subtract)
    if out.is_empty():
        return []
    return [np.ascontiguousarray(q, dtype=float) for q in out.to_polygons()]


def slotted(x_sections, y_sections, x_pos, y_pos, t, clearance=0.1) -> tuple:
    """The two sets of slices with the slots cut where they cross.

    Where an X-slice at x = a crosses a Y-slice at y = b they share a vertical line
    over the z-range of their longest common stretch; a slot of `t` + `clearance` wide
    is cut into each along that line - into the X-slices from the top down to the middle
    of the shared range, into the Y-slices from the bottom up to it - so the sheets of
    thickness `t` slide together with a little room. Returns `(x_slots, y_slots)`, the
    loop lists of both sets, slot by slot.
    """
    t = float(t)
    c = max(0.0, float(clearance))
    w = t + c
    xs = [list(region) for region in x_sections]
    ys = [list(region) for region in y_sections]
    for i, j, z0, z1 in _crossings(xs, ys, x_pos, y_pos):
        a, b = float(x_pos[i]), float(y_pos[j])
        z_mid = 0.5 * (z0 + z1)
        xs[i] = _cut_slot(xs[i], b, w, z_mid, above=True)
        ys[j] = _cut_slot(ys[j], a, w, z_mid, above=False)
    return xs, ys


# --------------------------------------------------------------------------
#  the layout on the worksheet
# --------------------------------------------------------------------------

def _arrange(rows, gap) -> list:
    """The shifts that lay the slice regions out on the worksheet, row by row.

    Every row is a list of slice regions: within a row the slices stand side by side
    with `gap` millimetres between their bounding boxes, and the rows stack downwards
    with `gap` between them, the first row along the top. The whole layout is brought
    back so its bottom left corner is at the origin.
    """
    gap = max(0.0, float(gap))
    placed = []                                    # (bounding box, shift) per region
    top = 0.0
    for row in rows:
        boxes = []
        for region in row:
            pts = np.vstack(region)
            boxes.append((np.asarray(pts.min(axis=0), dtype=float),
                          np.asarray(pts.max(axis=0), dtype=float)))
        if not boxes:
            continue
        band = max(b[1][1] - b[0][1] for b in boxes)
        right = None
        for b in boxes:
            dx = -b[0][0] if right is None else right + gap - b[0][0]
            dy = (top - band) - b[0][1]
            placed.append((b, np.array([dx, dy])))
            right = dx + b[1][0]
        top = top - band - gap
    if not placed:
        return []
    back = np.min([b[0] + s for b, s in placed], axis=0)
    return [np.asarray(s - back, dtype=float) for _, s in placed]


def top_view(manifolds, nx, ny) -> tuple:
    """The top-view outline of the model and the slice positions, for a preview.

    The outline as loops in (x, y) from `Manifold.project()`, and the positions the
    slices of `nx` slices along X and `ny` along Y fall at; all empty when there is no
    solid to slice.
    """
    whole = _union(manifolds)
    if whole is None or whole.is_empty():
        return [], [], []
    xmin, ymin, _zmin, xmax, ymax, _zmax = whole.bounding_box()
    x_pos = positions(float(xmin), float(xmax), nx)
    y_pos = positions(float(ymin), float(ymax), ny)
    loops = []
    try:
        cs = whole.project()
    except Exception:                               # a projection can fail on a broken solid
        cs = None
    if cs is not None and not cs.is_empty():
        for q in cs.to_polygons():
            a = np.asarray(q, dtype=float)
            if len(a) >= 3:
                loops.append(np.ascontiguousarray(a))
    return loops, x_pos, y_pos


# --------------------------------------------------------------------------
#  the sliceform
# --------------------------------------------------------------------------

def sliceform(manifolds, nx=6, ny=6, t=3.0, clearance=0.1, numbers=True, gap=5.0) -> dict:
    """The model as two sets of interlocking slices, laid out on the worksheet.

    `manifolds` are the solids of the model (manifold3d Manifold objects), `nx` and `ny`
    the number of slices along X and along Y (2..30), `t` the sheet thickness in
    millimetres, `clearance` the room on every slot, `numbers` engraves the number of
    every slice inside it and `gap` is the millimetres between two slices on the sheet.
    The result is `{"x": …, "y": …, "size": …, "count": …}`:

    - "x" and "y": the slices of each set in order, every one `{"cut": …, "engrave": …}`
      - the closed loops to cut and the loops of its number (X1, X2, … and Y1, Y2, …),
      empty when the number has no room; slices without material are left out;
    - "size": the (width, height) of the whole layout in millimetres;
    - "count": the slices that have material.
    """
    nx, ny = int(nx), int(ny)
    for n in (nx, ny):
        if n < MIN_SLICES or n > MAX_SLICES:
            raise ValueError(tr("Slices along X and along Y need between {lo} and {hi} of "
                                "them.").format(lo=MIN_SLICES, hi=MAX_SLICES))
    t = float(t)
    if t <= 0.0:
        raise ValueError(tr("The sheet thickness must be bigger than nothing."))
    whole = _union(manifolds)
    if whole is None or whole.is_empty():
        raise ValueError(tr("There is no 3D model to slice."))
    xmin, ymin, _zmin, xmax, ymax, _zmax = whole.bounding_box()
    x_pos = positions(float(xmin), float(xmax), nx)
    y_pos = positions(float(ymin), float(ymax), ny)
    x_sections = sections(manifolds, "x", x_pos)
    y_sections = sections(manifolds, "y", y_pos)
    if not _crossings(x_sections, y_sections, x_pos, y_pos):
        raise ValueError(tr("The slices don't cross anywhere: choose more slices."))
    xs, ys = slotted(x_sections, y_sections, x_pos, y_pos, t, clearance)
    x_out = [{"cut": region,
              "engrave": number_loops(region, f"X{k + 1}", NUMBER_HEIGHT) if numbers else []}
             for k, region in enumerate(xs) if region]
    y_out = [{"cut": region,
              "engrave": number_loops(region, f"Y{k + 1}", NUMBER_HEIGHT) if numbers else []}
             for k, region in enumerate(ys) if region]
    groups = x_out + y_out
    # the X-slices get their rows of at most ROW first, the Y-slices the rows below them
    x_rows = [x_out[k:k + ROW] for k in range(0, len(x_out), ROW)]
    y_rows = [y_out[k:k + ROW] for k in range(0, len(y_out), ROW)]
    rows = [[piece["cut"] for piece in row] for row in x_rows + y_rows]
    for piece, shift in zip(groups, _arrange(rows, gap)):
        piece["cut"] = [np.ascontiguousarray(np.asarray(loop, dtype=float) + shift, dtype=float)
                        for loop in piece["cut"]]
        piece["engrave"] = [np.ascontiguousarray(np.asarray(loop, dtype=float) + shift,
                                                 dtype=float) for loop in piece["engrave"]]
    pts = np.vstack([loop for piece in groups for loop in piece["cut"]])
    hi = pts.max(axis=0)
    return {"x": x_out, "y": y_out,
            "size": (float(hi[0]), float(hi[1])),
            "count": len(x_out) + len(y_out)}