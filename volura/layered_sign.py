"""Layered signs: a sign of 2 to 5 stacked plates for the laser, one undo step.

A layered sign is a stack of flat plates. The top plate carries the letters - the text
turned into paths, or a selected shape - and every plate under it is the outline of the
plate above grown by a step, a halo in another colour of plywood or acrylic, so the
letters stand out of a border of the colour below. The bottom plate is the backing: the
last halo, a rounded rectangle around everything or an ellipse around it. The plates
are laid out side by side on the worksheet and glued up in register on two alignment
holes: a toothpick or a 3 mm dowel through them holds the plates while the glue sets.

`halo` grows the artwork with the offsets of `cam.offset_loop` - `manifold3d` turns the
corner, a laser and a mill do - and `layers` stacks the plates; `sign_job` lays them out
and cuts the alignment holes. No Qt in this file: the letters come from `fonts` in the
dialog or the window, this module takes the loops.
"""
from __future__ import annotations

import math

import manifold3d as mf
import numpy as np

from .i18n import tr
from .name_list import outline as _tag_outline
from .vector2d import polygon_area

#: how many plates a sign may have: the top, up to three halos and the backing
MIN_PLATES, MAX_PLATES = 2, 5
#: mm, the step between two plates: smaller and the halos crawl into each other,
#: larger and the sign grows faster than the sheet
STEP_MIN, STEP_MAX = 1.0, 30.0
#: mm, the backing around the last plate when it is a rounded rectangle or an ellipse
MARGIN, RADIUS = 8.0, 6.0
#: mm, the diameter of the alignment holes: a toothpick or a small dowel
PIN_D = 3.0
#: mm, the material an alignment hole keeps round it, to the edge and to the letters
PIN_WALL = 1.0
#: mm, the gap between two plates laid out side by side
GAP = 5.0
#: mm2, a piece of a halo smaller than this is a sliver, not a plate
ISLAND_MIN = 1.0


def _loops_of(loops) -> list:
    """The closed loops of the artwork: at least three points and an area of their own."""
    out = []
    for q in loops or ():
        p = np.ascontiguousarray(np.asarray(getattr(q, "pts", q), dtype=float).reshape(-1, 2))
        if len(p) >= 3 and abs(polygon_area(p)) > 1e-9:
            out.append(p)
    return out


def _section(loops) -> mf.CrossSection:
    """The region the loops bound with the even-odd rule: a hole of the font, any way
    round, is a hole of the region."""
    made = [np.ascontiguousarray(np.asarray(q, dtype=float).reshape(-1, 2)) for q in loops
            if len(np.asarray(q)) >= 3]
    return mf.CrossSection(made, mf.FillRule.EvenOdd)


def _bbox(loops) -> tuple:
    """(low, high) of the loops."""
    pts = np.vstack([np.asarray(q, dtype=float) for q in loops])
    return pts.min(axis=0), pts.max(axis=0)


def _size_of(loops) -> tuple:
    """(w, h) of the bounding box of `loops`, zero when there is nothing."""
    if not loops:
        return (0.0, 0.0)
    lo, hi = _bbox(loops)
    return (float(hi[0] - lo[0]), float(hi[1] - lo[1]))


def halo(loops, grow, fill_holes=True) -> list:
    """The artwork grown by `grow` millimetres with round joins, as loops.

    Every loop of the artwork - the letters and their holes, even-odd - is united and
    grown, the way `cam.offset_loop` grows a contour and `edge_lit` grows the contour of
    an artwork. A halo is solid, so with `fill_holes` (the default) the holes of the
    result are dropped and the counter of an "o" fills in: the plate stays one piece.
    Islands smaller than `ISLAND_MIN` are slivers, not plates, and are dropped.
    """
    art = _loops_of(loops)
    if not art:
        return []
    grow = float(grow)
    if grow <= 1e-12:
        return [np.asarray(q, dtype=float).copy() for q in art]
    try:
        cs = _section(art).offset(grow, mf.JoinType.Round, 2.0)
    except Exception:                            # manifold3d sometimes refuses a jump
        return []
    if cs.is_empty():
        return []
    out = []
    for part in cs.decompose():
        for q in part.to_polygons():
            if len(q) < 3:
                continue
            area = polygon_area(q)
            if abs(area) < ISLAND_MIN:
                continue                         # a sliver is no plate
            if area > 0.0 or not fill_holes:
                out.append(np.ascontiguousarray(np.asarray(q, dtype=float)))
    return out


def _pieces(loops) -> int:
    """How many separate pieces the loops bound: one per letter of a word, one per piece
    of a halo that fell apart."""
    art = _loops_of(loops)
    if not art:
        return 0
    try:
        return len(_section(art).decompose())
    except Exception:
        return len(art)


def _backing(kind, prev, margin, radius) -> list:
    """The bottom plate around the plate above it (`prev`): a rounded rectangle or an
    ellipse `margin` around its box, with `radius` in the corners."""
    lo, hi = _bbox(prev)
    margin = max(0.0, float(margin))
    w = float(hi[0] - lo[0]) + 2.0 * margin
    h = float(hi[1] - lo[1]) + 2.0 * margin
    centre = 0.5 * (lo + hi)
    kind = str(kind or "rounded")
    if kind == "ellipse":
        # the ellipse through the corners of the box grown by the margin, so it holds
        # the corners of the plate above with room to spare
        loop = _tag_outline("ellipse", math.sqrt(2.0) * w, math.sqrt(2.0) * h)
    elif kind == "rounded":
        loop = _tag_outline("rounded", w, h, radius)
    else:
        raise ValueError(tr("Unknown backing {kind}.").format(kind=kind))
    return [np.ascontiguousarray(loop + centre, dtype=float)]


def layers(loops, count=3, step=4.0, backing="rounded", margin=MARGIN, radius=RADIUS) -> list:
    """The plates of a layered sign, top first, all in the frame of the artwork.

    Plate 0 is the top: the artwork itself, holes kept - the letters are cut as they
    are. Plate k (1 .. count-2) is the artwork grown by k times the step, a halo in the
    colour of the plate below. The last plate is the backing: the artwork grown by
    (count-1) steps, or a rounded rectangle or an ellipse `margin` around the plate
    above it. A halo that falls apart into several pieces - letters far apart, a step
    too small - is still a plate; the dict says how many pieces it has, so the dialog
    can warn about it. Every dict carries the name of the plate, its loops, its size
    and its pieces.
    """
    art = _loops_of(loops)
    if not art:
        raise ValueError(tr("Type some text or select a shape for the sign."))
    count = int(count)
    if not MIN_PLATES <= count <= MAX_PLATES:
        raise ValueError(tr("A layered sign has between {lo} and {hi} plates.").format(
            lo=MIN_PLATES, hi=MAX_PLATES))
    step = float(step)
    plates = [{"name": tr("Top"),
               "loops": [np.asarray(q, dtype=float).copy() for q in art],
               "size": _size_of(art), "pieces": _pieces(art)}]
    for k in range(1, count - 1):
        grown = halo(art, k * step)
        plates.append({"name": tr("Layer {k}").format(k=k + 1), "loops": grown,
                       "size": _size_of(grown), "pieces": len(grown)})
    kind = str(backing or "rounded")
    if kind == "halo":
        grown = halo(art, (count - 1) * step)
    else:
        grown = _backing(kind, plates[-1]["loops"], margin, radius)
    plates.append({"name": tr("Backing"), "loops": grown, "size": _size_of(grown),
                   "pieces": len(grown)})
    return plates


def _pin_holes(plates, d=PIN_D) -> list:
    """The two alignment holes of a sign, as loops, or nothing when they do not fit.

    Every plate but the top gets the same two holes of diameter `d`, at the same place
    in all of them: a toothpick or a dowel through them lines the plates up while the
    glue sets. They are placed inside plate 1 - the smallest plate that gets them, the
    bigger plates contain it - with `PIN_WALL` of material round them, and clear of the
    letters of the top plate by the same: the top plate lies on plate 1, so a pin under a
    letter would stand in its way. Of the places left the leftmost and the rightmost are
    taken, as far apart as possible. When there is no such place there are no holes.
    """
    d = float(d)
    if d <= 0.0 or len(plates) < 2:
        return []
    loops = [q for q in plates[1]["loops"] if len(q) >= 3]
    if not loops:
        return []
    keep = 0.5 * d + PIN_WALL
    try:
        room = (_section(loops).offset(-keep, mf.JoinType.Round, 2.0)
                - _section(plates[0]["loops"]).offset(keep, mf.JoinType.Round, 2.0))
    except Exception:                            # manifold3d refused the offset
        return []
    pts = [np.asarray(q, dtype=float) for q in room.to_polygons() if len(q) >= 3]
    if not pts or room.area() < 1e-6:
        return []
    every = np.vstack(pts)
    holes = []
    for centre in (every[int(np.argmin(every[:, 0]))], every[int(np.argmax(every[:, 0]))]):
        t = np.linspace(0.0, 2.0 * math.pi, 64, endpoint=False)
        holes.append(np.ascontiguousarray(
            centre + np.column_stack([0.5 * d * np.cos(t), 0.5 * d * np.sin(t)]),
            dtype=float))
    return holes


#: the alignment holes of a sign; `sign_job` takes a `pins` switch of its own
pins = _pin_holes


def sign_job(loops, count=3, step=4.0, backing="rounded", margin=MARGIN, radius=RADIUS,
             pins=True, pin_d=PIN_D, gap=GAP) -> dict:
    """The whole layered sign: the plates laid out side by side, top first.

    `layers` makes the plates and `pins` the alignment holes; here every plate is laid
    out left to right in a row, its bottom edge on the bottom of the row, `gap`
    millimetres clear of the plate before it, and the holes go with their plate. The
    result carries the laid-out plates - name, loops, holes, pieces, the offset they
    were moved by - the size of the whole row, whether the holes were cut, and the
    `stack`: every plate at its stacked position, for a preview of the finished sign.
    """
    step = float(step)
    if not STEP_MIN <= step <= STEP_MAX:
        raise ValueError(tr("The step between the plates must be between {lo} and {hi} mm.")
                         .format(lo=f"{STEP_MIN:g}", hi=f"{STEP_MAX:g}"))
    if float(margin) < 0.0:
        raise ValueError(tr("The margin around the plates cannot be negative."))
    plates = layers(loops, count=count, step=step, backing=backing, margin=margin,
                    radius=radius)
    holes = _pin_holes(plates, pin_d) if pins else []
    laid = []
    x = 0.0
    for i, plate in enumerate(plates):
        lo, _hi = _bbox(plate["loops"])
        # every plate stands on the bottom line, its left edge on the place in the row
        dx, dy = x - float(lo[0]), -float(lo[1])
        move = np.array([dx, dy], dtype=float)
        laid.append({"name": plate["name"],
                     "loops": [np.ascontiguousarray(np.asarray(q, dtype=float) + move,
                                                    dtype=float) for q in plate["loops"]],
                     "pins": [np.ascontiguousarray(np.asarray(q, dtype=float) + move,
                                                   dtype=float) for q in holes] if i else [],
                     "pieces": plate["pieces"], "offset": (dx, dy), "size": plate["size"]})
        x += plate["size"][0] + max(0.0, float(gap))
    width = x - max(0.0, float(gap))
    height = max((plate["size"][1] for plate in plates), default=0.0)
    return {"plates": laid, "size": (float(width), float(height)),
            "stack": plates, "pins": bool(holes)}