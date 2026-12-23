"""Napkin holders for the laser: a flat stack of napkins between two patterned sides,
with a weighted arm that lies on top, from one sheet.

A napkin holder is four flat parts of the sheet you are working in:

* the **base**, a plate the napkins lie on, with two rows of slots near its short edges
  for the tabs of the sides;
* the two **sides**, the long walls that hold the stack: the pattern of openings of the
  lantern inside the face, a gentle arc on the top edge, two tabs on the bottom edge that
  go down through the slots of the base, and a vertical guide slot in the middle;
* the **arm**, a loose bar with a knob on top that lies on the napkins and holds them
  down by its weight: its narrower ends run in the guide slots of the sides, so the arm
  stays put but can be lifted off with one finger on the knob.

The napkins lie flat on the base, a stack up to `stack` millimetres high; the sides stand
on the base with their tabs through the slots, the slots `fit` larger than the tabs, and
the napkins lie between the sides with two millimetres of play on each side. The arm is
as long as the inner distance between the sides plus the two ends that pass through them,
and its bottom lies on the top of a full stack, so the weight of the arm presses the
napkins down and the guide slots keep it from sliding off the ends.

The patterns come from `lantern._pattern_holes` - honeycomb, round holes, Voronoi cells,
slots, stars or a word cut as a stencil - inside a margin of fifteen millimetres and six
millimetres clear of the guide slot, so the slot keeps its strength and the side keeps its
look. The word stands beside the guide slot, in the room the slot leaves, and goes through
`stencil.stencil` with bridges, so the counters of an O or an A stay attached.

Millimetres, no Qt in this file; `napkin_holder` gives back the flat parts and the panels
of `boxgen` in the place they stand when the holder is full, so the worksheet, the export
and the 3D model reuse them as they do for the lantern.
"""
from __future__ import annotations

import math

import numpy as np

from . import cam
from .boxgen import HoledPanel, _step_line
from .i18n import tr
from .lantern import PATTERNS, _pattern_holes, _word_holes
from .vector2d import VPath, arc_points, polygon_area

#: mm, the smallest and the largest napkin: the square a napkin folds to
NAPKIN_MIN, NAPKIN_MAX = 100.0, 300.0
#: mm, the smallest and the largest stack of napkins the sides hold down
STACK_MIN, STACK_MAX = 20.0, 120.0
#: mm, the thinnest and the thickest sheet a holder is cut from
T_MIN, T_MAX = 3.0, 8.0
#: mm, the clearance between a tab and its slot: 0 for a press fit, 0.5 to take apart
FIT_MIN, FIT_MAX = 0.0, 0.5
FIT_DEFAULT = 0.1
#: mm, the height of a side: from a shallow tray to a tall wall
WALL_MIN, WALL_MAX = 40.0, 300.0
#: mm, the base reaches this far past the napkin along the sides and past the sides
#: across them, so the slots keep material to the edge of the base
EDGE = 8.0
ROOM = 6.0
#: mm, the play between a napkin and a side, one side: the napkin slides freely between
PLAY = 2.0
#: mm, the material that stays around the edge of a side, free of pattern
MARGIN = 15.0
#: mm, the pattern keeps this much clear of the guide slot
SLOT_CLEAR = 6.0
#: mm, the guide slot is this much wider than the sheet, so the end of the arm runs free
GUIDE_EXTRA = 1.0
#: mm, the guide slot starts this far above the base and ends this far below the top
GUIDE_LO = 15.0
GUIDE_HI = 10.0
#: mm, the rise of the gentle arc on the top edge of a side
ARC_RISE = 12.0
#: the two tabs of a side sit at these parts of its length and are this part wide
TAB_PARTS = (0.25, 0.75)
TAB_FRAC = 0.2
#: mm, the height of the arm, of its narrower ends and of the knob on top of it
ARM_H = 12.0
ARM_END_H = 8.0
KNOB_D = 30.0
#: mm, the arm reaches this far past the outer face of a side
ARM_REACH = 2.0
#: mm, the gap between two parts when they are laid out side by side
GAP = 5.0


def _rect(x0, y0, x1, y1) -> np.ndarray:
    """A rectangle as a closed loop, counter-clockwise."""
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)


def _dedupe(loop) -> np.ndarray:
    """A closed loop without points on top of each other, also across the closure."""
    q = [np.asarray(p, dtype=float) for p in np.asarray(loop, dtype=float).reshape(-1, 2)]
    out = [q[0]]
    for p in q[1:]:
        if float(np.hypot(*(p - out[-1]))) > 1e-9:
            out.append(p)
    while len(out) > 1 and float(np.hypot(*(out[0] - out[-1]))) <= 1e-9:
        out.pop()
    return np.ascontiguousarray(np.asarray(out, dtype=float))


def _tab_spans(length) -> list:
    """The (start, end) spans of the two tabs of a side along its bottom edge."""
    tw = TAB_FRAC * float(length)
    return [(part * float(length) - 0.5 * tw, part * float(length) + 0.5 * tw)
            for part in TAB_PARTS]


def _arc_top(length, h) -> np.ndarray:
    """The top edge of a side: the gentle arc through (0, h - rise), (length / 2, h) and
    (length, h - rise), as points from the right end to the left."""
    length, h, rise = float(length), float(h), float(ARC_RISE)
    half = 0.5 * length
    # the circle through the three points: its centre stands under the middle of the arc
    rad = (half * half + rise * rise) / (2.0 * rise)
    centre = np.array([half, h - rad], dtype=float)
    a0 = math.atan2(rad - rise, half)          # the right end, a little above the horizon
    a1 = math.atan2(rad - rise, -half)         # the left end
    return arc_points(centre, rad, a0, a1, 0.1)


def side_outline(length, h, t) -> np.ndarray:
    """The side of a napkin holder as one closed loop, its bottom edge on y = 0.

    The length is the width of the base, `h` the height of the side above its bottom edge
    and `t` the sheet: the bottom edge is the step of `_step_line`, `t` deep at the two
    tabs of `_tab_spans`, so the tabs hang below the side and the whole is one piece; the
    top edge is the gentle arc of `_arc_top`.
    """
    length, h, t = float(length), float(h), float(t)
    bottom = _step_line(length, -t, _tab_spans(length))
    top = _arc_top(length, h)
    right = np.array([[length, 0.0], [length, h - ARC_RISE]], dtype=float)
    left = np.array([[0.0, h - ARC_RISE], [0.0, 0.0]], dtype=float)
    return _dedupe(np.vstack([bottom, right, top, left]))


def guide_slot(length, h, t) -> np.ndarray:
    """The guide slot of a side: a vertical slot `GUIDE_EXTRA` wider than the sheet, in
    the middle of the side, from `GUIDE_LO` above its bottom edge to `GUIDE_HI` below its
    top - the end of the arm runs in it."""
    half = 0.5 * (float(t) + GUIDE_EXTRA)
    mid = 0.5 * float(length)
    return _rect(mid - half, GUIDE_LO, mid + half, float(h) - GUIDE_HI)


def _region(outline, inset) -> np.ndarray:
    """The contour `outline` shrunk by `inset`, as one loop: the room for the pattern."""
    room = cam.offset_loop(np.asarray(outline, dtype=float), -float(inset))
    if not room:
        raise ValueError(tr("The side is too small for a margin of {m:g} mm: choose a smaller "
                            "margin or a bigger napkin.").format(m=float(inset)))
    return max(room, key=lambda q: abs(polygon_area(q)))


def _clear_of_slot(holes, slot) -> list:
    """The holes that stay `SLOT_CLEAR` clear of the guide slot `slot`: the material
    around the slot keeps the side strong where the arm pushes on it."""
    lo, hi = np.min(slot, axis=0), np.max(slot, axis=0)
    out = []
    for q in holes:
        p = np.asarray(q, dtype=float)
        dx = np.maximum(np.maximum(lo[0] - p[:, 0], 0.0), p[:, 0] - hi[0])
        dy = np.maximum(np.maximum(lo[1] - p[:, 1], 0.0), p[:, 1] - hi[1])
        if float(np.min(np.hypot(dx, dy))) >= SLOT_CLEAR - 1e-9:
            out.append(q)
    return out


def _side_holes(length, h, t, pattern, size, web, seed, word, letters) -> list:
    """The holes of one side: the pattern inside the margin, clear of the guide slot.

    The repeating patterns stand on the room the side leaves - the contour shrunk by the
    margin - and only the holes that keep `SLOT_CLEAR` from the guide slot stay. The word
    stands in the room the slot leaves on one side of it: a word across the slot would cut
    the slot's edge out of the letters and weaken the side where the arm pulls on it.
    """
    slot = guide_slot(length, h, t)
    if pattern == "word":
        half = 0.5 * (float(t) + GUIDE_EXTRA)
        x1 = 0.5 * float(length) - half - SLOT_CLEAR
        y1 = float(h) - MARGIN - ARC_RISE
        if x1 - MARGIN < 10.0 or y1 - MARGIN < 10.0:
            raise ValueError(tr("The word does not fit on the sides: make the holder bigger "
                                "or use fewer letters."))
        region = _rect(MARGIN, MARGIN, x1, y1)
        return _word_holes(region, word, letters)
    region = _region(side_outline(length, h, t), max(MARGIN, float(t)))
    holes = _pattern_holes(region, pattern, size, web, seed, word, letters)
    holes = _clear_of_slot(holes, slot)
    if not holes:
        raise ValueError(tr("The {pattern} pattern leaves no hole in a side: make the holes "
                            "smaller or the holder bigger.")
                         .format(pattern=pattern))
    return holes


def base_plate(length, depth, t, fit) -> list:
    """The base of a napkin holder as loops: the plate first, then its slots.

    The plate is `length` by `depth` with its bottom-left at the origin; the slots come
    after it, so a caller draws them as holes of the plate. Two rows of them, near the two
    short edges, take the tabs of the two sides: every slot is the tab `fit` larger both
    across and along, under the side it holds.
    """
    length, depth = float(length), float(depth)
    half = 0.5 * (float(t) + float(fit))
    slots = []
    for y_c in (ROOM + 0.5 * float(t), depth - ROOM - 0.5 * float(t)):
        for x0, x1 in _tab_spans(length):
            slots.append(_rect(x0 - 0.5 * float(fit), y_c - half,
                               x1 + 0.5 * float(fit), y_c + half))
    return [_rect(0.0, 0.0, length, depth)] + slots


def arm(length, t) -> np.ndarray:
    """The arm of a napkin holder as one closed loop, its bottom-left at the origin.

    A bar `ARM_H` high and `length` long whose ends are `ARM_END_H` high - the narrower
    ends that run in the guide slots of the sides - with the knob of `KNOB_D` on top of
    the middle, so the arm can be lifted off with one finger. The loop runs from the
    bottom-left corner along the bottom, up the right end, over the top and the knob and
    back down the left end.
    """
    length, t = float(length), float(t)
    step = t + ARM_REACH                    # the narrower end, past the side it runs in
    r = 0.5 * KNOB_D
    mid = 0.5 * length
    if step >= mid - r:
        raise ValueError(tr("The arm is too short for its knob: use a bigger napkin."))
    knob = arc_points(np.array([mid, ARM_H]), r, 0.0, math.pi, 0.05)
    pts = [[0.0, 0.0], [length, 0.0], [length, ARM_END_H], [length - step, ARM_END_H],
           [length - step, ARM_H]]
    loop = np.vstack([np.asarray(pts, dtype=float), knob,
                      np.array([[step, ARM_H], [step, ARM_END_H], [0.0, ARM_END_H]],
                               dtype=float)])
    return _dedupe(loop)


def _matrix(x_col, y_col, z_col, off) -> np.ndarray:
    """The 4x4 matrix of `boxgen.Panel.position3d` from the places its three axes point
    to and the offset of its origin, so `panels_to_manifolds` turns the panel to its
    place without knowing anything about napkin holders."""
    M = np.eye(4, dtype=float)
    M[:3, 0] = np.asarray(x_col, dtype=float)
    M[:3, 1] = np.asarray(y_col, dtype=float)
    M[:3, 2] = np.asarray(z_col, dtype=float)
    M[:3, 3] = np.asarray(off, dtype=float)
    return M


def _check(napkin, stack, t, wall_h, pattern, fit):
    """The numbers of a napkin holder as they are used further on, or a ValueError that
    says what is wrong with them."""
    napkin, stack, t = float(napkin), float(stack), float(t)
    if not NAPKIN_MIN <= napkin <= NAPKIN_MAX:
        raise ValueError(tr("The size of a napkin is between {lo:g} and {hi:g} mm.")
                         .format(lo=NAPKIN_MIN, hi=NAPKIN_MAX))
    if not STACK_MIN <= stack <= STACK_MAX:
        raise ValueError(tr("The height of a stack is between {lo:g} and {hi:g} mm.")
                         .format(lo=STACK_MIN, hi=STACK_MAX))
    if not T_MIN <= t <= T_MAX:
        raise ValueError(tr("The sheet of a napkin holder is between {lo:g} and {hi:g} mm "
                            "thick.").format(lo=T_MIN, hi=T_MAX))
    fit = float(fit)
    if not FIT_MIN <= fit <= FIT_MAX:
        raise ValueError(tr("The fit must be between {lo} and {hi} mm.")
                         .format(lo=f"{FIT_MIN:g}", hi=f"{FIT_MAX:g}"))
    pattern = str(pattern or "hex").strip().lower()
    if pattern not in PATTERNS:
        raise ValueError(tr("That pattern of openings is unknown."))
    if wall_h is None or float(wall_h) <= 0.0:
        wall_h = 0.6 * napkin
    else:
        wall_h = float(wall_h)
        if not WALL_MIN <= wall_h <= WALL_MAX:
            raise ValueError(tr("The height of a wall is between {lo:g} and {hi:g} mm.")
                             .format(lo=WALL_MIN, hi=WALL_MAX))
    return napkin, stack, t, wall_h, pattern, fit


def napkin_holder(napkin=165.0, stack=50.0, t=4.0, wall_h=None, pattern="hex", size=10.0,
                  web=3.0, seed=1, word="", fit=FIT_DEFAULT, letters=None) -> dict:
    """A napkin holder for a laser: the flat parts and the holder in 3D, from one sheet.

    `napkin` is the size of the square a napkin folds to in millimetres - 165 is the
    common 33 cm napkin folded in four - and `stack` the height of the stack of napkins
    the sides hold down; the napkins lie flat on the base between the two sides, with two
    millimetres of play on each side. `t` is the sheet thickness and `wall_h` the height
    of the sides (None takes three fifths of the napkin). `pattern` is one of `PATTERNS` -
    the patterns of the lantern - with `size` the size of a hole, `web` the material
    between two holes and `seed` the draw of the Voronoi cells; `word` is the text of the
    word pattern and `letters` a callable that gives its loops, for tests and other
    fonts. `fit` is the clearance between a tab and its slot.

    The result holds `"parts"` - the four parts with their name and the loops to cut, the
    outline first and then the holes - `"panels"` the four panels of `boxgen` in the place
    they stand when the holder is full, the arm on the top of a stack, `"cut"` the flat
    parts laid out side by side, `"size"` the size of that layout and `"open_area"` the
    fraction of the sides that is open.
    """
    napkin, stack, t, wall_h, pattern, fit = _check(napkin, stack, t, wall_h, pattern, fit)
    size, web, seed = float(size), float(web), int(seed)
    length = napkin + 2.0 * EDGE                      # the base and the sides
    depth = napkin + 2.0 * PLAY + 2.0 * t + 2.0 * ROOM
    inner = depth - 2.0 * ROOM - 2.0 * t              # the napkin lies between the sides
    # the side, once: both sides are the same cut
    outline = side_outline(length, wall_h, t)
    holes = _side_holes(length, wall_h, t, pattern, size, web, seed, word, letters)
    slot = guide_slot(length, wall_h, t)
    side_holes = [slot] + list(holes)
    # the base with its two rows of slots, and the arm between the two rows
    plate = base_plate(length, depth, t, fit)
    la = inner + 2.0 * (t + ARM_REACH)                 # the arm reaches through both sides
    bar = arm(la, t)
    parts = [{"name": tr("Floor"), "cut": [np.asarray(q, dtype=float).copy()
                                          for q in plate]},
             {"name": tr("Side"), "cut": [np.asarray(outline, dtype=float).copy()]
              + [np.asarray(q, dtype=float).copy() for q in side_holes]},
             {"name": tr("Side"), "cut": [np.asarray(outline, dtype=float).copy()]
              + [np.asarray(q, dtype=float).copy() for q in side_holes]},
             {"name": tr("Arm"), "cut": [np.asarray(bar, dtype=float).copy()]}]
    # the panels in the place they stand: the base flat on the table, the sides on the
    # base with their tabs through the slots, the arm on the top of a full stack
    panels = [
        HoledPanel(parts[0]["name"], _path(plate[0]),
                   _matrix((1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, 0)),
                   t, {}, list(plate[1:])),
        HoledPanel(parts[1]["name"], _path(outline),
                   _matrix((1, 0, 0), (0, 0, 1), (0, 1, 0), (0, ROOM, t)),
                   t, {}, list(side_holes)),
        HoledPanel(parts[2]["name"], _path(outline),
                   _matrix((1, 0, 0), (0, 0, 1), (0, 1, 0), (0, depth - ROOM - t, t)),
                   t, {}, list(side_holes)),
        HoledPanel(parts[3]["name"], _path(bar),
                   _matrix((0, 1, 0), (0, 0, 1), (1, 0, 0),
                           (0.5 * length - 0.5 * t, ROOM - ARM_REACH, t + stack)),
                   t, {}, []),
    ]
    cut, whole = _place([(plate[0], plate[1:]), (outline, side_holes),
                         (outline, side_holes), (bar, ())])
    side_area = abs(polygon_area(outline))
    open_area = sum(abs(polygon_area(q)) for q in holes) / (2.0 * side_area)
    return {"parts": parts, "panels": panels, "cut": cut, "slits": [], "size": whole,
            "open_area": open_area, "side_preview": (outline, list(holes))}


def _path(loop) -> VPath:
    """The closed `VPath` of one loop, as `boxgen.Panel.outline` holds it."""
    return VPath(np.ascontiguousarray(loop, dtype=float), True, filled=True)


def _place(parts, gap=GAP):
    """Flat parts laid out side by side with their bottom left at the origin: every part
    is `(outline, holes)` and comes back placed, plus the width and the height of the
    layout, the way `lantern._place` lays the lantern out."""
    cut = []
    x = 0.0
    w = h = 0.0
    for outline, holes in parts:
        loops = [np.asarray(outline, dtype=float)]
        loops += [np.asarray(q, dtype=float) for q in holes]
        pts = np.vstack(loops)
        lo = pts.min(axis=0)
        shift = np.array([x - float(lo[0]), -float(lo[1])], dtype=float)
        for q in loops:
            cut.append(np.ascontiguousarray(q + shift))
        pw = float(pts[:, 0].max() - lo[0])
        ph = float(pts[:, 1].max() - lo[1])
        x += pw + float(gap)
        w, h = max(w, x - float(gap)), max(h, ph)
    return cut, (w, h)