"""Tissue box covers for the laser: a finger-jointed sleeve that slides down over a
store-bought box of tissues.

A tissue box cover is five flat parts of the sheet you are working in, the sleeve of a
box with finger joints (`boxgen.box_panels` with a fixed lid) with the bottom dropped,
so the cover is open underneath and slides down over the box on the table:

* the **top**, the lid of the box, with the slot the tissue is pulled through - a
  stadium (a rounded slot) along the long side of the box, or a round opening for the
  cube boxes;
* the two **long walls** and the two **short walls**, which keep their finger joints
  with each other and with the top, and carry a pattern of openings of the lantern -
  honeycomb, round holes, Voronoi cells, slots, stars or a word - inside a margin that
  keeps every hole clear of the edges, the fingers and the notch.

The short walls get a **finger notch** in their bottom edge, a half-round bite you put
your finger in to lift the cover off the box. The sleeve stands `play` millimetres
clear of the box on every side and on top, so a box of 240 × 120 × 90 with three
millimetres of play gets an inner size of 246 × 126 × 93.

Millimetres, no Qt in this file; `tissue_box` gives back the flat parts and the panels
of `boxgen` in the place they stand when the cover is on the box, so the worksheet, the
export and the 3D model reuse them as they do for the napkin holder.
"""
from __future__ import annotations

import math

import manifold3d as mf
import numpy as np

from . import cam
from .boxgen import HoledPanel, box_panels
from .i18n import tr
from .lantern import PATTERNS as _PATTERNS
from .lantern import _pattern_holes
from .napkin_holder import GAP
from .vector2d import TOL, VPath, arc_points, polygon_area

#: the patterns of openings of the walls: the patterns of the lantern, plus a plain wall
PATTERNS = ("none",) + _PATTERNS

#: mm, the smallest and the largest width and depth of the box the cover goes over
BOX_MIN, BOX_MAX = 60.0, 400.0
#: mm, the smallest and the largest height of that box
HEIGHT_MIN, HEIGHT_MAX = 40.0, 300.0
#: mm, the thinnest and the thickest sheet a cover is cut from
T_MIN, T_MAX = 2.0, 6.0
#: mm, the play on every side and on top of the box, so the cover slides over it
PLAY_MIN, PLAY_MAX = 0.0, 10.0
#: mm, the smallest and the largest size of a hole of the pattern
SIZE_MIN, SIZE_MAX = 4.0, 40.0
#: mm, the smallest width of the slot in the top and its largest fraction of the depth
SLOT_W_MIN = 15.0
SLOT_W_FRAC = 0.6
#: the length of the slot as a fraction of the inner width, and the diameter of the
#: round opening as a fraction of the inner depth
SLOT_L_FRAC = 0.55
ROUND_FRAC = 0.5
#: mm, the finger notch of the short walls: as wide as this and this deep
NOTCH_W = 25.0
NOTCH_DEPTH = 12.0
#: mm, the widest a row of the flat parts may be before it breaks into a new one
ROW_MAX = 600.0


def _margin(t) -> float:
    """The material that stays around the edge of a wall and of the top, free of pattern
    and of the slot: more than the depth of a finger, so no hole cuts into one."""
    return max(12.0, 2.0 * float(t) + 4.0)


def _circle(u_c, v_c, dia) -> np.ndarray:
    """One round hole of `dia` centred on `(u_c, v_c)`, as a closed loop."""
    return np.ascontiguousarray(
        arc_points(np.array([u_c, v_c]), 0.5 * float(dia), 0.0, 2.0 * math.pi, TOL / 4.0)[:-1])


def _stadium(cx, cy, length, width) -> np.ndarray:
    """A stadium - a slot with rounded ends - `length` long along x and `width` wide,
    centred on `(cx, cy)`, as one closed loop."""
    r = 0.5 * float(width)
    a = 0.5 * float(length) - r
    right = arc_points(np.array([cx + a, cy]), r, -0.5 * math.pi, 0.5 * math.pi, TOL / 4.0)[:-1]
    left = arc_points(np.array([cx - a, cy]), r, 0.5 * math.pi, 1.5 * math.pi, TOL / 4.0)[:-1]
    return np.ascontiguousarray(np.vstack([right, left]))


def _notch(mid, width, depth) -> np.ndarray:
    """The finger notch of a short wall as one closed loop: an ellipse `width` wide and
    `depth` high whose centre lies on the bottom edge at `mid`, so the half above the
    edge comes out of the wall as the half-round bite."""
    unit = arc_points(np.zeros(2), 1.0, 0.0, 2.0 * math.pi, TOL / 4.0)[:-1]
    return np.ascontiguousarray(np.column_stack(
        [mid + 0.5 * float(width) * unit[:, 0], float(depth) * unit[:, 1]]))


def _section(loop) -> mf.CrossSection:
    """The filled area of one closed loop, for the Boolean cuts below."""
    return mf.CrossSection([np.ascontiguousarray(np.asarray(loop, dtype=float))],
                           mf.FillRule.NonZero)


def _one_loop(whole: mf.CrossSection) -> np.ndarray:
    """The largest loop of a Boolean result, as one closed loop."""
    loops = [np.asarray(q, dtype=float) for q in whole.to_polygons() if len(q) >= 3]
    if not loops:
        raise ValueError(tr("The cut came out empty: the sizes are too small."))
    return max(loops, key=lambda q: abs(polygon_area(q)))


def _boolean(loop, others, op) -> np.ndarray:
    """`loop` with every closed loop of `others` added to it or cut from it."""
    whole = _section(loop)
    for q in others:
        whole = mf.CrossSection.batch_boolean([whole, _section(q)], op)
    return _one_loop(whole)


def _trim_bottom(loop) -> np.ndarray:
    """The wall outline with everything below its nominal bottom edge cut away: the
    fingers that reached down into the bottom of the box go with it, because the cover
    has no bottom - the walls end in a clean edge on the table."""
    pts = np.asarray(loop, dtype=float)
    a = float(pts[:, 0].min()) - 1.0
    b = float(pts[:, 0].max()) + 1.0
    top = float(pts[:, 1].max()) + 1.0
    room = np.array([[a, 0.0], [b, 0.0], [b, top], [a, top]], dtype=float)
    return _boolean(loop, [room], mf.OpType.Intersect)


def _region(outline, inset) -> np.ndarray:
    """The contour `outline` shrunk by `inset`, as one loop: the room for the pattern.

    The inset is the margin, which is more than the depth of a finger, so every hole
    stays clear of the edges, of the teeth of the joints and of the notch as well.
    """
    room = cam.offset_loop(np.asarray(outline, dtype=float), -float(inset))
    if not room:
        raise ValueError(tr("The wall is too small for a margin of {m:g} mm: make the box "
                            "bigger.").format(m=float(inset)))
    return max(room, key=lambda q: abs(polygon_area(q)))


def _rect(x0, y0, x1, y1) -> np.ndarray:
    """A rectangle as a closed loop, counter-clockwise."""
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)


def _clear_of_edge(holes, outline, margin) -> list:
    """The holes that keep the margin from every edge of the wall.

    The offset of the contour can fold where a notch curves harder than the margin -
    the radius of the sides of the notch is less than the margin - and a cell that
    grows over such a fold would stand closer to the notch than it should; measuring
    the distance to the outline keeps every hole honest."""
    keep = []
    for q in holes:
        p = np.asarray(q, dtype=float)
        if all(cam._edge_distance(outline, r) >= margin - 0.1 for r in p):
            keep.append(q)
    return keep


def _wall_holes(outline, margin, pattern, size, web, seed, word, letters, box=None) -> list:
    """The holes of one wall: the pattern inside the margin, or nothing for "none".

    The repeating patterns stand on the room the wall leaves - the contour shrunk by
    the margin - and only the holes that keep the margin from the outline stay. The
    word stands in the rectangle `box`, which the wall leaves beside the notch and
    the finger joints, so the letters stay whole above it."""
    if pattern == "none":
        return []
    if pattern == "word":
        region = _rect(*box)
    else:
        region = _region(outline, margin)
    holes = _pattern_holes(region, pattern, size, web, seed, word, letters)
    if pattern != "word":
        holes = _clear_of_edge(holes, outline, margin)
    if not holes:
        raise ValueError(tr("The {pattern} pattern leaves no hole in a wall: make the holes "
                            "smaller or the cover bigger.").format(pattern=pattern))
    return holes


def _place_rows(parts, gap=GAP, row_max=ROW_MAX):
    """Flat parts laid out in rows with their bottom left at the origin, the way
    `napkin_holder._place` lays them out but in rows: every part is `(outline, holes)`
    and comes back placed, plus the width and the height of the layout. A row holds
    parts until `row_max` - or until the widest part - is full, then the next part
    starts a new row below."""
    widest = 0.0
    boxes = []
    for outline, holes in parts:
        loops = [np.asarray(outline, dtype=float)]
        loops += [np.asarray(q, dtype=float) for q in holes]
        pts = np.vstack(loops)
        lo = pts.min(axis=0)
        widest = max(widest, float(pts[:, 0].max() - float(lo[0])))
        boxes.append((loops, lo))
    limit = max(float(row_max), widest)
    cut = []
    x = y = 0.0
    row_h = 0.0
    w = 0.0
    for loops, lo in boxes:
        pts = np.vstack(loops)
        pw = float(pts[:, 0].max() - float(lo[0]))
        ph = float(pts[:, 1].max() - float(lo[1]))
        if x > 0.0 and x + pw > limit:
            x = 0.0
            y += row_h + float(gap)
            row_h = 0.0
        shift = np.array([x - float(lo[0]), y - float(lo[1])], dtype=float)
        for q in loops:
            cut.append(np.ascontiguousarray(q + shift))
        x += pw + float(gap)
        row_h = max(row_h, ph)
        w = max(w, x - float(gap))
    return cut, (w, y + row_h)


def _check(box_w, box_d, box_h, play, t, pattern, size, word):
    """The numbers of a tissue box cover as they are used further on, or a ValueError
    that says what is wrong with them."""
    box_w, box_d, box_h = float(box_w), float(box_d), float(box_h)
    play, t = float(play), float(t)
    if not BOX_MIN <= box_w <= BOX_MAX:
        raise ValueError(tr("The width of a tissue box is between {lo:g} and {hi:g} mm.")
                         .format(lo=BOX_MIN, hi=BOX_MAX))
    if not BOX_MIN <= box_d <= BOX_MAX:
        raise ValueError(tr("The depth of a tissue box is between {lo:g} and {hi:g} mm.")
                         .format(lo=BOX_MIN, hi=BOX_MAX))
    if not HEIGHT_MIN <= box_h <= HEIGHT_MAX:
        raise ValueError(tr("The height of a tissue box is between {lo:g} and {hi:g} mm.")
                         .format(lo=HEIGHT_MIN, hi=HEIGHT_MAX))
    if not PLAY_MIN <= play <= PLAY_MAX:
        raise ValueError(tr("The play is between {lo:g} and {hi:g} mm.")
                         .format(lo=PLAY_MIN, hi=PLAY_MAX))
    if not T_MIN <= t <= T_MAX:
        raise ValueError(tr("The sheet of a tissue box cover is between {lo:g} and {hi:g} mm "
                            "thick.").format(lo=T_MIN, hi=T_MAX))
    size = float(size)
    if not SIZE_MIN <= size <= SIZE_MAX:
        raise ValueError(tr("The size of a hole is between {lo:g} and {hi:g} mm.")
                         .format(lo=SIZE_MIN, hi=SIZE_MAX))
    pattern = str(pattern or "hex").strip().lower()
    if pattern not in PATTERNS:
        raise ValueError(tr("That pattern of openings is unknown."))
    if pattern == "word" and not str(word or "").strip():
        raise ValueError(tr("A word pattern needs a word: type one in the Word field."))
    return box_w, box_d, box_h, play, t, size, pattern


def tissue_box(box_w=240.0, box_d=120.0, box_h=90.0, play=3.0, t=3.0, slot_w=30.0,
               slot_l=None, round_top=False, pattern="hex", size=12.0, web=3.0,
               seed=1, word="", notch=True, kerf=0.0, letters=None) -> dict:
    """A tissue box cover for the laser: the flat parts and the cover in 3D, from one
    sheet.

    `box_w`, `box_d` and `box_h` are the width, the depth and the height of the box of
    tissues the cover goes over in millimetres - 240 × 120 × 90 is the common flat box
    - and `play` is the room it leaves on every side and on top, so the cover slides
    over the box. `t` is the sheet thickness. The top carries a slot of `slot_w` wide
    and `slot_l` long (None takes 55 % of the inner width), a stadium with rounded ends
    along the long side of the box; `round_top` takes a round opening of half the inner
    depth instead, for the cube boxes.

    `pattern` is one of `PATTERNS` - the patterns of the lantern plus "none" - with
    `size` the size of a hole, `web` the material between two holes and `seed` the draw
    of the Voronoi cells; `word` is the text of the word pattern and `letters` a callable
    that gives its loops, for tests and other fonts. `notch` cuts the finger notch into
    the bottom edge of both short walls and `kerf` compensates the cut gap of the laser,
    only in the finger joints.

    The result holds `"parts"` - the five parts with their name and the loops to cut,
    the outline first and then the holes - `"panels"` the five panels of `boxgen` in the
    place they stand when the cover is on the box, `"cut"` the flat parts laid out in
    rows, `"size"` the outer (w, d, h) of the cover and `"note"` a short word about it.
    """
    box_w, box_d, box_h, play, t, size, pattern = _check(
        box_w, box_d, box_h, play, t, pattern, size, word)
    web, seed = float(web), int(seed)
    iw, id_, ih = box_w + 2.0 * play, box_d + 2.0 * play, box_h + play
    margin = _margin(t)
    # the slot in the top: a stadium along the long side, or a round opening
    slot_w = float(slot_w)
    if round_top:
        if ROUND_FRAC * id_ < 2.0 * margin:
            raise ValueError(tr("The round opening is too big for the top: make the box "
                                "deeper."))
        slot = _circle(0.5 * iw, 0.5 * id_, ROUND_FRAC * id_)
    else:
        w_hi = min(SLOT_W_FRAC * id_, id_ - 2.0 * margin)
        if not SLOT_W_MIN <= slot_w <= w_hi:
            raise ValueError(tr("The width of the slot is between {lo:g} mm and {hi:g} mm.")
                             .format(lo=SLOT_W_MIN, hi=w_hi))
        slot_l = SLOT_L_FRAC * iw if slot_l is None else float(slot_l)
        if slot_l < slot_w or slot_l > iw - 2.0 * margin:
            raise ValueError(tr("The length of the slot is between {lo:g} mm and {hi:g} mm.")
                             .format(lo=slot_w, hi=iw - 2.0 * margin))
        slot = _stadium(0.5 * iw, 0.5 * id_, slot_l, slot_w)
    # the sleeve of a box with a fixed lid, without its bottom: the cover slides down
    # over the box and stands on its open edge. `box_panels` gives the panels front,
    # back, left, right and lid in that order, so the bottom is the first one away
    panels = box_panels(iw, id_, ih, t, lid="closed", kerf=kerf)
    panels.pop(0)
    long_walls = (0, 1) if iw >= id_ else (2, 3)
    short_walls = (2, 3) if iw >= id_ else (0, 1)
    made = []
    wall_h = ih + t                                # the walls end at the top of the lid
    for i, p in enumerate(panels):
        # the lid keeps its outline: the fingers of its edges are the joint with the
        # walls; only the walls lose the fingers that reached into the bottom
        outline = (np.asarray(p.points, dtype=float) if i == 4
                   else _trim_bottom(p.points))
        holes = []
        if i == 4:                                 # the lid carries only the slot
            holes.append(slot)
        else:
            if i in short_walls and notch:
                lo, hi = float(outline[:, 0].min()), float(outline[:, 0].max())
                outline = _boolean(outline, [_notch(0.5 * (lo + hi), NOTCH_W, NOTCH_DEPTH)],
                                   mf.OpType.Subtract)
            length = iw if i in (0, 1) else id_ + 2.0 * t
            y0 = (NOTCH_DEPTH + margin) if (i in short_walls and notch) else margin
            box = (margin + t, y0, length - margin - t, wall_h - margin - t)
            holes += _wall_holes(outline, margin, pattern, size, web, seed, word, letters,
                                 box)
        made.append([p, outline, holes])
    # the parts, the top first and then the walls, and the panels a step down, so the
    # open bottom edge of the cover stands on z = 0
    order = sorted(range(len(made)), key=lambda i: 0 if i == 4 else 1)
    parts, placed = [], []
    for i in order:
        p, outline, holes = made[i]
        if i == 4:
            name = tr("Top")
        elif i in long_walls:
            name = tr("Long wall")
        else:
            name = tr("Short wall")
        parts.append({"name": name,
                      "cut": [np.asarray(outline, dtype=float).copy()]
                             + [np.asarray(q, dtype=float).copy() for q in holes]})
        placed.append((outline, holes))
    panels = []
    for k, i in enumerate(order):
        p, outline, holes = made[i]
        M = np.array(p.matrix(), dtype=float)
        M[2, 3] -= t
        panels.append(HoledPanel(parts[k]["name"],
                                 VPath(np.ascontiguousarray(outline, dtype=float), True,
                                       filled=True),
                                 M, t, p.edges, holes))
    cut, whole = _place_rows(placed)
    return {"parts": parts, "panels": panels, "cut": cut,
            "size": (iw + 2.0 * t, id_ + 2.0 * t, ih + t),
            "note": _note(round_top, notch)}


def _note(round_top, notch) -> str:
    """The line under the preview: how the cover goes on, with the opening it has and the
    notch only when it has one."""
    if round_top and notch:
        return tr("The cover slides down over the box: open at the bottom, with the round "
                  "opening in the top and the finger notch to lift it off.")
    if round_top:
        return tr("The cover slides down over the box: open at the bottom, with the round "
                  "opening in the top.")
    if notch:
        return tr("The cover slides down over the box: open at the bottom, with the slot in "
                  "the top and the finger notch to lift it off.")
    return tr("The cover slides down over the box: open at the bottom, with the slot in the "
              "top.")