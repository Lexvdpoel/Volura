"""Wine racks: a rack for bottles that lie down, cut on the laser or milled.

No Qt in this file. It gives the rack as the flat parts to cut from sheet, as boxgen
panels for the 3D preview and as the layout on the worksheet, so it can be tested on its
own and reused by the worksheet.

A **wine rack** holds bottles that lie down with their neck out. Every row is a pair of
boards: a **front board** with a hole for the neck of every bottle and a **back board**
with a hole for its body, the two `gap` apart, and two **side panels** hold the boards.
The bottle lies level: the shoulder of the bottle rests against the front board and its
neck sticks through the hole, so the bottle cannot roll and the cork stays wet, which it
only does when the bottle lies down. The hole of the front board is `neck_d + 4` across -
the neck of a standard bottle is about 30 mm under its lip - and the one of the back board
`body_d + 4`, both centred in the board and in line with each other. The back board stands
`0.6 × body_len` behind the front one, so it holds the body well behind its shoulder and
the bottle cannot tip.

The boards are tenoned into the side panels: every board carries finger tabs on its two
short ends that pass through a slot of the side panel and come out flush with its outer
face, and the side panel has a slot at every board position - a through mortise, `fit`
wider than the tab in both directions. With `top` the rack gets a **top plate**: a shelf
that lies in the fingers of the top edge of the side panels, so the sides stand a sheet
thickness higher to carry it. With `wall` the back boards of the top row get two **keyhole**
holes, to hang the rack on the wall.

What goes wrong is a `ValueError` with a word the user can act on: too few or too many
bottles, a bottle too thin or too fat, a neck as wide as its body, a sheet too thick, or a
rack too wide or too tall for a sheet.
"""
from __future__ import annotations

import math

import numpy as np

from . import boxgen, egg_crate
from .i18n import tr
from .vector2d import TOL, VPath, arc_points

#: the fewest and the most bottles across the width of a rack
COL_MIN = 1
COL_MAX = 12
#: the fewest and the most rows of bottles
ROW_MIN = 1
ROW_MAX = 8
#: mm, the body of a bottle may not be thinner or fatter than this
BODY_MIN = 50.0
BODY_MAX = 120.0
#: mm, the neck of a bottle may not be thinner or fatter than this
NECK_MIN = 20.0
NECK_MAX = 45.0
#: mm, the neck may not come closer to the body of a bottle than this
NECK_ROOM = 20.0
#: mm, the length to the shoulder of a bottle may not be shorter or longer than this
BODY_LEN_MIN = 100.0
BODY_LEN_MAX = 500.0
#: mm, the sheet may not be thinner or thicker than this
T_MIN = 3.0
T_MAX = 18.0
#: mm, a rack may not be wider or taller than this
MAX_W = 1200.0
MAX_H = 1500.0

#: mm, the room a hole keeps around a bottle, so the board rests on the shoulder
HOLE_ROOM = 4.0
#: mm, the distance from one hole to the next, beyond the body of a bottle
PITCH_EXTRA = 12.0
#: mm, the material a board keeps at its two ends
MARGIN = 20.0
#: mm, the material a board keeps above and below its holes
BAND_EXTRA = 30.0
#: the gap between the two boards of a row, as a fraction of the length to the shoulder
GAP_FACTOR = 0.6

#: mm, the circle of a keyhole: the head of the screw goes through it
KEYHOLE_D = 8.0
#: mm, the slot of a keyhole: the shank of the screw runs in it
KEYHOLE_W = 4.5
#: mm, from the middle of the circle of a keyhole to the top of its slot
KEYHOLE_L = 14.0

#: mm between two parts on the worksheet
CUT_GAP = 5.0
#: the parts per row of the layout on the worksheet
CUT_ROW = 4

#: the names of the parts, as the 3D model shows them
PANEL_LABELS = {"front": tr("Front board"), "back": tr("Back board"), "side": tr("Side"),
                "top": tr("Top")}


# --------------------------------------------------------------------------
#  the joint
# --------------------------------------------------------------------------

def _finger_spans(length, finger_w, ends="slot") -> list:
    """The spans of the fingers of a joint, as (start, end) pairs along the edge.

    The numbers `boxgen.finger_edge` cuts into that edge: an odd number of cells, so both
    ends of the joint are equal, and with `ends = "slot"` the fingers stand on the odd
    cells, so the corners of the panel keep their material and the fingers of two boards
    that stand above each other never run together. The set of spans is the same from
    either end of the edge, so the fingers of a board and the slots of the side panel line
    up whichever end they are measured from.
    """
    L = abs(float(length))
    if L <= 0.0:
        return []
    n = boxgen.finger_count(L, abs(float(finger_w)))
    step = L / float(n)
    first = 0 if str(ends or "tooth").strip().lower() != "slot" else 1
    return [(i * step, (i + 1) * step) for i in range(first, n, 2)]


def _cuts(p0, p1, into, spans, depth) -> list:
    """The points of an edge from `p0` to `p1` with the `spans` cut out of it.

    A span is a (start, end) pair along the edge, measured from `p0`; the cut runs from
    the edge `depth` into the panel, against `into` (a unit vector), and back. The corners
    of the edge are not in the list: the caller puts them around it.
    """
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    d = p1 - p0
    L = float(np.hypot(*d))
    if L <= 1e-12:
        return []
    u = d / L
    nrm = np.asarray(into, dtype=float)
    out: list = []
    for a, b in sorted(spans):
        a, b = max(0.0, float(a)), min(L, float(b))
        if b - a <= 1e-12:
            continue
        out += [p0 + a * u, p0 + a * u + depth * nrm, p0 + b * u + depth * nrm, p0 + b * u]
    return out


def _board_outline(width, height, t, finger_w) -> np.ndarray:
    """The closed contour of one board: a rectangle with finger tabs on its short ends.

    The tabs reach `t` - the thickness of the side panel they pass through - on the cells
    `boxgen.finger_edge` marks as fingers, and the corners of the board keep their
    material. The contour is the same for the front and the back board of a row.
    """
    def spec(x):
        return (boxgen.MALE, height, np.array([x, 0.0]), np.array([x, height]), "slot")

    pts, _kinds = boxgen._rect_outline(width, height,
                                       [None, spec(width), None, spec(0.0)],
                                       t, finger_w, 0.0)
    return pts


def _side_outline(depth, height, front, back, slot_depth, t, finger_w, top=False) -> np.ndarray:
    """The closed contour of one side panel, as it is cut from the sheet.

    A rectangle `depth` deep and `height` tall. At its front edge every finger tab of a
    front board gets a slot and at its back edge every one of a back board: a slot runs
    from the edge of the panel `slot_depth` in and is `fit` taller than the tab, so the tab
    passes through the panel and comes out flush with its outer face. The top edge carries
    the recesses of the fingers of the top plate, `t` deep, when there is one.
    """
    d, h = float(depth), float(height)
    pts: list = [(0.0, 0.0), (d, 0.0)]
    pts += _cuts((d, 0.0), (d, h), (-1.0, 0.0), back, slot_depth)
    if top:
        line = boxgen.finger_edge(d, t, finger_w, False, 0.0, "tooth")
        pts += boxgen._toothed(np.array([d, h]), np.array([0.0, h]), np.array([0.0, -1.0]),
                               np.array([0.0, h]), np.array([d, h]), boxgen.FEMALE, line, t)
    else:
        pts += [(0.0, h)]
    # the front edge is walked from the top down, so its slots are measured from the top
    front_cuts = [(h - b, h - a) for (a, b) in front]
    pts += _cuts((0.0, h), (0.0, 0.0), (1.0, 0.0), front_cuts, slot_depth)
    return boxgen._clean(np.asarray(pts, dtype=float))


def _plate_outline(width, depth, t, finger_w) -> np.ndarray:
    """The closed contour of the top plate: a rectangle with finger tabs on its short ends.

    The tabs reach `t` into the recesses of the top edge of the side panels, so the plate
    lies flush with the top of the rack and its upper face is the shelf.
    """
    def spec(x):
        return (boxgen.MALE, depth, np.array([x, 0.0]), np.array([x, depth]), "tooth")

    pts, _kinds = boxgen._rect_outline(width, depth,
                                       [None, spec(width), None, spec(0.0)],
                                       t, finger_w, 0.0)
    return pts


# --------------------------------------------------------------------------
#  the holes
# --------------------------------------------------------------------------

def _hole_centres(width, height, cols, pitch) -> list:
    """The (u, v) of every hole of a board: `cols` holes `pitch` apart, centred in it."""
    first = 0.5 * (float(width) - (cols - 1) * float(pitch))
    return [(first + k * float(pitch), 0.5 * float(height)) for k in range(int(cols))]


def _circles(centres, dia) -> list:
    """The loops of the holes of a board: one round hole of `dia` at every centre."""
    return [loop for (u, v) in centres for loop in boxgen._hole_circle(u, v, dia)]


def _keyholes(width, height) -> list:
    """The two keyholes of the back board of the top row, in the margin at its ends.

    A keyhole is a circle for the head of the screw with a slot up from it: the screw goes
    through the circle, the rack slides down and the shank of the screw stands in the
    slot. They sit in the margin of the board, beside the holes of the bottles.
    """
    out = []
    for u in (0.5 * MARGIN, float(width) - 0.5 * MARGIN):
        r = 0.5 * KEYHOLE_D
        hw = 0.5 * KEYHOLE_W
        v = 0.5 * float(height)
        # the circle from where the slot leaves it on the left, round the bottom, to where
        # the slot leaves it on the right
        beta = math.acos(min(1.0, hw / r))
        arc = arc_points(np.array([u, v]), r, math.pi - beta, beta + 2.0 * math.pi, TOL / 4.0)
        pts = np.vstack([arc, np.array([[u + hw, v + KEYHOLE_L], [u - hw, v + KEYHOLE_L]])])
        out.append(np.ascontiguousarray(pts))
    return out


# --------------------------------------------------------------------------
#  the rack
# --------------------------------------------------------------------------

def wine_rack(cols=4, rows=3, body_d=80.0, neck_d=32.0, body_len=210.0, t=6.0, fit=0.1,
              top=False, wall=False) -> dict:
    """The rack for `cols` by `rows` bottles that lie down, for the laser or the mill.

    `body_d` is the diameter of the body of a bottle in millimetres (a standard 75 cl
    bottle is 73 to 78 mm), `neck_d` the diameter of its neck under the lip, `body_len` the
    length from the neck to its shoulder, `t` the thickness of the sheet and `fit` the room
    on a slot. `top` puts a shelf on the sides, `wall` two keyholes in the back boards of
    the top row to hang the rack on the wall.

    Every row is a full board height above the row below it, the boards are `0.6 ×
    body_len` apart and the two side panels hold all of them. The result is
    `{"panels", "parts", "cut", "size", "bottles"}`:

    - "panels": the parts as boxgen panels, in their place in the rack - the front boards
      and the back boards row by row, the two side panels and, with `top`, the top plate -
      for the 3D preview;
    - "parts": the same parts flat, laid out on the worksheet, with the name of every part,
      its contour and its holes;
    - "cut": every loop of that layout, so a worksheet can put it on the cut layer;
    - "size": the (width, depth, height) of the rack in millimetres;
    - "bottles": how many bottles it holds, `cols × rows`.
    """
    cols, rows = int(cols), int(rows)
    body_d, neck_d = float(body_d), float(neck_d)
    body_len, t = float(body_len), float(t)
    fit = max(0.0, float(fit))
    top, wall = bool(top), bool(wall)
    if not COL_MIN <= cols <= COL_MAX:
        raise ValueError(tr("A wine rack holds between {lo} and {hi} bottles across.")
                         .format(lo=COL_MIN, hi=COL_MAX))
    if not ROW_MIN <= rows <= ROW_MAX:
        raise ValueError(tr("A wine rack holds between {lo} and {hi} rows of bottles.")
                         .format(lo=ROW_MIN, hi=ROW_MAX))
    if not BODY_MIN <= body_d <= BODY_MAX:
        raise ValueError(tr("The body of a bottle is between {lo} and {hi} mm across.")
                         .format(lo=f"{BODY_MIN:g}", hi=f"{BODY_MAX:g}"))
    if not NECK_MIN <= neck_d <= NECK_MAX:
        raise ValueError(tr("The neck of a bottle is between {lo} and {hi} mm across.")
                         .format(lo=f"{NECK_MIN:g}", hi=f"{NECK_MAX:g}"))
    if neck_d >= body_d - NECK_ROOM:
        raise ValueError(tr("The neck of a bottle must be at least {room} mm smaller than "
                            "its body.").format(room=f"{NECK_ROOM:g}"))
    if not T_MIN <= t <= T_MAX:
        raise ValueError(tr("The sheet is between {lo} and {hi} mm thick.")
                         .format(lo=f"{T_MIN:g}", hi=f"{T_MAX:g}"))

    pitch = body_d + PITCH_EXTRA
    width = cols * pitch + 2.0 * MARGIN              # the boards between the side panels
    height = body_d + BAND_EXTRA                     # one row of bottles
    gap = GAP_FACTOR * body_len                      # the two boards of a row
    depth = gap + 2.0 * t                            # the side panels reach over both
    side_h = rows * height + (t if top else 0.0)     # the side panels hold every row
    if width + 2.0 * t > MAX_W:
        raise ValueError(tr("That rack would be {w} mm wide: a rack is at most {max} mm wide.")
                         .format(w=f"{width + 2.0 * t:g}", max=f"{MAX_W:g}"))
    if side_h > MAX_H:
        raise ValueError(tr("That rack would be {h} mm tall: a rack is at most {max} mm tall.")
                         .format(h=f"{side_h:g}", max=f"{MAX_H:g}"))

    finger_w = boxgen.FINGER_FACTOR * t
    tabs = _finger_spans(height, finger_w, "slot")   # the fingers on the ends of a board
    # a slot of the side panel is a finger wider and runs past the tab, so the tab comes
    # out flush with the outer face of the side panel
    slots = [(a - 0.5 * fit, b + 0.5 * fit) for (a, b) in tabs]
    front_slots = [(z0 + k * height, z1 + k * height) for k in range(rows)
                   for (z0, z1) in slots]
    back_slots = list(front_slots)

    neck_hole = neck_d + HOLE_ROOM
    body_hole = body_d + HOLE_ROOM
    centres = _hole_centres(width, height, cols, pitch)
    front_loop = _board_outline(width, height, t, finger_w)
    side_loop = _side_outline(depth, side_h, front_slots, back_slots, t + fit, t, finger_w,
                              top)

    panels = []
    for k in range(rows):
        z = k * height
        panels.append(boxgen.HoledPanel(PANEL_LABELS["front"],
                                        VPath(front_loop, True, filled=True),
                                        boxgen._matrix(boxgen.X, boxgen.Z, -boxgen.Y,
                                                       (0.0, t, z)), t, {},
                                        _circles(centres, neck_hole)))
        back_holes = _circles(centres, body_hole)
        if wall and k == rows - 1:
            back_holes += _keyholes(width, height)
        panels.append(boxgen.HoledPanel(PANEL_LABELS["back"],
                                        VPath(front_loop, True, filled=True),
                                        boxgen._matrix(boxgen.X, boxgen.Z, -boxgen.Y,
                                                       (0.0, depth, z)), t, {}, back_holes))
    panels.append(boxgen.Panel(PANEL_LABELS["side"],
                               VPath(side_loop, True, filled=True),
                               boxgen._matrix(boxgen.Y, boxgen.Z, boxgen.X,
                                              (-t, 0.0, 0.0)), t, {}))
    panels.append(boxgen.Panel(PANEL_LABELS["side"],
                               VPath(side_loop, True, filled=True),
                               boxgen._matrix(boxgen.Y, boxgen.Z, boxgen.X,
                                              (width, 0.0, 0.0)), t, {}))
    if top:
        panels.append(boxgen.Panel(PANEL_LABELS["top"],
                                   VPath(_plate_outline(width, depth, t, finger_w),
                                         True, filled=True),
                                   boxgen._matrix(boxgen.X, boxgen.Y, boxgen.Z,
                                                  (0.0, 0.0, rows * height)), t, {}))

    # the flat parts, laid out in rows on the worksheet
    flat = [(p.name, np.asarray(p.points, dtype=float),
             [np.asarray(h, dtype=float) for h in getattr(p, "holes", ())]) for p in panels]
    boxes = [(q.min(axis=0), q.max(axis=0)) for _name, q, _holes in flat]
    cut, parts = [], []
    for (name, loop, holes), shift in zip(flat, egg_crate._arrange(boxes, CUT_GAP,
                                                                   per_row=CUT_ROW)):
        part = {"name": name,
                "loop": np.ascontiguousarray(loop + shift),
                "holes": [np.ascontiguousarray(q + shift) for q in holes]}
        parts.append(part)
        cut.append(part["loop"])
        cut += part["holes"]
    return {"panels": panels, "parts": parts, "cut": cut,
            "size": (width + 2.0 * t, depth, side_h), "bottles": cols * rows}