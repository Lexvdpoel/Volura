"""Spice racks: a rack for spice jars that stand up, cut on the laser or milled.

No Qt in this file. It gives the rack as the flat parts to cut from sheet, as boxgen
panels for the 3D preview and as the layout on the worksheet, so it can be tested on its
own and reused by the worksheet.

A **spice rack** holds spice jars that stand up on shelves: `cols` jars across on every
shelf and `rows` shelves one above the other. The shelf is `jar_d + 6` deep for a jar of
`jar_d` across, the shelves are `jar_h + 15 + t` apart - room to lift a jar over the rail -
and two **side panels** hold them. In front of every shelf stands a **rail**, `rail` high,
tenoned into the side panels like the shelf itself, so a jar cannot slide off the front.
The shelves and the rails are tenoned through the side panels exactly like the boards of
a wine rack: finger tabs on the short ends that pass through a mortise `fit` wider and
come out flush with the outer face of the side. The side panels are `shelf_depth + 2t`
deep - the rail in front, the shelf behind it and a sheet of material at the back that
keeps the panel in one piece - and stand a sheet thickness taller than the bottom shelf,
so no corner of a panel falls out.

With style `"step"` every higher shelf sits `jar_d / 2` further back than the one below
it, so the side panel is a staircase and the jars behind show their labels. With `wall`
the rack gets a **back board** behind the top shelf with two **keyholes**, to hang it on
the wall; without it the rack stands free and the back stays open.

What goes wrong is a `ValueError` with a word the user can act on: too few or too many
jars, a jar too small or too fat, a rail too high, a sheet too thick, an unknown style, or
a rack too wide for a sheet.
"""
from __future__ import annotations

import numpy as np

from . import boxgen, egg_crate, wine_rack
from .i18n import tr
from .vector2d import VPath

#: the fewest and the most jars across the width of a rack
COL_MIN = 1
COL_MAX = 12
#: the fewest and the most shelves
ROW_MIN = 1
ROW_MAX = 6
#: mm, the diameter of a jar may not be thinner or fatter than this
JAR_D_MIN = 25.0
JAR_D_MAX = 100.0
#: mm, the height of a jar may not be shorter or taller than this
JAR_H_MIN = 40.0
JAR_H_MAX = 200.0
#: mm, the sheet may not be thinner or thicker than this
T_MIN = 3.0
T_MAX = 19.0
#: mm, the rail may not be lower than this
RAIL_MIN = 10.0
#: mm, a rack may not be wider than this
MAX_W = 900.0

#: mm, the room a jar keeps across, so the jars do not touch
JAR_ROOM = 4.0
#: mm, the room a jar keeps in depth, so the shelf does not stick out
DEPTH_ROOM = 6.0
#: mm above a jar beyond the height of the rail: a jar comes off its shelf by being
#: lifted over the rail, so the shelf above stands rail + LIFT_ROOM higher than the jar
LIFT_ROOM = 10.0

#: the styles of a rack: every shelf in line, or every one a step further back
STYLES = ("straight", "step")

#: mm between two parts on the worksheet
CUT_GAP = 5.0
#: the parts per row of the layout on the worksheet
CUT_ROW = 4

class _Labels:
    """The names of the parts, as the 3D model shows them - translated when they are
    asked for, so they follow the language the user picks after start-up."""

    _TEXT = {"shelf": lambda: tr("Shelf"), "rail": lambda: tr("Rail"),
             "side": lambda: tr("Side"), "back": lambda: tr("Back")}

    def __getitem__(self, kind) -> str:
        return self._TEXT[kind]()

    def keys(self):
        return self._TEXT.keys()


#: the names of the parts, as the 3D model shows them
PANEL_LABELS = _Labels()


# --------------------------------------------------------------------------
#  the side panel
# --------------------------------------------------------------------------

def _back_slots(back_h, finger_w, fit, z_bottom, v_seg) -> list:
    """The slots of the back board in the back edge of a side panel.

    The back board is tenoned like the shelves and the rails: its finger tabs pass
    through a mortise `fit` wider in the back edge of the side panel. The spans come back
    measured from `v_seg`, the bottom of the back edge segment they are cut into.
    """
    tabs = wine_rack._finger_spans(back_h, finger_w, "slot")
    return [(float(z_bottom) + a - float(v_seg) - 0.5 * fit,
             float(z_bottom) + b - float(v_seg) + 0.5 * fit) for (a, b) in tabs]


def _side_outline(depth, height, rows, pitch, step, t, fit, rail, shelf_depth,
                  back_slots=()) -> np.ndarray:
    """The closed contour of one side panel, as it is cut from the sheet.

    The panel stands `depth` deep at the bottom and `height` tall. The bottom shelf is a
    sheet thickness above the bottom edge, so its mortise is a hole of its own and no
    corner of the panel falls out. At every shelf the front edge carries the mortise of
    the rail and of the shelf: the rail is flush with the front of the panel and its
    mortise is a notch open at that edge, the shelf sits a sheet behind it and its mortise
    is a hole; the two meet at the plane of their shared face and together they are one
    mortise. The sheet of material behind the shelf keeps the panel in one piece. With
    `step` every higher shelf sits a step further back, so front and back edge of the
    panel are a staircase. The back edge carries the slots of the back board at the top
    level, when there is a back board.
    """
    d, h = float(depth), float(height)
    pts: list = [(0.0, 0.0), (d, 0.0)]
    # the back edge, a staircase up: level k of the panel spans one pitch above the
    # bottom of shelf k, and its back edge is `k * step` behind the one below it
    for k in range(rows):
        v_top = h if k == rows - 1 else t + (k + 1) * pitch
        if k == rows - 1 and back_slots:
            v_bot = 0.0 if rows == 1 else t + (rows - 1) * pitch
            pts += wine_rack._cuts((d + (rows - 1) * step, v_bot),
                                   (d + (rows - 1) * step, v_top), (-1.0, 0.0),
                                   back_slots, t + fit)
        pts.append((d + k * step, v_top))
        if k < rows - 1:
            pts.append((d + (k + 1) * step, v_top))
    # the top edge, from the back of the top step to its front
    pts.append(((rows - 1) * step, h))
    # the front edge, walked from the top down: every shelf brings its rail and its
    # mortise, the rail flush with the front edge of its level
    for k in range(rows - 1, -1, -1):
        zk = t + k * pitch                             # the bottom of shelf k
        u = k * step                                   # the front of level k
        vs = zk + t                                    # the plane of the rail and the shelf
        vb = vs + rail + 0.5 * fit                     # the top of the rail mortise
        vc = zk - 0.5 * fit                            # the bottom of the shelf mortise
        ha = t - 0.5 * fit                             # the front of the shelf mortise
        hb = t + shelf_depth + 0.5 * fit               # the back of the shelf mortise
        pts += [(u, vb), (u + t + fit, vb), (u + t + fit, vs), (u + hb, vs),
                (u + hb, vc), (u + ha, vc), (u + ha, vs), (u, vs)]
        if k > 0:
            pts += [(u, zk), (u - step, zk)]
    return boxgen._clean(np.asarray(pts, dtype=float))


# --------------------------------------------------------------------------
#  the rack
# --------------------------------------------------------------------------

def spice_rack(cols=5, rows=3, jar_d=50.0, jar_h=100.0, t=6.0, rail=25.0, style="straight",
               wall=False, fit=0.1) -> dict:
    """The rack for `cols` by `rows` spice jars that stand up, for the laser or the mill.

    `jar_d` is the diameter of a jar in millimetres, `jar_h` its height, `t` the thickness
    of the sheet, `rail` the height of the rail in front of every shelf and `fit` the room
    on a mortise. `style` is `"straight"` or `"step"`: with the one every shelf is in line,
    with the other every higher shelf sits `jar_d / 2` further back, so the jars behind
    show their labels. `wall` puts a back board behind the top shelf with two keyholes, to
    hang the rack on the wall; without it the rack stands on the counter.

    The result is `{"panels", "parts", "cut", "size", "jars", "note"}`:

    - "panels": the parts as boxgen panels, in their place in the rack - the two side
      panels, the shelf and the rail of every shelf from the bottom up and, with `wall`,
      the back board - for the 3D preview;
    - "parts": the same parts flat, laid out on the worksheet, with the name of every
      part, its contour and its holes;
    - "cut": every loop of that layout, so a worksheet can put it on the cut layer;
    - "size": the (width, depth, height) of the rack in millimetres;
    - "jars": how many jars it holds, `cols × rows`;
    - "note": one line about how the rack stands.
    """
    cols, rows = int(cols), int(rows)
    jar_d, jar_h = float(jar_d), float(jar_h)
    t, rail = float(t), float(rail)
    fit = max(0.0, float(fit))
    wall = bool(wall)
    kind = str(style or "straight").strip().lower()
    if not COL_MIN <= cols <= COL_MAX:
        raise ValueError(tr("A spice rack holds between {lo} and {hi} jars on a shelf.")
                         .format(lo=COL_MIN, hi=COL_MAX))
    if not ROW_MIN <= rows <= ROW_MAX:
        raise ValueError(tr("A spice rack has between {lo} and {hi} shelves.")
                         .format(lo=ROW_MIN, hi=ROW_MAX))
    if not JAR_D_MIN <= jar_d <= JAR_D_MAX:
        raise ValueError(tr("A spice jar is between {lo} and {hi} mm across.")
                         .format(lo=f"{JAR_D_MIN:g}", hi=f"{JAR_D_MAX:g}"))
    if not JAR_H_MIN <= jar_h <= JAR_H_MAX:
        raise ValueError(tr("A spice jar is between {lo} and {hi} mm tall.")
                         .format(lo=f"{JAR_H_MIN:g}", hi=f"{JAR_H_MAX:g}"))
    if not T_MIN <= t <= T_MAX:
        raise ValueError(tr("The sheet is between {lo} and {hi} mm thick.")
                         .format(lo=f"{T_MIN:g}", hi=f"{T_MAX:g}"))
    if not RAIL_MIN <= rail <= 0.5 * jar_h:
        raise ValueError(tr("The rail is between {lo} mm and half the height of a jar: "
                            "at most {hi} mm.").format(lo=f"{RAIL_MIN:g}", hi=f"{0.5 * jar_h:g}"))
    if kind not in STYLES:
        raise ValueError(tr("The style of a spice rack is straight or stepped."))

    pitch = jar_h + rail + LIFT_ROOM + t         # one shelf, with room to lift a jar over
    inner_w = cols * (jar_d + JAR_ROOM)          # the shelves between the side panels
    shelf_depth = jar_d + DEPTH_ROOM             # the shelf of a jar with room around it
    step = 0.5 * jar_d if kind == "step" else 0.0
    depth = shelf_depth + 2.0 * t          # the rail, the shelf, a sheet at the back
    height = rows * pitch + t                    # the plinth and a pitch per shelf
    if inner_w + 2.0 * t > MAX_W:
        raise ValueError(tr("That rack would be {w} mm wide: a rack is at most {max} mm wide.")
                         .format(w=f"{inner_w + 2.0 * t:g}", max=f"{MAX_W:g}"))

    finger_w = boxgen.FINGER_FACTOR * t
    # the back board behind the top shelf: as tall as the jars above it, and never so
    # tall that the slots of its tabs run out of the back edge of the side panels
    back_h = min(jar_h + rail, pitch - 2.0 * t - fit)
    z_back = t + (rows - 1) * pitch + t          # the bottom of the back board
    v_seg = 0.0 if rows == 1 else t + (rows - 1) * pitch
    slots = _back_slots(back_h, finger_w, fit, z_back, v_seg) if wall else ()
    side_loop = _side_outline(depth, height, rows, pitch, step, t, fit, rail, shelf_depth,
                              slots)
    shelf_loop = wine_rack._board_outline(inner_w, shelf_depth, t, finger_w)
    rail_loop = wine_rack._board_outline(inner_w, rail, t, finger_w)
    back_loop = wine_rack._board_outline(inner_w, back_h, t, finger_w)

    panels = []
    for x in (-t, inner_w):
        panels.append(boxgen.Panel(PANEL_LABELS["side"],
                                   VPath(side_loop, True, filled=True),
                                   boxgen._matrix(boxgen.Y, boxgen.Z, boxgen.X,
                                                  (x, 0.0, 0.0)), t, {}))
    for k in range(rows):
        zk = t + k * pitch
        panels.append(boxgen.Panel(PANEL_LABELS["shelf"],
                                   VPath(shelf_loop, True, filled=True),
                                   boxgen._matrix(boxgen.X, boxgen.Y, boxgen.Z,
                                                  (0.0, k * step + t, zk)), t, {}))
        panels.append(boxgen.Panel(PANEL_LABELS["rail"],
                                   VPath(rail_loop, True, filled=True),
                                   boxgen._matrix(boxgen.X, boxgen.Z, -boxgen.Y,
                                                  (0.0, k * step + t, zk + t)), t, {}))
    if wall:
        panels.append(boxgen.HoledPanel(PANEL_LABELS["back"],
                                        VPath(back_loop, True, filled=True),
                                        boxgen._matrix(boxgen.X, boxgen.Z, -boxgen.Y,
                                                       (0.0, (rows - 1) * step + depth,
                                                        z_back)), t, {},
                                        wine_rack._keyholes(inner_w, back_h)))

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
    note = (tr("Hangs on the wall on two screws in the back board") if wall
            else tr("Stands on the counter"))
    return {"panels": panels, "parts": parts, "cut": cut,
            "size": (inner_w + 2.0 * t, (rows - 1) * step + depth, height),
            "jars": cols * rows, "note": note}