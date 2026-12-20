"""Birdhouses: the flat parts of a nesting box for the garden, for the laser or the mill.

No Qt in this file. The house is a plain butt-joint box of six panels — front with the
entrance hole, back with the hanging tab, two sides with the sloping top, a floor with
drain holes and a roof that overhangs — joined with screws or nails and marked with
pilot holes. It reuses the panels of `volura/boxgen.py`, so the parts land on the
worksheet with `panels_to_drawing` and the assembled house shows in the 3D model with
`panels_to_manifolds`, the same way the box with finger joints does.

Millimetres throughout. The world of the assembled house: x across the width, y from the
front to the back, z up from the bottom edge of the walls. The front and back walls run
the full width (`w + 2t`) and the sides sit between them (`d` long), so the room inside
is `w` × `d`. The floor sits between the four walls, recessed 6 mm up from their bottom
edge, so rain that runs down the walls drips off instead of soaking the floor (the
"drip edge"). The back is higher than the front by the rise of the roof,
`d · tan(slope)`, and reaches 60 mm above the roof line as a hanging tab; the roof lies
on the sloping tops of the sides, overhangs the front and is flush at the back against
the tab.

**No perch.** A perch below the entrance hole looks right to people and helps predators:
a woodpecker or a rat hangs on it and reaches into the hole. The hole is the only way
in, and the young fledge by jumping straight down from it.

The entrance hole is sized for the bird: the table below gives the hole diameter, the
inner floor and the height of the hole above the floor for the common garden birds. The
house is not watertight and not draught-free — it is a rough box of the thickness you
cut — but the hole diameter is what decides which bird moves in and which stays out.
"""
from __future__ import annotations

import math
from collections import OrderedDict

import numpy as np

from .boxgen import HoledPanel, Panel, _matrix
from .boxgen import PANEL_LABELS
from .i18n import tr
from .vector2d import TOL, VPath, arc_points

#: the birds of the table, in the order the combo shows them: key -> (label, hole
#: diameter, inner floor (w, d), hole height above the floor top). The robin has no
#: hole: its front is open above half its height.
BIRDS: "OrderedDict[str, tuple]" = OrderedDict([
    ("blue_tit", (tr("Blue tit"), 28.0, (120.0, 120.0), 150.0)),
    ("great_tit", (tr("Great tit"), 32.0, (130.0, 130.0), 160.0)),
    ("sparrow", (tr("House sparrow"), 35.0, (140.0, 140.0), 160.0)),
    ("starling", (tr("Starling"), 45.0, (160.0, 160.0), 200.0)),
    ("robin", (tr("Robin"), 0.0, (120.0, 120.0), 0.0)),
    ("custom", (tr("Custom"), 0.0, (0.0, 0.0), 0.0)),
])

#: the bird the dialog starts at when the settings know none
DEFAULT_BIRD = "great_tit"
#: the hole and the floor a Custom house is drawn at when the dialog knows none (mm)
CUSTOM_HOLE = 32.0
CUSTOM_FLOOR = (130.0, 130.0)
#: the height of the entrance above the floor a Custom house is drawn at (mm)
CUSTOM_HOLE_HEIGHT = 160.0

#: board thickness the house is drawn at when nothing is chosen (mm)
DEFAULT_THICKNESS = 12.0
THICKNESS_MIN, THICKNESS_MAX = 3.0, 25.0
#: the inner floor may not be smaller or larger than this (mm)
FLOOR_MIN, FLOOR_MAX = 80.0, 400.0
#: the roof slope may not be flatter or steeper than this (degrees)
SLOPE_MIN, SLOPE_MAX = 5.0, 40.0

#: how far the roof reaches over the sides and over the front (mm): the side overhang is
#: fixed, the front one is the `roof_overhang` of the dialog (0 to 80, default 30)
ROOF_SIDE_OVERHANG = 15.0
ROOF_OVERHANG_MIN, ROOF_OVERHANG_MAX = 0.0, 80.0
DEFAULT_ROOF_OVERHANG = 30.0
DEFAULT_ROOF_SLOPE = 15.0

#: the floor sits this far up from the bottom edge of the walls, the drip edge (mm)
DRIP = 6.0
#: the hanging tab of the back reaches this far above the roof line (mm), and carries
#: two mounting holes of this diameter, this far apart, centred (mm)
TAB = 60.0
MOUNT_D = 5.0
MOUNT_SPACING = 25.0
#: the drain holes of the floor and the corners cut off it (mm)
DRAIN_D = 6.0
CORNER_CUT = 10.0
#: the finger notch at the bottom front corner of the cleaning door (mm)
NOTCH = 8.0
#: the pivot pilot holes of the door stand this far below the top of their edge and
#: this far in from it (mm)
PIVOT_IN = 10.0
#: mm, the screw that holds the cleaning door shut, above the top of the floor
LOCK_UP = 15.0
#: the pilot holes: this far from the edge they screw through (t / 2), this far apart
#: along the joint, and at least this many per joint
PILOT_PITCH = 60.0
PILOT_MIN = 2
PILOT_D = 3.0
#: the material a hole keeps to the sides of the front and under the roof line (mm)
HOLE_ROOM_SIDE = 15.0
HOLE_ROOM_TOP = 30.0


def _circle(centre, r) -> np.ndarray:
    """One circle as a closed loop of points, the way the worksheet draws it."""
    return np.ascontiguousarray(
        arc_points(np.asarray(centre, dtype=float), float(r), 0.0, 2.0 * math.pi,
                   TOL / 4.0)[:-1])


def _pilot_run(length, pilot_d) -> list[float]:
    """The positions of the pilot holes along a joint of `length` mm.

    At least `PILOT_MIN` per joint, never more often than every `PILOT_PITCH` mm,
    spread evenly over the middle of the joint so the first hole is not on the corner.
    """
    L = float(length)
    n = max(PILOT_MIN, int(math.floor(L / PILOT_PITCH)) + 1)
    return [L * (i + 1) / (n + 1) for i in range(n)]


def birdhouse(bird=DEFAULT_BIRD, t=DEFAULT_THICKNESS, hole=None, floor=None, height=None,
              roof_overhang=DEFAULT_ROOF_OVERHANG, slope=DEFAULT_ROOF_SLOPE,
              drain=True, pilot_d=PILOT_D) -> list[Panel]:
    """The six panels of the birdhouse, each with the matrix that puts it in the house.

    `bird` is a key of `BIRDS`; "custom" takes the hole diameter and the floor from
    `hole` (w × d loop or pair) and `floor`, the others take them from the table. The
    inner floor is `floor` (w × d); the front wall stands `height` above the floor
    (default: the hole height of the bird plus 60, the robin 200) and the back higher
    by the rise of the roof so the roof slopes to the front. `t` is the board
    thickness, `roof_overhang` how far the roof reaches over the front, `slope` the
    degrees of the roof, `drain` the four drain holes in the floor and `pilot_d` the
    diameter of the pilot holes.

    The panels come back in the order front, back, left, right, floor, roof; the front,
    the back and the floor carry their holes as `HoledPanel` holes, and every panel
    carries `position3d`, so `panels_to_manifolds` shows the assembled house with the
    roof tilted by the slope. There is no perch below the entrance hole: perches help
    predators (see the module docstring).

    `ValueError` (translated) for a thickness outside 3..25, a floor under 80 × 80 or
    over 400, a slope outside 5..40 or a hole that does not fit in the front: it needs
    15 mm of wood to its sides and its top at least 30 mm under the roof line.
    """
    t = float(t)
    if not (THICKNESS_MIN <= t <= THICKNESS_MAX):
        raise ValueError(tr("The board thickness must be between {lo:g} and {hi:g} mm.")
                         .format(lo=THICKNESS_MIN, hi=THICKNESS_MAX))
    bird = str(bird or DEFAULT_BIRD)
    if bird not in BIRDS:
        raise ValueError(tr("Unknown bird: choose one of the birds of the list."))
    if bird == "custom":
        hole_d = float(hole if hole is not None else CUSTOM_HOLE)
        fw, fd = (float(v) for v in (floor if floor is not None else CUSTOM_FLOOR))
        hole_h = CUSTOM_HOLE_HEIGHT
    else:
        _label, tab_hole, (fw, fd), hole_h = BIRDS[bird]
        hole_d = float(hole) if hole is not None else tab_hole
        fw, fd = (float(v) for v in (floor if floor is not None else (fw, fd)))
        hole_h = float(hole_h)
    if not (FLOOR_MIN <= fw <= FLOOR_MAX and FLOOR_MIN <= fd <= FLOOR_MAX):
        raise ValueError(tr("The floor must be between {lo:g} × {lo:g} and {hi:g} × {hi:g} mm."
                            .format(lo=FLOOR_MIN, hi=FLOOR_MAX)))
    slope = float(slope)
    if not (SLOPE_MIN <= slope <= SLOPE_MAX):
        raise ValueError(tr("The roof slope must be between {lo:g} and {hi:g} degrees.")
                         .format(lo=SLOPE_MIN, hi=SLOPE_MAX))
    oh = float(roof_overhang)
    if not (ROOF_OVERHANG_MIN <= oh <= ROOF_OVERHANG_MAX):
        raise ValueError(tr("The roof overhang must be between {lo:g} and {hi:g} mm.")
                         .format(lo=ROOF_OVERHANG_MIN, hi=ROOF_OVERHANG_MAX))
    pilot_d = float(pilot_d)
    if pilot_d <= 0.0:
        raise ValueError(tr("The pilot holes must be wider than zero."))
    # the front wall stands `height` above the floor the bird sits on: the drip edge
    # and the floor together push the floor top this far above the bottom of the walls
    rise_tan = math.tan(math.radians(slope))
    if height is None:
        height = (200.0 if bird == "robin" else hole_h + 60.0)
    height = float(height)
    if height <= 0.0:
        raise ValueError(tr("The height of the front must be greater than zero."))
    front_h = DRIP + t + height          # the drawn height of the front panel
    if bird == "robin":
        front_h *= 0.5                   # the robin gets an open front: half the height
    w, d = fw, fd
    W = w + 2.0 * t                      # the width of the front and the back
    # the roof lies on the line of the tops of the sides: it touches the front at its
    # top outer edge and the back at its top inner edge, and the back stands higher
    # than the front by the rise of the roof over the depth
    roof_line_front = front_h            # z of the roof line above the front wall
    roof_line_back = front_h + (d + t) * rise_tan
    side_front = roof_line_front + t * rise_tan    # the top of the side at its front edge
    side_back = roof_line_back                      # ... and at its back edge

    if hole_d > 0.0:
        # the hole must fit in the front: wood to its sides and under the roof line
        hole_v = DRIP + t + hole_h       # the centre of the hole, above the floor top
        if W - hole_d < 2.0 * HOLE_ROOM_SIDE:
            raise ValueError(tr("The entrance hole of {d:g} mm leaves less than {room:g} mm "
                                "of wood to the sides of the front.").format(d=hole_d,
                                                                             room=HOLE_ROOM_SIDE))
        if front_h - (hole_v + 0.5 * hole_d) < HOLE_ROOM_TOP:
            raise ValueError(tr("The entrance hole of {d:g} mm does not fit in the front: "
                                "its top must stay at least {room:g} mm under the roof "
                                "line.").format(d=hole_d, room=HOLE_ROOM_TOP))

    X, Y, Z = (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]),
               np.array([0.0, 0.0, 1.0]))

    def panel(name, pts, M, holes=()):
        out = VPath(pts, True, filled=True)
        if holes:
            return HoledPanel(name, out, M, t, {}, list(holes))
        return Panel(name, out, M, t, {})

    front = panel(PANEL_LABELS["front"], _rect(W, front_h),
                  _matrix(X, Z, Y, (0.0, 0.0, 0.0)),
                  [_circle((0.5 * W, hole_v), 0.5 * hole_d)] if hole_d > 0.0 else [])
    back = panel(PANEL_LABELS["back"], _rect(W, roof_line_back + TAB),
                 _matrix(-X, Z, Y, (W, d + t, 0.0)),
                 [_circle((0.5 * W + s * 0.5 * MOUNT_SPACING, roof_line_back + 0.5 * TAB),
                          0.5 * MOUNT_D) for s in (-1.0, 1.0)])
    left = panel(PANEL_LABELS["left"], _side(d, side_front, side_back, notch=True),
                 _matrix(Y, Z, X, (0.0, t, 0.0)))
    right = panel(PANEL_LABELS["right"], _side(d, side_back, side_front),
                  _matrix(-Y, Z, -X, (W, d + t, 0.0)))
    floorp = panel(PANEL_LABELS["bottom"], _floor(w, d), _matrix(X, Y, Z, (t, t, DRIP)),
                   [_circle((gx, gy), 0.5 * DRAIN_D) for gx, gy in _drain_spots(w, d)]
                   if drain else [])
    th = math.radians(slope)
    co, si = math.cos(th), math.sin(th)
    roof_len = (d + t + oh) / co
    roof = panel(PANEL_LABELS["lid"], _rect(W + 2.0 * ROOF_SIDE_OVERHANG, roof_len),
                 _matrix(X, (0.0, co, si), (0.0, -si, co),
                         (-ROOF_SIDE_OVERHANG, -oh, roof_line_front - oh * rise_tan)))
    return [front, back, left, right, floorp, roof]


def _rect(a, b) -> np.ndarray:
    """The closed outline of the rectangle a × b, counter-clockwise from (0, 0)."""
    return np.array([[0.0, 0.0], [a, 0.0], [a, b], [0.0, b]], dtype=float)


def _side(d, h_front, h_back, notch=False) -> np.ndarray:
    """The trapezoid of a side: d long, h_front at its front edge, h_back at its back.

    The front edge is at u = 0. With `notch` the bottom front corner carries the small
    square finger notch of the cleaning door.
    """
    if not notch:
        return np.array([[0.0, 0.0], [d, 0.0], [d, h_back], [0.0, h_front]], dtype=float)
    n = NOTCH
    return np.array([[n, 0.0], [d, 0.0], [d, h_back], [0.0, h_front],
                     [0.0, n], [n, n]], dtype=float)


def _floor(w, d) -> np.ndarray:
    """The outline of the floor: w × d with the four corners cut off by 10 mm."""
    c = CORNER_CUT
    return np.array([[c, 0.0], [w - c, 0.0], [w, c], [w, d - c],
                     [w - c, d], [c, d], [0.0, d - c], [0.0, c]], dtype=float)


def _drain_spots(w, d) -> list[tuple[float, float]]:
    """The centres of the four drain holes: a square inside the cut corners."""
    m = CORNER_CUT + DRAIN_D
    return [(m, m), (w - m, m), (w - m, d - m), (m, d - m)]


def pilot_marks(panels, t=DEFAULT_THICKNESS, pilot_d=PILOT_D) -> list:
    """The pilot holes of the butt joints, as (panel index, centre, diameter) triples.

    Along every joint the hole goes on the face of the panel that is screwed through, at
    t / 2 from the edge of the panel the screw lands in, every ~60 mm with at least two
    per joint: through the front and the back into the edges of the sides, through the
    front and the back at the mid-height of the floor into its edges, through the roof
    onto the centre line of the top edge of a side, and through the tab of the back into
    the end grain of the roof. The left side is the cleaning door, so nothing is screwed
    into it: no run along it on the front or the back and none through the roof. It turns
    on two nails through the front and the back into its edges near the top - the two
    pivot holes - and one screw low in the front into its edge holds it shut and comes
    out to open it.

    The back stands mirrored in the house (its u runs against x), so on the back the
    door's column is at u = W - t / 2 and the right side's at u = t / 2.
    """
    t = float(t)
    pilot_d = float(pilot_d)
    front, back, left, right, floorp, roof = panels
    W = float(front.points[:, 0].max())
    front_h = float(front.points[:, 1].max())
    back_h = float(back.points[:, 1].max())
    d = float(left.points[:, 0].max())
    # the top of the side at its front edge: the point of the left side at u = 0
    side_front = float(np.asarray(left.points)[np.isclose(np.asarray(left.points)[:, 0], 0.0),
                                                1].max())
    side_back = float(np.asarray(right.points)[:, 1].max())
    # the roof line at the back and the mid-height of the end grain of the roof, where
    # the nail through the tab lands
    roof_line_back = back_h - TAB
    cos_slope = float(np.asarray(roof.matrix())[1, 1])
    tab_v = roof_line_back + 0.5 * t * cos_slope
    floor_v = DRIP + 0.5 * t
    roof_len = float(roof.points[:, 1].max())
    roof_w = float(roof.points[:, 0].max())
    out = []
    # front and back ↔ the right side: through the front or the back into its edge (the
    # left side is the door and is not screwed)
    for v in _pilot_run(front_h, pilot_d):
        out.append((0, (W - 0.5 * t, v), pilot_d))
    for v in _pilot_run(back_h - TAB, pilot_d):
        out.append((1, (0.5 * t, v), pilot_d))
    # floor ↔ front and ↔ back: through the front and the back at the mid-height of the
    # floor into its edges
    for u in _pilot_run(W, pilot_d):
        out += [(0, (u, floor_v), pilot_d), (1, (u, floor_v), pilot_d)]
    # roof ↔ back: through the tab into the end grain of the roof
    for u in _pilot_run(W, pilot_d):
        out.append((1, (u, tab_v), pilot_d))
    # roof ↔ the right side: through the roof onto the centre line of its top edge
    u = roof_w - ROOF_SIDE_OVERHANG - 0.5 * t
    out += [(5, (u, v), pilot_d) for v in _pilot_run(roof_len, pilot_d)]
    # the door: a pivot nail through the front and one through the back into its edges,
    # near the top, and the screw low in the front that holds it shut
    out += [(0, (0.5 * t, front_h - PIVOT_IN), pilot_d),
            (1, (W - 0.5 * t, side_back - PIVOT_IN), pilot_d),
            (0, (0.5 * t, DRIP + t + LOCK_UP), pilot_d)]
    return out


def parts(bird=DEFAULT_BIRD, t=DEFAULT_THICKNESS, hole=None, floor=None, height=None,
          roof_overhang=DEFAULT_ROOF_OVERHANG, slope=DEFAULT_ROOF_SLOPE,
          drain=True, pilot_d=PILOT_D, gap=5.0) -> dict:
    """Everything the dialog and the worksheet need of one birdhouse.

    `panels` the six panels in the order of `birdhouse`, `cut` the loops of every panel
    — outline and holes — laid out in a row with `gap` between them, `marks` the loops
    of the pilot holes laid out with their panel, `size` the (width, depth, height) of
    the assembled house, `hole` the hole diameter used and `note` a short text with the
    bird and the hole. Raises the `ValueError` of `birdhouse` for impossible sizes.
    """
    panels = birdhouse(bird, t, hole, floor, height, roof_overhang, slope, drain, pilot_d)
    holes_by_panel: dict[int, list] = {}
    for (pi, centre, dia) in pilot_marks(panels, t, pilot_d):
        holes_by_panel.setdefault(pi, []).append((centre, dia))
    cut, marks, x = [], [], 0.0
    for i, p in enumerate(panels):
        pts = p.points
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        off = np.array([x - float(lo[0]), -float(lo[1])], dtype=float)
        loops = [pts] + [np.asarray(q, dtype=float) for q in getattr(p, "holes", ())]
        for q in loops:
            cut.append({"panel": i, "loop": np.ascontiguousarray(q + off)})
        for (centre, dia) in holes_by_panel.get(i, ()):
            c = np.asarray(centre, dtype=float) + off
            marks.append({"panel": i, "loop": _circle(c, 0.5 * float(dia)),
                          "centre": c, "d": float(dia)})
        x += float(hi[0] - lo[0]) + max(0.0, float(gap))
    W = float(panels[0].points[:, 0].max())
    D = float(panels[2].points[:, 0].max()) + 2.0 * float(t)
    H = float(panels[1].points[:, 1].max())
    if bird == "robin":
        note = tr("Robin: an open front, no entrance hole.")
        hole_d = 0.0
    else:
        _label, tab_hole, _fd, _hh = BIRDS[str(bird)]
        if bird == "custom":
            hole_d = float(hole if hole is not None else CUSTOM_HOLE)
        else:
            hole_d = float(hole) if hole is not None else tab_hole
        note = tr("{bird}: entrance hole {d:g} mm.").format(bird=BIRDS[str(bird)][0],
                                                            d=hole_d)
    return {"panels": panels, "cut": cut, "marks": marks,
            "size": (W, D, H), "hole": hole_d, "note": note}