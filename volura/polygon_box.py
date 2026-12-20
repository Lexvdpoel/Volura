"""A polygon box for the laser: five to twelve sides, an N-gon bottom and lid and the
walls as one strip that wraps around them.

The wall of a many-sided box is not a set of panels but one strip of sheet, cut flat and
bent up: it runs once around the bottom plate and bends at every corner over a **living
hinge** - the field of slits `boxgen.living_hinge` cuts - so the sheet takes the corner
without a joint, a kerf or a fold line. What is left of a panel between two hinges carries
a tab that drops into a slot in the bottom plate, and the lid sits on top with a lip that
is a little smaller than the walls, so the lid centres itself inside them.

The box is measured by its inside: the inner N-gon has an across corners diameter `D`, the
walls are `H` high and cut from sheet of thickness `t`. The neutral line of the walls - the
line in the middle of the sheet - is that N-gon offset outward by `t / 2`, and a side of
it is one panel of the strip.

A hinge bends evenly over its flex zone, so a corner of the wall is an arc of length
`L_bend` that is tangent to both sides and lies symmetric about the corner: it leaves each
side `d = R * tan(theta / 2)` before the corner, with `theta = 2 * pi / N` the angle of the
bend and `R = L_bend / theta` its radius. The flat part of a panel is therefore
`s_mid - 2 * d` long and sits in the middle of its side, and one panel plus one bend takes
`s_mid - 2 * d + L_bend` of the strip. The strip starts where the flat part of the first
side starts, right after a bend, so its last flex zone ends where the strip began and the
glue overlap goes behind the flat part of the first panel, never over a hinge. The tab of a
panel stands in the middle of its flat part - the middle of its side, where the slot of the
bottom plate is.

Everything is millimetres with Y up and the parts are laid out with their bottom left at
the origin. Every function gives back loops as arrays of points - the outer loop first, the
slots after - so the window can put them on the cut layer of the worksheet and draw a
preview of them.
"""
from __future__ import annotations

import math

import numpy as np

from .boxgen import living_hinge
from .i18n import tr

#: the fewest and the most sides of a polygon box
SIDES_MIN = 5
SIDES_MAX = 12
#: mm, the smallest across corners diameter of the inside of a box
DIAMETER_MIN = 30.0
#: mm, the shortest wall of a box
HEIGHT_MIN = 10.0
#: mm, the thinnest and the thickest sheet a box is cut from
THICKNESS_MIN = 1.0
THICKNESS_MAX = 10.0
#: mm, the glue overlap at the end of the strip that goes behind the first panel
GLUE_OVERLAP = 10.0
#: mm, the rim of the bottom plate that sticks out beyond the walls
RIM = 3.0
#: mm, how far the slits of a hinge stay clear of the ends of its flex zone
HINGE_MARGIN = 2.0
#: mm, the flat part of a panel keeps this much beside the tab it carries
TAB_MARGIN = 2.0
#: mm, the widest a tab is
TAB_MAX = 20.0
#: mm, the space between a tab and the slot it drops into
TAB_CLEARANCE = 0.1
#: mm, the space between the lip of the lid and the walls
LIP_CLEARANCE = 0.2
#: mm, the space between two parts when they are laid out side by side
GAP = 5.0


# --------------------------------------------------------------------------
#  the polygon of the box
# --------------------------------------------------------------------------

def polygon_points(N: int, radius: float) -> np.ndarray:
    """The N corners of a regular N-gon of circumradius `radius` about the origin, from
    the positive X axis counter-clockwise."""
    a = np.arange(int(N), dtype=float) * (2.0 * math.pi / int(N))
    return np.ascontiguousarray(np.column_stack([radius * np.cos(a), radius * np.sin(a)]))


def neutral_radius(N: int, D: float, t: float) -> float:
    """The circumradius of the neutral line of the walls: the inner N-gon of diameter `D`
    offset outward by half the sheet thickness.

    Offsetting a regular N-gon by `d` grows its circumradius by `d / cos(pi / N)`: the
    corners move further out than the middle of the sides.
    """
    return 0.5 * float(D) + 0.5 * float(t) / math.cos(math.pi / float(N))


def wall_side(N: int, D: float, t: float) -> float:
    """The length of one side of the neutral line of the walls: one panel of the strip."""
    return 2.0 * neutral_radius(N, D, t) * math.sin(math.pi / float(N))


def bend_length(t: float) -> float:
    """The length of a flex zone: three sheet thicknesses, and six millimetres at least -
    a hinge of less is stiff, and one that is cut in a single sheet thinner than 3 mm
    bends best."""
    return max(3.0 * float(t), 6.0)


def bend_radius(N: int, t: float) -> float:
    """The radius of the neutral line where the wall bends round a corner: the flex zone
    bends evenly through the exterior angle `2 * pi / N`."""
    return bend_length(t) / (2.0 * math.pi / float(N))


def corner_cut(N: int, D: float, t: float) -> float:
    """How far before (and after) a corner the bend of the wall leaves the side: the
    tangent length of an arc of `bend_radius` through the exterior angle."""
    return bend_radius(N, t) * math.tan(math.pi / float(N))


def panel_pitch(N: int, D: float, t: float) -> float:
    """The length of strip one side takes: its flat part and one bend."""
    return wall_side(N, D, t) - 2.0 * corner_cut(N, D, t) + bend_length(t)


def flex_zones(N: int, D: float, t: float) -> list:
    """The x ranges of the flex zones of the strip, one per corner, in the order of the
    panels: the zone that follows the flat part of a panel bends round the corner at its
    end."""
    pitch = panel_pitch(N, D, t)
    flat = _flat(N, D, t)
    return [(k * pitch + flat, (k + 1) * pitch) for k in range(int(N))]


def _flat(N: int, D: float, t: float) -> float:
    """The length of the flat part of a panel: the side less the bends at both ends."""
    return wall_side(N, D, t) - 2.0 * corner_cut(N, D, t)


def _check(N, D, t, H=None):
    """The numbers of a box as they are used further on, or a ValueError that says what is
    wrong with them."""
    N = int(N)
    if not SIDES_MIN <= N <= SIDES_MAX:
        raise ValueError(tr("A polygon box has between {n} and {m} sides.")
                         .format(n=SIDES_MIN, m=SIDES_MAX))
    D, t = float(D), float(t)
    if D < DIAMETER_MIN:
        raise ValueError(tr("The inside of a polygon box is at least {d:g} mm across the "
                            "corners.").format(d=DIAMETER_MIN))
    if not THICKNESS_MIN <= t <= THICKNESS_MAX:
        raise ValueError(tr("The sheet of a polygon box is between {lo:g} and {hi:g} mm "
                            "thick.").format(lo=THICKNESS_MIN, hi=THICKNESS_MAX))
    if H is not None and float(H) < HEIGHT_MIN:
        raise ValueError(tr("The walls of a polygon box are at least {h:g} mm high.")
                         .format(h=HEIGHT_MIN))
    return N, D, t


def _array(pts) -> np.ndarray:
    """A list of (x, y) pairs as an array of points."""
    return np.ascontiguousarray(np.asarray(pts, dtype=float).reshape(-1, 2), dtype=float)


# --------------------------------------------------------------------------
#  the walls
# --------------------------------------------------------------------------

def strip(N=6, D=100.0, H=60.0, t=3.0, tab_w=None, tab_h=None) -> dict:
    """The wall of the box as one flat strip: its outline, the slits of its hinges and
    where the hinges are.

    The strip is a rectangle of `N * panel_pitch + GLUE_OVERLAP` by `H` - the panels of the sides
    plus a glue overlap at the right end, which goes behind the first panel - with one tab
    under every panel, on its bottom edge and in the middle of the flat part of that panel.
    A tab is `tab_w` wide (`min(0.5 * flat, TAB_MAX)` by default, never wider than the flat
    part it stands in) and `tab_h` high (the sheet thickness by default: as deep as the
    bottom plate is thick).

    The slits are the living hinge of every flex zone, cut in the rectangle of that zone
    with `HINGE_MARGIN` clear of its ends, so the wall bends at every corner.
    """
    N, D, t = _check(N, D, t, H)
    H = float(H)
    pitch = panel_pitch(N, D, t)
    bend = bend_length(t)
    flat = _flat(N, D, t)
    if flat < 2.0 * TAB_MARGIN:
        raise ValueError(tr("The sides are too short for a bend: make the box bigger or use "
                            "fewer sides."))
    tab_w = min(0.5 * flat, TAB_MAX) if tab_w is None else min(float(tab_w), flat)
    tab_h = float(t) if tab_h is None else float(tab_h)
    length = N * pitch + GLUE_OVERLAP

    # the bottom edge from the left with a tab under every panel, then up, back and down
    pts = [(0.0, 0.0)]
    for k in range(N):
        c = k * pitch + 0.5 * flat                  # the middle of the flat part
        a, b = c - 0.5 * tab_w, c + 0.5 * tab_w
        pts += [(a, 0.0), (a, -tab_h), (b, -tab_h), (b, 0.0)]
    pts += [(length, 0.0), (length, H), (0.0, H)]

    slits = []
    # a flex zone of six millimetres is all a thin sheet has: the columns of slits stand as
    # close as that zone allows, so every zone holds a hinge of its own; and a slit is a
    # good part of the height of the wall, so a short wall still gets a hinge that bends
    pitch = min(2.0, 0.5 * (bend - 2.0 * HINGE_MARGIN))
    slit = min(15.0, 0.6 * (H - 2.0 * HINGE_MARGIN))
    zones = flex_zones(N, D, t)
    for x0, x1 in zones:
        slits += [np.ascontiguousarray(q, dtype=float)
                  for q in living_hinge(x0, 0.0, x1, H, slit=slit, pitch=pitch,
                                        margin=HINGE_MARGIN, vertical=True)]
    return {"outline": _array(pts), "slits": slits, "flex": zones,
            "length": length, "tab_w": tab_w, "tab_h": tab_h}


# --------------------------------------------------------------------------
#  the bottom plate and the lid
# --------------------------------------------------------------------------

def plate_outline(N: int, D: float, t: float) -> np.ndarray:
    """The outline of the bottom plate and of the lid: the inner N-gon grown by the sheet
    thickness and by `RIM` beyond the walls."""
    radius = 0.5 * float(D) + (float(t) + RIM) / math.cos(math.pi / float(N))
    return polygon_points(N, radius)


def bottom(N=6, D=100.0, t=3.0, tab_w=None, clearance=TAB_CLEARANCE) -> list:
    """The bottom plate: its outline and the slots the tabs of the strip drop into.

    The plate is the inner N-gon grown by the sheet thickness and by a rim of `RIM`, so it
    is a little wider than the box it carries. Every side has one slot, as long as a tab
    plus `clearance` and as wide as the sheet plus `clearance`, standing on the neutral
    line of the walls in the middle of the side, under the middle of the flat part of
    that panel - so the strip is
    glued to the plate with its tabs in the slots and stands on the plate at the same
    time.
    """
    N, D, t = _check(N, D, t)
    tab_w = (min(0.5 * _flat(N, D, t), TAB_MAX) if tab_w is None else float(tab_w))
    clearance = float(clearance)
    slots = []
    pts = polygon_points(N, neutral_radius(N, D, t))
    for k in range(N):
        a, b = pts[k], pts[(k + 1) % N]
        edge = b - a
        along = edge / float(np.hypot(*edge))       # along the side, counter-clockwise
        across = np.array([-along[1], along[0]])    # outward, away from the middle
        c = 0.5 * (a + b)                          # the middle of the side
        half = (along * (0.5 * (tab_w + clearance)), across * (0.5 * (t + clearance)))
        slots.append(_array([c + half[0] + half[1], c - half[0] + half[1],
                             c - half[0] - half[1], c + half[0] - half[1]]))
    return [plate_outline(N, D, t)] + slots


def _lid(N, D, t, lip, clearance=LIP_CLEARANCE):
    """The lid and its lip of numbers that `_check` has already looked at."""
    loops = [plate_outline(N, D, t)]
    if not lip:
        return [loops, []]
    return [loops, [lip_outline(N, D, t, clearance)]]


def lip_outline(N: int, D: float, t: float, clearance: float = LIP_CLEARANCE,
                steps: int = 8) -> np.ndarray:
    """The lip of the lid: the inside of the walls shrunk by `clearance`.

    The inside of the walls is the inner N-gon with its corners rounded where the wall
    bends - the inner face of the bend has a radius of `bend_radius - t / 2` - so the lip
    has rounded corners too: a sharp corner would stick into the bend of the wall.
    """
    N = int(N)
    half = math.pi / float(N)
    apothem = 0.5 * float(D) * math.cos(half) - float(clearance)
    r = max(0.0, bend_radius(N, t) - 0.5 * float(t) - float(clearance))
    pts = []
    for k in range(N):
        a = 2.0 * half * k                          # the direction of corner k
        centre = (apothem - r) / math.cos(half)
        cx, cy = centre * math.cos(a), centre * math.sin(a)
        for j in range(int(steps) + 1):
            b = a - half + 2.0 * half * j / float(steps)
            pts.append((cx + r * math.cos(b), cy + r * math.sin(b)))
    return _array(pts)


def lid(N=6, D=100.0, t=3.0, lip=True, clearance=LIP_CLEARANCE) -> list:
    """The lid and, with `lip`, the lip plate that is glued under it.

    The lid has the outline of the bottom plate. The lip is the inside of the walls - the
    inner N-gon with the corners rounded where the wall bends - shrunk by `clearance`, so
    it drops inside the walls and the lid centres itself on them: the lip
    is glued to the inside of the lid and the lid then sits on the walls instead of sliding
    off them.
    """
    N, D, t = _check(N, D, t)
    return _lid(N, D, t, bool(lip), float(clearance))


# --------------------------------------------------------------------------
#  the whole box
# --------------------------------------------------------------------------

def _place(loops, x):
    """A part moved so that its bottom left stands at `x` on the table: the loops where
    they land, and the width and the height of the part."""
    pts = np.vstack([np.asarray(q, dtype=float) for q in loops])
    lo = pts.min(axis=0)
    shift = np.array([x - float(lo[0]), -float(lo[1])])
    out = [np.ascontiguousarray(np.asarray(q, dtype=float) + shift) for q in loops]
    return out, float(pts[:, 0].max() - lo[0]), float(pts[:, 1].max() - lo[1])


def polygon_box(N=6, D=100.0, H=60.0, t=3.0, lid=True, gap=GAP) -> dict:
    """The whole box as flat parts laid out side by side: the strip, the bottom plate, the
    lid and - with `lid` - the lip of the lid.

    Every part is cut from the same sheet and stands with its bottom left on the table,
    `gap` apart, the slits of the strip with it. Without `lid` there is neither a lid nor
    a lip: an open box. The result gives back the closed loops to
    cut, the open slits of the hinges (they are cuts too), the size of the layout and the
    length of the strip.
    """
    N, D, t = _check(N, D, t, H)
    made = strip(N, D, H, t)
    lid_loops, lip_loops = _lid(N, D, t, True) if lid else ([], [])
    parts = [[made["outline"]] + list(made["slits"])]
    parts += [bottom(N, D, t, tab_w=made["tab_w"]), lid_loops, lip_loops]
    n_slits = len(made["slits"])
    cut, slits, x = [], [], 0.0
    w = h = 0.0
    for k, part in enumerate(parts):
        if not len(part):
            continue
        placed, pw, ph = _place(part, x)
        if k == 0:                         # the strip comes with its hinges
            slits, placed = placed[1:1 + n_slits], placed[:1]
        cut += list(placed)
        x += pw + float(gap)
        w, h = max(w, x - float(gap)), max(h, ph)
    return {"cut": cut, "slits": slits, "size": (w, h), "strip_length": made["length"]}