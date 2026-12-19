"""Cabinets from sheet material: a carcass as panels for the CNC router.

No Qt in this file. As `volura.boxgen` it works on the shared 2D model of
`volura/vector2d.py`, and its panels are `boxgen.Panel` objects with a `position3d`, so
they go to the worksheet and to the 3D model the same way the panels of a finger-joint
box do: a carcass is a box whose panels are glued and screwed instead of fingered.

The **carcass**: the two sides run the full height and the full depth, the top, the
bottom and the fixed shelves sit between them (`width - 2t` long, the top flush with the
top of the sides, the bottom at the height of the plinth), and the back closes it.
Everything is an outside measure in millimetres (`Spec`).

The **inset back** sits in a rabbet along the back edge of the sides, the top and the
bottom: `RABBET` (10 mm) deep into the panel and `back_t + 0.5` wide. The back reaches
`RABBET - 0.5 = 9.5 mm` past the inside faces of those panels, so it is

    width  = width - 2t + 2 * 9.5      (0.5 mm of play at the bottom of each rabbet)
    height = height - plinth - 2t + 2 * 9.5

and `back_t` thick, centred in the rabbet, so its faces keep 0.25 mm to the back edge of
the cabinet and to the step of the rabbet. The fixed shelves stop `SHELF_CLEAR` (1 mm)
in front of that step, which makes them `back_t + 1.5` shallower than the sides.

The **holes** travel with their panel, in the frame of that panel, so nesting carries
them along with the outline. A rabbet is a pocket, a dowel, a screw and a shelf pin are
a circle of their diameter with their depth. The worksheet keeps the settings of an
operation on the layer and not on the path, and there is no depth per path in
`vector2d.VPath`: every depth therefore gets a layer of its own - "Pocket 10 mm",
"Drill 12 mm" - with that depth in its settings.

The holes in the **end grain** of the top, the bottom and the shelves cannot be made on
a flatbed router: the panel would have to stand on its edge. They are drawn as marks on
the "Guides" layer (operation "none", so no machine sees them) and the cut list says
"drill by hand: 8 mm x 25, 2x per end". The side gets the matching hole in its face, 12
mm deep, so the router still drills what it can.

The **shelf pins** are 5 mm holes of 12 mm deep in the two columns 37 mm from the front
and from the back edge of a side, on the 32 mm grid, the first row 96 mm above the bottom
face of the cabinet and the last at most 96 mm below its top face. A row a fixed shelf
covers is left out, as is a hole that would run into a hole of a joint.

The **plinth** raises the bottom and a board stands under it, set back `PLINTH_SETBACK`
(50 mm) behind the front edge and between the two sides, so it never crosses a side.

The **front** is "none" (nothing in front of the carcass), "doors" or "drawers". Both are
full overlay: they close in front of the carcass, cover its side edges, keep 2 mm to the
outside edge and to the top, start at the top of the plinth and keep 3 mm between two of
them. A door gets its cup-hinge bores (35 mm, 12.5 mm deep) in the inside face and the
side gets the screw holes of the mounting plate; a shelf-pin hole that a plate hole lands
on is left out, because the hinge wins. A drawer is a front and a box behind it, on
side-mount runners that come in steps of 50 mm, and with drawers the fixed shelves and
their pin holes are left out.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np
import manifold3d as mf

from . import boxgen
from .i18n import tr, tr_noop
from .sheettools import circle_loop
from .vector2d import DEFAULT_LAYERS, Drawing, VPath

#: the name and the colour of the default layer of an operation, by operation
_LAYERS = {op: (name, color) for name, color, op in DEFAULT_LAYERS}

#: the two faces of a panel: the one at local z = 0 and the one at local z = thickness
BOTTOM = "bottom"
TOP = "top"

BACK_KINDS = ("inset", "none")
JOINTS = ("dowel", "screw")
FRONT_KINDS = ("none", "doors", "drawers")

RABBET = 10.0            # how deep the rabbet for an inset back goes into the panel (mm)
GROOVE_PLAY = 0.5        # the rabbet is this much wider than the back (mm)
EDGE_PLAY = 0.5          # the back keeps this much room at the bottom of the rabbet (mm)
SHELF_CLEAR = 1.0        # a fixed shelf stops this far in front of the step of the rabbet
PLINTH_SETBACK = 50.0    # the plinth board stands this far behind the front edge (mm)

DOWEL_D = 8.0            # the dowel (mm)
DOWEL_DEPTH = 12.0       # ... in the face of the side (mm)
END_DEPTH = 25.0         # ... and in the end grain of the panel that is joined (mm)
DOWEL_EDGE = 37.0        # the dowels stand this far from both ends of the joint (mm)
LONG_JOINT = 500.0       # a longer joint takes a third dowel
SCREW_D = 5.0            # the through hole of a confirmat screw (mm)
THROUGH = 0.5            # a cut that goes through a sheet goes this much deeper (mm)
PILOT_DEPTH = 50.0       # ... and the pilot hole in the end grain (mm)
HOLE_CLEAR = 2.0         # material that stays between two holes that nearly meet (mm)

PIN_D = 5.0              # the shelf pin (mm)
PIN_DEPTH = 12.0         # ... and the hole that takes it (mm)
PIN_PITCH = 32.0         # the 32 mm system (mm)
PIN_EDGE = 37.0          # the two columns, from the front and from the back edge (mm)
PIN_END = 96.0           # the first hole above the bottom, the last below the top (mm)

MIN_DEPTH = 100.0        # a carcass shallower than this is no cabinet (mm)
MIN_THICKNESS, MAX_THICKNESS = 6.0, 40.0
MAX_SHELVES = 10
MAX_PLINTH = 150.0
MIN_CLEAR = 100.0        # the room between two shelves at least (mm)

DOOR_GAP = 2.0           # a front keeps this much to the outside edge and to the top (mm)
FRONT_GAP = 3.0          # ... and this much between two fronts (mm)
TWO_DOORS = 500.0        # a wider cabinet takes two doors rather than one (mm)
MIN_DOOR_W = 150.0       # a door narrower than this is no door (mm)
MIN_DOOR_H = 250.0       # a door shorter than this takes no hinge (mm)

CUP_D = 35.0             # the bore of a cup hinge (mm)
CUP_DEPTH = 12.5         # ... and its depth in the inside face of the door (mm)
CUP_EDGE = 22.5          # its centre stands this far from the hinge edge of the door (mm)
CUP_END = 100.0          # the first and the last bore from the top and the bottom (mm)
CUP_LONG = 900.0         # a door up to this high takes two hinges (mm)
CUP_WIDE = 1600.0        # ... three up to this one, four above it (mm)
PLATE_D = 5.0            # the screw hole of a mounting plate (mm)
PLATE_DEPTH = 12.0       # ... and its depth in the side (mm)
PLATE_SPREAD = 32.0      # the two holes of a plate, one above the other (mm)
PLATE_FRONT = 37.0       # the plate screws this far from the front edge of the side (mm)

RUNNER_GAP = 13.0        # the room a side-mount runner needs at each side of a box (mm)
RUNNER_STEP = 50.0       # ... and the lengths they come in (mm)
RUNNER_ROOM = 20.0       # ... and the room a runner leaves at the back of the carcass (mm)
MIN_BOX_D = 250.0        # a box shallower than this takes no runner (mm)
BOTTOM_T = 6.0           # the bottom of a drawer box (mm)
GROOVE_H = 6.0           # the height of the groove that takes it (mm)
GROOVE_D = 8.0           # ... and its depth into the box (mm)
GROOVE_UP = 10.0         # the groove stands this far above the lower edge of the box (mm)
DRAWER_DROP = 40.0       # a drawer box is this much shorter than its front (mm)
MAX_DRAWERS = 8

#: what the cut list says about the holes that cannot be made on a flatbed router
END_NOTES = {"dowel": tr("drill by hand: 8 mm x 25, {n}x per end"),
             "screw": tr("drill by hand: pilot 5 mm x 50, {n}x per end")}
#: ... and about the work of a door and of a drawer box
FRONT_NOTES = {"door": tr("hinge bores {d:g} mm"), "runner": tr("runner {d:g} mm")}

#: the names of the panels as data (a cut list keeps them); `panel_label` shows them
#: in the current language
PANEL_LABELS = {"left side": tr_noop("left side"), "right side": tr_noop("right side"),
                "top": tr_noop("top panel"), "bottom": tr_noop("bottom panel"),
                "back": tr_noop("back panel"), "plinth": tr_noop("plinth")}
SHELF_NAME = tr_noop("shelf {n}")
DOOR_NAME = tr_noop("door {n}")
DRAWER_NAME = tr_noop("drawer front {n}")
DRAWER_ONE = tr_noop("drawer {n}")
DRAWER_PART = tr_noop("drawer {n} {part}")
DRAWER_WORDS = {"side left": tr_noop("side left"), "side right": tr_noop("side right"),
                "box front": tr_noop("box front"), "box back": tr_noop("box back"),
                "bottom": tr_noop("bottom panel")}

_SHELF_RE = re.compile(r"^shelf (\d+)$")
_DOOR_RE = re.compile(r"^door (\d+)$")
_DRAWER_RE = re.compile(r"^drawer front (\d+)$")
_DRAWER_PART_RE = re.compile(r"^drawer (\d+) (side left|side right|box front|box back|bottom)$")
_DRAWER_ONLY_RE = re.compile(r"^drawer (\d+)$")
_DRAWER_OF_RE = re.compile(r"^drawer(?: front)? (\d+)(?:\s.+)?$")


def panel_label(name) -> str:
    """The name of a panel in the current language, for showing (cut list, 3D model).

    The data names of the panels stay English, so the translation is done here: the
    fixed names map to keys of their own in the translation table, and a shelf, a door
    and a drawer take their number out of the name and put it into the translation of
    "shelf {n}", "door {n}" or "drawer front {n}". The parts of a drawer box are named
    "drawer 1 side left": their number goes the same way and the word comes from
    `DRAWER_WORDS`, and "drawer 1" on its own is the drawer of the 3D model."""
    text = str(name)
    if text in PANEL_LABELS:
        return tr(PANEL_LABELS[text])
    m = _SHELF_RE.match(text)
    if m:
        return tr(SHELF_NAME).format(n=m.group(1))
    m = _DRAWER_RE.match(text)
    if m:
        return tr(DRAWER_NAME).format(n=m.group(1))
    m = _DRAWER_PART_RE.match(text)
    if m:
        return tr(DRAWER_PART).format(n=m.group(1), part=tr(DRAWER_WORDS[m.group(2)]))
    m = _DOOR_RE.match(text)
    if m:
        return tr(DOOR_NAME).format(n=m.group(1))
    m = _DRAWER_ONLY_RE.match(text)
    if m:
        return tr(DRAWER_ONE).format(n=m.group(1))
    return text


# --------------------------------------------------------------------------
#  the sizes
# --------------------------------------------------------------------------

@dataclass
class Spec:
    """The sizes of a carcass, all in millimetres; an outside measure.

    `width`, `height` and `depth` are the outside of the finished cabinet, `t` the
    thickness of the sheet. `back` is "inset" (the back sits in a rabbet of the sides,
    the top and the bottom) or "none" (no back at all), `back_t` its thickness.
    `shelves` are fixed shelves between the sides, evenly spaced, 0 to 10.
    `shelf_pins` gives the holes of the 32 mm system in the sides. `plinth` raises the
    bottom and stands a board under it. `joint` is "dowel" (8 mm dowels) or "screw"
    (confirmat screws through the side into the end grain). `tool_d` is the router bit.

    The **front** is "none", "doors" or "drawers". `doors` is 1 or 2 and 0 takes the
    number the width asks for (two above `TWO_DOORS`, one below); `drawers` is 1 to 8.
    `front_t` is the thickness of a door or of a drawer front and 0 takes the thickness
    of the panels; `drawer_t` is the material of the box of a drawer. With "drawers" the
    fixed shelves and their pin holes are left out.
    """

    width: float = 600.0
    height: float = 720.0
    depth: float = 560.0
    t: float = 18.0
    back: str = "inset"
    back_t: float = 8.0
    shelves: int = 1
    shelf_pins: bool = True
    plinth: float = 0.0
    joint: str = "dowel"
    tool_d: float = 6.0
    front: str = "none"
    doors: int = 0
    drawers: int = 3
    front_t: float = 0.0
    drawer_t: float = 12.0


def _spec(spec) -> Spec:
    """A `Spec` from a `Spec` or from a mapping of the same names."""
    if isinstance(spec, Spec):
        return spec
    return Spec(**dict(spec or {}))


def _sizes(spec) -> Spec:
    """The sizes of `spec`, checked; `ValueError` for a carcass that cannot be built.

    It also fills in `front_t`: a front that asks for no thickness of its own takes the
    thickness of the panels."""
    s = _spec(spec)
    W, D, H, t = float(s.width), float(s.depth), float(s.height), float(s.t)
    if min(W, D, H) <= 0.0:
        raise ValueError(tr("Width, depth and height must be greater than zero."))
    if D < MIN_DEPTH:
        raise ValueError(tr("The depth of a cabinet must be at least 100 mm."))
    if not MIN_THICKNESS <= t <= MAX_THICKNESS:
        raise ValueError(tr("The material thickness must be between 6 and 40 mm."))
    if not 0.0 < float(s.back_t) < t:
        raise ValueError(tr("The back must be thicker than zero and thinner than the panels."))
    if str(s.back or "inset").strip().lower() not in BACK_KINDS:
        raise ValueError(tr('The back is "inset" (in a rabbet) or "none" (no back).'))
    if str(s.back or "inset").strip().lower() == "inset" and RABBET >= t:
        raise ValueError(tr("The rabbet of the back is 10 mm deep; take a thicker panel "
                            "or a back that is not inset."))
    if str(s.joint or "dowel").strip().lower() not in JOINTS:
        raise ValueError(tr('The joint is "dowel" (8 mm dowels) or "screw" (confirmat).'))
    if not 0 <= int(s.shelves) <= MAX_SHELVES:
        raise ValueError(tr("A cabinet has between 0 and 10 fixed shelves."))
    if not 0.0 <= float(s.plinth) <= MAX_PLINTH:
        raise ValueError(tr("The plinth is between 0 and 150 mm high."))
    if float(s.plinth) >= 0.5 * H:
        raise ValueError(tr("The plinth may not be half the height of the cabinet or more."))
    if float(s.tool_d) <= 0.0:
        raise ValueError(tr("The cutter diameter must be greater than zero."))
    if W - 2.0 * t <= 0.0:
        raise ValueError(tr("The cabinet is narrower than twice the material thickness."))
    floor, ceiling = float(s.plinth) + t, H - t
    if s.shelves and (ceiling - floor) / (int(s.shelves) + 1) < MIN_CLEAR:
        raise ValueError(tr("There must be at least 100 mm between two shelves."))
    _check_front(s)
    if not float(s.front_t):
        s.front_t = t
    return s


# --------------------------------------------------------------------------
#  the front: doors and drawers
# --------------------------------------------------------------------------

def _front_frame(s) -> tuple[float, float, float, float]:
    """The rectangle in front of the carcass that the fronts fill, as x0, z0, width, height.

    A full-overlay front covers the side edges of the carcass: it starts `DOOR_GAP`
    inside the outside edge, 2 mm below the top and 2 mm above the top of the plinth, so it
    covers the front edge of the bottom as it covers those of the sides and the top, and two
    fronts keep `FRONT_GAP` between them.
    """
    W, H, plinth = float(s.width), float(s.height), float(s.plinth)
    z0 = plinth + DOOR_GAP
    return DOOR_GAP, z0, W - 2.0 * DOOR_GAP, H - DOOR_GAP - z0


def _front_height(s, n) -> float:
    """The height of one of `n` drawer fronts: the room they have, less the gaps between."""
    _x0, _z0, _w, h = _front_frame(s)
    return (h - (int(n) - 1) * FRONT_GAP) / float(n)


def _door_count(s) -> int:
    """The number of doors: the one that was asked for, or as many as the width asks for."""
    n = int(s.doors)
    return n if n else (2 if float(s.width) > TWO_DOORS else 1)


def _door_width(s) -> float:
    """The width of one door of a cabinet of `s`."""
    x0, _z0, w, _h = _front_frame(s)
    n = _door_count(s)
    return (w - (n - 1) * FRONT_GAP) / n


def _hinge_count(height) -> int:
    """The hinges of a door of `height` mm: two up to 900, three up to 1600, four above."""
    if float(height) <= CUP_LONG:
        return 2
    return 3 if float(height) <= CUP_WIDE else 4


def _hinge_heights(height) -> list[float]:
    """The heights of the hinges of a door of `height` mm, from its bottom edge: the first
    and the last `CUP_END` from the ends of the door and the rest evenly between them."""
    n = _hinge_count(height)
    lo, hi = CUP_END, float(height) - CUP_END
    return [lo + (hi - lo) * i / (n - 1) for i in range(n)]


def _plate_holes(z0, height) -> list[Hole]:
    """The screw holes of the mounting plates of the hinges of one side, in the frame of
    that side: `PLATE_FRONT` from the front edge, `PLATE_SPREAD` apart, centred on the
    height of a hinge."""
    return [Hole(np.array([PLATE_FRONT, z0 + v + k * 0.5 * PLATE_SPREAD], dtype=float),
                 PLATE_D, PLATE_DEPTH)
            for v in _hinge_heights(height) for k in (-1.0, 1.0)]


def runner_length(spec) -> float:
    """The length of a side-mount runner, and so the depth of a drawer box: the largest
    multiple of `RUNNER_STEP` that fits inside `depth - back_t - RUNNER_ROOM` mm.

    `ValueError` when the carcass is too shallow for a runner of `MIN_BOX_D` mm."""
    s = _spec(spec)
    room = float(s.depth) - float(s.back_t) - RUNNER_ROOM
    out = float(math.floor(room / RUNNER_STEP + 1e-9)) * RUNNER_STEP
    if out < MIN_BOX_D - 1e-9:
        raise ValueError(tr("A drawer box needs a depth of at least 250 mm for its runners."))
    return out


def _box_sizes(s) -> tuple[float, float, float]:
    """The outside sizes of a drawer box: its width - the inner width of the carcass less
    the room of a runner at each side - its depth, the length of a runner, and its
    height, the front less `DRAWER_DROP`."""
    inner = float(s.width) - 2.0 * float(s.t)
    return (inner - 2.0 * RUNNER_GAP, runner_length(s),
            _front_height(s, int(s.drawers)) - DRAWER_DROP)


def _check_front(s) -> None:
    """The sizes of the front, checked: `ValueError` for a door or a drawer that cannot
    be built."""
    front = str(s.front or "none").strip().lower()
    if front not in FRONT_KINDS:
        raise ValueError(tr('The front is "none" (nothing), "doors" or "drawers".'))
    if float(s.front_t) and not MIN_THICKNESS <= float(s.front_t) <= MAX_THICKNESS:
        raise ValueError(tr("The front is between 6 and 40 mm thick, or 0 for the thickness "
                            "of the panels."))
    if front == "none":
        return
    if front == "doors":
        if not 0 <= int(s.doors) <= 2:
            raise ValueError(tr("A cabinet has one or two doors."))
        if _door_width(s) < MIN_DOOR_W:
            raise ValueError(tr("A door must be at least 150 mm wide."))
        if _front_frame(s)[3] < MIN_DOOR_H:
            raise ValueError(tr("A door must be at least 250 mm high to take a hinge."))
        return
    if not 1 <= int(s.drawers) <= MAX_DRAWERS:
        raise ValueError(tr("A cabinet has between 1 and 8 drawers."))
    if not 0.0 < float(s.drawer_t) <= MAX_THICKNESS:
        raise ValueError(tr("The drawer box is between 6 and 40 mm thick."))
    bw, _bd, bh = _box_sizes(s)
    if bh <= 0.0:
        raise ValueError(tr("A drawer front must be more than 40 mm high to take a box."))
    if bw - 2.0 * float(s.drawer_t) <= 0.0:
        raise ValueError(tr("The drawers are too narrow for a box."))


def _corner_dowels(length) -> list[float]:
    """The places of the dowels along a joint of `length` mm of a drawer box: the two of
    `_joint_positions`, moved inside a joint that is too short for `DOWEL_EDGE` at each end."""
    out = _joint_positions(length)
    if float(length) <= 2.0 * DOWEL_EDGE:
        out = [0.25 * float(length), 0.75 * float(length)]
    return out


# --------------------------------------------------------------------------
#  what goes into a panel
# --------------------------------------------------------------------------

@dataclass
class Pocket:
    """A rectangle milled into one face of a panel, with its depth in millimetres."""

    pts: np.ndarray
    depth: float
    face: str = TOP


@dataclass
class Hole:
    """A round hole in a face of a panel: where its centre is, how wide and how deep."""

    centre: np.ndarray
    d: float
    depth: float


@dataclass(eq=False)
class CabinetPanel(boxgen.Panel):
    """A panel of a cabinet: the cut panel plus the work that goes into it.

    It is a `boxgen.Panel`, so everything that takes the panels of a box takes these as
    well. The three extras are in the frame of the panel itself, so a panel with its
    holes and pockets moves as one part: `pockets` the rabbets for the back, `drills`
    the holes that are made in the face of the panel (shelf pins, dowels, screws) and
    `marks` the holes that cannot be made on a flatbed router (the end grain), which are
    no more than a reference for the hand drill.
    """

    pockets: list = field(default_factory=list)
    drills: list = field(default_factory=list)
    marks: list = field(default_factory=list)


def _rect(u0, v0, a, b) -> np.ndarray:
    """The closed rectangle (u0, v0) to (u0 + a, v0 + b), counter-clockwise."""
    return np.array([[u0, v0], [u0 + a, v0], [u0 + a, v0 + b], [u0, v0 + b]], dtype=float)


def _panel(name, a, b, matrix, t, pockets=(), drills=(), marks=()) -> CabinetPanel:
    """One panel: a rectangle of `a` × `b`, put in the cabinet by `matrix`."""
    return CabinetPanel(name, VPath(_rect(0.0, 0.0, a, b), True, filled=True),
                        matrix, float(t), {}, list(pockets), list(drills), list(marks))


def _joint_positions(length) -> list[float]:
    """The places of the dowels along a joint of `length` mm, from its front end.

    Two for a short joint, three once it is longer than `LONG_JOINT`: the first at
    `DOWEL_EDGE` from the front edge, the last as much from the back edge and, for
    three, one in the middle of the joint.
    """
    L = float(length)
    out = [DOWEL_EDGE, L - DOWEL_EDGE]
    if L > LONG_JOINT:
        out.append(0.5 * L)
    return out


def _pin_rows(height) -> list[float]:
    """The heights of the shelf-pin rows: from 96 mm above the bottom on the 32 mm grid,
    the last one at most 96 mm below the top."""
    out, z = [], float(PIN_END)
    while z <= height - PIN_END + 1e-9:
        out.append(z)
        z += PIN_PITCH
    return out


def _pin_holes(height, depth, spans, joint_holes, wins=()) -> list[Hole]:
    """The shelf-pin holes of one side, in the frame of that side.

    Two columns, `PIN_EDGE` from the front and from the back edge, rows from 96 mm above
    the bottom to 96 mm below the top on the 32 mm grid. A row a fixed shelf covers is
    not drilled - the shelf is fixed there and a pin would do nothing - and neither is a
    hole that would run into a hole of a joint or of a hinge plate (`wins`), so that the
    8 mm of a dowel keeps its `HOLE_CLEAR` of material to the 5 mm of a pin."""
    cols = [PIN_EDGE, depth - PIN_EDGE]
    out = []
    for z in _pin_rows(height):
        if any(lo - 1e-9 <= z <= hi + 1e-9 for lo, hi in spans):
            continue                                    # the fixed shelf sits here
        for y in cols:
            q = np.array([y, z], dtype=float)
            if any(float(np.hypot(*(q - np.asarray(h.centre, float)))) <
                   0.5 * (PIN_D + float(h.d)) + HOLE_CLEAR for h in list(joint_holes) + list(wins)):
                continue                                # a hole of a joint or of a hinge is here
            out.append(Hole(q, PIN_D, PIN_DEPTH))
    return out


# --------------------------------------------------------------------------
#  the panels
# --------------------------------------------------------------------------

def _door_parts(s) -> tuple[list[CabinetPanel], list[Hole], list[Hole]]:
    """The doors of a carcass, and the screw holes of their hinges in the two sides.

    Every door closes in front of the carcass, its inside face against the front of the
    sides, and gets its cup-hinge bores in that inside face. The first door hangs on the
    left side and the second on the right, so the bores stand at the hinge edge of each
    and the sides get the holes of their mounting plates - which the shelf pins then
    keep clear of.
    """
    x0, z0, _w, h = _front_frame(s)
    each, n = _door_width(s), _door_count(s)
    front_t = float(s.front_t)
    parts, left, right = [], [], []
    for i in range(n):
        u = x0 + i * (each + FRONT_GAP)
        hinge_right = i == n - 1 and n > 1               # a single door hangs on the left
        edge = each - CUP_EDGE if hinge_right else CUP_EDGE
        name = f"door {i + 1}"
        parts.append(_panel(name, each, h,
                            boxgen._matrix(boxgen.X, boxgen.Z, -boxgen.Y, (u, 0.0, z0)),
                            front_t,
                            [Pocket(circle_loop(np.array([edge, v], dtype=float), 0.5 * CUP_D),
                                    CUP_DEPTH, BOTTOM) for v in _hinge_heights(h)]))
        (right if hinge_right else left).extend(_plate_holes(z0, h))
    return parts, left, right


def _drawer_parts(s) -> list[CabinetPanel]:
    """The fronts of the drawers and the box behind each of them, in the closed position.

    A drawer is a full-overlay front and a box that stands behind it between the two
    sides, `RUNNER_GAP` clear of each on the side-mount runners. The box has two sides
    along the depth, a front and a back between them, joined like a carcass with a dowel
    or a screw in every corner, and a bottom that sits in a groove of `GROOVE_H` ×
    `GROOVE_D` along the inside faces of those four, `GROOVE_UP` above their lower edge.
    """
    dt, front_t = float(s.drawer_t), float(s.front_t)
    dowel = str(s.joint).strip().lower() == "dowel"
    hole_d = DOWEL_D if dowel else SCREW_D
    face_depth = min(DOWEL_DEPTH, dt) if dowel else dt + THROUGH
    end_depth = END_DEPTH if dowel else PILOT_DEPTH
    x0, z0, w, _h = _front_frame(s)
    n, fh = int(s.drawers), _front_height(s, int(s.drawers))
    bw, bd, bh = _box_sizes(s)
    inner = bw - 2.0 * dt                     # the length of the front and the back of a box
    bx = float(s.t) + RUNNER_GAP              # where the box starts, inside the left side
    parts = []
    for i in range(n):
        fz = z0 + i * (fh + FRONT_GAP)
        bz = fz + 0.5 * (fh - bh)
        parts.append(_panel(f"drawer front {i + 1}", w, fh,
                            boxgen._matrix(boxgen.X, boxgen.Z, -boxgen.Y, (x0, 0.0, fz)),
                            front_t))
        # -- the groove the bottom sits in: a strip along the inside face of the panel
        sides = [("side left", bx, TOP), ("side right", bx + bw - dt, BOTTOM)]
        for side, x, face in sides:
            parts.append(_panel(f"drawer {i + 1} {side}", bd, bh,
                                boxgen._matrix(boxgen.Y, boxgen.Z, boxgen.X, (x, 0.0, bz)),
                                dt, [Pocket(_rect(0.0, GROOVE_UP, bd, GROOVE_H), GROOVE_D, face)],
                                [Hole(np.array([q, v], dtype=float), hole_d, face_depth)
                                 for q in (DOWEL_EDGE, bd - DOWEL_EDGE)
                                 for v in _corner_dowels(bh)]))
        # -- the front and the back of the box: between the two sides, in the end grain
        marks = [Hole(np.array([u, v], dtype=float), hole_d, end_depth)
                 for u in (0.0, inner) for v in _corner_dowels(bh)]
        ends = [("box front", 0.0, TOP), ("box back", bd - dt, BOTTOM)]
        for name, y, face in ends:
            parts.append(_panel(f"drawer {i + 1} {name}", inner, bh,
                                boxgen._matrix(boxgen.X, boxgen.Z, boxgen.Y,
                                               (bx + dt, y, bz)),
                                dt, [Pocket(_rect(0.0, GROOVE_UP, inner, GROOVE_H),
                                            GROOVE_D, face)], [], marks))
        # -- the bottom: in the four grooves, so it reaches GROOVE_D into each of them
        parts.append(_panel(f"drawer {i + 1} bottom", inner + 2.0 * GROOVE_D,
                            bd - 2.0 * dt + 2.0 * GROOVE_D,
                            boxgen._matrix(boxgen.X, boxgen.Y, boxgen.Z,
                                           (bx + dt - GROOVE_D, dt - GROOVE_D,
                                            bz + GROOVE_UP)),
                            BOTTOM_T))
    return parts


def cabinet_panels(spec) -> list[CabinetPanel]:
    """The panels of a carcass: left and right side, top, bottom, the fixed shelves,
    the back, the plinth and the front, each in its place in the cabinet.

    The sides run the full height and depth, the top, the bottom and the shelves are
    `width - 2t` long and sit between them; with an inset back the sides, the top and
    the bottom get their rabbet and the back is cut to the sizes in the module
    docstring. Every panel carries the holes and pockets of its own frame, so
    `cabinet_drawing` and `cabinet_solids` can put them where they belong.

    With `front` "doors" the doors come last, closed in front of the carcass, and with
    "drawers" the drawer fronts and their boxes. A drawer takes the place of a shelf, so
    with "drawers" the fixed shelves and their pin holes are left out.
    """
    s = _sizes(spec)
    W, D, H, t = float(s.width), float(s.depth), float(s.height), float(s.t)
    back, back_t, plinth = str(s.back).strip().lower(), float(s.back_t), float(s.plinth)
    joint = str(s.joint).strip().lower()
    front = str(s.front).strip().lower()
    inset = back == "inset"
    groove = back_t + GROOVE_PLAY               # the width of the rabbet, along the edge
    reach = RABBET - EDGE_PLAY                  # how far the back reaches into the rabbet
    shelf_d = D - groove - SHELF_CLEAR if inset else D

    # -- the boards between the two sides: (name, the z of its underside, its depth).
    #    The top and the bottom reach to the back edge and take the rabbet; a shelf
    #    stops in front of the back and takes none. With drawers there is no shelf: the
    #    boxes stand where the shelves would be.
    inner = W - 2.0 * t                         # the length of the boards between the sides
    floor, ceiling = plinth + t, H - t
    n = 0 if front == "drawers" else int(s.shelves)
    shelves = [(SHELF_NAME.format(n=i + 1), floor + (ceiling - floor) * (i + 1) / (n + 1),
                shelf_d) for i in range(n)]
    boards = [("top", ceiling, D), ("bottom", plinth, D)] + shelves

    # -- the joints: every board is joined to a side along its end grain
    hole_d = DOWEL_D if joint == "dowel" else SCREW_D
    face_depth = DOWEL_DEPTH if joint == "dowel" else t + THROUGH
    end_depth = END_DEPTH if joint == "dowel" else PILOT_DEPTH
    joint_holes, end_marks = [], {}
    for name, z0, length in boards:
        places = _joint_positions(length)
        mid = z0 + 0.5 * t
        joint_holes += [Hole(np.array([q, mid], dtype=float), hole_d, face_depth)
                        for q in places]
        end_marks[name] = [Hole(np.array([u, q], dtype=float), hole_d, end_depth)
                           for u in (0.0, inner) for q in places]
    spans = [(z0, z0 + t) for _n, z0, _d in shelves]
    fronts, plate_left, plate_right = [], [], []
    if front == "doors":
        fronts, plate_left, plate_right = _door_parts(s)
    elif front == "drawers":
        fronts = _drawer_parts(s)
    pins = (_pin_holes(H, D, spans, joint_holes, plate_left)
            if s.shelf_pins and front != "drawers" else [])

    # -- the sides: the same frame on both, the thickness toward the outside of the
    #    cabinet, so the inner face of the left side is at local z = t and the one of
    #    the right side at local z = 0, and the rabbet is on that face
    sides = [("left side", 0.0, TOP), ("right side", W - t, BOTTOM)]
    plates = [plate_left, plate_right]
    parts = []
    for (name, x, face), plate in zip(sides, plates):
        rabbet = [Pocket(_rect(D - groove, 0.0, groove, H), RABBET, face)] if inset else []
        parts.append(_panel(name, D, H,
                            boxgen._matrix(boxgen.Y, boxgen.Z, boxgen.X, (x, 0.0, 0.0)),
                            t, rabbet, list(joint_holes) + list(pins) + list(plate)))
    for name, z0, length in boards:
        rabbet = inset and name in ("top", "bottom")
        pockets = [Pocket(_rect(0.0, D - groove, inner, groove), RABBET,
                          BOTTOM if name == "top" else TOP)] if rabbet else []
        parts.append(_panel(name, inner, length,
                            boxgen._matrix(boxgen.X, boxgen.Y, boxgen.Z, (t, 0.0, z0)),
                            t, pockets, [], end_marks[name]))

    if inset:
        # -- the back: in the rabbets, with EDGE_PLAY at the bottom of each of them, and
        #    centred in the width of the rabbet (the frame runs from the back edge to
        #    the front, so the offset is the back face of the back)
        front = D - 0.5 * (groove + back_t)
        parts.append(_panel("back", W - 2.0 * t + 2.0 * reach, H - plinth - 2.0 * t + 2.0 * reach,
                            boxgen._matrix(boxgen.X, boxgen.Z, -boxgen.Y,
                                           (t - reach, front + back_t, plinth + t - reach)),
                            back_t))
    if plinth > 0.0:
        # -- the plinth board: under the bottom, between the sides, set back from the front
        parts.append(_panel("plinth", inner, plinth,
                            boxgen._matrix(boxgen.X, boxgen.Z, -boxgen.Y,
                                           (t, PLINTH_SETBACK + t, 0.0)),
                            t))
    parts.extend(fronts)
    return parts


# --------------------------------------------------------------------------
#  to worksheet and 3D model
# --------------------------------------------------------------------------

def _placements(parts, gap) -> list[np.ndarray]:
    """Where each panel lies on the worksheet: side by side, by the rule of
    `boxgen.panels_to_drawing`, so the holes can follow their own panel."""
    out, x = [], 0.0
    for p in parts:
        pts = p.points
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        out.append(np.array([x - float(lo[0]), -float(lo[1])], dtype=float))
        x += float(hi[0] - lo[0]) + max(0.0, float(gap))
    return out


def _depth_layer(dr, base, op, depth, tool_d=None) -> str:
    """The name of the layer of one depth, made when it is not there yet.

    `vector2d` keeps the settings of an operation on the layer and not on the path, so
    every depth gets a layer of its own: "Pocket 10 mm", "Drill 12 mm".
    """
    name, color = _LAYERS[op]
    lay_name = "{base} {depth:g} mm".format(base=base, depth=float(depth))
    lay = dr.ensure_layer(lay_name, color, op)
    lay.params["depth"] = float(depth)
    if tool_d:
        lay.params["tool_d"] = float(tool_d)
    return lay_name


def cabinet_drawing(spec, gap=20.0, layer=None, labels=True, height=4.0) -> Drawing:
    """The carcass as a worksheet: every panel with its pockets, its holes and its marks.

    The outlines go on `layer` (the default mill-outside layer in the current language)
    and the panel names, as small text in the middle, on the engrave layer. Every path of
    a panel gets the same source number, pockets, drill holes, marks and engraving
    alike, so arranging or nesting moves a panel with all its work as one part - the same
    rule `boxgen.panels_to_drawing` follows for the engraving of a box, and the same
    order: the panels side by side with `gap` in between, so a caller can nest them on a
    sheet afterwards.

    The pockets and the drill holes stand on a layer per depth ("Pocket 10 mm",
    "Drill 12 mm"), because a worksheet keeps the settings of an operation on the layer
    and not on the path; the marks of the end grain go on "Guides", which no machine
    exports.
    """
    s = _spec(spec)
    parts = cabinet_panels(s)
    outside = layer or _LAYERS["mill_outside"][0]
    engrave = _LAYERS["engrave"][0]
    guides = _LAYERS["none"][0]
    dr = Drawing()
    if layer:
        dr.ensure_layer(outside, _LAYERS["mill_outside"][1], "mill_outside")
    if labels:
        dr.ensure_layer(engrave, _LAYERS["engrave"][1], "engrave")
    if any(p.marks for p in parts):
        dr.ensure_layer(guides, _LAYERS["none"][1], "none")
    for src, (part, off) in enumerate(zip(parts, _placements(parts, gap)), start=1):
        # the outline is cut clean through its own sheet - an 18 mm side and an 8 mm back
        # each on a layer of their own depth - unless the caller names the layer
        cut = layer or _depth_layer(dr, outside, "mill_outside",
                                    float(part.thickness) + THROUGH, s.tool_d)
        dr.add_path(np.asarray(part.points, dtype=float) + off, closed=True,
                    layer=cut, filled=True, src=src)
        if labels:
            for loop in boxgen.label_loops(part, height):
                dr.add_path(loop + off, closed=True, layer=engrave, filled=True, src=src)
        for pocket in part.pockets:
            lay = _depth_layer(dr, _LAYERS["pocket"][0], "pocket", pocket.depth, s.tool_d)
            dr.add_path(np.asarray(pocket.pts, dtype=float) + off, closed=True,
                        layer=lay, filled=True, src=src)
        for hole in part.drills:
            lay = _depth_layer(dr, _LAYERS["drill"][0], "drill", hole.depth)
            _add_hole(dr, hole, off, lay, src)
        for hole in part.marks:
            _add_hole(dr, hole, off, guides, src)
    return dr


def _add_hole(dr, hole, off, lay, src):
    """One hole as a circle, with its centre and its radius in the settings of the path."""
    q = np.asarray(hole.centre, dtype=float) + off
    dr.add_path(circle_loop(q, 0.5 * float(hole.d)), closed=True, layer=lay, filled=True,
                src=src, meta={"center": list(q), "radius": 0.5 * float(hole.d)})


def cabinet_solids(spec) -> list:
    """Every panel of the carcass as a solid, in its place in the model.

    As `boxgen.panels_to_manifolds`, but with the pockets cut out of the extrusion
    first: a rabbet at the edge of a panel is not in its outline, so a plain extrusion
    would fill the groove and the back would stand in the sides. The holes are left out
    of the solids - they are a few millimetres in an 18 mm panel and the router makes
    them from the drawing - so the union of the solids is the carcass without them.
    """
    out = []
    for p in cabinet_panels(spec):
        cs = mf.CrossSection([np.ascontiguousarray(p.points, dtype=float)], mf.FillRule.NonZero)
        man = cs.extrude(float(p.thickness))
        for pocket in p.pockets:
            depth = min(float(p.thickness), max(0.0, float(pocket.depth)))
            if depth <= 0.0:
                continue
            cut = mf.Manifold.extrude(
                mf.CrossSection([np.ascontiguousarray(pocket.pts, dtype=float)],
                                mf.FillRule.NonZero), depth)
            if pocket.face != BOTTOM:
                cut = cut.translate((0.0, 0.0, float(p.thickness) - depth))
            man = man - cut
        out.append(man.transform(np.ascontiguousarray(p.matrix()[:3], dtype=np.float64)))
    return out


def _drawer_of(name) -> str | None:
    """The number of the drawer a panel belongs to, or None when it is no drawer."""
    m = _DRAWER_OF_RE.match(str(name))
    return m.group(1) if m else None


def model_parts(panels) -> list[tuple[str, list[int]]]:
    """The groups of the 3D model: the name of the group and the indices of its panels.

    Every door is a group of its own and so is every drawer - its front and its box -
    because a drawer is one piece of furniture and not six panels; every other panel is
    a group of its own as well. The panels of a drawer follow their front, so a group is
    always a run of panels in `panels`.
    """
    out, i = [], 0
    while i < len(panels):
        n = _drawer_of(panels[i].name)
        if n is None:
            out.append((str(panels[i].name), [i]))
            i += 1
            continue
        take = [i]
        while i + 1 < len(panels) and _drawer_of(panels[i + 1].name) == n:
            take.append(i + 1)
            i += 1
        out.append((f"drawer {n}", take))
        i += 1
    return out


# --------------------------------------------------------------------------
#  the cut list
# --------------------------------------------------------------------------

def cut_list(spec) -> list[dict]:
    """The panels of the carcass as rows for the cut list: name, count, length, width,
    thickness and notes, in mm.

    Length is the longer of the two sides of a panel, width the shorter, so a row reads
    as the sheet it needs. The note of a panel with holes in the end grain says what the
    hand drill has to do there, because the router cannot; a door says how many cup-hinge
    bores it gets and a side of a drawer box the length of its runner.
    """
    s = _sizes(spec)
    joint = str(s.joint).strip().lower()
    runner = runner_length(s) if str(s.front).strip().lower() == "drawers" else 0.0
    rows = []
    for p in cabinet_panels(s):
        pts = p.points
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        a, b = float(hi[0] - lo[0]), float(hi[1] - lo[1])
        note = ""
        if p.marks:
            note = END_NOTES[joint].format(n=max(1, len(p.marks) // 2))
        if _DOOR_RE.match(str(p.name)):
            note = FRONT_NOTES["door"].format(d=CUP_D)
        elif runner and _DRAWER_PART_RE.match(str(p.name)):
            note = FRONT_NOTES["runner"].format(d=runner)
        rows.append({"name": p.name, "count": 1, "length": max(a, b), "width": min(a, b),
                     "thickness": float(p.thickness), "notes": note})
    return rows