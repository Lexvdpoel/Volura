"""Cam automata: a crank-driven box of moving toys for the laser.

No Qt in this file. It gives the automaton as the flat parts to cut from sheet, as boxgen
panels for the 3D preview and as the layout on the worksheet, so it can be tested on its
own and reused by the worksheet.

A **cam automaton** is an open box - a base, a top and two end walls joined with tab-and-
slot joints, front and back open so you can see inside - with a **crankshaft**, a dowel
through a hole in each end wall at 0.4 × the height, carrying **cams**: flat plates with a
centre hole on the shaft, glued on at the angles you choose. Every cam is the follower
path r(φ) = base radius + lift × f(φ), sampled at 2°: an **eccentric** rises and falls
smoothly like a sine, a **snail** rises slowly over 330° and drops suddenly, an **egg**
dwells and then makes one bump over 120°, a **double** goes up and down twice per turn.
Above each cam stands a **follower**: a flat strip in a guide slot of the top with a round
**foot** glued across it that rides on its cam, and a **platform** on top for the figure.
A **crank** arm with a handle dowel turns the shaft.

What goes wrong is a `ValueError` with a word the user can act on: a size, sheet, shaft,
cam or lift outside its range, cams too big for the frame or too many for the width, or a
cam kind that does not exist.
"""
from __future__ import annotations

import math

import numpy as np

from . import boxgen, egg_crate
from .i18n import tr
from .vector2d import TOL, arc_points

#: mm, the frame may not be narrower, deeper or taller than this
SIZE_MIN = 60.0
SIZE_MAX = 300.0
WIDTH_DEFAULT = 120.0
DEPTH_DEFAULT = 80.0
HEIGHT_DEFAULT = 100.0
#: mm, the sheet may not be thinner or thicker than this
T_MIN = 3.0
T_MAX = 6.0
T_DEFAULT = 4.0
#: mm, the room on a joint
FIT_MIN = 0.0
FIT_MAX = 0.5
FIT_DEFAULT = 0.1
#: mm, the crankshaft dowel may not be thinner or fatter than this
SHAFT_MIN = 3.0
SHAFT_MAX = 10.0
SHAFT_DEFAULT = 6.0
#: the number of cams on the shaft and its default kinds, spread along the shaft
CAMS_MIN = 1
CAMS_MAX = 4
CAMS_DEFAULT = 2
KINDS_DEFAULT = ("eccentric", "snail")
#: mm, the cam may not be smaller or bigger than this
CAM_MIN = 20.0
CAM_MAX = 80.0
CAM_DEFAULT = 40.0
#: mm, the rise of the follower may not be smaller or bigger than this
LIFT_MIN = 5.0
LIFT_MAX = 30.0
LIFT_DEFAULT = 15.0

#: the cam kinds, as the dialog offers them
KINDS = ("eccentric", "snail", "egg", "double")
#: the follower rises by this much over this many degrees of a snail, then drops back
SNAIL_RISE = 330.0
#: ... and an egg makes its one bump over this many degrees
EGG_BUMP = 120.0
#: the cam profile is sampled every this many degrees
STEP = 2.0

#: the part of the height the shaft stands above the bottom of the frame
SHAFT_F = 0.4
#: mm, the shaft sticks out of the right wall for the crank
CRANK_OUT = 20.0
#: mm, the handle hole of the crank arm stands this far from the shaft hole
CRANK_REACH = 40.0
#: mm, the diameter of the handle hole and of the handle dowel
HANDLE_D = 6.0
#: mm, the handle dowel is this long
HANDLE_L = 25.0
#: mm, the follower rod sticks out this far above the top at the lowest point of its cam
STICK_OUT = 15.0
#: the platform on top of a follower is a disc of this diameter, mm
PLATFORM_D = 30.0
#: the foot of a follower is a disc of this part of the cam diameter
FOOT_F = 0.4
#: mm of room a cam keeps to the walls and to the other cams beside it
CAM_ROOM = 10.0

#: mm between two parts on the worksheet
CUT_GAP = 5.0
#: the parts per row of the layout on the worksheet
CUT_ROW = 4
#: mm, the widest layout on the worksheet may be, next to the widest part
CUT_MAX = 600.0


class _Labels:
    """The names of the parts, as the 3D model shows them - translated when they are
    asked for, so they follow the language the user picks after start-up."""

    _TEXT = {"base": lambda: tr("Frame base"), "top": lambda: tr("Frame top"),
             "wall": lambda: tr("End wall"), "cam": lambda: tr("Cam"),
             "follower": lambda: tr("Follower"), "foot": lambda: tr("Foot"),
             "platform": lambda: tr("Platform"), "crank": lambda: tr("Crank"),
             "shaft": lambda: tr("Crankshaft"), "handle": lambda: tr("Crank handle")}

    def __getitem__(self, kind) -> str:
        return self._TEXT[kind]()

    def keys(self):
        return self._TEXT.keys()


#: the names of the parts, as the 3D model shows them
PANEL_LABELS = _Labels()


# --------------------------------------------------------------------------
#  the cam profiles
# --------------------------------------------------------------------------

def _shape(kind) -> str:
    """The cam kind in lower case, or the error for a kind that does not exist."""
    k = str(kind or "").strip().lower()
    if k not in KINDS:
        raise ValueError(tr('A cam is "eccentric" (smooth up and down), "snail" (slow '
                            'rise, sudden fall), "egg" (one bump) or "double" (up and '
                            'down twice).'))
    return k


def _rise(kind: str, phi: np.ndarray) -> np.ndarray:
    """The part of the lift the follower has risen at the cam angle `phi` (radians):
    0 at the lowest point of the cam and 1 at the highest, for every kind."""
    f = np.mod(phi, 2.0 * math.pi)
    if kind == "eccentric":                     # smooth up and down, like a sine
        return 0.5 * (1.0 - np.cos(f))
    if kind == "snail":                         # slow rise over 330°, sudden fall
        deg = np.degrees(f)
        return np.where(deg < SNAIL_RISE, deg / SNAIL_RISE,
                        (360.0 - deg) / (360.0 - SNAIL_RISE))
    if kind == "egg":                           # dwell, then one bump over 120°
        deg = np.degrees(f)
        bump = np.where(deg < EGG_BUMP, 0.5 * (1.0 - np.cos(np.radians(deg * 360.0
                                                                             / EGG_BUMP))),
                        0.0)
        return bump
    # double: two lobes, up and down twice per turn
    return 0.5 * (1.0 - np.cos(2.0 * f))


def motion(kind, lift, phase=0.0, angles=0.0) -> np.ndarray:
    """How far the follower of one cam stands above its lowest point over a turn of the
    shaft: `angles` in degrees (one number or an array), `phase` the angle the cam is
    glued on at, `lift` the rise of the follower in millimetres. At angle 0 the follower
    rests on the cam as the automaton shows it."""
    k = _shape(kind)
    a = np.mod(np.asarray(angles, dtype=float) + float(phase), 360.0)
    return float(lift) * _rise(k, np.radians(a))


def _cam_radius(kind: str, cam: float, lift: float, shaft: float, phis) -> np.ndarray:
    """The radius of the cam profile: the base radius - half the cam less half the lift,
    kept at least half a shaft plus 5 mm for the centre hole - plus the rise of the
    kind, at the cam angles `phis` in radians."""
    base = max(0.5 * float(cam) - 0.5 * float(lift), 0.5 * float(shaft) + 5.0)
    return base + float(lift) * _rise(kind, np.asarray(phis, dtype=float))


def _profile(kind: str, cam: float, lift: float, shaft: float) -> np.ndarray:
    """The closed outline of one cam: the follower path r(φ) sampled every `STEP`
    degrees, in the plane of the cam with the shaft hole in the middle."""
    phis = np.radians(np.arange(0.0, 360.0, STEP))
    r = _cam_radius(kind, cam, lift, shaft, phis)
    return np.ascontiguousarray(np.column_stack([r * np.cos(phis), r * np.sin(phis)]))


def _rest_heights(loop: np.ndarray, betas, z_shaft: float, half: float) -> np.ndarray:
    """The height of the highest point of a cam under the foot of a follower, for every
    turn angle in `betas` (radians): the highest z of the profile within |y| <= half of
    the shaft - the points of the outline inside that band and where it crosses its
    edges - so the flat foot of the follower rests on the cam without cutting it."""
    u, v = loop[:, 0], loop[:, 1]
    cos_b, sin_b = np.cos(betas)[:, None], np.sin(betas)[:, None]
    ys = u * cos_b - v * sin_b
    zs = z_shaft + u * sin_b + v * cos_b
    best = np.where(np.abs(ys) <= half, zs, -np.inf).max(axis=1)
    yb, zb = np.roll(ys, -1, axis=1), np.roll(zs, -1, axis=1)
    for level in (half, -half):
        cross = (ys - level) * (yb - level) < 0.0
        if cross.any():
            s = (level - ys) / (yb - ys)
            zc = np.where(cross, zs + s * (zb - zs), -np.inf)
            best = np.maximum(best, zc.max(axis=1))
    return best


# --------------------------------------------------------------------------
#  the outlines of the frame
# --------------------------------------------------------------------------

def _rect(u0, v0, u1, v1) -> np.ndarray:
    """One rectangular hole, as a closed loop."""
    return np.ascontiguousarray(np.array([[u0, v0], [u1, v0], [u1, v1], [u0, v1]],
                                         dtype=float))


def _circle(u_c, v_c, dia) -> np.ndarray:
    """One round hole of `dia`, as a closed loop."""
    return boxgen._hole_circle(u_c, v_c, dia)[0]


def _base_outline(width, depth) -> np.ndarray:
    """The closed contour of the base or the top: the rectangle; the slots for the tabs
    of the walls and the guide slots of the followers are holes in it."""
    return np.ascontiguousarray(np.array([[0.0, 0.0], [width, 0.0], [width, depth],
                                          [0.0, depth]], dtype=float))


def _wall_outline(depth, height, tab_l, tab_ys, tab_d) -> np.ndarray:
    """The closed contour of an end wall: a rectangle `depth` wide and `height - 2 × tab_d`
    tall between the base and the top, with a tab hanging down and one reaching up at
    every `tab_ys`, the tabs that pass through the slots of the base and the top."""
    y0, y1 = -0.5 * depth, 0.5 * depth
    pts: list = [(y0, tab_d)]
    for y_c in sorted(tab_ys):
        a, b = y_c - 0.5 * tab_l, y_c + 0.5 * tab_l
        pts += [(a, tab_d), (a, 0.0), (b, 0.0), (b, tab_d)]
    pts += [(y1, tab_d), (y1, height - tab_d)]
    for y_c in sorted(tab_ys, reverse=True):          # the top edge, walked right to left
        a, b = y_c - 0.5 * tab_l, y_c + 0.5 * tab_l
        pts += [(b, height - tab_d), (b, height), (a, height), (a, height - tab_d)]
    pts += [(y0, height - tab_d)]
    return boxgen._clean(np.asarray(pts, dtype=float))


def _follower_outline(rod_w, rod_l, tab) -> np.ndarray:
    """The closed contour of a follower rod: a strip `rod_w` wide and `rod_l` long with
    a tab of `tab` on top that goes into the slot of the platform."""
    a, b = 0.5 * (rod_w - tab), 0.5 * (rod_w + tab)
    return boxgen._clean(np.asarray([[0.0, 0.0], [rod_w, 0.0], [rod_w, rod_l],
                                     [b, rod_l], [b, rod_l + tab], [a, rod_l + tab],
                                     [a, rod_l], [0.0, rod_l]], dtype=float))


def _crank_outline(width, reach) -> np.ndarray:
    """The closed contour of the crank arm: a bar `reach` long between the shaft hole and
    the handle hole with rounded ends, so the holes keep material all round them."""
    r = 0.5 * width
    right = arc_points(np.array([reach + r, r]), r, -0.5 * math.pi, 0.5 * math.pi, TOL / 4.0)
    left = arc_points(np.array([-r, r]), r, 0.5 * math.pi, 1.5 * math.pi, TOL / 4.0)
    pts = np.concatenate([right, [[reach + r, width], [-r, width]], left])
    return boxgen._clean(np.asarray(pts, dtype=float))


def _disc(dia) -> np.ndarray:
    """One round part of `dia`, as a closed loop around the origin."""
    return _circle(0.0, 0.0, dia)


# --------------------------------------------------------------------------
#  the automaton
# --------------------------------------------------------------------------

def automaton(width=WIDTH_DEFAULT, depth=DEPTH_DEFAULT, height=HEIGHT_DEFAULT, t=T_DEFAULT,
              fit=FIT_DEFAULT, shaft=SHAFT_DEFAULT, cams=CAMS_DEFAULT, kinds=None,
              cam=CAM_DEFAULT, lift=LIFT_DEFAULT) -> dict:
    """The crank-driven automaton box for the laser or the mill.

    `width`, `depth` and `height` are the outer sizes of the open frame in millimetres,
    `t` the thickness of the sheet, `fit` the room on a joint, `shaft` the diameter of the
    crankshaft dowel, `cams` the number of cams on the shaft, `kinds` one cam kind per
    cam (default "eccentric" and "snail", repeated for more), `cam` the diameter of the
    cams and `lift` the rise of the followers. The cams stand at evenly spread phases and
    the followers rest on their cams at angle 0.

    The result is `{"panels", "parts", "cut", "dowels", "motion", "size", "note"}`:

    - "panels": the parts as boxgen panels, in their place in the automaton with the
      shaft at angle 0 - base, top, two end walls, the cams, the followers with their
      feet and platforms and the crank - for the 3D preview;
    - "parts": the same parts flat, laid out on the worksheet, with the name of every
      part, its contour and its holes;
    - "cut": every loop of that layout, so a worksheet can put it on the cut layer;
    - "dowels": the crankshaft and the handle, as {"diameter", "length", "use"} dicts -
      the dowels are not parts;
    - "motion": the height of every follower above its lowest point over one turn of the
      shaft, in 2° steps from 0 to 358°, one list per cam - the height its flat foot
      really takes on the cam, which rounds off the sharp parts of `motion()`;
    - "size": the (width, depth, height) of the frame in millimetres;
    - "note": one line about how the cams go on the shaft.
    """
    width, depth, height = float(width), float(depth), float(height)
    t, fit, shaft = float(t), float(fit), float(shaft)
    cam, lift = float(cam), float(lift)
    cams = int(cams)
    for name, value, lo, hi in (("width", width, SIZE_MIN, SIZE_MAX),
                                ("depth", depth, SIZE_MIN, SIZE_MAX),
                                ("height", height, SIZE_MIN, SIZE_MAX)):
        if not lo <= value <= hi:
            raise ValueError(tr("The {name} of an automaton is between {lo} and {hi} mm.")
                             .format(name=name, lo=f"{lo:g}", hi=f"{hi:g}"))
    if not T_MIN <= t <= T_MAX:
        raise ValueError(tr("The sheet is between {lo} and {hi} mm thick.")
                         .format(lo=f"{T_MIN:g}", hi=f"{T_MAX:g}"))
    if not FIT_MIN <= fit <= FIT_MAX:
        raise ValueError(tr("The fit is between {lo} and {hi} mm.")
                         .format(lo=f"{FIT_MIN:g}", hi=f"{FIT_MAX:g}"))
    if not SHAFT_MIN <= shaft <= SHAFT_MAX:
        raise ValueError(tr("The shaft is between {lo} and {hi} mm across.")
                         .format(lo=f"{SHAFT_MIN:g}", hi=f"{SHAFT_MAX:g}"))
    if not CAMS_MIN <= cams <= CAMS_MAX:
        raise ValueError(tr("An automaton has between {lo} and {hi} cams.")
                         .format(lo=CAMS_MIN, hi=CAMS_MAX))
    if not CAM_MIN <= cam <= CAM_MAX:
        raise ValueError(tr("A cam is between {lo} and {hi} mm across.")
                         .format(lo=f"{CAM_MIN:g}", hi=f"{CAM_MAX:g}"))
    if not LIFT_MIN <= lift <= LIFT_MAX:
        raise ValueError(tr("The lift is between {lo} and {hi} mm.")
                         .format(lo=f"{LIFT_MIN:g}", hi=f"{LIFT_MAX:g}"))
    if kinds is None:
        kinds = [KINDS_DEFAULT[k % len(KINDS_DEFAULT)] for k in range(cams)]
    kinds = [str(k) for k in kinds]
    if len(kinds) != cams:
        raise ValueError(tr("There is one cam kind per cam: {n} cams need {n} kinds.")
                         .format(n=cams))
    for k in kinds:
        _shape(k)                               # an unknown kind raises here
    # -- the room of the cams: every cam takes its thickness plus the room beside it,
    #    and the walls take a sheet at either side of the width
    if cams * (t + CAM_ROOM) > width - 2.0 * t:
        raise ValueError(tr("There is no room for {n} cams in a box of {w} mm: make the "
                            "box wider or use fewer cams.")
                         .format(n=cams, w=f"{width:g}"))

    # -- the shaft: through a hole in each end wall at 0.4 × the height, sticking out
    #    of the right wall for the crank
    z_shaft = SHAFT_F * height
    base = max(0.5 * cam - 0.5 * lift, 0.5 * shaft + 5.0)   # the cam at its smallest
    r_max = base + lift                                   # the highest point a cam reaches
    if 2.0 * r_max > depth - 2.0 * t:
        raise ValueError(tr("The cams are too big for this frame: make the box deeper "
                            "or use smaller cams."))
    if z_shaft + r_max + t > height - t or z_shaft - r_max < t:
        # the foot would run into the top before the cam's highest point, or the cam
        # into the base below its lowest point
        raise ValueError(tr("The cams are too big for this frame: make the box taller "
                            "or use smaller cams."))

    # -- the cams along the shaft, their phases spread evenly, and the followers
    pitch = width / (cams + 1)
    xs = [-0.5 * width + pitch * (k + 1) for k in range(cams)]
    phases = [k * 360.0 / cams for k in range(cams)]
    tab_l = max(4.0 * t, depth / 5.0)           # the tabs of the walls and their slots
    tab_ys = [-0.25 * depth, 0.25 * depth]
    rod_w = 3.0 * t                             # the follower rod: a strip of sheet
    foot_d = FOOT_F * cam

    # -- the panels: base, top and the two end walls with the tabs and the slots
    slot_w = t + fit
    slot_l = tab_l + fit
    guide_w, guide_d = 3.0 * t + fit, t + fit   # the guide slot of a follower in the top
    wall_hole = _circle(0.0, z_shaft, shaft + fit)
    panels: list = []
    for v0, is_top in ((0.0, False), (height - t, True)):
        holes = []
        for cx in (0.5 * t, width - 0.5 * t):       # the tabs of the two walls
            for y_c in tab_ys:
                holes.append(_rect(cx - 0.5 * slot_w, depth * 0.5 + y_c - 0.5 * slot_l,
                                   cx + 0.5 * slot_w, depth * 0.5 + y_c + 0.5 * slot_l))
        if is_top:
            for x_k in xs:
                holes.append(_rect(x_k + 0.5 * width - 0.5 * guide_w,
                                   depth * 0.5 - 0.5 * guide_d,
                                   x_k + 0.5 * width + 0.5 * guide_w,
                                   depth * 0.5 + 0.5 * guide_d))
        panels.append(boxgen.HoledPanel(
            PANEL_LABELS["top"] if is_top else PANEL_LABELS["base"],
            boxgen.VPath(_base_outline(width, depth), True, filled=True),
            boxgen._matrix(boxgen.X, boxgen.Y, boxgen.Z, (-0.5 * width, -0.5 * depth, v0)),
            t, {}, holes))
    for sx, name in ((-0.5 * width, PANEL_LABELS["wall"]),
                     (0.5 * width - t, PANEL_LABELS["wall"])):
        panels.append(boxgen.HoledPanel(
            name,
            boxgen.VPath(_wall_outline(depth, height, tab_l, tab_ys, t), True, filled=True),
            boxgen._matrix(boxgen.Y, boxgen.Z, boxgen.X, (sx, 0.0, 0.0)), t, {},
            [wall_hole]))

    # -- the cams, the followers with their feet and platforms, and the crank
    motions = []
    rests = []
    for kind, phase in zip(kinds, phases):
        loop = _profile(_shape(kind), cam, lift, shaft)
        betas = np.radians(90.0 - phase - np.arange(0.0, 360.0, STEP))
        rests.append(_rest_heights(loop, betas, z_shaft, 0.5 * foot_d))
    for k, (x_k, kind, phase) in enumerate(zip(xs, kinds, phases)):
        shape = _shape(kind)
        loop = _profile(shape, cam, lift, shaft)
        hole = _circle(0.0, 0.0, shaft - 0.1)
        beta = math.radians(90.0 - phase)       # the cam turned so the follower rests
        u_dir = np.array([0.0, math.cos(beta), math.sin(beta)])
        v_dir = np.array([0.0, -math.sin(beta), math.cos(beta)])
        panels.append(boxgen.HoledPanel(
            f"{PANEL_LABELS['cam']} {k + 1}", boxgen.VPath(loop, True, filled=True),
            boxgen._matrix(u_dir, v_dir, boxgen.X, (x_k - 0.5 * t, 0.0, z_shaft)),
            t, {}, [hole]))
        # the follower: the foot rests on the highest point of its cam under it at
        # angle 0, the rod goes up through the guide slot of the top - long enough to
        # stick out 15 mm above it at the lowest point of the cam - and the platform
        # stands on the rod
        rest = rests[k]
        z_foot = float(rest[0])
        rod_l = height + STICK_OUT - t - float(rest.min())
        z_rod = z_foot + t
        panels.append(boxgen.HoledPanel(
            f"{PANEL_LABELS['foot']} {k + 1}",
            boxgen.VPath(_disc(foot_d), True, filled=True),
            boxgen._matrix(boxgen.X, boxgen.Y, boxgen.Z, (x_k, 0.0, z_foot)), t, {}, []))
        panels.append(boxgen.Panel(
            f"{PANEL_LABELS['follower']} {k + 1}",
            boxgen.VPath(_follower_outline(rod_w, rod_l, t), True, filled=True),
            boxgen._matrix(boxgen.X, boxgen.Z, -boxgen.Y,
                           (x_k - 0.5 * rod_w, 0.5 * t, z_rod)), t, {}))
        s = 0.5 * (t + fit)                     # the slot the tab of the rod goes into
        panels.append(boxgen.HoledPanel(
            f"{PANEL_LABELS['platform']} {k + 1}",
            boxgen.VPath(_disc(PLATFORM_D), True, filled=True),
            boxgen._matrix(boxgen.X, boxgen.Y, boxgen.Z, (x_k, 0.0, z_rod + rod_l)),
            t, {}, [_rect(-s, -s, s, s)]))
        # the motion the follower really makes: its flat foot rides on the highest
        # point of the cam under it, which is not the radius straight above the shaft
        motions.append([float(z - rest.min()) for z in rest])

    # -- the crank: an arm with the shaft hole and the handle hole, 40 mm apart,
    #    standing on the shaft just outside the right wall, the handle to the front
    #    at angle 0
    arm_w = max(3.0 * t, shaft + 2.0 * t)
    crank_loop = _crank_outline(arm_w, CRANK_REACH)
    crank_holes = [_circle(0.0, 0.5 * arm_w, shaft + fit),
                   _circle(CRANK_REACH, 0.5 * arm_w, HANDLE_D + fit)]
    panels.append(boxgen.HoledPanel(
        PANEL_LABELS["crank"], boxgen.VPath(crank_loop, True, filled=True),
        boxgen._matrix(boxgen.Y, boxgen.Z, boxgen.X, (0.5 * width, 0.0, z_shaft)),
        t, {}, crank_holes))

    # -- the flat parts, laid out in rows on the worksheet, no wider than the widest part
    flat = [(p.name, np.asarray(p.points, dtype=float),
             [np.asarray(h, dtype=float) for h in getattr(p, "holes", ())]) for p in panels]
    boxes2 = [(q.min(axis=0), q.max(axis=0)) for _name, q, _holes in flat]
    wide = max(float(hi[0] - lo[0]) for lo, hi in boxes2)
    limit = max(CUT_MAX, wide)
    per_row = CUT_ROW
    while per_row > 1:
        cuts, _parts = _layout(flat, boxes2, per_row)
        if max(float(q[:, 0].max()) for q in cuts) <= limit:
            break
        per_row -= 1
    cut, parts = _layout(flat, boxes2, per_row)

    dowels = [{"diameter": shaft, "length": width + CRANK_OUT + t,
               "use": PANEL_LABELS["shaft"]},
              {"diameter": HANDLE_D, "length": HANDLE_L, "use": PANEL_LABELS["handle"]}]
    return {"panels": panels, "parts": parts, "cut": cut, "dowels": dowels,
            "motion": motions, "size": (width, depth, height),
            "note": tr("Glue the cams to the shaft at the angles shown and turn the "
                       "crank clockwise")}


def _layout(flat, boxes2, per_row):
    """The parts flat on the worksheet and every loop of them, in rows of `per_row`."""
    cut, parts = [], []
    for (name, loop, holes), shift in zip(flat, egg_crate._arrange(boxes2, CUT_GAP,
                                                                   per_row=per_row)):
        part = {"name": name,
                "loop": np.ascontiguousarray(loop + shift),
                "holes": [np.ascontiguousarray(q + shift) for q in holes]}
        parts.append(part)
        cut.append(part["loop"])
        cut += part["holes"]
    return cut, parts