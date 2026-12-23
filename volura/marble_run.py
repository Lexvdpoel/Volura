"""Marble runs: a wall board with a zigzag of ramps a marble rolls down, for the laser.

A marble run is cut flat from one sheet of the material you are working in:

* the **back board**, a rounded rectangle with the slots of every tab and the two
  keyhole hangers at the top - the run stands out of its front face;
* the **ramps**, rail plates that zigzag down the board: a floor plate `channel` wide
  (the marble plus 4 mm) lying sloped by `slope` degrees with its back edge against the
  board on two tabs through two slots along the slope line, a **guard strip** standing
  0.6 of the marble above the floor's front edge so the marble cannot fall off, and -
  for every ramp but the first - an **end wall** at its upper end so a marble that drops
  on the ramp does not bounce off backwards. The lower end of every ramp stops short of
  the board's edge margin by as much as the marble travels while it falls onto the ramp
  below, so that the marble lands on that ramp and not past the board;
* the **start funnel**, a V-shaped hopper of two plates on tabs above the upper end of
  the first ramp, where the marbles are dropped in;
* the **catch cup** under the last ramp: a floor on two tabs through the board and three
  walls - the sides on tabs through the floor, the front glued to their front edges -
  that collects the marbles where they land after the last ramp.

Everything is millimetres, the board lies in the XY plane with Y up and the ramps stick
out in Z, every part is drawn with its bottom-left at the origin, the way the rest of the
worksheet works. `marble_run` makes the parts to cut, the panels of the assembled run in
3D for a preview, `path`, the centre line of the marble's way down, and `size`, the width
and the height of the board; `layout` lays every part side by side for the cut layer.
No Qt in this file.
"""
from __future__ import annotations

import math

import manifold3d as mf
import numpy as np

from .advent import _rounded_rect
from .bookend import FIT_DEFAULT, _check_fit
from .boxgen import HoledPanel, _step_line
from .i18n import tr
from .key_rack import (KEYHOLE_BELOW, KEYHOLE_HEAD_D, KEYHOLE_IN, KEYHOLE_SLOT_L, RADIUS,
                       _keyhole)
from .vector2d import VPath, polygon_area

#: mm, the width of a marble run board may be: outside that it is no marble run
W_MIN, W_MAX = 150.0, 800.0
#: the number of ramps may be: outside that it is no marble run
RAMPS_MIN, RAMPS_MAX = 2, 15
#: mm, the diameter of the marble may be: outside that it is no marble run
MARBLE_MIN, MARBLE_MAX = 8.0, 30.0
#: degrees, the slope of the ramps may be: outside that it is no marble run
SLOPE_MIN, SLOPE_MAX = 2.0, 15.0
#: mm, the thickness of the sheet: from a thin acrylic to a board of 8 mm
T_MIN, T_MAX = 3.0, 8.0
#: mm, the thickness of the sheet a marble run is drawn at until the user says otherwise
T_DEFAULT = 4.0
#: mm and the number, the defaults of the board width and of the ramps
W_DEFAULT, RAMPS_DEFAULT = 300.0, 5
#: mm and degrees, the defaults of the marble and of the slope of the ramps
MARBLE_DEFAULT, SLOPE_DEFAULT = 16.0, 4.0
#: mm, the margin the run keeps to the sides and to the bottom of the board
MARGIN = 20.0
#: mm, the channel of a ramp is the marble plus this: the room the marble gets sideways
CHANNEL_EXTRA = 4.0
#: the guard strip stands this part of the marble above the floor of its ramp
GUARD_PART = 0.6
#: the tabs of a ramp floor stand at these parts of its length and are this wide
RAMP_TAB_PARTS = (0.25, 0.75)
RAMP_TAB_W = 25.0
#: mm/s^2, gravity. The marble leaves the end of a ramp with the speed it has gathered
#: along it and falls onto the ramp below, so the drop between two ramps is as wide as
#: the marble travels while it falls: a ramp that ran right up to the edge of the board
#: would throw the marble past the ramp below.
G = 9810.0
#: a marble rolls instead of sliding, so along a ramp it gathers 5/7 of the pull of gravity
ROLL_PART = 5.0 / 7.0
#: the marble lands this part of its diameter along the ramp below its drop, so that the
#: whole marble is clear of the end wall at the upper end of that ramp
LAND_PART = 1.0
#: mm, the drop between two ramps is at least the marble plus this
DROP_MARGIN = 8.0
#: mm, the automatic ramp spacing is 3 marbles plus this
SPACING_MARGIN = 10.0
#: degrees and mm, the funnel: the plates stand at this angle from the horizontal, they
#: are this part of the marble long, the mouth is the marble plus `FUNNEL_GAP` wide and
#: the apex stands this part of the marble above the upper end of the first ramp
FUNNEL_ANGLE = 45.0
FUNNEL_LEN_PART = 2.0
FUNNEL_GAP = 2.0
FUNNEL_RISE_PART = 1.0
FUNNEL_TAB_W = 12.0
#: mm, the catch cup: this part of the marble wide and deep, its walls this part of the
#: marble high, and the lower end of the last ramp stands this part of the marble above
#: the top of the walls; the tabs are this wide and stand at these parts. The cup is wide
#: because the marble flies into it on a flat arc: the wider the cup, the further its near
#: wall stands from where the marble lands, and the higher the arc is over that wall.
CUP_W_PART, CUP_D_PART, CUP_WALL_PART, CUP_CLEAR_PART = 4.0, 2.0, 1.0, 1.0
CUP_TAB_W = 12.0
CUP_TAB_PARTS = (0.3, 0.7)
#: mm, the cup walls stand this far plus the fit in from the edge of the cup floor, so
#: the slots of their tabs stay inside the floor
WALL_INSET = 1.0
#: mm, the gap between two parts laid out side by side
GAP = 5.0
#: mm, the board stays this far clear of the keyholes above the funnel
CLEAR = 3.0


def _check(w, ramps, marble, slope, t, fit) -> tuple:
    """Every dial of a marble run in range: the board, the ramps, the marble, the slope,
    the sheet and the fit."""
    w, marble, slope, t = float(w), float(marble), float(slope), float(t)
    if not W_MIN <= w <= W_MAX:
        raise ValueError(tr("The width of a marble run board must be between {lo} and {hi} mm.")
                         .format(lo=f"{W_MIN:g}", hi=f"{W_MAX:g}"))
    ramps = int(ramps)
    if not RAMPS_MIN <= ramps <= RAMPS_MAX:
        raise ValueError(tr("A marble run has between {lo} and {hi} ramps.")
                         .format(lo=RAMPS_MIN, hi=RAMPS_MAX))
    if not MARBLE_MIN <= marble <= MARBLE_MAX:
        raise ValueError(tr("The marble must be between {lo} and {hi} mm across.")
                         .format(lo=f"{MARBLE_MIN:g}", hi=f"{MARBLE_MAX:g}"))
    if not SLOPE_MIN <= slope <= SLOPE_MAX:
        raise ValueError(tr("The slope of the ramps must be between {lo} and {hi} degrees.")
                         .format(lo=f"{SLOPE_MIN:g}", hi=f"{SLOPE_MAX:g}"))
    if not T_MIN <= t <= T_MAX:
        raise ValueError(tr("The sheet thickness must be between {lo} and {hi} mm.")
                         .format(lo=f"{T_MIN:g}", hi=f"{T_MAX:g}"))
    return (w, ramps, marble, slope, t, _check_fit(fit))


def _bbox(loops) -> tuple:
    """(low, high) of the loops."""
    pts = np.vstack([np.asarray(q, dtype=float) for q in loops])
    return pts.min(axis=0), pts.max(axis=0)


def _rect(x0, y0, x1, y1) -> np.ndarray:
    """A rectangle as a closed loop, counter-clockwise."""
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)


def _tilted_rect(centre, u, n, length, width) -> np.ndarray:
    """A rectangle of `length` along `u` and `width` along `n` around `centre`."""
    c = np.asarray(centre, dtype=float)
    u = np.asarray(u, dtype=float)
    n = np.asarray(n, dtype=float)
    a, b = 0.5 * float(length), 0.5 * float(width)
    return np.ascontiguousarray(
        np.array([c - a * u - b * n, c + a * u - b * n,
                  c + a * u + b * n, c - a * u + b * n], dtype=float))


def _join(loops) -> np.ndarray:
    """The loops united into one closed outline: `manifold3d` does the union with the
    nonzero rule, so a tab that reaches into the part it comes out of is one piece and
    not two that only touch along a line."""
    clean = [np.ascontiguousarray(np.asarray(q, dtype=float).reshape(-1, 2))
             for q in loops if len(np.asarray(q)) >= 3 and abs(polygon_area(q)) > 1e-9]
    cs = mf.CrossSection(clean, mf.FillRule.NonZero)
    out = [np.asarray(q, dtype=float) for q in cs.to_polygons() if len(q) >= 3]
    if not out:
        raise ValueError(tr("A part of the marble run came out empty: the outline could not "
                            "be joined."))
    return np.ascontiguousarray(max(out, key=lambda q: abs(polygon_area(q))), dtype=float)


def _panel(name, loops, matrix, t, holes=()) -> HoledPanel:
    """One part of a marble run in 3D: its loops and the matrix that puts it in place, the
    4x4 of `boxgen.Panel.position3d`, so `boxgen.panels_to_manifolds` extrudes the loops
    with the thickness and turns them to their place."""
    return HoledPanel(name=name, outline=VPath(pts=np.ascontiguousarray(loops, dtype=float),
                                               closed=True),
                      position3d=np.ascontiguousarray(matrix, dtype=float),
                      thickness=float(t),
                      holes=[np.ascontiguousarray(q, dtype=float) for q in holes])


def _matrix(u, v, n, origin) -> np.ndarray:
    """The 4x4 that puts a panel's x along `u`, its y along `v` and its thickness along
    `n` with its corner at `origin` - the columns of `boxgen.Panel.position3d`."""
    return np.array([[float(u[0]), float(v[0]), float(n[0]), float(origin[0])],
                     [float(u[1]), float(v[1]), float(n[1]), float(origin[1])],
                     [float(u[2]), float(v[2]), float(n[2]), float(origin[2])],
                     [0.0, 0.0, 0.0, 1.0]], dtype=float)


def _tab_w(length, width) -> float:
    """The width of the tabs of a part: `width`, but never more than a third of the part,
    so that two tabs of a short part stay clear of each other and of the ends of it - two
    slots that run into each other would cancel out in the part they are cut in."""
    return min(float(width), 0.3 * float(length))


def _throw(l_f, tan, fall) -> float:
    """How far sideways the marble travels while it falls `fall` millimetres from the end
    of one ramp onto the next: it leaves the ramp with the speed it has gathered along it
    and falls under gravity."""
    hyp = math.hypot(1.0, tan)
    sin, cos = tan / hyp, 1.0 / hyp
    v = math.sqrt(2.0 * ROLL_PART * G * sin * max(0.0, l_f))
    down = v * sin
    t = (math.sqrt(down * down + 2.0 * G * max(0.0, fall)) - down) / G
    return v * cos * t


def _spacing_for(l, drop_gap, tan, t, marble) -> float:
    """The automatic ramp spacing: enough that the ramp below stays clear of the ramp
    above it and that the marbles have room to roll. Where a ramp zigzags back, the lower
    end of the ramp above hangs over the ramp below: the room between the two floor faces
    there has to take the marble, the sheet of the ramp above and the margin, measured
    across the slope, and the vertical distance of the two ramps follows from it."""
    th = math.atan(tan)
    room = (marble + CLEAR + t * math.cos(2.0 * th)) / math.cos(th)
    return max(3.0 * marble + SPACING_MARGIN, (l - drop_gap) * tan + room)


def _arc(p0, v, b0, nk, r, steps=6) -> list:
    """The way of the marble from the end of one ramp onto the ramp below: it leaves the
    end of the ramp with the speed `v` it has gathered along it and falls under gravity,
    so the drop is a short arc. The arc ends where the centre of the marble is one radius
    above the floor of the ramp below - `b0` a point on that floor, `nk` its normal."""
    p0 = np.asarray(p0, dtype=float)
    v = np.asarray(v, dtype=float)
    nk = np.asarray(nk, dtype=float)
    a = -0.5 * G * float(nk[1])
    b = float(v @ nk)
    c = float(nk @ (p0 - np.asarray(b0, dtype=float))) - float(r)
    disc = b * b - 4.0 * a * c
    if disc < 0.0 or abs(a) < 1e-12:
        return [p0]
    root = math.sqrt(disc)
    t1, t2 = (-b + root) / (2.0 * a), (-b - root) / (2.0 * a)
    end = t1 if t1 > 1e-9 else t2
    if not end > 1e-9:
        return [p0]
    return [p0 + v * x + np.array([0.0, -0.5 * G * x * x, 0.0])
            for x in np.linspace(0.0, end, int(steps) + 1)]


def marble_run(w=W_DEFAULT, ramps=RAMPS_DEFAULT, marble=MARBLE_DEFAULT,
               slope=SLOPE_DEFAULT, spacing=None, t=T_DEFAULT,
               fit=FIT_DEFAULT) -> dict:
    """A marble run for the wall: the parts to cut, the run in 3D and the way of the
    marble down it.

    The back board is `w` x `h` and `t` thick with the slots of every tab and two
    keyhole hangers at the top. `ramps` ramp floors zigzag down the board, each one
    sloping down by `slope` degrees along its length, every one on two tabs through two
    slots along its slope line, with a guard strip along its front edge and - after the
    first - an end wall at its upper end. The lower end of every ramp stops short of the
    board's edge margin by as much as the marble travels while it falls, so that it lands
    on the ramp below and not past the board; `spacing` is the vertical distance between
    two ramps, or None to work it out from the slope. A V-shaped funnel of two plates
    stands above the first ramp and a catch cup collects the marbles under the last one.

    `parts` carries every part with its name and the loops to cut - the outline first,
    then the slots cut in it - `panels` the run in 3D, `path` the centre line of the
    marble's way down as a polyline in 3D and `size` the width and the height of the
    board. `ramps`, `funnel` and `cup` describe the run for the preview.
    """
    w, n_ramps, marble, slope, t, fit = _check(w, ramps, marble, slope, t, fit)
    th = math.radians(float(slope))
    tan = math.tan(th)
    cos = math.cos(th)
    r = 0.5 * marble
    channel = marble + CHANNEL_EXTRA
    given = None if spacing is None else float(spacing)

    # ---- the drop between two ramps. The marble leaves the end of a ramp with the speed
    # it has gathered along it and falls onto the ramp below, so the lower end of a ramp
    # stops short of the board's edge margin by as much as the marble travels while it
    # falls. The fall, the throw and the spacing all depend on each other, so they are
    # worked out together.
    drop_gap = marble + DROP_MARGIN
    spacing = 0.0
    for _ in range(60):
        l = w - 2.0 * MARGIN - drop_gap
        if l < 3.0 * marble:
            raise ValueError(tr("A board of {w} mm is too narrow for a ramp of at least three "
                                "marbles long.").format(w=f"{w:g}"))
        spacing = _spacing_for(l, drop_gap, tan, t, marble) if given is None else given
        fall = spacing - (l - drop_gap) * tan
        if fall <= 0.0:
            raise ValueError(tr("The ramp spacing of {s} mm is too small: the ramps would run "
                                "into each other.").format(s=f"{spacing:g}"))
        wide = max(marble + DROP_MARGIN,
                   _throw(l / cos, tan, fall) + LAND_PART * marble)
        if abs(wide - drop_gap) < 0.02:
            break
        drop_gap = wide
    l = w - 2.0 * MARGIN - drop_gap

    # ---- the catch cup under the last ramp, and the height of the board it hangs on
    wall_h = CUP_WALL_PART * marble
    y_floor = MARGIN                           # the top of the cup floor
    cup_w, cup_d = CUP_W_PART * marble, CUP_D_PART * marble
    inset = WALL_INSET + fit
    y_last_bot = y_floor + wall_h + CUP_CLEAR_PART * marble
    y0 = y_last_bot + (n_ramps - 1) * spacing + l * tan    # the upper end of ramp 0

    # ---- the last ramp stops short by `cup_gap` rather than by `drop_gap`, so that the
    # marble lands in the catch cup and the cup stays on the board: the shorter the last
    # ramp, the slower the marble at its end and the nearer the middle of the board it
    # lands. Every other ramp stops short by `drop_gap`, as much as the marble travels
    # while it falls onto the ramp below.
    last_dir = 1 if (n_ramps - 1) % 2 == 0 else -1
    y_last_top = y0 - (n_ramps - 1) * spacing
    cup_lo, cup_hi = MARGIN + 0.5 * cup_w, w - MARGIN - 0.5 * cup_w

    def landing(gap):
        """Where the marble lands after the last ramp when it stops short by `gap`: the
        centre of the marble at the end of the ramp, and as far as it flies from there."""
        length = w - 2.0 * MARGIN - gap
        end = w - MARGIN - gap if last_dir > 0 else MARGIN + gap
        fall = y_last_top - length * tan + r * cos - (y_floor + r)
        return end + last_dir * (r * math.sin(th) + _throw(length / cos, tan, fall))

    def outside(gap):
        """How far the landing of the last ramp is outside the room the catch cup has on
        the board: zero when the cup can stand under it."""
        land = landing(gap)
        return max(0.0, land - cup_hi) if last_dir > 0 else max(0.0, cup_lo - land)

    cup_gap, shortest = drop_gap, w - 2.0 * MARGIN - 3.0 * marble
    if outside(cup_gap) > 0.0:
        if shortest <= cup_gap or outside(shortest) > 0.0:
            raise ValueError(tr("The board of {w} mm is too narrow for the marble to land in "
                                "the catch cup at a slope of {s} degrees.")
                             .format(w=f"{w:g}", s=f"{slope:g}"))
        low, high = cup_gap, shortest
        for _ in range(50):
            mid = 0.5 * (low + high)
            if outside(mid) > 0.0:
                low = mid
            else:
                high = mid
        cup_gap = high
    cup_x = landing(cup_gap)
    l_last = w - 2.0 * MARGIN - cup_gap

    # ---- the ramps: ramp k runs from one side to the other, alternating direction
    ramps_info = []
    for k in range(n_ramps):
        direction = 1 if k % 2 == 0 else -1
        length = l_last if k == n_ramps - 1 else l
        x_top = MARGIN if direction > 0 else w - MARGIN
        x_bot = x_top + direction * length
        y_top = y0 - k * spacing
        ramps_info.append({"x0": x_top, "y0": y_top, "x1": x_bot,
                           "y1": y_top - length * tan, "dir": direction, "len": length})

    # ---- the start funnel above the upper end of the first ramp. Its plates stand at 45
    # degrees and their thickness hangs below their lower ends, so the apex stands high
    # enough above the first ramp that the marble rolling down it stays clear of them.
    a = math.radians(FUNNEL_ANGLE)
    f_l = FUNNEL_LEN_PART * marble
    mouth = marble + FUNNEL_GAP
    # the plate on the left runs from its top down to the mouth of the V and its thickness
    # hangs to the left of it: the apex stands far enough right that the whole funnel stays
    # on the board, clear of its edge
    apex_x = MARGIN + CLEAR + 0.5 * mouth + f_l * math.cos(a) + float(t) * math.sin(a)
    x_low = apex_x + 0.5 * mouth + float(t) * math.sin(a)
    apex_y = max(y0 + FUNNEL_RISE_PART * marble,
                 y0 - (x_low - MARGIN) * tan + r * cos + r
                 + float(t) * math.cos(a) + CLEAR)
    funnel = {"apex": (apex_x, apex_y), "plates": [], "rise": f_l * math.sin(a)}

    # ---- the board: the rounded outline, the two keyholes and every slot. It stands high
    # enough that the funnel and the slots of its tabs stay clear of the boxes the keyhole
    # hangers stand in, the way the shelves of a key rack do.
    h = (apex_y + funnel["rise"] + KEYHOLE_BELOW + KEYHOLE_SLOT_L + KEYHOLE_HEAD_D + CLEAR)
    board = _rounded_rect(float(w), float(h), RADIUS)
    holes = [_keyhole(KEYHOLE_IN, h - KEYHOLE_BELOW),
             _keyhole(w - KEYHOLE_IN, h - KEYHOLE_BELOW)]

    # ---- the ramps: a floor on two tabs, a guard strip, and an end wall after the first
    z = np.array([0.0, 0.0, 1.0])
    u = np.array([cos, -math.sin(th), 0.0])
    n = np.array([math.sin(th), cos, 0.0])
    floors, guards, walls = [], [], []
    for k, info in enumerate(ramps_info):
        direction = info["dir"]
        length_f = info["len"] / cos
        ramp_tab = _tab_w(length_f, RAMP_TAB_W)
        uk = np.array([direction * u[0], u[1], 0.0])
        nk = np.array([direction * n[0], n[1], 0.0])
        b0 = np.array([info["x0"], info["y0"], float(t)])
        spans = [(p * length_f - 0.5 * ramp_tab, p * length_f + 0.5 * ramp_tab)
                 for p in RAMP_TAB_PARTS]
        floor = np.vstack([_step_line(length_f, -float(t), spans),
                           np.array([[length_f, channel], [0.0, channel]], dtype=float)])
        if direction < 0:
            # the floor of a ramp that runs left is drawn the other way round, so its
            # thickness stays under its top face: x along the board normal, y along the ramp
            floor = np.ascontiguousarray(floor[:, ::-1])
            floors.append((floor, _matrix(z, uk, np.cross(z, uk), b0)))
        else:
            floors.append((floor, _matrix(uk, z, -nk, b0)))
        for p in RAMP_TAB_PARTS:
            centre = b0[:2] + p * length_f * uk[:2] - 0.5 * float(t) * nk[:2]
            holes.append(_tilted_rect(centre, uk[:2], nk[:2],
                                      ramp_tab + fit, float(t) + fit))
        guards.append((_rect(0.0, 0.0, length_f, GUARD_PART * marble + float(t)),
                       _matrix(uk, nk, np.array([0.0, 0.0, direction]),
                               b0 + (channel if direction > 0 else channel + float(t)) * z
                               - float(t) * nk)))
        if k == 0:
            continue
        walls.append((_rect(0.0, 0.0, channel, marble + float(t)),
                      _matrix(z, nk, np.cross(z, nk),
                              b0 - float(t) * nk - (0.0 if direction > 0 else float(t)) * uk)))

    # ---- the start funnel: two plates on two tabs each, both with their thickness on the
    # outside of the V, so the marble has the whole mouth to fall through
    plates = []
    funnel_tab = _tab_w(f_l, FUNNEL_TAB_W)
    for direction in (-1, 1):
        if direction > 0:
            u_f = np.array([math.cos(a), math.sin(a), 0.0])
            n_f = np.array([math.sin(a), -math.cos(a), 0.0])
            low = np.array([apex_x + 0.5 * mouth, apex_y, float(t)])
        else:
            # the plate on the left is drawn from its top down to the mouth of the V: that
            # keeps its thickness outside the V and the frame of the panel right-handed
            u_f = np.array([math.cos(a), -math.sin(a), 0.0])
            n_f = np.array([-math.sin(a), -math.cos(a), 0.0])
            low = np.array([apex_x - 0.5 * mouth - f_l * math.cos(a),
                            apex_y + f_l * math.sin(a), float(t)])
        funnel["plates"].append(((float(low[0]), float(low[1])),
                                 (float(low[0] + f_l * u_f[0]),
                                  float(low[1] + f_l * u_f[1]))))
        plate = np.vstack([_step_line(f_l, -float(t),
                                      [(p * f_l - 0.5 * funnel_tab,
                                        p * f_l + 0.5 * funnel_tab)
                                       for p in RAMP_TAB_PARTS]),
                           np.array([[f_l, marble], [0.0, marble]], dtype=float)])
        for p in RAMP_TAB_PARTS:
            centre = low[:2] + p * f_l * u_f[:2] + 0.5 * float(t) * n_f[:2]
            holes.append(_tilted_rect(centre, u_f[:2], n_f[:2],
                                      funnel_tab + fit, float(t) + fit))
        plates.append((plate, _matrix(u_f, z, n_f, low)))

    # ---- the catch cup: under the point where the marble lands after the last ramp, and
    # a floor on two tabs, two sides on tabs through the floor and a front wall glued to
    # their front edges
    x_left, x_right = cup_x - 0.5 * cup_w, cup_x + 0.5 * cup_w
    floor_tab = _tab_w(cup_w, CUP_TAB_W)
    wall_tab = _tab_w(cup_d, CUP_TAB_W)
    cup_floor = np.vstack([_step_line(cup_w, -float(t),
                                      [(p * cup_w - 0.5 * floor_tab,
                                        p * cup_w + 0.5 * floor_tab)
                                       for p in CUP_TAB_PARTS]),
                           np.array([[cup_w, cup_d], [0.0, cup_d]], dtype=float)])
    for p in CUP_TAB_PARTS:
        cx = x_left + p * cup_w
        holes.append(_rect(cx - 0.5 * (floor_tab + fit),
                           y_floor - float(t) - 0.5 * fit,
                           cx + 0.5 * (floor_tab + fit), y_floor + 0.5 * fit))
    wall_outline = np.vstack([_step_line(cup_d, -float(t),
                                         [(p * cup_d - 0.5 * wall_tab,
                                           p * cup_d + 0.5 * wall_tab)
                                          for p in CUP_TAB_PARTS]),
                              np.array([[cup_d, wall_h], [0.0, wall_h]], dtype=float)])
    cup_holes = []
    sides = []
    x = np.array([1.0, 0.0, 0.0])
    y = np.array([0.0, 1.0, 0.0])
    for wx0, col0, col2, ox, oz in (
            (x_left + inset, z, -x, x_left + inset + float(t), float(t)),
            (x_right - inset - float(t), -z, x, x_right - inset - float(t),
             float(t) + cup_d)):
        for p in CUP_TAB_PARTS:
            cup_holes.append(_rect(wx0 - x_left - 0.5 * fit,
                                   p * cup_d - 0.5 * (wall_tab + fit),
                                   wx0 + float(t) - x_left + 0.5 * fit,
                                   p * cup_d + 0.5 * (wall_tab + fit)))
        sides.append((wall_outline, _matrix(col0, y, col2,
                                            np.array([ox, y_floor, oz]))))
    front = (_rect(0.0, 0.0, cup_w, wall_h + float(t)),
             _matrix(x, y, z, np.array([x_left, y_floor - float(t),
                                        float(t) + cup_d])))

    # ---- the parts and the panels, in the order they are cut
    parts = [{"name": tr("Back board"), "cut": [np.asarray(board, dtype=float).copy()]}]
    panels = [_panel(parts[0]["name"], board, np.eye(4), t, holes)]

    def add(name, loop, matrix, holes_=()):
        parts.append({"name": name, "cut": [np.asarray(loop, dtype=float).copy()]})
        panels.append(_panel(name, loop, matrix, t, holes_))

    for k, (loop, matrix) in enumerate(floors):
        add(tr("Ramp {n}").format(n=k + 1), loop, matrix)
    for k, (loop, matrix) in enumerate(guards):
        add(tr("Guard {n}").format(n=k + 1), loop, matrix)
    for k, (loop, matrix) in enumerate(walls):
        add(tr("End wall {n}").format(n=k + 2), loop, matrix)   # the ramp it stands at
    for i, (loop, matrix) in enumerate(plates):
        add(tr("Funnel left") if i == 0 else tr("Funnel right"), loop, matrix)
    add(tr("Catch cup floor"), cup_floor,
        _matrix(x, z, -y, np.array([x_left, y_floor, float(t)])), cup_holes)
    for i, (loop, matrix) in enumerate(sides):
        add(tr("Catch cup side {n}").format(n=i + 1), loop, matrix)
    add(tr("Catch cup front"), front[0], front[1])
    parts[0]["cut"] += [np.asarray(q, dtype=float).copy() for q in holes]

    # ---- the way of the marble: through the funnel, down every ramp, into the cup
    w_c = 0.5 * channel
    speeds = [math.sqrt(2.0 * ROLL_PART * G * math.sin(th) * (info["len"] / cos))
              for info in ramps_info]
    path = [np.array([apex_x, apex_y + funnel["rise"] + marble, float(t) + w_c]),
            np.array([apex_x, apex_y, float(t) + w_c])]
    leave, leave_v = path[-1], u * speeds[0]
    for k, info in enumerate(ramps_info):
        direction = info["dir"]
        length_f = info["len"] / cos
        uk = np.array([direction * u[0], u[1], 0.0])
        nk = np.array([direction * n[0], n[1], 0.0])
        b0 = np.array([info["x0"], info["y0"], float(t)])
        if k == 0:
            s = (apex_x - info["x0"]) / (direction * cos) - r * tan
            path.append(b0 + s * uk + w_c * z + r * nk)      # the landing on this ramp
        else:
            path += _arc(leave, leave_v, b0, nk, r)[1:]      # and the drop onto it
        end = b0 + length_f * uk + w_c * z + r * nk          # its lower end
        path.append(end)
        leave, leave_v = end, uk * speeds[k]
    path += _arc(leave, leave_v, np.array([0.0, y_floor, 0.0]),
                 np.array([0.0, 1.0, 0.0]), r)[1:]           # and into the cup
    path = np.ascontiguousarray(np.vstack(path), dtype=float)

    return {"parts": parts, "panels": panels, "path": path,
            "size": (float(w), float(h)), "t": float(t), "marble": float(marble),
            "spacing": float(spacing), "drop": float(drop_gap), "channel": float(channel),
            "ramps": ramps_info, "funnel": funnel,
            "cup": (x_left, x_right, y_floor, y_floor + wall_h)}


def layout(made, gap=GAP) -> dict:
    """The parts of a marble run side by side in one row.

    Every part of `made["parts"]` - its outline and its slots together - is moved to the
    row, its bottom-left on the bottom line of the row and `gap` millimetres clear of the
    part before it. The result carries `cut`, every loop in the order of the parts, and
    `size`, the width and the height of the row: what the sheet has to be.
    """
    x = 0.0
    cut, tall = [], 0.0
    for part in made["parts"]:
        loops = [np.asarray(q, dtype=float) for q in part["cut"]]
        if not loops:
            continue
        lo, hi = _bbox(loops)
        move = np.array([x - float(lo[0]), -float(lo[1])], dtype=float)
        cut += [np.ascontiguousarray(q + move, dtype=float) for q in loops]
        tall = max(tall, float(hi[1] - lo[1]))
        x += float(hi[0] - lo[0]) + max(0.0, float(gap))
    width = x - max(0.0, float(gap)) if cut else 0.0
    return {"cut": cut, "size": (float(width), float(tall))}