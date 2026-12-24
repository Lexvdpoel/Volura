"""Dice towers: a tower that tumbles dice on their way down, cut on the laser.

No Qt in this file. It gives the tower as the flat parts to cut from sheet, as boxgen
panels for the 3D preview and as the layout on the worksheet, so it can be tested on
its own and reused by the worksheet.

A **dice tower** is a tall box that is open at the top: a die is dropped in and
tumbles down to the bottom. Two **side panels** carry everything - the **front**, the
**back**, the **baffles** and the **ramp** are tenoned through slots in them exactly
like the shelves of a spice rack: finger tabs on the short ends that pass through a
mortise `fit` wider and come out flush with the outer face of the side. The front
starts `exit_h` above the bottom, so the dice come out under it. The **baffles** are
plates `angle` degrees steep, each covering 0.6 of the depth measured horizontally
and leaving 0.4 for the dice to fall through; the first slopes down from the back
towards the front, the next from the front to the back, and so on, so the dice change
side at every baffle. The **ramp** at the bottom slopes down at 20 degrees to the
exit, its low end at the floor of the exit. With `tray` a **tray** catches the dice
in front of the tower: a floor `d_tray` deep butted against the front of the tower,
its back wall omitted, its floor flush with the exit, with a **rim** `rim` high on
three sides that is tenoned into the floor.

What goes wrong is a `ValueError` with a word the user can act on: sizes outside
their range, or a gap or a spacing a 22 mm die cannot pass.
"""
from __future__ import annotations

import math

import numpy as np

from . import boxgen, egg_crate, wine_rack
from .i18n import tr
from .vector2d import VPath

#: mm, the inner width may not be narrower or wider than this
W_MIN = 40.0
W_MAX = 150.0
#: mm, the inner depth may not be shallower or deeper than this
D_MIN = 40.0
D_MAX = 150.0
#: mm, the height may not be shorter or taller than this
H_MIN = 120.0
H_MAX = 400.0
#: mm, the sheet may not be thinner or thicker than this
T_MIN = 2.0
T_MAX = 6.0
#: the fewest and the most baffles
BAF_MIN = 1
BAF_MAX = 6
#: degrees, a baffle may not be flatter or steeper than this
ANG_MIN = 15.0
ANG_MAX = 50.0
#: mm, the exit may not be lower than this - a d20 of 22 mm has to pass
EXIT_MIN = 25.0
#: mm, the rim may not be lower or higher than this
RIM_MIN = 5.0
RIM_MAX = 40.0
#: mm, the tray may not be shallower or deeper than this
TRAY_MIN = 40.0
TRAY_MAX = 250.0
#: mm, a die is at most this far across, corner to corner (a d20 of 22 mm)
DIE = 22.0
#: mm, the smallest gap or spacing a die may pass
GAP_MIN = 25.0
#: degrees, the ramp slopes down to the exit
RAMP_ANGLE = 20.0
#: the part of the depth a baffle covers, measured horizontally
COVER = 0.6
#: mm between two parts on the worksheet
CUT_GAP = 5.0
#: mm, the layout on the worksheet is no wider than this, or the widest part
CUT_W = 600.0
#: the parts per row of the layout on the worksheet
CUT_ROW = 4


class _Labels:
    """The names of the parts, as the 3D model shows them - translated when they are
    asked for, so they follow the language the user picks after start-up."""

    _TEXT = {"side": lambda: tr("Side"), "front": lambda: tr("Front"),
             "back": lambda: tr("Back"), "baffle": lambda: tr("Baffle"),
             "ramp": lambda: tr("Ramp"), "tray_floor": lambda: tr("Tray floor"),
             "rim": lambda: tr("Rim")}

    def __getitem__(self, kind) -> str:
        return self._TEXT[kind]()

    def keys(self):
        return self._TEXT.keys()


#: the names of the parts, as the 3D model shows them
PANEL_LABELS = _Labels()


# --------------------------------------------------------------------------
#  the plates in the side section
# --------------------------------------------------------------------------

def _seg_hit(p0, p1, p2, p3) -> bool:
    """True when the segment p0-p1 crosses the segment p2-p3 in the side section."""
    def side(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    d1, d2 = side(p2, p3, p0), side(p2, p3, p1)
    d3, d4 = side(p0, p1, p2), side(p0, p1, p3)
    return ((d1 > 0.0) != (d2 > 0.0)) and ((d3 > 0.0) != (d4 > 0.0))


def _ccw(poly) -> list:
    """The convex polygon in counter-clockwise order, for the offset below."""
    s = 0.0
    for i in range(len(poly)):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % len(poly)]
        s += x0 * y1 - x1 * y0
    return list(poly) if s > 0.0 else list(poly)[::-1]


def _offset_convex(poly, dist) -> list:
    """The convex polygon grown by `dist`: every edge pushed out, the corners where
    the pushed-out edges meet."""
    n = len(poly)
    lines = []
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        dx, dy = x1 - x0, y1 - y0
        L = math.hypot(dx, dy)
        nx, ny = dy / L, -dx / L                  # outward for a CCW polygon
        lines.append(((x0 + dist * nx, y0 + dist * ny), (dx, dy)))
    out = []
    for i in range(n):
        (px, py), (dx0, dy0) = lines[i - 1]
        (qx, qy), (dx1, dy1) = lines[i]
        den = dx0 * dy1 - dy0 * dx1
        tt = ((qx - px) * dy1 - (qy - py) * dx1) / den
        out.append((px + tt * dx0, py + tt * dy0))
    return out


def _plate_quad(A, dir2, n_up, L, t) -> list:
    """The section of one plate: the top face from `A` down `L` along `dir2`, the
    square end at the bottom, the bottom face a sheet above it in the plane and the
    square end at the wall - the plate is a rectangle of sheet, cut square at both
    ends like every other board, and it stands a little clear of the wall so the
    tilted end does not run into it."""
    ty = A[0] + L * dir2[0]
    tz = A[1] + L * dir2[1]
    return [(A[0], A[1]),
            (ty, tz),
            (ty - t * n_up[0], tz - t * n_up[1]),
            (A[0] - t * n_up[0], A[1] - t * n_up[1])]


def _notch_path(poly):
    """The points of a mortise that runs out of the bottom edge of a side panel, from
    where it meets the edge on the left to where it meets it on the right, or None
    when the polygon does not reach the edge and is a hole of its own."""
    on = [i for i, (_y, z) in enumerate(poly) if abs(z) <= 1e-7]
    n = len(poly)
    if len(on) != 2 or (on[1] - on[0]) % n not in (1, n - 1):
        return None
    j = on[0] if (on[1] - on[0]) % n == 1 else on[1]
    path = [poly[(j + 1 + k) % n] for k in range(n)]
    if path[0][0] > path[-1][0]:
        path = path[::-1]
    return path


# --------------------------------------------------------------------------
#  the contours of the side panels, the floor and the rims
# --------------------------------------------------------------------------

def _side_outline(depth, height, front_slots, back_slots, t, fit, notch) -> np.ndarray:
    """The closed contour of one side panel, as it is cut from the sheet.

    A rectangle `depth` deep and `height` tall. The front edge carries the mortises
    of the front board and the back edge those of the back board: every finger tab
    gets a notch `t + fit` deep from the edge and `fit` wider than the tab, so the
    tab passes through the panel and comes out flush with its outer face. The ramp
    runs out of the bottom edge as one notch - its mortise reaches the floor there -
    and every baffle passes through as a hole of its own.
    """
    pts: list = [(0.0, 0.0)]
    if notch:
        pts += notch
    pts += [(depth, 0.0)]
    pts += wine_rack._cuts((depth, 0.0), (depth, height), (-1.0, 0.0), back_slots, t + fit)
    pts += [(depth, height), (0.0, height)]
    front_cuts = [(height - b, height - a) for (a, b) in front_slots]
    pts += wine_rack._cuts((0.0, height), (0.0, 0.0), (1.0, 0.0), front_cuts, t + fit)
    return boxgen._clean(np.asarray(pts, dtype=float))


def _rim_outline(length, height, t, finger_w) -> np.ndarray:
    """The closed contour of a rim board: a rectangle `length` long and `height` high
    with finger tabs on its bottom edge that pass through the floor of the tray."""
    spec = (boxgen.MALE, length, np.array([0.0, 0.0]), np.array([length, 0.0]), "slot")
    pts, _kinds = boxgen._rect_outline(length, height, [spec, None, None, None],
                                       t, finger_w, 0.0)
    return pts


def _floor_outline(width, depth, side_spans, front_spans, t, fit) -> np.ndarray:
    """The closed contour of the tray floor: a rectangle with the notches of the rim
    tabs on its three jointed edges - the back edge stays plain, the tray butts
    against the tower there."""
    pts: list = [(0.0, 0.0)]
    pts += wine_rack._cuts((0.0, 0.0), (width, 0.0), (0.0, 1.0), front_spans, t + fit)
    pts += [(width, 0.0)]
    pts += wine_rack._cuts((width, 0.0), (width, depth), (-1.0, 0.0), side_spans, t + fit)
    pts += [(width, depth), (0.0, depth)]
    pts += wine_rack._cuts((0.0, depth), (0.0, 0.0), (1.0, 0.0), side_spans, t + fit)
    return boxgen._clean(np.asarray(pts, dtype=float))


# --------------------------------------------------------------------------
#  the tower
# --------------------------------------------------------------------------

def _geometry(w, d, h, t, baffles, angle, exit_h, fit):
    """The plates of the tower in the side section: every plan carries the point `A`
    where the top face starts a little clear of the wall, the unit direction `dir` down
    the plate, the unit upward normal `n`, its length `L`, the free end `T`, and the
    heights of the baffles. The ramp is a plan of its own, at 20 degrees to the exit."""
    th = math.radians(float(angle))
    ct, st = math.cos(th), math.sin(th)
    # the boards stand a little clear of the wall: a plate cut square at the ends
    # reaches t * sin(angle) past its top face, and the mortise another fit/2
    m = t * st + 2.0 * fit
    run = COVER * d                               # the horizontal reach of a baffle
    blen = run / ct
    top, bottom = h - 20.0, exit_h + 30.0
    pitch = (top - bottom) / max(1, baffles - 1)
    plans = []
    for k in range(int(baffles)):
        zk = top - k * pitch
        back = (k % 2 == 0)                       # the first slopes down from the back
        A = (d + t - m, zk) if back else (t + m, zk)
        dir2 = (-ct, -st) if back else (ct, -st)
        n_up = (-st, ct) if back else (st, ct)
        plans.append({"A": A, "dir": dir2, "n": n_up, "L": blen, "z": zk, "back": back,
                      "T": (A[0] + blen * dir2[0], A[1] + blen * dir2[1])})
    a2 = math.radians(RAMP_ANGLE)
    c2, s2 = math.cos(a2), math.sin(a2)
    m2 = t * s2 + 2.0 * fit
    ramp = {"A": (d + t - m2, (d - m2) * math.tan(a2)), "dir": (-c2, -s2), "n": (-s2, c2),
            "L": (d - m2) / c2, "back": True, "T": (t, 0.0)}
    return {"plans": plans, "ramp": ramp, "m": m, "run": run, "blen": blen,
            "pitch": pitch, "top": top, "th": th, "ct": ct, "st": st}


def dice_tower(w=70.0, d=70.0, h=220.0, t=3.0, baffles=3, angle=30.0, exit_h=40.0,
               tray=True, d_tray=90.0, rim=15.0, fit=0.1) -> dict:
    """The tower that tumbles dice down to a tray in front, for the laser or the mill.

    `w` and `d` are the inner width and depth of the tower in millimetres, `h` its
    height, `t` the thickness of the sheet, `baffles` the number of the plates the
    dice tumble over, `angle` the degrees a baffle slopes down, `exit_h` the height
    of the opening under the front where the dice come out, `tray` the tray that
    catches the dice, `d_tray` its depth, `rim` the height of its rim and `fit` the
    room on a mortise.

    The result is `{"panels", "parts", "cut", "size", "path_ok", "note"}`:

    - "panels": the parts as boxgen panels, in their place in the tower - the two
      side panels, the back, the front, the baffles from the top down, the ramp and,
      with `tray`, the tray floor and its three rims - for the 3D preview;
    - "parts": the same parts flat, laid out on the worksheet, with the name of every
      part, its contour and its holes;
    - "cut": every loop of that layout, so a worksheet can put it on the cut layer;
    - "size": the (width, depth, height) of the tower including the tray;
    - "path_ok": True when a 22 mm die passes every gap on its way down;
    - "note": one line about how the tower works.
    """
    w, d, h = float(w), float(d), float(h)
    t = float(t)
    baffles = int(baffles)
    angle, exit_h = float(angle), float(exit_h)
    tray, d_tray, rim = bool(tray), float(d_tray), float(rim)
    fit = max(0.0, float(fit))
    if not W_MIN <= w <= W_MAX:
        raise ValueError(tr("The inner width is between {lo} and {hi} mm.")
                         .format(lo=f"{W_MIN:g}", hi=f"{W_MAX:g}"))
    if not D_MIN <= d <= D_MAX:
        raise ValueError(tr("The inner depth is between {lo} and {hi} mm.")
                         .format(lo=f"{D_MIN:g}", hi=f"{D_MAX:g}"))
    if not H_MIN <= h <= H_MAX:
        raise ValueError(tr("The tower is between {lo} and {hi} mm tall.")
                         .format(lo=f"{H_MIN:g}", hi=f"{H_MAX:g}"))
    if not T_MIN <= t <= T_MAX:
        raise ValueError(tr("The sheet is between {lo} and {hi} mm thick.")
                         .format(lo=f"{T_MIN:g}", hi=f"{T_MAX:g}"))
    if not BAF_MIN <= baffles <= BAF_MAX:
        raise ValueError(tr("A dice tower has between {lo} and {hi} baffles.")
                         .format(lo=BAF_MIN, hi=BAF_MAX))
    if not ANG_MIN <= angle <= ANG_MAX:
        raise ValueError(tr("The baffle angle is between {lo} and {hi} degrees.")
                         .format(lo=f"{ANG_MIN:g}", hi=f"{ANG_MAX:g}"))
    if not EXIT_MIN <= exit_h <= h / 3.0:
        raise ValueError(tr("The exit is between {lo} mm and a third of the height: "
                            "at most {hi} mm.")
                         .format(lo=f"{EXIT_MIN:g}", hi=f"{h / 3.0:g}"))
    if not RIM_MIN <= rim <= RIM_MAX:
        raise ValueError(tr("The rim is between {lo} and {hi} mm high.")
                         .format(lo=f"{RIM_MIN:g}", hi=f"{RIM_MAX:g}"))
    if not TRAY_MIN <= d_tray <= TRAY_MAX:
        raise ValueError(tr("The tray is between {lo} and {hi} mm deep.")
                         .format(lo=f"{TRAY_MIN:g}", hi=f"{TRAY_MAX:g}"))

    g = _geometry(w, d, h, t, baffles, angle, exit_h, fit)
    plans, ramp = g["plans"], g["ramp"]
    stuck = tr("A d20 would get stuck: make the tower deeper or use fewer baffles.")
    gap = (1.0 - COVER) * d                       # the room left for the dice at a baffle
    clear = g["pitch"] - (0.2 * d + 2.0 * g["m"]) * math.tan(g["th"]) - t / g["ct"]
    last = plans[-1]
    # the lowest baffle must clear the ramp at every corner of its section: the dice
    # fall off its free end onto the ramp, and the mortise of the baffle and the notch
    # of the ramp in the side panels never meet
    ta = math.tan(math.radians(RAMP_ANGLE))
    room = min(z - ta * (y - t)
               for y, z in _plate_quad(last["A"], last["dir"], last["n"], last["L"], t))
    if gap < GAP_MIN or (baffles > 1 and clear < GAP_MIN) or room < fit:
        raise ValueError(stuck)

    finger_w = boxgen.FINGER_FACTOR * t
    front_slots = [(exit_h + a - 0.5 * fit, exit_h + b + 0.5 * fit)
                   for (a, b) in wine_rack._finger_spans(h - exit_h, finger_w, "slot")]
    back_slots = [(a - 0.5 * fit, b + 0.5 * fit)
                  for (a, b) in wine_rack._finger_spans(h, finger_w, "slot")]
    holes = [np.asarray(_offset_convex(_ccw(_plate_quad(pl["A"], pl["dir"], pl["n"],
                                                        pl["L"], t)), 0.5 * fit))
             for pl in plans]
    ramp_quad = _offset_convex(_ccw(_plate_quad(ramp["A"], ramp["dir"], ramp["n"],
                                                ramp["L"], t)), 0.5 * fit)
    # the clip can leave the low end of the ramp as a vertex of its own, so the
    # polygon is cleaned before the notch is read out of it
    clipped = boxgen._clip_halfplane(ramp_quad, (0.0, 0.0), (0.0, -1.0))
    notch = _notch_path(boxgen._clean(clipped))
    side_loop = _side_outline(d + 2.0 * t, h, front_slots, back_slots, t, fit, notch)
    back_loop = wine_rack._board_outline(w, h, t, finger_w)
    front_loop = wine_rack._board_outline(w, h - exit_h, t, finger_w)
    baffle_loop = wine_rack._board_outline(w, g["blen"], t, finger_w)
    ramp_loop = wine_rack._board_outline(w, ramp["L"], t, finger_w)

    panels = []
    for x in (-t, w):
        panels.append(boxgen.HoledPanel(PANEL_LABELS["side"],
                                        VPath(side_loop, True, filled=True),
                                        boxgen._matrix(boxgen.Y, boxgen.Z, boxgen.X,
                                                       (x, 0.0, 0.0)), t, {},
                                        [np.ascontiguousarray(q, dtype=float)
                                         for q in holes]))
    panels.append(boxgen.Panel(PANEL_LABELS["back"],
                               VPath(back_loop, True, filled=True),
                               boxgen._matrix(boxgen.X, boxgen.Z, -boxgen.Y,
                                              (0.0, d + 2.0 * t, 0.0)), t, {}))
    panels.append(boxgen.Panel(PANEL_LABELS["front"],
                               VPath(front_loop, True, filled=True),
                               boxgen._matrix(boxgen.X, boxgen.Z, -boxgen.Y,
                                              (0.0, t, exit_h)), t, {}))
    for pl in plans:
        if pl["back"]:
            off = (0.0, pl["A"][0], pl["A"][1])
            yc = pl["dir"]
        else:                                     # down from the free end: a true rotation
            off = (0.0, pl["T"][0], pl["T"][1])
            yc = (-pl["dir"][0], -pl["dir"][1])
        panels.append(boxgen.Panel(PANEL_LABELS["baffle"],
                                   VPath(baffle_loop, True, filled=True),
                                   boxgen._matrix(boxgen.X, (0.0, yc[0], yc[1]),
                                                  (0.0, -yc[1], yc[0]), off), t, {}))
    panels.append(boxgen.Panel(PANEL_LABELS["ramp"],
                               VPath(ramp_loop, True, filled=True),
                               boxgen._matrix(boxgen.X, (0.0, ramp["dir"][0], ramp["dir"][1]),
                                              (0.0, -ramp["dir"][1], ramp["dir"][0]),
                                              (0.0, ramp["A"][0], ramp["A"][1])), t, {}))
    if tray:
        side_spans = [(a - 0.5 * fit, b + 0.5 * fit)
                      for (a, b) in wine_rack._finger_spans(d_tray, finger_w, "slot")]
        front_spans = [(t + a - 0.5 * fit, t + b + 0.5 * fit)
                       for (a, b) in wine_rack._finger_spans(w, finger_w, "slot")]
        floor_loop = _floor_outline(w + 2.0 * t, d_tray, side_spans, front_spans, t, fit)
        panels.append(boxgen.Panel(PANEL_LABELS["tray_floor"],
                                   VPath(floor_loop, True, filled=True),
                                   boxgen._matrix(boxgen.X, boxgen.Y, boxgen.Z,
                                                  (-t, -d_tray, -t)), t, {}))
        rim_loop = _rim_outline(d_tray, rim, t, finger_w)
        for x in (-t, w):
            panels.append(boxgen.Panel(PANEL_LABELS["rim"],
                                       VPath(rim_loop, True, filled=True),
                                       boxgen._matrix(boxgen.Y, boxgen.Z, boxgen.X,
                                                      (x, -d_tray, 0.0)), t, {}))
        panels.append(boxgen.Panel(PANEL_LABELS["rim"],
                                   VPath(_rim_outline(w, rim, t, finger_w), True, filled=True),
                                   boxgen._matrix(boxgen.X, boxgen.Z, -boxgen.Y,
                                                  (0.0, -d_tray + t, 0.0)), t, {}))

    # the flat parts, laid out in rows on the worksheet, no wider than a sheet of 600 mm
    flat = [(p.name, np.asarray(p.points, dtype=float),
             [np.asarray(q, dtype=float) for q in getattr(p, "holes", ())]) for p in panels]
    boxes = [(q.min(axis=0), q.max(axis=0)) for _name, q, _holes in flat]
    widest = max(float(hi[0] - lo[0]) for lo, hi in boxes)
    max_w = max(CUT_W, widest)
    per_row = max(1, min(CUT_ROW, int((max_w + CUT_GAP) // (widest + CUT_GAP))))
    cut, parts = [], []
    for (name, loop, holes), shift in zip(
            flat, egg_crate._arrange(boxes, CUT_GAP, per_row=per_row)):
        part = {"name": name,
                "loop": np.ascontiguousarray(loop + shift),
                "holes": [np.ascontiguousarray(q + shift) for q in holes]}
        parts.append(part)
        cut.append(part["loop"])
        cut += part["holes"]
    path_ok = (gap >= DIE and exit_h >= DIE and room >= DIE
               and (baffles == 1 or clear >= DIE))
    note = tr("The dice tumble down the baffles and roll out into the tray")
    return {"panels": panels, "parts": parts, "cut": cut,
            "size": (w + 2.0 * t, d + 2.0 * t + (d_tray if tray else 0.0), h),
            "path_ok": bool(path_ok), "note": note}


def die_path(w=70.0, d=70.0, h=220.0, t=3.0, baffles=3, angle=30.0, exit_h=40.0,
             tray=True, d_tray=90.0) -> list:
    """The path a die takes down the tower, as (y, z) points in the side section: a
    drop from the top, a slide and a drop at every baffle, the slide down the ramp and
    the roll out of the exit - for the preview of the dialog."""
    g = _geometry(float(w), float(d), float(h), float(t), int(baffles), float(angle),
                  float(exit_h), 0.1)
    r = 0.5 * DIE
    y = t + 0.5 * d
    pts = [(y, h + 2.0 * r)]
    for pl in g["plans"]:
        y0, y1 = sorted((pl["A"][0], pl["T"][0]))
        if y0 - 1e-9 <= y <= y1 + 1e-9:
            slope = pl["dir"][1] / pl["dir"][0]
            pts.append((y, pl["A"][1] + (y - pl["A"][0]) * slope))
            pts.append(pl["T"])
            y = pl["T"][0]
    pts.append((y, (y - t) * math.tan(math.radians(RAMP_ANGLE))))
    pts.append((t, 0.0))
    pts.append((t - r, r))
    pts.append((-0.5 * d_tray if tray else t - 3.0 * r, r))
    return pts