"""Toy cars: a little toy car or truck for the laser or the mill, built from stacked layers.

The car is seen from the side: its profile is a 2D outline of a car - a hatchback, a pickup
with an open bed, a tall bus or a truck with a box behind its cab - and the body is that
profile cut `layers` times from the sheet and glued as a stack. Two half-round wheel arches
are cut in the bottom edge, one at 20% and one at 80% of the length (18% and 82% for the bus
and the truck), with the axle hole at the centre of each arch, so the wheel's centre stands
on the line of the bottom edge and the car rolls on its wheels. The outer two layers of the
stack carry the windows and the middle ones are solid, so the car is closed; four wheels with
a press fit on the dowel and four washers that keep them off the body finish the car.

Everything is millimetres, Y is up and the profile is drawn with its bottom-left at the
origin, the way the rest of the worksheet works. `toy_car` makes the parts to cut and lays
them out for the cut layer; the hub rings of the wheels go on the engrave list. No Qt in this
file: the dialog draws the preview itself.
"""
from __future__ import annotations

import math

import manifold3d as mf
import numpy as np

from .geom import point_in_polys
from .i18n import tr
from .name_train import _bbox, _circle, _dedupe, _rect

#: the kinds of toy car there are: a hatchback, a pickup with an open bed, a tall bus and a
#: truck with a square box behind its cab
KINDS = ("car", "pickup", "bus", "truck")
#: mm, the length of the car may be
LENGTH_MIN, LENGTH_MAX = 60.0, 300.0
#: mm, the length of the car until the user says otherwise
LENGTH_DEFAULT = 120.0
#: mm, the height of the car may be at least; at most a length of 1.5 times its height
HEIGHT_MIN = 25.0
#: mm, the height of the car until the user says otherwise
HEIGHT_DEFAULT = 50.0
#: how many layers of the profile the body is: at least three - two outer layers with
#: the arches and the windows, and a middle one that carries the dowels
LAYERS_MIN, LAYERS_MAX = 3, 8
#: how many layers the body has until the user says otherwise
LAYERS_DEFAULT = 4
#: mm, the thickness of the sheet: from a thin board to a board of 12 mm
T_MIN, T_MAX = 3.0, 12.0
#: mm, the thickness of the sheet until the user says otherwise
T_DEFAULT = 6.0
#: mm, the diameter of a wheel may be at least; at most the height of the car
WHEEL_D_MIN = 15.0
#: mm, the diameter of a wheel until the user says otherwise
WHEEL_D_DEFAULT = 30.0
#: mm, the diameter of the dowel the wheels stand on may be - 6.2 for a 6 mm dowel
AXLE_D_MIN, AXLE_D_MAX = 3.0, 10.0
#: mm, the diameter of the dowel until the user says otherwise
AXLE_D_DEFAULT = 6.2
#: mm, the corners of the profile are rounded with at most this radius
CORNER_R = 6.0
#: mm, the wheel arch is this much larger than the wheel, all round
ARCH_CLEAR = 2.0
#: the two wheel arches stand at these parts of the length of the car
ARCH_PARTS = {"car": (0.2, 0.8), "pickup": (0.2, 0.8),
              "bus": (0.18, 0.82), "truck": (0.18, 0.82)}
#: mm, the centre of the wheel stands at the centre of its arch, this far above the bottom
AXLE_UP = 0.0
#: mm of wood round the axle hole in the lug of a middle layer: the axle stands at the
#: centre of the arch, on the line of the bottom edge, so the middle layers get a round lug
#: under each axle - hidden behind the wheel - for the dowel to go through wood
AXLE_WALL = 4.0
#: mm, a window stays this far from every edge of the profile and from the arches
WINDOW_MARGIN = 4.0
#: mm, the hole of a wheel is this much smaller than the dowel: a press fit on it
PRESS = 0.4
#: mm, the washer is this much wider than the dowel on the outside
WASHER_OUT = 6.0
#: the ring of hub engraving stands at this part of the radius of the wheel
HUB_FRAC = 0.6
#: mm, the dowel reaches this far beyond the wheels on either side of the stack
DOWEL_END = 2.0
#: mm, the gap between two parts laid out side by side
GAP = 5.0
#: the points of a circle
SEGMENTS = 48
#: the points of the arc of a rounded corner
ARC_SEGMENTS = 8


def _check_kind(kind) -> str:
    """The kind of the car, one of `KINDS`."""
    k = str(kind or "").lower()
    if k not in KINDS:
        raise ValueError(tr("A toy car is a car, a pickup, a bus or a truck."))
    return k


def _check_length(length) -> float:
    """The length of the car, in range."""
    length = float(length)
    if not LENGTH_MIN <= length <= LENGTH_MAX:
        raise ValueError(tr("The length of a toy car must be between {lo} and {hi} mm.")
                         .format(lo=f"{LENGTH_MIN:g}", hi=f"{LENGTH_MAX:g}"))
    return length


def _check_height(length, height) -> float:
    """The height of the car: in range, and never more than a length of 1.5 times it."""
    height = float(height)
    hi = float(length) / 1.5
    if not HEIGHT_MIN <= height <= hi:
        raise ValueError(tr("The height of a toy car must be between {lo} and {hi} mm.")
                         .format(lo=f"{HEIGHT_MIN:g}", hi=f"{hi:g}"))
    return height


def _check_layers(layers) -> int:
    """How many layers the body is cut from, in range."""
    n = int(layers)
    if not LAYERS_MIN <= n <= LAYERS_MAX:
        raise ValueError(tr("The body of a toy car must have between {lo} and {hi} layers.")
                         .format(lo=LAYERS_MIN, hi=LAYERS_MAX))
    return n


def _check_t(t) -> float:
    """The thickness of the sheet, in range."""
    t = float(t)
    if not T_MIN <= t <= T_MAX:
        raise ValueError(tr("The sheet thickness must be between {lo} and {hi} mm.")
                         .format(lo=f"{T_MIN:g}", hi=f"{T_MAX:g}"))
    return t


def _check_wheel_d(wheel_d, height) -> float:
    """The diameter of a wheel: in range, and never more than the car is tall."""
    wheel_d = float(wheel_d)
    if not WHEEL_D_MIN <= wheel_d <= float(height):
        raise ValueError(tr("The diameter of a wheel must be between {lo} and {hi} mm.")
                         .format(lo=f"{WHEEL_D_MIN:g}", hi=f"{float(height):g}"))
    return wheel_d


def _check_axle_d(axle_d) -> float:
    """The diameter of the dowel the wheels stand on, in range."""
    axle_d = float(axle_d)
    if not AXLE_D_MIN <= axle_d <= AXLE_D_MAX:
        raise ValueError(tr("The dowel hole must be between {lo} and {hi} mm.")
                         .format(lo=f"{AXLE_D_MIN:g}", hi=f"{AXLE_D_MAX:g}"))
    return axle_d


def _check_wheels(length, wheel_d) -> None:
    """The two wheels of one axle: they need a gap of 4 mm between them under the car."""
    if float(wheel_d) + 4.0 > 0.6 * float(length):
        raise ValueError(tr("Wheels of {w} mm touch under a car of {l} mm: leave 4 mm between "
                            "them, so a smaller wheel or a longer car.")
                         .format(w=f"{float(wheel_d):g}", l=f"{float(length):g}"))


def _round_corners(pts, r, segs=ARC_SEGMENTS) -> np.ndarray:
    """The closed polygon `pts`, counter-clockwise, with its corners rounded: every corner
    becomes an arc of radius `r`, clipped to half of the shorter of its two edges."""
    q = np.asarray(pts, dtype=float).reshape(-1, 2)
    out = []
    for i in range(len(q)):
        p, a, b = q[i], q[i - 1], q[(i + 1) % len(q)]
        u1, u2 = a - p, b - p
        l1, l2 = float(np.hypot(*u1)), float(np.hypot(*u2))
        if l1 < 1e-9 or l2 < 1e-9:
            continue
        u1, u2 = u1 / l1, u2 / l2
        cosang = float(np.clip(np.dot(u1, u2), -1.0, 1.0))
        if cosang < -1.0 + 1e-9:
            out.append(p)                       # a straight through: nothing to round
            continue
        d = min(r, 0.49 * l1, 0.49 * l2)
        pa, pb = p + u1 * d, p + u2 * d
        bis = u1 + u2
        bis = bis / float(np.hypot(*bis))
        # the centre of the arc stands on the bisector, far enough that the arc touches
        # both edges at `pa` and `pb`
        centre = p + bis * (d / math.sqrt(0.5 * (1.0 + cosang)))
        rad = float(np.hypot(*(pa - centre)))
        a0 = math.atan2(pa[1] - centre[1], pa[0] - centre[0])
        a1 = math.atan2(pb[1] - centre[1], pb[0] - centre[0])
        da = (a1 - a0 + math.pi) % (2.0 * math.pi) - math.pi
        for k in range(segs + 1):
            ang = a0 + da * k / segs
            out.append(centre + rad * np.array([math.cos(ang), math.sin(ang)]))
    return _dedupe(np.asarray(out, dtype=float))


def _outline_points(kind, length, height) -> list:
    """The sharp corners of the side profile of one kind, counter-clockwise: the front at
    x = 0, the bottom on y = 0, every height a fixed part of `height`."""
    L, H = float(length), float(height)
    if kind == "car":                           # a hatchback: bonnet, cabin, short boot
        return [(0.0, 0.0), (L, 0.0), (L, 0.60 * H), (0.78 * L, H), (0.48 * L, H),
                (0.32 * L, 0.45 * H), (0.0, 0.45 * H)]
    if kind == "pickup":                        # a cabin and an open bed
        return [(0.0, 0.0), (L, 0.0), (L, 0.58 * H), (0.66 * L, 0.58 * H), (0.66 * L, H),
                (0.42 * L, H), (0.25 * L, 0.45 * H), (0.0, 0.45 * H)]
    if kind == "bus":                           # a tall box with rounded corners
        return [(0.0, 0.0), (L, 0.0), (L, H), (0.0, H)]
    # truck: a cab with a windscreen and a separate square box behind it, one profile
    return [(0.0, 0.0), (L, 0.0), (L, H), (0.52 * L, H), (0.52 * L, 0.60 * H),
            (0.46 * L, 0.60 * H), (0.46 * L, 0.82 * H), (0.22 * L, 0.82 * H),
            (0.10 * L, 0.42 * H), (0.0, 0.42 * H)]


def arches(kind, length, wheel_d) -> list:
    """The two wheel arches of a kind as (centre x, centre y, radius): half-round cut-outs of
    `wheel_d/2 + ARCH_CLEAR` in the bottom edge, at the parts of the length of `ARCH_PARTS`."""
    r = 0.5 * float(wheel_d) + ARCH_CLEAR
    return [(part * float(length), AXLE_UP, r) for part in ARCH_PARTS[kind]]


def _middle(kind, length, height, wheel_d, axle_d) -> np.ndarray:
    """The outline of a middle layer: the profile of the kind with its corners rounded, no
    arches, and a round lug of the axle hole's radius plus `AXLE_WALL` under every axle, so
    the dowel goes through wood all round."""
    pts = _round_corners(np.asarray(_outline_points(kind, length, height), dtype=float),
                         min(CORNER_R, float(height) / 8.0))
    cs = mf.CrossSection([pts], mf.FillRule.NonZero)
    for cx, cy, _r in arches(kind, length, wheel_d):
        cs = cs + mf.CrossSection([_circle(cx, cy, 0.5 * float(axle_d) + AXLE_WALL)],
                                  mf.FillRule.NonZero)
    out = [np.asarray(q, dtype=float) for q in cs.to_polygons() if len(q) >= 3]
    assert len(out) == 1
    return _dedupe(out[0])


def _profile(kind, length, height, wheel_d) -> np.ndarray:
    """The outline of the car from the side: the profile of the kind with its corners rounded
    and the two wheel arches cut out of the bottom edge, as one simple closed polygon."""
    pts = _round_corners(np.asarray(_outline_points(kind, length, height), dtype=float),
                         min(CORNER_R, float(height) / 8.0))
    cs = mf.CrossSection([pts], mf.FillRule.NonZero)
    for cx, cy, r in arches(kind, length, wheel_d):
        cs = cs - mf.CrossSection([_circle(cx, cy, r)], mf.FillRule.NonZero)
    out = [np.asarray(q, dtype=float) for q in cs.to_polygons() if len(q) >= 3]
    if len(out) != 1:
        raise ValueError(tr("A wheel of {w} mm is too big for the front of this car: its arch "
                            "would cut the car in two. Take a smaller wheel or a taller car.")
                         .format(w=f"{float(wheel_d):g}"))
    return _dedupe(out[0])


def _slope_x(y, p0, p1) -> float:
    """The x of the line through `p0` and `p1` at height `y`."""
    return float(p0[0]) + (y - float(p0[1])) * (float(p1[0]) - float(p0[0])) \
        / (float(p1[1]) - float(p0[1]))


def _ws_offset(p0, p1, m) -> float:
    """How far beside the windscreen line through `p0` and `p1` a window stands in x to keep
    `m` millimetres clear of it: the offset grows with the slope of the line."""
    s = (float(p1[0]) - float(p0[0])) / (float(p1[1]) - float(p0[1]))
    return m * math.hypot(1.0, s)


def _no_room(kind) -> ValueError:
    """The ValueError that says the numbers leave no room for the windows."""
    if kind == "bus":
        return ValueError(tr("There is no room for the windows of the bus at these numbers: "
                             "make the bus taller or the wheels smaller."))
    return ValueError(tr("There is no room for the window of the toy car at these numbers: "
                         "make the car taller or the wheels smaller."))


def _windows(kind, length, height, wheel_d, profile) -> list:
    """The window holes of the outer layers, as loops: for the car, the pickup and the truck
    one window behind the windscreen, for the bus a row of equal windows along its length.
    Every window is nudged clear of the real outline until it keeps `WINDOW_MARGIN` from all
    of its edges; a set of numbers that leaves no room for them is a ValueError."""
    L, H = float(length), float(height)
    wm = WINDOW_MARGIN + 0.5
    if kind == "bus":
        r = 0.5 * float(wheel_d) + ARCH_CLEAR
        y0, y1 = max(0.45 * H, r + wm), H - wm   # over the arches the band rides higher
        n = max(2, int(L // 45.0))
        gap = 6.0
        w = (0.80 * L - (n - 1) * gap) / n
        if y1 - y0 < 5.0 or w < 6.0:
            raise _no_room(kind)
        rects = [(0.10 * L + i * (w + gap), y0, 0.10 * L + i * (w + gap) + w, y1)
                 for i in range(n)]
    elif kind == "car":
        ws0, ws1 = (0.32 * L, 0.45 * H), (0.48 * L, H)
        y0, y1 = 0.45 * H + wm, H - wm
        x0 = max(0.32 * L + wm, _slope_x(y1, ws0, ws1) + _ws_offset(ws0, ws1, wm))
        rects = [(x0, y0, 0.78 * L - wm, y1)]
    elif kind == "pickup":
        ws0, ws1 = (0.25 * L, 0.45 * H), (0.42 * L, H)
        y0, y1 = 0.45 * H + wm, H - wm
        x0 = max(0.25 * L + wm, _slope_x(y1, ws0, ws1) + _ws_offset(ws0, ws1, wm))
        rects = [(x0, y0, 0.66 * L - wm, y1)]
    else:                                       # truck: the window stands behind the windscreen
        ws0, ws1 = (0.10 * L, 0.42 * H), (0.22 * L, 0.82 * H)
        y0, y1 = 0.52 * H, min(0.72 * H, 0.82 * H - wm)
        x0 = max(0.10 * L + wm, _slope_x(y1, ws0, ws1) + _ws_offset(ws0, ws1, wm))
        rects = [(x0, y0, 0.46 * L - wm, y1)]
    out = []
    for x0, y0, x1, y1 in rects:
        if x1 - x0 < 5.0 or y1 - y0 < 4.0:
            raise _no_room(kind)
        rect = _fit_window(x0, y0, x1, y1, profile)
        if rect is None:
            raise _no_room(kind)
        out.append(rect)
    return out


def _nearest(outline, loop) -> tuple:
    """The smallest distance between the points of `loop` and the edges of `outline`, as
    (distance, the point of the loop, the nearest point on the outline)."""
    w = np.asarray(loop, dtype=float).reshape(-1, 2)
    o = np.asarray(outline, dtype=float).reshape(-1, 2)
    a, b = o, np.roll(o, -1, axis=0)
    ab = b - a
    den = np.maximum((ab * ab).sum(axis=1), 1e-12)
    best = (math.inf, None, None)
    for p in w:
        t = np.clip(((p - a) * ab).sum(axis=1) / den, 0.0, 1.0)
        d = np.hypot(*((a + t[:, None] * ab) - p).T)
        i = int(d.argmin())
        if float(d[i]) < best[0]:
            best = (float(d[i]), p, a[i] + t[i] * ab[i])
    return best


def _fit_window(x0, y0, x1, y1, profile) -> np.ndarray | None:
    """The window rectangle that keeps `WINDOW_MARGIN` clear of the real outline - the arcs
    of the rounded corners come closer than the straight edges do - nudged right and down
    away from whatever binds, or None when the numbers leave no room for it."""
    want = WINDOW_MARGIN + 0.05
    for _ in range(60):
        rect = _rect(x0, y0, x1, y1)
        clear, corner, near = _nearest(profile, rect)
        if clear >= want:
            return rect
        if x1 - x0 <= 5.0 + 1e-9 or y1 - y0 <= 4.0 + 1e-9:
            return None
        step = max(0.25, want - clear)
        if near[1] >= corner[1]:                 # something above: ride the window down
            y1 -= step
        elif near[0] <= corner[0]:               # something to the left: walk right
            x0 += step
        else:                                    # the rear corner: ride down as well
            y1 -= step
    return None


def _check_windows(windows, profile, kind) -> None:
    """Every window lies inside the profile and keeps `WINDOW_MARGIN` from its edges - the
    arches are edges of the outline too - or the numbers leave no room for them."""
    for win in windows:
        if _nearest(profile, win)[0] < WINDOW_MARGIN:
            raise _no_room(kind)
        if not all(point_in_polys([profile], q) for q in win):
            raise _no_room(kind)


def _layout(parts) -> tuple:
    """The parts of the car side by side in one row on the bottom line, as (the loops to cut,
    the loops to engrave): every part `gap` millimetres clear of the part before it, and every
    ring of hub engraving in the middle of the wheel it belongs to."""
    x, cut, engrave = 0.0, [], []
    for part in parts:
        loops = [np.asarray(q, dtype=float) for q in part["cut"]]
        if not loops:
            continue
        lo, hi = _bbox(loops)
        move = np.array([x - float(lo[0]), -float(lo[1])], dtype=float)
        cut += [np.ascontiguousarray(q + move, dtype=float) for q in loops]
        engrave += [np.ascontiguousarray(np.asarray(q, dtype=float) + move, dtype=float)
                    for q in part["engrave"]]
        x += float(hi[0] - lo[0]) + GAP
    return cut, engrave


def toy_car(kind="car", length=LENGTH_DEFAULT, height=HEIGHT_DEFAULT, layers=LAYERS_DEFAULT,
            t=T_DEFAULT, wheel_d=WHEEL_D_DEFAULT, axle_d=AXLE_D_DEFAULT, hubs=True) -> dict:
    """A toy car or truck for the laser or the mill: the parts to cut and the car laid out.

    The body is the profile of the kind - seen from the side, with its two wheel arches in
    the bottom edge - cut `layers` times from the sheet and glued as a stack; the outer two
    layers carry the windows, the middle ones are solid. Four wheels with a press fit on the
    dowel and four washers that keep them off the body finish it. `parts` carries every part
    with its name and its loops to cut and to engrave, `cut` and `engrave` every loop laid
    out side by side, `dowel` the length of the dowels - the stack plus a washer and a wheel
    on either side plus 2 mm - and `note` the line that tells how the car goes together.
    """
    k = _check_kind(kind)
    length = _check_length(length)
    height = _check_height(length, height)
    layers = _check_layers(layers)
    t = _check_t(t)
    wheel_d = _check_wheel_d(wheel_d, height)
    axle_d = _check_axle_d(axle_d)
    _check_wheels(length, wheel_d)
    if 0.5 * wheel_d < 0.5 * axle_d + AXLE_WALL + 2.0:
        raise ValueError(tr("A wheel of {w} mm is too small for a dowel hole of {a} mm: it "
                            "would not hide the wood round the dowel. Take a bigger wheel or "
                            "a thinner dowel.").format(w=f"{wheel_d:g}", a=f"{axle_d:g}"))
    profile = _profile(k, length, height, wheel_d)
    middle = _middle(k, length, height, wheel_d, axle_d)
    windows = _windows(k, length, height, wheel_d, profile)
    _check_windows(windows, profile, k)
    holes = [_circle(cx, cy, 0.5 * axle_d) for cx, cy, _r in arches(k, length, wheel_d)]
    parts = []
    for i in range(layers):
        if i == 0 or i == layers - 1:   # the outer layers: the arches and the windows
            cut = [profile.copy()] + [q.copy() for q in windows]
        else:                           # the middle ones: the lugs and the dowel holes
            cut = [middle.copy()] + [q.copy() for q in holes]
        parts.append({"name": tr("Body"), "cut": cut, "engrave": []})
    wheel_cut = [_circle(0.0, 0.0, 0.5 * wheel_d), _circle(0.0, 0.0, 0.5 * (axle_d - PRESS))]
    wheel_eng = [_circle(0.0, 0.0, HUB_FRAC * 0.5 * wheel_d)] if hubs else []
    for i in range(4):
        parts.append({"name": tr("Wheel {n}").format(n=i + 1),
                      "cut": [q.copy() for q in wheel_cut],
                      "engrave": [q.copy() for q in wheel_eng]})
    washer_cut = [_circle(0.0, 0.0, 0.5 * (axle_d + WASHER_OUT)),
                  _circle(0.0, 0.0, 0.5 * (axle_d + PRESS))]
    for _i in range(4):
        parts.append({"name": tr("Washer"), "cut": [q.copy() for q in washer_cut],
                      "engrave": []})
    cut, engrave = _layout(parts)
    # the dowel runs through the middle layers; in the arch of an outer layer a washer
    # sits against the middle layer and the wheel outside it
    dowel = float(layers - 2) * float(t) + 4.0 * float(t) + DOWEL_END
    note = tr("The body is cut {n} times from the sheet and glued as a stack of {w} mm; the "
              "wheels are a press fit on the dowels and the washers keep them off the body; "
              "cut two dowels of {d} mm.") \
        .format(n=layers, w=f"{layers * float(t):g}", d=f"{dowel:g}")
    return {"profile": profile, "middle": middle, "parts": parts, "cut": cut, "engrave": engrave,
            "dowel": float(dowel), "note": note}