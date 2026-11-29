"""Hose clamps: the computational core of a printable clamp that ratchets round a hose.

No Qt in this file: the clamp is one flat contour pulled straight up, so it can be tested on its
own and reused in the model and the export.

A **hose clamp** is a band that closes round a hose and stays closed by a ratchet. The part is
printed at the largest inside diameter it will ever have and it is ONE OPEN STRIP, not a ring: it
starts at the free end of the head, which stands one wall higher on the outside, runs along the
head over the overlap arc, steps inward at a short transition and then winds once round the hose on
the inside diameter `diameter + larger` and ends under the head as the toothed tail. The end of that
tail is a free tip, with a chamfer on its outer corner, that is separated from the transition all
round; a closed loop of PETG cannot get smaller, so the strip has to stay open for the ratchet to
move at all. On the outside face of the tail stand sawtooth teeth every `pitch` millimetres; on the
inside face of the head stand the same teeth, pointing inwards and facing the ones of the tail with
a hair of room, so the head can catch the tail and the clamp can be drawn tighter without slipping
back.

The strip closes by squeezing the tab that stands on the free end of the head against the tab on the
outside of the tail, just behind its last tooth, with a pair of pliers: the two tabs come together
along the band, that pulls the tail one tooth further under the head and the pawls of the head ride
over the teeth of the tail to the next gap. Even at the tightest latch the tab of the tail stays
short of the free end of the head. The tail tip travels a
whole range away from the transition, so the clamp is drawn tighter and looser without the tip
coming anywhere near the place where the strip bends outward.

The latch is not a second part: the dialog asks for a hose of `diameter` millimetres, for how much
tighter and how much looser the clamp must still fit and for a nominal squeeze. From those and from
the tooth pitch comes the list of latch diameters, each a pitch around the band away from the next,
and the number of teeth that has to be cut on the tail.

The part prints lying flat: the contour is extruded `width` millimetres high, so every wall is
vertical, the only face that looks down is its bottom on the bed and nothing needs support. Every
number is clamped to what prints; anything but a number is refused, as is a band too thin to carry
its teeth or a latch that needs more overlap than the band has room for.
"""
from __future__ import annotations

import math

import manifold3d as mf
import numpy as np

from .i18n import tr

#: the materials a clamp is printed in: PETG and nylon spring, PLA does not
MATERIALS = ("PETG", "Nylon", "PLA")
#: the sizes of a hose that the clamp is asked to close round
DIAMETER_MIN, DIAMETER_MAX = 5.0, 80.0
#: mm the thinnest band that can carry its teeth and the thickest that is still a clamp
THICKNESS_MIN, THICKNESS_MAX = 1.0, 3.0
#: mm the narrowest and the widest band
WIDTH_MIN, WIDTH_MAX = 4.0, 20.0
#: mm the least and the most by which the clamp opens beyond the hose diameter
RANGE_MIN, RANGE_MAX = 0.2, 20.0
#: the part of the hose diameter that the whole latch range may take: the tail has to run the range
#: under the head and carry its teeth the same distance back, so a little under half the radius
RANGE_ROOM = 0.4
#: mm the shortest and the longest distance between the flanks of two teeth
PITCH_MIN, PITCH_MAX = 0.8, 2.0
#: mm the room between the outer face of the tail and the inner face of the head
OVERLAP_ROOM = 0.7
#: mm between two faces that are meant to touch but must never fuse
CLEARANCE = 0.04
#: mm a piece is pushed into the piece it grows on, so a thin overlap is never lost in the mesh
SINK = 0.3
#: mm the slop on the tooth that the next one has to clear
TOOTH_ROOM = 0.05
#: mm the extra room the latch needs, so the teeth of the tail never reach the transition
OVERLAP_END = 2.0
#: mm more than the whole range that the free tip of the tail keeps short of the bend
TIP_CLEARANCE = 1.0
#: the part of a tooth that is chamfered away at the free end of the tail
TIP_CHAMFER = 0.5
#: the fraction of the band thickness that a tooth stands out
TOOTH_HEIGHT = 0.35
#: the fraction of a pitch that the foot of a tooth takes
TOOTH_FOOT = 0.34
#: rad the most that one flat of a flank covers, so it stays on the line the pawl leans against
FLANK_STEP = 0.02
#: the most that the line a pawl leans on may run along the band instead of across it
PAWL_LEAN_MAX = 1.6
#: mm the holding face of a pawl reaches below the tip of a tooth of the tail
TOOTH_HOLD = 0.25
#: the fraction of a pitch that stands behind the holding face of a pawl tooth
PAWL_BACK = 0.9
#: mm the handle the user pinches stands above the face it grows on
TAB = 0.6
#: the radians the handle on the free end of the head covers, and its limits
TAB_ARC, TAB_ARC_MIN, TAB_ARC_MAX = 0.5, 0.35, 0.9
#: mm of band between the last tooth of the tail and its tab, room for the jaw of the pliers
TAB_GAP = 2.0
#: the extra pitches the head covers beyond the travel of the tail
HEAD_PITCHES = 4.0
#: the fewest pitches that stand under the head while the clamp hangs open
HEAD_MIN = 3.0
#: the radians a latch may cover at most, leaving room for the tail and its bend
OVERLAP_MAX = 4.2
#: the shortest transition that still carries the band from the inside to the outside
TRANSITION_MIN, TRANSITION_MAX = 0.25, 0.75
#: the fewest and the most radians that one pitch may cover on a clamp that still prints
PITCH_ANGLE_MIN, PITCH_ANGLE_MAX = 0.018, 0.60
#: the straight pieces one radian of a ring is approximated with
SEGMENTS_PER_RAD = 48


def _number(value, lo, hi) -> float:
    """A number of the clamp, clamped to what prints; anything but a number is refused."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        v = math.nan
    if not math.isfinite(v):
        raise ValueError(tr("the sizes of a hose clamp must be numbers"))
    return max(lo, min(hi, v))


def _material(material) -> str:
    """The material the clamp is printed in; an unknown material is refused."""
    name = str(material)
    if name not in MATERIALS:
        raise ValueError(tr("the material of a hose clamp must be one of: {names}")
                         .format(names=", ".join(MATERIALS)))
    return name


def _range(diameter, smaller, larger) -> tuple:
    """The opening of the clamp, kept to what the band can carry round itself."""
    lo = _number(smaller, RANGE_MIN, RANGE_MAX)
    hi = _number(larger, RANGE_MIN, RANGE_MAX)
    room = max(2.0 * RANGE_MIN, RANGE_ROOM * diameter)
    if lo + hi > room:
        if hi <= room - RANGE_MIN:
            lo = room - hi
        else:
            hi = max(RANGE_MIN, room - RANGE_MIN)
            lo = room - hi
        lo = max(RANGE_MIN, min(RANGE_MAX, lo))
        hi = max(RANGE_MIN, min(RANGE_MAX, hi))
    return lo, hi


def _sizes(diameter, thickness, width, smaller, larger, squeeze, pitch) -> dict:
    """The clamped numbers of the clamp and the places of its band and its head."""
    D = _number(diameter, DIAMETER_MIN, DIAMETER_MAX)
    t = _number(thickness, THICKNESS_MIN, THICKNESS_MAX)
    h = _number(width, WIDTH_MIN, WIDTH_MAX)
    smaller, larger = _range(D, smaller, larger)
    sq = min(_number(squeeze, 0.0, RANGE_MAX), smaller)
    p = _number(pitch, PITCH_MIN, PITCH_MAX)

    inside = 0.5 * (D + larger)
    tail_out = inside + t
    tooth = TOOTH_HEIGHT * t
    room = max(2.0 * tooth + CLEARANCE, OVERLAP_ROOM)
    if room > 1.6 * t:
        raise ValueError(tr("a hose clamp of {t:.1f} mm is too thin to carry its teeth")
                         .format(t=t))
    head_in = tail_out + room
    head_out = head_in + t

    pitch_r = tail_out + 0.5 * room
    da = p / pitch_r
    if da < PITCH_ANGLE_MIN or da > PITCH_ANGLE_MAX:
        raise ValueError(tr("a hose clamp of {d:.1f} mm cannot be made to range {r:.1f} mm at a "
                            "pitch of {p:.2f} mm: use a coarser pitch or a smaller range")
                         .format(d=D, r=smaller + larger, p=p))
    # a pawl leans on the flank of a tooth of the tail; a tooth that is wide for its height makes a
    # flank that runs along the band instead of across it, and such a pawl lies against the inside
    # of the head instead of against the tooth
    if TOOTH_FOOT * da * head_in / tooth > PAWL_LEAN_MAX:
        raise ValueError(tr("the teeth of a hose clamp of {d:.1f} mm lean too much at a pitch of "
                            "{p:.2f} mm: use a finer pitch")
                         .format(d=D, p=p))

    step = p / math.pi
    whole = smaller + larger
    teeth = max(1, int(math.ceil(whole / step - 1e-12)))
    travel = (teeth + 1.0) * da
    latch = 0.5 * (da + CLEARANCE / pitch_r)
    head = (teeth + HEAD_PITCHES) * da
    transition = max(TRANSITION_MIN, min(TRANSITION_MAX, 4.0 * da))
    bend = transition * room / (room + t)
    tail = 2.0 * math.pi - transition
    # the free tip of the tail lies this far short of the place where the strip bends outward, so
    # that the whole range of the latch fits under the head and the tip still keeps its room
    tip = head + bend - travel - TIP_CLEARANCE / pitch_r
    # the pawl reaches this far below the tip of a tooth of the tail: enough to hold, little enough
    # for the tooth of the tail to ride past it when the clamp is drawn tighter
    engage = min(TOOTH_HOLD, 0.45 * tooth)
    pawl_tip = tail_out + tooth - engage
    # the teeth stop this far before the free tip, so that the tip itself never pushes on a pawl,
    # and they reach this far past the first one, so that they stay in place over the whole travel
    tip_room = latch + TOOTH_ROOM / pitch_r
    teeth_to = tip - tip_room
    teeth_from = latch - travel - 2.0 * da
    if head > OVERLAP_MAX or head + transition >= tail or da < latch - 1e-12:
        raise ValueError(tr("a hose clamp of {d:.1f} mm cannot be made to range {r:.1f} mm at a "
                            "pitch of {p:.2f} mm: use a coarser pitch or a smaller range")
                         .format(d=D, r=whole, p=p))
    if tip < 0.0 or teeth_to < latch or teeth_from + 2.0 * math.pi < head + transition \
            + OVERLAP_END / pitch_r:
        raise ValueError(tr("a hose clamp of {d:.1f} mm has no room left for its latch: use a "
                            "shorter range or a coarser pitch").format(d=D))

    return {"diameter": D, "thickness": t, "width": h, "smaller": smaller, "larger": larger,
            "squeeze": sq, "pitch": p, "inside": inside, "tail_out": tail_out, "tooth": tooth,
            "gap": room, "head_in": head_in, "head_out": head_out, "pitch_r": pitch_r,
            "latch_step": step, "teeth": teeth, "pitch_angle": da, "latch_angle": latch,
            "travel": travel, "pawl_tip": pawl_tip, "hold": engage,
            "slope": TOOTH_FOOT * da / tooth, "transition": transition, "bend_angle": bend,
            "tail_angle": tail, "tip_angle": tip, "head_angle": head,
            "teeth_from": 2.0 * math.pi + teeth_from, "teeth_to": 2.0 * math.pi + teeth_to,
            "overlap_angle": head, "total_angle": 2.0 * math.pi + head + transition}


def sizes(diameter=20.0, thickness=1.6, width=8.0, smaller=2.0, larger=1.0, squeeze=0.6,
          pitch=1.2, material="PETG") -> dict:
    """The numbers a hose clamp is made of, so a dialog can show them.

    `diameter` is the outside of the hose, `thickness` the wall of the band and `width` the height
    it prints. `larger` says how much looser than the hose the clamp is printed, `smaller` how much
    tighter it can still be drawn and `squeeze` the nominal working diameter below the hose.
    `pitch` is the distance between two teeth and `material` only says which warning to show.
    `outside` is the full width of the clamp and `latches` the diameters the latch catches. Every
    number is clamped to what prints and anything but a number is a ValueError.
    """
    s = _layout(diameter, thickness, width, smaller, larger, squeeze, pitch, material)
    s["latches"] = latches(D=s["diameter"], smaller=s["smaller"], larger=s["larger"],
                           pitch=s["pitch"], squeeze=s["squeeze"])
    s["nominal"] = nominal_latch(D=s["diameter"], smaller=s["smaller"], larger=s["larger"],
                                 pitch=s["pitch"], squeeze=s["squeeze"])
    return {key: s[key] for key in ("diameter", "thickness", "width", "smaller", "larger",
                                   "squeeze", "pitch", "material", "inside", "tail_out", "tooth",
                                   "gap", "head_in", "head_out", "pitch_r", "latch_step", "teeth",
                                   "pitch_angle", "latch_angle", "travel", "transition",
                                   "tip_angle", "head_angle", "overlap_angle", "total_angle",
                                   "outside", "latches", "nominal")}


def latches(D=20.0, smaller=2.0, larger=1.0, pitch=1.2, squeeze=0.6, step=None) -> list:
    """The diameters the latch catches, from the largest it prints to below the tightest.

    One tooth moves the inside of the clamp by one pitch on its circumference, so by
    ``pitch / pi`` millimetres in diameter. The list starts at ``D + larger`` and steps down until
    it is at least ``D - smaller``; the last one may go a little past it, because the next tooth
    after that one no longer catches.
    """
    d = _number(D, DIAMETER_MIN, DIAMETER_MAX)
    lo, hi = _range(d, smaller, larger)
    p = _number(pitch, PITCH_MIN, PITCH_MAX)
    step = p / math.pi if step is None else _number(step, 0.05, 10.0)
    first = d + hi
    last = d - lo
    out = []
    x = first
    while x >= last - 1e-9:
        out.append(round(x, 9))
        x -= step
    if not out or out[-1] > last:
        out.append(round(last, 9))
    return out


def nominal_latch(D=20.0, smaller=2.0, larger=1.0, pitch=1.2, squeeze=0.6) -> float:
    """The catch that lies closest to the working diameter ``D - squeeze``."""
    d = _number(D, DIAMETER_MIN, DIAMETER_MAX)
    lo = _number(smaller, RANGE_MIN, RANGE_MAX)
    hi = _number(larger, RANGE_MIN, RANGE_MAX)
    sq = min(_number(squeeze, 0.0, RANGE_MAX), lo)
    want = d - sq
    got = latches(D=d, smaller=lo, larger=hi, pitch=pitch)
    if not got:
        return d
    return min(got, key=lambda x: abs(x - want))


def _array(points) -> np.ndarray:
    """A loop of points as the array a `CrossSection` wants."""
    return np.ascontiguousarray(np.asarray(points, dtype=float))


def _signed_area(loop) -> float:
    """Twice the signed area of a loop; positive when it runs counter-clockwise."""
    pts = np.asarray(loop, dtype=float)
    if len(pts) < 3:
        return 0.0
    x, y = pts[:, 0], pts[:, 1]
    return float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _loop(points) -> np.ndarray:
    """A loop of points, always counter-clockwise, so it adds plastic instead of cutting it away."""
    pts = np.asarray(points, dtype=float)
    if _signed_area(pts) < 0.0:
        pts = pts[::-1]
    return np.ascontiguousarray(pts)


def _polar(r, a) -> tuple:
    """A point at radius `r` and angle `a`."""
    return (r * math.cos(a), r * math.sin(a))


def _arc_points(r, a0, a1, forward=True) -> list:
    """Points along the circle of radius `r`, from `a0` to `a1`."""
    n = max(2, int(math.ceil(abs(a1 - a0) * SEGMENTS_PER_RAD)))
    angles = [a0 + (a1 - a0) * k / n for k in range(n + 1)]
    if not forward:
        angles.reverse()
    return [_polar(r, a) for a in angles]


def _annulus(r0, r1, a0, a1) -> list:
    """The open ring between the radii `r0` and `r1`, from `a0` counter-clockwise to `a1`."""
    a0, a1 = float(a0), float(a1)
    if a1 <= a0:
        a0, a1 = a1, a0
    a1 = min(a1, a0 + 2.0 * math.pi - 1e-6)
    return _arc_points(max(r1, 1e-6), a0, a1, True) + _arc_points(max(r0, 1e-3), a0, a1, False)


def _section(loops) -> mf.CrossSection:
    """One or more loops pulled together, so pieces that overlap become one flat part."""
    return mf.CrossSection([_loop(p) for p in loops if len(p) > 2], mf.FillRule.NonZero)


def _tooth(angle, r_root, r_base, r_tip, pitch_angle) -> list:
    """A triangular tooth that stands from `r_base` to `r_tip`, pointing at `angle`.

    `r_root` is inside the band, so the tooth grows out of the band instead of touching it along a
    line. The foot is as wide in the direction of the pitch as the tooth needs and the tip stands
    between its flanks, which makes a sawtooth that a neighbour can ride against.

    Both flanks are followed in a few steps, because they are the same line the pawl of the head
    leans on and that line is drawn in the radius: cut straight across, the two would cross.
    """
    half = TOOTH_FOOT * pitch_angle
    steps = max(1, int(math.ceil(abs(half) / FLANK_STEP)))

    def hold(step):
        return _polar(r_tip + (r_base - r_tip) * step / steps, angle + half * step / steps)

    def free(step):
        return _polar(r_base + (r_tip - r_base) * step / steps, angle - half + half * step / steps)

    return [_polar(r_root, angle - half), _polar(r_root, angle + half)] \
        + [hold(step) for step in range(steps + 1)][::-1] \
        + [free(step) for step in range(steps + 1)][::-1][1:]


def tail_tooth(angle=0.0, root=0.0, base=1.0, tip=1.4, pitch_angle=0.12) -> list:
    """The loop of one tooth on the outside face of the tail, as a helper for a mesh test."""
    return _tooth(float(angle), max(float(root), 1e-3), float(base), float(tip),
                  float(pitch_angle))


def pawl_tooth(angle=0.0, root=2.0, base=1.4, tip=1.0, pitch_angle=0.12, slope=0.0,
               hold=1.4) -> list:
    """The loop of one tooth on the inside face of the head, leaning against a tooth of the tail.

    Its holding face is the line the flank of the tooth of the tail runs along, carried on past the
    tip of that tooth and moved `CLEARANCE` off it, away from the body of that tooth: the two press
    flat against one another instead of on a point. `tip` is the radius the pawl reaches to, `hold`
    the radius the tip of the tooth of the tail stands at and `slope` the radians per millimetre
    that the flank runs at. The face is followed in steps for the same reason the flanks of the
    teeth of the tail are.
    """
    angle, root, base, tip, hold = (float(angle), float(root), float(base), float(tip),
                                    float(hold))
    slope = float(slope)
    lean = CLEARANCE / max(abs(hold), 1e-6)
    back = PAWL_BACK * float(pitch_angle)
    steps = max(1, int(math.ceil(abs(slope) * abs(base - tip) / FLANK_STEP)))

    def face(step):
        r = tip + (base - tip) * step / steps
        return _polar(r, angle + lean + slope * (hold - r))

    def spine(r):
        return _polar(r, angle + lean + slope * (hold - tip)
                      + back * (r - tip) / max(root - tip, 1e-6))

    return [face(step) for step in range(steps + 1)] + [spine(base), spine(root)]


def _angles_between(start, end, pitch_angle, phase=0.0) -> list:
    """The angles from `start` to `end` that lie on the pitch grid that starts at `phase`."""
    if end < start or pitch_angle <= 1e-9:
        return []
    k = math.ceil((start - phase) / pitch_angle - 1e-12)
    a = phase + k * pitch_angle
    out = []
    while a <= end + 1e-9:
        out.append(a)
        a += pitch_angle
    return out


def _tail_teeth(s) -> list:
    """The teeth on the outside of the tail, over everything that can pass under the head."""
    made = []
    root = s["inside"] + s["sink"]
    #: the tail is listed in the angle that runs on past a whole turn, so its grid has to be moved
    #: over by that turn to stay right above the teeth of the head
    for a in _angles_between(s["teeth_from"], s["teeth_to"], s["pitch_angle"], 2.0 * math.pi):
        made.append(tail_tooth(a, root, s["tail_out"], s["tail_out"] + s["tooth"],
                               s["pitch_angle"]))
    return made


def _pawl_teeth(s) -> list:
    """The teeth on the inside of the head, each leaning against a tooth of the tail."""
    made = []
    sink = 0.5 * s["sink"]
    for a in _angles_between(s["latch_angle"], s["head_angle"] - s["latch_angle"],
                             s["pitch_angle"]):
        made.append(pawl_tooth(a, s["head_out"] - sink, s["head_in"] + sink, s["pawl_tip"],
                               s["pitch_angle"], s["slope"], s["tail_out"] + s["tooth"]))
    return made


def _face(s, a, outer) -> float:
    """The radius of one face of the strip at the place `a`.

    Between the head and the tail the strip bends outward, and there both faces follow the same
    smooth step, so that the wall of the band keeps its thickness all the way over.
    """
    bend0, bend1 = s["head_angle"], s["head_angle"] + s["transition"]
    if a <= bend0:
        return s["head_out"] if outer else s["head_in"]
    if a >= bend1:
        return s["tail_out"] if outer else s["inside"]
    f = (a - bend0) / (bend1 - bend0)
    f = f * f * (3.0 - 2.0 * f)
    top, bottom = (s["head_out"], s["tail_out"]) if outer else (s["head_in"], s["inside"])
    return top + (bottom - top) * f


def _band(s, a0, a1, outer=True) -> list:
    """One face of the strip, from the place `a0` to the place `a1`, both faces counter-clockwise."""
    span = a1 - a0
    n = max(1, int(math.ceil(abs(span) * SEGMENTS_PER_RAD)))
    return [_polar(_face(s, a0 + span * k / n, outer), a0 + span * k / n) for k in range(n + 1)]


def _chamfer(s) -> float:
    """mm the outer corner of the free tip is cut away, so it cannot peel up from the bed."""
    return max(0.15, min(TIP_CHAMFER * s["tooth"], 0.4 * s["thickness"]))


def _strip_outline(s) -> list:
    """The one contour of the strip, running counter-clockwise around the plastic.

    It goes over the outside face of the head and down the transition to the outside face of the
    tail, along that face to the free tip, in over the chamfered corner of the tip and along the end
    of the tail, back over the inside face of the tail and up the transition to the inside face of
    the head, and is closed across the free end of the head.
    """
    bend1 = s["head_angle"] + s["transition"]
    end = 2.0 * math.pi + s["tip_angle"]
    cut = _chamfer(s)
    return _dedupe(
        _band(s, 0.0, bend1)
        + _band(s, bend1, end - cut / s["tail_out"])
        + [_polar(s["tail_out"] - cut, end), _polar(s["inside"], end)]
        + _band(s, end, bend1, False)
        + _band(s, bend1, 0.0, False))


def _dedupe(points) -> list:
    """The points of a contour, without the ones that lie on top of their neighbour."""
    out = []
    for x, y in points:
        if not out or abs(x - out[-1][0]) + abs(y - out[-1][1]) > 1e-9:
            out.append((float(x), float(y)))
    while len(out) > 2 and abs(out[0][0] - out[-1][0]) + abs(out[0][1] - out[-1][1]) <= 1e-9:
        out.pop()
    return out


def _tabs(s) -> list:
    """The two handles the user pinches: one on the free end of the head, one on the tail."""
    tab, sink = s["tab"], min(SINK, 0.25 * s["thickness"])
    head_a = min(TAB_ARC_MAX, max(min(TAB_ARC_MIN, 0.5 * s["head_angle"]),
                                  TAB_ARC * s["head_angle"]))
    #: the handle on the tail stands just behind its last tooth, so that squeezing it towards the
    #: handle of the head pulls the tail along the band under the head
    root = s["tail_out"]
    arm = max(tab, s["tooth"])
    arc = TAB_ARC * root / (root + arm)
    near = s["teeth_from"] - 2.0 * math.pi - TAB_GAP / root
    return [_annulus(s["head_out"] - sink, s["head_out"] + tab, 0.0, head_a),
            _annulus(root - sink, root + arm, near - arc, near)]


def _layout(diameter, thickness, width, smaller, larger, squeeze, pitch, material) -> dict:
    """Every place of one clamp, put together from the numbers of `_sizes`."""
    s = _sizes(diameter, thickness, width, smaller, larger, squeeze, pitch)
    s["material"] = _material(material)
    s["tab"] = min(TAB, max(0.2, 1.5 * s["tooth"]))
    s["sink"] = max(SINK, 0.2 * s["thickness"])
    s["strip"] = _strip_outline(s)
    s["tabs"] = _tabs(s)
    s["tail_teeth"] = _tail_teeth(s)
    s["pawl_teeth"] = _pawl_teeth(s)
    if not s["tail_teeth"] or not s["pawl_teeth"]:
        raise ValueError(tr("a hose clamp of {d:.1f} mm has no room left for its latch: use a "
                            "shorter range or a coarser pitch").format(d=s["diameter"]))
    pts = s["strip"] + [q for loop in s["tabs"] + s["tail_teeth"] + s["pawl_teeth"] for q in loop]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    s["origin"] = (0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys)))
    s["outside"] = max(xs) - min(xs)
    return s


def strip(diameter=20.0, thickness=1.6, width=8.0, smaller=2.0, larger=1.0, squeeze=0.6,
          pitch=1.2, material="PETG") -> dict:
    """The places the strip of a hose clamp lies, so a test or the manual can point at them.

    Everything `sizes` gives, plus the contour of the strip, the loops of both tabs and of every
    tooth, the centre the part is turned to so that it lands in the middle of the bed, and the width
    of the whole clamp on the bed. The teeth are given in the place they stand in when the clamp is
    printed, at its largest inside diameter.
    """
    return _layout(diameter, thickness, width, smaller, larger, squeeze, pitch, material)


def hose_clamp(diameter=20.0, thickness=1.6, width=8.0, smaller=2.0, larger=1.0, squeeze=0.6,
               pitch=1.2, material="PETG") -> mf.Manifold:
    """One printable hose clamp: a flat open strip standing on `z = 0` and centred in x and y.

    The clamp prints at its largest inside diameter, `diameter + larger`, and the head catches the
    teeth of the tail over the whole range down to `diameter - smaller`. The part is one contour
    extruded `width` millimetres high, so every wall is vertical and nothing overhangs. Every number
    is clamped to what prints and anything but a number is a ValueError.
    """
    s = _layout(diameter, thickness, width, smaller, larger, squeeze, pitch, material)
    loops = [s["strip"]] + s["tabs"] + s["tail_teeth"] + s["pawl_teeth"]

    body = mf.Manifold.extrude(_section(loops), s["width"])
    box = np.asarray(body.bounding_box(), dtype=float)
    body = body.translate((-0.5 * (box[0] + box[3]), -0.5 * (box[1] + box[4]), 0.0))
    if body.status() != mf.Error.NoError or body.is_empty():
        raise ValueError(tr("the hose clamp did not become one valid volume"))
    return body
