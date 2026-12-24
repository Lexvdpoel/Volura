"""Wind meters: the computational core of a printed cup anemometer that turns on a 608 bearing.

No Qt in this file: the meter is two printed parts returned side by side on the bed, so it can be
tested on its own and reused in the model and the export.

A **wind meter** has a **rotor** and a **post**. The rotor is a hub that carries `cups` half-sphere
**cups** on **arms**: every cup is a shell of `cup` millimetres across and `wall` millimetres thick,
cut in half so its open side faces the same way round for every cup - one way round the circle - and
the wind blowing into the open sides turns the rotor counter-clockwise seen from above. The hub
takes a 608 skate bearing (22.2 mm across, 7 mm deep) pressed in from below, with a through hole
above it, and a blind pocket in its bottom face for a small magnet that a reed switch or a hall
sensor below counts once a turn. The cups stand on their feet, cut 1 mm flat off the bottom, on the
same bed as the hub.

The post stands in a broom stick: a round post with a shoulder that touches only the inner ring of
the bearing, a spigot the 8 mm bore presses onto, and a disc under the rotor with a pocket for the
reed switch the magnet passes over, with a hole down for its wires. At the bottom a socket slides
over a 20 mm broom stick or tube and an M4 screw clamps it.

Everything is millimetres. The result is two closed volumes on `z = 0`, the rotor and the post
10 mm apart, centred in x and y together.
"""
from __future__ import annotations

import math

import manifold3d as mf

from .i18n import tr

#: mm the smallest and the widest cup across
CUP_MIN, CUP_MAX = 30.0, 80.0
#: mm the shortest and the longest arm, hub centre to cup centre
ARM_MIN, ARM_MAX = 40.0, 150.0
#: the fewest and the most cups on the rotor
CUPS_MIN, CUPS_MAX = 3, 4
#: mm the thinnest and the thickest wall of a cup shell
WALL_MIN, WALL_MAX = 1.2, 3.0
#: mm the diameter of the magnet pocket, 0 for none
MAGNET_D_MIN, MAGNET_D_MAX = 3.0, 12.0
#: mm the depth of the magnet pocket
MAGNET_H_MIN, MAGNET_H_MAX = 1.0, 6.0

#: mm the 608 bearing pocket is across; the 0.2 mm press fit is already in the 22.2
BEARING_D = 22.2
#: mm the 608 bearing is deep
BEARING_H = 7.0
#: mm the through hole above the bearing is across
SHAFT_D = 12.0
#: mm the hub is at least this far around, and stands clear of the magnet pocket by this much
HUB_MIN = 15.0
HUB_CLEAR = 1.5
#: mm of plastic between the magnet pocket and the bearing pocket
BEARING_GAP = 1.2
#: mm an arm is across and high, a bar from the hub to each cup
ARM_W, ARM_H = 8.0, 6.0
#: mm the cup centres stand clear of each other, so two cups never touch
CUP_CLEAR = 4.0
#: mm cut flat off the bottom of a cup, so it has a foot and stands on the bed
FOOT = 1.0
#: mm the rotor and the post stand apart on the bed
GAP = 10.0

#: mm the post is across and high
POST_D, POST_H = 30.0, 40.0
#: mm the shoulder on top of the post is across and high; it touches the inner ring of the bearing
SHOULDER_D, SHOULDER_H = 12.0, 1.0
#: mm the spigot is thinner than the 8 mm bore of the bearing, so it presses on
SPIGOT_D = 7.9
#: mm the spigot is as long as the bearing is deep
SPIGOT_H = BEARING_H
#: mm the disc under the rotor is across and thick, and its top stays this far under the rotor
DISC_D, DISC_T, DISC_GAP = 46.0, 4.0, 2.0
#: mm the pocket for a reed switch or a hall sensor is long, wide and deep
REED_L, REED_W, REED_T = 15.0, 5.0, 3.0
#: mm the hole down through the disc for the wires of the sensor
WIRE_D = 3.0
#: mm the socket at the bottom slides over a 20 mm broom stick or tube, with this bore
STICK_BORE = 20.4
#: mm the socket is long
SOCKET_H = 20.0
#: mm the M4 screw across the socket is across
M4_D = 4.5

#: the straight pieces the round parts are approximated with
SEGMENTS = 96
#: the pieces the spheres are approximated with; a geodesic sphere rounds up to a factor of four
CUP_SEGMENTS = 48


def _number(value, lo, hi, what):
    """A number of the wind meter in mm, or a ValueError that says what it must be."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        v = math.nan
    if not math.isfinite(v):
        raise ValueError(tr("the sizes of a wind meter must be numbers"))
    if not lo <= v <= hi:
        raise ValueError(tr("The {what} must be between {lo:g} and {hi:g} mm.").format(
            what=what, lo=lo, hi=hi))
    return v


def _count(value, lo, hi, what):
    """A whole number of the wind meter, or a ValueError that says what it must be."""
    try:
        v = int(float(value))
    except (TypeError, ValueError):
        raise ValueError(tr("the sizes of a wind meter must be numbers"))
    if not lo <= v <= hi:
        raise ValueError(tr("The {what} must be between {lo} and {hi}.").format(
            what=what, lo=lo, hi=hi))
    return v


def magnet_radius(magnet_d) -> float:
    """mm from the axis of the rotor to the centre of the magnet pocket.

    The pocket stands `BEARING_GAP` millimetres of plastic clear of the bearing pocket, so its
    centre is at the bearing radius plus that gap plus half the pocket; with no magnet the same
    radius still sets where the reed switch looks for it.
    """
    if magnet_d > 0.0:
        return 0.5 * BEARING_D + BEARING_GAP + 0.5 * (magnet_d + 0.2)
    return 15.4


def _sizes(cup, arm, cups, wall, magnet_d, magnet_h) -> dict:
    """The checked numbers of the wind meter and the dimensions it is made of.

    The cups stand on a circle of twice the arm across, so two of them stay `CUP_CLEAR`
    millimetres clear of each other or the arm grows or the cups shrink; the hub is as far around
    as the magnet pocket asks for, at least `HUB_MIN`; the cup volume is the shell of a half
    sphere, the foot cut left out because it is a millimetre deep.
    """
    d = _number(cup, CUP_MIN, CUP_MAX, tr("diameter of the cup"))
    a = _number(arm, ARM_MIN, ARM_MAX, tr("length of the arm"))
    n = _count(cups, CUPS_MIN, CUPS_MAX, tr("number of cups"))
    t = _number(wall, WALL_MIN, WALL_MAX, tr("wall thickness"))
    md = _number(magnet_d, 0.0, MAGNET_D_MAX, tr("diameter of the magnet"))
    if md > 0.0 and not MAGNET_D_MIN <= md:
        raise ValueError(
            tr("The diameter of the magnet must be between {lo:g} and {hi:g} mm, or 0 for "
               "none.").format(lo=MAGNET_D_MIN, hi=MAGNET_D_MAX))
    mh = _number(magnet_h, 0.0, MAGNET_H_MAX, tr("height of the magnet"))
    if md > 0.0 and not MAGNET_H_MIN <= mh:
        raise ValueError(
            tr("The height of the magnet must be between {lo:g} and {hi:g} mm, or 0 for "
               "none.").format(lo=MAGNET_H_MIN, hi=MAGNET_H_MAX))
    near = 2.0 * a * math.sin(math.pi / n)
    if near < d + CUP_CLEAR:
        raise ValueError(tr("The cups would touch each other: make the arm longer or the cups "
                            "smaller."))
    r_m = magnet_radius(md)
    r_h = max(HUB_MIN, r_m + 0.5 * (md + 0.2) + HUB_CLEAR)
    r = 0.5 * d
    z_c = r - FOOT
    hub_h = z_c + 0.5 * ARM_H
    vol = (2.0 / 3.0) * math.pi * (r ** 3 - max(r - t, 0.0) ** 3)
    return {"cup": d, "arm": a, "cups": n, "wall": t, "magnet_d": md, "magnet_h": mh,
            "hub_r": r_h, "magnet_r": r_m, "cup_z": z_c, "hub_h": hub_h,
            "span": 2.0 * (a + r), "height": hub_h, "cup_volume": vol, "circle_d": 2.0 * a}


def sizes(cup=50.0, arm=70.0, cups=3, wall=1.6, magnet_d=6.0, magnet_h=3.0) -> dict:
    """The numbers a wind meter is made of, so a dialog can show them.

    `cup` is how wide a cup is across, `arm` from the hub centre to a cup centre, `cups` how many
    cups stand on the rotor, `wall` how thick a cup shell is and `magnet_d` × `magnet_h` the magnet
    the reed switch counts, 0 for none. The derived dimensions are `span` how far the rotor reaches
    across, `height` how high the hub stands, `cup_volume` the plastic in one cup and `circle_d`
    the circle the cup centres run on. Out of range inputs and cups that touch are a ValueError.
    """
    s = _sizes(cup, arm, cups, wall, magnet_d, magnet_h)
    return {key: s[key] for key in ("cup", "arm", "cups", "wall", "magnet_d", "magnet_h",
                                    "hub_r", "magnet_r", "span", "height", "cup_volume",
                                    "circle_d")}


def _cut(a, b) -> mf.Manifold:
    """What two solids have in common: `a` without what is outside `b`."""
    return a - (a - b)


def _cup(s) -> mf.Manifold:
    """One half-sphere cup on its own, at the origin, its foot on `z = 0`.

    The shell is a sphere of `cup/2` with a sphere of `cup/2 - wall` cut out of it; the half with
    the dome at +y is kept, so the open side faces -y, and the bottom 1 mm is cut flat so the cup
    stands on a foot instead of on a point. The sphere centre ends up `FOOT` millimetres under
    `cup/2`, so a cup placed at the end of its arm stands on the same bed as the hub.
    """
    r = 0.5 * s["cup"]
    shell = mf.Manifold.sphere(r, CUP_SEGMENTS) - mf.Manifold.sphere(r - s["wall"], CUP_SEGMENTS)
    dome = mf.Manifold.cube([4 * r, 2 * r, 2 * r]).translate((-2 * r, 0.0, -r))
    foot = mf.Manifold.cube([4 * r, 4 * r, 2 * r]).translate((-2 * r, -2 * r, -r + FOOT))
    return _cut(_cut(shell, dome), foot)


def _rotor(s) -> mf.Manifold:
    """The rotor: a hub with a bearing pocket from below, `cups` arms and a cup on each."""
    r_h, z_c = s["hub_r"], s["cup_z"]
    rotor = mf.Manifold.cylinder(s["hub_h"], r_h, r_h, SEGMENTS)
    arm = mf.Manifold.cube([s["arm"], ARM_W, ARM_H]).translate(
        (0.0, 0.0, z_c - 0.5 * ARM_H))
    # the arm runs beside the rim, on the side of the dome, so its end grows into the back of
    # the shell instead of meeting the thin rim edge; it stops at the cup: nothing of it in the
    # bowl, nothing across the open side
    r = 0.5 * s["cup"]
    centre = (s["arm"], 0.0, z_c)
    bowl = mf.Manifold.sphere(r - s["wall"], CUP_SEGMENTS).translate(centre)
    mouth = _cut(mf.Manifold.sphere(r, CUP_SEGMENTS),
                 mf.Manifold.cube([4 * r, 2 * r, 4 * r]).translate((-2 * r, -2 * r, -2 * r))
                 ).translate(centre)
    arm = arm - bowl - mouth
    cup = _cup(s).translate((s["arm"], 0.0, 0.5 * s["cup"] - FOOT))
    for k in range(s["cups"]):
        turn = (0.0, 0.0, 360.0 * k / s["cups"])
        rotor = rotor + arm.rotate(turn) + cup.rotate(turn)
    bearing = mf.Manifold.cylinder(BEARING_H, 0.5 * BEARING_D, 0.5 * BEARING_D, SEGMENTS)
    shaft = mf.Manifold.cylinder(s["hub_h"] - BEARING_H + 2.0, 0.5 * SHAFT_D, 0.5 * SHAFT_D,
                                 SEGMENTS).translate((0.0, 0.0, BEARING_H))
    rotor = rotor - bearing - shaft
    if s["magnet_d"] > 0.0:
        r = 0.5 * (s["magnet_d"] + 0.2)
        pocket = mf.Manifold.cylinder(s["magnet_h"] + 1.0, r, r, 64).translate(
            (s["magnet_r"], 0.0, -1.0))
        rotor = rotor - pocket
    return rotor


def _post(s) -> mf.Manifold:
    """The post: a round post with the bearing shoulder and spigot on top, the sensor disc under
    the rotor and a socket for a broom stick at the bottom."""
    post = mf.Manifold.cylinder(POST_H, 0.5 * POST_D, 0.5 * POST_D, SEGMENTS)
    post = post + mf.Manifold.cylinder(SHOULDER_H, 0.5 * SHOULDER_D, 0.5 * SHOULDER_D, SEGMENTS
                                       ).translate((0.0, 0.0, POST_H))
    post = post + mf.Manifold.cylinder(SPIGOT_H, 0.5 * SPIGOT_D, 0.5 * SPIGOT_D, 64
                                       ).translate((0.0, 0.0, POST_H + SHOULDER_H))
    z_disc = POST_H + SHOULDER_H - DISC_GAP - DISC_T
    post = post + mf.Manifold.cylinder(DISC_T, 0.5 * DISC_D, 0.5 * DISC_D, SEGMENTS
                                       ).translate((0.0, 0.0, z_disc))
    # a 45 degree cone under the disc, so it prints without a flat overhang
    cone_h = 0.5 * (DISC_D - POST_D)
    post = post + mf.Manifold.cylinder(cone_h, 0.5 * POST_D, 0.5 * DISC_D, SEGMENTS
                                       ).translate((0.0, 0.0, z_disc - cone_h))
    r_m = s["magnet_r"]
    reed = mf.Manifold.cube([REED_L, REED_W, REED_T + 1.0]).translate(
        (r_m - 0.5 * REED_L, -0.5 * REED_W, z_disc + DISC_T - REED_T))
    # the wire hole runs down through the disc and the cone under it, out beside the post
    wire = mf.Manifold.cylinder(DISC_T + cone_h + 3.0, 0.5 * WIRE_D, 0.5 * WIRE_D, 32
                                ).translate((r_m, 0.0, z_disc - cone_h - 2.0))
    bore = mf.Manifold.cylinder(SOCKET_H, 0.5 * STICK_BORE, 0.5 * STICK_BORE, SEGMENTS)
    m4 = mf.Manifold.cylinder(POST_D, 0.5 * M4_D, 0.5 * M4_D, 32).rotate((0.0, 90.0, 0.0))
    m4 = m4.translate((0.5 * STICK_BORE - 1.0, 0.0, 0.5 * SOCKET_H))
    return post - reed - wire - bore - m4


def wind_speed(turns_per_second, arm) -> float:
    """A rough wind speed in m/s from how fast the cups turn, with `arm` the arm in mm.

    Every turn a cup runs a little under three times the length of the circle it runs on, so the
    speed is 2π × arm/1000 × turns × 3. The 3 is the usual cup factor of anemometers; it is an
    estimate to be calibrated, for instance against a car driving past at a known speed on a calm
    day, and reads a little low in gusty wind.
    """
    return 2.0 * math.pi * (arm / 1000.0) * float(turns_per_second) * 3.0


def wind_note(s) -> str:
    """The one line a dialog shows: the circle the cups run on and what a turn a second means."""
    return tr("Cups on a {d} mm circle; one turn a second is about {v} m/s").format(
        d=f"{round(s['circle_d'], 1):g}", v=f"{round(wind_speed(1.0, s['arm']), 1):g}")


def wind_meter(cup=50.0, arm=70.0, cups=3, wall=1.6, magnet_d=6.0, magnet_h=3.0) -> mf.Manifold:
    """One printable wind meter: the rotor and the post side by side on the bed, 10 mm apart.

    The rotor is `cups` half-sphere cups of `cup` millimetres on arms of `arm` millimetres around a
    hub that takes a 608 bearing, with a pocket for a `magnet_d` × `magnet_h` magnet in its bottom
    face for the reed switch to count; the post carries the bearing on a spigot and a disc for the
    sensor under the rotor and stands in a broom stick. Both stand on `z = 0` and are built to be
    printed as they lie: the rotor on its hub bottom and the cup feet, the cups' rims vertical, and
    the low outside of each shell overhangs a little, which prints fine without support at these
    sizes. The two parts are centred in x and y together; every number is checked and anything out
    of range is a ValueError.
    """
    s = _sizes(cup, arm, cups, wall, magnet_d, magnet_h)
    rotor = _rotor(s)
    post = _post(s).translate((0.5 * s["span"] + GAP + 0.5 * DISC_D, 0.0, 0.0))
    m = rotor + post
    b = m.bounding_box()
    return m.translate((-0.5 * (b[0] + b[3]), -0.5 * (b[1] + b[4]), -b[2]))