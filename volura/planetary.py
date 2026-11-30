"""Planetary gears: the computational core for a gearbox that prints in one afternoon.

No Qt in this file. It plans the tooth counts of a planetary gear set, gives the closed
contours of the ring gear that goes with them and makes the parts of the gearbox as closed
volumes that each stand on `z = 0`, so they can be tested on their own and laid out side by
side on the bed.

A **planetary gear set** has three gears on one axis: a **sun** in the middle, `planets`
wheels that roll round it on the inside of an internal **ring** gear, and a **carrier** that
holds the axes of the planets. The ring is fixed, the sun is turned and the carrier comes
round slower than the sun: the planet is held between the two pitch circles and can only
walk round the sun, so one turn of the carrier costs the sun as many teeth as the ring has
above the sun. The ratio of a fixed-ring set is therefore

    i = 1 + Zr / Zs

with `Zr` and `Zs` the teeth of the ring and of the sun, and it does not matter how many
teeth the planets have: they only have to fit. They do, because the ring rolls on the
outside of the planets and the sun on their inside, which makes

    Zr = Zs + 2 Zp

for the tooth counts of the planets `Zp`. The planets have to be put in at equal angles,
which asks that `(Zs + Zr)` is a whole multiple of their number, and they may not touch each
other, which asks that the room between two of them on the pitch circle is wider than a
tooth of either.

**The ring gear.** The space between two teeth of a ring gear is the tooth of an external
gear of the same tooth count and the same module: a ring is what is left when such a wheel
is turned into a negative, so its teeth point inwards and its addendum and dedendum are
swapped — its tip circle is `m` *under* the pitch circle and the bottom of its spaces `1.25 m`
above it. The same involute flanks run between those circles, on the same base circle, and
the `backlash` is added to the space instead of being taken off the tooth: a ring with play
in it has the play where the tooth of the other wheel stands.

**The parts.** `gearbox` lays the parts out as they print, each on the face it prints on: the
ring gear with a housing band and a flange with four screw holes, the sun with the bore the
input shaft goes into, a planet per place on the carrier, the carrier with its standing pins
and its output coupling, and a lid that holds the planets in. With two stages the carrier of
the first carries the sun of the second and the two ratios multiply, which is how a ratio
that no single set can reach is still made with one ring of 120 teeth.
"""
from __future__ import annotations

import math

import manifold3d as mf
import numpy as np

from . import gears
from .geom import affine, rotation_matrix
from .i18n import tr
from .vector2d import arc_points

#: the ratio the dialog asks for, and the module it asks it with
RATIO_MIN, RATIO_MAX, RATIO_DEFAULT = 1.5, 100.0, 5.0
MODULE_MIN, MODULE_MAX, MODULE_DEFAULT = 0.5, 3.0, 1.0
#: the number of planets a set is built with, and the stages it can have
PLANETS_MIN, PLANETS_MAX = 3, 5
STAGES = (1, 2)
#: the fewest teeth the sun may have and the most the ring may have in the search
SUN_MIN_DEFAULT, RING_MAX_DEFAULT = 12, 120
#: a planet with fewer teeth than this has no room left for the pin it turns on
PLANET_MIN_TEETH = 10
#: a ring of fewer teeth than this is a slot instead of a gear
RING_TEETH_MIN = 12
#: the pressure angle the whole gearbox is cut with
ANGLE = 20.0
#: mm of wall the ring gear has round the bottom of its spaces
RIM = 4.0
#: the play of the teeth and the room a printed hole gets, in millimetres
DEFAULT_BACKLASH, DEFAULT_CLEARANCE = 0.1, 0.2
#: the width of the gears and of the ring band, and the height the dialog asks them with
WIDTH_MIN, WIDTH_MAX, WIDTH_DEFAULT = 4.0, 24.0, 8.0
#: mm the ring gear stands above the disc of the carrier, room for the lid to rest on
LID_ROOM = 1.0
#: mm how wide the flange of the housing is and how thick it is
FLANGE_W, FLANGE_T = 6.0, 3.0
#: the screw holes in that flange, and the circle they stand on: M3 clearance
SCREW_HOLE, SCREWS = 3.2, 4
BOLT_SET = 3.5
#: the lid that holds the planets in: its thickness, the lip that finds the ring and its wall
LID_T, LID_LIP, LIP_WALL = 3.0, 4.0, 1.5
#: the pin the planets turn on, and mm it may reach past the gears into the room under them
PIN_D, PIN_OVER = 3.0, 1.0
#: the least wall a planet may keep round that pin
PIN_WALL = 0.8
#: the output coupling: a stub of 8 mm, or a bore of 5 mm with a flat
OUTPUT_STUB, OUTPUT_D_BORE = "stub", "d_bore"
OUTPUTS = (OUTPUT_STUB, OUTPUT_D_BORE)
STUB_D, DSHAFT_D = 8.0, 5.0
#: mm the stub stands past the lid
STUB_OVER = 1.0
#: mm how thick the disc of the carrier is
CARRIER_T = 4.0
#: the input bore: a round shaft, a shaft with a flat, or the shaft of a NEMA 17 motor
INPUT_ROUND, INPUT_D_SHAFT, INPUT_MOTOR = "round", "d_shaft", "motor"
INPUTS = (INPUT_ROUND, INPUT_D_SHAFT, INPUT_MOTOR)
SHAFT_MIN, SHAFT_MAX, SHAFT_DEFAULT = 2.0, 12.0, 5.0
#: the flat of a D-shaft, mm deep on the radius, and the shaft of a NEMA 17 motor
FLAT_D, MOTOR_SHAFT = 0.5, 5.0
#: the NEMA 17 face: the plate across, the circle of its four holes and the hole over its boss
MOTOR_PLATE, MOTOR_BOLTS, MOTOR_BOSS, MOTOR_HOLE = 42.3, 31.0, 22.5, 3.2
#: mm from the middle of that plate to one of its corners, which is what has to fit the bore
MOTOR_CORNER = 0.5 * math.sqrt(2.0) * MOTOR_PLATE
#: mm how thick that plate is, and the least of the sun that must stand on it
MOTOR_T, MOTOR_LAND = 3.0, 2.0
#: mm between the parts of a gearbox as they stand side by side on the bed
BED_GAP = 8.0
#: how finely the flanks and the circles are cut, and mm past a face that a cut reaches
TOL = 0.02
SEGMENTS, MARGIN = 96, 1.0


def _number(value, lo, hi, what) -> float:
    """A size that is asked for, taken to the range a gearbox is made in; no number is refused."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        v = math.nan
    if not math.isfinite(v):
        raise ValueError(tr("the {what} of a planetary gearbox must be a number")
                         .format(what=what))
    return max(lo, min(hi, v))


def _whole(value, lo, hi, what) -> int:
    """A count that is asked for, as a whole number in the range a gearbox is made in."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(tr("the {what} of a planetary gearbox must be a whole number")
                         .format(what=what)) from None
    if not math.isfinite(v):
        raise ValueError(tr("the {what} of a planetary gearbox must be a whole number")
                         .format(what=what))
    return int(max(lo, min(hi, round(v))))


def _involute(a) -> float:
    """The involute function tan(a) − a: how far the flank has turned at angle `a`."""
    return math.tan(a) - a


def ring_gear(teeth, module=2.0, pressure_angle=20.0, backlash=DEFAULT_BACKLASH, rim=RIM,
              tol=TOL) -> list[np.ndarray]:
    """The closed contours of an internal gear: the toothed bore and the circle round it.

    The first loop is the outside of the ring, counter-clockwise, the circle of the root of
    the spaces plus twice `rim` of wall; the second is the toothed bore, clockwise, so the
    two together are a ring with teeth that point inwards. A space of the ring is the tooth
    of an external gear of the same tooth count with its addendum and dedendum swapped: the
    tip of a ring tooth stands `module` under the pitch circle and the bottom of a space
    `1.25 × module` above it, and the flanks between them are the involutes of the same base
    circle. `backlash` is added to the space, half on each side, where an external gear takes
    it off its teeth, so a ring and a wheel of the same module have that play between them.

    `teeth` is the number of teeth and `module` the pitch diameter per tooth in millimetres,
    so the pitch diameter is `teeth × module`. `rim` is the wall the ring keeps round the
    bottom of its spaces and `tol` how far a chord of a flank may stand from the true curve.
    A ring of fewer than 12 teeth, a module, an angle or a rim that is not one that prints
    and a backlash that is wider than a space are refused.
    """
    z = int(teeth)
    if z != teeth or z < RING_TEETH_MIN:
        raise ValueError(tr("A ring gear has at least 12 teeth."))
    m = float(module)
    if m < MODULE_MIN or m > MODULE_MAX:
        raise ValueError(tr("The module must be between 0.5 and 3 mm."))
    pa = float(pressure_angle)
    if pa < gears.ANGLE_MIN or pa > gears.ANGLE_MAX:
        raise ValueError(tr("The pressure angle must be between 14.5 and 30 degrees."))
    play = float(backlash)
    if play < 0.0:
        raise ValueError(tr("The backlash may not be negative."))
    wall = float(rim)
    if wall <= 0.0:
        raise ValueError(tr("The rim of a ring gear must be thicker than nothing."))
    r = 0.5 * m * z                            # pitch circle
    rt, rr = r - m, r + 1.25 * m               # tip of a tooth and bottom of a space
    r_out = rr + wall
    phi = math.radians(pa)
    rb = r * math.cos(phi)                     # the involutes unwind from this circle
    if rt <= 0.0:
        raise ValueError(tr("The teeth of the ring gear eat its middle."))
    # half a space on the pitch circle, plus half of the backlash on each side of it
    half = math.pi / (2.0 * z) + 0.5 * play / r
    if half >= math.pi / z:
        raise ValueError(tr("The backlash leaves nothing of the teeth of the ring."))
    k = half + _involute(phi)                  # half a space at radius ρ: k − involute(α)
    tol = max(1e-6, float(tol))
    a_root = 0.0 if rb >= rt else math.acos(rb / rt)   # no involute below the base circle
    a_tip = math.acos(min(1.0, rb / rr))
    r_start = max(rb, rt)

    def flank(psi, sign, a):
        rho = rb / math.cos(a)
        ang = psi + sign * (k - _involute(a))
        return rho * np.array([math.cos(ang), math.sin(ang)])

    pts: list[np.ndarray] = []
    for i in range(z):
        psi = 2.0 * math.pi * i / z            # the middle of a space
        edge = k - _involute(a_root)           # half a space where the flank begins
        # the tooth of the ring between this space and the one before it, along its tip circle
        pts += list(arc_points(np.zeros(2), rt, psi - 2.0 * math.pi / z + edge,
                               psi - edge, tol)[:-1])
        if r_start > rt:
            pts.append(rt * np.array([math.cos(psi - edge), math.sin(psi - edge)]))
        out: list[np.ndarray] = []
        gears._sample(lambda a: flank(psi, -1.0, a), a_root, a_tip, tol, out)
        pts += [r_start * np.array([math.cos(psi - edge), math.sin(psi - edge)])]
        pts += out
        foot = k - _involute(a_tip)            # half a space at the bottom of the space
        pts += [rr * np.array([math.cos(psi - foot), math.sin(psi - foot)])]
        pts += list(arc_points(np.zeros(2), rr, psi - foot, psi + foot, tol)[:-1])
        pts += [rr * np.array([math.cos(psi + foot), math.sin(psi + foot)])]
        back: list[np.ndarray] = []
        gears._sample(lambda a: flank(psi, +1.0, a), a_tip, a_root, tol, back)
        pts += back
        pts += [r_start * np.array([math.cos(psi + edge), math.sin(psi + edge)])]
        if r_start > rt:
            pts.append(rt * np.array([math.cos(psi + edge), math.sin(psi + edge)]))
    bore = gears._loop(np.asarray(pts, dtype=float))[::-1]  # clockwise: a tooth is a hole
    return [arc_points(np.zeros(2), r_out, 0.0, 2.0 * math.pi, tol)[:-1],
            np.ascontiguousarray(bore)]


def plan(ratio, module=1.0, planets=3, sun_min=SUN_MIN_DEFAULT, ring_max=RING_MAX_DEFAULT,
         close=False):
    """The tooth counts of one stage: `(sun, planet, ring, exact ratio)`.

    The ring stands still, the sun is turned and the carrier comes out, so the ratio is
    `1 + Zr / Zs` and the planets only have to fit between the two: `Zr = Zs + 2 Zp`. Every
    pair of counts that fits is looked at — a sun of at least `sun_min` teeth, a ring of at
    most `ring_max`, a planet of at least `PLANET_MIN_TEETH` — and of those the ones are kept
    in which the planets can be put at equal angles, which asks a whole number of tooth pairs
    for every planet, `(Zs + Zr) / planets`, and in which the teeth of the ring come round
    again after one step of the planets, which asks a whole number of half turns of the ring
    for every planet, `2 Zr / planets` - only then can every planet stand with a tooth in a
    space of the ring and the sun with that too - and in which no two planets touch, which
    asks more room between them on their pitch circle than a tooth of either needs. Of what is
    left the set whose exact ratio lies closest to `ratio` is the answer; of two that are
    equally near the one with the smallest ring wins. A ratio of 1 or less and counts that
    leave no room for the smallest planet are refused, and so is a ratio that no set of these
    sizes can reach; that answer names the ratios that would. A module and a number of planets
    outside the range a gearbox is made in are taken to the nearest of that range, as every
    number here is. With `close` set such a ratio is answered with the nearest set that does fit
    instead, which is what a stage of a gearbox needs: whole teeth never make exactly the square
    root of a ratio.
    """
    wanted = _number(ratio, -math.inf, math.inf, "ratio")
    if not wanted > 1.0:
        raise ValueError(tr("The ratio of a planetary gear must be greater than 1."))
    m = _number(module, MODULE_MIN, MODULE_MAX, "module")
    n = _whole(planets, PLANETS_MIN, PLANETS_MAX, "number of planets")
    zs_min = _whole(sun_min, 3, RING_MAX_DEFAULT, "number of teeth of the sun")
    zr_max = _whole(ring_max, 6, RING_MAX_DEFAULT * 4, "number of teeth of the ring")
    if zr_max < zs_min + 2 * PLANET_MIN_TEETH:
        raise ValueError(tr("There is no room for a planet between a sun of {sun} teeth and a "
                            "ring of {ring} teeth.").format(sun=zs_min, ring=zr_max))
    room = 2.0 * math.sin(math.pi / n)
    best, lo, hi = None, math.inf, -math.inf
    for zs in range(zs_min, zr_max - 2 * PLANET_MIN_TEETH + 1):
        for zp in range(PLANET_MIN_TEETH, (zr_max - zs) // 2 + 1):
            zr = zs + 2 * zp
            if (zs + zr) % n or (2 * zr) % n:
                continue                          # the planets cannot all be put in
            a = 0.5 * (zs + zp) * m               # the circle the planets stand on
            if a * room <= (zp + 2.0) * m + 1.0:
                continue                          # two planets would touch each other
            exact = 1.0 + zr / zs
            lo, hi = min(lo, exact), max(hi, exact)
            key = (round(abs(exact - wanted), 9), zr, zs)
            if best is None or key < best[0]:
                best = (key, (zs, zp, zr, exact))
    if best is None:
        raise ValueError(tr("No planetary gear fits a sun of {sun} teeth, a ring of {ring} "
                            "teeth and {planets} planets at all.").format(
                                sun=zs_min, ring=zr_max, planets=n))
    if not close and not lo <= wanted <= hi:
        raise ValueError(tr("No planetary gear of ratio {ratio} fits a ring of {ring} teeth "
                            "with {planets} planets; the ratios that fit lie between {lo} and "
                            "{hi}.").format(ratio=f"{wanted:.3f}", ring=zr_max, planets=n,
                                            lo=f"{lo:.3f}", hi=f"{hi:.3f}"))
    return best[1]


def stage_plan(ratio, module=1.0, planets=3, stages=1, sun_min=SUN_MIN_DEFAULT,
               ring_max=RING_MAX_DEFAULT) -> list[tuple]:
    """The tooth counts of every stage of a gearbox of `stages` stages.

    A set of one stage is `plan` of the whole ratio. A set of two stages carries the sun of
    the second on the carrier of the first, so the sun of the second turns with the carrier
    of the first and the two ratios are multiplied: each stage is planned for the square root
    of what the gearbox has to give, which makes both stages as near to one another as whole
    teeth allow, and each takes the nearest ratio that does fit, so the exact ratio of the
    gearbox is the product of the two exact ratios and rarely the number asked for. A gearbox
    of three stages is not made: `stages` is 1 or 2.
    """
    try:
        n = int(stages)
    except (TypeError, ValueError):
        n = 0
    if n not in STAGES or float(n) != float(stages):
        raise ValueError(tr("A planetary gearbox has one or two stages."))
    wanted = _number(ratio, -math.inf, math.inf, "ratio")
    if not wanted > 1.0:
        raise ValueError(tr("The ratio of a planetary gear must be greater than 1."))
    each = math.sqrt(wanted) if n == 2 else wanted
    return [plan(each, module=module, planets=planets, sun_min=sun_min, ring_max=ring_max,
                 close=True)
            for _i in range(n)]


def _cyl(r, z0, z1) -> mf.Manifold:
    """A cylinder of radius `r` on the axis, from `z0` to `z1`."""
    return mf.Manifold.cylinder(max(z1 - z0, 1e-6), max(r, 1e-6), max(r, 1e-6),
                                SEGMENTS).translate((0.0, 0.0, z0))


def _tube(r_out, r_in, z0, z1) -> mf.Manifold:
    """A ring of wall between two circles, from `z0` to `z1`."""
    return _cyl(r_out, z0, z1) - _cyl(r_in, z0 - MARGIN, z1 + MARGIN)


def _box(x0, x1, y0, y1, z0, z1) -> mf.Manifold:
    """A block between two opposite corners."""
    lo = np.array([min(x0, x1), min(y0, y1), min(z0, z1)], dtype=float)
    hi = np.array([max(x0, x1), max(y0, y1), max(z0, z1)], dtype=float)
    return mf.Manifold.cube((hi - lo).tolist(), center=False).translate(lo)


def _prism(loops, z0, z1) -> mf.Manifold:
    """The solid a closed contour, or a contour with holes in it, makes between `z0` and `z1`."""
    cs = mf.CrossSection([np.ascontiguousarray(np.asarray(q, dtype=float)) for q in loops])
    return mf.Manifold.extrude(cs, max(z1 - z0, 1e-6)).translate((0.0, 0.0, z0))


def _shift(man, at) -> mf.Manifold:
    """The solid moved to `at` in the plane of the bed, keeping the height it stands at."""
    return man.translate((float(at[0]), float(at[1]), 0.0))


def _shaft(r, flat, z0, z1) -> mf.Manifold:
    """The hole a shaft turns in: a circle of `r`, with room for a flat of `flat` mm on one side.

    The flat is a chord at `r − flat` from the axis, so the hole is the circle with the piece
    above that chord taken off - the shape a D-shaft needs, without a loose slot anywhere. The
    contour is walked as one arc over the bottom and closed by the chord itself, which keeps the
    cutter a clean solid instead of a union of two that only touch.
    """
    f = min(max(float(flat), 0.0), r)
    if f <= 0.0:
        return _cyl(r, z0, z1)
    a = math.asin((r - f) / r)
    return _prism([arc_points((0.0, 0.0), r, math.pi - a, 2.0 * math.pi + a, TOL)[:-1]], z0, z1)


def _bolts(r_bolt) -> list:
    """The places of the `SCREWS` screw holes on the circle `r_bolt`, between the planets."""
    return [(r_bolt * math.cos(math.pi / 4.0 + 2.0 * math.pi * i / SCREWS),
             r_bolt * math.sin(math.pi / 4.0 + 2.0 * math.pi * i / SCREWS))
            for i in range(SCREWS)]


def _geom(ratio=RATIO_DEFAULT, module=MODULE_DEFAULT, planets=3, stages=1,
          width=WIDTH_DEFAULT, input=INPUT_ROUND, shaft=SHAFT_DEFAULT, output=OUTPUT_STUB,
          backlash=DEFAULT_BACKLASH, clearance=DEFAULT_CLEARANCE,
          sun_min=SUN_MIN_DEFAULT, ring_max=RING_MAX_DEFAULT) -> dict:
    """Every size of the gearbox in millimetres, as a dictionary of plain numbers.

    One entry per stage, with the teeth of its sun, planet and ring, the ratio those teeth
    give, the distance between the sun's axis and a planet's axis, the place of every planet,
    the height of the ring and the circles of its housing: the band round the ring gear, the
    flange at its foot and the circle the screw holes of flange and lid stand on. The last
    entry is what the gearbox as a whole comes to: the product of the ratios of the stages,
    the height of the stack with its lid on and the greatest diameter over the flange.
    """
    m = _number(module, MODULE_MIN, MODULE_MAX, "module")
    w = _number(width, WIDTH_MIN, WIDTH_MAX, "width")
    play = _number(backlash, 0.0, 1.0, "backlash")
    clr = _number(clearance, 0.0, 1.0, "clearance")
    n_pl = _whole(planets, PLANETS_MIN, PLANETS_MAX, "number of planets")
    if input not in INPUTS:
        raise ValueError(tr("The input of a planetary gearbox is a round shaft, a shaft with a "
                            "flat or a NEMA 17 motor."))
    if output not in OUTPUTS:
        raise ValueError(tr("The output of a planetary gearbox is a stub of 8 mm or a bore of "
                            "5 mm."))
    d_in = MOTOR_SHAFT if input == INPUT_MOTOR else _number(shaft, SHAFT_MIN, SHAFT_MAX,
                                                            "shaft diameter")
    if input == INPUT_MOTOR:
        # a sun that carries the plate of a motor needs enough teeth to stand on: the search for
        # the wheels starts at that sun, so a motor is not refused for a set that was too small
        sun_min = max(int(sun_min), int(math.ceil(2.0 * (0.5 * MOTOR_BOSS + MOTOR_LAND
                                                         + 1.25 * m) / m)))
    steps = stage_plan(ratio, module=m, planets=n_pl, stages=stages, sun_min=sun_min,
                       ring_max=ring_max)
    made = []
    for zs, zp, zr, exact in steps:
        r_sun, r_planet, r_ring = 0.5 * zs * m, 0.5 * zp * m, 0.5 * zr * m
        a = gears.center_distance(zs, zp, m)
        flat = FLAT_D if input in (INPUT_D_SHAFT, INPUT_MOTOR) else 0.0
        r_bore = 0.5 * d_in + clr
        if r_bore + flat + PIN_WALL > r_sun - 1.25 * m:
            raise ValueError(tr("A shaft of {shaft} mm leaves too little material in a sun of "
                                "{sun} teeth at module {module}.").format(
                                    shaft=f"{d_in:g}", sun=zs, module=f"{m:g}"))
        if 0.5 * PIN_D + clr + PIN_WALL > r_planet - 1.25 * m:
            raise ValueError(tr("A planet of {planets} teeth at module {module} is too small to "
                                "hold a pin of {pin} mm.").format(planets=zp, module=f"{m:g}",
                                                                   pin=f"{PIN_D:g}"))
        r_carrier = r_ring - m - clr
        if a + 0.5 * PIN_D + 1.0 > r_carrier:
            raise ValueError(tr("The planets of this set stick out over a carrier that still "
                                "fits in the ring."))
        if input == INPUT_MOTOR and r_sun - 1.25 * m < 0.5 * MOTOR_BOSS + MOTOR_LAND:
            raise ValueError(tr("A sun of {sun} teeth at module {module} is too small to stand on "
                                "the plate of a NEMA 17 motor; make the module coarser or the sun "
                                "bigger.").format(sun=zs, module=f"{m:g}"))
        if input == INPUT_MOTOR and r_ring - m - clr < MOTOR_CORNER:
            raise ValueError(tr("The plate of a NEMA 17 motor does not fit through a ring of "
                                "{ring} teeth at module {module}; make the module coarser or the "
                                "ring bigger.").format(ring=zr, module=f"{m:g}"))
        sun_off = MOTOR_T if input == INPUT_MOTOR else 0.0
        stack = clr + sun_off
        pin_len = w + clr + min(PIN_OVER, stack)
        angles = [2.0 * math.pi * k / n_pl for k in range(n_pl)]
        # every planet stands with a tooth outwards in a space of the ring, and the sun with a
        # space or a tooth towards it - whichever of the two the planet's own teeth allow
        sun_phase = 0.0 if zp % 2 else -math.pi / zs
        spins = [th + (0.0 if (zr * k) % n_pl == 0 else math.pi / zp)
                 for k, th in enumerate(angles)]
        made.append(dict(stage=len(made) + 1, sun=zs, planet=zp, ring=zr, ratio=exact,
                         module=m, width=w, backlash=play, clearance=clr, input=input,
                         shaft=d_in, output=output, r_sun=r_sun, r_planet=r_planet,
                         r_ring=r_ring, r_bore=r_bore, flat=flat, center=a, stack=stack,
                         ring_t=stack + w + clr + CARRIER_T + LID_ROOM, pin_len=pin_len,
                         cou_len=LID_ROOM + LID_T + STUB_OVER, z_sun=stack - sun_off,
                         z_carrier=stack + w + clr - pin_len,
                         r_out=r_ring + 1.25 * m + RIM, r_bolt=r_ring + 1.25 * m + RIM + BOLT_SET,
                         r_carrier=r_carrier, sun_phase=sun_phase, spins=spins,
                         planets=[(a * math.cos(th), a * math.sin(th)) for th in angles]))
    for i, st in enumerate(made):
        st["r_flange"] = st["r_out"] + FLANGE_W
        st["lip"] = min(LID_LIP, max(1.0, st["ring_t"] - FLANGE_T - clr - 1.0))
        st["z0"] = sum(o["ring_t"] for o in made[:i])
        st["z_top"] = st["z0"] + st["ring_t"] + LID_T + STUB_OVER
        st["sun2_z"] = (made[i]["ring_t"] + made[i + 1]["stack"] - made[i]["z_carrier"]
                        if i + 1 < len(made) else None)
    height = made[-1]["z_top"]
    return dict(stages=made, ratio=math.prod(st["ratio"] for st in made), height=height,
                od=2.0 * max(st["r_flange"] for st in made), count=n_pl, stages_n=len(made))


def ring_part(st) -> mf.Manifold:
    """The ring gear with the band and the flange of its housing, standing on the bed.

    The toothed bore is `ring_gear` of the stage's ring: the wall of the band is the `RIM`
    millimetres the ring keeps round the bottom of its spaces. The band is taller than the gears
    it holds: `stack` millimetres under them, so that the shaft of the sun and the tips of the
    pins of the carrier come through the open middle of the flange, the gears themselves, and
    above them the room the disc of the carrier turns in and the seat the lid rests on. The
    flange is a plate at the foot of the band, `BOLT_SET` millimetres further out, with `SCREWS`
    holes of `SCREW_HOLE` mm on the circle `r_bolt`: the same holes the lid has, so four screws
    outside the band hold lid and housing together and the gearbox to a frame. The middle of the
    flange is open, so the input shaft and the tips of the pins pass through there.
    """
    man = _prism(ring_gear(st["ring"], st["module"], ANGLE, st["backlash"], RIM),
                 0.0, st["ring_t"])
    man = man + (_cyl(st["r_flange"], 0.0, FLANGE_T)
                 - _cyl(st["r_out"] - 0.05, 0.0, FLANGE_T + MARGIN))
    for at in _bolts(st["r_bolt"]):
        man = man - _shift(_cyl(0.5 * SCREW_HOLE, -MARGIN, FLANGE_T + MARGIN), at)
    return man


def sun_part(st) -> mf.Manifold:
    """The sun gear with the bore of its input, and the plate of a NEMA 17 motor under it.

    The wheel is the spur gear of the stage's sun, `width` millimetres thick. The bore is the
    shaft diameter plus `clearance` on the radius, and with a shaft that has a flat - which a
    NEMA 17 motor always has - the flat of `FLAT_D` mm is cut into the bore as well. A gearbox
    that hangs on a NEMA 17 motor carries the motor's own face: a plate of `MOTOR_PLATE` mm
    square with four holes of `MOTOR_HOLE` mm on the `MOTOR_BOLTS` mm circle and a hole of
    `MOTOR_BOSS` mm over the boss the motor is centred by, and the sun stands on that plate
    above the shaft that comes through the middle.
    """
    gear = _prism(gears.spur_gear(st["sun"], st["module"], ANGLE, 0.0, st["backlash"]),
                  0.0, st["width"])
    if st["input"] == INPUT_MOTOR:
        half = 0.5 * MOTOR_PLATE
        man = _box(-half, half, -half, half, 0.0, MOTOR_T)
        for at in _bolts(0.5 * MOTOR_BOLTS):
            man = man - _shift(_cyl(0.5 * MOTOR_HOLE, -MARGIN, MOTOR_T + MARGIN), at)
        man = man - _cyl(0.5 * MOTOR_BOSS, -MARGIN, MOTOR_T + MARGIN)
        man = man + gear.translate((0.0, 0.0, MOTOR_T))
    else:
        man = gear
    return man - _shaft(st["r_bore"], st["flat"], -MARGIN,
                        MOTOR_T + st["width"] + MARGIN)


def planet_part(st) -> mf.Manifold:
    """One planet: the wheel of the stage with the bore the pin it turns on goes through.

    The bore is `PIN_D` plus `clearance` on the radius, which is the room a printed hole around
    a pin of that diameter needs; the pin itself is part of the carrier.
    """
    gear = _prism(gears.spur_gear(st["planet"], st["module"], ANGLE, 0.0, st["backlash"]),
                  0.0, st["width"])
    return gear - _cyl(0.5 * PIN_D + st["clearance"], -MARGIN, st["width"] + MARGIN)


def carrier_part(st, next_stage=None) -> mf.Manifold:
    """The carrier: the pins the planets turn on, the disc that holds them and the output.

    The carrier is printed as it stands in the gearbox: three pins of `PIN_D` millimetres stand
    on the bed, one under every planet, tall enough to go through the planet and to reach down
    into the room under the gears, and the disc of `CARRIER_T` millimetres lies above them, as
    large as the tip circle of the ring allows minus `clearance`, so that it turns inside the
    ring without touching it. Nothing overhangs: the pins carry the disc and the disc carries
    what stands on it, which is the output - a stub of `STUB_D` millimetres that stands
    `STUB_OVER` past the lid, bored to `DSHAFT_D` with a flat of `FLAT_D` where `d_bore` is
    asked for - or, of a stage that is not the last, the sun of the next stage on a boss of its
    own root diameter, at the height the planets of that stage stand at, which is what makes the
    two stages one gearbox. The sun of the next stage is turned to the angle its own planets
    stand at, so that wheel meshes with them the moment the two stages are put on one axis. The
    three pins are a small footprint: give the carrier a brim.
    """
    top = st["pin_len"] + CARRIER_T
    man = _cyl(st["r_carrier"], st["pin_len"], top)
    for at in st["planets"]:
        man = man + _shift(_cyl(0.5 * PIN_D, 0.0, st["pin_len"]), at)
    if next_stage is not None:
        z_sun = st["sun2_z"]
        man = man + _cyl(0.5 * next_stage["sun"] * next_stage["module"] - 1.25 *
                         next_stage["module"], top, z_sun)
        sun2 = _prism(gears.spur_gear(next_stage["sun"], next_stage["module"], ANGLE,
                                      0.0, next_stage["backlash"]),
                      z_sun, z_sun + next_stage["width"])
        man = man + sun2.transform(_turn(next_stage["sun_phase"]))
    else:
        man = man + _cyl(0.5 * STUB_D, top, top + st["cou_len"])
    if next_stage is None and st["output"] == OUTPUT_D_BORE:
        man = man - _shaft(0.5 * DSHAFT_D + st["clearance"], FLAT_D, -MARGIN,
                           top + st["cou_len"] + MARGIN)
    return man


def lid_part(st) -> mf.Manifold:
    """The lid that closes the housing, standing on the face it prints on.

    A plate of `LID_T` millimetres with the same `SCREWS` holes as the flange of the housing, a
    hole in the middle wide enough for the stub of the carrier to turn through it, and a lip of
    `LIP_WALL` millimetres that stands beside the band of the housing and finds its place. The
    lip points up while the lid prints, so the plate lies flat on the bed and nothing has to be
    built under it; in the gearbox the lid is turned over and the lip points down, round the
    outside of the band.
    """
    man = _cyl(st["r_flange"], 0.0, LID_T)
    man = man + _tube(st["r_out"] + st["clearance"] + LIP_WALL,
                      st["r_out"] + st["clearance"], LID_T, LID_T + st["lip"])
    for at in _bolts(st["r_bolt"]):
        man = man - _shift(_cyl(0.5 * SCREW_HOLE, -MARGIN, LID_T + MARGIN), at)
    return man - _cyl(0.5 * STUB_D + st["clearance"], -MARGIN, LID_T + MARGIN)


def _lift(z) -> np.ndarray:
    """The transform that only moves a part `z` millimetres up the axis of the gearbox."""
    return affine(np.eye(3), (0.0, 0.0, float(z)))


def _turn(angle) -> np.ndarray:
    """The transform that turns a part `angle` radians round the axis it stands on."""
    return affine(rotation_matrix((0.0, 0.0, 1.0), float(angle)), (0.0, 0.0, 0.0))


def _stand(angle, x, y, z) -> np.ndarray:
    """The transform that turns a part `angle` radians round its own axis and stands it on
    `x, y, z`."""
    return affine(rotation_matrix((0.0, 0.0, 1.0), float(angle)),
                  (float(x), float(y), float(z)))


def _flip(z) -> np.ndarray:
    """The transform that turns a part over about the plane `z`, leaving its axis where it is.

    The half turn about x puts the face a part printed on the bed back against the gearbox, so
    the lid prints with its lip up and stands with that lip down, round the outside of the band.
    """
    return affine(np.diag([1.0, -1.0, -1.0]), (0.0, 0.0, float(z)))


def place(man, mat) -> mf.Manifold:
    """A part moved by one of the transforms of `assembly`."""
    return man.transform(np.asarray(mat, dtype=float))


def _parts(g) -> list:
    """The printed parts of the gearbox and the transform that gives each its place.

    `(name, manifold, transform)` triples in the order the window lays the parts out side by
    side: the manifold is as it prints, standing on `z = 0` on the face it prints on, and the
    transform is the one that puts it in the gearbox of `assembly`. A gearbox of two stages has
    a ring, a set of planets and a carrier per stage and one lid; its first carrier carries the
    sun of the second, so that wheel is part of the carrier and not a part of its own.
    """
    two = g["stages_n"] > 1
    out = []
    for i, st in enumerate(g["stages"]):
        nxt = g["stages"][i + 1] if i + 1 < g["stages_n"] else None
        out.append((tr("Planetary gearbox - ring gear") if not two else
                    tr("Planetary gearbox - ring gear of stage {stage}").format(stage=i + 1),
                    ring_part(st), _lift(st["z0"])))
        if i == 0:
            out.append((tr("Planetary gearbox - sun gear"), sun_part(st),
                        _stand(st["sun_phase"], 0.0, 0.0, st["z0"] + st["z_sun"])))
        for k, (x, y) in enumerate(st["planets"]):
            out.append((tr("Planetary gearbox - planet {n}").format(n=i * g["count"] + k + 1),
                        planet_part(st), _stand(st["spins"][k], x, y, st["z0"] + st["stack"])))
        out.append((tr("Planetary gearbox - carrier with the sun of the second stage")
                    if nxt is not None else tr("Planetary gearbox - carrier"),
                    carrier_part(st, nxt), _lift(st["z0"] + st["z_carrier"])))
    last = g["stages"][-1]
    out.append((tr("Planetary gearbox - lid"), lid_part(last),
                _flip(last["z0"] + last["ring_t"] + LID_T)))
    return out


def gearbox_parts(ratio=RATIO_DEFAULT, module=MODULE_DEFAULT, planets=3, stages=1,
                  width=WIDTH_DEFAULT, input=INPUT_ROUND, shaft=SHAFT_DEFAULT,
                  output=OUTPUT_STUB, backlash=DEFAULT_BACKLASH, clearance=DEFAULT_CLEARANCE,
                  sun_min=SUN_MIN_DEFAULT, ring_max=RING_MAX_DEFAULT) -> list:
    """The parts of the gearbox as `(name, manifold)` pairs, each standing on `z = 0`.

    The ring with its housing, the sun with its input, one planet for every place on the
    carrier, the carrier itself and the lid, in the order in which the window lays them out
    side by side: the ring on its flange, the sun on its face or on its motor plate, the planets
    on a face, the carrier on the tips of its pins and the lid on its plate with the lip up.
    """
    g = _geom(ratio, module, planets, stages, width, input, shaft, output, backlash, clearance,
              sun_min, ring_max)
    return [(name, man) for name, man, _mat in _parts(g)]


def gearbox(ratio=RATIO_DEFAULT, module=MODULE_DEFAULT, planets=3, stages=1,
            width=WIDTH_DEFAULT, input=INPUT_ROUND, shaft=SHAFT_DEFAULT, output=OUTPUT_STUB,
            backlash=DEFAULT_BACKLASH, clearance=DEFAULT_CLEARANCE,
            sun_min=SUN_MIN_DEFAULT, ring_max=RING_MAX_DEFAULT) -> list:
    """The parts of the gearbox as `(name, manifold)` pairs, side by side on the bed.

    The parts of `gearbox_parts` are moved apart in `x` with `BED_GAP` millimetres between them
    and centred in `y`, each standing on `z = 0` on the face it prints on: the ring on its
    flange, the sun on its face or its motor plate, the planets on a face, the carrier on the
    tips of its pins and the lid on its plate with the lip up.
    """
    parts = gearbox_parts(ratio, module, planets, stages, width, input, shaft, output, backlash,
                          clearance, sun_min, ring_max)
    boxes = [np.asarray(m.bounding_box(), dtype=float) for _n, m in parts]
    wide = [b[3] - b[0] for b in boxes]
    x = -0.5 * (sum(wide) + BED_GAP * (len(parts) - 1))
    out = []
    for (name, m), b, w in zip(parts, boxes, wide):
        out.append((name, m.translate((x - b[0], -0.5 * (b[1] + b[4]), -b[2]))))
        x += w + BED_GAP
    return out


def on_bed(parts, bed, gap=BED_GAP) -> list:
    """The printed parts in as many rows as the bed needs, as `(name, manifold)` pairs.

    The parts are put in rows of at most the width of the bed, `gap` millimetres between them in
    both directions, and the block of rows is centred on the bed; every part stands on `z = 0` on
    the face it prints on and is centred sideways in the row it is in. A gearbox of two stages is
    a dozen parts, which is more than one row of a printer holds, so the row turns the corner
    here instead of running off the bed. A part wider than the bed and a block deeper than the bed
    are refused: what does not fit is said, not printed over the edge.
    """
    wide_room = float(bed[0]) - 2.0 * gap
    deep_room = float(bed[1]) - 2.0 * gap
    rows, row = [], []
    for name, m in parts:
        b = np.asarray(m.bounding_box(), dtype=float)
        wide = float(b[3] - b[0])
        if wide > wide_room:
            raise ValueError(tr("{part} of {wide} mm is too wide for a bed of {bed} mm.").format(
                part=name, wide=f"{wide:.0f}", bed=f"{float(bed[0]):.0f}"))
        if row and sum(w for _n, _m, _b, w in row) + gap * len(row) + wide > wide_room:
            rows.append(row)
            row = []
        row.append((name, m, b, wide))
    if row:
        rows.append(row)
    bands = [max(float(b[4] - b[1]) for _n, _m, b, _w in r) for r in rows]
    deep = sum(bands) + gap * (len(rows) - 1)
    if deep > deep_room:
        raise ValueError(tr("the {parts} parts of the gearbox need {need} mm of bed, and this bed "
                            "is {bed} mm deep.").format(parts=len(parts), need=f"{deep:.0f}",
                                                        bed=f"{float(bed[1]):.0f}"))
    out, y = [], 0.5 * float(bed[1]) - 0.5 * deep
    for r, band in zip(rows, bands):
        x = 0.5 * float(bed[0]) - 0.5 * (sum(w for _n, _m, _b, w in r) + gap * (len(r) - 1))
        for name, m, b, wide in r:
            out.append((name, m.translate((x - b[0], y + 0.5 * band - 0.5 * (b[1] + b[4]),
                                           -b[2]))))
            x += wide + gap
        y += band + gap
    return out


def assembly(ratio=RATIO_DEFAULT, module=MODULE_DEFAULT, planets=3, stages=1,
             width=WIDTH_DEFAULT, input=INPUT_ROUND, shaft=SHAFT_DEFAULT,
             output=OUTPUT_STUB, backlash=DEFAULT_BACKLASH, clearance=DEFAULT_CLEARANCE,
             sun_min=SUN_MIN_DEFAULT, ring_max=RING_MAX_DEFAULT) -> dict:
    """Where every part of the gearbox stands when it is put together.

    The answer carries the parts as they are printed under `parts` and as they stand in one frame
    under `placed`, with the transform of each under its name in `transforms`. The foot of the
    first ring is where it prints, on `z = 0`; the rings of the stages after it stand with their
    flange on the top face of the ring before them, so the gearbox grows upward stage by stage.
    The sun stands with its face `clearance` above the foot - a motor plate fills that room - the
    planets and the disc of the carrier at `stack` plus the width of the gears, the lid with its
    plate on the top face of the last ring and its lip down the outside of the band, and the stub
    of the carrier through the middle of the lid, `STUB_OVER` millimetres past its top face,
    which is `z_top`. `z_gears` is where the gears of every stage mesh and `z_carriers` where the
    disc of every carrier turns, both on the axis of the gearbox.
    """
    g = _geom(ratio, module, planets, stages, width, input, shaft, output, backlash, clearance,
              sun_min, ring_max)
    made = _parts(g)
    last = g["stages"][-1]
    return dict(ratio=g["ratio"], od=g["od"], height=g["height"], count=g["count"],
                stages_n=g["stages_n"],
                parts=[(name, man) for name, man, _mat in made],
                transforms={name: mat for name, _man, mat in made},
                placed=[(name, place(man, mat)) for name, man, mat in made],
                z_gears=[st["z0"] + st["stack"] for st in g["stages"]],
                z_carriers=[st["z0"] + st["z_carrier"] + st["pin_len"] for st in g["stages"]],
                z_lid=last["z0"] + last["ring_t"], z_top=g["height"])


def summary(ratio=RATIO_DEFAULT, module=MODULE_DEFAULT, planets=3, stages=1,
            width=WIDTH_DEFAULT, input=INPUT_ROUND, shaft=SHAFT_DEFAULT, output=OUTPUT_STUB,
            backlash=DEFAULT_BACKLASH, clearance=DEFAULT_CLEARANCE,
            sun_min=SUN_MIN_DEFAULT, ring_max=RING_MAX_DEFAULT) -> dict:
    """What the gearbox comes to, as the dialog shows it while the numbers are turned.

    `ratio` is the ratio that comes out of whole teeth, `line` is the sentence under the fields
    - one per stage, joined - and `rows` are `(label, value)` pairs of the same numbers: the
    teeth of every stage, its own ratio, the distance between the axes of the sun and a planet,
    the diameter over the housing, the height of the stack with the lid on and the footprint of
    the parts as they stand on the bed.
    """
    g = _geom(ratio, module, planets, stages, width, input, shaft, output, backlash, clearance,
              sun_min, ring_max)
    lines, rows = [], []
    for st in g["stages"]:
        lines.append(tr("Sun {sun}, planets {planets}, ring {ring}: 1 : {ratio}").format(
            sun=st["sun"], planets=st["planet"], ring=st["ring"], ratio=f"{st['ratio']:.3f}"))
    for st in g["stages"]:
        if g["stages_n"] > 1:
            rows.append((tr("Stage {stage}").format(stage=st["stage"]),
                         tr("sun {sun}, planet {planet}, ring {ring}").format(
                             sun=st["sun"], planet=st["planet"], ring=st["ring"])))
        else:
            rows.append((tr("Teeth"),
                         tr("sun {sun}, planet {planet}, ring {ring}").format(
                             sun=st["sun"], planet=st["planet"], ring=st["ring"])))
        rows.append((tr("Centre distance"), f"{st['center']:.2f} mm"))
    rows.append((tr("Ratio"), f"1 : {g['ratio']:.3f}"))
    rows.append((tr("Diameter over the housing"), f"{g['od']:.2f} mm"))
    rows.append((tr("Height"), f"{g['height']:.2f} mm"))
    return dict(ratio=g["ratio"], line=" · ".join(lines), rows=rows, stages=g["stages"],
                od=g["od"], height=g["height"], center=g["stages"][0]["center"])
