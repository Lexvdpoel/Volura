"""Cable glands: the computational core for a gland that leads a cable through a wall.

No Qt in this file. It gives the four parts of a cable gland as closed volumes that each stand on
`z = 0`, so they can be tested on their own and laid out side by side on the bed, and it says where
those parts stand when the gland is screwed together, so the assembly can be measured too.

A **cable gland** passes a cable through the wall of an enclosure and clamps it there: the cable
cannot be pulled out or twisted round and the hole in the wall is sealed. A metric gland is a body
with two external threads. The **wall thread** goes through the hole in the wall and a **lock nut**
on the far side of the wall draws the body against the wall and holds it; the nut carries a raised
ring that rests on the face of the wall round the rim of that hole, so the nut cannot wander off the
thread before the gland is in the wall. The cable goes in at the other end of the body, through the
**clamping fingers**: a tube whose wall is cut
into six to eight fingers by slots, so it can close round the cable. A **dome cap** screws on over
those fingers and the cone inside it presses on the tapered outside of the fingers and closes them.
Between the fingers and the cable sits the **seal**, a loose sleeve printed in TPU: the fingers
squeeze that sleeve and the sleeve grips the cable and seals the hole round it.

**Sizes.** A gland is named after its thread and every size here has a pitch of 1.5 mm: M12, M16,
M20, M25 and M32. Each size takes a range of cable diameters, the table a supplier prints beside
the thread: M12 for 3 to 6.5 mm, M16 for 4 to 8, M20 for 6 to 12, M25 for 10 to 16 and M32 for 15
to 22. The dialog asks for the cable and for the wall and picks the smallest size that takes that
cable, and the user may name a size of its own instead. The hole in the wall is the thread's major
diameter plus `DRILL_OVER` millimetres: a printed hole comes out a little small and the gland has
to turn into it.

**The parts.** The body stands on its hexagon, whose flats are `FLANGE_FLATS` times the thread
across, and on the same axis above it stand the wall thread - long enough for the wall, the ring and
the height of the nut, with a millimetre of thread past that - the cap thread of `CAP_LEN`
millimetres, and beyond it the fingers, `FINGER_FACTOR` times the thread long. Both threads are zones
of one continuous thread, so the cap runs in over the top of the wall thread. The finger tube leans in
by `TAPER` degrees over its whole length and is `FINGER_TIP` millimetres thick where it ends; below it
a `seat` cone carries its wider foot down into the root of the thread. That foot leans by `ROOT_SLOPE`
degrees, and by as much more as the rise inside the cap leans where that rise is steeper, so the foot
always stands clear of the cap and never past `SEAT_MAX`, which is what prints bare. The bore is
`SEAL_OVER` millimetres over the largest cable of the size's range when a seal is used — over the
cable itself when that is the bigger of the two — and
`NO_SEAL_BORE` over the cable when it is not; with a seal the cap presses the sleeve by `squeeze`
millimetres on the radius and without one it closes the fingers to `GRIP` millimetres *under* the
cable, so they hold it. The seal is a sleeve of that bore whose inside
is `SEAL_SHRINK` millimetres smaller than the cable. The mouth of the cap slips over the fingers:
inside, a cylinder stands on the thread of the body, a cone leans down over the first `CATCH` part of
the fingers and from there the cone runs parallel to them, `close` millimetres under their outside,
past the tips and on to the hole in the top, which is `HOLE_OVER` millimetres over the cable; the cone
never leans further in than the cable itself, so a cable always comes through the gland; where that
leaves room the clamp closes as tight as it was asked to, and where it does not the cone closes onto
the cable and no further. Outside, `CAP_FLUTES` flats are cut into the skirt
to turn the cap by hand.
`closure` says how far that parallel
cone runs past the tips; where it reaches, the fingers are `close` millimetres further in on the radius
than they come off the printer, and the cone still stands clear of their foot, which is far too stiff to
bend.

**Printability.** Each part stands on a flat face of its own and no face looks down by more than
45 degrees but the bed and the threads with their entry chamfers: the flanks of an ISO thread lean by
60 degrees, which is what every slicer prints with support off the threads. The body stands on its
hexagon with both threads pointing up, so its only downward faces are the bed and the thread flanks;
the taper of the fingers leans the other way, so it faces up as it goes up, and the seat cone under it
leans by `ROOT_SLOPE` degrees or a little more, never past `SEAT_MAX`. The cap
stands on its dome with its mouth in the air, so its inside is a funnel that opens upwards and nothing
bridges over the fingers, and its flats only take material off above the mouth. The seal is a straight
tube and the nut a hexagon with a ring on the face that is printed
last, and both stand on an end face of their own.

**The assembled gland.** `assembly` gives the transform of every part in one frame: the body does
not move, the cap is turned over and screwed on until the clamp is closed, the seal stands in the
fingers and the nut is on the wall thread with the wall of `wall` millimetres clamped between the nut
and the hexagon and the ring of the nut resting on the face of the wall. The cap is closed, not merely
screwed in: against the fingers as they come off the printer the parallel part of its cone overlaps
their tapered outside by `close` millimetres on the radius, which is what presses them in, and the cone
leans away again over the foot of the fingers, which is far too stiff to bend. Its skirt then still
stands `THREAD_OVER` above the
nut, so it is the clamp and not the nut that stops the cap. Both cap and nut are placed with their
threads in phase with the thread of the body, so the parts can be put together and measured: what the
body and the cap have in common over the thread zone, or the body and the nut have in common, is then
the thread clearance alone, and the clamp in the closed position is `bore - 2 x close` across.
"""
from __future__ import annotations

import math

import manifold3d as mf
import numpy as np

from . import threads
from .geom import affine, circle_points, rotation_matrix
from .i18n import tr

#: the sizes a gland is made in, each with the cable diameters it takes, in millimetres
SIZES = (("M12", (3.0, 6.5)), ("M16", (4.0, 8.0)), ("M20", (6.0, 12.0)),
         ("M25", (10.0, 16.0)), ("M32", (15.0, 22.0)))
#: the thread pitch of every size, in millimetres
PITCH = 1.5
#: the length of the cap thread per size: a bigger gland needs a longer bearing
CAP_LEN = {"M12": 8.0, "M16": 9.0, "M20": 10.0, "M25": 11.0, "M32": 12.0}
#: the mm of cable that is asked for at the least and at the most
CABLE_MIN, CABLE_MAX = 2.0, 25.0
#: the mm of wall a gland clamps between, and the thickness of a distribution box
WALL_MIN, WALL_MAX, WALL_DEFAULT = 1.0, 10.0, 3.0
#: mm by which the hole in the wall is bigger than the thread, so the gland turns into it
DRILL_OVER = 0.3
#: the flats of the hexagon of the body, times the thread, and mm how high that hexagon is
FLANGE_FLATS, FLANGE_H = 1.5, 4.0
#: mm of thread that stands past the lock nut
THREAD_OVER = 1.0
#: the height and the across-flats of the lock nut per size, the slim counter nuts of ISO 4034
NUT_H = {"M12": 6.5, "M16": 8.0, "M20": 10.0, "M25": 12.0, "M32": 14.0}
NUT_AF = {"M12": 18.0, "M16": 24.0, "M20": 30.0, "M25": 36.0, "M32": 46.0}
#: mm how deep the ring of the nut stands proud, how far it clears the thread and the flats, and
#: how much it is bevelled where it rests on the wall
RING_H, RING_CLR, RING_ROOM, RING_CH = 2.0, 0.35, 0.6, 0.6
#: mm the least a ring on the nut may be wide, or it is left off
RING_MIN = 0.8
#: the length of the clamping fingers, times the thread
FINGER_FACTOR = 0.65
#: mm of wall the finger tube has where it ends
FINGER_TIP = 0.5
#: the width of the slot that cuts the tube into fingers, and the mm of finger a slot needs
SLOT_W, FINGER_ROOM = 1.5, 4.0
#: the fewest and the most fingers the tube is cut into
FINGERS_MIN, FINGERS_MAX = 6, 8
#: the taper of the fingers, in degrees from the axis
TAPER = 15.0
#: mm of room between the fingers and the cone of the cap, on the radius
CLAMP_CLR = 0.2
#: the part of the finger length over which the cone of the cap leans down to the fingers; above it
#: that cone runs parallel to the fingers, close millimetres under their outside
CATCH = 0.35
#: mm by which the seal is smaller than the cable it goes round
SEAL_SHRINK = 0.5
#: mm the bore of the fingers is bigger than the largest cable of the range
SEAL_OVER = 1.0
#: mm the bore of the fingers is bigger than the cable without a seal, and mm on the diameter that
#: the closed clamp presses under the cable, so that the fingers hold it
NO_SEAL_BORE, GRIP = 0.3, 0.5
#: mm on the radius the fingers close, which brings them GRIP under the cable
NO_SEAL_CLOSE = 0.5 * (NO_SEAL_BORE + GRIP)
#: mm on the radius by which the cap squeezes the seal, and the range of that answer
SQUEEZE_MIN, SQUEEZE_MAX, SQUEEZE_DEFAULT = 0.2, 1.5, 0.5
#: mm the hole in the top of the cap is bigger than the cable
HOLE_OVER = 1.0
#: mm of wall the cap keeps between its inside and the world, and the flats it is cut into and how
#: deep those flats are, so the cap can be turned by hand
CAP_WALL, CAP_FLUTES, CAP_FLUTE = 1.8, 6, 0.9
#: mm of wall the body keeps under the root of its thread
TUBE_W = 0.8
#: mm the wall of the seal may not be thinner than, however small the cable is
SEAL_MIN = 0.5
#: mm below the end of the fingers that the slots stop, so a ring keeps them to the body
SLOT_STOP = 0.8
#: mm the inside of the cap stands over the root of the thread, so the thread has something to bite
THREAD_ROOT = 0.1
#: the least slope of the inside of the cap between the thread and the fingers, in degrees from the
#: axis; a cap that must also keep three turns of thread rises steeper than this
ROOT_SLOPE = 30.0
#: degrees from the axis that the seat cone may lean to at most; flatter needs support
SEAT_MAX = 45.0
#: mm of thread clearance between the gland and its cap or nut, on the radius
THREAD_CLR = threads.DEFAULT_CLEARANCE
#: the straight pieces a hole or a cone is made of, and a thread
SEGMENTS, THREAD_SEG = 96, 64
#: mm past a face that a cut reaches, so that a cut leaves no skin behind
MARGIN = 1.0
#: mm between the parts of a gland as they stand side by side on the bed
BED_GAP = 8.0

#: the smallest and the largest cable each size takes
RANGE_LO = {name: lo for name, (lo, _hi) in SIZES}
RANGE_HI = {name: hi for name, (_lo, hi) in SIZES}


def _number(value, lo, hi, what) -> float:
    """A size that is asked for, taken to what a gland is made in; no number at all is refused."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        v = math.nan
    if not math.isfinite(v):
        raise ValueError(tr("the {what} of a cable gland must be a number").format(what=what))
    return max(lo, min(hi, v))


def _whole(value, lo, hi, what) -> int:
    """A count that is asked for, as a whole number in the range a gland is made in."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(tr("the {what} of a cable gland must be a whole number")
                         .format(what=what)) from None
    if not math.isfinite(v):
        raise ValueError(tr("the {what} of a cable gland must be a whole number")
                         .format(what=what))
    return int(max(lo, min(hi, round(v))))


def pick(cable) -> str:
    """The name of the smallest size that takes a cable of `cable` millimetres."""
    c = _number(cable, CABLE_MIN, CABLE_MAX, "cable diameter")
    for name, (_lo, hi) in SIZES:
        if c <= hi:
            return name
    return SIZES[-1][0]


def size_of(name) -> str:
    """The size that is asked for; an unknown name is refused. A bare number is the thread."""
    key = str(name).strip().upper()
    if key.isdigit():
        key = "M" + key
    if key not in RANGE_LO:
        raise ValueError(tr("unknown cable gland size {size}").format(size=name))
    return key


def drill_diameter(major) -> float:
    """The hole in the wall that a gland with a thread of `major` millimetres needs."""
    return float(major) + DRILL_OVER


def drill_text(diameter) -> str:
    """What the dialog says about the hole to make in the wall."""
    return tr("Drill a hole of {d} mm in the wall").format(d=f"{drill_diameter(diameter):g}")


def _geom(cable, wall, size, seal, squeeze, fingers) -> dict:
    """Every number of one gland, taken to what is made and made to fit inside each other."""
    c = _number(cable, CABLE_MIN, CABLE_MAX, "cable diameter")
    w = _number(wall, WALL_MIN, WALL_MAX, "wall thickness")
    name = pick(c) if size is None or str(size).strip() == "" else size_of(size)
    major = float(name[1:])
    r_major = 0.5 * major
    r_minor = 0.5 * (major - 1.0825 * PITCH)
    lo, hi = RANGE_LO[name], RANGE_HI[name]
    with_seal = bool(seal)
    close = _number(squeeze, SQUEEZE_MIN, SQUEEZE_MAX, "squeeze") if with_seal else NO_SEAL_CLOSE
    taper = math.tan(math.radians(TAPER))
    # the bore through the fingers: the seal stands in it, or the cable is squeezed directly
    r_bore = 0.5 * (max(hi, c) + SEAL_OVER) if with_seal else 0.5 * (c + NO_SEAL_BORE)
    if r_bore > r_minor - TUBE_W:
        raise ValueError(tr("a {size} gland cannot take a cable of {cable} mm: the thread would "
                            "have no wall left and a bigger size is needed")
                         .format(size=name, cable=f"{c:g}"))
    # the fingers: the taper runs its whole length and ends in a wall of FINGER_TIP millimetres
    length = FINGER_FACTOR * major
    r_tip = r_bore + close + FINGER_TIP
    r_base = r_tip + taper * length
    # the cone of the cap leans steeply over the first CATCH part of the fingers and runs parallel to
    # them above that, close millimetres under their outside; screwed fully on it therefore stands
    # clear of the foot of the fingers and presses the whole upper part of them in by close
    catch = taper + (CLAMP_CLR + close) / (CATCH * length)
    r_par = r_base - close - CATCH * taper * length
    n_f = _whole(fingers, FINGERS_MIN, FINGERS_MAX, "number of fingers")
    n_f = min(n_f, max(FINGERS_MIN, int(2.0 * math.pi * r_bore / FINGER_ROOM)))
    nut_h, nut_af = NUT_H[name], NUT_AF[name]
    cap_len = CAP_LEN[name]
    # the cap: the thread stands under the fingers, the rise of ROOT_SLOPE degrees runs up to the
    # cone and the cone closes them; that rise is never longer than what leaves three full turns of
    # the cap thread in bite
    r_cyl = r_base + CLAMP_CLR
    r_thr = r_minor + THREAD_ROOT
    r_close = r_bore - close
    r_exit = max(0.5, min(0.5 * (c + HOLE_OVER), r_cyl - CAP_WALL))
    # the clamp closes to r_close on the radius, but nothing closes tighter than the cable itself:
    # past that the cone of the cap would stand in the cable instead of beside it, and a cable that
    # comes no further than the top of the gland is of no use to anybody
    r_nose = max(r_close, 0.5 * c)
    rise = math.tan(math.radians(ROOT_SLOPE))
    trans = min(max(cap_len - 3.0 * PITCH, 1.0), max(1.0, (r_cyl - r_thr) / rise))
    closure = max(0.0, (r_tip - close - r_nose) / taper)     # the run of the cone past the tips
    dome_h = max(2.0, (r_nose - r_exit) / taper)
    run_par = max(0.0, (r_par - r_nose) / taper)
    run_catch = (r_cyl - r_par) / catch
    cap_h = cap_len + run_par + run_catch + dome_h
    r_out = max(r_cyl, r_thr) + CAP_WALL
    # the foot of the fingers leans down into the root of the thread and stands in the band the cap
    # rises over; it leans at least as steeply as that rise, so it always clears it, and never past
    # SEAT_MAX, which is what prints without support
    foot = max(0.0, r_base - r_minor + 0.05)
    seat = min(math.tan(math.radians(SEAT_MAX)), max(rise, (r_cyl - r_thr) / trans))
    collar = foot / seat
    # the ring of the nut rests on the face of the wall round the hole: outside the thread, inside
    # the flats, and left off altogether when the nut leaves no room for it
    ring_ri, ring_ro = r_major + RING_CLR, 0.5 * nut_af - RING_ROOM
    ring = RING_H if ring_ro - ring_ri >= RING_MIN else 0.0
    # the wall thread reaches through the wall, past the ring and the nut and a millimetre further
    wall_len = w + ring + nut_h + THREAD_OVER
    return {"cable": c, "wall": w, "size": name, "major": major, "pitch": PITCH,
            "r_major": r_major, "r_minor": r_minor, "range_lo": lo, "range_hi": hi,
            "seal": with_seal, "squeeze": close, "fingers": n_f,
            "r_bore": r_bore, "bore": 2.0 * r_bore, "r_tip": r_tip, "r_base": r_base,
            "finger_len": length, "closure": closure, "taper": taper, "close": close,
            "grip": GRIP if not with_seal else 0.0, "catch": catch, "r_par": r_par,
            "flange_h": FLANGE_H, "hex_af": FLANGE_FLATS * major, "cap_len": cap_len,
            "r_cyl": r_cyl, "r_thr": r_thr, "r_close": r_close, "r_nose": r_nose,
            "r_exit": r_exit,
            "r_out": r_out, "trans": trans, "run_par": run_par, "run_catch": run_catch,
            "dome_h": dome_h, "cap_h": cap_h, "seat": seat,
            "collar": collar,
            "nut_h": nut_h, "nut_af": nut_af, "ring_h": ring, "ring_ri": ring_ri,
            "ring_ro": ring_ro, "wall_len": wall_len,
            "drill": drill_diameter(major)}


def sizes(cable=6.0, wall=WALL_DEFAULT, size=None, seal=True, squeeze=SQUEEZE_DEFAULT,
          fingers=FINGERS_MAX) -> dict:
    """The numbers a gland is made of, so a dialog or a test can look at them.

    `cable` is the diameter of the cable, `wall` the thickness of the wall it goes through, `size`
    the size of the gland or `None` for the smallest one that takes the cable, `seal` whether a TPU
    seal is made, `squeeze` how far the cap squeezes that seal on the radius and `fingers` how many
    fingers the tube is cut into. A cable, a wall or a squeeze that is not a number is refused, and
    so is a size that does not exist or is too small for the cable; the rest is clamped to what is
    made. `close` is how far the cap presses on the radius, `squeeze` with a seal and
    `NO_SEAL_CLOSE` without one; `drill` is the hole to make in the wall, `bore` the bore of the
    fingers as they are printed, `closure` how far the parallel cone of the cap runs past the tips,
    `catch` how steeply the cone leans down to the fingers, `wall_len` the length of the wall thread
    and `height` the height of the body.
    """
    g = _geom(cable, wall, size, seal, squeeze, fingers)
    g["height"] = g["flange_h"] + g["wall_len"] + g["cap_len"] + g["finger_len"]
    return dict(g)


def _cyl(r0, r1, z0, z1) -> mf.Manifold:
    """A cone on the axis, `r0` at the bottom and `r1` at the top, from `z0` to `z1`."""
    return mf.Manifold.cylinder(max(z1 - z0, 1e-6), max(r0, 1e-6), max(r1, 1e-6),
                                SEGMENTS).translate((0.0, 0.0, z0))


def _prism(across, z0, z1) -> mf.Manifold:
    """A hexagonal prism with `across` millimetres between two flats, from `z0` to `z1`."""
    pts = circle_points(0.5 * float(across) / math.cos(math.pi / 6.0), 6)
    return mf.Manifold.extrude(mf.CrossSection([np.ascontiguousarray(pts)]),
                               max(z1 - z0, 1e-6)).translate((0.0, 0.0, z0))


def _revolve(points) -> mf.Manifold:
    """The solid a line of (radius, height) points makes as it turns round the axis.

    Consecutive points are joined by a straight cone, so a step in radius stays a flat ring and a
    slope stays a slope. The line is closed along the axis, which makes one piece of it.
    """
    prof = [(0.0, float(points[0][1]))]
    for r, z in list(points) + [(0.0, float(points[-1][1]))]:
        if abs(r - prof[-1][0]) > 1e-9 or abs(z - prof[-1][1]) > 1e-9:
            prof.append((float(r), float(z)))
    return mf.Manifold.revolve(mf.CrossSection([prof]), SEGMENTS)


def _thread(major, z0, z1) -> mf.Manifold:
    """The external thread of the gland, standing on the axis from `z0` to `z1`."""
    return threads.thread_solid(major, PITCH, max(z1 - z0, PITCH),
                                segments=THREAD_SEG).translate((0.0, 0.0, z0))


def _bore(major, z0, z1) -> mf.Manifold:
    """The cutting solid of the internal thread that fits over the thread of the gland."""
    return threads.thread_solid(major, PITCH, max(z1 - z0, PITCH), internal=True,
                                clearance=THREAD_CLR, segments=THREAD_SEG).translate((0.0, 0.0, z0))


def _z_f0(g) -> float:
    """The height at which the fingers stand out of the cap thread of the body."""
    return g["flange_h"] + g["wall_len"] + g["cap_len"]


def body(cable=6.0, wall=WALL_DEFAULT, size=None, seal=True, squeeze=SQUEEZE_DEFAULT,
         fingers=FINGERS_MAX) -> mf.Manifold:
    """The body of a cable gland: a hexagon on the bed, two threads and the clamping fingers.

    It stands on its hexagon, whose flats are `FLANGE_FLATS` times the thread across, and above it
    on the same axis stand the wall thread, the cap thread and the tube that is cut into fingers.
    The wall thread is long enough for the wall, the ring and the height of the nut, with a
    millimetre of thread past the nut, so the nut can be turned up against the wall and the skirt of
    the cap still stands clear of it. The bore through the whole part is the room the seal stands in,
    or, with `seal` off, the cable plus `NO_SEAL_BORE` millimetres: without a seal the cap closes the
    fingers onto the cable itself. The outside of the tube leans in by `TAPER` degrees over its whole
    length and the slots that cut it into fingers stop `SLOT_STOP` millimetres above its base, so the
    fingers keep a ring that holds them in the body.
    Both threads point up, so the only faces that look down are the face on the bed, the flanks of
    the threads and the taper.
    """
    g = _geom(cable, wall, size, seal, squeeze, fingers)
    z0, z1 = g["flange_h"], g["flange_h"] + g["wall_len"]
    z2, z3 = z1 + g["cap_len"], z1 + g["cap_len"] + g["finger_len"]
    man = _prism(g["hex_af"], 0.0, z0)
    man = man + _thread(g["major"], z0, z2)
    man = man + _cyl(g["r_minor"] - 0.05, g["r_base"], z2 - g["collar"], z2)
    man = man + _cyl(g["r_base"], g["r_tip"], z2, z3)
    man = man - _cyl(g["r_bore"], g["r_bore"], -MARGIN, z3 + MARGIN)
    reach, w = g["r_base"] + MARGIN, 0.5 * SLOT_W
    slots = []
    for i in range(g["fingers"]):
        box = mf.Manifold.cube([reach - (g["r_bore"] - 0.5), 2.0 * w,
                                z3 - (z2 + SLOT_STOP) + MARGIN])
        box = box.translate((g["r_bore"] - 0.5, -w, z2 + SLOT_STOP))
        slots.append(box.rotate((0.0, 0.0, 360.0 * (i + 0.5) / g["fingers"])))
    return man - mf.Manifold.batch_boolean(slots, mf.OpType.Add)


def seal_sleeve(cable=6.0, wall=WALL_DEFAULT, size=None, seal=True,
                squeeze=SQUEEZE_DEFAULT, fingers=FINGERS_MAX) -> mf.Manifold:
    """The sleeve that goes between the fingers and the cable: print this one in TPU.

    Its outside is the bore of the fingers and its inside is `SEAL_SHRINK` millimetres smaller than
    the cable, so the fingers squeeze the sleeve onto the cable instead of onto one another. It is
    as long as the fingers and stands on the end that goes in first; its wall is never thinner than
    `SEAL_MIN` millimetres, however thin the cable is, because nothing thinner prints.
    """
    g = _geom(cable, wall, size, seal, squeeze, fingers)
    r_in = min(max(SEAL_MIN, 0.5 * g["cable"] - SEAL_SHRINK), g["r_bore"] - SEAL_MIN)
    man = _cyl(g["r_bore"], g["r_bore"], 0.0, g["finger_len"])
    return man - _cyl(r_in, r_in, -MARGIN, g["finger_len"] + MARGIN)


def cap(cable=6.0, wall=WALL_DEFAULT, size=None, seal=True, squeeze=SQUEEZE_DEFAULT,
        fingers=FINGERS_MAX) -> mf.Manifold:
    """The dome cap that screws over the fingers and closes them round the cable or its seal.

    It stands on its dome with the mouth that slips over the fingers in the air. Its inside is the
    room for the thread of the body at the mouth, a `ROOT_SLOPE` degree rise to the fingers, a cone
    that leans down over the first `CATCH` part of them and from there a cone that runs parallel to
    the fingers, `close` millimetres under their outside. Screwed on till it runs out of thread, that
    parallel cone presses the fingers in by `close` on the radius, to `bore` minus twice that, and it
    runs past the tips to the hole in the top, which is `HOLE_OVER` millimetres over the cable. The
    internal thread is cut with the clearance of `threads`, so the
    cap turns onto the body, and `trans` millimetres of it at most are spent on the rise, so three
    full turns are always in bite. Because the mouth points up, every inside face opens upwards and
    only the thread has a face that looks down. `CAP_FLUTES` flats are cut into the skirt at the
    mouth, deep enough to hold the cap by hand, and as they only take material off above the mouth
    they leave nothing over the bed.
    """
    g = _geom(cable, wall, size, seal, squeeze, fingers)
    h = g["cap_h"]
    p_f0 = h - g["cap_len"]                      # where the fingers of the body stand
    mouth = max(3.0, 0.4 * g["cap_len"])
    man = _cyl(g["r_out"], g["r_out"], 0.0, h)
    man = man - _revolve([(g["r_exit"], -MARGIN), (g["r_exit"], 0.0), (g["r_nose"], g["dome_h"]),
                          (g["r_par"], g["dome_h"] + g["run_par"]),
                          (g["r_cyl"], p_f0), (g["r_thr"], p_f0 + g["trans"]),
                          (g["r_thr"], h + MARGIN)])
    d = g["r_out"] - CAP_FLUTE
    chord = 2.0 * math.sqrt(max(g["r_out"] ** 2 - d ** 2, 0.0))
    flutes = []
    for i in range(CAP_FLUTES):
        box = mf.Manifold.cube([g["r_out"] + MARGIN - d, chord, mouth + MARGIN])
        box = box.translate((d, -0.5 * chord, h - mouth))
        flutes.append(box.rotate((0.0, 0.0, 360.0 * i / CAP_FLUTES)))
    return (man - _bore(g["major"], p_f0, h + MARGIN)
            - mf.Manifold.batch_boolean(flutes, mf.OpType.Add))


def lock_nut(cable=6.0, wall=WALL_DEFAULT, size=None, seal=True, squeeze=SQUEEZE_DEFAULT,
             fingers=FINGERS_MAX) -> mf.Manifold:
    """The nut that holds the gland in the wall: a hexagon with a ring that finds the hole.

    The nut is as high and as wide across the flats as the slim counter nut of its size, so it turns
    under the hexagon of the body, and its thread is the internal thread of `threads` with the
    clearance that makes the gland turn into it. The ring on the side that looks at the wall stands
    outside the thread and inside the flats and is `RING_H` millimetres deep, so it rests on the face
    of the wall round the rim of the hole and the nut cannot wander off the thread before the gland
    is in the wall; it is bevelled where it meets that face. The ring does not care how thick the wall
    is: the wall is between the nut and the hexagon, never under the ring. A nut whose flats leave no
    room for a ring is made without one. The nut stands on its own face with the ring in the air, and
    its hole is open at both ends, so nothing bridges over the bed.
    """
    g = _geom(cable, wall, size, seal, squeeze, fingers)
    nut_h, ring = g["nut_h"], g["ring_h"]
    man = _prism(g["nut_af"], 0.0, nut_h)
    if ring > 1e-9:
        ri, ro = g["ring_ri"], g["ring_ro"]
        ch = min(RING_CH, 0.5 * (ro - ri), 0.5 * ring)
        top = nut_h + ring
        band = _cyl(ro, ro, nut_h, top - ch) + _cyl(ro, ro - ch, top - ch, top)
        man = man + (band - _cyl(ri, ri, nut_h - MARGIN, top + MARGIN))
    man = man - _cyl(g["r_minor"], g["r_minor"], -MARGIN, nut_h + MARGIN)
    return man - _bore(g["major"], -MARGIN, nut_h + ring + MARGIN)


def gland_parts(cable=6.0, wall=WALL_DEFAULT, size=None, seal=True, squeeze=SQUEEZE_DEFAULT,
                fingers=FINGERS_MAX) -> list:
    """The parts of one gland as `(name, manifold)` pairs, each standing on `z = 0`.

    The body, the cap, the seal - unless the gland is asked for without one - and the lock nut, in
    the order in which the window lays them out side by side on the bed.
    """
    kw = dict(cable=cable, wall=wall, size=size, seal=seal, squeeze=squeeze, fingers=fingers)
    parts = [(tr("Cable gland - body"), body(**kw)), (tr("Cable gland - cap"), cap(**kw))]
    if _geom(cable, wall, size, seal, squeeze, fingers)["seal"]:
        parts.append((tr("Cable gland - seal"), seal_sleeve(**kw)))
    parts.append((tr("Cable gland - lock nut"), lock_nut(**kw)))
    return parts


def cable_gland(cable=6.0, wall=WALL_DEFAULT, size=None, seal=True, squeeze=SQUEEZE_DEFAULT,
                fingers=FINGERS_MAX) -> list:
    """The parts of one gland as `(name, manifold)` pairs, side by side on the bed.

    The four parts of `gland_parts` are moved apart in `x` with `BED_GAP` millimetres between them
    and centred in y, each standing on `z = 0` on the face it prints on; the body keeps its place in
    the middle of the row, so the gland reads left to right as it goes into the wall.
    """
    parts = gland_parts(cable, wall, size, seal, squeeze, fingers)
    boxes = [np.asarray(m.bounding_box(), dtype=float) for _n, m in parts]
    wide = [b[3] - b[0] for b in boxes]
    x = -0.5 * (sum(wide) + BED_GAP * (len(parts) - 1))
    out = []
    for (name, m), b, w in zip(parts, boxes, wide):
        out.append((name, m.translate((x - b[0], -0.5 * (b[1] + b[4]), -b[2]))))
        x += w + BED_GAP
    return out


def _phase(delta) -> float:
    """The turn that brings a thread moved `delta` millimetres along the axis back in phase."""
    return 2.0 * math.pi * (float(delta) % PITCH) / PITCH


def _mount(angle, z_ref) -> np.ndarray:
    """The transform of a part that is turned over and then turned `angle` round and lifted.

    The half turn about x puts a part that stands on `z = 0` back over the gland with its axis up,
    which keeps the thread right handed; the turn about z is what brings its thread into phase with
    the thread of the body.
    """
    flip = np.diag([1.0, -1.0, -1.0])
    return affine(rotation_matrix((0.0, 0.0, 1.0), float(angle)) @ flip, (0.0, 0.0, float(z_ref)))


def _lift(z) -> np.ndarray:
    """The transform that only moves a part `z` millimetres up the axis of the gland."""
    return affine(np.eye(3), (0.0, 0.0, float(z)))


def place(man, mat) -> mf.Manifold:
    """A part moved by one of the transforms of `assembly`."""
    return man.transform(np.asarray(mat, dtype=float))


def assembly(cable=6.0, wall=WALL_DEFAULT, size=None, seal=True, squeeze=SQUEEZE_DEFAULT,
             fingers=FINGERS_MAX) -> dict:
    """Where every part of the gland stands when it is screwed together.

    The answer carries the parts as they are printed and as `placed` in one frame, the transform of
    each under its name, and the heights on the axis of the assembled gland: the body does not move,
    the cap is turned over and screwed on till its skirt stands `THREAD_OVER` above the nut - its cone
    then presses the printed fingers in by `close` on the radius where they end - the seal stands in
    the fingers, and the nut is on the wall thread with the wall of `wall` millimetres clamped between
    it and the hexagon and the bottom of its ring on the face of the wall. `z_tip` is where the fingers
    end and `z_close` where the cone of the cap ends and the hole in the top of it begins, `z_mouth`
    the mouth of the cap, `z_wall` the face of the wall the ring rests on and `z_nut` the nut above
    it. The cap and the nut are turned round their own axis as far as it takes to bring their threads
    into phase with the thread of the body.
    """
    g = sizes(cable, wall, size, seal, squeeze, fingers)
    z_f0 = _z_f0(g)
    z_tip = z_f0 + g["finger_len"]
    z_bot = g["flange_h"] + g["wall_len"]       # the cap, screwed on till it runs out of thread
    z_top = z_bot + g["cap_h"]
    z_close = z_top - g["dome_h"]         # here the cone of the cap has the diameter it closes to
    z_wall = g["flange_h"] + g["wall"]    # the ring of the nut rests on this face of the wall
    z_nut = z_wall + g["ring_h"]          # and the body of the nut stands above the ring
    parts = gland_parts(**{k: v for k, v in (("cable", cable), ("wall", wall), ("size", size),
                                             ("seal", seal), ("squeeze", squeeze),
                                             ("fingers", fingers))})
    mats = {
        "body": _lift(0.0),
        "cap": _mount(_phase(z_bot + g["cap_len"] - g["flange_h"]), z_top),
        "seal": _lift(z_f0),
        "nut": _mount(_phase(g["wall"] + g["ring_h"] + g["nut_h"] + MARGIN), z_nut + g["nut_h"]),
    }
    made = {"body": parts[0][1], "cap": parts[1][1]}
    if g["seal"]:
        made["seal"] = parts[2][1]
    made["nut"] = parts[-1][1]
    placed = [(name, place(made[key], mats[key])) for key, name in
              (("body", tr("Cable gland - body")), ("cap", tr("Cable gland - cap")),
               ("seal", tr("Cable gland - seal")), ("nut", tr("Cable gland - lock nut")))
              if key in made]
    return dict(g, transforms=mats, parts=parts, placed=placed, z_f0=z_f0, z_tip=z_tip,
                z_close=z_close, z_mouth=z_bot, z_wall=z_wall, z_nut=z_nut, z_top=z_top,
                z_thread=g["flange_h"], drill=g["drill"])
