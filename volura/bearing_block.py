"""Bearing blocks: the computational core of a housing for one ball bearing.

No Qt in this file. It gives the block as one manifold, so it can be tested on its own and reused
in the model and the export.

A **bearing block** is the housing of a single ball bearing out of `BEARINGS`: a **ring** of
`wall` millimetres of plastic around a **pocket** that the outside of the bearing is pressed into,
a **lip** of `lip` millimetres at the bottom of that pocket that the outer ring of the bearing
stands on, and a **shaft hole** of the bore of the bearing plus `SHAFT_PLAY` millimetres through
that lip for the axle. The block is `depth` millimetres deep along the axis of the bearing, which
is the width of the bearing plus its lip. It prints **on its back face** with the pocket opening
upwards: every layer is a ring and nothing hangs over, so it needs no support.

The pocket is made `FITS[fit]` millimetres wider than the outside of the bearing, because a printed
hole shrinks a little: a **press** fit is barely wider than the bearing and holds it fast, a **snug**
one lets it be pressed in with hand pressure and a **loose** one lets it turn or be pushed out.

There are three shapes, and they differ in how the block is bolted down. A **pillow block** is a
ring on a web over a **base**: the base is `base` millimetres thick and `length` millimetres long
and takes two bolts that run horizontally through it, one on each side of the ring; because those
holes lie horizontal in the print each one gets a **teardrop** roof of 45 degrees, and a base that
is too shallow for the head of the screw is made deeper, while the ring keeps the width of the
bearing. A **flange, 4 holes** is a square plate with its corners rounded, bolted down at its four
corners, and a **flange, 2 holes** is the hull of the ring and two bolts beside it, bolted down at
those two; both are bolted from above with vertical holes, so they need no teardrop. With `slots`
the holes in the base of a pillow block become stadiums `SLOT` millimetres long along X, so the
block can be bolted down with a little play along its base.

A bolt hole is the clearance hole of the `screw` of `SCREWS`, and it stands off the ring and the
outside of the plate by half the head of that screw plus `ROOM` millimetres, so a head lands on
plastic and no hole cuts into the pocket.
"""
from __future__ import annotations

import math

import manifold3d as mf
import numpy as np

from .i18n import tr

#: name -> (bore, outside, width) in millimetres of the ball bearings a block is made for
BEARINGS = {"623": (3.0, 10.0, 4.0), "625": (5.0, 16.0, 5.0), "608": (8.0, 22.0, 7.0),
            "6000": (10.0, 26.0, 8.0), "6001": (12.0, 28.0, 8.0), "6200": (10.0, 30.0, 9.0),
            "6201": (12.0, 32.0, 10.0), "6202": (15.0, 35.0, 11.0), "6203": (17.0, 40.0, 12.0),
            "6204": (20.0, 47.0, 14.0), "6205": (25.0, 52.0, 15.0)}
#: the bearing a block is made for when nothing is asked
BEARING = "608"
#: mm a pocket is wider than the outside of its bearing, by the fit that is chosen
FITS = {"press": 0.10, "snug": 0.20, "loose": 0.35}
#: the fit a pocket is made with when nothing is asked
FIT = "snug"
#: name -> (clearance hole, head) in millimetres of the screws a block is bolted down with
SCREWS = {"M3": (3.4, 6.0), "M4": (4.5, 8.0), "M5": (5.5, 10.0), "M6": (6.6, 11.0)}
#: the screw a block is bolted down with when nothing is asked
SCREW = "M4"
#: the shapes a block can have
KINDS = ("pillow", "flange4", "flange2")
#: the shape a block has when nothing is asked
KIND = "pillow"
#: mm of wall that stays around the pocket
WALL_MIN, WALL_MAX = 2.0, 10.0
#: mm the lip at the bottom of the pocket stands up
LIP_MIN, LIP_MAX = 1.0, 4.0
#: mm thick the base of a pillow block is
BASE_MIN, BASE_MAX = 3.0, 15.0
#: mm the shaft hole is wider than the bore of the bearing, on the diameter
SHAFT_PLAY = 2.0
#: mm of room a bolt hole keeps to the ring and to the outside of the plate
ROOM = 1.5
#: mm of depth a bolt hole needs under its head in the base of a pillow block
HEAD_ROOM = 2.0
#: mm long a bolt hole of a pillow block is along X when it is a slot
SLOT = 4.0
#: mm past a face that a cut reaches, so that a cut leaves no skin behind
OVER = 1.0
#: the straight pieces a round part is approximated with
SEGMENTS = 96


def _number(value, lo, hi, what) -> float:
    """A size of the block, as it was asked for; a number outside what prints is refused."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(tr("the {what} of a bearing block must be a number")
                         .format(what=what)) from None
    if not math.isfinite(v) or not lo <= v <= hi:
        raise ValueError(tr("the {what} of a bearing block must be between {lo:g} and {hi:g} mm")
                         .format(what=what, lo=lo, hi=hi))
    return v


def _choice(value, table, what) -> str:
    """One of the names of `table`; another name is refused."""
    key = str(value)
    if key not in table:
        raise ValueError(tr("unknown bearing block {what}: {value}").format(what=what,
                                                                            value=value))
    return key


def _circle(x, y, r) -> np.ndarray:
    """The points of a circle of `r` around (`x`, `y`), as the hull of a flange takes them."""
    a = np.linspace(0.0, 2.0 * math.pi, SEGMENTS, endpoint=False)
    return np.column_stack([x + r * np.cos(a), y + r * np.sin(a)])


def _sizes(bearing, fit, kind, wall, lip, base, screw, slots) -> dict:
    """Every number of the block, in the frame it prints in.

    In that frame the back face of the block lies on `z = 0` and the axis of the bearing stands on
    the z axis: the lip is from `z = 0` to `z = lip` with the shaft hole in it and the pocket of
    `pocket` millimetres rises from there to `z = depth`. `ring` is the outside of the ring of
    plastic around the pocket and `hole` the clearance of a bolt; `room` is how far a bolt hole
    stands off the ring, which is half the head of the screw plus `ROOM`. For a pillow block
    `centre` is the height of the middle of the ring over the bed, `length` how long its base is
    and `foot` how deep the base is, which is the depth of the block unless the head of the screw
    needs more; for the flanges the ring stands on the bed and `length` is the side of the plate.
    `outer` is what the block takes on the bed, along x, y and z.
    """
    name = _choice(bearing, BEARINGS, "bearing")
    bore, outside, width = (float(v) for v in BEARINGS[name])
    which = _choice(fit, FITS, "fit")
    shape = _choice(kind, KINDS, "kind")
    size = _choice(screw, SCREWS, "screw")
    w = _number(wall, WALL_MIN, WALL_MAX, "wall")
    l = _number(lip, LIP_MIN, LIP_MAX, "lip")
    b = _number(base, BASE_MIN, BASE_MAX, "base")
    hole, head = (float(v) for v in SCREWS[size])
    pocket = outside + FITS[which]
    depth = width + l
    ring = pocket + 2.0 * w
    room = 0.5 * head + ROOM
    length = ring + 4.0 * room
    g = {"bearing": name, "bore": bore, "outside": outside, "width": width, "fit": which,
         "fit_mm": FITS[which], "kind": shape, "wall": w, "lip": l, "base": b, "screw": size,
         "slots": bool(slots), "pocket": pocket, "shaft": bore + SHAFT_PLAY, "depth": depth,
         "ring": ring, "hole": hole, "head": head, "room": room, "length": length}
    if shape == "pillow":
        # the base is deep enough for the head of the screw to sit in, but the ring stays the
        # width of the bearing plus its lip
        g["centre"] = b + 0.5 * ring
        g["foot"] = max(depth, head + HEAD_ROOM)
        g["bolt_x"] = [-(0.5 * ring + room), 0.5 * ring + room]
        g["bolt_y"] = [0.0, 0.0]
        g["bolt_z"] = 0.5 * g["foot"]
        g["outer"] = (length, b + ring, g["foot"])
    else:
        g["centre"] = 0.0
        g["foot"] = depth
        g["bolt_z"] = 0.5 * depth
        if shape == "flange4":
            a = 0.5 * length - room
            g["bolt_x"] = [-a, -a, a, a]
            g["bolt_y"] = [-a, a, -a, a]
            g["outer"] = (length, length, depth)
        else:
            x = 0.5 * ring + room
            g["bolt_x"] = [-x, x]
            g["bolt_y"] = [0.0, 0.0]
            g["outer"] = (length, ring, depth)
    return g


def sizes(bearing=BEARING, fit=FIT, kind=KIND, wall=4.0, lip=1.5, base=6.0, screw=SCREW,
          slots=False) -> dict:
    """The numbers a bearing block is made of, so a dialog can show them.

    `bearing` is the ball bearing out of `BEARINGS` the block holds, `fit` how much wider its
    pocket is than the outside of that bearing, `kind` which of the three shapes it has, `wall` how
    much plastic stays around the pocket, `lip` how thick the floor of the pocket is and `base` how
    thick the base of a pillow block is. `screw` is the screw the block is bolted down with, out of
    `SCREWS`, and `slots` makes the holes in the base of a pillow block slots instead of round
    holes. `pocket` is the diameter of the pocket, `shaft` that of the shaft hole, `depth` how deep
    the block is along the axis of the bearing, `ring` the outside of the ring, `hole` and `head`
    the clearance and the head of the screw, `room` how far a bolt hole stands off the ring and
    `outer` what the block takes on the bed along x, y and z.

    Every number is what the block is really made with: the pocket is the outside of the bearing
    plus `FITS[fit]` and the shaft hole its bore plus `SHAFT_PLAY`. An unknown bearing, fit, kind or
    screw, or a size outside its range, is a ValueError.
    """
    g = _sizes(bearing, fit, kind, wall, lip, base, screw, slots)
    return {key: g[key] for key in ("bearing", "bore", "outside", "width", "fit", "fit_mm", "kind",
                                    "wall", "lip", "base", "screw", "slots", "pocket", "shaft",
                                    "depth", "ring", "hole", "head", "room", "length", "centre",
                                    "foot", "bolt_x", "bolt_y", "bolt_z", "outer")}


def _cyl(d, z0, z1, x=0.0, y=0.0) -> mf.Manifold:
    """A cylinder of `d` across along the axis of the bearing, from `z0` to `z1` at (`x`, `y`)."""
    return mf.Manifold.cylinder(max(z1 - z0, 1e-6), 0.5 * d, 0.5 * d,
                                SEGMENTS).translate((x, y, z0))


def _box(x0, x1, y0, y1, z0, z1) -> mf.Manifold:
    """A block of the part, for the web and the base of a pillow block."""
    cs = mf.CrossSection.square([max(x1 - x0, 1e-6), max(y1 - y0, 1e-6)])
    return mf.Manifold.extrude(cs, max(z1 - z0, 1e-6)).translate((x0, y0, z0))


def _arc(cx, cz, r, a0, a1, steps) -> list:
    """The inside points of a circle of `r` around (`cx`, `cz`), from `a0` to `a1` radians.

    The two ends are left out, because the outline names them itself and a point that is there
    twice would make an edge of no length at the end of the arc.
    """
    ang = np.linspace(a0, a1, steps + 1)[1:-1]
    return [(cx + r * math.cos(a), cz + r * math.sin(a)) for a in ang]


def _bolt_loop(x0, x1, z, r) -> list:
    """The outline of a bolt hole that runs along Y, in the plane of the bed.

    It is the hole of a round bolt, or of a slot whose ends are `x0` and `x1`, with a roof of 45
    degrees over it: the roof leaves the hole at the two points where a 45 degree line touches its
    ends and comes together in a point over the middle of it, so the top of the hole is a ridge
    instead of a flat ceiling and prints without support. It is one contour, from the left end of
    the roof over the hole, round its ends and along its bottom back to the start, so the cut is a
    single piece and leaves no seam where the roof meets the hole.
    """
    s = r * math.sqrt(0.5)
    tall = z + 2.0 * s + 0.5 * (x1 - x0)
    steps = max(3, int(round(SEGMENTS * 0.375)))     # 135 degrees of a circle of SEGMENTS
    pts = ([(x0 - s, z + s), (0.5 * (x0 + x1), tall), (x1 + s, z + s)]
           + _arc(x1, z, r, 0.25 * math.pi, -0.5 * math.pi, steps)
           + [(x1, z - r), (x0, z - r)]              # the bottom of the hole
           + _arc(x0, z, r, -0.5 * math.pi, -1.25 * math.pi, steps))
    # a round hole has one point under it, not two
    return [p for i, p in enumerate(pts) if math.dist(p, pts[i - 1]) > 1e-9]


def _bolt(g, x) -> mf.Manifold:
    """One bolt hole through the base of a pillow block, along Y from below it to above it."""
    d, z = g["hole"], g["bolt_z"]
    y0, y1 = -OVER, g["base"] + OVER
    run = max(SLOT - d, 0.0)               # how far apart the two ends of a slot are
    loop = _bolt_loop(x - 0.5 * run, x + 0.5 * run, z, 0.5 * d)
    return (mf.Manifold.extrude(mf.CrossSection([loop], mf.FillRule.NonZero), y1 - y0)
            .rotate((90.0, 0.0, 0.0)).translate((0.0, y1, 0.0)))


def _pillow(g) -> mf.Manifold:
    """The ring, the web that carries it and the base it stands on."""
    ring, depth, foot, base = g["ring"], g["depth"], g["foot"], g["base"]
    half = 0.5 * ring
    return (_box(-half, half, 0.0, g["centre"], 0.0, depth)
            + _cyl(ring, 0.0, depth, 0.0, g["centre"])
            + _box(-0.5 * g["length"], 0.5 * g["length"], 0.0, base, 0.0, foot))


def _flange4(g) -> mf.Manifold:
    """The square plate with its corners rounded, that is bolted down at its four corners."""
    side, room, depth = g["length"], g["room"], g["depth"]
    a = 0.5 * side - room
    plate = (_box(-a - room, a + room, -a, a, 0.0, depth)
             + _box(-a, a, -a - room, a + room, 0.0, depth))
    for x in (-a, a):
        for y in (-a, a):
            plate = plate + _cyl(2.0 * room, 0.0, depth, x, y)
    return plate


def _flange2(g) -> mf.Manifold:
    """The hull of the ring and of the two bolts beside it: a block bolted down at two."""
    ring, room, depth = g["ring"], g["room"], g["depth"]
    x = 0.5 * ring + room
    pts = np.vstack([_circle(0.0, 0.0, 0.5 * ring), _circle(x, 0.0, room),
                     _circle(-x, 0.0, room)])
    return mf.Manifold.extrude(mf.CrossSection.hull_points(pts), depth)


def _body(g) -> mf.Manifold:
    """The block of the shape that is asked for, before a single hole is cut in it."""
    if g["kind"] == "pillow":
        return _pillow(g)
    if g["kind"] == "flange4":
        return _flange4(g)
    return _flange2(g)


def _cuts(g) -> list:
    """The pocket, the shaft hole and the bolt holes, as the cuts taken out of the block."""
    # both stand on the axis of the bearing, which is over the middle of a pillow block and in the
    # middle of a flange
    cuts = [_cyl(g["pocket"], g["lip"], g["depth"] + OVER, 0.0, g["centre"]),
            _cyl(g["shaft"], -OVER, g["lip"] + OVER, 0.0, g["centre"])]
    if g["kind"] == "pillow":
        cuts += [_bolt(g, x) for x in g["bolt_x"]]
    else:
        # a flange is bolted down from above, so its holes run straight through the plate
        cuts += [_cyl(g["hole"], -OVER, g["foot"] + OVER, x, y)
                 for x, y in zip(g["bolt_x"], g["bolt_y"])]
    return cuts


def bearing_block(bearing=BEARING, fit=FIT, kind=KIND, wall=4.0, lip=1.5, base=6.0, screw=SCREW,
                  slots=False) -> mf.Manifold:
    """One printable bearing block, lying on its back face on `z = 0`.

    The block holds the ball bearing `bearing` of `BEARINGS`: a pocket of its outside diameter plus
    `FITS[fit]` millimetres rises from the lip to `depth` millimetres, which is the width of the
    bearing plus `lip`, and the shaft hole of its bore plus `SHAFT_PLAY` millimetres goes through
    that lip, so the axle stands clear of the pocket. The ring around the pocket is `wall`
    millimetres of plastic thick.

    `kind` is `pillow` for a ring on a web over a base of `base` millimetres with two bolt holes
    through that base along Y, teardropped so they print without support and slotted along X with
    `slots`; `flange4` for a square plate bolted down at its four corners and `flange2` for the hull
    of the ring and two bolts beside it, both with their bolt holes running straight through. A
    pillow block whose base is too shallow for the head of its `screw` gets a deeper base, while the
    ring keeps the width of the bearing. An unknown bearing, fit, kind or screw, or a size outside
    its range, is a ValueError.
    """
    g = _sizes(bearing, fit, kind, wall, lip, base, screw, slots)
    return _body(g) - mf.Manifold.batch_boolean(_cuts(g), mf.OpType.Add)