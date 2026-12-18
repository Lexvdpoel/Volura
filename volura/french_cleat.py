"""French cleats: the computational core of a 45 degree wall rail and the pieces that hang on it.

No Qt in this file. It gives a piece as one manifold, so it can be tested on its own and reused in
the model and the export.

A **French cleat** is a pair. The **rail** is a strip of `thickness` millimetres that is screwed to
the wall, `height` millimetres tall and `length` long, with its top cut at 45 degrees so that it
slopes down towards the wall: its front edge stands `thickness` higher than its back one. A
**holder** carries the same outline turned over, so its slope lies on the rail's slope with `PLAY`
of play between the two, and it hangs on the wall without a screw of its own: lift it and it comes
off, pull it towards you and it bites harder, because the weight of the holder presses its slope
against the rail's.

`profile` gives that outline, `upright` turns a piece that lies on the bed into the frame it is used
in and `hang` does that turning for a holder and moves it onto the rail; `french_cleat` makes one
piece of the pair:

- a **rail** of `length`, with a countersunk hole for a wood screw every `spacing` millimetres;
- a **hook**: a back plate with the cleat on it and an arm of `reach` millimetres out of its lower
  part, with an upturn at its end;
- a **rod**: the same plate and cleat with a round rod of `rod_d` for a spool or a roll of tape,
  leaning 10 degrees off the plate and stopped by a disc at its end;
- a **bin**: the same plate and cleat with an open box in front of the plate.

The rail prints on its back face, the one that lies against the wall, and a holder prints on its
back plate with the cleat standing up from its front face: the cleat and what hangs on the plate
are pulled straight up from the bed, so nothing needs support. Every number lies in a range this
module knows; anything outside a range, or an unknown kind or screw, is a ValueError.
"""
from __future__ import annotations

import math

import manifold3d as mf
import numpy as np

from . import geom
from .i18n import tr

#: mm the rail is: an 18 mm plywood strip ripped at 45 degrees fits the same holders as a 12 mm one
THICKNESS_MIN, THICKNESS_MAX = 12.0, 18.0
THICKNESS_DEFAULT = 18.0
#: mm the rail is tall, and mm tall the back plate of a holder is
HEIGHT_MIN, HEIGHT_MAX = 30.0, 120.0
HEIGHT_DEFAULT = 60.0
#: mm long one piece of rail is; a longer wall uses several pieces end to end
LENGTH_MIN, LENGTH_MAX = 50.0, 400.0
LENGTH_DEFAULT = 200.0
#: mm between two screw holes of a rail, and mm from the end of a rail to its first hole
SPACING_MIN, SPACING_MAX = 40.0, 200.0
SPACING_DEFAULT = 100.0
#: the wood screws the holes are made for, mm a hole is wider than its screw, and mm across the
#: head of a screw of that size, which is what its countersink opens to
SCREWS = ("3.5", "4", "5")
SCREW_DEFAULT = "4"
SCREW_CLEARANCE = 0.5
#: mm of play between the slope of a rail and the slope of a holder that hangs on it
PLAY = 0.4
#: mm thick the back plate of a holder is, mm the arm of a hook is square and mm its upturn comes
#: up above that arm
PLATE, ARM, UPTURN = 5.0, 8.0, 15.0
#: mm of air between the rail and what stands in front of the plate of a holder
ROOM_AIR = 1.0
#: mm of the width of a holder, of its reach out of the plate and of the inside of its bin
WIDTH_MIN, WIDTH_MAX = 20.0, 150.0
WIDTH_DEFAULT = 40.0
REACH_MIN, REACH_MAX = 20.0, 120.0
REACH_DEFAULT = 50.0
BIN_H_MIN, BIN_H_MAX = 20.0, 120.0
BIN_H_DEFAULT = 60.0
#: mm of the wall and of the bottom of a bin; the plate and the cleat are its back wall
BIN_WALL, BIN_FLOOR = 2.0, 2.0
#: mm across the rod of a holder, degrees it leans off the plate, mm the stop disc at its end is
#: larger than the rod and mm thick that disc is
ROD_D_MIN, ROD_D_MAX = 8.0, 40.0
ROD_D_DEFAULT = 25.0
ROD_ANGLE, ROD_STOP, ROD_DISC = 10.0, 6.0, 3.0
#: mm of the rail a holder needs beside its cleat before its arm, its rod or its bin can start
ROOM = ARM + 2.0 * ROD_DISC
#: the straight pieces a round is approximated with
SEGMENTS = 64
#: what this module knows how to make
KINDS = ("rail", "hook", "rod", "bin")
#: mm past a face that a cut reaches, so that it does not stop in the face it is cutting
OVER = 0.2
#: the turn that stands a piece up on the wall: the depth of the profile becomes z and its height y
STAND = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])


def _number(value, lo, hi, name) -> float:
    """A number of a French cleat: inside its range, or a ValueError that names the range."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(tr("the sizes of a French cleat must be numbers")) from None
    if not math.isfinite(v):
        raise ValueError(tr("the sizes of a French cleat must be numbers"))
    if not lo <= v <= hi:
        raise ValueError(tr("the {name} of a French cleat must be between {lo:g} and {hi:g}")
                         .format(name=name, lo=lo, hi=hi))
    return v


def _one_of(value, choices, name) -> str:
    """One of `choices`, or a ValueError for anything else."""
    v = str(value)
    if v not in choices:
        raise ValueError(tr("there is no such {name} of a French cleat").format(name=name))
    return v


def profile(thickness, height) -> list:
    """The outline of a rail, seen from the side, as a list of (y, z) points.

    The wall is on `y = 0` and the room towards +y, so this is a strip `thickness` deep and `height`
    tall whose top is cut at 45 degrees and slopes down towards the wall: its front edge stands
    `thickness` higher than its back one. The points run counter-clockwise, from the back foot of
    the strip along its bottom to its front foot, up its front face, down the slope and down its
    back face to the start.

    A holder carries the same outline turned over and moved until its slope lies on this one with
    `PLAY` of play; `hang` does that turning and that moving.
    """
    t = _number(thickness, THICKNESS_MIN, THICKNESS_MAX, tr("thickness"))
    h = _number(height, HEIGHT_MIN, HEIGHT_MAX, tr("height"))
    return [(0.0, 0.0), (t, 0.0), (t, h), (0.0, h - t)]


def sizes(kind="rail", thickness=THICKNESS_DEFAULT, height=HEIGHT_DEFAULT,
          length=LENGTH_DEFAULT, spacing=SPACING_DEFAULT, screw=SCREW_DEFAULT,
          width=WIDTH_DEFAULT, reach=REACH_DEFAULT, rod_d=ROD_D_DEFAULT,
          bin_h=BIN_H_DEFAULT) -> dict:
    """The numbers a piece of a French cleat is made of, so a dialog can show them.

    `thickness` is how deep the rail is, `height` how tall it is, `length` how long one piece of it
    is, `spacing` how far apart the screw holes are and `screw` which wood screw goes in one of
    them; `hole_d` is the clearance hole and `head_d` the head the countersink opens to, and
    `holes_x` are the places of the holes along the rail, the first of them half a spacing from its
    end. A holder is `width` wide and its back plate `height` tall and `PLATE` millimetres thick;
    `reach` is how far its hook, its rod or its bin comes out of that plate, `rod_d` how thick the
    rod is and `bin_h` how tall the inside of its bin is.

    `size` is what the piece occupies, as (x, y, z), and `room` how far out of the plate the rod of
    a holder starts, which is never less than the room the cleat and the arm need. Every number lies
    in a range this module knows; anything outside one, or an unknown kind or screw, is a ValueError.
    """
    k = _one_of(kind, KINDS, tr("piece"))
    t = _number(thickness, THICKNESS_MIN, THICKNESS_MAX, tr("thickness"))
    h = _number(height, HEIGHT_MIN, HEIGHT_MAX, tr("height"))
    size = _one_of(screw, SCREWS, tr("screw"))
    g = {"kind": k, "thickness": t, "height": h, "screw": size,
         "width": _number(width, WIDTH_MIN, WIDTH_MAX, tr("width")),
         "reach": _number(reach, REACH_MIN, REACH_MAX, tr("reach")),
         "rod_d": _number(rod_d, ROD_D_MIN, ROD_D_MAX, tr("rod diameter")),
         "plate": PLATE, "arm": ARM, "upturn": UPTURN, "wall": BIN_WALL, "floor": BIN_FLOOR,
         "hole_d": float(size) + SCREW_CLEARANCE, "head_d": 2.0 * float(size),
         "length": _number(length, LENGTH_MIN, LENGTH_MAX, tr("length")),
         "spacing": _number(spacing, SPACING_MIN, SPACING_MAX, tr("spacing")),
         "room": max(_number(reach, REACH_MIN, REACH_MAX, tr("reach")), ROOM)}
    g["holes_x"] = _hole_places(g["length"], g["spacing"]) if k == "rail" else []
    g["bin_h"] = (min(_number(bin_h, BIN_H_MIN, BIN_H_MAX, tr("bin height")), h - BIN_FLOOR)
                  if k == "bin" else _number(bin_h, BIN_H_MIN, BIN_H_MAX, tr("bin height")))
    g["size"] = (g["length"], h, t) if k == "rail" else _outside(g)
    return g


def _hole_places(length, spacing) -> list:
    """The places of the screw holes of a rail: the first half a spacing from its end.

    A hole is never closer to an end than half a spacing, so a rail shorter than one spacing gets a
    single hole in its middle instead of one that hangs over its end.
    """
    n = int(math.floor(length / spacing))
    if n < 1:
        return [0.5 * length]
    return [0.5 * spacing + i * spacing for i in range(n)]


def _outside(g) -> tuple:
    """What a holder occupies, as (x, y, z): its plate, and what stands up from its front face."""
    t, h, r = g["thickness"], g["height"], g["reach"]
    if g["kind"] == "hook":
        return (g["width"], max(h, _arm_y(g) + ARM + UPTURN), PLATE + max(t, r))
    if g["kind"] == "rod":
        a = math.radians(ROD_ANGLE)
        disc = 0.5 * (g["rod_d"] + ROD_STOP)
        y0, far = _rod_y0(g), g["room"] + 1.0
        return (max(g["width"], g["rod_d"] + ROD_STOP),
                max(h, y0 + far * math.sin(a) + disc * math.cos(a)),
                PLATE - 1.0 + far * math.cos(a) + disc * math.sin(a))
    return (g["width"], h, PLATE + BIN_FLOOR + r + BIN_WALL)


def _clear(g) -> float:
    """How far above the lower edge of a holder what stands in front of its plate must begin.

    A holder hangs with its cleat over the rail, so the rail is at the lower edge of the holder and
    its front edge is the highest point of it. Anything that leaves the front of the plate lower
    than this line would run into that edge; the line runs at 45 degrees out of the lower edge of
    the plate, from the front of the plate up to the front of the rail, with `PLAY` of play.
    """
    return g["thickness"] - PLATE - PLAY * math.sqrt(2.0)


def _arm_y(g) -> float:
    """Where the arm of a hook begins, above the lower edge of the plate: out of the way of the rail."""
    return _clear(g) + ROOM_AIR


def _rod_y0(g) -> float:
    """Where the rod of a holder begins: its whole width clear of the rail, and on the plate."""
    a = math.radians(ROD_ANGLE)
    disc = 0.5 * (g["rod_d"] + ROD_STOP)
    return max(_clear(g) + disc / math.cos(a) + ROOM_AIR, 0.5 * g["rod_d"] * math.cos(a) + 1.0)


def _prism(points, length) -> mf.Manifold:
    """The prism over a profile of the (y, z) plane, `length` millimetres long along x.

    The profile is the outline of the side view, so the prism stands with the profile's y across the
    bed and its z up, and it runs from `x = 0` to `x = length`.
    """
    sec = mf.CrossSection([[(y, z) for y, z in points]])
    return mf.Manifold.extrude(sec, length).rotate((0.0, -90.0, 0.0)).translate((length, 0.0, 0.0))


def _box(x0, y0, z0, dx, dy, dz) -> mf.Manifold:
    """The block with its corner on (`x0`, `y0`, `z0`) and the sizes `dx`, `dy` and `dz`."""
    return mf.Manifold.cube([dx, dy, dz]).translate((x0, y0, z0))


def _screw_cutter(x, y, g) -> mf.Manifold:
    """The cut of one countersunk screw hole of a rail: the hole and the cone of its head.

    The hole is `SCREW_CLEARANCE` millimetres wider than the screw and the cone opens on the back
    face, the one that lies on the bed, at the diameter of the head, so a flat head ends flush with
    it. The cone reaches `OVER` below that face and ends with its top inside the hole, where the two
    cuts cross at an angle instead of on the same circle, which a boolean pays with a sliver.
    """
    r, head = 0.5 * g["hole_d"], 0.5 * g["head_d"]
    cone = mf.Manifold.cylinder(head - r + 2.0 * OVER, head + OVER, r - OVER, SEGMENTS) \
        .translate((x, y, -OVER))
    hole = mf.Manifold.cylinder(g["thickness"] + 2.0 * OVER, r, r, SEGMENTS) \
        .translate((x, y, -OVER))
    return cone + hole


def _rail(g) -> mf.Manifold:
    """The rail of `g`, lying on its back face on `z = 0` with its screw holes through that face."""
    m = _prism(profile(g["thickness"], g["height"]), g["length"])
    y = 0.5 * (g["height"] - g["thickness"])
    for x in g["holes_x"]:
        m = m - _screw_cutter(x, y, g)
    return m


def _plate(g) -> mf.Manifold:
    """The back plate of a holder: `width` wide, `height` tall and `PLATE` millimetres thick."""
    return _box(0.0, 0.0, 0.0, g["width"], g["height"], PLATE)


def _cleat(g) -> mf.Manifold:
    """The cleat of a holder: the outline of the rail turned over, on the front of its plate.

    In the frame a holder prints in the plate lies on `z = 0` and its front face is on
    `z = PLATE`. The cleat stands on that face and runs the whole height of the plate: it is `t`
    millimetres deep at its upper edge and less towards its lower edge, where the 45 degree slope
    is. That slope is the one that lies on the slope of the rail, from the lower edge of the plate
    out to `PLATE + t`; `hang` turns it back onto the rail.
    """
    t, h = g["thickness"], g["height"]
    points = [(PLATE + t - y, h - z) for y, z in profile(t, h)]
    return _prism(points, g["width"])


def _holder(g, *extra) -> mf.Manifold:
    """The plate and the cleat of a holder, with what stands up from the plate in front of them."""
    return mf.Manifold.batch_boolean([_plate(g), _cleat(g)] + list(extra), mf.OpType.Add)


def _hook(g) -> mf.Manifold:
    """The holder of a hook: the plate and the cleat, and an arm out of the lower part of the plate.

    The arm is `ARM` millimetres square, reaches `reach` millimetres out of the front of the plate
    and has an upturn of `UPTURN` millimetres above the arm at its end that stops what hangs on it
    from sliding off; the upturn rests on a 45 degree slope down to the arm, so it prints without a
    ledge in the air. It leaves the plate `_arm_y` millimetres above its lower edge, so it stands
    clear of the rail the holder hangs on and still carries its load into the whole plate instead
    of into the slope of the cleat.
    """
    r, x, y = g["reach"], 0.5 * (g["width"] - ARM), _arm_y(g)
    arm = _box(x, y, PLATE, ARM, ARM, r)
    top = PLATE + r - ARM
    # the hull with a piece of the arm UPTURN lower gives the underside of the upturn its slope
    tip = (_box(x, y, top, ARM, ARM + UPTURN, ARM)
           + _box(x, y, top - UPTURN, ARM, ARM, ARM + UPTURN)).hull()
    return _holder(g, arm, tip)


def _rod(g) -> mf.Manifold:
    """The holder of a rod: the plate and the cleat, and a rod for a spool or a roll of tape.

    The rod leans `ROD_ANGLE` degrees off the plate, so it points up while the holder prints and
    holds a spool clear of the plate while it hangs; a disc `ROD_STOP` millimetres larger at its end
    keeps the spool from sliding off. It starts `_rod_y0` millimetres above the lower edge of the
    plate, so that its whole width is clear of the rail, and it is `room` millimetres long, which is
    never less than the room the arm of a hook needs.
    """
    a = math.radians(ROD_ANGLE)
    d, room = g["rod_d"], g["room"]
    start = np.array([0.5 * g["width"], _rod_y0(g), PLATE - 1.0])
    axis = np.array([0.0, math.sin(a), math.cos(a)])
    # the cylinder stands along z; its z becomes the axis of the rod, which starts inside the plate
    turn = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(a), math.sin(a)],
                     [0.0, -math.sin(a), math.cos(a)]])
    # the rod ends inside its stop disc, so the end of the one never lies in the face of the other
    rod = mf.Manifold.cylinder(room + 1.0 - 0.5 * ROD_DISC, 0.5 * d, 0.5 * d, SEGMENTS) \
        .transform(geom.affine(turn, start))
    stop = mf.Manifold.cylinder(ROD_DISC, 0.5 * (d + ROD_STOP), 0.5 * (d + ROD_STOP), SEGMENTS) \
        .transform(geom.affine(turn, start + axis * (room + 1.0 - ROD_DISC)))
    # the disc is the hull with a thin ring inside the rod ROD_STOP lower: a cone under it, so its
    # rim leans on the rod instead of standing out into the air while it prints, also on the side
    # the rod leans towards; the ring lies 1 mm inside the rod, so no surface lies on the rod's
    ring = mf.Manifold.cylinder(OVER, 0.5 * d - 1.0, 0.5 * d - 1.0, SEGMENTS) \
        .transform(geom.affine(turn, start + axis * (room + 1.0 - ROD_DISC - ROD_STOP)))
    return _holder(g, rod, (stop + ring).hull())


def _bin(g) -> mf.Manifold:
    """The holder of a bin: the plate and the cleat, and an open box in front of the plate.

    The box is as wide as the plate and never taller than the plate allows, with its inside `reach`
    millimetres deep out of the plate and `bin_h` millimetres tall, a wall of `BIN_WALL` at its
    front and at its sides and a floor of `BIN_FLOOR` at its bottom. The plate and the cleat are its
    back wall, and the box begins where `_arm_y` puts it, so that it, too, stands clear of the rail
    the holder hangs on. It lies on the plate with its opening towards the side, so every wall of it
    is pulled straight up from the bed.
    """
    t, h, r = g["thickness"], g["height"], g["reach"]
    y0 = _arm_y(g)
    box_h = min(g["bin_h"] + BIN_FLOOR, h - y0)
    box = _box(0.0, y0, PLATE, g["width"], box_h, BIN_FLOOR + r + BIN_WALL)
    inside = _box(BIN_WALL, y0 + BIN_FLOOR, PLATE + BIN_FLOOR, g["width"] - 2.0 * BIN_WALL,
                  box_h - BIN_FLOOR + OVER, r)
    return _holder(g, box) - inside


def upright(m) -> mf.Manifold:
    """A piece that lies on the bed, turned into the frame it is used in.

    The wall is on `y = 0`, the room is towards +y and up is +z, so the depth of the profile becomes
    y and its height z, and the piece stands with its back on the wall and its own x starting at 0.
    A rail comes out of this at the bottom of the wall it is screwed to; a holder comes out with its
    plate against the wall and its cleat over it, and `hang` moves it up until the two slopes lie on
    each other.
    """
    m = m.transform(geom.affine(STAND, (0.0, 0.0, 0.0)))
    lo = np.asarray(m.bounding_box()[:3], dtype=float)
    return m.translate((-lo[0], 0.0, 0.0))


def hang(holder, thickness=THICKNESS_DEFAULT, height=HEIGHT_DEFAULT) -> mf.Manifold:
    """A holder that lies on the bed, turned into the place it hangs on a rail of that size.

    The holder is turned onto the wall, so its back plate stands vertical with its front face towards
    the room and its cleat reaches back over it to the wall, and it is moved until the slope of the
    cleat lies `PLAY` millimetres above the slope of the rail: the lower edge of the cleat is then
    behind the top of the rail and the weight of the holder presses the two slopes together. The
    holder must be made for the same `thickness` and `height` as that rail.
    """
    t = _number(thickness, THICKNESS_MIN, THICKNESS_MAX, tr("thickness"))
    h = _number(height, HEIGHT_MIN, HEIGHT_MAX, tr("height"))
    # the cleat of a holder starts at the front of its plate and rises with the slope of the rail,
    # so it stands PLATE millimetres further out and as much higher up the wall
    rise = h - t + PLATE + PLAY * math.sqrt(2.0)
    return upright(holder).translate((0.0, 0.0, rise))


def french_cleat(kind="rail", thickness=THICKNESS_DEFAULT, height=HEIGHT_DEFAULT,
                 length=LENGTH_DEFAULT, spacing=SPACING_DEFAULT, screw=SCREW_DEFAULT,
                 width=WIDTH_DEFAULT, reach=REACH_DEFAULT, rod_d=ROD_D_DEFAULT,
                 bin_h=BIN_H_DEFAULT) -> mf.Manifold:
    """One piece of a French cleat, lying on `z = 0` as it prints.

    A "rail" is a strip `thickness` deep, `height` tall and `length` long with its top cut at 45
    degrees, lying on its back face and with a countersunk hole for a wood screw of `screw` every
    `spacing` millimetres, the first of them half a spacing from either end. A "hook" is a back plate
    `width` wide and `height` tall with the outline of the rail turned over on its front, an arm of
    `ARM` millimetres square `reach` millimetres out of its lower part and an upturn of `UPTURN`
    millimetres at its end. A "rod" is the same plate and cleat with a rod of `rod_d` millimetres
    that leans 10 degrees off the plate and has a stop disc at its end. A "bin" is the same plate
    and cleat with an open box of `reach` millimetres deep and `bin_h` millimetres tall in front of
    the plate.

    Every piece is one closed volume that lies flat on the bed and needs no support. Anything outside
    a range of this module, or an unknown kind or screw, is a ValueError.
    """
    g = sizes(kind=kind, thickness=thickness, height=height, length=length, spacing=spacing,
              screw=screw, width=width, reach=reach, rod_d=rod_d, bin_h=bin_h)
    k = g["kind"]
    if k == "rail":
        m = _rail(g)
    elif k == "hook":
        m = _hook(g)
    elif k == "rod":
        m = _rod(g)
    else:
        m = _bin(g)
    lo = np.asarray(m.bounding_box()[:3], dtype=float)
    return m.translate((-lo[0], -lo[1], -lo[2]))