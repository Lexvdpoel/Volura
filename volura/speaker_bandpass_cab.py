"""The boards of a bandpass cabinet: its sizes, its panels and its cut list.

Only the 4th and the 6th order are built here; the horn-mouth box has a mouth of its own and
comes later. The box is one cabinet divided by a horizontal inner baffle: the rear chamber
lies below it with the magnet of the driver standing in it, the front chamber above it with
its port in the lid. A chamber is never the net volume of the alignment, because the driver
and the ducts of the ports take air out of it, so every one of them is built gross: the net
volume plus what stands in it.

Sizes are millimetres and litres, as everywhere in Volura; the area of a port is m2 of **one**
of them. The baffle holds one seat for every driver of the group, side by side across the width,
and the lid is the service panel: it is screwed down on a gasket and comes off, so that a driver
is lifted out of its seat upwards through the front chamber. A service panel in a wall would be
no service panel at all, because the air of the two chambers then leaks along the edge of that
baffle and short-circuits the bandpass.

This module also draws the box: `cabinet` gives the sizes,
`design_panels` the boards with the holes that are cut in them, `cut_list` the rows for the saw
and `cabinet_drawing` the sheet for the laser, while `cabinet_manifolds` and `driver_solids`
give the solids of the 3D model - all of them in the same shape `speaker_box` uses, so the dialog
can take them as they are.
"""
from __future__ import annotations

import math

import manifold3d as mf
import numpy as np

from . import boxgen
from . import speaker_bandpass as bp
from . import speaker_box as sb
from .i18n import tr
from .speaker_drivers import Driver, holes_note
from .speaker_horn import SERVICE_SCREW_D
from .vector2d import Drawing, default_layer_names

#: the panel of the box the mouth of the port of a chamber is cut in
PORT_PANEL = {"front": "lid", "rear": "bottom"}

#: mm, the greatest distance two screws in the edge of the lid may be apart; the lid is the
#: service panel of the box and is screwed down on a gasket, so it is held all round its edge
SCREW_SPACING = 150.0
#: mm, the least height a folded slot may have: a slot that is thinner than this is not worth
#: sawing and is better built as a round tube
SLOT_MIN = 12.0


def _bore(driver: Driver) -> float:
    """mm, the hole the driver sits in; a driver without a cutout is sized by its frame."""
    cutout = float(driver.cutout or 0.0)
    return cutout if cutout > 0.0 else max(0.0, float(driver.frame or 0.0))


def _body(driver: Driver) -> float:
    """mm, the widest part of a driver that stands in the box: its frame or the hole it sits in.
    Nothing wider than this hangs down into the rear chamber."""
    return max(_bore(driver), float(driver.frame or 0.0))


def _footprint(driver: Driver) -> float:
    """mm, what one driver takes of the inner baffle: its frame, its hole or its bolt circle."""
    circle = float(driver.bolt_circle or 0.0)
    return max(_body(driver),
               circle + float(driver.bolt_d or 0.0) if circle > 0.0 else 0.0)


def _seat_axes(cab: dict) -> list:
    """mm, the centres of the seats in the plane of the inner baffle: one per driver of the
    group, side by side across the width with `BAFFLE_MARGIN` of board between them."""
    step = _footprint(cab["design"].driver) + sb.BAFFLE_MARGIN
    half = 0.5 * cab["inner"][0]
    return [half + (i - 0.5 * (cab["count"] - 1)) * step for i in range(cab["count"])]


def duct_litres(area: float, count: int, length_mm: float) -> float:
    """litres, the air a port of `count` ducts takes out of its chamber.

    A duct of one square metre, one millimetre long, is a litre: m2 times millimetres is it.
    """
    return max(0.0, float(area)) * max(1, int(count)) * max(0.0, float(length_mm))


def cabinet(design) -> dict:
    """The two chambers of the box and the ports in them, from an aligned design.

    The inner width is what the seats of the group need: every driver of `count` takes its
    frame, hole or bolt circle, with `BAFFLE_MARGIN` of board between two of them and the same
    margin to the walls. The inner depth is the mounting depth of the driver with
    `DRIVER_CLEAR` behind it, never less than what one driver takes of the baffle with its
    margin, because it is the row of seats that makes a group a wider box and never a deeper
    one. Both chambers then follow from their own volume, since their height is what is left
    over: the gross volume of a chamber is its net volume plus the
    driver in the rear one and the ducts of the ports in theirs, and the height is that volume
    over the floor of the box. The length of a port is the `lphys` of `speaker_bandpass.duct`:
    that already leaves both end corrections out - 0.85 x the radius at the flanged mouth in the
    wall, 0.61 x the radius at the free end in the chamber - so it is the tube to build. A port
    fits when it stands in its chamber with one diameter of free air under the baffle, so that
    its inner end is not choked by it; the tube of the rear chamber has more to stand clear of,
    because the magnet of every driver hangs in that chamber, see `_rear_mouths`.
    """
    d = bp.rules(design)
    kind = "6th" if d.kind == "6th" else "4th"      # anything that is not a 6th is a 4th here
    t = sb.THICKNESS
    drv = d.driver
    count = max(1, int(d.count))
    # the box is as wide as the seats of the group are, so a group never has to be laid out
    # twice to know how big its cabinet is
    width = count * _footprint(drv) + (count + 1) * sb.BAFFLE_MARGIN
    # the driver stands behind the baffle with DRIVER_CLEAR to work in, but a driver that is
    # deeper than it is wide still needs a baffle its hole fits on, so the floor never gets
    # smaller than that hole - and no wall has to hold an opening, because the drivers of this
    # box go out through the lid. A group makes the box wider, never deeper: what the floor
    # is sized by is one driver and the room behind it, not every seat of the group
    depth = max(_footprint(drv) + 2.0 * sb.BAFFLE_MARGIN,
                max(0.0, float(drv.depth or 0.0)) + sb.DRIVER_CLEAR)
    per_mm = width * depth * 1e-6                   # litre per millimetre of chamber height
    ducts = [(d.vf, d.fb, d.af, d.nf, "front"), (d.vr, d.fr, d.ar, d.nr, "rear")]
    ducts = [x for x in ducts if x[4] == "front" or kind == "6th"]
    # the baffle holds every driver of the group, but the magnet of every one of them stands in
    # the rear chamber, because that is the chamber the group works against
    gross = {"front": d.vf, "rear": d.vr + drv.volume_displaced * count}
    tubes = {}
    for volume, tuning, area, count_, side in ducts:
        tubes[side] = bp.duct(volume, tuning, area, count_, d.qp)
        gross[side] += duct_litres(area, count_, tubes[side]["lphys"] * 1000.0)
    # whole millimetres for the saw: a chamber that is rounded up is a little bigger than the
    # alignment asked for, which is what a box of MDF on a panel saw always is
    heights = {side: math.ceil(vol / per_mm) for side, vol in gross.items()}
    ports = []
    for side, tube in tubes.items():
        diameter = 2000.0 * tube["r_eq"]            # mm, of the round tube of the same area
        length = tube["lphys"] * 1000.0
        ports.append({"chamber": side, "area": tube["area"], "count": tube["count"],
                      "diameter": diameter, "length": length,
                      "fits": length < heights[side] - diameter, "magnet": False})
    inner = (width, depth, heights["rear"] + t + heights["front"])
    cab = {"kind": kind, "design": d, "thickness": t, "count": count,
           "outer": (width + 2.0 * t, depth + 2.0 * t, inner[2] + 2.0 * t),
           "inner": inner, "rear_h": heights["rear"], "front_h": heights["front"],
           "baffle_z": t + heights["rear"], "ports": ports}
    for port in cab["ports"]:
        _apply_port_shape(cab, port)
        if port["chamber"] == "rear":
            _rear_mouths(cab, port)
        else:
            _front_mouths(cab, port)
    return cab


def _apply_port_shape(cab: dict, port: dict) -> None:
    """Make every port a slot when the chamber wall is wide enough to hold it as one.

    A slot is the mouth a wooden cabinet cuts most easily: it lies against the wall of its own
    chamber, is as wide as the chamber is between the margins, and is only as high as the area
    of the port divided by that width. A round tube is kept when that strip would be narrower
    than the tube itself: a slot narrower than the round mouth of the same area is all sawing
    and no room for the air.
    """
    one = max(1, int(port["count"]))
    area_mm2 = max(0.0, float(port["area"])) * one * 1e6
    dia = max(0.0, float(port["diameter"]))
    wide = max(0.0, float(cab["inner"][0]) - 2.0 * sb.BAFFLE_MARGIN)
    high = area_mm2 / wide if area_mm2 > 0.0 and wide > 0.0 else 0.0
    if SLOT_MIN <= high <= max(sb.BAFFLE_MARGIN,
                               float(cab["inner"][1]) - 2.0 * sb.BAFFLE_MARGIN):
        port.update(kind="slot", width=wide, height=high)
    else:
        port.update(kind="round", width=dia, height=dia)


def _slot_legs(cab: dict, high: float, v0: float, direction: int) -> int:
    """How many legs of a slot of `high` millimetres fit from the first leg on `v0`."""
    t = float(cab["thickness"])
    deep = float(cab["inner"][1])
    edge = (v0 - 0.5 * high) if direction > 0 else (v0 + 0.5 * high)
    wall = t + deep - sb.BAFFLE_MARGIN if direction > 0 else t + sb.BAFFLE_MARGIN
    space = wall - edge if direction > 0 else edge - wall
    if space < high:
        return 0
    return max(1, int((space + t) // (high + t)))


def _slot_layout(cab: dict, port: dict, avoid_seats: bool) -> None:
    """Choose the line of the first leg of a slot and the direction its legs spread in.

    The mouth itself is placed with the margin the panel wants, but a slot that folds needs the
    depth of the chamber behind it. It starts at one wall when that wall has room for all its
    legs, and otherwise looks to the middle for the side with the most place. A rear mouth that
    stands beside the seats is preferred, because a slot under a driver loses the magnet height
    from every one of its legs.
    """
    t, deep = float(cab["thickness"]), float(cab["inner"][1])
    high = max(1.0, float(port["height"]))
    wide_outer, high_outer = cab["outer"][0], cab["outer"][1]
    places = ((t + sb.BAFFLE_MARGIN + 0.5 * high, 1),
              (t + deep - sb.BAFFLE_MARGIN - 0.5 * high, -1),
              (t + 0.5 * deep, 0))
    clear_options, placed_options = [], []
    for order, (v0, forced) in enumerate(places):
        port["u0"] = 0.5 * wide_outer
        port["v0"] = v0
        if not sb._fits(_port_holes(port, wide_outer, high_outer), sb.BAFFLE_MARGIN,
                        sb.BAFFLE_MARGIN, wide_outer - sb.BAFFLE_MARGIN,
                        high_outer - sb.BAFFLE_MARGIN):
            continue
        directions = (forced,) if forced else (1, -1)
        for direction in directions:
            legs = _slot_legs(cab, high, v0, direction)
            if legs <= 0:
                continue
            magnet = avoid_seats and _mouth_stands_under(cab, port, v0, direction, legs)
            option = (not magnet, legs, -order, v0, direction, magnet)
            (clear_options if not magnet else placed_options).append(option)
    option = max(clear_options or placed_options, default=None)
    if option is None:
        port["u0"] = 0.5 * wide_outer
        port["v0"] = 0.5 * high_outer
        port["dir"] = 1
        port["legs"] = 1
        # no wall had room for this mouth, so it stands in the middle, under the seats
        port["magnet"] = bool(avoid_seats)
    else:
        _clear, legs, _order, v0, direction, magnet = option
        port["u0"] = 0.5 * wide_outer
        port["v0"] = v0
        port["dir"] = direction
        port["legs"] = legs
        if avoid_seats:
            port["magnet"] = magnet
    if not avoid_seats:
        port["magnet"] = False


def _mouth_stands_under(cab: dict, port: dict, v0: float, direction: int, legs: int) -> bool:
    """Whether a slot of `legs` legs starting on the line `v0` touches the body of one of the
    drivers above it.

    Not the mouth alone: every leg and the board between two of them lie in one strip of the box,
    so the whole strip has to stay clear of the magnet. A strip that crosses one of the seats
    loses the height the magnet hangs in - see `_port_room`.
    """
    if float(cab["design"].driver.depth or 0.0) <= 0.0:
        return False
    t, wide_inner, deep_inner = cab["thickness"], cab["inner"][0], cab["inner"][1]
    high = max(1.0, float(port.get("height", 0.0)))
    step = (high + t) * (1 if int(direction) >= 0 else -1)
    last = float(v0) + (max(1, int(legs)) - 1) * step
    x0, x1 = t + sb.BAFFLE_MARGIN, t + wide_inner - sb.BAFFLE_MARGIN
    y0, y1 = min(v0, last) - 0.5 * high, max(v0, last) + 0.5 * high
    radius = 0.5 * _body(cab["design"].driver)
    if radius <= 0.0:
        return False
    for cx in _seat_axes(cab):
        sx, sy = t + cx, t + 0.5 * deep_inner
        nx = min(max(sx, x0), x1)
        ny = min(max(sy, y0), y1)
        if math.hypot(sx - nx, sy - ny) < radius:
            return True
    return False


def _port_room(cab: dict, port: dict, chamber_h: float) -> tuple:
    """(run, room), the millimetres a port has in its chamber: straight, and with its fold.

    A straight round tube stands in the chamber with one diameter of free air below it, so the
    baffle does not choke its inner end; a rear tube under a driver has the magnet to stand
    clear of first. A slot is a duct with several legs, all as wide as the mouth and as deep as
    the chamber is high. Each leg needs its own strip against the wall, with the board that
    keeps it apart from its neighbour between them; every place where two legs turn into one
    another takes the height of the slot and that board again.
    """
    depth = max(0.0, float(cab["design"].driver.depth or 0.0))
    if port.get("kind") == "slot":
        clear = sb.PREVIEW_FRAME + (depth if port.get("magnet") else 0.0)
        t = float(cab["thickness"])
        high = float(port["height"])
        run = max(0.0, float(chamber_h) - clear)
        if "legs" not in port:
            free = max(0.0, float(cab["inner"][1]) - 2.0 * sb.BAFFLE_MARGIN)
            port["legs"] = max(1, int((free + t) // (high + t))) if high > 0.0 else 1
        legs = max(1, int(port["legs"]))
        if run <= high:
            port["legs"] = 1
            return run, max(0.0, run)
        port["legs"] = legs
        return run, max(0.0, legs * run + max(0, legs - 1) * (high + t))
    if port.get("magnet"):
        room = chamber_h - depth - 0.5 * float(port["diameter"])
    else:
        room = chamber_h - float(port["diameter"])
    return room, max(0.0, room)


def _slot_used(cab: dict, port: dict) -> int:
    """How many legs of a folded slot a port of `length` really needs."""
    length = max(0.0, float(port.get("length", 0.0)))
    if length <= 0.0 or port.get("kind") != "slot":
        return 0
    legs = max(1, int(port.get("legs", 1)))
    if length >= float(port.get("room", 0.0)) - 1e-9:
        return legs
    run = float(port.get("run", 0.0))
    turn = max(0.0, float(port.get("height", 0.0))) + float(cab["thickness"])
    step = run + turn
    if step <= 0.0:
        return 1
    return max(1, min(legs, math.ceil((length + turn) / step - 1e-9)))


def _fit_port(cab: dict, port: dict) -> None:
    """Put `run` and `room` on a port and say whether its tube fits in the chamber."""
    chamber_h = cab["rear_h"] if port["chamber"] == "rear" else cab["front_h"]
    run, room = _port_room(cab, port, chamber_h)
    port["run"] = run
    port["room"] = room
    port.setdefault("legs", 1)
    port["used"] = _slot_used(cab, port)
    port["fits"] = port["length"] <= 1e-6 or port["length"] < room


def _front_mouths(cab: dict, port: dict) -> None:
    """Put the mouth of a front port in the lid, and say how much room its tube has."""
    wide, high = cab["outer"][0], cab["outer"][1]
    port["magnet"] = False
    if port.get("kind") == "slot":
        _slot_layout(cab, port, False)
    else:
        port["u0"] = 0.5 * wide
    _fit_port(cab, port)


def _port_axes(port: dict, wide: float, high: float) -> list:
    """mm, the centres of the mouths of one port in the plane of a panel of `wide` x `high`.

    Two ports of a chamber are placed side by side with a `BAFFLE_MARGIN` of board between
    them, so that their holes never run into one another and become one slit. A slot is one
    mouth, no matter how many round tubes of the same area would have been needed. That row lies
    in the middle of the panel unless the port was given a place of its own, as the rear one is
    when it may not stand under a driver - see `_rear_mouths`.
    """
    if port.get("kind") == "slot":
        return [(port.get("u0", 0.5 * wide), port.get("v0", 0.5 * high))]
    n = max(1, int(port["count"]))
    step = port["diameter"] + 2.0 * sb.BAFFLE_MARGIN
    start = port.get("u0", 0.5 * wide) - 0.5 * (n - 1) * step
    return [(start + i * step, port.get("v0", 0.5 * high)) for i in range(n)]


def _port_holes(port: dict, wide: float, high: float) -> list:
    """The loops of the mouths of one port, centred in a panel of `wide` x `high` millimetres."""
    if port.get("kind") == "slot":
        return [sb._rect_loop(cx, cy, max(1.0, float(port["width"])),
                              max(1.0, float(port["height"])))
                for cx, cy in _port_axes(port, wide, high)]
    return [sb._circle(cx, cy, max(1.0, port["diameter"]))
            for cx, cy in _port_axes(port, wide, high)]


def _stands_under(axes: list, seats: list, radius: float) -> bool:
    """Whether the axis of one of the mouths lies within `radius` of the axis of a seat."""
    return radius > 0.0 and any(math.hypot(ax - sx, ay - sy) < radius
                                for ax, ay in axes for sx, sy in seats)


def _rear_mouths(cab: dict, port: dict) -> None:
    """Put the mouths of the rear port where they stand and say whether the tube fits.

    The magnet of every driver hangs in this chamber, so a tube that stands under a seat may
    only rise as high as the bottom of that magnet: the height of the chamber less the mounting
    depth of the driver, less half the diameter of a round tube, because two round things that
    stand over one another still meet at the side. A slot has no diameter there, but it has a
    height of its own; it is moved to a wall when that wall is clear of the seats, and only
    then may it use the whole chamber. A tube that stands beside the seats has only the chamber
    to fit in. So the row of mouths goes to the strip beside the seats when the middle stands
    under one and the board is wide enough to hold them there; when neither helps, the mouths
    stay in the middle and `fits` says no, which is what `warnings` tells the user.
    """
    t, drv = cab["thickness"], cab["design"].driver
    wide, high = cab["outer"][0], cab["outer"][1]     # the bottom owns the whole footprint
    seats = [(t + cx, t + 0.5 * cab["inner"][1]) for cx in _seat_axes(cab)]
    radius = 0.5 * _body(drv)
    if port.get("kind") == "slot":
        _slot_layout(cab, port, True)
        _fit_port(cab, port)
        return
    span = 0.5 * (max(1, int(port["count"])) - 1)
    span *= port["diameter"] + 2.0 * sb.BAFFLE_MARGIN
    edge = sb.BAFFLE_MARGIN + 0.5 * port["diameter"]
    best = 0.5 * wide
    for u0 in (0.5 * wide, edge + span, wide - edge - span):
        port["u0"] = u0
        if not sb._fits(_port_holes(port, wide, high), sb.BAFFLE_MARGIN, sb.BAFFLE_MARGIN,
                        wide - sb.BAFFLE_MARGIN, high - sb.BAFFLE_MARGIN):
            continue
        if not _stands_under(_port_axes(port, wide, high), seats, radius):
            best = u0
            break
    port["u0"] = best
    port["magnet"] = _stands_under(_port_axes(port, wide, high), seats, radius)
    _fit_port(cab, port)


def _slot_z_base(cab: dict, port: dict) -> float:
    """mm, the z of the wall the first leg of a folded slot starts from."""
    return float(cab["thickness"]) if port.get("chamber") == "rear" else (
        float(cab["thickness"]) + float(cab["inner"][2]))


def _slot_band(cab: dict, port: dict) -> tuple:
    """mm, the (z_low, z_high) of the band a folded slot runs in: the part of its chamber the
    legs keep to, measured from the wall its mouth is cut in and away from it. The turns and the
    dividers that make them lie inside that band, so that nothing of the slot reaches through
    the baffle or through the magnet of a driver."""
    base = _slot_z_base(cab, port)
    run = max(0.0, float(port.get("run", 0.0)))
    if port.get("chamber") == "rear":
        return base, base + run
    return base - run, base


def _slot_centres(cab: dict, port: dict) -> list:
    """mm, the centres of the legs of a folded slot in the depth of the chamber."""
    t, high = float(cab["thickness"]), max(0.0, float(port.get("height", 0.0)))
    v0 = float(port.get("v0", t + 0.5 * float(cab["inner"][1])))
    direction = 1 if int(port.get("dir", 1)) >= 0 else -1
    used = max(0, int(port.get("used", 0)))
    step = high + t
    return [float(v0) + direction * i * step for i in range(used)]


def _slot_turns(cab: dict, port: dict) -> list:
    """(y, z, opens high), the centre of every turn between two legs of a folded slot."""
    t = float(cab["thickness"])
    high = max(0.0, float(port.get("height", 0.0)))
    run = max(0.0, float(port.get("run", 0.0)))
    if port.get("kind") != "slot" or run <= high:
        return []
    used = max(0, int(port.get("used", 0)))
    z_low, z_high = _slot_band(cab, port)
    ys = _slot_centres(cab, port)
    turns = []
    for i in range(max(0, used - 1)):
        opens_high = ((port["chamber"] == "rear" and i % 2 == 0)
                      or (port["chamber"] == "front" and i % 2 == 1))
        turns.append((0.5 * (ys[i] + ys[i + 1]),
                      z_high - 0.5 * high if opens_high else z_low + 0.5 * high,
                      opens_high))
    return turns


def _slot_boards(cab: dict, port: dict) -> list:
    """The dividers that turn a folded slot, as panels ready for the saw."""
    if port.get("kind") != "slot" or int(port.get("used", 0)) < 2:
        return []
    t, bw = float(cab["thickness"]), float(cab["inner"][0])
    high = max(0.0, float(port.get("height", 0.0)))
    run = max(0.0, float(port.get("run", 0.0)))
    board_len = run - high
    if board_len <= 1e-9:
        return []
    z_low, z_high = _slot_band(cab, port)
    out = []
    for n, (cy, _cz, opens_high) in enumerate(_slot_turns(cab, port), 1):
        # the board stands against the closed end of the band and reaches as far as the bend it
        # turns under, so that the air has no way round it but over that bend
        base = z_low if opens_high else z_high - board_len
        chamber = tr("front chamber") if port["chamber"] == "front" else tr("rear chamber")
        label = str(tr("Port divider {n} of the {chamber}").format(n=n, chamber=chamber))
        panel = sb._rect_panel(label, bw, board_len, boxgen.X, boxgen.Z, -boxgen.Y,
                               (t, cy + 0.5 * t, base), t)
        out.append({"panel": panel, "holes": [], "name": f"{port['chamber']} port divider {n}",
                    "label": label, "note": str(tr("folded port divider")), "fits": True})
    return out


def _slot_path(cab: dict, port: dict) -> list:
    """(centre, size) of every piece of the air path of a folded slot, for the 3D preview.

    The path is the centre line of the duct: one leg runs across the height of the chamber, a
    turn of one slot height crosses to the next leg, and so on. A port that does not fit keeps
    running past the end of its chamber in the direction of its last leg; that is what the model
    has to show, because hiding the overshoot would hide the very thing the user has to fix.
    """
    if port.get("kind") != "slot" or max(0.0, float(port.get("length", 0.0))) <= 1e-9:
        return []
    t = float(cab["thickness"])
    high = max(0.0, float(port.get("height", 0.0)))
    wide = max(0.0, float(port.get("width", 0.0)))
    run = max(0.0, float(port.get("run", 0.0)))
    turn = high + t
    used = max(1, int(port.get("used", port.get("legs", 1))))
    first = 1 if port["chamber"] == "rear" else -1
    z_base = _slot_z_base(cab, port)
    ys = _slot_centres(cab, dict(port, used=used))
    z_low, z_high = _slot_band(cab, port)
    x = float(port.get("u0", t + 0.5 * float(cab["inner"][0])))
    boxes, remaining, pos = [], max(0.0, float(port["length"])), z_base
    for i in range(used):
        direction = first if i % 2 == 0 else -first
        leg_len = remaining if i + 1 >= used else min(run, remaining)
        end = pos + direction * max(0.0, leg_len)
        if leg_len > 1e-9:
            boxes.append(((x, ys[i], 0.5 * (pos + end)),
                          (wide, high, abs(end - pos))))
        remaining -= max(0.0, leg_len)
        pos = end
        if remaining <= 1e-9 or i + 1 >= used:
            break
        turn_len = min(turn, remaining)
        opens_high = ((port["chamber"] == "rear" and i % 2 == 0)
                      or (port["chamber"] == "front" and i % 2 == 1))
        cz = z_high - 0.5 * high if opens_high else z_low + 0.5 * high
        y_dir = 1 if int(port.get("dir", 1)) >= 0 else -1
        boxes.append(((x, ys[i] + 0.5 * y_dir * turn_len, cz),
                      (wide, turn_len, high)))
        remaining -= turn_len
    return boxes


def _seat_holes(cab: dict) -> list:
    """The loops of the inner baffle: one seat with its bolt holes per driver of the group."""
    drv = cab["design"].driver
    bore = _bore(drv)
    if bore <= 0.0:
        return []
    seat = max(1.0, bore + sb.CUT_CLEAR)
    circle = float(drv.bolt_circle or 0.0)
    bolts = max(0, int(drv.bolts)) if circle > 0.0 else 0
    hole = max(1.0, float(drv.bolt_d or 0.0) + sb.BOLT_CLEAR)
    deep = 0.5 * cab["inner"][1]
    loops = []
    for cx in _seat_axes(cab):
        loops.append(sb._circle(cx, deep, seat))
        for i in range(bolts):
            a = 2.0 * math.pi * (i + 0.5) / bolts
            loops.append(sb._circle(cx + 0.5 * circle * math.cos(a),
                                    deep + 0.5 * circle * math.sin(a), hole))
    return loops


def _edge_screws(wide: float, high: float, t: float) -> list:
    """mm, the centres of the screws that hold a board of `wide` x `high` on the walls under it.

    They lie on the line `0.5 * t` inside the outer edge, which is the middle of the wall they
    are screwed into, at most `SCREW_SPACING` apart and at least two on every side, so that the
    gasket between the board and the walls is pressed down all round it.
    """
    inset = 0.5 * t

    def along(length: float) -> list:
        span = length - 2.0 * inset
        if span <= 0.0:
            return [0.5 * length]
        # one screw on every end of the span and one in between every `SCREW_SPACING` of it
        n = max(2, int(math.ceil(span / SCREW_SPACING)) + 1)
        return [inset + span * i / (n - 1) for i in range(n)]

    pts = [(u, v) for v in along(high) for u in (inset, wide - inset)]
    pts += [(u, v) for u in along(wide) for v in (inset, high - inset)]
    # a corner belongs to two sides and is screwed only once, nor are two screws ever drilled
    # in one place on a board that is smaller than the spacing of them
    hole = SERVICE_SCREW_D + sb.BOLT_CLEAR
    return [p for i, p in enumerate(pts)
            if all(abs(p[0] - q[0]) + abs(p[1] - q[1]) > hole for q in pts[:i])]


def _screw_holes(cab: dict) -> list:
    """The loops of the screws that hold the lid down on every wall, in the plane of the lid."""
    return [sb._circle(cx, cy, SERVICE_SCREW_D + sb.BOLT_CLEAR)
            for cx, cy in _edge_screws(cab["outer"][0], cab["outer"][1], cab["thickness"])]


def panel_holes(cab: dict) -> dict:
    """What is cut in every board, in the plane of that board, with a note for the saw.

    The inner baffle carries the seat of every driver of the group with its bolt holes, the lid
    the mouth of the port of the front chamber and, for a 6th order, the bottom the mouth of the
    rear one. The lid is the service panel of the box and so carries the screws that hold it down
    on the walls; no wall has a hole of its own, because an opening in the wall of one chamber
    opens the two of them on one another, along the edge of the baffle. A hole in a wall stays
    `BAFFLE_MARGIN` inside the board, so that none of them cuts into a butt joint; the inner
    baffle is glued all round its edge and is clamped between the walls, so there it is enough
    that a hole stays on the board.
    """
    bw, bd, _bh = cab["inner"]
    wide, high = cab["outer"][0], cab["outer"][1]
    out = {key: {"loops": [], "note": "", "fits": True}
           for key in list(sb.PANELS) + ["baffle"]}
    drv = cab["design"].driver
    loops = _seat_holes(cab)
    if loops:
        seat = _bore(drv) + sb.CUT_CLEAR
        if cab["count"] == 1:
            note = tr("driver seat Ø {d} mm").format(d=round(seat))
        else:
            note = tr("{n} driver seats Ø {d} mm").format(n=cab["count"], d=round(seat))
        out["baffle"] = {"loops": loops, "fits": sb._fits(loops, 0.0, 0.0, bw, bd),
                         "note": note}
    for port in cab["ports"]:
        key = PORT_PANEL[port["chamber"]]
        loops = _port_holes(port, wide, high)
        out[key]["loops"] = loops
        out[key]["note"] = tr("port mouth {a} mm2").format(a=round(port["area"] * 1e6))
        out[key]["fits"] = sb._fits(loops, sb.BAFFLE_MARGIN, sb.BAFFLE_MARGIN,
                                    wide - sb.BAFFLE_MARGIN, high - sb.BAFFLE_MARGIN)
    screws = _screw_holes(cab)
    out["lid"]["loops"] = list(out["lid"]["loops"]) + screws
    gasket = tr("service panel: screw it down on a gasket, never glue it")
    out["lid"]["note"] = "; ".join(q for q in (out["lid"]["note"], gasket) if q)
    out["lid"]["fits"] = out["lid"]["fits"] and sb._fits(screws, 0.0, 0.0, wide, high)
    return out


def design_panels(design) -> list:
    """The boards of the box with the holes that are cut in them.

    Six walls with butt joints - `speaker_box.butt_panels` on the inner size of the box - and the
    inner baffle between them, lying flat at `baffle_z`. The lid of those six is the service
    panel of the box. Every item is `{"panel": the Panel, "holes": the loops
    in its plane, "name", "label", "note", "fits"}`, the same shape `speaker_box.design_panels`
    returns; `fits` says whether the holes really stay on the board with their margin.
    """
    cab = cabinet(design)
    bw, bd, bh = cab["inner"]
    t = cab["thickness"]
    holes = panel_holes(cab)
    items = [{"panel": panel, "holes": holes[key]["loops"], "name": key,
              "label": str(boxgen.PANEL_LABELS[key]), "note": holes[key]["note"],
              "fits": holes[key]["fits"]}
             for key, panel in zip(sb.PANELS, sb.butt_panels(bw, bd, bh, t))]
    baffle = sb._rect_panel(str(tr("Inner baffle")), bw, bd, boxgen.X, boxgen.Y, boxgen.Z,
                            (t, t, cab["baffle_z"]), t)
    items.append({"panel": baffle, "holes": holes["baffle"]["loops"], "name": "baffle",
                  "label": str(baffle.name), "note": holes["baffle"]["note"],
                  "fits": holes["baffle"]["fits"]})
    for port in cab["ports"]:
        items.extend(_slot_boards(cab, port))
    return items


def cut_list(design) -> list:
    """The rows for the saw: the name of the board, its size over the butt joints, the
    thickness, how many and what is cut in it."""
    rows = []
    for item in design_panels(design):
        pts = np.asarray(item["panel"].points, dtype=float)
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        rows.append({"name": item["label"], "width": math.ceil(float(hi[0] - lo[0])),
                     "height": math.ceil(float(hi[1] - lo[1])),
                     "thickness": item["panel"].thickness, "qty": 1, "note": item["note"]})
    return rows


def cabinet_manifolds(design) -> list:
    """The boards of the box as manifold3d solids, every hole cut clean through.

    The holes are cut where the board itself lies, so one that hangs over the edge of its
    board - a port mouth in a box that is too small for it - takes board away instead of
    adding air outside the outline of the panel.
    """
    out = []
    for it in design_panels(design):
        panel = it["panel"]
        board = mf.CrossSection([sb._orient(panel.points, True)], mf.FillRule.NonZero)
        solid = board.extrude(float(panel.thickness))
        cuts = [mf.CrossSection([sb._orient(q, False)], mf.FillRule.NonZero)
                .extrude(float(panel.thickness)) for q in it["holes"]]
        if cuts:
            solid = solid - mf.Manifold.batch_boolean(cuts, mf.OpType.Add)
        out.append(solid.transform(np.ascontiguousarray(panel.matrix()[:3], dtype=np.float64)))
    return out


def _port_solid(diameter: float, length: float) -> mf.Manifold:
    """The tube of a port as it stands in the box: a wall of `PORT_WALL` round the bore, lying
    along +Z with its flange face on the origin."""
    segments = sb._preview_segments(diameter)
    outer = mf.Manifold.cylinder(length, 0.5 * diameter + sb.PORT_WALL,
                                 0.5 * diameter + sb.PORT_WALL, segments)
    bore = mf.Manifold.cylinder(length, 0.5 * diameter, 0.5 * diameter, segments)
    return outer - bore


def _slot_solid(cab: dict, port: dict) -> mf.Manifold:
    """The air path of a folded slot as one dummy volume for the 3D preview."""
    boxes = []
    for centre, size in _slot_path(cab, port):
        if min(size) <= 1e-9:
            continue
        lo = np.asarray(centre, dtype=float) - 0.5 * np.asarray(size, dtype=float)
        boxes.append(mf.Manifold.cube(tuple(float(q) for q in size)).translate(tuple(lo)))
    if not boxes:
        return mf.Manifold()
    return boxes[0] if len(boxes) == 1 else mf.Manifold.batch_boolean(boxes, mf.OpType.Add)


def driver_solids(design) -> list:
    """The drivers and the ports of the box as volumes in the space of the model.

    These are dummies for the 3D preview, not parts to cut. Every driver of the group is one
    barrel of the diameter of its seat, standing through the inner baffle with
    `PREVIEW_FRAME` of frame above it and its mounting depth below it, so that the magnet of
    every driver indeed stands in the rear chamber. Every port is the tube it is built from,
    with its flange on the wall its mouth is cut in and its full length away from it: a tube
    that does not fit is shown as the tube the saw would have to make, because that is what the
    user has to see - `fits` of that port and `warnings` say that it does not fit, and shortening
    the tube here would only hide a clash with the magnet of a driver.
    """
    cab = cabinet(design)
    t = cab["thickness"]
    drv = cab["design"].driver
    depth = max(0.0, float(drv.depth or 0.0))
    out = []
    barrel = _bore(drv)
    if barrel > 0.0:
        barrel = max(1.0, barrel)
        segments = sb._preview_segments(barrel)
        top = cab["baffle_z"] + t                      # the face the drivers are screwed on
        for i, cx in enumerate(_seat_axes(cab), 1):
            name = tr("Woofer") if cab["count"] == 1 else tr("Woofer {n}").format(n=i)
            solid = mf.Manifold.cylinder(depth + sb.PREVIEW_FRAME, 0.5 * barrel, 0.5 * barrel,
                                         segments)
            out.append((name, solid.translate((t + cx, t + 0.5 * cab["inner"][1],
                                               top - depth))))
    tubes = [port for port in cab["ports"] if port["length"] > 0.0]
    total = sum(1 if port.get("kind") == "slot" else max(1, int(port["count"]))
                for port in tubes)
    index = 0
    for port in tubes:
        if port.get("kind") == "slot":
            index += 1
            name = tr("Port duct") if total == 1 else tr("Port duct {n}").format(n=index)
            solid = _slot_solid(cab, port)
            if solid.volume() > 0.0:
                out.append((name, solid))
            continue
        length = port["length"]
        if port["chamber"] == "rear":
            base = t                                   # the tube stands up from the bottom
        else:
            base = t + cab["inner"][2] - length        # and hangs down from the lid
        for cx, cy in _port_axes(port, cab["inner"][0] + 2.0 * t, cab["inner"][1] + 2.0 * t):
            index += 1
            name = tr("Port tube") if total == 1 else tr("Port tube {n}").format(n=index)
            out.append((name, _port_solid(port["diameter"], length).translate((cx, cy, base))))
    return out


def cabinet_drawing(design, layer: str = None, label_layer: str = None,
                    labels: bool = True, gap: float = 2.0) -> Drawing:
    """The boards of this box on a drawing, each with its holes, as `speaker_box` draws it.

    Every hole is added on the same cut layer and with the same source number as the outline of
    its board, so arranging or moving a board takes its holes along; the inner baffle is a board
    of its own and gets a place on the sheet like the walls do.
    """
    layer = layer or default_layer_names("cut")[0]
    if label_layer is None:
        label_layer = default_layer_names("engrave")[0]
    dr = Drawing()
    dr.ensure_layer(layer, "#ff0000", "cut")
    if labels and label_layer:
        dr.ensure_layer(label_layer, "#0000ff", "engrave")
    x = 0.0
    for i, it in enumerate(design_panels(design)):
        src = i + 1
        pts = np.asarray(it["panel"].points, dtype=float)
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        off = np.array([x - float(lo[0]), -float(lo[1])], dtype=float)
        dr.add_path(pts + off, closed=True, layer=layer, filled=True, src=src)
        for q in it["holes"]:
            dr.add_path(np.asarray(q, dtype=float) + off, closed=True, layer=layer,
                        filled=False, src=src)
        if labels and label_layer:
            for loop in boxgen.label_loops(it["panel"], 4.0):
                dr.add_path(loop + off, closed=True, layer=label_layer, filled=True, src=src)
        x += float(hi[0] - lo[0]) + max(0.0, float(gap))
    return dr


def warnings(design) -> list:
    """What is wrong with this box, as sentences for the dialog."""
    cab = cabinet(design)
    out = []
    for port in cab["ports"]:
        if port["fits"]:
            continue
        height = cab["rear_h"] if port["chamber"] == "rear" else cab["front_h"]
        chamber = tr("front chamber") if port["chamber"] == "front" else tr("rear chamber")
        if port["magnet"]:
            # the tube stands under a driver, so it is the magnet that it may not rise through
            text = tr("The port of the {chamber} is {l} mm long, but that chamber is only "
                      "{h} mm high and the magnet of the driver hangs {d} mm deep in it: tune "
                      "that chamber higher or make the port narrower.")
            out.append(text.format(chamber=chamber, l=round(port["length"]), h=round(height),
                                   d=round(cab["design"].driver.depth or 0.0)))
        else:
            text = tr("The port of the {chamber} is {l} mm long, but that chamber is only "
                      "{h} mm high: tune that chamber higher or make the port narrower.")
            out.append(text.format(chamber=chamber, l=round(port["length"]), h=round(height)))
    drv = cab["design"].driver
    if _bore(drv) > 0.0 and cab["front_h"] < float(drv.depth or 0.0) + sb.PREVIEW_FRAME:
        text = tr("The front chamber is only {h} mm high, but this driver is {d} mm deep: it "
                  "cannot be lifted out of its seat through the lid, so make the front chamber "
                  "higher.")
        out.append(text.format(h=round(cab["front_h"]), d=round(drv.depth or 0.0)))
    if holes_note(cab["design"].driver):
        out.append(holes_note(cab["design"].driver))
    bad = [item["label"] for item in design_panels(design) if not item["fits"]]
    if bad:
        text = tr("The holes of {panels} do not fit with {m} mm of margin: this cabinet is too "
                  "small for this driver and port.")
        out.append(text.format(panels=", ".join(bad), m=sb.BAFFLE_MARGIN))
    return out
