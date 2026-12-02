"""The boards of a bandpass cabinet: its sizes, its panels and its cut list.

Only the 4th and the 6th order are built here; the horn-mouth box has a mouth of its own and
comes later. The box is one cabinet divided by a horizontal inner baffle: the rear chamber
lies below it with the magnet of the driver standing in it, the front chamber above it with
its port in the lid. A chamber is never the net volume of the alignment, because the driver
and the ducts of the ports take air out of it, so every one of them is built gross: the net
volume plus what stands in it.

Sizes are millimetres and litres, as everywhere in Volura; the area of a port is m2 of **one**
of them. The baffle holds one driver - how a group of them is laid out is for the dialog to
decide. Nothing here draws a solid: `cabinet` gives the sizes, `design_panels` the boards with
the holes that are cut in them and `cut_list` the rows for the saw, all of them in the same
shape `speaker_box` uses, so the drawing and the dialog can take them as they are.
"""
from __future__ import annotations

import math

import numpy as np

from . import boxgen
from . import speaker_bandpass as bp
from . import speaker_box as sb
from .i18n import tr
from .speaker_drivers import Driver, holes_note

#: the panel of the box the mouth of the port of a chamber is cut in
PORT_PANEL = {"front": "lid", "rear": "bottom"}


def _bore(driver: Driver) -> float:
    """mm, the hole the driver sits in; a driver without a cutout is sized by its frame."""
    cutout = float(driver.cutout or 0.0)
    return cutout if cutout > 0.0 else max(0.0, float(driver.frame or 0.0))


def duct_litres(area: float, count: int, length_mm: float) -> float:
    """litres, the air a port of `count` ducts takes out of its chamber.

    A duct of one square metre, one millimetre long, is a litre: m2 times millimetres is it.
    """
    return max(0.0, float(area)) * max(1, int(count)) * max(0.0, float(length_mm))


def cabinet(design) -> dict:
    """The two chambers of the box and the ports in them, from an aligned design.

    The inner width is the hole of the driver with `BAFFLE_MARGIN` all round it and the inner
    depth the mounting depth of the driver with `DRIVER_CLEAR` behind it, never less than that
    hole needs. Both chambers then follow from their own volume, since their height is what is
    left over: the gross volume of a chamber is its net volume plus the driver in the rear one
    and the ducts of the ports in theirs, and the height is that volume over the floor of the
    box. The length of a port is the `lphys` of `speaker_bandpass.duct`: that already leaves
    both end corrections out - 0.85 x the radius at the flanged mouth in the wall, 0.61 x the
    radius at the free end in the chamber - so it is the tube to build. A port fits when it
    stands in its chamber with one diameter of free air under the baffle, so that its inner end
    is not choked by it.
    """
    d = bp.rules(design)
    kind = "6th" if d.kind == "6th" else "4th"      # anything that is not a 6th is a 4th here
    t = sb.THICKNESS
    drv = d.driver
    width = _bore(drv) + 2.0 * sb.BAFFLE_MARGIN
    # the driver stands behind the baffle with DRIVER_CLEAR to work in, but a driver that is
    # deeper than it is wide still needs a baffle its hole fits on, so the floor never gets
    # narrower than the hole is
    depth = max(width, max(0.0, float(drv.depth or 0.0)) + sb.DRIVER_CLEAR)
    per_mm = width * depth * 1e-6                   # litre per millimetre of chamber height
    ducts = [(d.vf, d.fb, d.af, d.nf, "front"), (d.vr, d.fr, d.ar, d.nr, "rear")]
    ducts = [x for x in ducts if x[4] == "front" or kind == "6th"]
    # the baffle holds one driver, but the magnet of every driver of the group stands in the
    # rear chamber, because that is the chamber the group works against
    gross = {"front": d.vf, "rear": d.vr + drv.volume_displaced * d.count}
    tubes = {}
    for volume, tuning, area, count, side in ducts:
        tubes[side] = bp.duct(volume, tuning, area, count, d.qp)
        gross[side] += duct_litres(area, count, tubes[side]["lphys"] * 1000.0)
    # whole millimetres for the saw: a chamber that is rounded up is a little bigger than the
    # alignment asked for, which is what a box of MDF on a panel saw always is
    heights = {side: math.ceil(vol / per_mm) for side, vol in gross.items()}
    ports = []
    for side, tube in tubes.items():
        diameter = 2000.0 * tube["r_eq"]            # mm, of the round tube of the same area
        length = tube["lphys"] * 1000.0
        ports.append({"chamber": side, "area": tube["area"], "count": tube["count"],
                      "diameter": diameter, "length": length,
                      "fits": length < heights[side] - diameter})
    inner = (width, depth, heights["rear"] + t + heights["front"])
    return {"kind": kind, "design": d, "thickness": t,
            "outer": (width + 2.0 * t, depth + 2.0 * t, inner[2] + 2.0 * t),
            "inner": inner, "rear_h": heights["rear"], "front_h": heights["front"],
            "baffle_z": t + heights["rear"], "ports": ports}


def _port_holes(port: dict, wide: float, high: float) -> list:
    """The loops of the mouths of one port, centred in a panel of `wide` x `high` millimetres.

    Two ports of a chamber are placed side by side with a `BAFFLE_MARGIN` of board between
    them, so that their holes never run into one another and become one slit.
    """
    n = max(1, int(port["count"]))
    step = port["diameter"] + 2.0 * sb.BAFFLE_MARGIN
    start = 0.5 * wide - 0.5 * (n - 1) * step
    return [sb._circle(start + i * step, 0.5 * high, max(1.0, port["diameter"]))
            for i in range(n)]


def panel_holes(cab: dict) -> dict:
    """What is cut in every board, in the plane of that board, with a note for the saw.

    The inner baffle carries the seat of the driver with its bolt holes, the lid the mouth of
    the port of the front chamber and, for a 6th order, the bottom the mouth of the rear one.
    A hole in a wall stays `BAFFLE_MARGIN` inside the board, so that none of them cuts into a
    butt joint; the inner baffle is glued all round its edge and is clamped between the walls,
    so there it is enough that a hole stays on the board.
    """
    d, t = cab["design"], cab["thickness"]
    bw, bd, _bh = cab["inner"]
    out = {key: {"loops": [], "note": "", "fits": True}
           for key in list(sb.PANELS) + ["baffle"]}
    drv = d.driver
    bore = _bore(drv)
    if bore > 0.0:
        seat = bore + sb.CUT_CLEAR
        loops = [sb._circle(0.5 * bw, 0.5 * bd, max(1.0, seat))]
        circle = float(drv.bolt_circle or 0.0)
        bolts = max(0, int(drv.bolts))
        if circle > 0.0 and bolts > 0:
            hole = float(drv.bolt_d or 0.0) + sb.BOLT_CLEAR
            for i in range(bolts):
                a = 2.0 * math.pi * (i + 0.5) / bolts
                loops.append(sb._circle(0.5 * bw + 0.5 * circle * math.cos(a),
                                        0.5 * bd + 0.5 * circle * math.sin(a),
                                        max(1.0, hole)))
        out["baffle"] = {"loops": loops, "fits": sb._fits(loops, 0.0, 0.0, bw, bd),
                         "note": tr("driver seat Ø {d} mm").format(d=round(seat))}
    for port in cab["ports"]:
        key = PORT_PANEL[port["chamber"]]
        loops = _port_holes(port, bw + 2.0 * t, bd + 2.0 * t)
        out[key]["loops"] = loops
        out[key]["note"] = tr("port mouth {a} mm2").format(a=round(port["area"] * 1e6))
        out[key]["fits"] = sb._fits(loops, sb.BAFFLE_MARGIN, sb.BAFFLE_MARGIN,
                                    bw + 2.0 * t - sb.BAFFLE_MARGIN,
                                    bd + 2.0 * t - sb.BAFFLE_MARGIN)
    return out


def design_panels(design) -> list:
    """The boards of the box with the holes that are cut in them.

    Six walls with butt joints - `speaker_box.butt_panels` on the inner size of the box - and
    the inner baffle between them, lying flat at `baffle_z`. Every item is `{"panel": the
    Panel, "holes": the loops in its plane, "name", "label", "note", "fits"}`, the same shape
    `speaker_box.design_panels` returns; `fits` says whether the holes really stay on the
    board with their margin.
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


def warnings(design) -> list:
    """What is wrong with this box, as sentences for the dialog."""
    cab = cabinet(design)
    out = []
    for port in cab["ports"]:
        if port["fits"]:
            continue
        height = cab["rear_h"] if port["chamber"] == "rear" else cab["front_h"]
        chamber = tr("front chamber") if port["chamber"] == "front" else tr("rear chamber")
        text = tr("The port of the {chamber} is {l} mm long, but that chamber is only "
                  "{h} mm high: tune that chamber higher or make the port narrower.")
        out.append(text.format(chamber=chamber, l=round(port["length"]), h=round(height)))
    if holes_note(cab["design"].driver):
        out.append(holes_note(cab["design"].driver))
    bad = [item["label"] for item in design_panels(design) if not item["fits"]]
    if bad:
        text = tr("The holes of {panels} do not fit with {m} mm of margin: this cabinet is too "
                  "small for this driver and port.")
        out.append(text.format(panels=", ".join(bad), m=sb.BAFFLE_MARGIN))
    return out
