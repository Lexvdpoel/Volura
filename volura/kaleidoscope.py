"""Kaleidoscopes: the computational core of a tube of mirror strips with a cell for beads.

No Qt in this file. It gives the tube, the object cell and the loose ring as closed volumes, so they
can be tested on their own and reused in the model and the export.

A **kaleidoscope** is a tube that holds `mirrors` mirror strips - three for the classic triangle,
four for a square tube - standing face-in around its axis. Their reflecting sides form a regular
polygon of side `mirror_w` millimetres with the axis in the middle; the bore of the tube is that
polygon grown outwards by `mirror_t + fit`, so a strip of `mirror_t` millimetres lies flat against
a face of it with `fit` millimetres of room behind it, and the strips' edges touch in the corners of
the bore, which are sharp: the strips' back edges sit in them. The outside of the tube is a circle
of the bore's circumradius plus `wall`, so there is at least `wall` millimetres of wall everywhere.

The tube prints standing on its eye end: a floor of `FLOOR` millimetres with a peep hole of `PEEP_D`
millimetres in the middle, and `LEDGE` millimetre ledges on the floor that hold the strips' ends off
the floor so they do not slip out. Its far end carries an outside thread of `THREAD_LEN`
millimetres over its last `THREAD_LEN` millimetres (the ISO profile of `threads.thread_solid`).

The **object cell** is a cap with the matching inside thread and `fit` millimetres of play, that
screws onto that thread: past the thread its inside is `CELL_DEPTH` millimetres deep, and its end
face is open behind a lip of `LIP` millimetres that holds the outer clear disc. A **loose ring** of
`RING_H` millimetres high stands between the two clear discs and leaves a chamber for the beads.
The two clear discs are not printed: their diameter is the cap's inner bore less `fit`, to be cut
from 2 mm clear acrylic or taken from a plastic lid.

The three pieces stand side by side on the bed, `GAP` millimetres apart and centred together in x
and y. Every number is checked against what prints; anything out of range is a ValueError.
"""
from __future__ import annotations

import math

import manifold3d as mf
import numpy as np

from . import threads
from .i18n import tr

#: mm the narrowest and the widest mirror strip
MIRROR_W_MIN, MIRROR_W_MAX = 15.0, 60.0
#: mm the shortest and the longest strip, and of the tube inside
LENGTH_MIN, LENGTH_MAX = 80.0, 300.0
#: mm the thinnest and the thickest mirror
MIRROR_T_MIN, MIRROR_T_MAX = 1.0, 4.0
#: mm the thinnest and the thickest wall of the tube
WALL_MIN, WALL_MAX = 1.6, 4.0
#: mm the tightest and the loosest fit between the strips and the bore and the threads
FIT_MIN, FIT_MAX = 0.1, 0.6
#: mm the floor of the tube at the eye end
FLOOR = 2.0
#: mm across the peep hole in that floor
PEEP_D = 6.0
#: mm the strips stand off the floor on their ledges
LEDGE = 1.0
#: mm of outside thread at the far end of the tube and inside it in the cell
THREAD_LEN = 10.0
#: mm the cell reaches into, past the thread, before the lip
CELL_DEPTH = 12.0
#: mm the lip at the open end of the cell that holds the outer clear disc
LIP = 2.0
#: mm high the loose ring between the two clear discs is
RING_H = 6.0
#: mm of wall the loose ring is made of, between its bores
RING_WALL = 2.0
#: how deep an ISO thread is, as a part of its pitch (the radius from root to crest)
THREAD_DEPTH = 1.0825 / 2.0
#: mm of bed between the pieces, and past a face that a cut reaches
GAP, MARGIN = 10.0, 0.5
#: the straight pieces the outside of the tube is approximated with
SEGMENTS = 128


def _number(value, lo, hi, msg):
    """A number of the kaleidoscope; anything outside what prints is refused with `msg`."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        v = math.nan
    if not math.isfinite(v):
        raise ValueError(tr("the sizes of a kaleidoscope must be numbers"))
    if not lo <= v <= hi:
        raise ValueError(msg.format(lo=f"{lo:g}", hi=f"{hi:g}"))
    return v


def _sizes(mirror_w, length, mirror_t, mirrors, wall, fit) -> dict:
    """The checked numbers of the kaleidoscope and the radii it is made of.

    `a_refl` is the distance from the axis to a reflecting side of the strips, `bore` the distance
    from the axis to a face of the bore - `a_refl` grown by `mirror_t + fit` - and `bore_r` the
    circumradius of that polygon, the corners of the bore. The outside of the tube is `outer`, the
    crests of its thread stand at `major`, and the cell is `cap_out` across the outside with a
    chamber of `chamber_r` and discs of `disc_d`.
    """
    w = _number(mirror_w, MIRROR_W_MIN, MIRROR_W_MAX,
                tr("a mirror strip is between {lo} and {hi} mm wide"))
    l = _number(length, LENGTH_MIN, LENGTH_MAX, tr("a kaleidoscope is between {lo} and {hi} mm long"))
    t = _number(mirror_t, MIRROR_T_MIN, MIRROR_T_MAX,
                tr("a mirror strip is between {lo} and {hi} mm thick"))
    n = _number(mirrors, 3, 4, tr("a kaleidoscope holds three or four mirror strips"))
    if n != int(n):
        raise ValueError(tr("a kaleidoscope holds three or four mirror strips"))
    n = int(n)
    wall_ = _number(wall, WALL_MIN, WALL_MAX,
                    tr("the wall of a kaleidoscope is between {lo} and {hi} mm"))
    f = _number(fit, FIT_MIN, FIT_MAX,
                tr("the fit of a kaleidoscope is between {lo} and {hi} mm"))
    a_refl = 0.5 * w / math.tan(math.pi / n)
    bore = a_refl + t + f
    bore_r = bore / math.cos(math.pi / n)
    outer = bore_r + wall_
    pitch = threads.iso_pitch(2.0 * outer)
    major = outer + THREAD_DEPTH * pitch
    disc_d = 2.0 * major - 1.0825 * pitch - f
    return {"mirror_w": w, "length": l, "mirror_t": t, "mirrors": n, "wall": wall_, "fit": f,
            "a_refl": a_refl, "bore": bore, "bore_r": bore_r, "outer": outer, "pitch": pitch,
            "major": major, "disc_d": disc_d, "chamber_r": 0.5 * disc_d + 0.5 * f,
            "cap_out": major + f + wall_, "height": l + FLOOR}


def sizes(mirror_w=30.0, length=150.0, mirror_t=2.0, mirrors=3, wall=2.0, fit=0.3) -> dict:
    """The numbers a kaleidoscope is made of, so a dialog can show them.

    `mirror_w`, `length`, `mirror_t`, `mirrors`, `wall` and `fit` are the sizes of the strips and
    of the tube. `tube_d` is the diameter of the tube over the crests of its thread, `bore_r` the
    circumradius of the polygon of the bore - its corners stand that far from the axis - and
    `disc_d` the diameter of the two clear discs the cell takes, cut from 2 mm clear acrylic.
    `chamber` is how deep the cell reaches past the thread, where the beads live between the discs,
    `height` how tall the tube stands and `pitch` the pitch of its thread. Every number is checked
    against what prints and anything out of range is a ValueError.
    """
    s = _sizes(mirror_w, length, mirror_t, mirrors, wall, fit)
    return {"mirror_w": s["mirror_w"], "length": s["length"], "mirror_t": s["mirror_t"],
            "mirrors": s["mirrors"], "wall": s["wall"], "fit": s["fit"],
            "tube_d": 2.0 * s["major"], "bore_r": s["bore_r"], "disc_d": s["disc_d"],
            "chamber": CELL_DEPTH, "height": s["height"], "pitch": s["pitch"]}


def kaleido_note(s) -> str:
    """What to cut for a kaleidoscope of these numbers: the strips and the two clear discs."""
    if s["mirrors"] == 4:
        text = tr("Four mirror strips of {w} × {l} mm; two clear discs of {d} mm")
    else:
        text = tr("Three mirror strips of {w} × {l} mm; two clear discs of {d} mm")
    return text.format(w=f"{s['mirror_w']:g}", l=f"{s['length']:g}", d=f"{s['disc_d']:.1f}")


def _bore_points(s) -> list:
    """The corners of the bore: the polygon of the strips grown outwards by `mirror_t + fit`.

    A vertex stands on every angle `2 pi k / n` at the circumradius of the bore, so a face of the
    polygon stands `mirror_t + fit` behind the reflecting side of strip k, parallel to it.
    """
    n, r = s["mirrors"], s["bore_r"]
    return [(r * math.cos(2.0 * math.pi * k / n), r * math.sin(2.0 * math.pi * k / n))
            for k in range(n)]


def _tube(s) -> mf.Manifold:
    """The tube standing on its eye end: the floor with its peep hole, the polygon bore, the ledges
    that hold the strips and the thread over its last `THREAD_LEN` millimetres."""
    seg, h = SEGMENTS, s["height"]
    # the outside thread first: it is a solid down to the axis, so the bore is cut through it after
    start = h - THREAD_LEN
    thread = threads.thread_solid(2.0 * s["major"], s["pitch"], THREAD_LEN,
                                  segments=seg).translate((0.0, 0.0, start))
    tube = mf.Manifold.cylinder(h, s["outer"], s["outer"], seg) + thread
    bore = mf.Manifold.extrude(mf.CrossSection([_bore_points(s)]), h - FLOOR + MARGIN) \
        .translate((0.0, 0.0, FLOOR))
    tube = tube - bore
    # the floor: a peep hole through its middle, and a ledge under every strip so its end stands
    # LEDGE millimetres above the floor and cannot slip out
    peep = mf.Manifold.cylinder(FLOOR + 2.0 * MARGIN, 0.5 * PEEP_D, 0.5 * PEEP_D, 64) \
        .translate((0.0, 0.0, -MARGIN))
    tube = tube - peep
    ledge = mf.Manifold.cube([s["mirror_w"] - 6.0, s["mirror_t"] + s["fit"] - 0.5, LEDGE]) \
        .translate((-0.5 * (s["mirror_w"] - 6.0), s["a_refl"], FLOOR))
    ledges = [ledge.rotate((0.0, 0.0, 360.0 * (k + 0.5) / s["mirrors"] - 90.0))
              for k in range(s["mirrors"])]
    return tube + mf.Manifold.batch_boolean(ledges, mf.OpType.Add)


def _cap(s) -> mf.Manifold:
    """The object cell as it prints: the thread end on the bed, the open end with its lip up.

    The inside thread has `fit` millimetres of play on the thread of the tube; past it the bore is
    the chamber of the discs, and at the open end a lip of `LIP` millimetres stands in from the
    chamber to hold the outer clear disc.
    """
    seg = SEGMENTS
    h = THREAD_LEN + CELL_DEPTH + LIP
    body = mf.Manifold.cylinder(h, s["cap_out"], s["cap_out"], seg)
    thread = threads.thread_solid(2.0 * s["major"], s["pitch"], THREAD_LEN + MARGIN,
                                  internal=True, clearance=s["fit"], segments=seg)
    chamber = mf.Manifold.cylinder(CELL_DEPTH, s["chamber_r"], s["chamber_r"], seg) \
        .translate((0.0, 0.0, THREAD_LEN))
    lip = mf.Manifold.cylinder(LIP + MARGIN, s["chamber_r"] - LIP, s["chamber_r"] - LIP, seg) \
        .translate((0.0, 0.0, h - LIP))
    return body - thread - chamber - lip


def _ring(s) -> mf.Manifold:
    """The loose ring that stands between the two clear discs and leaves the chamber for beads."""
    r_out = 0.5 * s["disc_d"] - s["fit"]
    ring = mf.Manifold.cylinder(RING_H, r_out, r_out, SEGMENTS)
    hole = mf.Manifold.cylinder(RING_H + 2.0 * MARGIN, r_out - RING_WALL, r_out - RING_WALL,
                                SEGMENTS).translate((0.0, 0.0, -MARGIN))
    return ring - hole


def _on_bed(made) -> mf.Manifold:
    """The pieces side by side on the bed, `GAP` apart, the group centred in x and y."""
    boxes = [np.asarray(m.bounding_box(), dtype=float) for m in made]
    wide = [b[3] - b[0] for b in boxes]
    x = -0.5 * (sum(wide) + GAP * (len(made) - 1))
    out = None
    for m, b, w in zip(made, boxes, wide):
        piece = m.translate((x - b[0], -0.5 * (b[1] + b[4]), -b[2]))
        out = piece if out is None else out + piece
        x += w + GAP
    return out


def kaleidoscope(mirror_w=30.0, length=150.0, mirror_t=2.0, mirrors=3, wall=2.0,
                 fit=0.3) -> mf.Manifold:
    """A printable kaleidoscope: the tube of mirrors, the object cell and the loose ring.

    The tube is `length` millimetres inside above its floor of `FLOOR`, holds `mirrors` strips of
    `mirror_w` by `mirror_t` millimetres face-in around its axis and carries an outside thread over
    its last `THREAD_LEN` millimetres. The cell screws onto that thread with `fit` millimetres of
    play and takes two clear discs of `sizes` disc_d millimetres; the loose ring stands between them.

    The result is one closed volume of three pieces on `z = 0` - the tube standing on its eye end,
    the cell with its open side up and the ring beside it - `GAP` millimetres apart and centred in
    x and y. Every number is checked against what prints and anything out of range is a ValueError.
    """
    s = _sizes(mirror_w, length, mirror_t, mirrors, wall, fit)
    return _on_bed([_tube(s), _cap(s), _ring(s)])