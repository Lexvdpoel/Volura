"""Abacuses: a counting frame for the laser, cut from sheet and strung on dowels.

No Qt in this file. It gives the abacus as the flat parts to cut from sheet, as boxgen
panels for the 3D preview and as the layout on the worksheet, so it can be tested on its
own and reused by the worksheet.

An **abacus** counts on rods. The frame is a rectangle seen from the front: two **end
posts** stand at the ends - trapeziums, wider at the bottom, so the abacus stands up on
their feet - and the **top rail**, the **bottom rail** and, for a soroban or a suanpan,
the **beam** (the reckoning bar) run between them. A rail is a strip of the sheet
`rail_h` wide and `t` thick with a hole for every rod along its centre line; the posts
carry the rails in through-slots, the ends of a rail passing through as tabs. A rod is a
dowel that runs down through the holes of the three strips, and the beads slide on it.

A bead is not one part but a stack of `layers` rings cut from the sheet and glued into
one: the middle ring is the full bead and the outer ones narrower, so the stack comes out
as a bicone that turns easily on the rod. Its hole is `rod + 0.6` wide, so it slides.

The three kinds count differently. A **soroban** has one bead above the beam and four
below it, a **suanpan** two and five, both in ten; a **school abacus** has no beam at all
and one deck that counts in the base you choose - two beads per rod for base two, so
every digit and its carry can be shown, ten for the ordinary ten.

Every deck has room for its beads and two or more free bead spaces, so the beads can
slide away from the beam; the parts come back with the beads where they rest when the
abacus shows zero - the lower beads down, the upper ones up.

What goes wrong is a `ValueError` with a word the user can act on: an unknown kind, rods,
base, beads, sheet, fit, rod, bead, rings or rail width outside its range, or a rod too
thick for the beads it must run through.
"""
from __future__ import annotations

import numpy as np

from . import boxgen, egg_crate
from .i18n import tr
from .vector2d import VPath

#: the kinds of abacus and the beads of their two decks, above the beam and below it.
#: A school abacus has no beam: one deck of `base` beads.
DECKS = {"school": (0, 0), "soroban": (1, 4), "suanpan": (2, 5)}
#: the rods of a soroban or a suanpan and the rods of a school abacus
RODS_DEFAULT = {"school": 10, "soroban": 13, "suanpan": 13}
#: the fewest and the most rods
RODS_MIN = 3
RODS_MAX = 21
#: the base a school abacus counts in, its range and its default
BASE_MIN = 2
BASE_MAX = 16
BASE_DEFAULT = 10
#: the fewest and the most beads on a rod of a school abacus
BEADS_MIN = 2
BEADS_MAX = 16
#: mm, the sheet may not be thinner or thicker than this
T_MIN = 2.0
T_MAX = 6.0
T_DEFAULT = 3.0
#: mm, the room on a slot of a post
FIT_MIN = 0.0
FIT_MAX = 0.5
FIT_DEFAULT = 0.1
#: mm, a rod may not be thinner or fatter than this
ROD_MIN = 3.0
ROD_MAX = 6.0
ROD_DEFAULT = 4.0
#: mm, a bead may not be thinner or fatter than this
BEAD_MIN = 10.0
BEAD_MAX = 30.0
BEAD_DEFAULT = 18.0
#: the fewest and the most rings a bead is cut from
LAYERS_MIN = 2
LAYERS_MAX = 5
LAYERS_DEFAULT = 3
#: mm, a rail may not be narrower or wider than this
RAIL_H_MIN = 10.0
RAIL_H_MAX = 40.0
RAIL_H_DEFAULT = 12.0

#: mm, the room between two rods: the pitch of a row is the bead plus this
PITCH_ROOM = 4.0
#: mm, the rail reaches this far past the first and the last rod, less the post
RAIL_END = 6.0
#: mm, the hole of a bead is this much wider than the rod, so it slides on it
BEAD_HOLE = 0.6
#: a bead hole is at most this part of the bead: the narrowest ring is 0.7 of the bead
#: and the hole stays within half of that, so there is sheet all round it
BEAD_HOLE_MAX = 0.5 * 0.7
#: mm, the wood a post keeps beside a slot of a rail, and how much wider its foot is
POST_EDGE = 6.0
POST_FOOT = 8.0
#: the free bead spaces a deck has above its beads: two below the beam, one and a half
#: above it and four in a school abacus, so the beads can slide away
LOW_FREE = 2.0
UP_FREE = 1.5
SCHOOL_FREE = 4.0
#: mm, the diameter of an engraved unit dot before the room of the rail shrinks it
DOT_D = 2.0
#: the rods that carry a unit dot: every third one
DOT_EVERY = 3
#: mm, a rod sticks out this far beyond the frame at either end - less below a frame of
#: thin sheet, where it stays FOOT_CLEAR above the table the feet stand on
ROD_OUT = 3.0
FOOT_CLEAR = 0.5

#: mm between two parts of the frame on the worksheet
CUT_GAP = 5.0
#: the frame parts per row of the layout on the worksheet
FRAME_ROW = 2
#: mm between two rings of the layout on the worksheet
RING_GAP = 2.0
#: mm, the widest layout on the worksheet may be
CUT_MAX = 600.0


class _Labels:
    """The names of the parts, as the 3D model shows them - translated when they are
    asked for, so they follow the language the user picks after start-up."""

    _TEXT = {"post": lambda: tr("End post"), "top": lambda: tr("Top rail"),
             "bottom": lambda: tr("Bottom rail"), "beam": lambda: tr("Beam"),
             "ring": lambda: tr("Bead ring")}

    def __getitem__(self, kind) -> str:
        return self._TEXT[kind]()

    def keys(self):
        return self._TEXT.keys()


#: the names of the parts, as the 3D model shows them
PANEL_LABELS = _Labels()


# --------------------------------------------------------------------------
#  the contours
# --------------------------------------------------------------------------

def _rect(u0, v0, u1, v1) -> np.ndarray:
    """One rectangular hole, as a closed loop."""
    return np.ascontiguousarray(np.array([[u0, v0], [u1, v0], [u1, v1], [u0, v1]],
                                         dtype=float))


def _circle(u_c, v_c, dia) -> np.ndarray:
    """One round loop of `dia`, as a closed loop."""
    return boxgen._hole_circle(u_c, v_c, dia)[0]


def _ring_scales(layers: int) -> tuple:
    """The outside of every ring of a bead, as a part of the bead: the middle ring is the
    full bead and the outer ones narrower, so a glued stack turns like a bicone. Three
    rings - the default - are 0.75, 1 and 0.75; any other count runs symmetrically from
    0.7 at the ends to 1 in the middle, and two rings come out as a cylinder of 0.7."""
    if layers == 3:
        return (0.75, 1.0, 0.75)
    if layers < 2:
        return (1.0,)
    return tuple(0.7 + 0.3 * (1.0 - abs(2.0 * k / (layers - 1) - 1.0))
                 for k in range(layers))


def _post_loop(bottom, top, height, cap) -> np.ndarray:
    """The closed contour of an end post, as it is cut from the sheet.

    A trapezium in (y, z): `bottom` wide at the foot, `top` wide at the top, `height`
    tall and reaching `cap` beyond the frame at either end, so every slot of a rail lies
    in the post and not in its edge. The contour runs counter-clockwise from the bottom
    left corner."""
    foot = 0.5 * (bottom - top)
    return boxgen._clean(np.asarray([[0.0, -cap], [bottom, -cap],
                                     [foot + top, height + cap], [foot, height + cap]],
                                    dtype=float))


def _rail_loop(length, rail_h) -> np.ndarray:
    """The closed contour of a rail or the beam: a strip `length` long and `rail_h` wide,
    its ends square so the tabs pass through the posts."""
    return _rect(0.0, 0.0, length, rail_h)


def _slot_loop(bottom, rail_h, z0, t, fit) -> np.ndarray:
    """One through-slot of a post: the tab of a rail that stands at `z0`, `fit` wider on
    every side than the tab it takes."""
    u = 0.5 * bottom
    return _rect(u - 0.5 * (rail_h + fit), z0 - 0.5 * fit,
                 u + 0.5 * (rail_h + fit), z0 + t + 0.5 * fit)


def _dot_row(rail_h, rod, fit) -> tuple:
    """The engraved unit dots of a strip: their diameter and the v of their row, between
    the front edge of the strip and its row of holes, so no dot runs into a hole."""
    space = 0.5 * rail_h - 0.5 * (rod + fit)
    return min(DOT_D, 0.6 * space), 0.5 * space


# --------------------------------------------------------------------------
#  the abacus
# --------------------------------------------------------------------------

def abacus(kind="soroban", rods=None, base=BASE_DEFAULT, beads=None, t=T_DEFAULT,
           fit=FIT_DEFAULT, rod=ROD_DEFAULT, bead=BEAD_DEFAULT, layers=LAYERS_DEFAULT,
           rail_h=RAIL_H_DEFAULT) -> dict:
    """The counting frame for the laser or the mill, cut from one sheet of `t` millimetres.

    `kind` is "soroban" (one bead above the beam, four below), "suanpan" (two and five)
    or "school" (no beam, one deck). `rods` is the number of rods, 3 to 21, and takes the
    usual number of its kind - 13 for a soroban or a suanpan, 10 for a school abacus -
    when it is None. `base`, 2 to 16, is the number a school abacus counts in and gives
    the beads per rod when `beads` is None; it is ignored for a soroban or a suanpan,
    which count in ten, and so is `beads`. `rod` is the diameter of the dowels, `bead`
    the outside of a bead, `layers` the rings a bead is cut from, `fit` the room on a
    slot and `rail_h` the width of a rail across.

    The result is `{"panels", "parts", "cut", "engrave", "dowels", "beads", "rings",
    "size", "note"}`:

    - "panels": the parts as boxgen panels, in their place in the abacus - the two end
      posts, the rails, the beam and every ring of every bead, the beads where they rest
      when the abacus shows zero - for the 3D preview;
    - "parts": the same parts flat, laid out on the worksheet - the frame first, then the
      rings in a grid - with the name of every part, its contour and its holes;
    - "cut": every loop of that layout, so a worksheet can put it on the cut layer;
    - "engrave": every unit dot of that layout, for the engrave layer;
    - "dowels": the rods, as one entry with their diameter, their length, how many there
      are and what they are for;
    - "beads": the beads of the whole abacus and "rings": the ring parts it is cut from;
    - "size": the (width, depth, height) of the abacus in millimetres;
    - "note": one line about the beads.
    """
    key = str(kind or "").strip().lower()
    if key not in DECKS:
        raise ValueError(tr("An abacus is a soroban, a suanpan or a school abacus."))
    rods = RODS_DEFAULT[key] if rods is None else int(rods)
    if not RODS_MIN <= rods <= RODS_MAX:
        raise ValueError(tr("An abacus has between {lo} and {hi} rods.")
                         .format(lo=RODS_MIN, hi=RODS_MAX))
    t, fit = float(t), float(fit)
    rod, bead, rail_h = float(rod), float(bead), float(rail_h)
    layers = int(layers)
    if not T_MIN <= t <= T_MAX:
        raise ValueError(tr("The sheet is between {lo} and {hi} mm thick.")
                         .format(lo=f"{T_MIN:g}", hi=f"{T_MAX:g}"))
    if not FIT_MIN <= fit <= FIT_MAX:
        raise ValueError(tr("The fit is between {lo} and {hi} mm.")
                         .format(lo=f"{FIT_MIN:g}", hi=f"{FIT_MAX:g}"))
    if not ROD_MIN <= rod <= ROD_MAX:
        raise ValueError(tr("A rod is between {lo} and {hi} mm across.")
                         .format(lo=f"{ROD_MIN:g}", hi=f"{ROD_MAX:g}"))
    if not BEAD_MIN <= bead <= BEAD_MAX:
        raise ValueError(tr("A bead is between {lo} and {hi} mm across.")
                         .format(lo=f"{BEAD_MIN:g}", hi=f"{BEAD_MAX:g}"))
    if not LAYERS_MIN <= layers <= LAYERS_MAX:
        raise ValueError(tr("A bead is cut from between {lo} and {hi} rings.")
                         .format(lo=LAYERS_MIN, hi=LAYERS_MAX))
    if not RAIL_H_MIN <= rail_h <= RAIL_H_MAX:
        raise ValueError(tr("A rail is between {lo} and {hi} mm wide.")
                         .format(lo=f"{RAIL_H_MIN:g}", hi=f"{RAIL_H_MAX:g}"))
    if key == "school":
        base = BASE_DEFAULT if base is None else int(base)
        if not BASE_MIN <= base <= BASE_MAX:
            raise ValueError(tr("A school abacus counts in a base between {lo} and {hi}.")
                             .format(lo=BASE_MIN, hi=BASE_MAX))
        per_rod = base if beads is None else int(beads)
        if not BEADS_MIN <= per_rod <= BEADS_MAX:
            raise ValueError(tr("A rod of a school abacus carries between {lo} and "
                                "{hi} beads.").format(lo=BEADS_MIN, hi=BEADS_MAX))
        upper, lower = 0, per_rod
    else:
        upper, lower = DECKS[key]
        per_rod = upper + lower
    if rod + BEAD_HOLE > BEAD_HOLE_MAX * bead:
        raise ValueError(tr("The rod is too thick for these beads"))

    # -- the rods: on a pitch of the bead plus its room, centred in the rails
    pitch = bead + PITCH_ROOM
    length = rods * pitch + 2.0 * (t + RAIL_END)
    xs = [(i - 0.5 * (rods - 1)) * pitch for i in range(rods)]
    hole_d = rod + fit
    bead_hole = rod + BEAD_HOLE

    # -- the decks: the room of every one and the height of the frame
    if key == "school":
        deck = (per_rod + SCHOOL_FREE) * layers * t
        z_beam, z_top, height = None, t + deck, 2.0 * t + deck
        stacks = [[t + k * layers * t for k in range(per_rod)]]
    else:
        low_h = (lower + LOW_FREE) * layers * t
        up_h = (upper + UP_FREE) * layers * t
        z_beam = t + low_h
        z_top = z_beam + t + up_h
        height = z_top + t
        stacks = [[t + k * layers * t for k in range(lower)],
                  [z_top - (k + 1) * layers * t for k in range(upper)]]

    # -- the frame: the two posts, the bottom rail, the beam and the top rail
    bottom = rail_h + 2.0 * POST_EDGE          # the depth of a post where the rails are
    foot = bottom + 2.0 * POST_FOOT            # and at its foot, where it stands
    zs = [0.0, z_top] if z_beam is None else [0.0, z_beam, z_top]
    post_loop = _post_loop(foot, bottom, height, t)
    slots = [_slot_loop(foot, rail_h, z0, t, fit) for z0 in zs]
    rail_loop = _rail_loop(length, rail_h)
    holes = [_circle(x + 0.5 * length, 0.5 * rail_h, hole_d) for x in xs]
    dot_d, dot_v = _dot_row(rail_h, rod, fit)
    dots = [_circle(x + 0.5 * length, dot_v, dot_d)
            for i, x in enumerate(xs) if (i + 1) % DOT_EVERY == 0]

    def post(x0):
        """One end post: a plate in the yz-plane, its thickness along x."""
        return (PANEL_LABELS["post"], post_loop, slots, [],
                boxgen._matrix(boxgen.Y, boxgen.Z, boxgen.X, (x0, -0.5 * foot, 0.0)))

    def rail(what, z0, marked):
        """One strip of the frame: the bottom rail, the beam or the top rail."""
        return (PANEL_LABELS[what], rail_loop, holes, dots if marked else [],
                boxgen._matrix(boxgen.X, boxgen.Y, boxgen.Z,
                               (-0.5 * length, -0.5 * rail_h, z0)))

    # the unit dots are engraved on the beam, or on the top rail of an abacus without one
    marked = "beam" if z_beam is not None else "top"
    rails = [(what, z0, what == marked) for what, z0 in
             (("bottom", 0.0), ("beam", z_beam), ("top", z_top)) if z0 is not None]
    posts = [-0.5 * length, 0.5 * length - t]
    # a post between two rails on the worksheet: the tall post and the long rail share a
    # row, so the layout stays within the width of a sheet
    frame = []        # (name, contour, holes, engraving, matrix)
    for k, (what, z0, marked) in enumerate(rails):
        if k < len(posts):
            frame.append(post(posts[k]))
        frame.append(rail(what, z0, marked))
    for x0 in posts[len(rails):]:
        frame.append(post(x0))

    panels = [boxgen.HoledPanel(name, VPath(loop, True, filled=True), M, t, {},
                                [np.ascontiguousarray(q, dtype=float) for q in hs])
              for name, loop, hs, _eng, M in frame]

    # -- the beads: every ring of every bead, where it rests when the abacus shows zero
    scales = _ring_scales(layers)
    rings = 0
    for x in xs:
        for deck in stacks:
            for z0 in deck:
                for k, scale in enumerate(scales):
                    panels.append(boxgen.HoledPanel(
                        PANEL_LABELS["ring"],
                        VPath(_circle(0.0, 0.0, scale * bead), True, filled=True),
                        boxgen._matrix(boxgen.X, boxgen.Y, boxgen.Z,
                                       (x, 0.0, z0 + k * t)),
                        t, {}, [_circle(0.0, 0.0, bead_hole)]))
                    rings += 1

    # -- the flat layout: the frame first, then the rings in a grid below it
    sizes = [scale * bead for _x in xs for deck in stacks for _z in deck for scale in scales]
    cut, engrave, parts = _layout(frame, sizes, bead=bead, bead_hole=bead_hole)

    # the posts reach t below the bottom rail: a rod stops short of the table
    out_low = min(ROD_OUT, t - FOOT_CLEAR)
    dowels = [{"diameter": rod, "length": height + ROD_OUT + out_low, "count": rods,
               "use": tr("Counting rod")}]
    note = tr("{n} beads of {k} rings each: glue each stack, sand it round, slide it on a "
              "rod before the rods go in the top rail").format(n=rods * per_rod, k=layers)
    return {"panels": panels, "parts": parts, "cut": cut, "engrave": engrave,
            "dowels": dowels, "beads": rods * per_rod, "rings": rings,
            "size": (float(length), float(foot), float(height + 2.0 * t)), "note": note}


# --------------------------------------------------------------------------
#  the layout on the worksheet
# --------------------------------------------------------------------------

def _layout(frame, ring_sizes, bead, bead_hole):
    """The parts flat on the worksheet and every loop of them: the frame parts first, in
    rows, then the rings - each at its own diameter in `ring_sizes` - packed in a grid of
    the full bead below them, and the unit dots with the rail they are engraved on."""
    boxes = [(q.min(axis=0), q.max(axis=0)) for _name, q, _h, _e, _M in frame]
    cut, engrave, parts = [], [], []
    for (name, loop, holes, engr, _M), shift in zip(frame, egg_crate._arrange(
            boxes, CUT_GAP, per_row=FRAME_ROW)):
        part = {"name": name,
                "loop": np.ascontiguousarray(loop + shift),
                "holes": [np.ascontiguousarray(q + shift) for q in holes]}
        parts.append(part)
        cut.append(part["loop"])
        cut += part["holes"]
        engrave += [np.ascontiguousarray(q + shift) for q in engr]
    if ring_sizes:
        pitch = bead + RING_GAP
        per_row = max(1, int((CUT_MAX + RING_GAP) // pitch))
        top = min(float(np.asarray(p["loop"], dtype=float)[:, 1].min()) for p in parts)
        r = 0.5 * bead
        for k, size in enumerate(ring_sizes):
            row, col = divmod(k, per_row)
            u = col * pitch + r
            v = top - RING_GAP - r - row * pitch
            loop = _circle(u, v, size)
            hole = _circle(u, v, bead_hole)
            parts.append({"name": PANEL_LABELS["ring"], "loop": loop, "holes": [hole]})
            cut += [loop, hole]
    # the whole layout, brought back to the origin
    if cut:
        pts = np.vstack([np.asarray(q, dtype=float) for q in cut])
        back = pts.min(axis=0)
        for part in parts:
            part["loop"] = np.ascontiguousarray(part["loop"] - back)
            part["holes"] = [np.ascontiguousarray(q - back) for q in part["holes"]]
        cut = [np.ascontiguousarray(np.asarray(q, dtype=float) - back) for q in cut]
        engrave = [np.ascontiguousarray(q - back) for q in engrave]
    return cut, engrave, parts