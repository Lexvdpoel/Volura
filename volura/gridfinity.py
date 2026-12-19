"""Gridfinity bins and baseplates: the computational core of the open modular storage standard.

No Qt in this file. It gives a bin and a baseplate as one closed volume each, so they can be
tested on their own and reused in the model and the export.

**Gridfinity** is a grid of squares of `GRID` millimetres on which bins stand: a bin is one or
more squares wide and a whole number of height units of `HEIGHT_UNIT` millimetres high, and a
baseplate is the plate that carries the grid. Nothing is glued or screwed: a bin stands on the
plate because the foot under every one of its squares drops into the hole of that square, and bins
stack because the lip on top of a bin is the same hole again. One standard, so a bin printed
yesterday still stands on a plate printed tomorrow, whoever printed either.

The **foot** is what makes the grid hold: the profile of a square, from the bed up, is a
45 degree chamfer of `FOOT_CHAMFER`, a vertical part of `FOOT_HEIGHT` and a 45 degree chamfer of
`NECK_CHAMFER`, `4.75` millimetres in all. It is narrow at the bottom and widest at the top, so
pushing the bin down pulls it into the plate instead of out of it, and the grid locates the bin in
plan. The hole of a baseplate is the same profile upside down, only `0.1` millimetre wider at the
bottom chamfer, which is the room the foot needs to go in and come out.

The **bin** stands on `4.75` millimetres of foot under every square of its `cols` by `rows`, and
above that the body is the outline of those squares, less `BIN_GAP` so a neighbour never touches
it, hollowed out above a floor of `floor` with walls of `wall`. `divisions` compartments along the
length are made by straight dividers of `wall` millimetres that stop `DIVIDER_DROP` millimetre
below the top edge, so you can still reach over them. With `magnets` the bottom of every foot gets
four round pockets, in which a magnet is glued flush, which is what keeps a bin on a steel shelf
and what holds a plate to a machine bed.

Two things make a bin easier to use. The **finger scoop** is a quarter-round fillet in the corner
between the floor and the inside of the front wall, over the whole inside length, so a small part
that lies flat is caught with a finger and slid out. The **label tab** is a shelf under the top of
the inside of the back wall, of `LABEL_DEPTH` millimetres, whose underside leans 45 degrees down
to the wall so it prints without support; a printed label stands against the wall under it and is
read from the front. Both are clipped to the inside, so a bin with them is the same size outside
and still stacks and stands on a plate.

The **stacking lip** on top of the wall is the top of a baseplate hole again, `LIP_HEIGHT`
millimetres high and standing on the wall, around the whole bin rather than around every square,
so nothing crosses the opening of a bin of more squares: the bin above drops into it with its
foot and is located by the same two chamfers, so a tower of bins stays a tower. The lip leans out over the
opening at its bottom and is widest at the top, which is also why nothing that stands in the bin
sticks out of it.
"""
from __future__ import annotations

import math

import manifold3d as mf
import numpy as np

from . import enclosure
from .geom import Plane, extrude_cs
from .i18n import tr

#: mm from the centre of one square of the grid to the centre of the next
GRID = 42.0
#: mm of one height unit of a bin
HEIGHT_UNIT = 7.0
#: mm that a bin is smaller than its squares, so neighbours never touch
BIN_GAP = 0.5
#: mm of the vertical corner radius of a bin and of the opening of a square
OUTER_RADIUS = 3.75
#: mm of the vertical corner radius of a baseplate
PLATE_RADIUS = 4.0
#: mm across a bin or a plate per square, less the gap to a neighbour
CELL = GRID - BIN_GAP
#: mm of the 45 degree chamfer at the bottom of the foot of a bin
FOOT_CHAMFER = 0.8
#: mm of the vertical part of the foot of a bin, and of the hole of a plate
FOOT_HEIGHT = 1.8
#: mm of the 45 degree chamfer that opens the foot, and the hole of a plate, to the full width
NECK_CHAMFER = 2.15
#: mm of the 45 degree chamfer at the bottom of the hole of a plate: 0.1 less than the foot has,
#: which is the room the foot has to go in and come out
PLATE_CHAMFER = 0.7
#: mm across the vertical part of a foot and of a hole
FOOT_MID = CELL - 2.0 * NECK_CHAMFER
#: mm high the foot of a bin is, and the height it is counted in
BASE_HEIGHT = FOOT_CHAMFER + FOOT_HEIGHT + NECK_CHAMFER
#: mm high a baseplate is, open at the bottom
PLATE_HEIGHT = PLATE_CHAMFER + FOOT_HEIGHT + NECK_CHAMFER
#: mm that the stacking lip stands above the nominal height of a bin
LIP_HEIGHT = 4.4
#: mm across a magnet pocket in the bottom of a foot
MAGNET_DIA = 6.5
#: mm deep a magnet pocket is
MAGNET_DEPTH = 2.4
#: mm from the centre of a foot to the centre of its pockets, so they are 26 mm apart
MAGNET_OFFSET = 13.0
#: the straight pieces a magnet pocket is approximated with
SEGMENTS = 64
#: mm that the dividers stay under the top of the wall, so you can reach over them
DIVIDER_DROP = 1.0
#: mm past a cut, so it leaves no skin behind
MARGIN = 0.5
#: mm of slab at either end of a chamfer, of which the hull of a chamfer is made
SLIVER = 0.2
#: the fewest squares in a row and the most that is still one bin
COLS_MIN, COLS_MAX = 1, 10
#: the shortest bin that is worth a foot and the tallest that still stands on a plate
UNITS_MIN, UNITS_MAX = 2, 20
#: the thinnest wall that stands up straight and the thickest that is still a bin, not a block
WALL_MIN, WALL_MAX = 0.8, 3.0
#: the thinnest floor that holds the smallest thing in and the thickest that is worth the plastic
FLOOR_MIN, FLOOR_MAX = 0.6, 3.0
#: one open compartment, and the most compartments that leave room to pick something out
DIV_MIN, DIV_MAX = 1, 8
#: mm of the finger scoop between the floor and the front wall, and of the label tab under the top
#: of the back wall; both become less in a bin that is too low or too narrow to hold them
SCOOP_RADIUS, LABEL_DEPTH = 12.0, 12.0
#: the vertical plane across the bin, whose local x, y, z are the world y, z, x: the scoop and the
#: label tab are drawn in that plane and drawn out along the length of the bin
FRONT = Plane((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
#: the smallest and the largest drawer a baseplate is fitted to, in millimetres
DRAWER_MIN, DRAWER_MAX = 50.0, 2000.0
#: mm of air between the set of pieces and the wall of the drawer, all round, and the least and the
#: most of it, with the least that is asked for by default
CLEAR_MIN, CLEAR_MAX, CLEAR_DEFAULT = 0.0, 3.0, 0.5
#: mm the drawer of a fitted baseplate is across and deep until something else is measured
DRAWER_W, DRAWER_D = 400.0, 300.0
#: mm a piece stays clear of the edge of the bed, and the gap between two pieces laid out on it
BED_SPARE, BED_GAP = 5.0, 5.0
#: mm the key of a joint is across at its widest, across where it crosses the joint, how deep it
#: reaches into each of the two pieces it holds together and how high it is. A baseplate is
#: nearly all holes for the feet of the bins; the only plastic is the wall between two squares,
#: which is 4.8 mm wide up to the neck chamfer (2.5 mm up) and narrows to a rim above it. The key
#: lies in that wall, under the neck, so it never stands in the hole a foot drops into
KEY_WIDTH, KEY_WAIST, KEY_DEPTH, KEY_HEIGHT = 3.6, 2.0, 8.0, 2.2
#: mm the key is smaller than the slot it drops into on every side, the play that lets it in
KEY_PLAY = 0.15
#: the fewest squares an edge of a piece needs to carry a joint: the joint lies on the boundary
#: of two squares along that edge, in the wall between them, so an edge of one square has none
JOINT_MIN = 2
#: the fewest squares a piece needs across a joint: the key reaches KEY_DEPTH millimetres along
#: the wall into the piece, well inside one square
JOINT_ACROSS = 1


def _clamp(value, lo, hi):
    """`value` between `lo` and `hi`: a size that cannot be printed becomes the nearest one that
    can, so a bin is never refused because of a number that was typed in."""
    return max(lo, min(hi, float(value)))


def _count(value, lo, hi):
    """A number of squares, units or dividers, kept within `lo` and `hi`."""
    return max(lo, min(hi, int(value)))


def _box(length, width, radius, height, z=0.0) -> mf.Manifold:
    """A rounded box `length` by `width` with corners of `radius`, `height` high, standing at `z`
    and centred on the origin in plan."""
    return mf.Manifold.extrude(enclosure.rounded_rect(length, width, radius),
                               height).translate((0.0, 0.0, z))


def _cell_levels(bottom, length=CELL, width=CELL) -> tuple:
    """The three levels of the profile of a square from the bottom up, as (length, width, corner
    radius, mm of vertical part), where the chamfer at the bottom is `bottom` millimetres.

    The foot of a bin and the hole of a plate are the same profile, and only that chamfer
    differs: the corner radius follows the side, so a chamfer is 45 degrees also around the
    corner. The top level has no vertical part of its own; it is where the chamfer ends. The
    top is `length` by `width`: a square, or the outline of a whole bin for its stacking lip.
    """
    mid_r = OUTER_RADIUS - NECK_CHAMFER
    neck = 2.0 * NECK_CHAMFER
    return ((length - neck - 2.0 * bottom, width - neck - 2.0 * bottom, mid_r - bottom, 0.0),
            (length - neck, width - neck, mid_r, FOOT_HEIGHT),
            (length, width, OUTER_RADIUS, 0.0))


def _stepped(levels, z=0.0) -> mf.Manifold:
    """The profile `levels` describes, standing at `z` and centred on the origin in plan.

    Every level is followed by its vertical part and, when a wider level comes next, by a
    chamfer of 45 degrees. A chamfer is the hull of a thin slab of the one level and a thin slab
    of the next: the hull of two rounded squares keeps the corner on the side, so the side and
    the corner grow together and the chamfer is 45 degrees everywhere.
    """
    parts = []
    for i, (length, width, radius, height) in enumerate(levels):
        if height > 0.0:
            parts.append(_box(length, width, radius, height, z))
            z += height
        if i + 1 < len(levels):
            ul, uw, ur, _ = levels[i + 1]
            d = 0.5 * (ul - length)
            parts.append(mf.Manifold.batch_hull([_box(length, width, radius, SLIVER, z),
                                                 _box(ul, uw, ur, SLIVER, z + d)]))
            z += d
    return mf.Manifold.batch_boolean(parts, mf.OpType.Add)


def _cell_cutter(bottom, z=0.0, below=0.0, above=0.0, length=CELL, width=CELL) -> mf.Manifold:
    """The profile of a square with the bottom chamfer of `bottom` millimetres, standing at `z`,
    as a cutter: carried `below` millimetres under its bottom and `above` millimetres past its
    top with the cross-sections it has there, so a cut comes right through instead of leaving a
    skin of the plate behind. `length` and `width` are the top of the profile.
    """
    levels = _cell_levels(bottom, length, width)
    bl, bw, radius, _ = levels[0]
    high = bottom + FOOT_HEIGHT + NECK_CHAMFER
    parts = [_stepped(levels, z)]
    if below > 0.0:
        parts.append(_box(bl, bw, radius, below, z - below))
    if above > 0.0:
        parts.append(_box(length + 2.0 * MARGIN, width + 2.0 * MARGIN, OUTER_RADIUS + MARGIN,
                          above, z + high))
    return mf.Manifold.batch_boolean(parts, mf.OpType.Add)


def _cells(cols, rows):
    """The centres of the `cols` by `rows` squares of a grid, as (x, y), about the origin."""
    return [((i - 0.5 * (cols - 1)) * GRID, (j - 0.5 * (rows - 1)) * GRID)
            for i in range(cols) for j in range(rows)]


def _scoop(inner_l, inner_w, bottom, H) -> mf.Manifold:
    """The finger scoop along the inside of the front wall: a quarter-round fillet between the
    floor and the wall, over the whole inside length, so small parts slide out with a finger.

    It is the block of `r` by `r` in the corner less a cylinder of `r` along the length, centred
    where that block touches the wall and the floor, so the rounding runs into both tangentially
    and there is no step left for a part to catch on.
    """
    r = min(SCOOP_RADIUS, 0.5 * (H - bottom))
    y0 = -0.5 * inner_w
    block = mf.Manifold.cube([inner_l, r, r]).translate((-0.5 * inner_l, y0, bottom))
    axis = extrude_cs(mf.CrossSection.circle(r, SEGMENTS), FRONT,
                      -0.5 * inner_l, 0.5 * inner_l).translate((0.0, y0 + r, bottom + r))
    return block - axis


def _label_tab(inner_l, inner_w, H) -> mf.Manifold:
    """The label tab along the inside of the back wall: a shelf of `d` millimetres under the top
    of the wall, over the whole inside length, against which a printed label stands.

    The triangle in the y-z plane has its top on the top of the wall and its underside at
    45 degrees down to the wall, so it prints without support.
    """
    d = min(LABEL_DEPTH, 0.5 * inner_w)
    y1 = 0.5 * inner_w
    loop = [[y1, H - d], [y1, H], [y1 - d, H]]
    return extrude_cs(mf.CrossSection([loop]), FRONT, -0.5 * inner_l, 0.5 * inner_l)


def gridfinity_bin(cols=1, rows=1, units=3, wall=1.2, floor=1.0, divisions=1, lip=True,
                   magnets=False, scoop=False, label=False) -> mf.Manifold:
    """A Gridfinity bin of `cols` by `rows` squares and `units` height units, as one closed volume.

    The bin is `GRID * cols − BIN_GAP` by `GRID * rows − BIN_GAP` millimetres and
    `units * HEIGHT_UNIT` millimetres high, in which the foot of `BASE_HEIGHT` millimetres is
    counted, and it stands on that foot under every one of its squares. Above the foot the body
    is hollowed from `BASE_HEIGHT + floor` up, with walls of `wall` and inside corners of
    `OUTER_RADIUS − wall`, so the wall stays the same thickness all the way round. `divisions`
    compartments along the length are made by straight dividers of `wall` millimetres that stop
    `DIVIDER_DROP` millimetre below the top edge. With `lip` the top of the wall carries the
    `LIP_HEIGHT` millimetres of stacking lip, so a bin of the same grid stands on it and the bin
    is that much taller than `units * HEIGHT_UNIT`. With `magnets` the bottom of every foot gets
    four pockets of `MAGNET_DIA` by `MAGNET_DEPTH`, for the magnets that hold a bin to a steel
    shelf. With `scoop` a quarter-round fillet of `SCOOP_RADIUS` millimetres stands in the corner
    between the floor and the inside of the front wall, or half the depth of the inside when the
    bin is too low for that, so you slide small parts out with a finger. With `label` a tab of
    `LABEL_DEPTH` millimetres runs along the inside of the back wall under the top edge, its
    underside at 45 degrees, so a printed label stands against the wall and is read from the front.
    Both are clipped to the inside, so neither sticks out of the bin or changes its size.

    The result is centred on the origin in plan and stands on `z = 0`. The sizes are kept within
    their own bounds, so a bin that cannot be printed becomes the nearest one that can.
    """
    nc, nr = _count(cols, COLS_MIN, COLS_MAX), _count(rows, COLS_MIN, COLS_MAX)
    u = _count(units, UNITS_MIN, UNITS_MAX)
    t = _clamp(wall, WALL_MIN, WALL_MAX)
    f = _clamp(floor, FLOOR_MIN, FLOOR_MAX)
    nd = _count(divisions, DIV_MIN, DIV_MAX)
    L, W = nc * GRID - BIN_GAP, nr * GRID - BIN_GAP
    H = u * HEIGHT_UNIT
    top = H + (LIP_HEIGHT if lip else 0.0)          # the lip stands on the top of the wall
    bottom = BASE_HEIGHT + f                        # where the inside starts: on the foot

    body = _box(L, W, OUTER_RADIUS, top - BASE_HEIGHT, BASE_HEIGHT)
    feet = [_stepped(_cell_levels(FOOT_CHAMFER)).translate((x, y, 0.0)) for x, y in _cells(nc, nr)]
    body = body + mf.Manifold.batch_boolean(feet, mf.OpType.Add)

    # the inside, up to the top of the wall: with a lip the wall top stays whole, because the lip
    # leans out over the opening and the foot of the bin above comes down into it
    inner_l, inner_w = L - 2.0 * t, W - 2.0 * t
    room = _box(inner_l, inner_w, max(OUTER_RADIUS - t, 0.0),
                H - bottom + (0.0 if lip else MARGIN), bottom)
    cut = [room]
    if lip:
        # the lip: the top of a plate hole again, standing on the wall, around the whole bin,
        # so nothing of it crosses the opening between two squares
        drop = PLATE_HEIGHT - LIP_HEIGHT
        cut.append(_cell_cutter(PLATE_CHAMFER, H - drop, above=MARGIN, length=L, width=W))
    body = body - mf.Manifold.batch_boolean(cut, mf.OpType.Add)

    # what stands in the bin again: the dividers, which stop under the top of the wall, and the
    # scoop and the label tab, which are added with them and clipped to the inside together
    add = []
    for i in range(1, nd):
        x = -0.5 * inner_l + i * inner_l / nd
        add.append(mf.Manifold.cube([t, inner_w, H - DIVIDER_DROP - bottom])
                   .translate((x - 0.5 * t, -0.5 * inner_w, bottom)))
    if scoop:
        add.append(_scoop(inner_l, inner_w, bottom, H))
    if label:
        add.append(_label_tab(inner_l, inner_w, H))
    if add:
        # nothing may stand outside the bin, so what goes back in is clipped to the inside, grown
        # into the wall by MARGIN so it fuses with the wall instead of only resting against it
        extra = mf.Manifold.batch_boolean(add, mf.OpType.Add)
        clip = _box(inner_l + 2.0 * MARGIN, inner_w + 2.0 * MARGIN,
                    max(OUTER_RADIUS - t, 0.0) + MARGIN, H - bottom, bottom)
        body = body + mf.Manifold.batch_boolean([extra, clip], mf.OpType.Intersect)
    if magnets:
        # the pockets for the magnets, in the bottom of every foot, flush with the bed
        r, d = 0.5 * MAGNET_DIA, MAGNET_DEPTH
        pockets = []
        for cx, cy in _cells(nc, nr):
            for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                pockets.append(mf.Manifold.cylinder(d + MARGIN, r,
                                                    circular_segments=SEGMENTS).translate(
                    (cx + sx * MAGNET_OFFSET, cy + sy * MAGNET_OFFSET, -MARGIN)))
        body = body - mf.Manifold.batch_boolean(pockets, mf.OpType.Add)
    # the bin stands on the bed as it prints: centred in plan, with the foot on z = 0
    bb = np.asarray(body.bounding_box(), dtype=float)
    return body.translate((-0.5 * (bb[0] + bb[3]), -0.5 * (bb[1] + bb[4]), -bb[2]))


def gridfinity_baseplate(cols=3, rows=2) -> mf.Manifold:
    """A Gridfinity baseplate of `cols` by `rows` squares, as one closed volume.

    The plate is `GRID * cols` by `GRID * rows` millimetres and `PLATE_HEIGHT` millimetres high,
    with corners of `PLATE_RADIUS`, and every square is a hole of the same profile as the foot of
    a bin, upside down: `NECK_CHAMFER` at 45 degrees at the top, `FOOT_HEIGHT` vertical and
    `PLATE_CHAMFER` at 45 degrees at the bottom, where the plate is open. Neighbouring holes
    share the thin rim between them, which is what makes a plate of any size one printed piece.
    A foot drops into a hole from the top and the chamfers pull it in, so a bin stands on the
    plate without glue and is lifted off again without breaking anything.

    The result is centred on the origin in plan and stands on `z = 0`. The number of squares is
    kept within its bounds.
    """
    nc, nr = _count(cols, COLS_MIN, COLS_MAX), _count(rows, COLS_MIN, COLS_MAX)
    plate = _box(nc * GRID, nr * GRID, PLATE_RADIUS, PLATE_HEIGHT)
    holes = [_cell_cutter(PLATE_CHAMFER, 0.0, below=MARGIN, above=MARGIN).translate((x, y, 0.0))
             for x, y in _cells(nc, nr)]
    return plate - mf.Manifold.batch_boolean(holes, mf.OpType.Add)


# ---------------------------------------------------------------- a baseplate that fills a drawer

def _axis_split(total, pad, room):
    """How `total` squares along one axis are shared over pieces that each fit `room` millimetres:
    the number of squares of every piece, from the front to the back or from the left to the right.

    The pieces at the two ends carry the filler against the wall of the drawer, and that filler
    takes room away from the squares, so an end piece holds one square fewer when that is what it
    takes for the piece to fit. What is left is cut as evenly as whole squares allow: nine squares
    over a 220 millimetre bed are five and four.
    """
    plain = int((room + 1e-9) // GRID)           # squares a piece holds with no filler at all
    ends = int((room - pad + 1e-9) // GRID)      # and with the filler of one wall on one side
    if ends < 1:
        raise ValueError(tr("one square of the grid with its {pad:g} mm of filler does not fit a "
                            "bed of {bed:g} mm").format(pad=pad, bed=room + BED_SPARE))
    if total * GRID + 2.0 * pad <= room:         # the whole of this axis is one piece
        return [total]
    n = max(2, int(math.ceil(total / float(ends))))
    while 2.0 * ends + (n - 2) * plain < total:
        n += 1
    n = min(n, total)                            # a piece without a square in it is no piece
    if n < 2:
        raise ValueError(tr("one square of the grid with its {pad:g} mm of filler does not fit a "
                            "bed of {bed:g} mm").format(pad=pad, bed=room + BED_SPARE))
    base, extra = divmod(total, n)
    counts = [base + (1 if i < extra else 0) for i in range(n)]
    caps = [ends] + [plain] * (n - 2) + [ends]
    for end in (0, n - 1):                       # the ends carry the filler and may be too full:
        while counts[end] > caps[end]:           # a square goes to the piece with the most room
            spare = max(range(n), key=lambda i: caps[i] - counts[i])
            if caps[spare] - counts[spare] < 1:
                break                            # left, which cannot happen and leaves it square
            counts[end] -= 1
            counts[spare] += 1
    return counts


def drawer_layout(drawer_w, drawer_d, bed_w, bed_d, clearance=CLEAR_DEFAULT) -> dict:
    """How a drawer of `drawer_w` by `drawer_d` is filled with squares of the grid, and into how
    few pieces that is cut so that every piece prints on a bed of `bed_w` by `bed_d`.

    A drawer is hardly ever a whole number of squares, so what is left over becomes filler against
    the wall: `cols` squares fit across and `rows` down, and the millimetres that are left (`pad_x`
    and `pad_y`, half of them on each side) become solid strips on the edges that face the wall.
    The squares are cut into pieces on the boundaries of the squares only, in as few pieces along
    each axis as the bed allows, every piece with its squares and the filler it carries within the
    bed less `BED_SPARE` millimetres: nine squares across a 220 millimetre bed are five and four.

    The answer is a dict with `cols`, `rows`, `pad_x`, `pad_y` and `pieces`, a list of dicts from
    the front to the back and in every one of them from the left to the right, every piece with the
    first square it holds (`col0`, `row0`), how many it holds (`cols`, `rows`), the filler it
    carries on each of its edges (`pad_left`, `pad_right`, `pad_front`, `pad_back`) and its size.
    A drawer smaller than one square, or a bed too small for one square with its filler, is a
    ValueError: there is nothing to print there.
    """
    w, d = float(drawer_w), float(drawer_d)
    bx, by = max(1.0, float(bed_w)), max(1.0, float(bed_d))
    clear = _clamp(clearance, CLEAR_MIN, CLEAR_MAX)
    room_x, room_y = bx - BED_SPARE, by - BED_SPARE
    span_x, span_y = w - 2.0 * clear, d - 2.0 * clear
    cols, rows = int((span_x + 1e-9) // GRID), int((span_y + 1e-9) // GRID)
    if cols < 1 or rows < 1:
        raise ValueError(tr("a drawer of {w:g} by {d:g} mm is smaller than one square of the "
                            "grid").format(w=w, d=d))
    pad_x = 0.5 * (span_x - cols * GRID)
    pad_y = 0.5 * (span_y - rows * GRID)
    cuts_x, cuts_y = _axis_split(cols, pad_x, room_x), _axis_split(rows, pad_y, room_y)
    pieces, r0 = [], 0
    for nr in cuts_y:
        c0 = 0
        for nc in cuts_x:
            left, right, front, back = c0 == 0, c0 + nc == cols, r0 == 0, r0 + nr == rows
            pl, pr = (pad_x if left else 0.0), (pad_x if right else 0.0)
            pf, pb = (pad_y if front else 0.0), (pad_y if back else 0.0)
            pieces.append({"col0": c0, "cols": nc, "row0": r0, "rows": nr,
                           "pad_left": pl, "pad_right": pr, "pad_front": pf, "pad_back": pb,
                           "size": (nc * GRID + pl + pr, nr * GRID + pf + pb)})
            c0 += nc
        r0 += nr
    return {"cols": cols, "rows": rows, "pad_x": pad_x, "pad_y": pad_y, "pieces": pieces}


def _cusp(x, y, sx, sy, over=0.0) -> mf.Manifold:
    """The bite a rounded corner takes: the square of `PLATE_RADIUS` at the corner `x`, `y`, which
    opens away from `sx`, `sy`, less the quarter-round that fills it.

    One shape does both jobs a set of pieces needs: added to a plate whose corner is rounded it
    makes that corner square again where two pieces butt, and taken away at a corner of the whole
    set it rounds it. It stands `over` millimetres past the top and the bottom of the plate when it
    cuts, and no further when it fills, so nothing sticks out of a piece that is filled. The round
    is a cylinder of `SEGMENTS` sides, which lies just inside the arc of a plate, so a corner made
    square again is square and nothing of the old rounding is left in it.
    """
    r, high = PLATE_RADIUS, PLATE_HEIGHT + 2.0 * over
    box = mf.Manifold.cube([r, r, high]).translate((min(x, x + sx * r), min(y, y + sy * r),
                                                    -over))
    arc = mf.Manifold.cylinder(high, r, circular_segments=SEGMENTS).translate(
        (x + sx * r, y + sy * r, -over))
    return box - arc


def _joint_shape(play=0.0) -> mf.CrossSection:
    """The plan of one joint as a double dovetail across it, `play` millimetres narrower on every
    side than the slot it drops into, which is nothing at all for the slot itself.

    The joint runs along y at x = 0 and the key is drawn across it: `KEY_WIDTH` millimetres wide
    where it reaches into the two pieces and `KEY_WAIST` across the joint itself, so both ends are
    wider than the middle and the two pieces cannot be pulled apart.
    """
    loop = [[-KEY_DEPTH, -0.5 * KEY_WIDTH], [0.0, -0.5 * KEY_WAIST],
            [KEY_DEPTH, -0.5 * KEY_WIDTH], [KEY_DEPTH, 0.5 * KEY_WIDTH],
            [0.0, 0.5 * KEY_WAIST], [-KEY_DEPTH, 0.5 * KEY_WIDTH]]
    shape = mf.CrossSection([loop])
    return shape if play <= 0.0 else shape.offset(-play, mf.JoinType.Round, 2.0)


def _joint_solid(play, along, over=0.0) -> mf.Manifold:
    """The double dovetail of one joint as a solid, standing on `z = 0`: the key is `KEY_HEIGHT`
    high and `play` millimetres smaller on every side than its slot; the slot (`over` > 0) is
    carried `over` millimetres under the plate, so it opens at the bottom, and reaches `play`
    above the key. The key goes in from below, with the plate lying on its top, and the wall above
    the slot stays whole, so nothing of the joint shows from above or stands in a square."""
    if over > 0.0:
        high, z0 = KEY_HEIGHT + play + over, -over
    else:
        high, z0 = KEY_HEIGHT, 0.0
    solid = mf.Manifold.extrude(_joint_shape(play if over <= 0.0 else 0.0), high).translate(
        (0.0, 0.0, z0))
    return solid if along == "y" else solid.rotate((0.0, 0.0, 90.0))


def _piece_frame(pc, lay):
    """Where one piece of a layout sits in the drawer: the plan of the drawer runs from 0 to the
    width of the drawer less twice the clearance, and the squares of the first band start where the
    filler of the wall ends. `(x0, y0, x1, y1)` of the squares of the piece, and which of its four
    bands it is: left, right, front and back."""
    x0 = lay["pad_x"] + pc["col0"] * GRID
    y0 = lay["pad_y"] + pc["row0"] * GRID
    return (x0, y0, x0 + pc["cols"] * GRID, y0 + pc["rows"] * GRID,
            pc["col0"] == 0, pc["col0"] + pc["cols"] == lay["cols"],
            pc["row0"] == 0, pc["row0"] + pc["rows"] == lay["rows"])


def _facing(pc, lay, side):
    """The piece that faces this one across the edge `side`, or `None` when that edge is the edge of
    the whole set. The pieces are cut on the boundaries of the squares, so the piece across an edge
    is the one that starts or ends where this one does, in the same band of the other axis."""
    for other in lay["pieces"]:
        if other is pc:
            continue
        if side in ("left", "right"):
            if other["row0"] != pc["row0"]:
                continue
            if side == "right" and other["col0"] == pc["col0"] + pc["cols"]:
                return other
            if side == "left" and other["col0"] + other["cols"] == pc["col0"]:
                return other
        else:
            if other["col0"] != pc["col0"]:
                continue
            if side == "back" and other["row0"] == pc["row0"] + pc["rows"]:
                return other
            if side == "front" and other["row0"] + other["rows"] == pc["row0"]:
                return other
    return None


def _piece_joints(pc, lay):
    """The joints of one piece of a layout: where it faces another piece, one across the middle of
    the edge the two share, as `(x, y, along)` with `along` the direction the joint runs in - `y`
    where the cut is between two columns, `x` where it is between two rows.

    The joint lies on the boundary of two squares in the middle of the edge, in the wall between
    them, which is the only plastic a baseplate has there: in the middle of a square it would stand
    in the hole of a bin foot. An edge carries a joint only when it is `JOINT_MIN` squares or more
    long, and only when both pieces across it are `JOINT_ACROSS` squares or more deep. The two
    pieces share the joint, so both have to agree on it: this is asked of the piece and of the
    piece across the edge alike.
    """
    x0, y0, x1, y1, left, right, front, back = _piece_frame(pc, lay)
    out = []
    # the boundary of two squares nearest to the middle of the edge
    mid_y = y0 + (pc["rows"] // 2) * GRID
    mid_x = x0 + (pc["cols"] // 2) * GRID
    for side, x, y, along, edge in (("right", x1, mid_y, "y", right),
                                    ("left", x0, mid_y, "y", left),
                                    ("back", mid_x, y1, "x", back),
                                    ("front", mid_x, y0, "x", front)):
        if edge:
            continue                        # the edge of the whole set, which faces the drawer
        mate = _facing(pc, lay, side)
        if mate is None:
            continue
        long_edge = pc["rows"] if along == "y" else pc["cols"]
        across = min(pc["cols"], mate["cols"]) if along == "y" else min(pc["rows"], mate["rows"])
        if long_edge >= JOINT_MIN and across >= JOINT_ACROSS:
            out.append((x, y, along))
    return out


def _joints(lay):
    """Every joint of a layout, once: the middle of every edge two pieces share that carries a
    joint, as `(x, y, along)` in the plan of the drawer."""
    out, seen = [], set()
    for pc in lay["pieces"]:
        for joint in _piece_joints(pc, lay):
            spot = (round(joint[0], 6), round(joint[1], 6))
            if spot not in seen:
                seen.add(spot)
                out.append(joint)
    return out


def _drawer_piece(pc, lay, joints=True) -> mf.Manifold:
    """One piece of a drawer: the baseplate of its squares with a solid strip of filler on every
    edge that faces the wall of the drawer, standing on `z = 0` where the piece sits in the drawer.

    The corners of the whole set are rounded with `PLATE_RADIUS`, as the corners of a baseplate
    are; the corners between two pieces are square again, so the pieces butt against each other and
    the set is one plate without a gap in it. The filler is what the drawer is left over by: a
    strip `PLATE_HEIGHT` high with a flat top, on which a bin stands as well as on the squares.
    With `joints` the half of every joint on this piece is cut clean through, so the key of a joint
    drops into the two pieces at once and holds them together.
    """
    x0, y0, x1, y1, left, right, front, back = _piece_frame(pc, lay)
    pl, pr, pf, pb = (pc["pad_left"], pc["pad_right"], pc["pad_front"], pc["pad_back"])
    y_low, y_high = y0 - pf, y1 + pb
    strips = []
    for pad, x in ((pl, x0 - pl), (pr, x1)):
        if pad > 0.0:
            strips.append(mf.Manifold.cube([pad, y_high - y_low, PLATE_HEIGHT])
                          .translate((x, y_low, 0.0)))
    for pad, y in ((pf, y0 - pf), (pb, y1)):
        if pad > 0.0:
            strips.append(mf.Manifold.cube([x1 - x0 + pl + pr, pad, PLATE_HEIGHT])
                          .translate((x0 - pl, y, 0.0)))
    body = gridfinity_baseplate(pc["cols"], pc["rows"]).translate((0.5 * (x0 + x1),
                                                                   0.5 * (y0 + y1), 0.0))
    filler = mf.Manifold.batch_boolean(strips, mf.OpType.Add) if strips else None
    if filler is not None:
        body = body + filler
    for (px, py), sx, sy in (((x0, y0), 1.0, 1.0), ((x1, y0), -1.0, 1.0),
                             ((x1, y1), -1.0, -1.0), ((x0, y1), 1.0, -1.0)):
        across = (sx > 0.0 and left and pl <= 0.0) or (sx < 0.0 and right and pr <= 0.0)
        down = (sy > 0.0 and front and pf <= 0.0) or (sy < 0.0 and back and pb <= 0.0)
        if not (across and down):
            body = body + _cusp(px, py, sx, sy)      # square, so the pieces butt together
    if filler is not None:
        for (fx, fy), sx, sy, px_, py_ in (((x0 - pl, y0 - pf), 1.0, 1.0, pl, pf),
                                           ((x1 + pr, y0 - pf), -1.0, 1.0, pr, pf),
                                           ((x1 + pr, y1 + pb), -1.0, -1.0, pr, pb),
                                           ((x0 - pl, y1 + pb), 1.0, -1.0, pl, pb)):
            on_x = (sx > 0.0 and left) or (sx < 0.0 and right)
            on_y = (sy > 0.0 and front) or (sy < 0.0 and back)
            if on_x and on_y and (px_ > 0.0 or py_ > 0.0):
                # a corner of the whole set that the filler makes: round it, and cut in the filler
                # alone, so a rounding never reaches into the plate and opens one of its holes
                body = body - (_cusp(fx, fy, sx, sy, MARGIN) ^ filler)
    cuts = [_joint_solid(0.0, along, MARGIN).translate((x, y, 0.0))
            for x, y, along in (_piece_joints(pc, lay) if joints else [])]
    return body - mf.Manifold.batch_boolean(cuts, mf.OpType.Add) if cuts else body


def assembled(drawer_w, drawer_d, bed_w, bed_d, clearance=CLEAR_DEFAULT, joints=True):
    """The pieces a drawer is filled with, each where it sits in the drawer, so that together they
    fill the drawer less `clearance` millimetres all round: `(name, solid)` of every piece from the
    front to the back, and then of every key when `joints`.

    Every piece is a baseplate of its own squares with the filler of the wall of the drawer on the
    edges that face it, standing on `z = 0` in the plan of the drawer, which runs from 0 to the
    width of the drawer less twice the clearance. The keys are loose parts that lie in the slots of
    the joints they hold together, so a key can be tried against the two pieces it belongs to.
    """
    lay = drawer_layout(drawer_w, drawer_d, bed_w, bed_d, clearance)
    base, key = tr("Gridfinity baseplate"), tr("Gridfinity key")
    out = [("{base} {n}".format(base=base, n=i + 1), _drawer_piece(pc, lay, joints))
           for i, pc in enumerate(lay["pieces"])]
    if joints:
        for i, (x, y, along) in enumerate(_joints(lay)):
            solid = _joint_solid(KEY_PLAY, along).translate((x, y, 0.0))
            out.append(("{key} {n}".format(key=key, n=i + 1), solid))
    return out


def _on_bed(parts, bed_w, bed_d):
    """The parts side by side on the bed, so they print: a row of them along x until the bed is
    full and then a new row, every one standing on `z = 0` and `BED_GAP` millimetres clear of its
    neighbours and of the edge of the bed."""
    out, x, y, deep = [], 0.0, 0.0, 0.0
    for name, m in parts:
        b = np.asarray(m.bounding_box(), dtype=float)
        w, d = float(b[3] - b[0]), float(b[4] - b[1])
        if x > 0.0 and x + BED_GAP + w > bed_w:
            x, y, deep = 0.0, y + deep + BED_GAP, 0.0
        out.append((name, m.translate((x - float(b[0]), y - float(b[1]), -float(b[2])))))
        x += w + BED_GAP
        deep = max(deep, d)
    return out


def fitted_baseplate(drawer_w, drawer_d, bed_w, bed_d, clearance=CLEAR_DEFAULT, joints=True):
    """A baseplate that fills a drawer of `drawer_w` by `drawer_d` on a bed of `bed_w` by `bed_d`,
    as the `(name, solid)` of every piece it prints as and of every key of its joints.

    This is `assembled` in the plan of the drawer laid out to print instead: the pieces side by side
    on the bed with `BED_GAP` millimetres between them, none of them stacked, each lying on
    `z = 0`. Every piece fits the bed with `BED_SPARE` millimetres to spare, which is what
    `drawer_layout` cut it for, so a drawer of any size prints on any bed.
    """
    return _on_bed(assembled(drawer_w, drawer_d, bed_w, bed_d, clearance, joints), bed_w, bed_d)