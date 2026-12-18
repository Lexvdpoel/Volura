"""Project boxes: the computational core for an enclosure with a fitting lid.

No Qt in this file. It gives the base and the lid of a box as two closed volumes, so it can
be tested on its own and reused in the model and the export.

A **project box** is a tray with an open top and a lid that slides over it. The user says
how big the **inside** has to be, because that is what must fit: the electronics. The wall
and the floor are added around that, so the box stands `length + 2 × wall` wide,
`width + 2 × wall` deep and `floor + height` high on the bed. The vertical corners are
rounded with `radius`, which is nicer to hold and stronger than a sharp corner; the inside
follows with `radius − wall`, so the wall stays the same thickness all the way round.

The lid is a plate of the same outline with a **lip** on its underside: a ring as thick as
the wall and `lip` millimetres high, that goes into the opening. Its outside is the opening
shrunk by the `clearance` on every side, the little room a printed part needs to slide into
another printed part; a lip without clearance is printed tight and the lid stays stuck.

The lid comes back **flipped for printing**: its flat top lies on the bed and the lip stands
up, so nothing hangs in the air and both parts print without support.

With `screws` the box also gets **screw posts**: a round post in every inside corner with a
blind pilot hole, and a clearance hole through the lid above it, so the lid is screwed on
instead of only pressed in. The lip of the lid runs along the wall right through the corner,
so it is cut away around every post.

With `vents` the two long walls get **vent slots**: `vents` vertical slots through each wall,
evenly spaced and centred along the length, that stop below where the lip of the lid comes
down, so the lid never covers them and the air inside the box can change.

With `board` the floor gets **board standoffs**: one round standoff with a pilot hole under
every mounting hole of a common circuit board (`BOARDS`), `board_height` millimetres high, so
the board is screwed down with its parts clear of the floor. The board lies in the middle of
the box, along its length, or turned a quarter when it only fits that way. `board` is also a
:class:`kicad_board.Board`, read from a `.kicad_pcb` file: then every hole picks its own screw
from its diameter and the walls get an **opening** for every connector at the edge of the
board, sized by :func:`connector_openings` and clamped below the lip of the lid.
"""
from __future__ import annotations

import manifold3d as mf

from .i18n import tr
from . import kicad_board, threads

#: the thinnest wall, floor and lid that still print as more than one line of plastic
WALL_MIN, FLOOR_MIN, LID_MIN = 0.8, 0.4, 0.4
#: the largest clearance between the lip and the wall, above which the lid falls in
CLEARANCE_MAX = 1.0
#: the screw sizes the box offers posts for; a bigger screw needs a post wider than most
#: boxes have room for in a corner
SCREW_SIZES = ("M2", "M2.5", "M3", "M4")
#: a post is this many times the nominal screw diameter wide, its pilot hole this many
POST_OVER_SCREW, PILOT_OVER_SCREW = 2.2, 0.8
#: mm of plastic that stays above the floor around a pilot hole
POST_FLOOR = 1.0
#: mm a post runs into the two walls of its corner; without that it only touches them, and the
#: line where a cylinder touches a wall is a sliver the model cannot close
POST_BITE = 0.5
#: the straight pieces a post, a pilot hole or a screw hole is approximated with
SEGMENTS = 48
#: the vent slots in the long walls: how wide they are, how far above the floor they start
#: and how far below the top edge of the base minus the lip they stop
VENT_WIDTH, VENT_BOTTOM, VENT_TOP = 2.0, 3.0, 3.0
#: the shortest slot worth cutting, and the most slots one wall can carry
VENT_MIN_H, VENTS_MAX = 3.0, 20
#: the room a slot keeps from the inside corners: from a post when there is one, from the
#: rounding of the corner when there is none
VENT_POST_CLEAR, VENT_CORNER_CLEAR = 2.0, 3.0
#: common circuit boards: the size of the board, its mounting holes from the corner with the
#: first hole of the drawing (x along the length), and the screw that goes through them
BOARDS = {
    "Arduino Uno": (68.6, 53.3, ((14.0, 2.5), (15.3, 50.7), (66.1, 7.6), (66.1, 35.5)), "M3"),
    "Arduino Mega": (101.6, 53.3, ((14.0, 2.5), (15.3, 50.7), (66.1, 7.6), (66.1, 35.5),
                                   (90.2, 50.7), (96.5, 2.5)), "M3"),
    "Raspberry Pi 4 / 5": (85.0, 56.0, ((3.5, 3.5), (61.5, 3.5), (3.5, 52.5), (61.5, 52.5)),
                           "M2.5"),
    "Raspberry Pi Zero": (65.0, 30.0, ((3.5, 3.5), (61.5, 3.5), (3.5, 26.5), (61.5, 26.5)),
                          "M2.5"),
    "Raspberry Pi Pico": (51.0, 21.0, ((2.0, 4.8), (2.0, 16.2), (49.0, 4.8), (49.0, 16.2)), "M2"),
}
#: mm of standoff under a board: the lowest that keeps the pins under it off the floor
BOARD_HEIGHT_MIN, BOARD_HEIGHT_MAX = 2.0, 30.0
#: how high the board stands above the floor when nothing else says (mm), as project_box defaults
BOARD_HEIGHT_DEFAULT = 5.0
#: the inside height a box around a board is never lower than (mm)
BOARD_BOX_HEIGHT_MIN = 15.0
#: mm an opening for a connector is wider than its courtyard at both ends and higher than the
#: connector, so the housing of the plug finds room in the wall and not only its tip
OPENING_MARGIN = 1.0
#: the sides of the box a connector on the board ends up on when the board is turned a quarter
_TURNED_SIDES = {"left": "bottom", "bottom": "right", "right": "top", "top": "left"}


def rounded_rect(length, width, radius) -> mf.CrossSection:
    """A rectangle `length` × `width` with corners of `radius`, centred on the origin.

    The corners are made by inflating a smaller rectangle: `offset` with `JoinType.Round`
    replaces every corner by an arc and moves every side out by `radius`, so the outline is
    exactly `length` × `width` along the flat sides. A radius over half the shortest side is
    taken as half of it, which gives a stadium or a circle instead of a contour that crosses
    itself.
    """
    L, W = float(length), float(width)
    r = max(0.0, min(float(radius), 0.5 * min(L, W)))
    if r == 0.0:
        return mf.CrossSection.square((max(L, 0.0), max(W, 0.0)), True)
    if L <= 2.0 * r and W <= 2.0 * r:            # nothing left of the rectangle: a circle
        return mf.CrossSection.circle(r)
    return mf.CrossSection.square((max(L - 2.0 * r, 0.0), max(W - 2.0 * r, 0.0)), True) \
        .offset(r, mf.JoinType.Round, 2.0)


def _cylinders(centres, height, radius, z) -> mf.Manifold:
    """The four corners together: a cylinder of `radius` and `height` on every centre in
    `centres`, standing on `z`, unioned into one solid. Posts, pilot holes and the room the
    lip makes for them are all the same cylinder four times."""
    return mf.Manifold.batch_boolean(
        [mf.Manifold.cylinder(height, radius, radius, SEGMENTS).translate((x, y, z))
         for x, y in centres], mf.OpType.Add)


def _vent_slots(centres, height, z, depth) -> mf.Manifold:
    """The vent slots together: a slab `VENT_WIDTH` wide, `height` high and `depth` deep on
    every x in `centres`, standing on `z`, unioned into one solid. A slab reaches across the
    whole box, so it cuts the same slot through both long walls at once."""
    return mf.Manifold.batch_boolean(
        [mf.Manifold.cube([VENT_WIDTH, depth, height])
         .translate((x - 0.5 * VENT_WIDTH, -0.5 * depth, z)) for x in centres], mf.OpType.Add)


def _screw_for(diameter) -> float:
    """The nominal screw diameter for a mounting hole of `diameter`: a hole of at most 2.4 mm
    takes an M2, of at most 2.9 an M2.5, of at most 3.5 an M3 and a bigger one an M4."""
    for limit, nominal in ((2.4, 2.0), (2.9, 2.5), (3.5, 3.0)):
        if diameter <= limit:
            return nominal
    return 4.0


def _board_holes(board) -> tuple:
    """(width, height, holes) of a board: `holes` are (x, y, nominal) in the frame of the
    board, the nominal the screw that goes through the hole. A board of `BOARDS` takes the one
    screw of its entry; a :class:`kicad_board.Board` picks the screw for every hole from the
    hole's own diameter. A name that is not in `BOARDS` is refused with a ValueError."""
    if not isinstance(board, str):
        bl, bw = board.size
        return float(bl), float(bw), [(x, y, _screw_for(d)) for x, y, d in board.holes]
    if board not in BOARDS:
        raise ValueError(tr("unknown board {board}").format(board=board))
    bl, bw, holes, screw = BOARDS[board]
    nominal = float(screw[1:])
    return bl, bw, [(x, y, nominal) for x, y in holes]


def board_places(board, length, width) -> list:
    """The mounting holes of `board` in a box of `length` by `width` inside, centred on the origin.

    `board` is a name of `BOARDS` or a :class:`kicad_board.Board`. The board lies in the middle
    along the length of the box, or turned a quarter when only that way fits; a board that fits
    neither way, or one that is not in `BOARDS`, is refused with a ValueError.
    """
    bl, bw, holes = _board_holes(board)
    L, W = float(length), float(width)
    if bl <= L and bw <= W:
        return [(x - 0.5 * bl, y - 0.5 * bw) for x, y, _n in holes]
    if bw <= L and bl <= W:
        # a quarter turn: the length of the board along the width of the box
        return [(0.5 * bw - y, x - 0.5 * bl) for x, y, _n in holes]
    if isinstance(board, str):
        raise ValueError(tr("The {board} ({l:g} x {w:g} mm) does not fit in this box.")
                         .format(board=board, l=bl, w=bw))
    raise ValueError(tr("The board ({l:g} x {w:g} mm) does not fit in this box.")
                     .format(l=bl, w=bw))


def board_box_size(board, gap=1.0, height=None) -> dict:
    """The inside of the box a board needs, as a dict of length, width and height in mm.

    `board` is a :class:`kicad_board.Board` or a name of `BOARDS`. The board lies flat with
    `gap` millimetres of room on every side, so the length and the width are the board plus
    twice the gap. The height, when it is not given, is the standoffs
    (:data:`BOARD_HEIGHT_DEFAULT` millimetres) plus the board with its thickness plus the
    tallest connector at its edge, with 5 mm of room above; it is never lower than
    :data:`BOARD_BOX_HEIGHT_MIN` millimetres.
    """
    if isinstance(board, str):
        if board not in BOARDS:
            raise ValueError(tr("unknown board {board}").format(board=board))
        bl, bw = BOARDS[board][0], BOARDS[board][1]
        thickness, tallest = kicad_board.THICKNESS_DEFAULT, 0.0
    else:
        bl, bw = board.size
        thickness = board.thickness
        tallest = max([con.z_top for con in board.connectors] or [0.0])
    if height is None:
        height = max(BOARD_BOX_HEIGHT_MIN,
                     BOARD_HEIGHT_DEFAULT + thickness + max(tallest, 0.0) + 5.0)
    return {"length": bl + 2.0 * float(gap), "width": bw + 2.0 * float(gap),
            "height": float(height)}


def _connector_ends(con, bl, bw, m=OPENING_MARGIN) -> list:
    """The two points of the courtyard of a connector on its side of the board, `m`
    millimetres past each end, in the frame of the board."""
    if con.side == "left":
        return [(0.0, con.start - m), (0.0, con.end + m)]
    if con.side == "right":
        return [(bl, con.start - m), (bl, con.end + m)]
    if con.side == "bottom":
        return [(con.start - m, 0.0), (con.end + m, 0.0)]
    return [(con.start - m, bw), (con.end + m, bw)]


def connector_openings(board, length, width, board_height, floor, gap=1.0,
                       wall=2.0, lip=3.0, height=None) -> list:
    """The openings the edge connectors of a :class:`kicad_board.Board` need in the walls of
    the box, one box-shaped cut per connector, as a dict each.

    The board is centred in the box, or turned a quarter when only that way fits, so `gap`
    (the room between the board and the wall) sets no position here; it is there because the
    box is sized around the board with it. Every dict holds the side of the box the cut goes
    through, the bounds of the cut (`x0`, `x1`, `y0`, `y1`, `z0`, `z1`), the `kind` of the
    connector and a `note`: "" or the text that the opening was lowered to stay under the lid.

    The cut runs along the side of the connector from `OPENING_MARGIN` before its start to as
    far past its end, and from the top of the board (a connector on the back of it, from below
    the board up to it) up to the height of its opening and `OPENING_MARGIN` more, and through the wall of `wall` millimetres
    plus 1 mm on both sides. When the opening would reach above where the lip of the lid comes
    down - `height` and `lip` say where that is - it is clamped below the lip and the `note`
    says so; with `height` None nothing is clamped.
    """
    bl, bw = float(board.size[0]), float(board.size[1])
    L, W = float(length), float(width)
    if bl <= L and bw <= W:
        turn = False
    elif bw <= L and bl <= W:
        turn = True
    else:
        raise ValueError(tr("The board ({l:g} x {w:g} mm) does not fit in this box.")
                         .format(l=bl, w=bw))
    t, f, bh = float(wall), float(floor), float(board_height)
    top = None if height is None else f + float(height) - float(lip)
    out = []
    for con in board.connectors:
        side = _TURNED_SIDES[con.side] if turn else con.side
        # the two ends of the courtyard, mapped to the box the way the holes are
        ends = [(0.5 * bw - y, x - 0.5 * bl) if turn else (x - 0.5 * bl, y - 0.5 * bw)
                for x, y in _connector_ends(con, bl, bw)]
        if side in ("left", "right"):
            y0, y1 = sorted(e[1] for e in ends)
            x0, x1 = ((-(0.5 * L + t) - 1.0, -(0.5 * L) + 1.0) if side == "left"
                      else (0.5 * L - 1.0, 0.5 * L + t + 1.0))
        else:
            x0, x1 = sorted(e[0] for e in ends)
            y0, y1 = ((-(0.5 * W + t) - 1.0, -(0.5 * W) + 1.0) if side == "bottom"
                      else (0.5 * W - 1.0, 0.5 * W + t + 1.0))
        if con.z_top >= 0.0:                     # the connector stands over the board
            z0 = f + bh + board.thickness - 0.5
            z1 = z0 + con.z_top + 0.5 + OPENING_MARGIN
        else:                                    # it hangs below the board, on its back
            z0 = max(f, f + bh - abs(con.z_top))
            z1 = f + bh
        note = ""
        if top is not None and z1 > top:
            z1, note = top, tr("the {kind} opening was lowered to stay under the lid") \
                .format(kind=con.kind if con.kind != "other" else con.ref)
        if z1 <= z0:                             # no room left under the lid at all
            continue
        out.append({"side": side, "x0": x0, "x1": x1, "y0": y0, "y1": y1,
                    "z0": z0, "z1": z1, "kind": con.kind, "note": note})
    return out


def project_box(length=80, width=50, height=30, wall=2.0, floor=2.0, radius=3.0,
                lid=2.0, lip=3.0, clearance=0.2,
                screws=None, vents=0, board=None,
                board_height=5.0) -> tuple[mf.Manifold, mf.Manifold]:
    """A printed enclosure with a fitting lid: the base and the lid, side by side on the bed.

    `length`, `width` and `height` are the **inside** of the box, what the electronics need;
    `wall` is the thickness of the sides and of the lip, `floor` the thickness of the bottom
    and `lid` the thickness of the plate. `radius` rounds the vertical corners outside,
    `radius − wall` inside. The lid is a plate of the same outline as the base with a lip of
    `lip` millimetres on its underside, which slides into the opening with `clearance`
    millimetres of room on every side.

    `screws` is None or "" for a box without posts, or one of `threads.SCREW_HOLES`: then the
    base gets a round post in every inside corner and the lid a clearance hole above it.
    `vents` is the number of slots cut through each of the two long walls, 0 for a box with
    closed walls. `board` is None or "" for an empty floor, or one of `BOARDS`: then a standoff
    of `board_height` millimetres with a pilot hole stands under every mounting hole of it. It
    is also a :class:`kicad_board.Board`: then every hole picks its screw from its own
    diameter and the walls get an opening for every connector at the edge of the board.

    Both parts stand on `z = 0` and are centred on the origin in plan. The base is the tray
    with its open top up; the lid is flipped for printing, so its flat top lies on the bed
    and the lip points up.
    """
    L, W, H = float(length), float(width), float(height)
    if L <= 0.0 or W <= 0.0 or H <= 0.0:
        raise ValueError(tr("The inside dimensions must be greater than zero."))
    t = float(wall)
    if t < WALL_MIN:
        raise ValueError(tr("The wall must be at least {wall} mm.").format(wall=WALL_MIN))
    f = float(floor)
    if f < FLOOR_MIN:
        raise ValueError(tr("The floor must be at least {floor} mm.").format(floor=FLOOR_MIN))
    plate_t = float(lid)
    if plate_t < LID_MIN:
        raise ValueError(tr("The lid must be at least {lid} mm.").format(lid=LID_MIN))
    c = float(clearance)
    if c < 0.0 or c > CLEARANCE_MAX:
        raise ValueError(tr("The clearance must be between 0 and 1 mm."))
    lip_h = float(lip)
    if lip_h < 0.0:
        raise ValueError(tr("The lip may not be negative."))
    if lip_h >= H:
        raise ValueError(tr("The lip must be lower than the inside height."))
    r = float(radius)
    if r < 0.0:
        raise ValueError(tr("The corner radius may not be negative."))
    size = str(screws or "").strip()
    if size and size not in threads.SCREW_HOLES:
        raise ValueError(tr("unknown screw size {size}").format(size=size))
    nominal = float(size[1:]) if size else 0.0
    post_d = POST_OVER_SCREW * nominal
    if size and post_d > 0.5 * min(L, W):
        raise ValueError(tr("The screw posts do not fit in this box."))
    board = board if not isinstance(board, str) else str(board or "").strip()
    places = board_places(board, L, W) if board else []
    board_h = float(board_height)
    if places and not (BOARD_HEIGHT_MIN <= board_h <= BOARD_HEIGHT_MAX and board_h < H):
        raise ValueError(tr("The board standoffs must be {lo:g} to {hi:g} mm and lower than "
                            "the box.").format(lo=BOARD_HEIGHT_MIN, hi=BOARD_HEIGHT_MAX))
    n_vents = int(vents or 0)
    if n_vents < 0 or n_vents > VENTS_MAX:
        raise ValueError(tr("the number of vent slots must be 0 to {max}")
                         .format(max=VENTS_MAX))

    # the tray: the outer block with the inside cut out of it, past the top so it stays open
    outline = rounded_rect(L + 2.0 * t, W + 2.0 * t, r)
    shell = mf.Manifold.extrude(outline, f + H)
    cavity = mf.Manifold.extrude(rounded_rect(L, W, max(0.0, r - t)), H + t) \
        .translate((0.0, 0.0, f))
    base = shell - cavity

    # the screw posts stand in the inside corners, so wide that they run into both walls; the
    # lid is centred on the same origin, so its holes are on the same four points
    bite = min(POST_BITE, t)
    centres = [(sx * (0.5 * L - 0.5 * post_d + bite), sy * (0.5 * W - 0.5 * post_d + bite))
               for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)] if size else []
    if centres:
        # a post reaches up to the top edge of the base minus the lip, where the lid comes down
        post_h = H - lip_h
        base = base + _cylinders(centres, post_h, 0.5 * post_d, f) \
            - _cylinders(centres, post_h - POST_FLOOR + 1.0,
                         0.5 * PILOT_OVER_SCREW * nominal, f + POST_FLOOR)

    if places:
        # a standoff under every mounting hole of the board, as wide as a corner post for the
        # same screw and with the same pilot hole, so a self-tapping screw holds the board; a
        # KiCad board picks the screw of every hole from the hole itself
        specs = _board_holes(board)[2]
        posts = mf.Manifold.batch_boolean(
            [mf.Manifold.cylinder(board_h, 0.5 * POST_OVER_SCREW * n, 0.5 * POST_OVER_SCREW * n,
                                  SEGMENTS).translate((x, y, f))
             for (x, y), (_hx, _hy, n) in zip(places, specs)], mf.OpType.Add)
        pilots = mf.Manifold.batch_boolean(
            [mf.Manifold.cylinder(board_h + 1.0, 0.5 * PILOT_OVER_SCREW * n,
                                  0.5 * PILOT_OVER_SCREW * n, SEGMENTS)
             .translate((x, y, f + min(POST_FLOOR, 0.5 * board_h)))
             for (x, y), (_hx, _hy, n) in zip(places, specs)], mf.OpType.Add)
        base = base + posts - pilots

    if isinstance(board, kicad_board.Board):
        # an opening through the wall for every connector at the edge of the board, kept
        # below the lip of the lid
        for op in connector_openings(board, L, W, board_h, f, wall=t, lip=lip_h, height=H):
            base = base - mf.Manifold.cube([op["x1"] - op["x0"], op["y1"] - op["y0"],
                                            op["z1"] - op["z0"]]) \
                .translate((op["x0"], op["y0"], op["z0"]))

    # the vent slots go straight through both long walls, so the air in the box can change;
    # they stop where the lip of the lid comes down, and the lid itself is not touched
    if n_vents:
        slot_h = H - lip_h - VENT_BOTTOM - VENT_TOP
        # the slots stay clear of the inside corners: of the posts when the box has them, of
        # the rounding of the corners when it does not
        clear = (post_d + VENT_POST_CLEAR) if size else (VENT_CORNER_CLEAR + r)
        span = L - 2.0 * clear - VENT_WIDTH     # the room the centres of the slots may use
        pitch = span / (n_vents - 1) if n_vents > 1 else 0.0
        if slot_h < VENT_MIN_H or span < 0.0 or (n_vents > 1 and pitch < 2.0 * VENT_WIDTH):
            raise ValueError(tr("The vent slots do not fit in this box."))
        base = base - _vent_slots([(i - 0.5 * (n_vents - 1)) * pitch for i in range(n_vents)],
                                  slot_h, f + VENT_BOTTOM, W + 2.0 * t + 2.0)

    # the lid: the plate on the bed, the lip above it, so both print without support
    top = mf.Manifold.extrude(outline, plate_t)
    if lip_h > 0.0:
        lip_out = rounded_rect(L - 2.0 * c, W - 2.0 * c, max(0.0, r - t - c))
        lip_in = rounded_rect(L - 2.0 * (c + t), W - 2.0 * (c + t), max(0.0, r - 2.0 * t - c))
        ring = mf.Manifold.extrude(lip_out, lip_h) \
            - mf.Manifold.extrude(lip_in, lip_h + 2.0).translate((0.0, 0.0, -1.0))
        if centres:
            # the ring runs along the wall and straight through the corners, so it steps
            # around every post: the post with the clearance of the lid on every side
            ring = ring - _cylinders(centres, lip_h + 2.0, 0.5 * post_d + c, -1.0)
        if not ring.is_empty():               # in a very small box nothing is left of the lip
            top = top + ring.translate((0.0, 0.0, plate_t))
    if centres:
        # the screw goes through the lid above its post: the clearance hole of the screw
        # table, plain all the way through, because a pocket for the head on the bed face of
        # the flipped lid would print in the air
        top = top - _cylinders(centres, plate_t + 2.0,
                               0.5 * threads.SCREW_HOLES[size][0], -1.0)
    return base, top
