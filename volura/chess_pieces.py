"""Chess pieces: a worksheet command that draws a whole set of standing pieces for the
laser, to go with the chess board of Game Board….

No Qt in this file. Every piece is two identical flat profiles of its kind, slotted into
each other at right angles - one slot from the top, one from the bottom, both `t + fit`
wide and meeting at one level - so the piece stands on two legs of sheet, and the whole
set is cut from one sheet like the board itself.

`profile()` gives the closed outline of one half: a wide foot of 0.75 of the square of
the board, a waist as wide as the slot and the room around it asks for, and the head of
the kind. `chess_pieces()` lays the set out on the worksheet and gives the panels for the
3D preview.

What goes wrong is a `ValueError` with a word the user can act on: a square outside the
range of the boards, a sheet too thick or too thin for the pieces, a fit that is not a
fit, or an unknown colour or kind.
"""
from __future__ import annotations

import math

import numpy as np

from . import boxgen, egg_crate, game_board
from .i18n import tr
from .vector2d import VPath

#: the sheet may not be thinner or thicker than this, in mm
T_MIN = 2.0
T_MAX = 6.0
#: the room on a slot may not be smaller or larger than this, in mm
FIT_MIN = 0.0
FIT_MAX = 0.5
#: the colours a set comes in: both sides of a game, or a single set
COLOURS = ("both", "one")
#: the six kinds of piece, from the smallest to the tallest
KINDS = ("pawn", "rook", "knight", "bishop", "queen", "king")
#: the height of every kind as a fraction of the square of the board
HEIGHTS = {"pawn": 1.1, "rook": 1.35, "knight": 1.5, "bishop": 1.65, "queen": 1.9,
           "king": 2.1}
#: how many pieces of every kind one side of a game has
COUNTS = {"pawn": 8, "rook": 2, "knight": 2, "bishop": 2, "queen": 1, "king": 1}
#: the width of the foot of every piece as a fraction of the square of the board
FOOT = 0.75
#: mm, the material a slot leaves on either side of the piece
ROOM = 2.0
#: mm, the widest fit the dialog allows, so a head is wide enough for any of them
SLOT_ROOM = FIT_MAX + 2.0 * ROOM
#: mm, the smallest distance between two points of an outline
STEP_MIN = 0.3
#: mm, the longest segment of a smooth part of an outline
STEP_MAX = 1.0
#: mm between two parts on the worksheet
GAP = 3.0
#: mm, the widest a row of the layout may be before the parts go to the next row
ROW_W = 600.0
#: pieces per row in the 3D model, as many as a rank of a chess board
PER_ROW = 8
#: mm, how high the band of the dark side is
MARK_T = 1.2
#: mm, how far the band of the dark side stands in from the edge of the foot
MARK_IN = 1.0


class _Labels:
    """The names of the pieces, as the 3D model shows them - translated when they are
    asked for, so they follow the language the user picks after start-up."""

    _TEXT = {"pawn": lambda: tr("Pawn"), "rook": lambda: tr("Rook"),
             "knight": lambda: tr("Knight"), "bishop": lambda: tr("Bishop"),
             "queen": lambda: tr("Queen"), "king": lambda: tr("King")}

    def __getitem__(self, kind) -> str:
        return self._TEXT[kind]()

    def keys(self):
        return self._TEXT.keys()


#: the names of the pieces, as the 3D model shows them
PIECE_LABELS = _Labels()


# --------------------------------------------------------------------------
#  the outline of one half
# --------------------------------------------------------------------------

def _arc(centre, radius, a0, a1) -> list:
    """The points of an arc from `a0` to `a1` radians, both ends included, with no
    segment longer than a millimetre."""
    cx, cy = float(centre[0]), float(centre[1])
    radius = float(radius)
    n = max(1, int(math.ceil(abs(float(a1) - float(a0)) * radius / STEP_MAX)))
    return [(cx + radius * math.cos(a), cy + radius * math.sin(a))
            for a in np.linspace(float(a0), float(a1), n + 1)]


def _oval(centre, rx, ry, a0, a1) -> list:
    """The points of an arc of an ellipse with semi-axes `rx` and `ry`, both ends
    included, with no segment longer than a millimetre."""
    cx, cy = float(centre[0]), float(centre[1])
    rx, ry = float(rx), float(ry)
    n = max(1, int(math.ceil(abs(float(a1) - float(a0)) * max(rx, ry) / STEP_MAX)))
    return [(cx + rx * math.cos(a), cy + ry * math.sin(a))
            for a in np.linspace(float(a0), float(a1), n + 1)]


def _over(a0, a1) -> float:
    """The angle `a1` reached from `a0` the long way, over the top of a circle."""
    while float(a1) > float(a0):
        a1 -= 2.0 * math.pi
    return float(a1)


def _tidy(pts) -> np.ndarray:
    """The points of an outline without those that stand closer than `STEP_MIN` to the
    one before them, so the laser has no needle to chew on."""
    out: list = []
    for q in np.asarray(pts, dtype=float).reshape(-1, 2):
        if out and math.hypot(q[0] - out[-1][0], q[1] - out[-1][1]) < STEP_MIN:
            continue
        out.append([float(q[0]), float(q[1])])
    while len(out) > 3 and math.hypot(out[0][0] - out[-1][0],
                                      out[0][1] - out[-1][1]) < STEP_MIN:
        out.pop()
    return np.ascontiguousarray(np.asarray(out, dtype=float))


def _waist(s, t) -> float:
    """The half width of the waist: as wide as the slot and the room around it asks for,
    and never wider than the foot of the piece."""
    return max(0.12 * float(s), 0.5 * (float(t) + FIT_MAX + 2.0 * ROOM))


def _sheet(square, t) -> None:
    """Whether a sheet of `t` millimetres is thick enough for the pieces of a board whose
    squares are `square` millimetres: the waist of a piece must be wide enough for the
    slot and the room around it, and it may not be wider than the foot of the piece."""
    if float(t) + FIT_MAX + 2.0 * ROOM > FOOT * float(square):
        raise ValueError(tr("The pieces are too small for this sheet: use a larger square "
                            "or a thinner sheet."))


def _fits(kind, square, t) -> None:
    """Whether a piece of `kind` stands on its foot: the foot is the widest part of a
    piece, so a head that is wider than it - a crown whose points do not fit beside the
    one the slot runs through, say - does not stand."""
    p = _silhouette(kind, float(square), float(t))
    if float(p[:, 0].max() - p[:, 0].min()) > FOOT * float(square) + 1e-9:
        raise ValueError(tr("The pieces are too small for this sheet: use a larger square "
                            "or a thinner sheet."))


def _body(s, t, h) -> list:
    """The foot, the collar and the stem every piece has: the points of the left side,
    from the bottom-left corner up to the level the stem ends at."""
    fw = 0.5 * FOOT * s
    return [(-fw, 0.0), (-fw, 0.12 * h), (-fw + 0.04 * s, 0.16 * h),
            (-0.28 * s, 0.20 * h), (-0.28 * s, 0.26 * h), (-_waist(s, t), 0.30 * h)]


def _need(t) -> float:
    """The width a head must have where the slot runs through it: the slot of a sheet of
    `t` millimetres and the room around it on either side."""
    return float(t) + SLOT_ROOM


def _pawn(s, t, h, ws) -> tuple:
    """A ball on a stem: the head is the ball, and the stem runs up into it. The ball is
    as wide as the slot and the room around it asks for, and never wider than the foot."""
    r = min(max(0.17 * s, 0.5 * _need(t)), 0.5 * FOOT * s)
    cy = h - r                                   # the ball sits on the top of the piece
    neck = cy - 0.72 * r                         # where the stem meets the ball
    chord = 2.0 * math.sqrt(max(r * r - (cy - neck) ** 2, 0.0))
    head = [(-ws, neck - 0.10 * h), (-0.5 * chord, neck)]
    head += _arc((0.0, cy), r, math.atan2(neck - cy, -0.5 * chord), _over(
        math.atan2(neck - cy, -0.5 * chord), 0.5 * math.pi))
    return head, neck, chord


def _rook(s, t, h, ws) -> tuple:
    """A block with three crenellations: two gaps are cut into its top, so three merlons
    stand on it. The middle one stands on the axis, so it is as wide as the slot and the
    room around it asks for, and the gaps and the outer merlons take what room the foot
    leaves beside it."""
    mw = 0.5 * _need(t)                          # the half width of the middle merlon
    room = 0.5 * FOOT * s - mw                   # the room the foot leaves beside it
    nw = max(1.0, min(0.08 * s, 0.5 * room))     # the width of a gap
    ow = max(1.0, min(0.06 * s, 0.5 * room))     # the width of an outer merlon
    bw = max(0.30 * s, mw + nw + ow)             # the half width of the block
    xc = mw + 0.5 * nw                           # the middle of a gap, from the axis
    ytop = h                                     # the top of the merlons
    ybot = h - 0.14 * h                          # the bottom of the gaps
    head = [(-ws, ybot - 0.06 * h), (-bw, ybot - 0.06 * h), (-bw, ytop),
            (-xc - 0.5 * nw, ytop), (-xc - 0.5 * nw, ybot), (-xc + 0.5 * nw, ybot),
            (-xc + 0.5 * nw, ytop), (0.0, ytop)]
    return head, ybot, 2.0 * mw                  # the width of the middle merlon


def _knight(s, t, h, ws) -> tuple:
    """A horse's head in profile, facing left: a polyline silhouette. Both halves of the
    piece are this same silhouette, so the knight looks the same from both sides. The
    head keeps `clear` from its axis, so the slot leaves room for it on either side."""
    ym = 0.44 * h                                # where the head starts
    hh = h - ym
    clear = 0.5 * (float(t) + FIT_MAX) + ROOM    # the room the head keeps from the axis
    head = [(-ws, ym),
            (-max(0.30 * s, clear), ym + 0.08 * hh),        # the chest, out in front
            (-max(0.36 * s, 1.15 * clear), ym + 0.30 * hh),  # the muzzle
            (-max(0.33 * s, 1.10 * clear), ym + 0.44 * hh),  # the nose
            (-max(0.22 * s, 1.05 * clear), ym + 0.54 * hh),  # the bridge of the nose
            (-max(0.15 * s, clear), ym + 0.70 * hh),         # the forehead
            (-max(0.11 * s, 1.20 * clear), h),               # the ear
            (-0.30 * clear, ym + 0.80 * hh),                 # behind the ear
            (min(max(0.10 * s, clear), ws), ym + 0.88 * hh),      # the mane, in waves
            (min(max(0.14 * s, 1.25 * clear), ws), ym + 0.72 * hh),
            (min(max(0.12 * s, 1.05 * clear), ws), ym + 0.52 * hh),
            (min(max(0.20 * s, 1.40 * clear), ws), ym + 0.30 * hh),
            (min(max(0.24 * s, 1.50 * clear), ws), ym + 0.12 * hh),
            (ws, ym)]
    return head, ym, 0.44 * s                    # the neck is as wide as the waist


def _bishop(s, t, h, ws) -> tuple:
    """A mitre: a pointed oval with a diagonal slit cut into its left side. The mitre is
    as wide as the slot and the room around it asks for where the slit is."""
    ym = 0.46 * h                                # where the head starts
    mid = ym + 0.42 * (h - ym)                   # the widest point of the mitre
    ry = h - mid
    # the slit runs across the mitre a third of the way up from its widest point, where
    # the mitre is this much narrower than at its widest
    narrow = math.sqrt(1.0 - 0.30 * 0.30)
    wm = max(0.21 * s, 0.5 * _need(t) / narrow)  # its half width at the widest
    head = [(-ws, ym), (-wm, mid)]
    head += _oval((0.0, mid), wm, ry, math.pi, 0.5 * math.pi)
    ycut = mid + 0.30 * ry                       # where the slit starts
    # how deep the slit runs: as far as the piece asks for, but never into the room the
    # slot leaves between the mitre and its axis
    room = wm * narrow - 0.5 * (float(t) + FIT_MAX)
    deep = min(0.07 * s, 0.5 * room)
    rise = 0.70 * deep                           # and how far it climbs
    mouth = 0.035 * h                            # how wide its mouth is
    out: list = []
    i, n, cut = 0, len(head), False
    while i < n:
        if cut or head[i][1] < ycut:
            out.append(tuple(head[i]))
            i += 1
            continue
        a = np.asarray(head[i], dtype=float)
        d = np.array([deep, rise])
        j = i + 1                                # the upper lip, a mouth further up
        while j < n and head[j][1] < a[1] + mouth:
            j += 1
        j = min(j, n - 1)
        top = np.asarray(head[j], dtype=float)
        out += [tuple(a), tuple(a + d), tuple(top + d), tuple(top)]
        i = j + 1
        cut = True
    return out, ycut, 2.0 * wm * narrow


def _point(x, w, yb, yt, r, half=False) -> list:
    """One point of a crown: a triangle from the band up to a small ball on its tip.
    With `half` only the left half of it, up to the top of the ball on the axis."""
    tip = (float(x), float(yt))
    left = (float(x) - 0.5 * w, float(yb))
    right = (float(x) + 0.5 * w, float(yb))
    a0 = math.atan2(left[1] - yt, left[0] - x)
    a1 = 0.5 * math.pi if half else math.atan2(right[1] - yt, right[0] - x)
    pts = [left] + _arc(tip, r, a0, _over(a0, a1))
    return pts if half else pts + [right]


def _queen(s, t, h, ws) -> tuple:
    """A crown of five points, every one with a ball on its tip. The middle point stands
    on the axis, so it is a column as wide as the slot and the room around it asks for,
    with a ball on its tip, and the slot runs through it with material on either side. The
    other points take what room the foot leaves beside that column."""
    ym = 0.56 * h                                # where the crown starts
    yb = ym + 0.20 * (h - ym)                    # the top of the band
    m = _need(t)                                 # the width of the middle point
    r = max(0.028 * s, 0.60 * m)                 # the ball on the middle point
    room = 0.5 * FOOT * s - 0.5 * m              # the room the foot leaves beside the column
    g = max(1.0, min(0.03 * s, 0.25 * room))     # the air between two points
    o = max(1.0, min(0.10 * s, 0.25 * room))     # the width of the other points
    q = max(0.4, min(0.02 * s, 0.5 * o))         # the ball on the other points
    band = max(0.30 * s, 0.5 * m + 2.0 * g + 2.0 * o)   # the half width of the crown
    steps = [(0.5 * m + g + 0.5 * o, o, q, h - r - 0.10 * (h - ym)),
             (band - 0.5 * o, o, q, h - r - 0.26 * (h - ym))]
    head = [(-ws, ym), (-band, ym)]
    for xc, w, rad, yt in reversed(steps):       # the two points left of the axis
        head += _point(-xc, w, yb, yt, rad)
    head += [(-0.5 * m, yb)]                     # the column of the middle point
    dy = math.sqrt(max(r * r - 0.25 * m * m, 0.0))    # where the ball meets the column
    a0 = math.atan2(-dy, -0.5 * m)
    head += _arc((0.0, h - r), r, a0, _over(a0, 0.5 * math.pi))
    return head, yb, m


def _king(s, t, h, ws) -> tuple:
    """A crown with a cross on top: the upright of the cross stands on the axis and is
    as wide as the slot leaves room for."""
    ym = 0.52 * h
    band = 0.29 * s
    yb = ym + 0.22 * (h - ym)                    # the top of the band
    bar = max(0.055 * s, 0.5 * _need(t))         # the half width of the upright
    arm = max(0.13 * s, bar + 0.05 * s)          # the half width of the arms
    thick = 0.16 * (h - yb)                      # how thick the arms are
    ya = yb + 0.62 * (h - yb)                    # the middle of the arms
    head = [(-ws, ym), (-band, ym), (-band, yb), (-bar, yb), (-bar, ya - 0.5 * thick),
            (-arm, ya - 0.5 * thick), (-arm, ya + 0.5 * thick), (-bar, ya + 0.5 * thick),
            (-bar, h), (0.0, h)]
    return head, yb, 2.0 * bar


#: the head of every kind: its points, the level below the head and the width of the
#: head where the slot runs through it
_HEADS = {"pawn": _pawn, "rook": _rook, "knight": _knight, "bishop": _bishop,
          "queen": _queen, "king": _king}


def _head(kind, s, t, h) -> tuple:
    """The head of a kind of piece: its points from the end of the stem up, the level
    below the head and the width of the head where the slot runs through it."""
    return _HEADS[kind](s, t, h, _waist(s, t))


def _silhouette(kind, s, t) -> np.ndarray:
    """The closed outline of one half of a piece of `kind`: counter-clockwise, standing
    on the base line y = 0, symmetric about its vertical axis - except the knight, which
    faces left and is the same for both halves of the piece."""
    h = HEIGHTS[kind] * s
    body = _body(s, t, h)
    head = _head(kind, s, t, h)[0]
    if kind == "knight":
        right = [(-x, y) for (x, y) in reversed(body)]
        pts = body + head + right[1:]
    else:
        half = body + head
        pts = half + [(-x, y) for (x, y) in reversed(half)][1:]
    return _tidy(np.asarray(pts, dtype=float)[::-1])


def _kind(kind) -> str:
    """A kind of piece, or a ValueError with the kinds there are."""
    kind = str(kind or "").strip().lower()
    if kind not in KINDS:
        raise ValueError(tr("The pieces of a chess set are pawn, rook, knight, bishop, "
                            "queen and king."))
    return kind


def profile(kind, square, t) -> np.ndarray:
    """The closed outline of one half of a chess piece, in millimetres: the foot, the
    waist and the head of `kind`, standing on the base line y = 0 and symmetric about
    its vertical axis.

    `square` is the side of a square of the chess board the piece stands on - the range
    of `game_board` - and `t` the thickness of the sheet it is cut from. Raises a
    ValueError for a square outside that range or for an unknown kind.
    """
    kind = _kind(kind)
    square = game_board._square(square)
    _sheet(square, t)
    _fits(kind, square, t)
    return _silhouette(kind, float(square), float(t))


# --------------------------------------------------------------------------
#  the cross-halving
# --------------------------------------------------------------------------

def _width_at(pts, y) -> float:
    """The width of an outline at the level `y`: from the leftmost to the rightmost
    point where the horizontal line at `y` meets it, and 0 when it misses."""
    p = np.asarray(pts, dtype=float)
    xs = []
    for (x0, y0), (x1, y1) in zip(p, np.roll(p, -1, axis=0)):
        if y1 == y0 or (y0 > y) == (y1 > y):
            continue
        xs.append(x0 + (y - y0) * (x1 - x0) / (y1 - y0))
    return max(xs) - min(xs) if xs else 0.0


def _shoelace(pts) -> float:
    """The signed area of a closed outline (positive counter-clockwise)."""
    p = np.asarray(pts, dtype=float)
    if len(p) < 3:
        return 0.0
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _side(a, b, c) -> float:
    """Which side of the line a-b the point c is on: positive left, negative right."""
    return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def _on(q, r, s) -> bool:
    """Whether the point q is on the segment r-s."""
    return (min(r[0], s[0]) - 1e-9 <= q[0] <= max(r[0], s[0]) + 1e-9
            and min(r[1], s[1]) - 1e-9 <= q[1] <= max(r[1], s[1]) + 1e-9)


def _hit(a0, a1, b0, b1) -> bool:
    """Whether the segments a0a1 and b0b1 cross each other."""
    d1, d2 = _side(a0, a1, b0), _side(a0, a1, b1)
    d3, d4 = _side(b0, b1, a0), _side(b0, b1, a1)
    if ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0)):
        return True
    for d, q, r, s in ((d1, b0, a0, a1), (d2, b1, a0, a1), (d3, a0, b0, b1),
                       (d4, a1, b0, b1)):
        if abs(d) <= 1e-9 and _on(q, r, s):
            return True
    return False


def _simple(pts) -> bool:
    """Whether an outline is simple: no two of its edges cross each other, so it is one
    line that does not run over itself."""
    p = np.asarray(pts, dtype=float)
    n = len(p)
    if n < 3:
        return False
    for i in range(n):
        a0, a1 = p[i], p[(i + 1) % n]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            if _hit(a0, a1, p[j], p[(j + 1) % n]):
                return False
    return True


def _spaced(pts, step=STEP_MIN) -> bool:
    """Whether no two points of an outline stand closer than `step` to each other."""
    p = np.asarray(pts, dtype=float)
    if len(p) < 2:
        return True
    q = np.roll(p, -1, axis=0)
    return bool(np.all(np.hypot(q[:, 0] - p[:, 0], q[:, 1] - p[:, 1]) >= step - 1e-9))


def _whole(pts) -> bool:
    """Whether an outline is one piece of sheet: simple, without a needle, and with an
    area the shoelace and the filled area agree on."""
    p = np.asarray(pts, dtype=float)
    return len(p) >= 3 and abs(_shoelace(p)) > 1e-9 and _simple(p) and _spaced(p)


def _slot(pts, level, width, top):
    """The outline with a slot of `width` cut into it on its axis: from the top down to
    `level` with `top`, from the bottom up to `level` without it - or None when the slot
    would cut the piece in two.

    The slot is a notch open at one edge of the outline, so it is cut out of the profile
    with the same boolean the worksheet uses for a hole. The waist of a piece is wider
    than the slot, so the notch never runs all the way across it; a head that is
    narrower than the slot can still be cut off, and then there is no half left.
    """
    import manifold3d as mf
    half = 0.5 * float(width)
    level = float(level)
    p = np.asarray(pts, dtype=float)
    low = float(p[:, 1].min()) - 1.0 if not top else level
    high = float(p[:, 1].max()) + 1.0 if top else level
    notch = np.array([[-half, low], [half, low], [half, high], [-half, high]])
    out = (mf.CrossSection([np.ascontiguousarray(p)], mf.FillRule.NonZero)
           - mf.CrossSection([np.ascontiguousarray(notch)], mf.FillRule.NonZero))
    loops = [np.asarray(q, dtype=float) for q in out.to_polygons()]
    if len(loops) != 1:
        return None
    return _tidy(loops[0])


def _levels(want, h) -> list:
    """The levels the two slots may meet at: the one the piece asks for first, and then
    a little lower and a little higher, until both halves stay one piece."""
    out = [float(want)]
    step = 0.02 * h
    for k in range(1, 46):
        for level in (float(want) - k * step, float(want) + k * step):
            if 0.05 * h <= level <= 0.95 * h:
                out.append(level)
    return out


def _halves(kind, square, t, fit) -> tuple:
    """The two halves of a piece of `kind` and the level at which their slots meet.

    Profile A takes the slot from the top, profile B the one from the bottom; both are
    `t + fit` wide and they meet at one level, so their lengths add up to the full
    height of the piece at its axis. A head that is narrower than the slot plus `ROOM`
    of material on either side is not cut in two: the slot then stops below the head and
    the other one is lengthened to meet it there.
    """
    square, t, fit = float(square), float(t), float(fit)
    pts = _silhouette(kind, square, t)
    h = HEIGHTS[kind] * square
    _head_pts, head, width = _head(kind, square, t, h)
    slot = t + fit
    want = head if width < slot + 2.0 * ROOM else 0.5 * h
    for level in _levels(want, h):
        a = _slot(pts, level, slot, True)
        b = _slot(pts, level, slot, False)
        if a is not None and b is not None:
            return a, b, level
    raise ValueError(tr("A chess piece falls apart into two pieces when its slot is cut: "
                        "use a larger square or a thinner sheet."))


# --------------------------------------------------------------------------
#  the set on the worksheet
# --------------------------------------------------------------------------

def _kinds(kinds) -> list:
    """The kinds of piece a set is cut from: all six by default, or the ones named."""
    if kinds is None:
        return list(KINDS)
    names = [kinds] if isinstance(kinds, str) else list(kinds)
    want = [_kind(name) for name in names]
    if not want:
        raise ValueError(tr("A chess set is cut from pawn, rook, knight, bishop, queen and "
                            "king."))
    return [kind for kind in KINDS if kind in want]


def _colours(colours) -> str:
    """The colours a set comes in: both sides of a game, or a single set."""
    kind = str(colours or "both").strip().lower()
    if kind not in COLOURS:
        raise ValueError(tr("A chess set comes in both colours or in one."))
    return kind


def _fit(fit) -> float:
    """The room on a slot, in mm."""
    fit = float(fit)
    if not FIT_MIN <= fit <= FIT_MAX:
        raise ValueError(tr("The room on a slot of a chess piece is between {lo} and {hi} mm.")
                         .format(lo=f"{FIT_MIN:g}", hi=f"{FIT_MAX:g}"))
    return fit


def _band(pts) -> list:
    """The loops that mark the dark side on a half of a piece: what is left of a rectangle
    across the foot of the piece, `MARK_T` high and `MARK_IN` in from either edge, once the
    slot is cut out of it. Empty when the foot is too narrow to carry a band.
    """
    import manifold3d as mf
    p = np.asarray(pts, dtype=float)
    y0 = 0.5 * (0.12 * float(p[:, 1].max()) - MARK_T)   # the band stands in the foot
    half = 0.5 * (_width_at(p, y0 + 0.5 * MARK_T) - 2.0 * MARK_IN)
    if half < 2.0:
        return []
    rect = np.array([[-half, y0], [half, y0], [half, y0 + MARK_T], [-half, y0 + MARK_T]])
    out = mf.CrossSection.batch_boolean(
        [mf.CrossSection([np.ascontiguousarray(rect)], mf.FillRule.NonZero),
         mf.CrossSection([np.ascontiguousarray(p)], mf.FillRule.NonZero)],
        mf.OpType.Intersect)
    return [_tidy(np.asarray(q, dtype=float)) for q in out.to_polygons()]


def _rows(boxes) -> int:
    """How many parts stand side by side in a row of the layout on the worksheet."""
    widest = max(float(hi[0] - lo[0]) for lo, hi in boxes)
    return max(1, int((max(ROW_W, widest) + GAP) // (widest + GAP)))


def chess_pieces(square=40.0, t=3.0, fit=0.1, colours="both", marks=True, kinds=None) -> dict:
    """A set of standing chess pieces for the laser, cut from one sheet of `t` millimetres.

    `square` is the side of a square of the chess board the pieces stand on - the range of
    `game_board` - and `fit` the room on a slot. `colours` is `"both"` (a light side and a
    dark side, the dark one wearing a band across its foot) or `"one"` (a single set);
    `marks` leaves that band out. `kinds` narrows the set to the kinds named, for a piece
    that has gone missing.

    Every piece is two halves of one silhouette that slot into each other at right angles,
    so it stands on two legs of sheet. The result is
    `{"panels", "parts", "cut", "engrave", "count", "size", "note"}`:

    - "panels": the halves as boxgen panels, every piece a crossed pair in its place in the
      set, for the 3D preview;
    - "parts": the same halves flat, laid out on the worksheet, with the name of every half
      and its contour;
    - "cut": every loop of that layout, so a worksheet can put it on the cut layer;
    - "engrave": the bands of the dark side, as fills, in the place of the half they mark;
    - "count": how many pieces the set has;
    - "size": the (width, depth, height) of the set in millimetres;
    - "note": one line about how a piece stands.

    Raises a ValueError for a square outside the range of the boards, a sheet outside
    2..6 mm or too thick for the pieces, a fit outside 0..0.5 mm, an unknown colour, an
    unknown kind, or a piece that falls apart when its slot is cut.
    """
    square = game_board._square(square)
    t = float(t)
    if not T_MIN <= t <= T_MAX:
        raise ValueError(tr("The sheet is between {lo} and {hi} mm thick.")
                         .format(lo=f"{T_MIN:g}", hi=f"{T_MAX:g}"))
    _sheet(square, t)
    fit = _fit(fit)
    colours = _colours(colours)
    kinds = _kinds(kinds)
    for kind in kinds:
        _fits(kind, square, t)
    marks = bool(marks)
    sides = 2 if colours == "both" else 1

    # the two halves of every kind, cut once and copied for every piece of that kind
    halves = {}
    for kind in kinds:
        a, b, _level = _halves(kind, square, t, fit)
        band = _band(a) if marks and colours == "both" else ()
        halves[kind] = (a, b, band, _band(b) if band else ())

    # the flat parts, laid out in rows on the worksheet: the light side first, then the
    # dark one, and the two halves of a piece next to each other
    flat = []
    for side in range(sides):
        dark = side == 1
        for kind in kinds:
            a, b, band_a, band_b = halves[kind]
            for _n in range(COUNTS[kind]):
                flat.append((PIECE_LABELS[kind], a, band_a if dark else ()))
                flat.append((PIECE_LABELS[kind], b, band_b if dark else ()))
    boxes = [(q.min(axis=0), q.max(axis=0)) for _name, q, _band in flat]
    cut, engrave, parts = [], [], []
    for (name, loop, band), shift in zip(
            flat, egg_crate._arrange(boxes, GAP, per_row=_rows(boxes))):
        part = {"name": name, "loop": np.ascontiguousarray(loop + shift)}
        parts.append(part)
        cut.append(part["loop"])
        engrave += [np.ascontiguousarray(q + shift) for q in band]

    # the 3D model: every piece a crossed pair, standing in rows of a rank
    widest = max(float(hi[0] - lo[0]) for lo, hi in boxes)
    pitch = widest + GAP
    panels = []
    for i in range(0, len(flat), 2):
        (name, loop_a, _ba), (_name, loop_b, _bb) = flat[i], flat[i + 1]
        x, y = (i // 2) % PER_ROW * pitch, (i // 2) // PER_ROW * pitch
        panels.append(boxgen.Panel(name, VPath(loop_a, True, filled=True),
                                   boxgen._matrix(boxgen.X, boxgen.Z, -boxgen.Y,
                                                  (x, y + 0.5 * t, 0.0)), t, {}))
        panels.append(boxgen.Panel(name, VPath(loop_b, True, filled=True),
                                   boxgen._matrix(boxgen.Y, boxgen.Z, boxgen.X,
                                                  (x - 0.5 * t, y, 0.0)), t, {}))
    cols = min(len(flat) // 2, PER_ROW)
    rows = -(-len(flat) // 2 // PER_ROW)
    size = ((cols - 1) * pitch + widest if cols else 0.0,
            (rows - 1) * pitch + widest if rows else 0.0,
            max(HEIGHTS[kind] for kind in kinds) * square)
    note = tr("Two halves of {t} mm sheet, crossed at right angles, stand up as one piece"
              ).format(t=f"{t:g}")
    return {"panels": panels, "parts": parts, "cut": cut, "engrave": engrave,
            "count": sum(COUNTS[kind] for kind in kinds) * sides,
            "size": size, "note": note}