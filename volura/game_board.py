"""The game boards for the laser: a worksheet command that draws a chess, draughts or
backgammon board, with its pieces when you want them cut from the same sheet.

No Qt in this module but for `fonts.text_loops`, the letters of the coordinates and of
the piece symbols, which need a `QGuiApplication` like the numerals of a clock face; a
board without fonts simply has no letters.

A board is data, in millimetres with its bottom-left corner at the origin and Y up:
`chess()`, `draughts()` and `backgammon()` give the cut loops (the outline, rounded at
the corners), the loops to engrave as a fill ("engrave_fill": the dark squares, the dark
points, the coordinates and the letters of the pieces) and the loops to engrave as lines
("engrave_line": the frame of the playing area, the light points and the rings of the
pieces). `pieces()` lays the discs beside a board, `board()` puts it all together, and
the window puts the three kinds of loops on their layers in one undo step.
"""
from __future__ import annotations

import math

import numpy as np

from .i18n import tr

#: the smallest and the largest square of a chess or a draughts board, in mm
SQUARE_MIN = 10.0
SQUARE_MAX = 100.0
#: the largest chord error of a sampled circle or arc, in mm
CHORD_ERROR = 0.05
#: the smallest point width of a backgammon board, in mm
POINT_MIN = 10.0
#: the mm of air between the discs of the pieces, and between the board and the discs
DEFAULT_GAP = 3.0
#: the number of discs of every game, and how many of them are the second side
PIECES = {"chess": (32, 16), "draughts": (40, 20), "backgammon": (30, 15)}
#: the eight files and the eight ranks of a chess board, a to h and 1 to 8
FILES = "abcdefgh"
RANKS = "12345678"
#: the letters of the six kinds of chess pieces, one per disc of a side
PIECE_LETTERS = tuple(letter for letter, n in (("K", 1), ("Q", 1), ("R", 2), ("B", 2),
                                               ("N", 2), ("P", 8)) for _ in range(n))


def _square(square) -> float:
    """The side of a square of a chess or a draughts board, in mm."""
    square = float(square)
    if not SQUARE_MIN <= square <= SQUARE_MAX:
        raise ValueError(tr("A square of a game board is between {lo:g} and {hi:g} mm.")
                         .format(lo=SQUARE_MIN, hi=SQUARE_MAX))
    return square


def _border(border) -> float:
    """The border of a board, in mm."""
    border = float(border)
    if border < 0.0:
        raise ValueError(tr("The border of a game board is never negative."))
    return border


def _radius(radius, w, h) -> float:
    """A corner radius that fits: never more than half of the shorter side."""
    return max(0.0, min(float(radius), 0.5 * min(float(w), float(h))))


def _arc(cx, cy, radius, a0, a1) -> np.ndarray:
    """The points of an arc from `a0` to `a1` degrees around (cx, cy), both ends
    included, sampled so the chord error stays at most `CHORD_ERROR` mm."""
    radius = float(radius)
    sweep = abs(float(a1) - float(a0))
    cos_min = max(-1.0, 1.0 - CHORD_ERROR / max(radius, 1e-9))
    n = max(1, math.ceil(math.radians(sweep) / (2.0 * math.acos(cos_min))))
    t = np.radians(np.linspace(a0, a1, n + 1))
    return np.column_stack([cx + radius * np.cos(t), cy + radius * np.sin(t)])


def _circle(radius, at=(0.0, 0.0)) -> np.ndarray:
    """A circle of `radius` around `at`, counter-clockwise."""
    radius = float(radius)
    n = max(12, math.ceil(math.pi / math.acos(max(-1.0, 1.0 - CHORD_ERROR / max(radius, 1e-9)))))
    t = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    return np.column_stack([at[0] + radius * np.cos(t), at[1] + radius * np.sin(t)])


def rect(x0, y0, x1, y1, radius=0.0) -> np.ndarray:
    """A rectangle from (x0, y0) to (x1, y1), counter-clockwise, with corners rounded
    off by `radius` (clamped to half of the shorter side; 0 leaves the corners sharp)."""
    x0, y0, x1, y1 = float(x0), float(y0), float(x1), float(y1)
    r = _radius(radius, x1 - x0, y1 - y0)
    if r <= 1e-9:
        return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)
    pts = [_arc(x1 - r, y0 + r, r, -90.0, 0.0), _arc(x1 - r, y1 - r, r, 0.0, 90.0),
           _arc(x0 + r, y1 - r, r, 90.0, 180.0), _arc(x0 + r, y0 + r, r, 180.0, 270.0)]
    return np.ascontiguousarray(np.vstack(pts), dtype=float)


def _centred(text, height) -> list[np.ndarray]:
    """The loops of `text`, centred on the origin; empty without a Qt app or without fonts."""
    from PySide6.QtGui import QGuiApplication
    if QGuiApplication.instance() is None:
        return []
    from . import fonts
    if not fonts.has_fonts():
        return []
    try:
        loops = fonts.text_loops(text, height=float(height))
    except Exception:
        return []
    if not loops:
        return []
    allp = np.concatenate([np.asarray(L, dtype=float) for L in loops])
    c = 0.5 * (allp.min(axis=0) + allp.max(axis=0))
    return [np.ascontiguousarray(np.asarray(L, dtype=float) - c) for L in loops]


def _placed(text, height, at) -> list[np.ndarray]:
    """The loops of `text`, centred on `at`."""
    off = np.asarray(at, dtype=float)
    return [np.ascontiguousarray(L + off) for L in _centred(text, height)]


def _box(loops) -> tuple:
    """The box (x0, y0, x1, y1) a set of loops fills."""
    pts = np.concatenate([np.asarray(L, dtype=float) for L in loops])
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    return float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])


def dark_squares(n, square, border) -> list[np.ndarray]:
    """The dark squares of an n x n board as closed square loops, one per square: the
    bottom-left square (a1) is dark and every square next to it is light."""
    square, border = _square(square), _border(border)
    out = []
    for row in range(n):
        for col in range(n):
            if (row + col) % 2:
                continue
            x0, y0 = border + col * square, border + row * square
            out.append(rect(x0, y0, x0 + square, y0 + square))
    return out


def coord_placements(square, border, height=None) -> list[tuple[list[np.ndarray], tuple]]:
    """The coordinates of a chess board: one entry per label, its loops and the box it
    fills. The letters a to h stand centred under the files in the bottom border and the
    numbers 1 to 8 left of the ranks in the left border, all upright and `height` high
    (a fifth of the border and two fifths of a square by the smaller of the two).
    """
    square, border = _square(square), _border(border)
    if border < 6.0:
        raise ValueError(tr("The coordinates need a border of at least 6 mm."))
    height = float(height) if height else min(border * 0.5, square * 0.4)
    out = []
    for i, letter in enumerate(FILES):
        loops = _placed(letter, height, (border + (i + 0.5) * square, border * 0.5))
        if loops:
            out.append((loops, _box(loops)))
    for i, digit in enumerate(RANKS):
        loops = _placed(digit, height, (border * 0.5, border + (i + 0.5) * square))
        if loops:
            out.append((loops, _box(loops)))
    return out


def chess(square=40.0, border=15.0, coords=True, radius=3.0) -> dict:
    """A chess board: eight by eight squares of `square` mm with a `border` mm wide
    around them, a1 (the bottom-left square) dark and h1 light.

    The outline of the whole board is the one cut loop, the 32 dark squares are fills
    and the edge of the playing area a line; with `coords` the letters a to h and the
    numbers 1 to 8 come as fills in the border. Raises a ValueError when a square is
    outside 10..100 mm, the border is negative, or the coordinates are asked for with a
    border of less than 6 mm.
    """
    square, border = _square(square), _border(border)
    size = 8.0 * square + 2.0 * border
    fill = dark_squares(8, square, border)
    line = [rect(border, border, size - border, size - border)]
    if coords:
        fill.extend(L for loops, _b in coord_placements(square, border) for L in loops)
    return {"cut": [rect(0.0, 0.0, size, size, radius)], "engrave_fill": fill,
            "engrave_line": line, "size": (size, size)}


def draughts(square=35.0, border=12.0, radius=3.0) -> dict:
    """A draughts board: ten by ten squares of `square` mm, the bottom-left one dark,
    and otherwise a chess board without the coordinates."""
    square, border = _square(square), _border(border)
    size = 10.0 * square + 2.0 * border
    return {"cut": [rect(0.0, 0.0, size, size, radius)],
            "engrave_fill": dark_squares(10, square, border),
            "engrave_line": [rect(border, border, size - border, size - border)],
            "size": (size, size)}


def backgammon(width=500.0, height=400.0, border=15.0, bar=30.0, radius=3.0) -> dict:
    """A backgammon board: the playing field inside the `border` mm wide border, a bar of
    `bar` mm in the middle of it and 24 triangular points, six per quarter.

    A point is as wide as a twelfth of the field that is left and 0.4 of the height of
    the field; the points of the top row point down and those of the bottom row point
    up, and every other one is dark: the dark ones are fills, the light ones outlines.
    """
    width, height = float(width), float(height)
    border, bar = _border(border), float(bar)
    if width <= 0.0 or height <= 0.0:
        raise ValueError(tr("A backgammon board is bigger than nothing."))
    point_w = (width - 2.0 * border - bar) / 12.0
    if point_w < POINT_MIN:
        raise ValueError(
            tr("A backgammon board of {w} mm with a bar of {bar} mm leaves points of "
               "{point} mm: make the board wider or the bar narrower.").format(
                   w=f"{width:g}", bar=f"{bar:g}", point=f"{point_w:g}"))
    point_h = 0.4 * (height - 2.0 * border)
    if point_h <= 0.0:
        raise ValueError(tr("A backgammon board of {h} mm has no room left for its points "
                            "inside a border of {border} mm.")
                         .format(h=f"{height:g}", border=f"{border:g}"))
    right = width - border - 6.0 * point_w          # where the second six points start
    fill, line = [], []
    for base, up in ((border, True), (height - border, False)):
        for i in range(12):
            x0 = border + i * point_w if i < 6 else right + (i - 6) * point_w
            tip = base + point_h if up else base - point_h
            tri = ([[x0, base], [x0 + point_w, base], [x0 + 0.5 * point_w, tip]] if up
                   else [[x0, base], [x0 + 0.5 * point_w, tip], [x0 + point_w, base]])
            # every other point is dark, and a point and the one facing it across the
            # board differ, as on a real board
            dark = (i + (0 if up else 1)) % 2 == 0
            (fill if dark else line).append(np.ascontiguousarray(np.array(tri), float))
    line.append(rect(width * 0.5 - bar * 0.5, border, width * 0.5 + bar * 0.5,
                     height - border))
    return {"cut": [rect(0.0, 0.0, width, height, radius)], "engrave_fill": fill,
            "engrave_line": line, "size": (width, height)}


def default_diameter(kind, **opts) -> float:
    """The diameter a disc gets when the dialog leaves it on automatic: four fifths of a
    square for chess and draughts and nine tenths of a point for backgammon."""
    kind = str(kind or "").lower()
    if kind == "backgammon":
        width = float(opts.get("width", 500.0))
        border = float(opts.get("border", 15.0))
        bar = float(opts.get("bar", 30.0))
        return 0.9 * (width - 2.0 * border - bar) / 12.0
    square = float(opts.get("square", 40.0 if kind == "chess" else 35.0))
    return 0.8 * square


def pieces(kind, diameter, count=None, gap=DEFAULT_GAP, symbol=True, board_w=0.0,
           board_h=0.0) -> dict:
    """The discs of a game, laid out in a grid `gap` mm to the right of the board.

    `diameter` is the diameter of a disc in mm and `count` the number of discs, the
    number of the game by default (32 for chess, 40 for draughts and 30 for backgammon);
    with `symbol` the second side is marked off from the first, with a ring engraved
    2 mm inside its edge, and the discs of chess also get the letter of their piece -
    K, Q, R, B, N and P - engraved in the middle. `board_w` and `board_h` are the size
    of the board beside which the discs stand, so the grid keeps to its height.

    The discs are cut loops, the rings engrave lines and the letters engrave fills;
    "size" is the width and the height the whole block of discs takes, measured from
    the left edge of the board.
    """
    kind = str(kind or "").lower()
    if kind not in PIECES:
        raise ValueError(tr("The pieces of a game board are chess, draughts or backgammon."))
    diameter = float(diameter)
    if diameter <= 0.0:
        raise ValueError(tr("A piece of a game board is bigger than nothing."))
    total, second = PIECES[kind]
    count = total if count is None else max(0, min(int(count), total))
    r = 0.5 * diameter
    pitch = diameter + max(0.0, float(gap))
    left = float(board_w) + max(0.0, float(gap))      # the left edge of the first disc
    rows = min(count, max(1, int(max(0.0, float(board_h)) // pitch)))
    cols = -(-count // rows) if count else 0
    span = (rows - 1) * pitch + diameter if rows else 0.0
    y0 = max(0.0, 0.5 * (float(board_h) - span))
    cut, fill, line = [], [], []
    for i in range(count):
        c = (left + r + (i % cols) * pitch, y0 + r + (i // cols) * pitch)
        cut.append(_circle(r, c))
        if not symbol:
            continue
        if i >= count - second and r > 2.0:           # the second side wears a ring
            line.append(_circle(r - 2.0, c))
        if kind == "chess":
            fill.extend(_placed(PIECE_LETTERS[i % len(PIECE_LETTERS)], 0.45 * diameter, c))
    width = left + diameter + max(0, cols - 1) * pitch if cols else 0.0
    return {"cut": cut, "engrave_fill": fill, "engrave_line": line,
            "size": (width, y0 + span if count else 0.0), "count": count}


def board(kind, **opts) -> dict:
    """A whole board as data: `chess`, `draughts` or `backgammon` with the keyword
    arguments of that function, and with the pieces beside it when `pieces` is True.

    The pieces get `diameter` mm (their own default when that is 0 or left out), a
    `gap` mm of air to the board and to each other and their `symbol` when that is not
    False; "size" is then the width and the height the board and the discs together
    take.
    """
    kind = str(kind or "").lower()
    o = dict(opts)
    with_pieces = bool(o.pop("pieces", False))
    gap = float(o.pop("gap", DEFAULT_GAP))
    symbol = bool(o.pop("symbol", True))
    diameter = float(o.pop("diameter", 0.0) or 0.0)
    if kind == "chess":
        square = float(o.pop("square", 40.0))
        made = chess(square, float(o.pop("border", 15.0)), bool(o.pop("coords", True)),
                     float(o.pop("radius", 3.0)))
    elif kind == "draughts":
        square = float(o.pop("square", 35.0))
        made = draughts(square, float(o.pop("border", 12.0)), float(o.pop("radius", 3.0)))
    elif kind == "backgammon":
        width = float(o.pop("width", 500.0))
        made = backgammon(width, float(o.pop("height", 400.0)), float(o.pop("border", 15.0)),
                          float(o.pop("bar", 30.0)), float(o.pop("radius", 3.0)))
        o.pop("square", None)
    else:
        raise ValueError(tr("A game board is chess, draughts or backgammon."))
    if not with_pieces:
        return made
    if diameter <= 0.0:
        diameter = default_diameter(kind, **o)
    discs = pieces(kind, diameter, gap=gap, symbol=symbol,
                   board_w=float(made["size"][0]), board_h=float(made["size"][1]))
    w, h = made["size"]
    dw, dh = discs["size"]
    return {"cut": list(made["cut"]) + list(discs["cut"]),
            "engrave_fill": list(made["engrave_fill"]) + list(discs["engrave_fill"]),
            "engrave_line": list(made["engrave_line"]) + list(discs["engrave_line"]),
            "size": (max(float(w), float(dw)), max(float(h), float(dh)))}