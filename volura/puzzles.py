"""Wooden puzzles for the laser: a tangram, the pentominoes and a name puzzle.

A puzzle for the laser is a sheet of plywood and a few cuts: `tangram` lays the seven
pieces of the classic tangram apart (or in the square, for a preview), `pentominoes` the
twelve free pentominoes, and `name_puzzle` every letter of a name as a solid piece that
stands in a tray with a pocket of its own. A tray is a frame plate with the opening - or
the pockets - glued on a base plate, so the pieces have a floor and the puzzle becomes a
box that holds them. Everything is in millimetres, with the origin at the bottom left and
Y up, like every other 2D drawing of Volura.

The pieces of the tangram keep their corners sharp - they must fit back into the square -
and their areas are the classic 1/4, 1/4, 1/8, 1/16, 1/16, 1/8, 1/8. A pentomino is one
outline of five unit squares joined edge to edge; its tray has `fit` of play on each side
of the opening, the way a joint is cut a little wider than the tenon. A letter of the
name puzzle is made solid first - the holes of a B, O or A fill in, a piece is one part -
and grown by `grow` so thin strokes stay strong; the pockets are the pieces grown by
`fit`. No Qt in this file: the letters of the name puzzle come from a `letters(text,
height)` callable, the font by default.
"""
from __future__ import annotations

import manifold3d as mf
import numpy as np

from .i18n import tr
from .name_list import outline as _tag_outline
from .vector2d import polygon_area

#: mm, the smallest and the largest square a tangram is worth cutting
SIZE_MIN, SIZE_MAX = 60.0, 600.0
#: mm, the side of one cell of a pentomino
UNIT_MIN, UNIT_MAX = 8.0, 60.0
#: the trays of a pentomino set: rows x columns of cells; 3 x 20 is not among them, no
#: set of the twelve can fill that rectangle
TRAY_SIZES = ((6, 10), (5, 12), (4, 15))
#: the same trays as the keys of the settings and of the dialog
TRAY_KEYS = tuple(f"{r}x{c}" for r, c in TRAY_SIZES)
#: mm, the frame around the opening of a tray and around the letters of a name puzzle
BORDER = 10.0
#: mm, the play a piece has in the opening of a tray or in its pocket
FIT = 0.3
#: mm, the gap between two pieces laid out apart
GAP = 3.0
#: the most letters a name puzzle may have: the tray gets long before that
MAX_LETTERS = 12
#: mm, two pieces of a name stand at least this far apart, so they do not touch
PIECE_GAP = 4.0
#: mm, the rounding of the corners of the tray of a name puzzle
TRAY_RADIUS = 6.0
#: the kinds of the puzzle dialog, and the default
KINDS = ("tangram", "pentomino", "name")
#: the twelve free pentominoes, in the order `pentominoes` lays them out
PENTOMINO_NAMES = ("F", "I", "L", "N", "P", "T", "U", "V", "W", "X", "Y", "Z")

#: the cells of every free pentomino, one canonical shape each; the tray preview turns
#: them, so a set needs no solution of its own
_PENTOMINO_CELLS = {
    "F": ((1, 0), (0, 1), (1, 1), (1, 2), (2, 2)),
    "I": ((0, 0), (0, 1), (0, 2), (0, 3), (0, 4)),
    "L": ((0, 0), (0, 1), (0, 2), (0, 3), (1, 0)),
    "N": ((0, 0), (1, 0), (2, 0), (2, 1), (3, 1)),
    "P": ((0, 0), (1, 0), (0, 1), (1, 1), (0, 2)),
    "T": ((0, 0), (1, 0), (2, 0), (1, 1), (1, 2)),
    "U": ((0, 0), (1, 0), (2, 0), (0, 1), (2, 1)),
    "V": ((0, 0), (0, 1), (0, 2), (1, 0), (2, 0)),
    "W": ((0, 0), (0, 1), (1, 1), (1, 2), (2, 2)),
    "X": ((1, 0), (0, 1), (1, 1), (2, 1), (1, 2)),
    "Y": ((0, 0), (0, 1), (1, 1), (0, 2), (0, 3)),
    "Z": ((0, 0), (1, 0), (1, 1), (1, 2), (2, 2)),
}

#: the packing of a preview, so turning the fields does not pack it twice
_PACK_CACHE: dict = {}
#: the search of the packer gives up after this many steps: a preview is worth no hang.
#: The search is the same on every run, and each of the TRAY_SIZES packs well within it.
_PACK_BUDGET = 50000


def _bbox(loop):
    """(low, high) of a loop."""
    q = np.asarray(loop, dtype=float)
    return q.min(axis=0), q.max(axis=0)


def _rect(x0, y0, x1, y1) -> np.ndarray:
    """A closed rectangle, counter-clockwise, with its bottom left at (x0, y0)."""
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)


def _font_letters(text, height):
    """The outlines of `text` in the default font (Qt, so it is imported here)."""
    from . import fonts
    return fonts.text_loops(str(text), None, float(height))


# --------------------------------------------------------------------------
#  the tangram
# --------------------------------------------------------------------------

#: the seven pieces of the classic tangram in the unit square: two large triangles, the
#: medium one, two small ones, the square and the parallelogram; every corner sharp, so
#: the pieces fit back into the square, and the areas 1/4, 1/4, 1/8, 1/16, 1/16, 1/8, 1/8
_TANGRAM = (
    ((0.0, 0.0), (1.0, 0.0), (0.5, 0.5)),                       # the large triangles
    ((0.0, 0.0), (0.0, 1.0), (0.5, 0.5)),
    ((1.0, 1.0), (0.5, 1.0), (1.0, 0.5)),                       # the medium triangle
    ((1.0, 0.0), (0.75, 0.25), (1.0, 0.5)),                     # the small triangles
    ((0.5, 0.5), (0.75, 0.75), (0.25, 0.75)),
    ((0.75, 0.25), (1.0, 0.5), (0.75, 0.75), (0.5, 0.5)),       # the square
    ((0.25, 0.75), (0.75, 0.75), (0.5, 1.0), (0.0, 1.0)),       # the parallelogram
)


def tangram(size=120.0, gap=GAP, assembled=False) -> list:
    """The seven pieces of the classic tangram of a square of `size` millimetres.

    The square runs from the origin to `size`; with `assembled` the seven pieces lie in
    it as the classic dissection does - two large triangles, the medium one, two small
    ones, the square and the parallelogram, whose areas are 1/4, 1/4, 1/8, 1/16, 1/16,
    1/8, 1/8 of the square - and without it they are laid out apart in a row, `gap`
    millimetres clear of each other, for the cut. The corners stay sharp: the pieces must
    fit back into the square.
    """
    size = float(size)
    if not SIZE_MIN <= size <= SIZE_MAX:
        raise ValueError(tr("The square of a tangram must be between {lo} and {hi} mm.")
                         .format(lo=f"{SIZE_MIN:g}", hi=f"{SIZE_MAX:g}"))
    loops = [np.array([[p[0] * size, p[1] * size] for p in piece], dtype=float)
             for piece in _TANGRAM]
    loops = [q if polygon_area(q) > 0.0 else q[::-1].copy() for q in loops]
    if assembled:
        return loops
    return _lay_out(loops, gap)


# --------------------------------------------------------------------------
#  the pentominoes
# --------------------------------------------------------------------------

def pentomino_cells(name) -> frozenset:
    """The five cells of a free pentomino, as a canonical set of (column, row) pairs."""
    key = str(name or "").strip().upper()
    if key not in _PENTOMINO_CELLS:
        raise ValueError(tr("Unknown pentomino {name}.").format(name=key))
    return frozenset(_PENTOMINO_CELLS[key])


def _normalise(cells) -> frozenset:
    """A set of cells moved so its lowest left corner is at (0, 0)."""
    x0 = min(x for x, _y in cells)
    y0 = min(y for _x, y in cells)
    return frozenset((x - x0, y - y0) for x, y in cells)


def _orientations(cells) -> list:
    """The distinct shapes of a set of cells under turning and mirroring, normalised."""
    out, seen = [], set()
    for flip in (False, True):
        turned = {(x, -y) if flip else (x, y) for x, y in cells}
        for _ in range(4):
            shape = _normalise(turned)
            if shape not in seen:
                seen.add(shape)
                out.append(shape)
            turned = frozenset((-y, x) for x, y in turned)
    return out


def _cell_loop(cells, unit=1.0) -> np.ndarray:
    """The outline of a set of unit cells as one closed loop, counter-clockwise.

    Every side of a cell that has no neighbour on its outside is a step of the outline;
    the steps are chained into loops and the largest one is the piece - a pentomino has
    no hole, so that is the whole outline.
    """
    directed = []
    for x, y in cells:
        if (x, y - 1) not in cells:
            directed.append(((x, y), (x + 1, y)))
        if (x + 1, y) not in cells:
            directed.append(((x + 1, y), (x + 1, y + 1)))
        if (x, y + 1) not in cells:
            directed.append(((x + 1, y + 1), (x, y + 1)))
        if (x - 1, y) not in cells:
            directed.append(((x, y + 1), (x, y)))
    rest, loops = list(directed), []
    while rest:
        start = rest[0][0]
        path = [rest.pop(0)]
        closed = False
        while path[-1][1] != start:
            nxt = next((e for e in rest if e[0] == path[-1][1]), None)
            if nxt is None:
                break
            rest.remove(nxt)
            path.append(nxt)
        else:
            closed = True
        if closed:
            loops.append(np.array([p for p, _ in path], dtype=float) * unit)
    if not loops:
        return np.zeros((0, 2), dtype=float)
    loop = max(loops, key=lambda q: abs(polygon_area(q)))
    return np.ascontiguousarray(loop if polygon_area(loop) > 0.0 else loop[::-1].copy())


def pentominoes(unit=20.0, gap=GAP) -> list:
    """The twelve free pentominoes, each five `unit` squares joined edge to edge.

    F, I, L, N, P, T, U, V, W, X, Y and Z - the twelve shapes that are different under
    turning and mirroring - each as one outline of five unit squares, laid out apart in
    a row, `gap` millimetres clear of each other, every piece five `unit` squared square
    millimetres.
    """
    unit = float(unit)
    if not UNIT_MIN <= unit <= UNIT_MAX:
        raise ValueError(tr("The cell of a pentomino must be between {lo} and {hi} mm.")
                         .format(lo=f"{UNIT_MIN:g}", hi=f"{UNIT_MAX:g}"))
    loops = [_cell_loop(_PENTOMINO_CELLS[name], unit) for name in PENTOMINO_NAMES]
    return _lay_out(loops, gap)


def pentomino_tray(rows, cols, unit, border=BORDER, fit=FIT) -> dict:
    """The tray of a pentomino set: the frame with its opening and the base plate.

    `rows` x `cols` cells of `unit` millimetres - 6 x 10, 5 x 12 or 4 x 15 - and
    the opening of the frame is the field of the cells with `fit` of play on each side,
    so the pieces drop into it; the frame is `border` millimetres wider all around, and
    the base plate is the same rectangle without the opening, so the tray glued on it
    gives every piece a floor.
    """
    rows, cols, unit = int(rows), int(cols), float(unit)
    if (rows, cols) not in TRAY_SIZES or not UNIT_MIN <= unit <= UNIT_MAX:
        raise ValueError(tr("There is no tray for {rows} by {cols} cells.").format(
            rows=rows, cols=cols))
    fit = float(fit)
    if not 0.0 <= fit <= 1.0:
        raise ValueError(tr("The fit must be between {lo} and {hi} mm.").format(lo="0", hi="1"))
    border = float(border)
    opening = _rect(-fit, -fit, cols * unit + fit, rows * unit + fit)
    frame = _rect(-border - fit, -border - fit,
                  cols * unit + border + fit, rows * unit + border + fit)
    return {"frame": [frame, opening], "base": frame.copy(), "size": (
        float(frame[:, 0].max() - frame[:, 0].min()),
        float(frame[:, 1].max() - frame[:, 1].min()))}


# --------------------------------------------------------------------------
#  the name puzzle
# --------------------------------------------------------------------------

def _pack_cells(rows, cols) -> list:
    """One packing of the twelve pentominoes into `rows` x `cols` cells, or nothing.

    The search fills the first free cell of the tray - the bottom left one that is still
    open - with the piece that has the fewest places left there, turning and mirroring it
    as a player would, and gives up after `_PACK_BUDGET` steps: a preview may not hang.
    A branch also ends when a group of free cells of less than five is left over, for no
    piece fits into it. The result is the placed pieces as (name, cells, column, row).
    """
    n_cells = rows * cols
    by_cell = {name: {} for name in PENTOMINO_NAMES}
    for name in PENTOMINO_NAMES:
        for cells in _orientations(_PENTOMINO_CELLS[name]):
            wide = max(x for x, _y in cells) + 1
            high = max(y for _x, y in cells) + 1
            for ox in range(cols - wide + 1):
                for oy in range(rows - high + 1):
                    mask = 0
                    for ax, ay in cells:
                        mask |= 1 << ((oy + ay) * cols + ox + ax)
                    for ax, ay in cells:
                        by_cell[name].setdefault((oy + ay) * cols + ox + ax, []).append(
                            (mask, cells, ox, oy))
    #: cells that have a neighbour to their left, and to their right: the shifts of the
    #: flood below must not wrap from one row to the next
    not_x0 = not_lastx = 0
    for y in range(rows):
        for x in range(cols):
            bit = 1 << (y * cols + x)
            if x:
                not_x0 |= bit
            if x < cols - 1:
                not_lastx |= bit
    full = (1 << n_cells) - 1
    placed, budget = [], _PACK_BUDGET

    def groups_ok(free) -> bool:
        """Every group of free cells of `free` holds at least five cells."""
        rest = free
        while rest:
            low = rest & -rest
            comp, frontier = low, low
            while frontier:
                grow = (((frontier << 1) & not_x0) | ((frontier >> 1) & not_lastx)
                        | (frontier << cols) | (frontier >> cols))
                grow &= free & ~comp
                if not grow:
                    break
                comp |= grow
                frontier = grow
            if comp.bit_count() < 5:
                return False
            rest &= ~comp
        return True

    def rec(remaining, taken) -> bool:
        nonlocal budget
        budget -= 1
        if budget <= 0:
            return False
        if not remaining:
            return True
        free = full & ~taken
        spot = (free & -free).bit_length() - 1
        cands = []
        for name in remaining:
            lst = by_cell[name].get(spot)
            if lst:
                cands.append((len(lst), name, lst))
        if not cands:
            return False
        cands.sort(key=lambda c: (c[0], c[1]))     # by name on a tie: the same search every run
        for _n, name, lst in cands:
            for mask, cells, ox, oy in lst:
                if mask & taken:
                    continue
                placed.append((name, cells, ox, oy))
                remaining.discard(name)
                if groups_ok(free & ~mask) and rec(remaining, taken | mask):
                    return True
                remaining.add(name)
                placed.pop()
        return False

    made = rec(set(PENTOMINO_NAMES), 0)
    return list(placed) if made else []


def pentomino_pack(rows, cols, unit=20.0) -> list:
    """The twelve pentominoes packed into a tray of `rows` x `cols` cells, for a preview.

    A set of pentominoes fills its tray - that is the puzzle - but which set of places
    they take is a search, and a preview may not hang, so the search gives up after a set
    number of steps and a tray that no set can fill comes back empty. The result is the
    placed pieces as (name, loop) with the bottom left of the tray at the origin; the
    packing itself is remembered, so turning the field does not pack it twice.
    """
    rows, cols, unit = int(rows), int(cols), float(unit)
    key = (rows, cols)
    if key not in _PACK_CACHE:
        _PACK_CACHE[key] = _pack_cells(rows, cols)
    return [(name, _cell_loop(cells, unit)
             + np.array([ox * unit, oy * unit], dtype=float))
            for name, cells, ox, oy in _PACK_CACHE[key]]


def _solid(loops, grow, ch) -> np.ndarray:
    """The loops of one letter as one solid piece, grown by `grow` millimetres.

    The letters come from the font with their holes - the counters of a B, O or A - and
    a piece is one part that cannot fall apart, so the holes fill in and the whole grows
    by `grow` with round joins, the way the halos of a layered sign do. A letter that
    falls apart into several pieces - an "i" whose dot does not reach the stem - is
    refused by name: it would drop out of the puzzle.
    """
    made = [np.ascontiguousarray(np.asarray(q, dtype=float).reshape(-1, 2))
            for q in loops or () if len(np.asarray(q)) >= 3]
    if not made:
        raise ValueError(tr("The font draws no {ch}.").format(ch=ch))
    try:
        cs = mf.CrossSection(made, mf.FillRule.EvenOdd)
        if grow > 1e-12:
            cs = cs.offset(grow, mf.JoinType.Round, 2.0)
        parts = cs.decompose()
    except Exception:                                # manifold3d sometimes refuses a jump
        parts = []
    if len(parts) != 1:
        raise ValueError(tr("The letter {ch} falls apart into several pieces: grow the "
                            "letters more or choose another font.").format(ch=ch))
    out = [np.ascontiguousarray(np.asarray(q, dtype=float))
           for q in parts[0].to_polygons() if len(q) >= 3 and polygon_area(q) > 0.0]
    if not out:
        raise ValueError(tr("The letter {ch} falls apart into several pieces: grow the "
                            "letters more or choose another font.").format(ch=ch))
    return max(out, key=polygon_area)


def _grow(loop, d) -> np.ndarray:
    """The loop grown by `d` millimetres with round joins: the pocket of a piece."""
    q = np.ascontiguousarray(np.asarray(loop, dtype=float))
    if d <= 1e-12:
        return q.copy()
    try:
        cs = mf.CrossSection([q], mf.FillRule.EvenOdd).offset(d, mf.JoinType.Round, 2.0)
    except Exception:                                # manifold3d sometimes refuses a jump
        return q.copy()
    out = [np.ascontiguousarray(np.asarray(p, dtype=float))
           for p in cs.to_polygons() if len(p) >= 3 and polygon_area(p) > 0.0]
    return max(out, key=polygon_area) if out else q.copy()


def name_puzzle(name, height=60.0, letters=None, grow=1.5, fit=FIT, border=BORDER,
                base=True) -> dict:
    """A name puzzle: every letter of `name` a piece that stands in a tray.

    Every letter of `name` becomes one solid piece - the loops of the letter with its
    holes filled and grown by `grow` millimetres, so thin strokes stay strong - and the
    letters are spaced so they do not touch, at least four millimetres apart; the spaces
    of the name are gaps. `letters(text, height)` gives the outlines of a piece of text
    in the font, the default font by itself. The tray is a rounded rectangle `border`
    millimetres around all the letters with a pocket for every letter - the outline of
    the piece grown by `fit` - and the base plate, glued under the tray, is the same
    rounded rectangle without the pockets, so every letter has a floor. At most twelve
    letters; the result carries the pieces with their character, the tray, the base and
    the size of the tray.
    """
    name = str(name or "")
    if not name.strip():
        raise ValueError(tr("The name puzzle needs a name."))
    fit = float(fit)
    if not 0.0 <= fit <= 1.0:
        raise ValueError(tr("The fit must be between {lo} and {hi} mm.").format(lo="0", hi="1"))
    letters = letters or _font_letters
    grow = max(0.0, float(grow))
    height = float(height)
    if sum(1 for ch in name if ch.strip()) > MAX_LETTERS:
        raise ValueError(tr("A name puzzle has at most {n} letters.").format(n=MAX_LETTERS))
    pieces, x = [], 0.0
    for ch in name:
        if not ch.strip():
            x += max(PIECE_GAP, 0.5 * height)        # a space is a gap
            continue
        piece = _solid(letters(ch, height), grow, ch)
        lo, hi = _bbox(piece)
        pieces.append((ch, np.ascontiguousarray(piece + np.array([x - float(lo[0]), 0.0]))))
        x += float(hi[0] - lo[0]) + PIECE_GAP
    pts = np.vstack([q for _ch, q in pieces])
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    x0, y0 = float(lo[0]) - border, float(lo[1]) - border
    x1, y1 = float(hi[0]) + border, float(hi[1]) + border
    radius = min(TRAY_RADIUS, 0.5 * min(x1 - x0, y1 - y0))
    tray = np.ascontiguousarray(_tag_outline("rounded", x1 - x0, y1 - y0, radius)
                                + np.array([0.5 * (x0 + x1), 0.5 * (y0 + y1)]))
    made = {"pieces": pieces, "tray": [tray] + [_grow(q, fit) for _ch, q in pieces],
            "base": tray.copy() if base else None, "size": (x1 - x0, y1 - y0)}
    return made


# --------------------------------------------------------------------------
#  the layout for the cut
# --------------------------------------------------------------------------

def _lay_out(loops, gap) -> list:
    """The loops in a row, their bottoms on y = 0 and the left of the first at x = 0."""
    out, x = [], 0.0
    for q in loops:
        q = np.asarray(q, dtype=float)
        lo, hi = _bbox(q)
        out.append(np.ascontiguousarray(q + np.array([x - float(lo[0]), -float(lo[1])],
                                                     dtype=float)))
        x += float(hi[0] - lo[0]) + max(0.0, float(gap))
    return out


def _group(loops) -> tuple:
    """A group of loops moved to the origin and its (w, h): one plate of the layout."""
    pts = np.vstack([np.asarray(q, dtype=float) for q in loops])
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    move = np.array([-float(lo[0]), -float(lo[1])], dtype=float)
    return [np.ascontiguousarray(np.asarray(q, dtype=float) + move) for q in loops], \
        (float(hi[0] - lo[0]), float(hi[1] - lo[1]))


def puzzle_job(kind, size=120.0, gap=GAP, unit=20.0, tray="6x10", border=BORDER,
               name="", height=60.0, letters=None, grow=1.5, fit=FIT, tray_on=True) -> dict:
    """The whole puzzle for the worksheet: the cut loops and the size of the layout.

    `kind` is "tangram", "pentomino" or "name"; the other keywords go to the maker of
    that kind and to `puzzle_job` itself. The result carries `cut` - every loop to cut,
    the pieces first and then the tray and the base, laid out side by side in a row with
    `gap` millimetres between them - and `size`, the width and the height of the layout.
    With `tray_on` off there is no tray and no base: the pieces alone.
    """
    kind = str(kind or "").strip().lower()
    if kind not in KINDS:
        raise ValueError(tr("Unknown puzzle {kind}.").format(kind=kind))
    fit = float(fit)
    if not 0.0 <= fit <= 1.0:
        raise ValueError(tr("The fit must be between {lo} and {hi} mm.").format(lo="0", hi="1"))
    gap = max(0.0, float(gap))
    if kind == "tangram":
        pieces = tangram(size, gap)
        groups = [_group(pieces)]
        if tray_on:
            w = float(size)
            opening = _rect(0.0, 0.0, w + 2.0 * fit, w + 2.0 * fit)
            outer = _rect(-border, -border, w + 2.0 * border + 2.0 * fit,
                          w + 2.0 * border + 2.0 * fit)
            groups += [_group([outer, opening]), _group([outer.copy()])]
    elif kind == "pentomino":
        key = str(tray or "").strip().lower()
        if key not in TRAY_KEYS:
            raise ValueError(tr("There is no tray for {tray}.").format(tray=key))
        rows, cols = (int(v) for v in key.split("x"))
        pieces = pentominoes(unit, gap)
        made = pentomino_tray(rows, cols, unit, border, fit)
        groups = [_group(pieces)]
        if tray_on:
            groups += [_group(made["frame"]), _group([made["base"]])]
    else:
        made = name_puzzle(name, height, letters, grow, fit, border, base=tray_on)
        groups = [_group([q for _ch, q in made["pieces"]])]
        if tray_on:
            groups += [_group(made["tray"])]
            if made["base"] is not None:
                groups += [_group([made["base"]])]
    cut, x, high = [], 0.0, 0.0
    for loops, (w, h) in groups:
        cut += [np.ascontiguousarray(q + np.array([x, 0.0])) for q in loops]
        x += w + gap
        high = max(high, h)
    return {"cut": cut, "size": (max(0.0, x - gap) if groups else 0.0, high)}