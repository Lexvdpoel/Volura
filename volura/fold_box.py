"""The flat layout (dieline) of a folding cardboard box or of a folded card.

A carton is one flat piece of board: four side panels in a row, a closure with a tuck
flap on two of them, dust flaps on the two narrow ones and a glue flap on the end that
closes the tube. A card is the same idea with fewer panels: half, three - the middle one
folds inside the outer two - or a gatefold.

What is cut and what is folded are two different things for the machine. The cut lines
are the outline of the layout, one closed loop with a few short slits, and go on the cut
layer; the folds are score lines - straight segments that never run along a cut line -
and go on a layer of their own that the laser burns lightly, so the board bends there
instead of cutting through. For thick card the same folds can go as a perforation of
short dashes on the cut layer.

The coordinates are millimetres with Y up and the bottom left of the layout at the
origin. Every function gives back a dict with the cut lines (the closed outline first,
then the open slits), the score lines (two-point segments) and the size of the layout,
so the window can put them on the layers of the worksheet and draw a preview of them.
"""
from __future__ import annotations

import math

import numpy as np

from .i18n import tr
from .vector2d import arc_points

#: mm, the width of the glue flap of a carton when nothing else is said
GLUE_DEFAULT = 12.0
#: mm, the narrowest glue flap that still has something to glue with
GLUE_MIN = 5.0
#: mm, the thickest board a layout is made for
THICKNESS_MAX = 3.0
#: mm, the deepest tuck flap when nothing else is said
TUCK_MAX = 20.0
#: mm, the length of the lock slits at the ends of a tuck fold
LOCK_SLIT = 2.0
#: mm, how far the lock slits stand from the ends of the fold they belong to
LOCK_SLIT_INSET = 1.0
#: mm, the panel of a tri-fold card that folds in first is this much narrower than the others
TRI_INNER = 2.0
#: degrees, the taper of the glue flap at both of its ends
GLUE_TAPER = 15.0

#: the ways a card folds
FOLDS = ("half", "tri", "gate")
#: the ways a card lies
ORIENTATIONS = ("landscape", "portrait")


def _arc(center, r, a0, a1) -> list:
    """The points of an arc from `a0` to `a1` radians, as (x, y) pairs."""
    pts = arc_points(np.asarray(center, dtype=float), r, a0, a1)
    return [(float(p[0]), float(p[1])) for p in pts]


def _dedupe(pts) -> list:
    """The points without the ones that stand on the point before them."""
    out = []
    for x, y in pts:
        if out and math.hypot(float(x) - out[-1][0], float(y) - out[-1][1]) <= 1e-9:
            continue
        out.append((float(x), float(y)))
    return out


def _array(pts) -> np.ndarray:
    """A list of (x, y) pairs as an array of points."""
    return np.ascontiguousarray(np.asarray(pts, dtype=float).reshape(-1, 2), dtype=float)


def _size(cut, score) -> tuple:
    """The width and the height of a layout, from the points of its lines."""
    pts = np.vstack([q for q in list(cut) + list(score) if len(q)])
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    return float(hi[0] - lo[0]), float(hi[1] - lo[1])


# --------------------------------------------------------------------------
#  the tuck end carton
# --------------------------------------------------------------------------

def tuck_end(L, W, H, t=0.4, glue=GLUE_DEFAULT, tuck=None, dust=True) -> dict:
    """The flat layout of a reverse tuck end carton of an inner size of L x W x H mm.

    The four side panels stand in a row - length, width, length, width - every one board
    thickness `t` wider than the box it folds around, so the folds land on the inside of
    the corner; on the end a glue flap of `glue` mm, tapered at both ends, closes the
    tube. The first length panel carries the top closure with its tuck flap, the third
    the bottom one on the other side - a reverse tuck end - and the two width panels
    their dust flaps when `dust`. The tuck flap is `tuck` mm deep (by default three
    fifths of the width, at most 20 mm) with rounded corners, and has a small lock slit
    at both ends of its fold, so the flap seats instead of springing open.

    What goes wrong is a `ValueError` with what the board cannot do: a size of nothing,
    a board thicker than 3 mm, a glue flap narrower than 5 mm or a tuck deeper than the
    box is wide.
    """
    L, W, H, t, glue = (float(v) for v in (L, W, H, t, glue))
    if min(L, W, H) <= 0.0:
        raise ValueError(tr("The length, the width and the height of the box must all be "
                            "bigger than nothing."))
    if not 0.0 <= t <= THICKNESS_MAX:
        raise ValueError(tr("The board thickness must be between 0 and 3 mm."))
    if glue < GLUE_MIN:
        raise ValueError(tr("The glue flap must be at least 5 mm wide."))
    tuck = min(0.6 * W, TUCK_MAX) if tuck is None else float(tuck)
    if tuck > W:
        raise ValueError(tr("The tuck flap of {tuck:g} mm is deeper than the box is wide; "
                            "{w:g} mm is the most that fits.").format(tuck=tuck, w=W))

    # the panels of the tube, each board thickness wider than the box it folds around
    x = [0.0, L + t]
    for width in (W + t, L + t, W + t):
        x.append(x[-1] + width)
    x0, x1, x2, x3, x4 = x
    end = x4 + glue
    taper = glue * math.tan(math.radians(GLUE_TAPER))
    depth = W                       # a closure folds over the width of the box
    dust_d = 0.5 * W                # a dust flap reaches half way over the top
    dust_i = 0.25 * W               # and tapers in by that much at every side
    r = min(tuck / 3.0, 0.45 * (L + t))       # the rounded corners of the tuck flap
    slit = min(LOCK_SLIT, 0.5 * depth)        # the lock slits, on a narrow box shorter
    inset = min(LOCK_SLIT_INSET, 0.25 * (L + t))

    # the outline: the body with the closures, the tuck flaps, the dust flaps and the
    # glue flap around it, as one loop that runs counter-clockwise
    pts = [(0.0, 0.0), (x1, 0.0)]
    if dust:
        pts += [(x1 + dust_i, -dust_d), (x2 - dust_i, -dust_d)]
    pts += [(x2, 0.0), (x2, -depth), (x2, -depth - tuck + r)]
    pts += _arc((x2 + r, -depth - tuck + r), r, math.pi, 1.5 * math.pi)
    pts += _arc((x3 - r, -depth - tuck + r), r, 1.5 * math.pi, 2.0 * math.pi)
    pts += [(x3, -depth - tuck + r), (x3, -depth), (x3, 0.0)]
    if dust:
        pts += [(x3 + dust_i, -dust_d), (x4 - dust_i, -dust_d)]
    pts += [(x4, 0.0), (end, taper), (end, H - taper), (x4, H)]
    if dust:
        pts += [(x4 - dust_i, H + dust_d), (x3 + dust_i, H + dust_d), (x3, H)]
    pts += [(x2, H)]
    if dust:
        pts += [(x2 - dust_i, H + dust_d), (x1 + dust_i, H + dust_d), (x1, H)]
    pts += [(x1, H + depth), (x1, H + depth + tuck - r)]
    pts += _arc((x1 - r, H + depth + tuck - r), r, 0.0, 0.5 * math.pi)
    pts += _arc((x0 + r, H + depth + tuck - r), r, 0.5 * math.pi, math.pi)
    pts += [(x0, H + depth + tuck - r), (x0, H + depth)]

    # the folds: the four panel folds, the two closure folds, the two tuck folds and,
    # when there are dust flaps, the four folds they hang on
    score = [[(x1, 0.0), (x1, H)], [(x2, 0.0), (x2, H)], [(x3, 0.0), (x3, H)],
             [(x4, 0.0), (x4, H)],
             [(x0, H), (x1, H)], [(x2, 0.0), (x3, 0.0)],
             [(x0, H + depth), (x1, H + depth)], [(x2, -depth), (x3, -depth)]]
    if dust:
        score += [[(x1, H), (x2, H)], [(x3, H), (x4, H)],
                  [(x1, 0.0), (x2, 0.0)], [(x3, 0.0), (x4, 0.0)]]
    score = [_array(line) for line in score]

    # the lock slits at the ends of the two tuck folds, into the closure beside them
    cut = [_array(_dedupe(pts))]
    for sx, sy in ((x0 + inset, H + depth), (x1 - inset, H + depth),
                   (x2 + inset, -depth), (x3 - inset, -depth)):
        cut.append(_array([(sx, sy), (sx, sy - slit if sy > 0.0 else sy + slit)]))

    return {"cut": cut, "score": score, "size": _size(cut, score)}


# --------------------------------------------------------------------------
#  the folded card
# --------------------------------------------------------------------------

def card(w, h, folds="half", orientation="landscape") -> dict:
    """The flat layout of a folded card of the finished size w x h mm.

    A card in half is two panels with one score line between them; a card in three has
    two score lines and a last panel `TRI_INNER` mm narrower, so it folds in first under
    the first one (a letter fold); a gatefold has two outer panels of half the width folding to the middle.
    In landscape the folds run vertically and the panels stand side by side, in portrait
    horizontally and stacked.
    """
    w, h = float(w), float(h)
    if w <= 0.0 or h <= 0.0:
        raise ValueError(tr("The size of the card must be bigger than nothing."))
    if folds not in FOLDS:
        raise ValueError(tr("A card folds in half, in three or as a gatefold."))
    if orientation not in ORIENTATIONS:
        raise ValueError(tr("A card lies landscape or portrait."))
    if folds == "half":
        panels = [w, w]
    elif folds == "tri":
        # a letter fold: the last panel folds in first, under the first one, so it is the
        # narrower one; the middle panel is the back of the folded card
        panels = [w, w, w - TRI_INNER]
    else:
        panels = [0.5 * w, w, 0.5 * w]
    if orientation == "landscape":
        across = panels                    # the panels stand side by side
    else:
        across = [h] * len(panels)         # they stand on each other
        if folds == "tri":
            across[2] -= TRI_INNER         # the last one folds inside, under the first
    if min(across) <= 0.0:
        raise ValueError(tr("The card is too narrow for a panel that folds inside it."))

    at = [0.0]
    for panel in across:
        at.append(at[-1] + panel)
    if orientation == "landscape":
        size = (at[-1], h)
        score = [[(x, 0.0), (x, size[1])] for x in at[1:-1]]
    else:
        size = (w, at[-1])
        score = [[(0.0, y), (size[0], y)] for y in at[1:-1]]
    outline = [(0.0, 0.0), (size[0], 0.0), (size[0], size[1]), (0.0, size[1])]
    return {"cut": [_array(outline)],
            "score": [_array(line) for line in score],
            "size": size}


# --------------------------------------------------------------------------
#  the perforation
# --------------------------------------------------------------------------

def _at(pts, lengths, d) -> np.ndarray:
    """The point `d` mm along a polyline whose segments have the lengths `lengths`."""
    total = float(lengths.sum())
    d = min(max(float(d), 0.0), total)
    k, left = 0, d
    while k < len(lengths) and left > lengths[k]:
        left -= lengths[k]
        k += 1
    if k >= len(lengths):
        return np.asarray(pts[-1], dtype=float).copy()
    step = lengths[k]
    u = 0.0 if step <= 0.0 else left / step
    return np.asarray(pts[k], dtype=float) + u * (np.asarray(pts[k + 1], dtype=float)
                                                  - np.asarray(pts[k], dtype=float))


def _dash(pts, lengths, a, b) -> np.ndarray:
    """One dash of a perforation, from `a` mm to `b` mm along the polyline."""
    return np.ascontiguousarray(np.array([_at(pts, lengths, a), _at(pts, lengths, b)],
                                         dtype=float), dtype=float)


def perforate(score_lines, cut=3.0, gap=1.0) -> list:
    """The score lines as dashed cut lines: `cut` mm cut and `gap` mm uncut.

    Every line starts and ends with half a gap, so the corners of the layout stay
    attached and the piece only comes loose where it is meant to; a line too short for a
    dash and a gap gets one dash of what is left, and a line of nothing at all is left
    out. A polyline is walked along, so a fold that is not straight works too.
    """
    cut, gap = float(cut), float(gap)
    if cut <= 0.0:
        raise ValueError(tr("The dash of a perforation must be bigger than nothing."))
    if gap < 0.0:
        raise ValueError(tr("The gap of a perforation cannot be smaller than nothing."))
    out = []
    for line in score_lines:
        pts = np.asarray(line, dtype=float).reshape(-1, 2)
        if len(pts) < 2:
            continue
        seg = np.diff(pts, axis=0)
        lengths = np.hypot(seg[:, 0], seg[:, 1])
        total = float(lengths.sum())
        if total <= 0.0:
            continue
        if total <= gap:            # not even a gap and a dash of something fits
            continue
        period = cut + gap
        n = int(total // period) if period > 0 else 0
        if n < 1:                   # too short for a dash and a gap: one dash of what is left
            out.append(_dash(pts, lengths, 0.5 * gap, total - 0.5 * gap))
            continue
        for k in range(n):          # a dash, a gap, a dash … with half a gap at both ends
            a = 0.5 * gap + k * period
            out.append(_dash(pts, lengths, a, a + cut))
    return out