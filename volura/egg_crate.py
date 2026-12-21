"""Drawer dividers: an egg-crate insert for a drawer or a box, cut on the laser.

No Qt in this file. It gives the insert as the flat strips to cut from sheet, as boxgen
panels for the 3D preview and as the layout on the worksheet, so it can be tested on its
own and reused by the worksheet.

An **egg-crate insert** divides the inside of a drawer without glue: two sets of flat
strips that slide into each other at right angles - the same joint as the interlocking
slices of `volura.sliceform`. The insert is `clearance` millimetres smaller than the
drawer on every side, so it drops in, and its strips stand `height` - 5 millimetres high,
the depth of a finger below the top of the drawer. The set that runs along the longer
side of the drawer is set **A** and is slotted from the top; the other, set **B**, from
the bottom, so both sets end flush at the top and at the bottom and the insert stands up
on its own. Every slot is as wide as the sheet plus the `fit` and half the height of the
strip plus half the fit deep, so the two sets slide together without forcing.

The compartments are `cols` along the width and `rows` along the depth, of equal size or
of the sizes you type; a size of 0 means "the rest, shared equally". With `frame` the
insert gets a border of its own - two more strips of each set at the outer edges - and
then every strip runs the outer size plus four times the sheet thickness: a slot keeps
two sheet thicknesses of material to the end of its strip, and the strips that cross the
frame do so near the ends of the frame, so they run two thicknesses beyond it at both
ends. The insert is therefore four sheet thicknesses wider and deeper than the drawer;
leave room for that or turn the frame off.

A strip whose compartment along it is wider than 40 mm gets a **finger notch**: a rounded
cut of 25 mm wide and 0.3 of the height of the strip deep in its top edge, in the middle
of the compartment, so a finger reaches into it.

What goes wrong is a `ValueError` with a word the user can act on: a drawer too small or
too big, too few or too many compartments, a sheet too thick, a compartment too narrow
for a finger or sizes that do not add up to the insert.
"""
from __future__ import annotations

import re

import numpy as np

from . import boxgen
from .i18n import tr
from .vector2d import VPath

#: mm, the room the insert keeps to the drawer on every side
CLEARANCE = 1.0
#: mm, the strips stand this much lower than the drawer is high
DROP = 5.0

#: mm, the drawer may not be narrower or wider than this
MIN_SPAN = 40.0
MAX_SPAN = 1000.0
#: mm, the drawer may not be lower or higher than this
MIN_HIGH = 15.0
MAX_HIGH = 300.0
#: the fewest and the most compartments along one axis
MIN_COUNT = 1
MAX_COUNT = 20
#: mm, the sheet may not be thinner or thicker than this
MIN_T = 1.0
MAX_T = 10.0
#: mm, a compartment may not be narrower than the sheet plus this
MIN_INNER = 5.0
#: mm, a compartment span narrower than this gets no finger notch
NOTCH_MIN = 40.0
#: mm, the width of a finger notch
NOTCH_W = 25.0
#: the depth of a finger notch, as a fraction of the height of the strip
NOTCH_D = 0.3
#: the material a slot keeps to the end of its strip, in sheet thicknesses
KEEP = 2.0

#: mm between two strips on the worksheet
GAP = 5.0
#: the most strips in one row on the worksheet
ROW = 6

#: the points of one rounded cut, along the arc
ARC = 12


# --------------------------------------------------------------------------
#  the compartments along one axis
# --------------------------------------------------------------------------

def _sizes(sizes, count, room, t, what) -> list:
    """The inner sizes of the compartments along one axis, in millimetres.

    `sizes` is None for compartments of equal size, else the list the user typed:
    `count` numbers, of which a 0 means "the rest, shared equally" with the other zeros.
    The compartments and the `count - 1` dividers between them fill `room`, so the
    numbers must add up to it with the thickness of the dividers.
    """
    count = int(count)
    if sizes is None:
        each = (room - (count - 1) * t) / float(count)
        if each < t + MIN_INNER:
            raise ValueError(_narrow(each, t))
        return [each] * count
    got = [float(s) for s in sizes]
    if len(got) != count:
        raise ValueError(tr("The {what} are {n} numbers, one for every compartment.")
                         .format(what=what, n=count))
    fixed = sum(s for s in got if s > 0.0)
    zeros = [k for k, s in enumerate(got) if s <= 0.0]
    rest = room - fixed - (count - 1) * t
    if rest < -1e-9 or (not zeros and abs(rest) > 1e-6):
        raise ValueError(tr("The {what} are {got} mm; with the {n} dividers of {t} mm "
                            "between them that is {total} mm, but there is {room} mm.")
                         .format(what=what, got=f"{fixed + (count - 1) * t:g}",
                                 n=count - 1, t=f"{t:g}",
                                 total=f"{fixed + (count - 1) * t:g}", room=f"{room:g}"))
    out = [(rest / len(zeros) if s <= 0.0 else s) for s in got] if zeros else got
    for s in out:
        if s < t + MIN_INNER:
            raise ValueError(_narrow(s, t))
    return out


def _narrow(size, t) -> ValueError:
    """The error of a compartment too narrow to reach into."""
    return ValueError(tr("A compartment of {got} mm is too narrow: with a sheet of {t} mm "
                         "there must be at least {min} mm.").format(got=f"{size:g}",
                                                                    t=f"{t:g}",
                                                                    min=f"{t + MIN_INNER:g}"))


def _layout(sizes, count, outer, framed, t, what) -> tuple:
    """The compartments along one axis and the centres of the dividers between them.

    `outer` is how far the insert reaches along the axis and `framed` says whether a
    strip of the sheet stands at each end of it first, so the compartments then lie
    between the two. Returns the (start, end) of every compartment and the centre of
    every divider between two of them.
    """
    lo = t if framed else 0.0
    room = outer - 2.0 * t if framed else outer
    sizes = _sizes(sizes, count, room, t, what)
    spans, centres, at = [], [], float(lo)
    for k, s in enumerate(sizes):
        spans.append((at, at + s))
        at += s
        if k < count - 1:
            centres.append(at + 0.5 * t)
            at += t
    return spans, centres


def parse_sizes(text, count=None) -> list | None:
    """The sizes the user typed as a list of numbers, or None when the field is empty.

    The field holds the inner sizes of the compartments separated by commas or spaces, as
    in "60, 0, 0", where a 0 means "the rest, shared equally". A word that is no number
    is a `ValueError`; how many numbers there are `dividers` checks.
    """
    text = str(text or "").strip()
    if not text:
        return None
    parts = [p for p in re.split(r"[,;\s]+", text) if p]
    try:
        return [float(p) for p in parts]
    except ValueError:
        raise ValueError(tr("The sizes are numbers in millimetres, separated by commas."))


# --------------------------------------------------------------------------
#  the contour of one strip
# --------------------------------------------------------------------------

def _cut_points(u0, u1, depth, y, rounded, into) -> list:
    """The points of one cut in an edge of a strip, from its left end to its right.

    The cut goes `depth` into the strip - up when `into` is 1, the bottom edge, and down
    when it is -1, the top edge - and back. With `rounded` its bottom is a half-ellipse,
    as in a finger notch; without it the cut is a rectangle, as in a slot.
    """
    a = 0.5 * (u1 - u0)
    cx = 0.5 * (u0 + u1)
    round_d = min(a, depth)                  # the rounded bottom is never wider than the cut
    straight = depth - round_d
    pts = [(u0, y)]
    if rounded:
        for k in range(ARC + 1):
            th = np.pi * k / ARC
            pts.append((cx - a * np.cos(th), y + into * (straight + round_d * np.sin(th))))
    else:
        pts += [(u0, y + into * depth), (u1, y + into * depth)]
    pts.append((u1, y))
    return pts


def _walk(a, b, y, cuts, into) -> list:
    """One edge of a strip as points, walked from `a` to `b` with the `cuts` out of it.

    A cut is a (u0, u1, depth, rounded) tuple that goes `depth` into the strip between
    u0 and u1; `into` is 1 for the bottom edge, where a cut goes up, and -1 for the top
    edge, where it goes down. A cut that reaches the end of the edge is left out: it
    would open the strip.
    """
    step = 1.0 if b > a else -1.0
    lo, hi = min(a, b), max(a, b)
    inside = sorted([c for c in cuts if lo < c[0] and c[1] < hi],
                    key=lambda c: c[0], reverse=step < 0)
    pts = [(a, y)]
    for u0, u1, depth, rounded in inside:
        edge = _cut_points(u0, u1, depth, y, rounded, into)
        pts += edge if step > 0 else edge[::-1]
    pts.append((b, y))
    return pts


def _strip_loop(length, height, slots, notches) -> np.ndarray:
    """The closed contour of one strip as it is cut from the sheet.

    A rectangle of `length` by `height` with the `slots` cut out of its top edge when
    they come from the top and of its bottom edge when they come from the bottom, and
    the `notches` out of its top edge. The contour runs counter-clockwise and starts in
    the bottom left corner, so a slot is a notch in the edge and not a hole.
    """
    def cuts(cut_list, rounded):
        return [(c["u"] - 0.5 * c["width"], c["u"] + 0.5 * c["width"], c["depth"], rounded)
                for c in cut_list]

    top = cuts([s for s in slots if s["top"]], False) + cuts(notches, True)
    bottom = cuts([s for s in slots if not s["top"]], False)
    pts = _walk(0.0, length, 0.0, bottom, 1.0)
    pts += _walk(length, 0.0, height, top, -1.0)
    return np.ascontiguousarray(np.array(pts, dtype=float))


# --------------------------------------------------------------------------
#  the layout on the worksheet
# --------------------------------------------------------------------------

def _arrange(boxes, gap, per_row=ROW) -> list:
    """The shifts that lay the strips out on the worksheet, row by row.

    `boxes` are the (min, max) corners of the strips; within a row the strips stand side
    by side with `gap` millimetres between them and the rows stack downwards with `gap`
    between them, the first row along the top. The whole layout is brought back so its
    bottom left corner is at the origin.
    """
    gap = max(0.0, float(gap))
    placed, top = [], 0.0
    for k in range(0, len(boxes), max(1, int(per_row))):
        row = boxes[k:k + max(1, int(per_row))]
        band = max(float(hi[1] - lo[1]) for lo, hi in row)
        right = None
        for lo, hi in row:
            dx = -float(lo[0]) if right is None else right + gap - float(lo[0])
            dy = (top - band) - float(lo[1])
            placed.append((lo, np.array([dx, dy], dtype=float)))
            right = dx + float(hi[0])
        top = top - band - gap
    if not placed:
        return []
    back = np.min([np.asarray(lo, dtype=float) + shift for lo, shift in placed], axis=0)
    return [np.asarray(shift - back, dtype=float) for _lo, shift in placed]


def _matrix(x_col, y_col, z_col, off) -> np.ndarray:
    """The 4x4 matrix that puts a strip in its place in the drawer: a true rotation."""
    return boxgen._matrix(x_col, y_col, z_col, off)


# --------------------------------------------------------------------------
#  the insert
# --------------------------------------------------------------------------

def dividers(width, depth, height, cols=3, rows=2, t=3.0, fit=0.15, clearance=CLEARANCE,
             col_sizes=None, row_sizes=None, frame=False, finger_notch=True) -> dict:
    """The egg-crate insert for a drawer of `width` by `depth` by `height` mm inside.

    `cols` and `rows` are the number of compartments along the width and along the depth
    (1..20), `t` the thickness of the sheet in millimetres, `fit` the room on a slot,
    `clearance` the room the insert keeps to the drawer on every side, `col_sizes` and
    `row_sizes` the inner sizes of the compartments (see `_sizes`) and `frame` puts a
    border of strips around the compartments. `finger_notch` cuts a rounded notch in the
    top edge of every strip above a compartment wider than 40 mm.

    The result is `{"strips", "panels", "cut", "labels", "size", "compartments", "outer",
    "height"}`:

    - "strips": one dict per strip, A1 up and B1 up - the set that runs along the longer
      side of the drawer first - with its "name", its "loop" (the contour to cut, in its
      own coordinates: u along the strip from its left end, v across it, 0 at its bottom
      edge), its "slots" (one per crossing, with the point of the crossing in the drawer,
      the position of the slot along the strip, its width, its depth and whether it comes
      out of the top edge) and its "notches";
    - "panels": the strips as boxgen panels, in their place in the drawer, for the 3D
      preview;
    - "cut": the contours of the strips laid out on the worksheet, in rows, the bottom
      left of the layout at the origin;
    - "labels": the name of every strip and the point of the worksheet where its name
      goes, so the window can engrave it with the font of its choosing;
    - "size": the (width, height) of the layout in millimetres;
    - "compartments": the (x0, y0, x1, y1) of every compartment in the top view, "outer"
      the (width, depth) of the insert and "height" how high the strips stand.
    """
    width, depth, height = float(width), float(depth), float(height)
    t, fit = float(t), max(0.0, float(fit))
    clearance = max(0.0, float(clearance))
    cols, rows = int(cols), int(rows)
    if not MIN_SPAN <= width <= MAX_SPAN:
        raise ValueError(tr("The inner width of the drawer must be between {lo} and {hi} "
                            "mm.").format(lo=MIN_SPAN, hi=MAX_SPAN))
    if not MIN_SPAN <= depth <= MAX_SPAN:
        raise ValueError(tr("The inner depth of the drawer must be between {lo} and {hi} "
                            "mm.").format(lo=MIN_SPAN, hi=MAX_SPAN))
    if not MIN_HIGH <= height <= MAX_HIGH:
        raise ValueError(tr("The inner height of the drawer must be between {lo} and {hi} "
                            "mm.").format(lo=MIN_HIGH, hi=MAX_HIGH))
    if not MIN_COUNT <= cols <= MAX_COUNT:
        raise ValueError(tr("There must be between {lo} and {hi} columns.")
                         .format(lo=MIN_COUNT, hi=MAX_COUNT))
    if not MIN_COUNT <= rows <= MAX_COUNT:
        raise ValueError(tr("There must be between {lo} and {hi} rows.")
                         .format(lo=MIN_COUNT, hi=MAX_COUNT))
    if cols == 1 and rows == 1:
        raise ValueError(tr("One column and one row is one compartment: there is nothing "
                            "to divide."))
    if not MIN_T <= t <= MAX_T:
        raise ValueError(tr("The sheet must be between {lo} and {hi} mm thick.")
                         .format(lo=MIN_T, hi=MAX_T))

    # the insert is smaller than the drawer by the clearance on every side
    outer_w = width - 2.0 * clearance
    outer_d = depth - 2.0 * clearance
    high = height - DROP
    # how far the strips run beyond the frame: two sheet thicknesses at both ends
    over = KEEP * t if frame else 0.0
    x_spans, x_cut = _layout(col_sizes, cols, outer_w, frame, t, tr("column widths"))
    y_spans, y_cut = _layout(row_sizes, rows, outer_d, frame, t, tr("row depths"))
    # the strips that run along Y stand at these x, the ones along X at these y
    at_x = list(x_cut) + ([0.5 * t, outer_w - 0.5 * t] if frame else [])
    at_y = list(y_cut) + ([0.5 * t, outer_d - 0.5 * t] if frame else [])
    # set A is the set along the longer side of the drawer: it is slotted from the top
    if outer_w >= outer_d:
        sets = (("A", "x", at_y, outer_w, x_spans, at_x),
                ("B", "y", at_x, outer_d, y_spans, at_y))
    else:
        sets = (("A", "y", at_x, outer_d, y_spans, at_y),
                ("B", "x", at_y, outer_w, x_spans, at_x))

    strips = []
    for letter, axis, at, span, spans, other in sets:
        for k, p in enumerate(at):
            slots = [{"at": (q, p) if axis == "x" else (p, q), "u": q + over,
                      "width": t + fit, "depth": 0.5 * high + 0.5 * fit,
                      "top": letter == "A"} for q in other]
            notches = []
            if finger_notch:
                for s0, s1 in spans:
                    if s1 - s0 > NOTCH_MIN:
                        mid = 0.5 * (s0 + s1)
                        notches.append({"at": (mid, p) if axis == "x" else (p, mid),
                                        "u": mid + over, "width": NOTCH_W,
                                        "depth": NOTCH_D * high, "top": True})
            length = span + 2.0 * over
            strips.append({"name": f"{letter}{k + 1}", "axis": axis, "at": float(p),
                           "start": -over, "end": span + over, "length": length,
                           "height": high, "t": t,
                           "loop": _strip_loop(length, high, slots, notches),
                           "slots": slots, "notches": notches})

    boxes = [(np.array([0.0, 0.0]), np.array([s["length"], high])) for s in strips]
    cut, labels = [], []
    for s, shift in zip(strips, _arrange(boxes, GAP)):
        s["cut"] = np.ascontiguousarray(np.asarray(s["loop"], dtype=float) + shift)
        cut.append(s["cut"])
        mid = 0.5 * (s["loop"].min(axis=0) + s["loop"].max(axis=0)) + shift
        labels.append((s["name"], np.asarray(mid, dtype=float)))
    pts = np.vstack(cut) if cut else np.zeros((1, 2))
    size = (float(pts[:, 0].max()), float(pts[:, 1].max()))

    panels = []
    for s in strips:
        if s["axis"] == "x":
            # u along the strip becomes X, its height Z, its thickness -Y
            m = _matrix((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0),
                        (s["start"], s["at"] + 0.5 * t, 0.0))
        else:
            # u along the strip becomes Y, its height Z, its thickness X
            m = _matrix((0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0),
                        (s["at"] - 0.5 * t, s["start"], 0.0))
        panels.append(boxgen.Panel(s["name"], VPath(np.asarray(s["loop"], dtype=float),
                                                    True, filled=True), m, t))

    compartments = [(x0, y0, x1, y1) for x0, x1 in x_spans for y0, y1 in y_spans]
    return {"strips": strips, "panels": panels, "cut": cut, "labels": labels, "size": size,
            "compartments": compartments, "outer": (outer_w, outer_d), "height": high}