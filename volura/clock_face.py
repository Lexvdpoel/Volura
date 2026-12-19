"""The clock face for the laser: a worksheet command that draws a face for a quartz movement.

No Qt in this module (the letters of the numerals come from `fonts.text_loops`, which is
quiet without a Qt app), so a face can be made, measured and tested on its own.

A face is data: `clock_face()` gives the cut loops (the outline, the centre hole for the
spindle of a quartz movement and an optional keyhole hanger) and the engrave loops (the
hour and minute marks and the numerals), which the window puts on the cut and engrave
layers in one undo step. The marks and the numerals stand upright and never cross the
centre hole or each other: when they do not fit on the face `clock_face()` says so.
"""
from __future__ import annotations

import math

import numpy as np

from .i18n import tr

#: the smallest and the largest face, in mm
SIZE_MIN = 60.0
SIZE_MAX = 600.0
#: the smallest and the largest centre hole for the spindle, in mm
HOLE_MIN = 3.0
HOLE_MAX = 12.0
#: the largest chord error of a sampled circle or arc, in mm
CHORD_ERROR = 0.05
#: the default diameter of the centre hole, in mm
DEFAULT_HOLE_D = 7.5
#: the height of a numeral as a fraction of the size of the face
NUMERAL_HEIGHT = 0.09
#: the default inset of the marks from the edge, in mm
MARK_INSET = 4.0
#: the default length of an hour mark, in mm
HOUR_LEN = 8.0
#: the mm of air between the marks and the numerals
NUMERAL_ROOM = 2.0
#: the mm of air a numeral keeps around the centre hole
HOLE_ROOM = 10.0
#: the top of a keyhole hanger below the top edge, as a fraction of the size of the face
KEYHOLE_BELOW = 0.12

ROMAN = ("XII", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI")


def numeral_texts(kind) -> list[str]:
    """The twelve hour numbers, from 12 clockwise: Arabic, Roman (IV, not IIII) or none."""
    kind = str(kind or "arabic").lower()
    if kind == "arabic":
        return [str(h) if h else "12" for h in range(12)]
    if kind == "roman":
        return list(ROMAN)
    return []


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
    n = max(12, math.ceil(math.pi / math.acos(max(-1.0, 1.0 - CHORD_ERROR
                                              / max(float(radius), 1e-9)))))
    t = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    return np.column_stack([at[0] + float(radius) * np.cos(t), at[1] + float(radius) * np.sin(t)])


def face_outline(shape, size, radius=10.0) -> np.ndarray:
    """The outline of the face, centred on (0, 0), counter-clockwise.

    "round" is a circle of diameter `size`; "square" is a square of side `size` with
    rounded corners of `radius`, clamped to half the side (at half the side the edges
    are gone and it is a circle with four quarter arcs).
    """
    size = float(size)
    shape = str(shape or "round").lower()
    if shape == "round":
        return _circle(size / 2.0)
    if shape == "square":
        r = max(0.0, min(float(radius), size / 2.0))
        h = size / 2.0
        if r <= 1e-9:
            return np.array([[-h, -h], [h, -h], [h, h], [-h, h]], dtype=float)
        pts = [_arc(h - r, -h + r, r, -90.0, 0.0), _arc(h - r, h - r, r, 0.0, 90.0),
               _arc(-h + r, h - r, r, 90.0, 180.0), _arc(-h + r, -h + r, r, 180.0, 270.0)]
        return np.ascontiguousarray(np.vstack(pts), dtype=float)
    raise ValueError(tr("The shape of a clock face is round or square."))


def _rect_mark(theta, r_in, r_out, width) -> np.ndarray:
    """A thin rectangle from radius `r_in` to `r_out` along the direction `theta`,
    `width` wide across it, counter-clockwise."""
    u = np.array([math.cos(theta), math.sin(theta)])
    v = np.array([-math.sin(theta), math.cos(theta)])
    a, b = r_in * u, r_out * u
    hw = 0.5 * float(width)
    return np.array([a - hw * v, a + hw * v, b + hw * v, b - hw * v], dtype=float)


def marks(size, style="lines", hour_len=HOUR_LEN, minute_len=3.0, width=1.5,
          inset=MARK_INSET, minutes=True) -> list[np.ndarray]:
    """The hour and minute marks as closed loops pointing at the centre.

    Twelve hour marks of `width` and, with `minutes`, 48 minute marks of `width/2`
    (the hour positions are left to the hour marks). The outer end of every mark is
    `inset` mm inside the edge; for a square face that is inside the inscribed circle
    of the square, which is simplest and still looks right. "dots" gives round dots
    (diameter `2 * width` for hours, `width` for minutes) instead of lines, "none"
    gives nothing.
    """
    style = str(style or "lines").lower()
    if style == "none":
        return []
    if style not in ("lines", "dots"):
        raise ValueError(tr("The marks of a clock face are lines, dots or none."))
    r_out = float(size) / 2.0 - float(inset)
    hour_len, minute_len = float(hour_len), float(minute_len)
    out = []
    for i in range(12):
        theta = math.pi / 2.0 - i * math.pi / 6.0            # 12 at the top, clockwise
        if style == "dots":
            out.append(_circle(float(width), (r_out * math.cos(theta), r_out * math.sin(theta))))
        else:
            out.append(_rect_mark(theta, r_out - hour_len, r_out, float(width)))
    if minutes:
        for i in range(60):
            if i % 5 == 0:
                continue
            theta = math.pi / 2.0 - i * math.pi / 30.0
            if style == "dots":
                out.append(_circle(0.5 * float(width),
                                   (r_out * math.cos(theta), r_out * math.sin(theta))))
            else:
                out.append(_rect_mark(theta, r_out - minute_len, r_out, 0.5 * float(width)))
    return out


def _centred(text, family, height, bold) -> list[np.ndarray]:
    """The loops of `text`, centred on the origin; empty without a Qt app or without fonts."""
    from PySide6.QtGui import QGuiApplication
    if QGuiApplication.instance() is None:
        return []
    from . import fonts
    if not fonts.has_fonts():
        return []
    try:
        loops = fonts.text_loops(text, family=family, height=float(height), bold=bool(bold))
    except Exception:
        return []
    if not loops:
        return []
    allp = np.concatenate([np.asarray(L, dtype=float) for L in loops])
    c = 0.5 * (allp.min(axis=0) + allp.max(axis=0))
    return [np.ascontiguousarray(np.asarray(L, dtype=float) - c) for L in loops]


def numeral_placements(size, kind="arabic", height=None, inset=None, family=None, bold=False,
                       only_quarters=False) -> list[tuple[list[np.ndarray], tuple]]:
    """The numerals with their boxes: one entry per numeral, its centred loops and the
    box (x0, y0, x1, y1) it fills, upright and centred on its hour angle.

    The centre of a numeral stands at a radius that keeps its box inside the marks:
    `inset` mm inside the edge by default (the marks take `inset + hour_len + 2` mm)
    and `half the box diagonal` more, so the corners clear the marks. Empty for
    "none", for only quarters when asked for, and without a Qt app or without fonts.
    """
    texts = numeral_texts(kind)
    if not texts:
        return []
    size = float(size)
    height = float(height) if height else NUMERAL_HEIGHT * size
    base = (float(inset) if inset is not None
            else MARK_INSET + HOUR_LEN + NUMERAL_ROOM)
    keep = (0, 3, 6, 9) if only_quarters else range(12)
    out = []
    for i in keep:
        loops = _centred(texts[i], family, height, bold)
        if not loops:
            continue
        allp = np.concatenate([np.asarray(L, dtype=float) for L in loops])
        x0, y0 = allp.min(axis=0)
        x1, y1 = allp.max(axis=0)
        diag = math.hypot(float(x1 - x0), float(y1 - y0))
        theta = math.pi / 2.0 - i * math.pi / 6.0
        r = size / 2.0 - base - 0.5 * diag
        c = np.array([r * math.cos(theta), r * math.sin(theta)])
        box = (float(x0 + c[0]), float(y0 + c[1]), float(x1 + c[0]), float(y1 + c[1]))
        out.append(([np.ascontiguousarray(L + c) for L in loops], box))
    return out


def numerals(size, kind="arabic", height=None, inset=None, family=None, bold=False,
             only_quarters=False) -> list[np.ndarray]:
    """The hour numerals as loops: 1..12 ("arabic"), I..XII ("roman", IV not IIII)
    or nothing ("none"). Upright, each centred on its hour angle, 12 at the top and
    the numbers running clockwise; see `numeral_placements` for where they stand.
    """
    return [L for loops, _box in numeral_placements(size, kind, height, inset, family, bold,
                                                    only_quarters)
            for L in loops]


def centre_hole(d=DEFAULT_HOLE_D) -> np.ndarray:
    """The hole for the spindle of a standard quartz movement: a circle of diameter
    `d` (3..12 mm, 7.5 by default), centred on (0, 0).
    """
    return _circle(float(d) / 2.0)


def keyhole(size, shape, d_head=8.0, d_slot=4.0, length=8.0, enabled=True) -> np.ndarray | None:
    """The optional keyhole-shaped hanger cut-out, on the vertical axis, or None.

    A circle of `d_head` with a slot of width `d_slot` going up by `length`, as one
    closed loop: the screw head goes through the circle and the face slides down, so
    the head ends up behind the slot. The top of the cut-out stands `0.12 x size`
    below the top edge (the same for a round and a square face), so it hides behind
    the face when it hangs. The face is cut through, which is fine for a plywood face.
    """
    if not enabled:
        return None
    size = float(size)
    rh, hw = float(d_head) / 2.0, float(d_slot) / 2.0
    if hw >= rh:
        raise ValueError(tr("The slot of a keyhole hanger must be narrower than its head."))
    if float(length) <= math.sqrt(rh * rh - hw * hw):
        raise ValueError(tr("The slot of a keyhole hanger must be longer than its head."))
    y_top = size / 2.0 - KEYHOLE_BELOW * size               # the top of the slot
    yc = y_top - float(length)                              # the centre of the head circle
    y_join = yc + math.sqrt(rh * rh - hw * hw)              # where the slot meets the circle
    a = math.asin(hw / rh)                                  # the slot, seen from the centre
    pts = [np.array([[-hw, y_top], [-hw, y_join]], dtype=float)]
    t = np.linspace(math.pi / 2.0 + a, 2.5 * math.pi - a, 240)
    pts.append(np.column_stack([rh * np.cos(t), yc + rh * np.sin(t)]))
    pts.append(np.array([[hw, y_join], [hw, y_top]], dtype=float))
    return np.ascontiguousarray(np.vstack(pts), dtype=float)


#: the keyhole builder under another name: inside `clock_face` the parameter of that
#: name would shadow the function
_keyhole = keyhole

#: the material the keyhole keeps to a numeral, mm
KEYHOLE_ROOM = 2.0


def _boxes_overlap(a, b, tol=1e-6) -> bool:
    """Two boxes (x0, y0, x1, y1) that share more than a hair of area."""
    return (min(a[2], b[2]) - max(a[0], b[0]) > tol
            and min(a[3], b[3]) - max(a[1], b[1]) > tol)


def _box_distance(box) -> float:
    """How far the box (x0, y0, x1, y1) stands from the origin."""
    dx = max(box[0], -box[2], 0.0)
    dy = max(box[1], -box[3], 0.0)
    return math.hypot(dx, dy)


def clock_face(shape="round", size=200, radius=10, marks_style="lines", minutes=True,
               numerals="arabic", only_quarters=False, family=None, bold=False,
               hole_d=DEFAULT_HOLE_D, keyhole=False, num_height=None, at=(0, 0)) -> dict:
    """A clock face as data: "cut" the outline, the centre hole and the keyhole, and
    "engrave" the marks and the numerals; all moved to `at`.

    Raises a clear ValueError when the size is outside 60..600 mm, the centre hole
    outside 3..12 mm, or the numerals do not fit: their boxes must not cross each
    other and must stay outside a circle of `hole_d/2 + 10` mm around the centre.
    A keyhole that would cut through a numeral (the 12) moves down below it.
    """
    size = float(size)
    if not SIZE_MIN <= size <= SIZE_MAX:
        raise ValueError(tr("A clock face is between {lo:g} and {hi:g} mm.").format(
            lo=SIZE_MIN, hi=SIZE_MAX))
    hole_d = float(hole_d)
    if not HOLE_MIN <= hole_d <= HOLE_MAX:
        raise ValueError(tr("The centre hole of a clock movement is between {lo:g} and {hi:g} "
                            "mm.").format(lo=HOLE_MIN, hi=HOLE_MAX))
    cut = [face_outline(shape, size, radius), centre_hole(hole_d)]
    hanger = _keyhole(size, shape, enabled=bool(keyhole))
    if hanger is not None:
        cut.append(hanger)
    engrave = marks(size, marks_style, minutes=minutes)
    keep_out = hole_d / 2.0 + HOLE_ROOM
    boxes = []
    for loops, box in numeral_placements(size, numerals, num_height, None, family, bold,
                                         only_quarters):
        if _box_distance(box) < keep_out - 1e-6 or any(_boxes_overlap(box, o) for o in boxes):
            raise ValueError(tr("The numerals do not fit on a face of {size} mm: make the "
                                "face larger or the numerals smaller.").format(size=f"{size:g}"))
        boxes.append(box)
        engrave.extend(loops)
    if hanger is not None:
        # the keyhole is cut through the face, so it must not cut through the 12: it moves
        # down below the numerals it would touch, and stays clear of the centre hole
        lo, hi = hanger.min(axis=0), hanger.max(axis=0)
        grown = (lo[0] - KEYHOLE_ROOM, lo[1] - KEYHOLE_ROOM, hi[0] + KEYHOLE_ROOM,
                 hi[1] + KEYHOLE_ROOM)
        hit = [b for b in boxes if _boxes_overlap(grown, b)]
        if hit:
            drop = hi[1] - (min(b[1] for b in hit) - KEYHOLE_ROOM)
            hanger = hanger - np.array([0.0, drop])
            if hanger[:, 1].min() < keep_out:
                raise ValueError(tr("The keyhole hanger does not fit between the numerals and "
                                    "the centre hole: make the face larger or the numerals "
                                    "smaller."))
            cut[-1] = hanger
    off = np.asarray(at, dtype=float)
    return {"cut": [np.ascontiguousarray(L + off) for L in cut],
            "engrave": [np.ascontiguousarray(L + off) for L in engrave]}