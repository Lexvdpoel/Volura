"""Advent calendars: a worksheet command that draws one for the laser.

An advent calendar is a stack of flat plates that glue up: a front plate - a house front with
a pitched roof, a fir tree or a plain rectangle - with 24 numbered doors, a spacer with a
pocket behind every door for a small gift and a back plate with a keyhole hanger to hang the
whole thing on. Every door is cut on its top, right and bottom side and hangs on a living
hinge of short slits along its left edge, so it opens to the right like a real door and stays
in the sheet when it is open.

The numbers 1 to 24 do not stand in reading order: `random.Random(seed)` shuffles them, so
every morning is a surprise and not a grid of numbers. `shuffle=False` keeps the reading
order.

A calendar is data: `advent()` gives the plates and where the doors stand, `layout()` lays
them side by side and the window puts the cut loops, the open paths of the doors and the
slits of their hinges on the cut layer and the numbers on the engrave layer, in one undo
step. No Qt in this module - the numbers come from a `letters(text, height)` callable that
defaults to `fonts.text_loops`, as in `calendar_discs`, so a calendar can be made, measured
and tested on its own.
"""
from __future__ import annotations

import math
import random

import manifold3d as mf
import numpy as np

from .boxgen import living_hinge
from .i18n import tr

#: mm, the smallest and the largest calendar: a smaller one has no room for 24 doors
W_MIN, W_MAX = 150.0, 1000.0
H_MIN, H_MAX = 150.0, 1000.0
#: mm, the border between the outline of a plate and its doors
BORDER_MIN, BORDER_MAX = 5.0, 60.0
#: mm, the air between two doors
GAP_MIN, GAP_MAX = 3.0, 30.0
#: mm, the sheet every plate is cut from: a thicker sheet does not bend on a hinge this short
T_MIN, T_MAX = 1.0, 6.0
#: how many spacer plates there are: two or three for a deeper pocket
SPACERS_MIN, SPACERS_MAX = 1, 3
#: the numbers 1 to 24 are shuffled with this seed, so the same calendar comes out twice
SEED = 2024
#: how many doors a calendar has: the days of Advent
DOORS = 24
#: mm, the rounding of the corners of a plate and of a door, and of the point of a roof
CORNER, DOOR_CORNER = 4.0, 2.0
#: mm, the rounding of every corner of the fir tree
TREE_CORNER = 3.0
#: the wall of a house front is this fraction of the height, the roof stands above it
HOUSE_WALL = 0.7
#: mm, the smallest door that is still a door: below this a gift does not fit
DOOR_MIN = 18.0
#: mm, a pocket of the spacer is this much wider than its door, all round
POCKET_FIT = 1.0
#: mm, the two alignment holes that line the plates up while the glue sets
PIN_D = 3.0
#: mm, the material an alignment hole keeps to the outline and to a door
PIN_WALL = 2.0
#: mm, the keyhole hanger of the back plate below the top of the plate
KEYHOLE_BELOW = 15.0
#: mm, the head and the slot of that keyhole, and the width of the plate it needs
HEAD_D, SLOT_D, SLOT_LENGTH, KEYHOLE_WIDTH = 8.0, 4.0, 8.0, 30.0
#: mm, the band of the living hinge of a door, inside the door along its left edge
HINGE_BAND = 4.0
#: mm, the slits of that hinge: `HINGE_SLIT` long with a bridge of `HINGE_GAP` between them,
#: in columns `HINGE_PITCH` apart, so the door bends around a vertical axis
HINGE_SLIT, HINGE_GAP, HINGE_PITCH, HINGE_MARGIN = 12.0, 4.0, 1.0, 1.0
#: mm, the gap between two plates laid out side by side
GAP = 5.0
#: the chord error of a sampled arc, mm
CHORD_ERROR = 0.05
#: how many steps the search of the door size takes
SEARCH_STEPS = 16
#: how much of the inner area the rows of doors fill, from the whole of it down: the roof of
#: a house and the top of a tree are too narrow for a row of doors, so a calendar that leaves
#: them free makes larger doors
FILLS = (1.0, 0.85, 0.7, 0.55)

#: the shapes of the front of a calendar and the names of the plates of one
SHAPES = ("rect", "house", "tree")
PLATE_NAMES = {"front": "Front plate", "spacer": "Spacer", "back": "Back plate"}
#: the shape of a front, as it is said in a message
SHAPE_NAMES = {"rect": "Rectangle", "house": "House", "tree": "Fir tree"}


def _say(shape) -> str:
    """The name of a shape of the front, translated."""
    return tr(SHAPE_NAMES.get(str(shape).lower(), SHAPE_NAMES["rect"]))


def font_letters(family=None, bold=False):
    """A `letters` callable that draws with a font of Qt: the outlines of `text` at `height`
    millimetres, empty without a Qt app or without fonts."""

    def letters(text, height):
        from PySide6.QtGui import QGuiApplication
        if QGuiApplication.instance() is None:
            return []
        from . import fonts
        if not fonts.has_fonts():
            return []
        try:
            return fonts.text_loops(text, family=family, height=float(height), bold=bool(bold))
        except Exception:
            return []

    return letters


#: the letters of the font `advent` uses when the caller has none
_font_letters = font_letters()


def _area(loop) -> float:
    """The signed area of a closed loop: positive when it runs counter clockwise."""
    x, y = np.asarray(loop, dtype=float)[:, 0], np.asarray(loop, dtype=float)[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _ccw(loop) -> np.ndarray:
    """The loop the other way round when it runs clockwise, so every outline of a calendar
    runs counter clockwise and its holes come out negative."""
    q = np.ascontiguousarray(np.asarray(loop, dtype=float))
    return np.ascontiguousarray(q[::-1].copy()) if _area(q) < 0.0 else q


def _arc(centre, radius, a0, a1) -> np.ndarray:
    """The points of an arc from `a0` to `a1` radians around `centre`, both ends included,
    sampled so the chord error stays at most `CHORD_ERROR` mm."""
    radius = float(radius)
    sweep = abs(float(a1) - float(a0))
    n = max(2, int(math.ceil(sweep / (2.0 * math.acos(max(-1.0, 1.0 - CHORD_ERROR
                                                           / max(radius, 1e-9)))))))
    t = np.linspace(float(a0), float(a1), n + 1)
    return np.column_stack([float(centre[0]) + radius * np.cos(t),
                            float(centre[1]) + radius * np.sin(t)])


def _rounded_rect(w, h, radius, at=(0.0, 0.0)) -> np.ndarray:
    """A rectangle `w` x `h` with corners of `radius`, its bottom-left at `at`, counter
    clockwise. The radius is clamped to half the shortest side, so a large one gives a
    stadium."""
    w, h, r = float(w), float(h), float(radius)
    r = max(0.0, min(r, 0.5 * min(w, h)))
    x0, y0 = float(at[0]), float(at[1])
    if r <= 1e-9:
        return np.ascontiguousarray([[x0, y0], [x0 + w, y0], [x0 + w, y0 + h], [x0, y0 + h]],
                                    dtype=float)
    # the four corners in the order they are passed on the way round: bottom right, top
    # right, top left and bottom left
    pts = [_arc((x0 + w - r, y0 + r), r, -0.5 * math.pi, 0.0),
           _arc((x0 + w - r, y0 + h - r), r, 0.0, 0.5 * math.pi),
           _arc((x0 + r, y0 + h - r), r, 0.5 * math.pi, math.pi),
           _arc((x0 + r, y0 + r), r, math.pi, 1.5 * math.pi)]
    return _ccw(np.ascontiguousarray(np.vstack(pts), dtype=float))


def _fillet(pts, radius) -> np.ndarray:
    """The closed polygon `pts` with every corner rounded by `radius`, or by the radius of
    that one corner when `radius` is a list of them. A corner shorter than the radius keeps
    as much of the rounding as fits, and two edges in one line stay as they are."""
    pts = [np.asarray(p, dtype=float) for p in pts]
    n = len(pts)
    radii = ([float(r) for r in radius] if isinstance(radius, (list, tuple))
             else [float(radius)] * n)
    out = []
    for i in range(n):
        a, prev, nxt = pts[i], pts[(i - 1) % n], pts[(i + 1) % n]
        u1, u2 = prev - a, nxt - a
        l1, l2 = float(np.hypot(*u1)), float(np.hypot(*u2))
        if l1 <= 1e-9 or l2 <= 1e-9 or abs(u1[0] * u2[1] - u1[1] * u2[0]) <= 1e-9:
            out.append(a)                              # no corner here: keep the point
            continue
        u1, u2 = u1 / l1, u2 / l2
        half = 0.5 * math.acos(max(-1.0, min(1.0, float(np.dot(u1, u2)))))
        if half <= 1e-6:                               # the edges lie in one line
            out.append(a)
            continue
        d = min(radii[i] / math.tan(half), 0.45 * l1, 0.45 * l2)
        r = d * math.tan(half)                        # the rounding that fits in the corner
        centre = a + (u1 + u2) / float(np.linalg.norm(u1 + u2)) * (r / math.sin(half))
        t1, t2 = a + u1 * d, a + u2 * d
        out.append(t1)
        a0 = math.atan2(float(t1[1]) - float(centre[1]), float(t1[0]) - float(centre[0]))
        a1 = math.atan2(float(t2[1]) - float(centre[1]), float(t2[0]) - float(centre[0]))
        # the short way round: atan2 jumps at pi, and the long way drew a loop - a little
        # hook - at the corners where the tiers of the tree meet
        a1 = a0 + math.remainder(a1 - a0, 2.0 * math.pi)
        out.extend(_arc(centre, r, a0, a1)[1:-1])
        out.append(t2)
    return _ccw(np.ascontiguousarray(np.asarray(out, dtype=float), dtype=float))


def _house(w, h) -> np.ndarray:
    """The outline of a house front: a rectangle `w` x 0.7 h with a pitched roof up to `h`,
    its two slopes meeting in a point that is rounded by `CORNER`, the bottom-left at the
    origin."""
    w, h = float(w), float(h)
    eave = HOUSE_WALL * h
    return _fillet([[0.0, 0.0], [w, 0.0], [w, eave], [0.5 * w, h], [0.0, eave]],
                   [0.0, 0.0, 0.0, CORNER, 0.0])


def _tree(w, h) -> np.ndarray:
    """The outline of a fir tree: three trapezoids that grow narrower to the top and a trunk
    at the bottom, every corner rounded by `TREE_CORNER`, the bottom-left at the origin.

    The tiers stand one above the other with a step of the outline between them, so the
    silhouette is a staircase: the bottom tier reaches to both sides of the plate and the
    trunk sticks out below it.
    """
    w, h = float(w), float(h)
    cx = 0.5 * w
    trunk_w, trunk_h = 0.16 * w, 0.10 * h
    tiers = ((0.10 * h, 0.42 * h, 0.50 * w, 0.30 * w),     # (y0, y1, half width at y0, y1)
             (0.42 * h, 0.72 * h, 0.36 * w, 0.20 * w),
             (0.72 * h, h, 0.26 * w, 0.04 * w))
    pts = [[cx - 0.5 * trunk_w, 0.0], [cx - 0.5 * trunk_w, trunk_h]]
    for y0, y1, hw0, hw1 in tiers:                    # up the left side of the tiers
        pts += [[cx - hw0, y0], [cx - hw1, y1]]
    for y0, y1, hw0, hw1 in reversed(tiers):          # down the right side again
        pts += [[cx + hw1, y1], [cx + hw0, y0]]
    pts += [[cx + 0.5 * trunk_w, trunk_h], [cx + 0.5 * trunk_w, 0.0]]
    return _fillet(pts, TREE_CORNER)


def outline(shape, w, h) -> np.ndarray:
    """The outline of a calendar, the same for every plate: "rect" a rectangle `w` x `h` with
    corners of 4 mm, "house" a house front with a pitched roof and "tree" a stepped fir, all
    with the bottom-left at the origin and Y up."""
    shape = str(shape or "rect").lower()
    w, h = float(w), float(h)
    if shape == "rect":
        return _rounded_rect(w, h, CORNER)
    if shape == "house":
        return _house(w, h)
    if shape == "tree":
        return _tree(w, h)
    raise ValueError(tr("The front of an advent calendar is a rectangle, a house or a tree."))


def _region(loop) -> mf.CrossSection:
    """The region a closed loop bounds."""
    return mf.CrossSection([np.ascontiguousarray(np.asarray(loop, dtype=float))])


def _inner(loop, border) -> mf.CrossSection | None:
    """The area the doors stand in: the outline shrunk by `border` millimetres, its largest
    piece - for a tree that is the fir without its trunk, which is far too narrow for a
    door. None when the border leaves nothing."""
    try:
        shrunk = _region(loop).offset(-float(border), mf.JoinType.Round, 2.0)
    except Exception:                            # manifold3d refuses an offset this deep
        return None
    parts = [np.ascontiguousarray(np.asarray(q, dtype=float)) for q in shrunk.to_polygons()
             if len(q) >= 3]
    outer = [q for q in parts if _area(q) > 0.0] or parts
    if not outer:
        return None
    return _region(max(outer, key=_area))


def _fits(region, loop) -> bool:
    """True when the closed loop `loop` lies wholly inside the region `region`."""
    if region is None or region.is_empty():
        return False
    try:
        return float((_region(loop) - region).area()) <= 1e-6
    except Exception:
        return False


def _span(loop, y) -> tuple | None:
    """(left, right) of the outline `loop` at the height `y`, or None when the outline is not
    there at that height: the crossings of the horizontal line `y` with its edges."""
    pts = np.asarray(loop, dtype=float)
    a, b = pts, np.roll(pts, -1, axis=0)
    y0, y1 = a[:, 1], b[:, 1]
    hit = ((y0 <= y) & (y < y1)) | ((y1 <= y) & (y < y0))
    if not bool(hit.any()):
        return None
    t = (y - y0[hit]) / (y1[hit] - y0[hit])
    xs = a[hit, 0] + t * (b[hit, 0] - a[hit, 0])
    return (float(xs.min()), float(xs.max()))


def _box(region) -> tuple:
    """(low, high) of the bounding box of a region: the corners of the box it fills."""
    x0, y0, x1, y1 = region.bounds()
    return (np.array([float(x0), float(y0)]), np.array([float(x1), float(y1)]))


def _frame(region) -> tuple:
    """The frame the rows of doors stand in: the region from the height where it is already
    half as wide as at its widest place up to its top. The trunk of a tree is far too narrow
    for a door, so the rows of a tree start where the fir is wide enough to hold them."""
    loop = max((np.ascontiguousarray(np.asarray(q, dtype=float))
                for q in region.to_polygons() if len(q) >= 3), key=_area)
    low, high = _box(region)
    spans = []
    y = float(low[1])
    while y <= float(high[1]):
        span = _span(loop, y)
        if span:
            spans.append((y, span))
        y += 2.0
    if not spans:
        return (low, high)
    wide = max(span[1] - span[0] for _y, span in spans)
    y_lo = next((y for y, span in spans if span[1] - span[0] >= 0.5 * wide), float(low[1]))
    return (np.array([float(low[0]), y_lo]), high)


def _circle(d, at) -> np.ndarray:
    """A circle of diameter `d` around `at`, counter clockwise."""
    radius = 0.5 * float(d)
    n = max(12, math.ceil(math.pi / math.acos(max(-1.0, 1.0 - CHORD_ERROR
                                              / max(radius, 1e-9)))))
    t = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    return np.ascontiguousarray(
        np.asarray(at, dtype=float) + np.column_stack([radius * np.cos(t), radius * np.sin(t)]),
        dtype=float)


def _centred(text, letters, height) -> list[np.ndarray]:
    """The loops of `text` at `height` millimetres, centred on the origin; empty when the
    text draws nothing."""
    loops = [np.asarray(q, dtype=float) for q in (letters(text, height) or ())
             if len(np.asarray(q)) >= 3]
    if not loops:
        return []
    pts = np.vstack(loops)
    c = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
    return [np.ascontiguousarray(q - c, dtype=float) for q in loops]


def number(text, letters, dw, dh) -> list[np.ndarray]:
    """The number of one door as loops, centred on the origin: a text height of 0.45 of the
    height of the door, made narrower when the two digits of "24" are wider than 0.8 of the
    width of the door."""
    text = str(text)
    height = 0.45 * float(dh)
    loops = _centred(text, letters, height)
    if not loops:
        return []
    pts = np.vstack(loops)
    wide = float(pts[:, 0].max() - pts[:, 0].min())
    room = 0.8 * float(dw)
    if wide > room > 0.0:
        loops = _centred(text, letters, height * room / wide)
    return loops


def _rows_for(shape) -> tuple:
    """The candidate layouts of the 24 doors, the rows from the top down: a grid of three,
    four, six or eight columns for a rectangle and a house, and rows of a growing number of
    doors for a tree, so the doors follow the shape of the fir. Every one adds up to 24."""
    if str(shape or "rect").lower() == "tree":
        return ((2, 3, 4, 5, 5, 5), (3, 4, 4, 4, 4, 5), (4,) * 6, (6,) * 4)
    return ((4,) * 6, (6,) * 4, (3,) * 8, (8,) * 3)


def _row_yc(frame, k, dh, gap) -> float:
    """The height the middle of row `k` of a layout stands at: the rows fill the frame from
    its bottom to its top, with `gap` of air between them."""
    return float(frame[1][1]) - 0.5 * float(dh) - k * (float(dh) + float(gap))


def _row_boxes(frame, rows, k, dw, dh, gap) -> list:
    """The bottom-left corners of the doors of row `k` of a layout, centred on the width of
    the frame: (x, y) of every door, left to right."""
    low, high = frame
    n = int(rows[k])
    yc = _row_yc(frame, k, dh, gap)
    span = n * float(dw) + (n - 1) * float(gap)
    x = float(low[0]) + 0.5 * (float(high[0]) - float(low[0]) - span)
    out = []
    for _ in range(n):
        out.append((x, yc - 0.5 * float(dh)))
        x += float(dw) + float(gap)
    return out


def _rows_fit(region, frame, rows, dw, dh, gap) -> bool:
    """True when a layout of `rows` doors of `dw` x `dh` fits: every door wholly inside the
    region. The fit is tested with the plain rectangle of a door, so its rounded corners are
    inside with room to spare."""
    for k in range(len(rows)):
        for x, y in _row_boxes(frame, rows, k, dw, dh, gap):
            if not _fits(region, _rounded_rect(dw, dh, 0.0, (x, y))):
                return False
    return True


def _doors(inner, shape, w, h, gap) -> list:
    """Where the 24 doors of a calendar stand: [(x, y, w, h)] in reading order, the top row
    first and the doors left to right in it, the largest doors the shape leaves room for.

    Every candidate layout is tried, and so is every fraction of the inner area the rows fill
    - the roof of a house and the top of a tree are far too narrow for a row of doors, so the
    rows stop below it - and the layout with the largest doors wins. All the doors are the
    same size: the rows stand on the bottom of the inner area with `gap` between them, and a
    door is only as wide as the narrowest row of the layout lets it be. Raises a ValueError
    when 24 doors of `DOOR_MIN` square millimetres do not fit.
    """
    frame = _frame(inner)
    low = frame[0]
    width = float(frame[1][0] - low[0])
    best, best_area = [], 0.0
    for rows in _rows_for(shape):
        n_rows = len(rows)
        if sum(rows) != DOORS:
            continue
        for fill in FILLS:
            avail = fill * float(frame[1][1] - low[1])
            if avail <= (n_rows - 1) * float(gap):
                continue
            dh = (avail - (n_rows - 1) * float(gap)) / n_rows
            if dh < DOOR_MIN:                          # a door of its own minimum height
                continue
            where = (low, (float(frame[1][0]), float(low[1]) + avail))
            lo, hi = 0.0, max(1.0, width)
            for _ in range(SEARCH_STEPS):             # the largest width every door allows
                mid = 0.5 * (lo + hi)
                if _rows_fit(inner, where, rows, mid, dh, float(gap)):
                    lo = mid
                else:
                    hi = mid
            if lo < DOOR_MIN or lo * dh <= best_area \
                    or not _rows_fit(inner, where, rows, lo, dh, float(gap)):
                continue
            best = [(x, y, lo, dh) for k in range(n_rows)
                    for x, y in _row_boxes(where, rows, k, lo, dh, float(gap))]
            best_area = lo * dh
    if not best:
        raise ValueError(tr("Twenty-four doors of {d} x {d} mm do not fit in a {shape} of "
                            "{w} x {h} mm: make the calendar larger, or the border and the gap "
                            "smaller.").format(d=f"{DOOR_MIN:g}", shape=_say(shape),
                                               w=f"{float(w):g}", h=f"{float(h):g}"))
    return best


def _door_path(dw, dh, at) -> np.ndarray:
    """The three cut sides of one door as one open path: its bottom, right and top, from the
    bottom-left to the top-left of the door. The left edge stays as the hinge, so the path
    never runs along it and the door opens to the right."""
    x0, y0 = float(at[0]), float(at[1])
    x1, y1 = x0 + float(dw), y0 + float(dh)
    r = max(0.0, min(DOOR_CORNER, 0.5 * min(float(dw), float(dh))))
    pts = [np.array([[x0 + r, y0]], dtype=float),
           _arc((x1 - r, y0 + r), r, -0.5 * math.pi, 0.0),
           _arc((x1 - r, y1 - r), r, 0.0, 0.5 * math.pi),
           np.array([[x0 + r, y1]], dtype=float)]
    return np.ascontiguousarray(np.vstack(pts), dtype=float)


def _hinge(dh, at) -> list[np.ndarray]:
    """The slits of the living hinge of one door: a field of short vertical slits in a band of
    `HINGE_BAND` millimetres inside the door along its left edge, so the thin door bends
    around a vertical axis and opens to the right."""
    x0, y0 = float(at[0]), float(at[1])
    try:
        slits = living_hinge(x0, y0 + HINGE_MARGIN, x0 + HINGE_BAND, y0 + float(dh)
                             - HINGE_MARGIN, slit=HINGE_SLIT, gap=HINGE_GAP,
                             pitch=HINGE_PITCH, margin=HINGE_MARGIN)
    except ValueError:                                # a door too small for a hinge
        return []
    return [np.ascontiguousarray(np.asarray(s, dtype=float)) for s in slits]


def _shuffle(seed, shuffle=True) -> list[int]:
    """The numbers 1 to 24 in the order they are cut: shuffled with `random.Random(seed)`, so
    the same seed gives the same order, or in reading order without a shuffle."""
    out = list(range(1, DOORS + 1))
    if shuffle:
        random.Random(int(seed)).shuffle(out)
    return out


def _pocket(dw, dh, at) -> np.ndarray:
    """The pocket of the spacer behind one door: the rectangle of the door grown by
    `POCKET_FIT`, its bottom-left at `at`."""
    fit = float(POCKET_FIT)
    return _rounded_rect(float(dw) + 2.0 * fit, float(dh) + 2.0 * fit, DOOR_CORNER + fit, at)


def _keyhole(at, y_top) -> np.ndarray:
    """The keyhole hanger of the back plate as one closed loop around `at`: a circle of
    `HEAD_D` with a slot of `SLOT_D` going up to `y_top`, so the head of a screw goes through
    the circle and the plate slides down over the slot."""
    rh, hw = 0.5 * HEAD_D, 0.5 * SLOT_D
    yc = float(y_top) - float(SLOT_LENGTH)
    y_join = yc + math.sqrt(rh * rh - hw * hw)
    a = math.asin(hw / rh)
    t = np.linspace(0.5 * math.pi + a, 2.5 * math.pi - a, 180)
    pts = [np.array([[-hw, float(y_top)], [-hw, y_join]], dtype=float),
           np.column_stack([rh * np.cos(t), yc + rh * np.sin(t)]),
           np.array([[hw, y_join], [hw, float(y_top)]], dtype=float)]
    return np.ascontiguousarray(
        np.ascontiguousarray(np.vstack(pts), dtype=float) + np.asarray(at, dtype=float),
        dtype=float)


def _keyhole_y(loop) -> float | None:
    """The height the top of the keyhole hanger stands at: 15 mm below the highest point of
    the plate, and lower still when the roof of a house or the top of a tree is too narrow
    there - the plate must be `KEYHOLE_WIDTH` wide for the hanger to stand in. None when the
    plate is nowhere that wide."""
    top = float(np.asarray(loop, dtype=float)[:, 1].max())
    y = top - KEYHOLE_BELOW
    while y > 0.0:
        span = _span(loop, y)
        if span is not None and span[1] - span[0] >= KEYHOLE_WIDTH:
            return y
        y -= 1.0
    return None


def _point_segment(p, a, b) -> float:
    """The distance from the point `p` to the segment from `a` to `b`."""
    ab = b - a
    ll = float(np.dot(ab, ab))
    t = 0.0 if ll <= 1e-12 else max(0.0, min(1.0, float(np.dot(p - a, ab)) / ll))
    return float(np.hypot(*(p - (a + t * ab))))


def _hits(centre, loop) -> bool:
    """True when a circle of `PIN_D` around `centre` comes within `PIN_WALL` of the closed
    loop `loop`."""
    r = 0.5 * float(PIN_D) + float(PIN_WALL)
    pts = np.asarray(loop, dtype=float)
    if bool((np.hypot(pts[:, 0] - centre[0], pts[:, 1] - centre[1]) < r).any()):
        return True
    return any(_point_segment(centre, pts[i], pts[(i + 1) % len(pts)]) < r
               for i in range(len(pts)))


def _pins(loop, boxes) -> list:
    """The centres of the two alignment holes of a calendar: as low and as far apart as the
    plate allows, in the border below the doors and near the left and the right edge.

    The holes go through the front, the spacers and the back at the same place, so a toothpick
    or a dowel through them lines the plates up while the glue sets. A tree has no bottom
    corners to put them in, so they stand where the fir is already wide enough for them; the
    list is empty when the plate has no room for two."""
    pts = np.asarray(loop, dtype=float)
    region = _region(loop)
    rect = [_rounded_rect(dw, dh, DOOR_CORNER, (x, y)) for x, y, dw, dh in boxes]
    reach = 0.45 * float(pts[:, 0].max())
    top = float(pts[:, 1].max())
    d = float(PIN_D)
    y = 0.0
    while y <= top:
        span = _span(loop, y + 1e-6)
        if span is not None and span[1] - span[0] >= 2.0 * reach:
            left = np.array([span[0] + 0.5 * d + PIN_WALL, y])
            right = np.array([span[1] - 0.5 * d - PIN_WALL, y])
            if all(_fits(region, _circle(d, c)) for c in (left, right)) \
                    and not any(_hits(c, q) for c in (left, right) for q in rect):
                return [left, right]
        y += 1.0
    return []


def _numbers(doors, letters) -> list[np.ndarray]:
    """The numbers of the doors as loops in their place: every number engraved in the middle
    of its door."""
    out = []
    for n, (x, y, dw, dh) in doors:
        # the number stands in the door beside the hinge strip along its left edge, with a
        # millimetre of air to it: over the slits it would be cut through
        clear = HINGE_BAND + 1.0
        room = float(dw) - clear
        at = np.array([float(x) + clear + 0.5 * room, float(y) + 0.5 * float(dh)])
        out += [np.ascontiguousarray(np.asarray(q, dtype=float) + at, dtype=float)
                for q in number(str(n), letters, room, dh)]
    return out


def _hinges(boxes) -> list[np.ndarray]:
    """The slits of the living hinge of every door, in their place on the front plate."""
    return [slit for x, y, dw, dh in boxes for slit in _hinge(dh, (x, y))]


def advent(shape="house", w=300.0, h=400.0, border=12.0, gap=6.0, t=3.0, spacers=1,
           seed=SEED, shuffle=True, letters=None) -> dict:
    """An advent calendar as data: the plates of the stack, where the 24 doors stand and the
    size of a plate, in millimetres with the bottom-left of every plate at the origin and Y
    up.

    `shape` is "rect", "house" or "tree", `w` and `h` the size of the plate (150 to 1000 mm),
    `border` the border between the outline and the doors (5 to 60 mm), `gap` the air between
    two doors (3 to 30 mm), `t` the thickness of the sheet every plate is cut from (1 to 6 mm,
    a thicker sheet does not bend on a hinge this short), `spacers` how many spacer plates
    there are (1 to 3, for a deeper pocket), `seed` the seed of the shuffle of the numbers,
    `shuffle` whether to shuffle them at all and `letters` the callable that draws a number
    (the font by default).

    The plates come back as `{"name", "cut", "open", "slits", "engrave"}`: the front plate
    with its outline, the three cut sides of every door as open paths, the slits of their
    hinges and the numbers engraved in them; the spacers, one or more, with a pocket behind
    every door; and the back plate with its keyhole hanger. All three carry the same two
    alignment holes. `doors` gives the number of every door and the box it stands in, `size`
    the size of a plate and `stack` the plates in the order they are glued, every one at its
    height in the stack.

    Raises a clear ValueError when the shape is unknown, when a size is outside its range or
    when 24 doors of 18 x 18 mm do not fit.
    """
    shape = str(shape or "rect").lower()
    if shape not in SHAPES:
        raise ValueError(tr("The front of an advent calendar is a rectangle, a house or a tree."))
    w, h, border, gap, t = float(w), float(h), float(border), float(gap), float(t)
    if not (W_MIN <= w <= W_MAX and H_MIN <= h <= H_MAX):
        raise ValueError(tr("An advent calendar is between {lo} and {hi} mm.").format(
            lo=f"{W_MIN:g} x {H_MIN:g}", hi=f"{W_MAX:g} x {H_MAX:g}"))
    if not BORDER_MIN <= border <= BORDER_MAX:
        raise ValueError(tr("The border of an advent calendar is between {lo} and {hi} mm.")
                         .format(lo=f"{BORDER_MIN:g}", hi=f"{BORDER_MAX:g}"))
    if not GAP_MIN <= gap <= GAP_MAX:
        raise ValueError(tr("The gap between the doors is between {lo} and {hi} mm.")
                         .format(lo=f"{GAP_MIN:g}", hi=f"{GAP_MAX:g}"))
    if not T_MIN <= t <= T_MAX:
        raise ValueError(tr("The sheet of an advent calendar is between {lo} and {hi} mm thick: "
                            "a thicker sheet does not bend on a hinge this short.")
                         .format(lo=f"{T_MIN:g}", hi=f"{T_MAX:g}"))
    spacers = int(spacers)
    if not SPACERS_MIN <= spacers <= SPACERS_MAX:
        raise ValueError(tr("An advent calendar has between {lo} and {hi} spacer plates.")
                         .format(lo=SPACERS_MIN, hi=SPACERS_MAX))
    say = letters or _font_letters
    loop = outline(shape, w, h)
    inner = _inner(loop, border)
    if inner is None:
        raise ValueError(tr("A border of {border} mm leaves no room for doors in a {shape} of "
                            "{w} x {h} mm.").format(border=f"{border:g}", shape=_say(shape),
                                                    w=f"{w:g}", h=f"{h:g}"))
    boxes = _doors(inner, shape, w, h, gap)
    doors = list(zip(_shuffle(seed, shuffle), boxes))
    holes = [_circle(PIN_D, at) for at in _pins(loop, boxes)]
    plates = [{"name": tr(PLATE_NAMES["front"]), "cut": [loop] + holes,
               "open": [_door_path(dw, dh, (x, y)) for x, y, dw, dh in boxes],
               "slits": _hinges(boxes), "engrave": _numbers(doors, say)}]
    pocket = [_pocket(dw, dh, (x, y)) for x, y, dw, dh in boxes]
    for _ in range(spacers):
        plates.append({"name": tr(PLATE_NAMES["spacer"]), "cut": [loop] + pocket + holes,
                       "open": [], "slits": [], "engrave": []})
    back = [loop] + holes
    y_top = _keyhole_y(loop)
    if y_top is not None:
        back.append(_keyhole((0.5 * w, 0.0), y_top))
    plates.append({"name": tr(PLATE_NAMES["back"]), "cut": back, "open": [], "slits": [],
                   "engrave": []})
    stack = [{"name": plate["name"], "z": k * t, "thickness": t, "loops": list(plate["cut"])}
             for k, plate in enumerate(plates)]
    return {"plates": plates, "doors": doors, "size": (w, h), "stack": stack}


def layout(made, gap=GAP) -> list[dict]:
    """The plates of a calendar side by side, for the worksheet.

    Every plate is moved so its own box - its cut loops, the open paths of its doors, the
    slits of their hinges and the numbers together - starts at the next place in the row: the
    bottoms on one line, `gap` millimetres between two plates. The plates come back as
    `advent` gives them with their loops moved, so the window can put them on the layers as
    they are."""
    gap = max(0.0, float(gap))
    out, x = [], 0.0
    for plate in made["plates"]:
        loops = (list(plate["cut"]) + list(plate["open"]) + list(plate["slits"])
                 + list(plate["engrave"]))
        pts = (np.vstack([np.asarray(q, dtype=float) for q in loops]) if loops
               else np.zeros((1, 2)))
        move = np.array([x - float(pts[:, 0].min()), -float(pts[:, 1].min())])
        out.append({"name": plate["name"], **{kind: [np.ascontiguousarray(
            np.asarray(q, dtype=float) + move, dtype=float) for q in plate[kind]]
            for kind in ("cut", "open", "slits", "engrave")}})
        x = float((pts + move)[:, 0].max()) + gap
    return out