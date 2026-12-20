"""Perpetual calendars: a worksheet command that draws one for the laser.

A perpetual calendar is a plate with three windows and three discs behind it: the day of
the week, the date and the month, every disc carrying its names or its numbers engraved
round its rim and turning on a pin. The discs stick out of the plate by their grip, so
any date can be set by turning them with a finger, and the spacer behind the discs holds
them in place. The command draws the six parts of it - the front plate, the three discs,
the spacer and the back plate with its keyhole hanger - as cut and engrave loops, in
millimetres with the bottom-left of the plate at the origin and Y up.

A calendar is data: `calendar()` gives the parts and where the discs stand, `layout()`
lays them side by side, and the window puts the cut loops on the cut layer and the
labels on the engrave layer in one undo step. No Qt in this module - the letters come
from a `letters(text, height)` callable that defaults to `fonts.text_loops`, so a
calendar can be made, measured and tested on its own, as `clock_face` does for a face.
"""
from __future__ import annotations

import math

import manifold3d as mf
import numpy as np

from .i18n import tr
from .name_list import outline as _tag_outline

#: mm, the smallest and the largest plate: below 80 x 100 the labels no longer fit
W_MIN, H_MIN = 80.0, 100.0
W_MAX, H_MAX = 400.0, 500.0
#: mm, the sheet every part of a calendar is cut from
T_MIN, T_MAX = 1.0, 10.0
#: mm, the diameter of the pin the discs turn on
PIN_MIN, PIN_MAX = 2.0, 8.0
#: mm, how far a disc sticks out of the plate, so a finger can turn it
GRIP_MIN, GRIP_MAX = 2.0, 30.0
#: mm, the radius of the corners of the plate, and of a window
CORNER, WINDOW_CORNER = 4.0, 2.0
#: mm, the air a label keeps to the rim of its disc, to the pin hole and around the
#: window that shows it
MARGIN, WINDOW_MARGIN = 2.0, 2.0
#: mm, the smallest text height that is still worth engraving
TEXT_MIN = 3.0
#: the largest text height, as a fraction of the radius of a disc
TEXT_MAX = 0.25
#: mm, the hole of a disc is this much wider than the pin, so the disc turns on it
HOLE_FIT = 0.2
#: mm, a pocket of the spacer is this much wider than the disc, all round
POCKET_FIT = 1.0
#: mm, the discs keep clear of each other, and the plate between a disc and its edge
CLEAR, EDGE = 1.0, 4.0
#: mm, how deep a grip ridge goes into the rim of a disc, and how wide it is
RIDGE_DEPTH, RIDGE_WIDTH = 1.0, 1.0
#: mm, the keyhole hanger of the back plate below the top edge
KEYHOLE_BELOW = 15.0
#: mm, the gap between two parts laid out side by side
GAP = 5.0
#: mm, the head and the slot of the keyhole hanger of the back plate
HEAD_D, SLOT_D, SLOT_LENGTH = 8.0, 4.0, 8.0

DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
DAYS_SHORT = ("MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN")
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December")
MONTHS_SHORT = ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT",
                "NOV", "DEC")
DATES = tuple(str(d) for d in range(1, 32))

#: the names of the three discs, and of the parts they sit in
DISC_NAMES = {"day": "Day disc", "date": "Date disc", "month": "Month disc"}
PART_NAMES = {"front": "Front plate", "spacer": "Spacer", "back": "Back plate"}
DAY, DATE, MONTH = "day", "date", "month"


def font_letters(family=None, bold=False):
    """A `letters` callable that draws with a font of Qt: the outlines of `text` at
    `height` millimetres, empty without a Qt app or without fonts."""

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


#: the letters of the font `calendar` uses when the caller has none
_font_letters = font_letters()


def day_labels(short=True) -> list[str]:
    """The seven days of the week, short ("MON") or long ("Monday"), in this language."""
    return [tr(text) for text in (DAYS_SHORT if short else DAYS)]


def month_labels(short=True) -> list[str]:
    """The twelve months of the year, short ("JAN") or long ("January")."""
    return [tr(text) for text in (MONTHS_SHORT if short else MONTHS)]


def date_labels() -> list[str]:
    """The 31 days of the month, as the numbers 1 to 31."""
    return [tr(text) for text in DATES]


def disc_labels(kind, short=True) -> list[str]:
    """The labels engraved round one disc: the days, the dates or the months."""
    kind = str(kind or DAY)
    if kind == DAY:
        return day_labels(short)
    if kind == MONTH:
        return month_labels(short)
    return date_labels()


#: the least air between two labels next to each other on a disc, as a part of the
#: text height
LABEL_GAP = 0.2


def _rot(theta) -> np.ndarray:
    """The matrix that turns a point `theta` radians counter-clockwise."""
    c, s = math.cos(float(theta)), math.sin(float(theta))
    return np.array([[c, -s], [s, c]], dtype=float)


def _circle(radius, at=(0.0, 0.0)) -> np.ndarray:
    """A circle of `radius` around `at`, counter-clockwise."""
    radius = float(radius)
    n = max(12, math.ceil(math.pi / math.acos(max(-1.0, 1.0 - 0.05 / max(radius, 1e-9)))))
    t = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    return np.ascontiguousarray(np.column_stack(
        [float(at[0]) + radius * np.cos(t), float(at[1]) + radius * np.sin(t)]), dtype=float)


def _plate(w, h) -> np.ndarray:
    """The outline of the plate: a rectangle `w` x `h` with rounded corners, its
    bottom-left at the origin."""
    loop = _tag_outline("rounded", float(w), float(h), CORNER)
    return np.ascontiguousarray(loop + np.array([0.5 * float(w), 0.5 * float(h)]), dtype=float)


def _window(w, h, at) -> np.ndarray:
    """A window of the front plate: a rounded rectangle `w` x `h` centred on `at`."""
    loop = _tag_outline("rounded", float(w), float(h), WINDOW_CORNER)
    return np.ascontiguousarray(loop + np.asarray(at, dtype=float), dtype=float)


def _keyhole(at, y_top) -> np.ndarray:
    """The keyhole hanger of the back plate as one closed loop around `at`: a circle of
    `HEAD_D` with a slot of `SLOT_D` going up to `y_top`, so the head of a screw goes
    through the circle and the plate slides down over the slot."""
    rh, hw = 0.5 * HEAD_D, 0.5 * SLOT_D
    if float(SLOT_LENGTH) <= math.sqrt(rh * rh - hw * hw):
        raise ValueError(tr("The slot of a keyhole hanger must be longer than its head."))
    yc = float(y_top) - float(SLOT_LENGTH)
    y_join = yc + math.sqrt(rh * rh - hw * hw)
    a = math.asin(hw / rh)
    t = np.linspace(math.pi / 2.0 + a, 2.5 * math.pi - a, 180)
    pts = [np.array([[-hw, float(y_top)], [-hw, y_join]], dtype=float),
           np.column_stack([rh * np.cos(t), yc + rh * np.sin(t)]),
           np.array([[hw, y_join], [hw, float(y_top)]], dtype=float)]
    loop = np.ascontiguousarray(np.vstack(pts), dtype=float)
    return np.ascontiguousarray(loop + np.asarray(at, dtype=float), dtype=float)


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


def _box(loops) -> tuple:
    """The width and the height of the box the loops of one label fill."""
    pts = np.vstack(loops)
    return (float(pts[:, 0].max() - pts[:, 0].min()), float(pts[:, 1].max() - pts[:, 1].min()))


def _room(k, kb, height, r_out, hole_r, tan_step) -> bool:
    """True when a label `k * height` wide and `kb * height` tall fits between the rim and
    the pin hole: its outer corners on or inside the circle of `r_out`, its inner corners
    clear of the pin hole and inside the slice of the disc that is its own."""
    half_w = 0.5 * k * float(height)
    box_h = kb * float(height)
    if half_w >= r_out or box_h <= 0.0:
        return False
    r_corner = math.sqrt(r_out * r_out - half_w * half_w)   # the outer corners on the rim
    r_in = r_corner - box_h                                 # the inner corners
    # the inner corners of two neighbours may not touch: a fifth of the text height of
    # air between them, or "28 29 30 31" reads as one long number
    gap = LABEL_GAP * float(height)
    return r_in >= hole_r + MARGIN and half_w + 0.5 * gap <= r_in * tan_step


def _labels_of(name, radius, texts, letters, hole_r) -> tuple:
    """The labels of one disc, in the frame of the disc itself: the loops of every label
    turned and moved to its place round the rim, the box the widest label fills and the
    radius its centre stands at.

    Every label stands upright when it is at the top - its baseline tangent to the disc,
    its top outward - at an even angle, fully inside the disc with `MARGIN` of air to the
    rim and clear of the pin hole, and inside the slice of the disc that is its own, so
    no two labels touch. The text height is the largest that does that; it raises a
    ValueError when that height falls under `TEXT_MIN`, or when the letters draw nothing.
    """
    n = len(texts)
    if n < 2:
        raise ValueError(tr("A disc of a perpetual calendar has more than one label."))
    r_out = float(radius) - MARGIN
    probe = 10.0
    wide = tall = 0.0
    for text in texts:
        loops = _centred(text, letters, probe)
        if not loops:
            raise ValueError(tr("The labels of the {name} draw no letters: there is no font "
                                "to draw them with.").format(name=name))
        w, hb = _box(loops)
        if w > wide:
            wide, tall = w, hb
    k, kb = wide / probe, tall / probe
    tan_step = math.tan(math.pi / n)
    low, high = 0.0, TEXT_MAX * float(radius)
    if _room(k, kb, high, r_out, hole_r, tan_step):
        height = high
    else:
        for _ in range(40):                    # the largest height that still fits
            mid = 0.5 * (low + high)
            if _room(k, kb, mid, r_out, hole_r, tan_step):
                low = mid
            else:
                high = mid
        height = low
    if height < TEXT_MIN:
        raise ValueError(tr("The labels of the {name} do not fit on a disc of {r:g} mm: make "
                            "the plate larger or the names shorter.").format(name=name,
                                                                             r=float(radius)))
    box_w, box_h = k * height, kb * height
    half_w = 0.5 * box_w
    r_corner = math.sqrt(max(0.0, r_out * r_out - half_w * half_w))
    r_mid = r_corner - 0.5 * box_h
    step = 2.0 * math.pi / n
    placed = []
    for i, text in enumerate(texts):
        loops = _centred(text, letters, height)
        if not loops:
            raise ValueError(tr("The labels of the {name} draw no letters: there is no font "
                                "to draw them with.").format(name=name))
        theta = math.pi / 2.0 - i * step              # the first label at 12 o'clock
        turn = _rot(-i * step)                        # upright at the top, top outward
        c = r_mid * np.array([math.cos(theta), math.sin(theta)])
        placed.append([np.ascontiguousarray(np.asarray(q, dtype=float) @ turn.T + c,
                                            dtype=float) for q in loops])
    return placed, (box_w, box_h), r_mid


def _notch(radius, theta, at) -> np.ndarray:
    """The V of a grip ridge in the rim of a disc at `theta` degrees, around `at`: 1 mm
    deep, open at the edge, so a finger can grip the rim and turn the disc."""
    rad = math.radians(float(theta))
    u = np.array([math.cos(rad), math.sin(rad)])
    v = np.array([-math.sin(rad), math.cos(rad)])
    at = np.asarray(at, dtype=float)
    apex = (float(radius) - RIDGE_DEPTH) * u
    base = (float(radius) + RIDGE_WIDTH) * u
    return np.ascontiguousarray(
        at + np.array([apex, base + RIDGE_WIDTH * v, base - RIDGE_WIDTH * v]), dtype=float)


def _disc_centres(w, h, grip) -> dict:
    """Where the three discs stand on a plate of `w` x `h`: the date disc large in the
    lower half, the day and the month disc smaller in the upper half, left and right, and
    every disc far enough out of the plate to be turned by its grip."""
    r_date = min(0.35 * float(w), 0.30 * float(h))
    r_small = min(0.22 * float(w), 0.18 * float(h))
    return {DAY: (np.array([r_small - float(grip), float(h) - EDGE - r_small]), r_small),
            DATE: (np.array([0.5 * float(w), r_date - float(grip)]), r_date),
            MONTH: (np.array([float(w) - r_small + float(grip), float(h) - EDGE - r_small]),
                    r_small)}


def calendar(w=120.0, h=160.0, t=3.0, pin_d=4.0, grip=8.0, short=True, letters=None,
             ridges=True) -> dict:
    """A perpetual calendar as data: six parts, every one a name, its cut loops and its
    engrave loops, in millimetres with the bottom-left of the plate at the origin and
    Y up - the front plate with its three windows and its three pin holes, the day, the
    date and the month disc with their labels engraved round their rim, the spacer that
    holds the discs and the back plate with its keyhole hanger.

    `w` and `h` are the size of the plate (80 x 100 to 400 x 500 mm), `t` the thickness
    of the sheet every part is cut from (1 to 10 mm, the same for all six parts - the
    drawing does not change with it, so it is only checked here), `pin_d` the diameter of
    the pin the discs turn on (2 to 8 mm) and `grip` how far a disc sticks out of the
    plate (2 to 30 mm, and no more than the plate leaves room for). `short` takes the
    short names ("MON", "JAN") instead of the long ones, `letters` is the callable that
    draws a label (the font by default) and `ridges` cuts a small V in the rim of every
    disc between two labels, to grip it.

    Raises a clear ValueError when the plate is outside its sizes, the sheet or the pin
    outside theirs, the labels of a disc do not fit - their text height would fall under
    `TEXT_MIN` mm, and the message says which disc - the discs overlap at this size, or a
    disc sticks so far out of the plate that its pin hole or its window falls outside it.
    """
    w, h, t, pin_d, grip = float(w), float(h), float(t), float(pin_d), float(grip)
    if not (W_MIN <= w <= W_MAX and H_MIN <= h <= H_MAX):
        raise ValueError(tr("A perpetual calendar is between {lo} and {hi} mm.").format(
            lo=f"{W_MIN:g} x {H_MIN:g}", hi=f"{W_MAX:g} x {H_MAX:g}"))
    if not T_MIN <= t <= T_MAX:
        raise ValueError(tr("The sheet of a perpetual calendar is between {lo} and {hi} mm "
                            "thick.").format(lo=f"{T_MIN:g}", hi=f"{T_MAX:g}"))
    if not PIN_MIN <= pin_d <= PIN_MAX:
        raise ValueError(tr("The pin of a perpetual calendar is between {lo} and {hi} mm.")
                         .format(lo=f"{PIN_MIN:g}", hi=f"{PIN_MAX:g}"))
    if not GRIP_MIN <= grip <= GRIP_MAX:
        raise ValueError(tr("The grip of a perpetual calendar is between {lo} and {hi} mm.")
                         .format(lo=f"{GRIP_MIN:g}", hi=f"{GRIP_MAX:g}"))
    say = letters or _font_letters
    hole_r = 0.5 * (pin_d + HOLE_FIT)
    pin_r = 0.5 * pin_d
    where = _disc_centres(w, h, grip)
    discs, made = [], []
    for kind in (DAY, DATE, MONTH):
        at, radius = where[kind]
        texts = disc_labels(kind, bool(short))
        placed, box, r_mid = _labels_of(tr(DISC_NAMES[kind]), radius, texts, say, hole_r)
        discs.append((kind, (float(at[0]), float(at[1])), float(radius), len(texts)))
        made.append({"kind": kind, "at": at, "radius": float(radius), "texts": texts,
                     "placed": placed, "box": box, "r_mid": r_mid})
    for i, (_, c1, r1, _) in enumerate(discs):
        for _, c2, r2, _ in discs[i + 1:]:
            if math.hypot(c1[0] - c2[0], c1[1] - c2[1]) <= r1 + r2 + CLEAR:
                raise ValueError(tr("The discs of a calendar of {w} x {h} mm overlap each "
                                    "other.").format(w=f"{w:g}", h=f"{h:g}"))
    # a disc that sticks too far out of the plate turns with its pin hole outside it
    reach = min(where[DAY][1], where[DATE][1]) - pin_r - EDGE
    if grip > reach:
        raise ValueError(tr("A grip of {grip} mm is too much for a plate of {w} x {h} mm: the "
                            "pin holes fall outside it.").format(grip=f"{grip:g}",
                                                                 w=f"{w:g}", h=f"{h:g}"))
    plate = _plate(w, h)
    front_cut = [plate]
    parts = []
    for one in made:
        at, radius = one["at"], one["radius"]
        cut = [_circle(radius, at), _circle(hole_r, at)]
        if ridges:
            step = 360.0 / len(one["texts"])
            cut += [_notch(radius, 90.0 - (i + 0.5) * step, at) for i in range(len(one["texts"]))]
        parts.append({"name": tr(DISC_NAMES[one["kind"]]), "cut": cut,
                      "engrave": [np.ascontiguousarray(np.asarray(q, dtype=float) + at,
                                                       dtype=float)
                                  for loops in one["placed"] for q in loops]})
        box, r_mid = one["box"], one["r_mid"]
        window = _window(box[0] + 2.0 * WINDOW_MARGIN, box[1] + 2.0 * WINDOW_MARGIN,
                         (float(at[0]), float(at[1]) + r_mid))
        lo, hi = window.min(axis=0), window.max(axis=0)
        if lo[0] < 0.0 or lo[1] < 0.0 or hi[0] > w or hi[1] > h:
            raise ValueError(tr("The window of the {name} runs out of a plate of {w} x {h} mm: "
                                "make the plate larger or the grip smaller.")
                             .format(name=tr(DISC_NAMES[one["kind"]]), w=f"{w:g}",
                                     h=f"{h:g}"))
        front_cut.append(window)
        front_cut.append(_circle(pin_r, at))
    parts.insert(0, {"name": tr(PART_NAMES["front"]), "cut": front_cut, "engrave": []})
    pockets = [_circle(one["radius"] + POCKET_FIT, one["at"]) for one in made]
    # the pockets run past the edge of the plate where the grips stick out: cut the plate
    # less the pockets, so the laser follows the edge of what is left instead of cutting
    # circles through the air beside the plate
    rest = (mf.CrossSection([np.ascontiguousarray(plate)])
            - mf.CrossSection([np.ascontiguousarray(q) for q in pockets], mf.FillRule.NonZero))
    spacer = [np.ascontiguousarray(np.asarray(q, dtype=float)) for q in rest.to_polygons()
              if len(q) >= 3]
    parts.append({"name": tr(PART_NAMES["spacer"]), "cut": spacer, "engrave": []})
    back_cut = [plate] + [_circle(pin_r, one["at"]) for one in made]
    back_cut.append(_keyhole((0.5 * float(w), 0.0), float(h) - KEYHOLE_BELOW))
    parts.append({"name": tr(PART_NAMES["back"]), "cut": back_cut, "engrave": []})
    return {"parts": parts, "discs": discs, "size": (w, h)}


def layout(made, gap=GAP) -> list[dict]:
    """The parts of a calendar side by side, for the worksheet.

    Every part is moved so its own box - its cut and its engrave loops together, so the
    grip that sticks out of the plate counts - starts at the next place in the row: the
    bottoms on one line, `gap` millimetres between two parts. The parts come back as
    `calendar` gives them, with their moved loops, so the window can put them on the
    layers as they are.
    """
    gap = max(0.0, float(gap))
    out, x = [], 0.0
    for part in made["parts"]:
        loops = list(part["cut"]) + list(part["engrave"])
        pts = (np.vstack([np.asarray(q, dtype=float) for q in loops]) if loops
               else np.zeros((1, 2)))
        move = np.array([x - float(pts[:, 0].min()), -float(pts[:, 1].min())])
        out.append({"name": part["name"],
                    "cut": [np.ascontiguousarray(np.asarray(q, dtype=float) + move, dtype=float)
                            for q in part["cut"]],
                    "engrave": [np.ascontiguousarray(np.asarray(q, dtype=float) + move,
                                                     dtype=float) for q in part["engrave"]]})
        moved = pts + move
        x = float(moved[:, 0].max()) + gap
    return out