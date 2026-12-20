"""Bookends: a pair of flat-panel bookends for the laser or the mill, cut from one sheet.

A bookend is three flat parts of the sheet you are working in, two bookends of them:

* the **upright**, the panel that stands up and that the books lean against - a plain
  rectangle with its top corners rounded, a word in a font or the shape you selected, made
  solid so the whole thing is one piece;
* the **foot**, the plate that lies flat under the books;
* the **brace**, a right-triangle gusset that holds the upright square to the foot.

The upright and the foot are joined the way `flatpack` joins a shelf into a side: two tabs
along the bottom edge of the upright go down through two slots in the foot, the slots
`fit` larger than the tabs. The brace stands in the middle of the width at the back of the
upright, on the side away from the books: one tab of it goes through a slot in the upright
and one through a slot in the foot, so the corner is held without glue - though glue helps.

Everything is millimetres, Y is up and every part is drawn with its bottom-left at the
origin, the way the rest of the worksheet works. `pair` makes the two bookends that face
each other with the parts to cut and the panels of one bookend in 3D for a preview, and
`layout` lays every part side by side for the cut layer. No Qt in this file: the letters of
an "art" upright come from `fonts` in the dialog, this module takes the loops.
"""
from __future__ import annotations

import math

import manifold3d as mf
import numpy as np

from .boxgen import HoledPanel, _step_line
from .i18n import tr
from .layered_sign import halo
from .vector2d import VPath, polygon_area

#: mm, the width of an upright may be: outside that it is no bookend
W_MIN, W_MAX = 60.0, 400.0
#: mm, the height of an upright
H_MIN, H_MAX = 60.0, 400.0
#: mm, the thickness of the sheet: from a thin acrylic to a board of 20 mm
T_MIN, T_MAX = 3.0, 20.0
#: mm, the thickness of the sheet a bookend is drawn at until the user says otherwise
T_DEFAULT = 6.0
#: mm, the corner radius of a plain upright
RADIUS = 10.0
#: mm, the clearance between a tab and its slot: 0 for a press fit, 0.5 to take apart
FIT_MIN, FIT_MAX = 0.0, 0.5
FIT_DEFAULT = 0.1
#: mm, the artwork of an "art" upright is grown by this much, so thin strokes join up
GROW = 3.0
#: mm, the bar along the bottom of an "art" upright that holds every letter
BAR_H = 25.0
#: mm, the wood a slot of the brace keeps under the top of the bar of an artwork
BAR_EDGE = 2.0
#: the foot is this deep by default, a part of the height of the upright, and never
#: outside the range below: a shallow foot does not hold and a deep one eats the sheet
FOOT_PART = 0.8
FOOT_MIN, FOOT_MAX = 60.0, 200.0
#: mm, the slots of the upright are this far in from the back edge of the foot - the edge
#: away from the books, where the brace stands
FOOT_BACK = 10.0
#: the two tabs of the upright sit at these parts of its width and are this part wide
TAB_PARTS = (0.2, 0.8)
TAB_FRAC = 0.25
#: mm, a tab reaches this far into the part it comes out of, so the two are one piece and
#: not two that only touch along a line
TAB_LAP = 1.0
#: the legs of the brace are this part of the height of the upright and of the depth of
#: the foot, and its tabs this part of the legs
BRACE_PART = 0.4
BRACE_TAB_FRAC = 0.25
#: mm, the material a slot keeps to the edge of the plate and to the slots of the upright,
#: and the least length a tab of the brace may have
BRACE_EDGE = 0.5
BRACE_TAB_MIN = 2.0
#: mm, the gap between two parts laid out side by side
GAP = 5.0
#: the straight pieces one corner arc of a plain upright is made of
ARC_SEGMENTS = 8


def _check_size(w, h, t) -> tuple:
    """The width, the height and the thickness of an upright, all three in range."""
    w, h, t = float(w), float(h), float(t)
    if not W_MIN <= w <= W_MAX:
        raise ValueError(tr("The width of an upright must be between {lo} and {hi} mm.")
                         .format(lo=f"{W_MIN:g}", hi=f"{W_MAX:g}"))
    if not H_MIN <= h <= H_MAX:
        raise ValueError(tr("The height of an upright must be between {lo} and {hi} mm.")
                         .format(lo=f"{H_MIN:g}", hi=f"{H_MAX:g}"))
    if not T_MIN <= t <= T_MAX:
        raise ValueError(tr("The sheet thickness must be between {lo} and {hi} mm.")
                         .format(lo=f"{T_MIN:g}", hi=f"{T_MAX:g}"))
    return (w, h, t)


def _check_fit(fit) -> float:
    """The clearance between a tab and its slot, in range."""
    fit = float(fit)
    if not FIT_MIN <= fit <= FIT_MAX:
        raise ValueError(tr("The fit must be between {lo} and {hi} mm.")
                         .format(lo=f"{FIT_MIN:g}", hi=f"{FIT_MAX:g}"))
    return fit


def _bbox(loops) -> tuple:
    """(low, high) of the loops."""
    pts = np.vstack([np.asarray(q, dtype=float) for q in loops])
    return pts.min(axis=0), pts.max(axis=0)


def _rect(x0, y0, x1, y1) -> np.ndarray:
    """A rectangle as a closed loop, counter-clockwise."""
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)


def _tab_spans(width) -> list:
    """The (start, end) spans of the two tabs of the upright along its bottom edge."""
    tw = TAB_FRAC * float(width)
    return [(part * float(width) - 0.5 * tw, part * float(width) + 0.5 * tw)
            for part in TAB_PARTS]


def _dedupe(loop) -> np.ndarray:
    """A closed loop without points on top of each other, also across the closure."""
    q = [np.asarray(p, dtype=float) for p in np.asarray(loop, dtype=float).reshape(-1, 2)]
    out = [q[0]]
    for p in q[1:]:
        if float(np.hypot(*(p - out[-1]))) > 1e-9:
            out.append(p)
    while len(out) > 1 and float(np.hypot(*(out[0] - out[-1]))) <= 1e-9:
        out.pop()
    return np.ascontiguousarray(np.asarray(out, dtype=float))


def _plain(w, h, radius) -> np.ndarray:
    """The plain upright above its bottom edge, as points.

    The points run from the bottom-right corner (w, 0) up the right side, over the top -
    whose two corners are rounded by `radius`, clamped to half the shortest side - and down
    the left side to the bottom-left corner (0, 0). The bottom edge itself is not here: the
    tabs of the joint are drawn along it by `_with_tabs`.
    """
    w, h = float(w), float(h)
    r = max(0.0, min(float(radius), 0.5 * min(w, h)))
    if r <= 1e-9:
        return np.array([[w, 0.0], [w, h], [0.0, h], [0.0, 0.0]], dtype=float)
    pts = [[w, 0.0], [w, h - r]]
    for cx, cy, a0 in ((w - r, h - r, 0.0), (r, h - r, 90.0)):
        for a in np.linspace(a0, a0 + 90.0, ARC_SEGMENTS + 1)[:-1]:
            rad = np.deg2rad(float(a))
            pts.append([cx + r * math.cos(rad), cy + r * math.sin(rad)])
    pts += [[0.0, h - r], [0.0, 0.0]]
    return np.ascontiguousarray(np.asarray(pts, dtype=float))


def _with_tabs(width, t, top) -> np.ndarray:
    """The upright with its two tabs along the bottom edge, as one closed loop.

    `top` is the outline of the upright above its bottom edge, from the bottom-right to the
    bottom-left; the bottom edge is the step of `_step_line`, `t` deep at the two tabs of
    `_tab_spans`, so the tabs hang below the upright and the whole is one piece.
    """
    bottom = _step_line(float(width), -float(t), _tab_spans(width))
    return _dedupe(np.vstack([np.asarray(bottom, dtype=float),
                              np.asarray(top, dtype=float)]))


def _union(loops) -> np.ndarray:
    """The loops united into one solid outline, or a ValueError that names the upright.

    `manifold3d` does the union with the nonzero rule, so loops that overlap - a tab that
    reaches into the part it comes out of - are one piece and not a hole. What comes out is
    the largest loop of the result; an upright that stays in two or more pieces, because
    its letters do not reach the bar that holds them, is a ValueError that names it, since
    a bookend of two letters falls apart in the hand.
    """
    clean = [np.ascontiguousarray(np.asarray(q, dtype=float).reshape(-1, 2))
             for q in loops if len(np.asarray(q)) >= 3 and abs(polygon_area(q)) > 1e-9]
    if not clean:
        raise ValueError(tr("The upright is not one piece: there is nothing to cut."))
    try:
        cs = mf.CrossSection(clean, mf.FillRule.NonZero)
    except Exception:                            # manifold3d sometimes refuses a jump
        raise ValueError(tr("The upright is not one piece: the outline could not be joined."))
    parts = cs.decompose()
    if len(parts) != 1:
        raise ValueError(tr("The upright is not one piece: it falls apart into {n} pieces. "
                            "Type a shorter word or ask for a taller upright.")
                         .format(n=len(parts)))
    out = [np.asarray(q, dtype=float) for q in parts[0].to_polygons() if len(q) >= 3]
    if not out:
        raise ValueError(tr("The upright is not one piece: the outline came out empty."))
    return _dedupe(max(out, key=lambda q: abs(polygon_area(q))))


def _art(h, t, loops, grow) -> np.ndarray:
    """The artwork of an upright, made solid, scaled to `h` and united with its bar.

    Every loop of the artwork is grown by `grow` with `halo` - the way the halos of a
    layered sign grow - and its holes are filled in, so the thin strokes of a word join up
    and the counter of an "o" is not a hole. The result is scaled to the height `h`, put
    with its bottom-left at the origin and united with a bar `BAR_H` high and as wide as
    the artwork along its bottom: that bar is what lets the upright stand on a straight
    edge and holds every letter of the word. The two tabs of the joint are part of the same
    union, so the upright comes out as one closed loop.
    """
    grown = halo(loops, grow)
    if not grown:
        raise ValueError(tr("The upright is empty: type a word or select a shape."))
    lo, hi = _bbox(grown)
    ah = float(hi[1] - lo[1])
    if ah <= 1e-9:
        raise ValueError(tr("The upright is empty: the artwork has no height."))
    scale = float(h) / ah
    art = [np.ascontiguousarray((np.asarray(q, dtype=float) - lo) * scale, dtype=float)
           for q in grown]
    lo, _hi = _bbox(art)
    art = [np.ascontiguousarray(q - np.array([float(lo[0]), 0.0]), dtype=float) for q in art]
    width = float(_bbox(art)[1][0])
    bar = _rect(0.0, 0.0, width, min(BAR_H, float(h)))
    tabs = [_rect(x0, -float(t), x1, TAB_LAP) for x0, x1 in _tab_spans(width)]
    return _union(art + [bar] + tabs)


def upright(kind="plain", w=120.0, h=160.0, loops=None, t=T_DEFAULT, radius=RADIUS,
            grow=GROW) -> list:
    """The upright of a bookend, as loops: its bottom edge on y = 0, its left edge on x = 0.

    "plain" is a rectangle `w` x `h` with its top corners rounded by `radius`; "art" is the
    artwork - a word in a font or the shape you selected - made solid by `_art` and scaled
    to the height `h`. The upright is `h` tall above its bottom edge and `t` deeper below
    it, where the two tabs of the joint hang: `TAB_FRAC` of the width each, at `TAB_PARTS`
    of the width.

    An artwork that does not come out as one piece - letters that do not reach the bar - is
    a ValueError that names the upright, because two letters would not stay together.
    """
    kind = str(kind or "plain").strip().lower()
    if kind not in ("plain", "art"):
        raise ValueError(tr("An upright is a plain panel or an artwork: choose one of the two."
                           ))
    w, h, t = _check_size(w, h, t)
    if kind == "plain":
        loop = _with_tabs(w, t, _plain(w, h, radius))
    else:
        loop = _art(h, t, loops, grow)
    return [np.ascontiguousarray(loop, dtype=float)]


def _foot_depth(h, foot_d) -> float:
    """The depth of the foot: four fifths of the height by default, clamped to the range."""
    deep = FOOT_PART * float(h) if foot_d is None else float(foot_d)
    return max(FOOT_MIN, min(FOOT_MAX, deep))


def _slot_centre(w, t, fit) -> float:
    """How far in from the back edge of the foot the slots of the upright sit.

    `FOOT_BACK` for a sheet that leaves material behind the slot; a sheet thicker than that
    is pushed in, so the slot keeps `BRACE_EDGE` of material to the back edge of the plate.
    """
    need = 0.5 * (float(t) + float(fit)) + BRACE_EDGE
    return max(FOOT_BACK, need)


def _brace_foot(w, foot_d, t, fit) -> tuple:
    """The tab of the brace into the foot and where the upright stands, as (span, z_back).

    The brace stands behind the upright and the upright stands `FOOT_BACK` in from the back
    edge of the foot, so the tab of the brace can only go through the strip of the plate
    that is left between the back edge and the slots of the upright: `fit` clear of both,
    and `BRACE_TAB_FRAC` of the leg of the brace along the foot at most. A thick sheet, or a
    shallow foot, leaves no room for it - the span is then None and the brace is held by its
    tab in the upright alone. `z_back` is the back face of the upright, where the corner of
    the brace stands.
    """
    centre = _slot_centre(w, t, fit)
    z_back = centre - 0.5 * float(t)
    lo = 0.5 * float(fit) + BRACE_EDGE               # clear of the slots of the upright
    hi = z_back - BRACE_EDGE                         # clear of the back edge of the foot
    length = min(BRACE_TAB_FRAC * BRACE_PART * float(foot_d), hi - lo)
    return ((lo, lo + length) if length >= BRACE_TAB_MIN else None), z_back


def _brace_slots(w, t, fit, leg_h, span, z_back) -> tuple:
    """The slot of the brace in the upright and the one in the foot, as rectangles.

    Both are the thickness of the sheet plus `fit` across the tab of the brace and the tab
    plus `fit` along it: the brace is as thick as the sheet it is cut from, and the tab goes
    through the part it is joined to with the clearance `fit`. The slot in the foot sits
    under the middle of the tab of the brace, `span` behind the back face of the upright.
    """
    v0 = 0.5 * leg_h - 0.5 * BRACE_TAB_FRAC * leg_h
    v1 = v0 + BRACE_TAB_FRAC * leg_h
    half = 0.5 * (float(t) + float(fit))
    mid = 0.5 * float(w)
    up = _rect(mid - half, v0 - 0.5 * float(fit), mid + half, v1 + 0.5 * float(fit))
    deep = None
    if span is not None:
        at = z_back - 0.5 * (span[0] + span[1])
        deep = _rect(mid - half, at - 0.5 * (span[1] - span[0] + float(fit)),
                     mid + half, at + 0.5 * (span[1] - span[0] + float(fit)))
    return up, deep


def _brace_plan(w, h, foot_d, t, fit) -> dict:
    """Where the brace stands and what its two tabs and slots are.

    The brace is a right triangle: one leg `BRACE_PART` of the height of the upright up the
    back of the upright, the other `BRACE_PART` of the depth of the foot along the foot, and
    the hypotenuse between them. Its upright edge carries a tab that goes through a slot in
    the upright and its foot edge a tab that goes down through a slot in the foot, both
    `BRACE_TAB_FRAC` of the leg they are on and `fit` larger than the tab in its slot.
    """
    leg_h = BRACE_PART * float(h)
    span, z_back = _brace_foot(w, foot_d, t, fit)
    up_slot, foot_slot = _brace_slots(w, t, fit, leg_h, span, z_back)
    return {"leg_h": leg_h, "leg_d": BRACE_PART * float(foot_d), "z_back": z_back,
            "up": (0.5 * leg_h - 0.5 * BRACE_TAB_FRAC * leg_h,
                   0.5 * leg_h + 0.5 * BRACE_TAB_FRAC * leg_h),
            "foot": span, "upright_slot": up_slot, "foot_slot": foot_slot}


def foot(w, foot_d, t, fit=FIT_DEFAULT, brace=False) -> list:
    """The foot of a bookend, as loops: the plate first, then the slots cut in it.

    The plate is `w` wide and `foot_d` deep with its bottom-left at the origin; the slots
    come after it, so a caller draws them as holes of the plate. Two of them take the tabs
    of the upright, `fit` larger than the tab, at `TAB_PARTS` of the width and
    `_slot_centre` in from the back edge of the plate - the edge away from the books, where
    the brace stands. With `brace` a third slot takes the tab of the brace, in the middle of
    the width, when there is room for it behind the upright.
    """
    w, foot_d, t = float(w), float(foot_d), float(t)
    if w <= 0.0 or foot_d <= 0.0:
        raise ValueError(tr("The foot needs a width and a depth larger than zero."))
    span, z_back = _brace_foot(w, foot_d, t, fit) if brace else (None, 0.0)
    _, deep = _brace_slots(w, t, fit, 0.0, span, z_back)
    centre = _slot_centre(w, t, fit)
    slots = [_rect(x0 - 0.5 * float(fit), centre - 0.5 * (float(t) + float(fit)),
                   x1 + 0.5 * float(fit), centre + 0.5 * (float(t) + float(fit)))
             for x0, x1 in _tab_spans(w)]
    if deep is not None:
        slots.append(deep)
    return [_rect(0.0, 0.0, w, foot_d)] + slots


def brace_part(w, h, foot_d, t, fit=FIT_DEFAULT, brace=True) -> list:
    """The brace of a bookend, as loops, its corner at the origin.

    A right-triangle gusset with one leg `BRACE_PART` of the height of the upright and the
    other `BRACE_PART` of the depth of the foot, with its two tabs: one out of the upright
    edge, through a slot in the upright, and one out of the foot edge, down through a slot
    in the foot. The corner of the triangle is where the upright meets the foot; the loop
    runs from there along the foot, up the upright and back down the hypotenuse.
    """
    plan = _brace_plan(w, h, foot_d, t, fit) if brace else None
    leg_h, leg_d = BRACE_PART * float(h), BRACE_PART * float(foot_d)
    tri = np.array([[0.0, 0.0], [leg_d, 0.0], [0.0, leg_h]], dtype=float)
    if plan is None:
        return [tri]
    v0, v1 = plan["up"]
    loops = [tri, _rect(-float(t), v0, TAB_LAP, v1)]
    if plan["foot"] is not None:
        u0, u1 = plan["foot"]
        loops.append(_rect(u0, -float(t), u1, TAB_LAP))
    return [_union(loops)]


def _mirror(loops) -> list:
    """The loops reflected left to right, their left edge back on x = 0.

    The points run the other way round afterwards, so the loops keep the winding they had.
    """
    if not loops:
        return []
    out = []
    for q in loops:
        p = np.asarray(q, dtype=float)
        out.append(np.ascontiguousarray(np.column_stack([-p[:, 0], p[:, 1]]),
                                        dtype=float)[::-1].copy())
    left = min(float(np.min(q[:, 0])) for q in out)
    return [np.ascontiguousarray(q - np.array([left, 0.0]), dtype=float) for q in out]


def _panel(name, loops, matrix, t, holes=()) -> HoledPanel:
    """One part of a bookend in 3D: its loops and the matrix that puts it in place.

    The matrix is the 4x4 of `boxgen.Panel.position3d`, so `boxgen.panels_to_manifolds`
    extrudes the loops with the thickness and turns them to their place without knowing
    anything about bookends.
    """
    return HoledPanel(name=name, outline=VPath(pts=np.ascontiguousarray(loops, dtype=float),
                                               closed=True),
                      position3d=np.ascontiguousarray(matrix, dtype=float), thickness=float(t),
                      holes=[np.ascontiguousarray(q, dtype=float) for q in holes])


def _foot_matrix(t) -> np.ndarray:
    """The place of the foot: flat on the table, its back edge at z = 0, its top at y = t."""
    return np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, float(t)],
                     [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=float)


def _upright_matrix(t, z_back) -> np.ndarray:
    """The place of the upright: standing on the foot, its bottom edge on top of it."""
    return np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, float(t)],
                     [0.0, 0.0, 1.0, float(z_back)], [0.0, 0.0, 0.0, 1.0]], dtype=float)


def _brace_matrix(w, t, z_back) -> np.ndarray:
    """The place of the brace: in the middle of the width, at the back of the upright."""
    return np.array([[0.0, 0.0, 1.0, 0.5 * float(w) - 0.5 * float(t)],
                     [0.0, 1.0, 0.0, float(t)], [-1.0, 0.0, 0.0, float(z_back)],
                     [0.0, 0.0, 0.0, 1.0]], dtype=float)


def _bar_brace_height(fit) -> float:
    """The height of upright the brace of an artwork is made for: so that its slot in the
    upright ends `BAR_EDGE` under the top of the bar the artwork stands on."""
    top = BAR_H - BAR_EDGE - 0.5 * float(fit)          # the highest the slot may reach
    return top / (0.5 * (1.0 + BRACE_TAB_FRAC)) / BRACE_PART


def pair(kind="plain", w=120.0, h=160.0, t=T_DEFAULT, loops=None, foot_d=None,
         brace=True, fit=FIT_DEFAULT, mirror=True) -> dict:
    """A pair of bookends that face each other: the parts to cut and one bookend in 3D.

    Every part of both bookends is in `parts`, with its name and the loops to cut - the
    outline first, then the slots cut in it. `size` is the size of one bookend, the width
    and the height of its upright with the tabs, and `assembled` the three panels of the
    first bookend in 3D, each with the matrix of `boxgen.Panel.position3d`, so
    `boxgen.panels_to_manifolds` can show it: the foot flat on the table, the upright
    standing on it and the brace at the back of the upright.

    With `mirror` a plain pair is mirrored left to right, so the two bookends are the same
    cut and the brace of the second one stands on the other side. An "art" pair is never
    mirrored - a mirrored word reads backwards - so its uprights and feet are the same cut
    twice and only the brace moves to the other side.
    """
    kind = str(kind or "plain").strip().lower()
    if kind not in ("plain", "art"):
        raise ValueError(tr("An upright is a plain panel or an artwork: choose one of the two."
                           ))
    w, h, t = _check_size(w, h, t)
    fit = _check_fit(fit)
    depth = _foot_depth(h, foot_d)
    up = upright(kind=kind, w=w, h=h, loops=loops, t=t, radius=RADIUS)
    width = float(_bbox(up)[1][0])
    # the brace of an artwork stays within the bar along its bottom: the middle of a word
    # is often a gap between two letters, and a slot there breaks out into the air
    brace_h = h if kind == "plain" else min(h, _bar_brace_height(fit))
    plan = _brace_plan(width, brace_h, depth, t, fit)
    holes = [] if not brace else [plan["upright_slot"]]
    slots = foot(width, depth, t, fit=fit, brace=bool(brace))
    br = [] if not brace else brace_part(width, brace_h, depth, t, fit)
    plain = kind == "plain"
    parts = []
    for i in range(2):
        second = i == 1
        flip = bool(mirror) and plain and second
        parts.append({"name": tr("Upright {n}").format(n=i + 1),
                      "cut": _mirror(up + holes) if flip else [np.asarray(q, dtype=float).copy()
                                                               for q in up + holes]})
    for i in range(2):
        second = i == 1
        flip = bool(mirror) and plain and second
        parts.append({"name": tr("Foot {n}").format(n=i + 1),
                      "cut": _mirror(slots) if flip else [np.asarray(q, dtype=float).copy()
                                                          for q in slots]})
    if br:
        for i in range(2):
            second = i == 1
            flip = second and (not plain or bool(mirror))
            parts.append({"name": tr("Brace {n}").format(n=i + 1),
                          "cut": _mirror(br) if flip else [np.asarray(q, dtype=float).copy()
                                                           for q in br]})
    lo, hi = _bbox(up)
    size = (float(hi[0] - lo[0]), float(hi[1] - lo[1]))
    assembled = [_panel(parts[0]["name"], parts[0]["cut"][0], _upright_matrix(t, plan["z_back"]),
                        t, holes),
                 _panel(parts[2]["name"], slots[0], _foot_matrix(t), t, slots[1:])]
    if br:
        assembled.append(_panel(parts[4]["name"], br[0],
                                _brace_matrix(width, t, plan["z_back"]), t))
    return {"parts": parts, "size": size, "assembled": assembled, "width": width,
            "depth": depth, "t": float(t)}


def layout(made, gap=GAP) -> dict:
    """The parts of a pair side by side in one row, as loops to cut.

    Every part of `made["parts"]` - its outline and its slots together - is moved to the
    row, its bottom-left on the bottom line of the row and `gap` millimetres clear of the
    part before it. The result carries `cut`, every loop in the order of the parts, and
    `size`, the width and the height of the row: what the sheet has to be.
    """
    x = 0.0
    cut, tall = [], 0.0
    for part in made["parts"]:
        loops = [np.asarray(q, dtype=float) for q in part["cut"]]
        if not loops:
            continue
        lo, hi = _bbox(loops)
        move = np.array([x - float(lo[0]), -float(lo[1])], dtype=float)
        cut += [np.ascontiguousarray(q + move, dtype=float) for q in loops]
        tall = max(tall, float(hi[1] - lo[1]))
        x += float(hi[0] - lo[0]) + max(0.0, float(gap))
    width = x - max(0.0, float(gap)) if cut else 0.0
    return {"cut": cut, "size": (float(width), float(tall))}