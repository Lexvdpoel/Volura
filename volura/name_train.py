"""Name trains: a toy train of a name for the laser or the mill, cut from one sheet.

A name train is a locomotive and one wagon per letter of the name, every one of them flat
parts of the sheet you are working in:

* a **wagon** is a base plate, the **letter** of the name standing in it on two tabs that go
  through two slots in the base, two **side plates** tabbed into slots along the long edges
  of the base and carrying two axle holes each, and four **wheels** on two 4 mm dowels
  through the side plates;
* the **locomotive** is the same base with a **boiler** standing in it - a rounded body with
  a cab at the back, a chimney at the front and a dome on top - and no coupling at the
  front;
* the **coupling** is a hook at the back of every base and an eye at the front: the hook of
  one wagon and the eye of the next face each other across a small gap, and a twist tie, a
  small ring or a piece of string through the hook and the eye links the train together.

The side plates reach down below the base, the wheels stand on the table and the base stays
above them: the letters are high enough for little hands to push the train along.

Everything is millimetres, Y is up and every part is drawn with its bottom-left at the
origin, the way the rest of the worksheet works; in 3D Z is up and the train runs along X.
`name_train` makes the parts to cut and the panels of the assembled train, and `layout` lays
every part side by side for the cut layer. No Qt in this file: the letters come from `fonts`
in the dialog, this module takes them through the `letters` callable.
"""
from __future__ import annotations

import math

import manifold3d as mf
import numpy as np

from . import fonts
from .advent import _rounded_rect
from .bookend import FIT_DEFAULT, _check_fit
from .boxgen import HoledPanel
from .i18n import tr
from .layered_sign import halo
from .vector2d import VPath, polygon_area

#: mm, the height of a letter may be: outside that it is no name train
LETTER_H_MIN, LETTER_H_MAX = 25.0, 150.0
#: mm, the height of a letter until the user says otherwise
LETTER_H_DEFAULT = 50.0
#: mm, the thickness of the sheet: from a thin acrylic to a board of 8 mm
T_MIN, T_MAX = 3.0, 8.0
#: mm, the thickness of the sheet a name train is drawn at until the user says otherwise
T_DEFAULT = 4.0
#: how many letters a name may have: one wagon per letter, and a longer name is no train
MAX_LETTERS = 12
#: mm, the letters are grown by this much, so thin strokes are strong
GROW = 1.0
#: mm, the bar along the bottom of a letter that holds every part of it
BAR_H = 6.0
#: mm, the bridge that joins a piece of a letter that hangs above the bar down to the bar
BRIDGE_W = 2.0
#: mm, a tab is this wide and reaches this far into the part it comes out of
TAB_W = 6.0
TAB_LAP = 1.0
#: the two tabs of a letter stand at these parts of its width
TAB_PARTS = (0.2, 0.8)
#: the two tabs of a side plate stand at these parts of its length
SIDE_TAB_PARTS = (0.15, 0.85)
#: mm, the base is this much longer than the letter that stands in it
BASE_MARGIN = 16.0
#: mm, the base is this deep until the sheet is too thick for the wheels to fit
BASE_D_DEFAULT = 30.0
#: mm, the corner radius of the base
BASE_RADIUS = 6.0
#: mm, the diameter of a wheel may be
WHEEL_D_MIN, WHEEL_D_MAX = 12.0, 60.0
WHEEL_D_DEFAULT = 20.0
#: mm, the diameter of the axle - the dowel the wheels turn on - may be
AXLE_D_MIN, AXLE_D_MAX = 2.0, 10.0
AXLE_D_DEFAULT = 4.2
#: mm, the room between two wheels on one side of a wagon
WHEEL_GAP = 4.0
#: mm, the base stays this far above the wheels
BASE_CLEAR = 2.0
#: mm, the side plates stand this far in from the long edges of the base
SIDE_IN = 4.0
#: mm, the side plate reaches this far below the axle
SIDE_DROP = 4.0
#: mm, the coupling at the back of a base: a hook `HOOK_W` wide on a shank `HOOK_L` long,
#: with a round head of `HOOK_HEAD_D` and a notch of `HOOK_NOTCH` cut into the head, so a
#: twist tie or a ring laid over the head stays on it
HOOK_L, HOOK_W, HOOK_HEAD_D, HOOK_NOTCH = 10.0, 5.0, 11.0, 5.0
#: mm, the coupling at the front of a base: an eye `EYE_W` wide on a tongue `EYE_L` long with
#: its end rounded, and a hole of `EYE_D` for the tie that links it to the hook of the wagon
#: behind it
EYE_L, EYE_W, EYE_D = 10.0, 12.0, 6.0
#: mm, the gap between two wagons of the assembled train: room for the hook and the eye to
#: face each other, and for a tie between them
COUPL_GAP = HOOK_L + EYE_L + 2.0
#: mm, the gap between two parts laid out side by side
GAP = 5.0
#: the points of a circle of a wheel or of a dome
SEGMENTS = 48


def _check_name(name) -> str:
    """The name of the train: its letters, the spaces left out."""
    text = "".join(ch for ch in str(name or "") if not ch.isspace())
    if not text:
        raise ValueError(tr("A name train needs a name: type the name the train rides on."))
    if len(text) > MAX_LETTERS:
        raise ValueError(tr("A name train has at most {n} wagons: a longer name does not fit on "
                            "a sheet.").format(n=MAX_LETTERS))
    return text


def _check_letter_h(h) -> float:
    """The height of a letter, in range."""
    h = float(h)
    if not LETTER_H_MIN <= h <= LETTER_H_MAX:
        raise ValueError(tr("The height of a letter must be between {lo} and {hi} mm.")
                         .format(lo=f"{LETTER_H_MIN:g}", hi=f"{LETTER_H_MAX:g}"))
    return h


def _check_t(t) -> float:
    """The thickness of the sheet, in range."""
    t = float(t)
    if not T_MIN <= t <= T_MAX:
        raise ValueError(tr("The sheet thickness must be between {lo} and {hi} mm.")
                         .format(lo=f"{T_MIN:g}", hi=f"{T_MAX:g}"))
    return t


def _check_wheel_d(wheel_d) -> float:
    """The diameter of a wheel, in range."""
    wheel_d = float(wheel_d)
    if not WHEEL_D_MIN <= wheel_d <= WHEEL_D_MAX:
        raise ValueError(tr("The diameter of a wheel must be between {lo} and {hi} mm.")
                         .format(lo=f"{WHEEL_D_MIN:g}", hi=f"{WHEEL_D_MAX:g}"))
    return wheel_d


def _check_axle_d(axle_d, wheel_d) -> float:
    """The diameter of the axle: in range, and never more than a third of a wheel."""
    axle_d = float(axle_d)
    if not AXLE_D_MIN <= axle_d <= AXLE_D_MAX:
        raise ValueError(tr("The diameter of the axle must be between {lo} and {hi} mm.")
                         .format(lo=f"{AXLE_D_MIN:g}", hi=f"{AXLE_D_MAX:g}"))
    if axle_d > float(wheel_d) / 3.0:
        raise ValueError(tr("An axle of {a} mm is too thick for a wheel of {w} mm: it may be at "
                            "most a third of its diameter.")
                         .format(a=f"{axle_d:g}", w=f"{float(wheel_d):g}"))
    return axle_d


def _bbox(loops) -> tuple:
    """(low, high) of the loops."""
    pts = np.vstack([np.asarray(q, dtype=float) for q in loops])
    return pts.min(axis=0), pts.max(axis=0)


def _rect(x0, y0, x1, y1) -> np.ndarray:
    """A rectangle as a closed loop, counter-clockwise."""
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)


def _circle(cx, cy, r) -> np.ndarray:
    """A circle of radius `r` about (cx, cy) as a closed loop, counter-clockwise."""
    a = np.linspace(0.0, 2.0 * math.pi, SEGMENTS + 1)[:-1]
    return np.column_stack([float(cx) + float(r) * np.cos(a),
                            float(cy) + float(r) * np.sin(a)])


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


def _clean(loops) -> list:
    """The loops that bound something: at least three points and an area of their own."""
    return [np.ascontiguousarray(np.asarray(q, dtype=float).reshape(-1, 2))
            for q in loops if len(np.asarray(q)) >= 3 and abs(polygon_area(q)) > 1e-9]


def _one(loops) -> np.ndarray:
    """The loops united into one closed outline: `manifold3d` does the union with the nonzero
    rule, so a tab that reaches into the part it comes out of is one piece and not two that
    only touch along a line."""
    cs = mf.CrossSection(_clean(loops), mf.FillRule.NonZero)
    out = [np.asarray(q, dtype=float) for q in cs.to_polygons() if len(q) >= 3]
    if not out:
        raise ValueError(tr("A part of the name train came out empty: the outline could not be "
                            "joined."))
    return _dedupe(max(out, key=lambda q: abs(polygon_area(q))))


def _solid(loops, what) -> np.ndarray:
    """The loops united into one solid outline, or a ValueError that names what fell apart: a
    letter of two pieces does not stand up in its wagon."""
    parts = mf.CrossSection(_clean(loops), mf.FillRule.NonZero).decompose()
    if len(parts) != 1:
        raise ValueError(tr("The letter {ch} is not one piece: it falls apart into {n} pieces. "
                            "Type another name or choose another font.")
                         .format(ch=what, n=len(parts)))
    out = [np.asarray(q, dtype=float) for q in parts[0].to_polygons() if len(q) >= 3]
    if not out:
        raise ValueError(tr("The letter {ch} is not one piece: the outline came out empty."
                            ).format(ch=what))
    return _dedupe(max(out, key=lambda q: abs(polygon_area(q))))


def _tab_spans(width) -> list:
    """The (start, end) spans of the two tabs of a letter along the bottom edge of its bar."""
    w = float(width)
    half = min(0.5 * TAB_W, 0.3 * w)       # a narrow letter gets narrower tabs
    return [(part * w - half, part * w + half) for part in TAB_PARTS]


def _default_letters(text, height):
    """The character in the default font, the way the dialogs draw: the fallback of `letters`."""
    return fonts.text_loops(str(text or ""), None, float(height), False)


def _bridges(glyph, width) -> list:
    """A thin bridge down to the bar for every piece of a letter that hangs above it: the dot
    of an "i" and the like, which a font draws clear of its stem."""
    out = []
    for q in glyph:
        pts = np.asarray(q, dtype=float)
        low, high = float(pts[:, 1].min()), float(pts[:, 1].max())
        if low <= BAR_H - 1e-9:
            continue                             # the piece stands on the bar already
        cx = float(np.clip(0.5 * (float(pts[:, 0].min()) + float(pts[:, 0].max())),
                           0.5 * BRIDGE_W, max(0.5 * BRIDGE_W, float(width) - 0.5 * BRIDGE_W)))
        out.append(_rect(cx - 0.5 * BRIDGE_W, 0.0, cx + 0.5 * BRIDGE_W, 0.5 * (low + high)))
    return out


def letter(ch, letter_h, t, letters) -> tuple:
    """One letter of a wagon, as (the loop to cut, its width): the glyph of the character made
    solid, scaled to `letter_h`, standing on a bar with its two tabs.

    The glyph is grown by `GROW` with `halo` - the way the halos of a layered sign grow - and
    its holes are filled in, so the thin strokes of a font are strong and the counter of an
    "o" is not a hole. A piece of the glyph that hangs above the bar - the dot of an "i" -
    gets a thin bridge down to it, and the bar, the bridges and the two tabs are united with
    the glyph, so the letter comes out as one closed loop. A letter that stays in two pieces
    is a ValueError that names it: it would fall out of its wagon.
    """
    raw = [np.asarray(q, dtype=float) for q in (letters(ch, float(letter_h)) or ())
           if len(np.asarray(q)) >= 3]
    if not raw:
        raise ValueError(tr("The letter {ch} draws nothing in this font: choose another font or "
                            "type another name.").format(ch=ch))
    grown = halo(raw, GROW)
    if not grown:
        raise ValueError(tr("The letter {ch} draws nothing in this font: choose another font or "
                            "type another name.").format(ch=ch))
    lo, hi = _bbox(grown)
    tall = float(hi[1] - lo[1])
    if tall <= 1e-9:
        raise ValueError(tr("The letter {ch} has no height: choose another font.").format(ch=ch))
    scale = float(letter_h) / tall
    glyph = [np.ascontiguousarray((np.asarray(q, dtype=float) - lo) * scale, dtype=float)
             for q in grown]
    lo, _hi = _bbox(glyph)
    glyph = [np.ascontiguousarray(q - np.array([float(lo[0]), 0.0]), dtype=float)
             for q in glyph]
    width = float(_bbox(glyph)[1][0])
    bar = _rect(0.0, 0.0, width, min(BAR_H, float(letter_h)))
    tabs = [_rect(x0, -float(t), x1, TAB_LAP) for x0, x1 in _tab_spans(width)]
    loops = glyph + [bar] + _bridges(glyph, width) + tabs
    return [_solid(loops, ch)], width


def boiler(letter_h, t) -> tuple:
    """The boiler of the locomotive, as (the loop to cut, its width): a rounded body with a cab
    at the back, a chimney at the front and a dome on top, standing on the same bar with the
    same two tabs as a letter. Everything is a rectangle and one circle, so the silhouette is
    a shape a child draws, and it is as wide as the train is tall."""
    h = float(letter_h)
    w = h
    body_h, cab_w = 0.6 * h, 0.35 * w
    chim_w, chim_h, dome_d = 0.16 * h, 0.25 * h, 0.2 * h
    body = _rounded_rect(w, body_h, BASE_RADIUS)
    cab = _rect(w - cab_w, 0.0, w, h)
    chimney = _rect(0.12 * w, body_h - 1.0, 0.12 * w + chim_w, body_h + chim_h)
    dome = _circle(0.55 * w, body_h, 0.5 * dome_d)
    bar = _rect(0.0, 0.0, w, min(BAR_H, body_h))
    tabs = [_rect(x0, -float(t), x1, TAB_LAP) for x0, x1 in _tab_spans(w)]
    return [_solid([body, cab, chimney, dome, bar] + tabs, tr("Locomotive"))], w


def _base_depth(base_d, t) -> float:
    """The depth of the base: 30 mm by default, and deeper when the sheet is too thick for the
    wheels to stand between the side plates."""
    return max(float(base_d), 2.0 * (SIDE_IN + 2.0 * float(t)) + 2.0)


def _plan(width, wheel_d, axle_d, t, base_d) -> dict:
    """The numbers of one wagon or of the locomotive: how long and how deep its base is, where
    its axles stand and at what height everything is.

    Z is up and the table is at z = 0: the axle stands at the radius of the wheel, so the
    wheel touches the table, the base stays above the wheels and the side plates reach down
    below the base to the axles.
    """
    wheel_d, axle_d, t = float(wheel_d), float(axle_d), float(t)
    length = max(float(width) + BASE_MARGIN, 2.0 * (wheel_d + WHEEL_GAP))
    axle_z = 0.5 * wheel_d
    base_z = wheel_d + BASE_CLEAR
    side_z = axle_z - 0.5 * axle_d - SIDE_DROP
    return {"length": length, "depth": _base_depth(base_d, t),
            "axle_x": [0.25 * length, 0.75 * length], "axle_z": axle_z, "base_z": base_z,
            "side_z": side_z, "side_h": base_z - side_z, "wheel_d": wheel_d,
            "axle_d": axle_d, "t": t}


def _hook(length, depth) -> np.ndarray:
    """The tongue of the hook at the back of the base, as one closed loop: a shank `HOOK_W`
    wide reaching `HOOK_L` beyond the end of the base, with a round head at its end and a
    notch of `HOOK_NOTCH` cut into the head, so a twist tie or a ring laid over the head
    stays on it."""
    cy = 0.5 * float(depth)
    shank = _rect(float(length) - TAB_LAP, cy - 0.5 * HOOK_W, float(length) + HOOK_L,
                  cy + 0.5 * HOOK_W)
    head = _circle(float(length) + HOOK_L - 0.5 * HOOK_HEAD_D, cy, 0.5 * HOOK_HEAD_D)
    notch = _rect(float(length) + HOOK_L - HOOK_NOTCH, cy - 0.5 * HOOK_NOTCH,
                  float(length) + HOOK_L + 1.0, cy + 0.5 * HOOK_NOTCH)
    cs = mf.CrossSection(_clean([shank])) + mf.CrossSection(_clean([head]))
    cs = cs - mf.CrossSection(_clean([notch]))
    out = [np.asarray(q, dtype=float) for q in cs.to_polygons() if len(q) >= 3]
    return _dedupe(max(out, key=lambda q: abs(polygon_area(q))))


def _eye(length, depth) -> np.ndarray:
    """The tongue of the eye at the front of the base, as one closed loop: `EYE_W` wide,
    reaching `EYE_L` beyond the end of the base and rounded at the end. Its hole is cut in
    the base with the other slots."""
    cy = 0.5 * float(depth)
    return _one([_rect(-float(EYE_L), cy - 0.5 * EYE_W, float(TAB_LAP), cy + 0.5 * EYE_W),
                 _circle(-float(EYE_L) + 0.5 * EYE_W, cy, 0.5 * EYE_W)])


def _base(plan, letter_spans, t, fit, hook, eye) -> list:
    """The base plate of a wagon, as loops: the outline first, then the slots cut in it.

    The plate is a rounded rectangle `length` x `depth` with the tongue of the hook at the
    back and the tongue of the eye at the front. The slots take the two tabs of the letter on
    the middle line of the plate and the two tabs of each side plate along its long edges,
    every one `fit` larger than the tab it takes; the hole of the eye takes the tie that
    links the base to the hook of the wagon behind it.
    """
    length, depth = float(plan["length"]), float(plan["depth"])
    loops = [_rounded_rect(length, depth, BASE_RADIUS)]
    if hook:
        loops.append(_hook(length, depth))
    if eye:
        loops.append(_eye(length, depth))
    half_t = 0.5 * (float(t) + float(fit))
    half_w = 0.5 * (TAB_W + float(fit))
    mid = 0.5 * depth
    slots = [_rect(x0 - 0.5 * float(fit), mid - half_t, x1 + 0.5 * float(fit), mid + half_t)
             for x0, x1 in letter_spans]
    for part in SIDE_TAB_PARTS:
        cx = part * length
        for y0 in (SIDE_IN - 0.5 * float(fit), depth - SIDE_IN - float(t) - 0.5 * float(fit)):
            slots.append(_rect(cx - half_w, y0, cx + half_w, y0 + float(t) + float(fit)))
    if eye:
        slots.append(_circle(-float(EYE_L) + 0.5 * EYE_W, mid, 0.5 * EYE_D))
    return [_one(loops)] + slots


def _side(plan, t, fit) -> list:
    """One side plate of a wagon, as loops: the outline first, then its two axle holes.

    The plate runs the length of the base and stands from below the axle up to the bottom of
    the base, where its two tabs go up through the slots of the base; the axle holes are at
    the quarter points of its length, one for each dowel.
    """
    length, sh = float(plan["length"]), float(plan["side_h"])
    body = _rect(0.0, 0.0, length, sh)
    tabs = [_rect(part * length - 0.5 * TAB_W, sh - TAB_LAP, part * length + 0.5 * TAB_W,
                  sh + float(t)) for part in SIDE_TAB_PARTS]
    y = float(plan["axle_z"]) - float(plan["side_z"])
    holes = [_circle(cx, y, 0.5 * float(plan["axle_d"])) for cx in plan["axle_x"]]
    return [_one([body] + tabs)] + holes


def _wheel(plan, axle_d) -> list:
    """One wheel of a wagon, as loops: the disc and the hole the dowel turns in."""
    return [_circle(0.0, 0.0, 0.5 * float(plan["wheel_d"])),
            _circle(0.0, 0.0, 0.5 * float(axle_d))]


def _panel(name, loops, matrix, t, holes=()) -> HoledPanel:
    """One part of the train in 3D: its loops and the matrix that puts it in place, the 4x4 of
    `boxgen.Panel.position3d`, so `boxgen.panels_to_manifolds` extrudes the loops with the
    thickness and turns them to their place."""
    return HoledPanel(name=name, outline=VPath(pts=np.ascontiguousarray(loops, dtype=float),
                                               closed=True),
                      position3d=np.ascontiguousarray(matrix, dtype=float),
                      thickness=float(t),
                      holes=[np.ascontiguousarray(q, dtype=float) for q in holes])


def _up_matrix(t, y, x=0.0, z=0.0) -> np.ndarray:
    """The place of a part that stands up - the letter, the boiler, a side plate, a wheel: its
    2D X along the train, its 2D Y up, and the sheet as much thick across Y at `y`."""
    return np.array([[1.0, 0.0, 0.0, float(x)], [0.0, 0.0, -1.0, float(y)],
                     [0.0, 1.0, 0.0, float(z)], [0.0, 0.0, 0.0, 1.0]], dtype=float)


def _flat_matrix(z) -> np.ndarray:
    """The place of a part that lies flat: the base, `z` above the table."""
    return np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0],
                     [0.0, 0.0, 1.0, float(z)], [0.0, 0.0, 0.0, 1.0]], dtype=float)


def _unit(name, upright, loops, width, plan, t, fit, hook, eye) -> dict:
    """One wagon or the locomotive: the parts to cut and the panels of it in 3D.

    `loops` is the letter of the wagon or the boiler of the locomotive and `upright` the name
    of that part; the base, the two side plates and the four wheels are the same shape for
    every wagon, so they carry the name of what they are and not of the letter they hold.
    """
    length, depth = float(plan["length"]), float(plan["depth"])
    mid = 0.5 * (length - width)
    base_loops = _base(plan, [(x0 + mid, x1 + mid) for x0, x1 in _tab_spans(width)], t, fit,
                       hook, eye)
    side_loops = _side(plan, t, fit)
    wheel_loops = _wheel(plan, plan["axle_d"])
    parts = [{"name": upright, "cut": [np.asarray(q, dtype=float).copy() for q in loops]},
             {"name": tr("Base plate"), "cut": [np.asarray(q, dtype=float).copy()
                                                for q in base_loops]}]
    panels = [_panel(upright, loops[0],
                     _up_matrix(t, 0.5 * depth + 0.5 * float(t), mid,
                                float(plan["base_z"]) + float(t)), t)]
    panels.append(_panel(tr("Base plate"), base_loops[0], _flat_matrix(float(plan["base_z"])),
                         t, base_loops[1:]))
    for i in range(2):
        y = SIDE_IN + float(t) if i == 0 else depth - SIDE_IN
        part = {"name": tr("Side {n}").format(n=i + 1),
                "cut": [np.asarray(q, dtype=float).copy() for q in side_loops]}
        parts.append(part)
        panels.append(_panel(part["name"], side_loops[0],
                             _up_matrix(t, y, 0.0, float(plan["side_z"])), t, side_loops[1:]))
    for i in range(4):
        axle = plan["axle_x"][i // 2]
        y = (SIDE_IN + 2.0 * float(t) if i % 2 == 0 else depth - SIDE_IN - float(t))
        part = {"name": tr("Wheel {n}").format(n=i + 1),
                "cut": [np.asarray(q, dtype=float).copy() for q in wheel_loops]}
        parts.append(part)
        panels.append(_panel(part["name"], wheel_loops[0],
                             _up_matrix(t, y, axle, float(plan["axle_z"])), t, wheel_loops[1:]))
    return {"name": name, "parts": parts, "panels": panels, "length": length,
            "height": float(_bbox(loops)[1][1])}


def name_train(name, letter_h=LETTER_H_DEFAULT, t=T_DEFAULT, base_d=BASE_D_DEFAULT,
               wheel_d=WHEEL_D_DEFAULT, axle_d=AXLE_D_DEFAULT, fit=FIT_DEFAULT,
               letters=None) -> dict:
    """A name train: the parts to cut and the train in 3D.

    The name gives one wagon per letter, the spaces left out, and a locomotive in front of
    them. `parts` carries every part with its name and the loops to cut - the outline first,
    then the slots and the holes cut in it - `panels` the assembled train in 3D, every panel
    with the matrix of `boxgen.Panel.position3d`, so `boxgen.panels_to_manifolds` shows the
    locomotive first and the wagons behind it with their wheels on the table and their
    letters standing on their bases, and `size` the length and the height of the train.
    """
    text = _check_name(name)
    letter_h = _check_letter_h(letter_h)
    t, fit = _check_t(t), _check_fit(fit)
    wheel_d, axle_d = _check_wheel_d(wheel_d), _check_axle_d(axle_d, wheel_d)
    if letters is None:
        letters = _default_letters
    loops, width = boiler(letter_h, t)
    units = [_unit(tr("Locomotive"), tr("Locomotive"), loops, width,
                   _plan(width, wheel_d, axle_d, t, base_d), t, fit, True, False)]
    for i, ch in enumerate(text):
        loops, width = letter(ch, letter_h, t, letters)
        units.append(_unit(tr("Wagon {n}").format(n=i + 1),
                           tr("Wagon {n}").format(n=i + 1), loops, width,
                           _plan(width, wheel_d, axle_d, t, base_d), t, fit, True, True))
    parts, panels = [], []
    x, tall = 0.0, 0.0
    for unit in units:
        for panel in unit["panels"]:
            panel.position3d[0, 3] += x
        parts += unit["parts"]
        panels += unit["panels"]
        tall = max(tall, float(unit["height"]))
        x += float(unit["length"]) + COUPL_GAP
    return {"parts": parts, "panels": panels, "wagons": len(text), "t": float(t),
            "lengths": [float(u["length"]) for u in units],
            "size": (x - COUPL_GAP + HOOK_L, tall + float(wheel_d) + BASE_CLEAR + float(t))}


def layout(made, gap=GAP) -> dict:
    """The parts of a name train side by side in one row.

    Every part of `made["parts"]` - its outline and its slots together - is moved to the row,
    its bottom-left on the bottom line of the row and `gap` millimetres clear of the part
    before it. The result carries `cut`, every loop in the order of the parts, and `size`, the
    width and the height of the row: what the sheet has to be.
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