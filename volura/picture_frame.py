"""Picture frames: the plates of a layered picture frame for the laser, glued up as a stack.

A picture frame is a stack of flat plates cut from the same sheet. The front carries the
window for the photo - a rectangle, a rounded rectangle or an oval - and shows it
`overlap` millimetres smaller on every side, so the window holds the edge of the photo;
a passe-partout under it shows the photo through a smaller window of the same shape and
reads as a border around it; one or two spacers hold the photo at the depth of the sheet
with a pocket it slides into from the top; and the back is plain sheet with a keyhole to
hang the frame on and a fold-out stand to put it on a shelf. Every plate has the same
outer outline and the same two alignment holes in the border of the two bottom corners,
so a toothpick or a 3 mm dowel through them holds the stack in register while the glue
sets, and the photo lies in the pocket of the spacer, centred behind the window.

Everything is in millimetres, Y up, and every plate is built with its bottom-left at the
origin: `frame` gives the plates of one frame - the cut loops, the open paths of the
stand and the slits of its living hinge - and `layout` lays them out side by side for the
worksheet. No Qt in this file: the dialog and the command are in `sheet_dialogs` and
`window_sheet`.
"""
from __future__ import annotations

import math

import numpy as np

from . import boxgen, name_list
from .i18n import tr
from .vector2d import polygon_area

#: the photo sizes the dialog offers, in the order of its combo: key -> (label, w, h) in mm
PHOTOS = {"10x15": (tr("10 x 15 cm"), 100.0, 150.0),
          "13x18": (tr("13 x 18 cm"), 130.0, 180.0),
          "15x20": (tr("15 x 20 cm"), 150.0, 200.0),
          "a5": (tr("A5"), 148.0, 210.0),
          "20x30": (tr("20 x 30 cm"), 200.0, 300.0),
          "a4": (tr("A4"), 210.0, 297.0),
          "custom": (tr("Custom"), 0.0, 0.0)}
#: the windows of a frame: square corners, corners of a radius, or an ellipse
WINDOWS = ("rect", "rounded", "oval")
#: mm, the smallest and the largest side of a photo
PHOTO_MIN, PHOTO_MAX = 40.0, 600.0
#: mm, the border around the window, the smallest and the largest
BORDER_MIN, BORDER_MAX = 8.0, 150.0
#: mm, how far the photo runs under the edge of the window: the window shows it less
OVERLAP_MIN, OVERLAP_MAX = 1.0, 15.0
#: mm, the widest passe-partout
MAT_MAX = 80.0
#: mm, the thinnest and the thickest sheet a frame is cut from
T_MIN, T_MAX = 1.0, 10.0
#: mm, the largest frame on a side
FRAME_MAX = 1200.0
#: mm, the radius of the corners of every plate of the stack
CORNER = 2.0
#: mm, the diameter of the alignment holes and the wood they keep all round
PIN_D, PIN_ROOM = 3.0, 3.0
#: mm, the play the pocket of the spacer gives the photo, and the wood the spacer keeps
#: beside the pocket
PLAY, POCKET_ROOM = 1.0, 3.0
#: mm, the gap between two plates laid out side by side
GAP = 5.0
#: mm, the keyhole hanger of the back: the circle, the slot and how far below the top
KEY_D, KEY_SLOT, KEY_LEN, KEY_BELOW = 9.0, 4.5, 10.0, 25.0
#: the fold-out stand: the width and the length of the tongue as a part of the back, the
#: height its lower end stands at, the wood it keeps to the edge of the back
STAND_W, STAND_L, STAND_LOW, STAND_EDGE = 0.25, 0.55, 0.12, 5.0
#: mm, the living hinge across the root of the stand: the height of the strip, the
#: bridges between the slits, their pitch and the margin they keep to the sides
HINGE, HINGE_GAP, HINGE_PITCH, HINGE_MARGIN = 8.0, 3.0, 2.0, 2.0
#: the slits of the hinge are this part of the width of the tongue long
HINGE_SLIT = 0.3
#: the pieces one rounded corner of a plate is drawn with
CORNER_SEGMENTS = 8
#: the pieces the rounded end of the stand is drawn with: one more than a whole number of
#: steps over a half turn, so its lowest point is exactly on the middle
ARC_SEGMENTS = 33


# --------------------------------------------------------------------------
#  helpers
# --------------------------------------------------------------------------

def photo_size(key, w=0.0, h=0.0) -> tuple:
    """(w, h) of a photo of the combo entry `key`: the size of the preset, or the two
    numbers of the Custom entry - and of an entry that is not there any more."""
    key = str(key or "10x15")
    if key == "custom" or key not in PHOTOS:
        return (float(w), float(h))
    return (PHOTOS[key][1], PHOTOS[key][2])


def _photo_size(photo, landscape) -> tuple:
    """(w, h) of the photo: as given, or turned when the frame is landscape. The photo is
    a print, so portrait - the taller side up - is the normal way round."""
    try:
        pw, ph = float(photo[0]), float(photo[1])
    except (TypeError, ValueError, IndexError):
        raise ValueError(tr("A photo has a width and a height.")) from None
    for side in (pw, ph):
        if not PHOTO_MIN <= side <= PHOTO_MAX:
            raise ValueError(tr("A photo is between {lo:g} and {hi:g} mm on a side.")
                             .format(lo=PHOTO_MIN, hi=PHOTO_MAX))
    return (ph, pw) if landscape else (pw, ph)


def _rect(w, h, at=(0.0, 0.0)) -> np.ndarray:
    """A rectangle w x h centred on `at`, counter-clockwise."""
    x, y = float(at[0]), float(at[1])
    return np.array([[x - 0.5 * w, y - 0.5 * h], [x + 0.5 * w, y - 0.5 * h],
                     [x + 0.5 * w, y + 0.5 * h], [x - 0.5 * w, y + 0.5 * h]], dtype=float)


def _circle(d, at=(0.0, 0.0)) -> np.ndarray:
    """A circle of diameter `d` around `at`, counter-clockwise."""
    r = 0.5 * float(d)
    t = np.linspace(0.0, 2.0 * math.pi, name_list.SEGMENTS, endpoint=False)
    return np.column_stack([float(at[0]) + r * np.cos(t), float(at[1]) + r * np.sin(t)])


def _hole(loop) -> np.ndarray:
    """The loop the other way round, so a hole of a plate runs clockwise and its area is
    negative: the even-odd rule does not care, but a reader of the loops does."""
    p = np.asarray(loop, dtype=float)
    return np.ascontiguousarray(p[::-1]) if polygon_area(p) > 0.0 else p


def _rounded(w, h, r, at=(0.0, 0.0)) -> np.ndarray:
    """A rectangle w x h with corners of `r`, counter-clockwise, its four straight edges
    exactly axis aligned.

    The corners run from 0 to 90 degrees in steps, both ends included, so the top edge
    really is horizontal: the outline of `name_list` stops a corner a step short of the
    next one and its top edge tilts a hair over the width, which does not matter for a
    tag but does when a notch is cut into that edge.
    """
    w, h, r = float(w), float(h), float(r)
    x0, y0, x1, y1 = -0.5 * w, -0.5 * h, 0.5 * w, 0.5 * h
    r = max(0.0, min(r, 0.5 * min(w, h)))
    if r <= 1e-9:
        return _rect(w, h, at)
    pts = []
    for cx, cy, a0 in ((x1 - r, y1 - r, 0.0), (x0 + r, y1 - r, 90.0),
                       (x0 + r, y0 + r, 180.0), (x1 - r, y0 + r, 270.0)):
        for a in np.linspace(a0, a0 + 90.0, CORNER_SEGMENTS + 1):
            rad = np.deg2rad(float(a))
            pts.append((cx + r * np.cos(rad), cy + r * np.sin(rad)))
    return np.ascontiguousarray(np.asarray(pts, dtype=float) + np.asarray(at, dtype=float))


def _window(kind, w, h, radius, at) -> np.ndarray:
    """The window of a plate, a closed loop centred on `at`: square corners, corners of
    `radius` or an ellipse in the box of the window."""
    kind = str(kind or "rect")
    if kind == "rect":
        return _rect(w, h, at)
    if kind == "oval":
        return name_list.outline("ellipse", w, h) + np.asarray(at, dtype=float)
    if kind == "rounded":
        return _rounded(w, h, radius, at)
    raise ValueError(tr("The window of a frame is a rectangle, rounded or oval."))


def _outline(w, h) -> np.ndarray:
    """The outer outline of every plate: a rectangle w x h with the corners of `CORNER`,
    its bottom-left at the origin."""
    return _rounded(w, h, CORNER, (0.5 * w, 0.5 * h))


def _notch_top(loop, x0, x1, floor) -> np.ndarray:
    """The closed loop `loop` with a notch cut into its top edge between x0 and x1 down to
    `floor`, so the notch is open at the top: the top edge stops at the notch and starts
    again on the other side of it."""
    p = np.asarray(loop, dtype=float)
    top = float(p[:, 1].max())
    out = []
    for i in range(len(p)):
        a, b = p[i], p[(i + 1) % len(p)]
        if abs(a[1] - top) < 1e-9 and abs(b[1] - top) < 1e-9:
            # the straight part of the top edge, walked from the right to the left
            out.append((float(x1), top))
            out.append((float(x1), float(floor)))
            out.append((float(x0), float(floor)))
            out.append((float(x0), top))
            continue
        out.append((float(a[0]), float(a[1])))
    return np.ascontiguousarray(out, dtype=float)


def _keyhole(at, d=KEY_D, slot=KEY_SLOT, length=KEY_LEN) -> np.ndarray:
    """The keyhole-shaped hanger, a hole: a circle of `d` with a slot of `slot` going up
    by `length` from its centre, as one closed loop. The screw head goes through the
    circle and the frame slides down, so the head ends up behind the slot."""
    x, y = float(at[0]), float(at[1])
    rh, hw = 0.5 * float(d), 0.5 * float(slot)
    y_top = y + float(length)                       # the top of the slot
    y_join = y + math.sqrt(rh * rh - hw * hw)       # where the slot meets the circle
    a = math.asin(hw / rh)
    t = np.linspace(0.5 * math.pi + a, 2.5 * math.pi - a, 4 * ARC_SEGMENTS)
    pts = np.vstack([[[x - hw, y_top], [x - hw, y_join]],
                     np.column_stack([x + rh * np.cos(t), y + rh * np.sin(t)]),
                     [[x + hw, y_join], [x + hw, y_top]]])
    return _hole(pts)


def _tongue(x0, x1, y_root, length) -> np.ndarray:
    """The fold-out stand as an open path: down the left side of the tongue, around its
    rounded end and up the right side to the root. The root itself is not cut - the
    living hinge across it holds the tongue - so the path stays open."""
    r = 0.5 * (float(x1) - float(x0))
    cx = 0.5 * (float(x0) + float(x1))
    cy = float(y_root) - float(length) + r
    t = np.linspace(math.pi, 2.0 * math.pi, ARC_SEGMENTS)
    arc = np.column_stack([cx + r * np.cos(t), cy + r * np.sin(t)])
    pts = np.vstack([[[float(x0), float(y_root)]], arc, [[float(x1), float(y_root)]]])
    return np.ascontiguousarray(pts, dtype=float)


def _hinge(x0, x1, y_root) -> list:
    """The slits of the living hinge across the root of the stand: a strip `HINGE` high
    over the root line, in which `boxgen.living_hinge` cuts a field of slits along the
    root, so the tongue bends out while the bridges hold it."""
    return [np.asarray(s, dtype=float) for s in
            boxgen.living_hinge(float(x0), float(y_root) - 0.5 * HINGE,
                                float(x1), float(y_root) + 0.5 * HINGE,
                                slit=max(4.0, HINGE_SLIT * (float(x1) - float(x0))),
                                gap=HINGE_GAP, pitch=HINGE_PITCH, margin=HINGE_MARGIN,
                                vertical=False)]


def _pin_holes(w, h, border, pocket_side=None) -> list:
    """The two alignment holes of a frame, as holes, or nothing when they do not fit.

    They stand at the middle of the border in the two bottom corners, at the same place in
    every plate of the stack: a toothpick or a dowel through them lines the plates up
    while the glue sets. A hole keeps `PIN_ROOM` of wood all round, so a border too narrow
    for it gets no holes, and they stay clear of the pocket of the spacer by the same.
    """
    if border < PIN_D + 2.0 * PIN_ROOM:
        return []
    if pocket_side is not None and pocket_side < 0.5 * border + 0.5 * PIN_D + PIN_ROOM:
        return []
    return [_hole(_circle(PIN_D, (x, 0.5 * border))) for x in (0.5 * border,
                                                               w - 0.5 * border)]


def _plate(name, cut, outer, size, open_paths=(), slits=()) -> dict:
    """One plate of the stack: its name, the loops to cut, the open paths, the slits of a
    living hinge, the outer outline it shares with the other plates and its size."""
    return {"name": name,
            "cut": [np.ascontiguousarray(q, dtype=float) for q in cut],
            "open": [np.ascontiguousarray(q, dtype=float) for q in open_paths],
            "slits": [np.ascontiguousarray(q, dtype=float) for q in slits],
            "outer": np.ascontiguousarray(outer, dtype=float), "size": (float(size[0]),
                                                                        float(size[1]))}


# --------------------------------------------------------------------------
#  the frame
# --------------------------------------------------------------------------

def frame(photo=(100.0, 150.0), border=25.0, window="rect", radius=6.0, mat=0.0,
          landscape=False, t=3.0, spacers=1, stand=True, hanger=True, overlap=4.0,
          pins=True) -> dict:
    """The plates of a picture frame, top first: the front, the passe-partout (only with
    a mat), the spacers and the back.

    `photo` is (w, h) of the print, turned when `landscape`; the window shows it less
    `overlap` on every side, so it holds the edge of the photo. With `mat` > 0 there is a
    passe-partout whose window is the photo less `overlap` and whose window the front
    grows by `mat`, so the mat reads as a border around the photo. The outer size is the
    window of the front plus twice the border. The spacer holds the photo with `PLAY` of
    play in a pocket open at the top, so the photo slides in from above and rests in it,
    and the back is plain sheet with a keyhole hanger `KEY_BELOW` below the top and a
    fold-out stand cut in its lower middle. Two alignment holes go in the border of the
    bottom corners of every plate, at the same place in all of them. `t` is the thickness
    of the sheet: the outlines do not change with it, it is the height the stack is glued
    up at.

    Every plate has its bottom-left at the origin. The result carries the plates - name,
    the loops to cut, the open paths, the slits, the outer outline and the size - the
    outer size, the window of the front, the window of the mat and the `stack`, the plates
    at the place they glue up, for a preview.
    """
    pw, ph = _photo_size(photo, landscape)
    border = float(border)
    if border < BORDER_MIN:
        raise ValueError(tr("The border of a frame is at least {lo:g} mm.")
                         .format(lo=BORDER_MIN))
    overlap = float(overlap)
    if not OVERLAP_MIN <= overlap <= OVERLAP_MAX:
        raise ValueError(tr("The photo runs {lo:g} to {hi:g} mm under the edge of the "
                            "window.").format(lo=OVERLAP_MIN, hi=OVERLAP_MAX))
    mat = float(mat)
    if not 0.0 <= mat <= MAT_MAX:
        raise ValueError(tr("A passe-partout is between 0 and {hi:g} mm.")
                         .format(hi=MAT_MAX))
    t = float(t)
    if not T_MIN <= t <= T_MAX:
        raise ValueError(tr("A sheet is between {lo:g} and {hi:g} mm thick.")
                         .format(lo=T_MIN, hi=T_MAX))
    spacers = int(spacers)
    if spacers not in (1, 2):
        raise ValueError(tr("A frame has one or two spacers."))
    kind = str(window or "rect")
    if kind not in WINDOWS:
        raise ValueError(tr("The window of a frame is a rectangle, rounded or oval."))
    # the window of the passe-partout, and the one of the front grown by the mat
    win_w, win_h = pw - 2.0 * overlap, ph - 2.0 * overlap
    fw, fh = win_w + 2.0 * mat, win_h + 2.0 * mat
    radius = float(radius)
    short = min(win_w, win_h) if mat > 0.0 else min(fw, fh)
    if kind == "rounded" and radius > 0.5 * short + 1e-9:
        raise ValueError(tr("The corners of a rounded window are at most {r} mm, half of "
                            "the short side of the window.").format(r=f"{0.5 * short:g}"))
    w, h = fw + 2.0 * border, fh + 2.0 * border
    if w > FRAME_MAX or h > FRAME_MAX:
        raise ValueError(tr("A frame is at most {max:g} mm on a side.")
                         .format(max=FRAME_MAX))
    # the pocket of the spacer: the photo with its play, centred, open at the top
    pocket_w, pocket_h = pw + PLAY, ph + PLAY
    side = 0.5 * (w - pocket_w)
    if side < POCKET_ROOM:
        raise ValueError(tr("A border of {border} mm is too narrow for a photo of "
                            "{pw} mm: the spacer has no room for it.").format(
                                border=f"{border:g}", pw=f"{pw:g}"))
    outer = _outline(w, h)
    centre = np.array([0.5 * w, 0.5 * h], dtype=float)
    holes = _pin_holes(w, h, border, side) if pins else []
    plates = [_plate(tr("Front plate"), [outer, _hole(_window(kind, fw, fh, radius, centre))]
                     + holes, outer, (w, h))]
    if mat > 0.0:
        plates.append(_plate(tr("Mat"),
                             [outer, _hole(_window(kind, win_w, win_h, radius, centre))]
                             + holes, outer, (w, h)))
    for _ in range(spacers):
        notch = _notch_top(outer, side, w - side, 0.5 * (h - pocket_h))
        plates.append(_plate(tr("Spacer"), [notch] + holes, outer, (w, h)))
    cut = [outer]
    if hanger:
        cut.append(_keyhole([0.5 * w, h - KEY_BELOW]))
    open_paths, slits = [], []
    if stand:
        tw, tl = STAND_W * w, STAND_L * h
        x0, x1 = 0.5 * (w - tw), 0.5 * (w + tw)
        y_low = STAND_LOW * h
        y_root = y_low + tl
        top = h - (KEY_BELOW + 0.5 * KEY_D + STAND_EDGE if hanger else STAND_EDGE)
        if y_low < STAND_EDGE or y_root + 0.5 * HINGE > top:
            raise ValueError(tr("The fold-out stand does not fit in the back of a frame of "
                                "{w} x {h} mm.").format(w=f"{w:g}", h=f"{h:g}"))
        open_paths.append(_tongue(x0, x1, y_root, tl))
        slits = _hinge(x0, x1, y_root)
    plates.append(_plate(tr("Back plate"), cut + holes, outer, (w, h), open_paths, slits))
    return {"plates": plates, "size": (float(w), float(h)), "window": (float(fw), float(fh)),
            "mat_window": (float(win_w), float(win_h)) if mat > 0.0 else None,
            "photo": (float(pw), float(ph)), "stack": plates}


def layout(made, gap=5.0) -> dict:
    """The plates of a frame side by side, left to right, on one bottom line.

    Every plate stands on the bottom line `gap` millimetres clear of the plate before it,
    the way the plates of a layered sign do; the result carries the laid-out plates with
    the offset they were moved by, the loops to cut, the open paths of the stand, the
    slits of the living hinge, and the size of the whole row.
    """
    gap = max(0.0, float(gap))
    plates, cut, opened, slits, x = [], [], [], [], 0.0
    for plate in made["plates"]:
        move = np.array([x, 0.0], dtype=float)
        plates.append({"name": plate["name"],
                       "cut": [np.ascontiguousarray(np.asarray(q, dtype=float) + move)
                               for q in plate["cut"]],
                       "open": [np.ascontiguousarray(np.asarray(q, dtype=float) + move)
                                for q in plate["open"]],
                       "slits": [np.ascontiguousarray(np.asarray(q, dtype=float) + move)
                                 for q in plate["slits"]],
                       "offset": (float(x), 0.0), "size": plate["size"]})
        cut.extend(plates[-1]["cut"])
        opened.extend(plates[-1]["open"])
        slits.extend(plates[-1]["slits"])
        x += plate["size"][0] + gap
    return {"plates": plates, "cut": cut, "open": opened, "slits": slits,
            "size": (float(x - gap if plates else 0.0),
                     float(max((p["size"][1] for p in plates), default=0.0)))}