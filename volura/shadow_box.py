"""Shadow boxes: a layered scene in depth for the laser, one sheet of plywood.

A shadow box is a stack of flat plates cut from the same sheet. The back is plain sheet
with a keyhole to hang it on and a slot for the cable of an LED strip; in front of it stand
3 to 8 scene plates, each a silhouette layer - rolling hills, jagged mountains, a forest of
fir trees, a city skyline, rolling waves - that gets lower and more detailed towards the
front, so the scene reads as a landscape with depth; and the front is the frame with the
window that shows the scene. Spacer frames, the frame outline less the window, stand
between the scene plates and hold them apart; every plate has the same outer rectangle and
the same two alignment holes in the border of the two bottom corners, so a toothpick or a
3 mm dowel through them holds the stack in register while the glue sets.

The window - the scene area - is `border` millimetres in from the left and right of the
plates and stands on their bottom edge: the scene plate is the area under its silhouette
plus a frame strip of `border` along its left, right and top edges, so every plate is the
same rectangle, stays one piece and stays in register, and the sky above the silhouette is
the only thing cut away. The silhouettes are clamped so the wood under them is at least
3 mm high everywhere and every cut-out is at least 2 mm wide: nothing falls apart and no
sliver survives the laser.

Everything is in millimetres, Y up, and every plate is built with its bottom-left at the
origin: `shadow_box` gives the plates of one box - the cut loops - and `layout` lays them
out side by side for the worksheet. No Qt in this file: the dialog and the command are in
`sheet_dialogs` and `window_sheet`.
"""
from __future__ import annotations

import math
import random

import numpy as np

from .i18n import tr
from .vector2d import polygon_area

#: the scenes a box can be: the generator of every layer and their order in the mix
SCENES = ("hills", "mountains", "forest", "skyline", "waves", "mixed")
#: mm, the window of a box is between these and these on a side
W_MIN, W_MAX = 60.0, 600.0
#: the number of scene plates a box may have
LAYERS_MIN, LAYERS_MAX = 3, 8
#: mm, the thinnest and the thickest sheet a box is cut from
T_MIN, T_MAX = 1.0, 6.0
#: mm, the border around the scene, the smallest and the largest
BORDER_MIN, BORDER_MAX = 6.0, 40.0
#: the spacers between two scene plates, the smallest and the largest
SPACERS_MIN, SPACERS_MAX = 0, 3
#: mm, the diameter of the alignment holes: a toothpick or a small dowel
PIN_D = 3.0
#: mm, the rounding of the corners of the window of the front frame and the spacers
WINDOW_R = 3.0
#: mm, the keyhole hanger of the back: the circle, the slot and how far below the top
KEY_D, KEY_SLOT, KEY_LEN, KEY_BELOW = 9.0, 4.5, 10.0, 25.0
#: mm, the slot for the cable of an LED strip at the bottom of the back: its width and
#: its length, and how far above the bottom its middle stands
LED_W, LED_L, LED_Y = 6.0, 24.0, 10.0
#: mm, the windows of the tallest buildings of a skyline: their side, the wood they keep
#: to the sides of their building and to the roof, and the step between two of them
WIN_D, WIN_ROOM, WIN_PITCH = 3.0, 3.0, 6.0
#: mm, the wood a silhouette keeps below itself: the sky above stays at least this deep
WOOD_MIN, SKY_MIN = 3.0, 2.0
#: mm, a sliver narrower than this is a defect, not a scene
SLIVER = 1.5
#: the gap between two plates laid out side by side
GAP = 5.0
#: the pieces one rounded corner of the window is drawn with
CORNER_SEGMENTS = 8


# --------------------------------------------------------------------------
#  helpers
# --------------------------------------------------------------------------

def _grid(w):
    """The x of the samples a silhouette is drawn on: one per millimetre, at least 33."""
    n = max(33, int(round(float(w))) + 1)
    return np.linspace(0.0, float(w), n)


def _sil(xs, ys) -> np.ndarray:
    """A silhouette as a polyline across the window, (x, y) pairs, left to right."""
    return np.ascontiguousarray(np.column_stack([np.asarray(xs, dtype=float),
                                                 np.asarray(ys, dtype=float)]))


def _hole(loop) -> np.ndarray:
    """The loop the other way round, so a hole of a plate runs clockwise and its area is
    negative: the even-odd rule does not care, but a reader of the loops does."""
    p = np.asarray(loop, dtype=float)
    return np.ascontiguousarray(p[::-1]) if polygon_area(p) > 0.0 else p


def _rect(w, h) -> np.ndarray:
    """A rectangle w x h with its bottom-left at the origin, counter-clockwise."""
    return np.ascontiguousarray(np.array([[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]]))


def _circle(d, at) -> np.ndarray:
    """A circle of diameter `d` around `at`, 32 steps around."""
    r = 0.5 * float(d)
    t = np.linspace(0.0, 2.0 * math.pi, 32, endpoint=False)
    return np.column_stack([at[0] + r * np.cos(t), at[1] + r * np.sin(t)])


def _stadium(length, width, at) -> np.ndarray:
    """A slot of `length` by `width` with round ends around `at`, counter-clockwise."""
    r = 0.5 * float(width)
    half = 0.5 * (float(length) - float(width))
    t = np.linspace(-0.5 * math.pi, 0.5 * math.pi, 17)
    right = np.column_stack([at[0] + half + r * np.cos(t), at[1] + r * np.sin(t)])
    t = np.linspace(0.5 * math.pi, 1.5 * math.pi, 17)
    left = np.column_stack([at[0] - half + r * np.cos(t), at[1] + r * np.sin(t)])
    return np.ascontiguousarray(np.vstack([right, left]))


def _keyhole(at, d=KEY_D, slot=KEY_SLOT, length=KEY_LEN) -> np.ndarray:
    """The keyhole-shaped hanger, a hole: a circle of `d` with a slot of `slot` going up
    by `length` from its centre, as one closed loop. The screw head goes through the
    circle and the box slides down, so the head ends up behind the slot."""
    x, y = float(at[0]), float(at[1])
    rh, hw = 0.5 * float(d), 0.5 * float(slot)
    y_top = y + float(length)
    y_join = y + math.sqrt(rh * rh - hw * hw)
    a = math.asin(hw / rh)
    t = np.linspace(0.5 * math.pi + a, 2.5 * math.pi - a, 4 * 33)
    pts = np.vstack([[[x - hw, y_top], [x - hw, y_join]],
                     np.column_stack([x + rh * np.cos(t), y + rh * np.sin(t)]),
                     [[x + hw, y_join], [x + hw, y_top]]])
    return _hole(pts)


def _frame(w, h, border, radius=WINDOW_R) -> np.ndarray:
    """The front frame or a spacer: the outer rectangle less the window, as one loop.

    The window stands on the bottom edge of the plate and reaches `border` in from its
    sides, so the frame is a U: the two top corners of the window are rounded `radius`,
    the window is open at the bottom and the plate stays one piece.
    """
    w, h, border, r = float(w), float(h), float(border), float(radius)
    big_w, big_h = w + 2.0 * border, h + border
    r = max(0.0, min(r, 0.5 * min(w, h)))
    pts = [[0.0, 0.0], [border, 0.0], [border, h - r]]
    for a in np.linspace(math.pi, 0.5 * math.pi, CORNER_SEGMENTS + 1):
        pts.append([border + r + r * math.cos(a), h - r + r * math.sin(a)])
    for a in np.linspace(0.5 * math.pi, 0.0, CORNER_SEGMENTS + 1):
        pts.append([border + w - r + r * math.cos(a), h - r + r * math.sin(a)])
    pts += [[border + w, 0.0], [big_w, 0.0], [big_w, big_h], [0.0, big_h]]
    loop = np.ascontiguousarray(pts, dtype=float)
    return loop if polygon_area(loop) > 0.0 else np.ascontiguousarray(loop[::-1])


def _pin_holes(w, border) -> list:
    """The two alignment holes of a plate: 3 mm holes in the middle of the border in the
    two bottom corners, at the same place in every plate of the stack."""
    return [_hole(_circle(PIN_D, (x, 0.5 * border))) for x in (0.5 * border,
                                                                float(w) - 0.5 * border)]


def _plate(name, cut, size) -> dict:
    """One plate of the box: its name, the loops to cut and its size."""
    return {"name": name,
            "cut": [np.ascontiguousarray(q, dtype=float) for q in cut],
            "size": (float(size[0]), float(size[1]))}


def _clamp(ys, h):
    """The heights of a silhouette, kept so the wood under it is at least `WOOD_MIN` high
    and the sky above at least `SKY_MIN` deep."""
    return np.clip(np.asarray(ys, dtype=float), WOOD_MIN, float(h) - SKY_MIN)


# --------------------------------------------------------------------------
#  the scenes: the top silhouette of one layer, across the window
# --------------------------------------------------------------------------

def hills(w, base, amp, rng) -> np.ndarray:
    """Rolling hills: a smooth sum of two or three sines with random phases."""
    xs = _grid(w)
    n = rng.randint(2, 3)
    total = np.zeros_like(xs)
    for _ in range(n):
        cycles = rng.randint(1, 3)
        weight = rng.uniform(0.4, 1.0)
        phase = rng.uniform(0.0, 2.0 * math.pi)
        total += weight * np.sin(2.0 * math.pi * cycles * xs / float(w) + phase)
    total /= max(1e-9, float(np.abs(total).max()))
    return _sil(xs, base + amp * total)


def mountains(w, base, amp, rng) -> np.ndarray:
    """Jagged peaks: midpoint displacement, five levels of it."""
    xs = _grid(w)
    peaks = np.zeros(2 ** 5 + 1)
    disp = 0.6 * float(amp)
    for _ in range(5):
        for i in range(1, len(peaks), 2):
            peaks[i] = 0.5 * (peaks[i - 1] + peaks[i + 1]) + rng.uniform(-disp, disp)
        disp *= 0.55
    ys = np.interp(xs, np.linspace(0.0, float(w), len(peaks)), peaks) + float(base)
    return _sil(xs, ys)


def forest(w, base, amp, rng) -> np.ndarray:
    """A forest of fir trees: a ground line with trees of stacked triangles of random
    heights standing on it."""
    xs = _grid(w)
    ys = np.full_like(xs, float(base))
    x = rng.uniform(0.0, 0.4) * float(amp)
    while x < float(w):
        half = amp * rng.uniform(0.20, 0.32)          # the half width of a tree
        high = amp * rng.uniform(0.5, 1.0)            # its height above the ground
        tiers = rng.randint(2, 3)
        centre = x + half
        for k in range(tiers):
            y0 = base + high * (0.75 * k / tiers)
            y1 = y0 + high * (1.15 / tiers)
            reach = half * (1.0 - 0.25 * k)
            span = np.abs(xs - centre) <= reach
            ys[span] = np.maximum(ys[span],
                                  y0 + (y1 - y0) * (1.0 - np.abs(xs[span] - centre) / reach))
        x += 2.0 * half + amp * rng.uniform(0.4, 1.1)
    return _sil(xs, ys)


def _build_skyline(w, base, amp, rng):
    """The buildings of a city skyline: the silhouette and the buildings themselves,
    rectangular ones of random widths and heights, some with a roof peak."""
    xs = _grid(w)
    ys = np.full_like(xs, float(base))
    buildings = []
    x = 0.0
    while x < float(w):
        wide = w * rng.uniform(0.06, 0.15)
        high = amp * rng.uniform(0.35, 1.0)
        peak = rng.random() < 0.4
        x1 = min(x + wide, w)
        top = base + high
        if x1 > x:
            span = (xs >= x) & (xs <= x1)
            if peak:
                mid = 0.5 * (x + x1)
                prof = np.where(xs <= mid,
                                top + (xs - x) / max(1e-9, mid - x) * (0.3 * high),
                                top + (x1 - xs) / max(1e-9, x1 - mid) * (0.3 * high))
            else:
                prof = np.full_like(xs, top)
            ys[span] = prof[span]
            buildings.append((x, x1, top))
        x = x1 + rng.uniform(1.5, 4.0)
    return _sil(xs, ys), buildings


def skyline(w, base, amp, rng) -> np.ndarray:
    """A city skyline: rectangular buildings of random widths and heights, some with a
    roof peak, small square windows cut out of the tallest of them."""
    return _build_skyline(w, base, amp, rng)[0]


def waves(w, base, amp, rng) -> np.ndarray:
    """Rolling waves with curled crests: a sine with sharpened tops."""
    xs = _grid(w)
    phase = rng.uniform(0.0, 2.0 * math.pi)
    cycles = rng.randint(1, 2)
    s = np.sin(2.0 * math.pi * cycles * xs / float(w) + phase)
    s += rng.uniform(0.2, 0.5) * np.sin(2.0 * math.pi * 2.0 * cycles * xs / float(w)
                                        + rng.uniform(0.0, 2.0 * math.pi))
    s += 0.35 * np.maximum(s, 0.0) ** 2               # the crests curl and sharpen
    s /= max(1e-9, float(np.abs(s).max()))
    return _sil(xs, base + amp * s)


#: the scene of every layer of a mixed box, back to front: mountains at the back,
#: hills in the middle and forest in front
MIXED_BACK, MIXED_MIDDLE, MIXED_FRONT = "mountains", "hills", "forest"


def _scene_of(mixed, index, count) -> str:
    """The scene of layer `index` of `count` in a mixed box."""
    if index < count / 3.0:
        return MIXED_BACK
    if index < 2.0 * count / 3.0:
        return MIXED_MIDDLE
    return MIXED_FRONT


def _silhouette(scene, w, h, base, amp, rng):
    """The silhouette of one layer of the scene `scene`, and for a skyline the buildings
    the windows are cut out of: (the silhouette, the buildings or None)."""
    if scene == "hills":
        return hills(w, base, amp, rng), None
    if scene == "mountains":
        return mountains(w, base, amp, rng), None
    if scene == "forest":
        return forest(w, base, amp, rng), None
    if scene == "waves":
        return waves(w, base, amp, rng), None
    if scene == "skyline":
        return _build_skyline(w, base, amp, rng)
    raise ValueError(tr("The scene is hills, mountains, forest, skyline, waves or mixed."))


def _windows(buildings, w, base, border) -> list:
    """The square windows cut out of the tallest buildings: a grid of small squares in
    every building that stands at least two thirds as high as the tallest one, each with
    `WIN_ROOM` of wood to the sides of its building and to the roof."""
    if not buildings:
        return []
    top = max(b[2] for b in buildings)
    out = []
    for x0, x1, roof in buildings:
        if roof < base + 0.65 * (top - base):
            continue
        x = x0 + WIN_ROOM
        while x + WIN_D <= x1 - WIN_ROOM:
            y = roof - WIN_ROOM - WIN_D
            while y >= base + WIN_ROOM:
                out.append(_hole(_rect(WIN_D, WIN_D) + np.array([border + x, y])))
                y -= WIN_PITCH
            x += WIN_PITCH
    return out


def _sky(sil, border, h) -> np.ndarray:
    """The sky of one layer as a hole: the region above the silhouette and below the top
    of the window, clockwise so its area is negative."""
    top = float(h)
    xs = border + sil[:, 0]
    ys = sil[:, 1]
    pts = np.vstack([[[xs[0], top], [xs[-1], top], [xs[-1], ys[-1]]],
                     np.column_stack([xs[::-1], ys[::-1]])])
    return _hole(pts)


# --------------------------------------------------------------------------
#  the box
# --------------------------------------------------------------------------

def shadow_box(w=180.0, h=130.0, layers=5, scene="hills", seed=1, t=3.0, border=12.0,
               spacing=2, depth_light=True, back_led=True, pins=True) -> dict:
    """The plates of a shadow box, back to front: the back, the scene plates from the
    back to the front, a spacer frame between every two of them and the front frame.

    The window - the scene area - is `w` by `h`; the outer rectangle of every plate is
    the window plus the border on its left, right and top. The scene plates go from high
    and faint at the back (a base of 0.75 h and an amplitude of 0.12 h) to low and bold
    at the front (a base of 0.25 h and an amplitude of 0.2 h); "mixed" is mountains at
    the back, hills in the middle and forest in front. `spacing` spacer frames - the
    frame outline less the window - stand between every two scene plates. With `pins`
    every plate carries two 3 mm alignment holes in the border of its bottom corners;
    with `back_led` the back carries a 6 mm slot at the bottom for the cable of an LED
    strip. `depth_light` is kept for the preview: the scene reads lightest at the back
    and darkest in front. `t` is the thickness of the sheet: the outlines do not change
    with it, it is the height the stack is glued up at.

    Every plate has its bottom-left at the origin. The result carries the plates - name
    and the loops to cut - the `stack`, the plates front to back at the place they glue
    up for a preview, the outer size, the window and the `depth` of the glued-up box.
    """
    w, h = float(w), float(h)
    if not W_MIN <= w <= W_MAX or not W_MIN <= h <= W_MAX:
        raise ValueError(tr("The window of a shadow box is between {lo:g} and {hi:g} mm "
                            "on a side.").format(lo=W_MIN, hi=W_MAX))
    layers = int(layers)
    if not LAYERS_MIN <= layers <= LAYERS_MAX:
        raise ValueError(tr("A shadow box has 3 to 8 scene plates."))
    t = float(t)
    if not T_MIN <= t <= T_MAX:
        raise ValueError(tr("A sheet is between {lo:g} and {hi:g} mm thick.")
                         .format(lo=T_MIN, hi=T_MAX))
    border = float(border)
    if not BORDER_MIN <= border <= BORDER_MAX:
        raise ValueError(tr("The border of a shadow box is between {lo:g} and {hi:g} mm.")
                         .format(lo=BORDER_MIN, hi=BORDER_MAX))
    spacing = int(spacing)
    if not SPACERS_MIN <= spacing <= SPACERS_MAX:
        raise ValueError(tr("A shadow box has 0 to 3 spacers between the layers."))
    scene = str(scene or "hills")
    if scene != "mixed" and scene not in SCENES:
        raise ValueError(tr("The scene is hills, mountains, forest, skyline, waves or "
                            "mixed."))
    big_w, big_h = w + 2.0 * border, h + border
    outer = _rect(big_w, big_h)
    frame_loop = _frame(w, h, border)
    holes = _pin_holes(big_w, border) if pins else []
    rng = random.Random(int(seed))
    back = [_plate(tr("Back plate"), [outer, _keyhole([0.5 * big_w, big_h - KEY_BELOW])]
                   + ([_hole(_stadium(LED_L, LED_W, (0.5 * big_w, LED_Y)))] if back_led else [])
                   + holes, (big_w, big_h))]
    plates = list(back)
    for i in range(layers):
        frac = i / max(1, layers - 1)
        base = h * (0.75 - 0.5 * frac)
        amp = h * (0.12 + 0.08 * frac)
        kind = _scene_of(scene, i, layers) if scene == "mixed" else scene
        sil, buildings = _silhouette(kind, w, h, base, amp, rng)
        ys = _clamp(sil[:, 1], h)
        if float(ys.min()) < SLIVER or h - float(ys.max()) < SLIVER:
            raise ValueError(tr("The scene leaves a sliver narrower than {s} mm.")
                             .format(s=SLIVER))
        sil = _sil(sil[:, 0], ys)
        cut = [outer, _sky(sil, border, h)] + holes
        if kind == "skyline":
            cut += _windows(buildings, w, base, border)
        plates.append(_plate(tr("Scene plate"), cut, (big_w, big_h)))
        if spacing and i < layers - 1:
            for _ in range(spacing):
                plates.append(_plate(tr("Spacer"), [frame_loop] + holes, (big_w, big_h)))
    plates.append(_plate(tr("Front frame"), [frame_loop] + holes, (big_w, big_h)))
    return {"plates": plates, "stack": list(reversed(plates)), "size": (big_w, big_h),
            "window": (w, h), "depth": len(plates) * float(t)}


def layout(made, gap=5.0) -> dict:
    """The plates of a box side by side, left to right, on one bottom line.

    Every plate stands on the bottom line `gap` millimetres clear of the plate before it,
    the way the plates of a layered sign do; the result carries the laid-out plates with
    the offset they were moved by, the loops to cut, and the size of the whole row.
    """
    gap = max(0.0, float(gap))
    plates, cut, x = [], [], 0.0
    for plate in made["plates"]:
        move = np.array([x, 0.0], dtype=float)
        plates.append({"name": plate["name"],
                       "cut": [np.ascontiguousarray(np.asarray(q, dtype=float) + move)
                               for q in plate["cut"]],
                       "offset": (float(x), 0.0), "size": plate["size"]})
        cut.extend(plates[-1]["cut"])
        x += plate["size"][0] + gap
    return {"plates": plates, "cut": cut,
            "size": (float(x - gap if plates else 0.0),
                     float(max((p["size"][1] for p in plates), default=0.0)))}