"""Key racks: a board for the wall with hooks, a shelf for letters and keyhole hangers.

A key rack is cut flat from one sheet of the material you are working in:

* the **back board**, a rectangle with rounded corners or the outline of a house, with the
  name or the house number engraved, the slots of the joints and two keyhole hangers to
  hang it on two screws;
* the **hooks**, flat J-hooks that stand perpendicular to the board: a bar `hook_len` long
  out of the board with a rounded upturned tip, 10 mm high, and on its board end one tab
  that goes through one slot in the board and is glued - the way a bookend joins its
  upright into its foot;
* the **shelf**, a plate for the letters on two tabs through two slots in the board, and
  two triangular brackets under it with one tab of each into the board and one into the
  shelf - the way the brace of a bookend holds the corner.

Everything is millimetres, Y is up and every part is drawn with its bottom-left at the
origin, the way the rest of the worksheet works. `key_rack` makes the parts to cut, the
engraved text and the panels of the rack in 3D for a preview, and `layout` lays every
part side by side for the cut layer with the engraved text next to the board. No Qt in
this file: the letters come from `fonts` in the dialog, this module takes them through
the `letters` callable.
"""
from __future__ import annotations

import math

import manifold3d as mf
import numpy as np

from . import fonts
from .advent import HOUSE_WALL, _arc, _house, _rounded_rect
from .bookend import FIT_DEFAULT, _check_fit
from .boxgen import HoledPanel, _step_line
from .i18n import tr
from .vector2d import VPath, polygon_area

#: mm, the width of a key rack may be: outside that it is no key rack
W_MIN, W_MAX = 120.0, 800.0
#: mm, the height of a key rack
H_MIN, H_MAX = 80.0, 500.0
#: mm, the thickness of the sheet: from a thin acrylic to a board of 10 mm
T_MIN, T_MAX = 3.0, 10.0
#: mm, the thickness of the sheet a key rack is drawn at until the user says otherwise
T_DEFAULT = 4.0
#: mm, the corner radius of a rounded board
RADIUS = 10.0
#: the number of hooks may be: outside that it is no key rack
HOOKS_MIN, HOOKS_MAX = 1, 20
#: mm, the least room between two hooks on the row
HOOK_SPACING = 30.0
#: mm, the first and the last hook stand this far in from the sides of the board
HOOK_MARGIN = 20.0
#: mm, the row of hooks stands this far above the bottom edge of the board
HOOK_ROW = 25.0
#: mm, the bar of a hook stands this far out of the board at the least and at the most
HOOK_LEN_MIN, HOOK_LEN_MAX = 20.0, 80.0
HOOK_LEN_DEFAULT = 35.0
#: mm, the bar of a hook is this high and its upturned tip this far above the bar
HOOK_BAR_H = 10.0
HOOK_TIP_H = 12.0
HOOK_TIP_R = 5.0
#: mm, the tab of a hook is this high; it is as deep as the sheet
HOOK_TAB_H = 6.0
#: mm, the depth of a shelf may be
SHELF_D_MIN, SHELF_D_MAX = 30.0, 150.0
SHELF_D_DEFAULT = 50.0
#: mm, the shelf is this much narrower than the board and its top stands at this part
#: of the height of the board
SHELF_INSET = 40.0
SHELF_TOP = 0.75
#: mm, a shelf tab is this long along the back edge of the shelf, at these parts of it,
#: and never narrower than the least below: a narrow tab does not hold
SHELF_TAB_W = 25.0
SHELF_TAB_PARTS = (0.25, 0.75)
SHELF_TAB_MIN = 6.0
#: mm, the material a slot of the shelf keeps to a keyhole, and the legs of a bracket are
#: this part of the depth of the shelf
WOOD = 2.0
BRACKET_PART = 0.8
#: the tab of a bracket is this part of the leg it stands on, in the middle of the leg
BRACKET_TAB_FRAC = 0.25
#: the brackets stand at these parts of the width of the shelf; the pairs behind the
#: first are tried when a bracket would stand right behind a hook
BRACKET_PARTS = ((0.3, 0.7), (0.25, 0.75), (0.2, 0.8), (0.35, 0.65), (0.15, 0.85),
                 (0.4, 0.6))
#: mm, the keyhole hangers: a circle of `HEAD_D` with a slot of `SLOT_D` going up to
#: `SLOT_LENGTH`, 30 mm in from the sides of the board and 20 mm below the top - for a
#: house, below the eaves
KEYHOLE_HEAD_D = 9.0
KEYHOLE_SLOT_D = 4.5
KEYHOLE_SLOT_L = 10.0
KEYHOLE_IN = 30.0
KEYHOLE_BELOW = 20.0
#: the engraved text is at most this part of the height of the board, and stays this far
#: clear of every slot, keyhole and edge
TEXT_MAX_PART = 0.25
TEXT_MIN_H = 3.0
CLEAR = 3.0
#: mm, the gap between two parts laid out side by side
GAP = 5.0


def _check_size(w, h, t) -> tuple:
    """The width, the height and the thickness of a key rack, all three in range."""
    w, h, t = float(w), float(h), float(t)
    if not W_MIN <= w <= W_MAX:
        raise ValueError(tr("The width of a key rack must be between {lo} and {hi} mm.")
                         .format(lo=f"{W_MIN:g}", hi=f"{W_MAX:g}"))
    if not H_MIN <= h <= H_MAX:
        raise ValueError(tr("The height of a key rack must be between {lo} and {hi} mm.")
                         .format(lo=f"{H_MIN:g}", hi=f"{H_MAX:g}"))
    if not T_MIN <= t <= T_MAX:
        raise ValueError(tr("The sheet thickness must be between {lo} and {hi} mm.")
                         .format(lo=f"{T_MIN:g}", hi=f"{T_MAX:g}"))
    return (w, h, t)


def _check_hooks(hooks) -> int:
    """The number of hooks, in range."""
    hooks = int(hooks)
    if not HOOKS_MIN <= hooks <= HOOKS_MAX:
        raise ValueError(tr("A key rack has between {lo} and {hi} hooks.")
                         .format(lo=HOOKS_MIN, hi=HOOKS_MAX))
    return hooks


def _check_hook_len(length) -> float:
    """How far a hook stands out of the board, in range."""
    length = float(length)
    if not HOOK_LEN_MIN <= length <= HOOK_LEN_MAX:
        raise ValueError(tr("The length of a hook must be between {lo} and {hi} mm.")
                         .format(lo=f"{HOOK_LEN_MIN:g}", hi=f"{HOOK_LEN_MAX:g}"))
    return length


def _check_shelf_d(shelf_d) -> float:
    """The depth of the shelf, in range."""
    shelf_d = float(shelf_d)
    if not SHELF_D_MIN <= shelf_d <= SHELF_D_MAX:
        raise ValueError(tr("The depth of the shelf must be between {lo} and {hi} mm.")
                         .format(lo=f"{SHELF_D_MIN:g}", hi=f"{SHELF_D_MAX:g}"))
    return shelf_d


def _bbox(loops) -> tuple:
    """(low, high) of the loops."""
    pts = np.vstack([np.asarray(q, dtype=float) for q in loops])
    return pts.min(axis=0), pts.max(axis=0)


def _rect(x0, y0, x1, y1) -> np.ndarray:
    """A rectangle as a closed loop, counter-clockwise."""
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)


def _join(loops) -> np.ndarray:
    """The loops united into one closed outline: `manifold3d` does the union with the
    nonzero rule, so a tab that reaches into the part it comes out of is one piece and
    not two that only touch along a line."""
    clean = [np.ascontiguousarray(np.asarray(q, dtype=float).reshape(-1, 2))
             for q in loops if len(np.asarray(q)) >= 3 and abs(polygon_area(q)) > 1e-9]
    cs = mf.CrossSection(clean, mf.FillRule.NonZero)
    out = [np.asarray(q, dtype=float) for q in cs.to_polygons() if len(q) >= 3]
    if not out:
        raise ValueError(tr("A part of the key rack came out empty: the outline could not "
                            "be joined."))
    return np.ascontiguousarray(max(out, key=lambda q: abs(polygon_area(q))), dtype=float)


def _board_outline(w, h, shape) -> np.ndarray:
    """The outline of the back board, the bottom-left at the origin: "rounded" a
    rectangle `w` x `h` with corners of 10 mm, "house" a house front with a pitched roof
    and a rounded peak."""
    shape = str(shape or "rounded").strip().lower()
    if shape == "rounded":
        return _rounded_rect(float(w), float(h), RADIUS)
    if shape == "house":
        return _house(float(w), float(h))
    raise ValueError(tr("A key rack is a rounded board or a house: choose one of the two."))


def _hook_positions(w, n) -> list:
    """The centres of the row of hooks, evenly spaced and at least `HOOK_SPACING` apart.

    The first and the last hook stand `HOOK_MARGIN` in from the sides of the board; a
    number of hooks that does not fit at `HOOK_SPACING` apart is a ValueError, because
    two hooks closer than that do not hold a key.
    """
    w, n = float(w), int(n)
    span = w - 2.0 * HOOK_MARGIN
    if n == 1:
        return [0.5 * w]
    if (n - 1) * HOOK_SPACING > span + 1e-9:
        raise ValueError(tr("The hooks do not fit on a board of {w} mm: at least {s} mm "
                            "between two of them.")
                         .format(w=f"{w:g}", s=f"{HOOK_SPACING:g}"))
    return [HOOK_MARGIN + i * span / (n - 1) for i in range(n)]


def _hook_profile(length, t) -> np.ndarray:
    """The flat outline of one J-hook: its board end at x = 0, its bottom on y = 0.

    The bar runs `length` millimetres out of the board and is `HOOK_BAR_H` high; at its
    far end the plate turns up in a tip `HOOK_TIP_H` above the bar, rounded by
    `HOOK_TIP_R`, and the corner where the tip meets the bar is rounded the same. On the
    board end one tab hangs below the bar, `HOOK_TAB_H` high and as deep as the sheet:
    it goes through one slot in the board and is glued.
    """
    L, t = float(length), float(t)
    r = HOOK_TIP_R
    top = HOOK_BAR_H + HOOK_TIP_H
    y0, y1 = 0.5 * (HOOK_BAR_H - HOOK_TAB_H), 0.5 * (HOOK_BAR_H + HOOK_TAB_H)
    pts = [[0.0, 0.0], [L, 0.0], [L, top - r]]
    pts += [tuple(p) for p in _arc((L - r, top - r), r, 0.0, math.pi)[1:-1]]
    pts += [[L - 2.0 * r, HOOK_BAR_H + r]]
    pts += [tuple(p) for p in _arc((L - 3.0 * r, HOOK_BAR_H + r), r, 0.0,
                                   -0.5 * math.pi)[1:-1]]
    pts += [[0.0, HOOK_BAR_H], [0.0, y1], [-t, y1], [-t, y0], [0.0, y0]]
    return np.ascontiguousarray(np.asarray(pts, dtype=float))


def _hook_slots(positions, t, fit) -> list:
    """The slots of the hooks in the board: one per hook, the tab plus `fit` in both
    directions, on one row."""
    half_x = 0.5 * (float(t) + float(fit))
    half_y = 0.5 * (HOOK_TAB_H + float(fit))
    cy = HOOK_ROW + 0.5 * HOOK_BAR_H
    return [_rect(cx - half_x, cy - half_y, cx + half_x, cy + half_y) for cx in positions]


def _keyholes(w, h, shape) -> list:
    """The two keyhole hangers of the board as loops, 30 mm in from the sides and 20 mm
    below the top - for a house, below the eaves line, so the hangers stand in the wall
    and not in the roof."""
    w, h = float(w), float(h)
    top = (HOUSE_WALL * h - KEYHOLE_BELOW if str(shape or "rounded").lower() == "house"
           else h - KEYHOLE_BELOW)
    return [_keyhole(KEYHOLE_IN, top), _keyhole(w - KEYHOLE_IN, top)]


def _keyhole(kx, y_top) -> np.ndarray:
    """One keyhole hanger as a closed loop around `kx`: a circle of `KEYHOLE_HEAD_D`
    with a slot of `KEYHOLE_SLOT_D` going up to `y_top`, so the head of a screw goes
    through the circle and the rack slides down over the slot."""
    rh, hw = 0.5 * KEYHOLE_HEAD_D, 0.5 * KEYHOLE_SLOT_D
    yc = float(y_top) - KEYHOLE_SLOT_L
    y_join = yc + math.sqrt(rh * rh - hw * hw)
    a = math.asin(hw / rh)
    t = np.linspace(0.5 * math.pi + a, 2.5 * math.pi - a, 180)
    pts = [np.array([[-hw, float(y_top)], [-hw, y_join]], dtype=float),
           np.column_stack([rh * np.cos(t), yc + rh * np.sin(t)]),
           np.array([[hw, y_join], [hw, float(y_top)]], dtype=float)]
    out = np.vstack(pts) + np.array([float(kx), 0.0])
    return np.ascontiguousarray(out, dtype=float)


def _keyhole_box(kx, y_top) -> tuple:
    """The box (x0, y0, x1, y1) the keyhole hanger of one screw stands in."""
    rh = 0.5 * KEYHOLE_HEAD_D
    return (float(kx) - rh, float(y_top) - KEYHOLE_SLOT_L - 2.0 * rh,
            float(kx) + rh, float(y_top))


def _shelf_tab_spans(shelf_w, x0, t, fit, slot_y, keyholes) -> list:
    """The (start, end) spans of the two tabs of the shelf along its back edge.

    The tabs stand at `SHELF_TAB_PARTS` of the width of the shelf and are
    `SHELF_TAB_W` long. When the slots of the shelf would stand right behind a keyhole -
    on a short board they can - the tabs are narrowed until `WOOD` of material stays
    between slot and keyhole; a board that leaves no tab worth gluing is a ValueError.
    """
    centres = [x0 + part * shelf_w for part in SHELF_TAB_PARTS]
    half = 0.5 * SHELF_TAB_W
    for bx0, ky0, bx1, ky1 in keyholes:
        if not (ky0 < slot_y[1] and slot_y[0] < ky1):   # clear of the slot in height
            continue
        kx = 0.5 * (bx0 + bx1)
        for c in centres:
            half = min(half, abs(c - kx) - 0.5 * (bx1 - bx0) - WOOD - 0.5 * float(fit))
    for c in centres:                                    # the tabs stay on the back edge
        half = min(half, c - x0 - WOOD, x0 + shelf_w - c - WOOD)
        half = min(half, 0.5 * (centres[1] - centres[0] - WOOD))
    if 2.0 * half < SHELF_TAB_MIN:
        raise ValueError(tr("The shelf does not fit on a board of {w} mm: its tabs would "
                            "run into the keyholes.").format(w=f"{x0 + shelf_w:g}"))
    return [(c - half, c + half) for c in centres]


def _shelf_outline(shelf_w, shelf_d, t, spans) -> np.ndarray:
    """The flat outline of the shelf: a plate `shelf_w` x `shelf_d` with its two tabs
    hanging from the back edge, as one closed loop."""
    bottom = _step_line(float(shelf_w), -float(t), spans)
    top = np.array([[shelf_w, shelf_d], [0.0, shelf_d]], dtype=float)
    return np.vstack([bottom, top])


def _bracket(shelf_d, t, fit) -> tuple:
    """One triangular bracket of the shelf and its two slots, as (loop, board slot,
    u0, u1).

    The bracket is a right triangle with both legs `BRACKET_PART` of the depth of the
    shelf: its corner stands at the board face under the shelf, one leg down the board
    and one out under the shelf. One tab of it goes through a slot in the board and one
    up through a slot in the shelf, both `BRACKET_TAB_FRAC` of the leg they are on and
    `fit` larger than the tab in its slot - the way the brace of a bookend does. The
    board slot comes in the coordinates of the bracket - x from its middle, y from the
    shelf underside - and `u0`, `u1` are the span of the shelf tab along the leg.
    """
    leg = BRACKET_PART * float(shelf_d)
    v0 = -0.5 * leg - 0.5 * BRACKET_TAB_FRAC * leg      # the tab on the board edge
    v1 = v0 + BRACKET_TAB_FRAC * leg
    u0 = 0.5 * leg - 0.5 * BRACKET_TAB_FRAC * leg       # the tab on the shelf edge
    u1 = u0 + BRACKET_TAB_FRAC * leg
    tri = np.array([[0.0, 0.0], [0.0, -leg], [leg, 0.0]], dtype=float)
    loop = _join([tri, _rect(-float(t), v0, 1.0, v1), _rect(u0, -1.0, u1, float(t))])
    half = 0.5 * (float(t) + float(fit))
    board_slot = _rect(-half, v0 - 0.5 * float(fit), half, v1 + 0.5 * float(fit))
    return loop, board_slot, u0, u1


def _bracket_positions(shelf_w, x0, t, hooks) -> list:
    """Where the two brackets stand: at `BRACKET_PARTS` of the width of the shelf, the
    first pair that stands clear of every hook - two plates of the same thickness right
    behind each other would intersect."""
    for fa, fb in BRACKET_PARTS:
        pair = (x0 + fa * shelf_w, x0 + fb * shelf_w)
        if all(abs(b - c) >= float(t) + 1.0 for b in pair for c in hooks):
            return list(pair)
    return [x0 + BRACKET_PARTS[0][0] * shelf_w, x0 + BRACKET_PARTS[0][1] * shelf_w]


def _default_letters(text, family, height):
    """The text in its font, the way the dialogs draw: the fallback of `letters`."""
    return fonts.text_loops(str(text or ""), family, float(height), False)


def _rect_gap(a, b) -> float:
    """The distance between two rectangles, as (x0, y0, x1, y1) boxes or loops of
    points."""
    a = np.asarray(a, dtype=float).reshape(-1, 2)
    b = np.asarray(b, dtype=float).reshape(-1, 2)
    dx = max(float(a[:, 0].min() - b[:, 0].max()), float(b[:, 0].min() - a[:, 0].max()), 0.0)
    dy = max(float(a[:, 1].min() - b[:, 1].max()), float(b[:, 1].min() - a[:, 1].max()), 0.0)
    return float(math.hypot(dx, dy))


def _no_room(shelf) -> ValueError:
    """The ValueError of a text that has no band to stand in."""
    if shelf:
        return ValueError(tr("The text does not fit on the board: there is no room between "
                             "the hooks and the shelf."))
    return ValueError(tr("The text does not fit on the board: there is no room between the "
                         "hooks and the top."))


def _engraving(w, h, band_lo, band_hi, letters, text, text_h, obstacles, shelf) -> list:
    """The engraved text as loops in the coordinates of the board.

    The text is centred in the band between the hooks and the top (or the shelf), at
    `text_h` high or as large as the band allows and at most a quarter of the height of
    the board, and shrunk until it lies inside the board and `CLEAR` clear of every slot
    and keyhole. Text that does not fit at all is a ValueError.
    """
    text = str(text or "")
    if not text.strip():
        return []
    band_h = float(band_hi) - float(band_lo)
    target = min(float(text_h) if text_h else band_h, TEXT_MAX_PART * float(h), band_h)
    if target < TEXT_MIN_H:
        raise _no_room(shelf)
    raw = [np.asarray(q, dtype=float) for q in (letters(text, None, target) or [])
           if len(np.asarray(q)) >= 3]
    if not raw:
        raise ValueError(tr("The text does not draw any letters: there is nothing to engrave."
                            ))
    lo, hi = _bbox(raw)
    raw_h = float(hi[1] - lo[1])
    if raw_h <= 1e-9:
        raise _no_room(shelf)
    scale = target / raw_h
    cx, cy = 0.5 * float(w), 0.5 * (float(band_lo) + float(band_hi))
    for _ in range(80):
        placed = [np.ascontiguousarray((q - lo) * scale
                                       + np.array([cx - 0.5 * (hi[0] - lo[0]) * scale,
                                                   cy - 0.5 * raw_h * scale]), dtype=float)
                  for q in raw]
        box = _bbox(placed)
        if (float(box[0][0]) >= CLEAR and float(box[0][1]) >= CLEAR
                and float(box[1][0]) <= float(w) - CLEAR
                and float(box[1][1]) <= float(h) - CLEAR
                and all(_rect_gap(box, ob) >= CLEAR for ob in obstacles)):
            return placed
        scale *= 0.95
    raise ValueError(tr("The text does not fit on the board: the letters would run into "
                        "the slots or the keyholes."))


def _panel(name, loops, matrix, t, holes=()) -> HoledPanel:
    """One part of a key rack in 3D: its loops and the matrix that puts it in place, the
    4x4 of `boxgen.Panel.position3d`, so `boxgen.panels_to_manifolds` extrudes the loops
    with the thickness and turns them to their place."""
    return HoledPanel(name=name, outline=VPath(pts=np.ascontiguousarray(loops, dtype=float),
                                               closed=True),
                      position3d=np.ascontiguousarray(matrix, dtype=float),
                      thickness=float(t),
                      holes=[np.ascontiguousarray(q, dtype=float) for q in holes])


def key_rack(w=240.0, h=120.0, t=T_DEFAULT, shape="rounded", hooks=5,
             hook_len=HOOK_LEN_DEFAULT, shelf=True, shelf_d=SHELF_D_DEFAULT,
             text="", text_h=None, fit=FIT_DEFAULT, letters=None) -> dict:
    """A key rack for the wall: the parts to cut, the engraved text and the rack in 3D.

    The back board is `w` x `h` and `t` thick, a rounded rectangle or a house, with two
    keyhole hangers and the text engraved in the band between the hooks and the top (or
    the shelf). `hooks` J-hooks of `t` stand on tabs through slots in a row 25 mm above
    the bottom, evenly spaced and at least 30 mm apart; with `shelf` a plate
    `w - 40` x `shelf_d` for the letters stands on two tabs through the board with its
    top at 0.75 h, held by two triangular brackets. Every part carries a 3D matrix, so
    `boxgen.panels_to_manifolds` shows the rack assembled: the board flat, the hooks
    standing out of its front face, the shelf level in front of it.

    `parts` carries every part with its name and the loops to cut - the outline first,
    then the slots cut in it - `engrave` the text in the coordinates of the board,
    `panels` the rack in 3D and `size` the width and the height of the board.
    """
    w, h, t = _check_size(w, h, t)
    fit = _check_fit(fit)
    n_hooks = _check_hooks(hooks)
    length = _check_hook_len(hook_len)
    shelf_d = _check_shelf_d(shelf_d)
    positions = _hook_positions(w, n_hooks)
    outline = _board_outline(w, h, shape)
    keyholes = _keyholes(w, h, shape)
    top = h - KEYHOLE_BELOW if str(shape or "rounded").lower() != "house" \
        else HOUSE_WALL * h - KEYHOLE_BELOW
    obstacles = [_keyhole_box(kx, top) for kx in (KEYHOLE_IN, w - KEYHOLE_IN)]
    hook_slots = _hook_slots(positions, t, fit)
    hook = _hook_profile(length, t)

    shelf_w, shelf_x, shelf_top, bracket_x = 0.0, 0.0, 0.0, []
    board_slots, shelf_holes, shelf_loops, bracket_loops = [], [], [], []
    if shelf:
        shelf_w = w - SHELF_INSET
        shelf_x = 0.5 * SHELF_INSET
        shelf_top = SHELF_TOP * h
        if BRACKET_PART * float(shelf_d) > shelf_top - float(t) - CLEAR:
            raise ValueError(tr("The shelf does not fit on a board of {h} mm: its brackets "
                                "would run off the bottom.").format(h=f"{h:g}"))
        slot_y = (shelf_top - float(t) - 0.5 * float(fit), shelf_top + 0.5 * float(fit))
        spans = _shelf_tab_spans(shelf_w, shelf_x, t, fit, slot_y,
                                 [_keyhole_box(kx, top) for kx in (KEYHOLE_IN,
                                                                   w - KEYHOLE_IN)])
        shelf_loops = [_shelf_outline(shelf_w, shelf_d, t,
                                      [(a - shelf_x, b - shelf_x) for a, b in spans])]
        for a, b in spans:                              # the tabs through the board
            board_slots.append(_rect(a - 0.5 * float(fit), shelf_top - float(t)
                                     - 0.5 * float(fit), b + 0.5 * float(fit),
                                     shelf_top + 0.5 * float(fit)))
        bracket_x = _bracket_positions(shelf_w, shelf_x, t, positions)
        half = 0.5 * (float(t) + float(fit))
        for bx in bracket_x:
            loop, slot, u0, u1 = _bracket(shelf_d, t, fit)
            bracket_loops.append(loop)
            shelf_holes.append(_rect(bx - shelf_x - half, u0 - 0.5 * float(fit),
                                     bx - shelf_x + half, u1 + 0.5 * float(fit)))
            board_slots.append(slot + np.array([bx, shelf_top - float(t)], dtype=float))

    band_lo = HOOK_ROW + HOOK_BAR_H + HOOK_TIP_H + CLEAR
    band_hi = (shelf_top - float(t) - CLEAR) if shelf \
        else ((HOUSE_WALL * h if str(shape or "rounded").lower() == "house" else h) - CLEAR)
    if letters is None:
        letters = _default_letters
    engrave = _engraving(w, h, band_lo, band_hi, letters, text, text_h,
                         obstacles + hook_slots + board_slots, bool(shelf))

    parts = [{"name": tr("Back board"),
              "cut": [np.asarray(outline, dtype=float).copy()]
                     + [np.asarray(q, dtype=float).copy()
                        for q in hook_slots + board_slots + keyholes]}]
    for i in range(n_hooks):
        parts.append({"name": tr("Hook {n}").format(n=i + 1),
                      "cut": [np.asarray(hook, dtype=float).copy()]})
    if shelf:
        parts.append({"name": tr("Shelf"),
                      "cut": [np.asarray(q, dtype=float).copy()
                              for q in shelf_loops + shelf_holes]})
        for i, loop in enumerate(bracket_loops):
            parts.append({"name": tr("Bracket {n}").format(n=i + 1),
                          "cut": [np.asarray(loop, dtype=float).copy()]})

    holes = hook_slots + board_slots + keyholes
    panels = [_panel(parts[0]["name"], outline, np.eye(4), t, holes)]
    for i, cx in enumerate(positions):
        panels.append(_panel(parts[1 + i]["name"], hook,
                             np.array([[0.0, 0.0, 1.0, cx - 0.5 * float(t)],
                                       [0.0, 1.0, 0.0, HOOK_ROW],
                                       [1.0, 0.0, 0.0, float(t)],
                                       [0.0, 0.0, 0.0, 1.0]]), t))
    if shelf:
        panels.append(_panel(parts[1 + n_hooks]["name"], shelf_loops[0],
                             np.array([[1.0, 0.0, 0.0, shelf_x],
                                       [0.0, 0.0, 1.0, shelf_top - float(t)],
                                       [0.0, 1.0, 0.0, float(t)],
                                       [0.0, 0.0, 0.0, 1.0]]), t, shelf_holes))
        for i, (bx, loop) in enumerate(zip(bracket_x, bracket_loops)):
            panels.append(_panel(parts[2 + n_hooks + i]["name"], loop,
                                 np.array([[0.0, 0.0, 1.0, bx - 0.5 * float(t)],
                                           [0.0, 1.0, 0.0, shelf_top - float(t)],
                                           [1.0, 0.0, 0.0, float(t)],
                                           [0.0, 0.0, 0.0, 1.0]]), t))
    return {"parts": parts, "engrave": engrave, "panels": panels, "size": (w, h),
            "board": 0, "t": float(t), "hook_x": positions, "shelf_w": shelf_w,
            "shelf_x": shelf_x, "shelf_top": shelf_top, "shelf_d": shelf_d if shelf else 0.0,
            "bracket_x": bracket_x}


def layout(made, gap=GAP) -> dict:
    """The parts of a key rack side by side in one row, with the engraved text next to
    the board.

    Every part of `made["parts"]` - its outline and its slots together - is moved to the
    row, its bottom-left on the bottom line of the row and `gap` millimetres clear of the
    part before it; the text of `made["engrave"]` moves with the board it belongs to. The
    result carries `cut` and `engrave`, every loop in the order of the parts, and `size`,
    the width and the height of the row: what the sheet has to be.
    """
    x = 0.0
    cut, engrave, tall = [], [], 0.0
    board = int(made.get("board", 0))
    for i, part in enumerate(made["parts"]):
        loops = [np.asarray(q, dtype=float) for q in part["cut"]]
        if not loops:
            continue
        lo, hi = _bbox(loops)
        move = np.array([x - float(lo[0]), -float(lo[1])], dtype=float)
        cut += [np.ascontiguousarray(q + move, dtype=float) for q in loops]
        if i == board:
            engrave = [np.ascontiguousarray(np.asarray(q, dtype=float) + move, dtype=float)
                       for q in made.get("engrave", ())]
        tall = max(tall, float(hi[1] - lo[1]))
        x += float(hi[0] - lo[0]) + max(0.0, float(gap))
    width = x - max(0.0, float(gap)) if cut else 0.0
    return {"cut": cut, "engrave": engrave, "size": (float(width), float(tall))}