"""Edge-lit signs: an acrylic panel with the artwork engraved and a base for an LED strip.

An edge-lit sign is two pieces. The first is the panel: clear acrylic with the artwork -
text turned into paths, a logo - engraved into it, and a tab at the bottom that stands in
the base. The engraving is usually made on the BACK of the panel, mirrored, so the front
stays smooth and the light of the LED strip catches the engraving from the front. The
second is the base: a stack of layers cut from flat sheet (plywood is the usual), the
bottom one plain, a few frames with a channel for the LED strip in between and the top one
with the slot the panel's tab stands in. The strip lies in that channel and shines into
the bottom edge of the panel; a channel of the cable's diameter leads from it out of the
back of the base.

`panel` makes the acrylic piece around the artwork: an outline - a rectangle with rounded
corners, or the contour of the artwork itself grown by `margin` with a straight bottom
edge where it meets the base - and the engraving, mirrored about the middle of the panel
when `mirror` is set. `base` makes the stack of sheet layers for one panel width.
`edge_lit` does both and lays them out on the worksheet: the panel first, the base layers
to the right of it in a row, so a dialog can show the size and the window can put the
whole sign beside the selection.

No Qt in this file: the outlines are manifold3d cross-sections, the contour of the
artwork is `cam.offset_loop` with round joins, exactly the offsets a mill turns.
"""
from __future__ import annotations

import math

import manifold3d as mf
import numpy as np

from . import cam
from .i18n import tr
from .vector2d import polygon_area

#: mm, the wall of the base: around the LED strip in the depth, and on either side of
#: the tab the base is as long as the panel and the tab is what is left of that
WALL = 6.0
#: mm, the space all round the tab in the slot of the base
SLOT_CLEAR = 0.2
#: mm, the width of an LED strip the dialog starts at
LED_W, LED_H = 10.0, 3.0
#: mm, the diameter of the cable the channel is cut for
CABLE_D = 5.0
#: mm around the artwork and the radius of the corners of a rectangular panel
MARGIN, RADIUS = 8.0, 4.0
#: mm between two parts on the worksheet
GAP = 5.0
#: what the dialog offers for the acrylic, the sheet of the base and the cable
ACRYLIC_MIN, ACRYLIC_MAX = 2.0, 10.0
SHEET_MIN, SHEET_MAX = 2.0, 12.0
CABLE_MIN, CABLE_MAX = 2.0, 10.0
#: mm, the smallest wall the base may have: a stack of sheet is glued, not carved
WALL_MIN = 3.0


# --------------------------------------------------------------------------
#  helpers
# --------------------------------------------------------------------------

def _loops_of(loops) -> list:
    """The closed loops of the artwork: at least three points and an area of their own."""
    out = []
    for q in loops or ():
        p = np.ascontiguousarray(np.asarray(getattr(q, "pts", q), dtype=float).reshape(-1, 2))
        if len(p) >= 3 and abs(polygon_area(p)) > 1e-9:
            out.append(p)
    return out


def _section(loops) -> mf.CrossSection:
    """The region a set of loops bounds; the union of loops that overlap is one piece."""
    made = [np.ascontiguousarray(np.asarray(q, dtype=float).reshape(-1, 2)) for q in loops
            if len(np.asarray(q)) >= 3]
    return mf.CrossSection(made, mf.FillRule.NonZero)


def _polys(cs: mf.CrossSection) -> list:
    """The loops of a cross-section as arrays: the outer boundary and its holes."""
    out = []
    for part in cs.decompose():
        out.extend(np.ascontiguousarray(np.asarray(q, dtype=float))
                   for q in part.to_polygons() if len(q) >= 3)
    return out


def _rect(lo, hi) -> np.ndarray:
    """A closed rectangle as a loop, counter clockwise."""
    return np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]],
                    dtype=float)


def _rounded_rect(lo, hi, radius, steps=12) -> np.ndarray:
    """A rectangle with `radius` in its corners, counter clockwise; sharp when radius is 0."""
    x0, y0 = float(lo[0]), float(lo[1])
    x1, y1 = float(hi[0]), float(hi[1])
    r = max(0.0, min(float(radius), 0.5 * (x1 - x0), 0.5 * (y1 - y0)))
    if r <= 1e-12:
        return _rect((x0, y0), (x1, y1))
    pts = []
    for cx, cy, first in ((x1 - r, y0 + r, -90.0), (x1 - r, y1 - r, 0.0),
                          (x0 + r, y1 - r, 90.0), (x0 + r, y0 + r, 180.0)):
        for i in range(steps + 1):
            a = math.radians(first + 90.0 * i / steps)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return np.ascontiguousarray(np.array(pts, dtype=float))


def _box(loops):
    """(lo, hi) of the loops."""
    pts = np.vstack(loops)
    return pts.min(axis=0), pts.max(axis=0)


def frames(sheet=3.0, led_h=LED_H, cable_d=CABLE_D) -> int:
    """How many frame layers the base needs: the stack of frames is as high as the LED
    strip and as the cable, which lies on the bottom plate and leaves through the back."""
    sheet = float(sheet)
    return max(1, int(math.ceil(max(float(led_h), float(cable_d)) / sheet - 1e-9)))


def tab_depth(sheet=3.0, led_h=LED_H, cable_d=CABLE_D) -> float:
    """How deep the tab of the panel is: the stack of the base is as high as the LED strip
    plus the top, so the tab reaches from the bottom edge of the panel down to just above
    the strip. Never less than the thickness of one sheet of the base."""
    sheet, led_h = float(sheet), float(led_h)
    layers = frames(sheet, led_h, cable_d)
    return max(sheet, sheet + layers * sheet - led_h)


def _mirror(loop, x) -> np.ndarray:
    """One loop mirrored about the vertical line at `x`."""
    q = np.asarray(loop, dtype=float).copy()
    q[:, 0] = 2.0 * float(x) - q[:, 0]
    return np.ascontiguousarray(q)


# --------------------------------------------------------------------------
#  the acrylic panel
# --------------------------------------------------------------------------

def _contour(art, margin, body) -> mf.CrossSection:
    """The contour of the artwork: every loop grown by `margin` with round joins, united,
    and with a straight bottom edge across the panel where it meets the base."""
    grown = []
    for loop in art:
        grown.extend(cam.offset_loop(loop, margin))
    if not grown:                            # an offset that manifold3d refused
        return _section([_rect(body[0], body[1])])
    strip = _rect((body[0][0], body[0][1]), (body[1][0], body[0][1] + margin))
    return _section(grown) + _section([strip])


def panel(loops, margin=MARGIN, shape="rect", radius=RADIUS, tab_h=None, base_len=None,
          mirror=True) -> dict:
    """The acrylic panel of an edge-lit sign around `loops`, the artwork.

    `margin` millimetres of acrylic around the artwork, the outline either a rectangle
    with `radius` in its corners or - `shape="contour"` - the contour of the artwork
    itself grown by `margin`, with a straight bottom edge where it meets the base. At the
    bottom stands the tab: as wide as the base is long less twice its wall
    (`base_len - 2 * WALL`, the width of the panel itself when `base_len` is not given)
    and `tab_h` deep, the depth of the slot of the base.

    `engrave` is the artwork as it is engraved: mirrored about the middle of the panel
    when `mirror`, so an engraving on the back reads right from the front.
    """
    art = _loops_of(loops)
    if not art:
        raise ValueError(tr("There is no closed shape to make a sign of."))
    margin = float(margin)
    if margin <= 0.0:
        raise ValueError(tr("The margin around the artwork must be greater than zero."))
    tab_h = tab_depth() if tab_h is None else float(tab_h)
    if tab_h <= 0.0:
        raise ValueError(tr("The tab of the panel must be deeper than zero."))
    lo, hi = _box(art)
    body = (lo - margin, hi + margin)
    if str(shape) == "contour":
        cs = _contour(art, margin, body)
    else:
        cs = _section([_rounded_rect(body[0], body[1], float(radius))])
    length = float(base_len) if base_len else float(body[1][0] - body[0][0])
    tab_w = length - 2.0 * WALL
    if tab_w <= 0.0:
        raise ValueError(tr("The panel is too narrow for a tab: the base needs {w} mm of wall "
                            "on either side.").format(w=f"{WALL:g}"))
    cx = 0.5 * float(body[0][0] + body[1][0])
    # the tab reaches a little up into the panel, so the two are one piece whatever the
    # outline is; that changes nothing of the shape, the tab is narrower than the panel
    up = min(1.0, margin, tab_h)
    tab = _rect((cx - 0.5 * tab_w, body[0][1] - tab_h), (cx + 0.5 * tab_w, body[0][1] + up))
    cs = cs + _section([tab])
    outline = _polys(cs)
    engrave = [_mirror(q, cx) for q in art] if mirror else [q.copy() for q in art]
    made = _box(outline) if outline else (body[0], body[1])
    return {"outline": outline, "engrave": engrave,
            "w": float(made[1][0] - made[0][0]), "h": float(made[1][1] - made[0][1]),
            "body_w": float(body[1][0] - body[0][0]), "body_h": float(body[1][1] - body[0][1]),
            "body_lo": (float(body[0][0]), float(body[0][1])),
            "body_hi": (float(body[1][0]), float(body[1][1])),
            "tab_w": float(tab_w), "tab_h": float(tab_h), "length": float(length)}


# --------------------------------------------------------------------------
#  the base
# --------------------------------------------------------------------------

def base(panel_w, thickness_acrylic=3.0, sheet=3.0, led_w=LED_W, led_h=LED_H, depth=None,
         wall=WALL, slot_clear=SLOT_CLEAR, cable_d=CABLE_D) -> list:
    """The base of an edge-lit sign as a stack of flat layers, bottom to top.

    Every layer is {"name", "cut"}: the name of what it is and the closed loops to cut.
    The base is as long as the panel (`panel_w`, the width of its bottom edge) and as deep
    as the LED strip and twice the wall ask for, or `depth` when that is more. The bottom
    layer is the full rectangle, then `k = ceil(led_h / sheet)` frames with the channel of
    the LED strip cut out of them - the last one also the channel of the cable, from that
    channel out of the back - and on top the layer with the slot the tab of the panel
    stands in: the thickness of the acrylic plus `slot_clear` wide and the tab plus twice
    that clear long, right over the channel of the strip.
    """
    panel_w = float(panel_w)
    thickness_acrylic = float(thickness_acrylic)
    sheet, led_w, led_h = float(sheet), float(led_w), float(led_h)
    wall, slot_clear, cable_d = float(wall), float(slot_clear), float(cable_d)
    for value, text in ((panel_w, tr("The panel must be wider than zero.")),
                        (thickness_acrylic, tr("The acrylic must be thicker than zero.")),
                        (sheet, tr("The sheet of the base must be thicker than zero.")),
                        (led_w, tr("The LED strip must be wider than zero.")),
                        (led_h, tr("The LED strip must be higher than zero.")),
                        (cable_d, tr("The cable must be thicker than zero."))):
        if value <= 0.0:
            raise ValueError(text)
    if slot_clear < 0.0:
        raise ValueError(tr("The clearance of the slot cannot be negative."))
    if wall < WALL_MIN:
        raise ValueError(tr("The wall of the base must be at least {w} mm.").format(
            w=f"{WALL_MIN:g}"))
    if depth is not None and float(depth) <= 0.0:
        raise ValueError(tr("The depth of the base must be greater than zero."))
    length, reach = panel_w, max(2.0 * wall + led_w, float(depth or 0.0))
    if length - 2.0 * wall <= 0.0:
        raise ValueError(tr("The panel is too narrow for a base with a {w} mm wall.").format(
            w=f"{wall:g}"))
    slot_w = thickness_acrylic + slot_clear
    if slot_w > led_w:
        raise ValueError(tr("The slot of {s} mm is wider than the channel of the LED strip, "
                            "which is {l} mm wide.").format(s=f"{slot_w:g}", l=f"{led_w:g}"))
    layers = frames(sheet, led_h, cable_d)
    plate = _rect((0.0, 0.0), (length, reach))
    # the channel of the strip: centred in the depth, the wall on either side of it
    strip = _rect((wall, 0.5 * (reach - led_w)), (length - wall, 0.5 * (reach + led_w)))
    # the channel of the cable: from that channel out of the back, at one end
    cable = _rect((wall, 0.5 * (reach + led_w)), (wall + cable_d, reach + 1.0))
    # the slot of the tab, right over the channel of the strip
    slot_l = length - 2.0 * wall + 2.0 * slot_clear
    slot = _rect((0.5 * length - 0.5 * slot_l, 0.5 * reach - 0.5 * slot_w),
                 (0.5 * length + 0.5 * slot_l, 0.5 * reach + 0.5 * slot_w))
    out = [{"name": "Bottom", "cut": _polys(_section([plate]))}]
    for _i in range(layers):
        # the cable lies on the bottom plate next to the strip, so its channel runs
        # through every frame: the stack of frames is as high as the cable is thick
        cs = _section([plate]) - _section([strip]) - _section([cable])
        out.append({"name": "Frame", "cut": _polys(cs)})
    out.append({"name": "Top", "cut": _polys(_section([plate]) - _section([slot]))})
    return out


def stack_height(sheet=3.0, led_h=LED_H, cable_d=CABLE_D) -> float:
    """How high the stack of the base is: the frames that hold the strip plus top and bottom."""
    sheet, led_h = float(sheet), float(led_h)
    layers = frames(sheet, led_h, cable_d)
    return (layers + 2) * sheet


# --------------------------------------------------------------------------
#  the whole sign
# --------------------------------------------------------------------------

def edge_lit(loops, margin=MARGIN, shape="rect", radius=RADIUS, mirror=True,
             acrylic=3.0, sheet=3.0, led_w=LED_W, led_h=LED_H, depth=None,
             cable_d=CABLE_D, slot_clear=SLOT_CLEAR, gap=GAP) -> dict:
    """The panel and the base of an edge-lit sign, laid out on the worksheet.

    `panel` and `base` do the work; this puts them side by side: the panel where the
    artwork stands, the layers of the base to the right of it in a row, `gap` millimetres
    apart and on the same line. `size` says what came out - the width and the height of
    the panel, the length, the depth and the height of the base - for the line of a
    dialog. Nothing selected is an error.
    """
    art = _loops_of(loops)
    if not art:
        raise ValueError(tr("There is no closed shape to make a sign of."))
    lo, hi = _box(art)
    length = float(hi[0] - lo[0]) + 2.0 * float(margin)
    made = panel(art, margin=margin, shape=shape, radius=radius,
                 tab_h=tab_depth(sheet, led_h, cable_d), base_len=length, mirror=mirror)
    layers = base(length, thickness_acrylic=acrylic, sheet=sheet, led_w=led_w, led_h=led_h,
                  depth=depth, slot_clear=slot_clear, cable_d=cable_d)
    gap = float(gap)
    if gap < 0.0:
        raise ValueError(tr("The space between two parts cannot be negative."))
    # the layers of the base go to the right of the panel, in a row and on the line of the
    # bottom edge of the panel
    line = float(lo[1]) - float(margin)
    x = _reach_x(made["outline"])
    for layer in layers:
        pts = np.vstack([np.asarray(q, dtype=float) for q in layer["cut"]])
        depth = float(pts[:, 1].max() - pts[:, 1].min())
        shift = np.array([x + gap - float(pts[:, 0].min()), line - float(pts[:, 1].min())])
        layer["cut"] = [np.ascontiguousarray(np.asarray(q, dtype=float) + shift)
                        for q in layer["cut"]]
        x = _reach_x(layer["cut"])
        size_d = depth
    return {"panel": made, "base": layers,
            "size": {"panel_w": made["body_w"], "panel_h": made["body_h"],
                     "base_l": length, "base_d": size_d,
                     "base_h": stack_height(sheet, led_h, cable_d), "tab_h": made["tab_h"]}}


def _reach_x(loops) -> float:
    """How far to the right the loops reach."""
    return float(max(float(np.asarray(q, dtype=float)[:, 0].max()) for q in loops))