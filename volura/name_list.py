"""Names from a list: the computational core for place cards, name tags and drawer labels.

No Qt in this file except the letters, which come from `fonts` the way the labels of a
label plate do. Paste a list of names - one per line, a line starting with `#` a comment -
and every name becomes one tag: the same outline for each (a rounded rectangle, an ellipse
or the caller's own loop), the name fitted inside it as text to engrave, and the tags laid
out in a grid over the sheet, left to right and bottom to top. Tags that do not fit on one
sheet go on the next sheet to the right, one sheet width plus the sheet spacing further on,
the way the auto arrange places its second sheet, so every name gets a tag.

`fit_name` scales the name uniformly so its bounding box lies inside the outline shrunk by
the margin - for an ellipse or a custom shape the box must lie inside that shrunk polygon,
so the height comes down in steps of 5 % until it does - and never grows past half the
outline. A name too long even for that is a `ValueError` naming the name, not a smaller
letter no one can read.
"""
from __future__ import annotations

import numpy as np

from . import cam
from .i18n import tr
from .vector2d import SHEET_SPACING, _point_in_poly, polygon_area

#: the most names one list may hold: a list is pasted, not typed all day
MAX_NAMES = 500
#: the smallest cap height still worth engraving, in mm; below that the name does not fit
MIN_TEXT_H = 2.0
#: the height the letters are drawn at before they are scaled to the tag, in mm
NOMINAL_H = 10.0
#: the straight pieces an ellipse or a hole is approximated with
SEGMENTS = 64
#: the straight pieces one corner arc of a rounded rectangle is approximated with
CORNER_SEGMENTS = 8


def parse_names(text) -> list[str]:
    """The names of a pasted list: one per line, stripped, comments and blank lines out.

    Duplicate names stay: two people in a group may share one. More than `MAX_NAMES` names
    is a `ValueError`: the worksheet would take forever to lay them all out.
    """
    out = []
    for line in str(text or "").splitlines():
        name = line.strip()
        if not name or name.startswith("#"):
            continue
        out.append(name)
    if len(out) > MAX_NAMES:
        raise ValueError(tr("A list of names has at most {n} names.").format(n=MAX_NAMES))
    return out


def outline(kind, w, h, radius=3.0) -> np.ndarray:
    """The outline of one tag, a closed loop centred on the origin.

    "rounded" is a rectangle `w` x `h` with corners of `radius`, clamped to half the
    shortest side, so a radius over it gives a stadium; "ellipse" is the ellipse in the
    same rectangle. Any other loop the caller has - a selected shape - goes to `fit_name`
    and `tag_layout` as it is.
    """
    w, h = float(w), float(h)
    if w <= 0.0 or h <= 0.0:
        raise ValueError(tr("The tag needs a width and a height greater than zero."))
    kind = str(kind or "rounded")
    if kind == "ellipse":
        t = np.linspace(0.0, 2.0 * np.pi, SEGMENTS, endpoint=False)
        return np.column_stack([0.5 * w * np.cos(t), 0.5 * h * np.sin(t)])
    if kind != "rounded":
        raise ValueError(tr("Unknown tag outline {kind}.").format(kind=kind))
    r = max(0.0, min(float(radius), 0.5 * min(w, h)))
    if r <= 1e-9:
        return np.array([[0.5 * w, 0.5 * h], [-0.5 * w, 0.5 * h],
                         [-0.5 * w, -0.5 * h], [0.5 * w, -0.5 * h]], dtype=float)
    pts = []
    for cx, cy, a0 in ((0.5 * w - r, 0.5 * h - r, 0.0),
                       (-0.5 * w + r, 0.5 * h - r, 90.0),
                       (-0.5 * w + r, -0.5 * h + r, 180.0),
                       (0.5 * w - r, -0.5 * h + r, 270.0)):
        for a in np.linspace(a0, a0 + 90.0, CORNER_SEGMENTS + 1)[:-1]:
            rad = np.deg2rad(float(a))
            pts.append((cx + r * np.cos(rad), cy + r * np.sin(rad)))
    return np.ascontiguousarray(pts, dtype=float)


def _shrunk(loop, margin):
    """The outline moved `margin` millimetres inwards, or None when nothing is left."""
    loops = cam.offset_loop(loop, -abs(float(margin)))
    if not loops:
        return None
    return max(loops, key=lambda q: abs(polygon_area(q)))


def _clip_right(loop, x_min):
    """The part of a closed loop right of the vertical line `x = x_min` (Sutherland-Hodgman
    against that one half-plane), or None when nothing is left of it."""
    pts = [tuple(p) for p in np.asarray(loop, dtype=float)]
    out = []
    for i in range(len(pts)):
        a, b = pts[i], pts[(i + 1) % len(pts)]
        inside_a, inside_b = a[0] >= x_min, b[0] >= x_min
        if inside_a:
            out.append(a)
        if inside_a != inside_b:
            t = (x_min - a[0]) / (b[0] - a[0])
            out.append((x_min, a[1] + t * (b[1] - a[1])))
    return np.ascontiguousarray(out, dtype=float) if len(out) >= 3 else None


def _letters(name, family, bold) -> list[np.ndarray]:
    """The name as letter loops at `NOMINAL_H`, to be scaled to the tag afterwards."""
    from . import fonts           # Qt: only here, this core is Qt-free
    from PySide6.QtGui import QGuiApplication
    if QGuiApplication.instance() is None or not fonts.has_fonts():
        raise ValueError(tr("No font found for the text."))
    try:
        loops = fonts.text_loops(str(name), family, NOMINAL_H, bold)
    except Exception:
        loops = []
    if not loops:
        raise ValueError(tr("No font found for the text."))
    return [np.asarray(L, dtype=float) for L in loops]


def _no_fit(name) -> ValueError:
    return ValueError(tr("The name {name} does not fit on the tag: make the tag larger or "
                         "the name shorter.").format(name=name))


def fit_name(name, outline_loop, margin=3.0, max_height=None, family=None,
             bold=False) -> list[np.ndarray]:
    """The name as letter loops, fitted inside `outline_loop` and centred on its centre.

    The letters are scaled uniformly - never more than `max_height` high, half the outline
    by default - until their bounding box lies inside the outline shrunk by `margin`; for an
    ellipse or a custom shape the height therefore comes down in steps of 5 % until the box
    really is inside that shrunk polygon. A name that would end up smaller than
    `MIN_TEXT_H` millimetres raises a `ValueError` naming it: a tag no one can read is not
    a tag.
    """
    loop = np.asarray(outline_loop, dtype=float)
    if loop.ndim != 2 or len(loop) < 3:
        raise ValueError(tr("The outline of a tag is not a closed shape."))
    region = _shrunk(loop, margin)
    if region is None:
        raise _no_fit(name)
    low, high = loop.min(axis=0), loop.max(axis=0)
    centre = 0.5 * (low + high)
    top = 0.5 * float(high[1] - low[1]) if max_height is None else float(max_height)
    loops = _letters(name, family, bold)
    ink = np.concatenate(loops)
    nlow, nhigh = ink.min(axis=0), ink.max(axis=0)
    half = 0.5 * (nhigh - nlow)
    h = min(top, NOMINAL_H)
    while h >= MIN_TEXT_H:
        s = h / NOMINAL_H
        probes = [centre + np.array([sx * half[0] * s, sy * half[1] * s])
                  for sx in (-1.0, 0.0, 1.0) for sy in (-1.0, 0.0, 1.0)]
        if all(_point_in_poly(region, q) for q in probes):
            off = centre - 0.5 * (nlow + nhigh) * s
            return [np.ascontiguousarray(L * s + off, dtype=float) for L in loops]
        h *= 0.95
    raise _no_fit(name)


def hole(outline_loop, d, where="left", margin=3.0):
    """An optional keyring or lanyard hole: a closed loop of diameter `d`, or None.

    The hole stands on the centre line of the outline, `margin + d/2` from the left edge
    ("left") or from the top edge ("top"), so `margin` millimetres of material stay between
    the hole and the edge. None when the hole does not fit inside the outline: a tag with a
    hole through its edge is scrap.
    """
    loop = np.asarray(outline_loop, dtype=float)
    d = float(d)
    if d <= 0.0:
        return None
    r = 0.5 * d
    low, high = loop.min(axis=0), loop.max(axis=0)
    if str(where) == "top":
        centre = np.array([0.5 * (low[0] + high[0]), high[1] - float(margin) - r])
    else:
        centre = np.array([low[0] + float(margin) + r, 0.5 * (low[1] + high[1])])
    t = np.linspace(0.0, 2.0 * np.pi, SEGMENTS, endpoint=False)
    circle = centre + np.column_stack([r * np.cos(t), r * np.sin(t)])
    if not all(_point_in_poly(loop, q) for q in circle):
        return None
    return np.ascontiguousarray(circle, dtype=float)


def _grid(w, h, gap, area):
    """The grid of tags on one sheet: columns, rows, the tags per sheet and how far the
    next sheet stands to the right; None when there is no sheet to lay them out on."""
    if area is None or not float(area[0]) or not float(area[1]):
        return None
    aw, ah = float(area[0]), float(area[1])
    cols = max(1, int((aw + gap) // (w + gap)))
    rows = max(1, int((ah + gap) // (h + gap)))
    return cols, rows, cols * rows, aw + SHEET_SPACING


def tag_layout(names, outline_loop, gap=3.0, area=None) -> list:
    """Where every tag goes: one (name, dx, dy) per name, dx and dy the centre of the tag.

    The tags stand in a grid, left to right and bottom to top, `gap` millimetres between
    their bounding boxes, within `area` - the sheet - when there is one. Tags that do not
    fit on one sheet go on the next sheet to the right, one sheet width plus the sheet
    spacing further on, so every name gets a tag. Without an area all tags stay on one
    sheet, in a grid as square as the number of names allows.
    """
    names = list(names)
    loop = np.asarray(outline_loop, dtype=float)
    low, high = loop.min(axis=0), loop.max(axis=0)
    w, h = float(high[0] - low[0]), float(high[1] - low[1])
    gap = max(0.0, float(gap))
    grid = _grid(w, h, gap, area)
    if grid is None:
        cols = max(1, int(np.ceil(np.sqrt(len(names))))) if names else 1
        return [(name, (i % cols + 0.5) * w + (i % cols) * gap,
                 (i // cols + 0.5) * h + (i // cols) * gap) for i, name in enumerate(names)]
    cols, _rows, capacity, pitch = grid
    out = []
    for i, name in enumerate(names):
        sheet, cell = divmod(i, capacity)
        col, row = cell % cols, cell // cols
        out.append((name, sheet * pitch + (col + 0.5) * w + col * gap,
                    (row + 0.5) * h + row * gap))
    return out


def name_tags(text, kind="rounded", w=60.0, h=20.0, radius=3.0, margin=3.0, hole_d=0.0,
              family=None, bold=False, custom=None, gap=3.0, area=None) -> dict:
    """The whole worksheet of a list of names, every loop already placed.

    One outline per name on the cut layer, the name fitted inside it as letter loops for
    the engrave layer and, when `hole_d` is more than zero, a hole of that diameter for the
    cut layer; the text then fits in the part of the outline beside the hole. `custom` is
    the caller's own loop for the outline - a selected shape - and stands in for `kind`,
    `w`, `h` and `radius`. `area` is the sheet the grid is laid out on.

    Returns {"outlines", "text", "holes": the placed loops, "names": the list, "sheets":
    how many sheets the tags need}; the loops of one name share a place, the ones of
    another name are `gap` millimetres apart.
    """
    names = parse_names(text)
    if custom is not None:
        loop = np.asarray(custom, dtype=float)
        if loop.ndim != 2 or len(loop) < 3:
            raise ValueError(tr("The outline of a tag is not a closed shape."))
        # centred on the origin like the built-in outlines, wherever the shape lies
        loop = np.ascontiguousarray(loop - 0.5 * (loop.min(axis=0) + loop.max(axis=0)),
                                    dtype=float)
    else:
        loop = outline(kind, w, h, radius)
    hole_loop = hole(loop, hole_d, margin=margin)
    fits_into, fits_margin = loop, margin
    if hole_loop is not None:
        # the name fits in the part of the outline beside the hole
        shrunk = _shrunk(loop, margin)
        # a little material between the hole and the first letter as well
        clear = float(hole_loop[:, 0].max()) + min(abs(float(margin)), 2.0)
        region = _clip_right(shrunk, clear) if shrunk is not None else None
        if region is None:
            raise ValueError(tr("The tag has no room left beside the hole: make the tag "
                                "larger or the hole smaller."))
        fits_into, fits_margin = region, 0.0
    low, high = loop.min(axis=0), loop.max(axis=0)
    grid = _grid(float(high[0] - low[0]), float(high[1] - low[1]), max(0.0, float(gap)), area)
    capacity = grid[2] if grid is not None else (len(names) or 1)
    sheets = (len(names) + capacity - 1) // capacity if names else 0
    outlines, texts, holes = [], [], []
    for name, dx, dy in tag_layout(names, loop, gap, area):
        place = np.array([dx, dy], dtype=float)
        texts += [L + place for L in fit_name(name, fits_into, margin=fits_margin,
                                              family=family, bold=bold)]
        outlines.append(np.ascontiguousarray(loop + place, dtype=float))
        if hole_loop is not None:
            holes.append(np.ascontiguousarray(hole_loop + place, dtype=float))
    return {"outlines": outlines, "text": texts, "holes": holes, "names": names,
            "sheets": sheets}