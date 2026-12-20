"""Christmas ornaments: the computational core for flat ornaments for the tree.

No Qt in this file except the letters, which come from `fonts` the way the tags of
`name_list` do. One ornament is data: `ornament()` gives the cut loops - the outline,
the hole for the ribbon and the optional pattern of cut-outs - and the engrave loops
of the name fitted inside the outline, which the window puts on the cut and engrave
layers in one undo step; `sheet()` lays one ornament per name out in a grid like the
tags of `name_list` do.

Everything is in millimetres and the ornament is centred on the origin, Y up, as high
as the size you give: a five-pointed star with its points rounded so the laser can
hold them, a bauble with a cap, a snowflake of six arms united into one outline, a
tree of three rounded triangles with a trunk, a bell with a clapper, or the classic
heart curve. The hanging hole goes as low at the top as the shape allows, and the
pattern of cut-outs stays clear of the outline, of the hole and of the name.
"""
from __future__ import annotations

import datetime
import math

import manifold3d as mf
import numpy as np

from . import cam, name_list
from .i18n import tr
from .vector2d import _point_in_poly, polygon_area

#: the six ornaments the worksheet knows
KINDS = ("star", "bauble", "snowflake", "tree", "bell", "heart")
#: the smallest and the largest ornament, in mm of overall height
SIZE_MIN = 30.0
SIZE_MAX = 400.0
#: the smallest and the largest hole for the ribbon, in mm
HOLE_MIN = 2.0
HOLE_MAX = 10.0
#: the diameter of the hanging hole by default, in mm
DEFAULT_HOLE_D = 4.0
#: the radius the points of the star are rounded with, in mm: no point thinner than
#: the laser can hold
TIP_RADIUS = 1.0
#: the mm of material the hanging hole keeps to the outline
HOLE_MARGIN = 3.0
#: the mm the outline is shrunk by for the name to fit inside it
NAME_MARGIN = 6.0
#: the mm of air between the hole and the first letter
NAME_ROOM = 2.0
#: the mm a pattern cut-out keeps to the outline, to the other cut-outs, to the hole
#: and to the name
PATTERN_ROOM = 3.0
#: the height the letters are drawn at before they are scaled to the ornament, in mm
NOMINAL_H = name_list.NOMINAL_H
#: the smallest cap height still worth engraving, in mm; below that the name does not fit
MIN_TEXT_H = name_list.MIN_TEXT_H


# --------------------------------------------------------------------------
#  helpers
# --------------------------------------------------------------------------

def _circle(radius, at=(0.0, 0.0), segments=name_list.SEGMENTS) -> np.ndarray:
    """A circle of `radius` around `at`, counter-clockwise."""
    t = np.linspace(0.0, 2.0 * math.pi, int(segments), endpoint=False)
    return np.column_stack([at[0] + float(radius) * np.cos(t),
                            at[1] + float(radius) * np.sin(t)])


def _ccw(loop) -> np.ndarray:
    """The loop counter-clockwise, so its area is positive."""
    p = np.asarray(loop, dtype=float)
    return p if polygon_area(p) >= 0.0 else np.ascontiguousarray(p[::-1])


def _normalise(loop, size) -> np.ndarray:
    """The loop scaled so it is exactly `size` millimetres high and centred on the origin."""
    p = np.asarray(loop, dtype=float)
    lo, hi = p.min(axis=0), p.max(axis=0)
    h = max(float(hi[1] - lo[1]), 1e-9)
    p = (p - 0.5 * (lo + hi)) * (float(size) / h)
    return np.ascontiguousarray(p, dtype=float)


def _shrunk(loop, margin):
    """The outline moved `margin` millimetres inwards, or None when nothing is left."""
    loops = cam.offset_loop(loop, -abs(float(margin)))
    if not loops:
        return None
    return max(loops, key=lambda q: abs(polygon_area(q)))


def _clip_below(loop, y_max):
    """The part of a closed loop below the horizontal line `y = y_max` (Sutherland-Hodgman
    against that one half-plane), or None when nothing is left of it."""
    pts = [tuple(p) for p in np.asarray(loop, dtype=float)]
    out = []
    for i in range(len(pts)):
        a, b = pts[i], pts[(i + 1) % len(pts)]
        inside_a, inside_b = a[1] <= y_max, b[1] <= y_max
        if inside_a:
            out.append(a)
        if inside_a != inside_b:
            t = (y_max - a[1]) / (b[1] - a[1])
            out.append((a[0] + t * (b[0] - a[0]), y_max))
    return np.ascontiguousarray(out, dtype=float) if len(out) >= 3 else None


def _union(loops) -> np.ndarray:
    """Several overlapping closed loops as one: the manifold3d union, its outer loop."""
    # every loop counter-clockwise first: a clockwise loop is an empty region to
    # manifold3d, and the union would silently lose it (the body of the bell did)
    sections = [mf.CrossSection([np.ascontiguousarray(_ccw(q))]) for q in loops]
    cs = mf.CrossSection.batch_boolean(sections, mf.OpType.Add)
    polys = [np.asarray(q, dtype=float) for q in cs.to_polygons() if len(q) >= 3]
    if not polys:
        raise ValueError(tr("The outline of the ornament did not come out as one piece."))
    return max(polys, key=lambda q: abs(polygon_area(q)))


def _round_convex(loop, radius) -> np.ndarray:
    """The loop with every convex corner cut by an arc of `radius` millimetres, the way a
    laser or a mill turns a corner; the concave corners stay as they are."""
    p = np.asarray(loop, dtype=float)
    n = len(p)
    sign = 1.0 if polygon_area(p) >= 0.0 else -1.0
    out = []
    for i in range(n):
        a, v, b = p[i - 1], p[i], p[(i + 1) % n]
        d1, d2 = a - v, b - v
        l1, l2 = float(np.hypot(*d1)), float(np.hypot(*d2))
        if l1 < 1e-9 or l2 < 1e-9:
            out.append(np.array([v]))
            continue
        if sign * (d1[0] * d2[1] - d1[1] * d2[0]) >= 0.0:   # a concave corner
            out.append(np.array([v]))
            continue
        theta = math.acos(float(np.clip(np.dot(d1, d2) / (l1 * l2), -1.0, 1.0)))
        t = min(radius / math.tan(theta / 2.0), 0.49 * l1, 0.49 * l2)
        r_eff = t * math.tan(theta / 2.0)
        u1, u2 = d1 / l1, d2 / l2
        bis = u1 + u2
        nb = float(np.hypot(*bis))
        if nb < 1e-9 or r_eff <= 1e-9:
            out.append(np.array([v]))
            continue
        c = v + bis / nb * (r_eff / math.sin(theta / 2.0))
        p1, p2 = v + u1 * t, v + u2 * t
        a1 = math.atan2(p1[1] - c[1], p1[0] - c[0])
        a2 = math.atan2(p2[1] - c[1], p2[0] - c[0])
        sweep = (a2 - a1) % (2.0 * math.pi)
        if sweep > math.pi:
            sweep -= 2.0 * math.pi
        k = max(2, int(math.ceil(abs(sweep) / 0.3)))
        ang = np.linspace(a1, a1 + sweep, k + 1)
        out.append(np.column_stack([c[0] + r_eff * np.cos(ang), c[1] + r_eff * np.sin(ang)]))
    return np.ascontiguousarray(np.vstack(out), dtype=float)


def _capsule(p0, p1, width, segments=16) -> np.ndarray:
    """A bar from `p0` to `p1`, `width` wide with round ends, counter-clockwise."""
    p0, p1 = np.asarray(p0, dtype=float), np.asarray(p1, dtype=float)
    d = p1 - p0
    r = 0.5 * float(width)
    if float(np.hypot(*d)) < 1e-9:
        return _circle(r, p0, segments)
    a = math.atan2(d[1], d[0])
    t1 = np.linspace(a - math.pi / 2.0, a + math.pi / 2.0, segments)
    t0 = np.linspace(a + math.pi / 2.0, a + 1.5 * math.pi, segments)
    pts = np.vstack([p1 + r * np.column_stack([np.cos(t1), np.sin(t1)]),
                     p0 + r * np.column_stack([np.cos(t0), np.sin(t0)])])
    return np.ascontiguousarray(pts, dtype=float)


def _point_seg_gap(pts, poly) -> float:
    """The smallest distance from the points `pts` to the segments of the closed `poly`."""
    p = np.asarray(poly, dtype=float)
    a, b = p, np.roll(p, -1, axis=0)
    d = b - a
    L2 = np.maximum(np.sum(d * d, axis=1), 1e-30)
    q = np.asarray(pts, dtype=float)[:, None, :]
    t = np.clip(np.sum((q - a[None]) * d[None], axis=2) / L2[None], 0.0, 1.0)
    proj = a[None] + t[..., None] * d[None]
    return float(np.min(np.linalg.norm(q - proj, axis=2)))


def _gap(a, b) -> float:
    """The smallest distance between the closed polylines `a` and `b`."""
    return min(_point_seg_gap(np.asarray(a, dtype=float), np.asarray(b, dtype=float)),
               _point_seg_gap(np.asarray(b, dtype=float), np.asarray(a, dtype=float)))


def _box_gap(loop, box) -> float:
    """The smallest distance between the loop and the box (x0, y0, x1, y1); 0 when a
    point of the loop lies inside it."""
    x0, y0, x1, y1 = (float(v) for v in box)
    p = np.asarray(loop, dtype=float)
    if np.any((p[:, 0] > x0) & (p[:, 0] < x1) & (p[:, 1] > y0) & (p[:, 1] < y1)):
        return 0.0
    rect = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)
    return _point_seg_gap(p, rect)


# --------------------------------------------------------------------------
#  the six shapes
# --------------------------------------------------------------------------

def _star_points(outer=1.0, inner=0.45, points=5) -> np.ndarray:
    """A five-pointed star, counter-clockwise, the first point on top."""
    n = 2 * points
    ang = math.pi / 2.0 + np.arange(n) * (2.0 * math.pi / n)
    rad = np.tile([outer, inner], points)
    return np.column_stack([rad * np.cos(ang), rad * np.sin(ang)])


def _star_loop(size) -> np.ndarray:
    """The star of `shape` at any size, the pattern of small stars included: the points
    are rounded with a radius of 1 mm and the outline is exactly `size` millimetres high."""
    loop = _normalise(_star_points(), size)
    loop = _round_convex(loop, TIP_RADIUS)
    return _normalise(loop, size)


def _snowflake(size) -> np.ndarray:
    """Six arms with two pairs of side branches at 45 degrees, united into one outline,
    centred on the origin and `size` millimetres high."""
    arm_w = 0.12 * float(size)
    reach = 0.5 * float(size)
    bars = []
    for k in range(6):
        ang = math.pi / 2.0 + k * math.pi / 3.0
        u = np.array([math.cos(ang), math.sin(ang)])
        bars.append(_capsule((0.0, 0.0), u * reach, arm_w))
        for t, bl in ((0.45, 0.30), (0.70, 0.20)):
            p = u * (t * reach)
            for s in (-1.0, 1.0):
                v = np.array([math.cos(ang + s * math.pi / 4.0),
                              math.sin(ang + s * math.pi / 4.0)])
                bars.append(_capsule(p, p + v * (bl * reach), 0.6 * arm_w))
    return _union(bars)


def _tree(size) -> np.ndarray:
    """Three stacked triangles with rounded corners over a trunk, united."""
    r = max(1.0, 0.025 * float(size))

    def tier(base_y, apex_y, half):
        tri = np.array([[-half, base_y], [half, base_y], [0.0, apex_y]], dtype=float)
        return _round_convex(tri, r)

    parts = [name_list.outline("rounded", 0.14 * size, 0.16 * size, 1.0)
             + np.array([0.0, -0.42 * size]),
             tier(-0.45 * size, 0.00 * size, 0.45 * size),
             tier(-0.20 * size, 0.25 * size, 0.34 * size),
             tier(0.05 * size, 0.50 * size, 0.24 * size)]
    return _union(parts)


def _bell(size) -> np.ndarray:
    """A bell curve as a mirrored polyline profile with a clapper ball under it."""
    prof = [(0.02, 0.50), (0.09, 0.47), (0.15, 0.41), (0.19, 0.30), (0.22, 0.15),
            (0.26, 0.00), (0.32, -0.14), (0.38, -0.24), (0.42, -0.30)]
    right = [(x * size, y * size) for x, y in prof]
    left = [(-x, y) for x, y in reversed(right)]
    body = np.array(right + left, dtype=float)
    ball = _circle(0.075 * size, (0.0, -0.36 * size))
    return _union([body, ball])


def _heart(size) -> np.ndarray:
    """The classic heart curve x = 16 sin^3 t, y = 13 cos t - 5 cos 2t - 2 cos 3t - cos 4t."""
    t = np.linspace(0.0, 2.0 * math.pi, 240, endpoint=False)
    x = 16.0 * np.sin(t) ** 3
    y = (13.0 * np.cos(t) - 5.0 * np.cos(2.0 * t) - 2.0 * np.cos(3.0 * t)
         - np.cos(4.0 * t))
    return np.column_stack([x, y])


def shape(kind, size) -> np.ndarray:
    """The outline of one ornament: a closed counter-clockwise loop, centred on the
    origin, exactly `size` millimetres high.

    "star" is a five-pointed star with its inner radius 0.45 of the outer and its points
    rounded with a radius of 1 mm; "bauble" a circle of 0.85 of the size with a cap on
    top; "snowflake" six arms with side branches, united into one outline; "tree" three
    rounded triangles with a trunk; "bell" a bell curve with a clapper; "heart" the
    classic heart curve.
    """
    kind = str(kind or "").lower()
    if kind not in KINDS:
        raise ValueError(tr("An ornament is a star, a bauble, a snowflake, a tree, a bell "
                            "or a heart."))
    size = float(size)
    if not SIZE_MIN <= size <= SIZE_MAX:
        raise ValueError(tr("An ornament is between {lo:g} and {hi:g} mm high.").format(
            lo=SIZE_MIN, hi=SIZE_MAX))
    if kind == "star":
        loop = _star_loop(size)
    elif kind == "bauble":
        ball = _circle(0.425 * size)
        cap = (name_list.outline("rounded", 0.25 * size, 0.10 * size, 1.0)
               + np.array([0.0, 0.425 * size]))
        loop = _normalise(_union([ball, cap]), size)
    elif kind == "snowflake":
        loop = _snowflake_loop(size)
    elif kind == "tree":
        loop = _normalise(_tree(size), size)
    elif kind == "bell":
        loop = _normalise(_bell(size), size)
    else:                                              # heart
        loop = _normalise(_heart(size), size)
    return _ccw(loop)


def _snowflake_loop(size) -> np.ndarray:
    """The snowflake of `shape` at any size, the small one of the pattern included."""
    return _normalise(_snowflake(size), size)


# --------------------------------------------------------------------------
#  the hole, the name and the pattern
# --------------------------------------------------------------------------

def hanging_hole(loop, d=DEFAULT_HOLE_D, margin=HOLE_MARGIN) -> np.ndarray:
    """The hole for the ribbon: a circle of diameter `d` at the top of the outline,
    centred on the x of its topmost point, moved down until it has `margin` millimetres
    of material all round - inside the outline shrunk by `margin`.

    For a star that is the top point, so the hole goes as low as it needs to. A
    `ValueError` when there is no place for it: an ornament with a hole through its
    edge is scrap.
    """
    p = np.asarray(loop, dtype=float)
    r = 0.5 * float(d)
    region = _shrunk(p, margin)
    if region is None:
        raise ValueError(tr("There is no room for the hanging hole at the top of the "
                            "ornament: make it larger or the hole smaller."))
    top = float(p[:, 1].max())
    x = float(p[int(np.argmax(p[:, 1])), 0])
    y = top - float(margin) - r
    floor = float(p[:, 1].min()) + float(margin) + r
    while y >= floor:
        hole = _circle(r, (x, y))
        if all(_point_in_poly(region, q) for q in hole):
            return hole
        y -= 0.5
    raise ValueError(tr("There is no room for the hanging hole at the top of the "
                        "ornament: make it larger or the hole smaller."))


def _no_fit(name) -> ValueError:
    return ValueError(tr("The name {name} does not fit on the ornament: make it larger "
                         "or the name shorter.").format(name=name))


def _font_letters(text, height, family=None, bold=False) -> list[np.ndarray]:
    """The letters the way `name_list` takes them: through `fonts.text_loops`, which
    needs a Qt application and a font."""
    from . import fonts           # Qt: only here, this core is Qt-free
    from PySide6.QtGui import QGuiApplication
    if QGuiApplication.instance() is None or not fonts.has_fonts():
        raise ValueError(tr("No font found for the text."))
    try:
        loops = fonts.text_loops(str(text), family, float(height), bool(bold))
    except Exception:
        loops = []
    if not loops:
        raise ValueError(tr("No font found for the text."))
    return [np.asarray(L, dtype=float) for L in loops]


def _fit(name, region, letters) -> list[np.ndarray]:
    """The name as letter loops inside `region`, fitted the way `name_list.fit_name`
    fits it - the height comes down in steps of 5 % until the box lies inside - but with
    the caller's own `letters(text, height)` instead of the font."""
    low, high = region.min(axis=0), region.max(axis=0)
    centre = 0.5 * (low + high)
    h = min(0.5 * float(high[1] - low[1]), NOMINAL_H)
    while h >= MIN_TEXT_H:
        loops = [np.asarray(L, dtype=float) for L in letters(name, h)]
        if not loops:
            raise _no_fit(name)
        ink = np.concatenate(loops)
        nlow, nhigh = ink.min(axis=0), ink.max(axis=0)
        half = 0.5 * (nhigh - nlow)
        probes = [centre + np.array([sx * half[0], sy * half[1]])
                  for sx in (-1.0, 0.0, 1.0) for sy in (-1.0, 0.0, 1.0)]
        if all(_point_in_poly(region, q) for q in probes):
            off = centre - 0.5 * (nlow + nhigh)
            return [np.ascontiguousarray(L + off, dtype=float) for L in loops]
        h *= 0.95
    raise _no_fit(name)


def _name_loops(name, loop, hole_loop, family, bold, letters):
    """The name as letter loops, fitted inside the outline shrunk by `NAME_MARGIN` and
    clipped below the hole, or ([], None) for a blank name; with the box of the letters
    so the pattern of cut-outs can stay clear of it."""
    text = str(name or "").strip()
    if not text:
        return [], None
    shrunk = _shrunk(loop, NAME_MARGIN)
    if shrunk is None:
        raise _no_fit(text)
    region = _clip_below(shrunk, float(hole_loop[:, 1].min()) - NAME_ROOM)
    if region is None:
        raise _no_fit(text)
    if letters is None:
        try:
            loops = name_list.fit_name(text, region, margin=0.0, family=family, bold=bold)
        except ValueError:                      # its message speaks of a label
            raise _no_fit(text) from None
    else:
        loops = _fit(text, region, letters)
    ink = np.concatenate(loops)
    return (loops, (float(ink[:, 0].min()), float(ink[:, 1].min()),
                    float(ink[:, 0].max()), float(ink[:, 1].max())))


def _dots(size, ring=0.30, centre=(0.0, 0.0)) -> list[np.ndarray]:
    """A ring of small circles, `ring` times the size from `centre` (0.6 of the size
    across by default)."""
    ring = float(ring) * float(size)
    dot = max(1.5, 0.05 * float(size))
    cx, cy = float(centre[0]), float(centre[1])
    return [_circle(dot, (cx + ring * math.cos(a), cy + ring * math.sin(a)))
            for a in math.pi / 8.0 + np.arange(8) * (math.pi / 4.0)]


def _stars(size) -> list[np.ndarray]:
    """Small five-pointed stars scattered on a hex grid over the ornament."""
    step = 0.24 * float(size)
    star = _star_loop(0.13 * size)
    row = step * math.sqrt(3.0) / 2.0
    reach = 0.5 * float(size) + step
    out = []
    n = int(math.ceil(reach / row))
    for j in range(-n, n + 1):
        y = j * row
        shift = 0.5 * step if j % 2 else 0.0
        for i in range(-n, n + 1):
            x = i * step + shift
            out.append(np.ascontiguousarray(star + np.array([x, y]), dtype=float))
    return out


def pattern(kind, loop, style, hole=None, name_box=None) -> list[np.ndarray]:
    """The optional cut-outs inside the ornament, as loops.

    "none" gives nothing, "dots" a ring of small circles at 0.6 of the size, "stars"
    small five-pointed stars on a hex grid and "snowflake" - for the bauble only - a
    small snowflake in the middle. Every cut-out that is not fully inside the outline
    shrunk by `PATTERN_ROOM`, that comes closer than that to the other cut-outs, to the
    hanging hole `hole` or to the name box `name_box` is left out.
    """
    style = str(style or "none").lower()
    if style == "none":
        return []
    if style not in ("dots", "stars", "snowflake"):
        raise ValueError(tr("The cut-outs of an ornament are none, dots, stars or a "
                            "snowflake."))
    p = np.asarray(loop, dtype=float)
    size = float(p[:, 1].max() - p[:, 1].min())
    region = _shrunk(p, PATTERN_ROOM)
    if region is None:
        return []
    if style == "snowflake":
        if kind != "bauble":
            return []
        candidates = [_snowflake_loop(0.45 * size)]
    elif style == "dots":
        # a narrow shape - the bell, the tree - does not hold the ring at 0.6 of its
        # size: the ring shrinks round the middle of the shape until most dots fit
        lo, hi = region.min(axis=0), region.max(axis=0)
        mid = 0.5 * (lo + hi)
        best = []
        for ring in (0.30, 0.26, 0.22, 0.18, 0.14):
            got = _keep(_dots(size, ring, mid), region, hole, name_box)
            if len(got) > len(best):
                best = got
            if len(got) >= 6:
                break
        return best
    else:
        candidates = _stars(size)
    return _keep(candidates, region, hole, name_box)


def _keep(candidates, region, hole, name_box) -> list[np.ndarray]:
    """The cut-outs of `candidates` that lie inside `region` and stay `PATTERN_ROOM`
    clear of the hanging hole, the name box and the cut-outs kept before them."""
    out = []
    for c in candidates:
        if not all(_point_in_poly(region, q) for q in c):
            continue
        if hole is not None and _gap(c, hole) < PATTERN_ROOM:
            continue
        if name_box is not None and _box_gap(c, name_box) < PATTERN_ROOM:
            continue
        if any(_gap(c, o) < PATTERN_ROOM for o in out):
            continue
        out.append(c)
    return out


# --------------------------------------------------------------------------
#  the ornament and the sheet
# --------------------------------------------------------------------------

def expand_year(text, year=None) -> str:
    """A list of names in which {year} stands for the year: the current one, or `year`."""
    y = str(int(year)) if year is not None else str(datetime.date.today().year)
    return str(text or "").replace("{year}", y)


def _cut_loops(kind, loop, style, hole_loop, engrave, name_box) -> list[np.ndarray]:
    """The cut loops of one ornament: the outline, the hanging hole and the pattern of
    cut-outs. The small snowflake is cut only on a bauble without a name: a name in the
    middle and a snowflake in the middle are one shape too many."""
    if str(style or "none").lower() == "snowflake" and engrave:
        return [loop, hole_loop]
    return [loop, hole_loop] + pattern(kind, loop, style, hole=hole_loop,
                                       name_box=name_box)


def ornament(kind, size=80.0, name="", hole_d=DEFAULT_HOLE_D, style="none", family=None,
             bold=False, letters=None) -> dict:
    """One ornament as data, centred on the origin.

    {"cut": the outline, the hanging hole and the pattern of cut-outs, "engrave": the
    letter loops of the name, "size": (w, h) of the outline}. `letters` is a callable
    (text, height) -> loops for the tests; by default the letters come from the font
    path `name_list` uses. A `ValueError` for a kind it does not know, a size outside
    30..400 mm, a hole outside 2..10 mm, no room for the hole or a name that does not
    fit - the message names the name.
    """
    loop = shape(kind, size)
    hole_d = float(hole_d)
    if not HOLE_MIN <= hole_d <= HOLE_MAX:
        raise ValueError(tr("The hanging hole is between {lo:g} and {hi:g} mm.").format(
            lo=HOLE_MIN, hi=HOLE_MAX))
    hole_loop = hanging_hole(loop, hole_d)
    engrave, name_box = _name_loops(name, loop, hole_loop, family, bold, letters)
    cut = _cut_loops(kind, loop, style, hole_loop, engrave, name_box)
    low, high = loop.min(axis=0), loop.max(axis=0)
    return {"cut": cut, "engrave": engrave,
            "size": (float(high[0] - low[0]), float(high[1] - low[1]))}


def sheet(kind, names, size=80.0, gap=4.0, area=None, hole_d=DEFAULT_HOLE_D, style="none",
          family=None, bold=False, letters=None) -> list[dict]:
    """One ornament per name, laid out in a grid like `name_list.tag_layout`: left to
    right and bottom to top, `gap` millimetres between the bounding boxes, within
    `area` (w, h) when there is one, the next sheet one sheet width plus the sheet
    spacing further on. A blank name gives a blank ornament; every entry has the same
    shape as one `ornament()`, with its loops already placed."""
    names = [str(n or "").strip() for n in (names or [])]
    loop = shape(kind, size)
    hole_d = float(hole_d)
    if not HOLE_MIN <= hole_d <= HOLE_MAX:
        raise ValueError(tr("The hanging hole is between {lo:g} and {hi:g} mm.").format(
            lo=HOLE_MIN, hi=HOLE_MAX))
    hole_loop = hanging_hole(loop, hole_d)
    low, high = loop.min(axis=0), loop.max(axis=0)
    out = []
    for _name, dx, dy in name_list.tag_layout(names, loop, max(0.0, float(gap)), area):
        place = np.array([dx, dy], dtype=float)
        engrave, name_box = _name_loops(_name, loop, hole_loop, family, bold, letters)
        cut = _cut_loops(kind, loop, style, hole_loop, engrave, name_box)
        out.append({"cut": [np.ascontiguousarray(L + place, dtype=float) for L in cut],
                    "engrave": [np.ascontiguousarray(L + place, dtype=float)
                                for L in engrave],
                    "size": (float(high[0] - low[0]), float(high[1] - low[1]))})
    return out