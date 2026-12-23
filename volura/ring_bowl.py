"""A bowl as a stack of rings of one sheet thickness, for the laser or the mill.

The classic segmented bowl: the outer profile of the bowl - a preset or points of your
own - is cut into rings of the thickness of your sheet, every ring one sheet of wood with
its outer and inner radius a little wider than the profile over its height, so sanding
the glued stack smooth reaches the profile from both sides. The bottom `base` rings are
solid discs - the foot of the bowl - and every ring gets its layer number engraved near
its outer edge and a short registration tick at angle 0, so the stack can be put back in
order and with the grain aligned.

The cut-outs of the rings are discs, so the smaller rings are nested inside the cut-outs
of the larger ones when they fit with a gap, greedy from the largest ring down; the ones
that fit nowhere stand in rows on the sheet. The result is the loops to cut, the loops to
engrave and how much sheet area the nesting saves, in millimetres with the lowest left
corner of the layout at the origin - the same kind of outline a layer of `slice_stack` is,
outer loops counter-clockwise and holes within them clockwise.

What goes wrong is a `ValueError` with a word the user can act on: a diameter, height,
sheet thickness or wall thickness outside its range, a wall too thick for the profile to
keep a hole, an unknown shape, points that do not go up in z and a number of sides that
is neither 0 nor 6 to 24.
"""
from __future__ import annotations

import math

import numpy as np

from .i18n import tr
from .slice_stack import _grid
from .vector2d import polygon_area

#: the points of a round ring
SEGMENTS = 128
#: mm: the height of the engraved layer number
LABEL_HEIGHT = 3.0
#: mm: the length and the width of the registration tick at angle 0
TICK_LENGTH = 4.0
TICK_WIDTH = 0.6
#: mm: the band of wall a ring needs for its number to fit
LABEL_BAND = 6.0

#: mm: the diameter over the rim of the bowl
MIN_DIAMETER, MAX_DIAMETER = 40.0, 600.0
#: mm: how high the bowl is
MIN_HEIGHT, MAX_HEIGHT = 10.0, 400.0
#: mm: the thickness of one sheet
MIN_T, MAX_T = 2.0, 25.0
#: mm: the thickness of the bowl wall
MIN_WALL, MAX_WALL = 3.0, 50.0

#: the profiles that come with the command
SHAPES = ("bowl", "dish", "vase", "cylinder", "cone")


# --------------------------------------------------------------------------
#  the profile of the bowl
# --------------------------------------------------------------------------

def _check_points(points) -> list:
    """The (r, z) points of a profile as floats, from the foot to the rim and up in z."""
    try:
        p = [(float(a), float(b)) for a, b in (points or [])]
    except (TypeError, ValueError):
        raise ValueError(tr("The points of the profile are (radius, height) pairs.")) from None
    if len(p) < 2:
        raise ValueError(tr("A points profile needs at least two points, from the foot to "
                            "the rim."))
    for r, _z in p:
        if not r > 0.0:
            raise ValueError(tr("The radii of the profile points must be bigger than nothing."))
    zs = [z for _r, z in p]
    if any(b <= a for a, b in zip(zs, zs[1:])):
        raise ValueError(tr("The points of the profile must go up in z, from the foot to the "
                            "rim."))
    return p


def _catmull_rom(pts, per_seg=32) -> np.ndarray:
    """Dense samples along the Catmull-Rom spline through `pts`, the ends held."""
    p = np.asarray(pts, dtype=float)
    if len(p) < 3:
        return p.copy()
    q = np.vstack([p[0], p, p[-1]])
    us = np.linspace(0.0, 1.0, per_seg, endpoint=False)
    out = []
    for i in range(len(p) - 1):
        p0, p1, p2, p3 = q[i], q[i + 1], q[i + 2], q[i + 3]
        out.append(0.5 * ((2.0 * p1) + (-p0 + p2) * us[:, None]
                          + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * (us ** 2)[:, None]
                          + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * (us ** 3)[:, None]))
    out.append(p[-1][None, :])
    return np.vstack(out)


def _spline_radius(pts, zg) -> np.ndarray:
    """The radius at the heights `zg` along the spline through the (r, z) points."""
    curve = _catmull_rom(pts)
    z, r = curve[:, 1], curve[:, 0]
    order = np.argsort(z, kind="stable")
    z, r = z[order], r[order]
    keep = np.concatenate(([True], np.diff(z) > 1e-9))
    return np.interp(zg, z[keep], r[keep])


def _outer_profile(shape, R, H, points):
    """(z0, z1, radius): the outer profile of the bowl, `radius(z)` in millimetres.

    The presets are a round bowl - a quarter ellipse from a foot of 0.4 R to R at the rim
    - a dish, the same kept shallow at 0.3 R high, a vase that bulges out to R at 0.4 H
    and narrows to 0.6 R at the top, a cylinder and a cone, all smoothed with a
    Catmull-Rom spline where the shape is a spline; `points` is a list of (r, z) of the
    user, smoothed the same way.
    """
    if points is not None:
        p = _check_points(points)
        z0, z1 = float(p[0][1]), float(p[-1][1])
        zg = np.linspace(z0, z1, 241)
        rg = _spline_radius(p, zg)
    elif shape in ("bowl", "dish"):
        H = 0.3 * R if shape == "dish" else H
        z0, z1 = 0.0, float(H)
        zg = np.linspace(z0, z1, 241)
        t = zg / float(H)
        rg = R - 0.6 * R * np.sqrt(np.clip(1.0 - t * t, 0.0, 1.0))
    elif shape == "vase":
        z0, z1 = 0.0, float(H)
        zg = np.linspace(z0, z1, 241)
        rg = _spline_radius([(0.45 * R, 0.0), (R, 0.4 * H), (0.6 * R, H)], zg)
    elif shape == "cylinder":
        z0, z1 = 0.0, float(H)
        zg = np.linspace(z0, z1, 241)
        rg = np.full(241, float(R))
    else:                                          # cone: 0.5 R at the bottom to R at the top
        z0, z1 = 0.0, float(H)
        zg = np.linspace(z0, z1, 241)
        rg = R * (0.5 + 0.5 * zg / float(H))

    def radius(z):
        return np.interp(np.asarray(z, dtype=float), zg, rg)

    return z0, z1, radius


# --------------------------------------------------------------------------
#  the rings
# --------------------------------------------------------------------------

def _ring_loop(radius, sides=0, hole=False) -> np.ndarray:
    """One boundary of a ring about the origin: a round loop or an n-gon of `radius` as its
    inradius, so the polygon still contains the circle; counter-clockwise, clockwise as a
    hole runs."""
    if sides:
        radius = float(radius) / math.cos(math.pi / int(sides))
        n = int(sides)
    else:
        radius = float(radius)
        n = SEGMENTS
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    loop = np.column_stack([radius * np.cos(t), radius * np.sin(t)])
    if (polygon_area(loop) > 0.0) == bool(hole):
        loop = loop[::-1]
    return np.ascontiguousarray(loop, dtype=float)


def _rings(z0, z1, radius, t, wall, sand, base, sides) -> list:
    """The rings of the bowl: one per layer of sheet, the outer and inner radius a little
    wider than the profile over the whole span of the layer, so sanding reaches it."""
    n = max(1, int(math.ceil((z1 - z0) / t - 1e-9)))
    rings = []
    for k in range(n):
        za, zb = z0 + k * t, min(z0 + (k + 1) * t, z1)
        rs = radius(np.linspace(za, zb, 33))
        outer = float(rs.max()) + sand
        if k < base:
            inner = None                          # the solid discs at the bottom
        else:
            inner = float((rs - wall).min()) - sand
            if inner <= 0.0:
                inner = None
        loops = [_ring_loop(outer, sides)]
        if inner is not None:
            loops.append(_ring_loop(inner, sides, hole=True))
        rings.append({"layer": k + 1, "outer": outer, "inner": inner,
                      "span": (za, zb), "loops": loops})
    return rings


# --------------------------------------------------------------------------
#  the rings on the sheet
# --------------------------------------------------------------------------

def _nest(rings, gap):
    """Which ring lies in whose cut-out, greedy from the largest down.

    A ring goes into the first hole of a placed ring that still fits it with `gap` of
    clearance - concentric with that ring - and takes that hole away; every ring, in a row
    or in a hole, offers its own cut-out to the rings after it. The result is the index of
    the ring every ring lies in - None for the rings that stand in a row - in the order of
    `rings`.
    """
    order = sorted(range(len(rings)), key=lambda i: -rings[i]["outer"])
    host_of = [None] * len(rings)
    free = []                                     # the rings whose hole is still free
    for i in order:
        big = rings[i]["outer"]
        for h in list(free):
            hole = rings[h]["inner"]
            if hole is not None and hole - gap >= big:
                host_of[i] = h
                free.remove(h)
                break
        free.append(i)
    return host_of


def _rows(rings, indices, gap) -> list:
    """The centres of the rings that stand in rows on the sheet, square-ish grid."""
    boxes = [(-rings[i]["outer"], -rings[i]["outer"], rings[i]["outer"], rings[i]["outer"])
             for i in indices]
    cols = max(1, int(math.ceil(math.sqrt(max(1, len(indices))))))
    shifts, _size = _grid(boxes, cols, gap)
    return list(shifts)


def _layout_area(cut) -> float:
    """The sheet area a layout takes: the bounding box of all its cut loops."""
    pts = np.vstack([np.asarray(loop, dtype=float) for loop in cut])
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    return float((x1 - x0) * (y1 - y0))


def _placed(rings, at) -> list:
    """The cut loops of every ring at its place on the sheet."""
    cut = []
    for ring, centre in zip(rings, at):
        shift = np.array([float(centre[0]), float(centre[1])])
        for loop in ring["loops"]:
            cut.append(np.ascontiguousarray(loop + shift, dtype=float))
    return cut


# --------------------------------------------------------------------------
#  the number and the registration tick
# --------------------------------------------------------------------------

def _label_loops(ring, letters) -> list:
    """The loops of the number of one ring, near its outer edge at 90 degrees, in the
    place of the ring on the sheet; none when the band of wall is too thin for it."""
    outer, inner = ring["outer"], ring["inner"]
    if inner is None:
        mid = outer - 4.0
    elif outer - inner >= LABEL_BAND:
        mid = 0.5 * (outer + inner)
    else:
        return []
    glyphs = letters(str(ring["layer"]), LABEL_HEIGHT)
    if not glyphs:
        return []
    shift = np.array([float(ring["at"][0]), float(ring["at"][1])])
    pts = np.vstack([np.asarray(q, dtype=float) for q in glyphs])
    low, high = pts.min(axis=0), pts.max(axis=0)
    want = np.array([0.0, mid]) - 0.5 * (low + high)
    return [np.ascontiguousarray(np.asarray(q, dtype=float) + want + shift, dtype=float)
            for q in glyphs]


def _tick_loops(ring) -> list:
    """The short registration tick of one ring: a 4 mm engraved line at angle 0, from its
    outer edge inwards, in the place of the ring on the sheet."""
    outer, inner = ring["outer"], ring["inner"]
    x1 = outer
    x0 = outer - TICK_LENGTH
    if inner is not None and x0 < inner + 0.5:
        x0 = inner + 0.5
    if x1 - x0 < 1.0:
        return []
    half = 0.5 * TICK_WIDTH
    shift = np.array([float(ring["at"][0]), float(ring["at"][1])])
    return [np.ascontiguousarray(np.array([[x0, -half], [x1, -half],
                                           [x1, half], [x0, half]]) + shift, dtype=float)]


# --------------------------------------------------------------------------
#  the bowl as rings
# --------------------------------------------------------------------------

def ring_bowl(shape="bowl", diameter=180.0, height=80.0, t=6.0, wall=8.0, sand=1.0,
              base=1, sides=0, points=None, nest=True, gap=3.0, label=True,
              letters=None) -> dict:
    """A bowl profile as a stack of rings of one sheet thickness, laid out on the sheet.

    `shape` is one of the presets - "bowl", "dish" (always 0.3 R high), "vase",
    "cylinder", "cone" - or `points`, a list of (r, z) of the user, smoothed with a
    Catmull-Rom spline. `diameter` is over the rim, `t` the thickness of one sheet, `wall`
    the thickness of the bowl wall measured horizontally, `sand` the extra every ring gets
    to sand the stack smooth, `base` the solid discs at the bottom, `sides` 0 for round
    rings or 6 to 24 for faceted ones, `nest` lays the smaller rings inside the cut-outs
    of the larger ones with `gap` of clearance, `label` engraves the number of every ring
    with `letters` (a callable of the text and its height in millimetres that gives the
    outlines; the font of `fonts` by default), and the registration tick at angle 0 is
    engraved on every ring either way.

    The result: "rings" the metadata of every ring with its loops about its own centre,
    "cut" the loops laid out on the sheet, "engrave" the numbers and the ticks at their
    places, "size" the (width, height) of the layout, "saved" the share of the sheet area
    the nesting saves over rings in rows, and "profile" the outer and inner (r, z) of the
    bowl for a preview.
    """
    diameter = float(diameter)
    if not MIN_DIAMETER <= diameter <= MAX_DIAMETER:
        raise ValueError(tr("The diameter must be between 40 and 600 mm."))
    R = diameter / 2.0
    t = float(t)
    if not MIN_T <= t <= MAX_T:
        raise ValueError(tr("The sheet thickness must be between 2 and 25 mm."))
    wall = float(wall)
    if not MIN_WALL <= wall <= MAX_WALL:
        raise ValueError(tr("The wall thickness must be between 3 and 50 mm."))
    sand = float(sand)
    if sand < 0.0:
        raise ValueError(tr("The sanding allowance cannot be negative."))
    gap = float(gap)
    if gap < 0.0:
        raise ValueError(tr("The rings cannot stand closer together than nothing apart."))
    sides = int(sides)
    if sides != 0 and not 6 <= sides <= 24:
        raise ValueError(tr("The rings are round with 0 sides or faceted with 6 to 24 sides."))
    base = int(base)
    if base < 0:
        raise ValueError(tr("The number of base layers cannot be negative."))
    if points is not None:
        z0, z1, radius = _outer_profile("points", R, 0.0, points)
        if not MIN_HEIGHT <= z1 - z0 <= MAX_HEIGHT:
            raise ValueError(tr("The height must be between 10 and 400 mm."))
    elif shape not in SHAPES:
        raise ValueError(tr("There is no shape \"{name}\": choose a bowl, dish, vase, "
                            "cylinder or cone, or give points of your own.").format(name=shape))
    elif shape == "dish":
        z0, z1, radius = _outer_profile("dish", R, 0.0, None)
    else:
        height = float(height)
        if not MIN_HEIGHT <= height <= MAX_HEIGHT:
            raise ValueError(tr("The height must be between 10 and 400 mm."))
        z0, z1, radius = _outer_profile(shape, R, height, None)
    zg = np.linspace(z0, z1, 481)
    if wall + sand > float(radius(zg).min()):
        raise ValueError(tr("The wall is too thick for this bowl: the foot would keep no "
                            "hole."))
    n = max(1, int(math.ceil((z1 - z0) / t - 1e-9)))
    if base >= n:
        raise ValueError(tr("The base layers would fill the whole bowl: choose fewer base "
                            "layers or a thinner sheet."))
    rings = _rings(z0, z1, radius, t, wall, sand, base, sides)
    row_at = _rows(rings, list(range(len(rings))), gap)
    if nest:
        host_of = _nest(rings, gap)
        at = [None] * len(rings)
        spare = [i for i in range(len(rings)) if host_of[i] is None]
        for i, shift in zip(spare, _rows(rings, spare, gap)):
            at[i] = shift
        for i in sorted(range(len(rings)), key=lambda i: -rings[i]["outer"]):
            if host_of[i] is not None:
                at[i] = at[host_of[i]]
    else:
        at = row_at
    for ring, centre in zip(rings, at):
        ring["at"] = (float(centre[0]), float(centre[1]))
    cut = _placed(rings, at)
    saved = 0.0
    if nest and cut:
        area = _layout_area(cut)
        whole = _layout_area(_placed(rings, row_at))
        if whole > 0.0:
            saved = max(0.0, 1.0 - area / whole)
    engrave = []
    if label:
        if letters is None:
            from . import fonts

            def letters(text, height):
                return fonts.text_loops(str(text or ""), None, float(height), False)
        for ring in rings:
            engrave.extend(_label_loops(ring, letters))
    for ring in rings:
        engrave.extend(_tick_loops(ring))
    zp = np.linspace(z0, z1, 129)
    rp = radius(zp)
    profile = {"outer": [(float(r), float(z)) for r, z in zip(rp, zp)],
               "inner": [(float(r - wall), float(z)) for r, z in zip(rp, zp)]}
    pts = np.vstack(cut)
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    return {"rings": rings, "cut": cut, "engrave": engrave,
            "size": (float(x1 - x0), float(y1 - y0)), "saved": saved, "profile": profile}