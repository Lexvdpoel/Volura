"""Funnel adapters: the computational core of an open loft between two outlines.

No Qt in this file. It gives the funnel as one manifold, so it can be tested on its own and
reused in the model and the export.

A **funnel adapter** is a hollow tube whose opening changes from one closed outline at the
bottom to another closed outline at the top. The two outlines are resampled by arc length to
the same number of points, counter-clockwise, starting near the positive x axis; no convex hull
is taken, so a drawn outline keeps its concavities. The bottom outline is the inside at
``z = spigot_bottom``, the top one the inside at ``z = spigot_bottom + height``. The wall is
``wall`` millimetres along the outward normal of every ring, cut with a mitre limit so a sharp
corner cannot shoot away. The result is open at both ends, with a straight spigot of the bottom
outline below the loft and a straight spigot of the top outline above it when those heights ask
for one.

A **smooth** flare eases the shape through the height with the usual smoothstep, so the wall
starts and ends gently; a **linear** flare moves every point straight from the bottom outline to
the top one. ``offset`` moves the top outline sideways and ``angle`` twists it round the z axis.
The printable end is the one on which every wall leans no more than 45 degrees away from the
bed. When the other end does that better, the solid is stood on that end instead. A funnel that
needs support whichever way it stands is still built; its summary says where the support is.
"""
from __future__ import annotations

import math

import numpy as np

import manifold3d as mf

from .i18n import tr
from .vector2d import polygon_area

#: the number of points every outline is brought back to
POINTS = 128
#: mm, the wall that leaves a funnel that is neither fragile nor heavy
WALL_DEFAULT = 1.6
WALL_MIN, WALL_MAX = 0.8, 6.0
#: degrees from the vertical at which a wall still prints without support
OVERHANG_LIMIT = 45.0
#: the largest move, as a multiple of the wall, one outline point may make in a mitre
MITER_LIMIT = 3.0
#: the shortest and tallest loft between the two spigots, and the tallest spigot
HEIGHT_MIN, HEIGHT_MAX = 1.0, 500.0
SPIGOT_MIN, SPIGOT_MAX = 0.0, 100.0
#: the most an outline may move sideways or twist while keeping the loft predictable
OFFSET_MAX = 250.0
ANGLE_MAX = 180.0
#: mm, the largest outline this part is meant for
SIZE_MAX = 1000.0
#: mm, the grid of a loft: about this millimetres of height per ring
RING_STEP = 0.75
#: numerical guards, in millimetres and square millimetres
EPS = 1e-7
AREA_EPS = 1e-5
#: the wall triangles of the mesh, so an overhang can be asked of the outside or of the bore
K_OUTSIDE, K_BORE, K_END = 0, 1, 2
#: g/cm3 of the common printing plastics, used to show what a funnel weighs
GRAMS_PER_CM3 = 1.24
#: the outline kinds the dialog can ask for
OUTLINE_KINDS = ("circle", "rect", "drawn")

def _clamp(value, lo, hi):
    return max(lo, min(hi, float(value)))


def _number(value, lo, hi):
    """A number of the funnel, clamped to what prints; anything but a number is refused."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        v = math.nan
    if not math.isfinite(v):
        raise ValueError(tr("the sizes of a funnel must be numbers"))
    return _clamp(v, lo, hi)


def _value(kw, *names):
    """The first keyword a dialog gave for one size, or None when it gave none."""
    for name in names:
        if name in kw and kw[name] is not None:
            return kw[name]
    return None


def _finite(points) -> bool:
    q = np.asarray(points, dtype=float)
    return bool(q.ndim == 2 and q.shape[1] == 2 and len(q) and np.isfinite(q).all())


def _closed(points) -> np.ndarray:
    """The points as a counter-clockwise loop, without a repeated first point."""
    q = np.asarray(points, dtype=float)
    if not _finite(q):
        raise ValueError(tr("a drawn funnel outline needs at least three points"))
    out = [q[0]]
    for p in q[1:]:
        if np.linalg.norm(p - out[-1]) > EPS:
            out.append(p)
    if len(out) > 1 and np.linalg.norm(out[-1] - out[0]) <= EPS:
        out.pop()
    if len(out) < 3:
        raise ValueError(tr("a drawn funnel outline needs at least three points"))
    q = np.asarray(out, dtype=float)
    if polygon_area(q) < 0.0:
        q = q[::-1]
    return np.ascontiguousarray(q)


def _near(a, b) -> bool:
    return math.hypot(a[0] - b[0], a[1] - b[1]) <= EPS


def _between(a, b, q) -> bool:
    return (min(a[0], b[0]) - EPS <= q[0] <= max(a[0], b[0]) + EPS and
            min(a[1], b[1]) - EPS <= q[1] <= max(a[1], b[1]) + EPS)


def _orient(a, b, c) -> float:
    return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def _crosses(a, b, c, d) -> bool:
    """Whether two segments cross or overlap; sharing an end point is not a crossing."""
    o1, o2 = _orient(a, b, c), _orient(a, b, d)
    o3, o4 = _orient(c, d, a), _orient(c, d, b)
    if abs(o1) <= EPS and _between(a, b, c):
        return not (_near(a, c) or _near(b, c))
    if abs(o2) <= EPS and _between(a, b, d):
        return not (_near(a, d) or _near(b, d))
    if abs(o3) <= EPS and _between(c, d, a):
        return not (_near(c, a) or _near(d, a))
    if abs(o4) <= EPS and _between(c, d, b):
        return not (_near(c, b) or _near(d, b))
    return (o1 > EPS) != (o2 > EPS) and (o3 > EPS) != (o4 > EPS)


def _convex(q) -> bool:
    """Whether every corner turns the same way; the outside of a convex ring cannot fold."""
    n = len(q)
    seen = 0
    for i in range(n):
        side = _orient(q[i], q[(i + 1) % n], q[(i + 2) % n])
        if abs(side) > EPS:
            sign = 1 if side > 0.0 else -1
            if seen and sign != seen:
                return False
            seen = sign
    return True


def _simple(q) -> bool:
    """Whether the counter-clockwise loop has neither zero-length edges nor a crossing."""
    if not _finite(q) or len(q) < 3 or abs(polygon_area(q)) <= AREA_EPS:
        return False
    n = len(q)
    edge = np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1)
    if (edge <= EPS).any():
        return False
    if _convex(q):
        return True
    lo = np.minimum(q, np.roll(q, -1, axis=0))
    hi = np.maximum(q, np.roll(q, -1, axis=0))
    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            if (hi[i][0] + EPS < lo[j][0] or lo[i][0] - EPS > hi[j][0] or
                    hi[i][1] + EPS < lo[j][1] or lo[i][1] - EPS > hi[j][1]):
                continue
            if _crosses(q[i], q[(i + 1) % n], q[j], q[(j + 1) % n]):
                return False
    return True


def _ring(q) -> np.ndarray:
    """A valid funnel outline: closed, counter-clockwise and without a crossing."""
    q = _closed(q)
    if not _simple(q):
        raise ValueError(tr("the funnel outline crosses itself"))
    return q


def _start_near_x(q: np.ndarray) -> np.ndarray:
    """The same loop, rolled so that its first point lies nearest the positive x axis."""
    c = q.mean(axis=0)
    r = q - c
    angle = np.abs(np.arctan2(r[:, 1], r[:, 0]))
    best, best_a = 0, float(angle[0])
    for i in range(1, len(q)):
        if angle[i] < best_a - EPS or (abs(angle[i] - best_a) <= EPS and r[i, 0] > r[best, 0]):
            best, best_a = i, float(angle[i])
    return np.roll(q, -best, axis=0)


def _resample(q: np.ndarray, count: int) -> np.ndarray:
    """The loop brought to `count` points by arc length, keeping corners when there is room."""
    count = max(3, int(count))
    n = len(q)
    edge = np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1)
    total = float(edge.sum())
    if total <= EPS:
        raise ValueError(tr("the funnel outline has no size"))

    if n <= count:
        extra = count - n
        base = np.floor(extra * edge / total).astype(int) if extra else np.zeros(n, dtype=int)
        left = int(extra - base.sum())
        if left > 0:
            frac = extra * edge / total - base
            for i in np.argsort(frac)[::-1][:left]:
                base[i] += 1
        out = []
        for i in range(n):
            out.append(q[i])
            a, b = q[i], q[(i + 1) % n]
            for k in range(base[i]):
                out.append(a + ((k + 1) / float(base[i] + 1)) * (b - a))
        q = np.asarray(out, dtype=float)[:count]
    else:
        cum = np.concatenate([[0.0], np.cumsum(edge)])
        at = np.linspace(0.0, total, count, endpoint=False)
        seg = np.clip(np.searchsorted(cum, at, side="right") - 1, 0, n - 1)
        out = np.empty((count, 2), dtype=float)
        for i, s in enumerate(seg):
            length = float(edge[s])
            if length <= EPS:
                out[i] = q[s]
            else:
                t = float(np.clip((at[i] - cum[s]) / length, 0.0, 1.0))
                out[i] = q[s] + t * (q[(s + 1) % n] - q[s])
        q = out

    q = _start_near_x(q)
    if not _simple(q):
        raise ValueError(tr("the funnel outline crosses itself"))
    return np.ascontiguousarray(q)


def _circle(diameter: float, count: int = POINTS) -> np.ndarray:
    d = max(EPS, float(diameter))
    a = np.linspace(0.0, 2.0 * math.pi, max(3, int(count)), endpoint=False)
    return np.column_stack([0.5 * d * np.cos(a), 0.5 * d * np.sin(a)])


def _rect(width: float, height: float) -> np.ndarray:
    w, h = max(EPS, float(width)), max(EPS, float(height))
    return np.array([[-0.5 * w, -0.5 * h], [0.5 * w, -0.5 * h],
                     [0.5 * w, 0.5 * h], [-0.5 * w, 0.5 * h]], dtype=float)


def outline(kind: str, **kw) -> np.ndarray:
    """One resampled funnel outline: a circle, a rectangle or a drawn closed path."""
    kind = str(kind).strip().lower()
    if kind == "circle":
        diameter = _value(kw, "diameter", "d")
        radius = _value(kw, "radius", "r")
        if diameter is None and radius is not None:
            diameter = 2.0 * float(radius)
        if diameter is None:
            raise ValueError(tr("a round funnel outline needs a diameter"))
        q = _circle(_number(diameter, EPS, SIZE_MAX), POINTS)
    elif kind == "rect":
        width = _value(kw, "width", "w")
        height = _value(kw, "height", "h")
        if width is None or height is None:
            raise ValueError(tr("a rectangular funnel outline needs a width and a height"))
        q = _rect(_number(width, EPS, SIZE_MAX), _number(height, EPS, SIZE_MAX))
    elif kind == "drawn":
        q = _value(kw, "points", "path", "pts")
        if q is None or not _finite(getattr(q, "pts", q)):
            raise ValueError(tr("a drawn funnel outline needs at least three points"))
        q = np.asarray(getattr(q, "pts", q), dtype=float)
    else:
        raise ValueError(tr("the outlines of a funnel must be circles, rectangles or drawn outlines"))
    return _resample(_ring(q), POINTS)


def _prepare(q) -> np.ndarray:
    """An outline passed to `loft`, also when it comes straight from the worksheet."""
    return _resample(_ring(getattr(q, "pts", q)), POINTS)

def _offset_ring(q: np.ndarray, d: float) -> np.ndarray:
    """The same ring moved `d` millimetres outwards, mitre-limited at every corner."""
    if abs(float(d)) <= EPS:
        return q.copy()
    try:
        xs = mf.CrossSection([q]).offset(float(d), mf.JoinType.Miter, MITER_LIMIT)
    except Exception:
        raise ValueError(tr("the wall of the funnel is too thick for its outline")) from None
    polys = xs.to_polygons()
    if not polys:
        raise ValueError(tr("the wall of the funnel is too thick for its outline"))
    outer = max(polys, key=lambda p: abs(polygon_area(np.asarray(p, dtype=float))))
    outer = _closed(outer)
    if abs(polygon_area(outer)) <= AREA_EPS:
        raise ValueError(tr("the wall of the funnel is too thick for its outline"))
    outer = _resample(outer, POINTS)
    if not _simple(outer):
        raise ValueError(tr("the funnel outline crosses itself"))
    return outer


def _interpolate(bottom: np.ndarray, top: np.ndarray, t: float, offset, angle: float) -> np.ndarray:
    """The inner ring at the flare fraction `t` between the two outlines."""
    a = math.radians(float(angle))
    c, s = math.cos(a), math.sin(a)
    rot = top @ np.array([[c, -s], [s, c]], dtype=float)
    shift = np.asarray(offset, dtype=float) * float(t)
    return (1.0 - float(t)) * bottom + float(t) * (rot + shift)


def _flare_fraction(t: float, flare: str) -> float:
    """How far the top outline has been reached at the height fraction `t`."""
    if flare == "linear":
        return float(t)
    return float(t * t * (3.0 - 2.0 * t))


def _grid(spigot_bottom: float, height: float, spigot_top: float) -> tuple[list, list]:
    """The heights and flare fractions of every ring, with the straight spigots at both ends."""
    z0, h, z1 = float(spigot_bottom), float(height), float(spigot_top)
    total = z0 + h + z1
    rows = max(3, min(256, int(math.ceil(h / RING_STEP)) + 1))
    zs, ts = [], []

    def add(z: float, t: float):
        if not zs or abs(zs[-1] - z) > EPS:
            zs.append(float(z))
            ts.append(float(t))

    if z0 > EPS:
        add(0.0, 0.0)
    for u in np.linspace(0.0, 1.0, rows):
        add(z0 + h * float(u), float(u))
    if z1 > EPS:
        add(z0 + h, 1.0)
        add(total, 1.0)
    return zs, ts


def _rings(bottom: np.ndarray, top: np.ndarray, zs, ts, wall: float,
           offset, angle: float, flare: str):
    """The inner and outer ring at every height; the wall is the outward normal distance."""
    inner, outer = [], []
    for t in ts:
        try:
            q = _ring(_interpolate(bottom, top, _flare_fraction(t, flare), offset, angle))
        except ValueError:
            raise ValueError(tr("the funnel outline crosses itself")) from None
        inner.append(q)
        outer.append(_offset_ring(q, wall))
    return inner, outer, list(zs)


def _mesh_solid(verts: np.ndarray, tris: np.ndarray) -> mf.Manifold:
    """A manifold from a triangle soup, turned around if the normals came out inward."""
    v = np.ascontiguousarray(np.asarray(verts, dtype=float), dtype=np.float64)
    t = np.ascontiguousarray(np.asarray(tris, dtype=np.uint64), dtype=np.uint64)
    m = mf.Manifold(mf.Mesh64(vert_properties=v, tri_verts=t))
    if m.status() != mf.Error.NoError or m.volume() <= 0.0:
        m = mf.Manifold(mf.Mesh64(vert_properties=v, tri_verts=t[:, ::-1]))
    return m


def _annular_loft(inner: list[np.ndarray], outer: list[np.ndarray], z: list[float]):
    """The closed wall between a row of inner and outer rings, as a triangle soup."""
    n = len(inner[0])
    verts, tris, kinds, starts = [], [], [], []
    for q, p, zz in zip(inner, outer, z):
        o0 = len(verts)
        verts.extend(np.column_stack([p, np.full(n, float(zz))]))
        i0 = len(verts)
        verts.extend(np.column_stack([q, np.full(n, float(zz))]))
        starts.append((o0, i0))

    def quad(a, b, c, d, kind):
        tris.extend([(a, b, c), (a, c, d)])
        kinds.extend([kind, kind])

    for (o0, i0), (o1, i1) in zip(starts, starts[1:]):
        for k in range(n):
            nk = (k + 1) % n
            quad(o0 + k, o0 + nk, o1 + nk, o1 + k, K_OUTSIDE)
            quad(i0 + nk, i0 + k, i1 + k, i1 + nk, K_BORE)
    o0, i0 = starts[0]
    o1, i1 = starts[-1]
    for k in range(n):
        nk = (k + 1) % n
        quad(o0 + k, i0 + k, i0 + nk, o0 + k, K_END)
        tris.pop()
        kinds.pop()
        tris.append((o0 + k, i0 + nk, o0 + nk))
        kinds.append(K_END)
        quad(o1 + k, i1 + nk, i1 + k, o1 + k, K_END)
        tris.pop()
        kinds.pop()
        tris.append((o1 + k, o1 + nk, i1 + nk))
        kinds.append(K_END)
    return (np.asarray(verts), np.asarray(tris, dtype=np.uint64),
            np.asarray(kinds, dtype=np.int8))


def _triangles(m: mf.Manifold):
    """The unit normals and centres of all triangles, pointing out of the part."""
    mesh = m.to_mesh64()
    v = np.asarray(mesh.vert_properties, dtype=float)[:, :3]
    t = np.asarray(mesh.tri_verts, dtype=np.int64).reshape(-1, 3)
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    n = np.cross(b - a, c - a)
    length = np.linalg.norm(n, axis=1)
    keep = length > EPS
    n[keep] /= length[keep][:, None]
    n[~keep] = 0.0
    return n, (a + b + c) / 3.0


def _soup_faces(verts: np.ndarray, tris: np.ndarray, kinds: np.ndarray) -> dict:
    """The centres and outward normals of the triangles of the loft, still in build order."""
    v = np.asarray(verts, dtype=float)
    t = np.asarray(tris, dtype=np.int64)
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    cr = np.cross(b - a, c - a)
    if float(np.einsum("ij,ij->i", a, cr).sum()) <= 0.0:
        cr = -cr
    n = np.zeros_like(cr)
    length = np.linalg.norm(cr, axis=1)
    ok = length > EPS
    n[ok] = cr[ok] / length[ok, None]
    return {"normals": n, "centroids": (a + b + c) / 3.0, "kinds": np.asarray(kinds),
            "top": float(((a + b + c) / 3.0)[:, 2].max())}


def _overhang_faces(faces: dict, wanted: tuple[int, ...], turned: bool = False) -> dict:
    """The overhang of the tagged wall triangles, also after the funnel has been stood on its
    top end. The soup is turned by hand because a built manifold may reorder its triangles."""
    n = faces["normals"]
    c = faces["centroids"]
    if turned:
        n = n * np.array([1.0, -1.0, -1.0])
        c = c * np.array([1.0, -1.0, -1.0])
        c = c.copy()
        c[:, 2] += faces["top"]
    keep = (c[:, 2] > EPS) & (n[:, 2] < -EPS)
    keep &= np.isin(faces["kinds"], wanted)
    if not keep.any():
        return {"angle": 0.0, "location": (0.0, 0.0, 0.0)}
    angle = np.degrees(np.arcsin(np.clip(-n[keep, 2], 0.0, 1.0)))
    k = int(np.argmax(angle))
    return {"angle": float(angle[k]), "location": tuple(float(x) for x in c[keep][k])}


def _seated(m: mf.Manifold) -> mf.Manifold:
    """The same solid moved down to the bed, as a turned funnel needs before it is measured."""
    lo = float(np.asarray(m.bounding_box())[2])
    return m if abs(lo) <= EPS else m.translate((0.0, 0.0, -lo))


def _opening_area(q: np.ndarray) -> float:
    return abs(float(polygon_area(np.asarray(q, dtype=float))))


def _overhang(m: mf.Manifold) -> dict:
    """The steepest wall that leans over, ignoring the face that stands on the bed."""
    n, c = _triangles(m)
    keep = (c[:, 2] > EPS) & (n[:, 2] < -EPS)
    if not keep.any():
        return {"angle": 0.0, "location": (0.0, 0.0, 0.0)}
    angle = np.degrees(np.arcsin(np.clip(-n[keep, 2], 0.0, 1.0)))
    k = int(np.argmax(angle))
    return {"angle": float(angle[k]),
            "location": tuple(float(x) for x in c[keep][k])}


def _offset(value) -> np.ndarray:
    """The sideways move of the top outline, refusing anything that is not a pair of numbers."""
    try:
        q = np.asarray(value, dtype=float).reshape(2)
    except (TypeError, ValueError):
        raise ValueError(tr("the sizes of a funnel must be numbers")) from None
    if not np.isfinite(q).all():
        raise ValueError(tr("the sizes of a funnel must be numbers"))
    return q


def _geometry(bottom, top, height, wall, offset, angle, spigot_bottom, spigot_top, flare) -> dict:
    """The clamped numbers of a funnel, prepared once for the solid and the summary."""
    try:
        hv = float(height)
    except (TypeError, ValueError):
        raise ValueError(tr("the sizes of a funnel must be numbers")) from None
    if not math.isfinite(hv) or hv <= EPS:
        raise ValueError(tr("the height of a funnel must be a positive number"))
    h = _number(hv, HEIGHT_MIN, HEIGHT_MAX)
    flare = str(flare).strip().lower()
    if flare not in ("smooth", "linear"):
        raise ValueError(tr("a funnel flares either smoothly or in a straight line"))
    off = _offset(offset)
    return {"bottom": _prepare(bottom), "top": _prepare(top), "height": h,
            "wall": _number(wall, WALL_MIN, WALL_MAX),
            "offset": np.array([_number(off[0], -OFFSET_MAX, OFFSET_MAX),
                                _number(off[1], -OFFSET_MAX, OFFSET_MAX)], dtype=float),
            "angle": _number(angle, -ANGLE_MAX, ANGLE_MAX),
            "spigot_bottom": _number(spigot_bottom, SPIGOT_MIN, SPIGOT_MAX),
            "spigot_top": _number(spigot_top, SPIGOT_MIN, SPIGOT_MAX),
            "flare": flare}


def validate(bottom, top, height=50.0, wall=WALL_DEFAULT, offset=(0.0, 0.0), angle=0.0,
             spigot_bottom=0.0, spigot_top=0.0, flare="smooth") -> dict:
    """The numbers of a funnel checked, the wall included, but without making the solid."""
    g = _geometry(bottom, top, height, wall, offset, angle, spigot_bottom, spigot_top, flare)
    _rings(g["bottom"], g["top"], *_grid(g["spigot_bottom"], g["height"], g["spigot_top"]),
           g["wall"], g["offset"], g["angle"], g["flare"])
    return g


def _build(g: dict, with_faces: bool = False):
    """The loft exactly as its numbers ask for it, before it is turned to the printable end."""
    inner, outer, z = _rings(g["bottom"], g["top"], *_grid(g["spigot_bottom"], g["height"],
                                                           g["spigot_top"]), g["wall"],
                            g["offset"], g["angle"], g["flare"])
    if len(z) < 2:
        raise ValueError(tr("the height of a funnel must be a positive number"))
    verts, tris, kinds = _annular_loft(inner, outer, z)
    faces = _soup_faces(verts, tris, kinds)
    m = _mesh_solid(verts, tris)
    if m.status() != mf.Error.NoError or m.is_empty() or m.volume() <= 0.0:
        raise ValueError(tr("the funnel is not a valid volume"))
    return (m, faces) if with_faces else m


def plan(bottom, top, height=50.0, wall=WALL_DEFAULT, offset=(0.0, 0.0), angle=0.0,
         spigot_bottom=0.0, spigot_top=0.0, flare="smooth") -> dict:
    """The printable funnel and the numbers of its summary.

    The solid is first built with the bottom outline on the bed. The outside of the wall decides
    whether the funnel prints; the bore is measured too, because a funnel that narrows towards
    the bed can still need support there. When neither end prints, the end with the smallest
    overhang is chosen (and the wider opening wins an exact tie), but the funnel is still built
    and the summary says that it needs support.
    """
    g = _geometry(bottom, top, height, wall, offset, angle, spigot_bottom, spigot_top, flare)
    m, faces = _build(g, True)
    m = _seated(m)
    support = _overhang_faces(faces, (K_OUTSIDE, K_BORE))
    down = "bottom"
    if support["angle"] > OVERHANG_LIMIT + 1e-3:
        turned = _seated(m.rotate((180.0, 0.0, 0.0)))
        other = _overhang_faces(faces, (K_OUTSIDE, K_BORE), True)
        if (other["angle"] < support["angle"] - 1e-3 or
                (abs(other["angle"] - support["angle"]) <= 1e-3 and
                 _opening_area(g["top"]) > _opening_area(g["bottom"]) + AREA_EPS)):
            m, support, down = turned, other, "top"
    turned = down == "top"
    wall_angle = _overhang_faces(faces, (K_OUTSIDE,), turned)
    volume = float(m.volume())
    return {"manifold": m, "down": down, "height": g["spigot_bottom"] + g["height"] + g["spigot_top"],
            "loft_height": g["height"], "steepest_angle": wall_angle["angle"],
            "steepest_location": wall_angle["location"],
            "overhang_angle": support["angle"], "overhang_location": support["location"],
            "needs_support": support["angle"] > OVERHANG_LIMIT + 1e-3,
            "volume": volume, "grams": volume / 1000.0 * GRAMS_PER_CM3}


def loft(bottom, top, height=50.0, wall=WALL_DEFAULT, offset=(0.0, 0.0), angle=0.0,
         spigot_bottom=0.0, spigot_top=0.0, flare="smooth") -> mf.Manifold:
    """One printable funnel: a hollow loft open at both ends, stood on its printable end."""
    return plan(bottom, top, height, wall, offset, angle, spigot_bottom, spigot_top,
                flare)["manifold"]


def summary(bottom, top, height=50.0, wall=WALL_DEFAULT, offset=(0.0, 0.0), angle=0.0,
            spigot_bottom=0.0, spigot_top=0.0, flare="smooth") -> dict:
    """What the funnel is like to print: openings, height, wall angle, weight and printing end."""
    p = plan(bottom, top, height, wall, offset, angle, spigot_bottom, spigot_top, flare)
    return {"open_bottom": True, "open_top": True, "height": p["height"],
            "loft_height": p["loft_height"], "down": p["down"],
            "steepest_angle": p["steepest_angle"], "steepest_location": p["steepest_location"],
            "overhang_angle": p["overhang_angle"], "overhang_location": p["overhang_location"],
            "needs_support": p["needs_support"], "volume": p["volume"], "grams": p["grams"]}


def _ring_normals(q: np.ndarray) -> np.ndarray:
    """The outward normal of every point of a counter-clockwise ring, bisected at corners."""
    q = np.asarray(q, dtype=float)
    e = np.roll(q, -1, axis=0) - q
    length = np.linalg.norm(e, axis=1)
    edge = np.zeros_like(e)
    ok = length > EPS
    edge[ok, 0] = e[ok, 1] / length[ok]
    edge[ok, 1] = -e[ok, 0] / length[ok]
    previous = np.roll(edge, 1, axis=0) * np.roll(length, 1)[:, None]
    n = edge * length[:, None] + previous
    out = n.copy()
    norm = np.linalg.norm(n, axis=1)
    good = norm > EPS
    out[good] = n[good] / norm[good, None]
    fallback = norm <= EPS
    edge_norm = np.linalg.norm(edge, axis=1)
    use = fallback & (edge_norm > EPS)
    out[use] = edge[use]
    if (~use).any():
        out[~use] = (0.0, 1.0)
    return out


def _surface_overhang(points: np.ndarray, bore: bool = False) -> dict:
    """The steepest overhang of one wall surface made from a row of rings in order."""
    points = np.asarray(points, dtype=float)
    if len(points) < 2:
        return {"angle": 0.0, "location": (0.0, 0.0, 0.0)}
    a, b = points[:-1], np.roll(points[:-1], -1, axis=1)
    c, d = np.roll(points[1:], -1, axis=1), points[1:]
    if bore:
        tri = np.concatenate([(b, a, d), (b, d, c)], axis=0)
    else:
        tri = np.concatenate([(a, b, c), (a, c, d)], axis=0)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    cent = tri.mean(axis=1)
    area = np.linalg.norm(n, axis=1)
    keep = (cent[:, 2] > EPS) & (n[:, 2] < -EPS) & (area > EPS)
    if not keep.any():
        return {"angle": 0.0, "location": (0.0, 0.0, 0.0)}
    angle = np.degrees(np.arcsin(np.clip(-n[keep, 2] / area[keep], 0.0, 1.0)))
    k = int(np.argmax(angle))
    return {"angle": float(angle[k]), "location": tuple(float(x) for x in cent[keep][k])}


def summary_text(s: dict) -> str:
    """The summary as the lines the dialog shows."""
    end = (tr("Prints with the bottom end down") if s["down"] == "bottom"
           else tr("Prints with the top end down"))
    if s.get("needs_support"):
        _, _, z = s.get("overhang_location", s["steepest_location"])
        wall = tr("Needs support: {angle} degrees at {height} mm above the bed").format(
            angle=f"{s.get('overhang_angle', s['steepest_angle']):.1f}", height=f"{z:.1f}")
    else:
        x, y, z = s["steepest_location"]
        wall = tr("Steepest wall: {angle} degrees at {x}, {y}, {z} mm").format(
            angle=f"{s['steepest_angle']:.1f}", x=f"{x:.1f}", y=f"{y:.1f}", z=f"{z:.1f}")
    return "\n".join((
        tr("Open at both ends"),
        tr("Height: {height} mm").format(height=f"{s['height']:g}"),
        wall,
        end,
        tr("Plastic: {volume} cm3, {grams} g").format(
            volume=f"{s['volume'] / 1000.0:.2f}", grams=f"{s['grams']:.1f}"),
    ))
