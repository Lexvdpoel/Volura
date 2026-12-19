"""Text wrapped around the side of a cylinder or a cone: the computational core for letters or a
drawing that follow a round surface of a part.

No Qt in this file except the letters, which come from `text3d` the way the text on a face gets
them, and the closed shapes of the worksheet, which come the way the cookie cutter takes them. It
gives the new geometry of the part, so it can be tested on its own and reused by the window that
shows it.

The **surface** is the smooth side of a round part: the facets of a cylinder or of a cone, joined
to one another by soft edges, the way `brep` joins the facets of a round surface into one smooth
surface. `fit_surface` reads the selected facet, walks across the soft edges to the whole side and
fits it: a cylinder when every facet normal stands square to one direction and the facet centres
lie on a circle across it, a cone when the normals keep a constant angle to that direction and the
radius runs straight along it. A face that is flat, or that belongs to no round surface, or a side
whose facets do not lie closely enough on one cylinder or cone (a fit residual of more than two
percent of the radius) is refused. The axis points up in the world where it can, so the letters
stand upright, and the angle zero is the direction of the selected facet.

The **shape** is the text or the closed shapes of the worksheet, centred on the origin and laid
out as if the surface were unrolled: x runs around the axis as an arc length, y runs along the
axis, z stands out of the surface. The shape is extruded into a slab - sunk `CUT_MARGIN` millimetres
into the part for a raise so the union is solid, opened `CUT_MARGIN` millimetres past the surface
for a cut so the pocket leaves no skin behind - refined until no edge is longer than a small part
of the radius, and then every vertex is **warped** onto the surface: the point at arc length x
around the axis, at axial position y, pushed out by z along the normal of the surface. On a cone
the angle is taken at the local radius of that axial position, so the letters stay upright and keep
their width along the cone instead of pinching at the narrow end.

The text must fit: it may not run further around the axis than the surface spans - the whole
circumference of a full side, the arc of a partial one - nor stand past the end of the side by less
than `AXIAL_MARGIN` millimetres. Text that is too long is refused with the largest height that
would fit, the way an arc text is refused with the radius it needs.

The **colors** go the way the text on a face goes: every triangle of the part carries the color of
the face it lies on before the boolean, Manifold carries the tag along, so the faces of the part
keep their color - a painted face included - and the faces of raised text wear the color that was
picked for them, while the wall and the floor of a cut wear the color of the part, because that is
the material they are cut from.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import manifold3d as mf
import numpy as np

from . import face_text, ops, text3d, vector_import
from .brep import Entities
from .geom import normalize
from .i18n import tr
from .vector2d import VPath, regions

#: mm the shallowest relief and the deepest cut that still print, and what the dialog starts with
DEPTH_MIN, DEPTH_MAX, DEPTH_START = 0.2, 5.0, 0.8
#: mm the raise sinks into the part and the cut opens past the surface, so the union is solid and
#: the pocket leaves no skin behind, exactly as on a face
CUT_MARGIN = 0.5
#: how the text stands: raised on the surface, or cut into it
MODES = ("raise", "cut")
#: where the shape comes from: the letters of a text, or the closed shapes of the worksheet
SOURCES = ("text", "sheet")
#: the largest fit residual of a surface, as a part of its radius: further and the facets do not
#: lie on one cylinder or cone
FIT_RESIDUAL = 0.02
#: degrees: how far the normals of a cone may spread off their constant angle, and how far the
#: half-angle of the normals may sit off the half-angle of the radius
FIT_TILT = 1.0
#: the part of the radius an edge of the slab may be at most before it is warped, so the letters
#: follow the surface instead of cutting chords across it
EDGE_FRAC = 0.02
#: mm at each end of the surface the text may not reach, so it does not hang over the edge
AXIAL_MARGIN = 0.5
#: radians: a gap between two facets smaller than this is the faceting of a full round surface,
#: not the edge of a partial one
FULL_GAP = math.radians(30.0)
#: mm2: below this a shape has no area left to wrap with
AREA_EPS = 1e-6


@dataclass
class Spec:
    """What wraps around the surface: where the shape comes from, how it stands and how deep.

    `mode` is one of `MODES` and `source` one of `SOURCES`. For text the `family`, `height` and
    `bold` are those of 3D text; for the worksheet the closed shapes are handed over as the paths
    themselves in `sheet`. `depth` is how high the text stands above the surface, or - for a cut -
    how deep it goes in. `angle` turns the text around the axis in degrees, zero at the direction
    of the selected facet, and `offset` moves it along the axis in millimetres, zero in the middle
    of the surface. `color` is the color of raised text, empty for the color of the part itself;
    a cut always wears the color of the part, because a cut surface is the material it was cut
    from.
    """
    source: str = "text"
    mode: str = "raise"
    text: str = "Volura"
    family: str = ""
    height: float = 10.0
    bold: bool = False
    sheet: tuple = ()
    depth: float = DEPTH_START
    angle: float = 0.0
    offset: float = 0.0
    color: str = ""


@dataclass
class Surface:
    """The round surface a facet belongs to: a cylinder or a cone, and where the text stands on it.

    `point` and `axis` are a point and a direction of the axis, the direction pointing up in the
    world where it can, so the letters stand upright; `e1` and `e2` span the plane across the axis
    and `phi0` is the angle of the selected facet in that plane, which is the angle zero of the
    text. A cylinder carries its `radius`; a cone carries its `apex` and `half_angle`, and its
    radius at an axial position `t` is the distance from the apex times the tangent of the half
    angle. `lo` and `hi` are the extent of the surface along the axis, measured from `point`, and
    `arc_lo` to `arc_hi` the arc it spans around the axis, relative to the selected facet - the
    whole circle for a full side, the shorter arc for a partial one (`full` says which).
    """
    kind: str
    point: np.ndarray
    axis: np.ndarray
    e1: np.ndarray
    e2: np.ndarray
    phi0: float
    lo: float
    hi: float
    arc_lo: float = -math.pi
    arc_hi: float = math.pi
    full: bool = True
    radius: float = 0.0
    apex: np.ndarray | None = None
    half_angle: float = 0.0

    def radius_at(self, t):
        """The radius of the surface at the axial position `t` from `point`; scalars and arrays."""
        if self.kind == "cylinder":
            return self.radius
        return abs(t - float((self.apex - self.point) @ self.axis)) * math.tan(self.half_angle)

    def map(self, x, y, z, angle=0.0):
        """The point - or the points - on the surface at the arc length `x` around the axis from
        the selected facet, the axial position `y` from the middle of the surface (the offset of
        the spec is already in it), pushed out by `z` along the normal of the surface; `angle`
        turns the whole text around the axis, in radians."""
        one = np.isscalar(x) and np.isscalar(y) and np.isscalar(z)
        x = np.atleast_1d(np.asarray(x, dtype=float))
        y = np.atleast_1d(np.asarray(y, dtype=float))
        z = np.atleast_1d(np.asarray(z, dtype=float))
        t = 0.5 * (self.lo + self.hi) + y
        r = np.broadcast_to(np.asarray(self.radius_at(t), dtype=float), t.shape)
        theta = self.phi0 + angle + x / r
        c, s = np.cos(theta), np.sin(theta)
        radial = c[:, None] * self.e1 + s[:, None] * self.e2
        out = self.point + t[:, None] * self.axis + r[:, None] * radial
        if self.kind == "cone":
            side = np.sign(t - float((self.apex - self.point) @ self.axis))
            out = out + z[:, None] * (math.cos(self.half_angle) * radial
                                      - side[:, None] * math.sin(self.half_angle) * self.axis)
        else:
            out = out + z[:, None] * radial
        return out[0] if one else out


def _smooth(ents, fid):
    """The faces connected to `fid` across soft edges: the facets of one round surface.

    A fold smaller than `brep.SOFT_ANGLE` is smoothed, so the facets of the side of a cylinder or
    of a cone join into one surface while the rim to a cap stays a hard edge; the walk stops at
    every hard edge, which is what keeps the side apart from the caps of the part.
    """
    if fid not in ents.F:
        return set()
    seen = {fid}
    stack = [fid]
    while stack:
        for e in ents.face_edges(ents.F[stack.pop()]):
            if e not in ents.soft:
                continue
            for g in ents.e2f.get(e, ()):
                if g in ents.F and g not in seen:
                    seen.add(g)
                    stack.append(g)
    return seen


def curved(ents, fid) -> bool:
    """True when the face `fid` is a facet of a round surface: not flat on its own, but joined to
    its neighbours by soft edges.

    This is the fast check the menu asks before it lets the dialog open: the walk across the soft
    edges and a look at whether the normals of the surface differ at all. Whether the surface is
    really a cylinder or a cone, and how closely the facets fit it, is `fit_surface`'s question.
    """
    region = _smooth(ents, fid)
    if len(region) < 2:
        return False
    n0 = np.asarray(ents.F[fid].normal, dtype=float)
    return any(np.dot(np.asarray(ents.F[f].normal, dtype=float), n0) < 1.0 - 1e-9
               for f in region)


def _circle_fit(p2):
    """(centre, radius, residual) of the circle the 2D points lie on, by least squares.

    The Kåsa fit solves for the centre linearly (the points on a circle satisfy
    ``x2 + y2 = 2 cx x + 2 cy y + r2 - cx2 - cy2``), and the residual is the largest distance of a
    point from the circle that was found - the measure of how round the points really are.
    """
    x, y = p2[:, 0], p2[:, 1]
    a = np.column_stack([x, y, np.ones_like(x)])
    sol, *_ = np.linalg.lstsq(a, x * x + y * y, rcond=None)
    cx, cy = 0.5 * float(sol[0]), 0.5 * float(sol[1])
    r = math.sqrt(max(float(sol[2]) + cx * cx + cy * cy, 0.0))
    res = float(np.abs(np.hypot(x - cx, y - cy) - r).max()) if len(x) else 0.0
    return cx, cy, r, res


def fit_surface(ents, fid) -> Surface:
    """The round surface the face `fid` belongs to: a cylinder or a cone, fitted to its facets.

    The facet is read with the facets it is joined to by soft edges - the whole side of the part -
    and the axis is the direction the normals are least spread over: the direction they are all
    perpendicular to on a cylinder, and the one a cone's normals keep a constant angle to. The
    axis points up in the world where it can, so the letters stand upright. A cylinder is fitted by
    a least-squares circle of the facet centres across the axis; a cone by the constant angle of
    its normals and a radius that runs straight along the axis, which gives the apex and the half
    angle. A face that is flat or belongs to no round surface is refused, and so is a fit whose
    residual is more than two percent of the radius: those facets are no cylinder or cone.
    """
    region = _smooth(ents, fid)
    if len(region) < 2:
        raise ValueError(tr("Select a face on the side of a cylinder or cone"))
    order = sorted(region)
    faces = [ents.F[f] for f in order]
    normals = np.array([normalize(np.asarray(f.normal, dtype=float)) for f in faces])
    centres = np.array([np.mean(np.array([ents.V[v] for loop in f.loops for v in loop]), axis=0)
                        for f in faces])
    points = np.array([ents.V[v] for f in faces for loop in f.loops for v in loop])

    # the axis: the direction the normals are least spread over, up in the world where it can
    _, _, vt = np.linalg.svd(normals - normals.mean(axis=0))
    axis = vt[2]
    if axis @ np.array([0.0, 0.0, 1.0]) < 0.0:
        axis = -axis
    elif abs(float(axis[2])) < 1e-12:
        lead = int(np.argmax(np.abs(axis)))          # a horizontal axis: a fixed sign, please
        if axis[lead] < 0.0:
            axis = -axis
    w = np.cross(axis, np.array([0.0, 0.0, 1.0]))
    e1 = normalize(w) if np.linalg.norm(w) > 1e-6 else np.array([1.0, 0.0, 0.0])
    e2 = np.cross(axis, e1)

    # the point on the axis: the middle of the surface, projected onto it
    mid = points.mean(axis=0)
    point = mid - float(mid @ axis) * axis
    t_c = (centres - point) @ axis                   # the axial position of every facet centre
    t_p = (points - point) @ axis                    # ... and of every point of the surface
    radial = centres - point - np.outer(t_c, axis)   # the facet centres, across the axis
    rho = np.linalg.norm(radial, axis=1)             # ... and their distance from it
    # the points of the surface across the axis: a cone is sampled by its vertices, because the
    # centre of every facet of a cone stands at the same height and says nothing of the taper
    radial_p = points - point - np.outer(t_p, axis)
    rho_p = np.linalg.norm(radial_p, axis=1)
    lo, hi = float(t_p.min()), float(t_p.max())
    tilt = np.abs(normals @ axis)                    # how much the normals lean off square

    if tilt.max() < math.sin(math.radians(FIT_TILT)):
        # a cylinder: the facet centres lie on a circle across the axis, and its centre is on the
        # axis - a partial side has its middle of mass off the axis, so the circle says where it
        # really stands
        p2 = np.column_stack([radial @ e1, radial @ e2])
        cx, cy, radius, residual = _circle_fit(p2)
        if radius > 1e-9 and residual <= FIT_RESIDUAL * radius:
            point = point + cx * e1 + cy * e2
            return _surface(ents, fid, order, "cylinder", point, axis, e1, e2, lo, hi,
                            radius=radius)

    # a cone: the normals keep a constant angle to the axis, and the radius runs straight along it
    beta = np.degrees(np.arcsin(np.clip(tilt, 0.0, 1.0)))
    if beta.min() > FIT_TILT and beta.max() - beta.min() <= FIT_TILT and hi - lo > 1e-9:
        slope, cut = np.polyfit(t_p, rho_p, 1)
        if abs(float(slope)) > 1e-9:
            mean_r = float(rho_p.mean())
            residual = float(np.abs(rho_p - (slope * t_p + cut)).max())
            half = math.atan(abs(float(slope)))
            t_apex = -float(cut) / float(slope)
            if (mean_r > 1e-9 and residual <= FIT_RESIDUAL * mean_r
                    and abs(math.degrees(half) - float(beta.mean())) <= FIT_TILT
                    and not lo < t_apex < hi):
                apex = point + t_apex * axis
                return _surface(ents, fid, order, "cone", point, axis, e1, e2, lo, hi,
                                apex=apex, half_angle=half)
    raise ValueError(tr("The facets of that face do not lie closely enough on one cylinder "
                        "or cone"))


def _surface(ents, fid, order, kind, point, axis, e1, e2, lo, hi, radius=0.0, apex=None,
             half_angle=0.0):
    """The Surface of a fitted side, with the angle of the selected facet and the arc it spans."""
    faces = [ents.F[f] for f in order]
    centres = np.array([np.mean(np.array([ents.V[v] for loop in f.loops for v in loop]), axis=0)
                        for f in faces])
    radial = centres - point - np.outer((centres - point) @ axis, axis)
    at = order.index(fid)
    phi0 = float(np.arctan2(radial[at] @ e2, radial[at] @ e1))
    ang = np.sort(np.arctan2(radial @ e2, radial @ e1))
    gaps = np.diff(np.concatenate([ang, [ang[0] + 2.0 * math.pi]]))
    extent = 2.0 * math.pi - float(gaps.max())
    if extent >= 2.0 * math.pi - FULL_GAP:
        return Surface(kind, point, axis, e1, e2, phi0, lo, hi, radius=radius, apex=apex,
                       half_angle=half_angle)
    start = ang[(int(np.argmax(gaps)) + 1) % len(ang)]
    arc_lo = -float((phi0 - start) % (2.0 * math.pi))
    return Surface(kind, point, axis, e1, e2, phi0, lo, hi, arc_lo=arc_lo,
                   arc_hi=arc_lo + extent, full=False, radius=radius, apex=apex,
                   half_angle=half_angle)


# ------------------------------------------------------------------ the shape


def _sheet_paths(spec: Spec):
    """The closed shapes of the worksheet selection as paths, centred on the origin; open lines
    and points are no outlines, the way the cookie cutter takes them."""
    paths = [p for p in (spec.sheet or ())
             if getattr(p, "closed", False)
             and len(np.asarray(getattr(p, "pts", ()), dtype=float)) >= 3]
    if not paths:
        raise ValueError(tr("Select the closed shapes of the worksheet to wrap."))
    pts = np.concatenate([np.asarray(p.pts, dtype=float) for p in paths])
    mid = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
    return [VPath(np.asarray(p.pts, dtype=float) - mid, True, p.rule, p.src) for p in paths]


def _loops(spec: Spec) -> list[np.ndarray]:
    """The closed outlines of the shape, centred on the origin: the letters of the text, holes
    included, or the closed shapes of the worksheet with the holes they were selected with.

    The outlines are what the fit is measured on and what the slab is extruded from, so both read
    the same loops: x runs around the axis as an arc length, y along it.
    """
    if spec.source == "text":
        return text3d.plan(spec.text, spec.family or None, spec.height, bool(spec.bold),
                           align="centre")
    if spec.source == "sheet":
        shapes = regions(_sheet_paths(spec))
        return [np.asarray(loop, dtype=float) for shape in shapes for loop in shape
                if len(loop) >= 3]
    raise ValueError(tr("unknown wrapped text source {source}").format(source=spec.source))


def cross_section(spec: Spec) -> mf.CrossSection:
    """The shape as it lies unrolled, centred on the origin: the letters or the worksheet shapes,
    with the holes of o, a and 8 and of a drawing left out of the ink."""
    loops = _loops(spec)
    cs = mf.CrossSection(loops, mf.FillRule.NonZero)
    if cs.is_empty() or cs.area() <= AREA_EPS:
        raise ValueError(tr("There is nothing to wrap."))
    return cs


def _depth(spec: Spec) -> float:
    """How high the text stands or how deep it goes, within what prints."""
    return min(DEPTH_MAX, max(DEPTH_MIN, float(spec.depth)))


def _check_fit(surf: Surface, spec: Spec, loops) -> None:
    """Whether the shape fits on the surface: around the axis and along it.

    The text may not run further around the axis than the surface spans - the whole circumference
    of a full side, the arc of a partial one - and it must stay within the axial extent of the
    surface, `AXIAL_MARGIN` millimetres short of either end, so it does not hang over the edge.
    Text that is too long is refused with the largest height that would fit, the way an arc text
    is refused with the radius it needs.
    """
    ink = np.concatenate(loops)
    x0, x1 = float(ink[:, 0].min()), float(ink[:, 0].max())
    y0, y1 = float(ink[:, 1].min()), float(ink[:, 1].max())
    mid = 0.5 * (surf.lo + surf.hi) + float(spec.offset)
    if mid + y0 < surf.lo + AXIAL_MARGIN or mid + y1 > surf.hi - AXIAL_MARGIN:
        raise ValueError(tr("The text is taller than the surface it wraps."))
    # the radius the text stands on, at the ends of the band it spans (a cone tapers)
    r_lo = min(float(surf.radius_at(mid + y0)), float(surf.radius_at(mid + y1)))
    r_hi = max(float(surf.radius_at(mid + y0)), float(surf.radius_at(mid + y1)))
    angle = math.radians(float(spec.angle))
    left = angle + x0 / r_hi                          # the angle of the first edge of the ink
    right = angle + (x1 / r_lo if x1 > 0.0 else x1 / r_hi)
    span = right - left
    if surf.full:
        if span > 2.0 * math.pi:
            raise ValueError(tr("The text is too long for the surface; the largest height that "
                                "fits is {h:.1f} mm").format(h=_largest_height(spec, loops, surf,
                                                                               2.0 * math.pi,
                                                                               span)))
        return
    if left < surf.arc_lo or right > surf.arc_hi:
        raise ValueError(tr("The text is too long for the surface; the largest height that "
                            "fits is {h:.1f} mm").format(
                                h=_largest_height(spec, loops, surf,
                                                  min(angle - surf.arc_lo, surf.arc_hi - angle),
                                                  span)))


def _largest_height(spec: Spec, loops, surf: Surface, room: float, span: float) -> float:
    """The cap height at which the text of `spec` would just fill the angular `room` it has.

    The outlines scale with the cap height, so the angle they take scales with it too; the answer
    is rounded down to a tenth of a millimetre, so a text at this height really does fit.
    """
    if span <= 1e-12:
        return float(spec.height)
    h = float(spec.height) * room / span
    return max(0.0, math.floor(h * 10.0) / 10.0)


def slab(surf: Surface, spec: Spec, loops=None) -> mf.Manifold:
    """The shape as it stands on the surface: the outlines extruded into a slab, refined until no
    edge is longer than a small part of the radius, and warped onto the surface.

    The slab sinks `CUT_MARGIN` millimetres into the part for a raise, so the union with the part
    is solid instead of touching along a surface, and opens `CUT_MARGIN` millimetres past the
    surface for a cut, so the pocket leaves no skin behind - the margins the text on a face uses.
    The refinement is what makes the warp follow the surface instead of cutting chords across it:
    every vertex that is warped lands where the unrolled letter said it would.
    """
    loops = _loops(spec) if loops is None else loops
    cs = mf.CrossSection(loops, mf.FillRule.NonZero)
    depth = _depth(spec)
    if spec.mode == "cut":
        z0, z1 = -depth, CUT_MARGIN
    else:
        z0, z1 = -CUT_MARGIN, depth
    man = mf.Manifold.extrude(cs, z1 - z0).translate((0.0, 0.0, z0))
    radius = float(surf.radius_at(0.5 * (surf.lo + surf.hi) + float(spec.offset)))
    man = man.refine_to_length(max(1e-6, EDGE_FRAC * radius))
    angle = math.radians(float(spec.angle))
    offset = float(spec.offset)
    return man.warp(lambda p: surf.map(float(p[0]), float(p[1]) + offset, float(p[2]), angle))


def _shape_color(g, spec: Spec) -> str:
    """The color the wrapped text wears: what was picked, or nothing when that is the part's own.

    Nothing means no tag, so those faces stay without a color of their own and follow the color of
    the group, as they do when nothing is picked. A cut wears the color of the part always: the
    wall of a pocket is the material the pocket is cut from, whatever was picked for a relief.
    """
    if spec.mode == "cut":
        return ""
    color = str(spec.color or "").strip().lower()
    return "" if not color or color == str(g.color or "").strip().lower() else color


def preview(g, fid, spec: Spec) -> mf.Manifold:
    """The text on the surface `fid` of `g` as it would stand: the ghost the dialog shows over the
    model while the fields are touched.

    The surface is fitted and the shape is built, which is what a dialog repeats at every click in
    its fields; the part itself is not asked for. Text that cannot be built at all - no text, a
    worksheet selection that is gone, text that does not fit on the surface - is refused here with
    the words the dialog says them in.
    """
    surf = fit_surface(g.ents, fid)
    loops = _loops(spec)
    _check_fit(surf, spec, loops)
    return slab(surf, spec, loops)


def wrapped(g, fid, spec: Spec) -> Entities:
    """The new geometry of `g`: the text wrapped around the side of the round surface `fid` is on,
    raised on it or cut into it.

    Nothing of `g` changes here - the group is read and new `Entities` come back, so this runs in
    a background task like the text on a face does, and the window puts the result in the group as
    one undo step. Name, color and meta of the group stay with it.

    The colors stay where they were: every triangle of the part carries the color of the face it
    lies on before the boolean and Manifold carries that tag along, so a face of the part that
    still exists keeps its color - a painted face too - and the faces of raised text wear the
    color that was picked for them. The wall and the floor of a cut wear the color of the part,
    because that is the material they are cut from.
    """
    surf = fit_surface(g.ents, fid)
    loops = _loops(spec)
    _check_fit(surf, spec, loops)
    part = ops.closed_manifold(g, face_text._face_tags(g))
    shape = face_text._tagged(slab(surf, spec, loops), _shape_color(g, spec))
    res = (part - shape) if spec.mode == "cut" else (part + shape)
    if res.status() != mf.Error.NoError:
        raise ValueError(tr("The text does not become a solid on that surface."))
    if res.is_empty() or res.volume() <= 1e-4:
        raise ValueError(tr("That would leave nothing of the part."))
    ents = Entities.from_manifold(res)
    face_text._paint(ents, res)
    return ents