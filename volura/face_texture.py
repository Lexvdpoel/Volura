"""Knurling, ribs or dimples on one flat face of a part: the computational core for Texture on
Face.

No Qt in this file. It gives the new geometry of the part, so it can be tested on its own and
reused by the window that shows it, the way `face_text` does for letters on a face. The face is
the same face: `flat` says whether it can carry a pattern, its reading direction is the way the
pattern runs over it and its outline with its holes is what the pattern is fitted to - all of
that is imported from `face_text`, not copied here.

The **pattern** is one of three: a **knurl** of two families of 90 degree V-grooves at plus and
minus 45 degrees to the reading direction, **ribs** of one family of the same V-grooves at the
angle that is asked for, and **dimples** of spherical caps on a hexagonal grid, every dimple
`pitch` from its six neighbours. The grooves are as deep as the depth that is asked for and as
far apart as the pitch; a V that is deeper apart than it is wide would eat the whole surface, so
a pitch under twice the depth is refused. The dimples are 0.8 of the pitch across and as deep as
the depth; their caps are cut from spheres that stand so far off the face that the cap is exactly
that deep.

The pattern is built in the 2D frame of the face - x along the reading direction, y up the face -
over the outline of the face inset by the **margin**, so the texture stops that far inside the
outline and the edge stays clean. It is then mapped onto the plane of the face with the frame of
`face_text` and subtracted from the part (**cut**) or joined to it (**raise**, standing no higher
above the face than the depth). The part stays one closed volume; the faces of the part keep the
colors they had and the new faces of a groove or a dimple wear the color of the part, because
that is the material they are cut from.

A face too small for the margin, a pitch too small for the depth and a face so large that the
pattern would need more than `MAX_FEATURES` grooves or dimples are refused with a clear message;
so is a texture that would leave nothing of the part.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import manifold3d as mf
import numpy as np

from . import face_text, geom, ops
from .brep import Entities
from .i18n import tr

#: mm the grooves or dimples stand apart, the depth they go and the band they keep clear of the
#: outline of the face; the dialog starts at a knurl of 2 mm over 36 x 36 mm of a 40 mm lid
PITCH_MIN, PITCH_MAX, PITCH_START = 1.0, 10.0, 2.0
DEPTH_MIN, DEPTH_MAX, DEPTH_START = 0.2, 2.0, 0.6
MARGIN_MIN, MARGIN_MAX, MARGIN_START = 0.0, 20.0, 2.0
#: the rotation of the pattern in the face, in degrees, from the reading direction
ANGLE_MIN, ANGLE_MAX = -180.0, 180.0
#: what the pattern can be, and whether it is cut into the face or stands above it
PATTERNS = ("knurl", "ribs", "dimples")
MODES = ("cut", "raise")
#: facets of one dimple sphere: round enough to read as round at 0.8 of the pitch across
DIMPLE_SEGMENTS = 24
#: mm the second groove family of a knurl stays shallower than the first (see pattern_solid)
KNURL_STEP = 0.02
#: mm a raised pattern reaches below the face into the part, so it joins without a seam
RAISE_SINK = 0.05
#: above this many grooves or dimples the booleans are no longer worth running
MAX_FEATURES = 20000


@dataclass
class Spec:
    """What goes on the face: the pattern, how far apart and how deep it stands, and the band it
    keeps clear of the edge.

    `pattern` is one of `PATTERNS` - the diamond of a knurl, the straight ribs or the round
    dimples. `pitch` is how far apart the grooves or dimples stand in millimetres, `depth` how
    deep they go into the face or how high they stand above it, `angle` how far the pattern turns
    in the face from the reading direction of that face (the knurl turns by its 45 degrees on top
    of it) and `margin` how far inside the outline of the face the texture stops, so the edge
    stays clean. `mode` is one of `MODES`: "cut" cuts the pattern into the face, "raise" stands
    it above the face.
    """
    pattern: str = "knurl"
    pitch: float = PITCH_START
    depth: float = DEPTH_START
    angle: float = 0.0
    margin: float = MARGIN_START
    mode: str = "cut"


def _values(spec: Spec):
    """(pattern, pitch, depth, angle, margin, mode) of `spec` within what a texture is, or a
    ValueError in plain words."""
    pattern = str(spec.pattern)
    if pattern not in PATTERNS:
        raise ValueError(tr("unknown face texture pattern {pattern}").format(pattern=pattern))
    mode = str(spec.mode)
    if mode not in MODES:
        raise ValueError(tr("unknown face texture mode {mode}").format(mode=mode))
    pitch = min(PITCH_MAX, max(PITCH_MIN, float(spec.pitch)))
    depth = min(DEPTH_MAX, max(DEPTH_MIN, float(spec.depth)))
    margin = min(MARGIN_MAX, max(MARGIN_MIN, float(spec.margin)))
    if pattern != "dimples" and pitch < 2.0 * depth:
        raise ValueError(tr("A pitch under twice the depth would let the V-grooves cut away the "
                            "whole surface; pick a bigger pitch or a shallower depth."))
    return pattern, pitch, depth, float(spec.angle), margin, mode


def frame(ents, fid) -> geom.Plane:
    """The frame the pattern is laid out in on the face `fid`: its x along the reading direction
    of the face, its y up that face and its z along its normal, with the origin in the middle of
    the area of the face. The pattern reads the way the face reads, exactly as the letters of
    `face_text` do."""
    pl = ents.face_plane(fid)
    u = face_text.reading(pl, ents.face_points(fid))
    return geom.Plane(face_text.centre(ents, fid), pl.n, u)


def _inset(ents, fid, margin):
    """(the frame of the face, the face as a cross-section inset by `margin`): the texture stops
    at the inset, so the band between it and the outline stays clean. A face that is smaller than
    the margin all round leaves nothing to stand on and is refused."""
    pl = frame(ents, fid)
    cs = face_text.face_cs(ents, fid, pl)
    inset = cs.offset(-margin, mf.JoinType.Miter) if margin > 1e-9 else cs
    if inset.is_empty() or inset.area() <= face_text.FACE_MIN:
        raise ValueError(tr("The face is too small for a margin of {margin} mm: the texture "
                            "would have nothing left to stand on.").format(margin=f"{margin:g}"))
    return pl, inset


def _profile(depth, mode) -> mf.CrossSection:
    """The cross-section of one V-groove prism: the 90 degree V of `depth` millimetres, twice as
    wide as it is deep. The cut profile reaches `face_text.CUT_MARGIN` past the face, so a face
    that ends in its own plane leaves no skin behind, and the raised one is the V standing on
    its two shoulders, no higher above the face than the depth."""
    d = float(depth)
    if mode == "cut":
        loop = np.array([(-d, 0.0), (0.0, -d), (d, 0.0),
                         (d, face_text.CUT_MARGIN), (-d, face_text.CUT_MARGIN)])
    else:
        loop = np.array([(-d, 0.0), (d, 0.0), (0.0, d)])
    if face_text._loop_area(loop) < 0.0:
        loop = loop[::-1]
    return mf.CrossSection([loop])


def _family(pl, inset, angle, pitch, depth):
    """(offsets, length, start, angle) of one family of V-grooves over the inset of the face:
    the transverse offsets of every groove that can touch it, `pitch` apart, the length they run
    and where along that length the face stands."""
    a = math.radians(angle)
    ca, sa = math.cos(a), math.sin(a)
    pts = np.concatenate(geom.cs_polygons(inset))
    along = pts @ np.array([ca, sa])
    across = pts @ np.array([-sa, ca])
    kmin = math.ceil((across.min() - depth) / pitch - 1e-9)
    kmax = math.floor((across.max() + depth) / pitch + 1e-9)
    offsets = (kmin + np.arange(kmax - kmin + 1)) * pitch
    length = float(along.max() - along.min()) + 2.0 * pitch
    start = 0.5 * float(along.max() + along.min())
    return offsets, length, start, a


def _family_solid(pl, offsets, length, start, a, profile) -> mf.Manifold:
    """The grooves of one family as one solid: every groove is the profile extruded along its line
    across the face and long enough to cross it, and the family is their union."""
    w = math.cos(a) * pl.u + math.sin(a) * pl.v          # the way the grooves run
    t = -math.sin(a) * pl.u + math.cos(a) * pl.v         # across them, right handed with w
    fams = []
    for off in offsets:
        base = pl.to_world(start * np.array([math.cos(a), math.sin(a)])
                           + float(off) * np.array([-math.sin(a), math.cos(a)]))
        prism = mf.Manifold.extrude(profile, length).translate((0.0, 0.0, -0.5 * length))
        fams.append(prism.transform(np.column_stack([t, pl.n, w, base])))
    return mf.Manifold.batch_boolean(fams, mf.OpType.Add) if len(fams) > 1 else fams[0]


def _dimple_grid(inset, pitch) -> np.ndarray:
    """The centres of the dimples of the hexagonal grid over the inset of the face, in the 2D
    frame of the face: rows `pitch * sqrt(3) / 2` apart and every other row shifted by half a
    pitch, so every dimple sits `pitch` from its six neighbours."""
    polys = geom.cs_polygons(inset)
    pts = np.concatenate(polys)
    row = pitch * math.sqrt(3.0) / 2.0
    centers = []
    j = math.ceil(pts[:, 1].min() / row - 1e-9)
    while j * row <= pts[:, 1].max() + 1e-9:
        xoff = 0.5 * pitch if j % 2 else 0.0
        i = math.ceil((pts[:, 0].min() - xoff) / pitch - 1e-9)
        while i * pitch + xoff <= pts[:, 0].max() + 1e-9:
            c = np.array([i * pitch + xoff, j * row])
            if geom.point_in_polys(polys, c):
                centers.append(c)
            i += 1
        j += 1
    return np.asarray(centers, dtype=float).reshape(-1, 2)


def _dimple_solid(pl, centers, pitch, depth, mode) -> mf.Manifold:
    """The dimples as one solid: a sphere per centre, standing so far off the face that the cap
    over it is exactly `depth` deep - and 0.8 of the pitch across, which is what the sphere of
    that rim radius and that depth is."""
    r = 0.4 * pitch
    radius = (r * r + depth * depth) / (2.0 * depth)
    lift = radius - depth
    z = lift if mode == "cut" else -lift
    spheres = [mf.Manifold.sphere(radius, DIMPLE_SEGMENTS).translate(
        pl.to_world(c) + pl.n * z) for c in centers]
    return mf.Manifold.batch_boolean(spheres, mf.OpType.Add) if len(spheres) > 1 else spheres[0]


def pattern_solid(pl: geom.Plane, inset: mf.CrossSection, spec: Spec) -> mf.Manifold:
    """The pattern of `spec` as one solid in the world, over the inset of the face: cut into it
    or standing above it, stopped at the margin all round by the intersection with the prism of
    the inset. A face too large for the pitch is refused before the booleans are run."""
    pattern, pitch, depth, angle, _margin, mode = _values(spec)
    if pattern == "dimples":
        centers = _dimple_grid(inset, pitch)
        if not len(centers):
            raise ValueError(tr("The face is too small for this pitch: there is no room for a "
                                "single dimple."))
        if len(centers) > MAX_FEATURES:
            raise ValueError(tr("The face is too large for this pitch."))
        man = _dimple_solid(pl, centers, pitch, depth, mode)
    else:
        angles = (angle + 45.0, angle - 45.0) if pattern == "knurl" else (angle,)
        families = [_family(pl, inset, a, pitch, depth) for a in angles]
        if sum(len(f[0]) for f in families) > MAX_FEATURES:
            raise ValueError(tr("The face is too large for this pitch."))
        # the second family of a knurl goes KNURL_STEP less deep: two V-grooves of the same
        # depth that cross touch each other's walls in a single point at the bottom, and the
        # faces of the part would come out pinched there
        fams = [_family_solid(pl, *f, _profile(depth - KNURL_STEP * k, mode))
                for k, f in enumerate(families)]
        man = mf.Manifold.batch_boolean(fams, mf.OpType.Add) if len(fams) > 1 else fams[0]
    # the clip stops the pattern at the margin all round; its bottom lies past the deepest point
    # of the pattern, so no groove or dimple is cut by a plane that only touches its tip
    # a raised pattern only reaches RAISE_SINK into the part (enough to join it), so the
    # sphere of a raised dimple never pokes out through the back of a thin wall
    if mode == "cut":
        z0, z1 = -depth - face_text.CUT_MARGIN, face_text.CUT_MARGIN
    else:
        z0, z1 = -RAISE_SINK, depth
    return man ^ geom.extrude_cs(inset, pl, z0, z1)


def preview(g, fid, spec: Spec) -> mf.Manifold:
    """The pattern of `spec` on the face `fid` of `g` as it would stand: the solid that is cut
    away or joined. The dialog draws this over the model while the fields are touched; what the
    part can hold is a question for the part, which `textured` asks."""
    _pattern, _pitch, _depth, _angle, margin, _mode = _values(spec)
    pl, inset = _inset(g.ents, fid, margin)
    return pattern_solid(pl, inset, spec)


def dimple_centers(ents, fid, spec: Spec) -> np.ndarray:
    """Where the dimples of `spec` stand on the face `fid`, as (n, 2) millimetres in the 2D frame
    of the face: the hexagonal grid over the inset of the face, for the count of a pattern to be
    checked without building it."""
    _pattern, pitch, _depth, _angle, margin, _mode = _values(spec)
    _pl, inset = _inset(ents, fid, margin)
    return _dimple_grid(inset, pitch)


def textured(g, fid, spec: Spec) -> Entities:
    """The new geometry of `g`: the face `fid` textured with the pattern of `spec`, cut into it
    or raised on it.

    Nothing of `g` changes here - the group is read and new `Entities` come back, so this runs in
    a background task like the face text does, and the window puts the result in the group as one
    undo step. Name, color and meta of the group stay with it.

    The colors stay where they were: every triangle of the part carries the color of the face it
    lies on before the boolean and Manifold carries that tag along, so a face of the part that
    still exists keeps its color - a painted face too - and the new faces of a groove or a
    dimple wear the color of the part, because they are cut from its material. A part that is not
    a closed volume, a texture that would leave nothing of the part and a face too small for the
    margin are refused in the words above.
    """
    _pattern, _pitch, _depth, _angle, margin, mode = _values(spec)
    pl, inset = _inset(g.ents, fid, margin)
    pat = face_text._tagged(pattern_solid(pl, inset, spec), "")
    part = ops.closed_manifold(g, face_text._face_tags(g))
    res = (part - pat) if mode == "cut" else (part + pat)
    if res.status() != mf.Error.NoError:
        raise ValueError(tr("The texture does not become a solid on that face."))
    if res.is_empty() or res.volume() <= face_text.DEPTH_EPS:
        raise ValueError(tr("That would leave nothing of the part."))
    ents = Entities.from_manifold(res)
    face_text._paint(ents, res)
    return ents