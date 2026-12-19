"""V-carving on the worksheet: closed shapes carved with a V-bit, for sharp lettering.

No Qt in this file. A **V-bit** is a cone with an included angle: the deeper it goes,
the wider its cut. When the centre of the bit runs along a curve that lies `r`
millimetres inside the drawn outline, the cone touches that outline exactly at the
depth

    z = (r - tip_d / 2) / tan(angle / 2)

with `angle` the included angle and `tip_d` the diameter of the flat at the tip. So
`vcarve_paths` walks the region of the closed paths (the letters, with their holes)
inward, step by step, and gives every inset loop with the Z at which the bit runs
there: the surface keeps the full width of the shape and the groove underneath
follows it, which is what makes a V-carved letter read sharply.

The step is chosen so the ridge a pass leaves between two neighbouring grooves stays
small: two passes `step` apart meet in a ridge of `step / (2 tan(angle / 2))` above
the floor of the groove, and the default keeps that under 0.05 mm. The passes run
from the outside in and from shallow to deep, so the bit never plunges full depth
into wood that was not cut before.

Two ends can stop the walk. The inset runs empty at the centre line of the shape -
then the last pass is refined onto that line. Or the depth reaches `max_depth` while
the shape is still wider than the cone there: the inset at `max_depth` stays, and
that middle is cleared with a **flat pocket** at `max_depth` (`cam.pocket_paths`
with the cutter diameter at that depth, `2 max_depth tan(angle / 2) + tip_d`), so a
wide letter gets a flat bottom instead of one long V-valley.

Z = 0 is the top of the material, as in `volura/gcode_mill.py`; every Z here is
negative.
"""
from __future__ import annotations

import math

import manifold3d as mf
import numpy as np

from . import cam
from .i18n import tr
from .vector2d import Drawing

#: the ridge between two neighbouring passes stays under this, in mm
SCALLOP = 0.05
#: the last pass is refined onto the centre line of the shape to this, in mm
REFINE = 1e-4


# --------------------------------------------------------------------------
#  helpers
# --------------------------------------------------------------------------

def _half_angle(angle) -> float:
    """tan(angle / 2) of the included angle of the V-bit."""
    return math.tan(math.radians(float(angle)) / 2.0)


def _depth(r, half, tip_d) -> float:
    """How deep the bit goes when its centre runs `r` inside the outline."""
    return (float(r) - float(tip_d) / 2.0) / half


def _inset(region: mf.CrossSection, r) -> list[np.ndarray]:
    """The region moved `r` millimetres inwards, as closed loops."""
    try:
        cs = region.offset(-float(r), mf.JoinType.Round, 2.0)
    except Exception:                       # manifold3d sometimes rejects a jump
        return []
    if cs.is_empty():
        return []
    return [np.ascontiguousarray(np.asarray(q, dtype=float))
            for q in cs.to_polygons() if len(q) >= 3]


def _centre_line(region: mf.CrossSection, lo, hi) -> float:
    """The largest inset between `lo` (still area) and `hi` (empty), found by halving.

    That is the centre line of the shape: the last pass runs there, so the groove
    ends in a point instead of leaving a ridge of uncut wood down the middle.
    """
    lo, hi = float(lo), float(hi)
    while hi - lo > REFINE:
        mid = 0.5 * (lo + hi)
        if _inset(region, mid):
            lo = mid
        else:
            hi = mid
    return lo


# --------------------------------------------------------------------------
#  the toolpaths
# --------------------------------------------------------------------------

def vcarve_paths(paths, angle=60.0, max_depth=3.0, tip_d=0.0, step=None) -> list:
    """The V-carve toolpaths of the closed paths: every loop with its Z.

    `paths` are the closed shapes of one layer (a list of paths or a `Drawing`);
    `angle` is the included angle of the V-bit in degrees, `max_depth` the deepest
    the cut may go and `tip_d` the diameter of the flat at the tip of the bit. The
    result is a list of `(pts, z)` with `pts` an (N, 2) closed polyline - the first
    point is not repeated - and `z` the negative depth at which the centre of the
    bit runs along it, from the outside in and shallow to deep.

    `step` is how far the inset moves inward per pass; without it the step keeps
    the ridge between two passes under `SCALLOP` (see the module docstring). When
    the shape is wider than the cone reaches at `max_depth`, the inset at that
    depth stays and its middle comes back as the flat pocket that clears it, at
    `z = -max_depth`.
    """
    angle = float(angle)
    max_depth = float(max_depth)
    tip_d = float(tip_d)
    if not 20.0 <= angle <= 150.0:
        raise ValueError(tr("The V-bit angle must be between 20 and 150 degrees."))
    if max_depth <= 0.0:
        raise ValueError(tr("The depth of the V-carve must be greater than zero."))
    if tip_d < 0.0:
        raise ValueError(tr("The tip diameter may not be negative."))
    paths = list(paths.paths if isinstance(paths, Drawing) else paths)
    region = cam.region_of(paths)
    if region.is_empty():
        return []
    half = _half_angle(angle)
    if step is None:
        step = 2.0 * SCALLOP * half
    step = max(float(step), 1e-6)
    r_deep = max_depth * half + tip_d / 2.0    # the inset at the full depth
    out: list[tuple[np.ndarray, float]] = []
    r = tip_d / 2.0                            # the tip of the bit on the outline
    while r < r_deep - 1e-9:
        loops = _inset(region, r)
        if loops:
            out.extend((q, -_depth(r, half, tip_d)) for q in loops)
            r += step
            continue
        # the centre line of the shape is reached: the last pass runs on it
        r = _centre_line(region, r - step, r)
        for q in _inset(region, r):
            out.append((q, -_depth(r, half, tip_d)))
        return out
    # the cone at the full depth: when the shape is wider than that, the inset
    # stays and its middle is cleared with a flat pocket at max_depth
    loops = _inset(region, r_deep)
    if loops:
        out.extend((q, -max_depth) for q in loops)
        for q in cam.pocket_paths(paths, 2.0 * max_depth * half + tip_d):
            out.append((q, -max_depth))
    return out