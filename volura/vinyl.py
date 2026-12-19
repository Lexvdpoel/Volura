"""HPGL for a drag-knife vinyl cutter: the blade offset, the order of the cuts and the text.

No Qt in this file. The layers and paths of the worksheet (`volura/vector2d.py`) become
the plain text a drag-knife cutter understands, so it can be tested on its own and reused
by the export in `volura/app.py`.

A **drag knife** is a swivel blade on a small cutter: the tip of the blade trails
`offset` millimetres (0.25 or 0.5 on most machines) behind the axis of the holder, and
the blade turns freely around that axis. The holder must therefore follow a path that
makes the **tip** follow the drawing:

* along a straight line or a gentle curve the holder is the path shifted forward by
  `offset` along the direction of travel, so the tip is exactly on the drawing;
* at a corner sharper than `swivel_angle` (30 degrees of direction change by default)
  the holder cannot turn with the tip: it goes **past** the corner by `offset` along the
  incoming direction, then swivels on an arc of radius `offset` around the corner point
  - the tip pivots on the corner - until the blade points along the outgoing direction,
  and then continues along the path shifted forward again. At the start of a closed path
  the closing point is a corner like any other;
* a closed path is cut `overcut` millimetres (1.0 by default) past its start along its
  first segment, so the seam where the cut starts and ends is cut through;
* open paths have no overcut and swivel at their corners like any other.

The order in which the paths are cut keeps the vinyl from shifting: the inner contours
(the holes of an O, the counter of a letter) are cut before the outer ones that hold
them, and within one depth the nearest path comes next - the rule of `cam.nesting_depth`
through `gcode.cut_order`.

The text itself is **HPGL**: `IN;` to initialise, `PU x,y;` to lift the knife and move,
`PD x,y,x,y,...;` to cut, all in plotter units (40 per millimetre by default), integer
coordinates, Y up as on the worksheet, and `PU0,0;` at the end. Heat-transfer vinyl is
cut mirrored, so `mirror` flips X within the width of the job.
"""
from __future__ import annotations

import math

import numpy as np

from .gcode import cut_order as _laser_cut_order
from .i18n import tr
from .vector2d import Drawing, VPath

#: the blade offset and the overcut a drag knife may have: millimetres
MAX_OFFSET = 2.0
MAX_OVERCUT = 5.0
#: the chord error of the sampled swivel arcs, in millimetres
SWIVEL_TOL = 0.01
#: plotter units per millimetre of a common cutter (0.025 mm steps)
UNITS_PER_MM = 40
#: the gaps between shapes narrower than this get no weeding line
WEED_GAP = 2.0
#: the distance between the weeding lines when the export switches them on
WEED_SPACING = 5.0


# --------------------------------------------------------------------------
#  helpers
# --------------------------------------------------------------------------

def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = float(np.hypot(v[0], v[1]))
    return v / n if n > 0.0 else np.zeros(2)


def _check(offset, overcut):
    """The blade offset and the overcut, or a ValueError that names the machine."""
    offset, overcut = float(offset), float(overcut)
    if not 0.0 <= offset <= MAX_OFFSET:
        raise ValueError(tr("The blade offset must be between 0 and 2 mm."))
    if not 0.0 <= overcut <= MAX_OVERCUT:
        raise ValueError(tr("The overcut must be between 0 and 5 mm."))
    return offset, overcut


def _edge_dirs(run: np.ndarray) -> list[np.ndarray]:
    """The unit direction of every edge of the polyline `run`."""
    return [_unit(v) for v in run[1:] - run[:-1]]


def _turn_angle(d_in: np.ndarray, d_out: np.ndarray) -> float:
    """The signed angle from `d_in` to `d_out`, in degrees, in (-180, 180]."""
    cross = float(d_in[0] * d_out[1] - d_in[1] * d_out[0])
    dot = float(d_in[0] * d_out[0] + d_in[1] * d_out[1])
    return math.degrees(math.atan2(cross, dot))


def _arc(center, a0, a1, radius, tol=SWIVEL_TOL) -> list[np.ndarray]:
    """The points of the arc from angle `a0` to `a1` around `center`, endpoints included.

    The arc is sampled so the chord error stays at or below `tol`: a chord of the step
    angle `a` of a circle of radius `radius` sags `radius * (1 - cos(a / 2))`.
    """
    sweep = a1 - a0
    limit = 2.0 * math.acos(max(-1.0, min(1.0, 1.0 - tol / radius)))
    n = max(2, int(math.ceil(abs(sweep) / limit))) if abs(sweep) > 1e-12 else 1
    out = []
    for k in range(n + 1):
        a = a0 + sweep * k / n
        out.append(np.asarray(center, dtype=float)
                   + radius * np.array([math.cos(a), math.sin(a)]))
    return out


# --------------------------------------------------------------------------
#  the holder path of one path
# --------------------------------------------------------------------------

def _corner(out, vertex, d_in, d_out, offset, swivel_angle):
    """The holder points around one corner of the tip path, appended to `out`.

    A corner sharper than `swivel_angle` degrees gets the swivel: the arc of radius
    `offset` around the corner point, from the way past the corner along the incoming
    direction to the way out along the outgoing one. A gentler corner is simply the
    vertex shifted forward by `offset` along the outgoing direction.
    """
    turn = _turn_angle(d_in, d_out)
    if offset > 0.0 and abs(turn) > swivel_angle:
        a0 = math.atan2(d_in[1], d_in[0])
        out.extend(_arc(vertex, a0, a0 + math.radians(turn), offset))
    else:
        out.append(vertex + offset * d_out)


def knife_path(pts, closed, offset, swivel_angle=30.0, overcut=1.0) -> np.ndarray:
    """The holder path for one path: the points the machine drives the holder through.

    `pts` are the points of the drawing the tip must follow and `closed` says whether the
    path closes. With `offset` the holder is the path shifted forward along the direction
    of travel; at a corner sharper than `swivel_angle` degrees the holder goes past the
    corner by `offset` and swivels on an arc of radius `offset` around the corner point,
    so the tip pivots on the corner (see the module docstring). A closed path ends with
    an overcut of `overcut` millimetres along its first segment, the closing point being
    a corner like any other; an open path has neither.

    The result is a polyline of the holder: for a closed path it starts and closes at the
    first point of the drawing and ends with the overcut point.
    """
    offset, overcut = _check(offset, overcut)
    p = np.asarray(pts, dtype=float)
    if closed and len(p) > 1 and np.allclose(p[0], p[-1], atol=1e-9):
        p = p[:-1]                        # the closing point is not a vertex of its own
    if len(p) < 2:
        return np.ascontiguousarray(p)
    run = np.vstack([p, p[:1]]) if closed else p
    dirs = _edge_dirs(run)
    out = [run[0] + offset * dirs[0]]
    for i in range(1, len(run) - 1):
        _corner(out, run[i], dirs[i - 1], dirs[i], offset, swivel_angle)
    if closed:
        # the closing point is a corner like any other, and the overcut follows it
        _corner(out, run[-1], dirs[-1], dirs[0], offset, swivel_angle)
        if overcut > 0.0:
            out.append(run[0] + (offset + overcut) * dirs[0])
    else:
        out.append(run[-1] + offset * dirs[-1])
    return np.ascontiguousarray(np.array(out, dtype=float))


# --------------------------------------------------------------------------
#  the order of the cuts
# --------------------------------------------------------------------------

def cut_order(paths) -> list[VPath]:
    """The order in which the cutter runs the paths, as new paths; the input is left as it is.

    The vinyl must not shift while it is cut, so the inner contours go first: the counter
    of an O before the outside of the O, an island in a hole before that hole, and the
    holes of a letter before the letter itself (`cam.nesting_depth`, the same rule as
    `gcode.cut_order`, which also starts every closed loop at the vertex nearest the
    head). Within one depth the nearest path comes next.
    """
    return _laser_cut_order(paths)


# --------------------------------------------------------------------------
#  the weed box and the weeding lines
# --------------------------------------------------------------------------

def weed_box(paths, margin=3.0) -> np.ndarray:
    """The rectangle around everything, `margin` millimetres outside the bounding box.

    A closed path of four points, so the cutter walks around the outside of the job and
    the pieces stay held in the sheet until the end.
    """
    pts = np.concatenate([np.asarray(p.pts, dtype=float) for p in paths if len(p.pts)], axis=0)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    m = float(margin)
    return np.array([[lo[0] - m, lo[1] - m], [hi[0] + m, lo[1] - m],
                     [hi[0] + m, hi[1] + m], [lo[0] - m, hi[1] + m]], dtype=float)


def weed_lines(paths, box, spacing=0.0) -> list[np.ndarray]:
    """Vertical weeding lines from the bottom of the box to its top, between the shapes.

    `spacing` 0 means none. With a spacing, every gap between the bounding boxes of
    neighbouring separate shapes that is wider than `WEED_GAP` millimetres gets a line in
    its middle, from the bottom of the box to its top, and a gap wider than `spacing`
    gets a line every `spacing` millimetres. A line never crosses a shape. The lines are
    open paths of two points.
    """
    spacing = float(spacing)
    if spacing <= 0.0:
        return []
    box = np.asarray(box, dtype=float)
    y0, y1 = float(box[:, 1].min()), float(box[:, 1].max())
    spans = sorted((float(np.asarray(p.pts, dtype=float)[:, 0].min()),
                    float(np.asarray(p.pts, dtype=float)[:, 0].max()))
                   for p in paths if len(p.pts))
    merged = []                                 # the x-areas the shapes cover
    for a, b in spans:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    gaps = [(merged[i][1], merged[i + 1][0]) for i in range(len(merged) - 1)
            if merged[i + 1][0] - merged[i][1] > WEED_GAP]
    out = []
    for a, b in gaps:
        n = max(1, int((b - a) / spacing))
        for k in range(n):
            x = a + (k + 0.5) * (b - a) / n
            out.append(np.array([[x, y0], [x, y1]], dtype=float))
    return out


#: the weeding lines under a name the `weed_lines` option of `hpgl` cannot hide in its scope
_weed_lines = weed_lines


# --------------------------------------------------------------------------
#  the text for the machine
# --------------------------------------------------------------------------

def _fmt(x, y) -> str:
    return f"{int(round(float(x)))},{int(round(float(y)))}"


def hpgl(drawing, layers, offset=0.25, swivel_angle=30.0, overcut=1.0,
         weed_margin=None, weed_lines=False, units_per_mm=UNITS_PER_MM, mirror=False) -> str:
    """The drawing as HPGL for a drag-knife cutter: the whole text, ready to send or save.

    Only the paths of the layers in `layers` are cut, open and closed alike: every path
    becomes a `PD` run of the holder path of `knife_path`, reached with a `PU` move. The
    paths run in `cut_order`, the holes before the shapes around them. The weed box - and
    with `weed_lines` the weeding lines - is cut **last**, around everything.

    The coordinates are integers of `units_per_mm` plotter units per millimetre (40 by
    default), Y up as on the worksheet; `mirror` flips X, for heat-transfer vinyl, which
    is cut mirrored and pressed face down, mirrored within the job's own width. A drawing without a path on the chosen layers
    gives a ValueError, since HPGL that cuts nothing is not a result.
    """
    offset, overcut = _check(offset, overcut)
    drawing = drawing if isinstance(drawing, Drawing) else Drawing(paths=list(drawing))
    names = {str(n) for n in (layers or ())}
    paths = [p for p in drawing.paths
             if p.layer in names and len(np.asarray(p.pts, dtype=float)) >= 2]
    if not paths:
        raise ValueError(tr("There is nothing on the worksheet for the vinyl cutter."))
    upm = float(units_per_mm)
    runs = [knife_path(p.pts, p.closed, offset, swivel_angle, overcut)
            for p in cut_order(paths)]
    extra = []
    if weed_margin is not None:
        box = weed_box(paths, float(weed_margin))
        extra.append(knife_path(box, True, offset, swivel_angle, overcut))
        if weed_lines:
            for line in _weed_lines(paths, box, WEED_SPACING):
                extra.append(knife_path(line, False, offset, swivel_angle, 0.0))
    out = ["IN;"]
    # mirrored around the middle of the job, so the X coordinates stay where the job
    # was and never go negative (a cutter clips what lies left of its origin)
    allx = np.concatenate([np.asarray(r, dtype=float)[:, 0] for r in runs + extra])
    flip = float(allx.min() + allx.max())

    def emit(pts):
        xy = np.asarray(pts, dtype=float)
        xs = upm * ((flip - xy[:, 0]) if mirror else xy[:, 0])
        ys = upm * xy[:, 1]
        out.append(f"PU{_fmt(xs[0], ys[0])};")
        if len(xy) > 1:
            out.append("PD" + ",".join(_fmt(x, y) for x, y in zip(xs[1:], ys[1:])) + ";")

    for pts in runs + extra:
        emit(pts)
    out.append("PU0,0;")
    return "\n".join(out) + "\n"