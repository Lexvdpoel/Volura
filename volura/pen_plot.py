"""HPGL and G-code for a pen plotter: the order of the draws, the hatch and the text.

No Qt in this file. The layers and paths of the worksheet (`volura/vector2d.py`) become
the plain text a pen plotter understands, so it can be tested on its own and reused by
the export in `volura/app.py`.

A **pen plotter** holds a pen on two axes over the paper: a fineliner on a servo lift as
on an AxiDraw or a DIY servo plotter, or one of the eight pens of a classic HPGL plotter.
It draws what the worksheet draws, but with a pen instead of a blade, and that changes
three things:

* there is no inside-first rule: a pen does not shift the paper, so the paths run in the
  order that keeps the **travel** short (`plot_order`), the nearest path next;
* HPGL and G-code have no fill: a shape that is meant to be filled is drawn as parallel
  pen strokes, the **hatch** (`hatch_layer`), with the even-odd rule of the drawing so a
  hole - another closed path of the layer - stays empty;
* the pen is lifted between the paths (`PU` in HPGL, the pen-up words and a rapid in
  G-code), and two paths whose ends touch are drawn without lifting it, so the line
  stays unbroken.

The text is **HPGL** for the classic plotters - `IN;`, `SP1;` to pick pen one, `PU` to
lift and move, `PD` to draw - with integer plotter units, 40 per millimetre as in
`volura/vinyl.py`, and **G-code** with a servo pen lift for the rest: millimetres,
absolute coordinates, and the pen up and pen down as the words of the machine.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from .gcode import _entry, _num
from .i18n import tr
from .vector2d import Drawing, VPath
from .vinyl import UNITS_PER_MM, _fmt

#: the pens a plotter knows: SP1 to SP8
PENS = 8
#: the hatch spacing a pen plotter may have, in millimetres
MIN_SPACING = 0.2
MAX_SPACING = 10.0
#: two paths whose ends lie this close are drawn without lifting the pen, in millimetres
MERGE_TOL = 0.05
#: the words that lift and press a servo pen, the S word of the spindle
PEN_UP = "M3 S30"
PEN_DOWN = "M3 S90"
#: the feed of a draw and of a travel over the paper, in mm/min
FEED = 3000.0
TRAVEL = 6000.0
#: the pen waits this long after it is down, in seconds, so the ink reaches the paper
DWELL = 0.15


# --------------------------------------------------------------------------
#  helpers
# --------------------------------------------------------------------------

def _check_spacing(spacing) -> float:
    """The hatch spacing in millimetres, or a ValueError."""
    spacing = float(spacing)
    if not MIN_SPACING <= spacing <= MAX_SPACING:
        raise ValueError(tr("The hatch spacing must be between 0.2 and 10 mm."))
    return spacing


def _check_pen(number) -> int:
    """A pen number, or a ValueError: a plotter has pens 1 to 8."""
    try:
        n = int(number)
    except (TypeError, ValueError):
        n = 0
    if not 1 <= n <= PENS:
        raise ValueError(tr("The pen number must be between 1 and 8."))
    return n


def _pen_numbers(layers, pens) -> dict:
    """The pen of every layer that draws: the number `pens` gives it, else 1, 2, 3 in order.

    A layer without a path costs no pen, so the pens follow the layers that draw and not
    the ones that were merely chosen.
    """
    given = {str(k): v for k, v in dict(pens or {}).items()}
    return {name: _check_pen(given.get(name, k))
            for k, name in enumerate((str(n) for n in (layers or ())), start=1)}


def _closed_edges(paths) -> list:
    """The edges of the closed paths, as pairs of points; an open path has no inside."""
    edges = []
    for path in paths:
        pts = np.asarray(path.pts, dtype=float)
        if not path.closed or len(pts) < 3:
            continue
        run = np.vstack([pts, pts[:1]])
        edges += list(zip(run[:-1], run[1:]))
    return edges


def _join(segments, tol=1e-6) -> list[np.ndarray]:
    """Consecutive hatch segments that touch as one run, so the pen stays down in a fill."""
    out = []
    run = None
    for a, b in segments:
        if run is None:
            run = [a, b]
        elif np.allclose(a, run[-1], atol=tol):
            run.append(b)
        elif np.allclose(b, run[-1], atol=tol):
            run.append(a)
        else:
            out.append(np.array(run, dtype=float))
            run = [a, b]
    if run is not None:
        out.append(np.array(run, dtype=float))
    return out


def _run_length(pts, closed) -> float:
    """The length the pen draws along one run; a closed path includes its closing segment."""
    run = np.vstack([pts, pts[:1]]) if closed else pts
    if len(run) < 2:
        return 0.0
    step = np.diff(run, axis=0)
    return float(np.hypot(step[:, 0], step[:, 1]).sum())


def _travel_from(runs, pos):
    """The pen-up travel from `pos` over the runs (points, closed), and where the pen ends."""
    total = 0.0
    for pts, closed in runs:
        pts = np.asarray(pts, dtype=float)
        if len(pts) < 2:
            continue
        total += float(np.hypot(*(pos - pts[0])))
        pos = pts[0] if closed else pts[-1]   # a closed path ends where it began
    return total, pos


# --------------------------------------------------------------------------
#  the order of the draws and the travel
# --------------------------------------------------------------------------

def plot_order(paths) -> list[VPath]:
    """The order in which the pen runs the paths, as new paths; the input is left as it is.

    A pen does not shift the paper, so there is no inside-first rule as for the laser or
    the drag knife (`gcode.cut_order`, `vinyl.cut_order`): the path that lies nearest the
    pen comes next, and the pen then stands at the end of that path. A closed loop starts
    at its vertex nearest the pen and an open path is drawn backwards when its far end is
    nearer, so the pen travels as little as it can between the paths.
    """
    rest = list(paths.paths if isinstance(paths, Drawing) else paths)
    out: list[VPath] = []
    pos = np.zeros(2)
    while rest:
        runs = [_entry(p, pos) for p in rest]
        i = int(np.argmin([d for _pts, d in runs]))
        pts, _d = runs[i]
        path = rest.pop(i)
        out.append(replace(path, pts=np.ascontiguousarray(pts)))
        if len(pts):
            pos = pts[0] if path.closed else pts[-1]
    return out


def travel_length(paths) -> float:
    """The pen-up travel of a job in millimetres: from (0, 0) through `plot_order` and back.

    The moves the pen makes with the pen up and nothing of the draws themselves; what the
    tests compare and what a single layer of a job costs.
    """
    runs = [(np.asarray(p.pts, dtype=float), p.closed) for p in plot_order(paths)]
    total, pos = _travel_from(runs, np.zeros(2))
    return total + float(np.hypot(*pos))


def job_lengths(drawing, layers, hatch_layers=(), spacing=1.0, angle=45.0) -> tuple[float, float]:
    """The length of what the pen draws and of the pen-up travel of a job, in millimetres.

    What the export dialog shows next to the preview: the drawn length is the outlines and,
    for the layers in `hatch_layers`, their hatch; the travel is the pen-up moves, from
    (0, 0) through the paths of every layer in `plot_order`, layer after layer as the
    machine runs them, and back to (0, 0).
    """
    jobs = _layer_runs(drawing, layers, hatch_layers, spacing, angle)
    draw = travel = 0.0
    pos = np.zeros(2)
    for _name, outlines, lines in jobs:
        for pts, closed in outlines:
            draw += _run_length(np.asarray(pts, dtype=float), closed)
        step, pos = _travel_from(outlines, pos)
        travel += step
        for line in lines:
            line = np.asarray(line, dtype=float)
            draw += _run_length(line, False)
            travel += float(np.hypot(*(pos - line[0])))
            pos = line[-1]
    travel += float(np.hypot(*pos))
    return draw, travel


# --------------------------------------------------------------------------
#  the hatch
# --------------------------------------------------------------------------

def hatch_layer(paths, spacing=1.0, angle=45.0) -> list[np.ndarray]:
    """The hatch of a layer: parallel lines inside its closed paths, as runs of points.

    The lines run at `angle` degrees over X and lie `spacing` millimetres apart. Every
    line is a scanline that counts the edges it crosses and draws between the first and
    the second crossing, the third and the fourth (the even-odd rule), so a hole - another
    closed path of the same layer - stays empty and two shapes that touch are filled as
    one. Consecutive lines that touch are joined into one run, so the pen stays down
    inside a fill; a run is an open polyline of two points or more. A layer without a
    closed path gives nothing.
    """
    spacing = _check_spacing(spacing)
    edges = _closed_edges(paths)
    if not edges:
        return []
    ca, sa = math.cos(math.radians(float(angle))), math.sin(math.radians(float(angle)))

    def into(p):
        """A point in the frame where the hatch lines run horizontally."""
        return (p[0] * ca + p[1] * sa, -p[0] * sa + p[1] * ca)

    def back(p):
        """A point of that frame back on the worksheet."""
        return (p[0] * ca - p[1] * sa, p[0] * sa + p[1] * ca)

    edges = [(into(a), into(b)) for a, b in edges]
    lo = min(min(a[1], b[1]) for a, b in edges)
    hi = max(max(a[1], b[1]) for a, b in edges)
    segments = []
    k = 0
    while True:
        y = lo + (k + 0.5) * spacing
        if y >= hi:
            break
        xs = []
        for (x0, y0), (x1, y1) in edges:
            if (y0 <= y < y1) or (y1 <= y < y0):   # an edge is crossed once, at a vertex too
                t = (y - y0) / (y1 - y0)
                xs.append(x0 + t * (x1 - x0))
        xs.sort()
        for a, b in zip(xs[0::2], xs[1::2]):
            if b - a > 1e-9:
                segments.append(np.array([back((a, y)), back((b, y))], dtype=float))
        k += 1
    return _join(segments)


def hatch(path, spacing=1.0, angle=45.0) -> list[np.ndarray]:
    """The hatch lines inside one closed path, as runs of points; see `hatch_layer`."""
    return hatch_layer([path], spacing, angle)


def _layer_runs(drawing, layers, hatch_layers, spacing, angle=45.0) -> list:
    """The runs of every chosen layer: its outlines in `plot_order`, then its hatch.

    A list of (layer, outlines, hatch), where an outline is (points, closed) and the hatch
    the runs of `hatch_layer` over the closed paths of that layer. A layer without a path
    a pen can draw is left out.
    """
    drawing = drawing if isinstance(drawing, Drawing) else Drawing(paths=list(drawing))
    spacing = _check_spacing(spacing)
    filled = {str(n) for n in (hatch_layers or ())}
    out = []
    for name in (str(n) for n in (layers or ())):
        paths = [p for p in drawing.paths
                 if p.layer == name and len(np.asarray(p.pts, dtype=float)) >= 2]
        if not paths:
            continue
        outlines = [(np.asarray(p.pts, dtype=float), bool(p.closed)) for p in plot_order(paths)]
        lines = (hatch_layer([p for p in paths if p.closed], spacing, angle)
                 if name in filled else [])
        out.append((name, outlines, lines))
    return out


# --------------------------------------------------------------------------
#  the text for the machine
# --------------------------------------------------------------------------

def hpgl_pen(drawing, layers, pens=None, hatch_layers=(), spacing=1.0,
             units_per_mm=UNITS_PER_MM, merge_tol=MERGE_TOL, angle=45.0) -> str:
    """The drawing as HPGL for a pen plotter: the whole text, ready to send or save.

    `IN;` to initialise, then per chosen layer `SPn;` - the pen of that layer, `pens`
    mapping a layer name to its pen number (1 to 8) or 1, 2, 3 in the order of the layers
    that draw, since a layer without a path costs no pen - and the paths of that layer in
    `plot_order`: `PU x,y;` to the start and `PD ...;` to draw it. Two paths whose ends lie
    within `merge_tol` millimetres of each other are drawn without lifting the pen, so a
    shape made of two paths stays one line. A closed path on a layer in `hatch_layers` gets
    its outline and the hatch of the layer, the lines `spacing` millimetres apart at `angle`
    degrees over X; every hatch line is reached with a `PU`, since a fill is not a contour.
    The job ends with `SP0;PU0,0;`, the pen back at its rest.

    The coordinates are integers of `units_per_mm` plotter units per millimetre (40 by
    default), Y up as on the worksheet, as in `vinyl.hpgl`. A drawing without a path on
    the chosen layers gives a ValueError, since HPGL that draws nothing is not a result.
    """
    jobs = _layer_runs(drawing, layers, hatch_layers, spacing, angle)
    if not jobs:
        raise ValueError(tr("There is nothing on the worksheet for the pen plotter."))
    pen_of = _pen_numbers([name for name, _outlines, _lines in jobs], pens)
    upm = float(units_per_mm)
    out = ["IN;"]
    for name, outlines, lines in jobs:
        out.append(f"SP{pen_of[name]};")
        end = None
        for pts, closed in outlines:
            pts = np.asarray(pts, dtype=float)
            # a closed path is drawn back to its first point, or its last side is missing
            run = np.vstack([pts, pts[:1]]) if closed and len(pts) > 2 else pts
            if end is not None and float(np.hypot(*(run[0] - end))) <= float(merge_tol):
                out.append("PD" + ",".join(_fmt(x, y) for x, y in upm * run[1:]) + ";")
            else:
                out.append(f"PU{_fmt(*(upm * run[0]))};")
                if len(run) > 1:
                    out.append("PD" + ",".join(_fmt(x, y) for x, y in upm * run[1:]) + ";")
            end = run[-1]
        for line in lines:
            line = np.asarray(line, dtype=float)
            out.append(f"PU{_fmt(*(upm * line[0]))};")
            out.append("PD" + ",".join(_fmt(x, y) for x, y in upm * line[1:]) + ";")
    out.append("SP0;PU0,0;")
    return "\n".join(out) + "\n"


def _gcode_path(pts, closed, up, down, feed, travel, dwell) -> list[str]:
    """One path as G-code: the pen up, the rapid to its start, the pen down and the draw."""
    pts = np.asarray(pts, dtype=float)
    run = np.vstack([pts, pts[:1]]) if closed else pts
    lines = [up,
             f"G0 X{_num(run[0][0])} Y{_num(run[0][1])} F{float(travel):g}",
             down,
             f"G4 P{float(dwell):g}",
             f"G1 X{_num(run[1][0])} Y{_num(run[1][1])} F{float(feed):g}"]
    lines += [f"X{_num(q[0])} Y{_num(q[1])}" for q in run[2:]]
    return lines


def gcode_pen(drawing, layers, up=PEN_UP, down=PEN_DOWN, feed=FEED, travel=TRAVEL,
              dwell=DWELL, hatch_layers=(), spacing=1.0, angle=45.0) -> str:
    """The drawing as G-code for a servo pen plotter: the whole text, ready to send or save.

    Millimetres (G21) and absolute coordinates (G90), then per chosen layer the paths in
    `plot_order`: the pen up (`up`, M3 S30 on a servo plotter), a rapid (G0) to the start
    of the path at the `travel` feed, the pen down (`down`, M3 S90), a wait of `dwell`
    seconds so the ink reaches the paper, and the path as G1 moves at the `feed`. A closed
    path ends where it began. Between two layers the machine waits at M0 under the comment
    `; change the pen`, since the next layer draws with another pen; a job with a single
    layer has no pause. The job ends with the pen up and a rapid back to (0, 0).

    A closed path on a layer in `hatch_layers` gets its outline and the hatch of the layer
    (`hatch_layer`), every hatch line with the pen up to it. A drawing without a path on
    the chosen layers gives a ValueError, since G-code that draws nothing is not a result.
    """
    jobs = _layer_runs(drawing, layers, hatch_layers, spacing, angle)
    if not jobs:
        raise ValueError(tr("There is nothing on the worksheet for the pen plotter."))
    lines = ["G21", "G90", up]
    for k, (name, outlines, hatch_lines) in enumerate(jobs):
        if k:
            # the pen comes off the paper before the machine waits for the next pen
            lines += [up, "; change the pen", "M0"]
        lines.append(f"; layer {name}")
        for pts, closed in outlines:
            lines += _gcode_path(pts, closed, up, down, feed, travel, dwell)
        for line in hatch_lines:
            lines += _gcode_path(line, False, up, down, feed, travel, dwell)
    lines += [up, "G0 X0 Y0"]
    return "\n".join(lines) + "\n"