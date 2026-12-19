"""The material test: a grid of small squares, every one burned with its own power and speed.

No Qt in this file - the letters of the labels come from `boxgen._fit_label`, which is quiet
without a Qt app - so a grid can be made, measured and tested on its own.

No two materials and no two lasers are alike: what engraves well on one sheet of plywood
burns through the next. So Volura lays a grid of squares on the worksheet, the power rising
from left to right and the speed from bottom to top, and every square burns on a layer of
its own with its power, its speed and its number of passes. One run on a scrap of the
material then shows which square burns darkest or cuts clean through, and that power and
that speed go on the layer of the real job.

The grid is data and not a part: `material_test()` gives the squares, the letters of the
labels and the layers to put on the worksheet, `test_drawing()` turns that into a `Drawing`
the window merges beside what is already there, and `burn_seconds()` says how long the run
takes.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .boxgen import _fit_label
from .i18n import tr
from .laser_image import estimate
from .vector2d import (DEFAULT_IMAGE_INTERVAL, Drawing, default_params, job_estimate,
                       layer_param)

#: the colour of every layer of a test: not a colour of the default layers, so a test is
#: easy to spot and to delete again
TEST_COLOR = "#8080ff"
#: the power and the speed of the label layer: low and fast, so the labels never burn through
LABEL_POWER = 15.0
#: the name of the layer the letters of the axes stand on
LABEL_LAYER = "Test labels"
#: the smallest square that still reads as a square, in mm
MIN_CELL = 3.0
#: the most columns and the most rows of a grid
MAX_CELLS = 10
#: mm of air between the grid and its labels
LABEL_ROOM = 1.0
#: mm of air between the numbers of an axis and the title of that axis
TITLE_ROOM = 1.0
#: the width of the letters of an axis, as a multiple of their height
LABEL_WIDTH = 2.5

#: the source number of the whole test: the squares and the letters move as one part
SRC = 1


@dataclass
class Cell:
    """One square of the test: its power, its speed, the layer it burns on and its loop."""

    power: float
    speed: float
    layer: str
    loop: np.ndarray
    filled: bool
    col: int
    row: int


def _range(values) -> tuple:
    """The two numbers of a range: a range with less than two of them is no range."""
    got = list(values)
    if len(got) < 2:
        raise ValueError(tr("A material test needs a value to start at and one to end at."))
    return float(got[0]), float(got[1])


def _step(span) -> float:
    """The step a value of a test is rounded to: a tenth under a range of ten or less."""
    return 0.1 if float(span) < 10.0 else 1.0


def _values(lo, hi, count, step) -> list:
    """`count` values evenly from `lo` to `hi`, every one rounded to `step`."""
    lo, hi = float(lo), float(hi)
    out = []
    for i in range(count):
        v = lo + (hi - lo) * i / (count - 1)
        out.append(round(round(v / step) * step, 6))
    return out


def _layer_name(base, used) -> str:
    """`base` when it is free, and "… 2", "… 3", … when the rounding put two squares together."""
    name = base
    n = 2
    while name in used:
        name = f"{base} {n}"
        n += 1
    used.add(name)
    return name


def _square(x, y, cell) -> np.ndarray:
    """The four corners of a square of `cell` mm at (x, y), counter-clockwise."""
    return np.array([[x, y], [x + cell, y], [x + cell, y + cell], [x, y + cell]], dtype=float)


def _shift(loops, at):
    """Loops moved to `at`, which is where their middle stands."""
    off = np.asarray(at, dtype=float)
    return [np.ascontiguousarray(np.asarray(L, dtype=float) + off) for L in loops]


def material_test(op="engrave", powers=(10.0, 100.0), speeds=(5.0, 50.0), cols=5, rows=5,
                  cell=10.0, gap=3.0, label_height=3.0, passes=1) -> dict:
    """A grid of squares, one per power and speed, that shows what a material takes.

    The power rises from left to right: column `i` burns at a power evenly between
    `powers[0]` and `powers[1]`. The speed rises from bottom to top: row 0 stands at the
    bottom and burns at `speeds[0]`, the top row at `speeds[1]`. So the square that takes the
    most energy - a lot of power over a slow head - stands at the bottom right, and the one
    that burns the lightest at the top left.

    With op "engrave" every square is a filled square on a raster layer of its own, because
    a material test is about how dark a fill burns; with op "cut" every square is an outline
    on a cut layer of its own, to ask whether it cuts through. The values are rounded to a
    sensible step: a whole per cent and a whole mm/s, and a tenth of a mm/s over a speed
    range below 10.

    Along with the grid stand the letters: the power under every column, the speed left of
    every row and the two axis titles, all on one engrave layer at a low power and the fast
    speed of the test, so the labels never burn through. Without fonts there are no letters
    and the order of the grid still tells the squares apart.

    Returns `{"cells", "labels", "layers"}`: the squares (a `Cell` per square), the loops of
    the letters in worksheet coordinates, and one `(name, op, params)` per layer - the
    squares first and the label layer last, with names that are unique even when the
    rounding puts two squares on the same power and speed.
    """
    kind = str(op)
    if kind not in ("engrave", "cut"):
        raise ValueError(tr("A material test either engraves or cuts."))
    cols, rows = int(cols), int(rows)
    if not 2 <= cols <= MAX_CELLS or not 2 <= rows <= MAX_CELLS:
        raise ValueError(tr("A material test has between 2 and {n} columns and rows.")
                         .format(n=MAX_CELLS))
    p_lo, p_hi = _range(powers)
    if not (0.0 <= p_lo <= 100.0) or not (0.0 <= p_hi <= 100.0):
        raise ValueError(tr("The power of a material test stays between 0 and 100 %."))
    s_lo, s_hi = _range(speeds)
    if s_lo <= 0.0 or s_hi <= 0.0:
        raise ValueError(tr("The speed of a material test must be greater than zero."))
    cell = float(cell)
    if cell < MIN_CELL:
        raise ValueError(tr("The squares of a material test are at least {n} mm.")
                         .format(n=MIN_CELL))
    gap = float(gap)
    if gap < 0.0:
        raise ValueError(tr("The gap between two squares of a material test is not negative."))
    passes = int(passes)
    if passes < 1:
        raise ValueError(tr("Every square of a material test is burned at least once."))

    lh = max(0.5, float(label_height))
    th = 0.8 * lh                            # the height of the axis titles
    wide = LABEL_WIDTH * lh                  # the room the letters of an axis take
    pw = _values(p_lo, p_hi, cols, _step(p_hi - p_lo))
    sp = _values(s_lo, s_hi, rows, _step(s_hi - s_lo))
    pitch = cell + gap
    grid_w = cols * pitch - gap
    grid_h = rows * pitch - gap
    filled = kind == "engrave"
    cell_op = "raster" if filled else "cut"

    cells, layers, used = [], [], set()
    for row in range(rows):
        for col in range(cols):
            power, speed = pw[col], sp[row]
            name = _layer_name(f"Test {power:g}% {speed:g} mm/s", used)
            layers.append((name, cell_op, {"power": power, "speed": speed, "passes": passes}))
            cells.append(Cell(power, speed, name, _square(col * pitch, row * pitch, cell),
                              filled, col, row))

    labels = []
    for col, power in enumerate(pw):
        at = (col * pitch + 0.5 * cell, -(LABEL_ROOM + 0.5 * lh))
        labels += _shift(_fit_label(f"{power:g}", lh, pitch - 1.0), at)
    for row, speed in enumerate(sp):
        at = (-(LABEL_ROOM + 0.5 * wide), row * pitch + 0.5 * cell)
        labels += _shift(_fit_label(f"{speed:g}", lh, wide), at)
    at = (0.5 * grid_w, -(LABEL_ROOM + lh + TITLE_ROOM + 0.5 * th))
    labels += _shift(_fit_label(tr("power %"), th, grid_w), at)
    at = (-(LABEL_ROOM + wide + TITLE_ROOM + 0.5 * wide), 0.5 * grid_h)
    labels += _shift(_fit_label(tr("mm/s"), th, wide), at)

    layers.append((_layer_name(LABEL_LAYER, used), "engrave",
                   {"power": LABEL_POWER, "speed": max(sp), "passes": 1}))
    return {"cells": cells, "labels": labels, "layers": layers}


def of(options) -> dict:
    """The material test the fields of a dialog ask for.

    `options` are the keys of `MaterialTestDialog.options()`: a kind, a power and a speed to
    start at and one to end at, the number of columns and rows, the square, the gap and the
    passes.
    """
    return material_test(op=options["kind"],
                         powers=(options["power_from"], options["power_to"]),
                         speeds=(options["speed_from"], options["speed_to"]),
                         cols=options["cols"], rows=options["rows"], cell=options["cell"],
                         gap=options["gap"], passes=options["passes"])


def test_drawing(made) -> Drawing:
    """The material test as a drawing: its layers, its squares and its letters.

    Every square and every letter carries the same source number, so the worksheet moves the
    test with its labels as one part, as it does with the comb of a fit test.
    """
    dr = Drawing()
    for name, op, params in made["layers"]:
        lay = dr.ensure_layer(name, TEST_COLOR, op)
        lay.params = dict(default_params(op))
        lay.params.update(params)
    used = {c.layer for c in made["cells"]}
    label = next(n for n, _op, _params in made["layers"] if n not in used)
    for c in made["cells"]:
        dr.add_path(c.loop, closed=True, layer=c.layer, filled=c.filled, src=SRC)
    for loop in made["labels"]:
        dr.add_path(loop, closed=True, layer=label, filled=True, src=SRC)
    return dr


def burn_seconds(drawing) -> float:
    """How long the material test takes to burn, in seconds.

    `vector2d.job_estimate` leaves a raster layer out of its total when the layer carries no
    picture - the time of a fill follows from the line spacing - and an engrave test is
    nothing but a field of raster fills, so the fills of the squares are counted here with
    `laser_image.estimate` and added to what the estimate says of the rest, the letters and
    the rapid moves. A cut test needs no counting of its own: its layers are cut layers.
    """
    total = float(job_estimate(drawing)["total"] or 0.0)
    for name, lay in drawing.layers.items():
        if lay.op != "raster" or not getattr(lay, "visible", True):
            continue
        speed = float(layer_param(lay, "speed") or 0.0)
        if speed <= 0.0:
            continue
        dot = float(layer_param(lay, "interval", DEFAULT_IMAGE_INTERVAL) or 0.1)
        passes = int(layer_param(lay, "passes"))
        for p in drawing.paths:
            if p.layer != name or len(p.pts) < 3 or "image" in (p.meta or {}):
                continue                      # a picture is timed by job_estimate itself
            box = np.asarray(p.pts, dtype=float)
            rows = max(1, int(math.ceil((box[:, 1].max() - box[:, 1].min()) / dot)))
            cols = max(1, int(math.ceil((box[:, 0].max() - box[:, 0].min()) / dot)))
            total += float(estimate(np.ones((rows, cols)), dot=dot, feed=speed * 60.0,
                                    passes=passes)["seconds"])
    return total