"""Lattice infill: a gyroid sheet inside a shell, for 3D Printing > Lattice Infill.

No Qt in this file. A part that is solid inside spends three times the filament and, worse,
warps: a mass of plastic that cools slowly shrinks unevenly and pulls the part off the bed.
A shell of a few millimetres around a lattice of plastic and air takes a fraction of the
material and cools evenly, and a gyroid - the sheets of that one surface that twist through
every direction - is strong in every direction and needs no support to print.

The part becomes shell plus lattice. The shell is the part minus its core, the core the part
eroded by `shell`. A true erosion (Manifold.minkowski_difference with a ball) is slow on a
round part of many triangles, so it is approximated by intersecting the part with copies of
itself moved along the 26 directions of a 3 x 3 x 3 grid - the axes, the face diagonals and
the corners: a place is in the core when the part is there in all of them. A wall facing a
direction between those steps is thinner than the step, at worst `STEP_COVER` (0.886) of it,
so the steps are `shell / STEP_COVER` long: the wall of the shell is at least `shell`
everywhere and at most 13 % thicker where the surface faces one of the 26 directions.

The lattice is the gyroid sheet

    sin(kx) cos(ky) + sin(ky) cos(kz) + sin(kz) cos(kx) = 0,      k = 2 pi / cell

with walls of `thickness`, made by Manifold.level_set from the signed distance of that surface
and cut to the core, so it fills the core and grows into its walls. The result is one closed
manifold: the sheets meet the shell everywhere they touch it, and nothing floats. The air
between the sheets stays inside the shell, which is what infill of a print is.
"""
from __future__ import annotations

import math
from typing import Callable, NamedTuple

import manifold3d as mf

from .i18n import tr

#: mm, the size of one period of the sheet: the distance over which it turns once
CELL = 10.0
#: mm, the smallest cell: smaller and the printer cannot tell the sheets apart
CELL_MIN = 4.0
#: mm, the largest cell: bigger and the part has hardly any lattice in it
CELL_MAX = 40.0
#: mm, the thickness of the walls of the sheet
THICKNESS = 1.2
#: mm, the thinnest wall a 0.4 mm nozzle still lays
THICKNESS_MIN = 0.6
#: mm, the thickest wall this makes sense of
THICKNESS_MAX = 5.0
#: mm, the thickness of the shell around the lattice
SHELL = 1.6
#: mm, the thinnest shell that still prints as a wall
SHELL_MIN = 0.8
#: mm, the thickest shell this makes sense of
SHELL_MAX = 10.0
#: the thinnest wall the 26 erosion steps leave, as a share of their length: over every
#: direction a surface can face, the best of the 26 steps reaches at least this far into it
#: (0.8865, measured over 400 000 directions; a little under it to keep the margin)
STEP_COVER = 0.88
#: the grid of Manifold.level_set is this fine per cell of the sheet
EDGE_DIV = 12.0
#: the most grid points one lattice may need; above that the run takes far too long
MAX_POINTS = 3_000_000
#: cells across the sample `estimate` measures the lattice in
SAMPLE_CELLS = 2.0
#: the share of the core that sample must hold to say something about the whole
SAMPLE_SHARE = 0.05
#: the average of the gradient of the gyroid function over the sheet itself, over k: the
#: value of the function is no distance, and dividing it by this makes the band around the
#: sheet `thickness` wide on average (measured over one period, to four digits)
GRADIENT = 1.5332


class LatticeResult(NamedTuple):
    """What :func:`lattice_part` made, and whether the part was left as it was."""

    manifold: mf.Manifold
    too_thin: bool      # True: the part is thinner than twice the shell and has no core


def gyroid(cell: float, thickness: float) -> Callable[[float, float, float], float]:
    """The signed distance of the walls of a gyroid sheet: positive inside a wall.

    `cell` is the size of one period of the sheet in mm, `thickness` the thickness of its
    walls in mm. The sheet lies where the gyroid function is zero; the walls are the band of
    `thickness` around it. The function is no distance - its gradient is not one everywhere -
    so its value is divided by the average gradient of the sheet (:data:`GRADIENT`), which
    makes the band `thickness` wide on average: measured over the walls of a lattice, the
    sheet comes out within a few percent of `thickness` at the grid of :func:`lattice_part`.
    Where the sheet is steep a wall is a little thinner, where it is flat a little thicker;
    that is the gyroid, and it is what carries load in every direction.
    """
    k = 2.0 * math.pi / cell
    scale = k * GRADIENT
    half = thickness / 2.0

    def sdf(x: float, y: float, z: float) -> float:
        a, b, c = k * x, k * y, k * z
        value = (math.sin(a) * math.cos(b) + math.sin(b) * math.cos(c)
                 + math.sin(c) * math.cos(a))
        return half - abs(value) / scale

    return sdf


def _limits(cell: float, thickness: float, shell: float) -> None:
    """ValueError when one of the three is outside what a lattice is made of."""
    if not CELL_MIN <= cell <= CELL_MAX:
        raise ValueError(tr("The cell size must be between {lo} and {hi} mm.")
                         .format(lo=CELL_MIN, hi=CELL_MAX))
    if not THICKNESS_MIN <= thickness <= THICKNESS_MAX:
        raise ValueError(tr("The wall thickness must be between {lo} and {hi} mm.")
                         .format(lo=THICKNESS_MIN, hi=THICKNESS_MAX))
    if thickness >= cell / 3.0:
        raise ValueError(tr("The walls of the sheet must stay thinner than a third of the "
                            "cell size."))
    if not SHELL_MIN <= shell <= SHELL_MAX:
        raise ValueError(tr("The shell must be between {lo} and {hi} mm thick.")
                         .format(lo=SHELL_MIN, hi=SHELL_MAX))


def _edge(cell: float, thickness: float) -> float:
    """The edge length the grid of Manifold.level_set is sampled at: one twelfth of a cell,
    never coarser than the wall itself. A wall thinner than one grid step is missed by the
    grid where it happens to fall between two points, and the sheet comes out in pieces."""
    return min(cell / EDGE_DIV, thickness)


def _points(box: list[float], edge: float) -> float:
    """How many grid points Manifold.level_set samples over `box` at this edge length: two
    shifted cubic grids, so twice the cells of the box."""
    return (2.0 * ((box[3] - box[0]) / edge) * ((box[4] - box[1]) / edge)
            * ((box[5] - box[2]) / edge))


def _check_points(box: list[float], edge: float) -> None:
    """ValueError when the lattice over `box` needs more grid points than :data:`MAX_POINTS`."""
    if _points(box, edge) > MAX_POINTS:
        raise ValueError(tr("This part needs more than {n} million grid points for a lattice "
                            "here. Take a bigger cell, or thicker walls.")
                         .format(n=MAX_POINTS / 1_000_000))


def _core(solid: mf.Manifold, shell: float) -> mf.Manifold:
    """The part eroded by at least `shell` in every direction, as the intersection of the part
    with its copies moved along the 26 directions of a 3 x 3 x 3 grid by `shell / STEP_COVER`:
    empty when the part is thinner than twice the shell somewhere it matters, so a plate of
    2 mm has no core at all with a shell of 1.6."""
    step = shell / STEP_COVER
    copies = [solid]
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            for k in (-1, 0, 1):
                if i or j or k:
                    n = math.sqrt(i * i + j * j + k * k)
                    copies.append(solid.translate((step * i / n, step * j / n, step * k / n)))
    return mf.Manifold.batch_boolean(copies, mf.OpType.Intersect)


def _box(centre: list[float], side: list[float]) -> mf.Manifold:
    """A box of `side` around `centre`."""
    return mf.Manifold.cube(tuple(side)).translate(
        tuple(c - s / 2.0 for c, s in zip(centre, side)))


def _bounds(box: list[float], pad: float) -> list[float]:
    """The six numbers of the bounding box of `box`, grown by `pad` on every side."""
    return [box[0] - pad, box[1] - pad, box[2] - pad,
            box[3] + pad, box[4] + pad, box[5] + pad]


def _lattice(core: mf.Manifold, cell: float, thickness: float, box: list[float]) -> mf.Manifold:
    """The gyroid sheet inside the box of `box`: the level set of the sheet over that box,
    cut to the core, so its sheets end in the wall of the shell instead of in the air. The
    grid reaches one edge beyond the box, so the sheets are cut by the cut to the core and do
    not end on the face of the grid itself."""
    edge = _edge(cell, thickness)
    grid = mf.Manifold.level_set(gyroid(cell, thickness), _bounds(box, edge), edge)
    return grid ^ core


def _sample(core: mf.Manifold, cell: float) -> mf.Manifold:
    """A piece of the core to measure the lattice in: a few cells in the middle of the core,
    grown until it holds enough of the core to say something about all of it. The middle of a
    ring is its hole and a sliver of a wall is noise, so the box grows - to the whole core at
    the latest, which is then the run itself."""
    lo = core.bounding_box()
    centre = [(lo[i] + lo[i + 3]) / 2.0 for i in range(3)]
    whole = [lo[i + 3] - lo[i] for i in range(3)]
    side = [min(w, SAMPLE_CELLS * cell) for w in whole]
    enough = core.volume() * SAMPLE_SHARE
    sample = core ^ _box(centre, side)
    while sample.volume() < enough and side != whole:
        side = [min(w, s * 2.0) for w, s in zip(whole, side)]
        sample = core ^ _box(centre, side)
    return sample


def lattice_part(solid: mf.Manifold, cell: float = CELL, thickness: float = THICKNESS,
                 shell: float = SHELL, open_bottom: bool = False) -> LatticeResult:
    """A part as shell plus lattice: the outside of `solid` down to `shell`, and a gyroid
    sheet of `cell` and `thickness` in what is left inside.

    `solid` is a closed manifold. The result is one closed manifold with the same bounding
    box; a part that is thinner than twice the shell has no core and comes back as it was,
    with `too_thin` set, so the window can say so instead of changing nothing quietly.

    `open_bottom` takes the bottom face of the shell away, where the part stands on the
    smallest z of the core: a lamp or a show piece then shows its lattice from below and the
    first layer is the ring of the wall. A part too big for the grid raises a ValueError that
    advises a bigger cell.
    """
    _limits(cell, thickness, shell)
    core = _core(solid, shell)
    if core.is_empty():
        return LatticeResult(solid, True)
    lo = core.bounding_box()
    edge = _edge(cell, thickness)
    _check_points(lo, edge)
    out = (solid - core) + _lattice(core, cell, thickness, list(lo))
    if open_bottom:
        # the bottom face of the shell goes: the opening reaches the core, so the lattice
        # shows from below and the first layer is the ring of the wall
        bottom = solid.bounding_box()
        cut = mf.Manifold.cube((bottom[3] - bottom[0] + 2 * edge,
                                bottom[4] - bottom[1] + 2 * edge,
                                lo[2] - bottom[2] + edge))
        out = out - cut.translate((bottom[0] - edge, bottom[1] - edge, bottom[2] - edge))
    return LatticeResult(out, False)


def estimate(solid: mf.Manifold, cell: float = CELL, thickness: float = THICKNESS,
             shell: float = SHELL) -> dict:
    """What :func:`lattice_part` will make of `solid`, as {"volume", "ratio"}: the volume of
    the result in mm3 and its share of the volume of the part, for the window to show before
    the run. The shell is measured for real; the lattice is measured in a piece of a few cells
    of the core at the grid the run uses - the sheet is the same everywhere - which is far
    cheaper than the whole part.

    A part with no core comes back with a ratio of 1.0; a part too big for the grid raises
    the ValueError of the run itself, so the window can show it before it starts.
    """
    _limits(cell, thickness, shell)
    volume = solid.volume()
    core = _core(solid, shell)
    if core.is_empty():
        return {"volume": volume, "ratio": 1.0}
    _check_points(core.bounding_box(), _edge(cell, thickness))
    sample = _sample(core, cell)
    if sample.volume() <= 0.0:
        return {"volume": volume, "ratio": 1.0}
    fill = _lattice(sample, cell, thickness, list(sample.bounding_box())).volume()
    filled = volume - core.volume() + fill / sample.volume() * core.volume()
    return {"volume": filled, "ratio": filled / volume if volume > 0.0 else 0.0}