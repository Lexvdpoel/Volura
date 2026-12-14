"""3D toolpaths from the model: the height map, the drop cutter, roughing, finishing, the
waterline, the rest and the pencil.

`volura/toolpath3d.py` is the core without Qt. A height map of the model is the highest
point in every cell of a grid; `tool_surface` slides the shape of the tool over it and
says how high the tip has to stay, `envelope` what the tool leaves behind; `roughing` takes
the stock away level by level, `finishing` runs lines over the surface, `rest_roughing` takes
the rest a wider cutter left, `pencil` runs a smaller ball along the corners the finish left
and `waterline` follows the walls at one height. `to_gcode` writes it with Z = 0 on
the top of the stock, and `indexed` turns the model about the X axis for a 4th axis that
is turned by hand between the sides.

Run with:  python -m pytest tests/test_toolpath3d.py
"""
import math
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import manifold3d as mf  # noqa: E402
import numpy as np  # noqa: E402

from volura.geom import mesh_arrays  # noqa: E402
from volura.toolpath3d import (Stock, Surface, Tool, _contours, _floor_levels, envelope,  # noqa: E402
                               estimate, finishing, height_map, indexed, offset_roughing,
                               pencil, rest_roughing, rotate_about_x, roughing, stock_around,
                               to_gcode, tool_surface, waterline)

# a box of corners x + 2y + 4z, its faces counter-clockwise seen from outside
CORNERS = np.array([(x, y, z) for z in (0, 1) for y in (0, 1) for x in (0, 1)], dtype=float)
QUADS = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
TRIS = np.array([t for q in QUADS for t in ((q[0], q[1], q[2]), (q[0], q[2], q[3]))])


def box(sx=10.0, sy=10.0, sz=5.0):
    """A box from the origin to (sx, sy, sz), as the model would give it."""
    return CORNERS * np.array([sx, sy, sz], dtype=float), TRIS


def stack(*boxes):
    """Several boxes in one model, the way two solids of a part share one mesh."""
    vs, tris = [], []
    for i, (size, at) in enumerate(boxes):
        vs.append(CORNERS * np.array(size, dtype=float) + np.array(at, dtype=float))
        tris.append(TRIS + 8 * i)
    return np.concatenate(vs), np.concatenate(tris)


def hemisphere(r=10.0):
    """A hemisphere of radius `r` on the pad, centred on the origin."""
    dome = mf.Manifold.batch_boolean(
        [mf.Manifold.sphere(r, 200),
         mf.Manifold.cube((4 * r, 4 * r, 2 * r), True).translate((0.0, 0.0, r))],
        mf.OpType.Intersect)
    return mesh_arrays(dome)


def grid_of(vertices, margin=2.0, res=0.5):
    """The height map of the model over its own stock."""
    s = stock_around(vertices, margin)
    xs, ys, Z = height_map(vertices, box()[1], s.x0, s.y0, s.x1, s.y1, res)
    return xs, ys, Z, s


def distance_outside(xs, ys, lo=(0.0, 0.0), hi=(10.0, 10.0)):
    """How far every cell centre stands outside the footprint of the box (0 = inside)."""
    x, y = np.meshgrid(xs, ys)
    return np.maximum(np.maximum(lo[0] - x, x - hi[0]),
                      np.maximum(lo[1] - y, y - hi[1])).clip(0.0)


# ------------------------------------------------------------------ the stock

def test_the_stock_is_the_box_around_the_model():
    s = stock_around(box()[0], margin=2.0)
    assert (s.x0, s.y0, s.x1, s.y1) == (-2.0, -2.0, 12.0, 12.0)
    assert (s.z0, s.z1) == (0.0, 6.0)      # the top is what the mill zeroes on


# ------------------------------------------------------------------ the height map

def test_the_height_map_of_a_box_is_the_top_inside_and_the_bottom_outside():
    xs, ys, Z, s = grid_of(box()[0], res=0.5)
    assert (Z.max(), Z.min()) == (5.0, s.z0)
    out = distance_outside(xs, ys) > 0.25
    assert np.all(Z[~out] == 5.0) and np.all(Z[out] == s.z0)


def test_the_height_map_keeps_the_highest_of_two_stacks():
    """A small block on a tall one: the map shows the top of the small one, not the tall."""
    vs, tris = stack(((20.0, 20.0, 10.0), (0, 0, 0)), ((4.0, 4.0, 8.0), (8, 8, 10)))
    s = stock_around(vs, margin=2.0)
    xs, ys, Z = height_map(vs, tris, s.x0, s.y0, s.x1, s.y1, 0.5)
    assert Z.max() == 18.0
    assert Z[int(round((10.0 - s.y0) / 0.5)), int(round((10.0 - s.x0) / 0.5))] == 18.0
    assert Z[0, 0] == 0.0


# ------------------------------------------------------------------ the drop cutter

def test_a_ball_tool_over_a_flat_top_stands_on_the_top():
    xs, ys, Z, s = grid_of(box()[0], res=0.5)
    S = tool_surface(Z, 0.5, Tool("ball", 3.0))
    assert np.isclose(S[20, 20], 5.0)      # well inside the top: the tip touches it


def test_a_flat_tool_next_to_a_wall_stays_up_within_half_its_diameter():
    xs, ys, Z, s = grid_of(box()[0], margin=4.0, res=0.5)
    tool = Tool("flat", 2.0)
    S = tool_surface(Z, 0.5, tool)
    row = S[int(round((5.0 - s.y0) / 0.5))]        # the line across the middle of the wall

    def at(d):
        return row[int(round((10.0 + d - s.x0) / 0.5))]

    assert at(0.5) == 5.0 and at(1.0) == 5.0       # the wall is still under the cutter
    assert at(1.5) == s.z0                         # half a diameter further it falls


def test_a_ball_tool_rises_along_a_wall():
    """The ball hangs over the edge and touches the top of the wall with its side."""
    xs, ys, Z, s = grid_of(box()[0], margin=6.0, res=0.5)
    tool = Tool("ball", 4.0)
    S = tool_surface(Z, 0.5, tool)
    row = S[int(round((5.0 - s.y0) / 0.5))]

    def at(d):
        return row[int(round((10.0 + d - s.x0) / 0.5))]

    for d in (0.5, 1.0, 1.5):
        want = 5.0 - tool.radius + math.sqrt(tool.radius ** 2 - d * d)
        assert abs(at(d) - want) < 0.05
    assert at(2.5) == s.z0                         # beyond the radius: nothing to touch


# ------------------------------------------------------------------ roughing

def test_roughing_of_a_box_stays_out_of_the_model():
    vs, tris = box()
    s = stock_around(vs, margin=10.0)
    xs, ys, Z = height_map(vs, tris, s.x0, s.y0, s.x1, s.y1, 0.5)
    tool = Tool("flat", 4.0)
    leave = 0.3
    paths = roughing(Z, xs, ys, 0.5, s, tool, step_down=2.0, stock_to_leave=leave)
    assert paths
    surface = tool_surface(Z, 0.5, tool)
    stepover = 0.4 * tool.diameter
    for path in paths:
        for x, y, z in path:
            assert z >= s.z0 - 1e-9                    # never below the bottom
            assert s.x0 - 1e-9 <= x <= s.x1 + 1e-9     # and never outside the stock
            assert s.y0 - 1e-9 <= y <= s.y1 + 1e-9
            i = round((x - s.x0) / 0.5), round((y - s.y0) / 0.5)
            assert z >= surface[i[1], i[0]] - 1e-6 + leave
    lines = [p for p in paths if abs(p[0, 1] - p[-1, 1]) < 1e-9]
    assert len(lines) == len(paths)                    # every line runs in X
    ys_used = sorted({round(p[0, 1], 6) for p in paths})
    assert all(b - a >= stepover - 0.5 for a, b in zip(ys_used, ys_used[1:]))


def test_roughing_goes_down_to_the_bottom_of_the_model():
    vs, tris = box(20.0, 20.0, 6.0)
    s = stock_around(vs, margin=10.0)
    xs, ys, Z = height_map(vs, tris, s.x0, s.y0, s.x1, s.y1, 0.5)
    paths = roughing(Z, xs, ys, 0.5, s, Tool("flat", 4.0), step_down=2.0,
                     stock_to_leave=0.0)
    assert min(p[:, 2].min() for p in paths) == s.z0


def test_roughing_leaves_the_skin_it_was_asked_to():
    vs, tris = box(20.0, 20.0, 6.0)
    s = stock_around(vs, margin=10.0)
    xs, ys, Z = height_map(vs, tris, s.x0, s.y0, s.x1, s.y1, 0.5)
    surface = tool_surface(Z, 0.5, Tool("flat", 4.0))
    paths = roughing(Z, xs, ys, 0.5, s, Tool("flat", 4.0), step_down=2.0,
                     stock_to_leave=0.3)
    for p in paths:
        for x, y, z in p:
            i = round((x - s.x0) / 0.5), round((y - s.y0) / 0.5)
            assert surface[i[1], i[0]] <= z - 0.3 + 1e-6


def test_roughing_splits_a_line_where_the_tool_has_to_stop():
    """A block in the middle of the stock: a line that meets it comes out in two pieces."""
    vs, tris = stack(((30.0, 30.0, 1.0), (0, 0, 0)), ((4.0, 30.0, 9.0), (13, 0, 1)))
    s = stock_around(vs, margin=6.0)
    xs, ys, Z = height_map(vs, tris, s.x0, s.y0, s.x1, s.y1, 0.5)
    paths = roughing(Z, xs, ys, 0.5, s, Tool("flat", 3.0), step_down=3.0)
    level = [p for p in paths if abs(p[0, 2] - 5.0) < 1e-9]
    rows = {}
    for p in level:
        rows.setdefault(round(p[0, 1], 6), []).append(p)
    assert max(len(v) for v in rows.values()) >= 2     # the wall splits the line
    for y, pieces in rows.items():
        if not 0.0 <= y <= 30.0:
            continue                                   # a row that misses the wall
        for p in pieces:                               # no piece runs through it
            assert p[0, 0] < 13.0 or p[-1, 0] > 17.0


# ------------------------------------------------------------------ offset roughing

def test_offset_roughing_cuts_rings_around_the_box():
    """A box of 40 x 30 x 12 on the floor with a 6 mm end mill: every path stands at one
    level, and the ring of the last level - the one that hugs the part - stays within the
    radius of the cutter, the skin and a stepover of the box outline, never comes into the
    part, and goes all the way round it."""
    (xs, ys, Z), _s = box_on_the_floor()
    paths = offset_roughing(Z, xs, ys, 0.5, _s, Tool("flat", 6.0), step_down=4.0)
    assert paths
    for path in paths:
        assert np.all(path[:, 2] == path[0, 2])                 # one level per path
    low = min(float(p[0, 2]) for p in paths)
    ring = [p for p in paths if float(p[0, 2]) == low][-1]      # the ring that hugs the part
    assert ring[:, 0].max() - ring[:, 0].min() > 40.0           # all the way round the box
    assert ring[:, 1].max() - ring[:, 1].min() > 30.0
    reach = reach_from_the_outline(ring)
    assert reach.max() <= 0.5 + 3.0 + 0.3 + 0.5 + 1e-9          # a stepover of the outline
    assert reach.min() >= 3.0 + 0.3 - 0.05                      # and out of the part


def test_an_open_level_takes_its_rings_in_from_the_edge_of_the_stock():
    """A plate of 20 x 20 x 2 in a stock of 36 x 36: at the level of its top every cell is
    open, so the rings run inward from the edge of the stock instead of around the plate,
    and every one of them stays inside the stock."""
    vs, tris = box(20.0, 20.0, 2.0)
    s = stock_around(vs, 8.0)
    xs, ys, Z = height_map(vs, tris, s.x0, s.y0, s.x1, s.y1, 0.5)
    paths = offset_roughing(Z, xs, ys, 0.5, s, Tool("flat", 6.0), step_down=2.0)
    top = [p for p in paths if abs(float(p[0, 2]) - 2.3) < 1e-9]
    assert len(top) > 3
    for path in top:
        assert np.all(path[:, 0] >= s.x0) and np.all(path[:, 0] <= s.x1)
        assert np.all(path[:, 1] >= s.y0) and np.all(path[:, 1] <= s.y1)
    spans = sorted({round(float(p[:, 0].max() - p[:, 0].min()), 3) for p in top}, reverse=True)
    assert spans[0] > (s.x1 - s.x0) - 2.0                       # the outermost at the edge
    assert spans[-1] < 4.0                                      # and they run inward
    assert all(b < a for a, b in zip(spans, spans[1:]))


def _signed_area(path):
    x, y = path[:, 0], path[:, 1]
    return float(np.sum(x[:-1] * y[1:] - x[1:] * y[:-1]))


def test_offset_roughing_climbs_round_a_boss_and_in_from_the_edge():
    """A spindle turns clockwise, so the cutter climbs with the material on its right: the
    rings that hug the box run clockwise round it, and the rings of an open level, with the
    material between them and the edge, run counter-clockwise."""
    (xs, ys, Z), _s = box_on_the_floor()
    paths = offset_roughing(Z, xs, ys, 0.5, _s, Tool("flat", 6.0), step_down=4.0)
    low = min(float(p[0, 2]) for p in paths)
    closed = [p for p in paths if float(p[0, 2]) == low and np.allclose(p[0], p[-1])
              and p[:, 0].max() - p[:, 0].min() < 50.0]             # round the box only
    assert closed
    assert all(_signed_area(p) < 0 for p in closed)                  # clockwise
    vs, tris = box(20.0, 20.0, 2.0)
    s = stock_around(vs, 8.0)
    xs, ys, Z = height_map(vs, tris, s.x0, s.y0, s.x1, s.y1, 0.5)
    paths = offset_roughing(Z, xs, ys, 0.5, s, Tool("flat", 6.0), step_down=2.0)
    top = [p for p in paths if abs(float(p[0, 2]) - 2.3) < 1e-9 and np.allclose(p[0], p[-1])
           and abs(_signed_area(p)) > 1.0]
    assert top
    assert all(_signed_area(p) > 0 for p in top)                     # counter-clockwise


def test_offset_roughing_with_a_stepover_of_nothing_still_ends():
    """A stepover of nothing: the rings grow a cell at a time all the same, so the pass ends
    instead of going on for ever."""
    vs, tris = box(6.0, 6.0, 2.0)
    s = stock_around(vs, 2.0)
    xs, ys, Z = height_map(vs, tris, s.x0, s.y0, s.x1, s.y1, 0.5)
    paths = offset_roughing(Z, xs, ys, 0.5, s, Tool("flat", 3.0), step_down=2.0, stepover=0.0)
    assert paths
    for path in paths:
        assert np.all(path[:, 2] == path[0, 2])


def test_offset_roughing_of_a_level_where_nothing_may_be_cut_gives_nothing():
    """A level under the floor of the model: the tool surface stands above it everywhere, so
    the level is skipped and no path comes out; a map that is too small for a ring gives
    nothing either."""
    flat = np.zeros((9, 9))
    grid = np.arange(9, dtype=np.float64)
    under = Stock(x0=0.0, y0=0.0, z0=-5.0, x1=8.0, y1=8.0, z1=-1.0)
    assert offset_roughing(flat, grid, grid, 1.0, under, Tool("flat", 3.0)) == []
    assert offset_roughing(np.zeros((1, 1)), np.zeros(1), np.zeros(1), 0.5, Stock(),
                           Tool("flat", 3.0)) == []


# ------------------------------------------------------------------ finishing

def test_finishing_of_a_hemisphere_follows_the_offset_surface():
    """The tip of a ball nose on a sphere stands R + r from its centre, less the radius."""
    r, tool_r = 10.0, 1.5
    vs, tris = hemisphere(r)
    s = stock_around(vs, margin=4.0)
    xs, ys, Z = height_map(vs, tris, s.x0, s.y0, s.x1, s.y1, 0.2)
    tool = Tool("ball", 2.0 * tool_r)
    paths = finishing(Z, xs, ys, 0.2, tool)
    assert paths
    for path in paths:
        for x, y, z in path:
            d = math.hypot(x, y)
            if d > 0.6 * r:                            # near the rim the map runs out
                continue
            want = math.sqrt((r + tool_r) ** 2 - d * d) - tool_r
            assert abs(z - want) < 0.05


def test_finishing_lines_are_parallel_and_as_far_apart_as_asked():
    vs, tris = box(20.0, 20.0, 4.0)
    s = stock_around(vs, margin=2.0)
    xs, ys, Z = height_map(vs, tris, s.x0, s.y0, s.x1, s.y1, 0.5)
    paths = finishing(Z, xs, ys, 0.5, Tool("flat", 6.0), stepover=1.0)
    used = sorted({round(p[0, 1], 6) for p in paths})
    assert len(used) > 5
    assert all(abs(b - a - 1.0) < 0.5 for a, b in zip(used, used[1:]))
    assert all(abs(p[0, 1] - p[-1, 1]) < 1e-9 for p in paths)


def test_finishing_at_90_degrees_runs_in_y():
    vs, tris = box(20.0, 20.0, 4.0)
    s = stock_around(vs, margin=2.0)
    xs, ys, Z = height_map(vs, tris, s.x0, s.y0, s.x1, s.y1, 0.5)
    paths = finishing(Z, xs, ys, 0.5, Tool("flat", 6.0), angle=90, stepover=1.0)
    assert paths and all(abs(p[0, 0] - p[-1, 0]) < 1e-9 for p in paths)


def test_finishing_does_not_run_over_the_waste_board():
    vs, tris = box(20.0, 20.0, 4.0)
    s = stock_around(vs, margin=6.0)
    xs, ys, Z = height_map(vs, tris, s.x0, s.y0, s.x1, s.y1, 0.5)
    paths = finishing(Z, xs, ys, 0.5, Tool("ball", 3.0))
    for path in paths:
        assert np.all(path[:, 2] > s.z0 + 1e-9)          # nothing cut in thin air
        out = np.maximum(np.maximum(-path[:, 0], path[:, 0] - 20.0),
                         np.maximum(-path[:, 1], path[:, 1] - 20.0)).clip(0.0)
        assert np.all(out <= 1.5 + 0.5)                  # no further than the ball reaches


def worst_dip(paths, surf, res):
    """How far the tip of a path drops below the tool surface on its straight moves.

    A mill cuts the straight line from one point of a path to the next, so every segment
    is sampled at res/10 along the line in three dimensions and the deepest (floor - tip)
    over all of them is returned.
    """
    worst = -np.inf
    step = max(res / 10.0, 1e-9)
    for path in paths:
        pts = np.asarray(path, dtype=np.float64)
        for k in range(len(pts) - 1):
            a, b = pts[k], pts[k + 1]
            length = math.sqrt(float((b - a) @ (b - a)))
            n = max(int(math.ceil(length / step)), 1)
            t = np.arange(0, n + 1, dtype=np.float64) / n
            px = a[0] + t * (b[0] - a[0])
            py = a[1] + t * (b[1] - a[1])
            pz = a[2] + t * (b[2] - a[2])
            worst = max(worst, float(np.max(surf.tip_floor(px, py) - pz)))
    return worst


def test_every_segment_of_a_finishing_pass_stays_above_the_tool_surface():
    """The lift in `finishing` keeps the straight moves of a pass above the surface:
    sampled at res/10 the tip never drops more than 0.01 mm below the tool surface,
    over the convex edge of a box and over the steep rim of a sphere."""
    cases = [(box(20.0, 20.0, 4.0), 0.5), (hemisphere(10.0), 0.2)]
    for (vs, tris), res in cases:
        tool = Tool("ball", 3.0)
        s = stock_around(vs, margin=4.0)
        xs, ys, Z = height_map(vs, tris, s.x0, s.y0, s.x1, s.y1, res)
        paths = finishing(Z, xs, ys, res, tool)
        assert paths
        surf = Surface(Z, res, float(xs[0]), float(ys[0]), tool)
        assert worst_dip(paths, surf, res) <= 0.01


# ------------------------------------------------------------------ the contours

def test_the_contour_of_a_level_of_a_cone_is_the_circle_the_cone_has_there():
    """Marching squares over a cone-shaped grid: one closed loop at a level, and every point
    of it within a cell of the circle the cone has at that height."""
    xs = np.arange(-12.0, 12.0 + 1e-9, 0.5)
    ys = np.arange(-12.0, 12.0 + 1e-9, 0.5)
    x, y = np.meshgrid(xs, ys)
    grid = np.clip(10.0 - np.hypot(x, y), 0.0, 10.0)
    for level, want in ((5.0, 5.0), (2.5, 7.5), (9.0, 1.0)):
        loops = _contours(grid, xs, ys, level)
        assert len(loops) == 1
        loop = np.asarray(loops[0])
        assert np.allclose(loop[0], loop[-1])                    # the loop is closed
        assert np.all(np.abs(np.hypot(loop[:, 0], loop[:, 1]) - want) <= 0.5)


def test_a_saddle_cell_is_resolved_by_its_middle():
    """A grid that alternates high and low cell by cell: every cell of it is a saddle, and
    the middle of the cell - the level itself here - decides whether the contour runs round
    the corners that stand above the level or round the ones below it."""
    xs = np.arange(5.0)
    j, i = np.meshgrid(np.arange(5), np.arange(5), indexing="ij")
    grid = np.where((i + j) % 2 == 0, 0.0, 10.0)

    def middle(loop):
        return tuple(np.round(np.mean(np.asarray(loop)[:-1], axis=0), 3))

    low = _contours(grid, xs, xs, 5.0)                # the middles stand at the level
    high = _contours(grid, xs, xs, 5.0 + 1e-4)        # and the level just above them
    assert len(low) > 3 and len(high) > 3
    assert any(np.allclose(middle(loop), (2.0, 2.0)) for loop in low)     # round a low corner
    assert not any(np.allclose(middle(loop), (2.0, 2.0)) for loop in high)
    assert sorted(middle(loop) for loop in low) != sorted(middle(loop) for loop in high)


def test_a_grid_without_a_cell_has_no_contour():
    """A height map of one cell or of one line has nothing to cross: no contour at all."""
    xs, ys = np.arange(3) * 0.5, np.arange(3) * 0.5
    assert _contours(np.full((1, 3), 4.0), xs[:3], ys[:3], 2.0) == []
    assert _contours(np.full((3, 1), 4.0), xs[:3], ys[:3], 2.0) == []
    assert _contours(np.zeros((2, 2)), xs[:2], ys[:2], 2.0) == []


# ------------------------------------------------------------------ waterline

def test_a_waterline_pass_follows_the_wall_at_one_height():
    """The walls of a box: every pass of a waterline stands at the height of its level and
    around the box, and no straight move of it passes below the tool surface."""
    vs, tris = box(20.0, 20.0, 8.0)
    s = stock_around(vs, margin=4.0)
    xs, ys, Z = height_map(vs, tris, s.x0, s.y0, s.x1, s.y1, 0.5)
    tool = Tool("ball", 3.0)
    paths = waterline(Z, xs, ys, 0.5, tool, step_down=0.5)
    assert len(paths) > 20
    surf = Surface(Z, 0.5, float(xs[0]), float(ys[0]), tool)
    assert worst_dip(paths, surf, 0.5) <= 0.01
    levels = {round(float(p[0, 2]), 6) for p in paths}
    assert len(levels) > 5                                  # more than one height
    for path in paths:
        level = float(path[0, 2])
        assert np.all(path[:, 2] >= level - 1e-9)            # never below its own level
        out = np.maximum(np.maximum(-path[:, 0], path[:, 0] - 20.0),
                         np.maximum(-path[:, 1], path[:, 1] - 20.0)).clip(0.0)
        assert np.all(out <= 1.5 + 0.5)                      # no further than the ball reaches


def test_a_waterline_of_a_shallow_cone_has_nothing_to_follow():
    """A cone of 20 degrees: its whole surface is shallower than the minimum slope, so a
    waterline gives no pass at all; at a minimum slope of 0 the same cone gives them."""
    vs, tris = mesh_arrays(mf.Manifold.cylinder(4.0, 11.0, 0.0, 72))
    s = stock_around(vs, margin=4.0)
    xs, ys, Z = height_map(vs, tris, s.x0, s.y0, s.x1, s.y1, 0.5)
    assert waterline(Z, xs, ys, 0.5, Tool("ball", 3.0), step_down=1.0) == []
    assert waterline(Z, xs, ys, 0.5, Tool("ball", 3.0), step_down=1.0, min_slope_deg=0)


def test_a_waterline_of_a_flat_model_and_of_no_model_gives_nothing():
    """A grid that is flat everywhere has no wall to follow, and a grid of one cell has no
    contour to trace: both give no pass and no error."""
    xs, ys = np.arange(9) * 0.5, np.arange(9) * 0.5
    assert waterline(np.full((9, 9), 4.0), xs, ys, 0.5, Tool("flat", 3.0)) == []
    assert waterline(np.zeros((1, 1)), np.zeros(1), np.zeros(1), 0.5, Tool("flat", 3.0)) == []


def test_a_waterline_job_of_a_box_with_a_slot_leaves_the_part_alone():
    """Roughing, rest roughing and a waterline over a box of 40 x 30 x 12 with a slot of
    4 x 20 x 8 in it: the simulation of the whole job cuts not one cell of the part, and no
    straight move of a waterline pass dips below the tool surface. The contour of the tool
    surface runs just outside the box, and the ball of a pass there reaches the corners of
    the part between two cells of the grid - which is what `Surface` has to ask about."""
    from volura import cam_job, cam_sim, ops
    from volura.model import Document

    part = (mf.Manifold.cube((40.0, 30.0, 12.0))
            - mf.Manifold.cube((4.0, 20.0, 8.0)).translate((18.0, 5.0, 5.0)))
    doc = Document()
    ops.group_from_manifold(doc, part, "#88aacc", "Slot box")
    job = cam_job.CamJob()
    job.set_stock(cam_job.CamStock(kind="box_around", margin=8.0))
    wide = job.add_tool("6 mm", "flat", diameter=6.0)
    small = job.add_tool("3 mm", "flat", diameter=3.0)
    ball = job.add_tool("3 mm ball", "ball", diameter=3.0)
    job.add_operation(cam_job.ROUGH_3D, wide.id)
    job.add_operation(cam_job.REST_3D, small.id)
    walls = job.add_operation(cam_job.WATERLINE_3D, ball.id)
    cam_job.compute(job, ops.parts(doc))

    v, t = mesh_arrays(part)
    stock = cam_job.stock_of(job, v)
    xs, ys, Z = height_map(v, t, stock.x0, stock.y0, stock.x1, stock.y1, 0.5)
    sim = cam_sim.simulate(job, 0.5)
    count, depth = cam_sim.gouges(sim, (xs, ys, Z))
    assert count == 0, f"{count} cells of the part are cut, the deepest {depth:.2f} mm"

    paths = [p for p in walls.result["paths"]]
    assert paths
    surf = Surface(Z, 0.5, float(xs[0]), float(ys[0]), Tool("ball", 3.0))
    assert worst_dip(paths, surf, 0.5) <= 0.01


# ------------------------------------------------------------------ rest roughing

def slot_plate():
    """A plate of 30 x 20 x 6 with a slot of 4 mm right through it, as the model would give
    it: the only material a wide cutter leaves behind is that slot."""
    plate = mf.Manifold.batch_boolean(
        [mf.Manifold.cube((30.0, 20.0, 6.0)),
         mf.Manifold.cube((4.0, 24.0, 8.0)).translate((13.0, -2.0, -1.0))], mf.OpType.Subtract)
    return mesh_arrays(plate)


def test_rest_roughing_mills_the_slot_a_wide_cutter_could_not_reach():
    """A plate with a 4 mm slot: a 6 mm cutter cannot get into it, so a 3 mm cutter milling
    the rest stays in the slot, level by level as `roughing` would take them."""
    vs, tris = slot_plate()
    s = stock_around(vs, margin=0.0)
    xs, ys, Z = height_map(vs, tris, s.x0, s.y0, s.x1, s.y1, 0.25)
    paths = rest_roughing(Z, xs, ys, 0.25, s, Tool("flat", 3.0), Tool("flat", 6.0),
                          step_down=2.0, stepover=0.4)
    assert paths
    for path in paths:
        assert np.all(np.abs(path[:, 0] - 15.0) <= 2.0 + 1e-9)     # in the slot
        assert np.all(path[:, 2] >= s.z0)
    levels = {round(float(p[0, 2]), 6) for p in paths}
    assert levels == {0.3, 1.0, 3.0, 5.0}            # the levels of a 2 mm step down and
                                                   # the floor of the slot at 0.0 + 0.3


def test_rest_roughing_of_a_slot_along_x_stays_in_the_slot():
    """The same slot turned to run along X, away from the first row of the map: the lines go
    along X and every one of them stays in the slot (a region that does not start at row 0
    once read the wrong rows of its mask)."""
    plate = mf.Manifold.batch_boolean(
        [mf.Manifold.cube((20.0, 30.0, 6.0)),
         mf.Manifold.cube((24.0, 4.0, 8.0)).translate((-2.0, 13.0, -1.0))], mf.OpType.Subtract)
    vs, tris = mesh_arrays(plate)
    s = stock_around(vs, margin=0.0)
    xs, ys, Z = height_map(vs, tris, s.x0, s.y0, s.x1, s.y1, 0.25)
    paths = rest_roughing(Z, xs, ys, 0.25, s, Tool("flat", 3.0), Tool("flat", 6.0),
                          step_down=2.0, stepover=0.4)
    assert paths
    for path in paths:
        assert np.all(np.abs(path[:, 1] - 15.0) <= 2.0 + 1e-9)     # in the slot


def test_rest_roughing_of_a_cutter_that_is_not_larger_gives_nothing():
    """The rest of a cutter that is not larger than the one before it: there is no rest at
    all, so no pass comes out and no error either."""
    vs, tris = slot_plate()
    s = stock_around(vs, margin=0.0)
    xs, ys, Z = height_map(vs, tris, s.x0, s.y0, s.x1, s.y1, 0.25)
    assert rest_roughing(Z, xs, ys, 0.25, s, Tool("flat", 3.0), None, 2.0, 0.4) == []
    assert rest_roughing(Z, xs, ys, 0.25, s, Tool("flat", 6.0), Tool("flat", 6.0), 2.0, 0.4) \
        == []
    assert rest_roughing(Z, xs, ys, 0.25, s, Tool("flat", 8.0), Tool("flat", 6.0), 2.0, 0.4) \
        == []


# ------------------------------------------------------------------ the envelope and the pencil

def box_on_the_floor(size=(40.0, 30.0, 12.0), margin=8.0, res=0.5):
    """A box of `size` standing on the floor, the way a job sees it: the height map over the
    stock around it, with the floor of the model at 0 all around the box."""
    vs, tris = mesh_arrays(mf.Manifold.cube(size))
    s = stock_around(vs, margin)
    return height_map(vs, tris, s.x0, s.y0, s.x1, s.y1, res), s


def reach_from_the_outline(path, hi=(40.0, 30.0)):
    """How far the points of a path stand from the outline of the box in XY: the distance to
    the four walls of it, outside the box and inside it alike."""
    x, y = path[:, 0], path[:, 1]
    inside = (x >= 0.0) & (x <= hi[0]) & (y >= 0.0) & (y <= hi[1])
    out = np.hypot(np.maximum(np.maximum(-x, x - hi[0]), 0.0),
                   np.maximum(np.maximum(-y, y - hi[1]), 0.0))
    near = np.maximum(np.minimum(np.minimum(x, hi[0] - x), np.minimum(y, hi[1] - y)), 0.0)
    return np.where(inside, near, out)


def test_the_envelope_of_a_cutter_is_the_model_on_a_floor_and_on_a_slope():
    """The surface a cutter leaves is not the surface of its tip: on a flat map and on a plane
    ramp the envelope of a 6 mm ball nose is the model itself, because the ball touches it
    there, and only in the inside corner of a step does it stand above the model."""
    xs = np.arange(41) * 0.5
    inner = (slice(6, -6), slice(6, -6))
    ball = Tool("ball", 6.0)
    flat = np.zeros((41, 41))
    assert np.allclose(envelope(flat, 0.5, ball)[inner], flat[inner], atol=0.02)
    ramp = 0.5 * xs[None, :] * np.ones((41, 41))
    assert np.allclose(envelope(ramp, 0.5, ball)[inner], ramp[inner], atol=0.02)
    step = np.zeros((41, 41))
    step[:, 20:] = 5.0                                    # a step up, its foot at y = 10
    env = envelope(step, 0.5, ball)
    assert float((env - step).max()) > 2.0                # the ball cannot come down in there
    assert np.all(env[:, :6] == 0.0)                      # and on the floor it leaves nothing


def test_a_pencil_pass_runs_along_the_corners_a_ball_nose_leaves():
    """A box of 40 x 30 x 12 on the floor: a 2 mm ball nose after a 6 mm one runs along the
    foot of every wall, within the radius of the wide cutter of its outline, on the floor and
    nowhere else - not on the flat top of the box and not out on the open floor."""
    (xs, ys, Z), _s = box_on_the_floor()
    small = Tool("ball", 2.0)
    paths = pencil(Z, xs, ys, 0.5, small, Tool("ball", 6.0))
    assert paths
    surf = Surface(Z, 0.5, float(xs[0]), float(ys[0]), small)
    for path in paths:
        assert float(reach_from_the_outline(path).max()) <= 3.0 + 0.5
        i = np.clip(np.round((path[:, 0] - xs[0]) / 0.5).astype(int), 0, Z.shape[1] - 1)
        j = np.clip(np.round((path[:, 1] - ys[0]) / 0.5).astype(int), 0, Z.shape[0] - 1)
        assert np.all(Z[j, i] == 0.0)                     # every point stands on the floor
        assert worst_dip([path], surf, 0.5) <= 0.01       # and no move dips into the part


def test_a_pencil_pass_needs_a_wider_cutter_before_it():
    """A pencil pass with no cutter before it, with one that is no wider and with one that is
    no end mill or ball nose computes nothing; a floor without a corner has nothing to clean."""
    (xs, ys, Z), _s = box_on_the_floor()
    small = Tool("ball", 2.0)
    assert pencil(Z, xs, ys, 0.5, small, None) == []
    assert pencil(Z, xs, ys, 0.5, small, small) == []
    assert pencil(Z, xs, ys, 0.5, Tool("ball", 6.0), Tool("ball", 6.0)) == []
    assert pencil(Z, xs, ys, 0.5, small, Tool("vbit", 8.0)) == []
    assert pencil(np.zeros((1, 1)), np.zeros(1), np.zeros(1), 0.5, small,
                  Tool("ball", 6.0)) == []
    flat = np.zeros((21, 21))
    grid = np.arange(21) * 0.5
    assert pencil(flat, grid, grid, 0.5, small, Tool("ball", 6.0)) == []


# ------------------------------------------------------------------ the G-code

def gcode_of_box(tool=Tool("ball", 3.0), **kw):
    vs, tris = box(20.0, 20.0, 4.0)
    s = stock_around(vs, margin=4.0)
    xs, ys, Z = height_map(vs, tris, s.x0, s.y0, s.x1, s.y1, 0.5)
    paths = finishing(Z, xs, ys, 0.5, tool, **kw)
    return to_gcode(paths, tool, 800.0, 300.0, 10000, 5.0, s), paths, s


def test_the_gcode_looks_like_the_mill_expects_it():
    text, paths, s = gcode_of_box()
    head = text.splitlines()[:6]
    assert "G21" in head and "G90" in head
    assert any(line.startswith("M3 S10000") for line in text.splitlines())
    assert "G4 P2" in text
    tail = text.rstrip().splitlines()[-3:]
    assert tail[1] == "M5" and tail[2] == "G0 X0 Y0"
    assert "G1 " in text


def test_the_gcode_zeroes_on_the_top_of_the_stock():
    text, paths, s = gcode_of_box()
    cuts = [float(line.split("Z")[1].split()[0]) for line in text.splitlines()
            if line.startswith("G1 ") and "Z" in line]
    assert cuts and max(cuts) <= 0.0 and min(cuts) >= -(s.z1 - s.z0) - 1e-9
    assert any(line == "G0 Z5.000" for line in text.splitlines())


def test_the_gcode_drops_the_points_on_a_straight_line():
    vs, tris = box(20.0, 20.0, 4.0)
    s = stock_around(vs, margin=2.0)
    xs, ys, Z = height_map(vs, tris, s.x0, s.y0, s.x1, s.y1, 0.2)
    flat = finishing(Z, xs, ys, 0.2, Tool("flat", 6.0), stepover=2.0)
    text = to_gcode(flat, Tool("flat", 6.0), 800.0, 300.0, 10000, 5.0, s)
    moves = [line for line in text.splitlines() if line.startswith("G1 X")]
    assert len(moves) < sum(len(p) for p in flat) / 10


# ------------------------------------------------------------------ what it costs

def test_the_estimate_counts_the_cut_and_the_travel():
    straight = [np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])]
    info = estimate(straight, 1000.0, 300.0, 3000.0)
    assert abs(info["cut_mm"] - 10.0) < 1e-9
    assert abs(info["seconds"] - 0.6) < 1e-9
    back = estimate([straight[0], straight[0]], 1000.0, 300.0, 3000.0)
    assert abs(back["travel_mm"] - 10.0) < 1e-9


def test_a_plunge_goes_at_the_plunge_feed():
    down = [np.array([[0.0, 0.0, 5.0], [0.0, 0.0, 0.0]])]
    info = estimate(down, 1000.0, 300.0, 3000.0)
    assert abs(info["seconds"] - 5.0 / 300.0 * 60.0) < 1e-9


# ------------------------------------------------------------------ the 4th axis

def test_rotating_about_x_turns_the_model_upside_down():
    vs, _ = box(10.0, 4.0, 6.0)
    turned = rotate_about_x(vs, 180.0)
    assert np.allclose(turned[:, 0], vs[:, 0])          # the A axis runs along X
    assert np.allclose(turned.min(axis=0), (0.0, 0.0, 0.0))
    assert np.allclose(turned.max(axis=0), (10.0, 4.0, 6.0))
    assert np.allclose(turned[0], (0.0, 4.0, 6.0))      # the near bottom is the far top


def test_a_quarter_turn_moves_y_into_z():
    vs, _ = box(10.0, 4.0, 6.0)
    turned = rotate_about_x(vs, 90.0)
    assert np.allclose(turned[:, 1].min(), -1.0) and np.allclose(turned[:, 1].max(), 5.0)
    assert np.allclose(turned[:, 2].min(), 1.0) and np.allclose(turned[:, 2].max(), 5.0)


def test_indexed_milling_writes_the_angle_of_every_side():
    vs, tris = box(20.0, 20.0, 4.0)
    paths, angles, s, kinds = indexed(vs, tris, (0.0, 180.0), rough_tool=Tool("flat", 4.0),
                                      finish_tool=Tool("ball", 3.0), res=0.5, margin=4.0)
    assert paths and len(angles) == len(paths) == len(kinds)
    assert set(angles) == {0.0, 180.0}
    assert set(kinds) == {"rough", "finish"}
    text = to_gcode(paths, Tool("ball", 3.0), 800.0, 300.0, 10000, 5.0, s, angles=angles)
    assert "G0 A180.000" in text
    assert "G0 A0" not in text                          # the first side needs no word


def test_indexed_stock_holds_every_side():
    vs, tris = box(20.0, 6.0, 12.0)
    _paths, _angles, s, _kinds = indexed(vs, tris, (0.0, 180.0),
                                         finish_tool=Tool("ball", 3.0), res=1.0, margin=2.0)
    assert s.z1 >= 12.0 + 1.0 - 1e-9 and s.z0 <= 1e-9
    assert s.x0 <= -2.0 + 1e-9 and s.x1 >= 22.0 - 1e-9


def test_the_3d_mill_job_keeps_its_moves_above_the_model():
    """The G-code of indexed() - the 3D Mill Job - goes through to_gcode with the surface of
    every path, so dropping collinear points never opens a chord that dips into the part."""
    import manifold3d as mf
    from volura.geom import mesh_arrays
    v, t = mesh_arrays(mf.Manifold.cube((20.0, 16.0, 8.0)))
    surfaces = []
    paths, angles, stock, kinds = indexed(v, t, (0.0,), finish_tool=Tool("ball", 3.0), res=0.5,
                                          surfaces=surfaces)
    assert len(surfaces) == len(paths)
    text = to_gcode(paths, Tool("ball", 3.0), 800, 300, 10000, 5.0, stock, surface=surfaces)
    runs, pts = [], None
    for line in text.splitlines():
        if line.startswith("G0 Z") and pts:
            runs.append(pts)
            pts = None
        elif line.startswith("G1 X"):
            w = dict((p[0], float(p[1:])) for p in line.split()[1:4])
            pts = (pts or []) + [(w["X"], w["Y"], w["Z"] + stock.z1)]
    assert len(runs) == len(paths)
    worst = 0.0
    s = np.linspace(0.0, 1.0, 21)[1:-1, None, None]
    for surf, run in zip(surfaces, runs):
        if len(run) < 2:
            continue
        run = np.asarray(run)
        q = (run[:-1] + s * (run[1:] - run[:-1])).reshape(-1, 3)
        # the program rounds X and Y to 0.001 mm: where the ball touches a wall the tool
        # surface is vertical, so allow the cutter that rounding sideways
        floor = np.min([surf.tip_floor(q[:, 0] + dx, q[:, 1] + dy)
                        for dx in (-5e-4, 0.0, 5e-4) for dy in (-5e-4, 0.0, 5e-4)], axis=0)
        worst = max(worst, float(np.max(floor - q[:, 2])))
    assert worst <= 0.011, f"a straight move of the 3D Mill Job dips {worst:.3f} mm into the part"


# ------------------------------------------------------------------ the levels of the floors

def test_a_floor_between_two_levels_gets_a_level_of_its_own():
    """A shelf at 5 mm and a floor at 0: each plus the skin is a level of its own, whatever the
    step down is, and a ramp gives none at all."""
    surface = np.zeros((20, 20))
    surface[:, 10:] = 5.0                                # a shelf at 5 mm, the floor at 0
    assert _floor_levels(surface, 0.3, 0.0, 12.0) == [5.3, 0.3]
    ramp = np.tile(np.arange(20) * 0.5, (20, 1))         # rises 0.5 mm per cell in X
    assert _floor_levels(ramp, 0.3, -1.0, 20.0) == []     # a ramp has no floor
    assert _floor_levels(surface, 0.3, 1.0, 5.0) == []   # outside the stock: no level


def test_rest_roughing_reaches_down_to_the_floor_of_the_slot():
    """A box of 40 x 30 x 12 with a slot of 4 x 20 down to 5 mm: the rest is cut at the floor
    of the slot plus the skin as well, so the simulation leaves no more than that skin on the
    floor and cuts nothing of the part."""
    from volura import cam_job, cam_sim, ops
    from volura.model import Document

    part = (mf.Manifold.cube((40.0, 30.0, 12.0))
            - mf.Manifold.cube((4.0, 20.0, 8.0)).translate((18.0, 5.0, 5.0)))
    doc = Document()
    ops.group_from_manifold(doc, part, "#88aacc", "Slot box")
    job = cam_job.CamJob()
    job.set_stock(cam_job.CamStock(kind="box_around", margin=8.0))
    wide = job.add_tool("6 mm", "flat", diameter=6.0)
    small = job.add_tool("3 mm", "flat", diameter=3.0)
    job.add_operation(cam_job.ROUGH_3D, wide.id)
    rest = job.add_operation(cam_job.REST_3D, small.id)
    assert cam_job.compute(job, ops.parts(doc)) == []

    in_slot = [p for p in rest.result["paths"]
               if abs(float(p[0, 2]) - 5.3) < 0.01 and 18.0 <= float(p[0, 0]) <= 22.0]
    assert in_slot, "the rest takes the floor of the slot plus the skin"

    sim = cam_sim.simulate(job, 0.5)
    xs, ys = sim["xs"], sim["ys"]
    cols = (xs >= 19.0) & (xs <= 21.0)            # the reach of the 3 mm cutter at x = 20
    rows = (ys >= 6.0) & (ys <= 24.0)
    assert float(sim["z"][np.ix_(rows, cols)].mean()) <= 5.3 + 0.1
    v, t = mesh_arrays(part)
    stock = cam_job.stock_of(job, v)
    hx, hy, Z = height_map(v, t, stock.x0, stock.y0, stock.x1, stock.y1, 0.5)
    assert cam_sim.gouges(sim, (hx, hy, Z))[0] == 0


# ------------------------------------------------------------------ adaptive clearing

def l_part():
    """An L of two boxes, 40 x 10 and 10 x 30, 10 high, on the floor: the material round it
    has an inside corner, where a ring around the part bites deeper than along a wall."""
    from volura import toolpath3d as tp

    part = mf.Manifold.cube((40.0, 10.0, 10.0)) + mf.Manifold.cube((10.0, 30.0, 10.0))
    vs, tris = mesh_arrays(part)
    s = stock_around(vs, 8.0)
    xs, ys, Z = height_map(vs, tris, s.x0, s.y0, s.x1, s.y1, 0.5)
    return tp, xs, ys, Z, s


def worst_engagement(tp, paths, xs, ys, s, tool, res=0.5):
    """The paths replayed in order on a grid, a level at a time: the largest share of the
    rim of the cutter that stood in uncut stock anywhere along them. Left out are the first
    path of a level - the entry, which starts in full material whatever the strategy - and
    the points within the cutter's radius of the edge of the stock, where the outermost
    ring runs with half the cutter over the air."""
    material = tp._stock_cells(xs, ys, s)
    rim = tp._rim(res, tool.radius)
    footprint = tp._disc(res, tool.radius)
    worst, cut, level, first = 0.0, None, None, True
    for p in paths:
        z = round(float(np.median(p[:, 2])), 3)
        if z != level:
            cut, level, first = ~material, z, True
        i, j = tp._cells_under(p[:, :2], xs, ys, res)
        at = np.column_stack([xs[0] + i * res, ys[0] + j * res])
        e = tp._engagement(at, cut, material, xs, ys, res, rim)
        inner = ((at[:, 0] > s.x0 + tool.radius) & (at[:, 0] < s.x1 - tool.radius)
                 & (at[:, 1] > s.y0 + tool.radius) & (at[:, 1] < s.y1 - tool.radius))
        if not first and inner.any():
            worst = max(worst, float(e[inner].max()))
        first = False
        cut = tp._clear(cut, p[:, :2], xs, ys, res, footprint)
    return worst


def test_adaptive_clearing_never_bites_deeper_than_its_limit_where_offset_rings_do():
    tp, xs, ys, Z, s = l_part()
    tool = Tool("flat", 6.0)
    limit = tp._straight_engagement(0.4)
    assert abs(limit - math.acos(0.2) / math.pi) < 1e-12
    rings = offset_roughing(Z, xs, ys, 0.5, s, tool, step_down=5.0)
    adaptive = tp.adaptive_roughing(Z, xs, ys, 0.5, s, tool, step_down=5.0)
    assert len(adaptive) > len(rings)
    ring_worst = worst_engagement(tp, rings, xs, ys, s, tool)
    adaptive_worst = worst_engagement(tp, adaptive, xs, ys, s, tool)
    # a cell of the grid is worth about 0.04 of the rim of a 6 mm cutter
    assert adaptive_worst <= limit + 0.06
    assert ring_worst > adaptive_worst + 0.1


def test_adaptive_clearing_takes_a_lower_limit_with_more_pieces():
    tp, xs, ys, Z, s = l_part()
    tool = Tool("flat", 6.0)
    loose = tp.adaptive_roughing(Z, xs, ys, 0.5, s, tool, step_down=5.0, max_engagement=0.9)
    tight = tp.adaptive_roughing(Z, xs, ys, 0.5, s, tool, step_down=5.0, max_engagement=0.3)
    # a limit no ring reaches: just the rings of the offset roughing
    rings = offset_roughing(Z, xs, ys, 0.5, s, tool, step_down=5.0)
    assert len(loose) == len(rings)
    assert len(tight) > len(tp.adaptive_roughing(Z, xs, ys, 0.5, s, tool, step_down=5.0))


def test_adaptive_clearing_never_cuts_into_the_part():
    tp, xs, ys, Z, s = l_part()
    tool = Tool("flat", 6.0)

    surf = Surface(Z, 0.5, float(xs[0]), float(ys[0]), tool)
    for path in tp.adaptive_roughing(Z, xs, ys, 0.5, s, tool, step_down=5.0):
        assert len(path) >= 2
        assert worst_dip([path], surf, 0.5) <= 1e-6



def test_adaptive_pieces_never_jump_across_the_material():
    """A ring the stock edge cut open is no loop: a piece of it must not join its last point
    to its first, which would be a straight cut right through the stock. Every move of the
    pass is a step along the outline, at most a diagonal of two cells."""
    tp, xs, ys, Z, s = l_part()
    for path in tp.adaptive_roughing(Z, xs, ys, 0.5, s, Tool("flat", 6.0), step_down=5.0):
        steps = np.hypot(*np.diff(path[:, :2], axis=0).T)
        assert steps.max() <= 2 * 0.5 + 1e-9
