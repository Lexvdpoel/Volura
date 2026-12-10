"""Stock removal simulation: what the toolpaths of a CAM job leave of the stock.

`volura/cam_sim.py` walks the moves of every computed operation over a grid of heights
and stamps each cutter into the stock - a mill cuts the straight line from one point of a
path to the next, so every segment is swept in steps of at most res/2 with the tip
interpolated - so what is left of the material, where the cutter went into the part and
where the holder would crash can be asked of a job before it is cut. These tests build
the job of tests/test_cam_job.py - a box part, a 6 mm flat roughing pass and a 3 mm ball
nose finish - and check the volume it removes, the skin the finish leaves above the box,
that a correct job gouges nothing while a hand-made plunge of 2 mm into the model does,
that the finishing points as they were before the toolpath3d fix gouge the edge of the
box - which is what the fix repairs and the simulator sees - that a straight pass removes
the analytic swept volume of its cutter, that a holder of 30 mm crashes in a 10 mm deep
pocket unless it sticks out far enough, and that the volumes of the operations add up to
the total, that `stock_mesh` builds what stands after the job as one closed solid in the
stock box whose volume is the stock minus what was removed and whose downsampled field
keeps a thin slot, and that `summary` puts the answers of it all in one dict.

Run with:  python -m pytest tests/test_cam_sim.py
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import manifold3d as mf  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from volura import cam_job, cam_sim, ops, toolpath3d  # noqa: E402
from volura.geom import mesh_arrays  # noqa: E402
from volura.model import Document  # noqa: E402


# ------------------------------------------------------------------ helpers

def box_doc(size=(20.0, 20.0, 8.0)):
    """A document with one closed box in it, the way the other tests put a part in a model."""
    doc = Document()
    ops.group_from_manifold(doc, mf.Manifold.cube(size), "#88aacc", "Block")
    return doc


def computed_box_job(margin=12.0):
    """The job of tests/test_cam_job.py - box part, 6 mm flat rough, 3 mm ball finish -
    with its operations computed."""
    doc = box_doc()
    job = cam_job.CamJob()
    job.set_stock(cam_job.CamStock(kind="box_around", margin=margin))
    flat = job.add_tool("6 mm", "flat", diameter=6.0)
    ball = job.add_tool("3 mm", "ball", diameter=3.0)
    rough = job.add_operation(cam_job.ROUGH_3D, flat.id)
    finish = job.add_operation(cam_job.FINISH_3D, ball.id)
    cam_job.compute(job, ops.parts(doc))
    return doc, job, rough, finish


def model_of(doc, job, res=0.5):
    """The height map of the model on the stock grid, as the operations read it."""
    vertices, triangles = mesh_arrays(ops.parts(doc)[0].manifold)
    stock = cam_job.stock_of(job, vertices)
    model = toolpath3d.height_map(vertices, triangles, stock.x0, stock.y0,
                                  stock.x1, stock.y1, res)
    return model, stock


def fake_job(kind, diameter, paths, stock):
    """A job of one operation with a hand-made result, to walk paths of our own."""
    job = cam_job.CamJob()
    tool = job.add_tool("test", kind, diameter=diameter)
    op = job.add_operation(cam_job.ROUGH_3D, tool.id)
    op.result = {"paths": paths, "stock": stock, "tool": tool, "lines": [], "info": {}}
    op.stale = False
    return job, op


def box_model(stock, res=0.5):
    """The height map of the 20 x 20 x 8 box of the helpers: the top at 8 over the box."""
    nx = int((stock.x1 - stock.x0) / res) + 1
    xs = stock.x0 + np.arange(nx) * res
    inside = (xs >= 0.0) & (xs <= 20.0)
    z = np.zeros((nx, nx))
    z[np.ix_(inside, inside)] = 8.0
    return xs, xs, z


# ------------------------------------------------------------------ the volume of a job

def test_the_job_removes_material_from_the_stock():
    doc, job, _rough, _finish = computed_box_job()
    sim = cam_sim.simulate(job, 0.5)
    _model, stock = model_of(doc, job)
    volume = (stock.x1 - stock.x0) * (stock.y1 - stock.y0) * (stock.z1 - stock.z0)
    assert sim["removed_mm3"] > 0
    assert sim["removed_mm3"] <= volume
    assert sim["z"].shape == (len(sim["ys"]), len(sim["xs"]))
    assert sim["z"].max() <= stock.z1 + 1e-9


def test_the_operation_volumes_add_up_to_the_total():
    _doc, job, rough, finish = computed_box_job()
    sim = cam_sim.simulate(job, 0.5)
    assert set(sim["operations"]) == {rough.id, finish.id}
    assert all(volume > 0 for volume in sim["operations"].values())
    assert sum(sim["operations"].values()) == pytest.approx(sim["removed_mm3"])


def test_a_disabled_operation_is_not_simulated():
    _doc, job, _rough, finish = computed_box_job()
    finish.enabled = False
    off = cam_sim.simulate(job, 0.5)
    assert set(off["operations"]) == {job.operations[0].id}
    finish.enabled = True
    on = cam_sim.simulate(job, 0.5)
    assert on["removed_mm3"] > off["removed_mm3"]


# ------------------------------------------------------------------ what is left and where

def test_the_finish_leaves_no_more_than_the_leave_above_the_box_top():
    doc, job, rough, _finish = computed_box_job()
    sim = cam_sim.simulate(job, 0.5)
    model, _stock = model_of(doc, job)
    left, _peak, _mean = cam_sim.remaining(sim, model)
    top = model[2] > 7.999                     # the flat top of the box, where the finish ran
    assert top.any()
    assert left[top].max() < rough.params["leave"] + 0.1


def test_remaining_takes_the_model_on_another_grid():
    doc, job, _rough, _finish = computed_box_job()
    sim = cam_sim.simulate(job, 0.5)
    fine, _stock = model_of(doc, job)
    coarse, _ = model_of(doc, job, res=1.0)
    left, peak, _mean = cam_sim.remaining(sim, coarse)
    _left, peak_fine, _mean = cam_sim.remaining(sim, fine)
    assert left.shape == sim["z"].shape
    assert peak == pytest.approx(peak_fine, abs=0.6)


def test_a_computed_job_gouges_nothing():
    doc, job, _rough, _finish = computed_box_job()
    sim = cam_sim.simulate(job, 0.5)
    model, _stock = model_of(doc, job)
    assert cam_sim.gouges(sim, model) == (0, 0.0)


def test_the_points_before_the_fix_gouge_what_the_fix_repairs():
    """The finishing lines used to be the tip Z on the cells of the tool surface with
    nothing in between; the straight move between two of them passes below the surface
    where it rises steeply and cuts the edge of the box. Those old points are exactly
    the on-grid points of the fixed path - the lift only adds points between the cells -
    and the simulator sees the gouges they cut, which is what the lift repairs."""
    doc, job, _rough, finish = computed_box_job()
    stock = finish.result["stock"]
    res = 0.5
    old = []
    for path in finish.result["paths"]:
        pts = np.asarray(path, dtype=np.float64)
        gx = (pts[:, 0] - stock.x0) / res
        gy = (pts[:, 1] - stock.y0) / res
        on_grid = (np.abs(gx - np.round(gx)) < 1e-9) & (np.abs(gy - np.round(gy)) < 1e-9)
        old.append(pts[on_grid])
    job_old, _op = fake_job("ball", 3.0, old, stock)
    sim = cam_sim.simulate(job_old, 0.5)
    count, worst = cam_sim.gouges(sim, box_model(stock))
    assert count > 0
    assert worst > 0.1


def test_a_plunge_below_the_model_gouges_it():
    stock = toolpath3d.Stock(x0=-12.0, y0=-12.0, z0=0.0, x1=32.0, y1=32.0, z1=9.0)
    path = np.array([[10.0, 10.0, 9.0], [10.0, 10.0, 6.0]])    # 2 mm into the box top
    job, _op = fake_job("flat", 6.0, [path], stock)
    sim = cam_sim.simulate(job, 0.5)
    count, worst = cam_sim.gouges(sim, box_model(stock))
    assert count > 0
    assert worst == pytest.approx(2.0, abs=0.2)


# ------------------------------------------------------------------ the analytic pass

def test_a_straight_pass_removes_the_swept_volume():
    """One flat pass over a flat stock: the cutter sweeps a stadium - width x length plus
    the two round ends - `depth` deep, and that is what the simulation must take."""
    stock = toolpath3d.Stock(x0=-12.0, y0=-12.0, z0=0.0, x1=32.0, y1=32.0, z1=9.0)
    path = np.array([[0.0, 10.25, 7.0], [28.0, 10.25, 7.0]])
    job, op = fake_job("flat", 6.0, [path], stock)
    sim = cam_sim.simulate(job, 0.5)
    radius, length, depth = 3.0, 28.0, 2.0
    swept = (np.pi * radius ** 2 + 2 * radius * length) * depth
    assert sim["removed_mm3"] == pytest.approx(swept, rel=0.03)
    assert set(sim["operations"]) == {op.id}      # and it is one operation's work


# ------------------------------------------------------------------ the holder

def pocket_job():
    """A job that mills a 10 mm deep pocket: a plunge and three straight passes."""
    stock = toolpath3d.Stock(x0=0.0, y0=0.0, z0=-10.0, x1=30.0, y1=30.0, z1=0.0)
    paths = [np.array([[15.0, 15.0, 0.0], [15.0, 15.0, -10.0]])]
    for y in (12.0, 15.0, 18.0):
        paths.append(np.array([[8.0, y, -10.0], [22.0, y, -10.0]]))
    job, op = fake_job("flat", 6.0, paths, stock)
    xs = np.arange(0.0, 30.0 + 1e-9, 0.5)
    model = (xs, xs, np.zeros((len(xs), len(xs))))
    return job, op, model


def test_a_holder_crashes_in_a_pocket_unless_it_sticks_out():
    job, op, model = pocket_job()
    crashes, total = cam_sim.holder_crashes(job, model, 30.0, 5.0)
    assert total > 0
    assert crashes
    op_id, move, (x, y, z), depth = crashes[0]
    assert op_id == op.id and isinstance(move, int)
    assert z <= 0.0 and depth > 0
    _crashes, total_far = cam_sim.holder_crashes(job, model, 30.0, 20.0)
    assert total_far == 0


# ------------------------------------------------------------------ the solid and the summary

def closed(verts, tris):
    """Whether every edge of the triangle soup is shared by exactly two triangles."""
    edges = {}
    for t in tris:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            key = (min(int(a), int(b)), max(int(a), int(b)))
            edges[key] = edges.get(key, 0) + 1
    return edges and all(count == 2 for count in edges.values())


def soup_volume(verts, tris):
    """The signed volume of a closed triangle soup with outward winding."""
    p0, p1, p2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    return float(np.sum(np.einsum("ij,ij->i", p0, np.cross(p1 - p0, p2 - p0))) / 6.0)


def test_the_solid_of_the_stock_is_closed_and_stands_in_the_stock_box():
    doc, job, _rough, _finish = computed_box_job(margin=20.0)
    sim = cam_sim.simulate(job, 0.5)
    _model, stock = model_of(doc, job)
    verts, tris = cam_sim.stock_mesh(sim)
    assert closed(verts, tris)
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    assert np.allclose(lo, (stock.x0, stock.y0, stock.z0))
    assert np.allclose(hi[:2], (stock.x1, stock.y1))      # the footprint of the stock
    assert hi[2] <= stock.z1 + 1e-9                       # its top is milled away
    # simulate counts what it removed on its sample grid - one cell per sample point -
    # so the solid and `box - removed` differ by the ring of samples along the edge of
    # the stock; 2 % of the stock leaves room for that ring and for the triangulated top
    box = (stock.x1 - stock.x0) * (stock.y1 - stock.y0) * (stock.z1 - stock.z0)
    volume = soup_volume(verts, tris)
    assert volume > 0
    assert abs(volume - (box - sim["removed_mm3"])) <= 0.02 * box


def test_downsampling_a_large_field_keeps_a_thin_slot():
    stock = toolpath3d.Stock(x0=0.0, y0=0.0, z0=-10.0, x1=250.0, y1=250.0, z1=0.0)
    res = 0.5
    nx = int((stock.x1 - stock.x0) / res) + 1             # 501 points, 500 cells a side
    xs = stock.x0 + np.arange(nx) * res
    z = np.full((nx, nx), float(stock.z1))
    z[:, 250] = -5.0                                      # a slot one cell wide
    sim = {"xs": xs, "ys": xs, "z": z, "removed_mm3": 0.0,
           "operations": {}, "stock": stock}
    verts, tris = cam_sim.stock_mesh(sim)
    assert len(xs) > 201                                  # the field had to be downsampled
    top = verts[:len(verts) - 4]                          # the four bottom corners aside
    assert top[:, 2].min() == pytest.approx(-5.0)         # the slot is still in the solid
    assert closed(verts, tris)


def test_the_summary_of_the_box_job():
    doc, job, _rough, _finish = computed_box_job()
    sim = cam_sim.simulate(job, 0.5)
    model, _stock = model_of(doc, job)
    got = cam_sim.summary(sim, model, job)
    assert got["removed_mm3"] == pytest.approx(sim["removed_mm3"])
    assert got["removed_mm3"] > 0
    assert got["gouges"] == 0 and got["gouge_depth_mm"] == 0.0
    assert got["left_mm3"] >= 0.0 and got["left_peak_mm"] >= 0.0
    assert got["holder_crashes"] == 0                     # the cutters know no holder


def test_the_summary_checks_the_holder_only_when_a_cutter_carries_one():
    job, op, model = pocket_job()
    sim = cam_sim.simulate(job, 0.5)
    assert cam_sim.summary(sim, model, job)["holder_crashes"] == 0
    tool = job.tool(op.tool_id)
    tool.holder_d = 30.0
    tool.stickout = 5.0
    assert cam_sim.summary(sim, model, job)["holder_crashes"] > 0


# ------------------------------------------------------------------ the edges

def test_a_job_without_computed_operations_simulates_to_nothing():
    job = cam_job.CamJob()
    tool = job.add_tool("6 mm", "flat", diameter=6.0)
    job.add_operation(cam_job.ROUGH_3D, tool.id)
    sim = cam_sim.simulate(job, 0.5)
    assert sim["removed_mm3"] == 0.0 and sim["operations"] == {}
    assert sim["z"].size == 0
    model = (np.array([0.0]), np.array([0.0]), np.array([[0.0]]))
    left, peak, mean = cam_sim.remaining(sim, model)
    assert left.size == 0 and peak == 0.0 and mean == 0.0
    assert cam_sim.gouges(sim, model) == (0, 0.0)
    crashes, total = cam_sim.holder_crashes(job, None, 30.0, 5.0)
    assert crashes == [] and total == 0


def test_paths_that_cut_nothing_leave_the_stock_alone():
    stock = toolpath3d.Stock(x0=0.0, y0=0.0, z0=-5.0, x1=10.0, y1=10.0, z1=0.0)
    paths = [np.array([[5.0, 5.0, 3.0], [5.0, 5.0, 3.0]]),          # a point, twice
             np.array([[2.0, 2.0]])]                                # a single point
    job, _op = fake_job("flat", 6.0, paths, stock)
    sim = cam_sim.simulate(job, 0.5)
    assert sim["removed_mm3"] == 0.0
    assert sim["z"].min() == 0.0 and sim["z"].max() == 0.0