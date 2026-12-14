"""The CAM job model: the stock, the cutters and the operations, computed and kept with the file.

`volura/cam_job.py` is the data a CNC workspace works on, without Qt: one block of material,
the cutters in the mill and the passes over the model. These tests compute such a job over a
box - roughing with a 6 mm end mill and finishing with a 3 mm ball nose - and check that the
G-code is the one `volura/toolpath3d.py` writes for the same settings, that a pencil pass
follows the corners the finish left without cutting the part, that a changed number
marks only its own operation stale, that a cutter in use stays in the mill, and that the job
comes back from a .volura file as it went in.

Run with:  python -m pytest tests/test_cam_job.py
"""
import json
import os
import sys
import zipfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import manifold3d as mf  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from volura import cam_job, cam_sim, fileio, ops  # noqa: E402
from volura.geom import mesh_arrays  # noqa: E402
from volura.model import Document  # noqa: E402
from volura.toolpath3d import (Surface, Tool, finishing, height_map, offset_roughing,  # noqa: E402
                               rest_roughing, roughing, to_gcode, waterline)
from volura.vector2d import Drawing  # noqa: E402


# ------------------------------------------------------------------ helpers

def box_doc(size=(20.0, 20.0, 8.0)):
    """A document with one closed box in it, the way the other tests put a part in a model."""
    doc = Document()
    ops.group_from_manifold(doc, mf.Manifold.cube(size), "#88aacc", "Block")
    return doc


def box_job(margin=12.0):
    """A job over a box: a 6 mm end mill and a 3 mm ball nose, roughing and then finishing."""
    doc = box_doc()
    job = cam_job.CamJob()
    job.set_stock(cam_job.CamStock(kind="box_around", margin=margin))
    flat = job.add_tool("6 mm", "flat", diameter=6.0)
    ball = job.add_tool("3 mm", "ball", diameter=3.0)
    rough = job.add_operation(cam_job.ROUGH_3D, flat.id)
    finish = job.add_operation(cam_job.FINISH_3D, ball.id)
    return doc, job, rough, finish


def slot_box_doc():
    """A box of 20 x 20 x 8 with a slot of 4 x 12 x 5 in its top: a 6 mm cutter cannot get
    into the slot, so that is the rest a 3 mm cutter has to take."""
    doc = Document()
    solid = (mf.Manifold.cube((20.0, 20.0, 8.0))
             - mf.Manifold.cube((4.0, 12.0, 6.0)).translate((8.0, 4.0, 3.0)))
    ops.group_from_manifold(doc, solid, "#88aacc", "Block")
    return doc


def rest_job(margin=12.0):
    """A job over a box with a slot: a 6 mm end mill roughing it and a 3 mm one taking the
    rest in the slot."""
    doc = slot_box_doc()
    job = cam_job.CamJob()
    job.set_stock(cam_job.CamStock(kind="box_around", margin=margin))
    wide = job.add_tool("6 mm", "flat", diameter=6.0)
    small = job.add_tool("3 mm", "flat", diameter=3.0)
    rough = job.add_operation(cam_job.ROUGH_3D, wide.id)
    rest = job.add_operation(cam_job.REST_3D, small.id)
    return doc, job, rough, rest


def slot_box_job(margin=8.0):
    """A box of 40 x 30 x 12 with a slot of 4 x 20 down to 5 mm: a 6 mm end mill roughing it,
    a 6 mm ball nose finishing it and a 2 mm ball nose that follows the corners they left."""
    doc = Document()
    part = (mf.Manifold.cube((40.0, 30.0, 12.0))
            - mf.Manifold.cube((4.0, 20.0, 8.0)).translate((18.0, 5.0, 5.0)))
    ops.group_from_manifold(doc, part, "#88aacc", "Slot box")
    job = cam_job.CamJob()
    job.set_stock(cam_job.CamStock(kind="box_around", margin=margin))
    job.add_operation(cam_job.ROUGH_3D, job.add_tool("6 mm", "flat", diameter=6.0).id)
    job.add_operation(cam_job.FINISH_3D, job.add_tool("6 mm ball", "ball", diameter=6.0).id)
    pencil = job.add_operation(cam_job.PENCIL_3D,
                               job.add_tool("2 mm ball", "ball", diameter=2.0).id)
    return doc, job, pencil


def offset_rest_job(margin=8.0):
    """A box of 40 x 30 x 12 with a slot of 4 x 20 down to 5 mm, roughed with rings by a
    6 mm end mill and rested in the slot by a 3 mm one; the part itself comes back with it."""
    doc = Document()
    part = (mf.Manifold.cube((40.0, 30.0, 12.0))
            - mf.Manifold.cube((4.0, 20.0, 8.0)).translate((18.0, 5.0, 5.0)))
    ops.group_from_manifold(doc, part, "#88aacc", "Slot box")
    job = cam_job.CamJob()
    job.set_stock(cam_job.CamStock(kind="box_around", margin=margin))
    job.add_operation(cam_job.OFFSET_3D, job.add_tool("6 mm", "flat", diameter=6.0).id)
    rest = job.add_operation(cam_job.REST_3D, job.add_tool("3 mm", "flat", diameter=3.0).id)
    return doc, job, job.operations[0], rest, part


def cuts(text):
    """The lines that cut, in order: the numbers a machine follows."""
    return [line for line in text.splitlines() if line.startswith("G1 X")]


def expected(job, op, doc, before=None):
    """The G-code `toolpath3d` writes for one operation of the job, with its own settings;
    `before` is the cutter a rest operation rests from."""
    vertices, triangles = mesh_arrays(ops.parts(doc)[0].manifold)
    stock = cam_job.stock_of(job, vertices)
    tool = job.tool(op.tool_id)
    cutter = Tool(tool.kind, tool.diameter)
    p = op.params
    xs, ys, Z = height_map(vertices, triangles, stock.x0, stock.y0, stock.x1, stock.y1, p["res"])
    if op.kind == cam_job.ROUGH_3D:
        paths = roughing(Z, xs, ys, p["res"], stock, cutter, p["step_down"], p["stepover"],
                         p["leave"])
    elif op.kind == cam_job.OFFSET_3D:
        paths = offset_roughing(Z, xs, ys, p["res"], stock, cutter, p["step_down"], p["stepover"],
                                p["leave"])
    elif op.kind == cam_job.REST_3D:
        paths = rest_roughing(Z, xs, ys, p["res"], stock, cutter, before, p["step_down"],
                              p["stepover"], p["leave"])
    elif op.kind == cam_job.WATERLINE_3D:
        paths = waterline(Z, xs, ys, p["res"], cutter, p["step_down"], p["min_slope"])
    else:
        paths = finishing(Z, xs, ys, p["res"], cutter, p["angle"], p["stepover"])
    surface = Surface(Z, p["res"], float(xs[0]), float(ys[0]), cutter)
    return to_gcode(paths, cutter, p["feed"], p["plunge"], p["rpm"], p["safe_z"], stock,
                    surface=surface)


def worksheet():
    """A worksheet with one rectangle on the mill layer, ready for `gcode_mill`."""
    sheet = Drawing.new_sheet()
    sheet.add_path(np.array([[0.0, 0.0], [30.0, 0.0], [30.0, 20.0], [0.0, 20.0]]),
                   closed=True, layer="Mill outside", src=1)
    return sheet


def old_file(path, out):
    """The same .volura file without its "cam" section, as Volura wrote it before."""
    with zipfile.ZipFile(path) as z:
        files = {name: z.read(name) for name in z.namelist()}
    data = json.loads(files["document.json"])
    del data["cam"]
    files["document.json"] = json.dumps(data).encode("utf-8")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name, blob in files.items():
            z.writestr(name, blob)
    return out


# ------------------------------------------------------------------ computing

def test_compute_gives_toolpaths_for_both_operations():
    doc, job, rough, finish = box_job()
    notes = cam_job.compute(job, ops.parts(doc))
    assert notes == []
    assert rough.result and len(rough.result["paths"]) > 0
    assert finish.result and len(finish.result["paths"]) > 0
    assert not rough.stale and not finish.stale


def test_the_gcode_of_the_job_is_what_toolpath3d_writes_for_the_same_settings():
    doc, job, rough, finish = box_job()
    cam_job.compute(job, ops.parts(doc))
    text = cam_job.gcode(job)
    assert text.startswith("; Volura")
    assert "M6 T1" in text and "M6 T2" in text
    assert cuts(text) == cuts(expected(job, rough, doc)) + cuts(expected(job, finish, doc))


def test_the_operations_stay_in_the_order_of_the_job():
    doc, job, rough, finish = box_job()
    assert job.move_operation(finish.id, up=True)
    assert [op.id for op in job.operations] == [finish.id, rough.id]
    cam_job.compute(job, ops.parts(doc))
    text = cam_job.gcode(job)
    assert cuts(text) == cuts(expected(job, finish, doc)) + cuts(expected(job, rough, doc))


def test_a_2_5d_operation_mills_the_worksheet():
    doc, job, _rough, _finish = box_job()
    flat = job.tools[0]
    op = job.add_operation(cam_job.MILL_2D, flat.id, "Outline")
    sheet = worksheet()
    notes = cam_job.compute(job, ops.parts(doc), drawing=sheet)
    assert notes == [] and not op.stale
    assert any(line.startswith("; layer") for line in op.result["lines"])
    assert "G1 " in cam_job.gcode(job)


def test_a_2_5d_operation_is_skipped_when_there_is_no_worksheet():
    doc, job, _rough, _finish = box_job()
    op = job.add_operation(cam_job.MILL_2D, job.tools[0].id, "Outline")
    notes = cam_job.compute(job, ops.parts(doc))
    assert len(notes) == 1 and "worksheet" in notes[0]
    assert op.result is None and op.stale


def test_a_worksheet_without_mill_paths_says_why():
    doc, job, _rough, _finish = box_job()
    op = job.add_operation(cam_job.MILL_2D, job.tools[0].id, "Outline")
    notes = cam_job.compute(job, ops.parts(doc), drawing=Drawing.new_sheet())
    assert len(notes) == 1 and notes[0].startswith("Outline")
    assert op.result is None and op.stale


# ------------------------------------------------------------------ waterline and rest

def test_a_rest_roughing_takes_what_the_wide_cutter_left():
    """A job with a 6 mm roughing and a 3 mm rest over a box: the rest computes the lines
    `toolpath3d.rest_roughing` writes for the same numbers, with the cutter of the roughing
    before it as the one it rests from."""
    doc, job, rough, rest = rest_job()
    notes = cam_job.compute(job, ops.parts(doc))
    assert notes == []
    assert rough.result["paths"] and rest.result["paths"]
    assert not rest.stale
    assert cuts(cam_job.gcode(job)) == (cuts(expected(job, rough, doc))
                                        + cuts(expected(job, rest, doc,
                                                          before=Tool("flat", 6.0))))


def test_a_rest_roughing_can_name_the_cutter_it_rests_from():
    """The rest names another cutter of the job: it then rests from that one and not from the
    roughing before it."""
    doc, job, rough, rest = rest_job()
    fine = job.add_tool("2 mm", "flat", diameter=2.0)
    job.set_tool(rest.id, fine.id)
    ball = job.add_tool("3 mm ball", "ball", diameter=3.0)
    job.set_param(rest.id, "previous_tool", ball.id)
    cam_job.compute(job, ops.parts(doc))
    assert cuts(cam_job.gcode(job)) == (cuts(expected(job, rough, doc))
                                        + cuts(expected(job, rest, doc,
                                                          before=Tool("ball", 3.0))))


def test_a_rest_roughing_without_a_roughing_before_it_says_so():
    """A rest that names no cutter and stands alone in the job computes nothing, and says why."""
    doc = box_doc()
    job = cam_job.CamJob()
    job.set_stock(cam_job.CamStock(kind="box_around", margin=12.0))
    small = job.add_tool("3 mm", "flat", diameter=3.0)
    rest = job.add_operation(cam_job.REST_3D, small.id)
    notes = cam_job.compute(job, ops.parts(doc))
    assert len(notes) == 1 and "earlier roughing" in notes[0]
    assert rest.result is None and rest.stale


def test_a_rest_roughing_whose_cutter_is_gone_rests_from_the_roughing_before_it():
    """A rest that names a cutter the job does not have any more - a file that was edited by
    hand, say - rests from the roughing before it instead of computing nothing."""
    doc, job, rough, rest = rest_job()
    rest.params["previous_tool"] = 99
    notes = cam_job.compute(job, ops.parts(doc))
    assert notes == []
    assert rest.result["paths"]
    assert cuts(cam_job.gcode(job)) == (cuts(expected(job, rough, doc))
                                        + cuts(expected(job, rest, doc,
                                                          before=Tool("flat", 6.0))))


def test_an_offset_roughing_writes_the_rings_toolpath3d_gives():
    """A job of an offset roughing and a rest over the slot box: the G-code is what
    `toolpath3d.offset_roughing` writes for the same numbers, and the rest rests from the
    cutter of that roughing."""
    doc, job, offset, rest, _part = offset_rest_job()
    notes = cam_job.compute(job, ops.parts(doc))
    assert notes == []
    assert offset.result["paths"] and rest.result["paths"]
    assert cuts(cam_job.gcode(job)) == (cuts(expected(job, offset, doc))
                                        + cuts(expected(job, rest, doc,
                                                        before=Tool("flat", 6.0))))


def test_a_rest_roughing_rests_from_an_offset_roughing():
    """A rest roughing after an offset roughing finds its cutter in that operation and mills
    the rest of it; it does not ask for a roughing of its own."""
    doc = slot_box_doc()
    job = cam_job.CamJob()
    job.set_stock(cam_job.CamStock(kind="box_around", margin=12.0))
    job.add_operation(cam_job.OFFSET_3D, job.add_tool("6 mm", "flat", diameter=6.0).id)
    rest = job.add_operation(cam_job.REST_3D, job.add_tool("3 mm", "flat", diameter=3.0).id)
    assert cam_job.compute(job, ops.parts(doc)) == []
    assert rest.result["paths"] and not rest.stale


def test_an_offset_roughing_and_a_rest_leave_the_stock_near_the_model():
    """The slot box roughed in rings and rested in its slot: the job computes without a note,
    the simulation cuts not one cell of the part, and the stock that stands outside the box
    - as far from it as the cutter can come - is on average the skin the roughing left."""
    doc, job, offset, rest, part = offset_rest_job()
    assert cam_job.compute(job, ops.parts(doc)) == []
    assert offset.result["paths"] and rest.result["paths"]

    sim = cam_sim.simulate(job, 0.5)
    v, t = mesh_arrays(part)
    stock = cam_job.stock_of(job, v)
    hx, hy, Z = height_map(v, t, stock.x0, stock.y0, stock.x1, stock.y1, 0.5)
    count, depth = cam_sim.gouges(sim, (hx, hy, Z))
    assert count == 0, f"{count} cells of the part are cut, the deepest {depth:.2f} mm"
    left, _peak, mean = cam_sim.remaining(sim, (hx, hy, Z))
    assert mean <= 0.3 + 0.6
    x, y = sim["xs"], sim["ys"]
    reach = 3.0 + 0.3                                  # as far as the cutter can come
    outside = ((x[None, :] < -reach) | (x[None, :] > 40.0 + reach)
               | (y[:, None] < -reach) | (y[:, None] > 30.0 + reach))
    assert float(left[outside].max()) <= 0.3 + 0.6


def test_a_waterline_operation_follows_the_walls():
    """A waterline operation over a box: passes at one height around the walls, and the G-code
    of the job is what `toolpath3d.waterline` writes for the same numbers."""
    doc, job, rough, finish = box_job()
    walls = job.add_operation(cam_job.WATERLINE_3D, job.tools[1].id, "Walls")
    notes = cam_job.compute(job, ops.parts(doc))
    assert notes == [] and not walls.stale
    assert walls.result["paths"]
    assert cuts(cam_job.gcode(job)) == (cuts(expected(job, rough, doc))
                                        + cuts(expected(job, finish, doc))
                                        + cuts(expected(job, walls, doc)))


# ------------------------------------------------------------------ the pencil

def test_a_pencil_pass_follows_the_corners_the_finish_left():
    """The slot box roughed, finished and pencilled: the job computes without a note, the
    pencil has paths along the corners the 6 mm ball nose could not reach, and the simulation
    of the whole job cuts not one cell of the part."""
    doc, job, pencil = slot_box_job()
    assert cam_job.compute(job, ops.parts(doc)) == []
    assert pencil.result["paths"] and not pencil.stale

    sim = cam_sim.simulate(job, 0.5)
    v, t = mesh_arrays(ops.parts(doc)[0].manifold)
    stock = cam_job.stock_of(job, v)
    hx, hy, Z = height_map(v, t, stock.x0, stock.y0, stock.x1, stock.y1, 0.5)
    count, depth = cam_sim.gouges(sim, (hx, hy, Z))
    assert count == 0, f"{count} cells of the part are cut, the deepest {depth:.2f} mm"


def test_a_pencil_pass_without_a_finishing_before_it_says_so():
    """A pencil that names no cutter and stands alone in the job computes nothing, and says why."""
    doc = box_doc()
    job = cam_job.CamJob()
    job.set_stock(cam_job.CamStock(kind="box_around", margin=12.0))
    small = job.add_tool("2 mm ball", "ball", diameter=2.0)
    passes = job.add_operation(cam_job.PENCIL_3D, small.id)
    notes = cam_job.compute(job, ops.parts(doc))
    assert len(notes) == 1 and "earlier finishing" in notes[0]
    assert passes.result is None and passes.stale


def test_a_pencil_pass_can_name_the_cutter_it_follows():
    """The pencil names a cutter of the job: it then follows that one and not the finishing
    before it, whatever the height map says of the corners that cutter left."""
    doc, job, _rough, _finish = box_job()
    fine = job.add_tool("2 mm ball", "ball", diameter=2.0)
    passes = job.add_operation(cam_job.PENCIL_3D, fine.id, "Corners")
    wide = job.add_tool("6 mm ball", "ball", diameter=6.0)
    job.set_param(passes.id, "previous_tool", wide.id)
    notes = cam_job.compute(job, ops.parts(doc))
    assert notes == []
    assert passes.result["paths"] and not passes.stale


# ------------------------------------------------------------------ editing

def test_changing_the_step_down_makes_only_that_operation_stale():
    doc, job, rough, finish = box_job()
    cam_job.compute(job, ops.parts(doc))
    before = rough.result
    job.set_param(rough.id, "step_down", 1.0)
    assert rough.stale and not finish.stale
    cam_job.compute(job, ops.parts(doc))
    assert rough.result is not before
    assert finish.result is not None and not finish.stale


def test_changing_the_stock_makes_every_operation_stale():
    doc, job, rough, finish = box_job()
    cam_job.compute(job, ops.parts(doc))
    job.set_stock(margin=20.0)
    assert job.stock.margin == 20.0
    assert rough.stale and finish.stale
    cam_job.compute(job, ops.parts(doc))
    assert not rough.stale and not finish.stale


def test_a_cutter_an_operation_uses_stays_in_the_mill():
    doc, job, rough, _finish = box_job()
    with pytest.raises(ValueError, match="6 mm"):
        job.remove_tool(rough.tool_id)
    assert job.tool(rough.tool_id) is not None
    job.remove_operation(rough.id)
    assert job.remove_tool(rough.tool_id)
    assert job.tool(rough.tool_id) is None


def test_moving_duplicating_and_removing_operations():
    doc, job, rough, finish = box_job()
    assert not job.move_operation(rough.id, up=True)          # it is already first
    assert job.move_operation(rough.id, up=False)
    assert [op.id for op in job.operations] == [finish.id, rough.id]
    copy = job.duplicate_operation(finish.id)
    assert copy is not None and copy.id != finish.id
    assert copy.kind == finish.kind and copy.params == finish.params
    assert [op.name for op in job.operations] == [finish.name, f"{finish.name} (copy)", rough.name]
    assert copy.stale and copy.result is None
    assert job.remove_operation(copy.id)
    assert not job.remove_operation(copy.id)
    assert not job.move_operation(rough.id, up=False)          # and it is the last one


def test_estimate_adds_up_what_the_operations_cost():
    doc, job, rough, finish = box_job()
    cam_job.compute(job, ops.parts(doc))
    got = cam_job.estimate(job)
    assert got["operations"] == {rough.id: rough.result["info"]["seconds"],
                                 finish.id: finish.result["info"]["seconds"]}
    assert got["seconds"] == pytest.approx(sum(got["operations"].values()))
    assert got["cut_mm"] > 0
    finish.enabled = False
    assert cam_job.estimate(job)["operations"] == {rough.id: rough.result["info"]["seconds"]}


# ------------------------------------------------------------------ the data of a job

def test_to_dict_and_from_dict_round_trip():
    doc, job, rough, finish = box_job()
    cam_job.compute(job, ops.parts(doc))
    cam_job.compute(job, ops.parts(doc), drawing=worksheet())
    data = cam_job.to_dict(job)
    assert "result" not in json.dumps(data)
    again = cam_job.from_dict(data)
    assert cam_job.to_dict(again) == data
    assert again.operations[0].stale and again.operations[0].result is None


def test_a_job_with_waterline_and_rest_operations_keeps_its_numbers():
    """The two new kinds of operation come back from a file with their own numbers, and a
    number their kind does not know is dropped as the others are."""
    doc, job, _rough, _rest = rest_job()
    job.add_operation(cam_job.WATERLINE_3D, job.tools[1].id, "Walls")
    data = cam_job.to_dict(job)
    again = cam_job.from_dict(data)
    assert cam_job.to_dict(again) == data
    assert [op.kind for op in again.operations] == [cam_job.ROUGH_3D, cam_job.REST_3D,
                                                    cam_job.WATERLINE_3D]
    assert again.operations[1].params["previous_tool"] == 0
    assert again.operations[2].params["min_slope"] == 30
    junk = cam_job.from_dict({"operations": [{"kind": cam_job.WATERLINE_3D, "params": {
        "step_down": "shallow", "min_slope": 45, "angle": 90}}]})
    assert junk.operations[0].params == {"step_down": 0.5, "min_slope": 45}


def test_a_file_that_is_not_a_job_loads_empty():
    for junk in (None, {}, "text", {"stock": 3, "tools": [1, None], "operations": [None, 2]}):
        job = cam_job.from_dict(junk)
        assert job.tools == [] and job.operations == []


def test_a_value_that_is_not_a_number_falls_back_to_the_default():
    job = cam_job.from_dict({"stock": {"kind": "box", "margin": "wide", "size": [10, 20],
                                       "origin": "nowhere"},
                             "tools": [{"id": "x", "kind": "round", "diameter": "big",
                                        "flutes": None, "length": 30}],
                             "operations": [{"kind": "nope", "tool_id": "y", "params": {
                                 "step_down": "deep", "res": 0.2, "leave": None},
                                 "parts": "all", "enabled": 0}]})
    stock = job.stock
    assert (stock.kind, stock.margin, stock.size, stock.origin) == (
        "box", 2.0, (100.0, 100.0, 20.0), "stock_top_centre")
    assert (job.tools[0].kind, job.tools[0].diameter) == ("flat", 6.0)
    op = job.operations[0]
    assert op.kind == cam_job.ROUGH_3D and op.tool_id == 0
    assert op.params["step_down"] == 2.0 and op.params["res"] == 0.2
    assert op.params["leave"] == 0.3 and op.parts == ["all"] and op.enabled is False


# ------------------------------------------------------------------ with the document

def test_a_saved_document_keeps_its_cam_job(tmp_path):
    doc, job, _rough, _finish = box_job()
    job.add_operation(cam_job.MILL_2D, job.tools[1].id, "Outline", parts=[doc.groups[0].id])
    doc.cam = job
    path = str(tmp_path / "job.volura")
    fileio.save_document(doc, path)
    other = Document()
    fileio.load_document(other, path)
    assert cam_job.to_dict(other.cam) == cam_job.to_dict(job)


def test_an_old_document_without_a_cam_job_loads_with_an_empty_one(tmp_path):
    doc, _job, _rough, _finish = box_job()
    path = str(tmp_path / "job.volura")
    fileio.save_document(doc, path)
    other = Document()
    fileio.load_document(other, str(old_file(path, str(tmp_path / "old.volura"))))
    assert other.cam.tools == [] and other.cam.operations == []
    assert other.cam.stock.kind == "box_around"


# ------------------------------------------------------------------ the stock and the edges

def test_a_box_stock_is_placed_on_the_model():
    doc, job, _rough, _finish = box_job()
    vertices, _triangles = mesh_arrays(ops.parts(doc)[0].manifold)
    job.set_stock(cam_job.CamStock(kind="box", margin=0.0, size=(20.0, 20.0, 8.0),
                                   origin="stock_top_corner"))
    stock = cam_job.stock_of(job, vertices)
    assert (stock.x0, stock.y0, stock.x1, stock.y1) == (0.0, 0.0, 20.0, 20.0)
    assert (stock.z0, stock.z1) == (0.0, 9.0)                  # Z = 0 is the top of the stock
    job.set_stock(origin="stock_top_centre", size=(60.0, 60.0, 8.0))
    stock = cam_job.stock_of(job, vertices)
    assert (stock.x0, stock.x1) == (-20.0, 40.0)
    job.set_stock(size=(5.0, 5.0, 2.0))                        # a box too small grows over it
    stock = cam_job.stock_of(job, vertices)
    assert (stock.x0, stock.x1, stock.z0, stock.z1) == (0.0, 20.0, 0.0, 9.0)


def test_an_operation_without_a_cutter_or_a_solid_says_so():
    doc, job, rough, _finish = box_job()
    rough.tool_id = 99
    job.operations[1].parts = [4711]
    notes = cam_job.compute(job, ops.parts(doc))
    assert len(notes) == 2
    assert "cutter" in notes[0] and "no solid" in notes[1]
    assert cam_job.gcode(job) == ""


def test_an_empty_model_gives_a_note_and_no_toolpaths():
    job = cam_job.CamJob()
    job.add_tool("6 mm", "flat", diameter=6.0)
    op = job.add_operation(cam_job.ROUGH_3D, job.tools[0].id)
    notes = cam_job.compute(job, [])
    assert len(notes) == 1 and "no solid" in notes[0]
    assert op.result is None and op.stale

def test_adaptive_clearing_and_a_rest_mill_the_slot_box_without_touching_the_part():
    """The slot box cleared adaptively by a 6 mm end mill and rested by a 3 mm one: the job
    computes without a note, the rest finds its cutter in the adaptive clearing, the
    G-code is what `toolpath3d.adaptive_roughing` gives, and the simulation cuts not one
    cell of the part."""
    doc, job, _offset, rest, part = offset_rest_job()
    job.operations[0].kind = cam_job.ADAPTIVE_3D
    adaptive = job.operations[0]
    assert cam_job.compute(job, ops.parts(doc)) == []
    assert adaptive.result["paths"] and rest.result["paths"]
    sim = cam_sim.simulate(job, 0.5)
    v, t = mesh_arrays(part)
    stock = cam_job.stock_of(job, v)
    hx, hy, Z = height_map(v, t, stock.x0, stock.y0, stock.x1, stock.y1, 0.5)
    count, depth = cam_sim.gouges(sim, (hx, hy, Z))
    assert count == 0, f"{count} cells of the part are cut, the deepest {depth:.2f} mm"
    from volura import toolpath3d
    p = cam_job._numbers(adaptive)
    xs, ys, Zop = height_map(v, t, stock.x0, stock.y0, stock.x1, stock.y1, p["res"])
    paths = toolpath3d.adaptive_roughing(Zop, xs, ys, p["res"], stock, Tool("flat", 6.0),
                                         p["step_down"], p["stepover"], p["leave"], None)
    assert len(adaptive.result["paths"]) == len(paths)


def test_the_max_engagement_of_adaptive_clearing_is_kept_and_used():
    """0 means automatic; another value is the limit itself and makes more pieces as it gets
    smaller, and it survives saving the job."""
    doc, job, _offset, rest, _part = offset_rest_job()
    job.operations.remove(rest)
    adaptive = job.operations[0]
    adaptive.kind = cam_job.ADAPTIVE_3D
    assert cam_job._numbers(adaptive)["max_engagement"] == 0.0
    assert cam_job.compute(job, ops.parts(doc)) == []
    automatic = len(adaptive.result["paths"])
    adaptive.params["max_engagement"] = 0.25
    adaptive.stale = True
    assert cam_job.compute(job, ops.parts(doc)) == []
    assert len(adaptive.result["paths"]) > automatic
    again = cam_job.from_dict(json.loads(json.dumps(cam_job.to_dict(job))))
    assert again.operations[0].kind == cam_job.ADAPTIVE_3D
    assert again.operations[0].params["max_engagement"] == 0.25
    assert cam_job._kind_name(cam_job.ADAPTIVE_3D) == "Adaptive clearing"
