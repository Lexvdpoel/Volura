"""The CAM job model: the stock, the cutters and the operations, computed and kept with the file.

`volura/cam_job.py` is the data a CNC workspace works on, without Qt: one block of material,
the cutters in the mill and the passes over the model. These tests compute such a job over a
box - roughing with a 6 mm end mill and finishing with a 3 mm ball nose - and check that the
G-code is the one `volura/toolpath3d.py` writes for the same settings, that a changed number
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

from volura import cam_job, fileio, ops  # noqa: E402
from volura.geom import mesh_arrays  # noqa: E402
from volura.model import Document  # noqa: E402
from volura.toolpath3d import (Surface, Tool, finishing, height_map, roughing,  # noqa: E402
                               to_gcode)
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


def cuts(text):
    """The lines that cut, in order: the numbers a machine follows."""
    return [line for line in text.splitlines() if line.startswith("G1 X")]


def expected(job, op, doc):
    """The G-code `toolpath3d` writes for one operation of the job, with its own settings."""
    vertices, triangles = mesh_arrays(ops.parts(doc)[0].manifold)
    stock = cam_job.stock_of(job, vertices)
    tool = job.tool(op.tool_id)
    cutter = Tool(tool.kind, tool.diameter)
    p = op.params
    xs, ys, Z = height_map(vertices, triangles, stock.x0, stock.y0, stock.x1, stock.y1, p["res"])
    if op.kind == cam_job.ROUGH_3D:
        paths = roughing(Z, xs, ys, p["res"], stock, cutter, p["step_down"], p["stepover"],
                         p["leave"])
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