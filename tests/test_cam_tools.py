"""The cutter library and the feeds and speeds per material: volura/cam_tools.py.

A library cutter is kept between jobs on a shelf of JSON in the app data folder; the feeds
and speeds come from the chip load and surface speed of a material, clamped to what the
machine can do, and land on a CAM operation as any other change does - through
`cam_job.set_param`, so the operation is marked stale. These tests check the numbers
against the table itself, the clamps of a small cutter, the round-trip of the shelf and of
a broken file, and what `apply_to_operation` leaves behind.

Run with:  python -m pytest tests/test_cam_tools.py
"""
import math
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest  # noqa: E402

from volura import cam_job, cam_tools  # noqa: E402

FLAT_6 = cam_tools.LibraryTool(id=1, name="6 mm flat", kind="flat", diameter=6.0, flutes=2)


def chip(material, diameter):
    """The chip load of the table itself, for a test that computes with it."""
    data = cam_tools.MATERIALS[material]
    for band, value in zip(cam_tools.BANDS, data["chip"]):
        if diameter <= band:
            return value
    return data["chip"][-1]


# ------------------------------------------------------------------ the numbers

def test_feeds_speeds_of_a_six_mill_in_softwood_follows_the_table():
    got = cam_tools.feeds_speeds(FLAT_6, "softwood")
    assert got["rpm"] == round(min(24000.0, 200.0 * 1000.0 / (math.pi * 6.0)))
    assert got["feed"] == round(min(5000.0, got["rpm"] * 2 * chip("softwood", 6.0)))
    assert got["plunge"] == pytest.approx(got["feed"] / 3.0, abs=1.0)
    assert got["step_down"] == pytest.approx(0.5 * 6.0)
    assert got["stepover"] == pytest.approx(0.40)        # the fraction cam_job keeps
    assert got["stepover_finish"] == pytest.approx(0.10 * 6.0)
    assert got["why"]


def test_aluminium_feeds_slower_and_steps_down_less_than_softwood():
    wood = cam_tools.feeds_speeds(FLAT_6, "softwood")
    alu = cam_tools.feeds_speeds(FLAT_6, "aluminium")
    assert alu["feed"] < wood["feed"]
    assert alu["step_down"] < wood["step_down"]


def test_a_small_cutter_is_clamped_to_the_max_rpm():
    tiny = cam_tools.LibraryTool(id=2, name="1 mm", kind="flat", diameter=1.0, flutes=2)
    got = cam_tools.feeds_speeds(tiny, "softwood")        # the table alone wants 63000 rpm
    assert got["rpm"] == 24000
    assert got["feed"] <= 5000


def test_an_unknown_material_falls_back_to_softwood():
    got = cam_tools.feeds_speeds(FLAT_6, "unobtainium")
    assert got == cam_tools.feeds_speeds(FLAT_6, "softwood")


def test_a_ball_nose_steps_down_by_a_quarter_and_finishes_closer():
    ball = cam_tools.LibraryTool(id=3, name="6 mm ball", kind="ball", diameter=6.0, flutes=2)
    got = cam_tools.feeds_speeds(ball, "softwood")
    assert got["step_down"] == pytest.approx(0.25 * 6.0)
    assert got["stepover_finish"] == pytest.approx(0.08 * 6.0)


# ------------------------------------------------------------------ the library

def test_the_default_library_has_the_eight_common_cutters():
    library = cam_tools.default_library()
    assert len(library.tools) == 8
    assert [t.kind for t in library.tools] == ["flat", "flat", "flat", "flat",
                                               "ball", "ball", "vbit", "vbit"]
    assert len({t.id for t in library.tools}) == 8


def test_the_library_round_trips_through_its_dict():
    library = cam_tools.default_library()
    library.add(cam_tools.LibraryTool(name="Extra", kind="vbit", diameter=4.0, flutes=2,
                                      notes="fine engraving"))
    back = cam_tools.Library.from_dict(library.to_dict())
    assert back.to_dict() == library.to_dict()


def test_a_saved_library_round_trips_through_its_file(monkeypatch, tmp_path):
    monkeypatch.setenv("VOLURA_SETTINGS_FILE", str(tmp_path / "volura.ini"))
    library = cam_tools.default_library()
    library.remove(library.tools[0].id)
    assert library.save()
    assert os.path.exists(cam_tools.library_file())
    back = cam_tools.Library.load()
    assert back.note == ""
    assert [t.name for t in back.tools] == [t.name for t in library.tools]


def test_no_file_yet_is_the_default_library(monkeypatch, tmp_path):
    monkeypatch.setenv("VOLURA_SETTINGS_FILE", str(tmp_path / "volura.ini"))
    back = cam_tools.Library.load()
    assert len(back.tools) == 8 and back.note == ""


def test_a_corrupt_library_file_loads_the_defaults_with_a_note(monkeypatch, tmp_path):
    monkeypatch.setenv("VOLURA_SETTINGS_FILE", str(tmp_path / "volura.ini"))
    path = cam_tools.library_file()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("{ this is no JSON")
    back = cam_tools.Library.load()
    assert len(back.tools) == 8
    assert back.note                       # and it says so


def test_a_library_that_is_no_list_of_cutters_loads_the_defaults(monkeypatch, tmp_path):
    monkeypatch.setenv("VOLURA_SETTINGS_FILE", str(tmp_path / "volura.ini"))
    library = cam_tools.Library(tools=[])
    library.save()
    with open(cam_tools.library_file(), "w", encoding="utf-8") as fh:
        fh.write("[1, 2, 3]")
    back = cam_tools.Library.load()
    assert len(back.tools) == 8 and back.note


def test_add_update_remove_and_duplicate_keep_the_shelf_in_order():
    library = cam_tools.default_library()
    new = library.add(cam_tools.LibraryTool(name="New", kind="flat", diameter=2.0, flutes=2))
    assert new.id not in {t.id for t in library.tools[:-1]}
    library.update(new.id, diameter=2.5, notes="changed")
    assert library.tool(new.id).diameter == 2.5
    copy = library.duplicate(new.id)
    assert copy is not None and copy.id != new.id and copy.name != new.name
    assert library.remove(new.id)
    assert library.tool(new.id) is None and not library.remove(999)


# ------------------------------------------------------------------ the operation

def test_apply_to_operation_sets_the_numbers_and_marks_it_stale():
    job = cam_job.CamJob()
    tool = job.add_tool("6 mm", "flat", diameter=6.0, flutes=2)
    op = job.add_operation(cam_job.ROUGH_3D, tool.id)
    op.stale = False
    got = cam_tools.apply_to_operation(job, op.id, tool, "softwood")
    assert got is not None
    assert op.params["rpm"] == got["rpm"] and op.params["feed"] == got["feed"]
    assert op.params["plunge"] == got["plunge"] and op.params["step_down"] == got["step_down"]
    assert op.params["stepover"] == got["stepover"]
    assert op.stale


def test_apply_to_operation_follows_the_machine_and_the_kind_of_the_pass():
    job = cam_job.CamJob()
    tool = job.add_tool("6 mm", "flat", diameter=6.0, flutes=2)
    op = job.add_operation(cam_job.ROUGH_3D, tool.id)
    got = cam_tools.apply_to_operation(job, op.id, tool, "softwood",
                                       machine={"rpm_max": 8000, "feed_max": 1000})
    assert got["rpm"] <= 8000 and got["feed"] <= 1000
    finish = job.add_operation(cam_job.FINISH_3D, tool.id)
    cam_tools.apply_to_operation(job, finish.id, tool, "softwood")
    assert finish.params["stepover"] == got["stepover_finish"]
    mill = job.add_operation(cam_job.MILL_2D, tool.id)
    assert cam_tools.apply_to_operation(job, mill.id, tool, "softwood") is not None
    assert "rpm" not in mill.params                 # a 2.5D pass has no spindle number
    assert cam_tools.apply_to_operation(job, 999, tool, "softwood") is None