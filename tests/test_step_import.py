"""Reading STEP files (.step, .stp): the faces of the file turned into closed parts.

A STEP file describes its faces exactly, so it is read through OpenCASCADE (the `cascadio`
package) and comes in like any mesh file through `fileio.import_mesh_report`. These tests check
that what comes in is the solid of the file: its volume, its size, the right way up and in
millimetres, one part per body, and a clear word when the file or the reader is not there.

`tests/data/plate_with_hole.step` was written by OpenCASCADE itself: a plate of 30 x 20 x 10 mm
with a round hole of 10 mm through it - a real cylindrical face, not triangles.
"""
import math
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import manifold3d as mf  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from volura import fileio, mesh_formats, step  # noqa: E402

pytest.importorskip("cascadio")

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
PLATE = os.path.join(DATA, "plate_with_hole.step")


def bbox(m):
    return np.round(np.asarray(m.bounding_box(), dtype=float), 3)


def test_a_plate_with_a_round_hole_comes_in_closed_and_at_its_true_size():
    vols, notes = fileio.import_mesh_report(PLATE)
    assert len(vols) == 1 and notes == []
    m = vols[0].manifold
    assert m.status() == mf.Error.NoError
    exact = 30.0 * 20.0 * 10.0 - math.pi * 5.0 ** 2 * 10.0
    # the hole is a polygon inside the true circle, so a little more material stays
    assert exact < m.volume() < exact * 1.002
    assert list(bbox(m)) == pytest.approx([0, 0, 0, 30, 20, 10], abs=1e-3), \
        "millimetres, and the Z axis of the file stays up"


def test_the_hole_is_round_to_the_deflection():
    """The cylinder becomes triangles that stand at most STEP_DEFLECTION from the true face."""
    part = mesh_formats.read_mesh(PLATE).parts[0]
    v = np.asarray(part.verts, dtype=float)
    on_hole = np.abs(np.hypot(v[:, 0] - 15.0, v[:, 1] - 10.0) - 5.0) < 0.05
    assert on_hole.sum() >= 2 * 24, "the hole has enough corners to be a round hole"
    r = np.hypot(v[on_hole, 0] - 15.0, v[on_hole, 1] - 10.0)
    assert np.allclose(r, 5.0, atol=1e-6), "its corners lie on the true circle"


@pytest.mark.parametrize("ext", (".step", ".stp", ".STEP", ".STP"))
def test_both_extensions_and_any_case_are_step(tmp_path, ext):
    path = tmp_path / f"plate{ext}"
    path.write_bytes(open(PLATE, "rb").read())
    assert mesh_formats.is_mesh(path)
    (vol,), _ = fileio.import_mesh_report(path)
    assert vol.name == "plate"


def test_what_volura_writes_as_step_comes_back_the_same(tmp_path):
    box = mf.Manifold.cube((40.0, 30.0, 20.0)) - mf.Manifold.cylinder(30.0, 6.0, 6.0, 48).translate((20, 15, -5))
    path = tmp_path / "box.step"
    step.write_step(str(path), [("box", box)])
    (vol,), _ = fileio.import_mesh_report(path)
    assert vol.manifold.volume() == pytest.approx(box.volume(), rel=1e-6)
    assert list(bbox(vol.manifold)) == pytest.approx([0, 0, 0, 40, 30, 20], abs=1e-3)


def test_two_bodies_that_do_not_touch_are_two_parts(tmp_path):
    box = mf.Manifold.cube((10.0, 10.0, 10.0))
    ball = mf.Manifold.sphere(4.0, 32).translate((30.0, 5.0, 5.0))
    path = tmp_path / "two.step"
    step.write_step(str(path), [("pair", box + ball)])
    vols, _ = fileio.import_mesh_report(path)
    assert len(vols) == 2
    assert sorted(round(v.manifold.volume(), 1) for v in vols) == sorted(
        [round(ball.volume(), 1), 1000.0])
    assert len({v.name for v in vols}) == 2, "each body has a name of its own"


def test_a_file_that_is_no_step_is_said_in_words(tmp_path):
    path = tmp_path / "broken.step"
    path.write_text("this is not a STEP file\n")
    with pytest.raises(ValueError):
        fileio.import_mesh_report(path)


def test_without_the_reader_the_user_is_told(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "cascadio", None)       # import cascadio now fails
    with pytest.raises(ValueError, match="cascadio"):
        mesh_formats.read_mesh(PLATE)


def test_the_open_dialog_offers_step():
    from volura import app
    assert any("*.step" in f and "*.stp" in f for f in app.MESH_FILTERS)
    assert "*.step" in app.mesh_filter() and "*.stp" in app.mesh_filter()


def test_the_built_program_can_be_asked_whether_it_reads_step(tmp_path):
    """`--check-step` is how the build pipeline checks that the STEP reader came along."""
    from volura import startup
    assert startup.check_step([PLATE]) == 0
    broken = tmp_path / "broken.step"
    broken.write_text("no step\n")
    assert startup.check_step([str(broken)]) == 1
    assert startup.check_step([]) == 2
