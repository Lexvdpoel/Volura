"""The corner protectors and the feet of a cabinet on the print bed.

`cabinet_hardware` gives the two parts on their own; this file is about what the window does
with them: Draw > Speaker Cabinet… > Print hardware… asks how much hardware a cabinet gets,
and `make_cabinet_hardware` builds the parts in the background and lays them out on the free
bed, 10 mm to the right of what is in the model, 5 mm apart, wrapping into a new row when the
bed width is reached, each standing on `z = 0`. The parts that fit come in as one group per
part kind inside one checkpoint, so one undo takes all of them away again; parts that do not
fit are left out and the status says so.

Run with:  python -m pytest tests/test_cabinet_hardware_bed.py
"""
import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import manifold3d as mf  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

import volura.app as app_module  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

OPTIONS = dict(corners=8, edge=40.0, wall=3.0, feet=4, foot_d=40.0, foot_h=12.0,
               name="Test cabinet")


def pump_until(predicate, timeout_ms=15000):
    """Spin the event loop until `predicate()` holds or the time is up; returns its value."""
    deadline = time.monotonic() + timeout_ms / 1000.0
    while not predicate() and time.monotonic() < deadline:
        _app.processEvents()
        time.sleep(0.005)
    return predicate()


def bodies_of(win):
    """Every body of every group, each with its bounding box as (low, high)."""
    out = []
    for g in win.doc.groups:
        m = g.ents.to_manifold()
        assert m.status() == mf.Error.NoError, "a group is not a valid volume"
        for part in m.decompose():
            b = np.asarray(part.bounding_box(), dtype=float)
            out.append((part, b[:3], b[3:]))
    return out


def boxes_overlap(a_lo, a_hi, b_lo, b_hi, tol=1e-6):
    """Two bounding boxes share more than a hair of area in plan."""
    return (min(a_hi[0], b_hi[0]) - max(a_lo[0], b_lo[0]) > tol and
            min(a_hi[1], b_hi[1]) - max(a_lo[1], b_lo[1]) > tol)


@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()            # handle the deferred initial view now
    w.resize(900, 600)
    w.settings.bed_size = (400.0, 400.0, 400.0)   # room enough for eight corners and four feet
    yield w
    w.doc.dirty = False
    w.close()


# ------------------------------------------------------------------ on the bed

def test_eight_corners_and_four_feet_stand_on_the_bed(win):
    steps = len(win.doc.undo_stack)
    win.make_cabinet_hardware(OPTIONS)
    assert pump_until(lambda: len(win.doc.groups) == 2), "no hardware in the model"
    parts = bodies_of(win)
    assert len(parts) == 12, "the parts did not all come through"
    bx, by, _bz = win.settings.bed_size
    for _part, lo, hi in parts:
        assert lo[2] == pytest.approx(0.0, abs=1e-6), "a part does not stand on the bed"
        assert lo[0] >= -1e-6 and hi[0] <= bx + 1e-6, "a part hangs over the bed in x"
        assert lo[1] >= -1e-6 and hi[1] <= by + 1e-6, "a part hangs over the bed in y"
    for i in range(len(parts)):
        for j in range(i + 1, len(parts)):
            a, b = parts[i], parts[j]
            assert not boxes_overlap(a[1], a[2], b[1], b[2]), \
                "two parts stand in one another"
    assert len(win.doc.undo_stack) == steps + 1, "the hardware is not one undo step"
    assert pump_until(lambda: win.hint.text() == "8 corner protectors and 4 feet added."), \
        win.hint.text()
    win.doc.undo()
    assert win.doc.groups == [], "one undo did not take the hardware away"


def test_the_groups_carry_the_name_of_the_cabinet(win):
    win.make_cabinet_hardware(OPTIONS)
    assert pump_until(lambda: len(win.doc.groups) == 2), "no hardware in the model"
    names = sorted(g.name for g in win.doc.groups)
    assert names == ["Test cabinet corner protectors", "Test cabinet feet"], names


def test_a_single_part_says_so_in_the_singular(win):
    win.make_cabinet_hardware(dict(OPTIONS, corners=1, feet=0))
    assert pump_until(lambda: len(win.doc.groups) == 1), "no corner protector in the model"
    assert len(bodies_of(win)) == 1
    assert pump_until(lambda: win.hint.text() == "1 corner protector added."), win.hint.text()


def test_no_hardware_at_all_says_so(win):
    steps = len(win.doc.undo_stack)
    win.make_cabinet_hardware(dict(OPTIONS, corners=0, feet=0))
    QCoreApplication.processEvents()
    assert win.doc.groups == [], "something was added although nothing was asked for"
    assert len(win.doc.undo_stack) == steps, "an undo step was made for nothing"
    assert pump_until(lambda: "no corner protectors or feet" in win.hint.text()), \
        win.hint.text()


def test_parts_that_do_not_fit_are_said_and_the_rest_left_out(win):
    win.settings.bed_size = (30.0, 30.0, 30.0)      # a corner of 43 mm and a foot of 40 mm
    steps = len(win.doc.undo_stack)                 # do not fit on a bed of 30 mm
    win.make_cabinet_hardware(OPTIONS)
    assert pump_until(lambda: "did not fit" in win.hint.text()), win.hint.text()
    QCoreApplication.processEvents()
    assert win.doc.groups == [], "a part that does not fit was added anyway"
    assert len(win.doc.undo_stack) == steps, "an undo step was made for nothing"


def test_what_fits_on_a_small_bed_comes_and_the_rest_is_said(win):
    win.settings.bed_size = (100.0, 100.0, 100.0)   # four corners fit, the rest does not
    win.make_cabinet_hardware(dict(OPTIONS, corners=8, feet=0))
    assert pump_until(lambda: len(win.doc.groups) == 1), "no corner protector in the model"
    parts = bodies_of(win)
    assert 0 < len(parts) < 8, "the bed took more or fewer corners than it has room for"
    bx, by, _bz = win.settings.bed_size
    for _part, lo, hi in parts:
        assert lo[2] == pytest.approx(0.0, abs=1e-6)
        assert hi[0] <= bx + 1e-6 and hi[1] <= by + 1e-6
    assert pump_until(lambda: "did not fit" in win.hint.text()), win.hint.text()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))