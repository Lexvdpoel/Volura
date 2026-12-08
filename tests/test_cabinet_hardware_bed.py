"""The corner protectors, the feet and the handle cups of a cabinet on the print bed.

`cabinet_hardware` gives the parts on their own; this file is about what the window does with
them: Draw > Speaker Cabinet… > Print hardware… asks how much hardware a cabinet gets,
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
from volura.settings import qsettings  # noqa: E402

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
def no_speaker_settings():
    """An empty speaker dialog, whatever a previous test left in the settings."""
    q = qsettings()
    old = {key: q.value(key) for key in q.allKeys() if key.startswith("speaker_")}
    for key in old:
        q.remove(key)
    q.sync()
    yield
    for key in list(q.allKeys()):
        if key.startswith("speaker_"):
            q.remove(key)
    for key, value in old.items():
        q.setValue(key, value)
    q.sync()


@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    # the window writes its bed size back to the settings when it closes; a test that shrinks
    # the bed to see what does not fit must not leave that bed to the next window of the run
    q = qsettings()
    stored = q.value("bed_size")
    w = MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()            # handle the deferred initial view now
    w.resize(900, 600)
    w.settings.bed_size = (400.0, 400.0, 400.0)   # room enough for eight corners and four feet
    yield w
    w.doc.dirty = False
    w.close()
    if stored is None:
        q.remove("bed_size")
    else:
        q.setValue("bed_size", stored)
    q.sync()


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

# ------------------------------------------------------------------ the handle cups


def test_eight_corners_four_feet_and_two_handle_cups_stand_on_the_bed(win):
    steps = len(win.doc.undo_stack)
    win.make_cabinet_hardware(dict(OPTIONS, cups=2))
    assert pump_until(lambda: len(win.doc.groups) == 3), "no hardware in the model"
    parts = bodies_of(win)
    assert len(parts) == 14, "the parts did not all come through"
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
    assert pump_until(
        lambda: win.hint.text() ==
        "8 corner protectors, 4 feet and 2 handle cups added."), win.hint.text()
    win.doc.undo()
    assert win.doc.groups == [], "one undo did not take the hardware away"


def test_the_handle_cups_carry_the_name_of_the_cabinet(win):
    win.make_cabinet_hardware(dict(OPTIONS, cups=2))
    assert pump_until(lambda: len(win.doc.groups) == 3), "no hardware in the model"
    names = sorted(g.name for g in win.doc.groups)
    assert names == ["Test cabinet corner protectors", "Test cabinet feet",
                     "Test cabinet handle cups"], names


def test_the_dialog_shows_the_hole_to_saw_and_keeps_its_values(no_speaker_settings):
    from volura import speaker_dialogs
    dlg = speaker_dialogs.CabinetHardwareDialog()
    try:
        # the defaults, and the hole they saw
        assert dlg.cups.value() == 2
        assert dlg.cup_w.value() == 120.0 and dlg.cup_h.value() == 80.0
        assert dlg.cup_d.value() == 40.0
        assert dlg.cup_note.text() == "Saw a hole of 127 x 87 mm for each handle"
        # the note follows the fields: it is the outer size of the cup plus one millimetre
        dlg.cup_w.setValue(100.0)
        dlg.cup_h.setValue(60.0)
        dlg.cup_d.setValue(30.0)
        assert dlg.cup_note.text() == "Saw a hole of 107 x 67 mm for each handle"
        dlg.wall.setValue(4.0)
        assert dlg.cup_note.text() == "Saw a hole of 109 x 69 mm for each handle"
        # the values go to the settings and come back from them
        dlg.cups.setValue(3)
        q = qsettings()
        for key, value in dlg.values().items():
            q.setValue(speaker_dialogs.SETTING + "hw_" + key, value)
        q.sync()
        o = speaker_dialogs.hardware_options()
        assert (o["cups"], o["cup_w"], o["cup_h"], o["cup_d"]) == (3.0, 100.0, 60.0, 30.0)
        again = speaker_dialogs.CabinetHardwareDialog()
        try:
            assert again.cups.value() == 3
            assert again.cup_w.value() == 100.0
            assert again.cup_h.value() == 60.0
            assert again.cup_d.value() == 30.0
            # the wall went to the settings as well, so the note follows it
            assert again.cup_note.text() == "Saw a hole of 109 x 69 mm for each handle"
        finally:
            again.deleteLater()
    finally:
        dlg.deleteLater()


# ------------------------------------------------------------------ the grille frame


def test_the_grille_group_persists(no_speaker_settings):
    from volura import speaker_dialogs
    dlg = speaker_dialogs.CabinetHardwareDialog()
    try:
        # the grille frame is off by default and its bars are 20 by 8 millimetres
        assert dlg.grille.isChecked() is False
        assert dlg.grille_bar.value() == 20.0
        assert dlg.grille_t.value() == 8.0
        dlg.grille.setChecked(True)
        dlg.grille_bar.setValue(30.0)
        dlg.grille_t.setValue(10.0)
        # the values go to the settings and come back from them
        q = qsettings()
        for key, value in dlg.values().items():
            q.setValue(speaker_dialogs.SETTING + "hw_" + key, value)
        q.sync()
        o = speaker_dialogs.hardware_options()
        assert o["grille"] == 1.0 and o["grille_bar"] == 30.0 and o["grille_t"] == 10.0
        again = speaker_dialogs.CabinetHardwareDialog()
        try:
            assert again.grille.isChecked()
            assert again.grille_bar.value() == 30.0
            assert again.grille_t.value() == 10.0
        finally:
            again.deleteLater()
    finally:
        dlg.deleteLater()


def test_corners_feet_handles_and_a_grille_frame_stand_on_the_bed(win):
    win.settings.bed_size = (600.0, 600.0, 600.0)   # room for the frame pieces as well
    steps = len(win.doc.undo_stack)
    win.make_cabinet_hardware(dict(OPTIONS, cups=2, grille=1, grille_w=300.0, grille_h=400.0,
                                   grille_bar=20.0, grille_t=8.0))
    assert pump_until(lambda: len(win.doc.groups) == 4), "no hardware in the model"
    parts = bodies_of(win)
    assert len(parts) == 8 + 4 + 2 + 4, "the parts did not all come through"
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
    names = sorted(g.name for g in win.doc.groups)
    assert names == ["Test cabinet corner protectors", "Test cabinet feet",
                     "Test cabinet grille frame", "Test cabinet handle cups"], names
    assert pump_until(
        lambda: win.hint.text() ==
        "8 corner protectors, 4 feet, 2 handle cups and 4 grille frame pieces added."), \
        win.hint.text()
    win.doc.undo()
    assert win.doc.groups == [], "one undo did not take the hardware away"


def test_a_frame_without_a_size_is_left_out(win):
    steps = len(win.doc.undo_stack)
    win.make_cabinet_hardware(dict(grille=1))
    QCoreApplication.processEvents()
    assert win.doc.groups == [], "something was added although the frame has no size"
    assert len(win.doc.undo_stack) == steps, "an undo step was made for nothing"
    assert pump_until(lambda: "no corner protectors or feet" in win.hint.text()), \
        win.hint.text()


def test_a_frame_of_pieces_that_do_not_fit_is_said(win):
    win.settings.bed_size = (10.0, 10.0, 10.0)     # the bars of 20 mm do not fit on it
    steps = len(win.doc.undo_stack)
    win.make_cabinet_hardware(dict(grille=1, grille_w=300.0, grille_h=400.0))
    assert pump_until(lambda: "did not fit" in win.hint.text()), win.hint.text()
    QCoreApplication.processEvents()
    assert win.doc.groups == [], "a part that does not fit was added anyway"
    assert len(win.doc.undo_stack) == steps, "an undo step was made for nothing"
