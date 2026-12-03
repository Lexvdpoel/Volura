"""A print-in-place hinge between two faces of two parts.

`hinge_on_faces_dialog()` reads two selected faces, finds the hinge line and puts the two halves of
a loose hinge into the parts they belong to. These tests check what the window has to promise: it
asks for two faces of two different visible unlocked parts, it shows the two halves as one ghost
over the model, it says when the faces lie in one plane, and it refuses a hinge that cannot print. When it
works, the two original groups stay two groups: one undo takes the hinge out of both again.

Run with:  python -m pytest tests/test_hinge_on_faces.py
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
from PySide6.QtWidgets import QApplication, QDialog, QDialogButtonBox  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import collisions, ops  # noqa: E402
from volura.part_dialogs import HingeOnFacesDialog  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

LOCKED = "This group is locked."
SELECT_TWO = "Select two faces of two parts to hinge together."
SIDE = 20.0
SMALL = 5.0

SETTINGS = {
    "hinge_length": 20.0,
    "hinge_width": 10.0,
    "hinge_thickness": 2.0,
    "hinge_knuckles": 5,
    "hinge_clearance": 0.3,
    "hinge_pin_d": 3.0,
    "hinge_face_offset": 0.0,
    "hinge_face_count": 1,
}


def pump_until(predicate, timeout_ms=20000):
    """Spin the event loop until `predicate()` holds or the time is up; returns its value."""
    deadline = time.monotonic() + timeout_ms / 1000.0
    while not predicate() and time.monotonic() < deadline:
        _app.processEvents()
        time.sleep(0.005)
    return predicate()


@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    for name, value in SETTINGS.items():
        setattr(w.settings, name, value)
    w.settings.save()
    w.doc.dirty = False
    QCoreApplication.processEvents()
    w.resize(900, 600)
    yield w
    w.doc.dirty = False
    w.close()


def cube(side):
    return mf.Manifold.cube([side, side, side])


def box(doc, at, name, side=SIDE):
    return ops.group_from_manifold(doc, cube(side).translate(at), "#d9d9d9", name)


def face_at(g, normal, at):
    """The id of the flat face of `g` with normal `normal` and centre `at`."""
    n = np.asarray(normal, dtype=float)
    target = np.asarray(at, dtype=float)
    for fid, face in g.ents.F.items():
        if not np.allclose(np.asarray(face.normal, dtype=float), n, atol=1e-6):
            continue
        loops = g.ents.face_points(fid)
        pts = np.vstack([np.asarray(loop, dtype=float).reshape(-1, 3) for loop in loops
                         if len(loop)])
        if pts.size and np.allclose(pts.mean(axis=0), target, atol=1e-6):
            return fid
    raise AssertionError(f"no face pointing along {normal} centred at {at}")


def select_faces(win, items):
    win.doc.set_selection([("f", gid, fid) for gid, fid in items])
    win.doc.notify()


def volume(g):
    m = g.ents.to_manifold()
    assert m.status() == mf.Error.NoError and not m.is_empty(), f"{g.name} is not closed"
    return float(m.volume())


def side_by_side(win, side=SIDE, gap=2.0, names=("Left part", "Right part")):
    """Two closed boxes whose tops make one flat seam, and the two top faces."""
    mid = 0.5 * side
    ga = box(win.doc, (0.0, 0.0, 0.0), names[0], side)
    gb = box(win.doc, (side + gap, 0.0, 0.0), names[1], side)
    fa = face_at(ga, (0.0, 0.0, 1.0), (mid, mid, side))
    fb = face_at(gb, (0.0, 0.0, 1.0), (side + gap + mid, mid, side))
    select_faces(win, [(ga.id, fa), (gb.id, fb)])
    return ga, fa, gb, fb


# ------------------------------------------------------------------ the command

def close_dialog(monkeypatch):
    opened = []

    def close(dlg):
        opened.append(dlg)
        dlg.close()
        return QDialog.Rejected

    monkeypatch.setattr(QDialog, "exec", close)
    return opened


def assert_asks_for_two_faces(dlg):
    assert isinstance(dlg, HingeOnFacesDialog)
    assert dlg.info.text() == SELECT_TWO, dlg.info.text()
    assert not dlg.bb.button(QDialogButtonBox.Ok).isEnabled()


def test_nothing_is_done_without_two_faces(win, monkeypatch):
    opened = close_dialog(monkeypatch)
    assert not win.doc.groups
    win.a_hinge_on_faces.trigger()
    assert win.hint.text() == SELECT_TWO
    assert_asks_for_two_faces(opened[-1])

    box(win.doc, (0.0, 0.0, 0.0), "One part")
    assert len(win.doc.groups) == 1
    win.doc.set_selection([])
    win.doc.notify()
    win.a_hinge_on_faces.trigger()
    assert win.hint.text() == SELECT_TWO
    assert_asks_for_two_faces(opened[-1])
    assert len(win.doc.groups) == 1


def test_one_part_and_a_hidden_part_are_not_two_parts(win, monkeypatch):
    opened = close_dialog(monkeypatch)
    g = box(win.doc, (0.0, 0.0, 0.0), "One part")
    mid = 0.5 * SIDE
    select_faces(win, [(g.id, face_at(g, (0.0, 0.0, 1.0), (mid, mid, SIDE))),
                       (g.id, face_at(g, (0.0, -1.0, 0.0), (mid, 0.0, mid)))])
    win.a_hinge_on_faces.trigger()
    assert win.hint.text() == SELECT_TWO
    assert_asks_for_two_faces(opened[-1])

    ga, _fa, gb, _fb = side_by_side(win)
    for group in (ga, gb):
        group.visible = False
    win.doc.notify()
    win.a_hinge_on_faces.trigger()
    assert win.hint.text() == SELECT_TWO
    assert_asks_for_two_faces(opened[-1])


def test_a_locked_part_stays_locked(win):
    ga, _fa, gb, _fb = side_by_side(win)
    gb.locked = True
    win.a_hinge_on_faces.trigger()
    assert win.hint.text() == LOCKED
    assert len(win.doc.groups) == 2
    assert win.doc.undo_stack == []


# ------------------------------------------------------------------ the dialog

def test_the_dialog_without_a_pair_of_faces_keeps_ok_off(win):
    dlg = HingeOnFacesDialog(win)
    try:
        assert win.view.overlay_solid is None
        assert_asks_for_two_faces(dlg)
    finally:
        dlg.close()


def test_the_dialog_shows_the_two_halves_and_warns_about_flat_faces(win):
    _ga, _fa, _gb, _fb = side_by_side(win)
    target = win._hinge_on_faces_target()
    assert target is not None
    dlg = HingeOnFacesDialog(win, target[4])
    try:
        assert win.view.overlay_solid is not None, "the model shows no ghost"
        assert "one plane" in dlg.info.text(), dlg.info.text()
        assert dlg.bb.button(QDialogButtonBox.Ok).isEnabled()
    finally:
        dlg.close()
    assert win.view.overlay_solid is None, "the ghost stayed after the dialog"


def test_the_dialog_says_the_angle_and_when_the_axis_stands_up(win):
    """The angle between the two faces is always said. Two front faces side by side put the pin
    upright, and knuckles only print round with the pin flat on the bed: the dialog says so."""
    side_by_side(win)
    dlg = HingeOnFacesDialog(win, win._hinge_on_faces_target()[4])
    try:
        assert "Angle between the faces: 180°" in dlg.info.text(), dlg.info.text()
        assert "flat on the bed" not in dlg.info.text(), "a lying pin needs no advice"
    finally:
        dlg.close()
    ga = box(win.doc, (100.0, 0.0, 0.0), "Front A")
    gb = box(win.doc, (100.0 + SIDE + 2.0, 0.0, 0.0), "Front B")
    mid = 0.5 * SIDE
    fa = face_at(ga, (0.0, -1.0, 0.0), (100.0 + mid, 0.0, mid))
    fb = face_at(gb, (0.0, -1.0, 0.0), (100.0 + SIDE + 2.0 + mid, 0.0, mid))
    select_faces(win, [(ga.id, fa), (gb.id, fb)])
    dlg = HingeOnFacesDialog(win, win._hinge_on_faces_target()[4])
    try:
        assert "Print with the hinge axis flat on the bed" in dlg.info.text(), dlg.info.text()
    finally:
        dlg.close()


def test_the_dialog_refuses_a_seam_that_is_too_short(win):
    ga, _fa, gb, _fb = side_by_side(win, side=SMALL)
    target = win._hinge_on_faces_target()
    assert target is not None
    dlg = HingeOnFacesDialog(win, target[4])
    try:
        assert not dlg.bb.button(QDialogButtonBox.Ok).isEnabled()
        assert "overlap enough" in dlg.info.text(), dlg.info.text()
        assert win.view.overlay_solid is None, "a hinge that cannot print is not shown"
    finally:
        dlg.close()


# ------------------------------------------------------------------ the placed hinge

def test_the_hinge_is_put_into_the_two_parts_it_was_selected_on(win, monkeypatch):
    seen = {}

    def accept(dlg):
        assert isinstance(dlg, HingeOnFacesDialog)
        seen["start"] = (round(dlg.length.value(), 2), round(dlg.offset.value(), 2),
                         int(dlg.count.value()))
        dlg.length.setValue(20.0)
        dlg.width.setValue(10.0)
        dlg.thickness.setValue(2.0)
        dlg.knuckles.setValue(5)
        dlg.clearance.setValue(0.3)
        dlg.pin_d.setValue(3.0)
        dlg.offset.setValue(0.0)
        dlg.count.setValue(1)
        return QDialog.Accepted

    monkeypatch.setattr(QDialog, "exec", accept)
    ga, _fa, gb, _fb = side_by_side(win, names=("Box A", "Box B"))
    before = {ga.id: volume(ga), gb.id: volume(gb)}
    ids = [g.id for g in win.doc.groups]

    assert win.hinge_on_faces_dialog() is True
    assert pump_until(lambda: "Hinge placed between" in win.hint.text()), win.hint.text()
    assert [g.id for g in win.doc.groups] == ids, "hinging made a new group or lost one"
    assert {g.name for g in win.doc.groups} == {"Box A", "Box B"}
    assert [g.id for g in win.doc.selected_groups()] == [ga.id, gb.id]

    after = {g.id: volume(g) for g in win.doc.groups}
    assert all(after[gid] > before[gid] for gid in before), "no hinge material was added"
    overlap = mf.Manifold.batch_boolean([ga.ents.to_manifold(), gb.ents.to_manifold()],
                                        mf.OpType.Intersect).volume()
    assert overlap <= collisions.MIN_VOLUME, "the two parts stand in one another"
    assert "one plane" in win.hint.text(), win.hint.text()

    assert seen["start"] == (20.0, 0.0, 1)
    expected = (20.0, 10.0, 2.0, 5, 0.3, 3.0, 0.0, 1)
    got = (win.settings.hinge_length, win.settings.hinge_width, win.settings.hinge_thickness,
           win.settings.hinge_knuckles, win.settings.hinge_clearance, win.settings.hinge_pin_d,
           win.settings.hinge_face_offset, win.settings.hinge_face_count)
    assert got == pytest.approx(expected, abs=1e-6)
    s = app_module.Settings()
    assert (s.hinge_length, s.hinge_width, s.hinge_thickness, s.hinge_knuckles,
            s.hinge_clearance, s.hinge_pin_d, s.hinge_face_offset, s.hinge_face_count) == \
        pytest.approx(expected, abs=1e-6)

    win.doc.undo()
    assert {g.id: volume(g) for g in win.doc.groups} == pytest.approx(before)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
