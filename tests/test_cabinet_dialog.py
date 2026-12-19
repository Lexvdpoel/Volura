"""The cabinet from sheet material as a dialog and as its two ways out.

`volura.cabinet` makes the panels, the drawing, the solids and the cut list; these tests
are about what the window and the dialog do with them: the dialog builds with the sizes
of the settings and its cut list shows one row per panel and follows the fields; an
impossible size shows its reason and disables both buttons. "On Worksheet" puts the
panel outlines with their pocket and drill layers - every depth on a layer of its own -
on the worksheet in one undo step, and undo takes exactly that away. "Preview in 3D"
puts one group per panel into the model, centred on the bed, and the union of them is
the carcass of the width, depth and height of the Spec. The dialog remembers every
field in the settings.

The front is checked here too: a "Front" combo turns the fields of the front it chooses
on and the others off, the cut list follows it, and the 3D preview gives every door and
every drawer a group of its own.

Run with:  python -m pytest tests/test_cabinet_dialog.py
"""
import os
import sys
from dataclasses import replace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import manifold3d as mf  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import cabinet  # noqa: E402
from volura.settings import qsettings  # noqa: E402
from volura.sheet_dialogs import CabinetDialog  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

#: a carcass the tests build: the sizes of `cabinet.Spec`, as the dialog hands them on
CAB = dict(width=600.0, height=720.0, depth=560.0, t=18.0, back="inset", back_t=8.0,
           shelves=1, shelf_pins=True, plinth=0.0, joint="dowel", tool_d=6.0)


def front_height(n):
    """The height of one of `n` drawer fronts of the cabinet the tests build."""
    room = CAB["height"] - 2 * cabinet.DOOR_GAP
    return (room - (n - 1) * cabinet.FRONT_GAP) / n


@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()            # handle the deferred initial view now
    w.resize(900, 600)
    yield w
    w.doc.dirty = False
    w.close()


@pytest.fixture()
def fresh_settings():
    """The cabinet settings at their defaults, whatever a previous test stored."""
    q = qsettings()
    keys = [k for k in q.allKeys() if str(k).startswith("cabinet_")]
    old = {k: q.value(k) for k in keys}
    for k in keys:
        q.remove(k)
    q.sync()
    yield
    for k in list(q.allKeys()):
        if str(k).startswith("cabinet_"):
            q.remove(str(k))
    for k, value in old.items():
        q.setValue(k, value)
    q.sync()


def dialog(win):
    """A CabinetDialog that closes itself, so the tests can look inside it."""
    dlg = CabinetDialog(win)
    return dlg


# ------------------------------------------------------------------ the dialog

def test_the_dialog_builds_with_the_sizes_of_the_settings(win, fresh_settings):
    s = win.settings
    dlg = dialog(win)
    o = dlg.options()
    assert (o["width"], o["height"], o["depth"], o["t"]) == \
           (s.cabinet_width, s.cabinet_height, s.cabinet_depth, s.cabinet_t)
    assert (o["back"], o["back_t"], o["shelves"]) == (s.cabinet_back, s.cabinet_back_t,
                                                      s.cabinet_shelves)
    assert (o["shelf_pins"], o["plinth"], o["joint"], o["tool_d"]) == \
           (s.cabinet_shelf_pins, s.cabinet_plinth, s.cabinet_joint, s.cabinet_tool_d)
    assert (o["front"], o["doors"], o["drawers"]) == (s.cabinet_front, s.cabinet_doors or 2,
                                                      s.cabinet_drawers)
    assert (o["front_t"], o["drawer_t"]) == (s.cabinet_front_t, s.cabinet_drawer_t)
    assert o["mode"] == CabinetDialog.SHEET
    assert dlg.to_sheet.isEnabled() and dlg.to_model.isEnabled()
    assert dlg.cuts.rowCount() == len(cabinet.cut_list(dlg.spec()))


def test_switching_the_front_turns_on_its_own_fields(win, fresh_settings):
    dlg = dialog(win)
    assert not dlg.doors.isEnabled() and not dlg.drawers.isEnabled()
    assert not dlg.front_t.isEnabled() and not dlg.drawer_t.isEnabled()
    assert dlg.shelves.isEnabled() and dlg.pins.isEnabled()
    dlg.front.setCurrentIndex(dlg.front.findData("doors"))
    assert dlg.doors.isEnabled() and dlg.front_t.isEnabled()
    assert not dlg.drawers.isEnabled() and not dlg.drawer_t.isEnabled()
    assert "cup hinges" in dlg.info.text()
    dlg.front.setCurrentIndex(dlg.front.findData("drawers"))
    assert dlg.drawers.isEnabled() and dlg.drawer_t.isEnabled() and dlg.front_t.isEnabled()
    assert not dlg.doors.isEnabled()
    assert not dlg.shelves.isEnabled() and not dlg.pins.isEnabled()
    runner = cabinet.runner_length(dlg.spec())
    assert f"{runner:g} mm" in dlg.info.text(), dlg.info.text()
    assert "left out" in dlg.info.text()
    dlg.front.setCurrentIndex(dlg.front.findData("none"))
    assert not dlg.doors.isEnabled() and not dlg.drawers.isEnabled()
    assert not dlg.front_t.isEnabled() and not dlg.drawer_t.isEnabled()
    assert dlg.shelves.isEnabled() and dlg.pins.isEnabled()
    assert dlg.cuts.rowCount() == len(cabinet.cut_list(dlg.spec()))


def test_the_front_fields_reach_the_cut_list(win, fresh_settings):
    dlg = dialog(win)
    dlg.front.setCurrentIndex(dlg.front.findData("doors"))
    dlg.doors.setValue(1)
    dlg.front_t.setValue(12.0)
    spec = dlg.spec()
    assert (spec.front, spec.doors, spec.front_t) == ("doors", 1, 12.0)
    names = [dlg.cuts.item(r, 0).text() for r in range(dlg.cuts.rowCount())]
    assert names == [cabinet.panel_label(r["name"]) for r in cabinet.cut_list(spec)]
    assert "door 1" in names
    dlg.front.setCurrentIndex(dlg.front.findData("drawers"))
    dlg.drawers.setValue(2)
    assert dlg.cuts.rowCount() == len(cabinet.cut_list(dlg.spec()))
    names = [dlg.cuts.item(r, 0).text() for r in range(dlg.cuts.rowCount())]
    assert "drawer front 2" in names and "drawer 2 side left" in names
    assert not [n for n in names if n.startswith("shelf")]


def test_the_cut_list_follows_the_fields(win, fresh_settings):
    dlg = dialog(win)
    spec = dlg.spec()
    assert dlg.cuts.rowCount() == len(cabinet.cut_list(spec))
    names = [dlg.cuts.item(r, 0).text() for r in range(dlg.cuts.rowCount())]
    assert "back panel" in names and "left side" in names
    dlg.shelves.setValue(3)
    want = cabinet.cut_list(replace(spec, shelves=3))
    assert dlg.cuts.rowCount() == len(want), "the cut list did not follow the shelves"
    names = [dlg.cuts.item(r, 0).text() for r in range(dlg.cuts.rowCount())]
    assert "shelf 3" in names, names


def test_an_impossible_size_says_why_and_disables_both_buttons(win, fresh_settings):
    dlg = dialog(win)
    dlg.w.setValue(20.0)                    # narrower than twice the material thickness
    assert dlg.info.text() == \
        "The cabinet is narrower than twice the material thickness."
    assert not dlg.to_sheet.isEnabled() and not dlg.to_model.isEnabled()
    assert dlg.cuts.rowCount() == 0
    dlg.w.setValue(600.0)
    assert dlg.to_sheet.isEnabled() and dlg.to_model.isEnabled()
    assert dlg.cuts.rowCount() == len(cabinet.cut_list(dlg.spec()))


def test_the_copy_button_puts_the_cut_list_on_the_clipboard(win, fresh_settings):
    QApplication.clipboard().setText("")
    dlg = dialog(win)
    dlg._copy_cuts()
    text = QApplication.clipboard().text()
    lines = text.split("\n")
    assert len(lines) == dlg.cuts.rowCount() + 1, "a header and one line per panel"
    assert all("\t" in line for line in lines)
    assert dlg.copy_note.text() == "the cut list is on the clipboard"


# ------------------------------------------------------------------ on worksheet

def layers_of(sheet, op):
    """The layers of a worksheet with an operation, each with its depth."""
    return {name: float(sheet.layers[name].params.get("depth", 0.0))
            for name, lay in sheet.layers.items() if lay.op == op}


def test_on_worksheet_adds_the_panels_and_their_layers_in_one_undo_step(win, fresh_settings):
    sheet = win.doc.sheet
    sheet.sheet_w = sheet.sheet_h = None
    spec = cabinet.Spec(**CAB)
    paths, layers, steps = len(sheet.paths), list(sheet.layers), len(win.doc.undo_stack)
    added = win.make_cabinet_sheet(dict(CAB, mode="sheet"))
    assert added, "nothing on the worksheet"
    assert len(win.doc.undo_stack) == steps + 1, "not one undo step"
    assert len({int(p.src) for p in added}) == len(cabinet.cabinet_panels(spec))
    pockets = layers_of(sheet, "pocket")
    assert pockets, "no pocket layer for the rabbets"
    assert any(depth == pytest.approx(cabinet.RABBET) for depth in pockets.values())
    drills = layers_of(sheet, "drill")
    assert any(depth == pytest.approx(cabinet.PIN_DEPTH) for depth in drills.values())
    assert any(depth == pytest.approx(cabinet.DOWEL_DEPTH) for depth in drills.values())
    cuts = layers_of(sheet, "mill_outside")
    assert any(depth == pytest.approx(CAB["t"] + cabinet.THROUGH) for depth in cuts.values()), \
        "the outlines are not cut clean through their sheet"
    win.doc.undo()
    assert len(sheet.paths) == paths, "the undo left paths behind"
    assert list(sheet.layers) == layers, "the undo left layers behind"
    assert len(win.doc.undo_stack) == steps


def test_on_worksheet_lies_on_the_sheet_when_it_has_a_size(win, fresh_settings):
    sheet = win.doc.sheet
    sheet.sheet_w, sheet.sheet_h = 1200.0, 900.0
    options = dict(CAB, width=400.0, height=500.0, depth=300.0, t=12.0, back_t=3.0, shelves=0)
    added = win.make_cabinet_sheet(dict(options, mode="sheet"))
    assert added, "nothing on the worksheet"
    assert sheet.sheet_count == 1, "a small cabinet does not need a second sheet"
    pts = np.vstack([np.asarray(p.pts, dtype=float) for p in added])
    assert float(pts[:, 0].min()) >= 0.0 and float(pts[:, 1].min()) >= 0.0
    assert float(pts[:, 0].max()) <= 1200.0 + 1e-9, "a panel hangs off the sheet"
    assert float(pts[:, 1].max()) <= 900.0 + 1e-9, "a panel hangs off the sheet"


def test_an_impossible_cabinet_leaves_no_undo_step(win, fresh_settings):
    sheet = win.doc.sheet
    paths, steps = len(sheet.paths), len(win.doc.undo_stack)
    assert win.make_cabinet_sheet(dict(CAB, mode="sheet", depth=50.0)) is None
    assert len(sheet.paths) == paths and len(win.doc.undo_stack) == steps
    assert win.hint.text() == "The depth of a cabinet must be at least 100 mm."


# ------------------------------------------------------------------ preview in 3D

def test_preview_in_3d_puts_every_panel_in_the_model_in_one_undo_step(win, fresh_settings):
    spec = cabinet.Spec(**CAB)
    steps = len(win.doc.undo_stack)
    groups = win.make_cabinet_model(dict(CAB, mode="model"))
    assert groups and len(groups) == len(cabinet.cabinet_solids(spec))
    assert len(win.doc.undo_stack) == steps + 1, "not one undo step"
    names = {g.name for g in groups}
    assert "Cabinet - left side" in names and "Cabinet - right side" in names
    assert "Cabinet - top panel" in names and "Cabinet - bottom panel" in names
    assert "Cabinet - shelf 1" in names and "Cabinet - back panel" in names
    union = mf.Manifold.batch_boolean([g.ents.to_manifold() for g in groups], mf.OpType.Add)
    x0, y0, z0, x1, y1, z1 = union.bounding_box()
    assert (x1 - x0) == pytest.approx(CAB["width"], abs=1e-6)
    assert (y1 - y0) == pytest.approx(CAB["depth"], abs=1e-6)
    assert (z1 - z0) == pytest.approx(CAB["height"], abs=1e-6)
    bx, by, _bz = win.settings.bed_size
    assert 0.5 * (x0 + x1) == pytest.approx(bx / 2.0, abs=1e-6), "not centred on the bed"
    assert 0.5 * (y0 + y1) == pytest.approx(by / 2.0, abs=1e-6), "not centred on the bed"
    win.doc.undo()
    assert win.doc.groups == [], "one undo did not take the cabinet away"


def test_the_preview_of_doors_and_drawers_puts_every_door_and_drawer_in_its_own_group(win,
                                                                                     fresh_settings):
    steps = len(win.doc.undo_stack)
    doors = win.make_cabinet_model(dict(CAB, front="doors", mode="model"))
    assert len(win.doc.undo_stack) == steps + 1, "not one undo step"
    names = {g.name for g in doors}
    assert "Cabinet - door 1" in names and "Cabinet - door 2" in names
    assert len(doors) == len(cabinet.cabinet_panels(cabinet.Spec(**CAB, front="doors")))
    # a door stands in front of the carcass and is as wide as two overlay doors leave
    door = [g for g in doors if g.name == "Cabinet - door 1"][0]
    x0, y0, _z0, x1, y1, _z1 = door.ents.to_manifold().bounding_box()
    assert (x1 - x0) == pytest.approx((CAB["width"] - 2 * cabinet.DOOR_GAP - cabinet.FRONT_GAP)
                                      / 2.0, abs=1e-6)
    assert (y1 - y0) == pytest.approx(CAB["t"], abs=1e-6)      # front_t 0 takes the panel
    # and it is the front of the cabinet, in front of everything else
    front = min(g.ents.to_manifold().bounding_box()[1] for g in doors)
    assert y0 == pytest.approx(front, abs=1e-6)
    win.doc.undo()
    assert win.doc.groups == []

    drawers = win.make_cabinet_model(dict(CAB, front="drawers", mode="model"))
    names = {g.name for g in drawers}
    assert names == {"Cabinet - left side", "Cabinet - right side", "Cabinet - top panel",
                     "Cabinet - bottom panel", "Cabinet - back panel", "Cabinet - drawer 1",
                     "Cabinet - drawer 2", "Cabinet - drawer 3"}
    assert len(drawers) == 8, "three drawers and five panels of the carcass"
    box = [g for g in drawers if g.name == "Cabinet - drawer 2"][0]
    x0, y0, z0, x1, y1, z1 = box.ents.to_manifold().bounding_box()
    runner = cabinet.runner_length(cabinet.Spec(**CAB, front="drawers"))
    # the drawer reaches from its front, in front of the carcass, to the back of its box
    assert (y1 - y0) == pytest.approx(runner + CAB["t"], abs=1e-6)
    assert (x1 - x0) == pytest.approx(CAB["width"] - 2 * cabinet.DOOR_GAP, abs=1e-6)
    assert (z1 - z0) == pytest.approx(front_height(3), abs=1e-6)   # the front, not the box
    win.doc.undo()
    assert win.doc.groups == [], "one undo did not take the drawers away"


# ------------------------------------------------------------------ the settings

def test_every_field_round_trips_through_the_settings(win, fresh_settings):
    s = win.settings
    s.cabinet_width, s.cabinet_height, s.cabinet_depth = 400.0, 500.0, 300.0
    s.cabinet_t, s.cabinet_back, s.cabinet_back_t = 12.0, "none", 3.0
    s.cabinet_shelves, s.cabinet_shelf_pins = 4, False
    s.cabinet_plinth, s.cabinet_joint, s.cabinet_tool_d = 100.0, "screw", 8.0
    s.cabinet_front, s.cabinet_doors, s.cabinet_drawers = "doors", 1, 4
    s.cabinet_front_t, s.cabinet_drawer_t = 15.0, 9.0
    s.save()
    again = app_module.Settings()
    assert (again.cabinet_width, again.cabinet_height, again.cabinet_depth) == \
           (400.0, 500.0, 300.0)
    assert (again.cabinet_t, again.cabinet_back, again.cabinet_back_t) == (12.0, "none", 3.0)
    assert (again.cabinet_shelves, again.cabinet_shelf_pins) == (4, False)
    assert (again.cabinet_plinth, again.cabinet_joint, again.cabinet_tool_d) == \
           (100.0, "screw", 8.0)
    assert (again.cabinet_front, again.cabinet_doors, again.cabinet_drawers) == \
           ("doors", 1, 4)
    assert (again.cabinet_front_t, again.cabinet_drawer_t) == (15.0, 9.0)
    dlg = CabinetDialog(win)
    assert dlg.options()["shelves"] == 4 and dlg.options()["joint"] == "screw"
    assert (dlg.options()["front"], dlg.options()["doors"], dlg.options()["drawers"]) == \
           ("doors", 1, 4)
    assert (dlg.options()["front_t"], dlg.options()["drawer_t"]) == (15.0, 9.0)
    assert dlg.doors.isEnabled() and dlg.front_t.isEnabled()
    assert not dlg.drawers.isEnabled() and not dlg.drawer_t.isEnabled()


def test_a_stored_front_out_of_range_falls_back(win, fresh_settings):
    q = qsettings()
    q.setValue("cabinet_front", "sliding")         # no such front
    q.setValue("cabinet_doors", 7)                 # more doors than a cabinet may have
    q.setValue("cabinet_drawers", 0)               # no drawers at all
    q.setValue("cabinet_drawer_t", 2.0)            # thinner than any sheet may be
    q.sync()
    s = app_module.Settings()
    assert s.cabinet_front == "none"
    assert s.cabinet_doors == 2 and s.cabinet_drawers == 1
    assert s.cabinet_drawer_t == cabinet.MIN_THICKNESS


def test_a_stored_size_out_of_range_falls_back(win, fresh_settings):
    q = qsettings()
    q.setValue("cabinet_t", 2.0)                 # thinner than any sheet may be
    q.setValue("cabinet_shelves", 99)            # more shelves than a cabinet may have
    q.sync()
    s = app_module.Settings()
    assert s.cabinet_t == cabinet.MIN_THICKNESS
    assert s.cabinet_shelves == cabinet.MAX_SHELVES