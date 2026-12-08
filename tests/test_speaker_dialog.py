"""The "Speaker Cabinet…" dialog and the panels it puts in the window.

``speaker_box`` is tested on its own; this file is about the things that can only go wrong
where the dialog, the settings and the document meet. The choices of the dialog come back
without letting one test depend on another: every speaker test starts from empty ``speaker_``
settings and puts them back afterwards. The dialog also has edges that are easy to miss: a
sealed cabinet has no port curve, a name that disappeared falls back to the default driver,
broken driver JSON gives no driver instead of an exception, and a cabinet that cannot be
built must disable the two way-out buttons rather than crash.

The worksheet and model commands are checked too. One command is one undo step, the panels
either stay side by side or are arranged on the sheet - every hole and every label with the
panel it belongs to, and in seconds even on a big sheet of the shop - an impossible value
leaves the document exactly as it was, and a failure inside the cabinet builder ends in the
status bar. The graph
is looked at where it is painted - the gray line of the box without the filters has to be
really there - and the whole route from the action to the document is walked once for each of
the two ways out.

Run with:  python -m pytest tests/test_speaker_dialog.py
"""
import contextlib
import json
import math
import os
import sys
import time
from dataclasses import replace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import manifold3d as mf  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication, Qt  # noqa: E402
from PySide6.QtGui import QColor, QImage  # noqa: E402
from PySide6.QtWidgets import (QApplication, QDialog, QMessageBox)  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import (nesting, speaker_air as sa, speaker_array, speaker_baffle, speaker_build,
                    speaker_box, speaker_dialogs, speaker_hornload, speaker_kit,  # noqa: E402
                    speaker_modes, speaker_top, theme, window_sheet)
from volura.settings import qsettings  # noqa: E402
from volura.speaker_dialogs import driver_named, user_drivers  # noqa: E402
from volura.speaker_drivers import SETTING_DRIVERS, Driver, derived_parameters  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

#: A driver that is not in the list Volura knows, with enough data to keep and rebuild.
OWN = Driver(name="Own 8", brand="Test", kind="sub", size_inch=8.0, fs=40.0, qts=0.35,
             qes=0.38, qms=4.0, vas=20.0, sd=220.0, xmax=6.0, re=5.2, le=0.8, pe=150.0,
             spl=92.0, cutout=187.0, frame=210.0, depth=100.0, bolts=0, bolt_circle=0.0,
             bolt_d=0.0, source="the test sheet")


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
def win(monkeypatch, tmp_path, no_speaker_settings):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()
    w.resize(900, 600)
    w.set_mode("2d")
    yield w
    w.doc.dirty = False
    w.close()


@contextlib.contextmanager
def speaker_dialog():
    """A dialog that closes without letting its choices leak into the next test."""
    dlg = speaker_dialogs.SpeakerCabinetDialog(None)
    try:
        yield dlg
    finally:
        dlg._leave = lambda: None
        dlg.reject()
        dlg.deleteLater()


def graph_tab(dlg, key: str) -> int:
    """The number of the tab of one of the graphs, so a test does not depend on their order."""
    return next(i for i, (k, _label, _unit) in enumerate(speaker_dialogs.GRAPHS) if k == key)


def sealed_options(**changes):
    """A small sealed cabinet that does not need a port search."""
    o = speaker_dialogs.defaults()
    o.update({"driver": "8PS21", "kind": "bass", "box": "sealed", "alignment": "manual",
              "vb": 20.0, "fb": 0.0, "thickness": 12.0, "joints": "butt", "terminal": 0.0,
              "extra": 0.0, "power": 50.0, "filters": False, "hipass": 0.0, "lowpass": 0.0,
              "labels": False, "mode": "sheet"})
    o.update(changes)
    return o


def vented_options(**changes):
    """A big 18" driver in a vented cabinet of the Flat alignment with a folded slot: eight
    panels, of which the baffle carries the mouth of the port flush with its own edge."""
    o = speaker_dialogs.defaults()
    o.update({"driver": "18DS115", "box": "vented", "alignment": "flat",
              "port_kind": "slot", "mode": "sheet"})
    o.update(changes)
    return o


def horn_top_options(**changes):
    """A midbass on a straight horn with a horn driver on its waveguide above it: the defaults of
    the model, with a driver of the kind the cabinet type is built round."""
    o = speaker_dialogs.defaults()
    o.update({"driver": "8NT-65MB", "box": speaker_dialogs.HORN_TOP_BOX, "mode": "sheet"})
    o.update(changes)
    return o


def patch_driver_edit(monkeypatch, driver):
    """The edit dialog accepts what `driver` says, without opening a modal window."""
    monkeypatch.setattr(speaker_dialogs.DriverEditDialog, "exec",
                        lambda self: QDialog.Accepted)
    monkeypatch.setattr(speaker_dialogs.DriverEditDialog, "driver", lambda self: driver)


class Job:
    def __init__(self, result=None, error=None, was_cancelled=False):
        self.result = result
        self.error = error
        self.was_cancelled = was_cancelled


# ------------------------------------------------------------------ the choices

def test_the_dialog_starts_with_a_complete_cabinet_and_a_cut_list(no_speaker_settings):
    o = speaker_dialogs.defaults()
    assert o["driver"] == speaker_dialogs.default_driver().name
    assert o["box"] == "vented" and o["port_kind"] == "slot"
    rows = speaker_dialogs.cut_list_rows(o)
    assert len(rows) >= 6
    text = speaker_dialogs.cut_list_text(o).splitlines()
    assert len(text) == len(rows) + 1
    assert all(len(line.split("\t")) == 6 for line in text)


def test_the_dialog_remembers_its_choices(no_speaker_settings):
    with speaker_dialog() as first:
        first._set_data(first.box, "sealed")
        first._set_data(first.joints, "fingers")
        first.thickness.setValue(18.0)
        first.remember()
    with speaker_dialog() as second:
        assert second.box.currentData() == "sealed"
        assert second.joints.currentData() == "fingers"
        assert second.thickness.value() == pytest.approx(18.0)


@pytest.mark.parametrize("kind", ("face_to_face", "front_to_back"))
def test_the_dialog_asks_and_remembers_an_isobaric_pair(no_speaker_settings, kind):
    with speaker_dialog() as first:
        assert first.isobaric.currentData() == "off"
        assert first.options()["isobaric"] == "off"
        first._set_data(first.isobaric, kind)
        assert first.options()["isobaric"] == kind
        assert speaker_dialogs.design_from_options(first.options()).isobaric == kind
        first.remember()
    with speaker_dialog() as second:
        assert second.isobaric.currentData() == kind
        assert second.options()["isobaric"] == kind


def test_the_cut_list_cuts_the_plate_of_the_second_driver(no_speaker_settings):
    rows = speaker_dialogs.cut_list_rows(sealed_options(isobaric="face_to_face"))
    assert any(row["name"] == str(speaker_box.tr("Isobaric plate 1")) for row in rows)


@pytest.mark.parametrize("box", ("front_horn", "tapped_horn", "top",
                                 speaker_dialogs.HORN_TOP_BOX))
def test_the_isobaric_pair_is_only_asked_for_a_plain_cabinet(no_speaker_settings, box):
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, box)
        assert not dlg.isobaric.isEnabled()


def test_the_count_field_explains_what_it_counts(no_speaker_settings):
    with speaker_dialog() as dlg:
        plain = speaker_box.tr("How many of this driver one cabinet holds")
        assert dlg.count.toolTip() == plain
        dlg._set_data(dlg.isobaric, "face_to_face")
        pair = speaker_box.tr("How many isobaric pairs one cabinet holds; a pair is two drivers")
        assert dlg.count.toolTip() == pair


def test_the_room_and_the_cable_are_asked_and_reach_the_cabinet(no_speaker_settings):
    with speaker_dialog() as first:
        assert first.air_temp.value() == pytest.approx(sa.DEFAULT.temp_c)
        assert first.air_press.value() == pytest.approx(sa.DEFAULT.pressure_hpa)
        assert first.added_mass.value() == 0.0 and first.cable_len.value() == 0.0
        assert first.distance_m.value() == pytest.approx(speaker_box.R_MIC)
        assert first.air_note.text() and first.cable_note.text()
        plain = speaker_dialogs.design_from_options(first.options())
        assert (plain.c, plain.rho) == (sa.DEFAULT.c, sa.DEFAULT.rho)
        assert plain.distance_used == pytest.approx(speaker_box.R_MIC)
        first.air_temp.setValue(35.0)
        first.added_mass.setValue(12.0)
        first.distance_m.setValue(3.0)
        first.cable_len.setValue(10.0)
        first.cable_mm2.setValue(1.5)
        got = speaker_dialogs.design_from_options(first.options())
        assert (got.c, got.rho) == (sa.c_of(35.0), sa.rho_of(35.0, 50.0, 1013.25))
        assert (got.added_mass, got.distance_used) == (pytest.approx(12.0),
                                                       pytest.approx(3.0))
        # 0.0172 ohm mm2 per metre of copper, and the current goes there and back
        assert got.r_source == pytest.approx(2.0 * 0.0172 * 10.0 / 1.5)
        assert f"{got.r_source:.2f}" in first.cable_note.text()
        first.remember()
    with speaker_dialog() as second:
        assert second.air_temp.value() == pytest.approx(35.0)
        assert second.added_mass.value() == pytest.approx(12.0)
        assert second.distance_m.value() == pytest.approx(3.0)
        assert second.cable_len.value() == pytest.approx(10.0)
        assert second.cable_mm2.value() == pytest.approx(1.5)


def test_a_kept_design_without_a_room_stands_in_the_air_of_the_models():
    o = sealed_options()
    assert speaker_dialogs.design_from_options(o).air == sa.DEFAULT
    for bad in (None, "", "warm", float("nan"), float("inf")):
        got = speaker_dialogs.design_from_options(dict(o, air_temp=bad, air_hum=bad,
                                                       added_mass=bad, distance_m=bad,
                                                       cable_len=bad, cable_mm2=bad))
        assert got.air == sa.DEFAULT
        assert got.added_mass == 0.0 and got.r_source == 0.0
        assert got.distance_used == pytest.approx(speaker_box.R_MIC)
        assert math.isfinite(got.c) and got.c > 0.0
    # the horn and the top are asked the same four and hand them to their own model
    for box in ("front_horn", "tapped_horn", "top"):
        got = speaker_dialogs.design_from_options(dict(o, box=box, air_temp=35.0,
                                                       distance_m=4.0, cable_len=5.0))
        assert got.c == pytest.approx(sa.c_of(35.0))
        assert got.distance_used == pytest.approx(4.0)
        assert got.r_source > 0.0


def test_a_driver_that_is_gone_falls_back_to_the_default():
    assert driver_named("gone").name == speaker_dialogs.default_driver().name
    assert driver_named("").name == speaker_dialogs.default_driver().name
    assert speaker_dialogs.design_from_options(None).box == "vented"


def test_broken_driver_data_gives_no_driver_rather_than_an_exception(no_speaker_settings):
    q = qsettings()
    q.setValue(SETTING_DRIVERS, "not json")
    assert user_drivers() == []
    q.setValue(SETTING_DRIVERS, json.dumps([{"name": "", "fs": 40}]))
    assert user_drivers() == []


def test_the_quick_choice_of_qtc_sets_the_field_and_shows_it_back(no_speaker_settings):
    with speaker_dialog() as dlg:
        assert not dlg.qtc_preset.isEnabled()            # the dialog starts vented
        dlg._set_data(dlg.box, "sealed")
        assert dlg.qtc.isEnabled() and dlg.qtc_preset.isEnabled()
        assert dlg.qtc_preset.itemData(0) == -1          # "choose": nothing picked yet
        assert [dlg.qtc_preset.itemData(i) for i in range(1, dlg.qtc_preset.count())] == \
            [0.5, 0.577, 0.707, 1.0]
        index = dlg.qtc_preset.findData(0.707)
        dlg.qtc_preset.setCurrentIndex(index)
        dlg._pick_qtc(index)
        assert dlg.qtc.value() == pytest.approx(0.707)
        assert dlg.qtc_preset.currentData() == pytest.approx(0.707)
        dlg.qtc.setValue(0.9)                            # a number of your own stays put
        assert dlg.qtc.value() == pytest.approx(0.9)
        assert dlg.qtc_preset.currentData() == -1        # and the quick choice shows nothing
        dlg._set_data(dlg.box, "vented")
        assert not dlg.qtc_preset.isEnabled() and not dlg.qtc.isEnabled()


def test_a_sealed_cabinet_says_that_it_has_no_port(no_speaker_settings):
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, "sealed")
        dlg._recompute()
        dlg.graph_tabs.setCurrentIndex(graph_tab(dlg, "port_ms"))
        assert dlg.curves() is not None
        assert dlg.graph.message == "This cabinet has no port."


def test_impossible_fields_disable_the_two_ways_out(no_speaker_settings):
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, "sealed")
        dlg._set_data(dlg.alignment, "manual")
        dlg.vb.setValue(20.0)
        dlg.remember()
        dlg._recompute()
        assert dlg.curves() is not None

        broken = sealed_options(vb="geen")
        dlg.options = lambda: broken
        dlg._recompute()
        assert dlg.curves() is None
        assert not dlg.b_sheet.isEnabled() and not dlg.b_model.isEnabled()
        assert not dlg.b_copy.isEnabled()


# ------------------------------------------------------------------ own drivers

def test_a_user_driver_can_be_added_edited_and_removed(no_speaker_settings, monkeypatch):
    with speaker_dialog() as dlg:
        assert not dlg.b_edit.isEnabled() and not dlg.b_remove.isEnabled()

        patch_driver_edit(monkeypatch, OWN)
        dlg._add_driver()
        assert [d.name for d in user_drivers()] == [OWN.name]
        assert dlg.driver.findData(OWN.name) >= 0
        assert dlg.b_edit.isEnabled() and dlg.b_remove.isEnabled()

        shown = []
        monkeypatch.setattr(speaker_dialogs.QMessageBox, "warning",
                            lambda *args: shown.append(args[-1]))
        dlg._add_driver()
        assert shown and OWN.name in shown[-1]
        assert [d.name for d in user_drivers()] == [OWN.name]

        edited = replace(OWN, brand="Edited")
        patch_driver_edit(monkeypatch, edited)
        dlg._edit_driver()
        assert driver_named(OWN.name).brand == "Edited"

        monkeypatch.setattr(speaker_dialogs.QMessageBox, "question",
                            lambda *args: QMessageBox.Yes)
        dlg._remove_driver()
        assert user_drivers() == []
        assert dlg.driver.findData(OWN.name) < 0


# ------------------------------------------------------------------ driver advice

def test_the_ebp_note_says_what_the_driver_asks_for():
    both = speaker_dialogs.ebp_note(Driver(name="X", fs=30.0, qes=0.4))
    assert "75" in both and "sealed as well as vented" in both
    assert "sealed box or a horn" in speaker_dialogs.ebp_note(
        Driver(name="X", fs=24.5, qes=0.5))                 # EBP 49
    assert "a vented box" in speaker_dialogs.ebp_note(
        Driver(name="X", fs=35.0, qes=0.2))                 # EBP 175
    # 50 and 100 are the borders themselves and belong to the middle
    assert "sealed as well as vented" in speaker_dialogs.ebp_note(
        Driver(name="X", fs=25.0, qes=0.5))                 # EBP 50
    assert "sealed as well as vented" in speaker_dialogs.ebp_note(
        Driver(name="X", fs=50.0, qes=0.5))                 # EBP 100
    assert "a vented box" in speaker_dialogs.ebp_note(
        Driver(name="X", fs=50.5, qes=0.5))                 # EBP 101
    # a sheet that does not give Qes is helped out with Qts, and the line says so
    guess = speaker_dialogs.ebp_note(Driver(name="X", fs=30.0, qts=0.35))
    assert "taken from Qts" in guess and "85.7" in guess
    assert speaker_dialogs.ebp_note(Driver(name="X")) == ""
    assert speaker_dialogs.ebp_note(Driver(name="X", fs=30.0)) == ""


def test_the_driver_page_tells_what_the_chosen_driver_suits(no_speaker_settings):
    with speaker_dialog() as dlg:
        assert "EBP" in dlg.ebp_note.text()
        deep, fast = dlg.driver.findData("18.00SW"), dlg.driver.findData("MB12N351")
        assert deep >= 0 and fast >= 0                      # 65 against 262
        dlg.driver.setCurrentIndex(deep)
        dlg._driver_changed()
        assert "sealed as well as vented" in dlg.ebp_note.text()
        dlg.driver.setCurrentIndex(fast)
        dlg._driver_changed()
        assert "a vented box" in dlg.ebp_note.text()


def test_the_driver_editor_shows_what_the_rest_of_the_data_amount_to(no_speaker_settings):
    dlg = speaker_dialogs.DriverEditDialog(None, OWN)
    try:
        here = derived_parameters(dlg.driver())
        assert here.mms > 0.0 and here.cms > 0.0 and here.bl > 0.0
        assert f"{here.mms:.1f} g" in dlg.hints["mms"].text()
        assert f"{here.cms:.4f} mm/N" in dlg.hints["cms"].text()   # a compliance is small
        assert f"{here.bl:.2f} T m" in dlg.hints["bl"].text()
        assert all(not hint.isEnabled() for hint in dlg.hints.values())
        dlg.boxes["mms"].setValue(here.mms)     # the sheet gives it: nothing to suggest
        assert dlg.hints["mms"].text() == ""
        assert dlg.hints["cms"].text() != ""
    finally:
        dlg.deleteLater()


def test_the_driver_editor_keeps_quiet_when_it_has_nothing_to_work_out(no_speaker_settings):
    dlg = speaker_dialogs.DriverEditDialog(None, Driver(name="Bare", fs=40.0))
    try:
        assert all(hint.text() == "" for hint in dlg.hints.values())
    finally:
        dlg.deleteLater()


# ------------------------------------------------------------------ the worksheet

#: mm, a big sheet from the shop, on which the search for a place is not a walk in centimetres
BIG_SHEET = (2500.0, 1250.0)


def big_sheet(win):
    """The document of `win` on a big sheet of the shop, with the usual margin and gap."""
    sheet = win.doc.sheet
    sheet.sheet_w, sheet.sheet_h = BIG_SHEET
    sheet.sheet_margin, sheet.sheet_gap = 5.0, 2.0
    sheet.sheet_count = 1
    return sheet


def lies_within(inner, outer, tol=1e-6) -> bool:
    """Does `inner` lie on `outer`: its box within that box and its middle in the polygon.
    A hole that lies flush with the edge is allowed to touch it."""
    a, b = np.asarray(inner, dtype=float), np.asarray(outer, dtype=float)
    if not len(a) or not len(b):
        return not len(a)
    if (a[:, 0].min() < b[:, 0].min() - tol or a[:, 1].min() < b[:, 1].min() - tol
            or a[:, 0].max() > b[:, 0].max() + tol or a[:, 1].max() > b[:, 1].max() + tol):
        return False
    return nesting._point_in_poly(b, a.mean(axis=0))


def sheet_seconds(win, options):
    """How many seconds the worksheet command took, or None when nothing was built."""
    big_sheet(win)
    start = time.perf_counter()
    made = win.make_speaker_sheet(options)
    dt = time.perf_counter() - start
    return dt if made else None


def test_the_window_puts_the_panels_on_the_worksheet_and_undoes_once(win):
    sheet = win.doc.sheet
    sheet.sheet_w = sheet.sheet_h = None
    paths, layers, steps = len(sheet.paths), list(sheet.layers), len(win.doc.undo_stack)
    added = win.make_speaker_sheet(sealed_options())
    assert added and "speaker cabinet" in win.hint.text().lower()
    assert "no sheet size" in win.hint.text()
    assert len(win.doc.undo_stack) == steps + 1 and len(sheet.paths) == paths + len(added)
    win.doc.undo()
    assert len(sheet.paths) == paths and list(sheet.layers) == layers
    assert len(win.doc.undo_stack) == steps


def test_the_panels_stay_on_the_sheet_when_they_fit(win):
    sheet = win.doc.sheet
    sheet.sheet_w, sheet.sheet_h = 1000.0, 800.0
    sheet.sheet_margin, sheet.sheet_gap = 5.0, 2.0
    sheet.sheet_count = 1
    added = win.make_speaker_sheet(sealed_options())
    assert added
    import numpy as np
    pts = np.vstack([np.asarray(p.pts, dtype=float) for p in added])
    assert float(pts[:, 0].min()) >= 0.0 and float(pts[:, 1].min()) >= 0.0
    assert float(pts[:, 0].max()) <= 1000.0 + 1e-9
    assert float(pts[:, 1].max()) <= 800.0 + 1e-9


def test_a_sheet_that_is_far_too_small_still_gets_its_panels(win):
    sheet = win.doc.sheet
    sheet.sheet_w, sheet.sheet_h = 10.0, 10.0
    added = win.make_speaker_sheet(sealed_options())
    assert added and "speaker cabinet" in win.hint.text().lower()
    assert len(sheet.paths) >= len(added)


def test_a_bad_cabinet_leaves_the_worksheet_untouched(win):
    sheet = win.doc.sheet
    paths, steps = len(sheet.paths), len(win.doc.undo_stack)
    assert win.make_speaker_sheet(sealed_options(vb="geen")) is None
    assert len(sheet.paths) == paths and len(win.doc.undo_stack) == steps
    assert win.hint.text()


def test_a_failure_in_the_builder_goes_to_the_status_bar(win, monkeypatch):
    def boom(_design):
        raise RuntimeError("test failure")

    monkeypatch.setattr(window_sheet.speaker_box, "cabinet", boom)
    sheet = win.doc.sheet
    paths, steps = len(sheet.paths), len(win.doc.undo_stack)
    assert win.make_speaker_sheet(sealed_options()) is None
    assert win.hint.text().startswith("The speaker cabinet failed")
    assert len(sheet.paths) == paths and len(win.doc.undo_stack) == steps


def test_a_cancelled_job_says_so(win):
    assert win._speaker_result(Job(was_cancelled=True), "note", "message") is None
    assert win.hint.text() == "The speaker cabinet was cancelled."


# ------------------------------------------------------------------ the model

def test_the_window_puts_every_panel_in_the_model_and_undoes_once(win):
    groups, steps = len(win.doc.groups), len(win.doc.undo_stack)
    made = win.make_speaker_model(sealed_options(mode="model"))
    assert made and all(g.name.startswith("Speaker cabinet -") for g in made)
    assert not any(g.color == "#c62828" for g in made), win.hint.text()
    assert len(win.doc.groups) == groups + len(made)
    assert len(win.doc.undo_stack) == steps + 1
    win.doc.undo()
    assert len(win.doc.groups) == groups and len(win.doc.undo_stack) == steps


def test_the_model_also_places_the_drivers_of_a_vented_cabinet(win):
    options = vented_options(mode="model")
    dummies = {f"Speaker cabinet - {name}" for name, _m in speaker_box.driver_solids(
        speaker_dialogs.design_from_options(options))}
    assert dummies
    groups, steps = len(win.doc.groups), len(win.doc.undo_stack)
    made = win.make_speaker_model(options)
    assert made and dummies <= {g.name for g in made}
    assert not any(g.color == "#c62828" for g in made), win.hint.text()
    assert len(win.doc.groups) == groups + len(made)
    assert len(win.doc.undo_stack) == steps + 1
    win.doc.undo()
    assert len(win.doc.groups) == groups and len(win.doc.undo_stack) == steps


def test_a_bad_cabinet_leaves_the_model_untouched(win):
    groups, steps = len(win.doc.groups), len(win.doc.undo_stack)
    assert win.make_speaker_model(sealed_options(mode="model", vb="geen")) is None
    assert len(win.doc.groups) == groups and len(win.doc.undo_stack) == steps


def test_a_horn_loaded_top_comes_into_the_model_with_both_drivers(win):
    """The midbass on the back of its throat plate and the horn driver on its waveguide stand where
    they will be screwed. They are dummies inside the cabinet, so the panel they stand on comes off
    them as the front panel does for the cabinets of part 1, and nothing of them clashes: the seat
    of the midbass and the passage of the horn driver are cut in the plate, and the boards of the
    flare are trimmed off flush with it."""
    options = horn_top_options(mode="model")
    seated = {name for name, _m in speaker_hornload.driver_solids(
        speaker_dialogs.design_from_options(options))}
    assert seated == {"Midbass", "Compression driver"}
    groups, steps = len(win.doc.groups), len(win.doc.undo_stack)
    made = win.make_speaker_model(options)
    names = {f"Speaker cabinet - {name}" for name in seated}
    assert made and names <= {g.name for g in made}, win.hint.text()
    red = {g.name for g in made if g.color == "#c62828"}
    assert not red, (red, win.hint.text())
    assert len(win.doc.groups) == groups + len(made)
    assert len(win.doc.undo_stack) == steps + 1
    win.doc.undo()
    assert len(win.doc.groups) == groups and len(win.doc.undo_stack) == steps


def test_an_isobaric_pair_comes_into_the_model_with_its_plate(win):
    options = sealed_options(mode="model", isobaric="face_to_face")
    dummies = {f"Speaker cabinet - {name}" for name, _m in speaker_box.driver_solids(
        speaker_dialogs.design_from_options(options))}
    assert dummies
    groups, steps = len(win.doc.groups), len(win.doc.undo_stack)
    made = win.make_speaker_model(options)
    assert made and dummies <= {g.name for g in made}, win.hint.text()
    plate = str(speaker_box.tr("Isobaric plate 1"))
    assert any(g.name.endswith(plate) for g in made), win.hint.text()
    assert not any(g.color == "#c62828" for g in made), win.hint.text()
    assert len(win.doc.groups) == groups + len(made)
    assert len(win.doc.undo_stack) == steps + 1
    win.doc.undo()
    assert len(win.doc.groups) == groups and len(win.doc.undo_stack) == steps


def test_the_trim_of_the_dummies_only_covers_the_panels_it_names():
    """A horn-loaded top takes its front panel and its throat plate away from the dummies; a
    cabinet that has one of them, or neither, still gets a trim it can subtract rather than a
    missing panel."""
    panels = [{"name": "front"}, {"name": "plate"}]
    front = mf.Manifold.cube([10.0, 10.0, 1.0])
    plate = mf.Manifold.cube([10.0, 10.0, 1.0]).translate((0.0, 0.0, 5.0))
    both = window_sheet._speaker_trim(panels, [front, plate], ("front", "plate"))
    assert both.volume() == pytest.approx(200.0)
    one = window_sheet._speaker_trim(panels, [front, plate], ("front", "lid"))
    assert one.volume() == pytest.approx(100.0)
    assert window_sheet._speaker_trim(panels, [front, plate], ("lid",)) is None
    assert window_sheet._speaker_trim([], [], ("front", "plate")) is None


# ------------------------------------------------------------------ the response graph

def _pixels(widget):
    """A widget as (height, width, 4): the RGBA bytes it is painted with, 0..255."""
    img = widget.grab().toImage().convertToFormat(QImage.Format_RGBA8888)
    line = img.bytesPerLine()
    # .copy(): the bytes of a QImage are gone when the QImage is, and this array outlives it
    rows = np.frombuffer(img.constBits(), dtype=np.uint8, count=line * img.height()).copy()
    return rows.reshape(img.height(), line)[:, :img.width() * 4].reshape(
        img.height(), img.width(), 4)


def _gray(px):
    """How many pixels are a middle gray: the dashed line of the box without the filters is
    #9aa0a6, while the grid is lighter, the axes darker and both curves are coloured."""
    rgb = px[..., :3].astype(int)
    mean = rgb.mean(axis=-1)
    return int(np.count_nonzero((rgb.max(axis=-1) - rgb.min(axis=-1) <= 16)
                                & (mean > 110) & (mean < 200)))


def test_the_gray_line_of_the_box_without_the_filters_is_really_drawn(no_speaker_settings):
    """The dialog promises a gray line of the cabinet as it is without the crossover. It has
    to be drawn and the axis has to make room for it, or the promise is an empty one."""
    with speaker_dialog() as dlg:
        dlg._recompute()
        assert dlg.curves() is not None
        spl = np.asarray(dlg.curves()["spl"], dtype=float)
        gray = dlg.graph._no_filter()
        assert gray is not None
        lo, hi = dlg.graph._limits(spl, gray)
        assert lo <= float(np.min(gray)) and hi >= float(np.max(gray))
        dlg.graph.resize(520, 300)
        area = dlg.graph.rect().adjusted(dlg.graph.LEFT, dlg.graph.TOP,
                                         -dlg.graph.RIGHT, -dlg.graph.BOTTOM)
        plot = _pixels(dlg.graph)[area.top():area.bottom(), area.left():area.right()]
        assert _gray(plot) > 0.25 * area.width()      # a line over almost the whole width


def test_the_gray_line_is_left_away_when_there_is_nothing_to_compare(no_speaker_settings):
    """Without the filters the two lines would lie exactly on each other, and on the other
    graphs there is no filter to take out; in both cases the second line is simply not there."""
    with speaker_dialog() as dlg:
        dlg._recompute()
        assert dlg.graph._no_filter() is not None
        dlg.filters.setChecked(False)
        dlg._recompute()
        assert dlg.graph._no_filter() is None
        dlg.filters.setChecked(True)
        dlg._recompute()
        dlg.graph_tabs.setCurrentIndex(graph_tab(dlg, "excursion_mm"))
        assert dlg.graph._no_filter() is None
        assert not dlg.graph.grab().isNull()


def test_the_impedance_is_drawn_as_much_ohm_as_it_is(no_speaker_settings):
    """The load an amplifier sees is a complex number while the axis of the graph is in ohm, so
    the curve comes as its absolute value; a level or a phase keeps its sign."""
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, "vented")
        dlg._recompute()
        z = np.asarray(dlg.curves()["impedance"])
        assert np.iscomplexobj(z) and np.any(np.abs(z.imag) > 1.0)
        assert list(dlg.graph._values("impedance")) == pytest.approx(np.abs(z), rel=1e-12)
        assert float(np.min(dlg.graph._values("phase_deg"))) < 0.0


def test_the_maximum_stands_under_a_graph_of_its_own(no_speaker_settings):
    """The maximum is a level like the response, so it comes on the axis of the response
    without a line at zero, and the words under it say which limit holds the level down."""
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, "vented")
        dlg._recompute()
        dlg.graph_tabs.setCurrentIndex(graph_tab(dlg, "max_spl"))
        assert dlg.graph.key == "max_spl" and dlg.graph._no_filter() is None
        spl = np.asarray(dlg.curves()["max_spl"], dtype=float)
        assert np.all(np.isfinite(spl))
        lo, _hi = dlg.graph._limits(spl, None)
        assert lo > 0.0, "a level of a hundred decibels needs no axis down to zero"
        assert dlg.graph_note.text() == speaker_dialogs.tr(
            "The maximum is held down by {what}.").format(what=dlg.curves()["max_spl_text"])


def test_a_cabinet_that_knows_no_limit_says_that_rather_than_a_band(no_speaker_settings):
    """A driver without Xmax and without a wattage has no ceiling to draw; the words under the
    graph then say that, instead of pretending that a limit holds the level down."""
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, "sealed")
        dlg._recompute()
        dlg.graph_tabs.setCurrentIndex(graph_tab(dlg, "max_spl"))
        words = speaker_dialogs.tr("no limit is known for this driver")
        grid = np.asarray(dlg.curves()["freqs"], dtype=float)
        dlg._curves = dict(dlg.curves(), max_spl_limit=np.full(grid.shape, "", dtype=object),
                           max_spl_text=words)
        dlg._draw()
        assert dlg.graph_note.text() == words
        assert "held down" not in dlg.graph_note.text()
        dlg.graph.resize(520, 300)
        assert not dlg.graph.grab().isNull()


def test_every_graph_of_a_cabinet_draws_a_line_of_its_own(no_speaker_settings):
    """Every tab of the graphs has to give a curve with numbers and an axis of its own, or the
    tab is an empty promise; the phase and the delay belong with the response."""
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, "vented")
        dlg._recompute()
        curves = dlg.curves()
        grid = np.asarray(curves["freqs"], dtype=float)
        for i, (key, _label, unit) in enumerate(speaker_dialogs.GRAPHS):
            dlg.graph_tabs.setCurrentIndex(i)
            assert dlg.graph.key == key and dlg.graph.unit == unit
            values = dlg.graph._values(key)
            assert values.shape == grid.shape and np.all(np.isfinite(values))
            dlg.graph.resize(520, 300)
            assert not dlg.graph.grab().isNull()
        assert np.any(np.abs(np.asarray(curves["phase_deg"], dtype=float)) > 1.0)
        delay = np.asarray(curves["delay_ms"], dtype=float)
        assert np.all(np.isfinite(delay)) and float(np.max(delay)) > 0.5


def test_a_cabinet_that_stands_free_shows_what_the_edges_of_its_front_do(no_speaker_settings):
    """Where a cabinet stands is one choice of three, and the graph and the number of the step
    come with the free standing one only: on the floor and in free air nothing is modelled."""
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, "sealed")
        dlg._set_data(dlg.alignment, "manual")
        dlg.vb.setValue(20.0)
        dlg._recompute()
        page = dlg.cabinet_space.parentWidget()
        assert dlg.cabinet_space.isVisibleTo(page)
        assert not dlg.free_space.isVisibleTo(page)
        assert dlg.design().space == "floor"
        assert not dlg.graph_tabs.isTabVisible(graph_tab(dlg, "baffle_db"))
        flat = np.asarray(dlg.curves()["baffle_db"], dtype=float)
        assert flat.shape == np.asarray(dlg.curves()["freqs"], dtype=float).shape
        assert np.all(flat == 0.0)
        on_the_floor = dlg.design()
        dlg._set_data(dlg.cabinet_space, "edges")
        dlg._recompute()
        assert dlg.design().space == "edges"
        assert dlg.graph_tabs.isTabVisible(graph_tab(dlg, "baffle_db"))
        dlg.graph_tabs.setCurrentIndex(graph_tab(dlg, "baffle_db"))
        assert dlg.graph.key == "baffle_db"
        step = np.asarray(dlg.curves()["baffle_db"], dtype=float)
        assert float(np.min(step)) < -3.0 and float(np.max(step)) < 3.0
        assert step.shape == flat.shape
        assert (speaker_box.bandwidth(dlg.design())["f3"]
                > speaker_box.bandwidth(on_the_floor)["f3"])
        assert (len(speaker_box.summary(dlg.design()))
                == len(speaker_box.summary(on_the_floor)) + 1)


def test_the_floor_of_the_room_comes_beside_the_edges_of_the_front(no_speaker_settings):
    """The floor a cabinet stands on is a line to look at and nothing the cabinet is built with:
    the option opens the graph of the baffle step even for a cabinet that stands on the floor,
    draws the floor in the brown of the room next to the edges of the front, leaves the response of
    the cabinet exactly as it was, and does not count the half space twice in a model that already
    has it."""
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, "sealed")
        dlg._set_data(dlg.alignment, "manual")
        dlg.vb.setValue(20.0)
        dlg._recompute()
        page = dlg.floor_bounce.parentWidget()
        assert dlg.floor_bounce.isVisibleTo(page)
        assert not dlg.floor_ear.isVisibleTo(page)
        assert not dlg.floor_ear_label.isVisibleTo(page)
        assert "floor_db" not in dlg.curves()
        assert not dlg.graph_tabs.isTabVisible(graph_tab(dlg, "baffle_db"))
        spl = np.asarray(dlg.curves()["spl"], dtype=float).copy()
        dlg.floor_bounce.setChecked(True)
        dlg._recompute()
        for widget in (dlg.floor_source, dlg.floor_source_label, dlg.floor_ear,
                       dlg.floor_ear_label, dlg.floor_absorb, dlg.floor_absorb_label):
            assert widget.isVisibleTo(page), "the fields of the room come with the check box"
        assert dlg.floor_source.value() == 0.0, "0 stands for the height the cabinet gives itself"
        assert dlg.graph_tabs.isTabVisible(graph_tab(dlg, "baffle_db"))
        dlg.graph_tabs.setCurrentIndex(graph_tab(dlg, "baffle_db"))
        assert [key for key, *_rest in dlg.graph.series] == ["baffle_db", "floor_db"]
        freqs = np.asarray(dlg.curves()["freqs"], dtype=float)
        on_floor = np.asarray(dlg.curves()["floor_db"], dtype=float)
        assert on_floor.shape == freqs.shape and np.all(np.isfinite(on_floor))
        assert np.allclose(np.asarray(dlg.curves()["spl"], dtype=float), spl), \
            "the line of the floor is not part of the response"
        assert float(np.max(on_floor) - np.min(on_floor)) > 6.0, "the floor leaves a comb"
        assert "brown line" in dlg.graph_note.text()
        # a cabinet in free air has counted no floor at all, so the whole bounce is drawn: what the
        # two lines differ by is exactly the half space the cabinet on the floor already has
        dlg._set_data(dlg.cabinet_space, "free")
        dlg._recompute()
        in_free_air = np.asarray(dlg.curves()["floor_db"], dtype=float)
        assert np.allclose(in_free_air - on_floor, speaker_baffle.HALF_SPACE_DB)
        dlg.graph.resize(520, 300)
        px = _pixels(dlg.graph)
        assert _ink(px, "#1565c0") > 40 and _ink(px, "#8d6e63") > 40, "both lines are painted"


def test_the_floor_of_the_room_is_not_asked_of_a_horn(no_speaker_settings):
    """A horn lives in the space it was cut for and not in a room with a floor: the fields of the
    floor are away and no line of the floor is drawn, whatever the check box says."""
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, "front_horn")
        dlg.floor_bounce.setChecked(True)
        dlg._recompute()
        page = dlg.floor_bounce.parentWidget()
        assert not dlg.floor_bounce.isVisibleTo(page)
        assert not dlg.floor_note.isVisibleTo(page)
        assert dlg._floor_curve() is None
        assert "floor_db" not in dlg.curves()
        assert not dlg.graph_tabs.isTabVisible(graph_tab(dlg, "baffle_db"))


def _ink(px, colour: str) -> int:
    """How many pixels are of one colour, within a little: a line is painted with antialiasing,
    so only its core is exactly the colour of the pen."""
    rgb = np.array([int(colour[i:i + 2], 16) for i in (1, 3, 5)])
    return int(np.count_nonzero(np.abs(px[..., :3].astype(int) - rgb).sum(axis=-1) < 60))


def test_the_amplifier_graph_shows_the_current_with_its_watts(no_speaker_settings):
    """The graph of the amplifier is three curves on two axes: the watts the box burns, the
    volt-amperes it asks for and the current that goes with them, in the colours of the legend."""
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, "vented")
        dlg._recompute()
        dlg.graph_tabs.setCurrentIndex(graph_tab(dlg, "current_a"))
        assert dlg.graph.key == "current_a"
        assert [key for key, *_rest in dlg.graph.series] == ["power_w", "va", "current_a"]
        curves = dlg.curves()
        current = dlg.graph._values("current_a")
        watts = dlg.graph._values("power_w")
        assert current.shape == watts.shape and np.all(np.isfinite(current))
        assert float(np.max(current)) > 0.0 and float(np.max(watts)) > 0.0
        # the voltage follows the filters: the current is that voltage over the load
        z = np.abs(np.asarray(curves["impedance"], dtype=complex))
        assert current == pytest.approx(np.asarray(curves["amp_v"]) / z, rel=1e-9)
        assert float(np.max(watts)) < float(np.max(dlg.graph._values("va"))), \
            "the apparent power is never below the real one"
        assert f"{speaker_box.epdr(curves['impedance']):.1f}" in dlg.graph_note.text()
        dlg.graph.resize(520, 300)
        px = _pixels(dlg.graph)
        inks = {_ink(px, colour) for *_rest, colour, _own in dlg.graph.series}
        assert len(inks) == 3 and min(inks) > 40, "three curves, three colours, all painted"


def test_the_cone_force_graph_shows_the_force_the_baffle_feels(no_speaker_settings):
    """The bracing is worked out from the peak of this line, so the line has to be there."""
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, "vented")
        dlg._recompute()
        dlg.graph_tabs.setCurrentIndex(graph_tab(dlg, "force_n"))
        assert dlg.graph.key == "force_n"
        force = dlg.graph._values("force_n")
        accel = dlg.graph._values("accel_ms2")
        assert np.all(np.isfinite(force)) and np.all(np.isfinite(accel))
        assert float(np.max(force)) > 1.0 and float(np.max(accel)) > 1.0
        # force = Mms x acceleration: a second curve would lie exactly under the first, so the
        # acceleration is a number in the note and the graph has one curve
        assert len(dlg.graph.series) == 1
        assert f"{round(float(np.max(accel)))} m/s²" in dlg.graph_note.text()
        dlg.graph.resize(520, 300)
        assert _ink(_pixels(dlg.graph), "#1565c0") > 40


def test_an_amplifier_that_gives_nothing_still_draws_its_axis(no_speaker_settings):
    """A cabinet driven with no watts has three flat lines of zeros; the graph keeps its axis
    and its legend instead of dividing the plot by a span of nothing."""
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, "vented")
        dlg._recompute()
        dlg.graph_tabs.setCurrentIndex(graph_tab(dlg, "current_a"))
        grid = np.asarray(dlg.curves()["freqs"], dtype=float)
        dlg._curves = dict(dlg.curves(), power_w=np.zeros(grid.shape),
                           va=np.zeros(grid.shape), current_a=np.zeros(grid.shape))
        dlg._draw()
        dlg.graph.resize(520, 300)
        assert dlg.graph.head == dlg.graph.LEGEND_ROW
        assert not dlg.graph.grab().isNull()


def test_a_graph_whose_curve_is_not_there_says_so_rather_than_crash(no_speaker_settings):
    """A model that carries no curve of the cone - a horn, a top, or a design that was computed
    before it was known - may not take the dialog down with it."""
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, "sealed")
        dlg._recompute()
        dlg.graph_tabs.setCurrentIndex(graph_tab(dlg, "force_n"))
        dlg._curves = {k: v for k, v in dlg.curves().items()
                       if k not in ("force_n", "accel_ms2")}
        dlg._draw()
        assert dlg.graph._values("force_n").size == 0
        dlg.graph.resize(520, 300)
        assert not dlg.graph.grab().isNull()


@pytest.mark.parametrize("box", ("front_horn", "tapped_horn"))
def test_a_horn_shows_only_the_graphs_its_model_knows(no_speaker_settings, box):
    """The lumped model of a horn carries no force of the cone and no curve of the amplifier;
    those tabs may not stand there empty; and the edges of a cabinet front are nothing the lumped
    model of a horn knows, so that graph has no curve to show either."""
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, box)
        dlg._recompute()
        curves = dlg.curves()
        hidden = {key for key, *_rest in speaker_dialogs.GRAPHS
                  if not dlg.graph_tabs.isTabVisible(graph_tab(dlg, key))}
        assert hidden == {"force_n", "current_a", "baffle_db"}
        grid = np.asarray(curves["freqs"], dtype=float).shape
        for key, _label, _unit in speaker_dialogs.GRAPHS:
            if key in hidden:
                continue
            dlg.graph_tabs.setCurrentIndex(graph_tab(dlg, key))
            assert dlg.graph.key == key
            assert dlg.graph._values(key).shape == grid, f"{key} is promised but not there"
            dlg.graph.resize(520, 300)
            assert not dlg.graph.grab().isNull()


def test_a_top_has_no_graph_of_the_amplifier_or_of_the_cone(no_speaker_settings):
    """A top is computed by its own model, which knows neither the cone of a box nor the power
    an amplifier gives it; the two new tabs stay hidden there too."""
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, speaker_dialogs.TOP_BOX)
        dlg._recompute()
        for key in ("force_n", "current_a"):
            assert not dlg.graph_tabs.isTabVisible(graph_tab(dlg, key))
        assert dlg.graph_tabs.isTabVisible(graph_tab(dlg, "impedance"))


def test_a_horn_loaded_top_gets_a_horn_page_and_keeps_the_top_page(no_speaker_settings):
    """The midbass of a horn-loaded top stands on a flare instead of in a box, so its horn comes
    on a page of its own next to the page of the waveguide. What a flat box decides - the
    alignment, the volume, the shape and the box of a woofer - has nothing to fill in here, and
    the port page goes away with the port."""
    with speaker_dialog() as dlg:
        assert dlg.box.findData(speaker_dialogs.HORN_TOP_BOX) >= 0
        dlg._set_data(dlg.box, speaker_dialogs.HORN_TOP_BOX)
        assert dlg.tabs.isTabVisible(dlg._hl_top_tab) and dlg.tabs.isTabVisible(dlg._top_tab)
        assert not dlg.tabs.isTabVisible(dlg._horn_tab)
        assert not dlg.tabs.isTabVisible(dlg._port_tab)
        assert dlg.result_tabs.isTabVisible(dlg._parts_tab)
        assert not dlg.result_tabs.isTabVisible(dlg._section_tab)
        assert not dlg.alignment.isEnabled() and not dlg.shape.isEnabled()
        assert not dlg.vb.isEnabled() and not dlg.fb.isEnabled()
        assert not dlg.top_box.isEnabled() and not dlg.lowpass.isEnabled()
        assert dlg.hl_fc.isEnabled() and dlg.hl_length.isEnabled()
        assert dlg.thickness.isEnabled() and dlg.wg_length.isEnabled()
        assert dlg.hl_length.specialValueText() == "automatic"
        assert not dlg.hl_length.minimum()           # 0 mm is the automatic length


def test_a_horn_loaded_top_takes_a_midbass_without_jumping_over_a_choice(no_speaker_settings):
    """A sub on a midbass horn is a cabinet that cannot work, so the type takes one of the
    midbasses Volura knows as soon as the hand picks it. A driver the hand chose itself, and the
    one of a remembered cabinet, stay where they are."""
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.driver, "18LW2400")
        dlg._set_data(dlg.box, speaker_dialogs.HORN_TOP_BOX)
        assert driver_named(dlg.driver.currentData()).kind == "midbass"
        dlg._set_data(dlg.driver, "18LW2400")
        dlg.remember()
    with speaker_dialog() as again:
        assert again.box.currentData() == speaker_dialogs.HORN_TOP_BOX
        assert again.driver.currentData() == "18LW2400", "a remembered choice is not a default"


def test_a_horn_loaded_top_computes_its_curves_its_numbers_and_its_panels(no_speaker_settings):
    """The whole route of a horn-loaded top through the dialog: two branches of curves, the
    numbers of the model, the parts of the crossover between them and a panel for every wall of
    the horn."""
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, speaker_dialogs.HORN_TOP_BOX)
        dlg._recompute()
        curves = dlg.curves()
        assert curves is not None and np.any(np.isfinite(curves["spl"]))
        assert dlg.summary.rowCount() > 0
        assert dlg.parts.rowCount() > 0, "a top has a crossover between its two drivers"
        assert dlg._cuts and all(r["width"] > 0 and r["height"] > 0 for r in dlg._cuts)
        assert not any(str(v).lower() == "nan" for r in dlg._cuts for v in r.values())
        for key in ("spl", "max_spl", "phase_deg", "delay_ms", "impedance"):
            assert dlg.graph_tabs.isTabVisible(graph_tab(dlg, key))
        for key in ("force_n", "current_a", "port_ms"):
            assert not dlg.graph_tabs.isTabVisible(graph_tab(dlg, key))
        assert dlg.graph.isHidden(), "a top is drawn on the wide axis of its two branches"
        assert not dlg.top_graph.isHidden()
        for key in ("spl", "impedance"):
            dlg.graph_tabs.setCurrentIndex(graph_tab(dlg, key))
            dlg._draw()
            widget = dlg.top_graph if key == "spl" else dlg.top_curve
            widget.resize(520, 300)
            assert not widget.grab().isNull()


def test_the_horn_of_a_horn_loaded_top_comes_back_with_the_cabinet(no_speaker_settings):
    """The flare of the midbass is as much a choice of the user as the waveguide: the cutoff, the
    length, the chambers and the shape of the duct return with the rest of the cabinet."""
    with speaker_dialog() as first:
        first._set_data(first.box, speaker_dialogs.HORN_TOP_BOX)
        first._set_data(first.hl_alignment, "manual")
        first._set_data(first.hl_flare, "hyperbolic")
        first.hl_fc.setValue(150.0)
        first.hl_length.setValue(420.0)
        first.hl_compression.setValue(2.2)
        first.hl_vtc.setValue(2.5)
        first.hl_vrc.setValue(14.0)
        first.remember()
    with speaker_dialog() as again:
        assert again.hl_alignment.currentData() == "manual"
        assert again.hl_flare.currentData() == "hyperbolic"
        assert again.hl_fc.value() == pytest.approx(150.0)
        assert again.hl_length.value() == pytest.approx(420.0)
        assert again.hl_compression.value() == pytest.approx(2.2)
        assert again.hl_vtc.value() == pytest.approx(2.5)
        assert again.hl_vrc.value() == pytest.approx(14.0)
        again._recompute()
        design = speaker_dialogs.design_from_options(again.options())
        assert design.alignment == "manual" and design.flare == "hyperbolic"
        assert design.fc == pytest.approx(150.0) and design.length == pytest.approx(420.0)
        assert design.compression == pytest.approx(2.2)
        assert design.vtc == pytest.approx(2.5) and design.vrc == pytest.approx(14.0)


def test_a_driver_that_is_not_a_midbass_gives_a_word_instead_of_a_crash(no_speaker_settings):
    """Nothing stops the hand from putting a sub on the horn of a top. The model either still
    builds it, or says in one line what it does not like - and the two way-out buttons follow
    what it decided."""
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, speaker_dialogs.HORN_TOP_BOX)
        dlg._set_data(dlg.driver, "18LW2400")
        dlg._recompute()
        if dlg.curves() is None:
            assert dlg.warnings(), "a cabinet that cannot be built has to say why"
            assert not dlg.b_sheet.isEnabled() and not dlg.b_model.isEnabled()
        else:
            assert dlg.b_sheet.isEnabled() and dlg.b_model.isEnabled()


def test_the_material_of_the_panel_is_the_material_of_the_cabinet(no_speaker_settings):
    """MDF is the softer board: the same cabinet in MDF is braced at least as much, and what the
    user chooses is what the Design and the cut list get."""
    with speaker_dialog() as dlg:
        assert dlg.material.currentData() == speaker_dialogs.defaults()["material"] == "birch"
        assert [dlg.material.itemData(i) for i in range(dlg.material.count())] == \
            list(speaker_box.MATERIALS)
        pick = dict(driver="18LW2400", box="sealed", alignment="manual", vb=240.0,
                    thickness=18.0, power=2000.0, material="mdf")
        assert speaker_dialogs.design_from_options(vented_options(**pick)).material == "mdf"
        o = vented_options(driver="18LW2400", box="sealed", alignment="manual", vb=240.0,
                           thickness=18.0, power=2000.0)
        soft = speaker_box.cabinet(speaker_dialogs.design_from_options(dict(o, material="mdf")))
        stiff = speaker_box.cabinet(speaker_dialogs.design_from_options(dict(o,
                                                                             material="birch")))
        assert len(soft["braces"]) >= len(stiff["braces"])
        assert len(soft["braces"]) > len(stiff["braces"]), "here the softer board asks for more"


# ------------------------------------------------------------- the air in the port

def cheap_vented_cabinet(dlg):
    """An 8" woofer in ten litres tuned to a hundred and forty hertz with a port of sixty square
    centimetres: a cabinet whose port is a run a test can wait for."""
    dlg._set_data(dlg.driver, "8PS21")
    dlg._set_data(dlg.box, "vented")
    dlg._set_data(dlg.alignment, "manual")
    dlg._set_data(dlg.port_kind, "round")
    dlg.vb.setValue(10.0)
    dlg.fb.setValue(140.0)
    dlg.port_area.setValue(6000.0)
    dlg.power.setValue(50.0)
    dlg._recompute()


def test_the_port_flow_button_is_only_for_a_box_with_a_port(no_speaker_settings):
    """The air of a port is only worth watching where there is a port. A sealed box, a horn and a
    box with a radiator keep the button on the port page closed and say why, and an open one gets
    the window."""
    with speaker_dialog() as dlg:
        cheap_vented_cabinet(dlg)
        assert dlg.tabs.isTabVisible(dlg._port_tab)
        assert dlg.b_port_flow.isEnabled()
        open_tip = dlg.b_port_flow.toolTip()
        dlg._set_data(dlg.box, "sealed")
        dlg._recompute()
        assert not dlg.tabs.isTabVisible(dlg._port_tab)
        assert not dlg.b_port_flow.isEnabled()
        assert dlg.b_port_flow.toolTip() != open_tip and dlg.b_port_flow.toolTip()
        dlg._set_data(dlg.box, "vented")
        dlg._recompute()
        assert dlg.b_port_flow.isEnabled()
        assert dlg.b_port_flow.toolTip() == open_tip


def test_the_port_flow_button_opens_a_window_with_the_air_of_the_port(no_speaker_settings):
    """The window is modeless: the dialog that opened it stays open and alive while the port is
    worked out and while it moves. One at a time, and the last one asked for is the one that
    stays."""
    with speaker_dialog() as dlg:
        cheap_vented_cabinet(dlg)
        opened = []
        try:
            dlg.b_port_flow.click()
            window = dlg._port_flow
            opened.append(window)
            assert window is not None and window.isVisible() and not window.isModal()
            assert window.design is dlg.design()
            dlg.b_port_flow.click()
            assert dlg._port_flow is not window
            opened.append(dlg._port_flow)
            assert not window.isVisible()
        finally:
            for one in opened:
                one.reject()


# ------------------------------------------------------------------ dialog to document

def pick_flat_18(dlg):
    """A big 18" driver in a vented cabinet of the Flat alignment, with a folded slot."""
    dlg._set_data(dlg.driver, "18DS115")
    dlg._set_data(dlg.box, "vented")
    dlg._set_data(dlg.alignment, "flat")
    dlg._set_data(dlg.port_kind, "slot")
    dlg._recompute()


def press_a_button(monkeypatch, button, choose=None):
    """Close the dialog of the action by pressing one of its own buttons.

    Only `exec()` is taken away: the dialog is the real one with the real fields, and the
    command that follows it runs as it does when a user presses the button. The dialogs that
    were opened come back, so the test can close them afterwards.
    """
    opened = []

    def show(self):
        opened.append(self)
        if choose is not None:
            choose(self)
        getattr(self, button).click()
        return QDialog.Accepted

    monkeypatch.setattr(speaker_dialogs.SpeakerCabinetDialog, "exec", show, raising=False)
    return opened


def close_dialogs(opened):
    """The dialogs a patched `exec()` left behind, without letting them save their choices."""
    for dlg in opened:
        dlg._leave = lambda: None
        dlg.reject()
        dlg.deleteLater()


def panels_of(dlg):
    """The cabinet the choices of `dlg` stand for, and the panels `speaker_box` cuts from it."""
    built = speaker_box.built_design(speaker_dialogs.design_from_options(dlg.options()))
    return built, [it["label"] for it in speaker_box.design_panels(built)]


def test_the_dialog_alone_builds_a_whole_cabinet_in_the_model(win, no_speaker_settings,
                                                             monkeypatch):
    """From the action to the groups: what the user chose is what comes back, as one group per
    panel of a cabinet that stands in the box it was planned for, in a single undo step."""
    opened = press_a_button(monkeypatch, "b_model", pick_flat_18)
    steps = len(win.doc.undo_stack)
    try:
        win.a_speaker.trigger()
        assert len(opened) == 1
        built, labels = panels_of(opened[0])
        outer = np.asarray(speaker_box.cabinet(built)["outer"], dtype=float)
        groups = list(win.doc.groups)
        dummy_names = [f"Speaker cabinet - {name}"
                       for name, _man in speaker_box.driver_solids(built)]
        want = [f"Speaker cabinet - {label}" for label in labels] + dummy_names
        braces = len(speaker_box.cabinet(built)["braces"])
        assert len(labels) == 8 + braces and len(groups) == len(want)
        assert "Port shelf" in labels and "Port back panel" in labels
        assert [g.name for g in groups] == want
        assert len(win.doc.undo_stack) == steps + 1
        pts = np.asarray([g.bbox() for g in groups[:len(labels)]], dtype=float).reshape(-1, 3)
        origin = pts.min(axis=0)
        assert np.all(pts >= origin - 1e-6)
        assert np.all(pts - origin <= outer + 1e-6)     # the cabinet is no bigger than planned
        win.doc.undo()
        assert len(win.doc.groups) == 0 and len(win.doc.undo_stack) == steps
    finally:
        close_dialogs(opened)


def test_the_dialog_alone_puts_the_panels_and_their_labels_on_the_sheet(win,
                                                                       no_speaker_settings,
                                                                       monkeypatch):
    """The way out to the worksheet: every panel of the cabinet arranged on a big sheet, each
    with its own name engraved on it, in a single undo step. The holes and the engraving
    belong to their panel - the mouth of the slot lies flush with the edge of the baffle -
    so they move along and lie where their panel lies."""
    sheet = big_sheet(win)
    engrave = sheet.default_layer("engrave")
    opened = press_a_button(monkeypatch, "b_sheet", pick_flat_18)
    paths, steps = len(sheet.paths), len(win.doc.undo_stack)
    try:
        win.a_speaker.trigger()
        assert len(opened) == 1
        built, labels = panels_of(opened[0])
        added = list(sheet.paths)[paths:]
        braces = len(speaker_box.cabinet(built)["braces"])
        assert len(labels) == 8 + braces and len(added) and len(win.doc.undo_stack) == steps + 1
        assert "speaker cabinet" in win.hint.text().lower()
        assert "arranged on" in win.hint.text()
        assert nesting.outside_paths(sheet) == []         # nothing hangs outside a sheet
        marked = {int(p.src) for p in added if p.layer == engrave}
        assert marked == set(range(1, len(labels) + 1))   # one name per panel, none twice
        panel = {int(p.src): np.asarray(p.pts, dtype=float) for p in added
                 if int(p.src) in marked and p.filled and p.layer != engrave}
        assert len(panel) == len(labels)                  # every panel came with an outline
        for p in added:
            src = int(p.src)
            if src in panel:
                assert lies_within(p.pts, panel[src]), f"src {src} lies off its own panel"
        win.doc.undo()
        assert len(sheet.paths) == paths and len(win.doc.undo_stack) == steps
    finally:
        close_dialogs(opened)


def test_a_big_cabinet_on_a_big_sheet_is_arranged_in_seconds(win):
    """The search for a place may not turn into a walk over every millimetre of the sheet:
    the baffle with the flush mouth of its slot is arranged as fast as the plain rectangles."""
    dt = sheet_seconds(win, vented_options())
    assert dt is not None
    assert dt < 10.0, f"arranging the panels took {dt:.1f} s"
    assert nesting.outside_paths(win.doc.sheet) == []


def test_the_corner_ports_of_a_big_cabinet_are_arranged_in_seconds(win):
    """Four corner ports take the room of four bevelled corner panels: those are arranged as
    quickly as the six rectangles. A cabinet that is refused tells nothing about a search, so
    the round port of the same driver takes its place."""
    dt = sheet_seconds(win, vented_options(driver="21DS115", port_kind="corners"))
    if dt is None:
        dt = sheet_seconds(win, vented_options(driver="21DS115", port_kind="round"))
    assert dt is not None
    assert dt < 10.0, f"arranging the panels took {dt:.1f} s"
    assert nesting.outside_paths(win.doc.sheet) == []


def test_a_cabinet_without_engraved_names_still_keeps_its_holes_on_the_panel(win):
    """Without names nothing is engraved on a panel, but the holes of the baffle - one of them
    flush with its own edge - still move along with it and nothing hangs outside a sheet."""
    sheet = big_sheet(win)
    engrave = sheet.default_layer("engrave")
    before = len(sheet.paths)
    assert win.make_speaker_sheet(vented_options(labels=False))
    added = list(sheet.paths)[before:]
    assert added and nesting.outside_paths(sheet) == []
    assert not [p for p in added if p.layer == engrave]          # no names at all
    panel = {int(p.src): np.asarray(p.pts, dtype=float) for p in added
             if p.filled and p.layer != engrave}
    braces = len(speaker_box.cabinet(speaker_dialogs.design_from_options(
        vented_options(labels=False)))["braces"])
    assert len(panel) == 8 + braces
    for p in added:
        src = int(p.src)
        if src in panel:
            assert lies_within(p.pts, panel[src]), f"src {src} lies off its own panel"


# ------------------------------------------------------- the standing waves inside the box

def modes_rows(dlg) -> list:
    """The table of standing waves as plain text, so a test can put it beside what the model
    knows without depending on the order of the tabs."""
    return [[dlg.modes.item(r, c).text() for c in range(dlg.modes.columnCount())]
            for r in range(dlg.modes.rowCount())]


def test_the_standing_waves_table_shows_what_the_model_knows(no_speaker_settings):
    """The page is not a picture of a room: every line is a note the model worked out, with the
    cone and the way out of this very cabinet on it, and the line under it is their advice."""
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, "vented")
        dlg._recompute()
        assert dlg.result_tabs.isTabVisible(dlg._modes_tab)
        assert dlg.modes.columnCount() == 9
        assert [dlg.modes.horizontalHeaderItem(c).text() for c in (4, 5, 6, 7)] == [
            speaker_dialogs.tr("Cone"), speaker_dialogs.tr("Mouth"),
            speaker_dialogs.tr("Out"), speaker_dialogs.tr("Heard")]
        found = speaker_modes.heard_modes(dlg.design())
        assert found, "a box of a metre has notes"
        assert dlg.modes.rowCount() == len(found)
        assert modes_rows(dlg) == [[str(round(m["f"])), speaker_modes.trio(m),
                                    speaker_modes.kind_name(m), m["axis"],
                                    f"{m['driver']:.2f}", f"{m['port']:.2f}",
                                    f"{m['out']:.2f}", f"{m['heard']:.2f}",
                                    speaker_dialogs.tr("yes") if m["in_band"]
                                    else speaker_dialogs.tr("no")] for m in found]
        assert dlg.modes_note.text() == " ".join(
            speaker_modes.damping_advice(dlg.design(), found))


def test_a_note_the_box_does_not_ring_with_is_muted(no_speaker_settings):
    """The cone of a driver in the middle of the baffle lies on the node of the note over the
    width, and a box does not ring with a note it neither drives nor lets out: those lines are
    muted so that the ones that matter stand out."""
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, "vented")
        dlg._recompute()
        found = speaker_modes.heard_modes(dlg.design())
        quiet = [r for r, m in enumerate(found) if m["heard"] < speaker_modes.HEARD_MODE]
        loud = [r for r, m in enumerate(found) if m["heard"] >= speaker_modes.HEARD_MODE]
        assert quiet, "the note over the width dies on a cone in the middle of the baffle"
        assert loud, "and the box rings with other notes"
        muted = QColor(theme.color("muted"))
        for r in range(dlg.modes.rowCount()):
            brush = dlg.modes.item(r, 0).foreground()
            if r in quiet:
                assert brush.style() == Qt.SolidPattern and brush.color() == muted
            else:
                assert brush.style() != Qt.SolidPattern


def test_a_sealed_box_is_filled_and_still_damped(no_speaker_settings):
    """A sealed cabinet has no mouth, so its mouth column is empty of numbers, but its notes come
    out through the cone of its own driver: the way out column repeats the cone column, and the
    advice under the table is the advice for the notes the box rings with, ending with the loose
    fill of the summary."""
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, "sealed")
        dlg._recompute()
        assert dlg.result_tabs.isTabVisible(dlg._modes_tab)
        assert dlg.modes.rowCount() > 0
        for r in range(dlg.modes.rowCount()):
            assert dlg.modes.item(r, 5).text() == "0.00", "a sealed box has no mouth"
            assert dlg.modes.item(r, 6).text() == dlg.modes.item(r, 4).text(), \
                "its cone is the only way out it has"
        heard = [float(dlg.modes.item(r, 7).text()) for r in range(dlg.modes.rowCount())]
        assert max(heard) >= speaker_modes.HEARD_MODE, "a sealed box is not silent"
        found = speaker_modes.heard_modes(dlg.design())
        note = dlg.modes_note.text()
        assert note == " ".join(speaker_modes.damping_advice(dlg.design(), found))
        assert speaker_box.damping(dlg.design(), speaker_box.cabinet(dlg.design()))["text"] in note
        assert speaker_dialogs.tr("the cone of the driver itself") in note


@pytest.mark.parametrize("box", ("front_horn", "tapped_horn", speaker_dialogs.HORN_TOP_BOX))
def test_a_horn_has_no_standing_waves_page(no_speaker_settings, box):
    """A driver on a flare has no box of its own to ring in, so the page would promise notes
    that were never worked out; the plain top does keep it, for the box of its woofer."""
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, box)
        dlg._recompute()
        assert not dlg.result_tabs.isTabVisible(dlg._modes_tab)
        assert dlg.mode_map.mode is None, "and no map of notes that were never worked out"


def test_a_box_that_cannot_be_worked_out_says_so_rather_than_crash(no_speaker_settings,
                                                                   monkeypatch):
    """The table is rebuilt while the user turns the fields; a cabinet that is being changed
    under its hands may not take the dialog with it, and an older answer may not stay on screen."""
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, "vented")
        dlg._recompute()
        assert dlg.modes.rowCount() > 0

        def refuse(design):
            raise ValueError("no inside at all")

        monkeypatch.setattr(speaker_modes, "heard_modes", refuse)
        dlg._recompute()
        assert dlg.modes.rowCount() == 0
        assert "no inside at all" in dlg.modes_note.text()
        assert dlg.summary.rowCount() > 0, "the rest of the page keeps its numbers"


def map_trio(dlg) -> str:
    """The note the pressure map of the dialog draws, as the trio of it, and "" when it draws
    none."""
    mode = dlg.mode_map.mode
    return "" if mode is None else speaker_modes.trio(mode)


def map_colours(dlg) -> set:
    """The colours the map is painted with, sampled over the whole widget: a map that is really
    there carries the blue and the red of the pressure, the white where it is nil, the purple of
    the cone and the dark of the nodes, and a blank sheet carries none of them."""
    px = _pixels(dlg.mode_map)[::3, ::3, :3].reshape(-1, 3)
    return {tuple(int(v) for v in row) for row in px}


def test_the_map_draws_the_note_that_is_selected(no_speaker_settings):
    """The map under the table is the note of the row that is selected, over the two cuts of this
    very cabinet with the cone on them.  It starts with the note the box rings loudest with, and
    another row draws another note."""
    for box in ("sealed", "vented"):
        with speaker_dialog() as dlg:
            dlg._set_data(dlg.box, box)
            dlg._recompute()
            found = speaker_modes.heard_modes(dlg.design())
            cab = speaker_box.cabinet(dlg.design())
            assert dlg.modes.rowCount() == len(found) > 1
            best = max(range(len(found)), key=lambda r: float(found[r]["heard"]))
            assert dlg.modes.currentRow() == best, \
                f"a {box} box starts with the note that comes out the most"
            assert map_trio(dlg) == speaker_modes.trio(found[best])
            assert dlg.mode_map.inner == tuple(float(v) for v in cab["inner"])
            assert dlg.mode_map.cones, "the cone of the driver is on the map"
            assert any(dlg.mode_map.peaks), "and so are the places where its air moves"
            other = next(r for r in range(len(found)) if r != best)
            dlg.modes.selectRow(other)
            assert map_trio(dlg) == speaker_modes.trio(found[other])
            assert dlg.mode_map.mode["n"] == found[other]["n"]


def test_the_map_of_two_notes_is_two_pictures(no_speaker_settings):
    """The map is a picture and not a label: it is painted with the pressure of the note over the
    two cuts of the box, and two notes that are not the same do not paint the same pixels."""
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, "vented")
        dlg._recompute()
        dlg.mode_map.resize(520, 210)
        assert dlg.modes.rowCount() > 1
        assert len(map_colours(dlg)) > 8, "a blank sheet has no blue, no red and no white in it"
        first = 0
        second = next(r for r in range(dlg.modes.rowCount())
                      if dlg.modes.item(r, 1).text() != dlg.modes.item(first, 1).text())
        dlg.modes.selectRow(first)
        one = _pixels(dlg.mode_map)
        dlg.modes.selectRow(second)
        two = _pixels(dlg.mode_map)
        assert one.shape == two.shape
        changed = int(np.count_nonzero(np.any(one != two, axis=-1)))
        assert changed > 0.02 * one.shape[0] * one.shape[1], \
            f"rows {first} and {second} paint the same picture: {changed} pixels differ"


def test_a_box_without_notes_to_draw_says_so_rather_than_paint_one(no_speaker_settings,
                                                                   monkeypatch):
    """An empty table has no note to draw the pressure of, and the widget says so in words instead
    of painting a box of nothing."""
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, "vented")
        dlg._recompute()
        dlg.mode_map.resize(520, 210)
        assert map_trio(dlg) != ""
        monkeypatch.setattr(speaker_modes, "heard_modes", lambda design: [])
        dlg._recompute()
        assert dlg.modes.rowCount() == 0
        assert dlg.mode_map.mode is None
        assert dlg.mode_map.message == speaker_dialogs.tr("No standing waves to draw.")
        assert not dlg.mode_map.grab().isNull()
        rgb = _pixels(dlg.mode_map)[..., :3].astype(int)
        assert int(np.count_nonzero(rgb.max(axis=-1) - rgb.min(axis=-1) > 40)) == 0, \
            "no pressure colour without a note to draw"


def test_the_map_of_what_is_not_there_is_no_reason_to_fall_over(no_speaker_settings):
    """A widget of the map is asked for a note, a box, the cones, the mouths and the places where
    the air moves; what is not there, is letters, a cone of no size or a box that has collapsed is
    left out instead of breaking the page."""
    w = speaker_dialogs.ModeMapWidget()
    w.resize(420, 200)
    w.set_mode({"n": (1, 0, 0), "f": 100.0, "heard": 0.5}, (600.0, 400.0, 300.0),
               [(300.0, 150.0, 80.0)], [(300.0, 0.0, 20.0)], [[300.0], [], []])
    assert w.mode["n"] == (1, 0, 0) and w.inner == (600.0, 400.0, 300.0)
    assert w.cones == [(300.0, 150.0, 80.0)] and w.mouth == [(300.0, 0.0, 20.0)]
    assert w.peaks == ((300.0,), (), ())
    assert not w.grab().isNull()
    w.set_mode({"n": (1, 0, 0)}, (0.0, 0.0, 0.0), [(1.0, 2.0)], ["a"], [[], [None, 3.0], []],
               message="nothing to draw")
    assert w.inner == (0.0, 0.0, 0.0), "a box that has collapsed is a box of nothing"
    assert w.cones == [] and w.mouth == [] and w.peaks == ((), (3.0,), ())
    assert not w.grab().isNull()
    w.set_mode({"f": 100.0})
    assert w.mode is None, "a note without numbers is no note"
    assert not w.grab().isNull()
# ------------------------------------------------------- several subs together

def set_arrangement(dlg, layout, boxes=2, spacing=0, target=63):
    """The Arrangement page as the hand leaves it: this layout, this many boxes, this spacing -
    0 is the spacing of the rule - aimed at this frequency."""
    for i in range(dlg.arr_layout.count()):
        if dlg.arr_layout.itemData(i) == layout:
            dlg.arr_layout.setCurrentIndex(i)
    dlg.arr_n.setValue(boxes)
    dlg.arr_spacing.setValue(spacing)
    dlg.arr_target.setValue(target)
    dlg._recompute()


def arrangement_rows(dlg) -> list:
    """The table of the arrangement as plain text, so a test can put it beside what the model
    knows without depending on the order of the tabs."""
    return [[dlg.arr_settings.item(r, c).text() for c in range(dlg.arr_settings.columnCount())]
            for r in range(dlg.arr_settings.rowCount())]


@pytest.mark.parametrize("box, shown", (("sealed", True), ("vented", True),
                                        ("front_horn", True), ("tapped_horn", True),
                                        (speaker_dialogs.TOP_BOX, False),
                                        (speaker_dialogs.HORN_TOP_BOX, False)))
def test_which_kinds_get_an_arrangement_page(no_speaker_settings, box, shown):
    """A box, a horn and a passive box stand on a stage and are placed as a stack of subs; a
    two-way top is one box per branch and has no stack to place, so its page would promise a
    cardioid that cannot be built out of it."""
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, box)
        dlg._recompute()
        assert dlg.result_tabs.isTabVisible(dlg._arrangement_tab) == shown


def test_the_arrangement_page_is_the_stack_the_fields_ask_for(no_speaker_settings):
    """A cardioid of two boxes in front and one behind: the table is the DSP of that stack, with
    the rear box turned round, delayed by its spacing and trimmed, the curve and the pattern are
    the ones the model works out for it, and the line under it says what the stack does with it."""
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, "vented")
        dlg._recompute()
        assert dlg.result_tabs.isTabVisible(dlg._arrangement_tab)
        set_arrangement(dlg, "cardioid", 2, 600, 63)
        c = speaker_array.sound_speed(dlg.design())
        boxes = speaker_array.build("cardioid", 2, 0.6, 63.0, c,
                                    speaker_array.depth_mm(dlg.design()))
        assert [dlg.arr_settings.horizontalHeaderItem(col).text()
                for col in range(dlg.arr_settings.columnCount())] == [
            speaker_array.tr(word) for word in speaker_array.SETTINGS_HEAD]
        assert arrangement_rows(dlg) == [[str(text) for text in
                                          speaker_array.settings_cells(row)]
                                         for row in speaker_array.settings(boxes)]
        assert dlg.arr_note.text() == speaker_array.summary(boxes, 63.0, c)
        curves = dlg.arr_graph.curves
        assert np.allclose(curves["freqs"], np.geomspace(speaker_array.BAND_LO,
                                                         speaker_array.BAND_HI, 181))
        assert np.allclose(curves["f2b"], speaker_array.front_to_back(boxes, curves["freqs"], c))
        assert [label for label, _colour, _levels in dlg.arr_polar.series] == [
            f"{f:g}" for f in speaker_array.POLAR_FREQS]
        for label, _colour, levels in dlg.arr_polar.series:
            assert np.allclose(levels, speaker_array.polar(boxes, float(label),
                                                           dlg.arr_polar.angles, c))


def test_the_delays_of_the_row_follow_its_spacing(no_speaker_settings):
    """The rule of an end-fire row is one spacing of delay per box and the places of the row, and
    the rear box of a cardioid is delayed by its spacing over the speed of sound: turn the field
    and the table follows, because those are the numbers the DSP has to be set to for the places
    the hand chose."""
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, "vented")
        dlg._recompute()
        c = speaker_array.sound_speed(dlg.design())
        for spacing in (400, 900):
            set_arrangement(dlg, "endfire", 4, spacing, 63)
            rows = arrangement_rows(dlg)
            assert [row[1] for row in rows] == [f"{(i - 1.5) * spacing:.0f}" for i in range(4)]
            assert [row[4] for row in rows] == [f"{i * spacing / c:.2f}" for i in range(4)]
        set_arrangement(dlg, "cardioid", 2, 700, 63)
        rows = arrangement_rows(dlg)
        assert rows[-1][1] == "-700"
        assert rows[-1][3] == speaker_array.facing_name("back")
        assert rows[-1][4] == f"{700.0 / c:.2f}"
        assert rows[-1][5] == "-1"
        assert [row[4] for row in rows[:-1]] == ["0.00", "0.00"]


def test_the_default_button_fills_in_the_spacing_of_the_rule(no_speaker_settings):
    """0 in the spacing is the spacing of the rule; the button puts that number in the field so
    that the hand can nudge it from there: the depth of the cabinet for a cardioid, the wavelength
    of the target over twice the number of boxes for an end-fire row."""
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, "vented")
        dlg._recompute()
        c = speaker_array.sound_speed(dlg.design())
        depth = speaker_array.depth_mm(dlg.design())
        assert depth > 0.0, "a vented box has a depth of its own"
        set_arrangement(dlg, "cardioid", 2, 0, 63)
        dlg.b_arr_default.click()
        assert dlg.arr_spacing.value() == round(depth)
        set_arrangement(dlg, "endfire", 4, 0, 63)
        dlg.b_arr_default.click()
        assert dlg.arr_spacing.value() == round(1000.0 * c / (2.0 * 4 * 63.0))


def test_the_copy_button_puts_the_table_of_the_arrangement_on_the_clipboard(no_speaker_settings):
    """The numbers are typed into a DSP by hand: the button puts the table on the clipboard as a
    table, with a tab between the columns and the head of the columns on the first line, so that
    it lands in a spreadsheet the way it stands on the page."""
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, "vented")
        dlg._recompute()
        set_arrangement(dlg, "cardioid", 2, 600, 63)
        c = speaker_array.sound_speed(dlg.design())
        boxes = speaker_array.build("cardioid", 2, 0.6, 63.0, c,
                                    speaker_array.depth_mm(dlg.design()))
        QApplication.clipboard().clear()
        dlg.b_arr_copy.click()
        assert QApplication.clipboard().text() == speaker_array.settings_text(
            speaker_array.settings(boxes))
        lines = QApplication.clipboard().text().split("\n")
        assert lines[0].split("\t") == [speaker_array.tr(word)
                                        for word in speaker_array.SETTINGS_HEAD]
        assert len(lines) == 1 + len(boxes)


def test_an_arrangement_that_cannot_be_worked_out_says_so(no_speaker_settings, monkeypatch):
    """The page is rebuilt while the hand turns the fields; a stack that cannot be worked out may
    not take the dialog with it, and the rest of the page keeps its numbers."""
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, "vented")
        dlg._recompute()
        set_arrangement(dlg, "cardioid", 2, 600, 63)
        assert dlg.arr_settings.rowCount() == 3

        def refuse(_boxes, _freq, _angles, _c):
            raise ValueError("no pattern for that")

        monkeypatch.setattr(speaker_array, "polar", refuse)
        dlg._recompute()
        assert "no pattern for that" in dlg.arr_note.text()
        assert dlg.arr_settings.rowCount() == 0
        assert not dlg.b_arr_copy.isEnabled()
        assert dlg.summary.rowCount() > 0, "the rest of the page keeps its numbers"


def test_a_cabinet_that_cannot_be_built_clears_the_arrangement_too(no_speaker_settings,
                                                                   monkeypatch):
    """The fields ask for no cabinet: every page is cleared with a word about it and the
    arrangement is no exception - a table of delays for a stack that was never worked out would
    be an answer to a question nobody asked."""
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, "vented")
        dlg._recompute()
        set_arrangement(dlg, "cardioid", 2, 600, 63)
        assert dlg.arr_settings.rowCount() == 3

        def refuse(_options):
            raise ValueError("no cabinet at all")

        monkeypatch.setattr(speaker_dialogs, "design_and_response", refuse)
        dlg._recompute()
        assert dlg.arr_settings.rowCount() == 0
        assert dlg.arr_note.text() == ""
        assert not dlg.b_arr_copy.isEnabled()
        assert dlg.arr_graph.curves is None and dlg.arr_polar.series == ()


# ------------------------------------------------------- what it costs to build

def cost_rows(dlg) -> list:
    """The shopping table as plain text, so a test can put it beside what the module says."""
    return [[dlg.costs.item(r, c).text() for c in range(dlg.costs.columnCount())]
            for r in range(dlg.costs.rowCount())]


def set_sheet(dlg, key):
    """The Costs page on another board: the panels are laid out on this one from now on."""
    for i in range(dlg.kit_sheet.count()):
        if dlg.kit_sheet.itemData(i) == key:
            dlg.kit_sheet.setCurrentIndex(i)
    dlg._recompute()


@pytest.mark.parametrize("box, priced", (("sealed", True), ("vented", True),
                                         ("front_horn", False),
                                         (speaker_dialogs.TOP_BOX, True),
                                         (speaker_dialogs.HORN_TOP_BOX, False)))
def test_every_kind_gets_a_costs_page(no_speaker_settings, box, priced):
    """A cabinet of any kind is built from boards, screws, glue and damping, so the page is
    there for all of them.  A box is priced as it stands and a top as the woofer box it stands
    on; a horn is no box of one board and `speaker_kit` has no design to price for it, so the
    page says so instead of showing a wrong list."""
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, box)
        dlg._recompute()
        assert dlg.result_tabs.isTabVisible(dlg._costs_tab)
        if priced:
            assert dlg.costs.rowCount() > 0
            assert dlg.b_kit_copy.isEnabled()
        else:
            assert dlg.kit_note.text() == speaker_dialogs.tr(
                "There are no costs to show for this cabinet.")
            assert dlg.costs.rowCount() == 0
            assert not dlg.b_kit_copy.isEnabled()


def test_the_costs_of_a_top_are_the_woofer_box_it_stands_on(no_speaker_settings):
    """A two-way top is a woofer box with a waveguide on it, and the waveguide is printed and
    the crossover electronics; the wood of the top is the box, so the page prices the woofer
    box - which is what `speaker_kit` can price - and not the top itself."""
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, speaker_dialogs.TOP_BOX)
        dlg._recompute()
        rows = speaker_kit.shopping(speaker_top.box_design(dlg.design()))
        assert cost_rows(dlg) == [[str(row["item"]), f"{row['qty']:g}", str(row["unit"]),
                                   f"€ {row['unit_price']:.2f}", f"€ {row['total']:.2f}"]
                                  for row in rows]
        assert dlg.kit_total.text() == speaker_dialogs.tr(
            "Total {money} (drivers not priced)").format(
                money=f"€ {speaker_kit.total(rows):.2f}")


def test_the_costs_page_is_the_shopping_list_at_the_prices_that_stand(no_speaker_settings):
    """One row per thing `speaker_kit.shopping` says, at the price of that thing, the boards
    under the table per thickness and the total - with the drivers left out of the money
    because their price is 0 until the hand fills one in."""
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, "vented")
        dlg._recompute()
        rows = speaker_kit.shopping(dlg.design())
        assert cost_rows(dlg) == [[str(row["item"]), f"{row['qty']:g}", str(row["unit"]),
                                   f"€ {row['unit_price']:.2f}", f"€ {row['total']:.2f}"]
                                  for row in rows]
        words = [speaker_dialogs.tr("{n} sheet(s) of {t} mm {material}, {w} % waste").format(
                     n=g["sheets"], t=f"{g['thickness']:g}", material=g["material"],
                     w=round(g["waste_pct"]))
                 for g in speaker_kit.sheets(dlg.design())]
        assert dlg.kit_note.text() == "\n".join(words)
        assert dlg.kit_total.text() == speaker_dialogs.tr(
            "Total {money} (drivers not priced)").format(
                money=f"€ {speaker_kit.total(rows):.2f}")


def test_a_typed_price_prices_the_list_again_and_stays(no_speaker_settings):
    """The board price is typed over in the table: from then on the list is priced with it,
    the total on the page follows, and the price stays in the settings when the dialog closes
    and comes back."""
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, "vented")
        dlg._recompute()
        before = speaker_kit.total(speaker_kit.shopping(dlg.design()))
        dlg.costs.item(0, 3).setText("€ 120.00")
        assert dlg._kit_prices["sheet_birch"] == 120.0
        after = speaker_kit.total(speaker_kit.shopping(dlg.design(), dlg._kit_prices))
        assert after > before
        assert dlg.kit_total.text() == speaker_dialogs.tr(
            "Total {money} (drivers not priced)").format(money=f"€ {after:.2f}")
        dlg.reject()
    with speaker_dialog() as dlg:
        assert dlg._kit_prices["sheet_birch"] == 120.0
        dlg._set_data(dlg.box, "vented")
        dlg._recompute()
        assert dlg.costs.item(0, 3).text() == "€ 120.00"


def test_a_price_that_is_no_price_leaves_the_old_one_standing(no_speaker_settings):
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, "vented")
        dlg._recompute()
        dlg.costs.item(0, 3).setText("€ approx")
        assert dlg.costs.item(0, 3).text() == f"€ {speaker_kit.DEFAULT_PRICES['sheet_birch']:.2f}"
        assert dlg._kit_prices["sheet_birch"] == speaker_kit.DEFAULT_PRICES["sheet_birch"]


def test_a_smaller_board_needs_more_of_them(no_speaker_settings):
    """The panels are the same on every board, so the half sheet of 1220 x 610 needs more
    boards than the full one, and the page says so."""
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, "vented")
        dlg._recompute()
        big = int(dlg.kit_note.text().split("\n")[0].split(" ")[0])
        assert big > 0
        set_sheet(dlg, "1220x610")
        small = int(dlg.kit_note.text().split("\n")[0].split(" ")[0])
        assert small > big


def test_reset_prices_takes_the_defaults_back(no_speaker_settings):
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, "vented")
        dlg._recompute()
        dlg.costs.item(0, 3).setText("€ 120.00")
        assert dlg._kit_prices["sheet_birch"] == 120.0
        dlg.b_kit_reset.click()
        assert dlg._kit_prices == dict(speaker_kit.DEFAULT_PRICES)
        assert dlg.costs.item(0, 3).text() == f"€ {speaker_kit.DEFAULT_PRICES['sheet_birch']:.2f}"
        rows = speaker_kit.shopping(dlg.design())
        assert dlg.kit_total.text() == speaker_dialogs.tr(
            "Total {money} (drivers not priced)").format(
                money=f"€ {speaker_kit.total(rows):.2f}")


def test_copy_puts_the_shopping_list_on_the_clipboard(no_speaker_settings):
    """The list goes to the shop or into a mail as a table, with a tab between the columns."""
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, "vented")
        dlg._recompute()
        rows = speaker_kit.shopping(dlg.design(), dlg._kit_prices)
        QApplication.clipboard().clear()
        dlg.b_kit_copy.click()
        assert QApplication.clipboard().text() == speaker_kit.as_text(rows)


def test_a_cabinet_that_cannot_be_built_clears_the_costs_too(no_speaker_settings, monkeypatch):
    """No cabinet, no shopping list: a page of prices for a cabinet that was never worked out
    would be an answer to a question nobody asked."""
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, "vented")
        dlg._recompute()
        assert dlg.costs.rowCount() > 0

        def refuse(_options):
            raise ValueError("no cabinet at all")

        monkeypatch.setattr(speaker_dialogs, "design_and_response", refuse)
        dlg._recompute()
        assert dlg.costs.rowCount() == 0
        assert dlg.kit_note.text() == "" and dlg.kit_total.text() == ""
        assert not dlg.b_kit_copy.isEnabled()


# ------------------------------------------------------------------ the printed hardware

def test_the_print_hardware_button_is_disabled_without_a_window(no_speaker_settings):
    """The dialog on its own has no window to put the hardware in, so the button says so."""
    with speaker_dialog() as dlg:
        assert not dlg.b_hardware.isEnabled()
        assert dlg.b_hardware.toolTip()
        assert dlg.b_hardware.text() == "Print hardware..."


def test_the_print_hardware_button_opens_the_small_dialog_and_keeps_its_values(
        win, no_speaker_settings, monkeypatch):
    """OK puts the corner protectors and the feet of this cabinet in the window, under the name
    of the cabinet, and the values of the small dialog stay with the choices of the cabinet
    dialog: the next time it opens, they stand in the fields again."""
    made = []
    monkeypatch.setattr(win, "make_cabinet_hardware", lambda options: made.append(options))
    small = []

    def fill_and_accept(dlg):
        small.append(dlg)
        dlg.corners.setValue(6)
        dlg.edge.setValue(50.0)
        dlg.feet.setValue(2)
        dlg.foot_h.setValue(15.0)
        return QDialog.Accepted

    monkeypatch.setattr(speaker_dialogs.CabinetHardwareDialog, "exec", fill_and_accept)
    opened = []

    def open_cabinet(dlg):
        opened.append(dlg)
        dlg.b_hardware.click()
        return QDialog.Rejected

    monkeypatch.setattr(speaker_dialogs.SpeakerCabinetDialog, "exec", open_cabinet)
    win.a_speaker.trigger()
    assert len(opened) == 1 and len(small) == 1, "the small dialog did not open"
    assert len(made) == 1, "OK did not call the window"
    o = made[0]
    assert (o["corners"], o["edge"], o["wall"], o["feet"], o["foot_d"], o["foot_h"]) == \
        (6, 50.0, 3.0, 2, 40.0, 15.0)
    assert o["name"] == "Speaker Cabinet", o["name"]
    close_dialogs(opened)

    # the second time round the fields come back with the values that were kept
    small.clear()
    opened.clear()
    monkeypatch.setattr(speaker_dialogs.CabinetHardwareDialog, "exec",
                        lambda dlg: (small.append(dlg), QDialog.Rejected)[1])
    win.a_speaker.trigger()
    assert len(opened) == 1 and len(small) == 1, "the small dialog did not open again"
    assert (small[0].corners.value(), small[0].edge.value(), small[0].wall.value(),
            small[0].feet.value(), small[0].foot_d.value(), small[0].foot_h.value()) == \
        (6, 50.0, 3.0, 2, 40.0, 15.0)
    close_dialogs(opened)


# ------------------------------------------------------- the order to build it in

def build_rows(dlg) -> list:
    """The build order list as plain text, so a test can put it beside what the module says."""
    return [dlg.build_list.item(r).text() for r in range(dlg.build_list.count())]


def numbered(steps) -> list:
    """The steps as the list shows them: the number and the title of every step."""
    return [f'{step["n"]}. {step["title"]}' for step in steps]


def test_the_build_page_lists_the_steps_of_the_cabinet(no_speaker_settings):
    """The page is the build order of `speaker_build` for this cabinet: one row per step, the
    last one - the drivers - selected, its text beside the exploded picture of the panels it
    places, and the whole order ready for the clipboard."""
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, "vented")
        dlg._recompute()
        assert dlg.result_tabs.isTabVisible(dlg._build_tab)
        assert dlg.result_tabs.tabText(dlg._build_tab) == speaker_dialogs.tr("Build order")
        steps = speaker_build.steps(dlg.design())
        assert build_rows(dlg) == numbered(steps)
        assert dlg.build_list.currentRow() == len(steps) - 1
        assert dlg.build_text.text() == steps[-1]["text"]
        assert len(dlg.build_view.solids) == len(speaker_box.design_panels(dlg.design()))
        assert dlg.b_build_copy.isEnabled()


def test_another_step_changes_the_text_and_the_picture(no_speaker_settings):
    """Choosing a row shows that step and only that step: its text, and the panels placed up
    to and including it - one panel for the first step, the whole box for the last."""
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, "sealed")
        dlg._recompute()
        steps = speaker_build.steps(dlg.design())
        last_text = dlg.build_text.text()
        last_pixels = _pixels(dlg.build_view)
        assert len(dlg.build_view.solids) == len(steps[-1]["panels"])
        dlg.build_list.setCurrentRow(0)
        assert dlg.build_text.text() == steps[0]["text"]
        assert dlg.build_text.text() != last_text
        assert len(dlg.build_view.solids) == len(steps[0]["panels"]) == 1
        assert not np.array_equal(_pixels(dlg.build_view), last_pixels)


def test_copy_puts_the_numbered_steps_on_the_clipboard(no_speaker_settings):
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, "vented")
        dlg._recompute()
        QApplication.clipboard().setText("")
        dlg.b_build_copy.click()
        text = QApplication.clipboard().text()
        assert text == speaker_build.steps_text(speaker_build.steps(dlg.design()))
        assert text.splitlines()[0] == f'1. {speaker_build.steps(dlg.design())[0]["title"]}'


def test_a_top_is_built_as_the_woofer_box_it_stands_on(no_speaker_settings):
    """A two-way top is a woofer box with a waveguide on it, so its build order is the one of
    that box - the design the Costs page works with - and not of the top itself."""
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, speaker_dialogs.TOP_BOX)
        dlg._recompute()
        design = speaker_top.box_design(dlg.design())
        steps = speaker_build.steps(design)
        assert build_rows(dlg) == numbered(steps)
        assert dlg.build_text.text() == steps[-1]["text"]
        assert len(dlg.build_view.solids) == len(speaker_box.design_panels(design))


def test_a_horn_gets_the_order_that_names_no_panel(no_speaker_settings):
    """A horn has no panels `speaker_box` indexes, so the page shows the generic order of
    `speaker_build` and no picture, rather than an empty list."""
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, "front_horn")
        dlg._recompute()
        assert build_rows(dlg) == numbered(speaker_build.steps(dlg.design()))
        assert dlg.build_view.solids == ()
        assert dlg.b_build_copy.isEnabled()


def test_a_cabinet_that_cannot_be_built_clears_the_build_page(no_speaker_settings):
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, "vented")
        dlg._recompute()
        assert build_rows(dlg)
        dlg._fail("no cabinet here")
        assert build_rows(dlg) == []
        assert dlg.build_text.text() == ""
        assert dlg.build_view.solids == ()
        assert not dlg.b_build_copy.isEnabled()


def test_a_build_order_that_cannot_be_worked_out_says_so_and_keeps_the_tab(no_speaker_settings,
                                                                           monkeypatch):
    """The model must never crash the dialog: an order that raises leaves the page with a word
    on it, and the tab stays where the hand can read it."""
    def boom(design):
        raise RuntimeError("no order today")

    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, "vented")
        dlg._recompute()
        monkeypatch.setattr(speaker_build, "steps", boom)
        dlg._recompute()
        assert dlg.result_tabs.isTabVisible(dlg._build_tab)
        assert build_rows(dlg) == []
        assert dlg.build_text.text() == speaker_dialogs.tr(
            "There is no build order for this cabinet.")
        assert dlg.build_view.solids == ()
        assert not dlg.b_build_copy.isEnabled()
