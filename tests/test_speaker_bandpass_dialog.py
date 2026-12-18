"""The bandpass subwoofer as a cabinet type of the "Speaker Cabinet…" dialog.

``speaker_bandpass`` and ``speaker_bandpass_cab`` are tested on their own; this file is about
the way the dialog hands them to the hand and back: the type in the combo box, the page with
its two chambers and their ports, the curves and the numbers of the model, the cut list of the
boards, the choices that come back with the next cabinet, and the solids that stand in the
3D model. As in ``test_speaker_dialog`` every test starts from empty ``speaker_`` settings.

Run with:  python -m pytest tests/test_speaker_bandpass_dialog.py
"""
import contextlib
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import manifold3d as mf  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import (speaker_bandpass, speaker_bandpass_cab, speaker_dialogs,  # noqa: E402
                    window_sheet)
from volura.i18n import tr  # noqa: E402
from volura.settings import qsettings  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])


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
    w.set_mode("3d")
    yield w
    w.doc.dirty = False
    w.close()


@contextlib.contextmanager
def bandpass_dialog():
    """A dialog with the bandpass chosen and computed, that closes without letting its choices
    leak into the next test."""
    dlg = speaker_dialogs.SpeakerCabinetDialog(None)
    try:
        dlg._set_data(dlg.box, speaker_dialogs.BANDPASS_BOX)
        dlg._recompute()
        yield dlg
    finally:
        dlg._leave = lambda: None
        dlg.reject()
        dlg.deleteLater()


def bandpass_options(**changes):
    """A bandpass with everything at automatic, as the fields of its page start."""
    o = speaker_dialogs.defaults()
    o.update({"box": speaker_dialogs.BANDPASS_BOX, "bp_kind": "4th", "mode": "sheet"})
    o.update(changes)
    return o


def graph_tab(key: str) -> int:
    """The number of the tab of one of the graphs, so a test does not depend on their order."""
    return next(i for i, (k, _label, _unit) in enumerate(speaker_dialogs.GRAPHS) if k == key)


def summary(dlg) -> dict:
    """The numbers under the graph, as {name: value}."""
    return {str(dlg.summary.item(r, 0).text()): str(dlg.summary.item(r, 1).text())
            for r in range(dlg.summary.rowCount())}


def valid(man) -> bool:
    """Whether a solid of the preview is a manifold that holds air."""
    return (man.status() == mf.Error.NoError and not man.is_empty() and man.volume() > 0.0)


# ------------------------------------------------------------------ the page

def test_the_bandpass_type_comes_after_the_tops():
    """The type is in the combo box, under the two tops, and its page is the one that shows."""
    assert speaker_dialogs.BANDPASS_BOX == "bandpass"
    keys = [data for data, _label in speaker_dialogs.BOX_CHOICES]
    assert keys[-1] == speaker_dialogs.BANDPASS_BOX
    assert keys[-2] == speaker_dialogs.HORN_TOP_BOX
    with bandpass_dialog() as dlg:
        assert dlg.tabs.isTabVisible(dlg._bandpass_tab)
        assert not dlg.tabs.isTabVisible(dlg._port_tab)
        assert not dlg.tabs.isTabVisible(dlg._horn_tab)
        assert not dlg.tabs.isTabVisible(dlg._top_tab)
        assert not dlg.tabs.isTabVisible(dlg._dsp_tab)
        assert not dlg.result_tabs.isTabVisible(dlg._parts_tab)
        # what the cabinet page asks of a box of part 1 has nothing to say about a bandpass
        assert not dlg.alignment.isEnabled() and not dlg.vb.isEnabled()
        assert dlg.bp_vr.isEnabled() and dlg.bp_fb.isEnabled()
        assert dlg.bp_vr.specialValueText() == "automatic"
        assert not dlg.bp_vr.minimum()


def test_the_bandpass_draws_its_curve_and_its_numbers():
    """The whole route of a bandpass through the dialog: a curve that is finite and peaks in
    the band a subwoofer plays, the numbers of its two chambers and the boards of its cabinet."""
    with bandpass_dialog() as dlg:
        assert dlg._error == ""
        curves = dlg.curves()
        assert curves is not None
        spl = np.asarray(curves["spl"], dtype=float)
        assert spl.size > 2 and np.all(np.isfinite(spl))
        freqs = np.asarray(curves["freqs"], dtype=float)
        peak = float(freqs[int(np.argmax(spl))])
        assert 30.0 < peak < 150.0, f"the peak of a bandpass lies outside the bass, at {peak}"
        assert dlg.summary.rowCount() > 0
        assert dlg._cuts and all(r["width"] > 0 and r["height"] > 0 for r in dlg._cuts)
        assert not any(str(v).lower() == "nan" for r in dlg._cuts for v in r.values())
        assert dlg.bp_note.text()
        # a bandpass has neither the maximum of a box nor a phase or a force of its cone
        for key in ("max_spl", "phase_deg", "delay_ms", "force_n", "current_a", "baffle_db"):
            assert not dlg.graph_tabs.isTabVisible(graph_tab(key))
        for key in ("spl", "excursion_mm", "port_ms", "impedance"):
            assert dlg.graph_tabs.isTabVisible(graph_tab(key))


def test_the_response_of_a_bandpass_carries_no_note_about_a_gray_line(no_speaker_settings):
    """The gray line is the cabinet as it stands without the filters of a crossover; a bandpass
    has no crossover and its curve carries no filters, so the note under the response stays
    away. A box of part 1 keeps its note."""
    words = tr("The gray line is the cabinet without the filters of the crossover.")
    with bandpass_dialog() as dlg:
        dlg.graph_tabs.setCurrentIndex(graph_tab("spl"))
        dlg._draw()
        assert dlg.graph._no_filter() is None
        assert words not in dlg.graph_note.text()
        dlg._set_data(dlg.box, "vented")
        dlg._recompute()
        dlg.graph_tabs.setCurrentIndex(graph_tab("spl"))
        dlg._draw()
        assert words in dlg.graph_note.text()


def test_the_rear_tuning_and_the_horn_fields_follow_the_kind():
    """A 4th order has no rear port and no horn; a 6th order has its rear tuning and the horn
    kind the length and the mouth of its duct."""
    with bandpass_dialog() as dlg:
        dlg._set_data(dlg.bp_kind, "4th")
        assert dlg.bp_fr.isHidden() and dlg.bp_ar.isHidden()
        assert dlg.bp_length.isHidden() and dlg.bp_mouth.isHidden()
        dlg._set_data(dlg.bp_kind, "6th")
        assert not dlg.bp_fr.isHidden() and not dlg.bp_ar.isHidden()
        assert dlg.bp_length.isHidden()
        dlg._set_data(dlg.bp_kind, "horn")
        assert dlg.bp_fr.isHidden()
        assert not dlg.bp_length.isHidden() and not dlg.bp_mouth.isHidden()
        dlg._recompute()
        assert dlg._error == "", dlg.warnings()


def test_the_warnings_of_the_box_stand_under_the_graph():
    """A port that stands longer than its chamber is no box anybody builds, and the sentence
    `speaker_bandpass_cab` says about it is what the user reads."""
    with bandpass_dialog() as dlg:
        dlg.bp_vf.setValue(4.0)              # a front chamber no port of any length fits in
        dlg.bp_af.setValue(4000.0)           # and a wide one is a long one
        dlg._recompute()
        built = speaker_bandpass.rules(speaker_dialogs.design_from_options(dlg.options()))
        want = speaker_bandpass_cab.warnings(built)
        assert dlg.warnings()[:len(want)] == list(want)
        assert dlg.warn_note.text()


def test_the_long_front_port_of_the_default_sixth_is_folded_and_said_so(no_speaker_settings):
    """The default driver at the 6th order asks for a front port of over a metre in a chamber
    of two hundred millimetres, so `speaker_bandpass_cab` folds it into a slot that fits; the
    summary then says the port is folded, and no warning is left about it."""
    with bandpass_dialog() as dlg:
        dlg._set_data(dlg.bp_kind, "6th")
        dlg._recompute()
        built = speaker_dialogs.bandpass_built(
            speaker_dialogs.design_from_options(dlg.options()))
        cab = speaker_bandpass_cab.cabinet(built)
        front = next(p for p in cab["ports"] if p["chamber"] == "front")
        assert front["length"] > cab["front_h"], "this test needs a port longer than its chamber"
        assert front["kind"] == "slot" and front["used"] > 1 and front["fits"]
        text = summary(dlg)[str(tr("Port of the {chamber}").format(chamber=tr("front chamber")))]
        assert text.endswith(", " + str(tr("folded")))
        assert not any("port" in str(w).lower() for w in dlg.warnings())


# ------------------------------------------------------------------ the cut list

def test_the_cut_list_is_the_cut_list_of_the_bandpass_cabinet(no_speaker_settings):
    """The rows for the saw are the panels of `speaker_bandpass_cab`, board for board."""
    o = bandpass_options()
    rows = speaker_dialogs.cut_list_rows(o)
    design = speaker_dialogs.design_from_options(o)
    want = speaker_bandpass_cab.cut_list(speaker_bandpass.rules(design))
    assert rows and len(rows) == len(want)
    assert [r["name"] for r in rows] == [r["name"] for r in want]
    assert all(r["width"] > 0 and r["height"] > 0 and r["thickness"] > 0 for r in rows)
    text = speaker_dialogs.cut_list_text(o).splitlines()
    assert len(text) == len(rows) + 1


# ------------------------------------------------------------------ the round trip

def test_the_two_chambers_come_back_with_the_cabinet():
    """What the fields of the page say is what the next cabinet is built with: the kind, the
    two volumes, the two tunings and the two port areas."""
    with bandpass_dialog() as first:
        first._set_data(first.bp_kind, "6th")
        first.bp_vr.setValue(120.0)
        first.bp_vf.setValue(9.5)
        first.bp_fb.setValue(58.0)
        first.bp_fr.setValue(40.0)
        first.bp_af.setValue(120.0)
        first.bp_ar.setValue(90.0)
        first.remember()
    with bandpass_dialog() as again:
        assert again.box.currentData() == speaker_dialogs.BANDPASS_BOX
        assert again.bp_kind.currentData() == "6th"
        design = speaker_dialogs.design_from_options(again.options())
        assert design.kind == "6th"
        assert design.vr == pytest.approx(120.0) and design.vf == pytest.approx(9.5)
        assert design.fb == pytest.approx(58.0) and design.fr == pytest.approx(40.0)
        assert design.af == pytest.approx(120.0e-4) and design.ar == pytest.approx(90.0e-4)
        assert isinstance(speaker_dialogs.built_design(design), speaker_bandpass.Design)


def test_a_horn_bandpass_keeps_the_length_and_the_mouth_of_its_duct():
    """The horn kind asks for the duct that opens the front chamber, and 0 in either of them
    is what the rules fill in."""
    with bandpass_dialog() as first:
        first._set_data(first.bp_kind, "horn")
        first.bp_length.setValue(500.0)
        first.bp_mouth.setValue(600.0)
        first.remember()
    with bandpass_dialog() as again:
        assert again.bp_kind.currentData() == "horn"
        assert again.bp_length.value() == pytest.approx(500.0)
        assert again.bp_mouth.value() == pytest.approx(600.0)
        design = speaker_dialogs.design_from_options(again.options())
        assert design.horn_length == pytest.approx(500.0)
        assert design.horn_mouth == pytest.approx(600.0e-4)
        assert speaker_bandpass.rules(design).horn_length > 0


def test_the_numbers_of_the_compare_tab_come_from_the_bandpass(no_speaker_settings):
    """The "Compare" tab judges a bandpass on what it really is: two chambers and their ports.
    A cell that says the model could not be computed, or a dash where a bandpass has a number,
    is a promise this page cannot keep; and the low end it reads has to be the low end of the
    band the page above it says the box plays, not the edge of the graph."""
    with bandpass_dialog() as dlg:
        rows = dlg._compare
        assert [name for name, _value in rows] == [str(n) for n in speaker_dialogs.COMPARE_ROWS]
        rows = dict(rows)
        low = float(str(rows[speaker_dialogs.COMPARE_ROWS[0]]).split()[0])
        deep = float(str(rows[speaker_dialogs.COMPARE_ROWS[1]]).split()[0])
        assert 20.0 < low < 60.0, f"the low end of a bandpass lies outside the bass, at {low}"
        assert deep < low, "the box stops deeper than it falls 3 dB"
        band = summary(dlg)[str(tr("Pass band"))]
        assert abs(low - float(band.split(" - ")[0])) <= 1.0, f"{low} Hz against {band}"
        assert "dB SPL" in str(rows[speaker_dialogs.COMPARE_ROWS[2]])
        assert str(rows[speaker_dialogs.COMPARE_ROWS[4]]).endswith("mm")
        assert "litre" in str(rows[speaker_dialogs.COMPARE_ROWS[5]])
        assert "kg" in str(rows[speaker_dialogs.COMPARE_ROWS[6]])
        assert "mm" in str(rows[speaker_dialogs.COMPARE_ROWS[7]])
        assert "m/s" in str(rows[speaker_dialogs.COMPARE_ROWS[8]])
        # the lumped circuit says nothing about where the cone or a port stops, so there is no
        # maximum of its own
        assert rows[speaker_dialogs.COMPARE_ROWS[3]] == speaker_dialogs.NO_NUMBER
        for name, value in rows.items():
            assert "could not be computed" not in str(value), f"{name}: {value}"


# ------------------------------------------------------------------ the model

def test_a_bandpass_comes_into_the_model_with_its_drivers_and_ports(win):
    """The boards of the cabinet and the drivers and ducts of its two chambers stand where they
    will be built, and nothing of the preview clashes."""
    o = bandpass_options(mode="model")
    design = speaker_dialogs.bandpass_built(speaker_dialogs.design_from_options(o))
    seated = [name for name, _man in speaker_bandpass_cab.driver_solids(design)]
    assert seated and all(name.startswith(("Woofer", "Port")) for name in seated)
    mod, geom = window_sheet._speaker_source(speaker_dialogs.design_from_options(o),
                                             o.get("bp_alignment", "automatic"))
    assert mod is speaker_bandpass_cab
    assert geom.kind == design.kind and geom.vr == pytest.approx(design.vr)
    groups, steps = len(win.doc.groups), len(win.doc.undo_stack)
    made = win.make_speaker_model(o)
    assert made and all(g.name.startswith("Speaker cabinet -") for g in made)
    names = {f"Speaker cabinet - {name}" for name in seated}
    assert names <= {g.name for g in made}, win.hint.text()
    assert not any(g.color == "#c62828" for g in made), win.hint.text()
    # the size it reports is that of the box with its chambers filled in, not of the empty
    # design the options hold
    w, d, h = speaker_bandpass_cab.cabinet(design)["outer"]
    assert f"{w:g} × {d:g} × {h:g} mm" in win.hint.text()
    assert len(win.doc.groups) == groups + len(made)
    assert len(win.doc.undo_stack) == steps + 1
    win.doc.undo()
    assert len(win.doc.groups) == groups and len(win.doc.undo_stack) == steps


def test_a_bandpass_goes_on_the_worksheet_as_its_panels(win):
    """The way out to the worksheet draws the boards of the cabinet with their holes."""
    o = bandpass_options(mode="sheet")
    before = len(win.doc.groups)
    made = win.make_speaker_sheet(o)
    assert made, win.hint.text()
    assert len(win.doc.groups) == before


def test_the_solids_of_a_bandpass_are_manifolds():
    """Every board and every dummy of the preview is a manifold that holds air, the way the
    cabinet of part 1 is."""
    design = speaker_bandpass.rules(speaker_dialogs.design_from_options(bandpass_options()))
    panels = speaker_bandpass_cab.design_panels(design)
    manifolds = speaker_bandpass_cab.cabinet_manifolds(design)
    assert len(manifolds) == len(panels) and all(valid(m) for m in manifolds)
    assert all(valid(man) for _name, man in speaker_bandpass_cab.driver_solids(design))