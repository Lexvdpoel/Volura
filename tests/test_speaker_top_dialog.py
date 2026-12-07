"""The two-way top in the "Speaker Cabinet…" dialog and the waveguide it adds to the window.

``speaker_top`` is tested on its own; this file is about the three places where it meets the
rest of the program: the dialog, the settings and the document. A top replaces the type of box
by the box of the woofer, asks for a horn driver of its own, plots the summed response on a
graph of its own, adds the list of the crossover parts and puts the printed waveguide next to
the cabinet in the 3D model - and turning back to a vented box must leave part 1 as it was.
Searching a place on the bed for a waveguide takes seconds, so it runs in the background: the
tests that are about that note ask for it by hand and wait for the answer, and the ones that
are only about the sentence fake the pieces, so no test waits for geometry it does not need.
The same is true of the search for a flatter crossover, which these tests also fake.

Run with:  python -m pytest tests/test_speaker_top_dialog.py
"""
import contextlib
import os
import sys
from dataclasses import replace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest  # noqa: E402
import numpy as np  # noqa: E402
import manifold3d as mf  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QMessageBox  # noqa: E402
from PySide6.QtGui import QImage  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import (speaker_baffle, speaker_box, speaker_dialogs,  # noqa: E402
                    speaker_measure as smeas, speaker_modes, speaker_optimize,
                    speaker_schematic, speaker_top, window_sheet)
from volura.settings import qsettings  # noqa: E402
from volura.speaker_top import CompressionDriver  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

#: the horn driver of these tests: a 25.4 mm exit, so a waveguide that is quick to build
OWN = CompressionDriver(name="Own CD", brand="Test", exit_mm=25.4, re=8.0, le=0.05, fs=900.0,
                        sens=104.0, f_min=1500.0, f_top=18000.0, power=50.0,
                        bolts=2, bolt_circle=76.0, body_d=120.0, depth=90.0)

#: the note while the search for a place on the bed runs
SEARCHING = "looking for a place on the bed…"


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
    # the window saves the choices of the speaker dialog, and the tests add their own horn
    # driver: neither may stay behind in the settings of the user who runs the tests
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
def speaker_dialog(window=None):
    """A dialog that closes without letting its choices or its jobs leak into the next test."""
    dlg = speaker_dialogs.SpeakerCabinetDialog(window)
    try:
        yield dlg
    finally:
        dlg._leave = lambda: None
        dlg._pieces_timer.stop()
        dlg.reject()
        dlg.deleteLater()
        QCoreApplication.processEvents()


def own_cd():
    """The horn driver of these tests among the ones of the user, kept out of the settings."""
    speaker_dialogs.save_user_cds([OWN])


def top_fields(dlg, **changes):
    """The fields of the Top page: a short waveguide on an 8 inch woofer in a sealed box."""
    own_cd()
    dlg.fill_drivers("8PS21")
    dlg._set_data(dlg.box, "top")
    dlg.fill_cds(OWN.name)
    dlg._set_data(dlg.top_box, "sealed")
    dlg._set_data(dlg.alignment, "manual")
    dlg.vb.setValue(20.0)
    dlg.qtc.setValue(0.7)
    dlg.th_h.setValue(90.0)
    dlg.th_v.setValue(40.0)
    dlg.f_ctrl.setValue(0.0)
    dlg.wg_length.setValue(40.0)
    dlg.fx.setValue(4000.0)
    dlg.pad.setValue(10.0)
    dlg.bed_w.setValue(220.0)
    dlg.bed_d.setValue(220.0)
    dlg.bed_h.setValue(250.0)
    dlg.filters.setChecked(False)
    for field, value in changes.items():
        getattr(dlg, field).setValue(float(value))


def wait_pieces(dlg) -> str:
    """What the note says about the bed, with the search in the background delivered."""
    dlg._ask_pieces()
    job = dlg._pieces_job
    assert job is not None, "the search for a place on the bed did not start"
    assert job.wait(), "the search for a place on the bed did not finish"
    QCoreApplication.processEvents()
    return dlg.wg_pieces_note.text()


def graph_tab(dlg, key: str) -> int:
    """The number of the tab of one of the graphs, so a test does not depend on their order."""
    return next(i for i, (k, _label, _unit) in enumerate(speaker_dialogs.GRAPHS) if k == key)


def graph_tab_gaps(dlg) -> list:
    """The stretches of empty space in the row of the graphs: for every tab that is shown, the
    space between its right edge and the tab that follows it. A tab that is hidden must not keep
    the width it had, or it leaves a stretch as wide as itself in the middle of the row."""
    bar = dlg.graph_tabs
    shown = [i for i in range(bar.count()) if bar.isTabVisible(i)]
    gaps = []
    for before, after in zip(shown, shown[1:]):
        left = bar.tabRect(before)
        gap = bar.tabRect(after).x() - (left.x() + left.width())
        if gap > 2:
            gaps.append((speaker_dialogs.GRAPHS[before][0], speaker_dialogs.GRAPHS[after][0], gap))
    return gaps


def top_options(**changes):
    """A small top of the 8 inch woofer: a waveguide that fits a normal bed and builds quickly."""
    o = speaker_dialogs.defaults()
    o.update({"driver": "8PS21", "cd": OWN.name, "box": "top", "top_box": "sealed",
              "alignment": "manual", "vb": 20.0, "qtc": 0.7, "thickness": 15.0,
              "joints": "butt", "filters": False, "labels": True, "mode": "sheet",
              "th_h": 90.0, "th_v": 40.0, "f_ctrl": 0.0, "wg_length": 40.0, "fx": 4000.0,
              "pad": 10.0, "bed_w": 220.0, "bed_d": 220.0, "bed_h": 250.0,
              "wg_joint": "pennen"})
    o.update(changes)
    return o


def top_design(**changes):
    """The design of `top_options`, with the box the woofer really lives in resolved."""
    return speaker_dialogs.top_built(speaker_dialogs.design_from_options(top_options(**changes)))


def fake_pieces(monkeypatch, count: int, seconds: float = 0.0):
    """A waveguide of `count` blocks without geometry, so a note can be tested in a second."""
    def pieces(_design, _bed, _joint):
        if seconds:
            import time
            time.sleep(seconds)
        return [(f"Waveguide - {i}", mf.Manifold.cube([30.0, 20.0, 15.0]))
                for i in range(count)]

    monkeypatch.setattr(speaker_top, "waveguide_pieces", pieces)


# ------------------------------------------------------------------ the page

def test_a_top_replaces_the_type_of_box_by_the_box_of_the_woofer(no_speaker_settings):
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, "top")
        dlg._enable_fields()
        assert dlg.tabs.isTabVisible(dlg._top_tab)
        assert dlg.tabs.isTabVisible(dlg._port_tab), "the port of the woofer box stays editable"
        assert not dlg.tabs.isTabVisible(dlg._horn_tab)
        assert dlg.result_tabs.isTabVisible(dlg._parts_tab)
        assert not dlg.result_tabs.isTabVisible(dlg._section_tab)
        assert not dlg.top_graph.isHidden()
        shown = [speaker_dialogs.GRAPHS[i][0] for i in range(dlg.graph_tabs.count())
                 if dlg.graph_tabs.isTabVisible(i)]
        assert shown == [key for key, *_ in speaker_dialogs.GRAPHS
                         if key in speaker_dialogs.TOP_GRAPHS and key != "baffle_db"]
        page = dlg.cabinet_space.parentWidget()
        assert dlg.cabinet_space.isVisibleTo(page) and not dlg.free_space.isVisibleTo(page)
        assert dlg.alignment.isEnabled() and dlg.shape.isEnabled()
        assert dlg.hipass.isEnabled() and not dlg.lowpass.isEnabled()
        assert dlg.top_box.currentData() == "vented"
        assert dlg.order.currentData() == "LR4" and dlg.wg_joint.currentData() == "pennen"


def test_a_top_that_stands_free_models_the_edges_of_its_front(no_speaker_settings):
    """The three places of part 1 come to the top page too. On the floor the curve of the front
    says nothing and stays away; free standing draws it and says in the step that it is the shape
    of that front that does the work."""
    with speaker_dialog() as dlg:
        top_fields(dlg)
        dlg._recompute()
        assert dlg.design().space == "half"
        assert all(v == 0.0 for v in list(dlg.curves()["baffle_db"]))
        assert not dlg.graph_tabs.isTabVisible(graph_tab(dlg, "baffle_db"))
        dlg._set_data(dlg.cabinet_space, "edges")
        dlg._recompute()
        assert dlg.design().space == "edges" and dlg.design().free_space
        assert dlg.graph_tabs.isTabVisible(graph_tab(dlg, "baffle_db"))
        dlg.graph_tabs.setCurrentIndex(graph_tab(dlg, "baffle_db"))
        assert dlg.top_curve.key == "baffle_db"
        assert not dlg.top_curve.isHidden() and dlg.top_graph.isHidden()
        curve = list(dlg.curves()["baffle_db"])
        assert min(curve) < -3.0 and max(curve) < 3.0
        dlg.top_curve.resize(520, 300)
        assert not dlg.top_curve.grab().isNull()
        step = dict(speaker_top.summary(dlg.design()))[speaker_top.tr("Baffle step")]
        floor = dict(speaker_top.summary(
            dlg.design().with_(space="half", free_space=False)))[speaker_top.tr("Baffle step")]
        assert str(round(speaker_top.front_step(dlg.design()))) in step and step != floor
        # free air is no room for the mouth, so it stays the flat shelf it always was
        dlg._set_data(dlg.cabinet_space, "free")
        dlg._recompute()
        assert dlg.design().space == "half" and dlg.design().free_space
        dlg._set_data(dlg.cabinet_space, "floor")
        dlg._recompute()
        assert dlg.design().space == "half" and not dlg.design().free_space
        assert dlg._graph_key() != "baffle_db"
        assert not dlg.graph_tabs.isTabVisible(graph_tab(dlg, "baffle_db"))


def test_the_floor_under_a_top_comes_on_the_graph_of_its_front(no_speaker_settings):
    """The room of part 1 is a line on the graph of a top too: the check box opens the tab of the
    baffle step even for a top that stands on the floor, draws the floor in brown next to the
    edges of the front, takes the height of the woofer from the cabinet itself and lets a hand put
    that cabinet somewhere else."""
    with speaker_dialog() as dlg:
        top_fields(dlg)
        dlg._recompute()
        assert dlg.design().space == "half"
        assert "floor_db" not in dlg.curves()
        dlg.floor_bounce.setChecked(True)
        dlg._recompute()
        page = dlg.floor_bounce.parentWidget()
        assert dlg.floor_bounce.isVisibleTo(page) and dlg.floor_ear.isVisibleTo(page)
        assert dlg.graph_tabs.isTabVisible(graph_tab(dlg, "baffle_db"))
        dlg.graph_tabs.setCurrentIndex(graph_tab(dlg, "baffle_db"))
        assert dlg.top_curve.key == "baffle_db" and not dlg.top_curve.isHidden()
        assert [key for key, *_rest in dlg.top_curve.series] == ["baffle_db", "floor_db"]
        freqs = np.asarray(dlg.curves()["freqs"], dtype=float)
        floor = np.asarray(dlg.curves()["floor_db"], dtype=float)
        assert floor.shape == freqs.shape and np.all(np.isfinite(floor))
        assert "brown line" in dlg.graph_note.text()
        height = speaker_baffle.driver_height_mm(speaker_baffle.for_top(dlg.design())) / 1000.0
        want = (speaker_baffle.floor_bounce_db(
            height, float(dlg.floor_ear.value()), float(dlg.distance_m.value()),
            float(dlg.floor_absorb.value()), freqs) - speaker_baffle.HALF_SPACE_DB)
        assert np.allclose(floor, want), "the half space of the floor is not counted twice"
        dlg.floor_source.setValue(1.6)
        dlg._recompute()
        elsewhere = np.asarray(dlg.curves()["floor_db"], dtype=float)
        assert not np.allclose(elsewhere, floor), "the hand may lift the cabinet off the floor"
        dlg.top_curve.resize(520, 300)
        assert not dlg.top_curve.grab().isNull()


def test_turning_back_to_a_box_leaves_part_1_as_it_was(no_speaker_settings):
    with speaker_dialog() as dlg:
        top_fields(dlg)
        dlg._recompute()
        assert dlg.result_tabs.isTabVisible(dlg._parts_tab)
        assert dlg.wg_note.text()
        dlg._set_data(dlg.box, "vented")
        dlg._recompute()
        assert not dlg.tabs.isTabVisible(dlg._top_tab)
        assert not dlg.result_tabs.isTabVisible(dlg._parts_tab)
        assert not dlg.graph_tabs.isHidden() and dlg.top_graph.isHidden()
        assert dlg.top_curve.isHidden()
        assert all(dlg.graph_tabs.isTabVisible(i) for i in range(dlg.graph_tabs.count())
                   if speaker_dialogs.GRAPHS[i][0] != "baffle_db")
        assert not dlg.graph_tabs.isTabVisible(graph_tab(dlg, "baffle_db"))
        assert dlg.wg_note.text() == "" and dlg.wg_pieces_note.text() == ""
        box = speaker_dialogs.design_from_options(dlg.options())
        assert not isinstance(box, speaker_top.Design) and box.box == "vented"


def test_the_row_of_graphs_closes_up_when_a_top_hides_some_of_them(no_speaker_settings):
    """A top has fewer curves than a box and hides the tabs of the ones it has not. A tab that is
    hidden but keeps its width leaves an empty stretch in the middle of the row, as wide as the
    tabs that are no longer there, so every tab that is shown has to start behind the one before
    it - and turning back to a vented box has to bring the row back as it was."""
    with speaker_dialog() as dlg:
        dlg.show()
        QCoreApplication.processEvents()
        assert graph_tab_gaps(dlg) == []
        top_fields(dlg)
        dlg._recompute()
        QCoreApplication.processEvents()
        shown = [speaker_dialogs.GRAPHS[i][0] for i in range(dlg.graph_tabs.count())
                 if dlg.graph_tabs.isTabVisible(i)]
        assert shown == [key for key, *_rest in speaker_dialogs.GRAPHS
                         if key in speaker_dialogs.TOP_GRAPHS and key != "baffle_db"]
        assert graph_tab_gaps(dlg) == [], "the graphs a top has not leave a gap in the row"
        dlg._set_data(dlg.box, "vented")
        dlg._recompute()
        QCoreApplication.processEvents()
        assert graph_tab_gaps(dlg) == []


def test_the_box_of_the_woofer_is_not_the_type_of_cabinet(no_speaker_settings):
    own_cd()
    design = speaker_dialogs.design_from_options(top_options(top_box="sealed"))
    assert isinstance(design, speaker_top.Design)
    assert design.box == "sealed", "the woofer lives in the box of the Top page"
    assert speaker_dialogs.design_from_options(top_options()).box == "sealed"
    without = top_options()
    del without["top_box"]
    assert speaker_dialogs.design_from_options(without).box == "vented"
    for junk in ("niet", "", None, "top"):
        assert speaker_dialogs.design_from_options(top_options(top_box=junk)).box == "vented"
    assert speaker_dialogs.design_from_options(top_options()).cd.name == OWN.name


# ------------------------------------------------------------------ the waveguide note

def test_the_note_says_what_the_waveguide_is_and_how_it_prints(no_speaker_settings):
    with speaker_dialog() as dlg:
        top_fields(dlg)
        dlg._recompute()
        assert not dlg._error
        assert "mm" in dlg.wg_note.text()
        assert dlg.wg_pieces_note.text() == SEARCHING
        assert wait_pieces(dlg) == "the waveguide fits on the bed whole"


def test_a_bed_that_is_too_small_says_what_it_needs(no_speaker_settings):
    with speaker_dialog() as dlg:
        top_fields(dlg, wg_length=300.0)
        dlg._recompute()
        note = wait_pieces(dlg)
        assert "does not fit in 220 x 220 x 250 mm" in note
        assert "it needs at least" in note
        assert not dlg._error, "a bed that is too small is still a top to design"


def test_the_pieces_are_said_with_the_joint_that_was_chosen(no_speaker_settings, monkeypatch):
    fake_pieces(monkeypatch, 2)
    with speaker_dialog() as dlg:
        top_fields(dlg)
        dlg._recompute()
        assert wait_pieces(dlg) == "2 pieces on the bed, joined with Pins (on the upper part)"
        dlg._set_data(dlg.wg_joint, "zwaluwstaart")
        dlg._recompute()
        assert wait_pieces(dlg) == "2 pieces on the bed, joined with Dovetail"
        dlg._set_data(dlg.wg_joint, "geen")
        dlg._recompute()
        assert wait_pieces(dlg) == "2 pieces on the bed, joined with No joint (cut only)"


def test_the_answer_of_an_old_search_does_not_come_back(no_speaker_settings, monkeypatch):
    fake_pieces(monkeypatch, 1, seconds=0.4)
    with speaker_dialog() as dlg:
        top_fields(dlg)
        dlg._recompute()
        dlg._ask_pieces()
        stale = dlg._pieces_job
        assert stale is not None
        dlg.wg_length.setValue(60.0)
        dlg._recompute()                        # the hand went on while it was searching
        assert dlg.wg_pieces_note.text() == SEARCHING
        assert stale.wait()
        QCoreApplication.processEvents()
        assert dlg.wg_pieces_note.text() == SEARCHING, "an old answer is not an answer"
        assert wait_pieces(dlg).startswith("the waveguide fits")


def test_the_note_of_the_same_waveguide_keeps_its_answer(no_speaker_settings, monkeypatch):
    calls = []

    def counted(_design, bed, joint):
        calls.append((tuple(bed), joint))
        return [("Waveguide - 0", mf.Manifold.cube([30.0, 20.0, 15.0]))]

    monkeypatch.setattr(speaker_top, "waveguide_pieces", counted)
    with speaker_dialog() as dlg:
        top_fields(dlg)
        dlg._recompute()
        whole = wait_pieces(dlg)
        assert whole.startswith("the waveguide fits"), whole
        assert len(calls) == 1
        dlg.pad.setValue(11.0)
        dlg.pad.setValue(10.0)              # the hand touched a field, the waveguide stayed
        dlg._recompute()
        assert dlg.wg_pieces_note.text() == whole
        assert len(calls) == 1, "the same waveguide is no reason to search again"
        dlg.bed_w.setValue(120.0)           # another bed is another answer
        dlg._recompute()
        assert dlg.wg_pieces_note.text() == SEARCHING
        assert wait_pieces(dlg) == whole
        assert len(calls) == 2


def test_one_search_runs_at_a_time(no_speaker_settings, monkeypatch):
    calls = []
    real = speaker_top.waveguide_pieces

    def counted(design, bed, joint):
        import time
        calls.append((tuple(bed), joint))
        time.sleep(0.3)
        return real(design, bed, joint)

    monkeypatch.setattr(speaker_top, "waveguide_pieces", counted)
    with speaker_dialog() as dlg:
        top_fields(dlg)
        dlg._recompute()
        dlg._ask_pieces()
        dlg._ask_pieces()                       # the same design twice is one search
        first = dlg._pieces_job
        assert first is not None and first.wait()
        QCoreApplication.processEvents()
        assert len(calls) == 1, "a search that already runs is started no second time"
        assert wait_pieces(dlg) == "the waveguide fits on the bed whole"


# ------------------------------------------------------------------ the values of a search

def tune_answer(design, factor: float = 1.1) -> dict:
    """An answer of the search for this design: the ladder of the books with every value a little
    off, so a test can see which parts the dialog really built with."""
    d = speaker_top.clamp(design.with_(custom_parts=None))
    parts = speaker_top.parts(d)

    def scaled(elems):
        out = []
        for pos, kind, value in elems:
            if kind == "LR":
                out.append([pos, kind, [value[0] * factor, value[1]]])
            else:
                out.append([pos, kind, value * factor])
        return out

    pad = parts["pad"]
    return {"fx": parts["fx"], "order": parts["order"], "woofer_ohm": parts["woofer_ohm"],
            "cd_ohm": parts["cd_ohm"], "pad_db": pad["db"],
            "lp": scaled(parts["lp"]), "hp": scaled(parts["hp"]),
            "pad": {"db": pad["db"], "series": pad["series"] * factor,
                    "parallel": pad["parallel"] * factor},
            "max": {"book": 2.4, "best": 1.0, "shop": 1.1},
            "rms": {"book": 1.2, "best": 0.4, "shop": 0.5}, "seconds": 0.7}


def fake_search(monkeypatch, answer=None, helps: bool = True, seconds: float = 0.0):
    """A search that hands out `answer` without solving anything, so a note can be tested in a
    second; the answer of the design itself comes when none is given."""
    calls = []

    def tune(design):
        calls.append(design)
        if seconds:
            import time
            time.sleep(seconds)
        return tune_answer(design) if answer is None else dict(answer)

    monkeypatch.setattr(speaker_optimize, "tune", tune)
    monkeypatch.setattr(speaker_optimize, "helps", lambda _answer: helps)
    return calls


def wait_tune(dlg) -> str:
    """What the note says about the crossover, with the search in the background delivered."""
    dlg._ask_tune()
    job = dlg._tune_job
    assert job is not None, "the search for flatter values did not start"
    assert job.wait(), "the search for flatter values did not finish"
    QCoreApplication.processEvents()
    dlg._recompute()                            # the timer of the dialog has to have run
    return dlg.tune_note.text()


def ladder(dlg, tuned: bool = True) -> list:
    """The parts of the crossover the fields of the dialog build now; without the values a search
    found when `tuned` is False, so that a test sees the difference an answer makes."""
    o = dlg.options()
    if not tuned:
        o = {k: v for k, v in o.items() if k != "custom_parts"}
    return speaker_top.parts(speaker_dialogs.design_from_options(o))["lp_real"]


def test_the_crossover_is_searched_in_the_background(no_speaker_settings, monkeypatch):
    calls = fake_search(monkeypatch, seconds=0.3)
    with speaker_dialog() as dlg:
        top_fields(dlg)
        dlg._recompute()
        assert not dlg.b_tune.isHidden(), "a two-way top has two branches to balance"
        assert not dlg.tune_note.isHidden()
        dlg._ask_tune()
        first = dlg._tune_job
        assert first is not None
        assert dlg.tune_note.text() == "looking for flatter values…"
        assert not dlg.b_tune.isEnabled(), "one search at a time"
        assert not dlg.b_untune.isEnabled(), "no way back while the search is still running"
        dlg._ask_tune()
        assert dlg._tune_job is first
        assert first.wait() and calls, "the search ran in the background"
        QCoreApplication.processEvents()
        assert dlg.b_tune.isEnabled()
        assert len(calls) == 1, "a search that already runs is started no second time"


def test_an_answer_of_a_search_comes_into_the_ladder(no_speaker_settings, monkeypatch):
    fake_search(monkeypatch)
    with speaker_dialog() as dlg:
        top_fields(dlg)
        dlg._recompute()
        books = speaker_top.parts(dlg.design())
        note = wait_tune(dlg)
        assert "off the curve of these drivers: 1.1 dB" in note
        assert "against 2.4 and 1.2 with the values of the books" in note
        assert dlg._custom_parts, "the values are in force now"
        parts = speaker_top.parts(dlg.design())
        assert ladder(dlg) != ladder(dlg, False), "the ladder is built with other values"
        assert parts["lp"] == books["lp"], "the ladder of the books stays on the gray curve"
        assert parts["hp_real"][-1][2] == pytest.approx(
            speaker_top.preferred(dlg._custom_parts["pad"]["series"])), \
            "the series resistor is one number everywhere"
        got = speaker_schematic.bom(dlg.design())
        want = speaker_schematic.bom(dlg.design().with_(custom_parts=None))
        assert [r["value"] for r in got] != [r["value"] for r in want]


def test_the_values_of_a_search_go_back_to_the_book_when_asked(no_speaker_settings, monkeypatch):
    """An answer that does not please is no reason to keep the shop list that comes with it: the
    button next to the search takes the values of the tables back into the crossover, the drawing
    and the list. The door is only open while there is something to take back."""
    fake_search(monkeypatch)
    with speaker_dialog() as dlg:
        top_fields(dlg)
        dlg._recompute()
        plain = ladder(dlg)
        assert dlg.b_untune.text() == "Reset to textbook"
        assert not dlg.b_untune.isEnabled(), "the books are already in force"
        wait_tune(dlg)
        assert ladder(dlg) != plain
        assert not dlg.b_untune.isHidden() and dlg.b_untune.isEnabled()
        dlg.b_untune.click()
        assert dlg.tune_note.text() == "the values of the books are in the crossover again"
        assert dlg._custom_parts == {} and dlg._tuned_at is None
        assert "custom_parts" not in dlg.options()
        assert ladder(dlg) == plain, "the ladder of the tables is built again"
        assert not dlg.b_untune.isEnabled(), "nothing left to take back"
        dlg._recompute()
        assert dlg.design().custom_parts == {}, "the drawing and the list speak of the books"
        got = speaker_schematic.bom(dlg.design())
        want = speaker_schematic.bom(dlg.design().with_(custom_parts=None))
        assert [r["value"] for r in got] == [r["value"] for r in want]
        # and a button that is pressed while there is nothing to reset changes no word
        note = dlg.tune_note.text()
        dlg._reset_tune()
        assert dlg.tune_note.text() == note
        dlg.remember()
    with speaker_dialog() as other:
        assert other._custom_parts == {}, "a way back is not looked up again next time"
        assert not other.b_untune.isEnabled()


def test_the_answer_of_a_search_is_kept_in_the_document(no_speaker_settings, monkeypatch):
    fake_search(monkeypatch)
    with speaker_dialog() as dlg:
        top_fields(dlg)
        dlg._recompute()
        wait_tune(dlg)
        o = dlg.options()
        assert o["custom_parts"]["fx"] == pytest.approx(dlg.design().fx_used)
        d = speaker_dialogs.design_from_options(o)
        assert speaker_top.parts(d)["lp_real"] == speaker_top.parts(dlg.design())["lp_real"]
        # and a document without them is the top of the books again
        plain = speaker_dialogs.design_from_options({k: v for k, v in o.items()
                                                     if k != "custom_parts"})
        assert speaker_top.parts(plain)["lp_real"] == ladder(dlg, False)


def test_a_field_that_moves_the_curve_takes_the_values_of_the_books_back(
        no_speaker_settings, monkeypatch):
    fake_search(monkeypatch)
    with speaker_dialog() as dlg:
        top_fields(dlg)
        dlg._recompute()
        plain, fx = ladder(dlg), dlg.fx.value()
        wait_tune(dlg)
        assert ladder(dlg) != plain
        dlg.fx.setValue(5000.0)                 # another crossover is another answer
        assert dlg._custom_parts == {}
        assert "custom_parts" not in dlg.options()
        assert dlg.tune_note.text() == ""
        dlg._recompute()
        assert dlg.design().custom_parts == {}
        assert dlg._tuned_at is None
        dlg.fx.setValue(fx)                     # back to the crossover the search was about
        assert ladder(dlg) == plain, "and the values of the books are back"


def test_a_field_that_moves_no_ladder_still_takes_the_answer_away(
        no_speaker_settings, monkeypatch):
    fake_search(monkeypatch)
    with speaker_dialog() as dlg:
        top_fields(dlg)
        dlg._recompute()
        plain, vb = ladder(dlg), dlg.vb.value()
        wait_tune(dlg)
        assert ladder(dlg) != plain
        dlg.vb.setValue(24.0)                   # the box moves, and with it the curve of the woofer
        assert dlg._custom_parts == {}, "the search played against another curve"
        dlg.vb.setValue(vb)
        assert dlg._custom_parts == {}, "the answer is not looked back up in a drawer"
        assert dlg.options().get("custom_parts") is None
        assert ladder(dlg) == plain


def test_a_search_that_finds_nothing_worth_ordering_says_so(no_speaker_settings, monkeypatch):
    fake_search(monkeypatch, helps=False)
    with speaker_dialog() as dlg:
        top_fields(dlg)
        dlg._recompute()
        plain = ladder(dlg)
        note = wait_tune(dlg)
        assert "already as flat as these parts can make this crossover" in note
        assert "2.4 dB at its worst and 1.2 dB on average" in note
        assert dlg._custom_parts == {}
        assert "custom_parts" not in dlg.options()
        assert ladder(dlg) == plain, "the ladder of the books stays in force"


def test_the_answer_of_another_design_does_not_come_back(no_speaker_settings, monkeypatch):
    fake_search(monkeypatch, seconds=0.4)
    with speaker_dialog() as dlg:
        top_fields(dlg)
        dlg._recompute()
        plain, fx = ladder(dlg), dlg.fx.value()
        dlg._ask_tune()
        stale = dlg._tune_job
        assert stale is not None
        dlg.fx.setValue(5000.0)                 # the hand went on while it was searching
        dlg._recompute()
        assert stale.wait()
        QCoreApplication.processEvents()
        assert dlg._custom_parts == {}, "an answer of another crossover is no answer"
        assert dlg.tune_note.text() == ""
        assert dlg.b_tune.isEnabled()
        dlg.fx.setValue(fx)
        assert ladder(dlg) == plain, "the answer never came into the ladder"


def test_a_search_that_cannot_finish_leaves_the_books_alone(no_speaker_settings, monkeypatch):
    def broken(_design):
        raise ZeroDivisionError("no curve to play against")

    monkeypatch.setattr(speaker_optimize, "tune", broken)
    with speaker_dialog() as dlg:
        top_fields(dlg)
        dlg._recompute()
        plain = ladder(dlg)
        dlg._ask_tune()
        job = dlg._tune_job
        assert job is not None and job.wait()
        QCoreApplication.processEvents()
        assert "no curve to play against" in dlg.tune_note.text()
        assert dlg._custom_parts == {}
        assert dlg.b_tune.isEnabled(), "a search that failed may be asked again"
        assert ladder(dlg) == plain


def test_the_values_of_a_search_are_kept_for_the_next_cabinet(no_speaker_settings, monkeypatch):
    fake_search(monkeypatch)
    with speaker_dialog() as dlg:
        top_fields(dlg)
        dlg._recompute()
        plain = ladder(dlg)
        wait_tune(dlg)
        want, built = dict(dlg._custom_parts), ladder(dlg)
        assert built != plain
        dlg.remember()
    with speaker_dialog() as other:
        assert other._custom_parts == want, "the same top starts where this one stopped"
        assert other._tuned_at is not None
        assert "off the curve of these drivers" in other.tune_note.text()
        other._recompute()
        assert ladder(other) == built
        other.fx.setValue(5000.0)               # but the fields of that other top decide
        assert other._custom_parts == {}
        assert ladder(other) == ladder(other, False)


def test_a_cabinet_without_two_branches_offers_no_search(no_speaker_settings):
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, "sealed")
        dlg._enable_fields()
        assert dlg.b_tune.isHidden(), "one driver has nothing to balance"
        assert dlg.tune_note.isHidden()
        dlg._set_data(dlg.box, "top")
        dlg._enable_fields()
        assert not dlg.b_tune.isHidden()
        assert not dlg.tune_note.isHidden()


def test_a_horn_loaded_top_offers_no_search_of_its_own(no_speaker_settings):
    with speaker_dialog() as dlg:
        top_fields(dlg)
        dlg._set_data(dlg.box, "hl_top")
        dlg._enable_fields()
        assert dlg.b_tune.isHidden(), "the model of a horn is another one"
        assert dlg.tune_note.isHidden()


def test_a_search_is_only_asked_of_a_two_way_top(no_speaker_settings, monkeypatch):
    """The button stands away for every other cabinet, and the search guards for it too: a cabinet
    with one branch has no sum to flatten, and a search would play against nothing."""
    asked = fake_search(monkeypatch)
    with speaker_dialog() as dlg:
        for kind in ("sealed", "vented", "hl_top"):
            dlg._set_data(dlg.box, kind)
            dlg._enable_fields()
            dlg._recompute()
            dlg._ask_tune()
            assert dlg._tune_job is None, kind
        assert asked == [], "nothing was searched for a cabinet without two branches"
        top_fields(dlg)
        dlg._recompute()
        assert wait_tune(dlg) != ""
        assert len(asked) == 1


# ------------------------------------------------------------------ the answers

def test_the_dialog_plots_the_summed_response_of_a_top(no_speaker_settings):
    with speaker_dialog() as dlg:
        top_fields(dlg)
        dlg._recompute()
        assert not dlg._error
        built = dlg.design()
        assert isinstance(built, speaker_top.Design)
        want = speaker_top.response(built)
        for key in ("spl", "spl_ideal", "woofer", "cd", "impedance"):
            assert key in dlg.curves()
            assert list(dlg.curves()[key]) == pytest.approx(list(want[key]), rel=1e-9)
        names = [dlg.summary.item(r, 0).text() for r in range(dlg.summary.rowCount())]
        assert "Coverage" in names and "Crossover" in names and "Waveguide" in names
        assert dlg.top_graph.curves is dlg.curves()


def test_a_top_shows_only_the_curves_it_has_over_its_own_band(no_speaker_settings):
    """The response of a top carries no curve of the cone or of the port of its box, so those
    tabs stay away, but what it does with a transient is worth seeing - and on the band of a
    top, not the decade of the lumped model."""
    with speaker_dialog() as dlg:
        top_fields(dlg)
        dlg._recompute()
        assert not dlg._error
        want = speaker_top.response(dlg.design())
        for key in ("max_spl", "phase_deg", "delay_ms", "impedance"):
            dlg.graph_tabs.setCurrentIndex(graph_tab(dlg, key))
            assert not dlg.top_curve.isHidden()
            assert dlg.top_graph.isHidden() and dlg.graph.isHidden()
            assert dlg.top_curve.key == key and dlg.top_curve.HI > speaker_box.FREQ_HI
            assert list(dlg.curves()[key]) == pytest.approx(list(want[key]), rel=1e-9)
        dlg.graph_tabs.setCurrentIndex(graph_tab(dlg, "max_spl"))
        assert dlg.graph_note.text() == speaker_dialogs.tr(
            "The maximum is held down by {what}.").format(
                what=dlg.curves()["max_spl_text"])
        dlg.top_curve.resize(520, 300)
        assert not dlg.top_curve.grab().isNull()
        dlg.graph_tabs.setCurrentIndex(graph_tab(dlg, "spl"))
        assert not dlg.top_graph.isHidden() and dlg.top_curve.isHidden()
        assert dlg.graph_note.text().startswith("The dashed line is the crossover")


def test_a_top_leaves_the_tab_of_a_curve_it_has_not(no_speaker_settings):
    """Whoever looked at the excursion of a box and then chooses a top cannot keep that tab: the
    response of a top has no curve of the cone. Turning back to a box gives the tab back."""
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, "vented")
        dlg._recompute()
        dlg.graph_tabs.setCurrentIndex(graph_tab(dlg, "excursion_mm"))
        top_fields(dlg)
        dlg._enable_fields()
        assert dlg._graph_key() == "spl"
        assert not dlg.top_graph.isHidden() and dlg.top_curve.isHidden()
        dlg._set_data(dlg.box, "vented")
        dlg._enable_fields()
        assert dlg._graph_key() == "spl"
        assert dlg.graph_tabs.isTabVisible(graph_tab(dlg, "excursion_mm"))
        assert dlg.graph_tabs.isTabVisible(graph_tab(dlg, "port_ms"))


def test_the_parts_table_says_what_to_order(no_speaker_settings):
    with speaker_dialog() as dlg:
        top_fields(dlg)
        dlg.zobel.setChecked(True)
        dlg._recompute()
        parts = speaker_top.elements(dlg.design())
        assert len(parts) > 4, "a Zobel network adds a line"
        assert dlg.parts.rowCount() == len(parts) and dlg.parts.columnCount() == 7
        assert dlg.b_copy_parts.isEnabled() and dlg.parts_note.text() == ""
        for row, part in enumerate(parts):
            got = [dlg.parts.item(row, col).text() for col in range(7)]
            assert got == [part["branch"], part["pos"], part["what"], part["ideal"],
                           part["value"], speaker_dialogs.part_detail(part),
                           speaker_dialogs.part_rating(part)]


def test_a_box_has_no_parts_to_copy(no_speaker_settings):
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, "sealed")
        dlg._recompute()
        assert dlg.parts.rowCount() == 0
        assert not dlg.b_copy_parts.isEnabled()
        assert dlg.parts_note.text() == "there is nothing to copy yet"


def test_the_top_lists_the_standing_waves_of_the_woofer_box(no_speaker_settings):
    """Two ways is no excuse: the air of the box round the woofer rings exactly as it does in a
    one-way cabinet, so the page of the notes is there with the numbers of that box."""
    with speaker_dialog() as dlg:
        top_fields(dlg)
        dlg._recompute()
        assert dlg.result_tabs.isTabVisible(dlg._modes_tab)
        found = speaker_modes.heard_modes(dlg.design())
        assert found and dlg.modes.rowCount() == len(found)
        assert [dlg.modes.item(r, 1).text() for r in range(dlg.modes.rowCount())] == [
            speaker_modes.trio(m) for m in found]
        assert dlg.modes_note.text() != ""


def test_the_text_of_the_parts_list_is_the_table(no_speaker_settings):
    with speaker_dialog() as dlg:
        top_fields(dlg)
        dlg._recompute()
        rows = speaker_top.elements(dlg.design())
        lines = speaker_dialogs.parts_text(rows).splitlines()
        assert len(lines) == len(rows) + 1
        assert all(len(line.split("\t")) == 7 for line in lines)
        for line, part in zip(lines[1:], rows):
            assert line.split("\t")[:5] == [part["branch"], part["pos"], part["what"],
                                            part["ideal"], part["value"]]
            assert line.split("\t")[5:] == [speaker_dialogs.part_detail(part),
                                            speaker_dialogs.part_rating(part)]
        assert speaker_dialogs.parts_text([]).splitlines() == [
            "Branch\tPosition\tWhat\tDesign value\tOrder\tDetail\tRating"]


def test_the_rating_column_says_how_many_watt_one_has_to_order():
    assert speaker_dialogs.part_rating({"watts": 0.0, "rating": 0.0}) == ""
    assert speaker_dialogs.part_rating({"watts": 12.0, "rating": 25.0}) == "25 W"
    assert speaker_dialogs.part_rating({"watts": 900.0, "rating": 0.0}) == "not enough"
    assert speaker_dialogs.part_rating({}) == ""
    assert speaker_dialogs.part_rating({"watts": None, "rating": None}) == ""
    # a coil that burns in its own wire is not bought for a watt rating, nor is a capacitor
    assert speaker_dialogs.part_rating({"watts": 12.0, "rating": 0.0, "dcr": 0.4}) == ""
    assert speaker_dialogs.part_rating({"watts": 12.0, "rating": 0.0, "esr": 0.3}) == ""


def test_the_detail_column_says_what_to_ask_for_at_the_shop():
    """The wire of a coil and the winding of a capacitor are not in the value one orders, so they
    stand in a column of their own; with the ideal parts of the default there is nothing to ask."""
    assert speaker_dialogs.part_detail({}) == ""
    assert speaker_dialogs.part_detail({"wire": 0.0, "dcr": 0.0, "esr": 0.0}) == ""
    assert speaker_dialogs.part_detail({"wire": None, "dcr": None}) == ""
    assert speaker_dialogs.part_detail({"wire": 1.0, "dcr": 0.412}) == "1 mm, 0.41 ohm"
    assert speaker_dialogs.part_detail({"esr": 0.3, "v_rating": 63.0}) == "0.3 ohm, 63 V"
    assert speaker_dialogs.part_detail({"v_rating": 50.0}) == "50 V"
    assert speaker_dialogs.part_detail({"dcr": 1.0}) == "1.00 ohm"
    # and a row that knows nothing of wire or voltage says nothing about them either
    assert speaker_dialogs.shop_value({"value": "1.00 mH"}) == "1.00 mH"
    assert speaker_dialogs.shop_value({"value": "1.00 mH", "wire": 0.0}) == "1.00 mH"
    assert speaker_dialogs.shop_rating({}) == ""


def test_real_parts_change_the_table_and_the_shop_list(no_speaker_settings):
    with speaker_dialog() as dlg:
        top_fields(dlg, wire=1.0)
        assert dlg.lossy.isChecked() is False, "the ideal parts are the default"
        dlg.lossy.setChecked(True)
        dlg._recompute()
        d = dlg.design()
        assert d.lossy is True and d.wire == pytest.approx(1.0)
        coils = [row for row in speaker_top.elements(d)
                 if row["what"] == speaker_top.WHAT_LABELS["L"]]
        assert coils and all(row["wire"] == pytest.approx(1.0) and row["dcr"] > 0.0
                             for row in coils)
        assert all("mm" in speaker_dialogs.part_detail(row) for row in coils)
        for part in speaker_schematic.bom(d):
            if part["kind"] == "L":
                assert part["wire"] == pytest.approx(1.0)
                assert speaker_dialogs.shop_value(part).startswith(part["value"])
                assert "1 mm" in speaker_dialogs.shop_value(part)
            if part["kind"] == "C":
                assert part["v_rating"] > 0.0
                assert speaker_dialogs.shop_rating(part).endswith(" V")
        # and the ideal top again is exactly what it was: nothing to ask for at the shop
        off = speaker_dialogs.design_from_options(dict(dlg.options(), lossy=False))
        assert all(row["wire"] == 0.0 and row["dcr"] == 0.0 and row["esr"] == 0.0
                   for row in speaker_top.elements(off))
        assert all(row["wire"] == 0.0 and row["v_rating"] == 0.0
                   for row in speaker_schematic.bom(off))
        assert all(speaker_dialogs.shop_value(row) == row["value"]
                   for row in speaker_schematic.bom(off))


def test_the_parts_of_the_shop_are_kept_in_the_options(no_speaker_settings):
    with speaker_dialog() as dlg:
        top_fields(dlg, wire=1.5, crest=9.0)
        dlg.lossy.setChecked(True)
        dlg._set_data(dlg.core, "ferrite")
        dlg._set_data(dlg.cap_type, "electrolytic")
        o = dlg.options()
        assert o["lossy"] is True and o["wire"] == pytest.approx(1.5)
        assert o["core"] == "ferrite" and o["cap_type"] == "electrolytic"
        assert o["crest"] == pytest.approx(9.0)
        d = speaker_dialogs.design_from_options(o)
        assert (d.lossy, d.core, d.cap_type) == (True, "ferrite", "electrolytic")
        assert d.wire == pytest.approx(1.5) and d.crest == pytest.approx(9.0)
        # an old document, whose options know nothing of any of this, stays the ideal top
        base = speaker_dialogs.defaults()
        assert base["lossy"] is False and base["wire"] == speaker_top.WIRE_DEFAULT
        assert base["crest"] == speaker_top.CREST_DEFAULT
        plain = speaker_dialogs.design_from_options(top_options())
        assert (plain.lossy, plain.core, plain.cap_type) == (False, "air", "film")


# ------------------------------------------------------------------ the crossover diagram

def _pixels(widget):
    """A widget as (height, width, 4): the RGBA bytes it is painted with, 0..255."""
    img = widget.grab().toImage().convertToFormat(QImage.Format_RGBA8888)
    line = img.bytesPerLine()
    # .copy(): the bytes of a QImage are gone when the QImage is, and this array outlives it
    rows = np.frombuffer(img.constBits(), dtype=np.uint8, count=line * img.height()).copy()
    return rows.reshape(img.height(), line)[:, :img.width() * 4].reshape(
        img.height(), img.width(), 4)


def test_the_diagram_tab_shows_the_ladder_and_the_parts_to_buy(no_speaker_settings):
    with speaker_dialog() as dlg:
        top_fields(dlg)
        dlg._recompute()
        rows = speaker_schematic.bom(dlg.design())
        assert len(rows) >= 4, "a top without parts is no top"
        assert dlg.result_tabs.isTabVisible(dlg._diagram_tab)
        assert dlg.result_tabs.maximumHeight() == speaker_dialogs.DIAGRAM_TAB_H
        assert dlg.shop.rowCount() == len(rows) and dlg.shop.columnCount() == 6
        for row, part in enumerate(rows):
            assert [dlg.shop.item(row, col).text() for col in range(6)] == [
                str(text) for text in speaker_dialogs.shop_cells(part)]
        drawing = speaker_schematic.schematic(dlg.design())
        assert dlg.diagram.drawing is not None
        assert dlg.diagram.drawing.bounds() == drawing.bounds()
        assert dlg.b_diagram.isEnabled() and dlg.b_copy_shop.isEnabled()
        assert dlg.shop_note.text() == "" and dlg.diagram_warning.isHidden()


def test_an_lr2_says_the_horn_driver_has_to_go_backwards(no_speaker_settings):
    with speaker_dialog() as dlg:
        top_fields(dlg)
        dlg._recompute()
        assert dlg.design().order == "LR4" and dlg.diagram_warning.text() == ""
        dlg._set_data(dlg.order, "LR2")
        dlg._recompute()
        assert dlg.design().order == "LR2"
        assert not dlg.diagram_warning.isHidden()
        assert "Wire the horn driver in reverse" in dlg.diagram_warning.text()


def test_a_box_of_its_own_has_no_crossover_to_draw(no_speaker_settings):
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, "sealed")
        dlg._recompute()
        assert not dlg.result_tabs.isTabVisible(dlg._diagram_tab)
        # the Standing waves tab carries the pressure map of the note under its table, which needs
        # more room than the Arrangement tab and the summary and the cut list do
        assert dlg.result_tabs.maximumHeight() == speaker_dialogs.MODES_TAB_H
        assert dlg.shop.rowCount() == 0 and dlg.diagram.drawing is None
        assert not dlg.b_diagram.isEnabled() and not dlg.b_copy_shop.isEnabled()
        assert dlg.shop_note.text() == "there is nothing to copy yet"
        assert dlg.diagram_warning.isHidden()


def test_the_text_of_the_shop_list_is_the_table(no_speaker_settings):
    with speaker_dialog() as dlg:
        top_fields(dlg)
        dlg._recompute()
        rows = speaker_schematic.bom(dlg.design())
        lines = speaker_dialogs.shop_text(rows).splitlines()
        assert lines[0] == "Ref\tPart\tValue\tRating\tBurns\tWhere"
        assert len(lines) == len(rows) + 1
        assert all(len(line.split("\t")) == 6 for line in lines)
        assert lines[1:] == ["\t".join(str(text) for text in speaker_dialogs.shop_cells(part))
                             for part in rows]
        assert dlg.shop.item(0, 0).text() == rows[0]["ref"]
        dlg.b_copy_shop.click()
        assert dlg.shop_note.text() == "the shop list is on the clipboard"
        assert QApplication.clipboard().text() == "\n".join(lines)


def test_the_shop_list_without_parts_is_only_its_header():
    assert speaker_dialogs.shop_text([]).splitlines() == [
        "Ref\tPart\tValue\tRating\tBurns\tWhere"]


def test_the_watt_columns_of_the_shop_list_stay_empty_when_nothing_burns():
    assert speaker_dialogs.shop_rating({}) == ""
    assert speaker_dialogs.shop_rating({"rating": 0.0}) == ""
    assert speaker_dialogs.shop_rating({"rating": None}) == ""
    assert speaker_dialogs.shop_rating({"rating": 20.0}) == "20 W"
    assert speaker_dialogs.shop_rating({"rating": 12.5}) == "12.5 W"
    pad = speaker_dialogs.shop_cells({"ref": "R3", "what": "resistor", "value": "6.8 Ω",
                                      "rating": 20.0, "watts": 11.682, "where": "in the pad"})
    assert pad == ("R3", "resistor", "6.8 Ω", "20 W", "11.7", "in the pad")
    coil = speaker_dialogs.shop_cells({"ref": "L1", "what": "coil", "value": "0.33 mH",
                                       "where": "in series with the woofer"})
    assert coil == ("L1", "coil", "0.33 mH", "", "0.0", "in series with the woofer")


def test_the_diagram_panel_draws_the_ladder_and_a_message_when_there_is_none():
    own_cd()
    panel = speaker_dialogs.CrossoverDiagram()
    panel.resize(620, 220)
    empty = _pixels(panel)
    assert len(np.unique(empty.reshape(-1, 4), axis=0)) > 1, "an empty panel says so"
    panel.set_drawing(speaker_schematic.schematic(top_design()))
    painted = _pixels(panel)
    paper = painted[1, 1, :3].astype(int)
    ink = int(np.count_nonzero(np.abs(painted[..., :3].astype(int) - paper).sum(axis=-1) > 60))
    assert ink > 2000, "the wires and the numbers of the ladder have to be drawn"


def test_a_crossover_that_cannot_be_drawn_says_so_and_offers_nothing(monkeypatch,
                                                                    no_speaker_settings):
    def boom(design, layer=None, labels=True):
        raise ValueError("no ladder here")

    with speaker_dialog() as dlg:
        top_fields(dlg)
        dlg._recompute()
        assert dlg.b_diagram.isEnabled() and dlg.shop.rowCount() > 0
        monkeypatch.setattr(speaker_dialogs.speaker_schematic, "schematic", boom)
        dlg._recompute()
        assert dlg.diagram.drawing is None
        assert dlg.diagram.message == "The crossover could not be drawn."
        assert dlg.shop.rowCount() == 0
        assert not dlg.b_diagram.isEnabled() and not dlg.b_copy_shop.isEnabled()
        assert dlg.shop_note.text() == "there is nothing to copy yet"


def test_the_diagram_button_comes_beside_the_panels_on_the_worksheet(win):
    with speaker_dialog(win) as dlg:
        top_fields(dlg)
        dlg._recompute()
        sheet = win.doc.sheet
        sheet.sheet_w, sheet.sheet_h = None, None
        paths, steps = len(sheet.paths), len(win.doc.undo_stack)
        want = len(speaker_schematic.schematic(dlg.design()).paths)
        dlg.b_diagram.click()
        added = sheet.paths[paths:]
        assert added and "crossover diagram" in win.hint.text()
        assert len(sheet.paths) == paths + want and len(win.doc.undo_stack) == steps + 1
        assert all(p.layer == added[0].layer for p in added)
        assert added[0].layer == (sheet.default_layer("engrave") or "Engrave")
        dlg.b_diagram.click()
        again = sheet.paths[paths + want:]
        assert min(p.pts[:, 0].min() for p in again) > max(p.pts[:, 0].max() for p in added)
        win.doc.undo()
        assert len(sheet.paths) == paths + want


def test_the_fields_of_the_page_turn_over_into_a_design(no_speaker_settings):
    with speaker_dialog() as dlg:
        top_fields(dlg, pad=12.0, fx=3500.0, cd_offset=10.0)
        dlg._set_data(dlg.order, "LR2")
        design = speaker_dialogs.design_from_options(dlg.options())
        assert isinstance(design, speaker_top.Design)
        assert (design.th_h, design.th_v) == (pytest.approx(90.0), pytest.approx(40.0))
        assert design.f_ctrl == 0.0 and design.length == pytest.approx(40.0)
        assert design.fx == pytest.approx(3500.0) and design.pad == pytest.approx(12.0)
        assert design.cd_offset == pytest.approx(10.0) and design.order == "LR2"
        assert design.box == "sealed" and design.space == "half"
        assert design.cd.name == OWN.name
        built = speaker_dialogs.built_design(design)
        assert built.vb > 0.0, "the box of the woofer is resolved before the answers"


def test_the_mouth_roll_stays_on_the_page_and_in_the_design(no_speaker_settings):
    with speaker_dialog() as first:
        top_fields(first, wg_roll=12.5)
        assert first.wg_roll.value() == pytest.approx(12.5)
        assert first.wg_roll.specialValueText() == speaker_dialogs.tr("none")
        assert first.options()["wg_roll"] == pytest.approx(12.5)
        assert "rolled back" in first.wg_roll.toolTip()
        assert "prints as one piece" in first.wg_roll.toolTip()
        design = speaker_dialogs.design_from_options(first.options())
        assert design.wg_roll == pytest.approx(12.5)
        rows = dict(speaker_top.summary(design))
        assert "Mouth roll-back" not in rows
        assert "rolled 12.5 mm" in rows["Waveguide"]
        first.remember()
    with speaker_dialog() as second:
        assert second.wg_roll.value() == pytest.approx(12.5)


# ------------------------------------------------------------------ the settings

def test_the_dialog_remembers_every_top_field(no_speaker_settings):
    with speaker_dialog() as first:
        top_fields(first, th_h=100.0, th_v=50.0, f_ctrl=700.0, wg_length=60.0, fx=2500.0,
                   pad=7.5, cd_offset=15.0)
        first._set_data(first.top_box, "vented")
        first._set_data(first.order, "LR2")
        first._set_data(first.wg_joint, "geen")
        first.bed_w.setValue(300.0)
        first.bed_d.setValue(200.0)
        first.bed_h.setValue(400.0)
        first.zobel.setChecked(True)
        first.remember()
    with speaker_dialog() as second:
        assert second.box.currentData() == "top"
        assert second.cd.currentData() == OWN.name
        assert second.top_box.currentData() == "vented"
        assert second.order.currentData() == "LR2"
        assert second.wg_joint.currentData() == "geen"
        assert second.th_h.value() == pytest.approx(100.0)
        assert second.th_v.value() == pytest.approx(50.0)
        assert second.f_ctrl.value() == pytest.approx(700.0)
        assert second.wg_length.value() == pytest.approx(60.0)
        assert second.fx.value() == pytest.approx(2500.0)
        assert second.pad.value() == pytest.approx(7.5)
        assert second.cd_offset.value() == pytest.approx(15.0)
        assert second.bed_w.value() == pytest.approx(300.0)
        assert second.bed_d.value() == pytest.approx(200.0)
        assert second.bed_h.value() == pytest.approx(400.0)
        assert second.zobel.isChecked()


def test_the_bed_fields_start_at_the_bed_of_the_printer(win):
    q = qsettings()
    was = {key: q.value(key) for key in q.allKeys() if key.startswith("speaker_")}
    for key in was:
        q.remove(key)
    q.sync()
    bed = (240.0, 240.0, 260.0)
    was_bed = win.settings.bed_size
    win.settings.bed_size = bed
    try:
        with speaker_dialog(win) as dlg:
            assert (dlg.bed_w.value(), dlg.bed_d.value(), dlg.bed_h.value()) == bed
        q.setValue("speaker_bed_w", 300.0)
        q.sync()
        with speaker_dialog(win) as dlg:
            assert dlg.bed_w.value() == pytest.approx(300.0)
            assert dlg.bed_d.value() == pytest.approx(
                speaker_dialogs.defaults()["bed_d"]), "a stored bed wins over the printer"
    finally:
        win.settings.bed_size = was_bed
        for key in list(q.allKeys()):
            if key.startswith("speaker_"):
                q.remove(key)
        for key, value in was.items():
            q.setValue(key, value)
        q.sync()


def test_a_setting_that_is_no_number_falls_back_to_the_default(no_speaker_settings):
    q = qsettings()
    q.setValue("speaker_bed_w", "geen")
    q.setValue("speaker_fx", None)
    q.setValue("speaker_top_box", "lucht")
    q.setValue("speaker_wg_joint", "niet")
    q.setValue("speaker_cd", "gone")
    q.sync()
    defaults = speaker_dialogs.defaults()
    with speaker_dialog() as dlg:
        assert dlg.bed_w.value() == pytest.approx(defaults["bed_w"])
        assert dlg.fx.value() == pytest.approx(defaults["fx"])
        assert dlg.top_box.currentData() == defaults["top_box"]
        assert dlg.wg_joint.currentData() == defaults["wg_joint"]
        assert dlg.cd.currentData() == speaker_top.default_cd().name


# ------------------------------------------------------------------ horn drivers

def test_a_horn_driver_can_be_added_edited_and_removed(no_speaker_settings, monkeypatch):
    with speaker_dialog() as dlg:
        assert not dlg.b_cd_edit.isEnabled() and not dlg.b_cd_remove.isEnabled()
        assert dlg.cd.currentData() == speaker_top.default_cd().name

        monkeypatch.setattr(speaker_dialogs.CompressionDriverEditDialog, "exec",
                            lambda self: QDialog.Accepted)
        monkeypatch.setattr(speaker_dialogs.CompressionDriverEditDialog, "driver",
                            lambda self: OWN)
        dlg._add_cd()
        assert [d.name for d in speaker_dialogs.user_cds()] == [OWN.name]
        assert dlg.cd.currentData() == OWN.name
        assert dlg.b_cd_edit.isEnabled() and dlg.b_cd_remove.isEnabled()
        assert f"{OWN.exit_mm:g}" in dlg.cd_note.text()

        shown = []
        monkeypatch.setattr(speaker_dialogs.QMessageBox, "warning",
                            lambda *args: shown.append(args[-1]))
        dlg._add_cd()
        assert shown and OWN.name in shown[-1]
        assert [d.name for d in speaker_dialogs.user_cds()] == [OWN.name]

        edited = replace(OWN, brand="Edited")
        monkeypatch.setattr(speaker_dialogs.CompressionDriverEditDialog, "driver",
                            lambda self: edited)
        dlg._edit_cd()
        assert speaker_dialogs.cd_named(OWN.name).brand == "Edited"

        monkeypatch.setattr(speaker_dialogs.QMessageBox, "question",
                            lambda *args: QMessageBox.Yes)
        dlg._remove_cd()
        assert speaker_dialogs.user_cds() == []
        assert dlg.cd.currentData() == speaker_top.default_cd().name


def test_the_chosen_horn_driver_does_not_overwrite_the_own_ones(no_speaker_settings):
    own_cd()
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, "top")
        dlg.fill_cds(OWN.name)
        dlg.remember()
    assert qsettings().value("speaker_cd") == OWN.name
    assert [d.name for d in speaker_dialogs.user_cds()] == [OWN.name]
    with speaker_dialog() as second:
        assert second.cd.currentData() == OWN.name
        assert [d.name for d in speaker_dialogs.user_cds()] == [OWN.name]


def test_a_horn_driver_without_data_says_so(no_speaker_settings):
    speaker_dialogs.save_user_cds([CompressionDriver(name="Bare", exit_mm=25.4)])
    with speaker_dialog() as dlg:
        dlg.fill_cds("Bare")
        dlg._cd_changed()
        assert "unknown" in dlg.cd_note.text() and "25.4" in dlg.cd_note.text()
        dlg.fill_cds("gone")
        assert dlg.cd.currentData() == speaker_top.default_cd().name
    own_cd()
    assert speaker_dialogs.cd_named("").name == speaker_top.default_cd().name
    assert speaker_dialogs.cd_named(None).name == speaker_top.default_cd().name
    assert speaker_dialogs.design_from_options(top_options(cd="gone")).cd.name \
        == speaker_top.default_cd().name
    assert speaker_dialogs.design_from_options(top_options(cd=None)).cd.name \
        == speaker_top.default_cd().name


# ------------------------------------------------------------------ the worksheet

def test_the_worksheet_gets_the_panels_of_the_cabinet_and_undoes_once(win):
    own_cd()
    sheet = win.doc.sheet
    sheet.sheet_w, sheet.sheet_h = None, None
    paths, layers, steps = len(sheet.paths), list(sheet.layers), len(win.doc.undo_stack)
    panels = len(speaker_top.design_panels(top_design()))
    added = win.make_speaker_sheet(top_options())
    assert added and "speaker cabinet" in win.hint.text().lower()
    assert panels >= 6 and "printed pieces" not in win.hint.text()
    assert len(win.doc.undo_stack) == steps + 1 and len(sheet.paths) == paths + len(added)
    win.doc.undo()
    assert len(sheet.paths) == paths and list(sheet.layers) == layers
    assert len(win.doc.undo_stack) == steps


def test_the_cut_list_of_a_top_has_the_panels_of_its_box(no_speaker_settings):
    own_cd()
    rows = speaker_dialogs.cut_list_rows(top_options())
    assert len(rows) == len(speaker_top.top_design_panels(top_design()))
    assert {row["name"] for row in rows} == {it["label"]
                                             for it in speaker_top.top_design_panels(top_design())}
    text = speaker_dialogs.cut_list_text(top_options()).splitlines()
    assert len(text) == len(rows) + 1
    assert all(len(line.split("\t")) == 6 for line in text)


def test_a_bad_top_leaves_the_worksheet_untouched(win):
    own_cd()
    sheet = win.doc.sheet
    paths, steps = len(sheet.paths), len(win.doc.undo_stack)
    assert win.make_speaker_sheet(top_options(vb="geen")) is None
    assert len(sheet.paths) == paths and len(win.doc.undo_stack) == steps
    assert win.hint.text()


# ------------------------------------------------------------------ the 3D model

def test_the_model_stands_the_waveguide_next_to_the_cabinet(win):
    own_cd()
    bed = (1200.0, 600.0, 400.0)
    options = top_options(mode="model", bed_w=bed[0], bed_d=bed[1], bed_h=bed[2])
    design = speaker_dialogs.design_from_options(options)
    items = speaker_top.design_panels(design)
    dummies = [f"Speaker cabinet - {name}"
               for name, _m in speaker_top.driver_solids(design)]
    mounted = [f"Speaker cabinet - {name}"
               for name, _m in speaker_top.mounted_solids(design)]
    pieces = speaker_top.waveguide_pieces(design, bed, "pennen")
    want_panels = sum(m.volume() for m in speaker_top.cabinet_manifolds(design))
    want_pieces = sum(m.volume() for _name, m in pieces)
    groups, steps = len(win.doc.groups), len(win.doc.undo_stack)
    was_bed = win.settings.bed_size
    win.settings.bed_size = bed
    try:
        made = win.make_speaker_model(options)
    finally:
        win.settings.bed_size = was_bed
    assert made and len(made) == len(items) + len(dummies) + len(mounted) + len(pieces)
    assert len(win.doc.groups) == groups + len(made)
    assert len(win.doc.undo_stack) == steps + 1, "cabinet and waveguide are one command"
    panel_end, dummy_end = len(items), len(items) + len(dummies)
    assert [g.name for g in made[:panel_end]] == [f"Speaker cabinet - {it['label']}"
                                                   for it in items]
    assert [g.name for g in made[dummy_end:dummy_end + len(mounted)]] == mounted
    assert {g.name for g in made[-len(pieces):]} == {name for name, _m in pieces}
    piece_text = (f"{len(pieces)} printed piece" if len(pieces) == 1
                  else f"{len(pieces)} printed pieces")
    assert piece_text in win.hint.text()
    assert not any(g.color == "#c62828" for g in made), win.hint.text()
    got_panels = sum(g.ents.to_manifold().volume() for g in made[:panel_end])
    got_pieces = sum(g.ents.to_manifold().volume() for g in made[-len(pieces):])
    assert got_panels == pytest.approx(want_panels, rel=1e-6)
    assert got_pieces == pytest.approx(want_pieces, rel=1e-6)
    win.doc.undo()
    assert len(win.doc.groups) == groups and len(win.doc.undo_stack) == steps


def test_a_waveguide_that_does_not_fit_the_bed_still_leaves_the_cabinet(win):
    own_cd()
    options = top_options(mode="model", wg_length=300.0, bed_w=100.0, bed_d=100.0,
                          bed_h=100.0)
    design = speaker_dialogs.design_from_options(options)
    labels = [it["label"] for it in speaker_top.design_panels(design)]
    groups, steps = len(win.doc.groups), len(win.doc.undo_stack)
    made = win.make_speaker_model(options)
    assert made
    names = [g.name for g in made]
    assert names[:len(labels)] == [f"Speaker cabinet - {label}" for label in labels]
    assert "Speaker cabinet - Waveguide" in names
    assert "Speaker cabinet - Woofer" in names
    assert "Speaker cabinet - Compression driver" in names
    assert not any(name.startswith("Waveguide") for name in names)
    assert not any(g.color == "#c62828" for g in made), win.hint.text()
    hint = win.hint.text()
    assert "mm). The waveguide does not fit in 100 x 100 x 100 mm" in hint
    assert "needs at least" in hint
    assert len(win.doc.groups) == groups + len(made)
    assert len(win.doc.undo_stack) == steps + 1
    win.doc.undo()
    assert len(win.doc.groups) == groups and len(win.doc.undo_stack) == steps


def test_a_long_waveguide_in_the_model_clashes_with_nothing(win):
    own_cd()
    options = top_options(mode="model", driver="PA460-8", count=2.0, vb=80.0,
                          th_h=100.0, th_v=40.0, f_ctrl=700.0, wg_length=0.0)
    design = speaker_dialogs.design_from_options(options)
    cab = speaker_top.cabinet(design)
    assert cab["air"]["depth_extra"] > 0.0        # the box really grew for the waveguide
    made = win.make_speaker_model(options)
    assert made
    assert not any(g.color == "#c62828" for g in made), win.hint.text()
    assert "clash" not in win.hint.text()
    win.doc.undo()


def test_the_pieces_of_the_waveguide_stay_clear_of_a_cabinet_wider_than_the_bed(win):
    """A cabinet that is wider than the bed leaves no width beside it. The pieces of the waveguide
    are then laid beside it, over the side of the bed, instead of slid back onto the bed: there
    they stood in the cabinet and in one another."""
    own_cd()
    bed = (220.0, 220.0, 250.0)
    options = top_options(mode="model", driver="PA460-8", count=2.0, vb=80.0, th_h=100.0,
                          th_v=40.0, f_ctrl=700.0, bed_w=bed[0], bed_d=bed[1], bed_h=bed[2])
    design = speaker_dialogs.design_from_options(options)
    assert speaker_top.cabinet(design)["outer"][0] > bed[0]     # too wide for this bed
    was_bed = win.settings.bed_size
    win.settings.bed_size = bed
    try:
        made = win.make_speaker_model(options)
    finally:
        win.settings.bed_size = was_bed
    assert made
    assert not any(g.color == "#c62828" for g in made), win.hint.text()
    assert "clash" not in win.hint.text()
    boxes = {g.name: tuple(g.ents.to_manifold().bounding_box()) for g in made}
    right = max(b[3] for n, b in boxes.items() if n.startswith("Speaker cabinet -"))
    laid = [b for n, b in boxes.items() if not n.startswith("Speaker cabinet -")]
    assert laid and all(b[0] >= right for b in laid)
    win.doc.undo()


def test_the_waveguide_and_the_drivers_stand_where_the_cabinet_says(win):
    own_cd()
    options = top_options(mode="model")
    design = speaker_dialogs.design_from_options(options)
    cab = speaker_top.cabinet(design)
    t = float(cab["thickness"])
    cx, cy = (float(v) for v in cab["cd_center"])
    bx, by, _bz = win.settings.bed_size
    shift = (bx / 2.0 - float(cab["outer"][0]) / 2.0, by / 2.0 - float(cab["outer"][1]) / 2.0,
             0.0)
    horned = dict(speaker_top.mounted_solids(design, cab))["Waveguide"].bounding_box()
    assert abs(horned[1]) < 0.5                    # the mouth is flush with the outside front
    assert abs((horned[0] + horned[3]) / 2.0 - (t + cx)) < 0.5
    assert abs((horned[2] + horned[5]) / 2.0 - (t + cy)) < 0.5
    seated = dict(speaker_top.driver_solids(design, cab))["Woofer"].bounding_box()
    made = win.make_speaker_model(options)
    assert made
    boxes = {g.name: tuple(g.ents.to_manifold().bounding_box()) for g in made}
    horn = boxes["Speaker cabinet - Waveguide"]
    assert abs(horn[1] - shift[1]) < 0.5           # in the model the mouth stays flush with the front
    assert abs((horn[0] + horn[3]) / 2.0 - (shift[0] + t + cx)) < 0.5
    assert abs((horn[2] + horn[5]) / 2.0 - (shift[2] + t + cy)) < 0.5
    woofer = boxes["Speaker cabinet - Woofer"]
    assert abs((woofer[0] + woofer[3]) / 2.0 - ((seated[0] + seated[3]) / 2.0 + shift[0])) < 0.5
    assert abs((woofer[2] + woofer[5]) / 2.0 - ((seated[2] + seated[5]) / 2.0 + shift[2])) < 0.5
    assert abs(woofer[4] - (shift[1] + design.driver.depth)) < 0.5
    win.doc.undo()


def test_the_pieces_of_the_waveguide_lie_next_to_the_cabinet(win, monkeypatch):
    own_cd()
    fake_pieces(monkeypatch, 3)
    bed = (1200.0, 600.0, 400.0)
    options = top_options(mode="model", bed_w=bed[0], bed_d=bed[1], bed_h=bed[2])
    design = speaker_dialogs.design_from_options(options)
    items = speaker_top.design_panels(design)
    dummies = [f"Speaker cabinet - {name}"
               for name, _m in speaker_top.driver_solids(design)]
    mounted = [f"Speaker cabinet - {name}"
               for name, _m in speaker_top.mounted_solids(design)]
    panel_names = {f"Speaker cabinet - {it['label']}" for it in items}
    was_bed = win.settings.bed_size                 # the row starts beside the cabinet on the bed
    win.settings.bed_size = bed
    try:
        made = win.make_speaker_model(options)
    finally:
        win.settings.bed_size = was_bed
    assert made and len(made) == len(items) + len(dummies) + len(mounted) + 3
    boxes = [tuple(g.ents.to_manifold().bounding_box()) for g in made]
    cab = [b for b, g in zip(boxes, made) if g.name in panel_names]
    wg = [b for b, g in zip(boxes, made) if not g.name.startswith("Speaker cabinet -")]
    assert len(cab) == len(items)
    assert len(wg) == 3
    assert "3 printed pieces" in win.hint.text()
    assert not any(g.color == "#c62828" for g in made), win.hint.text()
    right = max(b[3] for b in cab)                 # every piece starts beside the cabinet
    assert all(b[0] >= right for b in wg)
    assert all(b[1] >= 0.0 and b[4] <= 600.0 and abs(b[2]) < 1e-6 for b in wg)
    win.doc.undo()


def test_a_clash_in_the_preview_is_named_and_coloured_red(win, monkeypatch):
    own_cd()
    fake_pieces(monkeypatch, 0)
    overlap = mf.Manifold.cube([20.0, 20.0, 20.0]).translate((100.0, -10.0, 100.0))

    def dummies(_design, _cab=None, trim=None):
        return [("Woofer", overlap)]

    def mounted(_design, _cab=None, trim=None):
        return [("Waveguide", overlap)]

    monkeypatch.setattr(speaker_top, "driver_solids", dummies)
    monkeypatch.setattr(speaker_top, "mounted_solids", mounted)
    made = win.make_speaker_model(top_options(mode="model"))
    assert made
    red = {g.name for g in made if g.color == "#c62828"}
    assert {"Speaker cabinet - Woofer", "Speaker cabinet - Waveguide"} <= red
    assert "2 parts of the preview clash" in win.hint.text()
    assert "Speaker cabinet - Woofer" in win.hint.text()
    assert "Speaker cabinet - Waveguide" in win.hint.text()
    win.doc.undo()


def test_the_bed_of_the_options_is_used_and_junk_falls_back():
    assert window_sheet._bed_of({"bed_w": 300.0, "bed_h": 400.0}, (220.0, 220.0, 250.0)) \
        == [300.0, 220.0, 400.0]
    for junk in ("geen", None, "", 0.0, -5.0, []):
        assert window_sheet._bed_of({"bed_w": junk}, (220.0, 220.0, 250.0)) \
            == [220.0, 220.0, 250.0]
    assert window_sheet._bed_of({}, (220.0, 220.0, 250.0)) == [220.0, 220.0, 250.0]


def test_the_design_of_a_top_goes_to_the_right_module(no_speaker_settings):
    own_cd()
    assert window_sheet._speaker_source(speaker_dialogs.design_from_options(top_options()))[0] \
        is speaker_top
    assert window_sheet._speaker_source(speaker_dialogs.design_from_options(
        top_options(box="vented")))[0] is speaker_box
    assert window_sheet._speaker_source(speaker_dialogs.design_from_options(
        top_options(box="front_horn")))[0] is speaker_dialogs.sh


def test_the_top_starts_with_its_zobel_and_asks_for_the_step_and_the_edges():
    o = speaker_dialogs.defaults()
    assert o["zobel"] is True and o["bsc"] is False and o["edge"] == "square"
    design = speaker_dialogs.design_from_options(dict(top_options(), bsc=True,
                                                      edge="round", edge_r=12.0))
    assert design.bsc and design.edge == "round" and design.edge_r == 12.0


# --------------------------------------------------------- the measured curves of the drivers

MEAS_F = np.geomspace(100.0, 8000.0, 60)


def meas_files(tmp_path):
    """An FRD and a ZMA of a driver on disk, as a measurement program would write them: a flat
    88 dB at one metre of 2.83 V and a flat 8 ohm."""
    frd = smeas.write_frd(tmp_path / "woofer.frd", MEAS_F, [88.0] * MEAS_F.size,
                          [0.0] * MEAS_F.size, curve="on-axis SPL at 1 m")
    zma = smeas.write_zma(tmp_path / "woofer.zma", MEAS_F, [8.0] * MEAS_F.size,
                          curve="input impedance")
    return str(frd), str(zma)


def test_a_measured_curve_loads_with_its_file_name_and_clears_again(no_speaker_settings,
                                                                    monkeypatch, tmp_path):
    frd, zma = meas_files(tmp_path)
    asked = {"path": frd}
    monkeypatch.setattr(speaker_dialogs.QFileDialog, "getOpenFileName",
                        staticmethod(lambda *a, **k: (asked["path"], "")))
    with speaker_dialog() as dlg:
        top_fields(dlg)
        dlg.b_w_frd.click()
        assert "woofer FRD: woofer.frd" in dlg.w_meas_note.text()
        assert dlg.b_w_clear.isEnabled(), "something is loaded: the clear button works"
        asked["path"] = zma
        dlg.b_w_zma.click()
        assert "woofer ZMA: woofer.zma" in dlg.w_meas_note.text()
        assert dlg.b_w_clear.isEnabled()
        o = dlg.options()
        assert smeas.curve_from_json(o["woofer_frd"])["db"][0] == pytest.approx(88.0)
        assert smeas.curve_from_json(o["woofer_zma"])["ohm"][0] == pytest.approx(8.0)
        assert "cd_frd" not in o and "cd_zma" not in o
        design = speaker_dialogs.design_from_options(o)
        assert isinstance(design, speaker_top.Design)
        assert design.woofer_frd and design.woofer_zma and not design.cd_frd
        dlg.b_w_clear.click()
        assert dlg.w_meas_note.text() == ""
        assert not dlg.b_w_clear.isEnabled()
        assert "woofer_frd" not in dlg.options()
        assert not speaker_dialogs.design_from_options(dlg.options()).woofer_frd


def test_a_file_that_is_no_curve_is_said_and_changes_nothing(no_speaker_settings, monkeypatch,
                                                             tmp_path):
    bad = tmp_path / "broken.frd"
    bad.write_text("hello\nworld\n", encoding="utf-8")
    warned = []
    monkeypatch.setattr(speaker_dialogs.QFileDialog, "getOpenFileName",
                        staticmethod(lambda *a, **k: (str(bad), "")))

    class FakeBox:
        @staticmethod
        def warning(*args):
            warned.append(args)

    monkeypatch.setattr(speaker_dialogs, "QMessageBox", FakeBox)
    with speaker_dialog() as dlg:
        top_fields(dlg)
        dlg.b_w_frd.click()
        assert warned and "broken.frd" in str(warned[0])
        assert dlg.w_meas_note.text() == ""
        assert "woofer_frd" not in dlg.options()


def test_the_measured_curves_are_remembered_as_data_and_come_back(no_speaker_settings):
    """The setting holds the curve itself and the name of its file - never a path, because a
    design is self-contained and a measurement belongs to the drivers that were chosen."""
    text = smeas.curve_to_json({"f": list(MEAS_F), "db": [91.0] * MEAS_F.size,
                                "phase_deg": None})
    with speaker_dialog() as first:
        top_fields(first)
        first._set_measured("woofer_frd", "my woofer.frd", text)
        first.remember()
        kept = str(qsettings().value(speaker_dialogs.SETTING_MEASURED, "") or "")
        assert "my woofer.frd" in kept
        back = speaker_dialogs.measured_from_json(kept)
        assert smeas.curve_from_json(back["woofer_frd"][1])["db"][0] == pytest.approx(91.0)
    with speaker_dialog() as second:
        assert "my woofer.frd" in second.w_meas_note.text()
        assert smeas.curve_from_json(second.options()["woofer_frd"])["db"][0] \
            == pytest.approx(91.0)
        assert second.b_w_clear.isEnabled()
        assert not second.c_meas_note.text()


def test_the_response_shows_the_measured_curve_beside_its_branch(no_speaker_settings,
                                                                 monkeypatch, tmp_path):
    frd, _zma = meas_files(tmp_path)
    monkeypatch.setattr(speaker_dialogs.QFileDialog, "getOpenFileName",
                        staticmethod(lambda *a, **k: (frd, "")))
    with speaker_dialog() as dlg:
        top_fields(dlg)
        dlg.b_w_frd.click()
        dlg._recompute()
        curves = dlg.curves()
        f = np.asarray(curves["freqs"], dtype=float)
        mw = np.asarray(curves["measured_woofer"], dtype=float)
        mc = np.asarray(curves["measured_cd"], dtype=float)
        assert np.nanmedian(mw) == pytest.approx(88.0, abs=0.05)
        assert np.all(np.isnan(mw[(f < 100.0) | (f > 8000.0)])), "nothing outside the band"
        assert np.all(np.isnan(mc))
        dlg.top_graph.resize(600, 320)
        assert not dlg.top_graph.grab().isNull(), "the graph paints with the line in it"


def test_the_export_writes_the_top_as_four_files(no_speaker_settings, monkeypatch, tmp_path):
    monkeypatch.setattr(speaker_dialogs.QFileDialog, "getExistingDirectory",
                        staticmethod(lambda *a, **k: str(tmp_path)))
    with speaker_dialog() as dlg:
        top_fields(dlg)
        dlg._recompute()
        dlg.b_export.click()
        stem = speaker_dialogs.curve_stem(dlg._reference_name(dlg.options()))
        assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
            [stem + ".frd", stem + "-woofer.frd", stem + "-horn.frd", stem + ".zma"])
        back = smeas.read_frd(tmp_path / (stem + ".frd"))
        assert len(back["f"]) > 100 and back["phase_deg"] is not None
        z = smeas.read_zma(tmp_path / (stem + ".zma"))
        assert np.min(z["ohm"]) > 0.5 and z["phase_deg"] is not None
        assert "written" in dlg.export_note.text()


def test_the_export_of_a_box_writes_one_frd_and_one_zma(no_speaker_settings, monkeypatch,
                                                        tmp_path):
    monkeypatch.setattr(speaker_dialogs.QFileDialog, "getExistingDirectory",
                        staticmethod(lambda *a, **k: str(tmp_path)))
    with speaker_dialog() as dlg:
        top_fields(dlg)
        dlg._set_data(dlg.box, "vented")
        dlg._recompute()
        assert dlg.curves() is not None, "the box of the fields builds"
        monkeypatch.setattr(speaker_dialogs.QFileDialog, "getExistingDirectory",
                            staticmethod(lambda *a, **k: ""))
        dlg.b_export.click()
        assert not list(tmp_path.iterdir()), "a cancelled picker writes nothing"
        monkeypatch.setattr(speaker_dialogs.QFileDialog, "getExistingDirectory",
                            staticmethod(lambda *a, **k: str(tmp_path)))
        dlg.b_export.click()
        stem = speaker_dialogs.curve_stem(dlg._reference_name(dlg.options()))
        assert sorted(p.name for p in tmp_path.iterdir()) == sorted([stem + ".frd", stem + ".zma"])
        assert smeas.read_frd(tmp_path / (stem + ".frd"))["phase_deg"] is None


def test_the_export_of_a_horn_loaded_top_has_its_two_branches(no_speaker_settings, monkeypatch,
                                                              tmp_path):
    monkeypatch.setattr(speaker_dialogs.QFileDialog, "getExistingDirectory",
                        staticmethod(lambda *a, **k: str(tmp_path)))
    with speaker_dialog() as dlg:
        top_fields(dlg)
        dlg._set_data(dlg.box, "hl_top")
        dlg._enable_fields()
        dlg._recompute()
        assert dlg.curves() is not None, "the horn-loaded top of the fields builds"
        dlg.b_export.click()
        stem = speaker_dialogs.curve_stem(dlg._reference_name(dlg.options()))
        assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
            [stem + ".frd", stem + "-mid.frd", stem + "-horn.frd", stem + ".zma"])
        assert smeas.read_frd(tmp_path / (stem + "-mid.frd"))["phase_deg"] is None
        back = smeas.read_frd(tmp_path / (stem + ".frd"))
        assert len(back["f"]) > 100 and np.all(np.isfinite(back["db"]))


def test_the_measured_settings_and_the_file_name_are_strict():
    assert speaker_dialogs.measured_to_json({}) == "{}"
    assert speaker_dialogs.measured_to_json({"woofer_frd": None,
                                             "cd_zma": ("a.frd", "{}")}) \
        == speaker_dialogs.measured_to_json({"cd_zma": ("a.frd", "{}")})
    for junk in ("", "{not json", "[]", "null", '{"woofer_frd": 5}',
                 '{"woofer_frd": {"name": "x", "curve": "junk"}}'):
        assert speaker_dialogs.measured_from_json(junk) == {}
    assert speaker_dialogs.curve_of({"cd_frd": {"f": [1.0]}}, "cd_frd") == {"f": [1.0]}
    assert speaker_dialogs.curve_of({}, "cd_frd") == {}
    assert speaker_dialogs.curve_of(None, "cd_frd") == {}
    assert speaker_dialogs.curve_stem("8PS21 - Top: v2/8") == "8PS21-Top-v2-8"
    assert speaker_dialogs.curve_stem("   ") == "volura"
