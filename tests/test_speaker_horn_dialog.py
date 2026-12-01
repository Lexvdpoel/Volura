"""The two bass horns in the "Speaker Cabinet…" dialog and the panels they put in the window.

``speaker_horn`` is tested on its own; this file is about the same three places where it meets
the rest of the program: the dialog, the settings and the document. A horn takes the place of
the port page, gives its own curves to the graph, adds a section to the answers and remembers
every one of its own fields - and turning back to a vented box must leave the box of part 1
exactly as it was. The window is walked for both kinds of horn: the panels are arranged on a
big sheet of the shop with every hole on its own panel, and the 3D preview has one group per
panel with the same volume as the horn that was planned.

Run with:  python -m pytest tests/test_speaker_horn_dialog.py
"""
import contextlib
import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import nesting, speaker_box, speaker_dialogs, speaker_horn  # noqa: E402
from volura.settings import qsettings  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

#: mm, a big sheet from the shop, on which the search for a place is not a walk in centimetres
BIG_SHEET = (2500.0, 1250.0)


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


def big_sheet(win):
    """The document of `win` on a big sheet of the shop, with the usual margin and gap."""
    sheet = win.doc.sheet
    sheet.sheet_w, sheet.sheet_h = BIG_SHEET
    sheet.sheet_margin, sheet.sheet_gap = 5.0, 2.0
    sheet.sheet_count = 1
    return sheet


def lies_within(inner, outer, tol=1e-6) -> bool:
    """Does `inner` lie on `outer`: its box within that box and its middle in the polygon."""
    a, b = np.asarray(inner, dtype=float), np.asarray(outer, dtype=float)
    if not len(a) or not len(b):
        return not len(a)
    if (a[:, 0].min() < b[:, 0].min() - tol or a[:, 1].min() < b[:, 1].min() - tol
            or a[:, 0].max() > b[:, 0].max() + tol or a[:, 1].max() > b[:, 1].max() + tol):
        return False
    return nesting._point_in_poly(b, a.mean(axis=0))


def horn_options(box="front_horn", **changes):
    """A front or tapped horn of the 18" sub, with a mouth small enough to build in a second."""
    o = speaker_dialogs.defaults()
    o.update({"driver": "18DS115", "box": box, "kind": "sub", "power": 200.0,
              "size": 40.0, "filters": False, "labels": True, "mode": "sheet"})
    o.update(changes)
    return o


# ------------------------------------------------------------------ the pages

def graph_tab(dlg, key: str) -> int:
    """The number of the tab of one of the graphs, so a test does not depend on their order."""
    return next(i for i, (k, _label, _unit) in enumerate(speaker_dialogs.GRAPHS) if k == key)


def test_a_horn_takes_the_place_of_the_port_page(no_speaker_settings):
    with speaker_dialog() as dlg:
        dlg.box.setCurrentIndex(dlg.box.findData("front_horn"))
        dlg._enable_fields()
        assert dlg.tabs.isTabVisible(dlg._horn_tab)
        assert not dlg.tabs.isTabVisible(dlg._port_tab)
        assert dlg.result_tabs.isTabVisible(dlg._section_tab)
        assert not dlg.alignment.isEnabled() and not dlg.shape.isEnabled()
        assert not dlg.port_kind.isEnabled() and not dlg.port_area.isEnabled()
        assert dlg.compression.isEnabled() and not dlg.tap.isEnabled()


def test_turning_back_to_a_box_leaves_part_1_as_it_was(no_speaker_settings):
    with speaker_dialog() as dlg:
        dlg.box.setCurrentIndex(dlg.box.findData("front_horn"))
        dlg._enable_fields()
        dlg.box.setCurrentIndex(dlg.box.findData("vented"))
        dlg._enable_fields()
        assert dlg.tabs.isTabVisible(dlg._port_tab)
        assert not dlg.tabs.isTabVisible(dlg._horn_tab)
        assert not dlg.result_tabs.isTabVisible(dlg._section_tab)
        assert dlg.alignment.isEnabled() and dlg.shape.isEnabled()
        assert dlg.port_kind.isEnabled() and dlg.port_area.isEnabled()
        vented = speaker_dialogs.design_from_options(dlg.options())
        assert not isinstance(vented, speaker_horn.Design)


# ------------------------------------------------------------------ the answers

def test_the_dialog_plots_the_curves_of_a_horn(no_speaker_settings):
    with speaker_dialog() as dlg:
        dlg.fill_drivers("18DS115")
        dlg.box.setCurrentIndex(dlg.box.findData("front_horn"))
        dlg._recompute()
        assert not dlg._error
        built = dlg.design()
        assert isinstance(built, speaker_horn.Design)
        want = speaker_horn.response(built.driver, built)
        for key in ("spl", "max_spl", "phase_deg", "delay_ms", "excursion_mm", "impedance",
                    "mouth_ms", "throat_ms", "port_ms"):
            assert key in dlg.curves()
        assert np.allclose(np.asarray(dlg.curves()["spl"], dtype=float),
                           np.asarray(want["spl"], dtype=float))
        names = [dlg.summary.item(r, 0).text() for r in range(dlg.summary.rowCount())]
        assert "Low end -3 dB" in names
        assert "Mouth of the matched one" in names


def test_the_maximum_of_a_horn_names_the_limit_that_rules_it(no_speaker_settings):
    """A horn is held down by the air in its duct as much as by its cone, so the graph of the
    maximum has to say which of the two rules, and in the words the model speaks."""
    with speaker_dialog() as dlg:
        dlg.fill_drivers("18DS115")
        dlg.box.setCurrentIndex(dlg.box.findData("front_horn"))
        dlg._recompute()
        dlg.graph_tabs.setCurrentIndex(graph_tab(dlg, "max_spl"))
        note = dlg.graph_note.text()
        assert "held down by" in note
        assert any(str(v) in note for v in speaker_box.SPL_LIMITS.values())
        want = speaker_horn.response(dlg.design().driver, dlg.design())
        top = np.asarray(dlg.curves()["max_spl"], dtype=float)
        assert np.all(np.isfinite(top))
        assert list(top) == pytest.approx(list(np.asarray(want["max_spl"], dtype=float)),
                                          rel=1e-9)
        dlg.graph.resize(520, 300)
        assert not dlg.graph.grab().isNull()


def test_the_horn_section_is_drawn_for_a_horn_and_empty_for_a_box(no_speaker_settings):
    with speaker_dialog() as dlg:
        dlg.fill_drivers("18DS115")
        dlg.box.setCurrentIndex(dlg.box.findData("tapped_horn"))
        dlg._recompute()
        assert dlg.section.section is not None
        assert dlg.section.section["air"] and dlg.section.section["wood"]
        dlg.box.setCurrentIndex(dlg.box.findData("sealed"))
        dlg._recompute()
        assert dlg.section.section is None


def test_a_horn_that_cannot_be_built_disables_the_way_out(no_speaker_settings):
    with speaker_dialog() as dlg:
        dlg.fill_drivers("18DS115")
        dlg.box.setCurrentIndex(dlg.box.findData("front_horn"))
        for field in (dlg.horn_width, dlg.horn_depth, dlg.horn_height):
            field.setValue(300.0)
        dlg._recompute()
        assert dlg._error
        assert not dlg.b_sheet.isEnabled() and not dlg.b_model.isEnabled()
        assert dlg.section.section is None


def test_the_dialog_remembers_every_horn_field(no_speaker_settings):
    with speaker_dialog() as first:
        first.fill_drivers("18DS115")
        first.box.setCurrentIndex(first.box.findData("tapped_horn"))
        first.fc.setValue(45.0)
        first.size.setValue(55.0)
        first.flare.setCurrentIndex(first.flare.findData("conical"))
        first.space.setCurrentIndex(first.space.findData("quarter"))
        first.tap.setValue(0.3)
        first.st_cm2.setValue(800.0)
        first.sm_cm2.setValue(50000.0)
        first.length.setValue(1200.0)
        first.vtc.setValue(3.0)
        first.vrc.setValue(6.0)
        first.remember()
    with speaker_dialog() as second:
        assert second.box.currentData() == "tapped_horn"
        assert second.driver.currentData() == "18DS115"
        assert second.fc.value() == pytest.approx(45.0)
        assert second.size.value() == pytest.approx(55.0)
        assert second.flare.currentData() == "conical"
        assert second.space.currentData() == "quarter"
        assert second.tap.value() == pytest.approx(0.3)
        assert second.st_cm2.value() == pytest.approx(800.0)
        assert second.sm_cm2.value() == pytest.approx(50000.0)
        assert second.length.value() == pytest.approx(1200.0)
        assert second.vtc.value() == pytest.approx(3.0)
        assert second.vrc.value() == pytest.approx(6.0)


def test_the_horn_design_turns_the_fields_of_the_dialog_over(no_speaker_settings):
    design = speaker_dialogs.design_from_options(
        horn_options("front_horn", thickness=18.0, st_cm2=1000.0, sm_cm2=100000.0,
                     horn_width=900.0, horn_depth=800.0, horn_height=700.0))
    assert isinstance(design, speaker_horn.Design)
    assert design.st == pytest.approx(0.1)          # 1000 cm2 is 0.1 m2
    assert design.sm == pytest.approx(10.0)         # 100000 cm2 is 10 m2
    assert design.width == pytest.approx(900.0 - 36.0)   # the outer width is the inner room
    assert design.depth == pytest.approx(800.0 - 36.0)
    assert design.height == pytest.approx(700.0 - 36.0)
    free = speaker_dialogs.design_from_options(horn_options(width=0.0))
    assert free.width == 0.0 and free.depth == 0.0 and free.height == 0.0


# ------------------------------------------------------------------ the worksheet

def test_a_horn_is_arranged_on_the_sheet_in_seconds(win):
    for box in ("front_horn", "tapped_horn"):
        sheet = big_sheet(win)
        design = speaker_dialogs.design_from_options(horn_options(box))
        items = speaker_horn.design_panels(design)
        start = time.perf_counter()
        added = win.make_speaker_sheet(horn_options(box))
        dt = time.perf_counter() - start
        assert added, box
        assert dt < 15.0, f"{box}: arranging the panels took {dt:.1f} s"
        assert nesting.outside_paths(sheet) == []
        panel = {int(p.src): np.asarray(p.pts, dtype=float) for p in list(sheet.paths)
                 if p.filled and p.src and p.layer != sheet.default_layer("engrave")
                 and p in added}
        assert len(panel) == len(items)
        for p in added:
            src = int(p.src)
            if src in panel:
                assert lies_within(p.pts, panel[src]), f"src {src} lies off its own panel"


# ------------------------------------------------------------------ the 3D model

def test_a_horn_comes_in_the_model_as_one_group_per_panel(win):
    for box in ("front_horn", "tapped_horn"):
        design = speaker_dialogs.design_from_options(horn_options(box, mode="model"))
        items = speaker_horn.design_panels(design)
        want = sum(m.volume() for m in speaker_horn.cabinet_manifolds(design))
        groups = win.make_speaker_model(horn_options(box, mode="model"))
        assert groups and len(groups) == len(items), box
        assert {g.name for g in groups} == {f"Speaker cabinet - {it['label']}" for it in items}
        got = sum(g.ents.to_manifold().volume() for g in groups)
        assert got == pytest.approx(want, rel=1e-6)
        for g in groups:
            win.doc.remove_group(g.id)
