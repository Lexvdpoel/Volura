"""The tuning of a built vented box, checked against a measured impedance: ZMA in, port advice out.

A vented box shows two peaks in the impedance of its amplifier with the tuning between them;
``speaker_measure.tuning_from_impedance`` finds that dip in a curve that was read from a ZMA
file, and ``speaker_box.port_advice`` turns the dip into millimetres of port to add or to take
away. The tests below go the whole way round: the model computes the impedance of a box that
tunes to 44 Hz, it is written to a ZMA and read back, the tuner must say 44 Hz of it - with
measurement noise on it as well - and the dialog must put the curve on the impedance graph and
say what to do with the port.

Run with:  python -m pytest tests/test_speaker_tuning.py
"""
import contextlib
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from volura import speaker_box as sb  # noqa: E402
from volura import speaker_dialogs, speaker_measure as smeas  # noqa: E402
from volura.speaker_drivers import find_driver  # noqa: E402
from volura.settings import qsettings  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

#: a 12" pro driver of the library: its impedance dips close to the tuning of the box
DRV = find_driver("12NLW9300")

#: the dip of a lossless port is the tuning; with the losses of the model it lands a little
#: below it, and 44 Hz comes back as 44 +/- 0.5 - see the first test below
DESIGN_40 = sb.Design(DRV, box="vented", alignment="manual", vb=60.0, fb=40.0, power=100.0)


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


def impedance_of(design, freqs=None) -> np.ndarray:
    """The ohmic load of a design at `freqs`, as the impedance of the model gives it."""
    f = sb.frequencies() if freqs is None else np.asarray(freqs, dtype=float)
    e = sb.elements(design)
    _ud, _up, _u0, zb = sb.loop_currents(design, f, design.power_used)
    return np.abs(sb.impedance(e, design, f, zb))


def zma_of(design, path, freqs=None, noise=0.0, seed=0):
    """The impedance of `design` written as a ZMA, with `noise` of relative noise on it."""
    f = sb.frequencies() if freqs is None else np.asarray(freqs, dtype=float)
    ohm = impedance_of(design, f)
    if noise > 0:
        ohm = ohm * (1.0 + noise * np.random.default_rng(seed).standard_normal(ohm.size))
    return smeas.write_zma(path, f, ohm, curve="input impedance")


def graph_tab(dlg, key: str) -> int:
    """The number of the tab of one of the graphs, so a test does not depend on their order."""
    return next(i for i, (k, _label, _unit) in enumerate(speaker_dialogs.GRAPHS) if k == key)


# --------------------------------------------------------------------------
#  the tuner
# --------------------------------------------------------------------------

def test_the_dip_of_a_measured_impedance_is_the_tuning(tmp_path):
    """A box that models to 44 Hz, written and read back: the tuner says 44 Hz of it."""
    zma = zma_of(DESIGN_40.with_(fb=44.0), tmp_path / "box.zma")
    curve = smeas.read_zma(zma)
    assert curve["f"] and curve["ohm"]
    got = smeas.tuning_from_impedance(curve)
    assert got["ok"]
    assert got["fb"] == pytest.approx(44.0, abs=0.5)
    assert got["f_low"] < got["fb"] < got["f_high"]
    assert got["z_min"] > 0.0


def test_measurement_noise_still_finds_the_tuning(tmp_path):
    zma = zma_of(DESIGN_40.with_(fb=44.0), tmp_path / "noisy.zma", noise=0.02, seed=7)
    got = smeas.tuning_from_impedance(smeas.read_zma(zma))
    assert got["ok"]
    assert got["fb"] == pytest.approx(44.0, abs=1.0)


def test_a_sealed_box_is_said_to_have_no_port_dip():
    sealed = sb.Design(DRV, box="sealed", alignment="manual", vb=60.0)
    got = smeas.tuning_from_impedance({"f": list(sb.frequencies()),
                                       "ohm": list(impedance_of(sealed))})
    assert not got["ok"]
    assert got["note"] == ("This looks like a sealed box or a driver in free air: one peak, "
                           "no port dip.")


def test_a_curve_with_no_peak_or_too_little_in_it_says_so():
    f = np.logspace(np.log10(10.0), np.log10(300.0), 60)
    flat = smeas.tuning_from_impedance({"f": list(f), "ohm": [8.0] * f.size})
    assert not flat["ok"] and "peak" in flat["note"]
    high = smeas.tuning_from_impedance({"f": list(f), "ohm": list(impedance_of(
        DESIGN_40.with_(fb=44.0), freqs=f * 10.0))}, f_max=20.0)
    assert not high["ok"] and "20" in high["note"]
    assert not smeas.tuning_from_impedance({})["ok"]          # no curve at all
    assert not smeas.tuning_from_impedance(                   # a curve too short to be one
        {"f": [20.0, 40.0, 60.0], "ohm": [9.0, 12.0, 10.0]})["ok"]


# --------------------------------------------------------------------------
#  the advice about the port
# --------------------------------------------------------------------------

def test_a_lower_tuning_needs_a_longer_port_and_a_higher_a_shorter_one():
    assert sb.port_advice(DESIGN_40, 44.0)["change_mm"] > 0
    assert sb.port_advice(DESIGN_40, 36.0)["change_mm"] < 0
    same = sb.port_advice(DESIGN_40, 40.0)
    assert abs(same["change_mm"]) < 0.01
    assert same["fb_measured"] == pytest.approx(40.0)
    assert same["fb_design"] == pytest.approx(40.0)
    assert same["lphys_new"] == pytest.approx(same["lphys_built"], abs=0.01)
    assert not same["too_short"] and not same["too_long"]


def test_the_advice_follows_the_length_of_the_port():
    """The Helmholtz law the advice is built on: `fb ~ 1/sqrt(Leff)`, so the length of the
    port of `design.with_(fb=f)` is the built length times `(40 / f) ** 2`."""
    design = DESIGN_40.with_(port_area=200.0)
    leff = sb.port_of(design)["leff"]
    for f in (30.0, 44.0, 60.0):
        assert sb.port_of(design.with_(fb=f))["leff"] == pytest.approx(
            leff * (40.0 / f) ** 2, rel=1e-9)


def test_a_tube_that_does_not_fit_is_said(tmp_path):
    small = sb.Design(DRV, box="vented", alignment="manual", vb=5.0, fb=40.0, power=100.0)
    got = sb.port_advice(small, 120.0)             # a tuning of 120 Hz wants nine times the length
    assert got["change_mm"] > 0 and got["too_long"]
    sealed = sb.Design(DRV, box="sealed", alignment="manual", vb=60.0)
    with pytest.raises(ValueError):
        sb.port_advice(sealed, 44.0)               # a sealed box has no port
    with pytest.raises(ValueError):
        sb.port_advice(DESIGN_40, 0.0)             # and no tuning can be measured at zero


# --------------------------------------------------------------------------
#  the dialog
# --------------------------------------------------------------------------

def vented_fields(dlg):
    """The dialog on a 12 inch vented box of 60 litres tuned to 40 Hz."""
    dlg.fill_drivers(DRV.name)
    dlg._set_data(dlg.box, "vented")
    dlg._set_data(dlg.alignment, "manual")
    dlg.vb.setValue(60.0)
    dlg.fb.setValue(40.0)
    dlg._recompute()


def test_the_measured_impedance_shows_beside_the_model_and_says_what_to_do(
        no_speaker_settings, monkeypatch, tmp_path):
    zma = zma_of(DESIGN_40.with_(fb=44.0), tmp_path / "built.zma")
    asked = {"path": str(zma)}
    monkeypatch.setattr(speaker_dialogs.QFileDialog, "getOpenFileName",
                        staticmethod(lambda *a, **k: (asked["path"], "")))
    with speaker_dialog() as dlg:
        vented_fields(dlg)
        dlg.b_box_zma.click()
        assert dlg._box_zma is not None
        dlg.graph_tabs.setCurrentIndex(graph_tab(dlg, "impedance"))
        keys = [key for key, _label, _colour, _own in dlg.graph.series]
        assert keys == ["impedance", "measured_impedance"]
        assert dlg.graph.grab().isNull() is False, "the graph paints with both curves in it"
        tuning = smeas.tuning_from_impedance(dlg._box_zma)
        words = dlg.graph_note.text()
        assert f"Measured tuning {round(tuning['fb'], 1)}" in words
        assert "designed 40.0 Hz" in words and "longer" in words
        assert "Measured impedance of the box…" in dlg.b_box_zma.text()
        dlg.b_box_zma_clear.click()
        assert dlg._box_zma is None
        assert [key for key, _l, _c, _o in dlg.graph.series] == []
        assert "Measured tuning" not in dlg.graph_note.text()


def test_a_sealed_box_clears_the_measured_curve(no_speaker_settings, monkeypatch, tmp_path):
    zma = zma_of(DESIGN_40.with_(fb=44.0), tmp_path / "built.zma")
    monkeypatch.setattr(speaker_dialogs.QFileDialog, "getOpenFileName",
                        staticmethod(lambda *a, **k: (str(zma), "")))
    with speaker_dialog() as dlg:
        vented_fields(dlg)
        dlg.b_box_zma.click()
        assert dlg._box_zma is not None
        dlg._set_data(dlg.box, "sealed")
        assert dlg._box_zma is None, "a sealed box has no port to tune"
        dlg.graph_tabs.setCurrentIndex(graph_tab(dlg, "impedance"))
        assert "Measured tuning" not in dlg.graph_note.text()


def test_a_file_that_is_no_curve_is_said_and_changes_nothing(no_speaker_settings, monkeypatch,
                                                             tmp_path):
    bad = tmp_path / "broken.zma"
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
        vented_fields(dlg)
        dlg.b_box_zma.click()
        assert warned and "broken.zma" in str(warned[0])
        assert dlg._box_zma is None