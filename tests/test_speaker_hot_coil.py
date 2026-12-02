"""The voice coil of a driver when the box is driven hard: how hot it gets and what that costs.

The wire of a coil is a resistor of copper, and a hot resistor is a worse motor: at the AES
power a datasheet quotes, the winding of a PA driver stands some 180 K above the air of the
room and is nearly twice as resistive as it was cold. That costs level everywhere the cone
hangs on its own mass, and it costs damping. All of it is off by default, so a design that
says nothing about its coil is calculated with the cold datasheet number, exactly as it
always was; the sensitivity of a box stays that of a cold coil either way.

The dialog is looked at where it meets these numbers: the check box on the page of the room
and the cable, what it does to the graph of the maximum, and that a horn or a top is never
asked about its coil.

Run with:  python -m pytest tests/test_speaker_hot_coil.py
"""
import contextlib
import math
import os
import sys
from dataclasses import replace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtGui import QImage  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from volura import speaker_air as sa  # noqa: E402
from volura import speaker_bandpass as sp  # noqa: E402
from volura import speaker_box as sb  # noqa: E402
from volura import speaker_dialogs as sd  # noqa: E402
from volura import speaker_horn as sh  # noqa: E402
from volura import speaker_top as st  # noqa: E402
from volura.settings import qsettings  # noqa: E402
from volura.speaker_drivers import Driver  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

#: the same 15" PA woofer as the tests of the cabinet, but an 8 ohm coil, because the loss of
#: a hot coil is the ratio of two resistances and 8 ohm is the number one meets in a datasheet
DRV = Driver(name="Test 15", brand="Tested", size_inch=15.0, fs=35.0, qts=0.35, qes=0.4,
             qms=4.7, vas=45.0, sd=800.0, xmax=6.0, re=8.0, le=0.6, pe=400.0, spl=0.0,
             cutout=383.0, frame=395.0, depth=150.0, bolts=8, bolt_circle=375.0, bolt_d=6.0)

SEALED = sb.Design(DRV, box="sealed", alignment="manual", vb=60.0)
#: at the datasheet power of the driver, which is where a coil is at its hottest
HOT = sb.Design(DRV, box="sealed", alignment="manual", vb=60.0, power=400.0)
#: the same box with the heating of its coil taken seriously
ASKED = HOT.with_(hot_coil=True)
VENTED = sb.Design(DRV, box="vented", alignment="manual", vb=60.0, fb=40.0, power=400.0)

#: an 8" woofer and a horn driver with round numbers, for the last tests
WOO = Driver(name="Test 8", brand="Tested", size_inch=8.0, fs=45.0, qts=0.5, qes=0.6, qms=4.0,
             vas=12.0, sd=230.0, xmax=3.5, re=6.0, le=0.4, pe=200.0, spl=0.0,
             cutout=183.0, frame=195.0, depth=95.0, bolts=4, bolt_circle=176.0, bolt_d=5.0)
CD = st.CompressionDriver(name="Test CD", brand="Tested", exit_mm=25.4, re=8.0, le=0.05,
                          fs=900.0, sens=92.0, f_min=1000.0, f_top=18000.0, power=40.0,
                          bolts=2, bolt_circle=76.0, body_d=120.0, depth=90.0)

TOP = st.Design(WOO, CD, box="sealed", alignment="manual", vb=35.0, qtc=0.7,
                filters=False, power=20.0)
HORN = sh.Design(DRV, horn="front", fc=45.0, filters=False)
BAND = sp.Design(DRV, kind="4th", vr=30.0, vf=14.0, fb=70.0, af=30e-4, power=50.0)

#: the ratio a copper coil of 180 K has, which is what the whole feature turns on
RATIO = 1.0 + sb.ALPHA_CU * sb.RISE_RATED

F = np.logspace(math.log10(20.0), math.log10(500.0), 121)


def at(curves, freq: float) -> int:
    """the index of `freq` in the frequencies of a response"""
    return int(np.argmin(np.abs(np.asarray(curves["freqs"], dtype=float) - freq)))


def test_the_rated_power_gives_the_rise_of_the_rated_power():
    assert sb.coil_rise(400.0, 400.0) == pytest.approx(sb.RISE_RATED, rel=1e-12)
    assert sb.coil_rise(200.0, 400.0) == pytest.approx(0.5 * sb.RISE_RATED, rel=1e-12)
    assert sb.coil_rise(800.0, 400.0) == pytest.approx(2.0 * sb.RISE_RATED, rel=1e-12)
    # a typical pro-audio coil of some 200 degrees at AES power, so 180 K above the box
    assert sb.RISE_RATED == 180.0 and sb.COIL_MAX == 250.0


def test_a_coil_with_nothing_to_heat_stays_as_it_stands():
    for nothing in (0.0, -120.0, float("nan")):
        assert sb.coil_rise(nothing, 400.0) == 0.0
        assert sb.coil_rise(400.0, nothing) == 0.0
        assert sb.hot_re(8.0, nothing) == 8.0
    assert sb.hot_re(0.0, 180.0) == 0.0
    for bad in ("vierhonderd", None, True):
        with pytest.raises(ValueError):
            sb.coil_rise(bad, 400.0)
        with pytest.raises(ValueError):
            sb.hot_re(bad, 180.0)


def test_copper_grows_with_a_third_of_a_percent_per_kelvin():
    assert sb.hot_re(8.0, 0.0) == 8.0
    assert sb.hot_re(8.0, 180.0) == pytest.approx(8.0 * RATIO, rel=1e-12)
    assert RATIO == pytest.approx(1.707, abs=0.001)
    # aluminium winds a little lighter and grows a little faster
    assert sb.hot_re(8.0, 180.0, sb.ALPHA_AL) > sb.hot_re(8.0, 180.0)
    assert sb.ALPHA_AL == pytest.approx(0.00403, rel=1e-9)


def test_a_design_that_asks_nothing_of_its_coil_is_the_model_that_was():
    assert HOT.hot_coil is False
    assert (HOT.coil_rise_k, HOT.re_hot) == (0.0, DRV.re)
    assert sb.group(HOT)["re_hot"] == DRV.re
    plain = sb.response(DRV, HOT)
    assert not [key for key in plain if key.startswith("cold")]
    assert np.array_equal(plain["spl"], sb.response(DRV, HOT.with_(hot_coil=False))["spl"])
    assert sb.bandwidth(HOT)["plateau"] == pytest.approx(
        sb.bandwidth(HOT.with_(hot_coil=False))["plateau"], abs=1e-12)
    assert dict(sb.summary(HOT)) == dict(sb.summary(HOT.with_(hot_coil=False)))


def test_the_coil_of_a_design_is_heated_by_the_power_of_one_driver():
    assert ASKED.coil_rise_k == pytest.approx(sb.RISE_RATED, rel=1e-12)
    assert ASKED.re_hot == pytest.approx(DRV.re * RATIO, rel=1e-12)
    # two drivers share the wattage of the box, so each coil runs half as hot
    two = ASKED.with_(count=2)
    assert two.coil_rise_k == pytest.approx(0.5 * sb.RISE_RATED, rel=1e-12)
    assert two.re_hot == pytest.approx(sb.hot_re(DRV.re, 0.5 * sb.RISE_RATED), rel=1e-12)
    # and a box that is not driven to the rating of its driver runs cooler
    assert ASKED.with_(power=100.0).coil_rise_k == pytest.approx(45.0, rel=1e-12)


def test_the_hot_coil_is_the_load_the_amplifier_sees_and_the_damping_it_loses():
    cold, hot = sb.group(HOT), sb.group(ASKED)
    assert hot["re"] == DRV.re                          # the datasheet number stays itself
    assert hot["re_hot"] == pytest.approx(ASKED.re_hot, rel=1e-12)
    assert hot["re_amp"] == pytest.approx(DRV.re, rel=1e-12)
    assert hot["re_amp_hot"] == pytest.approx(ASKED.re_hot, rel=1e-12)
    # the motor itself does not heat: Bl is of the magnet, only Qes follows the resistance
    assert hot["bl"] == pytest.approx(cold["bl"], rel=1e-12)
    assert hot["qes"] == pytest.approx(cold["qes"] * RATIO, rel=1e-9)
    assert hot["qts"] > cold["qts"]
    assert hot["rae"] == pytest.approx(cold["rae"] / RATIO, rel=1e-9)
    # two coils in series: the amplifier measures both of them, and each runs half as hot
    ser = sb.group(ASKED.with_(count=2, wiring="series"))
    assert ser["re_amp"] == pytest.approx(2.0 * DRV.re, rel=1e-12)
    assert ser["re_amp_hot"] == pytest.approx(2.0 * sb.hot_re(DRV.re, 0.5 * sb.RISE_RATED),
                                              rel=1e-12)


def test_the_loss_in_the_band_where_the_cone_mass_rules_is_the_resistance_ratio():
    got = sb.power_compression(HOT)
    assert got["rise_k"] == pytest.approx(sb.RISE_RATED, rel=1e-12)
    assert got["temp_c"] == pytest.approx(sa.DEFAULT.temp_c + sb.RISE_RATED, rel=1e-12)
    assert got["over"] is False
    assert got["re"] == DRV.re and got["re_hot"] == pytest.approx(DRV.re * RATIO, rel=1e-12)
    assert got["db"] == pytest.approx(20.0 * math.log10(RATIO), abs=0.5)
    # the number does not depend on the option: it says what the coil of this box would do
    assert sb.power_compression(HOT.with_(hot_coil=False))["db"] == pytest.approx(got["db"],
                                                                                 abs=1e-9)
    assert sb.power_compression(HOT.with_(power=0.0))["db"] == pytest.approx(got["db"],
                                                                            abs=1e-9)


def test_the_hot_curve_is_the_cold_one_where_the_cone_rules_and_less_where_it_does_not():
    hot, cold = sb.response(DRV, ASKED, F), sb.response(DRV, HOT, F)
    assert np.allclose(hot["cold_spl"], cold["spl"])
    assert np.allclose(hot["cold_max_spl"], cold["max_spl"])
    assert np.allclose(hot["cold_excursion_mm"], cold["excursion_mm"])
    for fr in (150.0, 300.0):
        i = at(hot, fr)
        assert hot["spl"][i] < cold["spl"][i]
        # a hair under the ratio: near the resonance the cone is damped by its own coil, and
        # the back voltage of the moving cone takes some of the loss back
        assert cold["spl"][i] - hot["spl"][i] == pytest.approx(20.0 * math.log10(RATIO),
                                                              abs=1.0)
        assert hot["excursion_mm"][i] < cold["excursion_mm"][i]
    # at the resonance itself the hot coil costs almost nothing, and a hot coil is a worse
    # motor: the box that was nicely damped rings a little more
    assert cold["spl"][at(hot, 40.0)] - hot["spl"][at(hot, 40.0)] < 1.0
    assert sb.group(ASKED)["qts"] > sb.group(HOT)["qts"]


def test_the_load_at_the_terminals_and_the_power_of_the_amplifier_follow_the_coil():
    hot, cold = sb.response(DRV, ASKED, F), sb.response(DRV, HOT, F)
    assert abs(hot["impedance"][at(hot, 100.0)]) > abs(cold["impedance"][at(cold, 100.0)])
    assert sb.min_impedance(ASKED) == pytest.approx(sb.min_impedance(HOT) * RATIO, rel=0.02)
    # the same amplifier setting drives less current, and what it does drive is mostly heat
    assert hot["current_a"][at(hot, 150.0)] < cold["current_a"][at(cold, 150.0)]
    assert hot["va"][at(hot, 150.0)] < cold["va"][at(cold, 150.0)]
    # the maximum of the curve is lower where the power rules and the same where the cone rules
    assert hot["max_spl"][at(hot, 300.0)] < cold["max_spl"][at(cold, 300.0)]
    assert hot["max_spl"][at(hot, 40.0)] == pytest.approx(cold["max_spl"][at(cold, 40.0)],
                                                          abs=1e-9)


def test_the_sensitivity_of_the_box_stays_that_of_a_cold_coil():
    assert sb.model_sensitivity(ASKED) == pytest.approx(sb.model_sensitivity(HOT), abs=1e-9)
    rows, plain = dict(sb.summary(ASKED)), dict(sb.summary(HOT))
    assert rows[sb.tr("Sensitivity")] == plain[sb.tr("Sensitivity")]


def test_the_row_of_the_summary_comes_with_the_option_only():
    off, on = dict(sb.summary(HOT)), dict(sb.summary(ASKED))
    assert len(on) == len(off) + 1
    assert sb.tr("Power compression") not in off
    said = on[sb.tr("Power compression")]
    assert "dB" in said and str(round(sa.DEFAULT.temp_c + sb.RISE_RATED)) in said


def test_a_coil_driven_past_its_winding_warns_once_the_option_is_on():
    small = replace(DRV, pe=100.0)                  # a coil that may have 100 W, driven with 400
    asked = sb.Design(small, box="sealed", alignment="manual", vb=60.0, power=400.0)
    assert sb.power_compression(asked)["over"] is True
    assert sb.power_compression(asked)["temp_c"] > sb.COIL_MAX
    off, on = sb.warnings(asked), sb.warnings(asked.with_(hot_coil=True))
    assert len(on) == len(off) + 1 and set(off) <= set(on)
    assert len(set(on) - set(off)) == 1
    # a driver that is not driven past its rating says nothing about its coil
    assert len(sb.warnings(ASKED)) == len(sb.warnings(HOT))


def test_a_driver_without_a_rating_has_nothing_to_heat():
    blank = replace(DRV, pe=0.0)
    asked = sb.Design(blank, box="sealed", alignment="manual", vb=60.0, hot_coil=True)
    assert (asked.coil_rise_k, asked.re_hot) == (0.0, DRV.re)
    got = sb.power_compression(asked)
    assert got["db"] == 0.0 and got["rise_k"] == 0.0 and got["over"] is False
    assert got["temp_c"] == pytest.approx(sa.DEFAULT.temp_c, rel=1e-12)
    assert sb.warnings(asked) == sb.warnings(asked.with_(hot_coil=False))
    assert dict(sb.summary(asked)) == dict(sb.summary(asked.with_(hot_coil=False)))
    # and a coil without resistance is no model of a driver either, hot or cold
    for cold in (False, True):
        with pytest.raises(ValueError):
            sb.group(sb.Design(replace(DRV, re=0.0), box="sealed", alignment="manual",
                               vb=60.0, hot_coil=cold))


def test_a_hot_box_is_still_the_same_cabinet():
    for design in (ASKED, ASKED.with_(alignment="flat"),
                   ASKED.with_(box="vented", alignment="compact")):
        cab = sb.cabinet(design)
        assert cab["design"].hot_coil is True
        assert sb.clamp(design).hot_coil is True
        assert sb.built_design(design).hot_coil is True
        assert dict(sb.summary(design))[sb.tr("Net volume")]
    # the clamp keeps what was filled in, and turns nonsense into the default
    assert sb.clamp(HOT.with_(hot_coil="ja")).hot_coil is True
    assert sb.clamp(ASKED.with_(hot_coil=0)).hot_coil is False


def test_the_other_models_stay_on_their_cold_coil():
    for design in (HORN, TOP, BAND):
        got = sb.group(design)
        assert got["re"] == got["re_hot"] == design.driver.re
        assert got["re_amp_hot"] == pytest.approx(got["re_amp"], rel=1e-12)
        assert not hasattr(design, "hot_coil")


# ---------------------------------------------------------------------- the dialog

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
    dlg = sd.SpeakerCabinetDialog(None)
    try:
        yield dlg
    finally:
        dlg._leave = lambda: None
        dlg.reject()
        dlg.deleteLater()


def graph_tab(dlg, key: str) -> int:
    """The number of the tab of one of the graphs, so a test does not depend on their order."""
    return next(i for i, (k, _label, _unit) in enumerate(sd.GRAPHS) if k == key)


def box_options(**changes):
    """A small sealed cabinet of a driver with a rated power, driven to that power."""
    o = sd.defaults()
    o.update({"driver": "8PS21", "kind": "bass", "box": "sealed", "alignment": "manual",
              "vb": 20.0, "fb": 0.0, "thickness": 12.0, "joints": "butt", "terminal": 0.0,
              "extra": 0.0, "power": 200.0, "filters": False, "hipass": 0.0, "lowpass": 0.0,
              "labels": False, "mode": "sheet"})
    o.update(changes)
    return o


def pixels(widget):
    """A widget as (height, width, 4): the RGBA bytes it is painted with, 0..255."""
    img = widget.grab().toImage().convertToFormat(QImage.Format_RGBA8888)
    line = img.bytesPerLine()
    rows = np.frombuffer(img.constBits(), dtype=np.uint8, count=line * img.height()).copy()
    return rows.reshape(img.height(), line)[:, :img.width() * 4].reshape(
        img.height(), img.width(), 4)


def ink(px, colour: str, tol: int = 30) -> int:
    """How many pixels are of one colour, within a little: a line is painted with antialiasing,
    so only its core is exactly the colour of the pen. The tolerance is kept small on purpose, so
    that the gray of the words under the graph does not count as one of the curves."""
    rgb = np.array([int(colour[i:i + 2], 16) for i in (1, 3, 5)])
    return int(np.count_nonzero(np.abs(px[..., :3].astype(int) - rgb).sum(axis=-1) < tol))


def test_the_dialog_asks_for_the_heating_of_its_coil_and_starts_without_it(
        no_speaker_settings):
    with speaker_dialog() as dlg:
        assert dlg.hot_coil.isChecked() is False
        assert dlg.options()["hot_coil"] is False
        assert sd.design_from_options(box_options()).hot_coil is False
        assert sd.design_from_options(box_options(hot_coil=True)).hot_coil is True
        # the check box stands on the page of the room and the cable, where the power of the
        # coil is as much a question of where the cabinet stands as the air it stands in
        assert dlg.hot_coil.toolTip()
        # what was chosen comes back in the fields of the next dialog
        dlg.hot_coil.setChecked(True)
        dlg.remember()
    with speaker_dialog() as again:
        assert again.hot_coil.isChecked() is True


def test_a_horn_and_a_top_are_never_asked_about_their_coil(no_speaker_settings):
    for box in (sd.TOP_BOX, "front_horn"):
        design = sd.design_from_options(dict(box_options(), box=box, hot_coil=True))
        assert not hasattr(design, "hot_coil"), f"a {box} has no hot coil to compute with"


def test_the_graph_of_the_maximum_shows_both_coils_once_the_option_is_on(no_speaker_settings):
    with speaker_dialog() as dlg:
        dlg._apply_options(box_options())
        dlg._recompute()
        dlg.graph_tabs.setCurrentIndex(graph_tab(dlg, "max_spl"))
        assert dlg.graph.key == "max_spl"
        assert dlg.graph.series == (), "a cold coil is one curve and needs no legend"
        cold = np.asarray(dlg.curves()["max_spl"], dtype=float)
        assert "cold_max_spl" not in dlg.curves()
        assert "cold voice coil" not in dlg.graph_note.text()
        dlg.graph.resize(520, 300)
        assert ink(pixels(dlg.graph), "#8d6e63") == 0, "nothing cold is drawn here yet"
        dlg.hot_coil.setChecked(True)
        dlg._recompute()
        dlg.graph_tabs.setCurrentIndex(graph_tab(dlg, "max_spl"))
        assert [key for key, *_rest in dlg.graph.series] == ["max_spl", "cold_max_spl"]
        assert [label for _key, label, *_rest in dlg.graph.series] == [
            sd.tr("Hot coil"), sd.tr("Cold coil")]
        hot = np.asarray(dlg.curves()["max_spl"], dtype=float)
        assert np.all(hot <= cold + 1e-9), "a hot coil never makes the box louder"
        grid = np.asarray(dlg.curves()["freqs"], dtype=float)
        i = int(np.argmin(np.abs(grid - 800.0)))
        assert cold[i] - hot[i] > 3.0, "where the power rules the coil costs some of its level"
        i = int(np.argmin(np.abs(grid - 60.0)))
        assert hot[i] == pytest.approx(cold[i], abs=1e-9), "where the cone rules it costs nothing"
        assert sd.tr("cold voice coil") in dlg.graph_note.text()
        dlg.graph.resize(520, 300)
        assert ink(pixels(dlg.graph), "#8d6e63") > 40, "the cold curve has to be really there"
        assert ink(pixels(dlg.graph), "#1565c0") > 40, "and so does the hot one"
