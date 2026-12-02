"""The page of the passive radiator in the "Speaker Cabinet…" dialog.

The model of the radiator is tested in tests/test_speaker_passive.py; what lives here is the
part that can only go wrong in the dialog. The page comes with a passive cabinet and the port
page goes with the port; the area is asked in square centimetres, as a datasheet gives it, and
handed to the model in square metres; the grams are those of one radiator, also when the box
has more than one; a box without the numbers of a radiator stays sealed but does not become
another cabinet; and every number comes back through ``options()`` and through the stored
settings. On the graph of the excursion the diaphragm comes beside the cone, each with its own
Xmax, and a box that has no radiator draws no second line. A two-way top is not offered a
radiator, because its woofer box has no page to hold the numbers of one.

Run with:  python -m pytest tests/test_speaker_passive_dialog.py
"""
import contextlib
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtGui import QImage  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from volura import speaker_box, speaker_dialogs  # noqa: E402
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


def passive_options(**changes) -> dict:
    """A 15" sub in a passive box of 60 litres, tuned by 40 g on the radiator.

    The numbers of the radiator are those of a 15" passive unit: the same area as the cone, a
    soft suspension of 120 litre and 60 g of moving mass.
    """
    o = speaker_dialogs.defaults()
    o.update({"driver": "18DS115", "box": "passive", "alignment": "manual", "vb": 60.0,
              "fb": 0.0, "mode": "sheet", "filters": False, "labels": False,
              "pr_sd_cm2": 800.0, "pr_mms": 60.0, "pr_vas": 120.0, "pr_qms": 6.0,
              "pr_xmax": 8.0, "pr_count": 1, "pr_added": 40.0})
    o.update(changes)
    return o


def graph_tab(dlg, key: str) -> int:
    """The index of one of the graphs of the answers."""
    return next(i for i, (k, _label, _unit) in enumerate(speaker_dialogs.GRAPHS) if k == key)


def test_the_passive_cabinet_gets_a_radiator_page_and_no_port_page(no_speaker_settings):
    with speaker_dialog() as dlg:
        assert dlg.box.findData("passive") >= 0
        dlg._set_data(dlg.box, "passive")
        dlg._recompute()
        assert dlg.tabs.isTabVisible(dlg._passive_tab)
        assert not dlg.tabs.isTabVisible(dlg._port_tab)
        dlg._set_data(dlg.box, "vented")
        dlg._recompute()
        assert not dlg.tabs.isTabVisible(dlg._passive_tab)
        assert dlg.tabs.isTabVisible(dlg._port_tab)


def test_only_what_the_cabinet_can_use_is_open_for_the_hand(no_speaker_settings):
    """The tuning of a radiator follows from the grams, so the hand does not fill it in; the
    grams themselves are the work of the alignment, so they are open only with a manual one."""
    with speaker_dialog() as dlg:
        dlg._apply_options(passive_options(alignment="manual"))
        dlg._recompute()
        assert dlg.pr_sd_cm2.isEnabled() and dlg.pr_mms.isEnabled() and dlg.pr_vas.isEnabled()
        assert dlg.pr_qms.isEnabled() and dlg.pr_xmax.isEnabled()
        assert dlg.pr_count.isEnabled() and dlg.pr_added.isEnabled()
        assert not dlg.fb.isEnabled()
        dlg._set_data(dlg.alignment, "flat")
        dlg._recompute()
        assert not dlg.pr_added.isEnabled(), "the alignment weighs the radiator out itself"
        dlg._set_data(dlg.box, "sealed")
        dlg._recompute()
        assert not dlg.pr_mms.isEnabled() and not dlg.pr_added.isEnabled()


def test_the_area_is_asked_in_square_centimetres():
    d = speaker_dialogs.design_from_options(passive_options(pr_sd_cm2=800.0))
    assert d.box == "passive"
    assert d.pr_sd == pytest.approx(0.08)
    assert d.pr_sd_used == pytest.approx(0.08)


def test_zero_area_takes_the_cone_of_the_driver():
    """A radiator that came with the driver has its cone area; the page asks for nothing."""
    d = speaker_dialogs.design_from_options(passive_options(pr_sd_cm2=0.0))
    assert d.pr_sd == 0.0
    assert d.pr_sd_used == pytest.approx(d.driver.sd * 1e-4)


def test_the_grams_of_the_page_are_those_of_one_radiator():
    """Two radiators carry the grams of the page each, which is what the mass of the branch and
    the travel of a single diaphragm have to agree with."""
    one = speaker_dialogs.design_from_options(passive_options(pr_count=1, pr_added=40.0))
    two = speaker_dialogs.design_from_options(passive_options(pr_count=2, pr_added=40.0))
    assert one.pr_count == 1 and two.pr_count == 2
    assert one.pr_mms + one.pr_added == two.pr_mms + two.pr_added == 100.0
    one_branch = speaker_box.radiator(one)
    two_branch = speaker_box.radiator(two)
    assert two_branch["mms"] == pytest.approx(2 * one_branch["mms"])
    assert two_branch["map"] == pytest.approx(one_branch["map"] / 2)


def test_the_radiator_numbers_come_back_out_of_the_fields(no_speaker_settings):
    """The page is only useful when the numbers survive a round through the widgets and the
    settings of the cabinet: nothing of the radiator may be dropped on the way."""
    with speaker_dialog() as dlg:
        o = passive_options(pr_sd_cm2=1234.0, pr_mms=45.5, pr_vas=90.0, pr_qms=4.5,
                            pr_xmax=6.5, pr_count=2, pr_added=12.5)
        dlg._apply_options(o)
        dlg._recompute()
        back = dlg.options()
        for key in ("box", "pr_sd_cm2", "pr_mms", "pr_vas", "pr_qms", "pr_xmax", "pr_count",
                    "pr_added"):
            assert back[key] == pytest.approx(o[key]), key
        again = speaker_dialogs.defaults()
        again.update(back)
        d = speaker_dialogs.design_from_options(again)
        assert d.pr_sd == pytest.approx(0.1234)
        assert d.pr_mms == 45.5 and d.pr_vas == 90.0 and d.pr_qms == 4.5
        assert d.pr_xmax == 6.5 and d.pr_count == 2 and d.pr_added == 12.5


def test_a_box_without_the_numbers_of_a_radiator_stays_passive_but_is_sealed(
        no_speaker_settings):
    """Asking for a radiator without giving its mass is not a reason to refuse the cabinet: the
    box is built sealed, the page says so, and the type in the fields stays a passive one."""
    with speaker_dialog() as dlg:
        dlg._apply_options(passive_options(pr_mms=0.0, pr_vas=0.0))
        dlg._recompute()
        assert dlg._error in (None, "")
        design = speaker_dialogs.design_from_options(dlg.options())
        built = speaker_box.built_design(design)
        assert built.box == "passive" and not built.has_radiator
        assert dlg.pr_note.text()
        assert speaker_box.design_panels(built)


def test_the_note_says_what_the_mass_does_to_the_box(no_speaker_settings):
    """The one number the page cannot be without: the tuning the radiator gives this box."""
    with speaker_dialog() as dlg:
        o = passive_options()
        d = speaker_dialogs.design_from_options(o)
        o["pr_added"] = round(speaker_box.pr_added_for(d, 30.0), 1)
        dlg._apply_options(o)
        dlg._recompute()
        built = speaker_box.built_design(speaker_dialogs.design_from_options(dlg.options()))
        assert built.has_radiator and built.pr_fb > 0.0
        assert str(round(built.pr_fb, 1)) in dlg.pr_note.text()
        with speaker_dialog() as other:
            other._apply_options(passive_options(pr_sd_cm2=0.0))
            other._recompute()
            plain = speaker_box.built_design(
                speaker_dialogs.design_from_options(other.options()))
            assert str(round(plain.pr_fb, 1)) in other.pr_note.text()
            assert plain.pr_fb != pytest.approx(built.pr_fb)


def _pixels(widget):
    """A widget as (height, width, 4): the RGBA bytes it is painted with, 0..255."""
    img = widget.grab().toImage().convertToFormat(QImage.Format_RGBA8888)
    line = img.bytesPerLine()
    # .copy(): the bytes of a QImage are gone when the QImage is, and this array outlives it
    rows = np.frombuffer(img.constBits(), dtype=np.uint8, count=line * img.height()).copy()
    return rows.reshape(img.height(), line)[:, :img.width() * 4].reshape(
        img.height(), img.width(), 4)


def _ink(px, colour: str) -> int:
    """How many pixels are of one colour, within a little: a line is painted with antialiasing,
    so only its core is exactly the colour of the pen."""
    rgb = np.array([int(colour[i:i + 2], 16) for i in (1, 3, 5)])
    return int(np.count_nonzero(np.abs(px[..., :3].astype(int) - rgb).sum(axis=-1) < 60))


def tuned_options(**changes) -> dict:
    """The passive design of `passive_options`, with the grams that tune it to 30 Hz."""
    o = passive_options(**changes)
    o["pr_added"] = round(speaker_box.pr_added_for(
        speaker_dialogs.design_from_options(o), 30.0), 1)
    return o


def test_the_excursion_graph_shows_the_diaphragm_with_its_xmax(no_speaker_settings):
    """The radiator is what holds the maximum SPL of this box down, so the diaphragm has to be
    seen coming to the end of its travel, beside the cone of the driver that stands still."""
    with speaker_dialog() as dlg:
        dlg._apply_options(tuned_options())
        dlg._recompute()
        assert not dlg._error
        dlg.graph_tabs.setCurrentIndex(graph_tab(dlg, "excursion_mm"))
        assert [key for key, *_rest in dlg.graph.series] == ["excursion_mm", "radiator_mm"]
        grid = np.asarray(dlg.curves()["freqs"], dtype=float)
        cone = dlg.graph._values("excursion_mm")
        travel = dlg.graph._values("radiator_mm")
        assert travel.shape == cone.shape == grid.shape
        assert np.all(np.isfinite(travel)) and float(np.max(travel)) > 0.0
        assert dlg.graph.limit == pytest.approx(dlg._chosen_driver().xmax)
        assert dlg.graph.limit > 0.0
        assert [round(v, 3) for v, *_rest in dlg.graph.limits] == [8.0]
        assert dlg.graph_note.text() == speaker_dialogs.tr(
            "The dashed lines are the maximum excursion Xmax of the driver and of the radiator; "
            "the brown diaphragm travels where the cone of the driver stands still.")
        dlg.graph.resize(520, 300)
        px = _pixels(dlg.graph)
        assert _ink(px, "#1565c0") > 40 and _ink(px, "#8d6e63") > 40, \
            "the cone and the diaphragm are both painted"


def test_a_radiator_without_xmax_has_no_line_of_its_own(no_speaker_settings):
    """A radiator without Xmax still travels; there is only nothing to hold that travel down,
    and the words under the graph have to ask for the number instead of drawing a line."""
    with speaker_dialog() as dlg:
        dlg._apply_options(tuned_options(pr_xmax=0.0))
        dlg._recompute()
        dlg.graph_tabs.setCurrentIndex(graph_tab(dlg, "excursion_mm"))
        assert [key for key, *_rest in dlg.graph.series] == ["excursion_mm", "radiator_mm"]
        assert float(np.max(dlg.graph._values("radiator_mm"))) > 0.0
        assert dlg.graph.limits == ()
        assert dlg.graph_note.text() == speaker_dialogs.tr(
            "The brown curve is the travel of the radiator; fill in its Xmax to see where the "
            "diaphragm bottoms.")


def test_the_excursion_of_a_box_without_a_radiator_stays_one_line(no_speaker_settings):
    """The model gives every box the curve of the diaphragm, empty for all of them but a
    passive one; a cabinet that has no radiator draws no second line and asks for no Xmax."""
    with speaker_dialog() as dlg:
        dlg._apply_options(passive_options(pr_mms=0.0, pr_vas=0.0))
        dlg._recompute()
        dlg.graph_tabs.setCurrentIndex(graph_tab(dlg, "excursion_mm"))
        assert not dlg.graph.series, "a passive box without a radiator is a sealed one here"
        assert not np.any(np.abs(dlg.graph._values("radiator_mm")) > 0.0)
        assert dlg.graph.limits == ()
        assert dlg.graph_note.text() == speaker_dialogs.tr(
            "The dashed line is the maximum excursion Xmax of the driver.")
        for box in ("vented", "sealed"):
            dlg._set_data(dlg.box, box)
            dlg._recompute()
            assert not dlg.graph.series and dlg.graph.limits == (), box


def test_the_radiator_is_a_choice_of_the_cabinet_but_not_of_a_top():
    """The woofer box of a two-way top is sealed or vented: a top has no page that could hold
    the numbers of a radiator, so the choice is not offered there."""
    with speaker_dialog() as dlg:
        assert dlg.box.findData("passive") >= 0
        assert {str(dlg.top_box.itemData(i)) for i in range(dlg.top_box.count())} \
            == {"sealed", "vented"}


def test_a_passive_cabinet_is_built_and_listed(no_speaker_settings):
    """The way out of the dialog: the numbers of the page have to be enough to saw something."""
    with speaker_dialog() as dlg:
        o = passive_options()
        o["pr_added"] = round(speaker_box.pr_added_for(
            speaker_dialogs.design_from_options(o), 30.0), 1)
        dlg._apply_options(o)
        dlg._recompute()
        assert not dlg._error
        built = speaker_box.built_design(speaker_dialogs.design_from_options(dlg.options()))
        box = speaker_box.design_panels(built)
        assert box
        labels = [str(label) for label, _text in speaker_box.summary(built)]
        assert tr("Passive radiator") in labels
        assert tr("Tuning") in labels
