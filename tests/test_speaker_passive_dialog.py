"""The page of the passive radiator in the "Speaker Cabinet…" dialog.

The model of the radiator is tested in tests/test_speaker_passive.py and the geometry it adds to
the cabinet in tests/test_speaker_passive_cab.py; what lives here is the
part that can only go wrong in the dialog. The page comes with a passive cabinet and the port
page goes with the port; the area is asked in square centimetres, as a datasheet gives it, and
handed to the model in square metres; the grams are those of one radiator, also when the box
has more than one; a box without the numbers of a radiator stays sealed but does not become
another cabinet; and every number comes back through ``options()`` and through the stored
settings. Beside the numbers the page asks which radiator goes in: one of the library, one the
user added himself, the hole of the driver itself, or none at all, and that choice brings its
own seat, frame, depth and screws, lands in the panel that was picked and survives a round
through the settings. On the graph of the excursion the diaphragm comes beside the cone, each
with its own Xmax, and a box that has no radiator draws no second line. A two-way top is not
offered a radiator, because its woofer box has no page to hold the numbers of one.

Run with:  python -m pytest tests/test_speaker_passive_dialog.py
"""
import contextlib
import json
import os
import sys
from dataclasses import replace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtGui import QImage  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QMessageBox  # noqa: E402

from volura import speaker_box, speaker_dialogs  # noqa: E402
from volura.i18n import tr  # noqa: E402
from volura.settings import qsettings  # noqa: E402
from volura.speaker_drivers import (SETTING_RADIATORS, PassiveRadiator,  # noqa: E402
                                    find_radiator, radiator_fs)

_app = QApplication.instance() or QApplication(sys.argv[:1])

#: a radiator of the user: an 8" unit with a sheet of his own
OWN_PR = PassiveRadiator(name="Mine", brand="Self", size_inch=8.0, mms=70.0, vas=40.0, qms=4.0,
                         sd=210.0, xmax=12.0, cutout=180.0, frame=205.0, depth=40.0, bolts=4,
                         bolt_circle=190.0, bolt_d=6.0, source="my own sheet")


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


# ------------------------------------------------------------------ the radiator of the library

def patch_radiator_edit(monkeypatch, radiator):
    """The edit dialog accepts what `radiator` says, without opening a modal window."""
    monkeypatch.setattr(speaker_dialogs.RadiatorEditDialog, "exec",
                        lambda self: QDialog.Accepted)
    monkeypatch.setattr(speaker_dialogs.RadiatorEditDialog, "radiator", lambda self: radiator)


def test_the_page_asks_which_radiator_goes_in(no_speaker_settings):
    """Nothing, the hole of the driver itself, the ones Volura knows and the ones of the user:
    the first two choose no unit, so they carry no brand and no size of their own."""
    with speaker_dialog() as dlg:
        data = [dlg.pr_radiator.itemData(i) for i in range(dlg.pr_radiator.count())
                if dlg.pr_radiator.itemData(i) is not None]
        assert data[0] == "" and data[1] == speaker_dialogs.PR_FROM_DRIVER
        assert set(data[2:]) >= {r.name for r in speaker_dialogs.known_radiators()}
        assert dlg.pr_radiator.currentData() == ""
        assert dlg.pr_data.text() == tr("no radiator")
        assert not dlg.b_pr_edit.isEnabled() and not dlg.b_pr_remove.isEnabled()


def test_a_radiator_of_the_library_bring_its_own_hole_with_it():
    """The seat, the frame, the depth and the screws of the sheet, while the grams and the
    litres stay what stands in the fields: the library presets, it does not overrule."""
    d = speaker_dialogs.design_from_options(passive_options(pr_radiator="DS215-PR"))
    known = find_radiator("DS215-PR")
    assert d.pr_model == "DS215-PR" and d.has_radiator_shape
    assert d.pr_cutout == pytest.approx(known.cutout)
    assert d.pr_frame == pytest.approx(known.frame)
    assert d.pr_depth == pytest.approx(known.depth)
    assert d.pr_bolts == known.bolts
    assert d.pr_bolt_circle == pytest.approx(known.bolt_circle)
    assert d.pr_sd == pytest.approx(0.08), "the area of the page is not that of the library"
    assert d.pr_mms == pytest.approx(60.0)


def test_no_radiator_chosen_tunes_the_box_but_cuts_nothing():
    """The physics of a cone nobody has bought is fine; only the saw cannot do anything with it,
    and the advice has to say so instead of cutting a hole out of thin air."""
    d = speaker_dialogs.design_from_options(passive_options())
    assert d.has_radiator and not d.has_radiator_shape
    assert speaker_box.radiator_shape(d) == {}
    assert speaker_box.radiator_displacement(d) == 0.0
    built = speaker_box.built_design(d)
    assert any(tr("The box is tuned for a passive radiator, but no radiator is chosen, so "
                  "nothing is cut for it: pick one to get its hole and the room behind it.")
               in str(w) for w in speaker_box.warnings(built))


def test_the_hole_of_the_driver_itself_stays_as_big_as_the_driver():
    """A radiator that came with the driver has no sheet of its own; the marker asks for that
    case, and the depth of a cone is not that of a magnet."""
    d = speaker_dialogs.design_from_options(
        passive_options(pr_radiator=speaker_dialogs.PR_FROM_DRIVER))
    assert d.pr_model == "" and d.has_radiator_shape
    shape = speaker_box.radiator_shape(d)
    assert shape["cutout"] == pytest.approx(d.driver.cutout)
    assert shape["depth"] == pytest.approx(speaker_box.PR_DEPTH)
    assert shape["model"] == ""


def test_a_radiator_choice_leaves_a_box_without_one_alone():
    """The fields of the page stay in the stored cabinet when the box becomes a vented one: a
    vented box has no cone to cut, so none of it may be seen by the saw."""
    o = passive_options(box="vented", pr_radiator="DS215-PR")
    d = speaker_dialogs.design_from_options(o)
    assert d.box == "vented" and not d.has_radiator and not d.has_radiator_shape
    assert speaker_box.radiator_shape(d) == {}


def test_a_radiator_that_is_gone_is_no_radiator():
    """A stored cabinet that names a radiator which was removed in the meantime is a cabinet
    without one, not a crash and not a hole of another unit."""
    assert speaker_dialogs.radiator_named("gone") is None
    assert speaker_dialogs.radiator_named("") is None
    assert speaker_dialogs.radiator_named(None) is None
    assert speaker_dialogs.radiator_named(speaker_dialogs.PR_FROM_DRIVER) is None
    d = speaker_dialogs.design_from_options(passive_options(pr_radiator="gone"))
    assert not d.has_radiator_shape and d.pr_model == ""


def test_broken_radiator_data_gives_no_radiator_rather_than_an_exception(no_speaker_settings):
    q = qsettings()
    q.setValue(SETTING_RADIATORS, "not json")
    assert speaker_dialogs.user_radiators() == []
    q.setValue(SETTING_RADIATORS, json.dumps([{"name": "", "mms": 40}, 5, {"mms": "!"}]))
    assert speaker_dialogs.user_radiators() == []
    q.setValue(SETTING_RADIATORS, json.dumps([{"name": "Half", "mms": "!"}]))
    assert [r.mms for r in speaker_dialogs.user_radiators()] == [0.0]


def test_the_radiator_of_the_page_fills_the_numbers_and_leaves_them_free(no_speaker_settings):
    """A click on the list puts the sheet in the fields, because that is why a library is there;
    a number the hand corrects afterwards stays the number of the hand."""
    with speaker_dialog() as dlg:
        dlg._apply_options(passive_options())
        dlg._recompute()
        dlg.pr_radiator.setCurrentIndex(dlg.pr_radiator.findData("DS215-PR"))
        assert dlg.pr_sd_cm2.value() == pytest.approx(211.2)
        assert dlg.pr_mms.value() == pytest.approx(68.8)
        assert dlg.pr_vas.value() == pytest.approx(43.1)
        assert dlg.pr_qms.value() == pytest.approx(7.34)
        assert dlg.pr_xmax.value() == pytest.approx(10.0)
        assert "daytonaudio.com" in dlg.pr_data.text()  # the sheet says where it comes from
        assert tr("radiator seat Ø 180 mm") in dlg.pr_data.text()
        dlg.pr_mms.setValue(99.0)
        d = speaker_dialogs.design_from_options(dlg.options())
        assert d.pr_mms == pytest.approx(99.0)
        assert d.pr_cutout == pytest.approx(180.0)


def test_the_choice_of_a_radiator_comes_back_through_the_fields_and_the_settings(
        no_speaker_settings):
    """Both what is sawn and what is remembered have to carry the unit and its panel; a stored
    design keeps the numbers it was remembered with, and a choice that is not in the list any
    more falls back on nothing, never on another unit."""
    o = passive_options(pr_radiator="DS270-PR", pr_side="side")
    with speaker_dialog() as first:
        first._apply_options(o)
        first._recompute()
        assert first.pr_sd_cm2.value() == pytest.approx(o["pr_sd_cm2"]), \
            "a stored cabinet is not retuned by the sheet of its radiator"
        back = first.options()
        assert back["pr_radiator"] == "DS270-PR" and back["pr_side"] == "side"
        first.remember()
    with speaker_dialog() as second:
        assert second.pr_radiator.currentData() == "DS270-PR"
        assert second.pr_side.currentData() == "side"
        d = speaker_dialogs.design_from_options(second.options())
        assert d.pr_bolt_circle == 0.0 and d.pr_side == "side"
        assert d.pr_sd == pytest.approx(o["pr_sd_cm2"] * 1e-4)
    qsettings().setValue("speaker_pr_radiator", "gone")
    with speaker_dialog() as third:
        assert third.pr_radiator.currentData() == ""
        assert not speaker_dialogs.design_from_options(third.options()).has_radiator_shape


def test_the_radiator_is_cut_in_the_panel_that_was_chosen(no_speaker_settings):
    """The panel is a choice of the user and not of the model: the seat has to turn up in the
    note of that panel, and nowhere else."""
    for side, key in (("front", "front"), ("back", "back"), ("side", "left")):
        o = passive_options(pr_radiator="DS215-PR", pr_side=side)
        d = speaker_box.built_design(speaker_dialogs.design_from_options(o))
        holes = speaker_box.panel_holes(d, speaker_box.cabinet(d))
        seats = [str(k) for k, item in holes.items() if "radiator seat" in str(item["note"])]
        assert seats, side
        if side == "front":
            assert seats == ["front"], side
        else:
            assert key in seats and "front" not in seats, side


# ------------------------------------------------------------------ own radiators

def test_a_user_radiator_can_be_added_edited_and_removed(no_speaker_settings, monkeypatch):
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, "passive")
        dlg._recompute()
        assert not dlg.b_pr_edit.isEnabled() and not dlg.b_pr_remove.isEnabled()

        patch_radiator_edit(monkeypatch, OWN_PR)
        dlg._add_radiator()
        assert [r.name for r in speaker_dialogs.user_radiators()] == [OWN_PR.name]
        assert dlg.pr_radiator.findData(OWN_PR.name) >= 0
        assert dlg.b_pr_edit.isEnabled() and dlg.b_pr_remove.isEnabled()
        assert dlg.pr_data.text().startswith(tr("radiator seat Ø 180 mm"))

        shown = []
        monkeypatch.setattr(speaker_dialogs.QMessageBox, "warning",
                            lambda *args: shown.append(args[-1]))
        dlg._add_radiator()
        assert shown and OWN_PR.name in shown[-1]
        assert len(speaker_dialogs.user_radiators()) == 1

        patch_radiator_edit(monkeypatch, replace(OWN_PR, brand="Edited"))
        dlg._edit_radiator()
        assert speaker_dialogs.radiator_named(OWN_PR.name).brand == "Edited"

        monkeypatch.setattr(speaker_dialogs.QMessageBox, "question",
                            lambda *args: QMessageBox.Yes)
        dlg._remove_radiator()
        assert speaker_dialogs.user_radiators() == []
        assert dlg.pr_radiator.currentData() == ""
        assert not speaker_dialogs.design_from_options(dlg.options()).has_radiator_shape


def test_a_radiator_of_the_user_does_not_take_the_name_of_one_that_is_already_there(
        no_speaker_settings, monkeypatch):
    """Two sheets of the same name would make a cabinet ambiguous about the hole it cuts, so the
    name of a radiator of the library is taken too."""
    taken = speaker_dialogs.known_radiators()[0].name
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, "passive")
        dlg._recompute()
        shown = []
        monkeypatch.setattr(speaker_dialogs.QMessageBox, "warning",
                            lambda *args: shown.append(args[-1]))
        patch_radiator_edit(monkeypatch, replace(OWN_PR, name=taken))
        dlg._add_radiator()
        assert shown and taken in shown[-1]
        assert speaker_dialogs.user_radiators() == []
        assert dlg.pr_radiator.currentData() == ""


def test_a_user_radiator_tunes_a_box_and_is_built_with(no_speaker_settings, monkeypatch):
    """An entry of the user is a radiator like any other: its data come into the fields, its
    hole comes out of the model and the physics of the sheet are the ones the box is tuned with.
    """
    with speaker_dialog() as dlg:
        dlg._apply_options(passive_options(pr_mms=0.0, pr_vas=0.0, pr_sd_cm2=0.0))
        dlg._recompute()
        speaker_dialogs.save_user_radiators([OWN_PR])
        dlg.fill_radiators(OWN_PR.name)
        assert dlg.pr_mms.value() == pytest.approx(OWN_PR.mms)
        assert dlg.pr_sd_cm2.value() == pytest.approx(OWN_PR.sd)
        assert radiator_fs(OWN_PR) > 0.0
        built = speaker_box.built_design(speaker_dialogs.design_from_options(dlg.options()))
        assert built.has_radiator and built.has_radiator_shape
        assert speaker_box.radiator_shape(built)["model"] == OWN_PR.name
        assert speaker_box.radiator_displacement(built) > 0.0
        holes = speaker_box.panel_holes(built, speaker_box.cabinet(built))
        assert "radiator seat" in str(holes["front"]["note"])


def test_the_editor_of_a_radiator_works_out_what_a_sheet_leaves_out():
    """A maker of radiators rarely prints a resonance, so the editor shows the one the mass and
    the suspension give, keeps OK waiting for a name and complains about a resonance that
    disagrees, without ever refusing the unit."""
    bare = PassiveRadiator(name="Bare", mms=55.0, vas=45.0, sd=220.0)
    dlg = speaker_dialogs.RadiatorEditDialog(None, bare)
    assert dlg._ok.isEnabled()
    assert not dlg.checks.text()
    assert "Hz from the rest of the data" in dlg.hint.text()
    assert dlg.radiator().name == "Bare" and dlg.radiator().bolts == bare.bolts

    nameless = speaker_dialogs.RadiatorEditDialog(None, PassiveRadiator(mms=55.0, vas=45.0,
                                                                        sd=220.0))
    assert not nameless._ok.isEnabled()
    assert not nameless.checks.text(), "the missing name is what OK waits for, not a warning"

    empty = speaker_dialogs.RadiatorEditDialog(None, PassiveRadiator(name="Empty"))
    assert not empty.hint.text(), "without mass and suspension there is nothing to guess from"
    assert tr("Without the area of the diaphragm Volura cannot say how far the radiator has "
              "to travel.") in empty.checks.text()
    assert tr("Without the suspension of the radiator there is nothing to tune.") \
        in empty.checks.text()

    far = PassiveRadiator(name="Odd", fs=100.0, mms=55.0, vas=45.0, sd=220.0)
    other = speaker_dialogs.RadiatorEditDialog(None, far)
    assert other._ok.isEnabled(), "a unit that disagrees is still usable"
    assert "10%" in other.checks.text()
    assert not other.hint.text(), "the resonance of the sheet stands, so nothing is guessed"

    for box in (dlg, nameless, empty, other):
        box.deleteLater()
