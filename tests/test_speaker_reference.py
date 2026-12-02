""""Keep as reference": the cabinets the user keeps beside the one in the fields.

A reference is kept as the options of the dialog, never as a curve: the model has to be worked
out again for every redraw, with the datasheet of the driver it was kept with. So this file is
about what can go wrong on that road - a design that is drawn behind the curve in a colour of
its own, a list that comes back from the settings, a driver that was removed in the meantime, a
cabinet that cannot be built any more, and the fields that have to take exactly what the
reference stored when its `Load` is pressed. The curves come from a background job, so the tests
that are about them wait for that job; the ones that are not do not.

Run with:  python -m pytest tests/test_speaker_reference.py
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402

from test_speaker_dialog import (horn_top_options, no_speaker_settings, sealed_options,  # noqa: E402
                                 speaker_dialog,  # noqa: E402
                                 _ink, _pixels)
from test_speaker_top_dialog import OWN as OWN_CD, top_options  # noqa: E402
from volura import speaker_box as sb  # noqa: E402
from volura.i18n import tr  # noqa: E402
from volura.settings import qsettings  # noqa: E402
from volura.speaker_dialogs import (COMPARE_ROWS, MAX_REFERENCES, NO_NUMBER, Reference,  # noqa: E402
                                    compare_rows, design_from_options, driver_named,
                                    response_from_options, save_user_cds)
from volura.speaker_refs import SETTING_REFS, from_json, reference_color  # noqa: E402

#: where each line of the "Compare" tab stands; the tests look it up, so they do not depend on
#: the order of the table nor on the language it is shown in
ROW_F3 = COMPARE_ROWS.index(tr("Low end -3 dB"))
ROW_F10 = COMPARE_ROWS.index(tr("Low end -10 dB"))
ROW_SENS = COMPARE_ROWS.index(tr("Sensitivity"))
ROW_LOUD = COMPARE_ROWS.index(tr("Maximum SPL"))
ROW_SIZE = COMPARE_ROWS.index(tr("Outer size"))
ROW_VOLUME = COMPARE_ROWS.index(tr("Net volume"))
ROW_BOARDS = COMPARE_ROWS.index(tr("Boards"))
ROW_XMAX = COMPARE_ROWS.index(tr("Peak excursion"))
ROW_PORT = COMPARE_ROWS.index(tr("Port velocity"))


def wait_refs(dlg):
    """Let the job of the references come to its end, so the curves are on the screen."""
    job = dlg._refs_job
    assert job is None or job.wait(), "the references did not finish computing"


def values(options) -> list:
    """The numbers of one design, without the names of the lines."""
    return [value for _name, value in compare_rows(options)]


def hz(text) -> float:
    """The number of a line that speaks in Hz."""
    return float(str(text).split()[0])


def fields(dlg, **changes):
    """Numbers in the fields of the dialog, and the cabinet worked out again."""
    for field, value in changes.items():
        getattr(dlg, field).setValue(float(value))
    dlg._recompute()


def test_a_kept_design_is_drawn_behind_the_curves(no_speaker_settings):
    """The promise of the button: the cabinet that was kept stands behind the curve, in the
    colour of its row, and its name is said under the graph."""
    with speaker_dialog() as dlg:
        dlg._apply_options(sealed_options(driver="8PS21", vb=20.0))
        dlg._recompute()
        # the button has to be there before anything is kept, or the first one never is
        assert dlg.b_ref_keep.isVisibleTo(dlg) and not dlg.refs.isVisibleTo(dlg)
        dlg._keep_reference()
        wait_refs(dlg)
        assert dlg.refs_box.isVisibleTo(dlg) and dlg.refs.isVisibleTo(dlg)
        assert dlg.refs.rowCount() == 1
        series = dlg._reference_series()
        assert len(series) == 1
        name, colour, curves = series[0]
        assert "8PS21" in name and "20" in name, "the name says what is kept"
        assert colour == reference_color(0)
        assert len(curves["freqs"]) == len(dlg.curves()["freqs"])
        assert name in dlg.graph_note.text()
        # the hand already went on: another cabinet in the fields, the reference stays behind it
        fields(dlg, vb=34.0)
        assert dlg.options()["vb"] == pytest.approx(34.0)
        dlg.graph.resize(520, 300)
        area = dlg.graph.rect().adjusted(dlg.graph.LEFT, dlg.graph.TOP,
                                         -dlg.graph.RIGHT, -dlg.graph.BOTTOM)
        plot = _pixels(dlg.graph)[area.top():area.bottom(), area.left():area.right()]
        assert _ink(plot, colour) > 0.02 * area.width(), \
            "the kept design is painted in the colour of its row"
        # the box of the list takes it away, and with it the line on the graph
        dlg.refs.item(0, dlg.REF_SHOWN).setCheckState(Qt.Unchecked)
        assert not dlg._refs[0].visible
        assert dlg._reference_series() == []
        assert "8PS21" not in dlg.graph_note.text()
        dlg._draw()
        plot = _pixels(dlg.graph)[area.top():area.bottom(), area.left():area.right()]
        assert _ink(plot, colour) == 0


def test_the_list_holds_six_and_the_seventh_replaces_the_one_oldest(no_speaker_settings):
    """Six cabinets behind the curve is already a crowded graph: the seventh takes the place of
    the one that was kept first, so the list never grows past six."""
    with speaker_dialog() as dlg:
        dlg._apply_options(sealed_options(driver="8PS21"))
        dlg._recompute()
        kept = []
        for vb in (10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0):
            fields(dlg, vb=vb)
            dlg._keep_reference()
            kept.append(dlg._refs[-1].name)
        wait_refs(dlg)
        assert len(dlg._refs) == MAX_REFERENCES == 6
        assert kept[0] not in [ref.name for ref in dlg._refs], "the one oldest is gone"
        assert [ref.name for ref in dlg._refs] == kept[1:]
        assert [c for _n, c, _v in dlg._reference_series()] == \
               [reference_color(i) for i in range(MAX_REFERENCES)]
        assert dlg.refs.rowCount() == MAX_REFERENCES
        # what is on the screen and what is kept are the same list, also after a `Remove`
        dlg._remove_reference(0)
        assert [r.name for r in dlg._refs] == kept[2:]
        assert dlg.refs.rowCount() == MAX_REFERENCES - 1


def test_the_list_comes_back_from_the_settings(no_speaker_settings):
    """The next cabinet starts with the same references: the list stands in the settings and the
    new dialog asks for its curves the moment it opens."""
    with speaker_dialog() as dlg:
        dlg._apply_options(sealed_options(driver="8PS21", vb=24.0, thickness=18.0))
        dlg._recompute()
        dlg._keep_reference()
        wait_refs(dlg)
        kept = dlg._refs[0]
        assert from_json(str(qsettings().value(SETTING_REFS, "") or "")) == [kept]
    with speaker_dialog() as dlg:
        assert len(dlg._refs) == 1
        back = dlg._refs[0]
        assert back.name == kept.name and back.visible
        assert {k: v for k, v in back.options.items() if k != "mode"} == \
               {k: v for k, v in kept.options.items() if k != "mode"}
        wait_refs(dlg)
        assert len(dlg._reference_series()) == 1, "the curves are worked out again, not kept"


def test_a_name_of_the_user_stands_and_an_empty_one_goes_back(no_speaker_settings):
    """A name under the graph is the word the user has for that cabinet; nothing at all is no
    word, so an empty field gives the old name back instead of a blank row."""
    with speaker_dialog() as dlg:
        dlg._apply_options(sealed_options(driver="8PS21", vb=20.0))
        dlg._recompute()
        dlg._keep_reference()
        wait_refs(dlg)
        old = dlg._refs[0].name
        dlg.refs.item(0, dlg.REF_NAME).setText("My box")
        assert dlg._refs[0].name == "My box"
        assert "My box" in dlg.graph_note.text()
        assert from_json(str(qsettings().value(SETTING_REFS, "") or ""))[0].name == "My box"
        dlg.refs.item(0, dlg.REF_NAME).setText("   ")
        assert dlg._refs[0].name == "My box"
        assert dlg.refs.item(0, dlg.REF_NAME).text() == "My box"
        dlg.refs.item(0, dlg.REF_NAME).setText(old)
        assert dlg._refs[0].name == old


def test_load_fills_the_fields_with_what_the_reference_stored(no_speaker_settings):
    """`Load` is the way back to a kept cabinet: every option of it comes into the fields, also
    the driver, so the curve on the screen is the curve of that time again."""
    with speaker_dialog() as dlg:
        dlg._apply_options(sealed_options(driver="8PS21", vb=24.0, thickness=18.0,
                                          power=120.0, filters=False))
        dlg._recompute()
        stored = dlg.options()
        dlg._keep_reference()
        wait_refs(dlg)
        fields(dlg, vb=40.0, thickness=9.0, power=20.0)
        dlg.filters.setChecked(True)
        dlg.fill_drivers("18DS115")
        assert dlg.options()["driver"] == "18DS115"
        dlg._load_reference(0)
        now = dlg.options()
        assert {k: v for k, v in now.items() if k != "mode"} == \
               {k: v for k, v in stored.items() if k != "mode"}, "the fields say the old design"
        assert dlg._error == "" and dlg.curves() is not None
        assert dlg._reference_series()[0][2]["spl"] == pytest.approx(
            np.asarray(dlg.curves()["spl"], dtype=float), rel=1e-9), \
            "the curve of the screen is the curve that was kept"


def test_a_design_whose_driver_is_gone_is_shown_but_never_drawn(no_speaker_settings):
    """A driver that was removed may not take the graph down: the row stays, says what is
    missing, cannot be renamed and gives no curve, while the cabinet of the field is untouched."""
    with speaker_dialog() as dlg:
        dlg._apply_options(sealed_options(driver="8PS21"))
        dlg._recompute()
        curves = dlg.curves()["spl"]
        dlg._set_references([Reference("Own 8", sealed_options(driver="Own 8"))])
        wait_refs(dlg)
        assert dlg._reference_series() == []
        assert "Own 8" in dlg.refs_note.text()
        item = dlg.refs.item(0, dlg.REF_NAME)
        assert not item.flags() & Qt.ItemIsEditable, "a design that is gone cannot be renamed"
        assert "Own 8" in item.toolTip()
        assert "Own 8" not in dlg.graph_note.text()
        dlg.graph.resize(520, 300)
        px = _pixels(dlg.graph)
        assert _ink(px, reference_color(0)) == 0, "nothing of it stands on the graph"
        assert dlg.curves()["spl"] == pytest.approx(np.asarray(curves, dtype=float), rel=1e-9)


def test_a_design_that_cannot_be_built_says_why_instead_of_crashing(no_speaker_settings):
    """What the model refuses to build is not drawn either; the reason of the model stands in
    the list, and painting the graph stays safe."""
    with speaker_dialog() as dlg:
        dlg._apply_options(sealed_options(driver="8PS21"))
        dlg._recompute()
        dlg._set_references([Reference("no air", sealed_options(driver="8PS21", vb=None))])
        wait_refs(dlg)
        assert dlg._reference_series() == []
        words = dlg.refs_note.text()
        assert words and "no air" in words, "the list says why this design is not drawn"
        dlg._draw()
        assert _ink(_pixels(dlg.graph), reference_color(0)) == 0


def test_the_compare_numbers_are_the_numbers_of_the_model(no_speaker_settings):
    """The "Compare" tab promises the numbers of the model, not numbers of its own: the air, the
    wood, the sensitivity and the size are what ``speaker_box`` says, and its low end is the low
    end of the curve that is drawn behind the table."""
    o = sealed_options(driver="8PS21", vb=20.0, power=50.0, filters=False)
    got = values(o)
    design = design_from_options(o)
    cab, air = sb.cabinet(design), sb.air_volume(design)
    assert got[ROW_VOLUME] == tr("{v} litre").format(v=round(air["net"], 1))
    w, d, h = cab["outer"]
    assert got[ROW_SIZE] == ("{0:g} x {1:g} x {2:g} mm").format(w, d, h), "the size outside"
    assert got[ROW_SENS] == tr("{v} dB SPL 1 W / 1 m").format(
        v=round(sb.model_sensitivity(sb.built_design(design)), 1))
    band = sb.bandwidth(sb.built_design(design))
    assert hz(got[ROW_F3]) == pytest.approx(band["f3"], rel=0.03)
    assert hz(got[ROW_F10]) == pytest.approx(band["f10"], rel=0.03)
    assert hz(got[ROW_F10]) < hz(got[ROW_F3]), "ten dB down is deeper than three"
    assert got[ROW_LOUD] != NO_NUMBER and got[ROW_XMAX] != NO_NUMBER
    # the wood of the whole cut list, at the density of the board the box is sawn from
    panels = sum(r["width"] * r["height"] * r["thickness"] * r["qty"] for r in sb.cut_list(design))
    assert got[ROW_BOARDS] == tr("{v} kg").format(
        v=round(panels * 1e-9 * sb.MATERIALS["birch"]["rho"], 1))
    # the same cabinet from MDF is heavier: the wood of the choice is the wood of the weight
    assert values(dict(o, material="mdf"))[ROW_BOARDS] != got[ROW_BOARDS]
    # a board the program does not know is no reason to say nothing: birch it is
    assert values(dict(o, material="unobtainium"))[ROW_BOARDS] == got[ROW_BOARDS]


def test_the_low_end_of_a_flat_sealed_box_is_the_resonance_of_the_box(no_speaker_settings):
    """A sealed box with Qtc 0.707 falls 3 dB on its own resonance: the line of the table has to
    land near ``sealed_fc``. Near, and not on it, because the low end is read from the curve and
    the curve of the model climbs a little through the band it is measured over."""
    driver = driver_named("8PS21")
    o = sealed_options(driver="8PS21", vb=round(sb.sealed_volume(driver, qtc=0.707), 2),
                       qtc=0.707, filters=False)
    fc = sb.sealed_fc(driver, qtc=0.707)
    assert hz(values(o)[ROW_F3]) == pytest.approx(fc, rel=0.1)


def test_a_number_a_design_does_not_have_is_a_dash(no_speaker_settings):
    """A sealed box has no port and the curves of a top say nothing about the cone of its woofer;
    a line without a number is a dash, never a zero and never a blank."""
    sealed = values(sealed_options(driver="8PS21", vb=20.0))
    assert sealed[ROW_PORT] == NO_NUMBER, "a sealed box has no duct to make noise in"
    assert sealed[ROW_XMAX] != NO_NUMBER, "a woofer does have a cone"
    save_user_cds([OWN_CD])
    top = values(top_options())
    curves = response_from_options(top_options())
    assert top[ROW_PORT] == NO_NUMBER and top[ROW_XMAX] == NO_NUMBER
    # a top is driven by volts and quotes its sensitivity at the volts of its datasheet
    assert top[ROW_SENS] == tr("{v} dB SPL {volts} V / 1 m").format(
        v=round(curves["sensitivity"], 1), volts=f"{float(curves['volts']):g}")



def test_a_horn_loaded_top_has_a_full_compare_column(no_speaker_settings):
    """A horn-loaded top is a top too: every line has a number, never the reason it failed,
    and its sensitivity is quoted at the volts of its datasheet."""
    rows = [value for _name, value in compare_rows(horn_top_options())]
    curves = response_from_options(horn_top_options())
    failed = tr("The cabinet could not be computed: {error}").split("{")[0]
    assert not any(failed in str(v) for v in rows), rows
    assert rows[ROW_SENS] == tr("{v} dB SPL {volts} V / 1 m").format(
        v=round(curves["sensitivity"], 1), volts=f"{float(curves['volts']):g}")
    assert rows[ROW_PORT] == NO_NUMBER


def test_a_design_that_cannot_be_computed_fills_its_column_with_the_reason(no_speaker_settings):
    """Half a column is worse than a column of the same sentence: a design the model refuses -
    a driver that is gone, a field that is no number, no driver at all - carries its reason in
    every line instead of raising through the table."""
    rows = compare_rows(sealed_options(driver="Own 8"))
    assert [name for name, _value in rows] == list(COMPARE_ROWS)
    assert len({value for _name, value in rows}) == 1, "one reason in every cell"
    assert "Own 8" in rows[0][1]
    for broken in (None, {}, sealed_options(vb="rubbish"), sealed_options(driver=None)):
        rows = compare_rows(broken)
        assert len(rows) == len(COMPARE_ROWS)
        assert all(str(value) for _name, value in rows), "and the reason is said, not hidden"


def test_the_compare_tab_shows_this_cabinet_and_the_designs_that_are_drawn(no_speaker_settings):
    """The table beside the graphs: a column for the cabinet of the fields and a column for every
    reference that is drawn, in the colour of its row - and nothing of the ones that are hidden."""
    with speaker_dialog() as dlg:
        dlg._apply_options(sealed_options(driver="8PS21", vb=20.0))
        dlg._recompute()
        table = dlg.compare
        tab = next(i for i in range(dlg.result_tabs.count())
                   if dlg.result_tabs.tabText(i) == tr("Compare"))
        dlg.result_tabs.setCurrentIndex(tab)
        assert table.isVisibleTo(dlg)
        assert table.columnCount() == 2, "the names of the lines and this cabinet"
        assert [table.item(r, 0).text() for r in range(table.rowCount())] == list(COMPARE_ROWS)
        assert table.item(ROW_F3, 1).text() == values(dlg.options())[ROW_F3]
        # keep the cabinet, then let the hand go on: two designs, two columns, two numbers
        dlg._keep_reference()
        wait_refs(dlg)
        fields(dlg, vb=40.0)
        assert table.columnCount() == 3
        assert table.horizontalHeaderItem(2).text() == dlg._refs[0].name
        assert not table.horizontalHeaderItem(2).icon().isNull(), "the colour of the graphs"
        kept = values(dlg._refs[0].options)
        now = values(dlg.options())
        assert [table.item(r, 2).text() for r in range(table.rowCount())] == kept
        assert [table.item(r, 1).text() for r in range(table.rowCount())] == now
        assert table.item(ROW_VOLUME, 1).text() != table.item(ROW_VOLUME, 2).text()
        # hide the design and its column disappears; show it and the column comes back
        dlg.refs.item(0, dlg.REF_SHOWN).setCheckState(Qt.Unchecked)
        assert table.columnCount() == 2
        dlg.refs.item(0, dlg.REF_SHOWN).setCheckState(Qt.Checked)
        assert table.columnCount() == 3
        # a name the user types is the name above the column too
        dlg.refs.item(0, dlg.REF_NAME).setText("My box")
        assert table.horizontalHeaderItem(2).text() == "My box"
        # a design that cannot be computed says so in every cell, and leaves the others be
        dlg._set_references([Reference("gone", sealed_options(driver="Own 8"))])
        wait_refs(dlg)
        assert table.columnCount() == 3
        assert len({table.item(r, 2).text() for r in range(table.rowCount())}) == 1
        assert "Own 8" in table.item(0, 2).text()
        assert table.item(ROW_F3, 1).text() == values(dlg.options())[ROW_F3]
        # and the last one away leaves only this cabinet standing
        dlg._set_references([])
        assert table.columnCount() == 2


def test_the_low_end_of_a_vented_sub_is_that_of_the_box_and_not_of_its_low_pass(
        no_speaker_settings):
    """the compare counts f3 as speaker_box.bandwidth does: the cabinet without the filters,
    or the plateau is read in the stop band of the low-pass and f3 comes out far too low."""
    from test_speaker_dialog import vented_options
    from volura import speaker_dialogs as sd
    o = vented_options(driver="18DS115")
    rows = dict(sd.compare_rows(o))
    band = sb.bandwidth(sb.built_design(sd.design_from_options(o)))
    f3 = float(rows[tr("Low end -3 dB")].split()[0])
    f10 = float(rows[tr("Low end -10 dB")].split()[0])
    assert f3 == pytest.approx(band["f3"], rel=0.02)
    assert f10 == pytest.approx(band["f10"], rel=0.02)
