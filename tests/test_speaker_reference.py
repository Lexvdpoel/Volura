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

from test_speaker_dialog import (no_speaker_settings, sealed_options, speaker_dialog,  # noqa: E402
                                 _ink, _pixels)
from volura.settings import qsettings  # noqa: E402
from volura.speaker_dialogs import MAX_REFERENCES, Reference  # noqa: E402
from volura.speaker_refs import SETTING_REFS, from_json, reference_color  # noqa: E402


def wait_refs(dlg):
    """Let the job of the references come to its end, so the curves are on the screen."""
    job = dlg._refs_job
    assert job is None or job.wait(), "the references did not finish computing"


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
