"""The DSP page of the "Speaker Cabinet…" dialog: the chain of blocks in the fields.

``speaker_dsp`` is tested on its own; this file is about the page that puts those blocks
between the signal and the amplifier, and about the route they take from there: into the
options dict and the settings, into the design and its curves, onto the graph as the digital
line, and out again as a text file for a miniDSP or for Equalizer APO.

The page is only for a cabinet that takes one signal: it is hidden for the two horns and for
the two tops. An empty chain may not change one number, and a block that is switched off
stays in the list without going into the chain.
"""
import contextlib
import json
import math
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

import volura.speaker_dsp as sdsp  # noqa: E402
from volura import speaker_box as sb, speaker_dialogs as sd  # noqa: E402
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
    dlg = sd.SpeakerCabinetDialog(None)
    try:
        yield dlg
    finally:
        dlg._leave = lambda: None
        dlg.reject()
        dlg.deleteLater()


def sealed_sub(dlg, crossover: bool = False):
    """A small sealed sub: the chain is all that moves it, unless the filters of the crossover
    are asked for as well."""
    dlg._set_data(dlg.box, "sealed")
    dlg._set_data(dlg.alignment, "manual")
    dlg.filters.setChecked(not crossover)
    dlg.vb.setValue(20.0)
    dlg._recompute()


def spl_at(dlg, freq: float) -> float:
    """The dB SPL of the curves of the dialog at `freq`, on the nearest point of the grid."""
    curves = dlg.curves()
    f = np.asarray(curves["freqs"], dtype=float)
    return float(np.asarray(curves["spl"], dtype=float)[int(np.argmin(np.abs(f - freq)))])


def dsp_warnings(dlg) -> list:
    """The sentences about the chain, out of the warnings of the dialog."""
    return [str(w) for w in dlg.warnings() if "DSP" in str(w)]


# ------------------------------------------------------------------ the page

def test_the_dsp_page_is_only_for_a_cabinet_that_takes_one_signal(no_speaker_settings):
    """A box takes one signal to the amplifier, so the chain belongs there; the horns and the
    two tops filter their two branches their own way and have no page for a chain of blocks."""
    with speaker_dialog() as dlg:
        for box in sb.BOX_TYPES:
            dlg._set_data(dlg.box, box)
            assert dlg.tabs.isTabVisible(dlg._dsp_tab), box
        for box in ("front_horn", "tapped_horn", sd.TOP_BOX, sd.HORN_TOP_BOX):
            dlg._set_data(dlg.box, box)
            assert not dlg.tabs.isTabVisible(dlg._dsp_tab), box


def test_the_fields_of_a_block_are_only_those_its_kind_uses(no_speaker_settings):
    """A polarity flip needs no number and a filter needs its family and its order; the page
    shows the fields of the block that is picked and hides the rest."""
    with speaker_dialog() as dlg:
        page = dlg.dsp_page
        page.add_block("polarity")
        assert page.shown() == ()
        page.add_block("delay")
        assert page.shown() == ("ms",)
        page.add_block("peq")
        assert page.shown() == ("f", "gain", "q")
        page.add_block("lowpass")
        assert page.shown() == ("f", "type", "order")
        page.add_block("lt")
        assert page.shown() == ("f0", "q0", "f", "q")
        assert page.field("type").currentData() in sdsp.FILTER_TYPES
        assert int(page.field("order").currentData()) in sdsp.FILTER_ORDERS


def test_a_block_is_added_removed_and_moved(no_speaker_settings):
    """The list is the chain: what stands on top of it is the first block the signal goes
    through, and Up and Down are the only way to change that order."""
    with speaker_dialog() as dlg:
        page = dlg.dsp_page
        assert page.blocks() == []
        page.add_block("peq", {"f": 60.0, "gain": 3.0})
        page.add_block("gain", {"gain": -2.0})
        assert [b["kind"] for b in page.blocks()] == ["peq", "gain"]
        assert page.row() == 1
        page.move(1, -1)
        assert [b["kind"] for b in page.blocks()] == ["gain", "peq"]
        assert page.row() == 0
        page.move(0, -1)                                   # the first one cannot go up
        assert [b["kind"] for b in page.blocks()] == ["gain", "peq"]
        page.remove(0)
        assert [b["kind"] for b in page.blocks()] == ["peq"]
        page.remove(0)
        assert page.blocks() == []
        page.remove(0)                                     # nothing to remove, no crash
        assert page.blocks() == []


# ------------------------------------------------------------------ the chain in the design

def test_a_peq_on_the_page_moves_the_response(no_speaker_settings):
    """The route of one block: the page, the options, the design and the curve it moves."""
    with speaker_dialog() as dlg:
        sealed_sub(dlg)
        before = spl_at(dlg, 60.0)
        dlg.dsp_page.add_block("peq", {"f": 60.0, "gain": 6.0, "q": 1.0})
        dlg._recompute()
        assert spl_at(dlg, 60.0) - before == pytest.approx(6.0, abs=0.05)
        design = sd.design_from_options(dlg.options())
        assert design.dsp == ({"kind": "peq", "f": 60.0, "gain": 6.0, "q": 1.0,
                               "enabled": True},)


def test_an_empty_chain_leaves_every_number_as_it_was(no_speaker_settings):
    """A cabinet without a chain is the cabinet of part 1: the same design, the same curves,
    and an options dict without the DSP fields gives exactly the same thing."""
    with speaker_dialog() as dlg:
        sealed_sub(dlg)
        first = np.asarray(dlg.curves()["spl"], dtype=float)
        assert sd.design_from_options(dlg.options()).dsp == ()
        dlg.dsp_page.add_block("peq")                      # a block of 0 dB changes nothing
        dlg._recompute()
        np.testing.assert_allclose(dlg.curves()["spl"], first, atol=1e-9)
        o = dlg.options()
        o.pop("dsp")
        o.pop("dsp_fs")
        np.testing.assert_allclose(sd.response_from_options(o)["spl"], first, atol=1e-9)


def test_a_block_that_is_switched_off_stays_in_the_list(no_speaker_settings):
    """The tick is the on/off of one block: it stays where it is, with its numbers, but it is
    not in the chain and so it moves nothing."""
    with speaker_dialog() as dlg:
        sealed_sub(dlg)
        page = dlg.dsp_page
        page.add_block("peq", {"f": 60.0, "gain": 6.0, "q": 1.0})
        page.add_block("lowpass", {"f": 300.0, "order": 4})
        dlg._recompute()
        both = spl_at(dlg, 60.0)
        page.set_enabled(0, False)
        assert page.blocks()[0]["enabled"] is False
        assert page.blocks()[0]["f"] == pytest.approx(60.0), "its numbers are kept"
        assert [b["kind"] for b in page.chain()] == ["lowpass"]
        dlg._recompute()
        assert [b["kind"] for b in sd.design_from_options(dlg.options()).dsp] == ["lowpass"]
        assert abs(spl_at(dlg, 60.0) - both) > 3.0, "off means out of the chain"
        page.set_enabled(0, True)
        assert len(page.chain()) == 2
        dlg._recompute()
        assert spl_at(dlg, 60.0) == pytest.approx(both, abs=1e-9), "back where it was"


def test_the_chain_comes_back_with_the_cabinet(no_speaker_settings):
    """The chain is a choice like every other one: it comes back as JSON of the block dicts,
    and the rate that stands next to it is the rate the exports are written at."""
    with speaker_dialog() as dlg:
        sealed_sub(dlg)
        page = dlg.dsp_page
        page.add_block("lt", {"f0": 60.0, "q0": 0.4, "f": 40.0, "q": 0.707})
        page.add_block("peq", {"f": 30.0, "gain": -3.0, "q": 0.8})
        page.set_enabled(1, False)
        page.set_sample_rate(96000.0)
        dlg.remember()
    with speaker_dialog() as again:
        assert [b["kind"] for b in again.dsp_page.blocks()] == ["lt", "peq"]
        assert again.dsp_page.blocks()[1]["enabled"] is False
        assert again.dsp_page.sample_rate() == pytest.approx(96000.0)
        again._recompute()
        assert [b["kind"] for b in sd.design_from_options(again.options()).dsp] == ["lt"]


def test_broken_chain_data_gives_a_page_without_blocks(no_speaker_settings):
    """The setting is JSON the user could have edited: a chain that is no JSON, a block that
    is no dict and a kind that does not exist are left out instead of crashing the dialog."""
    q = qsettings()
    q.setValue("speaker_dsp_fs", "geen")
    for text, want in (("not json", []), ("", []), ("[]", []), ("[null, 7, \"peq\"]", []),
                       (json.dumps([{"kind": "not-a-block"}, {"kind": "peq"}]), ["peq"]),
                       (json.dumps([{"kind": "lowpass", "f": 0.0, "order": 9}]), ["lowpass"])):
        q.setValue("speaker_dsp", text)
        with speaker_dialog() as dlg:
            assert [b["kind"] for b in dlg.dsp_page.blocks()] == want, text
            assert all(sdsp.usable(b) for b in dlg.dsp_page.chain()), text
            assert dlg.dsp_page.sample_rate() in sdsp.SAMPLE_RATES
            dlg._recompute()


def test_a_field_of_the_page_changes_the_block_that_is_picked(no_speaker_settings):
    """The fields follow the list: picking another block fills them with its numbers, and a
    change in one of them goes back into that one block and not into the other."""
    with speaker_dialog() as dlg:
        page = dlg.dsp_page
        page.add_block("peq", {"f": 60.0, "gain": 3.0})
        page.add_block("peq", {"f": 120.0, "gain": -1.5})
        page.select(0)
        assert page.field("f").value() == pytest.approx(60.0)
        page.field("gain").setValue(4.5)
        assert page.blocks()[0]["gain"] == pytest.approx(4.5)
        assert page.blocks()[1]["gain"] == pytest.approx(-1.5)
        page.select(1)
        assert page.field("gain").value() == pytest.approx(-1.5)


def test_from_the_box_fills_the_transform_with_the_sealed_box(no_speaker_settings):
    """The Linkwitz transform works against the high-pass of the box, so the page takes the
    fc and the Qtc of the sealed box of the fields: with those the transform does its job."""
    with speaker_dialog() as dlg:
        sealed_sub(dlg)
        design = dlg.design()
        g = sb.group(design)
        ratio = math.sqrt(1.0 + g["vas"] / (design.vb * 1e-3))     # vb in litres
        want_f, want_q = g["fs"] * ratio, g["qts"] * ratio
        page = dlg.dsp_page
        page.add_block("peq")
        assert not page.b_from_box.isEnabled(), "not an LT: nothing to fill"
        page.add_block("lt")
        assert page.b_from_box.isEnabled()
        page.b_from_box.click()
        assert page.field("f0").value() == pytest.approx(want_f, rel=1e-2)
        assert page.field("q0").value() == pytest.approx(want_q, rel=1e-2)
        dlg._recompute()
        lt = sd.design_from_options(dlg.options()).dsp[1]
        assert lt["kind"] == "lt" and lt["f0"] == pytest.approx(want_f, rel=1e-2)
        dlg._set_data(dlg.box, "vented")
        assert not page.b_from_box.isEnabled(), "a vented box has no such pole pair"


def test_from_the_box_does_nothing_for_a_box_that_is_not_sealed(no_speaker_settings):
    """The pole pair of a sealed box is what the button takes; a vented box has none, and the
    two numbers of the transform are left exactly as the hand had them."""
    with speaker_dialog() as dlg:
        dlg._set_data(dlg.box, "vented")
        dlg._recompute()
        page = dlg.dsp_page
        page.add_block("lt")
        row = page.row()
        before = (page.fields["f0"].value(), page.fields["q0"].value())
        page.b_from_box.click()
        after = (page.fields["f0"].value(), page.fields["q0"].value())
        assert after == before
        assert (page.blocks()[row]["f0"], page.blocks()[row]["q0"]) == before


def test_the_chain_is_part_of_the_box_that_is_really_built(no_speaker_settings):
    """The curves are worked out on the box as it is really built, and that cabinet is remembered
    for the numbers of the box alone - the blocks never change its shape. So the chain comes
    along to the built design, and a cabinet that was worked out without one never lends a chain
    to the design next to it."""
    with speaker_dialog() as dlg:
        sealed_sub(dlg)
        page = dlg.dsp_page
        page.add_block("peq", {"f": 60.0, "gain": 6.0, "q": 1.0})
        page.add_block("allpass", {"f": 900.0, "q": 0.707})
        page.set_enabled(1, False)
        design = sd.design_from_options(dlg.options())
        built = sb.built_design(design)
        assert [b["kind"] for b in built.dsp] == ["peq"], "the blocks of the chain only"
        bare = sb.built_design(design.with_(dsp=()))
        assert not bare.dsp, "the remembered cabinet brings no chain of its own"
        curves = sb.response(built.driver, built)
        flat = sb.response(bare.driver, bare)
        f = np.asarray(curves["freqs"], dtype=float)
        at = int(np.argmin(np.abs(f - 60.0)))
        lifted = float(np.asarray(curves["spl"])[at]) - float(np.asarray(flat["spl"])[at])
        assert lifted == pytest.approx(6.0, abs=0.15)


# ------------------------------------------------------------------ the graph

def test_the_graph_draws_the_digital_chain_over_the_analog_one(no_speaker_settings):
    """A chain of biquads runs digitally at one rate, and at that rate the same blocks do not
    quite do what the analog prototype does; the thin dashed line is that difference."""
    with speaker_dialog() as dlg:
        sealed_sub(dlg)
        assert dlg.graph.digital is None, "no chain, nothing to compare"
        page = dlg.dsp_page
        page.add_block("lowpass", {"f": 300.0, "order": 4})
        dlg._recompute()
        curves = dlg.curves()
        freqs = np.asarray(curves["freqs"], dtype=float)
        spl = np.asarray(curves["spl"], dtype=float)
        digital = np.asarray(dlg.graph.digital, dtype=float)
        assert digital.size == spl.size
        at_50 = int(np.argmin(np.abs(freqs - 50.0)))
        at_top = int(np.argmin(np.abs(freqs - freqs[-1])))
        assert abs(digital[at_50] - spl[at_50]) < 0.02
        assert abs(digital[at_top] - spl[at_top]) > 0.03
        page.set_sample_rate(sdsp.SAMPLE_RATES[-1])
        dlg._recompute()
        far = float(np.max(np.abs(np.asarray(dlg.graph.digital, dtype=float) - spl)))
        page.set_sample_rate(sdsp.SAMPLE_RATES[0])
        dlg._recompute()
        near = float(np.max(np.abs(np.asarray(dlg.graph.digital, dtype=float) - spl)))
        assert far < near, "the higher the rate, the closer the biquads come to the analog"
        dlg.graph.resize(520, 300)
        assert not dlg.graph.grab().isNull()


def test_the_digital_line_keeps_the_gray_line_of_the_box(no_speaker_settings):
    """The gray line of the cabinet without the filters stays what it was: the digital line is
    a third line on the same plot and not a replacement of the gray one."""
    with speaker_dialog() as dlg:
        sealed_sub(dlg, crossover=True)         # the gray line only exists with those filters
        page = dlg.dsp_page
        page.add_block("peq", {"f": 60.0, "gain": 6.0, "q": 1.0})
        page.add_block("lowpass", {"f": 300.0, "order": 4})
        dlg._recompute()
        curves = dlg.curves()
        gray = dlg.graph._no_filter()
        assert gray is not None
        np.testing.assert_allclose(
            gray, np.asarray(curves["spl"]) - np.asarray(curves["filter_db"]), atol=1e-9)
        assert dlg.graph.digital is not None
        assert float(np.max(np.abs(gray - np.asarray(curves["spl"], dtype=float)))) > 3.0


# ------------------------------------------------------------------ the exports

def test_the_three_buttons_write_the_chain_as_text(no_speaker_settings, monkeypatch, tmp_path):
    """miniDSP wants its biquads one coefficient a line, Equalizer APO wants its own filter
    lines and a plain list is what everything else takes; all three come out of the same
    chain, at the rate that stands on the page, and without the blocks that are switched off."""
    with speaker_dialog() as dlg:
        sealed_sub(dlg)
        page = dlg.dsp_page
        for name in ("generic", "minidsp", "apo"):
            assert not getattr(page, f"b_export_{name}").isEnabled()
        page.add_block("peq", {"f": 60.0, "gain": 6.0, "q": 1.0})
        page.add_block("lowpass", {"f": 300.0, "order": 4})
        page.add_block("gain", {"gain": -3.0})
        page.set_enabled(2, False)
        for name, want in (("generic", "# generic export at 48000 Hz"),
                           ("minidsp", "biquad1,"),
                           ("apo", "Filter: ON PK Fc 60 Hz Gain 6 dB Q 1")):
            out = tmp_path / f"{name}.txt"
            monkeypatch.setattr(sd.QFileDialog, "getSaveFileName",
                                lambda *a, _p=str(out), **k: (_p, ""))
            getattr(page, f"b_export_{name}").click()
            assert out.exists(), name
            text = out.read_text(encoding="utf-8")
            assert want in text, name
            assert text.strip().splitlines() == sdsp.export(
                page.chain(), name, page.sample_rate()).strip().splitlines(), name
        page.set_sample_rate(96000.0)
        out = tmp_path / "rate.txt"
        monkeypatch.setattr(sd.QFileDialog, "getSaveFileName",
                            lambda *a, _p=str(out), **k: (_p, ""))
        page.b_export_generic.click()
        assert "# generic export at 96000 Hz" in out.read_text(encoding="utf-8")


def test_a_cancelled_file_dialog_writes_nothing(no_speaker_settings, monkeypatch, tmp_path):
    """The hand that cancels the file dialog gets no file, and the chain stays as it was."""
    with speaker_dialog() as dlg:
        sealed_sub(dlg)
        page = dlg.dsp_page
        page.add_block("peq", {"f": 60.0, "gain": 6.0, "q": 1.0})
        gone = tmp_path / "never.txt"
        monkeypatch.setattr(sd.QFileDialog, "getSaveFileName", lambda *a, **k: ("", ""))
        page.b_export_generic.click()
        assert not gone.exists()
        assert len(page.blocks()) == 1


def test_a_block_that_does_not_fit_the_sample_rate_is_said_not_crashed(no_speaker_settings,
                                                                       monkeypatch, tmp_path):
    """A chain that came from a file of someone else can hold a filter above the Nyquist
    frequency of the rate on the page: the analog curves go on, the digital line falls away and
    the export says what is wrong instead of falling over."""
    with speaker_dialog() as dlg:
        sealed_sub(dlg)
        page = dlg.dsp_page
        page.set_sample_rate(sdsp.SAMPLE_RATES[0])
        page.set_blocks([{"kind": "lowpass", "f": 30000.0, "type": "butter",
                          "order": 4, "enabled": True}])
        dlg._recompute()
        assert dlg.graph.digital is None
        assert len(dlg.curves()["spl"])
        out = tmp_path / "never.txt"
        monkeypatch.setattr(sd.QFileDialog, "getSaveFileName", lambda *a, **k: (str(out), ""))
        page.b_export_generic.click()
        assert not out.exists()
        assert "Nyquist" in page.export_note.text()


# ------------------------------------------------------------------ the warning

def test_a_boost_that_costs_headroom_is_warned_about(no_speaker_settings):
    """A chain that lifts the low end asks for more excursion than the box has; the warning
    says what the chain does, because the curve on its own does not."""
    with speaker_dialog() as dlg:
        sealed_sub(dlg)
        assert not dsp_warnings(dlg)
        page = dlg.dsp_page
        page.add_block("lowshelf", {"f": 40.0, "gain": 12.0})
        dlg._recompute()
        words = dsp_warnings(dlg)
        assert len(words) == 1, words
        assert "40" in words[0] and "12" in words[0]


def test_a_chain_that_only_cuts_says_nothing(no_speaker_settings):
    """A cut costs nothing: it is a boost of more than 3 dB above what the chain does at
    1 kHz that is worth a word, and only where the cone or the power is what gives way."""
    with speaker_dialog() as dlg:
        sealed_sub(dlg)
        page = dlg.dsp_page
        page.add_block("lowshelf", {"f": 40.0, "gain": -12.0})
        page.add_block("peq", {"f": 500.0, "gain": 2.5, "q": 1.0})
        dlg._recompute()
        assert not dsp_warnings(dlg)
