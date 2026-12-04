"""A loudspeaker cabinet: the air inside it, the size that asks for and what is cut in it.

``speaker_box`` works a cabinet out of the Thiele-Small data of a driver and turns it into
panels. Three things are checked here, and each of them in a way that does not depend on the
module itself.

*The physics.* The lumped model works in SI units while the drivers are quoted in litres,
cm2 and millimetres, so the first thing to check is that a group of drivers is in the units
the circuit expects and that `n` drivers add the way they do in a real box. Then the curves:
twice the power is three decibels, a cabinet on the floor is six decibels louder than free
air, the subsonic filter and the low-pass are the Butterworth they claim to be, and two
drivers at the same power give three decibels more, and a cabinet that stands free loses its
low end to the edges of its own front.

*The size.* The net air is what the alignment asked for, after the driver, the port and the
bracing have taken their room; the depth is never less than the magnet; a duct is built in
full - straight, folded up the inside of the back wall, or in a cabinet that is made deeper
for it - and never drawn cut off; the panel thickness and the number of drivers stay within
what can be built.

*The saw.* Every hole - the seat of the driver, its bolts, the mouth of the port, the
terminal plate - stays inside the flat of its panel so that nothing cuts into a finger joint;
the drawing takes the holes along with the outline of their panel; the 3D model really has
the holes in it and its panels do not overlap.

Run with:  python -m pytest tests/test_speaker_box.py
"""
import math
import os
import re
import sys
from dataclasses import replace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import manifold3d as mf  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from volura import boxgen  # noqa: E402
from volura import speaker_baffle as bs  # noqa: E402
from volura import speaker_box as sb  # noqa: E402
from volura import speaker_dsp as sd  # noqa: E402
from volura import speaker_modes as sm  # noqa: E402
from volura.speaker_drivers import KNOWN, Driver, find_driver  # noqa: E402
from volura.vector2d import default_layer_names, polygon_area  # noqa: E402

#: a 15" PA woofer with round numbers; no datasheet sensitivity, so the model may not
#: complain about one (see `test_a_sound_design_has_nothing_to_complain_about`)
DRV = Driver(name="Test 15", brand="Tested", size_inch=15.0, fs=35.0, qts=0.35, qes=0.4,
             qms=4.7, vas=45.0, sd=800.0, xmax=6.0, re=6.0, le=0.6, pe=400.0, spl=0.0,
             cutout=383.0, frame=395.0, depth=150.0, bolts=8, bolt_circle=375.0, bolt_d=6.0)

SEALED = sb.Design(DRV, box="sealed", alignment="manual", vb=60.0)
VENTED = sb.Design(DRV, box="vented", alignment="manual", vb=60.0, fb=40.0, power=100.0)


def attenuation(freqs, cutoff, high_pass=False):
    """dB of a Butterworth of the order the module uses, as the theory gives it."""
    u = np.asarray(cutoff) / np.asarray(freqs) if high_pass else np.asarray(freqs) / cutoff
    return -10.0 * np.log10(1.0 + np.asarray(u, dtype=float) ** (2 * sb.HIPASS_ORDER))


def flat_area(key, cab):
    """the part of a panel that is flat: inside the finger joints."""
    bw, bd, bh = cab["inner"]
    return sb._inner_rect(key, bw, bd, bh, cab["thickness"])


# ------------------------------------------------------------------ the design

def test_a_name_volura_does_not_know_falls_back_to_the_default_of_that_choice():
    d = sb.Design(DRV, wiring="triode", kind="hoorn", box="bandpass", alignment="magic",
                  port_kind="helix", port_side="ceiling", shape="round")
    assert d.wiring == "parallel" and d.kind == "sub" and d.box == "vented"
    assert d.alignment == "flat" and d.port_kind == "round" and d.port_side == "bottom"
    assert d.shape == "golden"


def test_an_isobaric_name_that_is_no_choice_is_off():
    assert sb.Design(DRV, isobaric="face_to_side").isobaric == "off"
    assert sb.clamp(sb.Design(DRV, isobaric="side_by_side")).isobaric == "off"


def test_a_number_that_is_no_number_is_refused():
    with pytest.raises(ValueError):
        sb.Design(DRV, vb="veertig")
    with pytest.raises(ValueError):
        sb._num("40,5", "Vb")           # the fields hold numbers, not the text of a locale
    assert sb._num("40", "Vb") == 40.0
    assert sb._num(40.5, "Vb") == 40.5


def test_the_power_of_a_design_is_the_one_of_the_datasheet():
    assert sb.Design(DRV).power_used == DRV.pe
    assert sb.Design(DRV, power=120.0).power_used == 120.0
    assert sb.Design(Driver(name="blank")).power_used == 0.0


def test_the_filters_a_design_asks_for():
    vented = sb.Design(DRV, box="vented", alignment="manual", fb=40.0)
    assert vented.hipass_used == pytest.approx(sb.HIPASS_FACTOR * 40.0)
    assert vented.lowpass_used == sb.LOWPASS_DEFAULT
    assert sb.Design(DRV, box="vented", alignment="manual", fb=40.0,
                    kind="bass").lowpass_used == 0.0
    sealed = sb.Design(DRV, box="sealed", alignment="manual", vb=60.0)
    assert sealed.hipass_used == 0.0                 # a sealed box needs no subsonic filter
    off = sb.Design(DRV, box="vented", alignment="manual", fb=40.0, filters=False,
                    hipass=80.0, lowpass=150.0)
    assert off.hipass_used == 0.0 and off.lowpass_used == 0.0


def test_a_low_pass_stays_in_the_range_the_dialog_offers():
    assert sb.Design(DRV, lowpass=5000.0).lowpass_used == sb.LOWPASS_MAX
    assert sb.clamp(sb.Design(DRV, lowpass=10.0)).lowpass_used == sb.LOWPASS_MIN


def test_clamp_keeps_a_design_in_what_a_cabinet_can_be_built_from():
    out = sb.clamp(sb.Design(DRV, count=9, thickness=3.0, port_count=7))
    assert out.count == 4 and out.thickness == sb.THICKNESS_MIN
    assert out.port_count == 4
    out = sb.clamp(sb.Design(DRV, count=0, thickness=900.0, port_count=0))
    assert out.count == 1 and out.thickness == sb.THICKNESS_MAX and out.port_count == 1
    assert sb.clamp(sb.Design(DRV, port_kind="corners")).port_count == 4
    assert sb.clamp(sb.Design(DRV, port_kind="slot", port_count=4)).port_count == 1
    good = {"kind": "peq", "f": 100.0, "gain": 3.0}
    assert sb.clamp(sb.Design(DRV, dsp=(good,))).dsp == (good,)
    broken = (good, "no block", {"kind": "hiss"}, {}, {"kind": "peq"},
              {"kind": "lowpass", "f": 0.0}, {"kind": "gain", "gain": float("nan")})
    assert sb.clamp(sb.Design(DRV, dsp=broken)).dsp == (good,)
    assert sb.clamp(sb.Design(DRV, dsp=None)).dsp == ()
    # a chain that survives the clamp still moves the curves, and one that does not cannot
    half = sb.clamp(sb.Design(DRV, dsp=broken))
    same = sb.clamp(sb.Design(DRV, dsp=(good,)))
    assert sb.filter_response([100.0], half) == pytest.approx(sb.filter_response([100.0], same))
    assert sb.filter_response([100.0], half) != pytest.approx(
        sb.filter_response([100.0], sb.clamp(sb.Design(DRV))))
    out = sb.clamp(sb.Design(DRV, qtc=12.0, vb=-20.0, fb=-5.0, extra=-9.0, terminal=-3.0))
    assert out.qtc <= 4.0 and out.vb == 0.0 and out.fb == 0.0
    assert out.extra == 0.0 and out.terminal == 0.0


# ---------------------------------------------------------------- the lumped model

def test_a_group_of_drivers_is_worked_out_in_si_units():
    g = sb.group(DRV)
    assert g["sd"] == pytest.approx(DRV.sd * 1e-4)        # cm2 -> m2
    assert g["vas"] == pytest.approx(DRV.vas * 1e-3)      # litre -> m3
    assert g["re"] == DRV.re and g["le"] == pytest.approx(DRV.le * 1e-3)
    assert 1.0 / math.sqrt(g["mms"] * g["cms"]) == pytest.approx(2.0 * math.pi * DRV.fs,
                                                                rel=0.01)
    assert g["qes"] == pytest.approx(2.0 * math.pi * DRV.fs * g["mms"] * DRV.re / g["bl"] ** 2,
                                     rel=0.01)


def test_drivers_in_one_box_add_as_they_do_in_a_real_box():
    one, two = sb.group(DRV), sb.group(DRV, 2)
    assert two["sd"] == pytest.approx(2.0 * one["sd"])        # twice the cone
    assert two["vas"] == pytest.approx(2.0 * one["vas"])      # twice the compliance
    assert two["mas"] == pytest.approx(0.5 * one["mas"])      # the air load is shared
    assert two["cas"] == pytest.approx(2.0 * one["cas"])
    assert two["ras"] == pytest.approx(0.5 * one["ras"])
    assert two["rae"] == pytest.approx(0.5 * one["rae"])
    assert 2.0 * two["weight"] == pytest.approx(1.0)          # the power is divided
    assert sb.group(DRV, 3, "series")["re_amp"] == pytest.approx(3.0 * DRV.re)
    assert sb.group(DRV, 3, "parallel")["re_amp"] == pytest.approx(DRV.re / 3.0)


@pytest.mark.parametrize("wiring", ("parallel", "series"))
def test_an_isobaric_pair_moves_as_one_cone_with_two_drivers(wiring):
    one, pair = sb.group(DRV), sb.group(DRV, 1, wiring, isobaric="face_to_face")
    assert pair["drivers"] == 2
    assert pair["sd"] == pytest.approx(one["sd"])
    assert pair["vas"] == pytest.approx(0.5 * one["vas"])
    assert pair["mms"] == pytest.approx(2.0 * one["mms"])
    assert pair["cms"] == pytest.approx(0.5 * one["cms"])
    assert pair["rms"] == pytest.approx(2.0 * one["rms"])
    assert pair["qes"] == pytest.approx(one["qes"])
    assert pair["qts"] == pytest.approx(one["qts"])
    if wiring == "series":
        assert pair["bl"] == pytest.approx(2.0 * one["bl"])
        assert pair["re"] == pytest.approx(2.0 * one["re"])
        assert pair["le"] == pytest.approx(2.0 * one["le"])
    else:
        assert pair["bl"] == pytest.approx(one["bl"])
        assert pair["re"] == pytest.approx(0.5 * one["re"])
        assert pair["le"] == pytest.approx(0.5 * one["le"])


def test_the_number_of_a_design_counts_isobaric_pairs():
    assert sb.group(DRV, 4, isobaric="front_to_back")["drivers"] == 8
    with pytest.raises(ValueError):
        sb.group(DRV, 5, isobaric="front_to_back")


@pytest.mark.parametrize("kind", ("", "side_to_side", None))
def test_a_driver_pair_that_is_not_one_of_the_two_kinds_is_refused(kind):
    with pytest.raises(ValueError):
        sb.group(DRV, 1, isobaric=kind)


def test_the_sealed_box_that_follows_from_the_qtc():
    vb = sb.sealed_volume(DRV, qtc=0.707)
    ratio = 0.707 / DRV.qts
    assert vb == pytest.approx(DRV.vas / (ratio * ratio - 1.0))
    assert sb.sealed_fc(DRV, qtc=0.707) == pytest.approx(DRV.fs * ratio)
    assert sb.sealed_volume(DRV, 2) == pytest.approx(2.0 * vb)     # twice the air for two
    with pytest.raises(ValueError):
        sb.sealed_volume(DRV, qtc=DRV.qts)          # no box damps more than the suspension


def test_the_resonance_of_the_finished_box():
    box = sb.Design(DRV, box="sealed", alignment="manual", vb=120.0)
    net = sb.air_volume(box)["net"]
    assert sb.box_resonance(box) == pytest.approx(DRV.fs * math.sqrt(1.0 + DRV.vas / net),
                                                 rel=0.02)
    assert sb.box_resonance(box) < sb.box_resonance(SEALED)        # more air rings lower
    assert sb.box_resonance(VENTED) == pytest.approx(40.0)


def test_the_band_of_the_model_is_measured_on_the_curve_itself():
    band = sb.bandwidth(VENTED)
    assert band["level"] >= band["plateau"]
    assert band["ripple"] == pytest.approx(band["level"] - band["plateau"], abs=1e-6)
    assert band["f10"] < band["f3"]
    for drop in (3.0, 10.0):
        f = band["f3"] if drop == 3.0 else band["f10"]
        got = float(np.interp(f, band["freqs"], band["spl"]))
        assert got == pytest.approx(band["plateau"] - drop, abs=0.2)


def test_twice_the_power_is_three_decibels():
    base = sb.Design(DRV, box="vented", alignment="manual", vb=60.0, fb=40.0, filters=False)
    fr = [20.0, 40.0, 80.0]
    one = sb.response(DRV, base.with_(power=100.0), fr)
    two = sb.response(DRV, base.with_(power=200.0), fr)
    assert two["spl"] - one["spl"] == pytest.approx(10.0 * math.log10(2.0), abs=0.02)


def test_a_cabinet_on_the_floor_is_six_decibels_louder_than_free_air():
    box = sb.bandwidth(VENTED)["plateau"]
    free = sb.bandwidth(VENTED.with_(free_space=True))["plateau"]
    assert box - free == pytest.approx(20.0 * math.log10(2.0), abs=0.05)


def test_a_cabinet_that_stands_free_loses_its_low_end_to_its_own_front():
    """The edges of the front do the work of the floor, but only above the step of the front:
    down low the wave goes round the cabinet and what is left is the free field of the driver."""
    fr = np.geomspace(20.0, 20000.0, 400)
    floor = sb.response(DRV, VENTED, freqs=fr)["spl"]
    air = sb.response(DRV, VENTED.with_(free_space=True), freqs=fr)["spl"]
    free = sb.response(DRV, VENTED.with_(space="edges"), freqs=fr)["spl"]
    assert free[0] == pytest.approx(air[0], abs=1.0)
    assert free[-1] == pytest.approx(floor[-1], abs=0.5)
    assert free[0] - floor[0] == pytest.approx(-20.0 * math.log10(2.0), abs=1.0)
    assert sb.bandwidth(VENTED.with_(space="edges"))["f3"] > sb.bandwidth(VENTED)["f3"]


def test_the_step_of_a_cabinet_that_stands_free_is_the_model_of_its_front():
    """The step is not a curve fitted to the response: it is the same diffraction the module of
    the edges works out from the front of the cabinet that part 1 builds anyway."""
    fr = np.geomspace(20.0, 20000.0, 400)
    d = VENTED.with_(space="edges")
    floor = sb.response(DRV, VENTED, freqs=fr)["spl"]
    free = sb.response(DRV, d, freqs=fr)["spl"]
    front = bs.for_box(d)
    assert free - floor == pytest.approx(bs.model_db(front, fr, d.distance_used), abs=1e-9)
    step = bs.model_step(front, d.distance_used)
    rule = bs.step_frequency(front["width"], front["height"])
    assert 0.5 * rule < step < 1.5 * rule


def test_the_space_a_cabinet_stands_in_keeps_the_yes_no_it_had_before():
    assert sb.Design(DRV).space == "floor" and sb.Design(DRV).free_space is False
    assert sb.Design(DRV, free_space=True).space == "free"
    assert VENTED.with_(free_space=True).space == "free"
    standing = VENTED.with_(space="edges")
    assert standing.free_space is True
    assert sb.clamp(standing).space == "edges"
    assert sb.clamp(VENTED.with_(space="hallway")).space == "floor"
    fr = [40.0, 400.0, 4000.0]
    by_yes = sb.response(DRV, VENTED.with_(free_space=True), freqs=fr)["spl"]
    by_name = sb.response(DRV, VENTED.with_(space="free"), freqs=fr)["spl"]
    assert by_name == pytest.approx(by_yes)


def test_two_drivers_at_the_same_power_give_three_decibels_more():
    one = sb.bandwidth(VENTED)["plateau"]
    for wiring in ("parallel", "series"):
        two = sb.bandwidth(VENTED.with_(count=2, wiring=wiring))["plateau"]
        assert two - one == pytest.approx(10.0 * math.log10(2.0), abs=0.2)


def test_the_subsonic_filter_and_the_low_pass_are_butterworth():
    fr = [100.0, 200.0, 400.0]
    low = sb.Design(DRV, box="vented", alignment="manual", vb=60.0, fb=40.0, kind="bass",
                    lowpass=200.0)
    got = 20.0 * np.log10(np.abs(sb.filter_response(fr, low)))
    assert got == pytest.approx(attenuation(fr, 200.0), abs=0.05)
    high = sb.Design(DRV, box="vented", alignment="manual", vb=60.0, fb=40.0, kind="bass",
                     hipass=200.0)
    got = 20.0 * np.log10(np.abs(sb.filter_response(fr, high)))
    assert got == pytest.approx(attenuation(fr, 200.0, high_pass=True), abs=0.05)
    none = sb.Design(DRV, box="vented", alignment="manual", vb=60.0, fb=40.0, kind="bass",
                     filters=False)
    assert np.abs(sb.filter_response(fr, none)) == pytest.approx(np.ones(3), abs=1e-9)


GAIN_UP = {"kind": "gain", "gain": 6.0}


def test_a_dsp_chain_sits_in_front_of_the_amplifier():
    fr = [25.0, 63.0, 160.0, 400.0]
    flat = VENTED.with_(kind="bass", filters=False)
    loud = flat.with_(dsp=(GAIN_UP,))
    assert flat.dsp == () and loud.dsp == (GAIN_UP,)
    up = 10.0 ** (6.0 / 20.0)
    assert sb.filter_response(fr, loud) == pytest.approx(up * sb.filter_response(fr, flat),
                                                         rel=1e-12)
    a, b = sb.response(DRV, flat), sb.response(DRV, loud)
    assert b["spl"] == pytest.approx(a["spl"] + 6.0, abs=1e-9)
    assert b["filter_db"] == pytest.approx(a["filter_db"] + 6.0, abs=1e-9)
    assert b["excursion_mm"] == pytest.approx(up * a["excursion_mm"], rel=1e-9)
    # the cone travels exactly as much more, so where the cone rules the ceiling stays put;
    # where the wattage rules it rises by the gain, because the chain sits before the
    # amplifier and the wattage of the design is what it delivers before the chain
    la, lb = np.asarray(a["max_spl_limit"]), np.asarray(b["max_spl_limit"])
    cone = (la == "excursion") & (lb == "excursion")
    watt = (la == "power") & (lb == "power")
    assert cone.any() and watt.any()
    assert b["max_spl"][cone] == pytest.approx(a["max_spl"][cone], abs=1e-9)
    assert b["max_spl_w"][cone] == pytest.approx(a["max_spl_w"][cone] / up ** 2, rel=1e-9)
    assert b["max_spl"][watt] == pytest.approx(a["max_spl"][watt] + 6.0, abs=1e-9)
    # and since the cone gets further with the same wattage, it rules over a wider band
    assert (lb == "excursion").sum() > (la == "excursion").sum()
    # and the amplifier still looks at the same ohmic load: the chain changes the drive
    assert b["impedance"] == pytest.approx(a["impedance"], rel=1e-9)


def test_the_blocks_of_a_chain_are_taken_in_the_order_they_are_listed():
    fr = np.array([20.0, 50.0, 100.0, 400.0])
    flat = VENTED.with_(kind="bass", filters=False)
    shelf = {"kind": "lowshelf", "f": 100.0, "gain": -6.0}
    one = flat.with_(dsp=(shelf,))
    two = flat.with_(dsp=(shelf, GAIN_UP))
    assert sb.filter_response(fr, two) == pytest.approx(
        sb.filter_response(fr, one) * sd.responses((GAIN_UP,), fr), rel=1e-12)
    assert sb.filter_response(fr, flat.with_(dsp=(GAIN_UP, shelf))) == pytest.approx(
        sb.filter_response(fr, two), rel=1e-12)
    # a boost and a cut of the same shape cancel, and the design is back where it was
    back = flat.with_(dsp=({"kind": "peq", "f": 100.0, "gain": 6.0},
                          {"kind": "peq", "f": 100.0, "gain": -6.0}))
    assert sb.filter_response(fr, back) == pytest.approx(sb.filter_response(fr, flat),
                                                        rel=1e-9)


def test_a_linkwitz_transform_moves_a_sealed_box_down_to_its_new_pole():
    qtc, lower = sb.QTC_FLAT, 30.0
    vb, fc = sb.sealed_volume(DRV, qtc=qtc), sb.sealed_fc(DRV, qtc=qtc)
    assert lower < fc
    plain = sb.Design(DRV, box="sealed", alignment="manual", vb=vb, kind="bass",
                      filters=False)
    transform = plain.with_(dsp=({"kind": "lt", "f0": fc, "q0": qtc, "f": lower,
                                  "q": sb.QTC_FLAT},))
    for design, want in ((plain, fc), (transform, lower)):
        r = sb.response(DRV, design)
        top = float(np.max(r["spl"]))
        assert float(np.interp(top - 3.0, r["spl"], r["freqs"])) == pytest.approx(want, rel=0.05)
    # the box itself is untouched: only the signal that drives it has changed
    assert np.array_equal(r["impedance"], sb.response(DRV, plain)["impedance"])


def test_an_empty_chain_is_the_design_as_it_was():
    a = sb.response(DRV, VENTED)
    b = sb.response(DRV, VENTED.with_(dsp=()))
    for key in ("spl", "impedance", "excursion_mm", "port_ms", "filter_db", "phase_deg",
                "delay_ms", "max_spl", "max_spl_w", "current_a", "power_w", "va"):
        assert np.array_equal(a[key], b[key]), key
    assert np.array_equal(a["max_spl_limit"], b["max_spl_limit"])
    assert a["max_spl_text"] == b["max_spl_text"]


@pytest.mark.parametrize("wiring,expect", (("parallel", 0.5), ("series", 2.0)))
def test_the_lowest_impedance_is_that_of_the_voice_coil(wiring, expect):
    got = sb.min_impedance(VENTED.with_(count=2, wiring=wiring))
    assert got == pytest.approx(expect * DRV.re, rel=0.02)
    assert got > 0.0


def test_the_sensitivity_of_the_model_stays_near_the_datasheet():
    lw = KNOWN[0]
    for drv in (d for d in KNOWN if d.spl > 0.0):
        got = sb.model_sensitivity(sb.Design(drv, box="sealed", alignment="manual", vb=80.0))
        assert abs(got - drv.spl) < sb.SENS_TOL, f"{drv.name}: {got:.1f} against {drv.spl}"
    assert lw.spl > 0.0


# ------------------------------------------- how loud the box gets, and when it arrives

def flat_alignment(driver, qtc=0.707):
    """(litres, Hz) of the sealed box of `driver` whose system Q is `qtc`, as the theory gives it.

    The Q of the driver on its own comes from the same lumped parts the model works with, and
    a closed box raises it with the root of `1 + Vas / Vb`; the -3 dB point follows with `fs`.
    """
    e = sb.elements(sb.Design(driver, box="sealed", vb=20.0))
    qdr = 1.0 / ((e["ras"] + e["rae"]) * math.sqrt(e["cas"] / e["mas"]))
    vb = driver.vas / ((qtc / qdr) ** 2 - 1.0)
    return vb, driver.fs * math.sqrt(1.0 + driver.vas / vb)


def at(freqs, value):
    """the index of the frequency in `freqs` that is nearest to `value`."""
    return int(np.argmin(np.abs(np.asarray(freqs, dtype=float) - value)))


def test_the_power_a_box_may_take_is_that_of_the_drivers_or_what_the_user_sets():
    sealed = sb.Design(DRV, box="sealed", alignment="manual", vb=60.0)
    assert sb.power_ceiling(sealed) == pytest.approx(DRV.pe)
    assert sb.power_ceiling(sealed.with_(power=0.25 * DRV.pe)) == pytest.approx(0.25 * DRV.pe)
    assert sb.power_ceiling(sealed.with_(power=2.0 * DRV.pe)) == pytest.approx(DRV.pe)
    assert sb.power_ceiling(sealed.with_(count=2)) == pytest.approx(2.0 * DRV.pe)
    assert sb.power_ceiling(sb.Design(replace(DRV, pe=0.0), box="sealed", vb=60.0)) == 0.0


def test_the_loudest_a_sealed_box_gets_above_its_tuning_is_the_level_of_its_power():
    fr = np.array([25.0, 100.0, 300.0])
    sealed = sb.Design(DRV, box="sealed", alignment="manual", vb=60.0, filters=False)
    one = sb.response(DRV, sealed, fr, power=1.0)
    got = sb.max_spl(sealed, fr)
    assert str(got["limit"][2]) == "power"
    assert got["w"][2] == pytest.approx(DRV.pe)
    assert got["spl"][2] == pytest.approx(one["spl"][2] + 10.0 * math.log10(DRV.pe))
    # the maximum does not care at which wattage the curves were made
    for p in (0.1, 1.0, 1000.0):
        assert sb.response(DRV, sealed, fr, power=p)["max_spl"] == pytest.approx(got["spl"])
    # a design that is fed less than the drivers can take stops at that wattage
    fed = sb.max_spl(sealed.with_(power=100.0), fr)
    assert fed["w"][2] == pytest.approx(100.0)
    assert fed["spl"][2] == pytest.approx(got["spl"][2] - 10.0 * math.log10(DRV.pe / 100.0))
    assert np.all(fed["spl"] <= got["spl"] + 1e-9)


def test_below_its_tuning_a_sealed_box_is_held_down_by_the_cone():
    sealed = sb.Design(DRV, box="sealed", alignment="manual", vb=60.0, filters=False)
    fr = np.logspace(1.0, 2.6, 400)
    got = sb.max_spl(sealed, fr)
    one = sb.response(DRV, sealed, fr, power=1.0)
    assert str(got["limit"][at(fr, 25.0)]) == "excursion"
    for low in (10.0, 12.0, 15.0, 20.0):
        # below the tuning the cone travels twice as far for every doubling of the note
        assert got["spl"][at(fr, 2.0 * low)] - got["spl"][at(fr, low)] == pytest.approx(12.0,
                                                                                         abs=0.2)
    k = at(fr, 20.0)
    assert one["excursion_mm"][k] * math.sqrt(got["w"][k]) == pytest.approx(DRV.xmax)


def test_a_sealed_box_delays_a_transient_just_like_a_second_order_high_pass():
    vb, fc = flat_alignment(DRV)
    # the leak of the box is set out of the way, so that only the air and the cone are left
    sealed = sb.Design(DRV, box="sealed", alignment="manual", vb=vb, filters=False, ql=1e6)
    fr = np.logspace(np.log10(0.2 * fc), np.log10(8.0 * fc), 600)
    got = sb.response(DRV, sealed, fr, power=1.0)
    s = 1j * fr / fc
    h = s * s / (s * s + s / 0.707 + 1.0)
    assert got["phase_deg"] == pytest.approx(np.degrees(np.unwrap(np.angle(h))), abs=0.02)
    want = -np.gradient(np.unwrap(np.angle(h)), 2.0 * math.pi * fr) * 1000.0
    band = (fr >= 0.5 * fc) & (fr <= 4.0 * fc)
    assert got["delay_ms"][band] == pytest.approx(want[band], rel=0.02)
    assert np.all(got["delay_ms"] > 0.0) and got["delay_ms"][0] > got["delay_ms"][-1]


def test_a_narrow_port_holds_a_vented_box_down_around_the_tuning():
    vented = sb.Design(DRV, box="vented", alignment="manual", vb=60.0, fb=40.0, power=400.0,
                       port_area=800.0, filters=False)
    fr = np.logspace(np.log10(20.0), np.log10(300.0), 281)
    got = sb.max_spl(vented, fr)
    one = sb.response(DRV, vented, fr, power=1.0)
    k = int(np.argmin(got["w"]))
    assert str(got["limit"][k]) == "port"
    assert fr[k] == pytest.approx(vented.fb, rel=0.1)          # the port works hardest at fb
    assert one["port_ms"][k] * math.sqrt(got["w"][k]) == pytest.approx(sb.port_vmax(vented))
    assert got["w"][k] < DRV.pe                                # it gives up before the coil does
    assert str(got["limit"][at(fr, 200.0)]) == "power"
    # a port of the area the module advises is never the one that holds the box down
    sized = sb.max_spl(vented.with_(port_area=sb.default_port_area(vented)), fr)
    assert "port" not in {str(key) for key in sized["limit"]}
    # without an area there is nothing to hold the air down, so no port limit either
    assert "port" not in {str(key) for key in sb.max_spl(vented.with_(port_area=0.0), fr)["limit"]}


def test_the_sentence_of_the_maximum_spl_says_which_limit_rules_where():
    sealed = sb.Design(DRV, box="sealed", alignment="manual", vb=20.0, filters=False)
    text = sb.max_spl(sealed)["text"]
    both = re.match(r"^excursion below ([\d.,]+) Hz, power above ([\d.,]+) Hz$", text)
    assert both is not None, text
    assert float(both.group(1).replace(",", ".")) == pytest.approx(
        float(both.group(2).replace(",", ".")), abs=0.2)
    assert sb.max_spl(sealed.with_(power=2.0 * DRV.pe), [100.0])["text"] == \
        "power over the whole band"
    bare = sb.Design(replace(DRV, xmax=0.0, pe=0.0), box="sealed", alignment="manual", vb=40.0)
    none = sb.max_spl(bare, [30.0, 100.0])
    assert none["text"] == "no limit is known for this driver"
    assert none["spl"] == pytest.approx(sb.response(bare.driver, bare, [30.0, 100.0])["spl"])
    assert none["w"] == pytest.approx(np.ones(2))


def test_one_frequency_alone_gives_a_phase_but_no_delay():
    got = sb.response(DRV, sb.Design(DRV, box="sealed", alignment="manual", vb=20.0), [100.0])
    assert np.isfinite(got["phase_deg"]).all() and abs(got["phase_deg"][0]) <= 180.0
    assert got["delay_ms"] == pytest.approx(np.zeros(1))
    assert np.isfinite(got["max_spl"]).all()


def test_a_ceiling_follows_the_limit_that_needs_the_least_drive():
    f = np.array([20.0, 40.0, 80.0, 160.0])
    out = sb.spl_ceiling(f, np.full(f.shape, 100.0),
                         [("mouth", np.array([6.0, 3.0, 1.5, 0.75]), 12.0, 1.0),
                          ("throat", np.array([1.0, 2.0, 4.0, 8.0]), 25.0, 1.0),
                          ("power", np.full(f.shape, 100.0), 1000.0, 2.0)])
    # what follows the pressure asks for the drive itself, a wattage only for its square root
    assert out["max_spl"] == pytest.approx([100.0 + 20.0 * math.log10(2.0), 110.0, 110.0,
                                            100.0 + 20.0 * math.log10(25.0 / 8.0)])
    assert out["max_spl_gain"] == pytest.approx([4.0, 10.0, 10.0, (25.0 / 8.0) ** 2])
    assert [str(k) for k in out["max_spl_limit"]] == ["mouth", "power", "power", "throat"]
    assert out["max_spl_text"] == ("mouth velocity below 40.0 Hz, power between 40.0 and "
                                  "160.0 Hz, throat velocity above 160.0 Hz")


def test_a_limit_that_rules_only_a_short_stretch_is_not_named():
    f = np.logspace(math.log10(20.0), math.log10(2000.0), 25)      # a third of an octave apart
    keys = ["power"] * f.size
    keys[9] = "excursion"                                           # one point: a hiccup
    assert sb.max_spl_text(keys, f) == "power over the whole band"
    keys[10:13] = ["excursion"] * 3                                 # now it is a band
    parts = sb.max_spl_text(keys, f).split(", ")
    assert len(parts) == 3
    assert parts[0].startswith("power below ")
    assert parts[1].startswith("excursion between ")
    assert parts[2].startswith("power above ")


# ---------------------------------------------------------------------- the port

def test_the_port_area_is_the_one_that_keeps_the_air_under_the_chuffing_limit():
    area = sb.default_port_area(VENTED)
    sized = VENTED.with_(port_area=area)
    speed = math.sqrt(2.0) * sb.port_flow_peak(sized) / (area * 1e-6)  # m3/s through mm2
    assert speed == pytest.approx(0.8 * sb.port_vmax(VENTED), rel=0.02)
    assert sb.default_port_area(sb.clamp(VENTED.with_(port_count=2))) == pytest.approx(
        0.5 * area)
    assert sb.port_flow_peak(VENTED.with_(port_area=0.5 * area)) == pytest.approx(
        sb.port_flow_peak(sized))


@pytest.mark.parametrize("kind", sorted(sb.PORT_KINDS))
def test_the_mouth_of_every_port_kind_has_the_area_of_the_port(kind):
    d = sb.clamp(VENTED.with_(port_kind=kind))
    port = sb.port_of(d)
    m = sb.port_mouth(d, port)
    assert m["area"] == pytest.approx(port["area"])
    assert m["count"] == port["count"] == sb.PORT_KINDS[kind]["count"][0]
    if kind == "round":
        assert m["width"] == pytest.approx(m["height"])
        assert math.pi / 4.0 * m["width"] ** 2 == pytest.approx(m["area"])
    elif kind == "slot":
        assert m["width"] * m["height"] == pytest.approx(m["area"])
        assert m["width"] > m["height"]                      # it lies on its side
        assert m["height"] <= sb.SLOT_MAX + 1e-9
    else:
        assert m["corners"] and m["width"] == pytest.approx(m["height"])
        assert 0.5 * m["width"] ** 2 == pytest.approx(m["area"])   # a right triangle


@pytest.mark.parametrize("kind,side", (("round", "bottom"), ("corners", "side"),
                                       ("slot", "bottom"), ("slot", "side")))
def test_the_mouth_of_every_port_is_cut_in_the_baffle(kind, side):
    assert sb.port_mouth(VENTED.with_(port_kind=kind, port_side=side))["panel"] == "front"


def test_the_port_takes_room_out_of_the_air_of_the_box():
    assert sb.port_volume(SEALED) == 0.0
    volume = sb.port_volume(VENTED)
    assert volume > 0.0
    m = sb.port_mouth(VENTED, sb.port_of(VENTED))
    assert volume == pytest.approx(m["outer"] * m["count"] * sb.port_of(VENTED)["lphys"] * 1e-6)
    assert sb.port_volume(VENTED.with_(fb=30.0)) > volume       # a longer tube for a lower C


def test_a_port_that_does_not_fit_in_the_box_is_reported():
    assert sb.port_fits(VENTED)
    assert not sb.port_fits(VENTED.with_(vb=15.0, fb=18.0))
    small = VENTED.with_(vb=15.0, fb=18.0)
    assert sb.cabinet(small)["port_layout"] == "refused"
    assert len(sb.warnings(small)) >= 2


def test_the_air_speed_of_a_port_that_is_too_small_is_reported():
    small = VENTED.with_(port_area=600.0)
    assert len(sb.port_warnings(small)) > len(sb.port_warnings(VENTED))
    assert sb.warnings(small)


# -------------------------------------------------------------------- the cabinet

def test_the_cabinet_holds_at_least_the_air_the_alignment_asked_for():
    for d in (SEALED, VENTED, VENTED.with_(count=4), VENTED.with_(port_kind="corners")):
        air = sb.air_volume(d)
        assert air["net"] >= air["target"] - 0.5
        assert air["net"] == pytest.approx(air["gross"] - air["driver"] - air["coupling"]
                                           - air["plate"] - air["port"] - air["bracing"]
                                           - air["braces"])
        assert air["driver"] == pytest.approx(d.cones * sb.driver_displacement(DRV))
        assert air["gross"] > air["net"] > 0.0


def test_the_lock_shape_keeps_the_measures_the_user_filled_in():
    cab = sb.cabinet(SEALED.with_(shape="lock", lock_width=400.0, lock_height=900.0))
    bw, bd, bh = cab["inner"]
    assert bh >= 900.0 and bw >= 400.0
    assert cab["design"].shape == "lock"
    air = sb.air_volume(SEALED.with_(shape="lock", lock_width=400.0, lock_height=900.0))
    assert air["net"] > 0.0


def test_the_lock_shape_scales_the_depth_so_the_air_remains_available():
    small = sb.Design(DRV, box="vented", alignment="manual", vb=400.0, fb=40.0,
                      shape="lock", lock_width=420.0, lock_height=430.0)
    air = sb.air_volume(small)
    assert air["net"] >= air["target"] - 0.5


def test_the_depth_is_never_less_than_the_magnet_of_the_driver():
    thin = sb.cabinet(sb.Design(DRV, box="sealed", alignment="manual", vb=8.0))
    assert thin["inner"][1] >= DRV.depth
    assert thin["air"]["net"] > 0.0


def test_the_shape_of_a_plain_cabinet_follows_the_golden_ratio():
    for d in (SEALED, VENTED.with_(fb=80.0)):
        bw, bd, bh = sb.cabinet(d)["inner"]
        assert bh == pytest.approx(bw * sb.GOLDEN, rel=0.01)      # the front is a golden one
        gross = sb.air_volume(d)["gross"] * 1e6
        assert bw * bd * bh == pytest.approx(gross, rel=0.02)     # the depth is what is left
        assert bd <= bh                                 # and never deeper than the box is high


def test_a_box_that_cannot_be_golden_is_kept_as_small_as_the_driver_allows():
    d = sb.Design(DRV, box="sealed", alignment="flat", power=100.0)   # a 15" in few litres
    cab = sb.cabinet(d)
    air, need = cab["air"], cab["layout"]["need"]
    bw, bd, bh = cab["inner"]
    want = (air["target"] + air["driver"]) * 1e6          # what the alignment asked for
    smallest = need[0] * need[1] * (DRV.depth + sb.DRIVER_CLEAR)
    assert want < smallest                                # is less than the driver needs
    assert bw * bd * bh == pytest.approx(max(want, smallest), rel=0.02)
    assert bh < bw * sb.GOLDEN                            # so golden gives way to the driver
    assert any("instead of" in s for s in sb.warnings(d))  # and that is said out loud


def test_a_cabinet_is_made_deeper_when_the_duct_does_not_fit_straight():
    d = VENTED.with_(port_kind="corners", fb=46.0)  # a long duct that cannot turn in it
    cab = sb.cabinet(d)
    bw, bd, bh = cab["inner"]
    assert cab["port_layout"] == "deeper"
    assert cab["port_legs"][1] == 0.0                 # the duct runs straight ...
    assert cab["port"]["lphys"] <= bd - sb.PORT_BACK + 1e-6      # all of it, with room at the
    assert sb._duct_length(cab) == pytest.approx(cab["port"]["lphys"], abs=1.0)   # end of it
    assert bd <= bh
    assert cab["air"]["net"] > cab["air"]["target"]   # the same air costs a deeper box
    assert cab["air"]["net"] <= cab["air"]["target"] * (1.0 + sb.VOLUME_DEEP) + 0.5
    # but not more: a deeper cabinet takes its room out of the front, see `_port_fit`


def test_a_duct_that_does_not_fit_is_refused_and_never_drawn_cut_off():
    d = VENTED.with_(vb=15.0, fb=18.0)                # a tiny box for a huge duct
    cab = sb.cabinet(d)
    assert cab["port_layout"] == "refused"
    assert cab["port_legs"] == (0.0, 0.0)
    assert cab["port_room"] < cab["port"]["lphys"]
    assert sb.port_panels(d, cab) == [] and sb.port_solids(d, cab) == []
    assert cab["air"]["port"] == 0.0                  # so it takes nothing of the air
    items = sb.design_panels(d)
    assert [it["name"] for it in items] == list(sb.PANELS)       # nothing extra is cut
    front = [it for it in items if it["name"] == "front"][0]
    assert len(front["holes"]) == 1 + DRV.bolts       # and no mouth either
    assert any("can hold at most" in s for s in sb.warnings(d))


def test_a_duct_that_would_blow_the_cabinet_up_is_refused():
    d = VENTED.with_(vb=8.0, fb=45.0)                  # a long duct in a small box
    cab = sb.cabinet(d)
    assert cab["port_layout"] == "refused"             # the deeper box it needs is far too
    assert cab["inner"][1] < cab["port"]["lphys"] + sb.PORT_BACK   # big for this alignment
    assert cab["air"]["net"] < 40.0                    # so the box stays what it was
    assert sb.port_panels(d, cab) == [] and sb.port_solids(d, cab) == []
    assert any("can hold at most" in s for s in sb.warnings(d))


@pytest.mark.parametrize("kind", sorted(sb.PORT_KINDS))
@pytest.mark.parametrize("fb", (30.0, 36.0, 40.0, 46.0, 60.0))
def test_a_cabinet_made_deeper_for_a_duct_keeps_the_air_of_the_alignment(kind, fb):
    air = sb.cabinet(VENTED.with_(port_kind=kind, fb=fb))["air"]
    assert air["net"] >= air["target"] - 0.5
    assert air["net"] <= air["target"] * (1.0 + sb.VOLUME_DEEP) + 0.5


def test_a_refused_duct_takes_no_room_out_of_the_cabinet():
    for d in (VENTED, VENTED.with_(port_kind="corners"), VENTED.with_(vb=15.0, fb=18.0),
              VENTED.with_(vb=8.0, fb=45.0)):
        cab = sb.cabinet(d)
        assert cab["port_layout"] == "refused", d.port_kind
        air = cab["air"]
        assert air["port"] == 0.0
        want = (air["target"] + air["driver"] + air["bracing"]) * 1e6
        need = cab["layout"]["need"]
        front = need[0] * need[1] * (d.driver.depth + sb.DRIVER_CLEAR)
        # the box is the one this design would have had with no duct in it, or the smallest box
        # the driver and its holes fit in: a duct is never paid for with air, see `_port_fit`
        assert air["gross"] * 1e6 <= max(want, front) * 1.03, d.port_kind
        assert air["net"] >= air["target"] - 0.5


def test_a_refused_duct_is_said_once_and_never_blamed_on_its_joints():
    said = sb.warnings(VENTED.with_(joints="fingers"))
    once = [s for s in said if "mm long" in s]
    assert len(once) == 1
    assert "can hold at most" in once[0]
    assert "butt joints" not in " ".join(said)         # nothing is cut, so nothing chuffs
    assert "make the port bigger or add one" not in once[0]


def test_the_advice_of_a_refused_duct_offers_ports_that_fit():
    assert sb.cabinet(VENTED)["port_layout"] == "refused"
    opts = sb.port_options(VENTED)
    assert opts
    for o in opts:
        assert sb.cabinet(o["design"])["port_layout"] != "refused", o["kind"]
        assert o["velocity"] <= sb.PORT_VMAX + 0.05    # a port that chuffs is no advice
        assert ("folds up" in o["text"]) == (o["layout"] == "folded"), o["text"]
        assert "folds" not in o["text"] or o["kind"] == "slot", o["text"]
    tune = [o for o in opts if o["tune"]]
    assert len(tune) == 1 and VENTED.fb < tune[0]["fb"] <= sb.TUNE_MAX
    assert sb.cabinet(tune[0]["design"])["port_layout"] != "refused"


@pytest.mark.parametrize("kind,count", (("slot", 1), ("round", 1), ("round", 2),
                                        ("corners", 4)))
def test_the_compact_alignment_of_a_big_sub_builds_its_port(kind, count):
    """A user report (30 Nov 2026): the PA460-8 in a vented box of the compact alignment came
    out as a closed box, whatever the port. The search only estimates the room a port gets,
    and tuned the 112 litres to 17.6 Hz with a port of a metre that the cabinet then left out.
    The alignment now tunes up to where the cabinet builds the duct."""
    drv = next(x for x in KNOWN if x.name == "PA460-8")
    d = sb.align(sb.Design(drv, box="vented", alignment="compact", port_kind=kind,
                           port_count=count))
    cab = sb.cabinet(d)
    assert cab["port_layout"] != "refused", (d.fb, cab["port"]["lphys"])
    front = [it for it in sb.design_panels(d) if it["name"] == "front"][0]
    assert any("port" in s for s in [front["note"]]), "the baffle carries the mouth"
    assert d.fb <= max(1.5 * 17.6, 1.6 * drv.fs) + 0.5


def test_a_port_is_only_tuned_up_so_far_and_then_the_advice_has_its_word():
    drv = next(x for x in KNOWN if x.name == "12PS100")
    flat = sb.align(sb.Design(drv, box="vented", alignment="flat", port_kind="round"))
    assert flat.fb == sb.align(sb.Design(drv, box="vented", alignment="flat",
                                        port_kind="slot")).fb, "flat stays flat"
    cab = sb.cabinet(flat)
    if cab["port_layout"] == "refused":
        said = [s for s in sb.warnings(flat) if "nothing of it is built" in s]
        assert said and ": or " not in said[0], "the advice never begins with \"or\""


def test_a_duct_that_is_built_here_asks_for_nothing():
    assert sb.port_options(SEALED) == []               # a sealed box has no duct to fit
    for d in (SLOT, VENTED.with_(fb=44.0), VENTED.with_(fb=80.0)):
        assert sb.cabinet(d)["port_layout"] != "refused"
        assert not any("can hold at most" in s for s in sb.warnings(d))


def test_a_design_that_is_not_filled_in_yet_has_no_options():
    for d in (VENTED.with_(fb=0.0), VENTED.with_(vb=0.0, fb=0.0), SEALED):
        assert sb.port_options(d) == []


def test_advice_that_has_nothing_to_offer_says_so(monkeypatch):
    monkeypatch.setattr(sb, "port_options", lambda d: [])
    said = [s for s in sb.warnings(VENTED) if "mm long" in s]
    assert len(said) == 1
    assert "nothing fits here" in said[0]


def test_the_bracing_takes_its_percentage_of_the_box():
    air = sb.air_volume(SEALED.with_(extra=20.0))
    assert air["bracing"] == pytest.approx(0.2 * air["gross"], rel=1e-6)
    assert air["net"] < sb.air_volume(SEALED)["gross"]
    assert sb.air_volume(SEALED)["bracing"] == 0.0


def test_the_same_design_keeps_the_cabinet_it_once_had():
    assert sb.cabinet(SEALED) is sb.cabinet(SEALED)
    assert sb.cabinet(SEALED) is not sb.cabinet(SEALED.with_(thickness=25.0))
    assert sb.cabinet(SEALED) is sb.cabinet(SEALED.with_(dsp=(GAIN_UP,)))
    assert sb.cabinet(SEALED)["inner"] != sb.cabinet(SEALED.with_(vb=300.0))["inner"]


def test_the_built_design_is_the_box_you_actually_build():
    flat = sb.Design(DRV, box="vented", alignment="flat")
    built = sb.built_design(flat)
    assert built.vb == pytest.approx(round(sb.air_volume(flat)["net"], 3))
    assert built.fb > 0.0 and built.vb > 0.0
    assert built.driver is DRV
    assert sb.box_resonance(built) == pytest.approx(built.fb)


# ------------------------------------------------------- the drivers on the baffle

@pytest.mark.parametrize("n,want", ((1, (1, 1)), (2, (2, 1)), (3, (2, 2)), (4, (2, 2)),
                                    (5, (3, 2)), (6, (3, 2)), (7, (3, 3)), (8, (3, 3))))
def test_the_drivers_stand_in_a_grid_as_square_as_it_gets(n, want):
    cols, rows = sb._grid(n)
    assert (cols, rows) == want
    assert cols * rows >= n and (cols - 1) * rows < n


def test_the_baffle_grows_with_the_drivers_and_with_the_port():
    od = DRV.frame
    margin = sb.BAFFLE_MARGIN
    one = sb.driver_layout(SEALED)["need"]
    four = sb.driver_layout(SEALED.with_(count=4))["need"]
    assert one == pytest.approx((od + 2 * margin,) * 2)
    assert four[0] > one[0] and four[1] > one[1]
    slot = sb.driver_layout(VENTED.with_(port_kind="slot"), inner=(600.0, 300.0, 600.0))
    assert slot["need"][1] == pytest.approx(one[1] + 2.0 * margin + slot["mouth"][1])
    assert slot["need"][0] == pytest.approx(one[0])           # it runs over the full width
    round_port = sb.driver_layout(VENTED)["need"]
    m = sb.port_mouth(VENTED)
    dia = max(m["hole"], m["height"])          # the hole is the tube with its wall
    assert round_port[1] == pytest.approx(one[1] + 2.0 * margin + dia)
    corners = sb.driver_layout(VENTED.with_(port_kind="corners"))
    leg = corners["mouth"][1]
    assert corners["corners"]
    assert corners["need"][0] == pytest.approx(one[0])
    assert corners["need"][1] == pytest.approx(one[1] + 2.0 * leg)   # in the margin band


def test_the_drivers_stay_in_the_middle_of_a_baffle_that_is_bigger_than_they_need():
    lay = sb.driver_layout(VENTED.with_(count=4), 1200.0, 1400.0)
    xs = [p[0] for p in lay["drivers"]]
    ys = [p[1] for p in lay["drivers"]]
    od = lay["od"]
    assert min(xs) - 0.5 * od == pytest.approx(1200.0 - max(xs) - 0.5 * od, abs=1e-6)
    assert max(ys) + 0.5 * od <= 1400.0 - sb.BAFFLE_MARGIN + 1e-6
    assert len(lay["drivers"]) == 4 and len(lay["port"]) == 1
    assert max(p[1] + 0.5 * lay["mouth"][1] for p in lay["port"]) < min(ys) - 0.5 * od


def test_without_a_baffle_the_layout_only_knows_what_it_needs():
    lay = sb.driver_layout(SEALED)
    assert lay["drivers"] == [] and lay["port"] == []
    assert lay["grid"] == (1, 1) and lay["od"] == DRV.frame


# ------------------------------------------------------------- the panels and holes

@pytest.mark.parametrize("d", (
    pytest.param(SEALED, id="sealed"),
    pytest.param(VENTED, id="round"),
    pytest.param(VENTED.with_(port_kind="slot"), id="slot-bottom"),
    pytest.param(VENTED.with_(port_kind="slot", port_side="side"), id="slot-side"),
    pytest.param(VENTED.with_(port_kind="corners"), id="corners"),
    pytest.param(VENTED.with_(count=4), id="four-drivers"),
    pytest.param(VENTED.with_(thickness=sb.THICKNESS_MAX), id="thick-walls"),
))
def test_every_hole_stays_inside_the_flat_of_its_own_panel(d):
    cab = sb.cabinet(d)
    for it in sb.design_panels(d):
        if it["name"] not in sb.PANELS:
            continue                                    # the port brings its own panels
        x0, y0, x1, y1 = flat_area(it["name"], cab)
        m = sb.BAFFLE_MARGIN
        for loop in it["holes"]:
            q = np.asarray(loop, dtype=float)
            over = min(q[:, 0].min() - x0, x1 - q[:, 0].max(),
                       q[:, 1].min() - y0, y1 - q[:, 1].max())
            if over < -1e-6:
                raise AssertionError(f"{it['name']}: a hole hangs over the panel")
            if over < 1e-6:
                # the mouth of a slot or of a corner port is cut in the corner of the
                # baffle, against the wall its duct runs on: it may touch the edge,
                # the margin around it would cut the duct away
                assert it["name"] == "front" and d.port_kind in ("slot", "corners")
                continue
            assert q[:, 0].min() >= x0 + m - 1e-6, f"{it['name']}: a hole cuts the joint"
            assert q[:, 0].max() <= x1 - m + 1e-6, f"{it['name']}: a hole cuts the joint"
            assert q[:, 1].min() >= y0 + m - 1e-6, f"{it['name']}: a hole cuts the joint"
            assert q[:, 1].max() <= y1 - m + 1e-6, f"{it['name']}: a hole cuts the joint"
        assert it["fits"], f"{it['name']} does not fit"


def test_the_front_carries_the_seat_of_every_driver_with_its_bolts():
    front = [it for it in sb.design_panels(SEALED.with_(count=2)) if it["name"] == "front"][0]
    assert len(front["holes"]) == 2 * (1 + DRV.bolts)
    assert front["note"]
    holes = [it for it in sb.design_panels(SEALED) if it["name"] == "front"][0]["holes"]
    assert len(holes) == 1 + DRV.bolts
    q = np.asarray(holes[0], dtype=float)
    seat_d = float((q.max(axis=0) - q.min(axis=0)).max())
    center = 0.5 * (q.min(axis=0) + q.max(axis=0))
    assert seat_d == pytest.approx(DRV.cutout + sb.CUT_CLEAR, rel=1e-3)
    for loop in holes[1:]:
        b = np.asarray(loop, dtype=float)
        bolt_d = float((b.max(axis=0) - b.min(axis=0)).max())
        bolt_c = 0.5 * (b.min(axis=0) + b.max(axis=0))
        assert bolt_d == pytest.approx(DRV.bolt_d + sb.BOLT_CLEAR, rel=1e-3)
        assert np.linalg.norm(bolt_c - center) == pytest.approx(0.5 * DRV.bolt_circle,
                                                                 rel=1e-3)


def test_a_driver_without_a_bolt_circle_only_gets_its_seat():
    plain = Driver(name="Lijm", fs=35.0, qts=0.35, vas=45.0, sd=800.0, xmax=6.0, re=6.0,
                   cutout=383.0, frame=395.0, depth=150.0, bolts=0, bolt_circle=0.0)
    front = [it for it in sb.design_panels(sb.Design(plain, box="sealed",
                                                     alignment="manual", vb=60.0))
             if it["name"] == "front"][0]
    assert len(front["holes"]) == 1


def test_the_back_carries_the_terminal_plate_and_nothing_else():
    back = [it for it in sb.design_panels(VENTED) if it["name"] == "back"][0]
    assert len(back["holes"]) == 1
    assert back["note"]
    q = np.asarray(back["holes"][0], dtype=float)
    assert q[:, 0].min() > 0.0 and q[:, 1].min() > 0.0
    none = [it for it in sb.design_panels(VENTED.with_(terminal=0.0))
            if it["name"] == "back"][0]
    assert none["holes"] == [] and none["note"] == ""


def test_a_hole_that_does_not_fit_is_reported_with_the_name_of_its_panel():
    big = sb.panel_holes(VENTED.with_(fb=44.0, terminal=1200.0))
    assert not big["back"]["fits"]
    assert all(v["fits"] for k, v in big.items() if k != "back")
    said = sb.warnings(VENTED.with_(fb=44.0, terminal=1200.0))   # a duct the box can hold
    assert len(said) == 1
    assert str(boxgen.PANEL_LABELS["back"]) in said[0]
    # the baffle grows with the port, so even a huge mouth finds room on it
    assert sb.panel_holes(VENTED.with_(port_kind="slot",
                                      port_area=400000.0))["front"]["fits"]


def test_a_slot_is_cut_in_the_baffle_and_closed_by_a_shelf_behind_it():
    d = sb.clamp(VENTED.with_(port_kind="slot"))
    cab = sb.cabinet(d)
    bw, bd, bh = cab["inner"]
    m = sb.port_mouth(d, cab["port"], (bw, bd, bh))
    items = {it["name"]: it for it in sb.design_panels(d)}
    mouth = [h for h in items["front"]["holes"] if len(np.asarray(h)) == 4]
    assert len(mouth) == 1 and items["front"]["note"]
    q = np.asarray(mouth[0], dtype=float)
    assert q[:, 0].min() == pytest.approx(0.0) and q[:, 0].max() == pytest.approx(bw)
    assert q[:, 1].min() == pytest.approx(0.0)               # against the bottom edge
    assert q[:, 1].max() == pytest.approx(m["narrow"])
    assert m["width"] * m["narrow"] == pytest.approx(m["area"])
    assert not items["bottom"]["holes"] and not items["left"]["holes"]
    shelf = items[str(sb.tr("Port shelf"))]
    pts = np.asarray(shelf["panel"].points, dtype=float)
    off = shelf["panel"].matrix()[:3, 3]
    assert float(pts[:, 0].max()) == pytest.approx(bw)        # as wide as the opening
    assert float(pts[:, 1].max()) == pytest.approx(sb._duct_length(cab))
    assert float(off[2]) == pytest.approx(cab["thickness"] + m["narrow"])


def test_a_slot_along_a_side_stands_up_the_baffle_and_on_the_side_wall():
    d = sb.clamp(VENTED.with_(port_kind="slot", port_side="side"))
    cab = sb.cabinet(d)
    bw, bd, bh = cab["inner"]
    m = sb.port_mouth(d, cab["port"], (bw, bd, bh))
    front = [it for it in sb.design_panels(d) if it["name"] == "front"][0]
    mouth = np.asarray([h for h in front["holes"] if len(np.asarray(h)) == 4][0],
                       dtype=float)
    assert mouth[:, 1].min() == pytest.approx(0.0)
    assert mouth[:, 1].max() == pytest.approx(bh)             # the full height
    assert mouth[:, 0].max() - mouth[:, 0].min() == pytest.approx(m["narrow"])
    assert m["side"] == "side"
    shelf = [it for it in sb.design_panels(d)
             if it["name"] == str(sb.tr("Port shelf"))][0]
    off = shelf["panel"].matrix()[:3, 3]
    assert float(off[0]) == pytest.approx(cab["thickness"] + m["narrow"])


def test_the_corner_ports_lie_in_all_four_corners_of_the_baffle():
    d = VENTED.with_(port_kind="corners", fb=50.0)   # short enough to be built here
    cab = sb.cabinet(d)
    bw, bd, bh = cab["inner"]
    m = sb.port_mouth(d, cab["port"], (bw, bd, bh))
    front = [it for it in sb.design_panels(d) if it["name"] == "front"][0]
    corners = [(0.0, 0.0), (bw, 0.0), (0.0, bh), (bw, bh)]
    assert len(front["holes"]) == 1 + DRV.bolts + 4
    for (cx, cy) in corners:
        near = [h for h in front["holes"]
                if np.hypot(np.asarray(h)[:, 0] - cx, np.asarray(h)[:, 1] - cy).min()
                < 2.0 * sb.BAFFLE_MARGIN]
        assert near, f"no mouth near the corner ({cx}, {cy})"
    triangles = [np.asarray(h, dtype=float) for h in front["holes"] if len(h) == 3]
    assert len(triangles) == 4
    leg = math.sqrt(2.0 * m["area"])
    for (cx, cy) in corners:
        near = [tri for tri in triangles
                if np.hypot(tri[:, 0] - cx, tri[:, 1] - cy).min() < 1e-6]
        assert len(near) == 1, f"no mouth in the corner ({cx}, {cy})"
        tri = near[0]
        assert abs(polygon_area(tri)) == pytest.approx(m["area"])
        assert tri[:, 0].min() >= -1e-6 and tri[:, 0].max() <= bw + 1e-6
        assert tri[:, 1].min() >= -1e-6 and tri[:, 1].max() <= bh + 1e-6
    assert leg == pytest.approx(m["width"])                 # four of them make the mouth


def test_a_corner_port_gets_four_panels_at_forty_five_degrees():
    d = VENTED.with_(port_kind="corners", fb=50.0)   # short enough to be built here
    cab = sb.cabinet(d)
    bw, bd, bh = cab["inner"]
    t = cab["thickness"]
    m = sb.port_mouth(d, cab["port"], (bw, bd, bh))
    panels = [it for it in sb.design_panels(d)
              if it["name"] == str(sb.tr("Corner panel"))]
    assert len(panels) == 4
    assert all("45" in str(it["note"]) for it in panels)
    leg = math.sqrt(2.0 * m["area"])
    for it in panels:
        pts = np.asarray(it["panel"].points, dtype=float)
        assert float(pts[:, 0].max()) == pytest.approx(leg * math.sqrt(2.0))
        assert float(pts[:, 1].max()) == pytest.approx(sb._duct_length(cab))
        assert it["panel"].thickness == pytest.approx(t)
        world = it["panel"].matrix()[:3, :3]
        assert abs(float(np.dot(world[:, 2], boxgen.Y))) < 1e-9   # it stands upright
        assert abs(float(np.dot(world[:, 0], boxgen.Y))) < 1e-9   # and is not tilted
    # the four panels lie against the four corners of the opening
    xs = []
    for it in panels:
        box = it["panel"].placed()
        xs.append((box[:, 0].min(), box[:, 0].max(), box[:, 2].min(), box[:, 2].max()))
    assert min(a for a, _, _, _ in xs) == pytest.approx(t)
    assert max(b for _, b, _, _ in xs) == pytest.approx(t + bw)
    assert min(c for _, _, c, _ in xs) == pytest.approx(t)
    assert max(dd for _, _, _, dd in xs) == pytest.approx(t + bh)


# ------------------------------------------------------------------ the joints

def test_a_butt_cabinet_is_six_plain_rectangles():
    plain = SEALED.with_(braces=False)              # the walls, not the braces inside them
    cab = sb.cabinet(plain)
    t = cab["thickness"]
    ow, od, oh = cab["outer"]
    items = {it["name"]: it for it in sb.design_panels(plain)}
    assert set(items) == set(sb.PANELS)
    size = {}
    for key, it in items.items():
        pts = np.asarray(it["panel"].points, dtype=float)
        size[key] = (float(pts[:, 0].max()), float(pts[:, 1].max()))
    assert size["bottom"] == pytest.approx((ow, od))          # they own the footprint
    assert size["lid"] == pytest.approx((ow, od))
    assert size["left"] == pytest.approx((od, oh - 2.0 * t))   # the sides stand between
    assert size["right"] == pytest.approx((od, oh - 2.0 * t))
    assert size["front"] == pytest.approx((ow - 2.0 * t, oh - 2.0 * t))
    assert size["back"] == pytest.approx((ow - 2.0 * t, oh - 2.0 * t))
    assert all(it["panel"].thickness == pytest.approx(t) for it in items.values())
    assert all(not it["panel"].edges for it in items.values())  # square edges, no fingers


# ------------------------------------------------------------- the window braces

def test_a_thicker_board_may_span_further_between_its_braces():
    assert sb.brace_span(18.0) == pytest.approx(sb.BRACE_SPAN)
    assert sb.brace_span(36.0) == pytest.approx(sb.BRACE_SPAN * math.sqrt(2.0))
    assert sb.brace_span(9.0) < sb.brace_span(18.0)


def _bands(d, cab):
    """(lo, hi) of every driver, round port and the terminal plate, as heights in the box."""
    bw, bd, bh = cab["inner"]
    lay = sb.driver_layout(cab["design"], bw, bh, cab["port"], cab["inner"])
    od = sb._driver_od(cab["design"].driver)
    out = [(cy - od / 2, cy + od / 2) for _cx, cy in lay["drivers"]]
    if cab["port"] is not None and cab["port"]["kind"] == "round":
        m = sb.port_mouth(cab["design"], cab["port"], cab["inner"])
        out += [(cy - m["hole"] / 2, cy + m["hole"] / 2) for _cx, cy in lay["port"]]
    plate = cab["design"].terminal
    out.append((0.25 * bh - plate / 2, 0.25 * bh + plate / 2))
    return out


@pytest.mark.parametrize("name,kind", (("18LW2400", "slot"), ("15PS100", "round"),
                                       ("12PS100", "slot"), ("B&C 15TBX100", "round")))
def test_the_braces_of_a_tall_box_stand_clear_of_drivers_ports_and_plate(name, kind):
    drv = next(x for x in KNOWN if x.name == name or f"{x.brand} {x.name}" == name)
    d = sb.align(sb.Design(drv, box="vented", alignment="flat", port_kind=kind))
    cab = sb.cabinet(d)
    bw, bd, bh = cab["inner"]
    t = cab["thickness"]
    zs = cab["braces"]
    if bh <= sb.brace_span(t):
        assert zs == []
        return
    assert zs, "a box taller than a panel may span gets braces"
    assert len(zs) <= math.floor((bh - 2 * t) / (t + sb.BRACE_CLEAR)), "they have to fit"
    for z in zs:
        assert t < z < bh - 2 * t
        for lo, hi in _bands(d, cab):
            assert z + t <= lo - sb.BRACE_CLEAR + 1e-6 or z >= hi + sb.BRACE_CLEAR - 1e-6, (z, lo, hi)
    spans = np.diff([0.0] + list(zs) + [bh])
    assert len(set(np.round(spans))) == len(spans), "no two spans alike"


def test_the_braces_are_wood_the_box_grows_round_so_the_air_stays():
    tall = next(x for x in KNOWN if x.name == "18LW2400")   # a box tall enough for braces
    d = sb.align(sb.Design(tall, box="vented", alignment="flat", port_kind="slot"))
    cab, plain = sb.cabinet(d), sb.cabinet(d.with_(braces=False))
    assert cab["braces"] and plain["braces"] == []
    air = cab["air"]
    assert air["braces"] > 0.0
    assert air["net"] == pytest.approx(plain["air"]["net"], abs=0.5)    # the same air
    assert air["gross"] > plain["air"]["gross"]                         # in a bigger box
    names = [sb.tr("Brace {n}").format(n=k + 1) for k in range(len(cab["braces"]))]
    items = [it for it in sb.design_panels(d) if it["name"] in names]
    mans = [m for it, m in zip(sb.design_panels(d), sb.cabinet_manifolds(d)) if it["name"] in names]
    assert len(items) == len(mans) == len(cab["braces"])
    assert sum(m.volume() for m in mans) * 1e-6 == pytest.approx(air["braces"], rel=0.01)
    every = sb.cabinet_manifolds(d)
    whole = mf.Manifold.batch_boolean(every, mf.OpType.Add)
    assert whole.volume() == pytest.approx(sum(m.volume() for m in every), rel=1e-6), \
        "a brace touches the walls but does not run into them"
    rim = sb.brace_rim(cab["inner"], cab["thickness"])
    hole = items[0]["holes"][0]
    bw, bd, _bh = cab["inner"]
    assert hole[:, 0].min() == pytest.approx(rim, abs=0.5) and hole[:, 0].max() == pytest.approx(bw - rim, abs=0.5)
    assert hole[:, 1].min() == pytest.approx(rim, abs=0.5) and hole[:, 1].max() == pytest.approx(bd - rim, abs=0.5)
    assert rim >= sb.BRACE_RIM


def test_a_top_and_a_short_box_get_no_braces():
    small = sb.align(sb.Design(next(x for x in KNOWN if x.name == "8PS21"), box="sealed"))
    assert sb.cabinet(small)["braces"] == []                 # its panels are short enough
    assert sb.cabinet(VENTED.with_(braces=False))["braces"] == []


# -------------------------------------------- what the amplifier has to give and do

@pytest.mark.parametrize("filters", (False, True))
def test_the_amplifier_swings_the_voltage_the_filters_leave_it(filters):
    """the current, the real power and the apparent power are `V / Z` of the cabinet, with `V`
    the full swing times what the subsonic filter and the low-pass in front of it let through."""
    built = sb.built_design(VENTED.with_(filters=filters))
    r = sb.response(DRV, built)
    z = np.asarray(r["impedance"], dtype=complex)
    v = r["current_a"] * np.abs(z)
    full = math.sqrt(built.power_used * sb.elements(built)["re_amp"])
    h = np.abs(sb.filter_response(r["freqs"], built))
    assert v == pytest.approx(full * h, rel=1e-9)
    if filters:
        f = r["freqs"]
        assert float(v[np.argmin(np.abs(f - 4 * built.lowpass_used))]) < 0.1 * full,             "two octaves above the low-pass the amplifier hardly swings"
    else:
        assert v == pytest.approx(np.full(v.shape, full), rel=1e-9)     # one swing, all tones
    assert r["power_w"] == pytest.approx(v ** 2 * np.real(1.0 / z), rel=1e-9)
    assert r["va"] == pytest.approx(v ** 2 / np.abs(z), rel=1e-9)
    assert np.all(r["power_w"] <= r["va"] + 1e-9)             # what burns is never more than


def test_the_amplifier_follows_the_power_the_user_sets():
    """four times the watts is twice the current everywhere, also in the dip."""
    built = sb.built_design(VENTED)
    a = sb.response(DRV, built)
    b = sb.response(DRV, built, power=4.0 * built.power_used)
    assert b["current_a"] == pytest.approx(2.0 * a["current_a"], rel=1e-9)
    assert b["power_w"] == pytest.approx(4.0 * a["power_w"], rel=1e-9)
    assert b["va"] == pytest.approx(4.0 * a["va"], rel=1e-9)


def test_the_epdr_of_a_resistor_is_that_resistor():
    """Merilainen's number of a load that does not move with frequency is the load itself."""
    for ohm in (4.0, 6.5, 8.0):
        assert sb.epdr(np.full(32, ohm + 0j)) == pytest.approx(ohm, rel=1e-12)
    assert sb.epdr([]) == 0.0 and sb.epdr([0.0 + 0j]) == 0.0   # nothing to burn


def _brute_epdr(z: complex) -> float:
    """Howard's definition worked out by brute force: one class-B device on a rail of 1 V drives
    `m sin x` into `z`; the peak it burns, against the `1 / 4R` a resistor R gives."""
    x = np.linspace(0.0, 2.0 * math.pi, 7201)[:, None]
    m = np.linspace(0.0, 1.0, 1001)[None, :]
    v = m * np.sin(x)
    i = (m / abs(z)) * np.sin(x - np.angle(z))          # current lags the voltage by the angle
    burn = np.where(i > 0.0, (1.0 - v) * i, 0.0)
    return 1.0 / (4.0 * float(burn.max()))


@pytest.mark.parametrize("deg", (-70.0, -45.0, -20.0, 10.0, 30.0, 45.0, 60.0, 89.0))
def test_a_reactive_load_heats_the_amplifier_as_a_smaller_resistor(deg):
    """the EPDR at a phase angle against the brute force peak of a class-B output device; at
    45 degrees it is |Z| / (2 sqrt 2), the known value."""
    z = 8.0 * np.exp(1j * math.radians(deg))
    assert sb.epdr([z]) == pytest.approx(_brute_epdr(z), rel=2e-3)
    assert sb.epdr([z]) < 8.0
    if abs(deg) == 45.0:
        assert sb.epdr([z]) == pytest.approx(8.0 / (2.0 * math.sqrt(2.0)), rel=1e-3)


def test_the_epdr_of_a_cabinet_is_the_hardest_point_of_its_impedance():
    r = sb.response(DRV, sb.built_design(VENTED))
    z = np.asarray(r["impedance"], dtype=complex)
    assert sb.epdr(VENTED) == pytest.approx(float(np.min(sb.epdr_curve(z))), rel=1e-9)
    assert 0.0 < sb.epdr(VENTED) <= sb.min_impedance(VENTED) + 1e-9,         "the phase only ever makes the load harder than its lowest modulus"


# --------------------------------------------------- the cone, the baffle and the panels

def test_the_cone_pushes_the_baffle_with_its_own_inertia():
    """`F = Mms Xpeak (2 pi f)^2`, with `Xpeak` from the volume velocity of the model."""
    built = sb.built_design(VENTED)
    e = sb.elements(built)
    got = sb.cone_force(built)
    f, force = got["freqs"], got["force_n"]
    w = 2.0 * math.pi * f
    ud = sb.loop_currents(built, f, built.power_used)[0]
    xpeak = math.sqrt(2.0) * np.abs(ud) / (w * e["sd"])
    assert force == pytest.approx(e["mms"] * xpeak * w ** 2, rel=1e-9)
    assert got["accel_ms2"] == pytest.approx(xpeak * w ** 2 / math.sqrt(2.0), rel=1e-9)
    assert got["peak_force"] == pytest.approx(float(force.max()), rel=1e-9)
    assert float(force.min()) > 0.0
    r = sb.response(DRV, built)                     # the same curve the dialog plots
    assert r["force_n"] == pytest.approx(force, rel=1e-9)
    assert r["accel_ms2"] == pytest.approx(got["accel_ms2"], rel=1e-9)


def test_four_times_the_power_pushes_the_cone_twice_as_hard():
    """the force is a force, not a wattage: it grows with the current, so with root `P`."""
    built = sb.built_design(VENTED)
    a = sb.cone_force(built)
    b = sb.cone_force(built, power=4.0 * built.power_used)
    assert b["force_n"] == pytest.approx(2.0 * a["force_n"], rel=1e-9)
    assert b["accel_ms2"] == pytest.approx(2.0 * a["accel_ms2"], rel=1e-9)
    assert b["peak_force"] > a["peak_force"] > 0.0


def test_a_panel_rings_at_the_mode_the_plate_theory_gives():
    """`f11 = (pi / 2) sqrt(D / (rho h)) (1 / a^2 + 1 / b^2)`."""
    a, b, t = 500.0, 400.0, 18.0
    mat = sb.MATERIALS["birch"]
    h = t * 1e-3
    d = mat["E"] * h ** 3 / (12.0 * (1.0 - sb.PANEL_NU ** 2))
    want = (math.pi / 2.0) * math.sqrt(d / (mat["rho"] * h)) * (
        1.0 / (a * 1e-3) ** 2 + 1.0 / (b * 1e-3) ** 2)
    got = sb.panel_f11(a, b, t)
    assert got == pytest.approx(want, rel=1e-9) and got > 0.0
    assert sb.panel_f11(a, b, t) == pytest.approx(sb.panel_f11(b, a, t), rel=1e-12)
    assert sb.panel_f11(a, b, 2.0 * t) == pytest.approx(2.0 * got, rel=1e-9)   # D over rho h
    assert sb.panel_f11(2.0 * a, b, t) < got                # a wider panel rings lower
    assert sb.panel_f11(a, b, t, "mdf") < got               # MDF is softer than birch
    assert sb.panel_f11(a, 0.0, t) == 0.0                   # and nothing at all without one
    assert sb.panel_f11(a, b, t, "ondie") == pytest.approx(got, rel=1e-12)   # unknown board


def test_a_panel_bends_as_a_plate_under_the_force_of_the_driver():
    """`0.0116 P b^2 / D` over the short side, so twice the board eight times as stiff."""
    a, b, t, p = 500.0, 400.0, 18.0, 250.0
    got = sb.panel_bend(a, b, t, p)
    d = sb.panel_stiffness(t)
    assert got == pytest.approx(sb.PANEL_POINT * p * (b * 1e-3) ** 2 / d, rel=1e-9)
    assert sb.panel_bend(a, b, 2.0 * t, p) == pytest.approx(got / 8.0, rel=1e-9)
    assert sb.panel_bend(a, b, t, 2.0 * p) == pytest.approx(2.0 * got, rel=1e-9)
    assert sb.panel_bend(a, b, t, 0.0) == 0.0 and sb.panel_bend(a, 0.0, t, p) == 0.0
    assert sb.panel_bend(a, b, t, -5.0) == 0.0


@pytest.mark.parametrize("name", ("18LW2400", "18DS115"))
def test_a_bigger_amplifier_braces_a_big_sub_more(name):
    """the cone of an 18" sub at 2000 W pushes its baffle far harder than at 100 W."""
    drv = next(x for x in KNOWN if x.name == name)
    base = dict(box="sealed", alignment="manual", vb=170.0, material="mdf", thickness=15.0)
    few = sb.cabinet(sb.Design(drv, power=100.0, **base))
    many = sb.cabinet(sb.Design(drv, power=2000.0, **base))
    assert len(many["braces"]) > len(few["braces"])
    assert sb.cone_force(sb.built_design(sb.Design(drv, power=2000.0, **base)))["peak_force"] \
        > sb.cone_force(sb.built_design(sb.Design(drv, power=100.0, **base)))["peak_force"]


@pytest.mark.parametrize("box,kind", (("sealed", "manual"), ("vented", "flat")))
def test_a_small_cabinet_keeps_the_plan_of_the_span_rule_alone(box, kind):
    """a soft 8" design at 100 W is braced no more than its height asks for."""
    small = next(x for x in KNOWN if x.name == "8PS21")
    d = sb.align(sb.Design(small, box=box, alignment=kind, power=100.0))
    cab = sb.cabinet(d)
    bh, t = cab["inner"][2], cab["thickness"]
    n_span = max(0, math.ceil(bh / sb.brace_span(t)) - 1)
    assert sb._stiff_brace_count(sb.built_design(d), cab["inner"], t, n_span) == n_span
    assert len(cab["braces"]) <= n_span


def test_the_span_rule_stays_the_minimum_of_the_brace_plan():
    """stiffening only ever adds to what the height of the box asks for."""
    for t in (15.0, 18.0, 21.0):
        for bh in (300.0, 760.0, 1088.0, 1500.0):
            for n in (0, 1, 3):
                want = sb._stiff_brace_count(VENTED, (425.0, 233.0, bh), t, n)
                assert n <= want <= sb.BRACE_MAX_COUNT
    assert sb._stiff_brace_count(VENTED, (425.0, 233.0, 760.0), 18.0, 2) >= 2
    assert sb._stiff_brace_count(VENTED, (0.0, 233.0, 760.0), 18.0, 2) == 2   # no baffle


def test_a_cabinet_that_cannot_be_measured_keeps_the_braces_of_its_height():
    """a driver without Xmax, or with data that does not add up, gives the stiffening nothing to
    work with: the span rule of the height stays, nothing is added and nothing crashes."""
    drv = next(x for x in KNOWN if x.name == "18LW2400")
    base = dict(box="sealed", alignment="manual", vb=240.0, thickness=18.0, power=2000.0)
    tall = (425.0, 233.0, 1088.0)
    plain = sb.Design(drv, **base)
    no_xmax = sb.Design(replace(drv, xmax=0.0), **base)
    assert sb._stiff_brace_count(no_xmax, tall, 18.0, 2) <= sb._stiff_brace_count(
        plain, tall, 18.0, 2), "without Xmax the bend rule has nothing to say"
    blind = sb.Design(replace(drv, sd=0.0), **base)
    with pytest.raises(ValueError):
        sb.cone_force(blind)                       # the data does not add up at all
    assert sb._stiff_brace_count(blind, tall, 18.0, 2) == 2
    assert sb._stiff_brace_count(blind, (425.0, 233.0, 0.0), 18.0, 3) == 3


def test_the_board_of_the_cabinet_is_the_board_the_bracing_is_worked_out_from():
    """a softer board is braced at least as much, and the design keeps what the user chose."""
    drv = next(x for x in KNOWN if x.name == "18LW2400")
    base = dict(box="sealed", alignment="manual", vb=240.0, thickness=18.0, power=2000.0)
    soft = sb.Design(drv, material="mdf", **base)
    stiff = sb.Design(drv, material="birch", **base)
    assert soft.material == "mdf" and stiff.material == "birch"
    assert sb.clamp(soft.with_(material="iepthout")).material == "birch"
    assert len(sb.cabinet(soft)["braces"]) >= len(sb.cabinet(stiff)["braces"])
    assert sb.panel_stiffness(18.0, "mdf") < sb.panel_stiffness(18.0, "birch")


def test_the_summary_shows_the_dip_the_force_and_the_bracing():
    plain = VENTED.with_(braces=False)
    rows = dict(sb.summary(plain))
    assert rows[sb.tr("Amplifier (EPDR)")] == sb.tr("{v} ohm minimum").format(
        v=round(sb.epdr(sb.built_design(plain)), 1))
    assert rows[sb.tr("Cone force")] == sb.tr("{v} N peak").format(
        v=round(sb.cone_force(sb.built_design(plain))["peak_force"]))
    assert sb.cabinet(plain)["braces"] == []
    assert rows[sb.tr("Bracing")] == sb.tr(
        "no window braces: the panels are short enough to stay quiet as they are")
    tall = sb.align(sb.Design(next(x for x in KNOWN if x.name == "18LW2400"),
                              box="vented", alignment="flat", port_kind="slot"))
    said = dict(sb.summary(tall))[sb.tr("Bracing")]
    assert said != rows[sb.tr("Bracing")] and "Hz" in said
    assert str(len(sb.cabinet(tall)["braces"])) in said


# ------------------------------------------------- damping and the standing waves inside

def test_the_standing_waves_of_a_box_are_half_a_wavelength_over_each_side():
    modes = sb.box_modes((500.0, 343.0, 1000.0))
    assert [round(f, 6) for f, _a in modes] == [171.5, 343.0, 500.0]
    assert modes[0][1] == sb.tr("height") and modes[-1][1] == sb.tr("depth")


def test_a_sealed_box_is_filled_and_a_vented_one_lined_on_three_walls():
    cab = sb.cabinet(SEALED)
    got = sb.damping(SEALED, cab)
    assert got["kind"] == "fill"
    assert got["litres"] == pytest.approx(sb.FILL_PART * cab["air"]["net"])
    cab = sb.cabinet(VENTED)
    got = sb.damping(VENTED, cab)
    bw, bd, bh = (v / 1000.0 for v in cab["inner"])
    assert got["kind"] == "line"
    assert got["area"] == pytest.approx(bw * bh + bw * bd + bd * bh)
    rows = dict(sb.summary(VENTED))
    assert rows[sb.tr("Damping")] == got["text"]
    f0, axis = sb.box_modes(cab["inner"])[0]
    assert rows[sb.tr("Lowest standing wave")] == sb.tr("{f} Hz over the {axis}").format(
        f=round(f0), axis=axis)


def test_a_standing_wave_the_low_pass_lets_out_is_named():
    """The warning follows the way out of the note: the port of a vented box and the cone of a
    sealed one, and the low-pass decides how far up it still reaches."""
    tall = next(x for x in KNOWN if x.name == "18LW2400")
    d = sb.align(sb.Design(tall, box="vented", alignment="flat", port_kind="slot"))
    f0, _axis = sb.box_modes(sb.cabinet(d)["inner"])[0]
    said = lambda lp: [s for s in sb.warnings(d.with_(lowpass=lp))  # noqa: E731
                       if "rings at" in s and "over the" in s]
    near, far = f0 / (0.9 * sb.MODE_LOWPASS), f0 / (1.1 * sb.MODE_LOWPASS)
    assert said(near), "close above the low-pass: out through the port"
    assert sb.tr("the mouth of the box") in said(near)[0]
    assert not said(far), "further above it: cut by the filter"
    # a sealed box has no port, but its cone is a way out of its own
    for box in ("sealed", "passive"):
        cand = d.with_(box=box)
        cab = sb.cabinet(cand)
        heard = sm.coupling(cab, sm.lowest(cab["inner"], cand.c))["heard"]
        got = [s for s in sb.warnings(cand.with_(lowpass=near)) if "rings at" in s]
        assert bool(got) == (heard >= sm.HEARD_MODE)
    # and where a sealed box really does ring with its lowest note, the cone is named as the way
    # out: a deep box of 450 mm wide panels rings over its depth, and its cone lies against the
    # front wall
    deep = sb.Design(tall, box="sealed", alignment="manual", vb=190.0, shape="lock",
                     lock_width=450.0, lock_height=450.0).with_(lowpass=sb.LOWPASS_MAX)
    got = [s for s in sb.warnings(deep) if "rings at" in s and "over the" in s]
    assert got, "the cone of a sealed box is a way out of its own"
    assert sb.tr("the cone of the driver itself") in got[0]


def test_the_butt_panels_close_the_box_and_do_not_overlap():
    plain = SEALED.with_(braces=False)              # the shell of the six walls alone
    cab = sb.cabinet(plain)
    mans = sb.cabinet_manifolds(plain)
    whole = mf.Manifold.batch_boolean(mans, mf.OpType.Add)
    assert whole.volume() == pytest.approx(sum(m.volume() for m in mans), rel=1e-9)
    v = np.array([[p[0], p[1], p[2]] for p in whole.to_mesh().vert_properties])
    assert v.min(axis=0) == pytest.approx(np.zeros(3), abs=1e-6)
    assert v.max(axis=0) == pytest.approx(cab["outer"], abs=1e-6)
    inner = np.prod(cab["inner"])
    shell = float(np.prod(cab["outer"])) - inner
    seat = math.pi / 4.0 * (DRV.cutout + sb.CUT_CLEAR) ** 2 * cab["thickness"]
    assert whole.volume() == pytest.approx(shell - seat, rel=0.02)


@pytest.mark.parametrize("d", (
    pytest.param(SEALED, id="sealed"),
    pytest.param(VENTED, id="round"),
    pytest.param(VENTED.with_(port_kind="slot"), id="slot"),
    pytest.param(VENTED.with_(port_kind="corners"), id="corners"),
    pytest.param(VENTED.with_(count=4), id="four-drivers"),
))
def test_the_butt_box_is_the_size_of_the_cabinet_for_every_port(d):
    cab = sb.cabinet(d)
    whole = mf.Manifold.batch_boolean(sb.cabinet_manifolds(d), mf.OpType.Add)
    v = np.array([[p[0], p[1], p[2]] for p in whole.to_mesh().vert_properties])
    assert v.min(axis=0) == pytest.approx(np.zeros(3), abs=1e-6)
    assert v.max(axis=0) == pytest.approx(cab["outer"], abs=1e-6)


def test_a_finger_jointed_cabinet_is_the_box_of_boxgen():
    d = SEALED.with_(joints="fingers", braces=False)
    cab = sb.cabinet(d)
    items = sb.design_panels(d)
    assert [it["name"] for it in items] == list(sb.PANELS)
    assert all(it["fits"] for it in items)
    assert cab["outer"] == sb.cabinet(SEALED.with_(braces=False))["outer"]   # other joints
    bottom = [it for it in items if it["name"] == "bottom"][0]
    pts = np.asarray(bottom["panel"].points, dtype=float)
    x0, y0, x1, y1 = sb._inner_rect("bottom", *cab["inner"], cab["thickness"], "fingers")
    assert float(pts[:, 0].max()) == pytest.approx(x1 + cab["thickness"])
    assert (x0, y0) > (0.0, 0.0)                               # the flat lies within
    assert bottom["panel"].edges                                # boxgen knows its joints


def test_a_port_against_the_edge_of_the_baffle_asks_for_butt_joints():
    for kind in ("slot", "corners"):
        said = sb.warnings(VENTED.with_(fb=46.0, joints="fingers", port_kind=kind))
        assert any("butt joints" in s for s in said), kind
        assert not any("butt joints" in s
                       for s in sb.warnings(VENTED.with_(fb=46.0, port_kind=kind)))
    assert not any("butt joints" in s for s in sb.warnings(
        VENTED.with_(fb=44.0, joints="fingers", port_kind="round")))


def test_a_joint_the_program_does_not_know_becomes_the_simple_one():
    assert list(sb.JOINTS) == ["butt", "fingers"]
    assert sb.clamp(SEALED.with_(joints="dovetail")).joints == "butt"
    assert sb.clamp(SEALED.with_(joints="")).joints == "butt"
    assert sb.clamp(SEALED.with_(joints="fingers")).joints == "fingers"
    assert sb.JOINT_LABELS["butt"] and sb.JOINT_LABELS["fingers"]


# ------------------------------------------------------------------- the air in the model

def box_solid(cab):
    """the inside of the cabinet as one solid, in the space of the model."""
    bw, bd, bh = cab["inner"]
    t = cab["thickness"]
    cs = mf.CrossSection([np.ascontiguousarray(
        np.array([[0.0, 0.0], [bw, 0.0], [bw, bh], [0.0, bh]], dtype=float))],
        mf.FillRule.NonZero)
    M = np.eye(4, dtype=float)
    M[:3, :3] = np.column_stack([boxgen.X, boxgen.Z, boxgen.Y])
    M[:3, 3] = (t, t, t)
    return cs.extrude(bd).transform(np.ascontiguousarray(M[:3], dtype=np.float64))


#: a high tuning, so that the tube of a round port is short, and a slot that is still big
TIGHT = VENTED.with_(fb=80.0)
SLOT = VENTED.with_(fb=44.0, port_kind="slot")
#: a slot with a low tuning: its duct is longer than the box is deep and folds back
FOLDED = VENTED.with_(fb=30.0, port_kind="slot")


@pytest.mark.parametrize("d", (
    pytest.param(SEALED, id="sealed"),
    pytest.param(TIGHT, id="round"),
    pytest.param(SLOT, id="slot-bottom"),
    pytest.param(SLOT.with_(port_side="side"), id="slot-side"),
    pytest.param(TIGHT.with_(port_kind="corners"), id="corners"),
    pytest.param(FOLDED, id="slot-folded"),
    pytest.param(VENTED.with_(port_kind="corners", fb=46.0), id="deeper"),
    pytest.param(SEALED.with_(isobaric="face_to_face"), id="isobaric"),
))
def test_the_model_leaves_exactly_the_air_the_physics_works_on(d):
    cab = sb.cabinet(d)
    solids = sb.port_solids(d, cab)
    if cab["port"] is not None and cab["port_layout"] != "folded":
        m = sb.port_mouth(d, cab["port"], cab["inner"])
        assert cab["port"]["lphys"] <= cab["inner"][1] - sb.port_clear(cab["port"], m) + 1e-6
    assert sum(s.volume() for s in solids) * 1e-6 == pytest.approx(cab["air"]["port"],
                                                                   rel=0.01)
    left = (box_solid(cab) - mf.Manifold.batch_boolean(solids, mf.OpType.Add)).volume()
    want = (cab["air"]["net"] + cab["air"]["driver"] + cab["air"]["coupling"]
            + cab["air"]["plate"] + cab["air"]["bracing"]
            + cab["air"]["braces"])                      # the braces are not port solids
    assert left * 1e-6 == pytest.approx(want, rel=0.01)


@pytest.mark.parametrize("iso", ("face_to_face", "front_to_back"))
def test_the_cabinet_counts_the_chamber_and_the_plate_of_a_pair(iso):
    d = SEALED.with_(isobaric=iso, braces=False)
    air = sb.air_volume(d)
    assert air["coupling"] > 0.0 and air["plate"] > 0.0
    assert air["driver"] == pytest.approx(2.0 * sb.driver_displacement(DRV))
    assert air["net"] == pytest.approx(air["gross"] - air["driver"] - air["coupling"]
                                       - air["plate"] - air["port"] - air["bracing"]
                                       - air["braces"])


def test_the_coupling_chamber_holds_the_pair_it_buries():
    off = sb.chamber_depth(SEALED.with_(isobaric="off"))
    ftf = sb.chamber_depth(SEALED.with_(isobaric="face_to_face"))
    ftb = sb.chamber_depth(SEALED.with_(isobaric="front_to_back"))
    assert off == 0.0
    assert ftf == pytest.approx(2.0 * sb.CONE_PART * DRV.depth + sb.ISOBARIC_CLEAR)
    assert ftb == pytest.approx(DRV.depth + sb.ISOBARIC_CLEAR)


def test_the_plate_is_big_enough_for_the_seat_and_its_bolts():
    d = SEALED.with_(isobaric="face_to_face", braces=False)
    size = sb.isobaric_plate_size(d)
    assert size > DRV.frame
    area = max(0.0, size * size - math.pi * (DRV.cutout + sb.CUT_CLEAR) ** 2 / 4.0)
    assert sb.isobaric_plate_volume(d) == pytest.approx(area * d.thickness * 1e-6)


def test_the_coupling_volume_is_the_chamber_without_the_drivers_in_it():
    d = SEALED.with_(isobaric="front_to_back", braces=False)
    size = sb.isobaric_plate_size(d)
    chamber = size * size * sb.chamber_depth(d) * 1e-6
    assert sb.isobaric_volume(d) == pytest.approx(
        max(0.0, chamber - 2.0 * sb.driver_displacement(DRV)))


@pytest.mark.parametrize("iso", ("front_to_back", "face_to_face"))
@pytest.mark.parametrize("name", ("12PS100", "18DS115"))
def test_an_isobaric_vented_box_is_built_to_its_aligned_volume(name, iso):
    drv = find_driver(name)
    asked = sb.align(sb.Design(drv, box="vented", isobaric=iso))
    assert asked.vb == pytest.approx(sb.align(sb.Design(drv, box="vented")).vb / 2.0,
                                     rel=.02)   # a pair halves the alignment
    air = sb.air_volume(asked)
    reason = [str(w) for w in sb.warnings(asked) if "isobaric pair" in str(w).lower()]
    if air["net"] > asked.vb * 1.03:
        assert reason, "a box bigger than its alignment has to say why"
        assert "depth" in reason[0].lower()
    else:
        assert not reason
    assert abs(air["net"] - asked.vb) / asked.vb < 0.03 or reason


def test_the_pair_depth_is_the_chamber_and_the_second_driver_on_its_plate():
    d = SEALED.with_(isobaric="front_to_back")
    assert sb.pair_depth(d) == pytest.approx(sb.chamber_depth(d) + DRV.depth
                                             + sb.DRIVER_CLEAR)
    assert sb.pair_depth(SEALED) == 0.0


@pytest.mark.parametrize("iso", ("front_to_back", "face_to_face"))
def test_a_pair_that_forces_the_depth_of_the_box_says_so(iso):
    drv = next(x for x in KNOWN if x.name == "18DS115")
    asked = sb.align(sb.Design(drv, box="sealed", isobaric=iso))
    air = sb.air_volume(asked)
    assert air["net"] > air["target"] * 1.03      # the sealed alignment is far too small
    said = [str(w) for w in sb.warnings(asked) if "isobaric pair" in str(w).lower()]
    assert len(said) == 1 and "depth" in said[0].lower()
    assert f"{round(sb.pair_depth(asked))} mm" in said[0]
    assert sb.cabinet(asked)["inner"][1] <= sb.pair_depth(asked) + 1.0
    off = sb.align(sb.Design(drv, box="sealed"))
    assert not [w for w in sb.warnings(off) if "isobaric pair" in str(w).lower()]


def test_a_pair_never_blames_its_depth_on_a_box_that_has_room_to_spare():
    drv = next(x for x in KNOWN if x.name == "12PS100")
    asked = sb.Design(drv, box="sealed", alignment="manual", vb=200.0).with_(
        isobaric="front_to_back")
    cab = sb.cabinet(asked)
    assert cab["inner"][1] > sb.pair_depth(asked) + 1.0
    assert not [w for w in sb.warnings(asked) if "isobaric pair" in str(w).lower()]


def test_a_pair_with_no_room_for_the_mouth_is_told_about_its_baffle():
    drv = next(x for x in KNOWN if x.name == "18DS115")
    asked = sb.align(sb.Design(drv, box="vented", isobaric="front_to_back"))
    cab = sb.cabinet(asked)
    assert cab["port_layout"] == "refused" and cab["mouth_port"] is None
    assert cab["air"]["port"] == 0.0
    assert all(v["fits"] for v in sb.panel_holes(asked, cab).values())
    assert all(it["fits"] for it in sb.design_panels(asked))
    said = [str(w) for w in sb.warnings(asked) if "no room on the baffle" in str(w).lower()]
    assert len(said) == 1 and "nothing of it is built" in said[0].lower()
    assert not [w for w in sb.warnings(asked) if "mm long" in str(w)]


def test_the_baffle_of_a_pair_without_a_duct_is_no_bigger_than_the_drivers():
    drv = next(x for x in KNOWN if x.name == "18DS115")
    asked = sb.align(sb.Design(drv, box="vented", isobaric="front_to_back"))
    cab = sb.cabinet(asked)
    bare = sb.driver_layout(asked, mouth_room=False)["need"]
    assert cab["inner"][0] == pytest.approx(math.ceil(bare[0]), abs=1.0)
    assert cab["inner"][2] == pytest.approx(math.ceil(bare[1]), abs=1.0)
    with_mouth = sb.driver_layout(asked)["need"]
    assert with_mouth[1] > cab["inner"][2]        # the mouth is what does not fit


@pytest.mark.parametrize("iso,want", (
    pytest.param("off", False, id="off"),
    pytest.param("face_to_face", True, id="face-to-face"),
    pytest.param("front_to_back", True, id="front-to-back"),
))
def test_the_second_drivers_get_a_plate_of_their_own(iso, want):
    d = SEALED.with_(isobaric=iso, braces=False)
    cab = sb.cabinet(d)
    items = sb.design_panels(d)
    names = [it["name"] for it in items]
    assert ("iso" in names) is want
    if not want:
        return
    plate = items[names.index("iso")]
    size = sb.isobaric_plate_size(d)
    pts = np.asarray(plate["panel"].points, dtype=float)
    placed = plate["panel"].placed()
    surface = cab["thickness"] + sb.chamber_depth(d)
    assert pts[:, 0].max() == pytest.approx(size)
    assert pts[:, 1].max() == pytest.approx(size)
    assert placed[:, 1] == pytest.approx(surface)
    assert all(it["fits"] for it in items)
    assert len(plate["holes"]) == 1 + DRV.bolts


@pytest.mark.parametrize("iso,expect", (
    pytest.param("off", [sb.tr("Woofer")], id="off"),
    pytest.param("face_to_face", [sb.tr("Woofer 1"), sb.tr("Isobaric driver")],
                 id="face-to-face"),
    pytest.param("front_to_back", [sb.tr("Woofer 1"), sb.tr("Isobaric driver")],
                 id="front-to-back"),
))
def test_the_dummies_name_the_pair_without_counting_two_drivers_twice(iso, expect):
    d = SEALED.with_(isobaric=iso, braces=False)
    got = [name for name, _m in sb.driver_solids(d, sb.cabinet(d))]
    assert got == expect


def _dummy_y(solid):
    v = np.array([[p[0], p[1], p[2]] for p in solid.to_mesh().vert_properties], dtype=float)
    return float(v[:, 1].min()), float(v[:, 1].max())


def test_a_face_to_face_pair_leaves_clearance_between_the_cones():
    d = SEALED.with_(isobaric="face_to_face", braces=False)
    cab = sb.cabinet(d)
    first, second = (m for _n, m in sb.driver_solids(d, cab))
    _front_low, front_high = _dummy_y(first)
    rear_low, _rear_high = _dummy_y(second)
    assert front_high == pytest.approx(cab["thickness"] + sb.CONE_PART * DRV.depth)
    assert rear_low == pytest.approx(cab["thickness"] + sb.chamber_depth(d)
                                     - sb.CONE_PART * DRV.depth)
    assert rear_low - front_high == pytest.approx(sb.ISOBARIC_CLEAR)


def test_a_front_to_back_pair_puts_the_second_driver_behind_its_plate():
    d = SEALED.with_(isobaric="front_to_back", braces=False)
    cab = sb.cabinet(d)
    _first, second = (m for _n, m in sb.driver_solids(d, cab))
    rear_low, rear_high = _dummy_y(second)
    plate = cab["thickness"] + sb.chamber_depth(d)
    assert rear_low == pytest.approx(plate - sb.PREVIEW_FRAME)
    assert rear_high == pytest.approx(plate + DRV.depth)


def test_the_plate_is_a_solid_with_its_holes_in_the_model():
    d = SEALED.with_(isobaric="face_to_face", braces=False)
    items = sb.design_panels(d)
    index = [it["name"] for it in items].index("iso")
    solids = sb.cabinet_manifolds(d)
    assert len(solids) == len(items)
    assert solids[index].volume() * 1e-6 == pytest.approx(sb.isobaric_plate_volume(d), rel=.01)


def test_a_face_to_face_note_says_which_driver_has_to_be_wired_backwards():
    note = str(sb._isobaric_note(SEALED.with_(isobaric="face_to_face")))
    assert str(sb.ISOBARIC_LABELS["face_to_face"]) in note
    assert sb.tr("one driver of every pair has its terminals swapped") in note
    back = str(sb._isobaric_note(SEALED.with_(isobaric="front_to_back")))
    assert sb.tr("one driver of every pair has its terminals swapped") not in back


def test_a_folded_duct_keeps_its_length_and_stays_inside_the_box():
    cab = sb.cabinet(FOLDED)
    bw, bd, bh = cab["inner"]
    t = cab["thickness"]
    m = sb.port_mouth(FOLDED, cab["port"], (bw, bd, bh))
    assert cab["port_layout"] == "folded"
    assert cab["port"]["lphys"] > bd - sb.PORT_BACK        # straight would not have fitted
    l1, l2 = cab["port_legs"]
    assert l1 == pytest.approx(bd)                    # the first leg is the depth of the box
    assert l1 + l2 == pytest.approx(cab["port"]["lphys"])       # the bend costs no length
    assert l2 + m["narrow"] + t + sb.PORT_BACK <= bh  # the leg fits under the lid
    names = [it["name"] for it in sb.design_panels(FOLDED)]
    assert names.count(str(sb.tr("Port shelf"))) == 1
    assert names.count(str(sb.tr("Port back panel"))) == 1      # the leg gets its own panel
    solids = sb.port_solids(FOLDED, cab)
    assert len(solids) == 2                           # one envelope for every leg
    box = box_solid(cab)
    for s in solids:
        assert (s - box).volume() == pytest.approx(0.0, abs=1e3)      # none of it cuts through
    assert sum(s.volume() for s in solids) * 1e-6 == pytest.approx(cab["air"]["port"], rel=0.01)


def test_the_bend_of_a_fold_is_not_corrected_in_the_tuning():
    """The fold is built on the centre line of the duct: the bend adds mass to the air
    without adding length, so a folded cabinet comes out a few percent under `fb` in the
    workshop. Nothing in the model knows about it - see `_port_plan`."""
    d = sb.built_design(FOLDED)
    assert sb.cabinet(d)["port_layout"] == "folded"
    assert sb.port_of(d)["lphys"] > sb.cabinet(d)["inner"][1] - sb.PORT_BACK
    f = np.logspace(np.log10(20.0), np.log10(45.0), 501)
    z = np.abs(sb.response(DRV, d, f)["impedance"])
    dip = float(f[int(np.argmin(z))])
    assert dip == pytest.approx(d.fb, rel=0.03)       # the model rings on lphys, not on less


# ------------------------------------------------ the printed tube that comes off a printer

def test_the_printed_tube_is_one_solid_that_stands_on_the_plate():
    d = VENTED.with_(printed_port=True)
    p = sb.port_of(d)
    tube = sb.port_tube(d)
    assert not tube.is_empty()
    assert tube.genus() == 1                                  # one hole through the middle
    v = np.array([[q[0], q[1], q[2]] for q in tube.to_mesh().vert_properties])
    assert v[:, 2].min() == pytest.approx(0.0, abs=1e-6)       # it stands on z = 0
    assert v[:, 2].max() == pytest.approx(p["lphys"], rel=1e-3)
    r = np.hypot(v[:, 0], v[:, 1])
    r_eq = math.sqrt(p["area"] / math.pi)
    assert r.min() == pytest.approx(r_eq, rel=0.01)             # the bore is the port area
    assert r.max() > r_eq + sb.FLANGE_RIM                       # the flare is wider
    flange = v[np.abs(v[:, 2]) < 1e-6, 2]
    assert len(flange) > 0                                      # the flange is on the plate


def test_the_printed_tube_has_no_face_that_steeper_than_a_printer_can_print():
    tube = sb.port_tube(VENTED.with_(printed_port=True))
    mesh = tube.to_mesh()
    v = np.array([[q[0], q[1], q[2]] for q in mesh.vert_properties], dtype=float)
    tri = np.asarray(mesh.tri_verts, dtype=int)
    n = np.cross(v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]])
    n = n / np.maximum(1e-9, np.linalg.norm(n, axis=1, keepdims=True))
    down = n[:, 2] < -1e-6
    on_plate = np.abs(v[tri][:, :, 2]).max(axis=1) < 1e-6
    slope = np.degrees(np.arcsin(np.clip(-n[:, 2], 0.0, 1.0)))
    assert (down & ~on_plate).any()
    assert slope[down & ~on_plate].max() <= sb.PRINT_SLOPE + 1e-6


def test_a_flared_end_widens_smoothly_and_never_steeper_than_a_printer_prints():
    for r_in, grow in ((50.0, 25.0), (100.0, 50.0), (20.0, 3.0)):
        length, radius = sb.flare_profile(r_in, grow)
        assert radius(0.0) == pytest.approx(r_in + grow)          # the mouth
        assert radius(length) == pytest.approx(r_in)              # where the bore begins
        s = np.linspace(0.0, length, 400)
        r = np.array([radius(x) for x in s])
        assert np.all(np.diff(r) <= 1e-9), "it only narrows going in"
        slope = np.degrees(np.arctan(np.abs(np.diff(r)) / np.diff(s)))
        assert slope.max() <= sb.PRINT_SLOPE + 0.5
        assert slope[-5:].max() < 5.0, "the bore leaves the straight wall tangentially"


def bore_mass(r_in, fl, length, n=4000):
    """1/m: the integral of dz / A over the bore of a printed tube, plus its two mouths."""
    z = np.linspace(0.0, length, n + 1)
    bore = sb._tube_bore(r_in, fl, length)
    r = np.array([bore(x) for x in z]) * 1e-3
    inv = 1.0 / (math.pi * r * r)
    mass = float(np.sum(0.5 * (inv[1:] + inv[:-1]) * np.diff(z * 1e-3)))
    ends = sb.END_BAFFLE * r[0] / (math.pi * r[0] ** 2) + sb.END_FREE * r[-1] / (math.pi * r[-1] ** 2)
    return mass + ends


@pytest.mark.parametrize("fb", (30.0, 40.0, 55.0))
def test_a_flared_tube_is_tuned_where_the_straight_one_was(fb):
    """The widening ends hold less air mass per millimetre, so the tube is longer for the same
    tuning: the mass of the printed bore with its mouths is the mass the box asks for."""
    d = VENTED.with_(fb=fb, printed_port=True)
    p = sb.port_of(d)
    fl = p["flare"]
    area = p["area"] * 1e-6
    assert fl["grow"] > 0.0 and fl["mouth"] > p["diameter"]
    assert bore_mass(p["diameter"] / 2.0, fl, p["lphys"]) == pytest.approx(
        p["leff"] * 1e-3 / area, rel=0.005)
    straight = sb.port_of(d.with_(printed_port=False, port_area=p["area"]))
    assert p["lphys"] > straight["lphys"], "the same bore with flared ends is longer"


def test_the_printed_tube_widens_at_both_ends_and_keeps_its_hole_in_the_baffle():
    d = VENTED.with_(printed_port=True)
    p = sb.port_of(d)
    fl = p["flare"]
    tube = sb.port_tube(d)
    r_in = p["diameter"] / 2.0
    for z in (0.2, p["lphys"] - 0.2):                     # just inside each end
        loops = tube.slice(z).to_polygons()
        inner = min(float(np.hypot(*np.asarray(q, dtype=float).T).mean()) for q in loops)
        assert inner == pytest.approx(r_in + fl["grow"], rel=0.02), z
    mid = tube.slice(0.5 * p["lphys"]).to_polygons()
    assert min(float(np.hypot(*np.asarray(q, dtype=float).T).mean()) for q in mid) == \
        pytest.approx(r_in, rel=0.01)
    m = sb.port_mouth(d, p)
    assert m["hole"] == pytest.approx(p["diameter"] + 2.0 * sb.PORT_WALL), \
        "the baffle end widens in the lip in front of the baffle, not in the hole"
    lip = tube.slice(fl["length"] - 0.5).to_polygons()
    assert max(float(np.hypot(*np.asarray(q, dtype=float).T).max()) for q in lip) > \
        r_in + sb.PORT_WALL + 1.0, "the flange is as thick as the widening is long"


def test_a_flared_tube_may_carry_more_air_speed_than_a_straight_port():
    assert sb.port_vmax(VENTED.with_(printed_port=True)) == sb.PORT_VMAX_FLARED
    assert sb.port_vmax(VENTED.with_(printed_port=False)) == sb.PORT_VMAX
    assert sb.port_vmax(SLOT) == sb.PORT_VMAX
    assert sb.PORT_VMAX < sb.PORT_VMAX_FLARED <= 1.25 * sb.PORT_VMAX   # a modest step
    flared = sb.default_port_area(VENTED.with_(printed_port=True))
    bought = sb.default_port_area(VENTED.with_(printed_port=False))
    assert flared == pytest.approx(bought * sb.PORT_VMAX / sb.PORT_VMAX_FLARED, rel=1e-6)
    warned = sb.warnings(VENTED.with_(printed_port=False, port_area=0.9 * flared))
    assert any("m/s" in s for s in warned), "a straight port at that speed chuffs"


def test_the_free_end_of_a_duct_keeps_room_for_the_air_to_leave():
    """The air leaves the end through the gap between it and the back wall; that gap passes the
    flow of the bore from a quarter of the opening on, and half of it is kept, never less than
    PORT_BACK. A flared end needs less, because its wider mouth makes a wider gap."""
    big = {"end": 300.0}
    assert sb.port_clear(big) == pytest.approx(150.0)
    assert sb.port_clear({"end": 60.0}) == sb.PORT_BACK
    assert sb.port_clear(None) == sb.PORT_BACK
    p = sb.port_of(VENTED.with_(fb=30.0, printed_port=True))
    gap = math.pi * p["flare"]["mouth"] * sb.port_clear(p) / 2.0
    assert gap >= math.pi / 4.0 * p["diameter"] ** 2 - 1e-6, "the gap passes the bore's flow"
    m = sb.port_mouth(SLOT, sb.port_of(SLOT))
    assert sb.port_clear(sb.port_of(SLOT), m) == pytest.approx(max(sb.PORT_BACK,
                                                                   0.5 * m["narrow"]))
    for d in (VENTED.with_(fb=44.0), VENTED.with_(fb=44.0, printed_port=False), SLOT):
        cab = sb.cabinet(d)
        if cab["port_layout"] in ("straight", "deeper"):
            m = sb.port_mouth(d, cab["port"], cab["inner"])
            assert cab["port"]["lphys"] + sb.port_clear(cab["port"], m) <= cab["inner"][1] + 1e-6


def test_a_round_port_that_is_not_printed_gets_no_tube():
    assert sb.port_tube(VENTED.with_(printed_port=False)) is None
    assert sb.port_tube(VENTED.with_(port_kind="slot")) is None
    assert sb.port_tube(VENTED.with_(port_kind="corners")) is None


def test_a_box_without_a_tube_has_no_port_panels_and_no_solids():
    assert sb.port_tube(SEALED) is None
    assert sb.port_panels(SEALED) == []
    assert sb.port_solids(SEALED) == []
    assert sb.port_solids(SEALED, sb.cabinet(SEALED)) == []
    braces = len(sb.cabinet(SEALED)["braces"])             # the only boards past the walls
    assert len(sb.design_panels(SEALED)) == len(sb.PANELS) + braces
    assert len(sb.cut_list(SEALED)) == len(sb.PANELS) + braces


def test_a_port_that_barely_needs_a_tube_is_still_a_printable_one():
    d = sb.Design(DRV, box="vented", alignment="manual", vb=1.0, fb=300.0, power=100.0)
    d = d.with_(port_area=sb.default_port_area(d))
    assert sb.port_of(d)["lphys"] < sb.FLANGE_THICK         # nothing of a duct left to print
    tube = sb.port_tube(d)
    v = np.array([[q[0], q[1], q[2]] for q in tube.to_mesh().vert_properties])
    assert tube is not None and tube.genus() == 1
    assert float(v[:, 2].min()) == pytest.approx(0.0)
    assert float(v[:, 2].max()) >= sb.FLANGE_THICK          # it stands out of its flange


# --------------------------------------------------- the cut list, the saw and the 3D

def test_the_cut_list_has_one_row_per_panel_with_room_for_the_fingers():
    plain = VENTED.with_(braces=False)
    rows = sb.cut_list(plain)
    cab = sb.cabinet(plain)
    bw, bd, bh = cab["inner"]
    assert [r["name"] for r in rows] == [str(boxgen.PANEL_LABELS[k]) for k in sb.PANELS]
    assert [r["qty"] for r in rows] == [1] * 6
    assert all(r["thickness"] == cab["thickness"] for r in rows)
    assert rows[0]["width"] >= bw and rows[0]["height"] >= bd       # bottom
    assert rows[1]["width"] >= bw and rows[1]["height"] >= bh       # front
    assert rows[1]["note"] and rows[2]["note"]                      # seat and terminal
    assert all(r["width"] > 0.0 and r["height"] > 0.0 for r in rows)


def test_the_cut_list_text_is_a_table_of_those_rows():
    plain = VENTED.with_(braces=False)
    lines = sb.cut_list_text(plain).splitlines()
    assert len(lines) == 7
    head = lines[0].split()
    assert len(head) >= 5
    for line, row in zip(lines[1:], sb.cut_list(plain)):
        assert line.split()[-1] == str(row["width"]) or str(row["width"]) in line.split()
        assert row["name"] in line


def test_the_port_panels_come_along_on_the_sheet():
    for kind, extra in (("slot", 1), ("corners", 4)):
        d = VENTED.with_(port_kind=kind, fb=46.0)    # ducts that are built here
        # a duct that turns up the inside of the back wall brings a panel for that leg too
        extra += sb.cabinet(d)["port_layout"] == "folded"
        extra += len(sb.cabinet(d)["braces"])            # and the window braces inside
        assert len(sb.design_panels(d)) == 6 + extra
        rows = sb.cut_list(d)
        assert len(rows) == 6 + extra
        assert all(r["width"] > 0.0 and r["height"] > 0.0 for r in rows)
        assert any("45" in str(r["note"]) for r in rows) == (kind == "corners")
        outlines = [p for p in sb.cabinet_drawing(d, gap=2.0, labels=False).paths
                    if p.filled]
        assert len(outlines) == 6 + extra
        boxes = sorted((float(np.asarray(p.pts, dtype=float)[:, 0].min()),
                        float(np.asarray(p.pts, dtype=float)[:, 0].max()))
                       for p in outlines)
        for (a0, a1), (b0, b1) in zip(boxes, boxes[1:]):
            assert a1 <= b0 + 1e-6                  # they lie next to each other


def test_the_drawing_takes_the_holes_along_with_their_panel():
    dr = sb.cabinet_drawing(VENTED, labels=False)
    cut = default_layer_names("cut")[0]
    items = {i + 1: it for i, it in enumerate(sb.design_panels(VENTED))}
    per = {}
    for p in dr.paths:
        assert p.layer == cut
        out = per.setdefault(p.src, [])
        out.append(p)
    assert sorted(per) == sorted(items)
    for src, paths in per.items():
        outlines = [p for p in paths if p.filled]
        holes = [p for p in paths if not p.filled]
        assert len(outlines) == 1, f"panel {src} has no single outline"
        assert len(holes) == len(items[src]["holes"])
        lo = np.asarray(outlines[0].pts).min(axis=0)
        hi = np.asarray(outlines[0].pts).max(axis=0)
        for h in holes:                                     # holes are on their own panel
            q = np.asarray(h.pts, dtype=float)
            assert q[:, 0].min() >= lo[0] - 1e-6 and q[:, 0].max() <= hi[0] + 1e-6
            assert q[:, 1].min() >= lo[1] - 1e-6 and q[:, 1].max() <= hi[1] + 1e-6


def test_the_panels_on_the_sheet_do_not_overlap():
    dr = sb.cabinet_drawing(VENTED, gap=2.0, labels=False)
    boxes = []
    for p in dr.paths:
        if not p.filled:
            continue
        q = np.asarray(p.pts, dtype=float)
        boxes.append((float(q[:, 0].min()), float(q[:, 0].max())))
    boxes.sort()
    for (a0, a1), (b0, b1) in zip(boxes, boxes[1:]):
        assert a1 <= b0 + 1e-6


def test_the_drawing_uses_the_layers_of_the_sheet_it_joins():
    dr = sb.cabinet_drawing(VENTED, layer="Knip", label_layer=None, labels=False)
    assert "Knip" in dr.layers
    assert all(p.layer == "Knip" for p in dr.paths)
    assert default_layer_names("cut")[0] not in dr.layers
    assert default_layer_names("engrave")[0] not in dr.layers
    assert set(dr.layers) == {"0", "Knip"}                # the base layer is always there


def test_the_manifolds_are_the_panels_with_their_holes_cut_through():
    plain = VENTED.with_(braces=False)
    mans = sb.cabinet_manifolds(plain)
    items = sb.design_panels(plain)
    assert len(mans) == len(items) == 6
    assert all(m.volume() > 0.0 for m in mans)
    total = sum(m.volume() for m in mans)
    whole = mf.Manifold.batch_boolean(mans, mf.OpType.Add)
    assert whole.volume() == pytest.approx(total, rel=1e-9)     # no two panels overlap
    for it, man in zip(items, mans):
        area = abs(polygon_area(np.asarray(it["panel"].points, dtype=float)))
        for q in it["holes"]:
            area -= abs(polygon_area(np.asarray(q, dtype=float)))
        assert man.volume() * 1e-9 == pytest.approx(area * it["panel"].thickness * 1e-9,
                                                   rel=0.02)


def test_the_holes_are_gone_in_the_3d_model():
    items = sb.design_panels(VENTED)
    mans = sb.cabinet_manifolds(VENTED)
    for it, man in zip(items, mans):
        plain = boxgen.panels_to_manifolds([it["panel"]])[0]
        if it["holes"]:
            assert man.volume() < plain.volume() - 1e3
        else:
            assert man.volume() == pytest.approx(plain.volume(), rel=1e-6)


# ------------------------------------------------------------ what the dialog shows

def test_the_summary_is_a_table_of_ready_texts():
    for d in (SEALED, VENTED, VENTED.with_(count=3, port_kind="corners")):
        rows = sb.summary(d)
        assert len(rows) >= 10
        assert all(len(r) == 2 and isinstance(r[0], str) and r[0] for r in rows)
        assert all(isinstance(r[1], str) and r[1] for r in rows)
        assert DRV.name in " ".join(r[1] for r in rows)
    values = " ".join(r[1] for r in sb.summary(SEALED))
    assert str(sb.BOX_LABELS["sealed"]) in values
    assert str(sb.BOX_LABELS["vented"]) not in values


def test_the_summary_and_the_warnings_speak_of_one_and_the_same_port():
    for d in (VENTED, VENTED.with_(port_kind="corners"), VENTED.with_(fb=44.0), SLOT,
              FOLDED, TIGHT):
        port = dict(sb.summary(d))[sb.tr("Port")]
        for s in sb.warnings(d):
            for length in re.findall(r"(\d+) mm long", s):
                assert length in port, (d.port_kind, d.fb, s)


def test_the_built_design_is_the_box_the_curves_are_plotted_on():
    for d in (SEALED, VENTED, VENTED.with_(port_kind="corners", fb=46.0), SLOT, FOLDED,
              VENTED.with_(vb=15.0, fb=18.0), VENTED.with_(fb=44.0)):
        built = sb.built_design(d)
        assert built.vb == pytest.approx(sb.cabinet(d)["air"]["net"], rel=0.01)
        assert built.fb == d.fb                        # the same tuning, another volume
        assert built.driver is d.driver


def test_the_built_design_stays_the_design_that_was_asked_for():
    """The cabinet is remembered for the numbers of a driver and not for the object, so a
    design with a copy of that driver meets the cabinet that was built for the first one; the
    design that is really built stays the one that was asked for, with its own driver and with
    what the alignment filled in for it."""
    asked = VENTED.with_(driver=replace(DRV))
    assert asked.driver is not DRV and asked.driver == DRV
    assert sb.cabinet(VENTED) is sb.cabinet(asked), "the same numbers, the same cabinet"
    built = sb.built_design(asked)
    assert built.driver is asked.driver
    assert built.fb == asked.fb
    assert built.vb == pytest.approx(sb.cabinet(asked)["air"]["net"], rel=0.01)


def test_a_sound_design_has_nothing_to_complain_about():
    assert sb.warnings(SEALED) == []
    assert sb.warnings(VENTED.with_(fb=44.0)) == []    # a duct the box is made deep enough
    assert sb.warnings(SLOT) == []                     # for, or one that folds up inside


PIPE_TUNE = FOLDED.with_(fb=25.0)          # a tube so long that only the tuning saves it


def test_a_port_that_rings_under_the_low_pass_is_said_with_its_own_numbers():
    """The tube of a long port is a horn in its own right: the warning has to say which note
    it rings on and how far the low-pass is below that, and never a bigger mouth - a bigger
    mouth only makes the tube longer and the note comes closer."""
    port = sb.port_of(sb.cabinet(FOLDED)["design"])
    said = sb.port_warnings(FOLDED)
    assert len(said) == 1
    text = said[0]
    assert f"{round(port['lphys'])} mm long" in text
    assert f"rings at {round(port['pipe'])} Hz" in text
    assert f"low-pass of {round(sb.LOWPASS_DEFAULT)} Hz" in text
    assert f"{round(port['pipe'] / sb.LOWPASS_DEFAULT, 1)} times" in text
    assert "steeper low-pass" in text
    assert "bigger" not in text


def test_the_mouth_a_ringing_port_is_offered_really_lifts_its_note():
    """What the sentence offers has to be the truth: the mouth it names lifts the note over
    `pipe_limit` and keeps the air under the speed where a port starts to chuff."""
    d = sb.cabinet(FOLDED)["design"]
    text = sb.port_warnings(FOLDED)[0]
    area = float(re.search(r"mouth of (\d+(?:\.\d+)?) cm2", text).group(1)) * 100.0
    fixed = sb.port_of(d.with_(port_area=area))
    assert fixed["pipe"] >= sb.pipe_limit(d) - 2.0      # the cm2 of the text is rounded
    assert fixed["velocity"] <= sb.PORT_VMAX
    assert f"{round(fixed['velocity'], 1)} m/s" in text
    assert f"{round(fixed['lphys'])} mm" in text


def test_a_port_that_only_a_higher_tuning_can_save_is_offered_that_tuning():
    """Here the mouth would have to become so small that the air chuffs, so only the tuning
    is offered - and the tube and the note it brings are said with it."""
    built = sb.cabinet(PIPE_TUNE)["design"]
    port = sb.port_of(built)
    text = sb.port_warnings(PIPE_TUNE)[0]
    assert "Only a higher tuning" in text
    assert "cm2" not in text
    fb = float(re.search(r"(\d+) Hz brings the tube", text).group(1))
    lens = int(re.search(r"brings the tube to (\d+) mm", text).group(1))
    note = int(re.search(r"the note to (\d+) Hz", text).group(1))
    assert fb > PIPE_TUNE.fb                        # it is tuned up, not down
    assert lens < round(port["lphys"])              # and that really shortens the tube
    assert note >= sb.pipe_limit(PIPE_TUNE)         # to a note that is high enough
    fixed = sb.port_of(built.with_(fb=fb))          # what the tuning of the text brings
    assert fixed["pipe"] >= sb.pipe_limit(PIPE_TUNE) - 5.0
    assert abs(fixed["lphys"] - lens) <= 15.0


def test_a_ringing_port_without_a_low_pass_says_there_is_nothing_to_damp_it():
    text = sb.port_warnings(FOLDED.with_(filters=False))[0]
    assert f"above {round(sb.pipe_limit(sb.cabinet(FOLDED)['design']))} Hz" in text
    assert "without a low-pass nothing damps" in text
    assert "steeper low-pass" not in text


def test_a_ringing_port_with_nowhere_to_go_says_what_is_left(monkeypatch):
    monkeypatch.setattr(sb, "_pipe_fix", lambda *args: None)
    text = sb.port_warnings(FOLDED)[0]
    assert "Only a smaller mouth or a higher tuning" in text
    assert "a bigger mouth makes the tube longer, not shorter" in text


def test_a_datasheet_that_is_far_off_the_model_is_reported():
    off = replace(DRV, spl=135.0)
    said = sb.warnings(SEALED.with_(driver=off))
    assert len(said) == 1
    assert "135" in said[0]                                 # the number of the datasheet
    assert "120" not in said[0]
    assert sb.warnings(SEALED.with_(driver=replace(DRV, spl=0.0))) == []


def test_a_driver_without_data_cannot_be_turned_into_a_response():
    blank = Driver(name="leeg")
    with pytest.raises(ValueError, match="has no Fs"):
        sb.response(blank, sb.Design(blank, box="sealed", alignment="manual", vb=60.0))
    with pytest.raises(ValueError, match="has no Fs"):
        sb.summary(sb.Design(blank, box="sealed", alignment="manual", vb=60.0))
    assert sb.warnings(sb.Design(blank, box="sealed", alignment="manual", vb=60.0)) == []


@pytest.mark.parametrize("box", sb.BOX_TYPES)
def test_every_built_in_driver_gives_a_cabinet_that_can_be_cut(box):
    for drv in KNOWN:
        d = sb.Design(drv, box=box, alignment="manual", vb=80.0, fb=40.0, power=150.0)
        air = sb.air_volume(d)
        assert air["net"] >= air["target"] - 0.5, drv.name
        assert air["net"] == pytest.approx(air["gross"] - air["driver"] - air["coupling"]
                                           - air["plate"] - air["port"] - air["bracing"]
                                           - air["braces"])
        items = sb.design_panels(d)
        braces = len(sb.cabinet(d)["braces"])          # after the walls, and nothing else
        assert [it["name"] for it in items][:6] == list(sb.PANELS)
        assert [it["name"] for it in items][6:] == [sb.tr("Brace {n}").format(n=k + 1)
                                                    for k in range(braces)]
        assert all(it["fits"] for it in items), drv.name
        assert len(sb.cut_list(d)) == 6 + braces
        assert len(sb.cabinet_manifolds(d)) == 6 + braces


def test_a_duct_is_built_in_full_for_every_built_in_driver():
    """either the whole duct stands in the cabinet, or it is refused and nothing of it is
    built; a duct that stops halfway is never a thing to cut."""
    for drv in KNOWN:
        for kind in sorted(sb.PORT_KINDS):
            d = sb.clamp(sb.Design(drv, box="vented", alignment="manual", vb=80.0, fb=40.0,
                                   power=150.0).with_(port_kind=kind))
            cab = sb.cabinet(d)
            assert cab["port_layout"] in sb.PORT_LAYOUTS, drv.name
            if cab["port_layout"] == "refused":
                assert cab["port"]["lphys"] > cab["port_room"], drv.name
                assert sb.port_solids(d, cab) == [], drv.name
                assert sb.port_panels(d, cab) == [], drv.name
                continue
            l1, l2 = cab["port_legs"]
            assert l1 + l2 == pytest.approx(cab["port"]["lphys"], abs=1.0), drv.name
            assert l2 == 0.0 or cab["port_layout"] == "folded", drv.name
            assert l2 <= cab["inner"][2], drv.name           # the leg stays under the lid
            t = cab["thickness"]
            for s in sb.port_solids(d, cab):
                y = [q[1] for q in s.to_mesh().vert_properties]
                assert min(y) > -1e-6, drv.name          # nothing in front of the baffle
                assert max(y) < t + cab["inner"][1] + 1e-6, drv.name  # nor behind the back wall


def test_no_cabinet_of_a_built_in_driver_is_stretched_for_a_duct():
    """A duct is never paid for with air: a cabinet that is made deeper takes that room out of
    the front, and one that cannot hold the tube is refused. Only the driver and its holes may
    make a box bigger than the alignment asked for, see `_box_size` and `_port_fit`."""
    for drv in KNOWN:
        for kind in sorted(sb.PORT_KINDS):
            d = sb.Design(drv, box="vented", alignment="manual", vb=80.0, fb=40.0,
                          power=150.0).with_(port_kind=kind)
            cab = sb.cabinet(d)
            air = cab["air"]
            assert air["net"] >= air["target"] - 0.5, (drv.name, kind)
            need = cab["layout"]["need"]
            front = need[0] * need[1] * (drv.depth + sb.DRIVER_CLEAR) * 1e-6
            want = (air["target"] + air["driver"] + air["port"] + air["bracing"]
                    + air["braces"])
            assert air["gross"] <= max(want, front) * 1.03, (drv.name, kind)
            if cab["port_layout"] == "deeper":         # deeper only within the alignment
                assert air["net"] <= max(air["target"] * (1.0 + sb.VOLUME_DEEP), front) + 0.5
            if cab["port_layout"] != "refused":
                continue
            assert air["port"] == 0.0, (drv.name, kind)
            said = [s for s in sb.warnings(d) if "mm long" in s]
            assert len(said) == 1 and "can hold at most" in said[0], (drv.name, kind)


def test_a_sealed_box_rolls_off_as_a_second_order_high_pass():
    d = sb.built_design(sb.Design(DRV, box="sealed", alignment="flat", power=100.0))
    f = np.logspace(np.log10(12.0), np.log10(160.0), 400)
    spl = sb.response(DRV, d, f)["spl"]
    top = int(np.argmax(spl))
    assert f[top] > 40.0                                   # there is a passband to compare with
    over = np.where(spl[:top] <= float(spl[top]) - 3.0)[0]  # the last point under -3 dB
    i = int(over[-1])
    fc = float(f[i] + (f[i + 1] - f[i])
              * (float(spl[i]) - float(spl[top]) + 3.0)
              / (float(spl[i]) - float(spl[i + 1])))
    s = 1j * f / fc
    want = np.abs(s * s / (s * s + s / sb.QTC_FLAT + 1.0))
    got = 10.0 ** (0.05 * (spl - float(spl[top])))
    sel = f <= fc
    assert np.max(np.abs(20.0 * np.log10(got[sel] / want[sel]))) < 0.6


@pytest.mark.parametrize("kind", sorted(sb.PORT_KINDS))
def test_every_port_kind_tunes_the_box_where_the_alignment_asked(kind):
    d = sb.built_design(VENTED.with_(port_kind=kind, fb=40.0))
    f = np.logspace(np.log10(26.0), np.log10(62.0), 721)
    r = sb.response(DRV, d, f)
    z = np.abs(r["impedance"])
    dip = float(f[int(np.argmin(z))])
    push = float(f[int(np.argmin(r["excursion_mm"]))])
    assert dip == pytest.approx(d.fb, rel=0.03)       # the air and the port ring together
    assert push == pytest.approx(d.fb, rel=0.01)      # and the cone stands still at fb


def test_the_flat_alignment_makes_a_passband_that_is_flat():
    flat = sb.built_design(sb.Design(DRV, box="vented", alignment="flat"))
    band = sb.bandwidth(flat)
    assert flat.vb > 0.0 and flat.fb > 0.0
    assert band["ripple"] <= sb.FLAT_RIPPLE
    assert band["f3"] > 0.0


#: the cabinet of the Flat alignment per built-in driver, searched once for the tests below
_FLAT = {}


def _flat_of(drv):
    """The cabinet the Flat alignment chooses for a built-in driver, and its low end."""
    if drv.name not in _FLAT:
        built = sb.built_design(sb.Design(drv, box="vented", alignment="flat", power=100.0))
        _FLAT[drv.name] = (built, sb.bandwidth(built))
    return _FLAT[drv.name]


#: the built-in drivers that are meant for a flat box: a midbass is built for a horn and
#: humps in a box, which is what `speaker_box.warnings` tells the user about
FLAT_DRIVERS = [d for d in KNOWN if d.kind != "midbass"]


@pytest.mark.parametrize("drv", FLAT_DRIVERS, ids=[d.name for d in FLAT_DRIVERS])
def test_the_flat_alignment_of_a_built_in_driver_stays_within_a_decibel(drv):
    """What the Flat alignment promises the user: of the band it is tuned for, and without
    the filters of the crossover, the box itself does not hump more than a decibel."""
    _built, band = _flat_of(drv)
    assert band["f3"] > 0.0
    assert band["ripple"] <= 1.0


@pytest.mark.parametrize("drv", FLAT_DRIVERS, ids=[d.name for d in FLAT_DRIVERS])
def test_the_hump_of_a_sub_comes_from_the_low_pass_and_not_from_the_box(drv):
    """Above the passband the box on its own stays within a decibel of the level it climbed
    to, so the hump that people point at is the low-pass of the crossover pulling the curve
    down again - which is what the gray line of the dialog, the box without the filters, is
    there to tell apart."""
    built, band = _flat_of(drv)
    bare = sb.response(drv, built.with_(filters=False),
                       np.logspace(np.log10(band["f3"]), np.log10(100.0), 97))["spl"]
    top = np.array([float(sb.BAND_TOP)])
    up = sb.response(drv, built.with_(filters=False), top)["spl"]
    down = sb.response(drv, built, top)["spl"]
    assert float(up[0]) >= float(np.max(bare)) - 1.0      # the box does not come back down
    assert float(np.max(bare)) - float(down[0]) > 30.0    # the low-pass is what makes it fall


MIDBASS_DRIVERS = [d for d in KNOWN if d.kind == "midbass"]


@pytest.mark.parametrize("drv", MIDBASS_DRIVERS, ids=[d.name for d in MIDBASS_DRIVERS])
def test_a_midbass_in_a_plain_box_is_called_out(drv):
    """A midbass is built for the mouth of a horn; a box of its own leaves the resonance of the
    cone undamped, and the dialog says so instead of drawing a curve that looks fine."""
    built = sb.built_design(sb.Design(drv, box="vented", alignment="flat", power=100.0))
    said = [s for s in sb.warnings(built) if "made for a horn" in s]
    assert len(said) == 1, said
    assert not any("made for a horn" in s for s in sb.warnings(sb.Design(DRV, box="sealed")))


def test_a_compact_alignment_trades_low_end_for_room():
    flat = sb.cabinet(sb.Design(DRV, box="vented", alignment="flat"))["design"]
    compact = sb.cabinet(sb.Design(DRV, box="vented", alignment="compact"))["design"]
    assert compact.fb > flat.fb                      # it stops trying to go very low
    assert compact.vb <= flat.vb * 1.02              # and it does not ask for more air


# ------------------------------------------------ the published vented alignments

def _coefficients(qts, alpha, h):
    """a6, a4, a2 and a0 of the box without leakage: u^8 + a6 u^6 + a4 u^4 + a2 u^2 + a0."""
    p = 1.0 + (1.0 + alpha) / h ** 2
    q = 1.0 / h ** 2
    return ((-2.0 * p + q / qts ** 2) / q, (p ** 2 + 2.0 * q - 2.0 * q / qts ** 2) / q ** 2,
            (-2.0 * p + 1.0 / qts ** 2) / q ** 2, 1.0 / q ** 2)


def _lossless(qts, alpha, h, u):
    """dB relative to its plateau, of the box without leakage, in u = f / fs."""
    a6, a4, a2, a0 = _coefficients(qts, alpha, h)
    u2 = np.asarray(u, dtype=float) ** 2
    return 10.0 * np.log10(u2 ** 4 / (u2 ** 4 + a6 * u2 ** 3 + a4 * u2 ** 2 + a2 * u2 + a0))


def _f3(qts, alpha, h):
    """u = f / fs where the lossless curve is three decibel under its plateau."""
    u = np.logspace(-2.0, 1.2, 16001)
    under = np.where(_lossless(qts, alpha, h, u) <= -3.0)[0]
    return float(u[int(under[-1])])


def test_the_lossless_curve_the_alignments_are_checked_on_is_the_curve_of_the_model():
    """The closed forms below are checked on `_lossless`, so that helper has to be what the
    model of the module answers when every loss of the box is taken away."""
    drv = KNOWN[0]
    f = np.logspace(np.log10(0.25 * drv.fs), np.log10(6.0 * drv.fs), 301)
    for vb, fb in ((20.0, 60.0), (60.0, 34.0)):
        d = sb.Design(drv, box="vented", alignment="manual", vb=vb, fb=fb, ql=1e9, qp=0,
                      filters=False)
        _, _, u0, _ = sb.loop_currents(d, f, 1.0, filtered=False)
        got = sb.pressure_spl(d, u0, f)
        want = _lossless(drv.qts, drv.vas / vb, fb / drv.fs, f / drv.fs)
        assert np.max(np.abs((got - got[-1]) - (want - want[-1]))) < 0.1


def test_the_qb3_kills_the_two_coefficients_of_a_peaking_box():
    """The QB3 is a4 = a6 = 0: the curve hangs under its plateau like a third-order filter,
    without ever coming above it."""
    for qts in (0.15, 0.20, 0.27, 0.32, sb.QTS_B4):
        alpha, h = sb._qb3_point(qts)
        a6, a4, _a2, a0 = _coefficients(qts, alpha, h)
        assert alpha > 0.0 and h > 0.0 and a0 > 0.0
        assert abs(a6) < 1e-9 and abs(a4) < 1e-9
        assert float(np.max(_lossless(qts, alpha, h,
                                      np.logspace(-1.0, 0.8, 901)))) < 1e-6


def test_the_qb3_of_a_low_qts_driver_is_the_one_thiele_printed():
    """Thiele, JAES 21 (1973), table of the QB3: at Qts 0.27 a box of alpha 4.09 tuned to
    h = 1.42, whose curve reaches 1.68 times fs at -3 dB."""
    alpha, h = sb._qb3_point(0.27)
    assert alpha == pytest.approx(4.09, abs=0.15)
    assert h == pytest.approx(1.42, abs=0.08)
    assert _f3(0.27, alpha, h) == pytest.approx(1.68, rel=0.02)


def test_the_tables_meet_where_the_butterworth_alignment_lives():
    """Above the B4 Qts there is no flat box without a peak and no peak without a small
    box; there the QB3 and the C4 are the same box, and that is what both tables show."""
    qb3 = sb._qb3_point(sb.QTS_B4)
    c4 = sb._c4_point(sb.QTS_B4)
    assert qb3[0] == pytest.approx(math.sqrt(2.0), rel=2e-3)
    assert qb3[1] == pytest.approx(1.0, abs=2e-3)
    assert c4[0] == pytest.approx(qb3[0], abs=3e-3)
    assert c4[1] == pytest.approx(qb3[1], abs=3e-3)


def test_the_sbb4_is_one_second_order_box_twice_over():
    """Keele's sub boom box: with h = 1 and alpha = 1 / (4 Qts^2) the fourth-order curve is
    exactly the square of one second-order high-pass at fs with Q = 2 Qts."""
    lr = 1.0 / (2.0 * math.sqrt(2.0))
    u = np.logspace(-1.2, 1.4, 401)
    for qts in (0.20, 0.28, lr, 0.45):
        alpha, h = sb._sbb4_point(qts)
        assert h == pytest.approx(1.0)
        assert alpha == pytest.approx(1.0 / (4.0 * qts * qts))
        section = u ** 2 / np.sqrt((1.0 - u ** 2) ** 2 + (u / (2.0 * qts)) ** 2)
        got = np.sqrt(10.0 ** (0.1 * _lossless(qts, alpha, h, u)))
        assert np.max(np.abs(got / (section ** 2) - 1.0)) < 1e-9
    flat_u = np.logspace(-0.7, 0.7, 601)
    assert sb._sbb4_point(lr)[0] == pytest.approx(2.0)
    assert float(np.max(_lossless(lr, *sb._sbb4_point(lr), flat_u))) < 1e-9
    assert float(np.max(_lossless(0.45, *sb._sbb4_point(0.45), flat_u))) > 0.05


def test_the_c4_buys_its_low_end_with_a_little_ripple():
    """The Chebyshev: the higher the Qts of the driver, the more of its peak the box can
    spend, and the further down the curve reaches. At Qts 0.55 the published numbers are a
    box of alpha 0.49, half a decibel of ripple and a bottom at 0.6 times fs."""
    qts = [q for q, _a, _h in sb.C4_TABLE]
    alpha = [a for _q, a, _h in sb.C4_TABLE]
    hh = [h for _q, _a, h in sb.C4_TABLE]
    ripple = [float(np.max(_lossless(q, a, h, np.logspace(-0.6, 0.4, 901))))
              for q, a, h in sb.C4_TABLE]
    assert all(b > a for a, b in zip(qts, qts[1:]))
    assert all(b < a for a, b in zip(alpha, alpha[1:]))
    assert all(b < a for a, b in zip(hh, hh[1:]))
    assert all(b > a for a, b in zip(ripple, ripple[1:]))
    assert ripple[0] < 0.01 and ripple[-1] > 0.5
    assert sb._c4_point(0.2) == sb.C4_TABLE[0][1:]      # outside the table: the nearest node
    assert sb._c4_point(1.2) == sb.C4_TABLE[-1][1:]
    a, h = sb._c4_point(0.55)
    assert a == pytest.approx(0.49, abs=0.03)
    assert _f3(0.55, a, h) == pytest.approx(0.60, rel=0.03)
    assert float(np.max(_lossless(0.55, a, h, np.logspace(-0.6, 0.4, 901)))) < 0.55


def test_the_passband_edge_is_where_the_curve_stops_wobbling():
    f = np.geomspace(sb.BAND_LO, sb.BAND_TOP, 201)
    assert sb.passband_edge({"freqs": f, "spl": np.zeros_like(f), "plateau": 0.0}, 0.5) \
        == pytest.approx(sb.BAND_LO)
    under = np.where(f < 60.0, -6.0, 0.0)
    assert 45.0 < sb.passband_edge({"freqs": f, "spl": under, "plateau": 0.0}, 0.5) < 70.0
    over = np.where(f < 60.0, 0.0, 3.0)
    assert sb.passband_edge({"freqs": f, "spl": over, "plateau": 0.0}, 0.5) \
        == pytest.approx(sb.BAND_TOP)
    below = np.where(f < 10.0, -20.0, 0.0)
    assert sb.passband_edge({"freqs": f, "spl": below, "plateau": 0.0}, 0.5) \
        == pytest.approx(sb.BAND_LO)
    high = {"freqs": np.array([2.0 * sb.BAND_TOP, 3.0 * sb.BAND_TOP]),
            "spl": np.zeros(2), "plateau": 0.0}
    assert sb.passband_edge(high, 0.5) == pytest.approx(sb.BAND_TOP)


def test_the_qc_search_does_not_choose_a_box_that_never_settles():
    """The edge of the passband is the score of the QC; a dead box, whose curve stays under
    its plateau to the top of the band, may not come out as the best one."""
    drv = KNOWN[0]
    vb, fb = sb.table_point(sb.Design(drv, box="vented", alignment="qc", power=100.0))
    assert vb > 0.0 and fb > 0.0
    band = sb.bandwidth(sb.built_design(sb.Design(drv, box="vented", alignment="manual",
                                                 vb=vb, fb=fb, ql=sb.QL_QC, power=100.0)))
    assert sb.passband_edge(band, sb.FLAT_RIPPLE) < sb.BAND_TOP


@pytest.mark.parametrize("name", ["qb3", "sbb4", "c4", "ebs", "qc"])
def test_every_published_alignment_fills_in_a_box_that_can_be_built(name):
    d = sb.built_design(sb.Design(DRV, box="vented", alignment=name, power=100.0))
    band = sb.bandwidth(d)
    assert d.vb > 0.0 and d.fb > 0.0
    assert band["f3"] > 0.0
    assert band["ripple"] < 3.0


def test_the_qc_is_counted_in_a_box_that_is_damped():
    """Riisbo's QC is counted with a Ql of about 15, which a plain cabinet is not, so the
    note has to be said - and it is not said when the box is as leaky as he assumed."""
    drv = next(d for d in KNOWN if d.qts <= 0.22 and d.size_inch >= 12.0)
    d = sb.align(sb.Design(drv, box="vented", alignment="qc", power=100.0))
    assert d.vb > 0.0
    assert d.fb > drv.fs                       # a low Qts driver: a small box, tuned high
    said = [w for w in sb.warnings(d) if "well-damped" in w]
    assert len(said) == 1 and str(round(sb.QL_QC)) in said[0]
    assert not [w for w in sb.warnings(d.with_(ql=sb.QL_QC)) if "well-damped" in w]
    assert not [w for w in sb.warnings(sb.Design(drv, box="sealed", alignment="qc"))
                if "well-damped" in w]


def test_the_ebs_reaches_deeper_than_the_flat_alignment():
    """The extended bass shelf of a driver with a Qts high enough for it: deeper than the
    flat box, with a top that stays flat, paid for with the air it asks for."""
    drv = next(d for d in KNOWN if 0.40 <= d.qts <= 0.60 and d.size_inch >= 12.0)
    ebs = sb.built_design(sb.Design(drv, box="vented", alignment="ebs", power=100.0))
    flat = sb.built_design(sb.Design(drv, box="vented", alignment="flat", power=100.0))
    be, bf = sb.bandwidth(ebs), sb.bandwidth(flat)
    assert be["f3"] < bf["f3"]
    assert be["ripple"] <= sb.EBS_RIPPLE + 0.1
    assert ebs.vb > flat.vb


def test_a_table_published_for_another_qts_says_so():
    soft = next(d for d in KNOWN if d.qts <= 0.15)
    note = sb.table_note(sb.Design(soft, box="vented", alignment="qb3"))
    assert "QB3" in note and "0.15" in note and "0.383" in note
    assert str(round(soft.qts, 3)) in note
    stiff = next(d for d in KNOWN if d.qts >= 0.50)
    assert "0.2" in sb.table_note(sb.Design(stiff, box="vented", alignment="sbb4"))
    assert sb.table_note(sb.Design(stiff, box="vented", alignment="c4")) == ""
    qc = sb.table_note(sb.Design(stiff, box="vented", alignment="qc"))
    assert "Ql" in qc and "published" not in qc       # the QC has another thing to say
    assert sb.table_note(sb.Design(stiff, box="sealed", alignment="flat")) == ""
    bare = Driver(name="No datasheet")
    assert sb.table_note(sb.Design(bare, box="vented", alignment="qb3")) == ""


def test_a_vented_alignment_of_a_well_damped_driver_is_not_refused():
    """A driver whose own Qts stands above the Qtc of the sealed box has no sealed box at
    all; a vented alignment still has to answer with a volume and a tuning, and not with the
    message of a sealed box the user never asked for."""
    soft = Driver(name="Soft", brand="Tested", size_inch=12.0, fs=30.0, qts=0.9, qes=1.014,
                  qms=8.0, vas=28.0, sd=200.0, xmax=6.0, re=5.0, spl=90.0)
    assert soft.qts > sb.QTC_FLAT
    for name in ("flat", "compact", "ebs", "qc"):
        d = sb.align(sb.Design(soft, box="vented", alignment=name, power=100.0))
        assert d.vb > 0.0 and d.fb > 0.0, name
        assert math.isfinite(d.vb) and math.isfinite(d.fb), name


def test_a_sealed_design_says_nothing_about_a_published_table():
    """The tables of the named designs are tables of vented boxes; a design that is sealed
    has no table to fall outside of, even with the alignment of a vented box still set."""
    stiff = next(d for d in KNOWN if d.qts >= 0.50)
    for name in ("qb3", "sbb4", "c4", "ebs", "qc"):
        assert sb.table_note(sb.Design(stiff, box="sealed", alignment=name)) == "", name



def _passband_removed(spl, freqs):
    """The curve in dB relative to its level far above the resonance."""
    return spl - spl[np.argmin(abs(freqs - 400.0))]


def test_the_vented_circuit_is_smalls_fourth_order_polynomial():
    """Small, JAES 1973: with the losses of the box gone the circuit is exactly his
    fourth-order high-pass, whatever the tuning."""
    drv = KNOWN[0]
    f = np.logspace(1, np.log10(200.0), 200)
    for vb, fb in ((20.0, 60.0), (40.0, 45.0)):
        d = sb.Design(drv, box="vented", alignment="manual", vb=vb, fb=fb, ql=1e9, qp=0,
                      filters=False)
        ud, up, u0, zb = sb.loop_currents(d, f, 1.0, filtered=False)
        spl = sb.pressure_spl(d, u0, f)
        h, al, qt, ql = fb / drv.fs, drv.vas / vb, drv.qts, d.ql_used
        t0 = 1.0 / math.sqrt(4 * math.pi ** 2 * drv.fs * fb)
        a1 = (ql + h * qt) / (math.sqrt(h) * ql * qt)
        a2 = (h + (al + 1 + h * h) * ql * qt) / (h * ql * qt)
        a3 = (h * ql + qt) / (math.sqrt(h) * ql * qt)
        s = 2j * math.pi * f * t0
        want = 20 * np.log10(abs(s ** 4 / (s ** 4 + a1 * s ** 3 + a2 * s ** 2 + a3 * s + 1)))
        got = spl - spl[-1] + want[-1]
        assert np.max(abs(got - want)) < 0.1


def test_the_passband_is_the_reference_efficiency_of_the_driver():
    """112.1 dB + 10 log eta0 at 1 W, half space: the textbook sensitivity of a driver."""
    for drv in KNOWN[:4]:
        d = sb.Design(drv, box="sealed", alignment="manual", vb=sb.sealed_volume(drv),
                      ql=1e9, filters=False, free_space=False)
        f = np.array([20.0 * drv.fs])
        ud, up, u0, zb = sb.loop_currents(d, f, 1.0, filtered=False)
        eta = 4 * math.pi ** 2 * drv.fs ** 3 * drv.vas * 1e-3 / (sb.C_AIR ** 3 * drv.qes)
        assert sb.pressure_spl(d, u0, f)[0] == pytest.approx(112.1 + 10 * math.log10(eta),
                                                              abs=0.5)


# ------------------------------------------------------------- a recessed front for a grille

def test_a_recessed_front_leaves_a_frame_for_a_grille_and_the_air_alone():
    r = 25.0
    plain, deep = VENTED.with_(fb=44.0, braces=False), VENTED.with_(fb=44.0, braces=False,
                                                                     recess=r)
    a, b = sb.cabinet(plain), sb.cabinet(deep)
    assert b["inner"] == a["inner"] and b["air"]["net"] == pytest.approx(a["air"]["net"])
    assert b["outer"][1] == pytest.approx(a["outer"][1] + r)
    assert b["outer"][0] == a["outer"][0] and b["outer"][2] == a["outer"][2]
    mans = sb.cabinet_manifolds(deep)
    whole = mf.Manifold.batch_boolean(mans, mf.OpType.Add)
    assert whole.volume() == pytest.approx(sum(m.volume() for m in mans), rel=1e-9)
    lo = np.asarray(whole.bounding_box(), dtype=float)[:3]
    assert lo[1] == pytest.approx(-r)                         # the frame runs on in front
    names = [it["name"] for it in sb.design_panels(deep)]
    front = mans[names.index("front")]
    assert np.asarray(front.bounding_box(), dtype=float)[1] == pytest.approx(0.0)   # where it was
    note = [it["note"] for it in sb.design_panels(deep) if it["name"] == "front"][0]
    bw, _bd, bh = b["inner"]
    assert f"{round(bw)} x {round(bh)} mm" in note and "25 mm" in note
    assert sb.clamp(deep.with_(joints="fingers")).recess == 0.0     # fingers end at the baffle
    assert sb.clamp(deep.with_(recess=500.0)).recess == sb.RECESS_MAX


def test_the_filters_have_the_phase_of_their_analog_prototypes():
    """The subsonic high-pass leads and the low-pass lags, as a Butterworth does: the high-pass
    is the low-pass with fc / s for s, not with j fc / f (which has the right magnitude and the
    mirrored phase). With the filters on, a vented sub still delays every frequency below its
    tuning: a negative group delay would mean the sound comes before the signal."""
    drv = find_driver("18DS115")
    d = sb.built_design(sb.Design(drv, box="vented", alignment="flat"))
    hp, lp = d.hipass_used, d.lowpass_used
    assert hp > 0 and lp > 0
    f = np.logspace(0.5, 3.0, 300)
    h = sb.filter_response(f, d)
    s = 1j * f
    want = np.ones_like(s)
    for p in np.exp(1j * np.pi * (2.0 * np.arange(sb.HIPASS_ORDER) + sb.HIPASS_ORDER + 1.0)
                    / (2.0 * sb.HIPASS_ORDER)):
        # 1 / B(hp / s) and 1 / B(s / lp), one pole at a time
        want = want * (s / hp) * (-1.0 / p) / (s / hp - 1.0 / p) / (s / lp - p)
    assert np.max(np.abs(np.abs(h) - np.abs(want))) < 1e-9
    assert np.max(np.abs(np.angle(h / want))) < 1e-6
    r = sb.response(drv, d, f)
    below = f < d.fb
    assert np.all(r["delay_ms"][below] > 0.0)



def test_the_summary_counts_the_drivers_of_an_isobaric_pair():
    driver = find_driver("12PS100")
    rows = dict(sb.summary(sb.Design(driver, count=2, isobaric="front_to_back")))
    assert rows["Drivers"].startswith("4 x ")
    assert "2" in rows["Drivers"]
    assert dict(sb.summary(sb.Design(driver)))["Drivers"] == "1"
