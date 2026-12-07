"""A two-way top: a woofer in its box, a horn driver on a waveguide and the network between.

``speaker_top`` adds the top half of a PA cabinet to the box of part 1: a compression driver
with its data, the printed waveguide it screws on, and the passive crossover that hands every
frequency to one of the two drivers. As in ``test_speaker_box`` and ``test_speaker_horn``
nothing here trusts the module with its own arithmetic.

*The data and the rules.* A hand-written driver entry survives text, unknown keys and nonsense
without losing the driver; a missing choice falls back to a value Volura can build; the
crossover frequency, the pattern frequency and the length of the waveguide follow their rules
unless the user sets them by hand.

*The network.* The LR2 and LR4 ladders reproduce their closed forms for a resistive load, are
flat together in their own polarity, and meet at -6 dB; a reversed branch opens the hole the
crossover is supposed to avoid. The L-pad keeps its input resistance while it takes its dB, and
the subsonic filter of the box stands in front of both branches.

*The sound.* One volt at the terminals of the woofer branch is one volt at the terminals of
the model of part 1; the offset of the horn driver is a delay without a change in level; the
finished curve stays finite, also for a driver whose numbers are all blank.

*The values of a search.* ``speaker_optimize`` may hand the builder better values for the very
same ladder; they come into the parts of the shop and into the curve that is built, never into
the gray curve of the books, and an answer that is not about this exact crossover is dropped.

*The measurements.* A driver whose FRD and ZMA were loaded plays and loads as the file says: the
measurement replaces the model of that driver, box and waveguide included, it rides along every
copy of the design without touching the keys of the geometry caches, and the search of a crossover
works on it like on anything else.

Run with:  python -m pytest tests/test_speaker_top.py
"""
import math
import os
import sys
from dataclasses import replace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import manifold3d as mf  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from volura import joints  # noqa: E402
from volura import speaker_baffle  # noqa: E402
from volura import speaker_box as sb  # noqa: E402
from volura import speaker_horn as sh  # noqa: E402
from volura import speaker_measure as smeas  # noqa: E402
from volura import speaker_optimize as so  # noqa: E402
from volura import speaker_top as st  # noqa: E402
from volura.speaker_drivers import Driver, find_driver  # noqa: E402
from volura.vector2d import polygon_area  # noqa: E402

#: an 8" woofer with round numbers and no datasheet sensitivity, so the model may not complain
#: about one (see `test_a_clean_top_has_nothing_to_complain_about`)
DRV = Driver(name="Test 8", brand="Tested", size_inch=8.0, fs=45.0, qts=0.5, qes=0.6, qms=4.0,
             vas=12.0, sd=230.0, xmax=3.5, re=6.0, le=0.4, pe=200.0, spl=0.0,
             cutout=183.0, frame=195.0, depth=95.0, bolts=4, bolt_circle=176.0, bolt_d=5.0)

#: a horn driver whose sensitivity is only a little above the woofer, so the pad of the design
#: stays within the ratings a resistor is wound in
CD = st.CompressionDriver(name="Test CD", brand="Tested", exit_mm=25.4, re=8.0, le=0.05,
                          fs=900.0, sens=92.0, f_min=1000.0, f_top=18000.0, power=40.0,
                          bolts=2, bolt_circle=76.0, body_d=120.0, depth=90.0)

BASE = st.Design(DRV, CD, box="sealed", alignment="manual", vb=35.0, qtc=0.7,
                 filters=False, power=20.0)
FLAT = BASE.with_(cd=replace(CD, sens=0.0))
VENT = BASE.with_(box="vented", fb=50.0, filters=True)
TINY = BASE.with_(th_h=40.0, th_v=40.0, length=st.LENGTH_MIN, fx=500.0)
RESP = st.response(BASE)
CURVES = ("spl", "spl_ideal", "woofer", "cd", "impedance")


def lr_transfer(order: str, branch: str, f, r: float = 8.0, fx: float = 1000.0):
    """the transfer of one LR ladder of `st._LR` in front of the resistance `r`."""
    w0 = 2.0 * math.pi * fx
    elems = [(("s" if i % 2 == 0 else "p"), kind,
              g * r / w0 if kind == "L" else g / (w0 * r))
             for i, (g, kind) in enumerate(st._LR[order][branch])]
    h, _z = st.ladder(elems, complex(r), 2.0 * np.pi * np.asarray(f, dtype=float))
    return h


def lr_closed(order: str, branch: str, f, fx: float = 1000.0):
    """the textbook transfer of the same ladder, for a load that is exactly `r`."""
    s = 1j * np.asarray(f, dtype=float) / fx
    if order == "LR2":
        base = (1.0 + s) ** 2
        return 1.0 / base if branch == "lp" else s ** 2 / base
    den = (1.0 + st.SQRT2 * s + s * s) ** 2
    return 1.0 / den if branch == "lp" else s ** 4 / den


def in_e12(value: float) -> bool:
    """whether this is one of the values capacitors and resistors are made in."""
    if not value > 0:
        return True
    k = 10.0 ** math.floor(math.log10(value))
    return any(abs(value - m * k) <= 1e-9 * k for m in st.E12 + (10.0,))


def branch_sum_dip(design: st.Design, reverse: bool) -> float:
    """the dip of the two branches, this time with the chosen polarity of the horn branch."""
    r = st.response(design)
    f = r["freqs"]
    lo = st.woofer_pressure(design, f) * st.network(f, design)["h_lp"] * r["volts"]
    hi = st.cd_pressure(design, f) * st.network(f, design)["h_hp"] * r["volts"]
    spl = st._spl(lo - hi if reverse else lo + hi)
    near = (f >= r["fx"] / 2.0) & (f <= 2.0 * r["fx"])
    return max(0.0, float(st.plateau(f, spl, design) - np.min(spl[near])))


# ------------------------------------------------------------------ the drivers and rules

def test_a_hand_written_driver_entry_survives_what_a_hand_types():
    cd = st.CompressionDriver.from_dict({"name": "A", "brand": None, "exit_mm": "25.4",
                                         "re": 6.2, "bolts": "4.8", "depth": "geen",
                                         "onbekend": 1})
    assert cd.name == "A" and cd.brand == ""
    assert cd.exit_mm == pytest.approx(25.4) and cd.re == pytest.approx(6.2)
    assert cd.bolts == 4 and cd.depth == 0.0

    text = st.cds_to_json([cd])
    assert st.cds_from_json(text)[0].to_dict() == cd.to_dict()
    assert st.cds_from_json("") == []
    assert st.cds_from_json("geen json") == []
    assert st.cds_from_json('{"name": "geen lijst"}') == []
    assert st.cds_from_json('[{"name": ""}, "geen dict"]') == []

    known = st.known_cd()
    assert [d.name for d in known] == [d.name for d in st.KNOWN_CD]
    known[0].sens = 0.0
    assert st.default_cd().sens > 0
    assert st.find_cd("nope") is None
    extra = st.CompressionDriver(name="Extra")
    assert st.find_cd("Extra", [extra]).name == "Extra"


def test_a_name_volura_does_not_know_falls_back_to_the_default_of_that_choice():
    d = st.Design(DRV, CD, wiring="triode", box="keuken", order="LR8", space="none",
                  port_side="ceiling", alignment="magic")
    assert d.wiring == "parallel" and d.box == "vented" and d.order == "LR4"
    assert d.space == "half" and d.port_side == "bottom" and d.alignment == "flat"


def test_a_number_that_is_no_number_is_refused():
    with pytest.raises(ValueError):
        st.Design(DRV, CD, fx="duizend")
    with pytest.raises(ValueError):
        st._num("40,5", "Vb")             # the fields hold numbers, not locale text
    assert st._num("40", "Vb") == 40.0
    assert st._num(40.5, "Vb") == 40.5


def test_the_settings_are_clamped_to_the_band_a_top_can_be_built_from():
    d = st.Design(DRV, CD, count=9, box="keuken", port_count=9, th_h=5.0, th_v=200.0,
                  f_ctrl=1.0, length=-1.0, fx=-5.0, pad=99.0, cd_offset=-2.0,
                  vb=-1.0, power=-1.0, space="none")
    c = st.clamp(d)
    assert c.count == 4 and c.box == "vented" and c.port_count == 4
    assert c.th_h == st.TH_H_MIN and c.th_v == st.TH_V_MAX
    assert c.f_ctrl == st.F_CTRL_MIN and c.length == 0.0 and c.fx == 0.0
    assert c.pad == st.PAD_MAX and c.cd_offset == 0.0
    assert c.vb == 0.0 and c.power == 0.0 and c.space == "half"

    big = st.clamp(d.with_(length=900.0, fx=9000.0, cd_offset=900.0, f_ctrl=90000.0))
    assert big.length == st.LENGTH_MAX and big.fx == st.FX_MAX
    assert big.cd_offset == st.OFFSET_MAX and big.f_ctrl == st.FREQ_TOP


def test_the_rules_fill_the_settings_the_user_left_on_zero():
    low = st.Design(DRV, replace(CD, f_min=1420.0), box="vented",
                    alignment="manual", fb=40.0)
    assert low.fx_used == 1500.0
    assert low.f_ctrl_used == 1500.0
    assert low.hipass_used == pytest.approx(sb.HIPASS_FACTOR * 40.0)
    assert st.Design(DRV, replace(CD, f_min=0.0)).fx_used == st.FX_DEFAULT
    assert st.Design(DRV, CD, box="sealed", alignment="manual", vb=30.0,
                    filters=False).hipass_used == 0.0
    assert BASE.with_(power=0.0).power_used == DRV.pe
    assert BASE.power_used == 20.0


def test_with_makes_a_copy_and_keeps_the_rest_of_the_design():
    d = BASE.with_(vb=50.0, box="sealed", pad=3.0)
    assert d.vb == 50.0 and d.box == "sealed" and d.pad == 3.0
    assert d.qtc == BASE.qtc and d.cd is BASE.cd and d.driver is BASE.driver


# ----------------------------------------------------------------------- the waveguide

def test_the_waveguide_holds_its_pattern_where_the_design_asks():
    d = BASE.with_(f_ctrl=1000.0)
    wg = st.waveguide(d)
    assert wg["f_ctrl"] == 1000.0
    rule_h = st.mouth_width(d.th_h, 1000.0)
    rule_v = st.mouth_width(d.th_v, 1000.0)
    want = max(st.rule_length(wg["r0"], d.th_h, rule_h),
               st.rule_length(wg["r0"], d.th_v, rule_v))
    assert wg["L"] == pytest.approx(min(st.LENGTH_MAX, max(st.LENGTH_MIN, want)))
    assert wg["rule_w"] == pytest.approx(2.0 * 500.0 * rule_h)
    assert wg["rule_h"] == pytest.approx(2.0 * 500.0 * rule_v)
    assert wg["throat_area"] == pytest.approx(math.pi * wg["r0"] ** 2 * 1e-6)
    assert wg["mouth_area"] == pytest.approx(st.superellipse_area(
        wg["mouth_w"] / 2.0, wg["mouth_h"] / 2.0, st.N_MOUTH) * 1e-6)

    previous = 0.0
    for z, _a, _b, _n, area in wg["table"]:
        assert z >= 0.0 and area > 0.0 and area >= previous * (1.0 - 1e-12)
        previous = area

    short = st.waveguide(d.with_(length=120.0))
    assert short["L"] == 120.0
    assert short["mouth_w"] <= wg["rule_w"] and short["mouth_h"] <= wg["rule_h"]
    assert short["mouth_area"] > wg["throat_area"]

    z = st.waveguide_load(wg, np.array([1000.0, 5000.0]))
    assert np.all(np.isfinite(z)) and np.all(np.real(z) > 0.0)
    assert 0.0 < st.waveguide_cutoff(d) < d.fx_used


# ------------------------------------------------------------------- the crossover tables

def test_the_crossover_ladders_are_the_exact_linkwitz_riley_filters():
    f = np.concatenate((np.array([1000.0]), np.geomspace(50.0, 20000.0, 240)))
    for order in st.ORDERS:
        lp = lr_transfer(order, "lp", f)
        hp = lr_transfer(order, "hp", f)
        assert np.max(abs(lp - lr_closed(order, "lp", f))) < 1e-12
        assert np.max(abs(hp - lr_closed(order, "hp", f))) < 1e-12
        assert 20.0 * math.log10(abs(lp[0])) == pytest.approx(-6.0206, abs=0.001)
        assert 20.0 * math.log10(abs(hp[0])) == pytest.approx(-6.0206, abs=0.001)

        right = lp - hp if order == "LR2" else lp + hp
        wrong = lp + hp if order == "LR2" else lp - hp
        assert np.max(abs(abs(right) - 1.0)) < 1e-8
        assert np.min(abs(wrong)) < 1e-8


def test_the_ladder_uses_the_resistance_behind_it_to_size_its_components():
    for order in st.ORDERS:
        p = st.parts(FLAT.with_(order=order))
        assert p["fx"] == pytest.approx(FLAT.fx_used)
        assert p["woofer_ohm"] == pytest.approx(DRV.re)
        assert p["cd_ohm"] == pytest.approx(CD.re)
        w0 = 2.0 * math.pi * p["fx"]
        for branch, r in (("lp", p["woofer_ohm"]), ("hp", p["cd_ohm"])):
            ideal = p[branch]
            assert len(ideal) == len(st._LR[order][branch])
            for i, ((pos, kind, value), (g, wanted)) in enumerate(
                    zip(ideal, st._LR[order][branch])):
                assert pos == ("s" if i % 2 == 0 else "p")
                assert kind == wanted
                assert value == pytest.approx(
                    g * r / w0 if kind == "L" else g / (w0 * r))

    parallel = st.parts(FLAT.with_(count=2, wiring="parallel"))
    series = st.parts(FLAT.with_(count=2, wiring="series"))
    assert parallel["woofer_ohm"] == pytest.approx(DRV.re / 2.0)
    assert series["woofer_ohm"] == pytest.approx(DRV.re * 2.0)


def test_the_rounded_components_are_the_values_the_shop_has():
    p = st.parts(FLAT.with_(order="LR4"))
    for branch in ("lp_real", "hp_real"):
        for _pos, kind, value in p[branch]:
            assert value > 0.0
            if kind == "L":
                assert abs(value * 1e5 - round(value * 1e5)) < 1e-9
            else:
                assert in_e12(value)


# ----------------------------------------------------------------- pad, Zobel and numbers

def test_the_pad_takes_its_decibels_without_changing_the_load():
    d = BASE.with_(pad=6.0)
    pad = st.pad_of(d)
    r = CD.re
    n = 10.0 ** (6.0 / 20.0)
    assert pad["series"] == pytest.approx(r * (n - 1.0) / n)
    assert pad["parallel"] == pytest.approx(r / (n - 1.0))

    load = 1.0 / (1.0 / r + 1.0 / pad["parallel"])
    h, z = st.ladder([("s", "R", pad["series"])], load,
                     2.0 * np.pi * np.array([1000.0, 5000.0]))
    assert np.all(abs(h) == pytest.approx(10.0 ** (-6.0 / 20.0)))
    assert np.all(abs(z) == pytest.approx(r))

    assert st.pad_of(FLAT.with_(pad=0.0))["db"] == 0.0
    assert st.pad_db(BASE.with_(pad=st.PAD_MAX + 10.0)) == st.PAD_MAX


def test_the_attenuation_is_the_difference_between_the_two_sensitivities():
    model = sb.model_sensitivity(st.box_design(FLAT))
    matched = st.Design(DRV, replace(CD, sens=model + 5.0), box=FLAT.box,
                        alignment=FLAT.alignment, vb=FLAT.vb, qtc=FLAT.qtc,
                        filters=False, power=20.0)
    assert st.pad_need(matched) == pytest.approx(5.0)
    assert st.pad_need(BASE) == pytest.approx(RESP["pad_need"])
    assert RESP["pad_db"] == pytest.approx(RESP["pad_need"])


def test_the_components_say_what_resistors_must_take():
    rows = st.elements(BASE.with_(pad=6.0, zobel=True, order="LR4"))
    lc = [r for r in rows if r["what"] in ("Coil", "Capacitor")]
    resistors = [r for r in rows if r["what"] == "Resistor"]
    assert len(lc) == 8
    assert len(resistors) == 2
    assert [r for r in rows if r["what"] == "Zobel network"]
    assert all(row["value"].strip() and "{" not in row["value"] for row in rows)
    assert all(row["watts"] == 0.0 and row["rating"] == 0.0 for row in lc)
    assert all(row["watts"] > 0.0 and row["rating"] in st.POWER_RATINGS
               for row in resistors)
    assert max(row["watts"] for row in resistors) == pytest.approx(
        st.pad_of(BASE.with_(pad=6.0))["watts_series"])

    too_much = [r for r in st.elements(BASE.with_(pad=24.0, zobel=False, power=300.0))
                if r["what"] == "Resistor"]
    assert any(r["rating"] == 0.0 for r in too_much)
    assert st.fmt("L", 0.0001234) == "0.12 mH"
    assert st.fmt("C", 2.2e-5) == "22.0 uF"
    assert st.fmt("R", 6.8) == "6.8 ohm"


def test_the_rounding_is_the_series_and_rating_of_the_shop():
    assert st.preferred(-1.0) == 0.0 and st.preferred(0.0) == 0.0
    assert st.preferred(1.51) == pytest.approx(1.5)
    assert st.preferred(7.1) == pytest.approx(6.8)
    assert st.coil(0.0) == 0.0
    assert st.coil(0.0001234) == pytest.approx(0.00012)
    assert st.rating(0.0) == 5.0 and st.rating(4.0) == 5.0
    assert st.rating(5.0) == 5.0 and st.rating(5.1) == 10.0
    assert st.rating(51.0) == 0.0
    assert st.nominal(0.0) == st.NOMINALS[-1]
    assert st.nominal(3.2) == 4.0 and st.nominal(6.4) == 8.0


# ------------------------------------------------------------------- the parts of the shop

def test_the_ideal_parts_are_the_default_and_ignore_the_shop():
    """With the wire and the winding off nothing of the shop is looked at: the core, the kind of
    capacitor and the crest factor may be nonsense, the top is still the ideal one."""
    odd = BASE.with_(wire=0.0, core="iron", cap_type="mica", crest=-5.0)
    assert odd.lossy is False
    for key in CURVES:
        assert np.array_equal(RESP[key], st.response(odd)[key])
    rows = st.elements(odd.with_(pad=6.0, zobel=True, order="LR4"))
    assert len(rows) > 6
    assert all(row["dcr"] == 0.0 and row["esr"] == 0.0 and row["wire"] == 0.0
               and row["volts"] == 0.0 and row["v_rating"] == 0.0 for row in rows)
    assert all(row["watts"] == 0.0 and row["rating"] == 0.0
               for row in rows if row["what"] != st.WHAT_LABELS["R"])


def test_the_wire_of_a_coil_is_the_resistance_of_that_wire():
    """A coil is a length of copper, so a thinner wire is at once longer and thinner and costs
    more ohm. The number is the one a meter shows, so it is checked on the wire and not with a
    constant of the module."""
    assert st.coil_dcr(1e-3, 0.5) > st.coil_dcr(1e-3, 2.0) > 0.0
    assert st.coil_dcr(2e-3, 1.0) > st.coil_dcr(1e-3, 1.0) > 0.0
    assert st.coil_dcr(1e-3, 1.0, "ferrite") == pytest.approx(
        st.coil_dcr(1e-3, 1.0) * st.CORE_DCR_FACTOR)
    # the optimum (Brooks-shaped) air coil is a little better than the ones on sale, never far
    # off: a 1.0 mH air coil in 1.0 mm wire is sold at about 0.55 ohm and a 10 mH one in 1.4 mm
    # at about 1.1 ohm (Jantzen, Intertechnik); the optimum lies 0-20 % under that
    assert 0.44 <= st.coil_dcr(1e-3, 1.0) <= 0.56
    assert 0.90 <= st.coil_dcr(10e-3, 1.4) <= 1.15


def test_the_coil_that_is_wound_has_the_inductance_it_is_wound_for():
    """The winding `_coil_turns` finds, put back into the formula of Wheeler for a multilayer
    air coil, `L = 0.8 N^2 r^2 / (6 r + 9 l + 10 c)` (microhenry, inch), gives the inductance
    that was asked: a radius solved wrong gives a wire of the wrong length."""
    for value, wire in ((0.22e-3, 0.8), (1e-3, 1.0), (3.3e-3, 1.4), (10e-3, 1.4)):
        turns, metre = st._coil_turns(value, wire)
        n = int(round(math.sqrt(turns)))
        side = n * wire * 1e-3 / st.INCH
        r = metre / (2.0 * math.pi * turns * st.INCH)
        l_us = 0.8 * turns ** 2 * r ** 2 / (6.0 * r + 9.0 * side + 10.0 * side)
        assert l_us == pytest.approx(value * 1e6, rel=1e-6), (value, wire)


def test_a_coil_without_wire_is_no_resistance():
    # nothing to wind, or no wire to wind it with, is no resistance and no crash either
    assert st.coil_dcr(0.0) == 0.0 and st.coil_dcr(-1e-3, 1.0) == 0.0
    assert st.coil_dcr(1e-3, 0.0) == 0.0 and st.coil_dcr(float("nan")) == 0.0
    assert st.esr("film") < st.esr("electrolytic") and st.esr("mica") == st.esr("film")


def test_the_wire_of_a_coil_takes_level_off_like_a_resistance_does():
    """The one place where a loss may be written down exactly: a coil in front of a resistance is
    a divider, and the wire of that coil is simply more ohm in the upper arm."""
    f = np.array([80.0, 400.0, 1500.0])
    w = 2.0 * np.pi * f
    for value, wire in ((1.8e-3, 0.5), (0.33e-3, 1.0), (0.1e-3, 2.0)):
        dcr = st.coil_dcr(value, wire)
        assert np.allclose(st.ladder([("s", "L", value)], 6.0, w)[0],
                           6.0 / (6.0 + 1j * w * value), rtol=1e-12)
        real = st.ladder([("s", "L", value)], 6.0, w, [dcr])[0]
        assert np.allclose(abs(real), 6.0 / np.abs(6.0 + dcr + 1j * w * value), rtol=1e-12)
    assert np.allclose(st.ladder([("s", "L", value)], 6.0, w, [0.0])[0],
                       st.ladder([("s", "L", value)], 6.0, w)[0], rtol=1e-12)
    # the winding of a capacitor stands in series with it, also when it hangs in parallel
    c, e = 12e-6, st.esr("electrolytic")
    assert np.allclose(st.ladder([("p", "C", c)], 6.0, w, [e])[1],
                       1.0 / (1.0 / (e - 1j / (w * c)) + 1.0 / 6.0), rtol=1e-12)


def test_a_top_of_real_parts_is_quieter_by_about_the_wire_of_its_coils():
    d = BASE.with_(lossy=True, wire=0.5)
    f = np.array([120.0, 200.0, 400.0])
    quiet = st.response(d, freqs=f)["spl"] - st.response(BASE, freqs=f)["spl"]
    assert np.all(quiet < 0.0)
    p = st.parts(d)
    dcr = sum(loss for (pos, kind, _v), loss in zip(p["lp_real"], p["lp_real_loss"])
              if pos == "s" and kind in ("L", "LR"))
    want = 20.0 * math.log10(p["woofer_ohm"] / (p["woofer_ohm"] + dcr))
    assert dcr > 0.5 and quiet[0] == pytest.approx(want, abs=0.15)
    # and it grows towards the crossover, where the coil has to carry everything
    assert quiet[1] < quiet[0]
    # the same design with the switch off is the ideal top again, sample for sample
    assert np.array_equal(st.response(BASE, freqs=f)["spl"],
                          st.response(d.with_(lossy=False), freqs=f)["spl"])


def test_a_capacitor_is_bought_for_the_voltage_that_stands_over_it():
    """A capacitor takes the voltage of the whole branch at the frequency where its own
    resistance is biggest, which for a series capacitor is far below the crossover; the rating to
    order follows from the peak of that voltage, not from its RMS value."""
    d = BASE.with_(lossy=True, power=120.0)
    p, pw = st.parts(d), st.part_power(d)
    crest = 10.0 ** (st.CREST_DEFAULT / 20.0)
    for branch in ("lp", "hp"):
        values = {i: value for i, (_pos, kind, value) in enumerate(p[branch + "_real"])
                  if kind == "C"}
        caps = [row for row in pw[branch] if row["kind"] == "C"]
        assert caps and len(caps) == len(values)
        for row in caps:
            w = 2.0 * math.pi * row["freq"]
            assert row["volts"] == pytest.approx(row["amps"] / (w * values[row["index"]]),
                                                 rel=0.02)
            assert row["peak"] == pytest.approx(row["volts"] * crest)
            assert row["watts"] == pytest.approx(row["amps"] ** 2 * st.esr("film"), rel=1e-6)
    rows = [row for row in st.elements(d) if row["what"] == st.WHAT_LABELS["C"]]
    assert rows and all(row["esr"] == pytest.approx(st.esr("film")) for row in rows)
    assert {row["v_rating"] for row in rows} == {
        st.v_rating(row["peak"] * st.VOLTAGE_MARGIN) for row in pw["lp"] + pw["hp"]
        if row["kind"] == "C"}
    assert all(row in st.VOLTAGE_RATINGS for row in {r["v_rating"] for r in rows})


def test_the_rating_of_a_capacitor_is_the_smallest_that_holds():
    assert st.v_rating(0.0) == st.VOLTAGE_RATINGS[0]
    assert st.v_rating(40.0) == 50.0 and st.v_rating(50.1) == 63.0
    assert st.v_rating(390.0) == 400.0 and st.v_rating(400.1) == 0.0
    assert st.v_rating(float("nan")) == 0.0


def test_the_pad_resistors_are_bought_for_what_the_amplifier_puts_in_them():
    """With the ideal parts the worst case of `pad_of` is all one knows about the power in front
    of the pad; with the losses of the shop on the ladder is solved and the two resistors are
    bought for what really burns in them, which is a small part of that."""
    for d in (BASE.with_(pad=6.0), BASE.with_(pad=6.0, lossy=True, wire=0.4, power=120.0)):
        rows = [row for row in st.elements(d) if row["what"] == st.WHAT_LABELS["R"]]
        assert [row["watts"] for row in rows] == list(st.pad_watts(d))
        assert [row["rating"] for row in rows] == [st.rating(w) for w in st.pad_watts(d)]
    real = BASE.with_(pad=6.0, lossy=True, wire=0.4, power=120.0)
    worst = [st.pad_of(real)["watts_series"], st.pad_of(real)["watts_parallel"]]
    assert list(st.pad_watts(real.with_(lossy=False))) == worst
    burn = st.pad_watts(real)
    assert burn[0] < worst[0] and burn[1] < worst[1]
    # the heat of `part_power` is taken as it is when it is already there
    assert st.pad_watts(real, st.part_power(real)) == pytest.approx(burn)
    # and a top without a pad has no resistor to buy a wattage for, lossy or not
    assert st.pad_watts(FLAT) == (0.0, 0.0)
    assert st.pad_watts(FLAT.with_(lossy=True)) == (0.0, 0.0)


def test_a_higher_crest_factor_asks_for_a_higher_capacitor():
    """The peak is what a capacitor is bought for, so a design whose music has bigger peaks asks
    for a bigger capacitor, and one that counts with no peak at all comes away smaller."""
    def caps(**changes):
        rows = st.elements(BASE.with_(lossy=True, power=120.0, **changes))
        return [row["v_rating"] for row in rows if row["what"] == st.WHAT_LABELS["C"]]

    low, high = caps(crest=st.CREST_MIN), caps(crest=18.0)
    assert len(low) == len(high) > 0
    assert all(a <= b for a, b in zip(low, high))
    assert max(high) > max(low)


def test_a_pair_of_woofers_shares_the_wire_of_its_coils():
    """The ladder hangs behind the terminals of the box, so a pair of woofers asks for another
    filter and therefore for other coils; what does not change is that the wire of a coil is the
    resistance of that wire, and a pair, whose coils are smaller, winds them in no more copper."""
    d = BASE.with_(lossy=True, wire=0.5, power=120.0)
    pair = d.with_(count=2, wiring="parallel")

    def dcrs(design):
        return sorted(row["dcr"] for row in st.elements(design)
                      if row["what"] == st.WHAT_LABELS["L"])

    one, two = dcrs(d), dcrs(pair)
    assert len(one) == len(two) == 4 and all(x > 0.0 for x in two)
    assert all(b <= a + 1e-9 for a, b in zip(one, two))
    f = np.array([200.0])
    for design in (d, pair):
        quiet = (st.response(design, freqs=f)["spl"]
                 - st.response(design.with_(lossy=False), freqs=f)["spl"])
        assert quiet[0] < 0.0, design.count


def test_a_top_without_amplifier_power_has_nothing_to_burn():
    """A datasheet that does not say what the driver takes and no amplifier power filled in
    either: there is nothing to count with, and neither the table nor the list falls over that."""
    quiet = replace(BASE.driver, pe=0.0)
    d = BASE.with_(driver=quiet, power=0.0)
    assert d.power_used == 0.0
    for flag in (False, True):
        rows = st.elements(d.with_(lossy=flag))
        assert rows
        assert all(row["watts"] == 0.0 and row["v_rating"] == 0.0 for row in rows)
        coils = [row for row in rows if row["what"] == st.WHAT_LABELS["L"]]
        assert coils
        if flag:
            assert all(row["dcr"] > 0.0 for row in coils)
        else:
            assert all(row["dcr"] == 0.0 for row in coils)
        # the resistors of the pad keep the smallest rating that is wound, as they always did
        assert all(row["rating"] == st.POWER_RATINGS[0] for row in rows
                   if row["what"] == st.WHAT_LABELS["R"])
    # nothing burns, so nothing is said about burn or about the voltage a capacitor must hold;
    # what the wire of the coils costs in level is said anyway, because that needs no power
    assert not [w for w in st.warnings(d.with_(lossy=True))
                if "burns" in w or "voltage over a capacitor" in w]


def test_choices_the_shop_does_not_sell_fall_back_on_the_defaults():
    """A document from an earlier version, or one typed by hand: a wire out of the range of the
    dialog is made the nearest one that exists, and a core or a capacitor that is neither is
    dropped; the ideal design is untouched by any of this."""
    d = st.clamp(BASE.with_(lossy=True, wire=99.0, crest=-3.0, core="cheese", cap_type="oil"))
    assert d.wire == st.WIRE_MAX and d.crest == st.CREST_MIN
    assert d.core == "air" and d.cap_type == "film"
    d = st.clamp(BASE.with_(lossy=True, wire=0.01, crest=99.0))
    assert d.wire == st.WIRE_MIN and d.crest == st.CREST_MAX
    kept = st.clamp(BASE.with_(lossy=True, wire=1.5, crest=9.0, core="ferrite",
                               cap_type="electrolytic"))
    assert (kept.wire, kept.crest, kept.core, kept.cap_type) == (1.5, 9.0, "ferrite",
                                                                "electrolytic")
    plain = st.clamp(BASE)
    assert (plain.wire, plain.crest, plain.core, plain.cap_type) == (
        st.WIRE_DEFAULT, st.CREST_DEFAULT, "air", "film")


# --------------------------------------------------------------------- the network solver

def test_the_subsonic_filter_stands_in_front_of_both_branches():
    fc = VENT.hipass_used
    f = np.array([fc * 0.25, fc, fc * 2.0, fc * 4.0])
    pre = st.prefilter(f, VENT)
    assert fc > 0.0
    assert np.all(np.diff(abs(pre)) > 0.0)
    assert abs(pre[0]) < 0.01 and abs(abs(pre[1]) - 1.0 / math.sqrt(2.0)) < 0.01
    assert abs(pre[-1]) > 0.99

    off = VENT.with_(filters=False)
    assert np.all(abs(st.prefilter(f, off)) == pytest.approx(1.0))
    n0, n1 = st.network(f, off), st.network(f, VENT)
    for branch in ("h_lp", "h_hp"):
        assert np.allclose(n1[branch], pre * n0[branch], rtol=1e-12, atol=0.0)

    assert st.Design(DRV, CD, box="vented", alignment="manual", fb=40.0,
                     hipass=100.0).hipass_used == 100.0


def test_the_box_of_the_woofer_carries_the_crossover_instead_of_its_own_filters():
    bd = st.box_design(BASE.with_(filters=True))
    assert bd.kind == "bass"
    assert bd.kind in sb.KINDS
    assert bd.filters is False
    assert bd.lowpass_used == 0.0
    assert bd.hipass_used == 0.0
    assert bd.count == BASE.count


def test_the_box_of_the_woofer_is_worked_out_once_for_one_design(monkeypatch):
    """Part 1 has to search for the volume and the tuning a design does not carry, and one curve of
    the top asks for that same box from five sides at once. The answer is remembered, so that the
    search behind a button costs one alignment and not five - and a design that does carry its
    volume gets its box from that one instead."""
    calls = []
    real = sb.align

    def counting(design):
        calls.append(design)
        return real(design)

    monkeypatch.setattr(sb, "align", counting)
    st._TOP_BOXES.clear()
    empty = BASE.with_(vb=0.0)
    first = st.box_design(empty)
    assert calls, "a design without a volume lets part 1 look for one"
    for _ in range(4):
        assert st.box_design(empty) is first, "the box of a design is the same box"
    assert len(calls) == 1, "remembered, not searched again"
    assert st.box_design(empty, aligned=False) is not first, "another question, another answer"
    assert st.box_design(BASE).vb == pytest.approx(BASE.vb)
    assert len(calls) == 1, "a design that carries its volume is never aligned at all"
    assert st.box_design(empty.with_(vb=12.0)) is not first, "another volume, another box"
    assert len(calls) == 1, "and that one carries its volume too"


# ---------------------------------------------------------------------- the two branches

def test_one_volt_at_the_woofers_is_one_volt_at_the_model_of_part_1():
    bd = st.box_design(FLAT)
    e = sb.elements(bd)
    want = sb.model_sensitivity(bd) + 20.0 * math.log10(1.0 / math.sqrt(e["re_amp"]))
    p = st.woofer_pressure(FLAT, np.array([400.0]))[0]
    assert 20.0 * math.log10(abs(p) / sb.P_REF) == pytest.approx(want, abs=0.1)

    f = np.array([1000.0, 2000.0])
    one = st.response(BASE, freqs=f, volts=1.0)
    two = st.response(BASE, freqs=f, volts=2.0)
    assert np.all(two["spl"] - one["spl"] == pytest.approx(20.0 * math.log10(2.0), abs=1e-9))


@pytest.mark.parametrize("design", (FLAT, VENT.with_(filters=False),
                                    FLAT.with_(count=2, wiring="series"),
                                    FLAT.with_(count=2, wiring="parallel")))
def test_the_woofer_branch_is_the_curve_of_part_1_over_the_whole_low_band(design):
    """Part 1 drives the cone from a voltage, so its curve per volt has no notch at the peak of
    the impedance: the woofer branch must follow it at every frequency, the resonance too."""
    bd = st.box_design(design)
    e = sb.elements(bd)
    f = np.geomspace(15.0, 400.0, 120)
    _ud, _up, u0, _zb = sb.loop_currents(bd, f, 1.0, filtered=False)
    part1 = sb.pressure_spl(bd, u0, f) - 10.0 * math.log10(e["re_amp"])
    mine = 20.0 * np.log10(np.abs(st.woofer_pressure(design, f)) / sb.P_REF)
    assert np.max(np.abs(mine - part1)) < 0.05


def test_the_offset_of_the_horn_driver_is_a_delay_and_nothing_else():
    f = np.array([2000.0, 4000.0])
    a = st.cd_pressure(BASE, f)
    b = st.cd_pressure(BASE.with_(cd_offset=17.0), f)
    assert np.all(abs(b) == pytest.approx(abs(a), rel=1e-12))
    want = -2.0 * math.pi * f * 0.017 / st.C_AIR
    assert np.allclose(np.angle(b / a), want, atol=1e-9)


def test_the_branches_need_their_own_polarity_to_stay_together():
    for order in st.ORDERS:
        d = BASE.with_(order=order)
        right = st.response(d)["dip"]
        wrong = branch_sum_dip(d, order != "LR2")
        assert right <= st.DIP_WARN
        assert wrong > right + 2.0
        assert wrong > st.DIP_WARN


def test_the_finished_top_is_a_finite_curve_at_its_own_level():
    assert all(np.all(np.isfinite(RESP[key])) for key in CURVES)
    assert 80.0 < RESP["sensitivity"] < 90.0
    assert RESP["z_min"] > 0.0 and RESP["z_nominal"] in st.NOMINALS
    assert RESP["dip"] <= st.DIP_WARN
    assert RESP["pad_db"] == pytest.approx(
        CD.sens - sb.model_sensitivity(st.box_design(BASE)))


def test_the_top_carries_the_maximum_and_the_timing_of_both_drivers():
    for key in ("max_spl", "max_spl_v", "max_spl_gain", "max_spl_limit", "phase_deg",
                "delay_ms"):
        assert key in RESP
    assert all(np.all(np.isfinite(RESP[key]))
               for key in ("max_spl", "max_spl_v", "max_spl_gain", "phase_deg", "delay_ms"))
    assert RESP["max_spl_limit"].size == RESP["freqs"].size
    assert RESP["max_spl_text"]


def test_the_maximum_of_a_top_stands_where_a_driver_of_its_own_gives_out():
    """The ceiling is the voltage at which the branch that rules reaches what it cannot take:
    the cone its Xmax, either coil the wattage it is wound for. A top has two drivers, so it
    is the branch of each one that has to be looked at, and not the level of the sum."""
    for design in (BASE, VENT):
        r = st.response(design)
        f, net = r["freqs"], st.network(r["freqs"], design)
        bd = st.box_design(design)
        e = sb.elements(bd)
        v = np.asarray(r["max_spl_v"], dtype=float)
        uw = np.abs(net["h_lp"]) * v
        limits = (("excursion", st.woofer_excursion(design, f) * uw / math.sqrt(e["re_amp"]),
                   DRV.xmax),
                  ("woofer", uw ** 2 / e["re_amp"], sb.power_ceiling(bd)),
                  ("cd", np.abs(net["h_hp"]) ** 2 * v ** 2 / CD.re, CD.power))
        got = np.asarray(r["max_spl_limit"], dtype=str)
        for key, curve, want in limits:
            where = got == key
            if np.any(where):
                assert curve[where] == pytest.approx(want, rel=1e-9), key


def test_the_ceiling_of_a_top_belongs_to_the_cabinet_and_not_to_the_knob():
    """Twice the volts is 6 dB more of everything: the voltage that reaches a limit stays the
    same, because a top is as linear as the two models it is built of."""
    a = st.response(BASE, volts=st.SENS_VOLTS)
    b = st.response(BASE, volts=2.0 * st.SENS_VOLTS)
    assert np.max(np.abs(a["max_spl"] - b["max_spl"])) < 1e-9
    assert b["max_spl_v"] == pytest.approx(a["max_spl_v"], rel=1e-12)


def test_a_top_delays_a_transient_in_the_band_it_plays():
    r = st.response(VENT)
    f = r["freqs"]
    inside = (f >= 3.0 * VENT.fb) & (f <= 0.3 * r["fx"])
    assert np.any(inside)
    assert np.all(np.asarray(r["delay_ms"], dtype=float)[inside] > 0.0)


def test_a_top_without_a_figure_to_go_on_has_the_response_as_its_ceiling():
    bare = st.response(BASE.with_(driver=replace(DRV, xmax=0.0, pe=0.0),
                                  cd=replace(CD, power=0.0), power=0.0))
    assert bare["max_spl_text"] == "no limit is known for this driver"
    assert bare["max_spl"] == pytest.approx(bare["spl"])
    assert [str(k) for k in bare["max_spl_limit"]] == [""] * bare["freqs"].size
    one = st.response(BASE, [100.0])
    assert one["delay_ms"] == pytest.approx([0.0]) and np.all(np.isfinite(one["max_spl"]))
    assert np.all(np.isfinite(st.response(BASE, volts=0.0)["max_spl_v"]))


# ------------------------------------------------------------------ warnings and summary

def test_a_clean_top_has_nothing_to_complain_about():
    assert st.warnings(BASE) == []


def test_the_warnings_point_at_the_obvious_mistakes():
    cases = [
        ("not made to play below", BASE.with_(fx=900.0)),
        ("only starts loading", TINY),
        ("falls at", BASE.with_(cd=replace(CD, f_top=1500.0))),
        ("above the woofer", BASE.with_(cd=replace(CD, sens=120.0))),
        ("W into this top", BASE.with_(power=50.0, cd=replace(CD, power=20.0))),
        ("series resistor of the pad burns", BASE.with_(pad=24.0, power=300.0)),
        ("wire of a coil burns", BASE.with_(lossy=True, wire=0.2, power=1000.0)),
        ("wire of the coils in front of the woofer",
         BASE.with_(lossy=True, wire=st.WIRE_MIN, power=200.0)),
        ("voltage over a capacitor",
         BASE.with_(lossy=True, cap_type="electrolytic", power=500.0)),
    ]
    for needle, design in cases:
        assert any(needle in s for s in st.warnings(design)), needle
    # the ideal parts of the default have nothing to complain about either
    assert [s for s in st.warnings(BASE.with_(lossy=True, wire=1.0, core="ferrite"))
            if "wire" in s or "capacitor" in s] == []


def test_the_summary_and_the_parts_are_ready_to_show():
    rows = dict(st.summary(BASE))
    assert len(rows) >= 10
    assert all(value.strip() and "{" not in value for value in rows.values())
    assert rows["Woofer"] == "Tested Test 8"
    assert rows["Drivers"] == "1"
    assert rows["Crossover"] == "1000 Hz, 24 dB Linkwitz-Riley"
    assert rows["Pattern frequency"] == "1000 Hz"
    assert "dB SPL 2.83 V / 1 m" in rows["Sensitivity"]
    assert "ohm nominal" in rows["Impedance"]


# ----------------------------------------------------------------- empty and blank values

def test_a_horn_driver_without_data_still_gives_curves():
    blank = st.CompressionDriver(name="blank")
    d = st.Design(DRV, blank, box="sealed", alignment="manual", vb=35.0, qtc=0.7,
                  filters=False, power=0.0, pad=0.0)
    r = st.response(d)
    assert all(np.all(np.isfinite(r[key])) for key in CURVES)
    assert r["pad_db"] == 0.0
    p = st.cd_pressure(d, np.array([2000.0]))[0]
    assert np.isfinite(abs(p)) and abs(p) > 0.0
    for _name, value in st.summary(d):
        assert isinstance(value, str) and "{" not in value


def test_an_empty_frequency_array_is_a_finite_empty_answer():
    r = st.response(BASE, freqs=np.array([]))
    assert all(r[key].size == 0 for key in CURVES)
    assert r["sensitivity"] == 0.0 and r["dip"] == 0.0
    assert r["z_min"] == 0.0 and r["z_nominal"] == st.NOMINALS[-1]


# ------------------------------------------------------------------- the printed waveguide

def _dims(m: mf.Manifold) -> np.ndarray:
    bb = np.asarray(m.bounding_box(), dtype=float)
    return bb[3:] - bb[:3]


def _fits_piece(m: mf.Manifold, bed) -> bool:
    return all(v <= b + 1e-6 for v, b in zip(_dims(m), bed))


def test_the_printed_waveguide_is_one_valid_closed_solid():
    solid = st.waveguide_solid(TINY)
    assert solid.status() == mf.Error.NoError
    assert not solid.is_empty()
    assert solid.volume() > 0.0
    assert len(solid.decompose()) == 1
    assert solid == st.waveguide_solid(TINY)


def material_near(solid, z, x, y, half=0.25):
    """mm2 of material of `solid` in a small square round (x, y) in the plane z."""
    probe = mf.CrossSection.square((2.0 * half, 2.0 * half), True).translate((x, y))
    return (solid.slice(z) ^ probe).area()


def test_the_printed_waveguide_follows_its_profile_and_its_holes_go_through():
    d = st.clamp(BASE)
    solid = st.waveguide_solid(d)
    wg = st.waveguide(d)
    length = wg["L"]
    r0 = 0.5 * d.cd.exit_mm
    # both planes open all the way: one ends at its rule, the other wider, never narrower
    assert wg["mouth_w"] >= wg["rule_w"] - 1e-6 and wg["mouth_h"] >= wg["rule_h"] - 1e-6
    assert min(wg["mouth_w"] - wg["rule_w"], wg["mouth_h"] - wg["rule_h"]) == pytest.approx(
        0.0, abs=1e-6)
    lo, hi = solid.bounding_box()[:3], solid.bounding_box()[3:]
    assert hi[2] == pytest.approx(length, abs=1e-6), "the front of the rim is not the mouth"
    assert lo[2] == pytest.approx(-st.THROAT_PLATE, abs=1e-6)
    # the inner surface: open just inside the profile of the oblate spheroid, wall just outside
    for frac in (0.15, 0.35, 0.55, 0.75):
        z = frac * length
        a = math.sqrt(r0 * r0 + (z * st.tan_half(d.th_h)) ** 2)
        b = math.sqrt(r0 * r0 + (z * st.tan_half(d.th_v)) ** 2)
        assert material_near(solid, z, a - 0.4, 0.0, 0.1) == 0.0, f"material inside at z={z:.0f}"
        assert material_near(solid, z, a + 0.4, 0.0, 0.1) > 0.0, f"no wall at z={z:.0f}"
        assert material_near(solid, z, 0.0, b - 0.4, 0.1) == 0.0
        assert material_near(solid, z, 0.0, b + 0.4, 0.1) > 0.0
    # the throat is the exit of the driver, open through the plate
    hole = solid.slice(-0.5 * st.THROAT_PLATE)
    assert material_near(solid, -0.5 * st.THROAT_PLATE, r0 - 0.5, 0.0) == 0.0
    assert hole.area() > 0.0
    # every bolt of the driver goes through the whole throat plate
    angles = st._bolt_angles(d.cd)
    assert len(angles) == d.cd.bolts
    for ang in angles:
        x = 0.5 * d.cd.bolt_circle * math.cos(ang)
        y = 0.5 * d.cd.bolt_circle * math.sin(ang)
        for z in (-st.THROAT_PLATE + 0.3, -0.5 * st.THROAT_PLATE, -0.3):
            assert material_near(solid, z, x, y) == 0.0, f"bolt hole closed at z={z}"
    # and every screw of the mouth rim through the whole rim
    _inner, outer, _zs, _l, _r0 = st._waveguide_rings(d, st.WALL_DEFAULT, 96)
    screws = st._mouth_screws(st._offset_ring(outer[-1], 0.5 * st.MOUTH_RIM))
    assert len(screws) >= 4
    for x, y in screws:
        for z in (length - st.MOUTH_PLATE + 0.3, length - 0.3):
            assert material_near(solid, z, x, y) == 0.0, f"screw hole closed at z={z}"
        assert material_near(solid, length - 0.5 * st.MOUTH_PLATE, x + 0.5 * st.SCREW_D + 1.0,
                             y) > 0.0 or material_near(
            solid, length - 0.5 * st.MOUTH_PLATE, x - 0.5 * st.SCREW_D - 1.0, y) > 0.0


def test_the_screws_of_a_big_mouth_are_placed_and_the_search_ends():
    # four corners only, each side one edge longer than the spacing: nothing to split, it ends
    square = np.array([[300.0, 300.0], [-300.0, 300.0], [-300.0, -300.0], [300.0, -300.0]])
    assert len(st._mouth_screws(square)) == 4
    # a finely sampled outline gets screws no further apart than the spacing
    a = np.linspace(0.0, 2.0 * math.pi, 400, endpoint=False)
    ring = np.column_stack([400.0 * np.cos(a), 150.0 * np.sin(a)])
    got = np.array(st._mouth_screws(ring))
    gaps = np.linalg.norm(np.roll(got, -1, axis=0) - got, axis=1)
    assert gaps.max() <= st.SCREW_SPACING + 1e-6
    # and a top with a narrow, low pattern - a mouth of most of a metre - still gets its cabinet
    big = BASE.with_(th_h=100.0, th_v=40.0, f_ctrl=700.0)
    assert st.cabinet(big)


def test_the_key_of_the_waveguide_follows_what_is_printed():
    assert st.waveguide_key(BASE) == st.waveguide_key(BASE.with_())
    for other in (BASE.with_(length=BASE.length + 20.0), BASE.with_(th_v=BASE.th_v + 10.0),
                  BASE.with_(cd=replace(CD, exit_mm=19.0)), BASE.with_(thickness=12.0)):
        assert st.waveguide_key(BASE) != st.waveguide_key(other)


def _roll_mouth_axes(design: st.Design, roll: float) -> tuple:
    """The half axes of a rolled mouth, worked out on paper and not with the module's helpers.

    The wall of a plane opens from the throat `r0` at `tan(theta / 2)`, so its half axis is
    `f(z) = sqrt(r0^2 + (z tan_h)^2)` and its wall makes `alpha(z) = atan(z tan_h^2 / f(z))`
    with the axis. The roll-back is the arc of `roll` mm that touches that wall at `zs` and
    ends in the mouth plane `L` with its tangent radial, which runs
    `roll (1 - sin alpha(zs))` millimetres on the axis; the mouth half axis is the point where
    that arc has turned from `alpha(zs)` to 90 degrees, `f(zs) + roll cos alpha(zs)`.
    """
    d = st.clamp(design)
    length, r0 = st._printed_length(d)
    axes = []
    for th in (d.th_h, d.th_v):
        t = math.tan(math.radians(0.5 * th))
        lo, hi = 0.0, length
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            end = mid + roll * (1.0 - math.sin(math.atan(mid * t * t / math.hypot(r0, mid * t))))
            lo, hi = (lo, mid) if end > length else (mid, hi)
        zs = 0.5 * (lo + hi)
        axes.append(math.hypot(r0, zs * t) + roll * math.cos(
            math.atan(zs * t * t / math.hypot(r0, zs * t))))
    return axes[0], axes[1]


def _roll_wall_angle(design: st.Design) -> float:
    """Degrees the wall of the last two rings makes with the axis, at the flat sides."""
    d = st.clamp(design)
    inner, _outer, zs, _length, _r0 = st._waveguide_rings(d, st.WALL_DEFAULT, 96)
    k = len(zs) - 1
    angles = []
    for i in (0, len(inner[0]) // 4, len(inner[0]) // 2, 3 * len(inner[0]) // 4):
        dr = math.hypot(float(inner[k][i, 0] - inner[k - 1][i, 0]),
                        float(inner[k][i, 1] - inner[k - 1][i, 1]))
        angles.append(math.degrees(math.atan2(dr, float(zs[k] - zs[k - 1]))))
    return min(angles)


def _roll_surface_angle(design: st.Design) -> float:
    """Degrees between neighbouring tangent directions of the rolled part of the wall.

    Only the rolled part: the rings of the flare itself stand 1.5 mm apart, and near the throat
    that is a wider turn than the arc makes, roll or no roll.
    """
    d = st.clamp(design)
    inner, _outer, zs, length, r0 = st._waveguide_rings(d, st.WALL_DEFAULT, 96)
    start = min(arc[0] for arc in st._roll_arcs(d, length, r0) if arc is not None)
    worst = 0.0
    for k in range(len(zs) - 2):
        if zs[k] < start - 1e-9:
            continue
        for i in (0, len(inner[0]) // 4, len(inner[0]) // 2, 3 * len(inner[0]) // 4):
            v1 = np.array([inner[k + 1][i, 0] - inner[k][i, 0],
                           inner[k + 1][i, 1] - inner[k][i, 1],
                           zs[k + 1] - zs[k]], dtype=float)
            v2 = np.array([inner[k + 2][i, 0] - inner[k + 1][i, 0],
                           inner[k + 2][i, 1] - inner[k + 1][i, 1],
                           zs[k + 2] - zs[k + 1]], dtype=float)
            n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
            if n1 > 1e-9 and n2 > 1e-9:
                worst = max(worst, math.degrees(math.acos(
                    max(-1.0, min(1.0, float(np.dot(v1, v2) / (n1 * n2)))))))
    return worst


def test_a_mouth_roll_turns_the_wall_flat_onto_the_front():
    plain = st.waveguide(BASE.with_(wg_roll=0.0))
    flat = {round(row[0], 9): row for row in plain["table"]}
    for roll in (10.0, 20.0, 30.0):
        rolled = st.waveguide(BASE.with_(wg_roll=roll))
        assert rolled["L"] == pytest.approx(plain["L"])
        assert rolled["rule_w"] == pytest.approx(plain["rule_w"])
        assert rolled["rule_h"] == pytest.approx(plain["rule_h"])
        ah, bh = _roll_mouth_axes(BASE, roll)
        assert rolled["mouth_w"] == pytest.approx(2.0 * ah, abs=0.1)
        assert rolled["mouth_h"] == pytest.approx(2.0 * bh, abs=0.1)
        # the arc gives part of its radius back in length, so the mouth grows by less than 2r
        assert plain["mouth_w"] < rolled["mouth_w"] < plain["mouth_w"] + 2.0 * roll
        assert plain["mouth_h"] < rolled["mouth_h"] < plain["mouth_h"] + 2.0 * roll
        assert rolled["mouth_area"] > plain["mouth_area"]
        # the arc is sampled in its own angle, so the table gains rows at the end
        assert len(rolled["table"]) > len(plain["table"])
        assert rolled["table"][-1][0] == pytest.approx(plain["L"])
        # and everything before the arc is the flare it was
        start = min(arc[0] for arc in st._roll_arcs(st.clamp(BASE.with_(wg_roll=roll)),
                                                    plain["L"], plain["r0"]) if arc is not None)
        for row in rolled["table"]:
            if row[0] < start - 1e-9 and round(row[0], 9) in flat:
                assert row[1] == pytest.approx(flat[round(row[0], 9)][1])
                assert row[2] == pytest.approx(flat[round(row[0], 9)][2])
        assert _roll_wall_angle(BASE.with_(wg_roll=roll)) > 85.0
        assert _roll_surface_angle(BASE.with_(wg_roll=roll)) < 5.0


def test_a_mouth_roll_keeps_the_print_one_closed_piece_and_the_front_with_it():
    plain = BASE.with_(wg_roll=0.0)
    rolled = BASE.with_(wg_roll=15.0)
    zero = BASE.with_(wg_roll=0.0)
    before, after = st.waveguide_solid(plain), st.waveguide_solid(rolled)
    same = st.waveguide_solid(zero)
    assert same == before
    assert same.volume() == pytest.approx(before.volume(), abs=0.0)
    assert st.waveguide(zero)["table"] == st.waveguide(plain)["table"]
    assert after.status() == mf.Error.NoError and not after.is_empty()
    assert after.volume() > before.volume()
    # the bore, the bolts of the driver and the screws of the rim: the roll adds no hole and
    # loses none, and the flat wall joins its rim without a hairline tunnel left in it
    _inner, outer, _zs, _l, _r0 = st._waveguide_rings(st.clamp(rolled), st.WALL_DEFAULT, 96)
    holes = 1 + len(st._bolt_angles(CD)) + len(
        st._mouth_screws(st._offset_ring(outer[-1], 0.5 * st.MOUTH_RIM)))
    assert after.genus() == holes == st.waveguide_solid(BASE.with_(wg_roll=1e-3)).genus()
    assert len(after.decompose()) == 1
    old, new = _dims(before), _dims(after)
    wg0, wg1 = st.waveguide(plain), st.waveguide(rolled)
    assert new[0] == pytest.approx(old[0] + wg1["mouth_w"] - wg0["mouth_w"])
    assert new[1] == pytest.approx(old[1] + wg1["mouth_h"] - wg0["mouth_h"])
    assert new[2] == pytest.approx(old[2])
    assert st.cabinet(rolled)
    assert st._top_front_loop(rolled)[1] > st._top_front_loop(plain)[1]
    assert st.waveguide_key(plain) != st.waveguide_key(rolled)
    small_rolled = TINY.with_(wg_roll=15.0)
    whole = st.waveguide_solid(small_rolled)
    _inner, outer, _zs, _l, _r0 = st._waveguide_rings(st.clamp(small_rolled), st.WALL_DEFAULT, 96)
    holes = 1 + len(st._bolt_angles(CD)) + len(
        st._mouth_screws(st._offset_ring(outer[-1], 0.5 * st.MOUTH_RIM)))
    assert whole.genus() == holes and whole.status() == mf.Error.NoError
    for bed in ((80.0, 120.0, 50.0), (90.0, 90.0, 50.0)):
        pieces = st.waveguide_pieces(small_rolled, bed, "geen")
        assert 1 <= len(pieces) <= 4
        assert all(_is_valid_piece(m) for _name, m in pieces)
        assert all(_fits_piece(m, bed) for _name, m in pieces)
        assert joints.union_all([m for _name, m in pieces]).volume() == pytest.approx(
            whole.volume(), rel=1e-9)


def test_a_mouth_roll_is_clamped_shown_and_warned_about():
    assert st.clamp(BASE.with_(wg_roll=-5.0)).wg_roll == 0.0
    assert st.clamp(BASE.with_(wg_roll=st.WG_ROLL_MAX + 10.0)).wg_roll == st.WG_ROLL_MAX
    assert st.clamp(BASE.with_(wg_roll=float("nan"))).wg_roll == st.WG_ROLL_DEFAULT
    plain_rows = dict(st.summary(BASE))
    rolled_rows = dict(st.summary(BASE.with_(wg_roll=12.5)))
    assert "Mouth roll-back" not in plain_rows
    assert "Mouth roll-back" not in rolled_rows
    assert "rolled" not in plain_rows["Waveguide"]
    assert "rolled 12.5 mm" in rolled_rows["Waveguide"]
    assert "rolled" in st.top_panel_holes(BASE.with_(wg_roll=12.5))["front"]["note"]
    assert any("mouth roll" in s.lower() for s in st.warnings(BASE.with_(wg_roll=60.0)))
    assert not any("mouth roll" in s.lower() for s in st.warnings(BASE))
    # a roll that does not fit the waveguide at all is shortened, and said so
    assert not any("as long as the waveguide" in s for s in st.warnings(TINY.with_(wg_roll=15.0)))
    assert any("as long as the waveguide" in s
               for s in st.warnings(TINY.with_(wg_roll=st.WG_ROLL_MAX)))
    assert st._roll_arcs(st.clamp(TINY.with_(wg_roll=st.WG_ROLL_MAX)),
                         st._printed_length(st.clamp(TINY))[0],
                         0.5 * CD.exit_mm)[0][3] == st._printed_length(st.clamp(TINY))[0]


def test_a_small_waveguide_is_printed_whole_when_the_bed_is_big_enough():
    solid = st.waveguide_solid(TINY)
    bed = (200.0, 200.0, 200.0)
    pieces = st.waveguide_pieces(TINY, bed, "geen")
    assert len(pieces) == 1
    assert pieces[0][0] == st.tr("Waveguide")
    assert _fits_piece(pieces[0][1], bed)
    assert pieces[0][1].volume() == pytest.approx(solid.volume(), rel=1e-12)


def test_a_waveguide_that_does_not_fit_is_cut_in_two_or_four_parts():
    solid = st.waveguide_solid(TINY)
    two_bed = (80.0, 120.0, 50.0)
    four_bed = (90.0, 90.0, 50.0)

    two = st.waveguide_pieces(TINY, two_bed, "geen")
    assert [name for name, _m in two] == [st.tr("Waveguide - right"),
                                          st.tr("Waveguide - left")]
    assert all(_is_valid_piece(m) for _name, m in two)
    assert all(_fits_piece(m, two_bed) for _name, m in two)
    assert joints.union_all([m for _name, m in two]).volume() == pytest.approx(
        solid.volume(), rel=1e-9)

    four = st.waveguide_pieces(TINY, four_bed, "geen")
    assert len(four) == 4
    assert {name for name, _m in four} == {
        st.tr("{name} top").format(name=st.tr("Waveguide - left")),
        st.tr("{name} bottom").format(name=st.tr("Waveguide - left")),
        st.tr("{name} top").format(name=st.tr("Waveguide - right")),
        st.tr("{name} bottom").format(name=st.tr("Waveguide - right")),
    }
    assert all(_is_valid_piece(m) for _name, m in four)
    assert all(_fits_piece(m, four_bed) for _name, m in four)
    assert joints.union_all([m for _name, m in four]).volume() == pytest.approx(
        solid.volume(), rel=1e-9)


def _is_valid_piece(m: mf.Manifold) -> bool:
    return m.status() == mf.Error.NoError and not m.is_empty() and m.volume() > 0.0


def test_the_pieces_of_a_joint_are_still_printable_volumes():
    bed = (90.0, 90.0, 50.0)
    pieces = st.waveguide_pieces(TINY, bed, "pennen")
    assert len(pieces) == 4
    assert all(_is_valid_piece(m) for _name, m in pieces)
    assert all(_fits_piece(m, bed) for _name, m in pieces)
    original = st.waveguide_solid(TINY).volume()
    total = sum(m.volume() for _name, m in pieces)
    assert original * 0.95 <= total <= original * 1.05


def test_a_waveguide_and_a_bed_that_do_not_go_together_say_so():
    with pytest.raises(ValueError):
        st.waveguide_pieces(TINY, (10.0, 10.0, 10.0), "geen")
    with pytest.raises(ValueError):
        st.waveguide_pieces(TINY, (80.0, 120.0), "geen")
    with pytest.raises(ValueError):
        st.waveguide_pieces(TINY, (80.0, "groot", 50.0), "geen")
    with pytest.raises(ValueError):
        st.waveguide_pieces(TINY, (90.0, 90.0, 50.0), "geen schuine kant")


# ------------------------------------------------------------------------ the top cabinet

def test_the_front_hole_is_the_mouth_of_the_printed_waveguide():
    cab = st.cabinet(TINY)
    loop, width, height = st._top_front_loop(TINY)
    bw, bd, bh = (float(v) for v in cab["inner"])
    cx, cy = cab["cd_center"]

    assert cab["cd_cutout"] == pytest.approx((width, height), abs=1e-9)
    assert cx == pytest.approx(0.5 * bw)
    assert 0.5 * width <= cx <= bw - 0.5 * width + 1e-6
    assert 0.5 * height <= cy <= bh - 0.5 * height + 1e-6

    front = st.top_panel_holes(TINY, cab)["front"]
    wanted = abs(polygon_area(loop))
    assert any(abs(abs(polygon_area(q)) - wanted) <= max(1e-9, wanted * 1e-9)
               for q in front["loops"])
    assert front["fits"]


def test_the_volume_of_the_printed_waveguide_still_counts_as_air():
    cab = st.cabinet(TINY)
    boxd = st.box_design(TINY, aligned=True)
    waveguide = st.waveguide_solid(TINY).volume() * 1e-6
    bw, bh, _cw, _ch = st._top_baffle_size(st.clamp(TINY))
    base = sb.cabinet(boxd.with_(shape="lock", lock_width=bw, lock_height=bh,
                                 vb=boxd.vb + waveguide, braces=False))

    assert cab["air"]["waveguide"] == pytest.approx(waveguide)
    assert cab["air"]["target"] == pytest.approx(boxd.vb)
    assert cab["air"]["gross"] == pytest.approx(base["air"]["gross"])
    assert cab["air"]["port"] == pytest.approx(base["air"]["port"])
    assert cab["air"]["net"] == pytest.approx(base["air"]["net"] - waveguide, abs=1e-9)
    assert cab["air"] == st.air_volume(TINY)


def test_a_vented_top_cuts_the_port_as_well_and_still_knows_its_air():
    d = TINY.with_(box="vented", fb=60.0)
    cab = st.cabinet(d)
    assert cab["port"] is not None
    assert cab["port_layout"] != "refused"
    air = cab["air"]
    assert air["port"] > 0.0
    assert air["net"] == pytest.approx(
        air["gross"] - air["driver"] - air["port"] - air["bracing"] - air["waveguide"])
    assert air["net"] == pytest.approx(air["target"], abs=0.25)

    front = st.top_panel_holes(d, cab)["front"]
    assert len(front["loops"]) == 7
    assert front["fits"]


def test_the_top_drawing_puts_every_hole_with_its_own_panel():
    items = st.top_design_panels(TINY)
    dr = st.cabinet_drawing(TINY, labels=False)
    per = {}
    for p in dr.paths:
        per.setdefault(int(p.src), []).append(p)

    assert sorted(per) == list(range(1, len(items) + 1))
    for src, paths in per.items():
        outlines = [p for p in paths if p.filled]
        holes = [p for p in paths if not p.filled]
        assert len(outlines) == 1
        assert len(holes) == len(items[src - 1]["holes"])
        lo = np.asarray(outlines[0].pts, dtype=float).min(axis=0)
        hi = np.asarray(outlines[0].pts, dtype=float).max(axis=0)
        for h in holes:
            q = np.asarray(h.pts, dtype=float)
            assert q[:, 0].min() >= lo[0] - 1e-6 and q[:, 0].max() <= hi[0] + 1e-6
            assert q[:, 1].min() >= lo[1] - 1e-6 and q[:, 1].max() <= hi[1] + 1e-6


def test_the_top_panels_do_not_overlap_on_the_sheet():
    boxes = []
    for p in st.cabinet_drawing(TINY, labels=False).paths:
        if not p.filled:
            continue
        q = np.asarray(p.pts, dtype=float)
        boxes.append((float(q[:, 0].min()), float(q[:, 0].max())))
    boxes.sort()
    for (_a0, a1), (b0, _b1) in zip(boxes, boxes[1:]):
        assert a1 <= b0 + 1e-6


def test_the_top_manifolds_are_valid_and_do_not_overlap():
    items = st.top_design_panels(TINY)
    mans = st.cabinet_manifolds(TINY)
    assert len(mans) == len(items) == 6
    assert all(_is_valid_piece(m) for m in mans)
    total = sum(m.volume() for m in mans)
    whole = mf.Manifold.batch_boolean(mans, mf.OpType.Add)
    assert whole.volume() == pytest.approx(total, rel=1e-9)


def test_a_locked_top_grows_to_the_size_the_horn_needs():
    d = TINY.with_(shape="lock", lock_width=50.0, lock_height=50.0)
    locked = st.cabinet(d)
    whole = st.cabinet(TINY)
    assert locked["inner"] == whole["inner"]
    assert locked["design"].lock_width >= 50.0
    assert locked["design"].lock_height >= 50.0


def long_wg_design(**changes):
    """A big top whose waveguide is long: two 18 inch subs and a 1 inch driver down to 700 Hz."""
    sub, cd = find_driver("PA460-8"), st.find_cd("1 inch exit (typical)")
    assert sub is not None and cd is not None
    d = st.Design(sub, cd, count=2, box="sealed", alignment="manual", vb=80.0, qtc=0.7,
                  filters=False, power=20.0, th_h=100.0, th_v=40.0, f_ctrl=700.0)
    return d.with_(**changes)


def wg_back_depth(design) -> float:
    """mm, how deep behind the inside of the front the waveguide with its driver reaches."""
    d = st.clamp(design)
    length = float(st.waveguide(d)["L"])
    body = max(20.0, d.cd.body_d, d.cd.exit_mm + 2.0 * st.THROAT_EDGE)
    cd_len = max(20.0, d.cd.depth, max(body, d.cd.exit_mm + 2.0 * st.THROAT_EDGE))
    return length + st.THROAT_PLATE + cd_len


def test_a_long_waveguide_deepens_the_box_instead_of_sticking_through_the_back():
    assert wg_back_depth(TINY) < 200.0  # the quick tops of these tests stay short
    for d in (long_wg_design(), long_wg_design(th_h=90.0, th_v=60.0, f_ctrl=0.0),
              long_wg_design(th_h=90.0, f_ctrl=0.0), long_wg_design(th_h=60.0, f_ctrl=0.0)):
        cab = st.cabinet(d)
        assert float(st.waveguide(st.clamp(d))["L"]) > float(st.waveguide(TINY)["L"])
        behind = wg_back_depth(d) - float(cab["thickness"])
        need = behind + sb.DRIVER_CLEAR
        assert float(cab["inner"][1]) + 1e-6 >= need, (
            f"{d.th_h:g} x {d.th_v:g}: the waveguide reaches {behind:.0f} mm behind the "
            f"inside of the front, the box is only {float(cab['inner'][1]):.0f} mm deep")


def test_the_hole_in_the_front_fits_the_printed_mouth():
    for d in (long_wg_design(), long_wg_design(th_h=90.0, f_ctrl=0.0),
              long_wg_design(th_h=60.0, f_ctrl=0.0)):
        ring = st.waveguide_outer_mouth(d)
        rw = float(ring[:, 0].max() - ring[:, 0].min())
        rh = float(ring[:, 1].max() - ring[:, 1].min())
        _loop, cw, ch = st._top_front_loop(st.clamp(d))
        assert cw + 1e-6 >= rw and ch + 1e-6 >= rh, (
            f"{d.th_h:g} x {d.th_v:g}: the printed mouth is {rw:.0f} x {rh:.0f} mm and the "
            f"hole in the front is only {cw:.0f} x {ch:.0f} mm")
        cab = st.cabinet(d)
        assert float(cab["inner"][0]) + 1e-6 >= cw
        assert float(cab["inner"][2]) + 1e-6 >= ch


def test_the_dialog_says_when_the_box_grew_for_the_waveguide():
    assert not any("litres bigger" in s for s in st.warnings(BASE))
    deep = long_wg_design(box="vented", alignment="flat", vb=0.0)
    air = st.cabinet(deep)["air"]
    assert float(air["depth_extra"]) > 0.0, "the flat alignment box should be too shallow"
    assert float(air["net"]) - float(air["depth_extra"]) <= 1.1 * float(air["target"])
    assert any("litres bigger" in s for s in st.warnings(deep))


def test_a_top_without_horn_driver_data_still_gets_a_cabinet():
    blank = st.CompressionDriver(name="blank")
    d = st.Design(DRV, blank, box="sealed", alignment="manual", vb=35.0, qtc=0.7,
                  filters=False, power=0.0, pad=0.0)
    cab = st.cabinet(d)
    assert all(v > 0.0 for v in cab["inner"])
    assert cab["waveguide_volume"] > 0.0
    assert all(_is_valid_piece(m) for m in st.cabinet_manifolds(d))


# --------------------------------------------- the baffle step, its network, the front edges

def test_the_baffle_step_lies_at_115_over_the_width_of_the_front():
    w = st.cabinet(BASE)["outer"][0] / 1000.0
    assert st.baffle_step(BASE) == pytest.approx(115.0 / w)
    f = np.array([0.5, st.baffle_step(BASE), 1e5])
    got = np.abs(st.baffle_shelf(BASE, f))
    assert got[0] == pytest.approx(0.5, abs=0.01)                 # the whole room: 6 dB down
    assert got[1] == pytest.approx(1.0 / math.sqrt(2.0), rel=1e-6)  # 3 dB under the top
    assert got[2] == pytest.approx(1.0, abs=0.01)                 # the half room in front


def test_a_top_that_stands_free_loses_6_db_below_the_step_and_nothing_at_the_crossover():
    f = np.array([20.0, 40.0, st.clamp(BASE).fx_used])
    floor = np.abs(st.woofer_pressure(BASE, f))
    free = np.abs(st.woofer_pressure(BASE.with_(free_space=True), f))
    ratio = free / floor
    assert ratio[0] == pytest.approx(0.5, abs=0.03)
    assert ratio[-1] == pytest.approx(1.0, abs=0.03)
    # so the horn driver is matched to the woofer where the two meet, the same on the floor
    assert st.pad_need(BASE.with_(free_space=True)) == pytest.approx(st.pad_need(BASE))


def test_the_baffle_step_network_passes_the_bass_and_takes_6_db_above_the_step():
    d = BASE.with_(free_space=True, bsc=True)
    p = st.parts(d)
    pos, kind, (l, r) = p["lp"][0]
    assert (pos, kind) == ("s", "LR")
    assert r == pytest.approx(p["woofer_ohm"])
    assert l == pytest.approx(r / (2.0 * math.pi * st.baffle_step(d)))
    f = np.array([10.0, 3.0 * st.baffle_step(d)])
    with_net = np.abs(st.network(f, d, real=False)["h_lp"])
    without = np.abs(st.network(f, d.with_(bsc=False), real=False)["h_lp"])
    assert with_net[0] / without[0] == pytest.approx(1.0, abs=0.03)
    assert with_net[1] / without[1] < 0.75
    assert st.pad_need(d) == pytest.approx(st.pad_need(d.with_(bsc=False)) + st.BSC_DB)
    rows = [e for e in st.elements(d) if e["what"] == st.tr("Baffle step network")]
    assert len(rows) == 1 and "mH" in rows[0]["value"] and "ohm" in rows[0]["value"]


def test_a_top_that_stands_free_loses_what_the_edges_of_its_own_front_take():
    """The free standing place for a top is not the flat 6 dB of `baffle_shelf` but the model of
    the front of that top: the waveguide and the bed make that front bigger than the box of part 1
    that hides inside it, and the step lies where its shape puts it."""
    d = BASE.with_(space="edges")
    assert st.clamp(d).space == "edges"
    assert st.clamp(BASE.with_(space="none")).space == "half"      # none is not a place
    r = st.response(d)
    assert np.allclose(r["baffle_db"], speaker_baffle.model_db(speaker_baffle.for_top(d),
                                                               r["freqs"], sb.R_MIC))
    assert float(np.min(r["baffle_db"])) < -4.0 and -1.0 < float(np.max(r["baffle_db"])) < 3.0
    assert st.front_step(d) == pytest.approx(
        speaker_baffle.model_step(speaker_baffle.for_top(d), sb.R_MIC))
    floor = np.abs(st.woofer_pressure(BASE, r["freqs"]))
    assert np.allclose(np.abs(st.woofer_pressure(d, r["freqs"])) / floor,
                       10.0 ** (r["baffle_db"] / 20.0))
    # the mouth of the waveguide still opens in the half space of the floor it does not stand on:
    # `speaker_horn` does not know the free standing place and falls back on the floor
    assert st.waveguide(d)["space"] == "edges"
    a = sh.mouth_load(0.01, np.array([400.0]), "edges")
    b = sh.mouth_load(0.01, np.array([400.0]), "half")
    assert np.max(np.abs(a - b)) < 1e-12


def test_a_top_on_the_floor_has_nothing_to_show_of_the_edges_of_its_front():
    """The curve of the front is there for the graph of every top, and on the floor it says
    "nothing" the whole band over; free air stays the flat shelf of 6 dB it always was."""
    r = st.response(BASE)
    assert np.all(r["baffle_db"] == 0.0)
    shelf = st.response(BASE.with_(free_space=True))["baffle_db"]
    assert np.allclose(shelf, 20.0 * np.log10(np.abs(st.baffle_shelf(BASE, r["freqs"]))))
    assert st.baffle_db(BASE, []).size == 0
    assert st.baffle_db(BASE.with_(space="edges"), []).size == 0
    # zero and negative frequencies come out of an empty band; they must not make a nan
    assert np.all(np.isfinite(st.baffle_db(BASE.with_(space="edges"), [0.0, -5.0])))


def test_a_free_standing_top_with_a_recessed_front_is_still_modelled():
    """A front that stands 30 mm in from the edges of its frame is a deeper box, not a smaller
    baffle: the edges that diffract are the outer ones, and nothing in the model falls over."""
    deep = BASE.with_(space="edges", recess=30.0)
    assert st.cabinet(deep)["outer"][1] == pytest.approx(st.cabinet(BASE)["outer"][1] + 30.0)
    r = st.response(deep)
    assert np.all(np.isfinite(r["baffle_db"])) and np.all(np.isfinite(r["spl"]))
    assert st.front_step(deep) > 0.0 and st.front_step(deep) == st.front_step(
        BASE.with_(space="edges"))


def test_the_roundover_of_the_front_softens_the_step_of_a_top_that_stands_free():
    d = TINY.with_(space="edges")
    square = st.response(d)["baffle_db"]
    routed = st.response(d.with_(edge="round", edge_r=18.0))["baffle_db"]
    assert float(np.max(routed)) < float(np.max(square))
    assert float(np.std(routed)) < float(np.std(square))


def test_the_network_of_a_free_standing_top_follows_the_step_it_models():
    d = BASE.with_(space="edges", bsc=True)
    _pos, _kind, (l, r) = st.parts(d)["lp"][0]
    assert l == pytest.approx(r / (2.0 * math.pi * st.front_step(d)))
    assert st.front_step(d) != st.baffle_step(d)
    # a top that models no edges keeps the network of the rule it always had
    _p, _k, (l2, r2) = st.parts(BASE.with_(free_space=True, bsc=True))["lp"][0]
    assert l2 == pytest.approx(r2 / (2.0 * math.pi * st.baffle_step(BASE)))


def test_the_network_of_a_modelled_front_takes_what_that_front_takes():
    """Not the 6 dB of the rule: the resistor across the coil of the network is sized by the loss
    the model of this front says the cabinet really takes, and that network then undoes exactly
    that much of the step in the band the low pass hands to the woofer."""
    d = BASE.with_(space="edges", bsc=True)
    loss = speaker_baffle.model_loss_db(speaker_baffle.for_top(d), sb.R_MIC)
    assert 4.0 < loss < 6.5
    assert st.bsc_db(d) == pytest.approx(loss)
    assert st.bsc_db(BASE.with_(free_space=True)) == pytest.approx(st.BSC_DB)
    p = st.parts(d)
    _pos, _kind, (l, r) = p["lp"][0]
    assert r == pytest.approx(p["woofer_ohm"] * (10.0 ** (loss / 20.0) - 1.0))
    f = np.geomspace(3.0 * st.front_step(d), st.clamp(d).fx_used, 40)
    with_net = np.abs(st.network(f, d, real=False)["h_lp"])
    without = np.abs(st.network(f, d.with_(bsc=False), real=False)["h_lp"])
    taken = -20.0 * np.log10(with_net / without)
    assert float(np.mean(taken)) == pytest.approx(loss, abs=0.5)
    # the horn driver comes down to what the network leaves of the woofer, not to the rule
    assert st.pad_need(d) == pytest.approx(st.pad_need(d.with_(bsc=False)) + loss)


def test_a_modelled_front_gives_the_wave_and_not_only_the_level():
    """The part of the sound that goes round the front has a longer way to travel, so the front of
    a top that models its edges carries a phase as well as a size.  baffle_loss hands that to the
    crossover; baffle_db is only the size of it."""
    d = BASE.with_(space="edges")
    f = np.geomspace(20.0, 3000.0, 400)
    loss = st.baffle_loss(d, f)
    assert np.abs(loss) == pytest.approx(10.0 ** (st.baffle_db(d, f) / 20.0), rel=1e-9)
    assert float(np.max(np.abs(np.angle(loss)))) > 0.1
    # and that phase is the extra way round a front of this size: some tens of cm of sound
    delay = -np.diff(np.unwrap(np.angle(loss))) / (2.0 * np.pi * np.diff(f))
    assert float(np.max(np.abs(delay))) < 0.6 / speaker_baffle.C
    # a top that only knows a width and a height keeps the shelf with the phase that belongs to it
    free = BASE.with_(free_space=True)
    assert np.allclose(st.baffle_loss(free, f), st.baffle_shelf(free, f))
    assert np.all(st.baffle_loss(BASE, f) == 1.0 + 0.0j)


def test_the_summary_of_a_free_standing_top_names_the_shape_of_its_front():
    d = BASE.with_(space="edges")
    step = st.tr("{f} Hz").format(f=round(st.front_step(d)))
    assert dict(st.summary(d))[st.tr("Baffle step")] == step + " " + st.tr(
        "- the edges of the front do it, as that front is shaped")
    assert dict(st.summary(d.with_(bsc=True)))[st.tr("Baffle step")] == step + " " + st.tr(
        "- the edges of the front do it, and the network keeps the level")
    assert dict(st.summary(BASE))[st.tr("Baffle step")] == st.tr("{f} Hz").format(
        f=round(st.baffle_step(BASE)))


@pytest.mark.parametrize("edge,area", (("chamfer", lambda r: r * r / 2.0),
                                       ("round", lambda r: r * r * (1.0 - math.pi / 4.0))))
def test_the_front_edges_are_routed_in_the_model_and_named_in_the_cut_list(edge, area):
    r = 15.0
    d = BASE.with_(edge=edge, edge_r=r)
    W, _D, H = st.cabinet(d)["outer"]
    plain = sum(m.volume() for m in st.cabinet_manifolds(BASE))
    routed = sum(m.volume() for m in st.cabinet_manifolds(d))
    assert plain - routed == pytest.approx(area(r) * (2.0 * W + 2.0 * H), rel=0.03)
    front = [it for it in st.top_design_panels(d) if it["name"] == "front"][0]
    assert "15 mm" in front["note"]
    assert st.edge_cutters(BASE) == []                           # square: nothing to route
    assert st.clamp(BASE.with_(edge=edge, edge_r=99.0)).edge_r == BASE.thickness


def test_a_top_with_a_recessed_front_routes_the_edges_of_its_frame():
    r, e = 20.0, 12.0
    plain = BASE.with_(edge="round", edge_r=e)
    deep = BASE.with_(edge="round", edge_r=e, recess=r)
    assert st.cabinet(deep)["outer"][1] == pytest.approx(st.cabinet(BASE)["outer"][1] + r)
    mans = st.cabinet_manifolds(deep)
    whole = mf.Manifold.batch_boolean(mans, mf.OpType.Add)
    assert np.asarray(whole.bounding_box(), dtype=float)[1] == pytest.approx(-r)
    # the router takes the same off the edges of the frame as it did off the flush front
    cut_plain = (sum(m.volume() for m in st.cabinet_manifolds(BASE))
                 - sum(m.volume() for m in st.cabinet_manifolds(plain)))
    cut_deep = (sum(m.volume() for m in st.cabinet_manifolds(BASE.with_(recess=r)))
                - sum(m.volume() for m in mans))
    assert cut_deep == pytest.approx(cut_plain, rel=0.02)


@pytest.mark.parametrize("kind", ("round", "corners", "slot"))
def test_a_compact_top_builds_the_port_of_its_woofer_box(kind):
    """A user report (30 Nov 2026): a top of the compact alignment showed no port. Its woofer
    box has the front the waveguide asks for, and the tuning of the alignment gave a port of
    a metre that this box refused; the compact top is now tuned against its own cabinet."""
    d = st.Design(find_driver("PA460-8"), st.known_cd()[0], box="vented", alignment="compact",
                  port_kind=kind)
    cab = st.cabinet(d)
    assert cab["port"] is not None and cab["port_layout"] != "refused", kind
    assert st.box_design(d).fb <= 1.6 * find_driver("PA460-8").fs + 0.5
    assert not [w for w in st.warnings(d) if "nothing of it is built" in w]


# ------------------------------------------------------------------ the values of a search

def answer_of(design, **changes) -> dict:
    """The shape of an answer of ``speaker_optimize`` for this design, with the values of the
    books in it; a test then changes one number of it to see what the builder makes of that."""
    p = st.parts(st.clamp(design))
    raw = {"fx": p["fx"], "order": p["order"], "woofer_ohm": p["woofer_ohm"],
           "cd_ohm": p["cd_ohm"], "pad_db": p["pad"]["db"],
           "lp": [list(e) for e in p["lp"]], "hp": [list(e) for e in p["hp"]],
           "pad": {"db": p["pad"]["db"], "series": p["pad"]["series"],
                   "parallel": p["pad"]["parallel"]}}
    raw.update(changes)
    return raw


def of_shop(kind, value):
    """one value as the builder rounds it: a coil in its steps of 0.01 mH, everything else in the
    series the parts are bought in"""
    if kind == "LR":
        return (st.coil(value[0]), st.preferred(value[1]))
    return st.coil(value) if kind == "L" else st.preferred(value)


def test_the_values_of_a_search_come_into_the_ladder_of_the_shop():
    d = BASE.with_(lossy=True)
    books = st.parts(d)
    ans = answer_of(d)
    ans["lp"][0][2] = books["lp"][0][2] * 1.2
    ans["hp"][0][2] = books["hp"][0][2] * 0.9
    got = st.parts(d.with_(custom_parts=ans))
    assert got["lp_real"][0][2] == pytest.approx(of_shop(books["lp"][0][1],
                                                         books["lp"][0][2] * 1.2))
    assert got["hp_real"][0][2] == pytest.approx(of_shop(books["hp"][0][1],
                                                         books["hp"][0][2] * 0.9))
    assert got["lp_real"][1:] == books["lp_real"][1:], "the rest of the ladder is what it was"
    assert got["lp"] == books["lp"] and got["hp"] == books["hp"], \
        "the ladder of the books goes on telling what the books said"
    assert got["hp_real"][-1] == ("s", "R", st.preferred(books["pad"]["series"])), \
        "the series resistor of the pad is one number in the ladder and in the shop list"


def test_the_summary_says_when_the_crossover_plays_on_optimized_values():
    """The row of the crossover is the one place of a printed document that tells the builder the
    ladder is not the ladder of the tables: the sentence is there while an answer of a search is in
    force and carries the numbers of that answer, and it is gone for the books, for an answer of an
    older document that has no numbers, and for numbers that are no numbers."""
    d = BASE.with_(lossy=True)
    row = dict(st.summary(d))["Crossover"]
    assert "optimized" not in row and st.optimized_note(d) == ""
    assert not st.parts(d)["tuned"], "the books are in force"
    ans = answer_of(d, max={"book": 0.8, "best": 0.6, "shop": 0.61},
                    rms={"book": 0.4, "best": 0.3, "shop": 0.3})
    tuned = d.with_(custom_parts=ans)
    assert st.parts(tuned)["tuned"], "the answer is what the top is built from"
    assert st.optimized_note(tuned) == ", optimized: ripple 0.6 dB (textbook 0.8 dB)"
    got = dict(st.summary(tuned))["Crossover"]
    assert got.startswith(row) and got.endswith(st.optimized_note(tuned))
    for junk in (answer_of(d), answer_of(d, max={"book": 0.8}),
                 answer_of(d, max={"book": "eight", "shop": 0.6}),
                 answer_of(d, max={"book": float("nan"), "shop": 0.6}),
                 answer_of(d, max={"book": 0.8, "shop": None}),
                 answer_of(d, max={"book": 0.8, "shop": float("inf")})):
        assert st.optimized_note(d.with_(custom_parts=junk)) == "", junk


def test_the_values_of_a_search_move_the_sum_and_not_the_gray_curve():
    d = BASE.with_(lossy=True)
    ans = answer_of(d)
    ans["lp"][0][2] = st.parts(d)["lp"][0][2] * 1.3
    f = np.geomspace(80.0, 16000.0, 240)
    plain = st.response(d, freqs=f)
    tuned = st.response(d.with_(custom_parts=ans), freqs=f)
    assert np.allclose(tuned["spl_ideal"], plain["spl_ideal"]), "the target curve is the books'"
    assert not np.allclose(tuned["spl"], plain["spl"]), "the curve that is built is another one"
    assert st.parts(d.with_(custom_parts=ans))["fx"] == st.parts(d)["fx"], \
        "an answer never moves the crossover it was searched for"


def test_an_answer_of_another_crossover_leaves_the_books_in_place():
    d = BASE.with_(lossy=True)
    books = st.parts(d)
    other_order = "LR2" if books["order"] == "LR4" else "LR4"
    for key, junk in (("fx", books["fx"] * 1.02), ("order", other_order),
                      ("woofer_ohm", books["woofer_ohm"] + 0.5),
                      ("cd_ohm", books["cd_ohm"] + 0.5),
                      ("pad_db", books["pad"]["db"] + 0.5),
                      ("fx", float("nan")), ("fx", "four thousand"), ("fx", None)):
        ans = answer_of(d, **{key: junk})
        got = st.parts(d.with_(custom_parts=ans))
        assert got["lp_real"] == books["lp_real"], (key, junk)
        assert got["pad"] == books["pad"], (key, junk)
    ans = answer_of(d)
    del ans["fx"]
    assert st.parts(d.with_(custom_parts=ans))["lp_real"] == books["lp_real"], "a key must be all"


def test_an_answer_of_another_ladder_leaves_the_books_in_place():
    d = BASE.with_(lossy=True)
    books = st.parts(d)
    broken = [("hp", books["hp"][:-1]), ("lp", books["lp"][:-1]),
              ("hp", [list(e) for e in books["hp"]][::-1]),
              ("lp", [["s", "C", 4.0]] + [list(e) for e in books["lp"][1:]])]
    for key, rows in broken:
        ans = answer_of(d, **{key: rows})
        assert st.parts(d.with_(custom_parts=ans))["lp_real"] == books["lp_real"], (key, rows)
    for junk in (0.0, -3.0, float("nan"), "copper", None, []):
        ans = answer_of(d)
        ans["lp"][0][2] = books["lp"][0][2] * 1.2       # a value that is good
        ans["lp"][1][2] = junk                          # and one that is not
        got = st.parts(d.with_(custom_parts=ans))
        assert got["lp_real"][0][2] == pytest.approx(of_shop(books["lp"][0][1],
                                                            books["lp"][0][2] * 1.2)), \
            "the answer is not dropped for one element"
        assert got["lp_real"][1] == books["lp_real"][1], junk


def test_a_pad_without_two_resistors_is_no_pad_to_build():
    d = BASE.with_(lossy=True)
    books = st.parts(d)
    assert books["pad"]["db"] > 0.001, "these drivers have a pad, or this test says nothing"
    for pad in ({"db": books["pad"]["db"], "series": books["pad"]["series"]},
                {"db": books["pad"]["db"], "series": 0.0, "parallel": 30.0},
                {"db": books["pad"]["db"], "series": float("nan"), "parallel": 30.0},
                {"db": 0.0, "series": 30.0, "parallel": 30.0},
                {}):
        ans = answer_of(d, pad=pad)
        got = st.parts(d.with_(custom_parts=ans))
        assert got["lp_real"] == books["lp_real"], pad
        assert got["pad"] == books["pad"], pad


def test_a_pad_of_a_search_keeps_the_attenuation_it_was_built_for():
    d = BASE.with_(lossy=True)
    books = st.parts(d)
    ans = answer_of(d)
    got = st.parts(d.with_(custom_parts=ans))["pad"]
    assert got["tuned_db"] == pytest.approx(books["pad"]["db"])
    assert got["db"] == pytest.approx(books["pad"]["db"]), "the key of the pad stays the books'"
    assert got["series_real"] == st.preferred(books["pad"]["series"])
    assert got["parallel_real"] == st.preferred(books["pad"]["parallel"])
    assert got["watts_series"] == pytest.approx(books["pad"]["watts_series"])
    assert got["watts_parallel"] == pytest.approx(books["pad"]["watts_parallel"])


def test_a_top_without_a_pad_carries_an_answer_without_resistors():
    d = FLAT.with_(lossy=True)
    books = st.parts(d)
    assert books["pad"]["db"] <= 0.001, "these drivers need no pad"
    assert books["hp"][-1][1] != "R", "and so the high pass ends without one"
    ans = answer_of(d, pad={"db": 0.0, "series": 0.0, "parallel": 0.0})
    ans["lp"][0][2] = books["lp"][0][2] * 1.1
    got = st.parts(d.with_(custom_parts=ans))
    assert got["lp_real"][0][2] == pytest.approx(of_shop(books["lp"][0][1],
                                                         books["lp"][0][2] * 1.1))
    assert got["hp_real"][-1][1] != "R"
    assert got["pad"]["watts_series"] == 0.0 == got["pad"]["watts_parallel"]
    assert st.pad_watts(d.with_(custom_parts=ans)) == (0.0, 0.0)


@pytest.mark.parametrize("junk", (None, {}, [], "coils", 4.0, {"lp": "no"},
                                 {"lp": [], "hp": []}, {"lp": [[]], "hp": [[]]}))
def test_junk_in_the_values_of_a_search_is_no_answer(junk):
    d = BASE.with_(lossy=True)
    books = st.parts(d)
    got = st.parts(d.with_(custom_parts=junk))
    assert got["lp_real"] == books["lp_real"]
    assert got["hp_real"] == books["hp_real"]
    assert "tuned_db" not in got["pad"]


def test_what_comes_out_of_a_search_is_what_the_shop_has():
    """A search snaps its values before it reports them, but a document is a place where a hand
    has been: the builder rounds every value it takes, so that nothing is ordered that no spool
    and no box of the series carries."""
    def odd(design):
        ans = answer_of(design)
        for row in ans["lp"] + ans["hp"]:
            if row[1] == "LR":
                row[2] = [row[2][0] * 1.037, row[2][1] * 0.913]
            else:
                row[2] = row[2] * 1.037
        return ans

    for d in (BASE.with_(lossy=True), BASE.with_(lossy=True, bsc=True, space="edges")):
        got = st.parts(d.with_(custom_parts=odd(d)))
        for _pos, kind, value in got["lp_real"] + got["hp_real"]:
            assert value == pytest.approx(of_shop(kind, value), rel=1e-9), \
                "a part is a value the shop has"
        pad = got["pad"]
        assert pad["series_real"] == pytest.approx(st.preferred(pad["series_real"]), rel=1e-9)
        assert pad["parallel_real"] == pytest.approx(st.preferred(pad["parallel_real"]), rel=1e-9)
        assert got["hp_real"][-1][2] == pytest.approx(pad["series_real"], rel=1e-9)


def test_the_answer_of_a_search_does_not_make_another_top():
    """The values are not a field of the shape of the box: a design that carries them is the same
    design as the one that does not, so every comparison and every cache of the program keeps
    working, and only the parts of the shop are another ones."""
    d = BASE.with_(lossy=True)
    ans = answer_of(d)
    held = d.with_(custom_parts=ans)
    assert st._top_key(held) == st._top_key(d)
    assert st.pad_need(held) == st.pad_need(d) and st.pad_of(held)["db"] == st.pad_of(d)["db"]
    assert st.clamp(held).custom_parts == ans, "and it survives the clamp on the way in"
    assert st.Design(d.driver, d.cd, **{k: getattr(d, k) for k in st._DESIGN_FIELDS}
                     ).custom_parts == {}, "a design starts without an answer"
    assert d.with_(custom_parts=None).custom_parts == {}
    assert d.with_(custom_parts="nothing").custom_parts == {}


# --------------------------------------------------------- the measured curves of the drivers

F_GRID = st.frequencies()


def flat_curve(key: str, level: float) -> dict:
    """A measurement flat at `level` over the whole grid of the curves: 90 dB of an FRD or 8 ohm
    of a ZMA - the simplest curve a real measurement can be, and the one that says the network is
    the only thing left of a top."""
    return {"f": list(F_GRID), key: [float(level)] * F_GRID.size,
            "phase_deg": [0.0] * F_GRID.size if key == "db" else None}


def curve_of_level(p) -> dict:
    """An FRD of a branch pressure: its dB and its phase at one metre of 2.83 V, as a file holds
    them - the curve a measurement of that very driver would be."""
    h = np.asarray(p) * st.SENS_VOLTS / st.P_REF
    return {"f": list(F_GRID), "db": list(20.0 * np.log10(np.abs(h))),
            "phase_deg": list(np.degrees(np.unwrap(np.angle(h))))}


def curve_of_ohm(z) -> dict:
    """A ZMA of a complex load: its ohm and its phase, as a file holds them."""
    z = np.asarray(z)
    return {"f": list(F_GRID), "ohm": list(np.abs(z)),
            "phase_deg": list(np.degrees(np.unwrap(np.angle(z))))}


def test_a_measured_level_is_the_answer_and_nothing_is_added_to_it():
    """The measurement is of the driver in its box or on its waveguide, so it *replaces* the model
    of that driver: not the box, not the horn, not the delay of the horn driver standing behind
    the baffle - all of it is in what the microphone heard already."""
    want = st.P_REF * 10.0 ** (90.0 / 20.0) / st.SENS_VOLTS
    for field, fn in (("woofer_frd", st.woofer_pressure), ("cd_frd", st.cd_pressure)):
        p = fn(BASE.with_(**{field: flat_curve("db", 90.0)}), F_GRID)
        assert np.max(np.abs(np.abs(p) - want)) < 1e-9 * want, field
    p = st.cd_pressure(BASE.with_(cd_frd=flat_curve("db", 96.0)), F_GRID)
    assert np.max(np.abs(np.angle(p))) < 1e-12, "the offset of the horn driver is not added"


def test_a_measured_impedance_is_the_load_of_its_branch():
    """A ZMA that was loaded is the impedance of the driver, box or horn included: the network is
    solved against it and against nothing else."""
    d = FLAT.with_(zobel=False, woofer_zma=flat_curve("ohm", 8.0), cd_zma=flat_curve("ohm", 6.0))
    load_w, load_c = st._loads(d, F_GRID, 2.0 * np.pi * F_GRID, st.pad_of(d),
                               st.parts(d)["zobel"])
    assert np.allclose(load_w, 8.0)
    assert np.allclose(load_c, 6.0)


def test_measured_flat_curves_are_the_network_times_their_level():
    """With a flat 90 dB FRD and a flat 8 ohm ZMA on both branches the top is the network and
    nothing else: the sum is the transfer of the ladder at 90 dB and every branch its own."""
    d = BASE.with_(woofer_frd=flat_curve("db", 90.0), woofer_zma=flat_curve("ohm", 8.0),
                   cd_frd=flat_curve("db", 90.0), cd_zma=flat_curve("ohm", 8.0))
    r = st.response(d)
    net = st.network(r["freqs"], d)
    sign = -1.0 if d.order == "LR2" else 1.0
    want = 90.0 + 20.0 * np.log10(np.abs(net["h_lp"] + sign * net["h_hp"]))
    assert np.max(np.abs(r["spl"] - want)) < 1e-6
    assert np.max(np.abs(r["woofer"] - (90.0 + 20.0 * np.log10(np.abs(net["h_lp"]))))) < 1e-6
    assert np.max(np.abs(r["cd"] - (90.0 + 20.0 * np.log10(np.abs(net["h_hp"]))) )) < 1e-6


def test_a_measurement_of_the_model_itself_changes_nothing():
    """What the model of the two drivers answers, written down as a measurement and loaded back,
    is that measurement: the response of the top may not move, also when the pad, the Zobel and
    the real parts are in it."""
    d0 = BASE.with_(pad=6.0)
    bd = st.box_design(d0)
    _ud, _up, _u0, zb = sb.loop_currents(bd, F_GRID, 1.0, filtered=False)
    d1 = d0.with_(woofer_frd=curve_of_level(st.woofer_pressure(d0, F_GRID)),
                  woofer_zma=curve_of_ohm(sb.impedance(sb.elements(bd), bd, F_GRID, zb)),
                  cd_frd=curve_of_level(st.cd_pressure(d0, F_GRID)),
                  cd_zma=curve_of_ohm(st.cd_impedance(d0, F_GRID)))
    r0, r1 = st.response(d0), st.response(d1)
    for key in ("spl", "woofer", "cd"):
        assert np.max(np.abs(r1[key] - r0[key])) < 0.05, key
    assert np.max(np.abs(np.abs(r1["impedance"]) - np.abs(r0["impedance"]))) < 0.05


def test_the_response_carries_the_measured_curves_as_they_were_written():
    """The dialog draws the file next to the branch it rules: the response hands those curves
    over as they were written, NaN where the microphone never saw anything."""
    d = BASE.with_(woofer_frd=flat_curve("db", 90.0), cd_frd=flat_curve("db", 96.0))
    r = st.response(d)
    assert np.nanmedian(r["measured_woofer"]) == pytest.approx(90.0, abs=1e-6)
    assert np.nanmedian(r["measured_cd"]) == pytest.approx(96.0, abs=1e-6)
    assert np.all(np.isnan(st.response(BASE)["measured_woofer"]))
    narrow = {"f": [200.0, 400.0, 800.0, 1600.0, 3200.0], "db": [88.0] * 5, "phase_deg": None}
    r = st.response(BASE.with_(woofer_frd=narrow))
    f = r["freqs"]
    inside = (f >= 200.0) & (f <= 3200.0)
    assert inside.any() and (~inside).any()
    assert np.all(np.isfinite(r["measured_woofer"][inside]))
    assert np.all(np.isnan(r["measured_woofer"][~inside]))


def test_the_summary_says_what_was_measured():
    d = BASE.with_(woofer_frd=flat_curve("db", 90.0), cd_zma=flat_curve("ohm", 8.0))
    assert st.measured_note(d) == "woofer FRD, horn driver ZMA"
    assert dict(st.summary(d))["Measured"] == "woofer FRD, horn driver ZMA"
    assert "Measured" not in dict(st.summary(BASE))


def test_measured_curves_ride_along_and_stay_out_of_the_keys():
    """The same treatment as the values of a search: a measurement is not a field of the design,
    so the caches of the geometry keep their keys, and it survives every copy of the design -
    while a curve that is not a curve, or a level offered as a load, is no measurement at all."""
    d = BASE.with_(lossy=True, woofer_frd=flat_curve("db", 90.0), cd_frd=flat_curve("db", 96.0),
                   woofer_zma=flat_curve("ohm", 8.0), cd_zma=flat_curve("ohm", 6.0))
    assert st._top_key(d) == st._top_key(BASE.with_(lossy=True))
    assert st.clamp(d).cd_zma, "the clamp keeps what was measured"
    again = d.with_(vb=40.0)
    for field in ("woofer_frd", "woofer_zma", "cd_frd", "cd_zma"):
        assert getattr(again, field) == getattr(d, field), field
    assert not d.with_(woofer_frd=None).woofer_frd
    assert not st.Design(d.driver, d.cd, **{k: getattr(d, k) for k in st._DESIGN_FIELDS}
                         ).woofer_frd, "a design starts without a measurement"
    assert not d.with_(woofer_zma=flat_curve("db", 90.0)).woofer_zma, \
        "a level offered as a load is no load"
    assert not d.with_(woofer_frd={"f": [1.0, 2.0], "db": [3.0, 4.0]}).woofer_frd, \
        "two rows are no curve"


def test_the_search_works_on_measured_curves():
    """The search of a crossover is solved against what the drivers really do; with measurements
    loaded it is solved against those, and its answer rides in the design like anywhere else."""
    d = BASE.with_(lossy=True, woofer_frd=flat_curve("db", 90.0), cd_frd=flat_curve("db", 96.0),
                   woofer_zma=flat_curve("ohm", 8.0), cd_zma=flat_curve("ohm", 8.0))
    model = so.Model(d)
    assert np.allclose(model.pw, st.P_REF * 10.0 ** (90.0 / 20.0) / st.SENS_VOLTS)
    assert np.allclose(model.z_cd, 8.0)
    ans = so.tune(d)
    assert ans["lp"] and ans["hp"], "the search answers on a measured crossover too"
    assert np.all(np.isfinite(st.response(d.with_(custom_parts=ans))["spl"]))


def test_export_curves_are_the_curves_of_the_dialog(tmp_path):
    """What the export writes is the response of the dialog at its volts and its distance, phase
    and level alike; and a file written from it reads back as that curve."""
    d = BASE.with_(pad=6.0)
    got = st.export_curves(d)
    r = st.response(d)
    for key in ("spl", "woofer", "cd"):
        assert got[key]["db"] == pytest.approx(r[key], abs=1e-9), key
    assert got["impedance"]["ohm"] == pytest.approx(np.abs(r["impedance"]), abs=1e-9)
    path = smeas.write_frd(tmp_path / "top.frd", got["freqs"], got["spl"]["db"],
                           got["spl"]["phase_deg"])
    back = smeas.read_frd(path)
    assert back["db"] == pytest.approx(got["spl"]["db"], abs=1e-4)
    assert back["phase_deg"] == pytest.approx(got["spl"]["phase_deg"], abs=0.05)
    zma = smeas.write_zma(tmp_path / "top.zma", got["freqs"], got["impedance"]["ohm"],
                          got["impedance"]["phase_deg"])
    assert smeas.read_zma(zma)["ohm"] == pytest.approx(got["impedance"]["ohm"], abs=1e-4)
