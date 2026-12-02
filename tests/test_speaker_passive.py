"""A cabinet with a passive radiator instead of a port.

The radiator is a cone without a motor: a mass, the spring of its suspension and the loss of
its surround, in series and in parallel with the air of the box, exactly where the duct of a
vented box stands (Small, "Passive-radiator loudspeaker systems", JAES 22 (1974)). That is
what is checked here, and every check is written against something outside the model.

*It is a duct with a spring.* With an infinitely soft suspension and the acoustic mass a duct
has, the box must answer with the response of that vented box.
*The tuning.* The formula of Small puts the anti-resonance - the dip in the velocity of the
cone - at the frequency it says, and mass on the radiator moves it the way a mass moves a
tuning; the tuning also stays above the free resonance of the radiator by the ratio Small
gives for it.
*The work it takes over.* At the tuning the cone stands still and the radiator is what
sounds, and the volume displacement it needs there is about twice that of the cone, which is
the rule of thumb the advice of the dialog quotes.
*The alignment.* The searches of the vented box are used with the grams as the free number.

Run with:  python -m pytest tests/test_speaker_passive.py
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from volura import speaker_box as sb  # noqa: E402
from volura.speaker_drivers import Driver  # noqa: E402

#: the same 15" PA woofer as tests/test_speaker_box.py, with round numbers
DRV = Driver(name="Test 15", brand="Tested", size_inch=15.0, fs=35.0, qts=0.35, qes=0.4,
             qms=4.7, vas=45.0, sd=800.0, xmax=6.0, re=6.0, le=0.6, pe=400.0, spl=0.0,
             cutout=383.0, frame=395.0, depth=150.0, bolts=8, bolt_circle=375.0, bolt_d=6.0)

#: a radiator of the same 800 cm2 as the cone, with a soft suspension of 120 litre and 60 g
#: of moving mass; the numbers are those of a 15" passive unit, not one of a maker
PR = dict(pr_sd=800.0e-4, pr_mms=60.0, pr_vas=120.0, pr_qms=6.0, pr_xmax=8.0, pr_count=1)


def passive(vb=60.0, **changes) -> sb.Design:
    """a passive box of the driver above, filled in with the radiator above"""
    return sb.Design(DRV, box="passive", alignment="manual", vb=vb, power=100.0,
                     **{**PR, **changes})


def tuned(fb=30.0, **changes) -> sb.Design:
    """the box above with the grams on the radiator that tune it to `fb`"""
    d = passive(**changes)
    return d.with_(pr_added=sb.pr_added_for(d, fb))


def mass_for_pr(map_acoustic, sd=800.0e-4, count=1) -> float:
    """grams of moving mass that give the acoustic mass `map_acoustic` of the branch"""
    return map_acoustic * max(1, int(count)) * sd ** 2 * 1e3


# ---------------------------------------------------------------- the fields

def test_a_passive_box_is_one_of_the_box_types():
    assert "passive" in sb.BOX_TYPES
    assert str(sb.BOX_LABELS["passive"])
    d = passive()
    assert d.box == "passive" and d.pr_sd == pytest.approx(0.08)
    assert d.pr_mms == 60.0 and d.pr_vas == 120.0 and d.pr_qms == 6.0
    assert d.pr_xmax == 8.0 and d.pr_count == 1 and d.pr_added == 0.0


def test_a_radiator_without_area_takes_the_area_of_the_driver():
    d = sb.Design(DRV, box="passive", vb=60.0, pr_mms=60.0, pr_vas=120.0)
    assert d.pr_sd == 0.0
    assert d.pr_sd_used == pytest.approx(DRV.sd * 1e-4)


def test_a_radiator_that_is_not_filled_in_is_no_radiator():
    assert sb.Design(DRV, box="passive", vb=60.0).has_radiator is False
    assert sb.Design(DRV, box="passive", vb=60.0, pr_mms=60.0).has_radiator is False
    assert sb.Design(DRV, box="passive", vb=60.0, pr_vas=120.0).has_radiator is False
    assert passive().has_radiator is True
    assert sb.Design(DRV, box="sealed", vb=60.0, **PR).has_radiator is False


def test_the_radiator_fields_are_clamped_like_the_rest():
    out = sb.clamp(passive(pr_count=9, pr_added=-20.0, pr_qms=0.0, pr_sd=-1.0,
                           pr_mms=-5.0, pr_xmax=-2.0))
    assert out.pr_count == sb.PR_COUNT_MAX
    assert out.pr_added == 0.0 and out.pr_sd == 0.0 and out.pr_mms == 0.0
    assert out.pr_xmax == 0.0
    assert out.pr_qms == sb.PR_QMS_DEFAULT            # 0 means: not filled in
    assert sb.clamp(passive(pr_count=0)).pr_count == sb.PR_COUNT_MIN
    assert sb.clamp(passive(pr_qms=0.01)).pr_qms == 0.5


def test_a_copy_of_a_design_keeps_the_radiator():
    d = passive(pr_added=25.0)
    assert d.with_(vb=40.0).pr_added == 25.0
    assert sb.clamp(d).pr_added == 25.0


# ---------------------------------------------------------------- the model

def test_a_radiator_without_a_suspension_is_the_duct_of_a_vented_box():
    """the model of Small must fall over into the model of the vented box"""
    vented = sb.Design(DRV, box="vented", alignment="manual", vb=60.0, fb=40.0,
                       power=100.0, filters=False, qp=0.0)
    e = sb.elements(vented)
    mms = mass_for_pr(e["map"])
    # an infinitely soft suspension: the spring of the branch is gone, so only its mass is
    # left, and with Qp 0 the duct has no loss either - which is what the mass of a
    # radiator with an infinite compliance ends up with too
    soft = passive(filters=False, qp=0.0, pr_mms=mms, pr_vas=1e7, pr_qms=1e3)
    assert soft.pr_fb == pytest.approx(40.0, rel=1e-3)
    f = np.logspace(1.0, math.log10(500.0), 121)
    a = sb.pressure_spl(vented, sb.loop_currents(vented, f, 100.0)[2], f)
    b = sb.pressure_spl(soft, sb.loop_currents(soft, f, 100.0)[2], f)
    assert float(np.max(np.abs(a - b))) < 0.2


def test_the_tuning_of_the_box_is_the_formula_of_small():
    d = tuned(30.0, filters=False)
    e = sb.elements(d)
    pr = sb.radiator(d)
    fb = math.sqrt((1.0 / e["cab"] + 1.0 / pr["cap"]) / pr["map"]) / (2.0 * math.pi)
    assert d.pr_fb == pytest.approx(fb)
    assert e["fb"] == pytest.approx(fb)
    # and that is the anti-resonance: the frequency at which the cone stands still
    f = np.logspace(math.log10(15.0), math.log10(60.0), 4000)
    ud, up, u0, zb = sb.loop_currents(d, f, 100.0, filtered=False)
    assert float(f[int(np.argmin(np.abs(ud)))]) == pytest.approx(d.pr_fb, rel=0.02)
    # the tuning stands above the free resonance of the radiator by the ratio of Small
    assert pr["fs"] < d.pr_fb
    assert pr["fs"] * math.sqrt(1.0 + PR["pr_vas"] / 60.0) == pytest.approx(d.pr_fb,
                                                                            rel=1e-6)


def test_mass_on_the_radiator_tunes_the_box_down():
    d = passive()
    assert passive(pr_added=d.pr_mms).pr_fb == pytest.approx(d.pr_fb / math.sqrt(2.0))
    assert passive(pr_added=50.0).pr_fb < d.pr_fb
    assert passive(pr_count=2).pr_fb > d.pr_fb        # two of them make the mass lighter
    # two of them also double the compliance they bring, like two suspensions in parallel
    assert sb.radiator(passive(pr_count=2))["cap"] == pytest.approx(
        2.0 * sb.radiator(d)["cap"])


def test_the_grams_to_add_come_back_as_the_tuning_that_was_asked_for():
    d = passive()
    for want in (22.0, 32.0, 45.0):
        d2 = d.with_(pr_added=sb.pr_added_for(d, want))
        assert d2.pr_added > 0.0
        assert d2.pr_fb == pytest.approx(want, rel=1e-6)
    # two radiators of the same type are one of twice the area and twice the mass, which
    # halves the acoustic mass and doubles the spring they bring
    one = sb.radiator(passive())
    two = sb.radiator(passive(pr_count=2))
    assert two["map"] == pytest.approx(one["map"] / 2.0)
    assert two["cap"] == pytest.approx(2.0 * one["cap"])
    assert two["sd"] == pytest.approx(2.0 * one["sd"])
    two = passive(pr_count=2)
    two = two.with_(pr_added=sb.pr_added_for(two, 32.0))
    assert two.pr_fb == pytest.approx(32.0, rel=1e-6)
    assert two.pr_added > 0.0
    # a radiator that is already too heavy to reach a high tuning needs nothing
    assert sb.pr_added_for(d, 200.0) == 0.0
    assert sb.pr_added_for(sb.Design(DRV, box="vented", vb=60.0), 40.0) == 0.0
    assert sb.pr_added_for(passive(vb=0.0), 40.0) == 0.0
    assert sb.pr_added_for(passive(), 0.0) == 0.0


def test_at_the_tuning_the_radiator_is_what_sounds():
    d = tuned(30.0, filters=False)
    f = np.array([d.pr_fb])
    ud, up, u0, zb = sb.loop_currents(d, f, 100.0, filtered=False)
    # the cone stands still and everything that sounds comes off the radiator
    assert abs(abs(u0[0]) - abs(up[0])) / abs(u0[0]) < 0.05
    assert abs(ud[0]) < 0.4 * abs(up[0])
    # and over the band the radiator has to make about twice the volume displacement of the
    # cone, which is the rule of thumb of PR_VD_RULE
    band = np.logspace(math.log10(12.0), math.log10(90.0), 900)
    ud2, up2, _u0, _zb = sb.loop_currents(d, band, 100.0, filtered=False)
    need = float(np.max(np.abs(up2))) / float(np.max(np.abs(ud2)[band < d.pr_fb]))
    assert 1.3 < need < 3.0


def test_a_radiator_with_twice_the_area_travels_half_as_far():
    small, big = tuned(30.0), tuned(30.0, pr_sd=0.16)
    assert big.pr_fb == pytest.approx(small.pr_fb)
    a = float(sb.response(DRV, small, np.array([small.pr_fb]))["radiator_mm"][0])
    b = float(sb.response(DRV, big, np.array([big.pr_fb]))["radiator_mm"][0])
    assert b == pytest.approx(a / 2.0, rel=1e-6)
    # and the radiator travels as far as its own velocity and area say it does, peak to peak,
    # with the filter the box has
    f = np.array([small.pr_fb])
    ud, up, u0, zb = sb.loop_currents(small, f, 100.0, filtered=True)
    assert a == pytest.approx(math.sqrt(2.0) * abs(up[0])
                              / (2.0 * math.pi * f[0] * small.pr_sd_used) * 1e3, rel=1e-6)


def test_the_sound_of_the_box_is_the_cone_and_the_radiator_together():
    d = tuned(30.0, filters=False)
    f = np.logspace(math.log10(2.0), math.log10(300.0), 1200)
    ud, up, u0, zb = sb.loop_currents(d, f, 100.0, filtered=False)
    assert float(np.max(np.abs(u0 - (ud - up)))) < 1e-12
    spl = sb.pressure_spl(d, u0, f)
    at = int(np.argmin(np.abs(f - d.pr_fb)))
    # at the tuning the radiator is what sounds, and it is more than the cone alone can do
    assert float(spl[at]) > float(sb.pressure_spl(d, ud, f)[at]) + 6.0
    # the corner is as steep as a vented box, but below it the spring of the suspension lets
    # the air move anyway: a tail of a few dB per octave where a duct gives twenty-four
    corner = float(np.interp(d.pr_fb, f, spl) - np.interp(d.pr_fb / 2.0, f, spl))
    tail = float(np.interp(4.0, f, spl) - np.interp(2.0, f, spl))
    assert corner > 24.0
    assert tail < 12.0
    # the same box without the radiator is a sealed one, and it cannot reach nearly as low:
    # the air of 60 litre with the suspension of the cone gives a much higher corner
    sealed = sb.Design(DRV, box="sealed", alignment="manual", vb=60.0, power=100.0,
                       filters=False)
    sealed = sealed.with_(fb=DRV.fs * math.sqrt((DRV.vas + sealed.vb) / sealed.vb))
    assert sb.bandwidth(d)["f3"] < sb.bandwidth(sealed)["f3"] - 10.0


def test_the_spring_of_the_radiator_is_what_closes_the_box_at_the_low_end():
    """at the lowest frequencies cone and radiator move as one box of Vb + Vas_pr"""
    d = tuned(30.0, filters=False, ql=1e6)
    f = np.array([4.0])
    ud, up, u0, zb = sb.loop_currents(d, f, 100.0, filtered=False)
    assert abs(u0[0]) / abs(ud[0]) == pytest.approx(60.0 / (60.0 + PR["pr_vas"]), rel=0.05)


def test_the_max_spl_of_a_passive_box_is_limited_by_the_radiator():
    d = tuned(30.0, pr_xmax=2.0)                     # a radiator that gives out soon
    r = sb.response(DRV, d, np.logspace(math.log10(15.0), math.log10(120.0), 61))
    keys = {str(k) for k in r["max_spl_limit"]}
    assert "radiator" in keys
    assert "port" not in keys
    assert str(sb.SPL_LIMITS["radiator"])
    # without an Xmax of its own the radiator adds no limit
    r = sb.response(DRV, tuned(30.0, pr_xmax=0.0), np.logspace(1.0, 2.0, 21))
    assert "radiator" not in {str(k) for k in r["max_spl_limit"]}


def test_the_air_of_the_design_moves_the_radiator_too():
    """the compliance of the box and of the suspension both follow the air (T205a)"""
    from volura import speaker_air as sa
    d = passive()
    warm = d.with_(air=sa.Air(temp_c=40.0))
    assert warm.rho < d.rho and warm.c > d.c
    assert warm.pr_fb != pytest.approx(d.pr_fb, abs=1e-6)
    # both compliances are volumes of air, so the tuning goes with c sqrt(rho)
    assert warm.pr_fb / d.pr_fb == pytest.approx(
        (warm.c / d.c) * math.sqrt(warm.rho / d.rho), rel=1e-9)


def test_a_passive_box_without_radiator_data_is_only_a_spring():
    d = sb.Design(DRV, box="passive", alignment="manual", vb=60.0)
    sealed = sb.Design(DRV, box="sealed", alignment="manual", vb=60.0)
    f = np.logspace(1.0, 2.6, 61)
    assert d.ql_used == sealed.ql_used
    assert d.pr_fb == 0.0
    assert sb.radiator(d) == {}
    a = sb.response(DRV, d, f)["spl"]
    b = sb.response(DRV, sealed, f)["spl"]
    assert float(np.max(np.abs(a - b))) < 1e-9


# ---------------------------------------------------------------- the alignment

def test_a_manual_passive_box_keeps_its_volume_and_gets_its_grams():
    a = sb.align(passive(fb=32.0))
    assert a.vb == pytest.approx(60.0)
    assert a.fb == pytest.approx(a.pr_fb)
    assert a.fb == pytest.approx(32.0, rel=1e-6)
    assert a.pr_added > 0.0
    # a tuning the radiator cannot be made heavy enough for is left at what it gives
    stiff = passive(fb=200.0, pr_mms=900.0)
    a = sb.align(stiff)
    assert a.pr_added == 0.0
    assert a.fb == pytest.approx(a.pr_fb)
    assert a.pr_fb < 200.0 and a.pr_fb > 0.0


def test_the_flat_alignment_tunes_a_passive_box_by_weighing_mass():
    d = sb.align(sb.Design(DRV, box="passive", alignment="flat", power=100.0, **PR))
    assert d.vb > 0.0 and d.pr_added > 0.0
    assert d.fb == pytest.approx(d.pr_fb)
    band = sb.bandwidth(d)
    assert band["ripple"] <= sb.FLAT_RIPPLE + 0.5
    assert band["f3"] < DRV.fs * 1.35
    # a box of that volume and that tuning is what the search picked: nothing else in the
    # neighbourhood of it is flatter and lower
    worse = d.with_(pr_added=d.pr_added * 0.5)
    assert sb.bandwidth(worse)["f3"] > band["f3"]
    assert d.vb != pytest.approx(sb.sealed_volume(d))


def test_the_named_alignments_tune_the_radiator_to_their_own_tuning():
    d = sb.align(sb.Design(DRV, box="passive", alignment="qb3", power=100.0, **PR))
    alpha, h = sb._qb3_point(DRV.qts)
    assert d.vb == pytest.approx(DRV.vas / alpha, rel=0.02)
    assert d.fb == pytest.approx(h * DRV.fs, rel=0.02)
    assert d.pr_added > 0.0


def test_a_passive_box_without_a_radiator_is_aligned_as_a_sealed_one():
    pas = sb.align(sb.Design(DRV, box="passive", alignment="flat", power=100.0))
    sea = sb.align(sb.Design(DRV, box="sealed", alignment="flat", power=100.0))
    assert pas.vb == pytest.approx(sea.vb)
    assert pas.fb == pytest.approx(sea.fb)
    assert pas.pr_added == 0.0


def test_a_compact_passive_box_keeps_the_volume_the_user_gave():
    d = sb.align(sb.Design(DRV, box="passive", alignment="compact", vb=40.0, power=100.0,
                           **PR))
    assert d.vb == pytest.approx(40.0)
    assert d.fb == pytest.approx(d.pr_fb)
    assert d.fb > 0.0


# ---------------------------------------------------------------- the advice

def test_the_advice_asks_for_the_data_of_a_radiator():
    out = sb.warnings(sb.Design(DRV, box="passive", alignment="flat", power=100.0))
    assert any("radiator" in str(w).lower() for w in out)
    assert sb.radiator_warnings(sb.Design(DRV, box="vented", vb=60.0, fb=40.0)) == []


def test_the_advice_knows_the_rule_of_twice_the_volume_displacement():
    thin = tuned(30.0, pr_xmax=2.0)          # 800 cm2 x 2 mm against 800 cm2 x 6 mm
    assert sb.pr_vd_ratio(thin) == pytest.approx(2.0 / 6.0)
    assert any("volume displacement" in str(w) for w in sb.radiator_warnings(thin))
    good = tuned(30.0, pr_xmax=12.0)
    assert sb.pr_vd_ratio(good) == pytest.approx(2.0)
    assert sb.radiator_warnings(good) == []
    # two of them make it whole again
    assert sb.pr_vd_ratio(tuned(30.0, pr_xmax=6.0, pr_count=2)) == pytest.approx(2.0)


def test_a_kilogramme_on_one_radiator_is_called_out():
    heavy = tuned(30.0, pr_mms=1200.0)
    assert any("on one radiator" in str(w) for w in sb.radiator_warnings(heavy))
    normal = tuned(30.0, pr_added=sb.PR_GRAMS_MANY - 100.0)
    assert not any("on one radiator" in str(w) for w in sb.radiator_warnings(normal))
    # a suspension that is too stiff for the box asks for that mass by itself, and the
    # advice sees the grams the search of the alignment put on the radiator
    stiff = sb.Design(DRV, box="passive", alignment="flat", vb=1.0, power=100.0,
                      **{**PR, "pr_vas": 1.0})
    built = sb.cabinet(stiff)["design"]
    assert built.pr_mms + built.pr_added > sb.PR_GRAMS_MANY
    assert any("on one radiator" in str(w) for w in sb.warnings(stiff))


def test_the_rule_says_nothing_about_a_box_it_cannot_judge():
    from dataclasses import replace as dreplace
    assert sb.pr_vd_ratio(sb.Design(DRV, box="passive", vb=60.0)) == 0.0
    assert sb.pr_vd_ratio(tuned(30.0, pr_xmax=0.0)) == 0.0
    assert sb.pr_vd_ratio(tuned(30.0).with_(driver=dreplace(DRV, xmax=0.0))) == 0.0


# ---------------------------------------------------------------- the cabinet

def test_a_passive_box_still_fits_a_cabinet():
    cab = sb.cabinet(tuned(30.0))
    assert cab["air"]["net"] == pytest.approx(60.0, abs=1.0)
    assert cab["port"] is None
    built = sb.built_design(tuned(30.0))
    assert built.box == "passive"
    # the grams were weighed for the litre the user asked for; the built box holds a hair
    # more or less, and the tuning of the radiator follows that
    assert built.fb == pytest.approx(built.pr_fb, rel=1e-3)
    assert built.fb == pytest.approx(30.0, rel=1e-3)


def test_the_lining_of_a_passive_box_leaves_the_diaphragm_free():
    """a box with a radiator has no duct, so its advice speaks of the radiator"""
    lined = sb.damping(tuned(30.0))
    assert lined["kind"] == "line"
    assert "radiator" in lined["text"] and "port" not in lined["text"]
    assert lined["area"] == pytest.approx(
        sb.lining_area(sb.cabinet(tuned(30.0))["inner"]), rel=1e-9)
    # without the data of a radiator the box is built sealed, and is filled like one
    bare = sb.damping(passive(pr_mms=0.0, pr_vas=0.0))
    assert bare["kind"] == "fill"
    assert "radiator" not in bare["text"] and "port" not in bare["text"]
