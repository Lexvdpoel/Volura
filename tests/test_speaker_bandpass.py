"""A bandpass box: two chambers, the ports in them and the band between their corners.

``speaker_bandpass`` works the 4th and 6th order box and the horn-mouth bandpass out of the
Thiele-Small data of a driver. As in ``test_speaker_box`` nothing here trusts the module with
its own arithmetic; four things are checked.

*The circuit.* The loop of the two chambers is solved a second time in these tests, from the
node equations of the chambers and the loop equation of the cone, on a matrix and not with the
reduced formula of the module; the cone and the flow of the ports come out the same to a
hundredth dB. A rear port that is shut makes the 6th order the 4th again, and a rear port that
is open takes the level out of the band, which is what it is there for. A duct of one area is
the port of the same mass length, which is how the port and its radiation impedance are one
and the same air at the lowest notes.

*The band.* The level is the loudest point *of the band*, the ripple its highest minus its
lowest point and the corners are sought from the edges of the band outwards, so the peak a
bandpass has far above its band does not become the level of that band. The response is linear
in power and the two ports of a 6th order add as the complex flows they are.

*The rules.* Everything the user left at 0 is filled in and everything the user filled in
stays; the rear chamber follows from `fc = fs sqrt(1 + Vas / Vr)`, the throat of a horn is the
cone divided by the compression and the mouth is never smaller than the throat.

*The alignment.* What the user left at 0 is searched and what was filled in is left alone, and
for every one of the three kinds the band comes out flatter than the rules made it and under
three decibels of ripple - the flat and quiet answer is not what the search is for.

Run with:  python -m pytest tests/test_speaker_bandpass.py
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from volura import speaker_bandpass as bp  # noqa: E402
from volura import speaker_box as sb  # noqa: E402
from volura.speaker_drivers import Driver, find_driver  # noqa: E402

#: a 15" sub with round numbers: a low resonance, a low Qts and a lot of air, which is what a
#: bandpass wants behind the cone
SUB = Driver(name="Test 15", brand="Tested", size_inch=15.0, fs=32.0, qts=0.32, qes=0.45,
             qms=8.0, vas=110.0, sd=540.0, xmax=7.0, re=5.5, le=1.0, pe=300.0, spl=0.0,
             cutout=300.0, frame=315.0, depth=180.0, bolts=8, bolt_circle=290.0, bolt_d=6.5)

#: a 12" that is stiffer and smaller: the same rules on a driver with half the air
MID = Driver(name="Test 12", brand="Tested", size_inch=12.0, fs=40.0, qts=0.40, qes=0.55,
             qms=6.0, vas=55.0, sd=350.0, xmax=5.0, re=6.5, le=0.8, pe=200.0, spl=0.0,
             cutout=250.0, frame=265.0, depth=140.0, bolts=8, bolt_circle=240.0, bolt_d=6.0)

#: an 18" that stops deep enough to reach the low corner with a chamber of less than twice
#: Vas, so the rules can be compared with the sealed-corner formula without the bound in the
#: way
DEEP = Driver(name="Test 18", brand="Tested", size_inch=18.0, fs=25.0, qts=0.35, qes=0.42,
              qms=7.0, vas=180.0, sd=700.0, xmax=9.0, re=5.0, le=1.2, pe=500.0, spl=0.0,
              cutout=420.0, frame=460.0, depth=210.0, bolts=8, bolt_circle=440.0, bolt_d=8.0)

#: the built-in subs the alignment has to be good for, 12" to 18"
BUILT_INS = ("18DS115", "18LW2400", "15PS100", "12PS100")

FOURTH = bp.rules(bp.Design(SUB, kind="4th", power=200.0))
SIXTH = bp.rules(bp.Design(SUB, kind="6th", power=200.0))
HORN = bp.rules(bp.Design(SUB, kind="horn", power=200.0))
GROUP = sb.group(SUB, 1, "parallel")
BAND = np.linspace(30.0, 100.0, 71)


def nodal_flows(d, f):
    """the cone and the flow that sounds, of the node equations of the box and nothing else

    The chambers are two nodes with the admittance of their air, their leakage and their port,
    the cone is the volume source that takes from the one and pushes into the other, and the
    loop closes over the pressure difference across it. Solved on a matrix per frequency, so
    that none of the algebra of the module is used twice.
    """
    g = sb.group(d.driver, d.count, d.wiring)
    jw = 2j * np.pi * np.asarray(f, dtype=float)
    front = bp.chamber(d.vf, d.fb, d.ql)
    rear = bp.chamber(d.vr, d.fr if d.kind == "6th" else bp.chamber_resonance(g, d.vr), d.ql)
    pb = (bp.horn_branch(d, f, d.af) if d.kind == "horn"
          else bp.port_branch(bp.duct(d.vf, d.fb, d.af, d.nf, d.qp), f))
    yf = jw * front["cab"] + 1.0 / front["ral"] + 1.0 / pb
    yr = jw * rear["cab"] + 1.0 / rear["ral"]
    rb = None
    if d.kind == "6th":
        rb = bp.port_branch(bp.duct(d.vr, d.fr, d.ar, d.nr, d.qp), f)
        yr = yr + 1.0 / rb
    zms = g["ras"] + g["rae"] + jw * g["mas"] + 1.0 / (jw * g["cas"])
    pg = g["bl"] * math.sqrt(d.power_used / (g["n"] * g["re"])) / g["sd_one"]
    shape = np.shape(f)
    ud = np.zeros(shape, dtype=complex)
    pf = np.zeros(shape, dtype=complex)
    pr = np.zeros(shape, dtype=complex)
    for k in range(len(f)):
        a = np.array([[1.0, -yf[k], 0.0], [1.0, 0.0, yr[k]], [zms[k], 1.0, -1.0]],
                     dtype=complex)
        ud[k], pf[k], pr[k] = np.linalg.solve(a, np.array([0.0, 0.0, pg], dtype=complex))
    up = pf / pb
    ur = pr / rb if rb is not None else np.zeros(shape, dtype=complex)
    return ud, up - ur


def db(a, b):
    """how far `a` and `b` are apart, in decibels of their own size"""
    return 20.0 * np.log10(np.abs(a) / np.abs(b))


def test_the_loop_of_the_two_chambers_is_the_one_its_node_equations_solve():
    for d in (FOURTH, SIXTH, HORN):
        got = bp.currents(d, BAND)
        ud, u0 = nodal_flows(d, BAND)
        assert np.max(np.abs(db(u0, got["port"] - got["rear"]))) < 0.01
        assert np.max(np.abs(db(ud, got["cone"]))) < 0.01
        assert np.all(np.abs(got["zf"]) > 0.0) and np.all(np.abs(got["zr"]) > 0.0)


def test_the_leakage_of_a_sealed_chamber_is_counted_at_its_own_resonance():
    # the rear chamber of a 4th order is a sealed box, so its leakage belongs to the note
    # that chamber rings with the driver and not to the tuning of the front port - which is
    # exactly what speaker_box does for a sealed cabinet
    fc = bp.chamber_resonance(GROUP, FOURTH.vr)
    rear = bp.chamber(FOURTH.vr, fc, FOURTH.ql)
    box = sb.elements(sb.Design(SUB, box="sealed", alignment="manual", vb=FOURTH.vr, fb=fc,
                                ql=FOURTH.ql))
    assert fc == pytest.approx(GROUP["fs"] * math.sqrt(1.5), rel=1e-9)
    assert fc < FOURTH.fb                            # not the note of the front port
    assert rear["cab"] == pytest.approx(box["cab"], rel=1e-12)
    assert rear["ral"] == pytest.approx(box["ral"], rel=1e-12)
    got = bp.currents(FOURTH, np.array([60.0]))
    adm = 1.0 / got["zr"][0]
    assert adm.imag == pytest.approx(2.0 * np.pi * 60.0 * rear["cab"], rel=1e-9)
    assert adm.real == pytest.approx(1.0 / rear["ral"], rel=1e-9)
    # the front chamber keeps the Helmholtz tuning of the port that is in it
    front = 1.0 / got["zf"][0] - 1.0 / got["port_branch"][0]
    assert front.real == pytest.approx(1.0 / bp.chamber(FOURTH.vf, FOURTH.fb,
                                                        FOURTH.ql)["ral"], rel=1e-9)
    # and a 6th order counts the rear leakage at fr, the note its own rear port speaks
    six = bp.currents(SIXTH, np.array([60.0]))
    back = 1.0 / six["zr"][0] - 1.0 / six["rear_branch"][0]
    assert back.real == pytest.approx(1.0 / bp.chamber(SIXTH.vr, SIXTH.fr, SIXTH.ql)["ral"],
                                      rel=1e-9)


def test_a_rear_port_that_is_shut_makes_the_sixth_order_the_fourth_again():
    f = np.linspace(25.0, 110.0, 86)
    # a shut port leaves the rear chamber sealed, so the two designs are then the same box
    # and the leakage of that chamber is counted at its own resonance in both: the tuning fr
    # of the rear port only says at which note that port speaks, and it speaks nowhere now
    sealed = SIXTH.with_(fr=bp.chamber_resonance(GROUP, SIXTH.vr))
    four = bp.response(sealed.with_(kind="4th", ar=0.0), f)["spl"]
    shut = bp.response(sealed.with_(ar=1e-9), f)["spl"]
    assert np.max(np.abs(shut - four)) < 0.1
    # the open rear port speaks against the front one across the cone, which is exactly what
    # makes the two of them sound together: a 6th order is louder than the same box without it
    six = np.abs(bp.response(SIXTH, f)["u0"])
    front = np.abs(bp.response(SIXTH, f)["port_flow"])
    assert np.max(six) > np.max(front) > 0.0
    assert np.max(six) > np.max(np.abs(bp.response(SIXTH.with_(kind="4th"), f)["u0"]))
    assert np.any(np.abs(db(six, front)) > 1.0)


def test_a_duct_of_one_area_is_the_port_of_the_same_mass_length():
    port = bp.rules(bp.Design(SUB, kind="4th", vf=20.0, fb=50.0, af=0.005, power=200.0,
                              qp=0.0))
    duct = bp.duct(port.vf, port.fb, port.af, port.nf, port.qp)
    # the same air: the area of the mouth is the area of the port and the length of the duct
    # is what is left of the Helmholtz column once the mouth has had its end correction
    horn = port.with_(kind="horn", horn_length=1000.0 * duct["mass_length"],
                      horn_mouth=port.af)
    assert duct["mass_length"] < duct["leff"]
    assert bp.horn_area(0.0, horn, port.af) == pytest.approx(port.af, rel=1e-9)
    assert bp.horn_area(horn.horn_length, horn, port.af) == pytest.approx(port.af, rel=1e-5)
    f = np.linspace(15.0, 60.0, 46)                 # where the column is short of a wavelength
    assert np.max(np.abs(bp.response(port, f)["spl"]
                         - bp.response(horn, f)["spl"])) < 0.5


def test_a_front_chamber_that_is_short_circuited_leaves_a_sealed_box():
    # the limit of the model, against the independent one of speaker_box: 0.05 litre behind a
    # port tuned at 20 kHz is nothing at all, so the cone speaks through that port as it does
    # straight out of a sealed box. The port is wide on purpose: its own loss Rap, counted at
    # so absurd a tuning, is not what this comparison is about.
    drv = find_driver("18DS115")
    f = np.linspace(20.0, 150.0, 131)
    box = sb.Design(drv, box="sealed", alignment="manual", vb=150.0, ql=50.0, power=400.0,
                    filters=False)
    ref = sb.response(drv, box, f)["spl"]
    got = bp.response(bp.Design(drv, kind="4th", vr=150.0, vf=0.05, fb=20000.0, af=0.2,
                                power=400.0, ql=50.0), f)["spl"]
    assert np.max(np.abs(got - ref)) < 0.5


def test_the_band_is_measured_over_the_band_and_not_over_the_whole_curve():
    b = bp.bandwidth(FOURTH, 40.0, 80.0)
    f, spl = b["freqs"], b["spl"]
    keep = (f >= 40.0) & (f <= 80.0)
    assert b["level"] == pytest.approx(float(np.max(spl[keep])), rel=1e-12)
    assert b["ripple"] == pytest.approx(float(np.max(spl[keep]) - np.min(spl[keep])),
                                        rel=1e-12)
    assert b["f3_lo"] <= 40.0 + 1e-9 and b["f3_hi"] >= 80.0 - 1e-9
    # the level of the band is not the peak of the curve: a bandpass can be loudest far
    # above its band, and that peak may not be what the band is quoted on
    assert b["level"] <= float(np.max(spl)) + 1e-9


def test_a_band_the_curve_does_not_cover_still_gives_a_number():
    b = bp.bandwidth(FOURTH, 80.0, 40.0)               # the two edges the wrong way round
    assert math.isfinite(b["level"]) and b["level"] > -200.0
    assert b["ripple"] >= 0.0 and len(b["freqs"]) == len(b["spl"])


def test_the_curves_are_those_of_a_cabinet_with_two_of_their_own():
    r = bp.response(FOURTH, BAND)
    assert set(r) == {"freqs", "spl", "u0", "excursion_mm", "port_ms", "rear_port_ms",
                      "impedance", "cone", "port_flow", "rear_flow"}
    assert np.all(r["excursion_mm"] > 0.0) and np.all(np.isfinite(r["impedance"]))
    assert np.all(r["port_ms"] > 0.0)
    assert not np.any(r["rear_flow"]) and not np.any(r["rear_port_ms"])
    six = bp.response(SIXTH, BAND)
    assert np.any(six["rear_flow"]) and np.max(six["rear_port_ms"]) > 0.0


def test_the_response_is_linear_in_power():
    one = bp.response(FOURTH, np.array([50.0]), 200.0)["spl"][0]
    two = bp.response(FOURTH, np.array([50.0]), 400.0)["spl"][0]
    assert two - one == pytest.approx(10.0 * math.log10(2.0), abs=1e-3)
    assert bp.response(FOURTH.with_(power=0.0), np.array([50.0]))["spl"][0] == \
        pytest.approx(bp.response(FOURTH.with_(power=SUB.pe), np.array([50.0]))["spl"][0],
                      rel=1e-12)


def test_the_speed_of_the_air_halves_when_the_port_doubles_in_area():
    lean = FOURTH.with_(af=0.02)
    wide = FOURTH.with_(af=0.04)
    slow = np.max(bp.response(wide)["port_ms"])
    fast = np.max(bp.response(lean)["port_ms"])
    assert slow == pytest.approx(0.5 * fast, rel=0.05)
    # the flow is set by the tuning and the chamber, not by the area of the tube
    assert (np.max(np.abs(bp.response(wide)["u0"]))
            == pytest.approx(np.max(np.abs(bp.response(lean)["u0"])), rel=0.05))


def test_the_rules_fill_what_the_user_left_at_zero_and_leave_the_rest():
    assert FOURTH.kind == "4th"
    assert FOURTH.vr > 0.0 and FOURTH.vf > 0.0 and FOURTH.fb > 0.0
    assert FOURTH.af > 0.0 and FOURTH.ar == 0.0 and FOURTH.fr == 0.0
    assert 0.0 < SIXTH.fr < SIXTH.fb and SIXTH.ar > 0.0
    assert bp.rules(FOURTH.with_(kind="4th")) is not FOURTH
    deep = bp.rules(bp.Design(DEEP, kind="4th", power=200.0))
    gd = sb.group(DEEP, 1, "parallel")
    assert deep.vr == pytest.approx(gd["vas"] * 1e3 / ((bp.BAND_LO / gd["fs"]) ** 2 - 1.0),
                                    rel=1e-9)
    assert deep.vr < bp.rear_bounds(gd, 1)[1]        # here the formula decided, not the bound
    # SUB would need five times Vas for the low corner: the rules keep the buildable bound
    assert FOURTH.vr == pytest.approx(bp.rear_bounds(GROUP, 1)[1])
    assert FOURTH.vf < FOURTH.vr                    # the front chamber is the stiff one
    filled = bp.rules(bp.Design(SUB, kind="6th", vr=40.0, vf=8.0, fb=45.0, fr=38.0,
                                af=0.02, ar=0.03))
    assert (filled.vr, filled.vf, filled.fb, filled.fr, filled.af, filled.ar) == \
        (40.0, 8.0, 45.0, 38.0, 0.02, 0.03)


def test_the_rules_of_a_horn_take_the_throat_from_the_cone_and_the_mouth_from_the_law():
    assert HORN.horn_length == pytest.approx(bp.HORN_LENGTH)
    assert HORN.af == pytest.approx(SUB.sd * 1e-4 / bp.COMPRESSION, rel=1e-9)
    assert HORN.horn_mouth == pytest.approx(bp.HORN_MOUTH)   # the duct the design came with
    assert HORN.horn_mouth > HORN.af
    auto = bp.rules(bp.Design(SUB, kind="horn", horn_mouth=0.0, power=200.0))
    assert auto.horn_mouth == pytest.approx(max(bp.HORN_MOUTH, 4.0 * auto.af), rel=1e-9)
    assert bp.rules(bp.Design(SUB, kind="horn", horn_length=0.0)).horn_length == \
        pytest.approx(bp.HORN_LENGTH)
    small = bp.rules(bp.Design(SUB, kind="horn", horn_mouth=1e-4))
    assert small.horn_mouth == pytest.approx(1e-4)   # the user may ask for a duct
    assert bp.horn_area(small.horn_length / 2.0, small, small.af) >= small.af
    assert bp.horn_area(-10.0, small, small.af) == pytest.approx(small.af, rel=1e-9)
    assert bp.horn_area(1e9, small, small.af) == pytest.approx(small.af, rel=1e-5)


def test_the_chamber_of_a_note_the_driver_cannot_reach_is_a_big_box_and_not_a_division():
    g = sb.group(SUB, 1, "parallel")
    assert bp.sealed_volume(g, g["fs"] * math.sqrt(2.0)) == pytest.approx(g["vas"] * 1e3,
                                                                         rel=1e-9)
    assert bp.sealed_volume(g, 0.5 * g["fs"]) == pytest.approx(8.0 * g["vas"] * 1e3, rel=1e-9)
    assert bp.sealed_volume(g, g["fs"]) == pytest.approx(8.0 * g["vas"] * 1e3)
    assert bp.sealed_volume(g, 2000.0) > 0.0 and math.isfinite(bp.sealed_volume(g, 2000.0))


def test_the_rear_chamber_stays_inside_what_is_buildable():
    lo, hi = bp.rear_bounds(GROUP, 1)
    assert (lo, hi) == (0.2 * SUB.vas, min(2.0 * SUB.vas, bp.VR_LITRES_MAX))
    # two drivers share twice the air of one, but the cabinet stays capped at 400 litre each
    two = bp.rear_bounds(sb.group(SUB, 2, "parallel"), 2)
    assert two == (0.4 * SUB.vas, min(4.0 * SUB.vas, 2.0 * bp.VR_LITRES_MAX))
    # a driver without air is a strange driver: speaker_box already refuses it, but the
    # bounds themselves do not divide by it
    empty = bp.rear_bounds({"fs": 30.0, "vas": 0.0}, 1)
    assert all(math.isfinite(v) and v >= 0.0 for v in empty) and empty[1] >= empty[0]
    # nothing the rules fill for a built-in is outside the bounds
    for name in BUILT_INS:
        for count in (1, 2):
            d = bp.rules(bp.Design(name, kind="6th", count=count, power=400.0))
            low, high = bp.rear_bounds(sb.group(d.driver, d.count, d.wiring), d.count)
            assert low <= d.vr <= high, (name, count, d.vr)
    # the search stays inside them too, even for a low corner the driver cannot reach: then
    # the bound is kept and bandwidth reports the f3 that is really there
    deep = bp.align(bp.Design("18LW2400", kind="6th", power=400.0), 18.0, 60.0)
    gg = sb.group(deep.driver, 1, "parallel")
    lo, hi = bp.rear_bounds(gg, 1)
    assert bp.sealed_volume(gg, 18.0) > hi          # the corner wants more than this
    assert lo <= deep.vr <= hi, (deep.vr, lo, hi)
    band = bp.bandwidth(deep)
    assert band["f3_lo"] > 0.0 and band["ripple"] >= 0.0


def test_a_horn_is_cut_into_segments_that_together_are_the_duct_again():
    segs = bp.horn_segments(HORN, HORN.af)
    assert segs[0][0] == pytest.approx(HORN.af, rel=1e-9)
    assert segs[-1][1] == pytest.approx(HORN.horn_mouth, rel=1e-6)
    assert sum(s[2] for s in segs) == pytest.approx(HORN.horn_length, rel=1e-9)
    assert all(s[1] > 0.0 and s[2] > 0.0 for s in segs)
    assert len(segs) >= bp.SEG_MIN
    assert len(bp.horn_segments(HORN.with_(horn_length=1.0), HORN.af)) == bp.SEG_MIN


def test_the_search_flattens_the_band_of_every_kind():
    for drv, kind in ((SUB, "4th"), (SUB, "6th"), (MID, "4th")):
        start = bp.bandwidth(bp.rules(bp.Design(drv, kind=kind, power=200.0)))
        got = bp.bandwidth(bp.align(bp.Design(drv, kind=kind, power=200.0)))
        assert got["ripple"] < 3.0, (drv.name, kind, got)
        assert got["ripple"] <= start["ripple"], (drv.name, kind, got)
    aligned = bp.align(bp.Design(SUB, kind="horn", horn_length=0.0, horn_mouth=0.0,
                                power=200.0))
    got = bp.bandwidth(aligned)
    start = bp.bandwidth(bp.rules(bp.Design(SUB, kind="horn", horn_length=0.0,
                                            horn_mouth=0.0, power=200.0)))
    assert got["ripple"] < 3.0 and got["ripple"] < start["ripple"]
    assert aligned.horn_length > 0.0 and aligned.horn_mouth > aligned.af


def test_the_search_of_a_built_in_sub_is_flat_and_buildable():
    for name in BUILT_INS:
        for kind in ("4th", "6th"):
            d = bp.align(bp.Design(name, kind=kind, power=400.0))
            band = bp.bandwidth(d)
            lo, hi = bp.rear_bounds(sb.group(d.driver, d.count, d.wiring), d.count)
            assert lo <= d.vr <= hi, (name, kind, d.vr)
            assert band["ripple"] < 3.0, (name, kind, band)
            assert d.vf < d.vr, (name, kind, d.vf, d.vr)
            assert d.fb > 0.0 and d.af > 0.0 and math.isfinite(band["f3_hi"])


def test_the_search_only_moves_what_the_user_left_at_zero():
    full = bp.rules(bp.Design(SUB, kind="6th", power=200.0))
    same = bp.align(full)
    assert (same.vr, same.vf, same.fb, same.fr, same.af, same.ar) == \
        (full.vr, full.vf, full.fb, full.fr, full.af, full.ar)
    one = bp.align(bp.Design(SUB, kind="6th", vr=123.0, fb=55.0, power=200.0))
    assert one.vr == pytest.approx(123.0) and one.fb == pytest.approx(55.0)
    assert one.vf > 0.0 and one.fr > 0.0 and one.af > 0.0 and one.ar > 0.0
    assert 0.0 < one.fr < one.fb


def test_a_name_volura_does_not_know_falls_back_and_a_driver_it_does_not_have_is_refused():
    d = bp.Design(SUB, kind="bandpass", count=9, wiring="star", nf=0, nr=-2, vr=-5.0,
                  ql=0.2, power=-10.0)
    assert d.kind == "4th" and d.count == 4 and d.wiring == "parallel"
    assert d.nf == 1 and d.nr == 1 and d.vr == 0.0 and d.ql == 1.0
    assert d.power == 0.0 and d.power_used == pytest.approx(SUB.pe)
    assert bp.driver_of(SUB) is SUB
    assert bp.Design("18DS115").driver.name == "18DS115"
    with pytest.raises(ValueError) as exc:
        bp.Design("Nope 8")
    assert "Nope 8" in str(exc.value)


def test_a_design_carries_its_driver_and_every_field_to_a_copy():
    d = bp.Design(SUB, kind="6th", vr=30.0, horn_mouth=0.08, power=120.0)
    c = d.with_(vr=31.0, kind="horn")
    assert c is not d and c.driver is d.driver and d.vr == 30.0 and d.kind == "6th"
    assert c.vr == 31.0 and c.kind == "horn"
    assert (c.vf, c.fb, c.fr, c.af, c.ar, c.horn_mouth, c.power) == \
        (d.vf, d.fb, d.fr, d.af, d.ar, d.horn_mouth, d.power)
    assert c.power_used == pytest.approx(120.0)
