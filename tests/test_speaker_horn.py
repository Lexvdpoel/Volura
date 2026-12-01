"""A folded bass horn: the flare of its duct, the folds it is laid in and the boards around it.

``speaker_horn`` works a bass horn out of the Thiele-Small data of a driver, folds its duct
into a cabinet of boards and turns that into panels. As in ``test_speaker_box`` nothing here
trusts the module with its own arithmetic; four things are checked.

*The flare.* The three laws all run from the throat to the mouth over the same length and are
clamped outside it; the cutoff formula of Webster and Keele is the round trip of the length
the rules pick; the fold table is sampled into segments that together are the horn again; a
straight segment is the transmission line of a cylinder, a long exponential gives Webster's
own input impedance, a duct that loses nothing gives the room all it takes, and the closed end
of a tapped horn rings the quarter wave of its length.

*The room and the losses.* A piston of the Rayleigh integral in the limits the theory gives;
every boundary of the room six decibels; the resistance of the mouth twice as high against a
wall as on the floor, and the mouth the rules ask for a quarter as small in a corner, in a box
half as big that stops at the same note; a duct losing more the higher the note and the wider
its walls.

*The curves.* The model is linear in power and in the wiring; the low end of a front horn
stands by its own cutoff and the one of a tapped horn by its pipe resonance, and the corner is
sought from the passband downwards, so a notch in the middle of the band does not become the
corner of the box.

*The cabinet and the saw.* The folds alternate between the baffle and the back wall and end at
the baffle; nothing is quietly built shorter than it was designed; the air of the box is the
inside minus the boards, the closed-off room and the basket; every hole stays inside its
board, the drawing takes the holes along with their panel, the 3D model has them cut clean
through, and a horn that does not fit says how big the room should have been.

Run with:  python -m pytest tests/test_speaker_horn.py
"""
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import manifold3d as mf  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from volura import boxgen  # noqa: E402
from volura import speaker_box as sb  # noqa: E402
from volura import speaker_horn as sh  # noqa: E402
from volura.speaker_drivers import Driver  # noqa: E402
from volura.vector2d import default_layer_names, polygon_area  # noqa: E402

#: an 8" woofer with round numbers and no datasheet sensitivity, so the model may not complain
#: about one (see `test_a_sound_design_has_nothing_to_complain_about`)
DRV = Driver(name="Test 8", brand="Tested", size_inch=8.0, fs=45.0, qts=0.5, qes=0.6, qms=4.0,
             vas=12.0, sd=230.0, xmax=3.5, re=6.0, le=0.4, pe=200.0, spl=0.0, cutout=183.0,
             frame=195.0, depth=95.0, bolts=4, bolt_circle=176.0, bolt_d=5.0)

#: a 15" with a low resonance, a low Qts and a lot of air: the rear chamber its rules pick is
#: a real one, and with `fc` below its own resonance it is the case `VRC_MAX_VAS` is for
BIG = Driver(name="Test 15", brand="Tested", size_inch=15.0, fs=30.0, qts=0.25, qes=0.35,
             qms=8.75, vas=168.0, sd=700.0, xmax=7.0, re=6.0, le=0.6, pe=300.0, spl=0.0,
             cutout=380.0, frame=400.0, depth=200.0, bolts=8, bolt_circle=372.0, bolt_d=6.0)

#: the two kinds of horn, as the dialog of part 1 would hand them over
FRONT = sh.resolved(sh.clamp(sh.Design(DRV, horn="front", fc=40.0, size=40.0, power=200.0)))
TAPPED = sh.resolved(sh.clamp(sh.Design(DRV, horn="tapped", fc=40.0, size=40.0, power=200.0)))

CAB_F = sh.cabinet(FRONT)
CAB_T = sh.cabinet(TAPPED)
BUILT_F = sh.built_design(FRONT)
BUILT_T = sh.built_design(TAPPED)
BAND_F = sh.bandwidth(BUILT_F)
BAND_T = sh.bandwidth(BUILT_T)
ITEMS = sh.design_panels(TAPPED)
BOX = ((0.01, 0.25, 3000.0), (0.012, 0.09, 2400.0))     # throat, mouth and length of a horn
TBL = ((0.0, 0.012), (900.0, 0.012), (1000.0, 0.02), (2000.0, 0.09))


def law_fn(st, sm, length, flare, tau=sh.TAU):
    """the area law of a flare as the plain function `segments_of` wants."""
    return lambda u: sh.flare_area(u, st, sm, length, flare, tau)


def bbox(loop):
    q = np.asarray(loop, dtype=float)
    return (float(q[:, 0].min()), float(q[:, 1].min()),
            float(q[:, 0].max()), float(q[:, 1].max()))


def j1_integral(x: float, steps: int = 6000) -> float:
    """J1 of one number, of its own accord: Schläfli's integral, the trapezium rule over it."""
    t = np.linspace(0.0, math.pi, steps + 1)
    y = np.cos(x * np.sin(t) - t)
    return float((y[0] + y[-1] + 2.0 * y[1:-1].sum()) * (math.pi / steps) / (2.0 * math.pi))


# ------------------------------------------------------------------ the design

def test_a_name_volura_does_not_know_falls_back_to_the_default_of_that_choice():
    d = sh.Design(DRV, horn="hoorn", flare="magic", space="keuken", wiring="triode",
                  joints="dovetail")
    assert d.horn == "front" and d.flare == "exponential" and d.space == "half"
    assert d.wiring == "parallel" and d.joints == "butt"
    assert sh.kind_label("hoorn") == str(sh.HORN_LABELS["front"])
    assert sh.kind_label("tapped") == str(sh.HORN_LABELS["tapped"])


def test_a_number_that_is_no_number_is_refused():
    with pytest.raises(ValueError):
        sh.Design(DRV, fc="veertig")
    with pytest.raises(ValueError):
        sh._num("40,5", sh.tr("Low cutoff"))     # the fields hold numbers, not a locale
    assert sh._num("40", sh.tr("Low cutoff")) == 40.0
    assert sh._num(40.5, sh.tr("Low cutoff")) == 40.5


def test_the_settings_are_clamped_to_the_band_a_horn_is_built_in():
    d = sh.clamp(sh.Design(DRV, fc=5.0, size=5.0, compression=9.0, tau=3.0, tap=0.9,
                           turn_gap=5.0, mouth_edge=900.0, count=9, thickness=2.0))
    assert d.fc == sh.FC_MIN and d.size == sh.MOUTH_SIZE_MIN
    assert d.compression == sh.COMPRESSION_MAX and d.tau == sh.TAU_MAX
    assert d.tap == sh.TAP_MAX and d.turn_gap == sh.TURN_GAP_MIN
    assert d.mouth_edge == sh.MOUTH_EDGE_MAX and d.count == 4
    assert d.thickness == sb.THICKNESS_MIN
    back = sh.clamp(sh.Design(DRV, fc=500.0, size=400.0, compression=0.2, tau=-2.0,
                              tap=0.01, turn_gap=9000.0, mouth_edge=-40.0, thickness=200.0))
    assert back.fc == sh.FC_MAX and back.size == sh.MOUTH_SIZE_MAX
    assert back.compression == sh.COMPRESSION_MIN and back.tau == sh.TAU_MIN
    assert back.tap == sh.TAP_MIN and back.turn_gap == sh.TURN_GAP_MAX
    assert back.mouth_edge == sh.MOUTH_EDGE_MIN and back.thickness == sb.THICKNESS_MAX


def test_the_rules_fill_the_mouth_from_the_cutoff_and_the_room():
    # a design that is not resolved yet leaves the mouth to the rules, so here the room counts.
    # the walls are part of the mouth (`radiation_impedance` loads a mouth of S as a piston of
    # `load * S`), so the mouth that is matched at `fc` is the one on the floor divided by the
    # load: a horn in a corner needs a quarter of the mouth of one that stands on the floor
    base = math.pi * (sh.C_AIR / (2.0 * math.pi * sh.FC_DEFAULT)) ** 2
    for space in sh.SPACES:
        d = sh.rules(sh.Design(DRV, space=space, size=40.0))
        load = float(sh.SPACES[space]["load"])
        assert d["sm"] == pytest.approx(sh.MOUTH_IDEAL * 0.40 * base / load, rel=1e-9)
        assert d["mouth_ideal"] == pytest.approx(base / load, rel=1e-9)
    assert sh.rules(sh.Design(DRV, space="eighth"))["sm"] < \
        sh.rules(sh.Design(DRV, space="quarter"))["sm"] < \
        sh.rules(sh.Design(DRV, space="half"))["sm"]
    # that is the point of the room: what the radiation model sees is the same matched mouth in
    # every space, only spread over a different number of images
    seen = [float(sh.SPACES[sp]["load"]) * sh.rules(sh.Design(DRV, space=sp,
                                                              size=40.0))["sm"]
            for sp in ("half", "quarter", "eighth")]
    assert seen[1] == pytest.approx(seen[0], rel=1e-9)
    assert seen[2] == pytest.approx(seen[0], rel=1e-9)
    # the throat of a front horn is the cone divided by the compression
    d = sh.rules(sh.Design(DRV, horn="front", compression=2.5))
    assert d["st"] == pytest.approx(DRV.sd * 1e-4 / 2.5, rel=1e-9)
    assert d["fc"] == pytest.approx(sh.FC_DEFAULT) and d["air"] > 0.0


def test_the_rules_pick_the_length_that_puts_the_cutoff_on_fc():
    d = sh.rules(FRONT.with_(st=BOX[0][0], sm=BOX[0][1], length=0.0))
    assert sh.flare_cutoff(d["st"], d["sm"], d["length"]) == pytest.approx(40.0, rel=1e-6)
    assert d["f_pipe"] == pytest.approx(sh.C_AIR / (4.0 * d["length"] / 1000.0), rel=1e-9)
    # a tapped horn is a pipe: its length is the half wave of fc and its corner is that wave
    t = sh.rules(TAPPED.with_(length=0.0))
    assert t["length"] == pytest.approx(sh.C_AIR / (2.0 * 40.0) * 1000.0, rel=1e-9)
    assert t["f_pipe"] == pytest.approx(40.0, rel=1e-9)
    assert t["vrc"] == 0.0            # behind the cone of a tapped horn is the horn itself
    assert sh.rules(FRONT)["vrc"] >= sh.VRC_MIN


def test_the_rear_chamber_of_a_front_horn_stands_its_resonance_on_fc():
    # the air behind the cone is the second spring of a front loaded horn; the rules take the
    # chamber that stands the resonance of cone and chamber on fc, because a chamber that
    # leaves it higher is a droop in the low end of the horn
    for fc in (40.0, 63.0):
        d = sh.rules(sh.Design(BIG, horn="front", fc=fc, size=40.0))
        g = sb.group(BIG, 1, "parallel")
        assert d["vrc"] <= sh.VRC_MAX_VAS * g["vas"] * 1e3 + 1e-6
        assert g["fs"] * math.sqrt(1.0 + g["vas"] * 1e3 / d["vrc"]) == pytest.approx(fc,
                                                                                     rel=1e-6)
    # the resonance of the test driver stands above the fc it is asked for and no chamber of
    # boards pulls a cone below its own resonance: that one gets the largest one the rules dare
    d = sh.rules(FRONT.with_(vrc=0.0))
    g = sb.group(DRV, 1, "parallel")
    assert d["vrc"] == pytest.approx(sh.VRC_MAX_VAS * g["vas"] * 1e3, rel=1e-9)
    assert g["fs"] * math.sqrt(1.0 + g["vas"] * 1e3 / d["vrc"]) > DRV.fs
    assert sh.rules(FRONT.with_(vrc=33.0))["vrc"] == pytest.approx(33.0)


def test_the_rear_chamber_stays_between_a_litre_and_the_biggest_one_the_rules_dare():
    # the chamber of Keele divides by (fc / fs)^2 - 1: it goes off the scale as fc comes down
    # to fs and hands a small cone less than a litre behind it; neither is a chamber of boards
    g = sb.group(DRV, 1, "parallel")
    assert sh.rear_chamber(DRV, 2.0 * g["fs"]) == pytest.approx(g["vas"] * 1e3 / 3.0, rel=1e-9)
    assert sh.rear_chamber(DRV, DRV.fs) == pytest.approx(sh.VRC_MAX_VAS * g["vas"] * 1e3)
    assert sh.rear_chamber(DRV, 0.6 * DRV.fs) == sh.rear_chamber(DRV, DRV.fs)
    assert sh.rear_chamber(DRV, 1000.0) == pytest.approx(sh.VRC_MIN)
    # the pair has twice the air and wants twice the chamber; the corner of the aim is never
    # below the fc that was asked for, whatever the horn and the driver are
    assert sh.rear_chamber(DRV, 100.0, 2, "parallel") == pytest.approx(
        2.0 * sh.rear_chamber(DRV, 100.0), rel=1e-9)
    for d in (FRONT, TAPPED, sh.Design(DRV, horn="front", fc=120.0)):
        assert sh.fc_aim(d) >= d.fc


def test_the_rules_keep_the_mouth_bigger_than_the_throat():
    for st, sm in ((0.5, 0.001), (0.02, 0.02), (0.0, 0.0)):
        d = sh.rules(FRONT.with_(st=st, sm=sm))
        assert d["sm"] >= 1.2 * d["st"] - 1e-12


def test_a_length_that_no_room_holds_is_brought_back_to_the_land_of_the_living():
    assert sh.rules(FRONT.with_(length=90000.0))["length"] <= sh.LENGTH_MAX
    assert sh.rules(TAPPED.with_(length=1.0))["length"] >= sh.LENGTH_MIN


def test_a_fold_table_gives_the_sizes_of_the_horn():
    r = sh.rules(sh.Design(DRV, flare="manual", table=TBL))
    assert r["st"] == pytest.approx(TBL[0][1]) and r["sm"] == pytest.approx(TBL[-1][1])
    assert r["length"] == pytest.approx(TBL[-1][0])


def test_a_fold_table_of_one_area_only_makes_a_duct_when_its_length_is_given():
    straight = sh.resolved(sh.Design(DRV, flare="manual", table=((0.0, 0.02),),
                                     length=1200.0))
    assert straight.st == pytest.approx(0.02)
    assert straight.sm > straight.st and straight.length == pytest.approx(1200.0)
    # without a length there is nothing to build and the table cannot say where the mouth is
    with pytest.raises(ValueError):
        sh.resolved(sh.Design(DRV, flare="manual", table=((0.0, 0.012),)))


def test_the_subsonic_filter_is_only_needed_where_the_air_disappears():
    assert TAPPED.hipass_used == pytest.approx(sb.HIPASS_FACTOR * TAPPED.f_pipe)
    assert FRONT.hipass_used == 0.0            # a front horn keeps its chamber around the cone
    assert TAPPED.with_(filters=False).hipass_used == 0.0
    assert TAPPED.with_(hipass=25.0).hipass_used == 25.0
    assert TAPPED.lowpass_used > 0.0


# ---------------------------------------------------------------- the flare

def test_the_three_laws_run_from_the_throat_to_the_mouth():
    st, sm, length = BOX[0]
    for flare in ("exponential", "conical", "hyperbolic"):
        fn = law_fn(st, sm, length, flare)
        us = np.linspace(0.0, length, 25)
        got = [fn(u) for u in us]
        assert got[0] == pytest.approx(st) and got[-1] == pytest.approx(sm)
        assert all(b >= a - 1e-15 for a, b in zip(got, got[1:]))
        assert fn(-400.0) == pytest.approx(st)          # clamped at both ends
        assert fn(length + 400.0) == pytest.approx(sm)


def test_every_law_spreads_the_same_area_over_the_same_length():
    st, sm, length = BOX[0]
    g = math.sqrt(sm / st)
    mid = length / 2.0
    assert sh.flare_area(mid, st, sm, length, "exponential") == pytest.approx(
        math.sqrt(st * sm))
    assert sh.flare_area(mid, st, sm, length, "conical") == pytest.approx(
        st * (1.0 + g) ** 2 / 4.0)
    # tau = 0 is the tractrix, which keeps its area near the throat, and tau = 1 is the cone
    assert sh.flare_area(mid, st, sm, length, "hyperbolic", 0.0) == pytest.approx(
        st * (g + 1.0) / 2.0)
    assert sh.flare_area(mid, st, sm, length, "hyperbolic", 0.0) < sh.flare_area(
        mid, st, sm, length, "exponential")
    assert sh.flare_area(mid, st, sm, length, "hyperbolic", 1.0) == pytest.approx(
        sh.flare_area(mid, st, sm, length, "conical"))


def test_the_cutoff_formula_is_the_one_of_an_exponential_horn():
    st, sm, length = BOX[0]
    assert sh.flare_cutoff(st, sm, length) == pytest.approx(
        sh.C_AIR * math.log(sm / st) / (4.0 * math.pi * length / 1000.0))
    assert sh.flare_cutoff(sm, st, length) == 0.0       # a horn that narrows has no cutoff
    assert sh.flare_cutoff(st, sm, 2.0 * length) == pytest.approx(
        sh.flare_cutoff(st, sm, length) / 2.0)          # twice the horn, half the cutoff


def test_a_flare_is_cut_into_segments_that_together_are_the_horn_again():
    st, sm, length = BOX[0]
    for top in (60.0, 120.0, 300.0):
        segs = sh.segments_of(law_fn(st, sm, length, "exponential"), length, st, sm,
                              f_top=top)
        assert segs[0][0] == pytest.approx(st) and segs[-1][1] == pytest.approx(sm)
        assert sum(s[2] for s in segs) == pytest.approx(length, rel=1e-9)
        assert len(segs) >= sh.SEG_MIN
        assert len(segs) <= sh.SEG_MAX
    assert len(sh.segments_of(law_fn(st, sm, length, "exponential"), length, st, sm,
                             f_top=300.0)) > len(
        sh.segments_of(law_fn(st, sm, length, "exponential"), length, st, sm, f_top=60.0))
    assert len(sh.segments_of(law_fn(st, sm, length, "exponential"), length, st, sm,
                              count=40)) == 40
    assert sh.segments_of(law_fn(st, sm, length, "exponential"), 0.0, st, sm) == []


def test_the_fold_table_is_read_as_it_is_written():
    assert sh.table_area(TBL, -50.0) == pytest.approx(TBL[0][1])
    assert sh.table_area(TBL, 5e5) == pytest.approx(TBL[-1][1])
    assert sh.table_area(TBL, 950.0) == pytest.approx(0.012 + 0.5 * (0.02 - 0.012))
    for bad in ((), (((0.0, 0.01),),), (((0.0, 0.0), (900.0, 0.01)),),
               (((0.0, 0.01), (0.0, 0.02), (0.0, 0.03))), (("veertig", 0.01),)):
        with pytest.raises((TypeError, ValueError)):
            sh.segments_of_table(bad)
    with pytest.raises(ValueError):
        sh.table_area((), 5.0)
    # a position before the throat is no position at all and simply drops out
    assert sum(s[2] for s in sh.segments_of_table(((-40.0, 0.01), (0.0, 0.012),
                                                   (900.0, 0.02)))) == pytest.approx(900.0)


def test_the_table_of_the_folds_becomes_a_duct_of_the_same_length():
    for count in (0, 9):
        segs = sh.segments_of_table(TBL, count=count)
        assert sum(s[2] for s in segs) == pytest.approx(TBL[-1][0] - TBL[0][0], rel=1e-9)
        assert segs[0][0] == pytest.approx(TBL[0][1]) and segs[-1][1] == pytest.approx(
            TBL[-1][1])
        assert all(s[2] > 0.0 for s in segs)


def test_a_straight_piece_of_duct_is_the_transmission_line_of_a_cylinder():
    # the segment of the model is a cone; for S2 = S1 the docstring promises the line of a
    # cylinder, and that is the one case of which the answer is known in closed form
    s, ll = 0.02, 800.0
    k = 2.0 * math.pi * 100.0 / sh.C_AIR
    z0 = sh.RHO * sh.C_AIR / s
    m = sh.segment(s, s, ll, k)
    ang = k * ll / 1000.0
    assert m[..., 0, 0] == pytest.approx(complex(math.cos(ang), 0.0), abs=5e-12)
    assert m[..., 0, 1] == pytest.approx(1j * z0 * math.sin(ang), abs=5e-12 * z0)
    assert m[..., 1, 0] == pytest.approx(1j * math.sin(ang) / z0, abs=5e-12 / z0)
    assert m[..., 1, 1] == pytest.approx(complex(math.cos(ang), 0.0), abs=5e-12)
    det = m[..., 0, 0] * m[..., 1, 1] - m[..., 0, 1] * m[..., 1, 0]
    assert det == pytest.approx(1.0 + 0.0j, abs=1e-9)      # reciprocal, so nothing is lost


def test_the_input_of_a_long_exponential_is_webster_s_own_curve():
    # an exponential of slope m is the one flare whose input impedance Webster solved exactly;
    # a horn of ten times its cutoff length is that horn, so the chain has to give the same
    st, slope, ll = 0.03, 3.0, 2000.0
    sm = st * math.exp(slope * ll / 1000.0)
    f_cut = sh.C_AIR * slope / (4.0 * math.pi)
    f = np.geomspace(1.2 * f_cut, 8.0 * f_cut, 9)
    segs = sh.segments_of(lambda u: st * np.exp(slope * u / 1000.0), ll, st, sm, count=400)
    assert segs[0][0] == pytest.approx(st, rel=1e-9) and segs[-1][1] == pytest.approx(sm,
                                                                                       rel=1e-6)
    mat = sh.chain(segs, sh.wave_number(f))

    def z_inf(s):                               # the infinite exponential of throat area s
        return sh.RHO * sh.C_AIR / s * (np.sqrt(np.maximum(0.0, 1.0 - (f_cut / f) ** 2))
                                       + 1j * f_cut / f)

    zl = z_inf(sm)
    zin = (mat[..., 0, 0] * zl + mat[..., 0, 1]) / (mat[..., 1, 0] * zl + mat[..., 1, 1])
    assert zin == pytest.approx(z_inf(st), rel=5e-5)


def test_a_duct_that_loses_nothing_gives_the_room_all_it_takes():
    # the matrices of the segments are lossless by themselves, so what enters a horn whose
    # walls do not breathe must come out of its mouth again, to the last digit
    st, sm, ll = 0.02, 0.5, 1200.0
    law = lambda u: sh.flare_area(u, st, sm, ll, "exponential")
    segs = sh.segments_of(law, ll, st, sm, count=60)
    f = np.geomspace(60.0, 500.0, 7)
    mat = sh.chain(segs, sh.wave_number(f))
    u2 = np.ones(f.shape, dtype=complex)
    p2 = sh.radiation_impedance(sm, f) * u2         # the mouth on the floor, losing nothing
    p1 = mat[..., 0, 0] * p2 + mat[..., 0, 1] * u2
    u1 = mat[..., 1, 0] * p2 + mat[..., 1, 1] * u2
    assert np.real(p1 * np.conj(u1)) == pytest.approx(np.real(p2 * np.conj(u2)), rel=2e-12)
    assert np.all(sh.radiation_impedance(sm, f).real > 0.0)     # ... and it gives nothing back


def test_the_closed_end_of_a_tapped_horn_rings_a_quarter_wave_lower():
    # the stub behind the cone of a tapped horn is closed and open at the mouth, so it rings
    # a quarter wave; a cone at the closed end is a source of flow, and that is what is looked
    # at here. The mouth has an end correction of its own (Rayleigh's 0.61 a for an unflanged
    # one), which is why the wave is computed over the length plus that stub of air
    s, ll = 0.01, 2000.0
    a = math.sqrt(s / math.pi)
    pipe = [(s, s, ll / 20.0)] * 20
    f = np.geomspace(20.0, 90.0, 4000)
    mat = sh.chain(pipe, sh.wave_number(f))
    zl = sh.radiation_impedance(s, f)
    u = zl / (mat[..., 1, 0] * zl + mat[..., 1, 1])
    got = float(f[int(np.argmax(np.abs(u)))])
    want = sh.C_AIR / (4.0 * (ll / 1000.0 + 0.61 * a))
    assert got == pytest.approx(want, rel=0.02)


# ------------------------------------------------------- the mouth and the room

def test_a_piston_in_an_infinite_baffle_is_the_Rayleigh_integral():
    s = 0.25
    a = math.sqrt(s / math.pi)
    f = np.array([5.0, 10.0])
    ka = 2.0 * np.pi * f * a / sh.C_AIR
    z = sh.piston_impedance(s, f)
    assert z.real == pytest.approx(sh.RHO * sh.C_AIR * ka ** 2 / (2.0 * s), rel=0.02)
    assert z.imag == pytest.approx(2.0 * np.pi * f * sh.RHO * 8.0 * a / (3.0 * np.pi * s),
                                   rel=0.02)
    hi = sh.piston_impedance(s, np.array([2000.0]))[0]
    assert hi.real == pytest.approx(sh.RHO * sh.C_AIR / s, rel=0.03)
    ff = np.logspace(0.3, 2.5, 200)
    im = sh.piston_impedance(s, ff).imag
    assert 0.4 < im.max() / (sh.RHO * sh.C_AIR / s) < 0.9      # half rho c / S near ka = 1
    assert 0.5 < 2.0 * np.pi * ff[int(np.argmax(im))] * a / sh.C_AIR < 3.0


def test_j1_of_the_mouth_is_stopped_at_its_own_smallest_term():
    # the asymptotic series of J1 is summed over a whole frequency grid at once, and every
    # element of that grid has its own smallest term: one that keeps adding terms after it
    # ends up with a hundred thousand instead of a quarter
    x = np.geomspace(0.5, 400.0, 60)
    j1 = np.atleast_1d(sh.bessel_j1(x))
    assert j1 == pytest.approx(np.array([j1_integral(v) for v in x]), abs=2e-3)
    assert np.max(np.abs(j1)) < 0.6
    assert float(sh.bessel_j1(12.0)) == pytest.approx(-0.223447, abs=2e-3)


def test_the_mouth_of_a_horn_never_gives_energy_back_into_the_duct():
    # the resistance of a piston lies between nothing and a little over rho c / S, however big
    # ka gets: 1 - 2 J1(z) / z is at most 1.13, where J1 dips to -0.34 near z = 5, so the top
    # of the bound is that swing and not rho c / S itself; the runaway of J1 in the middle of
    # a grid made the resistance negative for the samples around it
    for s in (0.02, 0.25, 12.0):
        f = np.geomspace(20.0, 2000.0, 120)
        for space in sh.SPACES:
            z = sh.radiation_impedance(s, f, space)
            assert np.all(z.real > 0.0)
            assert np.all(z.real <= 1.15 * sh.RHO * sh.C_AIR * sh.SPACES[space]["load"] / s)


def test_every_boundary_of_the_room_is_six_decibels():
    f = np.array([25.0, 40.0, 80.0])
    u0 = 0.01 + 0.001j
    half = sh.pressure_at("half", np.full(f.shape, u0), f)
    quarter = sh.pressure_at("quarter", np.full(f.shape, u0), f)
    eighth = sh.pressure_at("eighth", np.full(f.shape, u0), f)
    assert quarter - half == pytest.approx(20.0 * math.log10(2.0), abs=1e-6)
    assert eighth - quarter == pytest.approx(20.0 * math.log10(2.0), abs=1e-6)
    far = sh.pressure_at("half", np.full(f.shape, u0), f, distance=2.0)
    assert half - far == pytest.approx(20.0 * math.log10(2.0), abs=1e-6)


def test_a_wall_makes_the_air_in_front_of_the_mouth_heavier_and_stiffer():
    s, f = 0.25, np.array([20.0])
    z = {sp: sh.radiation_impedance(s, f, sp)[0] for sp in sh.SPACES}
    assert z["quarter"].real == pytest.approx(2.0 * z["half"].real, rel=0.01)
    assert z["eighth"].real == pytest.approx(2.0 * z["quarter"].real, rel=0.01)
    assert z["quarter"] == pytest.approx(2.0 * sh.piston_impedance(2.0 * s, f)[0], rel=1e-9)
    assert sh.mouth_load(s, f, matched=True)[0] == pytest.approx(sh.RHO * sh.C_AIR / s)
    assert all(z[sp].real > 0.0 for sp in sh.SPACES)


def test_a_horn_in_a_corner_wants_a_smaller_mouth_and_a_smaller_box():
    """The walls are an extension of the mouth, not a neighbour: `radiation_impedance` loads a
    mouth of `S` in a corner as a piston of `4 S`, so the mouth that is matched at `fc` is the
    one of the floor divided by the load. A big sub tapped for 40 Hz then fits in a corner at
    all - the mouth of the old rule wants a cabinet of several metres - and what it needs there
    is less than two thirds of the box of the same horn on the floor, at the same low end."""
    from volura.speaker_drivers import KNOWN

    for name, horn, fc in (("15TBX100", "tapped", 40.0), ("15TBX100", "front", 45.0),
                           ("18FH500", "tapped", 40.0)):
        drv = next(d for d in KNOWN if d.name == name)
        got = {}
        for space in sh.SPACES:
            d = sh.align(sh.clamp(sh.Design(drv, horn=horn, fc=fc, space=space)))
            cab = sh.cabinet(d)                       # it fits; nothing is built too short
            w, dp, h = cab["outer"]
            got[space] = (d.sm, w * dp * h / 1e6, sh.bandwidth(sh.built_design(d))["f3"])
        # what the radiation model sees is one and the same matched mouth in every room
        for space in sh.SPACES:
            assert (float(sh.SPACES[space]["load"]) * got[space][0]
                    == pytest.approx(got["half"][0], rel=1e-9))
        assert got["eighth"][0] < got["quarter"][0] < got["half"][0]
        # the corner pays for the walls with boards, not with a corner it never reaches
        assert got["eighth"][1] < 0.6 * got["half"][1]
        assert got["half"][1] > got["quarter"][1] > got["eighth"][1]
        assert got["eighth"][2] == pytest.approx(got["half"][2], rel=0.2)
        assert got["eighth"][2] < sh.PLATEAU_LO * fc


def test_a_mouth_that_is_too_small_is_quoted_against_the_matched_mouth_of_its_room():
    # when neither the chamber behind the cone nor the cutoff of the flare explains where the
    # curve stops, `low_end_by` blames the mouth and says how big it is of the matched one; the
    # matched mouth of a corner is a quarter of the one on the floor, so the same boards are
    # four times as near the match there as they are in the middle of the room
    base = math.pi * (sh.C_AIR / (2.0 * math.pi * 40.0)) ** 2
    part = {}
    for space in sh.SPACES:
        d = sh.resolved(sh.clamp(sh.Design(DRV, horn="front", fc=40.0, sm=0.015,
                                           length=3000.0, vrc=48.0, space=space)))
        band = sh.bandwidth(d)
        assert band["f3"] > sh.FC_TOL * sh.rear_resonance(DRV, d.vrc)
        load = float(sh.SPACES[space]["load"])
        part[space] = 100.0 * d.sm * load / base
        assert sh.low_end_by(d, band)[1] == sh.tr(
            "the mouth of {a} cm2, {p} % of the matched one").format(
                a=round(d.sm * 1e4, 1), p=round(part[space]))
    assert part["quarter"] == pytest.approx(2.0 * part["half"], rel=0.02)
    assert part["eighth"] == pytest.approx(4.0 * part["half"], rel=0.02)


def test_the_matched_mouth_of_a_room_shrinks_with_every_wall_and_never_divides_by_nothing():
    base = math.pi * (sh.C_AIR / (2.0 * math.pi * 40.0)) ** 2
    assert sh._mouth_ideal(40.0, 1.0) == pytest.approx(base, rel=1e-12)
    assert sh._mouth_ideal(40.0, 2.0) == pytest.approx(base / 2.0, rel=1e-12)
    assert sh._mouth_ideal(40.0, 4.0) == pytest.approx(base / 4.0, rel=1e-12)
    # the match is the half wave of the cutoff: a doubling of fc needs a quarter of the mouth
    assert sh._mouth_ideal(80.0, 1.0) == pytest.approx(base / 4.0, rel=1e-12)
    # and neither a room without walls nor a cutoff of nothing is a crash or a negative area
    assert sh._mouth_ideal(40.0, 0.0) > 0.0 and math.isfinite(sh._mouth_ideal(40.0, 0.0))
    assert sh._mouth_ideal(40.0, -2.0) > 0.0
    assert sh._mouth_ideal(0.0, 1.0) > sh._mouth_ideal(40.0, 1.0)


def test_a_mouth_too_small_for_its_cone_is_still_a_horn_and_not_a_flat_pipe():
    # a 15 inch cone wants a throat of a few hundred cm2, while the matched mouth of a corner
    # at the top of the range is a fifth of that: no throat reaches the compression there. The
    # rules then stop the throat a fifth below the mouth instead of letting the two become
    # equal, because `resolved` asks a bigger mouth than throat of every design it builds.
    from volura.speaker_drivers import KNOWN

    for name in ("15TBX100", "18FH500"):
        drv = next(d for d in KNOWN if d.name == name)
        for space in sh.SPACES:
            for size in (sh.MOUTH_SIZE_MIN, sh.MOUTH_SIZE_MAX):
                for horn in sh.HORNS:
                    d = sh.resolved(sh.clamp(sh.Design(drv, horn=horn, fc=sh.FC_MAX,
                                                       size=size, space=space)))
                    assert d.st > 0.0 and d.sm > d.st and d.length > 0.0
                    band = sh.bandwidth(d)
                    assert band["f3"] > 0.0 and math.isfinite(band["f3"])
    degenerate = sh.clamp(sh.Design(next(d for d in KNOWN if d.name == "15TBX100"),
                                    horn="tapped", fc=sh.FC_MAX, size=sh.MOUTH_SIZE_MIN,
                                    space="eighth"))
    r = sh.rules(degenerate)
    want = sb.group(degenerate.driver, degenerate.count, degenerate.wiring)["sd"]
    assert r["sm"] < want / degenerate.compression   # no throat reaches what the cone wants
    assert r["sm"] / r["st"] == pytest.approx(1.2, rel=1e-9)
    built = sh.resolved(degenerate)
    assert built.sm / built.st == pytest.approx(1.2, rel=1e-6)


def test_a_long_duct_of_wide_walls_loses_more_of_the_note():
    f = np.array([20.0, 40.0, 80.0, 160.0])
    att = sh.attenuation(0.05, 1.2, f)
    assert np.all(np.diff(att) > 0.0)                  # the losses grow with the note
    assert np.all(att > 0.0)
    wide = sh.attenuation(0.05, 4.8, f)
    assert wide == pytest.approx(4.0 * att, rel=1e-9)  # the boundary layer works on the wall


# ------------------------------------------------------------------ the curves

def test_the_curves_are_linear_in_power():
    f = np.array([30.0, 40.0, 60.0, 120.0])
    one = sh.response(DRV, BUILT_T, freqs=f, power=1.0)["spl"]
    two = sh.response(DRV, BUILT_T, freqs=f, power=2.0)["spl"]
    # twice the power is twice the acoustic power, so the pressure grows by sqrt(2)
    assert two - one == pytest.approx(10.0 * math.log10(2.0), abs=1e-3)


def test_series_is_four_times_the_impedance_of_parallel():
    f = np.array([40.0, 80.0, 200.0, 800.0])
    par = np.abs(sh.response(DRV, BUILT_T.with_(count=2, wiring="parallel"), freqs=f,
                             power=1.0)["impedance"])
    ser = np.abs(sh.response(DRV, BUILT_T.with_(count=2, wiring="series"), freqs=f,
                             power=1.0)["impedance"])
    assert ser / par == pytest.approx(4.0, rel=0.01)


def test_the_response_has_the_curves_of_a_cabinet_and_two_of_its_own():
    r = sh.response(DRV, BUILT_T)
    for key in ("freqs", "spl", "excursion_mm", "impedance", "filter_db", "cone",
                "mouth_ms", "throat_ms", "port_ms", "load"):
        assert key in r
        assert len(np.atleast_1d(r[key])) == len(r["freqs"])
    assert np.all(r["excursion_mm"] > 0.0) and np.all(np.abs(r["impedance"]) > 0.0)
    # a horn has no port, so the mouth takes the place of it in the curves of part 1
    assert r["port_ms"] == pytest.approx(r["mouth_ms"], rel=1e-12)
    assert np.nanmax(r["mouth_ms"]) < np.nanmax(r["throat_ms"])


def test_the_response_carries_the_maximum_and_the_timing_of_a_cabinet_too():
    r = sh.response(DRV, BUILT_T)
    for key in ("max_spl", "max_spl_w", "max_spl_limit", "phase_deg", "delay_ms"):
        assert key in r
        assert len(np.atleast_1d(r[key])) == len(r["freqs"])
    assert np.all(np.isfinite(r["max_spl"])) and np.all(np.isfinite(r["delay_ms"]))
    assert sh.max_spl(BUILT_T)["text"] == r["max_spl_text"]
    # one frequency alone still says something about the level, but nothing about the delay
    one = sh.response(DRV, BUILT_T, freqs=np.array([80.0]))
    assert np.all(np.isfinite(one["phase_deg"]))
    assert one["delay_ms"] == pytest.approx(0.0, abs=1e-12)


def test_the_maximum_of_a_horn_stands_where_the_limit_that_rules_is_reached():
    r = sh.response(DRV, BUILT_F)
    lim = np.asarray(r["max_spl_limit"], dtype=str)
    drive = 10.0 ** ((r["max_spl"] - r["spl"]) / 20.0)        # how much stronger the drive is
    for key, curve, cap in (("excursion", r["excursion_mm"], DRV.xmax),
                            ("throat", r["throat_ms"], sh.THROAT_VMAX),
                            ("mouth", r["mouth_ms"], sh.MOUTH_VMAX)):
        where = lim == key
        if int(np.count_nonzero(where)):
            assert curve[where] * drive[where] == pytest.approx(cap, rel=1e-6)
    # the cone of an 8" on a horn gives out long before its air does
    assert int(np.count_nonzero(lim == "excursion")) > 0
    where = lim == "power"
    assert int(np.count_nonzero(where)) > 0
    assert r["max_spl_w"][where] == pytest.approx(sb.power_ceiling(BUILT_F), rel=1e-6)


def test_a_horn_delays_a_transient_in_the_band_it_plays():
    d = BUILT_F
    r = sh.response(DRV, d)
    band = (r["freqs"] >= sh.bandwidth(d)["f3"]) & (r["freqs"] <= 4.0 * d.fc)
    assert int(np.count_nonzero(band)) > 10
    assert np.all(r["delay_ms"][band] > 0.0)
    # the delay is the slope of the very phase that comes with it, in ms per rad/s
    want = -np.gradient(np.unwrap(np.radians(r["phase_deg"])), 2.0 * np.pi * r["freqs"])
    assert r["delay_ms"] == pytest.approx(want * 1000.0, rel=1e-9, abs=1e-9)


def test_a_horn_whose_driver_keeps_silent_is_still_held_by_its_air():
    bare = Driver(name="Bare", brand="Tested", size_inch=12.0, fs=30.0, qts=0.4, qes=0.5,
                  qms=6.0, vas=90.0, sd=500.0, xmax=0.0, re=6.0, le=0.5, pe=0.0, spl=0.0,
                  cutout=300.0, frame=315.0, depth=140.0, bolts=8, bolt_circle=288.0,
                  bolt_d=6.0)
    m = sh.max_spl(sh.resolved(sh.clamp(sh.Design(bare, horn="front", fc=40.0, size=40.0))))
    assert set(str(k) for k in m["limit"]) <= {"throat", "mouth"}
    assert sb.SPL_LIMITS["throat"] in m["text"]
    assert np.all(np.isfinite(np.asarray(m["spl"], dtype=float)))
    assert np.all(np.asarray(m["w"], dtype=float) > 0.0)


def test_the_filters_protect_the_cone_below_and_beaming_above_the_band():
    f = np.array([20.0, 300.0, 600.0])
    bare = sh.response(DRV, BUILT_T.with_(filters=False), freqs=f, power=1.0)["spl"]
    with_f = sh.response(DRV, BUILT_T, freqs=f, power=1.0)["spl"]
    assert with_f[0] < bare[0] - 6.0                   # the subsonic filter stops the cone
    assert with_f[-1] < bare[-1] - 6.0                 # and the low-pass keeps it out of the beam
    assert sh.response(DRV, BUILT_T, freqs=f)["filter_db"][0] < -6.0


def test_the_low_end_of_a_front_horn_stands_by_its_own_cutoff():
    assert BAND_F["f10"] < BAND_F["f3"]
    assert 0.8 * FRONT.fc < BAND_F["f3"] < 1.7 * FRONT.fc
    assert BAND_F["plateau"] <= BAND_F["level"] + 1e-9
    assert BAND_F["ripple"] >= 0.0
    assert BAND_F["plateau"] == pytest.approx(sh.model_sensitivity(FRONT), rel=1e-9)


def test_the_corner_of_a_tapped_horn_is_a_corner_and_not_a_notch():
    # the closed stub of a tapped horn makes sharp notches in the middle of its band; the
    # corner is sought from the left edge of the band down, so none of them may become it
    assert BAND_T["f3"] < sh.PLATEAU_LO * TAPPED.fc
    assert BAND_T["f10"] < BAND_T["f3"]
    assert BAND_T["f3"] <= 1.15 * TAPPED.f_pipe        # it is tuned on the pipe resonance
    assert BAND_T["ripple"] > BAND_F["ripple"]         # a small mouth pays with a wavy band


def test_the_horn_as_it_is_built_still_makes_a_sensible_sound():
    for cab in (CAB_F, CAB_T):
        assert 85.0 < sh.model_sensitivity(cab["design"]) < 112.0
        assert 2.0 < sh.min_impedance(cab["design"]) <= DRV.re + 0.5


def test_a_horn_that_is_only_a_chamber_is_the_sealed_box_of_part_one():
    # the same cone on the same air behind it, with a duct a millimetre long and a mouth
    # barely bigger than the cone: then the two programs of the same box may not disagree by
    # half a decibel over the band the sealed box works in
    sd = sb.group(DRV, 1, "series")["sd"]
    f = np.array([15.0, 25.0, 40.0, 63.0, 100.0, 150.0])
    for vrc in (20.0, 60.0):
        horn = sh.Design(DRV, horn="front", fc=40.0, filters=False, st=sd, sm=1.2 * sd,
                         length=1.0, vtc=0.0, vrc=vrc, space="half")
        got = np.asarray(sh.response(DRV, horn, freqs=f, power=1.0)["spl"], dtype=float)
        sealed = sb.Design(DRV, box="sealed", alignment="manual", vb=vrc, filters=False)
        want = np.asarray(sb.response(DRV, sealed, f, power=1.0)["spl"], dtype=float)
        assert got == pytest.approx(want, abs=0.5)


# ---------------------------------------------------------------- the cabinet

def test_the_folds_alternate_between_the_baffle_and_the_back_wall():
    for cab in (CAB_F, CAB_T):
        bands = cab["plan"]["bands"]
        assert len(bands) == cab["folds"] >= 2
        assert [b["front"] for b in bands] == [b["i"] % 2 == 0 for b in bands]
        assert bands[0]["x0"] == pytest.approx(0.0)
        assert bands[-1]["x1"] == pytest.approx(cab["path"], rel=1e-9)
        for a, b in zip(bands, bands[1:]):
            assert b["x0"] == pytest.approx(a["x1"], rel=1e-9)
        assert bands[-1]["gap"] == 0.0                 # the mouth is against the baffle
        assert all(b["height"] >= sh.LEG_MIN - 1e-9 for b in bands)
        assert all(b["height"] > 0.0 and b["area"] > 0.0 for b in bands)
        assert sum(1 for b in bands if b["chamber"]) == 1


def test_the_horn_is_never_quietly_built_shorter_than_it_was_designed():
    assert CAB_F["path"] == pytest.approx(FRONT.length, rel=1e-9)
    assert CAB_T["path"] == pytest.approx(TAPPED.length, rel=1e-9)
    assert sh.cabinet(TAPPED.with_(length=2500.0))["path"] == pytest.approx(2500.0,
                                                                            rel=1e-9)


def test_the_walls_of_the_cabinet_are_the_boards_of_the_plan():
    for cab in (CAB_F, CAB_T):
        w, d, h = cab["inner"]
        ow, od, oh = cab["outer"]
        t = cab["thickness"]
        assert (ow, od, oh) == pytest.approx((w + 2 * t, d + 2 * t, h + 2 * t), abs=1e-6)
        assert d >= sh.DEPTH_MIN and w > 0.0 and h > 0.0
        assert ow <= sh.WIDTH_MAX + 1e-6 and od <= sh.DEPTH_MAX + 1e-6
        assert oh <= sh.HEIGHT_MAX + 1e-6


def test_a_size_the_user_filled_in_is_a_limit_the_cabinet_respects():
    cab = sh.cabinet(TAPPED.with_(depth=500.0, height=1600.0))
    assert cab["outer"][1] <= 500.0 + 1e-6
    assert cab["outer"][2] <= 1600.0 + 1e-6
    assert sh.layout(TAPPED, width=700.0)["width"] == pytest.approx(700.0)


def test_the_layout_takes_the_number_of_folds_it_is_asked_for():
    for asked in (4, 5, 6, 8):
        got = len(sh.layout(TAPPED, folds=asked)["bands"])
        assert got >= asked                      # the fold the driver stands in can ask for one
        assert got % 2 == 0 and got <= sh.FOLDS_MAX      # an odd one ends away from the mouth
    assert len(sh.layout(TAPPED)["bands"]) % 2 == 0
    with pytest.raises(sh.CannotFit):
        sh.layout(TAPPED, width=250.0, folds=24)


def test_the_cabinet_of_a_design_is_only_worked_out_once():
    assert sh.cabinet(TAPPED) is CAB_T
    assert sh.cabinet(TAPPED.with_(width=700.0)) is not CAB_T


def test_the_air_of_the_box_is_the_inside_minus_the_boards_and_the_basket():
    for cab in (CAB_F, CAB_T):
        air, p = cab["air"], cab["plan"]
        assert air["net"] == pytest.approx(air["gross"] - air["wood"] - air["dead"]
                                           - air["driver"], abs=1e-6)
        assert 0.0 < air["net"] < air["gross"]
        assert 0.0 < air["wood"] and 0.0 <= air["dead"] < 0.2 * air["gross"]
        assert air["driver"] == pytest.approx(sb.driver_displacement(DRV), rel=1e-9)
        assert air["target"] > 0.0
        assert air["gross"] == pytest.approx(p["gross"])
        assert air["net"] == pytest.approx(air["gross"] - air["wood"] - air["dead"]
                                           - sb.driver_displacement(DRV), abs=1e-6)


def test_the_built_design_is_the_staircase_of_boards_the_curves_are_plotted_on():
    for cab, built in ((CAB_F, BUILT_F), (CAB_T, BUILT_T)):
        p = cab["plan"]
        assert built.flare == "manual" and len(built.table) <= len(p["table"])
        assert built.length == pytest.approx(cab["path"], rel=1e-9)
        assert all(built.table[i][1] <= built.table[i + 1][1] + 1e-12
                   for i in range(len(built.table) - 1))
        assert built.table[0][0] == pytest.approx(0.0)
        assert built.table[-1][0] == pytest.approx(cab["path"], rel=1e-6)
        assert built.table[-1][1] == pytest.approx(p["table"][-1][1], rel=1e-9)
        assert built.st == pytest.approx(built.table[0][1], rel=1e-9)
        assert built.sm >= 1.2 * built.st - 1e-12
        assert built.vtc > 0.0
    assert BUILT_T.horn == "tapped"
    assert 0.0 < BUILT_T.tap <= sh.TAP_MAX
    assert BUILT_T.vrc == 0.0
    assert BUILT_F.vrc >= 0.0
    assert BUILT_F.st < BUILT_T.st or BUILT_F.horn == "front"


def test_a_tapped_horn_lines_the_first_third_of_its_path_and_a_front_horn_its_chamber():
    got = sh.damping(TAPPED, CAB_T)
    W = CAB_T["inner"][0] / 1000.0
    assert got["kind"] == "line"
    assert got["area"] == pytest.approx(2.0 * W * CAB_T["plan"]["path"] / 3000.0)
    front = sh.damping(FRONT, CAB_F)
    assert front["kind"] == "fill"
    assert front["litres"] == pytest.approx(0.5 * CAB_F["plan"]["v_back"])
    assert dict(sh.summary(TAPPED))[sh.tr("Damping")] == got["text"]


# ------------------------------------------------- the reflectors in the corners of the turns

@pytest.mark.parametrize("gap,h", ((150.0, 40.0), (150.0, 150.0), (626.0, 860.0), (60.0, 300.0),
                                   (20.0, 20.0), (300.0, 0.0)))
def test_a_reflector_never_narrows_the_turn_it_stands_in(gap, h):
    """The face of a board with legs `a` lies at (gap + h - a) / sqrt 2 from the end of the shelf;
    that may never be less than the narrower of the fold and the passage round the shelf."""
    a = sh.reflector_leg(gap, h)
    narrow = min(gap, h)
    assert 0.0 <= a <= sh.REFLECTOR_PART * narrow + 1e-9
    assert (gap + h - a) / math.sqrt(2.0) >= narrow - 1e-9


def _passage(cab, r):
    """mm, from the end of the shelf to the face of reflector `r`, in the section."""
    p, t = cab["plan"], cab["thickness"]
    b = p["bands"][r["band"]]
    h = (b["h"] if b["chamber"] else b["height"]) if r["up"] else \
        p["bands"][r["band"] + 1]["height"]
    s = -1.0 if r["y"] > 0.0 else 1.0
    tip = np.array([r["y"] + s * b["gap"], r["z"] + (h if r["up"] else -h)])
    (f0, f1), _rear = sh.reflector_faces(r, t)
    f0, f1 = np.asarray(f0, dtype=float), np.asarray(f1, dtype=float)
    n = np.array([-(f1 - f0)[1], (f1 - f0)[0]]) / np.linalg.norm(f1 - f0)
    return abs(float(np.dot(tip - f0, n))), min(b["gap"], h)


def test_every_turn_of_a_folded_horn_gets_its_reflectors_and_keeps_its_passage():
    for cab in (CAB_F, CAB_T):
        p, t = cab["plan"], cab["thickness"]
        refl = p["reflectors"]
        assert refl, "a folded horn has corners to fill"
        for r in refl:
            got, want = _passage(cab, r)
            assert got >= want - 1e-6, r
            assert r["leg"] / math.sqrt(2.0) >= t + sh.REFLECTOR_SPARE   # the board fits
            assert r["y"] in (0.0, cab["inner"][1])                       # against a wall
            assert not p["bands"][r["band"] + 1]["chamber"]              # not at the driver
        # what they close off is air no more: the board is wood, the triangle behind it dead
        W = cab["inner"][0]
        closed = sum(W * 0.5 * r["leg"] ** 2 for r in refl) * 1e-6
        off = sh.cabinet(cab["design"].with_(reflectors=False))
        assert off["plan"]["reflectors"] == []
        assert off["air"]["gross"] == pytest.approx(cab["air"]["gross"])
        assert (cab["air"]["wood"] + cab["air"]["dead"]) - (off["air"]["wood"] + off["air"]["dead"]) \
            == pytest.approx(closed, rel=1e-6)
        assert cab["air"]["reflectors"] == pytest.approx(closed - (cab["air"]["wood"]
                                                                   - off["air"]["wood"]), rel=1e-6)


def test_the_reflectors_are_bevelled_boards_in_the_section_the_cut_list_and_the_model():
    cab = CAB_T
    t = cab["thickness"]
    refl = cab["plan"]["reflectors"]
    sec = sh.horn_section(TAPPED)
    off = sh.horn_section(TAPPED.with_(reflectors=False))
    assert len(sec["wood"]) == len(off["wood"]) + len(refl)
    for r in refl:                         # the section shows the board end on: a trapezoid
        (f0, f1), (b0, b1) = sh.reflector_faces(r, t)
        face = math.dist(f0, f1)
        back = math.dist(b0, b1)
        assert face == pytest.approx(r["leg"] * math.sqrt(2.0))
        assert back == pytest.approx(face - 2.0 * t)
    names = [sh.reflector_name(k) for k in range(len(refl))]
    rows = {row["name"]: row for row in sh.cut_list(TAPPED)}
    for k, name in enumerate(names):
        assert name in rows
        assert str(round(refl[k]["leg"] * math.sqrt(2.0))) in rows[name]["note"]
    items = {it["name"]: it for it in ITEMS}
    for k, name in enumerate(names):
        lo = np.asarray(items[name]["panel"].points, dtype=float)
        assert lo[:, 1].max() - lo[:, 1].min() == pytest.approx(
            refl[k]["leg"] * math.sqrt(2.0) - 2.0 * t)          # the narrow back in 3D
    assert len(sh.cabinet_manifolds(TAPPED)) == len(ITEMS)


def test_the_section_of_the_cabinet_is_a_cut_through_the_middle():
    for cab in (CAB_F, CAB_T):
        sec = sh.horn_section(cab["design"])
        assert sec["width"] == pytest.approx(cab["inner"][0])
        assert sec["depth"] == pytest.approx(cab["inner"][1])
        assert sec["height"] == pytest.approx(cab["inner"][2])
        assert len(sec["air"]) >= cab["folds"] and len(sec["wood"]) >= cab["folds"]
        for loop in sec["air"] + sec["wood"]:
            assert abs(polygon_area(np.asarray(loop, dtype=float))) > 1.0
            lo0, lo1, hi0, hi1 = bbox(loop)
            assert -1e-6 <= lo0 and hi0 <= sec["depth"] + 1e-6
            assert -1e-6 <= lo1 and hi1 <= sec["height"] + 1e-6
        # the mouth is as wide as the cabinet, so in the section it is a segment on the baffle
        assert set(sec["mouth"]) == {"u", "v0", "v1", "h"}
        assert sec["mouth"]["u"] == 0.0
        assert 0.0 <= sec["mouth"]["v0"] < sec["mouth"]["v1"] <= sec["height"] + 1e-6
        assert sec["mouth"]["h"] == pytest.approx(cab["plan"]["mouth_h"], rel=1e-9)
        assert 0.0 <= sec["driver"]["u"] <= sec["depth"]
        assert sec["driver"]["dia"] == pytest.approx(DRV.cutout)


def test_a_horn_that_does_not_fit_says_how_big_the_room_should_have_been():
    with pytest.raises(sh.CannotFit) as exc:
        sh.layout(TAPPED, width=250.0, folds=24)
    assert exc.value.want["width"] == pytest.approx(250.0)
    with pytest.raises(sh.CannotFit) as exc:
        sh.cabinet(TAPPED.with_(length=8800.0, sm=1.0, depth=300.0, height=400.0))
    want = exc.value.want
    assert set(want) == {"width", "depth", "height"}
    assert want["height"] > sh.HEIGHT_MAX
    assert str(exc.value)


# ------------------------------------------------------------ the boards and the saw

def test_the_six_walls_come_first_and_the_boards_of_the_horn_after():
    assert [it["name"] for it in ITEMS[:6]] == list(sb.PANELS)
    assert len({it["name"] for it in ITEMS}) == len(ITEMS)
    reflectors_t = len(CAB_T["plan"]["reflectors"])
    assert sum(1 for it in ITEMS if it["name"] not in sb.PANELS) == CAB_T["folds"] + reflectors_t
    front = sh.design_panels(FRONT)
    # a front horn needs the step down to its throat, a tapped one fires straight into the fold;
    # every reflector in the corner of a turn is a board of its own
    assert len(front) == 6 + (CAB_F["folds"] - 1) + 2 + len(CAB_F["plan"]["reflectors"])
    assert any(it["name"] == sh.tr("Throat step") for it in front)
    assert not any(it["name"] == sh.tr("Throat step") for it in ITEMS)


def test_the_walls_are_the_size_of_the_cabinet_and_the_shelves_of_the_folds():
    w, d, h = CAB_T["inner"]
    t = CAB_T["thickness"]
    sizes = {it["name"]: bbox(it["panel"].points) for it in ITEMS}
    # bottom and lid own the footprint, the baffle and the back fill the frame they leave
    assert sizes["bottom"][2] - sizes["bottom"][0] == pytest.approx(w + 2 * t, rel=1e-6)
    assert sizes["bottom"][3] - sizes["bottom"][1] == pytest.approx(d + 2 * t, rel=1e-6)
    assert sizes["lid"][2] - sizes["lid"][0] == pytest.approx(w + 2 * t, rel=1e-6)
    assert sizes["front"][2] - sizes["front"][0] == pytest.approx(w, rel=1e-6)
    assert sizes["front"][3] - sizes["front"][1] == pytest.approx(h, rel=1e-6)
    assert sizes["left"][2] - sizes["left"][0] == pytest.approx(d + 2 * t, rel=1e-6)
    for band in CAB_T["plan"]["bands"][:-1]:
        name = sh.tr("Shelf {n}").format(n=band["i"] + 1)
        got = sizes[name]
        assert got[2] - got[0] == pytest.approx(w)
        assert got[3] - got[1] == pytest.approx(d - band["gap"], rel=1e-6)


def test_the_driver_stands_in_its_own_panel_and_the_mouth_in_the_front_wall():
    items = {it["name"]: it for it in ITEMS}
    seat = DRV.cutout + sb.CUT_CLEAR
    drv = items[sh.tr("Driver panel")]
    assert len(drv["holes"]) == 1 + DRV.bolts
    assert DRV.bolts == 4 and str(round(seat)) in drv["note"]
    seat_box = np.asarray(drv["holes"][0], dtype=float)
    assert (seat_box.max(axis=0) - seat_box.min(axis=0)) == pytest.approx([seat, seat],
                                                                         rel=2e-3)
    bolt = DRV.bolt_d + sb.BOLT_CLEAR
    for q in drv["holes"][1:]:
        e = np.asarray(q, dtype=float)
        assert (e.max(axis=0) - e.min(axis=0)) == pytest.approx([bolt, bolt], rel=2e-3)
    centre = seat_box.mean(axis=0)
    bolts = np.asarray(drv["holes"][1:], dtype=float)
    assert np.hypot(*(bolts.mean(axis=1) - centre).T) == pytest.approx(
        DRV.bolt_circle / 2.0, rel=1e-3)
    front = items["front"]
    assert len(front["holes"]) == 1
    lo0, lo1, hi0, hi1 = bbox(front["holes"][0])
    assert hi0 - lo0 == pytest.approx(CAB_T["inner"][0])      # as wide as the cabinet
    assert hi1 - lo1 == pytest.approx(CAB_T["plan"]["mouth_h"], rel=1e-6)


def test_the_terminal_plate_is_cut_in_the_back_wall_and_can_be_left_out():
    back = {it["name"]: it for it in ITEMS}["back"]
    assert len(back["holes"]) == 1
    lo0, lo1, hi0, hi1 = bbox(back["holes"][0])
    assert hi0 - lo0 == pytest.approx(TAPPED.terminal)
    assert hi1 - lo1 == pytest.approx(TAPPED.terminal)
    none = {it["name"]: it for it in sh.design_panels(TAPPED.with_(terminal=0.0))}["back"]
    assert none["holes"] == [] and none["note"] == ""


def test_every_hole_stays_inside_the_flat_of_its_board():
    for d in (FRONT, TAPPED):
        for it in sh.design_panels(d):
            assert it["fits"] is True, it["name"]
            out = bbox(it["panel"].points)
            for q in it["holes"]:
                lo0, lo1, hi0, hi1 = bbox(q)
                assert out[0] - 1e-6 <= lo0 and hi0 <= out[2] + 1e-6
                assert out[1] - 1e-6 <= lo1 and hi1 <= out[3] + 1e-6


def test_a_cabinet_that_is_too_narrow_for_its_drivers_says_so():
    tight = TAPPED.with_(count=4, width=round(CAB_T["inner"][0]))
    bad = [it["name"] for it in sh.design_panels(tight) if not it["fits"]]
    assert bad == [sh.tr("Driver panel")]
    assert any(sh.tr("Driver panel") in s for s in sh.warnings(tight))


def test_the_boards_that_are_cut_say_what_is_cut_in_them():
    notes = {it["name"]: it["note"] for it in ITEMS}
    assert "mouth" in notes["front"] and "mm" in notes["front"]
    assert "terminal" in notes["back"]
    assert "seat" in notes[sh.tr("Driver panel")]
    gaps = [b for b in CAB_T["plan"]["bands"][:-1] if b["gap"] > 0.0]
    assert gaps and all(notes[sh.tr("Shelf {n}").format(n=b["i"] + 1)] for b in gaps)
    rows = sh.cut_list(TAPPED)
    assert len(rows) == len(ITEMS)
    for r in rows:
        assert r["qty"] == 1 and r["thickness"] == pytest.approx(TAPPED.thickness)
        assert r["width"] == math.ceil(r["width"]) and r["height"] == math.ceil(r["height"])
    text = sh.cut_list_text(TAPPED)
    assert len(text.splitlines()) == len(rows) + 1
    assert sh.tr("Panel") in text.splitlines()[0]
    assert text.splitlines()[1].count("  ") >= 3


def test_the_drawing_takes_the_holes_along_with_their_panel():
    dr = sh.cabinet_drawing(TAPPED, labels=False)
    cut = default_layer_names("cut")[0]
    items = {i + 1: it for i, it in enumerate(ITEMS)}
    per = {}
    for p in dr.paths:
        assert p.layer == cut
        per.setdefault(p.src, []).append(p)
    assert sorted(per) == sorted(items)
    for src, paths in per.items():
        outlines = [p for p in paths if p.filled]
        holes = [p for p in paths if not p.filled]
        assert len(outlines) == 1, f"board {src} has no single outline"
        assert len(holes) == len(items[src]["holes"])
        for h in holes:
            assert bbox(h.pts)[:2] >= tuple(v - 1e-6 for v in bbox(outlines[0].pts)[:2])
            assert bbox(h.pts)[2:] <= tuple(v + 1e-6 for v in bbox(outlines[0].pts)[2:])


def test_the_boards_on_the_sheet_lie_next_to_each_other():
    dr = sh.cabinet_drawing(TAPPED, gap=2.0, labels=False)
    boxes = sorted((bbox(p.pts)[0], bbox(p.pts)[2]) for p in dr.paths if p.filled)
    for (a0, a1), (b0, b1) in zip(boxes, boxes[1:]):
        assert a1 <= b0 + 1e-6


def test_the_drawing_uses_the_layers_of_the_sheet_it_joins():
    dr = sh.cabinet_drawing(TAPPED, layer="Knip", label_layer=None, labels=False)
    assert "Knip" in dr.layers
    assert all(p.layer == "Knip" for p in dr.paths)
    assert default_layer_names("cut")[0] not in dr.layers
    assert set(dr.layers) == {"0", "Knip"}
    named = sh.cabinet_drawing(TAPPED, labels=True)
    assert default_layer_names("engrave")[0] in named.layers


def test_the_manifolds_are_the_boards_with_their_holes_cut_through():
    mans = sh.cabinet_manifolds(TAPPED)
    assert len(mans) == len(ITEMS)
    assert all(m.volume() > 0.0 for m in mans)
    total = sum(m.volume() for m in mans)
    whole = mf.Manifold.batch_boolean(mans, mf.OpType.Add)
    assert whole.volume() == pytest.approx(total, rel=1e-6)     # nothing overlaps
    for it, man in zip(ITEMS, mans):
        area = abs(polygon_area(np.asarray(it["panel"].points, dtype=float)))
        for q in it["holes"]:
            area -= abs(polygon_area(np.asarray(q, dtype=float)))
        assert man.volume() == pytest.approx(area * it["panel"].thickness, rel=0.02)


def test_the_holes_are_gone_in_the_3d_model():
    mans = sh.cabinet_manifolds(TAPPED)
    for it, man in zip(ITEMS, mans):
        plain = boxgen.panels_to_manifolds([it["panel"]])[0]
        if it["holes"]:
            assert man.volume() < plain.volume() - 1e3
        else:
            assert man.volume() == pytest.approx(plain.volume(), rel=1e-6)


def test_the_boards_inside_the_cabinet_are_modelled_too():
    mans = sh.cabinet_manifolds(TAPPED)
    inner = [m for it, m in zip(ITEMS, mans) if it["name"] not in sb.PANELS]
    assert len(inner) == len(ITEMS) - 6
    assert sum(m.volume() for m in inner) > 0.1 * sum(m.volume() for m in mans)


# ------------------------------------------------------------ what the dialog shows

def test_a_sound_design_has_nothing_to_complain_about():
    assert sh.warnings(FRONT) == []
    assert sh.warnings(TAPPED) == []


def test_the_droop_at_the_cutoff_is_read_off_the_curve():
    # the -3 dB point of a curve with a peak below the band is not the corner of the horn, so
    # `warnings` also asks how far the curve stands down at the fc it was asked for
    assert sh.droop_at(TAPPED, sh.bandwidth(sh.built_design(TAPPED))) == 0.0
    assert sh.droop_at(FRONT, {"freqs": [], "spl": [], "plateau": 90.0}) == 0.0
    assert sh.droop_at(FRONT, {"freqs": [70.0, 200.0], "spl": [80.0, 90.0],
                               "plateau": 95.0}) == 0.0        # the fc is not on that curve
    band = {"freqs": [20.0, 200.0], "spl": [70.0, 90.0], "plateau": 95.0}
    assert sh.droop_at(FRONT, band) == pytest.approx(
        95.0 - float(np.interp(FRONT.fc, [20.0, 200.0], [70.0, 90.0])))


def test_a_horn_that_stops_above_its_own_cutoff_says_so_with_both_numbers():
    # a flare far too short for the fc it is asked for makes a horn that is loud above 100 Hz
    # and silent below it - 900 mm of horn for a cutoff of 40 Hz is a twelfth of what the
    # exponential wants - and the dialog may not call that a horn for 40 Hz without a word
    # about the corner it really got and the part of the horn that is to blame
    short = sh.resolved(sh.clamp(sh.Design(DRV, horn="front", fc=40.0, size=40.0,
                                           length=900.0)))
    band = sh.bandwidth(sh.built_design(short))
    assert sh.droop_at(short, band) > sh.CORNER_DROP
    text = " ".join(sh.warnings(short))
    assert str(round(short.fc)) in text and str(round(band["f3"], 1)) in text
    assert sh.warnings(FRONT) == [] and sh.warnings(TAPPED) == []


def test_the_summary_says_how_big_the_mouth_is_and_what_holds_the_low_end():
    rows = dict(sh.summary(FRONT))
    ideal = sh._mouth_ideal(FRONT.fc, sh.SPACES[FRONT.space]["load"])
    assert rows[sh.tr("Mouth of the matched one")] == f"{round(100.0 * FRONT.sm / ideal)} %"
    assert "litre" in rows[sh.tr("Low end set by")]        # the chamber of a front horn
    tapped = dict(sh.summary(TAPPED))
    assert tapped[sh.tr("Low end set by")] == sh.tr("the pipe resonance of {f} Hz").format(
        f=round(sh.C_AIR / (2.0 * TAPPED.length / 1000.0), 1))
    # that row is a part of the matched mouth of the room the horn stands in, and every wall
    # makes that match smaller: a corner horn says the same per cent as the one on the floor and
    # has a quarter of the mouth to show for it
    parts, mouths = {}, {}
    for space in sh.SPACES:
        d = sh.resolved(sh.clamp(sh.Design(DRV, horn="front", fc=40.0, size=40.0,
                                           space=space)))
        parts[space] = float(dict(sh.summary(d))[sh.tr("Mouth of the matched one")].split()[0])
        mouths[space] = d.sm
    assert parts["half"] == parts["quarter"] == parts["eighth"]
    assert mouths["eighth"] == pytest.approx(mouths["half"] / 4.0, rel=1e-9)


def test_the_summary_is_a_table_of_ready_texts():
    for d, horn in ((FRONT, "front"), (TAPPED, "tapped")):
        rows = sh.summary(d)
        assert len(rows) >= 12
        assert all(len(r) == 2 and r[0] and isinstance(r[0], str) for r in rows)
        assert all(r[1] and isinstance(r[1], str) for r in rows)
        values = dict(rows)
        assert DRV.name in values[sh.tr("Driver")]
        assert values[sh.tr("Drivers")] == "1"
        assert values[sh.tr("Horn")] == str(sh.HORN_LABELS[horn])
        assert values[sh.tr("Folds")] == str(sh.cabinet(d)["folds"])
        assert (sh.tr("Tap") in values) == (horn == "tapped")
        # the size is a sawing measure: whole millimetres, no long decimals
        assert re.fullmatch(r"\d+ x \d+ x \d+ mm", values[sh.tr("Cabinet size")])
        assert "litre" in values[sh.tr("Net volume")]
    assert float(dict(sh.summary(TAPPED))[sh.tr("Low end -3 dB")].split()[0]) < \
        sh.PLATEAU_LO * TAPPED.fc


def test_the_summary_and_the_curves_speak_of_one_and_the_same_horn():
    values = dict(sh.summary(TAPPED))
    assert values[sh.tr("Sensitivity")] == sh.tr("{v} dB SPL 1 W / 1 m").format(
        v=round(BAND_T["plateau"], 1))
    assert values[sh.tr("Low end -3 dB")] == sh.tr("{f} Hz").format(
        f=round(BAND_T["f3"], 1))
    assert values[sh.tr("Low end -10 dB")] == sh.tr("{f} Hz").format(
        f=round(BAND_T["f10"], 1))
    assert values[sh.tr("Length")] == sh.tr("{v} mm").format(v=round(TAPPED.length))
    assert float(values[sh.tr("Net volume")].split()[0]) == pytest.approx(
        CAB_T["air"]["net"], abs=0.1)


def test_every_choice_of_the_horn_has_a_label_and_a_translation():
    from volura.locale import nl

    assert set(sh.HORN_LABELS) == set(sh.HORNS)
    assert set(sh.FLARE_LABELS) == set(sh.FLARES)
    assert set(sh.SPACES) == {"half", "quarter", "eighth"}
    for label in list(sh.HORN_LABELS.values()) + list(sh.FLARE_LABELS.values()) \
            + [s["label"] for s in sh.SPACES.values()]:
        assert label in nl.TRANSLATIONS


def test_the_corner_is_where_the_curve_first_comes_up_not_a_dip_above_fc():
    """A front horn with a small mouth peaks at fc and dips just above it; seen from the band
    downward that dip became the corner and the summary called a horn that plays loud at 40 Hz
    one of 62 Hz. The corner is where the curve first comes up to 3 dB under the plateau."""
    from volura.speaker_drivers import KNOWN
    drv = next(d for d in KNOWN if d.name == "18DS115")
    d = sh.resolved(sh.clamp(sh.Design(drv, horn="front", fc=40.0, filters=False)))
    band = sh.bandwidth(sh.built_design(d))         # the curve the summary reports
    f, s = np.asarray(band["freqs"]), np.asarray(band["spl"])
    assert abs(band["f3"] - d.fc) <= 0.15 * d.fc
    below = (f < band["f3"]) & (f >= f[0])
    assert np.all(s[below] < band["plateau"] - 3.0 + 1e-9), "the curve is up there already"
    assert band["f10"] < band["f3"]
    # a curve that already stands at the level at the bottom has its corner there
    flat = np.full(10, 90.0)
    freqs = np.linspace(10.0, 100.0, 10)
    assert sh._low_edge(freqs, flat, 9, 90.0, 3.0) == pytest.approx(10.0)
    # and one that never comes up gives the top of the band it was sought in
    assert sh._low_edge(freqs, flat - 20.0, 5, 90.0, 3.0) == pytest.approx(freqs[5])
