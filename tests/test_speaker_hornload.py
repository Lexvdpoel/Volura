"""A horn-loaded top: a midbass on a flare, a horn driver on a waveguide, one network between.

``speaker_hornload`` puts the midbass of a PA top on a horn instead of in a box, which is what
the midbass drivers of ``speaker_drivers`` are built for, and hands the waveguide and the
crossover of ``speaker_top`` the other half of the band. As in ``test_speaker_top`` and
``test_speaker_horn`` nothing here trusts the module with its own arithmetic.

*The rules.* A cutoff of a midbass is not clamped to what a bass horn is asked to reach; the
flare the rules pick is long enough that its quarter wave stands under the band, and a flare that
was left alone makes the cabinet as deep as it needs - only a typed length or a typed depth cuts
it short; the mouth is the matched piston of ``speaker_horn`` times the size the user asked for;
typed areas and chambers are taken as they are.

*The sound.* A stub of constant area is a direct radiator and nothing more; the throat of a long
exponential follows the analytic radiation impedance of an infinite horn; the rear chamber moves
the resonance of Keele where Keele put it. The offset of a branch is a delay and never a change
of level, and the crossover sum stays finite for a driver whose numbers are all blank.

*The box.* The horn of a top is not folded: the flare boards close a rectangular box, the inner
size is what the mouth and the waveguide need, and the litres of the box split in the air of the
horn, the room behind the throat plate and the dead air beside them. What does not fit is said
out loud, and the table for the dialog is made of numbers and not of `nan`.

*The saw and the model.* The panels of that box are the panels of part 1: six walls, a throat
plate and four leaning trapezoids, and the cut list, the drawing, the volumes and the driver
dummies of the preview all come off the same list.

Run with:  python -m pytest tests/test_speaker_hornload.py
"""
import dataclasses
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import manifold3d as mf  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from volura import boxgen  # noqa: E402
from volura import speaker_box as sb  # noqa: E402
from volura import speaker_horn as sh  # noqa: E402
from volura import speaker_hornload as hl  # noqa: E402
from volura import speaker_top as st  # noqa: E402
from volura.i18n import tr  # noqa: E402
from volura.speaker_drivers import Driver, KNOWN  # noqa: E402
from volura.vector2d import default_layer_names  # noqa: E402

#: an 8" midbass with round numbers and no datasheet sensitivity, so the model may not complain
#: about one; `kind="midbass"` is what keeps it out of the flat-box tests of part 1
MID = Driver(name="Test 8 MB", brand="Tested", kind="midbass", size_inch=8.0, fs=70.0,
             qts=0.4, qes=0.5, qms=5.0, vas=8.0, sd=200.0, xmax=2.0, re=6.0, le=0.4,
             pe=200.0, spl=0.0, cutout=183.0, frame=195.0, depth=100.0, bolts=4,
             bolt_circle=176.0, bolt_d=5.0)

#: a horn driver a midbass horn can keep up with, so the pad stays small
CD = st.CompressionDriver(name="Test CD", brand="Tested", exit_mm=25.4, re=8.0, le=0.05,
                          fs=900.0, sens=105.0, f_min=400.0, f_top=18000.0, power=40.0,
                          bolts=2, bolt_circle=76.0, body_d=120.0, depth=90.0)

BASE = hl.Design(MID, CD)
DEEP = BASE.with_(depth_max=1200.0)
MIDS = [d for d in KNOWN if d.kind == "midbass"]


def _cd(**changes) -> st.CompressionDriver:
    """the test horn driver with a few numbers changed, the rest of it unchanged"""
    keep = {k: getattr(CD, k) for k in ("name", "brand", "exit_mm", "re", "le", "fs", "sens",
                                        "f_min", "f_top", "power", "bolts", "bolt_circle",
                                        "body_d", "depth")}
    return st.CompressionDriver(**{**keep, **changes})


def _band(freqs, spl, lo: float, hi: float) -> np.ndarray:
    f = np.asarray(freqs, dtype=float)
    y = np.asarray(spl, dtype=float)
    return y[(f >= lo) & (f <= hi)]


def _branches(design, freqs):
    """The two branches behind their filter as the finished top plays them, complex Pa: the wave
    of the midbass and the wave of the horn driver, both with the delay of the alignment on it."""
    f = np.atleast_1d(np.asarray(freqs, dtype=float))
    net = hl.network(f, design, True)
    lo = hl.mid_pressure(design, f) * net["h_lp"]
    hi = hl.cd_pressure(design, f) * net["h_hp"]
    return lo, -hi if hl.resolved(design).order == "LR2" else hi


def _crossover(design) -> tuple:
    """The crossover in two numbers: how far the sum of the two branches sinks below the straight
    line through its own level at half and at twice the crossover frequency - the hole the
    crossover itself opens in the octave around it - and how far the sum at the crossover stands
    above the louder of the two branches, which is negative when they pull each other apart."""
    r, fx = hl.response(design), hl.resolved(design).fx_used
    f, spl = r["freqs"], r["spl"]
    low, high = (int(np.argmin(np.abs(f - x))) for x in (fx / 2.0, 2.0 * fx))
    line = spl[low] + (spl[high] - spl[low]) * np.log(f / (fx / 2.0)) / np.log(4.0)
    band = (f >= fx / 2.0) & (f <= 2.0 * fx)
    lo, hi = _branches(design, [fx])
    return (float(np.min(spl[band] - line[band])),
            float(20.0 * math.log10(np.abs(lo[0] + hi[0]) / max(abs(lo[0]), abs(hi[0])))))


def _phase(design) -> float:
    """deg, the phase the two branches still keep between them at the crossover, folded into
    (-180, 180]; making that zero is the whole job of the time alignment."""
    lo, hi = _branches(design, [hl.resolved(design).fx_used])
    return float(np.degrees(np.angle(lo[0] * np.conj(hi[0]))))


# ---------------------------------------------------------------------------
#  the rules of the midbass horn
# ---------------------------------------------------------------------------


def test_a_midbass_cutoff_is_not_pulled_down_to_what_a_bass_horn_reaches():
    """`speaker_horn.rules` ends its search around 120 Hz; the midbass of a top is asked for
    twice that and its cutoff has to survive the trip through the rules."""
    for fc in (45.0, 150.0, 250.0):
        got = hl.rules(DEEP.with_(fc=fc, alignment="manual"))
        assert got["fc"] == pytest.approx(fc, rel=1e-6)


def test_the_rules_keep_the_quarter_wave_of_the_flare_under_the_band():
    """A flare is a tube as well: it rings at a quarter of its wavelength. The rules make it
    long enough that the ring stands under the band the branch has to cover."""
    for fc in (100.0, 150.0, 220.0):
        got = hl.rules(DEEP.with_(fc=fc, alignment="manual"))
        want = hl.C_AIR * 1000.0 / (4.0 * hl.PIPE_FACTOR * fc)
        assert got["length"] >= want - 1e-6
        assert got["f_pipe"] <= hl.PIPE_FACTOR * fc + 1e-6


def test_the_depth_the_user_asked_for_caps_the_flare():
    """The horn has to fit the cabinet: what is left of `depth_max` after the panels, the motor
    and the room behind it is the flare, and the rules do not go past that."""
    d = BASE.with_(fc=150.0, alignment="manual", depth_max=450.0)
    got = hl.rules(d)
    assert got["length"] <= hl._length_cap(d) + 1e-6
    assert got["length"] >= hl.LENGTH_MIN


def test_the_mouth_is_the_matched_piston_times_the_size_that_was_asked_for():
    """A midbass mouth is not the matched piston but a multiple of it: at 100 % the flare is
    matched on paper and rings in the middle of its band, which is why the default is over
    twice that."""
    d = DEEP.with_(fc=150.0, alignment="manual", size=220.0)
    got = hl.rules(d)
    assert got["sm"] == pytest.approx(sh.MOUTH_IDEAL * 2.2 * got["mouth_ideal"], rel=1e-9)
    assert got["sm"] > 2.0 * sh.MOUTH_IDEAL * got["mouth_ideal"]
    assert hl.rules(d.with_(size=hl.MOUTH_SIZE_MIN))["sm"] < got["sm"]
    assert hl.rules(d.with_(size=hl.MOUTH_SIZE_MAX))["sm"] > got["sm"]


def test_typed_areas_and_chambers_are_taken_as_they_are():
    d = DEEP.with_(fc=150.0, alignment="manual", st=0.02, sm=0.5, vtc=3.0, vrc=12.0,
                   length=500.0)
    got = hl.rules(d)
    assert got["st"] == pytest.approx(0.02) and got["sm"] == pytest.approx(0.5)
    assert got["vtc"] == pytest.approx(3.0) and got["vrc"] == pytest.approx(12.0)
    assert got["length"] == pytest.approx(500.0)
    assert got["f_pipe"] == pytest.approx(hl.C_AIR / (4.0 * 0.5))


# ---------------------------------------------------------------------------
#  what the automatic alignment may and may not do
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("drv", MIDS, ids=[d.name for d in MIDS])
def test_the_alignment_stays_within_its_own_bounds(drv):
    """The search is free to pick the cutoff and the length, but never outside the range of the
    module, never shorter than the rules ask for, never without chambers - and never deeper than
    the cabinet the user asked for, which the depth of an empty field is not."""
    d = hl.resolved(hl.Design(drv, CD))
    assert hl.FC_MIN <= d.fc <= hl.FC_MAX
    assert hl.LENGTH_MIN <= d.length <= hl.LENGTH_MAX
    assert d.length >= hl.rules(d.with_(length=0.0))["length"] - 1e-6
    assert d.st > 0.0 and d.sm > d.st
    assert d.vtc >= sh.VTC_MIN and d.vrc > 0.0
    asked = hl.resolved(hl.Design(drv, CD, depth_max=450.0))
    assert asked.length <= hl._length_cap(asked) + 1e-6
    assert asked.length < hl.pipe_length(asked.fc) - 1.0


@pytest.mark.parametrize("drv", MIDS, ids=[d.name for d in MIDS])
def test_an_automatic_flare_is_as_long_as_its_cutoff_asks(drv):
    """The dialog never asks a depth, so the horn is the one that decides how deep the box is:
    the flare the search leaves alone is at least as long as the quarter wave of its cutoff, on
    the very number `warnings` measures with, so that a top never calls its own horn too short.
    The throat plate stands at the end of the flare and the cabinet is deeper than that."""
    d = hl.Design(drv, CD)
    cab = hl.cabinet(d)
    want = hl.pipe_length(cab["design"].fc)
    assert cab["length"] >= want - 1.0
    assert cab["plate_at"] == pytest.approx(cab["length"])
    assert cab["inner"][1] > cab["length"]
    assert not [w for w in hl.warnings(d) if "shallow" in w]


def test_a_depth_that_was_asked_may_still_cut_the_flare_short():
    """A depth the user typed is a request and the horn has to fit it: the flare stops at what
    fits and `warnings` says what that costs. The depth a field starts with is no such request
    (see `test_an_automatic_flare_is_as_long_as_its_cutoff_asks`)."""
    for fc, dm in ((150.0, hl.DEPTH_MAX_MIN), (150.0, 450.0), (45.0, hl.DEPTH_MAX_MAX)):
        d = BASE.with_(fc=fc, alignment="manual", depth_max=dm)
        cab = hl.cabinet(d)
        want = hl.pipe_length(cab["design"].fc)
        assert hl.LENGTH_MIN <= cab["length"] <= max(hl.LENGTH_MIN, hl._length_cap(d)) + 1e-6
        assert cab["length"] < want - 1.0
        assert any("shallow" in w for w in hl.warnings(d))


def test_a_flare_of_no_cutoff_or_of_every_depth_is_still_a_flare():
    """The quarter wave of a horn of no cutoff is not a division by zero, and a horn asked for a
    depth stands no taller than the cabinet of the module: the number is the same at the edges of
    what the dialog allows, and a design that is built once is not stretched a second time."""
    assert hl.pipe_length(0.0) == pytest.approx(hl.pipe_length(1.0))
    assert hl.pipe_length(-20.0) == hl.pipe_length(0.0)
    for fc in (hl.FC_MIN, hl.FC_MAX):
        assert hl.pipe_length(fc) > 0.0
        assert hl.rules(BASE.with_(fc=fc, alignment="manual",
                                  depth_max=hl.DEPTH_MAX_MAX))["length"] <= hl.LENGTH_MAX
    built = hl.resolved(BASE)
    assert hl.resolved(built).length == pytest.approx(built.length)


@pytest.mark.parametrize("drv", MIDS, ids=[d.name for d in MIDS])
def test_the_alignment_beats_a_flare_that_is_clearly_too_short(drv):
    """The score of the alignment is not free for everything: the same driver at the same cutoff
    with a stub instead of a flare has a worse band, and the search says so."""
    d = hl.resolved(hl.Design(drv, CD))
    f = np.logspace(np.log10(hl.BAND_LO * d.fc), np.log10(2.0 * d.fx_used), hl.ALIGN_POINTS)
    stub = d.with_(length=hl.LENGTH_MIN)
    good = hl.band_score(f, hl.horn_curves(d, f)["spl"], d.fc, d.fx_used)
    bad = hl.band_score(f, hl.horn_curves(stub, f)["spl"], d.fc, d.fx_used)
    assert good[0] > bad[0]


def test_a_design_that_already_has_both_numbers_is_left_alone():
    """`automatic` asks the search once, when the user has not typed a cutoff or a length; every
    curve after that works with the alignment that was picked."""
    typed = BASE.with_(fc=160.0, length=380.0, depth_max=1200.0)
    got = hl.resolved(typed)
    assert got.fc == pytest.approx(160.0) and got.length == pytest.approx(380.0)
    picked = hl.align(typed)
    assert picked.fc == pytest.approx(160.0) and picked.length == pytest.approx(380.0)


def test_the_score_of_an_empty_band_is_the_worst_score():
    """A design whose band lies outside the curve may not win a search by having nothing to
    measure."""
    f = np.geomspace(20.0, 100.0, 21)
    score, plateau, ripple, corner = hl.band_score(f, np.zeros(f.size), 1500.0, 2000.0)
    assert score == -1e18 and plateau == 0.0 and corner == 0.0


# ---------------------------------------------------------------------------
#  the physics of the branch
# ---------------------------------------------------------------------------


def test_a_stub_of_constant_area_is_a_direct_radiator():
    """A horn of no length and no flare is the cone on its baffle: the mouth passes the cone
    flow through unchanged and the pressure is the free-air formula."""
    hd = sh.Design(MID, horn="front", fc=110.0, st=MID.sd * 1e-4, sm=MID.sd * 1e-4,
                   length=0.5, vtc=0.001, vrc=1e6, space="half", filters=False)
    f = np.geomspace(30.0, 1200.0, 60)
    c = hl._branch(hd, f, 1.0)
    low = f < sh.C_AIR / (4.0 * 0.5e-3) / 3.0
    ratio = np.abs(c["mouth_flow"] / c["cone"])
    assert np.max(ratio[low]) < 1.015 and np.min(ratio[low]) > 0.985
    direct = 20.0 * np.log10(np.maximum(2.0 * np.pi * f * sh.RHO * np.abs(c["cone"])
                                        / (2.0 * np.pi * 1.0), 1e-30) / sb.P_REF)
    assert np.max(np.abs(c["spl"][low] - direct[low])) < 0.5


def test_the_throat_of_a_long_exponential_follows_the_analytic_horn():
    """An exponential of 2 m is as good as infinite: its input resistance has to be the
    `rho c / S · sqrt(1 - (fc/f)^2)` of the textbook, and it gets closer further above fc."""
    sd = MID.sd * 1e-4
    fc, length = 110.0, 2000.0
    slope = 4.0 * math.pi * fc / sh.C_AIR
    hd = sh.Design(MID, horn="front", fc=fc, st=sd, sm=sd * math.exp(slope * length / 1000.0),
                   length=length, vtc=0.001, vrc=1e6, flare="exponential", space="half",
                   filters=False)
    f = np.geomspace(2.0 * fc, 8.0 * fc, 7)
    z = sh.duct_input(hd, f, mat=sh.duct_chain(hd, f, f_top=8.0 * fc)[0], matched=True)
    want = sh.RHO * sh.C_AIR / sd * np.sqrt(np.maximum(0.0, 1.0 - (fc / f) ** 2))
    rel = np.abs(z.real - want) / want
    assert float(np.mean(rel[1:])) < 0.25
    assert rel[-1] < rel[0]


def test_the_rear_chamber_moves_the_resonance_of_keele():
    """Keele: the chamber behind the cone and the mass of the throat ring at
    `sqrt(fc^2 + c^2 St / (4 pi^2 Vrc))`. The flare adds its own mass, so the peak of the
    impedance sits a little under that, and it falls as the chamber grows."""
    want, got = [], []
    for vrc in (3.0, 8.0, 20.0, 100.0):
        hd = sh.Design(MID, horn="front", fc=110.0, st=MID.sd * 1e-4, sm=0.09, length=400.0,
                       vtc=0.6, vrc=vrc, space="half", filters=False)
        f = np.geomspace(50.0, 600.0, 600)
        zi = np.abs(hl._branch(hd, f, 1.0)["impedance"])
        inside = (f > 60.0) & (f < 500.0)
        got.append(float(f[inside][int(np.argmax(zi[inside]))]))
        want.append(sh.rear_resonance(MID, vrc))
    assert all(g < w and g > 0.85 * w for g, w in zip(got, want))
    assert all(a > b for a, b in zip(got, got[1:]))


def test_the_offset_of_a_branch_is_a_delay_and_not_a_change_of_level():
    """The time alignment moves the waveguide back over the depth of the horn; that is a delay,
    so the level of the branch may not move by a tenth of a dB."""
    f = hl.frequencies()
    d = BASE.with_(time_align=False)
    far = hl.cd_pressure(d.with_(cd_offset=320.0), f)
    near = hl.cd_pressure(d, f)
    ratio = np.abs(far / near)
    assert np.max(np.abs(ratio - 1.0)) < 0.05
    aligned = hl.resolved(BASE.with_(recess=40.0))
    assert np.max(np.abs(np.abs(hl.mid_pressure(aligned, f))
                         - np.abs(hl.mid_pressure(d, f)))) < 1e-9


def test_the_centre_of_the_midbass_is_the_mouth_of_its_horn():
    """A horn radiates from its mouth, which is the front plane of the cabinet: the delay of the
    branch is the depth of the flare, plus what the mouth stands in from the front."""
    d = hl.resolved(BASE.with_(depth_max=1200.0))
    assert hl.centre_delay(d) == pytest.approx(d.length)
    recessed = hl.resolved(d.with_(recess=40.0))
    assert hl.centre_delay(recessed) == pytest.approx(d.length + 40.0)
    assert recessed.offset_used == pytest.approx(d.length + 40.0)
    assert BASE.with_(time_align=False, cd_offset=0.0).offset_used == 0.0
    assert BASE.with_(time_align=False, cd_offset=-50.0).offset_used == 0.0
    assert BASE.with_(time_align=False, cd_offset=1e6).offset_used == st.OFFSET_MAX


def test_the_waveguide_of_the_top_stands_as_far_forward_as_it_fits():
    """`time_align` does not hand the waveguide the length of the horn: a waveguide of half a metre
    opens into a mouth of eight hundred millimetres and a wardrobe of a cabinet. The waveguide is
    the one of `speaker_top`, cut to the length at which its mouth becomes the mouth of the horn it
    stands in, and stands as far forward as it reaches; what the two branches still ask for is a
    delay. A typed length of the waveguide wins, and without alignment the typed stand-off of the
    horn driver stands."""
    d = hl.resolved(BASE.with_(depth_max=1200.0))
    assert d.wg_length_used == 0.0
    top = hl.top_design(d)
    assert top.length > 0.0 and top.cd_offset == pytest.approx(d.cd_depth_used)
    # never longer than the rule of `speaker_top`, never wider than the horn it stands in, and so
    # never the reason the front of the cabinet has to grow
    wg, rule = st.waveguide(top), st.waveguide(top.with_(length=0.0))
    assert wg["L"] <= rule["L"] + 1e-6
    assert wg["mouth_w"] <= hl._section(d)["mouth"] + 1e-6
    assert hl.cabinet(d)["grown"] == pytest.approx(0.0)
    assert d.cd_depth_used <= d.offset_used
    # the depth of the waveguide is what the drawing makes of it; the delay is what the two
    # branches ask for at the crossover and has nothing left to do with the drawing
    assert d.cd_delay_ms == pytest.approx(d.cd_delay_mm / hl.C_AIR)
    assert d.cd_delay_mm != pytest.approx(d.offset_used - d.cd_depth_used, abs=1.0)
    for typed, want in ((140.0, 140.0), (1.0, st.LENGTH_MIN), (1e6, st.LENGTH_MAX)):
        assert BASE.with_(wg_length=typed).wg_length_used == pytest.approx(want)
        assert hl.top_design(BASE.with_(wg_length=typed)).length == pytest.approx(want)
    assert hl.cabinet(BASE.with_(wg_length=1e6))["grown"] > 0.0
    assert BASE.with_(time_align=False).wg_length_used == 0.0
    off = hl.resolved(BASE.with_(time_align=False, cd_offset=120.0))
    assert hl.top_design(off).cd_offset == pytest.approx(120.0)
    assert off.cd_depth_used == pytest.approx(120.0) and off.cd_delay_mm == 0.0
    # a waveguide deeper than the horn stands the whole distance itself; the branches still want
    # the delay they want, and here that is a delay for the midbass, the branch that is ahead
    deep = hl.resolved(BASE.with_(wg_length=1e6))
    assert deep.cd_depth_used == pytest.approx(deep.offset_used)
    assert deep.cd_delay_mm < 0.0


def test_the_delay_of_the_alignment_is_the_one_the_branches_ask_for():
    """The alignment does not read the drawing anymore: it puts both branches through the network
    and compares the two waves there. What comes out is the delay that makes them arrive together
    at the crossover, and it rides on the branch that is early - the midbass here, whose horn
    driver stands behind a waveguide of the longest length the model knows and so nearer the front
    than the acoustic centre of the horn driver. It is a delay and nothing else: the level of the
    branch that carries it is untouched."""
    d = hl.resolved(BASE.with_(f_ctrl=2000.0, wg_length=st.LENGTH_MAX))
    assert d.cd_delay_mm < -1.0
    f = np.geomspace(200.0, 8000.0, 60)
    bare = hl._mid_bare(d, f)
    p = hl.mid_pressure(d, f)
    assert np.abs(p) == pytest.approx(np.abs(bare), rel=1e-12)
    # the sign of the number only says which of the two branches carries it; the DSP is set the
    # distance itself, so the branch that is delayed lags by exactly that
    want = np.exp(-2j * np.pi * f * abs(d.cd_delay_mm) / (1000.0 * hl.C_AIR))
    assert np.allclose(np.angle(p * np.conj(bare)), np.angle(want), atol=1e-9)
    # the other branch carries nothing of a delay that belongs to this one
    assert np.allclose(hl.cd_pressure(d, f), hl._cd_bare(d, f), atol=1e-12)
    # and the branch that is delayed is the one that was ahead: with the alignment off the two
    # keep a phase of more than twenty degrees between them at the crossover
    plain = hl.resolved(BASE.with_(f_ctrl=2000.0, wg_length=st.LENGTH_MAX, time_align=False,
                                   cd_offset=d.cd_depth_used))
    assert _phase(plain) > 20.0
    assert abs(_phase(d)) < 5.0
    # the same rule the other way round, on a driver of the library: there the horn driver behind
    # its waveguide is the early one and the midbass in its long horn is the one that lags
    built = hl.resolved(hl.Design(MIDS[0], st.KNOWN_CD[0]))
    assert built.cd_delay_mm > 1.0
    bare_cd = hl._cd_bare(built, f)
    played = hl.cd_pressure(built, f)
    assert np.abs(played) == pytest.approx(np.abs(bare_cd), rel=1e-12)
    want_cd = np.exp(-2j * np.pi * f * built.cd_delay_mm / (1000.0 * hl.C_AIR))
    assert np.allclose(np.angle(played * np.conj(bare_cd)), np.angle(want_cd), atol=1e-9)
    assert np.allclose(hl.mid_pressure(built, f), hl._mid_bare(built, f), atol=1e-12)
    assert abs(_phase(built)) < 5.0
    # a horn driver whose body was left blank still stands somewhere, and that is a number
    blank = hl.resolved(BASE.with_(cd=_cd(depth=0.0, body_d=0.0)))
    assert 0.0 <= blank.cd_depth_used <= blank.offset_used
    assert np.isfinite(blank.cd_delay_mm) and np.isfinite(blank.cd_delay_ms)


@pytest.mark.parametrize("drv", MIDS, ids=[d.name for d in MIDS])
def test_a_built_in_midbass_keeps_the_waveguide_a_top_would_have(drv):
    """The waveguide of the horn driver is the one `speaker_top` picks for that horn driver and
    that crossover, also here: stretched to the length of the horn it opens into a mouth of eight
    hundred millimetres, the front grows with it and the box becomes a wardrobe of dead air. What
    is left is the horn, the band above its mouth and the room behind the throat plate; an eight
    inch top stays a top and not a wardrobe, and is a fraction of what the stretched waveguide
    made of it."""
    cd = st.KNOWN_CD[0]
    d = hl.resolved(hl.Design(drv, cd))
    mine = st.waveguide(hl.top_design(d))
    ref = st.waveguide(st.Design(drv, cd, fx=d.fx, th_h=d.th_h, th_v=d.th_v, f_ctrl=d.f_ctrl))
    assert mine["mouth_w"] <= ref["mouth_w"] + 1e-6
    litres = float(np.prod(hl.cabinet(d)["outer"])) * 1e-6
    assert litres < 220.0
    if drv.size_inch == 8.0:
        stretched = float(np.prod(hl.cabinet(hl.Design(drv, cd, wg_length=d.length))["outer"]))
        assert litres < 0.6 * stretched * 1e-6


@pytest.mark.parametrize("drv", MIDS, ids=[d.name for d in MIDS])
def test_the_waveguide_is_never_the_reason_the_front_of_a_top_grows(drv):
    """The promise of `waveguide_reach`: for every midbass of the library the mouth of the
    waveguide stands inside the mouth of the horn it opens into, so the front of the cabinet is
    the size of the horn and none of the litres beside the horn come from the waveguide. The
    plane of the narrow spread pays for that with a mouth smaller than its rule asks, which the
    summary says instead of hiding it in the width of a wardrobe."""
    cd = st.KNOWN_CD[0]
    des = hl.Design(drv, cd)
    s, cab = hl._section(des), hl.cabinet(des)
    wg = st.waveguide(hl.top_design(des))
    assert wg["L"] <= hl.waveguide_reach(des) + 1e-6
    assert wg["mouth_w"] <= s["mouth"] + 1e-6
    assert cab["grown"] == pytest.approx(0.0)
    assert not [w for w in hl.warnings(des) if "wider than the mouth of the horn" in w]
    assert str(tr("Coverage")) in dict(hl.summary(hl.resolved(des)))


def test_a_typed_waveguide_wider_than_the_horn_says_what_the_front_costs():
    """The reach is what the horn carries and not what the user may type: a typed length wins
    over it, the front grows with the mouth of the waveguide as it always did, and the litres
    that breathe with neither branch are named out loud."""
    des = hl.Design(MID, CD, wg_length=st.LENGTH_MAX)
    cab = hl.cabinet(des)
    assert cab["grown"] > 1.0
    assert cab["air"]["dead"] > 0.5 * cab["air"]["net"]
    assert any("wider than the mouth of the horn" in w
               and str(round(cab["air"]["dead"], 1)) in w for w in hl.warnings(des))


def test_the_summary_says_from_where_the_waveguide_holds_its_angle():
    """What the shortened waveguide gives up is said in numbers: the plane of the narrow spread
    ends on the mouth of the horn, short of the width Keele's rule asks, so it holds its angle
    only from the frequency that turned rule gives. A spread whose rule mouth is smaller than the
    mouth of the horn reaches its rule anyway, holds its angle from the pattern frequency, and has
    nothing to say."""
    d = hl.resolved(BASE)
    wg = st.waveguide(hl.top_design(d))
    assert wg["mouth_h"] < st.mouth_width(wg["th_v"], wg["f_ctrl"]) * 1e3 - 1.0
    row = dict(hl.summary(d))[str(tr("Coverage"))]
    assert str(round(wg["th_v"])) in row and str(round(hl.coverage_held(d))) in row
    square = hl.resolved(BASE.with_(th_v=90.0, f_ctrl=8000.0))
    assert hl.coverage_held(square) <= square.f_ctrl_used + 1.0
    assert str(tr("Coverage")) not in dict(hl.summary(square))


def test_a_chamber_wider_than_the_mouth_is_said_and_built():
    """The other way the front grows is the midbass itself: the walls around its motor want more
    than the margin of the mouth gives, so the cabinet is wider than the horn asks. That is said,
    and the growth is really what the chamber needs, so no part of the motor stands in a wall."""
    s, cab = hl._section(BASE), hl.cabinet(BASE)
    assert cab["chamber_wide"] > 1.0
    assert s["bw"] >= s["part_w"] + 4.0 * cab["thickness"] - 1e-6
    assert any("chamber around the motor" in w for w in hl.warnings(BASE))
    assert not [p["label"] for p in hl.design_panels(BASE) if not p["fits"]]


# ---------------------------------------------------------------------------
#  the finished top, and the edges of it
# ---------------------------------------------------------------------------


def test_the_sum_of_the_two_branches_stands_up_for_every_built_in_midbass():
    """The point of the cabinet: the midbass horn and the waveguide together make one curve,
    with the crossover between them. It stays inside the band the parts can reach, and the
    crossover does not open a hole the size of the band. The horn driver is the one of the
    library, whose band really starts where a midbass horn hands over."""
    for drv in MIDS:
        d = hl.resolved(hl.Design(drv, st.KNOWN_CD[0]))
        r = hl.response(d)
        f = r["freqs"]
        band = (f >= hl.BAND_LO * d.fc) & (f <= 10000.0)
        spl = r["spl_ideal"]
        assert np.all(np.isfinite(spl))
        assert float(spl[band].max() - spl[band].min()) < 14.0
        assert r["pad_db"] <= st.PAD_MAX
        assert r["sensitivity"] > 0.0
        assert r["delay"] == pytest.approx(d.length + max(0.0, d.recess))
        assert r["offset"] == pytest.approx(d.offset_used)


@pytest.mark.parametrize("drv", MIDS, ids=[d.name for d in MIDS])
def test_the_two_branches_of_a_built_in_top_sum_without_a_hole(drv):
    """The two things a crossover has to get right, on the curve the dialog draws and with
    everything left to the model: at the crossover the two branches stand together - their sum may
    not fall below the louder of the two - and around it the sum may not sink more than three and
    a half decibels below the line its own levels at half and at twice the crossover frequency
    draw. That is what the pad of the modelled levels and the delay of the two branches are for.
    The 2012H measures 3.1 dB with the model's own pad and delay, and no other pad or delay does
    better (checked: the dip barely moves with the delay and every other pad deepens it): what is
    left there is the shape of the two branches, not the alignment."""
    des = hl.Design(drv, st.KNOWN_CD[0])
    dip, at = _crossover(des)
    assert at > -3.0, f"{drv.name}: the sum stands {at:.1f} dB under its louder branch"
    assert dip > -3.5, f"{drv.name}: the crossover opens a hole of {-dip:.1f} dB"
    assert abs(_phase(des)) < 5.0, f"{drv.name}: the branches still keep {_phase(des):.0f} deg"
    assert not [w for w in hl.warnings(des) if "from each other" in w]
    assert hl.resolved(des).cd_delay_mm > 0.0, "here the horn driver is the branch that is ahead"


@pytest.mark.parametrize("drv", MIDS, ids=[d.name for d in MIDS])
def test_without_the_alignment_the_offset_the_user_typed_is_kept(drv):
    """Without the alignment nothing moves and nothing is delayed: the horn driver stands the
    typed distance behind the front, the delay of the summary is gone, and with it the phase the
    two branches were asked to give up."""
    d = hl.resolved(hl.Design(drv, st.KNOWN_CD[0]).with_(time_align=False, cd_offset=150.0))
    assert d.cd_depth_used == pytest.approx(150.0)
    assert d.cd_delay_mm == 0.0 and d.cd_delay_ms == 0.0
    rows = dict(hl.summary(d))
    assert not any("Delay" in name for name in rows)
    assert abs(_phase(d)) > 5.0


def test_a_pair_the_model_cannot_reconcile_says_so():
    """The horn driver of these tests starts at 400 Hz and the test midbass hands it a crossover at
    half that above its own cutoff, where the gain of the flare is gone already. No pad and no
    delay makes that a good crossover; the model keeps the warning and says which of the two is
    to blame instead of drawing a curve that hides the hole."""
    for drv in MIDS:
        des = hl.Design(drv, CD)
        r = hl.response(hl.resolved(des))
        assert r["dip"] > st.DIP_WARN
        assert any("from each other" in w for w in hl.warnings(des))


def test_a_driver_of_no_numbers_is_an_error_and_not_a_curve():
    """A driver whose Thiele-Small data are blank cannot be modelled; the answer is the same
    message the rest of the program gives, and no curve full of `nan`."""
    for missing in ("fs", "qts", "vas", "sd", "re"):
        bare = Driver(name="Blank", brand="Unknown", kind="midbass",
                      **{**{k: getattr(MID, k) for k in
                            ("fs", "qts", "qes", "qms", "vas", "sd", "xmax", "re", "le",
                             "pe", "depth", "cutout", "frame")}, missing: 0.0})
        with pytest.raises(ValueError):
            hl.response(hl.resolved(hl.Design(bare, CD)))


def test_a_horn_driver_without_a_sensitivity_and_a_waveguide_that_does_not_fit():
    """Two edge cases of the other branch: no sensitivity figure means no pad, and a horn driver
    whose lowest frequency is above the crossover has to move the crossover, not break it."""
    quiet = hl.response(hl.resolved(BASE.with_(cd=_cd(sens=0.0))))
    assert quiet["pad_db"] == 0.0 and np.all(np.isfinite(quiet["spl"]))
    stiff = hl.resolved(BASE.with_(cd=_cd(f_min=1200.0)))
    assert stiff.fx_used == pytest.approx(1200.0)
    assert hl.response(stiff)["fx"] == pytest.approx(1200.0)
    assert BASE.with_(fx=40.0).fx_used == st.FX_MIN
    assert BASE.with_(fx=40000.0).fx_used == st.FX_MAX


def test_the_typed_attenuation_and_a_horn_driver_of_no_sensitivity():
    """A pad the user typed is kept; a horn driver without a sensitivity figure needs no pad,
    and a difference larger than an L-pad can take is reported as it is."""
    assert hl.pad_db(BASE.with_(pad=6.0)) == pytest.approx(6.0)
    assert hl.pad_need(BASE.with_(cd=_cd(sens=0.0))) == 0.0
    loud = BASE.with_(cd=_cd(sens=200.0))
    assert hl.pad_need(loud) > st.PAD_MAX
    assert hl.pad_db(loud) == st.PAD_MAX


def test_the_pad_is_the_level_of_the_two_branches_in_the_band_they_share():
    """Not two figures out of two catalogues: the pad is what the midbass in its horn and the
    horn driver behind its waveguide measure at one metre, in the band around the crossover where
    the two branches have to stand at one level. A horn loses its gain towards the top of its
    band, so that level is not the level of its low end, and a waveguide is not flat where it is
    asked to start; both show in the pad."""
    des = hl.Design(MIDS[0], st.KNOWN_CD[0])
    lo, hi = hl.overlap(des)
    assert lo < hl.resolved(des).fx_used < hi
    assert hl.pad_need(des) == pytest.approx(hl.cd_sensitivity(des) - hl.mid_sensitivity(des))
    assert hl.mid_sensitivity(des, lo, hi) == pytest.approx(hl.mid_sensitivity(des))
    # the resonance of the diaphragm moves the level of the horn driver in the band the two
    # branches share, and the pad follows that level and not the number on the box, which is the
    # same for both of them
    low = hl.Design(MIDS[0], dataclasses.replace(st.KNOWN_CD[0], fs=500.0))
    assert low.cd.sens == st.KNOWN_CD[0].sens
    assert hl.pad_need(low) != pytest.approx(hl.pad_need(des), abs=0.5)
    # what it is all for: the two branches stand at one level where they cross
    for drv in MIDS:
        des = hl.Design(drv, st.KNOWN_CD[0])
        fx = hl.resolved(des).fx_used
        mid, cd = _branches(des, [fx])
        dB = 20.0 * math.log10(abs(mid[0]) / abs(cd[0]))
        assert abs(dB) < 3.0, f"{drv.name}: {dB:.1f} dB between the branches at {fx:.0f} Hz"


def test_both_wirings_and_every_count_come_out_sane():
    """Two midbasses in a horn are twice the cone and twice the mouth load; the network is built
    on the resistance of the group, so the counts and the wiring may not lose the curve."""
    for count in (1, 2, 4):
        for wiring in ("parallel", "series"):
            d = hl.resolved(BASE.with_(count=count, wiring=wiring, depth_max=1200.0))
            r = hl.response(d)
            assert np.all(np.isfinite(r["spl"]))
            assert np.min(np.abs(r["impedance"])) > 0.5


def test_the_baffle_shelf_is_only_there_when_the_box_stands_free():
    """A top on a floor gets the full step of its baffle for free; a top on a stand loses half
    of it below the step of its mouth, and the step comes from the width of that mouth."""
    f = hl.frequencies()
    d = hl.resolved(BASE)
    shelf = hl.baffle_shelf(d, f)
    assert abs(shelf[-1]) == pytest.approx(1.0, abs=0.02)
    assert abs(shelf[0]) == pytest.approx(0.5, abs=0.02)
    assert hl.baffle_step(d) > 0.0
    assert hl.baffle_width(d) == pytest.approx(math.sqrt(hl.rules(d)["sm"]) * 1000.0)
    dry = hl.mid_pressure(d, f)
    free = hl.mid_pressure(d.with_(free_space=True), f)
    band = (f >= 20.0) & (f <= 60.0)
    assert np.max(np.abs(np.abs(free[band]) / np.abs(dry[band]) - np.abs(shelf[band]))) < 1e-9


# ---------------------------------------------------------------------------
#  the box the horn lives in
# ---------------------------------------------------------------------------


def test_the_box_of_a_straight_horn_adds_up():
    """The horn of a top is not folded: the flare runs straight to the front and its four boards
    close the box. So the inner width is the mouth with its edges of wood (or the waveguide when
    that is wider, or the chamber of the motors when even those leave too little wood beside the
    magnets), the inner height is the mouth with the band of the waveguide above it - wide enough
    that the waveguide keeps the same edge of wood as the mouth - and the throat plate stands at
    the length of the horn."""
    cab = hl.cabinet(BASE)
    d = hl.resolved(BASE)
    s = hl._section(BASE)
    bw, bd, bh = cab["inner"]
    mouth, cw, ch = cab["mouth"], cab["cd_cutout"][0], cab["cd_cutout"][1]
    assert bw == pytest.approx(max(max(mouth, cw) + 2.0 * d.mouth_edge,
                                  s["part_w"] + 4.0 * d.thickness))
    assert bh == pytest.approx(mouth + d.mouth_edge + max(d.wg_band, ch + 2.0 * d.mouth_edge))
    assert cab["band"] >= ch + 2.0 * d.mouth_edge - 1e-9
    assert all(o == pytest.approx(i + 2.0 * d.thickness)
               for o, i in zip(cab["outer"], cab["inner"]))
    assert cab["plate_at"] == pytest.approx(cab["length"]) and cab["length"] <= bd
    assert cab["room"] >= d.driver.depth and cab["room"] * bw * bh >= (d.vtc + d.vrc) * 1e6
    assert [p["key"] for p in cab["panels"]] == ["front", "back", "plate", "horn_left",
                                                 "horn_right", "horn_bottom", "horn_top",
                                                 "part_left", "part_right", "part_top",
                                                 "part_back"]
    assert all(p["w"] > 0.0 and p["h"] > 0.0 for p in cab["panels"])
    for p in cab["panels"]:
        for hole in p["holes"]:
            half_w = 0.5 * hole.get("w", hole.get("d", 0.0))
            half_h = 0.5 * hole.get("h", hole.get("d", 0.0))
            assert half_w < hole["x"] < p["w"] - half_w
            assert half_h < hole["y"] < p["h"] - half_h
    assert hl.cabinet(BASE) is cab


def test_the_air_of_the_cabinet_is_the_horn_and_what_does_not_breathe():
    """The horn is the air that works, the rear chamber the air the cone breathes; the rest of the
    box stands beside them and does not. The three parts add up to the box, and the driver takes
    its own litres from the chamber."""
    cab, d = hl.cabinet(BASE), hl.resolved(BASE)
    air, bw, bd, bh = cab["air"], *cab["inner"]
    flare = sh.flare_volume(hl.horn_design(d), 0.0, d.length)
    assert air["flare"] == pytest.approx(flare)
    assert air["gross"] == pytest.approx(bw * bd * bh * 1e-6)
    assert air["chamber"] == pytest.approx(cab["partition"]["net"])
    assert air["target"] == pytest.approx(flare + d.vtc + d.vrc)
    assert air["net"] == pytest.approx(air["gross"] - sb.driver_displacement(d.driver))
    assert air["dead"] >= 0.0 and air["flare"] + air["chamber"] <= air["gross"]
    assert air["gross"] == pytest.approx(air["flare"] + air["chamber"] + air["dead"])


def test_the_rear_chamber_is_a_box_of_dead_air_the_midbass_stands_in():
    """The midbass no longer breathes into the whole room behind the throat plate: four boards
    close a tight chamber around it against the plate, the cabinet bottom is its floor and the
    plate is its front. The chamber holds at least the air the horn is tuned for, the curves are
    built on the air that is really there, and no board shares wood with another or with a wall."""
    des = hl.Design(MIDS[0], CD, depth_max=1400.0)
    cab, d = hl.cabinet(des), hl.resolved(des)
    rc = cab["partition"]
    assert rc["net"] > 0.0 and rc["net"] >= rc["tuned"] - 1e-9
    assert hl.horn_design(d).vrc == pytest.approx(rc["net"])
    items = {it["name"] for it in hl.design_panels(des)}
    assert set(hl.PARTITION_SIDES) <= items
    assert len(hl.cut_list(des)) == len(hl.design_panels(des))
    names = [it["name"] for it in hl.design_panels(des)]
    mans = hl.cabinet_manifolds(des)
    part = {n: m for n, m in zip(names, mans) if n in set(hl.PARTITION_SIDES)}
    rest = {n: m for n, m in zip(names, mans) if n not in set(hl.PARTITION_SIDES)}
    assert len(part) == len(hl.PARTITION_SIDES)
    for a, ma in part.items():
        for b, mb in rest.items():
            assert mf.Manifold.batch_boolean([ma, mb], mf.OpType.Intersect).volume() * 1e-3 < 1.0
    for _name, dummy in hl.driver_solids(des):
        for a, ma in part.items():
            assert mf.Manifold.batch_boolean([ma, dummy], mf.OpType.Intersect).volume() * 1e-3 \
                < 1.0, f"a driver stands in {a}"


def test_the_chamber_still_fits_at_the_smallest_mouth_margin():
    """Even with the smallest legal margin around the mouth and a row of drivers filling the
    front, the boards of the rear chamber stand clear of the side walls: the cabinet grows to give
    the chamber the width its own boards need."""
    for drv in MIDS:
        des = hl.Design(drv, CD, count=4, wiring="series", mouth_edge=hl.MOUTH_EDGE_MIN,
                        depth_max=1600.0)
        cab, s = hl.cabinet(des), hl._section(des)
        names = [it["name"] for it in hl.design_panels(des)]
        M = dict(zip(names, hl.cabinet_manifolds(des)))
        for side, wall in (("part_left", "left"), ("part_right", "right")):
            v = mf.Manifold.batch_boolean([M[side], M[wall]], mf.OpType.Intersect).volume() * 1e-3
            assert v < 1.0, f"{drv.name}: {side} stands in the {wall} wall"
        assert cab["inner"][0] >= s["part_w"] + 4.0 * cab["thickness"] - 1e-6


def test_the_midbass_is_wholly_inside_its_rear_chamber():
    """The chamber is sealed around the motor: the whole midbass dummy lies between its boards,
    `speaker_box.DRIVER_CLEAR` behind the magnet and `PARTITION_CLEAR` from the walls."""
    for count in (1, 2, 4):
        des = hl.Design(MIDS[2], CD, count=count, depth_max=1400.0)
        rc = hl.cabinet(des)["partition"]
        x0 = float(rc["center_x"]) - 0.5 * float(rc["w"])
        x1 = float(rc["center_x"]) + 0.5 * float(rc["w"])
        mid = [m for name, m in hl.driver_solids(des)
               if str(name).startswith(str(tr("Midbass")))]
        assert len(mid) == count
        for m in mid:
            v = np.array([[p[0], p[1], p[2]] for p in m.to_mesh().vert_properties], dtype=float)
            assert v[:, 0].min() > x0 and v[:, 0].max() < x1
            assert v[:, 2].max() < rc["z1"]         # the top board clears the frame
            assert v[:, 1].max() <= float(rc["y0"]) + float(rc["depth"]) + 1e-6


def test_the_chamber_is_the_rules_air_when_the_motor_leaves_room():
    """Ask for a chamber the motor fits into with room to spare and the box is built to the rules:
    what the midbass breathes is then the tuned litres, within a few per cent."""
    base = hl.resolved(hl.Design(MIDS[2], CD))
    for vrc in (30.0, 60.0):
        d = base.with_(vrc=vrc, alignment="manual")
        rc = hl._partition(d)
        assert rc["forced"] is False
        assert rc["net"] == pytest.approx(vrc, rel=0.05)
        assert hl.horn_design(d).vrc == pytest.approx(rc["net"], rel=1e-9)


def test_a_motor_wider_than_the_rules_makes_the_chamber_bigger_and_says_so():
    """A motor that does not fit the tuned litres gets a chamber as big as it needs - never
    smaller than the rules ask - and the dialog says the curves are those of the real air. The old
    warning about a room behind the plate that is too big is gone, because there is no such room."""
    for drv in MIDS:
        des = hl.Design(drv, CD)
        cab, d = hl.cabinet(des), hl.resolved(des)
        rc = cab["partition"]
        assert rc["net"] > rc["tuned"] + 1e-9, drv.name
        assert rc["depth"] >= float(d.driver.depth) + sb.DRIVER_CLEAR - 1e-9
        assert any("rear chamber" in w.lower() or "achterkamer" in w.lower()
                   for w in hl.warnings(des))
        assert not any("block part of it off" in w for w in hl.warnings(des))


def test_the_rear_chamber_is_a_row_of_the_summary():
    """The dialog table says how big the chamber really is and how much of the box does not
    breathe beside it."""
    rows = dict(hl.summary(BASE))
    cab = hl.cabinet(BASE)
    assert str(round(cab["partition"]["net"], 1)) in rows[str(tr("Rear chamber"))]
    assert str(round(cab["air"]["dead"], 1)) in rows[str(tr("Dead air"))]


def test_the_cabinet_says_what_does_not_fit():
    """A depth cap shallower than the quarter wave of the cutoff, and a motor wider than the room
    behind the throat plate: both are the kind of thing the user has to be told about."""
    shallow = BASE.with_(depth_max=200.0)
    cab = hl.cabinet(shallow)
    assert cab["length"] + cab["room"] <= cab["inner"][1]
    assert cab["length"] < hl.C_AIR * 1000.0 / (4.0 * hl.PIPE_FACTOR * hl.resolved(shallow).fc)
    assert any("shallow" in w for w in hl.warnings(shallow))
    fat = dataclasses.replace(MID, cutout=900.0, frame=960.0)
    narrow = BASE.with_(f_ctrl=4000.0)             # a small waveguide, so the front is the horn
    assert any("mm across" in w for w in hl.warnings(narrow.with_(driver=fat)))


def test_a_tiny_mouth_and_a_plain_woofer_still_come_out_as_a_box():
    """The dialog lets the user type what he likes and the box has to close anyway: the smallest
    mouth and the thinnest board, four drivers in series, and a midbass is not required for the
    geometry, only for the sound."""
    for des in (hl.Design(KNOWN[0], CD),
                BASE.with_(sm=1e-4, st=1e-6, thickness=1.0, mouth_edge=0.0, wg_band=10.0,
                           count=4, wiring="series")):
        cab = hl.cabinet(des)
        assert all(v > 0.0 for v in cab["outer"]) and cab["air"]["net"] > 0.0
        assert all(p["w"] > 0.0 and p["h"] > 0.0 for p in cab["panels"])
        assert np.all(np.isfinite(hl.response(hl.resolved(des))["spl"]))
        assert len(hl.summary(des)) > 10


def test_the_summary_is_a_table_that_is_ready_to_show():
    """What the dialog puts next to the drawing: numbers, not objects, and no `nan` hiding in a
    row because one figure of a driver was blank."""
    rows = hl.summary(BASE)
    assert len(rows) >= 12
    assert all(isinstance(a, str) and isinstance(b, str) and b.strip() for a, b in rows)
    text = " ".join(b for _, b in rows)
    assert "nan" not in text and "inf" not in text and "None" not in text
    cab = hl.cabinet(BASE)
    assert str(round(cab["outer"][0])) in text and str(round(cab["mouth"])) in text


@pytest.mark.parametrize("drv", MIDS, ids=[d.name for d in MIDS])
def test_the_delay_of_the_horn_driver_is_a_row_of_its_own(drv):
    """The row the user takes to the DSP: the horn driver stands in the front as far as its
    waveguide reaches and the table says how much time that misses of the alignment. Without
    alignment there is nothing to set and the row is gone."""
    cd = st.KNOWN_CD[0]
    d = hl.resolved(hl.Design(drv, cd))
    assert d.cd_delay_mm > 1.0
    rows = dict(hl.summary(d))
    delay = str(tr("Delay for the horn driver"))
    assert delay in rows
    assert str(round(d.cd_delay_mm)) in rows[delay]
    assert str(round(d.cd_delay_ms, 2)) in rows[delay]
    assert str(round(d.cd_depth_used)) in rows[str(tr("Offset"))]
    assert delay not in dict(hl.summary(d.with_(time_align=False)))


# ---------------------------------------------------------------------------
#  the panels, the saw and the 3D preview
# ---------------------------------------------------------------------------


def test_the_panels_of_the_top_are_the_walls_the_plate_the_flare_and_the_chamber():
    """Six walls of a rectangular box, the throat plate behind the horn, four boards for the flare
    and four for the rear chamber: each with the holes that are cut in it and the note the saw
    needs."""
    cab, d = hl.cabinet(BASE), hl.resolved(BASE)
    items = hl.design_panels(BASE)
    flare = [key for key, _off, _axis in hl.FLARE_SIDES]
    chamber = list(hl.PARTITION_SIDES)
    assert [it["name"] for it in items] == list(sb.PANELS) + ["plate"] + flare + chamber
    assert all(it["label"] and it["fits"] for it in items)
    assert all(it["panel"].thickness == cab["thickness"] for it in items)
    holes = {it["name"]: len(it["holes"]) for it in items}
    assert holes["front"] == 2 and holes["back"] == 1
    assert holes["plate"] == 2 + MID.bolts + (1 if cab["cd_hole"] > 0.0 else 0)
    assert all(holes[key] == 0 for key in list(sb.PANELS[:1]) + list(sb.PANELS[3:]) + flare
               + chamber)
    notes = {it["name"]: it["note"] for it in items}
    assert str(round(cab["mouth"])) in notes["front"]
    assert str(round(cab["cd_cutout"][0])) in notes["front"]
    assert str(round(cab["throat"])) in notes["plate"]
    assert str(round(d.driver.cutout)) in notes["plate"]
    if cab["cd_hole"] > 0.0:
        assert str(round(cab["cd_hole"])) in notes["plate"]
    assert str(round(d.terminal)) in notes["back"]
    assert all(str(round(cab["flare_lean"], 1)) in notes[key] for key in flare)
    assert not notes["bottom"] and not notes["left"]


def test_the_flare_boards_close_the_square_of_the_mouth_and_of_the_throat():
    """The four boards are the sides of a square pyramid: the edge of every board lies on an edge
    of the mouth square in the front and on the matching edge of the throat square at the plate,
    and the wood stands outside the line of the flare instead of eating into it."""
    cab = hl.cabinet(BASE)
    t, m, a = cab["thickness"], cab["mouth"], cab["throat"]
    cx, cz = cab["mouth_center"]
    length, slant = cab["length"], cab["flare_slant"]
    boards = {it["name"]: it["panel"] for it in hl.flare_boards(BASE, cab)}
    assert len(boards) == len(hl.FLARE_SIDES)
    for key, (ox, oz), axis in hl.FLARE_SIDES:
        panel = boards[key]
        axis = np.asarray(axis, dtype=float)
        wide = panel.placed(np.array([[0.0, -0.5 * m], [0.0, 0.5 * m]]))
        narrow = panel.placed(np.array([[slant, -0.5 * a], [slant, 0.5 * a]]))
        at_mouth = np.array([t + cx + ox * 0.5 * m, t, t + cz + oz * 0.5 * m], dtype=float)
        at_throat = np.array([t + cx + ox * 0.5 * a, t + length, t + cz + oz * 0.5 * a])
        assert np.allclose(wide, np.array([at_mouth - 0.5 * m * axis,
                                           at_mouth + 0.5 * m * axis]), atol=1e-6)
        assert np.allclose(narrow, np.array([at_throat - 0.5 * a * axis,
                                             at_throat + 0.5 * a * axis]), atol=1e-6)
        n = panel.matrix()[:3, 2]
        assert float(np.dot(n, [ox, 0.0, oz])) > 0.9           # the wood lies out in the open
        assert panel.points[:, 0].max() == pytest.approx(slant)


def test_the_cut_list_has_one_row_for_every_board():
    """Every board of the top is a row for the saw, and the size in that row is the size over the
    outline of the piece: the walls of the box, the plate, and the four trapezoids of the flare
    with their slanting length instead of the depth of the horn."""
    cab = hl.cabinet(BASE)
    items, rows = hl.design_panels(BASE), hl.cut_list(BASE)
    assert (len(rows) == len(items)
            == len(sb.PANELS) + 1 + len(hl.FLARE_SIDES) + len(hl.PARTITION_SIDES))
    assert all(r["qty"] == 1 and r["thickness"] == cab["thickness"] for r in rows)
    by = {it["name"]: r for it, r in zip(items, rows)}
    bw, bd, bh = cab["inner"]
    assert by["bottom"]["width"] >= bw and by["bottom"]["height"] >= bd
    assert by["front"]["width"] >= bw and by["front"]["height"] >= bh
    assert by["left"]["width"] >= bd and by["left"]["height"] >= bh
    assert by["plate"]["width"] >= bw and by["plate"]["height"] >= bh
    assert by["horn_left"]["width"] >= cab["flare_slant"]
    assert cab["mouth"] <= by["horn_left"]["height"] <= cab["mouth"] + 1.0
    assert by["horn_left"]["width"] > cab["length"]            # the board leans, so it is longer
    assert by["horn_bottom"]["width"] == by["horn_left"]["width"]
    assert by["bottom"]["width"] != by["horn_bottom"]["width"]
    assert all(r["name"] for r in rows)
    assert str(round(cab["cd_cutout"][1])) in by["front"]["note"]


def test_the_cut_list_text_is_a_table_of_those_rows():
    """A header and one line per board, in columns wide enough for the longest note."""
    rows = hl.cut_list(BASE)
    lines = hl.cut_list_text(BASE).splitlines()
    assert len(lines) == len(rows) + 1
    assert len(lines[0].split()) >= 5
    for line, row in zip(lines[1:], rows):
        assert row["name"] in line
        assert str(row["width"]) in line.split() or str(row["width"]) in line
        assert f'{row["thickness"]:g}' in line


def test_the_drawing_takes_the_holes_along_with_their_panel():
    """The mouth, the waveguide, the driver seat and the terminal plate all have to be cut, so
    they join their panel on the drawing and stay inside its outline."""
    dr = hl.cabinet_drawing(BASE, labels=False)
    cut = default_layer_names("cut")[0]
    items = {i + 1: it for i, it in enumerate(hl.design_panels(BASE))}
    per = {}
    for p in dr.paths:
        assert p.layer == cut
        per.setdefault(p.src, []).append(p)
    assert sorted(per) == sorted(items)
    for src, paths in per.items():
        outlines = [p for p in paths if p.filled]
        holes = [p for p in paths if not p.filled]
        assert len(outlines) == 1, f"panel {src} has no single outline"
        assert len(holes) == len(items[src]["holes"])
        lo = np.asarray(outlines[0].pts, dtype=float).min(axis=0)
        hi = np.asarray(outlines[0].pts, dtype=float).max(axis=0)
        for h in holes:
            q = np.asarray(h.pts, dtype=float)
            assert q[:, 0].min() >= lo[0] - 1e-6 and q[:, 0].max() <= hi[0] + 1e-6
            assert q[:, 1].min() >= lo[1] - 1e-6 and q[:, 1].max() <= hi[1] + 1e-6


def test_the_boards_of_the_top_are_valid_volumes_of_the_right_size():
    """What the 3D preview shows: the panels as solids, every hole clean through them. They fill
    the outside of the box, and only the corners of the flare share a little wood."""
    items, mans = hl.design_panels(BASE), hl.cabinet_manifolds(BASE)
    assert len(mans) == len(items)
    assert all(m.status().name == "NoError" and m.volume() > 0.0 for m in mans)
    total = sum(m.volume() for m in mans)
    whole = mf.Manifold.batch_boolean(mans, mf.OpType.Add)
    assert whole.volume() <= total + 1e-6
    assert total - whole.volume() < 0.05 * total
    v = np.array([[p[0], p[1], p[2]] for p in whole.to_mesh().vert_properties], dtype=float)
    assert np.allclose(v.max(axis=0) - v.min(axis=0), hl.cabinet(BASE)["outer"], atol=1e-6)


def test_a_hole_that_does_not_fit_its_panel_is_said_out_loud():
    """A hole that is wider than its panel is not quietly cut off the edge: the panel says it does
    not fit and the warnings name it. The seat of the midbass is never such a hole - the front
    grows until the motor has wood beside it - so this is the horn driver whose body is fatter
    than the throat plate it hangs through."""
    fat = dataclasses.replace(CD, body_d=900.0)
    d = BASE.with_(cd=fat)
    bad = [it["name"] for it in hl.design_panels(d) if not it["fits"]]
    assert "plate" in bad
    assert any("do not fit" in w for w in hl.warnings(d))
    assert len(hl.cut_list(d)) == len(hl.design_panels(d))
    wide = BASE.with_(driver=dataclasses.replace(MID, cutout=1200.0, frame=1260.0),
                      f_ctrl=4000.0)
    assert not [it["name"] for it in hl.design_panels(wide) if not it["fits"]]
    assert hl.cabinet(wide)["chamber_wide"] > 1.0


def test_an_extreme_top_still_comes_out_as_boards_and_volumes():
    """The dialog lets the user type what he likes: the thinnest board, no edge of wood around
    the mouth, no terminal plate, finger joints, four drivers, and a driver whose seat and depth
    are blank. None of that may lose a panel or break a volume."""
    blank = dataclasses.replace(MID, cutout=0.0, frame=0.0, depth=0.0, displacement=0.0)
    flare = len(hl.FLARE_SIDES) + len(hl.PARTITION_SIDES)
    for des in (BASE.with_(sm=1e-4, st=1e-6, thickness=1.0, mouth_edge=0.0, wg_band=10.0,
                           count=4, wiring="series", terminal=0.0, joints="fingers"),
                BASE.with_(joints="fingers"),
                BASE.with_(terminal=0.0, service_panel=False),
                hl.Design(blank, CD)):
        items = hl.design_panels(des)
        assert len(items) == len(sb.PANELS) + 1 + flare
        assert len(hl.cut_list(des)) == len(items)
        outlines = [p for p in hl.cabinet_drawing(des, labels=False).paths if p.filled]
        assert len(outlines) == len(items)
        for m in hl.cabinet_manifolds(des):
            assert m.status().name == "NoError" and m.volume() > 0.0
        assert any(str(n).startswith(str(tr("Midbass")))
                   for n, _m in hl.driver_solids(des))


def test_the_parts_are_named_for_the_midbass_and_not_for_a_woofer():
    """The crossover of the top is the one of `speaker_top`, but its low branch drives a midbass
    on a horn and the dialog has to say that."""
    rows, top = hl.elements(BASE), st.elements(hl.top_design(BASE))
    assert len(rows) == len(top)
    assert {r["branch"] for r in rows} == {str(tr("Midbass")), str(tr("Horn driver"))}
    assert str(tr("Woofer")) not in {r["branch"] for r in rows}
    assert [r["what"] for r in rows] == [r["what"] for r in top]


def test_the_dummies_of_the_preview_stay_inside_the_cabinet():
    """The midbass hangs on the back of the throat plate and fires through its seat into the flare,
    and the horn driver stands behind its waveguide in the front; neither may hang through a wall,
    because the preview is also how the user sees whether his cabinet is deep enough."""
    for des in (BASE, BASE.with_(count=2, depth_max=1200.0), BASE.with_(service_panel=False),
                BASE.with_(count=2, wiring="series")):
        outer = np.asarray(hl.cabinet(des)["outer"], dtype=float)
        solids = hl.driver_solids(des) + hl.mounted_solids(des)
        assert solids
        for name, m in solids:
            assert m.status().name == "NoError" and m.volume() > 0.0
            v = np.array([[p[0], p[1], p[2]] for p in m.to_mesh().vert_properties], dtype=float)
            assert np.all(v.min(axis=0) >= -1e-6), f"{name} sticks out of the cabinet"
            assert np.all(v.max(axis=0) <= outer + 1e-6), f"{name} sticks out of the cabinet"
        seat = dict(hl.driver_solids(des))
        key = next(k for k in seat if str(k).startswith(str(tr("Midbass"))))
        cab = hl.cabinet(des)
        front = cab["thickness"] + cab["length"]              # the front face of the throat plate
        v = np.array([[p[0], p[1], p[2]] for p in seat[key].to_mesh().vert_properties],
                     dtype=float)
        assert float(v[:, 1].min()) >= front - 1e-6   # the whole driver stands behind the plate
        assert float(v[:, 1].max()) > front           # and its magnet in the room behind it


@pytest.mark.parametrize("drv", MIDS, ids=[d.name for d in MIDS])
@pytest.mark.parametrize("count", (1, 2, 4))
def test_a_built_in_midbass_never_stands_in_the_wood_of_its_own_cabinet(drv, count):
    """The plate of a top is the reason the horn works: the midbass hangs on the back of it and
    fires through its seat into the flare, and the boards of the flare are trimmed off flush with
    the front face of that plate. So no dummy of a driver may eat into a panel of the cabinet it is
    mounted in, and the midbass has to lie whole behind the plate instead of in its own horn."""
    des = hl.Design(drv, CD, count=count, depth_max=1400.0)
    cab = hl.cabinet(des)
    items = hl.design_panels(des)
    boards = hl.cabinet_manifolds(des)
    assert len(boards) == len(items)
    drivers = hl.driver_solids(des)
    assert len(drivers) == count + 1
    for it, board in zip(items, boards):
        for name, dummy in drivers:
            got = mf.Manifold.batch_boolean([board, dummy], mf.OpType.Intersect)
            assert got.volume() * 1e-3 < 1.0, f"{name} stands in {it['name']}"
    front = cab["thickness"] + cab["length"]
    mid = [m for name, m in drivers if str(name).startswith(str(tr("Midbass")))]
    assert len(mid) == count
    for m in mid:
        v = np.array([[p[0], p[1], p[2]] for p in m.to_mesh().vert_properties], dtype=float)
        assert float(v[:, 1].min()) >= front - 1e-6, f"{drv.name} stands in its own horn"


def test_a_row_of_midbasses_makes_the_front_wider_instead_of_standing_through_it():
    """The midbasses of a top share one throat, so they stand in a row on the plate. As many of
    them as do not fit in the width of the mouth and the waveguide make that width bigger, the way
    a deeper horn makes the cabinet deeper."""
    one, four = hl.cabinet(BASE), hl.cabinet(BASE.with_(count=4, depth_max=1200.0))
    assert four["driver_centers"] != one["driver_centers"]
    assert len(four["driver_centers"]) == 4
    half = 0.5 * float(four["inner"][0])
    assert all(abs(cx - half) + 0.5 * sb._driver_od(MID) + sb.BAFFLE_MARGIN <= half
               for cx, _cz in four["driver_centers"])


def test_a_frame_wider_than_the_mouth_lifts_the_mouth_in_the_front():
    """The frame of the midbass on its plate hangs with the mouth it drives: a frame that is wider
    than the mouth lifts the mouth in the front instead of standing through the bottom panel."""
    fat = dataclasses.replace(MID, cutout=300.0, frame=340.0, bolt_circle=320.0, depth=140.0)
    des = hl.Design(fat, CD, depth_max=1200.0)
    cab, d = hl.cabinet(des), hl.resolved(des)
    mouth, centre = cab["mouth"], cab["mouth_center"][1]
    assert centre > d.mouth_edge + 0.5 * mouth, "the mouth was not lifted for the frame"
    assert centre - 0.5 * sb._driver_od(fat) >= sb.BAFFLE_MARGIN - 1e-9
    bottom = dict(zip([it["name"] for it in hl.design_panels(des)],
                      hl.cabinet_manifolds(des)))["bottom"]
    mid = [m for name, m in hl.driver_solids(des)
           if str(name).startswith(str(tr("Midbass")))]
    assert mid
    for m in mid:
        got = mf.Manifold.batch_boolean([bottom, m], mf.OpType.Intersect)
        assert got.volume() * 1e-3 < 1.0, "the frame stands in the bottom panel"


def test_the_plate_needs_a_hole_for_the_horn_driver_only_where_its_body_comes():
    """The body of the horn driver hangs through the throat plate on its way to the waveguide, and
    the plate is cut for it there. A horn deep enough to keep that body in front of the plate keeps
    the plate whole, and the note of the plate says which of the two it is."""
    here, there = (BASE.with_(f_ctrl=2000.0, length=length, depth_max=1200.0)
                   for length in (200.0, 400.0))
    short, long_ = hl.cabinet(here), hl.cabinet(there)
    assert short["cd_hole"] > 0.0 and long_["cd_hole"] == 0.0
    for cab, passage in ((short, 1), (long_, 0)):
        plate = next(p for p in cab["panels"] if p["key"] == "plate")
        assert len(plate["holes"]) == 2 + MID.bolts + passage
    passage = str(tr("horn driver passage Ø {d} mm")).split(" Ø")[0]
    here_note = next(it["note"] for it in hl.design_panels(here) if it["name"] == "plate")
    there_note = next(it["note"] for it in hl.design_panels(there) if it["name"] == "plate")
    assert str(round(short["cd_hole"])) in here_note and passage in here_note
    assert passage not in there_note


def test_the_printed_waveguide_of_the_top_is_the_one_of_the_top():
    """The horn around it changes the cabinet and nothing of the print: the pieces, their names
    and the refusal of a bed that is too small are those of `speaker_top`."""
    des = BASE.with_(f_ctrl=3000.0)
    bed = (600.0, 600.0, 400.0)
    mine, theirs = hl.waveguide_pieces(des, bed), st.waveguide_pieces(hl.top_design(des), bed)
    assert len(mine) == len(theirs) > 0
    assert [n for n, _m in mine] == [n for n, _m in theirs]
    assert all(m.volume() > 0.0 for _n, m in mine)
    with pytest.raises(ValueError):
        hl.waveguide_pieces(des, (60.0, 60.0, 20.0))       # a bed far too small for it


def test_built_design_is_the_design_the_cabinet_is_built_from():
    """The worksheet asks a module for the design as it is really built before it draws anything;
    here that is the alignment filled in, and the litres come from the same cabinet."""
    built, done = hl.built_design(BASE), hl.resolved(BASE)
    assert built.length == pytest.approx(done.length) and built.fc == pytest.approx(done.fc)
    assert built.offset_used == pytest.approx(done.offset_used)
    air = hl.air_volume(BASE)
    assert air == hl.cabinet(BASE)["air"] and air is not hl.cabinet(BASE)["air"]


def test_the_cut_list_of_the_chamber_has_the_boards_the_model_builds():
    # the saw gets the boards the 3D model puts in the cabinet: two walls as deep and as high as
    # the chamber, a top as wide and as deep, a back as wide and as high - not four of a size
    d = hl.Design(MID, CD)
    cab = hl.cabinet(d)
    listed = {p["key"]: sorted((round(p["w"], 3), round(p["h"], 3))) for p in cab["panels"]
              if p["key"] in hl.PARTITION_SIDES}
    for board in hl.partition_boards(d, cab):
        pts = board["panel"].points
        size = sorted((round(float(np.ptp(pts[:, 0])), 3), round(float(np.ptp(pts[:, 1])), 3)))
        assert listed[board["name"]] == size, board["name"]
    rc = cab["partition"]
    assert sorted(listed["part_back"]) == sorted((round(rc["w"], 3), round(rc["h"], 3)))
