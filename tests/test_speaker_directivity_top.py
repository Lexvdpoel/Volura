"""The sources of a finished top: where they sit, how loud they are and how they sound.

``top_sources`` takes a ``speaker_top.Design`` and hands the directivity model of
``speaker_directivity`` what it needs: the mouth of the printed waveguide and a piston per
woofer, at their places on the baffle and with the complex pressure of their own branch.
As in ``test_speaker_top`` nothing here trusts the module with its own arithmetic: the
on-axis field is compared with the curve ``speaker_top`` draws, the coverage of the guide
with the angles of the design and the tilt of the lobe with the two-source rule of the
textbooks.

Run with:  python -m pytest tests/test_speaker_directivity.py
"""
import math
from dataclasses import replace

import numpy as np
import pytest

from volura import speaker_directivity as sd
from volura import speaker_top as st
from volura.speaker_drivers import Driver

#: the same round numbers as in ``test_speaker_top``
DRV = Driver(name="Test 8", brand="Tested", size_inch=8.0, fs=45.0, qts=0.5, qes=0.6, qms=4.0,
             vas=12.0, sd=230.0, xmax=3.5, re=6.0, le=0.4, pe=200.0, spl=0.0,
             cutout=183.0, frame=195.0, depth=95.0, bolts=4, bolt_circle=176.0, bolt_d=5.0)
CD = st.CompressionDriver(name="Test CD", brand="Tested", exit_mm=25.4, re=8.0, le=0.05,
                          fs=900.0, sens=92.0, f_min=1000.0, f_top=18000.0, power=40.0,
                          bolts=2, bolt_circle=76.0, body_d=120.0, depth=90.0)
BASE = st.Design(DRV, CD, box="sealed", alignment="manual", vb=35.0, qtc=0.7,
                 filters=False, power=20.0)

#: designs whose on-axis field has to be the curve of the top itself, over the band
DESIGNS = {"sealed": BASE, "lr2": BASE.with_(order="LR2"), "two woofers": BASE.with_(count=2),
           "free": BASE.with_(free_space=True), "recessed": BASE.with_(recess=14.0),
           "vented": BASE.with_(box="vented", fb=50.0, filters=True),
           "narrow": BASE.with_(th_h=40.0, th_v=40.0, length=st.LENGTH_MIN, fx=500.0),
           "wide": BASE.with_(th_h=140.0, th_v=100.0),
           "quiet horn": BASE.with_(cd=replace(CD, sens=0.0))}


def spl_of(sources, freqs, angles, plane="v", distance=1.0):
    """dB SPL of the field; `speaker_top` quotes its curves against the same pascal."""
    p = np.abs(sd.field(sources, freqs, angles, plane, distance))
    return 20.0 * np.log10(np.maximum(p, 1e-30) / st.P_REF)


def on_axis_spl(design, freqs):
    """the curve of the top as `speaker_top` itself works it out, at one volt"""
    return st.response(design, freqs, volts=1.0)["spl"]


# ------------------------------------------------------------------ the sources

def test_the_sources_are_the_cabinet_and_the_two_branches():
    f = [1000.0]
    src = sd.top_sources(BASE, f)
    wg = st.waveguide(BASE)
    assert len(src) == 2
    guide, woofer = src
    assert guide["kind"] == "waveguide"
    assert guide["w"] == pytest.approx(wg["mouth_w"] / 1000.0)
    assert guide["h"] == pytest.approx(wg["mouth_h"] / 1000.0)
    assert guide["coverage_h"] == BASE.th_h
    assert guide["coverage_v"] == BASE.th_v
    assert guide["f_control"] == pytest.approx(BASE.f_ctrl_used)
    assert guide["z"] == 0.0                       # the delay of the driver is in its pressure
    assert woofer["kind"] == "piston"
    assert woofer["radius"] == pytest.approx(math.sqrt(DRV.sd * 1e-4 / math.pi))
    assert woofer["z"] < -0.2                      # the woofer sits below the mouth
    assert abs(woofer["x"]) < 1e-9                 # and in the middle of the front


@pytest.mark.parametrize("count", [1, 2, 4])
def test_every_woofer_of_the_box_is_a_source_of_its_own(count):
    d = BASE.with_(count=count)
    src = sd.top_sources(d, [1000.0])
    assert len(src) == count + 1
    assert all(s["kind"] == "piston" for s in src[1:])
    # the group pressure is shared, so one volt still gives one volt on axis
    assert sum(s["pressure"][0] for s in src[1:]) == pytest.approx(
        st.woofer_pressure(d, [1000.0]) * st.network([1000.0], st.clamp(d))["h_lp"][0])


def test_the_recess_of_the_front_pushes_the_woofer_back():
    front = sd.top_sources(BASE, [1000.0])[1]["y"]
    sunk = sd.top_sources(BASE.with_(recess=20.0), [1000.0])[1]["y"]
    assert front == pytest.approx(0.0)
    assert sunk == pytest.approx(-0.02)


def test_a_top_of_no_volts_is_silent():
    src = sd.top_sources(BASE, [1000.0], volts=0.0)
    assert np.all(np.abs(sd.field(src, [1000.0], [-40.0, 0.0, 40.0])) == 0.0)
    assert sd.lobe_tilt(BASE, freq=1000.0, sources=src) == 0.0


def test_the_waveguide_source_carries_its_mouth_roll():
    for r, want in ((0.0, 0.0), (12.5, 0.0125), (st.WG_ROLL_MAX, st.WG_ROLL_MAX / 1000.0)):
        guide = sd.top_sources(BASE.with_(wg_roll=r), [1000.0])[0]
        assert guide.get("roll", 0.0) == pytest.approx(want)


def test_the_roll_of_the_mouth_softens_the_ring_behind_the_front():
    src = {"kind": "point", "radius": 0.02, "x": 0.0, "z": 0.0,
           "front": {"width": 0.30, "height": 0.40, "z": 0.0, "edge": 0.0}}
    f = [6000.0, 12000.0]
    plain = np.abs(sd._ring_behind(src, f, 1.0, [180.0]))
    rolled = np.abs(sd._ring_behind(dict(src, roll=0.020), f, 1.0, [180.0]))
    assert np.all(np.isfinite(plain)) and np.all(np.isfinite(rolled))
    assert np.all(rolled < plain)


# ------------------------------------------------------------------- the curves

@pytest.mark.parametrize("grid", ["third octave", "sixty one points"])
@pytest.mark.parametrize("name", sorted(DESIGNS))
def test_the_on_axis_field_is_the_curve_of_the_top(name, grid):
    """Straight ahead the model is the response of `speaker_top`, not an estimate."""
    d = DESIGNS[name]
    f = st.frequencies() if grid == "third octave" else np.logspace(2.0, 4.0, 61)
    src = sd.top_sources(d, f)
    got = spl_of(src, f, [0.0], "v", d.distance_used)[0]
    want = on_axis_spl(d, f)
    band = (f >= 100.0) & (f <= 10000.0)
    assert np.max(np.abs(got[band] - want[band])) < 0.5
    assert np.all(np.isfinite(got[band]))


def test_the_top_is_symmetric_left_and_right():
    f = np.logspace(2.0, 4.0, 41)
    level = spl_of(sd.top_sources(BASE, f), f, [-60.0, -20.0, 20.0, 60.0], "h",
                   BASE.distance_used)
    assert np.all(np.isfinite(level))
    assert np.max(np.abs(level[0] - level[3])) < 1e-9      # -60 sounds as +60
    assert np.max(np.abs(level[1] - level[2])) < 1e-9      # and -20 as +20


def test_the_mouth_holds_its_coverage_above_the_pattern_frequency():
    """At 8 kHz the -6 dB angle of the top is half the coverage of its guide."""
    ang = np.arange(0.0, 89.0, 0.02)
    f = [8000.0]
    for plane, coverage in (("h", BASE.th_h), ("v", BASE.th_v)):
        level = spl_of(sd.top_sources(BASE, f), f, ang, plane)[:, 0]
        under = np.nonzero(level < level[0] - 6.0206)[0]
        assert under.size, "the beam never closes"
        assert abs(ang[int(under[0])] - coverage / 2.0) < 1.5


def _ripple(db, freqs):
    """dB between the highest and lowest point round a slow trend of the curve."""
    trend = np.polyval(np.polyfit(np.log10(freqs), np.asarray(db, dtype=float), 2),
                       np.log10(freqs))
    dev = np.asarray(db, dtype=float) - trend
    return float(np.max(dev) - np.min(dev))


def test_a_rolled_mouth_calms_the_roughness_of_the_high_notes():
    """The wall that lies flat on the front moves the mouth's own reflection to its last few
    millimetres, which the Webster chain of `speaker_horn` weighs as a sharper end: the curve
    of the top stays smooth, and what the roll really calms is the ring behind the front
    (`test_the_roll_of_the_mouth_softens_the_ring_behind_the_front`).
    """
    f = np.logspace(np.log10(1000.0), np.log10(8000.0), 201)
    plain, rolled = BASE.with_(wg_roll=0.0), BASE.with_(wg_roll=20.0)

    def on_axis(d):
        level = spl_of(sd.top_sources(d, f), f, [0.0], "h", d.distance_used)[0]
        return _ripple(level, f)

    plain_on = on_axis(plain)
    for r in (1.0, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 50.0):
        rolled_on = on_axis(BASE.with_(wg_roll=r))
        assert rolled_on <= plain_on + 0.7, f"a roll of {r} mm roughens the curve too much"

    ang = np.arange(0.0, 89.0, 1.0)
    for d in (plain, rolled):
        level = spl_of(sd.top_sources(d, [8000.0]), [8000.0], ang, "h")[:, 0]
        under = np.nonzero(level < level[0] - 6.0206)[0]
        assert under.size, "the beam never closes"
        assert abs(ang[int(under[0])] - d.th_h / 2.0) < 1.5


def test_the_front_of_the_box_blocks_the_direct_wave_behind_it():
    """Behind the cabinet only what diffracts over the edges of the front arrives."""
    f = [5000.0]
    level = spl_of(sd.top_sources(BASE, f), f, [0.0, 180.0], "h")
    assert np.isfinite(level).all()
    assert level[0, 0] - level[1, 0] >= 15.0


def test_far_below_the_baffle_step_the_box_sounds_the_same_way_everywhere():
    """A wavelength far longer than the front knows nothing about a baffle."""
    f = [50.0]
    level = spl_of(sd.top_sources(BASE, f), f, [0.0, 180.0], "h")
    assert abs(level[0, 0] - level[1, 0]) <= 3.0


@pytest.mark.parametrize("name", ["sealed", "two woofers", "recessed", "narrow", "free"])
def test_every_top_is_open_behind_at_the_low_end_and_screened_at_the_high(name):
    """The screen of the front is there for every top, but a small box lets waves past it.

    The top of ``narrow`` is only a quarter of a metre across, so at 5 kHz the wave finds
    its way round the edges far easier than over a front three times as tall - which is
    why the check below is a floor and not one number for all of them.
    """
    f = [50.0, 5000.0]
    level = spl_of(sd.top_sources(DESIGNS[name], f), f, [0.0, 180.0], "h")
    back = level[1] - level[0]
    assert np.isfinite(back).all()
    assert back[0] > -3.0        # far below the step: behind the box as loud as in front
    assert back[1] < -15.0       # far above it: the front stands between the two


def test_the_low_octaves_stay_wide_and_the_high_ones_narrow():
    """A wavelength across the baffle does not know what a beam is."""
    ang = np.arange(0.0, 85.0, 0.1)
    at_60 = int(np.argmin(np.abs(ang - 60.0)))
    low = spl_of(sd.top_sources(BASE, [200.0]), [200.0], ang, "v")[:, 0]
    high = spl_of(sd.top_sources(BASE, [8000.0]), [8000.0], ang, "v")[:, 0]
    assert low[at_60] - low[0] > -1.5              # barely more than a point source
    assert high[at_60] - high[0] < -8.0            # a real beam where the guide sounds


def test_the_beam_narrows_the_power_below_the_curve():
    """A beamed octave radiates less power than the curve straight ahead suggests."""
    f = [200.0, 8000.0]
    src = sd.top_sources(BASE, f)
    on = 20.0 * np.log10(np.abs(sd.on_axis(src, f, BASE.distance_used)) / st.P_REF)
    pw = sd.power(src, f, BASE.distance_used)
    assert (on - pw)[1] > (on - pw)[0] + 6.0
    assert np.all(np.isfinite(pw))


def test_the_directivity_index_of_the_top_rises_with_the_frequency():
    f = np.array([200.0, 1000.0, 4000.0, 8000.0])
    src = sd.top_sources(BASE, f)
    got = sd.di(src, f, BASE.distance_used)
    assert np.all(np.isfinite(got))
    # 200 Hz lies above the step of this front (``st.baffle_step`` gives ~115 Hz), so the
    # back of the box already hears less than the front - but a box of that height is
    # nowhere near beamed yet
    assert 1.0 < got[0] < 3.0
    assert got[3] > 5.0                            # and a real beam at the top of the band
    assert got[2] < got[3] + 4.0                   # constant directivity keeps it level


def _beamwidth(src, freq, plane):
    """The width of the lobe of one frequency, between its -6 dB edges."""
    angles = np.linspace(-89.0, 89.0, 713)
    level = 20.0 * np.log10(np.maximum(np.abs(sd.field(src, [freq], angles, plane,
                                                       BASE.distance_used))[:, 0], 1e-12))
    top = float(level.max())
    i = int(np.argmax(level))

    def edge(step):
        j = i
        while 0 <= j + step < angles.size:
            j += step
            if level[j] <= top - 6.0:
                back = j - step
                part = (top - 6.0 - level[back]) / (level[j] - level[back])
                return abs(angles[back] + part * (angles[j] - angles[back]))
        return abs(angles[i])

    return edge(1) + edge(-1)


def test_the_directivity_index_of_the_top_is_the_solid_angle_of_its_beam():
    """Molloy: the index of a lobe is the inverse of the solid angle it covers."""
    freq = 10000.0
    src = sd.top_sources(BASE, [freq])
    sin_h = math.sin(math.radians(_beamwidth(src, freq, "h") / 2.0))
    sin_v = math.sin(math.radians(_beamwidth(src, freq, "v") / 2.0))
    want = 10.0 * math.log10(180.0 / math.degrees(math.asin(min(1.0, sin_h * sin_v))))
    assert sd.di(src, [freq], BASE.distance_used)[0] == pytest.approx(want, abs=2.0)


# -------------------------------------------------------------------- the tilt

def test_the_lobe_of_a_single_source_points_straight_ahead():
    sole = [dict(kind="piston", radius=0.12, z=-0.3, pressure=np.array([0.7 + 0.4j]))]
    assert sd.lobe_tilt(None, 1000.0, sole) == 0.0


def test_the_lobe_leans_towards_the_branch_that_is_delayed():
    """Two centres d apart with one delayed by D sound loudest at asin(D / d)."""
    d, delay = 0.343, 0.1
    k = 2.0 * math.pi * 1000.0 / sd.SOUND_SPEED
    sources = [dict(kind="point", z=0.0, pressure=np.array([np.exp(-1j * k * delay)])),
               dict(kind="point", z=-d, pressure=np.ones(1, complex))]
    want = math.degrees(math.asin(delay / d))
    assert abs(sd.lobe_tilt(None, 1000.0, sources) - want) < 0.1


def test_the_offset_of_the_horn_driver_turns_the_lobe_up():
    """The driver behind the baffle makes the listening axis lean to the top."""
    spacing = abs(sd.top_sources(BASE, [BASE.fx_used])[1]["z"])
    plain = sd.lobe_tilt(BASE)
    offset = sd.lobe_tilt(BASE.with_(cd_offset=30.0))
    assert offset > plain
    shift = math.degrees(math.asin(math.sin(math.radians(plain)) + 0.030 / spacing))
    assert abs(offset - shift) < 1.5


def test_a_top_that_barely_sounds_through_its_horn_points_straight_ahead():
    assert abs(sd.lobe_tilt(DESIGNS["quiet horn"])) < 0.5


def test_lobe_tilt_survives_a_top_without_anything_to_sum():
    assert sd.lobe_tilt(None) == 0.0
    assert sd.lobe_tilt(None, 1000.0, []) == 0.0
    assert sd.lobe_tilt(BASE, freq=1000.0, sources=[]) == 0.0
    assert sd.lobe_tilt(BASE, freq=1000.0, sources=[dict(kind="point", pressure=0.0 + 0.0j)]) == 0.0


def test_lobe_tilt_of_a_top_without_a_band_is_straight_ahead():
    assert sd.lobe_tilt(BASE, limit=0.0) == 0.0
    assert sd.lobe_tilt(BASE, limit=-40.0) == pytest.approx(sd.lobe_tilt(BASE, limit=40.0))


def test_the_sources_follow_the_band_they_are_asked_for():
    assert [len(s["pressure"]) for s in sd.top_sources(BASE)] == [241, 241]
    empty = sd.top_sources(BASE, [])
    assert [len(s["pressure"]) for s in empty] == [0, 0]
    assert sd.field(empty, [], [0.0, 30.0]).shape == (2, 0)
    for f in (0.0, 20.0):                       # below the band speaker_top still answers
        level = np.abs(sd.field(sd.top_sources(BASE, [f]), [f], [0.0, 60.0]))
        assert np.all(np.isfinite(level))
