"""Tests for the analytic directivity model of a speaker top."""

import math

import numpy as np
import pytest

from volura.speaker_directivity import (
    SOUND_SPEED, di, field, on_axis, piston, power, rect_piston, response,
)

MINUS_6_DB = 0.5                        # amplitude 0.5 is 6.02 dB down
HALF_POWER = 1.0 / math.sqrt(2.0)       # half the radiated power
FIRST_ZERO_J1 = 3.8317059702075125


def _j1(x):
    """J1 from its integral definition, independent of the model itself."""
    x = np.atleast_1d(np.asarray(x, dtype=float))
    steps = int(14 * float(np.abs(x).max(initial=0.0)) / math.pi) + 60
    if steps % 2:
        steps += 1
    t = np.linspace(0.0, math.pi, steps + 1)
    w = np.ones(steps + 1)
    w[1:-1:2] = 4.0
    w[2:-1:2] = 2.0
    w *= (math.pi / steps) / 3.0
    return (np.cos(x[:, None] * np.sin(t) - t) * w).sum(axis=1) / math.pi


def analytic_piston(ka_sin):
    """2 J1(x) / x, with J1 from the integral above."""
    x = np.atleast_1d(np.asarray(ka_sin, dtype=float))
    out = np.ones(x.shape, dtype=float)
    big = np.abs(x) > 1e-9
    out[big] = 2.0 * _j1(x[big]) / x[big]
    return out


def _edge(pattern, ka, level):
    """Angle where pattern(ka sin(theta)) first drops to `level` (or None)."""
    if abs(pattern(np.array([ka]))[0]) > level:
        return None                       # the beam edge is not inside 90 degrees
    lo, hi = 0.0, 90.0
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        if abs(pattern(np.array([ka * math.sin(math.radians(mid))]))[0]) > level:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _radius_for_ka(ka, freq=1000.0):
    return ka * SOUND_SPEED / (2.0 * math.pi * freq)


def _piston_source(ka, freq=1000.0, **kw):
    source = dict(kind="piston", radius=_radius_for_ka(ka, freq),
                  pressure=np.ones(1, dtype=complex))
    source.update(kw)
    return source


def test_piston_half_power_angle_matches_analytic():
    """At ka = 2 the half-power beam edge follows the analytic 2 J1 pattern."""
    got = _edge(piston, 2.0, HALF_POWER)
    want = _edge(analytic_piston, 2.0, HALF_POWER)
    assert got is not None and want is not None
    assert abs(got - want) < 0.5


@pytest.mark.parametrize("ka", [3.0, 6.0, 12.0])
def test_piston_minus_6_db_angle_matches_analytic(ka):
    """The -6 dB beam edge of the model equals the analytic 2 J1 value."""
    got = _edge(piston, ka, MINUS_6_DB)
    want = _edge(analytic_piston, ka, MINUS_6_DB)
    assert got is not None and want is not None
    assert abs(got - want) < 0.5


def test_piston_nulls_and_limits():
    assert piston(np.array([0.0]))[0] == pytest.approx(1.0)
    assert piston(np.array([-1.7]))[0] == pytest.approx(piston(np.array([1.7]))[0])
    lo, hi = 2.0, 6.0                      # the first zero of J1 sits in here
    assert piston(np.array([lo]))[0] > 0.0 > piston(np.array([hi]))[0]
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        if piston(np.array([mid]))[0] > 0.0:
            lo = mid
        else:
            hi = mid
    assert abs(0.5 * (lo + hi) - FIRST_ZERO_J1) < 1e-10
    # the model never gets louder than on axis, also not in the sidelobes
    assert np.max(np.abs(piston(np.linspace(0.0, 24.0, 24001)))) <= 1.0 + 1e-12


def test_rect_piston_is_the_product_of_two_sinc_patterns():
    assert rect_piston(np.array([0.0]), np.array([0.0]))[0] == pytest.approx(1.0)
    assert abs(rect_piston(np.array([2.0 * math.pi]), np.array([1.3]))[0]) < 1e-12
    w = np.array([1.0, 2.5, 4.7]) * math.pi
    h = np.array([0.5, 1.5, 3.1]) * math.pi
    got = rect_piston(w, h)
    want = (np.sin(w / 2.0) / (w / 2.0)) * (np.sin(h / 2.0) / (h / 2.0))
    assert np.allclose(got, want, atol=1e-12)


@pytest.mark.parametrize("freq", [800.0, 1000.0, 2000.0, 4000.0])
def test_two_in_phase_sources_null_where_the_paths_differ_half_a_wavelength(freq):
    """Two point sources d apart cancel at asin(c / (2 f d))."""
    d = 0.3
    sources = [dict(kind="point", z=-d / 2.0, pressure=np.ones(1, complex)),
               dict(kind="point", z=+d / 2.0, pressure=np.ones(1, complex))]
    angles = np.linspace(0.0, 70.0, 70001)
    mag = np.abs(field(sources, [freq], angles, plane="v"))[:, 0]
    want = math.degrees(math.asin(SOUND_SPEED / (2.0 * freq * d)))
    low = np.nonzero(mag < 1e-4 * mag[0])[0]
    assert low.size
    assert abs(angles[int(low[0])] - want) < 1.0


def test_out_of_phase_sources_cancel_on_axis():
    """A 180 degree crossover phase shows up as an on-axis null."""
    sources = [dict(kind="point", z=-0.15, pressure=np.ones(1, complex)),
               dict(kind="point", z=+0.15, pressure=-np.ones(1, complex))]
    assert np.abs(field(sources, [1000.0], [0.0], plane="v"))[0, 0] < 1e-12


def test_field_is_measured_relative_to_the_on_axis_path():
    """At 0 degrees the field is the plain sum of the branch pressures."""
    sources = [dict(kind="piston", radius=0.08, y=0.0, z=-0.2,
                    pressure=np.array([1.0 + 0.5j])),
               dict(kind="waveguide", w=0.09, h=0.05, coverage_h=90.0,
                    coverage_v=60.0, f_control=1800.0, y=0.02, z=0.19,
                    pressure=np.array([0.4 - 0.3j]))]
    got = field(sources, [1500.0], [0.0], distance=2.0)[0, 0]
    assert got == pytest.approx((1.4 + 0.2j) / 2.0, rel=1e-12)


def test_response_follows_the_path_of_every_source():
    freq = 1000.0
    k = 2.0 * math.pi * freq / SOUND_SPEED
    tall = [dict(kind="point", z=0.1, pressure=np.ones(1, complex))]
    p = response(tall, [freq], np.zeros(2), np.array([0.0, 0.5]))
    assert abs(abs(p[1, 0]) - 0.5) < 1e-12
    assert np.angle(p[1, 0] / p[0, 0]) == pytest.approx(k * 0.1 * 0.5, abs=1e-9)
    # the depth of a source never shows up on axis, only off axis
    deep = [dict(kind="point", y=0.05, pressure=np.ones(1, complex))]
    straight = response(deep, [freq], [0.0], [0.0])[0, 0]
    assert np.angle(straight) == pytest.approx(0.0, abs=1e-12)
    side = response(deep, [freq], [0.5], [0.0])[0, 0]
    assert np.angle(side / straight) == pytest.approx(
        k * 0.05 * (math.sqrt(0.75) - 1.0), abs=1e-9)


def test_a_symmetric_top_is_symmetric_in_the_horizontal_plane():
    sources = [dict(kind="piston", radius=0.14, z=-0.22,
                    pressure=np.exp(-1j * np.linspace(0.0, 4.0, 9))),
               dict(kind="waveguide", w=0.24, h=0.14, coverage_h=90.0,
                    coverage_v=50.0, f_control=1600.0, z=0.2,
                    pressure=np.linspace(1.0, 0.2, 9)),
               dict(kind="rect", w=0.08, h=0.12, x=-0.1,
                    pressure=np.full(9, 0.2 + 0.1j)),
               dict(kind="rect", w=0.08, h=0.12, x=0.1,
                    pressure=np.full(9, 0.2 + 0.1j))]
    freqs = np.logspace(2.0, 3.9, 9)
    angles = np.arange(-85.0, 86.0, 5.0)
    level = 20.0 * np.log10(np.maximum(np.abs(field(sources, freqs, angles)), 1e-12))
    left = level[:17]                      # -85 .. -5 degrees
    right = level[18:][::-1]               # +85 .. +5 degrees
    loud = right > right.max() - 60.0
    assert loud.sum() > 5
    assert np.max(np.abs(left[loud] - right[loud])) < 0.01


@pytest.mark.parametrize("ka,low,high", [(0.2, -0.3, 0.3), (5.0, 10.0, 14.0)])
def test_directivity_index_of_a_piston(ka, low, high):
    """A small piston at low ka is omnidirectional, a large one is beamed."""
    assert low < di([_piston_source(ka)], [1000.0])[0] < high


def test_a_piston_whose_cabinet_blocks_its_back_beams_three_db_more():
    """Far above the step of its front no direct wave is left behind the cabinet.

    The power of the mirrored infinite baffle is halved, so the index of the same piston
    in a front that stands free rises by the 3 dB that half is worth.
    """
    front = {"width": 1.0, "height": 1.2, "edge": 0.0, "z": 0.0}
    mirrored = di([_piston_source(5.0)], [1000.0])[0]
    baffled = di([_piston_source(5.0, front=front)], [1000.0])[0]
    assert baffled - mirrored == pytest.approx(3.0, abs=0.7)


@pytest.mark.parametrize("front", [None, {}, {"width": 0.6}, {"width": 0.0, "height": 0.0}])
def test_a_source_without_a_usable_front_still_sounds_behind_it(front):
    """No front, or a front of no size, blocks nothing: the mirrored baffle stays."""
    kw = {} if front is None else {"front": front}
    level = np.abs(field([_piston_source(5.0, **kw)], [1000.0], [0.0, 180.0]))[:, 0]
    assert level[1] > 0.5 * level[0]


def test_a_driver_outside_its_front_is_heard_at_the_nearest_edge():
    """A layout that puts a piston beside the panel must not stop the model working."""
    source = [dict(kind="piston", radius=0.1, x=0.9, z=0.7, pressure=np.ones(1, complex),
                   front={"width": 0.3, "height": 0.3, "edge": 0.0, "z": 0.0})]
    level = np.abs(field(source, [1000.0], [0.0, 90.0, 180.0]))[:, 0]
    assert np.isfinite(level).all()
    assert level[2] < 0.2 * level[0]          # the front still stands between the two


def test_without_a_signed_cosine_an_angle_is_read_in_front_of_the_baffle():
    """The old callers hand in sines only, and stay in the hemisphere in front."""
    sources = [_piston_source(5.0, front={"width": 1.0, "height": 1.2})]
    ang = math.radians(120.0)              # 120 degrees from the normal is behind the box
    sine = np.array([math.sin(ang)])
    cosine = np.array([abs(math.cos(ang))])
    front = response(sources, [1000.0], sine, np.zeros(1), 2.0, cosine)[0, 0]
    default = response(sources, [1000.0], sine, np.zeros(1))[0, 0]
    behind = response(sources, [1000.0], sine, np.zeros(1), 2.0, -cosine)[0, 0]
    assert default == pytest.approx(front, abs=1e-15)   # no cosine: the mirror of the front
    assert abs(behind) < 0.5 * abs(front)               # behind, the front screens the ray


def test_directivity_index_matches_the_spherical_average():
    """The coarse sphere of the model equals the analytic average of 2 J1."""
    for ka in (0.5, 2.0, 5.0, 10.0):
        mu = (np.arange(40001) + 0.5) / 40001.0 * 2.0 - 1.0
        p2 = analytic_piston(ka * np.sqrt(np.clip(1.0 - mu ** 2, 0.0, None))) ** 2
        want = -10.0 * np.log10(float(np.mean(p2)))
        got = di([_piston_source(ka)], [1000.0], steps=360)[0]
        assert abs(got - want) < 0.3


def test_power_follows_the_beaming_but_on_axis_does_not():
    freqs = [1000.0]
    wide = power([_piston_source(0.2)], freqs)[0]
    beamed = power([_piston_source(10.0)], freqs)[0]
    assert beamed < wide - 10.0
    assert abs(on_axis([_piston_source(10.0)], freqs)[0] - 0.5) < 1e-12


def test_field_needs_a_known_plane():
    with pytest.raises(ValueError):
        field([dict(kind="point")], [1000.0], [0.0], plane="x")


def test_field_rejects_a_pressure_of_the_wrong_length():
    with pytest.raises(ValueError):
        field([dict(kind="point", pressure=np.ones(3, complex))],
              [1000.0, 2000.0], [0.0])


def test_field_without_sources_is_silent():
    assert np.all(field([], [1000.0, 2000.0], [0.0, 30.0]) == 0.0)


ANGLES = np.arange(0.0, 90.0, 0.02)


def _waveguide(coverage_h, coverage_v, f_control, w=0.20, h=0.11):
    return dict(kind="waveguide", w=w, h=h, coverage_h=coverage_h,
                coverage_v=coverage_v, f_control=f_control,
                pressure=np.ones(1, dtype=complex))


def _edge6(mag):
    """Angle where a curve first drops 6 dB below its own on-axis value."""
    level = 20.0 * np.log10(np.maximum(mag / max(mag[0], 1e-12), 1e-12))
    under = np.nonzero(level < -6.0206)[0]
    return float(ANGLES[under[0]]) if under.size else None


def _edge6_h(source, freq):
    return _edge6(np.abs(field([source], [freq], ANGLES, plane="h"))[:, 0])


@pytest.mark.parametrize("coverage_h,coverage_v", [(90.0, 60.0), (60.0, 40.0),
                                                   (120.0, 90.0)])
def test_waveguide_is_constant_directivity_above_its_control_frequency(coverage_h,
                                                                       coverage_v):
    """Above the control frequency the -6 dB angle is the coverage angle."""
    guide = _waveguide(coverage_h, coverage_v, 1600.0)
    for freq in (6400.0, 16000.0):
        h = _edge6(np.abs(field([guide], [freq], ANGLES, plane="h"))[:, 0])
        v = _edge6(np.abs(field([guide], [freq], ANGLES, plane="v"))[:, 0])
        assert abs(h - coverage_h / 2.0) < 1.5
        assert abs(v - coverage_v / 2.0) < 1.5


def test_waveguide_rolls_in_below_its_control_frequency():
    """Below the control frequency the beam opens up towards the mouth."""
    guide = _waveguide(90.0, 60.0, 1600.0)
    mouth = dict(kind="rect", w=0.20, h=0.11, pressure=np.ones(1, complex))
    assert _edge6_h(guide, 400.0) is None             # barely directive at all
    wide = _edge6_h(guide, 800.0)
    settling = [_edge6_h(guide, f) for f in (1600.0, 3200.0, 6400.0)]
    assert wide > 1.5 * settling[0]                   # wide open below fc
    assert settling[0] < settling[1] < settling[2] < 45.1   # settles on the coverage
    slow = 20.0 * np.log10(np.abs(field([guide], [160.0], [0.0, 60.0]))[:, 0])
    like_mouth = 20.0 * np.log10(np.abs(field([mouth], [160.0], [0.0, 60.0]))[:, 0])
    assert abs((slow[1] - slow[0]) - (like_mouth[1] - like_mouth[0])) < 0.5


def test_waveguide_survives_missing_rules():
    """No coverage, no control frequency and a zero frequency must not break."""
    odds = [dict(kind="waveguide", pressure=np.ones(1, complex)),
            dict(kind="waveguide", coverage_h=90.0, coverage_v=60.0,
                 pressure=np.ones(1, complex)),
            dict(kind="waveguide", coverage_h=90.0, f_control=1600.0,
                 pressure=np.ones(1, complex)),
            dict(kind="waveguide", coverage_h=180.0, f_control=1600.0, w=0.2,
                 pressure=np.ones(1, complex))]
    for source in odds:
        mag = np.abs(field([source], [1000.0, 4000.0], [0.0, 30.0, 80.0]))
        assert np.all(np.isfinite(mag))
        assert np.all(mag <= mag[:, :1] + 1e-12)      # never louder than on axis
    quiet = field([odds[1]], [0.0], [0.0, 45.0])
    assert np.all(np.isfinite(quiet)) and np.all(np.abs(quiet) > 0.0)


def test_the_pressure_dies_with_the_distance():
    sources = [dict(kind="point", pressure=np.ones(1, complex))]
    near = np.abs(field(sources, [1000.0], [0.0], distance=2.0))[0, 0]
    far = np.abs(field(sources, [1000.0], [0.0], distance=8.0))[0, 0]
    assert near / far == pytest.approx(4.0, rel=1e-12)
