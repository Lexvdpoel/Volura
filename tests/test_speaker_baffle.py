"""The baffle step and edge diffraction of a flat cabinet front.

``speaker_baffle`` models a piston in a rectangular front with the classic ring of
inverted edge sources. What matters here is that the model keeps the limits of the
step (half the pressure far below it, full pressure far above it), that the crossing
lands near the 115/W rule used elsewhere in the loudspeaker models, and that the ring
does what a cabinet edge does: more ripple when the driver is in the middle, less when
it is near a corner or when the edge is rounded over.

Run with:  python -m pytest tests/test_speaker_baffle.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from volura import speaker_baffle as bs  # noqa: E402

#: a normal two-way front and a mid-bass piston, in mm
W, H = 300.0, 500.0
A = 30.0

#: the curve the UI asks for; 400 points is what must stay fast
CURVE = np.geomspace(20.0, 20000.0, 400)

#: with the tests spread over processes, the others share the processor; this keeps
#: the timing guard meaningful without making it fragile on a busy machine
SLACK = 2.0 if os.environ.get("PYTEST_XDIST_WORKER") else 1.0


def _ripple(db, f, lo, hi):
    """The peak-to-peak level, in dB, between lo and hi Hz."""
    m = (f >= lo) & (f <= hi)
    assert np.any(m), "no frequencies in this band"
    return float(np.max(db[m]) - np.min(db[m]))


def _first_crossing(db, f, level=-3.0):
    """The first frequency where the response crosses level, going up."""
    for i in range(len(f) - 1):
        if db[i] <= level < db[i + 1]:
            w = (level - db[i]) / (db[i + 1] - db[i])
            return float(np.exp(np.log(f[i]) + w * (np.log(f[i + 1]) - np.log(f[i]))))
    return None


def test_empty_and_zero_frequencies_stay_easy():
    assert bs.diffraction(W, H, 0.0, 0.0, A, []).size == 0

    zero = bs.diffraction(W, H, 0.0, 0.0, A, [0.0, 0.0])
    assert zero.shape == (2,)
    assert np.allclose(zero, 0.5 + 0.0j)

    assert np.all(np.isfinite(bs.effect_db(W, H, 0.0, 0.0, A, [0.0, 1.0])))


def test_step_frequency_uses_the_wider_side_of_the_front():
    assert bs.step_frequency(W, H) == pytest.approx(115.0 / 0.5)
    assert bs.step_frequency(H, W) == pytest.approx(115.0 / 0.5)
    assert bs.step_frequency(0.0, H) == 0.0
    assert bs.step_frequency(-1.0, H) == 0.0


def test_a_front_or_driver_that_does_not_exist_is_refused():
    with pytest.raises(ValueError):
        bs.diffraction(0.0, H, 0.0, 0.0, A, [100.0])
    with pytest.raises(ValueError):
        bs.diffraction(W, H, 1000.0, 0.0, A, [100.0])
    with pytest.raises(ValueError):
        bs.diffraction(W, H, 0.0, 0.0, -A, [100.0])
    with pytest.raises(ValueError):
        bs.diffraction(W, H, 0.0, 0.0, A, [100.0], edge_radius_mm=-1.0)
    with pytest.raises(ValueError):
        bs.diffraction(W, H, 0.0, 0.0, A, [-1.0])
    with pytest.raises(ValueError):
        bs.diffraction(W, H, 0.0, 0.0, A, [np.nan])
    with pytest.raises(ValueError):
        bs.diffraction(W, H, 0.0, 0.0, A, [100.0], distance=0.0)


def test_a_huge_front_is_an_infinite_baffle_over_the_bass_band():
    f = np.geomspace(50.0, 5000.0, 400)
    db = bs.effect_db(10000.0, 10000.0, 0.0, 0.0, A, f)
    # at 2 m the edges 5 m away still come back at a fifth of the level: under a dB
    assert np.max(np.abs(db)) < 1.0


def test_a_normal_front_loses_six_db_below_the_step_and_nothing_above_it():
    db = bs.effect_db(W, H, 0.0, 0.0, A, CURVE)

    f20 = db[int(np.argmin(np.abs(CURVE - 20.0)))]
    assert f20 == pytest.approx(-6.0, abs=1.0)

    above = (CURVE >= 3000.0) & (CURVE <= 10000.0)
    assert np.mean(db[above]) == pytest.approx(0.0, abs=1.5)

    f3 = _first_crossing(db, CURVE)
    assert f3 is not None
    # the 115/W rule of thumb and the ring of the real front agree within an octave
    ratio = bs.step_frequency(W, H) / f3
    assert 0.5 <= ratio <= 2.0


def _circle_f3(radius_m):
    """-3 dB point of 1 - 0.5 exp(-jkr), the centred driver on a round front: cos(kr) = 3/4."""
    return np.arccos(0.75) * bs.C / (2.0 * np.pi * radius_m)


@pytest.mark.parametrize("side", [300.0, 600.0, 1000.0])
def test_a_centred_square_steps_between_its_inscribed_and_its_outer_circle(side):
    """Independent of the ring sum: a round front of radius r has its edge at one delay and its
    -3 dB point in closed form; a square lies between the circle through its edges and the one
    through its corners."""
    f = np.geomspace(10.0, 2000.0, 800)
    f3 = _first_crossing(bs.effect_db(side, side, 0.0, 0.0, 0.0, f), f)
    r = side / 2000.0
    assert _circle_f3(r * np.sqrt(2.0)) * 0.95 <= f3 <= _circle_f3(r) * 1.05


def test_a_centred_driver_makes_the_ripple_bigger_than_one_near_a_corner():
    centred = _ripple(bs.effect_db(W, H, 0.0, 0.0, A, CURVE), CURVE, 200.0, 5000.0)
    corner = _ripple(bs.effect_db(W, H, 100.0, 120.0, A, CURVE), CURVE, 200.0, 5000.0)
    assert centred > corner


def test_a_roundover_softens_the_ripple_without_breaking_an_absurd_one():
    plain = _ripple(bs.effect_db(W, H, 0.0, 0.0, A, CURVE, edge_radius_mm=0.0),
                    CURVE, 200.0, 5000.0)
    rounded = _ripple(bs.effect_db(W, H, 0.0, 0.0, A, CURVE, edge_radius_mm=50.0),
                      CURVE, 200.0, 5000.0)
    assert rounded < plain

    absurd = bs.effect_db(W, H, 0.0, 0.0, A, CURVE, edge_radius_mm=500.0)
    assert np.all(np.isfinite(absurd))
    assert _ripple(absurd, CURVE, 200.0, 5000.0) <= rounded + 0.5


def test_a_grazing_listener_does_not_divide_by_the_piston_directivity():
    f = np.geomspace(20.0, 20000.0, 120)
    e = bs.diffraction(W, H, 0.0, 0.0, A, f, angle_deg=90.0)
    assert np.all(np.isfinite(e))
    db = 20.0 * np.log10(np.maximum(np.abs(e), 1e-12))
    # beside the front the low end still comes to the -6 dB of the axis
    assert db[0] == pytest.approx(-6.0, abs=1.0)
    assert db[-1] == pytest.approx(0.0, abs=1.0)
    assert _ripple(db, f, 200.0, 5000.0) < 4.0  # beside the front the edges are not all equal


def test_400_frequencies_on_a_normal_front_are_fast():
    bs.diffraction(W, H, 0.0, 0.0, A, CURVE)  # warm the caches and the imports
    t0 = time.perf_counter()
    bs.diffraction(W, H, 0.0, 0.0, A, CURVE)
    dt = time.perf_counter() - t0
    assert dt < 0.05 * SLACK, f"400 frequencies took {dt * 1000.0:.1f} ms"
