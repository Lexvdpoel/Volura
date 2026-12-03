"""The baffle step and edge diffraction of a flat cabinet front.

``speaker_baffle`` models a piston in a rectangular front with the classic ring of
inverted edge sources. What matters here is that the model keeps the limits of the
step (half the pressure far below it, full pressure far above it), that the crossing
lands near the 115/W rule used elsewhere in the loudspeaker models, and that the ring
does what a cabinet edge does: more ripple when the driver is in the middle, less when
it is near a corner or when the edge is rounded over.

The other half is the geometry: for_box and for_top read the front, the place of the
drivers and the roundover out of the cabinet of a design, and model_step finds where
the curve of that front crosses -3 dB.

Run with:  python -m pytest tests/test_speaker_baffle.py
"""
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from volura import speaker_baffle as bs  # noqa: E402
from volura import speaker_box as sb  # noqa: E402
from volura import speaker_top as st  # noqa: E402
from volura.speaker_drivers import Driver  # noqa: E402

#: an 8" woofer with round numbers, in a sealed box of 35 litres, and the same woofer on a
#: printed waveguide: the designs whose fronts the module is asked to read
WOOFER = Driver(name="Test 8", brand="Tested", size_inch=8.0, fs=45.0, qts=0.5, qes=0.6,
                qms=4.0, vas=12.0, sd=230.0, xmax=3.5, re=6.0, le=0.4, pe=200.0, spl=0.0,
                cutout=183.0, frame=195.0, depth=95.0, bolts=4, bolt_circle=176.0, bolt_d=5.0)
CD = st.CompressionDriver(name="Test CD", brand="Tested", exit_mm=25.4, re=8.0, le=0.05,
                          fs=900.0, sens=92.0, f_min=1000.0, f_top=18000.0, power=40.0,
                          bolts=2, bolt_circle=76.0, body_d=120.0, depth=90.0)
SEALED = sb.Design(WOOFER, box="sealed", alignment="manual", vb=35.0)
TOP = st.Design(WOOFER, CD, box="sealed", alignment="manual", vb=35.0, qtc=0.7,
                filters=False, power=20.0)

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


def test_the_front_of_a_sealed_box_is_the_front_of_its_cabinet():
    cab = sb.cabinet(SEALED)
    front = bs.for_box(SEALED)
    assert front["width"] == pytest.approx(cab["outer"][0])
    assert front["height"] == pytest.approx(cab["outer"][2])
    assert front["height"] > cab["inner"][2]         # the walls belong to the front
    assert front["drivers"] == [(0.0, 0.0)]          # one driver, in the middle of the baffle
    assert front["edge"] == 0.0                      # part 1 keeps its edges square
    # the piston of a cone of 230 cm2
    assert front["radius"] == pytest.approx(math.sqrt(0.023 / math.pi) * 1000.0)


def test_a_cabinet_with_two_drivers_sees_both_of_them():
    front = bs.for_box(SEALED.with_(count=2))
    assert len(front["drivers"]) == 2
    assert all(abs(x) <= 0.5 * front["width"] and abs(y) <= 0.5 * front["height"]
               for x, y in front["drivers"])
    assert np.all(np.isfinite(bs.model_db(front, CURVE)))


def test_a_design_that_has_no_thiele_small_data_of_its_own_has_no_front():
    with pytest.raises(ValueError):
        bs.for_box(sb.Design(Driver(name="blank"), box="sealed"))


def test_a_top_takes_the_roundover_the_router_cuts():
    cab = st.cabinet(TOP)
    front = bs.for_top(TOP)
    assert front["width"] == pytest.approx(cab["outer"][0])
    assert front["height"] == pytest.approx(cab["outer"][2])
    assert front["edge"] == 0.0
    assert bs.for_top(TOP.with_(edge="round", edge_r=18.0))["edge"] == pytest.approx(18.0)
    # a chamfer is not the roundover of the model: there the front is taken square
    assert bs.for_top(TOP.with_(edge="chamfer", edge_r=18.0))["edge"] == 0.0
    # the woofer stands low on the front, with the mouth of the waveguide above it
    x, y = front["drivers"][0]
    assert x == pytest.approx(0.0)
    assert -0.5 * front["height"] < y < 0.0


def test_the_curve_of_a_cabinet_keeps_the_limits_of_the_step():
    front = bs.for_box(SEALED)
    f = np.geomspace(20.0, 8000.0, 300)
    db = bs.model_db(front, f)
    assert db[0] == pytest.approx(-6.0, abs=1.0)
    assert np.mean(db[f >= 3000.0]) == pytest.approx(0.0, abs=1.5)
    step = bs.model_step(front)
    rule = bs.step_frequency(front["width"], front["height"])
    assert rule * 0.5 <= step <= rule * 2.0


def test_a_front_that_never_gets_its_six_db_back_has_no_step():
    no_size = {"width": 0.0, "height": H, "drivers": [(0.0, 0.0)], "radius": A, "edge": 0.0}
    assert bs.model_step(no_size) == 0.0
    huge = {"width": 10000.0, "height": 10000.0, "drivers": [(0.0, 0.0)],
            "radius": A, "edge": 0.0}
    assert bs.model_step(huge) == 0.0                 # its edges are nowhere near the bass


def test_a_point_source_and_a_front_without_a_driver_stay_easy():
    point = {"width": W, "height": H, "drivers": [(0.0, 0.0)], "radius": 0.0, "edge": 0.0}
    assert np.all(np.isfinite(bs.model_db(point, CURVE)))
    assert bs.model_step(point) > 0.0
    nobody = {"width": W, "height": H, "drivers": [], "radius": A, "edge": 0.0}
    assert np.all(bs.model_db(nobody, CURVE) == 0.0)
