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

The last part is the floor: floor_bounce_db sums the direct wave with the copy the
floor under the cabinet sends back, and checks where that comb of notches lands.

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


def test_the_height_of_the_drivers_is_measured_from_the_bottom_edge_of_the_front():
    front = bs.for_box(SEALED)
    assert bs.driver_height_mm(front) == pytest.approx(0.5 * front["height"])
    low = dict(front, drivers=[(0.0, -0.4 * front["height"])])
    assert bs.driver_height_mm(low) == pytest.approx(0.1 * front["height"])
    two = dict(front, drivers=[(0.0, -0.4 * front["height"]), (0.0, 0.0)])
    assert bs.driver_height_mm(two) == pytest.approx(0.3 * front["height"])
    # a front without drivers is the middle of itself, and a top stands its woofer low
    assert bs.driver_height_mm(dict(front, drivers=[])) == pytest.approx(0.5 * front["height"])
    top = bs.for_top(TOP)
    assert 0.0 < bs.driver_height_mm(top) < 0.5 * top["height"]
    middle = 0.5 * top["height"] + top["drivers"][0][1]
    assert bs.driver_height_mm(top) == pytest.approx(middle)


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


def test_the_loss_a_front_takes_is_the_step_of_its_own_edges():
    """dB that a baffle step network has to put back: the plateau of the curve of a front minus
    the level far below its step.  The rule of thumb calls that 6 dB; a front whose step lies
    far under the band never takes it, and there is nothing to put back."""
    plain = {"width": W, "height": H, "drivers": [(0.0, 0.0)], "radius": A, "edge": 0.0}
    assert 5.5 <= bs.model_loss_db(plain) <= 7.0      # the 6 dB of the rule, ripple and all
    huge = {"width": 10000.0, "height": 10000.0, "drivers": [(0.0, 0.0)],
            "radius": A, "edge": 0.0}
    assert bs.model_loss_db(huge) == pytest.approx(0.0, abs=0.3)
    no_size = {"width": 0.0, "height": H, "drivers": [(0.0, 0.0)], "radius": A, "edge": 0.0}
    assert bs.model_loss_db(no_size) == 0.0
    nobody = {"width": W, "height": H, "drivers": [], "radius": A, "edge": 0.0}
    assert bs.model_loss_db(nobody) == 0.0            # nothing on the front, nothing taken
    # the front of a design, at the metre the sensitivity is quoted at
    assert 5.0 <= bs.model_loss_db(bs.for_box(SEALED), 1.0) <= 7.0


def test_a_point_source_and_a_front_without_a_driver_stay_easy():
    point = {"width": W, "height": H, "drivers": [(0.0, 0.0)], "radius": 0.0, "edge": 0.0}
    assert np.all(np.isfinite(bs.model_db(point, CURVE)))
    assert bs.model_step(point) > 0.0
    nobody = {"width": W, "height": H, "drivers": [], "radius": A, "edge": 0.0}
    assert np.all(bs.model_db(nobody, CURVE) == 0.0)


def test_the_floor_under_a_cabinet_leaves_a_comb_of_peaks_and_notches():
    """One reflection, off the floor the cabinet stands on: the image below that floor has an
    extra way to travel, and the notch of it lies where that way is half a wavelength."""
    hs, hl, dist = 1.0, 1.2, 5.0
    extra = math.hypot(dist, hl + hs) - math.hypot(dist, hl - hs)
    want = bs.C / (2.0 * extra)
    f = np.geomspace(20.0, 8000.0, 4000)
    db = bs.floor_bounce_db(hs, hl, dist, 0.0, f)
    inner = db[1:-1]
    notches = np.where((inner < db[:-2]) & (inner <= db[2:]))[0] + 1
    assert f[notches[0]] == pytest.approx(want, rel=0.03)
    assert f[notches[1]] == pytest.approx(3.0 * want, rel=0.03)
    # far below the first notch wave and image are in phase, so what is left is the 6 dB of a
    # half space, with the longer way of the image and its 1/r already on it
    lf = 20.0 * np.log10(1.0 + math.hypot(dist, hl - hs) / math.hypot(dist, hl + hs))
    assert db[0] == pytest.approx(lf, abs=0.1)
    # and that is exactly the half space of the models when the listener is far off
    far = bs.floor_bounce_db(hs, hl, 100.0, 0.0, [20.0])[0]
    assert far == pytest.approx(bs.HALF_SPACE_DB, abs=0.1)
    # a hard floor under a driver a metre up is a big effect, and it sits where the geometry
    # puts it
    assert _ripple(db, f, want, 8.0 * want) > 20.0


def test_a_floor_that_absorbs_smooths_the_comb_and_does_not_move_it():
    hs, hl, dist = 1.0, 1.2, 5.0
    want = bs.C / (2.0 * (math.hypot(dist, hl + hs) - math.hypot(dist, hl - hs)))
    f = np.geomspace(20.0, 8000.0, 4000)
    hard = bs.floor_bounce_db(hs, hl, dist, 0.0, f)
    soft = bs.floor_bounce_db(hs, hl, dist, 20.0, f)
    assert _ripple(soft, f, want, 8.0 * want) < 2.0
    assert _ripple(soft, f, want, 8.0 * want) < 0.1 * _ripple(hard, f, want, 8.0 * want)
    for db in (hard, soft):
        inner = db[1:-1]
        notches = np.where((inner < db[:-2]) & (inner <= db[2:]))[0] + 1
        assert f[notches[0]] == pytest.approx(want, rel=0.03)
    # and a floor that takes more than any floor takes leaves the direct wave on its own
    assert np.all(np.abs(bs.floor_bounce_db(hs, hl, dist, 200.0, [400.0])) < 1e-6)


def test_the_floor_bounce_of_odd_geometry_stays_easy():
    assert bs.floor_bounce_db(1.0, 1.0, 4.0, 3.0, []).size == 0
    # a driver that stands on the floor: the image travels exactly the way the wave does
    assert np.all(bs.floor_bounce_db(0.0, 1.0, 4.0, 0.0, [50.0, 500.0, 5000.0])
                  == pytest.approx(bs.HALF_SPACE_DB))
    assert np.all(np.isfinite(bs.floor_bounce_db(1.0, 1.0, 4.0, 3.0, [0.0, -5.0])))
    for hs, hl, dist in ((-1.0, 1.0, 4.0), (1.0, -1.0, 4.0), (1.0, 1.0, 0.0)):
        with pytest.raises(ValueError):
            bs.floor_bounce_db(hs, hl, dist, 3.0, [100.0])
    with pytest.raises(ValueError):
        bs.floor_bounce_db(1.0, 1.0, 4.0, -1.0, [100.0])


def test_behind_the_front_only_the_ring_of_edges_arrives():
    """What a listener behind the box hears is the ring without the direct wave: the same
    half pressure as the front far below its step, and almost nothing where the front is
    many wavelengths across."""
    w, h = 300.0, 400.0
    f = [50.0, 5000.0]
    front = bs.diffraction(w, h, 0.0, 0.0, A, f, 2.0, 0.0)
    back = bs.rear(w, h, 0.0, 0.0, A, f, 2.0, 180.0)
    assert back.shape == (2,) and np.all(np.isfinite(back))
    db = 20.0 * np.log10(np.abs(back) / np.abs(front))
    assert abs(db[0]) < 2.0
    assert db[1] < -15.0


def test_behind_the_front_the_ring_is_omnidirectional_under_its_step():
    """Far below the step the size of the box and the angle behind it do not matter."""
    for w, h, ang in ((300.0, 400.0, 180.0), (300.0, 400.0, 120.0), (900.0, 1200.0, 180.0),
                      (900.0, 1200.0, 95.0)):
        got = bs.rear(w, h, 0.0, 0.0, A, [40.0], 2.0, ang)
        assert abs(got)[0] == pytest.approx(0.5, abs=0.05)


def test_behind_the_front_the_ring_keeps_its_limits_and_its_guards():
    assert bs.rear(W, H, 0.0, 0.0, A, [0.0]) == pytest.approx(-0.5 + 0.0j)
    assert bs.rear(W, H, 0.0, 0.0, A, []).size == 0
    # a and 180 - a are the same point seen from the other side of the box
    got = bs.rear(W, H, 0.0, 0.0, A, [800.0], 2.0, [110.0, 160.0])
    want = bs.rear(W, H, 0.0, 0.0, A, [800.0], 2.0, [70.0, 20.0])
    assert got.shape == (2, 1)
    assert np.allclose(got, want)
    # an off-centre driver sounds different behind the box than one in the middle
    off = bs.rear(W, H, 90.0, 120.0, A, [800.0], 2.0, 180.0)
    mid = bs.rear(W, H, 0.0, 0.0, A, [800.0], 2.0, 180.0)
    assert abs(off[0] - mid[0]) > 1e-4
    # a column of angles, as a mesh of directions hands them over, is one row per angle
    assert bs.rear(W, H, 0.0, 0.0, A, [800.0], 2.0, np.array([[0.0], [180.0]])).shape == (2, 1)
    # a roundover cannot eat the front: more than half of it is that half
    wide = bs.rear(W, H, 0.0, 0.0, A, [800.0], 2.0, 180.0, edge_radius_mm=900.0)
    half = bs.rear(W, H, 0.0, 0.0, A, [800.0], 2.0, 180.0, edge_radius_mm=0.5 * H)
    assert wide == pytest.approx(half)
    with pytest.raises(ValueError):
        bs.rear(0.0, H, 0.0, 0.0, A, [100.0])
    with pytest.raises(ValueError):
        bs.rear(W, H, 1000.0, 0.0, A, [100.0])
    with pytest.raises(ValueError):
        bs.rear(W, H, 0.0, 0.0, -A, [100.0])
    with pytest.raises(ValueError):
        bs.rear(W, H, 0.0, 0.0, A, [-1.0])
    with pytest.raises(ValueError):
        bs.rear(W, H, 0.0, 0.0, A, [100.0], distance=0.0)
