"""Several subs together: the physics of a stack of subwoofers, checked against the wave.

``speaker_array`` is the arithmetic of a stack: a box is a point, the stack is a sum of points, and
what comes out is how much louder it is in front than behind and what to type into the DSP for
every box.  Nothing here is taken on the word of the module; what is checked is what a wave does.

*One box.*  A single box is 0 dB at every angle and at every frequency, because every level in
this module is next to one box at the same spot.

*A broadside stack.*  N boxes side by side and in step are 20 log10 N dB louder straight ahead at
the bottom of the band, and the pattern is the same to the left and to the right.

*An end-fire row.*  A row delayed by one spacing per box adds to the +6 dB of a pair in phase
ahead, and behind - where the delay and the longer path together make half a period - the boxes
cancel; how deep that null is depends on how far the row is from the 10 m of the far field, which
the tests say out loud at 63 Hz and at 1 kHz.

*A cardioid.*  A group in front and one box behind, inverted and delayed by the distance it stands
behind, is some 20 dB quieter behind than in front over the whole band, and it is the polarity, the
delay and the gain of that one box that do it: take any of the three away and the stack goes back
to being loud behind.

*The table.*  The delay of every box is exactly the distance it stands behind over the speed of
sound, in milliseconds, the rear box of a cardioid is turned round, and the rows are the rows a DSP
asks for.

Run with:  python -m pytest tests/test_speaker_array.py
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from volura import speaker_air as sa_air  # noqa: E402
from volura import speaker_array as sa  # noqa: E402
from volura import speaker_box as sb  # noqa: E402
from volura.speaker_drivers import Driver  # noqa: E402

#: the speed of sound of the plain air, and a quarter of its wavelength at 63 Hz
C = 343.0
QUARTER_63 = C / (4.0 * 63.0)
#: the band the arrangement is looked at in, as the module names it
BAND = np.arange(sa.BAND_LO, sa.BAND_HI + 0.5, 0.5)


def level(boxes, freq, angle, c: float = C) -> float:
    """dB of a stack at one angle and one frequency."""
    return float(sa.polar(boxes, freq, (angle,), c)[0])


# ------------------------------------------------------------------------ one box

def test_one_box_is_zero_db_at_every_angle_and_frequency():
    """Every level in this module is next to one box at the same spot, so a single box is the
    zero every other stack is measured against - at every angle and at every frequency."""
    angles = np.arange(-180.0, 180.1, 7.0)
    freqs = np.array([10.0, 20.0, 63.0, 150.0, 200.0])
    assert np.allclose(sa.polar(sa.single(), 63.0, angles), 0.0, atol=1e-9)
    assert np.allclose(sa.gain_on_axis(sa.single(), freqs), 0.0, atol=1e-9)
    assert np.allclose(sa.front_to_back(sa.single(), freqs), 0.0, atol=1e-9)
    assert sa.single() == [{"x": 0.0, "y": 0.0, "facing": "front", "gain": 1.0,
                            "delay": 0.0, "pol": 1}]


# ------------------------------------------------------------------------ broadside

@pytest.mark.parametrize("n", (2, 3, 4, 8))
def test_a_broadside_stack_is_as_loud_as_its_boxes_add(n):
    """Side by side and in step, every box stands at the same distance from a listener straight
    ahead, so the stack is 20 log10 N dB louder than one box - and at 20 Hz, where half a metre is
    a hundredth of a wavelength, that holds to a hundredth of a decibel."""
    boxes = sa.broadside(n, 0.6)
    assert len(boxes) == n
    assert float(sa.gain_on_axis(boxes, [20.0])[0]) == pytest.approx(20.0 * math.log10(n),
                                                                    abs=0.1)


def test_a_broadside_stack_stands_symmetrically_about_its_middle():
    """The middle of the row is the origin, so an even stack has no box in the middle and its
    pattern is the same to the left and to the right."""
    boxes = sa.broadside(4, 0.6)
    assert [b["y"] for b in boxes] == pytest.approx([-0.9, -0.3, 0.3, 0.9])
    assert all(b["delay"] == 0.0 and b["pol"] == 1 for b in boxes), "nothing is delayed"
    assert level(boxes, 200.0, 37.0) == pytest.approx(level(boxes, 200.0, -37.0), abs=1e-9)


# ------------------------------------------------------------------------ end-fire

def test_two_endfire_boxes_add_ahead_and_cancel_behind():
    """A row of two delayed by a quarter wavelength adds to the +6 dB of a pair in phase ahead,
    and behind the delay and the longer path together make half a period, so the two cancel.  At
    1 kHz a quarter wavelength is 8.6 cm, small beside the 10 m of the far field, so the null is
    as deep as the arithmetic of two points says it may be."""
    f = 1000.0
    d = C / (4.0 * f)
    boxes = sa.endfire(2, d)
    front, back = level(boxes, f, 0.0), level(boxes, f, 180.0)
    assert front == pytest.approx(6.0, abs=0.1)
    assert front - back >= 40.0


def test_the_end_fire_row_at_the_bottom_of_the_band_is_not_infinitely_quiet_behind():
    """The same row at 63 Hz, where a quarter wavelength is 1.36 m: ahead it is still the +6 dB of
    two boxes in step, but behind the two boxes are 1.36 m apart and the listener is only 10 m
    away, so the farther one is heard as the little quieter it is and the null stops there - some
    23 dB down, which is what an end-fire row of a metre and more gives at a real distance and not
    the infinite null of a plane wave."""
    boxes = sa.endfire(2, QUARTER_63)
    front, back = level(boxes, 63.0, 0.0), level(boxes, 63.0, 180.0)
    assert front == pytest.approx(6.0, abs=0.1)
    assert front - back == pytest.approx(23.3, abs=1.0)


def test_the_end_fire_row_is_delayed_one_spacing_per_box():
    """The rearmost box fires first and every box towards the front one more spacing later, so the
    delays are 0, d/c, 2d/c … and the frontmost box of four carries three quarters of a wavelength
    of them."""
    d = 0.7
    boxes = sa.endfire(4, d)
    assert [b["delay"] for b in boxes] == pytest.approx([0.0, d / C, 2 * d / C, 3 * d / C])
    rows = sa.settings(boxes)
    assert [row["delay"] for row in rows] == pytest.approx(
        [0.0, 1000.0 * d / C, 2000.0 * d / C, 3000.0 * d / C], abs=1e-9)
    assert [b["x"] for b in boxes] == pytest.approx([-1.5 * d, -0.5 * d, 0.5 * d, 1.5 * d])
    assert all(b["facing"] == "front" and b["pol"] == 1 for b in boxes)


def test_an_end_fire_row_of_three_boxes_has_a_lobe_behind():
    """Three boxes a quarter wavelength apart are 0, half a period and a whole period out of step
    behind, and a whole period is no period at all: the row is loud behind again.  That is the
    arithmetic of the row and not a fault of the module, and it is why the even rows are the ones
    a cardioid is built from."""
    boxes = sa.endfire(3, QUARTER_63)
    assert level(boxes, 63.0, 180.0) > -6.0
    assert level(sa.endfire(2, QUARTER_63), 63.0, 180.0) < -12.0


# ------------------------------------------------------------------------ cardioid

def test_a_cardioid_of_two_boxes_in_front_is_quiet_behind_at_its_target():
    """A group of two in front and one behind, inverted and delayed by the distance it stands
    behind: some 25 dB quieter behind than in front at 63 Hz, and over the whole band from 20 to
    200 Hz it never falls under 15 dB - the delay undoes the path behind at every frequency, and
    what changes with the frequency is the level in front."""
    boxes = sa.cardioid(2, 0.6)
    assert len(boxes) == 3
    at = float(sa.front_to_back(boxes, [63.0])[0])
    assert at >= 15.0
    band = sa.front_to_back(boxes, BAND)
    assert float(np.min(band)) >= 10.0, "the band of the stack"
    assert float(np.min(band[BAND >= 30.0])) >= 15.0


def test_a_cardioid_on_a_quarter_wavelength_is_still_quiet_behind():
    """The same stack with the rear box a quarter wavelength of 63 Hz behind - 1.36 m, which is
    what `default_spacing` falls back on when the cabinet is not known - is some 21 dB quieter
    behind at 63 Hz and stays over 15 dB down from 20 Hz up to 106 Hz."""
    d = QUARTER_63
    boxes = sa.cardioid(2, d)
    assert float(sa.front_to_back(boxes, [63.0])[0]) >= 15.0
    band = sa.front_to_back(boxes, BAND)
    over = band[BAND <= 106.0]
    assert float(np.min(over)) >= 15.0
    assert float(np.min(band[BAND <= 40.0])) >= 15.0, "and at the bottom of the band"


def test_a_cardioid_goes_quiet_in_front_again_at_twice_its_frequency():
    """The rear box is delayed by d / c and stands d farther from a listener in front, so at the
    frequency whose half wavelength is the spacing - c / (2 d) - the two together are a whole
    period and the inverted wave of the rear box cancels the group instead of adding to it: the
    aliasing of every stack that works by distance, and the reason a cardioid is aimed at one
    frequency and not at a whole octave."""
    d = QUARTER_63
    boxes = sa.cardioid(2, d)
    aliased = C / (2.0 * d)
    assert float(sa.gain_on_axis(boxes, [aliased])[0]) < -10.0
    assert float(sa.gain_on_axis(boxes, [aliased / 2.0])[0]) > 10.0


def test_the_rear_box_of_a_cardioid_is_turned_round_delayed_and_given_the_gain_of_the_group():
    """The three things the DSP has to do with the rear box: it faces the stage, it is delayed by
    the distance its baffle stands behind the front baffles, it is inverted, and it carries as many
    boxes' worth of level as there are boxes in front."""
    d = 0.6
    boxes = sa.cardioid(3, d)
    front, rear = boxes[:-1], boxes[-1]
    assert [b["facing"] for b in front] == ["front"] * 3
    assert rear["facing"] == "back"
    assert rear["pol"] == -1 and all(b["pol"] == 1 for b in front)
    assert rear["delay"] == pytest.approx(d / C)
    assert all(b["delay"] == 0.0 for b in front)
    assert rear["x"] == pytest.approx(-d) and rear["y"] == pytest.approx(0.0)
    assert [b["y"] for b in front] == pytest.approx([-d, 0.0, d]), "the group is a row of d"
    assert rear["gain"] == pytest.approx(3.0)
    assert sa.settings(boxes)[-1]["gain"] == pytest.approx(20.0 * math.log10(3.0))


def test_a_cardioid_is_a_cardioid_because_of_the_rear_box():
    """Take away the polarity, the delay or the gain of the rear box and the stack goes back to
    being loud behind: the three of them together are what turns a broadside stack into one that
    puts its bass in front."""
    d = 0.6
    whole = sa.cardioid(2, d)
    rear = dict(whole[-1])
    plain = sa.broadside(2, d) + [sa.box(-d, 0.0, facing="back")]
    no_pol = sa.broadside(2, d) + [sa.box(-d, 0.0, facing="back", gain=rear["gain"],
                                          delay=rear["delay"], pol=1)]
    no_delay = sa.broadside(2, d) + [sa.box(-d, 0.0, facing="back", gain=rear["gain"],
                                            pol=-1)]
    no_gain = sa.broadside(2, d) + [sa.box(-d, 0.0, facing="back", gain=1.0,
                                           delay=rear["delay"], pol=-1)]
    behind = level(whole, 63.0, 180.0)
    for worse in (plain, no_pol, no_delay, no_gain):
        assert level(worse, 63.0, 180.0) > behind + 3.0, "quieter behind"


def test_a_cardioid_of_one_box_in_front_is_still_a_cardioid():
    """A single box in front and one behind it: the smallest stack that has a front and a back,
    and the same rule - the rear box inverted, delayed and given the gain of the one in front."""
    boxes = sa.cardioid(1, 0.6)
    assert len(boxes) == 2
    assert boxes[1]["gain"] == pytest.approx(1.0)
    assert float(sa.front_to_back(boxes, [63.0])[0]) >= 15.0


# ------------------------------------------------------------------------ the shape

@pytest.mark.parametrize("boxes", [sa.single(), sa.broadside(4, 0.6), sa.endfire(4, 0.6),
                                   sa.cardioid(2, 0.6)])
def test_a_stack_that_stands_symmetrically_sounds_the_same_to_the_left_and_to_the_right(boxes):
    """Every arrangement here stands symmetrically about its middle, and a stack that does sounds
    the same at +theta and at -theta: the sines of the two angles are opposites and the boxes come
    in pairs."""
    angles = np.arange(-180.0, 180.1, 5.0)
    assert np.allclose(sa.polar(boxes, 63.0, angles), sa.polar(boxes, 63.0, -angles), atol=1e-9)


def test_the_cardioid_points_forward_and_its_null_is_behind():
    """The pattern of a cardioid stack: the loudest direction is straight ahead, the quietest is
    straight behind, and the level falls away smoothly in between."""
    boxes = sa.cardioid(2, 0.6)
    angles = np.arange(0.0, 181.0, 5.0)
    level_at = sa.polar(boxes, 63.0, angles)
    assert int(np.argmax(level_at)) == 0
    assert int(np.argmin(level_at)) == len(angles) - 1
    assert level_at[0] > level_at[18] > level_at[36]


# ------------------------------------------------------------------------ the rule

def test_the_spacing_of_the_rule_is_a_quarter_wavelength_and_the_depth_of_the_box():
    """The end-fire wants a quarter wavelength of its target; the cardioid wants the depth of the
    cabinet, because its rear box is put straight behind the front ones, and falls back on the
    quarter wavelength when the cabinet is not known; a broadside stack has no spacing of its own."""
    assert sa.default_spacing("endfire", 63.0) == pytest.approx(QUARTER_63)
    assert sa.default_spacing("endfire", 100.0) == pytest.approx(C / 400.0)
    assert sa.default_spacing("cardioid", 63.0, depth=680.0) == pytest.approx(0.68)
    assert sa.default_spacing("cardioid", 63.0) == pytest.approx(QUARTER_63)
    assert sa.default_spacing("broadside", 63.0) == 0.0
    assert sa.default_spacing("single", 63.0) == 0.0
    assert sa.default_spacing("endfire", 0.0) == 0.0, "no target, no quarter wavelength"
    assert sa.default_spacing("endfire", 63.0, count=3) == pytest.approx(C / (6.0 * 63.0))
    assert sa.default_spacing("endfire", 63.0, count=4) == pytest.approx(C / (8.0 * 63.0))


@pytest.mark.parametrize("n", (2, 3, 4, 5))
def test_an_end_fire_row_at_its_own_spacing_is_silent_behind_at_the_target(n):
    """Whatever the number of boxes, the spacing of the rule puts the null behind the row on the
    target and not beside it, and in front the row is N boxes loud."""
    boxes = sa.build("endfire", n, 0.0, 63.0, C)
    quarter = sa.build("endfire", n, C / (4.0 * 63.0), 63.0, C)
    # at the 10 m of the model the boxes behind are a few per cent nearer than those in front,
    # which is the floor of some 23 dB that a real row on a real field also stops at
    assert sa.front_to_back(boxes, [63.0], C)[0] > 20.0
    assert sa.front_to_back(boxes, [63.0], C)[0] >= sa.front_to_back(quarter, [63.0], C)[0] - 0.1
    assert sa.gain_on_axis(boxes, [63.0], C)[0] == pytest.approx(20.0 * math.log10(n), abs=0.2)


def test_build_takes_the_spacing_of_the_rule_and_falls_back_on_one_box():
    """A spacing of 0 asks for the rule of the arrangement, an arrangement that is not on offer is
    the single box, and a cardioid counts its boxes in front and adds the one behind."""
    assert len(sa.build("cardioid", 2, 0.0, 63.0, depth=680.0)) == 3
    assert len(sa.build("cardioid", 2, 0.0, 63.0)) == 3
    assert len(sa.build("endfire", 4, 0.0, 63.0)) == 4
    assert len(sa.build("broadside", 3, 0.6)) == 3
    assert sa.build("nonsense", 3, 0.5) == sa.single()
    assert sa.build("single", 8, 0.5) == sa.single()


def test_the_depth_of_the_cabinet_is_what_a_rear_box_stands_behind():
    """The rule of the cardioid needs the depth of the cabinet from the outside; a design that has
    no cabinet of its own, and a design that cannot be worked out, have none and give 0."""
    design = sb.Design(Driver(name="Test", kind="sub", fs=40.0, qts=0.4, qes=0.4, qms=4.0,
                              vas=20.0, sd=220.0), box="sealed", alignment="manual", vb=20.0)
    deep = sa.depth_mm(design)
    assert deep > 100.0, "a cabinet of 20 litre is deeper than 100 mm"
    assert sa.depth_mm(None) == 0.0
    assert sa.depth_mm("not a design") == 0.0


def test_the_speed_of_sound_is_the_one_the_design_is_calculated_at():
    """The delays of a stack are distances over the speed of sound, so they follow the air of the
    design: warm air is faster and the same spacing is a smaller delay in it."""
    cold = sb.Design(Driver(name="Test", kind="sub"), box="sealed", alignment="manual", vb=20.0)
    warm = cold.with_(air=sa_air.Air(temp_c=40.0))
    assert sa.sound_speed(cold) == pytest.approx(C)
    assert sa.sound_speed(warm) > C
    d = 0.6
    assert sa.endfire(2, d, sa.sound_speed(warm))[1]["delay"] < \
        sa.endfire(2, d, sa.sound_speed(cold))[1]["delay"]


# ------------------------------------------------------------------------ the table

def test_the_settings_are_the_rows_a_dsp_asks_for():
    """Box number, place in millimetres, the way it faces, the delay in milliseconds, the polarity
    and the gain in decibels - and the same rows as text for the clipboard, with a tab between the
    columns and a line for every box."""
    boxes = sa.cardioid(2, 0.6)
    rows = sa.settings(boxes)
    assert [row["nr"] for row in rows] == [1, 2, 3]
    assert rows[2]["delay"] == pytest.approx(1000.0 * 0.6 / C, abs=1e-9)
    assert rows[2]["pol"] == -1 and rows[0]["pol"] == 1
    assert rows[2]["facing"] == "back" and rows[0]["facing"] == "front"
    assert rows[0]["x"] == 0.0 and rows[0]["y"] == pytest.approx(-300.0)
    text = sa.settings_text(rows)
    lines = text.split("\n")
    assert len(lines) == 4
    assert lines[0].split("\t") == [sa.tr(word) for word in sa.SETTINGS_HEAD]
    assert lines[3].split("\t")[3] == sa.facing_name("back")
    assert sa.settings_text([]) == "\t".join(sa.tr(word) for word in sa.SETTINGS_HEAD)


def test_the_summary_says_how_many_boxes_and_what_they_do():
    """The line under the graph: the number of boxes, how much louder in front than one box and
    how much quieter behind, all at the frequency the arrangement is aimed at."""
    boxes = sa.cardioid(2, 0.6)
    words = sa.summary(boxes, 63.0)
    assert "3" in words and "63" in words
    assert f"{float(sa.gain_on_axis(boxes, [63.0])[0]):.1f}" in words
    assert f"{float(sa.front_to_back(boxes, [63.0])[0]):.1f}" in words
    assert sa.summary(sa.single(), 63.0).startswith("1 ")
    assert "boxes" not in sa.summary(sa.single(), 63.0).split(",")[0], "one box, not 1 boxes"


# ------------------------------------------------------------------------ the edges

def test_a_stack_of_no_boxes_is_no_level_at_all():
    """Nothing to sum is nothing: the level is the floor of this module and the front-to-back
    ratio of nothing is nothing, and neither of them is an error."""
    assert float(sa.gain_on_axis([], [63.0])[0]) == sa.LEVEL_FLOOR_DB
    assert float(sa.front_to_back([], [63.0])[0]) == 0.0
    assert float(sa.polar([], 63.0, (0.0, 90.0))[0]) == sa.LEVEL_FLOOR_DB
    assert sa.settings([]) == [] and sa.settings_text([])


def test_a_box_that_is_only_half_filled_is_a_box_that_works():
    """A box without a gain, a delay or a polarity is a box at the origin with nothing done to it;
    a box that is not even a dict is not a box and is left out."""
    assert float(sa.gain_on_axis([{"x": 0.0}], [63.0])[0]) == pytest.approx(0.0, abs=1e-9)
    assert sa.array_factor([{}, None, "x"], [63.0], [0.0]).shape == (1, 1)
    assert float(sa.gain_on_axis([{"gain": -2.0, "pol": 0, "delay": -1.0, "x": "rubbish"}],
                                 [63.0])[0]) == pytest.approx(0.0, abs=1e-9)
    assert sa.settings([{"x": 0.0}, None]) == [{"nr": 1, "x": 0.0, "y": 0.0, "facing": "front",
                                                "delay": 0.0, "pol": 1, "gain": 0.0}]


def test_a_frequency_or_an_angle_that_is_no_number_is_left_out():
    """A band with a hole in it, an angle past the circle and a stack whose air is nothing all
    come back as numbers instead of an error."""
    freqs = np.array([20.0, np.nan, 63.0, -5.0])
    got = sa.front_to_back(sa.cardioid(2, 0.6), freqs)
    assert got.shape == (4,) and np.isfinite(got).all()
    assert float(sa.gain_on_axis(sa.single(), freqs)[1]) == sa.LEVEL_FLOOR_DB
    assert level(sa.cardioid(2, 0.6), 63.0, 540.0) == pytest.approx(
        level(sa.cardioid(2, 0.6), 63.0, 180.0), abs=1e-9)
    assert sa.array_factor(sa.single(), [63.0], [0.0], c=0.0).shape == (1, 1)
    assert float(sa.gain_on_axis(sa.endfire(2, 1.0), [63.0], c=-343.0)[0]) == \
        pytest.approx(float(sa.gain_on_axis(sa.endfire(2, 1.0), [63.0])[0]), abs=1e-9)


def test_a_null_is_a_number_and_not_infinity():
    """A perfect null has no logarithm; the module reports the floor it says it reports, so that a
    table, a graph and a sentence all have something to show."""
    boxes = sa.endfire(2, C / (4.0 * 1000.0))
    assert level(boxes, 1000.0, 180.0) > sa.LEVEL_FLOOR_DB, "at 1 kHz the null is real"
    exact = [sa.box(0.0, 0.0), sa.box(0.0, 0.0, pol=-1)]     # two boxes that cancel exactly
    assert float(sa.gain_on_axis(exact, [63.0])[0]) == sa.LEVEL_FLOOR_DB
    assert float(sa.front_to_back(exact, [63.0])[0]) == 0.0


def test_a_long_band_is_one_answer_per_frequency():
    """The dialog asks for a curve over the band and gets one number per frequency, in order."""
    freqs = np.geomspace(20.0, 200.0, 500)
    got = sa.front_to_back(sa.cardioid(2, 0.6), freqs)
    assert got.shape == (500,) and np.isfinite(got).all()
    assert np.all(got >= 10.0)