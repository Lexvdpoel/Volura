"""Several subs together: what a stack of subwoofers does in front of it and behind it.

A row of subwoofers on the stage sends as much bass behind as in front: onto the stage, into the
drum riser and back out into the room, and the singer stands in it.  Several boxes put the right
way round and the right distance apart send it forward instead, because a box that stands a
fraction of a wavelength from its neighbour makes its neighbour's wave arrive out of step behind
the stack while the two arrive together in front of it.  What follows is that arithmetic: the
delay, the polarity and the place of every box, and how much quieter it is behind than in front
at every frequency of the band.

**A box is a point.**  Every box is a monopole at the acoustic centre of its cabinet, which is
its baffle: the front of a box that faces the audience, the back of one that faces the stage.
That is a good picture below about 150 Hz, where a subwoofer box of half a metre is small next to
the wavelength and is close to omnidirectional, and it is the picture the trade uses for a stack.
The front-to-back difference of the box itself is left out on purpose: what is computed here is
the *array factor* and not the response of a cabinet, so a box that faces the other way is
nothing more than a box that stands somewhere else, is turned round in polarity and is delayed.
All the boxes of a stack are the same design, so the response of that design is a common factor
of every direction and drops out of every difference this module reports.

**The field.**  The position of a box is (x, y) in metres, x forward towards the audience and y
sideways, positive to the left of someone standing behind the stack and looking forward; the
origin is the middle of the stack sideways and, along the axis, the plane the front baffles stand
in (for a row that runs along the axis the boxes are spread symmetrically about it, so that no
box stands further from the listener than half the row).  The angles are degrees in the
horizontal plane, 0 straight ahead and 180 straight behind, and the field is worked out at
`R_FAR` = 10 m from the centre of the stack, which is far enough for the waves to be plane
waves across the stack while the boxes are still close enough that the 1/r of every one of them
says how much farther or nearer it stands from the listener.  The array factor is

    AF(f, theta) = sum_i  g_i * pol_i * exp(-j 2 pi f tau_i) * exp(-j k r_i) * (R / r_i)

with k = 2 pi f / c, r_i = R - (x_i cos theta + y_i sin theta) the distance from box i to that
point, `g` the gain, `pol` the polarity (+1 or -1) and `tau` the delay of the box.  The level is
that of the stack next to one box at the same spot, 20 log10 |AF| in dB; a stack of identical
boxes straight ahead and in step is therefore 20 log10 N dB louder than one box, and a perfect
null has no level at all and is reported as `LEVEL_FLOOR_DB`.

**The arrangements.**  Three of them, the ones a system builder uses:

*Broadside* - N boxes side by side, in step.  They add to 20 log10 N straight ahead at every
frequency, and the wider the stack the narrower the lobe: at the frequencies where the spacing
is a whole wavelength the sound leaves at an angle of its own and the stack stops being one
loudspeaker.  Nothing here is delayed, because every box is the same distance from a listener
straight ahead.

*End-fire* - N boxes in a row along the axis, all facing forward, the rearmost first.  A box
that stands `d` nearer the listener has `d / c` less to travel, so every box towards the front is
delayed by one more spacing over c and the waves arrive together ahead; behind, the same delay
puts every box two spacings further out of step than its neighbour, and with the spacing
`c / (2 N f)` the N of them go once round the circle and cancel at the target frequency (for two
boxes that is the quarter wavelength of the books).  It is the arrangement that puts the most of
behind into the front, and the deeper the row the more it costs in the sideways lobes.

*Cardioid* - K boxes side by side facing the audience, and one box behind them facing the stage.
The rear box is turned round in polarity and delayed by `d / c`, the distance its baffle stands
behind the front baffles, so that behind the stack its wave arrives at the listener exactly out
of step with the wave of the front group and cancels it; in front the two add.  Its gain is the
question this module has to answer, and the answer it gives is `K`: the rear box carries as many
boxes' worth of level as there are boxes in front, so that behind the stack it makes about as
much sound as the front group does.  A gain that matched the two to the last decimal - K times
the ratio of the two distances, which is what the 10 m of the far field really says - would
cancel the rear wave exactly at every frequency, because the delay of `d / c` undoes the path
difference of `d` exactly; that is what a point monopole says and what no stack does, and it
would leave the front-to-back ratio of this module without a number.  With the gain of K boxes
the two are within a decibel or two of each other behind at 10 m and the stack comes out where a
real one does: some 20 to 30 dB quieter behind than in front over the band, and less so the
further the spacing strays from a quarter wavelength of the target.

The field of a point source and the interference of two sources a fraction of a wavelength apart
are in every acoustics book - Morse & Ingard, "Theoretical Acoustics", and Beranek, "Acoustics" -
and nothing here is Qt: the dialog, the tests and anybody else ask the same questions of the same
numbers.
"""
from __future__ import annotations

import math

import numpy as np

from .i18n import tr, trn

#: m/s, the speed of sound of the plain air of part 1, for a stack whose air is not known
C_AIR = 343.0
#: m, the distance the field of the stack is worked out at: far enough for the waves to be plane
#: across the stack, near enough that a box half a metre nearer the listener is still heard as
#: the little louder it is
R_FAR = 10.0
#: dB, the level a perfect null is reported as: |AF| of 0 has no logarithm, and "-inf" is of no
#: use in a table, on a graph or in a sentence
LEVEL_FLOOR_DB = -60.0
#: Hz, the band the arrangement is looked at in: a subwoofer stack is set up for the bass, and
#: above about 200 Hz the boxes are no longer points any more
BAND_LO, BAND_HI = 20.0, 200.0
#: Hz, the three frequencies the polar plot is drawn at
POLAR_FREQS = (40.0, 63.0, 100.0)
#: dB, the levels of the rings of the polar plot, from the outer one inwards
POLAR_RINGS = (0.0, -6.0, -12.0, -24.0)
#: the arrangements on offer, and the words they are shown under
LAYOUTS = ("single", "broadside", "endfire", "cardioid")
LAYOUT_LABELS = {"single": tr("One box"), "broadside": tr("Broadside"),
                 "endfire": tr("End-fire"), "cardioid": tr("Cardioid")}
#: which way a box faces, in the words of the table of settings
FACING_LABELS = {"front": tr("front"), "back": tr("back")}
#: the most boxes one row of a stack may hold; a cardioid adds its rear box to them
MAX_BOXES = 8


def layout_name(key) -> str:
    """The words of one of the arrangements; an unknown one is the one box it falls back on."""
    return LAYOUT_LABELS.get(str(key), LAYOUT_LABELS["single"])


def facing_name(facing) -> str:
    """The words of the way a box faces; anything that is not the back is the front."""
    return FACING_LABELS.get(str(facing), FACING_LABELS["front"])


def sound_speed(design) -> float:
    """m/s, the speed of sound the design is calculated at; the air of `speaker_modes`, which
    falls back on the plain air of part 1 when the design carries none."""
    from . import speaker_modes as sm
    return sm.sound_speed(design)


def depth_mm(design) -> float:
    """mm, the depth of the cabinet of this design from the outside: the distance a rear box
    stands behind the front baffles when it is put straight behind them.  0 for a design that has
    no cabinet of its own - a horn lives in the space it was cut for - and for one that cannot be
    worked out, and the rule of the cardioid then falls back on a quarter wavelength."""
    from . import speaker_box as sb
    from . import speaker_top as st
    try:
        if isinstance(design, st.Design):
            cab = st.cabinet(design)
        elif isinstance(design, sb.Design):
            cab = sb.cabinet(design)
        else:
            return 0.0
        return max(0.0, float(cab["outer"][1]))
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return 0.0


def _num(value, fallback: float = 0.0) -> float:
    """A number of a box as a finite float; what is not there, is empty or is not a number is
    the fallback, so a half-filled box cannot take the whole stack with it."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return fallback
    return v if math.isfinite(v) else fallback


def _speed(c) -> float:
    """The speed of sound to work with: the one that is asked for, and the plain air when that
    one is nothing or nonsense."""
    v = _num(c, C_AIR)
    return v if v > 0.0 else C_AIR


def box(x: float = 0.0, y: float = 0.0, facing: str = "front", gain: float = 1.0,
        delay: float = 0.0, pol: int = 1) -> dict:
    """One box of a stack: where its acoustic centre stands in metres, which way it faces, and
    what the DSP does with it - the gain, the delay in seconds and the polarity."""
    gain = _num(gain, 1.0)
    return {"x": _num(x), "y": _num(y),
            "facing": "back" if str(facing) == "back" else "front",
            "gain": gain if gain > 0.0 else 1.0,
            "delay": max(0.0, _num(delay)),
            "pol": -1 if _num(pol, 1.0) < 0.0 else 1}


def single() -> list:
    """One box at the centre of the stack: no arrangement at all, and the level every other
    arrangement of this module is measured against."""
    return [box()]


def broadside(count, spacing: float) -> list:
    """N boxes side by side, `spacing` metres from centre to centre, in step.

    The middle of the row is the origin, so a stack of an even number of boxes stands symmetrically
    about it and its pattern is the same to the left and to the right.  No box is delayed: straight
    ahead they all stand at the same distance from the listener, and that is the whole point of a
    broadside stack - it is the loudest thing per box there is, and it is loud behind as well.
    """
    n = max(1, int(count))
    d = max(0.0, _num(spacing))
    return [box(0.0, (i - 0.5 * (n - 1)) * d) for i in range(n)]


def endfire(count, spacing: float, c: float = C_AIR) -> list:
    """N boxes in a row along the axis, all facing forward, the rearmost first.

    A box that stands `d` in front of its neighbour is `d` nearer a listener straight ahead and has
    `d / c` less to travel, so the row is delayed from the back forwards: the rearmost box fires
    first and every box towards the front one more spacing later, the frontmost by `(N - 1) d / c`.
    Then the waves of the whole row arrive together ahead, and behind - where the box that was
    delayed now has the longer path *and* the longer delay - they arrive out of step and cancel.
    The spacing that does it best at the frequency that matters is `c / (2 N f)`, the quarter
    wavelength for two boxes; see `default_spacing`.
    """
    n = max(1, int(count))
    d = max(0.0, _num(spacing))
    c = _speed(c)
    return [box((i - 0.5 * (n - 1)) * d, 0.0, delay=i * d / c) for i in range(n)]


def cardioid(front, spacing: float, c: float = C_AIR, gain: float = None) -> list:
    """K boxes side by side facing the audience, and one box behind them facing the stage.

    The rear box stands `spacing` metres behind the baffles of the front group, in the middle of
    it sideways; it is turned round in polarity and delayed by `spacing / c`, so that behind the
    stack its wave arrives exactly out of step with the wave of the front group - the delay undoes
    the `spacing` metres of path it has the shorter of - and in front the two add.  Its gain is
    `K` boxes, the number of boxes in front: as much level as the front group has boxes, which is
    within a decibel or two of the level the front group makes behind at `R_FAR`.  The gain that
    matched the two exactly would cancel the rear wave at every frequency, which no stack does;
    see the docstring of this module.  `gain` overrides that, for the day the hand wants to trim
    the rear box itself.
    """
    k = max(1, int(front))
    d = max(0.0, _num(spacing))
    c = _speed(c)
    g = _num(gain, float(k)) if gain is not None else float(k)
    boxes = broadside(k, d)
    rear = box(-d, 0.0, facing="back", gain=g, delay=d / c, pol=-1)
    return boxes + [rear]


def default_spacing(layout, f_target: float, c: float = C_AIR, depth: float = 0.0,
                    count: int = 2) -> float:
    """m, the spacing the rule of an arrangement asks for at `f_target` Hz.

    The end-fire of `count` boxes wants `c / (2 N f)`: behind the row every box is two spacings of
    path and delay further out of step than its neighbour, and N of them cancel when those steps
    go once round the circle.  For two boxes that is the quarter wavelength of the books; a row of
    three or four at a quarter wavelength would put its nulls beside the target and leave the
    target itself only some 9 dB quieter behind.  The cardioid wants the depth of the box - the rear box is put
    straight behind the front ones, touching - and falls back on the quarter wavelength when the
    cabinet is not known, which is the spacing a quarter of a wavelength of the target really is.
    A broadside stack and a single box have no spacing of their own and get 0.
    """
    key = str(layout)
    f = _num(f_target, 0.0)
    quarter = _speed(c) / (4.0 * f) if f > 0.0 else 0.0
    if key == "endfire":
        n = max(2, int(_num(count, 2.0)))
        return _speed(c) / (2.0 * n * f) if f > 0.0 else 0.0
    if key == "cardioid":
        d = max(0.0, _num(depth)) / 1000.0
        return d if d > 0.0 else quarter
    return 0.0


def build(layout, count, spacing: float, f_target: float = 63.0, c: float = C_AIR,
          depth: float = 0.0) -> list:
    """The boxes of an arrangement, as the list of `box` dicts the rest of this module works on.

    `spacing` is in metres and 0 asks for the spacing of the rule (`default_spacing`); `count` is
    the number of boxes, or of the boxes in front of a cardioid, which then gets one more.  An
    arrangement that is not on offer is the single box.
    """
    key = str(layout)
    f = _num(f_target, 63.0)
    d = max(0.0, _num(spacing)) or default_spacing(key, f, c, depth, count)
    if key == "broadside":
        return broadside(count, d)
    if key == "endfire":
        return endfire(count, d, c)
    if key == "cardioid":
        return cardioid(count, d, c)
    return single()


def array_factor(boxes, freqs, angles, c: float = C_AIR, r_far: float = R_FAR) -> np.ndarray:
    """The complex array factor of the stack, [angle, frequency].

    Every box contributes its gain and its polarity, delayed by `tau`, at the distance it stands
    from the point the field is asked for, and spread over the sphere as a point source is: the
    factor `r_far / r` of `array_factor`'s formula.  A stack with no boxes at all is nothing, and
    gives 0; a frequency or an angle that is not a number is left out of the answer rather than
    poisoning the whole of it.
    """
    freqs = np.atleast_1d(np.asarray(freqs, dtype=float))
    ang = np.radians(np.atleast_1d(np.asarray(angles, dtype=float)))
    keep = np.isfinite(freqs) & (freqs > 0.0)
    out = np.zeros((ang.size, freqs.size), dtype=complex)
    if not ang.size or not keep.any():
        return out
    r_far = max(_num(r_far, R_FAR), 1e-6)
    c = _speed(c)
    cos_t, sin_t = np.cos(ang), np.sin(ang)
    for b in boxes or ():
        if not isinstance(b, dict):
            continue
        x, y = _num(b.get("x")), _num(b.get("y"))
        gain = _num(b.get("gain"), 1.0)
        if gain <= 0.0:
            gain = 1.0                      # a gain that is nothing is a box that works
        pol = -1.0 if _num(b.get("pol"), 1.0) < 0.0 else 1.0
        delay = max(0.0, _num(b.get("delay")))
        # the distance from this box to the point of the field, as far as the stack is small
        # beside it: the projection of the box on the direction of the point, less than R
        r = r_far - (x * cos_t + y * sin_t)[:, None]
        phase = np.exp(-2j * math.pi * freqs[None, keep] * (delay + r / c))
        out[:, keep] += gain * pol * phase * (r_far / r)
    return out


def _levels(factor) -> np.ndarray:
    """The dB of an array factor next to one box at the same spot, never below the floor: a
    perfect null has no level and is reported as `LEVEL_FLOOR_DB`."""
    with np.errstate(divide="ignore", invalid="ignore"):
        db = 20.0 * np.log10(np.abs(np.asarray(factor, dtype=complex)))
    return np.where(np.isfinite(db), np.maximum(db, LEVEL_FLOOR_DB), LEVEL_FLOOR_DB)


def gain_on_axis(boxes, freqs, c: float = C_AIR) -> np.ndarray:
    """dB, how much louder the stack is than one box straight ahead, at every frequency."""
    return _levels(array_factor(boxes, freqs, (0.0,), c)[0])


def front_to_back(boxes, freqs, c: float = C_AIR) -> np.ndarray:
    """dB, how much louder the stack is straight ahead than straight behind, at every frequency.

    This is the number a stack is set up for: what the audience hears of it minus what the stage
    hears, at the frequencies the subwoofers play.
    """
    front = _levels(array_factor(boxes, freqs, (0.0,), c)[0])
    back = _levels(array_factor(boxes, freqs, (180.0,), c)[0])
    return front - back


def polar(boxes, freq, angles, c: float = C_AIR) -> np.ndarray:
    """dB, the level of the stack at one frequency over the angles, [angle].

    The horizontal plane: 0 is straight ahead and 180 straight behind, and a stack that stands
    symmetrically about its middle sounds the same to the left and to the right.
    """
    return _levels(array_factor(boxes, (freq,), angles, c)[:, 0])


def settings(boxes) -> list:
    """One row per box for the table of the dialog and for the DSP: the number of the box, where
    its acoustic centre stands in millimetres, which way it faces, its delay in milliseconds, its
    polarity and its gain in dB.  The row of a rear box of a cardioid is the one the hand has to
    turn round, delay and trim; the rest is a matter of measuring the places."""
    out = []
    for i, b in enumerate(boxes or ()):
        if not isinstance(b, dict):
            continue
        gain = _num(b.get("gain"), 1.0)
        if gain <= 0.0:
            gain = 1.0
        out.append({"nr": i + 1, "x": 1000.0 * _num(b.get("x")), "y": 1000.0 * _num(b.get("y")),
                    "facing": str(b.get("facing") or "front"),
                    "delay": 1000.0 * max(0.0, _num(b.get("delay"))),
                    "pol": -1 if _num(b.get("pol"), 1.0) < 0.0 else 1,
                    "gain": 20.0 * math.log10(gain)})
    return out


#: the columns of the table of settings, in the order the rows of `settings` carry them
SETTINGS_HEAD = (tr("Cabinet"), tr("Forward (mm)"), tr("Sideways (mm)"), tr("Facing"),
                 tr("Delay (ms)"), tr("Polarity"), tr("Gain (dB)"))


def settings_cells(row: dict) -> tuple:
    """One row of `settings` as the text of the table: millimetres, milliseconds, -1 or +1 and
    decibels, the four a DSP asks for."""
    return (row["nr"], f"{row['x']:.0f}", f"{row['y']:.0f}", facing_name(row["facing"]),
            f"{row['delay']:.2f}", f"{row['pol']:+d}", f"{row['gain']:.1f}")


def settings_text(rows) -> str:
    """The table of settings as text for the clipboard: a header and a line per box, with a tab
    between the columns, so that it is a table in a spreadsheet and the numbers can be typed into
    a DSP from it."""
    lines = ["\t".join(SETTINGS_HEAD)]
    for row in rows or ():
        lines.append("\t".join(str(text) for text in settings_cells(row)))
    return "\n".join(lines)


def summary(boxes, f_target: float, c: float = C_AIR) -> str:
    """One line for the dialog: how many boxes, how much louder in front than one box, and how
    much quieter behind, all at the frequency the arrangement is aimed at."""
    freqs = np.asarray([max(1e-6, _num(f_target, 63.0))], dtype=float)
    rows = settings(boxes)
    louder = float(gain_on_axis(boxes, freqs, c)[0])
    quieter = float(front_to_back(boxes, freqs, c)[0])
    words = trn("{n} box, {g} dB louder in front than one box, {r} dB quieter behind at {f} Hz.",
                "{n} boxes, {g} dB louder in front than one box, {r} dB quieter behind at {f} Hz.",
                len(rows))
    return words.format(n=len(rows), g=f"{louder:.1f}", r=f"{quieter:.1f}",
                        f=f"{_num(f_target, 63.0):g}")