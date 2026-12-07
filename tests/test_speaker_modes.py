"""The air of a cabinet as a room of its own: the notes it rings with and what a lining does.

``speaker_modes`` is the part of the speaker model that knows a box has standing waves: the trio
of halves over the inside width, depth and height, how far the cone drives such a note, how much
of it the mouth lets out, and how low a porous layer reaches.  Nothing here is taken on the word
of the module; what is checked is how a wave behaves:

*The notes.*  The first note between two walls is half a wavelength, the notes of a box are the
trios of those halves, the diagonal ones come higher and are weaker kinds, and a wall that has
gone to nothing cannot hold a wave.

*The cuts.*  A note over a box has its pressure nil along a plane of it, and the map of the dialog
is that pressure over two of those planes: every cell taken at its own middle, so a node is where
the numbers say it is.

*The coupling.*  A cone that lies across a pressure node of a note drives nothing, a cone against
a wall drives it completely, and the same for every way out; four corner mouths cancel every note
over the height.  A cone bigger than its baffle only moves the air up to the walls, and a sealed
box has no mouth at all but is far from silent: the cone of its own driver is a way out too.

*The band.*  A note above where the filter has the signal by the throat is listed but marked, the
three first axial notes are listed even when the band leaves nothing else, the warning of
``speaker_box`` follows the coupling and not the frequency alone, a design that carries no band and
no air of its own falls back on the plain values of part 1, and a question about a whole hall stays
a bounded one.

*The lining.*  A layer against a wall reaches the note whose quarter wavelength fits in it and not
lower, and the advice says so in numbers; the air of a note moves fastest in the middle of its span,
which is where a free-hanging layer does most; a box whose notes nobody drives needs no lining, and
a sealed box is filled as well as lined.

Run with:  python -m pytest tests/test_speaker_modes.py
"""
import math
import os
import sys
from dataclasses import replace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest  # noqa: E402

from volura import speaker_box as sb  # noqa: E402
from volura import speaker_modes as sm  # noqa: E402
from volura.speaker_drivers import KNOWN, Driver  # noqa: E402

#: a 15" PA woofer with round numbers, enough of a cone to fill a small box
DRV = Driver(name="Test 15", brand="Tested", size_inch=15.0, fs=35.0, qts=0.35, qes=0.4,
             qms=4.7, vas=45.0, sd=800.0, xmax=6.0, re=6.0, le=0.6, pe=400.0, spl=0.0,
             cutout=383.0, frame=395.0, depth=150.0, bolts=8, bolt_circle=375.0, bolt_d=6.0)

#: the tall 18" of the cabinet tests, in a flat vented box of its own alignment
TALL = next(x for x in KNOWN if x.name == "18LW2400")

#: the speed of sound of these tests, and a box of three easy numbers
C = 343.0
BOX = (600.0, 400.0, 300.0)


def note(n, f=0.0):
    """A note of `BOX` as the table of the module gives it, for the questions that need one."""
    names = sm.axis_names()
    live = [k for k, nv in enumerate(n) if nv]
    kind = sm.kind_of(n)
    return {"f": f, "n": n, "kind": kind,
            "axis": names[live[0]] if kind == "axial" and live else ""}


def box_cab(drivers=((300.0, 150.0),), design=None):
    """A cabinet of `BOX` with the drivers where they are asked for; enough for the questions
    about coupling, which do not need a whole alignment to be worked out."""
    vented = sb.Design(DRV, box="vented", alignment="manual", vb=60.0, fb=40.0)
    return {"design": design or vented, "inner": BOX, "layout": {"drivers": list(drivers)}}


# ------------------------------------------------------------------------ the notes

def test_the_first_note_between_two_walls_is_half_a_wavelength():
    assert sm.fundamental(1000.0, C) == pytest.approx(171.5, abs=1e-9)
    assert sm.fundamental(343.0, C) == pytest.approx(500.0, abs=1e-9)
    assert sm.fundamental(1000.0, 2 * C) == pytest.approx(343.0, abs=1e-9)


def test_the_notes_of_a_box_are_the_trios_of_halves_over_the_three_sides():
    got = sm.modes(BOX, C, 1000.0)
    assert got, "a box of half a metre has notes below a kilohertz"

    def expect(n):
        dims = (0.6, 0.4, 0.3)
        return C / 2.0 * math.sqrt(sum((k / d) ** 2 for k, d in zip(n, dims)))

    for mode in got:
        assert mode["f"] == pytest.approx(expect(mode["n"]), rel=1e-9)
    assert [m["f"] for m in got] == sorted(m["f"] for m in got)
    # a note over one pair of walls, over two and over three: the three kinds
    assert sm.kind_of((1, 0, 0)) == "axial"
    assert sm.kind_of((1, 1, 0)) == "tangential"
    assert sm.kind_of((1, 1, 1)) == "oblique"
    kinds = {m["n"]: m["kind"] for m in got}
    assert kinds[(1, 0, 0)] == "axial" and kinds[(1, 1, 0)] == "tangential"
    assert kinds[(1, 1, 1)] == "oblique"
    # only an axial note rings over one axis, and says which
    axes = {m["n"]: m["axis"] for m in got}
    assert axes[(1, 0, 0)] == sb.tr("width")
    assert axes[(0, 1, 0)] == sb.tr("depth")
    assert axes[(0, 0, 1)] == sb.tr("height")
    assert axes[(1, 1, 1)] == ""
    # the diagonal notes come higher than the note over the longest span, and the first of them
    # higher than the second axial one
    axial = [m["f"] for m in got if m["kind"] == "axial"]
    assert axial[0] < min(m["f"] for m in got if m["kind"] != "axial")
    assert next(m["f"] for m in got if m["n"] == (1, 1, 0)) > axial[1]


def test_a_wall_of_nothing_holds_no_wave():
    for mode in sm.modes((0.0, 400.0, 300.0), C, 1000.0):
        assert mode["n"][0] == 0, "the width has collapsed, so it cannot ring"
    assert len(sm.axial_fundamentals((0.0, 400.0, 300.0), C)) == 2
    assert sm.lowest((0.0, 0.0, 0.0), C)["f"] == math.inf
    assert sm.modes((), C, 1000.0) == []


def test_a_question_without_a_band_has_no_answers():
    assert sm.modes(BOX, C, 0.0) == []
    assert sm.modes(BOX, C, -1.0) == []
    assert sm.modes(BOX, C, float("nan")) == []
    assert sm.modes(BOX, 0.0, 1000.0) == []
    assert sm.modes(BOX, C, float("inf")) == []


def test_the_limit_keeps_the_lowest_notes():
    whole = sm.modes(BOX, C, 2000.0, 0)
    assert len(whole) > sm.MODE_LIMIT
    assert sm.modes(BOX, C, 2000.0) == whole[:sm.MODE_LIMIT]
    assert sm.modes(BOX, C, 2000.0, 3) == whole[:3]
    assert sm.modes(BOX, C, 2000.0, 1) == whole[:1]


def test_a_very_big_question_stays_a_bounded_one():
    """A hall of twenty metres asked over a band no cabinet ever plays: the numbers along one
    axis stop at `MODE_MAX_N` and the answer at the limit, so the question costs what it says."""
    hall = (20000.0, 15000.0, 10000.0)
    rows = sm.modes(hall, C, 20000.0)
    assert len(rows) == sm.MODE_LIMIT
    assert max(max(m["n"]) for m in rows) <= sm.MODE_MAX_N
    assert [m["f"] for m in rows] == sorted(m["f"] for m in rows)
    assert sm.modes(hall, C, 20000.0, 3) == rows[:3]


def test_the_shape_of_a_note_is_greatest_at_its_walls_and_zero_in_the_middle():
    up = note((0, 0, 1))
    assert sm.shape(up, (300.0, 0.0, 0.0), BOX) == pytest.approx(1.0, abs=1e-12)
    assert sm.shape(up, (300.0, 0.0, 300.0), BOX) == pytest.approx(-1.0, abs=1e-12)
    assert sm.shape(up, (300.0, 0.0, 150.0), BOX) == pytest.approx(0.0, abs=1e-12)
    # a point outside the box is taken on the wall it belongs to
    assert sm.shape(up, (300.0, 0.0, -50.0), BOX) == pytest.approx(1.0, abs=1e-12)
    # all three at rest is no note: the pressure is the same everywhere
    assert sm.shape(note((0, 0, 0)), (123.0, 0.0, 77.0), BOX) == pytest.approx(1.0)
    # a note over two walls is only where both of them speak
    both = note((1, 0, 1))
    assert sm.shape(both, (0.0, 0.0, 0.0), BOX) == pytest.approx(1.0, abs=1e-12)
    assert sm.shape(both, (300.0, 0.0, 150.0), BOX) == pytest.approx(0.0, abs=1e-12)


# ------------------------------------------------------------- the cuts of a note

def test_the_section_of_a_note_has_a_node_where_its_pressure_is_nil():
    """The two cuts the map of the dialog draws: the width over the height on the plane of the
    baffle, and the depth over the height through the centre of the cone.  A node is where the
    pressure of the note is nil, so the first note over a span has one in its middle and the two
    halves of the box are of opposite sign either side of it."""
    front = sm.section(note((1, 0, 0)), BOX, "front", 40)
    assert front["nodes"] == {"u": [300.0], "v": []}
    row = front["p"][len(front["v"]) // 2]
    low = [p for u, p in zip(front["u"], row) if u < 300.0]
    high = [p for u, p in zip(front["u"], row) if u > 300.0]
    assert low and high
    assert min(low) > 0.0 and max(high) < 0.0, "the two halves of the note push the other way"
    # the second note over the same span has two of them, at a quarter and at three quarters
    assert sm.section(note((2, 0, 0)), BOX, "front", 40)["nodes"]["u"] == \
        pytest.approx([150.0, 450.0])
    # an axis that does not take part in the note has no node along it
    assert sm.section(note((0, 0, 1)), BOX, "front", 8)["nodes"] == {"u": [], "v": [150.0]}
    # and the side section is the depth over the height, cut through the cone
    side = sm.section(note((0, 1, 0)), BOX, "side", 40, cut_mm=300.0)
    assert side["nodes"] == {"u": [200.0], "v": []}
    assert len(side["u"]) == 40 and len(side["p"]) == 40
    assert len(side["p"][0]) == 40


def test_every_cell_of_the_section_is_taken_at_its_own_middle():
    """The pressure of a cell is the shape of the note at the middle of the cell and not at its
    wall, so a node that falls between two cells is not lost and no wall is drawn where there is
    none."""
    mode = note((1, 2, 1))
    for plane, cut in (("front", None), ("side", 250.0)):
        got = sm.section(mode, BOX, plane, 6, cut_mm=cut)
        span = BOX[1] if plane == "side" else BOX[0]
        assert got["u"] == pytest.approx([(j + 0.5) * span / 6 for j in range(6)])
        assert got["v"] == pytest.approx([(j + 0.5) * BOX[2] / 6 for j in range(6)])
        for i, v in enumerate(got["v"]):
            for j, u in enumerate(got["u"]):
                point = (cut, u, v) if plane == "side" else (u, 0.0, v)
                assert got["p"][i][j] == pytest.approx(sm.shape(mode, point, BOX), abs=1e-12)
    # a pair of cells asks for its own number along each axis
    pair = sm.section(mode, BOX, "front", (4, 6))
    assert len(pair["u"]) == 4 and len(pair["p"]) == 6 and len(pair["p"][0]) == 4


def test_a_section_of_what_is_not_there_is_still_an_answer():
    """The map asks for a grid of a box that may have collapsed, of a note that may be a bare
    trio, of cells that may be letters and of a cut that is not a number: every one of those is a
    grid the widget can draw or a message it can say, and none of them is an exception."""
    flat = sm.section(note((1, 0, 0)), (0.0, 0.0, 0.0), "front", 8)
    assert flat["u"] == [0.0] * 8 and flat["nodes"] == {"u": [], "v": []}
    assert all(p == pytest.approx(1.0) for row in flat["p"] for p in row)
    assert sm.section((1, 0, 0), BOX, "front", 8)["nodes"]["u"] == [300.0], \
        "a bare trio is enough for a note"
    assert sm.section(note((1, 0, 0)), BOX, "nowhere", 8)["nodes"]["u"] == [300.0], \
        "a plane that is not the side is the front"
    assert len(sm.section(note((1, 0, 0)), BOX, "front", "eight")["p"]) == 8, \
        "cells that are not a number fall back on a grid of eight"
    mode = note((1, 1, 0))
    wild = sm.section(mode, BOX, "side", 4, cut_mm="middle")
    assert wild["p"][0][0] == pytest.approx(
        sm.shape(mode, (0.5 * BOX[0], wild["u"][0], wild["v"][0]), BOX)), \
        "a cut that is not a number is the middle of the width"


# ---------------------------------------------------------------------- the coupling

def test_a_cone_across_the_node_of_a_note_drives_nothing():
    cab = box_cab(drivers=((300.0, 150.0),))          # the middle of the span over the height
    got = sm.coupling(cab, note((0, 0, 1)))
    assert got["driver"] == pytest.approx(0.0, abs=1e-9), "half the cone pushes, half pulls"
    assert got["heard"] == pytest.approx(0.0, abs=1e-9)
    # against the bottom the same cone drives the same note completely
    floor = sm.coupling(box_cab(drivers=((300.0, 30.0),)), note((0, 0, 1)))
    assert floor["driver"] > 0.9, "the whole cone lies against the bottom"
    # and a cone in the middle of the width does not drive the note over the width
    assert sm.coupling(cab, note((1, 0, 0)))["driver"] == pytest.approx(0.0, abs=1e-9)


def test_the_heard_of_a_note_is_the_cone_times_the_way_it_gets_out():
    cab = box_cab(drivers=((300.0, 30.0),))
    for n in ((0, 0, 1), (1, 0, 0), (0, 1, 1)):
        got = sm.coupling(cab, note(n))
        assert got["out"] == pytest.approx(max(got["port"], got["driver"]), abs=1e-12)
        assert got["heard"] == pytest.approx(got["driver"] * got["out"], abs=1e-12)
        assert 0.0 <= got["driver"] <= 1.0 and 0.0 <= got["out"] <= 1.0


def test_a_cone_is_a_way_out_as_well_as_a_source():
    """A sealed box has no mouth, and the note of the air it presses on its own cone still comes
    out of the box: the cone is source and radiator at once."""
    cab = {"design": sb.Design(DRV, box="sealed", alignment="manual", vb=60.0),
           "inner": BOX, "layout": {"drivers": [(300.0, 30.0)]}}
    up = sm.coupling(cab, note((0, 0, 1)))
    assert up["port"] == pytest.approx(0.0, abs=1e-12), "a sealed box has no mouth"
    assert up["driver"] > 0.9
    assert up["out"] == pytest.approx(up["driver"], abs=1e-12)
    assert up["heard"] > sm.HEARD_MODE, "the box rings with it through its own cone"
    # a cone in the middle of the width does not hear the note over the width either
    assert sm.coupling(cab, note((1, 0, 0)))["heard"] == pytest.approx(0.0, abs=1e-9)
    # a cone in the middle of the baffle hears the notes over the width and the height not at all,
    # and the note over the depth completely: it lies against the front wall
    middle = dict(cab, layout={"drivers": [(300.0, 150.0)]})
    for n in ((1, 0, 0), (0, 0, 1)):
        assert sm.coupling(middle, note(n))["heard"] == pytest.approx(0.0, abs=1e-9)
    assert sm.coupling(middle, note((0, 1, 0)))["heard"] > 0.9
    # and where the box does have a mouth that couples, that mouth is the way out
    slot = sb.cabinet(sb.align(sb.Design(TALL, box="vented", alignment="flat",
                                        port_kind="slot")))
    mouth = sm.coupling(slot, note((0, 0, 1)))
    assert mouth["port"] > 0.9, "the slot lies against the bottom, where that note is at its top"
    assert mouth["out"] == pytest.approx(mouth["port"], abs=1e-12)


def test_a_cone_bigger_than_its_baffle_only_moves_the_air_up_to_the_walls():
    cab = {"design": DRV, "inner": (200.0, 400.0, 150.0), "layout": {"drivers": [(10.0, 10.0)]}}
    pts = sm.cone_points(cab)
    assert pts, "the middle of the cone is always there"
    for x, y, z in pts:
        assert y == 0.0
        assert 0.0 <= x <= 200.0 and 0.0 <= z <= 150.0, "the disc stops at the walls"


def test_a_cone_without_an_area_is_only_its_middle():
    quiet = Driver(name="Quiet", brand="Tested", kind="sub", size_inch=8.0, fs=40.0, qts=0.4,
                   qes=0.4, qms=4.0, vas=20.0, sd=0.0, xmax=5.0, re=5.0, le=0.5)
    assert sm.cone_radius(quiet) == 0.0
    pts = sm.cone_points(box_cab(drivers=((300.0, 150.0),), design=quiet))
    assert pts == [(300.0, 0.0, 150.0)]


def test_a_cone_of_a_driver_that_does_not_know_its_own_area_is_only_its_middle():
    """A driver of your own with an empty field, or with letters in it, is not a reason to stop:
    its cone has no radius, the coupling of the notes is taken over a point, and the table still
    comes out."""
    for sd in (None, "", "not a number", float("nan"), float("inf"), -800.0):
        assert sm.cone_radius(replace(DRV, sd=sd)) == 0.0
    assert sm.cone_radius(DRV) > 0.0, "the same question with a real area does give a radius"
    pts = sm.cone_points(box_cab(drivers=((300.0, 150.0),), design=replace(DRV, sd=None)))
    assert pts == [(300.0, 0.0, 150.0)]


def test_a_sealed_box_hears_its_notes_through_its_own_cone():
    sealed = sb.Design(DRV, box="sealed", alignment="manual", vb=60.0)
    rows = sm.heard_modes(sealed)
    assert rows
    assert all(m["port"] == pytest.approx(0.0) for m in rows), "a sealed box has no mouth"
    for m in rows:
        assert m["out"] == pytest.approx(m["driver"]), "the cone is the only way out it has"
        assert m["heard"] == pytest.approx(m["driver"] * m["out"])
    assert any(m["heard"] >= sm.HEARD_MODE for m in rows), "and so some of them are heard"
    advice = sm.damping_advice(sealed, rows)
    assert advice[0] != sb.tr("the cone and the mouth of this box lie where the notes of its air "
                              "have their nodes: it drives none of them and lets none of them out, "
                              "so the damping of the summary is enough as it is")
    fill = sb.damping(sealed, sb.cabinet(sealed))["text"]
    assert fill in advice[-1], "the loose fill of the summary is named as well"


def test_a_note_leaves_the_box_by_its_widest_way_out():
    vented = sb.align(sb.Design(TALL, box="vented", alignment="flat", port_kind="slot"))
    loud = max(sm.heard_modes(vented), key=lambda m: m["heard"])
    assert sm.way_out(loud) == sb.tr("the mouth of the box")
    sealed = sm.heard_modes(sb.Design(DRV, box="sealed", alignment="manual", vb=60.0))
    loud = max(sealed, key=lambda m: m["heard"])
    assert sm.way_out(loud) == sb.tr("the cone of the driver itself")
    # an answer of before the cone counted as a way out falls back on the mouth
    assert sm.way_out({"port": 1.0}) == sb.tr("the mouth of the box")
    assert sm.way_out({}) == sb.tr("the mouth of the box")


def test_four_corner_mouths_cancel_every_note_over_the_height():
    corner = sb.align(sb.Design(TALL, box="vented", alignment="flat", port_kind="corners"))
    cab = sb.cabinet(corner)
    mouths = sm.mouth_points(cab)
    assert len(mouths) == 4
    assert {round(p[2]) for p in mouths} != {round(mouths[0][2])}, "one low and one high pair"
    rows = sm.heard_modes(corner)
    up = next(m for m in rows if m["n"] == (0, 0, 1))
    assert up["port"] == pytest.approx(0.0, abs=1e-9), "the low pair and the high pair cancel"
    over = next(m for m in rows if m["n"] == (0, 1, 0))
    assert over["port"] == pytest.approx(1.0, abs=1e-9), "over the depth all four speak as one"


# -------------------------------------------------------------------------- the band

def test_the_three_first_axial_notes_are_listed_even_when_the_band_leaves_nothing():
    deep = sb.align(sb.Design(TALL, box="vented", alignment="flat", port_kind="slot"))
    cab = sb.cabinet(deep)
    top = sm.band_top(deep)
    assert sm.modes(cab["inner"], sm.sound_speed(deep), sm.MODE_LOWPASS * top) == []
    rows = sm.heard_modes(deep)
    first = sm.axial_fundamentals(cab["inner"], sm.sound_speed(deep))
    assert len(first) == 3
    assert [m["n"] for m in rows[:3]] == [m["n"] for m in first]
    assert all(m["kind"] == "axial" for m in rows[:3])
    assert all(not m["in_band"] for m in rows), "every one of them stands above the band"
    assert [m["f"] for m in rows] == sorted(m["f"] for m in rows)
    assert len({m["n"] for m in rows}) == len(rows), "a note is listed once"


def test_a_design_that_carries_no_band_and_no_air_of_its_own_asks_the_plain_question():
    """A driver on its own, a box without filters, or a half of the design that is simply not
    there: the band and the air fall back on the plain values of part 1 instead of a table of
    nothing."""
    assert sm.band_top(DRV) == pytest.approx(sb.BAND_TOP)
    assert sm.sound_speed(object()) == pytest.approx(sb.C_AIR)

    class NoAir:
        c = float("nan")

    assert sm.sound_speed(NoAir()) == pytest.approx(sb.C_AIR)

    class NoNumbers:
        lowpass_used, fx_used = float("nan"), ""

    assert sm.band_top(NoNumbers()) == pytest.approx(sb.BAND_TOP), "letters and NaN are no band"

    class OnlyCrossover:
        fx_used = 2500.0

    assert sm.band_top(OnlyCrossover()) == pytest.approx(2500.0), "a top ends at its crossover"
    d = sb.Design(DRV, box="vented", alignment="manual", vb=60.0, fb=40.0)
    assert sm.band_top(d) == pytest.approx(d.lowpass_used), "a sub ends at its low-pass"
    assert sm.band_top(d.with_(filters=True, lowpass=120.0)) == pytest.approx(120.0)
    assert sm.band_top(d.with_(filters=False)) == pytest.approx(sb.BAND_TOP)
    both = d.with_(filters=True, lowpass=120.0)
    both.fx_used = 2500.0
    assert sm.band_top(both) == pytest.approx(2500.0), "the higher of the two ends the band"


def test_the_notes_above_the_band_are_listed_but_marked():
    d = sb.align(sb.Design(TALL, box="vented", alignment="flat",
                           port_kind="slot")).with_(lowpass=500.0)
    rows = sm.heard_modes(d)
    assert rows and any(m["in_band"] for m in rows) and any(not m["in_band"] for m in rows)
    top = sm.band_top(d)
    assert top == pytest.approx(sb.LOWPASS_MAX), "the box does not play above what the filter allows"
    listed = {m["n"] for m in sm.axial_fundamentals(sb.cabinet(d)["inner"], sm.sound_speed(d))}
    for m in rows:
        assert m["in_band"] == (m["f"] <= top)
        assert m["f"] <= sm.MODE_LOWPASS * top or m["n"] in listed


def test_the_notes_of_the_table_are_the_notes_the_summary_quotes():
    d = sb.align(sb.Design(TALL, box="vented", alignment="flat", port_kind="slot"))
    cab = sb.cabinet(d)
    assert [(round(f, 6), axis) for f, axis in sb.box_modes(cab["inner"])] == [
        (round(m["f"], 6), m["axis"]) for m in sm.axial_fundamentals(cab["inner"],
                                                                    sm.sound_speed(d))]


def test_a_note_the_port_does_not_let_out_is_not_warned_about():
    """The warning of ``speaker_box`` is not about the frequency of the lowest note only: a box
    whose mouth lies in the node of that note does not ring out of it and has nothing to warn
    about, whatever the low-pass does."""
    slot = sb.align(sb.Design(TALL, box="vented", alignment="flat", port_kind="slot"))
    corner = sb.align(sb.Design(TALL, box="vented", alignment="flat", port_kind="corners"))
    for d in (slot, corner):
        f0 = sb.box_modes(sb.cabinet(d)["inner"])[0][0]
        said = [s for s in sb.warnings(d.with_(lowpass=f0 / 0.9))
                if "rings at" in s and "over the" in s]
        heard = sm.coupling(sb.cabinet(d), sm.lowest(sb.cabinet(d)["inner"],
                                                     sm.sound_speed(d)))["heard"]
        assert bool(said) == (heard >= sm.HEARD_MODE)
    assert sm.coupling(sb.cabinet(slot), sm.lowest(sb.cabinet(slot)["inner"],
                                                  sm.sound_speed(slot)))["heard"] >= sm.HEARD_MODE


# ------------------------------------------------------------------------ the lining

def test_a_layer_reaches_the_note_whose_quarter_wavelength_fits_in_it():
    assert sm.quarter_wave_hz(sm.LINING_MM, C) == pytest.approx(3430.0, rel=1e-9)
    assert sm.quarter_wave_hz(250.0, C) == pytest.approx(343.0, rel=1e-9)
    assert sm.quarter_wave_hz(0.0, C) > sm.quarter_wave_hz(sm.LINING_MM, C)


def test_the_air_of_a_note_moves_fastest_in_the_middle_of_its_span():
    assert sm.velocity_peaks(note((1, 0, 0)), BOX) == [[300.0], [], []]
    assert sm.velocity_peaks(note((2, 0, 0)), BOX) == [[150.0, 450.0], [], []]
    assert sm.velocity_peaks(note((0, 1, 0)), BOX) == [[], [200.0], []]
    assert sm.velocity_peaks(note((0, 0, 2)), BOX) == [[], [], [75.0, 225.0]]
    assert sm.velocity_peaks(note((0, 0, 0)), BOX) == [[], [], []]
    for n in ((1, 0, 0), (2, 0, 0), (3, 0, 0), (1, 2, 3)):
        over = sm.velocity_peaks(note(n), BOX)[0]
        assert over, "an axis that takes part has a place where the air moves"
        assert all(0.0 < s < BOX[0] for s in over)
        assert len(over) == n[0]
        assert over == sorted(over)
    assert sm.velocity_peaks(note((1, 0, 0)), (0.0, 400.0, 300.0)) == [[], [], []], \
        "a wall that is gone holds no wave"
    assert sm.velocity_peaks((1, 0, 0), BOX) == [[300.0], [], []], "a bare trio is enough"


def test_the_advice_names_the_walls_of_the_note_that_comes_out_and_the_reach_of_a_lining():
    d = sb.align(sb.Design(TALL, box="vented", alignment="flat",
                           port_kind="slot")).with_(lowpass=sb.LOWPASS_MAX)
    rows = sm.heard_modes(d)
    advice = sm.damping_advice(d, rows)
    assert len(advice) == 3
    worst = max((m for m in rows if m["in_band"] and m["heard"] >= sm.HEARD_MODE),
                key=lambda m: (m["heard"], -m["f"]))
    assert sm.lined_walls(worst) in advice[0]
    assert sm.trio(worst) in advice[0]
    c = sm.sound_speed(d)
    need = round(c / (4.0 * worst["f"]) * 1e3)
    assert f"{need} mm" in advice[2], "the quarter wavelength of that note, in millimetres"
    assert f"{round(sm.quarter_wave_hz(sm.LINING_MM, c))} Hz" in advice[2]
    assert round(sm.LINING_MM) == 25
    # where the air of that very note moves fastest, and what to hang there
    spots = sm.velocity_peaks(worst, sb.cabinet(d)["inner"])
    assert any(s for s in spots), "the note of a box of real walls has an antinode"
    assert sm.trio(worst) in advice[1]
    assert "free-hanging" in advice[1]
    for axis_spots in spots:
        for s in axis_spots:
            assert f"{round(s)} mm" in advice[1]


def test_a_note_the_filter_has_already_cut_is_named_but_put_aside():
    d = sb.align(sb.Design(TALL, box="vented", alignment="flat", port_kind="slot"))
    rows = sm.heard_modes(d)
    assert any(m["heard"] >= sm.HEARD_MODE for m in rows)
    assert not any(m["in_band"] for m in rows)
    advice = sm.damping_advice(d, rows)
    assert len(advice) == 1, "a note the filter has cut needs no talk of how thick a lining is"
    low = min((m for m in rows if m["heard"] >= sm.HEARD_MODE), key=lambda m: m["f"])
    assert sm.trio(low) in advice[0]
    assert f"{round(sm.band_top(d))} Hz" in advice[0]
    assert round(sb.MODE_LOWPASS * sm.band_top(d)) == 125


def test_a_note_that_nobody_drives_and_nobody_lets_out_needs_no_lining():
    d = sb.align(sb.Design(TALL, box="vented", alignment="flat", port_kind="slot"))
    dead = [dict(note((0, 0, 1), 160.0), driver=0.0, port=1.0, heard=0.0, in_band=True),
            dict(note((0, 1, 0), 400.0), driver=1.0, port=0.0, heard=0.0, in_band=True)]
    advice = sm.damping_advice(d, dead)
    assert len(advice) == 1
    assert advice[0] == sb.tr("the cone and the mouth of this box lie where the notes of its air "
                              "have their nodes: it drives none of them and lets none of them "
                              "out, so the damping of the summary is enough as it is")


def test_a_box_whose_walls_have_collapsed_still_has_something_to_say():
    """Walls that are not there hold no wave: the table of notes is empty, and the advice says
    the plain thing instead of falling over a division by nothing."""
    flat = box_cab()
    flat["inner"] = (0.0, 0.0, 0.0)
    assert sm.modes(flat["inner"], C, 500.0) == []
    assert sm.axial_fundamentals(flat["inner"], C) == []
    assert sm.lowest(flat["inner"], C)["f"] == math.inf
    assert sm.damping_advice(flat, []) == [
        sb.tr("the cone and the mouth of this box lie where the notes of its air have their "
              "nodes: it drives none of them and lets none of them out, so the damping of the "
              "summary is enough as it is")]
