"""Planetary gearboxes: a sun, its planets and a ring that turn one axis into a slower one.

`planetary.plan` searches the wheels of one stage: a sun, a planet and a ring of whole teeth whose
ring is the sun plus twice the planet, so the planets fit between them, and whose number of planets
divides both `sun + ring` (the places are whole) and `2 * ring` (the teeth of the planets stand
between the spaces of the ring, not on top of them). `planetary.stage_plan` puts one or two of
those sets in a row and multiplies their ratios. `_geom` turns that into the geometry of the box,
with the phase of every wheel: the sun is turned half a space when the planets have an even number
of teeth, and a planet is turned half a tooth wherever its place does not land on a space of the
ring by itself. `ring_part`, `sun_part`, `planet_part`, `carrier_part` and `lid_part` are the
printed parts; `gearbox` lays them out side by side as they print and `assembly` stands them in one
frame as they run.

These tests weigh a gearbox against what it promises: teeth that really add up to the ratio, the
equal-angle and phase conditions of every stage, and - because that is where a wrong phase shows -
no part of the assembly that intersects another by more than a hair, for one stage and for two. The
parts are valid volumes that stand on the bed in rows that fit it, `BED_GAP` apart, the lid closes
the stack at the height that is said, and the sun of the second stage is part of the first carrier.
A value that is not a number is refused, a number out of range is made the nearest it can, a shaft
that eats the sun and a planet that cannot hold its pin are refused, a motor is given a sun big
enough to stand on, and a ratio that no set reaches is said in the dialog. The place in the
interface is checked too: Parts under the mechanical things, one undo step for the whole box, rows
that find their place next to what is already on the bed, and a dialog that starts at the old
values and remembers the new ones.

Run with:  python -m pytest tests/test_planetary.py
"""
import itertools
import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import manifold3d as mf  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QDialogButtonBox  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import ops  # noqa: E402
from volura import planetary as pl  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

#: the fields of the dialog, as the window remembers them
BASE = dict(ratio=5.0, module=pl.MODULE_DEFAULT, planets=3, stages=1,
            width=pl.WIDTH_DEFAULT, input=pl.INPUT_ROUND, shaft=5.0,
            output=pl.OUTPUT_STUB)

#: the ratios a single set is searched for in the tests that only look at the teeth
RATIOS = (2.5, 3.0, 5.0, 8.0, 10.0)

#: what two mm may cost: a meshing pair of gears may not rub, but a boolean of two
#: triangulated flanks is never exactly zero either
RUB = 0.01


def numbers(**over):
    """The numbers of one gearbox, with these answers over the fields of the dialog."""
    return pl.summary(**dict(BASE, **over))


def geometry(**over):
    """The geometry of one gearbox, with these answers over the fields of the dialog."""
    return pl._geom(**dict(BASE, **over))


def bbox(m):
    """The bounding box of a manifold as (low, high)."""
    b = np.asarray(m.bounding_box(), dtype=float)
    return b[:3], b[3:]


def overlaps(placed, skip=()):
    """The largest volume two parts of the assembly share, with their names. Parts of one printed
    piece are welded together and may touch; `skip` names the pairs that are meant to overlap."""
    worst, who = 0.0, ("", "")
    for i in range(len(placed)):
        for j in range(i + 1, len(placed)):
            a, b = placed[i][0], placed[j][0]
            if any((a, b) == s or (b, a) == s for s in skip):
                continue
            got = (placed[i][1] ^ placed[j][1]).volume()
            if got > worst:
                worst, who = got, (a, b)
    return worst, who


def set_settings(win, **over):
    """Every value the gearbox dialog keeps, at the defaults of this file with these answers over
    it: no test may depend on what another test left in the settings."""
    for key, value in dict(BASE, **over).items():
        setattr(win.settings, "planetary_" + key, value)


@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    set_settings(w)
    w.settings.bed_size = (400.0, 400.0, 400.0)   # the bed the tests lay their parts out on
    w.doc.dirty = False
    QCoreApplication.processEvents()            # handle the deferred initial view now
    w.resize(900, 600)
    yield w
    w.doc.dirty = False
    w.close()


@pytest.fixture(scope="module")
def printed():
    """The parts of the default gearbox as they lie on the bed (built once for this file)."""
    return pl.gearbox()


@pytest.fixture(scope="module")
def put_together():
    """The default gearbox standing in one frame (built once for this file)."""
    return pl.assembly()


# ------------------------------------------------------------------ the wheels of a stage

@pytest.mark.parametrize("ratio", RATIOS)
def test_the_teeth_are_whole_and_add_up_to_the_ratio(ratio):
    sun, planet, ring, got = pl.plan(ratio)
    assert ring == sun + 2 * planet, "the planets do not fit between the sun and the ring"
    assert got == pytest.approx(1.0 + ring / sun), "the teeth do not give the ratio that is said"
    assert (sun + ring) % pl.PLANETS_MIN == 0 and (2 * ring) % pl.PLANETS_MIN == 0, \
        "the wheels do not close the circle"
    assert got == pytest.approx((sun + ring) / sun)
    assert planet >= pl.PLANET_MIN_TEETH and ring >= pl.RING_TEETH_MIN
    assert sun <= ring


def test_a_ratio_that_no_set_reaches_is_refused_or_made_the_nearest_it_can():
    assert pl.plan(5.0) == (12, 18, 48, 5.0)
    assert pl.plan(5.0, ring_max=60) == (12, 18, 48, 5.0)
    with pytest.raises(ValueError) as exc:          # nothing reaches 1 : 100 in a ring of 120
        pl.plan(100.0)
    assert "2.250" in str(exc.value) and "11.000" in str(exc.value)
    assert pl.plan(100.0, close=True) == (12, 54, 120, 11.0)
    assert pl.plan(1.05, close=True)[3] == 2.25
    with pytest.raises(ValueError):                 # a ratio of 1 is no reduction at all
        pl.plan(1.0)
    with pytest.raises(ValueError):                 # and neither is a ring without room for wheels
        pl.plan(5.0, sun_min=12, ring_max=30)


@pytest.mark.parametrize("planets", (3, 4, 5))
@pytest.mark.parametrize("ratio", (3.0, 5.0, 7.0))
def test_the_planets_stand_on_whole_places_between_the_spaces_of_the_ring(planets, ratio):
    """The two conditions of an equal-angle planetary set, on the wheels that were chosen."""
    g = geometry(planets=planets, ratio=ratio)
    for st in g["stages"]:
        assert (st["sun"] + st["ring"]) % planets == 0, "the places are not whole"
        assert (2 * st["ring"]) % planets == 0, "the teeth have no phase on the ring"


def test_the_phases_of_the_wheels_follow_the_teeth_they_have():
    g = geometry()
    st = g["stages"][0]
    n = g["count"]
    assert len(st["spins"]) == len(st["planets"]) == n
    for k, (theta, spin) in enumerate(zip([2 * np.pi * k / n for k in range(n)], st["spins"])):
        want = 0.0 if (st["ring"] * k) % n == 0 else np.pi / st["planet"]
        assert spin == pytest.approx(theta + want, abs=1e-12)
    want = 0.0 if st["planet"] % 2 else -np.pi / st["sun"]
    assert st["sun_phase"] == pytest.approx(want, abs=1e-12)


def test_two_stages_multiply_their_ratios():
    a = pl.assembly(stages=2, ratio=12.0)
    g = pl._geom(**dict(BASE, stages=2, ratio=12.0))
    product = 1.0
    for st in g["stages"]:
        product *= st["ratio"]
    assert a["ratio"] == pytest.approx(product)
    assert a["stages_n"] == 2
    assert product > 10.0, "two stages were asked to reach more than one can and did not"


# ------------------------------------------------------------------ the parts as they print

def test_the_parts_are_valid_volumes_that_stand_on_the_bed(printed):
    assert [name for name, _m in printed] == [
        "Planetary gearbox - ring gear", "Planetary gearbox - sun gear",
        "Planetary gearbox - planet 1", "Planetary gearbox - planet 2",
        "Planetary gearbox - planet 3", "Planetary gearbox - carrier",
        "Planetary gearbox - lid"]
    for name, m in printed:
        assert m.status() == mf.Error.NoError, f"{name} is not a valid volume"
        assert not m.is_empty() and m.volume() > 0.0, f"{name} built nothing"
        assert len(m.decompose()) == 1, f"{name} is not one piece"
        lo, hi = bbox(m)
        assert lo[2] == pytest.approx(0.0, abs=1e-6), f"{name} does not stand on the bed"
        assert hi[2] > 0.0


def test_the_sun_of_the_second_stage_is_part_of_the_first_carrier():
    assert [name for name, _m in pl.gearbox_parts(stages=2)] == [
        "Planetary gearbox - ring gear of stage 1", "Planetary gearbox - sun gear",
        "Planetary gearbox - planet 1", "Planetary gearbox - planet 2",
        "Planetary gearbox - planet 3",
        "Planetary gearbox - carrier with the sun of the second stage",
        "Planetary gearbox - ring gear of stage 2",
        "Planetary gearbox - planet 4", "Planetary gearbox - planet 5",
        "Planetary gearbox - planet 6", "Planetary gearbox - carrier",
        "Planetary gearbox - lid"]


def test_the_parts_lie_side_by_side_on_the_bed(printed):
    boxes = [np.asarray(m.bounding_box(), dtype=float) for _n, m in printed]
    for i in range(len(printed) - 1):
        assert boxes[i + 1][0] - boxes[i][3] == pytest.approx(pl.BED_GAP, abs=1e-6)
    for b in boxes:
        assert b[1] + b[4] == pytest.approx(0.0, abs=1e-6), "the part is not centred in y"
        assert b[2] == pytest.approx(0.0, abs=1e-6)
    assert 0.5 * (min(b[0] for b in boxes) + max(b[3] for b in boxes)) == pytest.approx(
        0.0, abs=1e-6), "the row is not centred in x"


def test_the_parts_are_laid_in_rows_that_fit_the_bed(printed):
    bed = (220.0, 220.0, 250.0)
    made = pl.on_bed(printed, bed)
    boxes = [np.asarray(m.bounding_box(), dtype=float) for _n, m in made]
    assert len(made) == len(printed)
    assert min(b[0] for b in boxes) >= pl.BED_GAP - 1e-6
    assert max(b[3] for b in boxes) <= bed[0] - pl.BED_GAP + 1e-6
    assert min(b[1] for b in boxes) >= pl.BED_GAP - 1e-6
    assert max(b[4] for b in boxes) <= bed[1] - pl.BED_GAP + 1e-6
    assert min(b[2] for b in boxes) == pytest.approx(0.0, abs=1e-6)
    for i, j in itertools.combinations(range(len(boxes)), 2):
        a, b = boxes[i], boxes[j]
        assert max(a[0], b[0]) - min(a[3], b[3]) >= pl.BED_GAP - 1e-6 or \
            max(a[1], b[1]) - min(a[4], b[4]) >= pl.BED_GAP - 1e-6, \
            "two parts are closer together than the gap of the bed"


def test_the_row_turns_the_corner_on_a_narrow_bed(printed):
    """A dozen parts of a two-stage gearbox are more than one row holds."""
    bed = (120.0, 400.0, 250.0)
    made = pl.on_bed(printed, bed)
    boxes = [np.asarray(m.bounding_box(), dtype=float) for _n, m in made]
    assert max(b[4] for b in boxes) - min(b[1] for b in boxes) > pl.BED_GAP
    assert max(b[3] for b in boxes) <= bed[0] - pl.BED_GAP + 1e-6


def test_a_bed_that_is_too_small_says_what_does_not_fit(printed):
    with pytest.raises(ValueError) as exc:
        pl.on_bed(printed, (60.0, 60.0, 60.0))
    assert "wide" in str(exc.value)
    with pytest.raises(ValueError) as exc:
        pl.on_bed(printed, (220.0, 60.0, 250.0))
    assert "deep" in str(exc.value)
    assert len(pl.on_bed(printed[:1], (220.0, 220.0, 250.0))) == 1


# ------------------------------------------------------------------ the ring and the mesh in 2D

def section(loops):
    """The loops of a gear as one cross section (a counter-clockwise outline, clockwise holes)."""
    return mf.CrossSection([np.asarray(p, dtype=float) for p in loops], mf.FillRule.NonZero)


@pytest.mark.parametrize("teeth, module", ((48, 1.0), (60, 1.5), (13, 2.0)))
def test_the_ring_has_its_teeth_between_the_tip_and_the_root_circle(teeth, module):
    outer, bore = pl.ring_gear(teeth, module, backlash=0.0, tol=0.005)
    r = np.hypot(bore[:, 0], bore[:, 1])
    pitch = 0.5 * teeth * module
    assert r.min() == pytest.approx(pitch - module, abs=0.01), "the tips are not at r - m"
    assert r.max() == pytest.approx(pitch + 1.25 * module, abs=0.01), "the root is not r + 1.25 m"
    above = r > pitch
    assert int(np.count_nonzero(above != np.roll(above, 1))) == 2 * teeth, "not that many teeth"
    assert np.hypot(outer[:, 0], outer[:, 1]).min() == pytest.approx(
        pitch + 1.25 * module + pl.RIM, abs=0.01)
    assert section([outer, bore]).area() > 0.0


@pytest.mark.parametrize("over", ({}, {"ratio": 7.0, "planets": 4}, {"backlash": 0.0}))
def test_the_wheels_turn_a_whole_tooth_without_touching(over):
    """With the carrier held, the sun turns a whole tooth in 20 steps, the planets and the ring
    turn with it by their teeth, and no wheel ever stands in another one."""
    st = geometry(**over)["stages"][0]
    zs, zp, zr, m, play = st["sun"], st["planet"], st["ring"], st["module"], st["backlash"]
    sun0 = section(pl.gears.spur_gear(zs, m, pl.ANGLE, 0.0, play))
    planet0 = section(pl.gears.spur_gear(zp, m, pl.ANGLE, 0.0, play))
    ring0 = section(pl.ring_gear(zr, m, pl.ANGLE, play, pl.RIM))
    deg = 180.0 / np.pi
    for i in range(21):
        d = 2.0 * np.pi / zs * i / 20.0
        sun = sun0.rotate((st["sun_phase"] + d) * deg)
        ring = ring0.rotate(-d * zs / zr * deg)
        for (x, y), spin in zip(st["planets"], st["spins"]):
            planet = planet0.rotate((spin - d * zs / zp) * deg).translate((x, y))
            assert (planet ^ sun).area() < 5e-3, f"a planet runs into the sun at step {i}"
            assert (planet ^ ring).area() < 5e-3, f"a planet runs into the ring at step {i}"
            # (5e-3 mm2 is what chords of 0.02 mm on two flanks may overlap with no backlash)
            # and it does mesh: grown by a fifth of the module it reaches both wheels
            fat = planet.offset(0.2 * m, mf.JoinType.Round)
            assert (fat ^ sun).area() > 0.0 and (fat ^ ring).area() > 0.0, "a planet floats"


# ------------------------------------------------------------------ put together it turns

def test_the_parts_of_the_assembly_do_not_rub(put_together):
    worst, who = overlaps(put_together["placed"])
    assert worst < RUB, f"{who[0]} and {who[1]} intersect by {worst:.4f} mm3"


def test_a_gearbox_of_two_stages_does_not_rub_either():
    a = pl.assembly(stages=2, ratio=12.0)
    worst, who = overlaps(a["placed"])
    assert worst < RUB, f"{who[0]} and {who[1]} intersect by {worst:.4f} mm3"


def test_the_teeth_of_the_planets_mesh_between_the_sun_and_the_ring(put_together):
    """Every planet stands on its place at the centre distance and reaches both wheels."""
    g = pl._geom(**BASE)
    st = g["stages"][0]
    centre = (st["sun"] + st["planet"]) * st["module"] / 2.0
    assert st["center"] == pytest.approx(centre)
    for x, y in st["planets"]:
        assert np.hypot(x, y) == pytest.approx(centre, abs=1e-9)
    names = {name: m for name, m in put_together["placed"]}
    ring_lo, ring_hi = bbox(names["Planetary gearbox - ring gear"])
    assert put_together["z_lid"] == pytest.approx(ring_hi[2], abs=1e-6)
    assert ring_lo[2] == pytest.approx(0.0, abs=1e-6)


def test_the_lid_closes_the_stack_at_the_height_that_is_said(put_together):
    names = {name: m for name, m in put_together["placed"]}
    lo, hi = bbox(names["Planetary gearbox - lid"])
    assert hi[2] == pytest.approx(put_together["height"] - pl.STUB_OVER, abs=1e-6)
    assert hi[2] - lo[2] == pytest.approx(pl.LID_T + pl.LID_LIP, abs=1e-6)
    assert lo[2] <= put_together["z_lid"] + 1e-6, "the lip of the lid does not go down the ring"


def test_the_stub_of_the_carrier_comes_through_the_lid():
    a = pl.assembly()
    names = {name: m for name, m in a["placed"]}
    _lo, hi = bbox(names["Planetary gearbox - carrier"])
    assert hi[2] == pytest.approx(a["z_top"], abs=1e-6)
    assert a["z_top"] == pytest.approx(a["height"])


# ------------------------------------------------------------------ the numbers of the dialog

def test_the_summary_says_the_same_numbers_as_the_assembly():
    n, a = pl.summary(**BASE), pl.assembly(**BASE)
    assert n["ratio"] == pytest.approx(a["ratio"])
    assert n["od"] == pytest.approx(a["od"])
    assert n["height"] == pytest.approx(a["height"])
    rows = dict(n["rows"])
    assert rows["Ratio"] == f"1 : {a['ratio']:.3f}"
    assert rows["Diameter over the housing"] == f"{a['od']:.2f} mm"
    assert n["line"].startswith("Sun ")


def test_a_two_stage_summary_shows_a_row_per_stage():
    rows = pl.summary(stages=2, ratio=12.0)["rows"]
    labels = [label for label, _value in rows]
    assert "Stage 1" in labels and "Stage 2" in labels
    assert labels.count("Centre distance") == 2


def test_a_number_out_of_range_is_made_the_nearest_it_can():
    assert numbers(module=99.0)["od"] == numbers(module=pl.MODULE_MAX)["od"]
    assert numbers(planets=9)["line"] == numbers(planets=pl.PLANETS_MAX)["line"]
    assert numbers(planets=1)["line"] == numbers(planets=pl.PLANETS_MIN)["line"]
    assert numbers(ratio=1.05)["ratio"] == numbers(ratio=1.2)["ratio"] == 2.25
    assert numbers(width=0.5)["height"] == numbers(width=pl.WIDTH_MIN)["height"]
    assert numbers(shaft=0.5)["od"] == numbers(shaft=pl.SHAFT_MIN)["od"]


@pytest.mark.parametrize("over", (dict(ratio="five"), dict(module="fine"), dict(planets="three"),
                                 dict(width="wide"), dict(shaft=None)))
def test_a_value_that_is_not_a_number_is_refused(over):
    with pytest.raises(ValueError):
        numbers(**over)


def test_a_gearbox_of_three_stages_is_refused():
    with pytest.raises(ValueError):
        numbers(stages=3)
    with pytest.raises(ValueError):
        numbers(stages=0)
    assert numbers(stages=2)["ratio"] > numbers(stages=1)["ratio"]


def test_an_impossible_input_or_output_is_refused():
    with pytest.raises(ValueError):
        numbers(input="square")
    with pytest.raises(ValueError):
        numbers(output="coupling")


def test_a_shaft_that_eats_the_sun_is_refused():
    with pytest.raises(ValueError) as exc:
        numbers(shaft=12.0)
    assert "sun" in str(exc.value)


def test_a_motor_stands_on_a_sun_that_is_big_enough_to_carry_it():
    """The search starts at a sun the plate of a NEMA 17 fits on, so a motor is not refused."""
    n = numbers(input=pl.INPUT_MOTOR)
    st = geometry(input=pl.INPUT_MOTOR)["stages"][0]
    assert n["ratio"] == pytest.approx(5.0)
    assert st["r_sun"] - 1.25 * st["module"] >= 0.5 * pl.MOTOR_BOSS + pl.MOTOR_LAND
    worst, who = overlaps(pl.assembly(input=pl.INPUT_MOTOR)["placed"])
    assert worst < RUB, f"{who[0]} and {who[1]} intersect by {worst:.4f} mm3"


def test_a_shaft_that_leaves_no_material_in_the_sun_is_refused():
    with pytest.raises(ValueError) as exc:
        numbers(module=pl.MODULE_MIN)        # a sun of 6 mm cannot hold a shaft of 5 mm
    assert "sun" in str(exc.value)


def test_a_planet_that_cannot_carry_its_pin_is_refused():
    """A fine module with a small ratio gives planets too small to hold the pin they turn on."""
    with pytest.raises(ValueError) as exc:
        numbers(module=pl.MODULE_MIN, shaft=pl.SHAFT_MIN, ratio=3.0)
    assert "pin" in str(exc.value)
    assert numbers(module=pl.MODULE_MIN, shaft=pl.SHAFT_MIN, ratio=5.0)


# ------------------------------------------------------------------ in the window

def _mesh(m):
    placed = m.to_mesh()
    return np.asarray(placed.vert_properties)[:, :3], np.asarray(placed.tri_verts), 0


def pump_until(predicate, timeout_ms=30000):
    """Spin the event loop until `predicate()` holds or the time is up; returns its value."""
    deadline = time.monotonic() + timeout_ms / 1000.0
    while not predicate() and time.monotonic() < deadline:
        _app.processEvents()
        time.sleep(0.005)
    return predicate()


def test_the_gearbox_comes_into_the_model_as_one_undo_step(win):
    wanted = pl.gearbox(**BASE)
    steps = len(win.doc.undo_stack)
    win.make_planetary_gearbox_model(dict(BASE))
    assert pump_until(lambda: len(win.doc.groups) == 7), "the gearbox did not come in"
    assert len(win.doc.undo_stack) == steps + 1, "the gearbox is not one undo step"
    assert [g.name for g in win.doc.groups] == [name for name, _m in wanted]
    assert pump_until(lambda: all(g.ents.to_manifold().volume() > 0.0 for g in win.doc.groups))
    for (name, m), group in zip(wanted, win.doc.groups):
        got = group.ents.to_manifold()
        assert got.status() == mf.Error.NoError, name
        assert got.volume() == pytest.approx(m.volume(), rel=1e-3), f"{name} is not what was built"
    boxes = [np.asarray(g.bbox(), dtype=float) for g in win.doc.groups]
    bx, by, _bz = win.settings.bed_size
    assert min(b[0][2] for b in boxes) == pytest.approx(0.0), "the parts do not stand on the bed"
    assert min(b[0][0] for b in boxes) > 0.0
    assert max(b[1][0] for b in boxes) < bx
    assert max(b[1][1] for b in boxes) < by
    assert pump_until(lambda: "gearbox" in win.hint.text().lower()), win.hint.text()
    assert "1 : 5.000" in win.hint.text(), win.hint.text()
    win.doc.undo()
    assert win.doc.groups == []


def test_a_gearbox_stands_next_to_what_is_already_on_the_bed(win):
    win.settings.bed_size = (500.0, 500.0, 400.0)
    ops.group_from_manifold(win.doc, mf.Manifold.cube([50.0, 50.0, 50.0]).translate((25.0, 25.0,
                                                                                      25.0)),
                            "#cccccc", "Block")
    steps = len(win.doc.undo_stack)
    win.make_planetary_gearbox_model(dict(BASE))
    assert pump_until(lambda: len(win.doc.groups) == 8), win.hint.text()
    assert len(win.doc.undo_stack) == steps + 1, "the gearbox is not one undo step"
    boxes = [np.asarray(g.bbox(), dtype=float) for g in win.doc.groups]
    bx, by, _bz = win.settings.bed_size
    right = float(boxes[0][1][0])                        # the far side of the block
    assert max(b[1][0] for b in boxes) < bx, "the gearbox hangs over the bed"
    assert max(b[1][1] for b in boxes) < by
    gearboxes = [b for b in boxes if b[0][0] >= right]
    assert len(gearboxes) == 7, "the parts were not put next to the block"


def test_a_gearbox_with_no_room_left_next_to_the_model_is_refused(win):
    win.settings.bed_size = (250.0, 250.0, 250.0)
    ops.group_from_manifold(win.doc, mf.Manifold.cube([200.0, 200.0, 20.0]).translate((120.0, 25.0,
                                                                                       10.0)),
                            "#cccccc", "Plate")
    steps = len(win.doc.undo_stack)
    win.make_planetary_gearbox_model(dict(BASE))
    assert pump_until(lambda: "failed" in win.hint.text().lower()), win.hint.text()
    assert "room" in win.hint.text().lower(), win.hint.text()
    assert len(win.doc.groups) == 1
    assert len(win.doc.undo_stack) == steps


def test_a_two_stage_gearbox_comes_in_as_twelve_parts(win):
    win.settings.bed_size = (500.0, 500.0, 400.0)      # a dozen parts of a two-stage box are wide
    win.make_planetary_gearbox_model(dict(BASE, stages=2, ratio=12.0))
    assert pump_until(lambda: len(win.doc.groups) == 12), win.hint.text()
    assert win.doc.groups[5].name.endswith("carrier with the sun of the second stage")
    assert win.doc.groups[-1].name.endswith("lid")


def test_a_gearbox_that_cannot_be_built_leaves_the_model_as_it_was(win):
    steps = len(win.doc.undo_stack)
    win.make_planetary_gearbox_model(dict(BASE, shaft=12.0))
    assert pump_until(lambda: "failed" in win.hint.text().lower()), win.hint.text()
    assert win.doc.groups == [], "a refused gearbox was put in the model anyway"
    assert len(win.doc.undo_stack) == steps
    assert "gearbox" in win.hint.text().lower(), win.hint.text()


def test_a_gearbox_wider_than_the_bed_leaves_the_model_as_it_was(win):
    steps = len(win.doc.undo_stack)
    win.settings.bed_size = (40.0, 40.0, 40.0)
    win.make_planetary_gearbox_model(dict(BASE))
    assert pump_until(lambda: "failed" in win.hint.text().lower()), win.hint.text()
    assert "wide" in win.hint.text().lower(), win.hint.text()
    assert win.doc.groups == []
    assert len(win.doc.undo_stack) == steps


def test_the_gearbox_stands_between_the_knob_and_the_ball_joint_in_parts(win):
    win.set_mode("3d")
    menu = win.parts_category("Mechanical")
    assert win.a_planetary_gearbox in menu.actions()
    assert win.a_planetary_gearbox.text().replace("&", "").startswith("Planetary Gearbox")
    labels = [a.text().replace("&", "").replace("…", "") for a in win.flat_actions(menu)]
    assert labels.index("Planetary Gearbox") == labels.index("Knob") + 1
    assert labels.index("Print-in-Place Ball Joint") == labels.index("Planetary Gearbox") + 1


def test_the_dialog_starts_at_the_last_values_and_shows_the_wheels_it_found(win, monkeypatch):
    seen = {}

    def fill(dlg):
        seen["title"] = dlg.windowTitle()
        seen["start"] = [round(dlg.ratio.value(), 2), dlg.stages.currentData(),
                         round(dlg.module.value(), 2), int(dlg.planets.value()),
                         round(dlg.width.value(), 2), dlg.input.currentData(),
                         round(dlg.shaft.value(), 2), dlg.output.currentData()]
        seen["inputs"] = [dlg.input.itemData(i) for i in range(dlg.input.count())]
        seen["outputs"] = [dlg.output.itemData(i) for i in range(dlg.output.count())]
        seen["info"] = (dlg.info.text(), dlg.info.styleSheet())
        seen["ok"] = dlg.bb.button(QDialogButtonBox.Ok).isEnabled()
        return QDialog.Accepted

    set_settings(win, ratio=4.0, stages=1, module=1.5, planets=4, width=10.0,
                 input=pl.INPUT_D_SHAFT, shaft=6.0, output=pl.OUTPUT_D_BORE)
    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.planetary_gearbox_dialog()
    assert seen["title"] == "Planetary Gearbox"
    assert seen["start"] == [4.0, 1, 1.5, 4, 10.0, pl.INPUT_D_SHAFT, 6.0, pl.OUTPUT_D_BORE]
    assert seen["inputs"] == [pl.INPUT_ROUND, pl.INPUT_D_SHAFT, pl.INPUT_MOTOR]
    assert seen["outputs"] == [pl.OUTPUT_STUB, pl.OUTPUT_D_BORE]
    assert seen["info"][0].startswith("<i>") and seen["info"][1] == "", seen["info"]
    assert "Sun " in seen["info"][0] and "mm across the housing" in seen["info"][0]
    assert seen["ok"], "a gearbox that prints was blocked: " + seen["info"][0]
    # four planets make eight parts
    assert pump_until(lambda: len(win.doc.groups) == 8), win.hint.text()
    back = app_module.Settings()
    assert (back.planetary_ratio, back.planetary_stages) == (4.0, 1)
    assert back.planetary_module == pytest.approx(1.5)
    assert (back.planetary_planets, back.planetary_width) == (4, 10.0)
    assert back.planetary_input == pl.INPUT_D_SHAFT
    assert back.planetary_shaft == pytest.approx(6.0)
    assert back.planetary_output == pl.OUTPUT_D_BORE


def test_the_dialog_says_what_cannot_be_built_and_lets_the_rest_through(win, monkeypatch):
    seen = {}

    def fill(dlg):
        dlg.ratio.setValue(100.0)            # no single set reaches 1 : 100
        seen["far"] = (dlg.info.text(), dlg.info.styleSheet(),
                       dlg.bb.button(QDialogButtonBox.Ok).isEnabled())
        dlg.stages.setCurrentIndex(dlg.stages.findData(2))
        seen["two"] = (dlg.info.text(), dlg.info.styleSheet())
        dlg.stages.setCurrentIndex(dlg.stages.findData(1))
        dlg.ratio.setValue(5.0)
        dlg.shaft.setValue(12.0)             # a shaft that eats the sun
        seen["refused"] = (dlg.info.text(), dlg.info.styleSheet(),
                           dlg.bb.button(QDialogButtonBox.Ok).isEnabled())
        dlg.shaft.setValue(6.0)
        dlg.input.setCurrentIndex(dlg.input.findData(pl.INPUT_MOTOR))
        seen["motor"] = dlg.shaft.isEnabled()
        dlg.input.setCurrentIndex(dlg.input.findData(pl.INPUT_ROUND))
        seen["quiet"] = (dlg.info.text(), dlg.info.styleSheet())
        seen["final"] = dlg.options()
        return QDialog.Accepted

    set_settings(win)
    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.planetary_gearbox_dialog()
    assert "No set of wheels reaches" in seen["far"][0] and seen["far"][1], seen["far"]
    assert seen["far"][2], "a gearbox that prints was blocked by the warning"
    assert "1 : 100" in seen["far"][0] and "11.000" in seen["far"][0], seen["far"][0]
    assert seen["two"][1] == "", "two stages did not reach the ratio: " + seen["two"][0]
    assert not seen["refused"][2], "a shaft that eats the sun was not refused"
    assert "sun" in seen["refused"][0], seen["refused"][0]
    assert seen["motor"] is False, "the shaft stayed open for a motor"
    assert seen["quiet"][1] == "" and seen["quiet"][0].startswith("<i>"), seen["quiet"]
    assert seen["final"] == dict(BASE, shaft=6.0, input=pl.INPUT_ROUND)
    assert pump_until(lambda: len(win.doc.groups) == 7), "the dialog built nothing"
