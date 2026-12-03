"""A passive radiator that is part of the cabinet: the hole it sits in, the room behind it and
the air it takes.

A radiator is a cone without a motor, and as a part of the box it behaves like a driver: it
has to be sawn, it needs room behind it to travel in, and it stands in the air of the box.
What is checked here, always against something outside the module:

*Nothing before it is chosen.* The physics is happy with the grams and the litres of a cone
nobody has bought, but the saw has to know the hole; without a name or a size the box stays
the sealed box of the alignment and the advice says that nothing is cut.
*The saw.* The seat and the bolts of every radiator lie in the flat of the panel that carries
them, with the drivers above the band they take in the front and the note of the panel telling
what was cut; a radiator in the side is spread over both walls.
*The 3D model.* Every radiator is a solid in the model, standing in the hole it was cut in and
not in the wood of a board nor in another radiator, whichever panel carries it.
*The air.* What stands inside the box is gone from the litres, and the box grows to give it
back, so the net air stays what the alignment asked for.
*The library.* The radiators read and write themselves back unchanged, and the data that are
needed to design with one are asked for.

Run with:  python -m pytest tests/test_speaker_passive_cab.py
"""
import math
import os
import sys
from dataclasses import replace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import manifold3d as mf  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from volura import speaker_box as sb  # noqa: E402
from volura.speaker_drivers import (KNOWN_RADIATORS, Driver, PassiveRadiator,  # noqa: E402
                                    computed_radiator_fs, default_radiator, find_radiator,
                                    known_radiators, radiators_from_json, radiators_to_json,
                                    radiator_fs, radiator_problems)

#: an 8" subwoofer with round numbers, small enough for a box that is quick to work out
DRV = Driver(name="Test 8", brand="Tested", size_inch=8.0, fs=30.0, qts=0.35, qes=0.4,
             qms=4.3, vas=30.0, sd=350.0, xmax=8.0, re=6.0, le=0.6, pe=200.0, spl=0.0,
             cutout=183.0, frame=200.0, depth=100.0, bolts=4, bolt_circle=165.0, bolt_d=5.5)

#: the 8" radiator Volura knows, as the fields of a design, with the bolt circle its maker's
#: page leaves out as a user would measure it
PR8 = replace(find_radiator("DS215-PR"), bolt_circle=200.0, bolt_d=6.0)
PR = dict(pr_sd=PR8.sd * 1e-4, pr_mms=PR8.mms, pr_vas=PR8.vas, pr_qms=PR8.qms,
          pr_xmax=PR8.xmax, pr_count=1)


def bare(vb=40.0, **changes) -> sb.Design:
    """a passive box with the data of a radiator, but without a radiator that is known to the
    saw: the box of the alignment, and nothing cut for the cone"""
    return sb.Design(DRV, box="passive", alignment="manual", vb=vb, power=100.0,
                     **{**PR, **changes})


def chosen(vb=40.0, **changes) -> sb.Design:
    """the same box with the 8" radiator picked, so the cabinet knows its hole"""
    return bare(vb=vb, **{
        "pr_model": PR8.name, "pr_cutout": PR8.cutout, "pr_frame": PR8.frame,
        "pr_depth": PR8.depth, "pr_bolts": PR8.bolts, "pr_bolt_circle": PR8.bolt_circle,
        "pr_bolt_d": PR8.bolt_d, **changes})


def _holes(ph: dict, key: str) -> list:
    """the round holes of one panel, as (x, y, radius); a circle is a polygon, so a hole cut
    `d` mm wide measures a hair less than `d` across"""
    return [(0.5 * (min(p[0] for p in loop) + max(p[0] for p in loop)),
             0.5 * (min(p[1] for p in loop) + max(p[1] for p in loop)),
             0.5 * (max(p[0] for p in loop) - min(p[0] for p in loop)))
            for loop in ph[key]["loops"]]


def _near(h, x: float, y: float, tol: float = 0.5) -> bool:
    return abs(h[0] - x) <= tol and abs(h[1] - y) <= tol


# ---------------------------------------------------------------- what is chosen

def test_a_radiator_nobody_chose_is_cut_in_nothing():
    d = bare()
    assert d.has_radiator and not d.has_radiator_shape
    assert sb.radiator_shape(d) == {}
    assert sb.radiator_displacement(d) == 0.0
    assert sb.radiator_places(d, (300.0, 300.0, 300.0), 18.0) == {}
    assert sb.radiator_room(d) == (0.0, 0.0)
    assert sb.radiator_room_note(d) == ""
    cab = sb.cabinet(d)
    assert cab["air"]["radiator"] == 0.0
    assert len(sb.driver_solids(d, cab)) == 1
    # the box is the sealed box of the alignment: same driver, same litres, same panels
    sealed = bare().with_(box="sealed")
    assert cab["inner"] == sb.cabinet(sealed)["inner"]
    assert not any("radiator seat" in str(v) for v in sb.panel_holes(d, cab).values())
    assert any("nothing is cut" in str(w) for w in sb.warnings(d))


@pytest.mark.parametrize("field", ["pr_model", "pr_cutout", "pr_frame", "pr_depth",
                                   "pr_bolts", "pr_bolt_circle", "pr_bolt_d"])
def test_one_word_about_the_radiator_is_enough_to_cut_it(field):
    d = bare(**{field: PR8.name if field == "pr_model" else 5.0})
    assert d.has_radiator_shape
    assert sb.radiator_shape(d)
    assert not any("nothing is cut" in str(w) for w in sb.warnings(d))


def test_a_box_without_a_radiator_at_all_says_nothing_about_one():
    d = bare(pr_mms=0.0)
    assert not d.has_radiator and not d.has_radiator_shape
    assert sb.radiator_shape(d) == {}
    assert not any("nothing is cut" in str(w) for w in sb.warnings(d))
    assert sb.radiator_shape(chosen().with_(box="sealed")) == {}


def test_the_sizes_of_the_hole_fall_back_on_the_driver():
    sh = sb.radiator_shape(bare(pr_model="as my driver"))
    drv = DRV
    assert sh["cutout"] == pytest.approx(drv.cutout)
    assert sh["frame"] == pytest.approx(drv.frame)
    assert sh["seat"] == pytest.approx(drv.cutout + sb.CUT_CLEAR)
    assert sh["bolts"] == drv.bolts and sh["bolt_circle"] == pytest.approx(drv.bolt_circle)
    assert sh["depth"] == pytest.approx(sb.PR_DEPTH)     # a magnet is no diaphragm
    assert sh["clear"] == pytest.approx(sh["depth"] + sh["travel"])
    # a radiator of its own says its own numbers
    sh = sb.radiator_shape(chosen())
    assert sh["cutout"] == pytest.approx(PR8.cutout) and sh["frame"] == pytest.approx(PR8.frame)
    assert sh["depth"] == pytest.approx(PR8.depth) and sh["model"] == PR8.name
    assert sh["count"] == 1 and sh["side"] == "front"


def test_the_side_and_the_number_of_radiators_are_kept_sane():
    assert chosen(pr_side="side").pr_side == "side"
    assert chosen(pr_side="ceiling").pr_side == "front"
    assert sb.clamp(chosen(pr_side="ceiling")).pr_side == "front"
    assert sb.radiator_shape(chosen(pr_count=0))["count"] == sb.PR_COUNT_MIN
    assert sb.radiator_shape(chosen(pr_count=99))["count"] == sb.PR_COUNT_MAX


# ---------------------------------------------------------------- the saw

def test_a_chosen_radiator_is_cut_in_the_baffle_under_the_drivers():
    d = chosen()
    cab = sb.cabinet(d)
    lay = sb.driver_layout(d, cab["inner"][0], cab["inner"][2], None, cab["inner"])
    assert lay["radiator"]
    got = sb.radiator_places(d, cab["inner"], cab["thickness"], lay)
    assert [(k, len(p)) for k, p in got["groups"]] == [("front", 1)]
    rx, ry = got["groups"][0][1][0]
    assert lay["radiator"][0] == pytest.approx((rx, ry), abs=1e-6)
    assert ry < lay["drivers"][0][1]              # the radiator lies under the cone
    holes = _holes(sb.panel_holes(d, cab), "front")
    seat = [h for h in holes if _near(h, rx, ry) and h[2] > 10.0]
    assert len(seat) == 1
    assert seat[0][2] == pytest.approx(0.5 * got["shape"]["seat"], abs=0.1)
    bolts = [h for h in holes if h[2] < 10.0 and math.hypot(h[0] - rx, h[1] - ry)
             == pytest.approx(0.5 * PR8.bolt_circle, abs=1.0)]
    assert len(bolts) == PR8.bolts                # one per corner of the frame
    note = sb.panel_holes(d, cab)["front"]["note"]
    assert "radiator seat" in note
    assert all(it["fits"] for it in sb.design_panels(d))


def test_the_baffle_makes_room_for_a_radiator_only_in_the_front():
    d = chosen()
    need_front = sb.driver_layout(d)["need"]
    assert need_front[1] > sb.driver_layout(bare())["need"][1]
    for side in ("side", "back"):
        assert sb.driver_layout(d.with_(pr_side=side))["need"] == sb.driver_layout(bare())["need"]
    # the band is enough room for the frame of the radiator, and every one stands in it
    sh = sb.radiator_shape(chosen(pr_count=3))
    lay = sb.driver_layout(chosen(pr_count=3), 400.0, 900.0)
    assert lay["need"][0] >= 3 * sh["od"] + 2 * sb.BAFFLE_MARGIN
    assert len(lay["radiator"]) == 3
    xs = [cx for cx, _cy in lay["radiator"]]
    assert xs == sorted(xs)


def test_the_holes_of_every_radiator_stay_in_the_flat_of_their_panel():
    for side in sb.PR_SIDES:
        for count in (1, 2):
            d = chosen(vb=120.0, pr_side=side, pr_count=count)
            bad = [it["label"] for it in sb.design_panels(d) if not it["fits"]]
            assert not bad, f"{side} {count}: {bad}"


def test_the_side_walls_share_the_radiators_between_them():
    d = chosen(vb=120.0, pr_side="side", pr_count=4)
    got = sb.radiator_places(d, (400.0, 240.0, 800.0), 18.0)
    assert [(k, len(p)) for k, p in got["groups"]] == [("left", 2), ("right", 2)]
    ph = sb.panel_holes(d, sb.cabinet(d))
    assert "radiator seat" in ph["left"]["note"] and "radiator seat" in ph["right"]["note"]
    # in a box with walls deep enough they all stand one behind the other on the left
    got = sb.radiator_places(d, (400.0, 950.0, 800.0), 18.0)
    assert [(k, len(p)) for k, p in got["groups"]] == [("left", 4)]
    # and two of them always fit on the wall of a box that is deep enough
    got = sb.radiator_places(chosen(pr_side="side", pr_count=2), (400.0, 600.0, 800.0), 18.0)
    assert [(k, len(p)) for k, p in got["groups"]] == [("left", 2)]
    assert all(it["fits"] for it in sb.design_panels(
        chosen(vb=120.0, pr_side="side", pr_count=2)))


def test_a_radiator_in_the_back_shares_its_note_with_the_terminal_plate():
    d = chosen(terminal=60.0, pr_side="back")
    ph = sb.panel_holes(d, sb.cabinet(d))
    assert "terminal plate" in ph["back"]["note"] and "radiator seat" in ph["back"]["note"]
    assert any(abs(h[2] - 0.5 * (PR8.cutout + sb.CUT_CLEAR)) < 0.1 for h in _holes(ph, "back"))


def test_the_terminal_plate_makes_room_for_a_radiator_in_the_back():
    """The plate and the radiator are cut in the same wall: overlapping holes saw a panel that is
    wrong in the middle, so the plate goes down to the bottom margin and the radiators stand above
    it. Without a radiator in that wall the plate stays a quarter up the wall, where it is used to
    be."""
    for count in (1, 2):
        for terminal in (0.0, 70.0, 200.0):
            d = chosen(vb=40.0, pr_side="back", pr_count=count, terminal=terminal)
            cab = sb.cabinet(d)
            what = f"{count} radiator, plate {terminal}"
            assert all(it["fits"] for it in sb.design_panels(d)), what
            ph = sb.panel_holes(d, cab)
            assert ("terminal plate" in ph["back"]["note"]) == (terminal > 0.0), what
            py = sb._plate_place(d, cab["inner"][2])
            seat = 0.5 * sb.radiator_shape(d)["seat"]
            for _key, places in sb.radiator_places(d, cab["inner"], cab["thickness"])["groups"]:
                for _cx, cy in places:
                    assert cy - seat >= py + 0.5 * terminal - 1e-6, what
            if terminal > 0.0:
                assert py == pytest.approx(sb.BAFFLE_MARGIN + 0.5 * terminal), what
    for side in ("front", "side"):
        d = chosen(pr_side=side)
        cab = sb.cabinet(d)
        assert sb._plate_place(d, cab["inner"][2]) == pytest.approx(0.25 * cab["inner"][2])
    assert sb._plate_place(chosen(terminal=0.0), 400.0) == 0.0


def test_a_box_too_shallow_for_the_radiator_in_its_wall_says_so():
    # the box grows for a radiator that stands in one of its walls, so a free design is never
    # too small for the hole
    for side in sb.PR_SIDES:
        assert all(it["fits"] for it in sb.design_panels(chosen(vb=6.0, pr_side=side)))
    # a front the user locked in cannot grow, and then the wall that carries the hole says so
    stuck = chosen(vb=6.0, pr_side="side", shape="lock", lock_width=180.0, lock_height=180.0,
                   pr_cutout=400.0, pr_frame=420.0)
    assert [it["label"] for it in sb.design_panels(stuck) if not it["fits"]]
    assert any("do not fit" in str(w) for w in sb.warnings(stuck))


def test_a_brace_does_not_stand_in_the_way_of_a_radiator():
    for side in ("front", "side", "back"):
        d = chosen(vb=120.0, pr_side=side)
        cab = sb.cabinet(d)
        lay = sb._baffle_layout(cab, cab["inner"][0], cab["inner"][2])
        free = sb._brace_free(d, cab["mouth_port"], lay, cab["inner"], cab["thickness"])
        od = sb.radiator_shape(d)["od"]
        for _key, places in sb.radiator_places(d, cab["inner"], cab["thickness"],
                                               lay)["groups"]:
            for _cx, cy in places:
                assert all(cy < a - 0.5 * od or cy > b + 0.5 * od for a, b in free)


# ---------------------------------------------------------------- the model

def test_every_radiator_stands_in_the_model_where_it_was_cut():
    for side in sb.PR_SIDES:
        d = chosen(vb=120.0, pr_side=side, pr_count=2)
        cab = sb.cabinet(d)
        t = cab["thickness"]
        bw, _bd, _bh = cab["inner"]
        lay = sb._baffle_layout(cab, bw, _bh)
        got = sb.radiator_places(d, cab["inner"], t, lay)
        solids = dict(sb.driver_solids(d, cab))
        names = [n for n in solids if n.startswith("Radiator")]
        assert len(names) == 2
        # the plane of every panel in the space of the model, back to the plane of the panel
        back = {"front": lambda lo, hi: (0.5 * (lo[0] + hi[0]) - t, 0.5 * (lo[2] + hi[2]) - t),
                "left": lambda lo, hi: (0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2]) - t),
                "right": lambda lo, hi: (0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2]) - t),
                "back": lambda lo, hi: (bw + t - 0.5 * (lo[0] + hi[0]),
                                        0.5 * (lo[2] + hi[2]) - t)}
        i = 0
        for key, places in got["groups"]:
            for cx, cy in places:
                i += 1
                box = np.asarray(solids[f"Radiator {i}"].bounding_box(), dtype=float)
                px, pz = back[key](box[:3], box[3:])
                assert px == pytest.approx(cx, abs=1e-6)
                assert pz == pytest.approx(cy, abs=1e-6)


#: a 12" box, so that the matrix below also holds when the driver is much bigger than the cone
DRV12 = Driver(name="Test 12", brand="Tested", size_inch=12.0, fs=25.0, qts=0.32, qes=0.45,
               qms=4.0, vas=90.0, sd=800.0, xmax=10.0, re=5.0, le=1.2, pe=300.0, spl=0.0,
               cutout=283.0, frame=300.0, depth=140.0, bolts=8, bolt_circle=270.0, bolt_d=6.5)


def _with(drv: Driver, rad: PassiveRadiator, side: str, count: int) -> sb.Design:
    """the aligned box of `drv`, tuned with `count` radiators of the library in the panel `side`"""
    return sb.align(sb.Design(drv, box="passive", alignment="manual", vb=40.0, power=100.0,
                              pr_sd=rad.sd * 1e-4, pr_mms=rad.mms, pr_vas=rad.vas,
                              pr_qms=rad.qms, pr_xmax=rad.xmax, pr_side=side,
                              pr_count=count, pr_model=rad.name, pr_cutout=rad.cutout,
                              pr_frame=rad.frame, pr_depth=rad.depth, pr_bolts=rad.bolts,
                              pr_bolt_circle=rad.bolt_circle, pr_bolt_d=rad.bolt_d))


def _share(a, b) -> float:
    """mm3, the volume two solids have in common; 0 when they only touch"""
    return mf.Manifold.batch_boolean([a, b], mf.OpType.Intersect).volume()


@pytest.mark.parametrize("drv", (DRV, DRV12), ids=("8 inch", "12 inch"))
def test_no_radiator_stands_in_the_wood_of_a_board_or_in_another_radiator(drv):
    """Every radiator Volura knows, one and two of them, in the front, in a side and in the
    back: what is sawn and what is modelled have to agree, so the dummy of a radiator may not
    stand in the wood of a board - a hole that is not cut - nor in another radiator, and the
    hole is cut in the panel that was picked for it. A centimetre cubed may still be found
    between them: a round hole is a polygon and so is a cone."""
    for rad in KNOWN_RADIATORS:
        for side in sb.PR_SIDES:
            for count in (1, 2):
                d = _with(drv, rad, side, count)
                what = f"{drv.name} {rad.name} {side} {count}"
                cab = sb.cabinet(d)
                assert all(it["fits"] for it in sb.design_panels(d)), what
                boards = list(zip([it["name"] for it in sb.design_panels(d)],
                                  sb.cabinet_manifolds(d)))
                parts = [(n, m) for n, m in sb.driver_solids(d, cab)
                         if n.startswith("Radiator")]
                assert len(parts) == count, what
                for name, board in boards:
                    for pname, part in parts:
                        assert _share(board, part) < 1e3, f"{what}: {name} / {pname}"
                for i, (an, a) in enumerate(parts):
                    for bn, b in parts[i + 1:]:
                        assert _share(a, b) < 1e3, f"{what}: {an} / {bn}"
                ph = sb.panel_holes(d, cab)
                cut = [k for k, v in ph.items() if "radiator seat" in v["note"]]
                want = {"front": ("front",), "back": ("back",),
                        "side": ("left", "right")}[side]
                assert cut and set(cut) <= set(want), what


def test_a_radiator_without_a_hole_is_not_in_the_model():
    assert [n for n, _m in sb.driver_solids(bare())] == ["Woofer"]


# ---------------------------------------------------------------- the air

def test_a_radiator_takes_the_air_it_stands_in():
    d = chosen()
    one = sb.radiator_displacement(d)
    assert one > 0.0
    area = math.pi / 4.0 * ((PR8.cutout + sb.CUT_CLEAR) / 1000.0) ** 2
    assert one == pytest.approx(0.4 * area * (PR8.depth / 1000.0) * 1000.0)
    assert sb.radiator_displacement(d.with_(pr_count=3)) == pytest.approx(3 * one)
    assert sb.radiator_displacement(d.with_(pr_depth=2 * PR8.depth)) > one
    assert sb.radiator_displacement(bare()) == 0.0
    assert sb.radiator_displacement(d.with_(box="vented", fb=40.0)) == 0.0


def test_the_box_gives_the_radiator_its_air_back():
    """the litres the alignment asked for stay; a row of them across the baffle can ask for
    a bigger box than that, but never for a smaller one"""
    for side in sb.PR_SIDES:
        for count in (1, 3):
            cab = sb.cabinet(chosen(pr_side=side, pr_count=count))
            assert cab["air"]["net"] >= 40.0 - 0.5
            assert cab["air"]["radiator"] > 0.0
            assert (cab["air"]["gross"] - cab["air"]["net"]
                    - cab["air"]["radiator"]) > 0.0     # it is only a part of what stands in it
    for side in ("side", "back"):                       # in a wall they cost the baffle nothing
        assert sb.cabinet(chosen(pr_side=side, pr_count=3))["air"]["net"] == \
            pytest.approx(40.0, abs=0.5)
    # three of them under the driver do not fit in 40 litres: the front grows as wide as they are
    big = sb.cabinet(chosen(pr_side="front", pr_count=3))
    assert big["inner"][0] >= 3 * sb.radiator_shape(chosen())["od"] + 2 * sb.BAFFLE_MARGIN


def test_the_room_a_radiator_needs_is_what_the_panel_can_give():
    d = chosen(vb=120.0)
    cab = sb.cabinet(d)
    sh = sb.radiator_shape(d)
    want = sh["clear"] + sb.BRACE_CLEAR
    bw, bd, bh = cab["inner"]
    assert sb.radiator_room(d, cab) == (pytest.approx(want), pytest.approx(bd))
    assert sb.radiator_room(d.with_(pr_side="side"), cab)[1] == pytest.approx(bw)
    got = sb.radiator_room(d.with_(pr_side="back"), cab)[1]
    assert got == pytest.approx(bd - DRV.depth - sb.DRIVER_CLEAR)
    assert sb.radiator_room_note(d, cab) == ""
    deep = chosen(vb=120.0, pr_depth=500.0)
    assert deep.pr_xmax + 500.0 + sb.BRACE_CLEAR > sb.cabinet(deep)["inner"][1]
    assert "travel" in sb.radiator_room_note(deep)
    assert any("travel" in str(w) for w in sb.warnings(deep))


# ---------------------------------------------------------------- the list of radiators

def test_the_known_radiators_are_whole():
    assert len(KNOWN_RADIATORS) >= 3
    assert {r.size_inch for r in KNOWN_RADIATORS} >= {6.5, 8.0, 10.0, 12.0}
    for r in KNOWN_RADIATORS:
        assert radiator_problems(r) == []
        assert r.cutout > 0.0 and r.frame > r.cutout and r.depth > 0.0
        assert r.source and r.brand  # a maker's figures, never a guess
    assert known_radiators() == list(KNOWN_RADIATORS)
    known_radiators()[0].name = "changed"
    assert KNOWN_RADIATORS[0].name != "changed"


@pytest.mark.parametrize("radiator", KNOWN_RADIATORS, ids=lambda r: r.name)
def test_the_mass_and_the_spring_of_every_built_in_give_its_datasheet_fs(radiator):
    assert computed_radiator_fs(radiator) == pytest.approx(radiator.fs, rel=0.10)


def test_a_radiator_without_a_bolt_circle_drills_no_holes_of_the_driver():
    shape = sb.radiator_shape(chosen(pr_bolt_circle=0.0, pr_bolt_d=0.0))
    assert DRV.bolt_circle > 0.0  # the driver has a pattern the radiator must not borrow
    assert shape["bolts"] == 5 and shape["bolt_circle"] == 0.0


def test_a_radiator_is_found_by_name_and_otherwise_is_the_generic_one():
    assert find_radiator("DS215-PR").cutout == pytest.approx(180.0)
    assert find_radiator("nothing like it") is None
    mine = PassiveRadiator(name="Mine", mms=40.0, vas=30.0, sd=200.0)
    assert find_radiator("Mine") is None
    assert find_radiator("Mine", [mine]).mms == pytest.approx(40.0)
    assert default_radiator().name == "DS215-PR"
    assert "DS215-PR" in default_radiator().label


def test_the_library_writes_itself_and_reads_itself_back():
    text = radiators_to_json(list(KNOWN_RADIATORS) + [PR8])
    back = radiators_from_json(text)
    assert [r.to_dict() for r in back] == [r.to_dict() for r in KNOWN_RADIATORS] + [PR8.to_dict()]


@pytest.mark.parametrize("text", ["", "   ", "not json", "[]", "{}", "[null, 3]",
                                  '[{"mms": 40}]'])
def test_unusable_text_in_the_setting_is_no_library(text):
    assert radiators_from_json(text) == []


def test_one_bad_field_does_not_lose_a_radiator():
    r = PassiveRadiator.from_dict({"name": "Sloppy", "mms": "120,5", "vas": "40",
                                   "bolts": "4.9", "sd": "nonsense", "nonsense": 1})
    assert r.name == "Sloppy"
    assert r.mms == pytest.approx(0.0) or r.mms == pytest.approx(120.5)
    assert r.vas == pytest.approx(40.0)
    assert r.sd == pytest.approx(0.0)
    assert r.bolts == 4
    assert PassiveRadiator.from_dict({}).to_dict() == PassiveRadiator().to_dict()


def test_the_resonance_of_a_radiator_follows_from_its_mass_and_its_spring():
    """fs = 1 / (2 pi sqrt(Mms Cms)) with Cms = Vas / (rho c^2 Sd^2), all in SI units"""
    rho, c = 1.204, 343.0
    cms = (PR8.vas / 1000.0) / (rho * c ** 2 * (PR8.sd / 10000.0) ** 2)
    check = 1.0 / (2.0 * math.pi * math.sqrt(PR8.mms / 1000.0 * cms))
    assert radiator_fs(PR8) > 0.0
    assert computed_radiator_fs(PR8) == pytest.approx(check, rel=0.01)
    assert radiator_fs(replace(PR8, fs=25.0)) == pytest.approx(25.0)
    assert computed_radiator_fs(replace(PR8, mms=0.0)) == 0.0
    assert radiator_fs(replace(PR8, mms=0.0, fs=0.0)) == 0.0
    assert "DS215-PR" in PR8.label and f"{radiator_fs(PR8):g}" in PR8.label


def test_the_data_a_radiator_needs_are_asked_for():
    assert radiator_problems(PR8) == []
    assert len(radiator_problems(replace(PR8, name="  "))) == 1
    assert len(radiator_problems(replace(PR8, sd=0.0))) == 1
    assert len(radiator_problems(replace(PR8, mms=0.0))) == 1
    assert len(radiator_problems(replace(PR8, vas=0.0))) == 1
    assert len(radiator_problems(
        replace(PR8, name="", mms=0.0, vas=0.0, sd=0.0))) == 4
    # a sheet that gives a resonance the mass and the spring do not give is called out
    assert len(radiator_problems(replace(PR8, fs=2.0 * radiator_fs(PR8)))) == 1
    assert radiator_problems(replace(PR8, fs=round(radiator_fs(PR8), 3))) == []


def test_the_summary_says_which_panel_carries_the_radiator():
    rows = dict(sb.summary(chosen(pr_side="back")))
    assert "back" in rows["Radiator panel"] and PR8.name in rows["Radiator panel"]
    assert "Radiator panel" not in dict(sb.summary(bare()))
