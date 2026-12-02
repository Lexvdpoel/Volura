"""The bandpass box as boards: the two chambers, the baffle between them and the ports.

What is checked here is the box that is *built*, not the arithmetic of the module: the boards
are measured, the driver and the ducts are taken out of the chambers again, and what is left is
the net volume the alignment asked for. On top of that the holes: the cutout and its bolts on
the inner baffle, the mouth of every port in the wall of its own chamber, and nothing hanging
over a board.

Run with:  python -m pytest tests/test_speaker_bandpass_cab.py
"""
import math
import os
import sys
from dataclasses import replace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from volura import speaker_bandpass as bp  # noqa: E402
from volura import speaker_bandpass_cab as bc  # noqa: E402
from volura import speaker_box as sb  # noqa: E402
from volura.speaker_drivers import Driver, holes_note  # noqa: E402

#: the two alignments of the built-in 18", which is what a user of the dialog ends up with
FOURTH = bp.align(bp.Design("18DS115", kind="4th"))
SIXTH = bp.align(bp.Design("18DS115", kind="6th"))


def chamber_air(design, cab: dict, side: str) -> float:
    """litres, the air that is left in one chamber of the box that was built."""
    width, depth, _height = cab["inner"]
    out = width * depth * (cab["rear_h"] if side == "rear" else cab["front_h"]) * 1e-6
    if side == "rear":
        out -= design.driver.volume_displaced * design.count
    for port in cab["ports"]:
        if port["chamber"] == side:
            out -= bc.duct_litres(port["area"], port["count"], port["length"])
    return out


@pytest.mark.parametrize("design", (FOURTH, SIXTH))
def test_the_chambers_hold_what_the_alignment_asked_for(design):
    cab = bc.cabinet(design)
    for side, want in (("rear", design.vr), ("front", design.vf)):
        assert chamber_air(design, cab, side) == pytest.approx(want, rel=0.03)


def test_only_a_sixth_order_has_a_port_behind_the_baffle():
    assert [p["chamber"] for p in bc.cabinet(FOURTH)["ports"]] == ["front"]
    assert {p["chamber"] for p in bc.cabinet(SIXTH)["ports"]} == {"front", "rear"}


def test_the_inner_baffle_carries_the_cutout_and_its_bolts():
    items = {it["name"]: it for it in bc.design_panels(SIXTH)}
    loops = items["baffle"]["holes"]
    seat = SIXTH.driver.cutout + sb.CUT_CLEAR
    diameters = [float(np.max(q[:, 0]) - np.min(q[:, 0])) for q in loops]
    assert len(loops) == 1 + SIXTH.driver.bolts
    assert max(diameters) == pytest.approx(seat, abs=0.5)
    assert str(round(seat)) in items["baffle"]["note"]


def test_a_driver_without_bolts_gets_only_the_cutout():
    driver = replace(FOURTH.driver, bolts=0)
    design = FOURTH.with_(driver=driver)
    items = {it["name"]: it for it in bc.design_panels(design)}
    assert len(items["baffle"]["holes"]) == 1
    assert holes_note(driver) in bc.warnings(design)


def test_a_driver_without_a_cutout_is_sized_by_its_frame():
    design = FOURTH.with_(driver=replace(FOURTH.driver, cutout=0.0))
    cab = bc.cabinet(design)
    assert cab["inner"][0] == design.driver.frame + 2.0 * sb.BAFFLE_MARGIN


def test_a_port_longer_than_its_chamber_is_reported():
    design = FOURTH.with_(fb=20.0)       # a low tuning makes a tube no chamber can hold
    cab = bc.cabinet(design)
    port = cab["ports"][0]
    assert port["chamber"] == "front"
    assert not port["fits"]
    assert port["length"] >= cab["front_h"] - port["diameter"]
    assert any(f'{round(port["length"])}' in w for w in bc.warnings(design))


def test_the_ports_are_cut_in_the_wall_of_their_own_chamber():
    items = {it["name"]: it for it in bc.design_panels(SIXTH)}
    assert items["lid"]["holes"] and items["bottom"]["holes"]
    assert not items["front"]["holes"] and not items["left"]["holes"]
    fourth = {it["name"]: it for it in bc.design_panels(FOURTH)}
    assert not fourth["bottom"]["holes"]


@pytest.mark.parametrize("design", (FOURTH, SIXTH))
def test_every_board_holds_its_holes(design):
    items = bc.design_panels(design)
    assert [it["name"] for it in items] == list(sb.PANELS) + ["baffle"]
    assert all(it["fits"] for it in items)
    assert all(len(it["holes"]) == 0 for it in items
               if it["name"] not in ("baffle", "lid", "bottom"))


def test_the_cut_list_is_one_row_per_board():
    cab, rows = bc.cabinet(SIXTH), bc.cut_list(SIXTH)
    assert len(rows) == len(sb.PANELS) + 1
    assert all(r["thickness"] == cab["thickness"] and r["qty"] == 1 for r in rows)
    assert max(r["width"] for r in rows) == math.ceil(cab["outer"][0])
    assert max(r["height"] for r in rows) == math.ceil(cab["inner"][2])


def test_two_drivers_of_a_group_take_the_air_of_two():
    design = bp.rules(bp.Design("18DS115", kind="4th", count=2))
    cab = bc.cabinet(design)
    per_mm = cab["inner"][0] * cab["inner"][1] * 1e-6
    magnets = 2.0 * design.driver.volume_displaced
    assert cab["rear_h"] == math.ceil((design.vr + magnets) / per_mm)
    assert chamber_air(design, cab, "rear") == pytest.approx(design.vr, rel=0.03)


def test_a_driver_with_nothing_to_size_the_baffle_by_still_gives_a_box():
    bare = Driver(name="Bare", fs=30.0, qts=0.35, qes=0.5, qms=6.0, vas=80.0, sd=500.0,
                  xmax=6.0, re=5.0, le=1.0, pe=300.0)
    design = bp.rules(bp.Design(bare, kind="6th"))
    cab = bc.cabinet(design)
    assert cab["inner"][0] == 2.0 * sb.BAFFLE_MARGIN
    assert cab["rear_h"] > 0.0 and cab["front_h"] > 0.0
    assert {it["name"] for it in bc.design_panels(design) if not it["holes"]} >= {"baffle"}
    assert len(bc.cut_list(design)) == len(sb.PANELS) + 1


def test_a_design_straight_from_the_dialog_is_filled_in():
    cab = bc.cabinet(bp.Design("18DS115", kind="6th"))
    assert cab["rear_h"] > 0.0 and cab["front_h"] > 0.0
    assert {p["chamber"] for p in cab["ports"]} == {"front", "rear"}
