"""The bandpass box as boards: the two chambers, the baffle between them and the ports.

What is checked here is the box that is *built*, not the arithmetic of the module: the boards
are measured, the driver and the ducts are taken out of the chambers again, and what is left is
the net volume the alignment asked for. On top of that the holes: the cutout and its bolts on
the inner baffle, the mouth of every port in the wall of its own chamber, and the screws that
hold the lid down, since the lid is the service panel. Finally the 3D model and the sheet:
the boards as solids with their holes cut through, the drivers of a group standing in their
seats, and every board of the box on the drawing.

Run with:  python -m pytest tests/test_speaker_bandpass_cab.py
"""
import math
import os
import sys
from dataclasses import replace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import manifold3d as mf  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from volura import boxgen  # noqa: E402
from volura import speaker_bandpass as bp  # noqa: E402
from volura import speaker_bandpass_cab as bc  # noqa: E402
from volura import speaker_box as sb  # noqa: E402
from volura import speaker_horn as sh  # noqa: E402
from volura.speaker_drivers import Driver, holes_note  # noqa: E402
from volura.vector2d import default_layer_names, polygon_area  # noqa: E402

#: the two alignments of the built-in 18", which is what a user of the dialog ends up with
FOURTH = bp.align(bp.Design("18DS115", kind="4th"))
SIXTH = bp.align(bp.Design("18DS115", kind="6th"))

#: a 6th order of the same driver whose both ports are short enough for their chamber, so the
#: box has nothing to complain about: the front volume is big enough to lift the driver out
#: through the lid and the rear tube stays under the magnet
FITTED = bp.align(bp.Design("18DS115", kind="6th", vf=64.0, af=0.0008, ar=0.02))

#: the same box with a rear port that fits the chamber but not the magnet above it
HEAVY = bp.align(bp.Design("18DS115", kind="6th", vf=64.0, af=0.0008, ar=0.025))

#: a 4th order whose port is narrow enough to be a short tube that its chamber holds
TIGHT = bp.align(bp.Design("18DS115", kind="4th", af=0.0003))


def rear_port(cab: dict) -> dict:
    """The port of the rear chamber of a box that has one."""
    return next(p for p in cab["ports"] if p["chamber"] == "rear")


def width(loop) -> float:
    """mm, how wide a loop is; every round hole is drawn as a circle, so that is its diameter."""
    q = np.asarray(loop, dtype=float)
    return float(q[:, 0].max() - q[:, 0].min())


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
    items = {it["name"]: it for it in bc.design_panels(design)}
    assert list(items) == list(sb.PANELS) + ["baffle"]
    assert all(it["fits"] for it in items.values())
    assert items["baffle"]["holes"] and items["lid"]["holes"]
    for name in ("front", "back", "left", "right"):
        assert not items[name]["holes"], f"{name} should be a plain board"


def test_the_lid_is_the_service_panel_of_the_box():
    """Nothing is cut in the walls: the box is opened from the top, and the drivers go out of
    their seats upwards through the front chamber."""
    cab = bc.cabinet(SIXTH)
    t, wide, high = cab["thickness"], cab["outer"][0], cab["outer"][1]
    items = {it["name"]: it for it in bc.design_panels(SIXTH)}
    dia = sh.SERVICE_SCREW_D + sb.BOLT_CLEAR
    screws = [q for q in items["lid"]["holes"]
              if width(q) == pytest.approx(dia, abs=0.2)]
    assert screws and items["lid"]["fits"]
    for q in screws:                      # every screw goes into the middle of a wall
        edge = min(q[:, 0].min(), q[:, 1].min(), wide - q[:, 0].max(), high - q[:, 1].max())
        assert edge + 0.5 * dia == pytest.approx(0.5 * t, abs=0.2)
    side = sorted(float(np.mean(q[:, 1])) for q in screws
                  if float(np.mean(q[:, 0])) == pytest.approx(0.5 * t, abs=1.0))
    assert len(side) >= 2                 # a side is never held by one screw only
    assert max(b - a for a, b in zip(side, side[1:])) <= bc.SCREW_SPACING + 1e-6
    # the mouth of the front port is still in that lid, and the note says how to close it
    assert any(width(q) == pytest.approx(cab["ports"][0]["diameter"], rel=0.01)
               for q in items["lid"]["holes"])
    assert "gasket" in items["lid"]["note"] and "never glue it" in items["lid"]["note"]


def test_a_box_needs_no_screw_in_a_corner_twice():
    """A board smaller than the spacing of the screws is still screwed down, without two holes
    in one place."""
    for wide, high in ((66.0, 66.0), (200.0, 60.0), (1951.0, 1951.0)):
        pts = bc._edge_screws(wide, high, sb.THICKNESS)
        assert len(pts) == len(set(pts))
        assert all(0.5 * sb.THICKNESS - 1e-6 <= min(x, y, wide - x, high - y)
                   <= 0.5 * sb.THICKNESS + 1e-6 for x, y in pts)
        assert len(pts) >= 4
    # a lid that is narrower than the screws is held by one of them, not by two in one place
    assert bc._edge_screws(20.0, 20.0, sb.THICKNESS) == [(0.5 * sb.THICKNESS,
                                                          0.5 * sb.THICKNESS)]


def test_the_screws_of_a_long_lid_are_kept_within_the_spacing():
    for wide, high in ((526.0, 526.0), (1951.0, 700.0)):
        pts = bc._edge_screws(wide, high, sb.THICKNESS)
        edge = 0.5 * sb.THICKNESS
        for x in (edge, wide - edge):       # every wall is held all along its length
            line = sorted(q[1] for q in pts if q[0] == pytest.approx(x))
            assert len(line) >= 2
            assert max(b - a for a, b in zip(line, line[1:])) <= bc.SCREW_SPACING + 1e-6
        for y in (edge, high - edge):
            line = sorted(q[0] for q in pts if q[1] == pytest.approx(y))
            assert len(line) >= 2
            assert max(b - a for a, b in zip(line, line[1:])) <= bc.SCREW_SPACING + 1e-6


def test_the_cut_list_is_one_row_per_board():
    cab, rows = bc.cabinet(SIXTH), bc.cut_list(SIXTH)
    assert len(rows) == len(sb.PANELS) + 1               # the walls, the lid and the baffle
    assert all(r["thickness"] == cab["thickness"] and r["qty"] == 1 for r in rows)
    assert max(r["width"] for r in rows) == math.ceil(max(cab["outer"][:2]))
    assert max(r["height"] for r in rows) == math.ceil(cab["inner"][2])
    assert sum("gasket" in r["note"] for r in rows) == 1  # only the lid is the service panel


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
    assert "service" not in {it["name"] for it in bc.design_panels(design)}
    assert bc.design_panels(design)[-2]["name"] == "lid"      # it is there to be taken off
    assert rear_port(cab)["magnet"] is False        # nothing hangs down, so nothing is in the way
    mans = bc.cabinet_manifolds(design)
    assert len(mans) == len(bc.design_panels(design))
    assert sum(m.volume() for m in mans) > 0.0


def test_a_design_straight_from_the_dialog_is_filled_in():
    cab = bc.cabinet(bp.Design("18DS115", kind="6th"))
    assert cab["rear_h"] > 0.0 and cab["front_h"] > 0.0
    assert {p["chamber"] for p in cab["ports"]} == {"front", "rear"}


def test_a_bolt_circle_of_no_bolts_still_spaces_the_seat():
    design = FOURTH.with_(driver=replace(FOURTH.driver, frame=0.0, bolts=0))
    cab = bc.cabinet(design)
    loops = bc.panel_holes(cab)["baffle"]["loops"]
    assert len(loops) == 1                              # no bolts to drill either
    assert max(float(np.max(q[:, 0]) - np.min(q[:, 0])) for q in loops) == pytest.approx(
        design.driver.cutout + sb.CUT_CLEAR, abs=1.0)
    assert cab["inner"][0] >= design.driver.bolt_circle + design.driver.bolt_d


def test_a_wide_group_has_a_seat_of_its_own_for_every_driver():
    group = bp.align(FOURTH.with_(count=4))
    cab = bc.cabinet(group)
    holes = bc.panel_holes(cab)["baffle"]
    assert holes["fits"]
    seats = sorted((float(np.mean(q[:, 0])), float(np.mean(q[:, 1])))
                   for q in holes["loops"]
                   if float(np.max(q[:, 0]) - np.min(q[:, 0])) > 100.0)
    assert len(seats) == 4
    assert all(y == pytest.approx(seats[0][1]) for _x, y in seats)   # one row across the width
    assert all(b[0] - a[0] >= bc._footprint(group.driver) for a, b in zip(seats, seats[1:]))
    assert cab["inner"][0] >= 4 * bc._footprint(group.driver) + 5 * sb.BAFFLE_MARGIN
    assert {p.src for p in bc.cabinet_drawing(group, labels=False).paths} \
        == set(range(1, len(bc.design_panels(group)) + 1))


def test_the_frame_of_a_driver_decides_about_the_magnet_only():
    """A driver whose magnet is wider than its hole: the seat stays as small as the hole, but
    the tube under it has to make room for the wider magnet."""
    narrow = SIXTH.with_(driver=replace(SIXTH.driver, cutout=300.0, frame=500.0))
    cab = bc.cabinet(narrow)
    assert cab["inner"][0] == 500.0 + 2.0 * sb.BAFFLE_MARGIN    # the box follows the frame
    port = rear_port(cab)
    assert port["magnet"]
    seat = max(width(q) for q in bc.panel_holes(cab)["baffle"]["loops"])
    assert seat == pytest.approx(300.0 + sb.CUT_CLEAR, abs=1.0)


def test_a_rear_port_under_a_driver_makes_room_for_its_magnet():
    """The tube stands in the middle of the box, under the driver, so the magnet is what it may
    not rise through - and without that room it would have fitted."""
    cab = bc.cabinet(HEAVY)
    port = rear_port(cab)
    assert port["magnet"] and not port["fits"]
    assert port["length"] < cab["rear_h"] - port["diameter"]     # the chamber alone is big enough
    assert port["length"] > cab["rear_h"] - HEAVY.driver.depth - 0.5 * port["diameter"]
    warn = [w for w in bc.warnings(HEAVY) if str(round(HEAVY.driver.depth)) in w]
    assert len(warn) == 1 and str(round(port["length"])) in warn[0]


def test_a_rear_port_under_a_driver_can_still_fit():
    cab = bc.cabinet(FITTED)
    port = rear_port(cab)
    assert port["magnet"] and port["fits"]
    assert port["length"] < cab["rear_h"] - FITTED.driver.depth - 0.5 * port["diameter"]
    assert bc.warnings(FITTED) == []


def test_a_rear_port_beside_the_seats_only_has_to_fit_the_chamber():
    """Two drivers leave a strip of chamber between them; a tube standing there may use the
    whole height of the chamber."""
    design = bp.align(bp.Design("18DS115", kind="6th", count=2))
    cab = bc.cabinet(design)
    port = rear_port(cab)
    assert not port["magnet"]
    assert port["fits"] == (port["length"] < cab["rear_h"] - port["diameter"])


def test_the_rear_mouths_go_beside_the_seat_when_the_board_is_wide_enough():
    """Two boxes of the same driver and port, one wide enough to hold the tube next to the
    seat and one not: the first moves its mouths, the second keeps them under the driver."""
    def box(width_: float) -> dict:
        t = sb.THICKNESS
        return {"design": SIXTH, "thickness": t, "count": 1,
                "inner": (width_, 500.0, 400.0), "outer": (width_ + 2.0 * t, 536.0, 436.0),
                "rear_h": 400.0, "front_h": 300.0, "baffle_z": t + 400.0, "ports": []}

    for wide, u0, magnet, fits in ((900.0, sb.BAFFLE_MARGIN + 25.0, False, True),
                                   (500.0, sb.THICKNESS + 250.0, True, False)):
        cab = box(wide)
        port = {"chamber": "rear", "area": 0.002, "count": 1, "diameter": 50.0,
                "length": 200.0, "fits": True, "magnet": True}
        bc._rear_mouths(cab, port)
        assert port["u0"] == pytest.approx(u0)
        assert port["magnet"] is magnet
        assert port["fits"] is fits


def test_a_port_of_no_area_is_no_tube():
    """A port with no area has no length to build, so the model shows the drivers only - and it
    complains about nothing that is not there."""
    design = bp.align(bp.Design("18DS115", kind="4th", af=1e-9))
    cab = bc.cabinet(design)
    assert all(p["length"] == 0.0 for p in cab["ports"])
    assert len(bc.driver_solids(design)) == 1
    assert not any("Port" in w or "port" in w for w in bc.warnings(design))


def test_a_shallow_front_chamber_keeps_the_driver_trapped():
    """The drivers of this box only come out upwards, through the lid, so the front chamber has
    to be deeper than the driver is."""
    design = bp.align(bp.Design("18DS115", kind="4th", count=2))
    cab = bc.cabinet(design)
    assert cab["front_h"] < design.driver.depth
    warn = [w for w in bc.warnings(design) if str(round(design.driver.depth)) in w]
    assert len(warn) == 1 and str(round(cab["front_h"])) in warn[0]
    assert bc.cabinet(FITTED)["front_h"] > FITTED.driver.depth + sb.PREVIEW_FRAME


# -------------------------------------------------- the solids of the model and the sheet

def bbox(solid) -> tuple:
    """(lo, hi), the corners of the box around a manifold, millimetres."""
    bb = np.asarray(solid.bounding_box(), dtype=float)
    return bb[:3], bb[3:]


@pytest.mark.parametrize("design", (FOURTH, SIXTH))
def test_the_boards_are_solids_with_every_hole_cut_through(design):
    items, mans = bc.design_panels(design), bc.cabinet_manifolds(design)
    assert len(mans) == len(items)
    assert all(m.volume() > 0.0 for m in mans)
    whole = mf.Manifold.batch_boolean(mans, mf.OpType.Add)
    assert whole.volume() == pytest.approx(sum(m.volume() for m in mans), rel=1e-6)
    for it, man in zip(items, mans):
        area = abs(polygon_area(np.asarray(it["panel"].points, dtype=float)))
        for q in it["holes"]:
            area -= abs(polygon_area(np.asarray(q, dtype=float)))
        assert man.volume() == pytest.approx(area * it["panel"].thickness, rel=0.02)


@pytest.mark.parametrize("design", (FITTED, TIGHT))
def test_the_preview_parts_stay_in_the_box_and_clear_of_each_other(design):
    """Parts of a box whose ports fit: a tube that is too long for its chamber hangs out of the
    box on purpose, see the test below."""
    cab = bc.cabinet(design)
    names = [it["name"] for it in bc.design_panels(design)]
    parts = [m for _name, m in bc.driver_solids(design)]
    parts.append(bc.cabinet_manifolds(design)[names.index("baffle")])
    box = mf.Manifold.cube(size=list(cab["outer"]))
    assert len(parts) >= 3                            # the drivers and at least one port
    for part in parts:
        assert (part - box).volume() == pytest.approx(0.0, abs=1e3)
    for i, a in enumerate(parts):
        for b in parts[i + 1:]:
            both = mf.Manifold.batch_boolean([a, b], mf.OpType.Intersect)
            assert both.volume() < 1e3, "a part should not run into another one"


def test_a_group_of_drivers_stands_in_the_seats_that_are_cut_for_it():
    design = bp.align(bp.Design("18DS115", kind="4th", count=2))
    cab = bc.cabinet(design)
    t = cab["thickness"]
    bore = bc._bore(design.driver)
    seats = [np.asarray(q, dtype=float) for q in bc.panel_holes(cab)["baffle"]["loops"]
             if width(q) > 100.0]
    assert len(seats) == 2
    barrels = sorted((q for q in bc.driver_solids(design)
                      if bbox(q[1])[1][0] - bbox(q[1])[0][0] >= bore - 2.0),
                     key=lambda nm: bbox(nm[1])[0][0])
    assert len(barrels) == 2
    for (_name, barrel), seat in zip(barrels, seats):
        lo, hi = bbox(barrel)
        assert hi[0] - lo[0] == pytest.approx(bore, rel=0.01)
        assert 0.5 * (lo[0] + hi[0]) == pytest.approx(t + 0.5 * (seat[:, 0].min()
                                                                + seat[:, 0].max()))
        assert 0.5 * (lo[1] + hi[1]) == pytest.approx(t + 0.5 * (seat[:, 1].min()
                                                                + seat[:, 1].max()))
        # through the baffle: the magnet in the rear chamber, the frame above the board
        assert lo[2] == pytest.approx(cab["baffle_z"] + t - design.driver.depth, abs=1.0)
        assert hi[2] == pytest.approx(cab["baffle_z"] + t + sb.PREVIEW_FRAME, abs=1.0)
        assert lo[2] > 0.0 and hi[2] < cab["outer"][2]
    assert all(m.volume() == pytest.approx(barrels[0][1].volume(), rel=0.01)
               for _name, m in barrels)


def test_a_port_that_does_not_fit_is_modelled_at_its_full_length():
    """A tube that is too long for its chamber is shown whole: shortening it here would hide
    from the user that the box does not hold what the alignment asks for - and that the tube of
    the rear chamber rises into the space the magnet of the driver hangs in."""
    cab = bc.cabinet(SIXTH)
    port, front = rear_port(cab), cab["ports"][0]
    bore = bc._bore(SIXTH.driver)
    assert not port["fits"] and port["magnet"]
    assert front["length"] > cab["inner"][2]          # not even the whole box holds this one
    parts = bc.driver_solids(SIXTH)
    tube = next(m for _n, m in parts
                if bbox(m)[0][2] == pytest.approx(cab["thickness"]))
    driver = next(m for _n, m in parts
                  if bbox(m)[1][0] - bbox(m)[0][0] >= bore - 2.0)
    hang = next(m for _n, m in parts
                if bbox(m)[1][2] == pytest.approx(cab["thickness"] + cab["inner"][2]))
    lo, hi = bbox(tube)
    assert hi[2] - lo[2] == pytest.approx(port["length"], abs=1e-6)
    both = mf.Manifold.batch_boolean([tube, driver], mf.OpType.Intersect)
    assert both.volume() > 1e3, "the tube is shown rising into the space of the magnet"
    assert bbox(hang)[0][2] < 0.0, "the long tube hangs out of the box, as it really does"


def test_a_mouth_too_wide_for_its_board_says_so_and_is_still_cut():
    design = FOURTH.with_(af=0.2)
    items = {it["name"]: it for it in bc.design_panels(design)}
    names = [it["name"] for it in bc.design_panels(design)]
    mans = bc.cabinet_manifolds(design)
    assert not items["lid"]["fits"]
    assert str(boxgen.PANEL_LABELS["lid"]) in " ".join(bc.warnings(design))
    lid = mans[names.index("lid")]
    bare = boxgen.panels_to_manifolds([items["lid"]["panel"]])[0]
    assert 0.0 < lid.volume() < bare.volume() - 1e3
    lo, hi = bbox(lid)
    plain_lo, plain_hi = bbox(bare)
    assert lo == pytest.approx(plain_lo) and hi == pytest.approx(plain_hi)


def test_the_sheet_carries_every_board_with_the_holes_of_that_board():
    dr = bc.cabinet_drawing(SIXTH, labels=False)
    cut = default_layer_names("cut")[0]
    items = {i + 1: it for i, it in enumerate(bc.design_panels(SIXTH))}
    per, boxes = {}, []
    for p in dr.paths:
        assert p.layer == cut
        per.setdefault(p.src, []).append(p)
    assert sorted(per) == sorted(items)
    for src, paths in per.items():
        outlines = [p for p in paths if p.filled]
        assert len(outlines) == 1
        assert len([p for p in paths if not p.filled]) == len(items[src]["holes"])
        q = np.asarray(outlines[0].pts, dtype=float)
        boxes.append((float(q[:, 0].min()), float(q[:, 0].max())))
    boxes.sort()
    for (a0, a1), (b0, _b1) in zip(boxes, boxes[1:]):
        assert a1 <= b0 + 1e-6, "the boards lie next to each other on the sheet"


def test_the_sheet_labels_its_boards_when_asked():
    engrave = default_layer_names("engrave")[0]
    plain = bc.cabinet_drawing(SIXTH, labels=False)
    named = bc.cabinet_drawing(SIXTH)
    assert engrave not in plain.layers
    assert engrave in named.layers           # the letters themselves need a Qt application
    assert default_layer_names("cut")[0] in named.layers
