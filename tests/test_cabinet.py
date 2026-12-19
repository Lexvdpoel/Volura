"""Cabinets from sheet material: the panels of a carcass, the rabbet of the back and the holes.

`cabinet.cabinet_panels` gives the panels of a cupboard as `boxgen.Panel` objects, so they
go to the worksheet and to the 3D model the way the panels of a finger-joint box do. These
tests check what that costs in sizes: the outline of every panel is the rectangle it should
be, the solids of the panels do not stand in each other's way and together they are exactly
`width × depth × height`, the back sits in its rabbets with 9.5 mm of it in each side, and
the holes of the 32 mm system and of the joints are where the router and the hand drill
need them.

The front is checked the same way: with "none" the cabinet is what it always was, with
"doors" the doors close in front of the carcass with their cup-hinge bores and the screw
holes of their plates in the sides, and with "drawers" the fronts and their boxes fill the
front between the two sides, on runners that come in steps of 50 mm.

Run with:  python -m pytest tests/test_cabinet.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import itertools  # noqa: E402

import manifold3d as mf  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from volura import cabinet  # noqa: E402

W, D, H, T, BT = 600.0, 560.0, 720.0, 18.0, 8.0
REACH = cabinet.RABBET - cabinet.EDGE_PLAY        # how far the back reaches into the rabbet


def panels(**options):
    return cabinet.cabinet_panels(cabinet.Spec(**options))


def named(**options):
    """The panels of a carcass as {name: panel}."""
    return {p.name: p for p in panels(**options)}


def bbox(solid):
    """The bounding box of a manifold as (low, high), each three floats."""
    lo, hi = np.asarray(solid.bounding_box(), dtype=float).reshape(2, 3)
    return tuple(lo), tuple(hi)


def size_of(pts):
    """The size of a rectangle given as its points: (along u, along v)."""
    p = np.asarray(pts, dtype=float)
    lo, hi = p.min(axis=0), p.max(axis=0)
    return float(hi[0] - lo[0]), float(hi[1] - lo[1])


def size(part):
    """The size of the rectangular outline of a panel."""
    return size_of(part.points)


def solid_of(name, **options):
    """The solid of one panel of a carcass, in its place in the model."""
    spec = cabinet.Spec(**options)
    return [m for p, m in zip(cabinet.cabinet_panels(spec),
                              cabinet.cabinet_solids(spec)) if p.name == name][0]


def test_the_default_cabinet_has_the_panels_in_order():
    got = [p.name for p in panels()]
    assert got == ["left side", "right side", "top", "bottom", "shelf 1", "back"], got


def test_every_panel_is_a_closed_rectangle_of_the_size_it_should_be():
    parts = named()
    want = {"left side": (D, H), "right side": (D, H),
            "top": (W - 2 * T, D), "bottom": (W - 2 * T, D),
            "shelf 1": (W - 2 * T, D - BT - 1.5),
            "back": (W - 2 * T + 2 * REACH, H - 2 * T + 2 * REACH)}
    for p in parts.values():
        pts = np.asarray(p.points, dtype=float)
        assert p.outline.closed and len(pts) == 4, f"{p.name}: {len(pts)} points"
        a, b = size(p)
        assert (a, b) == pytest.approx(want[p.name]), f"{p.name}: {a} × {b}, want {want[p.name]}"
        assert float(abs(pts[:, 0] @ np.roll(pts[:, 1], -1) - pts[:, 1] @ np.roll(pts[:, 0], -1))
                     / 2.0) == pytest.approx(a * b), f"{p.name}: not a rectangle"
    for p in parts.values():
        assert p.thickness == pytest.approx(BT if p.name == "back" else T)


def test_the_solids_do_not_stand_in_each_other():
    sol = cabinet.cabinet_solids(cabinet.Spec())
    for a, b in itertools.combinations(range(len(sol)), 2):
        assert (sol[a] ^ sol[b]).volume() < 1e-3, f"panel {a} and {b} overlap"


def test_the_carcass_is_the_size_it_was_asked_for():
    lo, hi = bbox(mf.Manifold.batch_boolean(cabinet.cabinet_solids(cabinet.Spec()),
                                            mf.OpType.Add))
    assert lo == pytest.approx((0.0, 0.0, 0.0), abs=1e-6)
    assert hi == pytest.approx((W, D, H), abs=1e-6)


def test_the_back_sits_in_the_rabbets_of_the_sides_top_and_bottom():
    parts = panels()
    assert parts[-1].name == "back"
    lo, hi = bbox(solid_of("back"))
    # 9.5 mm of the back is in each of the four rabbets: 0.5 mm of play at the bottom
    assert lo[0] == pytest.approx(T - REACH) and hi[0] == pytest.approx(W - T + REACH)
    assert lo[2] == pytest.approx(T - REACH) and hi[2] == pytest.approx(H - T + REACH)
    # and it stands in the rabbet, which is back_t + 0.5 wide at the back edge
    groove = BT + cabinet.GROOVE_PLAY
    assert lo[1] >= D - groove - 1e-9 and hi[1] <= D + 1e-9
    assert hi[1] - lo[1] == pytest.approx(BT)
    vol = (W - 2 * T + 2 * REACH) * (H - 2 * T + 2 * REACH) * BT
    assert solid_of("back").volume() == pytest.approx(vol, rel=1e-9)


def test_the_sides_top_and_bottom_have_their_rabbet_and_the_shelf_does_not():
    parts = named()
    for name in ("left side", "right side", "top", "bottom"):
        pockets = parts[name].pockets
        assert len(pockets) == 1, f"{name}: {len(pockets)} pockets"
        p = pockets[0]
        assert p.depth == pytest.approx(cabinet.RABBET)
        want = (BT + cabinet.GROOVE_PLAY, H) if name.endswith("side") \
            else (W - 2 * T, BT + cabinet.GROOVE_PLAY)
        assert size_of(p.pts) == pytest.approx(want), f"{name}: {size_of(p.pts)}"
    assert parts["shelf 1"].pockets == []
    # the shelf stops in front of the rabbet, so the back has room to stand behind it
    assert size(parts["shelf 1"])[1] == pytest.approx(D - BT - 1.5)


def pin_holes(part):
    return [h for h in part.drills if h.d == pytest.approx(cabinet.PIN_D)]


def test_the_shelf_pin_holes_stand_on_the_32mm_system():
    parts = named()
    for name in ("left side", "right side"):
        holes = pin_holes(parts[name])
        assert holes, f"{name}: no shelf-pin holes"
        for h in holes:
            assert h.d == pytest.approx(cabinet.PIN_D)
            assert h.depth == pytest.approx(cabinet.PIN_DEPTH)
        cols = sorted({round(float(h.centre[0]), 6) for h in holes})
        assert cols == [cabinet.PIN_EDGE, D - cabinet.PIN_EDGE], cols
        rows = sorted({round(float(h.centre[1]), 6) for h in holes})
        assert rows[0] == pytest.approx(cabinet.PIN_END)
        assert rows[-1] <= H - cabinet.PIN_END + 1e-9
        for z in rows:
            step = (z - cabinet.PIN_END) / cabinet.PIN_PITCH
            assert step == pytest.approx(round(step)), f"{name}: {z} is not on the grid"
        assert len(holes) == 2 * len(rows), f"{name}: a column is missing"


def test_no_shelf_pin_hole_lies_behind_a_fixed_shelf():
    parts = named(shelves=2)
    spans = []
    for name, p in parts.items():
        if name.startswith("shelf"):
            z0 = float(p.position3d[2][3])
            spans.append((z0, z0 + T))
    assert spans, "the spec has fixed shelves"
    assert len(spans) == 2
    for name in ("left side", "right side"):
        holes = pin_holes(parts[name])
        for h in holes:
            z = float(h.centre[1])
            assert not any(lo - 1e-9 <= z <= hi + 1e-9 for lo, hi in spans), \
                f"{name}: a pin hole at {z} is behind a shelf"
        rows = sorted({round(float(h.centre[1]), 6) for h in holes})
        # the grid of this height has 17 rows; the two that a shelf covers are left out
        assert len(rows) == 15 and len(holes) == 30


def test_a_shelf_pin_hole_that_would_run_into_a_dowel_is_left_out():
    # the bottom of the cabinet is at 120 + 8 = 128 mm, and the grid has a hole there
    sp = cabinet.Spec(width=400.0, height=400.0, depth=400.0, t=16.0, back_t=6.0,
                      plinth=120.0, shelves=0)
    side = cabinet.cabinet_panels(sp)[0]
    joints = [h for h in side.drills if h.d == pytest.approx(cabinet.DOWEL_D)]
    assert len(joints) == 4                      # two dowels per joint, top and bottom
    assert sorted(float(h.centre[1]) for h in joints) == pytest.approx([128.0] * 2 + [392.0] * 2)
    rows = sorted({round(float(h.centre[1]), 6) for h in pin_holes(side)})
    assert rows == [96.0, 160.0, 192.0, 224.0, 256.0, 288.0], rows


def test_the_dowel_joint_has_two_dowels_and_a_long_one_three():
    parts = named()
    for name in ("top", "bottom"):
        marks = parts[name].marks
        assert len(marks) == 6, f"{name}: {len(marks)} marks"
        for h in marks:
            assert h.d == pytest.approx(cabinet.DOWEL_D)
            assert h.depth == pytest.approx(cabinet.END_DEPTH)
            assert float(h.centre[0]) in (0.0, W - 2 * T)
        # the joint is as deep as the cabinet, so it takes a third dowel
        assert sorted({round(float(h.centre[1]), 6) for h in marks}) == \
            [cabinet.DOWEL_EDGE, 0.5 * D, D - cabinet.DOWEL_EDGE]
    shelf = parts["shelf 1"].marks
    assert len(shelf) == 6
    assert sorted({round(float(h.centre[1]), 6) for h in shelf}) == \
        [cabinet.DOWEL_EDGE, 0.5 * (D - BT - 1.5), D - BT - 1.5 - cabinet.DOWEL_EDGE]
    # in the side the dowel is a hole of 12 mm in the face, at the same places
    for name in ("left side", "right side"):
        holes = [h for h in parts[name].drills if h.d == pytest.approx(cabinet.DOWEL_D)]
        assert len(holes) == 9
        for h in holes:
            assert h.depth == pytest.approx(cabinet.DOWEL_DEPTH)
        assert sorted({round(float(h.centre[1]), 6) for h in holes}) == \
            pytest.approx([9.0, 369.0, 711.0])


def test_a_shallower_cabinet_takes_two_dowels_per_joint():
    parts = named(depth=400.0)
    marks = parts["top"].marks
    assert len(marks) == 4
    assert sorted({round(float(h.centre[1]), 6) for h in marks}) == \
        [cabinet.DOWEL_EDGE, 400.0 - cabinet.DOWEL_EDGE]


def test_the_screw_joint_drills_through_the_side():
    parts = named(joint="screw")
    for name in ("left side", "right side"):
        holes = [h for h in parts[name].drills if h.depth == pytest.approx(T + cabinet.THROUGH)]
        assert len(holes) == 9, f"{name}: {len(holes)} through holes"
        for h in holes:
            assert h.d == pytest.approx(cabinet.SCREW_D)
        pins = [h for h in parts[name].drills if h.depth != pytest.approx(T + cabinet.THROUGH)]
        assert all(h.d == pytest.approx(cabinet.PIN_D) for h in pins)
    for name in ("top", "bottom", "shelf 1"):
        assert parts[name].marks, f"{name}: no pilot holes"
        for h in parts[name].marks:
            assert h.d == pytest.approx(cabinet.SCREW_D)
            assert h.depth == pytest.approx(cabinet.PILOT_DEPTH)


def test_the_cut_list_lists_every_panel_with_the_right_numbers():
    spec = cabinet.Spec()
    rows = cabinet.cut_list(spec)
    parts = panels()
    assert [r["name"] for r in rows] == [p.name for p in parts]
    for row, part in zip(rows, parts):
        a, b = size(part)
        assert row["count"] == 1
        assert row["length"] == pytest.approx(max(a, b))
        assert row["width"] == pytest.approx(min(a, b))
        assert row["thickness"] == pytest.approx(part.thickness)
        assert set(row) == {"name", "count", "length", "width", "thickness", "notes"}


def test_the_cut_list_says_what_the_hand_drill_has_to_do():
    rows = {r["name"]: r for r in cabinet.cut_list(cabinet.Spec())}
    for name in ("top", "bottom", "shelf 1"):
        assert rows[name]["notes"] == "drill by hand: 8 mm x 25, 3x per end"
    assert rows["left side"]["notes"] == "" and rows["back"]["notes"] == ""
    shallow = {r["name"]: r for r in cabinet.cut_list(cabinet.Spec(depth=400.0))}
    assert shallow["top"]["notes"] == "drill by hand: 8 mm x 25, 2x per end"
    screws = {r["name"]: r for r in cabinet.cut_list(cabinet.Spec(joint="screw"))}
    assert screws["bottom"]["notes"] == "drill by hand: pilot 5 mm x 50, 3x per end"


def test_a_cabinet_without_a_back_has_no_rabbet_and_full_depth_shelves():
    parts = named(back="none")
    assert "back" not in parts
    for p in parts.values():
        assert p.pockets == []
    assert size(parts["shelf 1"]) == pytest.approx((W - 2 * T, D))
    lo, hi = bbox(mf.Manifold.batch_boolean(cabinet.cabinet_solids(
        cabinet.Spec(back="none")), mf.OpType.Add))
    assert hi == pytest.approx((W, D, H), abs=1e-6)


def test_the_plinth_raises_the_bottom_and_stands_between_the_sides():
    parts = named(plinth=100.0)
    assert list(parts)[-1] == "plinth"
    lo, hi = bbox(solid_of("bottom", plinth=100.0))
    assert lo[2] == pytest.approx(100.0) and hi[2] == pytest.approx(100.0 + T)
    plo, phi = bbox(solid_of("plinth", plinth=100.0))
    assert plo == pytest.approx((T, cabinet.PLINTH_SETBACK, 0.0))
    assert phi == pytest.approx((W - T, cabinet.PLINTH_SETBACK + T, 100.0))
    # the back reaches 9.5 mm into the bottom, which now stands higher
    assert bbox(solid_of("back", plinth=100.0))[0][2] == pytest.approx(100.0 + T - REACH)


def test_the_panels_of_a_carcass_with_a_thin_back_still_do_not_touch():
    # a 3 mm back in a rabbet of 3.5: the 0.5 mm of play stays visible in the model
    spec = cabinet.Spec(width=300.0, height=300.0, depth=250.0, t=12.0, back_t=3.0, shelves=0)
    assert [p.name for p in cabinet.cabinet_panels(spec)][-1] == "back"
    lo, hi = bbox(cabinet.cabinet_solids(spec)[-1])
    assert hi[1] - lo[1] == pytest.approx(3.0)
    groove = 3.0 + cabinet.GROOVE_PLAY
    assert lo[1] - (250.0 - groove) == pytest.approx(0.25)
    assert 250.0 - hi[1] == pytest.approx(0.25)


def test_every_depth_of_a_panel_has_a_layer_of_its_own():
    drawing = cabinet.cabinet_drawing(cabinet.Spec())
    pockets = [lay for lay in drawing.layers.values() if lay.op == "pocket"]
    assert len(pockets) == 1
    assert float(pockets[0].params["depth"]) == pytest.approx(cabinet.RABBET)
    assert float(pockets[0].params["tool_d"]) == pytest.approx(6.0)
    # dowels and shelf pins are both 12 mm deep, so they share one layer
    drills = [lay for lay in drawing.layers.values() if lay.op == "drill"]
    assert [float(lay.params["depth"]) for lay in drills] == [cabinet.PIN_DEPTH]
    # a screw joint goes through the side, so that depth gets a layer of its own
    screws = cabinet.cabinet_drawing(cabinet.Spec(joint="screw"))
    depths = sorted(float(lay.params["depth"]) for lay in screws.layers.values()
                    if lay.op == "drill")
    assert depths == [cabinet.PIN_DEPTH, T + cabinet.THROUGH]
    for lay in drawing.layers.values():
        if lay.op in ("pocket", "drill"):
            assert "mm" in lay.name and f"{float(lay.params['depth']):g}" in lay.name
    # every outline is cut clean through its own sheet: the sides and the shelves through
    # 18 mm, the back through 8 mm, each a little deeper than the sheet
    outlines = sorted(float(lay.params["depth"]) for lay in drawing.layers.values()
                      if lay.op == "mill_outside")
    assert outlines == [8.0 + cabinet.THROUGH, T + cabinet.THROUGH]


def test_the_work_of_a_panel_travels_with_it():
    parts = panels()
    drawing = cabinet.cabinet_drawing(cabinet.Spec())
    assert sorted({p.src for p in drawing.paths}) == list(range(1, len(parts) + 1))
    for src, part in enumerate(parts, start=1):
        own = [p for p in drawing.paths if p.src == src]
        outside = [p for p in own
                   if drawing.layers[p.layer].op == "mill_outside"]
        assert len(outside) == 1, f"{part.name}: {len(outside)} outlines"
        lo, hi = np.asarray(outside[0].pts, dtype=float).min(axis=0), \
            np.asarray(outside[0].pts, dtype=float).max(axis=0)
        room = max([float(h.d) for h in list(part.drills) + list(part.marks)] or [0.0])
        for p in own:
            q = np.asarray(p.pts, dtype=float)
            assert np.all(q.min(axis=0) >= lo - room - 1e-9), f"{part.name}: {p.layer} is out"
            assert np.all(q.max(axis=0) <= hi + room + 1e-9), f"{part.name}: {p.layer} is out"


def test_the_end_grain_holes_are_guides_and_no_machine_sees_them():
    drawing = cabinet.cabinet_drawing(cabinet.Spec())
    guides = [name for name, lay in drawing.layers.items() if lay.op == "none"]
    assert len(guides) == 1
    marks = sum(len(p.marks) for p in panels())
    on_guides = [p for p in drawing.paths if p.layer == guides[0]]
    assert len(on_guides) == marks
    for p in on_guides:
        centre = np.asarray(p.meta["center"], dtype=float)
        assert float(p.meta["radius"]) == pytest.approx(0.5 * cabinet.DOWEL_D)
        lo, hi = centre - float(p.meta["radius"]), centre + float(p.meta["radius"])
        assert np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))


def bore_centre(pocket):
    """The centre of a pocket given as its points, and its diameter across."""
    q = np.asarray(pocket.pts, dtype=float)
    lo, hi = q.min(axis=0), q.max(axis=0)
    return 0.5 * (lo + hi), hi - lo


# ------------------------------------------------------------------ the front

def test_no_front_leaves_the_carcass_what_it_was():
    """`front` "none" is the cabinet of before there were doors: the same panels, in the
    same order, in the same place, with the same cut list."""
    plain = cabinet.Spec()
    busy = cabinet.Spec(front="none", doors=2, drawers=8, front_t=12.0, drawer_t=9.0)
    a, b = cabinet.cabinet_panels(plain), cabinet.cabinet_panels(busy)
    assert [p.name for p in a] == [p.name for p in b]
    for x, y in zip(a, b):
        assert np.allclose(x.points, y.points), x.name
        assert x.thickness == y.thickness and np.allclose(x.matrix(), y.matrix()), x.name
        assert len(x.pockets) == len(y.pockets) and len(x.drills) == len(y.drills)
    note = "drill by hand: 8 mm x 25, 3x per end"
    rows = cabinet.cut_list(plain)
    assert [(r["name"], r["length"], r["width"], r["thickness"], r["notes"]) for r in rows] == [
        ("left side", 720.0, 560.0, T, ""), ("right side", 720.0, 560.0, T, ""),
        ("top", 564.0, 560.0, T, note), ("bottom", 564.0, 560.0, T, note),
        ("shelf 1", 564.0, 550.5, T, note), ("back", 703.0, 583.0, BT, "")]
    assert cabinet.model_parts(a) == [(p.name, [i]) for i, p in enumerate(a)]


def test_the_doors_cover_the_front_with_the_gaps_of_full_overlay():
    parts = named(front="doors")
    each = (W - 2 * cabinet.DOOR_GAP - cabinet.FRONT_GAP) / 2.0
    high = H - 2 * cabinet.DOOR_GAP
    for name in ("door 1", "door 2"):
        assert size(parts[name]) == pytest.approx((each, high))
        assert float(parts[name].thickness) == pytest.approx(T)
    lo, hi = bbox(solid_of("door 1", front="doors"))
    assert lo == pytest.approx((cabinet.DOOR_GAP, -T, cabinet.DOOR_GAP))
    assert hi == pytest.approx((cabinet.DOOR_GAP + each, 0.0, cabinet.DOOR_GAP + high))
    lo, hi = bbox(solid_of("door 2", front="doors"))
    assert lo[0] == pytest.approx(cabinet.DOOR_GAP + each + cabinet.FRONT_GAP)
    assert hi[0] == pytest.approx(W - cabinet.DOOR_GAP)
    # a single door covers the whole front and hangs on the left side
    one = named(front="doors", doors=1)
    assert size(one["door 1"])[0] == pytest.approx(W - 2 * cabinet.DOOR_GAP)
    # a narrow cabinet takes one door rather than two
    assert len([p for p in panels(front="doors", width=400.0)]) == 7


def test_a_door_gets_its_cup_hinge_bores_at_the_hinge_edge():
    parts = named(front="doors")
    for name, right in (("door 1", False), ("door 2", True)):
        a, _b = size(parts[name])
        bores = parts[name].pockets
        assert len(bores) == 2, f"{name}: {len(bores)} bores"
        edge = a - cabinet.CUP_EDGE if right else cabinet.CUP_EDGE
        for pocket, v in zip(bores, (cabinet.CUP_END, size(parts[name])[1] - cabinet.CUP_END)):
            assert pocket.depth == pytest.approx(cabinet.CUP_DEPTH)
            assert pocket.face == cabinet.BOTTOM          # the inside face of the door
            centre, across = bore_centre(pocket)
            assert centre == pytest.approx((edge, v))
            assert across == pytest.approx(cabinet.CUP_D, abs=0.02)


def test_a_tall_door_takes_more_hinges():
    parts = named(front="doors", height=1004.0)          # a door of 1000 mm
    door = parts["door 1"]
    assert size(door)[1] == pytest.approx(1000.0)
    assert len(door.pockets) == 3
    v = sorted(float(bore_centre(q)[0][1]) for q in door.pockets)
    assert v == pytest.approx([cabinet.CUP_END, 500.0, 1000.0 - cabinet.CUP_END])
    # and the door above 1600 mm takes four
    four = named(front="doors", height=1700.0)["door 1"]
    assert len(four.pockets) == 4


def plate_zs(height):
    """The heights of the screw holes of the mounting plates of one side, in the model."""
    return sorted(z for v in (cabinet.CUP_END, height - cabinet.CUP_END)
                  for z in (cabinet.DOOR_GAP + v - 0.5 * cabinet.PLATE_SPREAD,
                            cabinet.DOOR_GAP + v + 0.5 * cabinet.PLATE_SPREAD))


def test_the_sides_get_the_screw_holes_of_the_mounting_plates():
    parts = named(front="doors")
    want = plate_zs(size(parts["door 1"])[1])
    assert len(want) == 4
    for name in ("left side", "right side"):
        holes = [h for h in parts[name].drills
                 if float(h.centre[0]) == cabinet.PLATE_FRONT
                 and any(abs(float(h.centre[1]) - z) < 1e-9 for z in want)]
        assert len(holes) == 4, f"{name}: {len(holes)} plate holes"
        for h in holes:
            assert h.d == pytest.approx(cabinet.PLATE_D)
            assert h.depth == pytest.approx(cabinet.PLATE_DEPTH)
            assert float(h.centre[0]) == pytest.approx(cabinet.PLATE_FRONT)


def test_a_shelf_pin_hole_that_a_plate_hole_lands_on_is_left_out():
    parts = named(front="doors")
    plates = plate_zs(size(parts["door 1"])[1])
    rows = [cabinet.PIN_END + k * cabinet.PIN_PITCH for k in range(20)]
    clear = 0.5 * (cabinet.PIN_D + cabinet.PLATE_D) + cabinet.HOLE_CLEAR
    near = [z for z in rows for p in plates if abs(z - p) < clear]
    assert near, "this cabinet should have a pin hole that a plate hole lands on"
    for name in ("left side", "right side"):
        zs = {round(float(h.centre[1]), 6) for h in parts[name].drills
              if float(h.centre[0]) == cabinet.PIN_EDGE}
        assert not set(near) & zs, f"{name}: a pin stands on a plate hole"
        for p in plates:
            assert round(p, 6) in zs, f"{name}: the plate hole at {p} is missing"


def test_the_front_of_a_cabinet_is_named_and_labelled():
    assert cabinet.panel_label("door 2") == "door 2"
    assert cabinet.panel_label("drawer front 3") == "drawer front 3"
    assert cabinet.panel_label("drawer 2 side left") == "drawer 2 side left"
    assert cabinet.panel_label("drawer 1 bottom") == "drawer 1 bottom panel"
    from volura import i18n
    try:
        i18n.set_language("nl")
        assert (cabinet.panel_label("door 2"), cabinet.panel_label("drawer front 3")) == \
            ("deur 2", "ladefront 3")
        assert cabinet.panel_label("drawer 2 side left") == "lade 2 zijkant links"
        assert cabinet.panel_label("drawer 1 box back") == "lade 1 box achterwand"
        assert cabinet.panel_label("drawer 1") == "lade 1"
    finally:
        i18n.set_language("en")


def test_the_cut_list_says_what_the_bores_of_a_door_and_the_runners_of_a_box_are():
    doors = {r["name"]: r for r in cabinet.cut_list(cabinet.Spec(front="doors"))}
    assert doors["door 1"]["notes"] == "hinge bores 35 mm"
    assert doors["door 2"]["notes"] == "hinge bores 35 mm"
    boxes = {r["name"]: r for r in cabinet.cut_list(cabinet.Spec(front="drawers"))}
    runner = cabinet.runner_length(cabinet.Spec(front="drawers"))
    assert boxes["drawer 1 side left"]["notes"] == f"runner {runner:g} mm"
    assert boxes["drawer 3 bottom"]["notes"] == f"runner {runner:g} mm"
    assert boxes["drawer front 1"]["notes"] == ""


# ------------------------------------------------------------------ drawers

def test_the_drawers_fill_the_front_with_their_gaps():
    parts = named(front="drawers")
    fronts = [p for p in parts.values() if p.name.startswith("drawer front ")]
    assert [p.name for p in fronts] == ["drawer front 1", "drawer front 2", "drawer front 3"]
    room = H - 2 * cabinet.DOOR_GAP
    fh = (room - 2 * cabinet.FRONT_GAP) / 3.0
    for p in fronts:
        assert size(p) == pytest.approx((W - 2 * cabinet.DOOR_GAP, fh))
        assert float(p.thickness) == pytest.approx(T)
    low = sorted(float(p.position3d[2][3]) for p in fronts)
    assert low == pytest.approx([cabinet.DOOR_GAP + i * (fh + cabinet.FRONT_GAP)
                                 for i in range(3)])
    assert low[-1] + fh == pytest.approx(H - cabinet.DOOR_GAP)
    assert 3 * fh + 2 * cabinet.FRONT_GAP == pytest.approx(room)
    # the fronts close in front of the carcass, as the doors do
    lo, hi = bbox(solid_of("drawer front 3", front="drawers"))
    assert lo == pytest.approx((cabinet.DOOR_GAP, -T, low[-1]))
    assert hi[1] == pytest.approx(0.0)


def test_a_drawer_box_is_the_size_of_its_runner_and_stands_between_the_sides():
    spec = cabinet.Spec(front="drawers")
    parts = named(front="drawers")
    bw = W - 2 * T - 2 * cabinet.RUNNER_GAP
    bd = cabinet.runner_length(spec)
    assert bd % cabinet.RUNNER_STEP == 0 and bd >= cabinet.MIN_BOX_D
    dt = float(spec.drawer_t)
    fh = (H - 2 * cabinet.DOOR_GAP - 2 * cabinet.FRONT_GAP) / 3.0
    bh = fh - cabinet.DRAWER_DROP
    lo, hi = bbox(solid_of("drawer 1 side left", front="drawers"))
    rlo, rhi = bbox(solid_of("drawer 1 side right", front="drawers"))
    assert hi[0] - lo[0] == pytest.approx(dt) and rhi[0] - rlo[0] == pytest.approx(dt)
    assert rhi[0] - lo[0] == pytest.approx(bw)
    assert hi[1] - lo[1] == pytest.approx(bd)
    assert hi[2] - lo[2] == pytest.approx(bh)
    assert lo[0] == pytest.approx(T + cabinet.RUNNER_GAP)
    # the front of the box stands between the two sides and the back of it at the end
    front = parts["drawer 1 box front"]
    assert size(front) == pytest.approx((bw - 2 * dt, bh))
    flo, fhi = bbox(solid_of("drawer 1 box front", front="drawers"))
    assert flo == pytest.approx((lo[0] + dt, 0.0, lo[2]))
    assert fhi[1] == pytest.approx(dt)
    # and the bottom sits in the grooves of those four, 6 mm thick
    bottom = parts["drawer 1 bottom"]
    assert float(bottom.thickness) == pytest.approx(cabinet.BOTTOM_T)
    assert size(bottom) == pytest.approx((bw - 2 * dt + 2 * cabinet.GROOVE_D,
                                          bd - 2 * dt + 2 * cabinet.GROOVE_D))
    for name in ("side left", "side right", "box front", "box back"):
        groove = parts[f"drawer 1 {name}"].pockets[0]
        assert groove.depth == pytest.approx(cabinet.GROOVE_D)
        assert size_of(groove.pts)[1] == pytest.approx(cabinet.GROOVE_H)
        assert float(groove.pts[:, 1].min()) == pytest.approx(cabinet.GROOVE_UP)


def test_the_grooves_and_the_joints_of_a_drawer_box_are_where_the_bottom_and_the_dowels_go():
    parts = named(front="drawers")
    side = parts["drawer 1 side left"]
    dowels = [h for h in side.drills if h.d == pytest.approx(cabinet.DOWEL_D)]
    assert len(dowels) == 4, f"{side.name}: {len(dowels)} dowels"       # two per corner
    for h in dowels:
        assert float(h.centre[0]) in (cabinet.DOWEL_EDGE, 500.0 - cabinet.DOWEL_EDGE)
        assert h.depth == pytest.approx(cabinet.DOWEL_DEPTH)
    marks = parts["drawer 1 box front"].marks
    assert len(marks) == 4
    for h in marks:
        assert float(h.centre[0]) in (0.0, size(parts["drawer 1 box front"])[0])
        assert h.depth == pytest.approx(cabinet.END_DEPTH)
    rows = sorted({round(float(h.centre[1]), 6) for h in dowels})
    assert rows == sorted({round(float(h.centre[1]), 6) for h in marks})


def test_the_drawers_take_the_place_of_the_shelves():
    parts = named(front="drawers", shelves=4)
    assert not [p.name for p in parts.values() if p.name.startswith("shelf")]
    for name in ("left side", "right side"):
        holes = parts[name].drills
        assert holes and all(h.d == pytest.approx(cabinet.DOWEL_D) for h in holes)
    lo, hi = bbox(mf.Manifold.batch_boolean(cabinet.cabinet_solids(cabinet.Spec(
        front="drawers")), mf.OpType.Add))
    assert hi == pytest.approx((W, D, H), abs=1e-6)


def test_the_solids_of_a_cabinet_with_drawers_do_not_stand_in_each_other():
    sol = cabinet.cabinet_solids(cabinet.Spec(front="drawers"))
    for a, b in itertools.combinations(range(len(sol)), 2):
        assert (sol[a] ^ sol[b]).volume() < 1.0, f"panels {a} and {b} overlap"


def test_the_groups_of_the_model_are_the_doors_and_the_drawers():
    parts = cabinet.cabinet_panels(cabinet.Spec(front="drawers"))
    assert [name for name, _take in cabinet.model_parts(parts)] == \
        ["left side", "right side", "top", "bottom", "back", "drawer 1", "drawer 2",
         "drawer 3"]
    assert cabinet.model_parts(parts)[5][1] == [5, 6, 7, 8, 9, 10]
    doors = cabinet.model_parts(cabinet.cabinet_panels(cabinet.Spec(front="doors")))
    assert [name for name, _take in doors][-2:] == ["door 1", "door 2"]


IMPOSSIBLE = [
    ({"depth": 99.0}, "at least 100 mm"),
    ({"t": 5.0}, "between 6 and 40 mm"),
    ({"t": 41.0}, "between 6 and 40 mm"),
    ({"back_t": T}, "thinner than the panels"),
    ({"back_t": 0.0}, "thicker than zero"),
    ({"back": "sliding"}, '"inset"'),
    ({"joint": "nail"}, '"dowel"'),
    ({"shelves": 11}, "fixed shelves"),
    ({"shelves": -1}, "fixed shelves"),
    ({"shelves": 10}, "at least 100 mm between two shelves"),
    ({"plinth": 160.0}, "between 0 and 150 mm"),
    ({"height": 200.0, "plinth": 100.0}, "half the height"),
    ({"tool_d": 0.0}, "cutter diameter"),
    ({"width": 30.0}, "narrower than twice the material thickness"),
    ({"height": 0.0}, "greater than zero"),
    ({"t": 9.0}, "rabbet"),
    ({"front": "sliders"}, '"none"'),
    ({"front": "doors", "doors": 3}, "one or two doors"),
    ({"front": "doors", "doors": 2, "width": 300.0}, "150 mm wide"),
    ({"front": "doors", "height": 250.0}, "250 mm high"),
    ({"front": "drawers", "drawers": 0}, "1 and 8 drawers"),
    ({"front": "drawers", "drawers": 9}, "1 and 8 drawers"),
    ({"front": "drawers", "depth": 250.0, "shelves": 0}, "at least 250 mm"),
    ({"front": "drawers", "height": 340.0, "shelves": 0, "drawers": 8}, "40 mm high"),
    ({"front": "doors", "front_t": 4.0}, "between 6 and 40 mm thick"),
    ({"front": "drawers", "drawer_t": 0.0}, "drawer box is between 6 and 40"),
]


@pytest.mark.parametrize("options, text", IMPOSSIBLE)
def test_an_impossible_carcass_raises(options, text):
    with pytest.raises(ValueError) as got:
        cabinet.cabinet_panels(cabinet.Spec(**options))
    assert text in str(got.value), str(got.value)
    with pytest.raises(ValueError):
        cabinet.cut_list(cabinet.Spec(**options))


def test_a_carcass_of_any_thickness_the_rabbet_fits_in_can_be_built():
    for t, back_t in ((12.0, 6.0), (18.0, 8.0), (25.0, 12.0), (40.0, 18.0)):
        spec = cabinet.Spec(width=500.0, height=600.0, depth=400.0, t=t, back_t=back_t,
                            shelves=1)
        sol = cabinet.cabinet_solids(spec)
        for a, b in itertools.combinations(range(len(sol)), 2):
            assert (sol[a] ^ sol[b]).volume() < 1e-3, f"t = {t}: panels {a} and {b} overlap"
        lo, hi = bbox(mf.Manifold.batch_boolean(sol, mf.OpType.Add))
        assert hi == pytest.approx((500.0, 400.0, 600.0), abs=1e-6)


def test_a_cabinet_can_come_from_a_plain_dict_or_be_empty():
    assert [p.name for p in cabinet.cabinet_panels(None)] == \
        [p.name for p in cabinet.cabinet_panels(cabinet.Spec())]
    assert [p.name for p in cabinet.cabinet_panels({})] == \
        [p.name for p in cabinet.cabinet_panels(cabinet.Spec())]
    assert len(cabinet.cut_list({"width": 400.0, "height": 500.0, "depth": 300.0})) == 6


def test_a_cabinet_without_shelf_pins_has_only_the_holes_of_its_joints():
    parts = named(shelf_pins=False)
    for name in ("left side", "right side"):
        holes = parts[name].drills
        assert len(holes) == 9, f"{name}: {len(holes)} holes"
        assert all(h.d == pytest.approx(cabinet.DOWEL_D) for h in holes)
    assert pin_holes(named()["left side"])


def test_the_module_carries_no_qt():
    import volura.cabinet as mod
    text = open(mod.__file__, encoding="utf-8").read()
    assert "PySide6" not in text and "QWidget" not in text