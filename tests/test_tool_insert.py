"""Tool inserts: a bin or a drawer insert with a pocket shaped like every tool.

`tool_insert.tool_insert` gives the insert as one closed volume standing on `z = 0`: a Gridfinity
bin whose inside is filled up to the top of its walls, or a block for a drawer, with a pocket cut
down from its top for every outer outline of the source. The pocket is the tool grown by the
clearance with round joins, so the tool drops in and comes out again; the holes within an outline
are filled, because a pocket has no island in it. A finger notch at the middle of the longer side
of every pocket lets a finger down beside the tool.

These tests weigh the insert against that: the size of a bin and of a block, a pocket that is empty
where the tool goes and walled all round it and floored under it, a drawing traced at 1:1 and one
scaled, a ring whose hole is filled, a notch that is there and one that is not, tools that do not
fit and what they say about it, every range reached by clamping and every number that is no number,
and the window with its dialog: a drawing picked off the disk, one group in the model that one undo
takes away and the values that come back the next time.

Run with:  python -m pytest tests/test_tool_insert.py
"""
import math
import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import manifold3d as mf  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtWidgets import (QApplication, QDialog, QDialogButtonBox,  # noqa: E402
                               QFileDialog)

import volura.app as app_module  # noqa: E402
from volura import drawer_organizer, enclosure, gridfinity, tool_insert  # noqa: E402
from volura.vector2d import VPath, next_src  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

#: mm the screwdriver of the tests is: a rectangle lying along x
TOOL_L, TOOL_W = 120.0, 20.0
#: mm across the tape of the tests
TAPE_R = 30.0
#: the drawer insert the tests are made in
DRAWER = dict(kind="drawer", length=200.0, width=150.0, height=30.0)
#: the Gridfinity bin the tests are made in: four squares long, four units high
BIN = dict(kind="gridfinity", cols=4, rows=1, units=4)
#: mm the pockets are deep in both of them
DEPTH = 15.0
#: the rounded joins are polygons, so a part is at most this far off
ABS = 0.05
#: mm across a probe that feels for plastic
PROBE = 0.4
#: a screwdriver: a rectangle of 120 by 20 mm
SCREWDRIVER = ('<svg xmlns="http://www.w3.org/2000/svg" width="120mm" height="20mm" '
               'viewBox="0 0 120 20"><rect x="0" y="0" width="120" height="20"/></svg>')
#: a tape: a circle of 60 mm
TAPE = ('<svg xmlns="http://www.w3.org/2000/svg" width="60mm" height="60mm" '
        'viewBox="0 0 60 60"><circle cx="30" cy="30" r="30"/></svg>')


def rect_path(length=TOOL_L, width=TOOL_W, src=1) -> VPath:
    """A closed rectangle of the worksheet, as the selection hands it over."""
    pts = np.array([[0.0, 0.0], [length, 0.0], [length, width], [0.0, width]], dtype=float)
    return VPath(pts, True, rule="nonzero", src=src)


def block(x, y, length, width, src=1) -> VPath:
    """A closed rectangle of the worksheet with its corner at (`x`, `y`), so that two of them can
    stand where the test wants them."""
    pts = np.array([[x, y], [x + length, y], [x + length, y + width], [x, y + width]],
                   dtype=float)
    return VPath(pts, True, rule="nonzero", src=src)


def ring_svg(r_out=TAPE_R, r_in=12.0, segments=64) -> str:
    """A ring as one element of a drawing: an outline with a hole in it, filled by the even-odd
    rule, which is how a tool with a hole in it is drawn."""
    def loop(r):
        pts = [(r * math.cos(2.0 * math.pi * i / segments),
                r * math.sin(2.0 * math.pi * i / segments)) for i in range(segments)]
        return "M" + " L".join(f"{x:.4f} {y:.4f}" for x, y in pts) + " Z"
    return ('<svg xmlns="http://www.w3.org/2000/svg" width="60mm" height="60mm" '
            'viewBox="0 0 60 60"><path fill-rule="evenodd" d="%s %s"/></svg>'
            % (loop(r_out), loop(r_in)))


def drawing(tmp_path, text, name="tool.svg") -> str:
    """A drawing on disk, the way the file source reads it."""
    path = os.path.join(str(tmp_path), name)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    return path


def spec(tmp_path=None, **kw) -> tool_insert.Spec:
    """An insert of the screwdriver - a drawing on disk when `tmp_path` is given, a rectangle of
    the worksheet otherwise - with the sizes that are not given."""
    kw = dict(DRAWER, **kw)
    if "source" not in kw:
        if tmp_path is None:
            kw.update(source="sheet", sheet=(rect_path(),))
        else:
            kw.update(source="file", file=drawing(tmp_path, SCREWDRIVER))
    return tool_insert.Spec(**kw)


def part(tmp_path=None, **kw) -> mf.Manifold:
    return tool_insert.tool_insert(spec(tmp_path, **kw))


def bbox(m) -> tuple:
    """The bounding box of a manifold as (low, high)."""
    b = np.asarray(m.bounding_box(), dtype=float)
    return b[:3], b[3:]


def size_of(box) -> np.ndarray:
    """How big a bounding box is in x, y and z."""
    lo, hi = box
    return hi - lo


def area(loop) -> float:
    """The signed area of a closed polygon."""
    p = np.asarray(loop, dtype=float)
    return 0.5 * float(np.dot(p[:, 0], np.roll(p[:, 1], -1))
                       - np.dot(p[:, 1], np.roll(p[:, 0], -1)))


def bar(length, width, z0, z1, at=(0.0, 0.0)) -> mf.Manifold:
    """A bar of `length` by `width` between `z0` and `z1`, about `at` in plan."""
    return mf.Manifold.cube([length, width, z1 - z0]).translate(
        (at[0] - 0.5 * length, at[1] - 0.5 * width, z0))


def prism(length, width, radius, z0, z1) -> mf.Manifold:
    """The outline of a tool grown by `radius`, pulled from `z0` to `z1`."""
    return mf.Manifold.extrude(enclosure.rounded_rect(length, width, radius),
                               z1 - z0).translate((0.0, 0.0, z0))


def plug(m, solid) -> float:
    """The volume of plastic that a solid of the test stands in."""
    return (m ^ solid).volume()


def probe(x, y, z0, z1) -> mf.Manifold:
    """A round post that feels for plastic at (`x`, `y`) between `z0` and `z1`."""
    return mf.Manifold.cylinder(z1 - z0, PROBE, PROBE, 32).translate((x, y, z0))


def contours(m, z) -> list:
    """The contours of the insert where the plane `z` crosses it, the biggest first."""
    return sorted((np.asarray(p, dtype=float) for p in m.slice(z).to_polygons()),
                  key=lambda p: -abs(area(p)))


# ------------------------------------------------------------------ the piece

def test_a_drawer_insert_is_the_block_that_was_asked_for():
    m = part(notches=False)
    assert m.status() == mf.Error.NoError and not m.is_empty()
    assert len(m.decompose()) == 1, "the insert fell apart"
    lo, hi = bbox(m)
    assert lo[2] == pytest.approx(0.0, abs=1e-6), "the insert does not stand on the bed"
    assert np.allclose(size_of(bbox(m)), [200.0, 150.0, 30.0], atol=ABS), \
        "the block is not the size that was asked for"
    assert np.allclose(0.5 * (lo[:2] + hi[:2]), 0.0, atol=1e-6), "not centred in x and y"


def test_a_gridfinity_insert_is_a_bin_of_the_size_of_a_plain_bin():
    m = part(**BIN, notches=False)
    plain = gridfinity.gridfinity_bin(BIN["cols"], BIN["rows"], BIN["units"], lip=False)
    assert m.status() == mf.Error.NoError and len(m.decompose()) == 1, "the insert fell apart"
    got, want = size_of(bbox(m)), size_of(bbox(plain))
    assert np.allclose(got[:2], want[:2], atol=ABS), \
        "the tray is not the footprint of a bin of the same squares"
    assert got[2] == pytest.approx(want[2], abs=ABS), "the tray is not as high as a bin"
    assert bbox(m)[0][2] == pytest.approx(0.0, abs=1e-6), "the tray does not stand on the bed"


def test_a_bin_with_magnets_keeps_the_pockets_for_them():
    """The magnets are in the bottom of every foot, and the tray on top of them is full."""
    m = part(**BIN, magnets=True, notches=False)
    assert m.status() == mf.Error.NoError and len(m.decompose()) == 1, "the insert fell apart"
    assert np.allclose(size_of(bbox(m))[:2],
                       [BIN["cols"] * gridfinity.GRID - gridfinity.BIN_GAP,
                        BIN["rows"] * gridfinity.GRID - gridfinity.BIN_GAP], atol=ABS)
    for cx, cy in gridfinity._cells(BIN["cols"], BIN["rows"]):
        for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            x, y = cx + sx * gridfinity.MAGNET_OFFSET, cy + sy * gridfinity.MAGNET_OFFSET
            assert plug(m, mf.Manifold.cylinder(gridfinity.MAGNET_DEPTH - 0.2, 2.0, 2.0, 32)
                        .translate((x, y, 0.0))) == pytest.approx(0.0, abs=1e-6), \
                "the pocket of a magnet is filled"


# ------------------------------------------------------------------ the pocket

def test_the_pocket_is_empty_where_the_tool_goes_and_walled_all_round_it():
    """The pocket is the tool and the room around it, and nothing more: a wall stands where the
    tool is not, and the floor of the insert is under it."""
    top, clear = DRAWER["height"], tool_insert.Spec().clearance
    m = part(notches=False)
    assert plug(m, prism(TOOL_L + 2.0 * (clear - 0.05), TOOL_W + 2.0 * (clear - 0.05),
                         clear - 0.05, top - DEPTH + 0.05, top)) \
        == pytest.approx(0.0, abs=1e-6), "there is plastic where the tool has to come"
    assert plug(m, prism(TOOL_L + 2.0 * (clear + 0.5), TOOL_W + 2.0 * (clear + 0.5),
                         clear + 0.5, top - DEPTH + 0.05, top)) > 0.0, \
        "there is no wall beside the pocket"
    assert plug(m, prism(TOOL_L + 2.0 * clear, TOOL_W + 2.0 * clear, clear,
                         top - DEPTH - 0.5, top - DEPTH + 0.05)) > 0.0, \
        "the floor under the pocket is not there"
    assert plug(m, prism(TOOL_L + 2.0 * clear, TOOL_W + 2.0 * clear, clear,
                         top - DEPTH - 2.0, top - DEPTH - 1.0)) > 0.0, \
        "the insert has no floor at all under the pocket"


def test_a_pocket_is_cut_into_the_tray_of_a_bin_and_not_only_onto_its_floor():
    """The inside of a Gridfinity bin is filled first, so the pocket reaches into the tray and not
    into the air above the floor of the bin."""
    top = BIN["units"] * gridfinity.HEIGHT_UNIT
    clear = tool_insert.Spec().clearance
    m = part(**BIN, notches=False)
    assert plug(m, prism(TOOL_L + 2.0 * (clear - 0.05), TOOL_W + 2.0 * (clear - 0.05),
                         clear - 0.05, top - DEPTH + 0.05, top)) \
        == pytest.approx(0.0, abs=1e-6), "there is plastic where the tool has to come"
    assert plug(m, prism(TOOL_L + 2.0 * (clear + 0.5), TOOL_W + 2.0 * (clear + 0.5),
                         clear + 0.5, top - DEPTH + 0.05, top)) > 0.0, \
        "there is no wall beside the pocket"
    assert plug(m, prism(TOOL_L + 2.0 * clear, TOOL_W + 2.0 * clear, clear,
                         top - DEPTH - 1.0, top - DEPTH - 0.05)) > 0.0, \
        "the pocket came through the floor of the bin"


def test_a_round_tool_gets_a_round_pocket(tmp_path):
    """A tape of 60 mm lies in a pocket of 60 mm and the room around it, round as the tape is."""
    top, clear = 20.0, tool_insert.Spec().clearance
    m = part(source="file", file=drawing(tmp_path, TAPE, "tape.svg"), kind="drawer",
             length=100.0, width=100.0, height=top, notches=False)
    assert m.status() == mf.Error.NoError and len(m.decompose()) == 1, "the insert fell apart"
    got = contours(m, top - 0.5 * DEPTH)
    assert len(got) == 2, "the pocket of the tape is not one pocket"
    p = got[1]
    span = p.max(axis=0) - p.min(axis=0)
    assert np.allclose(span, [2.0 * (TAPE_R + clear)] * 2, atol=0.3), \
        f"the pocket of the tape is not round: {span}"
    assert plug(m, probe(0.0, 0.0, top - DEPTH + 0.05, top)) == pytest.approx(0.0, abs=1e-6), \
        "there is plastic where the tape has to come"
    assert plug(m, probe(TAPE_R + clear + 2.0, 0.0, top - DEPTH + 0.05, top)) > 0.0, \
        "there is no wall beside the tape"


def test_a_hole_in_a_tool_is_filled_in_its_pocket(tmp_path):
    """A ring is one pocket of its outer outline: the hole is not left as an island standing in
    the middle of it, and the floor under the pocket is there."""
    top = DRAWER["height"]
    m = part(source="file", file=drawing(tmp_path, ring_svg(), "ring.svg"), notches=False)
    assert m.status() == mf.Error.NoError and len(m.decompose()) == 1, "the ring fell apart"
    assert len(contours(m, top - 0.5 * DEPTH)) == 2, \
        "the hole of the ring became an island in its pocket"
    inner = 12.0
    assert plug(m, prism(2.0 * (inner - 0.5), 2.0 * (inner - 0.5), inner - 0.5,
                         top - DEPTH + 0.05, top)) == pytest.approx(0.0, abs=1e-6), \
        "an island stands in the pocket where the hole of the ring is"
    assert plug(m, bar(2.0 * (inner - 0.5), 2.0, top - DEPTH - 1.0, top - DEPTH - 0.05)) > 0.0, \
        "the floor under the hole of the ring is not there"


# ------------------------------------------------------------------ the sizes of the tools

def test_a_drawing_is_used_as_it_was_drawn_at_scale_one(tmp_path):
    """There is no width that rescales a tool: a screwdriver of 120 mm makes a pocket of 120 mm
    and the room around it, however big the insert is."""
    top, clear = DRAWER["height"], tool_insert.Spec().clearance
    m = part(tmp_path, notches=False)
    room = TOOL_L + 2.0 * clear
    assert plug(m, bar(room - 0.1, 2.0, top - DEPTH + 0.05, top)) \
        == pytest.approx(0.0, abs=1e-6), "the pocket of a drawing at 1:1 is not as long as the " \
                                         "drawing"
    assert plug(m, bar(room + 0.4, 2.0, top - DEPTH + 0.05, top)) > 0.0, \
        "the pocket of a drawing at 1:1 is longer than the drawing"
    assert plug(m, bar(2.0, TOOL_W + 2.0 * clear - 0.1, top - DEPTH + 0.05, top)) \
        == pytest.approx(0.0, abs=1e-6), "the pocket is not as wide as the tool"


def test_scale_makes_the_tools_half_and_twice_as_big(tmp_path):
    top, clear = DRAWER["height"], tool_insert.Spec().clearance
    for factor in (0.5, 2.0):
        m = part(tmp_path, notches=False, scale=factor, length=260.0, width=200.0)
        room = factor * TOOL_L + 2.0 * clear
        assert plug(m, bar(room - 0.1, 2.0, top - DEPTH + 0.05, top)) \
            == pytest.approx(0.0, abs=1e-6), f"the tools were not scaled to {factor}"
        assert plug(m, bar(room + 0.4, 2.0, top - DEPTH + 0.05, top)) > 0.0, \
            f"the tools were not scaled to {factor}"


def test_several_tools_keep_their_places_to_one_another(tmp_path):
    """Two tools in one drawing stand where they stood, and each gets a pocket of its own."""
    both = (SCREWDRIVER.replace("</svg>", '<rect x="140" y="0" width="40" height="20"/></svg>'))
    m = part(source="file", file=drawing(tmp_path, both, "two.svg"), kind="gridfinity", cols=5,
             rows=1, units=4, notches=False)
    assert m.status() == mf.Error.NoError and len(m.decompose()) == 1, "the insert fell apart"
    top, clear = BIN["units"] * gridfinity.HEIGHT_UNIT, tool_insert.Spec().clearance
    pockets = contours(m, top - 0.5 * DEPTH)[1:]
    assert len(pockets) == 2, "the two tools did not become two pockets"
    spans = sorted(tuple(float(v) for v in (p.max(axis=0) - p.min(axis=0))) for p in pockets)
    assert spans[0] == pytest.approx((40.0 + 2.0 * clear, 20.0 + 2.0 * clear), abs=ABS), \
        f"the pocket of the small tool is the wrong size: {spans[0]}"
    assert spans[1] == pytest.approx((TOOL_L + 2.0 * clear, TOOL_W + 2.0 * clear), abs=ABS), \
        f"the pocket of the screwdriver is the wrong size: {spans[1]}"
    assert spans[1][0] > spans[0][0] * 2.0, "the two tools did not keep their sizes to one another"


# ------------------------------------------------------------------ the finger notch

def test_the_finger_notch_reaches_beside_the_tool_and_without_it_it_is_solid(tmp_path):
    """The notch stands at the middle of the longer side of the pocket and goes past its outline,
    as deep as the pocket, so a finger gets beside the tool and lifts it out."""
    top = DRAWER["height"]
    on = part(tmp_path, notches=True)
    off = part(tmp_path, notches=False)
    r = 0.5 * tool_insert.FINGER
    at = (0.0, 0.5 * TOOL_W + r)              # past the outline of the pocket, in the notch
    assert plug(on, probe(at[0], at[1], top - DEPTH + 0.05, top)) \
        == pytest.approx(0.0, abs=1e-6), "the notch is not there although it was asked for"
    assert plug(off, probe(at[0], at[1], top - DEPTH + 0.05, top)) > 0.0, \
        "there is a notch although it was not asked for"
    assert plug(on, probe(at[0], at[1], top - DEPTH - 1.0, top - DEPTH - 0.05)) > 0.0, \
        "the notch goes deeper than the pocket"


def test_a_notch_never_reaches_out_of_the_insert(tmp_path):
    """A tape of 60 mm in a bin of two squares leaves no room for a notch on either side of it, so
    there is none, and the bin is what it is without notches."""
    tape = dict(source="file", file=drawing(tmp_path, TAPE, "tape.svg"), kind="gridfinity",
                cols=2, rows=2, units=4)
    m = tool_insert.tool_insert(tool_insert.Spec(**tape, notches=True))
    plain = tool_insert.tool_insert(tool_insert.Spec(**tape, notches=False))
    assert m.status() == mf.Error.NoError and len(m.decompose()) == 1, "the insert fell apart"
    assert np.allclose(size_of(bbox(m))[:2],
                       [2 * gridfinity.GRID - gridfinity.BIN_GAP] * 2, atol=ABS), \
        "a notch came out of the tray"
    assert m.volume() == pytest.approx(plain.volume(), abs=1e-6), \
        "there is a notch although the pocket has no room for one"


def test_a_notch_keeps_a_margin_to_the_edge_of_the_insert():
    """A tool that nearly fills the insert in width leaves a little room for the notch to reach
    into: the notch takes what is there and no more, and the wall beside it stays a wall."""
    top, wide = 30.0, 70.0
    m = part(source="sheet", sheet=(block(0.0, 0.0, 120.0, 40.0),), length=200.0, width=wide,
             height=top, notches=True)
    assert m.status() == mf.Error.NoError and len(m.decompose()) == 1, "the insert fell apart"
    r = 0.5 * tool_insert.FINGER
    reach = min(tool_insert.NOTCH_REACH, 0.5 * (wide - 40.0) - r - tool_insert.MARGIN)
    end = 0.5 * 40.0 + reach + r                    # where the notch ends
    assert 0.5 * wide - end == pytest.approx(tool_insert.MARGIN, abs=1e-6), \
        f"the notch ends {0.5 * wide - end} mm from the edge of the insert"
    assert plug(m, probe(0.0, end - 1.0, top - DEPTH + 0.05, top)) \
        == pytest.approx(0.0, abs=1e-6), "the notch does not reach as far as the insert has room"
    assert plug(m, probe(0.0, end + 1.5, top - DEPTH + 0.05, top)) > 0.0, \
        "the notch comes within MARGIN of the edge of the insert"


def test_a_pocket_that_stands_against_an_edge_takes_its_notch_on_the_side_that_has_room():
    """The tall tool of two stands against the far side of the drawer, which leaves no room for a
    notch there: its notch is on the side that has room, and the wall behind the tool stays."""
    top, depth = 25.0, 15.0
    m = part(source="sheet", sheet=(block(0.0, 20.0, 60.0, 30.0), block(70.0, 0.0, 60.0, 10.0)),
             length=150.0, width=60.0, height=top, notches=True)
    assert m.status() == mf.Error.NoError and len(m.decompose()) == 1, "the insert fell apart"
    # the group of both tools is centred, so the tall one reaches from y = -5 to y = 25 of a drawer
    # that reaches to y = 30: its notch is on the other side of it
    assert plug(m, probe(-35.0, -20.0, top - depth + 0.05, top)) \
        == pytest.approx(0.0, abs=1e-6), "the notch of the tall tool is not on the side that has " \
                                        "room for it"
    assert plug(m, probe(-35.0, 28.0, top - depth + 0.05, top)) > 0.0, \
        "a notch was cut where the drawer has no room for one"


# ------------------------------------------------------------------ what the tools need

def test_tools_that_do_not_fit_say_what_they_need(tmp_path):
    """The way out of a pocket that is too small is a bigger insert, and that is what is said."""
    path = drawing(tmp_path, SCREWDRIVER)
    grow = tool_insert.Spec().clearance + tool_insert.MARGIN
    room = (TOOL_L + 2.0 * grow, TOOL_W + 2.0 * grow)
    bin_ = dict(source="file", file=path, kind="gridfinity", cols=1, rows=1, units=4)
    with pytest.raises(ValueError) as exc:
        tool_insert.sizes(tool_insert.Spec(**bin_))
    assert f"{room[0]:.0f} by {room[1]:.0f} mm" in str(exc.value), str(exc.value)
    assert "grid squares" in str(exc.value), str(exc.value)
    with pytest.raises(ValueError):
        tool_insert.tool_insert(tool_insert.Spec(**bin_))
    with pytest.raises(ValueError) as exc:
        tool_insert.tool_insert(tool_insert.Spec(source="file", file=path, kind="drawer",
                                                 length=100.0, width=40.0))
    assert "insert bigger" in str(exc.value), str(exc.value)


def test_sizes_says_what_the_tools_need_and_what_the_insert_has(tmp_path):
    s = tool_insert.sizes(spec(tmp_path, **BIN))
    assert s["tools"] == 1 and s["depth"] == DEPTH
    assert s["need_x"] == pytest.approx(TOOL_L + 8.0) and s["need_y"] == pytest.approx(TOOL_W + 8.0)
    assert s["inside_x"] == pytest.approx(
        BIN["cols"] * gridfinity.GRID - gridfinity.BIN_GAP - 2.0 * tool_insert.TRAY_WALL)
    assert s["inside_y"] == pytest.approx(
        BIN["rows"] * gridfinity.GRID - gridfinity.BIN_GAP - 2.0 * tool_insert.TRAY_WALL)
    assert s["size_x"] == pytest.approx(BIN["cols"] * gridfinity.GRID - gridfinity.BIN_GAP)
    assert s["size_y"] == pytest.approx(BIN["rows"] * gridfinity.GRID - gridfinity.BIN_GAP)
    assert s["size_z"] == pytest.approx(BIN["units"] * gridfinity.HEIGHT_UNIT)
    d = tool_insert.sizes(spec(tmp_path))
    assert (d["size_x"], d["size_y"], d["size_z"]) == (200.0, 150.0, 30.0)
    assert (d["inside_x"], d["inside_y"]) == (200.0, 150.0)
    assert d["tools"] == 1


def test_the_default_insert_is_a_bin_of_two_squares_and_four_units():
    s = tool_insert.numbers(tool_insert.Spec())
    assert s["source"] == tool_insert.DEFAULT_SOURCE == "file"
    assert s["kind"] == "gridfinity" and s["cols"] == 2 and s["rows"] == 1 and s["units"] == 4
    assert (s["length"], s["width"], s["height"]) == (200.0, 150.0, 30.0)
    assert s["clearance"] == 1.0 and s["depth"] == DEPTH
    assert s["notches"] is True and s["magnets"] is False and s["scale"] == 1.0


# ------------------------------------------------------------------ the numbers

def test_the_numbers_are_clamped_to_what_prints():
    small = tool_insert.numbers(tool_insert.Spec(cols=0, rows=-3, units=0, length=1.0, width=1.0,
                                                 height=1.0, clearance=-1.0, depth=-5.0,
                                                 scale=0.0))
    assert small["cols"] == gridfinity.COLS_MIN and small["rows"] == gridfinity.COLS_MIN
    assert small["units"] == gridfinity.UNITS_MIN
    assert small["length"] == drawer_organizer.LENGTH_MIN
    assert small["width"] == drawer_organizer.WIDTH_MIN
    assert small["height"] == drawer_organizer.HEIGHT_MIN
    assert small["clearance"] == tool_insert.CLEAR_MIN
    assert small["scale"] == tool_insert.SCALE_MIN
    assert small["depth"] == pytest.approx(tool_insert.DEPTH_MIN)
    big = tool_insert.numbers(tool_insert.Spec(cols=99, rows=99, units=99, length=9999.0,
                                               width=9999.0, height=9999.0, clearance=99.0,
                                               depth=999.0, scale=999.0))
    assert big["cols"] == gridfinity.COLS_MAX and big["units"] == gridfinity.UNITS_MAX
    assert big["length"] == drawer_organizer.LENGTH_MAX
    assert big["clearance"] == tool_insert.CLEAR_MAX
    assert big["scale"] == tool_insert.SCALE_MAX
    assert big["depth"] == pytest.approx(tool_insert.DEPTH_MAX)


def test_a_pocket_never_comes_through_the_floor_of_the_insert():
    """A deep pocket in a low insert is made as deep as the insert has to give: 2 mm of floor
    always stays under it."""
    for kw in (dict(kind="drawer", height=15.0, depth=60.0),
               dict(kind="gridfinity", cols=2, rows=1, units=2, depth=60.0)):
        s = tool_insert.numbers(tool_insert.Spec(**kw))
        top = (s["units"] * gridfinity.HEIGHT_UNIT if s["kind"] == "gridfinity" else s["height"])
        assert top - s["depth"] >= tool_insert.FLOOR - 1e-9, s
        m = tool_insert.tool_insert(tool_insert.Spec(**dict(kw, source="sheet",
                                                            sheet=(rect_path(40.0, 10.0),))))
        assert m.status() == mf.Error.NoError and len(m.decompose()) == 1, "the insert fell apart"
        assert bbox(m)[0][2] == pytest.approx(0.0, abs=1e-6), "the insert does not stand on the bed"


@pytest.mark.parametrize("bad", (float("nan"), float("inf"), None, "deep"))
def test_a_number_that_is_no_number_is_refused(bad):
    for key in ("clearance", "depth", "scale", "length", "width", "height"):
        with pytest.raises(ValueError):
            tool_insert.sizes(tool_insert.Spec(**{key: bad}))
        with pytest.raises(ValueError):
            tool_insert.tool_insert(tool_insert.Spec(**{key: bad}))


@pytest.mark.parametrize("source", ("text", "Sheet", "", None))
def test_a_source_that_is_no_source_is_refused(source):
    with pytest.raises(ValueError):
        tool_insert.sizes(tool_insert.Spec(source=source, sheet=(rect_path(),)))
    with pytest.raises(ValueError):
        tool_insert.tool_insert(tool_insert.Spec(source=source, sheet=(rect_path(),)))


@pytest.mark.parametrize("kind", ("bin", "Drawer", "", None))
def test_a_kind_that_is_no_kind_is_refused(kind):
    with pytest.raises(ValueError):
        tool_insert.sizes(tool_insert.Spec(kind=kind, sheet=(rect_path(),)))
    with pytest.raises(ValueError):
        tool_insert.tool_insert(tool_insert.Spec(kind=kind, sheet=(rect_path(),)))


@pytest.mark.parametrize("shapes", (
    (),                                                           # nothing selected at all
    (VPath(np.array([[0.0, 0.0], [30.0, 0.0]]), False),),         # one open line
    (VPath(np.array([[0.0, 0.0], [30.0, 0.0], [30.0, 30.0]]), False),),
    (VPath(np.array([[0.0, 0.0], [30.0, 0.0]]), True),),          # a closed line of two points
    (VPath(np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]), True),),
))
def test_a_source_without_a_closed_outline_is_refused(shapes):
    with pytest.raises(ValueError):
        tool_insert.sizes(tool_insert.Spec(source="sheet", sheet=shapes))
    with pytest.raises(ValueError):
        tool_insert.tool_insert(tool_insert.Spec(source="sheet", sheet=shapes))


def test_a_drawing_offered_by_its_name_only_is_refused():
    with pytest.raises(ValueError):
        tool_insert.tool_insert(tool_insert.Spec(source="file", file="   "))


def test_a_drawing_that_is_not_there_is_refused(tmp_path):
    with pytest.raises(ValueError):
        tool_insert.tool_insert(tool_insert.Spec(source="file",
                                                 file=drawing(tmp_path, SCREWDRIVER) + "x"))


def test_a_drawing_of_open_lines_is_refused(tmp_path):
    open_lines = ('<svg xmlns="http://www.w3.org/2000/svg" width="100mm" height="50mm" '
                  'viewBox="0 0 100 50"><path d="M0 0 L40 0 L40 40"/></svg>')
    with pytest.raises(ValueError):
        tool_insert.tool_insert(tool_insert.Spec(source="file",
                                                 file=drawing(tmp_path, open_lines, "open.svg")))


# ------------------------------------------------------------------ the interface

DEFAULTS = {"tool_insert_source": "file", "tool_insert_file": "", "tool_insert_kind": "drawer",
            "tool_insert_cols": 2, "tool_insert_rows": 1, "tool_insert_units": 4,
            "tool_insert_length": 200.0, "tool_insert_width": 150.0, "tool_insert_height": 30.0,
            "tool_insert_clearance": 1.0, "tool_insert_depth": 15.0, "tool_insert_scale": 1.0,
            "tool_insert_notches": True, "tool_insert_magnets": False}


@pytest.fixture()
def win(monkeypatch, tmp_path):
    """A window that starts from the insert this part ships with, whatever a test before left."""
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    w = app_module.MainWindow()
    for key, value in DEFAULTS.items():
        setattr(w.settings, key, value)
    w.settings.save()
    w.doc.dirty = False
    QCoreApplication.processEvents()
    yield w
    for key, value in DEFAULTS.items():
        setattr(w.settings, key, value)
    w.settings.save()
    w.doc.dirty = False
    w.close()


def wait_for_groups(w, count=1, seconds=30.0):
    """Wait for the insert the window is still building, as the tests of the cutter do."""
    deadline = time.monotonic() + seconds
    while len(w.doc.groups) < count and time.monotonic() < deadline:
        _app.processEvents()
        time.sleep(0.005)


def test_the_dialog_makes_an_insert_of_a_drawing_and_remembers_it(win, monkeypatch, tmp_path):
    """One command with a drawing picked off the disk: one group in the model that one undo takes
    away again, and the values that come back the next time the dialog opens."""
    from volura.part_dialogs import ToolInsertDialog
    path = drawing(tmp_path, SCREWDRIVER)

    def pick(*_args, **_kw):
        return path, ""

    def fill(dlg):
        assert isinstance(dlg, ToolInsertDialog), "the command opened another dialog"
        monkeypatch.setattr(QFileDialog, "getOpenFileName", pick)
        dlg.source.setCurrentIndex(dlg.source.findData("file"))
        dlg.file.setText("")
        dlg.browse.click()                    # the file picker of the dialog
        assert dlg.file.text() == path, "the dialog did not take the drawing that was picked"
        assert dlg.kind.currentData() == "drawer", "the dialog did not open on what was remembered"
        dlg.clearance.setValue(1.0)
        dlg.depth.setValue(15.0)
        dlg.scale.setValue(1.0)
        assert not dlg.length.isHidden() and dlg.cols.isHidden(), \
            "a drawer shows the fields of a bin"
        assert dlg.buttonBox.button(QDialogButtonBox.Ok).isEnabled(), \
            f"OK waits on a drawing that is there: {dlg.info.text()}"
        assert "1 tool needs" in dlg.info.text(), f"the dialog miscounts: {dlg.info.text()}"
        assert "128.0 by 28.0" in dlg.info.text(), \
            f"the dialog does not say what the tools need: {dlg.info.text()}"
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.tool_insert_dialog()
    wait_for_groups(win)
    assert len(win.doc.groups) == 1, "the drawing did not become an insert"
    group = win.doc.groups[0]
    assert group.name == "Tool insert", "the group is not named after the part"
    lo, hi = np.asarray(group.bbox(), dtype=float)
    assert lo[2] == pytest.approx(0.0, abs=1e-6), "the insert does not stand on the bed"
    assert hi[0] - lo[0] == pytest.approx(200.0, abs=ABS), "not as wide as the dialog said"
    assert hi[1] - lo[1] == pytest.approx(150.0, abs=ABS), "the block lost its shape"
    assert hi[2] - lo[2] == pytest.approx(30.0, abs=ABS), "not as high as the dialog said"
    settings = app_module.Settings()
    assert settings.tool_insert_source == "file" and settings.tool_insert_file == path
    assert settings.tool_insert_kind == "drawer"
    assert (settings.tool_insert_clearance, settings.tool_insert_depth,
            settings.tool_insert_scale) == (1.0, 15.0, 1.0)
    assert settings.tool_insert_notches is True, "the notches were not remembered"
    win.doc.undo()
    assert not win.doc.groups, "one undo did not take the insert away again"


def test_the_dialog_keeps_the_values_of_the_last_insert(win):
    """The dialog opens on what was picked last time, the way every part of Draw > Parts does."""
    from volura.part_dialogs import ToolInsertDialog
    for key, value in (("tool_insert_kind", "gridfinity"), ("tool_insert_cols", 3),
                       ("tool_insert_rows", 2), ("tool_insert_units", 6),
                       ("tool_insert_length", 120.0), ("tool_insert_width", 90.0),
                       ("tool_insert_height", 45.0), ("tool_insert_clearance", 0.4),
                       ("tool_insert_depth", 22.0), ("tool_insert_scale", 0.5),
                       ("tool_insert_notches", False), ("tool_insert_magnets", True)):
        setattr(win.settings, key, value)
    dlg = ToolInsertDialog(win)
    try:
        assert dlg.kind.currentData() == "gridfinity"
        assert (dlg.cols.value(), dlg.rows.value(), dlg.units.value()) == (3, 2, 6)
        assert dlg.magnets.isChecked(), "the magnets are not remembered"
        assert not dlg.notches.isChecked(), "the notches are not remembered"
        assert dlg.cols.isEnabled() and dlg.length.isHidden(), \
            "a bin shows the fields of a drawer"
        assert (dlg.length.value(), dlg.width.value(), dlg.height.value()) == (120.0, 90.0, 45.0)
        assert (dlg.clearance.value(), dlg.depth.value(), dlg.scale.value()) == (0.4, 22.0, 0.5)
    finally:
        dlg.deleteLater()


def test_the_worksheet_choice_is_out_of_reach_without_a_selection(win):
    """Without closed shapes on the worksheet the dialog cannot promise pockets of them: that
    choice is greyed out, says why and leaves the source on one that has outlines."""
    from volura.part_dialogs import ToolInsertDialog
    win.settings.tool_insert_source = "sheet"
    win.set_mode("3d")
    dlg = ToolInsertDialog(win)
    try:
        item = dlg.source.model().item(dlg.source.findData("sheet"))
        assert not item.isEnabled(), "the worksheet choice can be picked without a selection"
        assert "closed" in item.toolTip().lower(), "the greyed choice does not say why"
        assert dlg.source.currentData() == "file", "the dialog opens on a source with no outlines"
        assert not dlg.buttonBox.button(QDialogButtonBox.Ok).isEnabled(), \
            "OK is on for a drawing that was never picked"
    finally:
        dlg.deleteLater()


def test_the_worksheet_choice_is_offered_again_by_selected_shapes(win):
    from volura.part_dialogs import ToolInsertDialog
    sheet = win.doc.sheet
    path = sheet.add_path(np.array([[0.0, 0.0], [40.0, 0.0], [40.0, 15.0], [0.0, 15.0]]),
                          closed=True, layer=sheet.default_layer("cut"),
                          src=next_src(sheet.paths))
    win.set_mode("2d")
    win.sheet_view.set_selection([path])
    dlg = ToolInsertDialog(win)
    try:
        item = dlg.source.model().item(dlg.source.findData("sheet"))
        assert item.isEnabled(), "the worksheet choice is greyed out with shapes selected"
        dlg.source.setCurrentIndex(dlg.source.findData("sheet"))
        assert dlg.source.currentData() == "sheet", "the dialog will not take the shapes"
        assert len(dlg.sheet_paths) == 1, "the dialog lost the selection on its way in"
        assert dlg.drawing_row.isHidden(), "a worksheet still shows the row of the drawing"
        assert "1 tool needs 48.0 by 23.0" in dlg.info.text(), \
            f"the dialog miscounts: {dlg.info.text()}"
    finally:
        dlg.deleteLater()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))