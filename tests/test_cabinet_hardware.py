"""Hardware for a speaker cabinet: the corner protector, the foot and the handle cup, weighed
as solids.

`cabinet_hardware.corner` gives the cap that goes over the outer corner of a box,
`cabinet_hardware.foot` the puck the cabinet stands on and `cabinet_hardware.handle_cup` the
recessed handle that sits in a hole sawn in a side panel; all three come back as one closed
volume that stands on `z = 0`. These tests weigh them against what they promise: one valid
piece each, the box really does fit between the three walls of the cap and really does keep
its clearance, the walls really are that thick and the outer corner really is rounded, all
three screw holes really do go through and really are countersunk on the outside, the foot
really has its chamfer, its hole and its pad recess where they belong, the handle cup really
is closed at the back, has its flange, its cup, its grip bar and its screw holes where they belong
and nothing overhangs more than 45 degrees, and `handle_cutout` really is the outer size of the cup
walls plus one millimetre. The input that cannot be printed is taken as the nearest input that can.

Run with:  python -m pytest tests/test_cabinet_hardware.py
"""
import math
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import manifold3d as mf  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from volura import cabinet_hardware, geom  # noqa: E402
from volura.speaker_drivers import Driver  # noqa: E402

EDGE, WALL, RADIUS, CLEARANCE = 40.0, 3.0, 6.0, 0.2
SCREW, HEAD = 3.5, 7.0
FOOT_D, FOOT_H, CHAMFER, PAD = 40.0, 12.0, 2.0, 1.0
CUP_W, CUP_H, CUP_D, CUP_FLANGE, GRIP = 120.0, 80.0, 40.0, 12.0, 10.0
#: the little cube a point is weighed with, in mm
PROBE = 0.2
#: the sizes of a part are right to within this, mm: the rounding and the polygons are approximations
ABOUT = 0.05
#: the corner is rounded, so its bounding box is this far off `edge + wall` at most, mm
ROUNDING = 0.5

PARTS = [("corner", cabinet_hardware.corner), ("foot", cabinet_hardware.foot),
         ("handle_cup", cabinet_hardware.handle_cup)]


def bbox(solid):
    """The bounding box of a manifold as (low, high), each three numpy floats."""
    x0, y0, z0, x1, y1, z1 = solid.bounding_box()
    return np.array([x0, y0, z0]), np.array([x1, y1, z1])


def sizes(solid):
    """The three sizes of the bounding box of a manifold, along x, y and z."""
    low, high = bbox(solid)
    return high - low


def plastic(solid, point, probe=PROBE):
    """How much of the little cube of `probe` millimetres around `point` is inside `solid`, in mm3."""
    cube = mf.Manifold.cube([probe] * 3, center=True).translate(tuple(point))
    return (solid ^ cube).volume()


def inside(solid, point, probe=PROBE):
    """True if the little cube around `point` is more than half in the plastic."""
    return plastic(solid, point, probe) > 0.5 * probe ** 3


def outside(solid, point, probe=PROBE):
    """True if the little cube around `point` is clear of the plastic."""
    return plastic(solid, point, probe) < 1e-9


def faces(m):
    """The unit normals, the areas and the heights of the middles of all triangles."""
    v, t = geom.mesh_arrays(m)
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    n = np.cross(b - a, c - a)
    area = 0.5 * np.linalg.norm(n, axis=1)
    return n / np.maximum(2.0 * area[:, None], 1e-30), area, v[t].mean(axis=1)[:, 2]


def box_corner(edge=EDGE, wall=WALL):
    """The corner of the box the cap goes over: `edge` millimetres, its corner at (`wall`,)³."""
    return mf.Manifold.cube([edge, edge, edge]).translate((wall, wall, wall))


@pytest.mark.parametrize("name,make", PARTS, ids=[name for name, _ in PARTS])
def test_both_parts_are_one_valid_solid(name, make):
    solid = make()
    assert solid.status() == mf.Error.NoError
    assert solid.volume() > 0.0
    assert len(solid.decompose()) == 1
    low, _ = bbox(solid)
    assert low[2] == pytest.approx(0.0, abs=1e-6)


def test_corner_is_edge_plus_wall_wide():
    got = sizes(cabinet_hardware.corner(oriented=False))
    assert np.all(got <= EDGE + WALL + 1e-6)
    assert np.allclose(got, EDGE + WALL, atol=ROUNDING)


def test_oriented_is_the_same_solid_laid_on_the_bed():
    raw = cabinet_hardware.corner(oriented=False)
    laid = cabinet_hardware.corner()
    assert laid.volume() == pytest.approx(raw.volume(), rel=1e-9)
    assert bbox(laid)[1] == pytest.approx(bbox(raw)[1], abs=1e-6)


def test_the_box_fits_in_the_corner():
    cap = cabinet_hardware.corner(oriented=False)
    assert (cap ^ box_corner()).volume() < 1e-3


def test_the_wall_is_as_thick_as_it_promises():
    for clearance in (0.0, CLEARANCE, 0.8):
        cap = cabinet_hardware.corner(clearance=clearance, oriented=False)
        assert (cap ^ box_corner()).volume() < 1e-3
        # along x, away from the screw, the plastic runs from the outside to the inner face
        assert inside(cap, (WALL - clearance - 0.2, 10.0, 10.0))
        assert outside(cap, (WALL - clearance + 0.2, 10.0, 10.0))


def test_the_outer_corner_is_rounded():
    cap = cabinet_hardware.corner(oriented=False)
    assert outside(cap, (0.2, 0.2, 0.2))
    # the ball that rounds the corner touches the three faces at their middle of `radius`
    assert inside(cap, (1.0, RADIUS, RADIUS))


def test_a_corner_that_is_not_rounded_is_a_cube():
    cap = cabinet_hardware.corner(radius=0.0, oriented=False)
    assert inside(cap, (0.2, 0.2, 0.2))


def test_the_three_screw_holes_go_through():
    cap = cabinet_hardware.corner(oriented=False)
    mid = 0.5 * (EDGE + WALL)
    for axis in range(3):
        for t in np.linspace(0.4, EDGE + WALL - 0.4, 9):
            point = [mid, mid, mid]
            point[axis] = float(t)
            assert outside(cap, point), "axis %d at %.2f mm" % (axis, t)


def test_the_screw_head_sinks_into_the_outside():
    cap = cabinet_hardware.corner(oriented=False)
    mid = 0.5 * (EDGE + WALL)
    face = 0.15                       # just inside the outer face, where the head is widest
    assert outside(cap, (face, mid + HEAD / 2 - 0.5, mid))
    assert inside(cap, (face, mid + HEAD / 2 + 0.1, mid))


def test_foot_is_the_puck_it_promises():
    assert np.allclose(sizes(cabinet_hardware.foot()), [FOOT_D, FOOT_D, FOOT_H], atol=ABOUT)


def test_the_foot_hole_goes_through():
    foot = cabinet_hardware.foot()
    for z in np.linspace(0.4, FOOT_H - 0.4, 9):
        assert outside(foot, (0.0, 0.0, float(z)))


def test_the_foot_has_a_recess_for_the_pad():
    foot = cabinet_hardware.foot()
    pad_r = 0.5 * (FOOT_D - 2 * cabinet_hardware.PAD_RIM)
    # the pad side is up: the recess is a millimetre deep over most of the foot ...
    assert outside(foot, (0.5 * pad_r, 0.0, FOOT_H - 0.5))
    # ... its floor is `pad` millimetres down, and the rim is left to stand on
    assert inside(foot, (0.5 * pad_r, 0.0, FOOT_H - PAD - 0.2))
    assert inside(foot, (pad_r + 1.5, 0.0, FOOT_H - 0.5))


def test_the_chamfer_is_on_the_rim_that_meets_the_cabinet():
    foot = cabinet_hardware.foot()
    # the chamfer is on the bed: at 0.2 millimetres up it is still CHAMFER - 0.2 in from the rim
    assert inside(foot, (FOOT_D / 2 - CHAMFER - 0.5, 0.0, 0.2))
    assert outside(foot, (FOOT_D / 2 - CHAMFER + 0.5, 0.0, 0.2))
    assert inside(foot, (FOOT_D / 2 - 0.5, 0.0, CHAMFER + 0.5))


def test_the_screw_hole_is_countered_sunk_towards_the_pad():
    foot = cabinet_hardware.foot()
    floor = FOOT_H - PAD              # the floor of the recess, where the head starts to sink
    # a 90 degree countersink loses one millimetre of radius per millimetre of depth
    for drop in (0.25, 0.75):
        radius = HEAD / 2 - PAD - drop
        assert outside(foot, (radius - 0.5, 0.0, floor - drop), probe=0.1)
        assert inside(foot, (radius + 0.5, 0.0, floor - drop), probe=0.1)


@pytest.mark.parametrize("kwargs", [
    dict(),
    dict(edge_mm=10.0),
    dict(wall=6.0),
    dict(radius=0.0),
    dict(radius=40.0),
    dict(clearance=0.0),
    dict(clearance=1.5),
    dict(clearance=9.0),
    dict(head=SCREW),
    dict(head=3.0),
    dict(screw=1.0),
])
def test_a_corner_that_cannot_be_refused_is_still_one_piece(kwargs):
    solid = cabinet_hardware.corner(**kwargs)
    assert solid.status() == mf.Error.NoError
    assert solid.volume() > 0.0
    assert len(solid.decompose()) == 1
    assert bbox(solid)[0][2] == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("kwargs", [
    dict(),
    dict(diameter=10.0, height=3.0),
    dict(chamfer=0.0),
    dict(chamfer=9.0),
    dict(pad_depth=0.0),
    dict(pad_depth=-1.0),
    dict(head=SCREW),
    dict(head=3.0),
    dict(diameter=5.0),
])
def test_a_foot_that_cannot_be_refused_is_still_one_piece(kwargs):
    solid = cabinet_hardware.foot(**kwargs)
    assert solid.status() == mf.Error.NoError
    assert solid.volume() > 0.0
    assert len(solid.decompose()) == 1
    assert bbox(solid)[0][2] == pytest.approx(0.0, abs=1e-6)

# ------------------------------------------------------------------ the handle cup


def test_the_flange_is_the_size_it_promises():
    got = sizes(cabinet_hardware.handle_cup())[:2]
    assert np.allclose(got, [CUP_W + 2 * WALL + 2 * CUP_FLANGE,
                             CUP_H + 2 * WALL + 2 * CUP_FLANGE], atol=1e-6)


def test_the_cup_is_closed_at_the_back():
    """The back of the cup is a plate of `wall`: the hole it sits in stays shut, so the air of the
    box does not leak out, and the cup is far more plastic than a sleeve open at both ends."""
    cup = cabinet_hardware.handle_cup()
    wc, hc = CUP_W + 2 * WALL, CUP_H + 2 * WALL
    assert inside(cup, (0.0, 0.0, 0.5 * WALL))          # the middle of the back is plastic ...
    assert outside(cup, (0.0, 0.0, 0.5 * CUP_D))        # ... and the cup above it is hollow
    # the back plate and the four walls are the least of it: the skirt and the ring of flange
    # add to that, and the grip and the screws take a little away
    assert cup.volume() > 1.5 * (wc * hc * WALL + (wc * hc - CUP_W * CUP_H) * (CUP_D - WALL))


def test_the_walls_rise_the_depth_and_the_flange_sits_on_top_of_them():
    cup = cabinet_hardware.handle_cup()
    top = CUP_D + CUP_FLANGE + WALL
    assert sizes(cup)[2] == pytest.approx(top, abs=1e-6)
    # the walls stand `wall` millimetres thick around the opening, up to `depth`
    assert inside(cup, (0.5 * CUP_W + 0.5 * WALL, 0.0, 0.5 * CUP_D))
    assert inside(cup, (0.0, 0.5 * CUP_H + 0.5 * WALL, 0.5 * CUP_D))
    assert outside(cup, (0.5 * CUP_W + WALL + 0.3, 0.0, 0.5 * CUP_D))
    # the skirt of the flange runs from the top of the walls out to its edge at 45 degrees: at two
    # millimetres up it is two millimetres wider than the wall it starts from
    assert inside(cup, (0.5 * CUP_W + WALL + 1.0, 0.0, CUP_D + 2.0))
    assert outside(cup, (0.5 * CUP_W + WALL + 3.0, 0.0, CUP_D + 2.0))
    # and the flat ring closes the top, as wide as the flange and `wall` thick
    assert inside(cup, (0.5 * CUP_W + WALL + CUP_FLANGE - 0.5, 0.0, top - 0.5))
    assert outside(cup, (0.5 * CUP_W + WALL + CUP_FLANGE + 0.3, 0.0, top - 0.5))


def test_the_four_screw_holes_go_through():
    cup = cabinet_hardware.handle_cup()
    top = CUP_D + CUP_FLANGE + WALL
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            # in the middle of the flat outer part of the ring, clear of the walls of the cup and
            # of the edge of the flange
            x = sx * (0.5 * CUP_W + WALL + 0.5 * CUP_FLANGE)
            y = sy * (0.5 * CUP_H + WALL + 0.5 * CUP_FLANGE)
            # the hole is open from the top face down through the whole flange ...
            for z in np.linspace(CUP_D + 0.5 * CUP_FLANGE + 0.5, top - 0.4, 9):
                assert outside(cup, (x, y, float(z))), "at %.1f, %.1f, %.2f" % (x, y, z)
            # ... and it is a hole in plastic and not in air: the ring stands beside it
            assert inside(cup, (x + sx * (HEAD / 2 + 0.4), y, top - 0.15))


def test_the_screw_head_sinks_into_the_flange():
    cup = cabinet_hardware.handle_cup()
    x = 0.5 * CUP_W + WALL + 0.5 * CUP_FLANGE
    y = 0.5 * CUP_H + WALL + 0.5 * CUP_FLANGE
    face = 0.15                       # just inside the top face, where the head is widest
    assert outside(cup, (x + HEAD / 2 - 0.5, y, CUP_D + CUP_FLANGE + WALL - face))
    assert inside(cup, (x + HEAD / 2 + 0.1, y, CUP_D + CUP_FLANGE + WALL - face))


def test_the_top_inner_edge_is_rounded_into_a_grip_bar():
    cup = cabinet_hardware.handle_cup()
    top = CUP_D + CUP_FLANGE + WALL
    # the sharp corner where the inner face of a wall meets the top of the ring is gone: the round
    # of GRIP millimetres clears it
    assert outside(cup, (0.0, CUP_H / 2 + 0.8, top - 0.8))
    # the wall below the round is still there, and the inner face below the tangent as well
    assert inside(cup, (0.0, CUP_H / 2 + 1.5, top - 6.0))
    assert inside(cup, (0.0, CUP_H / 2 + 0.3, top - 12.0))


def test_handle_cutout_is_the_outer_cup_size_plus_one():
    cup = cabinet_hardware.handle_cup()
    # the walls of the cup, measured between the back and the skirt: the outer size of the cup
    slab = mf.Manifold.cube([400.0, 400.0, 1.0], center=True).translate((0.0, 0.0, 0.5 * CUP_D))
    b = np.asarray((cup ^ slab).bounding_box(), dtype=float)
    cup_w, cup_h = b[3] - b[0], b[4] - b[1]
    assert np.allclose((cup_w, cup_h), (CUP_W + 2 * WALL, CUP_H + 2 * WALL), atol=1e-6)
    w, h = cabinet_hardware.handle_cutout(CUP_W, CUP_H, WALL)
    assert (w, h) == pytest.approx((cup_w + 1.0, cup_h + 1.0))


def test_the_handle_cup_prints_without_support():
    """With the closed back on the bed and the flange up, nothing overhangs more than 45 degrees:
    the skirt of the flange and the countersinks of the screw holes lean at exactly that angle and
    the grip round faces up, so the part needs no support."""
    n, area, z = faces(cabinet_hardware.handle_cup())
    keep = (area > 1e-9) & (z > 0.1) & (n[:, 2] < 0.0)
    lean = np.degrees(np.arcsin(np.clip(-n[:, 2], 0.0, 1.0)))
    assert (lean <= 45.0 + 0.05)[keep].all(), "a face points down, so the cup needs support"


@pytest.mark.parametrize("kwargs", [
    dict(),
    dict(width=10.0, height=10.0, depth=5.0),
    dict(wall=6.0),
    dict(flange=4.0),
    dict(grip_radius=0.0),
    dict(grip_radius=99.0),
    dict(head=SCREW),
    dict(head=3.0),
    dict(head=20.0),
    dict(depth=2.0),
    dict(width=0.0, height=0.0, depth=0.0, wall=0.0, flange=0.0),
])
def test_a_handle_cup_that_cannot_be_refused_is_still_one_piece(kwargs):
    solid = cabinet_hardware.handle_cup(**kwargs)
    assert solid.status() == mf.Error.NoError
    assert solid.volume() > 0.0
    assert len(solid.decompose()) == 1
    assert bbox(solid)[0][2] == pytest.approx(0.0, abs=1e-6)


# ------------------------------------------------------------------ the grille frame

GRILLE_W, GRILLE_H = 400.0, 600.0
GRILLE_BAR, GRILLE_THICK = 20.0, 8.0
GRILLE_BED = (220.0, 220.0)
#: the round magnet the pockets are dug for, across and deep, mm
MAGNET_D, MAGNET_H = 10.0, 3.0


def test_the_pieces_of_the_grille_frame_each_fit_the_bed():
    """A frame of 400 x 600 on a 220 x 220 bed comes in corner pieces and straight bars that
    each fit the bed, one valid volume, standing on `z = 0`."""
    pieces = cabinet_hardware.grille_frame(GRILLE_W, GRILLE_H, bed=GRILLE_BED)
    assert len(pieces) > 4, "a frame longer than the bed should have bars between the corners"
    for name, piece in pieces:
        assert piece.status() == mf.Error.NoError, name
        assert len(piece.decompose()) == 1, name
        low, high = bbox(piece)
        assert low[2] == pytest.approx(0.0, abs=1e-6), name
        assert high[0] - low[0] <= GRILLE_BED[0] + 1e-6, name
        assert high[1] - low[1] <= GRILLE_BED[1] + 1e-6, name


def test_the_pieces_put_together_form_one_frame():
    """The pieces come back where they sit in the frame, so their union is the frame again: one
    volume of the outer size with the inner opening empty."""
    frame = cabinet_hardware.assembled(
        cabinet_hardware.grille_frame(GRILLE_W, GRILLE_H, bed=GRILLE_BED))
    assert frame.status() == mf.Error.NoError
    assert len(frame.decompose()) == 1, "the pieces do not form one frame"
    low, high = bbox(frame)
    assert np.allclose(high - low, (GRILLE_W, GRILLE_H, GRILLE_THICK), atol=1e-6)
    opening = mf.Manifold.cube([GRILLE_W - 2 * GRILLE_BAR - 0.2,
                                GRILLE_H - 2 * GRILLE_BAR - 0.2, 4 * GRILLE_THICK],
                               center=True).translate((0.0, 0.0, 0.5 * GRILLE_THICK))
    assert (frame ^ opening).volume() < 1e-6, "the opening of the frame is not empty"


def test_the_magnet_pockets_are_four_per_side():
    """The pockets take a round magnet of 10 x 3 with a little clearance, two per side, and the
    volume they take is exactly that of eight of them."""
    r = 0.5 * (MAGNET_D + 0.2)
    depth = MAGNET_H + 0.2
    pocket = 0.5 * cabinet_hardware.SEGMENTS * r * r \
        * math.sin(2 * math.pi / cabinet_hardware.SEGMENTS) * depth
    with_pockets = cabinet_hardware.assembled(
        cabinet_hardware.grille_frame(GRILLE_W, GRILLE_H, bed=GRILLE_BED, magnets_per_side=2))
    without = cabinet_hardware.assembled(
        cabinet_hardware.grille_frame(GRILLE_W, GRILLE_H, bed=GRILLE_BED, magnets_per_side=0))
    assert without.volume() - with_pockets.volume() == pytest.approx(8 * pocket, rel=2e-3)


def test_the_front_edge_of_the_frame_is_chamfered():
    """A millimetre off the outer edge at the front, which lies on the bed, and gone at the
    height of the chamfer."""
    frame = cabinet_hardware.assembled(
        cabinet_hardware.grille_frame(GRILLE_W, GRILLE_H, bed=GRILLE_BED))
    assert outside(frame, (GRILLE_W / 2 - 0.5, GRILLE_H / 2 - 0.5, 0.1))
    assert inside(frame, (GRILLE_W / 2 - 0.5, GRILLE_H / 2 - 0.5, 1.5))


def test_the_grille_frame_prints_without_support():
    """With the front on the bed and the back up, nothing overhangs more than 45 degrees: the
    chamfer of the front edge leans at exactly that angle and the pockets open upwards."""
    for _name, piece in cabinet_hardware.grille_frame(GRILLE_W, GRILLE_H, bed=GRILLE_BED):
        n, area, z = faces(piece)
        keep = (area > 1e-9) & (z > 0.1) & (n[:, 2] < 0.0)
        lean = np.degrees(np.arcsin(np.clip(-n[:, 2], 0.0, 1.0)))
        assert (lean <= 45.0 + 0.05)[keep].all(), "a face points down, so a piece needs support"


def test_a_frame_that_fits_the_bed_is_four_corner_pieces():
    """A frame that fits the bed in one piece is four corner pieces and nothing else: the legs
    of the corners reach half the frame and the sides are covered."""
    pieces = cabinet_hardware.grille_frame(200.0, 200.0, bed=GRILLE_BED)
    assert [name for name, _ in pieces] == ["corner bottom-left", "corner bottom-right",
                                            "corner top-left", "corner top-right"]
    frame = cabinet_hardware.assembled(pieces)
    assert len(frame.decompose()) == 1
    low, high = bbox(frame)
    assert np.allclose(high - low, (200.0, 200.0, GRILLE_THICK), atol=1e-6)


def test_grille_size_is_the_recess_minus_two_or_the_outer_front():
    """A flush front gets a frame of the outer width and height; a recessed front one of the
    inner width and height less two millimetres, and the note says which of the two it is and
    where the magnets of the baffle go."""
    from volura import speaker_box as sb
    drv = Driver(name="Test 8", brand="Tested", size_inch=8.0, fs=45.0, qts=0.5, qes=0.6,
                 qms=4.0, vas=12.0, sd=230.0, xmax=3.5, re=6.0, le=0.4, pe=200.0, spl=0.0,
                 cutout=183.0, frame=195.0, depth=95.0, bolts=4, bolt_circle=176.0, bolt_d=5.0)
    d = sb.Design(drv, box="sealed", alignment="manual", vb=60.0)
    ow, _od, oh = sb.cabinet(d)["outer"]
    w, h, note = cabinet_hardware.grille_size(d)
    assert (w, h) == pytest.approx((ow, oh))
    assert "front" in note and "baffle" not in note
    deep = d.with_(recess=20.0)
    bw, _bd, bh = sb.cabinet(deep)["inner"]
    w2, h2, note2 = cabinet_hardware.grille_size(deep)
    assert (w2, h2) == pytest.approx((bw - 2.0, bh - 2.0))
    assert note2 != note and "recess" in note2 and "baffle" in note2


@pytest.mark.parametrize("kwargs", [
    dict(),
    dict(width=100.0, height=100.0),
    dict(width=1000.0, height=2000.0),
    dict(bar=60.0),
    dict(bar=1.0),
    dict(thickness=1.0),
    dict(magnet_d=30.0),
    dict(magnet_h=50.0),
    dict(magnets_per_side=0),
    dict(magnets_per_side=99),
    dict(bed=(30.0, 30.0)),
    dict(width=10.0, height=10.0, bar=60.0, thickness=1.0, magnet_d=30.0),
])
def test_a_grille_frame_that_cannot_be_refused_is_still_pieces_that_fit(kwargs):
    """Input that cannot be printed is taken as the nearest input that can: every piece stays
    within the bed and one valid volume on `z = 0`, whatever the sizes asked for."""
    bed = kwargs.get("bed", GRILLE_BED)
    pieces = cabinet_hardware.grille_frame(kwargs.get("width", GRILLE_W),
                                           kwargs.get("height", GRILLE_H),
                                           bar=kwargs.get("bar", GRILLE_BAR),
                                           thickness=kwargs.get("thickness", GRILLE_THICK),
                                           magnet_d=kwargs.get("magnet_d", MAGNET_D),
                                           magnet_h=kwargs.get("magnet_h", MAGNET_H),
                                           bed=bed,
                                           magnets_per_side=kwargs.get("magnets_per_side", 2))
    assert pieces, "the frame came back without pieces"
    for name, piece in pieces:
        assert piece.status() == mf.Error.NoError, name
        assert len(piece.decompose()) == 1, name
        low, high = bbox(piece)
        assert low[2] == pytest.approx(0.0, abs=1e-6), name
        assert high[0] - low[0] <= bed[0] + 1e-6, name
        assert high[1] - low[1] <= bed[1] + 1e-6, name


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
