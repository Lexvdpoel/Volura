"""Hardware for a speaker cabinet: a corner protector and a foot, as printable solids.

No Qt in this file. Both parts come out of here as one closed volume each, so they can be tested
on their own and reused in the model and in the export.

A **corner protector** is a cap that goes over the outer corner of a box, the corner where three
faces of the cabinet meet. It is a cube of `edge_mm + wall` millimetres on each side with its
outer corner rounded to `radius` millimetres, hollowed out so that the box fits: the three inner
faces of the cap sit `clearance` millimetres behind the three outer faces of the box, so the box
slides in without being forced and the cap sits on the wood instead of on the air. Three
countersunk screws hold it, one through the middle of each wall and straight into the box, so the
screw is perpendicular to the wall it goes through.

A **foot** is a puck that a cabinet stands on. It is a cylinder of `diameter` and `height`, with a
chamfer on the rim that meets the cabinet, a countersunk screw along its axis, and a shallow
recess on that same side for a felt or rubber pad, so the screw head hides in the recess, the pad
is what touches the floor, and the foot can be glued or screwed to the cabinet.

Both come back in the orientation they print in: the corner protector on one of its walls with the
open corner up, the foot with the pad side up and its bottom on `z = 0`.
"""
from __future__ import annotations

import manifold3d as mf
import numpy as np

#: the straight pieces a round hole, a round puck or a round corner is approximated with
SEGMENTS = 64
#: mm past a cut face, so a cut leaves no skin behind
MARGIN = 0.5
#: mm of plastic between the pad recess and the rim of the foot, on the radius
PAD_RIM = 3.0


def _screw(length, screw, head):
    """A countersunk screw hole along Z from `z = 0` to `z = length`, the head at `z = 0`.

    The rod is `screw` millimetres wide the whole way; at the head a 90 degree countersink opens
    out to `head` millimetres at the face, which loses one millimetre of radius per millimetre of
    depth. A head that is no wider than the screw gives a plain hole.
    """
    rs, rh = 0.5 * float(screw), 0.5 * float(head)
    rod = mf.Manifold.cylinder(length + 2 * MARGIN, rs, rs, SEGMENTS).translate((0, 0, -MARGIN))
    if rh <= rs:
        return rod
    depth = rh - rs                       # a 90 degree countersink: one mm of radius per mm
    sink = mf.Manifold.cylinder(depth + MARGIN, rh + MARGIN, rs, SEGMENTS) \
        .translate((0, 0, -MARGIN))
    return rod + sink


def _on_the_bed(solid):
    """The same solid, moved down so that it stands on `z = 0`."""
    z0 = solid.bounding_box()[2]
    return solid.translate((0.0, 0.0, -float(z0)))


def corner(edge_mm=40.0, wall=3.0, radius=6.0, clearance=0.2, screw=3.5, head=7.0,
           oriented=True) -> mf.Manifold:
    """A cap over the outer corner of a box, as one printable volume.

    The cap is `edge_mm + wall` millimetres on each side. Its outer corner is rounded to `radius`
    millimetres, and the box corner is taken out of it: the three inner faces of the cap lie at
    `wall - clearance` from the outer corner, so a box of `edge_mm` millimetres whose corner sits
    at (`wall`, `wall`, `wall`) fits between the three walls with `clearance` millimetres to spare,
    and never touches them. The clearance counts as at most half the wall, so the cap always keeps
    a wall to screw into. Three countersunk screws hold it, one through the middle of each wall and
    perpendicular to it: a hole of `screw` millimetres with a 90 degree countersink of `head`
    millimetres at the outside, so the head sits flush and the screw goes into the wood.

    It prints standing on the wall that lies on `z = 0`, with the open corner facing up along
    +x +y +z; standing it on its rounded outer corner instead would print all three walls as
    overhangs, so it is never returned that way. `oriented = False` gives the same solid in the
    frame it is built in, the outer corner at the origin, which is what the tests measure the box
    against.
    """
    edge = float(edge_mm)
    w = float(wall)
    size = edge + w
    r = max(0.0, min(float(radius), 0.5 * size))
    c = min(max(0.0, float(clearance)), 0.5 * w)

    cap = mf.Manifold.cube([size, size, size])
    if r > 0.0:
        # the rounded outer corner: of the little cube at the corner, the plastic that goes is
        # what the ball that touches its three faces does not fill
        cell = mf.Manifold.cube([r, r, r])
        ball = mf.Manifold.sphere(r, SEGMENTS).translate((r, r, r))
        cap = cap - (cell - ball)

    # the box corner: hollowed out far enough that the box, which starts at `wall` on all three
    # axes, fits without touching the cap anywhere
    inner = w - c
    reach = size - inner + MARGIN
    cap = cap - mf.Manifold.cube([reach, reach, reach]).translate((inner, inner, inner))

    # one screw through the middle of each wall, the head on the outside and the screw into the
    # box: the same hole, turned onto the axis of that wall and moved to its middle
    mid = 0.5 * size
    turns = np.array([[0.0, 90.0, 0.0], [-90.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    seats = np.array([[0.0, mid, mid], [mid, 0.0, mid], [mid, mid, 0.0]])
    holes = [_screw(size, screw, head).rotate(tuple(map(float, turn)))
             .translate(tuple(map(float, seat))) for turn, seat in zip(turns, seats)]
    cap = cap - (holes[0] + holes[1] + holes[2])

    return _on_the_bed(cap) if oriented else cap


def foot(diameter=40.0, height=12.0, chamfer=2.0, screw=3.5, head=7.0,
         pad_depth=1.0) -> mf.Manifold:
    """A foot for a cabinet to stand on, as one printable volume.

    A puck of `diameter` millimetres and `height` millimetres, with a 45 degree chamfer of
    `chamfer` millimetres on the rim that meets the cabinet. Along its axis runs a screw of `screw`
    millimetres with a 90 degree countersink of `head` millimetres, and on that same side — the
    side that carries the pad and so touches the floor when the cabinet stands on it — is a recess
    of `pad_depth` millimetres deep and `diameter - 2 PAD_RIM` millimetres across for a felt or
    rubber pad. The screw is driven in from that side: its head sinks into the countersink at the
    bottom of the recess and the pad is glued over it, so nothing shows and nothing touches the
    floor but the pad.

    It comes back with the pad side up and its bottom on `z = 0`, which is the way it prints: the
    chamfered rim on the bed and the recess facing up, so neither of them needs support.
    """
    d = float(diameter)
    r = 0.5 * d
    h = float(height)
    ch = max(0.0, min(float(chamfer), 0.5 * h, 0.5 * r))
    pad_r = 0.5 * (d - 2.0 * PAD_RIM)
    pad = max(0.0, float(pad_depth))

    body = mf.Manifold.cylinder(h, r, r, SEGMENTS)
    if ch > 0.0:
        # the chamfer: everything outside the cone that runs from the rim inwards and upwards
        ring = mf.Manifold.cylinder(ch + MARGIN, r + MARGIN, r + MARGIN, SEGMENTS) \
            .translate((0.0, 0.0, h - ch))
        cone = mf.Manifold.cylinder(ch, r, r - ch, SEGMENTS).translate((0.0, 0.0, h - ch))
        body = body - (ring - cone)
    if pad_r > 0.0 and pad > 0.0:
        # the recess the pad sits in, on the same side as the head of the screw
        body = body - mf.Manifold.cylinder(pad + MARGIN, pad_r, pad_r, SEGMENTS) \
            .translate((0.0, 0.0, -MARGIN))
    body = body - _screw(h, screw, head)

    # the pad side is the side that touches the pad when the foot is mounted, so it comes up
    body = body.rotate((180.0, 0.0, 0.0))
    return _on_the_bed(body)