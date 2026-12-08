"""Hardware for a speaker cabinet: a corner protector, a foot, a handle cup and a grille frame,
as printable solids.

No Qt in this file. Every part comes out of here as one closed volume, so they can be tested on
their own and reused in the model and in the export.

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

A **handle cup** is a recessed handle that sits in a rectangular hole sawn in a side panel. It is
closed at the back, so the hole it sits in stays shut and the air of the box does not leak out: a
cup of walls `wall` millimetres thick reaches into the box, a flange on top of them lies on the
outside of the panel, and the inner edge of the opening is rounded into a grip bar that the fingers
grab. Four countersunk screws hold the flange, and `handle_cutout` gives the hole to saw in the
panel.

A **grille frame** holds the acoustic cloth that is stretched over the drivers: a rectangular ring
of bars that the cloth is glued or stapled around at the back, held to the cabinet with round
magnets in pockets in its back face. A frame is bigger than the bed, so it comes out of
`grille_frame` split into pieces that each fit the bed - corner L-pieces and straight bars - that
join with square butt joints that are glued, and every piece prints flat with its back face up.
`grille_size` says which size the frame of a cabinet is and where the magnets of the baffle go.

All four come back in the orientation they print in: the corner protector on one of its walls with
the open corner up, the foot with the pad side up and its bottom on `z = 0`, the handle cup with its
closed back on `z = 0`, its walls up and its flange at the top, and the grille frame flat with its
front on `z = 0` and the pockets of its magnets opening upwards.
"""
from __future__ import annotations

import math

import manifold3d as mf
import numpy as np

from .i18n import tr

#: the straight pieces a round hole, a round puck or a round corner is approximated with
SEGMENTS = 64
#: mm past a cut face, so a cut leaves no skin behind
MARGIN = 0.5
#: mm of plastic between the pad recess and the rim of the foot, on the radius
PAD_RIM = 3.0
#: the chamfer on the front outer edge of a grille frame, mm
GRILLE_CHAMFER = 1.0
#: mm of clearance a magnet pocket gets over its magnet, in diameter and in depth
GRILLE_FIT = 0.2
#: mm a magnet pocket centre keeps from a joint, past its own radius
GRILLE_JOINT_GAP = 1.5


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


def handle_cutout(width, height, wall):
    """The hole to saw in the panel for a handle cup: the outer size of the cup walls plus one
    millimetre, so the cup drops in without forcing. `width`, `height` and `wall` are the ones
    of `handle_cup`: its walls are `width + 2 wall` by `height + 2 wall` on the outside, `wall`
    millimetres thick."""
    return (float(width) + 2.0 * float(wall) + 1.0,
            float(height) + 2.0 * float(wall) + 1.0)


def handle_cup(width=120.0, height=80.0, depth=40.0, wall=3.0, flange=12.0,
               grip_radius=10.0, screw=3.5, head=7.0) -> mf.Manifold:
    """A recessed handle that sits in a rectangular hole in a side panel, as one printable
    volume.

    The cup is closed at the back, so the hole it sits in stays shut and the air of a sealed or
    vented box does not leak out: a back plate of `wall` millimetres, four walls of `wall`
    millimetres around an opening of `width` by `height` millimetres, and a flange on top of them
    that lies on the outside of the panel. The flange sticks out `flange` millimetres all round
    the walls; its underside is a skirt that runs from the top of the walls out to the edge of the
    flange over `flange` millimetres of height and so leans at 45 degrees, and its top is a flat
    ring `wall` thick. Four countersunk screws of `screw` millimetres with a 90 degree countersink
    of `head` millimetres hold it, one in the middle of the flat outer part of the ring, head up
    on the outside of the cabinet and the screw down through the flange into the panel around the
    hole. The fingers go in at the flange and hook on the inner edge of the opening at +y, one of
    the two sides that run along the width, which is rounded to `grip_radius` millimetres into a
    grip bar. The hole to saw in the panel is the outer size of the cup walls plus one millimetre,
    which `handle_cutout` gives.

    It comes back the way it prints: the closed back lies on `z = 0`, the walls rise to `depth`,
    the skirt runs from `depth` to `depth + flange` and the ring from there to
    `depth + flange + wall`, which is the whole height of the part. Nothing overhangs more than 45
    degrees - the skirt and the countersinks of the screw holes lean at exactly that angle and the
    grip round faces up - so the part needs no support.
    """
    w, h = max(1.0, float(width)), max(1.0, float(height))
    wall = max(1.0, float(wall))
    depth = max(2.0 * wall + 1.0, float(depth))
    fl = max(head + 1.0, float(flange))                 # the screws must fit in the ring
    top = depth + fl + wall                             # the top of the ring, the outside
    g = max(0.0, min(float(grip_radius), depth, 0.5 * h, wall + fl))
    wc, hc = w + 2.0 * wall, h + 2.0 * wall             # the outside of the walls of the cup
    wf, hf = wc + 2.0 * fl, hc + 2.0 * fl               # the outside of the flange

    # the closed cup on the bed, the skirt that leans 45 degrees out to the edge of the flange and
    # the flat ring on top of it, one straight way through all three
    part = mf.Manifold.cube([wc, hc, depth], center=True).translate((0.0, 0.0, 0.5 * depth))
    skirt = mf.Manifold.extrude(mf.CrossSection.square([wc, hc], center=True), fl,
                                scale_top=(wf / wc, hf / hc))
    part = part + skirt.translate((0.0, 0.0, depth))
    part = part + mf.Manifold.cube([wf, hf, wall], center=True) \
        .translate((0.0, 0.0, top - 0.5 * wall))
    # the cup is open towards the flange and closed at the back, which stays `wall` thick
    cut = top + MARGIN - wall
    part = part - mf.Manifold.cube([w, h, cut], center=True) \
        .translate((0.0, 0.0, wall + 0.5 * cut))

    if g > 0.0:
        # the grip bar: of the square at the inner edge of the opening, where the inner face of a
        # wall meets the top of the ring, the plastic that goes is what the round that touches
        # both faces does not fill; the round faces up and into the cup, so it needs no support
        corner = mf.Manifold.cube([w, g, g]).translate((-0.5 * w, 0.5 * h, top - g))
        barrel = mf.Manifold.cylinder(w, g, g, SEGMENTS) \
            .rotate((0.0, 90.0, 0.0)) \
            .translate((-0.5 * w, 0.5 * h + g, top - g))
        part = part - (corner - barrel)

    # the screws stand in the middle of the flat outer part of the ring, the head on the top face -
    # the outside of the cabinet when the cup is mounted - and the screw down into the panel
    xs = 0.5 * w + wall + 0.5 * fl
    ys = 0.5 * h + wall + 0.5 * fl
    holes = [_screw(fl + wall, screw, head).rotate((180.0, 0.0, 0.0))
             .translate((sx * xs, sy * ys, top))
             for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)]
    return part - (holes[0] + holes[1] + holes[2] + holes[3])


def _grille_plan(width, height, bar=20.0, thickness=8.0, magnet_d=10.0, magnet_h=3.0,
                 bed=(220.0, 220.0), per_side=2):
    """What a grille frame prints as: the size it takes, the pieces and the magnet pockets.

    The frame is a rectangular ring of `width` by `height` millimetres on the outside with bars
    `bar` millimetres wide, and it is cut into four corner L-pieces whose legs run as far as the
    bed and the frame allow - a side that fits the bed is covered by the corners alone - and into
    straight bars where a side is longer than the bed. The answer is `(w, h, bar, thickness,
    pieces, pockets)`: the sizes the clamps settled on, the pieces as `(name, rectangles)` with the
    rectangles `(x0, y0, x1, y1)` in the frame coordinates `grille_frame` builds in, and the magnet
    pockets as `(x, y, radius, depth)` on the back face, `per_side` per side spread evenly and
    pushed clear of every joint. Input that cannot be printed is taken as the nearest input that
    can: the bars are never wider than the frame, the legs never reach past the bed, a pocket is
    never wider than its bar and never deeper than the thickness leaves.
    """
    w, h = max(10.0, float(width)), max(10.0, float(height))
    th = max(1.0, float(thickness))
    bar = max(1.0, min(float(bar), 0.4 * min(w, h)))
    bx, by = max(1.0, float(bed[0])), max(1.0, float(bed[1]))
    # the corner legs: a leg reaches half the frame or the bed, whichever is less, so two corners
    # on one side never overlap and every piece stays within the bed
    leg_x = min(bx, 0.5 * w)
    leg_y = min(by, 0.5 * h)

    def straight(length, leg, limit):
        """How many straight bars a side of `length` needs between its two corners, how long they
        are and where the joints of that side are along it."""
        span = length - 2.0 * leg
        cuts = [leg, length - leg]
        if span <= 0.5:
            return 0, 0.0, cuts
        count = max(1, int(math.ceil(span / limit - 1e-9)))
        cuts += [leg + i * span / count for i in range(1, count)]
        return count, span / count, cuts

    n_tb, step_tb, cuts_tb = straight(w, leg_x, bx)     # the top and the bottom side
    n_lr, step_lr, cuts_lr = straight(h, leg_y, by)     # the left and the right side

    w2, h2 = 0.5 * w, 0.5 * h
    pieces = [
        ("corner bottom-left", [(-w2, -h2, -w2 + leg_x, -h2 + bar),
                                (-w2, -h2, -w2 + bar, -h2 + leg_y)]),
        ("corner bottom-right", [(w2 - leg_x, -h2, w2, -h2 + bar),
                                 (w2 - bar, -h2, w2, -h2 + leg_y)]),
        ("corner top-left", [(-w2, h2 - bar, -w2 + leg_x, h2),
                             (-w2, h2 - leg_y, -w2 + bar, h2)]),
        ("corner top-right", [(w2 - leg_x, h2 - bar, w2, h2),
                              (w2 - bar, h2 - leg_y, w2, h2)]),
    ]
    for i in range(n_tb):
        x0 = -w2 + leg_x + i * step_tb
        pieces.append(("bottom bar %d" % (i + 1), [(x0, -h2, x0 + step_tb, -h2 + bar)]))
        pieces.append(("top bar %d" % (i + 1), [(x0, h2 - bar, x0 + step_tb, h2)]))
    for i in range(n_lr):
        y0 = -h2 + leg_y + i * step_lr
        pieces.append(("left bar %d" % (i + 1), [(-w2, y0, -w2 + bar, y0 + step_lr)]))
        pieces.append(("right bar %d" % (i + 1), [(w2 - bar, y0, w2, y0 + step_lr)]))

    pockets = []
    n = min(8, max(0, int(per_side)))
    if n:
        r = max(0.25, min(0.5 * (float(magnet_d) + GRILLE_FIT), 0.5 * bar - 0.5))
        depth = max(0.2, min(float(magnet_h) + GRILLE_FIT, th - 0.5))
        gap = r + GRILLE_JOINT_GAP

        def place(length, cuts):
            """The pocket centres along one side, pushed clear of its joints."""
            out = []
            for i in range(n):
                t = length * (i + 0.5) / n
                for cut in cuts:
                    if abs(t - cut) < gap:
                        t = cut + gap if t >= cut else cut - gap
                out.append(min(max(t, gap), length - gap))
            return out

        for t in place(w, cuts_tb):
            pockets += [(t - w2, -h2 + 0.5 * bar, r, depth), (t - w2, h2 - 0.5 * bar, r, depth)]
        for t in place(h, cuts_lr):
            pockets += [(-w2 + 0.5 * bar, t - h2, r, depth), (w2 - 0.5 * bar, t - h2, r, depth)]

    return w, h, bar, th, pieces, pockets


def grille_split(width, height, bar=20.0, bed=(220.0, 220.0)):
    """The pieces a frame of `width` by `height` millimetres is cut into, as `(name, rectangles)`
    in the frame coordinates `grille_frame` builds in - what the dialog counts to say in how many
    pieces a frame of a cabinet comes."""
    _w, _h, _bar, _th, pieces, _pockets = _grille_plan(width, height, bar, bed=bed, per_side=0)
    return pieces


def grille_frame(width, height, bar=20.0, thickness=8.0, magnet_d=10.0, magnet_h=3.0,
                 bed=(220.0, 220.0), magnets_per_side=2):
    """A frame for the acoustic cloth over the drivers, split into pieces that fit the bed.

    The frame is a rectangular ring of `width` by `height` millimetres on the outside, with bars
    `bar` millimetres wide and `thickness` millimetres thick and a 1 millimetre chamfer on the
    outer edge of its front - the side the eye sees and the cloth does not touch. The cloth is
    glued or stapled around the back and the frame holds to the cabinet with round magnets of
    `magnet_d` by `magnet_h` millimetres in pockets of `magnet_d + 0.2` across and
    `magnet_h + 0.2` deep in that back face, `magnets_per_side` per side spread evenly and none in
    a joint; the matching pockets are drilled in the baffle at the same spots, see `grille_size`.

    It is split so that every piece fits the bed (`bed` in x and y): four corner L-pieces whose
    legs run as far as the bed and the frame allow, and straight bars where a side is longer than
    the bed - a frame that fits the bed in one piece is four corner pieces and nothing else. The
    pieces join with square butt joints that are glued, and come back the way they print: flat,
    the front on `z = 0`, the back face with its pockets opening upwards on top, and each where it
    sits in the frame in x and y, so `assembled` puts them back together as one frame.
    """
    w, h, bar, th, pieces, pockets = _grille_plan(width, height, bar, thickness, magnet_d,
                                                  magnet_h, bed, magnets_per_side)
    ring = mf.Manifold.cube([w, h, th], center=True).translate((0.0, 0.0, 0.5 * th))
    ring = ring - mf.Manifold.cube([w - 2.0 * bar, h - 2.0 * bar, th + 2.0 * MARGIN],
                                   center=True).translate((0.0, 0.0, 0.5 * th))
    # the chamfer on the front outer edge, at 45 degrees: at z = 0 the footprint is the chamfer
    # smaller all round and it grows to the full size at the height of the chamfer
    ch = max(0.0, min(GRILLE_CHAMFER, 0.25 * th, 0.25 * bar))
    if ch > 0.0:
        taper = mf.Manifold.extrude(mf.CrossSection.square([w - 2.0 * ch, h - 2.0 * ch],
                                                           center=True), ch,
                                    scale_top=(w / (w - 2.0 * ch), h / (h - 2.0 * ch)))
        ring = ring - (mf.Manifold.cube([w, h, ch], center=True)
                       .translate((0.0, 0.0, 0.5 * ch)) - taper)
    # the magnet pockets, open upwards in the back face and clear of every joint
    for x, y, r, depth in pockets:
        ring = ring - mf.Manifold.cylinder(depth + MARGIN, r, r, SEGMENTS) \
            .translate((x, y, th - depth))
    # the pieces: the ring cut to the footprint of each piece, so the joints are exact
    out = []
    for name, rects in pieces:
        region = None
        for x0, y0, x1, y1 in rects:
            cell = mf.Manifold.cube([x1 - x0, y1 - y0, th + 2.0 * MARGIN]) \
                .translate((x0, y0, -MARGIN))
            region = cell if region is None else region + cell
        out.append((name, ring ^ region))
    return out


def assembled(pieces):
    """The pieces of `grille_frame` put back together as one frame: they come back where they sit
    in the frame, so the union is the frame again, as one volume."""
    m = None
    for _name, piece in pieces:
        m = piece if m is None else m + piece
    return m


def grille_size(design):
    """The size of the grille frame for this cabinet, and where the magnets of the baffle go.

    A recessed front leaves a recess in which the frame sits: the frame is the inner width and
    height less two millimetres, one millimetre of clearance all round. A flush front has no
    recess and the frame covers the whole front: the outer width and height. The magnets go in the
    pockets in the back face of the frame and the matching pockets are drilled in the baffle - or
    in the front, when it is flush - at the same spots, mirrored through the frame.
    """
    from . import speaker_box
    cab = speaker_box.cabinet(design)
    bw, _bd, bh = (float(v) for v in cab["inner"])
    ow, _od, oh = (float(v) for v in cab["outer"])
    if max(0.0, float(getattr(design, "recess", 0.0))) > 0.0:
        note = tr("The frame sits in the recess of the front with 1 mm to spare all round; drill "
                  "the pockets for the magnets in the baffle at the same spots as the pockets in "
                  "the back of the frame")
        return bw - 2.0, bh - 2.0, note
    note = tr("The frame covers the front of the cabinet; drill the pockets for the magnets in "
              "the front at the same spots as the pockets in the back of the frame")
    return ow, oh, note
