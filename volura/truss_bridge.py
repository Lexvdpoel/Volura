"""Truss bridges: a bridge for the laser to build and load-test.

No Qt in this file. It gives the bridge as the flat parts to cut from sheet, as boxgen
panels for the 3D preview and as the layout on the worksheet, so it can be tested on its
own and reused by the worksheet.

A **truss bridge** spans `span` millimetres between two supports on two **side frames**.
A side frame is one flat part: the union of the bars - the bottom chord, the top chord,
the verticals and the diagonals of the `kind`, every bar a `member` wide rectangle on its
centre line with a disc at every node - so the frame is one outline with the triangles of
the truss as holes. "warren" has diagonals that alternate and no verticals, "pratt"
verticals with the diagonals sloping down towards the middle and "howe" verticals with
the diagonals sloping up towards the middle; the bottom chord runs a `member` past both
end nodes, for a bearing on the supports.

**Cross beams** hold the two frames apart and give the bridge its stiffness: one at every
bottom node and every top node, a `member` high strip that slides down into a slot of the
bottom chord and up into a slot of the top chord - a cross-lap, as much of the member of
the frame as of the beam at every crossing, the way the strips of an egg-crate divider
slot into each other. The **deck** is one plate of span by width that lies on the bottom
beams between the frames, a `fit` clear of them on either side.

What goes wrong is a `ValueError` with a word the user can act on: an unknown kind, a
span, height, number of bays, bar width, width or sheet thickness outside its range, a
Warren truss with an odd number of bays, or bays so short the bars merge into a solid.
"""
from __future__ import annotations

import math

import manifold3d as mf
import numpy as np

from . import boxgen, egg_crate
from .i18n import tr
from .vector2d import VPath

#: the kinds of truss a bridge can have
KINDS = ("warren", "pratt", "howe")
#: mm, the span between the supports may not be thinner or fatter than this
SPAN_MIN = 100.0
SPAN_MAX = 1000.0
#: mm, the truss may not be shorter than this; the tallest is half the span
HEIGHT_MIN = 20.0
#: the fewest and the most bays along the span
BAYS_MIN = 2
BAYS_MAX = 20
#: mm, the bars may not be thinner or fatter than this
MEMBER_MIN = 3.0
MEMBER_MAX = 20.0
#: mm, the distance between the two frames may not be thinner or fatter than this
WIDTH_MIN = 30.0
WIDTH_MAX = 300.0
#: mm, the sheet may not be thinner or thicker than this
T_MIN = 1.5
T_MAX = 6.0

#: g/cm³, the weight of plywood the note estimates with
PLY_DENSITY = 0.6
#: mm between two parts on the worksheet
CUT_GAP = 5.0
#: the parts per row of the layout on the worksheet
CUT_ROW = 4
#: the disc that rounds a node is this many times the bar wide across
NODE_ROUND = 0.8


class _Labels:
    """The names of the parts, as the 3D model shows them - translated when they are
    asked for, so they follow the language the user picks after start-up."""

    _TEXT = {"truss": lambda: tr("Truss"), "beam": lambda: tr("Cross beam"),
             "deck": lambda: tr("Deck")}

    def __getitem__(self, kind) -> str:
        return self._TEXT[kind]()

    def keys(self):
        return self._TEXT.keys()


#: the names of the parts, as the 3D model shows them
PANEL_LABELS = _Labels()


# --------------------------------------------------------------------------
#  the geometry of one side frame
# --------------------------------------------------------------------------

def _signed(loop) -> float:
    """The signed area of a closed loop: positive when it runs counter-clockwise."""
    p = np.asarray(loop, dtype=float)
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _area(loop) -> float:
    """The area a closed loop encloses, without regard to its winding."""
    return abs(_signed(loop))


def _ccw(pts) -> np.ndarray:
    """A loop wound counter-clockwise, the way manifold3d likes the loops of a union."""
    p = np.asarray(pts, dtype=float)
    if _signed(p) < 0.0:
        p = p[::-1]
    return np.ascontiguousarray(p)


def _bar(p0, p1, member) -> np.ndarray:
    """One bar of the truss: a `member` wide rectangle on its centre line from p0 to p1."""
    a = np.asarray(p0, dtype=float)
    b = np.asarray(p1, dtype=float)
    u = b - a
    u = u / float(np.hypot(*u))
    n = np.array([-u[1], u[0]]) * (0.5 * member)
    return _ccw([a - n, b - n, b + n, a + n])


def _nodes(kind, span, height, bays):
    """The nodes of one side frame as (x, z) points: the bottom ones and the top ones.

    A Warren truss has no verticals, so its top chord only meets the diagonals at the
    nodes between the two ends; a Pratt or Howe truss has a vertical at every node, so
    its top chord meets the diagonals - and the end verticals - at the ends as well.
    """
    bay = span / bays
    bottom = [(i * bay, 0.0) for i in range(bays + 1)]
    if kind == "warren":
        top = [(i * bay, height) for i in range(1, bays)]
    else:
        top = [(i * bay, height) for i in range(bays + 1)]
    return bottom, top


def _bars(kind, span, height, bays, member):
    """The centre lines of the bars of one side frame, as pairs of points.

    The bottom chord runs a `member` past both end nodes for a bearing on the supports;
    the top chord spans between its two end nodes - for a Warren, which has no verticals,
    those are the first and the last top node, a bay in from the ends, since a top chord
    over the end bays would only stick out unsupported, and a Warren of two bays, with a
    single top node, has no top chord at all. The diagonals: "warren" alternates
    them over the bays, "pratt" slopes them down towards the middle and "howe" up
    towards it, each from the node on the outside of its bay.
    """
    bay = span / bays
    top = _nodes(kind, span, height, bays)[1]
    out = [((-member, 0.0), (span + member, 0.0))]
    if len(top) > 1:
        out.append((top[0], top[-1]))
    if kind != "warren":
        for (x, _z) in _nodes(kind, span, height, bays)[0]:
            out.append(((x, 0.0), (x, height)))         # a vertical at every node
    for i in range(bays):
        x0, x1 = i * bay, (i + 1) * bay
        left = i < bays // 2
        if kind == "warren":
            out.append(((x0, 0.0), (x1, height)) if i % 2 == 0
                       else ((x0, height), (x1, 0.0)))
        elif kind == "pratt":
            out.append(((x0, height), (x1, 0.0)) if left
                       else ((x1, height), (x0, 0.0)))
        else:
            out.append(((x0, 0.0), (x1, height)) if left
                       else ((x1, 0.0), (x0, height)))
    return out


def _frame_contours(kind, span, height, bays, member, t, fit):
    """The side frame as one outer contour with the triangles of the truss as holes.

    Every node gets a disc of radius `NODE_ROUND × member`: it rounds the square ends of
    the bars where they meet and fills the sharp corners between them like a gusset. The
    discs are clipped to the band between the outer edges of the chords and of the end
    verticals, so a disc does not bulge out of the frame - the slots of the cross beams
    stay open notches.

    Every bar and every node disc goes into one CrossSection wound counter-clockwise:
    where two loops overlap the winding number is two and the area stays filled, so the
    CrossSection is the boolean union of the bars and the frame comes out as one outline
    with the triangles of the truss as holes. The slots the cross beams slide into are
    cut out of that union afterwards as clockwise loops - a slot `t + fit` wide and half
    a member deep from the bottom edge of the bottom chord at every bottom node, and the
    same from the top edge of the top chord at every top node - so they are notches in
    the chords and the frame stays one piece.
    """
    bottom, top = _nodes(kind, span, height, bays)
    loops = [_bar(p0, p1, member) for (p0, p1) in _bars(kind, span, height, bays, member)]
    discs = [boxgen._hole_circle(x, z, 2.0 * NODE_ROUND * member)[0] for (x, z) in bottom + top]
    # the discs stay within the outer edges of the chords and of the end verticals
    band = mf.CrossSection([np.array([[-0.5 * member, -0.5 * member],
                                      [span + 0.5 * member, -0.5 * member],
                                      [span + 0.5 * member, height + 0.5 * member],
                                      [-0.5 * member, height + 0.5 * member]], dtype=float)])
    union = (mf.CrossSection(loops, mf.FillRule.NonZero)
             + (mf.CrossSection(discs, mf.FillRule.NonZero) ^ band))
    contours = [np.asarray(q, dtype=float) for q in union.to_polygons()]
    outer = max((q for q in contours if _signed(q) > 0.0), key=_area)
    holes = [q for q in contours if _signed(q) < 0.0]
    w = t + fit
    slots = []
    for (x, _z) in bottom:
        x0, x1 = x - 0.5 * w, x + 0.5 * w
        slots.append([[x0, -0.5 * member], [x0, 0.0], [x1, 0.0], [x1, -0.5 * member]])
    for (x, _z) in top:
        x0, x1 = x - 0.5 * w, x + 0.5 * w
        slots.append([[x0, height], [x0, height + 0.5 * member],
                      [x1, height + 0.5 * member], [x1, height]])
    contours = [np.asarray(q, dtype=float) for q in
                mf.CrossSection([outer] + holes + slots, mf.FillRule.NonZero).to_polygons()]
    outer = max((q for q in contours if _signed(q) > 0.0), key=_area)
    holes = [q for q in contours if _signed(q) < 0.0]
    return outer, holes


# --------------------------------------------------------------------------
#  the cross beams and the deck
# --------------------------------------------------------------------------

def _beam_loop(length, member, t, fit, notch_u, from_top):
    """The closed contour of one cross beam, as it is cut from the sheet.

    A strip `member` high and `length` long with a slot `t + fit` wide and half a member
    deep at every `notch_u`: from the top edge when the beam slides down into a slot of
    the bottom chord (`from_top`), and from the bottom edge when it slides up into a slot
    of the top chord. The contour runs counter-clockwise and starts in the bottom left
    corner, so the slots are notches in the edges and not holes.
    """
    h = 0.5 * member
    w = t + fit
    pts = [(0.0, -h)]
    if from_top:
        pts += [(length, -h), (length, h)]
        for u in sorted(notch_u, reverse=True):
            pts += [(u + 0.5 * w, h), (u + 0.5 * w, 0.0),
                    (u - 0.5 * w, 0.0), (u - 0.5 * w, h)]
        pts.append((0.0, h))
    else:
        for u in sorted(notch_u):
            pts += [(u - 0.5 * w, -h), (u - 0.5 * w, 0.0),
                    (u + 0.5 * w, 0.0), (u + 0.5 * w, -h)]
        pts += [(length, -h), (length, h), (0.0, h)]
    return np.ascontiguousarray(np.array(pts, dtype=float))


def _deck_loop(span, width, fit):
    """The closed contour of the deck: a plate of span by `width - 2 × fit`, the room the
    deck keeps to the frames so it lies between them without touching."""
    w = width - 2.0 * fit
    return np.ascontiguousarray(np.array([[0.0, 0.0], [span, 0.0],
                                          [span, w], [0.0, w]], dtype=float))


# --------------------------------------------------------------------------
#  the bridge
# --------------------------------------------------------------------------

def truss_bridge(kind="warren", span=300.0, height=60.0, bays=6, member=6.0, width=80.0,
                 t=3.0, fit=0.1) -> dict:
    """The truss bridge for the laser to build and load-test, in millimetres.

    `span` is the distance between the two supports, `height` the height of the truss,
    `bays` the number of panels along the span, `member` the width of every bar, `width`
    the distance between the two frames, `t` the thickness of the sheet and `fit` the
    room on a slot. `kind` is `"warren"`, `"pratt"` or `"howe"`, see `_bars`.

    The result is `{"panels", "parts", "cut", "size", "grams", "bar_length", "note"}`:

    - "panels": the parts as boxgen panels, in their place in the bridge - the two side
      frames, the cross beams of the bottom chord from node to node, those of the top
      chord and the deck - for the 3D preview;
    - "parts": the same parts flat, laid out on the worksheet, with the name of every
      part, its contour and its holes;
    - "cut": every loop of that layout, so a worksheet can put it on the cut layer;
    - "size": the (length, width, height) of the bridge in millimetres;
    - "grams": the weight the bridge weighs in plywood;
    - "bar_length": the total length of the bars of one side frame, in millimetres;
    - "note": one line about how much plywood the bridge weighs.
    """
    kind = str(kind or "warren").strip().lower()
    span, height = float(span), float(height)
    bays, member = int(bays), float(member)
    width, t = float(width), float(t)
    fit = max(0.0, float(fit))
    if kind not in KINDS:
        raise ValueError(tr("A truss bridge is Warren, Pratt or Howe."))
    if not SPAN_MIN <= span <= SPAN_MAX:
        raise ValueError(tr("The span of a bridge is between {lo} and {hi} mm.")
                         .format(lo=f"{SPAN_MIN:g}", hi=f"{SPAN_MAX:g}"))
    if not HEIGHT_MIN <= height <= 0.5 * span:
        raise ValueError(tr("The height of a truss is between {lo} mm and half the span: "
                            "at most {hi} mm.")
                         .format(lo=f"{HEIGHT_MIN:g}", hi=f"{0.5 * span:g}"))
    if not BAYS_MIN <= bays <= BAYS_MAX:
        raise ValueError(tr("A truss bridge has between {lo} and {hi} bays.")
                         .format(lo=BAYS_MIN, hi=BAYS_MAX))
    if kind == "warren" and bays % 2:
        raise ValueError(tr("A Warren truss needs an even number of bays."))
    if not MEMBER_MIN <= member <= MEMBER_MAX:
        raise ValueError(tr("The bars of a truss are between {lo} and {hi} mm wide.")
                         .format(lo=f"{MEMBER_MIN:g}", hi=f"{MEMBER_MAX:g}"))
    if not WIDTH_MIN <= width <= WIDTH_MAX:
        raise ValueError(tr("A bridge is between {lo} and {hi} mm wide between its frames.")
                         .format(lo=f"{WIDTH_MIN:g}", hi=f"{WIDTH_MAX:g}"))
    if not T_MIN <= t <= T_MAX:
        raise ValueError(tr("The sheet is between {lo} and {hi} mm thick.")
                         .format(lo=f"{T_MIN:g}", hi=f"{T_MAX:g}"))
    # the smallest triangle of the truss must still have room for a circle of half a
    # member inside the bars, or the bars merge into a solid and there is nothing left
    # to cut
    bay = span / bays
    diag = math.hypot(bay, height)
    if kind == "warren":
        # its triangles have a base of two bays and an apex one node over
        room = bay * height / (bay + diag) - 0.5 * member
    else:
        # its triangles are right-angled, a bay by the height of the truss
        room = 0.5 * (bay + height - diag) - 0.5 * member
    if room < 0.5 * member:
        raise ValueError(tr("The bays are too short for bars this wide"))

    bottom, top = _nodes(kind, span, height, bays)
    frame_loop, frame_holes = _frame_contours(kind, span, height, bays, member, t, fit)
    beam_len = width + 2.0 * t + 2.0 * member
    beam_y0 = -(t + member)                  # a beam runs a member past the frames
    # the mid-planes of the two frames, measured from the start of a beam
    notch_u = (member + 0.5 * t, width + member + 1.5 * t)
    bottom_loop = _beam_loop(beam_len, member, t, fit, notch_u, True)
    top_loop = _beam_loop(beam_len, member, t, fit, notch_u, False)
    deck = _deck_loop(span, width, fit)

    panels = []
    for off in (0.0, width + t):
        panels.append(boxgen.HoledPanel(PANEL_LABELS["truss"],
                                        VPath(frame_loop, True, filled=True),
                                        boxgen._matrix(boxgen.X, boxgen.Z, -boxgen.Y,
                                                       (0.0, off, 0.0)), t, {},
                                        frame_holes))
    for (x, _z) in bottom:
        panels.append(boxgen.Panel(PANEL_LABELS["beam"],
                                   VPath(bottom_loop, True, filled=True),
                                   boxgen._matrix(boxgen.Y, boxgen.Z, boxgen.X,
                                                  (x - 0.5 * t, beam_y0, 0.0)), t, {}))
    for (x, _z) in top:
        panels.append(boxgen.Panel(PANEL_LABELS["beam"],
                                   VPath(top_loop, True, filled=True),
                                   boxgen._matrix(boxgen.Y, boxgen.Z, boxgen.X,
                                                  (x - 0.5 * t, beam_y0, height)), t, {}))
    panels.append(boxgen.Panel(PANEL_LABELS["deck"],
                               VPath(deck, True, filled=True),
                               boxgen._matrix(boxgen.X, boxgen.Y, boxgen.Z,
                                              (0.0, fit, 0.5 * member)), t, {}))

    # the flat parts, laid out in rows on the worksheet
    flat = [(p.name, np.asarray(p.points, dtype=float),
             [np.asarray(h, dtype=float) for h in getattr(p, "holes", ())]) for p in panels]
    boxes = [(q.min(axis=0), q.max(axis=0)) for _name, q, _holes in flat]
    cut, parts = [], []
    for (name, loop, holes), shift in zip(flat, egg_crate._arrange(boxes, CUT_GAP,
                                                                   per_row=CUT_ROW)):
        part = {"name": name,
                "loop": np.ascontiguousarray(loop + shift),
                "holes": [np.ascontiguousarray(q + shift) for q in holes]}
        parts.append(part)
        cut.append(part["loop"])
        cut += part["holes"]

    area = sum(_area(part["loop"]) - sum(_area(h) for h in part["holes"])
               for part in parts)
    grams = area * t * PLY_DENSITY / 1000.0
    bar_length = sum(math.hypot(b[0] - a[0], b[1] - a[1])
                     for a, b in _bars(kind, span, height, bays, member))
    note = tr("Bridge of {g} g of plywood").format(g=round(grams))
    return {"panels": panels, "parts": parts, "cut": cut,
            "size": (span + 2.0 * member, width + 2.0 * t + 2.0 * member,
                     height + member),
            "grams": grams, "bar_length": bar_length, "note": note}