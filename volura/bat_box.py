"""Bat boxes: the flat parts of a crevice box for bats, for the laser or the mill.

No Qt in this file. A bat box is a tall, narrow box that is open at the bottom: a back
plate that reaches below the box and so becomes the landing board, two narrow sides, a
front in two plates with a ventilation slot between them and a roof that overhangs the
front. The chamber between the back and the front is a crevice of `gap` millimetres —
the width bats like to cling in — and the inside of the back and of the landing board
carries horizontal grooves, every `groove_pitch` millimetres, for their feet. It is a
plain butt-joint construction of panels, joined with screws and marked with pilot holes,
on the panels of `volura/boxgen.py`, so the parts land on the worksheet and the assembled
box shows in the 3D model with `panels_to_manifolds`, the same way the birdhouse and the
bird feeder do.

Millimetres throughout. The world of the assembled box: x across the width, y from the
front to the back, z up from the bottom edge of the sides. The back is `w + 2t` wide and
`h + landing` high: its top is the roof line at the back of the sides and it reaches
`landing` below the bottom edge of the sides, and that part below the box is the landing
board. The front stands at y = 0..t, the chamber between it and the back at
y = t..t + gap and the back at y = t + gap..2t + gap; the two sides close the chamber at
its ends, `gap` deep and `h` high at the back, their top edge dropping `SIDE_DROP` to the
front so the roof sheds rain. The roof lies on that sloping edge, overhangs the sides by
`ROOF_SIDE_OVERHANG` and the front by `ROOF_FRONT_OVERHANG`. The front is two plates over
the chamber: the upper one from the roof down to 70 % of the height, then the
ventilation slot of `vent` millimetres, then the lower one down to the bottom edge of the
sides. Nothing closes the bottom — the entrance is the open bottom between front and
back, `gap` wide.

The grooves are engraved lines 1 mm wide across the whole inside face of the back, from
the bottom of the landing to the roof: the laser engraves them, the mill cuts them half
deep. Two keyholes near the top hang the box on a screw. **Rough-sawn, untreated wood**
only, and a spot 3 to 5 m high in the sun, facing south to west, with a free flight path
below it.
"""
from __future__ import annotations

import math

import numpy as np

from .birdhouse import _circle, _pilot_run
from .boxgen import HoledPanel, Panel, _matrix
from .i18n import tr
from .vector2d import TOL, VPath, arc_points

#: the sizes of the box and the ranges the dialog and the core allow (mm)
WIDTH_MIN, WIDTH_MAX = 150.0, 500.0
HEIGHT_MIN, HEIGHT_MAX = 250.0, 800.0
GAP_MIN, GAP_MAX = 12.0, 30.0
THICKNESS_MIN, THICKNESS_MAX = 8.0, 25.0
LANDING_MIN, LANDING_MAX = 50.0, 200.0
VENT_MIN, VENT_MAX = 0.0, 30.0
PITCH_MIN, PITCH_MAX = 3.0, 50.0

#: the default sizes of a new dialog (mm)
DEFAULT_W = 250.0
DEFAULT_H = 400.0
DEFAULT_GAP = 20.0
DEFAULT_T = 15.0
DEFAULT_LANDING = 100.0
DEFAULT_VENT = 15.0
DEFAULT_PITCH = 10.0

#: the engraved line of a groove is this wide (mm)
GROOVE_W = 1.0
#: the ventilation slot sits at this fraction of the height: the upper front plate runs
#: from the roof down to here (0..1)
FRONT_SPLIT = 0.7
#: the top edge of the sides drops this far to the front, so the roof sheds rain (mm)
SIDE_DROP = 10.0
#: how far the roof reaches over the sides and over the front (mm)
ROOF_SIDE_OVERHANG = 20.0
ROOF_FRONT_OVERHANG = 40.0
#: the keyholes of the back: this diameter, this wide and this long the slot under it,
#: this far below the top edge of the back and this far apart, centred (mm)
KEY_D = 8.0
KEY_SLOT_W = 4.0
KEY_SLOT_L = 12.0
KEY_IN = 25.0
KEY_SPACING = 100.0
#: the pilot holes: this far from the edge they screw through (t / 2), this far apart
#: along the joint and at least this many per joint
PILOT_PITCH = 60.0
PILOT_MIN = 2
PILOT_D = 3.0
#: mm between the parts in the row they are laid out in
LAYOUT_GAP = 5.0


def _rect(a, b) -> np.ndarray:
    """The closed outline of the rectangle a × b, counter-clockwise from (0, 0)."""
    return np.array([[0.0, 0.0], [a, 0.0], [a, b], [0.0, b]], dtype=float)


def _side(depth, h_front, h_back) -> np.ndarray:
    """The trapezoid of a side: `depth` deep, h_front high at its front edge (u = 0) and
    h_back high at its back edge, counter-clockwise from (0, 0)."""
    return np.array([[0.0, 0.0], [depth, 0.0], [depth, h_back], [0.0, h_front]],
                    dtype=float)


def _keyhole(centre, d=KEY_D, slot_w=KEY_SLOT_W, slot_len=KEY_SLOT_L) -> np.ndarray:
    """One keyhole as a closed loop: the round hole and the slot that hangs below it, so
    the head of a screw goes through the hole and the box slides down onto the shank."""
    c = np.asarray(centre, dtype=float)
    r, a = 0.5 * float(d), 0.5 * float(slot_w)
    s = math.sqrt(max(r * r - a * a, 0.0))
    alpha = math.atan2(s, a)
    pts = list(arc_points(c, r, -alpha, alpha + math.pi, TOL / 4.0))
    pts += [c + np.array([-a, -slot_len]), c + np.array([a, -slot_len])]
    return np.ascontiguousarray(np.asarray(pts, dtype=float))


def bat_box(w=DEFAULT_W, h=DEFAULT_H, gap=DEFAULT_GAP, t=DEFAULT_T,
            landing=DEFAULT_LANDING, vent=DEFAULT_VENT, groove_pitch=DEFAULT_PITCH,
            pilot_d=PILOT_D) -> dict:
    """The flat parts of a bat box, laid out for the worksheet, and their place in 3D.

    `w` is the inner width of the chamber, `h` its height at the back, `gap` the width of
    the crevice between the back and the front, `t` the board thickness, `landing` how
    far the back reaches below the sides as the landing board, `vent` the ventilation
    slot between the two front plates, `groove_pitch` the distance of the grooves on the
    inside of the back and `pilot_d` the diameter of the pilot holes.

    Returns a dict with `panels` (the six panels — back, two sides, two front plates and
    the roof — each with the matrix that puts it in the box), `cut` (the loops of every
    panel, outline and keyholes, laid out in a row), `engrave` (the grooves laid out with
    their panel), `marks` (the loops of the pilot holes laid out with their panel),
    `size` the (width, depth, height) of the assembled box and `note` a short text.

    `ValueError` (translated) for a width outside 150..500, a height outside 250..800, a
    chamber gap outside 12..30, a thickness outside 8..25, a landing outside 50..200, a
    ventilation slot outside 0..30 or a groove pitch outside 3..50.
    """
    w, h, gap, t = float(w), float(h), float(gap), float(t)
    if not (WIDTH_MIN <= w <= WIDTH_MAX):
        raise ValueError(tr("The inner width must be between {lo:g} and {hi:g} mm.")
                         .format(lo=WIDTH_MIN, hi=WIDTH_MAX))
    if not (HEIGHT_MIN <= h <= HEIGHT_MAX):
        raise ValueError(tr("The height must be between {lo:g} and {hi:g} mm.")
                         .format(lo=HEIGHT_MIN, hi=HEIGHT_MAX))
    if not (GAP_MIN <= gap <= GAP_MAX):
        raise ValueError(tr("The chamber gap must be between {lo:g} and {hi:g} mm.")
                         .format(lo=GAP_MIN, hi=GAP_MAX))
    if not (THICKNESS_MIN <= t <= THICKNESS_MAX):
        raise ValueError(tr("The board thickness must be between {lo:g} and {hi:g} mm.")
                         .format(lo=THICKNESS_MIN, hi=THICKNESS_MAX))
    landing = float(landing)
    if not (LANDING_MIN <= landing <= LANDING_MAX):
        raise ValueError(tr("The landing board must be between {lo:g} and {hi:g} mm.")
                         .format(lo=LANDING_MIN, hi=LANDING_MAX))
    vent = float(vent)
    if not (VENT_MIN <= vent <= VENT_MAX):
        raise ValueError(tr("The ventilation slot must be between {lo:g} and {hi:g} mm.")
                         .format(lo=VENT_MIN, hi=VENT_MAX))
    pitch = float(groove_pitch)
    if not (PITCH_MIN <= pitch <= PITCH_MAX):
        raise ValueError(tr("The pitch of the grooves must be between {lo:g} and {hi:g} mm.")
                         .format(lo=PITCH_MIN, hi=PITCH_MAX))
    pilot_d = float(pilot_d)
    if pilot_d <= 0.0:
        raise ValueError(tr("The pilot holes must be wider than zero."))

    W = w + 2.0 * t                       # the width of the back and of the front
    back_h = h + landing                  # the back: the box and the landing board
    tan_slope = SIDE_DROP / gap           # the top of the sides drops to the front
    slot_top = FRONT_SPLIT * h            # the top of the ventilation slot
    lower_h = slot_top - vent             # the lower front plate
    # the roof lies on the line of the tops of the sides: z = h at its back edge and
    # SIDE_DROP lower at its front edge, so over the front plate it stands lower still
    def roof_z(y):
        return h + tan_slope * (y - t - gap)

    front_top = roof_z(0.0)               # the top edge of the upper front plate
    upper_h = front_top - slot_top
    theta = math.atan(tan_slope)
    co, si = math.cos(theta), math.sin(theta)
    roof_w = W + 2.0 * ROOF_SIDE_OVERHANG
    roof_len = (gap + 2.0 * t + ROOF_FRONT_OVERHANG) / co

    X, Y, Z = (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]),
               np.array([0.0, 0.0, 1.0]))

    def panel(name, pts, M, holes=()):
        out = VPath(pts, True, filled=True)
        if holes:
            return HoledPanel(name, out, M, t, {}, list(holes))
        return Panel(name, out, M, t, {})

    # ---- the back: the box and the landing board in one plate, with the keyholes
    key_v = back_h - KEY_IN
    keys = [_keyhole((0.5 * W + s * 0.5 * KEY_SPACING, key_v)) for s in (-1.0, 1.0)]
    back = panel(tr("Back"), _rect(W, back_h), _matrix(X, Z, Y, (0.0, gap + t, -landing)),
                 keys)
    # ---- the sides: narrow trapezoids that close the chamber at its ends
    left = panel(tr("Side"), _side(gap, h - SIDE_DROP, h), _matrix(Y, Z, X, (0.0, t, 0.0)))
    right = panel(tr("Side"), _side(gap, h, h - SIDE_DROP),
                  _matrix(-Y, Z, -X, (W, t + gap, 0.0)))
    # ---- the front: two plates over the chamber with the ventilation slot between
    upper = panel(tr("Front"), _rect(W, upper_h), _matrix(X, Z, Y, (0.0, 0.0, slot_top)))
    lower = panel(tr("Front"), _rect(W, lower_h), _matrix(X, Z, Y, (0.0, 0.0, 0.0)))
    # ---- the roof: one plate on the sloping tops of the sides, over the front
    roof = panel(tr("Roof"), _rect(roof_w, roof_len),
                 _matrix(X, (0.0, co, si), (0.0, -si, co),
                         (-ROOF_SIDE_OVERHANG, -ROOF_FRONT_OVERHANG,
                          roof_z(-ROOF_FRONT_OVERHANG))))
    panels = [back, left, right, upper, lower, roof]

    marks = _pilot_marks(panels, t, pilot_d)
    engrave = _grooves(W, back_h, pitch)
    return _lay_out(panels, marks, engrave, (W, gap + 2.0 * t, back_h),
                    tr("Bat box: a chamber {g:g} mm deep with grooves every {p:g} mm on "
                       "the back and the landing.").format(g=gap, p=pitch))


def _grooves(w, back_h, pitch) -> list:
    """The grooves of the inside of the back, as {"panel", "loop", "v"} dicts.

    A horizontal line across the whole width, every `pitch` millimetres, from the bottom
    of the landing up to the roof line: 1 mm wide, so the laser engraves a band and the
    mill can cut it half deep.
    """
    out = []
    v = 0.0
    while v + GROOVE_W <= back_h + 1e-9:
        loop = np.array([[0.0, v], [w, v], [w, v + GROOVE_W], [0.0, v + GROOVE_W]],
                        dtype=float)
        out.append({"panel": 0, "loop": np.ascontiguousarray(loop), "v": v})
        v += pitch
    return out


def _pilot_marks(panels, t, pilot_d) -> list:
    """The pilot holes of the butt joints, as (panel index, centre, diameter) triples.

    Along every joint the hole goes on the face of the panel that is screwed through, at
    t / 2 from the edge of the panel the screw lands in, every ~60 mm with at least two
    per joint: through the back into the edges of the sides — over the height of the sides
    and not into the landing board — through the two front plates into the front edges of
    the sides and through the roof onto the centre line of the top edge of a side. The
    panel indices: 0 back, 1..2 sides (left, right), 3..4 front plates (upper, lower),
    5 roof.
    """
    t = float(t)
    back, _left, _right, upper, lower, roof = panels
    W = float(back.points[:, 0].max())
    back_h = float(back.points[:, 1].max())
    h = float(_left.points[:, 1].max())          # the side is h high at its back edge
    roof_w = float(roof.points[:, 0].max())
    roof_len = float(roof.points[:, 1].max())
    out = []
    # back ↔ the sides: through the back into the edge of a side, on its centre line
    # (t / 2 from its edges), over the height of the side above the landing board
    for s in _pilot_run(h, pilot_d):
        v = (back_h - h) + s
        out += [(0, (0.5 * t, v), pilot_d), (0, (W - 0.5 * t, v), pilot_d)]
    # the front plates ↔ the sides: through the front into the front edge of a side, on
    # its centre line, over the height of every plate
    for p in (3, 4):
        for s in _pilot_run(float(panels[p].points[:, 1].max()), pilot_d):
            out += [(p, (0.5 * t, s), pilot_d), (p, (W - 0.5 * t, s), pilot_d)]
    # roof ↔ the sides: through the roof onto the centre line of the top edge of a side,
    # only where the side is under it - behind the front overhang and the front plate,
    # over the `gap` of the side, measured along the slope of the roof
    gap = float(_left.points[:, 0].max())
    co = (gap + 2.0 * t + ROOF_FRONT_OVERHANG) / roof_len
    s0 = (ROOF_FRONT_OVERHANG + t) / co
    u = ROOF_SIDE_OVERHANG + 0.5 * t
    run = [s0 + s for s in _pilot_run(gap / co, pilot_d)]
    out += [(5, (u, s), pilot_d) for s in run]
    out += [(5, (roof_w - u, s), pilot_d) for s in run]
    return out


def _lay_out(panels, marks, engrave, size, note) -> dict:
    """Lay the panels out in a row with the cut loops, the grooves and the marks of every
    panel: every part of a panel moves with it, so the engraving stays on its part."""
    holes_by_panel: dict[int, list] = {}
    for (pi, centre, dia) in marks:
        holes_by_panel.setdefault(pi, []).append((centre, dia))
    groove_by_panel: dict[int, list] = {}
    for g in engrave:
        groove_by_panel.setdefault(int(g["panel"]), []).append(g)
    cut, grooves, mark_loops, x = [], [], [], 0.0
    for i, p in enumerate(panels):
        pts = p.points
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        off = np.array([x - float(lo[0]), -float(lo[1])], dtype=float)
        loops = [pts] + [np.asarray(q, dtype=float) for q in getattr(p, "holes", ())]
        for q in loops:
            cut.append({"panel": i, "loop": np.ascontiguousarray(q + off)})
        for g in groove_by_panel.get(i, ()):
            grooves.append({"panel": i, "v": float(g["v"]),
                            "loop": np.ascontiguousarray(np.asarray(g["loop"], dtype=float)
                                                         + off)})
        for (centre, dia) in holes_by_panel.get(i, ()):
            c = np.asarray(centre, dtype=float) + off
            mark_loops.append({"panel": i, "loop": _circle(c, 0.5 * float(dia)),
                               "centre": c, "d": float(dia)})
        x += float(hi[0] - lo[0]) + max(0.0, LAYOUT_GAP)
    return {"panels": panels, "cut": cut, "engrave": grooves, "marks": mark_loops,
            "size": size, "note": note}