"""Bird feeders: the flat parts of a seed feeder for the garden, for the laser or the mill.

No Qt in this file. The feeder is a tray with a raised rim that holds the seed, two gable
ends that carry a pitched roof over it, a seed hopper (two walls between the gables that
let the seed trickle out under their bottom edge), perch rails along the long sides, drain
holes in the tray and two holes in the ridge for a hanging cord. It is a plain butt-joint
construction of panels — the tray, four rim strips, two gables, two roof plates and (with
the hopper) two hopper walls — joined with screws and marked with pilot holes, on the
panels of `volura/boxgen.py`, so the parts land on the worksheet with `panels_to_drawing`
and the assembled feeder shows in the 3D model with `panels_to_manifolds`, the same way the
birdhouse does.

Millimetres throughout. The world of the assembled feeder: x across the width, y from the
front to the back, z up from the bottom of the tray. The tray is the base plate, `w` × `d`,
and the rim stands on it: four strips `rim` high around its edge, the long ones (front and
back, `w` long) over the short ones (the ends, between them), butt-jointed. At each corner
a 5 mm gap is left between the short strip and the long one, open to the outside, so water
that gets into the rim can run off; four 6 mm drain holes near the corners of the tray do
the rest. With the perch the long rim strips are 10 mm taller than the short ones — the
birds perch on them.

The two gables stand on the tray inside the rim at the short ends, as wide as the inner
depth (`d - 2t`), with a triangle on top of a rectangle: the ridge is `h` above the tray
and the eaves `rise` lower, `rise = (d - 2t) / 2 · tan(roof_pitch)`. The roof is two plates
resting on the gables' slopes, overhanging the gables by `roof_overhang` at the ends and at
the eaves. At the ridge the front plate runs on past the ridge by `t / sin(2 · pitch)`
and the back plate stops `t / tan(2 · pitch)` short of it, so the end of the back plate
tucks under the front one and the ridge is closed - two plates that both stop at the ridge
leave a V-shaped slot along it that lets the rain in. The front plate is screwed down to
the gables (pilot holes on it) and the back plate is loose — no pilot marks on it, held at
the ridge under the front plate. Lift the loose plate to fill the hopper from the top. Two 6 mm holes in the ridge
line, 30 mm in from the gable ends, take the hanging cord.

The hopper walls stand between the gables, parallel to the long sides, set in by `d / 4`
from them, their bottom edge `hopper_gap` above the tray floor (so the seed runs out under
them onto the tray) and their top level with the eaves, under the roof.
"""
from __future__ import annotations

import math

import numpy as np

from .birdhouse import _circle, _pilot_run
from .boxgen import HoledPanel, Panel, _matrix
from .i18n import tr
from .vector2d import VPath

#: the sizes of the feeder and the ranges the dialog and the core allow (mm, degrees)
WIDTH_MIN, WIDTH_MAX = 120.0, 500.0
DEPTH_MIN, DEPTH_MAX = 100.0, 400.0
HEIGHT_MIN, HEIGHT_MAX = 100.0, 400.0
THICKNESS_MIN, THICKNESS_MAX = 4.0, 25.0
PITCH_MIN, PITCH_MAX = 20.0, 55.0
HOPPER_GAP_MIN, HOPPER_GAP_MAX = 5.0, 30.0
RIM_MIN, RIM_MAX = 5.0, 60.0
OVERHANG_MIN, OVERHANG_MAX = 0.0, 80.0

#: the default sizes of a new dialog (mm, degrees)
DEFAULT_W, DEFAULT_D, DEFAULT_H = 200.0, 150.0, 180.0
DEFAULT_T = 9.0
DEFAULT_PITCH = 35.0
DEFAULT_OVERHANG = 20.0
DEFAULT_HOPPER_GAP = 10.0
DEFAULT_RIM = 15.0

#: the rim strip the birds perch on stands this much taller than the rest (mm)
PERCH_RISE = 10.0
#: the drain holes of the tray: this diameter, this far in from the corners of the basin
DRAIN_D = 6.0
DRAIN_IN = 15.0
#: the gap left at each corner of the rim, open to the outside, so water can run off (mm)
CORNER_GAP = 5.0
#: mm, the play where the back roof plate tucks under the front one at the ridge
RIDGE_PLAY = 0.2
#: the holes in the ridge for the hanging cord: this diameter, this far in from the gable
#: ends and this far from the ridge edge, along the slope (mm)
CORD_D = 6.0
CORD_IN = 30.0
CORD_V = 10.0
#: the pilot holes: this far from the edge they screw through (t / 2), this far apart
#: along the joint, and at least this many per joint
PILOT_PITCH = 60.0
PILOT_MIN = 2
PILOT_D = 3.0


def _rect(a, b) -> np.ndarray:
    """The closed outline of the rectangle a × b, counter-clockwise from (0, 0)."""
    return np.array([[0.0, 0.0], [a, 0.0], [a, b], [0.0, b]], dtype=float)


def _gable(di, h, rise) -> np.ndarray:
    """The closed outline of a gable: a rectangle `di` wide and `h - rise` high with a
    triangle of `rise` on top, the ridge in the middle — counter-clockwise from (0, 0)."""
    return np.array([[0.0, 0.0], [di, 0.0], [di, h - rise], [0.5 * di, h], [0.0, h - rise]],
                    dtype=float)


def bird_feeder(w=DEFAULT_W, d=DEFAULT_D, h=DEFAULT_H, t=DEFAULT_T,
                roof_pitch=DEFAULT_PITCH, roof_overhang=DEFAULT_OVERHANG, hopper=True,
                hopper_gap=DEFAULT_HOPPER_GAP, rim=DEFAULT_RIM, perch=True, drain=True,
                pilot_d=PILOT_D, gap=5.0) -> dict:
    """The flat parts of a bird feeder, laid out for the worksheet, and their place in 3D.

    `w` × `d` is the tray (the base plate), `h` the height of the gables at the ridge above
    the tray, `t` the board thickness, `roof_pitch` the degrees of the roof, `roof_overhang`
    how far the roof reaches over the gables and the eaves, `hopper` the two hopper walls
    with their bottom edge `hopper_gap` above the tray floor, `rim` the height of the rim
    (the long strips 10 mm taller with the `perch`), `drain` the drain holes in the tray and
    `pilot_d` the diameter of the pilot holes. `gap` is the space between the parts in the
    row they are laid out in.

    Returns a dict with `panels` (the panels, each with the matrix that puts it in the
    feeder), `cut` (the loops of every panel — outline and holes — laid out in a row with
    `gap` between them), `marks` (the loops of the pilot holes laid out with their panel),
    `size` the (width, depth, height) of the assembled feeder and `note` a short text.

    `ValueError` (translated) for a width outside 120..500, a depth outside 100..400, a
    height outside 100..400, a thickness outside 4..25, a pitch outside 20..55, a hopper gap
    outside 5..30, a rim outside 5..60, an overhang outside 0..80, or a hopper in a tray too
    shallow for two walls of this thickness.
    """
    w, d, h, t = float(w), float(d), float(h), float(t)
    if not (WIDTH_MIN <= w <= WIDTH_MAX):
        raise ValueError(tr("The width must be between {lo:g} and {hi:g} mm.")
                         .format(lo=WIDTH_MIN, hi=WIDTH_MAX))
    if not (DEPTH_MIN <= d <= DEPTH_MAX):
        raise ValueError(tr("The depth must be between {lo:g} and {hi:g} mm.")
                         .format(lo=DEPTH_MIN, hi=DEPTH_MAX))
    if not (HEIGHT_MIN <= h <= HEIGHT_MAX):
        raise ValueError(tr("The height must be between {lo:g} and {hi:g} mm.")
                         .format(lo=HEIGHT_MIN, hi=HEIGHT_MAX))
    if not (THICKNESS_MIN <= t <= THICKNESS_MAX):
        raise ValueError(tr("The board thickness must be between {lo:g} and {hi:g} mm.")
                         .format(lo=THICKNESS_MIN, hi=THICKNESS_MAX))
    roof_pitch = float(roof_pitch)
    if not (PITCH_MIN <= roof_pitch <= PITCH_MAX):
        raise ValueError(tr("The roof pitch must be between {lo:g} and {hi:g} degrees.")
                         .format(lo=PITCH_MIN, hi=PITCH_MAX))
    roof_overhang = float(roof_overhang)
    if not (OVERHANG_MIN <= roof_overhang <= OVERHANG_MAX):
        raise ValueError(tr("The roof overhang must be between {lo:g} and {hi:g} mm.")
                         .format(lo=OVERHANG_MIN, hi=OVERHANG_MAX))
    hopper_gap = float(hopper_gap)
    if not (HOPPER_GAP_MIN <= hopper_gap <= HOPPER_GAP_MAX):
        raise ValueError(tr("The gap under the hopper walls must be between {lo:g} and "
                            "{hi:g} mm.").format(lo=HOPPER_GAP_MIN, hi=HOPPER_GAP_MAX))
    rim = float(rim)
    if not (RIM_MIN <= rim <= RIM_MAX):
        raise ValueError(tr("The rim must be between {lo:g} and {hi:g} mm high.")
                         .format(lo=RIM_MIN, hi=RIM_MAX))
    pilot_d = float(pilot_d)
    if pilot_d <= 0.0:
        raise ValueError(tr("The pilot holes must be wider than zero."))
    hopper = bool(hopper)
    if hopper and d < 6.0 * t:
        raise ValueError(tr("The tray is too shallow for a seed hopper: two walls of {t:g} mm "
                            "need at least {room:g} mm of depth.").format(t=t, room=6.0 * t))

    # the geometry of the gable and the roof: the ridge is `h` above the tray, the eaves
    # `rise` lower, and the roof plates rest on the gables' slopes
    tan_pitch = math.tan(math.radians(roof_pitch))
    co = math.cos(math.radians(roof_pitch))
    si = math.sin(math.radians(roof_pitch))
    di = d - 2.0 * t                      # the inner depth: the width of the gables
    rise = 0.5 * di * tan_pitch           # the rise of the gable triangle
    rect_h = h - rise                     # the gable rectangle below the triangle
    ridge_z = t + h                       # the ridge, above the bottom of the tray
    eave_z = t + rect_h                   # the eaves, level with the top of the gable
    rim_h = rim + (PERCH_RISE if perch else 0.0)   # the long rim strips with the perch
    x0 = t - roof_overhang                # the ends of the roof plates, over the gables
    x1 = w - t + roof_overhang
    y_ridge = 0.5 * d
    # the front plate runs from its eave end (over the overhang) up to the ridge; the back
    # plate is its mirror image. Both top edges meet at the ridge plane y = d / 2.
    y_front_eave = t - roof_overhang * co
    slope_len = (y_ridge - y_front_eave) / co
    # the ridge closed: the front plate runs past the ridge, the back one tucks under it
    two = 2.0 * math.radians(float(roof_pitch))
    past = t / math.sin(two) + RIDGE_PLAY        # the front plate, past the ridge
    short = t / math.tan(two) + RIDGE_PLAY       # the back plate, short of the ridge

    X, Y, Z = (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]),
               np.array([0.0, 0.0, 1.0]))

    def panel(name, pts, M, holes=()):
        out = VPath(pts, True, filled=True)
        if holes:
            return HoledPanel(name, out, M, t, {}, list(holes))
        return Panel(name, out, M, t, {})

    # ---- the tray: the base plate, with the drain holes near the corners of the basin
    tray = panel(tr("Tray"), _rect(w, d), _matrix(X, Y, Z, (0.0, 0.0, 0.0)),
                 [_circle((gx, gy), 0.5 * DRAIN_D) for gx, gy in _drain_spots(w, d, t)]
                 if drain else [])
    # ---- the rim: four strips on the tray, the long ones over the short ones, a 5 mm gap
    # at each corner, open to the outside, so water can run off
    long_pts = _rect(w, rim_h)
    short_pts = _rect(d - 2.0 * t - 2.0 * CORNER_GAP, rim)
    rim_front = panel(tr("Rim"), long_pts, _matrix(X, Z, Y, (0.0, 0.0, t)))
    rim_back = panel(tr("Rim"), long_pts, _matrix(X, Z, Y, (0.0, d - t, t)))
    rim_left = panel(tr("Rim"), short_pts, _matrix(Y, Z, X, (0.0, t + CORNER_GAP, t)))
    rim_right = panel(tr("Rim"), short_pts, _matrix(Y, Z, X, (w - t, t + CORNER_GAP, t)))
    # ---- the gables: the pentagons standing on the tray inside the rim at the short ends
    gable_pts = _gable(di, h, rise)
    gable_left = panel(tr("Gable"), gable_pts, _matrix(Y, Z, X, (t, t, t)))
    gable_right = panel(tr("Gable"), gable_pts, _matrix(Y, Z, X, (w - 2.0 * t, t, t)))
    # ---- the roof: two plates on the gables' slopes. The front one is screwed down to the
    # gables and carries the cord holes in its ridge edge; the back one is loose.
    front_roof = panel(tr("Roof"), _rect(x1 - x0, slope_len + past),
                       _matrix(X, (0.0, co, si), (0.0, -si, co),
                               (x0, y_front_eave, eave_z - roof_overhang * si)),
                       [_circle((CORD_IN + roof_overhang, slope_len - CORD_V), 0.5 * CORD_D),
                        _circle((w - 2.0 * t - CORD_IN + roof_overhang, slope_len - CORD_V),
                                0.5 * CORD_D)])
    back_roof = panel(tr("Roof"), _rect(x1 - x0, slope_len - short),
                      _matrix(X, (0.0, co, -si), (0.0, si, co),
                              (x0, y_ridge + short * co, ridge_z - short * si)))
    panels = [tray, rim_front, rim_back, rim_left, rim_right, gable_left, gable_right,
              front_roof, back_roof]
    # ---- the hopper: two walls between the gables, set in by d / 4 from the long sides
    if hopper:
        wall_h = rect_h - hopper_gap
        wall_pts = _rect(w - 4.0 * t, wall_h)
        panels += [panel(tr("Hopper wall"), wall_pts,
                         _matrix(X, Z, Y, (2.0 * t, 0.25 * d - 0.5 * t, t + hopper_gap))),
                   panel(tr("Hopper wall"), wall_pts,
                         _matrix(X, Z, Y, (2.0 * t, 0.75 * d - 0.5 * t, t + hopper_gap)))]

    marks = _pilot_marks(w, d, t, di, rect_h, hopper, hopper_gap, roof_overhang, roof_pitch,
                         pilot_d)
    return _lay_out(panels, marks, (w, d, ridge_z + t * co),
                    tr("Bird feeder: tray {w:g} × {d:g} mm, ridge {h:g} mm high, roof {p:g} "
                       "degrees.").format(w=w, d=d, h=h, p=roof_pitch),
                    float(gap))


def _drain_spots(w, d, t) -> list[tuple[float, float]]:
    """The centres of the four drain holes: a square inside the corners of the basin."""
    return [(t + DRAIN_IN, t + DRAIN_IN), (w - t - DRAIN_IN, t + DRAIN_IN),
            (w - t - DRAIN_IN, d - t - DRAIN_IN), (t + DRAIN_IN, d - t - DRAIN_IN)]


def _pilot_marks(w, d, t, di, rect_h, hopper, hopper_gap, roof_overhang, roof_pitch,
                 pilot_d) -> list:
    """The pilot holes of the butt joints, as (panel index, centre, diameter) triples.

    Along every joint the hole goes on the face of the panel that is screwed through, at
    t / 2 from the edge of the panel the screw lands in, every ~60 mm with at least two per
    joint. The gables are screwed up through the tray into their bottom edge, the front roof
    plate down through onto the centre line of the gable's slope, and the hopper walls
    through the gables into their end grain. The loose back roof plate carries none: it is
    held by the front plate at the ridge. The rim strips stand on the tray and are glued;
    they carry no pilot holes.

    The panel indices: 0 tray, 1..4 rim (front, back, left, right), 5..6 gables, 7..8 roof
    (front, back), 9..10 hopper walls (front, back).
    """
    out = []
    # tray ↔ gables: up through the tray into the bottom edge of the gable, on the centre
    # line of the gable (t / 2 from its edges), along its width
    for s in _pilot_run(di, pilot_d):
        out += [(0, (1.5 * t, t + s), pilot_d), (0, (w - 1.5 * t, t + s), pilot_d)]
    # front roof ↔ gables: down through the roof onto the centre line of the gable's slope,
    # from the eave (at v = roof_overhang on the plate) up to the ridge
    co = math.cos(math.radians(roof_pitch))
    slope_run = (0.5 * di) / co
    x_roof = t - roof_overhang
    for s in _pilot_run(slope_run, pilot_d):
        out += [(7, (1.5 * t - x_roof, roof_overhang + s), pilot_d),
                (7, (w - 1.5 * t - x_roof, roof_overhang + s), pilot_d)]
    # gables ↔ hopper walls: through the gable into the end grain of the wall, on the centre
    # line of the wall (t / 2 from its edges), along its height
    if hopper:
        wall_h = rect_h - hopper_gap
        for yc in (0.25 * d, 0.75 * d):
            for s in _pilot_run(wall_h, pilot_d):
                out += [(5, (yc - t, hopper_gap + s), pilot_d),
                        (6, (yc - t, hopper_gap + s), pilot_d)]
    return out


def _lay_out(panels, marks, size, note, gap) -> dict:
    """Lay the panels out in a row with the cut loops and the marks of every panel."""
    holes_by_panel: dict[int, list] = {}
    for (pi, centre, dia) in marks:
        holes_by_panel.setdefault(pi, []).append((centre, dia))
    cut, mark_loops, x = [], [], 0.0
    for i, p in enumerate(panels):
        pts = p.points
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        off = np.array([x - float(lo[0]), -float(lo[1])], dtype=float)
        loops = [pts] + [np.asarray(q, dtype=float) for q in getattr(p, "holes", ())]
        for q in loops:
            cut.append({"panel": i, "loop": np.ascontiguousarray(q + off)})
        for (centre, dia) in holes_by_panel.get(i, ()):
            c = np.asarray(centre, dtype=float) + off
            mark_loops.append({"panel": i, "loop": _circle(c, 0.5 * float(dia)),
                               "centre": c, "d": float(dia)})
        x += float(hi[0] - lo[0]) + max(0.0, float(gap))
    return {"panels": panels, "cut": cut, "marks": mark_loops, "size": size, "note": note}