"""Insect hotels: the flat parts of a bug house for the garden, for the laser or the mill.

No Qt in this file. The hotel is a house-shaped frame — a back with the outline of a
house, two sides with their top edge at the eaves, a floor between the sides and a roof of
two plates that overhangs the front — divided inside into compartments by shelves and
dividers with cross-halving slots, closed at the front by a grille of thin bars that holds
the filling (pine cones, straw, bamboo tubes) in, and filled in part with stacks of
drilled-hole blocks for the solitary bees. It reuses the panels of `volura/boxgen.py`, the
pilot marks of `volura/birdhouse.py` and the cross-halving slots of `volura/egg_crate.py`,
so the parts land on the worksheet with `panels_to_drawing` and the assembled hotel shows
in the 3D model with `panels_to_manifolds`, the same way the birdhouse and the bird feeder
do.

Millimetres throughout. The world of the assembled hotel: x across the width, y from the
front to the back, z up from the bottom of the floor. The back is the outline of a house:
a rectangle `w` × (`h` − `rise`) with a gable of `rise` = `w / 2 · tan(roof_pitch)` on
top, its ridge in the middle, so the whole outline is `w` wide and `h` high. The two sides
run `d` deep at its left and right edges with their top edge at the eaves, `h − rise`
high; the roof is two plates on the ridge at the middle of the width: they lie on the top
edges of the sides, reach `overhang` past the front edge of the house and are flush with
the back. The floor lies between the sides at the bottom and the grille — the outline of
the house less its inside, 10 mm wide, with a bar in every compartment opening but the
bee-block ones — stands in front of it, the strips set 10 mm back from the front edge so
the filling has room behind the bars.

Inside, `rows` × `cols` compartments of equal height and width are made by `rows − 1`
shelves (horizontal) and `cols − 1` dividers (vertical), all `d − 10` deep and slotted
into each other egg-crate style: the shelves from their back edge, the dividers from their
front edge, each slot half the depth of the strips and as wide as the board plus the fit.
The gable triangle above the top shelf is one more compartment. In `bee_cells` of the
compartments (by default the two bottom corners) a stack of plates with round holes of 4,
6 and 8 mm on a hex grid holds the bamboo tubes and the drilled blocks; the last plate of
every stack, the one at the back, has no holes, because the bees need closed tubes at the
back of their tunnels.

What goes wrong is a `ValueError` with a word the user can act on: a width, height, depth
or thickness outside its range, too few or too many rows or columns, a compartment too
narrow or too flat for the bars, or more bee-block compartments than there are.
"""
from __future__ import annotations

import math

import numpy as np

from .birdhouse import _circle, _pilot_run
from .boxgen import HoledPanel, Panel, _matrix
from .egg_crate import _strip_loop
from .i18n import tr
from .vector2d import VPath

#: the parts lie in rows on the worksheet, a row no wider than this many house widths
#: (or the widest part): one row of 34 parts would be metres long
ROW_WIDTH_PART = 2.5

#: the sizes of the hotel and the ranges the dialog and the core allow (mm, degrees)
WIDTH_MIN, WIDTH_MAX = 150.0, 600.0
HEIGHT_MIN, HEIGHT_MAX = 150.0, 800.0
DEPTH_MIN, DEPTH_MAX = 80.0, 250.0
THICKNESS_MIN, THICKNESS_MAX = 4.0, 25.0
PITCH_MIN, PITCH_MAX = 15.0, 60.0
OVERHANG_MIN, OVERHANG_MAX = 0.0, 80.0
ROWS_MIN, ROWS_MAX = 1, 6
COLS_MIN, COLS_MAX = 1, 6
#: mm, a compartment may not be narrower or flatter than this
CELL_MIN = 40.0
#: mm, the bar of the grille, the width of the grille frame and the room the strips keep
#: to the front edge for it
BAR_W = 5.0
GRILLE_W = 10.0
SETBACK = 10.0
BAR_GAP_MIN, BAR_GAP_MAX = 5.0, 60.0
#: the holes of the bee blocks: these diameters, cycling along every row of the hex grid,
#: this much wood between two holes and to the edge of the plate
BEE_DIAMETERS = (4.0, 6.0, 8.0)
BEE_WEB = 3.0
BEE_EDGE = 4.0
#: the two keyholes of the back to hang the hotel with: this diameter of the round part,
#: this wide and this long the slot above it, this far below the eaves and this far apart
KEYHOLE_D = 8.0
KEYHOLE_SLOT_W = 4.0
KEYHOLE_SLOT_L = 26.0
KEYHOLE_IN = 30.0
KEYHOLE_SPACING = 100.0
#: the pilot holes: this far from the edge they screw through (t / 2), this far apart
#: along the joint, and at least this many per joint
PILOT_PITCH = 60.0
PILOT_MIN = 2
PILOT_D = 3.0

#: the default sizes of a new dialog (mm, degrees)
DEFAULT_W, DEFAULT_H, DEFAULT_D = 240.0, 280.0, 120.0
DEFAULT_T = 9.0
DEFAULT_PITCH = 40.0
DEFAULT_OVERHANG = 30.0
DEFAULT_ROWS, DEFAULT_COLS = 3, 2
DEFAULT_BAR_GAP = 15.0
DEFAULT_BEE_CELLS = 2
DEFAULT_FIT = 0.1


def _rect(a, b) -> np.ndarray:
    """The closed outline of the rectangle a × b, counter-clockwise from (0, 0)."""
    return np.array([[0.0, 0.0], [a, 0.0], [a, b], [0.0, b]], dtype=float)


def _house(w, h, pitch) -> np.ndarray:
    """The outline of the house: a rectangle `w` × (`h` − `rise`) with a gable of `rise`
    = `w / 2 · tan(pitch)` on top, the ridge in the middle — counter-clockwise from (0, 0).
    """
    rise = 0.5 * w * math.tan(math.radians(float(pitch)))
    return np.array([[0.0, 0.0], [w, 0.0], [w, h - rise], [0.5 * w, h],
                     [0.0, h - rise]], dtype=float)


def _keyhole(cx, cz) -> np.ndarray:
    """The closed outline of one keyhole: a round hole of `KEYHOLE_D` with a slot of
    `KEYHOLE_SLOT_W` × `KEYHOLE_SLOT_L` above it, so the hotel hangs on the screw whose
    head went through the round part and whose shaft ends in the slot."""
    r = 0.5 * KEYHOLE_D
    sw = 0.5 * KEYHOLE_SLOT_W
    a = math.sqrt(max(0.0, r * r - sw * sw))
    th0 = math.pi - math.atan2(a, sw)              # where the slot's left side meets it
    th1 = 2.0 * math.pi + math.atan2(a, sw)        # ... and its right side, the long way
    pts = []
    n = 24
    for k in range(n + 1):
        th = th0 + (th1 - th0) * k / n
        pts.append((cx + r * math.cos(th), cz + r * math.sin(th)))
    pts += [(cx + sw, cz + KEYHOLE_SLOT_L), (cx - sw, cz + KEYHOLE_SLOT_L)]
    return np.ascontiguousarray(np.array(pts, dtype=float))


def _bee_holes(cw, ch) -> list:
    """The centres and diameters of the holes of one bee-block plate: a hex grid of holes
    of `BEE_DIAMETERS`, cycling along every row, with `BEE_WEB` of wood between two holes
    and `BEE_EDGE` to the edge of the plate. The rows stand one largest hole plus the web
    apart, so every pair of neighbours keeps its wood whatever the cycle gives them."""
    big = max(BEE_DIAMETERS)
    px = big + BEE_WEB
    py = px * math.sqrt(3.0) / 2.0
    margin = BEE_EDGE + 0.5 * big
    if cw < 2.0 * margin or ch < 2.0 * margin:
        return []
    nx = int(math.floor((cw - 2.0 * margin) / px)) + 1
    ny = int(math.floor((ch - 2.0 * margin) / py)) + 1
    out = []
    for j in range(ny):
        row = nx - (j % 2)
        y = margin + j * py
        for i in range(row):
            x = margin + i * px + (0.5 * px if j % 2 else 0.0)
            out.append(((x, y), BEE_DIAMETERS[(i + j) % len(BEE_DIAMETERS)]))
    return out


def _bar_gaps(x0, cw, z0, ch, bar_gap) -> list:
    """The gaps between the bars of the grille in one compartment opening: rectangles
    `bar_gap` wide with `BAR_W` of bar between them, centred in the opening. An opening
    too narrow for a single gap keeps no bars at all."""
    g = int(math.floor((cw - BAR_W) / (BAR_W + bar_gap) + 1e-9))
    if g < 1:
        return []
    margin = 0.5 * (cw - (g * bar_gap + (g + 1) * BAR_W))
    out = []
    for k in range(g):
        gx = x0 + margin + BAR_W + k * (BAR_W + bar_gap)
        out.append(_rect(bar_gap, ch) + np.array([gx, z0], dtype=float))
    return out


def _inner_roof(x, w, h, tan_pitch) -> float:
    """The inner roof line of the grille at x: the house less `GRILLE_W` on every side,
    its ridge at the middle of the width at the same pitch."""
    inner_shoulder = (h - 2.0 * GRILLE_W) - 0.5 * (w - 2.0 * GRILLE_W) * tan_pitch
    return inner_shoulder + (min(float(x), w - float(x)) - GRILLE_W) * tan_pitch


def _gable_gaps(cell, w, h, tan_pitch, bar_gap) -> list:
    """The gaps between the bars of the grille in the gable compartment: the opening
    above the top of the house rectangle, bounded above by the inner roof line of the
    grille, with the bars standing on the top of the house rectangle."""
    z0 = float(cell["z"])
    x0 = float(cell["x"])
    cw = float(cell["w"])
    g = int(math.floor((cw - BAR_W) / (BAR_W + bar_gap) + 1e-9))
    if g < 1:
        return []
    margin = 0.5 * (cw - (g * bar_gap + (g + 1) * BAR_W))
    out = []
    for k in range(g):
        gx = x0 + margin + BAR_W + k * (BAR_W + bar_gap)
        za = _inner_roof(gx, w, h, tan_pitch)
        zb = _inner_roof(gx + bar_gap, w, h, tan_pitch)
        if za > z0 + 1.0 and zb > z0 + 1.0:
            out.append(np.array([[gx, z0], [gx + bar_gap, z0], [gx + bar_gap, zb],
                                 [gx, za]], dtype=float))
    return out


def insect_hotel(w=DEFAULT_W, h=DEFAULT_H, d=DEFAULT_D, t=DEFAULT_T,
                 roof_pitch=DEFAULT_PITCH, overhang=DEFAULT_OVERHANG, rows=DEFAULT_ROWS,
                 cols=DEFAULT_COLS, bar_gap=DEFAULT_BAR_GAP, bee_cells=DEFAULT_BEE_CELLS,
                 fit=DEFAULT_FIT, pilot_d=PILOT_D, gap=5.0) -> dict:
    """The flat parts of an insect hotel, laid out for the worksheet, and their place in
    3D.

    `w` × `h` is the outline of the house at the back and the front, `d` the depth, `t`
    the board thickness, `roof_pitch` the degrees of the roof, `overhang` how far the roof
    reaches past the front edge of the house, `rows` × `cols` the compartments (plus the
    gable above the top shelf), `bar_gap` the space between the bars of the grille,
    `bee_cells` how many of the compartments get a stack of drilled-hole bee blocks (by
    default the two bottom corners), `fit` the play on a slot and `pilot_d` the diameter
    of the pilot holes. `gap` is the space between the parts in the row they are laid out
    in.

    Returns a dict with `panels` (the panels, each with the matrix that puts it in the
    hotel), `cut` (the loops of every panel — outline and holes — laid out in a row with
    `gap` between them), `marks` (the loops of the pilot holes laid out with their panel),
    `size` the (width, depth, height) of the assembled hotel, `cells` the (x, z, w, h) of
    every compartment in the front view, the gable triangle last, `shelves` and
    `dividers` the strips with their slots the way `egg_crate.dividers` gives them, and
    `note` a short text.

    `ValueError` (translated) for a width outside 150..600, a height outside 150..800, a
    depth outside 80..250, a thickness outside 4..25, a pitch outside 15..60, an overhang
    outside 0..80, rows or columns outside 1..6, a compartment narrower than 40 mm or
    flatter than 40 mm, a bar gap outside 5..60, or more bee-block compartments than
    there are compartments.
    """
    w, h, d, t = float(w), float(h), float(d), float(t)
    if not (WIDTH_MIN <= w <= WIDTH_MAX):
        raise ValueError(tr("The width must be between {lo:g} and {hi:g} mm.")
                         .format(lo=WIDTH_MIN, hi=WIDTH_MAX))
    if not (HEIGHT_MIN <= h <= HEIGHT_MAX):
        raise ValueError(tr("The height must be between {lo:g} and {hi:g} mm.")
                         .format(lo=HEIGHT_MIN, hi=HEIGHT_MAX))
    if not (DEPTH_MIN <= d <= DEPTH_MAX):
        raise ValueError(tr("The depth must be between {lo:g} and {hi:g} mm.")
                         .format(lo=DEPTH_MIN, hi=DEPTH_MAX))
    if not (THICKNESS_MIN <= t <= THICKNESS_MAX):
        raise ValueError(tr("The board thickness must be between {lo:g} and {hi:g} mm.")
                         .format(lo=THICKNESS_MIN, hi=THICKNESS_MAX))
    roof_pitch = float(roof_pitch)
    if not (PITCH_MIN <= roof_pitch <= PITCH_MAX):
        raise ValueError(tr("The roof pitch must be between {lo:g} and {hi:g} degrees.")
                         .format(lo=PITCH_MIN, hi=PITCH_MAX))
    overhang = float(overhang)
    if not (OVERHANG_MIN <= overhang <= OVERHANG_MAX):
        raise ValueError(tr("The roof overhang must be between {lo:g} and {hi:g} mm.")
                         .format(lo=OVERHANG_MIN, hi=OVERHANG_MAX))
    rows, cols = int(rows), int(cols)
    if not (ROWS_MIN <= rows <= ROWS_MAX):
        raise ValueError(tr("There must be between {lo} and {hi} rows.")
                         .format(lo=ROWS_MIN, hi=ROWS_MAX))
    if not (COLS_MIN <= cols <= COLS_MAX):
        raise ValueError(tr("There must be between {lo} and {hi} columns.")
                         .format(lo=COLS_MIN, hi=COLS_MAX))
    bar_gap = float(bar_gap)
    if not (BAR_GAP_MIN <= bar_gap <= BAR_GAP_MAX):
        raise ValueError(tr("The space between the bars of the grille must be between "
                            "{lo:g} and {hi:g} mm.").format(lo=BAR_GAP_MIN, hi=BAR_GAP_MAX))
    bee_cells = int(bee_cells)
    if bee_cells < 0 or bee_cells > rows * cols:
        raise ValueError(tr("There may not be more bee-block compartments than "
                            "compartments: {n} at most for {r} rows and {c} columns.")
                         .format(n=rows * cols, r=rows, c=cols))
    fit = max(0.0, float(fit))
    pilot_d = float(pilot_d)
    if pilot_d <= 0.0:
        raise ValueError(tr("The pilot holes must be wider than zero."))

    # the geometry of the house: the gable of the back and the eaves it stands on
    tan_pitch = math.tan(math.radians(roof_pitch))
    co = math.cos(math.radians(roof_pitch))
    rise = 0.5 * w * tan_pitch            # the gable of the back, rise over half the width
    if rise + 2.0 * t >= h:
        raise ValueError(tr("The roof is too steep for the height of the hotel: the gable "
                            "leaves no room for the compartments."))
    cw = (w - 2.0 * t - (cols - 1) * t) / float(cols)
    if cw < CELL_MIN:
        raise ValueError(tr("A compartment of {got:g} mm is too narrow: with a board of "
                            "{t:g} mm there must be at least {c:g} mm of width.")
                         .format(got=cw, t=t, c=CELL_MIN))
    ch = (h - rise - t - (rows - 1) * t) / float(rows)
    if ch < CELL_MIN:
        raise ValueError(tr("The compartments are too flat: with {r} rows of {t:g} mm "
                            "boards there must be at least {c:g} mm of height per "
                            "compartment.").format(r=rows, t=t, c=CELL_MIN))
    eave = h - rise                       # the top edge of the sides and the eaves

    X, Y, Z = (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]),
               np.array([0.0, 0.0, 1.0]))

    def panel(name, pts, M, holes=()):
        out = VPath(pts, True, filled=True)
        if holes:
            return HoledPanel(name, out, M, t, {}, list(holes))
        return Panel(name, out, M, t, {})

    # ---- the compartments: the cells of the front view, the bottom row first, the gable
    # triangle above the top shelf last
    cells = []
    for i in range(rows):
        for j in range(cols):
            cells.append({"x": t + j * (cw + t), "z": t + i * (ch + t),
                          "w": cw, "h": ch, "gable": False, "bee": False})
    cells.append({"x": t, "z": eave, "w": w - 2.0 * t, "h": rise,
                  "gable": True, "bee": False})
    # the bee-block compartments: the two bottom corners first, then the rest row by row
    order, seen = [], set()
    for pair in ((0, 0), (0, cols - 1)):
        if pair not in seen:
            seen.add(pair)
            order.append(pair)
    for i in range(rows):
        for j in range(cols):
            if (i, j) not in seen:
                seen.add((i, j))
                order.append((i, j))
    for (i, j) in order[:bee_cells]:
        cells[i * cols + j]["bee"] = True

    # ---- the back: the outline of the house with the two keyholes to hang it with,
    # below the eaves and this far apart on either side of the ridge
    back = panel(tr("Back"), _house(w, h, roof_pitch), _matrix(-X, Z, Y, (w, d, 0.0)),
                 [_keyhole(w / 2.0 - 0.5 * KEYHOLE_SPACING, eave - KEYHOLE_IN),
                  _keyhole(w / 2.0 + 0.5 * KEYHOLE_SPACING, eave - KEYHOLE_IN)])

    # ---- the sides: d deep with their top edge at the eaves, the roof lying on it
    side_pts = _rect(d, eave)
    side_left = panel(tr("Side"), side_pts, _matrix(Y, Z, X, (0.0, 0.0, 0.0)))
    side_right = panel(tr("Side"), side_pts, _matrix(-Y, Z, -X, (w, d, 0.0)))
    # ---- the floor: between the sides at the bottom
    floor = panel(tr("Floor"), _rect(w - 2.0 * t, d), _matrix(X, Y, Z, (t, 0.0, 0.0)))

    # ---- the roof: two plates on the ridge at the middle of the width, the front one
    # reaching `overhang` past the front edge of the house, the back one flush with the
    # back; the underside of a plate passes through the top edge of its side
    si = math.sin(math.radians(roof_pitch))
    roof_len = (0.5 * w) / co
    roof_left = panel(tr("Roof"), _rect(roof_len, d + t + overhang),
                      _matrix((co, 0.0, si), (0.0, 1.0, 0.0), (-si, 0.0, co),
                              (0.0, -overhang, eave)))
    roof_right = panel(tr("Roof"), _rect(roof_len, d + t + overhang),
                       _matrix((-co, 0.0, si), (0.0, 1.0, 0.0), (si, 0.0, co),
                               (w, -overhang, eave)))

    # ---- the grille: the outline of the house less its inside, 10 mm wide, with a bar in
    # every compartment opening but the bee-block ones: one plate, the gaps between the
    # bars as holes in it
    grille_holes = []
    for cell in cells:
        if cell["gable"]:
            grille_holes += _gable_gaps(cell, w, h, tan_pitch, bar_gap)
        elif cell["bee"]:
            grille_holes.append(_rect(cell["w"], cell["h"]) +
                                np.array([cell["x"], cell["z"]], dtype=float))
        else:
            grille_holes += _bar_gaps(cell["x"], cell["w"], cell["z"], cell["h"], bar_gap)
    grille = panel(tr("Grille"), _house(w, h, roof_pitch), _matrix(X, Z, -Y, (0.0, 0.0, 0.0)),
                   grille_holes)

    # ---- the shelves and the dividers: egg-crate style, the shelves slotted from their
    # back edge, the dividers from their front edge, each slot half the depth of the
    # strips and as wide as the board plus the fit
    strip_d = d - SETBACK
    at_x = [t + j * (cw + t) + cw for j in range(cols - 1)]        # the dividers, at x
    at_z = [t + (i + 1) * ch + i * t for i in range(rows - 1)]     # the shelves, at z
    shelves, dividers = [], []
    for z in at_z:
        slots = [{"at": (x, z), "u": x - 0.5 * t, "width": t + fit,
                  "depth": 0.5 * strip_d + 0.5 * fit, "top": True} for x in at_x]
        shelves.append({"name": tr("Shelf"), "at": z, "loop":
                        _strip_loop(w - 2.0 * t, strip_d, slots, []), "slots": slots})
    for x in at_x:
        slots = [{"at": (x, z), "u": z - 0.5 * t, "width": t + fit,
                  "depth": 0.5 * strip_d + 0.5 * fit, "top": False} for z in at_z]
        dividers.append({"name": tr("Divider"), "at": x, "loop":
                         _strip_loop(h - rise - t, strip_d, slots, []), "slots": slots})

    # ---- the bee blocks: a stack of plates with round holes for every bee-block
    # compartment, as many as fill its depth, the last plate of the stack (the one at
    # the back) without holes because the bees need closed tubes at the back
    blocks = []
    n_plates = max(1, int((d - SETBACK) / t))
    for (i, j) in order[:bee_cells]:
        cell = cells[i * cols + j]
        for k in range(n_plates):
            holes = ([_circle((cx, cy), 0.5 * dia) for (cx, cy), dia in
                      _bee_holes(cell["w"], cell["h"])] if k < n_plates - 1 else [])
            blocks.append({"name": tr("Bee block"), "cell": (i, j), "k": k,
                           "x": cell["x"], "z": cell["z"],
                           "loop": _rect(cell["w"], cell["h"]), "holes": holes,
                           "y": SETBACK + k * t})

    # ---- the panels in their place in the hotel
    panels = [back, side_left, side_right, floor, roof_left, roof_right, grille]
    for s in shelves:
        panels.append(panel(s["name"], s["loop"], _matrix(X, Y, Z, (t, SETBACK, s["at"]))))
    for dv in dividers:
        panels.append(panel(dv["name"], dv["loop"],
                            _matrix(Z, Y, X, (dv["at"], SETBACK, t))))
    for b in blocks:
        panels.append(HoledPanel(b["name"], VPath(b["loop"], True, filled=True),
                                 _matrix(X, Z, Y, (b["x"], b["y"], b["z"])), t, {},
                                 b["holes"]))

    marks = _pilot_marks(w, d, t, eave, overhang, roof_pitch, pilot_d)
    made = _lay_out(panels, marks, (w, d + 2.0 * t, h + t * co),
                    tr("Insect hotel: house {w:g} × {h:g} mm, {r} × {c} compartments, "
                       "roof {p:g} degrees.").format(w=w, h=h, r=rows, c=cols,
                                                     p=roof_pitch),
                    float(gap), ROW_WIDTH_PART * w)
    made["cells"] = [(c["x"], c["z"], c["w"], c["h"]) for c in cells]
    made["shelves"] = shelves
    made["dividers"] = dividers
    return made


def _pilot_marks(w, d, t, eave, overhang, roof_pitch, pilot_d) -> list:
    """The pilot holes of the butt joints, as (panel index, centre, diameter) triples.

    Along every joint the hole goes on the face of the panel that is screwed through, at
    t / 2 from the edge of the panel the screw lands in, every ~60 mm with at least two
    per joint: through the back into the edges of the sides, through the sides at the
    mid-height of the floor into its edges, down through the roof onto the centre line of
    the top edge of a side, and through the grille into the front edges of the sides. The
    panel indices: 0 back, 1..2 sides (left, right), 3 floor, 4..5 roof (left, right),
    6 grille, then the shelves, the dividers and the bee blocks.
    """
    co = math.cos(math.radians(roof_pitch))
    out = []
    # back ↔ sides: through the back into the edges of the sides, on their centre line
    for v in _pilot_run(eave, pilot_d):
        out += [(0, (w - 0.5 * t, v), pilot_d), (0, (0.5 * t, v), pilot_d)]
    # sides ↔ floor: through the side at the mid-height of the floor into its edge
    for u in _pilot_run(d, pilot_d):
        out += [(1, (u, 0.5 * t), pilot_d), (2, (u, 0.5 * t), pilot_d)]
    # roof ↔ sides: down through the roof onto the centre line of the top edge of a side
    u_r = 0.5 * t / co
    for s in _pilot_run(d, pilot_d):
        out += [(4, (u_r, overhang + s), pilot_d), (5, (u_r, overhang + s), pilot_d)]
    # grille ↔ sides: through the grille into the front edges of the sides
    for v in _pilot_run(eave, pilot_d):
        out += [(6, (0.5 * t, v), pilot_d), (6, (w - 0.5 * t, v), pilot_d)]
    return out


def _lay_out(panels, marks, size, note, gap, row_w) -> dict:
    """Lay the panels out in rows on the worksheet, with the cut loops and the marks of
    every panel: a part goes on the row while the row stays within `row_w` (or the
    widest part), else it starts a new row below; the rows stand `gap` apart and the
    whole layout has its bottom-left corner at the origin."""
    gap = max(0.0, float(gap))
    boxes = [(p.points.min(axis=0), p.points.max(axis=0)) for p in panels]
    limit = max([float(row_w)] + [float(hi[0] - lo[0]) for lo, hi in boxes])
    rows, row, width = [], [], 0.0
    for i, (lo, hi) in enumerate(boxes):
        size_x = float(hi[0] - lo[0])
        need = size_x if not row else width + gap + size_x
        if row and need > limit + 1e-9:
            rows.append(row)
            row, need = [], size_x
        row.append(i)
        width = need
    if row:
        rows.append(row)
    shift = [None] * len(panels)
    top = 0.0
    for row in rows:
        band = max(float(boxes[i][1][1] - boxes[i][0][1]) for i in row)
        x = 0.0
        for i in row:
            lo, hi = boxes[i]
            shift[i] = np.array([x - float(lo[0]), top - band - float(lo[1])], dtype=float)
            x += float(hi[0] - lo[0]) + gap
        top -= band + gap
    bottom = top + gap
    for i in range(len(shift)):
        shift[i] = shift[i] - np.array([0.0, bottom])
    holes_by_panel: dict[int, list] = {}
    for (pi, centre, dia) in marks:
        holes_by_panel.setdefault(pi, []).append((centre, dia))
    cut, mark_loops = [], []
    for i, p in enumerate(panels):
        off = shift[i]
        loops = [p.points] + [np.asarray(q, dtype=float) for q in getattr(p, "holes", ())]
        for q in loops:
            cut.append({"panel": i, "loop": np.ascontiguousarray(q + off)})
        for (centre, dia) in holes_by_panel.get(i, ()):
            c = np.asarray(centre, dtype=float) + off
            mark_loops.append({"panel": i, "loop": _circle(c, 0.5 * float(dia)),
                               "centre": c, "d": float(dia)})
    return {"panels": panels, "cut": cut, "marks": mark_loops, "size": size, "note": note}
