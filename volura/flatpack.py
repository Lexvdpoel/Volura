"""Flat-pack joints on the worksheet: two panels of sheet material that hold each other
with tabs in slots, glued or wedged - a shelf into a side, a leg into a top.

No Qt in this file. It works on the loops of the 2D worksheet (numpy arrays of points in
millimetres, Y up) and on the settings of the layer they are drawn on, so it can be tested
on its own and reused by the export and the 3D model. `volura/window_sheet.py` puts the
result on the worksheet, `volura/sheet_dialogs.py` asks for the numbers.

The joint. Panel **A** (the shelf) meets panel **B** (the side) at right angles. The user
draws the outline of A and one straight line on B, where the middle of A's thickness will
sit. One straight edge of A gets the tabs: they stick out of it by the thickness of B, so
the tab reaches flush with the far face of B. In B, on that line, a slot is cut for every
tab. The tabs and the slots are cut by the same `tab_layout`, measured from the midpoint of
each, so they line up without measuring twice.

`joint` gives that plan as loops:

* ``panel`` - the outline of A with its tabs, to cut instead of the outline it came from;
* ``slots`` - one rectangle per tab in B, centred on the line, `fit` larger than the tab;
* ``holes`` - for a wedged tenon, the hole in the part of the tab that sticks out past B;
* ``wedges`` - the wedges themselves, cut from the same sheet, in a row below A.

Two kinds. **Tab and slot** is the simple one: the tab sticks out by `t` and the joint is
glued or pinned. **Wedged through tenon** is the classic knock-down joint: the tab sticks
out further, by `t` plus the room `W` for the wedge, and a tapered wedge of the same sheet
is driven through a hole in it, at right angles to A, against the outer face of B. Driving
the wedge pulls the two panels tight and can be undone again, which is what makes a flat
pack flat pack.

Kerf and fit. A laser burns material away along its cut line and a mill leaves the radius
of its cutter standing in the corner, so the drawing is not the part:

* the **tabs** (and the wedges) are drawn `kerf / 2` **wider** on every cut side, so what
  is left after the burn is the tab that was asked for - exactly like `boxgen.finger_edge`;
* the **slots** and the **wedge holes** are drawn `kerf / 2` **narrower** on every side, so
  they come out of the machine at the size of the tab plus the fit;
* `fit` is the clearance the user asks for, 0 for a press fit and up to 0.5 mm for a joint
  that has to come apart by hand. It goes the other way round to the kerf: it is added to
  the slot and not to the tab.

Dogbones. A round cutter cannot reach into a sharp inside corner: it rolls along the two
edges and leaves a fillet of its own radius standing there. That is exactly where the root
of a tab is, and the slot has the same corner on the other side, so a tab that is milled
square does not fit into a slot that is milled square. Every tab root of A and every corner
of a slot or wedge hole therefore gets a relief of the cutter (`sheettools.dogbone_corners`)
before the job runs; a sharp root would sit on the edge of the slot instead of in it. A
laser has no such corner, so a laser layer gets none.
"""
from __future__ import annotations

import math

import numpy as np

from .boxgen import _step_line
from .i18n import tr
from .sheettools import dogbone_corners
from .vector2d import polygon_area

KINDS = ("tab", "wedge")

FIT_DEFAULT = 0.1        # clearance between tab and slot, in mm
FIT_MIN, FIT_MAX = 0.0, 0.5
THICKNESS_MIN, THICKNESS_MAX = 1.0, 40.0

WEDGE_MIN_ROOM = 8.0     # the room for a wedge is never smaller than this
WEDGE_TAPER = 8.0        # 1:8, the width grows one millimetre per eight of length
WEDGE_NARROW_OFF = 1.5   # the narrow end is this much narrower than the hole
WEDGE_GAP = 5.0          # between two wedges in the row below the panel
WEDGE_HOLE_FRAC = 0.6    # the hole in the tab is this fraction of the room
WEDGE_PULL_IN = 0.5      # the hole starts this far inside B, so the wedge pulls tight

TAB_ROOT_MIN = 3.0       # material each side of the wedge hole in the tab

COLLINEAR_TOL = 1e-6     # a point of the outline is on the edge within this
STRAIGHT_FRACTION = 0.9  # ... and they must cover this part of its span
STRAIGHT_TURN = 10.0     # degrees: a bigger turn in the outline is a corner of a side

#: the four sides an edge can be asked for, as the direction their normal points to
EDGES = (("bottom", 0.0, -1.0), ("top", 0.0, 1.0), ("left", -1.0, 0.0), ("right", 1.0, 0.0))
DIRECTIONS = {name: np.array([dx, dy], dtype=float) for name, dx, dy in EDGES}


def tab_layout(length, t, tab_w=None, count=None, margin=None) -> list:
    """Where the tabs sit along an edge of `length` millimetres: (start, end) pairs.

    `t` is the thickness of the sheet; the default tab is three times that wide, the
    classic proportion of a joint in plywood. The default count puts about one tab every
    three tab widths, so tabs and gaps alternate with gaps about twice a tab, and the
    margins at both ends are one tab wide. The tabs are spread evenly and symmetric about
    the middle of the edge, so a panel and its partner meet in the middle either way round.

    `tab_w`, `count` and `margin` override those defaults. A count that leaves no room for
    its tabs and margins is reduced until it fits; an edge that cannot hold one tab with
    two margins raises ValueError. The default margin shrinks, down to the thickness of the
    sheet, when a short edge has no room for margins of a whole tab: a shelf of 100 mm deep
    in 12 mm plywood still gets its tab.
    """
    L = float(length)
    thick = float(t)
    w = 3.0 * thick if tab_w is None else float(tab_w)
    if L <= 0.0 or thick <= 0.0 or w <= 0.0:
        raise ValueError(tr("The tabs need an edge and a sheet thickness larger than zero."))
    m = min(w, max(thick, 0.5 * (L - w))) if margin is None else float(margin)
    n = max(1, int(round(L / (3.0 * w)))) if count is None else max(1, int(count))
    while n > 1 and n * w + 2.0 * m > L:
        n -= 1
    if w + 2.0 * m > L:
        raise ValueError(tr("This edge is too short for a tab of {w} mm with margins of "
                            "{m} mm: it needs {need} mm.")
                         .format(w=f"{w:g}", m=f"{m:g}", need=f"{w + 2.0 * m:g}"))
    if n == 1:
        return [(0.5 * L - 0.5 * w, 0.5 * L + 0.5 * w)]
    pitch = w + (L - 2.0 * m - n * w) / float(n - 1)
    start = 0.5 * L - 0.5 * ((n - 1) * pitch + w)
    return [(start + i * pitch, start + i * pitch + w) for i in range(n)]


def wedge_dims(t, wedge=None) -> dict:
    """The wedge of a wedged through tenon, for a sheet of thickness `t`.

    `room` is how far the tab sticks out past B: enough for the wedge to sit in and to be
    driven, so twice the thickness and never less than 8 mm. The hole in the tab is 60 % of
    that, the wedge is three times as long as the room and tapers 1:8, from `narrow` at its
    tip - narrower than the hole, so it goes through - to `wide`, wider than the hole, so
    it jams about half way.
    """
    thick = float(t)
    room = wedge
    if isinstance(wedge, dict):
        room = wedge.get("room")
    W = max(WEDGE_MIN_ROOM, 2.0 * thick) if room is None else max(0.5, float(room))
    length = 3.0 * W
    narrow = WEDGE_HOLE_FRAC * W - WEDGE_NARROW_OFF
    return {"room": W, "hole": WEDGE_HOLE_FRAC * W, "length": length,
            "narrow": narrow, "wide": narrow + length / WEDGE_TAPER}


def outline_points(outline) -> np.ndarray:
    """A closed contour as points, without the first point repeated at the end."""
    pts = np.asarray(outline, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2:
        pts = pts.reshape(-1, 2)
    if len(pts) > 1 and np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    if len(pts) < 3:
        raise ValueError(tr("Select the closed outline of the panel to join."))
    return np.ascontiguousarray(pts, dtype=float)


def line_points(line) -> np.ndarray:
    """The two points of the line on the other panel."""
    pts = np.asarray(line, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2:
        pts = pts.reshape(-1, 2)
    if len(pts) != 2:
        raise ValueError(tr("Select the two-point line where the panel meets the other one."))
    if float(np.hypot(*(pts[1] - pts[0]))) <= 1e-9:
        raise ValueError(tr("The two points of the line are on top of each other."))
    return np.ascontiguousarray(pts, dtype=float)


def _corner_angle(d) -> np.ndarray:
    """How far the direction turns at the end of every segment, in radians, left positive."""
    e = np.roll(d, -1, axis=0)
    la = np.hypot(d[:, 0], d[:, 1])
    lb = np.hypot(e[:, 0], e[:, 1])
    good = (la > 1e-12) & (lb > 1e-12)
    cross = d[:, 0] * e[:, 1] - d[:, 1] * e[:, 0]
    dot = d[:, 0] * e[:, 0] + d[:, 1] * e[:, 1]
    out = np.zeros(len(d))
    out[good] = np.arctan2(cross[good], dot[good])
    return out


def edges_of(pts) -> list:
    """The edges of the closed outline as (first, last) segment indices of every side.

    The outline is cut into sides at its corners - every vertex where the direction turns
    by more than `STRAIGHT_TURN` degrees - so a rectangle has four sides however many
    points it carries, and a side that has points along it keeps them together. A run that
    comes round the last vertex has its first index above its last one. An outline without
    a corner at all (a circle) has no straight side and gets no entry.
    """
    q = outline_points(pts)
    n = len(q)
    turn = _corner_angle(np.roll(q, -1, axis=0) - q)
    corners = [i for i in range(n) if abs(turn[i]) > math.radians(STRAIGHT_TURN)]
    out = []
    for k, c in enumerate(corners):
        start = (c + 1) % n
        end = corners[(k + 1) % len(corners)]
        out.append((start, end if end >= start else n - 1))
    return out


def run_points(pts, run) -> np.ndarray:
    """The points of the edge `run` of the contour: where it starts, what is on the way and
    where it ends."""
    q = outline_points(pts)
    s = int(run[0])
    return np.roll(q, -s, axis=0)[:(int(run[1]) - s) % len(q) + 2]


def edge_ends(pts, run) -> tuple:
    """The two points of an edge: where it starts and where it ends."""
    p = run_points(pts, run)
    return p[0], p[-1]


def edge_length(pts, run) -> float:
    """The length of the edge `run` of the closed contour `pts`."""
    a, b = edge_ends(pts, run)
    return float(np.hypot(*(b - a)))


def edge_is_straight(pts, run) -> bool:
    """True when the edge `run` runs straight: every point of the outline on it lies on one
    line and they cover 90 % of its span. A side with a curve or a kink in it is refused,
    because a tab on it has no flat face left to press against the other panel."""
    p = run_points(pts, run)
    a, b = p[0], p[-1]
    L = float(np.hypot(*(b - a)))
    if L <= 1e-9:
        return False
    u = (b - a) / L
    off = np.abs((p - a) @ np.array([-u[1], u[0]]))
    along = (p - a) @ u
    on = (off <= COLLINEAR_TOL) & (along >= -COLLINEAR_TOL) & (along <= L + COLLINEAR_TOL)
    if int(on.sum()) < 2 or int(on.sum()) < len(p):
        return False
    return float(along[on].max() - along[on].min()) >= STRAIGHT_FRACTION * L


def outward_normals(pts) -> np.ndarray:
    """The outward normal of every edge of the closed contour `pts`, one per row."""
    q = outline_points(pts)
    rows = [edge_ends(q, run) for run in edges_of(q)]
    d = np.array([b - a for a, b in rows], dtype=float)
    L = np.hypot(d[:, 0], d[:, 1])
    n = np.column_stack([d[:, 1], -d[:, 0]]) / np.where(L > 1e-12, L, 1.0)[:, None]
    return -n if polygon_area(q) < 0.0 else n


def _lowest(cand, normals):
    """The lowest of the candidate edges: the one whose normal points most down."""
    return min(cand, key=lambda i: (float(normals[i][1]), i))


def pick_edge(pts, direction=None, line=None) -> int:
    """The straight edge of the panel that gets the tabs.

    `direction` is the side to look for ("bottom", "top", "left" or "right", or any 2D
    vector): the straight edge whose outward normal points most that way. Without it, and
    with a `line`, the straight edge whose length is closest to the length of that line is
    taken - the edge the shelf rests on is drawn where it meets the side. Ties go to the
    bottom edge. A panel with no straight edge at all raises ValueError.
    """
    q = outline_points(pts)
    runs = edges_of(q)
    if not runs:
        raise ValueError(tr("This outline has no straight edge for the tabs: draw a "
                            "rectangle or cut the corners square."))
    normals = outward_normals(q)
    straight = [k for k, run in enumerate(runs) if edge_is_straight(q, run)]
    if not straight:
        raise ValueError(tr("No side of this outline runs straight: draw a rectangle or "
                            "cut the corners square."))
    if direction is not None:
        want = DIRECTIONS.get(str(direction).strip().lower())
        if want is None:
            want = np.asarray(direction, dtype=float).reshape(2)
            norm = float(np.hypot(*want))
            want = want / norm if norm > 1e-12 else DIRECTIONS["bottom"]
        score = normals @ want
        best = float(score[straight].max())
        return _lowest([k for k in straight if score[k] >= best - 1e-9], normals)
    if line is not None:
        p = line_points(line)
        want = float(np.hypot(*(p[1] - p[0])))
        lengths = [edge_length(q, runs[k]) for k in straight]
        best = min(abs(x - want) for x in lengths)
        return _lowest([k for k, x in zip(straight, lengths) if abs(x - want) <= best + 1e-9],
                       normals)
    return _lowest(straight, normals)


def _rectangle(centre, along, across, half_a, half_b) -> np.ndarray:
    """A rectangle of 2*half_a along `along` and 2*half_b along `across` about `centre`."""
    c = np.asarray(centre, dtype=float)
    a = np.asarray(along, dtype=float)
    b = np.asarray(across, dtype=float)
    return np.array([c - half_a * a - half_b * b, c + half_a * a - half_b * b,
                     c + half_a * a + half_b * b, c - half_a * a + half_b * b], dtype=float)


def _dedupe(loop) -> np.ndarray:
    """A closed loop without points on top of each other."""
    q = np.asarray(loop, dtype=float)
    out = [q[0]]
    for p in q[1:]:
        if float(np.hypot(*(p - out[-1]))) > 1e-9:
            out.append(p)
    while len(out) > 1 and float(np.hypot(*(out[0] - out[-1]))) <= 1e-9:
        out = out[:-1]
    return np.ascontiguousarray(np.asarray(out, dtype=float), dtype=float)


def _wedge_row(spans, dims, panel, kerf) -> list:
    """One wedge per tab, laid out in a row below the panel with 5 mm between them."""
    narrow = dims["narrow"] + kerf        # kerf/2 wider on every cut side
    wide = dims["wide"] + kerf
    length = dims["length"]
    q = np.asarray(panel, dtype=float)
    top = float(np.min(q[:, 1])) - WEDGE_GAP
    y = top - 0.5 * wide
    left = float(np.min(q[:, 0]))
    out = []
    for k in range(len(spans)):
        x = left + k * (length + WEDGE_GAP)
        out.append(np.array([[x, y - 0.5 * narrow], [x + length, y - 0.5 * wide],
                             [x + length, y + 0.5 * wide], [x, y + 0.5 * narrow]],
                            dtype=float))
    return out


def joint(outline, edge_index, line, t, kind="tab", tab_w=None, count=None,
          fit=FIT_DEFAULT, kerf=0.0, tool_d=0.0, wedge=None) -> dict:
    """The flat-pack joint between the panel `outline` and the other panel, as loops.

    `outline` is the closed contour of panel A, `edge_index` the edge of it that gets the
    tabs (`pick_edge` finds it), `line` the two points on panel B where the middle of A's
    thickness sits and `t` the thickness of the sheet. `fit` is the clearance between tab
    and slot, `kerf` the width of the laser cut and `tool_d` the diameter of the mill
    cutter; both are read from the layer of the panel. `kind` is "tab" or "wedge", `wedge`
    the room for the wedge (see `wedge_dims`).

    The result has ``panel`` (the outline of A with its tabs, and its wedge holes),
    ``slots`` (one loop per tab on the line in B), ``wedges`` (the wedges, in a row below
    A) and ``tabs``, the spans along the edge they came from. A line that is too short for
    the tabs, or an edge that does not run straight, raises ValueError.
    """
    q = outline_points(outline)
    seg = line_points(line)
    thick = float(t)
    if thick <= 0.0:
        raise ValueError(tr("The sheet thickness must be larger than zero."))
    if str(kind) not in KINDS:
        raise ValueError(tr("A flat-pack joint is a tab and slot or a wedged through tenon."))
    runs = edges_of(q)
    if not runs:
        raise ValueError(tr("This outline has no straight edge for the tabs: draw a "
                            "rectangle or cut the corners square."))
    k = int(edge_index) % len(runs)
    if not edge_is_straight(q, runs[k]):
        raise ValueError(tr("The edge of the panel is not straight: a tab needs a flat "
                            "edge to press against the other panel."))
    fit = max(FIT_MIN, min(FIT_MAX, float(fit)))
    kerf = max(0.0, float(kerf or 0.0))
    tool_d = max(0.0, float(tool_d or 0.0))

    a, b = edge_ends(q, runs[k])
    L = float(np.hypot(*(b - a)))
    if L <= 1e-9:
        raise ValueError(tr("The edge of the panel has no length."))
    u = (b - a) / L                       # along the edge, outwards is the normal
    nrm = np.array([u[1], -u[0]], dtype=float)
    if polygon_area(q) < 0.0:
        nrm = -nrm

    dims = wedge_dims(thick, wedge) if str(kind) == "wedge" else None
    spans = tab_layout(L, thick, tab_w, count)
    if dims is not None and min(e - s for s, e in spans) < thick + 2.0 * TAB_ROOT_MIN - 1e-9:
        raise ValueError(tr("A tab for a wedge needs to be at least {n} mm wide for a "
                            "sheet of {t} mm.")
                         .format(n=f"{thick + 2.0 * TAB_ROOT_MIN:g}", t=f"{thick:g}"))
    # the slots are matched to the tabs from the middle of the edge and of the line
    p0, p1 = seg
    reach = float(np.hypot(*(p1 - p0)))
    span = max(e for _s, e in spans) - min(s for s, _e in spans)
    if reach + 1e-9 < span:
        raise ValueError(tr("The line is too short for the tabs: it needs {n} mm.")
                         .format(n=f"{span:g}"))
    w = (p1 - p0) / reach
    across = np.array([-w[1], w[0]], dtype=float)
    mid = 0.5 * (p0 + p1)
    depth = thick if dims is None else thick + dims["room"]

    # the tabs of A: _step_line already keeps them inside the edge, kerf widens every cut side
    grown = [(s - 0.5 * kerf, e + 0.5 * kerf) for s, e in spans]
    step = _step_line(L, depth, grown)
    turned = np.roll(q, -int(runs[k][0]), axis=0)          # the edge starts at the first point
    side = len(run_points(q, runs[k]))                     # its points, the end included
    tabbed = np.vstack([turned[:1], a + step[:, :1] * u + step[:, 1:2] * nrm, turned[side:]])
    panel = _dedupe(tabbed)
    if tool_d > 0.0:                      # the roots of the tabs are inside corners of A
        panel = dogbone_corners(panel, tool_d, material_inside=True)

    # the slots in B: on the line, as long and as wide as the tab plus the fit
    slots = []
    for s, e in spans:
        half_a = 0.5 * (e - s) + 0.5 * fit - 0.5 * kerf
        half_b = 0.5 * (thick + fit) - 0.5 * kerf
        if half_a <= 1e-9 or half_b <= 1e-9:
            continue
        slots.append(_rectangle(mid + (0.5 * (s + e) - 0.5 * L) * w, w, across, half_a, half_b))
    if tool_d > 0.0:                      # the material outside a slot has the corners
        slots = [dogbone_corners(loop, tool_d, material_inside=False) for loop in slots]

    holes, wedges = [], []
    if dims is not None:
        half = 0.5 * (thick + fit) - 0.5 * kerf     # narrower across the tab, for the kerf
        v0 = thick - WEDGE_PULL_IN
        v1 = v0 + dims["hole"]
        for s, e in spans:
            c = 0.5 * (s + e)
            holes.append(np.array([a + (c - half) * u + v0 * nrm, a + (c + half) * u + v0 * nrm,
                                   a + (c + half) * u + v1 * nrm, a + (c - half) * u + v1 * nrm],
                                  dtype=float))
        if tool_d > 0.0:
            holes = [dogbone_corners(loop, tool_d, material_inside=False) for loop in holes]
        wedges = _wedge_row(spans, dims, panel, kerf)

    return {"panel": panel, "slots": slots, "holes": holes, "wedges": wedges,
            "tabs": spans, "tab_w": float(spans[0][1] - spans[0][0]),
            "edge": k, "kind": str(kind), "t": thick}