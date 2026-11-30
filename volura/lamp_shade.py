"""Lamp shades: the computational core of a printed lamp shade and the ring its holder hangs in.

No Qt in this file. It gives the shade and its ring as closed volumes, so they can be tested on
their own and reused in the model and the export.

A **shade** is the profile of its wall turned round a vertical axis: `diameter` millimetres across
at its widest and `height` millimetres high. A **preset** is the shape that profile has - a drum that
stands straight up, a cone that comes in to its top, a bell that stays wide and comes in late, a
globe that curves in like a ball and an hourglass that narrows halfway up - and **custom points** of
(height, radius) draw a profile of your own between them. Custom points are joined by a monotone
cubic (PCHIP), which goes through every point and never bulges where no point asks for it.

The **pattern** modulates the radius of that wall with the angle round it and the height, so the
outline on every layer stays one closed line and the shade still prints in vase mode as one wall
spiralling up: `ribs` stands of `depth` millimetres deep, a `twist` that turns them on their way up,
`facets` of a polygon that leans its faces back inside its corners, and `waves` that swing the ribs
sideways over the height. A pattern only ever cuts the wall inwards, so a shade never grows wider
than its profile asks, and the ribs stop `ROOM` millimetres past the hole the holder ring hangs in.

The shade is one **solid closed volume** rather than a hollow one, because a shade prints in vase
mode: the wall of one nozzle line is what the printer leaves of it, and a closed volume is what a
slicer and the export need. It stands with its **widest end on the bed**, so the wall leans inwards
and nothing hangs in the air; a profile that is wider at its top is turned over and the summary says
so. Where a wall still leans out by more than 45 degrees - which a profile drawn with points can ask
for - `warnings` names the height at which it leans most.

The **holder ring** is what the bulb holder hangs in: a hole of the barrel's diameter (E27, E14 or
your own) in a hub, three or four spokes out to a rim that fits inside the shade's narrow end with
`clearance` millimetres to spare, and a lip of `lip` millimetres that stands out under the edge of
the shade, so the ring wedges there instead of sliding through. It prints **flat**, on its own
bottom, as an ordinary print and not in vase mode.

The shade and the ring are separate closed volumes that both stand on `z = 0`, `GAP` millimetres
apart and centred together in x and y, so one print gives a shade and its ring. Every number is
clamped to what prints and to what the bed holds.
"""
from __future__ import annotations

import math

import manifold3d as mf
import numpy as np

from .i18n import tr, tr_noop

#: mm the shortest and the tallest shade worth hanging over a bulb
HEIGHT_MIN, HEIGHT_MAX = 60.0, 300.0
#: mm across the smallest shade that fits a bulb and the widest that is still a lamp
D_MIN, D_MAX = 60.0, 300.0
#: the thinnest wall that prints as a holder ring and the thickest that is still worth the plastic
WALL_MIN, WALL_MAX = 1.2, 6.0
#: the shapes a shade is drawn in; "custom" is what the (height, radius) points draw
PRESETS = ("drum", "cone", "bell", "globe", "hourglass", "custom")
#: the patterns the wall comes in; every one of them keeps the outline of a layer one closed line
PATTERNS = ("none", "ribs", "twist", "facets", "waves")
#: how the side of a rib stands: rounded like a sine, or straight like a triangle
RIB_PROFILES = ("sine", "triangle")
#: the fewest and the most ribs, and the fewest and the most faces of a facetted shade
RIBS_MIN, RIBS_MAX = 6, 72
FACETS_MIN, FACETS_MAX = 5, 24
#: mm how deep ribs and waves cut into the wall, and degrees how far a twist or a wave turns
DEPTH_MIN, DEPTH_MAX = 0.0, 20.0
TWIST_MIN, TWIST_MAX = -360.0, 360.0
#: mm of wall that always stays between the deepest rib and the hole of the holder ring
ROOM = 10.0
#: the sockets the hole is cut for: (label, key, mm across the threaded barrel); "custom" is the
#: diameter that is typed
SOCKETS = ((tr_noop("E27"), "e27", 40.0), (tr_noop("E14"), "e14", 28.0),
           (tr_noop("Other"), "custom", 40.0))
#: mm across the smallest and the largest bulb barrel the hole is cut for
HOLE_MIN, HOLE_MAX = 15.0, 60.0
#: the fewest and the most spokes a ring is built with, and mm wide one spoke is
SPOKES_MIN, SPOKES_MAX = 3, 4
SPOKE_W = 3.0
#: mm the hub round the barrel stands proud of the hole, whatever the wall is
HUB = 4.0
#: mm the ring stands high on the bed
RING_H = 12.0
#: mm between the rim of the ring and the inside of the shade, and mm the lip reaches out
CLEAR_MIN, CLEAR_MAX, CLEARANCE_DEFAULT = 0.0, 2.0, 0.3
LIP_MIN, LIP_MAX, LIP_DEFAULT = 0.0, 4.0, 2.0
#: mm of bed between the shade and its ring, and mm of bed kept free at the edge of the bed
GAP = 6.0
EDGE = 2.0
#: the bed a shade is measured against when none is given: mm wide, mm deep and mm high
BED = (200.0, 200.0, 250.0)
#: mm wide the one line of a vase is, and g/cm3 of PLA: what the filament estimate is made of
LINE_WIDTH, DENSITY = 0.45, 1.24
#: mm high one ring of the lofted wall is, and the angles its outline is sampled at
RING_STEP, SEGMENTS = 2.0, 96
#: how far the wall may lean out per millimetre it stands high before it is said to need support
OVERHANG = 1.0


def _number(value, lo, hi) -> float:
    """A number of the shade, clamped to what prints; anything but a number is refused."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        v = math.nan
    if not math.isfinite(v):
        raise ValueError(tr("the sizes of a lamp shade must be numbers"))
    return max(lo, min(hi, v))


def _whole(value, lo, hi) -> int:
    """A count of the shade as a whole number in the range it is made in."""
    try:
        v = int(round(float(value)))
    except (TypeError, ValueError, OverflowError):
        raise ValueError(tr("the sizes of a lamp shade must be numbers"))
    return max(lo, min(hi, v))


def _word(value, allowed) -> str:
    """One of the choices a shade is asked for by name, or the first of them."""
    w = str(value or "").strip().lower()
    return w if w in allowed else allowed[0]


def _bed(bed) -> tuple:
    """The bed the shade is measured against, as (mm wide, mm deep, mm high).

    A bed of the usual two numbers has no height of its own and keeps the default one; anything that
    is not a size falls back on the default bed altogether."""
    w, d, h = BED
    if bed is not None:
        try:
            values = [float(v) for v in bed]
        except (TypeError, ValueError):
            values = []
        if len(values) == 1:
            values = values * 2
        if len(values) == 2:
            values = values + [BED[2]]
        if len(values) >= 3:
            w, d, h = values[0], values[1], values[2]
    if not all(math.isfinite(v) and v > 0.0 for v in (w, d, h)):
        return BED
    return (w, d, h)


def _shape(preset, t) -> np.ndarray:
    """The outline of a preset at the heights `t` - 0 on the bed, 1 at the top - as fractions of the
    widest radius.

    A drum keeps its radius, a cone comes in to 55 percent of it at the top, a bell stays wide and
    comes in late, a globe curves in like a ball and an hourglass narrows to three quarters halfway
    up and grows back to full at the top. All of them stand on their widest end and come in on their
    way up, so a shade of any preset prints without support."""
    if preset == "cone":
        return 1.0 - 0.45 * t
    if preset == "bell":
        return 1.0 - 0.6 * t ** 1.8
    if preset == "globe":
        return np.sqrt(np.maximum(1.0 - 0.8 * t * t, 0.0))
    if preset == "hourglass":
        return 0.75 + 0.25 * np.cos(math.pi * t) ** 2
    return np.ones_like(np.asarray(t, dtype=float))


def _given(points) -> list:
    """The points a shade is asked for as a list; what is no collection of points at all is no points,
    so that a setting that was never filled in reads as a profile that was never drawn."""
    try:
        return list(points)
    except TypeError:
        return []


def _points(points, height, lo, hi) -> list:
    """The custom (height, radius) points of a profile, as they can be drawn with.

    Points that are not two numbers are left out, heights are kept inside the shade and radii inside
    what prints and what the bed holds, the points are put in order of height and a point that stands
    on the height of another takes its place. A profile asked for by points that has none which can be
    used is not a profile at all: an empty list comes back and the caller falls back on a drum. The
    first and the last point are pulled to the bottom and the top face when they stand inside the
    shade, so the shade is closed at both ends."""
    out = []
    for p in _given(points):
        try:
            z, r = float(p[0]), float(p[1])
        except (TypeError, ValueError, IndexError, KeyError):
            continue
        if not (math.isfinite(z) and math.isfinite(r)):
            continue
        out.append((max(0.0, min(height, z)), max(lo, min(hi, r))))
    out.sort(key=lambda pr: pr[0])
    drawn = {}
    for z, r in out:
        drawn[round(z, 6)] = r
    pts = sorted(drawn.items())
    if not pts:
        return []
    if pts[0][0] > 0.0:
        pts.insert(0, (0.0, pts[0][1]))
    if pts[-1][0] < height:
        pts.append((height, pts[-1][1]))
    return pts if len(pts) > 1 else []


def points_text(points) -> str:
    """The drawn points as the one line the settings keep: one "height:diameter" pair per point, in
    millimetres, so that what stands there is what the dialog of the next Volura shows. Points that
    are not two numbers are left out, as are the ones with no width."""
    out = []
    for p in _given(points):
        try:
            z, r = float(p[0]), float(p[1])
        except (TypeError, ValueError, IndexError, KeyError):
            continue
        if math.isfinite(z) and math.isfinite(r) and r > 0.0:
            out.append(f"{z:g}:{2.0 * r:g}")
    return ",".join(out)


def parse_points(text) -> list:
    """The line of `points_text` back as (height, radius) points; what is not a pair of numbers is
    skipped, so a broken settings line gives an empty profile and a drum."""
    out = []
    for part in str(text or "").replace(";", ",").split(","):
        fields = part.split(":")
        if len(fields) != 2:
            continue
        try:
            z, d = float(fields[0]), float(fields[1])
        except ValueError:
            continue
        if math.isfinite(z) and math.isfinite(d) and d > 0.0:
            out.append((z, 0.5 * d))
    return out


def _pchip(xs, ys, at) -> np.ndarray:
    """The values of a monotone cubic curve (PCHIP) through the points `xs`, `ys` at the places `at`.

    The curve goes through every point, and its slope at one of them is the one Fritsch and Carlson
    ask for, so between two points it never rises above the higher of them nor sinks below the lower:
    a profile drawn with a few points stays the shape that was drawn and does not bulge between two
    of them. The curve is cubic pieces, one between every two points, and `xs` must rise."""
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    at = np.atleast_1d(np.asarray(at, dtype=float))
    n = len(xs)
    if n == 0:
        return np.zeros(at.shape, dtype=float)
    if n == 1:
        return np.full(at.shape, float(ys[0]))
    h = np.diff(xs)
    delta = np.diff(ys) / h
    slope = np.zeros(n)
    if n == 2:
        slope[:] = delta[0]
    else:
        both = delta[:-1] * delta[1:] > 0.0
        w1 = 2.0 * h[1:] + h[:-1]
        w2 = h[1:] + 2.0 * h[:-1]
        den = w1 * delta[1:] + w2 * delta[:-1]
        mid = np.where(both, (w1 + w2) * delta[:-1] * delta[1:] / np.where(both, den, 1.0), 0.0)
        # a slope that would still overshoot is held to three times the shallower of the two slopes
        limit = 3.0 * np.minimum(abs(delta[:-1]), abs(delta[1:]))
        slope[1:-1] = np.where(abs(mid) > limit, np.sign(delta[:-1]) * limit, mid)
        start = ((2.0 * h[0] + h[1]) * delta[0] - h[0] * delta[1]) / (h[0] + h[1])
        start = min(abs(start), 3.0 * abs(delta[0])) * math.copysign(1.0, start or 1.0)
        slope[0] = start if delta[0] * start > 0.0 else 0.0
        end = ((2.0 * h[-1] + h[-2]) * delta[-1] - h[-1] * delta[-2]) / (h[-1] + h[-2])
        end = min(abs(end), 3.0 * abs(delta[-1])) * math.copysign(1.0, end or 1.0)
        slope[-1] = end if delta[-1] * end > 0.0 else 0.0
    i = np.clip(np.searchsorted(xs, at, side="right") - 1, 0, n - 2)
    s = at - xs[i]
    c = (3.0 * delta[i] - 2.0 * slope[i] - slope[i + 1]) / h[i]
    k = (slope[i] + slope[i + 1] - 2.0 * delta[i]) / (h[i] * h[i])
    return ys[i] + slope[i] * s + c * s * s + k * s * s * s


def _samples(pattern, ribs, facets, segments) -> int:
    """How many angles the outline of the shade is sampled at.

    Enough angles for a round wall to look round, a whole number of them per rib so the crest and the
    valley of every rib stand on an angle of their own, and two per face of a facetted shade so the
    corner of every face does too - which is what keeps a facet a facet and not a hint of one."""
    try:
        n = max(8, int(round(float(segments))))
    except (TypeError, ValueError):
        n = SEGMENTS
    if pattern in ("ribs", "twist", "waves"):
        per = max(4, int(math.ceil(n / float(ribs) / 2.0)) * 2)
        return ribs * per
    if pattern == "facets":
        return 2 * facets * max(1, int(math.ceil(n / (2.0 * facets))))
    return n


def _phase(pattern, twist, zs, height) -> np.ndarray:
    """How far the pattern has turned at every ring height, in radians.

    A twist turns at a steady rate from the bottom of the shade to its top, so `twist` degrees is what
    it has turned by the time it gets there; a wave swings the same ribs back and forth over the height
    instead, so `twist` degrees is how far it swings to one side."""
    t = np.asarray(zs, dtype=float) / height
    turn = math.radians(twist)
    if pattern == "twist":
        return turn * t
    if pattern == "waves":
        return turn * np.sin(2.0 * math.pi * t)
    return np.zeros_like(t)


def _radii(g) -> np.ndarray:
    """The outside radius of the wall at every ring height and every angle round the shade.

    The profile gives the radius of the wall at that height; ribs and waves cut `depth` millimetres
    out of it between their crests, a twist or a wave first turning them round the axis, and facets
    lean the one straight face between two corners back inside them. Ribs never reach closer to the
    axis than `ROOM` millimetres past the hole of the holder ring, so the deepest rib of the
    shallowest shade still leaves a wall that stands on the bed."""
    ns = g["samples"]
    if g["pattern"] == "none":
        return np.repeat(g["base"][:, None], ns, axis=1)
    theta = (2.0 * math.pi * np.arange(ns) / ns)[None, :]
    base = g["base"][:, None]
    if g["pattern"] == "facets":
        f = g["facets"]
        # the distance of an angle from the middle of the face it stands in: 0 there, a half face at
        # a corner, where the radius is the one the profile asks for and the face falls back inside it
        d = np.abs((theta * f / (2.0 * math.pi) + 0.5) % 1.0 - 0.5) * (2.0 * math.pi / f)
        return base * (math.cos(math.pi / f) / np.cos(d))
    deep = np.minimum(g["depth"], np.maximum(0.0, g["base"] - (g["hole_r"] + ROOM)))[:, None]
    a = g["ribs"] * (theta - g["phase"][:, None])
    if g["rib_profile"] == "triangle":
        cut = np.abs(((a / (2.0 * math.pi)) + 0.5) % 1.0 - 0.5) * 2.0
    else:
        cut = 0.5 - 0.5 * np.cos(a)
    return base - deep * cut


def _loft(zs, radii) -> mf.Manifold:
    """The closed solid between the outlines of `radii`, one at every height of `zs`.

    Every outline has the same number of points at the same angles, so the wall between two of them is
    a strip of quads and both ends close with a fan to the middle of the face. All the triangles point
    the same way round, which is what makes one volume out of the strip instead of a skin that folds
    through itself."""
    zs = np.asarray(zs, dtype=float)
    radii = np.asarray(radii, dtype=float)
    nr, ns = radii.shape
    theta = 2.0 * math.pi * np.arange(ns) / ns
    cx, sy = np.cos(theta), np.sin(theta)
    v = np.empty((nr * ns + 2, 3), dtype=np.float32)
    for i, z in enumerate(zs):
        v[i * ns:(i + 1) * ns] = np.column_stack((radii[i] * cx, radii[i] * sy,
                                                 np.full(ns, z, dtype=np.float32)))
    v[-2] = (0.0, 0.0, zs[0])
    v[-1] = (0.0, 0.0, zs[-1])
    j = np.arange(ns)
    n = (j + 1) % ns
    top = (nr - 1) * ns
    tri = [np.column_stack((np.full(ns, nr * ns), n, j)),
           np.column_stack((np.full(ns, nr * ns + 1), top + j, top + n))]
    for i in range(nr - 1):
        a, c = i * ns, (i + 1) * ns
        tri.append(np.column_stack((a + j, a + n, c + n)))
        tri.append(np.column_stack((a + j, c + n, c + j)))
    return mf.Manifold(mf.Mesh(v.astype(np.float32, order="C"),
                               np.vstack(tri).astype(np.uint32, order="C")))


def _cyl(r, z1) -> mf.Manifold:
    """A round post of radius `r` on the axis, standing `z1` millimetres high on the bed."""
    return mf.Manifold.cylinder(z1, r, r, SEGMENTS)


def _tube(r_out, r_in, z1) -> mf.Manifold:
    """A ring of wall between the circles `r_out` and `r_in`, standing `z1` high on the bed; nothing
    when there is no wall between them."""
    r_in = max(0.0, min(r_in, r_out))
    if r_out <= 1e-9 or r_out - r_in <= 1e-9:
        return mf.Manifold()
    return _cyl(r_out, z1) - _cyl(r_in, z1)


def _spoke(r0, r1, z1, angle, wide) -> mf.Manifold:
    """A spoke `wide` millimetres across from the radius `r0` out to `r1`, turned `angle` radians
    round the axis; nothing when it has no length to speak of."""
    if r1 - r0 <= 1e-9 or wide <= 1e-9:
        return mf.Manifold()
    return (mf.Manifold.cube((r1 - r0, wide, z1))
            .translate((r0, -0.5 * wide, 0.0))
            .rotate((0.0, 0.0, math.degrees(angle))))


def _ring(g) -> mf.Manifold:
    """The ring the bulb holder of the shade `g` hangs in, standing on its bottom on the axis.

    The rim stands in the narrow end of the shade, the hub is the hole the barrel goes through, the
    spokes lead from one to the other and the lip is the flange along the bottom of the rim that
    reaches out under the edge of the shade. Spokes and lip reach a little into the wall of the hub
    and the rim they join, so the ring is one piece and not a set of parts that only touch. A ring
    that is asked for a hole bigger than its own rim is that hole and nothing more, and spokes that
    have no room between hub and rim are left out."""
    r = g["ring"]
    hub_wall = max(0.0, r["hub_out"] - r["hub_in"])
    into_hub = min(0.5 * g["wall"], 0.5 * hub_wall)
    spoke_from = max(0.0, r["hub_out"] - into_hub)
    wide = min(SPOKE_W, math.pi * max(r["hub_out"], 0.5) / (2.0 * g["spokes"]))
    parts = [_tube(r["outer"], r["outer"] - g["wall"], r["height"]),
             _tube(r["hub_out"], r["hub_in"], r["height"]),
             _tube(r["lip"], max(0.0, r["outer"] - g["wall"]), min(g["wall"], r["height"]))]
    for k in range(g["spokes"]):
        parts.append(_spoke(spoke_from, r["outer"], r["height"],
                            2.0 * math.pi * (k + 0.5) / g["spokes"], wide))
    parts = [p for p in parts if not p.is_empty()]
    return mf.Manifold.batch_boolean(parts, mf.OpType.Add)


def _geom(height=140.0, diameter=120.0, wall=2.0, preset="drum", points=None, pattern="none",
          ribs=24, depth=3.0, rib_profile="sine", facets=12, twist=0.0, socket="e27", hole=None,
          spokes=4, clearance=CLEARANCE_DEFAULT, lip=LIP_DEFAULT, bed=None) -> dict:
    """Every number of the shade and of its ring, and the wall itself, in the frame it prints in.

    In that frame the shade stands on its widest end on `z = 0` and is centred on the origin, and the
    ring stands on its own bottom on the same axis. The numbers are clamped to what prints and to what
    `bed` holds: a shade is never taller than the bed nor wider than the bed is, and a pattern never
    cuts a wall away altogether."""
    bed_w, bed_d, bed_h = _bed(bed)
    H = min(_number(height, HEIGHT_MIN, HEIGHT_MAX), bed_h)
    room = min(D_MAX, bed_w - 2.0 * EDGE, bed_d - 2.0 * EDGE)
    D = max(D_MIN, min(_number(diameter, D_MIN, D_MAX), room))
    w = _number(wall, WALL_MIN, WALL_MAX)
    pres, patt = _word(preset, PRESETS), _word(pattern, PATTERNS)
    prof = _word(rib_profile, RIB_PROFILES)
    n_ribs = _whole(ribs, RIBS_MIN, RIBS_MAX)
    n_facets = _whole(facets, FACETS_MIN, FACETS_MAX)
    deep = _number(depth, DEPTH_MIN, DEPTH_MAX)
    turn = _number(twist, TWIST_MIN, TWIST_MAX)
    n_spokes = _whole(spokes, SPOKES_MIN, SPOKES_MAX)
    clr = _number(clearance, CLEAR_MIN, CLEAR_MAX)
    lp = _number(lip, LIP_MIN, LIP_MAX)
    key = _word(socket, tuple(k for _l, k, _b in SOCKETS))
    barrel = next((b for _l, k, b in SOCKETS if k == key), SOCKETS[0][2])
    barrel = _number(hole if key == "custom" and hole is not None else barrel, HOLE_MIN, HOLE_MAX)

    drawn = _points(points, H, 0.5 * D_MIN, 0.5 * room) if pres == "custom" else []
    rings = max(2, int(math.ceil(H / RING_STEP)) + 1)
    zs = np.linspace(0.0, H, rings)
    if drawn:
        # the wider of the two ends goes down, so the wall comes in on its way up
        flipped = drawn[-1][1] > drawn[0][1]
        zs_p = np.asarray([p[0] for p in drawn], dtype=float)
        rs_p = np.asarray([p[1] for p in drawn], dtype=float)
        base = _pchip(zs_p, rs_p, (H - zs) if flipped else zs)
        drawn = len(drawn)
    else:
        flipped = False
        drawn = 0
        base = 0.5 * D * _shape("drum" if pres == "custom" else pres, zs / H)
    g = dict(height=float(H), diameter=float(D), wall=float(w),
             preset=("drum" if pres == "custom" and not drawn else pres),
             pattern=patt, rib_profile=prof,
             ribs=n_ribs, facets=n_facets, depth=float(deep), twist=float(turn),
             socket=key, barrel=float(barrel), spokes=n_spokes, clearance=float(clr), lip=float(lp),
             bed=(bed_w, bed_d, bed_h), flipped=bool(flipped), zs=zs, base=base, drawn=int(drawn),
             hole_r=0.5 * float(barrel), samples=_samples(patt, n_ribs, n_facets, SEGMENTS))
    g["phase"] = _phase(patt, turn, zs, H)
    g["radii"] = _radii(g)
    g["r_bottom"], g["r_top"] = float(base[0]), float(base[-1])
    g["r_wide"] = float(g["radii"].max())
    g["z_wide"] = float(zs[int(g["radii"].argmax()) // g["samples"]])
    # the ring hangs in the narrow end of the shade: its rim `clearance` inside the opening there
    end = min(g["r_bottom"], g["r_top"])
    outer = max(1.0, end - clr)
    hub_in = min(g["hole_r"], max(0.5, outer - 0.5))
    g["ring"] = dict(outer=outer, hub_in=float(hub_in),
                     hub_out=min(hub_in + max(w, HUB), max(hub_in, outer - 0.5)),
                     height=float(min(RING_H, max(2.0 * w, 0.5 * H))),
                     lip=min(outer + lp, 0.5 * min(bed_w, bed_d) - EDGE), edge=float(end))
    return g


def _perimeters(radii) -> np.ndarray:
    """The length of the closed outline of every ring of `radii`: the length of the one line that a
    vase lays down at that height."""
    theta = 2.0 * math.pi * np.arange(radii.shape[1]) / radii.shape[1]
    x, y = radii * np.cos(theta), radii * np.sin(theta)
    return np.hypot(np.roll(x, -1, axis=1) - x, np.roll(y, -1, axis=1) - y).sum(axis=1)


def _grams(g) -> float:
    """What the shade and its ring weigh when they are printed, in grams.

    The shade is a vase: one line of `LINE_WIDTH` millimetres spiralling up, so what it takes is the
    outside of its wall times the width of that line. The ring prints as it is, so what it takes is its
    own volume. Both are weighed at `DENSITY` grams per cubic centimetre, which is PLA."""
    per = _perimeters(g["radii"])
    dz = np.diff(g["zs"])
    plastic = float(np.sum(0.5 * (per[:-1] + per[1:]) * dz)) * LINE_WIDTH / 1000.0
    return float(plastic * DENSITY + _ring(g).volume() / 1000.0 * DENSITY)


def _lean(g) -> list:
    """The one warning a shade's wall can ask for: where it leans out so far that it hangs in the air
    while it prints. Presets come in on their way up and never lean out at all."""
    lean = np.diff(g["base"]) / np.diff(g["zs"])
    i = int(np.argmax(lean))
    if lean[i] <= OVERHANG:
        return []
    return [tr("The wall leans out by more than 45 degrees at {h} mm above the bed, so it needs "
               "support there.").format(h=f"{g['zs'][i + 1]:.0f}")]


def shade(height=140.0, diameter=120.0, wall=2.0, preset="drum", points=None, pattern="none",
          ribs=24, depth=3.0, rib_profile="sine", facets=12, twist=0.0, bed=None) -> mf.Manifold:
    """One lamp shade as a closed volume, standing on its widest end on `z = 0` and centred on the
    axis.

    The wall is `diameter` millimetres across at its widest and `height` millimetres high, in the shape
    of `preset` - one of `PRESETS`, or the profile that `points` draws when the preset is "custom".
    `pattern` is one of `PATTERNS`: "ribs" of `ribs` stands `depth` millimetres deep, "twist" the same
    ribs turned `twist` degrees on their way up, "facets" the faces of a polygon of `facets` sides and
    "waves" ribs swung `twist` degrees sideways as they go up; `rib_profile` says whether a rib is
    rounded like a sine or straight like a triangle. The shade is one solid, because it prints in vase
    mode, where the wall of one nozzle line is what stands between the bulb and the room.

    Every number is clamped to what prints and to what `bed` holds, and a profile that is wider at its
    top is turned over, so the shade always stands on its widest end.
    """
    g = _geom(height, diameter, wall, preset, points, pattern, ribs, depth, rib_profile, facets,
              twist, bed=bed)
    return _loft(g["zs"], g["radii"])


def holder_ring(height=140.0, diameter=120.0, wall=2.0, preset="drum", points=None, socket="e27",
                hole=None, spokes=4, clearance=CLEARANCE_DEFAULT, lip=LIP_DEFAULT,
                bed=None) -> mf.Manifold:
    """The ring a bulb holder hangs in, as a closed volume standing on its bottom on `z = 0`.

    The hole in the middle is the barrel of the holder: `socket` is one of the barrels of `SOCKETS` -
    E27, E14 or "custom" with the diameter in `hole` - and the hub round it is as thick as `wall` and
    never thinner than `HUB` millimetres. `spokes` of them lead out to a rim that fits inside the
    narrow end of the shade with `clearance` millimetres to spare, and a lip of `lip` millimetres
    stands out under the edge of the shade, so the ring wedges there instead of sliding through. The
    ring prints flat on its own bottom, as an ordinary print and not in vase mode.

    The ring hangs in the shade it is printed with, so it is asked for the same sizes; a ring that
    would be smaller than its own hole is that hole and nothing else.
    """
    g = _geom(height, diameter, wall, preset, points, bed=bed, socket=socket, hole=hole,
              spokes=spokes, clearance=clearance, lip=lip)
    return _ring(g)


def _on_bed(made) -> list:
    """The shade and its ring side by side on the bed, the pair centred in x and y.

    Both stand on `z = 0` with `GAP` millimetres of bed between them: the shade on its widest end, the
    ring on its own bottom."""
    boxes = [np.asarray(m.bounding_box(), dtype=float) for _n, m in made]
    wide = [b[3] - b[0] for b in boxes]
    x = -0.5 * (sum(wide) + GAP * (len(made) - 1))
    out = []
    for (name, m), b, w in zip(made, boxes, wide):
        out.append((name, m.translate((x + 0.5 * w - 0.5 * (b[0] + b[3]),
                                       -0.5 * (b[1] + b[4]), -b[2]))))
        x += w + GAP
    return out


def lamp_shade(height=140.0, diameter=120.0, wall=2.0, preset="drum", points=None, pattern="none",
               ribs=24, depth=3.0, rib_profile="sine", facets=12, twist=0.0, socket="e27", hole=None,
               spokes=4, clearance=CLEARANCE_DEFAULT, lip=LIP_DEFAULT,
               bed=None) -> list:
    """A lamp shade and the ring its bulb holder hangs in, as `(name, manifold)` pairs.

    The shade of `shade` and the ring of `holder_ring`, side by side on the bed and centred in x and y,
    both standing on `z = 0`: the shade on its widest end, to be printed in vase mode, the ring on its
    own bottom, to be printed as it comes. The two are asked for the same sizes, because the ring hangs
    in the end of the shade it is printed with.
    """
    g = _geom(height, diameter, wall, preset, points, pattern, ribs, depth, rib_profile, facets,
              twist, socket, hole, spokes, clearance, lip, bed)
    return _on_bed([(tr("Lamp shade"), _loft(g["zs"], g["radii"])), (tr("Holder ring"), _ring(g))])


def sizes(height=140.0, diameter=120.0, wall=2.0, preset="drum", points=None, pattern="none",
          ribs=24, depth=3.0, rib_profile="sine", facets=12, twist=0.0, socket="e27", hole=None,
          spokes=4, clearance=CLEARANCE_DEFAULT, lip=LIP_DEFAULT, bed=None) -> dict:
    """The numbers a shade is made of, so a dialog can show them while they are turned.

    `height` is the height it prints at, `bottom` and `top` the diameters of its two openings as it
    stands - the wider one on the bed - `widest` the diameter of its widest point and `z_wide` the
    height that point is at, and `outline` the length of the wall's outline there. `hole` is the
    diameter of the hole of the holder ring, `ring` the diameter its rim stands at, `lip` the diameter
    the lip reaches to and `grams` what the pair weighs; `flipped` says whether the profile was turned
    over to stand on its widest end. Every number is clamped to what prints; anything but a number is
    a ValueError.
    """
    g = _geom(height, diameter, wall, preset, points, pattern, ribs, depth, rib_profile, facets,
              twist, socket, hole, spokes, clearance, lip, bed)
    row = g["radii"][int(g["radii"].argmax()) // g["samples"]]
    return {"height": g["height"], "diameter": g["diameter"], "wall": g["wall"],
            "preset": g["preset"], "pattern": g["pattern"], "ribs": g["ribs"],
            "rib_profile": g["rib_profile"], "facets": g["facets"], "depth": g["depth"],
            "twist": g["twist"], "socket": g["socket"], "spokes": g["spokes"],
            "clearance": g["clearance"], "hole": 2.0 * g["ring"]["hub_in"],
            "lip": 2.0 * g["ring"]["lip"], "points": g["drawn"],
            "bottom": 2.0 * max(g["r_bottom"], g["r_top"]),
            "top": 2.0 * min(g["r_bottom"], g["r_top"]),
            "widest": 2.0 * g["r_wide"], "z_wide": g["z_wide"],
            "outline": float(_perimeters(row[None, :])[0]),
            "ring": 2.0 * g["ring"]["outer"], "grams": _grams(g), "flipped": g["flipped"],
            "bed": g["bed"]}


def warnings(height=140.0, diameter=120.0, wall=2.0, preset="drum", points=None, pattern="none",
             ribs=24, depth=3.0, rib_profile="sine", facets=12, twist=0.0, socket="e27", hole=None,
             spokes=4, clearance=CLEARANCE_DEFAULT, lip=LIP_DEFAULT, bed=None) -> list:
    """What has to be said about a shade before it is printed, as lines of text.

    A wall that leans out by more than 45 degrees hangs in the air while it prints, and is named at the
    height where it leans most: no preset does that, but a profile drawn with points can. What is
    printed over a bulb is always said, because PLA goes soft long before a bulb does."""
    g = _geom(height, diameter, wall, preset, points, pattern, ribs, depth, rib_profile, facets,
              twist, bed=bed)
    return _lean(g) + [tr("Use an LED bulb only: PLA softens near 60 degrees.")]


def summary(height=140.0, diameter=120.0, wall=2.0, preset="drum", points=None, pattern="none",
            ribs=24, depth=3.0, rib_profile="sine", facets=12, twist=0.0, socket="e27", hole=None,
            spokes=4, clearance=CLEARANCE_DEFAULT, lip=LIP_DEFAULT, bed=None) -> dict:
    """What a shade comes to, as the dialog shows it while the numbers are turned.

    `rows` are the `(label, value)` pairs of the shade as it prints: its height, its two openings, its
    widest point and how long the outline of the wall is there, how it stands on the bed, what it weighs
    in filament and what has to be said about the bulb. `line` is the sentence under the fields,
    `warnings` every warning and `flipped` whether the profile was turned over to stand on its widest
    end.
    """
    g = _geom(height, diameter, wall, preset, points, pattern, ribs, depth, rib_profile, facets,
              twist, socket, hole, spokes, clearance, lip, bed)
    row = g["radii"][int(g["radii"].argmax()) // g["samples"]]
    outline = float(_perimeters(row[None, :])[0])
    grams = _grams(g)
    wide = tr("{d} mm at {z} mm").format(d=f"{2.0 * g['r_wide']:.1f}", z=f"{g['z_wide']:.0f}")
    rows = [(tr("Height"), f"{g['height']:.1f} mm"),
            (tr("Bottom opening"), f"{2.0 * max(g['r_bottom'], g['r_top']):.1f} mm"),
            (tr("Top opening"), f"{2.0 * min(g['r_bottom'], g['r_top']):.1f} mm"),
            (tr("Widest point"), wide),
            (tr("Outline at the widest point"), f"{outline:.0f} mm"),
            (tr("Print orientation"), (tr("turned over, the wide opening on the bed")
                                       if g["flipped"] else
                                       tr("the wide opening on the bed"))),
            (tr("Estimated filament"), tr("{n} g").format(n=f"{grams:.0f}")),
            # a shade is open at both ends: one spiral wall and no bottom under it
            (tr("Slicing"), tr("Vase mode, with a vase bottom of 0 layers (File > Slice… > "
                               "Extras)"))]
    warn = _lean(g) + [tr("Use an LED bulb only: PLA softens near 60 degrees.")]
    return dict(rows=rows + [(tr("Bulb"), warn[-1])], line=warn[-1], warnings=warn,
                flipped=g["flipped"], grams=grams, outline=outline, widest=2.0 * g["r_wide"],
                bottom=2.0 * max(g["r_bottom"], g["r_top"]),
                top=2.0 * min(g["r_bottom"], g["r_top"]), height=g["height"])
