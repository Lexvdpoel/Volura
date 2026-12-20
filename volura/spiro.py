"""Spirograph patterns for the laser: rosettes from rolling circles and guilloché rings.

No Qt in this module, so a pattern can be made, measured and tested on its own.

A spirograph is a pen in a hole of a rolling wheel that runs inside a fixed ring (a
hypotrochoid) or around it (an epitrochoid). The wheel and the ring have whole numbers
of teeth, and the pen sits at a distance `d` from the centre of the wheel, so every
tooth combination gives another rosette. The curve closes after `r / gcd(R, r)` turns
of the wheel, which is why the teeth matter: 96 and 36 teeth close after 3 turns and
give a rose with 8 lobes, while 199 and 198 teeth need 198 turns and a very long line.

A guilloché is the pattern of a banknote: rings whose radius waves up and down as they
go round, each ring a little out of step with the one before it.

Everything is in millimetres and centred on the origin; `trochoid()` and `guilloche()`
give closed polylines (the first point is not repeated) that the window puts on the
engrave layer in one undo step.
"""
from __future__ import annotations

import math

import numpy as np

from .i18n import tr

#: the largest chord error of a sampled curve, in mm
CHORD_ERROR = 0.05
#: the most points of one polyline: beyond that the pattern is far too busy to engrave
MAX_POINTS = 200000
#: the points of the first pass, per turn of the wheel; the curve is refined after that
START_PER_TURN = 40
#: the largest number of refinement passes over the same curve
MAX_PASSES = 24
#: the smallest and the largest number of teeth of the fixed ring
FIXED_TEETH_MIN = 10
FIXED_TEETH_MAX = 200
#: the smallest and the largest number of teeth of the rolling wheel
ROLL_TEETH_MIN = 2
ROLL_TEETH_MAX = 199
#: the most copies of one rosette, turned into each other
COPIES_MAX = 12
#: the smallest and the largest diameter of a pattern, in mm
DIAMETER_MIN = 10.0
DIAMETER_MAX = 600.0
#: the most waves and the most rings of a guilloché
WAVES_MAX = 120
RINGS_MAX = 60


def _curve(R: int, r: int, d: float, inside: bool):
    """The curve of the pen as a function of the angle `t` of the wheel (radians).

    Inside (hypotrochoid) the wheel runs in the ring: the pen is at
    `((R - r) cos t + d cos((R - r)/r t), (R - r) sin t - d sin((R - r)/r t))`.
    Outside (epitrochoid) it runs around the wheel, with `R + r` in place of `R - r`.
    """
    base = float(R - r) if inside else float(R + r)
    k = float(base) / float(r)

    def at(t):
        t = np.asarray(t, dtype=float)
        if inside:
            return np.column_stack([base * np.cos(t) + d * np.cos(k * t),
                                    base * np.sin(t) - d * np.sin(k * t)])
        return np.column_stack([base * np.cos(t) - d * np.cos(k * t),
                                base * np.sin(t) - d * np.sin(k * t)])

    return at


def _mid_parameters(t, span) -> np.ndarray:
    """The parameter halfway along every segment of the polyline, the last one closing
    back on the start of the curve at `span`."""
    return 0.5 * (t + np.concatenate([t[1:], [span]]))


def _chord_error(mid, pts) -> np.ndarray:
    """How far the true curve stands from the polyline, per segment: the distance of the
    point of the curve halfway along a segment to the chord of that segment.
    """
    a = pts
    b = np.vstack([pts[1:], pts[:1]]) - a
    length = np.einsum("ij,ij->i", b, b)
    u = np.einsum("ij,ij->i", mid - a, b) / np.where(length > 0.0, length, 1.0)
    off = mid - (a + np.clip(u, 0.0, 1.0)[:, None] * b)
    return np.hypot(off[:, 0], off[:, 1])


def _split(t, pts, at, bad, mid_t):
    """`t` and `pts` with a midpoint put in every segment that `bad` marks."""
    n = len(t)
    add = int(bad.sum())
    if n + add > MAX_POINTS:
        raise ValueError(tr("This pattern has too many loops: choose teeth with a larger "
                            "common divisor."))
    where = np.repeat(np.arange(n), 1 + bad)              # the segment of every new point
    start = np.arange(n) + np.concatenate([[0], np.cumsum(bad)[:-1]])
    is_mid = np.zeros(n + add, dtype=bool)
    is_mid[start[bad] + 1] = True
    new_t = np.where(is_mid, np.repeat(mid_t, 1 + bad), t[where])
    return new_t, at(new_t)


def trochoid(R, r, d, inside=True, tol=CHORD_ERROR) -> np.ndarray:
    """One closed trochoid, in mm and centred on the origin: the curve of a pen at a
    distance `d` from the centre of a wheel of `r` teeth that rolls inside (a
    hypotrochoid, `inside`) or around (an epitrochoid) a fixed ring of `R` teeth.

    The teeth are whole numbers and the curve closes after `r / gcd(R, r)` turns of the
    wheel; it is sampled finely enough that a chord of the polyline stays within `tol`
    mm of the curve, and comes back as one closed loop without the first point twice.
    A ValueError with a clear text comes when the wheel does not fit in the ring, when
    a tooth count or the pen distance is impossible, or when the pattern needs more
    than 200000 points - too many turns to engrave.
    """
    R, r, d = int(R), int(r), float(d)
    if R <= 0:
        raise ValueError(tr("The fixed ring needs at least 1 tooth."))
    if r <= 0:
        raise ValueError(tr("The rolling wheel needs at least 1 tooth."))
    if d < 0.0:
        raise ValueError(tr("The pen cannot stand at a negative distance from its wheel."))
    if inside and r >= R:
        raise ValueError(tr("A wheel that rolls inside a ring must have fewer teeth than the "
                            "ring."))
    tol = float(tol)
    if tol <= 0.0:
        raise ValueError(tr("The chord error must be larger than zero."))
    at = _curve(R, r, d, inside)
    turns = r // math.gcd(R, r)
    span = 2.0 * math.pi * turns
    t = np.linspace(0.0, span, min(MAX_POINTS // 4, max(64, START_PER_TURN * turns)),
                    endpoint=False)
    pts = at(t)
    for _ in range(MAX_PASSES):
        mid_t = _mid_parameters(t, span)
        mid = at(mid_t)
        bad = _chord_error(mid, pts) > tol
        if not bad.any():
            break
        t, pts = _split(t, pts, at, bad, mid_t)
    return np.ascontiguousarray(pts, dtype=float)


def scale_to(pts, diameter) -> np.ndarray:
    """`pts` scaled uniformly around the origin until its largest distance from the
    centre is `diameter / 2` mm: a pattern comes out at the size you asked for, and no
    bigger, whatever the teeth were.
    """
    pts = np.asarray(pts, dtype=float)
    diameter = float(diameter)
    if diameter <= 0.0:
        raise ValueError(tr("A pattern is between {lo:g} and {hi:g} mm wide.").format(
            lo=DIAMETER_MIN, hi=DIAMETER_MAX))
    if not len(pts):
        return pts.copy()
    reach = float(np.hypot(pts[:, 0], pts[:, 1]).max())
    if reach <= 0.0:
        return pts.copy()
    return np.ascontiguousarray(pts * (diameter / 2.0 / reach), dtype=float)


def lobes(R, r) -> int:
    """How many lobes the rosette of `R` and `r` teeth has: the radius of the curve is
    largest `R / gcd(R, r)` times over one closed curve, inside as well as outside.
    """
    return int(R) // math.gcd(int(R), int(r))


def rosette(R, r, d, diameter, copies=1, inside=True) -> list[np.ndarray]:
    """`copies` trochoids of the same size, every one turned a little further so they
    lie between each other: `360 / (copies x lobes)` degrees apart, `lobes` being the
    number of lobes of one curve. All get the same scale, so they stay the same size.
    """
    R, r = int(R), int(r)
    if R <= 0 or r <= 0:
        raise ValueError(tr("The teeth of a rosette are whole numbers of at least 1."))
    if inside and r >= R:
        raise ValueError(tr("A wheel that rolls inside a ring must have fewer teeth than the "
                            "ring."))
    copies = max(1, int(copies))
    loop = trochoid(R, r, d, inside=inside)
    reach = float(np.hypot(loop[:, 0], loop[:, 1]).max())
    factor = (float(diameter) / 2.0 / reach) if reach > 0.0 else 1.0
    step = 2.0 * math.pi / max(1, copies * lobes(R, r))
    out = []
    for i in range(copies):
        a = i * step
        c, s = math.cos(a), math.sin(a)
        turned = np.column_stack([loop[:, 0] * c - loop[:, 1] * s,
                                  loop[:, 0] * s + loop[:, 1] * c])
        out.append(np.ascontiguousarray(turned * factor, dtype=float))
    return out


def guilloche(diameter, waves=24, amplitude=3.0, rings=8, spacing=1.5, phase=0.5) -> \
        list[np.ndarray]:
    """A guilloché: `rings` closed wavy rings around the origin, each `spacing` mm
    inside the one before it, every ring a fraction `phase` of a wave further on.

    Ring `k` has the base radius `diameter/2 - amplitude - k x spacing` and its radius
    waves between `base - amplitude` and `base + amplitude` with `waves` waves over one
    turn. A ValueError says so when the innermost ring would be smaller than its own
    wave: fewer rings, less spacing or a larger diameter.
    """
    diameter = float(diameter)
    waves, rings = max(1, int(waves)), max(1, int(rings))
    amplitude, spacing = float(amplitude), float(spacing)
    if diameter <= 0.0:
        raise ValueError(tr("A pattern is between {lo:g} and {hi:g} mm wide.").format(
            lo=DIAMETER_MIN, hi=DIAMETER_MAX))
    if amplitude <= 0.0:
        raise ValueError(tr("The waves of a guilloché must have an amplitude larger than zero."))
    if spacing < 0.0:
        raise ValueError(tr("The space between the rings cannot be negative."))
    inner = diameter / 2.0 - amplitude - (rings - 1) * spacing
    if inner <= amplitude:
        raise ValueError(tr("The innermost ring is too small: use fewer rings, less space "
                            "between them or a larger diameter."))
    out = []
    for k in range(rings):
        base = diameter / 2.0 - amplitude - k * spacing
        shift = k * float(phase) * 2.0 * math.pi / waves
        # how far the curve of a wavy circle can leave a chord: its sharpest bend, from
        # rho(t) = base + amplitude sin(waves t) and its first and second derivative
        bend = base + amplitude * (1.0 + waves * waves) + 2.0 * amplitude * waves
        step = math.sqrt(8.0 * CHORD_ERROR / max(bend, 1e-12))
        n = min(20000, max(72, int(math.ceil(2.0 * math.pi / max(step, 1e-9)))))
        t = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
        radius = base + amplitude * np.sin(waves * t + shift)
        out.append(np.ascontiguousarray(np.column_stack([radius * np.cos(t),
                                                         radius * np.sin(t)]), dtype=float))
    return out


def path_length(pts) -> float:
    """The length of a closed polyline in mm: its last point joins its first."""
    q = np.asarray(pts, dtype=float)
    if len(q) < 2:
        return 0.0
    step = np.vstack([q[1:], q[:1]]) - q
    return float(np.hypot(step[:, 0], step[:, 1]).sum())


def pattern(kind, **opts) -> list[np.ndarray]:
    """The polylines of one spirograph pattern, by name: "hypo" and "epi" for a
    hypotrochoid rosette and an epitrochoid rosette (with `R`, `r`, `d`, `diameter` and
    `copies`), "guilloche" for the rings of a banknote (with `diameter`, `waves`,
    `amplitude`, `rings`, `spacing` and `phase`).
    """
    kind = str(kind or "").lower()
    if kind in ("hypo", "epi"):
        return rosette(R=opts.get("R", 96), r=opts.get("r", 36), d=opts.get("d", 24.0),
                       diameter=opts.get("diameter", 100.0), copies=opts.get("copies", 1),
                       inside=(kind == "hypo"))
    if kind == "guilloche":
        return guilloche(diameter=opts.get("diameter", 100.0), waves=opts.get("waves", 24),
                         amplitude=opts.get("amplitude", 3.0), rings=opts.get("rings", 8),
                         spacing=opts.get("spacing", 1.5), phase=opts.get("phase", 0.5))
    raise ValueError(tr("A spirograph pattern is a rosette inside a ring, a rosette around a "
                        "wheel or guilloché rings."))