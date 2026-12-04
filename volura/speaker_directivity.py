"""
Analytic directivity of a loudspeaker top (no Qt, numpy only).

Every driver is described by its acoustic centre in the cabinet and a simple
analytic pattern: the woofer is a rigid circular piston in a baffle, a horn
mouth a rectangular piston of its own size and the waveguide follows its
coverage angles - constant directivity above its control frequency, the mouth
as a piston below it.  The complex on-axis response of each branch (crossover
filters and the acoustic-centre delay included) is handed in as ``pressure``,
so the interference between the drivers - the lobing of the crossover in the
vertical plane - follows from the geometry alone.

Coordinates: ``x`` to the right seen from the listener, ``y`` towards the
listener (the baffle normal), ``z`` up, all in metres.  Angles are degrees
away from the baffle normal, in the horizontal (``"h"``) or vertical (``"v"``)
plane; the phase of every source is measured relative to its on-axis path, so
that summing the sources at 0 degrees gives exactly their on-axis sum.

The cosine of the angle is signed, so the two hemispheres are told apart: a
source that knows the front of its cabinet (``front`` in its dictionary, the
outer size in metres) radiates in front of that front only, and behind it the
direct wave is replaced by the ring of edge sources of `speaker_baffle` - half
the level far below the step of the front, and little left far above it.  A
source without a front stays in the infinite baffle the patterns above describe.
A waveguide source can also carry a ``roll``, the radius in metres of the
quarter round that turns its mouth back; that radius is the roundover of its
edge and is used the way `speaker_baffle` uses a router roundover.

`top_sources` builds those sources from a `speaker_top.Design` and `lobe_tilt`
reads the angle of the resulting lobe; both know about `speaker_top`, nothing
else here does.
"""

import math

import numpy as np

SOUND_SPEED = 343.0  # m/s, dry air at 20 C

#: x where 2 J1(x) / x == 0.5, i.e. 6.02 dB down (-6 dB beam edge of a piston)
MINUS_6_DB_ARG = 2.2150893677242305
#: x where 2 J1(x) / x == 1/sqrt(2), i.e. the half-power point
HALF_POWER_ARG = 1.6163399483107102
#: the ring of the edges of a front far below its step, as a fraction of the on-axis
#: pressure of a piston in an infinite baffle (`speaker_baffle.rear` answers this)
LF_BELOW_STEP = 0.5


def _j1(x):
    """Bessel function of the first kind, order 1, for real x.

    The power series below x = 8 and the asymptotic expansion of Hankel above
    it; the two overlap smoothly and together stay far below 1e-6 absolute.
    """
    x = np.asarray(x, dtype=float)
    out = np.zeros(x.shape, dtype=float)
    ax = np.abs(x)
    small = ax <= 8.0
    if np.any(small):
        t = ax[small] / 2.0
        term = t.copy()                      # m = 0: (x/2)^1 / (0! 1!)
        acc = term.copy()
        for m in range(1, 60):               # term_m = term_(m-1) * -t^2/(m (m+1))
            term = -term * t * t / (m * (m + 1.0))
            acc = acc + term
        out[small] = acc
    if np.any(~small):
        u = ax[~small]
        w = 8.0 * u
        mu = 4.0                             # (2 nu)^2 with nu = 1
        f = np.ones(u.shape)
        num = np.ones(u.shape)
        for k in range(1, 7):
            num = num * (mu - (2 * k - 1) ** 2) * (mu - (2 * k + 1) ** 2)
            f = f + (-1.0) ** k * num / (math.factorial(2 * k) * w ** (2 * k))
        g = np.zeros(u.shape)
        num = np.ones(u.shape)
        for k in range(1, 7):
            num = num * (mu - (2 * k - 1) ** 2)
            g = g + (-1.0) ** (k - 1) * num / (math.factorial(2 * k - 1) * w ** (2 * k - 1))
        phase = u - 0.75 * math.pi
        out[~small] = np.sqrt(2.0 / (math.pi * u)) * (f * np.cos(phase) - g * np.sin(phase))
    return np.sign(x) * out


def piston(ka_sin):
    """Directivity of a rigid circular piston in an infinite baffle.

    ``ka_sin`` is k a sin(theta); the pattern is 2 J1(x) / x, 1 on axis.
    """
    x = np.asarray(ka_sin, dtype=float)
    out = np.ones(x.shape, dtype=float)
    big = np.abs(x) > 1e-9
    if np.any(big):
        out[big] = 2.0 * _j1(x[big]) / x[big]
    small = ~big
    if np.any(small):                        # Taylor series, keeps the slope right
        x2 = x[small] * x[small]
        out[small] = 1.0 - x2 / 8.0 + x2 * x2 / 192.0
    return out


def _sinc_pattern(arg):
    """sin(arg / 2) / (arg / 2), the pattern of one side of a rectangular mouth."""
    return np.sinc(np.asarray(arg, dtype=float) / (2.0 * math.pi))


def rect_piston(kw_sin, kh_sin):
    """Directivity of a rectangular piston of width w and height h.

    ``kw_sin`` and ``kh_sin`` are k w sin(theta) and k h sin(theta); the
    pattern is the product of the two sinc patterns of the sides.
    """
    return _sinc_pattern(kw_sin) * _sinc_pattern(kh_sin)


def _pressure(source, n_freq):
    p = source.get("pressure")
    if p is None:
        return np.ones(n_freq, dtype=complex)
    p = np.atleast_1d(np.asarray(p, dtype=complex))
    if p.size == 1:
        p = np.full(n_freq, p.item(), dtype=complex)
    if p.size != n_freq:
        raise ValueError("pressure has %d values, expected %d" % (p.size, n_freq))
    return p


def _roll_in(freqs, f_control):
    """How far the directivity of a waveguide has rolled in: 0 far below its
    control frequency, 1 far above it."""
    f_control = float(f_control or 0.0)
    if f_control <= 0.0:
        return np.ones(np.shape(freqs), dtype=float)
    x = np.asarray(freqs, dtype=float) / f_control
    x2 = x * x
    return x2 / np.sqrt(1.0 + x2 * x2)


def _axis_factor(source, k, freqs, sine, coverage, mouth):
    """Pattern of a waveguide along one axis.

    The mouth acts as a strip piston at low frequency; above the control
    frequency the guide is constant directivity with its -6 dB angle at the
    coverage angle, and in between the two blend smoothly.
    """
    try:
        cov = float(coverage)
    except (TypeError, ValueError):
        cov = 0.0
    if not 0.0 < cov < 179.0:                # no usable coverage angle: open
        return np.ones(k.shape, dtype=float)
    constant = MINUS_6_DB_ARG / math.sin(math.radians(cov) / 2.0)
    mouth_part = np.abs(_sinc_pattern(k * float(mouth or 0.0) * sine))
    guide_part = np.abs(piston(constant * sine))
    roll = np.clip(_roll_in(freqs, source.get("f_control")), 0.0, 1.0)
    return (np.power(np.maximum(mouth_part, 1e-9), 1.0 - roll)
            * np.power(np.maximum(guide_part, 1e-9), roll))


def _directivity(source, k, freqs, sin_h, sin_v):
    """Real directivity factor of one source for directions (sin_h, sin_v)."""
    kind = str(source.get("kind", "point")).lower()
    if kind == "piston":
        a = float(source.get("radius") or 0.0)
        return piston(k * a * np.sqrt(sin_h ** 2 + sin_v ** 2))
    if kind == "rect":
        w = float(source.get("w") or 0.0)
        h = float(source.get("h") or 0.0)
        return rect_piston(k * w * sin_h, k * h * sin_v)
    if kind == "waveguide":
        w = float(source.get("w") or 0.0)
        h = float(source.get("h") or 0.0)
        if not w and not h:
            r = float(source.get("radius") or 0.0)
            w = h = 2.0 * r
        if not w:
            w = h
        if not h:
            h = w
        cov_h = source.get("coverage_h")
        cov_v = source.get("coverage_v", cov_h)
        if cov_h is None and cov_v is None:
            cov_h = cov_v = 0.0
        if cov_h is None:
            cov_h = cov_v
        if cov_v is None:
            cov_v = cov_h
        return (_axis_factor(source, k, freqs, sin_h, cov_h, w)
                * _axis_factor(source, k, freqs, sin_v, cov_v, h))
    return np.ones(k.shape, dtype=float)


def _edge_piston(source):
    """The size of a source as a piston, in m, for the edge ring of the front.

    The ring starts where the wave of the driver reaches the edge and carries the piston
    factor of that wave; a waveguide has no piston, so its mouth stands in for it.
    """
    r = float(source.get("radius") or 0.0)
    if r > 0.0:
        return r
    w = float(source.get("w") or 0.0)
    h = float(source.get("h") or 0.0)
    return math.sqrt(w * h / math.pi) if w > 0.0 and h > 0.0 else 0.0


def _blocks_back(source):
    """True if the source knows a front big enough to stop the direct ray behind it.

    A front of no size blocks nothing, and the source is left in the infinite baffle the
    patterns describe instead of going silent behind the cabinet.
    """
    front = source.get("front") or {}
    return (float(front.get("width") or 0.0) > 0.0
            and float(front.get("height") or 0.0) > 0.0)


def _ring_behind(source, freqs, distance, angles_deg):
    """Complex ring of the edges behind the cabinet, [direction, frequency].

    `speaker_baffle.rear` answers the ring as a fraction of the pressure a piston in an
    infinite baffle makes on axis, and far below the step of the front that ring is a half
    of it.  The branch pressures of `speaker_top` are referred to their own on-axis curve,
    which carries no baffle step, so the ring is divided by that half: far below the step
    the level behind the box becomes the level in front - there a box really does sound the
    same way in every direction - and far above it only the ring of the edges is left.  The
    ring keeps the phase of its own way round the box, so it is not shifted by the phase of
    the direct ray it stands in for.

    A rounded waveguide mouth gets a ``roll``: the ring fades above ``c / (2 pi r)`` by the
    same `speaker_baffle` weighting from Vanderkooy's ring of edge sources (JAES 39-6,
    1991) that softens the diffraction of a router roundover on the front.
    """
    from volura import speaker_baffle as baffle

    front = source.get("front") or {}
    w = 1000.0 * float(front.get("width") or 0.0)
    h = 1000.0 * float(front.get("height") or 0.0)
    freqs = np.atleast_1d(np.asarray(freqs, dtype=float))
    if w <= 0.0 or h <= 0.0:
        return np.zeros((np.size(angles_deg), freqs.size), dtype=complex)
    # the place on the front: the depth of a recessed driver is not part of it, and a
    # driver that the layout put outside the front is heard at the edge it is closest to
    x = min(max(1000.0 * float(source.get("x") or 0.0), -0.5 * w), 0.5 * w)
    y = float(source.get("z") or 0.0) + float(front.get("z") or 0.0)
    y = min(max(1000.0 * y, -0.5 * h), 0.5 * h)
    a = 1000.0 * _edge_piston(source)
    edge = max(1000.0 * float(front.get("edge") or 0.0),
               1000.0 * float(source.get("roll") or 0.0))
    return baffle.rear(w, h, x, y, a, freqs, distance, angles_deg, edge) / LF_BELOW_STEP


def response(sources, freqs, sin_h, sin_v, distance=2.0, cos_t=None):
    """Complex pressure of the sources in arbitrary directions.

    ``sin_h`` and ``sin_v`` are the sines of the horizontal and vertical angle
    of every direction (arrays with a leading direction axis), ``freqs`` the
    frequencies in Hz; returns a complex array [direction, frequency].

    ``cos_t`` is the cosine of the angle with the baffle normal, negative behind the
    front.  Left out, every direction is taken in front of the baffle, which is what the
    patterns of a source in an infinite baffle describe; handed in, a source that knows a
    usable ``front`` goes quiet behind the cabinet and only the ring of the edges is left.
    """
    freqs = np.atleast_1d(np.asarray(freqs, dtype=float))
    sin_h = np.atleast_1d(np.asarray(sin_h, dtype=float)).reshape(-1, 1)
    sin_v = np.atleast_1d(np.asarray(sin_v, dtype=float)).reshape(-1, 1)
    if cos_t is None:
        cos_t = np.sqrt(np.clip(1.0 - sin_h ** 2 - sin_v ** 2, 0.0, None))
    else:
        cos_t = np.atleast_1d(np.asarray(cos_t, dtype=float)).reshape(-1, 1)
    k = 2.0 * math.pi * freqs / SOUND_SPEED
    distance = max(float(distance), 1e-6)
    back = np.flatnonzero(cos_t[:, 0] < 0.0)
    out = np.zeros((sin_h.shape[0], freqs.size), dtype=complex)
    for source in sources or ():
        pressure = _pressure(source, freqs.size)
        direct = _directivity(source, k, freqs, sin_h, sin_v)
        excess = (float(source.get("x") or 0.0) * sin_h
                  + float(source.get("y") or 0.0) * (cos_t - 1.0)
                  + float(source.get("z") or 0.0) * sin_v)
        term = pressure * direct * np.exp(1j * k * excess)
        if back.size and _blocks_back(source):
            # behind a front of some size the cabinet stops the direct ray, and the
            # listener is heard from the back axis: 180 degrees minus the angle from the
            # front.  A source that knows no front, or a front of no size, stays in the
            # infinite baffle its patterns describe and radiates behind as it does in front
            theta = np.degrees(np.arccos(np.clip(cos_t[back, 0], -1.0, 1.0)))
            term = term.copy()
            term[back] = 0.0
            term[back] += pressure * _ring_behind(source, freqs, distance, 180.0 - theta)
        out += term
    return out / distance


def field(sources, freqs, angles_deg, plane="h", distance=2.0):
    """Complex pressure [angle, frequency] of the top in a principal plane.

    ``angles_deg`` are degrees away from the baffle normal in ``plane``
    (``"h"`` or ``"v"``), ``distance`` the listening distance in metres.
    """
    plane = str(plane).lower()
    if plane not in ("h", "v"):
        raise ValueError("plane must be 'h' or 'v', got %r" % (plane,))
    ang = np.radians(np.atleast_1d(np.asarray(angles_deg, dtype=float)))
    sine, cosine = np.sin(ang), np.cos(ang)
    if plane == "h":
        return response(sources, freqs, sine, np.zeros_like(sine), distance, cosine)
    return response(sources, freqs, np.zeros_like(sine), sine, distance, cosine)


def _sphere_dirs(steps=36):
    """Direction cosines of a coarse but evenly spaced sphere of directions.

    The third array is the cosine with the baffle normal, which tells the two hemispheres
    apart: the sines alone would make a direction behind the cabinet the mirror of one in
    front of it.
    """
    steps = max(int(steps), 4)
    mu = (np.arange(steps) + 0.5) * (2.0 / steps) - 1.0     # cos(theta)
    sin_el = np.repeat(np.sqrt(np.clip(1.0 - mu ** 2, 0.0, None)), steps)
    az = np.tile((np.arange(steps) + 0.5) * (2.0 * math.pi / steps), steps)
    return sin_el * np.cos(az), sin_el * np.sin(az), np.repeat(mu, steps)


def power(sources, freqs, distance=2.0, steps=72):
    """Relative sound power level per frequency, dB.

    The mean square pressure over a coarse sphere times the area of that
    sphere; the reference is that of the on-axis responses, so only
    differences between designs are meaningful.
    """
    sin_h, sin_v, cos_t = _sphere_dirs(steps)
    p = response(sources, freqs, sin_h, sin_v, distance, cos_t)
    mean_sq = np.mean(np.abs(p) ** 2, axis=0)
    return 10.0 * np.log10(4.0 * math.pi * (distance ** 2) * mean_sq + 1e-300)


def on_axis(sources, freqs, distance=2.0):
    """Complex pressure straight ahead, [frequency]."""
    return response(sources, freqs, np.zeros(1), np.zeros(1), distance)[0]


def di(sources, freqs, distance=2.0, steps=72):
    """Directivity index per frequency in dB: on axis minus the spherical mean."""
    sin_h, sin_v, cos_t = _sphere_dirs(steps)
    p = response(sources, freqs, sin_h, sin_v, distance, cos_t)
    mean_sq = np.mean(np.abs(p) ** 2, axis=0)
    on_sq = np.abs(on_axis(sources, freqs, distance)) ** 2
    return 10.0 * np.log10(on_sq + 1e-300) - 10.0 * np.log10(mean_sq + 1e-300)


def front_of_top(design):
    """The outer front of a finished top, in the plain numbers `speaker_baffle` wants.

    ``width`` and ``height`` are the outer size of the front in metres and ``edge`` the
    roundover the router cuts - a chamfer is not a roundover, so it gives 0.  ``z`` is the
    height of the origin of the source coordinates of `top_sources`, the centre of the
    waveguide, above the centre of that front: the ring of the edges cares where on the
    front a driver sits, and the waveguide is not in the middle of it.
    """
    from volura import speaker_top as st

    d = st.clamp(design)
    cab = st.cabinet(d)
    w, _depth, h = (float(v) for v in cab["outer"])
    _iw, _id, ih = (float(v) for v in cab["inner"])
    wall = 0.5 * max(0.0, h - ih)             # the inner box sits between the panels
    cy = float(cab["cd_center"][1])
    return {"width": w / 1000.0, "height": h / 1000.0,
            "edge": (max(0.0, float(d.edge_r)) if d.edge == "round" else 0.0) / 1000.0,
            "z": (wall + cy - 0.5 * h) / 1000.0}


def top_sources(design, freqs=None, volts=1.0):
    """The sources of a finished top, for `field`, `power` and `di`.

    ``design`` is a `speaker_top.Design`; the answer is one waveguide of the mouth the
    design really prints and one piston per woofer of the box, every one at its place on
    the baffle in the coordinates of this module and with the complex pressure of its
    branch at one metre of ``volts`` volts.  The branch pressures are those of
    `speaker_top`: crossover, subsonic filter and the delay of the horn driver behind the
    baffle included, so the sum straight ahead is the on-axis curve of the top itself.
    That delay is in the pressure and not in the places: both acoustic centres are put in
    the plane of the front, the woofer as deep behind it as the recess of the design.
    Every source also carries the front of the box under ``front``, so that `field`,
    `power` and `di` hear the cabinet stop the direct wave behind it.  The waveguide
    carries its mouth roll under ``roll``, in metres, for the rounded edge of that mouth.
    """
    from volura import speaker_top as st

    d = st.clamp(design)
    f = np.atleast_1d(np.asarray(st.frequencies() if freqs is None else freqs, dtype=float))
    v = max(0.0, float(volts))
    net = st.network(f, d, True)
    lo = st.woofer_pressure(d, f) * net["h_lp"] * v
    hi = st.cd_pressure(d, f) * net["h_hp"] * v
    if d.order == "LR2":
        hi = -hi                                  # the horn branch plays in reverse
    cab = st.cabinet(d)
    bw = float(cab["inner"][0])
    cx, cy = (float(t) for t in cab["cd_center"])
    wg = st.waveguide(d)
    front = front_of_top(d)
    out = [{"kind": "waveguide", "w": wg["mouth_w"] / 1000.0, "h": wg["mouth_h"] / 1000.0,
            "coverage_h": d.th_h, "coverage_v": d.th_v, "f_control": d.f_ctrl_used,
            "roll": max(0.0, float(d.wg_roll)) / 1000.0,
            "x": (cx - 0.5 * bw) / 1000.0, "z": 0.0, "front": front, "pressure": hi}]
    places = [tuple(float(t) for t in place) for place in (cab["layout"].get("drivers") or [])]
    if not places:                                # a box that came without a place
        lower = float(cab["layout"].get("lower_height") or 0.0)
        places = [(0.5 * bw, 0.5 * lower)]
    radius = math.sqrt(max(0.0, float(d.driver.sd)) * 1e-4 / math.pi)
    for place in places:                          # the group pressure, shared over the cones
        px, py = place
        out.append({"kind": "piston", "radius": radius, "x": (px - 0.5 * bw) / 1000.0,
                    "y": -max(0.0, d.recess) / 1000.0, "z": (py - cy) / 1000.0,
                    "front": front, "pressure": lo / len(places)})
    return out


def lobe_tilt(design, freq=None, sources=None, limit=60.0):
    """Degrees, the way the lobe of a top leans in the vertical plane.

    At the crossover the two branches are of equal weight and their centres are about a
    wavelength apart, so the sum leans towards the branch that sounds later; with the
    horn driver behind the baffle that is the top, and the listening axis is a few degrees
    above the normal of the front.  `lobe_tilt` is the angle of the maximum of the vertical
    response at the crossover frequency, positive upwards and 0 when there is nothing to
    sum.
    """
    f = float(freq) if freq is not None else 0.0
    if sources is None:
        if design is None:
            return 0.0
        from volura import speaker_top as st

        d = st.clamp(design)
        f = d.fx_used if freq is None else max(0.0, float(freq))
        sources = top_sources(d, [f])
    span = abs(float(limit))
    ang = np.linspace(-span, span, 2 * int(20.0 * span) + 1)
    p = np.abs(field(sources, [f], ang, "v"))[:, 0]
    if p.size == 0 or not np.any(p > 0.0) or not np.isfinite(p).all():
        return 0.0
    return float(ang[int(np.argmax(p))])
