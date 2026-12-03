"""The effect of the edges of a cabinet front on the response of a driver.

The model is the classic ring of edge sources (Vanderkooy, "A simple theory of
cabinet edge diffraction", JAES 39-6, 1991): the piston in the flat front sends
a wave to the outline of that front, and every point of that outline radiates
an inverted, delayed copy of it with half the amplitude, the factor of the
half-plane edge.  diffraction() works out that ring in delay bins, so that a
front of any size costs one matrix product instead of one sum over the outline
per frequency.  The step and its ripple are where the geometry puts them; the
115/W rule of thumb of speaker_top lands within about half an octave of it.

edge_radius_mm is the roundover the router cuts: it spreads the edge sources
over a range of extra ways about the radius wide, which softens that ripple
above c / (2 * pi * r).

rear() answers the same ring without the direct wave: behind the front of the
cabinet that wave is blocked and only the diffracted ring arrives, half the
on-axis pressure far below the baffle step and little left far above it.

No Qt here: the cabinet geometry comes in as plain numbers, or is read from the cabinet of a
design by for_box() and for_top().
"""

import math

import numpy as np

C = 343.0  # m/s, the speed of sound used by the loudspeaker models
STEP_K = 115.0  # Hz m, the baffle step of a front W metres wide lies near 115 / W
#: m, the listening distance the effect of a real cabinet is worked out at: on the axis, where
#: a cabinet is heard
EFFECT_DISTANCE = 2.0
#: Hz, the band over which model_step walks the curve of a cabinet
STEP_LO, STEP_HI = 20.0, 3000.0
#: dB the models of part 1 and of the top give a driver that stands on a hard floor: the wave and
#: its image below that floor, in phase.  floor_bounce_db counts that as well, so a cabinet whose
#: model already sits in a half space has to be brought back by it before the two are compared
HALF_SPACE_DB = 20.0 * math.log10(2.0)
#: times the rule step of a front above which its curve has the plateau of the free field back;
#: model_db widens a band that stops lower than that
HIGH_FACTOR = 8.0
#: the fronts whose curve model_db has worked out, so that a dialog that asks for the same front
#: again on every keystroke does not pay for the ring of edges twice
_MODEL_CACHE: dict = {}
#: the same for model_complex, which wants the wave and not the dB of it
_WAVE_CACHE: dict = {}
MODEL_CACHE_MAX = 24


def _piston(x):
    """2*J1(x)/x, the directivity of a rigid piston, x = k*a*sin(theta)."""
    x = np.abs(np.asarray(x, dtype=float))
    out = np.ones_like(x)
    mid = (x >= 1e-6) & (x <= 12.0)
    xm = x[mid]
    t = (0.5 * xm) ** 2
    term = np.ones_like(xm)
    s = np.ones_like(xm)
    for m in range(1, 22):  # power series, converges well below x = 12
        term = term * (-t / m) / (m + 1.0)
        s = s + term
    out[mid] = s
    big = x > 12.0  # asymptotic expansion, good to ~1e-6 from x = 12 on
    xb = x[big]
    mu = 4.0
    chi = xb - 0.75 * np.pi
    f = 1.0 - (mu - 1.0) * (mu - 9.0) / (2.0 * (8.0 * xb) ** 2)
    g = ((mu - 1.0) / (8.0 * xb)
         - (mu - 1.0) * (mu - 9.0) * (mu - 25.0) / (6.0 * (8.0 * xb) ** 3))
    out[big] = (2.0 / xb) * np.sqrt(2.0 / (np.pi * xb)) * (np.cos(chi) * f - np.sin(chi) * g)
    return out


def _outline(width, height, ds):
    """Points and unit tangents of the front, about ds metres apart.

    The outline is walked counterclockwise, so that (ty, -tx) is the normal that
    points away from the front.
    """
    hw, hh = 0.5 * width, 0.5 * height
    parts = [
        (width, np.array([-hw, -hh]), np.array([1.0, 0.0])),
        (height, np.array([hw, -hh]), np.array([0.0, 1.0])),
        (width, np.array([hw, hh]), np.array([-1.0, 0.0])),
        (height, np.array([-hw, hh]), np.array([0.0, -1.0])),
    ]
    total = sum(p[0] for p in parts)
    ds = max(ds, total / 800.0)  # a huge front needs no million edge sources
    n = max(int(np.ceil(total / ds)), 8)
    step = total / n
    u = (np.arange(n) + 0.5) * step  # the midpoints of n equal pieces of outline
    ends = np.cumsum([p[0] for p in parts])
    idx = np.searchsorted(ends, u, side="right")
    pos = np.empty((n, 2))
    tan = np.empty((n, 2))
    for i, (length, anchor, way) in enumerate(parts):
        take = idx == i
        if not np.any(take):
            continue
        along = u[take] - (0.0 if i == 0 else ends[i - 1])
        pos[take] = anchor + along[:, None] * way
        tan[take] = way
    return pos, tan, step


def _shelf(freqs, step):
    """The first-order baffle shelf: 0.5 far below step, 1 far above it, 3 dB
    down at step; the same shelf as speaker_top, but from a plain width."""
    f = np.maximum(np.asarray(freqs, dtype=float), 1e-12)
    wa = 2.0 * math.pi * step / math.sqrt(2.0)
    s = 2j * math.pi * f
    return (s + wa) / (s + 2.0 * wa)


def _delay_bins(path, g, lam):
    """The ring of edge sources as one weight per extra way, so that the sum over
    the outline is the short sum over the delays."""
    width = lam / 3.0
    lo = float(path.min())
    span = float(path.max()) - lo
    width = max(width, span / 768.0)  # no front is worth more than a few thousand bins
    nb = int(np.ceil(span / width)) + 1
    bins = np.minimum(((path - lo) / width).astype(np.int64), nb - 1)
    ways = lo + (np.arange(nb) + 0.5) * width
    return np.bincount(bins, weights=g, minlength=nb).astype(float), ways, width


def _smooth_delays(weights, width, edge):
    """A roundover spreads the edge sources over a range of extra ways about the
    radius wide; in the delay bins that is a Gaussian of that width."""
    if edge <= 0.0:
        return weights
    sigma = edge / width
    if sigma < 0.25:
        return weights
    radius = int(min(math.ceil(3.0 * sigma), max(len(weights) - 1, 1)))
    if radius < 1:
        return weights
    x = np.arange(-radius, radius + 1, dtype=float)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    out = np.convolve(weights, k / k.sum(), mode="full")
    return out[radius:radius + len(weights)]


def _piston_ratio(k, radius, sin_theta):
    """The piston directivity of the edge rays, divided by that of the direct ray.

    The directivity of a piston has zeroes; when the direct ray happens to sit on
    one of them the ratio is not a useful number, so those points are kept finite
    with the sign they approach.
    """
    den = _piston(k * radius * abs(float(sin_theta)))
    den = np.where(np.abs(den) < 1e-12, np.copysign(1e-12, den), den)
    return _piston(k * radius) / (4.0 * np.pi * den)


def diffraction(width_mm, height_mm, x_mm, y_mm, radius_mm, freqs, distance=2.0,
                angle_deg=0.0, edge_radius_mm=0.0):
    """The cabinet's effect on the response, complex, one value per frequency.

    width_mm, height_mm  the outer size of the flat front, in mm
    x_mm, y_mm           the driver centre on that front, from its centre, in mm
    radius_mm            the piston radius a in mm (from Sd), 0 for a point source
    freqs                the frequencies in Hz; an empty list gives an empty answer
    distance             the listening distance in m, angle_deg from the front normal
    edge_radius_mm       the roundover of the front edge, in mm

    The result is 0.5 (-6 dB) far below the baffle step of the front and 1
    (0 dB) far above it; the phase is the phase the cabinet adds to the wave.
    """
    freqs = np.atleast_1d(np.asarray(freqs, dtype=float))
    width, height = float(width_mm) / 1000.0, float(height_mm) / 1000.0
    radius = float(radius_mm) / 1000.0
    edge = float(edge_radius_mm) / 1000.0
    dist = float(distance)
    if width <= 0.0 or height <= 0.0:
        raise ValueError("the front of the cabinet has to have a size")
    if dist <= 0.0:
        raise ValueError("the listening distance has to be positive")
    if radius < 0.0 or edge < 0.0:
        raise ValueError("a radius cannot be negative")
    if np.any(~np.isfinite(freqs)) or np.any(freqs < 0.0):
        raise ValueError("the frequencies have to be zero or positive")
    edge = min(edge, 0.5 * min(width, height))  # a roundover cannot eat the front
    x0, y0 = float(x_mm) / 1000.0, float(y_mm) / 1000.0
    if abs(x0) > 0.5 * width or abs(y0) > 0.5 * height:
        raise ValueError("the driver has to be on the front of the cabinet")
    if freqs.size == 0:
        return np.empty(0, dtype=complex)
    fmax = float(np.max(freqs))
    if fmax <= 0.0:
        return np.full(freqs.shape, 0.5 + 0.0j)
    lam = C / fmax
    # an edge source every few mm, coarser only when the wavelengths are long
    pos, tan, ds = _front_outline(width, height, lam)
    sx, sy = pos[:, 0] - x0, pos[:, 1] - y0
    s = np.sqrt(sx * sx + sy * sy)
    np.maximum(s, 1e-4, out=s)  # the driver sitting right on the edge
    nx, ny = tan[:, 1], -tan[:, 0]  # outward normal: the sine of the ray on the edge
    # the share of the perimeter as seen from the driver, the 1/s of its wave
    share = np.abs(sx * nx + sy * ny) * ds / (s * s)
    theta = np.deg2rad(float(angle_deg))
    sin_theta = math.sin(theta)
    cos_theta = math.cos(theta)
    rl = np.sqrt((pos[:, 0] - (x0 + dist * sin_theta)) ** 2
                 + (pos[:, 1] - y0) ** 2
                 + (dist * cos_theta) ** 2)
    # an edge radiates round itself, so also to a listener beside the front (Vanderkooy's
    # edge sources are omnidirectional); only the 1/r of the way to the listener counts
    g = share * (dist / rl)
    path = s + rl - dist  # the extra way of the diffracted wave, phase reference
    weights, ways, bin_width = _delay_bins(path, g, lam)
    if edge > 0.0:
        weights = _smooth_delays(weights, bin_width, edge)
    k = 2.0 * np.pi * freqs / C
    piston = _piston_ratio(k, radius, sin_theta)
    # the ring as it is: its delays are the real extra ways, so the step and the ripple land
    # where the geometry puts them; 115/W is a rule of thumb and is not forced on it
    ring = np.exp(-1j * k[:, None] * ways[None, :]) @ weights
    response = 1.0 - ring * piston
    if edge > 0.0:
        # a roundover takes the ripple away above c / (2 pi r): there the ring fades to the
        # smooth shelf of the same front
        step = step_frequency(width_mm, height_mm)
        shelf = _shelf(freqs, step)
        fade = 1.0 / (1.0 + (np.maximum(freqs, 0.0) / (C / (2.0 * math.pi * edge))) ** 2)
        mag = np.abs(shelf) ** (1.0 - fade) * np.maximum(np.abs(response), 1e-12) ** fade
        with np.errstate(divide="ignore", invalid="ignore"):
            phase = np.where(np.abs(response) > 1e-12, response / np.abs(response), 1.0 + 0.0j)
        return mag * phase
    return response


#: the outlines walked before, keyed on the front and on the sampling its wavelength asks for
_OUTLINES: dict = {}


def _front_outline(width, height, lam):
    """Points and unit tangents of the front, kept for the next caller with the same size.

    A cabinet curve asks for the same outline thousands of times and walking it is the
    expensive part of one direction.
    """
    ds = min(max(lam / 6.0, 0.002), 0.004)
    key = (round(width, 6), round(height, 6), round(ds, 6))
    got = _OUTLINES.get(key)
    if got is None:
        got = _outline(width, height, ds)
        if len(_OUTLINES) > 64:
            _OUTLINES.clear()
        _OUTLINES[key] = got
    return got


def _delay_grid(path, g, lam):
    """The rings of a set of directions on one delay grid, as [direction, bin].

    The same delay bins as _delay_bins, only with their low end and their span taken over
    all directions at once, so that every direction shares one grid and one matrix product
    answers them all.
    """
    lo = float(path.min())
    span = float(path.max()) - lo
    width = max(lam / 3.0, span / 768.0)
    nb = int(np.ceil(span / width)) + 1
    rows = np.repeat(np.arange(path.shape[0], dtype=np.int64), path.shape[1])
    bins = np.minimum(((path - lo) / width).astype(np.int64), nb - 1).ravel()
    weights = np.bincount(rows * nb + bins, weights=g.ravel(),
                          minlength=path.shape[0] * nb)
    ways = lo + (np.arange(nb) + 0.5) * width
    return weights.reshape(path.shape[0], nb), ways, width


def _smooth_grid(weights, bin_width, edge):
    """_smooth_delays for a whole stack of directions: the same Gaussian along the delays.

    The Gaussian is cut after 25 taps; the taps are renormalised after that, so a roundover
    that is wide against the wavelength - which is the low end, where the delays of the ring
    do not matter anyway - keeps its level instead of losing its tails.
    """
    sigma = edge / bin_width
    if sigma < 0.25:
        return weights
    radius = int(min(math.ceil(3.0 * sigma), 12, max(weights.shape[1] - 1, 1)))
    if radius < 1:
        return weights
    x = np.arange(-radius, radius + 1, dtype=float)
    taps = np.exp(-0.5 * (x / sigma) ** 2)
    taps = taps / taps.sum()
    pad = np.pad(weights, ((0, 0), (radius, radius)))
    out = np.zeros_like(weights)
    for i, tap in enumerate(taps):
        out += tap * pad[:, i:i + weights.shape[1]]
    return out


def rear(width_mm, height_mm, x_mm, y_mm, radius_mm, freqs, distance=2.0,
         angle_deg=180.0, edge_radius_mm=0.0):
    """The ring of edge sources alone, for a listener behind the front, complex.

    In front of the front the driver's own wave arrives too, which is what diffraction()
    answers as 1 - ring; behind the front that direct wave is blocked by the cabinet and
    what is left is the ring on its own, here with the sign of the model and the same
    normalisation: half the on-axis pressure (-6 dB) far below the baffle step - there the
    whole box sounds the same way in every direction - and little left far above it.  The
    piston factor is the on-axis one, because behind the front there is no direct ray of the
    driver whose own directivity could be divided out of the ring.

    width_mm, height_mm  the outer size of the flat front, in mm
    x_mm, y_mm           the driver centre on that front, from its centre, in mm
    radius_mm            the piston radius a in mm (from Sd), 0 for a point source
    freqs                the frequencies in Hz; an empty list gives an empty answer
    distance             the listening distance in m
    angle_deg            degrees on the scale of diffraction(), so 180 is straight back;
                         behind the front the ring at a degrees is the same as at 180 - a
    edge_radius_mm       the roundover of the front edge, in mm

    One angle gives one value per frequency, a list of angles one row per angle.
    """
    freqs = np.atleast_1d(np.asarray(freqs, dtype=float))
    width, height = float(width_mm) / 1000.0, float(height_mm) / 1000.0
    radius = float(radius_mm) / 1000.0
    edge = float(edge_radius_mm) / 1000.0
    dist = float(distance)
    if width <= 0.0 or height <= 0.0:
        raise ValueError("the front of the cabinet has to have a size")
    if dist <= 0.0:
        raise ValueError("the listening distance has to be positive")
    if radius < 0.0 or edge < 0.0:
        raise ValueError("a radius cannot be negative")
    if np.any(~np.isfinite(freqs)) or np.any(freqs < 0.0):
        raise ValueError("the frequencies have to be zero or positive")
    edge = min(edge, 0.5 * min(width, height))  # a roundover cannot eat the front
    x0, y0 = float(x_mm) / 1000.0, float(y_mm) / 1000.0
    if abs(x0) > 0.5 * width or abs(y0) > 0.5 * height:
        raise ValueError("the driver has to be on the front of the cabinet")
    single = np.ndim(angle_deg) == 0
    ang = np.radians(np.atleast_1d(np.asarray(angle_deg, dtype=float))).reshape(-1)
    if freqs.size == 0:
        out = np.empty((ang.size, 0), dtype=complex)
    elif float(np.max(freqs)) <= 0.0:
        out = np.full((ang.size, freqs.size), -0.5 + 0.0j)  # far below the step: half
    else:
        lam = C / float(np.max(freqs))
        pos, tan, ds = _front_outline(width, height, lam)
        sx, sy = pos[:, 0] - x0, pos[:, 1] - y0
        s = np.sqrt(sx * sx + sy * sy)
        np.maximum(s, 1e-4, out=s)  # the driver sitting right on the edge
        nx, ny = tan[:, 1], -tan[:, 0]  # outward normal: the sine of the ray on the edge
        share = np.abs(sx * nx + sy * ny) * ds / (s * s)
        # behind the front only the way to the edge and the depth of the listener matter
        sine = np.abs(np.sin(ang))[:, None]
        cosine = np.abs(np.cos(ang))[:, None]
        rl = np.sqrt((pos[None, :, 0] - (x0 + dist * sine)) ** 2
                     + (pos[None, :, 1] - y0) ** 2 + (dist * cosine) ** 2)
        g = share[None, :] * (dist / rl)
        path = s[None, :] + rl - dist  # the extra way of the diffracted wave
        weights, ways, bin_width = _delay_grid(path, g, lam)
        if edge > 0.0:
            weights = _smooth_grid(weights, bin_width, edge)
        k = 2.0 * np.pi * freqs / C
        ring = weights @ np.exp(-1j * np.outer(ways, k))
        out = -ring * _piston_ratio(k, radius, 0.0)[None, :]
    return out[0] if single else out


def step_frequency(width_mm, height_mm):
    """The middle of the baffle step, the 115/W of the front W metres wide.

    The wider of the two sides of the front controls the step; this is the same
    rule as the baffle shelf of speaker_top, only worked out for a plain size
    instead of a cabinet design.
    """
    width, height = float(width_mm), float(height_mm)
    if width <= 0.0 or height <= 0.0:
        return 0.0
    return STEP_K / (max(width, height) / 1000.0)


def effect_db(width_mm, height_mm, x_mm, y_mm, radius_mm, freqs, distance=2.0,
              angle_deg=0.0, edge_radius_mm=0.0):
    """diffraction() in dB, the loss of the baffle step and its ripple."""
    e = diffraction(width_mm, height_mm, x_mm, y_mm, radius_mm, freqs, distance,
                    angle_deg, edge_radius_mm)
    return 20.0 * np.log10(np.maximum(np.abs(e), 1e-12))


def for_box(design) -> dict:
    """The front of a cabinet of part 1, as the plain numbers this module works on.

    speaker_box.cabinet knows the box: its outer front and the seat of every driver on the
    baffle.  Here that becomes the size of the front, the place of every driver from its centre
    and the radius of the cone out of its Sd.  A box of part 1 has its edges square, so its
    roundover is 0; for_top does have one.
    """
    from . import speaker_box as sb
    cab = sb.cabinet(design)
    bw, _bd, bh = (float(v) for v in cab["inner"])
    places = sb._baffle_layout(cab, bw, bh)["drivers"]
    return _front_of(cab, places, sb.elements(cab["design"])["sd_one"], 0.0)


def for_top(design) -> dict:
    """The front of a top: the cabinet of for_box, with the roundover the router cuts on it.

    The woofer is what stands low on that front and needs the baffle step, so it is the source
    here; the mouth of the waveguide sits above it and is held by the same front.
    """
    from . import speaker_box as sb
    from . import speaker_top as st
    cab = st.cabinet(design)
    d = st.clamp(design)
    edge = float(d.edge_r) if d.edge == "round" else 0.0
    return _front_of(cab, cab["layout"]["drivers"],
                     sb.elements(st.box_design(d))["sd_one"], edge)


def _front_of(cab: dict, places, sd_one: float, edge_mm: float) -> dict:
    """The front of a cabinet dict: width and height the outer front, drivers the place of every
    driver on it from its centre, radius the cone and edge the roundover, all in millimetres.

    The walls are as thick as each other, so the centre of the outer front is the centre of the
    baffle the layout was worked out in.  A design whose drivers have no place yet leaves the
    middle of the front.
    """
    outer, inner = cab["outer"], cab["inner"]
    spots = [(float(x) - 0.5 * float(inner[0]), float(y) - 0.5 * float(inner[2]))
             for x, y in places]
    return {"width": float(outer[0]), "height": float(outer[2]),
            "drivers": spots or [(0.0, 0.0)],
            "radius": math.sqrt(max(float(sd_one), 0.0) / math.pi) * 1000.0,
            "edge": max(0.0, float(edge_mm))}


def driver_height_mm(front: dict) -> float:
    """mm, the height of the middle of the drivers above the bottom edge of the front.

    A cabinet that stands on the floor with this front down has its drivers exactly that high
    above the floor, which is the height the floor of the room reflects them from. Drivers of
    different heights come out as their middle; a front without drivers is the middle of itself.
    """
    ys = [float(y) for _x, y in front.get("drivers", ())]
    return 0.5 * float(front["height"]) + (float(np.mean(ys)) if ys else 0.0)


def _front_key(front: dict):
    """A front as a key of the cache: the same numbers the same cabinet gives twice."""
    return (float(front["width"]), float(front["height"]),
            tuple((round(float(x), 6), round(float(y), 6)) for x, y in front["drivers"]),
            float(front["radius"]), float(front["edge"]))


def model_complex(front: dict, freqs, distance=EFFECT_DISTANCE, angle_deg=0.0) -> np.ndarray:
    """The front of a design from for_box or for_top as a wave: size and phase together.

    model_db is the same thing in dB, and the dB is enough to draw a curve or to size a network.
    But what the edges do to the low frequencies is late as well as smaller - the wave that goes
    round the cabinet arrives after the one that came straight - and only a wave carries that.
    """
    f = np.atleast_1d(np.asarray(freqs, dtype=float))
    if f.size == 0:
        return np.zeros(f.shape, dtype=complex)
    key = (_front_key(front), float(distance), float(angle_deg), f.shape, f.tobytes())
    hit = _WAVE_CACHE.get(key)
    if hit is not None:
        return hit.copy()
    step = step_frequency(front["width"], front["height"])
    high = max(HIGH_FACTOR * step, STEP_HI)
    asked = f[f > 0.0]
    lo = float(np.min(asked)) if asked.size else STEP_LO
    if float(np.max(f)) >= high or high <= lo:
        out = _model_wave(front, f, distance, angle_deg)
    else:
        grid = np.geomspace(lo, high, max(240, f.size))
        wave = _model_wave(front, grid, distance, angle_deg)
        out = np.interp(f, grid, wave.real) + 1j * np.interp(f, grid, wave.imag)
    if len(_WAVE_CACHE) >= MODEL_CACHE_MAX:
        _WAVE_CACHE.clear()
    _WAVE_CACHE[key] = out
    return out.copy()


def model_db(front: dict, freqs, distance=EFFECT_DISTANCE, angle_deg=0.0) -> np.ndarray:
    """The effect of the front of a design from for_box or for_top, in dB.

    Drivers in one box are driven alike, so the waves of the fronts they each see are added as
    waves.  A front with no driver on it does not get in the way of anything and gives 0 dB.
    The delays of the ring are binned by the wavelength of the highest frequency of the band, so
    a band that stops below the plateau of the front is worked out over a wider band and read
    back at the frequencies that were asked for.

    The curve of a front over one and the same band is kept: the dialog wants it again on every
    keystroke, and the ring of edge sources is the work of it.
    """
    f = np.atleast_1d(np.asarray(freqs, dtype=float))
    if f.size == 0:
        return np.zeros(f.shape, dtype=float)
    if not front["drivers"]:
        return np.zeros(f.shape, dtype=float)
    key = (_front_key(front), float(distance), float(angle_deg), f.shape, f.tobytes())
    hit = _MODEL_CACHE.get(key)
    if hit is not None:
        return hit.copy()
    step = step_frequency(front["width"], front["height"])
    high = max(HIGH_FACTOR * step, STEP_HI)
    asked = f[f > 0.0]
    lo = float(np.min(asked)) if asked.size else STEP_LO
    if float(np.max(f)) >= high or high <= lo:
        out = _model_on(front, f, distance, angle_deg)
    else:
        grid = np.geomspace(lo, high, max(240, f.size))
        out = np.interp(f, grid, _model_on(front, grid, distance, angle_deg))
    if len(_MODEL_CACHE) >= MODEL_CACHE_MAX:
        _MODEL_CACHE.clear()
    _MODEL_CACHE[key] = out
    return out.copy()


def _model_wave(front: dict, freqs, distance: float, angle_deg: float) -> np.ndarray:
    """The wave the front gives over a band that is wide enough to resolve the ring of edges.
    Drivers in one box are driven alike, so the fronts they each see are added as waves."""
    f = np.atleast_1d(np.asarray(freqs, dtype=float))
    if not front["drivers"]:
        return np.ones(f.shape, dtype=complex)   # nothing on the front to get in the way
    total = np.zeros(f.shape, dtype=complex)
    for x, y in front["drivers"]:
        total = total + diffraction(front["width"], front["height"], x, y, front["radius"],
                                    f, distance, angle_deg, front["edge"])
    return total / float(len(front["drivers"]))


def _model_on(front: dict, freqs, distance: float, angle_deg: float) -> np.ndarray:
    """The curve of that wave in dB."""
    total = _model_wave(front, freqs, distance, angle_deg)
    return 20.0 * np.log10(np.maximum(np.abs(total), 1e-12))


def model_step(front: dict, distance=EFFECT_DISTANCE) -> float:
    """Hz, where the front of a design stops holding the sound in front of it: the first -3 dB
    crossing of its own curve.

    This is the step of this front, with the ripple its geometry makes, where step_frequency is
    the rule of thumb of a front as wide as it is.  0.0 when the curve does not cross -3 dB in
    the band: a front with no size, or one so big that its edges never get their 6 dB back.
    """
    if step_frequency(front["width"], front["height"]) <= 0.0:
        return 0.0
    f = np.geomspace(STEP_LO, STEP_HI, 240)
    db = model_db(front, f, distance)
    for i in range(len(f) - 1):
        if db[i] <= -3.0 < db[i + 1]:
            w = (-3.0 - db[i]) / (db[i + 1] - db[i])
            mid = np.log(f[i]) + w * (np.log(f[i + 1]) - np.log(f[i]))
            return float(np.exp(mid))
    return 0.0


def model_loss_db(front: dict, distance=EFFECT_DISTANCE) -> float:
    """dB the edges of the front of a design take from the driver in it: the plateau of its own
    curve minus the level far below the step, where the wave goes round the edges and fills the
    space behind the cabinet as well.

    The rule of thumb says 6 dB; this is what the front of this cabinet really takes, and it lies
    near that as long as the step of the front falls in the band and near nothing for a front so
    big that its edges never get their share back at all.  Both ends are averaged over a piece of
    the curve, because a front ripples and that ripple is not part of the step a network undoes.
    """
    step = model_step(front, distance)
    if step <= 0.0:
        return 0.0
    f = np.geomspace(STEP_LO, STEP_HI, 240)
    db = model_db(front, f, distance)
    below = db[f <= step / 3.0]
    above = db[f >= 3.0 * step]
    if below.size < 3:      # the step lies under the band: there the bottom of the band is the
        below = db[:3]      # lowest the curve gets and its top is the plateau back in full
    if above.size < 3:      # or above it: there the top of the band has not reached the plateau
        above = db[-3:]
    return max(0.0, float(np.mean(above)) - float(np.mean(below)))


def floor_bounce_db(h_source, h_listener, distance, absorption_db, freqs):
    """dB a floor adds to the direct sound of a cabinet that stands on it, one reflection deep.

    h_source, h_listener  the height of the driver and of the ear above the floor, in m
    distance              the way between them along the floor, in m
    absorption_db         dB the floor takes off the reflection: nothing for a concrete slab, a
                          little for a carpet, a lot for a mat of foam
    freqs                 the frequencies in Hz; an empty list gives an empty answer

    A floor reflects as if the source went on below it: the image source stands as far under the
    floor as the driver stands above it, so its wave has `r_b - r_d` metres more to travel and
    comes back with the 1/r of that longer way and `absorption_db` less on it.  Wave and reflection
    add, and what is heard is a comb of peaks and notches, a notch every time the extra way is half
    a wavelength.  The answer is 0 dB for the direct wave on its own, so the 6 dB that a hard floor
    gives far below the first notch is in it: it is what to add to the curve of a cabinet that does
    not stand on that floor, and nothing to add to one whose model already sits in a half space.
    """
    f = np.atleast_1d(np.asarray(freqs, dtype=float))
    hs, hl = float(h_source), float(h_listener)
    dist, ab = float(distance), float(absorption_db)
    if hs < 0.0 or hl < 0.0:
        raise ValueError("a height above the floor cannot be negative")
    if dist <= 0.0:
        raise ValueError("the way to the listening place has to be positive")
    if ab < 0.0:
        raise ValueError("the floor cannot give back more than it takes")
    if f.size == 0:
        return np.zeros(f.shape, dtype=float)
    r_direct = math.hypot(dist, hl - hs)
    r_bounce = math.hypot(dist, hl + hs)
    extra = r_bounce - r_direct
    share = (r_direct / r_bounce) * 10.0 ** (-ab / 20.0)
    if share <= 0.0:
        return np.zeros(f.shape, dtype=float)   # the floor takes all: only the direct wave is left
    k = 2.0 * np.pi * np.maximum(f, 0.0) / C
    return 20.0 * np.log10(np.abs(1.0 + share * np.exp(-1j * k * extra)))
