"""Bandpass subwoofers: the 4th and 6th order box and the horn-mouth bandpass.

No Qt in this module: only the acoustics of the alignment, so it can be tested on its own
and used later by the dialog, the cabinet and the worksheet. The lumped circuit, the driver
group and the losses are those of ``speaker_box`` and the duct of the horn kind is the chain
matrix of ``speaker_horn``; nothing of them is changed here.

**The model** is the circuit of ``speaker_box`` with the cone between two chambers instead
of between a box and the room. `Ud` is the volume velocity of the cone into the front
chamber, `Zf` and `Zr` the acoustic impedances of the two chambers in front of and behind
it, and the loop is

    Ud = pg / (Ras + Rae + j w Mas + 1 / (j w Cas) + Zf + Zr)
    pf = Ud Zf            pr = -Ud Zr

so the cone pushes on the front chamber while the rear one is decompressed by the same
flow. Each chamber is the parallel of its compliance `Cab = V / (rho c^2)`, its leakage
`Ral = Ql / (2 pi fb Cab)` - `fb` the Helmholtz tuning of a chamber that has a port and the
resonance `fs sqrt(1 + Vas / Vr)` of the sealed one, as in `speaker_box` - and what its port
is: with a port of acoustic mass `Map` and
loss `Rap` (`Qp`, as in `speaker_box`) in parallel with the radiation impedance of its
mouth. What sounds is the flow of the ports only - the cone is inside the box - and the two
of them lie on opposite sides of the cone, so they cancel where both speak:

    U0 = Up_f - Up_r         (the rear port of a 6th order works against the front one)

The 4th order has no rear port and radiates through the front port alone; the 6th order
has one tuned to `fr` and stops a little deeper for it. The horn kind opens the front
chamber into a short horn instead of a port: the same node with the input impedance of the
`chain` of `speaker_horn` and its `mouth_load` at the end.

Above the tuning of a chamber its port is the low impedance and the cone is decoupled from
that chamber; below it the port is closed and the cone stands on the air of that chamber
alone. That is the pair of corners of the band: the driver on the rear chamber is the
high-pass, with `fc = fs sqrt(1 + Vas / Vr)` and `Qtc = Qts sqrt(1 + Vas / Vr)`, and the
Helmholtz resonator of the front chamber and its port is the low-pass. A bandpass box is
the product of the two, which is what the test of the 4th order checks.

The port of a chamber is sized the way `speaker_box.port_of` sizes one: the Helmholtz
tuning fixes the ratio `Leff / Ap`, so a wider port is a longer tube. Its mass here leaves
out the end correction of the mouth in the baffle, because the radiation impedance of the
piston already carries it; that is what makes a duct of the same length and the same area
as a port the same impedance at the lowest notes, and the test of the horn hangs on it.
"""
from __future__ import annotations

import math

import numpy as np

from . import speaker_air as sa
from . import speaker_box as sb
from . import speaker_horn as sh
from .i18n import tr
from .speaker_drivers import Driver, find_driver

#: kg/m3 and m/s of the air of the models: every formula below falls back on these, and they
#: are the numbers of ``speaker_air.DEFAULT``, so a design that says nothing about its air is
#: calculated with exactly what it always was
RHO, C_AIR, P_REF = sb.RHO, sb.C_AIR, sb.P_REF

#: the three bandpass alignments; "4th" is a sealed rear chamber, "6th" a vented one
KINDS = ("4th", "6th", "horn")
#: Hz, the band `align` makes flat when the user does not ask for another one
BAND_LO, BAND_HI = 35.0, 90.0
#: Hz, the range of the curves: the lumped model is only good below about 200 Hz
FREQ_LO, FREQ_HI = 10.0, 500.0
#: the points of `bandwidth`, and the coarser set the score of `align` is content with: the
#: search asks for the same shape a thousand times and does not need the last half dB of it
BAND_POINTS, SEARCH_POINTS = 241, 91
#: the horn of a bandpass box is cut short on purpose: an exponential from throat to mouth
HORN_LAW = "exponential"
#: mm and m2, the duct of the horn kind when the user does not fill in one of them
HORN_LENGTH, HORN_MOUTH = 600.0, 0.05
#: the segments of the duct are at most this fraction of a wavelength at the top of the band
SEG_LAMBDA = 16.0
SEG_MIN, SEG_MAX = 8, 240
#: how many times the volume the rules start from the search of `align` may go
SEARCH_SPAN = 2.6
#: the front chamber is the small stiff one the port pushes against: an eighth of Vas
FRONT_FRACTION = 0.125
#: the search of the front chamber reaches much further than that of the rear one, because
#: a bandpass works with a chamber that is far below what the driver would like
SEARCH_VF = 8.0
#: litre per driver, and the fractions of the Vas of the group, the rear chamber is bounded
#: to: the high-pass of the band wants as much air behind the cone as it can get, but a
#: chamber bigger than this is no longer a box anybody builds
VR_LITRES_MAX, VR_MAX_FRACTION, VR_MIN_FRACTION = 400.0, 2.0, 0.2


def driver_of(driver) -> Driver:
    """The driver of a design: the record itself or the name of a known one."""
    if isinstance(driver, Driver):
        return driver
    found = find_driver(str(driver))
    if found is None:
        raise ValueError(tr("There is no driver named {name} in the library.").format(
            name=driver))
    return found


class Design:
    """What the user asks for: the driver, the two chambers, their ports and the power.

    Plain attributes so that a dialog can bind a field to a widget. Volumes are litres, the
    areas of the ports m2 of **one** port (times its count) and the length of the horn
    millimetres, as everywhere in Volura. A `vr`, `vf`, `fb` or `fr` of 0 means that `rules`
    fills it in and that `align` may search it; the same for `af` and `ar`, which then come
    out of the port velocity the design has to carry, and for the length and the mouth of
    the horn.

    Of the air and the listening: `air` is the state the box is calculated in and by default
    the room of `speaker_air.DEFAULT`; `added_mass` grams of extra moving mass on every cone;
    `distance` the metre the curves of the sound are quoted at; and `r_source` the ohm of the
    amplifier and its cable. See `speaker_box.Design`, of which these are the same four.
    """

    def __init__(self, driver, kind: str = "4th", count: int = 1, wiring: str = "parallel",
                 vr: float = 0.0, vf: float = 0.0, fb: float = 0.0, fr: float = 0.0,
                 af: float = 0.0, ar: float = 0.0, nf: int = 1, nr: int = 1,
                 horn_length: float = HORN_LENGTH, horn_mouth: float = HORN_MOUTH,
                 power: float = 0.0,
                 ql: float = sb.QL_VENTED, qp: float = sb.QP, air: sa.Air = None,
                 added_mass: float = 0.0, distance: float = sb.R_MIC,
                 r_source: float = 0.0):
        self.driver = driver_of(driver)
        self.kind = kind if kind in KINDS else "4th"
        self.count = min(4, max(1, int(count)))
        self.wiring = wiring if wiring in ("parallel", "series") else "parallel"
        self.vr = max(0.0, float(vr))
        self.vf = max(0.0, float(vf))
        self.fb = max(0.0, float(fb))
        self.fr = max(0.0, float(fr))
        self.af = max(0.0, float(af))
        self.ar = max(0.0, float(ar))
        self.nf = min(4, max(1, int(nf)))
        self.nr = min(4, max(1, int(nr)))
        self.horn_length = max(0.0, float(horn_length))
        self.horn_mouth = max(0.0, float(horn_mouth))
        self.power = max(0.0, float(power))
        self.ql = max(1.0, float(ql))
        self.qp = max(0.0, float(qp))
        self.air = air if isinstance(air, sa.Air) else sa.DEFAULT
        self.added_mass = max(0.0, float(added_mass))
        self.distance = min(sb.DISTANCE_MAX, float(distance))
        self.r_source = max(0.0, float(r_source))

    @property
    def c(self) -> float:
        """m/s, the speed of sound of the air this box is calculated in."""
        return self.air.c

    @property
    def rho(self) -> float:
        """kg/m3, the density of the air this box is calculated in."""
        return self.air.rho

    @property
    def distance_used(self) -> float:
        """m, the distance the curves of the sound are quoted at; 0 falls back on R_MIC."""
        return self.distance if self.distance > 0 else sb.R_MIC

    @property
    def power_used(self) -> float:
        """The wattage the curves are computed at."""
        return self.power if self.power > 0 else max(0.0, float(self.driver.pe))

    def with_(self, **changes) -> "Design":
        """A copy with these attributes changed."""
        out = Design(self.driver, **{k: getattr(self, k) for k in _DESIGN_FIELDS})
        for key, value in changes.items():
            setattr(out, key, value)
        return out


_DESIGN_FIELDS = ("kind", "count", "wiring", "vr", "vf", "fb", "fr", "af", "ar", "nf",
                  "nr", "horn_length", "horn_mouth", "power", "ql", "qp",
                  "air", "added_mass", "distance", "r_source")


# --------------------------------------------------------------------------
#  the two chambers and their ports
# --------------------------------------------------------------------------

def chamber(volume_l: float, tuning: float, ql: float,
            rho: float = RHO, c: float = C_AIR) -> dict:
    """The compliance of one chamber and the leakage `Ral` in parallel with it.

    `tuning` is the note the leakage is counted at, as `Ral` is in `speaker_box`: the
    Helmholtz tuning of a chamber with a port, the resonance `chamber_resonance` of a
    sealed one, because that is where the air of that chamber works with the suspension.
    """
    v = max(1e-9, float(volume_l) * 1e-3)
    cab = v / (rho * c ** 2)
    fb = max(1.0, float(tuning))
    return {"volume": float(volume_l), "cab": cab, "ral": ql / (2.0 * math.pi * fb * cab)}


def chamber_resonance(g: dict, volume_l: float) -> float:
    """Hz, where a sealed chamber rings with the group: `fc = fs sqrt(1 + Vas / Vr)`."""
    return g["fs"] * math.sqrt(1.0 + g["vas"] / max(1e-6, float(volume_l) * 1e-3))


def duct(volume_l: float, tuning: float, area: float, count: int = 1,
         qp: float = sb.QP, c: float = C_AIR, rho: float = RHO) -> dict:
    """The port of one chamber: its mass, its loss and the tube to build.

    Helmholtz: the tuning and the volume fix `Leff / Ap` and with it the mass
    `Map = rho Leff / Ap` of all `count` ports together - the same statement
    `speaker_box.elements` makes - and a wider port is a longer tube. `leff` is the length
    of the air column with both mouths, `lphys` what is left to build (see PORT_KINDS of
    `speaker_box`: 0.85 for the mouth flanged in the baffle, 0.61 for the free end in the
    box). `map` leaves the flanged mouth out of the mass, because `mouth` carries it:
    `mass_length` is then the length of a straight duct with the same low frequency
    impedance, which is how a horn of the same length is compared with a port.
    """
    n = max(1, int(count))
    a_one = max(1e-9, float(area))
    total = a_one * n
    v = max(1e-9, float(volume_l) * 1e-3)
    w = 2.0 * math.pi * max(1.0, float(tuning))
    leff = c ** 2 * total / (w * w * v)
    r_eq = math.sqrt(a_one / math.pi)
    mass_length = max(1e-4, leff - sb.END_BAFFLE * r_eq)
    out = {"area": a_one, "count": n, "area_total": total, "leff": leff,
           "r_eq": r_eq, "mass_length": mass_length, "map": rho * mass_length / total,
           "lphys": max(0.0, leff - (sb.END_BAFFLE + sb.END_FREE) * r_eq)}
    out["rap"] = out["map"] * w / max(qp, 1e-9) if qp > 0 else 0.0
    out["pipe"] = c / (4.0 * max(out["lphys"], 1e-3))
    return out


def port_branch(d: dict, f, rho: float = RHO, c: float = C_AIR) -> np.ndarray:
    """Pa s / m5 of one port: its mass, the loss of the air and the room at its mouth."""
    f = np.atleast_1d(np.asarray(f, dtype=float))
    zl = sh.mouth_load(d["area"], f, rho=rho, c=c) / d["count"]   # n mouths in parallel
    return 2j * math.pi * f * d["map"] + d["rap"] + zl


def horn_area(u: float, d: "Design", throat: float) -> float:
    """m2, the area of the horn `u` millimetres from its throat.

    An exponential from the throat to the mouth over `horn_length`: of the three laws of
    `speaker_horn` this is the one that passes the lowest note for a length, and a
    bandpass duct is short on purpose. It is the constant area `throat` when the mouth is
    no bigger, which is what the test of the port has to be able to ask for.
    """
    length = max(1e-6, float(d.horn_length))
    g = math.sqrt(max(1.000001, float(d.horn_mouth) / max(throat, 1e-9)))
    return throat * g ** (2.0 * min(max(float(u), 0.0), length) / length)


def horn_segments(d: "Design", throat: float) -> list:
    """The `(S1, S2, length mm)` list of the horn: at most `SEG_LAMBDA` per segment."""
    length = max(1e-6, float(d.horn_length))
    n = int(min(SEG_MAX, max(SEG_MIN, math.ceil(length * SEG_LAMBDA * FREQ_HI
                                                 / (1000.0 * d.c)))))
    edges = [horn_area(length * i / n, d, throat) for i in range(n + 1)]
    return [(edges[i], edges[i + 1], length / n) for i in range(n)]


def horn_branch(d: "Design", f, throat: float) -> np.ndarray:
    """Pa s / m5 the front chamber sees looking into the horn: the duct with its mouth on."""
    f = np.atleast_1d(np.asarray(f, dtype=float))
    kc = sh.wave_number(f, c=d.c, rho=d.rho)          # the wall loss is left out: it is small
    m = sh.chain(horn_segments(d, throat), kc, d.rho * d.c)
    zl = sh.mouth_load(max(float(d.horn_mouth), throat), f, rho=d.rho, c=d.c)
    return (m[..., 0, 0] * zl + m[..., 0, 1]) / (m[..., 1, 0] * zl + m[..., 1, 1])


# --------------------------------------------------------------------------
#  the rules: what the user left at 0
# --------------------------------------------------------------------------

#: m2 of a probe port: the flow through a port does not depend on its area (see
#: ``speaker_box.port_flow_peak``), so a plain tube is enough to find the velocity rule.
PROBE_AREA = 0.01
#: the peak speed is held under PORT_VMAX, because a real port starts to chuff before it
PORT_HEADROOM = 0.8
#: the throat of the horn kind is the port area compressed once, as in ``speaker_horn``
COMPRESSION = 2.5
#: how much of the span of one field a coordinate pass of `align` walks at a time
FIELD_SPAN = 0.3
#: how many starts and how many rounds of coordinate passes `align` takes
STARTS, ROUNDS = 3, 3
#: what the ripple of the band costs in `align`: so many dB of level per dB of ripple
#: squared in the first pass, and so many times Vas of box in the second one. Flatness
#: comes first but not at any price: a bandpass closed down to a flat line is flat too, and
#: a level term that is too weak chooses that one.
FLAT_COST = 1.5
#: what a candidate costs in `align` whose port is a tube no chamber holds: a design that
#: cannot be built is not a design, so this is more than any band or box is worth and the
#: search looks for a chamber that holds the tube, or for a port that is narrow enough
UNBUILDABLE_COST = 1e6
#: what every millimetre of that overshoot costs on top of it, so that the descent feels which
#: way shortens the tube: without it a coordinate pass stands on the cliff and cannot see the
#: chamber that would hold the port
SHORT_COST = 1.0
#: the port areas are searched with the rest, but never in the grid of `_grid`: they only
#: ever go down, and a coarse grid over them costs more boxes than it ever finds
PORT_FIELDS = ("af", "ar")


def sealed_volume(g: dict, fc: float) -> float:
    """litres, the chamber that tunes the group to `fc` Hz: `fc = fs sqrt(1 + Vas / Vr)`."""
    ratio = (max(float(fc), 1.0) / g["fs"]) ** 2 - 1.0
    if ratio <= 1e-3:           # the resonance is already above the corner: a big box
        return 8.0 * g["vas"] * 1e3
    return g["vas"] * 1e3 / ratio


def rear_bounds(g: dict, count: int = 1) -> tuple:
    """litres, the buildable range `(low, high)` of the rear chamber of the group.

    The corner the rules aim at is sometimes beyond what a chamber of twice Vas - or of 400
    litre per driver - can give, and then the bound is kept and `bandwidth` reports the f3
    the box really has; a bigger chamber would only be a wardrobe with a flat line.
    """
    vas = max(float(g["vas"]), 1e-9) * 1e3
    low = VR_MIN_FRACTION * vas
    high = min(VR_MAX_FRACTION * vas, VR_LITRES_MAX * max(1, int(count)))
    return low, max(high, low)


def port_area(design: Design, side: str = "af") -> float:
    """m2 of **one** port of `side` (`"af"` front, `"ar"` rear), from the speed of the air.

    The flow of a port is set by the tuning and the volume, not by its area, so a probe tube
    gives it; the peak of the wave is sqrt(2) times the RMS flow, as in
    `speaker_box.default_port_area`.
    """
    d = design.with_(**{side: PROBE_AREA})
    c = currents(d, frequencies(121))
    flow = float(np.max(np.abs(c["rear"] if side == "ar" else c["port"])))
    n = d.nr if side == "ar" else d.nf
    total = math.sqrt(2.0) * flow / (sb.PORT_VMAX * PORT_HEADROOM) if flow > 0 else 0.0
    return max(sb.PORT_AREA_MIN * 1e-6, total / max(1, int(n)))


def port_shortfall(design: Design) -> float:
    """mm, how far the tubes of this design overshoot the chambers that have to hold them.

    The Helmholtz tuning fixes `Leff / Ap`, so the wider the port the longer its tube, and the
    front chamber of a bandpass box is small and stiff on purpose: a front port that sounds
    right is quickly longer than that chamber is high, and for a 6th order the rear tube has
    the magnet of every driver to stand clear of on top of that. This is the very statement
    ``speaker_bandpass_cab.cabinet`` makes - it is asked what the box is and what its ports do
    inside it, so the two can never disagree about what is buildable - and the module is
    imported here, because it imports this one. Nothing overshoots when every tube stands in
    its chamber, so `port_fits` is this same statement asked as a yes or a no.
    """
    if rules(design).kind == "horn":          # a horn duct is not a tube standing in a chamber
        return 0.0
    from . import speaker_bandpass_cab as bc
    cab = bc.cabinet(design)
    out = 0.0
    for port in cab["ports"]:
        if port["fits"]:
            continue
        # a port that does not fit always overshoot by something, even when it is only the
        # height of its own mouth the chamber is too shallow for
        out += max(port["length"] - port["room"], 1e-6)
    return out


def port_fits(design: Design) -> bool:
    """Whether every port of this design is a tube that stands in the chamber it belongs to."""
    return port_shortfall(design) <= 0.0


def rules(design: Design) -> Design:
    """A copy of `design` with everything the user left at 0 filled in from the driver.

    The rear chamber is the high-pass of the band - `fc = fs sqrt(1 + Vas / Vr)` - so it is
    aimed at the low corner, kept within the buildable range of `rear_bounds`; the front
    chamber is the small stiff one the port has to push against, an eighth of Vas, and its
    Helmholtz tuning the middle of the band; the rear port of a 6th order is tuned under the
    front one, which is what lets it stop a little deeper. The ports come out of the speed of
    the air they have to carry. None of this is the alignment: `align` moves what is here.
    """
    out = design
    g = sb.group(out)
    if out.fb <= 0:      # for the horn kind the tuning only stands in the leakage Ql
        out = out.with_(fb=max(g["fs"], math.sqrt(BAND_LO * BAND_HI)))
    if out.vr <= 0:
        low, high = rear_bounds(g, out.count)
        out = out.with_(vr=min(max(sealed_volume(g, BAND_LO), low), high))
    if out.vf <= 0:
        out = out.with_(vf=max(1.0, FRONT_FRACTION * g["vas"] * 1e3))
    if out.kind == "6th" and out.fr <= 0:
        out = out.with_(fr=0.75 * out.fb)
    if out.kind == "horn":
        if out.horn_length <= 0:
            out = out.with_(horn_length=HORN_LENGTH)
        if out.af <= 0:
            out = out.with_(af=g["sd"] / COMPRESSION)
        if out.horn_mouth <= 0:
            out = out.with_(horn_mouth=max(HORN_MOUTH, 4.0 * out.af))
    elif out.af <= 0:
        out = out.with_(af=port_area(out, "af"))
    if out.kind == "6th" and out.ar <= 0:
        out = out.with_(ar=port_area(out, "ar"))
    return out


# --------------------------------------------------------------------------
#  the loop
# --------------------------------------------------------------------------

def frequencies(count: int = 241):
    """The frequencies of the curves: `count` points, log from FREQ_LO to FREQ_HI."""
    return np.logspace(math.log10(FREQ_LO), math.log10(FREQ_HI), int(count))


def currents(design: Design, freqs, power=None) -> dict:
    """The volume velocities of a bandpass design at `power` watts, in m3/s.

    `cone` is the cone into the front chamber, `port` the flow of the front port (of the
    horn duct for the horn kind, the flow is the same everywhere in it) and `rear` that of
    the rear port of a 6th order, counted positive out of the rear chamber. `zf` and `zr`
    are the impedances the cone loads itself with, what stands where `Zb` stands in the
    loop of `speaker_box`.
    """
    d = rules(design)
    f = np.atleast_1d(np.asarray(freqs, dtype=float))
    jw = 2j * math.pi * f
    g = sb.group(d)
    rear = chamber(d.vr, d.fr if d.kind == "6th" else chamber_resonance(g, d.vr), d.ql,
                   rho=d.rho, c=d.c)
    front = chamber(d.vf, d.fb, d.ql, rho=d.rho, c=d.c)
    yr = jw * rear["cab"] + 1.0 / rear["ral"]
    yf = jw * front["cab"] + 1.0 / front["ral"]
    if d.kind == "horn":
        pb = horn_branch(d, f, d.af)
    else:
        pb = port_branch(duct(d.vf, d.fb, d.af, d.nf, d.qp, c=d.c, rho=d.rho), f,
                         rho=d.rho, c=d.c)
    yf = yf + 1.0 / pb
    rb = None
    if d.kind == "6th":
        rb = port_branch(duct(d.vr, d.fr, d.ar, d.nr, d.qp, c=d.c, rho=d.rho), f,
                         rho=d.rho, c=d.c)
        yr = yr + 1.0 / rb
    zf, zr = 1.0 / yf, 1.0 / yr
    loop = g["ras"] + g["rae"] + jw * g["mas"] + 1.0 / (jw * g["cas"]) + zf + zr
    p = d.power_used if power is None else float(power)
    pg = g["bl"] * math.sqrt(max(p, 0.0) / (g["n"] * g["re"])) / g["sd_one"]
    ud = pg / loop
    up = (ud * zf) / pb
    ur = (ud * -zr) / rb if rb is not None else np.zeros(f.shape, dtype=complex)
    return {"freqs": f, "cone": ud, "port": up, "rear": ur, "zf": zf, "zr": zr,
            "port_branch": pb, "rear_branch": rb, "elements": g}


def response(design: Design, freqs=None, power=None) -> dict:
    """The curves of a bandpass design at `power` watts; the same keys as `speaker_box`.

    `spl` is the dB SPL at the listening distance of the design in the half space of a cabinet
    on the floor, of the
    port flows only (the cone is inside the box and hears itself); `excursion_mm` the peak
    excursion of one driver, `port_ms` the peak air velocity in the front port or at the
    mouth of the horn and `rear_port_ms` that of the rear port of a 6th order. `u0` is what
    radiates: the complex sum of the two ports, which work against each other.
    """
    d = rules(design)
    f = frequencies() if freqs is None else np.asarray(freqs, dtype=float)
    c = currents(d, f, power)
    w = 2.0 * math.pi * f
    e = c["elements"]
    box = sb.Design(d.driver, count=d.count, wiring=d.wiring, box="sealed", vb=d.vr,
                    fb=d.fb, port_count=d.nf, ql=d.ql, qp=d.qp, filters=False,
                    power=d.power_used, air=d.air, added_mass=d.added_mass,
                    distance=d.distance, r_source=d.r_source)
    u0 = c["port"] - c["rear"]
    front = d.af * d.nf if d.kind != "horn" else max(float(d.horn_mouth), d.af)
    rear = d.ar * d.nr
    return {"freqs": f, "spl": sb.pressure_spl(box, u0, f), "u0": u0,
            "excursion_mm": math.sqrt(2.0) * np.abs(c["cone"]) / (w * e["sd"]) * 1000.0,
            "port_ms": math.sqrt(2.0) * np.abs(c["port"]) / max(front, 1e-9),
            "rear_port_ms": (math.sqrt(2.0) * np.abs(c["rear"]) / max(rear, 1e-9)
                             if rear > 0 else np.zeros(f.shape)),
            "impedance": sb.impedance(sb.elements(box), box, f, c["zf"] + c["zr"]),
            "cone": c["cone"], "port_flow": c["port"], "rear_flow": c["rear"]}


# --------------------------------------------------------------------------
#  the band and the alignment
# --------------------------------------------------------------------------

def edge_up(freqs, spl, i0: int, level: float, drop: float) -> float:
    """Hz, where the curve falls `drop` dB below `level`, seen from the index `i0` up."""
    f, s = np.asarray(freqs, dtype=float), np.asarray(spl, dtype=float)
    if len(f) < 2:
        return float(f[-1])
    i = min(max(int(i0), 0), len(f) - 2)
    while i < len(f) - 2 and s[i] > level - drop:
        i += 1
    if s[i] > level - drop:
        return float(f[-1])                         # still above it at the right edge
    return float(np.interp(level - drop, (s[i], s[i + 1]), (f[i], f[i + 1])))


def bandwidth(design: Design, f_lo: float = BAND_LO, f_hi: float = BAND_HI,
              points: int = BAND_POINTS) -> dict:
    """The band of a design: its `level`, the `ripple` over it and the corners `f3_lo`, f3_hi.

    `ripple` is the highest and the lowest point of the curve between `f_lo` and `f_hi`: the
    corners of a bandpass lie outside that band (the rear chamber at the bottom, the Helmholtz
    resonator at the top), so everything that moves inside it is what the listener hears as
    colouration. `level` is the loudest point of the band itself at the power of the design -
    not the peak of the curve, which a bandpass can have far outside its band - and the f3's
    where the curve has fallen 3 dB below it, seen from the edges of the band outwards.

    The curve is drawn with `points` points; `align` works with `SEARCH_POINTS`, which is
    enough to see the shape of the band and a good deal cheaper on the horn.
    """
    f = np.logspace(math.log10(max(8.0, f_lo / 3.0)), math.log10(f_hi * 3.0), int(points))
    spl = response(design, f)["spl"]
    keep = (f >= f_lo) & (f <= f_hi)
    if not keep.any():                      # a band the curve does not even cover
        keep = np.ones(f.shape, dtype=bool)
    band = spl[keep]
    level = float(np.max(band))
    return {"level": level, "ripple": float(np.max(band) - np.min(band)),
            "f3_lo": sb.edge(f, spl, int(np.argmax(keep)), level, 3.0),
            "f3_hi": edge_up(f, spl, int(len(f) - 1 - int(np.argmax(keep[::-1]))), level, 3.0),
            "freqs": f, "spl": spl}


def _score(design: Design, f_lo: float, f_hi: float, vas: float, loud: bool,
           ref: float = 0.0) -> float:
    """How good a candidate is: first flat, then loud, then small.

    The penalty for the ripple is what keeps the search honest: a bandpass with a stiff
    little front chamber and a port that is barely open is perfectly flat and says next to
    nothing, and a score that only looks at the shape of the curve cannot tell the two
    apart. So the first pass pays for the ripple and is paid with the level, and the second
    one, from the winner of that, sees how much box can be given back as long as it keeps
    the level `ref` it won.

    A port that stands longer than its chamber is paid for first of all, with more than a
    band is worth: the flattest box in the world is still no box if its tube has to be sawn
    in half. The cost of that is flat - so a design that fits is always the better one - but
    it grows with the millimetres the tubes overshoot, because a search that walks one field
    at a time would else feel nothing at all on its way to a chamber that holds them.
    """
    band = bandwidth(design, f_lo, f_hi, SEARCH_POINTS)
    cost = FLAT_COST * band["ripple"] ** 2
    overshoot = port_shortfall(design)
    if overshoot > 0.0:
        cost += UNBUILDABLE_COST + SHORT_COST * overshoot
    if loud:
        return cost - band["level"]
    return (cost + (design.vr + design.vf) / max(vas, 1e-6)
            + max(0.0, ref - band["level"]))


def _grid(design: Design, free, score, points: int, starts: int = STARTS) -> list:
    """The best `starts` designs of a coarse grid over the spans of the free fields.

    A pass over one field at a time never leaves the valley it started in, and a bandpass has
    valleys of its own: the flat and quiet corner, where the port is barely open, is one. So
    the descent starts from a few places and not from the best of the grid alone.
    """
    out = [(score(design), design)]
    for point in np.ndindex(*([points] * len(free))):
        changes = {name: value_at(low, high, log, i / (points - 1.0))
                   for (name, low, high, log), i in zip(free, point)}
        cand = design.with_(**changes)
        out.append((score(cand), cand))
    out.sort(key=lambda pair: pair[0])
    return [cand for _, cand in out[:max(1, int(starts))]]


def value_at(low: float, high: float, log: bool, t: float) -> float:
    """The value at `t` (0..1) of the span from `low` to `high`, on a log scale for volumes."""
    return low * (high / low) ** t if log else low + (high - low) * t


def _descend(design: Design, free, score, rounds: int = ROUNDS) -> Design:
    """The passes over one field at a time, walking `FIELD_SPAN` of its span each round."""
    best, best_score = design, score(design)
    for _ in range(int(rounds)):
        for name, low, high, log in free:
            here = float(getattr(best, name))
            if log:
                span = (high / low) ** FIELD_SPAN
                lo, hi = here / span, here * span
            else:
                span = FIELD_SPAN * max(high - low, 1e-6)
                lo, hi = here - span, here + span
            lo, hi = max(low, lo), min(high, hi)
            if hi <= lo:
                continue
            for t in (0.0, 0.25, 0.5, 0.75, 1.0):
                cand = best.with_(**{name: value_at(lo, hi, log, t)})
                s = score(cand)
                if s < best_score:
                    best, best_score = cand, s
    return best


def align(design: Design, f_lo: float = BAND_LO, f_hi: float = BAND_HI) -> Design:
    """The flattest band between `f_lo` and `f_hi`: the search over what the user left at 0.

    The corners of the band are the sealed corner of the rear chamber and the Helmholtz
    corner of the front one, so those are what is searched: `vr`, `vf`, `fb`, and for a 6th
    order `fr`. The horn has no tuning to move, so there it is the length of the duct and the
    area of its mouth that open or close the top of the band. What the user filled in is never
    touched: a design that comes from the fields of the dialog is aligned as it stands.

    The search runs twice: once for the level of the band and once for the volume of the box,
    the second one holding the level the first won. The band is smooth in every one of these
    fields, so a grid with a few descents is enough.

    A candidate is only a design when its ports are tubes their chambers hold, so one whose
    front port stands longer than the front chamber is high is scored as unbuildable and the
    search looks on: at a bigger front chamber, at a higher tuning, or at a port narrowed to
    the speed of the air, which is the one thing that makes a tube shorter. When nothing it
    tries fits, the best of them comes back anyway and `speaker_bandpass_cab.warnings` tells
    the user what is wrong with it.
    """
    d = rules(design)
    g = sb.group(d)
    vas = max(g["vas"] * 1e3, 1e-6)
    free = []
    if design.vr <= 0:
        low, high = rear_bounds(g, d.count)
        free.append(("vr", max(low, d.vr / SEARCH_SPAN), min(high, d.vr * SEARCH_SPAN),
                     True))
    if design.vf <= 0:
        free.append(("vf", d.vf / SEARCH_VF, d.vf * SEARCH_VF, True))
    if design.kind == "horn":
        if design.horn_length <= 0:
            free.append(("horn_length", 0.4 * d.horn_length, 2.5 * d.horn_length, True))
        if design.horn_mouth <= 0:
            free.append(("horn_mouth", 0.5 * d.horn_mouth, 4.0 * d.horn_mouth, True))
    elif design.fb <= 0:
        free.append(("fb", max(15.0, 0.7 * f_lo), f_hi, False))
    if design.kind == "6th" and design.fr <= 0:
        free.append(("fr", 0.5 * d.fb, d.fb, False))
    if design.kind != "horn":
        # a port may be narrowed as far as the speed of the air allows - which is the limit
        # `port_area` holds back by PORT_HEADROOM - and never wider than the rules made it
        if design.af <= 0:
            free.append(("af", max(sb.PORT_AREA_MIN * 1e-6, PORT_HEADROOM * d.af), d.af,
                         False))
        if design.kind == "6th" and design.ar <= 0:
            free.append(("ar", max(sb.PORT_AREA_MIN * 1e-6, PORT_HEADROOM * d.ar), d.ar,
                         False))
    if not free:
        return d

    def loud(cand: Design) -> float:
        return _score(cand, f_lo, f_hi, vas, True)

    # the grid is laid over the chambers and their tunings only; the areas of the ports are
    # walked by the descents, which is all the short way down they have
    grid = [x for x in free if x[0] not in PORT_FIELDS]
    best = min((_descend(cand, free, loud) for cand in _grid(d, grid, loud,
                                                             5 if len(grid) <= 3 else 4)),
               key=loud)
    ref = bandwidth(best, f_lo, f_hi)["level"]

    def small(cand: Design) -> float:
        return _score(cand, f_lo, f_hi, vas, False, ref)

    return rules(_descend(best, free, small))
