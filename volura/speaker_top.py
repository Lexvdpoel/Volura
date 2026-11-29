"""Two-way tops: a woofer in its box, a horn driver on a waveguide and the crossover between.

No Qt in this file, as in the two parts before it. ``speaker_box`` gives the box of the woofer
and its lumped model and ``speaker_horn`` the Webster duct; both are used here as they are and
nothing of them is changed. What is added is the top half of a PA cabinet: the compression
driver with its data, the printed waveguide it screws on, the sound of that branch and the
passive two-way network that hands every frequency to one of the two drivers.

**The compression driver** is a handful of numbers: the throat it exits into, its resistance
and inductance, the resonance and the top end of its diaphragm, the sensitivity on the
reference horn of the datasheet, the lowest crossover the maker allows and the sizes the
waveguide has to take. The three drivers Volura ships are *generic*: round values of what a
driver of that exit is worth, not the datasheet of one brand. The ones the user adds live as
JSON in the setting ``speaker_cd``, like the drivers of part 1.

**The waveguide** is the oblate spheroidal flare of Geddes: a throat round as the exit and a
mouth of the coverage angles, every plane opening at `tan(th / 2)` until it has reached the
width Keele (J. Audio Eng. Soc., 1975 conference paper) asked for - `W = KEELE / (th_deg *
f_ctrl)`, the frequency the pattern has to hold being the crossover unless the user says
otherwise - and running on straight walls from there. One plane sets the length, the other
plane is often done earlier and keeps the mouth the size of the coverage instead of the size of
the length. The section between is a superellipse of an exponent that starts at 2 - an ellipse,
and at the throat an exact circle - and ends at `N_MOUTH` with flat sides and round corners;
`waveguide` gives its area table and `section_outline` its outline for the 3D model.

**The sound of the horn branch** is an approximation, kept deliberately simple because a
compression driver is quoted with three numbers and not with a measured impedance: the
sensitivity is the pressure at 1 m of 1 W in `re`, so `sqrt(re)` volts at the terminals give
`P_REF 10^(sens/20)` pascal, and the branch follows that with three factors. `H_load` is the
radiation of the waveguide, `sqrt(Re Z_st / (rho c))` with `Z_st` the impedance the throat
presents, normalised to its own median over the band so that the datasheet figure is kept and
only the *shape* of the flare is added; `H_hp` and `H_lp` are the second-order diaphragm high
pass at `fs` and the low pass at `f_top`, both at `Q_CD`. The electrical side is `re + j w le`:
the resonance peak of the diaphragm is left out on purpose, because the crossover is kept
above `f_min`, which is well above `fs`. The acoustic centre of the horn driver stands behind
that of the woofer by `cd_offset` millimetres, which is a delay of `offset / c` on the branch.

**The woofer branch** is part 1 unchanged: the box of the alignment, `loop_currents` at 1 W,
the pressure of the half space and the impedance the amplifier sees. The pressure is linear in
the drive voltage - in part 1 the source is `Bl V / (Re Sd)` - so one complex array of volts at
the terminals is enough to drive it through the crossover.

**The crossover** is solved as the real network it is, with complex impedances on both sides,
and not as two ideal filters: a horn driver behind a capacitor and a woofer behind a coil are
nothing like the resistor the tables in the books assume. The design values *are* those of the
resistive case, at the load `R` each section sees (`re` of the woofer and of the horn driver),
and then the network of five or nine elements is solved at every frequency: the two sections
are chains of shunt and series elements, so `network` multiplies their ABCD matrices, the load
of the horn driver carries its L-pad, and a 2 x 2 system per frequency gives the current the
amplifier delivers and the voltage in front of each driver. `parts` rounds the components to
what they are wound in (E12 for capacitors and resistors, 0.01 mH for coils) and `response`
computes the curves twice, with the ideal values and with the rounded ones, so the dialog can
draw the ideal sum as the gray curve. The Zobel across the woofer (`re`, `le / re^2`) and the
L-pad in front of the horn driver are part of the network too: the first keeps the load of the
low pass resistive, the second brings the horn driver down to the level of the woofer and
leaves the load it presents at `re`.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, fields, replace

import numpy as np

from . import speaker_box as sb
from . import speaker_horn as sh
from .i18n import tr
from .speaker_drivers import Driver, _num as json_num, known_drivers

RHO, C_AIR, P_REF = sb.RHO, sb.C_AIR, sb.P_REF

#: setting that holds the compression drivers the user added himself, as JSON
SETTING_CD = "speaker_cd"

#: Hz, the top of every curve of a top; part 1 stops at 1 kHz, a crossover works to 20
FREQ_TOP = 20000.0
#: V, the voltage a sensitivity is quoted at: 2.83 V is one watt in eight ohm
SENS_VOLTS = 2.83

#: degrees, the coverage of the waveguide and the range the dialog allows
TH_H, TH_H_MIN, TH_H_MAX = 90.0, 40.0, 120.0
TH_V, TH_V_MIN, TH_V_MAX = 60.0, 40.0, 120.0
#: m deg Hz, Keele's rule for the width of a constant-directivity mouth: W = KEELE / (th fc)
KEELE = 25400.0
#: the exponent of the superellipse at the mouth; at the throat it is 2, an exact ellipse
N_MOUTH = 4.0
#: the exponent is never solved beyond this: above it the area is that of the rectangle
N_MAX = 40.0
#: mm, the length the rule is kept between and the range a hand may set
LENGTH_MIN, LENGTH_MAX = 30.0, 600.0
#: the rows of the area table of the waveguide, the throat and the mouth included
TABLE_ROWS = 33
#: Hz, the control frequency a waveguide is asked to hold its pattern down to by hand
F_CTRL_MIN = 300.0

#: the two crossovers; LR2 plays the horn driver in reverse, LR4 in phase
ORDERS = ("LR2", "LR4")
ORDER_LABELS = {"LR2": tr("12 dB Linkwitz-Riley"), "LR4": tr("24 dB Linkwitz-Riley")}
#: Hz, the crossover frequency the dialog allows and the fallback of a driver without f_min
FX_DEFAULT, FX_MIN, FX_MAX = 1600.0, 500.0, 5000.0
#: the Q of the diaphragm high pass and of the top end low pass of a horn driver
Q_CD = 0.7
#: dB, the most the dialog lets the user take off the horn driver by hand
PAD_MAX = 24.0
#: mm, how far behind the baffle of the woofer the horn driver may stand at most
OFFSET_MAX = 500.0
#: Hz, the band over which the level of the finished top is measured; the sensitivity of the
#: datasheet is the middle of the curve, and that is what the attenuation is set to match
PAD_LO, PAD_TOP = 200.0, 10000.0
#: dB, the dip near the crossover above which the two branches are not in order: a real woofer
#: is not the resistance the tables assume, so a few dB of droop is normal and only a hole that
#: swallows most of the level says that the polarity, the order or the offset is wrong
DIP_WARN = 5.0
#: W, the ratings resistors are wound in; a needed value above them is only reported
POWER_RATINGS = (5.0, 10.0, 20.0, 50.0)
#: W, the margin between the dissipation at full power and the rating of the resistor
POWER_MARGIN = 2.0
#: ohm, the standard impedances a cabinet is rated at
NOMINALS = (2.0, 4.0, 8.0, 16.0)
#: how low the impedance may fall of that rating before `warnings` says so
Z_SAG = 0.8


def _num(value, name: str) -> float:
    """A size as a float, or a ValueError with the name of the field in it."""
    return sb._num(value, name)


def _angle(value: float, default: float, lo: float, hi: float) -> float:
    """A coverage angle in degrees, within the range a waveguide can be milled from."""
    v = _num(value, tr("Coverage"))
    return default if v <= 0 else min(hi, max(lo, v))


# --------------------------------------------------------------------------
#  the compression driver
# --------------------------------------------------------------------------

@dataclass
class CompressionDriver:
    """One compression driver, with only what a waveguide and a crossover ask for.

    Units as everywhere in Volura: millimetres for the throat and the bolt circle, hertz for
    the three frequencies, ohm and mH and watt for the coil and AES power. `sens` is the
    figure of the datasheet, dB SPL 1 W / 1 m *on the reference horn it was measured on*; the
    waveguide of the design is not that horn, and what it does to the level is the load factor
    of `cd_pressure`. `f_min` is the lowest crossover the maker allows and `f_top` the
    frequency where the response of the diaphragm falls; the model lets it roll off from there.
    """

    name: str = ""
    brand: str = ""
    exit_mm: float = 0.0        # mm, diameter of the throat it exits into
    re: float = 0.0             # ohm, DC resistance of the voice coil
    le: float = 0.0             # mH, inductance of the voice coil
    fs: float = 0.0             # Hz, resonance of the diaphragm
    sens: float = 0.0           # dB SPL 1 W / 1 m on the reference horn
    f_min: float = 0.0          # Hz, the lowest crossover the maker recommends
    f_top: float = 0.0          # Hz, where the response of the driver falls
    power: float = 0.0          # W AES
    bolts: int = 2              # how many the flange has
    bolt_circle: float = 0.0    # mm, diameter of the circle they lie on
    bolt_d: float = 6.5         # mm, diameter of one bolt hole
    body_d: float = 0.0         # mm, diameter of the body
    depth: float = 0.0          # mm, depth behind the flange

    @property
    def label(self) -> str:
        """One line for the comboboxes of the dialog."""
        brand = f"{self.brand} " if self.brand else ""
        return tr("{brand}{name} ({exit} mm exit)").format(
            brand=brand, name=self.name, exit=f"{self.exit_mm:g}")

    def to_dict(self) -> dict:
        """Plain dict for the setting; every value a str, int or float."""
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: dict) -> "CompressionDriver":
        """Compression driver from a dict as `to_dict` makes it; a missing key keeps default.

        Tolerant like `speaker_drivers.Driver.from_dict`: a number stored as text is read,
        one that is no number at all becomes 0, so a hand-written entry cannot lose the driver.
        """
        out = {}
        for f in fields(cls):
            if f.name not in data:
                continue
            value = data[f.name]
            if isinstance(f.default, str):
                out[f.name] = "" if value is None else str(value)
            elif isinstance(f.default, int):
                out[f.name] = int(json_num(value, 0))
            else:
                out[f.name] = json_num(value, 0.0)
        return cls(**out)


#: Generic horn drivers: round values of what a driver of that exit is worth, deliberately
#: without a brand or a datasheet, so that a top can be designed before the user knows which
#: one he will buy. The bolt circle of a 1" driver is the round flange two screws lie on; the
#: bigger ones use the square flange of four on 101.6 mm (4").
KNOWN_CD: list[CompressionDriver] = [
    CompressionDriver(
        name="1 inch exit (typical)", exit_mm=25.4, re=6.2, le=0.05, fs=900.0, sens=107.0,
        f_min=1600.0, f_top=18000.0, power=40.0,
        bolts=2, bolt_circle=76.0, bolt_d=6.5, body_d=124.0, depth=95.0,
    ),
    CompressionDriver(
        name="1.4 inch exit (typical)", exit_mm=35.6, re=6.2, le=0.08, fs=750.0, sens=108.0,
        f_min=1200.0, f_top=18000.0, power=60.0,
        bolts=4, bolt_circle=101.6, bolt_d=6.5, body_d=130.0, depth=105.0,
    ),
    CompressionDriver(
        name="2 inch exit (typical)", exit_mm=50.8, re=6.2, le=0.1, fs=550.0, sens=109.5,
        f_min=800.0, f_top=16000.0, power=80.0,
        bolts=4, bolt_circle=101.6, bolt_d=6.5, body_d=145.0, depth=115.0,
    ),
]


def known_cd() -> list[CompressionDriver]:
    """A copy of the built-in compression drivers, in the order of the combobox."""
    return [replace(d) for d in KNOWN_CD]


def find_cd(name: str, extra: list[CompressionDriver] | None = None
            ) -> CompressionDriver | None:
    """The known (or extra) compression driver with this name; None when there is none."""
    for driver in list(KNOWN_CD) + list(extra or []):
        if driver.name == name:
            return replace(driver)
    return None


def default_cd() -> CompressionDriver:
    """The compression driver the dialog falls back on: the 1" generic one."""
    return replace(KNOWN_CD[0])


def default_woofer() -> Driver:
    """The driver the top falls back on: the first woofer of the datasheet list."""
    drivers = [d for d in known_drivers() if d.kind == "woofer"]
    return (drivers or known_drivers() or [Driver()])[0]


def cds_to_json(drivers: list[CompressionDriver]) -> str:
    """The compression drivers of the user as the JSON text of the setting."""
    return json.dumps([d.to_dict() for d in drivers], ensure_ascii=False)


def cds_from_json(text: str) -> list[CompressionDriver]:
    """Compression drivers from the JSON text of the setting; unusable input gives []."""
    if not text:
        return []
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        return []
    if not isinstance(data, list):
        return []
    out = []
    for item in data:
        if isinstance(item, dict):
            driver = CompressionDriver.from_dict(item)
            if driver.name:
                out.append(driver)
    return out


# --------------------------------------------------------------------------
#  the waveguide
# --------------------------------------------------------------------------

def tan_half(deg: float) -> float:
    """tan of half a coverage angle; a nonsensical angle flares as little as possible."""
    return math.tan(math.radians(min(max(float(deg), 1.0), 179.0)) / 2.0)


def superellipse_area(a: float, b: float, n: float) -> float:
    """mm2, the area of `|x/a|^n + |y/b|^n = 1`: `4 a b Gamma(1 + 1/n)^2 / Gamma(1 + 2/n)`.

    For `n = 2` the gamma's make it the ellipse `pi a b`; for a large `n` the corners fill in
    and the area goes to the rectangle `4 a b`, which is what a milled mouth with flat sides
    and round corners is. The exponent is kept between 2 and `N_MAX`, where the gamma's stay
    well behaved.
    """
    n = min(max(float(n), 2.0), N_MAX)
    a, b = max(0.0, float(a)), max(0.0, float(b))
    return 4.0 * a * b * (math.gamma(1.0 + 1.0 / n) ** 2 / math.gamma(1.0 + 2.0 / n))


def section_outline(a: float, b: float, n: float, count: int = 96) -> np.ndarray:
    """mm, the closed outline of one section of the waveguide, `count` points round.

    The superellipse is drawn with the usual parametrisation,
    `x = a sign(cos t) |cos t|^(2/n)`, which is the exact curve for every exponent; the first
    point comes back at the end, so the array is a closed loop for `vector2d`.
    """
    n = min(max(float(n), 2.0), N_MAX)
    m = max(4, int(count))
    t = np.linspace(0.0, 2.0 * math.pi, m, endpoint=False)
    c, s = np.cos(t), np.sin(t)
    k = 2.0 / n
    out = np.column_stack([max(0.0, float(a)) * np.sign(c) * np.abs(c) ** k,
                           max(0.0, float(b)) * np.sign(s) * np.abs(s) ** k])
    return np.vstack([out, out[:1]])


def mouth_width(th_deg: float, f_ctrl: float) -> float:
    """m, the width of the mouth Keele's rule asks for in the plane of `th_deg`.

    `W = KEELE / (th_deg * f_ctrl)`: the higher the frequency the pattern has to hold and the
    wider the coverage, the narrower the mouth may be. At 90 degrees and 1000 Hz it is 282 mm,
    which is the number the constant was fitted to.
    """
    th = _angle(th_deg, TH_H, TH_H_MIN, TH_H_MAX)
    return KEELE / (th * max(1.0, _num(f_ctrl, tr("Pattern frequency"))))


def rule_length(r0: float, th_deg: float, width: float) -> float:
    """mm, the length at which the plane of `th_deg` reaches the half width `width / 2`.

    The half width grows as `sqrt(r0^2 + (z tan(th/2))^2)`, so the mouth of a plane that is
    smaller than the throat itself needs no length at all and gives 0.
    """
    r0 = max(0.0, float(r0))
    half = 500.0 * max(0.0, float(width))          # m -> mm, the half width of the mouth
    if half <= r0:
        return 0.0
    return math.sqrt(half * half - r0 * r0) / tan_half(th_deg)


def waveguide(design: Design) -> dict:
    """The waveguide of a design: its length, its mouth and the table of its sections.

    Every plane opens at `tan(th / 2)` from a throat that is the exit of the driver and stops
    growing when it has reached the half width Keele's rule asked for; a plane that is done
    early runs on straight walls for the rest of the length, which is what the waveguides of a
    real compression driver do and what keeps the mouth the size of the coverage instead of the
    size of the length. The length itself is the bigger of the two the planes need, so at least
    one plane is a pure flare and the other one loses nothing. A `length` on the design
    overrides the rule - that is how a waveguide that has to fit in an existing front is
    shortened, and the mouth then ends smaller than the rule wanted.

    The sections are the superellipse of the exponent `2 + (N_MOUTH - 2) (z/L)^2`, so it starts
    as a circle and ends with flat sides; the table is `TABLE_ROWS` rows of
    `(z mm, a mm, b mm, n, area m2)` and `points` is the same table as `(z mm, area m2)`, the
    form `speaker_horn.segments_of_table` reads. `mouth_w` and `mouth_h` are the full sizes of
    the mouth, so the front of the top can be built round them.
    """
    d = clamp(design)
    r0 = 0.5 * max(1.0, d.cd.exit_mm)
    fc = d.f_ctrl_used
    wh, wv = mouth_width(d.th_h, fc), mouth_width(d.th_v, fc)
    length = max(rule_length(r0, d.th_h, wh), rule_length(r0, d.th_v, wv))
    if d.length > 0:
        length = d.length
    length = min(LENGTH_MAX, max(LENGTH_MIN, length))
    th, tv = tan_half(d.th_h), tan_half(d.th_v)
    ah, av = max(500.0 * wh, r0), max(500.0 * wv, r0)       # mm, where a plane stops opening
    table = []
    for i in range(int(TABLE_ROWS)):
        z = length * i / (TABLE_ROWS - 1)
        a = min(math.sqrt(r0 * r0 + (z * th) ** 2), ah)
        b = min(math.sqrt(r0 * r0 + (z * tv) ** 2), av)
        n = 2.0 + (N_MOUTH - 2.0) * (z / length) ** 2
        table.append((z, a, b, n, superellipse_area(a, b, n) * 1e-6))
    return {"L": length, "r0": r0, "f_ctrl": fc, "th_h": d.th_h, "th_v": d.th_v,
            "space": d.space, "mouth_w": table[-1][1] * 2.0, "mouth_h": table[-1][2] * 2.0,
            "rule_w": ah * 2.0, "rule_h": av * 2.0,
            "mouth_area": table[-1][4], "throat_area": table[0][4], "table": table,
            "points": [(z, s) for z, _a, _b, _n, s in table]}


def waveguide_load(wg: dict, f):
    """Pa s / m5 the waveguide presents at its throat, at these frequencies.

    The area table is walked as the Webster chain of `speaker_horn`: the same exact conical
    segments as the duct of a bass horn, out of the table and into the piston of the mouth in
    the room of the design (`space`, the half space of a cabinet on the floor when the table
    comes without one). A waveguide of a few centimetres is short against a wavelength and its
    wall is far from the boundary layer that matters, so the wave number is left real and the
    losses of `speaker_horn.attenuation` are not needed.
    """
    f = np.maximum(np.atleast_1d(np.asarray(f, dtype=float)), 1.0)
    segs = sh.segments_of_table(wg["points"], f_top=FREQ_TOP)
    mat = sh.chain(segs, 2.0 * np.pi * f / C_AIR)
    zl = sh.mouth_load(wg["mouth_area"], f, wg.get("space", "half"))
    return (mat[..., 0, 0] * zl + mat[..., 0, 1]) / (mat[..., 1, 0] * zl + mat[..., 1, 1])


def waveguide_cutoff(design: Design) -> float:
    """Hz, the flare cutoff of the waveguide: `speaker_horn.flare_cutoff` on its area table.

    The same number as for a horn of boards - an exponential horn of the same throat, mouth and
    length - is what says how low the waveguide still loads the driver; `warnings` asks for the
    pattern frequency a good deal above it.
    """
    wg = waveguide(design)
    return sh.flare_cutoff(wg["throat_area"], wg["mouth_area"], wg["L"])


# --------------------------------------------------------------------------
#  what the user asks for
# --------------------------------------------------------------------------

class Design:
    """What the user asks for: the woofer and its box, the horn driver on its waveguide and
    the crossover that divides the signal between them.

    Plain attributes so that the dialog can bind a field to a widget. The fields of the box
    are those of part 1 and mean the same thing there: a volume, a tuning or a power of 0 is
    left for the alignment and for the datasheet. Of the top itself: an `fx` of 0 is the
    recommendation of the horn driver, an `f_ctrl` of 0 keeps the coverage down to the
    crossover and a `length` of 0 follows the rule of `waveguide`, while a `pad` of 0 is the
    attenuation that brings the horn driver to the level of the woofer. A top of 0 everywhere
    is therefore a complete cabinet. Millimetres, litres, hertz, ohm, millihenry and watt as
    everywhere in Volura; the areas of the waveguide are m2 because that is what the Webster
    chain of part 2 wants.
    """

    def __init__(self, driver: Driver, cd: CompressionDriver, count: int = 1,
                 wiring: str = "parallel", box: str = "vented", alignment: str = "flat",
                 qtc: float = sb.QTC_FLAT, vb: float = 0.0, fb: float = 0.0,
                 port_kind: str = "round", port_count: int = 1, port_area: float = 0.0,
                 port_side: str = "bottom", printed_port: bool = True,
                 thickness: float = sb.THICKNESS, joints: str = "butt", shape: str = "golden",
                 lock_width: float = 0.0, lock_height: float = 0.0, extra: float = 0.0,
                 terminal: float = 70.0, free_space: bool = False, power: float = 0.0,
                 filters: bool = True, hipass: float = 0.0,
                 th_h: float = TH_H, th_v: float = TH_V, f_ctrl: float = 0.0,
                 length: float = 0.0, fx: float = 0.0, order: str = "LR4", pad: float = 0.0,
                 zobel: bool = True, cd_offset: float = 0.0, space: str = "half"):
        self.driver = driver
        self.cd = cd
        self.count = int(count)
        self.wiring = wiring if wiring in ("parallel", "series") else "parallel"
        self.box = box if box in sb.BOX_TYPES else "vented"
        self.alignment = alignment if alignment in sb.ALIGNMENTS else "flat"
        self.qtc = _num(qtc, tr("Target Qtc"))
        self.vb = _num(vb, "Vb")
        self.fb = _num(fb, "fb")
        self.port_kind = port_kind if port_kind in sb.PORT_KINDS else "round"
        self.port_count = int(port_count)
        self.port_area = _num(port_area, tr("Port area"))
        self.port_side = port_side if port_side in ("bottom", "side") else "bottom"
        self.printed_port = bool(printed_port)
        self.thickness = _num(thickness, tr("Panel thickness"))
        self.joints = joints if joints in sb.JOINTS else "butt"
        self.shape = shape if shape in ("golden", "lock") else "golden"
        self.lock_width = _num(lock_width, tr("Width"))
        self.lock_height = _num(lock_height, tr("Height"))
        self.extra = _num(extra, tr("Bracing"))
        self.terminal = _num(terminal, tr("Terminal plate"))
        self.free_space = bool(free_space)
        self.power = _num(power, tr("Power"))
        self.filters = bool(filters)
        self.hipass = _num(hipass, tr("High-pass"))
        self.th_h = _angle(th_h, TH_H, TH_H_MIN, TH_H_MAX)
        self.th_v = _angle(th_v, TH_V, TH_V_MIN, TH_V_MAX)
        self.f_ctrl = _num(f_ctrl, tr("Pattern frequency"))
        self.length = _num(length, tr("Waveguide length"))
        self.fx = _num(fx, tr("Crossover frequency"))
        self.order = order if order in ORDERS else "LR4"
        self.pad = _num(pad, tr("Attenuation"))
        self.zobel = bool(zobel)
        self.cd_offset = _num(cd_offset, tr("Driver offset"))
        self.space = space if space in sh.SPACES else "half"

    # ------------------------------------------------------------- the settings

    @property
    def power_used(self) -> float:
        """The wattage the woofer is computed at: the wattage of the datasheet otherwise."""
        return self.power if self.power > 0 else max(0.0, float(self.driver.pe))

    @property
    def fx_used(self) -> float:
        """Hz, the crossover frequency: the minimum of the horn driver, up to a round 100."""
        if self.fx > 0:
            return min(FX_MAX, max(FX_MIN, self.fx))
        if self.cd.f_min > 0:
            return min(FX_MAX, max(FX_MIN, 100.0 * math.ceil(self.cd.f_min / 100.0)))
        return FX_DEFAULT

    @property
    def f_ctrl_used(self) -> float:
        """Hz, how low the waveguide keeps its coverage: down to the crossover by default."""
        if self.f_ctrl > 0:
            return min(FREQ_TOP, max(F_CTRL_MIN, self.f_ctrl))
        return self.fx_used

    @property
    def hipass_used(self) -> float:
        """Hz, the subsonic filter of the box; 0 = none. It sits in front of the crossover."""
        if not self.filters:
            return 0.0
        if self.hipass > 0:
            return self.hipass
        if self.box != "vented" or self.fb <= 0:
            return 0.0
        return sb.HIPASS_FACTOR * self.fb

    def with_(self, **changes) -> "Design":
        """A copy with these attributes changed; what is 0 is still left for the rules."""
        out = Design(self.driver, self.cd, **{k: getattr(self, k) for k in _DESIGN_FIELDS})
        for key, value in changes.items():
            setattr(out, key, value)
        return out


_DESIGN_FIELDS = (
    "count", "wiring", "box", "alignment", "qtc", "vb", "fb", "port_kind", "port_count",
    "port_area", "port_side", "printed_port", "thickness", "joints", "shape", "lock_width",
    "lock_height", "extra", "terminal", "free_space", "power", "filters", "hipass",
    "th_h", "th_v", "f_ctrl", "length", "fx", "order", "pad", "zobel", "cd_offset", "space",
)


def clamp(design: Design) -> Design:
    """A copy with every size within what a top can be built from.

    The dialog clamps while typing, but a design from a setting or from a script may be off;
    nothing here may make the geometry, the network or the physics hang. A 0 stays a 0: it is
    the value that says "the rule decides", and the rules above clamp what they decide.
    """
    out = design.with_()
    out.count = min(4, max(1, int(design.count)))
    out.wiring = design.wiring if design.wiring in ("parallel", "series") else "parallel"
    out.box = design.box if design.box in sb.BOX_TYPES else "vented"
    out.alignment = design.alignment if design.alignment in sb.ALIGNMENTS else "flat"
    out.joints = design.joints if design.joints in sb.JOINTS else "butt"
    out.shape = design.shape if design.shape in ("golden", "lock") else "golden"
    out.port_kind = design.port_kind if design.port_kind in sb.PORT_KINDS else "round"
    out.port_count = min(4, max(1, int(design.port_count)))
    if design.port_kind == "corners":
        out.port_count = 4
    elif design.port_kind == "slot":
        out.port_count = 1
    out.port_side = design.port_side if design.port_side in ("bottom", "side") else "bottom"
    out.space = design.space if design.space in sh.SPACES else "half"
    out.order = design.order if design.order in ORDERS else "LR4"
    out.th_h = _angle(design.th_h, TH_H, TH_H_MIN, TH_H_MAX)
    out.th_v = _angle(design.th_v, TH_V, TH_V_MIN, TH_V_MAX)
    out.qtc = min(4.0, max(0.2, design.qtc))
    out.thickness = min(sb.THICKNESS_MAX, max(sb.THICKNESS_MIN, design.thickness))
    out.f_ctrl = 0.0 if design.f_ctrl <= 0 else min(FREQ_TOP, max(F_CTRL_MIN, design.f_ctrl))
    out.length = 0.0 if design.length <= 0 else min(LENGTH_MAX, max(LENGTH_MIN, design.length))
    out.fx = 0.0 if design.fx <= 0 else min(FX_MAX, max(FX_MIN, design.fx))
    out.pad = min(PAD_MAX, max(0.0, design.pad))
    out.cd_offset = min(OFFSET_MAX, max(0.0, design.cd_offset))
    for name in ("vb", "fb", "port_area", "extra", "terminal", "power", "hipass",
                 "lock_width", "lock_height"):
        setattr(out, name, max(0.0, getattr(design, name)))
    return out


def defaults() -> dict:
    """What the dialog of a top starts with: a woofer in a vented box and a 1" driver on 90x60.

    Nothing here is filled in beyond what the drivers themselves say: the volume, the tuning,
    the crossover frequency, the length of the waveguide and the attenuation stay 0 so that the
    alignment, the datasheet and the rules of this file decide them.
    """
    return {
        "driver": default_woofer().name,
        "cd": default_cd().name,
        "count": 1,
        "wiring": "parallel",
        "box": "vented",
        "alignment": "flat",
        "qtc": sb.QTC_FLAT,
        "vb": 0.0,
        "fb": 0.0,
        "port_kind": "slot",
        "port_count": 1,
        "port_area": 0.0,
        "port_side": "bottom",
        "printed_port": True,
        "thickness": sb.THICKNESS,
        "joints": "butt",
        "shape": "golden",
        "lock_width": 0.0,
        "lock_height": 0.0,
        "extra": 0.0,
        "terminal": 70.0,
        "free_space": False,
        "power": 0.0,
        "filters": True,
        "hipass": 0.0,
        "th_h": TH_H,
        "th_v": TH_V,
        "f_ctrl": 0.0,
        "length": 0.0,
        "fx": 0.0,
        "order": "LR4",
        "pad": 0.0,
        "zobel": False,
        "cd_offset": 0.0,
        "space": "half",
    }


def box_design(design: Design, aligned: bool = True) -> sb.Design:
    """The design of part 1 that the woofer of this top lives in.

    The low-pass of part 1 is switched off because the crossover *is* the low-pass here, and
    the subsonic filter too, because that one sits in the DSP in front of the crossover and
    `prefilter` applies it to both branches once; a design without a volume or without a
    tuning gets them from its alignment, as the curves of part 1 do. The kind is "bass", the
    nearest cabinet Volura knows: a top is not a cabinet of part 1, and the kind of a design
    only decides the default low-pass, which is switched off anyway.
    """
    d = clamp(design)
    out = sb.Design(d.driver.with_qts(), count=d.count, wiring=d.wiring, kind="bass",
                    box=d.box, alignment=d.alignment, qtc=d.qtc, vb=d.vb, fb=d.fb,
                    port_kind=d.port_kind, port_count=d.port_count, port_area=d.port_area,
                    port_side=d.port_side, printed_port=d.printed_port,
                    thickness=d.thickness, joints=d.joints, shape=d.shape,
                    lock_width=d.lock_width, lock_height=d.lock_height, extra=d.extra,
                    power=d.power, free_space=d.free_space, filters=False, hipass=0.0,
                    lowpass=0.0, terminal=d.terminal)
    if aligned and (out.vb <= 0 or (out.box == "vented" and out.fb <= 0)):
        out = sb.align(out)
    return out


# --------------------------------------------------------------------------
#  the crossover
# --------------------------------------------------------------------------

SQRT2 = math.sqrt(2.0)

#: the ladder of both branches as `(g, kind)`, from the series element on, then in parallel,
#: and so on to the driver. The `g` of a coil means `g R / w_x` and that of a capacitor
#: `g / (w_x R)`, with `R` the resistance of the driver behind the section and `w_x` the
#: angular crossover frequency. LR2 is two second-order sections of the same components and a
#: double pole: each branch is -6 dB at `fx` and the high pass has to play in reverse for the
#: sum to be flat. LR4 is one Butterworth section squared; its two branches are in phase and
#: the sum is flat the same way. Both are exact for a resistive load, which is what the Zobel
#: and the L-pad are for.
_LR = {
    "LR2": {"lp": ((2.0, "L"), (0.5, "C")),
            "hp": ((0.5, "C"), (2.0, "L"))},
    "LR4": {"lp": ((4.0 * SQRT2 / 3.0, "L"), (9.0 * SQRT2 / 8.0, "C"),
                   (2.0 * SQRT2 / 3.0, "L"), (SQRT2 / 4.0, "C")),
            "hp": ((3.0 * SQRT2 / 8.0, "C"), (4.0 * SQRT2 / 9.0, "L"),
                   (3.0 * SQRT2 / 4.0, "C"), (2.0 * SQRT2, "L"))},
}

#: one decade of the E12 series, the values capacitors and resistors are made in
E12 = (1.0, 1.2, 1.5, 1.8, 2.2, 2.7, 3.3, 3.9, 4.7, 5.6, 6.8, 8.2)

POS_LABELS = {"s": tr("Series"), "p": tr("Parallel")}
WHAT_LABELS = {"L": tr("Coil"), "C": tr("Capacitor"), "R": tr("Resistor")}


def preferred(value: float) -> float:
    """The nearest value of the E12 series, for a capacitance or a resistance."""
    if not value > 0:
        return 0.0
    k = 10.0 ** math.floor(math.log10(value))
    want = [m * k for m in E12] + [10.0 * k]
    return min(want, key=lambda v: abs(math.log(v / value)))


def coil(value: float) -> float:
    """H, the nearest coil of the values they are wound in: steps of 0.01 mH."""
    return 0.0 if not value > 0 else round(value * 1e5) * 1e-5


def rating(watts: float) -> float:
    """W, the smallest rating a resistor is wound in that takes this much.

    0 means that none of the usual ratings is enough; `warnings` says so instead of quietly
    naming a value that does not exist.
    """
    return next((v for v in POWER_RATINGS if v >= watts), 0.0)


def nominal(z_min: float) -> float:
    """ohm, the impedance to rate the top at when its load never falls under `z_min`."""
    if not z_min > 0:
        return NOMINALS[-1]
    return min(NOMINALS, key=lambda v: abs(math.log(v / (z_min / Z_SAG))))


def fmt(kind: str, value: float) -> str:
    """The value of one component, as it is written on it."""
    if kind == "L":
        return f"{value * 1e3:.2f} mH"
    if kind == "C":
        return f"{value * 1e6:.1f} uF"
    return f"{value:.1f} ohm"


def pad_need(design: Design) -> float:
    """dB the horn driver is above the woofer, also when that is more than a pad can take."""
    d = clamp(design)
    if d.pad > 0:
        return d.pad
    if d.cd.sens <= 0:
        return 0.0
    return d.cd.sens - sb.model_sensitivity(box_design(d))


def pad_db(design: Design) -> float:
    """dB, what the horn branch gives back: the difference of the two sensitivities."""
    return min(PAD_MAX, max(0.0, pad_need(clamp(design))))


def pad_of(design: Design) -> dict:
    """The L-pad in front of the horn driver: its dB, its two resistors and what they burn.

    `db` off the horn driver with the load still `R` at the input of the pad, which is what the
    ladder of the high pass is built on: the series resistor takes `R (n - 1) / n` and the one
    across the driver `R / (n - 1)`, with `n = 10^(db / 20)`. The input of a pad like that *is*
    `R`, so at the power of the amplifier it burns `P (1 - 1 / n)` in the series one and
    `P (n - 1) / n^2` in the parallel one - the series resistor alone is nearly the whole
    difference between the two sensitivities, which is why an L-pad is a waste of watts and a
    low-sensitivity horn driver is the better answer. The wattage of the amplifier is the worst
    case a passive crossover meets: the steep flank of the high pass keeps most of the power of
    the woofer out of the horn driver, but a resistor is bought for the case that burns it.
    """
    d = clamp(design)
    db = pad_db(d)
    if db <= 0.001:
        return {"db": 0.0, "series": 0.0, "parallel": 0.0, "series_real": 0.0,
                "parallel_real": 0.0, "watts_series": 0.0, "watts_parallel": 0.0}
    r = max(1.0, d.cd.re)
    n = 10.0 ** (db / 20.0)
    p = max(0.0, d.power_used) * POWER_MARGIN
    series, parallel = r * (n - 1.0) / n, r / (n - 1.0)
    return {"db": db, "series": series, "parallel": parallel,
            "series_real": preferred(series), "parallel_real": preferred(parallel),
            "watts_series": p * (1.0 - 1.0 / n), "watts_parallel": p * (n - 1.0) / (n * n)}


def zobel_of(design: Design) -> dict:
    """The Zobel across the woofer: `re` ohm and `le / re^2` farad, in series with each other.

    That pair is as flat as `re` at every frequency when `le` is the inductance of the voice
    coil, so the low pass sees a resistance instead of a coil that rises with the frequency and
    makes the top end of the branch too quiet. Off by default, because it only works above the
    resonance of the box and a cheap woofer has little inductance to cancel.
    """
    d = clamp(design)
    re, le = float(d.driver.re), float(d.driver.le)
    if not d.zobel or re <= 0 or le <= 0:
        return {"ohm": 0.0, "uf": 0.0}
    return {"ohm": preferred(re), "uf": 1e3 * le / (re * re)}


def parts(design: Design) -> dict:
    """The components of both branches, the ideal ones and the ones that can be bought.

    The design values are those of the resistive case at `R` - `re` of the group of woofers
    for the low pass, `re` of the horn driver for the high pass - and `network` solves what
    the same ladder does to the real, complex driver. Coils are rounded to 0.01 mH and
    everything else to the E12 series; that is what the shop has, and the difference with the
    ideal value is what the dialog draws as the gray curve.
    """
    d = clamp(design)
    w0 = 2.0 * math.pi * d.fx_used
    rl = max(1.0, sb.elements(box_design(d))["re_amp"])
    rh = max(1.0, d.cd.re)

    def ladder_of(section, r):
        ideal = [(("s" if i % 2 == 0 else "p"), kind,
                  g * r / w0 if kind == "L" else g / (w0 * r))
                 for i, (g, kind) in enumerate(section)]
        real = [(pos, kind, coil(v) if kind == "L" else preferred(v))
                for pos, kind, v in ideal]
        return ideal, real

    lp, lp_real = ladder_of(_LR[d.order]["lp"], rl)
    hp, hp_real = ladder_of(_LR[d.order]["hp"], rh)
    pad = pad_of(d)
    if pad["db"] > 0:
        hp = hp + [("s", "R", pad["series"])]
        hp_real = hp_real + [("s", "R", pad["series_real"])]
    return {"fx": d.fx_used, "order": d.order, "woofer_ohm": rl, "cd_ohm": rh,
            "lp": lp, "lp_real": lp_real, "hp": hp, "hp_real": hp_real,
            "pad": pad, "zobel": zobel_of(d)}


def elements(design: Design) -> list:
    """The parts of the crossover, as rows for the dialog.

    One row per component: the branch it is in, where it stands, the value to order and what
    the ideal value would have been, so that the difference between the two is visible in the
    table. A resistor also says what it burns at full volume, with the margin of
    `POWER_MARGIN`, and the rating to order; `watts` is 0 for a coil and a `rating` of 0 says
    that the biggest of `POWER_RATINGS` is not enough and the level had better come off in the
    amplifier.
    """
    d = clamp(design)
    p = parts(d)
    pad = p["pad"]
    rows = []
    for branch, ideal, real in ((tr("Woofer"), p["lp"], p["lp_real"]),
                                (tr("Horn driver"), p["hp"], p["hp_real"])):
        for (pos, kind, want), (_pos, _kind, value) in zip(ideal, real):
            burn = pad["watts_series"] if kind == "R" and pad["db"] > 0 else 0.0
            rows.append({"branch": branch, "pos": POS_LABELS[pos], "what": WHAT_LABELS[kind],
                         "ideal": fmt(kind, want), "value": fmt(kind, value),
                         "watts": burn, "rating": rating(burn) if burn else 0.0})
    zo = p["zobel"]
    if pad["db"] > 0:
        burn = pad["watts_parallel"]
        rows.append({"branch": tr("Horn driver"), "pos": tr("Parallel"),
                     "what": tr("Resistor"), "ideal": fmt("R", pad["parallel"]),
                     "value": fmt("R", pad["parallel_real"]),
                     "watts": burn, "rating": rating(burn)})
    if zo["uf"] > 0:
        rows.append({"branch": tr("Woofer"), "pos": tr("Parallel"),
                     "what": tr("Zobel network"), "ideal": "",
                     "value": f"{zo['ohm']:.1f} ohm + {zo['uf']:.1f} uF",
                     "watts": 0.0, "rating": 0.0})
    return rows


def _impedance(kind: str, value: float, w):
    """The impedance of one component at these angular frequencies."""
    if kind == "L":
        return 1j * w * value
    if kind == "C":
        return -1j / (w * value)
    return np.full(np.shape(w), complex(value))


def ladder(elems, load, w) -> tuple:
    """What a chain of `elems` in front of `load` does: its transfer and its input impedance.

    The elements are `(position, kind, value)` in henry, farad and ohm, read from the
    amplifier towards the driver. Each section is a two-port and the matrices multiply into
    one `(A B; C D)`, which with the load across the output gives `1 / (A + B / Z)` for the
    voltage that arrives and `(A Z + B) / (C Z + D)` for what the amplifier sees. An element
    in parallel with a driver is not a filter on its own but a divider with the impedance of
    that driver, which is exactly why the ladder is solved like this instead of read from a
    table of the resistive case.
    """
    a = np.ones(w.shape, dtype=complex)
    b = np.zeros(w.shape, dtype=complex)
    c = np.zeros(w.shape, dtype=complex)
    d = np.ones(w.shape, dtype=complex)
    for pos, kind, value in elems:
        z = _impedance(kind, value, w)
        if pos == "s":
            b, d = a * z + b, c * z + d
        else:
            a, c = a + b / z, c + d / z
    return 1.0 / (a + b / load), (a * load + b) / (c * load + d)


def prefilter(freqs, design: Design) -> np.ndarray:
    """What the subsonic filter of the box does; it stands in front of both branches.

    Part 1 knows the high pass that protects a vented box below its tuning and applies it to
    its own curve. Here the same curve sits in front of the crossover, so the horn driver is
    cut as well - which is what a passive top does and what an active one has to do in its DSP.
    """
    d = clamp(design)
    bd = box_design(d)
    return sb.filter_response(freqs, bd.with_(filters=d.filters, hipass=d.hipass))


def frequencies(count: int = 241):
    """Hz, the grid of the curves: the same third of an octave as part 1, up to 20 kHz."""
    return np.logspace(math.log10(sb.FREQ_LO), math.log10(FREQ_TOP), int(count))


def woofer_pressure(design: Design, freqs) -> np.ndarray:
    """Pa (complex) at one metre of one volt at the terminals of the woofer in its box.

    The model of part 1 is linear in the drive: `loop_currents` at 1 W gives the volume
    velocity of a group through which `sqrt(1 / (n re))` ampere flows per motor, and one volt
    across the group sends `1 / Z` through it - divided by `n` when the drivers stand in
    parallel, because then each of them only takes its part. The pressure of that volume
    velocity is the formula of `speaker_box.pressure_spl`, here without the absolute sign so
    that the two branches can be added as waves and not as levels.
    """
    d = clamp(design)
    bd = box_design(d)
    e = sb.elements(bd)
    f = np.maximum(np.asarray(freqs, dtype=float), 0.1)
    _ud, _up, u0, zb = sb.loop_currents(bd, f, 1.0, filtered=False)
    z = sb.impedance(e, bd, f, zb)
    share = 1.0 if d.wiring == "series" else 1.0 / e["n"]
    u = u0 * math.sqrt(max(e["n"], 1) * max(e["re"], 0.1)) * share / z
    area = 2.0 * math.pi * sb.R_MIC if not d.free_space else 4.0 * math.pi * sb.R_MIC
    return 2j * math.pi * f * sb.RHO * u / area


def qsec(kind: str, f0: float, freqs, q: float) -> np.ndarray:
    """Second-order section at `f0` with damping `q`, as a complex response; 1 if no `f0`."""
    f = np.maximum(np.asarray(freqs, dtype=float), 1e-9)
    if f0 <= 0:
        return np.ones(f.shape, dtype=complex)
    s = 1j * f / f0
    if kind == "lp":
        return 1.0 / (1.0 + s / q + s * s)
    return 1.0 / (1.0 + q / s + 1.0 / (s * s))


def cd_pressure(design: Design, freqs) -> np.ndarray:
    """Pa (complex) at one metre of one volt at the terminals of the horn driver.

    The sensitivity of the datasheet is the pressure of 1 W in `re` on the reference horn, so
    `sqrt(re)` volts give `P_REF 10^(sens / 20)` pascal. The waveguide in front of the driver
    is not that horn, and the difference is the resistance the throat presents to the
    diaphragm: `sqrt(Re Z_st A_throat / (rho c))` is the volume velocity the same force
    drives, and the pressure follows it. That factor is normalised to its own median over the
    band the driver plays, so the figure of the datasheet is kept where it was measured and
    only the *shape* of the flare is added. `fs` and `f_top` are the diaphragm, and
    `cd_offset` is the delay of the horn driver standing behind the baffle of the woofer.
    """
    d = clamp(design)
    f = np.maximum(np.asarray(freqs, dtype=float), 0.1)
    out = (P_REF * 10.0 ** (max(d.cd.sens, 0.0) / 20.0) / math.sqrt(max(d.cd.re, 1.0))
           * qsec("hp", d.cd.fs, f, Q_CD) * qsec("lp", d.cd.f_top, f, Q_CD))
    wg = waveguide(d)
    z = np.sqrt(np.maximum(np.real(waveguide_load(wg, f)), 1e-12) * wg["throat_area"]
                / (RHO * C_AIR))
    lo, hi = d.fx_used, min(d.cd.f_top if d.cd.f_top > 0 else FREQ_TOP, FREQ_TOP)
    inside = (f >= lo) & (f <= hi)
    if np.any(inside):
        med = float(np.median(z[inside]))
        if med > 0:
            z = z / med
    return out * z * np.exp(-2j * math.pi * f * d.cd_offset / (1000.0 * C_AIR))


def network(freqs, design: Design, real: bool = True) -> dict:
    """The two branches solved as the network they are, at these frequencies.

    `h_lp` and `h_hp` are the complex voltage that reaches the woofer and the horn driver of
    one volt at the input, with the subsonic filter in front of both; `impedance` is what the
    amplifier drives. The Zobel hangs across the woofer and so is part of the load of the low
    pass; the resistor the pad puts across the horn driver is the load of the high pass, so
    the transfer of that branch ends in front of the driver itself and not in front of the pad.
    """
    d = clamp(design)
    f = np.maximum(np.asarray(freqs, dtype=float), 0.1)
    w = 2.0 * math.pi * f
    p = parts(d)
    pad, zo = p["pad"], p["zobel"]
    bd = box_design(d)
    _ud, _up, _u0, zb = sb.loop_currents(bd, f, 1.0, filtered=False)
    load_w = sb.impedance(sb.elements(bd), bd, f, zb)
    if zo["uf"] > 0:
        zp = zo["ohm"] - 1j / (w * zo["uf"] * 1e-6)
        load_w = 1.0 / (1.0 / load_w + 1.0 / zp)
    load_c = max(1.0, d.cd.re) + 1j * w * d.cd.le * 1e-3
    if pad["db"] > 0:
        load_c = 1.0 / (1.0 / load_c + 1.0 / (pad["parallel_real"] if real
                                             else pad["parallel"]))
    h_lp, z_lp = ladder(p["lp_real" if real else "lp"], load_w, w)
    h_hp, z_hp = ladder(p["hp_real" if real else "hp"], load_c, w)
    pre = prefilter(f, d)
    return {"freqs": f, "h_lp": pre * h_lp, "h_hp": pre * h_hp,
            "impedance": 1.0 / (1.0 / z_lp + 1.0 / z_hp), "z_lp": z_lp, "z_hp": z_hp}


def _spl(p):
    """dB SPL of a complex pressure in pascal."""
    return 20.0 * np.log10(np.maximum(np.abs(p), 1e-30) / P_REF)


def plateau(freqs, spl, design: Design) -> float:
    """dB SPL, the level of the middle of a curve: what the datasheet would quote."""
    f, y = np.asarray(freqs, dtype=float), np.asarray(spl, dtype=float)
    if y.size == 0:
        return 0.0
    inside = (f >= PAD_LO) & (f <= PAD_TOP)
    return float(np.median(y[inside])) if np.any(inside) else float(np.median(y))


def response(design: Design, freqs=None, volts: float = SENS_VOLTS) -> dict:
    """The curves of the finished top, as arrays over `freqs`.

    `spl` is the dB SPL at one metre of the two branches together, driven by `volts` volts, and
    `spl_ideal` the same with the components of the drawing instead of the ones of the shop;
    `woofer` and `cd` are the branches on their own, so the dialog can show where the sum comes
    from. `impedance` is the load of the amplifier and `dip` how much the level near the
    crossover falls under the level of the rest of the band - the number that says whether the
    polarity of LR2 and the offset of the horn driver are right. An LR2 plays its horn branch
    in reverse, which is the only difference between the two orders at the listening position.
    """
    d = clamp(design)
    f = frequencies() if freqs is None else np.asarray(freqs, dtype=float)
    v = SENS_VOLTS if volts is None else max(0.0, _num(volts, tr("Voltage")))
    pw, pc = woofer_pressure(d, f), cd_pressure(d, f)
    out = {}
    for real in (True, False):
        net = network(f, d, real)
        lo = pw * net["h_lp"] * v
        hi = pc * net["h_hp"] * v
        if d.order == "LR2":
            hi = -hi
        out[real] = {"woofer": _spl(lo), "cd": _spl(hi), "spl": _spl(lo + hi)}
    z = network(f, d, True)["impedance"]
    z_min = float(np.min(np.abs(z))) if z.size else 0.0
    near = (f >= d.fx_used / 2.0) & (f <= 2.0 * d.fx_used)
    dip = 0.0
    if np.any(near):
        dip = plateau(f, out[True]["spl"], d) - float(np.min(out[True]["spl"][near]))
    return {"freqs": f, "spl": out[True]["spl"], "spl_ideal": out[False]["spl"],
            "woofer": out[True]["woofer"], "cd": out[True]["cd"], "impedance": z,
            "z_min": z_min, "z_nominal": nominal(z_min), "volts": v, "dip": max(0.0, dip),
            "sensitivity": plateau(f, out[True]["spl"], d), "pad_db": pad_db(d),
            "pad_need": pad_need(d), "fx": d.fx_used, "order": d.order,
            "cutoff": waveguide_cutoff(d)}


def warnings(design: Design) -> list:
    """What is wrong with this top, as sentences for the dialog."""
    d = clamp(design)
    r = response(d)
    out = []
    if d.cd.f_min > 0 and d.fx_used < d.cd.f_min:
        out.append(tr("The crossover is at {f} Hz while the horn driver is not made to play "
                      "below {min} Hz; the resonance of its diaphragm will be heard.").format(
                          f=round(d.fx_used), min=round(d.cd.f_min)))
    if r["cutoff"] > d.fx_used:
        out.append(tr("The waveguide only starts loading the driver at {f} Hz, above the "
                      "crossover of {fx} Hz: a longer waveguide or a higher crossover fixes "
                      "it.").format(f=round(r["cutoff"]), fx=round(d.fx_used)))
    if d.cd.f_top > 0 and d.cd.f_top < 2.0 * d.fx_used:
        out.append(tr("The response of the horn driver falls at {top} Hz, which is close "
                      "to the crossover of {fx} Hz: this top will be missing its top "
                      "end.").format(top=round(d.cd.f_top), fx=round(d.fx_used)))
    if r["pad_need"] > PAD_MAX:
        out.append(tr("The horn driver is {v} dB above the woofer, more than the {max} dB "
                      "an L-pad takes away: choose a horn driver with a lower "
                      "sensitivity.").format(v=round(r["pad_need"], 1), max=round(PAD_MAX)))
    if r["dip"] > DIP_WARN:
        out.append(tr("The two branches take {v} dB from each other around the crossover: "
                      "the offset of the horn driver or the crossover frequency is not "
                      "right.").format(v=round(r["dip"], 1)))
    if r["z_min"] > 0 and r["z_min"] < Z_SAG * r["z_nominal"]:
        out.append(tr("The impedance falls to {v} ohm, which is low for a load rated "
                      "{nom} ohm; an amplifier does not like that.").format(
                          v=round(r["z_min"], 1), nom=round(r["z_nominal"])))
    if d.cd.power > 0 and d.power_used > POWER_MARGIN * d.cd.power:
        out.append(tr("The amplifier puts {w} W into this top while the horn driver takes "
                      "{p} W: the coil of the diaphragm will not last long.").format(
                          w=round(d.power_used), p=round(d.cd.power)))
    pad = pad_of(d)
    if pad["db"] > 0 and not rating(pad["watts_series"]):
        out.append(tr("The series resistor of the pad burns {v} W at full power, more than "
                      "the biggest rating that is wound; take the level off in the "
                      "amplifier instead.").format(v=round(pad["watts_series"] /
                                                           POWER_MARGIN)))
    return out


def summary(design: Design) -> list:
    """The top as rows for the dialog: (name, value), both ready to show."""
    d = clamp(design)
    r, wg = response(d), waveguide(d)
    band = sb.bandwidth(box_design(d))
    rows = [(tr("Woofer"), f"{d.driver.brand} {d.driver.name}".strip() or tr("unknown")),
            (tr("Drivers"), str(d.count)),
            (tr("Horn driver"), d.cd.label or tr("unknown")),
            (tr("Coverage"), tr("{h:g} x {v:g} degrees").format(h=d.th_h, v=d.th_v)),
            (tr("Waveguide"), tr("{w} x {h} mm mouth, {l} mm long").format(
                w=round(wg["mouth_w"]), h=round(wg["mouth_h"]), l=round(wg["L"]))),
            (tr("Pattern frequency"), tr("{f} Hz").format(f=round(d.f_ctrl_used))),
            (tr("Cutoff"), tr("{f} Hz").format(f=round(r["cutoff"]))),
            (tr("Crossover"), tr("{f} Hz, {order}").format(
                f=round(r["fx"]), order=str(ORDER_LABELS[d.order]))),
            (tr("Attenuation"), tr("{v} dB").format(v=round(r["pad_db"], 1))),
            (tr("Low end -3 dB"), tr("{f} Hz").format(f=round(band["f3"], 1))),
            (tr("Sensitivity"), tr("{v} dB SPL {volts} V / 1 m").format(
                v=round(r["sensitivity"], 1), volts=f"{r['volts']:g}")),
            (tr("Impedance"), tr("{nom} ohm nominal, {min} ohm minimum").format(
                nom=round(r["z_nominal"]), min=round(r["z_min"], 1)))]
    return rows
