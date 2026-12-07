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
JSON in the setting ``speaker_cds``, like the drivers of part 1.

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

**The real components** are what is on the table in front of the soldering iron: a coil is a
wire of a diameter the user chooses, with the resistance of its length in series with its
inductance, and a capacitor is a capacitance with an equivalent series resistance. Both come in
by `coil_dcr` and `ESR`, and with them on, `network` solves the same two ladders with those
resistances in series; with them off - the default - the ladder stays the ideal one of the
tables above. `part_power` drives the solved network with a pink noise spectrum at the power of
the design and says what every part burns and what voltage it has to stand, which is what the
dialog lists and what `warnings` complains about.
"""
from __future__ import annotations

import itertools
import json
import math
from dataclasses import dataclass, fields, replace

import numpy as np

import manifold3d as mf

from . import boxgen
from . import joints
from . import speaker_air as sa
from . import speaker_baffle
from . import speaker_box as sb
from . import speaker_horn as sh
from . import speaker_measure as sm
from .i18n import tr
from .speaker_drivers import Driver, _num as json_num, holes_note, known_drivers
from .vector2d import Drawing, default_layer_names, polygon_area, VPath

#: kg/m3 and m/s of the air of the models: every formula below falls back on these, and they
#: are the numbers of ``speaker_air.DEFAULT``, so a design that says nothing about its air is
#: calculated with exactly what it always was
RHO, C_AIR, P_REF = sb.RHO, sb.C_AIR, sb.P_REF

#: setting that holds the compression drivers the user added himself, as JSON; the plural keeps
#: it apart from ``speaker_cd``, the horn driver the dialog has chosen
SETTING_CD = "speaker_cds"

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
#: mm, the wall of a printed waveguide and the range the dialog allows
WALL_DEFAULT, WALL_MIN, WALL_MAX = 3.0, 1.0, 12.0
#: mm, the plate the compression driver screws on and the screw holes through it
THROAT_PLATE, THROAT_EDGE = 6.0, 8.0
#: mm, the rim round the mouth and the screws that hold a printed horn to its front
MOUTH_PLATE, MOUTH_RIM, SCREW_D, SCREW_SPACING = 5.0, 15.0, 3.5, 120.0
#: mm, the overlap the rim is given where it meets the wall, so that the boolean does not
#: read a shared edge as a handle
RIM_JOIN = 1e-3
#: mm, the play between the mouth of the waveguide and the hole in the front
MOUTH_PLAY = 1.0
#: mm, how far the mouth of a printed waveguide may be rolled back, and that range
WG_ROLL_DEFAULT, WG_ROLL_MIN, WG_ROLL_MAX = 0.0, 0.0, 50.0
#: rad, the step of the angle of that roll that gets a ring of its own: steps of `z` would
#: put one huge step where the wall turns flat onto the front and runs radially
ROLL_PHI_STEP = math.radians(3.0)
#: mm, the print bed the dialog splits a waveguide for when it has no bed of its own
BED_DEFAULT = (220.0, 220.0, 250.0)
#: mm, the bed `warnings` uses: a waveguide is a printed part, not a board cut for a small bed
WARN_BED = (420.0, 420.0, 420.0)
#: the part by which the box may exceed the alignment for the depth of the waveguide
#: before `warnings` says so in the dialog
VOLUME_DEPTH = 0.10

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

# ------------------------------------------------------------ the real components
#: ohm m, the resistivity of copper at 20 C: the temperature a coil is measured at
RHO_COPPER = 1.7241e-8
#: m, the inch, since the formula of Medhurst for the inductance of a solenoid is in inches
INCH = 0.0254
#: mm, the winding wire of a coil, and what the dialog lets the user choose between
WIRE_DEFAULT, WIRE_MIN, WIRE_MAX = 1.0, 0.2, 3.0
#: the core a coil is wound on; the turns of a coil on a ferrite or iron powder core are the
#: turns of the air core divided by the permeability the core adds
CORES = ("air", "ferrite")
CORE_LABELS = {"air": tr("air core"), "ferrite": tr("ferrite or iron powder core")}
#: the copper of a coil on a ferrite or iron powder core is about a third of that of the air
#: core of the same inductance: what the core gives in permeability, the wire has to give no
#: longer in turns. The factor is the average of the small toroids and bobbins that are sold as
#: crossover chokes, which measure a third to a half of their air core; the number is the
#: conservative end of that, and `warnings` says when the difference matters.
CORE_DCR_FACTOR = 0.35
#: the winding of a capacitor and its equivalent series resistance in ohm: a film capacitor is
#: nearly nothing next to the load it hangs in, an electrolytic is not
CAP_TYPES = ("film", "electrolytic")
CAP_LABELS = {"film": tr("film"), "electrolytic": tr("electrolytic")}
ESR = {"film": 0.01, "electrolytic": 0.3}
#: V, the working voltage a capacitor of this kind is usually made for: a bipolar electrolytic
#: is cheap up to about 50 V, a film capacitor goes far above what a crossover ever sees
CAP_VOLTAGES = {"film": 400.0, "electrolytic": 50.0}
#: V, the voltage ratings capacitors are made in; `v_rating` picks the smallest that fits
VOLTAGE_RATINGS = (50.0, 63.0, 100.0, 160.0, 250.0, 400.0)
#: the margin between the peak voltage of the signal and the rating a capacitor is bought for
VOLTAGE_MARGIN = 1.2
#: dB, the crest factor of the program: its peak over its RMS value, which is what a capacitor
#: is rated for and not the RMS. Pink noise measures around 6 dB; music goes higher.
CREST_DEFAULT, CREST_MIN, CREST_MAX = 6.0, 0.0, 24.0
#: Hz, the band over which the power of the amplifier is spread by the pink noise of
#: `part_power`; under the tuning of the box and over what a horn driver takes, nothing burns
PINK_LO, PINK_TOP = 40.0, 20000.0
#: dB, how much the wire of the coils may take off the woofer before `warnings` says so
COIL_LOSS_WARN = 1.0


def _num(value, name: str) -> float:
    """A size as a float, or a ValueError with the name of the field in it."""
    return sb._num(value, name)


def _angle(value: float, default: float, lo: float, hi: float) -> float:
    """A coverage angle in degrees, within the range a waveguide can be milled from."""
    v = _num(value, tr("Coverage"))
    return default if v <= 0 else min(hi, max(lo, v))


def _kept(value, default: float) -> float:
    """A number of a design that may have come from anywhere: the default when it is not a
    number at all. `clamp` uses it for the fields that only ever scale something."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def _kept_parts(value) -> dict:
    """The answer of the search a design carries, as a dict; anything else is no answer at all.

    `Design` and `with_` both go through here, so that handing a design `None` - which is what the
    dialog passes when there is nothing to remember - means the same as handing it nothing.
    """
    return dict(value) if isinstance(value, dict) else {}


# the measured curves a design can carry, with the kind of value each one holds; they are not
# fields of a design - see `Design` - but they do have to survive `with_` like `custom_parts`
MEASURED_FIELDS = {"woofer_frd": "db", "woofer_zma": "ohm", "cd_frd": "db", "cd_zma": "ohm"}
#: the word for one of those curves, as the summary and the dialog name it
MEASURED_WORDS = {"woofer_frd": tr("woofer FRD"), "woofer_zma": tr("woofer ZMA"),
                  "cd_frd": tr("horn driver FRD"), "cd_zma": tr("horn driver ZMA")}


def _kept_curve(value, unit: str) -> dict:
    """A measurement a design carries, as a curve; anything else is no measurement at all.

    `Design` and `with_` both go through here, so that handing a design `None` - which is what the
    dialog passes when nothing is loaded - means the same as handing it nothing. A level without a
    phase is stored with the phase that belongs to it, once, so that a redraw does not guess it
    again; a measurement of an impedance has none to guess. A curve that is already a curve is kept
    as it is, because a design is copied on every redraw and a measurement is long.
    """
    if sm.is_curve(value, unit):
        return value
    curve = sm.normalize(value)
    if curve and sm.value_key(curve) != unit:
        return {}          # a level offered as a load and the other way round is no measurement
    return sm.with_phase(curve) if unit == "db" and curve.get("phase_deg") is None else curve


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

    Every plane opens at `tan(th / 2)` from a throat that is the exit of the driver, all the
    way to the mouth. The length is the bigger of the two the planes need for the half width
    Keele's rule asks, so that plane ends exactly at its rule and the other one ends wider
    than its rule (`rule_w` / `rule_h` against `mouth_w` / `mouth_h`): straight walls in a
    plane that stopped opening would narrow its coverage, so the wider mouth is the price of
    keeping both angles. A `length` on the design
    overrides the rule - that is how a waveguide that has to fit in an existing front is
    shortened, and the mouth then ends smaller than the rule wanted. A `wg_roll` does not
    shorten anything: it ends the flare in the quarter round of `_roll_arc`, tangent to the
    wall at its own `zs` and radial at the mouth plane, so that the wall lies flat on the
    front. That opens each half axis by `wg_roll cos(alpha(zs))`, a little less than the roll
    itself, and the rim, the hole in the front and the screws follow.

    The sections are the superellipse of the exponent `2 + (N_MOUTH - 2) (z/L)^2`, so it starts
    as a circle and ends with flat sides; the table is `TABLE_ROWS` rows over the flare of
    `(z mm, a mm, b mm, n, area m2)`, with the rows of the roll's angle steps added where there
    is a roll, and `points` is the same table as `(z mm, area m2)`, the form
    `speaker_horn.segments_of_table` reads. `mouth_w` and `mouth_h` are the full sizes of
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
    arcs = _roll_arcs(d, length, r0)
    ah, av = max(500.0 * wh, r0), max(500.0 * wv, r0)       # mm, the half widths of the rule
    zs = [length * i / (TABLE_ROWS - 1) for i in range(int(TABLE_ROWS))]
    for arc in arcs:
        if arc is not None:
            zs.extend(_roll_zs(arc, length))
    table = []
    for z in _ring_zs(zs):
        a, b, n = _waveguide_axes(d, z, length, r0, arcs)
        table.append((z, a, b, n, superellipse_area(a, b, n) * 1e-6))
    return {"L": length, "r0": r0, "f_ctrl": fc, "th_h": d.th_h, "th_v": d.th_v,
            "space": d.space, "mouth_w": table[-1][1] * 2.0, "mouth_h": table[-1][2] * 2.0,
            "rule_w": ah * 2.0, "rule_h": av * 2.0,
            "mouth_area": table[-1][4], "throat_area": table[0][4], "table": table,
            "points": [(z, s) for z, _a, _b, _n, s in table]}


def waveguide_load(wg: dict, f, c: float = C_AIR, rho: float = RHO):
    """Pa s / m5 the waveguide presents at its throat, at these frequencies.

    The area table is walked as the Webster chain of `speaker_horn`: the same exact conical
    segments as the duct of a bass horn, out of the table and into the piston of the mouth in
    the room of the design (`space`, the half space of a cabinet on the floor when the table
    comes without one). A waveguide of a few centimetres is short against a wavelength and its
    wall is far from the boundary layer that matters, so the wave number is left real and the
    losses of `speaker_horn.attenuation` are not needed.
    """
    f = np.maximum(np.atleast_1d(np.asarray(f, dtype=float)), 1.0)
    segs = sh.segments_of_table(wg["points"], f_top=FREQ_TOP, c=c)
    mat = sh.chain(segs, 2.0 * np.pi * f / c, rho * c)
    zl = sh.mouth_load(wg["mouth_area"], f, wg.get("space", "half"), rho=rho, c=c)
    return (mat[..., 0, 0] * zl + mat[..., 0, 1]) / (mat[..., 1, 0] * zl + mat[..., 1, 1])


def waveguide_cutoff(design: Design) -> float:
    """Hz, the flare cutoff of the waveguide: `speaker_horn.flare_cutoff` on its area table.

    The same number as for a horn of boards - an exponential horn of the same throat, mouth and
    length - is what says how low the waveguide still loads the driver; `warnings` asks for the
    pattern frequency a good deal above it.
    """
    wg = waveguide(design)
    return sh.flare_cutoff(wg["throat_area"], wg["mouth_area"], wg["L"], design.c)


# --------------------------------------------------------------------------
#  the printed waveguide
# --------------------------------------------------------------------------

def _ring(a: float, b: float, n: float, count: int) -> np.ndarray:
    """mm, one open superellipse ring, `count` points and the first point not repeated."""
    n = min(max(float(n), 2.0), N_MAX)
    m = max(4, int(count))
    t = np.linspace(0.0, 2.0 * math.pi, m, endpoint=False)
    c, s = np.cos(t), np.sin(t)
    k = 2.0 / n
    return np.column_stack([max(0.0, float(a)) * np.sign(c) * np.abs(c) ** k,
                           max(0.0, float(b)) * np.sign(s) * np.abs(s) ** k])


def _offset_ring(points: np.ndarray, d: float) -> np.ndarray:
    """The same ring, moved `d` millimetres along its own normals."""
    q = np.asarray(points, dtype=float)
    if len(q) < 3 or d == 0.0:
        return q.copy()
    t = np.roll(q, -1, axis=0) - np.roll(q, 1, axis=0)
    nn = np.column_stack([t[:, 1], -t[:, 0]])
    norm = np.linalg.norm(nn, axis=1)
    norm[norm <= 1e-9] = 1.0
    return q + float(d) * nn / norm[:, None]


def _signed_area(loop) -> float:
    return 0.5 * float(polygon_area(np.asarray(loop, dtype=float)))


def _loop(loop, counter_clockwise: bool) -> np.ndarray:
    """The loop as manifold wants it: outer loops counter clockwise, holes clockwise."""
    q = np.ascontiguousarray(np.asarray(loop, dtype=float))
    if (_signed_area(q) < 0.0) == bool(counter_clockwise):
        q = q[::-1]
    return np.ascontiguousarray(q)


def _prism(outer, inner=None, z0: float = 0.0, height: float = 1.0) -> mf.Manifold:
    """A straight prism over an annulus, with the outer loop and optional hole."""
    loops = [_loop(outer, True)]
    if inner is not None:
        loops.append(_loop(inner, False))
    cs = mf.CrossSection(loops, mf.FillRule.NonZero)
    return cs.extrude(max(1e-3, float(height))).translate((0.0, 0.0, float(z0)))


def _circle(cx: float, cy: float, dia: float) -> np.ndarray:
    """mm, the loop of a round hole of `dia` millimetres, centred on (cx, cy)."""
    n = max(24, int(_num(dia, "d")) // 3)
    a = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    return np.column_stack([cx + 0.5 * dia * np.cos(a), cy + 0.5 * dia * np.sin(a)])


def _mesh_solid(verts: np.ndarray, tris: np.ndarray) -> mf.Manifold:
    """A manifold from a triangle soup, turned around if the normals came out inward."""
    v = np.ascontiguousarray(np.asarray(verts, dtype=float), dtype=np.float64)
    t = np.ascontiguousarray(np.asarray(tris, dtype=np.uint64), dtype=np.uint64)
    m = mf.Manifold(mf.Mesh64(vert_properties=v, tri_verts=t))
    if m.status() != mf.Error.NoError or m.volume() <= 0.0:
        m = mf.Manifold(mf.Mesh64(vert_properties=v, tri_verts=t[:, ::-1]))
    return m


def _annular_loft(inner: list[np.ndarray], outer: list[np.ndarray], z: np.ndarray):
    """The closed wall between a row of inner and outer rings, as a triangle soup."""
    n = len(inner[0])
    verts, tris, starts = [], [], []
    for q, p, zz in zip(inner, outer, z):
        o0 = len(verts)
        verts.extend(np.column_stack([p, np.full(n, float(zz))]))
        i0 = len(verts)
        verts.extend(np.column_stack([q, np.full(n, float(zz))]))
        starts.append((o0, i0))

    def quad(a, b, c, d):
        tris.extend([(a, b, c), (a, c, d)])

    for (o0, i0), (o1, i1) in zip(starts, starts[1:]):
        for k in range(n):
            nk = (k + 1) % n
            quad(o0 + k, o0 + nk, o1 + nk, o1 + k)
            quad(i0 + nk, i0 + k, i1 + k, i1 + nk)
    o0, i0 = starts[0]
    o1, i1 = starts[-1]
    for k in range(n):
        nk = (k + 1) % n
        quad(o0 + k, i0 + k, i0 + nk, o0 + k)
        tris.pop()
        tris.append((o0 + k, i0 + nk, o0 + nk))
        quad(o1 + k, i1 + nk, i1 + k, o1 + k)
        tris.pop()
        tris.append((o1 + k, o1 + nk, i1 + nk))
    return np.asarray(verts), np.asarray(tris, dtype=np.uint64)


def _printed_length(d: Design) -> tuple:
    """(length, throat radius) of the printed waveguide of a clamped design, in mm."""
    r0 = 0.5 * max(1.0, d.cd.exit_mm)
    fc = d.f_ctrl_used
    wh, wv = mouth_width(d.th_h, fc), mouth_width(d.th_v, fc)
    length = max(rule_length(r0, d.th_h, wh), rule_length(r0, d.th_v, wv))
    if d.length > 0:
        length = d.length
    return min(LENGTH_MAX, max(LENGTH_MIN, length)), r0


def _flare_axis(z: float, r0: float, tan_h: float) -> float:
    """mm, the half axis at `z` of a flare that opens at `tan_h` from a throat of `r0`."""
    return math.sqrt(r0 * r0 + (float(z) * tan_h) ** 2)


def _flare_angle(z: float, r0: float, tan_h: float) -> float:
    """rad, the angle the wall of that flare makes with the axis at `z`.

    The tangent of that angle is the slope of the half axis, `z tan_h^2 / f(z)`; it is 0 at
    the throat and grows to `atan(tan_h)` far out, so the wall never becomes radial by itself.
    """
    f = _flare_axis(z, r0, tan_h)
    return math.atan(float(z) * tan_h * tan_h / max(f, 1e-9))


def _roll_arc(r0: float, tan_h: float, length: float, radius: float) -> tuple:
    """The roll-back of one plane, as `(zs, alpha, f(zs), radius)`.

    The wall of the flare ends on a sharp edge at the mouth plane `z = length`; the roll-back
    is the circular arc of `radius` mm that is tangent to that wall at `zs` and ends at the
    mouth plane with its tangent radial, so that the wall lies flat on the front there. An
    arc that turns from the wall angle `alpha` to 90 degrees runs `radius (1 - sin alpha)`
    millimetres on the axis, which makes `zs` the root of
    `z + radius (1 - sin alpha(z)) = length`. The slope of that left side is
    `1 - radius tan_h^2 r0^2 cos(alpha) / f(z)^3`, which only rises with `z`, so the function
    falls and then rises once and bisection between the throat and the mouth finds that one
    root; there is no SciPy here either, and 60 halvings are less than a nanometre. A radius
    longer than the waveguide cannot turn flat onto the front inside it and is made as long
    as the guide.
    """
    length = max(0.0, float(length))
    radius = min(max(0.0, float(radius)), length)
    if radius <= 0.0 or length <= 0.0:
        return None

    def end(z: float) -> float:
        return z + radius * (1.0 - math.sin(_flare_angle(z, r0, tan_h)))

    lo, hi = 0.0, length                        # end(0) = radius <= length < end(length)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if end(mid) > length:
            hi = mid
        else:
            lo = mid
    zs = 0.5 * (lo + hi)
    alpha = _flare_angle(zs, r0, tan_h)
    return zs, alpha, _flare_axis(zs, r0, tan_h), radius


def _roll_arcs(d: Design, length: float, r0: float) -> tuple:
    """The roll-back of the two planes of a clamped design, `(None, None)` when there is none.

    The two planes open at their own angles, so each gets its own `zs`; a ring still stands
    at one `z`, and the plane whose arc has not started yet keeps following its flare there.
    """
    roll = min(WG_ROLL_MAX, max(WG_ROLL_MIN, float(getattr(d, "wg_roll", 0.0) or 0.0)))
    if roll <= 0.0 or length <= 0.0:
        return None, None
    return (_roll_arc(r0, tan_half(d.th_h), length, roll),
            _roll_arc(r0, tan_half(d.th_v), length, roll))


def _rolled_axis(z: float, r0: float, tan_h: float, arc: tuple) -> float:
    """mm, the half axis at `z` of a plane whose roll-back is `arc`, or `None` for the flare.

    On the arc the angle `phi` of the wall runs from `alpha` at `zs` to 90 degrees at the
    mouth, and `z = zs + radius (sin phi - sin alpha)`, so the half axis is
    `f(zs) + radius (cos alpha - cos phi)`: the same slope `tan phi` as the wall, the flare
    before `zs` and `f(zs) + radius cos alpha` at the mouth plane.
    """
    if arc is None:
        return _flare_axis(z, r0, tan_h)
    zs, alpha, fs, radius = arc
    z = float(z)
    if z <= zs:
        return _flare_axis(z, r0, tan_h)
    s = min(1.0, math.sin(alpha) + (z - zs) / radius)
    return fs + radius * (math.cos(alpha) - math.sqrt(max(0.0, 1.0 - s * s)))


def _roll_zs(arc: tuple, length: float) -> list:
    """mm, one `z` for every equal step of the arc's angle, the mouth plane as the last one.

    The wall runs radially at its end, so rings spaced in `z` would miss the whole turn; the
    rings of equal steps of `phi` are spaced along the arc itself.
    """
    zs, alpha, _fs, radius = arc
    steps = max(2, int(math.ceil((0.5 * math.pi - alpha) / ROLL_PHI_STEP)))
    out = [zs + radius * (math.sin(alpha + (0.5 * math.pi - alpha) * k / steps) - math.sin(alpha))
           for k in range(1, steps + 1)]
    out[-1] = float(length)                    # the last step lands on the mouth plane
    return out


def _ring_zs(zs: list) -> list:
    """The `z` of the rings, sorted, with the ones that fall together dropped."""
    out = []
    for z in sorted(float(v) for v in zs):
        if not out or z - out[-1] > 1e-6:
            out.append(z)
    return out


def _waveguide_axes(d: Design, z: float, length: float, r0: float,
                    arcs: tuple = (None, None)) -> tuple:
    """The half axes and the exponent of the waveguide at `z`, the mouth roll included."""
    a = _rolled_axis(z, r0, tan_half(d.th_h), arcs[0])
    b = _rolled_axis(z, r0, tan_half(d.th_v), arcs[1])
    n = 2.0 + (N_MOUTH - 2.0) * (z / max(length, 1e-6)) ** 2
    return a, b, n


def _cd_dummy(d: Design) -> tuple:
    """(body diameter, length) in mm of the horn driver as the preview stands it behind the throat."""
    cd = d.cd
    body = max(20.0, float(cd.body_d), float(cd.exit_mm) + 2.0 * THROAT_EDGE)
    return body, max(20.0, float(cd.depth), max(body, float(cd.exit_mm) + 2.0 * THROAT_EDGE))


def _waveguide_depth(d: Design) -> float:
    """mm, the inside depth that the waveguide, its throat plate and the horn driver need together.

    The mouth stands flush with the outside of the front, so what reaches behind the inside of
    that front is the length `L` minus the panel; behind it come the throat plate, the body of
    the horn driver and the same clearance `speaker_box` gives the magnet of a woofer.
    """
    length, _r0 = _printed_length(d)
    _body, cd_len = _cd_dummy(d)
    return (max(0.0, length - float(d.thickness)) + THROAT_PLATE + cd_len
            + sb.DRIVER_CLEAR)


def _inner_ring(d: Design, z: float, length: float, r0: float, segments: int,
                arcs: tuple = (None, None)) -> np.ndarray:
    """The inside of the printed waveguide at `z` mm from its throat."""
    a, b, n = _waveguide_axes(d, z, length, r0, arcs)
    return _ring(a, b, n, segments)


def _waveguide_rings(design: Design, wall: float, segments: int):
    """The inner and outer rings of the waveguide, from throat `z = 0` to mouth `z = L`."""
    d = clamp(design)
    length, r0 = _printed_length(d)
    rows = max(33, min(256, int(math.ceil(length / 1.5)) + 1))
    arcs = _roll_arcs(d, length, r0)
    zs = [float(z) for z in np.linspace(0.0, length, rows)]
    for arc in arcs:
        if arc is not None:
            zs.extend(_roll_zs(arc, length))
    zs = np.asarray(_ring_zs(zs), dtype=float)
    inner, outer = [], []
    for z in zs:
        q = _inner_ring(d, z, length, r0, segments, arcs)
        inner.append(q)
        outer.append(_offset_ring(q, wall))
    return inner, outer, zs, length, r0


def _throat_flange_d(design: Design, wall: float) -> float:
    """mm, diameter of the plate the compression driver screws on."""
    cd = clamp(design).cd
    need = cd.exit_mm + 2.0 * wall + THROAT_EDGE
    if cd.bolt_circle > 0.0 and cd.bolts > 0:
        need = max(need, cd.bolt_circle + 2.0 * cd.bolt_d + THROAT_EDGE)
    return max(10.0, float(cd.body_d), need)


def _bolt_angles(cd: CompressionDriver) -> list[float]:
    """The angles of the throat bolts: two on the horizontal axis, four on the diagonals."""
    n = max(0, int(cd.bolts))
    if n == 0 or cd.bolt_circle <= 0.0:
        return []
    if n == 2:
        return [0.0, math.pi]
    if n == 4:
        return [math.pi / 4.0, 3.0 * math.pi / 4.0, 5.0 * math.pi / 4.0,
                7.0 * math.pi / 4.0]
    return [2.0 * math.pi * (i + 0.5) / n for i in range(n)]


def _mouth_screws(path: np.ndarray) -> list[tuple[float, float]]:
    """Centres of the screws in the mouth rim: one near each corner, never more than spacing."""
    q = np.asarray(path, dtype=float)
    if len(q) < 4:
        return []
    dirs = ((1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0))
    chosen = sorted({int(np.argmax(q @ np.array(v, dtype=float))) for v in dirs})
    if len(chosen) < 4:
        chosen = sorted({int(round(i * len(q) / 4.0)) % len(q) for i in range(4)})

    edge = np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(edge)])
    total = float(cum[-1] + edge[-1])

    def forward(a: int, b: int) -> float:
        return float(cum[b] - cum[a]) if b >= a else float(total - cum[a] + cum[b])

    def steps(a: int, b: int) -> int:
        return b - a if b > a else b + len(q) - a

    while len(chosen) < len(q):
        # only a gap with a point of the outline between its ends can be split; two neighbours
        # that lie further apart than the spacing stay as they are, or this would never end
        gaps = [(forward(chosen[i], chosen[(i + 1) % len(chosen)]),
                 chosen[i], chosen[(i + 1) % len(chosen)])
                for i in range(len(chosen))
                if steps(chosen[i], chosen[(i + 1) % len(chosen)]) >= 2]
        if not gaps:
            break
        gap, a, b = max(gaps, key=lambda x: x[0])
        if gap <= SCREW_SPACING:
            break
        chosen = sorted(set(chosen + [int((a + steps(a, b) // 2) % len(q))]))
    return [(float(q[i, 0]), float(q[i, 1])) for i in chosen]


def waveguide_outer_mouth(design: Design, wall: float = WALL_DEFAULT,
                          segments: int = 96) -> np.ndarray:
    """mm, the closed outline of the outside of the waveguide mouth.

    It is the last outer ring of the printed waveguide itself (`_waveguide_rings`), so the hole
    the front is cut with always fits the waveguide that is printed: a mouth that was worked
    out apart from the solid once stayed at the capped size of the rule while the printed one
    opened wider, and a wide coverage ran through the sides of the cabinet."""
    wall = min(WALL_MAX, max(WALL_MIN, _num(wall, tr("Wall thickness"))))
    segments = max(16, int(segments))
    d = clamp(design)
    length, r0 = _printed_length(d)
    q = _offset_ring(_inner_ring(d, length, length, r0, segments,
                                 _roll_arcs(d, length, r0)), wall)
    return np.vstack([q, q[:1]])


#: the printed waveguides worked out so far: the loft and the boolean cuts are not cheap and
#: the dialog asks for the same design from several sides at once
_WAVEGUIDES: dict = {}
#: the split pieces, remembered for the same reason
_TOP_PIECES: dict = {}


def _driver_key(cd) -> tuple:
    """The driver of a horn, as a key: the numbers a printed waveguide is milled from."""
    return (cd.name, cd.brand, cd.exit_mm, cd.re, cd.le, cd.fs, cd.sens, cd.f_min,
            cd.f_top, cd.power, cd.bolts, cd.bolt_circle, cd.bolt_d, cd.body_d, cd.depth)


def _flare_key(design: Design, wall: float, segments: int) -> tuple:
    """What the printed flare is lofted from: the throat, the pattern, the wall and the mesh."""
    return ((_driver_key(design.cd),
             (design.th_h, design.th_v, design.f_ctrl, design.length, design.fx,
              getattr(design, "wg_roll", 0.0))),
            float(wall), int(segments))


def _solid_key(design: Design, wall: float, segments: int) -> tuple:
    """What the printed waveguide depends on: the driver, the flare and the wall.

    The wide cousin of `_flare_key`, and wider on purpose: a dialog compares two designs with it
    to decide whether a place on the bed was already searched, and it is safer to look at every
    setting of the top than to argue about which of them may one day reach the print.
    """
    return ((_driver_key(design.cd),
             tuple(getattr(design, key) for key in _DESIGN_FIELDS)),
            float(wall), int(segments))


def waveguide_solid(design: Design, wall: float = WALL_DEFAULT,
                    segments: int = 96) -> mf.Manifold:
    """The printed waveguide: a hollow flare with a throat plate and a mouth rim.

    The throat is at `z = 0` and the mouth at `z = L`, both open. The wall is the same
    thickness everywhere between the two rings of the waveguide; at the driver a 6 mm plate
    carries the bolts and at the mouth a 5 mm rim carries the screws that hold the guide to
    its front. The result is one volume, ready to split for the printer bed.

    The answer is remembered for the driver, the pattern and the wall it was lofted from, like the
    cabinets of part 1: the box around the guide is not in that key, because it is not in the
    printed object either, and the search of a compact top asks for the same flare a dozen times
    while it only moves the box.
    """
    wall = min(WALL_MAX, max(WALL_MIN, _num(wall, tr("Wall thickness"))))
    seg = max(16, int(segments))
    key = _flare_key(design, wall, seg)
    got = _WAVEGUIDES.get(key)
    if got is not None:
        return got
    inner, outer, zs, length, r0 = _waveguide_rings(clamp(design), wall, seg)
    verts, tris = _annular_loft(inner, outer, zs)
    shell = _mesh_solid(verts, tris)
    if shell.status() != mf.Error.NoError or shell.volume() <= 0.0:
        raise ValueError(tr("the waveguide is not a valid volume"))

    d = clamp(design)
    fd = _throat_flange_d(d, wall)
    flange = _prism(_circle(0.0, 0.0, fd), _circle(0.0, 0.0, 2.0 * r0),
                    -THROAT_PLATE, THROAT_PLATE + 0.2)
    mouth_outer = _offset_ring(outer[-1], MOUTH_RIM)
    # the rim lies behind the mouth, its front flush with it, so it lies flat on the front;
    # the wall of a rolled mouth reaches that rim tangentially, so its rim is hung on the
    # mouth of the bore instead and overlaps the wall over the whole last part of the roll,
    # while a flat rim stays exactly as it is
    rim_inner = outer[-1] if d.wg_roll <= 0.0 else _offset_ring(inner[-1], -RIM_JOIN)
    rim = _prism(mouth_outer, rim_inner, length - MOUTH_PLATE, MOUTH_PLATE)
    m = joints.union_all([shell, flange, rim])

    cutters = []
    cd = d.cd
    for a in _bolt_angles(cd):
        r = 0.5 * max(0.0, cd.bolt_circle)
        x, y = r * math.cos(a), r * math.sin(a)
        cut = mf.Manifold.cylinder(THROAT_PLATE + 2.0, 0.5 * cd.bolt_d, 0.5 * cd.bolt_d, 32)
        cutters.append(cut.translate((x, y, -THROAT_PLATE - 1.0)))
    for x, y in _mouth_screws(_offset_ring(outer[-1], 0.5 * MOUTH_RIM)):
        cut = mf.Manifold.cylinder(MOUTH_PLATE + 2.0, 0.5 * SCREW_D, 0.5 * SCREW_D, 24)
        cutters.append(cut.translate((x, y, length - MOUTH_PLATE - 1.0)))
    if cutters:
        m = m - joints.union_all(cutters)
    if m.status() != mf.Error.NoError or m.volume() <= 0.0:
        raise ValueError(tr("the waveguide is not a valid volume"))
    if len(_WAVEGUIDES) > 64:
        _WAVEGUIDES.clear()
    _WAVEGUIDES[key] = m
    return m


def _bed_size(bed) -> tuple:
    """The print bed as three positive millimetres, or a ValueError."""
    try:
        w, d, h = (float(v) for v in bed)
    except (TypeError, ValueError):
        raise ValueError(tr("The print bed needs three numbers."))
    if min(w, d, h) <= 0.0:
        raise ValueError(tr("The print bed needs three positive numbers."))
    return w, d, h


def _box_dims(m: mf.Manifold) -> np.ndarray:
    bb = np.asarray(m.bounding_box(), dtype=float)
    return bb[3:] - bb[:3]


def _rotated_dims(bb: np.ndarray, R: np.ndarray) -> np.ndarray:
    """The bounding box dimensions a piece gets in a turn; exact for the 90° turns we try.

    Turning a box around an axis only swaps its width, depth and height around, so searching
    the bed for a place does not need to transform the whole waveguide for every turn."""
    d = np.asarray(bb, dtype=float)[3:] - np.asarray(bb, dtype=float)[:3]
    return np.abs(np.asarray(R, dtype=float)) @ d


def _fits_bed(m: mf.Manifold, bed: tuple, tol: float = 1e-6) -> bool:
    return bool(np.all(_box_dims(m) <= np.asarray(bed, dtype=float) + tol))


def _to_origin(m: mf.Manifold) -> mf.Manifold:
    bb = np.asarray(m.bounding_box(), dtype=float)
    return m.translate((-float(bb[0]), -float(bb[1]), -float(bb[2])))


def _is_valid(m: mf.Manifold) -> bool:
    return bool(not m.is_empty() and m.status() == mf.Error.NoError and m.volume() > 0.0)


def _orient_place(m: mf.Manifold, R: np.ndarray) -> mf.Manifold:
    M = np.column_stack([np.asarray(R, dtype=float), np.zeros(3, dtype=float)])
    return _to_origin(m.transform(np.ascontiguousarray(M[:3], dtype=np.float64)))


def _printing_orientations() -> list[np.ndarray]:
    """Throat down and mouth down, with and without a quarter turn on the bed."""
    def rz(a: float) -> np.ndarray:
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    out = []
    for base in (np.eye(3, dtype=float), np.diag([1.0, -1.0, -1.0])):
        for a in (0.0, 0.5 * math.pi):
            out.append(rz(a) @ base)
    return out


def _mouth_down() -> np.ndarray:
    return np.diag([1.0, -1.0, -1.0])


def _axis_orientations() -> list[np.ndarray]:
    """Every axis-aligned turn a split half or quarter can be laid on the bed in."""
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            R = np.eye(3, dtype=float)[list(perm)] * np.asarray(signs, dtype=float)[:, None]
            if abs(float(np.linalg.det(R)) - 1.0) < 1e-9:
                out.append(R)
    return out


def _fit_orientation(m: mf.Manifold, bed: tuple, orientations=None, bb=None):
    """The orientation that lays this piece on the bed, or None if none of them fits."""
    if not _is_valid(m):
        return None
    bb = np.asarray(m.bounding_box(), dtype=float) if bb is None else np.asarray(bb, dtype=float)
    bed_a = np.asarray(bed, dtype=float)
    for R in (orientations or _axis_orientations()):
        if np.all(_rotated_dims(bb, R) <= bed_a + 1e-6):
            return R
    return None


def _best_dimensions(m: mf.Manifold, orientations=None, bb=None) -> np.ndarray:
    """The smallest bounding box a piece gets in any of its orientations."""
    bb = np.asarray(m.bounding_box(), dtype=float) if bb is None else np.asarray(bb, dtype=float)
    best = None
    for R in (orientations or _axis_orientations()):
        dims = _rotated_dims(bb, R)
        if best is None or float(np.max(dims)) < float(np.max(best)):
            best = dims
    return np.asarray(best if best is not None else _box_dims(m), dtype=float)


def _cut_raw(m: mf.Manifold, origin, normal) -> tuple:
    n = np.asarray(normal, dtype=float)
    off = float(np.dot(np.asarray(origin, dtype=float), n))
    return m.split_by_plane(n, off)


def _split_final(m: mf.Manifold, origin, normal, joint: str) -> tuple:
    a, b, _ = joints.split_with_joint(m, origin, normal, joint)
    return a, b


def _pack_pieces(pieces: list[tuple[str, mf.Manifold]], bed: tuple,
                 gap: float = 1.0) -> list[tuple[str, mf.Manifold]]:
    """Move the split pieces to the bed without letting them overlap."""
    moved = [(name, _to_origin(m)) for name, m in pieces if _is_valid(m)]
    if len(moved) <= 1:
        return moved
    dims = [_box_dims(m) for _name, m in moved]
    heights = [d[2] for d in dims]
    if any(h > bed[2] + 1e-6 for h in heights):
        return moved

    def place(order: list[int], cols: int) -> list:
        rows = -(-len(order) // cols)
        cw = [max((dims[i][0] for k, i in enumerate(order) if k % cols == c), default=0.0)
              for c in range(cols)]
        rh = [max((dims[i][1] for k, i in enumerate(order) if k // cols == r), default=0.0)
              for r in range(rows)]
        xs = [sum(cw[:c]) + gap * c for c in range(cols)]
        ys = [sum(rh[:r]) + gap * r for r in range(rows)]
        pos = []
        for k, i in enumerate(order):
            pos.append((xs[k % cols], ys[k // cols]))
        total_w = sum(cw) + gap * (cols - 1)
        total_h = sum(rh) + gap * (rows - 1)
        return pos, total_w, total_h

    candidates = []
    if len(moved) == 2:
        order = [0, 1]
        for cols in (1, 2):
            pos, w, h = place(order, cols)
            candidates.append((abs(w - bed[0]) + abs(h - bed[1]), pos, order, w, h))
        candidates.sort(key=lambda c: c[0])
        score, pos, _order, _w, _h = candidates[0]
        return [(name, m.translate((x, y, 0.0))) for (name, m), (x, y) in zip(moved, pos)]

    order = sorted(range(len(moved)), key=lambda i: max(dims[i][0], dims[i][1]), reverse=True)
    for perm in (order, list(range(len(moved)))):
        for cols in (1, 2):
            pos, w, h = place(perm, cols)
            if w <= bed[0] + 1e-6 and h <= bed[1] + 1e-6:
                return [(moved[i][0], moved[i][1].translate((x, y, 0.0)))
                        for i, (x, y) in zip(perm, pos)]
    order = list(range(len(moved)))
    pos, _w, _h = place(order, 2)
    return [(moved[i][0], moved[i][1].translate((x, y, 0.0)))
            for i, (x, y) in zip(order, pos)]


def _piece_label(name: str, top: bool) -> str:
    return tr("{name} top").format(name=name) if top else tr("{name} bottom").format(name=name)


def _side_from_center(m: mf.Manifold, plane: float, axis: int, tol: float = 1e-6) -> bool:
    bb = np.asarray(m.bounding_box(), dtype=float)
    return 0.5 * (bb[axis] + bb[3 + axis]) > plane + tol


def waveguide_key(design: Design) -> tuple:
    """What the printed waveguide of this design was built from, as a small tuple.

    `waveguide_pieces` searches a place on the bed for seconds and remembers its answer under
    this key, so a dialog can compare two designs with it and skip a search it already has.
    """
    return _solid_key(design, WALL_DEFAULT, 96)


def waveguide_pieces(design: Design, bed=BED_DEFAULT, joint: str = "pennen"
                     ) -> list[tuple[str, mf.Manifold]]:
    """The printed waveguide, whole or in two or four pieces that fit on `bed`.

    The solid stands with its mouth flange on the bed when it fits whole; otherwise the
    middle of the mouth plane is cut vertical, and, if that is not enough, every half is
    cut horizontal too. The joint is the one from `volura.joints`; with `"geen"` the two
    or four pieces together are the original waveguide again. A bed that is too small for
    the biggest of those pieces raises a ValueError with the size it would need.

    The pieces are remembered with the drivers, the bed and the joint.
    """
    if joint not in joints.KINDS:
        raise ValueError(tr("unknown joint: {kind}").format(kind=joint))
    bed = _bed_size(bed)
    key = (_solid_key(design, WALL_DEFAULT, 96), bed, joint)
    got = _TOP_PIECES.get(key)
    if got is not None:
        return list(got)

    def store(answer: list[tuple[str, mf.Manifold]]) -> list[tuple[str, mf.Manifold]]:
        if len(_TOP_PIECES) > 32:
            _TOP_PIECES.clear()
        _TOP_PIECES[key] = list(answer)
        return list(answer)

    def build() -> list[tuple[str, mf.Manifold]]:
        solid = waveguide_solid(design)
        whole = tr("Waveguide")
        left_name = tr("Waveguide - left")
        right_name = tr("Waveguide - right")

        bb_solid = np.asarray(solid.bounding_box(), dtype=float)
        bed_a = np.asarray(bed, dtype=float)
        for R in _printing_orientations():
            if np.all(_rotated_dims(bb_solid, R) <= bed_a + 1e-6):
                return store([(whole, _orient_place(solid, R))])

        needed = _best_dimensions(solid, bb=bb_solid)
        for R in _printing_orientations():
            base = _orient_place(solid, R)
            bb = np.asarray(base.bounding_box(), dtype=float)
            ox = 0.5 * (bb[0] + bb[3])
            left_raw, right_raw = _cut_raw(base, (ox, 0.0, 0.0), (1.0, 0.0, 0.0))
            halves = [_to_origin(left_raw), _to_origin(right_raw)]
            half_bbs = [np.asarray(h.bounding_box(), dtype=float) for h in halves]
            needed = np.minimum(needed, np.max(
                np.asarray([_best_dimensions(h, bb=b) for h, b in zip(halves, half_bbs)]),
                axis=0))
            turns = [_fit_orientation(h, bed, bb=b) for h, b in zip(halves, half_bbs)]
            if all(x is not None for x in turns):
                left, right = _split_final(base, (ox, 0.0, 0.0), (1.0, 0.0, 0.0), joint)
                if _is_valid(left) and _is_valid(right):
                    names = [left_name if not _side_from_center(m, ox, 0) else right_name
                             for m in (left, right)]
                    laid = [_orient_place(m, R) for m, R in zip([left, right], turns)]
                    if all(_is_valid(m) and _fits_bed(m, bed) for m in laid):
                        return store(_pack_pieces(list(zip(names, laid)), bed))

            quarters = []
            turns = []
            ok = True
            for raw, side_name in zip([left_raw, right_raw], [left_name, right_name]):
                if not _is_valid(raw):
                    ok = False
                    break
                pb = np.asarray(raw.bounding_box(), dtype=float)
                oy = 0.5 * (pb[1] + pb[4])
                a, b = _cut_raw(raw, (0.0, oy, 0.0), (0.0, 1.0, 0.0))
                parts = [_to_origin(a), _to_origin(b)]
                if not all(_is_valid(p) for p in parts):
                    ok = False
                    break
                part_bbs = [np.asarray(p.bounding_box(), dtype=float) for p in parts]
                names = [_piece_label(side_name, _side_from_center(p, oy, 1)) for p in parts]
                quarter_turns = [_fit_orientation(p, bed, bb=pb)
                                 for p, pb in zip(parts, part_bbs)]
                if any(x is None for x in quarter_turns):
                    ok = False
                    break
                quarters.extend(list(zip(names, parts)))
                turns.extend([x for x in quarter_turns if x is not None])
                needed = np.minimum(needed, np.max(
                    np.asarray([_best_dimensions(p, bb=pb) for p, pb in zip(parts, part_bbs)]),
                    axis=0))
            if not ok or not quarters:
                continue
            left, right = _split_final(base, (ox, 0.0, 0.0), (1.0, 0.0, 0.0), joint)
            out = []
            for raw, side_name in zip([left, right], [left_name, right_name]):
                rb = np.asarray(raw.bounding_box(), dtype=float)
                oy = 0.5 * (rb[1] + rb[4])
                a, b = _split_final(raw, (0.0, oy, 0.0), (0.0, 1.0, 0.0), joint)
                out.append((_piece_label(side_name, _side_from_center(a, oy, 1)), a))
                out.append((_piece_label(side_name, _side_from_center(b, oy, 1)), b))
            if all(_is_valid(m) for _name, m in out):
                quarter_turns = [_fit_orientation(m, bed) for _name, m in out]
                if all(x is not None for x in quarter_turns):
                    laid = [_orient_place(m, R) for (_name, m), R in zip(out, quarter_turns)]
                    if all(_is_valid(m) and _fits_bed(m, bed) for m in laid):
                        return store(_pack_pieces(list(zip([n for n, _m in out], laid)), bed))

        need = tuple(int(math.ceil(v)) for v in needed)
        raise ValueError(tr("The waveguide does not fit in {w} x {d} x {h} mm; it needs at least "
                            "{rw} x {rd} x {rh} mm.").format(
                                w=int(round(bed[0])), d=int(round(bed[1])), h=int(round(bed[2])),
                                rw=need[0], rd=need[1], rh=need[2]))

    return build()


# --------------------------------------------------------------------------
#  what the user asks for
# --------------------------------------------------------------------------

#: the front edges of the cabinet: square, a 45 degree chamfer or a round-over, as a router
#: cuts them. Olson (JAES 1969) measured the biggest round-over best, a chamfer next; the
#: edges soften the ripple round the baffle step, which the curves do not model
EDGES = ("square", "chamfer", "round")
EDGE_LABELS = {"square": tr("square"), "chamfer": tr("chamfered"), "round": tr("rounded")}
#: Hz m: the baffle step of a front `W` metres wide lies at about 115 / W (Linkwitz, after
#: Olson): below it the woofer radiates into the whole room, above it into the half in front
BAFFLE_STEP_K = 115.0
#: dB, what the baffle step network takes off above the step: a resistor of the woofer's own
#: resistance in series halves the voltage
BSC_DB = 20.0 * math.log10(2.0)
#: a top lets its mouth into one of the rooms of `speaker_horn`, and may also stand free in the
#: room with the edges of its own front doing the work of the baffle step; that last one is a
#: place of `speaker_box` and not a room, so the mouth of such a top takes the half space of the
#: floor it always had
SPACES = tuple(sh.SPACES) + ("edges",)


class Design:
    """What the user asks for: the woofer and its box, the horn driver on its waveguide and
    the crossover that divides the signal between them.

    Plain attributes so that the dialog can bind a field to a widget. The fields of the box
    are those of part 1 and mean the same thing there: a volume, a tuning or a power of 0 is
    left for the alignment and for the datasheet. Of the top itself: an `fx` of 0 is the
    recommendation of the horn driver, an `f_ctrl` of 0 keeps the coverage down to the
    crossover and a `length` of 0 follows the rule of `waveguide`, while a `wg_roll` widens the
    mouth of the printed guide without making it longer and a `pad` of 0 is the
    attenuation that brings the horn driver to the level of the woofer. A top of 0 everywhere
    is therefore a complete cabinet. Millimetres, litres, hertz, ohm, millihenry and watt as
    everywhere in Volura; the areas of the waveguide are m2 because that is what the Webster
    chain of part 2 wants.

    Of the air and the listening: `air` is the state the top is calculated in and by default
    the room of `speaker_air.DEFAULT`; `added_mass` grams of extra moving mass on every cone;
    `distance` the metre the curves of the sound are quoted at; and `r_source` the ohm of the
    amplifier and its cable. See `speaker_box.Design`, of which these are the same four.

    `space` is the room the mouth of the waveguide opens in, as in `speaker_horn`, and where the
    top stands: `speaker_box.SPACES` adds the free standing one to those rooms, and there the
    edges of the front of the top do the work of the baffle step.

    Of the components: `lossy` switches the real parts on, the coil with the resistance of its
    wire and the capacitor with its equivalent series resistance, and off by default, which is
    the ideal ladder of the books. `wire` is the diameter of the winding wire in millimetres,
    `core` the core it is wound on, `cap_type` the kind of capacitor and `crest` the crest
    factor in dB the program is played at; all four only mean something with `lossy` on, and
    `part_power` is where they are used.

    `custom_parts` is the answer of ``speaker_optimize`` for exactly this crossover: the values
    to buy instead of the ones of the book, next to a key of the settings those values were
    found for. It is empty by default, and `parts` uses it only while that key still says the
    same crossover frequency, the same order, the same resistance behind both branches and the
    same attenuation; the optimized parts of another crossover are no parts at all, and then the
    values of the book come back. It is deliberately not in `_DESIGN_FIELDS`: the geometry of
    the cabinet does not depend on it, and the keys of the caches of `waveguide_pieces` and
    `cabinet` are made of those fields and have to stay hashable.

    The four measurements do what `custom_parts` does for the parts and for the same reason: a
    woofer whose FRD and ZMA were loaded plays and loads as the file says instead of as the model
    of its box works out, and so does the horn driver with its own two. `woofer_frd` and `cd_frd`
    are dB SPL at one metre of 2.83 V - which is what a driver is measured at, 2.83 V being one
    watt into eight ohm - and `woofer_zma` and `cd_zma` are the ohm at the terminals; see
    `speaker_measure`. A measured curve is the finished thing: the box, the front of the cabinet
    and the horn are in it, so nothing of the model is put on top of it, not even the offset of
    the horn driver - which means that a driver measured outside its cabinet has to be given that
    offset by measuring it where it will stand. They are not in `_DESIGN_FIELDS` either, and so
    invisible to the geometry caches, which is right: a measurement changes the sound and the
    load, never the cabinet.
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
                 length: float = 0.0, wg_roll: float = WG_ROLL_DEFAULT, fx: float = 0.0,
                 order: str = "LR4", pad: float = 0.0,
                 zobel: bool = True, cd_offset: float = 0.0, space: str = "half",
                 bsc: bool = False, edge: str = "square", edge_r: float = 18.0,
                 recess: float = 0.0, air: sa.Air = None, added_mass: float = 0.0,
                 distance: float = sb.R_MIC, r_source: float = 0.0,
                 lossy: bool = False, wire: float = WIRE_DEFAULT, core: str = "air",
                 cap_type: str = "film", crest: float = CREST_DEFAULT,
                 custom_parts: dict = None, woofer_frd: dict = None, woofer_zma: dict = None,
                 cd_frd: dict = None, cd_zma: dict = None):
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
        self.bsc = bool(bsc)
        self.recess = _num(recess, tr("Front recess"))
        self.edge = edge if edge in EDGES else "square"
        self.edge_r = _num(edge_r, tr("Edge"))
        self.power = _num(power, tr("Power"))
        self.filters = bool(filters)
        self.hipass = _num(hipass, tr("High-pass"))
        self.th_h = _angle(th_h, TH_H, TH_H_MIN, TH_H_MAX)
        self.th_v = _angle(th_v, TH_V, TH_V_MIN, TH_V_MAX)
        self.f_ctrl = _num(f_ctrl, tr("Pattern frequency"))
        self.length = _num(length, tr("Waveguide length"))
        self.wg_roll = _num(wg_roll, tr("Mouth roll-back"))
        self.fx = _num(fx, tr("Crossover frequency"))
        self.order = order if order in ORDERS else "LR4"
        self.pad = _num(pad, tr("Attenuation"))
        self.zobel = bool(zobel)
        self.lossy = bool(lossy)
        self.wire = _num(wire, tr("Wire diameter"))
        self.core = core if core in CORES else "air"
        self.cap_type = cap_type if cap_type in CAP_TYPES else "film"
        self.crest = _num(crest, tr("Crest factor"))
        self.cd_offset = _num(cd_offset, tr("Driver offset"))
        self.space = space if space in SPACES else "half"
        self.air = air if isinstance(air, sa.Air) else sa.DEFAULT
        self.added_mass = max(0.0, _num(added_mass, tr("Extra cone mass")))
        self.distance = _num(distance, tr("Listening distance"))
        self.r_source = max(0.0, _num(r_source, tr("Cable resistance")))
        self.custom_parts = _kept_parts(custom_parts)
        self.woofer_frd = _kept_curve(woofer_frd, MEASURED_FIELDS["woofer_frd"])
        self.woofer_zma = _kept_curve(woofer_zma, MEASURED_FIELDS["woofer_zma"])
        self.cd_frd = _kept_curve(cd_frd, MEASURED_FIELDS["cd_frd"])
        self.cd_zma = _kept_curve(cd_zma, MEASURED_FIELDS["cd_zma"])

    # ------------------------------------------------------------- the settings

    @property
    def power_used(self) -> float:
        """The wattage the woofer is computed at: the wattage of the datasheet otherwise."""
        return self.power if self.power > 0 else max(0.0, float(self.driver.pe))

    @property
    def c(self) -> float:
        """m/s, the speed of sound of the air this top is calculated in."""
        return self.air.c

    @property
    def rho(self) -> float:
        """kg/m3, the density of the air this top is calculated in."""
        return self.air.rho

    @property
    def distance_used(self) -> float:
        """m, the distance the curves of the sound are quoted at; 0 falls back on R_MIC."""
        return self.distance if self.distance > 0 else sb.R_MIC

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
        # not a field - the shape of the box ignores it - and through the same rule as above
        out.custom_parts = _kept_parts(changes.get("custom_parts", self.custom_parts))
        for field, unit in MEASURED_FIELDS.items():
            setattr(out, field, _kept_curve(changes.get(field, getattr(self, field)), unit))
        return out


_DESIGN_FIELDS = (
    "count", "wiring", "box", "alignment", "qtc", "vb", "fb", "port_kind", "port_count",
    "port_area", "port_side", "printed_port", "thickness", "joints", "shape", "lock_width",
    "lock_height", "extra", "terminal", "free_space", "power", "filters", "hipass",
    "th_h", "th_v", "f_ctrl", "length", "wg_roll", "fx", "order", "pad", "zobel", "lossy",
    "wire", "core", "cap_type", "crest", "cd_offset", "space",
    "bsc", "edge", "edge_r", "recess",
    "air", "added_mass", "distance", "r_source",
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
    out.edge = design.edge if design.edge in EDGES else "square"
    # a router bit takes at most the board it runs along
    out.edge_r = min(max(0.0, float(design.edge_r)), float(design.thickness))
    out.shape = design.shape if design.shape in ("golden", "lock") else "golden"
    out.port_kind = design.port_kind if design.port_kind in sb.PORT_KINDS else "round"
    out.port_count = min(4, max(1, int(design.port_count)))
    if design.port_kind == "corners":
        out.port_count = 4
    elif design.port_kind == "slot":
        out.port_count = 1
    out.port_side = design.port_side if design.port_side in ("bottom", "side") else "bottom"
    out.space = design.space if design.space in SPACES else "half"
    out.order = design.order if design.order in ORDERS else "LR4"
    out.core = design.core if design.core in CORES else "air"
    out.cap_type = design.cap_type if design.cap_type in CAP_TYPES else "film"
    out.wire = min(WIRE_MAX, max(WIRE_MIN, _kept(design.wire, WIRE_DEFAULT)))
    out.crest = min(CREST_MAX, max(CREST_MIN, _kept(design.crest, CREST_DEFAULT)))
    out.th_h = _angle(design.th_h, TH_H, TH_H_MIN, TH_H_MAX)
    out.th_v = _angle(design.th_v, TH_V, TH_V_MIN, TH_V_MAX)
    out.qtc = min(4.0, max(0.2, design.qtc))
    out.thickness = min(sb.THICKNESS_MAX, max(sb.THICKNESS_MIN, design.thickness))
    out.f_ctrl = 0.0 if design.f_ctrl <= 0 else min(FREQ_TOP, max(F_CTRL_MIN, design.f_ctrl))
    out.length = 0.0 if design.length <= 0 else min(LENGTH_MAX, max(LENGTH_MIN, design.length))
    roll = float(getattr(design, "wg_roll", 0.0) or 0.0)
    out.wg_roll = (WG_ROLL_DEFAULT if not math.isfinite(roll)
                   else min(WG_ROLL_MAX, max(WG_ROLL_MIN, roll)))
    out.fx = 0.0 if design.fx <= 0 else min(FX_MAX, max(FX_MIN, design.fx))
    out.pad = min(PAD_MAX, max(0.0, design.pad))
    out.cd_offset = min(OFFSET_MAX, max(0.0, design.cd_offset))
    for name in ("vb", "fb", "port_area", "extra", "terminal", "power", "hipass",
                 "lock_width", "lock_height"):
        setattr(out, name, max(0.0, getattr(design, name)))
    out.added_mass = max(0.0, float(getattr(design, "added_mass", 0.0) or 0.0))
    out.distance = min(sb.DISTANCE_MAX, design.distance_used)
    out.r_source = max(0.0, float(getattr(design, "r_source", 0.0) or 0.0))
    if not isinstance(getattr(design, "air", None), sa.Air):
        out.air = sa.DEFAULT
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
        "wg_roll": WG_ROLL_DEFAULT,
        "fx": 0.0,
        "order": "LR4",
        "pad": 0.0,
        "zobel": False,
        "lossy": False,
        "wire": WIRE_DEFAULT,
        "core": "air",
        "cap_type": "film",
        "crest": CREST_DEFAULT,
        "cd_offset": 0.0,
        "space": "half",
    }


def _compact_top_tuning(d: Design, out: sb.Design) -> float:
    """Hz: the tuning of a compact top whose port the top's own cabinet builds.

    A copy of the top with the manual alignment at a trial tuning is a cabinet like any other
    (its box design is not tuned again), so halving between the tuning of the alignment and at
    most half again that or 1.6 fs finds the lowest one whose duct is built. When none is, the
    alignment's own tuning stays and the warnings say what fits."""
    def refused(fb: float) -> bool:
        trial = d.with_(alignment="manual", vb=out.vb, fb=fb, port_area=out.port_area)
        try:
            return cabinet(trial)["port_layout"] == "refused"
        except (ValueError, ZeroDivisionError, OverflowError):
            return True

    lo = float(out.fb)
    if not refused(lo):
        return lo
    fs = sb.group(out)["fs"]
    hi = min(sb.TUNE_MAX, max(1.5 * lo, 1.6 * fs))
    if refused(hi):
        return lo
    for _ in range(10):
        mid = 0.5 * (lo + hi)
        if refused(mid):
            lo = mid
        else:
            hi = mid
        if hi - lo < 0.25:
            break
    return round(hi, 1) if not refused(round(hi, 1)) else hi


def box_design(design: Design, aligned: bool = True, fit: bool = True) -> sb.Design:
    """The design of part 1 that the woofer of this top lives in.

    The low-pass of part 1 is switched off because the crossover *is* the low-pass here, and
    the subsonic filter too, because that one sits in the DSP in front of the crossover and
    `prefilter` applies it to both branches once; a design without a volume or without a
    tuning gets them from its alignment, as the curves of part 1 do. The kind is "bass", the
    nearest cabinet Volura knows: a top is not a cabinet of part 1, and the kind of a design
    only decides the default low-pass, which is switched off anyway. The box of part 1 is not the
    front of the top: the waveguide and the bed make that one bigger, so the edges of the front
    are modelled for the top alone and part 1 only learns whether the top stands on the floor or
    not.

    An alignment is not a cheap thing to work out and one curve asks for the same box from five
    sides at once, so the answer is remembered for the drivers and the settings, as the cabinet of
    part 1 and the cabinet of the top remember theirs.
    """
    d = clamp(design)
    tkey = _top_key(d)
    key = (tkey, bool(aligned), bool(fit))
    got = _TOP_BOXES.get(key)
    if got is not None:
        return got
    out = sb.Design(d.driver.with_qts(), count=d.count, wiring=d.wiring, kind="bass",
                    box=d.box, alignment=d.alignment, qtc=d.qtc, vb=d.vb, fb=d.fb,
                    port_kind=d.port_kind, port_count=d.port_count, port_area=d.port_area,
                    port_side=d.port_side, printed_port=d.printed_port,
                    thickness=d.thickness, joints=d.joints, shape=d.shape,
                    lock_width=d.lock_width, lock_height=d.lock_height, extra=d.extra,
                    power=d.power, free_space=d.free_space, filters=False, hipass=0.0,
                    lowpass=0.0, terminal=d.terminal, recess=d.recess, air=d.air,
                    added_mass=d.added_mass, distance=d.distance, r_source=d.r_source)
    if aligned and (out.vb <= 0 or (out.box == "vented" and out.fb <= 0)):
        out = sb.align(out)
    if aligned and fit and out.box == "vented" and out.alignment == "compact":
        # the compact alignment tunes the box of part 1 until its port is built; the woofer
        # box of a top has the front the waveguide asks for, so it is tuned against that one
        fb = _TOP_TUNED.get(tkey)
        if fb is None:
            fb = _compact_top_tuning(d, out)
            if len(_TOP_TUNED) > 64:
                _TOP_TUNED.clear()
            _TOP_TUNED[tkey] = fb
        if fb != out.fb:
            out = out.with_(fb=fb)                  # the port keeps the area it was tried with
    if len(_TOP_BOXES) > 64:
        _TOP_BOXES.clear()
    _TOP_BOXES[key] = out
    return out


# --------------------------------------------------------------------------
#  the cabinet with the waveguide on it
# --------------------------------------------------------------------------

#: the tops worked out so far: part 1 sizes the box and the printed waveguide is a real volume
_TOP_CABINETS: dict = {}
#: the tuning of the compact woofer box of a top, worked out against the top's own cabinet
_TOP_TUNED: dict = {}
#: the box of part 1 of every top worked out so far: its alignment is the expensive part of it
#: and every curve of the top asks for that same box again
_TOP_BOXES: dict = {}


def _top_key(design: Design) -> tuple:
    """What the top cabinet depends on: both drivers and every setting of the design."""
    drv, cd = design.driver, design.cd
    return (((drv.name, drv.brand, drv.fs, drv.qts, drv.qes, drv.qms, drv.vas, drv.sd,
              drv.xmax, drv.re, drv.le, drv.pe, drv.spl, drv.cutout, drv.frame, drv.depth,
              drv.bolts, drv.bolt_circle, drv.bolt_d, drv.displacement),
             (cd.name, cd.brand, cd.exit_mm, cd.re, cd.le, cd.fs, cd.sens, cd.f_min,
              cd.f_top, cd.power, cd.bolts, cd.bolt_circle, cd.bolt_d, cd.body_d, cd.depth)),
            tuple(getattr(design, key) for key in _DESIGN_FIELDS))


def _top_front_loop(design: Design, wall: float = WALL_DEFAULT) -> tuple:
    """The closed outline of the hole in the front and its width and height."""
    q = waveguide_outer_mouth(design, wall, 64)[:-1]
    q = np.ascontiguousarray(_offset_ring(q, MOUTH_PLAY))
    if len(q) < 3:
        raise ValueError(tr("the waveguide has no mouth to cut"))
    lo, hi = q.min(axis=0), q.max(axis=0)
    return q, float(hi[0] - lo[0]), float(hi[1] - lo[1])


def _top_front_allowance(design: Design) -> tuple:
    """mm, the part of the front the printed waveguide really covers."""
    _q, w, h = _top_front_loop(design)
    fd = _throat_flange_d(clamp(design), WALL_DEFAULT)
    return max(w + 2.0 * MOUTH_RIM, fd), max(h + 2.0 * MOUTH_RIM, fd)


def _top_baffle_size(design: Design) -> tuple:
    """(width, height, cutout width, cutout height) of the front the top needs."""
    d = clamp(design)
    boxd = box_design(d, aligned=True, fit=False)
    port = sb.port_of(boxd) if boxd.box == "vented" else None
    lay = sb.driver_layout(boxd, port=port)
    _q, cw, ch = _top_front_loop(d)
    aw, ah = _top_front_allowance(d)
    m = sb.BAFFLE_MARGIN
    od = max(1.0, float(lay["od"]))
    front_w = max(cw, aw, od)
    front_h = max(ch, ah)
    need_w, need_h = lay["need"]
    bw = max(float(need_w), front_w + 2.0 * m)
    bh = max(float(need_h) + front_h + m, max(od, front_h) + front_h + 3.0 * m,
             front_h + 2.0 * m)
    if d.shape == "lock":
        if d.lock_width > 0.0:
            bw = max(bw, d.lock_width)
        if d.lock_height > 0.0:
            bh = max(bh, d.lock_height)
    return bw, bh, cw, ch


def cabinet(design: Design) -> dict:
    """The cabinet of the top: the box of part 1, the waveguide on its front and its air.

    The baffle holds the woofer low and the mouth of the waveguide above it, centred in the
    width. The hole in the front is the printed mouth with `MOUTH_PLAY` around it, not the
    rim that screws on, and the front is grown until that hole and the seat of the woofer
    have `BAFFLE_MARGIN` all round them. What the waveguide takes out of the box is air too:
    its printed volume stands behind the front and is subtracted from the net, after which
    the depth is the one that leaves the volume the alignment asked for. With `shape` "lock"
    what the user filled in is the minimum, never a size the waveguide no longer fits in. A
    waveguide longer than the box is deep makes the box deeper instead of sticking through the
    back panel; `warnings` says how much bigger that made the box than the alignment asked for.

    Like `speaker_box.cabinet`, the answer is remembered for the drivers and the settings.
    """
    key = _top_key(design)
    got = _TOP_CABINETS.get(key)
    if got is not None:
        return got
    d = clamp(design)
    boxd = box_design(d, aligned=True)
    bw, bh, cw, ch = _top_baffle_size(d)
    wg_volume = max(0.0, float(waveguide_solid(d).volume()) * 1e-6)
    vb = max(0.0, boxd.vb + wg_volume)
    locked = boxd.with_(shape="lock", lock_width=bw, lock_height=bh, vb=vb, braces=False)
    cab = sb.cabinet(locked)
    net0 = float(cab["air"]["net"]) - wg_volume
    need = _waveguide_depth(d)
    for _ in range(4):
        # a waveguide longer than the box is deep does not go through the back panel: the
        # box grows instead, and `warnings` says how much bigger it became for that
        bw_i, bd_i, bh_i = (float(v) for v in cab["inner"])
        if bd_i + 1e-6 >= need:
            break
        air0 = cab["air"]
        brace = (float(air0["bracing"]) / float(air0["gross"])
                 if float(air0["gross"]) > 0.0 else 0.0)
        vb = max(vb, need * bw_i * bh_i * 1e-6 * (1.0 - brace)
                 + float(air0["port"]) - float(air0["driver"]))
        locked = boxd.with_(shape="lock", lock_width=bw, lock_height=bh, vb=vb, braces=False)
        cab = sb.cabinet(locked)
    bw, bd, bh = (float(v) for v in cab["inner"])
    air = dict(cab["air"])
    air["target"] = float(boxd.vb)
    air["waveguide"] = wg_volume
    air["net"] = max(0.0, float(air["gross"]) - float(air["driver"]) - float(air["port"])
                     - float(air["bracing"]) - wg_volume)
    air["depth_extra"] = max(0.0, float(air["net"]) - net0)
    m = sb.BAFFLE_MARGIN
    _aw, ah = _top_front_allowance(d)
    lower_h = max(2.0 * m, bh - ah - m)
    lay = sb.driver_layout(cab["design"], bw, lower_h, cab["port"], cab["inner"])
    cd_y = lower_h + 0.5 * ah
    cd_y = min(max(cd_y, m + 0.5 * ch), bh - m - 0.5 * ch)
    centre = (0.5 * bw, float(cd_y))
    top_layout = dict(lay)
    top_layout.update({"cd_center": centre, "cd_cutout": (cw, ch),
                       "lower_height": lower_h, "front_allowance": (cw, ah)})
    out = dict(cab)
    out.update({"air": air, "layout": top_layout, "cd_center": centre,
                "cd_cutout": (cw, ch), "waveguide_volume": wg_volume,
                "lower_height": lower_h})
    if len(_TOP_CABINETS) > 64:
        _TOP_CABINETS.clear()
    _TOP_CABINETS[key] = out
    return out


def air_volume(design: Design) -> dict:
    """The litres of the top: the part-1 rows plus the volume the printed waveguide takes."""
    return dict(cabinet(design)["air"])


def _front_transform(m: mf.Manifold, R: np.ndarray, off: np.ndarray) -> mf.Manifold:
    """A solid of the front into the space of the model: first the axes of the front, then its place."""
    M = np.concatenate([R, np.asarray(off, dtype=float).reshape(3, 1)], axis=1)
    return m.transform(np.ascontiguousarray(M, dtype=np.float64))


def _waveguide_mount(design: Design, cab: dict = None) -> tuple:
    """The transform that stands the waveguide in its hole, and the surface of that hole."""
    cab = cabinet(design) if cab is None else cab
    R, origin, zcol = sb._front_axes(float(cab["thickness"]))
    cx, cy = (float(v) for v in cab["cd_center"])
    surface = origin + R @ np.array([cx, cy, 0.0], dtype=float)
    L = float(waveguide(clamp(design))["L"])
    return R, surface, surface - L * np.asarray(zcol, dtype=float)


def mounted_solids(design: Design, cab: dict = None,
                   trim: mf.Manifold = None) -> list:
    """The printed waveguide as it is mounted in the front, as volumes in the space of the model.

    Its mouth stands flush with the outside of the front and its throat is as far back as the
    waveguide is long, which is where it will sit once it is screwed on. With `trim` the front
    panel is taken away from the solid, so the rim that lies against it is not mistaken for
    a collision.
    """
    cab = cabinet(design) if cab is None else cab
    R, _surface, off = _waveguide_mount(design, cab)
    m = _front_transform(waveguide_solid(clamp(design)), R, off)
    if trim is not None:
        m = m - trim
    return [(tr("Waveguide"), m)]


def _compression_driver_solid(design: Design, cab: dict, R: np.ndarray,
                              off: np.ndarray) -> mf.Manifold:
    """The body of the horn driver behind the throat of the waveguide, as a dummy."""
    d = clamp(design)
    body, length = _cd_dummy(d)
    seg = sb._preview_segments(body)
    m = mf.Manifold.cylinder(length, 0.5 * body, 0.5 * body, seg)
    m = m.translate((0.0, 0.0, -(THROAT_PLATE + length)))
    return _front_transform(m, R, off)


def driver_solids(design: Design, cab: dict = None, trim: mf.Manifold = None) -> list:
    """The woofer and the horn driver of the top where they sit, as volumes for the preview."""
    cab = cabinet(design) if cab is None else cab
    out = sb.driver_solids(cab["design"], cab, trim=trim)
    R, _surface, off = _waveguide_mount(design, cab)
    out.append((tr("Compression driver"), _compression_driver_solid(design, cab, R, off)))
    return out


def top_panel_holes(design: Design, cab: dict = None) -> dict:
    """What is cut in the front of a top: the woofer, the port, the terminal and the horn."""
    cab = cab if cab is not None else cabinet(design)
    d = clamp(design)
    sbd, p = cab["design"], cab["port"]
    bw, bd, bh = (float(v) for v in cab["inner"])
    t = float(cab["thickness"])
    lay = cab["layout"]
    out = {key: {"loops": [], "note": "", "fits": True} for key in sb.PANELS}
    notes = {key: [] for key in sb.PANELS}
    edge = []
    if lay["drivers"]:
        seat = _num(sbd.driver.cutout, tr("Cutout")) + sb.CUT_CLEAR
        for (cx, cy) in lay["drivers"]:
            out["front"]["loops"].append(sb._circle(cx, cy, max(1.0, seat)))
        bc = _num(sbd.driver.bolt_circle, tr("Bolt circle"))
        nb = max(0, int(sbd.driver.bolts))
        if bc > 0.0 and nb > 0:
            hole = _num(sbd.driver.bolt_d, tr("Bolt")) + sb.BOLT_CLEAR
            for (cx, cy) in lay["drivers"]:
                for i in range(nb):
                    a = 2.0 * math.pi * (i + 0.5) / nb
                    out["front"]["loops"].append(
                        sb._circle(cx + 0.5 * bc * math.cos(a),
                                   cy + 0.5 * bc * math.sin(a), max(1.0, hole)))
        notes["front"].append(tr("driver seat Ø {d} mm").format(d=round(seat)))
    if p is not None and cab["port_layout"] != "refused":
        mouth = sb.port_mouth(sbd, p, cab["inner"])
        if mouth["corners"]:
            leg = mouth["width"]
            for (cx, cz), (sx, sz) in sb._corners(bw, bh, 0.0):
                edge.append(sb._triangle(cx, cz, leg, sx, sz))
        elif mouth["kind"] == "slot":
            edge.append(sb._rect_loop(0.5 * mouth["width"], 0.5 * mouth["height"],
                                      mouth["width"], mouth["height"]))
        else:
            for (cx, cy) in lay["port"]:
                out["front"]["loops"].append(sb._circle(cx, cy,
                                                        max(mouth["hole"], mouth["height"])))
        notes["front"].append(tr("port mouth {a} mm2").format(a=round(mouth["area"])))
    q, _cw, _ch = _top_front_loop(d)
    cx, cy = cab["cd_center"]
    out["front"]["loops"].append(q + np.array([cx, cy], dtype=float))
    notes["front"].append(
        (tr("waveguide {w} x {h} mm, rolled {r} mm") if d.wg_roll > 0.0 else
         tr("waveguide {w} x {h} mm")).format(
             w=round(cab["cd_cutout"][0]), h=round(cab["cd_cutout"][1]),
             r=round(d.wg_roll, 1)))
    out["front"]["loops"].extend(edge)
    for key, parts in notes.items():
        if parts:
            out[key]["note"] = ", ".join(parts)
    plate = _num(sbd.terminal, tr("Terminal plate"))
    if plate > 0.0:
        out["back"]["loops"].append(sb._rect_loop(0.5 * bw, 0.25 * bh, plate, plate))
        out["back"]["note"] = tr("terminal plate {s} mm").format(s=round(plate))
    if not sb._fits(out["back"]["loops"], sb.BAFFLE_MARGIN, sb.BAFFLE_MARGIN,
                    bw - sb.BAFFLE_MARGIN, bh - sb.BAFFLE_MARGIN):
        out["back"]["fits"] = False
    fx0, fy0, fx1, fy1 = sb._inner_rect("front", bw, bd, bh, t, sbd.joints)
    rest = [q for q in out["front"]["loops"] if not any(q is w for w in edge)]
    if rest and not sb._fits(rest, fx0 + sb.BAFFLE_MARGIN, fy0 + sb.BAFFLE_MARGIN,
                             fx1 - sb.BAFFLE_MARGIN, fy1 - sb.BAFFLE_MARGIN):
        out["front"]["fits"] = False
    if edge and not sb._fits(edge, fx0, fy0, fx1, fy1):
        out["front"]["fits"] = False
    return out


def top_design_panels(design: Design) -> list:
    """The panels of the top cabinet, with the holes of the woofer, the port and the horn."""
    cab = cabinet(design)
    bw, bd, bh = (float(v) for v in cab["inner"])
    t = float(cab["thickness"])
    holes = top_panel_holes(design, cab)
    if cab["design"].joints == "fingers":
        panels = boxgen.box_panels(bw, bd, bh, t, lid="closed")
    else:
        panels = sb.butt_panels(bw, bd, bh, t, cab["design"].recess)
    items = []
    d = clamp(design)                         # the top itself; cab["design"] is its box
    grille = sb.grille_note(cab["design"], cab["inner"], t)
    for key, panel in zip(sb.PANELS, panels):
        note = holes[key]["note"]
        if key == "front" and grille:
            note = ", ".join(x for x in (note, grille) if x)
        if key == "front" and d.edge != "square":
            what = (tr("rout a {r} mm round-over along the four front edges of the glued box")
                    if d.edge == "round" else
                    tr("rout a {r} mm chamfer along the four front edges of the glued box"))
            note = ", ".join(x for x in (note, what.format(r=round(d.edge_r))) if x)
        items.append({"panel": panel, "holes": holes[key]["loops"], "name": key,
                      "label": str(boxgen.PANEL_LABELS[key]),
                      "note": note, "fits": holes[key]["fits"]})
    for panel in sb.port_panels(cab["design"], cab):
        note = tr("port duct {l} mm").format(l=round(cab["port"]["lphys"]))
        if str(panel.name) == str(tr("Corner panel")):
            note = note + ", " + tr("edges at 45 degrees")
        items.append({"panel": panel, "holes": [], "name": str(panel.name),
                      "label": str(panel.name), "note": note, "fits": True})
    return items


#: the panels of a top come from the same call as those of a box and a horn, so the window
#: and the worksheet need to know nothing of the difference
design_panels = top_design_panels


def cabinet_drawing(design: Design, layer: str = None, label_layer: str = None,
                    labels: bool = True, gap: float = 2.0) -> Drawing:
    """The panels of the top on a drawing, every hole with the panel it belongs to."""
    layer = layer or default_layer_names("cut")[0]
    if label_layer is None:
        label_layer = default_layer_names("engrave")[0]
    dr = Drawing()
    dr.ensure_layer(layer, "#ff0000", "cut")
    if labels and label_layer:
        dr.ensure_layer(label_layer, "#0000ff", "engrave")
    x = 0.0
    for i, it in enumerate(top_design_panels(design)):
        src = i + 1
        pts = np.asarray(it["panel"].points, dtype=float)
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        off = np.array([x - float(lo[0]), -float(lo[1])], dtype=float)
        dr.add_path(pts + off, closed=True, layer=layer, filled=True, src=src)
        for q in it["holes"]:
            dr.add_path(np.asarray(q, dtype=float) + off, closed=True, layer=layer,
                        filled=False, src=src)
        if labels and label_layer:
            for loop in boxgen.label_loops(it["panel"], 4.0):
                dr.add_path(loop + off, closed=True, layer=label_layer, filled=True,
                            src=src)
        x += float(hi[0] - lo[0]) + max(0.0, float(gap))
    return dr


def edge_profile(edge: str, r: float) -> np.ndarray:
    """The wood a router takes off one edge, in the corner's own (u, v) plane with the edge at
    the origin and the two faces along +u and +v: a triangle for a chamfer, the square less a
    quarter circle for a round-over."""
    if edge == "chamfer":
        return np.array([[0.0, 0.0], [r, 0.0], [0.0, r]], dtype=float)
    arc = [(r - r * math.cos(a), r - r * math.sin(a))
           for a in np.linspace(0.0, 0.5 * math.pi, 25)]
    return np.array([[0.0, 0.0]] + arc[::-1], dtype=float)


def edge_cutters(design: Design) -> list:
    """The four front edges as solids to take away: along the width at the bottom and at the
    top, along the height at the left and at the right (the front is at y = 0)."""
    d = clamp(design)
    if d.edge == "square" or d.edge_r <= 0.0:
        return []
    W, _D, H = (float(v) for v in cabinet(d)["outer"])
    y0 = -float(cabinet(d)["design"].recess)       # the front edges stand before the baffle
    cs = mf.CrossSection([np.ascontiguousarray(edge_profile(d.edge, d.edge_r))],
                         mf.FillRule.NonZero)
    pad = 1.0
    out = []
    # along x: the profile lies in the (y, z) plane; mirror it for the top edge
    bar = cs.extrude(W + 2 * pad)                 # profile in (u, v) = (x, y), extruded along z
    for z0, sz in ((0.0, 1.0), (H, -1.0)):
        m = bar.transform(np.ascontiguousarray(np.array(
            [[0.0, 0.0, 1.0, -pad], [1.0, 0.0, 0.0, y0], [0.0, sz, 0.0, z0]], dtype=float)))
        out.append(m)
    bar = cs.extrude(H + 2 * pad)
    for x0, sx in ((0.0, 1.0), (W, -1.0)):
        m = bar.transform(np.ascontiguousarray(np.array(
            [[sx, 0.0, 0.0, x0], [0.0, 1.0, 0.0, y0], [0.0, 0.0, 1.0, -pad]], dtype=float)))
        out.append(m)
    return out


def cabinet_manifolds(design: Design) -> list:
    """The panels of the top as volumes, every hole cut clean through, and the front edges
    rounded or chamfered as the router will."""
    out = []
    for it in top_design_panels(design):
        panel = it["panel"]
        loops = [_loop(panel.points, True)] + [_loop(q, False) for q in it["holes"]]
        cs = mf.CrossSection(loops, mf.FillRule.NonZero)
        out.append(cs.extrude(float(panel.thickness))
                   .transform(np.ascontiguousarray(panel.matrix()[:3], dtype=np.float64)))
    cut = edge_cutters(design)
    if cut:
        tool = mf.Manifold.batch_boolean(cut, mf.OpType.Add)
        out = [m - tool for m in out]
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

#: the coils of which the wire is already measured out: the same inductance and wire diameter
#: come back every time the dialog recomputes, and the search below is not free
_COILS: dict = {}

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


def _coil_turns(value: float, wire: float) -> tuple:
    """The coil of `value` henry in `wire` millimetres that costs the least copper, as its
    number of turns and the length of its wire in metres.

    The inductance of an air solenoid of N turns, mean radius r, length l and radial depth c -
    everything in inch - is Medhurst' `L = 0.8 N^2 r^2 / (6 r + 9 l + 10 c)` in microhenry. The
    wire lies in the winding in squares, so the coil with `n` turns in a layer is `n wire` long
    and as many layers deep, and the shape that costs the least wire for its inductance is the
    square one: `N = n^2` turns in `n` layers of `n`, which is the optimum the coil calculators
    of Brooks search for. For every `n` the radius that makes the inductance is the root of a
    quadratic; the shortest wire over all the `n` is the answer, and the resistance is flat
    enough around it that a finer search is wasted.
    """
    key = (round(float(value) * 1e9), round(float(wire) * 1e6))
    got = _COILS.get(key)
    if got is not None:
        return got
    l_us = max(1e-12, float(value)) * 1e6
    d = max(0.01, float(wire)) * 0.001 / INCH        # the wire diameter in inch
    best = None
    for n in range(1, 64):
        turns, side = n * n, n * d                  # the winding is a square of side n wire
        a = 0.8 * turns * turns
        b = 6.0 * l_us                              # a r^2 - b r + c = 0
        c = -l_us * 19.0 * side                     # 9 l + 10 c with l = c = side
        r = (b + math.sqrt(b * b - 4.0 * a * c)) / (2.0 * a)
        if r <= side / 2.0:                         # nothing left for the former to sit on
            continue
        metre = 2.0 * math.pi * r * turns * INCH
        if best is None or metre < best[1]:
            best = (turns, metre)
    if best is None:
        # so little inductance for so thick a wire that no square winding fits: a handful of
        # turns on a former of 20 mm, whose resistance is nothing next to the load anyway
        turns = max(3, int(round(0.02 / (2.0 * 0.001 * float(wire)))))
        best = (turns, turns * math.pi * 0.02)
    _COILS[key] = best
    return best


def coil_dcr(value: float, wire: float = WIRE_DEFAULT, core: str = "air") -> float:
    """ohm, the resistance of the wire of the coil of `value` henry: `wire` millimetres of
    copper, wound on the shape that costs the least of it (`_coil_turns`), at 20 C.

    The length of the wire follows from the inductance and the diameter alone, which is what
    makes the number usable before the coil is bought; a coil that is wound loose on a bigger
    former costs a little more. A coil on a ferrite or iron powder core is `CORE_DCR_FACTOR` of
    it, because the core gives the inductance and the wire has fewer turns to carry - and pays
    for it with a core that saturates and a permeability that is not flat, which is why a
    crossover coil is air core unless the box is small.
    """
    if not value > 0 or not wire > 0:
        return 0.0
    metre = _coil_turns(float(value), float(wire))[1]
    area = math.pi * (0.001 * float(wire) / 2.0) ** 2
    factor = CORE_DCR_FACTOR if core == "ferrite" else 1.0
    return factor * RHO_COPPER * metre / area


def esr(cap_type: str = "film") -> float:
    """ohm, the equivalent series resistance of a capacitor wound like this."""
    return ESR.get(cap_type, ESR["film"])


def element_losses(design: Design, elems) -> list:
    """the ohm every element of this ladder adds in series with itself: the wire of a coil and
    the winding of a capacitor, and nothing at all with the ideal parts, which is the default and
    has to stay exactly what it is. ``speaker_optimize`` solves ladders of its own making with
    this, which is why it stands here and not inside `parts`."""
    d = clamp(design)
    if not d.lossy:
        return [0.0] * len(elems)
    out = []
    for _pos, kind, value in elems:
        if kind == "LR":
            out.append(coil_dcr(value[0], d.wire, d.core))
        elif kind == "L":
            out.append(coil_dcr(value, d.wire, d.core))
        else:
            out.append(esr(d.cap_type) if kind == "C" else 0.0)
    return out


def v_rating(volts: float) -> float:
    """V, the smallest voltage a capacitor is rated for that stands this peak.

    0 means that 400 V is not enough either, which `warnings` says instead of naming a value
    that does not exist.
    """
    return next((v for v in VOLTAGE_RATINGS if v >= volts), 0.0)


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
    """dB the horn driver is above the woofer, also when that is more than a pad can take.

    A measurement brings its own level: of the horn driver it is the middle of its FRD, and the
    woofer follows its own measurement when it has one. That level is the one of 2.83 V at one
    metre, which is what the model of the box answers too - see `woofer_pressure`.
    """
    d = clamp(design)
    if d.pad > 0:
        return d.pad
    if d.cd_frd:
        cd = plateau(d.cd_frd["f"], d.cd_frd["db"], d)
    elif d.cd.sens > 0:
        cd = d.cd.sens
    else:
        return 0.0
    # the two branches meet far above the baffle step, where the front holds the woofer's
    # sound in front of it whether the top stands free or not; a baffle step network takes
    # that step off there, and the horn driver has to come down as far
    if d.woofer_frd:
        woofer = plateau(d.woofer_frd["f"], d.woofer_frd["db"], d)
    else:
        woofer = sb.model_sensitivity(box_design(d).with_(free_space=False))
    if d.bsc:
        woofer -= bsc_db(d)
    return cd - woofer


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

    Next to every element the `..._loss` lists give the ohm it adds in series with itself: the
    wire of the coil (`coil_dcr`) and the winding of the capacitor (`ESR`). They are all zero
    with the ideal parts, which is the default, and `network` puts them in the ladder when they
    are not.

    The `..._real` lists are what goes into the box: the values of the book rounded to what the
    shop has, or, when `custom_parts` carries an answer of ``speaker_optimize`` that still fits
    this crossover, the values that search found. The ideal lists are never touched by that, so
    the gray curve of the dialog keeps drawing the crossover of the books next to the built one.
    `tuned` says which of the two it is: the row of the crossover in `summary` reads it.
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
    if d.bsc:
        # a coil with a resistor across it, in series before the low pass: the coil passes the
        # bass, above the baffle step the resistor takes the step off what the front adds - for a
        # top that stands free.  The arm is a divider of the resistance of the woofer, so the
        # resistor across the coil is the one that leaves `bsc_db` of it: rl * (10^(db/20) - 1).
        db = bsc_db(d)
        r = rl * (10.0 ** (db / 20.0) - 1.0)
        l = r / (2.0 * math.pi * front_step(d))
        lp = [("s", "LR", (l, r))] + lp
        lp_real = [("s", "LR", (coil(l), preferred(r)))] + lp_real
    pad = pad_of(d)
    if pad["db"] > 0:
        hp = hp + [("s", "R", pad["series"])]
        hp_real = hp_real + [("s", "R", pad["series_real"])]
    tuned = tuned_parts(d, lp, hp, pad, rl, rh)
    if tuned is not None:
        lp_real, hp_real, pad = tuned
    return {"fx": d.fx_used, "order": d.order, "woofer_ohm": rl, "cd_ohm": rh,
            "lp": lp, "lp_real": lp_real, "hp": hp, "hp_real": hp_real,
            "lp_loss": element_losses(d, lp), "lp_real_loss": element_losses(d, lp_real),
            "hp_loss": element_losses(d, hp), "hp_real_loss": element_losses(d, hp_real),
            "pad": pad, "zobel": zobel_of(d), "tuned": tuned is not None}


def tuned_parts(design: Design, lp, hp, pad: dict, rl: float, rh: float) -> tuple:
    """The values ``speaker_optimize`` found for this ladder, or None when there are none.

    The answer of a search belongs to the crossover it was searched for, so it carries a key of
    that crossover: its frequency, its order, the resistance of both branches and the
    attenuation the pad was built for - the five numbers `parts` names in its own dict, which is
    also where the search takes them from. A hand that turns one of them turns the answer into
    the past and the values of the book come back; the same happens to an answer that was edited
    by hand and is a ladder of another shape, because then the two ladders are not the two
    ladders the search stood on.

    Only the values to buy are replaced, so the ideal lists go on telling what the books said,
    and with them the gray curve of the dialog. The pad comes along with the two ladders: its
    resistors are one decision and its dB comes along too, so that the wattage of the resistors
    and the shop list speak about the pad that is really built and not about the one of the
    books. Every value is rounded to the shop on the way in, so that a document in which a hand
    has been does not order a coil of a number that exists on no spool.
    """
    raw = getattr(design, "custom_parts", None)
    if not isinstance(raw, dict) or not isinstance(raw.get("lp"), list) \
            or not isinstance(raw.get("hp"), list):
        return None
    try:
        key = [float(raw["fx"]), float(raw["woofer_ohm"]), float(raw["cd_ohm"]),
               float(raw["pad_db"])]
    except (KeyError, TypeError, ValueError):
        return None
    for got, want in zip(key, (design.fx_used, rl, rh, pad["db"])):
        if not math.isfinite(got) or abs(got - want) > 0.01 + 0.001 * abs(want):
            return None
    if str(raw.get("order")) != design.order:
        return None

    def value_of(kind, got):
        """the value of one element out of the answer, or None when it is not a number to build
        with, in which case the value of the book is kept for that one element"""
        try:
            if kind == "LR":
                pair = (float(got[0]), float(got[1]))
                return pair if pair[0] > 0.0 and pair[1] > 0.0 and all(map(math.isfinite, pair)) \
                    else None
            value = float(got)
            return value if value > 0.0 and math.isfinite(value) else None
        except (TypeError, ValueError, IndexError, KeyError):
            return None

    def of_shop(kind, want):
        """the value of one element as the shop has it: a coil in its steps of 0.01 mH, everything
        else in the series the parts are bought in"""
        return ((coil(want[0]), preferred(want[1])) if kind == "LR" else
                (coil(want) if kind == "L" else preferred(want)))

    def branch(ideal, stored):
        """the ladder of the book, rounded to what the shop has, with the values of the answer in
        it; None when the answer is not a ladder of the same shape as this one"""
        if len(stored) != len(ideal):
            return None
        out = []
        for (pos, kind, want), row in zip(ideal, stored):
            if not isinstance(row, (list, tuple)) or len(row) != 3 \
                    or (str(row[0]), str(row[1])) != (pos, kind):
                return None
            value = value_of(kind, row[2])
            # the values of a search are snapped before it reports them, but a document is a place
            # where a hand has been, and nothing may be ordered that the shop does not have
            out.append((pos, kind, of_shop(kind, want) if value is None else of_shop(kind, value)))
        return out

    lp_real, hp_real = branch(lp, raw["lp"]), branch(hp, raw["hp"])
    if lp_real is None or hp_real is None:
        return None
    if pad["db"] > 0.001:
        try:
            db, series, parallel = (float(raw["pad"]["db"]), float(raw["pad"]["series"]),
                                    float(raw["pad"]["parallel"]))
        except (KeyError, TypeError, ValueError):
            return None                     # a pad without two resistors is no pad to build
        if not (0.001 < db <= PAD_MAX and series > 0.0 and parallel > 0.0
                and math.isfinite(series) and math.isfinite(parallel)):
            return None
        n = 10.0 ** (db / 20.0)
        burn = max(0.0, design.power_used) * POWER_MARGIN
        pad = dict(pad, tuned_db=db, series_real=preferred(series),
                   parallel_real=preferred(parallel),
                   watts_series=burn * (1.0 - 1.0 / n), watts_parallel=burn * (n - 1.0) / (n * n))
        if hp_real and hp_real[-1][1] == "R":
            # the series resistor is a part of the ladder as well as of the pad, and the ladder,
            # the drawing and the shop list have to say the one number
            hp_real = hp_real[:-1] + [("s", "R", pad["series_real"])]
    return lp_real, hp_real, pad


def optimized_note(design: Design) -> str:
    """The sentence of a crossover that plays on the values a search found, or `""`.

    Both numbers are the worst deviation of the sum from the flat line, as ``speaker_optimize``
    measured them for the answer that is in force: what it is with the values of the shop in it
    and what it was with the ones of the book. Nothing is said when the books are in force, and
    nothing when the answer came back without its numbers - an old document, an answer somebody
    trimmed by hand - because a row that promises a flatness the top does not have is worse than
    a row that says nothing.
    """
    raw = getattr(design, "custom_parts", None)
    if not parts(design)["tuned"]:
        return ""
    try:
        shop, book = float(raw["max"]["shop"]), float(raw["max"]["book"])
    except (KeyError, TypeError, ValueError):
        return ""
    if not (math.isfinite(shop) and math.isfinite(book)):
        return ""
    return tr(", optimized: ripple {v} dB (textbook {t} dB)").format(
        v=f"{shop:.1f}", t=f"{book:.1f}")


def pad_watts(design: Design, power: dict = None) -> tuple:
    """W, the wattage the two resistors of the pad are bought for: `(series, parallel)`.

    With the ideal parts nothing is known of what the crossover does to the power of the
    amplifier, so a resistor is bought for the worst case of `pad_of`: the whole of that power
    in front of the pad. With `lossy` on the ladder is solved and `part_power` says what the
    pink spectrum really burns in the two resistors - the steep flank of the high pass keeps
    nearly all the power of the woofer out of them, which is why the same pad is bought for a
    small part of the wattage once the crossover is known. Pass the `power` of `part_power` when
    it is already there; it is a response calculation and this is called from a table.
    """
    d = clamp(design)
    pad = parts(d)["pad"]
    if pad["db"] <= 0.001:
        return 0.0, 0.0
    if not d.lossy:
        return pad["watts_series"], pad["watts_parallel"]
    heat = part_power(d) if power is None else power
    return (float(heat.get("pad_s", {}).get("watts", 0.0)),
            float(heat.get("pad_p", {}).get("watts", 0.0)))


def elements(design: Design) -> list:
    """The parts of the crossover, as rows for the dialog.

    One row per component: the branch it is in, where it stands, the value to order and what
    the ideal value would have been, so that the difference between the two is visible in the
    table. A resistor also says what it burns at full volume, with the margin of
    `POWER_MARGIN`, and the rating to order; `watts` is 0 for a coil and a `rating` of 0 says
    that the biggest of `POWER_RATINGS` is not enough and the level had better come off in the
    amplifier. The resistors of the pad are bought for what `pad_watts` says they burn: the
    whole power of the amplifier with the ideal parts, and what the pink spectrum leaves there
    once the losses of the shop are known.

    A coil also says what it is wound in (`wire`, mm) and what that wire measures (`dcr`), and a
    capacitor what its winding measures (`esr`) and the peak voltage that stands over it
    (`volts`), with the rating of `VOLTAGE_RATINGS` to order it on (`v_rating`). The watts of a
    wire and of a winding come from `part_power` and are 0 with the ideal parts, which have
    neither; the voltage over a capacitor is a property of the circuit and stands there with
    either kind of part.
    """
    d = clamp(design)
    p = parts(d)
    pad = p["pad"]
    power = part_power(d)
    pad_s, pad_p = pad_watts(d, power)
    rows = []
    for branch, ideal, real, loss, heat in (
            (tr("Woofer"), p["lp"], p["lp_real"], p["lp_real_loss"], power["lp"]),
            (tr("Horn driver"), p["hp"], p["hp_real"], p["hp_real_loss"], power["hp"])):
        for i, ((pos, kind, want), (_pos, _kind, value)) in enumerate(zip(ideal, real)):
            burn = heat[i]["watts"] if i < len(heat) else 0.0
            dcr = loss[i] if d.lossy and kind in ("L", "LR") else 0.0
            if kind == "LR":
                rows.append({"branch": branch, "pos": POS_LABELS[pos],
                             "what": tr("Baffle step network"),
                             "ideal": f"{fmt('L', want[0])} // {fmt('R', want[1])}",
                             "value": f"{fmt('L', value[0])} // {fmt('R', value[1])}",
                             "watts": burn, "rating": 0.0,
                             "wire": d.wire if d.lossy else 0.0, "dcr": dcr, "esr": 0.0,
                             "volts": 0.0, "v_rating": 0.0})
                continue
            esr_ = loss[i] if d.lossy and kind == "C" else 0.0
            volts = heat[i]["peak"] if d.lossy and kind == "C" and i < len(heat) else 0.0
            row = {"branch": branch, "pos": POS_LABELS[pos], "what": WHAT_LABELS[kind],
                   "ideal": fmt(kind, want), "value": fmt(kind, value),
                   "watts": burn, "rating": 0.0,
                   "wire": d.wire if d.lossy and kind == "L" else 0.0, "dcr": dcr,
                   "esr": esr_, "volts": volts,
                   "v_rating": v_rating(volts * VOLTAGE_MARGIN) if volts else 0.0}
            if kind == "R" and pad["db"] > 0:
                row["watts"] = pad_s
                row["rating"] = rating(row["watts"])
            rows.append(row)
    zo = p["zobel"]
    if pad["db"] > 0:
        burn = pad_p
        rows.append({"branch": tr("Horn driver"), "pos": tr("Parallel"),
                     "what": tr("Resistor"), "ideal": fmt("R", pad["parallel"]),
                     "value": fmt("R", pad["parallel_real"]),
                     "watts": burn, "rating": rating(burn),
                     "wire": 0.0, "dcr": 0.0, "esr": 0.0,
                     "volts": power["pad_p"].get("peak", 0.0) if d.lossy else 0.0,
                     "v_rating": 0.0})
    if zo["uf"] > 0:
        zr = power["zobel_r"]
        burn = zr.get("watts", 0.0) if d.lossy else 0.0
        peak = power["zobel_c"].get("peak", 0.0) if d.lossy else 0.0
        rows.append({"branch": tr("Woofer"), "pos": tr("Parallel"),
                     "what": tr("Zobel network"), "ideal": "",
                     "value": f"{zo['ohm']:.1f} ohm + {zo['uf']:.1f} uF",
                     "watts": burn, "rating": rating(burn) if burn else 0.0,
                     "wire": 0.0, "dcr": 0.0, "esr": esr(d.cap_type) if d.lossy else 0.0,
                     "volts": peak,
                     "v_rating": v_rating(peak * VOLTAGE_MARGIN) if peak else 0.0})
    return rows


def _impedance(kind: str, value, w, loss: float = 0.0):
    """The impedance of one component at these angular frequencies, with the `loss` ohm of its
    own wire or winding in series with it; "LR" is a coil and a resistor side by side, the
    baffle step network, and its loss sits with the coil, because that is the wire in it."""
    if kind == "LR":
        l, r = value
        return 1.0 / (1.0 / (loss + 1j * w * l) + 1.0 / r)
    if kind == "L":
        return loss + 1j * w * value
    if kind == "C":
        return loss - 1j / (w * value)
    return np.full(np.shape(w), complex(value + loss))


def ladder(elems, load, w, loss=None) -> tuple:
    """What a chain of `elems` in front of `load` does: its transfer and its input impedance.

    The elements are `(position, kind, value)` in henry, farad and ohm, read from the
    amplifier towards the driver, and `loss` the ohm that every one of them adds in series
    with itself - the wire of a coil and the winding of a capacitor, or nothing at all, which
    is the ideal ladder. Each section is a two-port and the matrices multiply into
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
    for i, (pos, kind, value) in enumerate(elems):
        z = _impedance(kind, value, w, 0.0 if loss is None else loss[i])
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


def baffle_step(design: Design) -> float:
    """Hz, where the front of this top stops holding the woofer's sound in front of it."""
    w = max(1.0, float(cabinet(clamp(design))["outer"][0])) / 1000.0
    return BAFFLE_STEP_K / w


def baffle_shelf(design: Design, freqs) -> np.ndarray:
    """The baffle step of a top that stands free: a first-order shelf from a half (6 dB down,
    the whole room) far below `baffle_step` to one (the half room in front) far above it,
    3 dB under the top at `baffle_step` itself."""
    f = np.maximum(np.asarray(freqs, dtype=float), 0.1)
    wa = 2.0 * math.pi * baffle_step(design) / math.sqrt(2.0)
    s = 2j * math.pi * f
    return (s + wa) / (s + 2.0 * wa)


def baffle_db(design: Design, freqs) -> np.ndarray:
    """The dB the front of a top does to the woofer in it: nothing at all when the top stands on
    the floor, the shelf of `baffle_shelf` when it stands free, and the edges of that front the
    way they are really shaped for a top that stands free with its edges asked for by name."""
    d = clamp(design)
    f = np.maximum(np.asarray(freqs, dtype=float), 0.1)
    if d.space == "edges":
        return speaker_baffle.model_db(speaker_baffle.for_top(d), f, sb.R_MIC)
    if d.free_space:
        return 20.0 * np.log10(np.maximum(np.abs(baffle_shelf(d, f)), 1e-12))
    return np.zeros(f.shape, dtype=float)


def baffle_loss(design: Design, freqs) -> np.ndarray:
    """What `woofer_pressure` multiplies the pressure of the half space by: the shelf of
    `baffle_shelf` with the phase that belongs to it, or the wave of the model of the edges of the
    front, which carries along the delay of the part that goes the longer way round the cabinet."""
    d = clamp(design)
    f = np.maximum(np.asarray(freqs, dtype=float), 0.1)
    if d.space == "edges":
        return speaker_baffle.model_complex(speaker_baffle.for_top(d), f, sb.R_MIC)
    return baffle_shelf(d, f) if d.free_space else np.ones(f.shape, dtype=complex)


def front_step(design: Design) -> float:
    """Hz, where the front of this top stops holding the sound in front of it: the 3 dB of the
    model of its edges for a top that stands free with those edges asked for by name, and the
    rule of `baffle_step` for every other top and when the model finds no step in the band."""
    d = clamp(design)
    if d.space != "edges":
        return baffle_step(d)
    step = speaker_baffle.model_step(speaker_baffle.for_top(d), sb.R_MIC)
    return step if step > 0.0 else baffle_step(d)


def bsc_db(design: Design) -> float:
    """dB the baffle step network takes off above the step of the front.

    The arm in front of the low pass is a divider of the resistance of the woofer, so this is the
    number that sizes the resistor across its coil.  For a top whose front is only a width and a
    height that is the 6 dB of `BSC_DB`; for one whose edges are asked for by name it is what the
    model of those edges says the front really takes, which is what the network has to undo.
    """
    d = clamp(design)
    if d.space != "edges":
        return BSC_DB
    loss = speaker_baffle.model_loss_db(speaker_baffle.for_top(d), sb.R_MIC)
    return loss if loss > 0.0 else BSC_DB


def woofer_pressure(design: Design, freqs) -> np.ndarray:
    """Pa (complex) at one metre of one volt at the terminals of the woofer in its box.

    The model of part 1 is linear in the drive and drives the cone from a VOLTAGE: its 1 W is
    the voltage `sqrt(re_amp)` at the terminals of the group (1 W into the resistance the
    amplifier sees), and the motor's own electrical damping is already in its loop. So one
    volt is `loop_currents` at 1 W divided by `sqrt(re_amp)`, at every frequency; the
    impedance of the woofer does not come in here a second time - it is the load of the
    crossover, which sets the voltage that reaches these terminals. The pressure of that volume
    velocity is the formula of `speaker_box.pressure_spl`, here without the absolute sign so
    that the two branches can be added as waves and not as levels.

    A loaded FRD of the woofer replaces all of this: its dB are the level at one metre of 2.83 V,
    one watt into eight ohm, and what that microphone heard is the box, the front of the cabinet
    and the resonance of the cone together - so the curve is the answer and nothing of the model
    is added to it.
    """
    d = clamp(design)
    f = np.maximum(np.asarray(freqs, dtype=float), 0.1)
    if d.woofer_frd:
        h, _mask = sm.complex_of(d.woofer_frd, f)
        return P_REF * h / SENS_VOLTS
    bd = box_design(d)
    e = sb.elements(bd)
    _ud, _up, u0, _zb = sb.loop_currents(bd, f, 1.0, filtered=False)
    u = u0 / math.sqrt(max(e["re_amp"], 1e-3))
    # on the floor the floor holds the sound in front at every frequency; standing free the
    # front only does so above the baffle step, and below it the woofer loses its 6 dB - or what
    # the edges of that front really take, once the shape of those edges is asked for by name
    area = 2.0 * math.pi * sb.R_MIC
    p = 2j * math.pi * f * d.rho * u / area
    return p * baffle_loss(d, f)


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

    A loaded FRD of the horn driver replaces all of this, as it does for the woofer: the
    microphone that heard the driver on its horn heard the flare, the diaphragm and the depth it
    stood at, so nothing is added - which is why a driver measured outside the cabinet has to be
    measured at the depth it will play from.
    """
    d = clamp(design)
    f = np.maximum(np.asarray(freqs, dtype=float), 0.1)
    if d.cd_frd:
        h, _mask = sm.complex_of(d.cd_frd, f)
        return P_REF * h / SENS_VOLTS
    out = (P_REF * 10.0 ** (max(d.cd.sens, 0.0) / 20.0) / math.sqrt(max(d.cd.re, 1.0))
           * qsec("hp", d.cd.fs, f, Q_CD) * qsec("lp", d.cd.f_top, f, Q_CD))
    wg = waveguide(d)
    z = np.sqrt(np.maximum(np.real(waveguide_load(wg, f, d.c, d.rho)), 1e-12)
                * wg["throat_area"] / (d.rho * d.c))
    lo, hi = d.fx_used, min(d.cd.f_top if d.cd.f_top > 0 else FREQ_TOP, FREQ_TOP)
    inside = (f >= lo) & (f <= hi)
    if np.any(inside):
        med = float(np.median(z[inside]))
        if med > 0:
            z = z / med
    return out * z * np.exp(-2j * math.pi * f * d.cd_offset / (1000.0 * d.c))


def cd_impedance(design: Design, f, w=None) -> np.ndarray:
    """ohm (complex) the horn driver presents to the high pass at these frequencies.

    The coil of a diaphragm is a wire on a former and nothing more, so `re` and `le` of the
    datasheet describe it well - until a ZMA of the real driver says otherwise. Then the
    measurement is the load, and that is the whole point of loading one: the resonance of the
    diaphragm and the bite the horn takes on the coil are exactly what a crossover has to be
    solved against, and neither is in two numbers of a datasheet.
    """
    d = clamp(design)
    f = np.maximum(np.asarray(f, dtype=float), 0.1)
    if d.cd_zma:
        z, _mask = sm.complex_of(d.cd_zma, f)
        return z
    if w is None:
        w = 2.0 * math.pi * f
    return max(1.0, d.cd.re) + 1j * w * d.cd.le * 1e-3


def _loads(design: Design, f, w, pad: dict, zo: dict, real: bool = True) -> tuple:
    """The two loads the branches of the crossover are solved against: the impedance of the
    woofer in its box, with the Zobel across it, and that of the horn driver with its own
    inductance, with the resistor of the L-pad across it. `pad` and `zo` are those of `parts`;
    with the ideal parts the pad is the ideal one and with the real ones the resistor that is
    bought. A ZMA that was loaded is the impedance of its driver, box or horn included."""
    d = clamp(design)
    if d.woofer_zma:
        load_w, _mask = sm.complex_of(d.woofer_zma, f)
    else:
        bd = box_design(d)
        _ud, _up, _u0, zb = sb.loop_currents(bd, f, 1.0, filtered=False)
        load_w = sb.impedance(sb.elements(bd), bd, f, zb)
    if zo["uf"] > 0:
        zp = zo["ohm"] - 1j / (w * zo["uf"] * 1e-6)
        load_w = 1.0 / (1.0 / load_w + 1.0 / zp)
    load_c = cd_impedance(d, f, w)
    if pad["db"] > 0:
        load_c = 1.0 / (1.0 / load_c + 1.0 / (pad["parallel_real"] if real
                                             else pad["parallel"]))
    return load_w, load_c


def network(freqs, design: Design, real: bool = True) -> dict:
    """The two branches solved as the network they are, at these frequencies.

    `h_lp` and `h_hp` are the complex voltage that reaches the woofer and the horn driver of
    one volt at the input, with the subsonic filter in front of both; `impedance` is what the
    amplifier drives. The Zobel hangs across the woofer and so is part of the load of the low
    pass; the resistor the pad puts across the horn driver is the load of the high pass, so
    the transfer of that branch ends in front of the driver itself and not in front of the pad.
    With the real parts on, the resistance of every coil and capacitor is part of the ladder.
    """
    d = clamp(design)
    f = np.maximum(np.asarray(freqs, dtype=float), 0.1)
    w = 2.0 * math.pi * f
    p = parts(d)
    load_w, load_c = _loads(d, f, w, p["pad"], p["zobel"], real)
    h_lp, z_lp = ladder(p["lp_real" if real else "lp"], load_w, w,
                        p["lp_real_loss" if real else "lp_loss"])
    h_hp, z_hp = ladder(p["hp_real" if real else "hp"], load_c, w,
                        p["hp_real_loss" if real else "hp_loss"])
    pre = prefilter(f, d)
    return {"freqs": f, "h_lp": pre * h_lp, "h_hp": pre * h_hp,
            "impedance": 1.0 / (1.0 / z_lp + 1.0 / z_hp), "z_lp": z_lp, "z_hp": z_hp}


def _branch_currents(elems, load, w, vin, loss=None) -> list:
    """What every element of one branch carries: the current through it and the voltage across
    it, at every frequency.

    The same chain of two-ports as `ladder`, walked the other way: the current that leaves the
    amplifier is the drive over the input impedance, a series element carries all of that and
    drops `I z` of the voltage, and an element in parallel takes `V / z` of the current and
    leaves the voltage of its node where it was. With that the ladder holds no secret: what
    every part burns follows from its own resistance.
    """
    _h, z = ladder(elems, load, w, loss)
    vin = np.asarray(vin, dtype=complex)
    i = vin / z
    v = vin + 0.0j
    out = []
    for k, (pos, kind, value) in enumerate(elems):
        e = _impedance(kind, value, w, 0.0 if loss is None else loss[k])
        if pos == "s":
            drop = i * e
            out.append({"kind": kind, "pos": pos, "index": k, "value": value,
                        "amps": i, "volts": drop})
            v = v - drop
        else:
            out.append({"kind": kind, "pos": pos, "index": k, "value": value,
                        "amps": v / e, "volts": v})
            i = i - v / e
    return out


def _worst(amps, volts, ohm: float, crest: float, freqs, by: str = "watts") -> dict:
    """The frequency at which a part is worst off and what it carries there: its current, the
    voltage over its own terminals, what it burns, and the peak voltage the crest factor puts
    over the RMS of a capacitor - which is what a capacitor is rated for, while a resistor only
    cares about the RMS. `by` says which of the two searches the band for.
    """
    amps, volts = np.abs(amps), np.abs(volts)
    watts = amps * amps * ohm if ohm > 0 else np.zeros(volts.shape)
    k = int(np.argmax(volts if by == "volts" else (watts if ohm > 0 else amps)))
    return {"freq": float(freqs[k]), "amps": float(amps[k]), "volts": float(volts[k]),
            "watts": float(watts[k]), "peak": float(volts[k]) * crest}


def pink_volts(power: float, ohm: float) -> float:
    """The RMS volts of the pink spectrum of an amplifier of `power` watt into `ohm` ohm.

    Pink noise is noise with the same power in every octave, so over the band of a top -
    `PINK_LO` to `PINK_TOP`, about nine octaves - every octave carries `P / n` of the power of
    the amplifier and stands `sqrt(P R / n)` volts across the load. That is one voltage for the
    whole band, which is what makes pink the spectrum a crossover is rated with: what is left is
    to find, of every part, the frequency in that band where it is worst off.
    """
    n = max(1.0, math.log2(PINK_TOP / PINK_LO))
    return math.sqrt(max(0.0, power) * max(0.1, ohm) / n)


def part_power(design: Design, freqs=None) -> dict:
    """What every part of the crossover carries when the amplifier does its worst.

    The two branches hang side by side on the same terminals, so what stands there is one
    voltage for both: the pink spectrum of an amplifier of the power of the design, on the
    nominal impedance the top presents (`pink_volts`). With that every current and every voltage
    of the network follows - `_branch_currents` walks the ladder and `_worst` keeps, of every
    part, the frequency of the band where it is worst off - and the subsonic filter is left out
    on purpose, because a coil is bought for the octave that drives it hardest and not for the
    one the filter saves it in. The crest factor of the design turns the RMS voltage of a
    capacitor into its peak, which is what a capacitor is rated for.

    `lp` and `hp` are the elements of the two ladders, in their order, with the `index` they have
    in `parts`; `pad_s` and `pad_p` are the two resistors of the L-pad, `zobel_r` and `zobel_c`
    the pair across the woofer, and every one of them says `amps`, `volts`, `watts` and `peak`.
    `pad_s` and `pad_p` are what the two resistors burn here, which is a small part of the
    wattage `pad_of` puts in front of the pad because the flank of the high pass keeps the bass
    out of them; `pad_watts` is where the dialog and the shop list decide which of the two a
    resistor is bought for.
    """
    d = clamp(design)
    p = parts(d)
    f = np.maximum(np.asarray(frequencies(97) if freqs is None else freqs, dtype=float), 0.1)
    w = 2.0 * math.pi * f
    crest = 10.0 ** (min(CREST_MAX, max(CREST_MIN, _kept(d.crest, CREST_DEFAULT))) / 20.0)
    pw = max(0.0, d.power_used)
    out = {"freqs": f, "power": pw, "lp": [], "hp": [], "pad_s": {}, "pad_p": {},
           "zobel_r": {}, "zobel_c": {}}
    if pw <= 0.0:
        return out
    load_w, load_c = _loads(d, f, w, p["pad"], p["zobel"])
    branches = (("lp", "lp_real", load_w, p["lp_real_loss"]),
                ("hp", "hp_real", load_c, p["hp_real_loss"]))
    solved = {b: ladder(p[k], l, w, ls) for b, k, l, ls in branches}
    zin = 1.0 / (1.0 / solved["lp"][1] + 1.0 / solved["hp"][1])
    vin = pink_volts(pw, nominal(float(np.min(np.abs(zin)))))
    ends = {b: solved[b][0] * vin for b in solved}
    for b, k, l, ls in branches:
        for row in _branch_currents(p[k], l, w, vin, ls):
            kind, loss = row["kind"], ls[row["index"]]
            if kind == "LR":
                # the current an arm of the baffle step network takes divides over its coil and
                # its resistor: what the wire of the coil burns is what runs through the coil
                amps = (row["volts"] / (loss + 1j * w * row["value"][0])
                        if loss > 0.0 else np.zeros(w.shape, dtype=complex))
                ohm = loss
            else:
                amps = row["amps"]
                ohm = row["value"] if kind == "R" else loss
            got = _worst(amps, row["volts"], ohm, crest, f,
                         by="volts" if kind == "C" else "watts")
            got.update({"kind": row["kind"], "pos": row["pos"], "index": row["index"]})
            out[b].append(got)
    pad = p["pad"]
    if pad["db"] > 0:
        # the current through the pad is the current of the horn branch, which the walk above
        # already left standing in front of the driver
        series = [r for r in out["hp"] if r["kind"] == "R"]
        if series:
            out["pad_s"] = dict(series[-1])
        v = ends["hp"]
        out["pad_p"] = _worst(v / pad["parallel_real"], v, pad["parallel_real"], crest, f)
    zo = p["zobel"]
    if zo["uf"] > 0:
        i = ends["lp"] / (zo["ohm"] - 1j / (w * zo["uf"] * 1e-6))
        out["zobel_r"] = _worst(i, i * zo["ohm"], zo["ohm"], crest, f)
        out["zobel_c"] = _worst(i, i / (w * zo["uf"] * 1e-6), esr(d.cap_type), crest, f,
                                by="volts")
    return out


def _spl(p, distance: float = 1.0):
    """dB SPL at `distance` metres of a complex pressure in pascal at one metre.

    The two branches are worked out at one metre, where a datasheet quotes its sensitivity;
    the listening distance of the design is applied here, once for both together.
    """
    return 20.0 * np.log10(np.maximum(np.abs(p) / max(0.01, float(distance)), 1e-30) / P_REF)


def plateau(freqs, spl, design: Design) -> float:
    """dB SPL, the level of the middle of a curve: what the datasheet would quote."""
    f, y = np.asarray(freqs, dtype=float), np.asarray(spl, dtype=float)
    if y.size == 0:
        return 0.0
    inside = (f >= PAD_LO) & (f <= PAD_TOP)
    return float(np.median(y[inside])) if np.any(inside) else float(np.median(y))


def woofer_excursion(design: Design, freqs) -> np.ndarray:
    """mm (peak) the cone of the woofer makes at one watt at its own terminals.

    The low-pass of part 1 is switched off in `box_design`, because the crossover of the top
    *is* the filter of the woofer; this is therefore the bare curve of the cone, which
    `response` takes down with the transfer of the low-pass branch. One watt of the model of
    part 1 is `sqrt(re_amp)` volts at the terminals, so the curve is what a branch voltage of
    the crossover scales with.
    """
    bd = box_design(clamp(design))
    e = sb.elements(bd)
    f = np.maximum(np.asarray(freqs, dtype=float), 0.1)
    ud = sb.loop_currents(bd, f, 1.0, filtered=False)[0]
    return math.sqrt(2.0) * np.abs(ud) / (2.0 * math.pi * f * max(e["sd"], 1e-9)) * 1000.0


def _max_spl(design: Design, freqs, spl, net, volts) -> dict:
    """The dB SPL this top reaches, and which of its two drivers holds it down where.

    A top is driven by a VOLTAGE, so every limit is judged with what the branch that serves it
    gets of that voltage: the cone and the coil of the woofer follow the low-pass, the coil of
    the horn driver follows the high-pass with its pad. The watt of a datasheet is the watt in
    the DC resistance, so `u` volts at a driver is `u squared / re` watt, and an excursion
    follows the voltage itself. Along with the keys of `speaker_box.spl_ceiling` this gives
    `max_spl_v`, the volts at the input that reach the ceiling: the number that says how much
    amplifier a top wants. Without a volt at all there is nothing to scale, so the ceiling is
    worked out at one volt and keeps the level the design has.
    """
    d = clamp(design)
    bd = box_design(d)
    e = sb.elements(bd)
    v = max(_num(volts, tr("Voltage")), 1e-9)
    uw = np.abs(net["h_lp"]) * v                           # volts at the woofer
    uc = np.abs(net["h_hp"]) * v                           # volts at the horn driver
    re_w = max(e["re_amp"], 1e-3)
    pw_rated = max(0.0, _num(d.cd.power, tr("Power")))
    limits = []
    xmax = max(0.0, _num(d.driver.xmax, tr("Xmax")))
    if xmax > 0:
        limits.append(("excursion", woofer_excursion(d, freqs) * uw / math.sqrt(re_w),
                       xmax, 1.0))
    rated = sb.power_ceiling(bd)
    if rated > 0:
        limits.append(("woofer", uw ** 2 / re_w, rated, 2.0))
    if pw_rated > 0:
        limits.append(("cd", uc ** 2 / max(d.cd.re, 1.0), pw_rated, 2.0))
    out = sb.spl_ceiling(freqs, spl, limits)
    out["max_spl_v"] = v * np.sqrt(out["max_spl_gain"])
    return out


def response(design: Design, freqs=None, volts: float = SENS_VOLTS) -> dict:
    """The curves of the finished top, as arrays over `freqs`.

    `spl` is the dB SPL at the listening distance of the design of the two branches together,
    driven by `volts` volts, and
    `spl_ideal` the same with the components of the drawing instead of the ones of the shop;
    `woofer` and `cd` are the branches on their own, so the dialog can show where the sum comes
    from. `impedance` is the load of the amplifier and `dip` how much the level near the
    crossover falls under the level of the rest of the band - the number that says whether the
    polarity of LR2 and the offset of the horn driver are right. An LR2 plays its horn branch
    in reverse, which is the only difference between the two orders at the listening position.

    Along with these the dict carries how loud the top gets: `max_spl` is the dB SPL at which
    the first limit is reached - the cone of the woofer at Xmax or either coil at its rating -
    `max_spl_v` the volts at the input that do it, `max_spl_limit` which of the limits rules at
    every frequency and `max_spl_text` the sentence of it; `phase_deg` is the phase of the two
    branches together and `delay_ms` the group delay they give. `baffle_db` is what the front of
    the top does to its woofer on its own: nothing on the floor, the shelf of `baffle_shelf`
    standing free, and the edges of the front itself for a top that stands free with them modelled.
    `measured_woofer` and `measured_cd` are the loaded measurements of the two drivers as they were
    written, so that the dialog can draw the file next to the branch it rules; without a
    measurement they are NaN everywhere.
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
        out[real] = {"woofer": _spl(lo, d.distance_used), "cd": _spl(hi, d.distance_used),
                     "spl": _spl(lo + hi, d.distance_used)}
    net = network(f, d, True)
    hi = pc * net["h_hp"] * v
    summed = pw * net["h_lp"] * v - hi if d.order == "LR2" else pw * net["h_lp"] * v + hi
    z = net["impedance"]
    z_min = float(np.min(np.abs(z))) if z.size else 0.0
    near = (f >= d.fx_used / 2.0) & (f <= 2.0 * d.fx_used)
    dip = 0.0
    if np.any(near):
        dip = plateau(f, out[True]["spl"], d) - float(np.min(out[True]["spl"][near]))
    r = {"freqs": f, "spl": out[True]["spl"], "spl_ideal": out[False]["spl"],
         "woofer": out[True]["woofer"], "cd": out[True]["cd"], "impedance": z,
         "z_min": z_min, "z_nominal": nominal(z_min), "volts": v, "dip": max(0.0, dip),
         # the datasheet quotes one metre, so the sensitivity stays there whatever the
         # distance of the curves is; the level of the top itself follows the distance
         "sensitivity": plateau(f, out[True]["spl"], d)
         + 20.0 * math.log10(max(0.01, d.distance_used)), "pad_db": pad_db(d),
         "pad_need": pad_need(d), "fx": d.fx_used, "order": d.order,
         "cutoff": waveguide_cutoff(d), "baffle_db": baffle_db(d, f),
         "measured_woofer": _measured_curve(d.woofer_frd, f),
         "measured_cd": _measured_curve(d.cd_frd, f)}
    r.update(_max_spl(d, f, out[True]["spl"], net, v))
    r["phase_deg"], r["delay_ms"] = sb.phase_delay(summed, f)
    return r


def _measured_curve(curve: dict, freqs) -> np.ndarray:
    """dB SPL 2.83 V / 1 m of a loaded measurement, as it was written, NaN outside its band.

    The dialog draws this beside the branch it came from, which is how a user sees that the curve
    of the cabinet really is the curve of the file; outside the band that was measured there is no
    line at all, because there is nothing there to show.
    """
    f = np.maximum(np.asarray(freqs, dtype=float), 0.1)
    if not curve:
        return np.full(f.shape, np.nan)
    h, mask = sm.complex_of(curve, f)
    db = 20.0 * np.log10(np.maximum(np.abs(h), 1e-30))
    return np.where(mask, db, np.nan)


def export_curves(design: Design, volts: float = SENS_VOLTS, freqs=None) -> dict:
    """The curves of this top as a loudspeaker program takes them, to be written as FRD and ZMA.

    `spl` is the top itself on axis, `woofer` and `cd` are its two branches and `impedance` is the
    load the amplifier sees; every one of them is a level and the phase that belongs to it, over
    the same frequencies, so that a program that equalises on these curves sees a minimum-phase
    system and not a pile of magnitudes. The level is that of `volts` volts at the listening
    distance of the design - the very curves the dialog shows, which is what the user measured
    when they held the microphone there - and the phase is unwrapped, so that it can be plotted.
    """
    d = clamp(design)
    f = frequencies() if freqs is None else np.maximum(np.asarray(freqs, dtype=float), 0.1)
    v = SENS_VOLTS if volts is None else max(0.0, _num(volts, tr("Voltage")))
    net = network(f, d, True)
    pw, pc = woofer_pressure(d, f), cd_pressure(d, f)
    lo, hi = pw * net["h_lp"] * v, pc * net["h_hp"] * v
    if d.order == "LR2":
        hi = -hi
    out = {"freqs": f, "volts": v, "distance": max(0.01, d.distance_used)}
    for key, p in (("spl", lo + hi), ("woofer", lo), ("cd", hi)):
        out[key] = {"db": _spl(p, out["distance"]),
                    "phase_deg": np.degrees(np.unwrap(np.angle(p)))}
    z = net["impedance"]
    out["impedance"] = {"ohm": np.abs(z), "phase_deg": np.degrees(np.unwrap(np.angle(z)))}
    return out


def warnings(design: Design) -> list:
    """What is wrong with this top, as sentences for the dialog."""
    d = clamp(design)
    r = response(d)
    out = [holes_note(d.driver)] if holes_note(d.driver) else []
    cab = cabinet(d)
    if cab["port"] is not None and cab["port_layout"] == "refused":
        # the woofer box of a top can be refused its port like any box: say so, and what fits
        out.append(sb._port_advice(cab["design"], cab["port"], cab))
    air = cab["air"]
    extra = float(air["depth_extra"])
    margin = (1.0 + VOLUME_DEPTH) * float(air["target"])
    if (extra > 1e-9 and float(air["target"]) > 0.0 and float(air["net"]) > margin
            and float(air["net"]) - extra <= margin):
        out.append(tr("The box is {v} litres bigger than the alignment asked for, because "
                      "the waveguide needs that depth to fit inside it.").format(
                          v=round(float(air["net"]) - float(air["target"]), 1)))
    if d.cd.f_min > 0 and d.fx_used < d.cd.f_min:
        out.append(tr("The crossover is at {f} Hz while the horn driver is not made to play "
                      "below {min} Hz; the resonance of its diaphragm will be heard.").format(
                          f=round(d.fx_used), min=round(d.cd.f_min)))
    raw_roll = float(getattr(design, "wg_roll", 0.0) or 0.0)
    if math.isfinite(raw_roll) and raw_roll > WG_ROLL_MAX:
        out.append(tr("The mouth roll is {v} mm, more than the {max} mm Volura can build; the "
                      "waveguide is made with {max} mm.").format(
                          v=round(raw_roll), max=round(WG_ROLL_MAX)))
    if math.isfinite(raw_roll) and 0.0 < raw_roll > _printed_length(d)[0]:
        out.append(tr("The mouth roll is {v} mm on a waveguide of {l} mm; that roll is made as "
                      "long as the waveguide itself.").format(
                          v=round(raw_roll), l=round(_printed_length(d)[0])))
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
    pad = parts(d)["pad"]
    series, _parallel = pad_watts(d)
    if pad["db"] > 0 and not rating(series):
        out.append(tr("The series resistor of the pad burns {v} W at full power, more than "
                      "the biggest rating that is wound; take the level off in the "
                      "amplifier instead.").format(v=round(series / POWER_MARGIN)))
    rows = elements(d)
    peak = max((float(row["volts"]) for row in rows), default=0.0)
    cap_max = CAP_VOLTAGES.get(d.cap_type, CAP_VOLTAGES["film"])
    if peak > cap_max:
        out.append(tr("The voltage over a capacitor of this crossover peaks at {v} V, above the "
                      "{max} V a capacitor of this kind is made for; two of them in series in "
                      "that branch divide it.").format(v=round(peak), max=round(cap_max)))
    hot = max((float(row["watts"]) for row in rows if row["what"] == WHAT_LABELS["L"]),
              default=0.0)
    if hot > POWER_RATINGS[-1]:
        out.append(tr("The wire of a coil burns {v} W, more than the biggest rating that is "
                      "wound; a thicker wire keeps that coil cool.").format(v=round(hot)))
    if d.lossy:
        p = parts(d)
        dcr = sum(l for (pos, kind, _v), l in zip(p["lp_real"], p["lp_real_loss"])
                  if pos == "s" and kind in ("L", "LR"))
        re = p["woofer_ohm"]
        if dcr > 0.0 and re > 0.0:
            lost = 20.0 * math.log10(re / (re + dcr))
            if lost < -COIL_LOSS_WARN:
                out.append(tr("The wire of the coils in front of the woofer measures {d} ohm, "
                              "which takes {v} dB off it; a thicker wire or a core of ferrite "
                              "gives that level back.").format(d=round(dcr, 2),
                                                               v=round(-lost, 1)))
    return out


def measured_word(field: str) -> str:
    """The word for one measured curve, as the summary and the dialog name it."""
    return MEASURED_WORDS.get(str(field), str(field))


def measured_note(design: Design) -> str:
    """Which measurements this top works with instead of its models, or `""` when it has none.

    The row is short on purpose: the dialog has the names of the files next to the fields the
    curves were loaded from, and what matters here is that a level or a load of the datasheet was
    not used.
    """
    d = clamp(design)
    return ", ".join(measured_word(field) for field in MEASURED_FIELDS if getattr(d, field))


def summary(design: Design) -> list:
    """The top as rows for the dialog: (name, value), both ready to show."""
    d = clamp(design)
    r, wg = response(d), waveguide(d)
    band = sb.bandwidth(box_design(d))
    rows = [(tr("Woofer"), f"{d.driver.brand} {d.driver.name}".strip() or tr("unknown")),
            (tr("Drivers"), str(d.count)),
            (tr("Horn driver"), d.cd.label or tr("unknown")),
            (tr("Coverage"), tr("{h:g} x {v:g} degrees").format(h=d.th_h, v=d.th_v)),
            (tr("Waveguide"),
             (tr("{w} x {h} mm mouth, {l} mm long, rolled {r} mm") if d.wg_roll > 0.0 else
              tr("{w} x {h} mm mouth, {l} mm long")).format(
                  w=round(wg["mouth_w"]), h=round(wg["mouth_h"]), l=round(wg["L"]),
                  r=round(d.wg_roll, 1))),
            ]
    rows.extend([
            (tr("Pattern frequency"), tr("{f} Hz").format(f=round(d.f_ctrl_used))),
            (tr("Cutoff"), tr("{f} Hz").format(f=round(r["cutoff"]))),
            (tr("Crossover"), tr("{f} Hz, {order}").format(
                f=round(r["fx"]), order=str(ORDER_LABELS[d.order])) + optimized_note(d)),
            (tr("Attenuation"), tr("{v} dB").format(v=round(r["pad_db"], 1))),
            (tr("Low end -3 dB"), tr("{f} Hz").format(f=round(band["f3"], 1))),
            (tr("Sensitivity"), tr("{v} dB SPL {volts} V / 1 m").format(
                v=round(r["sensitivity"], 1), volts=f"{r['volts']:g}")),
            (tr("Impedance"), tr("{nom} ohm nominal, {min} ohm minimum").format(
                nom=round(r["z_nominal"]), min=round(r["z_min"], 1)))])
    measured = measured_note(d)
    if measured:
        rows.append((tr("Measured"), measured))
    step = tr("{f} Hz").format(f=round(front_step(d)))
    if d.space == "edges":
        step += " " + (tr("- the edges of the front do it, and the network keeps the level")
                       if d.bsc else tr("- the edges of the front do it, as that front is shaped"))
    elif d.free_space:
        step += " " + (tr("- standing free, the network keeps the level") if d.bsc else
                       tr("- standing free, the woofer is 6 dB softer below it"))
    rows.append((tr("Baffle step"), step))
    if d.edge != "square":
        rows.append((tr("Front edges"), tr("{kind}, {r} mm").format(
            kind=str(EDGE_LABELS[d.edge]), r=round(d.edge_r))))
    # the woofer of a top plays up to the crossover, so the air between its walls rings in
    # its band: the back, the lid and one side are lined, the waveguide and the port are not
    cab = cabinet(d)
    f0, axis = sb.box_modes(cab["inner"], d.c)[0]
    rows.append((tr("Lowest standing wave"), tr("{f} Hz over the {axis}").format(
        f=round(f0), axis=axis)))
    rows.append((tr("Damping"), tr("line the back, the lid and one side with {mm} mm of felt "
                                   "or foam, {a} m2; keep the port and the waveguide free")
                 .format(mm=round(sb.LINING_MM), a=f"{sb.lining_area(cab['inner']):.2f}")))
    return rows
