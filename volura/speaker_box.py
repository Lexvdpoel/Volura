"""Loudspeaker cabinets: the lumped model, the alignments, the ports and the panels.

No Qt in this file. It gives the acoustics of a bass or subwoofer cabinet built from the
Thiele-Small data of the driver, the alignments that pick the volume and the tuning, the
sizes of the port and the panels of the cabinet, so all of it can be tested on its own and
reused in the dialog, the 3D model and the worksheet.

**The model** is one lumped circuit for both a sealed and a vented box, in the acoustic
domain (volume velocity instead of cone velocity, pressure instead of force). Sources:
S. Small, "Vented-Box Loudspeaker Systems", parts 1-4, JAES 21 (1973), and W. M. Leach,
"Introduction to Electroacoustics". From the driver (one driver, SI units)::

    Cms = Vas / (rho c^2 Sd^2)      Mms = 1 / ((2 pi fs)^2 Cms)
    Rms = 2 pi fs Mms / Qms         Bl  = sqrt(2 pi fs Mms Re / Qes)

`n` identical drivers in one cabinet act as one driver with `Sd` and `Vas` times `n` and
the same `fs` and Q's; the amplifier sees `Re / n` (parallel) or `Re * n` (series) and the
power is shared over the `n` drivers, so the current per driver is `sqrt(P / (n Re))` for
both wirings. In the acoustic domain that gives `Mas = Mms / Sd^2`, `Cas = Cms Sd^2`,
`Ras = Rms / Sd^2` for the driver and `Rae = Bl^2 / (Re Sd^2)` for the damping of the
motor, each of them divided by `n` for the group except `Cas`, which is multiplied by `n`
(the compliances are in parallel). The source pressure of the loop is

    pg = Bl sqrt(P / (n Re)) / Sd = e Bl / (Re Sd)      with e = sqrt(P Re_amp)

which is the same for the two wirings, as it must be when the power is shared. `Le` is
neglected below 200 Hz for the sound, but it is in the impedance curve.

The cabinet is the acoustic compliance `Cab = Vb / (rho c^2)` with the leakage `Ral =
Ql / (2 pi fb Cab)` in parallel (Ql 7 vented, 20 sealed), and for a vented box the port
`Map = rho Leff / Ap` with a small `Rap` (Qp 50). With `Zb` the parallel combination of
those three (without the port branch for a sealed box) the loop is

    Ud = pg / (Ras + Rae + j w Mas + 1 / (j w Cas) + Zb)        (cone, into the box)
    pb = Ud Zb                                                  (pressure in the box)
    Up = pb / (j w Map + Rap)                                   (out of the port)
    U0 = Ud - Up                                        (what sounds: they cancel above fb)

The pressure at 1 m is `w rho |U0| / (2 pi r)` for a cabinet standing on the floor (half
space), or `/ (4 pi r)` in free space; `SPL = 20 log10(|p| / 20e-6)`. The cone excursion is
`|Ud| / (w Sd)` and the port velocity `sqrt(2) |Up| / Ap`, both peaks for an RMS voltage;
the electrical impedance is `Re_amp + j w Le_amp + Bl^2 / (Sd^2 Zac)` with `Zac` the total
acoustic impedance seen by one cone, the standard motional impedance.

A sealed cabinet then is exactly the second-order high-pass with `fc = fs Qtc / qts` and
`Qtc`, and a vented one with Ql huge is Small's fourth-order polynomial; both are tests.

**The alignments** are the classic ones: a target Qtc for a sealed box, and for a vented
box a flat alignment that searches the volume and the tuning for the lowest f3 with the
passband within +-0.5 dB (started from the Keele-Hoge aligned alignment, `Vb = 15 Vas
qts^2.87`, `fb = 0.42 fs qts^-0.9`), a compact one where the user fixes the volume, the
tables of the named designs of Thiele, Small, Keele, Bullock and Riisbo (`VENTED_TABLES`
and `QL_QC`), and a manual one.

**The ports** are sized with Helmholtz' `Leff = c^2 Ap / ((2 pi fb)^2 Vb)` and the end
correction of their mouth; see `PORT_KINDS` for the three shapes a wooden cabinet allows.

**The panels** are butt-jointed: the bottom and the lid own the whole footprint of the box,
the sides run between them and the baffle and the back between all four, so the outside is
exactly the size `cabinet` asked for and every panel is a rectangle out of one board.
`joints="fingers"` gives the finger-jointed panels of `boxgen` instead, which is what a
thin sheet wants. A slot port runs along the bottom or along one side and has its mouth in
the baffle, held open by a shelf panel; a corner port gets four diagonal panels.
`cabinet` sizes the box so that the net air volume is what the alignment asked for after
the driver, the port and the bracing have taken their room, `design_panels` gives the
panels with the holes for the 3D model and the worksheet, `cut_list` as rows for the saw
and `warnings` / `summary` the sentences for the dialog.

**What the amplifier gives** follows from the impedance and the source voltage the model
drives the box with, `e = sqrt(P Re_amp)`: the current `|e / Z|`, the real power
`e^2 Re(1 / Z)` and the apparent power `e^2 / |Z|`. How hard the load is on the amplifier is
its EPDR, the *equivalent peak dissipation resistance* of Keith Howard ("Ask the Amplifier",
Stereophile, 2006): the resistor that would heat a class-B output transistor to the same
peak as the real load does. A reactive load is harder than its modulus says, because the
current flows while a large part of the rail voltage still stands over the transistor; at
45 degrees of phase the EPDR is about a third of `|Z|`.

**The cone pushes back on the baffle** with `F = Xpeak (2 pi f)^2 Mms` per driver - the
inertia force of the moving mass at its peak acceleration - times the number of drivers,
with `Mms` the moving mass of one driver as `group` finds it. `cone_force` gives that force
and the peak acceleration `Xpeak (2 pi f)^2` of the cone over the band.

**The panels are plates.** A square panel of thickness `h`, simply supported all round, has
its first bending mode at `f11 = (pi / 2) sqrt(D / (rho h)) (1 / a^2 + 1 / b^2)` with the
stiffness `D = E h^3 / (12 (1 - nu^2))`, and a force `P` in its middle bends it
`0.0116 P b^2 / D` over the short side `b` (`panel_f11`, `panel_bend`). A brace cuts a tall
panel into shorter ones, which lifts the mode and stiffens the baffle; `brace_plan` takes the
span rule it always used as the minimum and adds braces until no panel rings inside the band
the cabinet plays and none bends under the cone more than `PANEL_BEND` of `Xmax`. The board -
birch multiplex or MDF - decides how far it can span; see `MATERIALS`.
"""
from __future__ import annotations

import math

import numpy as np
import manifold3d as mf

from . import (boxgen, speaker_air as sa, speaker_baffle, speaker_dsp as sdsp,
               speaker_modes as sm)
from .i18n import tr
from .speaker_drivers import Driver, holes_note
from .vector2d import Drawing, default_layer_names, polygon_area, VPath

RHO = 1.204          # kg/m3, air at 20 degrees
C_AIR = 343.0        # m/s
P_REF = 20e-6        # Pa, the reference of the dB SPL scale
R_MIC = 1.0          # m, the distance the sensitivity is quoted at

#: kg/m3 and m/s of ``speaker_air.DEFAULT``, which is the air of a room at 20 degrees: the
#: constants above are those numbers, so a design that says nothing about its air is
#: calculated with exactly what the model always used. What the user fills in under Air and
#: listening moves them; see `Design.air`.

#: m, the furthest listening distance the dialog asks for
DISTANCE_MAX = 200.0
#: ohm mm2 / m, the resistance of a copper conductor of one square millimetre per metre
COPPER = 0.0172
#: mm2, the cross-section of the loudspeaker cable the dialog assumes
CABLE_MM2 = 2.5

#: 1/K, how much the resistance of the wire of a voice coil grows per kelvin: copper as most
#: coils are wound, aluminium for the coils that are wound of it
ALPHA_CU, ALPHA_AL = 0.00393, 0.00403
#: K, how far above the surrounding air the coil gets at the datasheet (AES) power of the
#: driver: typical pro-audio coils reach some 200 °C at AES power, about 180 K above the box
RISE_RATED = 180.0
#: °C, above this the coil of a driver is driven beyond what its winding wire survives
COIL_MAX = 250.0

#: m/s, the peak port velocity above which the chuffing becomes audible
PORT_VMAX = 17.0
#: m/s, the same for a printed tube whose bore flares at both ends (`FLARE_GROW`): the noise
#: starts where the flow leaves a sharp end, and measurements of flared ports put a sensible
#: limit for their straight middle around 20 m/s (Salvatti, Devantier & Button, "Maximizing
#: performance from loudspeaker ports", AES 105th convention, paper 4855, and the measurements
#: discussed after it). Kept at the low end of what is reported, as PORT_VMAX is.
PORT_VMAX_FLARED = 20.0
#: the port wall of a printed tube, mm
PORT_WALL = 2.5
#: loss of the box by leakage (foam, the joints) and of the air in the port
QL_VENTED, QL_SEALED, QP = 7.0, 20.0, 50.0

#: Hz, the range of the graph: the lumped model is only good below about 200 Hz
FREQ_LO, FREQ_HI = 10.0, 1000.0
#: dB, how flat the passband of the "flat" alignment has to be
FLAT_RIPPLE = 0.5
#: how low the "flat" alignment has to go, as a multiple of fs (1 = the classic B4)
FLAT_TARGET = 1.0
#: the Qtc of the sealed box the dialog starts from and the flat alignment is compared to
QTC_FLAT = 0.707
#: the subsonic filter of a vented box: 24 dB/octave Butterworth at 0.8 fb
HIPASS_FACTOR, HIPASS_ORDER = 0.8, 4
#: Hz, the low-pass of a PA subwoofer and the range the dialog allows
LOWPASS_DEFAULT, LOWPASS_MIN, LOWPASS_MAX = 100.0, 40.0, 200.0
#: Hz, below the low-pass the pipe resonance of the port has to stay clear of
PIPE_FACTOR, PIPE_FLOOR = 3.0, 400.0

#: mm, the panel thickness the dialog offers and clamps to
THICKNESS, THICKNESS_MIN, THICKNESS_MAX = 18.0, 6.0, 40.0
#: mm of room behind the driver, and the margin around the frame on the baffle
DRIVER_CLEAR, BAFFLE_MARGIN = 50.0, 15.0
#: mm, the least room a port end keeps to the back wall
PORT_BACK = 50.0
#: mm, the deepest a baffle may stand behind the front edges of the cabinet for a grille
RECESS_MAX = 60.0
#: the room the free end of a duct keeps to the wall in front of it, as a part of its opening
#: (`port_clear`). The air leaves the end through the gap between the end and the wall, a
#: cylinder of the opening's circumference times the distance: at a quarter of the opening
#: that gap is as big as the port itself and a wall any closer chokes the flow and pulls the
#: tuning down. Twice that, half the opening, leaves the end free; the usual rule of thumb of
#: a whole diameter costs a big port a cabinet that is far deeper for no measurable gain.
PORT_CLEAR = 0.5

#: the board a cabinet is sawn from, with the Young's modulus `E` (Pa) and the density `rho`
#: (kg/m3) that decide how far a panel of it may span and how hard it is to bend; the same
#: board for the panels and for the bracing, which is how people build these boxes.
MATERIALS = {
    "birch": {"E": 9.0e9, "rho": 680.0},       # birch multiplex, the usual choice
    "mdf": {"E": 3.5e9, "rho": 750.0},         # MDF, heavier and much softer
}
MATERIAL_LABELS = {"birch": tr("birch multiplex"), "mdf": tr("MDF")}
#: the board the dialog starts from and every design falls back on
BRACE_MATERIAL = "birch"
#: Poisson's number of a wood fibre board, dimensionless; hardly matters for a panel and
#: the same for both boards, so it is not a field the user is asked for
PANEL_NU = 0.3
#: the least a panel may be allowed to bend under the force of the cone, as a part of the
#: one-way excursion Xmax of the driver: past that the baffle moves with the cone and the
#: box starts to sound
PANEL_BEND = 0.02
#: the factor of the middle deflection of a square panel that is supported all round under a
#: force `P` in its centre: `alpha P b^2 / D` over the shorter side `b` and the stiffness `D`,
#: with alpha about 0.0116 for a square that is simply supported (a baffle that is screwed to
#: its neighbours sits between that and the clamped value, so it is a safe guess)
PANEL_POINT = 0.0116

#: the cabinet kinds; part 2 adds the horn-loaded sub and part 3 the top
KINDS = {
    "sub": {"label": tr("Subwoofer (PA)"), "lowpass": LOWPASS_DEFAULT},
    "bass": {"label": tr("Bass / full range"), "lowpass": 0.0},
}
#: Hz, the band over which the flatness and the low end of an alignment are measured
BAND_LO, BAND_TOP = 12.0, 500.0
#: what the box of the cabinet is: a spring, a Helmoltz resonator or a passive radiator
BOX_TYPES = ("sealed", "vented", "passive")
#: what the cabinet stands in: on the floor, which radiates into a half space, in free air, or
#: standing free where the edges of its own front do the work of the step (`speaker_baffle`)
SPACES = ("floor", "free", "edges")
SPACE_LABELS = {"floor": tr("On the floor"), "free": tr("Free air"),
                "edges": tr("Free standing (cabinet edges)")}
#: how the drivers sit: none, or an isobaric pair with the second driver behind the first
#: (`front_to_back`) or with its cone facing the cone of the first (`face_to_face`)
ISOBARIC_KINDS = ("off", "face_to_face", "front_to_back")
ISOBARIC_LABELS = {"off": tr("Off"), "face_to_face": tr("Face to face"),
                   "front_to_back": tr("Front to back")}
#: how the volume and the tuning of a vented box are chosen
ALIGNMENTS = ("flat", "compact", "qb3", "sbb4", "c4", "ebs", "qc", "manual")
#: Qts of the fourth-order Butterworth alignment of Small, where the named designs of
#: the tables below all meet: there Vb = Vas / sqrt(2) and fb = fs.
QTS_B4 = 0.382683
#: the named vented designs and the range of Qts each is published for; outside that
#: range the nearest point of the table is used and `table_note` says so. The volume and
#: the tuning of every one of them come from a condition on the response of the box,
#: which `table_point` works out.
#: QB3: A. D. Thiele, "Vented loudspeaker systems without acoustic labyrinth", JAES 19
#: (1971) and H. Small, "Vented-box loudspeaker systems II", JAES 21 (1973): the droop
#: under the passband loses its two first terms, so the curve hangs a little but never
#: peaks. The design for a driver with a Qts below the Butterworth one: a small box,
#: tuned above fs.
#: SBB4: M. S. Keele, "Loudspeaker cabinet alignment for small vented enclosures", JAES
#: 22 (1974): the box is tuned to fs and the response falls apart into two identical
#: second-order sections with Q = 1 / (4 Qts); at Qts = 1 / (2 sqrt 2) those are the two
#: halves of a Linkwitz-Riley fourth-order, which is why the drivers that like this one
#: lie around that Qts.
#: C4: the same paper: the fourth-order Chebyshev whose passband ripples by equal
#: amounts above and below its plateau, with the ripple the Qts of the driver allows.
#: Only a driver above the Butterworth Qts can pay for that ripple, and the higher its
#: Qts, the bigger the ripple and the smaller and lower the box: no ripple at all at
#: 0.383, 0.8 dB and a box of 2.3 times Vas at 0.60.
#: EBS: J. Bullock, "Alignment charts for loudspeaker systems" (1984): for a driver with
#: a Qts near or above the Butterworth one, the box as big and the tuning as low as the
#: response can take without a peak. Of all of them this one comes lowest, and asks by
#: far the biggest box and the least power in return.
#: The papers count a box without leakage; here the alignments are used with the leakage
#: of a real cabinet (`QL_VENTED`), which costs a little ripple and no low end.
VENTED_TABLES = {
    "qb3": {"lo": 0.15, "hi": 0.383},
    "sbb4": {"lo": 0.20, "hi": 0.45},
    "c4": {"lo": 0.383, "hi": 0.60},
    "ebs": {"lo": 0.30, "hi": 0.60},
}
#: the Chebyshev of the C4 has no closed form in the Qts, so its points are kept here:
#: qts, alpha = Vas / Vb and h = fb / fs, worked out from the condition of an equal
#: ripple above and below the plateau, every 0.02 of Qts. Between the nodes `_c4_point`
#: interpolates, which stays within a thousandth of a dB of the right ripple.
C4_TABLE = (
    (0.3827, 1.4142, 1.0000),
    (0.4000, 1.2024, 0.9615),
    (0.4200, 1.0093, 0.9167),
    (0.4400, 0.8626, 0.8748),
    (0.4600, 0.7519, 0.8373),
    (0.4800, 0.6680, 0.8048),
    (0.5000, 0.6036, 0.7769),
    (0.5200, 0.5533, 0.7531),
    (0.5400, 0.5135, 0.7327),
    (0.5600, 0.4814, 0.7153),
    (0.5800, 0.4552, 0.7002),
    (0.6000, 0.4334, 0.6872),
)
#: dB, what the search of the EBS still calls "no peak"; the alignment itself has none,
#: but a cabinet leaks and a real curve is never exactly flat.
EBS_RIPPLE = 0.05
#: Ql L. S. Riisbo counted his quasi-Chebyshev alignment with ("Optimal loudspeaker
#: systems", JAES 40 (1992)). The ripple he allows is the FLAT_RIPPLE of the flat
#: alignment, so `align` searches QC with the same score, only at this leakage.
QL_QC = 15.0
#: the `kind` of a driver that is built to be driven by a horn and not by a box; a box gives it
#: no damping and no mouth, and `warnings` says what that does to the midrange
MIDBASS_KIND = "midbass"
#: the port shapes a wooden cabinet can be built from, with k: the end correction of the
#: mouths as a multiple of the equivalent radius r_eq = sqrt(Ap / pi) of one port.
#: round tube in a flange (the baffle) and free at the other end: 0.85 + 0.61;
#: a slot and a corner port have both mouths against a wall: 2 * 0.85.
#: (Pottel & Johnston, "Short correction to Helmholtz resonance frequency", JASA 2018,
#: and the tables of Ingard; the values are the usual ones in box design programs.)
PORT_KINDS = {
    "round": {"label": tr("Round tubes"), "k": 1.46, "count": (1, 4),
              "note": tr("flanged at the baffle (0.85) and free in the box (0.61)")},
    "slot": {"label": tr("Slot"), "k": 1.70, "count": (1, 1),
             "note": tr("one slot along the bottom or the side, both mouths at a wall "
                        "(2 x 0.85)")},
    "corners": {"label": tr("Corners"), "k": 1.70, "count": (4, 4),
                "note": tr("four triangular ports in the corners of the baffle, both "
                           "mouths at a wall (2 x 0.85)")},
}
#: Hz, the fallback tuning when a design has none yet (a fraction of fs)
FB_FALLBACK = 0.4
#: the mechanical Q of a passive radiator the dialog starts from: the suspension of a
#: radiator is a rubber or foam surround and its losses are low; Small measured Qms of some
#: 3 to 10 on the units he describes ("Passive-radiator loudspeaker systems", JAES 22 (1974))
PR_QMS_DEFAULT = 5.0
#: the number of passive radiators a cabinet can hold
PR_COUNT_MIN, PR_COUNT_MAX = 1, 4
#: the panels a passive radiator can be mounted in: the baffle, one of the sides or the back
PR_SIDES = ("front", "side", "back")
PR_SIDE_LABELS = {"front": tr("front"), "side": tr("side"), "back": tr("back")}
#: mm, the room a radiator needs behind its panel on top of its own depth: the diaphragm does
#: not stop dead at the end of its stroke, so the braces and the wall next to it stay this far
#: away from it. A radiator travels slowly and the surround of it is soft, so a hand's width of
#: empty air is what a box builder leaves it
PR_TRAVEL = 8.0
#: mm, the depth behind the panel of a radiator of which nothing is known. The depth of the
#: driver is no use here: a radiator is a shallow cone where the driver is a tall magnet, and
#: taking the depth of the driver would take metres of litre out of the box
PR_DEPTH = 45.0
#: how the panels are joined: butt joints for a normal board, the joints of `boxgen` for a
#: thin sheet
JOINTS = ("butt", "fingers")
JOINT_LABELS = {"butt": tr("Butt joints"), "fingers": tr("Finger joints")}
#: mm, the flange a printed port tube gets on the baffle: how far it sticks out, how thick
FLANGE_RIM, FLANGE_THICK = 15.0, 3.0
#: the radius of the flare at the free end of a printed tube, as a multiple of r_eq
FLARE_FACTOR = 0.5
#: how much wider a printed tube opens at each of its two ends, as a part of the radius of its
#: bore: a port chuffs where the flow leaves a sharp end, and a bore that widens smoothly
#: there keeps it on the wall (Roozen et al., "Reduction of bass-reflex port nonlinearities by
#: optimizing the port geometry", AES 1998). The widening starts as a curve of the radius of
#: the bore and ends at `PRINT_SLOPE`, so the tube still prints standing on its flange.
FLARE_GROW = 0.5
#: the end corrections of PORT_KINDS["round"], split over its two mouths: flanged at the
#: baffle, free inside the box
END_BAFFLE, END_FREE = 0.85, 0.61
#: degrees, the steepest downward facing slope a printed port may have
PRINT_SLOPE = 45.0


def kind_label(kind: str) -> str:
    """The name of a cabinet kind in the current language."""
    return str(KINDS.get(kind, KINDS["sub"])["label"])


def _num(value, name: str) -> float:
    """A size as a float, or a ValueError with the name of the field in it."""
    if isinstance(value, bool) or value is None:
        raise ValueError(tr("{name} must be a number.").format(name=name))
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(tr("{name} must be a number.").format(name=name))


def cable_resistance(length_m, mm2: float = CABLE_MM2) -> float:
    """ohm, the resistance of a loudspeaker cable: copper of `COPPER` ohm mm2 per metre, and
    the current has to go there and back, so twice the length of a conductor of `mm2` square
    millimetre. A cable that is not filled in - no length, no cross-section, nothing sensible
    - counts as 0 ohm, which is what a short thick lead of a decent amplifier is anyway."""
    length = _num(length_m, tr("Cable length"))
    area = _num(mm2, tr("Cable cross-section"))
    if not length > 0.0 or not area > 0.0:
        return 0.0
    return 2.0 * COPPER * length / area


def hot_re(re, rise_k, alpha: float = ALPHA_CU) -> float:
    """ohm, the resistance of a voice coil whose wire is `rise_k` kelvin hotter than when the
    driver was cold: the metal of the winding grows its resistance with about 0.4% per kelvin,
    which is a lot over the hundred and more kelvin a coil runs at. A coil with nothing to
    heat - no resistance, or no rise - comes back as it stands."""
    res = _num(re, tr("Coil resistance"))
    rise = _num(rise_k, tr("Coil temperature rise"))
    if not res > 0.0 or not rise > 0.0:
        return res
    return res * (1.0 + alpha * rise)


def coil_rise(power_w, rated_w, rise_at_rated: float = RISE_RATED) -> float:
    """kelvin, how far above the surrounding air a voice coil settles at `power_w` watt: a
    first order thermal model in steady state, where the same cooling that carries the heat
    away at the rated power carries it away at any other power, so the rise is proportional to
    the power and the coil is `rise_at_rated` kelvin hot at the rated power of the driver."""
    power = _num(power_w, tr("Power"))
    rated = _num(rated_w, tr("Rated power"))
    if not rated > 0.0 or not power > 0.0:
        return 0.0
    return rise_at_rated * power / rated


class Design:
    """What the user asks for: the driver, the box, the port and the panels.

    Plain attributes so the dialog can bind a field to a widget; `vb` is the **net** air
    volume (what is left after the driver, the port and the bracing), in litres, and `fb`
    the tuning in Hz. A volume or tuning of 0 means: the alignment computes it. The same
    for `port_area` (the smallest that stays under `PORT_VMAX`) and `power` (the datasheet
    power of the driver).

    Of the air and the listening: `air` is the state the box is calculated in, and by
    default the room of `speaker_air.DEFAULT`; `added_mass` is grams of extra moving mass on
    every cone - a dust cap, a phase plug, a cone of one's own making; `distance` is the
    metre the curves of the sound are quoted at; and `r_source` the ohm the amplifier and
    its cable add to the voice-coil, which damps the cone without becoming part of the load
    the amplifier measures at the terminals of the cabinet. `hot_coil` has the curves at the
    full power of the design calculated with the coil as hot as it gets there; see
    `coil_rise`, `hot_re` and `Design.re_hot`.

    `isobaric` puts the drivers in isobaric pairs, so `count` counts the pairs and `cones`
    says how many drivers really sit in the cabinet; see `group`. `dsp` is the chain of DSP
    blocks the signal goes through on its way to the amplifier - see `speaker_dsp`. It moves
    the curves of the design and nothing of the cabinet; an empty chain is a design with no
    filter beyond the subsonic one and the low-pass of the kind.

    A `passive` box replaces the port with one or more passive radiators: a cone without a
    motor. `pr_mms` is its moving mass in grams (with its air load), `pr_vas` the equivalent
    volume of its suspension in litres, `pr_qms` its mechanical Q, `pr_sd` the area of its
    diaphragm in square metres - 0 takes the `Sd` of the driver, which is what a radiator
    bought for that driver usually has - `pr_xmax` its peak travel in millimetres,
    `pr_count` how many of them the cabinet holds and `pr_added` the grams of extra mass on
    every one of them, which is the usual way of tuning a radiator down.

    A radiator also stands somewhere: `pr_side` says which panel carries it, "front", "side"
    or "back", and `pr_model` is the name it has in the list of radiators, so the dialog can
    fill the numbers of its datasheet in. `pr_cutout`, `pr_frame`, `pr_depth`, `pr_bolts`,
    `pr_bolt_circle` and `pr_bolt_d` are the sizes of the hole it sits in; a 0 there takes the
    size of the driver, because a radiator bought with a driver usually fits the same hole -
    only the depth keeps a value of its own, see `PR_DEPTH`.
    """

    def __init__(self, driver: Driver, count: int = 1, wiring: str = "parallel",
                 kind: str = "sub", box: str = "vented", alignment: str = "flat",
                 qtc: float = 0.707, vb: float = 0.0, fb: float = 0.0,
                 port_kind: str = "round", port_count: int = 1, port_area: float = 0.0,
                 port_side: str = "bottom", printed_port: bool = True,
                 thickness: float = THICKNESS, joints: str = "butt",
                 material: str = BRACE_MATERIAL, shape: str = "golden",
                 lock_width: float = 0.0, lock_height: float = 0.0, extra: float = 0.0,
                 power: float = 0.0, free_space: bool = None, space: str = "floor",
                 filters: bool = True,
                 hipass: float = 0.0, lowpass: float = 0.0, dsp: tuple = (), ql: float = 0.0,
                 qp: float = QP, terminal: float = 70.0, tnuts: bool = False,
                 show_driver: bool = True, braces: bool = True, recess: float = 0.0,
                 air: sa.Air = None, added_mass: float = 0.0, distance: float = R_MIC,
                 r_source: float = 0.0, hot_coil: bool = False,
                 isobaric: str = "off",
                 pr_sd: float = 0.0, pr_mms: float = 0.0, pr_vas: float = 0.0,
                 pr_qms: float = PR_QMS_DEFAULT, pr_xmax: float = 0.0,
                 pr_count: int = 1, pr_added: float = 0.0,
                 pr_model: str = "", pr_side: str = "front",
                 pr_cutout: float = 0.0, pr_frame: float = 0.0, pr_depth: float = 0.0,
                 pr_bolts: int = 0, pr_bolt_circle: float = 0.0, pr_bolt_d: float = 0.0):
        self.driver = driver
        self.count = int(count)
        self.wiring = wiring if wiring in ("parallel", "series") else "parallel"
        self.isobaric = isobaric if isobaric in ISOBARIC_KINDS else "off"
        self.braces = bool(braces)
        self.recess = _num(recess, tr("Front recess"))
        self.kind = kind if kind in KINDS else "sub"
        self.box = box if box in BOX_TYPES else "vented"
        self.alignment = alignment if alignment in ALIGNMENTS else "flat"
        self.qtc = _num(qtc, tr("Target Qtc"))
        self.vb = _num(vb, "Vb")
        self.fb = _num(fb, "fb")
        self.port_kind = port_kind if port_kind in PORT_KINDS else "round"
        self.port_count = int(port_count)
        self.port_area = _num(port_area, tr("Port area"))
        self.port_side = port_side if port_side in ("bottom", "side") else "bottom"
        self.printed_port = bool(printed_port)
        self.thickness = _num(thickness, tr("Panel thickness"))
        self.joints = joints if joints in JOINTS else "butt"
        self.material = material if material in MATERIALS else BRACE_MATERIAL
        self.shape = shape if shape in ("golden", "lock") else "golden"
        self.lock_width = _num(lock_width, tr("Width"))
        self.lock_height = _num(lock_height, tr("Height"))
        self.extra = _num(extra, tr("Bracing"))
        self.power = _num(power, tr("Power"))
        self.space = space if space in SPACES else "floor"
        if free_space is not None:      # the yes/no the dialog had before the space had three ways
            self.space = "free" if free_space else "floor"
        self.filters = bool(filters)
        self.hipass = _num(hipass, tr("High-pass"))
        self.lowpass = _num(lowpass, tr("Low-pass"))
        self.dsp = tuple(dsp or ())
        self.ql = _num(ql, "Ql")
        self.qp = _num(qp, "Qp")
        self.terminal = _num(terminal, tr("Terminal plate"))
        self.tnuts = bool(tnuts)
        self.show_driver = bool(show_driver)
        self.air = air if isinstance(air, sa.Air) else sa.DEFAULT
        self.added_mass = max(0.0, _num(added_mass, tr("Extra cone mass")))
        self.distance = _num(distance, tr("Listening distance"))
        self.r_source = max(0.0, _num(r_source, tr("Cable resistance")))
        self.hot_coil = bool(hot_coil)
        # the passive radiator; pr_sd 0 means: the area of the cone of the driver. Small,
        # "Passive-radiator loudspeaker systems", JAES 22 (1974).
        self.pr_sd = max(0.0, _num(pr_sd, tr("Radiator area")))
        self.pr_mms = max(0.0, _num(pr_mms, tr("Radiator moving mass")))
        self.pr_vas = max(0.0, _num(pr_vas, tr("Radiator compliance volume")))
        self.pr_qms = max(0.0, _num(pr_qms, tr("Radiator Qms")))
        self.pr_xmax = max(0.0, _num(pr_xmax, tr("Radiator excursion")))
        self.pr_count = int(pr_count)
        self.pr_added = max(0.0, _num(pr_added, tr("Added mass")))
        # where the radiator stands and how big the hole is it stands in; a 0 there is no size
        # of its own, so the driver decides - see `radiator_shape`
        self.pr_model = str(pr_model or "")
        self.pr_side = pr_side if pr_side in PR_SIDES else "front"
        self.pr_cutout = max(0.0, _num(pr_cutout, tr("Radiator cutout")))
        self.pr_frame = max(0.0, _num(pr_frame, tr("Radiator frame")))
        self.pr_depth = max(0.0, _num(pr_depth, tr("Radiator depth")))
        self.pr_bolts = max(0, int(pr_bolts))
        self.pr_bolt_circle = max(0.0, _num(pr_bolt_circle, tr("Radiator bolt circle")))
        self.pr_bolt_d = max(0.0, _num(pr_bolt_d, tr("Radiator bolt")))

    # ------------------------------------------------------------- the settings

    @property
    def power_used(self) -> float:
        """The wattage the curves are computed at."""
        return self.power if self.power > 0 else max(0.0, float(self.driver.pe))

    @property
    def c(self) -> float:
        """m/s, the speed of sound of the air this design is calculated in."""
        return self.air.c

    @property
    def rho(self) -> float:
        """kg/m3, the density of the air this design is calculated in."""
        return self.air.rho

    @property
    def distance_used(self) -> float:
        """m, the distance the curves of the sound are quoted at; 0 falls back on R_MIC."""
        return self.distance if self.distance > 0 else R_MIC

    @property
    def ql_used(self) -> float:
        """Ql of the box: the option, else the usual value of the box type."""
        if self.ql > 0:
            return self.ql
        if self.box == "passive":
            return QL_VENTED if self.has_radiator else QL_SEALED
        return QL_SEALED if self.box == "sealed" else QL_VENTED

    @property
    def pr_fb(self) -> float:
        """Hz, the tuning of a passive box: `fb = sqrt((1 / Cab + 1 / Cmp) / Map) / (2 pi)`
        of Small (JAES 22 (1974)). With an infinitely soft suspension that is the Helmholtz
        tuning of a duct, which is what makes a radiator the port of a vented box; with a
        real one it sits above the free-air resonance of the radiator itself. 0 when the box
        has no radiator or no volume yet."""
        if not self.has_radiator or self.vb <= 0:
            return 0.0
        pr = radiator(self)
        cab = self.vb * 1e-3 / (self.rho * self.c ** 2)
        return math.sqrt((1.0 / cab + 1.0 / pr["cap"]) / pr["map"]) / (2.0 * math.pi)

    @property
    def pr_sd_used(self) -> float:
        """m2, the area of one passive radiator: the field, else the `Sd` of the driver
        (which the drivers are quoted in, square centimetres)."""
        return self.pr_sd if self.pr_sd > 0 else max(0.0, float(self.driver.sd)) * 1e-4

    @property
    def has_radiator(self) -> bool:
        """Whether this design has a radiator the model can calculate: a passive box with a
        moving mass and a suspension filled in. Without them the box is only a spring again."""
        return (self.box == "passive" and self.pr_mms > 0.0 and self.pr_vas > 0.0
                and self.pr_sd_used > 0.0)

    @property
    def has_radiator_shape(self) -> bool:
        """Whether the cabinet also knows which radiator to cut. The physics is happy with the
        grams and the litres of a cone nobody has bought yet, but the saw has to know the hole:
        that is a name from the list of radiators or a size of its own. Without them the box is
        built as the sealed box of the alignment and `warnings` says that nothing is cut."""
        return self.has_radiator and bool(
            self.pr_model or self.pr_cutout > 0.0 or self.pr_frame > 0.0
            or self.pr_depth > 0.0 or self.pr_bolts > 0 or self.pr_bolt_circle > 0.0
            or self.pr_bolt_d > 0.0)

    @property
    def hipass_used(self) -> float:
        """Hz, the subsonic filter: the option, else the recommendation. 0 = none."""
        if not self.filters:
            return 0.0
        if self.hipass > 0:
            return self.hipass
        fb = self.pr_fb if self.box == "passive" else self.fb
        if self.box == "sealed" or fb <= 0:
            return 0.0
        return HIPASS_FACTOR * fb

    @property
    def lowpass_used(self) -> float:
        """Hz, the low-pass of the kind; 0 = none (a bass cabinet has none)."""
        if not self.filters:
            return 0.0
        if self.lowpass > 0:
            return min(self.lowpass, LOWPASS_MAX)
        return float(KINDS[self.kind]["lowpass"])

    @property
    def cones(self) -> int:
        """the drivers that really sit in the cabinet: an isobaric pair has two of them to
        every pair of the count."""
        return max(1, int(self.count)) * (2 if self.isobaric != "off" else 1)

    @property
    def coil_rise_k(self) -> float:
        """kelvin, how far the coil of one driver stands above the air of the box at the full
        power of the design: the wattage shared over the coils, against the rating of one
        driver. 0 when the option is off, or when the driver has no rating to go by."""
        if not self.hot_coil:
            return 0.0
        return coil_rise(self.power_used / self.cones, self.driver.pe)

    @property
    def re_hot(self) -> float:
        """ohm, the resistance of one coil at the temperature it reaches at the full power of
        the design; the datasheet `Re` of the driver when the option is off."""
        return hot_re(self.driver.re, self.coil_rise_k)

    @property
    def free_space(self) -> bool:
        """whether the cabinet stands off the floor; the yes/no of the three ways of `space`."""
        return self.space != "floor"

    @free_space.setter
    def free_space(self, value: bool) -> None:
        self.space = "free" if value else "floor"

    def with_(self, **changes) -> "Design":
        """A copy with these attributes changed; the alignment fills in what is 0."""
        out = Design(self.driver, **{k: getattr(self, k) for k in _DESIGN_FIELDS})
        for key, value in changes.items():
            setattr(out, key, value)
        return out


_DESIGN_FIELDS = (
    "count", "wiring", "kind", "box", "alignment", "qtc", "vb", "fb", "port_kind",
    "port_count", "port_area", "port_side", "printed_port", "thickness", "joints",
    "material", "shape", "lock_width", "lock_height", "extra", "power", "space",
    "filters",
    "hipass", "lowpass", "dsp", "ql", "qp", "terminal", "tnuts", "show_driver",
    "braces", "recess", "air", "added_mass", "distance", "r_source", "hot_coil", "isobaric",
    "pr_sd", "pr_mms", "pr_vas", "pr_qms", "pr_xmax", "pr_count", "pr_added",
    "pr_model", "pr_side", "pr_cutout", "pr_frame", "pr_depth", "pr_bolts",
    "pr_bolt_circle", "pr_bolt_d",
)

# the settings the geometry is built from: `dsp` is not among them, because it moves the
# curves of the design and never the shape of the box, and a tuple of dicts is no key
_CABINET_FIELDS = tuple(key for key in _DESIGN_FIELDS if key != "dsp")


def clamp(design: Design) -> Design:
    """A copy with every size within what the cabinet can be built from.

    The dialog clamps while typing, but a design that comes from a setting or from a
    script may be off; nothing here may make the geometry or the physics hang.
    """
    out = design.with_()
    out.dsp = tuple(b for b in design.dsp if sdsp.usable(b))
    out.count = min(4, max(1, int(design.count)))
    out.thickness = min(THICKNESS_MAX, max(THICKNESS_MIN, design.thickness))
    out.joints = design.joints if design.joints in JOINTS else "butt"
    out.material = (design.material if design.material in MATERIALS else BRACE_MATERIAL)
    out.space = design.space if design.space in SPACES else "floor"
    out.port_count = min(4, max(1, int(design.port_count)))
    if design.port_kind == "corners":
        out.port_count = 4
    elif design.port_kind == "slot":
        out.port_count = 1
    out.lowpass = min(LOWPASS_MAX, max(0.0, design.lowpass))
    if design.lowpass and design.lowpass < LOWPASS_MIN:
        out.lowpass = LOWPASS_MIN
    out.qtc = min(4.0, max(0.2, design.qtc))
    out.vb = max(0.0, design.vb)
    out.fb = max(0.0, design.fb)
    out.port_area = max(0.0, design.port_area)
    out.extra = max(0.0, design.extra)
    out.terminal = max(0.0, design.terminal)
    # the frame in front of a recessed baffle is the bottom, the lid and the sides running on;
    # the finger joints of a laser box cannot run on past the baffle, so their front is flush
    out.recess = (0.0 if out.joints == "fingers"
                  else min(RECESS_MAX, max(0.0, float(getattr(design, "recess", 0.0)))))
    out.qp = max(1.0, design.qp)
    out.added_mass = max(0.0, float(getattr(design, "added_mass", 0.0) or 0.0))
    out.distance = min(DISTANCE_MAX, design.distance_used)
    out.r_source = max(0.0, float(getattr(design, "r_source", 0.0) or 0.0))
    out.hot_coil = bool(getattr(design, "hot_coil", False))
    iso = str(getattr(design, "isobaric", "off"))
    out.isobaric = iso if iso in ISOBARIC_KINDS else "off"
    out.pr_sd = max(0.0, float(getattr(design, "pr_sd", 0.0) or 0.0))
    out.pr_mms = max(0.0, float(getattr(design, "pr_mms", 0.0) or 0.0))
    out.pr_vas = max(0.0, float(getattr(design, "pr_vas", 0.0) or 0.0))
    out.pr_qms = (PR_QMS_DEFAULT if float(getattr(design, "pr_qms", 0.0) or 0.0) <= 0.0
                  else max(0.5, float(design.pr_qms)))
    out.pr_xmax = max(0.0, float(getattr(design, "pr_xmax", 0.0) or 0.0))
    out.pr_count = min(PR_COUNT_MAX, max(PR_COUNT_MIN, int(getattr(design, "pr_count", 1)
                                                           or PR_COUNT_MIN)))
    out.pr_added = max(0.0, float(getattr(design, "pr_added", 0.0) or 0.0))
    out.pr_model = str(getattr(design, "pr_model", "") or "")
    side = str(getattr(design, "pr_side", "front"))
    out.pr_side = side if side in PR_SIDES else "front"
    for field in ("pr_cutout", "pr_frame", "pr_depth", "pr_bolt_circle", "pr_bolt_d"):
        setattr(out, field, max(0.0, float(getattr(design, field, 0.0) or 0.0)))
    out.pr_bolts = min(16, max(0, int(getattr(design, "pr_bolts", 0) or 0)))
    if not isinstance(getattr(design, "air", None), sa.Air):
        out.air = sa.DEFAULT
    return out


# --------------------------------------------------------------------------
#  the lumped circuit
# --------------------------------------------------------------------------

def group(driver, count: int = 1, wiring: str = "parallel", air: sa.Air = None,
          added_mass: float = 0.0, r_source: float = 0.0, re_hot: float = 0.0,
          isobaric: str = "off") -> dict:
    """The lumped elements of `count` identical drivers in one cabinet, in SI units.

    One driver first: `Cms = Vas / (rho c^2 Sd^2)`, `Mms = 1 / ((2 pi fs)^2 Cms)`,
    `Rms = 2 pi fs Mms / Qms` and `Bl = sqrt(2 pi fs Mms Re / Qes)`. The group has the
    area and the equivalent volume times `count`; in the acoustic domain that means that
    `Mas`, `Ras` and `Rae` are divided by `count` and `Cas` multiplied by it, while `fs`
    and the Q's stay what they are. The wiring only matters for what the amplifier sees:
    `Re` and `Le` times `count` in series, divided by it in parallel, and `weight` for the
    motional impedance.

    Instead of a driver one may pass a design - of this module or of one of the other
    speaker tools - which gives the elements of that design: its air, its extra cone mass
    and the resistance of its cable. `added_mass` is grams per driver and `r_source` the ohm
    of the amplifier and its cable; both change the driver as it works here, so the `fs` and
    the Q's that come back are not those of the datasheet any more: extra mass lowers the
    resonance as `fs sqrt(Mms / (Mms + m))` - the spring of the suspension stays what it is -
    and the resistance of a cable takes damping away from the motor, as it does on the
    damping factor of an amplifier. `re_hot` is the resistance of the wire of the coil warm:
    the motor does not change with the temperature, so `Bl` keeps the cold number, but the
    Q's and what the amplifier measures do follow it; see `Design.hot_coil`.

    With `isobaric` the drivers sit in isobaric pairs and `count` counts the pairs: two cones
    that work as one piston, so twice the moving mass and the suspension of the two in series,
    which is half the compliance of one cone. That leaves `fs`, the Q's and the area of what
    sounds as they are and halves `Vas`, so a pair likes half the box of one driver; the two
    coils work as one coil, so `Re` follows the wiring - half of one coil in parallel, twice
    in series, where `Bl` doubles with it - and the pair is as easy to damp as the driver was
    (isobaric pairs: R. E. Dickason, "The Loudspeaker Design Cookbook").
    """
    if not isinstance(driver, Driver) and hasattr(driver, "driver"):
        d = driver
        driver = d.driver
        count = getattr(d, "count", count)
        wiring = getattr(d, "wiring", wiring)
        if air is None:
            air = getattr(d, "air", None)
        added_mass = added_mass or getattr(d, "added_mass", 0.0)
        r_source = r_source or getattr(d, "r_source", 0.0)
        re_hot = re_hot or getattr(d, "re_hot", 0.0)
        if isobaric == "off":
            isobaric = getattr(d, "isobaric", "off")
    if not isinstance(air, sa.Air):
        air = None
    rho = RHO if air is None else air.rho
    c = C_AIR if air is None else air.c
    n = int(count)
    if not 1 <= n <= 4:
        if isobaric == "off":
            raise ValueError(tr("A cabinet holds one to four drivers."))
        raise ValueError(tr("A cabinet holds one to four isobaric pairs."))
    if wiring not in ("parallel", "series"):
        raise ValueError(tr('The drivers are wired "parallel" or "series".'))
    if isobaric not in ISOBARIC_KINDS:
        raise ValueError(tr("The drivers are not isobaric, face to face or front to back."))
    for name, value in ((tr("Fs"), driver.fs), (tr("Qts"), driver.qts),
                        (tr("Vas"), driver.vas), (tr("Sd"), driver.sd),
                        (tr("Re"), driver.re)):
        if not _num(value, name) > 0:
            raise ValueError(tr("The driver has no {name}, so there is no model "
                                "of it.").format(name=name))
    qes = driver.qes if driver.qes > 0 else driver.qts
    qms = driver.qms if driver.qms > 0 else 1000.0 * driver.qts
    sd = float(driver.sd) * 1e-4                      # cm2 -> m2
    vas = float(driver.vas) * 1e-3                    # litre -> m3
    fs = float(driver.fs)
    re = float(driver.re)
    le = float(driver.le) * 1e-3
    qts = float(driver.qts)
    w = 2.0 * math.pi * fs
    cms = vas / (rho * c ** 2 * sd ** 2)
    mms = 1.0 / (w ** 2 * cms)
    rms = w * mms / qms
    bl = math.sqrt(w * mms * re / qes)
    # what the cable adds to the coil of one driver, and what is added to its cone
    rs = max(0.0, _num(r_source, tr("Cable resistance")))
    rs_one = rs * n if wiring == "parallel" else rs / n
    re_work = max(re, _num(re_hot, tr("Coil resistance")))
    m_add = max(0.0, _num(added_mass, tr("Extra cone mass"))) * 1e-3
    if m_add > 0.0:
        mms = mms + m_add
        fs = 1.0 / (2.0 * math.pi * math.sqrt(cms * mms))
        w = 2.0 * math.pi * fs
        rms = w * mms / qms
    pair = 2 if isobaric != "off" else 1
    if pair > 1:
        # one piston of two cones: twice the mass and half the compliance, so the resonance,
        # the Q's and the area of what sounds stay what they are and only Vas halves
        mms, cms, rms, vas = pair * mms, cms / pair, pair * rms, vas / pair
        # the two coils as one coil, so the amplifier sees one coil of this wiring; in series
        # the force of the pair is that of both motors, which is what keeps Qes as it is
        if wiring == "series":
            re, le, bl = pair * re, pair * le, pair * bl
        else:
            re, le = re / pair, le / pair
        re_work = pair * re_work if wiring == "series" else re_work / pair
    if m_add > 0.0 or rs_one > 0.0 or re_work > re:
        # the motor damps the cone against the whole circuit of the coil, cable included, and
        # a heavier cone is harder for the same magnetic field to move
        qes = w * mms * (re_work + rs_one) / bl ** 2
        qts = qes * qms / (qes + qms)
    amp = n if wiring == "series" else 1.0 / n
    return {
        "n": n,
        "fs": fs,
        "qts": qts, "qes": qes, "qms": qms,
        "sd": n * sd, "vas": n * vas,
        "sd_one": sd, "vas_one": vas,
        "cms": cms / n, "mms": n * mms, "rms": n * rms, "bl": bl,
        "mas": mms / sd ** 2 / n, "cas": cms * sd ** 2 * n,
        "ras": rms / sd ** 2 / n,
        "rae": bl ** 2 / ((re_work + rs_one) * sd ** 2) / n,
        "re": re, "le": le,
        "re_hot": re_work,
        "re_amp": re * amp, "le_amp": le * amp,
        "re_amp_hot": re_work * amp,               # the load with the coil warm
        "weight": amp,                               # motional impedance times this
        "drivers": n * pair,                         # the cones that sit in the cabinet
        "isobaric": isobaric,
    }


def radiator(design: Design) -> dict:
    """The lumped elements of the passive radiators of a design, in acoustic SI units.

    Small, "Passive-radiator loudspeaker systems", JAES 22 (1974): a radiator is a cone
    without a motor - a moving mass `Mmp` with the air it loads itself with, the compliance
    `Cmp` of its suspension and the loss `Rmp` of that surround, all three in series and the
    branch in parallel with the air of the box, exactly where the port of a vented box
    stands. Its area `Sd` turns the mechanical numbers into acoustic ones as it does for a
    cone, so `n` radiators of one type are one radiator of `n` times the mass and `n` times
    the area, with the compliances in parallel. The compliance follows from `Vas_pr`, the
    equivalent volume of the suspension, and is `Vas_pr / (rho c^2)` in acoustic units
    whatever the area - the same thing a `Vas` is for a driver. `pr_added` grams go on every
    radiator; that is how a radiator is tuned down, since its mass cannot be chosen freely
    the way the length of a duct can.

    The dict is the group of all of them together, as `group` gives that for drivers:
    `map`, `cap` and `rap` for the branch, `sd` the total area, `fs` the free-air resonance
    of one radiator with its own suspension - which is below the tuning of the box, as
    `pr_fb` is always above it - and an empty dict when there is nothing to calculate.
    """
    if not design.has_radiator:
        return {}
    n = max(1, int(design.pr_count))
    sd = design.pr_sd_used
    rc2 = design.rho * design.c ** 2
    mms = (design.pr_mms + design.pr_added) * 1e-3           # kg, of one radiator
    cms = design.pr_vas * 1e-3 / (rc2 * sd ** 2)
    w = 1.0 / math.sqrt(mms * cms)
    return {"n": n, "sd": n * sd, "sd_one": sd,
            "map": mms / sd ** 2 / n, "cap": cms * sd ** 2 * n,
            "rap": w * mms / sd ** 2 / n / max(0.5, design.pr_qms),
            "mms": n * mms, "cms": cms / n, "fs": w / (2.0 * math.pi),
            "xmax": design.pr_xmax}


def pr_added_for(design: Design, fb: float) -> float:
    """grams of extra mass on every radiator that tune this box to `fb`.

    The tuning is `Map = (1 / Cab + 1 / Cmp) / (2 pi fb)^2` (Small, JAES 22 (1974)), and the
    mass of the branch is the mass of one radiator with what is added to it over `n Sd^2`.
    A radiator that is already heavy enough to tune lower than `fb` needs nothing, so the
    answer is 0 grams and the box tunes lower than asked.
    """
    if not design.has_radiator or design.vb <= 0:
        return 0.0
    f = _num(fb, tr("Tuning"))
    if f <= 0:
        return 0.0
    rc2 = design.rho * design.c ** 2
    cab = design.vb * 1e-3 / rc2
    n = max(1, int(design.pr_count))
    cap = n * design.pr_vas * 1e-3 / rc2                     # the suspensions in parallel
    need = (1.0 / cab + 1.0 / cap) / (2.0 * math.pi * f) ** 2   # acoustic mass, the branch
    one = need * n * design.pr_sd_used ** 2 * 1e3               # grams, of one radiator
    return max(0.0, one - design.pr_mms)


#: a passive radiator has to take the volume displacement of the cone more than once over
#: about the tuning - the cone stands still there and the radiator does the work (Small) -
#: and twice over is the rule of thumb designers ask for
PR_VD_RULE = 2.0


#: g, the total moving mass of one radiator above which the dialog starts to doubt the
#: suspension: a few tens of grams of washers on a radiator is everyday practice, a
#: kilogramme says that the spring of the unit is far too stiff for this box and this
#: tuning, and that a unit with a softer suspension does the same job with a fraction of it
PR_GRAMS_MANY = 1000.0


def pr_vd_ratio(design: Design) -> float:
    """the volume displacement of the radiators over that of the drivers of this design.

    Both are `n Sd Xmax` in the same units, so the ratio needs no constants. It is what
    `PR_VD_RULE` is counted on; 0.0 says nothing can be said, which is the case for a box
    without a radiator, a radiator without an Xmax of its own or a driver without excursion.
    """
    if not design.has_radiator or design.pr_xmax <= 0.0:
        return 0.0
    drv = (max(0.0, float(design.driver.sd)) * max(0.0, float(design.driver.xmax))
           * max(1, int(design.count)))
    if drv <= 0.0:
        return 0.0
    pr = design.pr_sd_used * 1e4 * design.pr_xmax * max(1, int(design.pr_count))
    return pr / drv


def radiator_warnings(design: Design) -> list:
    """What is wrong with the radiator of this design, as sentences for the dialog.

    The two things worth saying are that there is no radiator to calculate with yet - in
    which case the box is a sealed one and the curves say so - and that the rule of thumb of
    `PR_VD_RULE` is not met, which means the radiator runs out of travel before the cone
    does. A mass above `PR_GRAMS_MANY` is pointed out too: such a weight on one radiator is
    not how these units are tuned. `design` is the design as it is built, so that the grams
    the alignment weighed out are in it.
    """
    if design.box != "passive":
        return []
    if not design.has_radiator:
        return [tr("This box has no passive radiator to calculate with: fill in the moving "
                   "mass and the suspension of one, and until then the box is a sealed one.")]
    out = []
    ratio = pr_vd_ratio(design)
    if 0.0 < ratio < PR_VD_RULE:
        out.append(tr("The radiator takes {ratio} times the volume displacement of the driver; "
                      "about the tuning it has to take it {rule} times over, so give it more "
                      "area or more excursion.").format(ratio=round(ratio, 1),
                                                        rule=round(PR_VD_RULE)))
    grams = design.pr_mms + design.pr_added
    if grams > PR_GRAMS_MANY:
        out.append(tr("That is {m} g on one radiator: no radiator wants that much weight on "
                      "it, so the suspension of this unit is too stiff for this box and this "
                      "tuning - look for one with a softer suspension.").format(m=round(grams)))
    return out


def vent_branch(design: Design, e: dict) -> bool:
    """Whether the box has a branch in parallel with its air: the duct of a vented box or
    the radiator of a passive one. A passive box whose radiator is not filled in yet is
    only a spring, so it has none."""
    return (design.box == "vented"
            or (design.box == "passive" and e.get("cap_pr", 0.0) > 0.0))


def branch_impedance(e: dict, design: Design, jw):
    """The impedance of that branch: the air of a duct, or the mass, the suspension and the
    surround of a radiator, which is the same with a compliance in series."""
    z = jw * e["map"] + e["rap"]
    if e.get("cap_pr", 0.0) > 0.0:
        z = z + 1.0 / (jw * e["cap_pr"])
    return z


def elements(design: Design) -> dict:
    """The elements of one design: the group, the box and the port, in SI units.

    `vb_m3` is the net air volume, `cab` its acoustic compliance and `ral` the leakage in
    parallel. For a vented box `ap` is the area of one port (m2), `leff` the Helmholtz
    length and `map` and `rap` the mass and the resistance of the air in it. A passive box
    has the same two keys for its radiator - `map` its acoustic mass and `rap` the loss of
    its surround - along with `cap_pr`, the compliance of that suspension; for a box with a
    duct or a radiator the tuning is not an input but a number of the design, so `fb` is
    what the branch and the air of the box make together. The spring of the box and the mass
    of the port are taken with the air of the design, as are the elements of the driver; see
    `group`.
    """
    g = group(design)
    vb = _num(design.vb, "Vb")
    if vb <= 0:
        raise ValueError(tr("The volume of the box is not filled in."))
    rc2 = design.rho * design.c ** 2                # the spring of the air of this design
    out = dict(g)
    out["vb_m3"] = vb * 1e-3
    out["cab"] = out["vb_m3"] / rc2
    out["fb"] = design.fb if design.fb > 0 else FB_FALLBACK * g["fs"]
    out["map"] = out["rap"] = out["ap"] = out["leff"] = 0.0
    out["cap_pr"] = 0.0
    if design.box == "vented":
        # Helmholtz: the mass of the plug only needs Leff / Ap, which fb and Vb fix.
        out["map"] = rc2 / ((2.0 * math.pi * out["fb"]) ** 2 * out["vb_m3"])
        if design.qp > 0:
            out["rap"] = out["map"] * 2.0 * math.pi * out["fb"] / design.qp
    elif design.has_radiator:
        pr = radiator(design)
        out["map"], out["cap_pr"], out["rap"] = pr["map"], pr["cap"], pr["rap"]
        out["fb"] = design.pr_fb            # the tuning follows from the radiator and the box
    out["ral"] = design.ql_used / (2.0 * math.pi * out["fb"] * out["cab"])
    return out


def _butter(s, order: int) -> np.ndarray:
    """The denominator of a normalised Butterworth low-pass, evaluated at `s`.

    The poles lie on the unit circle at `(2 k + n + 1) pi / 2 n`, so the product of
    `s - p` over them is `s^n + a(n-1) s^(n-1) + ... + 1`.
    """
    s = np.asarray(s, dtype=complex)
    k = np.arange(order)
    poles = np.exp(1j * np.pi * (2.0 * k + order + 1.0) / (2.0 * order))
    out = np.ones(s.shape, dtype=complex)
    for p in poles:
        out = out * (s - p)
    return out


def filter_response(freqs, design: Design) -> np.ndarray:
    """What the DSP chain, the subsonic filter and the low-pass do to the signal here.

    The two filters are Butterworth of `HIPASS_ORDER`; substituting `fc / s` for `s` turns
    the low-pass into the high-pass. The excursion below fb is computed again with the filter
    applied by multiplying the source pressure of the loop by this. The blocks of `dsp` come
    first of all, as the analog chain of `speaker_dsp`; an empty chain leaves this exactly as
    it was, and everything that follows - the SPL, the excursion, the ceiling of the design -
    takes the chain with it.
    """
    f = np.asarray(freqs, dtype=float)
    s = 1j * f                       # Hz instead of rad/s: only the ratio to the cutoff matters
    out = sdsp.responses(design.dsp, f) if design.dsp else np.ones(s.shape, dtype=complex)
    hp = design.hipass_used
    if hp > 0:
        # s -> hp / s: at j f that is hp / (j f) = -j hp / f; the sign is what gives the
        # high-pass its leading phase (the magnitude is the same either way)
        out = out / _butter(hp / (1j * np.where(f > 0, f, 1e-9)), HIPASS_ORDER)
    lp = design.lowpass_used
    if lp > 0:
        out = out / _butter(s / lp, HIPASS_ORDER)
    return out


# --------------------------------------------------------------------------
#  the curves
# --------------------------------------------------------------------------

def frequencies(count: int = 241):
    """The frequencies of the graph: `count` points, log from FREQ_LO to FREQ_HI."""
    return np.logspace(math.log10(FREQ_LO), math.log10(FREQ_HI), int(count))


def box_admittance(e: dict, design: Design, jw) -> np.ndarray:
    """The acoustic admittance of the box: the compliance, the leakage and the branch.

    The branch is the duct of a vented box or the radiator of a passive one - a port is that
    with its compliance gone; `Zb`, the impedance of the box, is the reciprocal of this and
    stands in series with the loop of the driver.
    """
    y = jw * e["cab"] + 1.0 / e["ral"]
    if vent_branch(design, e):
        y = y + 1.0 / branch_impedance(e, design, jw)
    return y


def loop_currents(design: Design, freqs, power: float, filtered: bool = True) -> tuple:
    """The volume velocities of one design at `power` watts: the cone, the branch and both.

    Returns `(Ud, Up, U0, Zb)` as arrays in m3/s (and Pa s / m5 for `Zb`): `Ud` the cone
    into the box, `Up` out of the port - or the volume velocity of the radiators, which the
    box pressure drives the same way - and `U0` what sounds, the two of them cancelling
    each other above fb. With `filtered` the source pressure is multiplied by the subsonic
    filter and the low-pass, so the excursion below fb is that of the signal that really
    reaches the amplifier.
    """
    e = elements(design)
    f = np.asarray(freqs, dtype=float)
    jw = 2j * math.pi * f
    zb = 1.0 / box_admittance(e, design, jw)
    loop = e["ras"] + e["rae"] + jw * e["mas"] + 1.0 / (jw * e["cas"]) + zb
    p = _num(power, tr("Power"))
    # `power` is the wattage the amplifier delivers to a coil that is cold, which is how the
    # drive of a design is set; the same voltage over a hot coil drives it with Re / Re_hot
    # times the current, and that is what power compression is
    i = math.sqrt(max(p, 0.0) / (e["n"] * e["re"]))
    if e["re_hot"] > e["re"]:
        i = i * e["re"] / e["re_hot"]
    pg = e["bl"] * i / e["sd_one"]
    if filtered:
        pg = pg * filter_response(f, design)
    ud = pg / loop
    if vent_branch(design, e):
        up = (ud * zb) / branch_impedance(e, design, jw)
    else:
        up = np.zeros(f.shape, dtype=complex)
    return ud, up, ud - up, zb


def impedance(e: dict, design: Design, freqs, zb) -> np.ndarray:
    """The load the amplifier sees: `Re + j w Le` and the motional impedance.

    The motor works on one cone, so the mechanical impedance of that cone is what counts:
    its own mass, resistance and compliance and `n` times the box, because the box sees the
    volume velocity of all `n` cones. `weight` is `n` for series and `1 / n` for parallel
    wiring, exactly as many of these motional impedances the amplifier drives. The wire of a
    hot coil is more resistive, so what is measured at the terminals is the hot load.
    """
    f = np.asarray(freqs, dtype=float)
    w = 2.0 * math.pi * f
    zm = e["n"] * e["sd_one"] ** 2 * (e["ras"] + 1j * w * e["mas"]
                                      + 1.0 / (1j * w * e["cas"]) + zb)
    return (e.get("re_amp_hot", e["re_amp"]) + 1j * w * e["le_amp"]
            + e["weight"] * e["bl"] ** 2 / zm)


def baffle_db(design: Design, freqs) -> np.ndarray:
    """The dB the edges of the front of the cabinet add, over `freqs`.

    Nothing at all when the cabinet stands on the floor or in free air: there the step is either
    taken for granted or asked for as nothing, and the model of the front is not what the design
    wants. A cabinet that stands free gets the curve of `speaker_baffle` for the front that
    part 1 builds anyway, on the axis and at the listening distance the curve is quoted at.
    """
    f = np.asarray(freqs, dtype=float)
    if design.space != "edges":
        return np.zeros(f.shape, dtype=float)
    return speaker_baffle.model_db(speaker_baffle.for_box(design), f, design.distance_used)


def pressure_spl(design: Design, u0, freqs) -> np.ndarray:
    """The dB SPL at `design.distance` metres of a net volume velocity `u0` (m3/s, complex).

    A cabinet on the floor radiates into a half space, `p = w rho U / (2 pi r)`; in free
    space the same flow gives half the pressure, so `free_space` costs 6 dB. Every metre of
    the listening distance costs 6 dB too, which is the `20 log10 r` of a point source; the
    distance is what the dialog prints on the axis of the curve.

    A cabinet that stands free has no floor to give it its 6 dB and no wall to stand
    beside: the edges of its own front take over that work, and do it gradually, with the
    step and the ripple of `speaker_baffle` where the shape of the front puts them. That
    way around the front is worked out on the axis, at the listening distance of the
    design.
    """
    f = np.asarray(freqs, dtype=float)
    w = 2.0 * math.pi * f
    r = design.distance_used
    area = 4.0 * math.pi * r if design.space == "free" else 2.0 * math.pi * r
    spl = 20.0 * np.log10(np.maximum(w * design.rho * np.abs(u0) / area, 1e-30) / P_REF)
    if design.space == "edges":
        # standing free: the edges of the front do the work the floor used to do, and the model
        # of speaker_baffle knows at what rate and with what ripple the shape of that front
        # does it. Its curve is referred to the infinite baffle of the half space: the 6 dB of
        # the floor comes back above the step of the front and is gone below it, where the wave
        # goes round the cabinet. On the axis, where a cabinet is heard, at the listening
        # distance the curve is quoted at
        spl = spl + baffle_db(design, f)
    return spl


def response(driver: Driver, design: Design, freqs=None, power=None) -> dict:
    """The curves of a design at `power` watts, as arrays over `freqs`.

    `spl` is the dB SPL at the listening distance of the design (half space, so a cabinet on
    the floor; `space` of the design gives the free field of `4 pi r`, or that free field with
    the edges of the front doing the work of the step),
    `excursion_mm` the peak cone excursion of one driver, `port_ms` the peak air velocity in
    the port, `radiator_mm` the peak travel of one passive radiator and `impedance` the
    complex ohmic load of the amplifier. `filter_db` is what the subsonic filter and the
    low-pass do, so the dialog can draw them as dotted lines. `baffle_db` is what the edges of
    the front do on their own: nothing for a cabinet on the floor or in free air, and the step
    with its ripple for one that stands free.

    Along with these the dict carries how loud the design gets: `max_spl` is the dB SPL at
    which the first limit is reached, `max_spl_w` the wattage that does it, `max_spl_limit`
    which of the limits rules at every frequency and `max_spl_text` the sentence of it;
    `phase_deg` is the phase of the pressure at the listener and `delay_ms` the group delay.
    What the amplifier has to give is there too: `current_a` the RMS current, `power_w` the
    real power and `va` the apparent power it drives the box with over `impedance`; and what
    the cone does to the baffle: `force_n` the peak force all the cones push it with and
    `accel_ms2` the RMS acceleration of the cone.

    When the coil of the design is hot the dict carries the same three curves of the cold
    coil too, under `cold_spl`, `cold_max_spl` and `cold_excursion_mm`: the dialog draws them
    next to each other, because what the heating costs is the room between the two.

    A design without a volume gets one from its alignment, so a dialog can call this with
    whatever the user has filled in so far.
    """
    if driver is not design.driver:
        design = design.with_(driver=driver)
    if design.vb <= 0 or (design.box == "vented" and design.fb <= 0):
        design = align(design)
    f = frequencies() if freqs is None else np.asarray(freqs, dtype=float)
    p = design.power_used if power is None else _num(power, tr("Power"))
    p = p if p > 0 else 1.0
    e = elements(design)
    ud, up, u0, zb = loop_currents(design, f, p)
    w = 2.0 * math.pi * f
    spl = pressure_spl(design, u0, f)
    excursion = math.sqrt(2.0) * np.abs(ud) / (w * e["sd"]) * 1000.0       # mm, peak
    port = np.zeros(f.shape)
    if design.box == "vented" and design.port_area > 0:
        ap = design.port_area * design.port_count * 1e-6                   # mm2 -> m2
        port = math.sqrt(2.0) * np.abs(up) / max(ap, 1e-9)
    travel = np.zeros(f.shape)
    if design.has_radiator:
        travel = math.sqrt(2.0) * np.abs(up) / (np.maximum(w, 1e-9)
                                                * radiator(design)["sd"]) * 1000.0
    z = impedance(e, design, f, zb)
    # V rms at the amplifier's output: the filters sit in the processor before it, so the
    # voltage it swings follows them, as the cone does
    h = np.abs(filter_response(f, design))           # as loop_currents filters the cone
    v = math.sqrt(max(p, 0.0) * e["re_amp"]) * h
    xpeak = excursion * 1e-3                          # m, peak cone travel of one driver
    force = e["mms"] * xpeak * w ** 2                 # N, all the cones pushing the baffle
    accel = xpeak * w ** 2 / math.sqrt(2.0)           # m/s2, rms acceleration of the cone
    out = {"freqs": f, "spl": spl, "excursion_mm": excursion, "port_ms": port,
           "radiator_mm": travel,
           "impedance": z,
           "current_a": v / np.abs(z),                                   # A rms
           "power_w": v ** 2 * np.real(1.0 / z),                         # W, real
           "va": v ** 2 / np.abs(z),                                     # VA, apparent
           "force_n": force, "accel_ms2": accel,
           "filter_db": 20.0 * np.log10(np.abs(filter_response(f, design)) + 1e-30),
           "baffle_db": baffle_db(design, f),
           "amp_v": v, "cone": ud, "port_flow": up}
    out.update(_max_spl(design, f, spl, excursion, port, p, travel))
    out["phase_deg"], out["delay_ms"] = phase_delay(1j * w * u0, f)
    if e["re_hot"] > e["re"]:
        cold = response(design.driver, design.with_(hot_coil=False), f, p)
        out["cold_spl"] = cold["spl"]
        out["cold_max_spl"] = cold["max_spl"]
        out["cold_excursion_mm"] = cold["excursion_mm"]
    return out


# --------------------------------------------------------------------------
#  how loud it gets, and when it arrives
# --------------------------------------------------------------------------

def power_ceiling(design: Design) -> float:
    """W, the most power this design may take: the rating of the drivers together, or the
    wattage the user set when that is the lower of the two."""
    rated = max(0.0, float(design.driver.pe)) * max(1, int(design.count))
    return min(rated, design.power) if design.power > 0 else rated


#: what holds the maximum SPL down, in the words of the summary
SPL_LIMITS = {"excursion": tr("excursion"), "port": tr("port velocity"),
              "radiator": tr("radiator excursion"),
              "throat": tr("throat velocity"), "mouth": tr("mouth velocity"),
              "woofer": tr("woofer power"), "cd": tr("horn driver power"),
              "power": tr("power")}


#: octaves, the shortest stretch a limit has to rule to be worth naming in the sentence
SPL_RUN_MIN = 0.5


def _spl_runs(limit, freqs) -> list:
    """The runs of one and the same limit as `(key, first, last)` indices over `freqs`.

    A horn makes the maximum ripple, and then the cone and the wattage take turns every few
    hertz; that is not something to tell somebody who wants to know where the box is loud. The
    width of a run is what its points are worth on the grid, so a run of less than
    `SPL_RUN_MIN` octaves goes to the wider neighbour next to it, as many times as it takes,
    until every run that is left is a band worth naming.
    """
    f = np.asarray(freqs, dtype=float).ravel()
    keys = [str(k) for k in np.asarray(limit, dtype=object).ravel()]
    if f.size == 0:
        return []
    starts = [i for i, k in enumerate(keys) if i == 0 or keys[i - 1] != k]
    runs = [[keys[i], i, (starts[n + 1] if n + 1 < len(starts) else len(keys)) - 1]
            for n, i in enumerate(starts)]
    step = abs(math.log2(max(float(f[-1]), 1e-9) / max(float(f[0]), 1e-9))) / max(1, f.size - 1)
    while len(runs) > 1:
        wide = [(r[2] - r[1] + 1) * step for r in runs]        # octaves the run rules
        n = int(np.argmin(wide))
        if wide[n] >= SPL_RUN_MIN:
            break
        back = n > 0 and (n == len(runs) - 1 or wide[n - 1] >= wide[n + 1])
        if back:
            runs[n - 1][2] = runs[n][2]
        else:
            runs[n + 1][1] = runs[n][1]
        del runs[n]
        kept = [runs[0]]
        for run in runs[1:]:
            if run[0] == kept[-1][0]:
                kept[-1][2] = run[2]
            else:
                kept.append(run)
        runs = kept
    return runs


def max_spl_text(limit, freqs) -> str:
    """The sentence that says which limit holds the maximum SPL down where.

    `limit` is the array of `max_spl`: the runs of one and the same limit are read from left
    to right, so a sealed box says "excursion below 42 Hz, power above"."""
    f = np.asarray(freqs, dtype=float).ravel()
    runs = _spl_runs(limit, f)
    if not runs:
        return tr("nothing to say about it yet")
    parts = []
    for n, (key, i, _last) in enumerate(runs):
        what = str(SPL_LIMITS.get(key, key))
        if len(runs) == 1:
            parts.append(tr("{what} over the whole band").format(what=what))
        elif n == 0:
            parts.append(tr("{what} below {f} Hz").format(
                what=what, f=round(float(f[runs[1][1]]), 1)))
        elif n == len(runs) - 1:
            parts.append(tr("{what} above {f} Hz").format(what=what, f=round(float(f[i]), 1)))
        else:
            parts.append(tr("{what} between {f1} and {f2} Hz").format(
                what=what, f1=round(float(f[i]), 1), f2=round(float(f[runs[n + 1][1]]), 1)))
    return ", ".join(parts)


def spl_ceiling(freqs, spl, limits) -> dict:
    """The dB SPL at which one of the `limits` is reached, over the same `freqs` as `spl`.

    Every limit is a `(key, curve, limit, growth)`: a quantity that the drive of `spl` gives -
    an excursion in millimetres, a velocity in metres per second, the wattage in the coil - the
    value of it at which the design stops being good, and how fast it grows with the drive: one
    for what follows the pressure, two for a wattage. The model is linear, so a drive that is
    `a` times as strong gives a level that is twenty times the log of `a` higher and a wattage
    of `a` squared; from that the level of every limit follows, and the ceiling is the lowest of
    them. A design that knows no limit at all has the response itself as its ceiling.

    The keys are those the curves of a design carry: the dB SPL of the ceiling, how much more
    drive it takes to get there, which of the limits rules at every frequency and the sentence
    that says that in words.
    """
    f = np.asarray(freqs, dtype=float)
    base = np.asarray(spl, dtype=float)
    level, keys = [], []
    for key, curve, limit, growth in limits:
        if limit <= 0:
            continue
        q = np.asarray(curve, dtype=float)
        with np.errstate(divide="ignore"):
            level.append(np.where(q > 0, base + (20.0 / growth)
                                  * np.log10(limit / np.maximum(q, 1e-30)), np.inf))
        keys.append(str(key))
    if not level:
        return {"max_spl": base, "max_spl_gain": np.ones(f.shape),
                "max_spl_limit": np.full(f.shape, "", dtype=object),
                "max_spl_text": tr("no limit is known for this driver")}
    stack = np.vstack(level)
    who = np.argmin(stack, axis=0)
    top = stack[who, np.arange(f.size)]
    return {"max_spl": top,
            "max_spl_gain": np.power(10.0, 0.1 * (top - base)),
            "max_spl_limit": np.array([keys[i] for i in who], dtype=object),
            "max_spl_text": max_spl_text([keys[i] for i in who], f)}


def _max_spl(design: Design, freqs, spl, excursion, port, power, radiator_mm=None) -> dict:
    """The ceiling of a box, out of the curves that `power` watts give.

    Three limits take turns: the cone that reaches Xmax, the air of the port that reaches
    `port_vmax` - or the travel of a passive radiator that reaches its own Xmax, which is
    the same job done by a cone instead of by a duct - and the coil that reaches the rating
    of the drivers, or the wattage of the design when the user set one that is lower. A
    vented box that has no port area yet has no port limit; it gets one when the port is
    sized. Along with the keys of `spl_ceiling` this gives `max_spl_w`, the wattage that
    reaches the ceiling.
    """
    p = max(_num(power, tr("Power")), 1e-30)
    limits = []
    xmax = max(0.0, _num(design.driver.xmax, tr("Xmax")))
    if xmax > 0:
        limits.append(("excursion", excursion, xmax, 1.0))
    if design.box == "vented" and design.port_area > 0:
        limits.append(("port", port, port_vmax(design), 1.0))
    elif (design.has_radiator and design.pr_xmax > 0 and radiator_mm is not None
          and np.size(radiator_mm)):
        limits.append(("radiator", np.asarray(radiator_mm, dtype=float),
                       design.pr_xmax, 1.0))
    limits.append(("power", np.full(np.shape(spl), p), power_ceiling(design), 2.0))
    out = spl_ceiling(freqs, spl, limits)
    out["max_spl_w"] = out["max_spl_gain"] * max(_num(power, tr("Power")), 0.0)
    return out


def max_spl(design: Design, freqs=None) -> dict:
    """The loudest the design gets at every frequency, and the limit that holds it there.

    `spl` is the dB SPL at one metre of the level where the *first* limit is reached - the
    cone at Xmax, the port at its chuffing speed or the drivers at their rating, with the
    filters of the design on - `limit` says which of them rules there, `w` is the wattage
    that reaches it and `text` the sentence for the summary. A design that is not filled in
    yet gets its volume and its tuning from its alignment, like `response`, which carries the
    same curves along with its own.
    """
    r = response(design.driver, design, freqs)
    return {"freqs": r["freqs"], "spl": r["max_spl"], "w": r["max_spl_w"],
            "limit": r["max_spl_limit"], "text": r["max_spl_text"]}


def phase_delay(p, freqs) -> tuple:
    """The phase in degrees and the group delay in ms of a complex `p`ressure.

    The phase is unwrapped, so that the sign change a vented box makes at fb does not cut the
    line in half; the delay is `-d phase / d omega` of that same phase, on the grid the
    frequencies give, which is what the ear hears as the time the box adds to a transient.
    A flow is not a pressure: multiply it by `omega` first, or the delay is a period too long.
    """
    w = 2.0 * math.pi * np.maximum(np.asarray(freqs, dtype=float), 1e-9)
    ph = np.unwrap(np.angle(np.atleast_1d(np.asarray(p, dtype=complex))))
    if ph.size < 2:
        return np.degrees(ph), np.zeros(ph.shape)
    return np.degrees(ph), -np.gradient(ph, w) * 1000.0


# --------------------------------------------------------------------------
#  the alignments
# --------------------------------------------------------------------------

def sealed_volume(driver, count: int = 1, qtc: float = QTC_FLAT) -> float:
    """litre, the sealed box of `driver` (times `count`) that ends up with that Qtc.

    The box spring is in series with the suspension, so the volumes add as compliances:
    `Vb = Vas / ((Qtc/Qts)^2 - 1)`. `Vas` is that of the group, so `count` drivers need
    `count` times the volume of one. Raises ValueError when Qtc is not above the free-air
    Qts, because no box can damp the cone more than the suspension already does. A whole
    `Design` in place of the driver brings its air, its extra cone mass and its cable,
    which is what the alignment of that design has to be built on.
    """
    g = group(driver, count)
    ratio = _num(qtc, tr("Qtc")) / g["qts"]
    if ratio <= 1.0:
        raise ValueError(tr("A sealed box cannot reach Qtc {qtc}: this driver already has "
                            "Qts {qts}.").format(qtc=qtc, qts=round(g["qts"], 3)))
    return g["vas"] * 1e3 / (ratio * ratio - 1.0)


def sealed_fc(driver, count: int = 1, qtc: float = QTC_FLAT) -> float:
    """Hz, the resonance of that same sealed box; a `Design` as `driver` as in
    `sealed_volume`."""
    g = group(driver, count)
    return g["fs"] * _num(qtc, tr("Qtc")) / g["qts"]


def edge(freqs, spl, i0: int, level: float, drop: float) -> float:
    """Hz, where the curve falls `drop` dB below `level`, seen from the index `i0` down."""
    f, s = np.asarray(freqs, dtype=float), np.asarray(spl, dtype=float)
    i = min(max(int(i0), 1), len(f) - 1)
    while i > 0 and s[i] > level - drop:
        i -= 1
    if s[i] > level - drop:
        return float(f[0])                       # still above it at the left edge
    return float(np.interp(level - drop, (s[i], s[i + 1]), (f[i], f[i + 1])))


def bandwidth(design: Design, freqs=None) -> dict:
    """The low end of the box itself: `level`, `plateau`, `f3`, `f10` and the `ripple`.

    The curves here are those of the box *without* the filters: what the alignment has to
    be good at is the cabinet, and a low-pass at 100 Hz would hide what the box does.

    `plateau` is where the curve settles well above the box, `level` its highest point (a
    vented box can peak a little above the plateau), `ripple` is that peak and `f3` / `f10`
    where the curve falls 3 and 10 dB below the plateau. The alignment of a vented box is
    chosen so that the ripple stays within FLAT_RIPPLE dB, while the 3 dB down at f3 is
    what the box is there for and never counts as ripple.
    """
    if design.vb <= 0 or (design.box == "vented" and design.fb <= 0):
        design = align(design)
    d = design.with_(filters=False)
    f = np.logspace(math.log10(BAND_LO), math.log10(BAND_TOP * 2.0), 161) \
        if freqs is None else np.asarray(freqs, dtype=float)
    ud, up, u0, zb = loop_currents(d, f, 1.0)
    spl = pressure_spl(d, u0, f)
    keep = (f >= BAND_LO) & (f <= BAND_TOP)
    if not keep.any():
        keep = np.ones(f.shape, dtype=bool)
    fb_, sb_ = f[keep], spl[keep]
    top = sb_[fb_ >= np.percentile(fb_, 75)]
    plateau = float(np.median(top)) if top.size else float(np.max(sb_))
    i0 = int(np.argmax(sb_))
    return {"level": float(sb_[i0]), "plateau": plateau,
            "ripple": max(0.0, float(sb_[i0]) - plateau),
            "f3": edge(fb_, sb_, i0, plateau, 3.0),
            "f10": edge(fb_, sb_, i0, plateau, 10.0),
            "freqs": f, "spl": spl}


def power_compression(design: Design) -> dict:
    """What the coil of a design does at its full power: `db` the level it loses in the
    passband, `rise_k` how far above the air of the room the coil comes, `temp_c` that
    temperature, `over` whether it is more than the winding survives, and the `re` and
    `re_hot` of one coil.

    The dB are read over the same band in which `bandwidth` reads its plateau, with the
    filters off and on the curve of one watt: the model is linear, so the difference between
    a cold and a hot coil does not depend on the wattage. Only the temperature of the coil
    does, and that is taken at the full power of the design, shared over the drivers that
    have to carry it. A driver without a rating has nothing to heat and loses nothing; the
    same is asked of a design that does not want the heating, which is why this does not
    look at `hot_coil`.
    """
    rise = coil_rise(design.power_used / max(1, int(design.count)), design.driver.pe)
    re = _num(design.driver.re, tr("Coil resistance"))
    temp = design.air.temp_c + rise
    out = {"db": 0.0, "rise_k": rise, "temp_c": temp, "over": temp > COIL_MAX,
           "re": re, "re_hot": hot_re(re, rise)}
    if out["re_hot"] <= re:
        return out
    hot = bandwidth(design.with_(hot_coil=True))
    cold = bandwidth(design.with_(hot_coil=False))
    f = np.asarray(hot["freqs"], dtype=float)
    keep = (f >= BAND_LO) & (f <= BAND_TOP)
    if not keep.any():
        keep = np.ones(f.shape, dtype=bool)
    band = f[keep] >= np.percentile(f[keep], 75)
    lost = np.asarray(cold["spl"], dtype=float) - np.asarray(hot["spl"], dtype=float)
    out["db"] = float(np.median(lost[keep][band])) if band.any() else 0.0
    return out


def _score_flat(design: Design, band: dict) -> float:
    """How good a candidate is for the flat alignment: the smallest box that still reaches
    the low end the driver is good for.

    That is the classical aligned alignment: the smallest box whose passband stays flat
    down to about fs. Three penalties keep the answer honest: f3 may not stay above
    FLAT_TARGET times fs, the ripple may not go over FLAT_RIPPLE dB, and the port has to
    be a tube that fits in the box. Without the first the search walks away to a huge
    box, because with enough air the curve does sag less than 3 dB to well below fs -
    but nobody builds a box that size for one driver.
    """
    fs = max(design.driver.fs, 1e-6)
    vas = max(design.driver.vas, 1.0)
    out = design.vb / vas
    out += 200.0 * (max(0.0, band["f3"] - FLAT_TARGET * fs) / fs) ** 2
    out += 200.0 * max(0.0, band["ripple"] - FLAT_RIPPLE)
    if not port_fits(design):
        out += 1e5
    return out


def _score_compact(design: Design, band: dict) -> float:
    """How good a candidate is for the compact alignment: the flattest in that box.

    The port has to fit too; when the box is too small for a low tuning that alone pushes
    the search up to the tuning that is still buildable.
    """
    out = band["ripple"] + 0.01 * band["f3"]
    if not port_fits(design):
        out += 1e5
    return out


def _score_ebs(design: Design, band: dict) -> float:
    """How good a candidate is for the EBS: the lowest f3 of them all, with no peak at all.

    The EBS sits on the border: a box any bigger or a tuning any lower and the curve stops
    reaching its plateau and starts hanging under it, which is the shelf the alignment is
    named for; a box any smaller and it peaks over the plateau instead. So the search only
    has to keep the ripple away and ask for the lowest 3 dB point it can get, and it walks
    to that border by itself. The big box is the price of the alignment and not something
    to optimise away, but a score that is equal for two boxes takes the smaller one, so a
    small part of the volume is in there to keep the search from wandering off.
    """
    fs = max(design.driver.fs, 1e-6)
    out = band["f3"] / fs + 0.004 * design.vb / max(design.driver.vas, 1.0)
    out += 200.0 * max(0.0, band["ripple"] - EBS_RIPPLE)
    if not port_fits(design):
        out += 1e5
    return out


def passband_edge(band: dict, ripple: float) -> float:
    """Hz, below which the curve of `band` leaves the band of `ripple` dB around its plateau.

    Riisbo's optimisation is written on this number and not on the f3: what has to be good
    is the passband, and how far down it reaches says more about an alignment than where
    the curve happens to be three decibel under its plateau.
    """
    f = np.asarray(band["freqs"], dtype=float)
    s = np.asarray(band["spl"], dtype=float)
    keep = (f >= BAND_LO) & (f <= BAND_TOP)
    f, s = f[keep], s[keep]
    if not f.size:
        # nothing of the curve lies in the band it is measured on, which is as good as no
        # passband at all and so the worst answer, like a curve that never settles
        return float(BAND_TOP)
    bad = np.abs(s - band["plateau"]) > ripple
    if bad[-1]:
        # the curve does not settle inside the band even at the top of the band: there is
        # no passband to speak of here, which is the worst answer and not the best
        return float(f[-1])
    i = len(f)
    while i > 0 and not bad[i - 1]:
        i -= 1
    return float(f[i])


def _score_qc(design: Design, band: dict) -> float:
    """How good a candidate is for the QC: the passband that starts lowest, with the
    ripple Riisbo allowed.

    That is his optimisation ("Optimal loudspeaker systems", JAES 40 (1992)): among the
    boxes whose passband stays within the ripple, the one whose passband reaches deepest.
    The volume is not part of it - with the leakage he counted with, the answer comes out
    small on its own for a driver with a low Qts - but the port still has to fit.
    """
    fs = max(design.driver.fs, 1e-6)
    out = passband_edge(band, FLAT_RIPPLE) / fs
    out += 200.0 * max(0.0, band["ripple"] - FLAT_RIPPLE)
    if not port_fits(design):
        out += 1e5
    return out


def _search(design: Design, vbs, fbs, score, keep_vb: bool = False, make=None) -> tuple:
    """The best `(vb, fb)` on the grid, refined twice around the winner.

    With `keep_vb` the volume stays what the caller gave (the compact alignment), and only
    the tuning is refined. `make` builds the candidate of a pair; a box that tunes itself by
    something else than the two numbers - a passive radiator with its added mass - passes a
    function that fills in that number too.
    """
    make = make if make is not None else (lambda d, vb, fb: d.with_(vb=vb, fb=fb))
    best = (float(vbs[len(vbs) // 2]), float(fbs[len(fbs) // 2]), math.inf)
    for _ in range(3):
        for vb in vbs:
            for fb in fbs:
                d = make(design, vb, fb)
                try:
                    s = score(d, bandwidth(d))
                except (ValueError, ZeroDivisionError, OverflowError):
                    continue
                if s < best[2]:
                    best = (float(vb), float(fb), s)
        lo_v, hi_v = best[0] / 1.6, best[0] * 1.6
        lo_f, hi_f = max(FREQ_LO, best[1] / 1.4), best[1] * 1.4
        if not keep_vb:
            vbs = np.geomspace(lo_v, hi_v, 9)
        fbs = np.linspace(lo_f, hi_f, 9)
    return best[0], best[1]


def _table_qts(design: Design) -> float:
    """The Qts the table of this alignment is used at: that of the driver, or the nearest
    point of the range the table is published for."""
    spec = VENTED_TABLES[design.alignment]
    return min(max(float(design.driver.qts), spec["lo"]), spec["hi"])


def _search_volume(design: Design) -> float:
    """litre: the volume the search of a vented alignment spans around.

    The sealed box of Qtc 0.707 is of the right order for every vented alignment, so the
    grids of the searches are made around it. A driver whose own Qts stands higher has no
    such box - nothing damps a driver more than its own suspension - and for those the
    search starts one Vas wide, which is where a high Qts puts a low box anyway.
    """
    try:
        return sealed_volume(design, qtc=QTC_FLAT)
    except ValueError:
        return max(group(design)["vas"] * 1e3, 1.0)


# The named alignments are conditions on the response of the box, which without leakage
# is a fourth-order high-pass in u = f / fs:
#
#     |H|^2 = u^8 / (u^8 + a6 u^6 + a4 u^4 + a2 u^2 + a0)
#
# with p = 1 + (1 + alpha) / h^2, q = 1 / h^2 and
#
#     a6 = (-2 p + q / Qts^2) / q        a4 = (p^2 + 2 q - 2 q / Qts^2) / q^2
#     a2 = (-2 p + 1 / Qts^2) / q^2      a0 = 1 / q^2
#
# where alpha = Vas / Vb and h = fb / fs are the two numbers of a design. Killing the
# coefficients one by one is what the classical alignments are, and that is how the
# closed forms below are what they claim to be; tests/test_speaker_box.py writes the
# same response and checks them on it.
def _qb3_point(qts: float) -> tuple:
    """alpha = Vas / Vb and h = fb / fs of the QB3, where a6 and a4 are gone.

    The curve then hangs under its plateau the way a third-order filter does, without
    every peaking; it is the design Thiele and Small published for a driver below the
    Butterworth Qts, and at that Qts it is the Butterworth alignment itself.
    """
    h = 1.0 / (2.0 * qts * math.sqrt(2.0 * (1.0 - qts * qts)))
    return 1.0 / (2.0 * qts * qts) - h * h - 1.0, h


def _sbb4_point(qts: float) -> tuple:
    """alpha = Vas / Vb and h = fb / fs of the SBB4, where the response is the square of
    one second-order high-pass at fs with Q = 2 Qts.

    The sub boom box: box and port together do exactly what a sealed box of the same
    tuning does, only twice over, so the curve has neither peak nor dip as long as that Q
    stays at or under 1 / sqrt(2) - which is the Qts = 1 / (2 sqrt 2) of the Linkwitz-Riley
    fourth-order - and hangs a little above its plateau above it, which is why the range of
    the alignment ends not far past that point.
    """
    return 1.0 / (4.0 * qts * qts), 1.0


def _c4_point(qts: float) -> tuple:
    """alpha = Vas / Vb and h = fb / fs of the C4, from `C4_TABLE`.

    The ripple of the Chebyshev is not free: the Qts of the driver says how much of it
    the box can have, and with it the volume and the tuning, so there is nothing to
    choose here but the node of the table.
    """
    if qts <= C4_TABLE[0][0]:
        return C4_TABLE[0][1], C4_TABLE[0][2]
    for (q0, a0, h0), (q1, a1, h1) in zip(C4_TABLE, C4_TABLE[1:]):
        if qts <= q1:
            w = (qts - q0) / (q1 - q0)
            return a0 + w * (a1 - a0), h0 + w * (h1 - h0)
    return C4_TABLE[-1][1], C4_TABLE[-1][2]


def table_note(design: Design) -> str:
    """The sentence of the alignment about this driver, "" when it fits.

    A table is published for a range of Qts; outside it `_table_qts` takes the nearest
    point, which is not the design the papers describe, so that has to be said. The QC has
    a different condition to mention: Riisbo counted it in a box that is damped, and the
    cabinet of the user usually is not.
    """
    if design.alignment == "qc":
        if design.box == "vented" and design.ql_used < QL_QC:
            return tr("The QC is counted with a well-damped box, a Ql of about {ql}; in "
                      "the box of this design, with its Ql of {ql_used}, the same tuning "
                      "has more ripple.").format(ql=round(QL_QC),
                                                 ql_used=round(design.ql_used, 1))
        return ""
    spec = VENTED_TABLES.get(design.alignment)
    qts = float(design.driver.qts)
    if (spec is None or design.box != "vented" or not qts > 0.0
            or spec["lo"] <= qts <= spec["hi"]):
        return ""
    return tr("{table} is published for a Qts between {lo} and {hi}; this driver has "
              "Qts {qts}, so the nearest point of the table is used.").format(
                  table=ALIGNMENT_LABELS[design.alignment], lo=spec["lo"], hi=spec["hi"],
                  qts=round(qts, 3))


def table_point(design: Design) -> tuple:
    """litre, Hz: the volume and the tuning of the table of this alignment.

    The papers write their tables in alpha = Vas / Vb and h = fb / fs, which is what
    `_qb3_point`, `_sbb4_point` and `_c4_point` answer from the Qts of the driver; the box
    of the design is `Vas / alpha` and its tuning `h * fs`. The EBS is a condition on the
    curve instead of a formula, so it is searched with `_score_ebs`; so is the
    quasi-Chebyshev of Riisbo, which has no closed form either and is searched with
    `_score_qc` at the leakage he counted with (`QL_QC`) and the ripple he allowed, which
    is `FLAT_RIPPLE`. What a driver outside the published range of a table does to it:
    `table_note`.
    """
    g = group(design)
    if design.alignment == "qc":
        # the point of the QC is looked for in a box as leaky as Riisbo assumed, and kept
        # there: with less leakage the same box has more ripple than he counted with
        start = _search_volume(design)
        return _search(design.with_(ql=QL_QC),
                       np.geomspace(start / 12.0, start * 6.0, 15),
                       np.linspace(0.35 * g["fs"], 1.35 * g["fs"], 15), _score_qc)
    if design.alignment == "ebs":
        start = _search_volume(design)
        return _search(design, np.geomspace(start / 8.0, start * 8.0, 15),
                       np.linspace(0.2 * g["fs"], 1.05 * g["fs"], 15), _score_ebs)
    qts = _table_qts(design)
    alpha, h = {"qb3": _qb3_point, "sbb4": _sbb4_point,
                "c4": _c4_point}[design.alignment](qts)
    return g["vas"] * 1e3 / alpha, g["fs"] * h


def _tuned_passive(design: Design, vb: float, fb: float) -> Design:
    """litre and Hz: the box of `vb` with the grams on the radiator that tune it to `fb`.

    Mass is the only thing a designer can add to a radiator, so a tuning under the free
    tuning of the radiator itself cannot be had and is left at what the radiator gives; see
    `pr_added_for`. `fb` of the answer is the tuning that was really reached.
    """
    d = design.with_(vb=vb, pr_added=0.0)
    d = d.with_(pr_added=pr_added_for(d, fb))
    return d.with_(fb=d.pr_fb)


def _align_passive(design: Design) -> Design:
    """A copy of a passive `design` with its volume and its grams filled in.

    The box of a radiator is aligned like a vented one - the same searches, the same tables -
    because a radiator is a duct whose mass is weighed out instead of sawn: see `radiator`.
    So the tuning the alignment asks for is reached with the grams of `pr_added` and the
    volume stays the number the search picked. "manual" keeps the volume the user filled in
    and only weighs out the mass; a passive box without the data of a radiator has nothing to
    tune and is aligned as the sealed box it sounds like.
    """
    d = design
    if not d.has_radiator:
        # nothing to weigh out: without the data of a radiator the box is a sealed one, and
        # it stays a passive box so that the dialog keeps the page the user chose
        return align(d.with_(box="sealed")).with_(box="passive")
    if d.alignment == "manual" and d.vb > 0:
        return _tuned_passive(d, d.vb, d.fb if d.fb > 0 else group(d)["fs"])
    if d.alignment in VENTED_TABLES or d.alignment == "qc":
        return _tuned_passive(d, *table_point(d))
    start = _search_volume(d)
    fs = group(d)["fs"]
    if d.alignment == "compact":
        vb = d.vb if d.vb > 0 else start
        _, fb = _search(d.with_(vb=vb), np.array([vb]),
                        np.linspace(0.35 * fs, 1.3 * fs, 15), _score_compact,
                        keep_vb=True, make=_tuned_passive)
    else:
        vb, fb = _search(d, np.geomspace(start / 12.0, start * 6.0, 15),
                         np.linspace(0.35 * fs, 1.3 * fs, 15), _score_flat,
                         make=_tuned_passive)
    return _tuned_passive(d, vb, fb)


def align(design: Design) -> Design:
    """A copy of `design` with the volume and the tuning filled in by its alignment.

    Sealed: the box of `qtc`. Vented and "flat": the smallest box whose passband stays
    within FLAT_RIPPLE dB down to about fs, which is the classical aligned alignment.
    Passive: the same search and the same tables, with the tuning reached by the grams on
    the radiator; see `_align_passive`.
    "qb3", "sbb4", "c4", "ebs" and "qc": the volume and the tuning of the table of that
    named design, see `VENTED_TABLES` and `table_point`. "compact": the volume the user
    filled in (or the flat one when that is still empty)
    with the tuning that makes the response as flat as it can be. "manual" keeps what is
    there and only fills in the blanks, starting from the flat alignment; `clamp` has
    already guaranteed that a manual design has both numbers.

    A vented design with no port area gets one from `default_port_area`, so that the
    velocity in the port and the pipe resonance can be checked right away.
    """
    d = clamp(design)
    if d.box == "sealed":
        qtc = d.qtc if d.qtc > 0 else QTC_FLAT
        return d.with_(vb=sealed_volume(d, qtc=qtc),
                       fb=sealed_fc(d, qtc=qtc))
    if d.box == "passive":
        return _align_passive(d)
    if d.alignment == "manual" and d.vb > 0 and d.fb > 0:
        return d.with_(port_area=d.port_area or default_port_area(d))
    if d.alignment in VENTED_TABLES or d.alignment == "qc":
        # a named design keeps the volume and the tuning of its table; a tuning raised for
        # the port would not be that alignment any more, so a port it cannot hold is
        # refused here, as with the flat alignment, and the advice offers the ports that fit
        vb, fb = table_point(d)
        filled = d.with_(vb=vb, fb=fb)
        return filled.with_(port_area=filled.port_area or default_port_area(filled))
    start = _search_volume(d)
    fs = group(d)["fs"]
    if d.alignment == "compact":
        vb = d.vb if d.vb > 0 else start
        _, fb = _search(d.with_(vb=vb), np.array([vb]),
                        np.linspace(0.35 * fs, 1.3 * fs, 15), _score_compact,
                        keep_vb=True)
        filled = d.with_(vb=vb, fb=fb)
    else:
        vb, fb = _search(d, np.geomspace(start / 12.0, start * 6.0, 15),
                         np.linspace(0.35 * fs, 1.3 * fs, 15), _score_flat)
        filled = d.with_(vb=vb, fb=fb)
    filled = filled.with_(port_area=filled.port_area or default_port_area(filled))
    if d.alignment != "compact":
        # the flat alignment is the flat one: a tuning raised for the port would give that
        # up, so a port it cannot hold is refused and the advice offers the ports that fit
        return filled
    return _buildable_tuning(filled, keep_area=design.port_area > 0)


def _refused(design: Design) -> bool:
    """Whether the cabinet of this design leaves its duct out because it cannot hold it."""
    try:
        return cabinet(design)["port_layout"] == "refused"
    except (ValueError, ZeroDivisionError, OverflowError):
        return True


def _buildable_tuning(design: Design, keep_area: bool = False) -> Design:
    """The design, tuned up just as far as its duct needs to be built in its own cabinet.

    The search of the alignments only has an estimate of the room a port gets; the cabinet
    knows. A tuning that the cabinet has to refuse leaves a box without its port, so an
    automatic alignment takes the lowest tuning above it whose duct is built - a port is
    shorter the higher it is tuned, so halving finds it. When even `TUNE_MAX` does not help,
    the design stays as it was and the advice says what does fit."""
    if design.box != "vented" or not _refused(design):
        return design

    def tuned(fb: float) -> Design:
        d = design.with_(fb=fb)
        return d if keep_area else d.with_(port_area=default_port_area(d.with_(port_area=0.0)))

    # no further than half again the tuning or 1.6 fs: a sub tuned far above its own
    # resonance is not this design any more, and the advice offers the ports that do fit
    fs = group(design)["fs"]
    lo, hi = float(design.fb), min(TUNE_MAX, max(1.5 * float(design.fb), 1.6 * fs))
    if _refused(tuned(hi)):
        return design
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        if _refused(tuned(mid)):
            lo = mid
        else:
            hi = mid
        if hi - lo < 0.25:
            break
    return tuned(round(hi, 1) if not _refused(tuned(round(hi, 1))) else hi)


# --------------------------------------------------------------------------
#  the port
# --------------------------------------------------------------------------

#: mm2, the smallest area of one port that is still worth building
PORT_AREA_MIN = 150.0


def port_flow_peak(design: Design, freqs=None) -> float:
    """m3/s, the peak volume velocity through the port at the power of the design.

    This does not depend on the area or the shape of the port: fb and Vb fix `Leff / Ap`
    (that is all the Helmholtz tuning says) and Qp keeps the loss of the air the same
    fraction of that mass, so the flow is the same for every shape. Only the velocity in
    it changes, and that is the flow divided by the area.
    """
    d = design if design.port_area > 0 else design.with_(port_area=1000.0)
    if d.vb <= 0 or (d.box == "vented" and d.fb <= 0):
        d = align(d)
    f = frequencies(121) if freqs is None else np.asarray(freqs, dtype=float)
    ud, up, u0, zb = loop_currents(d, f, d.power_used)
    return float(np.max(np.abs(up))) if up.size else 0.0


def port_vmax(design: Design) -> float:
    """m/s, the air speed this design's port may carry: more for a tube that flares."""
    if design.port_kind == "round" and design.printed_port and FLARE_GROW > 0.0:
        return PORT_VMAX_FLARED
    return PORT_VMAX


def default_port_area(design: Design) -> float:
    """mm2 of one port, so that the peak air speed stays below `port_vmax` at the power.

    `port_flow_peak` is the RMS flow; the velocity in the port is that of the peak of the
    wave, so sqrt(2). The speed is held a bit under the limit (0.8) because the model is
    linear and a real port starts to chuff a little before the number says so.
    """
    peak = port_flow_peak(design)
    n = max(1, design.port_count)
    total = math.sqrt(2.0) * peak / (port_vmax(design) * 0.8) if peak > 0 else 0.0
    return max(PORT_AREA_MIN, total * 1e6 / n)


def flare_profile(r_in: float, grow: float) -> tuple:
    """(length, radius at depth) of one flared end of a printed tube, in mm.

    The bore of radius `r_in` widens by `grow` towards the mouth: first along a circle of the
    radius of the bore that leaves the wall tangentially, then straight at `PRINT_SLOPE` (45
    degrees) once the circle is that steep, so neither end of a tube that stands on its flange
    hangs further out than a printer can print. `radius(s)` is the radius at `s` mm from the
    mouth into the tube; it is `r_in + grow` at the mouth and `r_in` from `length` on.
    """
    r_in = max(1e-6, float(r_in))
    grow = max(0.0, float(grow))
    slope = math.radians(PRINT_SLOPE)
    arc_rise = r_in * (1.0 - math.cos(slope))
    if grow <= arc_rise:                                # the circle alone reaches it
        theta = math.acos(max(-1.0, 1.0 - grow / r_in)) if grow > 0 else 0.0
        arc_len, cone = r_in * math.sin(theta), 0.0
    else:
        arc_len, cone = r_in * math.sin(slope), grow - arc_rise
    length = arc_len + cone

    def radius(s: float) -> float:
        t = length - min(max(float(s), 0.0), length)     # from where the widening starts
        if t <= arc_len:
            return r_in + r_in - math.sqrt(max(0.0, r_in * r_in - t * t))
        return r_in + min(grow, r_in * (1.0 - math.cos(math.asin(min(1.0, arc_len / r_in))))
                          + (t - arc_len))
    return length, radius


def _flare_mass(r_in: float, grow: float, n: int = 96) -> tuple:
    """(length mm, integral of dz / A over one flared end in 1/m, mouth radius mm)."""
    length, radius = flare_profile(r_in, grow)
    if length <= 0.0:
        return 0.0, 0.0, r_in
    s = np.linspace(0.0, length, n + 1)
    inv = 1.0 / (math.pi * (np.array([radius(x) for x in s]) * 1e-3) ** 2)
    ds = np.diff(s * 1e-3)                                      # trapezoids by hand: numpy
    return length, float(np.sum(0.5 * (inv[1:] + inv[:-1]) * ds)), radius(0.0)   # >= 1.26


def _flared(leff: float, area: float, grow: float) -> dict:
    """The straight middle and the two flared ends of a printed tube with this acoustic mass.

    The Helmholtz tuning only asks for the mass of the air in the port, `rho Leff / Ap`. A
    tube whose ends widen holds less mass per millimetre there, so it has to be a little
    longer than a straight one: the middle is what is left of `Leff / Ap` after the two ends
    and the end corrections of their (wider) mouths. A port too short to carry the whole
    widening gets a smaller one, down to none.
    """
    r_in = math.sqrt(area / math.pi) * 1000.0                   # mm
    target = leff / area                                        # 1/m, Leff / Ap
    while grow > 1e-3:
        g = grow * r_in
        lf, mass, r_m = _flare_mass(r_in, g)
        a_m = math.pi * (r_m * 1e-3) ** 2
        ends = (END_BAFFLE + END_FREE) * (r_m * 1e-3) / a_m
        middle = (target - 2.0 * mass - ends) * area * 1000.0  # mm of straight bore
        if middle >= 0.0:
            return {"grow": g, "length": lf, "middle": middle, "mouth": 2.0 * r_m,
                    "lphys": middle + 2.0 * lf}
        grow *= 0.5
    # too short for any widening: the straight tube, as a bought one would be
    straight = (target * area - (END_BAFFLE + END_FREE) * r_in * 1e-3) * 1000.0
    return {"grow": 0.0, "length": 0.0, "middle": max(0.0, straight), "mouth": 2.0 * r_in,
            "lphys": max(0.0, straight)}


def port_clear(port: dict, mouth: dict = None) -> float:
    """mm, the room the free end of this duct keeps to the back wall.

    At least `PORT_BACK`, and at least `PORT_CLEAR` of the opening of that end: the flared
    mouth of a printed tube, the bore of a bought one, the narrow side of a slot or the leg of
    a corner port."""
    if port is None:
        return PORT_BACK
    end = float(port.get("end", 0.0))
    if mouth is not None and mouth.get("kind") in ("slot", "corners"):
        end = float(mouth["narrow"])
    return max(PORT_BACK, PORT_CLEAR * end)


def port_of(design: Design, freqs=None) -> dict:
    """The port of a design as something you can build: area, length and its limits.

    For a given tuning and volume the Helmholtz equation only fixes the ratio
    `Leff / Ap`, so a wider port needs a longer tube. `leff` is the length of the air
    column with both mouths included (`k` times the equivalent radius, see PORT_KINDS),
    `lphys` what is left to build. `pipe` is the note the tube itself resonates on, half a
    wavelength: it has to stay well above the low-pass, or the compression driver or the
    horn will hear it.
    """
    d = design
    if d.box != "vented":
        raise ValueError(tr("A sealed box has no port."))
    if d.vb <= 0 or d.fb <= 0:
        raise ValueError(tr("The volume and the tuning of the box must be filled in "
                            "before the port can be sized."))
    if d.port_area <= 0:
        d = d.with_(port_area=default_port_area(d))
    e = elements(d)
    kind = PORT_KINDS[d.port_kind]
    n = max(1, int(d.port_count))
    area = d.port_area * 1e-6                       # mm2 -> m2, one port
    total = max(area * n, 1e-9)
    leff = e["map"] * total / d.rho                 # m, Map = rho Leff / Ap
    r_eq = math.sqrt(area / math.pi)
    lphys = leff - float(kind["k"]) * r_eq
    f = frequencies(121) if freqs is None else np.asarray(freqs, dtype=float)
    ud, up, u0, zb = loop_currents(d, f, d.power_used)
    vpeak = math.sqrt(2.0) * float(np.max(np.abs(up))) / total if up.size else 0.0
    out = {"kind": d.port_kind, "label": str(kind["label"]), "count": n,
           "area": d.port_area, "area_total": d.port_area * n,
           "leff": leff * 1000.0, "lphys": max(0.0, lphys) * 1000.0,
           "end_correction": float(kind["k"]) * r_eq * 1000.0,
           "velocity": vpeak, "flow_peak": float(np.max(np.abs(up))) if up.size else 0.0,
           "note": str(kind["note"])}
    if d.port_kind == "round":
        out["diameter"] = 2.0 * math.sqrt(area / math.pi) * 1000.0
        out["end"] = out["diameter"]
        if d.printed_port:
            fl = _flared(leff, area, FLARE_GROW)
            lphys = fl["lphys"] * 1e-3
            out["lphys"] = fl["lphys"]
            out["flare"] = fl
            # the gap round a wider mouth passes the flow of the bore sooner: what counts is
            # the gap against the bore, pi D_mouth h = pi D_bore^2 / 4, so the end that needs
            # room is D_bore^2 / D_mouth wide
            out["end"] = out["diameter"] ** 2 / max(fl["mouth"], 1e-6)
    elif d.port_kind == "slot":
        wide = min(80.0, math.sqrt(area * 1e6))     # the narrow side of the slot, mm
        out["width"] = wide
        out["height"] = d.port_area / max(wide, 1.0)
        out["end"] = wide
    else:                            # a right triangle in the corner: legs L, area L^2/2
        leg = math.sqrt(2.0 * d.port_area)
        out["width"] = leg
        out["height"] = leg
        out["end"] = leg
    out["pipe"] = d.c / (2.0 * max(lphys, 1e-3)) if lphys > 0 else float("inf")
    return out


def pipe_limit(design: Design) -> float:
    """Hz, the lowest port resonance that is still safe: above the low-pass and above 400."""
    lp = design.lowpass_used
    return max(PIPE_FACTOR * lp if lp > 0 else 0.0, PIPE_FLOOR)


#: the golden ratio: the cabinet of part 3 is `GOLDEN` as high as it is wide and
#: `1 / GOLDEN` as deep as it is wide, so h : w : d = 1.618 : 1 : 0.618
GOLDEN = 1.618
#: how many times the depth of the cabinet a folded port can be
PORT_FOLD = 2.5
#: how the duct of a vented box stands in the cabinet - see `_port_plan`: "straight" to the
#: back wall, "folded" up the inside of the back wall, "deeper" in a cabinet that was made
#: deep enough for it, and "refused" when no cabinet of this volume can hold it
PORT_LAYOUTS = ("straight", "folded", "deeper", "refused")
#: what `PORT_LAYOUTS` means, as one short sentence for the summary of the dialog
PORT_LAYOUT_LABELS = {
    "straight": tr("straight to the back wall"),
    "folded": tr("along the bottom and up the inside of the back wall"),
    "deeper": tr("straight in a cabinet that is deep enough"),
    "refused": tr("too long for this cabinet"),
}
#: how much bigger the air of the box may be than the alignment asked for when the cabinet
#: is made deeper for a duct: the duct takes its room out of the front, so a deeper cabinet
#: costs nothing extra as long as the drivers still fit on it. When they do not - the front
#: is already as small as the driver and the mouth allow - the only way to a deeper box is
#: a bigger box, and that is the duct that is refused instead; see `port_options` for what
#: fits in its place
VOLUME_DEEP = 0.01
#: Hz, how far `port_options` is willing to raise the tuning to make a tube that fits:
#: above that the box is no longer a subwoofer but a midband with a hole in it
TUNE_MAX = 120.0


def max_port_length(design: Design) -> float:
    """mm, the longest port this box can hold, straight or folded along the walls.

    The exact answer needs the panels of part 3; the alignment search runs before there is
    a box, so this estimates the size from the volume: the deepest side of a cabinet in the
    golden ratio is `GOLDEN` times the side of a cube of the same volume. `cabinet` builds
    every duct of a normal box in full - it folds a slot up the back wall or makes the box
    deeper - so this is only the guard rail of the search, which keeps it from running away
    to a tuning that nobody can build.
    """
    vb = max(_num(design.vb, "Vb"), 0.1) * 1e-3            # litre -> m3
    side = 1000.0 * vb ** (1.0 / 3.0)
    return PORT_FOLD * GOLDEN * side


def port_fits(design: Design, port: dict = None) -> bool:
    """Whether the port of this design is a tube that exists.

    The Helmholtz equation ties the length of the port to its area (`Leff / Ap` is fixed
    by the tuning and the volume), so a big box with a low tuning needs a port that is
    kilometres long when the area is only what the air speed allows. That is what this
    catches; it is also why the flat alignment does not simply run away to the biggest
    box with the lowest tuning.
    """
    if design.box != "vented":
        return True
    p = port if port is not None else port_of(design)
    return 0.0 < p["lphys"] <= max_port_length(design)


def port_advice(design: Design, fb_measured: float) -> dict:
    """What to do with the port of a box that was built as `design` but tunes to `fb_measured`.

    The Helmholtz tuning follows the effective length of the port as `fb ~ 1/sqrt(Leff)`, so
    the effective length that would give the design's tuning is the one that is there times
    `(fb_measured / fb) ** 2`; the physical length changes by the same amount, because the
    mouths of the tube stay as they are. `change_mm` is negative when the port has to be
    shorter, and `too_short` / `too_long` say when the tube that comes out of it is not one a
    box of this volume can hold.
    """
    if design.box != "vented":
        raise ValueError(tr("A sealed box has no port."))
    fb = _num(fb_measured, tr("Measured tuning"))
    if fb <= 0.0:
        raise ValueError(tr("The measured tuning must be a frequency above zero."))
    p = port_of(design)            # says itself when the volume or the tuning is not filled in
    leff = float(p["leff"])        # mm, the air column of the tube that was built
    lphys = float(p["lphys"])
    change = leff * (fb / float(design.fb)) ** 2 - leff
    lphys_new = lphys + change
    return {"fb_measured": fb, "fb_design": float(design.fb), "lphys_built": lphys,
            "lphys_new": lphys_new, "change_mm": change,
            "too_short": lphys_new <= 0.0,
            "too_long": lphys_new > max_port_length(design)}


def port_warnings(design: Design, cab: dict = None) -> list:
    """What is wrong with the port of this design, as sentences for the dialog.

    The numbers are those of the duct that is really drawn - the port of `cabinet`, and so
    of the same design the summary shows - because two sentences about two lengths of tube
    are not an answer. A duct that is refused is built nowhere: that is the one thing worth
    saying about it, and it comes as a single sentence with the ports that do fit here.

    `cab` is the cabinet of this design, for a caller that already has it.
    """
    if design.box != "vented":
        return []
    cab = cabinet(design) if cab is None else cab
    d, p = cab["design"], cab["port"]
    if p is None:
        return []
    if cab["port_layout"] == "refused":
        return [_port_advice(d, p, cab)]
    out = []
    if p["velocity"] > port_vmax(d):
        out.append(tr("The air in the port goes {v} m/s; that is over {max} m/s and will "
                      "chuff. Make the port bigger or add one.").format(
                          v=round(p["velocity"], 1), max=port_vmax(d)))
    if p["lphys"] <= 0:
        out.append(tr("With this area the port would have to be shorter than the air at "
                      "its mouths: the tuning of {fb} Hz cannot be reached with a {kind} "
                      "port here.").format(fb=round(d.fb, 1),
                                           kind=str(PORT_KINDS[d.port_kind]["label"])))
    elif p["pipe"] < pipe_limit(d):
        out.append(_pipe_advice(d, p))
    if port_vmax(d) * 0.9 < p["velocity"] <= port_vmax(d):
        # the alignment itself aims at 0.8 of the maximum (see `port_area_for`), so the
        # warning may not fire on that same number - only a little above it
        out.append(tr("The air in the port almost reaches {max} m/s.").format(
            max=port_vmax(d)))
    return out


def _pipe_fix(design: Design, limit: float, field: str, far: float):
    """A copy of `design` whose port rings at or above `limit` Hz, closest to what it is now.

    `field` is moved from what it is to `far` - the mouth down to a tenth (`port_area`) or
    the tuning up to its top (`fb`) - and both shorten the tube, so the note of it rises
    along the way and a bisection finds where it crosses `limit`. None when `far` is not
    enough either, or when there is nowhere to go.

    An area of 0 means "what the tuning needs", so the bisection starts from the area the
    port really has; from 0 itself the note would first fall and only then rise.
    """
    built = port_of(design)
    lo = float(built["area"]) if field == "port_area" else float(getattr(design, field))
    hi = float(far)
    if hi == lo or port_of(design.with_(**{field: hi}))["pipe"] < limit:
        return None
    for _ in range(12):                      # the same bisection as in `port_options`
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if port_of(design.with_(**{field: mid}))["pipe"] >= limit \
            else (mid, hi)
    return design.with_(**{field: hi})


def _pipe_advice(design: Design, port: dict) -> str:
    """One sentence about a port that is long enough to ring under the low-pass.

    The tube of `lphys` mm rings at half a wavelength over its length, and the only thing
    that takes that note away is the low-pass - which has barely begun at its own corner. So
    what counts is how many times above the corner the note is; under `pipe_limit` the
    filter is not there yet and the horn or the driver hears the tube. A steeper low-pass
    leaves the note where it is but damps what is left of it.

    What really moves the note up is the same equation that makes a port chuff: the
    Helmholtz equation ties the length of the tube to its mouth, so a *smaller* mouth is a
    shorter tube, and so is a higher tuning. A bigger mouth makes the tube longer and the
    note comes closer, which is why nothing here offers that. The smaller mouth is only
    offered while its air speed stays within `PORT_VMAX`, and that speed is said with it;
    the sentence about chuffing stands above this one.
    """
    lp, limit = design.lowpass_used, pipe_limit(design)
    if lp > 0:
        out = tr("The port is {len} mm long, so the tube itself rings at {pipe} Hz; the "
                 "low-pass of {lp} Hz is only {times} times below that and has barely begun "
                 "there, so it does not damp the ringing. A steeper low-pass does.").format(
                     len=round(port["lphys"]), pipe=round(port["pipe"]),
                     times=round(port["pipe"] / lp, 1), lp=round(lp))
    else:
        out = tr("The port is {len} mm long, so the tube itself rings at {pipe} Hz; a port "
                 "should stay above {need} Hz, and without a low-pass nothing damps the "
                 "ringing.").format(len=round(port["lphys"]), pipe=round(port["pipe"]),
                                    need=round(limit))
    small = _pipe_fix(design, limit, "port_area", 0.1 * max(port["area"], PORT_AREA_MIN))
    q = port_of(small) if small is not None else None
    if q is not None and q["velocity"] <= port_vmax(small):
        return out + " " + tr("A mouth of {area} cm2 shortens the tube to {len} mm and lifts "
                             "the note to {pipe} Hz, with the air at {v} m/s.").format(
                                 area=round(small.port_area / 100.0, 1),
                                 len=round(q["lphys"]), pipe=round(q["pipe"]),
                                 v=round(q["velocity"], 1))
    high = _pipe_fix(design, limit, "fb", TUNE_MAX)
    if high is not None:
        r = port_of(high)
        return out + " " + tr("Only a higher tuning is short enough here: {fb} Hz brings the "
                             "tube to {len} mm and the note to {pipe} Hz.").format(
                                 fb=round(high.fb), len=round(r["lphys"]),
                                 pipe=round(r["pipe"]))
    return out + " " + tr("Only a smaller mouth or a higher tuning lifts the note; a bigger "
                         "mouth makes the tube longer, not shorter.")


def _port_layout(design: Design) -> tuple:
    """What `_port_fit` says about a design, with the driver numbers filled in around it.

    `cabinet` wants the whole box, `port_options` only needs to know how the duct stands in
    it; this is the same geometry without cutting panels.
    """
    d = clamp(design)
    if d.vb <= 0.0 or (d.box == "vented" and d.fb <= 0.0):
        d = align(d)
    p = port_of(d) if d.box == "vented" else None
    return _port_fit(d, p, driver_layout(d, port=p),
                     driver_displacement(d.driver) * d.count,
                     min(BRACE_MAX, max(0.0, d.extra)) / 100.0,
                     _num(d.driver.depth, tr("Depth")) + DRIVER_CLEAR)


def _port_candidates() -> list:
    """(kind, count) of every port a wooden cabinet allows: see the counts of `PORT_KINDS`."""
    out = []
    for kind in PORT_KINDS:
        lo, hi = PORT_KINDS[kind]["count"]
        out += [(kind, n) for n in range(int(lo), int(hi) + 1)]
    return out


def port_options(design: Design) -> list:
    """The ports that do fit in this cabinet, as designs the user can switch to.

    A duct that is too long is not helped by a *bigger* port: the Helmholtz equation ties
    `Leff / Ap` to the volume and the tuning, so a wider mouth only makes the tube longer
    still. What does help is another shape - a slot lies along the bottom and folds up the
    inside of the back wall, where a round tube can only run straight - a higher tuning,
    which shortens the tube, or, for round tubes, more of them at a smaller diameter, which
    asks less of the baffle. This walks those choices and keeps what really fits: every
    option is measured with the same geometry as `cabinet`, so what it promises is what is
    built.

    The area stays within what the air speed allows - see `default_port_area` - because a
    port that fits but chuffs at full power is no improvement, and it is never more than the
    area the alignment aims at: beyond that a bigger mouth only buys a longer tube. Each
    answer is a `design` with the fields to switch to, the numbers of the port that comes
    out of it and the `text` to say it in a sentence, widest port first. An empty list means
    that nothing fits this cabinet at this tuning.
    """
    d = clamp(design)
    if d.box != "vented" or d.vb <= 0.0 or d.fb <= 0.0:
        return []
    peak = port_flow_peak(d)
    if peak <= 0.0:
        return []
    least = math.sqrt(2.0) * peak / PORT_VMAX * 1e6        # mm2, total over all ports
    most = least / 0.8                # the area `default_port_area` aims at: the largest
    here = (d.port_kind, max(1, int(d.port_count)))        # the port that is refused here

    def of(kind: str, n: int, total: float) -> Design:
        """this design with `total` mm2 of free area over `n` ports of `kind`"""
        return d.with_(port_kind=kind, port_count=n, port_area=total / max(1, n))

    def stands(kind: str, n: int, total: float) -> str:
        return _port_layout(of(kind, n, total))[3]

    out = []
    for kind, n in _port_candidates():
        if (kind, n) == here or stands(kind, n, least) == "refused":
            continue        # the port of this design, or one too long at any sane area
        if stands(kind, n, most) != "refused":
            total = most
        else:
            lo, hi = least, most        # the biggest area of this shape that still fits
            for _ in range(8):
                mid = math.sqrt(lo * hi)
                if stands(kind, n, mid) == "refused":
                    hi = mid
                else:
                    lo = mid
            total = lo
        cand = of(kind, n, total)
        p, layout = port_of(cand), stands(kind, n, total)
        out.append({"design": cand, "kind": kind, "count": n, "layout": layout,
                    "area": round(p["area"]), "total": round(p["area_total"]),
                    "diameter": round(p.get("diameter", 0.0)), "fb": round(cand.fb, 1),
                    "length": round(p["lphys"]), "velocity": round(p["velocity"], 1),
                    "tune": False,
                    "text": _port_option_text(kind, n, p, layout == "folded")})
    now = port_of(d)
    fb = 0.0
    if now["velocity"] <= port_vmax(d):
        # only worth offering when the area is right and it is the length that is the
        # problem: a higher tuning makes the tube shorter, see `port_of`
        def short_enough(freq: float) -> bool:
            return _port_layout(d.with_(fb=freq))[3] != "refused"
        if not short_enough(d.fb) and short_enough(TUNE_MAX):
            lo, hi = d.fb, TUNE_MAX
            for _ in range(9):
                mid = 0.5 * (lo + hi)
                lo, hi = (lo, mid) if short_enough(mid) else (mid, hi)
            fb = float(math.ceil(hi))
    if fb > 0.0:
        cand = d.with_(fb=fb)
        p, layout = port_of(cand), _port_layout(cand)[3]
        out.append({"design": cand, "kind": cand.port_kind, "count": cand.port_count,
                    "layout": layout, "area": round(p["area"]),
                    "total": round(p["area_total"]),
                    "diameter": round(p.get("diameter", 0.0)), "fb": round(fb, 1),
                    "length": round(p["lphys"]), "velocity": round(p["velocity"], 1),
                    "tune": True,
                    "text": tr("or tune the box {f} Hz or higher, so that the tube is short "
                               "enough").format(f=round(fb))})
    out.sort(key=lambda o: (o["tune"], -o["total"]))
    return out


def _port_option_text(kind: str, count: int, port: dict, folded: bool) -> str:
    """One option of `port_options`, as a piece of a sentence."""
    if kind == "round":
        text = (tr("a round tube of {d} mm") if count == 1 else
                tr("{n} round tubes of {d} mm")).format(n=count,
                                                        d=round(port["diameter"]))
    elif kind == "slot":
        text = tr("a slot port of {a} mm2").format(a=round(port["area_total"]))
        if folded:
            text += " " + tr("(it folds up the inside of the back wall)")
    else:
        text = tr("corner ports of {a} mm2, one in every corner").format(
            a=round(port["area_total"]))
    return text + tr(", with the air at {v} m/s").format(v=round(port["velocity"], 1))


def _port_advice(design: Design, port: dict, cab: dict) -> str:
    """One sentence about a duct that is not built here, with what does fit in its place.

    Only what fits is offered, and nothing is said about folding that cannot fold: a round
    tube or a corner port runs straight to the back wall and stays there.
    """
    opts = port_options(design)
    texts = [str(o["text"]) for o in opts if not o["tune"]]
    tune = [o for o in opts if o["tune"]]
    if texts:
        what = "; ".join(texts + [str(o["text"]) for o in tune])
    elif tune:                                 # only a higher tuning helps: no "or" in front
        what = tr("tune the box {f} Hz or higher, so that the tube is short enough").format(
            f=round(tune[0]["fb"]))
    else:
        what = tr("nothing fits here, so the only way is a bigger cabinet or no port at all")
    fold = (tr(", even when the tube folds back")
            if port["kind"] == "slot" and design.port_side == "bottom" else "")
    if not _mouth_fits(design, port, cab["inner"]):
        need = _baffle_need(design, port, cab["inner"])   # the baffle this mouth is cut in
        return tr("There is no room on the baffle for the mouth of this port: it needs {w} x "
                  "{h} mm and the front of this cabinet is {fw} x {fh} mm. Nothing of it is "
                  "built. What fits in its place: {what}.").format(
                      w=round(need[0]), h=round(need[1]), fw=round(cab["inner"][0]),
                      fh=round(cab["inner"][2]), what=what)
    return tr("The port is {len} mm long and the cabinet can hold at most {room} mm{fold}; "
              "nothing of it is built. What fits in its place: {what}.").format(
                  len=round(port["lphys"]), room=round(cab["port_room"]), fold=fold,
                  what=what)


# --------------------------------------------------------------------------
#  the cabinet
# --------------------------------------------------------------------------

#: mm, how much bigger than the seat a driver hole is cut, so the frame slides in
CUT_CLEAR = 1.0
#: mm on the diameter, so a bolt still fits through its hole in the baffle
BOLT_CLEAR = 1.5
#: %, the most that bracing and damping may take of the box
BRACE_MAX = 90.0
#: mm, the widest a slot mouth is made; a wider mouth is spread over more height
SLOT_MAX = 80.0
#: dB, how far the datasheet sensitivity may stand from the model before the dialog says so
SENS_TOL = 10.0
#: the panels of the cabinet, in the order in which `boxgen.box_panels` gives them
PANELS = ("bottom", "front", "back", "left", "right", "lid")
#: mm, the room the coupling chamber leaves between the front driver and the plate of the
#: second one, and the smallest chamber that can still be built
ISOBARIC_CLEAR, ISOBARIC_MIN = 12.0, 20.0
#: the part of the depth of a driver that is its cone: in a face-to-face pair the cones face
#: each other, so this is the room the two of them need between them
CONE_PART = 0.4


def driver_displacement(driver: Driver) -> float:
    """litre, the volume one driver takes out of the box.

    The driver itself knows: what the datasheet gives (`displacement`), or an estimate from
    the seat and the mounting depth when it does not - see `Driver.volume_displaced`.
    """
    return max(0.0, float(driver.volume_displaced))


def isobaric_plate_size(design: Design) -> float:
    """mm, the square plate one driver of an isobaric pair sits on."""
    return _driver_od(clamp(design).driver) + 2.0 * BAFFLE_MARGIN


def chamber_depth(design: Design) -> float:
    """mm, the room from the inside of the baffle to the plate of the second driver."""
    d = clamp(design)
    if d.isobaric == "off":
        return 0.0
    depth = max(0.0, _num(d.driver.depth, tr("Depth")))
    if d.isobaric == "face_to_face":
        need = 2.0 * CONE_PART * depth + ISOBARIC_CLEAR
    else:
        need = depth + ISOBARIC_CLEAR
    return max(ISOBARIC_MIN, need)


def pair_depth(design: Design) -> float:
    """mm, the room an isobaric pair needs behind the baffle: the coupling chamber, the plate
    and the second driver on it, with `DRIVER_CLEAR` around it."""
    d = clamp(design)
    if d.isobaric == "off":
        return 0.0
    depth = max(0.0, _num(d.driver.depth, tr("Depth")))
    return chamber_depth(d) + max(depth, d.thickness) + DRIVER_CLEAR


def isobaric_volume(design: Design) -> float:
    """litre, the coupling chamber of an isobaric pair that is not the air of the box."""
    d = clamp(design)
    if d.isobaric == "off":
        return 0.0
    size = isobaric_plate_size(d)
    chamber = size * size * chamber_depth(d) * 1e-6 * max(1, d.count)
    return max(0.0, chamber - driver_displacement(d.driver) * d.cones)


def isobaric_plate_volume(design: Design) -> float:
    """litre, the wood of the plates on which the second drivers sit."""
    d = clamp(design)
    if d.isobaric == "off":
        return 0.0
    size = isobaric_plate_size(d)
    seat = max(1.0, _num(d.driver.cutout, tr("Cutout")) + CUT_CLEAR)
    area = max(0.0, size * size - math.pi * seat * seat / 4.0)
    return area * d.thickness * 1e-6 * max(1, d.count)


def port_mouth(design: Design, port: dict = None, inner=None) -> dict:
    """The mouth of the port as it is cut in a panel: the shape, the size and the panel.

    The area of one mouth follows from the port (`port_of`); the shape is what a wooden
    cabinet allows: a round tube is a circle, a slot a rectangle that lies on its side
    along the bottom or along one side of the baffle, and a corner port a right triangle
    with both legs against the walls, one in every corner. Every mouth is cut in the
    baffle - the slot too, because its duct runs on inside from the wall it lies against
    to the front (see `port_panels`). `width` is the side that runs horizontally over the
    panel and `height` the one that runs up it; `run` is the length of the mouth along the
    wall the duct lies on and `narrow` the opening between that wall and the shelf, so
    `run * narrow` is the area. With `inner` the sizes of the cabinet are known and the
    mouth is as wide as the wall it runs on; without it the wall is estimated from the
    drivers, which is what `driver_layout` needs to size the baffle. `outer` is the
    envelope of the duct - the mouth plus the shelf or the wall of the tube - which is
    what takes room out of the box.
    """
    p = port if port is not None else port_of(design)
    d = design
    area = max(1.0, float(p["area"]))
    kind = d.port_kind
    out = {"kind": kind, "area": area, "count": max(1, int(p["count"])), "diameter": 0.0}
    if kind == "round":
        dia = 2.0 * math.sqrt(area / math.pi)
        out.update(width=dia, height=dia, diameter=dia, corners=False, panel="front",
                   run=dia, narrow=dia, hole=dia + (2.0 * PORT_WALL if d.printed_port else 0.0),
                   outer=math.pi / 4.0 * (dia + 2.0 * PORT_WALL) ** 2)
        return out
    if kind == "slot":
        side = d.port_side if d.port_side in ("bottom", "side") else "bottom"
        run = _slot_run(d, inner, side)
        narrow = area / run                       # the mouth is as wide as the wall
        out.update(width=run if side == "bottom" else narrow,
                   height=narrow if side == "bottom" else run,
                   corners=False, panel="front", side=side, run=run, narrow=narrow,
                   outer=(narrow + _thickness(d)) * run)
        return out
    leg = math.sqrt(2.0 * area)                   # both legs against the walls
    out.update(width=leg, height=leg, corners=True, panel="front", run=leg, narrow=leg,
               outer=area + leg * math.sqrt(2.0) * _thickness(d))
    return out


def _thickness(design: Design) -> float:
    """mm, the wall that closes a slot or a corner duct: the thickness of the panels."""
    return max(1.0, _num(design.thickness, tr("Panel thickness")))


def _slot_run(design: Design, inner, side: str) -> float:
    """mm, the length of a slot mouth: the inner width, or the height along a side.

    Without the sizes of the cabinet they are estimated from what the drivers need on the
    baffle, which is how `driver_layout` sizes it in the first place; the estimate never
    makes the mouth narrower than the drivers ask for.
    """
    if inner is not None:
        wide, _, high = float(inner[0]), float(inner[1]), float(inner[2])
        return max(1.0, high if side == "side" else wide)
    d = clamp(design)
    cols, rows = _grid(d.count)
    gap = 2.0 * BAFFLE_MARGIN
    grid_w = cols * _driver_od(d.driver) + (cols - 1) * gap
    grid_h = rows * _driver_od(d.driver) + (rows - 1) * gap
    return max(1.0, (grid_h if side == "side" else grid_w) + 2.0 * BAFFLE_MARGIN)


def _driver_od(driver: Driver) -> float:
    """mm, what one driver takes of the baffle: the frame, the seat or the bolt circle."""
    return max(_num(driver.frame, tr("Frame")), _num(driver.cutout, tr("Cutout")),
               _num(driver.bolt_circle, tr("Bolt circle"))
               + _num(driver.bolt_d, tr("Bolt")))


#: mm, the thickness of the frame disc of a dummy driver in the 3D preview
PREVIEW_FRAME = 3.0


def radiator_shape(design: Design) -> dict:
    """The sizes of the hole a passive radiator sits in, in millimetres ({} without radiator).

    A radiator is often not a unit of its own but the second cone of the driver, whose sheet
    says nothing about it, so every size falls back on the driver: the hole the cone sits in is
    the hole its twin sits in too. The depth is the one size that may not, because the magnet
    of a driver is many times thicker than the cone of a radiator and would take that much air
    out of the box; without a number of its own a radiator counts `PR_DEPTH` deep.
    `travel` is how far the diaphragm comes towards the back of the box, `clear` all the room
    behind the panel that has to stay empty.

    Without a name or a size of its own (`has_radiator_shape`) nothing is returned: a cone
    nobody has bought yet cannot be sawn, and the box is built as the sealed box the alignment
    asks for.
    """
    d = clamp(design)
    if not d.has_radiator_shape:
        return {}
    drv = d.driver
    cutout = d.pr_cutout if d.pr_cutout > 0 else max(0.0, float(drv.cutout))
    frame = d.pr_frame if d.pr_frame > 0 else _driver_od(drv)
    # a radiator with bolts of its own never takes the hole pattern of the driver: without its
    # bolt circle no holes are drilled and the user places them by hand
    own = d.pr_bolts > 0
    bolts = d.pr_bolts if own else max(0, int(drv.bolts))
    circle = d.pr_bolt_circle if own else max(0.0, float(drv.bolt_circle))
    bolt = d.pr_bolt_d if own else max(0.0, float(drv.bolt_d))
    od = max(frame, cutout)
    if bolts > 0 and circle > 0.0 and bolt > 0.0:
        od = max(od, circle + bolt)
    depth = d.pr_depth if d.pr_depth > 0 else PR_DEPTH
    travel = max(0.0, d.pr_xmax) + PR_TRAVEL
    return {"cutout": cutout, "seat": cutout + CUT_CLEAR, "frame": frame, "depth": depth,
            "bolts": bolts, "bolt_circle": circle, "bolt_d": bolt, "od": od,
            "travel": travel, "clear": depth + travel,
            "count": max(PR_COUNT_MIN, min(PR_COUNT_MAX, int(d.pr_count))),
            "side": d.pr_side, "model": d.pr_model}


def radiator_displacement(design: Design) -> float:
    """litre, the volume the radiators of a passive box take out of the air inside it.

    Only what stands in the box counts, as for a driver: what hangs in front of the panel hangs
    in the hole it sits in. The same part of the cylinder a driver takes (`Driver
    .volume_displaced`), because a radiator is a cone on a light basket.
    """
    shape = radiator_shape(design)
    if not shape:
        return 0.0
    area = math.pi / 4.0 * (shape["seat"] / 1000.0) ** 2          # m2
    return shape["count"] * 0.4 * area * (shape["depth"] / 1000.0) * 1000.0


def radiator_room(design: Design, cab: dict = None) -> tuple:
    """(the room the radiator needs behind its panel, the room the cabinet has), in mm.

    The room wanted is all of `clear` plus `BRACE_CLEAR`, because the first brace behind the
    panel may not stand in it either; the room there is the depth of the box for a radiator in
    the front or the back and its width for one in the side. For a radiator in the back the
    magnet of the driver stands in the way too, so what is left between them is what counts.
    (0, 0) when the box has no radiator.
    """
    shape = radiator_shape(design)
    if not shape:
        return 0.0, 0.0
    cab = cabinet(design) if cab is None else cab
    _bw, bd, _bh = (float(v) for v in cab["inner"])
    bw = float(cab["inner"][0])
    want = shape["clear"] + BRACE_CLEAR
    if shape["side"] == "side":
        return want, bw
    if shape["side"] == "back":
        behind = bd - max(0.0, float(cab["design"].driver.depth)) - DRIVER_CLEAR
        return want, max(0.0, behind)
    return want, bd


def radiator_room_note(design: Design, cab: dict = None) -> str:
    """The note for a cabinet too small to give the radiator its room, "" when it is big
    enough."""
    want, got = radiator_room(design, cab)
    if want <= 0.0 or got >= want:
        return ""
    return tr("{side}: the radiator needs {want} mm behind its panel, but there is only "
              "{got} mm - make the box deeper or wider, or the diaphragm has nowhere to "
              "travel.").format(side=str(PR_SIDE_LABELS.get(
                  radiator_shape(design)["side"], "")), want=round(want), got=round(got))


def radiator_need(design: Design) -> tuple:
    """(wide, high, deep), the millimetres of inside size the panel of a radiator asks for.

    A radiator is screwed with its whole frame flat on the board it stands in, so its hole and
    its bolts have to stay `BAFFLE_MARGIN` inside the part of that panel that is flat: `wide` and
    `high` are how big that panel has to be for it and `deep` how much of the box the radiator
    itself takes. Which of the three is the depth of the box follows from the panel it is built
    in: a radiator in the front or the back stands in the depth of the box, behind the magnet of
    the driver, and one in the side lies over the width of the box, so the depth only has to be
    as large as the frame needs to lie flat between the front and the back panel. As many of them
    are asked for as *one* panel must hold: the row of them in the front the baffle already asks
    for in `driver_layout`, the side walls share them, and the back holds all of them above the
    terminal plate - see `radiator_places` - and a panel that is still too small says so with the
    `fits` of `panel_holes`. What is asked for here is what has to be sawn; the air the
    diaphragm travels in is advice the user can weigh - see `radiator_room_note` - and is not
    worth a box that grows twice as deep. `cabinet` pays for the depth out of the front, as it
    does for the duct of a port, and a front the user locked in `shape` "lock" only ever grows
    in its depth.
    """
    shape = radiator_shape(design)
    if not shape:
        return 0.0, 0.0, 0.0
    d = clamp(design)
    t = _thickness(d)
    od, gap = shape["od"], 2.0 * BAFFLE_MARGIN
    n = max(1, int(shape["count"]))
    frame = od + 2.0 * BAFFLE_MARGIN              # the hole and the frame, with its margin

    def line(k: int) -> float:
        """`k` radiators side by side, with the margin at both ends."""
        return k * od + (k - 1) * gap + 2.0 * BAFFLE_MARGIN

    inside = max(0.0, shape["depth"])             # what of the radiator stands in the box
    if shape["side"] == "side":
        # the flat of a side wall runs from the front panel to the back panel: a butt-jointed
        # wall carries those two on itself, a finger-jointed one is only the depth of the box,
        # and what one wall cannot hold is shared with the other - see `radiator_places`
        row = line(-(-n // 2))
        return inside, frame, row - (0.0 if d.joints == "fingers" else 2.0 * t)
    if shape["side"] == "back":
        drv = d.driver
        column = line(n)                          # the back has no second wall to share with
        plate = _num(d.terminal, tr("Terminal plate"))
        if plate > 0.0:
            column += plate + 2.0 * BAFFLE_MARGIN     # the plate lies under the radiators
        return (frame, column,
                max(0.0, _num(drv.depth, tr("Depth"))) + DRIVER_CLEAR + inside)
    return 0.0, 0.0, inside


def _preview_segments(dia: float) -> int:
    """How round a dummy driver is in the preview: enough for 100 mm, never too heavy."""
    return int(max(32, min(128, 0.8 * max(1.0, float(dia)))))


def _front_axes(thickness: float) -> tuple:
    """The front of the cabinet in the space of the model: its axes and its outer face.

    The front of `boxgen` is made of the baffle coordinates `x` to the right and `y` upwards,
    and it is extruded outward along `-Y`. The cabinet itself stands in `+Y`, so this is the
    same frame the driver centres of `driver_layout` and the holes of `panel_holes` use.
    """
    R = np.column_stack([boxgen.X, boxgen.Z, -boxgen.Y])
    origin = np.array([thickness, 0.0, thickness], dtype=float)
    return R, origin, -boxgen.Y.copy()


def driver_solids(design: Design, cab: dict = None, trim: mf.Manifold = None) -> list:
    """The drivers of the cabinet where they are mounted, as volumes in the space of the model.

    These are dummies for the 3D preview, not parts to cut: a frame disc in front of the
    baffle and a barrel of the seat through the hole and back to the mounting depth. With
    `trim` the panel they sit in is taken away again, so a part that lies flush against it
    does not report itself as a collision. An isobaric pair gets a second driver on the
    plate behind the baffle, facing the first. The passive radiators of the design come back
    too, in the panel they are mounted in.
    """
    cab = cabinet(design) if cab is None else cab
    d = cab["design"]
    lay = cab.get("layout") or {}
    if not lay.get("drivers"):
        bw, _bd, bh = (float(v) for v in cab["inner"])
        lay = _baffle_layout(cab, bw, bh)
    drivers = lay.get("drivers") or []
    t = float(cab["thickness"])
    radiators = radiator_places(d, cab["inner"], t, lay)
    if not drivers and not radiators:
        return []
    R, origin, _ = _front_axes(float(cab["thickness"]))
    seat = max(1.0, _num(d.driver.cutout, tr("Cutout")) + CUT_CLEAR)
    frame = max(1.0, _driver_od(d.driver))
    depth = max(0.0, _num(d.driver.depth, tr("Depth")))
    seg = _preview_segments(max(frame, seat))
    disc = mf.Manifold.cylinder(PREVIEW_FRAME, 0.5 * frame, 0.5 * frame, seg)

    def dummy(length: float) -> mf.Manifold:
        if length <= 0.0:
            return disc
        barrel = mf.Manifold.cylinder(length, 0.5 * seat, 0.5 * seat, seg)
        return mf.Manifold.batch_boolean([disc, barrel.translate((0.0, 0.0, -length))],
                                         mf.OpType.Add)

    def place(axes, off, solid):
        return solid.transform(np.ascontiguousarray(np.concatenate([axes, off.reshape(3, 1)],
                                                                   axis=1), dtype=np.float64))

    out = []
    bw, bd, _bh = (float(v) for v in cab["inner"])
    iso = d.isobaric != "off"
    face = d.isobaric == "face_to_face"
    plate_y = t + chamber_depth(d)
    cone = CONE_PART * depth
    seat = t + cone if face else depth
    front = dummy(seat)
    rear = dummy(seat) if iso else None
    rear_R = np.column_stack([boxgen.X, boxgen.Z, boxgen.Y]) if face else R
    rear_o = np.array([t, plate_y + t, t], dtype=float) if face else origin
    for i, (cx, cy) in enumerate(drivers, 1):
        if iso:
            name = tr("Woofer {n}").format(n=i)
        else:
            name = tr("Woofer") if len(drivers) == 1 else tr("Woofer {n}").format(n=i)
        off = origin + R @ np.array([float(cx), float(cy), 0.0], dtype=float)
        m = place(R, off, front)
        if trim is not None:
            m = m - trim
        out.append((name, m))
        if not iso:
            continue
        name = (tr("Isobaric driver") if len(drivers) == 1
                else tr("Isobaric driver {n}").format(n=i))
        local = np.array([float(cx), float(cy), 0.0 if face else -plate_y], dtype=float)
        m = place(rear_R, rear_o + rear_R @ local, rear)
        if trim is not None:
            m = m - trim
        out.append((name, m))
    if radiators:
        sh = radiators["shape"]
        seg = _preview_segments(max(sh["frame"], sh["seat"]))
        plate = mf.Manifold.cylinder(PREVIEW_FRAME, 0.5 * sh["frame"], 0.5 * sh["frame"], seg)
        if sh["depth"] > 0.0:
            cone = mf.Manifold.cylinder(sh["depth"], 0.5 * sh["seat"], 0.5 * sh["seat"], seg)
            plate = mf.Manifold.batch_boolean(
                [plate, cone.translate((0.0, 0.0, -sh["depth"]))], mf.OpType.Add)
        axes = {"front": (R, origin),
                "left": (np.column_stack([boxgen.Y, boxgen.Z, -boxgen.X]),
                         np.array([0.0, 0.0, t], dtype=float)),
                "right": (np.column_stack([boxgen.Y, boxgen.Z, boxgen.X]),
                          np.array([bw + 2.0 * t, 0.0, t], dtype=float)),
                "back": (np.column_stack([-boxgen.X, boxgen.Z, boxgen.Y]),
                         np.array([bw + t, bd + 2.0 * t, t], dtype=float))}
        left = sum(len(places) for _key, places in radiators["groups"])
        i = 0
        for key, places in radiators["groups"]:
            A, off0 = axes.get(key, (R, origin))
            for cx, cy in places:
                i += 1
                name = tr("Radiator") if left == 1 else tr("Radiator {n}").format(n=i)
                m = place(A, off0 + A @ np.array([float(cx), float(cy), 0.0], dtype=float),
                          plate)
                if trim is not None:
                    m = m - trim
                out.append((name, m))
    return out


def port_volume(design: Design, port: dict = None, inner=None) -> float:
    """litre, what the port takes from the air of the box.

    The air in the duct no longer belongs to the compliance of the box and the wall of a
    tube or the shelf of a slot is no longer air either, so the envelope of the mouth times
    the length of the duct is gone. The flare at the free end of a printed tube and the
    flange on the baffle come on top of that; both are small next to a whole cabinet, so
    the envelope of the tube itself is what is counted here.
    """
    if design.box != "vented":
        return 0.0
    p = port if port is not None else port_of(design)
    m = port_mouth(design, p, inner)
    return m["outer"] * m["count"] * p["lphys"] * 1e-6          # mm2 x mm -> mm3 -> litre


def _tube_bore(r_in: float, flare: dict, length: float):
    """The radius of the bore of a printed tube at height `z` above its flange face."""
    if not flare or flare.get("grow", 0.0) <= 0.0:
        return lambda z: r_in
    lf, radius = flare_profile(r_in, flare["grow"])

    def bore(z: float) -> float:
        z = min(max(float(z), 0.0), length)
        return max(radius(z), radius(length - z))   # the baffle end at 0, the free end at top
    return bore


def port_tube(design: Design):
    """The round port as a tube to print, standing on its flange at z = 0.

    The bore is the diameter the port asks for and the wall is PORT_WALL thick; the length
    is `lphys` of the port, measured from the outside of the flange, so the tube goes
    through the hole of the baffle and is held there by the flange. That flange is FLANGE_RIM
    wider than the tube and FLANGE_THICK thick; the free end opens in a flare of FLARE_FACTOR
    of the radius, which is where a tube that ends straight chuffs. The whole tube is turned
    around one axis, so it stands on its flange and every wall is vertical: the one overhang
    is the flare, and it is kept at PRINT_SLOPE - the same out as up - so it prints without
    support. Nothing is to print for a sealed box, for a slot or corner port that is cut out
    of the panels, or for a tube the user buys; then this is None.
    """
    d = clamp(design)
    if d.box != "vented" or d.port_kind != "round" or not d.printed_port:
        return None
    p = port_of(d)
    r_in = math.sqrt(max(1.0, float(p["area"])) / math.pi)
    length = max(FLANGE_THICK + 1.0, float(p["lphys"]))
    fl = p.get("flare")
    if fl and fl.get("grow", 0.0) > 0.0 and 2.0 * fl["length"] <= length:
        # the bore widens at both ends. At the baffle that happens inside the flange, which
        # is as thick as the widening is long and lies as a lip on the front of the baffle, so
        # the hole in the baffle stays the outside of the tube; at the free end the outside
        # follows the bore a wall further out
        bore = _tube_bore(r_in, fl, length)
        lip = max(FLANGE_THICK, fl["length"])
        r_out = r_in + PORT_WALL
        r_fl = max(r_out + FLANGE_RIM, bore(0.0) + PORT_WALL)
        zs = sorted(set(np.concatenate([np.linspace(0.0, fl["length"], 24),
                                        np.linspace(length - fl["length"], length, 24),
                                        [lip, length]]).tolist()))
        zs = [z for z in zs if 0.0 <= z <= length]
        outer = [(r_out, lip)] + [(bore(z) + PORT_WALL, z) for z in zs
                                  if z > max(lip, length - fl["length"]) - 1e-9 and z > lip]
        prof = ([(bore(0.0), 0.0), (r_fl, 0.0), (r_fl, lip)] + outer
                + [(bore(z), z) for z in reversed(zs)])
        prof = [prof[0]] + [q for a, q in zip(prof, prof[1:])
                            if abs(q[0] - a[0]) > 1e-9 or abs(q[1] - a[1]) > 1e-9]
        if abs(prof[-1][0] - prof[0][0]) < 1e-9 and abs(prof[-1][1] - prof[0][1]) < 1e-9:
            prof = prof[:-1]
        seg = int(max(48, min(256, 8.0 * r_fl)))
        cs = mf.CrossSection([np.ascontiguousarray(np.array(prof, dtype=float))],
                             mf.FillRule.NonZero)
        return cs.revolve(seg)
    r_out = r_in + PORT_WALL
    r_fl = r_out + FLANGE_RIM
    flare = max(0.0, min(r_out * FLARE_FACTOR, length - FLANGE_THICK - 1.0))
    prof = [(r_in, 0.0), (r_fl, 0.0), (r_fl, FLANGE_THICK), (r_out, FLANGE_THICK),
            (r_out, length - flare), (r_out + flare, length), (r_in, length)]
    seg = int(max(48, min(256, 8.0 * r_fl)))
    cs = mf.CrossSection([np.ascontiguousarray(np.array(prof, dtype=float))],
                         mf.FillRule.NonZero)
    return cs.revolve(seg)


def _prism(pts, x_col, y_col, z_col, off, length: float):
    """The loop `pts` in its own plane, extruded `length` millimetres along `z_col`."""
    cs = mf.CrossSection([np.ascontiguousarray(np.asarray(pts, dtype=float))],
                         mf.FillRule.NonZero)
    M = np.eye(4, dtype=float)
    M[:3, :3] = np.column_stack([np.asarray(c, dtype=float)
                                 for c in (x_col, y_col, z_col)])
    M[:3, 3] = np.asarray(off, dtype=float)
    return cs.extrude(float(length)).transform(np.ascontiguousarray(M[:3], dtype=np.float64))


def port_solids(design: Design, cab: dict = None) -> list:
    """The room the port takes, as volumes in the space of the model.

    Everything `port_volume` counts, standing where it stands: the envelope of every tube
    through the baffle, the air of a slot duct together with the shelf that closes it, and
    for a corner port the four triangles with the four panels in front of them. The volumes
    add up to `port_volume` of the same cabinet in mm3, so the air that is left in the box
    can be checked against `cab["air"]` by subtracting these from the inside of the box.
    Nothing is cut off: a duct that does not fit straight is built as it is planned -
    folded over the whole depth and up the back wall, or straight in a cabinet that was made
    deep enough for it - and a duct that is refused is not in the model at all.
    """
    cab = cab if cab is not None else cabinet(design)
    d, p = cab["design"], cab["port"]
    if p is None or cab["port_layout"] == "refused":
        return []
    bw, bd, bh = cab["inner"]
    t = cab["thickness"]
    m = port_mouth(d, p, cab["inner"])
    L = _duct_length(cab)
    if m["kind"] == "round":
        dia = 2.0 * math.sqrt(m["outer"] / math.pi)
        lay = driver_layout(d, bw, bh, p, cab["inner"])
        return [_prism(_circle(0.0, 0.0, dia), boxgen.X, boxgen.Z, boxgen.Y,
                       (t + cx, 0.0, t + cy), L) for (cx, cy) in lay["port"]]
    if m["kind"] == "slot":
        wide = bw if m["side"] == "bottom" else m["narrow"] + t
        high = m["narrow"] + t if m["side"] == "bottom" else bh
        if cab["port_layout"] != "folded":
            return [_prism([[0.0, 0.0], [wide, 0.0], [wide, high], [0.0, high]],
                           boxgen.X, boxgen.Z, boxgen.Y, (t, t, t), L)]
        l1, l2 = cab["port_legs"]                       # over the bottom, then up the back
        loop = [[0.0, 0.0], [bw, 0.0], [bw, high], [0.0, high]]
        return [_prism(loop, boxgen.X, boxgen.Z, boxgen.Y, (t, t, t), l1),
                _prism(loop, boxgen.X, boxgen.Y, boxgen.Z,
                       (t, t + bd - high, t + high), l2)]
    out = []
    for panel in port_panels(d, cab):
        out.append(mf.CrossSection([np.ascontiguousarray(np.asarray(panel.points,
                                                                   dtype=float))],
                                   mf.FillRule.NonZero)
                   .extrude(float(panel.thickness))
                   .transform(np.ascontiguousarray(panel.matrix()[:3], dtype=np.float64)))
    for (cx, cz), (sx, sz) in _corners(bw, bh, t):
        out.append(_prism([[cx, cz], [cx + sx * m["width"], cz],
                           [cx, cz + sz * m["width"]]],
                          boxgen.X, boxgen.Z, boxgen.Y, (0.0, t, 0.0), L))
    return out


def _corners(bw: float, bh: float, t: float) -> list:
    """The four corners of the baffle opening, as ((x, z), (to the right, upwards))."""
    return [((t, t), (1.0, 1.0)), ((t + bw, t), (-1.0, 1.0)),
            ((t, t + bh), (1.0, -1.0)), ((t + bw, t + bh), (-1.0, -1.0))]


def _grid(n: int) -> tuple:
    """(columns, rows) for `n` drivers on the baffle: the grid closest to a square.

    On a tie the drivers stand side by side: a wide front is easier to stand on the floor
    than a tall one, and it keeps the ports under them room to breathe.
    """
    n = max(1, int(n))
    cols, rows = 1, n
    for c in range(1, n + 1):
        r = -(-n // c)
        if abs(math.log(c / r)) <= abs(math.log(cols / rows)):
            cols, rows = c, r
    return cols, rows


def _plate_place(d: Design, bh: float) -> float:
    """The height of the centre of the terminal plate in the back panel, 0 without a plate.

    A quarter up the wall is the usual place, out of the way of the stand; a passive radiator
    that stands in the same panel needs the middle of it, so the plate goes down to the bottom
    margin and the radiators stay above it - see `radiator_places`.
    """
    plate = _num(d.terminal, tr("Terminal plate"))
    if plate <= 0.0:
        return 0.0
    if radiator_shape(d).get("side") == "back":
        return BAFFLE_MARGIN + 0.5 * plate
    return 0.25 * float(bh)


def radiator_places(d: Design, inner, thickness: float, layout: dict = None) -> dict:
    """Where the radiators of a passive box stand: `groups` is a list of (panel, centres) with
    every centre in millimetres of its own panel, and `shape` the sizes of the hole ({} without
    radiator).

    In the front they take a band of their own along the bottom of the baffle, as the row of
    tubes of a round port does, which is what the `layout` of the baffle holds. In the side they
    lie one behind the other against the middle of the walls, all of them on the left - the wall
    the ear of a listener standing in front of the box is furthest from - and as evenly over both
    walls as they fit when one wall is too short for them. In the back they hang against the
    middle of the back wall, one above the other when it is the height that holds them and side
    by side when it is the width.
    All of them `BAFFLE_MARGIN` inside the flat part of the
    panel, so with finger joints nothing is sawn away; `radiator_room` says what they need behind
    the panel and the `fits` of `panel_holes` whether they fit in it.
    """
    shape = radiator_shape(d)
    if not shape:
        return {}
    d = clamp(d)
    bw, bd, bh = (float(v) for v in inner)
    t = float(thickness)
    n, od = shape["count"], shape["od"]
    gap = 2.0 * BAFFLE_MARGIN

    def row(x0: float, x1: float, count: int, cy: float) -> list:
        """`count` radiators side by side in the strip x0..x1, centred on `cy`."""
        room = (x1 - x0) - 2.0 * BAFFLE_MARGIN
        px = x0 + BAFFLE_MARGIN + 0.5 * max(0.0, room - (count * od + (count - 1) * gap))
        return [(px + 0.5 * od + i * (od + gap), cy) for i in range(count)]

    def stack(x0: float, x1: float, y0: float, y1: float, cols: int, rows: int) -> list:
        """`cols` by `rows` radiators centred in the panel, the lowest row first."""
        px = x0 + BAFFLE_MARGIN + 0.5 * max(0.0, (x1 - x0) - 2.0 * BAFFLE_MARGIN
                                            - (cols * od + (cols - 1) * gap))
        py = y0 + BAFFLE_MARGIN + 0.5 * max(0.0, (y1 - y0) - 2.0 * BAFFLE_MARGIN
                                            - (rows * od + (rows - 1) * gap))
        return [(px + 0.5 * od + c * (od + gap), py + 0.5 * od + r * (od + gap))
                for r in range(rows) for c in range(cols)][:n]

    if shape["side"] == "front":
        places = [tuple(p) for p in (layout or {}).get("radiator") or []]
        if not places:
            places = row(0.0, bw + 2.0 * t, n, BAFFLE_MARGIN + 0.5 * od)
        return {"groups": [("front", places)], "shape": shape}
    if shape["side"] == "side":
        x0, y0, x1, y1 = _inner_rect("left", bw, bd, bh, t, d.joints)
        cy = 0.5 * (y0 + y1)
        room = (x1 - x0) - 2.0 * BAFFLE_MARGIN
        cap = int((room + gap) // (od + gap)) if od > 0.0 else n
        walls = 1 if n <= max(1, cap) else 2       # what one wall cannot hold goes to both
        k = -(-n // walls)
        groups = [("left", row(x0, x1, k, cy))]
        if k < n:
            groups.append(("right", row(x0, x1, n - k, cy)))
        return {"groups": groups, "shape": shape}
    x0, y0, x1, y1 = _inner_rect("back", bw, bd, bh, t, d.joints)
    plate = _num(d.terminal, tr("Terminal plate"))
    py = _plate_place(d, bh)
    if py > 0.0:
        y0 = max(y0, py + 0.5 * plate)      # the plate lies below, the radiators stand above it
    ax, ay = (x1 - x0) - 2.0 * BAFFLE_MARGIN, (y1 - y0) - 2.0 * BAFFLE_MARGIN
    # one column first, because the back wall is the tall one, and as many columns as the height
    # needs; when the wall cannot hold them at all the row of the baffle stays, so that the
    # `fits` of `panel_holes` can say so
    cols, rows = n, 1
    for c in range(1, n + 1):
        r = -(-n // c)
        if c * od + (c - 1) * gap <= ax and r * od + (r - 1) * gap <= ay:
            cols, rows = c, r
            break
    return {"groups": [("back", stack(x0, x1, y0, y1, cols, rows))], "shape": shape}


def driver_layout(design: Design, width: float = 0.0, height: float = 0.0,
                  port: dict = None, inner=None, mouth_room: bool = True) -> dict:
    """The drivers and the port mouths on the baffle, in millimetres of baffle.

    Without `width` and `height` the answer is only what the baffle has to be: `need` is
    the smallest baffle that holds the frame of every driver with BAFFLE_MARGIN around it
    and the room the mouths need. Every mouth is in the baffle, so a round port wants a row
    of tubes under the drivers, a slot a band along the bottom or along one side - its
    mouth is as wide as the wall the duct runs on - and a corner port a band of its leg at
    the bottom and at the top, because its triangles lie in all four corners. With `width`
    and `height` the places are worked out in that baffle: the drivers in a grid as square
    as they fit (see `_grid`), clear of those bands and in the middle of what is left. With
    `mouth_room` False the `need` asks only for the drivers: a cabinet whose duct was
    refused cuts no mouth, and its baffle is no wider than the frames on it. The radiators of
    a passive box come back under "radiator": in the front they take a band of their own along
    the bottom, as the row of tubes of a port does; in the side or the back they are not on the
    baffle at all, see `radiator_places`.
    """
    d = clamp(design)
    od = _driver_od(d.driver)
    cols, rows = _grid(d.count)
    gap = 2.0 * BAFFLE_MARGIN
    grid_w = cols * od + (cols - 1) * gap
    grid_h = rows * od + (rows - 1) * gap
    box = (width, 0.0, height) if (width > 0.0 and height > 0.0) else inner
    m = port_mouth(d, port, box) if d.box == "vented" and mouth_room else None
    pr = radiator_shape(d) if d.box == "passive" else {}
    if pr and pr["side"] != "front":
        pr = {}                                # in the side or the back they are no room here
    pr_row = pr_band = 0.0
    if pr:
        pr_row = pr["count"] * pr["od"] + (pr["count"] - 1) * gap
        pr_band = pr["od"] + gap                # the drivers stand clear of the radiators
    need_w, need_h = grid_w, grid_h
    if m is not None and m["corners"]:
        need_h = grid_h + 2.0 * m["width"]
    elif m is not None and m["kind"] == "slot":
        band = m["narrow"] + gap                  # the drivers stand clear of the mouth
        if m["side"] == "side":
            need_w = grid_w + band
        else:
            need_h = grid_h + band
    elif m is not None:
        dia = max(m["hole"], m["height"])         # a printed tube needs a bigger hole
        need_w = max(need_w, m["count"] * dia + (m["count"] - 1) * gap)
        need_h = grid_h + dia + gap
    if pr:
        need_w = max(need_w, pr_row)
        need_h = max(need_h, grid_h + pr_band)
    places, mouths, radiators = [], [], []
    if width > 0.0 and height > 0.0:
        x0, x1 = BAFFLE_MARGIN, width - BAFFLE_MARGIN
        y0, y1 = BAFFLE_MARGIN, height - BAFFLE_MARGIN
        if m is not None and m["corners"]:
            y0 += m["width"]
            y1 -= m["width"]
        elif m is not None and m["kind"] == "slot":
            band = m["narrow"] + gap
            if m["side"] == "side":
                x0 += band
            else:
                y0 += band
        elif m is not None:
            y0 += max(m["hole"], m["height"]) + gap
        if pr:
            y0 += pr_band
        gx = x0 + 0.5 * max(0.0, (x1 - x0) - grid_w)
        gy = y0 + 0.5 * max(0.0, (y1 - y0) - grid_h)
        for i in range(max(1, d.count)):
            c, r = i % cols, i // cols
            places.append((gx + 0.5 * od + c * (od + gap),
                           gy + grid_h - 0.5 * od - r * (od + gap)))
        if m is not None and m["kind"] == "round":
            dia = max(m["hole"], m["height"])
            prow = m["count"] * dia + (m["count"] - 1) * gap
            px = BAFFLE_MARGIN + 0.5 * max(0.0, width - 2.0 * BAFFLE_MARGIN - prow)
            for i in range(m["count"]):
                mouths.append((px + 0.5 * dia + i * (dia + gap),
                               BAFFLE_MARGIN + 0.5 * dia))
        if pr:
            px = BAFFLE_MARGIN + 0.5 * max(0.0, width - 2.0 * BAFFLE_MARGIN - pr_row)
            radiators = [(px + 0.5 * pr["od"] + i * (pr["od"] + gap),
                          BAFFLE_MARGIN + 0.5 * pr["od"]) for i in range(pr["count"])]
    return {"need": (need_w + 2.0 * BAFFLE_MARGIN, need_h + 2.0 * BAFFLE_MARGIN),
            "od": od, "grid": (cols, rows), "drivers": places, "port": mouths,
            "radiator": radiators,
            "mouth": (m["width"], m["height"]) if m is not None else (0.0, 0.0),
            "corners": bool(m is not None and m["corners"])}


def _baffle_layout(cab: dict, width: float, height: float) -> dict:
    """The drivers and the mouths on the baffle of this cabinet, placed in `width` x `height`.

    What is placed is the mouth of `cab["mouth_port"]`, the port whose mouth is really cut:
    a duct that is refused cuts nothing, and its room does not belong on the baffle.
    """
    p = cab["mouth_port"]
    return driver_layout(cab["design"], width, height, p, cab["inner"], p is not None)


#: the cabinets worked out so far: the alignment behind them is not cheap and the dialog
#: asks for the same design from several sides at once
_CABINETS: dict = {}


def _cabinet_key(design: Design) -> tuple:
    """What the cabinet depends on: the numbers of the driver and every setting of the box."""
    drv = design.driver
    return ((drv.name, drv.brand, drv.fs, drv.qts, drv.qes, drv.qms, drv.vas, drv.sd,
             drv.xmax, drv.re, drv.le, drv.pe, drv.spl, drv.cutout, drv.frame, drv.depth,
             drv.bolts, drv.bolt_circle, drv.bolt_d, drv.displacement),
            tuple(getattr(design, key) for key in _CABINET_FIELDS))


def _box_size(design: Design, gross: float, need, depth_min: float,
              depth_port: float = 0.0) -> tuple:
    """(bw, bd, bh) of the inside of the box, before it is rounded up to whole millimetres.

    The shape is the golden ratio: the front is `GOLDEN` times as high as it is wide and the
    depth is what the volume asks for, which for a box that is not squeezed makes the depth
    equal to the width of the cube of the same volume - together h : w : d = 1.618 : 1 : 0.618.
    The minimums then narrow the choice: the baffle the drivers and the mouths need (`need`)
    asks for a front that is wide and high enough, the magnet of the driver with
    `DRIVER_CLEAR` behind it, or the room a passive radiator needs (`depth_min`), for a front
    that is not too wide, and the cube of
    the same volume picks the nicest one in between. When `need` and `depth_min` leave no
    golden front at all - a big driver in a small box - the drivers come first: the smallest
    front that holds them is taken, the depth follows from the volume and it is the golden
    ratio that is given up and not the air; `warnings` says so when the box then comes bigger
    than the alignment asked for.

    A box that is made deeper - for a duct or for the room a passive radiator needs - gives
    that room back from the front, so that the volume stays what the alignment asked for: the
    front follows from the volume and the new depth, and keeps the golden ratio for as long as
    the drivers fit in it. With `shape`
    "lock" the front is what the user filled in and only the depth moves.
    """
    wide, high = float(need[0]), float(need[1])
    volume = max(gross, 1.0)
    if design.shape == "lock" and design.lock_width > 0.0 and design.lock_height > 0.0:
        bw = max(wide, _num(design.lock_width, tr("Width")))
        bh = max(high, _num(design.lock_height, tr("Height")))
        return bw, max(depth_min, volume / (bw * bh)), bh
    narrow = max(wide, high / GOLDEN)                   # the narrowest golden front that
    widest = math.sqrt(volume / (GOLDEN * max(depth_min, 1.0)))  # holds the drivers, and the
    cube = volume ** (1.0 / 3.0)                        # widest one that leaves the magnet room
    if narrow <= widest:                                # a golden front holds everything
        bw = min(max(cube, narrow), widest)
        bh = GOLDEN * bw
        bd = max(depth_min, volume / (bw * bh))
    else:                                               # no golden front holds these drivers:
        bw, bh = wide, high                             # the smallest front that does, and
        bd = max(depth_min, volume / (bw * bh))         # the depth what the volume leaves
    if depth_port > bd:                                 # the room the duct needs comes out
        w_g = math.sqrt(volume / (depth_port * GOLDEN))  # of the front, so the volume stays
        if w_g >= narrow:
            bw, bh, bd = w_g, GOLDEN * w_g, depth_port
        else:                                           # the drivers ask for more than the
            bw, bh = wide, high                         # volume leaves: keep the volume
            bd = max(depth_port, volume / (bw * bh))    # by going deeper, never smaller
    return bw, bd, bh


def _port_plan(port: dict, mouth: dict, inner, thickness: float,
               foldable: bool) -> tuple:
    """(layout, legs): how the duct of this port stands in a cabinet of `inner`.

    A straight duct runs from the mouth in the baffle to its free end, and that end stays
    `PORT_BACK` away from the back wall. A duct that is longer than the cabinet is deep is
    not drawn too short but turned: a slot along the bottom runs over the whole depth and
    then up along the inside of the back wall, where a second shelf closes the leg that
    stands there - see `port_panels`. The two legs lie against each other, so the middle of
    the bend sits in the corner between them and the length of the air column is simply the
    sum of the legs; `legs` is that centre line, and the leg that is not there is 0.0.

    A bend costs nothing at the mouths - both stay where they are - but the air in the
    corner has to turn with it, which makes the duct behave as if it were a little longer:
    the tuning of a folded cabinet comes out a few percent under the `fb` that was asked
    for. A test in `tests` follows this on the impedance curve.

    A round tube, a slot along a side and the corner ports cannot turn in the space between
    the baffle and the back wall; for those, and for a slot whose leg does not fit under the
    lid, there is only a cabinet that is deeper: "deeper", and `cabinet` sizes one. When that
    cabinet would be deeper than it is high or much bigger than the alignment asked for, or
    when the user locked the front, the answer is "refused" and nothing of the duct is built.
    """
    _, bd, bh = (float(v) for v in inner)
    length = float(port["lphys"])
    clear = port_clear(port, mouth)
    if length <= bd - clear:
        return "straight", (length, 0.0)
    if foldable and length > bd:
        leg = length - bd                               # how far it turns up the back wall
        if leg + mouth["narrow"] + thickness + clear <= bh:
            return "folded", (bd, leg)
    return "deeper", (length, 0.0)


def _port_fit(design: Design, port: dict, lay: dict, driver: float, brace: float,
              depth_min: float) -> tuple:
    """(bw, bd, bh, layout, legs, taken): the inside of the box and how the duct stands.

    The duct of a vented box is built in full or not at all: straight to the back wall when
    it fits with `PORT_BACK` of room at its end, otherwise folded up the inside of the back
    wall (a slot along the bottom) or in a cabinet that is made deeper for it. A deeper
    cabinet takes its room out of the front, so the air stays what the alignment asked for -
    for as long as the drivers still fit on that front. When they do not, a deeper box is
    simply a bigger box, and `VOLUME_DEEP` says when that is more than the design may be
    stretched for: then the duct is "refused", the cabinet is sized as if there were no duct
    at all and `port_options` says what does fit in its place.

    The mouth of a slot is as wide as the box it lies against, so its height - and with it
    what the duct takes from the air - only follows once the size is known: the size is
    worked out again until the air that comes out of it is the air that was asked for. It
    only ever grows, so the net volume is never less than the alignment. `port_options` runs
    this on other ports through the same geometry, which is how it knows that what it
    offers really fits.
    """
    d = design
    lock = d.shape == "lock" and d.lock_width > 0.0 and d.lock_height > 0.0
    pr_w, pr_h, pr_deep = radiator_need(d)     # what the panel of a radiator asks for
    depth_min = max(depth_min, pr_deep)        # the barrel of the radiator fits in the box
    gross0 = (d.vb + driver) / (1.0 - brace) * 1e6                    # litre -> mm3
    if port is None:
        need = lay["need"] if lock else (max(lay["need"][0], pr_w), max(lay["need"][1], pr_h))
        bw, bd, bh = (math.ceil(v) for v in _box_size(d, gross0, need, depth_min, pr_deep))
        return bw, bd, bh, "straight", (0.0, 0.0), 0.0
    # an isobaric pair stands behind the baffle, so it is the depth that has to hold it and
    # the front is only sized on the drivers: the room its mouth asks for is paid for once the
    # duct really stands in this box - see the mouth check at the end of this function
    bare = d.isobaric != "off"
    need = lay["need"] if not bare else driver_layout(d, mouth_room=False)["need"]
    if not lock:                            # a front that is locked in only grows in its depth
        need = (max(need[0], pr_w), max(need[1], pr_h))
    depth_ask = pr_deep                     # what the radiator takes comes out of the front
    gross = gross0 + port_volume(d, port) * 1e6      # a head start, refined in the loop
    depth_port = taken = 0.0
    layout, legs = "", ()
    for _ in range(4):
        bw, bd, bh = (math.ceil(v) for v in _box_size(d, gross, need, depth_min,
                                                      max(depth_port, depth_ask)))
        m = port_mouth(d, port, (bw, bd, bh))
        layout, legs = _port_plan(port, m, (bw, bd, bh), d.thickness,
                                  m["kind"] == "slot" and m["side"] == "bottom")
        if layout == "deeper":
            depth_port = port["lphys"] + port_clear(port, m)   # the same air, deep enough
            dw, dd, dh = _box_size(d, gross, need, depth_min, max(depth_port, depth_ask))
            left = (dd * dw * dh * (1.0 - brace) * 1e-6 - driver
                    - port_volume(d, port, inner=(dw, dd, dh)))       # the air it leaves
            if lock or dd > dh or left > d.vb * (1.0 + VOLUME_DEEP) + 0.5:
                # the front cannot shrink any further, and a cabinet deeper than it is high
                # or bigger than the alignment is not this design any more: nothing of the
                # duct is built and `port_warnings` says what fits in its place
                bw, bd, bh = (math.ceil(v) for v in _box_size(d, gross0, need, depth_min,
                                                              depth_ask))
                return bw, bd, bh, "refused", (0.0, 0.0), 0.0
            continue
        taken = port_volume(d, port, inner=(bw, bd, bh))
        want = (d.vb + driver + taken) / (1.0 - brace) * 1e6
        if want <= gross:
            break
        gross = want
    if bare and layout != "refused" and not _mouth_fits(d, port, (bw, bd, bh)):
        # that front is as small as the drivers allow and still has no room for the mouth:
        # nothing of the duct is built, and the room the mouth asked for goes back to the air
        bw, bd, bh = (math.ceil(v) for v in _box_size(d, gross0, need, depth_min, depth_ask))
        return bw, bd, bh, "refused", (0.0, 0.0), 0.0
    if depth_port > 0.0 and layout in ("straight", "deeper"):
        layout = "deeper"            # the duct runs straight, but in a deeper cabinet
    return bw, bd, bh, layout, legs, taken


def _baffle_need(design: Design, port: dict, inner) -> tuple:
    """(w, h) of the baffle that holds the drivers and the mouth of `port` in this box.

    `inner` is the inside of the box the duct was planned in: the mouth of a slot is as wide
    as the wall it lies against, so its band only follows once the size is known.
    """
    return driver_layout(design, inner[0], inner[2], port, inner)["need"]


def _mouth_fits(design: Design, port: dict, inner) -> bool:
    """True when the baffle of a box of this inside size has room for the mouth of `port`."""
    need = _baffle_need(design, port, inner)
    return need[0] <= inner[0] + 1e-6 and need[1] <= inner[2] + 1e-6


#: mm, the longest span of a panel of 18 mm plywood that is left unbraced. A panel rings at a
#: frequency that goes with its thickness over the square of its span, so a thicker board may
#: span the root of its thickness ratio further (`brace_span`)
BRACE_SPAN, BRACE_REF = 350.0, 18.0
#: mm, the rim a window brace keeps along the walls, at least, and as a multiple of the board
BRACE_RIM, BRACE_RIM_T = 40.0, 3.0
#: mm, what a brace keeps clear of a driver, a port or the terminal plate above and below it
BRACE_CLEAR = 15.0
#: the most braces the stiffening ever asks for; a box that would need more is built wrong
BRACE_MAX_COUNT = 8


def brace_span(thickness: float) -> float:
    """mm, the span a panel of `thickness` mm may have between its braces."""
    return BRACE_SPAN * math.sqrt(max(1.0, float(thickness)) / BRACE_REF)


def panel_stiffness(t: float, material: str = BRACE_MATERIAL, nu: float = PANEL_NU) -> float:
    """N m, the bending stiffness `D = E h^3 / (12 (1 - nu^2))` of a panel of `t` mm."""
    mat = MATERIALS.get(material, MATERIALS[BRACE_MATERIAL])
    h = max(0.0, float(t)) * 1e-3
    return mat["E"] * h ** 3 / (12.0 * (1.0 - nu ** 2))


def panel_f11(a: float, b: float, t: float, material: str = BRACE_MATERIAL,
              nu: float = PANEL_NU) -> float:
    """Hz, the first bending mode of a square panel `a` by `b` millimetres of `t` mm.

    A panel that is supported all round rings at `f11 = (pi/2) sqrt(D / (rho h))` times
    `(1 / a^2 + 1 / b^2)`, with the stiffness `D` of the board and `rho h` its weight per
    square metre: thicker or stiffer rings higher, wider rings lower. A brace cuts a tall
    panel into shorter ones, so it raises this frequency.
    """
    am, bm, h = float(a) * 1e-3, float(b) * 1e-3, max(0.0, float(t)) * 1e-3
    if min(am, bm, h) <= 0.0:
        return 0.0
    mat = MATERIALS.get(material, MATERIALS[BRACE_MATERIAL])
    d = mat["E"] * h ** 3 / (12.0 * (1.0 - nu ** 2))
    return (math.pi / 2.0) * math.sqrt(d / (mat["rho"] * h)) * (1.0 / am ** 2 + 1.0 / bm ** 2)


def panel_bend(a: float, b: float, t: float, load: float,
               material: str = BRACE_MATERIAL, nu: float = PANEL_NU) -> float:
    """m, how far a square panel `a` by `b` millimetres of `t` mm bends under a `load` newtons
    in its middle: `PANEL_POINT P b^2 / D`, the shorter side `b` over the stiffness. A driver
    bolted to a baffle is such a load: it is the reaction of the cone, drawn together over the
    magnet, and the panel in front of it bulges by that amount.
    """
    am, bm = float(a) * 1e-3, float(b) * 1e-3
    if min(am, bm) <= 0.0:
        return 0.0
    d = panel_stiffness(t, material, nu)
    if d <= 0.0:
        return 0.0
    short = min(am, bm)
    return PANEL_POINT * max(0.0, float(load)) * short ** 2 / d


def cone_force(design: Design, freqs=None, power: float = None) -> dict:
    """The force the cones push the baffle with, and how hard they accelerate.

    At the drive level of the design (`power`, else what the datasheet says it handles) the
    cone travels `Xpeak = sqrt(2) |Ud| / (w Sd)` metres at its peak, so it pushes the baffle
    with `F = Mms Xpeak (2 pi f)^2` newtons - the inertia force of the moving mass of all the
    cones - and accelerates at `Xpeak (2 pi f)^2` (the RMS `accel_ms2` is that over root two).
    `peak_force` is the biggest force over the band, which is what bracing has to hold.
    """
    if design.vb <= 0 or (design.box == "vented" and design.fb <= 0):
        design = align(design)
    f = frequencies() if freqs is None else np.asarray(freqs, dtype=float)
    p = design.power_used if power is None else _num(power, tr("Power"))
    p = p if p > 0 else 1.0
    e = elements(design)
    ud, up, u0, zb = loop_currents(design, f, p)
    w = 2.0 * math.pi * f
    xpeak = math.sqrt(2.0) * np.abs(ud) / (w * e["sd"])          # m, peak travel of one cone
    force = e["mms"] * xpeak * w ** 2                            # N, all the cones together
    accel = xpeak * w ** 2 / math.sqrt(2.0)                      # m/s2, rms
    peak = float(np.max(force)) if force.size else 0.0
    return {"freqs": f, "force_n": force, "accel_ms2": accel, "peak_force": peak}


def _worst_span(bh: float, n: int) -> float:
    """mm, the tallest span a height `bh` gets when it is split by `n` braces as `brace_plan`
    splits it: each span a fifth longer than the one below, so the worst one is the top."""
    if n <= 0:
        return float(bh)
    weights = [1.2 ** k for k in range(n + 1)]
    return float(bh) * max(weights) / sum(weights)


def _stiff_brace_count(d: Design, inner, t: float, n_span: int) -> int:
    """The least number of braces at least `n_span` that keeps every panel out of the band the
    cabinet plays and lets none bend under the cone more than `PANEL_BEND` of `Xmax`.

    The span rule of `brace_plan` stays the minimum; this only ever adds to it. A panel whose
    first mode lies inside the playing band rings along with the music, and a baffle the cone
    can bend is a second diaphragm; both are cured by shorter spans, so braces are added until
    the worst span - the top one, the tallest - is out of the band and stiff enough.
    """
    bw, _bd, bh = (float(v) for v in inner)
    if bh <= 0.0 or bw <= 0.0:
        return int(n_span)
    material = getattr(d, "material", BRACE_MATERIAL)
    lp = d.lowpass_used
    band_hi = min(lp if lp > 0 else BAND_TOP, BAND_TOP)
    xmax = max(0.0, float(d.driver.xmax)) * 1e-3                 # m
    try:
        peak = cone_force(d, freqs=frequencies(61))["peak_force"]
    except (ValueError, ZeroDivisionError, OverflowError):
        peak = 0.0
    if not math.isfinite(peak):
        peak = 0.0                                    # a driver whose data does not add up
    n = int(n_span)
    while n < BRACE_MAX_COUNT:
        span = _worst_span(bh, n)
        f11 = panel_f11(bw, span, t, material)
        inside = BAND_LO <= f11 <= band_hi
        bent = (xmax > 0.0 and peak > 0.0
                and panel_bend(bw, span, t, peak, material) > PANEL_BEND * xmax)
        if not inside and not bent:
            return n
        n += 1
    return n


def _brace_free(d: Design, p, lay: dict, inner, t: float) -> list:
    """The heights (z from the inside of the bottom) where a horizontal brace may stand: the
    inside of the box less the bands of the drivers, the passive radiators, the round ports,
    the duct of a slot or a corner port, the leg of a folded slot and the terminal plate, each
    with BRACE_CLEAR."""
    bw, bd, bh = (float(v) for v in inner)
    c = BRACE_CLEAR
    taken = [(-1.0, c + t), (bh - c - t, bh + 1.0)]
    od = _driver_od(d.driver)
    for (_cx, cy) in lay.get("drivers", []):
        taken.append((cy - 0.5 * od - c, cy + 0.5 * od + c))
    got = radiator_places(d, inner, t, lay)
    if got:
        hr = 0.5 * got["shape"]["od"] + c         # a brace board reaches past a shallow
        for _key, places in got["groups"]:        # radiator, so its height is what clashes
            for (_cx, cy) in places:
                taken.append((cy - hr, cy + hr))
    if p is not None:
        m = port_mouth(d, p, inner)
        if m["kind"] == "round":
            for (_cx, cy) in lay.get("port", []):
                taken.append((cy - 0.5 * m["hole"] - c, cy + 0.5 * m["hole"] + c))
        elif m["kind"] == "slot":
            if m.get("side") != "bottom":
                return []                          # a slot up the side runs through them all
            taken.append((-1.0, m["narrow"] + t + c))
        else:
            leg = m["width"] + t
            taken += [(-1.0, leg + c), (bh - leg - c, bh + 1.0)]
    plate, py = max(0.0, float(d.terminal)), _plate_place(d, bh)
    if plate > 0.0:
        taken.append((py - 0.5 * plate - c, py + 0.5 * plate + c))
    taken.sort()
    free, z = [], 0.0
    for lo, hi in taken:
        if lo > z + t:
            free.append((z, lo - t))               # a board of t has to fit below `lo`
        z = max(z, hi)
    if z < bh:
        free.append((z, bh - t))
    return [(a, b) for a, b in free if b > a]


def brace_plan(d: Design, p, lay: dict, inner, t: float, legs=(0.0, 0.0)) -> list:
    """The heights of the window braces of a cabinet of `inner`: none when its panels are no
    taller than `brace_span`, otherwise as many as split the height into spans that are, set at
    unequal places - each span a fifth longer than the one below, so no two panels ring alike -
    and moved to the nearest height where no driver, port or plate is in the way.

    The span rule is the minimum; on top of it `_stiff_brace_count` adds braces when a panel
    would ring inside the band the cabinet plays or the cone would bend the baffle under its
    own force (see the panels in the module docstring)."""
    if not getattr(d, "braces", True):
        return []
    bw, bd, bh = (float(v) for v in inner)
    span = brace_span(t)
    n = _stiff_brace_count(d, (bw, bd, bh), t, max(0, math.ceil(bh / span) - 1))
    if n == 0:
        return []
    free = _brace_free(d, p, lay, inner, t)
    if p is not None and legs and legs[1] > 0.0:          # the leg of a folded slot
        m = port_mouth(d, p, inner)
        top = legs[1] + m["narrow"] + t + BRACE_CLEAR
        free = [(max(a, top), b) for a, b in free if b > top]
    weights = [1.2 ** k for k in range(n + 1)]
    total = sum(weights)
    want, acc = [], 0.0
    for w in weights[:-1]:
        acc += w
        want.append(bh * acc / total)
    out = []
    for z in want:
        best = None
        for a, b in free:
            q = min(max(z, a), b)
            if best is None or abs(q - z) < abs(best - z):
                best = q
        if best is None:
            continue
        if all(abs(best - o) >= t + 2.0 * BRACE_CLEAR for o in out):
            out.append(best)
    return sorted(out)


def brace_rim(inner, t: float) -> float:
    """mm, the rim a window brace keeps along the walls of a cabinet of `inner`."""
    bw, bd, _bh = (float(v) for v in inner)
    return min(max(BRACE_RIM, BRACE_RIM_T * t), 0.25 * min(bw, bd))


def brace_window(inner, t: float) -> np.ndarray:
    """The opening of a window brace in its own plane (u over the width, v over the depth):
    the inside less the rim, its corners rounded with half the rim so a router cuts it."""
    bw, bd, _bh = (float(v) for v in inner)
    r = brace_rim(inner, t)
    u0, v0, u1, v1 = r, r, bw - r, bd - r
    rad = min(0.5 * r, 0.5 * (u1 - u0), 0.5 * (v1 - v0))
    pts = []
    for cx, cy, a0 in ((u1 - rad, v0 + rad, -90.0), (u1 - rad, v1 - rad, 0.0),
                       (u0 + rad, v1 - rad, 90.0), (u0 + rad, v0 + rad, 180.0)):
        for k in range(7):
            a = math.radians(a0 + 15.0 * k)
            pts.append((cx + rad * math.cos(a), cy + rad * math.sin(a)))
    return np.asarray(pts, dtype=float)


def brace_volume(inner, t: float, count: int) -> float:
    """litre, the wood of `count` window braces in a cabinet of `inner`."""
    bw, bd, _bh = (float(v) for v in inner)
    if count <= 0:
        return 0.0
    hole = abs(float(polygon_area(brace_window(inner, t))))
    return count * (bw * bd - hole) * t * 1e-6


def cabinet(design: Design) -> dict:
    """The size of the cabinet, what is cut in it and what is left of its air.

    The shape is the golden ratio - see `_box_size` - and the duct of a vented box is built
    in full, or refused when it cannot be: see `_port_fit`. `port_layout` says how the duct
    stands and `port_legs` how long its two legs are; of a duct that is refused nothing is
    built and nothing is cut, and the cabinet is the one this design would have had without
    a port at all. With `shape` "lock" the width and the height are the ones the user filled
    in (`lock_width`, `lock_height`) and the depth follows. `vb` of the design is the **net**
    air, so the box is built big enough to hold that after the driver, the passive radiators,
    the port and the bracing (`extra`, a percentage of the box) have taken their room; `air`
    says what is really left.

    The answer is remembered for the driver and the settings it came from - it is the same
    dictionary every time, so a caller that wants to change it takes a copy first.
    """
    key = _cabinet_key(design)
    got = _CABINETS.get(key)
    if got is not None:
        return got
    d = clamp(design)
    if d.box == "passive" and d.has_radiator:
        if d.alignment == "manual":
            if d.vb > 0.0:
                d = d.with_(fb=d.pr_fb)       # the tuning follows from the mass on it
        else:
            # the grams are the work of the alignment, so a volume that still stands in the
            # fields of an earlier manual design may not keep it from searching them
            d = align(d)
    if d.vb <= 0.0 or (d.box == "vented" and d.fb <= 0.0):
        d = align(d)
    p = port_of(d) if d.box == "vented" else None
    t = d.thickness
    lay = driver_layout(d, port=p)
    driver = driver_displacement(d.driver) * d.cones
    coupling = isobaric_volume(d)
    plate = isobaric_plate_volume(d)
    radiator = radiator_displacement(d)
    occupied = driver + coupling + plate + radiator
    brace = min(BRACE_MAX, max(0.0, d.extra)) / 100.0
    driver_depth = _num(d.driver.depth, tr("Depth"))
    depth_min = driver_depth + DRIVER_CLEAR
    if d.isobaric != "off":
        depth_min = max(depth_min, pair_depth(d))
    bw, bd, bh, layout, legs, port = _port_fit(d, p, lay, occupied, brace, depth_min)
    # the mouth of a refused duct is not cut, and a cabinet that gave its front back to the
    # air of an isobaric pair has no room left for it: `mouth_port` is the port whose mouth
    # the baffle really carries, and everything that places holes on it works on that
    mouth_port = p if p is None or layout != "refused" or d.isobaric == "off" else None
    # the window braces are wood in the box like the driver is: the box grows round them, so
    # the net air stays what the alignment asked for (twice, so their number settles)
    braces, wood = [], 0.0
    for _ in range(2):
        lay_in = driver_layout(d, bw, bh, mouth_port, (bw, bd, bh),
                               mouth_room=mouth_port is not None)
        braces = brace_plan(d, mouth_port, lay_in, (bw, bd, bh), t, legs)
        wood_now = brace_volume((bw, bd, bh), t, len(braces))
        if abs(wood_now - wood) < 1e-9:
            break
        wood = wood_now
        bw, bd, bh, layout, legs, port = _port_fit(d, p, lay, occupied + wood, brace,
                                                   depth_min)
    lay_in = driver_layout(d, bw, bh, mouth_port, (bw, bd, bh),
                           mouth_room=mouth_port is not None)
    braces = brace_plan(d, mouth_port, lay_in, (bw, bd, bh), t, legs)
    wood = brace_volume((bw, bd, bh), t, len(braces))
    inner = bw * bd * bh * 1e-6                                        # mm3 -> litre
    bracing = brace * inner
    air = {"target": d.vb, "gross": inner, "driver": driver, "coupling": coupling,
           "plate": plate, "radiator": radiator, "port": port, "bracing": bracing,
           "braces": wood,
           "net": max(0.0, inner - occupied - port - bracing - wood)}
    m = port_mouth(d, p, (bw, bd, bh)) if p is not None else None
    clear = port_clear(p, m)
    room = bd - clear
    if m is not None and m["kind"] == "slot" and m["side"] == "bottom":
        # a slot that lies along the bottom can turn up the inside of the back wall
        room = max(room, bd + bh - m["narrow"] - t - clear)
    out = {"design": d, "port": p, "thickness": t, "inner": (bw, bd, bh),
           "outer": _outer(boxgen.box_size(bw, bd, bh, t, inner=True, lid="closed"),
                           d.recess),
           "air": air, "layout": lay, "mouth_port": mouth_port,
           "port_room": room, "port_layout": layout, "port_legs": legs, "braces": braces}
    if len(_CABINETS) > 64:
        _CABINETS.clear()
    _CABINETS[key] = out
    return out


def air_volume(design: Design) -> dict:
    """The litres: `target`, `gross`, `driver`, `coupling`, `plate`, `radiator`, `port`,
    `bracing`, `net`.

    The physics works on the net volume, the saw works on the walls, and this is where the
    two meet. When the cabinet is smaller than the alignment asked for - a "lock" shape
    with a fixed width and height - `net` is smaller than `target` and `warnings` says so.
    """
    return dict(cabinet(design)["air"])


def built_design(design: Design) -> Design:
    """The design as the cabinet really is: the alignment filled in and the net volume.

    The dialog plots its curves on this, so that what the user sees is the box he builds
    and not the wish he started from.
    """
    cab = cabinet(design)
    built = cab["design"]
    if built.driver is not design.driver:
        # the cabinet is remembered for the numbers of a driver and not for the object,
        # so this one may come from a design with another driver of the same data; the
        # design that is really built is this one, with its own driver in it
        built = built.with_(driver=design.driver)
    built = built.with_(vb=round(cab["air"]["net"], 3))
    # the cabinet is remembered for the numbers of the box alone, and the chain of blocks
    # is not one of them: it changes the curves and never the shape of the box. The
    # curves are worked out on the design that is really built, so the chain comes along
    # here - and only the blocks that can be worked out, as everywhere else
    built.dsp = tuple(b for b in design.dsp if sdsp.usable(b))
    return built


def box_resonance(design: Design) -> float:
    """Hz, where the finished box rings: the tuning of a vented box, the resonance of the
    air spring in a sealed one.

    The box of a sealed cabinet is a spring in series with the suspension, so the resonance
    goes up by the ratio of the volumes: `fc = fs sqrt(1 + Vas / Vb)`, with `Vas` of the
    group - `count` drivers together need `count` times the volume.
    """
    d = built_design(design)
    if d.box == "vented":
        return max(0.0, d.fb)
    g = group(d)
    return g["fs"] * math.sqrt(1.0 + g["vas"] / max(1e-6, d.vb * 1e-3))


# --------------------------------------------------------------------------
#  the panels
# --------------------------------------------------------------------------

def _circle(cx: float, cy: float, dia: float) -> np.ndarray:
    """The loop of a round hole of `dia` millimetres, centred on (cx, cy)."""
    n = max(24, int(_num(dia, "d")) // 3)
    a = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    return np.column_stack([cx + 0.5 * dia * np.cos(a), cy + 0.5 * dia * np.sin(a)])


def _rect_loop(cx: float, cy: float, wide: float, high: float) -> np.ndarray:
    """The loop of a rectangular hole, centred on (cx, cy)."""
    wx, hy = 0.5 * wide, 0.5 * high
    return np.array([[cx - wx, cy - hy], [cx + wx, cy - hy],
                     [cx + wx, cy + hy], [cx - wx, cy + hy]], dtype=float)


def _triangle(x: float, y: float, leg: float, sx: float, sy: float) -> np.ndarray:
    """The loop of a right triangle with the right angle on (x, y) and both legs `leg`."""
    return np.array([[x, y], [x + sx * leg, y], [x, y + sy * leg]], dtype=float)


#: mm a hole may be off in `_fits`: what floating point leaves of a circle placed on the margin
FIT_EPS = 1e-6


def _fits(loops, x0: float, y0: float, x1: float, y1: float) -> bool:
    """Whether every loop lies inside the rectangle, with nothing hanging over (a hole that
    lies exactly on the edge fits: within FIT_EPS, the rounding of its circle points)."""
    for q in loops:
        p = np.asarray(q, dtype=float)
        if len(p) < 3:
            return False
        if (p[:, 0].min() < x0 - FIT_EPS or p[:, 0].max() > x1 + FIT_EPS
                or p[:, 1].min() < y0 - FIT_EPS or p[:, 1].max() > y1 + FIT_EPS):
            return False
    return True


def _rect_panel(name: str, wide: float, high: float, x_col, y_col, z_col, off,
                t: float) -> boxgen.Panel:
    """A plain rectangular panel of `t` millimetres, standing where the matrix puts it.

    The matrix is the same shape as the ones of `boxgen`: its columns are the local u, v
    and the direction the panel is extruded in, so `cabinet_manifolds` and
    `boxgen.panels_to_drawing` understand it without more.
    """
    pts = np.array([[0.0, 0.0], [wide, 0.0], [wide, high], [0.0, high]], dtype=float)
    M = np.eye(4, dtype=float)
    M[:3, :3] = np.column_stack([np.asarray(c, dtype=float)
                                 for c in (x_col, y_col, z_col)])
    M[:3, 3] = np.asarray(off, dtype=float)
    return boxgen.Panel(name, VPath(np.ascontiguousarray(pts), True, filled=True), M, t, {})


def butt_panels(bw: float, bd: float, bh: float, t: float, recess: float = 0.0) -> list:
    """The six panels of the cabinet with butt joints, in the order of `PANELS`.

    The bottom and the lid own the whole footprint of the box, the sides stand between
    them and run the full depth, and the baffle and the back fill the frame those four
    leave: `bw` x `bh`. Nothing overlaps and the outside is exactly the size of the box,
    which is what a cabinet of MDF cut on a panel saw is. The edges are square: the
    strength comes from the glue, the screws and the bracing, not from the joints - for a
    thin sheet the finger joints of `boxgen` are the better choice, see `joints`.
    """
    W, D, H = bw + 2.0 * t, bd + 2.0 * t, bh + 2.0 * t
    r = max(0.0, float(recess))
    lab = boxgen.PANEL_LABELS
    # with a recess the bottom, the lid and the sides run `r` further forward than the baffle,
    # which stays where it is: everything inside the box is where it was, the frame in front
    # of it is new (it starts at y = -r)
    return [
        _rect_panel(lab["bottom"], W, D + r, boxgen.X, boxgen.Y, boxgen.Z, (0.0, -r, 0.0), t),
        _rect_panel(lab["front"], bw, bh, boxgen.X, boxgen.Z, -boxgen.Y, (t, t, t), t),
        _rect_panel(lab["back"], bw, bh, -boxgen.X, boxgen.Z, boxgen.Y,
                    (W - t, D - t, t), t),
        _rect_panel(lab["left"], D + r, bh, boxgen.Y, boxgen.Z, boxgen.X, (0.0, -r, t), t),
        _rect_panel(lab["right"], D + r, bh, -boxgen.Y, boxgen.Z, -boxgen.X, (W, D, t), t),
        _rect_panel(lab["lid"], W, D + r, boxgen.X, boxgen.Y, boxgen.Z, (0.0, -r, H - t), t),
    ]


def _outer(size, recess: float) -> tuple:
    """The outside of the cabinet: a recessed front makes it that much deeper."""
    w, dpt, h = (float(v) for v in size)
    return (w, dpt + max(0.0, float(recess)), h)


def grille_note(design: Design, inner, t: float) -> str:
    """What the cut list says on the baffle of a recessed front: how deep and the grille."""
    r = float(getattr(design, "recess", 0.0))
    if r <= 0.0:
        return ""
    bw, _bd, bh = (float(v) for v in inner)
    return tr("set back {r} mm behind the front edges: room for a grille of {w} x {h} mm, at "
              "most {r} mm deep less what the driver frames stand out").format(
                  r=round(r), w=round(bw), h=round(bh))


def _duct_length(cab: dict) -> float:
    """mm, how long the part of the duct of a slot or corner port is that runs from the
    baffle: the length of the shelf or corner panel that closes it.

    `lphys` is the length the tuning asks for and a straight duct is exactly that long,
    never closer to the back wall than `PORT_BACK`. A duct that is longer turns up the
    inside of the back wall, so the panel that starts at the baffle stops where the bend
    is - the rest of the duct stands there vertically and `port_panels` gives it its own
    panel. A port that is refused has no duct at all, so it has no length either.
    """
    if cab["port"] is None or cab["port_layout"] == "refused":
        return 0.0
    if cab["port_layout"] == "folded":
        m = port_mouth(cab["design"], cab["port"], cab["inner"])
        return max(1.0, cab["inner"][1] - m["narrow"] - cab["thickness"])
    m = port_mouth(cab["design"], cab["port"], cab["inner"])
    return max(1.0, min(float(cab["port"]["lphys"]),
                        cab["inner"][1] - port_clear(cab["port"], m)))


def port_panels(design: Design, cab: dict = None) -> list:
    """The panels a slot or a corner port needs to become a duct, as `boxgen.Panel` objects.

    The mouth of a slot lies against a wall of the baffle opening and the duct runs on from
    there to the front; the shelf closes it at the other side, `narrow` millimetres from
    that wall, from the baffle to the depth `lphys`. A duct that is folded (`port_layout`)
    gets a second panel: the shelf stops in the corner and the `Port back panel` closes the
    leg that stands up along the inside of the back wall. A corner port needs one panel in
    every corner, standing on the hypotenuse of the triangle and running to the same depth -
    the two walls of the box are the other sides of its duct. A round port needs nothing
    here: its tube comes from `port_tube`.
    """
    cab = cab if cab is not None else cabinet(design)
    d, p = cab["design"], cab["port"]
    if p is None or cab["port_layout"] == "refused":
        return []
    bw, bd, bh = cab["inner"]
    t = cab["thickness"]
    m = port_mouth(d, p, cab["inner"])
    L = _duct_length(cab)
    if m["kind"] == "slot":
        if m["side"] == "side":
            return [_rect_panel(tr("Port shelf"), L, bh, boxgen.Y, boxgen.Z, boxgen.X,
                                (t + m["narrow"], t, t), t)]
        shelf = _rect_panel(tr("Port shelf"), bw, L, boxgen.X, boxgen.Y, boxgen.Z,
                            (t, t, t + m["narrow"]), t)
        if cab["port_layout"] != "folded":
            return [shelf]
        _, leg = cab["port_legs"]
        return [shelf,
                _rect_panel(tr("Port back panel"), bw, leg + t, boxgen.X, boxgen.Z,
                            boxgen.Y, (t, t + bd - m["narrow"] - t, t + m["narrow"]), t)]
    if not m["corners"]:
        return []
    out, r2 = [], math.sqrt(0.5)
    for (cx, cz), (sx, sz) in _corners(bw, bh, t):
        p0 = np.array([cx + sx * m["width"], 0.0, cz], dtype=float)
        h = np.array([-sx * r2, 0.0, sz * r2])          # along the hypotenuse
        if float(np.dot(np.cross(h, boxgen.Y), np.array([sx, 0.0, sz]))) < 0.0:
            h, p0 = -h, np.array([cx, 0.0, cz + sz * m["width"]], dtype=float)
        e = np.cross(h, boxgen.Y)                        # away from the corner
        out.append(_rect_panel(tr("Corner panel"), m["width"] * math.sqrt(2.0), L,
                               h, boxgen.Y, e, (float(p0[0]), t, float(p0[2])), t))
    return out


def _inner_rect(key: str, bw: float, bd: float, bh: float, t: float,
                joints: str = "butt") -> tuple:
    """(x0, y0, x1, y1) of the part of a panel a hole may be cut in, in its own plane.

    A finger-jointed panel of boxgen sticks out with its fingers by one thickness on all
    sides, so its usable flat is its outline shrunk by that thickness; a butt-jointed panel
    is a plain rectangle and its whole face is usable. The planes of the panels differ: the
    front and the back are the size of the opening, the others carry the walls next to them.
    """
    if joints == "fingers":
        if key == "bottom":
            return (t, t, t + bw, t + bd)
        if key == "lid":
            return (0.0, t, bw, bd)
        if key in ("left", "right"):
            return (t, 0.0, t + bd, bh)
        return (0.0, 0.0, bw, bh)
    if key in ("bottom", "lid"):
        return (0.0, 0.0, bw + 2.0 * t, bd + 2.0 * t)
    if key in ("left", "right"):
        return (0.0, 0.0, bd + 2.0 * t, bh)
    return (0.0, 0.0, bw, bh)


def panel_holes(design: Design, cab: dict = None) -> dict:
    """What is cut in every panel, in the plane of that panel, with a note for the saw.

    The front is the baffle and carries everything that is cut: the seat of every driver
    with its bolt holes, and the mouth of the port - all mouths are in the baffle, so a
    round port gets its tubes under the drivers, a slot one wide opening along the bottom
    edge or along the edge of one side, and a corner port a triangle in each of the four
    corners. The back carries the terminal plate and a passive radiator stands in the panel the
    design picked for it - the baffle, the left wall or the back - with its bolt holes.
    Everything stays BAFFLE_MARGIN inside the flat part of the panel, so no hole cuts into a
    joint; the mouth of a slot or of a corner
    port is the exception, because it lies against the wall the duct runs on - it may touch
    the edge of the panel but not hang over it. `fits` says whether it really does, and
    `warnings` reports the panels that do not.
    """
    cab = cab if cab is not None else cabinet(design)
    d, p = cab["design"], cab["port"]
    bw, bd, bh = cab["inner"]
    t = cab["thickness"]
    lay = _baffle_layout(cab, bw, bh)
    out = {key: {"loops": [], "note": "", "fits": True} for key in PANELS}
    notes = {key: [] for key in PANELS}
    edge = []                     # the loops that by design lie against the edge
    if lay["drivers"]:
        seat = _num(d.driver.cutout, tr("Cutout")) + CUT_CLEAR
        for (cx, cy) in lay["drivers"]:
            out["front"]["loops"].append(_circle(cx, cy, max(1.0, seat)))
        bc = _num(d.driver.bolt_circle, tr("Bolt circle"))
        nb = max(0, int(d.driver.bolts))
        if bc > 0.0 and nb > 0:
            hole = _num(d.driver.bolt_d, tr("Bolt")) + BOLT_CLEAR
            for (cx, cy) in lay["drivers"]:
                for i in range(nb):
                    a = 2.0 * math.pi * (i + 0.5) / nb
                    out["front"]["loops"].append(
                        _circle(cx + 0.5 * bc * math.cos(a), cy + 0.5 * bc * math.sin(a),
                                max(1.0, hole)))
        notes["front"].append(tr("driver seat Ø {d} mm").format(d=round(seat)))
    if p is not None and cab["port_layout"] != "refused":
        # a port that is refused is not built, so nothing of it is cut in the baffle either
        m = port_mouth(d, p, cab["inner"])
        if m["corners"]:
            leg = m["width"]
            for (cx, cz), (sx, sz) in _corners(bw, bh, 0.0):
                edge.append(_triangle(cx, cz, leg, sx, sz))
        elif m["kind"] == "slot":
            edge.append(_rect_loop(0.5 * m["width"], 0.5 * m["height"],
                                   m["width"], m["height"]))
        else:
            for (cx, cy) in lay["port"]:
                out["front"]["loops"].append(_circle(cx, cy, max(m["hole"], m["height"])))
        notes["front"].append(tr("port mouth {a} mm2").format(a=round(m["area"])))
    got = radiator_places(d, cab["inner"], t, lay)
    if got:
        # the radiator is cut in the panel the design picked for it, which is not always the
        # baffle; in the side it is the walls, seen from inside the box
        sh = got["shape"]
        hole = sh["bolt_d"] + BOLT_CLEAR
        for key, places in got["groups"]:
            for (cx, cy) in places:
                out[key]["loops"].append(_circle(cx, cy, max(1.0, sh["seat"])))
            if sh["bolts"] > 0 and sh["bolt_circle"] > 0.0 and sh["bolt_d"] > 0.0:
                for (cx, cy) in places:
                    for i in range(sh["bolts"]):
                        a = 2.0 * math.pi * (i + 0.5) / sh["bolts"]
                        out[key]["loops"].append(
                            _circle(cx + 0.5 * sh["bolt_circle"] * math.cos(a),
                                    cy + 0.5 * sh["bolt_circle"] * math.sin(a),
                                    max(1.0, hole)))
            notes[key].append(tr("radiator seat Ø {d} mm").format(d=round(sh["seat"])))
            if key != "front":
                hx0, hy0, hx1, hy1 = _inner_rect(key, bw, bd, bh, t, d.joints)
                if not _fits(out[key]["loops"], hx0 + BAFFLE_MARGIN, hy0 + BAFFLE_MARGIN,
                             hx1 - BAFFLE_MARGIN, hy1 - BAFFLE_MARGIN):
                    out[key]["fits"] = False
    out["front"]["loops"].extend(edge)
    fx0, fy0, fx1, fy1 = _inner_rect("front", bw, bd, bh, t, d.joints)
    rest = [q for q in out["front"]["loops"] if not any(q is w for w in edge)]
    if rest and not _fits(rest, fx0 + BAFFLE_MARGIN, fy0 + BAFFLE_MARGIN,
                          fx1 - BAFFLE_MARGIN, fy1 - BAFFLE_MARGIN):
        out["front"]["fits"] = False
    if edge and not _fits(edge, fx0, fy0, fx1, fy1):
        out["front"]["fits"] = False
    plate = _num(d.terminal, tr("Terminal plate"))
    if plate > 0.0:
        out["back"]["loops"].append(_rect_loop(0.5 * bw, _plate_place(d, bh), plate, plate))
        notes["back"].append(tr("terminal plate {s} mm").format(s=round(plate)))
    if not _fits(out["back"]["loops"], BAFFLE_MARGIN, BAFFLE_MARGIN,
                 bw - BAFFLE_MARGIN, bh - BAFFLE_MARGIN):
        out["back"]["fits"] = False
    for key, parts in notes.items():
        if parts:
            out[key]["note"] = ", ".join(parts)
    return out


def isobaric_panels(design: Design, cab: dict = None) -> list:
    """The plates behind the baffle on which the second drivers of an isobaric pair sit."""
    cab = cab if cab is not None else cabinet(design)
    d = cab["design"]
    if d.isobaric == "off":
        return []
    lay = cab.get("layout") or {}
    drivers = lay.get("drivers") or []
    if not drivers:
        bw, _bd, bh = (float(v) for v in cab["inner"])
        lay = _baffle_layout(cab, bw, bh)
        drivers = lay.get("drivers") or []
    if not drivers:
        return []
    t = cab["thickness"]
    chamber = chamber_depth(d)
    size = isobaric_plate_size(d)
    seat = max(1.0, _num(d.driver.cutout, tr("Cutout")) + CUT_CLEAR)
    holes = [_circle(0.5 * size, 0.5 * size, seat)]
    bc = _num(d.driver.bolt_circle, tr("Bolt circle"))
    nb = max(0, int(d.driver.bolts))
    if bc > 0.0 and nb > 0:
        bolt = max(1.0, _num(d.driver.bolt_d, tr("Bolt")) + BOLT_CLEAR)
        for i in range(nb):
            a = 2.0 * math.pi * (i + 0.5) / nb
            holes.append(_circle(0.5 * size + 0.5 * bc * math.cos(a),
                                 0.5 * size + 0.5 * bc * math.sin(a), bolt))
    fits = _fits(holes, BAFFLE_MARGIN, BAFFLE_MARGIN, size - BAFFLE_MARGIN,
                 size - BAFFLE_MARGIN)
    note = tr("isobaric plate {d} mm behind the front").format(d=round(chamber))
    out = []
    for n, (cx, cy) in enumerate(drivers, 1):
        panel = _rect_panel(tr("Isobaric plate {n}").format(n=n), size, size,
                            boxgen.X, boxgen.Z, boxgen.Y,
                            (t + cx - 0.5 * size, t + chamber, t + cy - 0.5 * size), t)
        out.append({"panel": panel, "holes": holes, "name": "iso",
                    "label": str(panel.name), "note": note, "fits": bool(fits)})
    return out


def design_panels(design: Design) -> list:
    """The panels of the cabinet, with the holes that are cut in them.

    With `joints` "butt" the box is six rectangles that are glued and screwed together (see
    `butt_panels`); with "fingers" it is `boxgen.box_panels` with a fixed lid, which stands
    up square out of six laser-cut panels. A Panel of boxgen carries one outline and no
    holes, so the holes of the speaker go next to it: every item is `{"panel": the Panel,
    "holes": the loops in its plane, "name", "label", "note", "fits"}`.
    `cabinet_drawing` and `cabinet_manifolds` work on these. What a slot or a corner port
    needs to close its duct is not one of the six walls, so it comes after them: the shelf
    or the four corner panels of `port_panels`.
    """
    cab = cabinet(design)
    bw, bd, bh = cab["inner"]
    t = cab["thickness"]
    holes = panel_holes(design, cab)
    if cab["design"].joints == "fingers":
        panels = boxgen.box_panels(bw, bd, bh, t, lid="closed")
    else:
        panels = butt_panels(bw, bd, bh, t, cab["design"].recess)
    items = []
    grille = grille_note(cab["design"], cab["inner"], t)
    for key, panel in zip(PANELS, panels):
        note = holes[key]["note"]
        if key == "front" and grille:
            note = ", ".join(x for x in (note, grille) if x)
        items.append({"panel": panel, "holes": holes[key]["loops"], "name": key,
                      "label": str(boxgen.PANEL_LABELS[key]),
                      "note": note, "fits": holes[key]["fits"]})
    window = brace_window(cab["inner"], t)
    for k, z in enumerate(cab.get("braces", [])):
        panel = _rect_panel(tr("Brace {n}").format(n=k + 1), bw, bd, boxgen.X, boxgen.Y,
                            boxgen.Z, (t, t, t + z), t)
        items.append({"panel": panel, "holes": [window], "name": str(panel.name),
                      "label": str(panel.name),
                      "note": tr("window brace at {z} mm from the bottom, rim {r} mm").format(
                          z=round(z), r=round(brace_rim(cab["inner"], t))),
                      "fits": True})
    for item in isobaric_panels(cab["design"], cab):
        items.append(item)
    for panel in port_panels(cab["design"], cab):
        note = tr("port duct {l} mm").format(l=round(cab["port"]["lphys"]))
        if str(panel.name) == str(tr("Corner panel")):
            note = note + ", " + tr("edges at 45 degrees")
        items.append({"panel": panel, "holes": [], "name": str(panel.name),
                      "label": str(panel.name), "note": note, "fits": True})
    return items


def cut_list(design: Design) -> list:
    """The rows for the saw: the name of the panel, the size over the fingers, the
    thickness, how many and what is cut in it."""
    items = design_panels(design)
    rows = []
    for it in items:
        pts = np.asarray(it["panel"].points, dtype=float)
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        rows.append({"name": it["label"], "width": math.ceil(float(hi[0] - lo[0])),
                     "height": math.ceil(float(hi[1] - lo[1])),
                     "thickness": it["panel"].thickness, "qty": 1, "note": it["note"]})
    return rows


def cut_list_text(design: Design) -> str:
    """The cut list as text: a header and one line per panel, in columns."""
    rows = cut_list(design)
    head = (tr("Panel"), tr("Width"), tr("Height"), tr("Thickness"), tr("Note"))
    body = [(r["name"], f'{r["width"]:g}', f'{r["height"]:g}', f'{r["thickness"]:g}',
             r["note"]) for r in rows]
    table = [head] + body
    wide = [max(len(str(row[i])) for row in table) for i in range(len(head))]
    lines = ["  ".join(str(row[i]).ljust(wide[i]) for i in range(len(head))).rstrip()
             for row in table]
    return "\n".join(lines)


def cabinet_drawing(design: Design, layer: str = None, label_layer: str = None,
                    labels: bool = True, gap: float = 2.0) -> Drawing:
    """The panels on a drawing, each with its holes, so one can be cut out of the sheet.

    Like `boxgen.panels_to_drawing`, but every hole of the speaker is added too, on the
    same cut layer and with the same source number as the outline of its panel: arranging
    or moving the panel then takes its holes along. The holes are not filled, so the laser
    cuts them as separate closed contours.
    """
    layer = layer or default_layer_names("cut")[0]
    if label_layer is None:
        label_layer = default_layer_names("engrave")[0]
    dr = Drawing()
    dr.ensure_layer(layer, "#ff0000", "cut")
    if labels and label_layer:
        dr.ensure_layer(label_layer, "#0000ff", "engrave")
    x = 0.0
    for i, it in enumerate(design_panels(design)):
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


def _orient(loop, counter_clockwise: bool) -> np.ndarray:
    """The loop as (n, 2), made to run counter clockwise (or clockwise) round its area."""
    q = np.asarray(loop, dtype=float)
    if polygon_area(q) < 0.0:
        q = q[::-1]
    return np.ascontiguousarray(q if counter_clockwise else q[::-1])


def cabinet_manifolds(design: Design) -> list:
    """The panels as volumes for the 3D model, every hole cut clean through.

    The outline runs counter clockwise and the holes clockwise, so the fill rule NonZero
    of the cross section leaves the holes out. The port tube itself is not one of the
    panels: it is printed or built from strips and is not modelled here.
    """
    out = []
    for it in design_panels(design):
        panel = it["panel"]
        loops = [_orient(panel.points, True)] + [_orient(q, False) for q in it["holes"]]
        cs = mf.CrossSection(loops, mf.FillRule.NonZero)
        out.append(cs.extrude(float(panel.thickness))
                   .transform(np.ascontiguousarray(panel.matrix()[:3], dtype=np.float64)))
    return out


# --------------------------------------------------------------------------
#  what the dialog shows
# --------------------------------------------------------------------------

#: the names of the box types and the alignments
BOX_LABELS = {"sealed": tr("Sealed"), "vented": tr("Vented"),
              "passive": tr("Passive radiator")}
ALIGNMENT_LABELS = {"flat": tr("Flat alignment"), "compact": tr("Compact alignment"),
                    "qb3": tr("QB3 quasi-Butterworth"),
                    "sbb4": tr("SBB4 super boom box"), "c4": tr("C4 Chebyshev"),
                    "ebs": tr("EBS extended bass shelf"),
                    "qc": tr("QC quasi-Chebyshev"),
                    "manual": tr("Manual alignment")}


def model_sensitivity(design: Design) -> float:
    """dB SPL 1 W / 1 m of the finished box, in the middle of its passband.

    This is what the Thiele-Small data of the driver make, in the half space of a cabinet
    on the floor; a datasheet usually quotes free field and sometimes 2.83 V instead of
    1 W, which together is a few decibels. `warnings` only reports a gross difference.
    Always at one metre, whatever the listening distance of the design says: a sensitivity
    of the driver at another distance is not the number a datasheet holds. The coil is taken
    cold, because a sensitivity is measured with so little power that the wire of the coil
    has nothing to heat; the heating of the coil at full power is `Design.coil_rise_k`.
    """
    return float(bandwidth(built_design(design).with_(distance=R_MIC,
                                                      hot_coil=False))["plateau"])


def min_impedance(design: Design) -> float:
    """ohm, the lowest |Z| of the cabinet over the range of the model."""
    d = built_design(design)
    r = response(d.driver, d)
    return float(np.min(np.abs(r["impedance"])))


def _epdr_factor_table(steps: int = 91) -> np.ndarray:
    """the worst peak dissipation of a class-B output device against the phase of its load.

    One device of a class-B stage with rail `V` drives `v = m V sin x` into `|Z|` at phase
    `theta`, so it burns `(V - v) i = V^2 / |Z| (1 - m sin x) m sin(x - theta)`. The factor is
    the most of `(1 - m sin x) m sin(x - theta)` over the moment `x` and the level `0 < m <= 1`:
    a quarter for a resistor (at half the rail), more for a reactive load.
    """
    x = np.linspace(0.0, 2.0 * math.pi, 1441)[:, None]
    m = np.linspace(0.0, 1.0, 201)[None, :]
    rail = (1.0 - m * np.sin(x)) * m                   # what stands over the device, times m
    return np.array([float((rail * np.sin(x - t)).max())
                     for t in np.radians(np.linspace(0.0, 90.0, steps))])


_EPDR_FACTOR = _epdr_factor_table()


def epdr_curve(z) -> np.ndarray:
    """ohm, the EPDR of a complex impedance at every frequency: `|Z| / (4 k(theta))` with `k`
    the worst peak dissipation of `_epdr_factor_table` at the phase of the load, so a resistor
    R has an EPDR of R and a reactive load less than its modulus."""
    z = np.asarray(z, dtype=complex)
    theta = np.minimum(np.degrees(np.abs(np.angle(z))), 90.0)
    k = np.interp(theta, np.linspace(0.0, 90.0, _EPDR_FACTOR.size), _EPDR_FACTOR)
    return np.abs(z) / (4.0 * k)


def epdr(z) -> float:
    """ohm, the lowest EPDR (equivalent peak dissipation resistance, Keith Howard, Stereophile
    2006) of a load over the band: the resistor that would heat the output transistors of a
    class-B amplifier as much as this load does at its hardest point. Pass a `Design` (its own
    impedance curve is used) or a complex impedance array; a pure resistor of R ohm has an EPDR
    of R, and a phase angle makes it lower than `|Z|`.
    """
    if isinstance(z, Design):
        z = response(z.driver, built_design(z))["impedance"]
    z = np.asarray(z, dtype=complex)
    z = z[np.isfinite(z) & (np.abs(z) > 0.0)]
    return float(np.min(epdr_curve(z))) if z.size else 0.0


def _pair_depth_note(design: Design) -> str:
    """why an isobaric cabinet that comes out bigger than its alignment is bigger: the depth
    of the pair - the coupling chamber and the second driver on its plate - is what the box
    cannot get under, so the litres it holds are more than the alignment asked for."""
    cab = cabinet(design)
    d, air = cab["design"], cab["air"]
    if d.isobaric == "off" or air["net"] <= air["target"] * (1.0 + VOLUME_DEEP) + 0.5:
        return ""
    deep = pair_depth(d)
    if cab["inner"][1] > deep + 1.0:              # here the air sets the depth, not the pair
        return ""
    return tr("The depth of the box is what an isobaric pair asks for: {deep} mm of coupling "
              "chamber and second driver behind the plate. The box cannot be smaller and holds "
              "{net} litre instead of the {want} litre of the alignment; the curves show this "
              "cabinet.").format(deep=round(deep), net=round(air["net"], 1),
                                 want=round(air["target"], 1))


def warnings(design: Design) -> list:
    """What is wrong with this cabinet, as sentences for the dialog."""
    cab = cabinet(design)
    d, air = built_design(design), cab["air"]
    out = list(port_warnings(design, cab)) + radiator_warnings(d)
    if d.box == "vented" and (design.alignment in VENTED_TABLES or design.alignment == "qc"):
        note = table_note(design)
        if note:
            out.append(note)
    if holes_note(design.driver):
        out.append(holes_note(design.driver))
    note = radiator_room_note(d, cab)
    if note:
        out.append(note)
    if d.box == "passive" and d.has_radiator and not d.has_radiator_shape:
        out.append(tr("The box is tuned for a passive radiator, but no radiator is chosen, so "
                      "nothing is cut for it: pick one to get its hole and the room behind "
                      "it."))
    if d.driver.kind == MIDBASS_KIND:
        out.append(tr("{name} is a midbass made for a horn: in this box it humps {db} dB; the "
                      "horn-loaded top is what it is for.").format(
                          name=d.driver.name, db=round(bandwidth(d)["ripple"], 1)))
    if (d.box == "vented" and cab["port"] is not None
            and cab["port_layout"] != "refused"
            and d.joints == "fingers" and d.port_kind in ("slot", "corners")):
        out.append(tr("The mouth of a {kind} lies against the edge of the baffle and "
                      "cuts away its finger joints: butt joints are the right choice "
                      "for this port.").format(kind=str(PORT_KINDS[d.port_kind]["label"])))
    bad = [it["label"] for it in design_panels(design) if not it["fits"]]
    if bad:
        out.append(tr("The holes of {panels} do not fit with {m} mm of margin: this cabinet "
                      "is too small for this driver and port.").format(
                          panels=", ".join(bad), m=BAFFLE_MARGIN))
    if air["net"] < air["target"] - 0.5:
        out.append(tr("The cabinet holds {net} litre, not the {want} litre of the "
                      "alignment, so it will come lower than the curve says.").format(
                          net=round(air["net"], 1), want=round(air["target"], 1)))
    elif air["net"] > air["target"] * (1.0 + VOLUME_DEEP) + 0.5:
        # the drivers and the mouth of the duct need a front that holds more air than the
        # alignment wants; that front is the cabinet, and the curves are the curves of it
        out.append(tr("The cabinet holds {net} litre instead of the {want} litre of the "
                      "alignment: the driver and its port need a front of {wide} x {high} mm, "
                      "so it cannot be smaller. The curves show this cabinet.").format(
                          net=round(air["net"], 1), want=round(air["target"], 1),
                          wide=round(cab["inner"][0]), high=round(cab["inner"][2])))
    pair = _pair_depth_note(design)
    if pair:
        out.append(pair)
    if d.driver.spl > 0.0:
        got = model_sensitivity(d)
        if abs(got - d.driver.spl) > SENS_TOL:
            out.append(tr("The datasheet says {want} dB but the Thiele-Small data of this "
                          "driver give {got} dB for this box; the alignment is computed on "
                          "the model.").format(want=round(d.driver.spl, 1), got=round(got, 1)))
    lp = d.lowpass_used
    if d.hot_coil:
        comp = power_compression(d)
        if comp["over"]:
            out.append(tr("The voice coil of this driver comes to {t} °C at the power of this "
                          "design, over the {max} °C its winding survives: a hot coil costs "
                          "{db} dB and does not last; lower the power or take a driver that "
                          "takes more.").format(t=round(comp["temp_c"]), max=round(COIL_MAX),
                                                db=round(comp["db"], 1)))
    if d.box in ("vented", "sealed", "passive") and lp > 0.0:
        low = sm.lowest(cab["inner"], d.c)
        pair = sm.coupling(cab, low)
        if low["f"] < MODE_LOWPASS * lp and pair["heard"] >= sm.HEARD_MODE:
            out.append(tr("The air inside rings at {f} Hz over the {axis}, where the low-pass "
                          "of {lp} Hz has only begun to cut, and {way} lets it out: damp the "
                          "walls ({a} m2) or lower the low-pass.").format(
                              f=round(low["f"]), axis=low["axis"], lp=round(lp),
                              way=sm.way_out(pair), a=f"{lining_area(cab['inner']):.2f}"))
    return out


#: the part of the net air a sealed box is filled with, loosely: polyester or wool makes it act
#: a little larger and damps the air that rings inside it
FILL_PART = 0.75
#: mm, the lining of a vented box and of a top, and how far past the top of the band a standing
#: wave is still heard out of the box, through its mouth or through its cone: both are numbers of
#: the standing waves themselves, which live in `speaker_modes`, and are named here too because the
#: damping and the warnings of this file work on them
LINING_MM, MODE_LOWPASS = sm.LINING_MM, sm.MODE_LOWPASS


def box_modes(inner, c: float = C_AIR) -> list:
    """(Hz, axis) of the first standing wave between every pair of walls, lowest first: half a
    wavelength over the inside width, depth and height, which are the three axial notes of
    `speaker_modes.modes`."""
    names = (tr("width"), tr("depth"), tr("height"))
    out = [(sm.fundamental(v, c), n) for v, n in zip(inner, names)]
    return sorted(out)


def lining_area(inner) -> float:
    """m2 of lining for the back, the lid and one side of a box of `inner` mm: the walls where
    the waves that ring between them are damped without lining every wall."""
    bw, bd, bh = (float(v) * 1e-3 for v in inner)
    return bw * bh + bw * bd + bd * bh


def damping(design: Design, cab: dict = None) -> dict:
    """What damps this box and how much of it: a sealed box is filled loosely, a vented one is
    lined on three walls with the duct and its end left free, and a passive one with the
    diaphragm and the room around it left free."""
    cab = cab if cab is not None else cabinet(design)
    d, air = cab["design"], cab["air"]
    if d.box == "sealed" or (d.box == "passive" and not d.has_radiator):
        fill = FILL_PART * float(air["net"])
        return {"kind": "fill", "litres": fill, "area": 0.0,
                "text": tr("fill loosely with polyester or wool, about {v} litre").format(
                    v=round(fill))}
    area = lining_area(cab["inner"])
    if d.box == "passive" and d.has_radiator:
        return {"kind": "line", "litres": 0.0, "area": area,
                "text": tr("line the back, the lid and one side with {mm} mm of felt or foam, "
                           "{a} m2; keep the radiator and the room around it free").format(
                               mm=round(LINING_MM), a=f"{area:.2f}")}
    return {"kind": "line", "litres": 0.0, "area": area,
            "text": tr("line the back, the lid and one side with {mm} mm of felt or foam, "
                       "{a} m2; keep the port and the room at its end free").format(
                           mm=round(LINING_MM), a=f"{area:.2f}")}


def _brace_note(d: Design, cab: dict) -> str:
    """one line for the summary on why this cabinet is braced as it is."""
    braces = cab.get("braces") or []
    if not braces:
        return tr("no window braces: the panels are short enough to stay quiet as they are")
    bw, _bd, bh = cab["inner"]
    f11 = panel_f11(bw, _worst_span(bh, len(braces)), cab["thickness"],
                    getattr(d, "material", BRACE_MATERIAL))
    return tr("{n} window braces keep the panels short, so none rings in the band this box "
              "plays and the cone cannot bend the baffle; the tallest span rings at {f} Hz") \
        .format(n=len(braces), f=round(f11))


def _isobaric_note(d: Design) -> str:
    """one line for the summary on how the drivers are paired."""
    text = str(ISOBARIC_LABELS[d.isobaric])
    if d.isobaric == "face_to_face":
        text += ", " + tr("one driver of every pair has its terminals swapped")
    return text


def summary(design: Design) -> list:
    """The design as rows for the dialog: (name, value), both ready to show."""
    cab = cabinet(design)
    d, air = cab["design"], cab["air"]
    built = d.with_(vb=round(air["net"], 3))          # the box as it really is: the net air
    band = bandwidth(built)
    bw, bd, bh = cab["inner"]
    rows = [(tr("Driver"), f"{d.driver.brand} {d.driver.name}".strip() or tr("unknown")),
            (tr("Drivers"), str(d.count) if d.isobaric == "off" else
             (tr("{c} x {name}, one isobaric pair") if d.count == 1 else
              tr("{c} x {name}, {p} isobaric pairs")).format(
                 c=d.cones, name=d.driver.name, p=d.count)),
            (tr("Cabinet type"), str(BOX_LABELS[d.box])),
            (tr("Alignment"), str(ALIGNMENT_LABELS[d.alignment])),
            (tr("Net volume"), tr("{v} litre").format(v=round(air["net"], 1))),
            (tr("Cabinet size"), ("{0:g} x {1:g} x {2:g} mm").format(bw, bd, bh))]
    if d.isobaric != "off":
        rows.insert(2, (tr("Isobaric"), _isobaric_note(d)))
    if d.box == "vented" and cab["port"] is not None:
        p = cab["port"]
        rows.append((tr("Tuning"), tr("{f} Hz").format(f=round(d.fb, 1))))
        rows.append((tr("Port"), tr("{n} x {label} {a} mm2, {len} mm long").format(
            n=p["count"], label=p["label"], a=round(p["area"]), len=round(p["lphys"]))))
        rows.append((tr("Port layout"), str(PORT_LAYOUT_LABELS[cab["port_layout"]])))
    else:
        if d.box == "passive" and d.has_radiator:
            rows.append((tr("Tuning"), tr("{f} Hz").format(f=round(d.fb, 1))))
            if d.pr_added > 0.0:
                rows.append((tr("Passive radiator"), tr("{n} x {area} cm2, {m} g of which "
                                                        "{add} g added").format(
                                                            n=d.pr_count,
                                                            area=round(d.pr_sd_used * 1e4),
                                                            m=round(d.pr_mms + d.pr_added, 1),
                                                            add=round(d.pr_added, 1))))
            else:
                rows.append((tr("Passive radiator"),
                             tr("{n} x {area} cm2, {m} g moving mass").format(
                                 n=d.pr_count, area=round(d.pr_sd_used * 1e4),
                                 m=round(d.pr_mms, 1))))
            if d.has_radiator_shape:
                rows.append((tr("Radiator panel"), tr("{model}, {side}").format(
                    model=d.pr_model or tr("the size of the driver"),
                    side=str(PR_SIDE_LABELS[d.pr_side]))))
        rows.append((tr("Resonance"), tr("{f} Hz").format(f=round(box_resonance(d), 1))))
    rows.append((tr("Low end -3 dB"), tr("{f} Hz").format(f=round(band["f3"], 1))))
    rows.append((tr("Low end -10 dB"), tr("{f} Hz").format(f=round(band["f10"], 1))))
    if d.space == "edges":
        step = speaker_baffle.model_step(speaker_baffle.for_box(built), d.distance_used)
        rows.append((tr("Baffle step"), tr("{f} Hz").format(f=round(step, 1)) if step > 0.0
                     else tr("not in the band")))
    rows.append((tr("Sensitivity"), tr("{v} dB SPL 1 W / 1 m").format(
        v=round(model_sensitivity(d), 1))))
    rows.append((tr("Impedance"), tr("{v} ohm minimum").format(
        v=round(min_impedance(d), 1))))
    rows.append((tr("Amplifier (EPDR)"), tr("{v} ohm minimum").format(
        v=round(epdr(built), 1))))
    if d.hot_coil and d.coil_rise_k > 0.0:
        comp = power_compression(built)
        rows.append((tr("Power compression"), tr("{db} dB, coil {t} °C").format(
            db=round(comp["db"], 1), t=round(comp["temp_c"]))))
    force = cone_force(built)
    rows.append((tr("Cone force"), tr("{v} N peak").format(v=round(force["peak_force"]))))
    f0, axis = box_modes(cab["inner"], d.c)[0]
    rows.append((tr("Lowest standing wave"), tr("{f} Hz over the {axis}").format(
        f=round(f0), axis=axis)))
    rows.append((tr("Bracing"), _brace_note(d, cab)))
    rows.append((tr("Damping"), damping(design, cab)["text"]))
    return rows

