"""Horn-loaded subwoofers: the duct that loads the cone and the folds that hold it.

No Qt in this file. It is the core of the second half of the speaker cabinet: the one
dimensional model of a bass horn, the rules that pick its throat and its mouth and the
folded cabinet that makes its length fit in a box of boards. The lumped model, the
alignments, the driver group and the butt-jointed panels of ``speaker_box`` are reused
here and are not changed by it; see that module for the driver and the sealed and vented
box.

**The duct** is a chain of short segments along the centre line, each of them an exact
conical segment. For a horn of section ``S(x)`` the Webster equation is

    d/dx (S dp/dx) + k^2 S p = 0 ,    U = -(S / (j w rho)) dp/dx

and for a cone - `S` proportional to `(x + s)^2`, `s` the distance to the apex - that
equation is solved exactly by `p = (a e^-jks + b e^+jks) / s`, the spherical waves: with
`u = p s` it becomes `u'' + k^2 u = 0`. A segment therefore has an exact ABCD matrix

    [p1]   [A  B] [p2]                     U Z = U rho c / S
    [U1] = [C  D] [U2]     (Z = rho c / S)

which is the transmission line `[[cos kL, j Z sin kL], [j sin kL / Z, cos kL]]` when both
of its areas are equal. `segment` gives it and `chain` multiplies the segments of a horn
together. An exponential or hyperbolic horn is not a cone but is sampled into many of
them (`segments`, at most `SEG_LAMBDA` of a wavelength each), so the same exact matrix is
used everywhere; `chain` is checked against a transmission line, against Webster's
infinite exponential horn and against a numerical integration of the Webster equation in
`tests/test_speaker_horn.py`.

The air in the duct is not perfectly lossless: the no-slip condition and the heat exchange
at the wall take a little of the wave (`attenuation`, Kirchhoff's boundary layer over the
hydraulic radius `S / perimeter`). It is small - a few hundredths of a dB per metre - but a
folded horn of 6 m has enough wall to show it, so it is in by default and `losses` of the
design turns it off.

**The mouth** radiates as a circular piston of the same area in an infinite baffle
(`radiation_impedance`, the Rayleigh integral with the Bessel function of `bessel_j1` and
the Struve function of `struve_h1`); `space` says how the room loads it. A mouth on the
floor already is the baffled piston; a floor and a wall make four images and a corner eight,
and the image
method then replaces the mouth by a piston of `load` times its area (`load` 1, 2 and 4) and
multiplies the pressure at the listener by the number of images (`images`). Both are
approximations: the mutual impedance of the images is left out, which overestimates the
resistive part a little at the lowest octaves, and at high frequencies the load vanishes
again - the resistance of every space tends to `rho c / S`.

**The circuit.** `horn_duct` is the list of segments of the design, `duct_chain` their
matrix and `duct_input` the impedance they present at the point where the cone drives them
(`segments_of` for a front loaded horn, the pieces from the tap to the mouth for a tapped
one) and `cone_load` that with the chamber in front of the cone in parallel. That load stands in
series with the acoustic impedance of the cone exactly where the box of `speaker_box` stands
in the loop of the first half, so the same loop gives the cone flow, the excursion and the
load the amplifier sees; `mouth_flow` walks the state back to the mouth. The outputs of
`response` are the same curves as `speaker_box.response` gives, so the dialog and the
worksheet of the first half plot them unchanged, with the velocity in the throat and at the
mouth instead of the velocity in a port.

**The design rules** in `rules` pick a throat, a mouth and a length from the cutoff the
user asked for: the mouth as big as the wavelength of the cutoff (a smaller one gives the
ripple the graph shows), the throat from the compression of the cone area, the rear chamber
from `fs` and `Vas` so that the resonance of the cone on that air stands on the chosen corner
(`rear_chamber`), the throat chamber as small as the cone and the frame allow with the upper
limit `f_hc` of Keele, and for a tapped horn the half wave with the driver a third of the way
from the throat. Everything may be filled in by hand; the rules only give the starting value.

**The cabinet** folds the centre line into a rectangular box of butt-jointed panels: legs
of `W` x `h` stacked over the inner width, joined by 180 degree turns around a divider that
stops `TURN_GAP` before the wall it faces. `layout` places them, `cabinet` sizes the box,
`design_panels` and `cut_list` give the panels like `speaker_box` does and `horn_section`
the side view of the folds. The path that is built is the path that was designed: the
length within 2 %, the area of every leg within 3 %, and the air of the box minus the
panels minus the driver within 3 % of the integral of `S dx`. When it does not fit nothing
is drawn too short: `CannotFit` says how big the cabinet has to be.
"""
from __future__ import annotations

import math

import manifold3d as mf
import numpy as np

from . import boxgen
from . import speaker_air as sa
from . import speaker_box as sb
from .i18n import tr
from .speaker_drivers import Driver, holes_note
from .vector2d import Drawing, VPath, default_layer_names, polygon_area

#: kg/m3 and m/s of the air of the models. Every formula below falls back on these, and
#: they are the numbers of ``speaker_air.DEFAULT``, so a design that says nothing about its
#: air is calculated with exactly what it always was
RHO, C_AIR, P_REF = sb.RHO, sb.C_AIR, sb.P_REF

#: Hz, the default low cutoff of the horn and the range the dialog allows
FC_DEFAULT, FC_MIN, FC_MAX = 40.0, 20.0, 120.0
#: %, how big the mouth is of the full-size one; a smaller mouth gives ripple below fc
MOUTH_SIZE, MOUTH_SIZE_MIN, MOUTH_SIZE_MAX = 100.0, 25.0, 100.0
#: the throat area is Sd / compression; a PA driver tolerates about 2 to 3
COMPRESSION, COMPRESSION_MIN, COMPRESSION_MAX = 2.5, 1.5, 4.0
#: m3/s, the peak air velocity in the throat and at the mouth above which the noise shows
THROAT_VMAX, MOUTH_VMAX = 25.0, 12.0
#: the viscothermal boundary layer of the air at the wall: Pa s and the ratio of specific
#: heats of air; see `attenuation`
ETA_AIR, GAMMA_AIR, PR_AIR = 1.84e-5, 1.4, 0.71
#: the segment of the duct is at most this fraction of a wavelength at the top frequency
SEG_LAMBDA = 20.0
#: how many segments at most are computed at once (a very long horn gets longer segments)
SEG_MAX = 600
#: Hz, the top of the band the duct is resolved for (the low-pass of the box is the limit)
SEG_TOP = 300.0
#: the least number of segments over which a horn is resolved
SEG_MIN = 12

#: the two kinds of bass horn
HORNS = ("front", "tapped")
HORN_LABELS = {"front": tr("Front loaded"), "tapped": tr("Tapped")}
#: the flare laws of the duct; "manual" is the table of the fold layout
FLARES = ("exponential", "conical", "hyperbolic", "manual")
FLARE_LABELS = {"exponential": tr("Exponential"), "conical": tr("Conical"),
                "hyperbolic": tr("Hyperbolic"), "manual": tr("Fold table")}
#: the shape of the hyperbolic flare: 0 is the tractrix, which opens slowly and has no
#: cutoff, 1 is the cone, and the exponential lies near the middle of the range
TAU, TAU_MIN, TAU_MAX = 0.6, 0.0, 1.0
#: the horn radiates into this much of the room; `load` is the factor with which the image
#: method makes the mouth bigger and `images` the factor with which it multiplies the
#: pressure at the listener (2 pi / pi / pi/2 steradian)
SPACES = {
    "half": {"label": tr("On the floor"), "omega": 2.0 * math.pi, "images": 2.0,
             "load": 1.0},
    "quarter": {"label": tr("Against a wall"), "omega": math.pi, "images": 4.0, "load": 2.0},
    "eighth": {"label": tr("In a corner"), "omega": math.pi / 2.0, "images": 8.0,
               "load": 4.0},
}
#: Hz, the f3 the "flat" vented box of part 1 is compared against in the advice
EBP_WARN = 50.0
#: mm, the gap a fold leaves before the wall it faces, and the range the dialog allows
TURN_GAP, TURN_GAP_MIN, TURN_GAP_MAX = 150.0, 60.0, 600.0
#: mm, the wood left between the mouth of the horn and the edge of the cabinet
MOUTH_EDGE, MOUTH_EDGE_MIN, MOUTH_EDGE_MAX = 60.0, 0.0, 300.0
#: the driver of a tapped horn sits this fraction of the length from the closed end. A third
#: is the classic choice and the one the dialog starts from, but two things decide it and they
#: pull the other way: the closed part is a tube whose quarter wave has to stay above the band
#: (`closed_load`), and the driver has to fit inside it (`min_tap`), so `align` searches
#: between these bounds.
TAP, TAP_MIN, TAP_MAX = 0.3, 0.15, 0.45
#: the band of which `bandwidth` takes the plateau, as multiples of `fc`: a horn for 40 Hz
#: works from about 60 to 160 Hz and above that it beams into the room instead of making bass
PLATEAU_LO, PLATEAU_HI = 1.5, 4.0
#: how far the corner of a horn may stand above the fc it was asked for before `warnings`
#: says so, and from how many dB at that fc it says so: a horn that is only a little down at
#: its cutoff is doing what a horn does there and is left alone
FC_TOL, CORNER_DROP = 1.15, 4.0
#: litre, the smallest chamber that fits in front of a cone, and the millimetres of room
#: behind the cone at full excursion that the rules keep for it
VTC_MIN, VTC_CLEAR_MM = 0.4, 15.0
#: how big the mouth of the rules is of the piston that would really be matched at `fc`
#: (see `_mouth_ideal`); every bass horn is a compromise and this is the compromise
MOUTH_IDEAL = 0.125
#: litre, the least rear chamber a driver can be screwed on to, and how many times `Vas` the
#: biggest one the rules give it: past a few times `Vas` the air behind the cone is no longer
#: the corner of the horn (`rear_chamber`) and the box only grows
VRC_MIN, VRC_MAX_VAS = 1.0, 4.0
#: mm, the range of the length the rules may pick: shorter is a compression driver, longer
#: is a room-sized cabinet; both can still be asked for by hand
LENGTH_MIN, LENGTH_MAX = 400.0, 9000.0
#: mm, the service panel over the driver is screwed on with these screws
SERVICE_SCREWS, SERVICE_SCREW_D = 6, 4.0
#: mm, the room the service panel and the driver wiring need beside the driver
SERVICE_CLEAR = 45.0


def _num(value, name: str) -> float:
    """A size as a float, or a ValueError with the name of the field in it."""
    return sb._num(value, name)


def kind_label(horn: str) -> str:
    """The name of a kind of horn in the current language."""
    return str(HORN_LABELS.get(horn, HORN_LABELS["front"]))


# --------------------------------------------------------------------------
#  one segment of the duct
# --------------------------------------------------------------------------

#: |z| below which J1 and Y1 are taken from their power series and above from the asymptotics
BESSEL_SWITCH = 12.0
_EULER_GAMMA = 0.5772156649015329


def _bessel1(z):
    """(J1, Y1) of a real argument, from the two expansions that are good where they are.

    Below `BESSEL_SWITCH` the power series of DLMF 10.2.2 and 10.8.1, each term from the one
    before it; above it the asymptotic expansion 10.17.3 with the coefficients of order 1,
    `a_0 = 1` and `a_k = a_{k-1} (4 - (2 k - 1)^2) / (8 k)`, stopped at its smallest term -
    per element of the array, because the smallest term of `z = 12` is the twenty-fourth and
    the one of `z = 400` is not in sight yet: an element that is summed past its own smallest
    term ends up with the factorial of the order instead of with a Bessel function, and the
    resistance of the impedance it is used in goes negative.
    The argument of the piston impedance is `2 k a`, so the series carries it everywhere the
    horn goes and the asymptotics only matter for the mouth of a horn in the tests.
    """
    scalar = np.ndim(z) == 0
    z = np.atleast_1d(np.asarray(z, dtype=float))
    j1 = np.zeros(z.shape)
    y1 = np.zeros(z.shape)
    lo = z < BESSEL_SWITCH
    if np.any(lo):
        w = z[lo] / 2.0
        acc = np.zeros(w.shape)                           # J1
        accy = np.zeros(w.shape)                          # the psi series of Y1
        term = w.copy()
        h0, h1 = 0.0, 1.0                                 # the harmonic numbers in psi
        for m in range(120):
            if m:
                term = -term * w * w / (m * (m + 1.0))
                h0 += 1.0 / m
                h1 += 1.0 / (m + 1.0)
            acc += term
            if m < 32:
                accy += (h0 + h1 - 2.0 * _EULER_GAMMA) * term
        j1[lo] = acc
        y1[lo] = 2.0 / math.pi * (np.log(w) * acc - 1.0 / z[lo]) - accy / math.pi
    if np.any(~lo):
        w = z[~lo]
        om = w - 0.75 * math.pi
        p = np.ones(w.shape)
        q = np.zeros(w.shape)
        term = np.ones(w.shape)
        live = np.ones(w.shape, dtype=bool)               # the elements before their smallest
        for k in range(1, 90):
            nxt = np.where(live, term * (4.0 - (2.0 * k - 1.0) ** 2) / (8.0 * k * w), 0.0)
            live &= np.abs(nxt) < np.abs(term)            # the rest of them adds only growth
            if not np.any(live):
                break
            term = nxt
            step = np.where(live, term, 0.0)
            if k % 2:
                q += ((-1.0) ** ((k - 1) // 2)) * step
            else:
                p += ((-1.0) ** (k // 2)) * step
        amp = np.sqrt(2.0 / (math.pi * w))
        j1[~lo] = amp * (np.cos(om) * p - np.sin(om) * q)
        y1[~lo] = amp * (np.sin(om) * p + np.cos(om) * q)
    if scalar:
        return j1[0], y1[0]
    return j1, y1


def bessel_j1(x):
    """J1 of a real argument."""
    return _bessel1(x)[0]


def bessel_y1(x):
    """Y1 of a real argument."""
    return _bessel1(x)[1]


#: |z| above which the series of the Struve function cancels itself and the asymptotics take over
STRUVE_SWITCH = 24.0


def struve_h1(x):
    """H1 of a real argument, the reactance of the piston.

    The power series of DLMF 11.2.1, `H1(z) = sum (-1)^m (z/2)^(2 m + 2) / (Gamma(m + 3/2)
    Gamma(m + 5/2))` with the first term `2 z^2 / (3 pi)` - which is why the reactance far
    below `c / (2 pi a)` is the mass load `rho c 8 k a / (3 pi)` of the end correction
    `8 a / (3 pi)`. Above `STRUVE_SWITCH` the terms of the series grow to a hundred times
    the sum and throw away the last digits, and there the difference `H1 - Y1` of
    DLMF 11.3.2 is used instead, which tends to the constant `2 / pi`, so
    `Y1 + (2 / pi) (1 + 1 / z^2)` with the `1 / z^2` for the term after it. Together they
    are good to a tenth of a percent at the switch, where the reactance itself is a hundred
    times smaller than the resistance.
    """
    scalar = np.ndim(x) == 0
    z = np.atleast_1d(np.asarray(x, dtype=float))
    out = np.zeros(z.shape)
    lo = z < STRUVE_SWITCH
    if np.any(lo):
        w2 = (z[lo] / 2.0) ** 2
        term = w2 * 8.0 / (3.0 * math.pi)
        acc = term.copy()
        for m in range(1, 400):
            term = -term * w2 / ((m + 0.5) * (m + 1.5))
            acc = acc + term
            if np.all(np.abs(term) <= 1e-18 * np.maximum(np.abs(acc), 1e-300)):
                break
        out[lo] = acc
    if np.any(~lo):
        w = z[~lo]
        out[~lo] = _bessel1(w)[1] + (2.0 / math.pi) * (1.0 + 1.0 / (w * w))
    if scalar:
        return out[0]
    return out


def attenuation(s: float, perimeter: float, f, rho: float = RHO, c: float = C_AIR):
    """1/m, the attenuation of the wave by the wall of a duct of this section.

    Kirchhoff's plane wave in a tube: the viscous boundary layer of thickness
    `d = sqrt(2 eta / (rho w))` sticks to the wall over the whole perimeter, and for a
    boundary layer thin against the section the loss per metre is
    `w d (1 + (gamma - 1) / sqrt(Pr)) / (4 c r_h)` with `r_h = S / perimeter` the hydraulic
    radius; that is the classical `(1/a) sqrt(w eta / (4 rho c^2))` of a round tube of
    radius `a`, because `r_h` of that tube is `a / 2`. The thermal part rides along with
    the viscous one, which is why the factor in the middle is a little over 1.
    """
    w = 2.0 * np.pi * np.maximum(np.asarray(f, dtype=float), 1e-6)
    d = np.sqrt(2.0 * ETA_AIR / (rho * w))
    rh = max(1e-6, float(s) / max(1e-6, float(perimeter)))
    return w * d * (1.0 + (GAMMA_AIR - 1.0) / math.sqrt(PR_AIR)) / (4.0 * c * rh)


def wave_number(f, s: float = 0.0, perimeter: float = 0.0,
                c: float = C_AIR, rho: float = RHO):
    """1/m, the complex wave number of the duct: `k + j alpha` so that `e^-j k x` dies away.

    Without a section there is no wall and the wave number is the real `w / c`. The air of
    the design comes in through `c` and `rho`; the defaults are the room of the models.
    """
    k = 2.0 * np.pi * np.asarray(f, dtype=float) / c
    if s <= 0.0 or perimeter <= 0.0:
        return k.astype(complex)
    return k + 1j * attenuation(s, perimeter, f, rho, c)


def segment(s1: float, s2: float, length: float, kc, rc: float = RHO * C_AIR):
    """The exact ABCD of one conical segment of `length` millimetres, at `kc` 1/m.

    The section is that of a cone: `S(x) = S1 ((x + r) / r)^2` with the apex at `-r`, so
    `r = L / (q - 1)` in metres and `q = sqrt(S2 / S1)`. The Webster equation for that `S`
    is solved by the spherical waves `p = (a e^-jks + b e^+jks) / s`, and the two constants
    give the matrix; with `r1 = 1 / (k r)` and `r2 = 1 / (k (r + L)) = r1 / q`

        A = q (cos kL - r2 sin kL)          B = j q Z2 sin kL
        C = j q [(1 + r1 r2) sin kL
                 - (r1 - r2) cos kL] / Z1   D = q (cos kL + r1 sin kL)

    which is the transmission line of a cylinder for `S2 = S1` (then `r1 = r2 = 0` and
    `q = 1`). The same matrix in the normalised flow `U Z` is built here as `T1 T2^-1` over
    the two wave amplitudes, which stays well conditioned when the segment is nearly a
    cylinder and needs no special case for one. `r` is negative for a segment that
    narrows, which is right: the apex of the cone is then beyond the wide end, and `1 / s`
    keeps its sign on the way through. The determinant is 1, as it is for every reciprocal
    pair of ports in pressure and volume velocity.
    """
    s1, s2, length = float(s1), float(s2), float(length)
    kc = np.asarray(kc, dtype=complex)
    ident = np.zeros(kc.shape + (2, 2), dtype=complex)
    ident[..., 0, 0] = ident[..., 1, 1] = 1.0
    if length <= 0.0 or s1 <= 0.0 or s2 <= 0.0:
        return ident
    q = math.sqrt(s2 / s1)
    kl = kc * length / 1000.0                    # the segment length is in millimetres
    r1 = (q - 1.0) / kl                          # 1 / (k r), 0 for a cylinder
    r2 = r1 / q                                  # 1 / (k (r + L))
    p_, q_ = np.exp(-1j * kl), np.exp(1j * kl)
    # state (p, U Z) = T (a, b) with the phases of the two travelling waves at the far end
    t1 = np.empty(kc.shape + (2, 2), dtype=complex)
    t2 = np.empty(kc.shape + (2, 2), dtype=complex)
    t1[..., 0, 0] = 1.0
    t1[..., 0, 1] = 1.0
    t1[..., 1, 0] = 1.0 - 1j * r1
    t1[..., 1, 1] = -(1.0 + 1j * r1)
    t2[..., 0, 0] = p_ / q
    t2[..., 0, 1] = q_ / q
    t2[..., 1, 0] = p_ * (1.0 - 1j * r2) / q
    t2[..., 1, 1] = -q_ * (1.0 + 1j * r2) / q
    m = np.linalg.inv(t2)
    out = np.empty(kc.shape + (2, 2), dtype=complex)
    z1, z2 = rc / s1, rc / s2
    a_ = t1[..., 0, 0] * m[..., 0, 0] + t1[..., 0, 1] * m[..., 1, 0]
    b_ = (t1[..., 0, 0] * m[..., 0, 1] + t1[..., 0, 1] * m[..., 1, 1]) * z2
    c_ = (t1[..., 1, 0] * m[..., 0, 0] + t1[..., 1, 1] * m[..., 1, 0]) / z1
    d_ = (t1[..., 1, 0] * m[..., 0, 1] + t1[..., 1, 1] * m[..., 1, 1]) * (z2 / z1)
    out[..., 0, 0], out[..., 0, 1] = a_, b_
    out[..., 1, 0], out[..., 1, 1] = c_, d_
    return out


def chain(segs, kc, rc: float = RHO * C_AIR):
    """The ABCD of a chain of `(S1, S2, length)` segments, from the first to the last.

    `kc` is a complex wave number or an array of them; the answer is then `(..., 2, 2)`.
    Multiplying the matrices of the segments is exact: the pressure and the volume velocity
    are continuous over a joint, and an area step in the middle of the path costs nothing
    in this one dimensional model (a real step radiates a little back, which is why the
    legs of a fold are joined by a turn of the mean area instead of by a sudden step).
    """
    kc = np.asarray(kc, dtype=complex)
    out = np.zeros(kc.shape + (2, 2), dtype=complex)
    out[..., 0, 0] = out[..., 1, 1] = 1.0
    for (a, b, length) in segs:
        out = out @ segment(a, b, length, kc, rc)
    return out


# --------------------------------------------------------------------------
#  the flare law and its segments
# --------------------------------------------------------------------------

def _hyper_shape(g: float, tau: float) -> tuple:
    """the `(q, t)` of the hyperbolic cone of radius ratio `g` and shape `tau`.

    The law is `S = St (cosh(q v) + t sinh(q v) / q)^2` with `v` from 0 at the throat to 1
    at the mouth, and `q` is what makes `S` reach `g^2 St` at the mouth for `t = tau (g - 1)`.
    `q` lies between 0 and `acosh(g)` because the law is never smaller than `cosh(q v)`, so
    bisection between those two finds it; there is no SciPy here, and 80 halvings are finer
    than a horn. `tau = 0` is the tractrix, whose throat opens slowly and which has no
    cutoff at all, and `tau = 1` gives `q = 0`, in which limit the law is the cone.
    """
    g = max(1.000001, float(g))
    t = min(max(float(tau), 0.0), 1.0) * (g - 1.0)
    lo, hi = 0.0, math.acosh(g)
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if mid < 1e-12:
            return 0.0, t
        if math.cosh(mid) + t * math.sinh(mid) / mid > g:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2.0, t


def flare_area(u: float, st: float, sm: float, length: float, law: str,
               tau: float = TAU) -> float:
    """m2, the area of the flare `u` millimetres from the throat of a horn of `length`.

    * exponential: `S = St (Sm/St)^(u/L)`, the horn with a cutoff, of trading constant
      `h = L / ln(Sm/St)` and cutoff `c / (4 pi h)` (Webster 1917, Keele 1973);
    * conical: the radius of the section grows along a straight line, so `sqrt(S)` does;
    * hyperbolic: `S = St (cosh(q u/L) + t sinh(q u/L) / q)^2` with `(q, t)` from
      `_hyper_shape`; `tau = 0` is the tractrix, `tau = 1` the cone, and the exponential is
      close to `tau = 0.5` - the shape only says where along the horn the area comes.

    All three run from `St` to `Sm` over the same length, so the length of the horn is free
    and the law only spreads the area out along it; past either end the area stays what it
    is where the horn ends.
    """
    st, sm = float(st), float(sm)
    length = max(1e-9, float(length))
    v = min(max(float(u), 0.0), length) / length
    g = math.sqrt(max(1.000001, sm / st))
    if law == "conical":
        return st * (1.0 + (g - 1.0) * v) ** 2
    if law == "hyperbolic":
        q, t = _hyper_shape(g, tau)
        if q <= 0.0:
            return st * (1.0 + t * v) ** 2
        return st * (math.cosh(q * v) + t * math.sinh(q * v) / q) ** 2
    return st * g ** (2.0 * v)


def flare_cutoff(st: float, sm: float, length: float, c: float = C_AIR) -> float:
    """Hz, the cutoff of an exponential horn of this throat, mouth and length.

    `f_c = c ln(Sm / St) / (4 pi L)`: the length a horn needs to still pass `f_c`, which is
    why a short horn is a midrange horn. A cone and a tractrix have no cutoff of their own -
    they simply stop being efficient - but the same number is the usual way to say how long
    a horn of *any* flare is for, and `rules` uses it that way.
    """
    st, sm = max(1e-9, float(st)), max(1e-9, float(sm))
    length = max(1e-9, float(length))
    if sm <= st:
        return 0.0
    return c * math.log(sm / st) / (4.0 * math.pi * length / 1000.0)


def segments_of(law_fn, length: float, st: float, sm: float, f_top: float = SEG_TOP,
                count: int = 0, c: float = C_AIR) -> list:
    """The `(area, area, length mm)` list of the flare: at most `SEG_LAMBDA` per segment.

    The law is sampled into `count` segments, and `count` is the number the shortest
    wavelength of the band needs (`SEG_LAMBDA` of it) with `SEG_MIN` and `SEG_MAX` as
    bounds. Every segment is treated as an exact cone between its two areas, so an
    exponential horn becomes a staircase of cones - the same way a horn is milled.
    """
    length = float(length)
    if length <= 0.0:
        return []
    want = math.ceil(length * SEG_LAMBDA * f_top / (1000.0 * c))
    n = int(count) if int(count) >= 2 else min(SEG_MAX, max(SEG_MIN, want))
    edges = [law_fn(length * i / n) for i in range(n + 1)]
    edges[0], edges[-1] = float(st), float(sm)
    return [(edges[i], edges[i + 1], length / n) for i in range(n)]


def table_area(table, x: float) -> float:
    """m2, the area of the table `[(x mm, S m2), ...]` at `x`, clamped at both ends."""
    pts = [(float(a), float(b)) for a, b in table if float(b) > 0.0]
    if not pts:
        raise ValueError(tr("The fold table is empty."))
    if x <= pts[0][0]:
        return pts[0][1]
    if x >= pts[-1][0]:
        return pts[-1][1]
    for i in range(1, len(pts)):
        if x <= pts[i][0]:
            x0, s0 = pts[i - 1]
            x1, s1 = pts[i]
            return s0 if x1 <= x0 else s0 + (s1 - s0) * (x - x0) / (x1 - x0)
    return pts[-1][1]


def segments_of_table(table, f_top: float = SEG_TOP, count: int = 0,
                      c: float = C_AIR) -> tuple:
    """The `(S1, S2, length mm)` segments of a table `[(x mm, S m2), ...]`.

    A table is what the fold layout of a cabinet gives back: the area at the middle of every
    leg, with the turns in between. Each piece between two points of the table keeps its own
    two areas and is only split when it is longer than `SEG_LAMBDA` of a wavelength, so a
    joint of the table stays exactly where the cabinet has it. `count` resamples the whole
    table instead, which is what the section drawing does not need but a test may.
    """
    pts = sorted((float(x), float(s)) for x, s in table if float(x) >= 0.0 and float(s) > 0)
    pts = [p for i, p in enumerate(pts) if i == 0 or p[0] > pts[i - 1][0] + 1e-9]
    if len(pts) < 2:
        raise ValueError(tr("The fold table has fewer than two areas."))
    if int(count) >= 2:
        step = (pts[-1][0] - pts[0][0]) / max(2, int(count))
        pts = [(pts[0][0] + i * step, table_area(pts, pts[0][0] + i * step))
               for i in range(int(count))] + [pts[-1]]
    out = []
    for (x0, s0), (x1, s1) in zip(pts, pts[1:]):
        n = max(1, math.ceil((x1 - x0) * SEG_LAMBDA * f_top / (1000.0 * c)))
        for i in range(n):
            out.append((s0 + (s1 - s0) * i / n, s0 + (s1 - s0) * (i + 1) / n,
                        (x1 - x0) / n))
    return tuple(out)


# --------------------------------------------------------------------------
#  the mouth and the room around it
# --------------------------------------------------------------------------

def piston_impedance(s: float, f, rho: float = RHO, c: float = C_AIR):
    """Pa s / m5 of a circular piston of area `s` in an infinite baffle (2 pi steradian).

    The Rayleigh integral: with `z = 2 k a` and `a = sqrt(S / pi)`

        Z = (rho c / S) [1 - 2 J1(z) / z + j 2 H1(z) / z]

    The resistance is `rho c (k a)^2 / 2 / S` far below `c / (2 pi a)` and `rho c / S` far
    above it, and the reactance is the mass `rho 8 a / (3 pi) / S` far below it and dies
    away as `1 / z^2` far above it, with its maximum of half `rho c / S` around `k a ~ 1`;
    those three limits are what the tests check.
    """
    scalar = np.ndim(f) == 0
    f = np.atleast_1d(np.asarray(f, dtype=float))
    a = math.sqrt(max(1e-9, float(s)) / math.pi)
    z = np.maximum(4.0 * np.pi * f * a / c, 1e-9)     # z = 2 k a
    out = (rho * c / max(1e-9, float(s))) * (1.0 - 2.0 * bessel_j1(z) / z
                                             + 2.0j * struve_h1(z) / z)
    return out[0] if scalar else out


def radiation_impedance(s: float, f, space: str = "half",
                        rho: float = RHO, c: float = C_AIR):
    """Pa s / m5 of the mouth of area `s` in the room the user picked.

    The image method: `space` replaces the mouth by a piston of `load` times its area, so
    the pressure in the mouth of a mouth that carries `U` is `load` times that of that
    piston with `load * U` - the images press on the real mouth too. The resistance is then
    `rho c (k a)^2 / 2 / S` with `a` the radius of the loaded area, and every space ends at
    the same `rho c / S` above the cutoff.
    """
    sp = SPACES.get(space, SPACES["half"])
    load = float(sp["load"])
    return load * piston_impedance(load * float(s), f, rho, c)


def mouth_load(s: float, f, space: str = "half", matched: bool = False,
               rho: float = RHO, c: float = C_AIR):
    """Pa s / m5 of what the horn sees at its mouth.

    The piston of `radiation_impedance`, or the matched load `rho c / S` of an infinite
    exponential horn (the test of Webster's cutoff formula hangs on this one).
    """
    if matched:
        return np.full(np.shape(f), rho * c / max(1e-9, float(s)), dtype=complex)
    return radiation_impedance(s, f, space, rho, c)


def pressure_at(spl_space: str, u0, f, distance: float = 1.0, rho: float = RHO):
    """dB SPL at `distance` metres of a mouth that carries the volume velocity `u0`.

    The same `images` of the image method as the load: the mouth of a cabinet on the floor
    speaks with two mouths (it is `speaker_box.pressure_spl` of part 1), one against a wall
    with four and one in a corner with eight, so each boundary is 6 dB.
    """
    sp = SPACES.get(spl_space, SPACES["half"])
    f = np.asarray(f, dtype=float)
    w = 2.0 * np.pi * f
    area = 4.0 * math.pi * max(0.01, float(distance)) / float(sp["images"])
    return 20.0 * np.log10(np.maximum(w * rho * np.abs(u0) / area, 1e-30) / P_REF)


# --------------------------------------------------------------------------
#  what the user asks for
# --------------------------------------------------------------------------

class Design:
    """What the user asks for: the driver, the horn, the room it stands in and the panels.

    Plain attributes so the dialog can bind a field to a widget. `fc` is the low cutoff the
    horn is built for and `size` how big the mouth is of the one the rules pick; `flare`
    says how the area is spread over the length and `tau` which of the hyperbolic family it
    is. A `st`, `sm`, `length`, `vtc`, `vrc` or `tap` of 0 mean that `rules` fills them in,
    exactly as the dialog of part 1 leaves a volume of 0 for the alignment. The path runs
    from 0 at the closed end to `length` at the mouth; a front loaded horn drives it at 0, a
    tapped one at `tap` of the way. Volumes are litres and lengths millimetres as everywhere
    in Volura, and the areas of the duct are m2 because that is what the equations above
    want.

    Of the air and the listening: `air` is the state the horn is calculated in and by default
    the room of `speaker_air.DEFAULT`; `added_mass` grams of extra moving mass on every cone;
    `distance` the metre the curves of the sound are quoted at; and `r_source` the ohm of the
    amplifier and its cable. See `speaker_box.Design`, of which these are the same four.
    """

    def __init__(self, driver: Driver, count: int = 1, wiring: str = "parallel",
                 horn: str = "front", fc: float = FC_DEFAULT, size: float = MOUTH_SIZE,
                 flare: str = "exponential", tau: float = TAU,
                 compression: float = COMPRESSION, st: float = 0.0, sm: float = 0.0,
                 length: float = 0.0, tap: float = 0.0,
                 vtc: float = 0.0, vrc: float = 0.0, space: str = "half",
                 thickness: float = sb.THICKNESS, joints: str = "butt",
                 turn_gap: float = TURN_GAP, mouth_edge: float = MOUTH_EDGE,
                 width: float = 0.0, depth: float = 0.0, height: float = 0.0,
                 table: tuple = (), power: float = 0.0, filters: bool = True,
                 hipass: float = 0.0, lowpass: float = 0.0, losses: bool = True,
                 ql: float = 0.0, service_panel: bool = True, show_driver: bool = True,
                 reflectors: bool = True,
                 terminal: float = 70.0, air: sa.Air = None, added_mass: float = 0.0,
                 distance: float = sb.R_MIC, r_source: float = 0.0):
        self.driver = driver
        self.count = int(count)
        self.wiring = wiring if wiring in ("parallel", "series") else "parallel"
        self.horn = horn if horn in HORNS else "front"
        self.fc = _num(fc, tr("Low cutoff"))
        self.size = _num(size, tr("Mouth size"))
        self.flare = flare if flare in FLARES else "exponential"
        self.tau = _num(tau, tr("Flare shape"))
        self.compression = _num(compression, tr("Throat compression"))
        self.st = _num(st, tr("Throat area"))
        self.sm = _num(sm, tr("Mouth area"))
        self.length = _num(length, tr("Horn length"))
        self.tap = _num(tap, tr("Tap point"))
        self.vtc = _num(vtc, tr("Throat chamber"))
        self.vrc = _num(vrc, tr("Rear chamber"))
        self.space = space if space in SPACES else "half"
        self.thickness = _num(thickness, tr("Panel thickness"))
        self.joints = joints if joints in sb.JOINTS else "butt"
        self.turn_gap = _num(turn_gap, tr("Fold gap"))
        self.mouth_edge = _num(mouth_edge, tr("Mouth margin"))
        self.width = _num(width, tr("Width"))
        self.depth = _num(depth, tr("Depth"))
        self.height = _num(height, tr("Height"))
        self.table = tuple((float(x), float(s)) for x, s in table)
        self.power = _num(power, tr("Power"))
        self.filters = bool(filters)
        self.hipass = _num(hipass, tr("High-pass"))
        self.lowpass = _num(lowpass, tr("Low-pass"))
        self.losses = bool(losses)
        self.ql = _num(ql, "Ql")
        self.service_panel = bool(service_panel)
        self.reflectors = bool(reflectors)
        self.show_driver = bool(show_driver)
        self.terminal = _num(terminal, tr("Terminal plate"))
        self.air = air if isinstance(air, sa.Air) else sa.DEFAULT
        self.added_mass = max(0.0, _num(added_mass, tr("Extra cone mass")))
        self.distance = _num(distance, tr("Listening distance"))
        self.r_source = max(0.0, _num(r_source, tr("Cable resistance")))

    # ------------------------------------------------------------- the settings

    @property
    def power_used(self) -> float:
        """The wattage the curves are computed at."""
        return self.power if self.power > 0 else max(0.0, float(self.driver.pe))

    @property
    def c(self) -> float:
        """m/s, the speed of sound of the air this horn is calculated in."""
        return self.air.c

    @property
    def rho(self) -> float:
        """kg/m3, the density of the air this horn is calculated in."""
        return self.air.rho

    @property
    def distance_used(self) -> float:
        """m, the distance the curves of the sound are quoted at; 0 falls back on R_MIC."""
        return self.distance if self.distance > 0 else sb.R_MIC

    @property
    def ql_used(self) -> float:
        """Ql of the chambers: the option, else the leakage of a normal wooden box."""
        return self.ql if self.ql > 0 else sb.QL_SEALED

    @property
    def tap_used(self) -> float:
        """The fraction of the path at which a tapped horn takes the driver out."""
        return self.tap if self.tap > 0 else TAP

    @property
    def f_pipe(self) -> float:
        """Hz, the pipe resonance the horn is built on.

        The half wave of a tapped horn, which is what it is tuned to, and the quarter wave
        of a front loaded one, which is closed by the cone at one end and open at the mouth;
        that one is only a peak below the passband, not the corner.
        """
        ll = max(1.0, self.length) / 1000.0
        return self.c / ((2.0 if self.horn == "tapped" else 4.0) * ll)

    @property
    def hipass_used(self) -> float:
        """Hz, the subsonic filter; 0 = none.

        Below the pipe resonance the air on the cone of a tapped horn disappears, so there
        the cone is as unloaded as a cone can be and the filter of part 1 is recommended; a
        front loaded horn stays loaded by its chamber and needs no filter by default.
        """
        if not self.filters:
            return 0.0
        if self.hipass > 0:
            return self.hipass
        if self.horn != "tapped":
            return 0.0
        return sb.HIPASS_FACTOR * self.f_pipe

    @property
    def lowpass_used(self) -> float:
        """Hz, the low-pass; 0 = none. Above a wavelength of its mouth a horn beams."""
        if not self.filters:
            return 0.0
        if self.lowpass > 0:
            return min(self.lowpass, sb.LOWPASS_MAX)
        return sb.LOWPASS_DEFAULT

    def with_(self, **changes) -> "Design":
        """A copy with these attributes changed; what is 0 is still left for `rules`."""
        out = Design(self.driver, **{k: getattr(self, k) for k in _DESIGN_FIELDS})
        for key, value in changes.items():
            setattr(out, key, value)
        return out


_DESIGN_FIELDS = (
    "count", "wiring", "horn", "fc", "size", "flare", "tau", "compression", "st", "sm",
    "length", "tap", "vtc", "vrc", "space", "thickness", "joints", "turn_gap", "mouth_edge",
    "width", "depth", "height", "table", "power", "filters", "hipass", "lowpass", "losses",
    "ql", "service_panel", "show_driver", "terminal", "reflectors",
    "air", "added_mass", "distance", "r_source",
)


def clamp(design: Design) -> Design:
    """A copy with every size within what a horn can be built from.

    The dialog clamps while typing, but a design from a setting or from a script may be off;
    nothing here may make the geometry or the physics hang.
    """
    out = design.with_()
    out.count = min(4, max(1, int(design.count)))
    out.horn = design.horn if design.horn in HORNS else "front"
    out.flare = design.flare if design.flare in FLARES else "exponential"
    out.space = design.space if design.space in SPACES else "half"
    out.joints = design.joints if design.joints in sb.JOINTS else "butt"
    out.fc = min(FC_MAX, max(FC_MIN, design.fc)) if design.fc > 0 else FC_DEFAULT
    out.size = min(MOUTH_SIZE_MAX, max(MOUTH_SIZE_MIN, design.size))
    out.tau = min(TAU_MAX, max(TAU_MIN, design.tau))
    out.compression = min(COMPRESSION_MAX, max(COMPRESSION_MIN, design.compression))
    out.tap = 0.0 if design.tap <= 0 else min(TAP_MAX, max(TAP_MIN, design.tap))
    out.thickness = min(sb.THICKNESS_MAX, max(sb.THICKNESS_MIN, design.thickness))
    out.turn_gap = min(TURN_GAP_MAX, max(TURN_GAP_MIN, design.turn_gap))
    out.mouth_edge = min(MOUTH_EDGE_MAX, max(MOUTH_EDGE_MIN, design.mouth_edge))
    for name in ("st", "sm", "length", "vtc", "vrc", "width", "depth", "height", "power",
                 "terminal"):
        setattr(out, name, max(0.0, getattr(design, name)))
    out.lowpass = min(sb.LOWPASS_MAX, max(0.0, design.lowpass))
    if design.lowpass and design.lowpass < sb.LOWPASS_MIN:
        out.lowpass = sb.LOWPASS_MIN
    out.added_mass = max(0.0, float(getattr(design, "added_mass", 0.0) or 0.0))
    out.distance = min(sb.DISTANCE_MAX, design.distance_used)
    out.r_source = max(0.0, float(getattr(design, "r_source", 0.0) or 0.0))
    if not isinstance(getattr(design, "air", None), sa.Air):
        out.air = sa.DEFAULT
    return out


# --------------------------------------------------------------------------
#  the rules that pick the sizes
# --------------------------------------------------------------------------

def _mouth_ideal(fc: float, load: float, c: float = C_AIR) -> float:
    """m2, the mouth that would really load the air down to `fc` in this room.

    A piston of radius `a` is matched to the air around `k a = 1`, so `a = c / (2 pi fc)` and
    on the floor that area is `pi (c / (2 pi fc))^2`. The room does the rest the way
    `radiation_impedance` says it does: the image method replaces the mouth of area `S` by a
    piston of `load * S`, because a wall next to the mouth is not a neighbour but an extension
    of it, so the walls carry part of the match and the physical mouth that is matched at `fc`
    is the one of the floor *divided* by the load. A horn in a corner therefore wants a quarter
    of the mouth a horn on the floor wants, which is why the same corner horn reaches lower in
    a box that is half as big. At 40 Hz on the floor the matched mouth is still six square
    metres, two metres square, which is why no bass horn in the world has one; `MOUTH_IDEAL`
    says how much of it the rules ask for and the rest is paid for with the peak and the ripple
    the graph shows.
    """
    fc = max(1.0, float(fc))
    return math.pi * (c / (2.0 * math.pi * fc)) ** 2 / max(1e-9, float(load))


def rear_resonance(driver, vrc: float, count: int = 1,
                   wiring: str = "parallel") -> float:
    """Hz, the resonance of the cone on the air behind it in a front loaded horn.

    The chamber is a spring in series with the one of the cone, so the pair rings higher than
    the cone alone: `fs sqrt(1 + Vas / Vrc)`, the alignment of Keele (AES preprint 1250,
    1977), which Leach also writes for the sealed box because it is the same circuit. It is
    the floor under the low end of a front horn: no flare and no fold of boards pull the box
    below it, so it is the number `fc_aim` and `warnings` stand on. Instead of a driver one
    may pass a design, which gives the air and the cable of that design.
    """
    g = sb.group(driver, count, wiring)
    vas = max(0.0, float(g["vas"])) * 1e3
    return float(g["fs"]) * math.sqrt(1.0 + vas / max(VRC_MIN, float(vrc)))


def rear_chamber(driver, fc: float, count: int = 1,
                 wiring: str = "parallel") -> float:
    """litre, the chamber behind the cone of a front loaded horn for a cutoff of `fc`.

    `rear_resonance` run backwards: the chamber that stands the resonance of cone and chamber
    on `fc` is `Vas / ((fc / fs)^2 - 1)`. A chamber that leaves it higher is a droop in the
    low end of the horn, and under `fs` there is no such chamber at all - the cone alone is
    stiffer than that asks for - so there the rules take the biggest one they dare,
    `VRC_MAX_VAS` times `Vas`, and say in `warnings` which corner that leaves.
    """
    g = sb.group(driver, count, wiring)
    fs, vas = float(g["fs"]), max(0.0, float(g["vas"])) * 1e3
    cap = max(VRC_MIN, VRC_MAX_VAS * vas)
    if max(1.0, float(fc)) <= fs:
        return cap
    return max(VRC_MIN, min(cap, vas / ((max(1.0, float(fc)) / fs) ** 2 - 1.0)))


def _throat_at(target: float, sm: float, length: float, tap: float, flare: str,
               tau: float) -> float:
    """m2, the throat area whose flare is `target` at the tap of a tapped horn.

    The cone compresses the air at the place where it sits, not at the closed end, so for a
    tapped horn the compression is about the area *at the tap*. That area grows with the
    throat and the rest is fixed, so bisection finds it; 60 halvings is less than a micron
    of area.

    A big cone in a small mouth has no throat that reaches `target`: even a throat as big as
    the mouth is too small. There is no flare left to find then, and the throat stops a fifth
    below the mouth, which is the smallest ratio the rules allow, so that the horn stays
    buildable and the low-end warning is the one that tells the user about it.
    """
    target, sm = max(1e-6, float(target)), max(1e-5, float(sm))
    if sm <= target:
        return sm / 1.2
    lo, hi = target * 1e-4, sm
    for _ in range(60):
        mid = (lo + hi) / 2.0
        if flare_area(tap * length, mid, sm, length, flare, tau) > target:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2.0


def rules(design: Design) -> dict:
    """The sizes of a horn, as a dict that `resolved` fills the design from.

    * the mouth is `MOUTH_IDEAL` of the matched piston of `fc` (`_mouth_ideal`), divided by the
      image load of the room and times `size` in per cent;
    * the throat is the cone area divided by the compression; for a tapped horn that is the
      area at the tap, so `_throat_at` looks for the throat that gives it;
    * the length of a front loaded horn is the one at which an exponential flare between
      those two areas has its cutoff on `fc` (`flare_cutoff` run backwards); a tapped horn
      is a pipe, and its length is the half wave of `fc`;
    * the throat chamber is the room the cone and its magnet need and no more, because every
      litre of it lowers the upper corner `f_hc = c St / (2 pi Vtc)` of Keele; for a tapped
      horn the closed part of the path is already that room, so only what is left over counts;
    * the rear chamber of a front loaded horn is the one that stands the resonance of the cone
      on it on `fc` (`rear_chamber`); a chamber that leaves that resonance higher is a droop
      in the low end of the horn. A tapped horn has none, since behind its cone is the horn
      itself.

    A design with a `table` takes its throat, its mouth and its length from the table.
    """
    d = clamp(design)
    g = sb.group(d)
    load = float(SPACES.get(d.space, SPACES["half"])["load"])
    fc = d.fc if d.fc > 0 else FC_DEFAULT
    manual = bool(d.flare == "manual" and d.table)
    if manual:
        length = d.length if d.length > 0 else max(x for x, _ in d.table)
        if length <= 0.0:
            raise ValueError(tr("A fold table needs two positions or more: the first is the "
                                "throat and the last is the mouth."))
        st = d.st if d.st > 0 else table_area(d.table, 0.0)
        sm = d.sm if d.sm > 0 else table_area(d.table, length)
    else:
        length = 0.0
        st = d.st
        sm = d.sm if d.sm > 0 else max(1e-4, MOUTH_IDEAL * d.size / 100.0
                                       * _mouth_ideal(fc, load, d.c))
    sm = max(float(sm), 1.2 * max(1e-6, st))
    if d.horn == "tapped":
        if length <= 0:
            length = min(LENGTH_MAX, max(LENGTH_MIN, d.c / (2.0 * fc) * 1000.0))
        if st <= 0:
            st = _throat_at(g["sd"] / d.compression, sm, length, d.tap_used, d.flare, d.tau)
    else:
        if st <= 0:
            st = max(1e-5, g["sd"] / d.compression)
        if length <= 0 and sm > st:
            length = d.c * math.log(sm / st) / (4.0 * math.pi * fc) * 1000.0
        length = min(LENGTH_MAX, max(LENGTH_MIN, length))
    sm = max(sm, 1.2 * st)
    out = d.with_(st=st, sm=sm, length=length)
    closed = (flare_volume(out, 0.0, d.tap_used * length) if d.horn == "tapped" else 0.0)
    need = max(VTC_MIN, g["sd_one"] * (max(0.0, float(d.driver.xmax)) + VTC_CLEAR_MM))
    vtc = d.vtc if d.vtc > 0 else max(0.0, need - closed)
    vrc = 0.0
    if d.horn != "tapped":
        vrc = d.vrc if d.vrc > 0 else rear_chamber(d, fc)
    return {"fc": fc, "st": st, "sm": sm, "length": length, "vtc": vtc, "vrc": vrc,
            "tap": d.tap_used, "mouth_ideal": _mouth_ideal(fc, load, d.c),
            "f_hc": d.c * st / (2.0 * math.pi * max(1e-6, vtc + closed) / 1000.0),
            "f_pipe": d.c / ((2.0 if d.horn == "tapped" else 4.0)
                             * max(1.0, length) / 1000.0),
            "air": flare_volume(out, 0.0, length)}


def resolved(design: Design) -> Design:
    """The design as it is built and plotted: everything the rules fill in, filled in.

    What the user left 0 - the throat and the mouth, the length, the chambers - comes from
    `rules`; what was filled in stays as it is. The curves and the geometry all start here,
    so every one of them works with a design that has no holes in it.
    """
    d = clamp(design)
    auto = tuple(n for n in ("st", "vtc") if getattr(d, n) <= 0)
    r = rules(d)
    for name in ("st", "sm", "length", "vtc", "vrc"):
        if getattr(d, name) <= 0:
            setattr(d, name, r[name])
    d.tap = d.tap if d.tap > 0 else 0.0
    if d.length <= 0:
        raise ValueError(tr("The horn has no length, so there is nothing to build."))
    if d.sm <= d.st:
        raise ValueError(tr("The mouth of the horn must be bigger than its throat."))
    if d.tap <= 0 and d.horn == "tapped" and not (d.flare == "manual" and d.table):
        d = _tap_search(d, auto)
    return d


#: how many places between `min_tap` and `TAP_MAX` the search of `align` tries
ALIGN_TAPS = 7
#: the band the alignment of a tapped horn is judged on, as multiples of `fc`: what a sub
#: has to play, from a little under its own corner to the low-pass it is crossed at
ALIGN_LO, ALIGN_HI = 0.7, 2.5
#: the fraction of `xmax` above which the search starts to pay for excursion
ALIGN_XMAX = 0.95
#: dB lost per times-over of that, so that a tap that is louder but cannot take the power
#: does not win
ALIGN_PENALTY = 12.0
#: dB, how much better one tap has to be than the rule before the search takes it
ALIGN_GAIN = 0.3
#: the number of points the band of the search is sampled at
ALIGN_POINTS = 9


def min_tap(design: Design) -> float:
    """The least fraction of the path a tapped horn may take for its closed end.

    Behind the cone there has to be room for the basket with `DRIVER_CLEAR` of air behind it
    and, when the design has one, for the service panel and the wiring in front of the magnet;
    a horn that is longer than that keeps the cone away from the closed end, which is what the
    closed part is there for. `warnings` uses the same number when the user fills in a tap.
    """
    d = resolved(design) if design.length <= 0 else clamp(design)
    need = max(0.0, float(d.driver.depth)) + sb.DRIVER_CLEAR
    if d.service_panel:
        need += SERVICE_CLEAR
    return min(TAP_MAX, max(TAP_MIN, need / max(1.0, d.length)))


def _tapped_at(d: Design, tap: float, auto=("st", "vtc")) -> Design:
    """The design with the cone at `tap` of the path.

    The cone compresses the air where it stands and the closed part of the duct is already part
    of the throat chamber, so both follow from the tap - but only for what the design left to
    the rules: a throat or a chamber the user filled in stays as it is."""
    auto = set(auto)
    out = d.with_(tap=float(tap))
    if not auto:
        return out
    g = sb.group(d)
    if "st" in auto:
        out = out.with_(st=_throat_at(g["sd"] / d.compression, d.sm, d.length, out.tap,
                                      d.flare, d.tau))
    if "vtc" in auto:
        closed = flare_volume(out, 0.0, out.tap * out.length)
        need = max(VTC_MIN, g["sd_one"] * (max(0.0, float(d.driver.xmax)) + VTC_CLEAR_MM))
        out = out.with_(vtc=max(0.0, need - closed))
    return out


def _align_score(d: Design) -> float:
    """dB, what a tapped alignment is worth: the mean level over the band a sub has to play,
    minus what a cone that runs out of its suspension costs. `ALIGN_POINTS` are enough to hold
    the shape of the curve and keep the search snappy in the dialog."""
    f = np.geomspace(ALIGN_LO * d.fc, ALIGN_HI * d.fc, ALIGN_POINTS)
    r = response(d.driver, d, freqs=f, power=d.power_used)
    over = float(np.max(np.abs(r["excursion_mm"]))) / max(0.1, float(d.driver.xmax))
    return float(np.mean(r["spl"])) - ALIGN_PENALTY * max(0.0, over - ALIGN_XMAX)


def _tap_search(d: Design, auto=("st", "vtc")) -> Design:
    """The design with the fraction of the path at which a tapped horn takes the driver out.

    The rule puts the cone a third of the way from the closed end, which is where the pipe mode
    of the horn has its pressure maximum and the next mode its node. How loud the horn is over
    its band says something else: everything behind the cone is path that carries no sound and
    a volume that stands as a compliance across the throat, so the further the cone moves
    towards the closed end, the more of the horn works and the flatter the top of the band
    comes out, while the low end barely changes. The search tries `ALIGN_TAPS` places from
    `min_tap` - where the driver still fits - to `TAP_MAX` and takes the flattest and loudest
    of them, but only on a clear win, so a design keeps the rule when there is nothing to gain.
    """
    best = _tapped_at(d, d.tap_used, auto)
    score = _align_score(best)
    for tap in np.linspace(min_tap(d), TAP_MAX, ALIGN_TAPS):
        cand = _tapped_at(d, float(tap), auto)
        if abs(cand.tap - best.tap) < 1e-6:
            continue
        try:
            got = _align_score(cand)
        except (ValueError, ZeroDivisionError, FloatingPointError):
            continue
        if got > score + ALIGN_GAIN:
            best, score = cand, got
    return best


def align(design: Design) -> Design:
    """The design with everything the rules and the search fill in filled in.

    That is `resolved`, whose sizes come from `rules` and whose tap comes from `_tap_search`;
    it is the horn that is built and plotted. Nothing is searched for a front loaded horn -
    its throat, its mouth and its length follow from the cutoff - nor for a design whose tap
    was filled in by hand, nor for a table of the fold layout, where the duct is what it is.
    """
    return resolved(design)


def path_area(design: Design, x: float) -> float:
    """m2, the area of the duct `x` millimetres along the path of a resolved design."""
    if design.flare == "manual" and design.table:
        return table_area(design.table, x)
    return flare_area(x, design.st, design.sm, design.length, design.flare, design.tau)


def flare_volume(design: Design, x0: float, x1: float, n: int = 64) -> float:
    """litre, the air of the path between `x0` and `x1` millimetres: the integral of S dx.

    Simpson over the path, which is exact for a cone and good to a fraction of a per cent
    for the other laws; the table of a manual horn is made of straight pieces, and 64 panels
    is more than enough of those. A litre comes out of `S [m2] * dx [mm]` for free, because
    the millimetre and the thousand of the litre cancel.
    """
    x0, x1 = min(float(x0), float(x1)), max(float(x0), float(x1))
    if x1 <= x0:
        return 0.0
    n = max(8, int(n) + int(n) % 2)
    h = (x1 - x0) / n
    total = path_area(design, x0) + path_area(design, x1)
    for i in range(1, n):
        total += path_area(design, x0 + i * h) * (4.0 if i % 2 else 2.0)
    return total * h / 3.0


def chamber_volume(design: Design) -> float:
    """litre, the air in front of the cone: the throat chamber of the design.

    A front loaded horn is driven at its throat and this is the room between its cone and the
    mouth of the horn; together with the duct it makes the high pass that `cone_load` shows.
    A tapped horn drives the duct at the tap, and its chamber is part of the room *behind* the
    cone, so for that horn there is nothing in front of the cone but the duct and `rear_load`
    counts the chamber with the closed part of the path.
    """
    return 0.0 if design.horn == "tapped" else max(0.0, design.vtc)


def horn_duct(design: Design, f_top: float = SEG_TOP) -> tuple:
    """The `(S1, S2, length mm)` segments of the part of the path that carries the sound.

    A front loaded horn is driven at its throat, so that is the whole path; a tapped one at
    the tap, so everything in front of the tap is chamber and not duct. A horn with a table
    keeps the joints of the table where they are (`segments_of_table`), because those are
    the places where the cabinet changes the area; the laws are resampled by `segments_of`.
    """
    x0 = design.tap_used * design.length if design.horn == "tapped" else 0.0
    x0 = min(max(0.0, x0), design.length - 1.0)
    length = design.length - x0
    if length <= 0.0:
        return ()
    if design.flare == "manual" and design.table:
        pts = sorted({x0, design.length} | {float(x) for x, _ in design.table
                                            if x0 < float(x) < design.length})
        return segments_of_table([(x, table_area(design.table, x)) for x in pts],
                                 f_top=f_top, c=design.c)
    law = lambda u: path_area(design, x0 + u)
    return tuple(segments_of(law, length, path_area(design, x0),
                             path_area(design, design.length), f_top=f_top,
                             c=design.c))


# --------------------------------------------------------------------------
#  what the horn does to the driver
# --------------------------------------------------------------------------

def perimeter_of(s: float) -> float:
    """m, the wall the air touches per metre of duct of a duct of area `s` m2.

    The viscothermal loss is a few hundredths of a dB per metre, so the exact shape of a
    folded leg does not matter: the perimeter of the circle of the same area is within a few
    per cent of that of a rectangular leg of it.
    """
    return 2.0 * math.sqrt(math.pi * max(1e-9, float(s)))


def duct_perimeter(design: Design) -> float:
    """m, the wall the air touches per metre of duct, of the mean area of the horn."""
    return perimeter_of(math.sqrt(max(1e-9, design.st) * max(1e-9, design.sm)))


def path_segments(design: Design, x0: float, x1: float, f_top: float = SEG_TOP) -> tuple:
    """The segments of the piece of the path between `x0` and `x1` millimetres.

    The same staircase of exact cones as `horn_duct`, for a piece of the path that is not the
    duct: the closed part of a tapped horn is one of them, and a test in `tests` measures a
    leg of it against a transmission line."""
    x0, x1 = float(x0), float(x1)
    span = abs(x1 - x0)
    if span <= 0.0:
        return ()
    lo, hi = min(x0, x1), max(x0, x1)
    if design.flare == "manual" and design.table:
        pts = sorted({lo, hi} | {float(x) for x, _ in design.table if lo < float(x) < hi})
        return segments_of_table([(x, table_area(design.table, x)) for x in pts], f_top=f_top,
                                 c=design.c)
    law = lambda u: path_area(design, lo + u)
    return tuple(segments_of(law, span, path_area(design, lo), path_area(design, hi),
                             f_top=f_top, c=design.c))


def _chain_of(design: Design, segs, s_mean: float, f) -> tuple:
    """The `(matrix [n, 2, 2], wave number [n])` of a list of segments of mean area `s_mean`.

    `losses` decides whether the wave number carries the boundary layer of `attenuation`;
    with them off the wave number is the plain `2 pi f / c`.
    """
    f = np.maximum(np.atleast_1d(np.asarray(f, dtype=float)), 0.1)
    if design.losses:
        kc = wave_number(f, max(1e-9, float(s_mean)), perimeter_of(max(1e-9, float(s_mean))),
                         design.c, design.rho)
    else:
        kc = 2.0 * np.pi * f / design.c
    return chain(segs, kc, design.rho * design.c), kc


def duct_chain(design: Design, f, f_top: float = SEG_TOP) -> tuple:
    """The `(matrix [n, 2, 2], wave number [n])` of the duct of the design."""
    segs = horn_duct(design, f_top=f_top)
    if not segs:
        raise ValueError(tr("The horn is shorter than the tap, so it has no duct at all."))
    return _chain_of(design, segs, math.sqrt(max(1e-9, design.st) * max(1e-9, design.sm)), f)


def closed_chain(design: Design, f, f_top: float = SEG_TOP) -> tuple:
    """The matrix of the closed part of a tapped horn, from the closed end to the tap.

    `(None, None)` for a front loaded horn and for a tap of 0; `closed_load` is the function
    to call for what stands behind the cone, because it knows what nothing is.
    """
    x1 = design.tap_used * design.length if design.horn == "tapped" else 0.0
    segs = path_segments(design, 0.0, min(max(0.0, x1), design.length))
    if not segs:
        return None, None
    s0, s1 = path_area(design, 0.0), path_area(design, x1)
    return _chain_of(design, segs, math.sqrt(max(1e-9, s0) * max(1e-9, s1)), f)


def duct_input(design: Design, f, mat=None, space: str = "", matched: bool = False):
    """Pa s / m5, the impedance the duct presents at the point where the cone drives it.

    The transmission line formula over the matrix of `duct_chain`, with the mouth terminated
    by `mouth_load` - the piston of the room, or `rho c / S` when `matched` asks for the
    infinite horn of Webster.
    """
    f = np.maximum(np.atleast_1d(np.asarray(f, dtype=float)), 0.1)
    if mat is None:
        mat, _ = duct_chain(design, f)
    zl = mouth_load(design.sm, f, space or design.space, matched=matched,
                    rho=design.rho, c=design.c)
    return (mat[..., 0, 0] * zl + mat[..., 0, 1]) / (mat[..., 1, 0] * zl + mat[..., 1, 1])


def closed_load(design: Design, f, mat=None):
    """Pa s / m5 of the closed part of a tapped horn, seen from the tap where the cone sits.

    The far end is a wall (`U = 0`), so with the matrix of `closed_chain` the first column
    reads `p = A p_wall`, `U = C p_wall` and the impedance is `A / C`; for a uniform duct that
    is `-j rho c cot(k L) / S`, the compliance `S L / (rho c^2)` of its own volume far below
    the quarter wave and a short circuit at it: the wall is a pressure maximum there and the
    tap a flow maximum, so the cone stands unloaded. That is why a tapped horn wants its
    driver as close to the closed end as the basket allows; `_tap_search` looks for it and
    `warnings` says when a hand-set tap does not hold the driver.
    """
    f = np.maximum(np.atleast_1d(np.asarray(f, dtype=float)), 0.1)
    if mat is None:
        mat, _ = closed_chain(design, f)
    if mat is None:
        return np.zeros(f.shape, dtype=complex)
    c = mat[..., 1, 0]
    c = np.where(np.abs(c) > 1e-15, c, 1e-15 + 0j)
    return mat[..., 0, 0] / c


def cone_load(design: Design, f, mat=None):
    """Pa s / m5 of what the cone pushes on: the duct with the throat chamber in parallel.

    The chamber is a compliance `Vtc / (rho c^2)` and the duct an impedance, side by side on
    the same pressure, so their admittances add. Below the cutoff of the horn most of the
    cone flow goes into the chamber, which is why a front loaded horn is a high pass; a tapped
    horn has no chamber in front of its cone (`chamber_volume`) and pushes on the duct alone.
    """
    f = np.maximum(np.atleast_1d(np.asarray(f, dtype=float)), 0.1)
    ctc = chamber_volume(design) * 1e-3 / (design.rho * design.c ** 2)
    z = duct_input(design, f, mat)
    y = np.divide(1.0, z, out=np.zeros_like(z), where=np.abs(z) > 1e-12) + 2j * np.pi * f * ctc
    return 1.0 / y


def rear_load(design: Design, f):
    """Pa s / m5 of the air behind the cone.

    A front loaded horn has the sealed chamber of `vrc`: the same compliance and the same
    leakage of `Ql` as the sealed box of part 1. Behind the cone of a tapped horn is the
    closed part of the path - a tube closed at one end, so a compliance far below its quarter
    wave and a short circuit at it (`closed_load`) - with the chamber of the design in parallel
    with it when the closed part is too short to hold the driver. The leakage of the wood
    stands across both.
    """
    f = np.maximum(np.atleast_1d(np.asarray(f, dtype=float)), 0.1)
    w = 2.0 * np.pi * f
    rc2 = design.rho * design.c ** 2
    if design.horn == "tapped":
        crc = flare_volume(design, 0.0, design.tap_used * design.length) * 1e-3 / rc2 \
            + max(0.0, design.vtc) * 1e-3 / rc2
        z = closed_load(design, f)
        extra = max(0.0, design.vtc) * 1e-3 / rc2
        if extra > 0.0:
            y = np.divide(1.0, z, out=np.zeros_like(z), where=np.abs(z) > 1e-12) + 1j * w * extra
            z = 1.0 / y
    else:
        if design.vrc <= 0.0:
            return np.zeros(f.shape, dtype=complex)
        crc = design.vrc * 1e-3 / rc2
        z = -1j / (w * crc)
    if crc <= 0.0:
        return z
    g = sb.group(design)
    ral = design.ql_used / (2.0 * math.pi * g["fs"] * crc)
    y = np.divide(1.0, z, out=np.zeros_like(z), where=np.abs(z) > 1e-12) + 1.0 / ral
    return 1.0 / y


def _filters(design: Design) -> sb.Design:
    """A box design with only the filters of this horn, to reuse `speaker_box.filter_response`."""
    return sb.Design(driver=design.driver, kind="sub", box="sealed",
                     filters=design.filters, hipass=design.hipass_used,
                     lowpass=design.lowpass_used)


def cone_flow(design: Design, f, power: float, filtered: bool = True, mat=None) -> tuple:
    """The cone of the design at `power` watts: `(flow m3/s, pascal on the horn, total load)`.

    The loop is that of `speaker_box.loop_currents`: the source is `Bl sqrt(P / (n Re)) / Sd`
    in pascal, and the cone sees its own mass, resistance and compliance in series with
    `cone_load` and `rear_load`, which is exactly where the box of a vented cabinet stands in
    part 1. The pascal returned is the one across the *horn* - the chamber behind the cone
    presses on the other side of it - and the load is the sum of both, which is what
    `speaker_box.impedance` wants. `mat` is the matrix of the duct, to keep from building it
    twice.
    """
    e = sb.group(design)
    f = np.maximum(np.atleast_1d(np.asarray(f, dtype=float)), 0.1)
    jw = 2j * np.pi * f
    if mat is None:
        mat, _ = duct_chain(design, f)
    zc = cone_load(design, f, mat)
    z = zc + rear_load(design, f)
    p = max(0.0, float(power))
    pg = e["bl"] * math.sqrt(p / (e["n"] * e["re"])) / e["sd_one"]
    if filtered:
        pg = pg * sb.filter_response(f, _filters(design))
    ud = pg / (e["ras"] + e["rae"] + jw * e["mas"] + 1.0 / (jw * e["cas"]) + z)
    return ud, ud * zc, z


def duct_flow(design: Design, p_drive, f, mat=None):
    """m3/s of the flow the duct takes at its drive point from the pressure across the cone."""
    if mat is None:
        mat, _ = duct_chain(design, f)
    return np.asarray(p_drive, dtype=complex) / duct_input(design, f, mat)


def mouth_flow(design: Design, p_drive, f, mat=None) -> np.ndarray:
    """m3/s at the mouth of a horn whose drive point carries the pressure `p_drive`.

    The matrix of the duct maps the state at the mouth to the state at the drive point and
    its determinant is 1, so walking back costs nothing: `U2 = -C p1 + A U1`.
    """
    if mat is None:
        mat, _ = duct_chain(design, f)
    u1 = np.asarray(p_drive, dtype=complex) / duct_input(design, f, mat)
    return -mat[..., 1, 0] * np.asarray(p_drive, dtype=complex) + mat[..., 0, 0] * u1


def response(driver: Driver, design: Design, freqs=None, power=None) -> dict:
    """The curves of a horn at `power` watts, as arrays over `freqs`.

    The same keys as `speaker_box.response`, so the dialog and the worksheet draw them
    unchanged: `spl` is the dB SPL at the listening distance of the design in the room it
    names (a mouth on the floor, against a wall or in a corner), `excursion_mm` the peak
    excursion of one cone,
    `impedance` the load of the amplifier and `filter_db` the filters. A horn has no port, so
    where part 1 gives the velocity in the port this gives the velocity at the `mouth_ms`,
    and `throat_ms` is the velocity in the throat, where the noise of the air starts first.

    Along with these the dict carries how loud the horn gets, exactly as part 1 does it:
    `max_spl` is the dB SPL at which the first limit is reached, `max_spl_w` the wattage that
    does it, `max_spl_limit` which of the limits rules at every frequency and `max_spl_text`
    the sentence of it; `phase_deg` is the phase of the pressure at the listening distance
    and `delay_ms`
    the group delay.

    A design that is not filled in yet gets its sizes from `rules` first, so the dialog can
    call this with whatever the user has typed so far.
    """
    if driver is not design.driver:
        design = design.with_(driver=driver)
    d = resolved(design)
    f = sb.frequencies() if freqs is None else np.atleast_1d(np.asarray(freqs, dtype=float))
    p = d.power_used if power is None else _num(power, tr("Power"))
    p = p if p > 0 else 1.0
    e = sb.group(d)
    mat, _ = duct_chain(d, f)
    ud, p_drive, zload = cone_flow(d, f, p, mat=mat)
    u_duct = duct_flow(d, p_drive, f, mat)
    u_mouth = mouth_flow(d, p_drive, f, mat)
    w = 2.0 * np.pi * f
    s_drive = horn_duct(d)[0][0]
    excursion = math.sqrt(2.0) * np.abs(ud) / (w * e["sd"]) * 1000.0       # mm, peak
    out = {"freqs": f, "spl": pressure_at(d.space, u_mouth, f, d.distance_used, d.rho),
           "excursion_mm": excursion,
           "mouth_ms": math.sqrt(2.0) * np.abs(u_mouth) / max(1e-9, d.sm),
           "throat_ms": math.sqrt(2.0) * np.abs(u_duct) / max(1e-9, s_drive),
           "port_ms": math.sqrt(2.0) * np.abs(u_mouth) / max(1e-9, d.sm),
           "impedance": sb.impedance(e, _filters(d), f, zload),
           "filter_db": 20.0 * np.log10(np.abs(sb.filter_response(f, _filters(d))) + 1e-30),
           "cone": ud, "port_flow": u_mouth, "duct_flow": u_duct, "load": zload}
    out.update(_max_spl(d, f, out["spl"], excursion, out["throat_ms"], out["mouth_ms"], p))
    out["phase_deg"], out["delay_ms"] = sb.phase_delay(1j * w * u_mouth, f)
    return out


def _max_spl(design: Design, freqs, spl, excursion, throat, mouth, power) -> dict:
    """The ceiling of a horn, out of the curves that `power` watts give.

    Four limits take turns: the cone at Xmax, the air in the throat and at the mouth at the
    speed where it starts to make noise (`THROAT_VMAX` and `MOUTH_VMAX`), and the coil at the
    rating of the drivers, or the wattage of the design when the user set one that is lower.
    Along with the keys of `speaker_box.spl_ceiling` this gives `max_spl_w`, the wattage that
    reaches the ceiling.
    """
    p = max(_num(power, tr("Power")), 1e-30)
    limits = []
    xmax = max(0.0, _num(design.driver.xmax, tr("Xmax")))
    if xmax > 0:
        limits.append(("excursion", excursion, xmax, 1.0))
    limits.append(("throat", throat, THROAT_VMAX, 1.0))
    limits.append(("mouth", mouth, MOUTH_VMAX, 1.0))
    limits.append(("power", np.full(np.shape(spl), p), sb.power_ceiling(design), 2.0))
    out = sb.spl_ceiling(freqs, spl, limits)
    out["max_spl_w"] = out["max_spl_gain"] * max(_num(power, tr("Power")), 0.0)
    return out


def max_spl(design: Design, freqs=None) -> dict:
    """The loudest the horn gets at every frequency, and the limit that holds it there.

    The same keys as `speaker_box.max_spl`: `spl` is the dB SPL at one metre of the level
    where the *first* limit is reached - the cone at Xmax, the air in the throat or at the
    mouth, or the drivers at their rating, with the filters of the design on - `w` the
    wattage that reaches it, `limit` which of them rules and `text` the sentence for the
    summary.
    """
    r = response(design.driver, design, freqs)
    return {"freqs": r["freqs"], "spl": r["max_spl"], "w": r["max_spl_w"],
            "limit": r["max_spl_limit"], "text": r["max_spl_text"]}


# ------------------------------------------------------------- the low end


def _low_edge(freqs, spl, i1: int, level: float, drop: float) -> float:
    """Hz, where the curve first comes up to `drop` dB below `level`, seen from the bottom up
    to the index `i1`; the lowest frequency when it already stands there, the one at `i1` when
    it never gets there."""
    f, s = np.asarray(freqs, dtype=float), np.asarray(spl, dtype=float)
    want = level - drop
    i1 = min(max(int(i1), 0), len(f) - 1)
    up = np.flatnonzero(s[:i1 + 1] >= want)
    if not len(up):
        return float(f[i1])
    i = int(up[0])
    if i == 0:
        return float(f[0])
    return float(np.interp(want, (s[i - 1], s[i]), (f[i - 1], f[i])))


def bandwidth(design: Design, freqs=None) -> dict:
    """The low end of the horn itself: `level`, `plateau`, `f3`, `f10` and the `ripple`.

    As in part 1 these are the curves of the box *without* the filters, because that is what
    the horn has to be good at by itself: the high-pass of a tapped horn stands on its pipe
    resonance and would cut away the peak that is the reason for the whole design.

    The reference of a horn is not the one of a box, though: above four times `fc` a horn for
    40 Hz is beaming into the room and its curve has nothing left to say about the low end, so
    `plateau` is the middle of the band it works in, `PLATEAU_LO` to `PLATEAU_HI` times `fc`,
    and `ripple` the wave that band makes around it - several decibels for a tapped horn, the
    price of a mouth that is small for its length. `f3` and `f10` are 3 and 10 dB under the
    plateau, sought from the bottom of the curve upward (`_low_edge`): where the curve first
    comes up to that level is the corner. Seen from the band downward instead, a dip at the
    left edge of the band - a front horn with a small mouth peaks at fc and dips above it - or
    one of the sharp notches the closed stub of a tapped horn makes would become the corner,
    while the horn still plays loud below it. `level` is the highest point of the curve in the
    band that is kept.
    """
    d = resolved(design).with_(filters=False)
    f = (np.logspace(math.log10(sb.BAND_LO), math.log10(2.0 * sb.BAND_TOP), 241)
         if freqs is None else np.atleast_1d(np.asarray(freqs, dtype=float)))
    r = response(d.driver, d, freqs=f, power=1.0)
    fr, ss_all = np.asarray(r["freqs"], dtype=float), np.asarray(r["spl"], dtype=float)
    keep = (fr >= sb.BAND_LO) & (fr <= sb.BAND_TOP)
    if not keep.any():
        keep = np.ones(fr.shape, dtype=bool)
    ff, ss = fr[keep], ss_all[keep]
    work = (ff >= PLATEAU_LO * d.fc) & (ff <= min(PLATEAU_HI * d.fc, 2.0 * sb.BAND_TOP))
    if work.sum() < 2:
        work = ff >= np.percentile(ff, 75)
    iw = np.flatnonzero(work)
    plateau = float(np.median(ss[iw]))
    i1 = int(iw[-1])                                          # the right edge of the band
    return {"level": float(np.max(ss)), "plateau": plateau,
            "ripple": max(0.0, float(np.max(ss[iw]) - np.min(ss[iw]))),
            "f3": _low_edge(ff, ss, i1, plateau, 3.0),
            "f10": _low_edge(ff, ss, i1, plateau, 10.0),
            "freqs": fr, "spl": ss_all}


def fc_aim(design: Design) -> float:
    """Hz, the corner the rules of this driver and this room really aim at.

    That is `fc` when the driver can reach it in a horn and, when it cannot, the lowest corner
    it can reach at all: for a front loaded horn the resonance of the cone on the biggest
    chamber the rules give it (`rear_chamber`), for a tapped one the longest pipe the rules
    dare to build. A horn whose `f3` stands above the fc it was asked for is not a mistake of
    the flare when it stands on this number; `warnings` quotes it.
    """
    d = clamp(design)
    fc = d.fc if d.fc > 0 else FC_DEFAULT
    if d.horn == "tapped":
        return max(fc, d.c / (2.0 * LENGTH_MAX / 1000.0))
    vrc = d.vrc if d.vrc > 0 else rear_chamber(d, fc)
    return max(fc, rear_resonance(d, vrc))


def droop_at(design: Design, band: dict) -> float:
    """dB, how far the curve of `bandwidth` stands down at the cutoff this horn is asked for.

    A horn for 40 Hz that is six decibels down at 40 Hz stops higher than it was made for,
    whatever the -3 dB point of the curve says; this is the number that says so.
    """
    fc = clamp(design).fc
    f = np.asarray(band.get("freqs", []), dtype=float)
    s = np.asarray(band.get("spl", []), dtype=float)
    if f.size < 2 or not float(f[0]) <= fc <= float(f[-1]):
        return 0.0
    return max(0.0, float(band["plateau"]) - float(np.interp(fc, f, s)))


def low_end_by(design: Design, band: dict = None) -> tuple:
    """(Hz, text) of the corner that holds the low end of this horn, for the summary.

    Three things can hold it: the air behind the cone (`rear_resonance`), the cutoff of the
    flare (`flare_cutoff`) and, for a tapped horn, the standing wave of the pipe, which is
    what the whole design stands on. The mouth is not a corner of its own here - it is in the
    cutoff of the flare through `ln(Sm / St)` and the summary says how big it is of the
    matched one - but when neither of the corners explains the `f3` of the curve, what is left
    is the mouth: a mouth small for its horn gives the flare little to hand the air over to.
    """
    d = resolved(design)
    if d.horn == "tapped":
        f = d.c / (2.0 * max(1.0, d.length) / 1000.0)
        return f, tr("the pipe resonance of {f} Hz").format(f=round(f, 1))
    rear = rear_resonance(d, d.vrc)
    flare = flare_cutoff(d.st, d.sm, d.length, d.c)
    top, text = max(
        (rear, tr("the rear chamber of {v} litre at {f} Hz").format(
            v=round(d.vrc, 1), f=round(rear, 1))),
        (flare, tr("the cutoff of the flare at {f} Hz").format(f=round(flare, 1))))
    if band is None:
        band = bandwidth(design)
    if band["f3"] > FC_TOL * top:
        load = float(SPACES.get(d.space, SPACES["half"])["load"])
        text = tr("the mouth of {a} cm2, {p} % of the matched one").format(
            a=round(d.sm * 1e4, 1), p=round(100.0 * d.sm / _mouth_ideal(d.fc, load, d.c)))
    return top, text


# --------------------------------------------------------------------------
#  the cabinet: the folds and the boards that hold them
# --------------------------------------------------------------------------

class CannotFit(ValueError):
    """Raised when the horn does not fit in a cabinet of boards.

    A horn is a long thing in a small room, and at some point the folds stop paying: the
    throat becomes a slot no hand can get into, the mouth no longer fits in the baffle or the
    path is longer than the folds can hold. `layout` and `cabinet` then say so instead of
    drawing a cabinet that is too short; nothing is ever quietly built shorter than the horn.
    `want` holds the size the layout would have needed - `width`, `depth` and `height` of the
    outside in millimetres - or nothing at all when no box would do.
    """

    def __init__(self, message: str, want: dict = None):
        super().__init__(message)
        self.want = dict(want or {})


#: mm, the least height of a fold: a fold you cannot get a hand and a clamp into is not a
#: fold, even when the area of the flare would like it thinner
LEG_MIN = 20.0
#: mm, the least length of path that becomes a fold of its own; shorter pieces are joined to
#: the fold next to them, because two boards that close are one board
SPAN_MIN = 120.0
#: the factor by which one fold may be bigger than the one before it, and the most folds
#: the layout will ever make; `cabinet` relaxes the factor until the folds fit
STEP_MAX, FOLDS_MAX = 1.5, 26
#: the factor from which `warnings` reports the staircase as coarse: a long exponential over
#: the folds a room holds easily grows by more than `STEP_MAX` per fold anyway, so only a
#: staircase that more than doubles per fold is worth telling the user about
STEP_WARN = 2.5
#: mm, the steps the inner width is tried in
WIDTH_STEP = 50.0
#: mm: the least depth of a fold - shorter than this a shelf is a baffle nobody can saw
#: straight - and the sizes a cabinet should not pass. `CannotFit` comes back when the horn
#: needs more than `DEPTH_MAX` or `HEIGHT_MAX`; the depth a fold really needs follows from the
#: turn round its end, so there is no lower limit to the length of the turn itself here.
WIDTH_MAX, DEPTH_MIN, DEPTH_MAX, HEIGHT_MAX = 1600.0, 120.0, 2000.0, 2000.0


def turn_bend(hi: float, hj: float, t: float) -> tuple:
    """What a 180 degree turn costs: `(mm of path, mm of depth its plenum needs)`.

    The shelf between two folds stops short of the wall they run to and the air turns round
    its end. The centre line then describes a half circle over half the distance between the
    middle lines of the two folds - `(hi + hj) / 2 + t` - so the turn costs pi times half of
    that and wants twice its own radius of open depth. `turn_gap` of the design is the least
    passage that is left; a tall fold asks for more and that is what comes back here.
    """
    r = 0.25 * (max(0.0, float(hi)) + max(0.0, float(hj))) + 0.5 * max(0.0, float(t))
    return math.pi * r, 2.0 * r


#: mm, the least distance from the face of a reflector board to the corner behind it beyond the
#: board itself: a board that does not fit its corner with this much to spare is left out
REFLECTOR_SPARE = 2.0
#: the largest leg of a reflector as a part of the narrower side of its turn: a board as big
#: as the passage stands in the way instead of turning the air, and the corner it fills is
#: only where the air stood still, not the whole turn
REFLECTOR_PART = 0.5


def reflector_leg(gap: float, h: float) -> float:
    """mm, the leg of the 45 degree reflector in the outer corner of a turn.

    The air comes out of a fold of height `h` and turns round the end of the shelf into a
    passage of `gap`. In the corner where the fold meets the wall it turns against it stands
    still - the turn of `turn_bend` is a curve and never reaches it - and a board at 45 degrees
    across that corner turns the air there instead of letting it eddy (the corner reflectors of
    folded bass horns: US 7520368). The board may not narrow the passage: the face of a board
    with legs `a` lies at `(gap + h - a) / sqrt 2` from the end of the shelf, and that has to
    stay at least the narrower of `gap` and `h`. It is no longer than `REFLECTOR_PART` of that
    narrower side either: it only fills the corner where the air stood still.
    """
    gap, h = max(0.0, float(gap)), max(0.0, float(h))
    narrow = min(gap, h)
    return max(0.0, min(REFLECTOR_PART * narrow, gap + h - math.sqrt(2.0) * narrow))


def _reflectors(d: Design, bands: list, t: float, D: float, H: float) -> list:
    """The reflector boards of the turns: one in the corner below the shelf end and one above.

    Every turn has two outer corners at the wall it turns against: where the floor of the fold
    meets that wall, and where the ceiling of the next fold meets it. A turn into the fold of
    the driver's chamber is left alone (the chamber and its boards stand there), and so is a
    corner of the back wall at the height of the terminal plate. Each item gives the wall
    (`y` 0.0 for the front, `D` for the back), the corner (`z`, `up` when the corner is at the
    floor so the board leans up from it), the leg and the band it belongs to.
    """
    if not d.reflectors:
        return []
    out = []
    plate = max(0.0, float(d.terminal))
    t_lo, t_hi = 0.25 * H - 0.5 * plate - sb.BAFFLE_MARGIN, 0.25 * H + 0.5 * plate + sb.BAFFLE_MARGIN
    for j in range(len(bands) - 1):
        b, nb = bands[j], bands[j + 1]
        if nb["chamber"]:
            continue
        wall = D if b["front"] else 0.0
        h_end = b["h"] if b["chamber"] else b["height"]
        for z, h, up, name in ((b["z"], h_end, True, "low"),
                               (nb["z"] + nb["height"], nb["height"], False, "high")):
            a = reflector_leg(b["gap"], h)
            if a / math.sqrt(2.0) < t + REFLECTOR_SPARE:
                continue                                  # the board does not fit its corner
            z0, z1 = (z, z + a) if up else (z - a, z)
            if wall > 0.0 and plate > 0.0 and z0 < t_hi and z1 > t_lo:
                continue                                  # the terminal plate is there
            out.append({"band": j, "corner": name, "y": wall, "z": z, "up": up, "leg": a})
    return out


def reflector_name(k: int) -> str:
    """The name of the k-th reflector board (from 0), as the cut list and the drawing say it."""
    return tr("Reflector {n}").format(n=k + 1)


def reflector_faces(r: dict, t: float) -> tuple:
    """((face start, face end), (back start, back end)) of a reflector in the section, as
    (depth, height) points of the inside: the face is where the air turns, the back lies a
    board further into the corner and both ends sit on the wall and on the floor or ceiling."""
    a = float(r["leg"])
    back = a - t * math.sqrt(2.0)
    s = -1.0 if r["y"] > 0.0 else 1.0                 # from the wall into the cabinet
    y, z = float(r["y"]), float(r["z"])
    v = 1.0 if r["up"] else -1.0                      # from the corner along the wall
    face = ((y + s * a, z), (y, z + v * a))
    rear = ((y + s * back, z), (y, z + v * back))
    return face, rear


def _along(band: dict, depth: float, s: float) -> float:
    """mm from the baffle of a point `s` millimetres along the fold it runs in.

    The folds run in turn from the baffle to the back and back again; `s` is measured from the
    end where the path comes in, which is the baffle of an even fold and the back of an odd
    one, so the millimetres of the drawing have to be turned round for every other fold.
    """
    return float(s) if band["front"] else float(depth) - float(s)


def _board(band: dict, depth: float, s: float, t: float) -> tuple:
    """The `(u0, u1)` of a board of `t` millimetres at `s` along the fold, from the baffle.

    A board stands with its thickness in the direction the air goes on, so it hangs on the far
    side of the place where it is in a fold that runs away from the baffle and on the near side
    of one that runs back to it.
    """
    u = _along(band, depth, s)
    return (u, u + t) if band["front"] else (u - t, u)


def _drive_x(design: Design) -> float:
    """mm along the path where the cone drives it: 0 of a front loaded horn, the tap of a
    tapped one."""
    if design.horn != "tapped":
        return 0.0
    return min(max(0.0, design.tap_used * design.length), design.length)


def drive_area(design: Design) -> float:
    """m2, the area of the duct where the cone drives it.

    Of a front loaded horn that is the throat; of a tapped one it is the cross-section of the
    path at the tap, which is the throat of that horn in everything but its name - `rules`
    picks the throat of a tapped horn so that it comes out as the cone area over the
    compression at exactly that place.
    """
    if design.horn != "tapped":
        return max(1e-6, float(design.st))
    return path_area(design, _drive_x(design))


def _fold_of(folds: list, x: float) -> int:
    """The index of the fold that holds `x` millimetres along the path, or of the one that
    starts there when `x` is a boundary.

    The fold that starts at the drive point is the one the cone drives into, so a point that
    is exactly on a boundary belongs to the fold on the far side of it.
    """
    for i, (_x0, x1, _s) in enumerate(folds):
        if x < x1 - 1e-6:
            return i
    return max(0, len(folds) - 1)


def _folds(design: Design, n: int) -> list:
    """The path cut into folds: `[(x0, x1, area m2), ...]` of `n` pieces or a couple more.

    The cabinet is a staircase: every fold is a piece of constant area, and the boundary
    between two folds is the place where the law has grown by the factor that `n` folds allow
    over the whole taper, so the staircase keeps as close to the law as that many boards
    allow. Two pieces are anchored to the design and not to the mean of the law: the fold the
    cone drives, because that area is what the horn is named for, and the last one, which is
    the mouth. The place where a tapped horn is driven always becomes a boundary, so that the
    driver's chamber sits at the start of a fold of its own. The number of folds is always
    even - an odd one would end the last fold at the far wall, where the mouth cannot be - and
    when the law gives an odd number the longest fold that is long enough is halved.
    """
    d = design
    x_drv = _drive_x(d)
    step = max(STEP_MAX, (max(1e-6, d.sm) / max(1e-9, drive_area(d))) ** (1.0 / max(1, int(n))))
    bounds = [0.0]
    x = 0.0
    while len(bounds) < int(n):
        want = path_area(d, x) * step
        if path_area(d, d.length) <= want:
            break
        lo, hi = x, d.length
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if path_area(d, mid) < want:
                lo = mid
            else:
                hi = mid
        x = 0.5 * (lo + hi)
        if x > d.length - SPAN_MIN:
            break
        bounds.append(x)
    bounds.append(d.length)
    if SPAN_MIN < x_drv < d.length - SPAN_MIN and all(abs(x_drv - b) > 1e-6 for b in bounds):
        bounds.append(x_drv)
        bounds.sort()
    out = [[a, b, flare_volume(d, a, b) / max(1e-9, b - a)] for a, b in zip(bounds, bounds[1:])]
    while len(out) > 1:
        for i, (a, b, _s) in enumerate(out):
            if b - a < SPAN_MIN:
                j = i or 1
                out[j - 1][1] = out[j][1]
                del out[j]
                break
        else:
            break
    for row in out:                                   # a merged piece is not the mean of the
        row[2] = flare_volume(d, row[0], row[1]) / max(1e-9, row[1] - row[0])   # two before it
    while len(out) % 2:                               # the mouth needs the last fold to end at
        left = [k for k in range(len(out)) if k != _fold_of(out, x_drv)]     # the baffle again
        if not left:
            break
        i = max(left, key=lambda k: out[k][1] - out[k][0])
        x = 0.5 * (out[i][0] + out[i][1])
        if min(x - out[i][0], out[i][1] - x) < SPAN_MIN:
            break                                       # nothing long enough left to halve
        out.insert(i + 1, [x, out[i][1], 0.0])
        out[i][1] = x
    for row in out:
        row[2] = flare_volume(d, row[0], row[1]) / max(1e-9, row[1] - row[0])
    if out:
        out[_fold_of(out, x_drv)][2] = drive_area(d)
        out[-1][2] = max(d.sm, out[-1][2])
        for i in range(1, len(out)):
            out[i][2] = max(out[i][2], out[i - 1][2])      # the staircase only goes up
    return out


def cut_step(folds: list) -> float:
    """The biggest jump in area between two neighbouring folds of a cut.

    A staircase of `n` folds that follows a flare law has to grow by the `n`-th root of the
    whole taper from the throat to the mouth at every step, and `STEP_MAX` is the most that is
    asked of it; a cut that had to be made coarser than that is a horn that stands further
    from the law it was designed as, which is what `warnings` reports.
    """
    out = 1.0
    for (_a, _b, s0), (_c, _d, s1) in zip(folds, folds[1:]):
        out = max(out, max(s1, 1e-12) / max(s0, 1e-12))
    return out


def _plan(design: Design, width: float, folds: list, depth_max: float = DEPTH_MAX,
          height_max: float = HEIGHT_MAX, tight: bool = True) -> dict:
    """The cabinet of `width` millimetres inner width over these folds, or None.

    Every fold is a horizontal slab of air of the full inner width, so its height is its area
    over the width and the folds stack up into a tower of boards; each one ends at the wall it
    runs to, the next one starts there again and the air turns round the end of the shelf (see
    `turn_bend`). The folds all get the same depth and that depth is what is left of the path
    after the turns have taken theirs, so the cabinet is as long as the horn has to be.

    The driver's chamber is at the start of the fold the cone drives and as tall as the driver
    needs, because the cone has to fit in the horn that it drives: the boards step down to the
    height of the fold past the chamber and the chamber's cross-section is what
    `built_design` gives back as `vtc` and `vrc`. The chamber and its driver stand at the end
    of the path where the fold that holds them ends, so the mouth of the last fold comes out
    in the baffle and the closed end of a tapped horn is closed by the baffle too; that is why
    the number of folds has to be even.

    None comes back when this width cannot hold it: the chamber, a fold or the margin round
    the mouth does not fit, or the cabinet grows over `depth_max` or `height_max`. With `tight`
    False the turns and the leg past the chamber are given up too; nothing sane is built from
    such a plan, it is only there so that the message of `CannotFit` can name a size even when
    no cabinet at all would do.
    """
    d = design
    t = float(d.thickness)
    drv = d.driver
    W = float(width)
    n = len(folds)
    if n < 2 or n % 2 or n > FOLDS_MAX:
        return None
    x_drv = _drive_x(d)
    kb = _fold_of(folds, x_drv)
    h = [max(LEG_MIN, a * 1e6 / W) for _x0, _x1, a in folds]
    h_drv = max(h[kb], max(_num(drv.cutout, tr("Cutout")), _num(drv.frame, tr("Frame")))
                + 2.0 * sb.BAFFLE_MARGIN)
    hb = list(h)
    hb[kb] = max(hb[kb], h_drv)
    # the air all round the mouth is cabinet too, so the last fold is taller than its opening
    hb[n - 1] = max(hb[n - 1], h[n - 1] + 2.0 * d.mouth_edge)
    # the height of the air where the path comes a fold in: the driver's chamber is as tall as
    # the driver and the last fold as tall as the mouth with its edge, everywhere else it is
    # the height of the fold itself
    start = [h_drv if j == kb else hb[j] for j in range(n)]

    room = (_num(drv.depth, tr("Depth")) + sb.DRIVER_CLEAR
            + (SERVICE_CLEAR if d.service_panel else 0.0))
    front = 0.4 * _num(drv.depth, tr("Depth")) + _num(drv.xmax, tr("Excursion")) + VTC_CLEAR_MM
    l_front = front if d.horn == "tapped" else max(front, d.vtc * 1e6 / (W * h_drv))
    l_back = max(room, d.vtc * 1e6 / (W * h_drv)) if d.horn == "tapped" \
        else max(room, d.vrc * 1e6 / (W * h_drv))
    l_ch, l_drv = l_back + l_front, l_back

    # the turn is made between the height the air has at the end of one fold and the height it
    # has where the next one begins; a fold ends at the height of its own duct, even the one
    # that starts as a chamber
    turns = [turn_bend(h[j], start[j + 1], t) for j in range(n - 1)]
    gaps = [max(d.turn_gap, want) for _path, want in turns]
    D = (d.length - sum(p for p, _w in turns) + sum(gaps) + l_ch) / n
    H = sum(hb) + t * (n - 1)
    if not DEPTH_MIN <= D <= depth_max or H > height_max:
        return None
    if h_drv + 2.0 * sb.BAFFLE_MARGIN > min(W, H):
        return None
    if tight and (any(g > D - LEG_MIN for g in gaps)
                  or D - l_ch - (gaps[kb] if kb < n - 1 else 0.0) < LEG_MIN):
        return None

    bands, z = [], 0.0
    for j, (x0, x1, area) in enumerate(folds):
        bands.append({"i": j, "x0": x0, "x1": x1, "area": area, "h": h[j], "height": hb[j],
                      "z": z, "front": j % 2 == 0,
                      "gap": gaps[j] if j < n - 1 else 0.0,
                      "turn": turns[j][0] if j < n - 1 else 0.0,
                      "chamber": j == kb})
        z += hb[j] + t
    straight = [max(0.0, D - b["gap"] - (l_ch if b["chamber"] else 0.0)) for b in bands]

    table, bx = [], 0.0
    for j, b in enumerate(bands):
        area = h[j] * W * 1e-6
        table.append((bx, area))
        bx += max(0.0, straight[j])
        table.append((bx, area))
        if b["turn"] > 0.0:
            bx += b["turn"]
            table.append((bx, h[j + 1] * W * 1e-6))
    x_built = sum(straight[j] + bands[j]["turn"] for j in range(kb))

    wood = sum(W * max(0.0, D - b["gap"]) * t for b in bands[:-1])                  # shelves
    wood += W * h_drv * t                                       # the panel the driver is in
    if d.horn != "tapped":
        wood += W * max(0.0, h_drv - h[kb]) * t                   # the step down to the throat
    # what is left of the fold with the chamber above its own duct is closed off by the board
    # at the chamber: it is inside the box, but the horn cannot breathe through it
    dead = W * max(0.0, hb[kb] - h[kb]) * max(
        0.0, D - l_ch - t - (gaps[kb] if kb < n - 1 else 0.0))
    # a reflector is a bevelled board across its corner: the board is wood and the triangle
    # behind it is closed off, so neither is air any more
    reflectors = _reflectors(d, bands, t, D, H)
    behind = 0.0
    for r in reflectors:
        a = r["leg"]
        board = min(t * (a * math.sqrt(2.0) - t), 0.5 * a * a)   # the bevelled section
        wood += W * board
        behind += W * (0.5 * a * a - board)
    dead += behind
    return {"width": W, "depth": D, "height": H, "thickness": t, "folds": folds,
            "reflectors": reflectors, "behind_reflectors": behind * 1e-6,
            "bands": bands, "straight": straight, "gaps": gaps, "table": table,
            "path": bx, "drive_x": x_built, "chamber_band": kb, "chamber_h": h_drv,
            "chamber_len": l_ch, "driver_len": l_drv, "front_room": l_front,
            "mouth_h": h[-1], "step": cut_step(folds),
            "v_front": W * h_drv * l_front * 1e-6,
            "v_back": W * h_drv * l_back * 1e-6,
            "gross": W * D * H * 1e-6, "wood": wood * 1e-6, "dead": dead * 1e-6}


#: the horn cabinets worked out so far: the search over the widths and the number of folds is
#: not cheap and the dialog asks for the same design from several sides at once
_CABINETS: dict = {}


def _cabinet_key(design: Design) -> tuple:
    """What the cabinet depends on: the numbers of the driver and every setting."""
    drv = design.driver
    return ((drv.name, drv.brand, drv.fs, drv.qts, drv.qes, drv.qms, drv.vas, drv.sd,
             drv.xmax, drv.re, drv.le, drv.pe, drv.spl, drv.cutout, drv.frame, drv.depth,
             drv.bolts, drv.bolt_circle, drv.bolt_d, drv.displacement),
            tuple(getattr(design, key) for key in _DESIGN_FIELDS))


def _layout_widths(design: Design) -> list:
    """The inner widths the layout is tried at: the least one that holds the driver and then
    the multiples of `WIDTH_STEP`, up to what the user filled in or `WIDTH_MAX`."""
    w = (max(_num(design.driver.cutout, tr("Cutout")),
             _num(design.driver.frame, tr("Frame"))) + 2.0 * sb.BAFFLE_MARGIN)
    if design.width > 0:
        return [max(w, design.width)]
    top = WIDTH_MAX
    out = [w]
    x = math.ceil(w / WIDTH_STEP) * WIDTH_STEP
    while x <= top:
        if x > w:
            out.append(x)
        x += WIDTH_STEP
    return out


def _search(design: Design, loose: bool = False) -> dict:
    """The nicest plan that fits, or None.

    The folds are cut once for every number of them - what they are does not depend on the
    width - and every width is tried over that cut. What wins is the staircase that comes
    nearest to the law, because that is the horn that was asked for: the number of folds counts
    before the size of the box, and of the cabinets with as many folds as the room allows the
    smallest wins. What the user filled in is a limit: `width` is taken as it is and `depth`
    and `height` are the most the cabinet may be. `loose` gives up the limits of a sane cabinet
    so that the message of `CannotFit` can say how big the box would have to be.
    """
    d = design
    t = float(d.thickness)
    dmax = 1e9 if loose else min(DEPTH_MAX, d.depth or DEPTH_MAX)
    hmax = 1e9 if loose else min(HEIGHT_MAX, d.height or HEIGHT_MAX)
    widths = _layout_widths(d)
    best = None
    for n in range(2, FOLDS_MAX + 1, 2):
        cut = _folds(d, n)
        for width in widths:
            p = _plan(d, width, cut, dmax, hmax, tight=not loose)
            if p is None:
                continue
            key = (-len(cut), round((p["width"] + 2 * t) * (p["depth"] + 2 * t)
                                    * (p["height"] + 2 * t) / 1e6, 1))
            if best is None or key < best[0]:
                best = (key, p)
    return None if best is None else best[1]


def layout(design: Design, width: float = 0.0, folds: int = 0) -> dict:
    """The plan of one fold layout: the plan of `_plan` for a resolved design, an inner width
    and a number of folds.

    `width` of 0 tries the widths from the least one that holds the driver upwards and keeps
    the first that fits. `folds` of 0 asks the taper how many folds it would like and gives way
    to fewer when the cabinet cannot hold them; an explicit number is taken as it is, rounded
    up when it is odd - the last fold has to end at the baffle where the mouth is - and
    `CannotFit` comes back when the cabinet cannot hold that many. `cabinet` is the one that
    searches both, so that the dialog can ask for more.
    """
    d = resolved(design)
    taper = math.log(max(1.0001, d.sm) / max(1e-9, drive_area(d))) / math.log(STEP_MAX)
    want = int(folds) or max(2, int(math.ceil(taper)))
    want = min(FOLDS_MAX, want + (want % 2))     # an odd fold would end away from the baffle
    asked = float(width)
    counts = [want] if int(folds) else list(range(want, 0, -2))
    for n in counts:
        cuts = _folds(d, n)
        for w in _layout_widths(d) if asked <= 0.0 else [asked]:
            p = _plan(d, w, cuts)
            if p is not None:
                p = dict(p)
                p["design"] = d
                return p
    w = asked if asked > 0.0 else WIDTH_MAX
    if asked > 0.0:
        msg = tr("These folds do not fit in a cabinet of {w} mm wide.").format(w=round(w))
    else:
        msg = tr("These folds do not fit in a cabinet up to {w} mm wide.").format(w=round(w))
    raise CannotFit(msg, {"width": w})


def cabinet(design: Design) -> dict:
    """The cabinet of the horn: its size, its folds, its boards and what is left of its air.

    The horn is folded into a tower of horizontal folds of the full inner width (see `_plan`)
    and the search tries the widths from the least one that holds the driver upwards and the
    number of folds from the smallest that keeps the staircase close to the flare law. What
    wins is the finest staircase that fits and, of the boxes with that many folds, the
    smallest: a horn folded tighter is a horn that is nearer to the law it was designed as,
    and only when the folds are settled does the size of the box count. What the user filled
    in is a limit: `width` is taken as it is and `depth` and `height` are the most the cabinet
    may be. When nothing fits, `CannotFit` says how big it would have to be; a horn is never
    quietly built shorter than it has to be.

    The `air` of the answer is what the physics asked for and what the box really holds:
    `gross` is the inside of the cabinet, `wood` the shelves and the panels inside it, `dead`
    the room above the duct in the fold with the driver, which is closed off and breathes with
    nothing, `driver` the basket and magnet that stand in the way and `net` what is left for
    the horn and its chambers - a little more than the integral of S dx of the flare, because
    the room of the turns and of the driver is air too. The answer is remembered for the driver
    and the settings it came from.
    """
    key = _cabinet_key(design)
    got = _CABINETS.get(key)
    if got is not None:
        return got
    d = resolved(design)
    t = float(d.thickness)
    plan = _search(d)
    if plan is None:
        want = _search(d, loose=True)
        if want is None:
            raise CannotFit(tr("These folds do not fit in a cabinet at all: the horn is too "
                               "long for the room the folds leave. Make the horn shorter, the "
                               "throat bigger or the driver smaller."))
        outer = boxgen.box_size(want["width"], want["depth"], want["height"], t, inner=True,
                                lid="closed")
        raise CannotFit(tr("This horn does not fit in a cabinet: it needs at least "
                           "{w} x {d} x {h} mm.").format(w=round(outer[0]), d=round(outer[1]),
                                                         h=round(outer[2])),
                        {"width": outer[0], "depth": outer[1], "height": outer[2]})
    drv = sb.driver_displacement(d.driver) * max(1, int(d.count))
    gross, wood, dead = plan["gross"], plan["wood"], plan["dead"]
    air = {"target": rules(d)["air"] + d.vtc + d.vrc, "gross": gross, "wood": wood,
           "dead": dead, "driver": drv, "net": max(0.0, gross - wood - dead - drv),
           "reflectors": float(plan.get("behind_reflectors", 0.0))}
    out = {"design": d, "plan": plan, "thickness": t, "folds": len(plan["bands"]),
           "inner": (plan["width"], plan["depth"], plan["height"]),
           "outer": boxgen.box_size(plan["width"], plan["depth"], plan["height"], t,
                                    inner=True, lid="closed"),
           "path": plan["path"], "air": air}
    if len(_CABINETS) > 64:
        _CABINETS.clear()
    _CABINETS[key] = out
    return out


def air_volume(design: Design) -> dict:
    """The litres of the folded cabinet: `target`, `gross`, `wood`, `dead`, `driver`, `net`.

    The physics works on the path and its chambers, the saw works on the boards, and this is
    where the two meet: `net` is what is left of the inside once the shelves, the panels, the
    closed-off room and the basket have taken their room, and `target` what the rules and the
    alignment asked for. The difference is the air of the turn plenums and of the driver's
    chamber, which the rules do not count and the horn does breathe through.
    """
    return dict(cabinet(design)["air"])


def built_design(design: Design) -> Design:
    """The horn as the cabinet really is: the staircase of the folds in place of the law.

    The duct becomes a `manual` table of what the boards made - the folds, their constant area
    and the half circle of every turn - and the chambers become the volumes between the
    boards, which is bigger than the litre or two the rules asked for because the cone and its
    magnet have to fit inside the horn. The curves of the dialog are plotted on this, so what
    the user sees is the cabinet he builds; `warnings` reports what the staircase and the
    chambers cost.
    """
    cab = cabinet(design)
    p, d = cab["plan"], cab["design"]
    table = []
    for x, s in p["table"]:
        if table and abs(x - table[-1][0]) < 1e-6:
            table[-1] = (x, float(s))
        else:
            table.append((float(x), float(s)))
    total = max(1.0, float(p["path"]))
    out = d.with_(flare="manual", table=tuple(table), length=total,
                  st=table[0][1], sm=max(table[-1][1], 1.2 * table[0][1]),
                  vtc=(p["v_back"] if d.horn == "tapped" else p["v_front"]),
                  vrc=(0.0 if d.horn == "tapped"
                       else max(0.0, p["v_back"] - sb.driver_displacement(d.driver))))
    if d.horn == "tapped":
        out.tap = min(TAP_MAX, max(1e-3, float(p["drive_x"]) / total))
    return out


def horn_section(design: Design) -> dict:
    """The cabinet cut open along the folds, in millimetres, for the side view.

    The plane of the section is the middle of the width, so the coordinates are
    (depth, height) of the inside: 0, 0 is the corner where the baffle meets the bottom.
    `air` is a loop per fold - the fold of the driver comes out twice as high as the others
    for the length of the chamber - and `wood` a loop per board that is seen from the side,
    the shelves with their gap at the end of the fold and the panels that hold the driver.
    `mouth` and `driver` give the place of the opening in the baffle and of the cone in the
    same coordinates. The mouth is as wide as the cabinet, so in this section it is the segment
    on the line of the baffle from `v0` to `v1` and not a rectangle.
    """
    cab = cabinet(design)
    p, t = cab["plan"], cab["thickness"]
    _W, D, H = cab["inner"]
    k = p["chamber_band"]
    band = p["bands"][k]

    def along(b, s):
        return _along(b, D, s)

    def rect(u0, v0, u1, v1):
        return np.array([[u0, v0], [u1, v0], [u1, v1], [u0, v1]], dtype=float)

    air, wood = [], []
    for b in p["bands"]:
        if b["chamber"]:
            a0, a1 = sorted((along(b, 0.0), along(b, p["chamber_len"])))
            b0, b1 = sorted((along(b, p["chamber_len"]), along(b, D)))
            air.append(rect(a0, b["z"], a1, b["z"] + p["chamber_h"]))
            air.append(rect(b0, b["z"], b1, b["z"] + b["h"]))
            top = b["z"] + b["h"]
        else:
            air.append(rect(0.0, b["z"], D, b["z"] + b["height"]))
            top = b["z"] + b["height"]
        if b["i"] == len(p["bands"]) - 1:
            continue
        nxt = p["bands"][b["i"] + 1]                     # the room round the end of the shelf
        g0, g1 = sorted((along(b, D - b["gap"]), along(b, D)))
        air.append(rect(g0, top, g1, nxt["z"]))
        if b["chamber"]:
            s0, s1 = sorted((along(b, 0.0), along(b, p["chamber_len"])))
            wood.append(rect(s0, b["z"] + p["chamber_h"], s1, b["z"] + p["chamber_h"] + t))
            s0, s1 = sorted((along(b, p["chamber_len"]), along(b, D - b["gap"])))
            wood.append(rect(s0, b["z"] + b["h"], s1, b["z"] + b["h"] + t))
        else:
            s0, s1 = sorted((along(b, 0.0), along(b, D - b["gap"])))
            wood.append(rect(s0, b["z"] + b["height"], s1, b["z"] + b["height"] + t))
    for r in p.get("reflectors", []):
        (f0, f1), (b0, b1) = reflector_faces(r, t)
        wood.append(np.array([f0, f1, b1, b0], dtype=float))
    u0, u1 = _board(band, D, p["driver_len"], t)
    wood.append(rect(u0, band["z"], u1, band["z"] + p["chamber_h"]))
    if cab["design"].horn != "tapped":
        u0, u1 = _board(band, D, p["chamber_len"], t)
        wood.append(rect(u0, band["z"] + band["h"], u1, band["z"] + p["chamber_h"]))
    mouth = p["bands"][-1]
    v0 = float(mouth["z"] + 0.5 * (mouth["height"] - mouth["h"]))
    return {"width": _W, "depth": D, "height": H, "thickness": t, "air": air, "wood": wood,
            "mouth": {"u": 0.0, "v0": v0, "v1": v0 + float(mouth["h"]),
                      "h": float(mouth["h"])},
            "driver": {"u": float(0.5 * sum(_board(band, D, p["driver_len"], t))),
                       "v": float(band["z"] + 0.5 * p["chamber_h"]),
                       "dia": _num(cab["design"].driver.cutout, tr("Cutout"))}}


def _panel(name: str, wide: float, high: float, x_col, y_col, z_col, off,
           t: float) -> boxgen.Panel:
    """A plain rectangular board of `t` millimetres, standing where the matrix puts it.

    The same shape `speaker_box` builds its panels with: the columns of the matrix are the
    local u, the local v and the direction the board is extruded in, so the drawing and
    `cabinet_manifolds` here understand it without more.
    """
    pts = np.array([[0.0, 0.0], [wide, 0.0], [wide, high], [0.0, high]], dtype=float)
    M = np.eye(4, dtype=float)
    M[:3, :3] = np.column_stack([np.asarray(c, dtype=float)
                                 for c in (x_col, y_col, z_col)])
    M[:3, 3] = np.asarray(off, dtype=float)
    return boxgen.Panel(name, VPath(np.ascontiguousarray(pts), True, filled=True), M, t, {})


def _slab(band: dict, depth: float, s: float, t: float) -> float:
    """mm, the y of the near side of a board of `t` millimetres at `s` along `band`.

    A board has its thickness in the direction the air goes on, so it hangs on the far side
    of its place in a fold that runs away from the baffle and on the near side of one that
    runs back to it - the same difference `_board` makes in the section.
    """
    u = _along(band, depth, s)
    return u if band["front"] else u - t


def inner_panels(design: Design, cab: dict = None) -> list:
    """The boards inside the cabinet as `boxgen.Panel` objects: the shelf over every fold,
    the panel the driver stands in and, in a front horn, the step down to the throat.

    Everything stands in the frame of the cabinet, in millimetres from its inside: x over the
    width, y from the inside of the front wall and z upwards from the inside of the bottom.
    A shelf runs the full inner width and stops `gap` millimetres short of the wall the fold
    turns round, so the fold that starts at the front carries its shelf from the front on and
    the next one from the back. The driver panel closes the room behind the cone; in a front
    horn the step is what makes the throat out of the height of that room, and in a tapped
    horn the cone fires straight into the fold, so there is no step to cut.
    """
    cab = cab if cab is not None else cabinet(design)
    p, t = cab["plan"], cab["thickness"]
    W, D, _H = cab["inner"]
    band = p["bands"][p["chamber_band"]]
    out = []
    for b in p["bands"][:-1]:
        y0 = t + (0.0 if b["front"] else b["gap"])
        out.append(_panel(tr("Shelf {n}").format(n=b["i"] + 1), W, max(0.0, D - b["gap"]),
                          boxgen.X, boxgen.Y, boxgen.Z, (t, y0, t + b["z"] + b["height"]), t))
    out.append(_panel(tr("Driver panel"), W, p["chamber_h"], boxgen.X, boxgen.Z, boxgen.Y,
                      (t, t + _slab(band, D, p["driver_len"], t), t + band["z"]), t))
    for k, r in enumerate(p.get("reflectors", [])):
        (f0, f1), _rear = reflector_faces(r, t)
        # a board is a rectangle: the one that stands for the bevelled board is its narrow
        # back, a board wide, set where its back edges touch the wall and the floor
        f0, f1 = np.asarray(f0, dtype=float), np.asarray(f1, dtype=float)
        corner = np.array([float(r["y"]), float(r["z"])])
        along = (f1 - f0) / max(1e-9, float(np.linalg.norm(f1 - f0)))
        mid = 0.5 * (f0 + f1)
        into = (corner - mid) / max(1e-9, float(np.linalg.norm(corner - mid)))
        start = f0 + t * along
        wide = float(np.linalg.norm(f1 - f0)) - 2.0 * t
        out.append(_panel(reflector_name(k), W, wide, boxgen.X,
                          (0.0, along[0], along[1]), (0.0, into[0], into[1]),
                          (t, t + start[0], t + start[1]), t))
    step = float(p["chamber_h"]) - float(band["h"])
    if cab["design"].horn != "tapped" and step > 0.0:
        out.append(_panel(tr("Throat step"), W, step, boxgen.X, boxgen.Z, boxgen.Y,
                          (t, t + _slab(band, D, p["chamber_len"], t),
                           t + band["z"] + band["h"]), t))
    return out


def panel_holes(design: Design, cab: dict = None) -> dict:
    """What is cut in every board of the horn, in the plane of that board, with a note.

    The driver is not in the front wall: it stands in the panel that closes its chamber, so
    that the cone fires into the fold and the room behind it is the back chamber of the
    alignment. The mouth is the one hole in the front wall and it is as wide as the cabinet,
    because a fold is - like the mouth of a slot port it may touch the edges of that panel
    but may not hang over them. The terminal plate goes in the back wall, out of the way of
    the folds. Everything else stays `BAFFLE_MARGIN` inside the flat part of its board, so no
    hole cuts into a joint; `fits` says whether it really does and `warnings` reports the
    boards that do not.
    """
    cab = cab if cab is not None else cabinet(design)
    d, p = cab["design"], cab["plan"]
    W, _D, H = cab["inner"]
    band = p["bands"][p["chamber_band"]]
    out = {key: {"loops": [], "note": "", "fits": True} for key in sb.PANELS}

    def entry(key):
        return out.setdefault(str(key), {"loops": [], "note": "", "fits": True})

    n = max(1, int(d.count))
    high = float(p["chamber_h"])
    seat = _num(d.driver.cutout, tr("Cutout")) + sb.CUT_CLEAR
    holes = entry(tr("Driver panel"))
    for i in range(n):
        cx, cy = W * (i + 0.5) / n, 0.5 * high
        holes["loops"].append(sb._circle(cx, cy, max(1.0, seat)))
        bc = _num(d.driver.bolt_circle, tr("Bolt circle"))
        nb = max(0, int(d.driver.bolts))
        if bc > 0.0 and nb > 0:
            bolt = _num(d.driver.bolt_d, tr("Bolt")) + sb.BOLT_CLEAR
            for j in range(nb):
                a = 2.0 * math.pi * (j + 0.5) / nb
                holes["loops"].append(
                    sb._circle(cx + 0.5 * bc * math.cos(a), cy + 0.5 * bc * math.sin(a),
                               max(1.0, bolt)))
    holes["note"] = tr("driver seat Ø {d} mm").format(d=round(seat))
    # seats beside each other may not overlap either, and _fits cannot see that
    if seat > (W - 2.0 * sb.BAFFLE_MARGIN) / n or not sb._fits(
            holes["loops"], sb.BAFFLE_MARGIN, sb.BAFFLE_MARGIN,
            W - sb.BAFFLE_MARGIN, high - sb.BAFFLE_MARGIN):
        holes["fits"] = False
    mouth = p["bands"][-1]
    v0 = float(mouth["z"] + 0.5 * (mouth["height"] - mouth["h"]))
    front = entry("front")
    front["loops"].append(sb._rect_loop(0.5 * W, v0 + 0.5 * float(mouth["h"]), W,
                                        float(mouth["h"])))
    front["note"] = tr("mouth {w} x {h} mm").format(w=round(W), h=round(mouth["h"]))
    if not sb._fits(front["loops"], 0.0, 0.0, W, H):
        front["fits"] = False
    plate = _num(d.terminal, tr("Terminal plate"))
    if plate > 0.0:
        back = entry("back")
        back["loops"].append(sb._rect_loop(0.5 * W, 0.25 * H, plate, plate))
        back["note"] = tr("terminal plate {s} mm").format(s=round(plate))
        if not sb._fits(back["loops"], sb.BAFFLE_MARGIN, sb.BAFFLE_MARGIN,
                        W - sb.BAFFLE_MARGIN, H - sb.BAFFLE_MARGIN):
            back["fits"] = False
    for b in p["bands"][:-1]:
        if b["gap"] > 0.0:
            entry(tr("Shelf {n}").format(n=b["i"] + 1))["note"] = tr(
                "gap {g} mm at the end").format(g=round(b["gap"]))
    for k, r in enumerate(p.get("reflectors", [])):
        entry(reflector_name(k))["note"] = tr(
            "rip {w} mm wide, then bevel both long edges at 45 degrees; it lies in a corner "
            "of a turn").format(w=round(float(r["leg"]) * math.sqrt(2.0)))
    return out


def design_panels(design: Design) -> list:
    """The boards of the horn cabinet, with the holes that are cut in them.

    With `joints` "butt" the box is six rectangles that are glued and screwed together (see
    `speaker_box.butt_panels`); with "fingers" it is `boxgen.box_panels` with a fixed lid. A
    Panel of boxgen carries one outline and no holes, so the holes of the speaker go next to
    it: every item is `{"panel": the Panel, "holes": the loops in its plane, "name", "label",
    "note", "fits"}` - the same shape `speaker_box` gives, so the cut list, the drawing and
    the 3D model work on both. The six walls come first, in the order of `speaker_box.PANELS`,
    and then the boards of `inner_panels`, which are not walls and are named after what they
    are.
    """
    cab = cabinet(design)
    W, D, H = cab["inner"]
    t = cab["thickness"]
    holes = panel_holes(design, cab)
    if cab["design"].joints == "fingers":
        walls = boxgen.box_panels(W, D, H, t, lid="closed")
    else:
        walls = sb.butt_panels(W, D, H, t)
    items = []
    for key, panel in zip(sb.PANELS, walls):
        got = holes[key]
        items.append({"panel": panel, "holes": got["loops"], "name": key,
                      "label": str(boxgen.PANEL_LABELS[key]), "note": got["note"],
                      "fits": got["fits"]})
    for panel in inner_panels(cab["design"], cab):
        got = holes.get(str(panel.name), {"loops": [], "note": "", "fits": True})
        items.append({"panel": panel, "holes": got["loops"], "name": str(panel.name),
                      "label": str(panel.name), "note": got["note"], "fits": got["fits"]})
    return items


def cut_list(design: Design) -> list:
    """The rows for the saw: the name of the board, the size over its edges, the thickness,
    how many there are and what is cut in it."""
    rows = []
    for it in design_panels(design):
        pts = np.asarray(it["panel"].points, dtype=float)
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        rows.append({"name": it["label"], "width": math.ceil(float(hi[0] - lo[0])),
                     "height": math.ceil(float(hi[1] - lo[1])),
                     "thickness": it["panel"].thickness, "qty": 1, "note": it["note"]})
    return rows


def cut_list_text(design: Design) -> str:
    """The cut list as text: a header and one line per board, in columns."""
    rows = cut_list(design)
    head = (tr("Panel"), tr("Width"), tr("Height"), tr("Thickness"), tr("Note"))
    body = [(r["name"], f'{r["width"]:g}', f'{r["height"]:g}', f'{r["thickness"]:g}',
             r["note"]) for r in rows]
    table = [head] + body
    wide = [max(len(str(row[i])) for row in table) for i in range(len(head))]
    return "\n".join("  ".join(str(row[i]).ljust(wide[i]) for i in range(len(head))).rstrip()
                     for row in table)


def cabinet_drawing(design: Design, layer: str = None, label_layer: str = None,
                    labels: bool = True, gap: float = 2.0) -> Drawing:
    """The boards on a drawing, each with its holes, so one can be cut out of the sheet.

    Like `speaker_box.cabinet_drawing`: every hole is added on the same cut layer and with
    the same source number as the outline of its board, so arranging or moving a board takes
    its holes along. The holes are not filled, so the laser cuts them as separate closed
    contours.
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
    """The boards as volumes for the 3D model, every hole cut clean through.

    The outline runs counter clockwise and the holes clockwise, so the fill rule NonZero of
    the cross section leaves the holes out. The shelves and the boards inside the cabinet are
    modelled too: in the 3D view they are the difference between a horn and a plain box.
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

def model_sensitivity(design: Design) -> float:
    """dB SPL 1 W / 1 m of the horn as it is built, in the middle of its passband.

    Not the curve of the flare law but the curve of the staircase of folds, which is what
    really plays. This is in the half space of a cabinet on the floor; a datasheet usually
    quotes free field and sometimes 2.83 V instead of 1 W, which together is a few decibels.
    `warnings` only reports a gross difference. The distance of the design plays no part: a
    datasheet quotes one metre, so the curve is always taken at one metre.
    """
    return float(bandwidth(built_design(design).with_(distance=sb.R_MIC))["plateau"])


def min_impedance(design: Design) -> float:
    """ohm, the lowest |Z| of the horn over the range of the model."""
    d = built_design(design)
    r = response(d.driver, d)
    return float(np.min(np.abs(r["impedance"])))


def warnings(design: Design) -> list:
    """What is wrong with this horn in this cabinet, as sentences for the dialog."""
    cab = cabinet(design)
    d, p, air = cab["design"], cab["plan"], cab["air"]
    out = [holes_note(design.driver)] if holes_note(design.driver) else []
    bad = [it["label"] for it in design_panels(design) if not it["fits"]]
    if bad:
        out.append(tr("The holes of {panels} do not fit with {m} mm of margin: this cabinet "
                      "is too small for this driver.").format(
                          panels=", ".join(bad), m=sb.BAFFLE_MARGIN))
    if p["step"] > STEP_WARN:
        out.append(tr("The staircase of {n} folds grows by {step} times per fold instead of "
                      "the {max} the flare asks for: the cabinet cannot hold more folds, so "
                      "the horn will not follow its curve as closely.").format(
                          n=cab["folds"], step=round(p["step"], 2), max=STEP_MAX))
    # the triangles behind the reflectors are closed off on purpose: only the air above the
    # duct of the driver's fold is worth a word
    above = air["dead"] - air.get("reflectors", 0.0)
    if above > max(1.0, 0.05 * air["gross"]):
        out.append(tr("{v} litre of the cabinet are closed off above the duct of the fold "
                      "with the driver and breathe with nothing.").format(
                          v=round(above, 1)))
    if air["net"] < air["target"] - 0.5:
        out.append(tr("The cabinet holds {net} litre, not the {want} litre of the horn and "
                      "its chambers, so it will not come as low as the curve says.").format(
                          net=round(air["net"], 1), want=round(air["target"], 1)))
    if d.horn == "tapped" and p["drive_x"] < LEG_MIN:
        out.append(tr("The room of the driver takes the whole fold it stands in, so almost "
                      "nothing of the path is left closed: a tapped horn needs a closed end "
                      "of its own, so make the horn longer or the chamber smaller."))
    band = bandwidth(built_design(d))
    aim = fc_aim(d)
    if band["f3"] > FC_TOL * aim and droop_at(d, band) > CORNER_DROP:
        out.append(tr("This horn stops at {f3} Hz instead of the {fc} Hz it was made for: "
                      "{by} holds the low end here, and the lowest corner this driver can "
                      "reach in a horn is {aim} Hz.").format(
                          f3=round(band["f3"], 1), fc=round(d.fc, 1), aim=round(aim, 1),
                          by=low_end_by(d, band)[1]))
    if d.driver.spl > 0.0:
        got = float(band["plateau"])
        if abs(got - d.driver.spl) > sb.SENS_TOL:
            out.append(tr("The datasheet says {want} dB but the Thiele-Small data of this "
                          "driver give {got} dB for this horn; the curve is computed on the "
                          "model.").format(want=round(d.driver.spl, 1), got=round(got, 1)))
    return out


#: the part of a tapped horn's path, from its closed end, that is lined: damping there costs the
#: fundamental about a decibel and takes several off the odd harmonics of the pipe (builders'
#: measurements in the tapped horn threads; Hornresp and AkAbak show the same)
LINE_PART = 1.0 / 3.0
#: mm, the felt or foam that lines it
LINE_MM = 12.0


def damping(design: Design, cab: dict = None) -> dict:
    """What damps this horn and how much of it: a tapped horn lines the first third of its path
    from the closed end, a front horn fills the chamber behind the cone loosely; the horn
    itself is left bare."""
    cab = cab if cab is not None else cabinet(design)
    d, p = cab["design"], cab["plan"]
    W = float(cab["inner"][0]) * 1e-3
    if d.horn == "tapped":
        run = LINE_PART * float(p["path"]) * 1e-3
        area = 2.0 * W * run                       # the floor and the ceiling of that run
        return {"kind": "line", "area": area, "litres": 0.0,
                "text": tr("line the first third of the path from the closed end, floor and "
                           "ceiling, with {mm} mm of felt: {a} m2").format(
                               mm=round(LINE_MM), a=f"{area:.2f}")}
    fill = 0.5 * float(p["v_back"])
    return {"kind": "fill", "area": 0.0, "litres": fill,
            "text": tr("fill the chamber behind the cone loosely, about {v} litre; leave the "
                       "horn bare").format(v=round(fill))}


def summary(design: Design) -> list:
    """The design as rows for the dialog: (name, value), both ready to show."""
    cab = cabinet(design)
    d, air = cab["design"], cab["air"]
    built = built_design(design)
    band = bandwidth(built)
    ideal = _mouth_ideal(d.fc, float(SPACES.get(d.space, SPACES["half"])["load"]))
    rows = [(tr("Driver"), f"{d.driver.brand} {d.driver.name}".strip() or tr("unknown")),
            (tr("Drivers"), str(d.count)),
            (tr("Horn"), str(HORN_LABELS.get(d.horn, d.horn))),
            (tr("Flare"), str(FLARE_LABELS.get(d.flare, d.flare))),
            (tr("Throat"), tr("{a} cm2").format(a=round(built.st * 1e4, 1))),
            (tr("Mouth"), tr("{a} cm2").format(a=round(built.sm * 1e4, 1))),
            (tr("Mouth of the matched one"), f"{round(100.0 * d.sm / ideal)} %"),
            (tr("Length"), tr("{v} mm").format(v=round(d.length))),
            (tr("Folds"), str(cab["folds"])),
            (tr("Cabinet size"), ("{0:g} x {1:g} x {2:g} mm").format(
                *[round(v) for v in cab["outer"]])),
            (tr("Net volume"), tr("{v} litre").format(v=round(air["net"], 1))),
            (tr("Horn and chambers"), tr("{v} litre").format(v=round(air["target"], 1))),
            (tr("Low end -3 dB"), tr("{f} Hz").format(f=round(band["f3"], 1))),
            (tr("Low end -10 dB"), tr("{f} Hz").format(f=round(band["f10"], 1))),
            (tr("Low end set by"), low_end_by(d, band)[1]),
            (tr("Sensitivity"), tr("{v} dB SPL 1 W / 1 m").format(
                v=round(model_sensitivity(d), 1))),
            (tr("Impedance"), tr("{v} ohm minimum").format(
                v=round(min_impedance(d), 1)))]
    rows.append((tr("Damping"), damping(design, cab)["text"]))
    if d.horn == "tapped":
        rows.insert(4, (tr("Tap"), f"{round(100.0 * float(built.tap))} %"))
    return rows
