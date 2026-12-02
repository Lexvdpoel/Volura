"""DSP blocks for loudspeaker cabinets: analog prototypes and digital biquads.

No Qt in here on purpose: the model code and the dialog both use this module.
The analog prototypes and the biquad coefficients follow the RBJ Audio EQ
Cookbook and the Linkwitz transform as published on linkwitzlab.com.
"""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np

# Kinds of block a chain can be built from; the ones not listed here yet have
# no analog response and no biquad.
BLOCK_KINDS = ("peq", "gain", "highpass", "lowpass", "highshelf", "lowshelf",
               "notch", "allpass", "lt", "delay", "polarity")

#: the families a high- or low-pass block comes in: Butterworth, Linkwitz-Riley
#: and Bessel, or one 2nd order section with the Q you fill in
FILTER_TYPES = ("butter", "lr", "bessel", "q")
#: the orders on offer: 6 dB/octave up to 48 dB/octave
FILTER_ORDERS = (1, 2, 4, 6, 8)


#: the Q a block takes when the chain does not name one; FLAT_Q is the
#: maximally flat 2nd order Q, used by the shelves and by the target of a
#: Linkwitz transform
PEQ_Q, FLAT_Q = 1.0, 0.707


def _hz(block: dict) -> float:
    """The centre frequency of a block, or a clear error when it is missing."""
    f0 = float(block.get("f", 0.0))
    if f0 <= 0.0:
        raise ValueError("this block needs a frequency above zero")
    return f0


def _q(block: dict, default: float) -> float:
    """The Q of a block, kept away from zero where a flat response is meant."""
    return float(block.get("q", default)) or default


def _a(block: dict) -> float:
    """RBJ's `A`: the square root of the linear gain at the end that is boosted."""
    return 10.0 ** (float(block.get("gain", 0.0)) / 40.0)


def _at(f0: float, w: np.ndarray, num: tuple, den: tuple) -> np.ndarray:
    """The analog response of a 2nd order block, in the variable `s / w0`."""
    s = 1j * w / (2.0 * math.pi * f0)
    return ((num[0] * s * s + num[1] * s + num[2])
            / (den[0] * s * s + den[1] * s + den[2]))


def _peq_form(block: dict) -> tuple:
    """Peaking EQ, the RBJ cookbook prototype: gain dB up at w0, Q wide.

    RBJ's A = 10**(dB/40), and he writes the damping terms as A/Q above and
    1/(A Q) below on purpose: that is what makes the peak A**2 above unity at w0,
    and what makes a boost of N dB followed by a cut of N dB with the same Q and
    f0 come out as exactly a wire.
    """
    q, a = _q(block, PEQ_Q), _a(block)
    return (1.0, a / q, 1.0), (1.0, 1.0 / (a * q), 1.0), _hz(block)


def _notch_form(block: dict) -> tuple:
    """Notch: the zeroes sit on the axis at w0, so the block is silent there."""
    q = _q(block, PEQ_Q)
    return (1.0, 0.0, 1.0), (1.0, 1.0 / q, 1.0), _hz(block)


def _allpass_form(block: dict) -> tuple:
    """All-pass: the zeroes mirror the poles, so only the phase is moved.

    The default Q is the flat one, which is what makes the delay it adds as even
    as an all-pass can make it.
    """
    q = _q(block, FLAT_Q)
    return (1.0, -1.0 / q, 1.0), (1.0, 1.0 / q, 1.0), _hz(block)


def _shelf_form(block: dict, high: bool) -> tuple:
    """High- or low shelf, the cookbook's prototype with its Q.

    The damping term is `sqrt(A) / Q` on both halves and the constant terms carry
    A, which is what keeps the boosted end at A**2 above unity and the other end
    at unity; the shelf turns around `f`, where it sits at half the gain.
    """
    a, q = _a(block), _q(block, FLAT_Q)
    if high:
        return (a * a, a * math.sqrt(a) / q, a), (1.0, math.sqrt(a) / q, a), _hz(block)
    return (a, a * math.sqrt(a) / q, a * a), (a, math.sqrt(a) / q, 1.0), _hz(block)


def _lowshelf_form(block: dict) -> tuple:
    return _shelf_form(block, False)


def _highshelf_form(block: dict) -> tuple:
    return _shelf_form(block, True)


def _lt_form(block: dict) -> tuple:
    """The Linkwitz transform as one section: the box poles up top, the target below.

    A sealed box is a 2nd order high-pass at `f0` with Q `q0`; dividing that out
    and putting the pair `f`, `q` in its place moves the box to that alignment.
    This is the transform of the Linkwitz x-filters page, the one the miniDSP app
    note follows: f(0), Q(0) for the box as it is, f(p), Q(p) for the target.
    Both halves are written in `s / wp`, which keeps the section realisable.
    """
    f0 = float(block.get("f0", 0.0))
    if f0 <= 0.0:
        raise ValueError("the Linkwitz transform needs the box frequency f0")
    q0 = float(block.get("q0", FLAT_Q)) or FLAT_Q
    r = f0 / _hz(block)
    return (1.0, r / q0, r * r), (1.0, 1.0 / _q(block, FLAT_Q), 1.0), _hz(block)


#: the blocks that are one 2nd order section: kind -> coefficients and centre frequency
FORMS = {"peq": _peq_form, "notch": _notch_form, "allpass": _allpass_form,
         "lowshelf": _lowshelf_form, "highshelf": _highshelf_form, "lt": _lt_form}


def _delay(block: dict, w: np.ndarray) -> np.ndarray:
    """A delay in milliseconds: the amplitude is untouched, the phase trails."""
    return np.exp(-1j * w * (float(block.get("ms", 0.0)) / 1000.0))


def _polarity(block: dict, w: np.ndarray) -> np.ndarray:
    """Swapping the two wires of the driver: a flat 180 degrees."""
    return -np.ones(w.shape, dtype=complex)


def _pairs(poles: np.ndarray) -> list:
    """The pole pairs of a prototype as `(radius, q)` sections; a real pole is `(radius, None)`.

    A pair `p`, `conj(p)` is the section `s^2 - 2 Re(p) s + |p|^2`, and the middle
    term of that is `w0 / q`, which is what fixes the Q of the section.
    """
    out, used = [], []
    for p in poles:
        if any(abs(p - u) < 1e-9 for u in used):
            continue
        used.append(p)
        if abs(p.imag) < 1e-9:
            out.append((abs(p), None))
            continue
        used.append(complex(p.real, -p.imag))
        out.append((abs(p), -abs(p) / (2.0 * p.real)))
    return out


def _butter_poles(order: int) -> np.ndarray:
    """The poles of a normalised Butterworth low-pass, as in `speaker_box._butter`."""
    k = np.arange(order)
    return np.exp(1j * np.pi * (2.0 * k + order + 1.0) / (2.0 * order))


def _bessel_poles(order: int) -> np.ndarray:
    """The poles of a normalised Bessel low-pass: the roots of its polynomial.

    The polynomial sums `(2n-k)! / ((n-k)! k! 2^(n-k)) s^k`; its roots come out
    normalised to a delay of one second, not to the -3 dB point, so they are
    scaled afterwards.
    """
    coeffs = [math.factorial(2 * order - k) / (math.factorial(order - k)
              * math.factorial(k) * 2.0 ** (order - k)) for k in range(order + 1)]
    return np.roots(coeffs[::-1])


def _sections(block: dict) -> list:
    """The sections of a normalised low-pass prototype: one rad/s at the cutoff."""
    kind = str(block.get("type", "butter"))
    if kind not in FILTER_TYPES:
        raise ValueError(f"unknown filter type: {kind}")
    order = int(block.get("order", 2))
    if order not in FILTER_ORDERS:
        raise ValueError(f"unsupported filter order: {order}")
    if kind == "q":
        if order != 1:
            return [(1.0, float(block.get("q", 0.707)) or 0.707)]
        return [(1.0, None)]
    if kind == "butter":
        return _pairs(_butter_poles(order))
    if kind == "lr":
        if order % 2:
            raise ValueError("a Linkwitz-Riley filter needs an even order")
        # LR of order 2n is Butterworth of order n twice over, which is why an LR
        # filter is 6 dB down at its crossover instead of 3 dB.
        return _pairs(_butter_poles(order // 2)) * 2
    sections = _pairs(_bessel_poles(order))
    return _flat_to(sections)


def _of(sections: list, high: bool, s) -> np.ndarray:
    """The response of the sections at complex `s`, kept at unity gain where they pass."""
    out = np.ones(np.shape(s), dtype=complex)
    for r, q in sections:
        if q is None:
            out = out * (s / (s + r) if high else r / (s + r))
            continue
        den = s * s + (r / q) * s + r * r
        out = out * (s * s / den if high else r * r / den)
    return out


def _flat_to(sections: list) -> list:
    """Scale the radii of the sections of a low-pass so that they are -3 dB at one rad/s."""
    lo, hi = 0.1, 10.0
    for _ in range(80):
        mid = math.sqrt(lo * hi)
        if abs(_of(sections, False, np.array([1j * mid]))[0]) > math.sqrt(0.5):
            lo = mid
        else:
            hi = mid
    at = math.sqrt(lo * hi)
    return [(r / at, q) for r, q in sections]


def _low_high(block: dict, w: np.ndarray, high: bool) -> np.ndarray:
    """A high- or low-pass of `order` and `type` at `f`: the prototype scaled to `w0`.

    The high-pass is the low-pass with `1 / s` for `s` around one rad/s, which
    mirrors the sections and keeps their Q; afterwards everything is scaled to
    the cutoff.
    """
    sections = _sections(block)
    if high:
        sections = [(1.0 / r, q) for r, q in sections]
    return _of(sections, high, 1j * w / (2.0 * math.pi * _hz(block)))


def response(block: dict, freqs: Iterable[float]) -> np.ndarray:
    """Complex analog response of one DSP block at freqs (Hz)."""
    kind = str(block.get("kind", ""))
    if kind not in BLOCK_KINDS:
        raise ValueError(f"unknown DSP block kind: {kind}")
    w = 2.0 * np.pi * np.asarray(freqs, dtype=float)
    if kind in FORMS:
        num, den, f0 = FORMS[kind](block)
        return _at(f0, w, num, den)
    if kind == "delay":
        return _delay(block, w)
    if kind == "polarity":
        return _polarity(block, w)
    if kind in ("highpass", "lowpass"):
        return _low_high(block, w, kind == "highpass")
    return np.full(w.shape, 10.0 ** (float(block.get("gain", 0.0)) / 20.0))


def responses(chain: Iterable[dict], freqs: Iterable[float]) -> np.ndarray:
    """Complex analog response of a whole chain: the blocks multiplied together."""
    out = np.ones(np.asarray(freqs, dtype=float).shape, dtype=complex)
    for block in chain:
        out = out * response(block, freqs)
    return out


def usable(block) -> bool:
    """whether this dict is a block that can be worked out at all.

    A chain the program wrote always passes; a dict from a project file of someone else can
    miss its frequency or carry a word where a number belongs, and a curve of a cabinet may
    not fall over on that.
    """
    if not isinstance(block, dict) or block.get("kind") not in BLOCK_KINDS:
        return False
    try:
        h = response(block, (100.0,))
    except (TypeError, ValueError, OverflowError):
        return False
    return bool(np.all(np.isfinite(h)))


#: the sample rates biquads are made for; 48 kHz is what miniDSP hardware runs at
DEFAULT_FS, SAMPLE_RATES = 48000.0, (44100.0, 48000.0, 96000.0)
#: the exports: a plain biquad list, a miniDSP file, an Equalizer APO config
EXPORTS = ("generic", "minidsp", "apo")


def _nyquist(f0: float, fs: float) -> None:
    """Complain about a block that does not fit in the sample rate it is made for."""
    if fs <= 0.0:
        raise ValueError("the sample rate has to be above zero")
    if not 0.0 < f0 < fs / 2.0:
        raise ValueError(f"a block at {f0:g} Hz does not fit under the Nyquist "
                         f"frequency of {fs:g} Hz")


def _knot(f0: float, fs: float) -> float:
    """The prewarp of the bilinear transform: where the digital filter meets the design."""
    _nyquist(f0, fs)
    return math.tan(math.pi * f0 / fs)


def _biquad_of(num: tuple, den: tuple, k: float) -> tuple:
    """One section as a biquad: `s / w0` becomes (1 - z**-1) / (k (1 + z**-1)).

    Numerator and denominator are written in the same variable, so the
    (1 + z**-1) factors cancel and a section stays a biquad; the RBJ cookbook
    calls this the bilinear transform with prewarp. The result is divided by a0,
    which is the form every export below writes.
    """
    if len(num) == 2:
        b0 = num[0] + num[1] * k
        b1 = num[1] * k - num[0]
        a0 = den[0] + den[1] * k
        a1 = den[1] * k - den[0]
        return b0 / a0, b1 / a0, 0.0, a1 / a0, 0.0
    b = (num[0] + num[1] * k + num[2] * k * k,
         2.0 * (num[2] * k * k - num[0]),
         num[0] - num[1] * k + num[2] * k * k)
    a = (den[0] + den[1] * k + den[2] * k * k,
         2.0 * (den[2] * k * k - den[0]),
         den[0] - den[1] * k + den[2] * k * k)
    return b[0] / a[0], b[1] / a[0], b[2] / a[0], a[1] / a[0], a[2] / a[0]


def _forms(block: dict, kind: str) -> list:
    """The sections of a block as `(numerator, denominator, prewarp frequency)`."""
    if kind in FORMS:
        return [FORMS[kind](block)]
    sections = _sections(block)
    high = kind == "highpass"
    if high:
        sections = [(1.0 / r, q) for r, q in sections]
    f0 = _hz(block)
    out = []
    for r, q in sections:
        if q is None:
            out.append(((1.0, 0.0) if high else (0.0, r), (1.0, r), f0))
        else:
            num = (1.0, 0.0, 0.0) if high else (0.0, 0.0, r * r)
            out.append((num, (1.0, r / q, r * r), f0))
    return out


def biquad(block: dict, fs: float = DEFAULT_FS) -> list:
    """The block as digital biquads: [(b0, b1, b2, a1, a2), ...], always with a0 of 1.

    One block can be several biquads: a 4th order filter is two sections. Each
    section is prewarped at its own frequency, so the digital filter lands on the
    analog design exactly there. A delay is no biquad; the export writes it as a
    delay of its own.
    """
    kind = str(block.get("kind", ""))
    if kind not in BLOCK_KINDS:
        raise ValueError(f"unknown DSP block kind: {kind}")
    if kind == "gain":
        return [(10.0 ** (float(block.get("gain", 0.0)) / 20.0), 0.0, 0.0, 0.0, 0.0)]
    if kind == "polarity":
        return [(-1.0, 0.0, 0.0, 0.0, 0.0)]
    if kind == "delay":
        raise ValueError("a delay is not a biquad; it is exported as a delay")
    return [_biquad_of(num, den, _knot(f0, fs)) for num, den, f0 in _forms(block, kind)]


def biquads(chain: Iterable[dict], fs: float = DEFAULT_FS) -> list:
    """A whole chain as digital biquads, in the order the signal passes them."""
    out = []
    for block in chain:
        out.extend(biquad(block, fs))
    return out


def digital(chain: Iterable[dict], freqs: Iterable[float], fs: float = DEFAULT_FS) -> np.ndarray:
    """Complex response of the chain as biquads: what the DSP actually plays.

    This is the analog curve of `responses` moved into the digital domain, so it
    is what to draw dashed over it; the blocks land exactly on the analog design
    at their own frequency, and away from it the two drift apart, near Nyquist a
    lot.
    """
    f = np.asarray(freqs, dtype=float)
    zi = np.exp(-2j * np.pi * f / fs)
    out = np.ones(f.shape, dtype=complex)
    for block in chain:
        kind = str(block.get("kind", ""))
        if kind not in BLOCK_KINDS:
            raise ValueError(f"unknown DSP block kind: {kind}")
        if kind == "delay":
            out = out * np.exp(-2j * np.pi * f * (float(block.get("ms", 0.0)) / 1000.0))
            continue
        for b0, b1, b2, a1, a2 in biquad(block, fs):
            out = out * (b0 + b1 * zi + b2 * zi * zi) / (1.0 + a1 * zi + a2 * zi * zi)
    return out


def _num(x: float) -> str:
    """A coefficient as the export files write it; the + 0.0 is against a -0.0."""
    return f"{x + 0.0:.9f}"


def _apo_iir(bqs: list) -> list:
    """Biquads as APO's IIR line, for the blocks APO has no filter type for."""
    return ["Filter: ON IIR Order 2 Coefficients "
            + " ".join(_num(x) for x in (b0, b1, b2, 1.0, a1, a2))
            for b0, b1, b2, a1, a2 in bqs]


def _apo_block(block: dict, kind: str, fs: float) -> list:
    """One block as Equalizer APO lines, in the syntax of its configuration files."""
    gain = f"{float(block.get('gain', 0.0)):g}"
    if kind == "gain":
        return [f"Preamp: {gain} dB"]
    if kind == "delay":
        return [f"Delay: {float(block.get('ms', 0.0)):g} ms"]
    if kind == "peq":
        return [f"Filter: ON PK Fc {_hz(block):g} Hz Gain {gain} dB Q {_q(block, PEQ_Q):g}"]
    if kind in ("lowshelf", "highshelf"):
        # LSC / HSC are the shelves that take a Q; plain LS / HS do not (APO configuration
        # reference, equalizerapo.com / sourceforge.net/p/equalizerapo/wiki/Configuration%20reference)
        word, q = ("HSC" if kind == "highshelf" else "LSC"), _q(block, FLAT_Q)
        return [f"Filter: ON {word} Fc {_hz(block):g} Hz Gain {gain} dB Q {q:g}"]
    if kind == "notch":
        return [f"Filter: ON NO Fc {_hz(block):g} Hz Q {_q(block, PEQ_Q):g}"]
    if kind == "allpass":
        return [f"Filter: ON AP Fc {_hz(block):g} Hz Q {_q(block, FLAT_Q):g}"]
    if kind in ("highpass", "lowpass"):
        sections = _sections(block)
        high = kind == "highpass"
        if high:
            sections = [(1.0 / r, q) for r, q in sections]
        f0 = _hz(block)
        if any(q is None for _, q in sections):
            return _apo_iir(biquad(block, fs))
        # HPQ / LPQ are the 2nd order passes with a Q of their own; plain HP / LP are
        # fixed at 0.707, so one Butterworth or Linkwitz-Riley order is a cascade of these
        word = "HPQ" if high else "LPQ"
        return [f"Filter: ON {word} Fc {f0 * r:g} Hz Q {q:g}" for r, q in sections]
    return _apo_iir(biquad(block, fs))


def export(chain: Iterable[dict], fmt: str = "generic", fs: float = DEFAULT_FS) -> str:
    """A chain as text for a DSP: a plain biquad list, a miniDSP file, or APO config.

    The coefficients depend on the sample rate, so the file says which one it was
    made for. A delay is not a biquad: APO gets its own line for it, the other
    two formats get a comment with the delay in samples.
    """
    if fmt not in EXPORTS:
        raise ValueError(f"unknown export: {fmt}")
    if fs <= 0.0:
        raise ValueError("the sample rate has to be above zero")
    # the miniDSP "advanced biquad programming" box takes nothing but the biquads, one
    # coefficient a line, every line ending in a comma but the very last (miniDSP app note
    # "Advanced biquad programming"); the other two formats can carry comments
    lines = [] if fmt == "minidsp" else [f"# {fmt} export at {fs:g} Hz"]
    n = 0
    for block in chain:
        kind = str(block.get("kind", ""))
        if kind not in BLOCK_KINDS:
            raise ValueError(f"unknown DSP block kind: {kind}")
        if fmt == "apo":
            lines.extend(_apo_block(block, kind, fs))
            continue
        if kind == "delay":
            ms = float(block.get("ms", 0.0))
            if fmt != "minidsp":                     # miniDSP sets its delay elsewhere
                lines.append(f"# delay {ms:g} ms, that is {ms * fs / 1000.0:.0f} samples")
            continue
        for bq in biquad(block, fs):
            n += 1
            b0, b1, b2, a1, a2 = bq
            if fmt == "minidsp":
                # the miniDSP DSP subtracts the feedback terms, so it writes a1
                # and a2 with the other sign; the coefficients themselves are the
                # ones of the RBJ cookbook form this module works in
                a1, a2 = -a1, -a2
                lines.extend([f"biquad{n},", f"b0={_num(b0)},", f"b1={_num(b1)},",
                              f"b2={_num(b2)},", f"a1={_num(a1)},", f"a2={_num(a2)},"])
                continue
            lines.append(f"biquad{n}, b0={_num(b0)}, b1={_num(b1)}, b2={_num(b2)}, "
                         f"a1={_num(a1)}, a2={_num(a2)}")
    if fmt == "minidsp" and lines:
        lines[-1] = lines[-1].rstrip(",")
    return "\n".join(lines) + "\n"
