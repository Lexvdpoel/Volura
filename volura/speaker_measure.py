"""Measured driver curves: the FRD and the ZMA a loudspeaker measurement leaves behind.

The Thiele-Small data of a datasheet say what a driver should do; an FRD and a ZMA say what it
does. A measured level carries the box it lives in, the waveguide in front of it, the resonance
of its cone and the dip of its port, all of them at the frequencies they really have, and a
measured impedance is the load the amplifier actually sees. ``speaker_top`` therefore takes both
curves of a driver as a replacement of its model, and this file is the only place that knows how
those curves are stored on disk.

**Two files, one family.** An **FRD** holds a frequency in hertz, a level in dB and a phase in
degrees; a **ZMA** holds a frequency, an impedance in ohm and the phase of that impedance.
VituixCAD, ARTA, REW, XSim and the sound cards of the world all write these two, and all of them
have their own idea of what the first lines mean and of which character sits between two
numbers. So the reader is forgiving on purpose: a line that starts with ``*``, ``#`` or ``'``, or
that simply has no numbers on it, is a comment or a header and is skipped; a row is separated by
tabs, spaces, commas or semicolons; and a comma inside a number is a decimal point as long as it
is not the separator of that row. The writers are strict, because a file that comes out of Volura
has to be readable by every one of those programs.

**A curve without a phase.** A magnitude-only measurement is half a curve: two drivers with the
same level and a different phase do not add to the same sum. What is left is the best that can be
said about it, which is the *minimum phase* curve with that magnitude - the curve whose phase is
worked out of its own magnitude by Bode's relation between level and phase, the same answer
VituixCAD and XSim give. That phase is what a driver in its own box is closest to, but it is a
guess and stays one:
measure the phase when the crossover has to be right.

**What comes back.** A curve is a plain dict of lists - ``f`` with the frequencies, ``db`` or
``ohm`` with the values and ``phase_deg`` with the phase or ``None`` - so that it survives a
setting, a document and a restart without a path being anywhere near it. `complex_of` puts such a
curve on the frequency grid of Volura and says which points it really measured; outside the
measured band the curve is held flat, because a value the instrument never saw is not a fact.

No Qt in this file: a measurement is data, and the dialog of ``speaker_dialogs`` is the only thing
that asks for a file name.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np

from . import __version__
from .i18n import tr

#: the fewest rows a curve needs: below that there is no shape to work with, only noise
MIN_ROWS = 5

#: the characters a measurement program starts a comment with
COMMENT_CHARS = "*#'"

#: the characters two numbers of one row are written with, in the order they are looked for;
#: a semicolon or a tab means a comma in a number is still a decimal point
SEMICOLON, TAB = ";", "\t"

#: the keys of a curve dict, and the unit each of them is quoted in
VALUE_KEYS = {"frd": "db", "zma": "ohm"}

#: every key a curve dict may carry, the two units of `VALUE_KEYS` included
CURVE_KEYS = frozenset(("f", "phase_deg", "name")) | frozenset(VALUE_KEYS.values())

#: the sentence the header of a written file carries when the caller says nothing
FRD_CURVE, ZMA_CURVE = "on-axis SPL at 1 m", "input impedance"

#: decades a magnitude is extended past both of its ends before its phase is worked out: the
#: phase of a frequency is drawn from the level on both sides of it, so a curve that stops short
#: makes the phase of the band that was measured short too
PHASE_PAD_MIN, PHASE_PAD_MAX = 2.0, 4.0

#: the most points the phase is worked out on, measured and invented together: a measurement of a
#: thousand points is carried over a grid of that size, which is finer than any curve needs
PHASE_POINTS = 1500

#: the band a measured curve is compared against the model in: the middle of the passband of a
#: box, where both curves say something and the gap between the two is the offset that shifts them
OFFSET_BAND = (200.0, 500.0)
#: how many points that comparison is read on: a log-spaced grid over the band, because a decade
#: costs the same trouble as a kilohertz and both curves are interpolated on it
OFFSET_POINTS = 64
#: dB below the mean of the band: the drop that marks the low end of a curve
DROP_DB = 3.0


# --------------------------------------------------------------------------
#  reading
# --------------------------------------------------------------------------

def _text(source) -> tuple:
    """The contents of `source` and the name it came with: a path, or the text of a file.

    A ``Path`` - or anything else that is not a string - is always a path. A string is the text
    itself, because that is what a test and a document hand over; only a string that is one line
    long and names a file that is really there is read, so a caller may hand a path as a plain
    string too.
    """
    if isinstance(source, os.PathLike):
        return _read_file(Path(source)), Path(source).name
    if isinstance(source, (bytes, bytearray)):
        return bytes(source).decode("utf-8", "replace"), ""
    text = str(source or "")
    if "\n" not in text and text and len(text) < 512 and os.path.isfile(text):
        return _read_file(Path(text)), Path(text).name
    return text, ""


def _read_file(path: Path) -> str:
    """The text of a measurement file, with the byte order mark a Windows program left on it."""
    return path.read_text(encoding="utf-8-sig", errors="replace")


def _fields(line: str) -> tuple:
    """The numbers of one row as they are written, and whether a comma is still a decimal point.

    Tabs and semicolons come first, because a program that uses one of them is the one that
    writes a comma inside a number; a comma comes next, and only then the spaces of a plain
    column list.
    """
    if TAB in line:
        return [part for part in line.replace(TAB, " ").split()], True
    if SEMICOLON in line:
        return [part for part in line.split(SEMICOLON) if part.strip()], True
    if "," in line:
        return [part for part in line.split(",") if part.strip()], False
    return [part for part in line.split()], True


def _number(token: str, decimal_comma: bool) -> float | None:
    """One number of a row, or None when it is not a number at all.

    ``inf`` and ``nan`` are words a spreadsheet writes and not measurements, so they are dropped
    here and not later: a curve must be finite the moment it is a curve.
    """
    text = token.strip()
    if not text:
        return None
    if decimal_comma:
        text = text.replace(",", ".")
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _rows(text: str) -> list:
    """Every row of two or three numbers in `text`, in the order they are written.

    A comment, a header, a row of one number and a row of four - a frequency, a magnitude, a
    phase and the weight of an averaged file - are all skipped, because none of them is the
    curve. The phase is ``None`` on a row that has no third number.
    """
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line[0] in COMMENT_CHARS:
            continue
        fields, decimal_comma = _fields(line)
        if len(fields) < 2 or len(fields) > 3:
            continue
        numbers = [_number(part, decimal_comma) for part in fields]
        if any(number is None for number in numbers):
            continue
        out.append((numbers[0], numbers[1], numbers[2] if len(numbers) > 2 else None))
    return out


def _clean(rows: list, key: str, name: str) -> dict:
    """The rows of a file as a curve: sorted by frequency, without duplicates and without gaps.

    A measurement that is not a curve is a mistake and says so: fewer than `MIN_ROWS` points is
    not a shape, and neither is a file in which every row has a phase and the next one has not -
    a mixed file comes from a program that stopped halfway and cannot be trusted.
    """
    rows = [row for row in rows if row[0] > 0]
    rows.sort(key=lambda row: row[0])
    seen, kept, phases = set(), [], []
    for freq, value, phase in rows:
        if freq in seen:
            continue            # the same frequency twice is one point, not two
        seen.add(freq)
        kept.append((freq, value))
        phases.append(phase)
    if not kept:
        raise ValueError(tr("{file} is not a measurement file: no rows with a frequency and a "
                            "value were found.").format(file=_named(name)))
    if len(kept) < MIN_ROWS:
        raise ValueError(tr("{file} has only {n} rows with numbers; a measured curve needs at "
                            "least {min}.").format(file=_named(name), n=len(kept),
                                                   min=MIN_ROWS))
    if any(phase is None for phase in phases) and any(phase is not None for phase in phases):
        raise ValueError(tr("{file} has a phase on some of its rows and none on the others; save "
                            "the measurement again, with the phase of every point.").format(
                                file=_named(name)))
    curve = {"f": [freq for freq, _v in kept], str(key): [value for _f, value in kept]}
    curve["phase_deg"] = None if phases[0] is None else list(phases)
    if name:
        curve["name"] = name
    return curve


def _named(name: str) -> str:
    """The file a message speaks about: its name, or "this file" when there is none."""
    return str(name or "") or tr("this file")


def read_frd(source) -> dict:
    """The FRD in `source` - a path or the text of one - as ``f``, ``db`` and ``phase_deg``.

    The level is taken as it is written: a measured SPL is normally that of 2.83 V at one metre,
    and it is the caller who knows at which voltage and distance the hand held the microphone.
    A file without a phase keeps ``phase_deg`` at None, which is what tells `complex_of` that the
    phase still has to be worked out.
    """
    text, name = _text(source)
    return _clean(_rows(text), VALUE_KEYS["frd"], name)


def read_zma(source) -> dict:
    """The ZMA in `source` - a path or the text of one - as ``f``, ``ohm`` and ``phase_deg``.

    An impedance without a phase is read as a resistance: of a load that only says how much it
    opposes there is nothing to reconstruct, and a reactance that is invented is worse than none.
    """
    text, name = _text(source)
    return _clean(_rows(text), VALUE_KEYS["zma"], name)


def value_key(curve) -> str:
    """The key a curve holds its values under: ``db`` of an FRD, ``ohm`` of a ZMA."""
    return "db" if "db" in curve else "ohm"


def _column(value) -> list | None:
    """One column of a curve as a list of numbers, or None when it is not a column of numbers."""
    if value is None:
        return None
    try:
        return [float(v) for v in np.atleast_1d(np.asarray(value, dtype=float)).ravel()]
    except (TypeError, ValueError):
        return None


def normalize(curve) -> dict:
    """`curve` as a curve, or nothing at all when it is not one.

    This is the door a curve comes through when it did not come from a file: from a setting, from
    a document, from another part of the program. A curve needs at least `MIN_ROWS` finite points
    of which the frequency is positive, and what is missing or broken makes the whole curve
    nothing - a half curve is worse than none, because it looks like a measurement.
    """
    if not isinstance(curve, dict):
        return {}
    key = next((k for k in VALUE_KEYS.values() if k in curve), "")
    if key not in VALUE_KEYS.values():
        return {}
    f = _column(curve.get("f"))
    value = _column(curve.get(key))
    phase = _column(curve.get("phase_deg")) if curve.get("phase_deg") is not None else None
    if not f or not value or len(f) != len(value):
        return {}
    if phase is not None and len(phase) != len(f):
        return {}
    rows = [(a, b, c) for a, b, c in zip(f, value, phase or [None] * len(f))
            if a > 0 and math.isfinite(a) and math.isfinite(b)
            and (c is None or math.isfinite(c))]
    try:
        return _clean(rows, key, str(curve.get("name") or ""))
    except ValueError:
        return {}


def _ascending(value) -> np.ndarray | None:
    """The frequencies of a curve as numbers that are positive and only go up; else None."""
    try:
        arr = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    if arr.ndim != 1 or not arr.size or not np.all(np.isfinite(arr)) or not np.all(arr > 0.0):
        return None
    if arr.size > 1 and not bool(np.all(np.diff(arr) > 0.0)):
        return None
    return arr


def _finite(value) -> np.ndarray | None:
    """One column of a curve as numbers that are all numbers; else None."""
    try:
        arr = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    return arr if arr.ndim == 1 and bool(np.all(np.isfinite(arr))) else None


def is_curve(value, unit: str) -> bool:
    """True when `value` is a curve of `unit` that is already a curve and needs no work.

    A design carries its curves through every copy of itself, and a measurement is thousands of
    points: handing those to `normalize` again on every redraw of the dialog costs more than the
    redraw is worth. So a curve that has what a curve has - the keys of one, a frequency that is
    positive and only goes up, values that are numbers and, for a level, a phase of its own - is
    taken as it is. A dict that is not that still goes through the door of `normalize`, which is
    where the curve of a document or of a hand is made safe.
    """
    other = "db" if unit == "ohm" else "ohm"
    if not isinstance(value, dict) or unit not in value or other in value:
        return False
    if not set(value) <= CURVE_KEYS or not {"f", "phase_deg", unit} <= set(value):
        return False
    f, v = _ascending(value["f"]), _finite(value[unit])
    if f is None or v is None or f.size != v.size or f.size < MIN_ROWS:
        return False
    phase = _finite(value["phase_deg"]) if value["phase_deg"] is not None else None
    if unit == "db":
        return phase is not None and phase.size == f.size
    return phase is None or phase.size == f.size


def _digits(values, keep: int = 7) -> list:
    """The numbers of a curve as short as they may be without losing a measurement."""
    return [float(f"{float(v):.{keep}g}") for v in values]


def curve_to_json(curve) -> str:
    """A curve as the compact text of a setting; nothing at all for no curve."""
    curve = normalize(curve)
    if not curve:
        return ""
    key = value_key(curve)
    out = {"f": _digits(curve["f"]), key: _digits(curve[key]),
           "phase_deg": None if curve.get("phase_deg") is None
           else _digits(curve["phase_deg"])}
    if curve.get("name"):
        out["name"] = str(curve["name"])
    return json.dumps(out, separators=(",", ":"))


def curve_from_json(text: str) -> dict:
    """A curve written by `curve_to_json` back again; anything else is no curve."""
    try:
        data = json.loads(str(text or ""))
    except (ValueError, TypeError):
        return {}
    return normalize(data) if isinstance(data, dict) else {}


# --------------------------------------------------------------------------
#  writing
# --------------------------------------------------------------------------

def _fmt(value: float) -> str:
    """One number of a written row: six significant digits and always a point."""
    return f"{float(value):.6g}"


def _text_of(kind: str, freqs, values, phase_deg, curve: str) -> str:
    """The text of an FRD or a ZMA: two comment lines and then one row per point.

    The header says which program wrote the file and which curve it holds, both of which a
    measurement program shows in its legend; a phase of ``None`` writes two columns, which every
    one of them reads as a magnitude without one.
    """
    f = np.asarray(freqs, dtype=float).ravel()
    v = np.asarray(values, dtype=float).ravel()
    p = None if phase_deg is None else np.asarray(phase_deg, dtype=float).ravel()
    if f.size != v.size or (p is not None and p.size != f.size):
        raise ValueError(tr("The curve could not be written: {n} frequencies and {m} values.")
                         .format(n=f.size, m=v.size))
    name = str(curve or (FRD_CURVE if kind == "frd" else ZMA_CURVE))
    second = "dB" if kind == "frd" else "ohm"
    lines = [f"# Volura {__version__}", f"# {name}"]
    header = ["freq", second, "phase"] if p is not None else ["freq", second]
    lines.append("# " + TAB.join(header))
    for i in range(f.size):
        row = [_fmt(f[i]), _fmt(v[i])]
        if p is not None:
            row.append(_fmt(p[i]))
        lines.append(TAB.join(row))
    return "\n".join(lines) + "\n"


def write_frd(path, freqs, db, phase_deg=None, curve: str = FRD_CURVE) -> Path:
    """Write a measured or simulated level as an FRD next to the ones of the other programs."""
    text = _text_of("frd", freqs, db, phase_deg, curve)
    out = Path(path)
    out.write_text(text, encoding="utf-8")
    return out


def write_zma(path, freqs, ohm, phase_deg=None, curve: str = ZMA_CURVE) -> Path:
    """Write a measured or simulated impedance as a ZMA."""
    text = _text_of("zma", freqs, ohm, phase_deg, curve)
    out = Path(path)
    out.write_text(text, encoding="utf-8")
    return out


# --------------------------------------------------------------------------
#  a curve on the grid of Volura
# --------------------------------------------------------------------------

def minimum_phase_deg(db, freqs) -> np.ndarray:
    """degrees the phase of the minimum-phase curve with the level `db` over `freqs`.

    For a curve that is minimum phase - and a driver in its own box is close enough to one - the
    phase follows from the level alone, which is what VituixCAD and XSim make of a measurement
    that has no phase too. Bode's relation is the form used here: the phase at a frequency is the
    slope of the level, in neper per e-fold of frequency, weighed by the logarithm of the
    co-tangent of half the distance to that frequency and summed over the whole curve. That weight
    dies away fast, so what a measurement leaves unsaid far below and far above its band costs a
    fraction of a degree - and it has to be asked that way, since a level that falls twenty
    decibel per decade falls for ever and an integral over the level itself never ends.

    Past both ends the level is carried on with the slope of its first and of its last point,
    which is the honest guess: a driver that rises towards 20 Hz does not flatten out because the
    sweep stopped there. The ends are where the answer is worth least, there as in those programs,
    so a phase is to be trusted inside the band and not at its edges.
    """
    f = np.asarray(freqs, dtype=float).ravel()
    level = np.asarray(db, dtype=float).ravel()
    x, y = np.log(np.maximum(f, 1e-9)), math.log(10.0) * level / 20.0
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    if x.size < 2:
        return np.zeros(f.shape)
    order = np.argsort(x)
    x, y = x[order], y[order]
    span = float(x[-1] - x[0])
    if span <= 0.0:
        return np.zeros(f.shape)
    pad = math.log(10.0) * min(PHASE_PAD_MAX, max(PHASE_PAD_MIN, span / math.log(10.0)))
    points = int(PHASE_POINTS / (1.0 + 2.0 * pad / span))
    xi = np.linspace(float(x[0]), float(x[-1]), max(64, points))
    yi = np.interp(xi, x, y)
    dx = float(xi[1] - xi[0])
    edge = max(2, int(round(pad / dx)))
    xs = np.concatenate((xi[0] - dx * np.arange(edge, 0, -1), xi,
                         xi[-1] + dx * np.arange(1, edge + 1)))
    slope_lo = (yi[1] - yi[0]) / dx
    slope_hi = (yi[-1] - yi[-2]) / dx
    ys = np.concatenate((yi[0] + slope_lo * (xs[:edge] - xi[0]), yi,
                         yi[-1] + slope_hi * (xs[edge + xi.size:] - xi[-1])))
    slope = np.gradient(ys, dx, edge_order=2)                # neper per e-fold of frequency
    distance = np.abs(xs[:, None] - xs[None, :])
    weight = -np.log(np.tanh(np.maximum(distance, dx) / 2.0))
    phase = (slope * dx) @ weight.T / math.pi                # radians, on that same grid
    got = np.interp(np.log(np.maximum(f, 1e-9)), xs, np.degrees(phase))
    return np.where(np.isfinite(got), got, 0.0)


def with_phase(curve) -> dict:
    """`curve` with the phase it does not have yet, worked out of its own level.

    A curve from a file without phase keeps ``phase_deg`` at None, and then every answer drawn
    from it has that phase guessed again; a program that works with such a curve for a while asks
    for the phase once, here, and goes on with a curve that has one. A curve that already has its
    phase, and an impedance, come back as they were.
    """
    curve = normalize(curve)
    if not curve or curve.get("phase_deg") is not None or value_key(curve) != "db":
        return curve
    out = dict(curve)
    out["phase_deg"] = [float(v) for v in minimum_phase_deg(curve["db"], curve["f"])]
    return out


def complex_of(curve, freqs) -> tuple:
    """The complex curve of a measurement on the grid of Volura, and where it was measured.

    The magnitude of an FRD is interpolated in dB and the phase in degrees after it is unwrapped,
    both over the logarithm of the frequency - which is how a curve is drawn, and how a decade
    costs the same trouble as a kilohertz. The magnitude of a ZMA is a plain ohm and is
    interpolated as one. Below the first and above the last measured point the curve is held
    flat, and `mask` says which of the points are really inside the band: a crossover that is
    tuned on a curve the microphone never saw is tuned on a wish.

    A curve without a phase gets the minimum-phase one of `minimum_phase_deg`; that of an
    impedance stays 0, because a load of which only the size is known is taken for a resistance.
    """
    curve = normalize(curve)
    f = np.maximum(np.asarray(freqs, dtype=float), 1e-9)
    if not curve:
        return np.ones(f.shape, dtype=complex), np.zeros(f.shape, dtype=bool)
    key = value_key(curve)
    xf = np.maximum(np.asarray(curve["f"], dtype=float), 1e-9)
    values = np.asarray(curve[key], dtype=float)
    order = np.argsort(xf)
    xf, values = xf[order], values[order]
    log_x, log_f = np.log10(xf), np.log10(f)
    if key == "db":
        magnitude = 10.0 ** (np.interp(log_f, log_x, values) / 20.0)
    else:
        magnitude = np.interp(log_f, log_x, values)
    if curve.get("phase_deg") is not None:
        phase = np.unwrap(np.radians(np.asarray(curve["phase_deg"], dtype=float)[order]))
        rad = np.interp(log_f, log_x, phase)
    elif key == "db":
        rad = np.radians(minimum_phase_deg(values, xf))
        rad = np.interp(log_f, log_x, rad)
    else:
        rad = np.zeros(f.shape)
    return magnitude * np.exp(1j * rad), (f >= float(xf[0])) & (f <= float(xf[-1]))


# --------------------------------------------------------------------------
#  the tuning of a built vented box
# --------------------------------------------------------------------------

def tuning_from_impedance(curve, f_max: float = 300.0) -> dict:
    """The tuning a built vented box really has: the dip in its measured impedance.

    A vented box shows two peaks in the load of the amplifier - the one of the box and the one
    of the port - with the tuning between them, where the port does the work and the load dips
    to nearly nothing. That dip is `fb`: of a port that was built a little shorter or a little
    longer than the drawing said, this is the truth of it. The curve is smoothed with a
    three-point moving average first, so the noise of a measurement does not raise peaks of its
    own, and the dip is refined with a parabola over the three samples around it, on the
    logarithm of the frequency.

    A curve with one peak is a sealed box or a driver in free air - there is no port dip to
    find - and one without a peak says nothing at all; both come back with ``ok`` False and the
    sentence that says why.
    """
    curve = normalize(curve)
    if not curve:
        return {"ok": False,
                "note": tr("The curve has no usable points; measure the impedance again.")}
    f = np.asarray(curve["f"], dtype=float)
    ohm = np.asarray(curve["ohm"], dtype=float)
    keep = f <= float(f_max)
    f, ohm = f[keep], ohm[keep]
    if f.size < MIN_ROWS:
        return {"ok": False,
                "note": tr("The curve has no measurement below {f} Hz, where the peaks of a "
                           "vented box are.").format(f=f_max)}
    y = np.convolve(ohm, np.ones(3) / 3.0, mode="same")     # lightly smoothed
    y[0], y[-1] = ohm[0], ohm[-1]
    peaks = [i for i in range(1, y.size - 1) if y[i] > y[i - 1] and y[i] >= y[i + 1]]
    if not peaks:
        return {"ok": False,
                "note": tr("No impedance peak was found below {f} Hz; this curve says nothing "
                           "about the tuning.").format(f=f_max)}
    if len(peaks) == 1:
        return {"ok": False,
                "note": tr("This looks like a sealed box or a driver in free air: one peak, no "
                           "port dip.")}
    # the two peaks of a vented box are the two highest ones; extra bumps of noise step aside
    low, high = sorted(sorted(peaks, key=lambda i: y[i], reverse=True)[:2])
    k = low + int(np.argmin(y[low:high + 1]))
    x = [math.log10(float(f[j])) for j in (k - 1, k, k + 1)]
    v = [float(y[j]) for j in (k - 1, k, k + 1)]
    d = v[0] - 2.0 * v[1] + v[2]
    if d > 0.0:                       # a real dip: the vertex of the parabola through the three
        fb = 10.0 ** (x[1] + 0.5 * (v[0] - v[2]) / d * (x[1] - x[0]))
    else:
        fb = float(f[k])
    return {"fb": float(fb), "f_low": float(f[low]), "f_high": float(f[high]),
            "z_min": float(v[1]), "ok": True}


# --------------------------------------------------------------------------
#  the response of a built box over the model
# --------------------------------------------------------------------------

def _mean(f, db, band) -> float | None:
    """The mean level of a curve over `band`, or None when it has nothing in the band.

    The comparison is read on a log-spaced grid of `OFFSET_POINTS` frequencies in the band, with
    both curves interpolated on it, so a decade of frequency costs the same trouble as a
    kilohertz and a curve that was measured on a grid of its own still says its mean.
    """
    lo, hi = float(band[0]), float(band[1])
    if hi <= lo:
        return None
    xf = np.maximum(np.asarray(f, dtype=float), 1e-9)
    level = np.asarray(db, dtype=float)
    if xf.size != level.size:
        return None
    keep = (xf >= lo) & (xf <= hi)
    if not int(keep.sum()):
        return None
    grid = np.logspace(math.log10(max(lo, 1e-9)), math.log10(max(hi, 1e-9)), OFFSET_POINTS)
    return float(np.mean(np.interp(np.log10(grid), np.log10(xf), level)))


def response_offset(f_model, db_model, curve, band=OFFSET_BAND) -> float:
    """The dB to add to a measured curve, so that its mean over `band` equals the model's.

    A measurement is taken at another distance and at another drive level than the 1 W and 1 m
    the model quotes its level at, so the level of a measured curve is not the level of the
    model; what is compared between the two is the shape, and the gap between their means in
    the band is the offset that brings the measured curve to the model. Nothing comes back when
    the curve has no point in the band, or when the model has nothing to compare it with: then
    there is nothing to shift, and the curve stays as it was measured.
    """
    curve = normalize(curve)
    if not curve:
        return 0.0
    fm = np.asarray(f_model, dtype=float)
    dm = np.asarray(db_model, dtype=float)
    if fm.size != dm.size or not fm.size:
        return 0.0
    measured = _mean(curve["f"], curve["db"], band)
    model = _mean(fm, dm, band)
    return 0.0 if measured is None or model is None else float(model - measured)


def f3_of(f, db, ref_band=OFFSET_BAND) -> float | None:
    """Hz, the frequency below `ref_band` at which the curve falls 3 dB below its mean there.

    The mean of the band is the plateau a curve is read against; below the band the level keeps
    falling, and the frequency at which it is that 3 dB below the mean is the low end of the box.
    Walking down from the band, on the logarithm of the frequency, until the first frequency
    whose level is below it, the answer is the frequency interpolated between the two points
    that straddle that crossing, so that it lands on the curve itself. Nothing comes back when
    the curve never drops that far, because then the low end of the measured box is not there.
    """
    mean = _mean(f, db, ref_band)
    if mean is None:
        return None
    xf = np.maximum(np.asarray(f, dtype=float), 1e-9)
    level = np.asarray(db, dtype=float)
    if xf.size != level.size:
        return None
    target = mean - DROP_DB
    below = xf < float(ref_band[0])
    fb_, sb_ = xf[below], level[below]
    if fb_.size < 2:
        return None
    # walking down from the band: the frequencies below it, from the highest one down
    i = len(sb_) - 1
    while i > 0 and sb_[i] > target:
        i -= 1
    if sb_[i] > target:                        # still above it at the lowest frequency of the curve
        return None
    if i == len(sb_) - 1:                      # already below it right under the band
        return float(fb_[i])
    # the crossing lies between this point (below the target) and the one above it, on log f
    x = np.interp(target, (sb_[i], sb_[i + 1]), (math.log10(fb_[i]), math.log10(fb_[i + 1])))
    return float(10.0 ** x)
