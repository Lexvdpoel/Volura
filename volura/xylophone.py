"""Xylophones: a xylophone that is cut from one sheet on the laser or the mill.

No Qt in this file. It gives the xylophone as the flat parts to cut from sheet, as boxgen
panels for the 3D preview and as the layout on the worksheet, so it can be tested on its
own and reused by the worksheet.

A **xylophone** is a row of bars of one thickness, laid out from the long to the short,
each bar hung on two pins that rest in two **rails** and struck with mallets. A bar that
is free at both ends rings at the fundamental

    f = 1.028 × h × c / L²,

where h is the thickness of the bar - the thickness of the sheet, for a bar cut from one -
L its length in metres and c = sqrt(E / ρ) the speed of sound in the material: the
stiffer and the lighter the material, the faster sound runs through it and the shorter
the bar for the same note. Turned around, a bar of thickness h that must ring at f is
L = sqrt(1.028 × h × c / f) long. The bar is held - and drilled - at its **nodes**, the
places that do not move when it rings; they lie at 0.224 × L from each end.

The bars run from the low note `low` - C3 up to B7, written like C5 or F#4 - up over a
`scale`: major, pentatonic or chromatic. Every bar is cut `spare` longer than it rings:
the ends are sanded back to tune the bar up, so a bar that rings flat can still be
shortened and none is cut too short. The two rails run under the bars through their
nodes, a `pin` hole at every node, and two **spacers** stand at the ends of the rails:
the rails pass through the spacers as tabs, so the whole thing stands without glue. The
bars rest a little above the rails, on a strip of felt laid on them, so they ring
freely; the pins pass loosely through the bars and only keep them in place.

With `speed` - the speed of sound measured in the material actually at hand, 500 to
6000 metres per second - the lengths follow that measurement instead of the table of
`material`; 0 or None takes the material.

What goes wrong is a `ValueError` with a word the user can act on: an unknown note,
scale or material, too few or too many bars, a bar that would be too long or too short
to ring, a sheet too thin or too thick, or a pin too thin or too fat.
"""
from __future__ import annotations

import math
import re

import numpy as np

from . import boxgen, egg_crate
from .i18n import tr
from .vector2d import VPath

#: the materials a bar can be cut from: (E in pascal, rho in kg per cubic metre)
MATERIALS = {"birch plywood": (9.0e9, 680.0),
             "hardwood (maple)": (12.0e9, 705.0),
             "MDF": (3.5e9, 750.0),
             "acrylic": (3.2e9, 1190.0)}
#: the scales of a xylophone
SCALES = ("major", "pentatonic", "chromatic")
#: the steps in semitones of every scale above its lowest note
SCALE_STEPS = {"major": (0, 2, 4, 5, 7, 9, 11),
               "pentatonic": (0, 2, 4, 7, 9),
               "chromatic": (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)}
#: the note names, low to high within an octave
SHARPS = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
#: the lowest and the highest octave of the notes of the instrument
OCT_MIN = 3
OCT_MAX = 7
#: the note number of A4, which rings at 440 hertz
A4 = 4 * 12 + 9

#: the constant of a bar free at both ends: f = BAR_K × h × c / L², with h and L in metres
BAR_K = 1.028
#: the fraction of the length at which the nodes of such a bar lie
NODE = 0.224

#: the fewest and the most bars of a xylophone
COUNT_MIN = 3
COUNT_MAX = 25
#: mm, the sheet may not be thinner or thicker than this
T_MIN = 3.0
T_MAX = 20.0
#: mm, a bar may not be narrower or wider than this
WIDTH_MIN = 15.0
WIDTH_MAX = 60.0
#: mm, a pin may not be thinner or fatter than this
PIN_MIN = 2.0
PIN_MAX = 8.0
#: m/s, a measured speed of sound may not be slower or faster than this
SPEED_MIN = 500.0
SPEED_MAX = 6000.0
#: mm, no bar of the instrument may be longer than this
BAR_MAX = 600.0
#: a bar may not be shorter than this many times its width: such a bar hardly rings
SHORT_RATIO = 2.5

#: mm, the room a slot of a spacer keeps on its rail
FIT = 0.1
#: mm, the bars rest this far above the rails, so the pins can grip them
LIFT = 2.0
#: mm, the room between the end of a row of bars and a spacer
END_GAP = 1.0
#: mm, a rail is this wide per pin it carries, and this much more
RAIL_ROOM = 8.0
#: mm between two parts on the worksheet
CUT_GAP = 5.0
#: the parts per row of the layout on the worksheet
CUT_ROW = 4

#: mm, the cap height of the note names before they are fitted to a bar
TEXT_NOMINAL = 10.0
#: mm, the room a note name keeps to the sides of its bar
TEXT_MARGIN = 4.0


class _Labels:
    """The names of the parts, as the 3D model shows them - translated when they are
    asked for, so they follow the language the user picks after start-up."""

    _TEXT = {"bar": lambda: tr("Bar"), "rail": lambda: tr("Rail"),
             "spacer": lambda: tr("Spacer")}

    def __getitem__(self, kind) -> str:
        return self._TEXT[kind]()

    def keys(self):
        return self._TEXT.keys()


#: the names of the parts, as the 3D model shows them
PANEL_LABELS = _Labels()


# --------------------------------------------------------------------------
#  the notes
# --------------------------------------------------------------------------

def _note_index(name) -> int:
    """The note number of the note `name`, written like C5 or F#4: C0 is 0, every octave
    adds twelve. Anything else is a `ValueError`: the note is what the whole instrument
    is built from."""
    m = re.fullmatch(r"([A-G]#?)([3-7])", str(name or "").strip())
    if m is None:
        raise ValueError(tr("The note {name} is no note of this instrument: notes run "
                            "from C3 to B7 and are written like C5 or F#4.").format(name=name))
    return int(m.group(2)) * 12 + SHARPS.index(m.group(1))


def _index_name(idx: int) -> str:
    """The name of the note `idx`: the octave that comes with it, whatever the octave is."""
    return f"{SHARPS[idx % 12]}{idx // 12}"


def note_freq(name) -> float:
    """The frequency in hertz of the note `name`, written like C5 or F#4.

    The notes of the instrument run from C3 to B7 in octaves of twelve semitones, and
    A4 rings at 440 hertz. An unknown name or an octave outside that range is a
    `ValueError`."""
    return 440.0 * 2.0 ** ((_note_index(name) - A4) / 12.0)


def note_name(freq) -> str:
    """The name of the note nearest to `freq` hertz, written like C5 or F#4. A frequency
    outside the notes of the instrument comes back as the name of a higher or lower
    octave."""
    f = float(freq)
    if not f > 0.0:
        raise ValueError(tr("A note has a frequency greater than zero."))
    return _index_name(A4 + int(round(12.0 * math.log2(f / 440.0))))


def all_notes() -> list[str]:
    """The note names of the instrument, from C3 up to B7, low to high."""
    return [_index_name(i) for i in range(OCT_MIN * 12, (OCT_MAX + 1) * 12)]


def _scale_notes(low, count: int, kind: str) -> list[tuple[str, float]]:
    """The `count` notes of the `kind` scale that runs up from `low`, low to high, as
    (name, frequency) pairs.

    Every step of the scale lies above the step below it; after the top of the scale the
    next octave begins, so a chromatic scale of thirteen bars runs from C5 to C#6. A note
    above B7 is the note of a higher octave: its name says so."""
    root = _note_index(low)
    steps = SCALE_STEPS[kind]
    out = []
    for k in range(count):
        idx = root + steps[k % len(steps)] + 12 * (k // len(steps))
        out.append((_index_name(idx), 440.0 * 2.0 ** ((idx - A4) / 12.0)))
    return out


def _bar_length(t: float, c: float, freq: float) -> float:
    """The length in millimetres of a bar of sheet `t` millimetres thick that rings at
    `freq` hertz, with sound running through the material at `c` metres per second."""
    return 1000.0 * math.sqrt(BAR_K * (t / 1000.0) * c / freq)


# --------------------------------------------------------------------------
#  the parts
# --------------------------------------------------------------------------

def _note_loops(note: str, width: float) -> list[np.ndarray]:
    """The note name as letter loops, fitted to a bar `width` millimetres wide and
    centred on the origin: the caller moves them onto the bar.

    The letters are scaled uniformly until their cap height is three tenths of the width
    of the bar and their ink keeps `TEXT_MARGIN` to its sides."""
    from . import fonts           # Qt: only here, this core is Qt-free
    from PySide6.QtGui import QGuiApplication
    if QGuiApplication.instance() is None or not fonts.has_fonts():
        raise ValueError(tr("No font found for the text."))
    try:
        loops = fonts.text_loops(str(note), None, TEXT_NOMINAL, False)
    except Exception:
        loops = []
    if not loops:
        raise ValueError(tr("No font found for the text."))
    loops = [np.asarray(L, dtype=float) for L in loops]
    ink = np.concatenate(loops)
    lo, hi = ink.min(axis=0), ink.max(axis=0)
    s = min(0.3 * width / TEXT_NOMINAL, (width - TEXT_MARGIN) / max(float(hi[0] - lo[0]), 1e-9))
    off = -0.5 * (lo + hi) * s
    return [np.ascontiguousarray(L * s + off, dtype=float) for L in loops]


def _rail_loop(nodes, x0: float, x1: float, width: float) -> np.ndarray:
    """The closed contour of one rail, as it is cut from the sheet.

    The rail is a strip `width` wide whose centre line runs through the node points
    `nodes` - the middle of every bar it carries - and stays level beyond the first and
    the last of them, to the ends of the rail at `x0` and `x1`, where the spacers hold
    it. The contour runs counter clockwise: along the lower edge from the left to the
    right, back along the upper edge."""
    hw = 0.5 * width
    pts = [(float(x0), float(nodes[0][1]) - hw)]
    pts += [(float(x), float(y) - hw) for x, y in nodes]
    pts.append((float(x1), float(nodes[-1][1]) - hw))
    pts.append((float(x1), float(nodes[-1][1]) + hw))
    pts += [(float(x), float(y) + hw) for x, y in reversed(nodes)]
    pts.append((float(x0), float(nodes[0][1]) + hw))
    return boxgen._clean(np.asarray(pts, dtype=float))


def _spacer_loop(y_lo: float, y_hi: float, slots, t: float, rail_w: float):
    """The closed contour of one spacer and its slots, as it is cut from the sheet.

    The spacer is a strip `y_hi - y_lo` long and three sheets thick that stands at the
    end of the rails and holds them apart. Every slot is a rectangle through which the
    end of a rail passes as a tab: the rail is `rail_w` wide and `t` thick, the slot
    `FIT` wider on both counts, at the height of the rail. The contour runs counter
    clockwise, the slots clockwise."""
    h = 3.0 * t
    loop = np.ascontiguousarray(np.array([[0.0, 0.0], [y_hi - y_lo, 0.0],
                                          [y_hi - y_lo, h], [0.0, h]], dtype=float))
    holes = []
    for y in slots:
        u = float(y) - y_lo
        a = u - 0.5 * (rail_w + FIT)
        b = u + 0.5 * (rail_w + FIT)
        c = 1.5 * t - 0.5 * (t + FIT)
        d = 1.5 * t + 0.5 * (t + FIT)
        holes.append(np.ascontiguousarray(np.array([[a, c], [a, d], [b, d], [b, c]],
                                                   dtype=float)))
    return loop, holes


# --------------------------------------------------------------------------
#  the xylophone
# --------------------------------------------------------------------------

def xylophone(low="C5", count=8, scale="major", material="birch plywood", speed=None,
              t=6.0, width=30.0, spare=1.0, pin=4.0, gap=4.0) -> dict:
    """The xylophone for the laser or the mill, cut from one sheet of `t` millimetres.

    `low` is the lowest note, written like C5 or F#4, from C3 to B7; `count` bars run up
    from it over the `scale` - "major", "pentatonic" or "chromatic". `material` is one of
    MATERIALS; `speed`, 500 to 6000 metres per second, takes a measured speed of sound
    instead of the material, and 0 or None takes the material. `width` is the width of a
    bar, `spare` the length every bar is cut longer than it rings, `pin` the diameter of
    the pins that hold the bars and `gap` the room between two bars.

    The result is `{"panels", "parts", "cut", "engrave", "bars", "size", "note"}`:

    - "panels": the parts as boxgen panels, in their place in the instrument - the bars
      from the long to the short, the two rails and the two spacers - for the 3D preview;
    - "parts": the same parts flat, laid out on the worksheet, with the name of every
      part, its contour, its holes and the engraving on it;
    - "cut": every loop of that layout, so a worksheet can put it on the cut layer;
    - "engrave": every loop of the engraving of that layout, for the engrave layer;
    - "bars": the bars from the long to the short, every one with its note, its
      frequency in hertz, the length it is cut to and its two nodes along the bar;
    - "size": the (width, depth, height) of the instrument in millimetres;
    - "note": one line about how the bars are cut and tuned.
    """
    count = int(count)
    t, width = float(t), float(width)
    spare, pin, gap = float(spare), float(pin), float(gap)
    mat = str(material or "").strip()
    kind = str(scale or "major").strip().lower()
    key = next((k for k in MATERIALS if k.lower() == mat.lower()), None)
    if key is None:
        raise ValueError(tr("The material is birch plywood, hardwood (maple), MDF or acrylic."))
    if kind not in SCALES:
        raise ValueError(tr("The scale is major, pentatonic or chromatic."))
    if not COUNT_MIN <= count <= COUNT_MAX:
        raise ValueError(tr("A xylophone has between {lo} and {hi} bars.")
                         .format(lo=COUNT_MIN, hi=COUNT_MAX))
    if not T_MIN <= t <= T_MAX:
        raise ValueError(tr("The sheet is between {lo} and {hi} mm thick.")
                         .format(lo=f"{T_MIN:g}", hi=f"{T_MAX:g}"))
    if not WIDTH_MIN <= width <= WIDTH_MAX:
        raise ValueError(tr("A bar is between {lo} and {hi} mm wide.")
                         .format(lo=f"{WIDTH_MIN:g}", hi=f"{WIDTH_MAX:g}"))
    if not PIN_MIN <= pin <= PIN_MAX:
        raise ValueError(tr("A pin is between {lo} and {hi} mm across.")
                         .format(lo=f"{PIN_MIN:g}", hi=f"{PIN_MAX:g}"))
    if speed is None:
        c = 0.0
    else:
        c = float(speed)
        if c != 0.0 and not SPEED_MIN <= c <= SPEED_MAX:
            raise ValueError(tr("The measured speed of sound is between {lo} and {hi} m/s, "
                                "or 0 to take the material.")
                             .format(lo=f"{SPEED_MIN:g}", hi=f"{SPEED_MAX:g}"))
    if c <= 0.0:
        c = math.sqrt(MATERIALS[key][0] / MATERIALS[key][1])

    # the bars, from the long to the short: every one cut `spare` longer than it rings
    bars = []
    for name, freq in _scale_notes(low, count, kind):
        length = _bar_length(t, c, freq) + spare
        bars.append({"note": name, "freq": freq, "length": length,
                     "nodes": [NODE * length, length - NODE * length]})
    longest = max(b["length"] for b in bars)
    shortest = min(b["length"] for b in bars)
    if longest > BAR_MAX:
        raise ValueError(tr("The lowest note needs a bar longer than 600 mm: start higher "
                            "or use a thicker sheet"))
    if shortest < SHORT_RATIO * width:
        raise ValueError(tr("The highest note gives a bar too short to ring well: start "
                            "lower or use fewer bars"))

    # the row of bars, the rails under it and the spacers at its ends
    row_w = count * width + (count - 1) * gap    # the row of bars, end to end
    rail_w = 2.0 * pin + RAIL_ROOM               # the rails: room beside every pin
    xs = [i * (width + gap) + 0.5 * width for i in range(count)]   # the middle of a bar
    x0 = -(2.0 * t + END_GAP)                    # the ends of the rails, in the spacers
    x1 = row_w + 2.0 * t + END_GAP

    panels = []
    for i, b in enumerate(bars):
        loop = np.ascontiguousarray(np.array([[0.0, 0.0], [width, 0.0],
                                              [width, b["length"]], [0.0, b["length"]]],
                                             dtype=float))
        holes = (boxgen._hole_circle(0.5 * width, b["nodes"][0], pin + 1.0)
                 + boxgen._hole_circle(0.5 * width, b["nodes"][1], pin + 1.0))
        panels.append(boxgen.HoledPanel(PANEL_LABELS["bar"],
                                        VPath(loop, True, filled=True),
                                        boxgen._matrix(boxgen.X, boxgen.Y, boxgen.Z,
                                                       (i * (width + gap), 0.0, t + LIFT)),
                                        t, {}, holes))
    for k in (0, 1):
        nodes = [(x, b["nodes"][k]) for x, b in zip(xs, bars)]
        loop = _rail_loop(nodes, x0, x1, rail_w)
        holes = []
        for x, b in zip(xs, bars):
            holes += boxgen._hole_circle(x, b["nodes"][k], pin)
        panels.append(boxgen.HoledPanel(PANEL_LABELS["rail"],
                                        VPath(loop, True, filled=True),
                                        boxgen._matrix(boxgen.X, boxgen.Y, boxgen.Z,
                                                       (0.0, 0.0, 0.0)), t, {}, holes))
    for x_pl, b in ((-(t + END_GAP), bars[0]), (row_w + END_GAP, bars[-1])):
        y_lo = min(b["nodes"]) - rail_w
        y_hi = max(b["nodes"]) + rail_w
        loop, holes = _spacer_loop(y_lo, y_hi, b["nodes"], t, rail_w)
        panels.append(boxgen.HoledPanel(PANEL_LABELS["spacer"],
                                        VPath(loop, True, filled=True),
                                        boxgen._matrix(boxgen.Y, boxgen.Z, boxgen.X,
                                                       (x_pl, y_lo, -t)), t, {}, holes))

    # the engraving of every bar: its note name, in the middle of the bar
    engraving = []
    for b in bars:
        mid = np.array([0.5 * width, 0.5 * b["length"]], dtype=float)
        engraving.append([np.ascontiguousarray(L + mid, dtype=float)
                          for L in _note_loops(b["note"], width)])
    engraving += [[] for _ in panels[count:]]    # the rails and the spacers stay plain

    # the flat parts, laid out in rows on the worksheet
    flat = [(p.name, np.asarray(p.points, dtype=float),
             [np.asarray(h, dtype=float) for h in getattr(p, "holes", ())],
             engr) for p, engr in zip(panels, engraving)]
    boxes = [(q.min(axis=0), q.max(axis=0)) for _name, q, _holes, _engr in flat]
    cut, engrave, parts = [], [], []
    for (name, loop, holes, engr), shift in zip(flat, egg_crate._arrange(boxes, CUT_GAP,
                                                                        per_row=CUT_ROW)):
        part = {"name": name,
                "loop": np.ascontiguousarray(loop + shift),
                "holes": [np.ascontiguousarray(q + shift) for q in holes],
                "engrave": [np.ascontiguousarray(q + shift) for q in engr]}
        parts.append(part)
        cut.append(part["loop"])
        cut += part["holes"]
        engrave += part["engrave"]

    # the size of the instrument: the row of bars, the rails and the spacers around it
    y_lo = min(0.0, min(b["nodes"][0] for b in bars) - rail_w)
    y_hi = max(longest, max(b["nodes"][1] for b in bars) + rail_w)
    note = tr("Bars from {a} to {b} mm, cut a little long: sand the ends to tune up. "
              "Lay felt about {lift} mm thick on the rails under the bars").format(
        a=f"{round(shortest, 1):g}", b=f"{round(longest, 1):g}", lift=f"{LIFT:g}")
    return {"panels": panels, "parts": parts, "cut": cut, "engrave": engrave,
            "bars": bars, "size": (x1 - x0, y_hi - y_lo, 3.0 * t + LIFT), "note": note}