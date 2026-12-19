"""A cup, a bottle or a glass on a rotary attachment: the flat worksheet as a curved job.

A rotary turns the object while the laser stays where it is, and the worksheet stays flat:
its Y direction (mm) is the **arc length on the surface of the object**, unrolled. There
are two of them. A **roller rotary** lays the object on two driven rollers, so one turn of
a roller moves the surface by pi x roller_d, whatever the diameter of the object. A
**chuck rotary** clamps the object and turns it with it, so one turn moves the surface by
pi x object_d. The rotary is plugged in place of the Y motor, or it drives an A axis.

The worksheet says millimetres of surface; the machine wants millimetres of Y or degrees
of A. `RotarySetup.factor` is that change, and `apply` puts it on the G-code of
`gcode.grbl_laser`:

  * **on the Y motor** the controller thinks in millimetres, and one turn of the motor is
    `mm_per_rotation` of Y travel as it is configured (40 mm for a 20-tooth GT2 pulley),
    with the gear ratio of the rotary - the steps per rotation of the roller or of the
    chuck - folded into that number. Machine Y = surface_y x mm_per_rotation / (pi x d),
    with d the roller diameter (roller) or the object diameter (chuck).
  * **on an A axis** the controller thinks in degrees: A = surface_y x 360 / (pi x d), the
    same d. The Y words disappear and A words take their place; X stays.

Arcs (G2/G3) are split into short lines before they are scaled, because a scaled arc is an
ellipse and no controller draws one; the lines stay within `CHORD_TOL` mm of it. Blocks in
relative mode (G91) are scaled the same way, since a distance scales like a position.

**The feed is not scaled.** The F words stay as they were written, so the feed is exact
for X moves and off by the factor for Y moves. With a roller whose `mm_per_rotation` is
near pi x roller_d the factor is near 1 and the difference is small; with anything else,
choose the speed of the layer for the slower of the two directions.

This module knows no Qt: it is plain text in and plain text out, like `volura/gcode.py`.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

from . import gcode
from .i18n import language, tr

#: the kinds of rotary and the axes they can drive
KINDS = ("roller", "chuck")
AXES = ("Y", "A")

#: the default of the Y axis: 40 mm per turn, a 20-tooth GT2 pulley
DEFAULT_MM_PER_ROTATION = 40.0

#: the default diameters, mm: the rollers of a roller rotary and a common cup
DEFAULT_ROLLER_D = 30.0
DEFAULT_OBJECT_D = 80.0

#: mm the lines of a split arc may stay off the arc they stand for
CHORD_TOL = 0.01

#: the ratio of the object diameter to the roller diameter below which the object rests
#: on the rollers instead of being held by them, and slips
MIN_ROLLER_GRIP = 1.2

_DECIMALS = gcode.DECIMALS

#: one G-code word: a letter and its number, as in "G1", "X10.5" or "Y-3"
_WORD = re.compile(r"([A-Za-z])([-+]?(?:\d+\.?\d*|\.\d+))")


def _num(value) -> str:
    """A coordinate of the G-code that comes out, as many decimals as `gcode` writes."""
    return f"{float(value):.{_DECIMALS}f}"


def mm(value) -> str:
    """A millimetre as a warning or a hint says it: a tenth is enough to see the problem,
    with the decimal comma of the language that has one (94,2 in Dutch)."""
    text = f"{float(value):.1f}"
    return text.replace(".", ",") if language() == "nl" else text


def _g(value) -> str:
    """A diameter in the header comment: 30, not 30.000."""
    return f"{float(value):g}"


# --------------------------------------------------------------------------
#  the setup
# --------------------------------------------------------------------------

@dataclass
class RotarySetup:
    """A rotary attachment and the way it is wired to the controller.

    `kind` is "roller" (the object lies on two driven rollers, `roller_d` is their
    diameter) or "chuck" (the object is clamped and turned, `object_d` is its diameter).
    `axis` is "Y" - the rotary replaces the Y motor, so the machine still thinks in
    millimetres - or "A", where it thinks in degrees. `mm_per_rotation` is what the Y axis
    travels per motor revolution as it is configured, with the gear ratio of the rotary
    folded in; it counts only on the Y axis.
    """

    kind: str = "roller"
    axis: str = "Y"
    mm_per_rotation: float = DEFAULT_MM_PER_ROTATION
    roller_d: float | None = None
    object_d: float = DEFAULT_OBJECT_D

    def __post_init__(self):
        self.kind = str(self.kind).strip().lower()
        self.axis = str(self.axis).strip().upper()
        if self.kind not in KINDS:
            raise ValueError(tr("A rotary is a roller or a chuck; {kind} is neither.")
                             .format(kind=self.kind))
        if self.axis not in AXES:
            raise ValueError(tr("A rotary drives the Y axis or an A axis; {axis} is neither.")
                             .format(axis=self.axis))
        self.mm_per_rotation = float(self.mm_per_rotation)
        if not self.mm_per_rotation > 0.0:
            raise ValueError(tr("The Y axis needs more than zero millimetres per rotation."))
        self.object_d = float(self.object_d)
        if not self.object_d > 0.0:
            raise ValueError(tr("The diameter of the object must be more than zero mm."))
        if self.kind == "roller":
            if self.roller_d is None:
                raise ValueError(tr("A roller rotary needs the diameter of its rollers."))
            self.roller_d = float(self.roller_d)
            if not self.roller_d > 0.0:
                raise ValueError(tr("The diameter of the rollers must be more than zero mm."))
        else:
            self.roller_d = None

    def drive_d(self) -> float:
        """The diameter the surface moves on: the rollers of a roller, the object of a chuck."""
        return float(self.roller_d) if self.kind == "roller" else self.object_d

    def circumference(self) -> float:
        """How much of the worksheet fits around the object once, mm: pi x object diameter."""
        return math.pi * self.object_d

    def factor(self) -> float:
        """What the machine does for one millimetre of the worksheet.

        Millimetres of Y on the Y axis, degrees of A on an A axis; the diameter it turns
        on is the one of `drive_d`, since it is that surface the object moves over.
        """
        turns = math.pi * self.drive_d()
        return (self.mm_per_rotation if self.axis == "Y" else 360.0) / turns

    def header(self) -> str:
        """The comment that says in the G-code what this job is: the rotary and the factor."""
        roller = f"roller {_g(self.roller_d)} mm, " if self.kind == "roller" else ""
        return ("; rotary: {kind} on {axis}, {roller}object {object_d} mm, factor {factor}"
                .format(kind=self.kind, axis=self.axis, roller=roller,
                        object_d=_g(self.object_d), factor=f"{self.factor():.3f}"))


def _as_setup(setup) -> RotarySetup | None:
    """`setup` as a `RotarySetup`, a dict of its fields, or None when there is no rotary."""
    if setup is None or setup is False:
        return None
    if isinstance(setup, RotarySetup):
        return setup
    if isinstance(setup, dict):
        return RotarySetup(kind=setup.get("kind", "roller"), axis=setup.get("axis", "Y"),
                           mm_per_rotation=setup.get("mm_per_rotation", DEFAULT_MM_PER_ROTATION),
                           roller_d=setup.get("roller_d"),
                           object_d=setup.get("object_d", DEFAULT_OBJECT_D))
    raise TypeError(tr("A rotary is a RotarySetup or the fields of one, not {kind}.")
                    .format(kind=type(setup).__name__))


def setup_of(options) -> RotarySetup | None:
    """The rotary of an export options dict, or None when that export has no rotary."""
    return _as_setup((options or {}).get("rotary"))


# --------------------------------------------------------------------------
#  what the drawing and the rotary say of each other
# --------------------------------------------------------------------------

def drawing_bounds(drawing) -> tuple[float, float, float, float] | None:
    """The bounding box of the paths of a drawing as (x0, y0, x1, y1); None without points."""
    xs, ys = [], []
    for path in getattr(drawing, "paths", ()) or ():
        pts = np.asarray(path.pts, dtype=float)
        if len(pts):
            xs.append(float(pts[:, 0].min()))
            ys.append(float(pts[:, 1].min()))
            xs.append(float(pts[:, 0].max()))
            ys.append(float(pts[:, 1].max()))
    if not xs:
        return None
    return min(xs), min(ys), max(xs), max(ys)


def check(drawing_bounds, setup) -> list[str]:
    """What is wrong with a drawing on this rotary, as the warnings of the dialog (tr).

    `drawing_bounds` is the (x0, y0, x1, y1) box of the drawing, or None when it has no
    points; its height is what wraps around the object. An empty list means the drawing
    and the rotary go together as far as Volura can tell.
    """
    setup = _as_setup(setup)
    out: list[str] = []
    if drawing_bounds is not None:
        height = float(drawing_bounds[3]) - float(drawing_bounds[1])
        around = setup.circumference()
        if height > around + 1e-6:
            out.append(tr("the drawing wraps around more than once: {h} mm on a circumference "
                          "of {c} mm").format(h=mm(height), c=mm(around)))
    if setup.kind == "roller" and setup.object_d < setup.drive_d() * MIN_ROLLER_GRIP:
        out.append(tr("the object is barely bigger than the rollers: it may slip"))
    return out


# --------------------------------------------------------------------------
#  the arcs, split into lines
# --------------------------------------------------------------------------

def _arc_centre(x0, y0, x1, y1, i, j, r, cw):
    """The centre and the radius of an arc as (cx, cy, radius), or None for a straight line.

    The centre comes from the I and J offsets of the start or from the radius R, of which
    GRBL takes the smaller arc when R is positive and the larger one when it is negative.
    """
    tau = 2.0 * math.pi
    if i is not None and j is not None:
        cx, cy = x0 + float(i), y0 + float(j)
        return cx, cy, math.hypot(x0 - cx, y0 - cy)
    signed = 0.0 if r is None else float(r)
    radius = abs(signed)
    dx, dy = x1 - x0, y1 - y0
    d = math.hypot(dx, dy)
    if radius <= 0.0 or d <= 0.0 or d > 2.0 * radius:
        return None                        # no radius, or a chord no radius can span
    h = math.sqrt(max(0.0, radius * radius - (d / 2.0) ** 2))
    mx, my = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    smaller = signed >= 0.0                # a positive R is the smaller arc of the two
    first = None
    for sign in (1.0, -1.0):
        cx, cy = mx - sign * h * dy / d, my + sign * h * dx / d
        a0 = math.atan2(y0 - cy, x0 - cx)
        a1 = math.atan2(y1 - cy, x1 - cx)
        sweep = -((a0 - a1) % tau) if cw else ((a1 - a0) % tau)
        if first is None:
            first = (cx, cy)
        if (abs(sweep) <= math.pi) == smaller:
            return cx, cy, math.hypot(x0 - cx, y0 - cy)
    # a half circle: both centres are one and the same, and both arcs are as large
    return first[0], first[1], math.hypot(x0 - first[0], y0 - first[1])


def arc_points(x0, y0, x1, y1, i=None, j=None, r=None, cw=True, tol=CHORD_TOL) -> list:
    """An arc from (x0, y0) to (x1, y1) as the points of the lines that stand in its place.

    The last point is the end of the arc; the lines between stay within `tol` mm of it,
    which is what a controller that only knows straight lines needs. Without a centre -
    neither I and J nor a radius R - the arc is the straight line to its end, as GRBL
    makes of a block it cannot follow either.
    """
    x0, y0, x1, y1 = float(x0), float(y0), float(x1), float(y1)
    if abs(x1 - x0) < 1e-12 and abs(y1 - y0) < 1e-12:
        return []
    centre = _arc_centre(x0, y0, x1, y1, i, j, r, cw)
    if centre is None:
        return [(x1, y1)]
    cx, cy, radius = centre
    if radius <= 0.0:
        return [(x1, y1)]
    a0 = math.atan2(y0 - cy, x0 - cx)
    a1 = math.atan2(y1 - cy, x1 - cx)
    sweep = -((a0 - a1) % (2.0 * math.pi)) if cw else ((a1 - a0) % (2.0 * math.pi))
    if abs(sweep) < 1e-12:
        return [(x1, y1)]
    # a chord of a circle of radius R stays within tol of the arc when the angle is at
    # most 2 x acos(1 - tol / R); a radius smaller than tol takes the whole circle
    step = 2.0 * math.acos(min(1.0, max(-1.0, 1.0 - tol / radius)))
    n = max(1, int(math.ceil(abs(sweep) / step))) if step > 0.0 else 1
    return [(cx + radius * math.cos(a0 + sweep * k / n),
             cy + radius * math.sin(a0 + sweep * k / n)) for k in range(1, n + 1)]


# --------------------------------------------------------------------------
#  the G-code
# --------------------------------------------------------------------------

def _code_and_comment(line: str) -> tuple[str, str]:
    """One line as (code, comment): from a ";" on, and a line in parentheses, is a comment."""
    text = str(line)
    at = text.find(";")
    if at >= 0:
        return text[:at], text[at:]
    if text.lstrip().startswith("("):
        return "", text
    return text, ""


def _words(code: str) -> dict:
    """The words of a line as {letter: value}, in upper case."""
    return {m.group(1).upper(): float(m.group(2)) for m in _WORD.finditer(code)}


def _word(code: str, letter: str) -> str | None:
    """One word of a line as it was written, so that F and S stay exactly as they were."""
    for m in _WORD.finditer(code):
        if m.group(1).upper() == letter:
            return m.group(0)
    return None


def _scaled_line(code: str, setup: RotarySetup) -> str:
    """One motion line: its Y word times the factor, or an A word in its place."""
    factor = setup.factor()
    if setup.axis == "Y":
        return _WORD.sub(lambda m: m.group(0) if m.group(1).upper() != "Y"
                         else f"Y{_num(float(m.group(2)) * factor)}", code)
    seen_a = any(m.group(1).upper() == "A" for m in _WORD.finditer(code))
    out = _WORD.sub(lambda m: m.group(0) if m.group(1).upper() != "Y" else
                    ("" if seen_a else f"A{_num(float(m.group(2)) * factor)}"), code)
    return " ".join(out.split())


def _arc_lines(code: str, comment: str, setup: RotarySetup, cw: bool,
               x0, y0, x1, y1, vals: dict, relative: bool = False) -> list[str]:
    """One G2/G3 block as the lines that follow the arc it stands for.

    In relative mode (G91) every line says how far it goes from the end of the one before,
    as the controller reads it there.
    """
    pts = arc_points(x0, y0, x1, y1, vals.get("I"), vals.get("J"), vals.get("R"), cw=cw)
    if not pts:
        pts = [(x1, y1)]
    keep = "".join(f" {word}" for word in (_word(code, "F"), _word(code, "S")) if word)
    out = []
    px0, py0 = float(x0), float(y0)
    for k, (px, py) in enumerate(pts):
        wx, wy = (px - px0, py - py0) if relative else (px, py)
        px0, py0 = px, py
        head = f"G1 X{_num(wx)} Y{_num(wy)}" if k == 0 else f"X{_num(wx)} Y{_num(wy)}"
        out.append(_scaled_line(head + keep, setup) + (comment if k == 0 else ""))
    return out


def apply(text, setup) -> str:
    """The G-code of a flat worksheet as the G-code of the rotary: Y scaled, or A in place.

    Every Y word of a motion block - a G0 or G1, an arc, or a line that only continues
    the motion that is already on - is multiplied by `setup.factor` on the Y axis, or is
    written as an A word in degrees on an A axis. The other words go as they are: X stays,
    and the F and S words and the comments are left alone, which is why the feed is no
    longer exact for the Y moves (see the module docstring). Blocks in relative mode
    (G91) are scaled the same way. The lines that move nothing - M5, S0, G21, the header -
    come back unchanged, and the comment of `setup.header` stands in front of the text.
    """
    setup = _as_setup(setup)
    if setup is None:
        return str(text)
    out: list[str] = []
    x = y = 0.0
    absolute = True
    mode = 1
    for raw in str(text).splitlines():
        code, comment = _code_and_comment(raw)
        vals = _words(code)
        g = vals.get("G")
        if g in (90.0, 91.0):
            absolute = (g == 90.0)
        elif g in (0.0, 1.0, 2.0, 3.0):
            mode = int(g)
        if "X" not in vals and "Y" not in vals:
            out.append(raw)
            continue
        if absolute:
            tx, ty = vals.get("X", x), vals.get("Y", y)
        else:
            tx, ty = x + vals.get("X", 0.0), y + vals.get("Y", 0.0)
        if mode in (2, 3):
            out += _arc_lines(code, comment, setup, mode == 2, x, y, tx, ty, vals,
                              relative=not absolute)
        else:
            out.append(_scaled_line(code, setup) + comment)
        x, y = tx, ty
    return "\n".join([setup.header()] + out) + "\n"


def laser_gcode(drawing, s_max=1000, dynamic=True, pictures=(), setup=None) -> str:
    """The worksheet as G-code for a GRBL laser, with the rotary when the export has one.

    The one place where the export of a file and the job of the laser window ask
    `gcode.grbl_laser` and put the rotary on top of it, so that the two can never drift
    apart; `pictures` come from the caller (`sheet_image.pictures_of`), because this
    module knows no Qt and so cannot read the PNG of a path itself.
    """
    text = gcode.grbl_laser(drawing, s_max=s_max, dynamic=dynamic, pictures=list(pictures or ()))
    setup = _as_setup(setup)
    return text if setup is None else apply(text, setup)