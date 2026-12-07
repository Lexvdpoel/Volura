"""The air of a port, run: the grid of ``port_flow`` at the port of a cabinet.

``port_flow`` solves a grid and says nothing about which grid a cabinet wants, how hard it has
to be driven or what a picture is made of. This is that: the port of a ``speaker_box`` design as
the bore of it, its length and the widening of its ends, driven at the tuning of the box with
the force that makes the air move as fast as it really moves at the power of the design - and a
run that finds that force by measuring the port it has just built.

**The speed a port is driven to.** ``speaker_box.port_of`` works out the peak air speed of the
port at the power of the design: the largest of it over the whole response curve, which for a
vented box sits near the tuning and a little below it, where the box stops loading the port.
That number is the target here - the run is driven at fb and its force is scaled until the peak
speed on the axis in the middle of the bore lands on it, within a tenth of it, which is as near
as a picture has to be.

**What the picture is.** The solver works on a slot: the port is two parallel walls the diameter
apart, which for a round port is the plane through its axis. The force of the drive is a uniform
acceleration of the air of the whole grid - the pressure the box puts on the port - and not a
speed handed in at one end, so the air of the box and of the room moves with it. What the bore
does to that air, where it speeds up and where it lets go of the wall, is the thing to look at.

No Qt in this file: the window that draws a run lives in ``port_flow_window``, and a test can run
a port without one.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import speaker_box as sb
from .i18n import tr
from .port_flow import port_domain

#: the cells a picture of a port is drawn with over its diameter
CELLS_ACROSS = 24
#: the periods a run works through before it reads the speed of the port. A run that starts from
#: rest spends ten periods on its start; one that starts with the air of the port already moving
#: the way the swing asks is near its end after three
WARMUP_PERIODS = 3
#: how often the force of a run may be scaled before the run is taken as it is
ATTEMPTS = 4
#: the peak a run takes as the target, as a fraction of it
TOLERANCE = 0.10
#: what the peak of a port is of the speed ``a / omega`` asks for, before a run measures it. The
#: air of a slot at the Womersley number of a port moves a little faster than that, and a port
#: with flared ends a good deal faster, so this is a guess and the run corrects it
GUESS = 1.2


def port_shape(design) -> dict:
    """The port of a design as the numbers a grid is made of: millimetres, hertz, m/s.

    ``speaker_box.port_of`` says what the port of a cabinet is; this says what of it a grid can
    hold. A round port is its bore and, when it is printed, the widening of its ends: the
    straight part between the two flares is the length of the bore and the radius of each flare
    is what ``port_of`` calls ``grow``. A slot or a corner port has no flare of its own, and what
    a grid is made of is the narrow side of its mouth - the gap the air has to pass - over the
    whole length of it.
    """
    port = sb.port_of(design)
    flare = port.get("flare") or {}
    if design.port_kind == "round":
        diameter = float(port["diameter"])
        length = float(flare.get("middle", port["lphys"]))
        grow = float(flare.get("grow", 0.0))
    else:
        diameter = min(float(port["width"]), float(port["height"]))
        length = float(port["lphys"])
        grow = 0.0
    return {"kind": str(port["kind"]), "label": str(port["label"]),
            "count": int(port["count"]), "area_mm2": float(port["area"]),
            "diameter_mm": diameter, "length_mm": length, "flare_mm": grow,
            "fb": float(design.fb), "velocity": float(port["velocity"])}


@dataclass(frozen=True)
class Frame:
    """One picture of a run: when it is taken, where in the swing it is, and the two fields a
    window can draw of it - the speed in m/s and the vorticity in 1/s, each a (ny, nx) array with
    row 0 at the bottom and the wall cells at 0."""

    time_ms: float
    phase: float
    speed: np.ndarray
    vorticity: np.ndarray


class PortRun:
    """The air of one port of a cabinet, on the grid of ``port_flow``.

    The grid is built from the port of the design - its bore, its length, the flare of its ends -
    with the cells a picture is drawn with over the diameter, and it is driven at the tuning of
    the box with a force that swings. :meth:`calibrate` finds the size of that force: it works the
    port through a few periods, reads the peak speed on the axis in the middle of the bore and
    scales the force by what it read, until the peak is the speed the design asks for.

    After that the run is a port that moves like the port of the cabinet, and :meth:`frames`
    hands out its pictures. Everything here is physical - metres, seconds, m/s - and nothing here
    touches Qt, so a window and a test use the same run.
    """

    def __init__(self, design, cells_across: int = CELLS_ACROSS, nu: float = None):
        shape = port_shape(design)
        self.shape = shape
        self.design = design
        self.fb = shape["fb"]
        self.target = shape["velocity"]
        self.diameter = shape["diameter_mm"]
        self.length = shape["length_mm"]
        self.flare = shape["flare_mm"]
        if not math.isfinite(self.target) or self.target <= 0.0:
            raise ValueError(tr("The port of this cabinet moves no air at its power, so there "
                                "is no flow to watch."))
        self.grid = port_domain(self.diameter, self.length, flare_mm=self.flare,
                                cells_across=int(cells_across), u_ref=self.target, nu=nu)
        units = self.grid.units
        self.axis = self.grid.ny // 2                 # the row of the axis of the port
        front = (self.diameter + self.flare) * 1e-3   # where the straight bore starts, in m
        self.col0 = int(round(front / units.dx))
        self.col1 = min(self.grid.nx - 1,
                        self.col0 + int(round(self.length * 1e-3 / units.dx)))
        self.period = max(1, int(round(1.0 / (self.fb * units.dt))))
        self.omega = 2.0 * math.pi * self.fb
        self.accel = 0.0          # m/s2, the force of the swing
        self.peak = 0.0           # m/s, the peak the last measurement read
        self.attempts = 0         # how often the force was scaled
        self.calibrated = False   # whether the peak is the target to within TOLERANCE

    def __repr__(self) -> str:
        return (f"<PortRun {self.shape['label']} {self.diameter:.0f} mm x {self.length:.0f} mm "
                f"at {self.fb:.1f} Hz, {self.grid.nx} x {self.grid.ny} cells>")

    # ------------------------------------------------------------------ the run
    def swing(self, accel: float):
        """Set the port swinging at a force of `accel` m/s2, with the air of the port already
        moving the way the swing asks of it.

        The air of a port at its tuning is close to the speed ``a / omega`` of the force that
        drives it, and a run that starts from rest spends its first periods on the start of that
        motion; starting on the swing itself leaves the periods for the port.
        """
        self.accel = float(accel)
        self.grid.fill(ux=-self.accel / self.omega)
        self.grid.drive(a=self.accel, freq=self.fb)
        return self

    def peak_speed(self, steps: int = 1) -> float:
        """m/s, the largest speed the axis of the port reaches in the next `steps` steps.

        A run that went unstable on the way ends here in the words of the solver instead of
        handing on a number that is not a number.
        """
        grid, peak = self.grid, 0.0
        cut = slice(self.col0, self.col1 + 1)
        for _ in range(max(1, int(steps))):
            grid.step(1)
            peak = max(peak, float(np.abs(grid.fields()[1][self.axis, cut]).max()))
        return peak

    def calibrate(self, report=None):
        """Scale the force until the peak speed of the port is the speed the design asks for.

        The first guess is the force that would move the air at ``target * omega`` - what a slot
        of the Womersley number of a port answers to within a few percent - taken a little short
        of it, because the losses of the port and the air around it make the real peak something
        else; a run works through :data:`WARMUP_PERIODS` periods, reads the peak of the axis in
        the middle of the bore and scales the force by what it read. The air answers very nearly
        in a straight line to its force, so one reading is nearly enough and the next one
        finishes it; after :data:`ATTEMPTS` of them the run is taken as it is and
        :attr:`calibrated` says so.
        """
        accel = self.target * self.omega / GUESS
        for attempt in range(1, ATTEMPTS + 1):
            self.attempts = attempt
            if report is not None:
                report(attempt / float(ATTEMPTS), tr("Calibrating the air in the port…"))
            self.swing(accel)
            self.grid.step(self.period * (WARMUP_PERIODS - 1))
            self.peak = self.peak_speed(self.period)
            if self.peak > 0.0 and abs(self.peak - self.target) <= TOLERANCE * self.target:
                self.calibrated = True
                return self
            if self.peak <= 0.0:
                raise RuntimeError(tr("The air of this port does not move at all, so there is "
                                      "nothing to calibrate the force to."))
            accel *= self.target / self.peak
        return self

    def frames(self, every: int = 1, count: int = None):
        """The pictures of a run: one every `every` steps, `count` of them, or as many as there
        are when `count` is None.

        Every picture carries the time in ms since the run began, the phase of the swing in
        radians, and the speed and the vorticity to draw. The grid keeps going between two
        pictures, so a window that draws one every few ticks shows the port at its own pace and
        never asks the solver for more of the run than it can draw.
        """
        grid = self.grid
        made = 0
        while count is None or made < count:
            grid.step(max(1, int(every)))
            _rho, ux, uy, vorticity = grid.fields()
            yield Frame(time_ms=grid.t * 1000.0,
                        phase=math.fmod(self.omega * grid.t, 2.0 * math.pi),
                        speed=np.hypot(ux, uy), vorticity=vorticity)
            made += 1