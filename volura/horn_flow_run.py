"""The air of a folded horn, run: the grid of ``port_flow`` through the folds of its cabinet.

``port_flow`` solves a grid and says nothing about which grid a horn wants, how hard it has to be
driven or what a picture is made of. This is that: the boards of a ``speaker_horn`` cabinet cut
open along the plane through the middle of its width - the section the side view already draws -
as the solid mask of a grid, with the free air in front of the mouth so the air has somewhere to
go, and a run that drives the air at the low corner of the horn and finds the force of the swing
by measuring the horn it has just built.

**What the picture is.** A folded horn is a tower of folds with the chamber of the cone at one
end and the mouth in the baffle at the other, and the plane through the middle of the width cuts
every one of them in one picture: the shelves and the panels as the boards they are, the folds as
the channels between them, and the mouth as the gap it is in the front. The grid keeps that
section and pads it with a third of the cabinet depth of free air in front of the mouth, open at
the far side, so the air that leaves the mouth leaves the grid instead of pressing on a wall.

**The force of the drive.** The cone presses on the air of its chamber and that pressure runs the
path; the solver takes a force the way ``port_flow_run`` takes it for a port - a swinging
acceleration of the air of the whole grid - and the boards route it along the folds. The run is
driven at the corner the horn plays down to (``speaker_horn.bandwidth``'s ``f3``) and its force is
scaled until the peak speed in the chamber of the cone lands on the speed the design reaches in
the throat at its power - within a fraction of it, which is as near as a picture has to be. Where
the design gives no throat speed the run works with a modest one of its own.

No Qt in this file: the window that draws a run lives in ``port_flow_window`` (``HornFlowDialog``),
and a test can run a horn without one.
"""
from __future__ import annotations

import math

import numpy as np

from . import speaker_horn as sh
from .i18n import tr
from .port_flow import Grid, MAX_CELLS
from .port_flow_run import Frame
from .section import cap_triangles

#: the cells a picture of a horn is drawn with, at the most: as many as the cabinet can pay for
#: while the run still steps fast enough to watch. A grid near ``MAX_CELLS`` would step at a pace
#: no animation survives, and the cells of a folded horn are set by the boards around the folds,
#: not by a duct that has to be resolved
ANIM_CELLS = 60000
#: the cells a picture may be drawn with, in millimetres, from the finest that is worth stepping
#: to the coarsest a cabinet can be given
CELLS_MM = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0,
            30.0, 40.0, 50.0, 60.0, 80.0, 100.0)
#: the free air in front of the mouth, as a fraction of the cabinet depth: the air that leaves
#: the mouth needs room to leave into
MOUTH_AIR = 1.0 / 3.0
#: the periods a run works through before it reads the speed of the throat. The air of a horn
#: starts from rest and the chamber rings a little, so the first periods are the start of it
WARMUP_PERIODS = 2
#: how often the force of a run may be scaled before the run is taken as it is
ATTEMPTS = 4
#: the peak a run takes as the target, as a fraction of it
TOLERANCE = 0.15
#: what the first swing of a run is of the speed ``a / omega`` asks for. The air of a horn
#: answers a force with several times that speed - the force presses on the whole grid and the
#: boards route it along the folds, where the port of ``port_flow_run`` stands close to it - so
#: the first swing is a gentle push that only measures how much the air answers, and the run
#: aims the next one at the target with what it read.
GUESS = 32.0
#: m/s, the speed a horn is driven at when the design gives no throat speed of its own
DEFAULT_THROAT_MS = 5.0


def horn_shape(design) -> dict:
    """The horn of a design as the numbers a grid is made of: millimetres, hertz, m/s.

    ``speaker_horn`` works the horn out; this says what of it a grid is made of: the corner the
    horn plays down to (``bandwidth``'s ``f3`` of the design as it is built, and its ``fc`` when
    that comes to no number) and the peak speed of the air in the throat at the power of the
    design, which is the speed the run is driven to. A cabinet that cannot be built says so here,
    in the words of ``speaker_horn.CannotFit``, before a window opens on it.
    """
    cab = sh.cabinet(design)
    d = cab["design"]
    fb = float(sh.bandwidth(d)["f3"])
    if not math.isfinite(fb) or fb <= 0.0:
        fb = float(d.fc)
    if not math.isfinite(fb) or fb <= 0.0:
        raise ValueError(tr("This horn has no corner to drive it at, so there is no flow to "
                            "watch."))
    throat = sh.response(d.driver, d, freqs=[fb])["throat_ms"]
    want = float(np.asarray(throat, dtype=float).ravel()[0])
    velocity = want if math.isfinite(want) and want > 0.0 else DEFAULT_THROAT_MS
    p = cab["plan"]
    return {"kind": str(d.horn), "label": sh.kind_label(str(d.horn)), "fb": fb,
            "velocity": velocity, "length_mm": float(p["path"]),
            "mouth_h_mm": float(p["mouth_h"]),
            "cabinet_mm": tuple(float(v) for v in cab["inner"])}


def cell_for(design, cells: int = ANIM_CELLS) -> float:
    """The cell in millimetres a picture of this horn is drawn with.

    The cabinet says the cell: the grid spans the depth of the cabinet with the free air in front
    of its mouth over its whole height, and the cell is the finest of :data:`CELLS_MM` that keeps
    the grid under ``cells`` - and, as ``port_flow`` asks of every grid, under
    :data:`MAX_CELLS`. The room is the smaller of the two, because a grid at that limit would step
    too slowly to animate; a bigger cabinet therefore gets a bigger cell, and the picture keeps
    the folds it is there to show.
    """
    cab = sh.cabinet(design)
    _W, D, H = cab["inner"]
    t = cab["thickness"]
    span_y = D + 2.0 * t + MOUTH_AIR * D
    span_z = H + 2.0 * t
    room = min(int(cells), int(0.85 * MAX_CELLS))
    for cell in CELLS_MM:
        nx = math.ceil(span_y / cell)
        ny = math.ceil(span_z / cell)
        if nx * ny <= room:
            return cell
    return CELLS_MM[-1]


def horn_section(design, cell_mm, cab: dict = None) -> tuple:
    """The side section of a folded horn as the solid mask of a Grid, and what is in it.

    The boards of the cabinet (``speaker_horn.cabinet_manifolds``, every hole cut clean through)
    are unioned and cut with the plane through the middle of the inner width - the plane the side
    view of a horn is drawn on - and that section is rasterised on cells of ``cell_mm``: True is
    wood. The grid is padded with free air in front of the mouth, a third of the cabinet depth, so
    the air that leaves the mouth has room to leave into; the far side of that air is the side a
    run opens.

    `info` carries what a run drives and watches: `throat`, the fluid cells of the fold the cone
    drives - the chamber band of the plan, at `drive_x` millimetres along the path - and `mouth`,
    the fluid cells of the opening in the baffle; beside them the cell in millimetres, the inner
    size of the cabinet, its thickness and where the grid stands (``y0_mm`` in front of the mouth,
    ``z0_mm`` at the bottom).
    """
    cab = cab if cab is not None else sh.cabinet(design)
    p, t = cab["plan"], cab["thickness"]
    W, D, H = cab["inner"]
    cell = float(cell_mm)
    if not math.isfinite(cell) or cell <= 0.0:
        raise ValueError(tr("The cell size must be a real number of millimetres, larger than 0."))
    boards = sh.cabinet_manifolds(design)
    wood = boards[0]
    for board in boards[1:]:
        wood = wood + board
    cut = cap_triangles(wood, "x", t + 0.5 * W)
    if not len(cut):
        raise ValueError(tr("The cut through the middle of this horn came out empty, so there "
                            "is no section to watch."))
    pad = MOUTH_AIR * D
    y_lo, z_lo = -pad, 0.0
    y_hi = max(float(np.max(cut[:, :, 1])), D + 2.0 * t)
    z_hi = max(float(np.max(cut[:, :, 2])), H + 2.0 * t)
    nx = max(3, int(math.ceil((y_hi - y_lo) / cell)))
    ny = max(3, int(math.ceil((z_hi - z_lo) / cell)))
    mask = np.zeros((ny, nx), dtype=bool)
    _rasterise(mask, cut[:, :, 1], cut[:, :, 2], y_lo, z_lo, cell)
    yc = y_lo + (np.arange(nx) + 0.5) * cell
    zc = z_lo + (np.arange(ny) + 0.5) * cell
    band = p["bands"][p["chamber_band"]]
    mouth = p["bands"][-1]
    v0 = float(mouth["z"] + 0.5 * (mouth["height"] - mouth["h"]))
    fluid = ~mask
    inside = (yc >= -1e-9)[None, :]                      # the cabinet, not the free air in front
    throat = (fluid & inside
              & ((zc >= band["z"] - 1e-9) & (zc <= band["z"] + band["height"] + 1e-9))[:, None])
    mouth_cells = (fluid & ((yc >= -1e-9) & (yc <= t + 1e-9))[None, :]
                   & ((zc >= v0 - 1e-9)
                      & (zc <= v0 + float(mouth["h"]) + 1e-9))[:, None])
    if not throat.any() or not mouth_cells.any():
        raise ValueError(tr("The cells of this picture are too coarse for the folds of this "
                            "horn, so there is no air of it to watch."))
    info = {"cell_mm": cell, "cabinet_mm": (float(W), float(D), float(H)),
            "thickness_mm": float(t), "throat": throat, "mouth": mouth_cells,
            "drive_x": float(p["drive_x"]), "chamber_band": int(p["chamber_band"]),
            "mouth_h_mm": float(mouth["h"]), "y0_mm": y_lo, "z0_mm": z_lo, "pad_mm": pad}
    return mask, info


def _rasterise(mask: np.ndarray, ys: np.ndarray, zs: np.ndarray,
               y0: float, z0: float, cell: float) -> None:
    """Mark the cells whose centre lies in one of the triangles of a cut, in place.

    `ys` and `zs` are the (n, 3) coordinates of the corners of the triangles in millimetres, the
    cut lying in the plane the mask is drawn on; a cell of the grid is wood when its centre is in
    one of them. A centre exactly on an edge of a triangle counts as inside, so boards that share
    a face leave no crack between them, and a triangle with no area at all is skipped.
    """
    ny, nx = mask.shape
    col = (ys - y0) / cell
    row = (zs - z0) / cell
    for i in range(len(col)):
        c, r = col[i], row[i]
        area = (c[1] - c[0]) * (r[2] - r[0]) - (r[1] - r[0]) * (c[2] - c[0])
        if abs(area) < 1e-9:
            continue
        c0, c1 = max(int(math.floor(c.min())), 0), min(int(math.ceil(c.max())) + 1, nx)
        r0, r1 = max(int(math.floor(r.min())), 0), min(int(math.ceil(r.max())) + 1, ny)
        if c1 <= c0 or r1 <= r0:
            continue
        cc = (np.arange(c0, c1) + 0.5)[None, :]
        rr = (np.arange(r0, r1) + 0.5)[:, None]

        def edge(ax, ay, bx, by):
            return (bx - ax) * (rr - ay) - (by - ay) * (cc - ax)

        e1 = edge(c[0], r[0], c[1], r[1])
        e2 = edge(c[1], r[1], c[2], r[2])
        e3 = edge(c[2], r[2], c[0], r[0])
        inside = (((e1 >= 0.0) & (e2 >= 0.0) & (e3 >= 0.0))
                  | ((e1 <= 0.0) & (e2 <= 0.0) & (e3 <= 0.0)))
        mask[r0:r1, c0:c1] |= inside


class HornRun:
    """The air of one folded horn, on the grid of ``port_flow``.

    The grid is the side section of the cabinet of the design - its boards, its folds, its
    chamber and the free air in front of its mouth - with the cells :func:`cell_for` picks for
    it, and it is driven at the corner the horn plays down to with a force that swings, the way
    :class:`port_flow_run.PortRun` drives a port. :meth:`calibrate` finds the size of that force:
    it works the horn through a few periods, reads the peak speed in the chamber the cone drives
    and scales the force by what it read, until the peak is the speed the throat of the design
    reaches at its power.

    After that the run is a horn that moves like the horn of the cabinet, and :meth:`frames`
    hands out its pictures in the frames ``port_flow_run`` and the window know. Everything here
    is physical - metres, seconds, m/s - and nothing here touches Qt, so a window and a test use
    the same run.
    """

    def __init__(self, design, cell_mm: float = None, nu: float = None):
        shape = horn_shape(design)
        self.shape = shape
        self.design = design
        self.fb = shape["fb"]
        self.target = shape["velocity"]
        self.cell = float(cell_mm) if cell_mm else cell_for(design)
        mask, info = horn_section(design, self.cell)
        self.info = info
        self.grid = Grid(mask.shape[1], mask.shape[0], dx=self.cell * 1e-3, nu=nu,
                         u_ref=self.target, mask=mask)
        self.grid.open_boundary("left")              # the free air in front of the mouth
        self.period = max(1, int(round(1.0 / (self.fb * self.grid.units.dt))))
        self.omega = 2.0 * math.pi * self.fb
        self.accel = 0.0          # m/s2, the force of the swing
        self.peak = 0.0           # m/s, the peak the last measurement read
        self.attempts = 0         # how often the force was scaled
        self.calibrated = False   # whether the peak is the target to within TOLERANCE

    def __repr__(self) -> str:
        return (f"<HornRun {self.shape['label']} {self.grid.nx} x {self.grid.ny} cells "
                f"at {self.fb:.1f} Hz>")

    # ------------------------------------------------------------------ the run
    def swing(self, accel: float):
        """Set the horn swinging at a force of `accel` m/s2 at its corner frequency.

        The air starts from rest here, unlike the port of ``port_flow_run``: the cone of a horn
        fills its chamber before the path rings, and a fill of the whole grid with one speed
        would start the air of every fold - which run both ways - already moving.
        """
        self.accel = float(accel)
        self.grid.drive(a=self.accel, freq=self.fb)
        return self

    def peak_speed(self, steps: int = 1) -> float:
        """m/s, the largest speed the chamber of the cone reaches in the next `steps` steps.

        A run that went unstable on the way ends here in the words of the solver instead of
        handing on a number that is not a number.
        """
        grid, peak, throat = self.grid, 0.0, self.info["throat"]
        for _ in range(max(1, int(steps))):
            grid.step(1)
            _rho, ux, uy, _vorticity = grid.fields()
            peak = max(peak, float(np.hypot(ux, uy)[throat].max()))
        return peak

    def calibrate(self, report=None):
        """Scale the force until the peak speed of the throat is the speed the design asks for.

        The first swing is the gentle push of :data:`GUESS`: the air of a horn answers a force
        with several times the speed ``a / omega`` asks for, so a swing aimed at the target from
        the start would run away before it is measured. The run works it through
        :data:`WARMUP_PERIODS` periods, reads the peak of the chamber the cone drives and scales
        the force by what it read; the air answers very nearly in a straight line to its force,
        so the second swing lands near the target and the ones after it finish it. After
        :data:`ATTEMPTS` of them the run is taken as it is and :attr:`calibrated` says so.
        """
        accel = self.target * self.omega / GUESS
        for attempt in range(1, ATTEMPTS + 1):
            self.attempts = attempt
            if report is not None:
                report(attempt / float(ATTEMPTS), tr("Calibrating the air in the horn…"))
            self.swing(accel)
            self.grid.step(self.period * WARMUP_PERIODS)
            self.peak = self.peak_speed(self.period)
            if self.peak > 0.0 and abs(self.peak - self.target) <= TOLERANCE * self.target:
                self.calibrated = True
                return self
            if self.peak <= 0.0:
                raise RuntimeError(tr("The air of this horn does not move at all, so there is "
                                      "nothing to calibrate the force to."))
            accel *= self.target / self.peak
        return self

    def frames(self, every: int = 1, count: int = None):
        """The pictures of a run: one every `every` steps, `count` of them, or as many as there
        are when `count` is None.

        Every picture carries the time in ms since the run began, the phase of the swing in
        radians, and the speed and the vorticity to draw - the frames of ``port_flow_run``, so
        the window that draws a port draws a horn the same way. The grid keeps going between two
        pictures, so a window that draws one every few ticks shows the horn at its own pace and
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