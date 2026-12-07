"""The air in the port of a vented box, solved on a two-dimensional grid.

No Qt in this file. The lumped model of ``speaker_box`` knows the mass and the losses of a
port but nothing about what the air does there: where it speeds up, where it lets go of the
wall at the ends, and where the jet of a port driven too hard starts to shed vortices. That
is what an animation of a port wants to show, and the only way to see it is to solve the
flow. This is that solver: a lattice Boltzmann method on the D2Q9 lattice with a
two-relaxation-time (TRT) collision, in numpy arrays and vectorised over the cells - there is
no loop over a cell here, only over the nine directions and over the steps.

**Why TRT and not BGK.** The air of a port at tuning frequency has a Reynolds number in the
thousands and a viscosity that is nearly nothing, so its relaxation time sits just above the
stability limit of 0.5 of the plain single-rate collision. TRT relaxes the symmetric part of
the populations at the rate that carries the viscosity and the antisymmetric part at a rate
of its own, chosen so that the product of the two - the magic parameter lambda of Ginzburg -
is 1/4. That damps the modes which make BGK blow up near 0.5, and it puts a straight wall
exactly halfway between the cells it runs between whatever the viscosity is.
``tests/test_port_flow.py`` checks this against the two flows that have a closed form:
Poiseuille between two walls, second order in the cell size, and Womersley's oscillating
channel for two Womersley numbers.

**The units.** A lattice is a grid of unit cells that advance unit time steps; the world is
metres and seconds. :func:`lattice_units` is the one place where the two are tied together:
a cell is `dx` metres across and the timestep follows from the speed a run has to carry, kept
under a Mach number of 0.1 above which the weak compressibility of the method starts to
show. Everything a :class:`Grid` is given and everything it hands back is physical. A picture
cannot afford the cells that the viscosity of real air would need, so a port is made with the
effective viscosity its grid can carry - :func:`effective_nu` - which keeps the shape of the
flow and thickens the vortices, the deal every flow animation makes.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .i18n import tr
from .speaker_air import DEFAULT as AIR

#: the nine directions of the D2Q9 lattice: rest, the four straight links, the four diagonals
EX = np.array((0, 1, 0, -1, 0, 1, -1, -1, 1), dtype=np.intp)
EY = np.array((0, 0, 1, 0, -1, 1, 1, -1, -1), dtype=np.intp)
#: the direction a link comes back from, which is what a bounce-back swaps it with
OPP = np.array((0, 3, 4, 1, 2, 7, 8, 5, 6), dtype=np.intp)
#: the weights of the equilibrium distribution (4/9 at rest, 1/9 straight, 1/36 diagonal);
#: the square of the lattice speed of sound
WEIGHT = np.array((4.0, 1.0, 1.0, 1.0, 1.0, 0.25, 0.25, 0.25, 0.25)) / 9.0
CS2 = 1.0 / 3.0
CS4 = 1.0 / 9.0

#: the Mach number a run is meant to stay under; the lattice sound speed is 1 / sqrt(3)
MA = 0.1
#: the relaxation times this solver agrees to work with: below the first the scheme is not
#: stable, above the second the air is a syrup and there is nothing to see in it
TAU_MIN = 0.505
TAU_MAX = 50.0

#: the relaxation time a port picture works with when it is not told a viscosity: real air on
#: the cells a port of a few centimetres is drawn with lands on 0.501, which nothing as
#: turbulent as a chuffing port leaves stable, so a picture works with an effective viscosity
TAU_ANIM = 0.55

#: the largest number of cells a grid may hold: a step reads and writes the nine populations
#: of every one of them, and an animation is drawn from every one of them
MAX_CELLS = 400000

#: the dynamic viscosity of air near 20 degrees, Pa s, and the kinematic viscosity of the
#: reference air of ``speaker_air`` (about 1.5e-5 m2/s), which a port is calculated with
MU_AIR = 1.81e-5
NU_AIR = MU_AIR / AIR.rho

#: the four sides of a grid as (the numpy axis of the normal, the sign pointing out of it)
SIDES = {"left": (1, -1), "right": (1, 1), "bottom": (0, -1), "top": (0, 1)}

#: the directions of an opened side as the directions of the left one: the boundary conditions
#: of :meth:`Grid._boundaries` are written for air running in along +x, and these permutations
#: turn any other side into that one. Every one of them is a turn and never a mirror, so that
#: the tangential term of those formulas keeps the sign it has on the left.
SIDE_PERM = {"left": (0, 1, 2, 3, 4, 5, 6, 7, 8),
             "right": (0, 3, 4, 1, 2, 7, 8, 5, 6),
             "bottom": (0, 2, 3, 4, 1, 6, 7, 8, 5),
             "top": (0, 4, 1, 2, 3, 8, 5, 6, 7)}


@dataclass(frozen=True)
class Units:
    """How the lattice of a grid stands for the world: `dx` metres per cell, `dt` seconds per
    step and `tau` the relaxation time of the collision. `u_ref` is the speed at the top of
    the lattice range, `u_lattice` the lattice velocity of it, `rho` the density in kg/m3 and
    `nu` the kinematic viscosity in m2/s the grid was made for."""

    dx: float
    dt: float
    tau: float
    nu: float = NU_AIR
    rho: float = AIR.rho
    u_ref: float = 1.0
    u_lattice: float = MA * math.sqrt(CS2)

    @property
    def speed(self) -> float:
        """Metres per second of one unit of lattice velocity."""
        return self.dx / self.dt

    @property
    def nu_lattice(self) -> float:
        """The kinematic viscosity in lattice units, which is what tau stands for."""
        return (self.tau - 0.5) / 3.0

    def velocity(self, u):
        """A physical speed, or a field of them in m/s, in lattice units."""
        return np.asarray(u, dtype=float) / self.speed

    def u_of(self, u_lattice):
        """The other way round: a lattice velocity in m/s."""
        return np.asarray(u_lattice, dtype=float) * self.speed

    def acceleration(self, a: float) -> float:
        """A physical acceleration in m/s2, in lattice units."""
        return float(a) * self.dt ** 2 / self.dx

    def density(self, p=0.0):
        """The lattice density that belongs to a gauge pressure `p` in Pa."""
        return 1.0 + 3.0 * np.asarray(p, dtype=float) * self.dt ** 2 / (self.rho * self.dx ** 2)


def lattice_units(dx: float, nu: float = NU_AIR, u_ref: float = 1.0,
                  rho: float = AIR.rho, ma: float = MA) -> Units:
    """The timestep ``dt`` and the relaxation time ``tau`` of cells of `dx` metres.

    A cell of `dx` metres has to carry the speed `u_ref` - the largest speed the run reaches,
    in m/s - at a lattice velocity of `ma` times the lattice sound speed, which fixes `dt`;
    ``tau = 3 nu dt / dx^2 + 0.5`` follows from it. A pair that cannot make a run is refused
    with the way out in the sentence: cells so coarse, or a reference speed so high, that tau
    lands on the stability limit of 0.5 - such a run turns into numbers that are not numbers
    within a few hundred steps - and, the other way round, a tau so large that the air is
    calculated as a syrup. Note that a *finer* grid raises tau: the lattice viscosity is
    ``nu ma / (u_ref dx)``, so halving the cell doubles it.
    """
    dx, nu, u_ref, rho, ma = float(dx), float(nu), float(u_ref), float(rho), float(ma)
    if not math.isfinite(dx) or dx <= 0.0:
        raise ValueError(tr("The cell size must be a real number of metres, larger than 0."))
    if not math.isfinite(nu) or nu <= 0.0:
        raise ValueError(tr("The kinematic viscosity must be a real number, larger than 0."))
    if not math.isfinite(u_ref) or u_ref <= 0.0:
        raise ValueError(tr("The reference speed must be a real number of m/s, larger than 0."))
    if not math.isfinite(rho) or rho <= 0.0:
        raise ValueError(tr("The density of the air must be a real number, larger than 0."))
    if not math.isfinite(ma) or not 0.0 < ma <= MA:
        raise ValueError(tr("The Mach number of the lattice must be between 0 and {ma}.").format(ma=MA))
    u_lattice = ma * math.sqrt(CS2)
    dt = u_lattice * dx / u_ref
    tau = 3.0 * nu * dt / (dx * dx) + 0.5
    if tau < TAU_MIN:
        raise ValueError(
            tr("Air with this viscosity on cells of {dx} m would relax at tau = {tau}, which "
               "is under the stability limit of the solver. Make the grid finer than {dx} m, "
               "or let it carry a lower reference speed.")
            .format(dx=f"{dx:.3g}", tau=f"{tau:.5f}"))
    if tau > TAU_MAX:
        raise ValueError(
            tr("Air with this viscosity on cells of {dx} m would relax at tau = {tau}, which "
               "is so viscous that there is nothing left to calculate. Make the grid coarser "
               "than {dx} m, or let it carry a higher reference speed.")
            .format(dx=f"{dx:.3g}", tau=f"{tau:.4g}"))
    return Units(dx=dx, dt=dt, tau=tau, nu=nu, rho=rho, u_ref=u_ref, u_lattice=u_lattice)


def effective_nu(dx: float, u_ref: float, tau: float = TAU_ANIM, ma: float = MA) -> float:
    """The kinematic viscosity in m2/s that relaxes at `tau` on cells of `dx` metres carrying
    `u_ref` m/s - :func:`lattice_units` turned around for the viscosity instead of for `tau`.

    A port of a few centimetres at its tuning speed cannot be resolved with the viscosity of
    real air: that wants cells of a few micrometres. A picture therefore works with a larger,
    effective viscosity - the same trade every flow animation makes, and the reason the vortices
    of a port are drawn thicker than the real ones - and this says how large it has to be on the
    grid the picture is made on.
    """
    dx, u_ref, tau, ma = float(dx), float(u_ref), float(tau), float(ma)
    if not math.isfinite(dx) or dx <= 0.0:
        raise ValueError(tr("The cell size must be a real number of metres, larger than 0."))
    if not math.isfinite(u_ref) or u_ref <= 0.0:
        raise ValueError(tr("The reference speed must be a real number of m/s, larger than 0."))
    if not math.isfinite(tau) or not TAU_MIN <= tau <= TAU_MAX:
        raise ValueError(tr("The relaxation time must be between {lo} and {hi}.")
                         .format(lo=TAU_MIN, hi=TAU_MAX))
    return (tau - 0.5) * dx ** 2 / (3.0 * ma * math.sqrt(CS2) * dx / u_ref)


def _shift(mask: np.ndarray, rows: int, cols: int, wrap: tuple = (False, False)) -> np.ndarray:
    """`mask` moved over `rows` rows and `cols` columns; the cells left open stay False, except
    along an axis that wraps around, where the line that falls off comes back at the other side.
    """
    out = np.roll(np.roll(mask, rows, axis=0), cols, axis=1)
    for axis, n, wrapped in ((0, rows, wrap[0]), (1, cols, wrap[1])):
        if not n or wrapped:
            continue
        # the line that came in from outside the grid is no wall at all
        open_line = slice(0, n) if n > 0 else slice(n, None)
        out[(open_line, slice(None)) if axis == 0 else (slice(None), open_line)] = False
    return out


def _stream_copies(shift: tuple, shape: tuple, periodic: tuple) -> list:
    """Where the populations of a direction go when they stream: the pairs of slices
    (where they arrive, where they are calculated) that cover the grid.

    `shift` is the (row, column) velocity of the direction, so a population calculated in a
    cell arrives in the cell `shift` away from it. The line that would fall off an axis that
    wraps around comes back at the other side; the line that would fall off an axis that does
    not is not copied at all, because there the grid is wall or an opened side that a boundary
    condition fills in.
    """
    def one_axis(rows: int, n: int, wrap: bool) -> list:
        inside = (slice(max(rows, 0), n + min(rows, 0)),
                  slice(max(-rows, 0), n + min(-rows, 0)))
        if not (wrap and rows):
            return [inside]
        edge = (slice(0, 1), slice(-1, None)) if rows > 0 else (slice(-1, None), slice(0, 1))
        return [inside, edge]

    return [((rd, cd), (rs, cs))
            for rd, rs in one_axis(shift[0], shape[0], periodic[0])
            for cd, cs in one_axis(shift[1], shape[1], periodic[1])]


def _periodic(periodic) -> tuple:
    """Which numpy axes wrap around, from False, True, "x", "y", "xy" or a pair of booleans."""
    if isinstance(periodic, str):
        word = periodic.lower().replace("both", "xy")
        return ("y" in word, "x" in word)
    if isinstance(periodic, (tuple, list)) and len(periodic) == 2:
        return (bool(periodic[0]), bool(periodic[1]))
    return (bool(periodic), bool(periodic))


class Grid:
    """A two-dimensional grid of air of `nx` by `ny` cells, solved with D2Q9 and TRT.

    Columns run left to right along x - the direction of a port - and rows bottom to top
    along y, so row 0 is the bottom of the section and the fields of :meth:`fields` are
    (ny, nx) arrays. `dx` is the cell in metres, `nu` the kinematic viscosity in m2/s, `rho`
    the density in kg/m3 and `u_ref` the largest speed the run is expected to reach, all of
    which :func:`lattice_units` turns into lattice units - or the lattice is handed over whole
    as `units`, which is how a test works in lattice units. A `nu` left at None is the
    viscosity a picture on cells of `dx` can carry, :func:`effective_nu`, since the viscosity
    of real air wants cells finer than a port can pay for. With ``periodic`` the grid wraps
    around in x, in "y" or in "xy", which is how a piece of a long channel is cut out.

    The solid cells - the wall of a port, the wall of a box - are the True cells of `mask`,
    a bool array of the shape of the grid. Air that hits one bounces back on the link between
    the two cells, halfway, which is where the no-slip wall of the model lies; that pair with
    lambda = 1/4 is what holds the wall in place when tau is moved. The frame of the grid is
    solid too, until a side is opened: :meth:`velocity_boundary` holds the speed through it
    and :meth:`open_boundary` lets the air run out at a set pressure.

    Nothing here loops over a cell: the collision of a direction and the streaming of it are
    one short series of numpy calls over the grid, done for the nine directions in turn, so no
    array the size of the nine populations is ever made and forty thousand cells step in about
    a millisecond - the animation of a port can run in the background of the window.
    """

    def __init__(self, nx: int, ny: int, dx: float = 1e-3, nu: float = None,
                 rho: float = AIR.rho, u_ref: float = 1.0, ma: float = MA,
                 periodic=False, mask=None, units: Units = None):
        nx, ny = int(nx), int(ny)
        if nx < 3 or ny < 3:
            raise ValueError(tr("A flow grid needs at least three cells in every direction."))
        if nx * ny > MAX_CELLS:
            raise ValueError(tr("A flow grid of {n} cells is too large to step; make the "
                                "cells larger.").format(n=f"{nx * ny:n}"))
        self.nx, self.ny = nx, ny
        if units is None and nu is None:
            nu = effective_nu(dx, u_ref, ma=ma)           # the air a cell this size can carry
        self.units = units if units is not None else lattice_units(dx, nu, u_ref, rho, ma)
        self.periodic = _periodic(periodic)
        self.boundary: dict = {}
        self.accel = 0.0
        self.accel_freq = 0.0
        self.accel_phase = 0.0
        self.n = 0
        self.set_solid(np.zeros((ny, nx), dtype=bool) if mask is None else mask)
        self.f = np.broadcast_to(WEIGHT[:, None, None], (9, ny, nx)).copy()
        self._next = self.f.copy()
        # the buffers a step works in, so that it never allocates: the density and the two
        # speeds, the square of the speed, the five fields every equilibrium is a sum of, the
        # post-collision population and two temporaries
        shape = (ny, nx)
        self._rho = np.empty(shape)
        self._ux = np.empty(shape)
        self._uy = np.empty(shape)
        self._sq = np.empty(shape)
        self._a0 = np.empty(shape)
        self._base = np.empty(shape)
        self._ax = np.empty(shape)
        self._ay = np.empty(shape)
        self._gx = np.empty(shape)
        self._gy = np.empty(shape)
        self._cross = np.empty(shape)
        self._post = np.empty(shape)
        self._one = np.empty(shape)
        self._two = np.empty(shape)
        self._stream = [_stream_copies((int(EY[i]), int(EX[i])), shape, self.periodic)
                        for i in range(9)]

    # ------------------------------------------------------------------ the setup

    @property
    def t(self) -> float:
        """The physical time of the state, in seconds."""
        return self.n * self.units.dt

    def set_solid(self, mask):
        """The solid cells of the grid (True is wall), keeping the frame closed where it is.

        The outer rows and columns are made solid too, unless they wrap around or were opened
        with :meth:`velocity_boundary` or :meth:`open_boundary`.
        """
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (self.ny, self.nx):
            raise ValueError(tr("The solid mask must be a grid of {shape} cells.")
                             .format(shape=f"{self.ny} x {self.nx}"))
        wall = mask.copy()
        for side, (axis, sign) in SIDES.items():
            if self.periodic[axis]:
                continue
            line = [slice(None)] * 2
            line[axis] = 0 if sign < 0 else -1
            # an opened side is air again, whatever the mask said about it; a closed one is wall
            wall[tuple(line)] = side not in self.boundary
        self.solid = wall
        self._prepare()

    def _prepare(self):
        """The bounce-back links and the cells of the open sides, from the solid mask."""
        self.fluid = ~self.solid
        # the fluid cells whose neighbour in each direction is wall: the population that gets
        # there turns around and comes back on the same link. `_shift` moves a mask over the
        # grid, so this reads the wall that lies one cell the way the direction points - and on
        # an axis that wraps around, that wall can lie at the other end of the grid.
        self.bb = [np.flatnonzero((_shift(self.solid, -int(EY[i]), -int(EX[i]), self.periodic)
                                   & self.fluid).ravel()) for i in range(9)]
        self._link = [np.empty(idx.size) for idx in self.bb]
        self.edges = {}
        for side, (axis, sign) in SIDES.items():
            if side not in self.boundary:
                continue
            along = (self.ny, self.nx)[1 - axis]         # the cells in the line of this side
            pos = np.arange(along)
            edge = np.zeros(along, dtype=int) if sign < 0 else np.full(along, -1)
            inner = np.ones(along, dtype=int) if sign < 0 else np.full(along, -2)
            cells = (pos, edge) if axis else (edge, pos)     # the side itself
            inside = (pos, inner) if axis else (inner, pos)  # one cell further in
            keep = self.fluid[cells]
            self.edges[side] = (tuple(a[keep] for a in cells),
                                tuple(a[keep] for a in inside))

    def drive(self, a: float = 0.0, freq: float = 0.0, phase: float = 0.0):
        """Drive the air with a body force of `a` m/s2 along x, swinging at `freq` Hz.

        A steady `a` is the pressure gradient of a channel; a swinging one is what a port
        feels from the box. An `a` of 0.0 switches the force off again.
        """
        self.accel = 0.0 if a is None else float(a)
        self.accel_freq = max(0.0, float(freq or 0.0))
        self.accel_phase = float(phase or 0.0)
        return self

    def velocity_boundary(self, side: str = "left", u0: float = 0.0, freq: float = 0.0,
                          phase: float = 0.0):
        """Hold the speed through a side at `u0` in m/s, inwards - or at
        ``u0 sin(2 pi freq t + phase)`` when a `freq` is given, which is how the end of a port
        breathes.

        The density there follows from the air that came back down the side, so this is a
        velocity inlet: it sends as much air into the grid as it is told to, whatever the rest
        of the grid makes of it. A side that was closed becomes air again. A speed the lattice
        cannot carry - half the speed of sound of the grid or more - is refused.
        """
        self._check_side(side)
        held = 0.0 if u0 is None else float(u0)
        if not math.isfinite(held) or abs(self.units.velocity(held)) >= 0.5:
            raise ValueError(tr("A flow boundary cannot hand in air at {speed} m/s: that is "
                                "faster than the lattice of this grid carries it.")
                             .format(speed=f"{held:.4g}"))
        self.boundary[side] = ("velocity", held,
                               max(0.0, float(freq or 0.0)), float(phase or 0.0))
        self.set_solid(self.solid)
        return self

    def open_boundary(self, side: str = "right", p: float = 0.0):
        """Let a side run open at a gauge pressure of `p` Pa, with the speed of the air behind
        it.

        This is the usual do-nothing outlet: the air at the side is held at that pressure and
        keeps the tangential speed of the cell inside, so a wave that gets there leaves the
        grid instead of coming back as it would from a wall. A `p` that would make the air
        there stand at no density at all is refused.
        """
        self._check_side(side)
        given = 0.0 if p is None else float(p)
        held = float(self.units.density(given))
        if not math.isfinite(given) or not 0.0 < held < 2.0:
            raise ValueError(tr("An open side at {p} Pa would stand the air of this grid on "
                                "its head.").format(p=f"{given:.4g}"))
        self.boundary[side] = ("open", given, 0.0, 0.0)
        self.set_solid(self.solid)
        return self

    def _check_side(self, side: str):
        if side not in SIDES:
            raise ValueError(tr("A flow boundary is on the left, the right, the bottom or "
                                "the top of the grid."))
        if self.periodic[SIDES[side][0]]:
            raise ValueError(tr("The {side} side cannot be opened because the grid wraps "
                                "around there.").format(side=side))

    # ------------------------------------------------------------------ the state

    def fill(self, ux=0.0, uy=0.0, p=0.0):
        """Set the air to speeds of `ux` and `uy` (m/s, a number or a field) and `p` Pa gauge."""
        u = self.units
        uxl, uyl = u.velocity(ux), u.velocity(uy)
        eu = (EX[:, None, None] * uxl + EY[:, None, None] * uyl) / CS2
        us = np.broadcast_to(uxl * uxl + uyl * uyl, eu.shape)
        feq = WEIGHT[:, None, None] * u.density(p) * (1.0 + eu + 0.5 * eu * eu - 0.5 * us / CS2)
        self.f = np.where(self.fluid, feq, WEIGHT[:, None, None])
        return self

    def accel_lattice(self) -> float:
        """The body force of this moment in lattice units, which is what a step uses. A grid
        driven without a frequency keeps the force; with one it swings between `-a` and `a`."""
        if self.accel == 0.0:
            return 0.0
        if self.accel_freq == 0.0:
            return self.units.acceleration(self.accel)
        w = 2.0 * math.pi * self.accel_freq * self.units.dt
        return self.units.acceleration(self.accel * math.sin(w * self.n + self.accel_phase))

    def _momenta(self, f, rho, ux, uy):
        """The lattice density and the two lattice velocities of the populations `f`, written
        into the buffers `rho`, `ux` and `uy` - which is why the last two double as the two
        momentum buffers of the sums.

        The speed is the plain moment of the populations: the force of :meth:`drive` is applied
        on both ends of a link, so by the time a state is looked at it is already in them. The
        moments are taken as sums of single grids rather than as a product of the populations
        against a matrix of the moments: a product hands the step to the BLAS, which spreads it
        over as many threads as the machine has and makes a step of a solver that is meant to
        run beside everything else in a window depend on the core count of the machine. A solid
        cell has neither density fluctuations nor speed, so the walls stay quiet and the numbers
        in them stay numbers.
        """
        np.sum(f, axis=0, out=rho)
        np.subtract(f[1], f[3], out=ux)
        np.add(ux, f[5], out=ux)
        np.subtract(ux, f[6], out=ux)
        np.subtract(ux, f[7], out=ux)
        np.add(ux, f[8], out=ux)
        np.subtract(f[2], f[4], out=uy)
        np.add(uy, f[5], out=uy)
        np.add(uy, f[6], out=uy)
        np.subtract(uy, f[7], out=uy)
        np.subtract(uy, f[8], out=uy)
        solid = self.solid
        np.copyto(rho, 1.0, where=solid)
        np.copyto(ux, 0.0, where=solid)
        np.copyto(uy, 0.0, where=solid)
        with np.errstate(divide="ignore", invalid="ignore"):
            np.divide(ux, rho, out=ux)
            np.divide(uy, rho, out=uy)

    def _macroscopic(self):
        """The lattice density and the two lattice velocities, in arrays of their own."""
        shape = (self.ny, self.nx)
        rho, ux, uy = np.empty(shape), np.empty(shape), np.empty(shape)
        self._momenta(self.f, rho, ux, uy)
        return rho, ux, uy

    def mass(self) -> float:
        """The mass of the air on the grid in kg, per metre of depth (the section is 2D)."""
        rho, _, _ = self._macroscopic()
        return float(rho[self.fluid].sum()) * self.units.rho * self.units.dx ** 2

    def speed_max(self) -> float:
        """The largest speed on the grid in m/s: what to watch to see a run going wrong."""
        _, ux, uy = self._macroscopic()
        return float(np.sqrt(ux * ux + uy * uy).max()) * self.units.speed

    def fields(self) -> tuple:
        """(rho, ux, uy, vorticity): the density in kg/m3, the two speeds in m/s and the
        vorticity in 1/s, each as a (ny, nx) array with row 0 at the bottom.

        A run that went unstable - a tau too close to 0.5, a speed that got away from the
        Mach number - ends in numbers that are not numbers, and that is said here in words
        instead of handed out as a field of NaN for a window to draw.
        """
        rho, ux, uy = self._macroscopic()
        if not (np.isfinite(rho).all() and np.isfinite(ux).all() and np.isfinite(uy).all()):
            raise RuntimeError(tr("The flow in this grid became unstable and stopped being "
                                  "numbers. Use a finer grid or a lower reference speed."))
        vort = (np.gradient(uy, axis=1) - np.gradient(ux, axis=0)) * self.units.speed \
            / self.units.dx
        return rho * self.units.rho, ux * self.units.speed, uy * self.units.speed, vort

    # ------------------------------------------------------------------ the steps

    def step(self, n: int = 1):
        """Advance the state by `n` steps of ``dt`` seconds."""
        for _ in range(max(0, int(n))):
            self._advance()
            self.n += 1
        return self

    def _advance(self):
        """Collision, streaming and boundaries: one step of the lattice.

        The collision is the TRT relaxation in its closed form. The two populations of a link -
        direction `i` and the direction `p` it comes back from - relax at the symmetric rate
        `s_sym` and at the antisymmetric rate `s_as`, which together say that

            f_i(next) = (1 - c_sym) f_i - c_as f_p + c_sym f_i(eq) + c_as f_p(eq)

        with c_sym = (s_sym + s_as) / 2 and c_as = (s_sym - s_as) / 2. The two equilibria of a
        link are the same but for the sign of ``cu = (c_i . u) / cs2``, so the pair of them
        collapses into one expression per direction,

            c_sym f_i(eq) + c_as f_p(eq) = w_i rho (s_sym (b + cu^2 / 2) + s_as cu),
                with b = 1 - |u|^2 / (2 cs2) and cu = (c_i . u) / cs2,

        because the square of `cu` is the same for the two ends of a link and only `cu` itself
        changes sign. The square of `cu` of a direction has only the components the direction
        itself has, plus the product of the two for a diagonal. So the nine equilibria are sums
        and differences of eight fields, and a step makes only the ones more than one direction
        shares:

            a0 = rho s_sym b                          what the direction at rest has
            ax = a0 + rho s_sym ux^2 / 2 cs2^2        what a direction along x has
            ay = the same of uy                       what a direction along y has
            base = ax + ay - a0                       what a diagonal has
            gx = rho s_as ux / cs2,  gy = the same of uy   what a direction takes from its own
                                                           component of the speed
            cross = rho s_sym ux uy / cs2^2           what only a diagonal has

        Half of the body force of the step rides along `gx` and the other half is added where a
        population arrives; see the end of this docstring. Every field is a pass over the grid, so
        a step writes a population straight into the cell it streams to, in the buffers of the
        grid, which stay in the cache of the core.

        The body force of :meth:`drive` is a uniform acceleration - the pressure the box puts on
        the air of the port - and it enters as ``w_i rho (c_i . F) / cs2``, half of it in the cell
        a population starts from and half in the cell it arrives in. That form puts exactly rho F
        of momentum into the air in a step and takes no mass of it, at every relaxation time; the
        form of Guo, which relaxes the force along with the populations, hands over only a
        fraction of it and would make the speed of a channel depend on its viscosity. A population
        a wall sends back keeps the half of the force of the direction it comes back in and not the
        half of the one it left in, because the wall is given no force of its own; that half of the
        link that runs into the wall stays with it, which is the air of the wall holding the flow
        back, and it is the same at every viscosity - the tests read the parabola of a channel at
        five relaxation times and get the same one.
        """
        u = self.units
        f, out = self.f, self._next
        a = self.accel_lattice()
        rho, ux, uy = self._rho, self._ux, self._uy
        sq = self._sq
        a0, base, ax, ay = self._a0, self._base, self._ax, self._ay
        gx, gy, cross = self._gx, self._gy, self._cross
        post, one, two = self._post, self._one, self._two
        self._momenta(f, rho, ux, uy)
        s_sym = 1.0 / u.tau
        s_as = 1.0 / (0.5 + 1.0 / (4.0 * (u.tau - 0.5)))
        c_sym, c_as = 0.5 * (s_sym + s_as), 0.5 * (s_sym - s_as)
        of_cu = 0.5 * s_sym / CS2 ** 2                      # what a component of the speed
        np.multiply(ux, ux, out=one)                        # contributes to the square of cu
        np.multiply(uy, uy, out=two)
        np.multiply(one, rho, out=ax)
        np.multiply(ax, of_cu, out=ax)
        np.multiply(two, rho, out=ay)
        np.multiply(ay, of_cu, out=ay)
        np.add(one, two, out=sq)                            # the square of the speed
        np.multiply(sq, -0.5 / CS2, out=one)
        np.add(one, 1.0, out=one)                           # b = 1 - |u|^2 / (2 cs2)
        np.multiply(one, rho, out=one)
        np.multiply(one, s_sym, out=a0)                     # a0 = rho s_sym b
        np.add(ax, ay, out=base)                            # the two terms of the square of cu,
        np.add(base, a0, out=base)                          # and a0 under them: what a diagonal
        np.add(ax, a0, out=ax)                              # and what a straight link has
        np.add(ay, a0, out=ay)
        np.multiply(ux, rho, out=gx)
        np.multiply(gx, s_as / CS2, out=gx)                 # gx = rho s_as ux / cs2
        np.multiply(uy, rho, out=gy)
        np.multiply(gy, s_as / CS2, out=gy)
        np.multiply(ux, uy, out=cross)
        np.multiply(cross, rho, out=cross)
        np.multiply(cross, s_sym / CS2 ** 2, out=cross)
        if a:
            np.multiply(rho, 1.5 * a, out=two)
            np.add(gx, two, out=gx)                         # half of the force of this step,
                                                            # which a population carries out
        for i in range(9):                                  # of the cell it comes from
            ex, ey = int(EX[i]), int(EY[i])
            if ex and ey:
                # a diagonal: the terms of both components of the speed and the product of them
                if ex > 0:
                    np.add(base, gx, out=post)
                else:
                    np.subtract(base, gx, out=post)
                if ey > 0:
                    np.add(post, gy, out=post)
                else:
                    np.subtract(post, gy, out=post)
                if ex == ey:
                    np.add(post, cross, out=post)
                else:
                    np.subtract(post, cross, out=post)
            elif ex > 0:
                np.add(ax, gx, out=post)
            elif ex < 0:
                np.subtract(ax, gx, out=post)
            elif ey > 0:
                np.add(ay, gy, out=post)
            elif ey < 0:
                np.subtract(ay, gy, out=post)
            else:
                np.copyto(post, a0)                         # the direction at rest has neither
            np.multiply(post, WEIGHT[i], out=post)
            # minus the populations of the link, each at the rate of its own part - and for the
            # rest direction the partner across the link is itself, so both rates are its own
            np.multiply(f[i], 1.0 - c_sym, out=one)
            np.multiply(f[OPP[i]], c_as, out=two)
            np.subtract(one, two, out=one)
            np.add(post, one, out=post)
            # the other half of the force, which a population carries into the cell it arrives in
            last = None
            if a and ex:
                np.multiply(rho, 1.5 * a * WEIGHT[i] * ex, out=one)
                last = one
            state = out[i]
            for (rd, cd), (rs, cs) in self._stream[i]:
                if last is None:
                    state[rd, cd] = post[rs, cs]
                else:
                    np.add(post[rs, cs], last[rd, cd], out=state[rd, cd])
            idx = self.bb[i]
            if idx.size:
                # what a wall sends back is the population that left the cell in this direction,
                # with the half of the force of the direction it comes back in and not the half of
                # the one it left in: the wall is given no force of its own, so the half of the
                # link that runs into it stays with the wall. That is what holds the air up against
                # the force and makes a channel a parabola, and it is the same at every viscosity
                self._link[i][:] = post.ravel()[idx]
                if last is not None:
                    self._link[i][:] -= one.ravel()[idx]
        for i in range(9):
            idx = self.bb[i]
            if idx.size:
                out[OPP[i]].ravel()[idx] = self._link[i]   # what a wall sends back
        self._boundaries(out)
        self.f, self._next = out, f

    def _boundaries(self, out):
        """The populations that would come in through an opened side, made of the ones that did
        arrive.

        A cell of an opened side lacks three populations: the ones pointing into the grid. They
        are not set to the equilibrium of the cell, which quietly puts a wall of a fraction of a
        cell of air in front of the side and leaves a channel with half the flow it is fed; they
        are solved for out of the six that arrived, so that the cell keeps every one of them and
        only gains the speed - or the pressure - it is told to have (Zou and He). The three
        lines are written once, for a side whose air runs in along +x, and every other side
        reads them through :data:`SIDE_PERM`. The tangential speed of the side is taken from the
        cell inside, which is what lets the air run out along a side instead of only straight
        out of it. A side that is handed a speed hands the air in at the density of the room
        too; asking the side what density it would need to carry that speed instead piles air up
        along the channel, most of all against the walls, where the air is slowest.
        """
        for side, (kind, value, freq, phase) in self.boundary.items():
            (row, col), (in_row, in_col) = self.edges[side]
            if not row.size:
                continue
            perm = SIDE_PERM[side]
            nb = out[:, in_row, in_col]
            inside = nb.sum(axis=0)
            inside = np.where(inside > 0.0, inside, 1.0)
            jx = np.tensordot(EX, nb, (0, 0))
            jy = np.tensordot(EY, nb, (0, 0))
            ut = (jx * EX[perm[2]] + jy * EY[perm[2]]) / inside
            # the mass that came in over the side, of which the normal speed is not yet part
            mass = (out[perm[0], row, col] + out[perm[2], row, col] + out[perm[4], row, col]
                    + 2.0 * (out[perm[3], row, col] + out[perm[6], row, col]
                             + out[perm[7], row, col]))
            if kind == "open":
                rho = np.full(row.shape, float(self.units.density(value)))
                un = 1.0 - mass / rho
            else:
                w = 2.0 * math.pi * freq * self.units.dt
                held = value if not freq else value * math.sin(w * self.n + phase)
                un = float(self.units.velocity(held))     # inwards, which is +x of the side
                rho = np.full(row.shape, 1.0)
            shear = 0.5 * (out[perm[2], row, col] - out[perm[4], row, col])
            out[perm[1], row, col] = out[perm[3], row, col] + (2.0 / 3.0) * rho * un
            out[perm[5], row, col] = (out[perm[7], row, col] - shear
                                      + rho * (un / 6.0 + 0.5 * ut))
            out[perm[8], row, col] = (out[perm[6], row, col] + shear
                                      + rho * (un / 6.0 - 0.5 * ut))


def port_domain(diameter_mm: float, length_mm: float, flare_mm: float = 0.0,
                cells_across: int = 24, chamber_mm: float = None,
                free_air_mm: float = None, nu: float = None, rho: float = AIR.rho,
                u_ref: float = 1.0) -> Grid:
    """A :class:`Grid` with the section of a port of `diameter_mm` and `length_mm`.

    The section is a **slot**, not an axisymmetric cut: the port is two parallel walls
    `diameter_mm` apart and, for a round port, this is the plane through its axis. A slot
    underestimates the wall that a round bore has all around it - so it underestimates the
    friction - but it has the same length, the same flare and the same separation at the ends,
    which is what the animation is there to show.

    The bore lies on the centre row and is open at both ends: to the left the air of the box,
    `chamber_mm` deep, to the right the free air, `free_air_mm` deep, and both ends of the
    grid come back open at the pressure of the room so that the air can run out. `flare_mm` is
    the radius of the quarter circle at each end of the bore - the widening that keeps a port
    from chuffing - and 0.0 gives a tube that ends straight. `cells_across` is how many cells
    fit over the diameter, which fixes the cell and so, with the peak speed `u_ref` the run is
    expected to reach, the relaxation time: :func:`lattice_units` refuses what it cannot run.
    `nu` left at None makes the port with the viscosity a picture of this size can carry,
    :func:`effective_nu`; a `nu` of your own - real air, or a syrup - is taken as given.
    """
    dia, length = float(diameter_mm), float(length_mm)
    if not math.isfinite(dia) or dia <= 0.0:
        raise ValueError(tr("A port has a diameter of more than 0 mm."))
    if not math.isfinite(length) or length < 0.0:
        raise ValueError(tr("A port has a length of 0 mm or more."))
    flare = 0.0 if flare_mm is None else max(0.0, float(flare_mm))
    across = int(cells_across)
    if across < 8 or not math.isfinite(dia * length + 1.0) or across > 1024:
        raise ValueError(tr("A port wants between 8 and 1024 cells across its diameter."))
    chamber = dia if chamber_mm is None else float(chamber_mm)
    free = (dia + 2.0 * flare) if free_air_mm is None else float(free_air_mm)
    if not (math.isfinite(chamber) and math.isfinite(free)) or chamber < 0.0 or free < 0.0:
        raise ValueError(tr("The air in front of a port and the air behind it are both real "
                            "numbers of millimetres."))
    chamber = max(chamber, flare)                     # the flare has to fit in front of it
    dx = dia * 1e-3 / across
    if nu is None:
        nu = effective_nu(dx, u_ref)                    # the air of a picture, not of a room
    elif not math.isfinite(float(nu)) or float(nu) <= 0.0:
        raise ValueError(tr("The kinematic viscosity must be a real number, larger than 0."))
    margin = 0.5 * (dia + 2.0 * flare) * 1e-3         # the far field around the flared ends
    height = 2.0 * (dia + 2.0 * flare) * 1e-3
    total = (chamber + 2.0 * flare + length + free) * 1e-3
    nx = int(math.ceil(total / dx)) + 1
    ny = int(math.ceil(height / dx)) + 1
    if ny % 2 == 0:
        ny += 1                                       # the centre row is the axis of the port
    x = np.arange(nx, dtype=float) * dx
    y = (np.arange(ny, dtype=float) - 0.5 * (ny - 1)) * dx
    x0 = (chamber + flare) * 1e-3                     # where the straight bore starts
    x1 = x0 + length * 1e-3                           # ... and where it ends
    r, throat = flare * 1e-3, 0.5 * dia * 1e-3 + flare * 1e-3
    half = np.full(nx, 0.5 * height)                  # outside the bore the air is free
    half[(x >= x0) & (x <= x1)] = 0.5 * dia * 1e-3
    if r > 0.0:
        for lo, hi, back in ((x0 - r, x0, True), (x1, x1 + r, False)):
            near = (x >= lo) & (x < hi) if back else (x > lo) & (x <= hi)
            s = (x0 - x[near]) if back else (x[near] - x1)
            half[near] = throat - np.sqrt(np.maximum(r * r - s * s, 0.0))
    grid = Grid(nx, ny, dx=dx, nu=nu, rho=rho, u_ref=u_ref,
                mask=np.abs(y)[:, None] > half[None, :])
    grid.open_boundary("left")
    grid.open_boundary("right")
    return grid
