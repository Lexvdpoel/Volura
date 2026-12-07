"""The air of a port solved on a grid, checked against the flows that have a closed form.

``port_flow`` is a lattice Boltzmann solver: nine populations per cell, a two-relaxation-time
collision, a wall that bounces them back halfway along the link. What is checked here is that
the units tie the lattice to the world, that a channel of it gives the Poiseuille parabola and
the second order of the discretisation with it, that the no-slip wall lies where the
bounce-back puts it, that a channel swinging to and fro gives Womersley's profile in amplitude
and in phase for a slow and for a fast swing, that a closed box keeps its air and an opened one
carries out what it is fed, and that a run that cannot work is refused in words instead of
turning into numbers that are not numbers.

The last part leaves the lattice units and takes a port of a cabinet: a grid built from the port
of a design, driven at its tuning with the force that makes the air move as fast as it moves at
the power of the design, and the pictures that run makes of itself.

Most of it runs in lattice units - cells of a metre, steps of a second - because the closed
forms are then read straight off the grid and no rounding of a unit is mixed into the error.

Run with:  python -m pytest tests/test_port_flow.py
"""
import cmath
import math
import os
import sys
import time
from dataclasses import replace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from volura import port_flow as pf  # noqa: E402
from volura import port_flow_run as pfr  # noqa: E402
from volura import speaker_box as sb  # noqa: E402
from volura.speaker_drivers import Driver  # noqa: E402

#: the timing test is as generous as the other timing tests when the suite runs in parallel
SLACK = 2.0 if os.environ.get("PYTEST_XDIST_WORKER") else 1.0
#: a step is bound by the memory of the machine, and a parallel run shares that memory with every
#: other worker, so the floor of the speed test gives way twice as far there as the clock tests do
MEMORY_SLACK = 4.0 if os.environ.get("PYTEST_XDIST_WORKER") else 1.0


def channel(n, tau, nx=4):
    """A piece of a channel between two walls `n` cells apart, periodic along its length and in
    lattice units. The frame rows of the grid are the walls, so the no-slip lines of the model
    lie half a cell outside the first and the last row of air."""
    return pf.Grid(nx, n + 2, periodic="x", units=pf.Units(dx=1.0, dt=1.0, tau=tau))


def rows(n):
    """The row numbers of the air of a channel of `n` rows, counted as the grid counts them."""
    return np.arange(1, n + 1, dtype=float)


def parabola(n, a, nu):
    """The Poiseuille profile of a channel of `n` rows driven by the force `a`, at the rows of
    the grid: the wall half a cell outside each end, so a row stands `j - 0.5` from the lower
    one and the channel is `n` cells wide."""
    d = rows(n) - 0.5
    return a / (2.0 * nu) * d * (n - d)


def run_channel(n, tau, umax=0.02, factor=10.0):
    """The steady flow of a channel of `n` rows: the force that makes a peak speed of `umax`,
    run until `1 / factor` of the final profile is left to reach. The speed of a column of air
    and the parabola it should have."""
    nu = (tau - 0.5) / 3.0
    a = 8.0 * nu * umax / n ** 2
    grid = channel(n, tau).drive(a=a)
    grid.step(int(math.ceil(factor * n * n / (math.pi ** 2 * nu))))
    return grid.fields()[1][1:n + 1, 1], parabola(n, a, nu)


def run_womersley(n, tau, alpha, u0=0.02, periods=2.0):
    """A channel that swings at the Womersley number `alpha`, started on its own solution so
    that a couple of periods is enough. The complex speed of the middle row of the run and the
    one the closed form gives for it.

    The swing runs at ``alpha = h sqrt(omega / nu)`` over a half width `h` of `n / 2` cells, so
    that the air of the channel is pushed by ``a sin(omega t)`` with ``a = u0 omega``. The closed
    form of a slot then reads

        u(y, t) = Im{ U(y) e^{i omega t} },   U(y) = -(i a / omega) (1 - cos(z eta) / cos z),
            z = alpha e^{-i pi / 4},  eta = (y - middle) / h,

    because ``k^2 = -i omega / nu`` for a swing of `omega`. The run is sampled over one whole
    period and read as its component at `omega`, which for a speed that is the imaginary part of
    `U e^{i omega t}` is `-i U` - the reference below is that same `-i U`, and the channel is
    started on the real part of it, which is the speed at the first step of the run.
    """
    nu = (tau - 0.5) / 3.0
    half = 0.5 * n                                    # the half width, in cells
    omega = (alpha / half) ** 2 * nu                  # the swing alpha asks for
    steps = int(round(2.0 * math.pi / omega))         # of it, in steps - rounded to a whole one
    omega = 2.0 * math.pi / steps                     # so that the sampling below is exact
    a = u0 * omega                                    # the force that makes u0 when slow
    z = np.exp(-0.25j * math.pi) * alpha              # k^2 = -i omega / nu
    eta = (rows(n) - 0.5 * (n + 1)) / half
    want = -1j * (a / (1j * omega)) * (1.0 - np.cos(z * eta) / np.cos(z))
    ux = np.zeros((n + 2, 4))
    ux[1:n + 1, :] = want.real[:, None]                # start on the solution, not on rest
    grid = channel(n, tau).fill(ux=ux)
    grid.drive(a=a, freq=1.0 / steps)
    warm = int(round(periods * steps))
    grid.step(warm)
    middle = 1 + n // 2
    got = 0.0j
    for k in range(steps):                             # the component of one whole period
        grid.step(1)
        got += grid.fields()[1][middle, 1] * cmath.exp(-1j * omega * (warm + 1 + k))
    return 2.0 * got / steps, want[n // 2]


# ------------------------------------------------------------------------- the units


def test_the_units_tie_the_lattice_to_the_world():
    # real air on cells of a millimetre, at the speed such a channel really runs at
    dx, nu, u_ref = 1e-3, 1.5e-5, 0.05
    u = pf.lattice_units(dx, nu, u_ref)
    assert u.dt == pytest.approx(pf.MA * math.sqrt(pf.CS2) * dx / u_ref, rel=1e-12)
    assert u.tau == pytest.approx(3.0 * 1.5e-5 * u.dt / 1e-6 + 0.5, rel=1e-12)
    assert u.speed == pytest.approx(u.dx / u.dt, rel=1e-12)
    assert u.nu_lattice == pytest.approx((u.tau - 0.5) / 3.0, rel=1e-12)
    assert u.velocity(0.5) == pytest.approx(0.5 / u.speed, rel=1e-12)
    assert u.u_of(u.velocity(0.5)) == pytest.approx(0.5, rel=1e-12)
    assert u.acceleration(2.0) * u.dx / u.dt ** 2 == pytest.approx(2.0, rel=1e-12)
    assert u.density(0.0) == pytest.approx(1.0)
    assert u.density(100.0) > 1.0
    # the lattice sound speed is 1 / sqrt(3), so a Mach number of 0.1 is a speed of 0.0577
    assert u.u_lattice == pytest.approx(0.1 / math.sqrt(3.0), rel=1e-12)


def test_a_finer_cell_relaxes_later():
    # the lattice viscosity is nu ma / (u_ref dx): halving the cell doubles tau - 0.5
    coarse = pf.lattice_units(2e-3, 1.5e-5, 0.05)
    fine = pf.lattice_units(1e-3, 1.5e-5, 0.05)
    assert fine.tau - 0.5 == pytest.approx(2.0 * (coarse.tau - 0.5), rel=1e-9)
    # a speed to carry does the opposite: twice the reference speed is half the relaxation
    fast = pf.lattice_units(1e-3, 1.5e-5, 0.1)
    assert fast.tau - 0.5 == pytest.approx(0.5 * (fine.tau - 0.5), rel=1e-9)


def test_the_viscosity_of_a_picture_lands_on_the_relaxation_time_it_asks_for():
    for dx, u_ref in ((2e-3, 1.0), (5e-4, 8.0), (1e-2, 0.2)):
        nu = pf.effective_nu(dx, u_ref)
        assert nu > pf.NU_AIR                         # a picture is thicker air than a room
        assert pf.lattice_units(dx, nu, u_ref).tau == pytest.approx(pf.TAU_ANIM, rel=1e-9)
    assert pf.effective_nu(2e-3, 1.0, tau=0.8) > pf.effective_nu(2e-3, 1.0)


def test_a_grid_handed_no_viscosity_gets_one_it_can_carry():
    # the defaults of a grid have to make a run, or every first call of it ends in an error
    grid = pf.Grid(24, 18)
    assert grid.units.tau == pytest.approx(pf.TAU_ANIM, rel=1e-9)
    assert grid.units.dx == pytest.approx(1e-3)
    assert grid.units.nu == pytest.approx(pf.effective_nu(1e-3, 1.0), rel=1e-12)


def test_a_pair_that_cannot_run_is_refused_with_the_way_out():
    # real air on cells of a millimetre lands under the stability limit of the solver
    with pytest.raises(ValueError) as err:
        pf.lattice_units(1e-3, pf.NU_AIR, 1.0)
    assert "tau" in str(err.value)
    with pytest.raises(ValueError) as err:            # ... and air as syrup the other way
        pf.lattice_units(1e-3, 1.0, 1.0)
    assert "tau" in str(err.value)
    for bad in (dict(dx=0.0), dict(dx=-1e-3), dict(dx=float("nan")), dict(nu=0.0),
                dict(nu=-1.0), dict(u_ref=0.0), dict(rho=0.0), dict(ma=0.0), dict(ma=0.9)):
        args = dict(dx=1e-3, nu=1.5e-5, u_ref=0.05)
        args.update(bad)
        with pytest.raises(ValueError) as err:
            pf.lattice_units(**args)
        assert str(err.value)                         # every refusal says something
    with pytest.raises(ValueError):                   # the same refusal through a grid
        pf.Grid(20, 20, nu=pf.NU_AIR)
    with pytest.raises(ValueError):
        pf.effective_nu(0.0, 1.0)
    with pytest.raises(ValueError):
        pf.effective_nu(1e-3, 0.0)
    with pytest.raises(ValueError):
        pf.effective_nu(1e-3, 1.0, tau=0.5001)


def test_a_grid_that_cannot_be_stepped_is_refused():
    with pytest.raises(ValueError):
        pf.Grid(2, 9)
    with pytest.raises(ValueError):
        pf.Grid(9, 2)
    with pytest.raises(ValueError):                   # more cells than a step can handle
        pf.Grid(700, 700)
    with pytest.raises(ValueError):                   # a mask that is not the shape of the grid
        pf.Grid(20, 20, mask=np.zeros((19, 21), dtype=bool))
    with pytest.raises(ValueError):                   # a side of a grid that wraps around
        pf.Grid(20, 20, periodic="x").open_boundary("left")
    with pytest.raises(ValueError):
        pf.Grid(20, 20, periodic="xy").velocity_boundary("top")
    with pytest.raises(ValueError):                   # not a side at all
        pf.Grid(20, 20).open_boundary("front")


# ------------------------------------------------------------------------- a channel


def test_a_channel_gives_the_poiseuille_parabola():
    u, want = run_channel(32, 2.0)
    assert np.linalg.norm(u - want) / np.linalg.norm(want) < 0.01
    assert u.max() == pytest.approx(0.02, rel=0.02)
    assert abs(u).max() < 0.05                        # and nothing ran away from the lattice
    assert abs(u[0]) < 0.1 * u.max()                  # the wall rows barely move


def test_the_channel_error_goes_down_with_the_square_of_the_cell():
    errs = []
    for n in (16, 32, 64):
        u, want = run_channel(n, 2.0)
        errs.append(np.linalg.norm(u - want) / np.linalg.norm(want))
    assert errs[0] < 0.01                             # even 16 cells is a usable channel
    assert errs[1] / errs[0] < 0.36                   # second order: a quarter per halving
    assert errs[2] / errs[1] < 0.36


def test_the_no_slip_wall_lies_half_a_cell_outside_the_cells_of_the_wall():
    n, nu = 24, 0.5
    a = 8.0 * nu * 0.02 / n ** 2
    grid = channel(n, 2.0).drive(a=a)
    grid.step(2500)
    u = grid.fields()[1][1:n + 1, 1]
    u = u / u.max()                                   # only the shape of it counts here
    right = parabola(n, a, nu)
    right = right / right.max()
    # the same parabola with the walls on the middle of the wall rows instead of half a cell
    # further out: the same peak speed, so only the shape of it counts
    d = rows(n) - 1.0
    wrong = d * ((n - 1) - d)
    wrong = wrong / wrong.max()
    near = np.linalg.norm(u - right)
    assert near < 0.01 * np.linalg.norm(right)
    assert near < 0.25 * np.linalg.norm(u - wrong)


def test_the_channel_of_one_tau_is_the_channel_of_another():
    # what a wall is at is a property of the bounce-back and the magic parameter, not of tau
    for tau in (0.55, 1.0, 2.0, 8.0):
        u, want = run_channel(12, tau, factor=10.0)
        assert np.linalg.norm(u / u.max() - want / want.max()) < 0.02


def test_an_oscillating_channel_follows_womersley():
    for alpha, n, tau in ((3.0, 48, 2.0), (10.0, 64, 1.2)):
        got, want = run_womersley(n, tau, alpha)
        assert abs(got) / abs(want) == pytest.approx(1.0, abs=0.03)
        assert abs(math.degrees(np.angle(got * np.conj(want)))) < 5.0


def test_an_oscillating_channel_moves_with_the_air_it_hands_on():
    # a channel whose swing is slow compared with the time the air needs across it is the
    # parabola of the moment, so its middle stays nearly in phase with the force
    n, tau, alpha = 20, 2.0, 0.8
    nu = (tau - 0.5) / 3.0
    omega = (alpha / (0.5 * n)) ** 2 * nu
    steps = int(round(2.0 * math.pi / omega))
    omega = 2.0 * math.pi / steps                      # a whole number of steps to a period
    grid = channel(n, tau).drive(a=0.02 * omega, freq=1.0 / steps)
    warm = 6 * steps
    grid.step(warm)
    middle = 1 + n // 2
    got = 0.0j
    for k in range(steps):                             # the component of one whole period
        grid.step(1)
        got += grid.fields()[1][middle, 1] * cmath.exp(-1j * omega * (warm + 1 + k))
    assert abs(got) > 1e-4                            # the air of the channel does move
    assert abs(math.degrees(-0.5 * math.pi - np.angle(got))) < 25.0


# ------------------------------------------------------------------------- the walls


def test_a_closed_box_keeps_every_kilogram_of_its_air():
    grid = pf.Grid(24, 18)
    y, x = np.mgrid[0:18, 0:24].astype(float)
    # a swirl that fits between the walls, so that the run is a flow and not a bang
    ux = 0.03 * np.sin(math.pi * (y - 1) / 16.0) * np.cos(math.pi * (x - 1) / 22.0)
    uy = -0.03 * np.cos(math.pi * (y - 1) / 16.0) * np.sin(math.pi * (x - 1) / 22.0)
    grid.fill(ux=ux, uy=uy)
    m0 = grid.mass()
    assert m0 > 0.0
    grid.step(2000)
    assert abs(grid.mass() / m0 - 1.0) < 1e-10
    assert np.isfinite(grid.fields()[0]).all()
    assert 0.0 < grid.speed_max() < 0.2


def test_a_still_closed_box_stays_still():
    grid = pf.Grid(20, 16)
    grid.step(500)
    assert grid.speed_max() == pytest.approx(0.0, abs=1e-12)
    assert grid.mass() == pytest.approx(pf.Grid(20, 16).mass(), rel=1e-12)


def test_a_channel_fed_at_one_end_carries_the_same_air_out():
    n, u0 = 16, 0.02
    grid = pf.Grid(48, n + 2, units=pf.Units(dx=1.0, dt=1.0, tau=2.0))
    grid.velocity_boundary("left", u0=u0)
    grid.open_boundary("right", p=0.0)
    grid.fill(ux=u0)
    assert not grid.solid[:, 0].all()                 # the side that was closed is air again
    grid.step(3000)
    rho, ux, _, _ = grid.fields()
    # what goes in comes out: the air is the same from one end to the other, while its speed
    # grows a little on the way - the channel needs the pressure to push the air through it
    flux = (rho * ux)[1:n + 1, :].sum(axis=0)
    assert np.allclose(flux[1:-1] / flux[0], 1.0, atol=1e-3)
    assert ux[1:n + 1, :].max(axis=0)[-8] == pytest.approx(1.5 * u0, rel=0.05)


def test_an_open_end_lets_the_air_out_instead_of_holding_it_in():
    n = 12
    p = 0.1 * pf.AIR.rho / 3.0                        # a tenth over the pressure of the room
    closed = pf.Grid(40, n + 2, units=pf.Units(dx=1.0, dt=1.0, tau=2.0))
    open_end = pf.Grid(40, n + 2, units=pf.Units(dx=1.0, dt=1.0, tau=2.0))
    open_end.open_boundary("right", p=0.0)
    assert not open_end.solid[:, -1].all()            # the side that was closed is air again
    for grid in (closed, open_end):
        grid.fill(p=p)                                # both are pumped up to the same pressure
    m0, m_open = closed.mass(), open_end.mass()
    # the open end has a column of air more than the closed one, so what the two share is the
    # pressure they were pumped up to and not the mass of it
    assert m_open / open_end.fluid.sum() == pytest.approx(m0 / closed.fluid.sum(), rel=1e-12)
    closed.step(200)
    open_end.step(200)
    assert closed.mass() == pytest.approx(m0, rel=1e-10)      # a closed box keeps its air
    assert open_end.mass() < m_open * 0.95            # the open one ran out of it
    assert open_end.fields()[1][:, -2][1:n + 1].mean() > 0.0  # and it ran out to the right


def test_an_open_end_holds_the_pressure_it_is_told():
    grid = pf.Grid(30, 12, units=pf.Units(dx=1.0, dt=1.0, tau=2.0))
    p = 0.02 * pf.AIR.rho / 3.0                       # on cells of a metre and steps of a
    grid.open_boundary("right", p=p)                  # second this is two percent of the room
    grid.step(2000)
    rho, _, _, _ = grid.fields()
    assert rho[:, -1][1:11].mean() == pytest.approx(pf.AIR.rho * 1.02, rel=0.02)


# ------------------------------------------------------------------------- the state


def test_a_run_that_went_apart_is_said_in_words():
    grid = pf.Grid(16, 12)
    grid.step(20)
    grid.f[1, 6, 6] = np.inf                          # the state a blow-up leaves behind
    with pytest.raises(RuntimeError) as err:
        grid.fields()
    assert "unstable" in str(err.value)


def test_fields_are_physical_and_vorticity_comes_with_them():
    grid = channel(24, 2.0).drive(a=8.0 * 0.5 * 0.02 / 24 ** 2)
    grid.step(3000)
    rho, ux, uy, vort = grid.fields()
    for field in (rho, ux, uy, vort):
        assert field.shape == (26, 4)
    assert rho.mean() == pytest.approx(grid.units.rho, rel=0.02)
    assert ux[:, 1].max() == pytest.approx(0.02, rel=0.02)   # m/s, not lattice units
    assert abs(uy).max() < 1e-9
    assert abs(vort[1].mean()) == pytest.approx(abs(vort[-2].mean()), rel=0.02)   # the two walls
    assert vort[1].mean() < 0.0 < vort[-2].mean()          # the shear turns the air both ways


# ------------------------------------------------------------------------- a port


def test_a_port_is_a_bore_that_opens_at_both_ends():
    grid = pf.port_domain(50.0, 100.0, flare_mm=10.0, cells_across=12)
    assert grid.units.tau == pytest.approx(pf.TAU_ANIM, rel=1e-9)
    assert set(grid.boundary) == {"left", "right"}    # the box side and the room side
    mid = grid.ny // 2
    assert not grid.solid[mid].any()                  # the axis of the port is air all the way
    assert grid.solid.any()                           # and the walls of the bore are walls
    assert grid.nx > int(round(100.0 / (50.0 / 12)))  # longer than the bore of it
    grid.drive(a=1.0)
    grid.step(200)
    assert np.isfinite(grid.fields()[0]).all()
    assert 0.0 < grid.speed_max() < 1.0


def test_a_port_speeds_the_air_up_through_its_bore():
    # the air the box hands to the port has much less room in the bore, so it goes faster
    # there: what runs through one column of the picture runs through every other one
    dia, length, across = 50.0, 150.0, 8
    grid = pf.port_domain(dia, length, cells_across=across)
    dx = dia * 1e-3 / across
    u0 = 0.02 * grid.units.speed                      # a fifth of the lattice sound speed
    grid.velocity_boundary("left", u0=u0)             # the air of the box, running towards it
    grid.fill(ux=u0)
    grid.step(2500)
    _, ux, _, _ = grid.fields()
    bore = int(round((dia + 0.5 * length) * 1e-3 / dx))     # the middle of the bore...
    chamber = int(round(0.25 * dia * 1e-3 / dx))            # ... and the air behind it
    flux = [abs(ux[:, col][~grid.solid[:, col]]).sum() for col in (chamber, bore)]
    rows = [int((~grid.solid[:, col]).sum()) for col in (chamber, bore)]
    assert 6 <= rows[1] <= 11                         # the bore is the bore of the diameter
    assert flux[0] == pytest.approx(u0 * rows[0], rel=0.05)    # all of it goes through
    assert flux[1] == pytest.approx(flux[0], rel=0.05)
    assert flux[1] / rows[1] > 1.4 * flux[0] / rows[0]         # and it is faster in the bore


def test_a_port_of_a_bad_shape_is_refused():
    for bad in (dict(diameter_mm=0.0), dict(diameter_mm=-30.0), dict(length_mm=-1.0),
                dict(cells_across=4), dict(cells_across=4000), dict(chamber_mm=-10.0),
                dict(free_air_mm=float("nan"))):
        args = dict(diameter_mm=50.0, length_mm=100.0)
        args.update(bad)
        with pytest.raises(ValueError):
            pf.port_domain(**args)


# ------------------------------------------------------------------------- the speed


def test_a_grid_of_forty_thousand_cells_steps_faster_than_a_hundred_and_fifty_times_a_second():
    grid = pf.Grid(400, 100)
    grid.drive(a=1e-3)
    grid.step(20)                                     # the first step prepares what it needs
    rate = 0.0
    for _ in range(3):                                # the best of three: a busy moment is no loss
        t0 = time.perf_counter()
        grid.step(60)
        rate = max(rate, 60.0 / (time.perf_counter() - t0))
    # a step is a hundred and twenty passes over the grid of the populations and over the seven
    # fields the equilibrium is a sum of, which is a hundred and twenty times the memory of the
    # machine: what this measures is the memory and not the scheme. It runs at a hundred and
    # seventy five on the machine this is developed on, and the floor is set under that so that
    # it catches a step that lost a pass rather than a machine that is busier than usual.
    assert rate > 150.0 / MEMORY_SLACK, f"a step of forty thousand cells took {60.0 / rate * 1e3:.1f} ms"


# ------------------------------------------------------------- the air of a cabinet


#: an 8" woofer with the numbers of a datasheet, so that the cabinet below has the port of a real
#: one and not of a driver made up for the test
DRV = Driver(name="Test 8", brand="Tested", size_inch=8.0, fs=73.0, qts=0.33, qes=0.36,
             qms=4.2, vas=14.0, sd=220.0, xmax=5.0, re=5.4, le=0.5, pe=200.0, spl=0.0,
             cutout=187.0, frame=225.0, depth=91.0, bolts=8, bolt_circle=210.0, bolt_d=6.5)


def cabinet(**changes) -> sb.Design:
    """Ten litres tuned to seventy hertz around that woofer, with a port of eighty square
    centimetres: a port that runs at five metres per second at thirty watt."""
    asked = dict(box="vented", alignment="manual", vb=10.0, fb=70.0, port_kind="round",
                 port_count=1, port_area=8000.0, power=30.0, thickness=18.0)
    asked.update(changes)
    return sb.Design(DRV, **asked)


def end_vorticity(run, samples=12):
    """1/s, the largest vorticity a run makes at the two ends of its bore: a window of cells
    round the column where the bore begins and the one where it ends, read `samples` times over a
    period of the swing. The ends of a port are where the air lets go of the wall, and how much it
    twists there is what the flare of a port is for."""
    grid = run.grid
    windows = [(max(0, run.col0 - 6), min(grid.nx, run.col0 + 7)),
               (max(0, run.col1 - 6), min(grid.nx, run.col1 + 7))]
    chunk = max(1, run.period // samples)
    worst = [0.0, 0.0]
    for _ in range(max(1, run.period // chunk)):
        grid.step(chunk)
        vorticity = grid.fields()[3]
        for which, (lo, hi) in enumerate(windows):
            worst[which] = max(worst[which], float(np.abs(vorticity[:, lo:hi]).max()))
    return tuple(worst)


@pytest.fixture(scope="module")
def ports():
    """A straight port and the flared one of the same cabinet, each calibrated to the speed of
    the cabinet. Calibrating is the slow part of a run, so the two are made once for the whole
    file; the test that reads the ends of their bore comes before the one that steps a run on."""
    straight = pfr.PortRun(cabinet(printed_port=False))
    flared = pfr.PortRun(cabinet(printed_port=True))
    straight.calibrate()
    flared.calibrate()
    return straight, flared


def test_a_port_of_a_cabinet_is_the_grid_of_that_port():
    straight = pfr.PortRun(cabinet(printed_port=False))
    flared = pfr.PortRun(cabinet(printed_port=True))
    slot = pfr.PortRun(cabinet(port_kind="slot", port_area=4000.0))
    for run in (straight, flared, slot):
        assert run.grid.units.tau == pytest.approx(pf.TAU_ANIM, rel=1e-9)
        assert not run.grid.solid[run.axis].any()           # the axis of the port is air
        assert run.grid.solid.any()                         # the walls of the bore are walls
        assert 0 < run.col0 < run.col1 < run.grid.nx - 1    # a box before it and a room after it
        assert run.target == pytest.approx(run.shape["velocity"], rel=1e-12)
    assert straight.flare == 0.0 and flared.flare > 0.0
    assert flared.length < straight.length      # the flare takes its length out of the bore
    assert slot.flare == 0.0                    # a slot has no flare of its own
    assert slot.diameter == pytest.approx(63.2, rel=0.01)   # the gap of it, not the long side


def test_a_port_that_moves_no_air_at_its_power_is_refused():
    quiet = sb.Design(replace(DRV, pe=0.0), box="vented", alignment="manual", vb=10.0,
                      fb=70.0, port_area=8000.0, power=0.0)
    with pytest.raises(ValueError) as err:
        pfr.PortRun(quiet)
    assert "no air" in str(err.value)


def test_the_air_of_a_port_runs_at_the_speed_of_its_cabinet(ports):
    straight, flared = ports
    for run in (straight, flared):
        assert run.calibrated, f"{run!r} never reached the speed of the cabinet"
        assert run.peak == pytest.approx(run.target, rel=pfr.TOLERANCE), f"{run!r}"
        assert 1 <= run.attempts <= pfr.ATTEMPTS


def test_the_flare_of_a_port_keeps_the_air_at_its_ends_from_twisting(ports):
    straight, flared = ports
    assert straight.target == pytest.approx(flared.target, rel=1e-9)   # the same speed
    back, room = end_vorticity(straight)
    wide_back, wide_room = end_vorticity(flared)
    # this port twists the air at 348 and 428 1/s at its ends, a straight one of the same speed
    # at 552 and 619: the widening gives the air room to let go of the wall instead of tearing
    # past it, which is what the flare of a port is for
    assert wide_back < back
    assert wide_room < room


def test_the_pictures_of_a_run_carry_their_time_and_the_phase_of_the_swing():
    run = pfr.PortRun(cabinet(printed_port=False))
    run.swing(run.target * run.omega / pfr.GUESS)
    frames = list(run.frames(every=max(1, run.period // 8), count=8))
    assert [f.time_ms for f in frames] == sorted(f.time_ms for f in frames)
    assert all(0.0 <= f.phase < 2.0 * math.pi for f in frames)
    for frame in frames:
        assert frame.speed.shape == frame.vorticity.shape == (run.grid.ny, run.grid.nx)
        assert np.isfinite(frame.speed).all() and np.isfinite(frame.vorticity).all()
        assert frame.speed.max() > 0.0


def test_a_port_forced_past_what_the_lattice_carries_says_so_in_words():
    run = pfr.PortRun(cabinet(printed_port=False))
    run.swing(run.target * run.omega / pfr.GUESS * 100.0)   # a force no cabinet puts on a port
    with pytest.raises(RuntimeError) as err:
        for _ in run.frames(every=8, count=200):
            pass
    assert "unstable" in str(err.value)
