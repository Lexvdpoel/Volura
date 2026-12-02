"""The air a cabinet is calculated in, and what else the room and the cable cost.

``speaker_air`` turns a temperature, a humidity and a pressure into the speed of sound and
the density of the lumped model. What matters here is that the reference state leaves the
models exactly as they were, that a warm room makes the sound faster and a light one, and
that a value out of the range of a room does not break a formula. The second half is what
a design does with that air, with the mass the user adds to a cone, with the distance he
listens from and with the resistance of the cable; the last part is the same four fields in
the horn, the top and the bandpass.

Run with:  python -m pytest tests/test_speaker_air.py
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from volura import speaker_air as sa  # noqa: E402
from volura import speaker_bandpass as sp  # noqa: E402
from volura import speaker_box as sb  # noqa: E402
from volura import speaker_horn as sh  # noqa: E402
from volura import speaker_top as st  # noqa: E402
from volura.speaker_drivers import Driver  # noqa: E402

#: the same 15" PA woofer as the tests of the cabinet, with round numbers
DRV = Driver(name="Test 15", brand="Tested", size_inch=15.0, fs=35.0, qts=0.35, qes=0.4,
             qms=4.7, vas=45.0, sd=800.0, xmax=6.0, re=6.0, le=0.6, pe=400.0, spl=0.0,
             cutout=383.0, frame=395.0, depth=150.0, bolts=8, bolt_circle=375.0, bolt_d=6.0)

SEALED = sb.Design(DRV, box="sealed", alignment="manual", vb=60.0)
VENTED = sb.Design(DRV, box="vented", alignment="manual", vb=60.0, fb=40.0, power=100.0)

#: an 8" woofer and a horn driver with round numbers, for the top of the last tests
WOO = Driver(name="Test 8", brand="Tested", size_inch=8.0, fs=45.0, qts=0.5, qes=0.6, qms=4.0,
             vas=12.0, sd=230.0, xmax=3.5, re=6.0, le=0.4, pe=200.0, spl=0.0,
             cutout=183.0, frame=195.0, depth=95.0, bolts=4, bolt_circle=176.0, bolt_d=5.0)
CD = st.CompressionDriver(name="Test CD", brand="Tested", exit_mm=25.4, re=8.0, le=0.05,
                          fs=900.0, sens=92.0, f_min=1000.0, f_top=18000.0, power=40.0,
                          bolts=2, bolt_circle=76.0, body_d=120.0, depth=90.0)

TOP = st.Design(WOO, CD, box="sealed", alignment="manual", vb=35.0, qtc=0.7,
                filters=False, power=20.0)
HORN = sh.Design(DRV, horn="front", fc=45.0, filters=False)
BAND = sp.Design(DRV, kind="4th", vr=30.0, vf=14.0, fb=70.0, af=30e-4, power=50.0)

#: three frequencies are enough to see what a metre of listening costs
THREE = np.array([60.0, 100.0, 160.0])


def test_the_default_air_is_the_air_of_the_models():
    assert sa.DEFAULT.c == sb.C_AIR
    assert sa.DEFAULT.rho == sb.RHO
    assert sa.DEFAULT == sa.Air()
    assert (sa.DEFAULT.temp_c, sa.DEFAULT.humidity, sa.DEFAULT.pressure_hpa) == (20.0, 50.0,
                                                                                 1013.25)


def test_a_warm_room_makes_the_sound_faster():
    warm = sa.Air(temp_c=35.0)
    cool = sa.Air(temp_c=5.0)
    assert warm.c > sa.DEFAULT.c > cool.c
    # the dry-air law: the speed follows the square root of the absolute temperature
    assert warm.c / sa.DEFAULT.c == pytest.approx(math.sqrt(308.15 / 293.15), rel=1e-9)


def test_a_hot_room_makes_the_air_lighter():
    hot = sa.Air(temp_c=35.0)
    assert hot.rho < sa.DEFAULT.rho
    assert hot.rho / sa.DEFAULT.rho == pytest.approx(293.15 / 308.15, rel=2e-2)


def test_the_pressure_moves_the_density_but_not_the_speed():
    alt = sa.Air(pressure_hpa=700.0)
    assert alt.rho < sa.DEFAULT.rho
    # the dry part follows the pressure exactly; the vapour of the air does not, and that is
    # less than a percent of the mass
    assert alt.rho / sa.DEFAULT.rho == pytest.approx(700.0 / 1013.25, rel=0.01)
    assert alt.c == sa.DEFAULT.c


def test_humid_air_is_lighter_than_dry_air():
    wet = sa.Air(humidity=100.0)
    dry = sa.Air(humidity=0.0)
    assert dry.rho > sa.DEFAULT.rho > wet.rho
    # the humidity is left out of the speed on purpose: under a tenth of a percent
    assert wet.c == dry.c
    # over the humidities one meets indoors the effect stays well under one percent
    assert abs(wet.rho / dry.rho - 1.0) < 0.01


def test_a_value_out_of_the_range_of_a_room_does_not_break_a_formula():
    for air in (sa.Air(temp_c=-300.0), sa.Air(temp_c=1e6), sa.Air(humidity=-20.0),
                sa.Air(humidity=400.0), sa.Air(pressure_hpa=0.0), sa.Air(pressure_hpa=-5.0)):
        assert air.c > 0.0
        assert air.rho > 0.0
        assert math.isfinite(air.c) and math.isfinite(air.rho)


def test_a_design_that_says_nothing_about_its_air_uses_the_air_of_the_models():
    assert (SEALED.c, SEALED.rho) == (sb.C_AIR, sb.RHO)
    assert SEALED.air == sa.DEFAULT
    assert SEALED.distance_used == sb.R_MIC
    assert (SEALED.added_mass, SEALED.r_source) == (0.0, 0.0)
    base = sb.response(DRV, SEALED)
    said = sb.response(DRV, SEALED.with_(air=sa.Air(20.0, 50.0, 1013.25)))
    assert np.allclose(said["spl"], base["spl"])
    warm = sb.response(DRV, SEALED.with_(air=sa.Air(temp_c=35.0)))
    assert not np.allclose(warm["spl"], base["spl"])


def test_a_design_copies_the_air_it_is_given_and_clamps_the_rest():
    wet = sa.Air(temp_c=30.0, humidity=90.0)
    d = sb.clamp(SEALED.with_(air=wet, added_mass=-5.0, distance=1e6, r_source=-2.0))
    assert d.air == wet
    assert (d.added_mass, d.r_source) == (0.0, 0.0)
    assert d.distance == sb.DISTANCE_MAX
    assert sb.clamp(SEALED.with_(distance=0.0)).distance_used == sb.R_MIC
    # a design that came from a setting without an air in it is calculated as the default
    blank = SEALED.with_()
    blank.air = "lucht"
    assert sb.clamp(blank).air == sa.DEFAULT


def test_warm_air_needs_a_longer_port_for_the_same_tuning():
    tube = VENTED.with_(port_area=1500.0)
    plain = sb.port_of(tube)
    warm = sb.port_of(tube.with_(air=sa.Air(temp_c=35.0)))
    cold = sb.port_of(tube.with_(air=sa.Air(temp_c=5.0)))
    # fb, Vb and the area are filled in, so Leff = c2 Ap / ((2 pi fb)2 Vb) follows c^2 alone
    assert warm["leff"] / plain["leff"] == pytest.approx((sa.c_of(35.0) / sa.c_of(20.0)) ** 2,
                                                         rel=1e-9)
    assert cold["leff"] < plain["leff"] < warm["leff"]
    # the note the tube itself resonates on falls with it, as the wave gets longer
    assert warm["pipe"] < plain["pipe"] < cold["pipe"]


def test_the_room_of_the_air_shows_in_the_modes_of_the_box():
    plain = sb.box_modes((300.0, 400.0, 500.0))
    warm = sb.box_modes((300.0, 400.0, 500.0), SEALED.with_(air=sa.Air(temp_c=35.0)).c)
    assert warm[0][0] / plain[0][0] == pytest.approx(sa.c_of(35.0) / sa.c_of(20.0), rel=1e-9)


def test_every_metre_of_listening_costs_six_decibels():
    near = sb.bandwidth(SEALED)["plateau"]
    far = sb.bandwidth(SEALED.with_(distance=2.0))["plateau"]
    assert near - far == pytest.approx(20.0 * math.log10(2.0), abs=1e-6)
    assert sb.bandwidth(SEALED.with_(distance=0.0))["plateau"] == pytest.approx(near,
                                                                                abs=1e-9)
    # a sensitivity is quoted at one metre, so the listening distance may not move it
    assert sb.model_sensitivity(SEALED.with_(distance=8.0)) == pytest.approx(
        sb.model_sensitivity(SEALED), abs=1e-9)


def test_mass_on_the_cone_lowers_the_resonance_as_the_spring_stays_the_same():
    light = sb.group(DRV)
    heavy = sb.group(DRV, added_mass=light["mms"] * 1e3)          # grams: twice the cone
    assert heavy["fs"] == pytest.approx(light["fs"] / math.sqrt(2.0), rel=1e-9)
    assert heavy["cms"] == pytest.approx(light["cms"], rel=1e-12)
    assert heavy["qts"] > light["qts"]
    assert sb.group(DRV, added_mass=0.0)["fs"] == pytest.approx(light["fs"], rel=1e-12)


def test_a_cone_twice_as_heavy_gives_six_decibels_less_where_the_mass_rules():
    plain = sb.response(DRV, SEALED)
    heavy = sb.response(DRV, SEALED.with_(added_mass=sb.group(DRV)["mms"] * 1e3))
    i = int(np.argmin(np.abs(np.asarray(plain["freqs"]) - 300.0)))
    assert heavy["spl"][i] - plain["spl"][i] == pytest.approx(-20.0 * math.log10(2.0),
                                                              abs=0.4)


def test_the_resistance_of_the_cable_takes_damping_from_the_cone():
    plain = sb.group(DRV)
    got = sb.group(DRV, r_source=DRV.re)                 # a cable as heavy as the coil
    assert got["qes"] == pytest.approx(2.0 * plain["qes"], rel=1e-9)
    assert got["qts"] == pytest.approx(2.0 * plain["qes"] * DRV.qms
                                       / (2.0 * plain["qes"] + DRV.qms), rel=1e-9)
    assert got["re"] == DRV.re                           # the datasheet number stays itself
    assert got["rae"] == pytest.approx(plain["rae"] / 2.0, rel=1e-9)
    # what the amplifier measures at the terminals of the cabinet is not the cable
    r = sb.response(DRV, SEALED.with_(r_source=2.0))
    assert abs(r["impedance"][0]) == pytest.approx(
        abs(sb.response(DRV, SEALED)["impedance"][0]), rel=1e-12)


def test_in_parallel_wiring_the_cable_carries_the_current_of_every_coil():
    base = sb.group(DRV, count=2, wiring="parallel")
    par = sb.group(DRV, count=2, wiring="parallel", r_source=1.0)
    ser = sb.group(DRV, count=2, wiring="series", r_source=1.0)
    # two coils of 6 ohm in parallel with an ohm in the line: the line is worth two
    assert par["rae"] == pytest.approx(base["rae"] * 12.0 / 16.0, rel=1e-9)
    # in series the same ohm is shared by the two coils, so it damps less than in parallel
    assert ser["rae"] == pytest.approx(base["rae"] * 12.0 / 13.0, rel=1e-9)
    assert par["re_amp"] == pytest.approx(3.0) and ser["re_amp"] == pytest.approx(12.0)


def test_a_long_thin_cable_costs_more_ohm_than_a_short_thick_one():
    assert sb.cable_resistance(10.0, 2.5) == pytest.approx(2.0 * 0.0172 * 10.0 / 2.5, rel=1e-12)
    assert sb.cable_resistance(10.0) == pytest.approx(sb.cable_resistance(10.0, sb.CABLE_MM2))
    for nothing in (0.0, -3.0, float("nan")):
        assert sb.cable_resistance(nothing) == 0.0
        assert sb.cable_resistance(10.0, nothing) == 0.0
    with pytest.raises(ValueError):
        sb.cable_resistance("five metre")


def test_the_helpers_stay_close_to_the_measurements():
    # 343 m/s at 20 degrees and about 1.2 kg/m3 of air; the speed is the dry-air law, so at
    # 35 degrees it lands just under the 353 m/s of a moist room
    assert sa.c_of(20.0) == pytest.approx(343.0, abs=0.5)
    assert sa.c_of(35.0) == pytest.approx(351.9, abs=0.5)
    assert sa.rho_of(20.0, 50.0, 1013.25) == pytest.approx(1.204, abs=0.005)
    assert sa.rho_of(30.0, 80.0, 1013.25) == pytest.approx(1.16, abs=0.01)
    assert sa.vapour_pressure(20.0) == pytest.approx(2339.0, rel=0.01)


def test_a_horn_is_calculated_in_the_air_of_its_design():
    assert (HORN.c, HORN.rho, HORN.distance_used) == (sb.C_AIR, sb.RHO, sb.R_MIC)
    assert (HORN.added_mass, HORN.r_source) == (0.0, 0.0)
    # the pipe resonance of a horn of a given length is a wave in that length, so it is c
    tube = HORN.with_(length=2800.0)
    warm = tube.with_(air=sa.Air(temp_c=35.0))
    assert warm.f_pipe / tube.f_pipe == pytest.approx(warm.c / tube.c, rel=1e-12)
    # the chamber behind the cone rings with the cone on the air of the design, and a cone
    # with mass on it rings lower
    said = sh.rear_resonance(tube, 40.0)
    assert said == pytest.approx(sb.group(HORN)["fs"] * math.sqrt(
        1.0 + sb.group(HORN)["vas"] * 1e3 / 40.0), rel=1e-9)
    heavy = tube.with_(added_mass=sb.group(DRV)["mms"] * 1e3)
    assert sh.rear_resonance(heavy, 40.0) < said


def test_a_metre_of_listening_costs_six_decibels_in_a_horn_too():
    near = sh.response(DRV, HORN, freqs=THREE)["spl"]
    far = sh.response(DRV, HORN.with_(distance=2.0), freqs=THREE)["spl"]
    assert far - near == pytest.approx(-20.0 * math.log10(2.0), abs=1e-9)
    assert sh.response(DRV, HORN.with_(distance=0.0),
                       freqs=THREE)["spl"] == pytest.approx(near, abs=1e-9)
    # and the sensitivity the dialog quotes stays on its one metre
    assert sh.model_sensitivity(HORN.with_(distance=8.0)) == pytest.approx(
        sh.model_sensitivity(HORN), abs=1e-9)


def test_a_top_hands_what_it_is_given_to_the_box_and_the_waveguide():
    wet = sa.Air(temp_c=30.0, humidity=90.0)
    box = st.box_design(TOP.with_(air=wet, added_mass=4.0, distance=3.0, r_source=1.5))
    assert (box.air, box.added_mass, box.distance, box.r_source) == (wet, 4.0, 3.0, 1.5)
    assert (box.c, box.rho) == (wet.c, wet.rho)
    assert st.box_design(TOP).air == sa.DEFAULT
    # a top that came from a setting without an air in it is calculated as the default
    blank = TOP.with_()
    blank.air = "lucht"
    assert st.clamp(blank).air == sa.DEFAULT
    assert st.clamp(TOP.with_(added_mass=-5.0, distance=1e6,
                              r_source=-2.0)).added_mass == 0.0


def test_a_metre_of_listening_costs_six_decibels_on_a_top_too():
    plain = st.response(TOP)
    said = st.response(TOP.with_(air=sa.Air(20.0, 50.0, 1013.25)))
    assert said["spl"] == pytest.approx(plain["spl"], abs=1e-9)
    far = st.response(TOP.with_(distance=2.0))
    assert far["spl"] - plain["spl"] == pytest.approx(-20.0 * math.log10(2.0), abs=1e-6)
    assert far["woofer"] - plain["woofer"] == pytest.approx(-20.0 * math.log10(2.0), abs=1e-6)
    # the datasheet number of the top is quoted at one metre, wherever the user listens
    assert far["sensitivity"] == pytest.approx(plain["sensitivity"], abs=1e-9)


def test_a_bandpass_follows_the_air_of_its_room():
    assert (BAND.c, BAND.rho, BAND.distance_used) == (sb.C_AIR, sb.RHO, sb.R_MIC)
    assert BAND.air == sa.DEFAULT
    # the compliance of a chamber is the volume over rho c2, so a light air is a soft spring
    soft = sp.chamber(14.0, 70.0, 7.0, rho=sa.rho_of(35.0), c=sa.c_of(35.0))
    assert soft["cab"] / sp.chamber(14.0, 70.0, 7.0)["cab"] == pytest.approx(
        (sa.DEFAULT.rho * sa.DEFAULT.c ** 2) / (sa.rho_of(35.0) * sa.c_of(35.0) ** 2),
        rel=1e-12)
    # and the tube of a port follows the speed of the sound in it
    hot = sp.duct(14.0, 70.0, 30e-4, 1, c=sa.c_of(35.0))
    assert hot["leff"] / sp.duct(14.0, 70.0, 30e-4)["leff"] == pytest.approx(
        (sa.c_of(35.0) / sa.c_of(20.0)) ** 2, rel=1e-12)
    assert hot["pipe"] < sp.duct(14.0, 70.0, 30e-4)["pipe"]
    # a design out of a setting with something else in the air is calculated as the default
    assert sp.Design(DRV, air="lucht").air == sa.DEFAULT
    assert sp.Design(DRV, added_mass=-3.0, r_source=-1.0).added_mass == 0.0


def test_a_metre_of_listening_costs_six_decibels_in_a_bandpass_too():
    plain = sp.response(BAND, freqs=THREE)
    said = sp.response(BAND.with_(air=sa.Air(20.0, 50.0, 1013.25)), freqs=THREE)
    assert said["spl"] == pytest.approx(plain["spl"], abs=1e-9)
    far = sp.response(BAND.with_(distance=2.0), freqs=THREE)
    assert far["spl"] - plain["spl"] == pytest.approx(-20.0 * math.log10(2.0), abs=1e-6)
    assert not np.allclose(sp.response(BAND.with_(air=sa.Air(temp_c=35.0)),
                                       freqs=THREE)["spl"], plain["spl"])
