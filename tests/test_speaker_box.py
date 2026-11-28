"""A loudspeaker cabinet: the air inside it, the size that asks for and what is cut in it.

``speaker_box`` works a cabinet out of the Thiele-Small data of a driver and turns it into
panels. Three things are checked here, and each of them in a way that does not depend on the
module itself.

*The physics.* The lumped model works in SI units while the drivers are quoted in litres,
cm2 and millimetres, so the first thing to check is that a group of drivers is in the units
the circuit expects and that `n` drivers add the way they do in a real box. Then the curves:
twice the power is three decibels, a cabinet on the floor is six decibels louder than free
air, the subsonic filter and the low-pass are the Butterworth they claim to be, and two
drivers at the same power give three decibels more.

*The size.* The net air is what the alignment asked for, after the driver, the port and the
bracing have taken their room; the depth is never less than the magnet; the panel thickness
and the number of drivers stay within what can be built.

*The saw.* Every hole - the seat of the driver, its bolts, the mouth of the port, the
terminal plate - stays inside the flat of its panel so that nothing cuts into a finger joint;
the drawing takes the holes along with the outline of their panel; the 3D model really has
the holes in it and its panels do not overlap.

Run with:  python -m pytest tests/test_speaker_box.py
"""
import math
import os
import sys
from dataclasses import replace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import manifold3d as mf  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from volura import boxgen  # noqa: E402
from volura import speaker_box as sb  # noqa: E402
from volura.speaker_drivers import KNOWN, Driver  # noqa: E402
from volura.vector2d import default_layer_names, polygon_area  # noqa: E402

#: a 15" PA woofer with round numbers; no datasheet sensitivity, so the model may not
#: complain about one (see `test_a_sound_design_has_nothing_to_complain_about`)
DRV = Driver(name="Test 15", brand="Tested", size_inch=15.0, fs=35.0, qts=0.35, qes=0.4,
             qms=4.7, vas=45.0, sd=800.0, xmax=6.0, re=6.0, le=0.6, pe=400.0, spl=0.0,
             cutout=383.0, frame=395.0, depth=150.0, bolts=8, bolt_circle=375.0, bolt_d=6.0)

SEALED = sb.Design(DRV, box="sealed", alignment="manual", vb=60.0)
VENTED = sb.Design(DRV, box="vented", alignment="manual", vb=60.0, fb=40.0, power=100.0)


def attenuation(freqs, cutoff, high_pass=False):
    """dB of a Butterworth of the order the module uses, as the theory gives it."""
    u = np.asarray(cutoff) / np.asarray(freqs) if high_pass else np.asarray(freqs) / cutoff
    return -10.0 * np.log10(1.0 + np.asarray(u, dtype=float) ** (2 * sb.HIPASS_ORDER))


def flat_area(key, cab):
    """the part of a panel that is flat: inside the finger joints."""
    bw, bd, bh = cab["inner"]
    return sb._inner_rect(key, bw, bd, bh, cab["thickness"])


# ------------------------------------------------------------------ the design

def test_a_name_volura_does_not_know_falls_back_to_the_default_of_that_choice():
    d = sb.Design(DRV, wiring="triode", kind="hoorn", box="bandpass", alignment="magic",
                  port_kind="helix", port_side="ceiling", shape="round")
    assert d.wiring == "parallel" and d.kind == "sub" and d.box == "vented"
    assert d.alignment == "flat" and d.port_kind == "round" and d.port_side == "bottom"
    assert d.shape == "golden"


def test_a_number_that_is_no_number_is_refused():
    with pytest.raises(ValueError):
        sb.Design(DRV, vb="veertig")
    with pytest.raises(ValueError):
        sb._num("40,5", "Vb")           # the fields hold numbers, not the text of a locale
    assert sb._num("40", "Vb") == 40.0
    assert sb._num(40.5, "Vb") == 40.5


def test_the_power_of_a_design_is_the_one_of_the_datasheet():
    assert sb.Design(DRV).power_used == DRV.pe
    assert sb.Design(DRV, power=120.0).power_used == 120.0
    assert sb.Design(Driver(name="blank")).power_used == 0.0


def test_the_filters_a_design_asks_for():
    vented = sb.Design(DRV, box="vented", alignment="manual", fb=40.0)
    assert vented.hipass_used == pytest.approx(sb.HIPASS_FACTOR * 40.0)
    assert vented.lowpass_used == sb.LOWPASS_DEFAULT
    assert sb.Design(DRV, box="vented", alignment="manual", fb=40.0,
                    kind="bass").lowpass_used == 0.0
    sealed = sb.Design(DRV, box="sealed", alignment="manual", vb=60.0)
    assert sealed.hipass_used == 0.0                 # a sealed box needs no subsonic filter
    off = sb.Design(DRV, box="vented", alignment="manual", fb=40.0, filters=False,
                    hipass=80.0, lowpass=150.0)
    assert off.hipass_used == 0.0 and off.lowpass_used == 0.0


def test_a_low_pass_stays_in_the_range_the_dialog_offers():
    assert sb.Design(DRV, lowpass=5000.0).lowpass_used == sb.LOWPASS_MAX
    assert sb.clamp(sb.Design(DRV, lowpass=10.0)).lowpass_used == sb.LOWPASS_MIN


def test_clamp_keeps_a_design_in_what_a_cabinet_can_be_built_from():
    out = sb.clamp(sb.Design(DRV, count=9, thickness=3.0, port_count=7))
    assert out.count == 4 and out.thickness == sb.THICKNESS_MIN
    assert out.port_count == 4
    out = sb.clamp(sb.Design(DRV, count=0, thickness=900.0, port_count=0))
    assert out.count == 1 and out.thickness == sb.THICKNESS_MAX and out.port_count == 1
    assert sb.clamp(sb.Design(DRV, port_kind="corners")).port_count == 4
    assert sb.clamp(sb.Design(DRV, port_kind="slot", port_count=4)).port_count == 1
    out = sb.clamp(sb.Design(DRV, qtc=12.0, vb=-20.0, fb=-5.0, extra=-9.0, terminal=-3.0))
    assert out.qtc <= 4.0 and out.vb == 0.0 and out.fb == 0.0
    assert out.extra == 0.0 and out.terminal == 0.0


# ---------------------------------------------------------------- the lumped model

def test_a_group_of_drivers_is_worked_out_in_si_units():
    g = sb.group(DRV)
    assert g["sd"] == pytest.approx(DRV.sd * 1e-4)        # cm2 -> m2
    assert g["vas"] == pytest.approx(DRV.vas * 1e-3)      # litre -> m3
    assert g["re"] == DRV.re and g["le"] == pytest.approx(DRV.le * 1e-3)
    assert 1.0 / math.sqrt(g["mms"] * g["cms"]) == pytest.approx(2.0 * math.pi * DRV.fs,
                                                                rel=0.01)
    assert g["qes"] == pytest.approx(2.0 * math.pi * DRV.fs * g["mms"] * DRV.re / g["bl"] ** 2,
                                     rel=0.01)


def test_drivers_in_one_box_add_as_they_do_in_a_real_box():
    one, two = sb.group(DRV), sb.group(DRV, 2)
    assert two["sd"] == pytest.approx(2.0 * one["sd"])        # twice the cone
    assert two["vas"] == pytest.approx(2.0 * one["vas"])      # twice the compliance
    assert two["mas"] == pytest.approx(0.5 * one["mas"])      # the air load is shared
    assert two["cas"] == pytest.approx(2.0 * one["cas"])
    assert two["ras"] == pytest.approx(0.5 * one["ras"])
    assert two["rae"] == pytest.approx(0.5 * one["rae"])
    assert 2.0 * two["weight"] == pytest.approx(1.0)          # the power is divided
    assert sb.group(DRV, 3, "series")["re_amp"] == pytest.approx(3.0 * DRV.re)
    assert sb.group(DRV, 3, "parallel")["re_amp"] == pytest.approx(DRV.re / 3.0)


def test_the_sealed_box_that_follows_from_the_qtc():
    vb = sb.sealed_volume(DRV, qtc=0.707)
    ratio = 0.707 / DRV.qts
    assert vb == pytest.approx(DRV.vas / (ratio * ratio - 1.0))
    assert sb.sealed_fc(DRV, qtc=0.707) == pytest.approx(DRV.fs * ratio)
    assert sb.sealed_volume(DRV, 2) == pytest.approx(2.0 * vb)     # twice the air for two
    with pytest.raises(ValueError):
        sb.sealed_volume(DRV, qtc=DRV.qts)          # no box damps more than the suspension


def test_the_resonance_of_the_finished_box():
    box = sb.Design(DRV, box="sealed", alignment="manual", vb=120.0)
    net = sb.air_volume(box)["net"]
    assert sb.box_resonance(box) == pytest.approx(DRV.fs * math.sqrt(1.0 + DRV.vas / net),
                                                 rel=0.02)
    assert sb.box_resonance(box) < sb.box_resonance(SEALED)        # more air rings lower
    assert sb.box_resonance(VENTED) == pytest.approx(40.0)


def test_the_band_of_the_model_is_measured_on_the_curve_itself():
    band = sb.bandwidth(VENTED)
    assert band["level"] >= band["plateau"]
    assert band["ripple"] == pytest.approx(band["level"] - band["plateau"], abs=1e-6)
    assert band["f10"] < band["f3"]
    for drop in (3.0, 10.0):
        f = band["f3"] if drop == 3.0 else band["f10"]
        got = float(np.interp(f, band["freqs"], band["spl"]))
        assert got == pytest.approx(band["plateau"] - drop, abs=0.2)


def test_twice_the_power_is_three_decibels():
    base = sb.Design(DRV, box="vented", alignment="manual", vb=60.0, fb=40.0, filters=False)
    fr = [20.0, 40.0, 80.0]
    one = sb.response(DRV, base.with_(power=100.0), fr)
    two = sb.response(DRV, base.with_(power=200.0), fr)
    assert two["spl"] - one["spl"] == pytest.approx(10.0 * math.log10(2.0), abs=0.02)


def test_a_cabinet_on_the_floor_is_six_decibels_louder_than_free_air():
    box = sb.bandwidth(VENTED)["plateau"]
    free = sb.bandwidth(VENTED.with_(free_space=True))["plateau"]
    assert box - free == pytest.approx(20.0 * math.log10(2.0), abs=0.05)


def test_two_drivers_at_the_same_power_give_three_decibels_more():
    one = sb.bandwidth(VENTED)["plateau"]
    for wiring in ("parallel", "series"):
        two = sb.bandwidth(VENTED.with_(count=2, wiring=wiring))["plateau"]
        assert two - one == pytest.approx(10.0 * math.log10(2.0), abs=0.2)


def test_the_subsonic_filter_and_the_low_pass_are_butterworth():
    fr = [100.0, 200.0, 400.0]
    low = sb.Design(DRV, box="vented", alignment="manual", vb=60.0, fb=40.0, kind="bass",
                    lowpass=200.0)
    got = 20.0 * np.log10(np.abs(sb.filter_response(fr, low)))
    assert got == pytest.approx(attenuation(fr, 200.0), abs=0.05)
    high = sb.Design(DRV, box="vented", alignment="manual", vb=60.0, fb=40.0, kind="bass",
                     hipass=200.0)
    got = 20.0 * np.log10(np.abs(sb.filter_response(fr, high)))
    assert got == pytest.approx(attenuation(fr, 200.0, high_pass=True), abs=0.05)
    none = sb.Design(DRV, box="vented", alignment="manual", vb=60.0, fb=40.0, kind="bass",
                     filters=False)
    assert np.abs(sb.filter_response(fr, none)) == pytest.approx(np.ones(3), abs=1e-9)


@pytest.mark.parametrize("wiring,expect", (("parallel", 0.5), ("series", 2.0)))
def test_the_lowest_impedance_is_that_of_the_voice_coil(wiring, expect):
    got = sb.min_impedance(VENTED.with_(count=2, wiring=wiring))
    assert got == pytest.approx(expect * DRV.re, rel=0.02)
    assert got > 0.0


def test_the_sensitivity_of_the_model_stays_near_the_datasheet():
    lw = KNOWN[0]
    for drv in (d for d in KNOWN if d.spl > 0.0):
        got = sb.model_sensitivity(sb.Design(drv, box="sealed", alignment="manual", vb=80.0))
        assert abs(got - drv.spl) < sb.SENS_TOL, f"{drv.name}: {got:.1f} against {drv.spl}"
    assert lw.spl > 0.0


# ---------------------------------------------------------------------- the port

def test_the_port_area_is_the_one_that_keeps_the_air_under_the_chuffing_limit():
    area = sb.default_port_area(VENTED)
    sized = VENTED.with_(port_area=area)
    speed = math.sqrt(2.0) * sb.port_flow_peak(sized) / (area * 1e-6)  # m3/s through mm2
    assert speed == pytest.approx(0.8 * sb.PORT_VMAX, rel=0.02)
    assert sb.default_port_area(sb.clamp(VENTED.with_(port_count=2))) == pytest.approx(
        0.5 * area)
    assert sb.port_flow_peak(VENTED.with_(port_area=0.5 * area)) == pytest.approx(
        sb.port_flow_peak(sized))


@pytest.mark.parametrize("kind", sorted(sb.PORT_KINDS))
def test_the_mouth_of_every_port_kind_has_the_area_of_the_port(kind):
    d = sb.clamp(VENTED.with_(port_kind=kind))
    port = sb.port_of(d)
    m = sb.port_mouth(d, port)
    assert m["area"] == pytest.approx(port["area"])
    assert m["count"] == port["count"] == sb.PORT_KINDS[kind]["count"][0]
    if kind == "round":
        assert m["width"] == pytest.approx(m["height"])
        assert math.pi / 4.0 * m["width"] ** 2 == pytest.approx(m["area"])
    elif kind == "slot":
        assert m["width"] * m["height"] == pytest.approx(m["area"])
        assert m["width"] > m["height"]                      # it lies on its side
        assert m["height"] <= sb.SLOT_MAX + 1e-9
    else:
        assert m["corners"] and m["width"] == pytest.approx(m["height"])
        assert 0.5 * m["width"] ** 2 == pytest.approx(m["area"])   # a right triangle


@pytest.mark.parametrize("kind,side,want", (("round", "bottom", "front"),
                                            ("corners", "side", "front"),
                                            ("slot", "bottom", "bottom"),
                                            ("slot", "side", "left")))
def test_the_mouth_is_cut_in_the_panel_the_port_belongs_to(kind, side, want):
    assert sb.port_mouth(VENTED.with_(port_kind=kind, port_side=side))["panel"] == want


def test_the_port_takes_room_out_of_the_air_of_the_box():
    assert sb.port_volume(SEALED) == 0.0
    volume = sb.port_volume(VENTED)
    assert volume > 0.0
    m = sb.port_mouth(VENTED, sb.port_of(VENTED))
    assert volume == pytest.approx(m["outer"] * m["count"] * sb.port_of(VENTED)["lphys"] * 1e-6)
    assert sb.port_volume(VENTED.with_(fb=30.0)) > volume       # a longer tube for a lower C


def test_a_port_that_does_not_fit_in_the_box_is_reported():
    assert sb.port_fits(VENTED)
    assert not sb.port_fits(VENTED.with_(vb=15.0, fb=18.0))
    assert len(sb.warnings(VENTED.with_(vb=15.0, fb=18.0))) >= 2


def test_the_air_speed_of_a_port_that_is_too_small_is_reported():
    small = VENTED.with_(port_area=600.0)
    assert len(sb.port_warnings(small)) > len(sb.port_warnings(VENTED))
    assert sb.warnings(small)


# -------------------------------------------------------------------- the cabinet

def test_the_cabinet_holds_at_least_the_air_the_alignment_asked_for():
    for d in (SEALED, VENTED, VENTED.with_(count=4), VENTED.with_(port_kind="corners")):
        air = sb.air_volume(d)
        assert air["net"] >= air["target"] - 0.5
        assert air["net"] == pytest.approx(air["gross"] - air["driver"] - air["port"]
                                           - air["bracing"])
        assert air["driver"] == pytest.approx(d.count * sb.driver_displacement(DRV))
        assert air["gross"] > air["net"] > 0.0


def test_the_lock_shape_keeps_the_measures_the_user_filled_in():
    cab = sb.cabinet(SEALED.with_(shape="lock", lock_width=400.0, lock_height=900.0))
    bw, bd, bh = cab["inner"]
    assert bh >= 900.0 and bw >= 400.0
    assert cab["design"].shape == "lock"
    air = sb.air_volume(SEALED.with_(shape="lock", lock_width=400.0, lock_height=900.0))
    assert air["net"] > 0.0


def test_the_lock_shape_scales_the_depth_so_the_air_remains_available():
    small = sb.Design(DRV, box="vented", alignment="manual", vb=400.0, fb=40.0,
                      shape="lock", lock_width=420.0, lock_height=430.0)
    air = sb.air_volume(small)
    assert air["net"] >= air["target"] - 0.5


def test_the_depth_is_never_less_than_the_magnet_of_the_driver():
    thin = sb.cabinet(sb.Design(DRV, box="sealed", alignment="manual", vb=8.0))
    assert thin["inner"][1] >= DRV.depth
    assert thin["air"]["net"] > 0.0


def test_the_bracing_takes_its_percentage_of_the_box():
    air = sb.air_volume(SEALED.with_(extra=20.0))
    assert air["bracing"] == pytest.approx(0.2 * air["gross"], rel=1e-6)
    assert air["net"] < sb.air_volume(SEALED)["gross"]
    assert sb.air_volume(SEALED)["bracing"] == 0.0


def test_the_same_design_keeps_the_cabinet_it_once_had():
    assert sb.cabinet(SEALED) is sb.cabinet(SEALED)
    assert sb.cabinet(SEALED) is not sb.cabinet(SEALED.with_(thickness=25.0))
    assert sb.cabinet(SEALED)["inner"] != sb.cabinet(SEALED.with_(vb=300.0))["inner"]


def test_the_built_design_is_the_box_you_actually_build():
    flat = sb.Design(DRV, box="vented", alignment="flat")
    built = sb.built_design(flat)
    assert built.vb == pytest.approx(round(sb.air_volume(flat)["net"], 3))
    assert built.fb > 0.0 and built.vb > 0.0
    assert built.driver is DRV
    assert sb.box_resonance(built) == pytest.approx(built.fb)


# ------------------------------------------------------- the drivers on the baffle

@pytest.mark.parametrize("n,want", ((1, (1, 1)), (2, (2, 1)), (3, (2, 2)), (4, (2, 2)),
                                    (5, (3, 2)), (6, (3, 2)), (7, (3, 3)), (8, (3, 3))))
def test_the_drivers_stand_in_a_grid_as_square_as_it_gets(n, want):
    cols, rows = sb._grid(n)
    assert (cols, rows) == want
    assert cols * rows >= n and (cols - 1) * rows < n


def test_the_baffle_grows_with_the_drivers_and_with_the_port():
    od = DRV.frame
    one = sb.driver_layout(SEALED)["need"]
    four = sb.driver_layout(SEALED.with_(count=4))["need"]
    assert one == pytest.approx((od + 2 * sb.BAFFLE_MARGIN,) * 2)
    assert four[0] > one[0] and four[1] > one[1]
    slot = sb.driver_layout(VENTED.with_(port_kind="slot"))["need"]
    assert slot == pytest.approx(one)                       # a slot is not on the baffle
    round_port = sb.driver_layout(VENTED)["need"]
    mouth = sb.port_mouth(VENTED)["height"]
    assert round_port[1] == pytest.approx(one[1] + 2.0 * sb.BAFFLE_MARGIN + mouth)
    corners = sb.driver_layout(VENTED.with_(port_kind="corners"))
    leg = corners["mouth"][1]
    assert corners["corners"]
    assert corners["need"][1] == pytest.approx(slot[1] + 2.0 * (2 * sb.BAFFLE_MARGIN + leg))


def test_the_drivers_stay_in_the_middle_of_a_baffle_that_is_bigger_than_they_need():
    lay = sb.driver_layout(VENTED.with_(count=4), 1200.0, 1400.0)
    xs = [p[0] for p in lay["drivers"]]
    ys = [p[1] for p in lay["drivers"]]
    od = lay["od"]
    assert min(xs) - 0.5 * od == pytest.approx(1200.0 - max(xs) - 0.5 * od, abs=1e-6)
    assert max(ys) + 0.5 * od <= 1400.0 - sb.BAFFLE_MARGIN + 1e-6
    assert len(lay["drivers"]) == 4 and len(lay["port"]) == 1
    assert max(p[1] + 0.5 * lay["mouth"][1] for p in lay["port"]) < min(ys) - 0.5 * od


def test_without_a_baffle_the_layout_only_knows_what_it_needs():
    lay = sb.driver_layout(SEALED)
    assert lay["drivers"] == [] and lay["port"] == []
    assert lay["grid"] == (1, 1) and lay["od"] == DRV.frame


# ------------------------------------------------------------- the panels and holes

@pytest.mark.parametrize("d", (
    pytest.param(SEALED, id="sealed"),
    pytest.param(VENTED, id="round"),
    pytest.param(VENTED.with_(port_kind="slot"), id="slot-bottom"),
    pytest.param(VENTED.with_(port_kind="slot", port_side="side"), id="slot-side"),
    pytest.param(VENTED.with_(port_kind="corners"), id="corners"),
    pytest.param(VENTED.with_(count=4), id="four-drivers"),
    pytest.param(VENTED.with_(thickness=sb.THICKNESS_MAX), id="thick-walls"),
))
def test_every_hole_stays_inside_the_flat_of_its_own_panel(d):
    cab = sb.cabinet(d)
    for it in sb.design_panels(d):
        x0, y0, x1, y1 = flat_area(it["name"], cab)
        m = sb.BAFFLE_MARGIN
        for loop in it["holes"]:
            q = np.asarray(loop, dtype=float)
            assert q[:, 0].min() >= x0 + m - 1e-6, f"{it['name']}: a hole cuts the joint"
            assert q[:, 0].max() <= x1 - m + 1e-6, f"{it['name']}: a hole cuts the joint"
            assert q[:, 1].min() >= y0 + m - 1e-6, f"{it['name']}: a hole cuts the joint"
            assert q[:, 1].max() <= y1 - m + 1e-6, f"{it['name']}: a hole cuts the joint"
        assert it["fits"], f"{it['name']} does not fit"


def test_the_front_carries_the_seat_of_every_driver_with_its_bolts():
    front = [it for it in sb.design_panels(SEALED.with_(count=2)) if it["name"] == "front"][0]
    assert len(front["holes"]) == 2 * (1 + DRV.bolts)
    assert front["note"]
    holes = [it for it in sb.design_panels(SEALED) if it["name"] == "front"][0]["holes"]
    assert len(holes) == 1 + DRV.bolts
    q = np.asarray(holes[0], dtype=float)
    seat_d = float((q.max(axis=0) - q.min(axis=0)).max())
    center = 0.5 * (q.min(axis=0) + q.max(axis=0))
    assert seat_d == pytest.approx(DRV.cutout + sb.CUT_CLEAR, rel=1e-3)
    for loop in holes[1:]:
        b = np.asarray(loop, dtype=float)
        bolt_d = float((b.max(axis=0) - b.min(axis=0)).max())
        bolt_c = 0.5 * (b.min(axis=0) + b.max(axis=0))
        assert bolt_d == pytest.approx(DRV.bolt_d + sb.BOLT_CLEAR, rel=1e-3)
        assert np.linalg.norm(bolt_c - center) == pytest.approx(0.5 * DRV.bolt_circle,
                                                                 rel=1e-3)


def test_a_driver_without_a_bolt_circle_only_gets_its_seat():
    plain = Driver(name="Lijm", fs=35.0, qts=0.35, vas=45.0, sd=800.0, xmax=6.0, re=6.0,
                   cutout=383.0, frame=395.0, depth=150.0, bolts=0, bolt_circle=0.0)
    front = [it for it in sb.design_panels(sb.Design(plain, box="sealed",
                                                     alignment="manual", vb=60.0))
             if it["name"] == "front"][0]
    assert len(front["holes"]) == 1


def test_the_back_carries_the_terminal_plate_and_nothing_else():
    back = [it for it in sb.design_panels(VENTED) if it["name"] == "back"][0]
    assert len(back["holes"]) == 1
    assert back["note"]
    q = np.asarray(back["holes"][0], dtype=float)
    assert q[:, 0].min() > 0.0 and q[:, 1].min() > 0.0
    none = [it for it in sb.design_panels(VENTED.with_(terminal=0.0))
            if it["name"] == "back"][0]
    assert none["holes"] == [] and none["note"] == ""


def test_a_hole_that_does_not_fit_is_reported_with_the_name_of_its_panel():
    big = sb.panel_holes(VENTED.with_(terminal=1200.0))
    assert not big["back"]["fits"]
    assert all(v["fits"] for k, v in big.items() if k != "back")
    said = sb.warnings(VENTED.with_(terminal=1200.0))
    assert len(said) == 1
    assert str(boxgen.PANEL_LABELS["back"]) in said[0]
    wide = sb.panel_holes(VENTED.with_(port_kind="slot", port_area=400000.0))
    assert not wide["bottom"]["fits"]
    assert str(boxgen.PANEL_LABELS["bottom"]) in sb.warnings(
        VENTED.with_(port_kind="slot", port_area=400000.0))[-1]


def test_a_slot_along_the_bottom_is_cut_in_the_bottom_and_not_in_the_baffle():
    d = sb.clamp(VENTED.with_(port_kind="slot"))
    items = {it["name"]: it for it in sb.design_panels(d)}
    assert items["bottom"]["holes"] and items["bottom"]["note"]
    assert len(items["front"]["holes"]) == 1 + DRV.bolts
    assert not items["left"]["holes"] and not items["right"]["holes"]


def test_the_corner_ports_lie_in_all_four_corners_of_the_baffle():
    d = VENTED.with_(port_kind="corners")
    cab = sb.cabinet(d)
    bw, bd, bh = cab["inner"]
    front = [it for it in sb.design_panels(d) if it["name"] == "front"][0]
    corners = [(0.0, 0.0), (bw, 0.0), (0.0, bh), (bw, bh)]
    assert len(front["holes"]) == 1 + DRV.bolts + 4
    for (cx, cy) in corners:
        near = [h for h in front["holes"]
                if np.hypot(np.asarray(h)[:, 0] - cx, np.asarray(h)[:, 1] - cy).min()
                < 2.0 * sb.BAFFLE_MARGIN]
        assert near, f"no mouth near the corner ({cx}, {cy})"


# --------------------------------------------------- the cut list, the saw and the 3D

def test_the_cut_list_has_one_row_per_panel_with_room_for_the_fingers():
    rows = sb.cut_list(VENTED)
    cab = sb.cabinet(VENTED)
    bw, bd, bh = cab["inner"]
    assert [r["name"] for r in rows] == [str(boxgen.PANEL_LABELS[k]) for k in sb.PANELS]
    assert [r["qty"] for r in rows] == [1] * 6
    assert all(r["thickness"] == cab["thickness"] for r in rows)
    assert rows[0]["width"] >= bw and rows[0]["height"] >= bd       # bottom
    assert rows[1]["width"] >= bw and rows[1]["height"] >= bh       # front
    assert rows[1]["note"] and rows[2]["note"]                      # seat and terminal
    assert all(r["width"] > 0.0 and r["height"] > 0.0 for r in rows)


def test_the_cut_list_text_is_a_table_of_those_rows():
    lines = sb.cut_list_text(VENTED).splitlines()
    assert len(lines) == 7
    head = lines[0].split()
    assert len(head) >= 5
    for line, row in zip(lines[1:], sb.cut_list(VENTED)):
        assert line.split()[-1] == str(row["width"]) or str(row["width"]) in line.split()
        assert row["name"] in line


def test_the_drawing_takes_the_holes_along_with_their_panel():
    dr = sb.cabinet_drawing(VENTED, labels=False)
    cut = default_layer_names("cut")[0]
    items = {i + 1: it for i, it in enumerate(sb.design_panels(VENTED))}
    per = {}
    for p in dr.paths:
        assert p.layer == cut
        out = per.setdefault(p.src, [])
        out.append(p)
    assert sorted(per) == sorted(items)
    for src, paths in per.items():
        outlines = [p for p in paths if p.filled]
        holes = [p for p in paths if not p.filled]
        assert len(outlines) == 1, f"panel {src} has no single outline"
        assert len(holes) == len(items[src]["holes"])
        lo = np.asarray(outlines[0].pts).min(axis=0)
        hi = np.asarray(outlines[0].pts).max(axis=0)
        for h in holes:                                     # holes are on their own panel
            q = np.asarray(h.pts, dtype=float)
            assert q[:, 0].min() >= lo[0] - 1e-6 and q[:, 0].max() <= hi[0] + 1e-6
            assert q[:, 1].min() >= lo[1] - 1e-6 and q[:, 1].max() <= hi[1] + 1e-6


def test_the_panels_on_the_sheet_do_not_overlap():
    dr = sb.cabinet_drawing(VENTED, gap=2.0, labels=False)
    boxes = []
    for p in dr.paths:
        if not p.filled:
            continue
        q = np.asarray(p.pts, dtype=float)
        boxes.append((float(q[:, 0].min()), float(q[:, 0].max())))
    boxes.sort()
    for (a0, a1), (b0, b1) in zip(boxes, boxes[1:]):
        assert a1 <= b0 + 1e-6


def test_the_drawing_uses_the_layers_of_the_sheet_it_joins():
    dr = sb.cabinet_drawing(VENTED, layer="Knip", label_layer=None, labels=False)
    assert "Knip" in dr.layers
    assert all(p.layer == "Knip" for p in dr.paths)
    assert default_layer_names("cut")[0] not in dr.layers
    assert default_layer_names("engrave")[0] not in dr.layers
    assert set(dr.layers) == {"0", "Knip"}                # the base layer is always there


def test_the_manifolds_are_the_panels_with_their_holes_cut_through():
    mans = sb.cabinet_manifolds(VENTED)
    items = sb.design_panels(VENTED)
    assert len(mans) == len(items) == 6
    assert all(m.volume() > 0.0 for m in mans)
    total = sum(m.volume() for m in mans)
    whole = mf.Manifold.batch_boolean(mans, mf.OpType.Add)
    assert whole.volume() == pytest.approx(total, rel=1e-9)     # no two panels overlap
    for it, man in zip(items, mans):
        area = abs(polygon_area(np.asarray(it["panel"].points, dtype=float)))
        for q in it["holes"]:
            area -= abs(polygon_area(np.asarray(q, dtype=float)))
        assert man.volume() * 1e-9 == pytest.approx(area * it["panel"].thickness * 1e-9,
                                                   rel=0.02)


def test_the_holes_are_gone_in_the_3d_model():
    items = sb.design_panels(VENTED)
    mans = sb.cabinet_manifolds(VENTED)
    for it, man in zip(items, mans):
        plain = boxgen.panels_to_manifolds([it["panel"]])[0]
        if it["holes"]:
            assert man.volume() < plain.volume() - 1e3
        else:
            assert man.volume() == pytest.approx(plain.volume(), rel=1e-6)


# ------------------------------------------------------------ what the dialog shows

def test_the_summary_is_a_table_of_ready_texts():
    for d in (SEALED, VENTED, VENTED.with_(count=3, port_kind="corners")):
        rows = sb.summary(d)
        assert len(rows) >= 10
        assert all(len(r) == 2 and isinstance(r[0], str) and r[0] for r in rows)
        assert all(isinstance(r[1], str) and r[1] for r in rows)
        assert DRV.name in " ".join(r[1] for r in rows)
    values = " ".join(r[1] for r in sb.summary(SEALED))
    assert str(sb.BOX_LABELS["sealed"]) in values
    assert str(sb.BOX_LABELS["vented"]) not in values


def test_a_sound_design_has_nothing_to_complain_about():
    assert sb.warnings(SEALED) == []
    assert sb.warnings(VENTED) == []


def test_a_datasheet_that_is_far_off_the_model_is_reported():
    off = replace(DRV, spl=135.0)
    said = sb.warnings(SEALED.with_(driver=off))
    assert len(said) == 1
    assert "135" in said[0]                                 # the number of the datasheet
    assert "120" not in said[0]
    assert sb.warnings(SEALED.with_(driver=replace(DRV, spl=0.0))) == []


def test_a_driver_without_data_cannot_be_turned_into_a_response():
    blank = Driver(name="leeg")
    with pytest.raises(ValueError, match="has no Fs"):
        sb.response(blank, sb.Design(blank, box="sealed", alignment="manual", vb=60.0))
    with pytest.raises(ValueError, match="has no Fs"):
        sb.summary(sb.Design(blank, box="sealed", alignment="manual", vb=60.0))
    assert sb.warnings(sb.Design(blank, box="sealed", alignment="manual", vb=60.0)) == []


@pytest.mark.parametrize("box", sb.BOX_TYPES)
def test_every_built_in_driver_gives_a_cabinet_that_can_be_cut(box):
    for drv in KNOWN:
        d = sb.Design(drv, box=box, alignment="manual", vb=80.0, fb=40.0, power=150.0)
        air = sb.air_volume(d)
        assert air["net"] >= air["target"] - 0.5, drv.name
        assert air["net"] == pytest.approx(air["gross"] - air["driver"] - air["port"]
                                           - air["bracing"])
        items = sb.design_panels(d)
        assert [it["name"] for it in items] == list(sb.PANELS)
        assert all(it["fits"] for it in items), drv.name
        assert len(sb.cut_list(d)) == 6
        assert len(sb.cabinet_manifolds(d)) == 6


def test_the_flat_alignment_makes_a_passband_that_is_flat():
    flat = sb.built_design(sb.Design(DRV, box="vented", alignment="flat"))
    band = sb.bandwidth(flat)
    assert flat.vb > 0.0 and flat.fb > 0.0
    assert band["ripple"] <= sb.FLAT_RIPPLE
    assert band["f3"] > 0.0


def test_a_compact_alignment_trades_low_end_for_room():
    flat = sb.cabinet(sb.Design(DRV, box="vented", alignment="flat"))["design"]
    compact = sb.cabinet(sb.Design(DRV, box="vented", alignment="compact"))["design"]
    assert compact.fb > flat.fb                      # it stops trying to go very low
    assert compact.vb <= flat.vb * 1.02              # and it does not ask for more air
