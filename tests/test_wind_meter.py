"""Wind meters: a printed cup anemometer that turns on a 608 skate bearing.

`wind_meter.wind_meter` gives the meter as two closed volumes on `z = 0`, 10 mm apart: the rotor -
a hub with a pocket for the bearing and a magnet, and `cups` half-sphere cups on arms, every one of
them opening the same way round - and the post with the bearing shoulder, the spigot for the 8 mm
bore, a disc for the reed switch under the rotor and a socket for a broom stick.

These tests weigh the meter against that: two pieces on the bed built in under two seconds; the
608 pressing into its pocket and the spigot into the bearing bore; every cup opening the same way
round, with a shell `wall` thick and a foot clear of its neighbours; the magnet pocket where the
reed switch looks for it and solid where there is no magnet; the socket taking a 20 mm stick; the
wind speed a turn a second means; every range refused; and the dialog that builds the meter and
remembers it, with Wind Meter last in Home and Desk.

Run with:  python -m pytest tests/test_wind_meter.py
"""
import math
import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import manifold3d as mf  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from PySide6.QtWidgets import QApplication  # noqa: E402

from volura import wind_meter  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

BASE = dict(cup=50.0, arm=70.0, cups=3, wall=1.6, magnet_d=6.0, magnet_h=3.0)
#: mm³ of sliver a boolean leaves behind where two faces of the parts coincide exactly
SLIVER = 1e-4


def part(**kw) -> mf.Manifold:
    return wind_meter.wind_meter(**dict(BASE, **kw))


def numbers(**kw) -> dict:
    return wind_meter.sizes(**dict(BASE, **kw))


def overlap(m, probe) -> float:
    """How much of two solids is the same: nothing when they only touch."""
    return (m ^ probe).volume()


def cyl(h, r, x, y, z=0.0) -> mf.Manifold:
    """A round post of radius `r` at (`x`, `y`), between the heights `z` and `z + h`."""
    return mf.Manifold.cylinder(h, r, r, 48).translate((x, y, z))


def pieces(m):
    """The two parts of a built meter: the rotor (the wide one) and the post."""
    ps = sorted(m.decompose(), key=lambda pc: -(pc.bounding_box()[3] - pc.bounding_box()[0]))
    assert len(ps) == 2, "the meter did not come as two pieces"
    return ps[0], ps[1]


def axes(m, s):
    """The axis of the rotor and of the post, in (x, y): the post stands GAP past the rotor and
    is round, so its axis is the middle of its bounding box and the rotor stands a known reach
    to its left."""
    _rotor, post = pieces(m)
    b = post.bounding_box()
    px, py = 0.5 * (b[0] + b[3]), 0.5 * (b[1] + b[4])
    return (px - 0.5 * s["span"] - wind_meter.GAP - 0.5 * wind_meter.DISC_D, py), (px, py)


# ------------------------------------------------------------------ the piece

def test_the_meter_is_two_pieces_on_the_bed_and_comes_fast():
    t = time.monotonic()
    m = part()
    dt = time.monotonic() - t
    assert dt < 2.0, f"the meter took {dt:.1f} s to build"
    assert m.status() == mf.Error.NoError and not m.is_empty()
    rotor, post = pieces(m)
    assert rotor.volume() > 0.0 and post.volume() > 0.0
    b = np.asarray(m.bounding_box(), dtype=float)
    assert b[2] == pytest.approx(0.0, abs=1e-6), "the meter does not stand on the bed"
    assert len(pieces(m)) == 2


def test_the_meter_with_four_cups_is_also_two_pieces():
    m = part(cups=4)
    assert m.status() == mf.Error.NoError
    assert len(m.decompose()) == 2, "a meter with four cups fell apart"
    b = np.asarray(m.bounding_box(), dtype=float)
    assert b[2] == pytest.approx(0.0, abs=1e-6)


def test_the_two_parts_stand_ten_millimetres_apart():
    s, m = numbers(), part()
    _rotor, post = pieces(m)
    rb, pb = _rotor.bounding_box(), post.bounding_box()
    assert pb[0] - rb[3] == pytest.approx(wind_meter.GAP, abs=0.5), \
        "the rotor and the post do not stand apart as asked"


# ------------------------------------------------------------------ the bearing

def test_the_bearing_presses_into_its_pocket():
    """The pocket takes a 608: a cylinder 22.0 mm across and 7 high stands in it without touching
    the rotor, and one 22.6 across does touch - the press fit is real."""
    s, m = numbers(), part()
    (r_ax, r_ay), _ = axes(m, s)
    rotor, _post = pieces(m)
    assert overlap(rotor, cyl(7.0, 11.0, r_ax, r_ay)) < 1.0, "the bearing does not fit"
    assert overlap(rotor, cyl(7.0, 11.3, r_ax, r_ay)) > 1.0, "the pocket is loose"
    # the axis found this way is the axis of the rotor
    assert overlap(rotor, cyl(8.0, 1.0, r_ax, r_ay, 10.0)) < SLIVER, "no shaft hole at the axis"
    assert overlap(rotor, cyl(8.0, 1.0, r_ax + s["hub_r"] - 1.5, r_ay, 10.0)) > 1.0, \
        "no hub wall beside the axis"


def test_the_spigot_fits_the_bearing_bore():
    """The bearing presses onto the spigot: a tube 8.0 mm inner, 22 outer and 7 high, stood on
    the shoulder, does not touch the post."""
    s, m = numbers(), part()
    _r, (p_ax, p_ay) = axes(m, s)
    _rotor, post = pieces(m)
    z = wind_meter.POST_H + wind_meter.SHOULDER_H
    tube = cyl(wind_meter.SPIGOT_H, 11.0, p_ax, p_ay, z) - cyl(wind_meter.SPIGOT_H + 2.0, 4.0,
                                                               p_ax, p_ay, z - 1.0)
    assert overlap(post, tube) < 1.0, "the spigot is thicker than the 8 mm bore"


# ------------------------------------------------------------------ the cups

def test_every_cup_opens_the_same_way_round():
    """For every cup the vector from the cup centre to the centre of its open side, crossed with
    the vector from the hub to the cup, has the same sign of z: the open sides all face the same
    way round the circle, so the wind turns the rotor one way."""
    s, m = numbers(), part()
    (r_ax, r_ay), _ = axes(m, s)
    rotor, _post = pieces(m)
    r, z = 0.5 * s["cup"], 0.5 * s["cup"] - wind_meter.FOOT
    rho = r - 0.5 * s["wall"]
    signs = []
    for k in range(s["cups"]):
        a = 2.0 * math.pi * k / s["cups"]
        cx, cy = r_ax + s["arm"] * math.cos(a), r_ay + s["arm"] * math.sin(a)
        ux, uy = -math.sin(a), math.cos(a)          # the counter-clockwise tangent
        dome = overlap(rotor, cyl(1.0, 0.4, cx + ux * rho, cy + uy * rho, z - 0.5))
        open_ = overlap(rotor, cyl(1.0, 0.4, cx - ux * rho, cy - uy * rho, z - 0.5))
        assert dome > 0.4, f"cup {k} has no dome on the tangent side"
        assert open_ < SLIVER, f"cup {k} is closed on the tangent side"
        # the dome stands on the +u side, so the open side faces -u
        v_open = (-ux * 0.5 * r, -uy * 0.5 * r, 0.0)
        v_hub = (s["arm"] * math.cos(a), s["arm"] * math.sin(a), 0.0)
        cross_z = v_open[0] * v_hub[1] - v_open[1] * v_hub[0]
        signs.append(1.0 if cross_z > 0.0 else -1.0)
    assert len(set(signs)) == 1 and signs[0] != 0.0, f"the cups open differently: {signs}"


def test_the_cups_do_not_touch_and_the_shell_is_as_thick_as_asked():
    """Between two neighbouring cups there is air, and the shell of a cup is `wall` millimetres
    thick: just inside its inside surface is empty and wall - 0.1 further out is solid."""
    s, m = numbers(), part()
    (r_ax, r_ay), _ = axes(m, s)
    rotor, _post = pieces(m)
    r, t = 0.5 * s["cup"], s["wall"]
    z = 0.5 * s["cup"] - wind_meter.FOOT
    near = 2.0 * s["arm"] * math.sin(math.pi / s["cups"])
    assert near >= s["cup"] + wind_meter.CUP_CLEAR
    a0 = 0.0
    a1 = 2.0 * math.pi / s["cups"]
    mid_x = r_ax + 0.5 * s["arm"] * (math.cos(a0) + math.cos(a1))
    mid_y = r_ay + 0.5 * s["arm"] * (math.sin(a0) + math.sin(a1))
    assert overlap(rotor, cyl(2.0 * z, 2.0, mid_x, mid_y)) < SLIVER, \
        "the cups touch each other"
    for k in range(s["cups"]):
        a = 2.0 * math.pi * k / s["cups"]
        cx, cy = r_ax + s["arm"] * math.cos(a), r_ay + s["arm"] * math.sin(a)
        ux, uy = -math.sin(a), math.cos(a)
        for turn in (-60.0, 0.0, 60.0):              # directions inside the dome half
            b = a + math.pi / 2.0 + math.radians(turn)
            vx, vy = math.cos(b), math.sin(b)
            inside = overlap(rotor, cyl(1.0, 0.2, cx + vx * (r - t - 0.35),
                                        cy + vy * (r - t - 0.35), z - 0.5))
            solid = overlap(rotor, cyl(1.0, 0.2, cx + vx * (r - 0.1),
                                       cy + vy * (r - 0.1), z - 0.5))
            assert inside < SLIVER, f"cup {k} is not hollow at {turn} degrees"
            assert solid > 0.01, f"cup {k} is thinner than asked at {turn} degrees"


# ------------------------------------------------------------------ the magnet and the socket

def test_the_magnet_pocket_is_where_the_reed_switch_looks():
    """A cylinder magnet_d × magnet_h stands in its pocket without touching the rotor."""
    s, m = numbers(), part()
    (r_ax, r_ay), _ = axes(m, s)
    rotor, _post = pieces(m)
    assert overlap(rotor, cyl(s["magnet_h"], 0.5 * s["magnet_d"],
                              r_ax + s["magnet_r"], r_ay)) < 1.0, "the magnet does not fit"


def test_without_a_magnet_that_spot_is_solid():
    s, m = numbers(magnet_d=0.0), part(magnet_d=0.0)
    (r_ax, r_ay), _ = axes(m, s)
    rotor, _post = pieces(m)
    assert overlap(rotor, cyl(3.0, 1.0, r_ax + 15.4, r_ay)) > 1.0, \
        "there is a pocket where no magnet was asked for"


def test_the_socket_takes_a_broom_stick():
    """A 20 × 20 cylinder stands in the socket without touching the post."""
    s, m = numbers(), part()
    _r, (p_ax, p_ay) = axes(m, s)
    _rotor, post = pieces(m)
    assert overlap(post, cyl(wind_meter.SOCKET_H, 10.0, p_ax, p_ay)) < 1.0, \
        "the socket does not take a 20 mm stick"


# ------------------------------------------------------------------ the numbers

def test_wind_speed_is_a_turn_a_second_about_thirteen_decimetres_per_second():
    assert wind_meter.wind_speed(1.0, 70.0) == pytest.approx(2.0 * math.pi * 0.07 * 3.0)
    assert wind_meter.wind_speed(0.0, 70.0) == 0.0


def test_sizes_reports_the_meter_it_makes():
    s = numbers()
    assert s["cup"] == 50.0 and s["arm"] == 70.0 and s["cups"] == 3
    assert s["wall"] == 1.6 and s["magnet_d"] == 6.0 and s["magnet_h"] == 3.0
    assert s["circle_d"] == pytest.approx(140.0)
    assert s["span"] == pytest.approx(2.0 * (70.0 + 25.0))
    assert s["height"] > wind_meter.BEARING_H
    assert s["cup_volume"] > 0.0
    assert s["hub_r"] >= s["magnet_r"] + 0.5 * (s["magnet_d"] + 0.2)


def test_wind_note_names_the_circle_and_the_speed():
    note = wind_meter.wind_note(numbers())
    assert "140 mm" in note and "140.0" not in note and "1.3" in note, note


@pytest.mark.parametrize("kw", (dict(cup=20.0), dict(arm=200.0), dict(cups=5),
                                dict(cup=80.0, arm=40.0, cups=4), dict(magnet_d=1.5),
                                dict(cup="wide")))
def test_out_of_range_inputs_are_refused(kw):
    for call in (wind_meter.sizes, wind_meter.wind_meter):
        with pytest.raises(ValueError):
            call(**dict(BASE, **kw))


# ------------------------------------------------------------------ the interface

def test_the_dialog_builds_a_meter_and_remembers_it(monkeypatch, tmp_path):
    from PySide6.QtCore import QCoreApplication
    from PySide6.QtWidgets import QApplication, QDialog
    app = QApplication.instance() or QApplication(sys.argv[:1])
    import volura.app as app_module
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    w = app_module.MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()

    def fill(dlg):
        dlg.cup.setValue(60.0)
        dlg.arm.setValue(80.0)
        dlg.cups.setValue(4)
        dlg.wall.setValue(2.0)
        dlg.magnet_d.setValue(8.0)
        dlg.magnet_h.setValue(4.0)
        assert "160 mm" in dlg.note.text(), "the dialog does not show the circle the cups run on"
        dlg.cup.setValue(80.0)
        dlg.arm.setValue(40.0)
        assert "color" in dlg.note.styleSheet().lower(), "the error is not in the invalid colour"
        assert not dlg.buttonBox.button(dlg.buttonBox.StandardButton.Ok).isEnabled(), \
            "OK stays on while the cups would touch"
        dlg.cup.setValue(60.0)
        dlg.arm.setValue(80.0)
        assert "color" not in dlg.note.styleSheet().lower(), "the note stays in the error colour"
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    try:
        w.wind_meter_dialog()
        deadline = time.monotonic() + 20.0
        while len(w.doc.groups) < 1 and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.005)
        assert len(w.doc.groups) == 1, "no meter in the model"
        assert [g.name for g in w.doc.groups] == ["Wind meter"], "the group has another name"
        size = dict(cup=60.0, arm=80.0, cups=4, wall=2.0, magnet_d=8.0, magnet_h=4.0)
        ref = np.asarray(wind_meter.wind_meter(**size).bounding_box(), dtype=float)
        lo, hi = np.asarray(w.doc.groups[0].bbox(), dtype=float)
        assert lo[2] == pytest.approx(0.0, abs=1e-6), "the meter does not stand on the bed"
        assert hi[0] - lo[0] == pytest.approx(ref[3] - ref[0], abs=0.1), "not as wide as computed"
        assert hi[1] - lo[1] == pytest.approx(ref[4] - ref[1], abs=0.1), "not as deep as computed"
        assert hi[2] - lo[2] == pytest.approx(size["cup"] - wind_meter.FOOT, abs=0.1), \
            "the cups do not stand as high as they should"
        assert w.doc.undo() and not w.doc.groups, "one undo does not take the meter away again"
        settings = app_module.Settings()
        assert (settings.wind_meter_cup, settings.wind_meter_arm, settings.wind_meter_cups,
                settings.wind_meter_wall, settings.wind_meter_magnet_d,
                settings.wind_meter_magnet_h) == (60.0, 80.0, 4, 2.0, 8.0, 4.0)
        labels = [a.text().replace("&", "").replace("…", "")
                  for a in w.flat_actions(w.parts_category("Home and Desk"))]
        assert labels[-1] == "Wind Meter", "Wind Meter does not stand last in Home and Desk"
        assert labels.index("Wind Meter") == labels.index("Wall Hook") + 1
    finally:
        for key, value in (("wind_meter_cup", 50.0), ("wind_meter_arm", 70.0),
                           ("wind_meter_cups", 3), ("wind_meter_wall", 1.6),
                           ("wind_meter_magnet_d", 6.0), ("wind_meter_magnet_h", 3.0)):
            setattr(w.settings, key, value)
        w.settings.save()
        w.doc.dirty = False
        w.close()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))

@pytest.mark.parametrize("cups", (3, 4))
def test_no_arm_reaches_into_a_cup_or_across_its_open_side(cups):
    # the wind pushes into the bowl: the bowl and the half ball in front of the rim
    # must be empty of plastic, so the arm stops at the cup
    s = wind_meter._sizes(50.0, 70.0, cups, 1.6, 6.0, 3.0)
    rotor = wind_meter._rotor(s)
    r = 0.5 * s["cup"]
    for k in range(cups):
        turn = (0.0, 0.0, 360.0 * k / cups)
        centre = (s["arm"], 0.0, s["cup_z"])
        bowl = mf.Manifold.sphere(r - s["wall"] - 0.05, 48).translate(centre).rotate(turn)
        front = mf.Manifold.cube([4 * r, 2 * r, 4 * r]).translate((-2 * r, -2 * r - 0.05, -2 * r))
        mouth = (mf.Manifold.sphere(r - 0.05, 48) ^ front).translate(centre).rotate(turn)
        assert (rotor ^ bowl).volume() < 1.0, k
        assert (rotor ^ mouth).volume() < 1.0, k
    # and the arms still hold the cups: the rotor is one piece
    assert len(rotor.decompose()) == 1


def test_the_sensor_disc_prints_without_a_flat_overhang():
    # above the socket nothing of the post faces down more steeply than 45 degrees
    s = wind_meter._sizes(50.0, 70.0, 3, 1.6, 6.0, 3.0)
    mesh = wind_meter._post(s).to_mesh()
    v = np.asarray(mesh.vert_properties)[:, :3]
    bad = 0
    for tri in np.asarray(mesh.tri_verts):
        a, b, c = v[tri]
        n = np.cross(b - a, c - a)
        ln = float(np.linalg.norm(n))
        if ln < 1e-9 or (a[2] + b[2] + c[2]) / 3.0 < wind_meter.SOCKET_H + 1.0:
            continue
        if n[2] / ln < -0.71 - 0.01:
            bad += 1
    assert bad == 0
