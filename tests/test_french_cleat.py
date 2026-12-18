"""French cleats: a wall rail with a 45 degree top and the pieces that hang on it.

`french_cleat.french_cleat` gives one piece as a closed volume that lies on `z = 0` as it prints: a
**rail** of `length`, `height` and `thickness` with its top cut at 45 degrees and lying on its back
face, with a countersunk hole for a wood screw every `spacing` millimetres, and a **holder** - a
hook, a rod for a spool or a bin - whose back plate carries the same outline turned over on its
front face, so that its slope lies on the slope of the rail with `PLAY` of play.

These tests weigh the pieces against that: every kind is one volume that lies on the bed and is as
big as `sizes` says, the holder really hangs on the rail without touching it and rests on its slope,
the screw holes are where `sizes` puts them and a screw goes through every one of them, and every
number outside a range is refused.

Run with:  python -m pytest tests/test_french_cleat.py
"""
import math
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import manifold3d as mf  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from volura import french_cleat  # noqa: E402

#: the rounds are polygons, so a part is at most this far off
ABS = 0.02


def part(kind="rail", **kw) -> mf.Manifold:
    return french_cleat.french_cleat(kind=kind, **kw)


def numbers(kind="rail", **kw) -> dict:
    return french_cleat.sizes(kind=kind, **kw)


def bbox(m):
    """The bounding box of a manifold as (low, high)."""
    b = np.asarray(m.bounding_box(), dtype=float)
    return b[:3], b[3:]


def touches(m, probe) -> bool:
    """Whether a probe runs into the part anywhere: touching alone leaves a sliver of nothing."""
    return (m ^ probe).volume() > 1e-6


def hung(kind, thickness=18.0, height=60.0, **kw) -> mf.Manifold:
    """A holder that hangs on a rail of `thickness` and `height`, in the frame the wall is in."""
    return french_cleat.hang(part(kind, thickness=thickness, height=height, **kw), thickness,
                             height)


def rail(thickness=18.0, height=60.0, **kw) -> mf.Manifold:
    """A rail in the frame the wall is in: the wall on `y = 0`, the room towards +y, up +z."""
    return french_cleat.upright(part("rail", thickness=thickness, height=height, **kw))


# ------------------------------------------------------------------ the pieces

@pytest.mark.parametrize("kind", french_cleat.KINDS)
@pytest.mark.parametrize("thickness", (french_cleat.THICKNESS_MIN, french_cleat.THICKNESS_MAX))
def test_every_piece_is_one_closed_volume_that_lies_on_the_bed(kind, thickness):
    s, m = numbers(kind, thickness=thickness), part(kind, thickness=thickness)
    assert m.status() == mf.Error.NoError and not m.is_empty()
    assert len(m.decompose()) == 1, f"the {kind} fell apart"
    assert m.volume() > 0.0
    lo, hi = bbox(m)
    assert np.allclose(lo, 0.0, atol=1e-6), "the piece does not stand on its own corner"
    assert np.allclose(hi - lo, s["size"], atol=ABS), "the piece is not as big as sizes says"
    assert hi[2] == pytest.approx(s["size"][2], abs=ABS), "the piece does not lie on z = 0"


@pytest.mark.parametrize("kind", french_cleat.KINDS)
@pytest.mark.parametrize("thickness", (french_cleat.THICKNESS_MIN, french_cleat.THICKNESS_MAX))
def test_every_piece_is_the_same_at_the_corners_of_every_range(kind, thickness):
    small = dict(thickness=thickness, height=french_cleat.HEIGHT_MIN,
                 length=french_cleat.LENGTH_MIN, spacing=french_cleat.SPACING_MAX,
                 width=french_cleat.WIDTH_MIN, reach=french_cleat.REACH_MIN,
                 rod_d=french_cleat.ROD_D_MIN, bin_h=french_cleat.BIN_H_MIN)
    big = dict(small, thickness=thickness, height=french_cleat.HEIGHT_MAX,
               length=french_cleat.LENGTH_MAX, spacing=french_cleat.SPACING_MIN,
               width=french_cleat.WIDTH_MAX, reach=french_cleat.REACH_MAX,
               rod_d=french_cleat.ROD_D_MAX, bin_h=french_cleat.BIN_H_MAX)
    for kw in (small, big):
        m = part(kind, **kw)
        s = numbers(kind, **kw)
        assert m.status() == mf.Error.NoError and len(m.decompose()) == 1, f"{kind} fell apart"
        assert np.allclose(bbox(m)[1] - bbox(m)[0], s["size"], atol=ABS), \
            f"the {kind} is not as big as sizes says"


def test_the_default_rail_and_hook_are_the_sizes_the_dialog_shows():
    s = numbers()
    assert s["size"] == (french_cleat.LENGTH_DEFAULT, french_cleat.HEIGHT_DEFAULT,
                         french_cleat.THICKNESS_DEFAULT)
    assert numbers("hook")["size"] == (french_cleat.WIDTH_DEFAULT, french_cleat.HEIGHT_DEFAULT,
                                       french_cleat.PLATE + french_cleat.REACH_DEFAULT)
    assert numbers("rail", screw="5")["hole_d"] == pytest.approx(5.5)
    assert numbers("rail", screw="5")["head_d"] == pytest.approx(10.0)


def test_the_profile_is_a_strip_with_its_top_cut_at_45_degrees():
    pts = french_cleat.profile(18.0, 60.0)
    assert pts == [(0.0, 0.0), (18.0, 0.0), (18.0, 60.0), (0.0, 42.0)]
    sec = mf.CrossSection([pts])
    assert mf.Manifold.extrude(sec, 1.0).volume() == pytest.approx(
        18.0 * 60.0 - 0.5 * 18.0 * 18.0, rel=1e-9), "the top is not cut at 45 degrees"


# ------------------------------------------------------------------ the fit

@pytest.mark.parametrize("thickness", (french_cleat.THICKNESS_MIN, french_cleat.THICKNESS_MAX))
@pytest.mark.parametrize("kind", ("hook", "rod", "bin"))
def test_a_holder_hangs_on_the_rail_without_touching_it(kind, thickness):
    """The slope of the holder lies on the slope of the rail with PLAY of play between the two."""
    r, h = rail(thickness=thickness), hung(kind, thickness=thickness)
    assert (r ^ h).volume() < 1e-6, "the holder is inside the rail"
    down = r ^ h.translate((0.0, 0.0, -1.0))
    assert down.volume() > 1e-6, "the holder does not rest on the slope of the rail"


@pytest.mark.parametrize("thickness", (french_cleat.THICKNESS_MIN, french_cleat.THICKNESS_MAX))
@pytest.mark.parametrize("height", (french_cleat.HEIGHT_MIN, french_cleat.HEIGHT_MAX))
def test_a_holder_hangs_on_every_rail_it_is_made_for(thickness, height):
    for kind in ("hook", "rod", "bin"):
        r = rail(thickness=thickness, height=height)
        h = hung(kind, thickness=thickness, height=height)
        assert (r ^ h).volume() < 1e-6, f"the {kind} is inside the rail"


@pytest.mark.parametrize("thickness", (french_cleat.THICKNESS_MIN, french_cleat.THICKNESS_MAX))
def test_pulling_a_holder_out_of_the_wall_does_not_free_it(thickness):
    """The lower edge of the cleat stays behind the top of the slope of the rail, so pulling the
    holder towards you only presses the two slopes harder together."""
    t, h, r = thickness, 60.0, rail(thickness=thickness)
    hang = hung("hook", thickness=thickness, height=h)
    assert (r ^ hang.translate((0.0, 1.0, 0.0))).volume() > 1e-6, \
        "the holder comes free when it is pulled out of the wall"
    # the lower edge of the cleat: where the slope of the turned over outline starts, behind the
    # front edge of the rail and over its slope, with PLAY of play between the two
    rise = h - t + french_cleat.PLATE + french_cleat.PLAY * math.sqrt(2.0)
    edge = (french_cleat.PLATE, rise)                       # (y, z) of that edge
    assert edge[0] < t, "the lower edge of the cleat is in front of the rail"
    assert edge[1] - (edge[0] + h - t) == pytest.approx(french_cleat.PLAY * math.sqrt(2.0))


def overhang(m, limit=45.0) -> float:
    """The area in mm2 of the faces above the bed that face down steeper than `limit` degrees."""
    v = np.asarray(m.to_mesh().vert_properties, dtype=float)[:, :3]
    t = np.asarray(m.to_mesh().tri_verts, dtype=int)
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    n = np.cross(b - a, c - a)
    area = 0.5 * np.linalg.norm(n, axis=1)
    nz = n[:, 2] / np.maximum(2.0 * area, 1e-30)
    above = (a[:, 2] + b[:, 2] + c[:, 2]) / 3.0 > 0.2
    return float(area[above & (nz < -math.cos(math.radians(limit)) - 1e-3)].sum())


@pytest.mark.parametrize("thickness", (french_cleat.THICKNESS_MIN, french_cleat.THICKNESS_MAX))
@pytest.mark.parametrize("kind", ("rail", "hook", "rod"))
def test_a_piece_prints_without_a_ledge_in_the_air(kind, thickness):
    """The upturn of the hook rests on a slope and the stop disc of the rod on a cone; the rail has
    nothing above the bed that faces down. (The front of a bin is a bridge between its sides.)"""
    assert overhang(part(kind, thickness=thickness)) == pytest.approx(0.0, abs=1e-6)
    assert overhang(part(kind, thickness=thickness, reach=french_cleat.REACH_MAX,
                         rod_d=french_cleat.ROD_D_MAX)) == pytest.approx(0.0, abs=1e-6)


def test_the_cleat_of_a_holder_is_the_rail_turned_over():
    """The cleat stands on the front of the plate: as deep as the rail is thick at its upper edge
    and less towards its lower edge, where the 45 degree slope is."""
    t, h, width = 18.0, 60.0, 40.0
    m = part("hook", thickness=t, height=h, width=width)

    def deep(y, z):
        """Whether the piece has plastic in a 1 mm cube at (`y`, `z`) over the front of the plate."""
        cube = mf.Manifold.cube([2.0, 1.0, 1.0]) \
            .translate((0.5 * width - 1.0, y - 0.5, french_cleat.PLATE + z - 0.5))
        return (m ^ cube).volume() == pytest.approx(cube.volume(), rel=1e-6)

    assert deep(h - 1.0, t - 1.0), "the cleat is not as deep as the rail is thick at its top"
    assert deep(1.5, 0.5), "the cleat does not stand on the plate at its lower edge"
    assert not deep(1.5, t - 1.0), "the slope of the cleat does not come down to the plate"
    assert not deep(h - 1.0, t + 1.0), "the cleat is deeper than the rail is thick"


# ------------------------------------------------------------------ the screw holes

@pytest.mark.parametrize("length, spacing", ((200.0, 100.0), (50.0, 200.0), (400.0, 40.0),
                                             (400.0, 200.0), (50.0, 40.0)))
def test_the_rail_has_a_hole_every_spacing_and_a_screw_goes_through_it(length, spacing):
    s = numbers("rail", length=length, spacing=spacing, screw="4")
    m = part("rail", length=length, spacing=spacing, screw="4")
    d = 4.0
    assert len(s["holes_x"]) == max(1, int(math.floor(length / spacing)))
    assert m.genus() == len(s["holes_x"]), "a hole is not open through the rail"
    for x in s["holes_x"]:
        if len(s["holes_x"]) == 1 and length < spacing:
            assert x == pytest.approx(0.5 * length), \
                "a rail shorter than one spacing has its hole in its middle"
        else:
            assert x - 0.5 * spacing >= -1e-9 and x + 0.5 * spacing <= length + 1e-9, \
                f"the hole at {x} hangs over the end of the rail"
        pin = mf.Manifold.cylinder(s["thickness"] + 4.0, 0.5 * d, 0.5 * d, 32) \
            .translate((x, 0.5 * (s["height"] - s["thickness"]), -2.0))
        assert not touches(m, pin), f"there is no hole in the rail at {x}"
        assert touches(m, mf.Manifold.cylinder(0.4, 0.5 * s["head_d"] + 0.5,
                                               0.5 * s["head_d"] + 0.5, 32)
                       .translate((x, 0.5 * (s["height"] - s["thickness"]), 0.0))), \
            f"the hole at {x} is not countersunk for a head of {s['head_d']}"


@pytest.mark.parametrize("screw", french_cleat.SCREWS)
def test_the_hole_of_a_rail_is_a_clearance_hole_for_its_screw(screw):
    """A screw of `screw` millimetres goes through the hole with clearance, and its head does not."""
    d = float(screw)
    s = numbers("rail", screw=screw)
    m = part("rail", screw=screw)
    y = 0.5 * (s["height"] - s["thickness"])
    x = s["holes_x"][0]
    assert s["hole_d"] == pytest.approx(d + french_cleat.SCREW_CLEARANCE)
    assert s["head_d"] == pytest.approx(2.0 * d)
    assert not touches(m, mf.Manifold.cylinder(s["thickness"] + 4.0, 0.5 * d, 0.5 * d, 32)
                       .translate((x, y, -2.0))), "the screw does not fit its hole"
    assert touches(m, mf.Manifold.cylinder(s["thickness"] + 4.0, 0.5 * d + 0.5,
                                           0.5 * d + 0.5, 32).translate((x, y, -2.0))), \
        "the hole is wider than the clearance asks for"


# ------------------------------------------------------------------ the numbers

@pytest.mark.parametrize("key", ("thickness", "height", "length", "spacing", "width", "reach",
                                 "rod_d", "bin_h"))
@pytest.mark.parametrize("bad", (0.0, -1.0, 1e6, float("nan"), float("inf"), None, "wide"))
def test_a_number_outside_its_range_is_refused(key, bad):
    for name in (french_cleat.french_cleat, french_cleat.sizes):
        with pytest.raises(ValueError):
            name(**{key: bad})


@pytest.mark.parametrize("kind", ("", "Rail", "cleat", None, 3))
def test_an_unknown_piece_is_refused(kind):
    for name in (french_cleat.french_cleat, french_cleat.sizes):
        with pytest.raises(ValueError):
            name(kind=kind)


@pytest.mark.parametrize("screw", ("", "M4", "3", "4.5", None))
def test_an_unknown_screw_is_refused(screw):
    for name in (french_cleat.french_cleat, french_cleat.sizes):
        with pytest.raises(ValueError):
            name(screw=screw)


@pytest.mark.parametrize("bad", (0.0, -1.0, 1e6, float("nan"), None, "thick"))
def test_a_thickness_outside_its_range_is_refused(bad):
    with pytest.raises(ValueError):
        french_cleat.profile(bad, 60.0)


def test_sizes_reports_the_numbers_a_dialog_needs():
    s = numbers("rail", thickness=12.0, height=90.0, length=300.0, spacing=75.0, screw="5")
    assert s["kind"] == "rail" and s["thickness"] == 12.0 and s["height"] == 90.0
    assert s["length"] == 300.0 and s["spacing"] == 75.0 and s["screw"] == "5"
    assert s["holes_x"] == [37.5, 112.5, 187.5, 262.5], "the holes are not half a spacing in"
    assert s["size"] == (300.0, 90.0, 12.0)
    assert set(s) == {"kind", "thickness", "height", "screw", "width", "reach", "rod_d", "plate",
                      "arm", "upturn", "wall", "floor", "hole_d", "head_d", "length", "spacing",
                      "room", "holes_x", "bin_h", "size"}


def test_a_holder_needs_room_for_its_cleat_and_its_arm():
    s = numbers("rod", reach=french_cleat.REACH_MIN)
    assert s["room"] == max(french_cleat.REACH_MIN, french_cleat.ROOM)
    assert numbers("rod", reach=100.0)["room"] == 100.0


# ------------------------------------------------------------------ the interface

def test_the_dialog_builds_a_piece_and_remembers_it(monkeypatch, tmp_path):
    import time
    from PySide6.QtCore import QCoreApplication
    from PySide6.QtWidgets import QApplication, QDialog
    app = QApplication.instance() or QApplication(sys.argv[:1])
    import volura.app as app_module
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    w = app_module.MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()

    def fill(dlg):
        dlg.kind.setCurrentIndex(dlg.kind.findData("hook"))
        dlg.thickness.setCurrentIndex(dlg.thickness.findData("12"))
        dlg.height.setValue(45.0)
        dlg.width.setValue(30.0)
        dlg.reach.setValue(40.0)
        assert dlg.length.isEnabled() is False, "the fields of a rail are there for a hook"
        assert dlg.rod_d.isEnabled() is False and dlg.bin_h.isEnabled() is False
        assert "30" in dlg.info.text(), "the dialog does not show the size of the piece"
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    try:
        w.french_cleat_dialog()
        deadline = time.monotonic() + 20.0
        while not w.doc.groups and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.005)
        assert len(w.doc.groups) == 1, "no cleat in the model"
        lo, hi = np.asarray(w.doc.groups[0].bbox(), dtype=float)
        s = french_cleat.sizes(kind="hook", thickness=12.0, height=45.0, width=30.0, reach=40.0)
        assert lo[2] == pytest.approx(0.0, abs=1e-6), "the piece does not lie on the bed"
        assert hi[0] - lo[0] == pytest.approx(s["size"][0], abs=1e-3)
        assert hi[1] - lo[1] == pytest.approx(s["size"][1], abs=1e-3)
        assert hi[2] - lo[2] == pytest.approx(s["size"][2], abs=1e-3)
        settings = app_module.Settings()
        assert settings.french_cleat_kind == "hook"
        assert settings.french_cleat_thickness == 12.0 and settings.french_cleat_height == 45.0
        assert settings.french_cleat_width == 30.0 and settings.french_cleat_reach == 40.0
        labels = [a.text().replace("&", "").replace("…", "")
                  for a in w.flat_actions(w.parts_category("Home and Desk"))]
        assert labels.index("French Cleat") == labels.index("Door Wedge") + 1
    finally:
        w.settings.french_cleat_kind = "rail"
        w.settings.french_cleat_thickness = french_cleat.THICKNESS_DEFAULT
        w.settings.french_cleat_height = french_cleat.HEIGHT_DEFAULT
        w.settings.french_cleat_width = french_cleat.WIDTH_DEFAULT
        w.settings.french_cleat_reach = french_cleat.REACH_DEFAULT
        w.settings.save()
        w.doc.dirty = False
        w.close()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))