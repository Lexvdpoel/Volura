"""Bearing blocks: a housing for one ball bearing, as a pillow block or as a flange.

`bearing_block.bearing_block` gives a block as one closed volume that lies on its back face on
`z = 0`: a pocket of the outside of the bearing plus its fit, as deep as the bearing is wide plus
its lip, a shaft hole of the bore plus `SHAFT_PLAY` through that lip and a ring of `wall`
millimetres of plastic around it. A pillow block carries that ring on a web over a base with two
bolt holes through it along Y, teardropped so they print without support; the two flanges are bolted
from above with four or with two holes.

These tests weigh the part against that: every bearing in every kind is one piece that lies on the
bed, the bearing drops into its pocket and a fatter one does not, the shaft goes through, the bolts
of a pillow block miss the ring and its roof stays in the base, the bolts of a flange stand outside
the ring, nothing hangs over steeper than 45 degrees, and a size that is asked for outside its range
or a name that is not in the tables is refused. The dialog is tried the way the wall hook one is.

Run with:  python -m pytest tests/test_bearing_block.py
"""
import math
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import manifold3d as mf  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from volura import bearing_block  # noqa: E402

#: the pocket, the holes and their roofs are polygons, so a part is at most this far off
ABS = 0.05


def part(**kw) -> mf.Manifold:
    return bearing_block.bearing_block(**kw)


def numbers(**kw) -> dict:
    return bearing_block.sizes(**kw)


def bbox(m):
    """The bounding box of a manifold as (low, high)."""
    b = np.asarray(m.bounding_box(), dtype=float)
    return b[:3], b[3:]


def touches(m, probe) -> bool:
    """Whether a probe runs into the part anywhere.

    Two solids that only touch leave a sliver of a few ten-millionths of a mm³ behind, so that is
    not a touch; a pocket that is too small is off by whole millimetres.
    """
    return (m ^ probe).volume() > 1e-6


def rod(d, z0, z1, x=0.0, y=0.0) -> mf.Manifold:
    """A rod `d` across along the axis of the bearing, from `z0` to `z1` at (`x`, `y`).

    It is made of as many straight pieces as the part itself, so a rod that fits in its hole lies
    in that hole and leaves nothing behind.
    """
    return mf.Manifold.cylinder(z1 - z0, 0.5 * d, 0.5 * d,
                                bearing_block.SEGMENTS).translate((x, y, z0))


def bolt(d, x, z, y0, y1) -> mf.Manifold:
    """A rod `d` across along Y, from `y0` to `y1` at (`x`, `z`): the hole of a pillow block."""
    return (mf.Manifold.cylinder(y1 - y0, 0.5 * d, 0.5 * d, bearing_block.SEGMENTS)
            .rotate((90.0, 0.0, 0.0)).translate((x, y1, z)))


def triangles(m):
    """The unit normals, the centres and the areas of all triangles, pointing out of the part."""
    from volura import geom
    v, t = geom.mesh_arrays(m)
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    n = np.cross(b - a, c - a)
    area = 0.5 * np.linalg.norm(n, axis=1)
    return n / np.maximum(2.0 * area[:, None], 1e-30), (a + b + c) / 3.0, area


# ------------------------------------------------------------------ the part

BEARINGS = tuple(bearing_block.BEARINGS)


@pytest.mark.parametrize("kind", bearing_block.KINDS)
@pytest.mark.parametrize("bearing", BEARINGS)
def test_every_block_is_one_piece_that_lies_on_its_back(bearing, kind):
    s, m = numbers(bearing=bearing, kind=kind), part(bearing=bearing, kind=kind)
    assert m.status() == mf.Error.NoError and not m.is_empty()
    assert m.volume() > 0.0, "the block is hollow"
    assert len(m.decompose()) == 1, "the block fell apart"
    lo, hi = bbox(m)
    assert lo[2] == 0.0, "the block does not lie on its back on z = 0"
    assert hi[2] == pytest.approx(s["outer"][2], abs=ABS), "the block is not as deep as it is"
    assert np.allclose(hi[:2] - lo[:2], s["outer"][:2], atol=ABS), \
        "the block is not as big as sizes() says"


@pytest.mark.parametrize("kind", bearing_block.KINDS)
@pytest.mark.parametrize("bearing", BEARINGS)
def test_the_bearing_drops_into_its_pocket_and_a_fatter_one_does_not(bearing, kind):
    s, m = numbers(bearing=bearing, kind=kind), part(bearing=bearing, kind=kind)
    y = s["centre"]
    assert not touches(m, rod(s["outside"], s["lip"], s["depth"], 0.0, y)), \
        "the bearing does not fit in its pocket"
    assert touches(m, rod(s["pocket"] + 0.5, s["lip"], s["depth"], 0.0, y)), \
        "the pocket is wider than its fit asks"


@pytest.mark.parametrize("kind", bearing_block.KINDS)
@pytest.mark.parametrize("bearing", BEARINGS)
def test_the_shaft_goes_straight_through(bearing, kind):
    """The shaft hole is the bore plus SHAFT_PLAY, so the axle turns clear of the pocket."""
    s, m = numbers(bearing=bearing, kind=kind), part(bearing=bearing, kind=kind)
    y = s["centre"]
    assert s["shaft"] == pytest.approx(s["bore"] + bearing_block.SHAFT_PLAY)
    assert not touches(m, rod(s["bore"], -1.0, s["foot"] + 1.0, 0.0, y)), "the axle does not go " \
        "through"
    assert touches(m, rod(s["shaft"] + 1.0, 0.0, s["lip"], 0.0, y)), \
        "the lip has no shoulder for the axle"


# ------------------------------------------------------------------ the bolts of a pillow block

@pytest.mark.parametrize("screw", tuple(bearing_block.SCREWS))
@pytest.mark.parametrize("slots", (False, True))
def test_the_bolts_of_a_pillow_block_miss_the_ring_and_the_pocket(screw, slots):
    """The bolt holes run through the base only: a rod in one of them meets nothing, and what is
    left of the block once its pocket is taken out is still one piece."""
    s = numbers(kind="pillow", screw=screw, slots=slots)
    m = part(kind="pillow", screw=screw, slots=slots)
    d, z = s["hole"], s["bolt_z"]
    run = max(bearing_block.SLOT - d, 0.0)
    for x in s["bolt_x"]:
        for dx in (-0.5 * run, 0.0, 0.5 * run):
            assert not touches(m, bolt(d, x + dx, z, -2.0, s["base"] + 2.0)), \
                f"there is no hole at {x + dx:g} mm beside the ring"
    assert len((m - rod(s["pocket"], s["lip"], s["foot"] + 1.0, 0.0, s["centre"])).decompose()) \
        == 1, "a bolt hole cut the ring open"


@pytest.mark.parametrize("screw", tuple(bearing_block.SCREWS))
@pytest.mark.parametrize("slots", (False, True))
def test_the_teardrop_of_a_bolt_stays_in_its_base(screw, slots):
    """A horizontal hole closes on a roof of 45 degrees, so it needs no support; that roof and the
    hole under it both stay inside the base, which is deep enough for the head of the screw."""
    for bearing in BEARINGS:
        s = numbers(bearing=bearing, kind="pillow", screw=screw, slots=slots)
        r, run = 0.5 * s["hole"], max(bearing_block.SLOT - s["hole"], 0.0)
        assert s["bolt_z"] - r > 0.0, "the hole is open through the bottom of the base"
        assert s["bolt_z"] + r * math.sqrt(2.0) + 0.5 * run <= s["foot"] + 1e-9, \
            "the roof of the hole comes out of the top of the base"
        assert s["foot"] == pytest.approx(max(s["depth"], s["head"] + bearing_block.HEAD_ROOM))


@pytest.mark.parametrize("screw", tuple(bearing_block.SCREWS))
def test_a_slot_is_as_long_as_it_is_asked_to_be(screw):
    """With slots the hole is a stadium SLOT millimetres long along X; a hole that is already wider
    than that stays a round one."""
    s = numbers(kind="pillow", screw=screw, slots=True)
    run = max(bearing_block.SLOT - s["hole"], 0.0)
    assert run >= 0.0
    m = part(kind="pillow", screw=screw, slots=True)
    x = s["bolt_x"][0]
    assert not touches(m, bolt(s["hole"], x, s["bolt_z"], -2.0, s["base"] + 2.0))
    if run > 0.0:
        assert not touches(m, bolt(s["hole"], x - 0.5 * run, s["bolt_z"], -2.0, s["base"] + 2.0)), \
            "the slot does not reach as far as it is"
        assert touches(m, bolt(s["hole"], x - 0.5 * run - 0.5, s["bolt_z"], -2.0,
                               s["base"] + 2.0)), "the slot is longer than it is"


# ------------------------------------------------------------------ the bolts of a flange

@pytest.mark.parametrize("kind", ("flange4", "flange2"))
@pytest.mark.parametrize("screw", tuple(bearing_block.SCREWS))
def test_the_bolts_of_a_flange_stand_outside_the_ring(kind, screw):
    """A flange is bolted from above, so its holes run straight through the plate; they stand far
    enough from the axis that they never come near the pocket."""
    s = numbers(kind=kind, screw=screw)
    m = part(kind=kind, screw=screw)
    assert len(s["bolt_x"]) == (4 if kind == "flange4" else 2), "the flange has the wrong bolts"
    for x, y in zip(s["bolt_x"], s["bolt_y"]):
        assert math.hypot(x, y) - 0.5 * s["hole"] >= 0.5 * s["ring"] - 1e-9, \
            "a bolt hole cuts into the ring"
        assert not touches(m, rod(s["hole"], -1.0, s["foot"] + 1.0, x, y)), \
            f"there is no hole at ({x:g}, {y:g})"


# ------------------------------------------------------------------ printing on its back

@pytest.mark.parametrize("kind", bearing_block.KINDS)
@pytest.mark.parametrize("screw", tuple(bearing_block.SCREWS))
def test_nothing_hangs_over_steeper_than_45_degrees(kind, screw):
    """The block lies on its back with its pocket open upwards and its horizontal bolt holes are
    teardropped, so no face hangs over steeper than 45 degrees."""
    m = part(kind=kind, screw=screw, slots=True)
    n, c, area = triangles(m)
    keep = area > 1e-9
    assert (n[keep][c[keep][:, 2] < 1e-9][:, 2] < -0.99).all(), \
        "the triangles do not face out of the part"
    down = keep & (n[:, 2] < -np.sin(np.pi / 4.0) - 0.01) & (c[:, 2] > 1e-6)
    assert not down.any(), "a face overhangs steeper than 45 degrees, so it needs support"


# ------------------------------------------------------------------ the numbers

def test_the_default_block_is_a_pillow_for_a_608():
    s = bearing_block.sizes()
    assert s["bearing"] == "608" and s["fit"] == "snug" and s["kind"] == "pillow"
    assert s["wall"] == 4.0 and s["lip"] == 1.5 and s["base"] == 6.0
    assert s["screw"] == "M4" and s["slots"] is False
    assert s["pocket"] == pytest.approx(22.2) and s["shaft"] == 10.0
    assert s["depth"] == pytest.approx(8.5) and s["ring"] == pytest.approx(30.2)
    assert s["hole"] == 4.5 and s["room"] == pytest.approx(5.5)
    assert s["outer"] == pytest.approx((52.2, 36.2, 10.0))
    assert set(s) == {"bearing", "bore", "outside", "width", "fit", "fit_mm", "kind", "wall", "lip",
                      "base", "screw", "slots", "pocket", "shaft", "depth", "ring", "hole", "head",
                      "room", "length", "centre", "foot", "bolt_x", "bolt_y", "bolt_z", "outer"}


@pytest.mark.parametrize("fit, want", (("press", 22.1), ("snug", 22.2), ("loose", 22.35)))
def test_the_fit_widens_the_pocket(fit, want):
    assert numbers(fit=fit)["pocket"] == pytest.approx(want)


def test_a_base_that_is_too_shallow_for_its_screw_is_made_deeper():
    """The head of the screw needs room in the base, but the ring keeps the width of the bearing."""
    s = numbers(kind="pillow", bearing="623", lip=1.0, screw="M6")
    assert s["depth"] == pytest.approx(5.0), "the ring is deeper than the bearing and its lip"
    assert s["foot"] == pytest.approx(13.0), "the base has no room for the head of the screw"
    big = numbers(kind="pillow", bearing="6205", lip=4.0, screw="M3")
    assert big["foot"] == pytest.approx(big["depth"]) == 19.0, \
        "a base that is deep enough is left as it is"


def test_a_flange_has_no_base_of_its_own():
    s = numbers(kind="flange2", bearing="608")
    assert s["foot"] == pytest.approx(s["depth"]) and s["centre"] == 0.0
    assert s["outer"][1] == pytest.approx(s["ring"]), "a two hole flange is as wide as its ring"
    assert numbers(kind="flange4", bearing="608")["outer"][:2] == pytest.approx(
        (s["length"], s["length"])), "a four hole flange is square"


@pytest.mark.parametrize("bearing", ("6206", "6O8", "", None, 608.0))
def test_a_bearing_that_is_not_in_the_book_is_refused(bearing):
    with pytest.raises(ValueError):
        bearing_block.bearing_block(bearing=bearing)
    with pytest.raises(ValueError):
        bearing_block.sizes(bearing=bearing)


@pytest.mark.parametrize("fit", ("tight", "", None, "SNUG"))
def test_a_fit_that_is_not_a_choice_is_refused(fit):
    with pytest.raises(ValueError):
        bearing_block.bearing_block(fit=fit)
    with pytest.raises(ValueError):
        bearing_block.sizes(fit=fit)


@pytest.mark.parametrize("kind", ("box", "flange", "", None))
def test_a_kind_that_is_not_a_choice_is_refused(kind):
    with pytest.raises(ValueError):
        bearing_block.bearing_block(kind=kind)
    with pytest.raises(ValueError):
        bearing_block.sizes(kind=kind)


@pytest.mark.parametrize("screw", ("M8", "m4", "", None))
def test_a_screw_that_is_not_in_the_book_is_refused(screw):
    with pytest.raises(ValueError):
        bearing_block.bearing_block(screw=screw)
    with pytest.raises(ValueError):
        bearing_block.sizes(screw=screw)


@pytest.mark.parametrize("key, value", (("wall", 1.9), ("wall", 10.1), ("lip", 0.9), ("lip", 4.1),
                                        ("base", 2.9), ("base", 15.1), ("wall", "thick"),
                                        ("lip", float("nan")), ("base", None), ("wall", None)))
def test_a_size_outside_what_prints_is_refused(key, value):
    with pytest.raises(ValueError):
        bearing_block.bearing_block(**{key: value})
    with pytest.raises(ValueError):
        bearing_block.sizes(**{key: value})


# ------------------------------------------------------------------ the interface

def test_the_dialog_builds_a_block_and_remembers_it(monkeypatch, tmp_path):
    import time
    from PySide6.QtCore import QCoreApplication
    from PySide6.QtWidgets import QApplication, QDialog
    app = QApplication.instance() or QApplication(sys.argv[:1])
    import volura.app as app_module
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    w = app_module.MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()
    for key, value in (("bearing_block_bearing", "608"), ("bearing_block_fit", "snug"),
                       ("bearing_block_kind", "pillow"), ("bearing_block_wall", 4.0),
                       ("bearing_block_lip", 1.5), ("bearing_block_base", 6.0),
                       ("bearing_block_screw", "M4"), ("bearing_block_slots", False)):
        setattr(w.settings, key, value)

    def fill(dlg):
        dlg.bearing.setCurrentIndex(dlg.bearing.findData("608"))
        dlg.kind.setCurrentIndex(dlg.kind.findData("flange2"))
        dlg.fit.setCurrentIndex(dlg.fit.findData("loose"))
        dlg.wall.setValue(3.0)
        dlg.lip.setValue(1.0)
        dlg.screw.setCurrentIndex(dlg.screw.findData("M3"))
        assert not dlg.base.isEnabled(), "the base is not a field of a flange"
        assert not dlg.slots.isEnabled(), "the slots are not a field of a flange"
        assert "×" in dlg.info.text(), "the dialog does not show the size of the block"
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    try:
        w.bearing_block_dialog()
        deadline = time.monotonic() + 15.0
        while not w.doc.groups and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.005)
        assert len(w.doc.groups) == 1, "no block in the model"
        lo, hi = np.asarray(w.doc.groups[0].bbox(), dtype=float)
        s = bearing_block.sizes(bearing="608", kind="flange2", fit="loose", wall=3.0, lip=1.0,
                                screw="M3")
        assert lo[2] == pytest.approx(0.0, abs=1e-6), "the block does not lie on the bed"
        assert hi[2] - lo[2] == pytest.approx(s["depth"], abs=1e-4)
        assert hi[0] - lo[0] == pytest.approx(s["outer"][0], abs=1e-4), "the block is not as long"
        assert hi[1] - lo[1] == pytest.approx(s["outer"][1], abs=1e-4), "the block is not as wide"
        settings = app_module.Settings()
        assert (settings.bearing_block_bearing, settings.bearing_block_kind,
                settings.bearing_block_fit, settings.bearing_block_screw) == \
            ("608", "flange2", "loose", "M3")
        assert (settings.bearing_block_wall, settings.bearing_block_lip) == (3.0, 1.0)
        assert settings.bearing_block_slots is False
    finally:
        for key, value in (("bearing_block_bearing", "608"), ("bearing_block_fit", "snug"),
                           ("bearing_block_kind", "pillow"), ("bearing_block_wall", 4.0),
                           ("bearing_block_lip", 1.5), ("bearing_block_base", 6.0),
                           ("bearing_block_screw", "M4"), ("bearing_block_slots", False)):
            setattr(w.settings, key, value)
        w.settings.save()
        w.doc.dirty = False
        w.close()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))