"""Lamp shades: a shade that prints in vase mode and the ring its bulb holder hangs in.

`lamp_shade.lamp_shade` gives the shade and the ring as `(name, manifold)` pairs that stand side by
side on `z = 0`: the shade is `diameter` millimetres across at its widest and `height` millimetres
high, in the shape of a preset or of the profile your own (height, radius) points draw, with ribs, a
twist, facets or waves cut `depth` millimetres into its wall. It stands on its widest end, so the
wall leans inwards and nothing hangs in the air, and it is one closed volume, because a vase lays
one line of plastic per layer and that line is the whole wall. The ring is an ordinary print on its
own bottom, with a hole for the barrel of the holder and a lip that wedges it in the narrow end of
the shade it prints with.

These tests weigh the pair against that: two closed volumes, one piece each, `GAP` millimetres
apart and centred together; a shade that stands on the bed on its widest end and comes in on its way
up; one closed outline on every layer of every pattern; a pattern that only ever cuts the wall
inwards and never reaches nearer the axis than `ROOM` past the hole; the crest of a rib on the
profile and its valley as deep as asked, the corners of a facet on the profile and its face inside;
a twist that turns and a wave that swings; a profile of your own that keeps its points, never bulges
between them, turns over when it is wider at its top and falls back on a drum when it has no points
left; a ring with the barrel that was asked for, fitting inside the narrow end of its shade; every
range reached by clamping and a number that is no number refused; and the dialog and Draw > Parts
building one undoable shade out of the settings and remembering them.

Run with:  python -m pytest tests/test_lamp_shade.py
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
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog  # noqa: E402
from PySide6.QtWidgets import QDialogButtonBox  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import lamp_shade, part_dialogs  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

BASE = dict(height=140.0, diameter=120.0, wall=2.0, preset="drum", pattern="none", ribs=24,
            depth=3.0, rib_profile="sine", facets=12, twist=0.0, socket="e27", spokes=4,
            clearance=lamp_shade.CLEARANCE_DEFAULT, lip=lamp_shade.LIP_DEFAULT)
#: of those, what the shade on its own and the ring on its own are asked for
SHADE_KEYS = ("height", "diameter", "wall", "preset", "points", "pattern", "ribs", "depth",
              "rib_profile", "facets", "twist", "bed")
RING_KEYS = ("height", "diameter", "wall", "preset", "points", "socket", "hole", "spokes",
             "clearance", "lip", "bed")
SETTINGS = ("lamp_shade_height", "lamp_shade_diameter", "lamp_shade_wall", "lamp_shade_preset",
            "lamp_shade_points", "lamp_shade_pattern", "lamp_shade_ribs", "lamp_shade_rib_profile",
            "lamp_shade_facets", "lamp_shade_depth", "lamp_shade_twist", "lamp_shade_socket",
            "lamp_shade_hole", "lamp_shade_spokes", "lamp_shade_clearance", "lamp_shade_lip")


def numbers(**kw) -> dict:
    return lamp_shade.sizes(**dict(BASE, **kw))


def only(kw, keys) -> dict:
    return {k: v for k, v in kw.items() if k in keys}


def shade(**kw) -> mf.Manifold:
    return lamp_shade.shade(**only(dict(BASE, **kw), SHADE_KEYS))


def ring(**kw) -> mf.Manifold:
    return lamp_shade.holder_ring(**only(dict(BASE, **kw), RING_KEYS))


def parts(**kw) -> list:
    return lamp_shade.lamp_shade(**dict(BASE, **kw))


def bbox(m):
    """The bounding box of a manifold or a group as (low, high)."""
    b = m.bounding_box() if hasattr(m, "bounding_box") else m.bbox()
    b = np.asarray(b, dtype=float).reshape(2, 3)
    return b[0], b[1]


def closed(m, genus=None) -> bool:
    """Whether `m` is one valid closed volume that survives the round trip through a mesh, which is
    what the export and the slicer do with it.

    A wall that is hollow and a spoke that only touches its rim both pass for a solid until a mesh
    is made of them, so the volume is weighed before and after."""
    assert m.status() == mf.Error.NoError and not m.is_empty(), m.status()
    assert m.volume() > 0.0, m.volume()
    assert len(m.decompose()) == 1, "the part is not one piece"
    if genus is not None:
        assert m.genus() == genus, "the part has a hole it should not have"
    src = m.to_mesh()
    back = mf.Manifold(mf.Mesh(np.array(src.vert_properties, dtype=np.float32, order="C"),
                               np.array(src.tri_verts, dtype=np.uint32, order="C")))
    assert back.status() == mf.Error.NoError
    assert back.volume() == pytest.approx(m.volume(), rel=1e-3), "the mesh is not the volume"
    return True


def pump_until(predicate, timeout_s=20.0):
    app = QCoreApplication.instance()
    deadline = time.monotonic() + timeout_s
    while not predicate() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.005)
    return predicate()


@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    w = app_module.MainWindow()
    old = {name: getattr(w.settings, name) for name in SETTINGS}
    for key, value in BASE.items():
        setattr(w.settings, "lamp_shade_" + key, value)
    w.settings.lamp_shade_points = ""
    w.settings.lamp_shade_hole = 40.0
    w.doc.dirty = False
    QCoreApplication.processEvents()
    w.resize(900, 600)
    yield w
    for name, value in old.items():
        setattr(w.settings, name, value)
    w.settings.save()
    w.doc.dirty = False
    w.close()


# ------------------------------------------------------------------ the pair

def test_the_pair_is_two_closed_volumes_side_by_side_on_the_bed():
    made = parts()
    assert [name for name, _m in made] == ["Lamp shade", "Holder ring"]
    boxes = []
    for name, m in made:
        closed(m, genus=0 if name == "Lamp shade" else None)
        lo, hi = bbox(m)
        assert lo[2] == pytest.approx(0.0, abs=1e-4), f"{name} does not stand on the bed"
        assert lo[1] + hi[1] == pytest.approx(0.0, abs=1e-6), f"{name} is not centred in y"
        boxes.append((lo, hi))
    assert boxes[0][1][0] < boxes[1][0][0], "the ring lies inside the shade"
    assert boxes[1][0][0] - boxes[0][1][0] == pytest.approx(lamp_shade.GAP, abs=1e-3)
    assert boxes[0][0][0] + boxes[1][1][0] == pytest.approx(0.0, abs=1e-6), \
        "the pair is not centred together in x"


def test_the_shade_stands_on_its_widest_end():
    for preset in lamp_shade.PRESETS:
        s = numbers(preset=preset)
        assert s["bottom"] >= s["top"] - 1e-9, preset
        assert s["widest"] >= s["bottom"] - 1e-9, preset
        lo, hi = bbox(shade(preset=preset))
        assert lo[2] == pytest.approx(0.0, abs=1e-4), preset
        assert hi[2] - lo[2] == pytest.approx(s["height"], abs=1e-3), preset
        assert hi[0] - lo[0] == pytest.approx(s["bottom"], abs=0.05), preset
        assert lo[0] + hi[0] == pytest.approx(0.0, abs=1e-6), preset


@pytest.mark.parametrize("preset", lamp_shade.PRESETS)
def test_every_preset_is_a_shade_that_prints(preset):
    closed(shade(preset=preset), genus=0)


@pytest.mark.parametrize("pattern", lamp_shade.PATTERNS)
def test_every_pattern_is_a_shade_that_prints(pattern):
    closed(shade(pattern=pattern, ribs=lamp_shade.RIBS_MAX, depth=lamp_shade.DEPTH_MAX,
                 rib_profile="triangle", facets=lamp_shade.FACETS_MIN,
                 twist=lamp_shade.TWIST_MAX), genus=0)
    closed(shade(pattern=pattern, ribs=lamp_shade.RIBS_MIN, depth=0.5,
                 facets=lamp_shade.FACETS_MAX, twist=lamp_shade.TWIST_MIN,
                 diameter=lamp_shade.D_MIN, height=lamp_shade.HEIGHT_MIN), genus=0)


@pytest.mark.parametrize("pattern", lamp_shade.PATTERNS)
def test_every_layer_of_a_vase_is_one_closed_line(pattern):
    """What a vase is: the one line of plastic of a layer, and never two of them."""
    m = shade(pattern=pattern, ribs=lamp_shade.RIBS_MIN, depth=8.0, facets=7, twist=180.0)
    for z in (35.0, 70.0, 139.9):
        sl = m.slice(z)
        assert sl.num_contour() == 1, (pattern, z, sl.num_contour())
        contours = sl.to_polygons()
        assert len(contours) == 1, (pattern, z)
        assert len(contours[0]) > 3, (pattern, z)


# ------------------------------------------------------------------ the wall

def test_a_pattern_never_grows_the_shade_past_its_profile():
    for pattern in lamp_shade.PATTERNS:
        kw = dict(diameter=200.0, pattern=pattern, depth=lamp_shade.DEPTH_MAX, ribs=48, facets=9,
                  twist=200.0)
        s = numbers(**kw)
        assert s["widest"] <= s["diameter"] + 1e-9, pattern
        assert s["outline"] > 0.0, pattern
        g = lamp_shade._geom(**kw)
        assert g["radii"].min() > 0.0, pattern
        if pattern in ("ribs", "twist", "waves"):
            # the deepest rib still leaves this much wall, so the wall stands on the bed
            assert g["radii"].min() >= 0.5 * g["barrel"] + lamp_shade.ROOM - 1e-9, pattern


@pytest.mark.parametrize("profile", lamp_shade.RIB_PROFILES)
@pytest.mark.parametrize("depth", (0.5, 6.0, 12.0))
def test_the_crest_of_a_rib_stands_on_the_profile_and_its_valley_cuts_as_deep_as_asked(profile,
                                                                                       depth):
    g = lamp_shade._geom(diameter=200.0, pattern="ribs", ribs=12, depth=depth, rib_profile=profile)
    assert g["radii"].max() == pytest.approx(g["base"].max(), abs=1e-9), "no rib reaches the wall"
    assert g["base"][0] - g["radii"].min(axis=1)[0] == pytest.approx(depth, abs=1e-9)


@pytest.mark.parametrize("facets", (5, 6, 9, lamp_shade.FACETS_MAX))
def test_a_facet_stands_its_corners_on_the_profile_and_its_face_inside(facets):
    g = lamp_shade._geom(diameter=120.0, pattern="facets", facets=facets)
    row = g["radii"][0]
    assert row.max() == pytest.approx(g["base"][0], abs=1e-9), "a corner does not reach the profile"
    assert row.min() == pytest.approx(g["base"][0] * math.cos(math.pi / facets), abs=1e-9)


def test_a_twist_turns_its_ribs_and_a_wave_swings_them():
    straight = lamp_shade._geom(pattern="twist", ribs=12, depth=4.0, twist=0.0)
    turned = lamp_shade._geom(pattern="twist", ribs=12, depth=4.0, twist=45.0)
    mid = len(turned["zs"]) // 2
    assert int(straight["radii"][mid].argmax()) == 0
    assert int(turned["radii"][mid].argmax()) != 0, "the twist did not turn the ribs"
    assert float(turned["phase"][0]) == pytest.approx(0.0, abs=1e-12)
    assert float(turned["phase"][mid]) == pytest.approx(math.radians(22.5), abs=1e-6)
    assert float(turned["phase"][-1]) == pytest.approx(math.radians(45.0), abs=1e-9)
    wave = lamp_shade._geom(pattern="waves", ribs=12, depth=4.0, twist=90.0)
    half = len(wave["zs"]) // 2
    assert abs(wave["phase"][half]) < 1e-9 and abs(wave["phase"][-1]) < 1e-9, \
        "a wave comes back to where it started"
    assert abs(wave["phase"][half // 2]) > 1.0, "a wave does not swing at all"


# ------------------------------------------------------------------ your own profile

def test_a_profile_of_your_own_keeps_its_points_and_never_bulges_between_them():
    pts = [(0.0, 30.0), (20.0, 90.0), (40.0, 30.0), (60.0, 90.0), (80.0, 30.0), (140.0, 30.0)]
    g = lamp_shade._geom(preset="custom", points=pts)
    assert g["preset"] == "custom" and g["drawn"] == len(pts)
    assert g["base"].min() == pytest.approx(30.0, abs=1e-6), "the profile bulges below its points"
    assert g["base"].max() == pytest.approx(90.0, abs=1e-6), "the profile bulges above its points"
    assert numbers(preset="custom", points=pts)["widest"] == pytest.approx(180.0, abs=1e-6)
    closed(shade(preset="custom", points=pts), genus=0)


def test_a_profile_wider_at_its_top_is_turned_over():
    pts = [(0.0, 30.0), (140.0, 70.0)]
    s = numbers(preset="custom", points=pts)
    assert s["flipped"], "the wide end is not turned down"
    assert s["bottom"] == pytest.approx(140.0, abs=1e-6)
    assert s["top"] == pytest.approx(60.0, abs=1e-6)
    lo, hi = bbox(shade(preset="custom", points=pts))
    assert hi[0] - lo[0] == pytest.approx(140.0, abs=1e-3)
    assert lamp_shade.summary(preset="custom", points=pts)["flipped"]


@pytest.mark.parametrize("pts", (None, [], 5, object(), "0:120", [("a", "b")],
                                 [(float("nan"), 40.0)], [(float("inf"), 40.0)],
                                 [(float("nan"), float("nan"))], [(None, 40.0), ("7", None)]))
def test_a_profile_without_a_point_to_keep_is_a_drum(pts):
    s = numbers(preset="custom", points=pts)
    assert s["preset"] == "drum" and s["points"] == 0, pts
    assert numbers(preset="custom")["preset"] == "drum"


def test_one_point_that_can_be_drawn_makes_a_profile_of_its_own():
    for pts in ([(7.0, 0.0)], [(70.0, 40.0)]):
        s = numbers(preset="custom", points=pts)
        assert s["preset"] == "custom" and s["points"] == 3, pts


def test_a_point_that_is_no_point_is_left_out_and_the_rest_is_kept():
    pts = [("a", "b"), None, (7, 40), (7, 50), (200, 500)]
    g = lamp_shade._geom(preset="custom", points=pts)
    assert g["preset"] == "custom" and g["drawn"] == 3
    # the point that stands on the height of another takes its place, and a radius out of the world
    # is pulled back to what the bed holds; the wide end goes down, so in print space the bed sees
    # the wide radius first and the 50 mm radius of the last valid point last
    assert g["flipped"]
    assert g["base"][0] == pytest.approx(0.5 * (g["bed"][1] - 2.0 * lamp_shade.EDGE), abs=1e-9)
    assert g["base"][-1] == pytest.approx(50.0, abs=1e-9)
    closed(shade(preset="custom", points=pts), genus=0)


def test_the_points_survive_the_line_the_settings_keep():
    pts = [(0.0, 60.0), (70.0, 45.5), (140.0, 30.0)]
    assert lamp_shade.points_text(pts) == "0:120,70:91,140:60"
    assert lamp_shade.parse_points("0:120,70:91,140:60") == pts
    assert lamp_shade.parse_points("0:120; 70:91") == [(0.0, 60.0), (70.0, 45.5)]
    assert lamp_shade.parse_points("junk,0:120,3,4:5,7:-2,9:x,7:0") == [(0.0, 60.0), (4.0, 2.5)]
    assert lamp_shade.parse_points(None) == [] and lamp_shade.parse_points("") == []
    assert lamp_shade.parse_points(5) == []
    assert lamp_shade.points_text([]) == "" and lamp_shade.points_text(None) == ""
    assert lamp_shade.points_text([None, ("a", "b"), (1.0, 0.0), 7]) == ""
    again = lamp_shade.parse_points(lamp_shade.points_text(pts))
    assert numbers(preset="custom", points=again) == numbers(preset="custom", points=pts)


# ------------------------------------------------------------------ the holder ring

def test_the_ring_has_the_hole_that_was_asked_for():
    for label, key, barrel in lamp_shade.SOCKETS:
        hole = 52.0 if key == "custom" else None
        s = numbers(socket=key, hole=hole)
        assert s["hole"] == pytest.approx(barrel if key != "custom" else 52.0, abs=1e-6), label
        m = ring(socket=key, hole=hole)
        closed(m)
        assert m.genus() >= 1, (label, "the holder hole is not a hole")
        lo, hi = bbox(m)
        assert lo[2] == pytest.approx(0.0, abs=1e-4), label
        assert hi[2] - lo[2] == pytest.approx(lamp_shade.RING_H), label
        assert hi[0] - lo[0] == pytest.approx(s["lip"], abs=1e-3), "the lip is not the widest part"
        assert hi[1] - lo[1] == pytest.approx(s["lip"], abs=1e-3), label
        # the hole stands open through the whole height of the ring
        post = mf.Manifold.cylinder(2.0 * lamp_shade.RING_H, 0.5 * s["hole"] - 0.2,
                                    0.5 * s["hole"] - 0.2, 32)
        through = mf.Manifold.batch_boolean([m, post], mf.OpType.Intersect)
        assert through.volume() < 1e-6, (label, "the barrel does not fit through the ring")
    assert numbers(socket="custom", hole=1.0)["hole"] == lamp_shade.HOLE_MIN
    assert numbers(socket="custom", hole=900.0)["hole"] == lamp_shade.HOLE_MAX


@pytest.mark.parametrize("preset", lamp_shade.PRESETS)
@pytest.mark.parametrize("clearance", (lamp_shade.CLEAR_MIN, lamp_shade.CLEARANCE_DEFAULT,
                                       lamp_shade.CLEAR_MAX))
def test_the_ring_fits_inside_the_narrow_end_of_the_shade_it_prints_with(preset, clearance):
    g = lamp_shade._geom(preset=preset, clearance=clearance)
    narrow = min(g["r_bottom"], g["r_top"])
    assert g["ring"]["outer"] <= narrow + 1e-9, (preset, clearance)
    assert g["ring"]["outer"] == pytest.approx(narrow - clearance, abs=1e-9)
    assert 0.5 <= g["ring"]["hub_in"] <= g["hole_r"] + 1e-9
    assert g["ring"]["hub_in"] <= g["ring"]["hub_out"] <= g["ring"]["outer"] + 1e-9
    assert g["ring"]["lip"] >= g["ring"]["outer"] - 1e-9, "the lip does not reach under the shade"
    assert g["ring"]["height"] > 0.0
    m = ring(preset=preset, clearance=clearance)
    closed(m)
    assert m.genus() >= 1, (preset, clearance)


def test_a_ring_on_the_edge_of_what_it_can_be_is_still_a_closed_volume():
    # a holder whose barrel is wider than the wall round it, and the smallest barrel offered
    for m in (ring(socket="custom", hole=lamp_shade.HOLE_MAX, wall=lamp_shade.WALL_MAX),
              ring(socket="custom", hole=lamp_shade.HOLE_MIN, wall=lamp_shade.WALL_MIN,
                   spokes=lamp_shade.SPOKES_MIN, lip=0.0),
              # the narrowest shade there is, with the biggest holder offered for it
              ring(diameter=lamp_shade.D_MIN, preset="globe", socket="e27"),
              ring(diameter=lamp_shade.D_MIN, preset="globe", socket="custom",
                   hole=lamp_shade.HOLE_MAX, wall=lamp_shade.WALL_MAX)):
        closed(m)
        assert m.genus() >= 1
    for spokes in (lamp_shade.SPOKES_MIN, lamp_shade.SPOKES_MAX):
        m = ring(lip=0.0, clearance=0.0, spokes=spokes)
        closed(m)
        assert m.genus() >= 1
    for wall in (lamp_shade.WALL_MIN, lamp_shade.WALL_MAX):
        closed(ring(diameter=lamp_shade.D_MIN, wall=wall))


# ------------------------------------------------------------------ ranges and refusals

def test_every_number_is_held_to_what_the_bed_holds():
    s = numbers(height=lamp_shade.HEIGHT_MAX, diameter=lamp_shade.D_MAX,
                bed=(180.0, 140.0, 150.0))
    assert s["height"] == 150.0 and s["diameter"] == pytest.approx(136.0)
    assert numbers(diameter=lamp_shade.D_MAX, bed=(120.0,))["diameter"] == pytest.approx(116.0)
    assert numbers(diameter=lamp_shade.D_MAX, bed="nope")["diameter"] == pytest.approx(196.0)
    assert numbers(bed=None)["bed"] == lamp_shade.BED
    assert numbers(bed=(0.0, 0.0, 0.0))["bed"] == lamp_shade.BED
    assert numbers(bed=(100.0, 100.0, "x"))["bed"] == lamp_shade.BED
    assert numbers(height=lamp_shade.HEIGHT_MAX,
                   bed=(400.0, 400.0, 400.0))["height"] == lamp_shade.HEIGHT_MAX
    for bed in ((100.0, 100.0, 120.0), (120.0,), "nope", None):
        s = numbers(height=lamp_shade.HEIGHT_MAX, diameter=lamp_shade.D_MAX, bed=bed)
        assert s["height"] <= s["bed"][2] + 1e-9 and s["widest"] <= min(s["bed"][:2]) + 1e-9, bed
        for name, m in parts(height=lamp_shade.HEIGHT_MAX, diameter=lamp_shade.D_MAX, bed=bed):
            closed(m, genus=0 if name == "Lamp shade" else None)
            lo, hi = bbox(m)
            assert lo[2] == pytest.approx(0.0, abs=1e-4), (bed, name)
            assert np.isfinite(np.asarray(m.bounding_box(), dtype=float)).all(), (bed, name)


@pytest.mark.parametrize("bad", (None, "x", [], float("nan"), float("inf"), object()))
def test_a_number_that_is_no_number_is_refused(bad):
    for key in ("height", "diameter", "wall", "depth", "twist", "clearance", "lip", "ribs",
                "facets", "spokes"):
        with pytest.raises(ValueError):
            numbers(**{key: bad})
    for key in ("height", "diameter", "wall", "depth", "twist", "ribs", "facets"):
        with pytest.raises(ValueError):
            shade(**{key: bad})
    for key in ("height", "diameter", "wall", "clearance", "lip", "spokes"):
        with pytest.raises(ValueError):
            ring(**{key: bad})
    if bad is None:
        assert numbers(socket="custom", hole=None)["hole"] == lamp_shade.SOCKETS[0][2]
        assert ring(socket="custom", hole=None).volume() > 0.0
    else:
        with pytest.raises(ValueError):
            numbers(socket="custom", hole=bad)
        with pytest.raises(ValueError):
            ring(socket="custom", hole=bad)


@pytest.mark.parametrize("bad", (None, "", "nonsense", 4))
def test_an_unknown_choice_falls_back_on_the_round_one(bad):
    s = numbers(preset=bad, pattern=bad, rib_profile=bad, socket=bad)
    assert s["preset"] == "drum" and s["pattern"] == "none", bad
    assert s["rib_profile"] == lamp_shade.RIB_PROFILES[0], bad
    assert s["socket"] == lamp_shade.SOCKETS[0][1], bad
    assert numbers(preset="DRUM")["preset"] == "drum", "a choice is not read without case"
    assert numbers(preset="  Cone ", pattern=" Ribs ")["pattern"] == "ribs"


# ------------------------------------------------------------------ what it comes to

def test_the_summary_says_what_a_shade_comes_to():
    s = lamp_shade.summary(**BASE)
    assert [label for label, _v in s["rows"]] == ["Height", "Bottom opening", "Top opening",
                                                 "Widest point", "Outline at the widest point",
                                                 "Print orientation", "Estimated filament", "Slicing",
                                                 "Bulb"]
    rows = dict(s["rows"])
    assert "0 layers" in rows["Slicing"], "a shade is open at both ends: no vase bottom"
    assert rows["Height"] == "140.0 mm"
    assert rows["Bottom opening"] == "120.0 mm"
    assert rows["Top opening"] == "120.0 mm"
    assert rows["Print orientation"] == "the wide opening on the bed"
    assert rows["Bulb"] == s["line"] == s["warnings"][-1]
    assert rows["Estimated filament"] == f"{s['grams']:.0f} g"
    assert s["grams"] > 0.0
    assert s["outline"] == pytest.approx(2.0 * math.pi * 0.5 * BASE["diameter"], rel=2e-3)
    n = numbers(**BASE)
    assert s["widest"] == pytest.approx(n["widest"]) and s["bottom"] == pytest.approx(n["bottom"])
    assert s["top"] == pytest.approx(n["top"]) and s["height"] == pytest.approx(n["height"])
    turned = lamp_shade.summary(**dict(BASE, preset="custom", points=[(0.0, 30.0), (140.0, 70.0)]))
    assert dict(turned["rows"])["Print orientation"] == "turned over, the wide opening on the bed"


def test_a_wall_that_hangs_in_the_air_is_named_and_a_wall_that_leans_in_is_not():
    for preset in ("drum", "cone", "bell", "globe", "hourglass"):
        warn = lamp_shade.warnings(**dict(BASE, preset=preset))
        assert len(warn) == 1, (preset, warn)
        assert warn[0].startswith("Use an LED bulb only"), preset
    pts = [(0.0, 90.0), (20.0, 40.0), (60.0, 90.0)]
    lean = lamp_shade.warnings(**dict(BASE, preset="custom", points=pts))
    assert len(lean) == 2, lean
    assert "45 degrees" in lean[0] and "{h}" not in lean[0], lean[0]
    assert "mm above the bed" in lean[0]
    assert lean[1] == lamp_shade.warnings()[0]
    kw = dict(BASE, preset="custom", points=pts)
    assert lamp_shade.summary(**kw)["warnings"] == lean
    assert lamp_shade.summary(**kw)["warnings"][0] not in lamp_shade.summary(**BASE)["warnings"]


# ------------------------------------------------------------------ the interface

def test_the_dialog_starts_at_the_settings_and_only_opens_the_fields_that_matter(win):
    for key, value in (("height", 160.0), ("diameter", 180.0), ("wall", 2.4), ("preset", "cone"),
                       ("points", "0:180,80:100"), ("pattern", "twist"), ("ribs", 30),
                       ("rib_profile", "triangle"), ("facets", 9), ("depth", 5.0),
                       ("twist", 45.0), ("socket", "custom"), ("hole", 33.0), ("spokes", 3),
                       ("clearance", 0.6), ("lip", 1.5)):
        setattr(win.settings, "lamp_shade_" + key, value)
    dlg = part_dialogs.LampShadeDialog(win)
    assert dlg.preset.currentData() == "cone"
    assert dlg.height.value() == pytest.approx(160.0)
    assert dlg.diameter.value() == pytest.approx(180.0)
    assert dlg.wall.value() == pytest.approx(2.4)
    assert dlg.points.text() == "0:180,80:100"
    assert dlg.pattern.currentData() == "twist"
    assert dlg.ribs.value() == 30 and dlg.rib_profile.currentData() == "triangle"
    assert dlg.facets.value() == 9
    assert dlg.depth.value() == pytest.approx(5.0)
    assert dlg.twist.value() == pytest.approx(45.0)
    assert dlg.socket.currentData() == "custom"
    assert dlg.hole.value() == pytest.approx(33.0)
    assert dlg.spokes.value() == 3
    assert dlg.clearance.value() == pytest.approx(0.6)
    assert dlg.lip.value() == pytest.approx(1.5)
    assert dlg.bb.button(QDialogButtonBox.Ok).isEnabled()
    assert "180.0 mm at the bottom" in dlg.info.text(), dlg.info.text()
    assert "g of filament" in dlg.info.text(), dlg.info.text()

    assert not dlg.points.isEnabled(), "a preset has no points to draw"
    assert dlg.ribs.isEnabled() and dlg.rib_profile.isEnabled() and dlg.twist.isEnabled()
    assert not dlg.facets.isEnabled()
    assert dlg.hole.isEnabled(), "a holder of your own needs the diameter of its barrel"
    dlg.socket.setCurrentIndex(dlg.socket.findData("e14"))
    assert not dlg.hole.isEnabled()
    dlg.pattern.setCurrentIndex(dlg.pattern.findData("facets"))
    assert dlg.facets.isEnabled() and not dlg.ribs.isEnabled() and not dlg.twist.isEnabled()
    dlg.pattern.setCurrentIndex(dlg.pattern.findData("none"))
    assert not dlg.depth.isEnabled(), "a plain wall has nothing to cut with"
    dlg.preset.setCurrentIndex(dlg.preset.findData("custom"))
    assert dlg.points.isEnabled()

    o = dlg.options()
    assert o["preset"] == "custom" and o["points"] == [(0.0, 90.0), (80.0, 50.0)]
    assert o["socket"] == "e14" and o["pattern"] == "none" and o["ribs"] == 30
    assert o["spokes"] == 3 and o["lip"] == pytest.approx(1.5)
    assert o["height"] == pytest.approx(160.0) and o["diameter"] == pytest.approx(180.0)


def test_the_dialog_warns_about_a_wall_that_hangs_in_the_air_without_forbidding_it(win):
    dlg = part_dialogs.LampShadeDialog(win)
    dlg.preset.setCurrentIndex(dlg.preset.findData("custom"))
    dlg.height.setValue(140.0)
    dlg.points.setText("0:180,40:80,60:180")
    assert "45 degrees" in dlg.info.text(), dlg.info.text()
    assert dlg.bb.button(QDialogButtonBox.Ok).isEnabled(), \
        "a shade that needs support there must still be offered"
    dlg.points.setText("0:180,70:100,140:120")
    assert "45 degrees" not in dlg.info.text(), dlg.info.text()
    assert dlg.bb.button(QDialogButtonBox.Ok).isEnabled()
    dlg.points.setText("nonsense")
    assert dlg.bb.button(QDialogButtonBox.Ok).isEnabled(), \
        "points that are no points are a drum, not a refusal"


def test_the_parts_menu_builds_one_undoable_shade_and_remembers_it(win, monkeypatch):
    wanted = dict(height=150.0, diameter=200.0, wall=2.4, preset="cone", pattern="ribs", ribs=18,
                  rib_profile="triangle", facets=9, depth=4.0, twist=30.0, socket="e14",
                  hole=30.0, spokes=3, clearance=0.5, lip=1.0)

    def fill(dlg):
        for key, value in wanted.items():
            field = getattr(dlg, key)
            if key in ("preset", "pattern", "rib_profile", "socket"):
                field.setCurrentIndex(field.findData(value))
            else:
                field.setValue(value)
        assert dlg.bb.button(QDialogButtonBox.Ok).isEnabled()
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    labels = [a.text().replace("&", "").replace("…", "")
              for a in win.flat_actions(win.parts_category("Home and Desk"))]
    assert labels.index("Lamp Shade") == labels.index("Label Plate") + 1
    assert labels.index("Lithophane") == labels.index("Lamp Shade") + 1

    win.a_lamp_shade.trigger()
    assert pump_until(lambda: len(win.doc.groups) == 2), "no shade and ring in the model"
    assert [g.name for g in win.doc.groups] == ["Lamp shade", "Holder ring"]
    s = lamp_shade.sizes(bed=tuple(win.plate_bed()), **wanted)
    lo, hi = bbox(win.doc.groups[0])
    assert lo[2] == pytest.approx(0.0, abs=1e-6), "the shade does not stand on the bed"
    assert hi[2] - lo[2] == pytest.approx(s["height"], abs=1e-4)
    assert hi[0] - lo[0] == pytest.approx(s["widest"], abs=0.5), "not as wide as the ribs leave it"
    lo, hi = bbox(win.doc.groups[1])
    assert lo[2] == pytest.approx(0.0, abs=1e-6), "the ring does not stand on the bed"
    assert hi[2] - lo[2] == pytest.approx(lamp_shade.RING_H, abs=1e-4)
    assert win.doc.undo() and not win.doc.groups, "one undo does not take the shade away"

    saved = app_module.Settings()
    for key, value in wanted.items():
        got = getattr(saved, "lamp_shade_" + key)
        assert got == (value if isinstance(value, str) else pytest.approx(value)), key
    assert saved.lamp_shade_points == "", "the points of a preset are not points"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
