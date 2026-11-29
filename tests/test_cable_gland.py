"""Cable glands: the gland that leads a cable through the wall of an enclosure and clamps it there.

`cable_gland.body` gives the body as one closed volume that stands on `z = 0`: a hexagon, the wall
thread that goes through the wall, the cap thread the dome cap runs in and the tube that is cut into
fingers. `cable_gland.cap` gives that cap, `cable_gland.seal_sleeve` the sleeve that is printed in
TPU and `cable_gland.lock_nut` the nut that holds the gland in the wall; `cable_gland.cable_gland`
hands the four of them to the window side by side, each on the face it prints on.
`cable_gland.assembly` stands them in one frame as the screwed-together gland and says where the
clamp is.

These tests weigh a gland against what it promises: the sizes of the supplier's table and the hole
to drill for each, a thread that is really cut where a thread is asked for and a cap and a nut that
run in it with the clearance of `threads` and nothing more - which the assembly measures, because
cap and nut are placed with their threads in phase with the thread of the body. The nut holds the
wall between its ring and the flange and the mouth of the cap stands clear of it, so the gland can
still be turned tight by hand. The cone of the cap closes the clamp to the diameter it says, but
never past the cable that lies in it, a cable of the asked diameter passes the gland without rubbing
and the sleeve is what is squeezed. Nothing looks down by more than 45 degrees but the bed and the
threads. A size that cannot take the cable is refused and a value that is not a number is refused.
The place in the interface is checked too (Parts under the cables, one undo step, the dialog
that starts at the old values and remembers the new ones), and a real slice says the parts need no
support.

Run with:  python -m pytest tests/test_cable_gland.py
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
from PySide6.QtWidgets import (QApplication, QDialog, QDialogButtonBox,  # noqa: E402
                               QDoubleSpinBox)

import volura.app as app_module  # noqa: E402
from volura import cable_gland as cg  # noqa: E402
from volura import cura_profiles, slicer, threads  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

#: the fields of the dialog, as the window remembers them
BASE = dict(cable=6.0, wall=3.0, size=None, seal=True, squeeze=cg.SQUEEZE_DEFAULT,
            fingers=cg.FINGERS_MAX)

#: every size with a cable in the middle of its range
TYPICAL = [("M12", 5.0), ("M16", 6.0), ("M20", 9.0), ("M25", 13.0), ("M32", 18.0)]

ENGINE, RESOURCES = slicer.find_engine(), slicer.find_resources()
needs_engine = pytest.mark.skipif(
    ENGINE is None or RESOURCES is None or slicer.engine_problem(ENGINE) is not None,
    reason="no CuraEngine that runs here (tools/fetch_curaengine.py; Linux: glibc 2.38+)")


def pump_until(predicate, timeout_ms=20000):
    """Spin the event loop until `predicate()` holds or the time is up; returns its value."""
    deadline = time.monotonic() + timeout_ms / 1000.0
    while not predicate() and time.monotonic() < deadline:
        _app.processEvents()
        time.sleep(0.005)
    return predicate()


def numbers(**kw):
    """The numbers of one gland, with these answers over the fields of the dialog."""
    return cg.sizes(**dict(BASE, **kw))


def bbox(m):
    """The bounding box of a manifold as (low, high)."""
    b = np.asarray(m.bounding_box(), dtype=float)
    return b[:3], b[3:]


def facets(m):
    """The unit normals, the centroids and the areas of the triangles of a manifold."""
    mesh = m.to_mesh64()
    v = np.asarray(mesh.vert_properties, dtype=float)[:, :3]
    t = np.asarray(mesh.tri_verts, dtype=np.int64).reshape(-1, 3)
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    n = np.cross(b - a, c - a)
    length = np.linalg.norm(n, axis=1)
    ok = length > 1e-12
    return n[ok] / length[ok][:, None], (a + b + c)[ok] / 3.0, length[ok] / 2.0


def looks_down(m, min_area=0.02):
    """The faces above the bed that look down: how far they lean away from the vertical, their
    radius, their height and their area. A face that leans by more than 45 degrees needs support."""
    n, centre, area = facets(m)
    keep = (n[:, 2] < -0.005) & (area > min_area) & (centre[:, 2] > 1e-6)
    lean = np.degrees(np.arcsin(np.clip(-n[:, 2], -1.0, 1.0)))
    radius = np.hypot(centre[:, 0], centre[:, 1])
    return lean[keep], radius[keep], centre[keep][:, 2], area[keep]


def thread_zone(radius, z, n):
    """Whether a face of the body stands in the thread: its flanks lean by 60 degrees and its entry
    chamfers are part of the thread, so those faces are what every slicer prints bare."""
    lo = 0.5 * n["major"] - 2.0 * cg.PITCH
    return ((z >= n["flange_h"] - 0.05) & (z <= n["flange_h"] + n["wall_len"] + n["cap_len"] + 0.05)
            & (radius >= lo))


def needs_support(m, n, zones=()):
    """The faces that would need support: those that lean more than 45 degrees away from the
    vertical and stand outside the zones that belong to a thread."""
    lean, radius, z, area = looks_down(m)
    keep = lean > 45.0 + 0.6
    for zone in (thread_zone, ) + tuple(zones):
        keep &= ~zone(radius, z, n)
    return lean[keep], radius[keep], z[keep], area[keep]


def cap_thread(radius, z, n):
    """The zone of the cap that carries its internal thread, with the chamfered entry under it."""
    return z >= n["cap_h"] - n["cap_len"] - 0.8


def nut_thread(radius, z, n):
    """The inside of the nut, where its internal thread and its entry chamfers are."""
    return radius <= 0.5 * n["major"] + cg.PITCH


def bed_islands(m):
    """The pieces a part touches the bed with, each by its widest reach."""
    slab = mf.Manifold.cylinder(0.02, 60.0, 60.0, 64).translate((0.0, 0.0, 0.01))
    out = []
    for part in (m ^ slab).decompose():
        b = np.asarray(part.bounding_box(), dtype=float)
        out.append(max(abs(b[0]), abs(b[1]), b[3], b[4]))
    return sorted(out)


def clamp_across(parts, z):
    """How wide the free hole through the gland is at the height `z`: the void that holds the axis
    of the gland is what a cable goes through, so the piece of it around the axis is the clamp."""
    disc = mf.Manifold.cylinder(0.05, 60.0, 60.0, 128).translate((0.0, 0.0, z - 0.025))
    void = disc
    for m in parts:
        void = void - m
    if void.is_empty():
        return 0.0
    piece = min(void.decompose(), key=lambda q: q.bounding_box()[3] - q.bounding_box()[0])
    b = np.asarray(piece.bounding_box(), dtype=float)
    return float(b[3] - b[0])


def cylinder(r, z0, z1):
    """The cable: a rod of radius `r` along the axis of the gland, from `z0` to `z1`."""
    return mf.Manifold.cylinder(max(z1 - z0, 1e-3), r, r, 96).translate((0.0, 0.0, z0))


def set_settings(win, **over):
    """Every value the gland dialog keeps, at the defaults of this file with these answers over it:
    no test may depend on what another test left in the settings."""
    for key, value in dict(BASE, **over).items():
        setattr(win.settings, "cable_gland_" + key, value)


@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    set_settings(w)
    w.doc.dirty = False
    QCoreApplication.processEvents()            # handle the deferred initial view now
    w.resize(900, 600)
    yield w
    w.doc.dirty = False
    w.close()


# ------------------------------------------------------------------ the parts as they print

@pytest.mark.parametrize("size,cable", TYPICAL)
def test_every_part_is_one_valid_volume_that_stands_on_the_bed(size, cable):
    n = numbers(cable=cable, size=size)
    parts = cg.gland_parts(cable=cable, wall=3.0, size=size)
    assert [name for name, _m in parts] == ["Cable gland - body", "Cable gland - cap",
                                            "Cable gland - seal", "Cable gland - lock nut"]
    for name, m in parts:
        assert m.status() == mf.Error.NoError, f"{name} is not a valid volume"
        assert not m.is_empty() and m.volume() > 0.0, f"{name} built nothing"
        assert len(m.decompose()) == 1, f"{name} is not one piece"
        assert m.genus() == 1, f"{name} does not have one hole straight through it"
        lo, hi = bbox(m)
        assert lo[2] == pytest.approx(0.0, abs=1e-6), f"{name} does not stand on the bed"
        assert hi[2] > 0.0
    body, cap, seal, nut = (m for _n, m in parts)
    assert bbox(body)[1][2] == pytest.approx(n["height"]), "the body is not as tall as it says"
    assert bbox(cap)[1][2] == pytest.approx(n["cap_h"]), "the cap is not as tall as it says"
    assert bbox(seal)[1][2] == pytest.approx(n["finger_len"]), "the sleeve is not as long as them"
    assert bbox(nut)[1][2] == pytest.approx(n["nut_h"] + n["ring_h"])


def test_the_default_gland_leaves_the_sleeve_out_when_it_is_asked_for_none():
    names = [name for name, _m in cg.gland_parts(cable=6.0, seal=False)]
    assert names == ["Cable gland - body", "Cable gland - cap", "Cable gland - lock nut"]


@pytest.mark.parametrize("size,cable", TYPICAL)
def test_the_body_carries_a_thread_of_the_size_it_was_named_for(size, cable):
    n = numbers(cable=cable, size=size)
    m = cg.body(cable=cable, wall=3.0, size=size)
    z = n["flange_h"] + 0.5 * n["wall_len"]        # the middle of the wall thread
    band = mf.Manifold.cylinder(cg.PITCH, 40.0, 40.0, 128).translate((0.0, 0.0, z - 0.5 * cg.PITCH))
    reach = max(float(np.asarray(q.bounding_box(), dtype=float)[3]) for q in (m ^ band).decompose())
    assert reach == pytest.approx(0.5 * n["major"], abs=0.06), "the crest is not the major radius"
    root = 0.5 * (n["major"] - 1.0825 * cg.PITCH)
    hole = (band - m).volume() / band.volume()
    assert hole > 0.02, "there is no thread to speak of on the body"
    assert n["r_bore"] <= root - cg.TUBE_W + 1e-9, "the bore leaves no wall under the root"


@pytest.mark.parametrize("size,cable", TYPICAL)
def test_the_slots_of_the_fingers_cut_the_tube_and_leave_it_held_to_the_body(size, cable):
    n = numbers(cable=cable, size=size)
    m = cg.body(cable=cable, wall=3.0, size=size)
    z = n["flange_h"] + n["wall_len"] + n["cap_len"] + 0.5 * n["finger_len"]
    band = mf.Manifold.cylinder(0.05, 40.0, 40.0, 128).translate((0.0, 0.0, z - 0.025))
    assert len((m ^ band).decompose()) == n["fingers"], "the tube is not cut into those fingers"
    held = n["flange_h"] + n["wall_len"] + n["cap_len"] + 0.5 * cg.SLOT_STOP
    assert len((m ^ mf.Manifold.cylinder(0.05, 40.0, 40.0, 128)
                .translate((0.0, 0.0, held - 0.025))).decompose()) == 1, \
        "the slots cut the fingers off the body"


@pytest.mark.parametrize("size,cable", TYPICAL)
def test_the_sleeve_is_the_room_between_the_fingers_and_the_cable(size, cable):
    n = numbers(cable=cable, size=size)
    m = cg.seal_sleeve(cable=cable, wall=3.0, size=size)
    lo, hi = bbox(m)
    assert hi[0] - lo[0] == pytest.approx(n["bore"], abs=0.02), "the sleeve is not the bore"
    r_in = min(max(cg.SEAL_MIN, 0.5 * n["cable"] - cg.SEAL_SHRINK), n["r_bore"] - cg.SEAL_MIN)
    rod = cylinder(r_in - 0.02, 0.0, n["finger_len"])
    assert (rod ^ m).volume() == pytest.approx(0.0, abs=1.0), "the sleeve is not a sleeve"
    assert (cylinder(0.5 * n["cable"], 0.0, n["finger_len"]) ^ m).volume() > 0.0, \
        "the cable does not press on the sleeve"


@pytest.mark.parametrize("size,cable", TYPICAL)
def test_the_nut_carries_a_ring_outside_the_thread_and_inside_its_flats(size, cable):
    n = numbers(cable=cable, size=size)
    m = cg.lock_nut(cable=cable, wall=3.0, size=size)
    assert n["ring_ro"] > 0.5 * n["major"] + cg.THREAD_CLR, "the ring would rub on the thread"
    assert n["ring_ro"] < 0.5 * n["nut_af"], "the ring would stand past the flats"
    if n["ring_h"] > 0.0:
        z = n["nut_h"] + 0.5 * n["ring_h"]
        ring = (mf.Manifold.cylinder(0.05, 40.0, 40.0, 128)
                .translate((0.0, 0.0, z - 0.025)) ^ m).volume()
        band = math.pi * (n["ring_ro"] ** 2 - n["ring_ri"] ** 2) * 0.05
        assert ring == pytest.approx(band, rel=0.15), "the ring is not the collar it says"


def test_the_ring_is_part_of_the_nut_and_not_of_the_wall():
    full = numbers(wall=3.0, size="M20")
    thin = numbers(wall=1.0, size="M20")
    assert full["ring_h"] == pytest.approx(cg.RING_H)
    assert thin["ring_h"] == pytest.approx(cg.RING_H), "the ring rests on the wall, in it or not"
    assert thin["wall_len"] == pytest.approx(1.0 + thin["ring_h"] + thin["nut_h"] + cg.THREAD_OVER)


# ------------------------------------------------------------------ the table and the numbers

def test_the_table_names_the_smallest_size_that_takes_a_cable():
    for name, (_lo, hi) in cg.SIZES:
        assert cg.pick(hi) == name
    assert cg.pick(2.0) == "M12" and cg.pick(6.5) == "M12"
    assert cg.pick(7.0) == "M16" and cg.pick(8.0) == "M16"
    assert cg.pick(8.5) == "M20" and cg.pick(12.0) == "M20"
    assert cg.pick(12.5) == "M25" and cg.pick(16.0) == "M25"
    assert cg.pick(16.5) == "M32" and cg.pick(25.0) == "M32"


@pytest.mark.parametrize("asked,name", [("M20", "M20"), ("m20", "M20"), (" 20 ", "M20"),
                                        ("25", "M25"), ("M12", "M12")])
def test_a_size_is_understood_however_it_is_written(asked, name):
    assert cg.size_of(asked) == name
    assert numbers(size=asked)["size"] == name


@pytest.mark.parametrize("asked", ["M14", "M40", "G20", "hello"])
def test_a_size_that_is_not_made_is_refused(asked):
    with pytest.raises(ValueError):
        cg.sizes(cable=6.0, size=asked)


def test_no_size_means_the_smallest_one_that_takes_the_cable():
    assert numbers(cable=9.0, size=None)["size"] == "M20"
    assert numbers(cable=9.0, size="")["size"] == "M20"


def test_the_hole_in_the_wall_is_the_thread_plus_the_room_to_turn_it_in():
    assert cg.drill_diameter(20.0) == pytest.approx(20.3)
    assert cg.drill_text(20.0) == "Drill a hole of 20.3 mm in the wall"
    assert numbers(size="M20")["drill"] == pytest.approx(20.3)
    assert numbers(size="M32")["drill"] == pytest.approx(32.3)


def test_the_body_is_tall_enough_to_reach_over_the_wall_and_the_nut():
    n = numbers(cable=9.0, wall=6.0, size="M20")
    assert n["wall_len"] == pytest.approx(6.0 + n["ring_h"] + n["nut_h"] + cg.THREAD_OVER)
    assert n["height"] == pytest.approx(n["flange_h"] + n["wall_len"] + n["cap_len"]
                                        + n["finger_len"])


@pytest.mark.parametrize("kw", [dict(cable=1.0), dict(cable=99.0), dict(wall=0.2), dict(wall=90.0),
                                dict(squeeze=0.0), dict(squeeze=9.0), dict(fingers=2),
                                dict(fingers=99)])
def test_a_size_that_cannot_be_printed_becomes_the_nearest_one_that_can(kw):
    n = numbers(**kw)
    assert cg.CABLE_MIN <= n["cable"] <= cg.CABLE_MAX
    assert cg.WALL_MIN <= n["wall"] <= cg.WALL_MAX
    assert cg.SQUEEZE_MIN <= n["squeeze"] <= cg.SQUEEZE_MAX
    assert cg.FINGERS_MIN <= n["fingers"] <= cg.FINGERS_MAX


@pytest.mark.parametrize("kw", [dict(cable="thin"), dict(cable=None), dict(wall=[]),
                                dict(cable=float("nan")), dict(wall=float("inf")),
                                dict(fingers="eight")])
def test_a_number_that_is_not_a_number_is_refused_with_a_message(kw):
    with pytest.raises(ValueError) as got:
        cg.sizes(**dict(BASE, **kw))
    assert "cable gland" in str(got.value)


def test_a_size_whose_thread_the_cable_would_eat_is_refused():
    with pytest.raises(ValueError) as got:
        cg.sizes(cable=12.0, wall=3.0, size="M12", seal=False)
    assert "M12" in str(got.value) and "bigger" in str(got.value)


# ------------------------------------------------------------------ nothing needs support

@pytest.mark.parametrize("size,cable", TYPICAL)
@pytest.mark.parametrize("seal", [True, False])
def test_a_gland_prints_bare_whatever_it_was_asked(size, cable, seal):
    n = numbers(cable=cable, size=size, seal=seal)
    kw = dict(cable=cable, wall=3.0, size=size, seal=seal)
    for m, zones in ((cg.body(**kw), ()),
                     (cg.cap(**kw), (cap_thread,)),
                     (cg.lock_nut(**kw), (nut_thread,)),
                     (cg.seal_sleeve(**kw), ())):
        lean, radius, z, area = needs_support(m, n, zones)
        assert len(lean) == 0, ("faces lean down outside the threads: "
                                + str(sorted(zip(np.round(z, 1), np.round(radius, 1),
                                                 np.round(lean, 1)))))
        assert bed_islands(m)[0] > 0.0, "the part touches the bed nowhere"


def test_the_fingers_lean_in_by_the_taper_they_promise_and_end_thick_enough():
    n = numbers(cable=9.0, size="M20")
    m = cg.body(cable=9.0, wall=3.0, size="M20")
    z0 = n["flange_h"] + n["wall_len"] + n["cap_len"]

    def reach(z):
        band = mf.Manifold.cylinder(0.05, 40.0, 40.0, 128).translate((0.0, 0.0, z - 0.025))
        pieces = (m ^ band).decompose()
        assert pieces, "nothing of the fingers is left at that height"
        return max(abs(float(np.asarray(q.bounding_box(), dtype=float)[i]))
                   for q in pieces for i in (0, 3))

    za, zb = z0 + 2.0, z0 + n["finger_len"] - 0.5
    slope = (reach(za) - reach(zb)) / (zb - za)
    assert slope == pytest.approx(math.tan(math.radians(cg.TAPER)), abs=0.01), \
        "the fingers do not lean in by the taper they promise"
    assert reach(zb) == pytest.approx(n["r_tip"] + 0.5 * math.tan(math.radians(cg.TAPER)),
                                      abs=0.06)
    assert n["r_tip"] == pytest.approx(n["r_bore"] + n["close"] + cg.FINGER_TIP)


# ------------------------------------------------------------------ the screwed-together gland

@pytest.mark.parametrize("size,cable", TYPICAL)
@pytest.mark.parametrize("wall", [1.0, 3.0, 5.0, 10.0])
@pytest.mark.parametrize("seal", [True, False])
def test_the_parts_run_into_one_another_with_the_clearance_of_their_thread_and_nothing_more(
        size, cable, wall, seal):
    a = cg.assembly(cable=cable, wall=wall, size=size, seal=seal)
    got = {name: m for name, m in a["placed"]}
    body, cap = got["Cable gland - body"], got["Cable gland - cap"]
    nut = got["Cable gland - lock nut"]
    # below the fingers the cap only runs in its thread; above them its cone stands in the room that
    # the fingers give up when they are pressed in, which is the clamp and not a mistake
    under = (body ^ cap ^ mf.Manifold.cylinder(a["z_f0"], 60.0, 60.0, 96)).volume()
    assert under < 1.0, f"the cap does not run in over the thread ({under:.1f})"
    assert (body ^ nut).volume() < 1.0, "the nut does not run in over the thread"
    assert (cap ^ nut).volume() < 1.0, "the cap stands in the nut"
    assert a["z_close"] >= a["z_tip"], "the cone does not reach the tips of the fingers"


@pytest.mark.parametrize("size,cable", TYPICAL)
@pytest.mark.parametrize("squeeze", [cg.SQUEEZE_MIN, cg.SQUEEZE_MAX])
def test_a_big_squeeze_makes_a_longer_cone_in_the_cap_and_not_a_taller_foot_under_the_fingers(
        size, cable, squeeze):
    """The foot of the fingers leans down into the root of the thread and stands in the short band
    the cap rises over between its thread and its bore. Squeezed hard, the clamp needs a longer run,
    which the cone of the cap gives it; a foot that grew with it would run into the thread the cap
    runs in, so the foot is leaned back instead - up to what still prints bare."""
    n = numbers(cable=cable, size=size, seal=True, squeeze=squeeze)
    assert n["collar"] <= n["trans"] + 1e-6, "the foot of the fingers stands in the cap thread"
    assert n["finger_len"] == pytest.approx(cg.FINGER_FACTOR * n["major"])
    a = cg.assembly(cable=cable, wall=3.0, size=size, seal=True, squeeze=squeeze)
    got = {name: m for name, m in a["placed"]}
    body, cap = got["Cable gland - body"], got["Cable gland - cap"]
    under = (body ^ cap ^ mf.Manifold.cylinder(a["z_f0"], 60.0, 60.0, 96)).volume()
    assert under < 1.0, f"the cap does not run in over the thread ({under:.1f})"
    assert clamp_across([body, cap], a["z_close"]) == pytest.approx(
        max(n["bore"] - 2.0 * squeeze, n["cable"]), abs=0.3), \
        "the clamp is not as wide as the numbers promise"
    lean, _radius, _z, area = needs_support(body, n)
    assert not len(lean), "the foot of the fingers leans so far back that it needs support"


@pytest.mark.parametrize("size,cable", TYPICAL)
@pytest.mark.parametrize("seal", [True, False])
def test_the_cone_of_the_cap_closes_the_clamp_to_the_diameter_it_says(size, cable, seal):
    a = cg.assembly(cable=cable, wall=3.0, size=size, seal=seal)
    got = [m for _n, m in a["placed"] if "seal" not in _n]
    want = max(a["bore"] - 2.0 * a["close"], a["cable"])
    assert clamp_across(got, a["z_close"]) == pytest.approx(want, abs=0.3), \
        "the clamp is not as wide as the numbers promise"


@pytest.mark.parametrize("size,cable", TYPICAL)
@pytest.mark.parametrize("seal", [True, False])
def test_the_cone_never_closes_past_the_cable_it_clamps(size, cable, seal):
    """A clamp that closes tighter than the cable in it is a knot, not a clamp: the cone of the cap
    ends where the cable is, so a cable of the asked diameter still comes through the whole gland
    and the squeeze that was asked for is only reached where there is room for it."""
    a = cg.assembly(cable=cable, wall=3.0, size=size, seal=seal)
    assert a["z_close"] == pytest.approx(a["z_tip"] + a["closure"])
    assert clamp_across([m for _n, m in a["placed"] if "seal" not in _n], a["z_close"]) \
        >= a["cable"] - 0.15
    rod = cylinder(0.5 * cable - 0.05, -2.0, a["z_top"])
    for name, m in a["placed"]:
        if "seal" in name:
            continue
        assert (rod ^ m).volume() < 0.05, f"the cone stands in the cable: {name}"


@pytest.mark.parametrize("kw", [dict(cable=cg.CABLE_MIN, wall=cg.WALL_MAX, size="M32", seal=True),
                                dict(cable=cg.CABLE_MIN, wall=cg.WALL_MIN, size="M12", seal=False),
                                dict(cable=cg.CABLE_MAX, wall=cg.WALL_MAX, size="M32", seal=True),
                                dict(cable=3.0, wall=3.0, size="M12", seal=True,
                                     fingers=cg.FINGERS_MIN),
                                dict(cable=9.0, wall=cg.WALL_MAX, size="M20", seal=True,
                                     squeeze=cg.SQUEEZE_MAX),
                                dict(cable=12.0, wall=cg.WALL_MIN, size="M20", seal=False,
                                     squeeze=cg.SQUEEZE_MIN)])
def test_a_gland_at_the_ends_of_what_can_be_asked_keeps_its_promise(kw):
    """The smallest cable in the biggest gland and the biggest in the smallest, the thinnest wall
    and the thickest, three fingers and the squeeze at both of its ends: whatever is asked, the nut
    stands on the face of the wall, the cable comes through and the clamp closes as far as the cable
    lets it."""
    a = cg.assembly(**kw)
    cable = a["cable"]
    assert a["z_mouth"] >= a["z_nut"] + a["nut_h"] + cg.THREAD_OVER - 1e-6, \
        "the skirt of the cap stands on the nut"
    nut = next(m for name, m in a["placed"] if "nut" in name)
    assert (nut ^ mf.Manifold.cylinder(a["z_wall"] - 0.01, 60.0, 60.0, 96)).volume() < 1e-6, \
        "the nut is screwed into the wall"
    closed = clamp_across([m for name, m in a["placed"] if "seal" not in name], a["z_close"])
    assert closed == pytest.approx(max(a["bore"] - 2.0 * a["close"], cable), abs=0.3), \
        "the clamp does not close as far as the cable lets it"
    rod = cylinder(0.5 * cable - 0.05, -2.0, a["z_top"])
    for name, m in a["placed"]:
        if "seal" in name:
            continue
        assert (rod ^ m).volume() < 0.05, f"the cable rubs on the {name}"


def test_a_cable_bigger_than_the_range_of_the_size_still_comes_through_it():
    """The dialog warns about a cable outside the range of a size, but a gland that is asked for
    anyway is made wide enough for that cable; it is only refused when the thread would be eaten."""
    n = numbers(cable=7.5, wall=3.0, size="M12", seal=True)
    assert n["bore"] == pytest.approx(8.5), "the bore does not follow a cable over the range"
    a = cg.assembly(cable=7.5, wall=3.0, size="M12", seal=True)
    rod = cylinder(0.5 * 7.5 - 0.05, -2.0, a["z_top"])
    for name, m in a["placed"]:
        if "seal" in name:
            continue
        assert (rod ^ m).volume() < 0.05, f"the cable rubs on the {name}"
    with pytest.raises(ValueError) as got:
        cg.sizes(cable=8.5, wall=3.0, size="M12", seal=True)
    assert "M12" in str(got.value)


@pytest.mark.parametrize("size,cable", TYPICAL)
def test_a_cable_of_the_asked_diameter_passes_and_is_gripped_by_the_sleeve(size, cable):
    a = cg.assembly(cable=cable, wall=3.0, size=size, seal=True)
    got = {name: m for name, m in a["placed"]}
    rod = cylinder(0.5 * cable - 0.05, -2.0, a["z_top"])
    for name in ("Cable gland - body", "Cable gland - cap", "Cable gland - lock nut"):
        assert (rod ^ got[name]).volume() < 0.05, f"the cable rubs on the {name}"
    assert (rod ^ got["Cable gland - seal"]).volume() > 1.0, "nothing squeezes the sleeve"


def test_a_cable_of_the_asked_diameter_is_gripped_by_the_fingers_without_a_sleeve():
    a = cg.assembly(cable=9.0, wall=3.0, size="M20", seal=False)
    got = {name: m for name, m in a["placed"]}
    rod = cylinder(4.5 - 0.05, -2.0, a["z_top"])
    for name, m in got.items():
        assert (rod ^ m).volume() < 0.05, f"the cable rubs on the {name}"
    tight = cylinder(4.5 + 0.2, -2.0, a["z_top"])
    assert (tight ^ got["Cable gland - body"]).volume() > 1.0, \
        "the fingers do not close far enough to hold the cable"


@pytest.mark.parametrize("size,cable", TYPICAL)
def test_the_assembly_stands_the_parts_where_the_gland_is_built(size, cable):
    a = cg.assembly(cable=cable, wall=3.0, size=size, seal=True)
    assert a["z_thread"] == pytest.approx(a["flange_h"])
    assert a["z_wall"] == pytest.approx(a["flange_h"] + 3.0)
    assert a["z_nut"] == pytest.approx(a["z_wall"] + a["ring_h"]), \
        "the nut does not stand on the ring, on the face of the wall"
    assert a["z_f0"] == pytest.approx(a["flange_h"] + a["wall_len"] + a["cap_len"])
    assert a["z_tip"] == pytest.approx(a["z_f0"] + a["finger_len"])
    assert a["z_close"] == pytest.approx(a["z_tip"] + a["closure"])
    assert set(a["transforms"]) == {"body", "cap", "seal", "nut"}
    assert a["transforms"]["body"].shape == (3, 4)
    body, cap, seal, nut = (m for _n, m in a["placed"])
    assert bbox(body)[0][2] == pytest.approx(0.0), "the body does not stay where it was built"
    assert bbox(seal)[0][2] == pytest.approx(a["z_f0"], abs=1e-6), "the sleeve is not in them"
    assert bbox(cap)[1][2] == pytest.approx(a["z_top"], abs=1e-6)
    assert bbox(nut)[0][2] == pytest.approx(a["z_nut"] - a["ring_h"], abs=1e-6)


@pytest.mark.parametrize("size,cable", TYPICAL)
@pytest.mark.parametrize("wall", [1.0, 3.0, 10.0])
def test_the_nut_holds_the_wall_between_it_and_the_flange(size, cable, wall):
    """The gland is bolted in by the nut: the ring stands on the face of the wall, the flange on the
    other face, and of everything the nut, the cap and the sleeve reach, nothing stands in the hole
    that was drilled for the thread."""
    a = cg.assembly(cable=cable, wall=wall, size=size, seal=True)
    got = {name: m for name, m in a["placed"]}
    nut = got["Cable gland - lock nut"]
    assert bbox(nut)[0][2] == pytest.approx(a["z_wall"], abs=1e-6), \
        "the ring of the nut does not rest on the face of the wall"
    assert (nut ^ mf.Manifold.cylinder(a["z_wall"] - 0.01, 60.0, 60.0, 96)).volume() < 1e-6, \
        "the nut is screwed into the wall instead of against it"
    assert a["z_mouth"] >= a["z_nut"] + a["nut_h"] + cg.THREAD_OVER - 1e-6, \
        "the skirt of the cap stands on the nut and cannot be turned by hand"
    assert a["cap_len"] - a["trans"] >= 3.0 * cg.PITCH - 1e-6, \
        "fewer than three turns of the cap thread bite into the body"
    plate = mf.Manifold.cylinder(wall + 2.0, 0.5 * a["drill"] - 0.05, 0.5 * a["drill"] - 0.05,
                                 96).translate((0.0, 0.0, a["z_thread"] - 1.0))
    for name, m in got.items():
        in_hole = (m ^ plate).volume()
        if name == "Cable gland - body":
            assert in_hole > 0.0, "the body does not go through the hole in the wall"
        else:
            assert in_hole < 1e-6, f"the {name} stands in the hole of the wall ({in_hole:.3f})"


# ------------------------------------------------------------------ the four parts on the bed

@pytest.mark.parametrize("size,cable", TYPICAL)
def test_the_parts_lie_side_by_side_on_the_bed(size, cable):
    parts = cg.cable_gland(cable=cable, wall=3.0, size=size)
    assert len(parts) == 4
    boxes = [np.asarray(m.bounding_box(), dtype=float) for _n, m in parts]
    for i in range(len(parts) - 1):
        assert boxes[i + 1][0] - boxes[i][3] == pytest.approx(cg.BED_GAP, abs=1e-6)
    for b in boxes:
        assert b[1] + b[4] == pytest.approx(0.0, abs=1e-6), "the part is not centred in y"
    for _n, m in parts:
        lo, hi = bbox(m)
        assert lo[2] == pytest.approx(0.0, abs=1e-6)
    assert 0.5 * (min(b[0] for b in boxes) + max(b[3] for b in boxes)) == pytest.approx(
        0.0, abs=1e-6), "the row is not centred in x"


def test_the_row_of_parts_is_a_nut_wide_apart_and_never_overlaps():
    parts = cg.cable_gland(cable=2.0, wall=1.0, seal=False)
    boxes = [np.asarray(m.bounding_box(), dtype=float) for _n, m in parts]
    assert len(parts) == 3
    assert all(boxes[i + 1][0] > boxes[i][3] for i in range(len(boxes) - 1))


# ------------------------------------------------------------------ in the window

def _mesh(m):
    placed = m.to_mesh()
    return np.asarray(placed.vert_properties)[:, :3], np.asarray(placed.tri_verts), 0


@needs_engine
def test_the_body_and_the_cap_slice_without_support(tmp_path):
    lib = cura_profiles.Library(RESOURCES)
    p = lib.printer("creality_ender3")
    v, m = p.default_variant(), p.default_material(p.default_variant())
    stacks = p.stacks(v, m, "standard", {"infill_sparse_density": 0.0, "support_enabled": False})
    parts = [m for _n, m in cg.cable_gland(cable=9.0, wall=3.0, size="M20")]
    out = tmp_path / "gland.gcode"
    slicer.slice_meshes(stacks, [_mesh(q) for q in parts], str(out))
    text = out.read_text(encoding="utf-8")
    assert ";TYPE:SUPPORT" not in text, "the gland needs support it is not meant to have"
    assert text.count(";LAYER:") > 20, "barely anything was sliced"


def test_the_gland_comes_into_the_model_as_one_undo_step(win):
    wanted = cg.cable_gland(cable=9.0, wall=3.0, size="M20")
    steps = len(win.doc.undo_stack)
    win.make_cable_gland_model(dict(BASE, cable=9.0, size="M20"))
    assert pump_until(lambda: len(win.doc.groups) == 4), "the gland did not come in"
    assert len(win.doc.undo_stack) == steps + 1, "the gland is not one undo step"
    assert [g.name for g in win.doc.groups] == ["Cable gland - body", "Cable gland - cap",
                                                "Cable gland - seal", "Cable gland - lock nut"]
    assert pump_until(lambda: all(g.ents.to_manifold().volume() > 0.0 for g in win.doc.groups))
    for (name, m), group in zip(wanted, win.doc.groups):
        got = group.ents.to_manifold()
        assert got.status() == mf.Error.NoError, name
        assert got.volume() == pytest.approx(m.volume(), rel=1e-3), f"{name} is not what was built"
    lo = min(float(np.asarray(g.bbox(), dtype=float)[0][2]) for g in win.doc.groups)
    bx, by, _bz = win.settings.bed_size
    assert lo == pytest.approx(0.0), "the parts do not stand on the bed"
    boxes = [np.asarray(g.bbox(), dtype=float) for g in win.doc.groups]
    assert min(b[0][0] for b in boxes) > 0.0
    assert max(b[1][0] for b in boxes) < bx
    assert max(b[1][1] for b in boxes) < by
    assert pump_until(lambda: "gland" in win.hint.text().lower()), win.hint.text()
    assert "20.3" in win.hint.text(), "the hole to drill was not said with the gland"
    win.doc.undo()
    assert win.doc.groups == []


def test_a_gland_without_a_sleeve_comes_in_as_three_parts(win):
    win.make_cable_gland_model(dict(BASE, cable=9.0, size="M20", seal=False))
    assert pump_until(lambda: len(win.doc.groups) == 3), "the gland did not come in"
    assert win.doc.groups[-1].name == "Cable gland - lock nut"
    assert pump_until(lambda: all(g.ents.to_manifold().genus() == 1 for g in win.doc.groups))


def test_the_gland_stands_under_the_cables_in_parts(win):
    win.set_mode("3d")
    menu = win.parts_category("Cables")
    assert win.a_cable_gland in menu.actions()
    assert win.a_cable_gland.text().replace("&", "").startswith("Cable Gland")
    labels = [a.text().replace("&", "").replace("…", "") for a in win.flat_actions(menu)]
    assert labels.index("Cable Gland") == labels.index("Cable Comb") + 1
    assert labels.index("Cable Winder") == labels.index("Cable Gland") + 1


def test_a_gland_that_cannot_be_built_leaves_the_model_as_it_was(win):
    steps = len(win.doc.undo_stack)
    win.make_cable_gland_model(dict(BASE, cable="thin"))
    assert pump_until(lambda: "failed" in win.hint.text().lower()), win.hint.text()
    assert win.doc.groups == [], "a refused gland was put in the model anyway"
    assert len(win.doc.undo_stack) == steps
    assert "cable gland" in win.hint.text().lower(), win.hint.text()


def test_the_dialog_starts_at_a_thing_when_the_stored_choice_is_gone(win, monkeypatch):
    seen = {}

    def fill(dlg):
        seen["start"] = [round(dlg.cable.value(), 2), round(dlg.wall.value(), 2),
                         dlg.size.currentData(), dlg.seal.isChecked(),
                         round(dlg.squeeze.value(), 2), int(dlg.fingers.value())]
        seen["info"] = (dlg.info.text(), dlg.info.styleSheet())
        seen["ok"] = dlg.bb.button(QDialogButtonBox.Ok).isEnabled()
        return QDialog.Accepted

    set_settings(win, cable=1.0, wall=30.0, size="M99", seal=True, squeeze=9.0, fingers=2)
    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.cable_gland_dialog()
    assert seen["start"] == [cg.CABLE_MIN, cg.WALL_MAX, "", True, cg.SQUEEZE_MAX,
                             cg.FINGERS_MIN]
    assert seen["ok"], "a gland that prints was blocked: " + seen["info"][0]
    assert seen["info"][0].startswith("<i>") and seen["info"][1] == "", seen["info"]
    assert "Drill a hole" in seen["info"][0], seen["info"][0]
    assert pump_until(lambda: len(win.doc.groups) == 4), "no gland in the model"
    back = app_module.Settings()
    assert back.cable_gland_cable == pytest.approx(cg.CABLE_MIN)
    assert back.cable_gland_wall == pytest.approx(cg.WALL_MAX)
    assert back.cable_gland_size == ""
    assert back.cable_gland_squeeze == pytest.approx(cg.SQUEEZE_MAX)


def test_the_dialog_starts_at_the_last_values_and_remembers_the_new_ones(win, monkeypatch):
    seen = {}

    def fill(dlg):
        seen["title"] = dlg.windowTitle()
        seen["start"] = [round(dlg.cable.value(), 2), round(dlg.wall.value(), 2),
                         dlg.size.currentData(), dlg.seal.isChecked(),
                         round(dlg.squeeze.value(), 2), int(dlg.fingers.value())]
        seen["spins"] = len(dlg.findChildren(QDoubleSpinBox))
        seen["sizes"] = [dlg.size.itemData(i) for i in range(dlg.size.count())]
        seen["info"] = dlg.info.text()
        seen["calm"] = dlg.info.styleSheet()
        seen["ok"] = dlg.bb.button(QDialogButtonBox.Ok).isEnabled()
        dlg.seal.setChecked(False)         # without a sleeve there is nothing to squeeze
        seen["no_seal"] = [dlg.squeeze.isEnabled(), dlg.info.text()]
        dlg.seal.setChecked(True)
        dlg.size.setCurrentIndex(dlg.size.findData("M25"))
        dlg.cable.setValue(9.0)
        dlg.wall.setValue(4.0)
        dlg.squeeze.setValue(0.8)
        seen["new"] = dlg.options()
        seen["still_ok"] = dlg.bb.button(QDialogButtonBox.Ok).isEnabled()
        dlg.cable.setValue(20.0)            # a cable the chosen size was not made for
        seen["range"] = (dlg.info.text(), dlg.info.styleSheet())
        dlg.size.setCurrentIndex(dlg.size.findData("M12"))
        dlg.seal.setChecked(False)          # a cable that would eat the thread of an M12
        seen["refused"] = (dlg.bb.button(QDialogButtonBox.Ok).isEnabled(), dlg.info.text())
        dlg.size.setCurrentIndex(dlg.size.findData(""))
        dlg.seal.setChecked(True)
        dlg.cable.setValue(9.0)
        dlg.fingers.setValue(cg.FINGERS_MAX)
        seen["quiet"] = (dlg.info.text(), dlg.info.styleSheet())
        seen["final"] = dlg.options()
        return QDialog.Accepted

    set_settings(win, cable=6.0, wall=3.0, size="M20", seal=True, squeeze=0.4, fingers=6)
    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.cable_gland_dialog()
    assert seen["title"] == "Cable Gland"
    assert seen["start"] == [6.0, 3.0, "M20", True, 0.4, 6]
    assert seen["spins"] == 3, "cable, wall and squeeze carry the millimetres"
    assert seen["sizes"] == ["", "M12", "M16", "M20", "M25", "M32"]
    assert seen["info"].startswith("<i>") and "Drill a hole of 20.3 mm" in seen["info"], seen["info"]
    assert seen["calm"] == "", "a gland that fits is shown as a problem"
    assert seen["no_seal"][0] is False, "the squeeze stayed open without a sleeve"
    assert "cable itself" in seen["no_seal"][1], seen["no_seal"][1]
    assert seen["ok"] and seen["still_ok"], "a gland that can be made was blocked"
    assert "M32" in seen["range"][0] and seen["range"][1], seen["range"]
    assert not seen["refused"][0], "a cable that eats the thread was not refused"
    assert "M12" in seen["refused"][1], seen["refused"][1]
    assert seen["quiet"][1] == "" and seen["quiet"][0].startswith("<i>"), seen["quiet"]
    assert seen["final"] == dict(cable=9.0, wall=4.0, size=None, seal=True, squeeze=0.8,
                                 fingers=cg.FINGERS_MAX)
    assert pump_until(lambda: len(win.doc.groups) == 4), "no gland in the model"
    made = {g.name: g.ents.to_manifold() for g in win.doc.groups}
    assert pump_until(lambda: all(m.volume() > 0.0 for m in made.values()))
    want = dict(cable=9.0, wall=4.0, size=None, seal=True, squeeze=0.8, fingers=cg.FINGERS_MAX)
    assert made["Cable gland - body"].volume() == pytest.approx(
        cg.body(**want).volume(), rel=1e-3)
    back = app_module.Settings()
    assert (back.cable_gland_size, back.cable_gland_seal) == ("", True)
    assert back.cable_gland_cable == pytest.approx(9.0)
    assert back.cable_gland_wall == pytest.approx(4.0)
    assert back.cable_gland_squeeze == pytest.approx(0.8)
    assert back.cable_gland_fingers == cg.FINGERS_MAX
