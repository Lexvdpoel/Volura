"""Hose clamps: a printed ratchet band that closes round a hose and stays closed.

`hose_clamp.hose_clamp` gives the clamp as one flat, closed volume standing on `z = 0`: the tail
runs at the inside diameter `diameter + larger`, the head catches it one wall higher on the
outside, and the sawtooth teeth on the two facing sides move the latch by one tooth pitch around
the band, or `pitch / pi` millimetres in diameter. The band is an open strip that lies over itself
at the overlap, so the part holds no air and needs no support. `sizes` exposes the same numbers for
the dialog, clamps the range to what the band can carry, and refuses material or sizes that cannot
print; `strip` gives the outline of the strip with its tabs and its teeth, so a test can look at
the latch itself.

These tests check that the part is one valid volume with the promised latch, that the teeth of the
tail lean against the pawls of the head at every catch without rubbing, that the free tip of the
tail keeps its room in the bend over the whole travel, that it prints lying flat without support,
that its numbers are clamped or refused, and that the dialog in Parts starts at remembered values,
shows the catches, adds one undoable group and remembers what it changed.

Run with:  python -m pytest tests/test_hose_clamp.py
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
from PySide6.QtWidgets import QApplication  # noqa: E402
from PySide6.QtWidgets import QDialog, QDialogButtonBox  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import cura_profiles, hose_clamp, part_dialogs, slicer  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

BASE = dict(diameter=20.0, thickness=1.6, width=8.0, smaller=2.0, larger=1.0, squeeze=0.6,
            pitch=1.2, material="PETG")
#: the clamps at both ends of what the dialog offers
SMALLEST = dict(diameter=hose_clamp.DIAMETER_MIN, thickness=hose_clamp.THICKNESS_MIN,
                width=hose_clamp.WIDTH_MIN, smaller=hose_clamp.RANGE_MIN,
                larger=hose_clamp.RANGE_MIN, squeeze=0.0, pitch=hose_clamp.PITCH_MIN)
LARGEST = dict(diameter=hose_clamp.DIAMETER_MAX, thickness=hose_clamp.THICKNESS_MAX,
               width=hose_clamp.WIDTH_MAX, smaller=hose_clamp.RANGE_MAX,
               larger=hose_clamp.RANGE_MAX, squeeze=hose_clamp.RANGE_MAX,
               pitch=hose_clamp.PITCH_MAX)
SETTINGS = ("hose_clamp_diameter", "hose_clamp_thickness", "hose_clamp_width",
            "hose_clamp_smaller", "hose_clamp_larger", "hose_clamp_squeeze",
            "hose_clamp_pitch", "hose_clamp_material")

ENGINE, RESOURCES = slicer.find_engine(), slicer.find_resources()
needs_engine = pytest.mark.skipif(
    ENGINE is None or RESOURCES is None or slicer.engine_problem(ENGINE) is not None,
    reason="no CuraEngine that runs here (tools/fetch_curaengine.py; Linux: glibc 2.38+)")


def clamp(**kw) -> mf.Manifold:
    return hose_clamp.hose_clamp(**dict(BASE, **kw))


def numbers(**kw) -> dict:
    return hose_clamp.sizes(**dict(BASE, **kw))


def bbox(m):
    b = np.asarray(m.bounding_box(), dtype=float)
    return b[:3], b[3:]


def facets(m):
    mesh = m.to_mesh64()
    v = np.asarray(mesh.vert_properties, dtype=float)[:, :3]
    t = np.asarray(mesh.tri_verts, dtype=np.int64).reshape(-1, 3)
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    n = np.cross(b - a, c - a)
    length = np.linalg.norm(n, axis=1)
    ok = length > 1e-12
    return n[ok] / length[ok][:, None], (a + b + c)[ok] / 3.0, length[ok] / 2.0


def pump_until(predicate, timeout_s=20.0):
    app = QCoreApplication.instance()
    deadline = time.monotonic() + timeout_s
    while not predicate() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.005)
    return predicate()


def turned(loops, angle):
    """The same loops turned `angle` radians round the middle of the clamp."""
    cos, sin = math.cos(angle), math.sin(angle)
    return [[(x * cos - y * sin, x * sin + y * cos) for x, y in loop] for loop in loops]


def prism(loops, height=1.0) -> mf.Manifold:
    """The loops pulled up `height` millimetres, so two sets of teeth can be weighed together."""
    return mf.Manifold.extrude(hose_clamp._section(loops), height)


def closest(loops_a, loops_b) -> float:
    """The shortest distance between the corners of two sets of loops."""
    a = np.asarray([q for loop in loops_a for q in loop], dtype=float)
    b = np.asarray([q for loop in loops_b for q in loop], dtype=float)
    return float(np.min(np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)))


@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    w = app_module.MainWindow()
    old = {name: getattr(w.settings, name) for name in SETTINGS}
    for name, value in BASE.items():
        setattr(w.settings, "hose_clamp_" + name, value)
    w.doc.dirty = False
    QCoreApplication.processEvents()
    w.resize(900, 600)
    yield w
    for name, value in old.items():
        setattr(w.settings, name, value)
    w.settings.save()
    w.doc.dirty = False
    w.close()


# ------------------------------------------------------------------ the part

def test_the_default_clamp_is_one_valid_ratchet_on_the_bed():
    s, m = numbers(), clamp()
    assert m.status() == mf.Error.NoError and not m.is_empty()
    assert len(m.decompose()) == 1, "the clamp is not one piece"
    assert m.genus() == 0, "an open strip must not close around a hole of its own"
    lo, hi = bbox(m)
    assert lo[2] == pytest.approx(0.0), "the clamp does not stand on the bed"
    assert hi[2] - lo[2] == pytest.approx(s["width"]), "the clamp is not as high as its band"
    assert 0.5 * (lo[0] + hi[0]) == pytest.approx(0.0), "the clamp is not centred"
    assert 0.5 * (lo[1] + hi[1]) == pytest.approx(0.0), "the clamp is not centred"
    assert hi[0] - lo[0] == pytest.approx(s["outside"], abs=0.05), \
        "the latch does not reach the promised outside diameter"
    assert hi[1] - lo[1] < hi[0] - lo[0], "the open head would not stand out in one direction"


def test_the_clamp_needs_no_support_when_it_prints_lying_flat():
    n, c, area = facets(clamp())
    down = (n[:, 2] < -0.005) & (area > 0.02) & (c[:, 2] > 1e-6)
    assert not down.any(), "a face above the bed looks down and would need support"


def test_the_latch_steps_by_one_tooth_over_pi_in_diameter():
    s = numbers()
    caught = hose_clamp.latches(D=s["diameter"], smaller=s["smaller"], larger=s["larger"],
                                pitch=s["pitch"], squeeze=s["squeeze"])
    step = s["pitch"] / math.pi
    assert caught[0] == pytest.approx(s["diameter"] + s["larger"])
    assert caught[-1] <= s["diameter"] - s["smaller"] + 1e-9
    assert all(a - b == pytest.approx(step, abs=1e-8) for a, b in zip(caught, caught[1:-1]))
    nominal = hose_clamp.nominal_latch(D=s["diameter"], smaller=s["smaller"], larger=s["larger"],
                                       pitch=s["pitch"], squeeze=s["squeeze"])
    assert nominal == min(caught, key=lambda x: abs(x - (s["diameter"] - s["squeeze"])))
    assert s["latches"] == caught and s["nominal"] == pytest.approx(nominal)
    assert s["teeth"] == len(caught) - 1 or s["teeth"] >= len(caught) - 1


@pytest.mark.parametrize("kw", (SMALLEST, LARGEST))
def test_the_smallest_and_the_largest_clamp_are_valid(kw):
    s, m = numbers(**kw), clamp(**kw)
    assert m.status() == mf.Error.NoError and not m.is_empty()
    assert len(m.decompose()) == 1
    assert m.genus() == 0, "the clamp holds a pocket of air it would print as a hole"
    lo, hi = bbox(m)
    assert lo[2] == pytest.approx(0.0)
    assert hi[0] - lo[0] == pytest.approx(s["outside"], abs=0.05), \
        "the dialog promises an outside diameter the clamp does not have"


@pytest.mark.parametrize("kw", (dict(), SMALLEST, LARGEST))
def test_the_band_is_an_open_strip_whose_free_tip_keeps_its_room(kw):
    s = hose_clamp.strip(**dict(BASE, **kw))
    #: drawn together over its whole travel, the tip of the tail stops TIP_CLEARANCE short of the
    #: place where the strip bends outward to pass under the head
    ahead = s["head_angle"] + s["bend_angle"] - s["tip_angle"] - s["travel"]
    assert ahead * s["pitch_r"] == pytest.approx(hose_clamp.TIP_CLEARANCE, abs=1e-6)
    #: and as it lies printed, the arc between the tip and that bend carries the whole closing
    #: travel and a millimetre more
    left = (s["tail_angle"] - s["tip_angle"]) * s["pitch_r"]
    assert left > s["travel"] * s["pitch_r"] + hose_clamp.TIP_CLEARANCE
    assert s["tip_angle"] < s["tail_angle"] - s["transition"], "the tip lies in the bend itself"
    m = clamp(**kw)
    assert m.genus() == 0, "a strip that lies over itself must hold no air"


@pytest.mark.parametrize("kw", (dict(), SMALLEST, LARGEST))
def test_the_tabs_lie_side_by_side_so_pliers_pull_the_tail_under_the_head(kw):
    s = hose_clamp.strip(**dict(BASE, **kw))
    head_tab, tail_tab = (np.array(loop) for loop in s["tabs"])
    head_a = np.arctan2(head_tab[:, 1], head_tab[:, 0])
    tail_a = np.arctan2(tail_tab[:, 1], tail_tab[:, 0])
    assert head_a.min() >= -1e-9, "the handle of the head stands on the free end of the head"
    first_tooth = s["teeth_from"] - 2.0 * math.pi
    #: the handle of the tail stands just behind its last tooth, on the side away from the head
    assert tail_a.max() < first_tooth
    assert (first_tooth - tail_a.max()) * s["tail_out"] == pytest.approx(hose_clamp.TAB_GAP)
    #: drawn as tight as it goes, it still stays short of the free end of the head
    assert tail_a.max() + s["travel"] < 0.0


def test_the_teeth_lean_on_the_pawls_at_every_catch():
    s = hose_clamp.strip(**BASE)
    tail, pawl = s["tail_teeth"], s["pawl_teeth"]
    assert tail and pawl, "a clamp without teeth catches on nothing"
    catcher = prism(pawl)
    step = s["pitch_angle"]
    for k in range(s["teeth"] + 1):
        moved = turned(tail, k * step)
        assert (prism(moved) ^ catcher).volume() == pytest.approx(0.0, abs=1e-9), \
            f"tooth {k} rubs against a pawl"
        assert closest(moved, pawl) < 0.1, f"tooth {k} is nowhere near a pawl"


def test_the_range_is_clamped_to_the_room_the_band_has():
    s = numbers(diameter=hose_clamp.DIAMETER_MIN, smaller=99.0, larger=99.0)
    assert s["smaller"] + s["larger"] == pytest.approx(hose_clamp.RANGE_ROOM
                                                       * hose_clamp.DIAMETER_MIN)
    assert numbers(diameter=20.0, smaller=-9.0, larger=-9.0)["smaller"] == hose_clamp.RANGE_MIN
    assert numbers(diameter=20.0, squeeze=99.0)["squeeze"] == pytest.approx(2.0)


@pytest.mark.parametrize("bad", (float("nan"), float("inf"), None, "wide"))
def test_a_number_that_is_no_number_is_refused(bad):
    for key in ("diameter", "thickness", "width", "smaller", "larger", "squeeze", "pitch"):
        with pytest.raises(ValueError):
            hose_clamp.hose_clamp(**dict(BASE, **{key: bad}))
        with pytest.raises(ValueError):
            hose_clamp.sizes(**dict(BASE, **{key: bad}))


@pytest.mark.parametrize("bad", (None, "", "Wood"))
def test_an_unknown_material_is_refused(bad):
    with pytest.raises(ValueError, match="material"):
        hose_clamp.hose_clamp(**dict(BASE, material=bad))
    with pytest.raises(ValueError, match="material"):
        hose_clamp.sizes(**dict(BASE, material=bad))


def test_a_pitch_too_fine_for_a_big_hose_is_refused():
    with pytest.raises(ValueError, match="coarser"):
        hose_clamp.hose_clamp(diameter=80.0, thickness=3.0, pitch=0.8)


def test_a_pitch_that_leans_the_teeth_over_is_refused():
    with pytest.raises(ValueError, match="finer"):
        hose_clamp.hose_clamp(diameter=5.0, thickness=1.0, pitch=2.0)
    assert hose_clamp.sizes(diameter=5.0, thickness=1.0, pitch=1.2)["teeth"] >= 1


# ------------------------------------------------------------------ the interface

def test_the_dialog_starts_at_the_settings_and_shows_the_latches(win):
    for name, value in dict(BASE, diameter=18.0, thickness=1.2, width=9.0, smaller=1.5,
                            larger=0.5, squeeze=0.4, pitch=1.0, material="Nylon").items():
        setattr(win.settings, "hose_clamp_" + name, value)
    dlg = part_dialogs.HoseClampDialog(win)
    assert dlg.diameter.value() == pytest.approx(18.0)
    assert dlg.thickness.value() == pytest.approx(1.2)
    assert dlg.width.value() == pytest.approx(9.0)
    assert dlg.smaller.value() == pytest.approx(1.5)
    assert dlg.larger.value() == pytest.approx(0.5)
    assert dlg.squeeze.value() == pytest.approx(0.4)
    assert dlg.pitch.value() == pytest.approx(1.0)
    assert dlg.material.currentData() == "Nylon"
    assert dlg.bb.button(QDialogButtonBox.Ok).isEnabled()
    assert "mm" in dlg.info.text()

    dlg.material.setCurrentText("PLA")
    assert "PLA" in dlg.info.text()
    assert dlg.bb.button(QDialogButtonBox.Ok).isEnabled(), \
        "a warning about PLA must not forbid the part"

    dlg.diameter.setValue(80.0)
    dlg.thickness.setValue(3.0)
    dlg.smaller.setValue(2.0)
    dlg.larger.setValue(1.0)
    dlg.pitch.setValue(0.8)
    assert not dlg.bb.button(QDialogButtonBox.Ok).isEnabled(), \
        "a clamp without room for its latch must not be offered"


def test_the_parts_menu_builds_one_undoable_clamp_and_remembers_it(win, monkeypatch):
    wanted = dict(BASE, diameter=22.0, thickness=1.8, width=9.0, smaller=1.6, larger=1.4,
                  squeeze=0.5, pitch=1.1, material="Nylon")

    def fill(dlg):
        for key, value in wanted.items():
            if key != "material":
                getattr(dlg, key).setValue(value)
        dlg.material.setCurrentText("Nylon")
        assert dlg.bb.button(QDialogButtonBox.Ok).isEnabled()
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    labels = [a.text().replace("&", "").replace("…", "")
              for a in win.flat_actions(win.parts_category("Mechanical"))]
    assert labels.index("Hose Clamp") == labels.index("Hose Adapter") + 1

    win.a_hose_clamp.trigger()
    assert pump_until(lambda: bool(win.doc.groups)), "no hose clamp was added"
    assert len(win.doc.groups) == 1
    lo, hi = np.asarray(win.doc.groups[0].bbox(), dtype=float)
    s = hose_clamp.sizes(**wanted)
    assert lo[2] == pytest.approx(0.0, abs=1e-6)
    assert hi[2] - lo[2] == pytest.approx(s["width"], abs=1e-4)
    assert win.doc.undo() and not win.doc.groups, "one undo does not take the clamp away"

    saved = app_module.Settings()
    for key, value in wanted.items():
        got = getattr(saved, "hose_clamp_" + key)
        assert got == (value if isinstance(value, str) else pytest.approx(value))


@needs_engine
def test_the_clamp_slices_without_support(tmp_path):
    lib = cura_profiles.Library(RESOURCES)
    p = lib.printer("creality_ender3")
    v, m = p.default_variant(), p.default_material(p.default_variant())
    stacks = p.stacks(v, m, "standard", {"infill_sparse_density": 0.0, "support_enabled": False})
    out = tmp_path / "clamp.gcode"
    placed = clamp().to_mesh()
    slicer.slice_meshes(stacks, [(np.asarray(placed.vert_properties, dtype=float)[:, :3],
                                  np.asarray(placed.tri_verts), 0)], str(out))
    text = out.read_text(encoding="utf-8")
    assert ";TYPE:SUPPORT" not in text, "the clamp needs support it is not meant to have"
    assert text.count(";LAYER:") > 10, "barely anything was sliced"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
