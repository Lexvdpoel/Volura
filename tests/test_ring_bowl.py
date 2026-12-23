"""Stacked-ring bowls: a bowl profile as rings of one sheet thickness.

`volura.ring_bowl` cuts the outer profile of a bowl - a preset or points of your own -
into rings of one sheet thickness: every ring contains the bowl wall over its whole height
plus the sanding allowance, so the glued stack sanded smooth reaches the profile, the
bottom layers are solid discs, every ring gets its number and a registration tick
engraved, and the smaller rings nest inside the cut-outs of the larger ones. These tests
measure the rings of the default bowl, the containment of the profile, the glue overlap,
the nesting and its saving, the faceted rings, the presets and the errors, and the command
end to end: the dialog, the rings on the worksheet in one undo step and the settings that
come back.

Run with:  python -m pytest tests/test_ring_bowl.py
"""
import math
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtGui import QImage  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QDialogButtonBox, QMenu  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import ring_bowl  # noqa: E402
from volura.sheet_dialogs import RingBowlDialog  # noqa: E402
from volura.vector2d import polygon_area  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])


@pytest.fixture()
def win(monkeypatch, tmp_path):
    """A window that logs into the folder of the test, with the settings of this command."""
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()            # handle the deferred initial view now
    w.resize(900, 600)
    w.settings.ringbowl_shape = "bowl"
    w.settings.ringbowl_diameter = 180.0
    w.settings.ringbowl_height = 80.0
    w.settings.ringbowl_t = 6.0
    w.settings.ringbowl_wall = 8.0
    w.settings.ringbowl_sand = 1.0
    w.settings.ringbowl_base = 1
    w.settings.ringbowl_faceted = False
    w.settings.ringbowl_sides = 12
    w.settings.ringbowl_nest = True
    w.settings.ringbowl_gap = 3.0
    w.settings.ringbowl_label = True
    w.settings.ringbowl_family = ""
    yield w
    w.doc.dirty = False
    w.close()


def bowl_radius(z, R=90.0, H=80.0, wall=8.0):
    """The outer radius of the default bowl preset at height z, and its inner one."""
    outer = R - 0.6 * R * math.sqrt(max(0.0, 1.0 - (z / H) ** 2))
    return outer, outer - wall


def fake_letters(text, height):
    """A `letters` callable that gives a small rectangle for every text."""
    return [np.array([[-1.0, -1.5], [1.0, -1.5], [1.0, 1.5], [-1.0, 1.5]])]


def circle_distance(r, s, d):
    """The distance between two circles of radii r and s whose centres are d apart."""
    if d >= r + s:
        return d - r - s
    if d + s <= r:
        return r - s - d
    if d + r <= s:
        return s - r - d
    return 0.0


def ring_distance(a, b):
    """The distance between the bands of wall of two rings: the smallest of the four
    circle pairs of their boundaries."""
    d = math.hypot(a["at"][0] - b["at"][0], a["at"][1] - b["at"][1])
    return min(circle_distance(x, y, d)
               for x in (a["inner"] or 0.0, a["outer"])
               for y in (b["inner"] or 0.0, b["outer"]))


def inradius(loop):
    """The inradius of a polygon: the distance from its centre to its closest edge."""
    q = np.asarray(loop, dtype=float)
    n = len(q)
    return min(abs(float(q[k, 0]) * float(q[(k + 1) % n, 1])
                   - float(q[k, 1]) * float(q[(k + 1) % n, 0]))
               / float(np.linalg.norm(q[k] - q[(k + 1) % n])) for k in range(n))


def layout_area(made):
    """The sheet area a layout takes: the bounding box of its cut loops."""
    pts = np.vstack([np.asarray(loop, dtype=float) for loop in made["cut"]])
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    return float((x1 - x0) * (y1 - y0))


def clean(text):
    return text.replace("&", "").replace("…", "").replace("...", "").strip()


def menu_labels(win, title):
    for m in win.menuBar().findChildren(QMenu):
        if clean(m.title()) == title:
            return [clean(a.text()) for a in m.actions() if not a.isSeparator()]
    raise AssertionError(f"no menu {title}")


# ------------------------------------------------------------------ the rings

def test_the_default_bowl_is_cut_into_fourteen_rings_with_a_solid_bottom():
    made = ring_bowl.ring_bowl()
    assert len(made["rings"]) == 14, "ceil(80 / 6) layers of 6 mm"
    assert made["rings"][0]["inner"] is None, "the bottom layer is a solid disc"
    for ring in made["rings"][1:]:
        assert ring["inner"] is not None
        assert ring["outer"] > ring["inner"] >= 0.0
        assert ring["outer"] - ring["inner"] >= 3.0, "at least 3 mm of wood left"


def test_every_ring_contains_the_bowl_wall_over_its_whole_height():
    made = ring_bowl.ring_bowl()
    for ring in made["rings"]:
        za, zb = ring["span"]
        for z in np.linspace(za, zb, 5):
            outer, inner = bowl_radius(float(z))
            assert ring["outer"] >= outer + 1.0 - 1e-6, f"layer {ring['layer']} is too small"
            if ring["inner"] is not None:
                assert ring["inner"] <= inner - 1.0 + 1e-6, \
                    f"layer {ring['layer']} eats into the wall"


def test_neighbouring_rings_overlap_enough_to_glue():
    made = ring_bowl.ring_bowl()
    for a, b in zip(made["rings"], made["rings"][1:]):
        overlap = min(a["outer"], b["outer"]) - max(a["inner"] or 0.0, b["inner"] or 0.0)
        assert overlap >= 3.0, "two neighbouring rings barely touch"


def test_the_nested_rings_keep_their_gap_and_save_material():
    made = ring_bowl.ring_bowl(letters=fake_letters)
    flat = ring_bowl.ring_bowl(nest=False, letters=fake_letters)
    assert made["saved"] > 0.0, "the default bowl saves nothing by nesting"
    assert layout_area(made) < layout_area(flat)
    rings = made["rings"]
    for i in range(len(rings)):
        for j in range(i + 1, len(rings)):
            assert ring_distance(rings[i], rings[j]) >= 3.0 - 1e-6, \
                f"rings {i + 1} and {j + 1} stand closer than the gap"


def test_a_faceted_bowl_is_cut_into_twelve_sided_rings():
    made = ring_bowl.ring_bowl(sides=12)
    for ring in made["rings"]:
        assert len(ring["loops"]) in (1, 2)
        for loop in ring["loops"]:
            assert len(loop) == 12, "every ring is a pair of 12-gons"
        assert abs(inradius(ring["loops"][0]) - ring["outer"]) < 0.01, \
            "the inradius of the polygon is the radius of the circle it replaces"
        if ring["inner"] is not None:
            assert abs(inradius(ring["loops"][1]) - ring["inner"]) < 0.01


# ------------------------------------------------------------------ the profiles

def test_every_shape_preset_and_your_own_points_work():
    for shape in ("bowl", "dish", "vase", "cylinder", "cone"):
        made = ring_bowl.ring_bowl(shape=shape)
        assert made["rings"], shape
        for ring in made["rings"]:
            assert ring["outer"] > 0.0
            assert ring["inner"] is None or ring["outer"] > ring["inner"]
    dish = ring_bowl.ring_bowl(shape="dish")
    assert dish["rings"][-1]["span"][1] == pytest.approx(27.0), "a dish is 0.3 R high"
    made = ring_bowl.ring_bowl(points=[(20.0, 0.0), (45.0, 30.0), (30.0, 70.0)])
    assert len(made["rings"]) == 12, "ceil(70 / 6) layers of 6 mm"


def test_points_that_do_not_go_up_are_an_error():
    with pytest.raises(ValueError, match="go up in z"):
        ring_bowl.ring_bowl(points=[(20.0, 50.0), (30.0, 10.0)])
    with pytest.raises(ValueError, match="at least two points"):
        ring_bowl.ring_bowl(points=[(20.0, 0.0)])
    with pytest.raises(ValueError, match="radius, height"):
        ring_bowl.ring_bowl(points="round")


def test_the_ranges_of_the_bowl_are_checked():
    with pytest.raises(ValueError, match="diameter must be between 40 and 600"):
        ring_bowl.ring_bowl(diameter=30.0)
    with pytest.raises(ValueError, match="wall thickness must be between 3 and 50"):
        ring_bowl.ring_bowl(wall=2.0)
    with pytest.raises(ValueError, match="sheet thickness must be between 2 and 25"):
        ring_bowl.ring_bowl(t=30.0)
    with pytest.raises(ValueError, match="6 to 24 sides"):
        ring_bowl.ring_bowl(sides=4)
    with pytest.raises(ValueError, match="no shape"):
        ring_bowl.ring_bowl(shape="sphere")
    with pytest.raises(ValueError, match="too thick"):
        ring_bowl.ring_bowl(diameter=40.0, wall=50.0)
    with pytest.raises(ValueError, match="whole bowl"):
        ring_bowl.ring_bowl(base=20)


def test_the_base_can_be_left_out_and_the_sand_can_be_zero():
    made = ring_bowl.ring_bowl(base=0)
    assert made["rings"][0]["inner"] is not None, "without base layers even the first ring"
    made = ring_bowl.ring_bowl(sand=0.0)
    for ring in made["rings"]:
        if ring["inner"] is not None:
            assert ring["outer"] - ring["inner"] >= 3.0


# ------------------------------------------------------------------ the numbers and the ticks

def test_every_ring_gets_its_number_and_a_registration_tick():
    made = ring_bowl.ring_bowl(letters=fake_letters)
    n = len(made["rings"])
    assert len(made["engrave"]) == 2 * n, "one rectangle and one tick per ring"
    ticks = [q for q in made["engrave"] if abs(abs(polygon_area(q)) - 2.4) < 1e-9]
    assert len(ticks) == n, "every ring has its 4 mm tick"
    for loop in made["engrave"]:
        pts = np.asarray(loop, dtype=float)
        assert any(np.all(np.hypot(pts[:, 0] - ring["at"][0],
                                   pts[:, 1] - ring["at"][1]) <= ring["outer"] + 0.5)
                   for ring in made["rings"]), "an engraving hangs over the edge"


def test_the_numbers_can_be_left_out():
    made = ring_bowl.ring_bowl(label=False)
    assert len(made["engrave"]) == len(made["rings"]), "the ticks only"


# ------------------------------------------------------------------ in the window

def test_the_ring_bowl_follows_the_slice_model_in_the_laser_menu(win):
    labels = menu_labels(win, "Laser and Mill")
    assert labels.index("Ring Bowl") == labels.index("Slice Model into Layers") + 1


def test_the_command_lays_the_rings_out_in_one_undo_step(win, monkeypatch):
    seen = {}

    def fill(dlg):
        seen["title"] = dlg.windowTitle()
        seen["start"] = (dlg.diameter.value(), dlg.sheet.value(), dlg.wall.value())
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    sheet = win.doc.sheet
    before = list(sheet.paths)
    steps = len(win.doc.undo_stack)
    added = win.ring_bowl_dialog()
    assert seen["title"] == "Ring Bowl"
    assert seen["start"] == (180.0, 6.0, 8.0)
    assert added, "the command added nothing"
    assert len(win.doc.undo_stack) == steps + 1, "the rings are not one undo step"
    cut = sheet.default_layer("cut")
    engrave = sheet.default_layer("engrave")
    frames = [p for p in added if p.layer == cut and polygon_area(p.pts) > 0]
    holes = [p for p in added if p.layer == cut and polygon_area(p.pts) < 0]
    assert len(frames) == 14, "the fourteen rings are not laid out"
    assert len(holes) == 13, "every ring but the bottom has its hole"
    numbers = [p for p in added if p.layer == engrave]
    assert len(numbers) >= 28, "the numbers and the ticks are not on the engrave layer"
    assert all(p in win.sheet_view.selected_paths() for p in added), "nothing is selected"
    assert "14 rings" in win.hint.text()
    win.doc.undo()
    assert win.doc.sheet.paths == before, "one undo step does not undo all"


def test_the_settings_come_back_on_the_next_dialog(win, monkeypatch):
    def fill(dlg):
        dlg.shape.setCurrentIndex(dlg.shape.findData("vase"))
        dlg.diameter.setValue(240.0)
        dlg.height.setValue(120.0)
        dlg.sheet.setValue(4.0)
        dlg.wall.setValue(10.0)
        dlg.sand.setValue(2.0)
        dlg.base.setValue(2)
        dlg.faceted.setChecked(True)
        dlg.sides.setValue(8)
        dlg.nest.setChecked(False)
        dlg.gap.setValue(5.0)
        dlg.numbers.setChecked(False)
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.ring_bowl_dialog()
    s = app_module.Settings()
    assert s.ringbowl_shape == "vase"
    assert s.ringbowl_diameter == 240.0
    assert s.ringbowl_height == 120.0
    assert s.ringbowl_t == 4.0
    assert s.ringbowl_wall == 10.0
    assert s.ringbowl_sand == 2.0
    assert s.ringbowl_base == 2
    assert s.ringbowl_faceted is True
    assert s.ringbowl_sides == 8
    assert s.ringbowl_nest is False
    assert s.ringbowl_gap == 5.0
    assert s.ringbowl_label is False

    again = {}

    def look(dlg):
        again["shape"] = dlg.shape.currentData()
        again["diameter"] = dlg.diameter.value()
        again["height"] = dlg.height.value()
        again["t"] = dlg.sheet.value()
        again["wall"] = dlg.wall.value()
        again["sand"] = dlg.sand.value()
        again["base"] = dlg.base.value()
        again["faceted"] = dlg.faceted.isChecked()
        again["sides"] = dlg.sides.value()
        again["nest"] = dlg.nest.isChecked()
        again["gap"] = dlg.gap.value()
        again["numbers"] = dlg.numbers.isChecked()
        return QDialog.Rejected

    monkeypatch.setattr(app_module.QDialog, "exec", look)
    assert win.ring_bowl_dialog() is None
    assert again == {"shape": "vase", "diameter": 240.0, "height": 120.0, "t": 4.0,
                     "wall": 10.0, "sand": 2.0, "base": 2, "faceted": True, "sides": 8,
                     "nest": False, "gap": 5.0, "numbers": False}, again


def test_the_dialog_counts_the_rings_and_the_saving(win):
    dlg = RingBowlDialog(win)
    assert dlg.note.text().startswith("14 rings, ")
    assert dlg.note.text().endswith("% material saved")
    assert dlg.buttons.button(QDialogButtonBox.Ok).isEnabled()


def test_the_dialog_says_what_is_wrong(win):
    dlg = RingBowlDialog(win)
    dlg.wall.setValue(50.0)                  # far too thick for a foot of 36 mm
    assert dlg.note.text() == ("The wall is too thick for this bowl: the foot would keep "
                               "no hole.")
    assert not dlg.buttons.button(QDialogButtonBox.Ok).isEnabled()


def test_a_bowl_that_cannot_be_cut_says_so_in_the_status_bar(win):
    assert win.make_ring_bowl_sheet({"shape": "bowl", "diameter": 30.0}) is None
    assert win.hint.text() == "The diameter must be between 40 and 600 mm."


def test_the_preview_draws_the_bowl_and_its_rings(win):
    dlg = RingBowlDialog(win)
    dlg.show()
    QCoreApplication.processEvents()
    img = dlg.preview.grab().toImage().convertToFormat(QImage.Format_ARGB32)
    a = np.frombuffer(img.bits(), dtype=np.uint8).reshape(img.height(), img.width(), 4)
    assert int(np.count_nonzero(a[:, :, :3].min(axis=2) < 200)) > 500, "the preview drew none"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))