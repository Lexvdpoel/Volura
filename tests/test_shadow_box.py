"""Shadow boxes: a layered scene in depth for the laser, stacked as a box.

`volura.shadow_box` turns a scene - hills, mountains, a forest of fir trees, a city
skyline, waves or a mix - into the plates of a shadow box: a back with a keyhole and a
slot for the cable of an LED strip, 3 to 8 scene plates that get lower and more detailed
towards the front, spacer frames between them and a front frame with the window, all from
the same sheet with the same outer rectangle and the same two alignment holes. The command
lays the plates out side by side on the cut layer, in one undo step.

Run with:  python -m pytest tests/test_shadow_box.py
"""
import os
import random
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import manifold3d as mf  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtWidgets import (QApplication, QDialog, QDialogButtonBox, QMenu)  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import shadow_box  # noqa: E402
from volura.sheet_dialogs import ShadowBoxDialog  # noqa: E402
from volura.vector2d import _point_in_poly, polygon_area  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])


@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()            # handle the deferred initial view now
    w.resize(900, 600)
    w.settings.shadowbox_w = 180.0
    w.settings.shadowbox_h = 130.0
    w.settings.shadowbox_layers = 5
    w.settings.shadowbox_scene = "hills"
    w.settings.shadowbox_seed = 1
    w.settings.shadowbox_t = 3.0
    w.settings.shadowbox_border = 12.0
    w.settings.shadowbox_spacers = 2
    w.settings.shadowbox_led = True
    w.settings.shadowbox_pins = True
    yield w
    w.doc.dirty = False
    w.close()


def clean(text):
    return text.replace("&", "").replace("…", "").replace("...", "").strip()


def menu_labels(win, title):
    for m in win.menuBar().findChildren(QMenu):
        if clean(m.title()) == title:
            return [clean(a.text()) for a in m.actions() if not a.isSeparator()]
    raise AssertionError(f"no menu {title}")


def bbox(loops):
    """The bounding box of a list of loops: (low, high)."""
    pts = np.vstack([np.asarray(L, dtype=float) for L in loops])
    return pts.min(axis=0), pts.max(axis=0)


def holes_of(plate):
    """The holes of a plate: the loops that run the other way round as its outline."""
    return [np.asarray(q, dtype=float) for q in plate["cut"] if polygon_area(q) <= 0.0]


def outer_of(plate):
    """The outer outline of a plate: its widest loop with a positive area."""
    out = [q for q in plate["cut"] if polygon_area(q) > 0.0]
    return max(out, key=lambda q: polygon_area(q))


def sky_of(plate):
    """The sky of a scene plate: its widest hole, the region above the silhouette."""
    return max(holes_of(plate), key=lambda q: abs(polygon_area(q)))


def sil_heights(plate, h):
    """The heights of the silhouette of a scene plate: the sky hole without its top edge."""
    sky = sky_of(plate)
    return sky[sky[:, 1] < h - 1e-9][:, 1]


def pins_of(plate):
    """The alignment holes of a plate: the small round ones."""
    return [q for q in holes_of(plate) if abs(polygon_area(q)) < 8.0]


def centres(loop):
    """The middle of a loop."""
    q = np.asarray(loop, dtype=float)
    return 0.5 * (q.min(axis=0) + q.max(axis=0))


def inside(plate, x, y):
    """Whether a point is wood: inside an odd number of the loops of the plate."""
    return sum(1 for q in plate["cut"] if _point_in_poly(q, (x, y))) % 2 == 1


def scene_plates(made):
    return [p for p in made["plates"] if p["name"] == "Scene plate"]


def default(**kw):
    """A shadow box of the defaults of the dialog, with `kw` over them."""
    return shadow_box.shadow_box(**kw)


# ------------------------------------------------------------------ the plates

def test_the_default_box_is_the_back_five_scene_plates_spacers_and_the_front():
    made = default()
    names = [p["name"] for p in made["plates"]]
    expected = ["Back plate"]
    for i in range(5):
        expected.append("Scene plate")
        if i < 4:
            expected += ["Spacer", "Spacer"]
    expected.append("Front frame")
    assert names == expected
    assert made["size"] == pytest.approx((180.0 + 24.0, 130.0 + 12.0))
    assert made["window"] == pytest.approx((180.0, 130.0))
    assert made["depth"] == pytest.approx(15 * 3.0)
    assert [p["size"] for p in made["plates"]] == [made["size"]] * 15
    for plate in made["plates"]:
        lo, hi = bbox([outer_of(plate)])
        assert lo == pytest.approx((0.0, 0.0)), "every plate starts at the origin"
        assert hi == pytest.approx(made["size"]), "and every plate is the same rectangle"
    assert made["stack"][0] is made["plates"][-1], "the stack reads front to back"


def test_the_spacers_and_the_front_are_the_outline_less_the_window():
    made = default()
    front = made["plates"][-1]
    spacers = [p for p in made["plates"] if p["name"] == "Spacer"]
    assert spacers and all(np.allclose(s["cut"][0], front["cut"][0]) for s in spacers)
    win_loop = front["cut"][0]
    w, h = made["window"]
    lo, hi = bbox([win_loop])
    assert lo == pytest.approx((0.0, 0.0)) and hi == pytest.approx(made["size"])
    # the window stands on the bottom edge and reaches the border in from its sides
    border = 12.0
    assert hi[0] - lo[0] == pytest.approx(w + 2.0 * border)
    assert float(win_loop[:, 0].min()) == pytest.approx(0.0)
    top = float(win_loop[:, 1].max())
    assert top == pytest.approx(h + border)
    sky_x = [float(x) for x in win_loop[:, 0]]
    assert min(x for x in sky_x if x > 1e-9) == pytest.approx(border)
    assert max(x for x in sky_x if x < made["size"][0] - 1e-9) == pytest.approx(
        made["size"][0] - border)


def test_every_plate_carries_the_same_two_alignment_holes():
    made = default()
    pins = [pins_of(p) for p in made["plates"]]
    assert all(len(p) == 2 for p in pins), "every plate has two holes"
    w, h = made["size"]
    for group in pins[1:]:
        for hole, first in zip(group, pins[0]):
            assert np.allclose(centres(hole), centres(first)), "the holes are not in the " \
                                                               "same place in every plate"
    for hole in pins[0]:
        lo, hi = bbox([hole])
        assert hi - lo == pytest.approx((3.0, 3.0)), "a hole of 3 mm"
        cx, cy = centres(hole)
        assert 0.0 < cx < 12.0 or w - 12.0 < cx < w, "the hole is in the border"
        assert 0.0 < cy < 12.0, "the hole stands at the bottom corners"
        for edge in (cx, w - cx, cy, h - cy):
            assert edge - 1.5 >= 1.5, "a hole keeps wood to the edge of the plate"
    made = default(pins=False)
    assert all(pins_of(p) == [] for p in made["plates"]), "no holes when they are off"


def test_the_back_carries_a_keyhole_and_a_slot_for_an_led_strip():
    made = default()
    back = made["plates"][0]
    holes = holes_of(back)
    big = sorted(holes, key=lambda q: abs(polygon_area(q)), reverse=True)
    slot, keyhole = big[0], big[1]
    lo, hi = bbox([keyhole])
    w, h = made["size"]
    assert centres(keyhole)[0] == pytest.approx(0.5 * w), "the keyhole is in the middle"
    assert hi[1] == pytest.approx(h - 15.0), "the slot ends 10 mm above the circle"
    assert lo[1] + 4.5 == pytest.approx(h - 25.0, abs=0.02), "25 mm below the top"
    lo, hi = bbox([slot])
    assert hi - lo == pytest.approx((24.0, 6.0)), "a slot of 24 by 6 mm"
    assert centres(slot)[0] == pytest.approx(0.5 * w), "the slot is in the middle"
    assert hi[1] == pytest.approx(13.0), "at the bottom of the back"
    made = default(back_led=False)
    back = made["plates"][0]
    assert len(holes_of(back)) == 3, "no slot when it is off: the keyhole and two pins"


# ------------------------------------------------------------------ the scenes

def test_every_scene_plate_is_one_piece_whatever_the_scene_and_seed():
    for scene in shadow_box.SCENES:
        for seed in range(1, 6):
            made = default(scene=scene, seed=seed)
            for plate in scene_plates(made):
                cs = mf.CrossSection([np.ascontiguousarray(q) for q in plate["cut"]],
                                     mf.FillRule.EvenOdd)
                big = [part for part in cs.decompose() if abs(part.area()) > 0.01]
                assert len(big) == 1, f"{scene} seed {seed} falls apart into {len(big)}"


def test_the_wood_under_a_silhouette_is_at_least_3_mm_high():
    for scene in shadow_box.SCENES:
        for seed in (1, 3):
            made = default(scene=scene, seed=seed)
            w, h = made["window"]
            border = 0.5 * (made["size"][0] - w)
            for plate in scene_plates(made):
                for x in np.linspace(border + 0.5, border + w - 0.5, 40):
                    for y in (0.5, 1.5, 2.9):
                        assert inside(plate, float(x), float(y)), \
                            f"{scene} seed {seed}: the sky reaches the bottom"


def test_no_cut_out_is_narrower_than_2_mm():
    for scene in shadow_box.SCENES:
        made = default(scene=scene, seed=2)
        for plate in scene_plates(made):
            cs = mf.CrossSection([np.ascontiguousarray(q) for q in plate["cut"]],
                                 mf.FillRule.EvenOdd)
            a0 = abs(cs.area())
            back = cs.offset(-1.0, mf.JoinType.Round, 2.0) \
                     .offset(1.0, mf.JoinType.Round, 2.0)
            assert abs(abs(back.area()) - a0) <= 0.01 * a0, \
                f"{scene}: a sliver narrower than 2 mm"


def test_the_scenes_go_down_towards_the_front():
    for scene in shadow_box.SCENES:
        made = default(scene=scene, seed=1)
        h = made["window"][1]
        means = [float(sil_heights(p, h).mean()) for p in scene_plates(made)]
        assert len(means) == 5
        for back, front in zip(means, means[1:]):
            assert front < back, f"{scene}: the scene does not go down: {means}"


def test_the_same_seed_gives_the_same_box_and_another_seed_a_different_one():
    a, b = default(scene="mixed", seed=3), default(scene="mixed", seed=3)
    assert [p["name"] for p in a["plates"]] == [p["name"] for p in b["plates"]]
    for pa, pb in zip(a["plates"], b["plates"]):
        assert len(pa["cut"]) == len(pb["cut"])
        for qa, qb in zip(pa["cut"], pb["cut"]):
            assert np.allclose(qa, qb), "the same seed does not give the same plates"
    c = default(scene="mixed", seed=4)
    different = any(not np.allclose(qa, qb)
                    for pa, pb in zip(a["plates"], c["plates"])
                    for qa, qb in zip(pa["cut"], pb["cut"]))
    assert different, "another seed gives the same plates"


def test_a_mixed_box_is_mountains_at_the_back_hills_in_the_middle_and_forest_in_front():
    assert shadow_box._scene_of("mixed", 0, 3) == "mountains"
    assert shadow_box._scene_of("mixed", 1, 3) == "hills"
    assert shadow_box._scene_of("mixed", 2, 3) == "forest"
    made = default(scene="mixed", layers=3, seed=1)
    hills = default(scene="hills", layers=3, seed=1)
    # the layers of the mix are their own scenes: not the silhouettes of a hills box
    for pm, ph in zip(scene_plates(made), scene_plates(hills)):
        assert not np.allclose(pm["cut"][1], ph["cut"][1])


def test_the_skyline_cuts_its_windows_out_of_the_tallest_buildings_only():
    for seed in (1, 2, 3):
        made = default(scene="skyline", seed=seed)
        w, h = made["window"]
        border = 0.5 * (made["size"][0] - w)
        any_windows = False
        for plate in scene_plates(made):
            sky = sky_of(plate)
            sil = sky[sky[:, 1] < h - 1e-9]
            sil = sil[np.argsort(sil[:, 0])]
            base = float(sil[:, 1].min())
            top = float(sil[:, 1].max())
            # the buildings: the runs of the silhouette above the ground line
            above = sil[:, 1] > base + 1.0
            runs, start = [], None
            for i, on in enumerate(above):
                if on and start is None:
                    start = i
                elif not on and start is not None:
                    runs.append((sil[start][0], sil[i - 1][0]))
                    start = None
            if start is not None:
                runs.append((sil[start][0], sil[-1][0]))
            wins = [q for q in holes_of(plate)
                    if abs(polygon_area(q) + 9.0) < 0.5]
            any_windows = any_windows or bool(wins)
            for win in wins:
                lo, hi = win.min(axis=0), win.max(axis=0)
                xc = 0.5 * (lo[0] + hi[0])
                # the window is in one building, with wood to its sides…
                own = [r for r in runs if r[0] - 1e-6 <= xc <= r[1] + 1e-6]
                assert own, f"seed {seed}: the window is between the buildings"
                x0, x1 = own[0]
                assert lo[0] >= x0 + 2.0 - 1e-6 and hi[0] <= x1 - 2.0 + 1e-6
                # …and to its roof and its ground
                roof = float(np.interp(np.linspace(lo[0], hi[0], 5), sil[:, 0],
                                       sil[:, 1]).min())
                assert roof >= hi[1] + 2.0 - 1e-6, f"seed {seed}: the roof is too low"
                assert lo[1] >= base + 2.0 - 1e-6, f"seed {seed}: the ground is too high"
                # …and the building is one of the tallest of the scene: the peaks reach
                # 30 % over the eaves, so half of the height of the scene is generous
                win_bld = float(np.interp(xc, sil[:, 0], sil[:, 1]))
                assert win_bld >= base + 0.45 * (top - base), \
                    f"seed {seed}: a window in a building that is not the tallest"
        assert any_windows, f"seed {seed}: the skyline has no windows"


# ------------------------------------------------------------------ the refusals

@pytest.mark.parametrize("kw, match", (
        ({"layers": 2}, "3 to 8"),
        ({"layers": 9}, "3 to 8"),
        ({"w": 50.0}, "between 60 and 600"),
        ({"h": 700.0}, "between 60 and 600"),
        ({"t": 0.5}, "between 1 and 6"),
        ({"t": 7.0}, "between 1 and 6"),
        ({"border": 5.0}, "between 6 and 40"),
        ({"border": 45.0}, "between 6 and 40"),
        ({"scene": "moon"}, "hills, mountains, forest"),
        ({"spacing": 4}, "0 to 3 spacers")))
def test_the_box_refuses_what_it_cannot_make(kw, match):
    with pytest.raises(ValueError, match=match):
        default(**kw)


# ------------------------------------------------------------------ the layout

def test_the_plates_are_laid_out_side_by_side():
    made = default(layers=3, spacing=1)
    laid = shadow_box.layout(made, gap=5.0)
    x = 0.0
    for plate in laid["plates"]:
        lo, hi = bbox(plate["cut"])
        assert lo[1] == pytest.approx(0.0), "the plates stand on the same line"
        assert lo[0] == pytest.approx(x), "the plates are side by side"
        x = float(hi[0]) + 5.0
    assert laid["size"][0] == pytest.approx(x - 5.0)
    assert laid["size"][1] == pytest.approx(made["size"][1])
    assert len(laid["cut"]) == sum(len(p["cut"]) for p in made["plates"])


def test_the_generators_give_a_polyline_across_the_window():
    for scene in ("hills", "mountains", "forest", "skyline", "waves"):
        rng = random.Random(7)
        sil = getattr(shadow_box, scene)(180.0, 90.0, 20.0, rng)
        assert sil.shape[1] == 2 and len(sil) >= 33
        assert sil[0][0] == pytest.approx(0.0) and sil[-1][0] == pytest.approx(180.0)
        assert sil[:, 1].min() >= 3.0 and sil[:, 1].max() <= 128.0, \
            f"{scene}: the silhouette leaves a sliver"
        again = getattr(shadow_box, scene)(180.0, 90.0, 20.0, random.Random(7))
        assert np.allclose(sil, again), "the generator is not deterministic"


# ------------------------------------------------------------------ in the window

def test_the_shadow_box_follows_the_periscope_in_the_laser_menu(win):
    labels = menu_labels(win, "Laser and Mill")
    assert labels.index("Pinhole Camera") == labels.index("Picture Frame") + 1
    assert labels.index("Periscope") == labels.index("Pinhole Camera") + 1
    assert labels.index("Shadow Box") == labels.index("Periscope") + 1
    assert labels.index("Christmas Ornament") == labels.index("Shadow Box") + 1


def accept_with(**kw):
    """Patch `exec` so the dialog is filled with `kw` and accepted: a number to the spin
    boxes and the spinners, True/False to the check boxes and a string to the combo."""
    def fill(dlg):
        for key, value in kw.items():
            dial = getattr(dlg, key)
            if isinstance(value, bool):
                dial.setChecked(value)
            elif isinstance(value, str):
                dial.setCurrentIndex(max(0, dial.findData(value)))
            else:
                dial.setValue(value)
        return QDialog.Accepted
    return fill


def test_the_command_lays_the_plates_out_in_one_undo_step(win, monkeypatch):
    monkeypatch.setattr(app_module.QDialog, "exec", accept_with(scene="waves", layers=6,
                                                                spacers=1))
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    b = win.doc.sheet.bounds()
    dx = float(b[2]) + max(0.0, float(win.doc.sheet.sheet_gap or 0.0)) if b is not None else 0.0
    dy = float(b[1]) if b is not None else 0.0
    added = win.shadow_box_dialog()
    cut = win.doc.sheet.default_layer("cut")
    assert added and len(win.doc.undo_stack) == steps + 1
    assert len(win.doc.sheet.paths) == len(before) + len(added)
    assert all(p.layer == cut for p in added)
    assert all(p in win.sheet_view.selected_paths() for p in added)
    made = shadow_box.shadow_box(w=180.0, h=130.0, layers=6, scene="waves", seed=1, t=3.0,
                                 border=12.0, spacing=1, back_led=True, pins=True)
    laid = shadow_box.layout(made, gap=shadow_box.GAP)
    boxes = [(np.array([p["offset"][0] + dx, dy]),
              np.array([p["offset"][0] + p["size"][0] + dx, p["size"][1] + dy]))
             for p in laid["plates"]]
    groups = [[] for _ in boxes]
    for p in added:
        lo, hi = bbox([p.pts])
        for i, (blo, bhi) in enumerate(boxes):
            if lo[0] >= blo[0] - 1e-6 and hi[0] <= bhi[0] + 1e-6:
                groups[i].append(p)
                break
        else:
            pytest.fail("a plate lies outside the layout")
    assert all(groups), "every plate is there"
    for (_a0, a1), (b0, _b1) in zip(boxes, boxes[1:]):
        assert float(a1[0]) < float(b0[0]), "two plates overlap"
    assert len(added) == len(laid["cut"])
    assert "13 plates" in win.hint.text()
    win.doc.undo()
    assert win.doc.sheet.paths == before, "the plates are not one undo step"


def test_the_command_takes_the_free_place_next_to_the_drawing(win, monkeypatch):
    sheet = win.doc.sheet
    sheet.add_path([[0.0, 0.0], [40.0, 0.0], [40.0, 30.0], [0.0, 30.0]], closed=True,
                   layer=sheet.default_layer("cut"))
    monkeypatch.setattr(app_module.QDialog, "exec", accept_with())
    added = win.shadow_box_dialog()
    pts = np.vstack([np.asarray(p.pts, dtype=float) for p in added])
    assert float(pts[:, 0].min()) == pytest.approx(40.0 + sheet.sheet_gap)


def test_the_dialog_counts_the_plates_and_the_depth(win):
    dlg = ShadowBoxDialog(win)
    assert dlg.info.text().startswith("15 plates, 45 mm deep")
    assert dlg.bb.button(QDialogButtonBox.Ok).isEnabled()
    dlg.layers.setValue(8)
    assert dlg.info.text().startswith("24 plates, 72 mm deep")
    dlg.spacers.setValue(0)
    assert dlg.info.text().startswith("10 plates, 30 mm deep")
    dlg.scene.setCurrentIndex(max(0, dlg.scene.findData("skyline")))
    assert dlg.info.text().startswith("10 plates,")
    dlg.led.setChecked(False)
    assert dlg.info.text().startswith("10 plates,")
    dlg.width.setValue(500.0)
    assert dlg.info.text().startswith("10 plates,")
    assert dlg.bb.button(QDialogButtonBox.Ok).isEnabled()


def test_the_dialog_starts_at_the_last_values_and_remembers_the_new_ones(win, monkeypatch):
    seen = {}

    def fill(dlg):
        seen["title"] = dlg.windowTitle()
        seen["start"] = (dlg.width.value(), dlg.height.value(), dlg.layers.value(),
                         dlg.scene.currentData(), dlg.seed.value(), dlg.thick.value(),
                         dlg.border.value(), dlg.spacers.value(), dlg.led.isChecked(),
                         dlg.pins.isChecked())
        dlg.width.setValue(240.0)
        dlg.height.setValue(160.0)
        dlg.layers.setValue(4)
        dlg.scene.setCurrentIndex(max(0, dlg.scene.findData("forest")))
        dlg.seed.setValue(42)
        dlg.thick.setValue(6.0)
        dlg.border.setValue(20.0)
        dlg.spacers.setValue(1)
        dlg.led.setChecked(False)
        dlg.pins.setChecked(False)
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.settings.shadowbox_w = 200.0
    win.settings.shadowbox_h = 140.0
    win.settings.shadowbox_layers = 6
    win.settings.shadowbox_scene = "waves"
    win.settings.shadowbox_seed = 7
    win.settings.shadowbox_t = 4.0
    win.settings.shadowbox_border = 15.0
    win.settings.shadowbox_spacers = 3
    win.settings.shadowbox_led = True
    win.settings.shadowbox_pins = True
    win.shadow_box_dialog()
    assert seen["title"] == "Shadow Box"
    assert seen["start"] == (pytest.approx(200.0), pytest.approx(140.0), 6, "waves", 7,
                             pytest.approx(4.0), pytest.approx(15.0), 3, True, True)
    assert win.settings.shadowbox_w == pytest.approx(240.0)
    assert win.settings.shadowbox_scene == "forest"
    assert win.settings.shadowbox_seed == 42
    assert win.settings.shadowbox_spacers == 1
    assert win.settings.shadowbox_led is False
    assert win.settings.shadowbox_pins is False
    s = app_module.Settings()
    assert s.shadowbox_t == pytest.approx(6.0)
    assert s.shadowbox_border == pytest.approx(20.0)
    dlg = ShadowBoxDialog(win)
    assert dlg.scene.currentData() == "forest", "the scene comes back on the next dialog"
    assert dlg.seed.value() == 42
    assert dlg.layers.value() == 4
    assert not dlg.led.isChecked()