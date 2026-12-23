"""Lanterns for the laser: a box of patterned walls that throws light, from one sheet.

`volura.lantern` turns a width, a height and a pattern into a lantern for a tealight or an
LED candle: the square one is the finger-jointed box of `boxgen` with its lid turned into a
top frame and a holder ring on the bottom, the hexagonal one is the strip of `polygon_box`
that bends on living hinges with the pattern on the flat part of every panel. These tests
measure the panels and the flat parts: the holes inside the face of every wall, the pattern
of all six kinds on all six panels of the strip, the top hole and the holder ring, the 3D
model without overlaps, what is refused, and the command end to end: the dialog, the parts
on the cut layer in one undo step and the settings that come back.

Run with:  python -m pytest tests/test_lantern.py
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import manifold3d as mf  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication, QLocale  # noqa: E402
from PySide6.QtGui import QImage  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QMenu, QSpinBox  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import boxgen, errors, lantern, polygon_box  # noqa: E402
from volura.sheet_dialogs import LanternDialog  # noqa: E402
from volura.vector2d import polygon_area  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

W, H, T = 80.0, 120.0, 3.0
MARGIN = 10.0
TEALIGHT = 39.0


def made(**kw):
    """A lantern of the test sizes, with what the test asks for."""
    kw.setdefault("w", W)
    kw.setdefault("h", H)
    kw.setdefault("t", T)
    return lantern.lantern(**kw)


def fake_letters(word, height):
    """The word as one rectangle with a rectangular hole: an O whose counter the stencil
    must keep attached to the wall with bridges."""
    return [np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 14.0], [0.0, 14.0]], dtype=float),
            np.array([[3.0, 4.0], [7.0, 4.0], [7.0, 10.0], [3.0, 10.0]], dtype=float)]


def inside(loop, q):
    """Whether the point `q` lies in the area enclosed by the closed loop `loop`."""
    p = np.asarray(loop, dtype=float)
    x, y = float(q[0]), float(q[1])
    hit = False
    for a, b in zip(p, np.roll(p, -1, axis=0)):
        if (float(a[1]) > y) != (float(b[1]) > y):
            x0 = float(a[0]) + (y - float(a[1])) * (float(b[0]) - float(a[0])) \
                / (float(b[1]) - float(a[1]))
            if x < x0:
                hit = not hit
    return hit


def edge_distance(loop, q):
    """The distance from the point `q` to the nearest edge of the closed loop `loop`."""
    p = np.asarray(loop, dtype=float)
    a = p
    b = np.roll(p, -1, axis=0)
    ab = b - a
    run = np.einsum("ij,ij->i", ab, ab)
    run = np.where(run <= 1e-18, 1.0, run)
    t = np.clip(np.einsum("ij,ij->i", np.asarray(q, dtype=float) - a, ab) / run, 0.0, 1.0)
    proj = a + t[:, None] * ab
    return float(np.min(np.hypot(proj[:, 0] - float(q[0]), proj[:, 1] - float(q[1]))))


def regions(margin=MARGIN, h=H):
    """The flat part of every panel of the hexagonal strip, shrunk by the margin: the room
    the pattern may stand in, as `lantern._hexagonal` measures it."""
    pitch = polygon_box.panel_pitch(6, W, T)
    flat = polygon_box.wall_side(6, W, T) - 2.0 * polygon_box.corner_cut(6, W, T)
    return [(k * pitch + margin, k * pitch + flat - margin) for k in range(6)]


# ------------------------------------------------------------------ the square lantern

def test_the_square_lantern_is_a_box_with_a_top_frame_and_a_ring():
    panels = made()["panels"]
    box = boxgen.box_panels(W, W, H, T, inner=False, lid="closed")
    assert [p.name for p in panels] == [p.name for p in box] + [lantern.HOLDER_LABEL]
    for panel, want in zip(panels[:6], box):
        assert np.allclose(panel.points, want.points), f"{panel.name} is not the box panel"


def test_the_bottom_stays_whole_and_the_walls_carry_the_pattern():
    panels = made()["panels"]
    assert not getattr(panels[0], "holes", ()), "the bottom has holes: a recess is not possible"
    for wall in panels[1:5]:
        assert wall.holes, "a wall has no holes"
    assert not getattr(panels[5], "holes", ()) or len(panels[5].holes) == 1
    assert panels[-1].name == lantern.HOLDER_LABEL


@pytest.mark.parametrize("pattern", lantern.PATTERNS)
def test_the_holes_stay_inside_the_face_shrunk_by_the_margin(pattern):
    made_ = made(pattern=pattern, word="O", letters=fake_letters)
    for wall in made_["panels"][1:5]:
        outline = np.asarray(wall.points, dtype=float)
        assert wall.holes, f"the {pattern} pattern leaves a wall whole"
        for hole in wall.holes:
            for q in np.asarray(hole, dtype=float):
                assert inside(outline, q), "a hole lies outside the wall"
                # the Voronoi cells run a hundredth of a millimetre over the line now and
                # then; a hair of that is nothing, a hole against the edge is
                assert edge_distance(outline, q) >= MARGIN - 0.05, \
                    "a hole comes too close to the edge of the wall"


@pytest.mark.parametrize("pattern", lantern.PATTERNS)
def test_every_pattern_puts_holes_on_every_wall(pattern):
    made_ = made(pattern=pattern, word="O", letters=fake_letters)
    for wall in made_["panels"][1:5]:
        assert wall.holes, f"the {pattern} pattern leaves a wall whole"
    assert 0.05 <= made_["open_area"] <= 0.8


def test_voronoi_is_the_same_for_the_same_seed_and_another_for_another():
    a = made(pattern="voronoi", seed=7)
    b = made(pattern="voronoi", seed=7)
    c = made(pattern="voronoi", seed=8)
    assert len(a["cut"]) == len(b["cut"])
    for p, q in zip(a["cut"], b["cut"]):
        assert np.allclose(p, q), "the same seed gives another pattern"
    same = len(a["cut"]) == len(c["cut"]) and all(np.allclose(p, q)
                                                  for p, q in zip(a["cut"], c["cut"]))
    assert not same, "another seed gives the same pattern"


def test_the_word_keeps_the_counters_of_the_letters_attached():
    """The stencil bridges every island: no hole loop lies inside another one, so the
    middle of the O stays attached to the wall and nothing falls out but the cut-outs."""
    made_ = made(pattern="word", word="O", letters=fake_letters)
    for wall in made_["panels"][1:5]:
        holes = [np.asarray(q, dtype=float) for q in wall.holes]
        assert holes, "the word leaves a wall whole"
        for i, a in enumerate(holes):
            for j, b in enumerate(holes):
                if i != j:
                    assert not inside(b, a[0]), "a hole lies in another hole: it falls out"


def test_the_top_frame_has_its_hole_for_the_heat():
    top_hole = 0.6
    top = made(top_hole=top_hole)["panels"][5]
    assert len(top.holes) == 1, "the top frame has no hole or more than one"
    hole = np.asarray(top.holes[0], dtype=float)
    lo, hi = hole.min(axis=0), hole.max(axis=0)
    assert (hi - lo) == pytest.approx(top_hole * (W - 2.0 * T), abs=0.5)


def test_the_holder_ring_holds_the_tealight_with_a_millimetre_of_play():
    ring = made(tealight_d=TEALIGHT)["panels"][-1]
    assert len(ring.holes) == 1
    hole = np.asarray(ring.holes[0], dtype=float)
    lo, hi = hole.min(axis=0), hole.max(axis=0)
    assert (hi - lo) == pytest.approx(TEALIGHT + lantern.HOLDER_FIT, abs=0.1)


def test_without_a_tealight_there_is_no_ring():
    panels = made(tealight_d=0.0)["panels"]
    assert len(panels) == 6
    assert all(p.name != lantern.HOLDER_LABEL for p in panels)


def test_the_ring_lies_on_the_bottom_in_3d():
    for sides in (4, 6):
        panels = made(sides=sides)["panels"]
        mans = boxgen.panels_to_manifolds(panels)
        bottom = np.asarray(mans[0].bounding_box(), dtype=float).reshape(2, 3)
        ring = np.asarray(mans[-1].bounding_box(), dtype=float).reshape(2, 3)
        assert bottom[0][2] == pytest.approx(0.0) and bottom[1][2] == pytest.approx(T)
        assert ring[0][2] == pytest.approx(T), "the ring does not lie on the bottom"
        assert ring[1][2] == pytest.approx(2.0 * T)


@pytest.mark.parametrize("sides", (4, 6))
def test_no_two_panels_of_the_lantern_overlap(sides):
    panels = made(sides=sides)["panels"]
    mans = boxgen.panels_to_manifolds(panels)
    for a in range(len(mans)):
        for b in range(a + 1, len(mans)):
            hit = mf.Manifold.batch_boolean([mans[a], mans[b]], mf.OpType.Intersect)
            assert hit.volume() < 1.0, f"{panels[a].name} and {panels[b].name} overlap"


# ------------------------------------------------------------------ the hexagonal lantern

def test_the_hexagonal_lantern_is_a_strip_with_plates_and_a_top_ring():
    made_ = made(sides=6)
    assert [p.name for p in made_["panels"]] == \
        [boxgen.PANEL_LABELS["bottom"], boxgen.PANEL_LABELS["lid"], lantern.HOLDER_LABEL]
    assert made_["slits"], "the strip has no hinges"
    length = 6 * polygon_box.panel_pitch(6, W, T) + polygon_box.GLUE_OVERLAP
    strip = np.asarray(made_["cut"][0], dtype=float)
    assert strip[:, 0].max() == pytest.approx(length), "the strip is not the length of the box"
    assert strip[:, 1].max() == pytest.approx(H + T), "the strip is not as high as the wall"
    assert made_["parts"] == 4, "the strip, the plate, the top ring and the holder"


def test_the_hexagonal_lantern_uses_the_parts_of_the_polygon_box():
    made_ = made(sides=6)
    strip = polygon_box.strip(6, W, H, T)
    want = [np.asarray(q, dtype=float)
            for q in polygon_box.bottom(6, W, T, tab_w=strip["tab_w"])]
    n = len(made_["cut"])
    start = n - 11                       # the strip and its holes come first
    plate = [np.asarray(q, dtype=float) for q in made_["cut"][start:start + 7]]
    lo_a = np.vstack(plate).min(axis=0)
    lo_b = np.vstack(want).min(axis=0)
    for a, b in zip(plate, want):
        assert np.allclose(a - lo_a, b - lo_b, atol=1e-6), "the plate is not the plate"
    top = made_["panels"][1]
    assert np.allclose(np.asarray(top.points, dtype=float),
                       polygon_box.plate_outline(6, W, T)), "the top is not the lid outline"
    hole = np.asarray(top.holes[0], dtype=float)
    assert np.allclose(np.hypot(*(hole.T)),
                       np.hypot(*(polygon_box.polygon_points(6, 0.5 * 0.6 * W).T))), \
        "the top ring has no hexagonal hole of the right size"


@pytest.mark.parametrize("pattern", lantern.PATTERNS)
def test_every_pattern_cuts_holes_in_all_six_panels(pattern):
    """The bug the hexagonal lantern had to lose: the pattern was computed and then thrown
    away, so the strip came off the laser whole. Every pattern now cuts holes in the flat
    part of every panel, between the hinge zones and shrunk by the margin."""
    made_ = made(sides=6, pattern=pattern, word="O", letters=fake_letters)
    rooms = regions()
    room, holes = made_["wall_preview"]           # panel one, unplaced
    x0, x1 = rooms[0]
    assert holes, "the first panel has no holes"
    for hole in holes:
        p = np.asarray(hole, dtype=float)
        assert p[:, 0].min() >= x0 - 1e-6 and p[:, 0].max() <= x1 + 1e-6, \
            "a hole stands outside the flat part of the panel"
        assert p[:, 1].min() >= MARGIN - 1e-6 and p[:, 1].max() <= H - MARGIN + 1e-6
    strip = np.asarray(made_["cut"][0], dtype=float)
    length = float(strip[:, 0].max())
    rise = float(strip[:, 1].max()) - H           # the tabs of the strip lift the layout
    holes = [np.asarray(q, dtype=float) for q in made_["cut"][1:]
             if float(np.asarray(q, dtype=float)[:, 0].max()) < length - 1e-9]
    assert len(holes) >= 6, "the strip has fewer holes than it has panels"
    pitch = polygon_box.panel_pitch(6, W, T)
    for hole in holes:
        x = 0.5 * (float(hole[:, 0].min()) + float(hole[:, 0].max()))
        k = min(max(int(x // pitch), 0), 5)
        x0, x1 = rooms[k]
        assert hole[:, 0].min() >= x0 - 1e-6 and hole[:, 0].max() <= x1 + 1e-6, \
            f"a hole stands outside the flat part of panel {k}"
        y = hole[:, 1] - rise
        assert y.min() >= MARGIN - 1e-6 and y.max() <= H - MARGIN + 1e-6, \
            "a hole stands in the margin of the wall"
    assert 0.03 <= made_["open_area"] <= 0.8


def test_the_hexagonal_lantern_is_deterministic_per_seed():
    a = made(sides=6, pattern="voronoi", seed=3)
    b = made(sides=6, pattern="voronoi", seed=3)
    c = made(sides=6, pattern="voronoi", seed=4)
    assert len(a["cut"]) == len(b["cut"])
    for p, q in zip(a["cut"], b["cut"]):
        assert np.allclose(p, q), "the same seed gives another pattern"
    same = len(a["cut"]) == len(c["cut"]) and all(np.allclose(p, q)
                                                  for p, q in zip(a["cut"], c["cut"]))
    assert not same, "another seed gives the same pattern"


# ------------------------------------------------------------------ what is refused

@pytest.mark.parametrize("kw", (
        {"w": 40.0}, {"w": 400.0}, {"h": 50.0}, {"h": 500.0}, {"t": 1.0}, {"t": 9.0},
        {"sides": 5}, {"pattern": "triangles"}, {"pattern": "hex", "size": 100.0},
        {"tealight_d": 100.0}, {"sides": 6, "tealight_d": 100.0}, {"w": 60.0,
         "tealight_d": 100.0}, {"pattern": "word", "word": ""},
        {"w": 50.0, "h": 60.0, "margin": 21.0, "pattern": "word", "word": "O"},
        {"sides": 6, "margin": 40.0}, {"top_hole": 1.5}, {"tealight_d": -5.0}))
def test_what_the_lantern_refuses(kw):
    with pytest.raises(ValueError) as err:
        lantern.lantern(letters=fake_letters, **kw)
    assert str(err.value), "the error says nothing"


# ------------------------------------------------------------------ in the window

@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()
    w.resize(900, 600)
    # every setting the lantern tests rely on, whatever an earlier test stored
    w.settings.lantern_sides = 4
    w.settings.lantern_w = 80.0
    w.settings.lantern_h = 120.0
    w.settings.lantern_t = 3.0
    w.settings.lantern_pattern = "hex"
    w.settings.lantern_size = 8.0
    w.settings.lantern_web = 2.5
    w.settings.lantern_margin = 10.0
    w.settings.lantern_seed = 1
    w.settings.lantern_word = ""
    w.settings.lantern_tealight = 39.0
    w.settings.lantern_top_hole = 0.6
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


def accept_with(**kw):
    """Patch `exec` so the dialog is filled with `kw` and accepted: a number or a string
    to the combos, text to the word field and a number to the spin boxes."""
    def fill(dlg):
        for key, value in kw.items():
            widget = getattr(dlg, key)
            if hasattr(widget, "findData"):
                widget.setCurrentIndex(max(0, widget.findData(value)))
            elif hasattr(widget, "setText"):
                widget.setText(str(value))
            elif isinstance(widget, QSpinBox):
                widget.setValue(int(value))
            else:
                widget.setValue(float(value))
        return QDialog.Accepted
    return fill


def test_the_lantern_sits_with_the_box_commands_in_the_laser_menu(win):
    labels = menu_labels(win, "Laser and Mill")
    assert labels.index("Lantern") == max(labels.index(name) for name in
                                          ("Birdhouse", "Bird Feeder", "Insect Hotel",
                                           "Bat Box")) + 1


def test_the_lantern_follows_the_box_on_the_laser_toolbar(win):
    labels = [clean(a.text()) for a in win.tb_laser.actions() if not a.isSeparator()]
    assert labels.index("Lantern") == labels.index("Box with Finger Joints") + 1


def test_the_dialog_counts_the_parts_and_the_open_wall(win):
    dlg = LanternDialog(win)
    made_ = made()
    loc = QLocale()
    assert dlg.info.text() == "{} parts, {} % open".format(
        made_["parts"], loc.toString(100.0 * made_["open_area"], "f", 1))
    assert dlg.note.text().startswith("Use an LED tealight")
    assert dlg.to_sheet.isEnabled() and dlg.to_model.isEnabled()
    dlg.margin.setValue(50.0)
    assert "too small" in dlg.info.text(), "the sizes that cannot work are not said"
    assert not dlg.to_sheet.isEnabled() and not dlg.to_model.isEnabled()
    dlg.margin.setValue(10.0)
    assert dlg.to_sheet.isEnabled()
    dlg.reject()


def test_the_word_only_goes_with_the_word_pattern(win):
    dlg = LanternDialog(win)
    dlg.pattern.setCurrentIndex(dlg.pattern.findData("word"))
    dlg.word.setText("HI")
    assert dlg.options()["word"] == "HI"
    dlg.pattern.setCurrentIndex(dlg.pattern.findData("hex"))
    assert dlg.options()["word"] == "", "the word of another pattern is not kept"
    dlg.reject()


def test_the_preview_draws_the_wall_and_the_parts(win):
    dlg = LanternDialog(win)
    dlg.show()
    QCoreApplication.processEvents()
    img = dlg.preview.grab().toImage().convertToFormat(QImage.Format_ARGB32)
    a = np.frombuffer(img.bits(), dtype=np.uint8).reshape(img.height(), img.width(), 4)
    rgb = a[:, :, [2, 1, 0]].astype(int)            # ARGB32 in memory is blue first
    red = (rgb[:, :, 0] > rgb[:, :, 1] + 25) & (rgb[:, :, 0] > rgb[:, :, 2] + 25)
    assert int(red.sum()) > 500, "the cut lines are not drawn"
    dlg.sides.setCurrentIndex(dlg.sides.findData(6))
    QCoreApplication.processEvents()
    img = dlg.preview.grab().toImage().convertToFormat(QImage.Format_ARGB32)
    a = np.frombuffer(img.bits(), dtype=np.uint8).reshape(img.height(), img.width(), 4)
    rgb = a[:, :, [2, 1, 0]].astype(int)
    blue = (rgb[:, :, 2] > rgb[:, :, 0] + 25) & (rgb[:, :, 2] > rgb[:, :, 1] + 25)
    assert int(blue.sum()) > 150, "the slits of the hinges are not drawn"
    dlg.reject()


def test_the_command_puts_the_square_lantern_on_the_cut_layer_in_one_undo_step(win,
                                                                               monkeypatch):
    monkeypatch.setattr(app_module.QDialog, "exec",
                        accept_with(sides=4, w=80.0, h=120.0, t=3.0))
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    added = win.lantern_dialog()
    made_ = made(sides=4, w=80.0, h=120.0, t=3.0)
    assert added and len(added) == len(made_["cut"])
    assert len(win.doc.undo_stack) == steps + 1, "the lantern is not one undo step"
    cut = win.doc.sheet.default_layer("cut")
    assert all(p.layer == cut for p in added)
    assert all(p.closed for p in added)
    assert all(p in win.sheet_view.selected_paths() for p in added), "nothing is selected"
    assert "lantern" in win.hint.text()
    win.doc.undo()
    assert win.doc.sheet.paths == before, "one undo step does not undo all"


def test_the_command_puts_the_hexagonal_lantern_on_the_cut_layer(win, monkeypatch):
    monkeypatch.setattr(app_module.QDialog, "exec",
                        accept_with(sides=6, w=80.0, h=120.0, t=3.0))
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    added = win.lantern_dialog()
    made_ = made(sides=6, w=80.0, h=120.0, t=3.0)
    assert added and len(added) == len(made_["cut"]) + len(made_["slits"])
    assert len(win.doc.undo_stack) == steps + 1, "the lantern is not one undo step"
    cut = win.doc.sheet.default_layer("cut")
    assert all(p.layer == cut for p in added), "the slits of the hinges are cuts too"
    slits = added[len(made_["cut"]):]
    assert all(not p.closed for p in slits)
    assert all(len(p.pts) == 2 for p in slits), "a slit is a straight line"
    assert all(p in win.sheet_view.selected_paths() for p in added)
    win.doc.undo()
    assert win.doc.sheet.paths == before, "one undo step does not undo all"


def test_the_command_takes_the_free_place_next_to_the_drawing(win, monkeypatch):
    sheet = win.doc.sheet
    sheet.add_path([[0.0, 0.0], [40.0, 0.0], [40.0, 30.0], [0.0, 30.0]], closed=True,
                   layer=sheet.default_layer("cut"))
    monkeypatch.setattr(app_module.QDialog, "exec", accept_with(sides=4))
    added = win.lantern_dialog()
    pts = np.vstack([np.asarray(p.pts, dtype=float) for p in added])
    assert float(pts[:, 0].min()) == pytest.approx(40.0 + float(sheet.sheet_gap or 0.0))


def test_the_command_puts_the_lantern_in_the_model(win, monkeypatch):
    def fill(dlg):
        dlg.sides.setCurrentIndex(dlg.sides.findData(4))
        dlg.mode = LanternDialog.MODEL
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    groups = win.lantern_dialog()
    made_ = made(sides=4)
    assert groups and len(groups) == len(made_["panels"])
    assert win.mode == "3d"
    assert "placed in the model" in win.hint.text()


def test_the_settings_come_back_on_the_next_dialog(win, monkeypatch):
    monkeypatch.setattr(app_module.QDialog, "exec",
                        accept_with(sides=6, w=100.0, h=90.0, t=4.0, pattern="word",
                                    size=6.0, web=3.0, margin=8.0, seed=17, word="HI",
                                    tealight=0.0, top=50.0))
    win.lantern_dialog()
    s = app_module.Settings()
    assert s.lantern_sides == 6
    assert s.lantern_w == pytest.approx(100.0)
    assert s.lantern_h == pytest.approx(90.0)
    assert s.lantern_t == pytest.approx(4.0)
    assert s.lantern_pattern == "word"
    assert s.lantern_size == pytest.approx(6.0)
    assert s.lantern_web == pytest.approx(3.0)
    assert s.lantern_margin == pytest.approx(8.0)
    assert s.lantern_seed == 17
    assert s.lantern_word == "HI"
    assert s.lantern_tealight == pytest.approx(0.0)
    assert s.lantern_top_hole == pytest.approx(0.5)

    seen = {}

    def look(dlg):
        seen["sides"] = dlg.sides.currentData()
        seen["pattern"] = dlg.pattern.currentData()
        seen["word"] = dlg.word.text()
        seen["top"] = dlg.top.value()
        return QDialog.Rejected

    monkeypatch.setattr(app_module.QDialog, "exec", look)
    assert win.lantern_dialog() is None
    assert seen == {"sides": 6, "pattern": "word", "word": "HI", "top": 50.0}, seen


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))

def test_the_letters_of_a_word_stand_side_by_side():
    """Every letter was centred on its own, so the whole word stood on one spot."""
    def boxes(text, height):
        return [np.array([[i * 8.0, 0.0], [i * 8.0 + 6.0, 0.0], [i * 8.0 + 6.0, 10.0],
                          [i * 8.0, 10.0]]) for i, _ in enumerate(text)]
    made = lantern.lantern(pattern="word", word="ABC", letters=boxes)
    loops = [np.asarray(q, dtype=float) for q in made["cut"]]
    # the first wall: the first loop as high as the lantern
    wall = next(q for q in loops if np.ptp(q[:, 1]) > 100.0)
    x0, x1 = float(wall[:, 0].min()), float(wall[:, 0].max())
    letters = [q for q in loops if np.ptp(q[:, 0]) < 40.0
               and x0 < float(q[:, 0].mean()) < x1]
    assert len(letters) == 3, "the three letters on the first wall"
    xs = sorted(float(q[:, 0].mean()) for q in letters)
    assert xs[1] - xs[0] > 5.0 and xs[2] - xs[1] > 5.0, "the letters lie on top of each other"
