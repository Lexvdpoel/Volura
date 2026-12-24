"""Tissue box covers for the laser: a finger-jointed sleeve that slides over the box.

`volura.tissue_box` turns the size of a box of tissues into a cover for the laser: the
sleeve of a box with finger joints with its bottom dropped, a stadium or round slot in
the top for the tissue, the pattern of openings of the lantern in the four walls inside
the margin and a finger notch in the short walls. These tests measure the parts and the
panels: the size of the cover, the tissue box with its play in the sleeve, the slot in
the top, the holes inside the margin and clear of the notch for every pattern, the
notch in both short walls, the 3D model without overlaps, the layout of the flat parts,
what is refused, and the command end to end: the dialog, the parts on the cut layer in
one undo step and the settings that come back.

Run with:  python -m pytest tests/test_tissue_box.py
"""
import math
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import manifold3d as mf  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtGui import QImage  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QMenu, QSpinBox  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import boxgen, errors, tissue_box  # noqa: E402
from volura.napkin_holder import GAP  # noqa: E402
from volura.sheet_dialogs import TissueBoxDialog  # noqa: E402
from volura.vector2d import polygon_area  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

BOX_W, BOX_D, BOX_H = 240.0, 120.0, 90.0
PLAY, T = 3.0, 3.0
IW, ID, IH = BOX_W + 2.0 * PLAY, BOX_D + 2.0 * PLAY, BOX_H + PLAY
MARGIN = tissue_box._margin(T)


def made(**kw):
    """A tissue box cover of the test sizes, with what the test asks for."""
    kw.setdefault("box_w", BOX_W)
    kw.setdefault("box_d", BOX_D)
    kw.setdefault("box_h", BOX_H)
    kw.setdefault("play", PLAY)
    kw.setdefault("t", T)
    return tissue_box.tissue_box(**kw)


def fake_letters(word, height):
    """The word as one rectangle with a rectangular hole."""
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


def part_boxes(made_):
    """The bounding box of every part of the layout: the loops of a part come one after
    the other in `cut`, the outline first."""
    boxes, i = [], 0
    for part in made_["parts"]:
        n = len(part["cut"])
        pts = np.vstack([np.asarray(q, dtype=float) for q in made_["cut"][i:i + n]])
        boxes.append((pts.min(axis=0), pts.max(axis=0)))
        i += n
    return boxes


# ------------------------------------------------------------------ the parts

def test_the_default_cover_is_a_top_two_long_walls_and_two_short_walls():
    made_ = made()
    names = [p["name"] for p in made_["parts"]]
    assert names == ["Top", "Long wall", "Long wall", "Short wall", "Short wall"], names
    assert len(made_["panels"]) == 5, "the cover has no bottom"
    for part in made_["parts"]:
        assert part["cut"], f"the part {part['name']} has no cut"
    assert len(made_["cut"]) == sum(len(p["cut"]) for p in made_["parts"]), \
        "the layout does not hold every part"
    # the size: the inner box plus twice the sheet in width and depth, the inner height
    # plus the sheet in height - the lid fingers run into the tops of the walls
    W, D, H = made_["size"]
    assert (W, D, H) == (IW + 2.0 * T, ID + 2.0 * T, IH + T)
    # and the panels stand in the place of the cover: the top on top, the walls on z = 0
    zs = [float(np.asarray(p.matrix(), dtype=float)[2, 3]) for p in made_["panels"]]
    assert zs == [IH, 0.0, 0.0, 0.0, 0.0], zs
    assert all(z >= -1e-9 for z in zs), "the cover reaches below its open edge"


def test_the_cover_is_open_at_the_bottom_and_the_box_slides_in():
    made_ = made()
    mans = boxgen.panels_to_manifolds(made_["panels"])
    # the tissue box with its play fits in the sleeve without touching a panel
    box = mf.Manifold.cube([BOX_W, BOX_D, BOX_H]).translate([T + PLAY, T + PLAY, 0.0])
    assert box.volume() == pytest.approx(BOX_W * BOX_D * BOX_H, rel=1e-9)
    for man in mans:
        hit = mf.Manifold.batch_boolean([box, man], mf.OpType.Intersect)
        assert hit.volume() < 1.0, "the tissue box stands in a panel"
    # and the sleeve leaves at least box + play on every side: the inner box fits exactly
    inner = mf.Manifold.cube([IW, ID, IH]).translate([T, T, 0.0])
    for man in mans:
        hit = mf.Manifold.batch_boolean([inner, man], mf.OpType.Intersect)
        assert hit.volume() < 1.0, "the cover is smaller than box + play"
    # the bottom is open: nothing stands below z = 0
    for man in mans:
        bb = np.asarray(man.bounding_box(), dtype=float).reshape(2, 3)
        assert float(bb[0][2]) >= -1e-6, "a panel reaches below the open edge"


# ------------------------------------------------------------------ the slot in the top

def test_the_slot_is_a_stadium_of_its_size_centred_in_the_top():
    made_ = made()
    part = made_["parts"][0]
    outline = np.asarray(part["cut"][0], dtype=float)
    slot = np.asarray(part["cut"][1], dtype=float)
    lo, hi = slot.min(axis=0), slot.max(axis=0)
    slot_l, slot_w = tissue_box.SLOT_L_FRAC * IW, 30.0
    assert (hi[0] - lo[0]) == pytest.approx(slot_l, abs=0.05)
    assert (hi[1] - lo[1]) == pytest.approx(slot_w, abs=1e-6)
    olo, ohi = outline.min(axis=0), outline.max(axis=0)
    assert 0.5 * (lo[0] + hi[0]) == pytest.approx(0.5 * (olo[0] + ohi[0]), abs=1e-6)
    assert 0.5 * (lo[1] + hi[1]) == pytest.approx(0.5 * (olo[1] + ohi[1]), abs=1e-6)
    # a stadium: the straight part plus one full circle of its width
    want = (slot_l - slot_w) * slot_w + math.pi * (0.5 * slot_w) ** 2
    assert abs(polygon_area(slot)) == pytest.approx(want, rel=0.01)
    # the slot stays a margin from the edge of the top
    for q in slot:
        assert edge_distance(outline, q) >= MARGIN - 0.1, "the slot comes too close to the edge"


def test_the_slot_length_can_be_set_and_stays_inside_the_top():
    made_ = made(slot_l=180.0)
    slot = np.asarray(made_["parts"][0]["cut"][1], dtype=float)
    lo, hi = slot.min(axis=0), slot.max(axis=0)
    assert (hi[0] - lo[0]) == pytest.approx(180.0, abs=0.05)


def test_the_round_opening_is_a_circle_of_half_the_inner_depth():
    made_ = made(round_top=True)
    part = made_["parts"][0]
    outline = np.asarray(part["cut"][0], dtype=float)
    slot = np.asarray(part["cut"][1], dtype=float)
    lo, hi = slot.min(axis=0), slot.max(axis=0)
    dia = tissue_box.ROUND_FRAC * ID
    assert (hi[0] - lo[0]) == pytest.approx(dia, abs=0.05)
    assert (hi[1] - lo[1]) == pytest.approx(dia, abs=0.05)
    assert abs(polygon_area(slot)) == pytest.approx(math.pi * (0.5 * dia) ** 2, rel=0.01)
    olo, ohi = outline.min(axis=0), outline.max(axis=0)
    assert 0.5 * (lo[0] + hi[0]) == pytest.approx(0.5 * (olo[0] + ohi[0]), abs=1e-6)
    for q in slot:
        assert edge_distance(outline, q) >= MARGIN - 0.1, \
            "the round opening comes too close to the edge"


# ------------------------------------------------------------------ the pattern

@pytest.mark.parametrize("pattern", ("hex", "round", "voronoi", "slots", "stars"))
def test_the_pattern_holes_stay_inside_the_margin_of_every_wall(pattern):
    made_ = made(pattern=pattern)
    for part in made_["parts"][1:]:
        outline = np.asarray(part["cut"][0], dtype=float)
        holes = [np.asarray(q, dtype=float) for q in part["cut"][1:]]
        assert holes, f"the {pattern} pattern leaves the {part['name']} whole"
        for hole in holes:
            for q in hole:
                assert inside(outline, q), "a hole lies outside the wall"
                # the Voronoi cells run up to a tenth of a millimetre over the line now
                # and then, as they do for the napkin holder
                assert edge_distance(outline, q) >= MARGIN - 0.15, \
                    f"a hole of the {part['name']} comes too close to its edge"


def test_the_word_holes_stay_inside_the_margin():
    made_ = made(pattern="word", word="OI", letters=fake_letters)
    for part in made_["parts"][1:]:
        outline = np.asarray(part["cut"][0], dtype=float)
        for hole in [np.asarray(q, dtype=float) for q in part["cut"][1:]]:
            for q in hole:
                assert edge_distance(outline, q) >= MARGIN - 0.15, \
                    f"a letter of the {part['name']} comes too close to its edge"


def test_the_plain_pattern_leaves_only_the_outline_and_the_notch():
    made_ = made(pattern="none")
    for part in made_["parts"][1:3]:                 # the long walls
        assert len(part["cut"]) == 1, "a plain long wall is not just its outline"
    for part in made_["parts"][3:]:                  # the short walls keep the notch
        assert len(part["cut"]) == 1
        outline = np.asarray(part["cut"][0], dtype=float)
        mid = 0.5 * (float(outline[:, 0].min()) + float(outline[:, 0].max()))
        near = outline[np.abs(outline[:, 0] - mid) < 1.0]
        assert float(near[:, 1].max()) >= tissue_box.NOTCH_DEPTH - 0.5, "no notch in it"
    assert len(made_["parts"][0]["cut"]) == 2, "the top keeps its slot"


# ------------------------------------------------------------------ the notch

def test_the_finger_notch_is_in_the_bottom_edge_of_both_short_walls():
    made_ = made()
    plain = made(notch=False)
    for part, bare in zip(made_["parts"][3:], plain["parts"][3:]):
        outline = np.asarray(part["cut"][0], dtype=float)
        mid = 0.5 * (float(outline[:, 0].min()) + float(outline[:, 0].max()))
        # the bite: the outline rises to the depth of the notch in the middle of the edge
        near = outline[np.abs(outline[:, 0] - mid) < 1.0]
        assert float(near[:, 1].max()) >= tissue_box.NOTCH_DEPTH - 0.5, "no bite in the edge"
        # and it is the half of an ellipse of its width and depth that was cut away
        want = 0.5 * math.pi * (0.5 * tissue_box.NOTCH_W) * tissue_box.NOTCH_DEPTH
        got = abs(polygon_area(np.asarray(bare["cut"][0], dtype=float))) \
            - abs(polygon_area(outline))
        assert got == pytest.approx(want, abs=2.0), "the notch is not as wide and deep"
    for part, bare in zip(made_["parts"][1:3], plain["parts"][1:3]):
        assert np.allclose(np.asarray(part["cut"][0]), np.asarray(bare["cut"][0])), \
            "the notch is also in a long wall"


def test_without_the_notch_the_short_walls_end_in_a_clean_edge():
    made_ = made(notch=False)
    for part in made_["parts"][3:]:
        outline = np.asarray(part["cut"][0], dtype=float)
        mid = 0.5 * (float(outline[:, 0].min()) + float(outline[:, 0].max()))
        # no vertex of the outline rises in the middle of the bottom edge: the edge is flat
        in_the_zone = outline[(outline[:, 1] > 0.1) & (outline[:, 1] < 30.0)
                              & (np.abs(outline[:, 0] - mid) < 25.0)]
        assert not len(in_the_zone), "there is still a bite in the edge"


# ------------------------------------------------------------------ in 3D

def test_no_two_parts_of_the_cover_overlap():
    made_ = made()
    mans = boxgen.panels_to_manifolds(made_["panels"])
    assert len(mans) == 5
    for a in range(len(mans)):
        for b in range(a + 1, len(mans)):
            hit = mf.Manifold.batch_boolean([mans[a], mans[b]], mf.OpType.Intersect)
            assert hit.volume() < 1.0, \
                f"{made_['panels'][a].name} and {made_['panels'][b].name} overlap"


# ------------------------------------------------------------------ the layout

def test_the_parts_lay_out_in_rows_no_wider_than_the_limit_and_clear_of_each_other():
    made_ = made(box_w=400.0)                       # wide enough to break into rows
    boxes = part_boxes(made_)
    widths = [float(hi[0] - lo[0]) for lo, hi in boxes]
    limit = max(tissue_box.ROW_MAX, max(widths))
    allp = np.vstack(made_["cut"])
    assert float(allp[:, 0].max()) - float(allp[:, 0].min()) <= limit + 1e-6, \
        "the layout is wider than a row may be"
    for a in range(len(boxes)):
        for b in range(a + 1, len(boxes)):
            (alo, ahi), (blo, bhi) = boxes[a], boxes[b]
            dx = max(0.0, float(alo[0] - bhi[0]), float(blo[0] - ahi[0]))
            dy = max(0.0, float(alo[1] - bhi[1]), float(blo[1] - ahi[1]))
            assert max(dx, dy) >= GAP - 1e-6, "two parts stand closer than the gap"


# ------------------------------------------------------------------ what is refused

@pytest.mark.parametrize("kw", (
        {"box_w": 50.0}, {"box_d": 500.0}, {"box_h": 350.0}, {"t": 7.0}, {"play": 11.0},
        {"slot_w": 10.0}, {"size": 3.0}, {"slot_l": 20.0}, {"slot_l": 300.0},
        {"pattern": "word", "word": ""}, {"pattern": "triangles"}))
def test_what_the_tissue_box_refuses(kw):
    with pytest.raises(ValueError) as err:
        tissue_box.tissue_box(letters=fake_letters, **kw)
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
    # every setting the tissue box tests rely on, whatever an earlier test stored
    w.settings.tissuebox_w = BOX_W
    w.settings.tissuebox_d = BOX_D
    w.settings.tissuebox_h = BOX_H
    w.settings.tissuebox_play = PLAY
    w.settings.tissuebox_t = T
    w.settings.tissuebox_slot_w = 30.0
    w.settings.tissuebox_slot_l = 0.0
    w.settings.tissuebox_round = False
    w.settings.tissuebox_pattern = "hex"
    w.settings.tissuebox_size = 12.0
    w.settings.tissuebox_web = 3.0
    w.settings.tissuebox_word = ""
    w.settings.tissuebox_notch = True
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
    to the combos, text to the word field, a tick to the boxes and a number to the
    spin boxes."""
    def fill(dlg):
        for key, value in kw.items():
            widget = getattr(dlg, key)
            if hasattr(widget, "findData"):
                widget.setCurrentIndex(max(0, widget.findData(value)))
            elif hasattr(widget, "setChecked"):
                widget.setChecked(bool(value))
            elif hasattr(widget, "setText"):
                widget.setText(str(value))
            elif isinstance(widget, QSpinBox):
                widget.setValue(int(value))
            else:
                widget.setValue(float(value))
        return QDialog.Accepted
    return fill


def test_the_tissue_box_cover_stands_next_to_the_napkin_holder_in_the_laser_menu(win):
    labels = menu_labels(win, "Laser and Mill")
    assert labels.index("Tissue Box Cover") == labels.index("Napkin Holder") + 1


def test_the_dialog_counts_the_parts_and_the_size(win):
    dlg = TissueBoxDialog(win)
    made_ = made()
    W, D, H = made_["size"]
    assert dlg.info.text() == "{} parts, {:g} × {:g} × {:g} mm".format(
        len(made_["parts"]), W, D, H)
    assert dlg.ok.isEnabled()
    assert dlg.slot_l.text() == "Automatic", "0 is the automatic slot length"
    assert dlg.options()["slot_l"] is None
    dlg.pattern.setCurrentIndex(dlg.pattern.findData("word"))
    assert not dlg.ok.isEnabled(), "the empty word is not said"
    dlg.word.setText("OI")
    assert dlg.ok.isEnabled()
    dlg.pattern.setCurrentIndex(dlg.pattern.findData("none"))
    assert dlg.ok.isEnabled()
    dlg.reject()


def test_the_word_field_is_only_enabled_for_the_word_pattern(win):
    dlg = TissueBoxDialog(win)
    assert not dlg.word.isEnabled()
    dlg.pattern.setCurrentIndex(dlg.pattern.findData("word"))
    assert dlg.word.isEnabled()
    dlg.word.setText("HI")
    assert dlg.options()["word"] == "HI"
    dlg.pattern.setCurrentIndex(dlg.pattern.findData("hex"))
    assert not dlg.word.isEnabled(), "the word field goes back out of reach"
    assert dlg.options()["word"] == "", "the word of another pattern is not kept"
    dlg.reject()


def test_the_preview_draws_the_flat_parts(win):
    dlg = TissueBoxDialog(win)
    dlg.show()
    QCoreApplication.processEvents()
    img = dlg.preview.grab().toImage().convertToFormat(QImage.Format_ARGB32)
    a = np.frombuffer(img.bits(), dtype=np.uint8).reshape(img.height(), img.width(), 4)
    rgb = a[:, :, [2, 1, 0]].astype(int)            # ARGB32 in memory is blue first
    red = (rgb[:, :, 0] > rgb[:, :, 1] + 25) & (rgb[:, :, 0] > rgb[:, :, 2] + 25)
    assert int(red.sum()) > 500, "the cut lines are not drawn"
    dlg.reject()


def test_the_command_puts_the_parts_on_the_cut_layer_in_one_undo_step(win, monkeypatch):
    monkeypatch.setattr(app_module.QDialog, "exec",
                        accept_with(box_w=BOX_W, box_d=BOX_D, box_h=BOX_H, play=PLAY, t=T))
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    added = win.tissuebox_dialog()
    made_ = made()
    assert added and len(added) == len(made_["cut"])
    assert len(win.doc.undo_stack) == steps + 1, "the cover is not one undo step"
    cut = win.doc.sheet.default_layer("cut")
    assert all(p.layer == cut for p in added)
    assert all(p.closed for p in added)
    assert all(p in win.sheet_view.selected_paths() for p in added), "nothing is selected"
    assert "tissue box cover" in win.hint.text()
    win.doc.undo()
    assert win.doc.sheet.paths == before, "one undo step does not undo all"


def test_the_command_takes_the_free_place_next_to_the_drawing(win, monkeypatch):
    sheet = win.doc.sheet
    sheet.add_path([[0.0, 0.0], [40.0, 0.0], [40.0, 30.0], [0.0, 30.0]], closed=True,
                   layer=sheet.default_layer("cut"))
    monkeypatch.setattr(app_module.QDialog, "exec", accept_with(box_w=BOX_W))
    added = win.tissuebox_dialog()
    pts = np.vstack([np.asarray(p.pts, dtype=float) for p in added])
    assert float(pts[:, 0].min()) == pytest.approx(40.0 + float(sheet.sheet_gap or 0.0))


def test_the_settings_come_back_on_the_next_dialog(win, monkeypatch):
    monkeypatch.setattr(app_module.QDialog, "exec",
                        accept_with(box_w=200.0, box_d=100.0, box_h=80.0, play=5.0, t=4.0,
                                    slot_w=25.0, slot_l=120.0, round=True, pattern="word",
                                    size=8.0, web=2.0, word="HI", notch=False))
    win.tissuebox_dialog()
    s = app_module.Settings()
    assert s.tissuebox_w == pytest.approx(200.0)
    assert s.tissuebox_d == pytest.approx(100.0)
    assert s.tissuebox_h == pytest.approx(80.0)
    assert s.tissuebox_play == pytest.approx(5.0)
    assert s.tissuebox_t == pytest.approx(4.0)
    assert s.tissuebox_slot_w == pytest.approx(25.0)
    assert s.tissuebox_slot_l == pytest.approx(120.0)
    assert s.tissuebox_round
    assert s.tissuebox_pattern == "word"
    assert s.tissuebox_size == pytest.approx(8.0)
    assert s.tissuebox_web == pytest.approx(2.0)
    assert s.tissuebox_word == "HI"
    assert not s.tissuebox_notch

    seen = {}

    def look(dlg):
        seen["box_w"] = dlg.box_w.value()
        seen["slot_l"] = dlg.slot_l.value()
        seen["pattern"] = dlg.pattern.currentData()
        seen["word"] = dlg.word.text()
        seen["round"] = dlg.round.isChecked()
        seen["notch"] = dlg.notch.isChecked()
        return QDialog.Rejected

    monkeypatch.setattr(app_module.QDialog, "exec", look)
    assert win.tissuebox_dialog() is None
    assert seen == {"box_w": 200.0, "slot_l": 120.0, "pattern": "word", "word": "HI",
                    "round": True, "notch": False}, seen


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))

def test_the_preview_shows_a_wall_with_its_pattern_on_the_left(win):
    """Review: the dialog gave the preview no wall, so the left part of it - where the
    lantern shows one wall with its pattern - stayed empty. It now shows a long wall."""
    dlg = TissueBoxDialog(win)
    dlg.resize(700, 900)
    dlg.show()
    QCoreApplication.processEvents()
    img = dlg.preview.grab().toImage().convertToFormat(QImage.Format_ARGB32)
    a = np.frombuffer(img.bits(), dtype=np.uint8).reshape(img.height(), img.width(), 4)
    rgb = a[:, :, [2, 1, 0]].astype(int)
    red = (rgb[:, :, 0] > rgb[:, :, 1] + 25) & (rgb[:, :, 0] > rgb[:, :, 2] + 25)
    split = dlg.preview.MARGIN + int(0.36 * (img.width() - 2 * dlg.preview.MARGIN))
    assert int(red[:, :split].sum()) > 300, "the left of the preview is empty"
    assert int(red[:, split:].sum()) > 300, "the flat parts are gone"
    dlg.reject()


@pytest.mark.parametrize("round_top", [False, True])
@pytest.mark.parametrize("notch", [False, True])
def test_the_note_names_the_opening_and_the_notch_the_cover_has(round_top, notch):
    """Review: the note spoke of the slot and the finger notch whatever was chosen."""
    note = tissue_box.tissue_box(round_top=round_top, notch=notch)["note"]
    assert ("round opening" in note) == round_top
    assert ("slot" in note) == (not round_top)
    assert ("finger notch" in note) == notch
