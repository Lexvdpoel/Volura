"""Napkin holders for the laser: a flat stack of napkins between two patterned sides.

`volura.napkin_holder` turns a napkin size, a stack height and a pattern into a holder for
paper napkins for the laser: a base with two rows of slots, two sides with the pattern of
the lantern, a guide slot for the arm and tabs into the base, and a loose weighted arm
that lies on the napkins. These tests measure the parts and the panels: the tabs in their
slots, the napkin between the sides with its two millimetres of play, the arm in the guide
slots, the holes inside the margin and clear of the guide slot for every pattern, the 3D
model without overlaps with a stack of napkins on the base, what is refused, and the
command end to end: the dialog, the parts on the cut layer in one undo step and the
settings that come back.

Run with:  python -m pytest tests/test_napkin_holder.py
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
from volura import boxgen, errors, napkin_holder  # noqa: E402
from volura.sheet_dialogs import NapkinHolderDialog  # noqa: E402
from volura.vector2d import polygon_area  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

NAPKIN, STACK, T = 165.0, 50.0, 4.0
LENGTH = NAPKIN + 2.0 * napkin_holder.EDGE
DEPTH = NAPKIN + 2.0 * napkin_holder.PLAY + 2.0 * T + 2.0 * napkin_holder.ROOM


def made(**kw):
    """A napkin holder of the test sizes, with what the test asks for."""
    kw.setdefault("napkin", NAPKIN)
    kw.setdefault("stack", STACK)
    kw.setdefault("t", T)
    return napkin_holder.napkin_holder(**kw)


def fake_letters(word, height):
    """The word as one rectangle with a rectangular hole: an O whose counter the stencil
    must keep attached to the side with bridges."""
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


def slot_distance(hole, slot):
    """How far the hole stands from the guide slot `slot`: 0 when a point of it lies in
    the slot, the distance to its edge when it stands clear of it."""
    lo, hi = np.min(slot, axis=0), np.max(slot, axis=0)
    best = np.inf
    for q in np.asarray(hole, dtype=float):
        dx = max(float(lo[0] - q[0]), 0.0, float(q[0] - hi[0]))
        dy = max(float(lo[1] - q[1]), 0.0, float(q[1] - hi[1]))
        best = min(best, float(np.hypot(dx, dy)))
    return best


def guide_slot(made_):
    """The guide slot of one side, as the side panel holds it: its first hole."""
    return np.asarray(made_["panels"][1].holes[0], dtype=float)


# ------------------------------------------------------------------ the parts

def test_the_default_holder_is_a_base_two_sides_and_an_arm():
    made_ = made()
    names = [p["name"] for p in made_["parts"]]
    assert names == [boxgen.PANEL_LABELS["bottom"], "Side", "Side", "Arm"], names
    # every part: the first loop is the outline, the rest are holes
    for part in made_["parts"]:
        assert part["cut"], f"the part {part['name']} has no cut"
    assert len(made_["cut"]) == sum(len(p["cut"]) for p in made_["parts"]), \
        "the layout does not hold every part"


def test_the_tabs_of_the_sides_fit_the_slots_of_the_base():
    made_ = made(fit=0.2)
    fit = 0.2
    plate = [np.asarray(q, dtype=float) for q in made_["parts"][0]["cut"]]
    slots = plate[1:]
    assert len(slots) == 4, "two rows of two slots"
    tab_w = napkin_holder.TAB_FRAC * LENGTH
    spans = napkin_holder._tab_spans(LENGTH)
    rows = (napkin_holder.ROOM + 0.5 * T, DEPTH - napkin_holder.ROOM - 0.5 * T)
    want = [(x0, x1, y) for y in rows for x0, x1 in spans]
    assert len(want) == len(slots)
    for (x0, x1, y_c), slot in zip(want, slots):
        lo, hi = slot.min(axis=0), slot.max(axis=0)
        # the slot is the tab `fit` larger both across and along
        assert (hi[0] - lo[0]) == pytest.approx(tab_w + fit, abs=1e-6)
        assert (hi[1] - lo[1]) == pytest.approx(T + fit, abs=1e-6)
        assert 0.5 * (lo[0] + hi[0]) == pytest.approx(0.5 * (x0 + x1), abs=1e-6)
        assert 0.5 * (lo[1] + hi[1]) == pytest.approx(y_c, abs=1e-6)


def test_the_napkin_lies_between_the_two_sides_with_two_millimetres_of_play():
    made_ = made()
    mans = boxgen.panels_to_manifolds(made_["panels"])
    base, side1, side2, arm = [np.asarray(m.bounding_box(), dtype=float).reshape(2, 3)
                               for m in (mans[0], mans[1], mans[2], mans[3])]
    # the base lies flat on the table and the sides stand on it, their tabs through its
    # slots down to the table
    assert float(base[0][2]) == pytest.approx(0.0)
    assert float(base[1][2]) == pytest.approx(T)
    assert float(side1[0][2]) == pytest.approx(0.0), "the tabs do not reach the base"
    assert float(side1[0][1]) == pytest.approx(napkin_holder.ROOM)
    # the napkin lies between the two sides with two millimetres of play on each side:
    # the gap between their inner faces is the napkin plus twice the play
    gap = float(side2[0][1]) - float(side1[1][1])
    assert gap == pytest.approx(NAPKIN + 2.0 * napkin_holder.PLAY, abs=1e-6)
    play = 0.5 * (gap - NAPKIN)
    assert play == pytest.approx(napkin_holder.PLAY, abs=1e-6)


def test_the_guide_slots_line_up_and_the_arm_runs_through_both_sides():
    made_ = made()
    side1, side2 = made_["panels"][1], made_["panels"][2]
    slot1 = np.asarray(side1.holes[0], dtype=float)
    slot2 = np.asarray(side2.holes[0], dtype=float)
    # the same cut on both sides: the guide slots stand at the same place
    assert np.allclose(slot1, slot2), "the guide slots of the two sides are not the same"
    mid = 0.5 * LENGTH
    lo, hi = slot1.min(axis=0), slot1.max(axis=0)
    assert 0.5 * (lo[0] + hi[0]) == pytest.approx(mid, abs=1e-6), "the slot is not in the middle"
    assert (hi[0] - lo[0]) == pytest.approx(T + napkin_holder.GUIDE_EXTRA, abs=1e-6)
    assert lo[1] == pytest.approx(napkin_holder.GUIDE_LO)
    assert hi[1] == pytest.approx(0.6 * NAPKIN - napkin_holder.GUIDE_HI)
    # the arm in its place, measured in 3D: its thickness is less than the slot is wide,
    # so its ends run free in it
    mans = boxgen.panels_to_manifolds(made_["panels"])
    a = np.asarray(mans[3].bounding_box(), dtype=float).reshape(2, 3)
    s1 = np.asarray(mans[1].bounding_box(), dtype=float).reshape(2, 3)
    s2 = np.asarray(mans[2].bounding_box(), dtype=float).reshape(2, 3)
    assert (float(a[1][0]) - float(a[0][0])) == pytest.approx(T, abs=1e-6), \
        "the arm is not as thick as the sheet"
    assert float(a[0][0]) > float(lo[0]) and float(a[1][0]) < float(hi[0]), \
        "the arm does not run in the slot"
    assert 0.5 * (float(a[0][0]) + float(a[1][0])) == pytest.approx(mid, abs=1e-6), \
        "the arm is not in the middle"
    # and the arm reaches through both sides: its ends stand past their outer faces
    assert float(a[0][1]) < float(s1[0][1]), "the arm does not reach side one"
    assert float(a[1][1]) > float(s2[1][1]), "the arm does not reach side two"
    # the arm lies on the top of a full stack
    assert float(a[0][2]) == pytest.approx(T + STACK, abs=1e-6)
    # the narrower ends of the arm are within the height of the guide slots
    assert float(a[0][2]) >= T + napkin_holder.GUIDE_LO
    assert float(a[0][2]) + napkin_holder.ARM_END_H <= T + 0.6 * NAPKIN \
        - napkin_holder.GUIDE_HI


# ------------------------------------------------------------------ the pattern

@pytest.mark.parametrize("pattern", ("hex", "round", "voronoi", "slots", "stars"))
def test_the_pattern_holes_stay_inside_the_margin_and_clear_of_the_guide_slot(pattern):
    made_ = made(pattern=pattern)
    outline, holes = made_["side_preview"]
    outline = np.asarray(outline, dtype=float)
    assert holes, f"the {pattern} pattern leaves the side whole"
    slot = guide_slot(made_)
    for hole in holes:
        for q in np.asarray(hole, dtype=float):
            assert inside(outline, q), "a hole lies outside the side"
            # the Voronoi cells run up to a tenth of a millimetre over the line now and
            # then: the manifold intersection against the offset of the arc of the top
            assert edge_distance(outline, q) >= napkin_holder.MARGIN - 0.1, \
                "a hole comes too close to the edge of the side"
        assert slot_distance(hole, slot) >= napkin_holder.SLOT_CLEAR - 0.01, \
            "a hole comes too close to the guide slot"


@pytest.mark.parametrize("pattern", ("hex", "round", "voronoi", "slots", "stars", "word"))
def test_every_pattern_gives_holes(pattern):
    made_ = made(pattern=pattern, word="O", letters=fake_letters)
    outline, holes = made_["side_preview"]
    assert holes, f"the {pattern} pattern leaves the side whole"
    assert 0.0 <= made_["open_area"] <= 0.8
    if pattern != "word":
        assert made_["open_area"] > 0.0


def test_the_word_holes_stay_clear_of_the_guide_slot_and_inside_the_margin():
    made_ = made(pattern="word", word="O", letters=fake_letters)
    outline, holes = made_["side_preview"]
    outline = np.asarray(outline, dtype=float)
    slot = guide_slot(made_)
    for hole in holes:
        for q in np.asarray(hole, dtype=float):
            assert edge_distance(outline, q) >= napkin_holder.MARGIN - 0.05
        assert slot_distance(hole, slot) >= napkin_holder.SLOT_CLEAR - 0.01


def test_the_word_keeps_the_counters_of_the_letters_attached():
    """The stencil bridges every island: no hole loop lies inside another one, so the
    middle of the O stays attached to the side and nothing falls out but the cut-outs."""
    made_ = made(pattern="word", word="O", letters=fake_letters)
    outline, holes = made_["side_preview"]
    assert holes, "the word leaves the side whole"
    holes = [np.asarray(q, dtype=float) for q in holes]
    for i, a in enumerate(holes):
        for j, b in enumerate(holes):
            if i != j:
                assert not inside(b, a[0]), "a hole lies in another hole: it falls out"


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


# ------------------------------------------------------------------ in 3D

def test_no_two_parts_of_the_holder_overlap():
    made_ = made()
    mans = boxgen.panels_to_manifolds(made_["panels"])
    assert len(mans) == 4
    for a in range(len(mans)):
        for b in range(a + 1, len(mans)):
            hit = mf.Manifold.batch_boolean([mans[a], mans[b]], mf.OpType.Intersect)
            assert hit.volume() < 1.0, \
                f"{made_['panels'][a].name} and {made_['panels'][b].name} overlap"


def test_a_stack_of_napkins_fits_between_the_sides_on_the_base():
    made_ = made()
    mans = boxgen.panels_to_manifolds(made_["panels"])
    base, side1, side2, arm = mans
    y0 = napkin_holder.ROOM + T + napkin_holder.PLAY
    stack = mf.Manifold.cube([NAPKIN, NAPKIN, STACK]) \
        .translate([(LENGTH - NAPKIN) / 2.0, y0, T])
    # the stack stands on the base between the two sides
    assert stack.volume() == pytest.approx(NAPKIN * NAPKIN * STACK, rel=1e-9)
    for man in (base, side1, side2, arm):
        hit = mf.Manifold.batch_boolean([stack, man], mf.OpType.Intersect)
        assert hit.volume() < 1.0, "the napkins stand in a part of the holder"
    # the arm lies on the stack: its bottom is the top of the stack
    bb = np.asarray(arm.bounding_box(), dtype=float).reshape(2, 3)
    assert float(bb[0][2]) == pytest.approx(T + STACK, abs=1e-6)
    # and the stack is really between the two sides: the sides stand clear of it
    for man in (side1, side2):
        bb = np.asarray(man.bounding_box(), dtype=float).reshape(2, 3)
        assert bb[0][1] < y0 or bb[1][1] > y0 + NAPKIN, "a side stands in the napkins"


# ------------------------------------------------------------------ what is refused

@pytest.mark.parametrize("kw", (
        {"napkin": 80.0}, {"napkin": 400.0}, {"stack": 10.0}, {"stack": 200.0},
        {"t": 2.0}, {"t": 9.0}, {"pattern": "triangles"}, {"fit": 0.9},
        {"pattern": "hex", "size": 0.0}, {"pattern": "hex", "web": 0.0},
        {"pattern": "word", "word": ""}, {"wall_h": 10.0}, {"wall_h": 400.0}))
def test_what_the_napkin_holder_refuses(kw):
    with pytest.raises(ValueError) as err:
        napkin_holder.napkin_holder(letters=fake_letters, **kw)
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
    # every setting the napkin tests rely on, whatever an earlier test stored
    w.settings.napkin_size = NAPKIN
    w.settings.napkin_stack = STACK
    w.settings.napkin_t = T
    w.settings.napkin_wall = 0.0
    w.settings.napkin_pattern = "hex"
    w.settings.napkin_hole = 10.0
    w.settings.napkin_web = 3.0
    w.settings.napkin_seed = 1
    w.settings.napkin_word = ""
    w.settings.napkin_fit = 0.1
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


def test_the_napkin_holder_stands_next_to_the_lantern_in_the_laser_menu(win):
    labels = menu_labels(win, "Laser and Mill")
    assert labels.index("Napkin Holder") == labels.index("Lantern") + 1


def test_the_dialog_counts_the_parts_and_the_open_side(win):
    dlg = NapkinHolderDialog(win)
    made_ = made()
    loc = QLocale()
    assert dlg.info.text() == "{} parts, {} % open".format(
        len(made_["parts"]), loc.toString(100.0 * made_["open_area"], "f", 1))
    assert dlg.ok.isEnabled()
    dlg.pattern.setCurrentIndex(dlg.pattern.findData("word"))
    assert not dlg.ok.isEnabled(), "the empty word is not said"
    dlg.word.setText("OI")
    assert dlg.ok.isEnabled()
    dlg.pattern.setCurrentIndex(dlg.pattern.findData("hex"))
    assert dlg.ok.isEnabled()
    dlg.reject()


def test_the_word_only_goes_with_the_word_pattern(win):
    dlg = NapkinHolderDialog(win)
    dlg.pattern.setCurrentIndex(dlg.pattern.findData("word"))
    dlg.word.setText("HI")
    assert dlg.options()["word"] == "HI"
    dlg.pattern.setCurrentIndex(dlg.pattern.findData("hex"))
    assert dlg.options()["word"] == "", "the word of another pattern is not kept"
    dlg.reject()


def test_the_preview_draws_the_side_and_the_parts(win):
    dlg = NapkinHolderDialog(win)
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
                        accept_with(napkin=NAPKIN, stack=STACK, t=T, wall=0.0))
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    added = win.napkin_dialog()
    made_ = made()
    assert added and len(added) == len(made_["cut"])
    assert len(win.doc.undo_stack) == steps + 1, "the holder is not one undo step"
    cut = win.doc.sheet.default_layer("cut")
    assert all(p.layer == cut for p in added)
    assert all(p.closed for p in added)
    assert all(p in win.sheet_view.selected_paths() for p in added), "nothing is selected"
    assert "napkin holder" in win.hint.text()
    win.doc.undo()
    assert win.doc.sheet.paths == before, "one undo step does not undo all"


def test_the_command_takes_the_free_place_next_to_the_drawing(win, monkeypatch):
    sheet = win.doc.sheet
    sheet.add_path([[0.0, 0.0], [40.0, 0.0], [40.0, 30.0], [0.0, 30.0]], closed=True,
                   layer=sheet.default_layer("cut"))
    monkeypatch.setattr(app_module.QDialog, "exec", accept_with(napkin=NAPKIN))
    added = win.napkin_dialog()
    pts = np.vstack([np.asarray(p.pts, dtype=float) for p in added])
    assert float(pts[:, 0].min()) == pytest.approx(40.0 + float(sheet.sheet_gap or 0.0))


def test_the_settings_come_back_on_the_next_dialog(win, monkeypatch):
    monkeypatch.setattr(app_module.QDialog, "exec",
                        accept_with(napkin=200.0, stack=60.0, t=3.0, wall=80.0,
                                    pattern="word", size=6.0, web=2.0, seed=17, word="HI",
                                    fit=0.2))
    win.napkin_dialog()
    s = app_module.Settings()
    assert s.napkin_size == pytest.approx(200.0)
    assert s.napkin_stack == pytest.approx(60.0)
    assert s.napkin_t == pytest.approx(3.0)
    assert s.napkin_wall == pytest.approx(80.0)
    assert s.napkin_pattern == "word"
    assert s.napkin_hole == pytest.approx(6.0)
    assert s.napkin_web == pytest.approx(2.0)
    assert s.napkin_seed == 17
    assert s.napkin_word == "HI"
    assert s.napkin_fit == pytest.approx(0.2)

    seen = {}

    def look(dlg):
        seen["napkin"] = dlg.napkin.value()
        seen["pattern"] = dlg.pattern.currentData()
        seen["word"] = dlg.word.text()
        seen["fit"] = dlg.fit.value()
        return QDialog.Rejected

    monkeypatch.setattr(app_module.QDialog, "exec", look)
    assert win.napkin_dialog() is None
    assert seen == {"napkin": 200.0, "pattern": "word", "word": "HI",
                    "fit": pytest.approx(0.2)}, seen


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))