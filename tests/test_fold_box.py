"""Folding boxes and cards: the flat layout of a carton or of a folded card.

`volura.fold_box` draws the dieline - the outline that is cut and the folds that are
scored - for a reverse tuck end carton of an inner size and for a card in half, in three
or as a gatefold, and it can turn the folds into a perforation of dashes. These tests
measure the layout, fold it back in software, check the perforation and what is refused,
and run the command end to end: the dialog, the two layers on the worksheet in one undo
step and the settings that come back.

Run with:  python -m pytest tests/test_fold_box.py
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication, QLocale  # noqa: E402
from PySide6.QtWidgets import (QApplication, QDialog, QDialogButtonBox, QMenu)  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import fold_box  # noqa: E402
from volura.sheet_dialogs import FoldBoxDialog  # noqa: E402
from volura.vector2d import layer_param, polygon_area  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

L, W, H, T, GLUE = 100.0, 50.0, 150.0, 0.4, 12.0


def box(**kw):
    """The layout of the test carton, with what the test asks for."""
    kw.setdefault("t", T)
    kw.setdefault("glue", GLUE)
    return fold_box.tuck_end(L, W, H, **kw)


def verticals(score):
    """The score lines that run straight up, as (x, y from, y to)."""
    return sorted((float(q[0][0]), min(float(q[0][1]), float(q[1][1])),
                   max(float(q[0][1]), float(q[1][1])))
                  for q in score if abs(float(q[0][0]) - float(q[1][0])) < 1e-9)


def horizontals(score):
    """The score lines that run straight across, as (y, x from, x to)."""
    return sorted((float(q[0][1]), min(float(q[0][0]), float(q[1][0])),
                   max(float(q[0][0]), float(q[1][0])))
                  for q in score if abs(float(q[0][1]) - float(q[1][1])) < 1e-9)


def on_segment(q, a, b):
    """How far the point `q` lies from the segment `a`-`b`."""
    a, b, q = (np.asarray(p, dtype=float) for p in (a, b, q))
    d = b - a
    step = float(d @ d)
    u = 0.0 if step <= 0.0 else min(1.0, max(0.0, float((q - a) @ d) / step))
    return float(np.hypot(*(q - (a + u * d))))


def to_outline(q, outline):
    """How far the point `q` lies from the outline: the nearest of all its segments."""
    p = np.asarray(outline, dtype=float)
    pairs = list(zip(p, np.roll(p, -1, axis=0)))
    return min(on_segment(q, a, b) for a, b in pairs)


def panels_of(made, score, end=None):
    """The widths of the panels of a layout: from the left edge over every vertical score
    line to `end` - the last fold for a carton, whose glue flap comes after it, and the
    size of the layout for a card."""
    at = [0.0] + [x for x, _, _ in verticals(score)]
    stop = made["size"][0] if end is None else end
    if at[-1] < stop:
        at.append(stop)
    return [at[k + 1] - at[k] for k in range(len(at) - 1)]


# ------------------------------------------------------------------ the carton

def test_the_outline_of_a_carton_is_one_closed_loop():
    made = box()
    cut = made["cut"]
    assert len(cut) >= 1
    assert polygon_area(cut[0]) > 0.0, "the outline runs counter-clockwise"
    assert all(len(q) == 2 for q in cut[1:]), "what is left of the cut lines are the slits"
    assert len(cut) == 5, "the outline and the four lock slits of the two tuck flaps"


def test_the_carton_is_as_wide_as_its_panels_and_its_glue_flap():
    made = box()
    assert made["size"][0] == pytest.approx(2 * L + 2 * W + 4 * T + GLUE, abs=0.01)


def test_the_four_panel_folds_stand_at_the_panel_widths():
    made = box()
    at = verticals(made["score"])
    want = [L + T, L + W + 2 * T, 2 * L + W + 3 * T, 2 * L + 2 * W + 4 * T]
    assert [x for x, _, _ in at] == pytest.approx(want, abs=1e-6)
    for x, y0, y1 in at:
        assert (y0, y1) == (0.0, H), "a panel fold spans the body of the box"


def test_the_closures_sit_on_the_first_and_the_third_panel():
    made = box()
    across = horizontals(made["score"])
    x1, x2, x3 = (L + T, L + W + 2 * T, 2 * L + W + 3 * T)
    top = [y for y, a, b in across if a == pytest.approx(0.0) and b == pytest.approx(x1)
           and y == pytest.approx(H)]
    bottom = [y for y, a, b in across if a == pytest.approx(x2) and b == pytest.approx(x3)
              and y == pytest.approx(0.0)]
    assert top and bottom, "the two closure folds are not where the panels are"


def test_folding_the_carton_gives_the_box_back():
    made = box()
    at = [x for x, _, _ in verticals(made["score"])]
    panels = panels_of(made, made["score"], end=at[-1])
    inside = [p - T for p in panels]
    assert inside == pytest.approx([L, W, L, W], abs=1e-6), "the four panels of the tube"
    across = horizontals(made["score"])
    top = [(y, a, b) for y, a, b in across if y == pytest.approx(H) and a == pytest.approx(0.0)]
    tuck = [(y, a, b) for y, a, b in across if a == pytest.approx(0.0) and y > H]
    assert top and tuck, "the top closure has no fold to close over"
    y_fold, a, b = tuck[0]
    assert (a, b) == (top[0][1], top[0][2]), "the tuck flap is as wide as its closure"
    assert y_fold - H == pytest.approx(W, abs=1e-6), "the closure folds over the width"


def test_no_fold_runs_along_the_outline():
    made = box()
    outline = made["cut"][0]
    for q in made["score"]:
        mid = 0.5 * (np.asarray(q[0], dtype=float) + np.asarray(q[1], dtype=float))
        assert to_outline(mid, outline) > 0.1, "a score line lies on the cut line"


def test_the_dust_flaps_are_there_only_when_they_are_asked_for():
    with_dust, without = box(dust=True), box(dust=False)
    assert len(with_dust["score"]) == len(without["score"]) + 4
    top = H + 0.5 * W
    assert np.any(np.abs(np.asarray(with_dust["cut"][0])[:, 1] - top) < 1e-9), \
        "the dust flaps reach half way over the top"
    assert not np.any(np.abs(np.asarray(without["cut"][0])[:, 1] - top) < 1e-9)


def test_the_tuck_flap_has_lock_slits_at_both_ends_of_its_fold():
    made = box()
    slits = made["cut"][1:]
    assert len(slits) == 4
    for q in slits:
        assert abs(float(np.hypot(*(q[1] - q[0]))) - fold_box.LOCK_SLIT) < 1e-6
        assert abs(float(q[0][0]) - float(q[1][0])) < 1e-9, "a slit stands square on the fold"


# ------------------------------------------------------------------ the card

def test_a_card_in_half_folds_over_one_line():
    made = fold_box.card(150.0, 100.0)
    assert made["size"] == (300.0, 100.0)
    assert len(made["score"]) == 1
    q = made["score"][0]
    assert float(q[0][0]) == pytest.approx(150.0) and float(q[1][0]) == pytest.approx(150.0)
    assert (float(q[0][1]), float(q[1][1])) == (0.0, 100.0)
    assert polygon_area(made["cut"][0]) > 0.0


def test_the_panel_that_folds_in_first_of_a_card_in_three_is_narrower():
    # a letter fold: the last panel folds in under the first one, the middle is the back
    made = fold_box.card(150.0, 100.0, folds="tri")
    assert made["size"][0] == pytest.approx(3 * 150.0 - fold_box.TRI_INNER)
    assert panels_of(made, made["score"]) == pytest.approx([150.0, 150.0,
                                                            150.0 - fold_box.TRI_INNER])


def test_a_gatefold_has_two_outer_panels_of_half_the_width():
    made = fold_box.card(150.0, 100.0, folds="gate")
    at = [x for x, _, _ in verticals(made["score"])]
    assert at == pytest.approx([75.0, 225.0])
    assert made["size"] == (300.0, 100.0)


def test_a_card_that_stands_folds_across():
    made = fold_box.card(150.0, 100.0, orientation="portrait")
    assert made["size"] == (150.0, 200.0)
    q = made["score"][0]
    assert float(q[0][1]) == pytest.approx(100.0) and float(q[1][1]) == pytest.approx(100.0)
    assert (float(q[0][0]), float(q[1][0])) == (0.0, 150.0)
    tall = fold_box.card(150.0, 100.0, folds="tri", orientation="portrait")
    assert tall["size"] == (150.0, 3 * 100.0 - fold_box.TRI_INNER)


# ------------------------------------------------------------------ the perforation

def test_a_perforation_dashes_a_line_with_half_a_gap_at_both_ends():
    dashes = fold_box.perforate([np.array([[0.0, 0.0], [20.0, 0.0]])], cut=3.0, gap=1.0)
    total = sum(float(np.hypot(*(q[1] - q[0]))) for q in dashes)
    assert total == pytest.approx(20.0 * 3.0 / 4.0, abs=4.0)
    assert float(dashes[0][0][0]) == pytest.approx(0.5)
    assert float(dashes[-1][1][0]) == pytest.approx(19.5)
    for q in dashes:
        assert float(np.hypot(*(q[1] - q[0]))) == pytest.approx(3.0)


def test_a_line_too_short_for_a_dash_and_a_gap_gets_one():
    dashes = fold_box.perforate([np.array([[0.0, 0.0], [3.5, 0.0]])], cut=3.0, gap=1.0)
    assert len(dashes) == 1
    assert float(dashes[0][0][0]) == pytest.approx(0.5)
    assert float(dashes[0][1][0]) == pytest.approx(3.0)
    assert fold_box.perforate([np.array([[0.0, 0.0], [0.5, 0.0]])]) == []
    assert fold_box.perforate([]) == []
    assert fold_box.perforate([np.array([[0.0, 0.0], [0.0, 0.0]])]) == []


def test_a_perforation_walks_a_fold_that_is_not_straight():
    line = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]])
    dashes = fold_box.perforate([line], cut=3.0, gap=1.0)
    assert len(dashes) == 5, "20 mm of fold at 4 mm to a dash"
    assert float(np.hypot(*(dashes[-1][1] - dashes[-1][0]))) == pytest.approx(3.0)


# ------------------------------------------------------------------ what is refused

def test_the_board_must_be_able_to_do_it():
    with pytest.raises(ValueError, match="bigger than nothing"):
        fold_box.tuck_end(0.0, W, H)
    with pytest.raises(ValueError, match="between 0 and 3"):
        fold_box.tuck_end(L, W, H, t=4.0)
    with pytest.raises(ValueError, match="at least 5 mm"):
        fold_box.tuck_end(L, W, H, glue=3.0)
    with pytest.raises(ValueError, match="deeper than the box is wide"):
        fold_box.tuck_end(L, W, H, tuck=W + 1.0)
    with pytest.raises(ValueError, match="bigger than nothing"):
        fold_box.card(0.0, 100.0)
    with pytest.raises(ValueError, match="folds in half"):
        fold_box.card(150.0, 100.0, folds="quarter")
    with pytest.raises(ValueError, match="landscape or portrait"):
        fold_box.card(150.0, 100.0, orientation="sideways")
    with pytest.raises(ValueError, match="bigger than nothing"):
        fold_box.perforate([np.array([[0.0, 0.0], [10.0, 0.0]])], cut=0.0)


# ------------------------------------------------------------------ in the window

@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()
    w.resize(900, 600)
    w.settings.foldbox_kind = "box"
    w.settings.foldbox_length = L
    w.settings.foldbox_width = W
    w.settings.foldbox_height = H
    w.settings.foldbox_thick = T
    w.settings.foldbox_glue = GLUE
    w.settings.foldbox_dust = True
    w.settings.foldbox_card_w = 150.0
    w.settings.foldbox_card_h = 100.0
    w.settings.foldbox_folds = "half"
    w.settings.foldbox_orientation = "landscape"
    w.settings.foldbox_lines = "score"
    w.settings.foldbox_dash = 3.0
    w.settings.foldbox_gap = 1.0
    yield w
    w.doc.dirty = False
    w.close()


def clean(text):
    return text.replace("&", "").replace("…", "").replace("...", "").strip()


def flat(w, h):
    """The line under the fields of the dialog: the size of the layout, as it says it."""
    loc = QLocale()
    return "{} x {} mm flat".format(loc.toString(w, "f", 1), loc.toString(h, "f", 1))


def menu_labels(win, title):
    for m in win.menuBar().findChildren(QMenu):
        if clean(m.title()) == title:
            return [clean(a.text()) for a in m.actions() if not a.isSeparator()]
    raise AssertionError(f"no menu {title}")


def test_the_folding_box_follows_the_jigsaw_puzzle_in_the_laser_menu(win):
    labels = menu_labels(win, "Laser and Mill")
    assert labels.index("Folding Box or Card") == labels.index("Jigsaw Puzzle") + 1


def accept_with(**kw):
    """Patch `exec` so the dialog is filled with `kw` and accepted."""
    def fill(dlg):
        for key, value in kw.items():
            widget = getattr(dlg, key)
            if hasattr(widget, "setChecked"):
                widget.setChecked(bool(value))
            elif hasattr(widget, "setCurrentIndex"):
                widget.setCurrentIndex(int(value))
            else:
                widget.setValue(float(value))
        return QDialog.Accepted
    return fill


def test_the_command_puts_the_layout_on_two_layers_in_one_undo_step(win, monkeypatch):
    sheet = win.doc.sheet
    before = list(sheet.paths)
    steps = len(win.doc.undo_stack)
    monkeypatch.setattr(app_module.QDialog, "exec", accept_with())
    added = win.fold_box_dialog()
    made = box()
    assert added and len(added) == len(made["cut"]) + len(made["score"])
    assert len(win.doc.undo_stack) == steps + 1, "the layout is not one undo step"
    cut = sheet.default_layer("cut")
    assert all(p.layer == cut for p in added[:len(made["cut"])])
    assert added[0].closed and not any(p.closed for p in added[1:]), \
        "only the outline is a closed loop"
    score = sheet.layers["Score"]
    assert score.op == "engrave"
    assert score.params["power"] == pytest.approx(15.0)
    speed = layer_param(sheet.layers.get(cut), "speed")
    assert score.params["speed"] == pytest.approx(2.0 * speed)
    assert all(p.layer == "Score" for p in added[len(made["cut"]):])
    assert all(len(p.pts) == 2 for p in added[len(made["cut"]):]), "a fold is a straight line"
    assert all(p in win.sheet_view.selected_paths() for p in added), "nothing is selected"
    assert "313.6 x 290 mm flat" in win.hint.text()
    win.doc.undo()
    assert win.doc.sheet.paths == before, "one undo step does not undo all"
    assert "Score" not in win.doc.sheet.layers


def test_the_layout_takes_the_free_place_next_to_the_drawing(win, monkeypatch):
    sheet = win.doc.sheet
    sheet.add_path([[0, 0], [40, 0], [40, 30], [0, 30]], closed=True, layer="Cut", src=1)
    dx = 40.0 + max(0.0, float(sheet.sheet_gap or 0.0))
    monkeypatch.setattr(app_module.QDialog, "exec", accept_with())
    added = win.fold_box_dialog()
    lo = min(float(np.asarray(p.pts)[:, 0].min()) for p in added)
    assert lo == pytest.approx(dx, abs=1e-6)


def test_the_settings_come_back_on_the_next_dialog(win, monkeypatch):
    monkeypatch.setattr(app_module.QDialog, "exec", accept_with(dust=False))
    win.fold_box_dialog()
    s = app_module.Settings()
    assert s.foldbox_kind == "box"
    assert (s.foldbox_length, s.foldbox_width, s.foldbox_height) == (L, W, H)
    assert s.foldbox_thick == T and s.foldbox_glue == GLUE
    assert s.foldbox_dust is False

    seen = {}

    def look(dlg):
        seen["kind"] = dlg.kind.currentData()
        seen["dust"] = dlg.dust.isChecked()
        seen["length"] = dlg.length.value()
        seen["glue"] = dlg.glue.value()
        return QDialog.Rejected

    monkeypatch.setattr(app_module.QDialog, "exec", look)
    assert win.fold_box_dialog() is None
    assert seen == {"kind": "box", "dust": False, "length": L, "glue": GLUE}, seen


def test_a_perforated_layout_has_no_score_layer(win, monkeypatch):
    sheet = win.doc.sheet
    monkeypatch.setattr(app_module.QDialog, "exec", accept_with(lines=1))
    added = win.fold_box_dialog()
    cut = sheet.default_layer("cut")
    assert all(p.layer == cut for p in added), "the dashes are cut, not scored"
    assert sum(1 for p in added if p.closed) == 1, "only the outline is closed"
    assert not any(p.layer == "Score" for p in added)
    assert len(added) > len(box()["cut"]) + 12, "the folds are dashes now"


def test_the_card_comes_out_of_the_same_command(win, monkeypatch):
    monkeypatch.setattr(app_module.QDialog, "exec", accept_with(kind=1, folds=2))
    added = win.fold_box_dialog()
    assert len(added) == 1 + 2, "the outline of a gatefold with two folds"
    assert all(p.layer == "Score" for p in added[1:])
    assert "300 x 100 mm flat" in win.hint.text()


def test_the_dialog_shows_the_size_of_the_layout(win):
    dlg = FoldBoxDialog(win)
    assert dlg.note.text() == flat(313.6, 290.0)
    assert dlg.buttons.button(QDialogButtonBox.Ok).isEnabled()
    assert dlg.length.isVisibleTo(dlg) and not dlg.card_w.isVisibleTo(dlg)
    dlg.height.setValue(200.0)
    assert dlg.note.text() == flat(313.6, 340.0)
    dlg.kind.setCurrentIndex(1)                   # a card
    assert dlg.note.text() == flat(300.0, 100.0)
    assert dlg.card_w.isVisibleTo(dlg) and not dlg.length.isVisibleTo(dlg)
    dlg.folds.setCurrentIndex(2)                  # a gatefold
    assert dlg.note.text() == flat(300.0, 100.0)
    dlg.lines.setCurrentIndex(1)                  # perforated
    assert dlg.dash.isEnabled() and dlg.gap.isEnabled()
    assert dlg.note.text() == flat(300.0, 100.0)


def test_the_preview_draws_the_layout(win):
    from PySide6.QtGui import QImage
    dlg = FoldBoxDialog(win)
    dlg.show()
    QCoreApplication.processEvents()
    img = dlg.preview.grab().toImage().convertToFormat(QImage.Format_ARGB32)
    a = np.frombuffer(img.bits(), dtype=np.uint8).reshape(img.height(), img.width(), 4)
    rgb = a[:, :, :3].astype(int)
    dark = int(np.count_nonzero(rgb.min(axis=2) < 120))
    coloured = int(np.count_nonzero(rgb.max(axis=2) - rgb.min(axis=2) > 40))
    assert dark > 500, "the cut lines are not drawn"
    assert coloured > 200, "the fold lines are not drawn"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))

def test_the_dialog_shows_only_the_rows_of_the_chosen_kind(win):
    dlg = FoldBoxDialog(win)
    dlg.show()
    dlg.kind.setCurrentIndex(dlg.kind.findData("box"))
    QApplication.processEvents()
    assert not dlg.form.labelForField(dlg.card_w).isVisible(), "no card label next to the box"
    assert dlg.form.labelForField(dlg.length).isVisible()
    dlg.kind.setCurrentIndex(dlg.kind.findData("card"))
    QApplication.processEvents()
    assert dlg.form.labelForField(dlg.card_w).isVisible()
    assert not dlg.form.labelForField(dlg.length).isVisible(), "no box label next to the card"
    dlg.reject()
