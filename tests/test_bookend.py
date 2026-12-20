"""Bookends: a pair of flat-panel bookends for the laser or the mill.

`volura.bookend` turns a width and a height - and, for an upright of its own, a word or a
selected shape - into a pair of bookends: an upright that stands on a foot on two tabs and a
triangular brace at the back of the upright that holds the corner square. The command lays
every part, with the slots of its joints, side by side on the cut layer in one undo step.

The artwork of an "art" upright comes from `fonts.text_loops` under a QApplication, but the
tests here use rectangles of their own: CI runs Linux with other font metrics, so no test
compares glyph points.

Run with:  python -m pytest tests/test_bookend.py
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import manifold3d as mf  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtWidgets import (QApplication, QDialog, QDialogButtonBox,  # noqa: E402
                               QMenu)

import volura.app as app_module  # noqa: E402
from volura import bookend, boxgen  # noqa: E402
from volura.sheet_dialogs import BookendDialog  # noqa: E402
from volura.vector2d import VPath, _point_in_poly  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

W, H, T, FIT = 120.0, 160.0, 6.0, 0.1
SQUARE = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]], dtype=float)
#: two "letters" far enough apart that only the bar of the upright can join them
LETTERS = [np.array([[0.0, 0.0], [20.0, 0.0], [20.0, 60.0], [0.0, 60.0]], dtype=float),
           np.array([[40.0, 0.0], [60.0, 0.0], [60.0, 60.0], [40.0, 60.0]], dtype=float)]
#: two "letters" the bar cannot join: one floats above the other, out of reach of the halo
FLOATING = [np.array([[0.0, 0.0], [20.0, 0.0], [20.0, 20.0], [0.0, 20.0]], dtype=float),
            np.array([[0.0, 60.0], [20.0, 60.0], [20.0, 80.0], [0.0, 80.0]], dtype=float)]


@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()            # handle the deferred initial view now
    w.resize(900, 600)
    w.settings.bookend_kind = "plain"
    w.settings.bookend_text = "Volura"
    w.settings.bookend_family = ""
    w.settings.bookend_w = W
    w.settings.bookend_h = H
    w.settings.bookend_t = T
    w.settings.bookend_foot = 0.0
    w.settings.bookend_brace = True
    w.settings.bookend_fit = FIT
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


def key(loops) -> np.ndarray:
    """The points of a part as a set on the origin: where they are, not which way they run."""
    pts = np.vstack([np.asarray(q, dtype=float) for q in loops])
    return np.unique(np.round(pts - pts.min(axis=0), 4), axis=0)


def mirror_key(loops) -> np.ndarray:
    """`key` of the part reflected left to right."""
    pts = np.vstack([np.asarray(q, dtype=float) for q in loops])
    pts = np.column_stack([-pts[:, 0], pts[:, 1]])
    return np.unique(np.round(pts - pts.min(axis=0), 4), axis=0)


def overlap(a, b) -> float:
    """The volume two manifolds share, in mm3."""
    return float(mf.Manifold.batch_boolean([a, b], mf.OpType.Intersect).volume())


# ------------------------------------------------------------------ the upright

def test_the_plain_upright_is_the_width_and_the_height_with_its_tabs():
    up = bookend.upright(w=W, h=H, t=T, radius=10.0)[0]
    lo, hi = up.min(axis=0), up.max(axis=0)
    assert np.allclose(lo, [0.0, -T]), "the tabs hang below the bottom edge"
    assert np.allclose(hi, [W, H]), "the upright is as wide and as tall as asked"
    # the top corners are rounded by the radius and no corner of the box is left
    arc = up[(up[:, 0] > W - 10.0) & (up[:, 1] > H - 10.0)]
    assert len(arc) > 3, "the top corner is not an arc"
    assert np.allclose(np.hypot(arc[:, 0] - (W - 10.0), arc[:, 1] - (H - 10.0)), 10.0,
                       atol=1e-6), "the arc is not the radius"
    assert not np.any(np.isclose(up[:, 0], W) & np.isclose(up[:, 1], H))


def test_the_tabs_of_the_upright_are_a_quarter_of_the_width_at_fifths_and_eighths():
    up = bookend.upright(w=W, h=H, t=T)[0]
    tabs = np.sort(np.unique(np.round(up[up[:, 1] < -1e-9, 0], 6)))
    assert np.allclose(tabs, [0.2 * W - 0.125 * W, 0.2 * W + 0.125 * W,
                              0.8 * W - 0.125 * W, 0.8 * W + 0.125 * W])
    assert float(up[up[:, 1] < -1e-9, 1].min()) == pytest.approx(-T)


# ------------------------------------------------------------------ the foot

def test_the_slots_of_the_foot_take_the_tabs_of_the_upright():
    made = bookend.pair(w=W, h=H, t=T, fit=FIT)
    foot = made["parts"][2]["cut"]
    lo, hi = foot[0].min(axis=0), foot[0].max(axis=0)
    assert np.allclose(lo, [0.0, 0.0]), "the foot lies with its bottom-left at the origin"
    assert np.allclose(hi, [W, 0.8 * H]), "the foot is as wide as the upright and deep by " \
                                          "four fifths of the height"
    for slot in foot[1:3]:
        s_lo, s_hi = slot.min(axis=0), slot.max(axis=0)
        assert float(s_hi[0] - s_lo[0]) == pytest.approx(0.25 * W + FIT)
        assert float(s_hi[1] - s_lo[1]) == pytest.approx(T + FIT)
        assert float(0.5 * (s_lo[1] + s_hi[1])) == pytest.approx(bookend.FOOT_BACK), \
            "the slots are 10 mm in from the back edge of the foot"
    centres = sorted(float(0.5 * (s.min(axis=0)[0] + s.max(axis=0)[0])) for s in foot[1:3])
    assert np.allclose(centres, [0.2 * W, 0.8 * W])


def test_the_foot_is_as_deep_as_asked_and_never_outside_its_range():
    assert bookend.pair(h=H, foot_d=90.0)["depth"] == pytest.approx(90.0)
    assert bookend.pair(h=H, foot_d=10.0)["depth"] == pytest.approx(bookend.FOOT_MIN)
    assert bookend.pair(h=H, foot_d=900.0)["depth"] == pytest.approx(bookend.FOOT_MAX)


# ------------------------------------------------------------------ the brace

def test_the_brace_is_a_triangle_with_a_tab_in_the_upright_and_one_in_the_foot():
    made = bookend.pair(w=W, h=H, t=T, fit=FIT)
    br = made["parts"][4]["cut"][0]
    leg_h, leg_d = bookend.BRACE_PART * H, bookend.BRACE_PART * 0.8 * H
    assert float(br[:, 1].max()) == pytest.approx(leg_h), "the leg up the upright"
    assert float(br[:, 0].max()) == pytest.approx(leg_d), "the leg along the foot"
    assert float(br[:, 0].min()) == pytest.approx(-T), "the tab that goes through the upright"
    assert float(br[:, 1].min()) == pytest.approx(-T), "the tab that goes through the foot"
    slot = made["parts"][0]["cut"][1]
    s_lo, s_hi = slot.min(axis=0), slot.max(axis=0)
    assert float(s_hi[0] - s_lo[0]) == pytest.approx(T + FIT), "the slot of the brace"
    assert float(0.5 * (s_lo[0] + s_hi[0])) == pytest.approx(0.5 * W), "in the middle of the " \
                                                                      "width"


def test_no_brace_means_no_brace_and_no_brace_slots():
    made = bookend.pair(w=W, h=H, t=T, brace=False)
    assert len(made["parts"]) == 4, "two uprights and two feet"
    assert len(made["parts"][0]["cut"]) == 1, "the upright has no slot for a brace"
    assert len(made["parts"][2]["cut"]) == 3, "the foot has its two slots and nothing else"
    assert len(bookend.layout(made)["cut"]) == 8


# ------------------------------------------------------------------ in 3D

def test_the_parts_of_one_bookend_do_not_overlap():
    made = bookend.pair(w=W, h=H, t=T, fit=FIT)
    mans = boxgen.panels_to_manifolds(made["assembled"])
    assert len(mans) == 3
    assert all(m.volume() > 0.0 for m in mans), "every part is a volume"
    for i in range(3):
        for j in range(i + 1, 3):
            assert overlap(mans[i], mans[j]) < 1.0, f"part {i} and part {j} stand in each other"


def test_the_upright_stands_on_the_foot_and_its_tabs_go_through():
    made = bookend.pair(w=W, h=H, t=T)
    up, foot = made["assembled"][:2]
    t = made["t"]
    pts = np.asarray(up.points, dtype=float)
    q = np.asarray(up.placed(), dtype=float)
    body = q[np.isclose(pts[:, 1], 0.0, atol=1e-9)]
    assert np.allclose(body[:, 1], t, atol=0.01), "the bottom edge of the upright is on top " \
                                                  "of the foot"
    tabs = q[np.isclose(pts[:, 1], -t, atol=1e-9)]
    assert np.allclose(tabs[:, 1], 0.0, atol=0.01), "the tabs go through the foot to the table"
    assert np.allclose(np.asarray(foot.placed(), dtype=float)[:, 1], t, atol=1e-9), \
        "the top of the foot is where the upright stands"


def test_the_brace_stands_behind_the_upright():
    made = bookend.pair(w=W, h=H, t=T)
    up, foot, br = made["assembled"]
    t = made["t"]
    z_back = float(np.asarray(up.placed(), dtype=float)[:, 2].min())
    q = np.asarray(br.placed(), dtype=float)
    assert float(q[:, 2].max()) == pytest.approx(z_back + t), \
        "the tab of the brace goes flush through the upright"
    assert float(q[:, 2].min()) == pytest.approx(z_back - bookend.BRACE_PART * made["depth"]), \
        "the brace reaches back along the foot"
    assert float(np.asarray(foot.placed(), dtype=float)[:, 2].max()) == pytest.approx(
        made["depth"]), "the front of the foot is on the side of the books"
    assert float(q[:, 0].min()) == pytest.approx(0.5 * made["width"] - 0.5 * t), \
        "the brace stands in the middle of the width"


# ------------------------------------------------------------------ the artwork

def test_the_bar_of_an_art_upright_joins_two_letters_that_stand_apart():
    up = bookend.upright(kind="art", w=200.0, h=H, loops=LETTERS)[0]
    lo, hi = up.min(axis=0), up.max(axis=0)
    assert np.allclose(lo, [0.0, -T])
    assert float(hi[1]) == pytest.approx(H), "the artwork is scaled to the height"
    width = float(hi[0])
    between = np.array([0.5 * width, 0.5 * bookend.BAR_H])
    assert _point_in_poly(up, between), "the bar holds the two letters together"
    assert abs(bookend.polygon_area(up)) > width * bookend.BAR_H


def test_two_letters_the_bar_cannot_join_are_an_error():
    with pytest.raises(ValueError, match="not one piece"):
        bookend.upright(kind="art", w=200.0, h=H, loops=FLOATING)
    with pytest.raises(ValueError, match="not one piece"):
        bookend.pair(kind="art", w=200.0, h=H, loops=FLOATING)


def test_an_empty_artwork_is_an_error():
    with pytest.raises(ValueError, match="empty"):
        bookend.upright(kind="art", w=200.0, h=H, loops=[])
    with pytest.raises(ValueError, match="empty"):
        bookend.pair(kind="art", loops=[])


# ------------------------------------------------------------------ the pair

def test_a_plain_pair_has_two_uprights_two_feet_two_braces():
    made = bookend.pair(w=W, h=H, t=T)
    assert [len(p["cut"]) for p in made["parts"]] == [2, 2, 4, 4, 1, 1]
    assert made["size"] == pytest.approx((W, H + T))
    assert len(bookend.layout(made)["cut"]) == 14


def test_a_text_pair_is_not_mirrored_but_its_brace_moves():
    made = bookend.pair(kind="art", w=200.0, h=H, loops=LETTERS)
    assert np.array_equal(key(made["parts"][0]["cut"]), key(made["parts"][1]["cut"])), \
        "a mirrored word reads backwards"
    assert np.array_equal(key(made["parts"][2]["cut"]), key(made["parts"][3]["cut"]))
    assert np.array_equal(mirror_key(made["parts"][4]["cut"]), key(made["parts"][5]["cut"]))


def test_a_plain_pair_mirrors_its_brace_side():
    made = bookend.pair(w=W, h=H, t=T, mirror=True)
    assert not np.array_equal(key(made["parts"][4]["cut"]), key(made["parts"][5]["cut"]))
    assert np.array_equal(mirror_key(made["parts"][4]["cut"]), key(made["parts"][5]["cut"]))
    still = bookend.pair(w=W, h=H, t=T, mirror=False)
    assert np.array_equal(key(still["parts"][4]["cut"]), key(still["parts"][5]["cut"]))


def test_the_layout_lays_every_part_side_by_side():
    made = bookend.pair(w=W, h=H, t=T)
    laid = bookend.layout(made, gap=5.0)
    cut = laid["cut"]
    assert len(cut) == 14
    x, i = 0.0, 0
    for part in made["parts"]:
        loops = cut[i:i + len(part["cut"])]
        i += len(part["cut"])
        pts = np.vstack(loops)
        assert float(pts[:, 0].min()) == pytest.approx(x), "the part starts where the last " \
                                                           "ended"
        assert float(pts[:, 1].min()) == pytest.approx(0.0), "every part stands on the line"
        x += float(pts[:, 0].max() - pts[:, 0].min()) + 5.0
    assert laid["size"][0] == pytest.approx(x - 5.0)


# ------------------------------------------------------------------ the numbers

@pytest.mark.parametrize("kw, match", [
    ({"w": 50.0}, "between 60 and 400"),
    ({"h": 50.0}, "between 60 and 400"),
    ({"t": 2.0}, "between 3 and 20"),
    ({"fit": 0.8}, "between 0 and 0.5"),
    ({"kind": "nope"}, "plain panel or an artwork"),
])
def test_the_numbers_outside_their_range_are_an_error(kw, match):
    with pytest.raises(ValueError, match=match):
        bookend.pair(**kw)


# ------------------------------------------------------------------ in the window

def test_the_bookends_follow_the_layered_sign_in_the_laser_menu(win):
    labels = menu_labels(win, "Laser and Mill")
    assert labels.index("Bookends") == labels.index("Layered Sign") + 1


def accept_with(**kw):
    """Patch `exec` so the dialog is filled with `kw` and accepted: a number to the spin
    boxes, True/False to the check boxes and a string to the shape combo."""
    def fill(dlg):
        for name, value in kw.items():
            dial = getattr(dlg, name)
            if isinstance(value, bool):
                dial.setChecked(value)
            elif isinstance(value, str):
                dial.setCurrentIndex(max(0, dial.findData(value)))
            else:
                dial.setValue(value)
        return QDialog.Accepted
    return fill


def test_the_command_lays_the_parts_out_in_one_undo_step(win, monkeypatch):
    monkeypatch.setattr(app_module.QDialog, "exec", accept_with())
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    b = win.doc.sheet.bounds()
    dx = float(b[2]) + max(0.0, float(win.doc.sheet.sheet_gap or 0.0)) if b is not None else 0.0
    dy = float(b[1]) if b is not None else 0.0
    added = win.bookend_dialog()
    cut = win.doc.sheet.default_layer("cut")
    assert added and len(win.doc.undo_stack) == steps + 1
    assert len(win.doc.sheet.paths) == len(before) + len(added)
    assert all(p.layer == cut and p.closed and p.filled for p in added)
    assert all(p in win.sheet_view.selected_paths() for p in added)
    made = bookend.pair(w=W, h=H, t=T, brace=True, fit=FIT)
    assert len(made["parts"]) == 6, "two uprights, two feet and two braces"
    assert len(added) == len(bookend.layout(made)["cut"]), "every loop of every part is there"
    pts = np.vstack([np.asarray(p.pts, dtype=float) for p in added])
    assert float(pts[:, 0].min()) == pytest.approx(dx), "the parts take the free place"
    assert float(pts[:, 1].min()) == pytest.approx(dy)
    assert "6 parts" in win.hint.text()
    win.doc.undo()
    assert win.doc.sheet.paths == before, "the parts are not one undo step"


def test_the_command_takes_the_free_place_next_to_the_drawing(win, monkeypatch):
    sheet = win.doc.sheet
    sheet.add_path([[0.0, 0.0], [40.0, 0.0], [40.0, 30.0], [0.0, 30.0]], closed=True,
                   layer=sheet.default_layer("cut"))
    monkeypatch.setattr(app_module.QDialog, "exec", accept_with())
    added = win.bookend_dialog()
    pts = np.vstack([np.asarray(p.pts, dtype=float) for p in added])
    assert float(pts[:, 0].min()) == pytest.approx(40.0 + sheet.sheet_gap)


def test_the_dialog_counts_the_parts_and_says_what_comes_out(win):
    dlg = BookendDialog(win)
    assert dlg.info.text().startswith("2 bookends, 6 parts,")
    assert dlg.bb.button(QDialogButtonBox.Ok).isEnabled()
    dlg.brace.setChecked(False)
    assert dlg.info.text().startswith("2 bookends, 4 parts,")
    dlg.height.setValue(200.0)
    assert dlg.info.text().startswith("2 bookends, 4 parts,")
    dlg.kind.setCurrentIndex(1)                  # text
    dlg.text.setText("")
    assert "empty" in dlg.info.text()
    assert not dlg.bb.button(QDialogButtonBox.Ok).isEnabled()


def test_the_dialog_shows_only_what_belongs_to_the_shape(win):
    plain = BookendDialog(win)
    assert plain.width.isEnabled() and not plain.text.isEnabled()
    plain.kind.setCurrentIndex(1)                # text
    assert plain.text.isEnabled() and plain.family.isEnabled()
    assert not plain.width.isEnabled(), "an upright of its own takes its width from the " \
                                       "letters"
    one = BookendDialog(win, [VPath(SQUARE, True, "Cut")])
    assert one.kind.model().item(2).isEnabled(), "the shape is offered when one is selected"
    one.kind.setCurrentIndex(2)                  # the selected shape
    assert one.info.text().startswith("2 bookends,")
    assert not one.text.isEnabled() and not one.width.isEnabled()


def test_the_dialog_starts_at_the_last_values_and_remembers_the_new_ones(win, monkeypatch):
    seen = {}

    def fill(dlg):
        seen["title"] = dlg.windowTitle()
        seen["start"] = (dlg.kind.currentData(), dlg.text.text(), dlg.width.value(),
                         dlg.height.value(), dlg.thickness.value(), dlg.foot.value(),
                         dlg.brace.isChecked(), dlg.fit.value())
        dlg.kind.setCurrentIndex(1)              # text
        dlg.text.setText("Hi")
        dlg.height.setValue(200.0)
        dlg.thickness.setValue(9.0)
        dlg.foot.setValue(120.0)
        dlg.brace.setChecked(False)
        dlg.fit.setValue(0.3)
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.settings.bookend_kind = "text"
    win.settings.bookend_text = "Nomura"
    win.settings.bookend_h = 180.0
    win.settings.bookend_t = 4.5
    win.settings.bookend_foot = 100.0
    win.settings.bookend_brace = True
    win.settings.bookend_fit = 0.2
    win.bookend_dialog()
    assert seen["title"] == "Bookends"
    assert seen["start"] == ("text", "Nomura", pytest.approx(W), pytest.approx(180.0),
                             pytest.approx(4.5), pytest.approx(100.0), True,
                             pytest.approx(0.2))
    assert (win.settings.bookend_kind, win.settings.bookend_text) == ("text", "Hi")
    assert win.settings.bookend_t == pytest.approx(9.0)
    assert win.settings.bookend_foot == pytest.approx(120.0)
    assert win.settings.bookend_brace is False
    assert win.settings.bookend_fit == pytest.approx(0.3)
    s = app_module.Settings()
    assert s.bookend_h == pytest.approx(200.0)
    dlg = BookendDialog(win)
    assert dlg.text.text() == "Hi", "the text comes back on the next dialog"
    assert dlg.thickness.value() == pytest.approx(9.0)
    assert not dlg.brace.isChecked()

def test_the_brace_slot_of_a_word_lies_in_the_bar_with_wood_round_it():
    """The middle of a word is often the gap between two letters: the slot of the brace
    broke out into the air there. It stays in the bar now, with wood all round it."""
    import manifold3d as mf
    # two letters far apart: the middle of the width is the gap between them
    art = [np.array([[0.0, 0.0], [30.0, 0.0], [30.0, 80.0], [0.0, 80.0]]),
           np.array([[90.0, 0.0], [120.0, 0.0], [120.0, 80.0], [90.0, 80.0]])]
    made = bookend.pair("art", loops=art, h=120.0, brace=True)
    up = made["parts"][0]["cut"]
    outer = max(up, key=lambda q: np.ptp(np.asarray(q)[:, 0]) * np.ptp(np.asarray(q)[:, 1]))
    solid = mf.CrossSection([np.ascontiguousarray(outer)])
    slots = [q for q in up if q is not outer]
    assert slots, "the brace has its slot in the upright"
    for q in slots:
        hole = mf.CrossSection([np.ascontiguousarray(q)])
        ring = hole.offset(1.5, mf.JoinType.Miter) - hole
        assert (ring ^ solid).area() == pytest.approx(ring.area(), rel=1e-3), \
            "the slot of the brace breaks out of the upright"
        assert np.asarray(q)[:, 1].max() <= bookend.BAR_H - bookend.BAR_EDGE + 1e-6


def test_the_parts_in_3d_carry_their_own_names():
    made = bookend.pair("plain")
    names = [p.name for p in made["assembled"]]
    assert names[0] == made["parts"][0]["name"]
    assert names[1] == made["parts"][2]["name"], "the foot is named after the foot"
