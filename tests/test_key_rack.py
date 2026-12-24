"""Key racks: a board for the wall with hooks, a shelf and keyhole hangers.

`volura.key_rack` turns a width, a height and a few dials - and a word or a house number
- into a key rack for the laser or the mill: a back board with two keyhole hangers, a row
of flat J-hooks on tabs through slots, an optional shelf for the letters on two tabs with
two triangular brackets under it, and the text engraved in the band between the hooks and
the top (or the shelf). The command lays every part, with the slots of its joints, side by
side on the cut layer in one undo step, and the text on the engrave layer.

The letters come from `fonts.text_loops` under a QApplication, but the tests here use
rectangles of their own: CI runs Linux with other font metrics, so no test compares glyph
points.

Run with:  python -m pytest tests/test_key_rack.py
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import itertools  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import manifold3d as mf  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QDialogButtonBox, QMenu  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import boxgen, fonts, key_rack  # noqa: E402
from volura.sheet_dialogs import KeyRackDialog, key_rack_letters  # noqa: E402
from volura.vector2d import _point_in_poly  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

W, H, T, FIT = 240.0, 120.0, 4.0, 0.1
TEXT = "HOME"
HOOK_LEN = key_rack.HOOK_LEN_DEFAULT
SHELF_D = key_rack.SHELF_D_DEFAULT


def letters(text, family, height):
    """One bar per letter: the fake font CI has, rectangles of the text."""
    w = 0.5 * float(height)
    pitch = w + 0.2 * float(height)
    return [np.array([[i * pitch, 0.0], [i * pitch + w, 0.0],
                      [i * pitch + w, float(height)], [i * pitch, float(height)]])
            for i in range(max(1, len(text)))]


def rack(**kw):
    """A rack with the defaults of the dialog and the fake letters."""
    kw.setdefault("w", W)
    kw.setdefault("h", H)
    kw.setdefault("t", T)
    kw.setdefault("text", TEXT)
    kw.setdefault("fit", FIT)
    kw.setdefault("letters", letters)
    return key_rack.key_rack(**kw)


def bbox(loops) -> tuple:
    """(low, high) of the loops."""
    pts = np.vstack([np.asarray(q, dtype=float) for q in loops])
    return pts.min(axis=0), pts.max(axis=0)


def overlap(a, b) -> float:
    """The volume two manifolds share, in mm3."""
    return float(mf.Manifold.batch_boolean([a, b], mf.OpType.Intersect).volume())


def need_fonts():
    if not fonts.has_fonts():
        pytest.skip("this system has no fonts, so there are no letters to test")


def clean(text):
    return text.replace("&", "").replace("…", "").replace("...", "").strip()


def menu_labels(win, title):
    for m in win.menuBar().findChildren(QMenu):
        if clean(m.title()) == title:
            return [clean(a.text()) for a in m.actions() if not a.isSeparator()]
    raise AssertionError(f"no menu {title}")


@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()            # handle the deferred initial view now
    w.resize(900, 600)
    w.settings.keyrack_shape = "rounded"
    w.settings.keyrack_w = W
    w.settings.keyrack_h = H
    w.settings.keyrack_t = T
    w.settings.keyrack_hooks = 5
    w.settings.keyrack_hook_len = HOOK_LEN
    w.settings.keyrack_shelf = True
    w.settings.keyrack_shelf_d = SHELF_D
    w.settings.keyrack_text = TEXT
    w.settings.keyrack_family = ""
    w.settings.keyrack_fit = FIT
    yield w
    w.doc.dirty = False
    w.close()


# ------------------------------------------------------------------ the parts

def test_the_default_rack_has_a_board_five_hooks_a_shelf_and_two_brackets():
    made = rack()
    assert [p["name"] for p in made["parts"]] == \
        ["Back board", "Hook 1", "Hook 2", "Hook 3", "Hook 4", "Hook 5",
         "Shelf", "Bracket 1", "Bracket 2"]
    assert made["size"] == pytest.approx((W, H))
    board = made["parts"][0]["cut"]
    assert len(board) == 12, "the outline, five hook slots, two shelf slots, two bracket " \
                             "slots and two keyholes"


def test_every_slot_is_the_matching_tab_plus_fit_in_both_directions():
    made = rack()
    board = made["parts"][0]["cut"]
    leg = key_rack.BRACKET_PART * SHELF_D
    # the hook tab hangs behind the board end of the hook; the slot is it plus fit
    hook = made["parts"][1]["cut"][0]
    tab = hook[hook[:, 0] < -1e-9]
    assert float(tab[:, 0].min()) == pytest.approx(-T), "the tab is as deep as the sheet"
    assert float(tab[:, 1].max() - tab[:, 1].min()) == pytest.approx(key_rack.HOOK_TAB_H)
    for slot in board[1:6]:
        lo, hi = bbox([slot])
        assert float(hi[0] - lo[0]) == pytest.approx(T + FIT)
        assert float(hi[1] - lo[1]) == pytest.approx(key_rack.HOOK_TAB_H + FIT)
    # the shelf tab hangs from the back edge; its slot in the board is it plus fit
    shelf = made["parts"][6]["cut"]
    tabs = shelf[0][shelf[0][:, 1] < -1e-9]
    assert float(tabs[:, 1].min()) == pytest.approx(-T), "the tab is as deep as the sheet"
    for slot in board[6:8]:
        lo, hi = bbox([slot])
        assert float(hi[0] - lo[0]) == pytest.approx(key_rack.SHELF_TAB_W + FIT)
        assert float(hi[1] - lo[1]) == pytest.approx(T + FIT)
    # the bracket tab on the board edge; its slot in the board is it plus fit
    br = made["parts"][7]["cut"][0]
    board_tab = br[br[:, 0] < -1e-9]
    assert float(board_tab[:, 0].min()) == pytest.approx(-T)
    assert float(board_tab[:, 1].max() - board_tab[:, 1].min()) == pytest.approx(
        key_rack.BRACKET_TAB_FRAC * leg)
    for slot in board[8:10]:
        lo, hi = bbox([slot])
        assert float(hi[0] - lo[0]) == pytest.approx(T + FIT)
        assert float(hi[1] - lo[1]) == pytest.approx(key_rack.BRACKET_TAB_FRAC * leg + FIT)
    # the bracket tab on the shelf edge; its slot in the shelf is it plus fit
    shelf_tab = br[np.isclose(br[:, 1], T, atol=1e-9)]
    assert float(shelf_tab[:, 0].max() - shelf_tab[:, 0].min()) == pytest.approx(
        key_rack.BRACKET_TAB_FRAC * leg)
    for slot in shelf[1:]:
        lo, hi = bbox([slot])
        assert float(hi[0] - lo[0]) == pytest.approx(T + FIT)
        assert float(hi[1] - lo[1]) == pytest.approx(key_rack.BRACKET_TAB_FRAC * leg + FIT)
    # the two keyholes: a circle of 9 mm with a slot of 4.5 mm, 10 mm long
    for key in board[10:12]:
        key = np.asarray(key)
        assert len(key) > 50, "the keyhole is the circle and its slot"
        lo, hi = bbox([key])
        assert float(hi[0] - lo[0]) == pytest.approx(key_rack.KEYHOLE_HEAD_D, abs=1e-3)
        assert float(hi[1] - lo[1]) == pytest.approx(
            key_rack.KEYHOLE_SLOT_L + 0.5 * key_rack.KEYHOLE_HEAD_D, abs=1e-3)


def test_the_hooks_stand_evenly_spaced_and_at_least_thirty_apart():
    made = rack(hooks=5)
    xs = made["hook_x"]
    assert xs == pytest.approx([20.0, 70.0, 120.0, 170.0, 220.0])
    gaps = np.diff(xs)
    assert np.all(gaps >= key_rack.HOOK_SPACING - 1e-9), "at least 30 mm between two hooks"
    assert np.allclose(gaps, gaps[0]), "the hooks are evenly spaced"
    # their slots stand on one row
    for slot in made["parts"][0]["cut"][1:6]:
        lo, hi = bbox([slot])
        assert float(0.5 * (lo[1] + hi[1])) == pytest.approx(
            key_rack.HOOK_ROW + 0.5 * key_rack.HOOK_BAR_H)
    with pytest.raises(ValueError, match="do not fit"):
        key_rack.key_rack(w=120.0, hooks=8, letters=letters)


# ------------------------------------------------------------------ in 3D

def test_the_parts_do_not_intersect_and_stand_where_they_should():
    made = rack()
    mans = boxgen.panels_to_manifolds(made["panels"])
    assert len(mans) == len(made["parts"])
    for (i, a), (j, b) in itertools.combinations(list(enumerate(mans)), 2):
        assert overlap(a, b) < 1.0, f"parts {i} and {j} intersect"
    # the board lies flat, its front face at z = t
    board = np.asarray(mans[0].to_mesh().vert_properties)
    assert float(board[:, 2].max()) == pytest.approx(T)
    # the hooks stand hook_len out of the front face, their tabs through the board
    for i in range(1, 6):
        hook = np.asarray(mans[i].to_mesh().vert_properties)
        assert float(hook[:, 2].max()) == pytest.approx(T + HOOK_LEN), \
            "the hook stands hook_len out of the board"
        assert float(hook[:, 2].min()) == pytest.approx(0.0), "the tab through the board"
    # the shelf is level, its top at 0.75 h, and the brackets hold it from under
    shelf = np.asarray(mans[6].to_mesh().vert_properties)
    assert float(shelf[:, 1].max()) == pytest.approx(0.75 * H, abs=0.5), "the shelf is level"
    assert float(shelf[:, 1].min()) == pytest.approx(0.75 * H - T, abs=0.5)
    for i in (7, 8):
        br = np.asarray(mans[i].to_mesh().vert_properties)
        assert float(br[:, 1].max()) == pytest.approx(0.75 * H, abs=0.5), \
            "the bracket tab is flush with the top of the shelf"
        assert float(br[:, 1].min()) == pytest.approx(
            0.75 * H - T - key_rack.BRACKET_PART * SHELF_D, abs=0.5), \
            "the bracket hangs under the shelf"


# ------------------------------------------------------------------ the text

def test_the_text_lies_clear_of_the_slots_and_the_keyholes():
    made = rack()
    text = made["engrave"]
    assert text, "the text is engraved"
    lo, hi = bbox(text)
    assert lo[0] >= key_rack.CLEAR - 1e-6 and hi[0] <= W - key_rack.CLEAR + 1e-6, \
        "the text lies inside the board"
    assert lo[1] >= key_rack.CLEAR - 1e-6 and hi[1] <= H - key_rack.CLEAR + 1e-6
    assert lo[1] >= key_rack.HOOK_ROW + key_rack.HOOK_BAR_H + key_rack.HOOK_TIP_H, \
        "the text stands above the hooks"
    assert hi[1] <= 0.75 * H - T, "and below the shelf"
    for q in made["parts"][0]["cut"][1:]:
        slo, shi = bbox([q])
        dx = max(float(slo[0] - hi[0]), float(lo[0] - shi[0]), 0.0)
        dy = max(float(slo[1] - hi[1]), float(lo[1] - shi[1]), 0.0)
        assert float(np.hypot(dx, dy)) >= key_rack.CLEAR - 1e-6, \
            "the text keeps clear of every slot and keyhole"


def test_the_house_keyholes_lie_below_the_eaves_inside_the_board():
    made = rack(shape="house")
    board = made["parts"][0]["cut"]
    outline = board[0]
    eave = 0.7 * H
    assert float(outline[:, 1].max()) > eave, "the house has a roof above the eaves"
    for q in board[-2:]:
        q = np.asarray(q)
        assert float(q[:, 1].max()) < eave, "the keyhole is below the eaves"
        for pt in q:
            assert _point_in_poly(outline, pt), "the keyhole is inside the board"


# ------------------------------------------------------------------ without the shelf

def test_no_shelf_means_no_shelf_no_brackets_and_no_shelf_slots():
    made = rack(shelf=False)
    assert [p["name"] for p in made["parts"]] == \
        ["Back board", "Hook 1", "Hook 2", "Hook 3", "Hook 4", "Hook 5"]
    assert made["shelf_w"] == 0.0 and made["bracket_x"] == []
    assert len(made["parts"][0]["cut"]) == 8, \
        "the outline, five hook slots and two keyholes - no shelf slots"


# ------------------------------------------------------------------ the numbers

@pytest.mark.parametrize("kw, match", [
    ({"w": 100.0}, "between 120 and 800"),
    ({"t": 2.0}, "between 3 and 10"),
    ({"hooks": 0}, "between 1 and 20"),
    ({"hook_len": 100.0}, "between 20 and 80"),
    ({"shelf_d": 10.0}, "between 30 and 150"),
    ({"shape": "nope"}, "rounded board or a house"),
])
def test_the_numbers_outside_their_range_are_an_error(kw, match):
    with pytest.raises(ValueError, match=match):
        rack(**kw)


def test_a_text_that_does_not_fit_is_an_error():
    with pytest.raises(ValueError, match="does not fit"):
        key_rack.key_rack(w=120.0, h=80.0, t=10.0, hooks=2, shelf=True, shelf_d=30.0,
                          text="ABC", letters=letters)
    with pytest.raises(ValueError, match="does not draw any letters"):
        key_rack.key_rack(text="AB", letters=lambda *a: [])


# ------------------------------------------------------------------ in the window

def test_the_key_rack_follows_the_bookends_in_the_laser_menu(win):
    labels = menu_labels(win, "Laser and Mill")
    assert labels.index("Abacus") == labels.index("Bookends") + 1
    assert labels.index("Key Rack") == labels.index("Abacus") + 1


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


def test_the_command_lays_the_parts_and_the_text_out_in_one_undo_step(win, monkeypatch):
    need_fonts()
    monkeypatch.setattr(app_module.QDialog, "exec", accept_with())
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    b = win.doc.sheet.bounds()
    dx = float(b[2]) + max(0.0, float(win.doc.sheet.sheet_gap or 0.0)) if b is not None \
        else 0.0
    dy = float(b[1]) if b is not None else 0.0
    added = win.key_rack_dialog()
    sheet = win.doc.sheet
    cut = sheet.default_layer("cut")
    engrave = sheet.default_layer("engrave")
    assert added and len(win.doc.undo_stack) == steps + 1
    assert len(sheet.paths) == len(before) + len(added)
    made = key_rack.key_rack(w=W, h=H, t=T, shape="rounded", hooks=5, hook_len=HOOK_LEN,
                             shelf=True, shelf_d=SHELF_D, text=TEXT, fit=FIT,
                             letters=key_rack_letters({"family": fonts.default_family()}))
    laid = key_rack.layout(made)
    text_paths = [p for p in added if p.layer == engrave]
    assert sum(1 for p in added if p.layer == cut) == len(laid["cut"]), \
        "every loop of every part is on the cut layer"
    assert len(text_paths) == len(laid["engrave"]) and text_paths, \
        "the text is on the engrave layer"
    assert all(p.closed and p.filled for p in added)
    assert all(p in win.sheet_view.selected_paths() for p in added)
    pts = np.vstack([np.asarray(p.pts, dtype=float) for p in added])
    assert float(pts[:, 0].min()) == pytest.approx(dx), "the rack takes the free place"
    assert float(pts[:, 1].min()) == pytest.approx(dy)
    assert "9 parts" in win.hint.text()
    win.doc.undo()
    assert win.doc.sheet.paths == before, "the rack is not one undo step"


def test_the_dialog_counts_the_parts_and_says_what_comes_out(win):
    need_fonts()
    dlg = KeyRackDialog(win)
    assert dlg.info.text().startswith("9 parts, ")
    assert dlg.bb.button(QDialogButtonBox.Ok).isEnabled()
    dlg.shelf.setChecked(False)
    assert dlg.info.text().startswith("6 parts, ")
    dlg.hooks.setValue(8)
    dlg.width.setValue(120.0)
    assert "do not fit" in dlg.info.text()
    assert not dlg.bb.button(QDialogButtonBox.Ok).isEnabled()


def test_the_dialog_starts_at_the_last_values_and_remembers_the_new_ones(win, monkeypatch):
    seen = {}

    def fill(dlg):
        seen["title"] = dlg.windowTitle()
        seen["start"] = (dlg.shape.currentData(), dlg.width.value(), dlg.height.value(),
                         dlg.thickness.value(), dlg.hooks.value(), dlg.hook_len.value(),
                         dlg.shelf.isChecked(), dlg.shelf_d.value(), dlg.text.text(),
                         dlg.fit.value())
        dlg.shape.setCurrentIndex(1)              # house
        dlg.width.setValue(300.0)
        dlg.height.setValue(150.0)
        dlg.thickness.setValue(6.0)
        dlg.hooks.setValue(3)
        dlg.hook_len.setValue(50.0)
        dlg.shelf.setChecked(False)
        dlg.text.setText("42")
        dlg.fit.setValue(0.3)
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.settings.keyrack_shape = "house"
    win.settings.keyrack_w = 260.0
    win.settings.keyrack_hooks = 4
    win.settings.keyrack_shelf_d = 60.0
    win.settings.keyrack_fit = 0.2
    win.key_rack_dialog()
    assert seen["title"] == "Key Rack"
    assert seen["start"] == ("house", pytest.approx(260.0), pytest.approx(H),
                             pytest.approx(T), 4, pytest.approx(HOOK_LEN), True,
                             pytest.approx(60.0), TEXT, pytest.approx(0.2))
    assert win.settings.keyrack_shape == "house"
    assert win.settings.keyrack_w == pytest.approx(300.0)
    assert win.settings.keyrack_h == pytest.approx(150.0)
    assert win.settings.keyrack_hooks == 3
    assert win.settings.keyrack_shelf is False
    assert win.settings.keyrack_fit == pytest.approx(0.3)
    s = app_module.Settings()
    assert s.keyrack_h == pytest.approx(150.0), "the settings are saved"
    dlg = KeyRackDialog(win)
    assert dlg.text.text() == "42", "the text comes back on the next dialog"
    assert dlg.hooks.value() == 3
    assert not dlg.shelf.isChecked()