"""Drawer dividers: an egg-crate insert for a drawer, cut on the laser.

`volura.egg_crate` lays the inside of a drawer out in two sets of strips that slide into
each other at right angles - the set along the longer side slotted from the top, the other
from the bottom - with the compartments you choose, a frame around them if you want one and
a finger notch in every strip. These tests measure the strips and their slots, the joint in
3D, the compartments and the sizes, the notches, the frame, what the insert refuses, and the
command end to end: the dialog, the strips on the worksheet in one undo step and the
settings that come back.

Run with:  python -m pytest tests/test_egg_crate.py
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import manifold3d as mf  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication, QLocale  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QDialogButtonBox, QMenu  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import boxgen, egg_crate  # noqa: E402
from volura.sheet_dialogs import DrawerDividersDialog  # noqa: E402
from volura.vector2d import polygon_area  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

T = 3.0
FIT = 0.15


@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()            # handle the deferred initial view now
    w.resize(900, 600)
    w.settings.eggcrate_w = 300.0
    w.settings.eggcrate_d = 200.0
    w.settings.eggcrate_h = 60.0
    w.settings.eggcrate_cols = 3
    w.settings.eggcrate_rows = 2
    w.settings.eggcrate_col_sizes = ""
    w.settings.eggcrate_row_sizes = ""
    w.settings.eggcrate_t = 3.0
    w.settings.eggcrate_fit = 0.15
    w.settings.eggcrate_clearance = 1.0
    w.settings.eggcrate_frame = False
    w.settings.eggcrate_notch = True
    w.settings.eggcrate_names = False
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


def insert(**kw):
    """An insert of a drawer of 300 x 200 x 60 mm inside, unless a test says otherwise."""
    kw.setdefault("width", 300.0)
    kw.setdefault("depth", 200.0)
    kw.setdefault("height", 60.0)
    kw.setdefault("t", T)
    return egg_crate.dividers(**kw)


def of_set(made, letter):
    """The strips of one set of the insert, in order."""
    return [s for s in made["strips"] if s["name"].startswith(letter)]


# ------------------------------------------------------------------ the strips

def test_the_insert_has_two_strips_of_one_set_and_one_of_the_other():
    made = insert(cols=3, rows=2)
    assert [s["name"] for s in made["strips"]] == ["A1", "B1", "B2"]
    # 300 wide and 200 deep: the strips along the width are the long ones, so set A runs
    # along X and there is one of them, and set B runs along Y with the two between the
    # three columns
    assert [s["axis"] for s in made["strips"]] == ["x", "y", "y"]
    assert made["strips"][0]["length"] == pytest.approx(298.0)     # 300 less the clearance
    assert [s["length"] for s in made["strips"][1:]] == pytest.approx([198.0, 198.0])
    assert len(made["cut"]) == 3 and made["size"][1] == pytest.approx(55.0)


def test_every_strip_is_as_high_as_the_drawer_less_five():
    made = insert(cols=4, rows=3, height=80.0)
    assert made["height"] == pytest.approx(75.0)
    for s in made["strips"]:
        assert s["height"] == pytest.approx(75.0)
        lo, hi = s["loop"].min(axis=0), s["loop"].max(axis=0)
        assert float(lo[1]) == pytest.approx(0.0) and float(hi[1]) == pytest.approx(75.0)


def test_the_slots_of_the_two_sets_line_up():
    made = insert(cols=3, rows=2)
    a, b1, b2 = made["strips"]
    # the long set is slotted from the top, the short one from the bottom
    assert all(slot["top"] for slot in a["slots"])
    assert all(not slot["top"] for slot in b1["slots"] + b2["slots"])
    for s in made["strips"]:
        for slot in s["slots"]:
            assert slot["width"] == pytest.approx(T + FIT)
            assert slot["depth"] == pytest.approx(0.5 * 55.0 + 0.5 * FIT)
    # the A strip is slotted where the B strips cross it, and the other way round
    assert [slot["u"] for slot in a["slots"]] == pytest.approx([b["at"] for b in (b1, b2)])
    assert [list(slot["at"]) for slot in a["slots"]] == [
        [b["at"], a["at"]] for b in (b1, b2)]
    for b in (b1, b2):
        assert [slot["u"] for slot in b["slots"]] == pytest.approx([a["at"]])
        assert [list(slot["at"]) for slot in b["slots"]] == [[b["at"], a["at"]]]


def test_the_slot_is_a_notch_in_the_edge_and_not_a_hole():
    made = insert(cols=3, rows=2, finger_notch=False)
    for s in made["strips"]:
        assert len(s["loop"]) >= 3
        lo, hi = s["loop"].min(axis=0), s["loop"].max(axis=0)
        assert float(lo[0]) == pytest.approx(0.0)
        assert float(hi[0]) == pytest.approx(s["length"])
        # a plain rectangle of the strip is bigger: the slots are cut out of it
        assert polygon_area(s["loop"]) < s["length"] * s["height"]


# ------------------------------------------------------------------ the joint in 3D

def test_the_strips_do_not_touch_and_every_crossing_is_filled():
    made = insert(cols=3, rows=2, finger_notch=False)
    mans = boxgen.panels_to_manifolds(made["panels"])
    assert len(mans) == len(made["strips"])
    for i in range(len(mans)):
        for j in range(i + 1, len(mans)):
            assert (mans[i] ^ mans[j]).volume() < 1.0, f"strips {i} and {j} overlap"
    h = made["height"]
    for a in of_set(made, "A"):
        for b in of_set(made, "B"):
            ia = made["strips"].index(a)
            ib = made["strips"].index(b)
            both = mf.Manifold.batch_boolean([mans[ia], mans[ib]], mf.OpType.Add)
            column = mf.Manifold.cube([T, T, h]).translate(
                [b["at"] - 0.5 * T, a["at"] - 0.5 * T, 0.0])
            got = both ^ column
            assert got.bounding_box()[5] == pytest.approx(h)        # the full height
            assert got.volume() == pytest.approx(T * T * h, abs=T * T * FIT + 0.01)


def test_the_frame_joins_up_too():
    made = insert(cols=4, rows=3, frame=True, finger_notch=False)
    mans = boxgen.panels_to_manifolds(made["panels"])
    worst = 0.0
    for i in range(len(mans)):
        for j in range(i + 1, len(mans)):
            worst = max(worst, (mans[i] ^ mans[j]).volume())
    assert worst < 1.0


# ------------------------------------------------------------------ the compartments

def test_the_compartments_are_equal_when_you_say_nothing():
    made = insert(cols=3, rows=2)
    xs = sorted({(round(x0, 6), round(x1, 6)) for x0, _y0, x1, _y1 in made["compartments"]})
    ys = sorted({(round(y0, 6), round(y1, 6)) for _x0, y0, _x1, y1 in made["compartments"]})
    # 300 by 200 inside, less 1 mm of clearance on every side and the strips between them
    assert len(xs) == 3 and len(ys) == 2
    for x0, x1 in xs:
        assert x1 - x0 == pytest.approx((298.0 - 2 * T) / 3.0, abs=0.01)
    for y0, y1 in ys:
        assert y1 - y0 == pytest.approx((198.0 - T) / 2.0, abs=0.01)
    assert len(made["compartments"]) == 6


def test_the_sizes_you_type_are_taken_and_a_zero_is_the_rest():
    made = insert(cols=3, rows=2, col_sizes=[60.0, 0.0, 0.0])
    xs = sorted({(round(x0, 6), round(x1, 6)) for x0, _y0, x1, _y1 in made["compartments"]})
    assert [x1 - x0 for x0, x1 in xs] == pytest.approx([60.0, 116.0, 116.0], abs=0.01)
    made = insert(cols=3, rows=2, col_sizes=[60.0, 70.0, 0.0], row_sizes=[50.0, 0.0])
    ys = sorted({(round(y0, 6), round(y1, 6)) for _x0, y0, _x1, y1 in made["compartments"]})
    assert [y1 - y0 for y0, y1 in ys] == pytest.approx([50.0, 145.0], abs=0.01)


def test_sizes_that_do_not_add_up_say_what_the_insert_is():
    with pytest.raises(ValueError) as got:
        insert(cols=3, rows=2, col_sizes=[60.0, 70.0, 80.0])
    text = str(got.value)
    assert "216 mm" in text and "298 mm" in text, text      # what they add up to, and the insert
    with pytest.raises(ValueError) as got:
        insert(cols=3, rows=2, col_sizes=[200.0, 200.0, 0.0])
    assert "298 mm" in str(got.value)
    with pytest.raises(ValueError):
        egg_crate.parse_sizes("60, bla")


# ------------------------------------------------------------------ the finger notches

def test_a_finger_notch_in_every_compartment_wider_than_forty():
    made = insert(cols=3, rows=2)
    spans = made["compartments"]
    for s in made["strips"]:
        assert s["notches"], "a strip of 97 mm compartments has no notch"
        for notch in s["notches"]:
            assert notch["width"] == pytest.approx(25.0)
            assert notch["depth"] == pytest.approx(0.3 * 55.0)
            assert notch["top"]
            # the middle of the notch lies in the middle of its compartment span
            along = notch["at"][0] if s["axis"] == "x" else notch["at"][1]
            assert any(x0 < along < x1 for x0, _y0, x1, _y1 in spans)
            # and it is cut out of the top edge of the strip
            mid = notch["u"]
            top = s["loop"][np.isclose(s["loop"][:, 1], s["height"])]
            assert not np.any(np.abs(top[:, 0] - mid) < 0.5 * notch["width"] - 1e-9)
            deep = s["loop"][np.isclose(s["loop"][:, 1], s["height"] - notch["depth"])]
            assert np.any(np.isclose(deep[:, 0], mid))
        # one in every compartment along the strip: three columns, two rows
        assert len(s["notches"]) == (3 if s["axis"] == "x" else 2)


def test_a_narrow_compartment_gets_no_notch_and_you_can_have_them_all():
    made = insert(cols=8, rows=2, finger_notch=False)
    assert all(not s["notches"] for s in made["strips"])
    made = insert(cols=3, rows=2)
    assert all(s["notches"] for s in made["strips"])
    # eight columns of 34 mm are narrower than 40 mm, so they get none either
    narrow = insert(cols=8, rows=2)
    for s in narrow["strips"]:
        assert all(n["width"] == pytest.approx(25.0) for n in s["notches"])
        spans = [x1 - x0 for x0, _y0, x1, _y1 in narrow["compartments"]]
        assert len(s["notches"]) == (sum(1 for w in spans if w > 40.0)
                                     if s["axis"] == "x" else 2)


# ------------------------------------------------------------------ the frame

def test_the_frame_puts_four_more_strips_around_the_compartments():
    plain = insert(cols=3, rows=2)
    framed = insert(cols=3, rows=2, frame=True)
    assert len(framed["strips"]) == len(plain["strips"]) + 4
    assert [s["name"] for s in framed["strips"]] == ["A1", "A2", "A3", "B1", "B2", "B3", "B4"]
    w, d = framed["outer"]
    for s in framed["strips"]:
        span = w if s["axis"] == "x" else d
        # the strips run the outer size plus two sheet thicknesses at both ends, so they
        # stick out 2t beyond the frame and every slot keeps 2t to the end of the strip
        assert s["length"] == pytest.approx(span + 4 * T)
        assert s["start"] == pytest.approx(-2 * T) and s["end"] == pytest.approx(span + 2 * T)
        for slot in s["slots"]:
            assert slot["u"] - s["start"] >= 2 * T
            assert slot["u"] - 0.5 * slot["width"] - s["start"] >= 2 * T - FIT / 2 - 1e-9
    # and the compartments now lie inside the frame
    for x0, y0, x1, y1 in framed["compartments"]:
        assert x0 >= T - 1e-9 and y0 >= T - 1e-9
        assert x1 <= w - T + 1e-9 and y1 <= d - T + 1e-9


# ------------------------------------------------------------------ what it refuses

def test_the_insert_refuses_what_it_cannot_cut():
    with pytest.raises(ValueError) as got:
        insert(cols=1, rows=1)
    assert "nothing to divide" in str(got.value)
    with pytest.raises(ValueError) as got:
        insert(width=30.0)
    assert "40" in str(got.value) and "1000" in str(got.value)
    with pytest.raises(ValueError):
        insert(depth=1200.0)
    with pytest.raises(ValueError):
        insert(height=10.0)
    with pytest.raises(ValueError):
        insert(height=400.0)
    with pytest.raises(ValueError):
        insert(cols=21)
    with pytest.raises(ValueError):
        insert(rows=0)
    with pytest.raises(ValueError) as got:
        insert(t=12.0)
    assert "10" in str(got.value)
    with pytest.raises(ValueError) as got:
        insert(t=0.5)
    assert "1" in str(got.value)
    with pytest.raises(ValueError) as got:
        insert(cols=3, rows=2, col_sizes=[4.0, 0.0, 0.0])
    assert "8" in str(got.value)                     # the sheet plus 5 mm
    with pytest.raises(ValueError):
        insert(cols=3, rows=2, col_sizes=[60.0, 70.0])


# ------------------------------------------------------------------ in the window

def test_the_drawer_dividers_follow_the_interlocking_slices_in_the_laser_menu(win):
    labels = menu_labels(win, "Laser and Mill")
    assert labels.index("Drawer Dividers") == labels.index("Interlocking Slices") + 1


def test_the_command_puts_the_strips_on_the_worksheet_in_one_undo_step(win, monkeypatch):
    seen = {}

    def fill(dlg):
        seen["title"] = dlg.windowTitle()
        seen["start"] = (dlg.width.value(), dlg.depth.value(), dlg.height.value(),
                         dlg.cols.value(), dlg.rows.value(), dlg.col_sizes.text(),
                         dlg.thickness.value(), dlg.frame.isChecked(),
                         dlg.notch.isChecked(), dlg.names.isChecked())
        dlg.notch.setChecked(False)
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    sheet = win.doc.sheet
    before = list(sheet.paths)
    steps = len(win.doc.undo_stack)
    added = win.drawer_dividers_dialog()
    assert seen["title"] == "Drawer Dividers"
    assert seen["start"] == (300.0, 200.0, 60.0, 3, 2, "", 3.0, False, True, False)
    assert added, "the command added nothing"
    assert len(win.doc.undo_stack) == steps + 1, "the strips are not one undo step"
    cut = sheet.default_layer("cut")
    cut_paths = [p for p in added if p.layer == cut]
    made = egg_crate.dividers(300.0, 200.0, 60.0, cols=3, rows=2, t=3.0, finger_notch=False)
    assert len(cut_paths) == len(made["strips"]), "not every strip is on the cut layer"
    for p in cut_paths:
        assert len(p.pts) > 4, "a strip without its slots"
    assert all(p in win.sheet_view.selected_paths() for p in added), "nothing is selected"
    assert "3 strips" in win.hint.text()
    win.doc.undo()
    assert win.doc.sheet.paths == before, "one undo step does not undo all"


def test_the_names_go_on_the_engrave_layer_when_you_ask_for_them(win, monkeypatch):
    def fill(dlg):
        dlg.names.setChecked(True)
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    sheet = win.doc.sheet
    empty = sheet.bounds()
    added = win.drawer_dividers_dialog()
    engrave = sheet.default_layer("engrave")
    names = [p for p in added if p.layer == engrave]
    made = egg_crate.dividers(300.0, 200.0, 60.0, cols=3, rows=2, t=3.0)
    assert names, "the names are not on the engrave layer"
    # every strip has its name, and it stands on its own place on the worksheet
    assert {p.src for p in names} == set(range(1, len(made["strips"]) + 1))
    shift = (np.array([float(empty[2]) + max(0.0, float(sheet.sheet_gap or 0.0)),
                       float(empty[1])]) if empty is not None else np.zeros(2))
    for (_name, point) in made["labels"]:
        here = np.asarray(point, dtype=float) + shift
        near = [p for p in names
                if np.linalg.norm(np.asarray(p.pts, dtype=float).mean(axis=0) - here) < 25.0]
        assert near, f"no name at {tuple(here)}"


def test_the_settings_come_back(win, monkeypatch):
    seen = {}

    def fill(dlg):
        dlg.width.setValue(420.0)
        dlg.depth.setValue(300.0)
        dlg.height.setValue(90.0)
        dlg.cols.setValue(4)
        dlg.rows.setValue(3)
        dlg.col_sizes.setText("60, 0, 0, 0")
        dlg.row_sizes.setText("70, 0")
        dlg.thickness.setValue(6.0)
        dlg.fit.setValue(0.3)
        dlg.clearance.setValue(2.0)
        dlg.frame.setChecked(True)
        dlg.notch.setChecked(False)
        dlg.names.setChecked(True)
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.drawer_dividers_dialog()
    s = app_module.Settings()
    assert s.eggcrate_w == 420.0 and s.eggcrate_d == 300.0 and s.eggcrate_h == 90.0
    assert s.eggcrate_cols == 4 and s.eggcrate_rows == 3
    assert s.eggcrate_col_sizes == "60, 0, 0, 0" and s.eggcrate_row_sizes == "70, 0"
    assert s.eggcrate_t == 6.0 and s.eggcrate_fit == 0.3 and s.eggcrate_clearance == 2.0
    assert s.eggcrate_frame is True and s.eggcrate_notch is False and s.eggcrate_names is True

    def look(dlg):
        seen["start"] = (dlg.width.value(), dlg.depth.value(), dlg.height.value(),
                         dlg.cols.value(), dlg.rows.value(), dlg.col_sizes.text(),
                         dlg.row_sizes.text(), dlg.thickness.value(), dlg.fit.value(),
                         dlg.clearance.value(), dlg.frame.isChecked(),
                         dlg.notch.isChecked(), dlg.names.isChecked())
        return QDialog.Rejected

    monkeypatch.setattr(app_module.QDialog, "exec", look)
    assert win.drawer_dividers_dialog() is None
    assert seen["start"] == (420.0, 300.0, 90.0, 4, 3, "60, 0, 0, 0", "70, 0", 6.0, 0.3, 2.0,
                             True, False, True), seen


def mm(value):
    """A length the way the dialog writes it, in the locale of this computer."""
    return QLocale().toString(float(value), "f", 1)


def test_the_dialog_says_how_many_strips_and_how_small_the_compartments(win):
    dlg = DrawerDividersDialog(win)
    assert dlg.note.text() == f"3 strips, compartments {mm(292 / 3)} x {mm(97.5)} mm"
    assert dlg.buttons.button(QDialogButtonBox.Ok).isEnabled()
    dlg.cols.setValue(4)
    assert dlg.note.text() == f"4 strips, compartments {mm(289 / 4)} x {mm(97.5)} mm"
    dlg.frame.setChecked(True)
    assert dlg.note.text() == f"8 strips, compartments {mm(283 / 4)} x {mm(94.5)} mm"


def test_the_dialog_shows_what_is_wrong(win):
    from volura import theme
    dlg = DrawerDividersDialog(win)
    dlg.rows.setValue(1)
    dlg.cols.setValue(1)
    assert "nothing to divide" in dlg.note.text()
    assert theme.color("invalid") in dlg.note.styleSheet()
    assert not dlg.buttons.button(QDialogButtonBox.Ok).isEnabled()
    dlg.col_sizes.setText("60, 70, 80")
    dlg.cols.setValue(3)
    assert "298 mm" in dlg.note.text()
    dlg.col_sizes.setText("bla")
    assert "millimetres" in dlg.note.text()


def test_the_preview_draws_the_compartments_and_the_strips(win):
    dlg = DrawerDividersDialog(win)
    dlg.show()
    QCoreApplication.processEvents()
    img = dlg.preview.grab().toImage()
    a = np.frombuffer(img.bits(), dtype=np.uint8).reshape(img.height(), img.width(), 4)
    dark = np.count_nonzero(a[:, :, :3].min(axis=2) < 200)
    assert dark > 500, "the preview drew none"