"""Name trains: a toy train of a name for the laser or the mill.

`volura.name_train` turns a name into a locomotive and one wagon per letter, every one of
them flat parts of one sheet: a base plate, the letter standing in it on two tabs, two side
plates tabbed into the base and four wheels on two dowels, with a hook at the back and an
eye at the front. The command lays every part, with the slots of its joints, side by side on
the cut layer in one undo step.

The letters come from `fonts.text_loops` under a QApplication, but the tests here use
rectangles of their own: CI runs Linux with other font metrics, so no test compares glyph
points.

Run with:  python -m pytest tests/test_name_train.py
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
from volura import boxgen, fonts, name_train  # noqa: E402
from volura.sheet_dialogs import NameTrainDialog, name_train_letters  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

H, T, WHEEL, AXLE, FIT = 50.0, 4.0, 20.0, 4.2, 0.1
NAME = "EMMA"
PER_UNIT = 8                    # the letter, the base, two side plates and four wheels


def rect(x0, y0, x1, y1):
    """A rectangle as a closed loop, counter-clockwise."""
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)


def letters(ch, height):
    """One bar per letter: the fake font CI has, a rectangle for every letter and a stem with
    a dot clear of it for "i", so a letter that falls apart has to be bridged."""
    h = float(height)
    w = 0.5 * h
    if ch == "i":
        return [rect(0.3 * w, 0.0, 0.7 * w, 0.7 * h), rect(0.0, 0.8 * h, w, h)]
    return [rect(0.0, 0.0, w, h)]


def train(**kw):
    """A train with the defaults of the dialog and the fake letters."""
    kw.setdefault("name", NAME)
    kw.setdefault("letter_h", H)
    kw.setdefault("t", T)
    kw.setdefault("wheel_d", WHEEL)
    kw.setdefault("axle_d", AXLE)
    kw.setdefault("fit", FIT)
    kw.setdefault("letters", letters)
    return name_train.name_train(**kw)


def bbox(loops) -> tuple:
    """(low, high) of the loops."""
    pts = np.vstack([np.asarray(q, dtype=float) for q in loops])
    return pts.min(axis=0), pts.max(axis=0)


def bbox3d(man) -> tuple:
    """(low, high) of a manifold, in millimetres."""
    pts = np.asarray(man.to_mesh().vert_properties, dtype=float)
    return pts.min(axis=0), pts.max(axis=0)


def overlap(a, b) -> float:
    """The volume two manifolds share, in mm3."""
    return float(mf.Manifold.batch_boolean([a, b], mf.OpType.Intersect).volume())


def tabs_of(loop) -> list:
    """The (x0, x1) spans of the tabs of a part that hangs below its bottom edge."""
    pts = np.asarray(loop, dtype=float)
    xs = sorted({round(float(x), 6) for x in pts[pts[:, 1] < -1e-9, 0]})
    return list(zip(xs[0::2], xs[1::2]))


def slots_of(base, depth, height, middle=None) -> list:
    """The slots of a base of the given height, as (low, high): the ones on the middle line
    of the plate when `middle` is True, the ones beside it when it is False."""
    out = []
    for q in base[1:]:
        lo, hi = bbox([q])
        if abs(float(hi[1] - lo[1]) - float(height)) > 1e-6:
            continue
        mid = 0.5 * (float(lo[1]) + float(hi[1]))
        if (abs(mid - 0.5 * float(depth)) < 1e-6) == bool(middle):
            out.append((lo, hi))
    return out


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
    w.settings.nametrain_name = NAME
    w.settings.nametrain_family = ""
    w.settings.nametrain_bold = False
    w.settings.nametrain_h = H
    w.settings.nametrain_t = T
    w.settings.nametrain_wheel = WHEEL
    w.settings.nametrain_axle = AXLE
    w.settings.nametrain_fit = FIT
    yield w
    w.doc.dirty = False
    w.close()


# ------------------------------------------------------------------ the parts

def test_emma_is_a_locomotive_and_four_wagons_of_eight_parts_each():
    made = train()
    assert made["wagons"] == 4
    assert len(made["parts"]) == PER_UNIT * (made["wagons"] + 1) == 40
    assert [p["name"] for p in made["parts"][:PER_UNIT]] == \
        ["Locomotive", "Base plate", "Side 1", "Side 2",
         "Wheel 1", "Wheel 2", "Wheel 3", "Wheel 4"]
    for i in range(PER_UNIT, len(made["parts"]), PER_UNIT):
        assert made["parts"][i]["name"] == f"Wagon {i // PER_UNIT}"
    assert len(made["panels"]) == len(made["parts"]), "every part has a place in 3D"
    assert made["t"] == pytest.approx(T)
    assert len(made["lengths"]) == made["wagons"] + 1


def test_the_spaces_of_a_name_are_left_out():
    assert train(name="E M M A")["wagons"] == 4
    with pytest.raises(ValueError, match="needs a name"):
        train(name="   ")
    with pytest.raises(ValueError, match="needs a name"):
        train(name=None)


def test_a_letter_that_falls_apart_is_bridged_into_one_piece():
    loops, _width = name_train.letter("i", H, T, letters)
    assert len(loops) == 1, "the dot of an i hangs clear of its stem: the bridge joins them"
    pts = np.asarray(loops[0], dtype=float)
    assert float(pts[:, 1].max()) == pytest.approx(H), "the letter is as tall as it may be"
    assert float(pts[:, 1].min()) == pytest.approx(-T), "and its tabs hang as deep as the sheet"
    # two pieces that touch nowhere are a letter that would fall out of its wagon
    with pytest.raises(ValueError, match="not one piece"):
        name_train._solid([rect(0.0, 0.0, 10.0, 10.0), rect(20.0, 0.0, 30.0, 10.0)], "x")


def test_a_letter_that_draws_nothing_is_an_error():
    with pytest.raises(ValueError, match="draws nothing"):
        train(letters=lambda ch, height: [])
    with pytest.raises(ValueError, match="draws nothing"):
        train(letters=lambda ch, height: [rect(0.0, 0.0, 0.0, 0.0)])


def test_every_tab_of_the_letter_is_its_slot_in_the_base_plus_the_fit():
    made = train()
    letter = made["parts"][PER_UNIT]["cut"][0]              # the letter of wagon 1
    base = made["parts"][PER_UNIT + 1]["cut"]               # and the base that holds it
    depth = float(bbox([base[0]])[1][1])
    slots = slots_of(base, depth, T + FIT, middle=True)
    tabs = tabs_of(letter)
    assert len(slots) == len(tabs) == 2, "two tabs, two slots on the middle line"
    for (x0, x1), (lo, hi) in zip(tabs, slots):
        assert float(x1 - x0) == pytest.approx(name_train.TAB_W)
        assert float(hi[0] - lo[0]) == pytest.approx(name_train.TAB_W + FIT)
        assert float(hi[1] - lo[1]) == pytest.approx(T + FIT)
    # the tabs stand at the same parts of the width of the letter as the slots of its base
    width = float(bbox([letter])[1][0])
    for part, (x0, x1) in zip(name_train.TAB_PARTS, tabs):
        assert 0.5 * (x0 + x1) == pytest.approx(part * width)


def test_the_side_plates_tab_into_the_slots_of_the_base():
    made = train()
    side = made["parts"][PER_UNIT + 2]["cut"]               # side 1 of wagon 1
    base = made["parts"][PER_UNIT + 1]["cut"]
    length = made["lengths"][1]
    depth = float(bbox([base[0]])[1][1])
    pts = np.asarray(side[0], dtype=float)
    body_top = float(pts[pts[:, 0] < 0.05 * length, 1].max())
    xs = sorted({round(float(x), 6) for x in pts[pts[:, 1] > body_top + 1e-9, 0]})
    tabs = list(zip(xs[0::2], xs[1::2]))
    assert len(tabs) == 2, "two tabs on top of the plate"
    slots = slots_of(base, depth, T + FIT, middle=False)
    assert len(slots) == 4, "two slots for each of the two side plates"
    for x0, x1 in tabs:
        assert float(x1 - x0) == pytest.approx(name_train.TAB_W)
        near = [s for s in slots if float(s[0][0]) == pytest.approx(x0 - 0.5 * FIT, abs=1e-6)]
        assert len(near) == 2, "a slot near each long edge of the base"
        for lo, hi in near:
            assert float(hi[0] - lo[0]) == pytest.approx(name_train.TAB_W + FIT)
            assert float(hi[1] - lo[1]) == pytest.approx(T + FIT)
    for part, (x0, x1) in zip(name_train.SIDE_TAB_PARTS, tabs):
        assert 0.5 * (x0 + x1) == pytest.approx(part * length)


def test_the_wheels_turn_on_the_axles_of_the_side_plates():
    made = train()
    length = made["lengths"][0]
    side = made["parts"][2]["cut"]                          # side 1 of the locomotive
    wheel = made["parts"][4]["cut"]                         # wheel 1 of the locomotive
    assert len(side) == 3, "the outline and the two axle holes"
    assert len(wheel) == 2, "the disc and the hole the dowel turns in"
    lo, hi = bbox([wheel[1]])
    assert float(hi[0] - lo[0]) == pytest.approx(AXLE), "the hole is the dowel"
    assert float(hi[1] - lo[1]) == pytest.approx(AXLE)
    # the axle stands at the radius of the wheel above the bottom of the plate, so the wheel
    # touches the table and the base stays above it
    axle_y = 0.5 * AXLE + name_train.SIDE_DROP
    for q, cx in zip(side[1:], (0.25 * length, 0.75 * length)):
        lo, hi = bbox([q])
        assert float(hi[0] - lo[0]) == pytest.approx(AXLE)
        assert 0.5 * (float(lo[0]) + float(hi[0])) == pytest.approx(cx), "the quarter points"
        assert 0.5 * (float(lo[1]) + float(hi[1])) == pytest.approx(axle_y)
    # the same axle for both wheels of one side: the two holes stand on one height
    ys = [0.5 * (float(bbox([q])[0][1]) + float(bbox([q])[1][1])) for q in side[1:]]
    assert ys[0] == pytest.approx(ys[1])


# ------------------------------------------------------------------ the couplings

def test_the_hook_and_the_eye_of_two_wagons_face_each_other_across_a_small_gap():
    assert name_train.HOOK_W < name_train.EYE_D, "the tie passes the eye"
    made = train()
    hole = made["parts"][PER_UNIT + 1]["cut"][-1]           # the hole of the eye of wagon 1
    lo, hi = bbox([hole])
    assert float(hi[0] - lo[0]) == pytest.approx(name_train.EYE_D)
    assert float(hi[1] - lo[1]) == pytest.approx(name_train.EYE_D)
    mans = boxgen.panels_to_manifolds(made["panels"])
    a = bbox3d(mans[1])                                     # the base of the locomotive
    b = bbox3d(mans[PER_UNIT + 1])                          # the base of wagon 1
    gap = float(b[0][0] - a[1][0])
    assert name_train.COUPL_GAP - name_train.EYE_L - name_train.HOOK_L - 1e-6 <= gap <= 5.0, \
        "the hook of one base and the eye of the next face each other"
    assert overlap(mans[1], mans[PER_UNIT + 1]) < 1.0


# ------------------------------------------------------------------ in 3D

def test_the_train_stands_on_its_wheels_and_no_two_parts_overlap():
    made = train()
    mans = boxgen.panels_to_manifolds(made["panels"])
    assert len(mans) == len(made["parts"])
    for (i, a), (j, b) in itertools.combinations(list(enumerate(mans)), 2):
        assert overlap(a, b) < 1.0, f"parts {i} and {j} intersect"
    base_z = WHEEL + name_train.BASE_CLEAR
    side_z = 0.5 * WHEEL - 0.5 * AXLE - name_train.SIDE_DROP
    for i in range(0, len(mans), PER_UNIT):
        for k in (4, 5, 6, 7):
            lo, hi = bbox3d(mans[i + k])
            assert float(lo[2]) == pytest.approx(0.0), f"wheel {k} stands on the table"
            assert float(hi[2]) == pytest.approx(WHEEL)
        lo, hi = bbox3d(mans[i + 1])
        assert float(lo[2]) == pytest.approx(base_z), "the base clears the table by the wheels"
        assert float(hi[2]) == pytest.approx(base_z + T)
        for k in (2, 3):
            lo, hi = bbox3d(mans[i + k])
            assert float(lo[2]) == pytest.approx(side_z), "the side plate reaches below the base"
            assert float(hi[2]) == pytest.approx(base_z + T), "its tabs through the base"
        lo, hi = bbox3d(mans[i])
        assert float(lo[2]) == pytest.approx(base_z), "the letter stands on its base"
        assert float(hi[2]) == pytest.approx(base_z + T + H)


def test_the_wheels_stand_between_the_side_plates_and_touch_the_table():
    made = train(name="A")
    mans = boxgen.panels_to_manifolds(made["panels"])
    depth = float(bbox([made["parts"][1]["cut"][0]])[1][1])
    for i in range(4, 8):
        lo, hi = bbox3d(mans[i])
        assert float(lo[2]) == pytest.approx(0.0), "the wheel touches the table"
        assert float(hi[2] - lo[2]) == pytest.approx(WHEEL)
        assert float(lo[1]) >= name_train.SIDE_IN - 1e-6, "inboard of the side plates"
        assert float(hi[1]) <= depth - name_train.SIDE_IN + 1e-6


# ------------------------------------------------------------------ the numbers

@pytest.mark.parametrize("kw, match", [
    ({"name": ""}, "needs a name"),
    ({"name": "ABCDEFGHIJKLMNOP"}, "at most 12 wagons"),
    ({"letter_h": 200.0}, "between 25 and 150"),
    ({"letter_h": 10.0}, "between 25 and 150"),
    ({"t": 10.0}, "between 3 and 8"),
    ({"t": 2.0}, "between 3 and 8"),
    ({"wheel_d": 8.0}, "between 12 and 60"),
    ({"axle_d": 20.0}, "between 2 and 10"),
    ({"axle_d": 8.0}, "too thick"),
])
def test_the_numbers_outside_their_range_are_an_error(kw, match):
    with pytest.raises(ValueError, match=match):
        train(**kw)


def test_a_name_of_twelve_letters_is_the_longest_train():
    made = train(name="ABCDEFGHIJKL")
    assert made["wagons"] == 12
    assert len(made["parts"]) == PER_UNIT * 13


def test_the_base_is_deep_enough_for_a_thick_sheet():
    """A sheet of 8 mm leaves no room for the wheels between the side plates: the base grows
    deep enough that they still stand inboard of it."""
    thin = train(t=name_train.T_MIN)
    thick = train(t=name_train.T_MAX)
    d_thin = float(bbox([thin["parts"][1]["cut"][0]])[1][1])
    d_thick = float(bbox([thick["parts"][1]["cut"][0]])[1][1])
    assert d_thin == pytest.approx(name_train.BASE_D_DEFAULT)
    assert d_thick == pytest.approx(2.0 * (name_train.SIDE_IN + 2.0 * name_train.T_MAX) + 2.0)
    assert d_thick > d_thin


# ------------------------------------------------------------------ the row to cut

def test_the_layout_lays_every_part_side_by_side_on_the_bottom_line():
    made = train(name="AB")
    laid = name_train.layout(made)
    assert len(laid["cut"]) == sum(len(p["cut"]) for p in made["parts"])
    lo, hi = bbox(laid["cut"])
    assert float(lo[0]) == pytest.approx(0.0) and float(lo[1]) == pytest.approx(0.0)
    w, h = laid["size"]
    assert float(hi[0] - lo[0]) == pytest.approx(w)
    assert float(hi[1] - lo[1]) == pytest.approx(h)
    assert name_train.layout({"parts": []}) == {"cut": [], "size": (0.0, 0.0)}


def test_the_row_of_a_thin_sheet_is_no_longer_than_the_parts_ask_for():
    """The row is one part after another: its width is the sum of the parts and the gaps
    between them, and its height the tallest of them."""
    made = train(name="A")
    laid = name_train.layout(made)
    widths = []
    for part in made["parts"]:
        lo, hi = bbox(part["cut"])
        widths.append(float(hi[0] - lo[0]))
    assert laid["size"][0] == pytest.approx(sum(widths) + name_train.GAP * (len(widths) - 1))


# ------------------------------------------------------------------ in the window

def test_the_name_train_follows_the_key_rack_in_the_laser_menu(win):
    labels = menu_labels(win, "Laser and Mill")
    assert labels.index("Name Train") == labels.index("Key Rack") + 1


def fill_with(**kw):
    """Patch `exec` so the dialog is filled with `kw` and accepted: a number to the spin
    boxes, a string to the name field and True/False to the check box."""
    def fill(dlg):
        for name, value in kw.items():
            dial = getattr(dlg, name)
            if isinstance(value, bool):
                dial.setChecked(value)
            elif hasattr(dial, "setText"):
                dial.setText(str(value))
            else:
                dial.setValue(value)
        return QDialog.Accepted
    return fill


def test_the_command_lays_every_part_on_the_cut_layer_in_one_undo_step(win, monkeypatch):
    need_fonts()
    monkeypatch.setattr(app_module.QDialog, "exec", fill_with(name="Noor"))
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    b = win.doc.sheet.bounds()
    dx = float(b[2]) + max(0.0, float(win.doc.sheet.sheet_gap or 0.0)) if b is not None \
        else 0.0
    dy = float(b[1]) if b is not None else 0.0
    added = win.name_train_dialog()
    sheet = win.doc.sheet
    cut = sheet.default_layer("cut")
    assert added and len(win.doc.undo_stack) == steps + 1
    assert len(sheet.paths) == len(before) + len(added)
    made = name_train.name_train(name="Noor", letter_h=H, t=T, wheel_d=WHEEL, axle_d=AXLE,
                                 fit=FIT,
                                 letters=name_train_letters({"family": fonts.default_family()}))
    laid = name_train.layout(made)
    assert all(p.layer == cut for p in added), "every loop of every part is on the cut layer"
    assert len(added) == len(laid["cut"])
    assert all(p.closed and p.filled for p in added)
    assert all(p in win.sheet_view.selected_paths() for p in added)
    pts = np.vstack([np.asarray(p.pts, dtype=float) for p in added])
    assert float(pts[:, 0].min()) == pytest.approx(dx), "the train takes the free place"
    assert float(pts[:, 1].min()) == pytest.approx(dy)
    assert "4 wagons" in win.hint.text() and "40 parts" in win.hint.text()
    win.doc.undo()
    assert win.doc.sheet.paths == before, "the train is not one undo step"


def test_the_dialog_counts_the_parts_and_says_what_comes_out(win):
    need_fonts()
    dlg = NameTrainDialog(win)
    assert dlg.info.text() == "4 wagons, 40 parts"
    assert dlg.bb.button(QDialogButtonBox.Ok).isEnabled()
    dlg.name.setText("AB")
    assert dlg.info.text() == "2 wagons, 24 parts"
    dlg.name.setText("")
    assert "needs a name" in dlg.info.text()
    assert not dlg.bb.button(QDialogButtonBox.Ok).isEnabled()
    dlg.name.setText(NAME)
    dlg.axle.setValue(8.0)
    assert "too thick" in dlg.info.text()
    assert not dlg.bb.button(QDialogButtonBox.Ok).isEnabled()


def test_the_dialog_starts_at_the_last_values_and_remembers_the_new_ones(win, monkeypatch):
    need_fonts()
    seen = {}

    def fill(dlg):
        seen["title"] = dlg.windowTitle()
        seen["start"] = (dlg.name.text(), dlg.bold.isChecked(), dlg.height.value(),
                         dlg.thickness.value(), dlg.wheel.value(), dlg.axle.value(),
                         dlg.fit.value())
        dlg.name.setText("Noor")
        dlg.bold.setChecked(True)
        dlg.height.setValue(80.0)
        dlg.thickness.setValue(6.0)
        dlg.wheel.setValue(30.0)
        dlg.axle.setValue(6.0)
        dlg.fit.setValue(0.25)
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.settings.nametrain_h = 60.0
    win.settings.nametrain_t = 5.0
    win.settings.nametrain_wheel = 24.0
    win.settings.nametrain_axle = 5.0
    win.settings.nametrain_fit = 0.15
    win.name_train_dialog()
    assert seen["title"] == "Name Train"
    assert seen["start"] == (NAME, False, pytest.approx(60.0), pytest.approx(5.0),
                             pytest.approx(24.0), pytest.approx(5.0), pytest.approx(0.15))
    assert win.settings.nametrain_name == "Noor"
    assert win.settings.nametrain_bold is True
    assert win.settings.nametrain_h == pytest.approx(80.0)
    assert win.settings.nametrain_t == pytest.approx(6.0)
    assert win.settings.nametrain_wheel == pytest.approx(30.0)
    assert win.settings.nametrain_axle == pytest.approx(6.0)
    assert win.settings.nametrain_fit == pytest.approx(0.25)
    s = app_module.Settings()
    assert s.nametrain_wheel == pytest.approx(30.0), "the settings are saved"
    dlg = NameTrainDialog(win)
    assert dlg.name.text() == "Noor", "the name comes back on the next dialog"
    assert dlg.bold.isChecked()
    assert dlg.height.value() == pytest.approx(80.0)