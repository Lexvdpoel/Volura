"""Spice racks: a rack for spice jars that stand up, cut on the laser or milled.

`volura.spice_rack` draws a rack of shelves for jars that stand up: two side panels hold
the shelves and the rails, every shelf has a rail in front of it so a jar cannot slide
off, and with the stepped style every shelf sits half a jar further back. These tests
measure the shelves, the rails and the side panels, the rack in 3D with a jar on every
shelf, the step and the wall, what the rack refuses, and the command end to end: the
dialog, the parts on the worksheet in one undo step and the settings that come back.

Run with:  python -m pytest tests/test_spice_rack.py
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import manifold3d as mf  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication, QLocale  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QMenu  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import boxgen, spice_rack, wine_rack  # noqa: E402
from volura.sheet_dialogs import SpiceRackDialog  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

T = 6.0
FIT = 0.1
JAR_D = 50.0
JAR_H = 100.0
RAIL = 25.0
PITCH = JAR_H + 25.0 + 10.0 + T        # one shelf, with room to lift a jar over the rail
INNER = 5 * (JAR_D + 4.0)              # the shelves between the two side panels
SHELF_D = JAR_D + 6.0                  # the shelf of a jar with room around it
SIDE_D = SHELF_D + 2 * T                # the side panels: the rail, the shelf, a sheet
HIGH = 3 * PITCH + T                   # the side panels hold three shelves


@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()            # handle the deferred initial view now
    w.resize(900, 600)
    w.settings.spicerack_cols = 5
    w.settings.spicerack_rows = 3
    w.settings.spicerack_jar_d = JAR_D
    w.settings.spicerack_jar_h = JAR_H
    w.settings.spicerack_t = T
    w.settings.spicerack_rail = RAIL
    w.settings.spicerack_style = "straight"
    w.settings.spicerack_wall = False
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


def rack(**kw):
    """A rack of 5 by 3 jars, unless a test says otherwise."""
    kw.setdefault("t", T)
    return spice_rack.spice_rack(**kw)


def of_kind(made, kind):
    """The panels of one kind, in the order of the rack."""
    return [p for p in made["panels"] if str(p.name) == kind]


def placed(panel):
    """The contour of a panel in the world of the 3D model."""
    return np.asarray(panel.placed(), dtype=float)


# ------------------------------------------------------------------ the parts

def test_the_default_rack_has_two_sides_three_shelves_three_rails_and_no_back():
    made = rack()
    sides = of_kind(made, spice_rack.PANEL_LABELS["side"])
    shelves = of_kind(made, spice_rack.PANEL_LABELS["shelf"])
    rails = of_kind(made, spice_rack.PANEL_LABELS["rail"])
    backs = of_kind(made, spice_rack.PANEL_LABELS["back"])
    assert len(sides) == 2 and len(shelves) == 3 and len(rails) == 3 and not backs
    assert len(made["panels"]) == 8
    assert made["jars"] == 15
    w, d, h = made["size"]
    assert (w, d, h) == pytest.approx((INNER + 2 * T, SIDE_D, HIGH))
    assert made["note"]


def test_the_formulas_hold_for_every_shape():
    for rows in (1, 4):
        for style in ("straight", "step"):
            made = rack(rows=rows, style=style, wall=True)
            step = JAR_D / 2.0 if style == "step" else 0.0
            w, d, h = made["size"]
            assert w == pytest.approx(INNER + 2 * T)
            assert d == pytest.approx((rows - 1) * step + SIDE_D)
            assert h == pytest.approx(rows * PITCH + T)
            assert made["jars"] == 5 * rows
            backs = of_kind(made, spice_rack.PANEL_LABELS["back"])
            assert len(backs) == 1 and len(backs[0].holes) == 2


# ------------------------------------------------------------------ the jars fit

def test_a_jar_fits_on_every_shelf_without_touching_a_panel():
    made = rack()
    # the space between the side panels is room for every jar, side by side: the contour
    # of a side panel lies on its inner face, so the left inner face is a sheet on
    left = placed(of_kind(made, spice_rack.PANEL_LABELS["side"])[0])
    right = placed(of_kind(made, spice_rack.PANEL_LABELS["side"])[1])
    assert left[:, 0].min() == pytest.approx(-T)
    gap = float(right[:, 0].min()) - (float(left[:, 0].max()) + T)
    assert gap == pytest.approx(INNER)
    assert gap >= 5 * JAR_D
    mans = boxgen.panels_to_manifolds(made["panels"])
    worst = 0.0
    for k in range(3):
        zk = T + k * PITCH
        # the shelf above the jar clears it, with room to lift it over the rail
        assert PITCH - T >= JAR_H
        for j in range(5):
            x = (j + 0.5) * (JAR_D + 4.0)
            y = T + 0.5 * SHELF_D
            jar = mf.Manifold.cylinder(JAR_H, 0.5 * JAR_D, circular_segments=64) \
                .translate([x, y, zk + T])
            for panel, man in zip(made["panels"], mans):
                got = (jar ^ man).volume()
                worst = max(worst, got)
                assert got < 0.5, f"the jar of shelf {k} slot {j} touches {panel.name}"
    assert worst == pytest.approx(0.0, abs=0.5)


def test_every_rail_stands_on_its_shelf_and_is_rail_high():
    made = rack()
    shelves = of_kind(made, spice_rack.PANEL_LABELS["shelf"])
    rails = of_kind(made, spice_rack.PANEL_LABELS["rail"])
    for shelf, rail in zip(shelves, rails):
        q, r = placed(shelf), placed(rail)
        # the top of the shelf is a sheet above its contour, the bottom of the rail is
        # there: no gap a jar could slip under
        top = float(q[:, 2].max()) + T
        assert float(r[:, 2].min()) - top < 0.5
        # and the top of the rail is `rail` above the shelf
        assert float(r[:, 2].max()) - top == pytest.approx(RAIL)
        # the rail is in front of the shelf: its back face on the front face of the shelf,
        # its front face flush with the front of the side panels
        assert float(r[:, 1].min()) == pytest.approx(float(q[:, 1].min()))
        assert float(r[:, 1].min()) - T == pytest.approx(0.0)


# ------------------------------------------------------------------ the step

def test_the_step_style_puts_every_shelf_half_a_jar_further_back():
    made = rack(style="step")
    shelves = of_kind(made, spice_rack.PANEL_LABELS["shelf"])
    for below, above in zip(shelves, shelves[1:]):
        y0 = float(placed(above)[:, 1].min()) - float(placed(below)[:, 1].min())
        assert y0 == pytest.approx(0.5 * JAR_D)
    # the side panels are a staircase: more corners than the four of a rectangle
    for side in of_kind(made, spice_rack.PANEL_LABELS["side"]):
        q = placed(side)
        assert len(side.points) > 4
        assert float(q[:, 1].max()) == pytest.approx(2 * 0.5 * JAR_D + SIDE_D)


# ------------------------------------------------------------------ the wall

def test_the_wall_style_hangs_the_rack_on_two_keyholes():
    made = rack(wall=True)
    backs = of_kind(made, spice_rack.PANEL_LABELS["back"])
    assert len(backs) == 1
    back = backs[0]
    assert len(back.holes) == 2
    back_h = min(JAR_H + RAIL, PITCH - 2 * T - FIT)
    for hole in back.holes:
        q = np.asarray(hole, dtype=float)
        # a keyhole: a circle for the head of the screw with a slot up from it
        assert float(q[:, 0].max() - q[:, 0].min()) == pytest.approx(wine_rack.KEYHOLE_D,
                                                                     abs=0.05)
        assert float(q[:, 1].max()) == pytest.approx(0.5 * back_h + wine_rack.KEYHOLE_L,
                                                     abs=0.05)
        assert float(q[:, 1].min()) == pytest.approx(0.5 * back_h - 0.5 * wine_rack.KEYHOLE_D,
                                                     abs=0.05)
        # it stands in the margin of the board, at its two ends
        lo, hi = float(q[:, 0].min()), float(q[:, 0].max())
        assert (lo >= 0.0 and hi <= wine_rack.MARGIN) or \
            (lo >= INNER - wine_rack.MARGIN and hi <= INNER)
    mans = boxgen.panels_to_manifolds(made["panels"])
    for i in range(len(mans)):
        for j in range(i + 1, len(mans)):
            assert (mans[i] ^ mans[j]).volume() < 1.0


# ------------------------------------------------------------------ in 3D

def test_the_parts_do_not_touch_each_other():
    made = rack(style="step", wall=True)
    mans = boxgen.panels_to_manifolds(made["panels"])
    assert len(mans) == len(made["panels"])
    for i in range(len(mans)):
        for j in range(i + 1, len(mans)):
            assert (mans[i] ^ mans[j]).volume() < 1.0, f"panels {i} and {j} overlap"


def test_every_tab_comes_out_flush_with_the_outer_face_of_the_side():
    made = rack(style="step", wall=True)
    sides = of_kind(made, spice_rack.PANEL_LABELS["side"])
    # the contour of a side panel lies on its inner face, so the outer face of the one
    # on the right is a sheet thickness further on
    left_outer = float(placed(sides[0])[:, 0].min())
    right_outer = float(placed(sides[1])[:, 0].max()) + T
    assert (left_outer, right_outer) == pytest.approx((-T, INNER + T))
    for kind in ("shelf", "rail", "back"):
        for panel in of_kind(made, spice_rack.PANEL_LABELS[kind]):
            q = placed(panel)
            # the tabs on the two ends pass through the side panels and come out flush
            assert float(q[:, 0].min()) == pytest.approx(left_outer, abs=0.2)
            assert float(q[:, 0].max()) == pytest.approx(right_outer, abs=0.2)


# ------------------------------------------------------------------ what it refuses

def test_the_rack_refuses_what_it_cannot_cut():
    with pytest.raises(ValueError) as got:
        rack(cols=13)
    assert "12" in str(got.value)
    with pytest.raises(ValueError) as got:
        rack(rows=7)
    assert "6" in str(got.value)
    with pytest.raises(ValueError) as got:
        rack(jar_d=10.0)
    assert "25" in str(got.value)
    with pytest.raises(ValueError) as got:
        rack(jar_h=250.0)
    assert "200" in str(got.value)
    with pytest.raises(ValueError) as got:
        rack(t=20.0)
    assert "19" in str(got.value)
    # a rail higher than half a jar: the jar could not be lifted over it
    with pytest.raises(ValueError) as got:
        rack(rail=80.0)
    assert "50" in str(got.value)
    with pytest.raises(ValueError) as got:
        rack(rail=5.0)
    assert "10" in str(got.value)
    with pytest.raises(ValueError) as got:
        rack(style="round")
    assert "straight" in str(got.value)
    # twelve columns of fat jars are wider than a rack may be
    with pytest.raises(ValueError) as got:
        rack(cols=12, jar_d=100.0)
    assert "900" in str(got.value)
    # twelve columns of small ones are not
    assert rack(cols=12, jar_d=25.0)["jars"] == 36


def test_the_parts_lie_out_on_the_worksheet():
    made = rack(rows=2, wall=True)
    arr = np.vstack([np.asarray(loop, dtype=float) for loop in made["cut"]])
    assert float(arr[:, 0].min()) == pytest.approx(0.0)
    assert float(arr[:, 1].min()) == pytest.approx(0.0)
    # every part lies out as one loop with its holes as loops of their own
    assert len(made["parts"]) == len(made["panels"])
    assert sum(1 + len(part["holes"]) for part in made["parts"]) == len(made["cut"])
    for part in made["parts"]:
        assert part["name"]
        assert any(np.array_equal(q, part["loop"]) for q in made["cut"]), "a part is missing"
        for hole in part["holes"]:
            assert any(np.array_equal(q, hole) for q in made["cut"]), "a hole is missing"


# ------------------------------------------------------------------ in the window

def test_the_spice_rack_follows_the_wine_rack_in_the_laser_menu(win):
    labels = menu_labels(win, "Laser and Mill")
    assert labels.index("Spice Rack") == labels.index("Wine Rack") + 1


def test_the_command_puts_the_parts_on_the_worksheet_in_one_undo_step(win, monkeypatch):
    seen = {}

    def fill(dlg):
        seen["title"] = dlg.windowTitle()
        seen["start"] = (dlg.cols.value(), dlg.rows.value(), dlg.jar_d.value(),
                         dlg.jar_h.value(), dlg.thickness.value(), dlg.rail.value(),
                         dlg.style.currentData(), dlg.wall.isChecked())
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    made = rack()
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    added = win.spice_rack_dialog()
    assert seen["title"] == "Spice Rack"
    assert seen["start"] == (5, 3, JAR_D, JAR_H, T, RAIL, "straight", False)
    assert added, "the command added nothing"
    assert len(win.doc.undo_stack) == steps + 1, "the rack is not one undo step"
    sheet = win.doc.sheet
    cut = sheet.default_layer("cut")
    cut_paths = [p for p in added if p.layer == cut]
    # the outlines and the holes of every part, and nothing else
    assert len(cut_paths) == len(made["cut"])
    assert all(p.closed and p.filled for p in added)
    assert all(p.src for p in added), "every part keeps its source number"
    assert {p.src for p in added} == set(range(1, len(made["parts"]) + 1))
    assert all(p in win.sheet_view.selected_paths() for p in added), "nothing is selected"
    assert "15 jars" in win.hint.text()
    win.doc.undo()
    assert win.doc.sheet.paths == before, "one undo step does not undo all"


def test_the_command_places_the_rack_in_the_model(win, monkeypatch):
    def fill(dlg):
        dlg.to_model.click()
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    before = list(win.doc.groups)
    groups = win.spice_rack_dialog()
    assert groups and len(groups) == 8, "every part of the rack is its own group"
    assert win.mode == "3d"
    assert all(str(g.name).startswith("Spice rack - ") for g in groups)
    assert [g for g in win.doc.groups if g not in before] == groups
    assert "15 jars" in win.hint.text()
    win.doc.undo()
    assert win.doc.groups == before, "one undo step does not undo all"


def test_the_settings_come_back(win, monkeypatch):
    seen = {}

    def fill(dlg):
        dlg.cols.setValue(4)
        dlg.rows.setValue(2)
        dlg.jar_d.setValue(60.0)
        dlg.jar_h.setValue(120.0)
        dlg.thickness.setValue(9.0)
        dlg.rail.setValue(30.0)
        dlg.style.setCurrentIndex(1)
        dlg.wall.setChecked(True)
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.spice_rack_dialog()
    s = app_module.Settings()
    assert s.spicerack_cols == 4 and s.spicerack_rows == 2
    assert s.spicerack_jar_d == 60.0 and s.spicerack_jar_h == 120.0
    assert s.spicerack_t == 9.0 and s.spicerack_rail == 30.0
    assert s.spicerack_style == "step" and s.spicerack_wall is True

    def look(dlg):
        seen["start"] = (dlg.cols.value(), dlg.rows.value(), dlg.jar_d.value(),
                         dlg.jar_h.value(), dlg.thickness.value(), dlg.rail.value(),
                         dlg.style.currentData(), dlg.wall.isChecked())
        return QDialog.Rejected

    monkeypatch.setattr(app_module.QDialog, "exec", look)
    assert win.spice_rack_dialog() is None
    assert seen["start"] == (4, 2, 60.0, 120.0, 9.0, 30.0, "step", True), seen


def mm(value):
    """A length the way the dialog writes it, in the locale of this computer."""
    return QLocale().toString(float(value), "f", 1)


def test_the_dialog_says_how_many_jars_and_how_big_the_rack_is(win):
    dlg = SpiceRackDialog(win)
    w, _d, h = rack()["size"]
    assert dlg.note.text() == f"15 jars, {mm(w)} × {mm(h)} mm"
    assert dlg.to_sheet.isEnabled() and dlg.to_model.isEnabled()
    dlg.rows.setValue(1)
    # one shelf: the height is one pitch plus the plinth, the style changes the depth only
    assert dlg.note.text() == f"5 jars, {mm(w)} × {mm(PITCH + T)} mm"
    dlg.style.setCurrentIndex(1)
    assert dlg.note.text() == f"5 jars, {mm(w)} × {mm(PITCH + T)} mm"
    dlg.close()


def test_the_dialog_shows_what_is_wrong(win):
    from volura import theme
    dlg = SpiceRackDialog(win)
    # the rail may not be higher than half a jar: the dial keeps it under
    dlg.jar_h.setValue(50.0)
    assert dlg.rail.maximum() == pytest.approx(25.0)
    dlg.rail.setValue(30.0)
    assert dlg.rail.value() == pytest.approx(25.0), "the rail is not kept under half a jar"
    # a rack wider than a rack may be
    dlg.jar_h.setValue(JAR_H)
    dlg.jar_d.setValue(90.0)
    dlg.cols.setValue(12)
    assert "900" in dlg.note.text()
    assert theme.color("invalid") in dlg.note.styleSheet()
    assert not dlg.to_sheet.isEnabled() and not dlg.to_model.isEnabled()
    dlg.close()


def test_the_preview_draws_the_rack_and_the_parts(win):
    dlg = SpiceRackDialog(win)
    dlg.show()
    QCoreApplication.processEvents()
    img = dlg.preview.grab().toImage()
    a = np.frombuffer(img.bits(), dtype=np.uint8).reshape(img.height(), img.width(), 4)
    ink = int(np.count_nonzero(a[:, :, :3].min(axis=2) < 200))
    assert ink > 500, "the preview drew nothing"
    dlg.rows.setValue(1)
    QCoreApplication.processEvents()
    img = dlg.preview.grab().toImage()
    a = np.frombuffer(img.bits(), dtype=np.uint8).reshape(img.height(), img.width(), 4)
    few = int(np.count_nonzero(a[:, :, :3].min(axis=2) < 200))
    assert few > 200, "the preview drew nothing after a change"
    assert few != ink, "the preview did not change with the rack"
    dlg.close()


def test_a_jar_can_be_lifted_over_the_rail_under_the_shelf_above():
    """Review: the shelf above once stood 15 mm over a jar, less than the 25 mm rail the
    jar has to be lifted over to come off its shelf."""
    for rail in (spice_rack.RAIL_MIN, 25.0, 50.0):
        made = spice_rack.spice_rack(rows=3, jar_h=100.0, rail=rail, t=T)
        shelves = sorted(of_kind(made, spice_rack.PANEL_LABELS["shelf"]),
                         key=lambda p: float(placed(p)[:, 2].min()))
        tops = [float(placed(p)[:, 2].min()) + T for p in shelves]
        bottoms = [float(placed(p)[:, 2].min()) for p in shelves]
        for k in range(len(shelves) - 1):
            room = bottoms[k + 1] - (tops[k] + 100.0)
            assert room >= rail + 5.0, f"rail {rail}: only {room:.1f} mm over a jar"


def test_the_part_names_follow_the_language_picked_after_import():
    """Review: the names were translated once, when the module was imported."""
    from volura import i18n
    old = i18n.language()
    try:
        i18n.set_language("en")
        assert [p.name for p in spice_rack.spice_rack()["panels"]][:3] == \
            ["Side", "Side", "Shelf"]
        i18n.set_language("nl")
        assert [p.name for p in spice_rack.spice_rack()["panels"]][:3] == \
            ["Zijkant", "Zijkant", "Plankje"]
    finally:
        i18n.set_language(old or "en")
