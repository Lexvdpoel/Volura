"""Dice towers: a tower that tumbles dice down to a tray, cut on the laser or milled.

`volura.dice_tower` draws a tower that is open at the top: two side panels hold the
front, the back, the baffles and the ramp with finger joints, every baffle slopes down
to the other side so the dice change side at every plate, the front starts above the
exit where the dice come out, and a tray in front catches them. These tests measure
the panels, the mortises and the layout, what the tower refuses, that a die really can
travel from the top to the tray, and the command end to end: the dialog, the parts on
the worksheet in one undo step and the settings that come back.

Run with:  python -m pytest tests/test_dice_tower.py
"""
import math
import os
import sys
from collections import deque

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import manifold3d as mf  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication, QLocale  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QMenu  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import boxgen, dice_tower, theme  # noqa: E402
from volura.sheet_dialogs import DiceTowerDialog  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

W, D, H = 70.0, 70.0, 220.0        # the inner width, depth and height of the tower
T = 3.0                            # the sheet
BAFFLES = 3
ANGLE = 30.0
EXIT = 40.0
DTRAY, RIM = 90.0, 15.0            # the tray and its rim
FIT = 0.1
M = T * math.sin(math.radians(ANGLE)) + 2.0 * FIT    # how far a baffle stands off the wall


@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()            # handle the deferred initial view now
    w.resize(900, 600)
    w.settings.dicetower_w = W
    w.settings.dicetower_d = D
    w.settings.dicetower_h = H
    w.settings.dicetower_t = T
    w.settings.dicetower_baffles = BAFFLES
    w.settings.dicetower_angle = ANGLE
    w.settings.dicetower_exit_h = EXIT
    w.settings.dicetower_tray = True
    w.settings.dicetower_tray_d = DTRAY
    w.settings.dicetower_rim = RIM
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


def tower(**kw):
    """A tower of the shape above, unless a test says otherwise."""
    kw.setdefault("t", T)
    return dice_tower.dice_tower(**kw)


def of_kind(made, kind):
    """The panels of one kind, in the order of the tower."""
    return [p for p in made["panels"] if str(p.name) == kind]


def placed(panel):
    """The contour of a panel in the world of the 3D model."""
    return np.asarray(panel.placed(), dtype=float)


# ------------------------------------------------------------------ the parts

def test_the_default_tower_has_two_sides_a_back_a_front_three_baffles_a_ramp_and_a_tray():
    made = tower()
    sides = of_kind(made, dice_tower.PANEL_LABELS["side"])
    backs = of_kind(made, dice_tower.PANEL_LABELS["back"])
    fronts = of_kind(made, dice_tower.PANEL_LABELS["front"])
    baffles = of_kind(made, dice_tower.PANEL_LABELS["baffle"])
    ramps = of_kind(made, dice_tower.PANEL_LABELS["ramp"])
    floors = of_kind(made, dice_tower.PANEL_LABELS["tray_floor"])
    rims = of_kind(made, dice_tower.PANEL_LABELS["rim"])
    assert len(sides) == 2 and len(backs) == 1 and len(fronts) == 1
    assert len(baffles) == BAFFLES and len(ramps) == 1
    assert len(floors) == 1 and len(rims) == 3
    assert len(made["panels"]) == 12
    w, d, h = made["size"]
    assert (w, d, h) == pytest.approx((W + 2 * T, D + 2 * T + DTRAY, H))
    assert made["path_ok"]
    assert made["note"]
    assert len(made["parts"]) == len(made["panels"])
    assert sum(1 + len(part["holes"]) for part in made["parts"]) == len(made["cut"])
    for part in made["parts"]:
        assert part["name"]
        assert any(np.array_equal(q, part["loop"]) for q in made["cut"]), "a part is missing"
        for hole in part["holes"]:
            assert any(np.array_equal(q, hole) for q in made["cut"]), "a hole is missing"


def test_the_size_follows_the_fields():
    made = tower(w=100.0, d=80.0, h=300.0, tray=False)
    w, d, h = made["size"]
    assert (w, d, h) == pytest.approx((100.0 + 2 * T, 80.0 + 2 * T, 300.0))
    assert len(made["panels"]) == 8            # two sides, back, front, three baffles, ramp
    made = tower(w=100.0, d=80.0, h=300.0, d_tray=120.0)
    assert made["size"][1] == pytest.approx(80.0 + 2 * T + 120.0)


def test_the_baffles_alternate_and_the_first_slopes_down_from_the_back():
    made = tower()
    baffles = of_kind(made, dice_tower.PANEL_LABELS["baffle"])
    tops = []
    for p in baffles:
        q = placed(p)
        top = q[int(np.argmax(q[:, 2]))]       # the high end, at the wall it hangs from
        tops.append((float(top[1]), float(top[2])))
    assert [y for y, _z in tops] == pytest.approx([D + T - M, T + M, D + T - M])
    assert [z for _y, z in tops] == pytest.approx([H - 20.0, 135.0, EXIT + 30.0])
    # the ramp runs from the back wall down to the exit at the floor
    ramp = placed(of_kind(made, dice_tower.PANEL_LABELS["ramp"])[0])
    assert ramp[:, 2].max() == pytest.approx((D - M) * math.tan(math.radians(20.0)),
                                             abs=0.5)


def test_the_tabs_come_out_flush_with_the_sides():
    made = tower()
    for kind in ("front", "back", "baffle", "ramp"):
        for p in of_kind(made, dice_tower.PANEL_LABELS[kind]):
            q = placed(p)
            assert q[:, 0].min() == pytest.approx(-T)
            assert q[:, 0].max() == pytest.approx(W + T)


def test_the_side_panel_carries_a_mortise_for_every_baffle_and_a_notch_for_the_ramp():
    made = tower()
    side = made["panels"][0]
    assert len(side.holes) == BAFFLES
    cs = mf.CrossSection([np.ascontiguousarray(side.points, dtype=float)]
                         + [np.ascontiguousarray(q, dtype=float) for q in side.holes],
                         mf.FillRule.EvenOdd)
    man = cs.extrude(T)
    assert man.volume() > 0.0
    assert man.genus() == BAFFLES              # the ramp runs out of the edge, no hole


def test_no_two_panels_of_the_tower_overlap():
    for kw in ({},
               dict(t=2.0, w=40.0, d=62.5, h=120.0, baffles=1, angle=50.0, exit_h=25.0),
               dict(t=6.0, w=150.0, d=100.0, h=400.0, baffles=4, angle=20.0),
               dict(t=2.0, w=40.0, d=62.5, h=120.0, baffles=1, angle=50.0,
                    exit_h=25.0, tray=False),
               dict(fit=0.0), dict(fit=0.5)):
        made = tower(**kw)
        mans = boxgen.panels_to_manifolds(made["panels"])
        for i in range(len(mans)):
            for j in range(i + 1, len(mans)):
                assert (mans[i] ^ mans[j]).volume() < 1.0, kw


def test_the_parts_lay_out_within_a_sheet():
    made = tower(w=150.0, d=150.0, h=400.0, t=6.0, baffles=3, angle=15.0)
    arr = np.vstack([np.asarray(loop) for loop in made["cut"]])
    assert arr[:, 0].min() >= -1e-6
    assert arr[:, 0].max() <= dice_tower.CUT_W + 1e-6


# ------------------------------------------------------------------ the die fits

def test_the_tower_refuses_sizes_out_of_range():
    for kw, word in ((dict(w=39.0), "inner width"), (dict(w=151.0), "inner width"),
                     (dict(d=39.0), "inner depth"), (dict(d=151.0), "inner depth"),
                     (dict(h=119.0), "tall"), (dict(h=401.0), "tall"),
                     (dict(t=1.5), "thick"), (dict(t=6.5), "thick"),
                     (dict(baffles=0), "baffles"), (dict(baffles=7), "baffles"),
                     (dict(angle=14.0), "degrees"), (dict(angle=51.0), "degrees"),
                     (dict(exit_h=24.0), "exit"), (dict(rim=4.0), "rim"),
                     (dict(rim=41.0), "rim"), (dict(d_tray=39.0), "tray"),
                     (dict(d_tray=251.0), "tray")):
        with pytest.raises(ValueError, match=word):
            dice_tower.dice_tower(**kw)
    with pytest.raises(ValueError, match="third"):
        dice_tower.dice_tower(h=120.0, exit_h=41.0)   # the exit is a third of the height


@pytest.mark.parametrize("kw", [
    dict(d=40.0, baffles=6),                          # the gap under a baffle is too small
    dict(d=150.0, angle=50.0, exit_h=25.0, h=400.0),  # a steep baffle reaches the floor
    dict(d=100.0, t=6.0, angle=50.0, h=200.0, exit_h=25.0, baffles=2),
])
def test_the_tower_refuses_a_die_that_gets_stuck(kw):
    with pytest.raises(ValueError, match="d20"):
        dice_tower.dice_tower(**kw)


def test_the_die_path_reaches_the_tray():
    path = dice_tower.die_path()
    y0, z0 = path[0]
    assert z0 > H                              # the die is dropped in from above
    assert T < y0 < D + T                      # over the opening of the tower
    ye, ze = path[-1]
    assert ye < 0.0 and ze == pytest.approx(0.5 * dice_tower.DIE)   # in the tray
    assert all(y >= T - 1e-9 for y, _z in path[:-3])                # stays in the tower
    assert dice_tower.die_path(tray=False)[-1][0] < 0.0


def _inside(poly, x, y):
    """The even-odd test, vectorised: which of the points (x, y) lie in the polygon."""
    n = len(poly)
    hit = np.zeros(np.shape(x), dtype=bool)
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        if y0 == y1:
            continue
        cross = (y0 > y) != (y1 > y)
        x_at = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
        hit ^= cross & (x < x_at)
    return hit


def _die_travels(made, kw):
    """True when a die of 22 mm can travel from above the tower to the tray: the side
    section of every panel but the sides and the side rims - the die travels between
    them - eroded by the die itself, and a path over what is left of it."""
    r = 0.5 * dice_tower.DIE
    t = float(kw.get("t", T))
    d_tray = float(kw.get("d_tray", DTRAY)) if kw.get("tray", True) else 0.0
    path = np.asarray(dice_tower.die_path(**kw), dtype=float)
    keep = []
    for panel in made["panels"]:
        q = np.asarray(panel.placed(), dtype=float)[:, 1:3]
        name = str(panel.name)
        if name == dice_tower.PANEL_LABELS["side"]:
            continue                                   # the die travels between them
        if name == dice_tower.PANEL_LABELS["rim"] and q[:, 0].max() > -d_tray + t:
            continue                                   # the side rims, like the sides
        keep.append(q)
    allp = np.vstack(keep + [path])
    lo = allp.min(axis=0) - (r + 4.0)
    hi = allp.max(axis=0) + (r + 4.0)
    ys = lo[0] + np.arange(int(np.ceil(hi[0] - lo[0])) + 1) + 0.5
    zs = lo[1] + np.arange(int(np.ceil(hi[1] - lo[1])) + 1) + 0.5
    Y, Z = np.meshgrid(ys, zs, indexing="ij")
    free = np.ones(Y.shape, dtype=bool)
    for q in keep:
        free &= ~_inside(q, Y.ravel(), Z.ravel()).reshape(Y.shape)
    rad = int(r)
    place = free.copy()
    ny, nz = free.shape
    for dy in range(-rad, rad + 1):                    # erode by the die itself
        for dz in range(-rad, rad + 1):
            if dy * dy + dz * dz > r * r:
                continue
            shifted = np.ones_like(free)               # beyond the grid: free
            y0, y1 = max(0, dy), min(ny, ny + dy)
            z0, z1 = max(0, dz), min(nz, nz + dz)
            shifted[y0:y1, z0:z1] = free[y0 - dy:y1 - dy, z0 - dz:z1 - dz]
            place &= shifted

    def cell(p):
        return int(p[0] - lo[0]), int(p[1] - lo[1])

    start, end = cell(path[0]), cell(path[-1])
    seen, queue = {start}, deque([start])
    while queue:
        iy, iz = queue.popleft()
        if (iy, iz) == end:
            return True
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                ny2, nz2 = iy + dy, iz + dz
                if (0 <= ny2 < ny and 0 <= nz2 < nz and place[ny2, nz2]
                        and (ny2, nz2) not in seen):
                    seen.add((ny2, nz2))
                    queue.append((ny2, nz2))
    return False


def test_a_die_can_travel_from_the_top_of_the_tower_to_the_tray():
    for kw in ({},
               dict(w=100.0, d=80.0, h=300.0, t=6.0, baffles=3, angle=30.0),
               dict(w=40.0, d=62.5, h=120.0, t=2.0, baffles=1, angle=50.0,
                    exit_h=25.0, tray=False)):
        made = tower(**kw)
        assert made["path_ok"], kw
        assert _die_travels(made, kw), kw


# ------------------------------------------------------------------ in the window

def test_the_dice_tower_follows_the_spice_rack_in_the_laser_menu(win):
    labels = menu_labels(win, "Laser and Mill")
    assert labels.index("Dice Tower") == labels.index("Dollhouse Furniture") + 1


def test_the_command_puts_the_parts_on_the_worksheet_in_one_undo_step(win, monkeypatch):
    seen = {}

    def fill(dlg):
        seen["title"] = dlg.windowTitle()
        seen["start"] = (dlg.width.value(), dlg.depth.value(), dlg.height.value(),
                         dlg.thickness.value(), dlg.baffles.value(), dlg.angle.value(),
                         dlg.exit.value(), dlg.tray.isChecked(), dlg.tray_d.value(),
                         dlg.rim.value())
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    made = tower()
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    added = win.dice_tower_dialog()
    assert seen["title"] == "Dice Tower"
    assert seen["start"] == (W, D, H, T, BAFFLES, ANGLE, EXIT, True, DTRAY, RIM)
    assert added, "the command added nothing"
    assert len(win.doc.undo_stack) == steps + 1, "the tower is not one undo step"
    sheet = win.doc.sheet
    cut = sheet.default_layer("cut")
    cut_paths = [p for p in added if p.layer == cut]
    # the outlines and the holes of every part, and nothing else
    assert len(cut_paths) == len(made["cut"])
    assert all(p.closed and p.filled for p in added)
    assert all(p.src for p in added), "every part keeps its source number"
    assert {p.src for p in added} == set(range(1, len(made["parts"]) + 1))
    assert all(p in win.sheet_view.selected_paths() for p in added), "nothing is selected"
    assert "220" in win.hint.text()
    win.doc.undo()
    assert win.doc.sheet.paths == before, "one undo step does not undo all"


def test_the_command_places_the_tower_in_the_model(win, monkeypatch):
    def fill(dlg):
        dlg.to_model.click()
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    before = list(win.doc.groups)
    groups = win.dice_tower_dialog()
    assert groups and len(groups) == 12, "every part of the tower is its own group"
    assert win.mode == "3d"
    assert all(str(g.name).startswith("Dice tower - ") for g in groups)
    assert [g for g in win.doc.groups if g not in before] == groups
    assert "220" in win.hint.text()
    win.doc.undo()
    assert win.doc.groups == before, "one undo step does not undo all"


def test_the_settings_come_back(win, monkeypatch):
    seen = {}

    def fill(dlg):
        dlg.width.setValue(100.0)
        dlg.depth.setValue(80.0)
        dlg.height.setValue(300.0)
        dlg.thickness.setValue(6.0)
        dlg.baffles.setValue(4)
        dlg.angle.setValue(25.0)
        dlg.exit.setValue(50.0)
        dlg.tray.setChecked(False)
        dlg.tray_d.setValue(120.0)
        dlg.rim.setValue(20.0)
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.dice_tower_dialog()
    s = app_module.Settings()
    assert s.dicetower_w == 100.0 and s.dicetower_d == 80.0 and s.dicetower_h == 300.0
    assert s.dicetower_t == 6.0 and s.dicetower_baffles == 4 and s.dicetower_angle == 25.0
    assert s.dicetower_exit_h == 50.0 and s.dicetower_tray is False
    assert s.dicetower_tray_d == 120.0 and s.dicetower_rim == 20.0

    def look(dlg):
        seen["start"] = (dlg.width.value(), dlg.depth.value(), dlg.height.value(),
                         dlg.thickness.value(), dlg.baffles.value(), dlg.angle.value(),
                         dlg.exit.value(), dlg.tray.isChecked(), dlg.tray_d.value(),
                         dlg.rim.value())
        return QDialog.Rejected

    monkeypatch.setattr(app_module.QDialog, "exec", look)
    assert win.dice_tower_dialog() is None
    assert seen["start"] == (100.0, 80.0, 300.0, 6.0, 4, 25.0, 50.0, False, 120.0, 20.0), seen


def mm(value):
    """A length the way the dialog writes it, in the locale of this computer."""
    return QLocale().toString(float(value), "f", 1)


def test_the_dialog_says_how_big_the_tower_is(win):
    dlg = DiceTowerDialog(win)
    made = tower()
    w, d, h = made["size"]
    assert dlg.note.text() == (f"{mm(w)} × {mm(d)} × {mm(h)} mm\n{made['note']}")
    assert dlg.to_sheet.isEnabled() and dlg.to_model.isEnabled()
    dlg.tray.setChecked(False)
    w2, d2, h2 = tower(tray=False)["size"]
    assert dlg.note.text().startswith(f"{mm(w2)} × {mm(d2)} × {mm(h2)} mm")
    dlg.close()


def test_the_dialog_shows_what_is_wrong(win):
    dlg = DiceTowerDialog(win)
    dlg.depth.setValue(40.0)                 # a shallow tower: the gap under a baffle
    assert "d20" in dlg.note.text()          # is too small for a die
    assert theme.color("invalid") in dlg.note.styleSheet()
    assert not dlg.to_sheet.isEnabled() and not dlg.to_model.isEnabled()
    dlg.close()


def test_the_dialog_warns_when_a_die_gets_stuck_on_the_ramp(win):
    dlg = DiceTowerDialog(win)
    dlg.depth.setValue(150.0)
    dlg.height.setValue(400.0)
    dlg.baffles.setValue(6)
    dlg.angle.setValue(20.0)
    dlg.exit.setValue(40.0)
    # a tower the core builds, but the lowest baffle sits too close to the ramp
    assert dlg.to_sheet.isEnabled() and dlg.to_model.isEnabled()
    assert "d20" in dlg.note.text()
    assert theme.color("invalid") in dlg.note.styleSheet()
    assert dlg.preview.path is None
    dlg.close()


def test_the_exit_dial_is_kept_under_a_third_of_the_height(win):
    dlg = DiceTowerDialog(win)
    dlg.height.setValue(120.0)
    assert dlg.exit.maximum() == pytest.approx(40.0)
    dlg.exit.setValue(50.0)
    assert dlg.exit.value() == pytest.approx(40.0), "the exit is not kept under a third"
    dlg.close()


def test_the_tray_fields_are_off_without_a_tray(win):
    dlg = DiceTowerDialog(win)
    dlg.tray.setChecked(False)
    assert not dlg.tray_d.isEnabled() and not dlg.rim.isEnabled()
    dlg.tray.setChecked(True)
    assert dlg.tray_d.isEnabled() and dlg.rim.isEnabled()
    dlg.close()


def test_the_preview_draws_the_tower_and_the_parts(win):
    dlg = DiceTowerDialog(win)
    dlg.show()
    QCoreApplication.processEvents()
    img = dlg.preview.grab().toImage()
    a = np.frombuffer(img.bits(), dtype=np.uint8).reshape(img.height(), img.width(), 4)
    ink = int(np.count_nonzero(a[:, :, :3].min(axis=2) < 200))
    assert ink > 500, "the preview drew nothing"
    dlg.baffles.setValue(1)
    QCoreApplication.processEvents()
    img = dlg.preview.grab().toImage()
    a = np.frombuffer(img.bits(), dtype=np.uint8).reshape(img.height(), img.width(), 4)
    few = int(np.count_nonzero(a[:, :, :3].min(axis=2) < 200))
    assert few > 200, "the preview drew nothing after a change"
    assert few != ink, "the preview did not change with the tower"
    dlg.close()


def test_the_part_names_follow_the_language_picked_after_import():
    from volura import i18n
    old = i18n.language()
    try:
        i18n.set_language("en")
        assert [p.name for p in dice_tower.dice_tower()["panels"]][:5] == \
            ["Side", "Side", "Back", "Front", "Baffle"]
        i18n.set_language("nl")
        assert [p.name for p in dice_tower.dice_tower()["panels"]][:5] == \
            ["Zijkant", "Zijkant", "Achter", "Voorkant", "Schotje"]
    finally:
        i18n.set_language(old)

@pytest.mark.parametrize("kw", [{}, {"h": 300.0, "d": 100.0, "baffles": 4}, {"t": 5.0}])
def test_the_side_panels_are_square_at_the_top(kw):
    """Review: the back edge of a side panel ended at its last mortise and the outline
    jumped straight to the top front corner, so the top-back corner was missing and the top
    edge ran slanted down to the back. Both sides now reach all four corners of their
    rectangle, and the top edge is level."""
    made = tower(**kw)
    sides = made["panels"][:2]
    for side in sides:
        q = np.asarray(side.points, dtype=float)
        depth, height = (float(v) for v in q.max(axis=0))
        for corner in ((depth, height), (0.0, height), (depth, 0.0)):
            assert np.min(np.hypot(*(q - corner).T)) < 1e-6, (kw, corner)
        top = q[np.isclose(q[:, 1], height, atol=1e-6)]
        assert float(np.ptp(top[:, 0])) == pytest.approx(depth), "the top edge is level"
