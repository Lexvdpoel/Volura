"""Advent Calendar: a flat layered advent calendar for the laser.

`volura.advent` draws one as data: the outline of the front (a rectangle, a house front or a
fir), the 24 numbered doors cut on three sides and hanging on a living hinge, the pocket of
the spacer behind every door and the keyhole hanger of the back plate, as cut loops, open
paths and engrave loops. The window puts them on the cut and engrave layers in one undo step.

These tests (Qt offscreen) measure the outline, the doors and their hinges, the numbers, the
plates and the refusals, and the place in the interface (the Laser and Mill menu next to the
perpetual calendar, the dialog that remembers its settings, the layers in one undo step).

Run with:  python -m pytest tests/test_advent.py
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtGui import QImage  # noqa: E402
from PySide6.QtWidgets import (QApplication, QDialog, QDialogButtonBox, QMenu)  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import advent, fonts  # noqa: E402
from volura.i18n import tr  # noqa: E402
from volura.vector2d import Drawing, polygon_area  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

OPTIONS = {"shape": "house", "w": 300.0, "h": 400.0, "border": 12.0, "gap": 6.0, "t": 3.0,
           "spacers": 1, "seed": advent.SEED, "shuffle": True, "family": "", "bold": False}


def boxes(text, height):
    """A `letters` callable that draws every character as one rectangle, so the numbers can
    be measured without a font."""
    w = 0.6 * float(height) * len(str(text))
    return [np.array([[0.0, 0.0], [w, 0.0], [w, float(height)], [0.0, float(height)]],
                     dtype=float)]


def calendar(**over):
    """A calendar from the dialog options of `OPTIONS`, with `over` on top."""
    o = dict(OPTIONS)
    o.update(over)
    return advent.advent(shape=o["shape"], w=o["w"], h=o["h"], border=o["border"],
                         gap=o["gap"], t=o["t"], spacers=o["spacers"], seed=o["seed"],
                         shuffle=o["shuffle"], letters=boxes)


def real_calendar(**over):
    """The same calendar with the font of the dialog: what the window itself draws."""
    o = dict(OPTIONS)
    o.update(over)
    return advent.advent(shape=o["shape"], w=o["w"], h=o["h"], border=o["border"],
                         gap=o["gap"], t=o["t"], spacers=o["spacers"], seed=o["seed"],
                         shuffle=o["shuffle"],
                         letters=advent.font_letters(family=o["family"] or None,
                                                     bold=o["bold"]))


def bounds(loop):
    """The box of a loop or of a set of points: x0, y0, x1, y1."""
    p = np.asarray(loop, dtype=float)
    return (float(p[:, 0].min()), float(p[:, 1].min()),
            float(p[:, 0].max()), float(p[:, 1].max()))


def centre(loop):
    """The middle of a loop."""
    x0, y0, x1, y1 = bounds(loop)
    return 0.5 * (x0 + x1), 0.5 * (y0 + y1)


def holes(plate):
    """The alignment holes of a plate: its loops too small to be anything else."""
    out = [centre(q) for q in plate["cut"]
           if bounds(q)[2] - bounds(q)[0] < advent.PIN_D + 1.0
           and bounds(q)[3] - bounds(q)[1] < advent.PIN_D + 1.0]
    return sorted((round(x, 6), round(y, 6)) for x, y in out)


def ink(widget):
    """How many pixels of a widget are not white: what its paintEvent drew."""
    img = widget.grab().toImage().convertToFormat(QImage.Format_ARGB32)
    a = np.frombuffer(img.bits(), dtype=np.uint8).reshape(img.height(), img.width(), 4)
    return int(np.count_nonzero(a[:, :, :3].min(axis=2) < 200))


def need_fonts():
    if not fonts.has_fonts():
        pytest.skip("this system has no fonts, so there are no numbers to test")


@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()            # handle the deferred initial view now
    w.resize(900, 600)
    w.settings.advent_shape = "house"
    w.settings.advent_w = 300.0
    w.settings.advent_h = 400.0
    w.settings.advent_border = 12.0
    w.settings.advent_gap = 6.0
    w.settings.advent_t = 3.0
    w.settings.advent_spacers = 1
    w.settings.advent_shuffle = True
    w.settings.advent_seed = advent.SEED
    w.settings.advent_family = ""
    w.settings.advent_bold = False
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


# ------------------------------------------------------------------ the outline

@pytest.mark.parametrize("shape,size", [("rect", (300.0, 400.0)), ("house", (250.0, 320.0)),
                                        ("tree", (280.0, 360.0))])
def test_the_outline_of_every_shape_is_the_plate_and_runs_counter_clockwise(shape, size):
    loop = advent.outline(shape, *size)
    x0, y0, x1, y1 = bounds(loop)
    assert x0 >= -0.05 and y0 >= -0.05, "the plate starts at the origin"
    assert x1 <= size[0] + 0.05 and y1 <= size[1] + 0.05, "and no further than its size"
    assert x1 - x0 > size[0] - 4.0 and y1 - y0 > size[1] - 4.0, \
        "the rounded corners take only a little off"
    assert polygon_area(loop) > 0, f"the {shape} runs counter-clockwise"


def test_an_unknown_shape_is_refused():
    with pytest.raises(ValueError):
        advent.outline("star", 300.0, 400.0)
    with pytest.raises(ValueError):
        advent.advent(shape="star", letters=boxes)


# ------------------------------------------------------------------ the doors

@pytest.mark.parametrize("shape", ["rect", "house", "tree"])
def test_the_twenty_four_doors_stand_inside_the_plate_and_do_not_overlap(shape):
    made = calendar(shape=shape)
    assert len(made["doors"]) == advent.DOORS == 24
    inner = advent._inner(advent.outline(shape, *made["size"]), OPTIONS["border"])
    for n, (x, y, dw, dh) in made["doors"]:
        assert min(dw, dh) >= advent.DOOR_MIN - 1e-6, f"door {n} is below the minimum size"
        assert x >= 0.0 and y >= 0.0, "every door stands on the plate"
        assert advent._fits(inner, advent._rounded_rect(dw, dh, 0.0, (x, y))), \
            f"door {n} stands outside the plate"
    for i in range(len(made["doors"])):
        for j in range(i + 1, len(made["doors"])):
            a, b = made["doors"][i][1], made["doors"][j][1]
            across = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
            along = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
            assert across <= 1e-6 or along <= 1e-6, \
                f"doors {made['doors'][i][0]} and {made['doors'][j][0]} overlap"


def test_a_door_is_cut_on_three_sides_and_hangs_on_its_left_edge():
    made = calendar()
    front = made["plates"][0]
    assert len(front["open"]) == advent.DOORS
    for (n, (x, y, dw, dh)), path in zip(made["doors"], front["open"]):
        p = np.asarray(path, dtype=float)
        r = advent.DOOR_CORNER
        assert np.allclose(p[0], [x + r, y], atol=1e-6), f"door {n} starts at the bottom left"
        assert np.allclose(p[-1], [x + r, y + dh], atol=1e-6), f"door {n} ends at the top left"
        assert not np.allclose(p[0], p[-1]), f"door {n} is not cut all the way round"
        assert p[:, 0].min() > x, f"the left edge of door {n} stays as the hinge"
        assert p[:, 0].max() <= x + dw + 1e-6 and p[:, 1].min() >= y - 1e-6
        assert p[:, 1].max() <= y + dh + 1e-6 and len(p) > 4, "the corners are rounded"


def test_every_door_hangs_on_a_living_hinge_of_slits():
    front = calendar()["plates"][0]
    doors = calendar()["doors"]
    slits = front["slits"]
    assert len(slits) and len(slits) % advent.DOORS == 0, "every door has a hinge"
    per_door = len(slits) // advent.DOORS
    for n, (x, y, dw, dh) in doors:
        band = [s for s in slits if x - 1e-6 <= centre(s)[0] <= x + advent.HINGE_BAND + 1e-6
                and y - 1e-6 <= centre(s)[1] <= y + dh + 1e-6]
        assert len(band) == per_door, f"door {n} has the wrong number of slits"
        for s in band:
            x0, y0, x1, y1 = bounds(s)
            assert x1 - x0 < 1e-6 and y1 - y0 >= advent.HINGE_GAP, "a slit is a vertical line"
            assert x - 1e-6 <= x0 and x1 <= x + advent.HINGE_BAND + 1e-6, \
                "the hinge stands in the band along the left edge"
            assert y - 1e-6 <= y0 and y1 <= y + dh + 1e-6, "and inside the door"


def test_the_days_are_the_numbers_one_to_twenty_four():
    plain = calendar(shuffle=False)
    assert [n for n, _ in plain["doors"]] == list(range(1, advent.DOORS + 1))
    top = max(b[1] for _n, b in plain["doors"])               # the days in reading order
    first = [n for n, (x, y, _dw, _dh) in plain["doors"] if y == top]
    assert first == list(range(1, len(first) + 1)), "the top row holds the first days"
    shuffled = calendar()
    assert sorted(n for n, _ in shuffled["doors"]) == list(range(1, advent.DOORS + 1))
    assert [n for n, _ in shuffled["doors"]] != list(range(1, advent.DOORS + 1)), \
        "the days are not in reading order"


def test_the_same_seed_gives_the_same_order_of_the_days():
    a = [n for n, _ in calendar(seed=11)["doors"]]
    assert a == [n for n, _ in calendar(seed=11)["doors"]]
    assert a != [n for n, _ in calendar(seed=12)["doors"]]


def test_every_number_stands_in_its_door_beside_the_hinge():
    """The number is centred in the door less the hinge strip along its left edge and a
    millimetre of air: over the slits it would be cut through."""
    made = calendar()
    clear = advent.HINGE_BAND + 1.0
    assert len(made["plates"][0]["engrave"]) == advent.DOORS
    for (n, (x, y, dw, dh)), loop in zip(made["doors"], made["plates"][0]["engrave"]):
        assert centre(loop) == pytest.approx((x + clear + 0.5 * (dw - clear), y + 0.5 * dh),
                                             abs=1e-6), f"the number of door {n} is off"
        assert np.asarray(loop)[:, 0].min() >= x + clear - 1e-6, \
            f"the number of door {n} runs over its hinge"


def test_the_corners_of_the_tree_have_no_hooks():
    """A rounding drawn the long way round left a little loop at the corners where the
    tiers meet: the outline crossed itself there."""
    import manifold3d as mf
    loop = advent.outline("tree", 300.0, 400.0)
    shoelace = abs(advent._area(loop))
    assert mf.CrossSection([np.ascontiguousarray(loop)]).area() == pytest.approx(shoelace,
                                                                                 rel=1e-6)
    turn = np.diff(np.unwrap(np.arctan2(*np.diff(np.vstack([loop, loop[:1]]), axis=0).T[::-1])))
    assert np.abs(turn).max() < np.pi * 0.75, "the outline doubles back on itself"


def test_a_calendar_without_letters_still_has_its_doors():
    made = advent.advent(letters=lambda text, height: [])
    assert made["plates"][0]["engrave"] == []
    assert len(made["doors"]) == advent.DOORS
    assert made["plates"][0]["open"] and made["plates"][0]["slits"]


# ------------------------------------------------------------------ the plates

def test_the_stack_is_the_front_the_spacers_and_the_back():
    made = calendar(spacers=2)
    assert [p["name"] for p in made["plates"]] == \
        [tr("Front plate"), tr("Spacer"), tr("Spacer"), tr("Back plate")]
    assert [s["name"] for s in made["stack"]] == [p["name"] for p in made["plates"]]
    assert [s["z"] for s in made["stack"]] == [0.0, 3.0, 6.0, 9.0]
    assert all(s["thickness"] == 3.0 for s in made["stack"])
    assert all(q is r for s, p in zip(made["stack"], made["plates"])
               for q, r in zip(s["loops"], p["cut"]))


def test_the_front_carries_the_outline_the_doors_the_hinges_and_the_numbers():
    front = calendar()["plates"][0]
    assert len(front["cut"]) == 3, "the outline and the two alignment holes"
    assert len(front["open"]) == advent.DOORS and front["engrave"] and front["slits"]


def test_the_spacer_has_a_pocket_behind_every_door():
    made = calendar()
    spacer = made["plates"][1]
    assert len(spacer["cut"]) == 1 + advent.DOORS + 2, "the outline, the pockets and the holes"
    assert spacer["open"] == [] and spacer["slits"] == [] and spacer["engrave"] == []
    fit = advent.POCKET_FIT
    for _n, (x, y, dw, dh) in made["doors"]:
        want = advent._rounded_rect(dw + 2.0 * fit, dh + 2.0 * fit,
                                    advent.DOOR_CORNER + fit, (x, y))
        assert any(len(q) == len(want)
                   and np.allclose(np.asarray(q, dtype=float), want, atol=1e-9)
                   for q in spacer["cut"]), "a pocket is missing behind a door"


def test_the_back_plate_hangs_on_a_keyhole_and_the_front_does_not():
    made = calendar()
    front, back = made["plates"][0], made["plates"][-1]
    assert len(back["cut"]) == len(front["cut"]) + 1
    key = np.asarray(back["cut"][-1], dtype=float)
    x0, y0, x1, y1 = bounds(key)
    assert 0.5 * (x0 + x1) == pytest.approx(0.5 * made["size"][0], abs=1e-6), \
        "the keyhole stands on the middle of the plate"
    assert y1 == pytest.approx(made["size"][1] - advent.KEYHOLE_BELOW, abs=3.0)
    assert x1 - x0 == pytest.approx(advent.HEAD_D, abs=0.05), "the head of a screw goes through"
    assert polygon_area(key) > 0


def test_every_plate_carries_the_same_two_alignment_holes():
    found = [holes(p) for p in calendar(spacers=2)["plates"]]
    assert all(len(h) == 2 for h in found), "every plate has its two holes"
    assert found[0] == found[1] == found[2] == found[3], "and they stand at the same place"


# ------------------------------------------------------------------ what is refused

def test_a_size_or_a_range_outside_its_bounds_is_refused():
    for over in ({"w": advent.W_MIN - 1.0}, {"w": advent.W_MAX + 1.0},
                 {"h": advent.H_MIN - 1.0}, {"h": advent.H_MAX + 1.0},
                 {"border": advent.BORDER_MIN - 1.0}, {"border": advent.BORDER_MAX + 1.0},
                 {"gap": advent.GAP_MIN - 1.0}, {"gap": advent.GAP_MAX + 1.0},
                 {"t": advent.T_MIN - 0.5}, {"t": advent.T_MAX + 0.5},
                 {"spacers": 0}, {"spacers": advent.SPACERS_MAX + 1}):
        with pytest.raises(ValueError):
            advent.advent(letters=boxes, **over)


def test_a_border_that_leaves_no_room_for_doors_is_refused():
    with pytest.raises(ValueError, match="50"):
        advent.advent(shape="tree", w=150.0, h=150.0, border=50.0, letters=boxes)


def test_doors_that_do_not_fit_are_refused_with_the_size():
    with pytest.raises(ValueError, match="18"):
        advent.advent(shape="tree", w=150.0, h=150.0, letters=boxes)


# ------------------------------------------------------------------ the layout

def test_layout_puts_the_plates_side_by_side_on_one_line():
    made = calendar()
    parts = advent.layout(made)
    assert len(parts) == len(made["plates"])
    x = 0.0
    for plate, part in zip(made["plates"], parts):
        assert part["name"] == plate["name"]
        for kind in ("cut", "open", "slits", "engrave"):
            assert len(part[kind]) == len(plate[kind])
        pts = np.vstack([np.asarray(q, dtype=float) for q in part["cut"]])
        assert float(pts[:, 0].min()) == pytest.approx(x, abs=1e-6), "the plates are in a row"
        assert float(pts[:, 1].min()) == pytest.approx(0.0, abs=1e-6), "on one line"
        x = float(pts[:, 0].max()) + advent.GAP


def test_layout_leaves_the_gap_it_is_given():
    made = calendar()
    for gap in (0.0, advent.GAP, 40.0):
        parts = advent.layout(made, gap=gap)
        for a, b in zip(parts, parts[1:]):
            assert bounds(np.vstack(b["cut"]))[0] - bounds(np.vstack(a["cut"]))[2] \
                == pytest.approx(gap, abs=1e-6), "the plates stand `gap` apart"


# ------------------------------------------------------------------ in the window

def test_the_advent_calendar_follows_the_perpetual_calendar_in_the_laser_menu(win):
    labels = menu_labels(win, "Laser and Mill")
    assert labels.index("Advent Calendar") == labels.index("Perpetual Calendar") + 1


def test_the_command_puts_the_calendar_on_the_layers_in_one_undo_step(win):
    need_fonts()
    made = real_calendar()
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    added = win.make_advent_calendar(OPTIONS)
    cut = win.doc.sheet.default_layer("cut")
    engrave = win.doc.sheet.default_layer("engrave")
    closed = sum(len(p["cut"]) for p in made["plates"])
    open_paths = sum(len(p["open"]) + len(p["slits"]) for p in made["plates"])
    assert added and len(added) == closed + open_paths \
        + sum(len(p["engrave"]) for p in made["plates"])
    assert len(win.doc.undo_stack) == steps + 1, "the calendar is not one undo step"
    assert sum(1 for p in added if p.layer == cut and p.closed) == closed
    assert sum(1 for p in added if p.layer == cut and not p.closed) == open_paths
    engraves = [p for p in added if p.layer == engrave]
    assert len(engraves) == sum(len(p["engrave"]) for p in made["plates"])
    assert all(p.closed for p in engraves)
    assert all(p in win.sheet_view.selected_paths() for p in added)
    assert "300" in win.hint.text() and "400" in win.hint.text()
    win.doc.undo()
    assert win.doc.sheet.paths == before


def test_the_plates_stand_to_the_right_of_what_is_already_on_the_worksheet(win):
    sheet = win.doc.sheet
    cut = sheet.default_layer("cut")
    drawing = Drawing()
    drawing.ensure_layer(cut, "#ff0000", "cut")
    drawing.add_path(np.array([[0.0, 0.0], [50.0, 0.0], [50.0, 50.0], [0.0, 50.0]],
                              dtype=float),
                     closed=True, layer=cut, filled=True, src=1)
    sheet.merge(drawing)
    added = win.make_advent_calendar(OPTIONS)
    pts = np.vstack([np.asarray(p.pts, dtype=float) for p in added])
    assert float(pts[:, 0].min()) == pytest.approx(
        50.0 + max(0.0, float(sheet.sheet_gap or 0.0))), "beside the drawing, not on it"
    assert float(pts[:, 1].min()) == pytest.approx(0.0)


def test_a_calendar_that_does_not_fit_is_a_clear_text(win):
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    assert win.make_advent_calendar({**OPTIONS, "shape": "star"}) is None
    assert win.doc.sheet.paths == before, "nothing is added when the calendar fails"
    assert len(win.doc.undo_stack) == steps
    assert win.hint.text(), "and the window says why"


def test_an_accepted_dialog_puts_the_calendar_on_the_worksheet(win, monkeypatch):
    need_fonts()
    monkeypatch.setattr(app_module.QDialog, "exec", lambda dlg: QDialog.Accepted)
    made = real_calendar()
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    added = win.advent_calendar_dialog()
    assert added and len(added) == sum(len(p["cut"]) + len(p["open"]) + len(p["slits"])
                                       + len(p["engrave"]) for p in made["plates"])
    assert len(win.doc.undo_stack) == steps + 1
    win.doc.undo()
    assert win.doc.sheet.paths == before


def test_the_dialog_starts_at_the_last_values_and_remembers_the_new_ones(win, monkeypatch):
    need_fonts()
    seen = []

    def fill(dlg):
        seen.append((dlg.shape.currentData(), dlg.width.value(), dlg.height.value(),
                     dlg.border.value(), dlg.gap.value(), dlg.thickness.value(),
                     dlg.spacers.value(), dlg.shuffle.isChecked(), dlg.seed.value(),
                     dlg.bold.isChecked()))
        if len(seen) == 1:
            dlg.shape.setCurrentIndex(2)              # the fir tree
            dlg.width.setValue(260.0)
            dlg.spacers.setValue(2)
            dlg.shuffle.setChecked(False)
            dlg.seed.setValue(99)
            return QDialog.Accepted
        return QDialog.Rejected

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.advent_calendar_dialog()
    assert seen[0] == ("house", pytest.approx(300.0), pytest.approx(400.0),
                       pytest.approx(12.0), pytest.approx(6.0), pytest.approx(3.0),
                       1, True, advent.SEED, False)
    assert (win.settings.advent_shape, win.settings.advent_w, win.settings.advent_spacers,
            win.settings.advent_shuffle, win.settings.advent_seed) == \
        ("tree", 260.0, 2, False, 99)
    s = app_module.Settings()
    assert (s.advent_shape, s.advent_w, s.advent_spacers, s.advent_shuffle) == \
        ("tree", 260.0, 2, False)
    win.advent_calendar_dialog()
    assert seen[1][0] == "tree" and seen[1][1] == pytest.approx(260.0)
    assert seen[1][6] == 2 and seen[1][7] is False, \
        "the next dialog starts where the last one left off"


def test_the_dialog_says_so_and_blocks_ok_when_the_doors_do_not_fit(win):
    from volura.sheet_dialogs import AdventCalendarDialog
    dlg = AdventCalendarDialog(win)
    dlg.shape.setCurrentIndex(2)                      # the fir tree
    dlg.width.setValue(150.0)
    dlg.height.setValue(150.0)
    QCoreApplication.processEvents()
    assert not dlg.bb.button(QDialogButtonBox.Ok).isEnabled()
    assert dlg.info.text(), "it says why there is no calendar"
    dlg.width.setValue(300.0)
    dlg.height.setValue(400.0)
    QCoreApplication.processEvents()
    assert dlg.bb.button(QDialogButtonBox.Ok).isEnabled(), "and it comes back"
    dlg.close()


def test_the_preview_draws_the_front(win):
    from volura.sheet_dialogs import AdventCalendarDialog
    dlg = AdventCalendarDialog(win)
    dlg.preview.set_calendar(calendar())
    QCoreApplication.processEvents()
    assert ink(dlg.preview) > 100, "the preview drew nothing"
    dlg.preview.set_calendar(None)
    QCoreApplication.processEvents()                  # an empty calendar, no crash
    dlg.close()