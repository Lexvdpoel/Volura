"""Picture frames: a layered frame for the laser, glued up as a stack.

`volura.picture_frame` turns a photo into the plates of a picture frame: the front with
the window for it, a passe-partout, one or two spacers with a pocket the photo slides
into from the top and a back with a keyhole and a fold-out stand, all from the same sheet
with the same outline and the same two alignment holes. The command lays the plates out
side by side on the cut layer, in one undo step.

Run with:  python -m pytest tests/test_picture_frame.py
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtWidgets import (QApplication, QDialog, QDialogButtonBox, QMenu)  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import picture_frame  # noqa: E402
from volura.sheet_dialogs import PictureFrameDialog  # noqa: E402
from volura.vector2d import _point_in_poly, polygon_area  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])


@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()            # handle the deferred initial view now
    w.resize(900, 600)
    w.settings.pframe_photo = "10x15"
    w.settings.pframe_w = 100.0
    w.settings.pframe_h = 150.0
    w.settings.pframe_landscape = False
    w.settings.pframe_border = 25.0
    w.settings.pframe_window = "rect"
    w.settings.pframe_radius = 6.0
    w.settings.pframe_mat = 0.0
    w.settings.pframe_t = 3.0
    w.settings.pframe_spacers = 1
    w.settings.pframe_hanger = True
    w.settings.pframe_stand = True
    w.settings.pframe_pins = True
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


def bbox(loops):
    """The bounding box of a list of loops: (low, high)."""
    pts = np.vstack([np.asarray(L, dtype=float) for L in loops])
    return pts.min(axis=0), pts.max(axis=0)


def holes_of(plate):
    """The holes of a plate: the loops that run the other way round as its outline."""
    return [np.asarray(q, dtype=float) for q in plate["cut"] if polygon_area(q) <= 0.0]


def window_of(plate):
    """The window of a plate: its widest hole."""
    holes = holes_of(plate)
    assert holes, f"{plate['name']} has no window"
    return max(holes, key=lambda q: abs(polygon_area(q)))


def pins_of(plate):
    """The alignment holes of a plate: the small round ones."""
    return [q for q in holes_of(plate) if abs(polygon_area(q)) < 20.0]


def centres(loop):
    """The middle of a loop."""
    q = np.asarray(loop, dtype=float)
    return 0.5 * (q.min(axis=0) + q.max(axis=0))


def ten_fifteen(**kw):
    """A 10 x 15 frame of the defaults of the dialog, with `kw` over them."""
    args = {"photo": (100.0, 150.0), "border": 25.0}
    args.update(kw)
    return picture_frame.frame(**args)


# ------------------------------------------------------------------ the plates

def test_a_10x15_frame_is_three_plates_of_the_size_of_the_photo_and_the_border():
    made = ten_fifteen()
    assert [p["name"] for p in made["plates"]] == ["Front plate", "Spacer", "Back plate"]
    assert made["size"] == pytest.approx((100.0 - 8.0 + 50.0, 150.0 - 8.0 + 50.0))
    assert made["window"] == pytest.approx((92.0, 142.0))
    assert made["mat_window"] is None
    front = made["plates"][0]
    lo, hi = bbox([window_of(front)])
    assert hi - lo == pytest.approx((92.0, 142.0))
    # the window is centred in the plate: the border is as wide on every side
    w, h = made["size"]
    assert lo == pytest.approx((0.5 * w - 46.0, 0.5 * h - 71.0))
    for plate in made["plates"]:
        lo, hi = bbox([plate["outer"]])
        assert lo == pytest.approx((0.0, 0.0)), "every plate starts at the origin"
        assert hi == pytest.approx(made["size"]), "and every plate is of the same size"


def test_a_mat_grows_the_window_of_the_front_by_twice_its_width():
    made = ten_fifteen(mat=15.0)
    assert [p["name"] for p in made["plates"]] == ["Front plate", "Mat", "Spacer", "Back plate"]
    front, mat = made["plates"][0], made["plates"][1]
    fw, fh = bbox([window_of(front)])[1] - bbox([window_of(front)])[0]
    mw, mh = bbox([window_of(mat)])[1] - bbox([window_of(mat)])[0]
    assert (fw, fh) == pytest.approx((mw + 30.0, mh + 30.0)), "the mat shows as a border"
    assert (mw, mh) == pytest.approx((92.0, 142.0)), "the mat shows the photo less the overlap"
    assert made["size"] == pytest.approx((92.0 + 30.0 + 50.0, 142.0 + 30.0 + 50.0))


def test_landscape_turns_the_photo():
    made = ten_fifteen(landscape=True)
    assert made["photo"] == pytest.approx((150.0, 100.0))
    assert made["size"] == pytest.approx((150.0 - 8.0 + 50.0, 100.0 - 8.0 + 50.0))
    assert made["window"] == pytest.approx((142.0, 92.0))


def test_two_spacers_hold_a_photo_on_thick_card():
    made = ten_fifteen(spacers=2)
    assert [p["name"] for p in made["plates"]] == ["Front plate", "Spacer", "Spacer", "Back plate"]
    assert made["plates"][1]["cut"][0].shape == made["plates"][2]["cut"][0].shape


# ------------------------------------------------------------------ the spacer

def test_the_pocket_of_the_spacer_is_open_at_the_top():
    made = ten_fifteen()
    outline = np.asarray(made["plates"][1]["cut"][0], dtype=float)
    w, h = made["size"]
    pocket_w, pocket_h = 101.0, 151.0                 # the photo with its millimetre of play
    x0, x1 = 0.5 * (w - pocket_w), 0.5 * (w + pocket_w)
    floor = 0.5 * (h - pocket_h)                      # the photo rests centred behind the
    assert floor == pytest.approx(20.5), "the window"
    # the pocket runs up through the top of the plate: the photo slides in from above
    assert not _point_in_poly(outline, (0.5 * w, h - 0.5)), "the pocket is closed at the top"
    assert not _point_in_poly(outline, (0.5 * w, floor + 0.5))
    assert _point_in_poly(outline, (0.5 * w, floor - 0.5)), "the photo has no floor to rest on"
    assert _point_in_poly(outline, (x0 - 0.5, floor + 0.5)), "the border beside the pocket"
    assert not _point_in_poly(outline, (x0 + 0.5, floor + 0.5))
    assert _point_in_poly(outline, (x1 + 0.5, floor + 0.5)), "the border beside the pocket"
    assert not _point_in_poly(outline, (x1 - 0.5, floor + 0.5))
    # and no edge of the outline runs across the mouth of the pocket
    top = float(outline[:, 1].max())
    for i in range(len(outline)):
        a, b = outline[i], outline[(i + 1) % len(outline)]
        if abs(a[1] - top) > 1e-9 or abs(b[1] - top) > 1e-9:
            continue
        left, right = sorted((float(a[0]), float(b[0])))
        assert right <= x0 + 1e-9 or left >= x1 - 1e-9, "an edge runs across the pocket"
    assert 0.5 * (w - pocket_w) >= 25.0 - 4.0 - 0.5, "the border left beside the pocket"


def test_the_photo_lies_in_the_pocket_of_the_spacer():
    made = ten_fifteen()
    outline = np.asarray(made["plates"][1]["cut"][0], dtype=float)
    photo = [[22.0, 22.0], [120.0, 22.0], [120.0, 170.0], [22.0, 170.0]]
    assert not any(_point_in_poly(outline, p) for p in photo), "the photo is not in the pocket"


# ------------------------------------------------------------------ the holes

def test_every_plate_carries_the_same_two_alignment_holes():
    made = ten_fifteen()
    pins = [pins_of(p) for p in made["plates"]]
    assert all(len(p) == 2 for p in pins), "every plate has two holes"
    w, h = made["size"]
    for group in pins[1:]:
        for hole, first in zip(group, pins[0]):
            assert np.allclose(centres(hole), centres(first)), "the holes are not in the same " \
                                                               "place in every plate"
    for hole in pins[0]:
        cx, cy = centres(hole)
        assert hole.shape[1] == 2
        lo, hi = bbox([hole])
        assert hi - lo == pytest.approx((3.0, 3.0)), "a hole of 3 mm"
        for edge in (cx, w - cx, cy, h - cy):
            assert edge - 1.5 >= 3.0, "a hole keeps 3 mm of wood to the edge of the plate"
        assert cx > 1.5 + 3.0 and cx < w - 1.5 - 3.0
        window = window_of(made["plates"][0])
        assert not any(_point_in_poly(window, p) for p in hole), "a hole is under the window"
        pocket = np.array([[0.5 * (w - 101.0), 0.0], [0.5 * (w + 101.0), 0.0],
                           [0.5 * (w + 101.0), h], [0.5 * (w - 101.0), h]])
        assert not any(_point_in_poly(pocket, p) for p in hole), "a hole is in the pocket"
    made = ten_fifteen(pins=False)
    assert all(pins_of(p) == [] for p in made["plates"]), "no holes when they are off"


def test_a_thin_border_gets_no_holes():
    made = ten_fifteen(border=8.0, overlap=1.0)
    assert all(pins_of(p) == [] for p in made["plates"]), \
        "a border too narrow for a hole with 3 mm of wood gets none"


# ------------------------------------------------------------------ the back

def test_the_keyhole_hangs_the_frame_25_mm_below_the_top():
    made = ten_fifteen()
    back = made["plates"][-1]
    keyhole = max(holes_of(back), key=lambda q: abs(polygon_area(q)))
    lo, hi = bbox([keyhole])
    w, h = made["size"]
    assert centres(keyhole)[0] == pytest.approx(0.5 * w), "the keyhole is in the middle"
    assert hi[1] == pytest.approx(h - 15.0), "the slot ends 10 mm above the circle"
    assert lo[1] + 4.5 == pytest.approx(h - 25.0, abs=0.02), "25 mm below the top"
    assert hi[0] - lo[0] == pytest.approx(9.0, abs=0.01), "the circle of the keyhole"
    assert hi[1] - lo[1] == pytest.approx(10.0 + 4.5, abs=0.01), \
        "the circle and the slot above it"


def test_the_stand_is_cut_on_three_sides_and_hinged_at_its_root():
    made = ten_fifteen()
    back = made["plates"][-1]
    assert len(back["open"]) == 1, "the stand is one open path"
    tongue = np.asarray(back["open"][0], dtype=float)
    lo, hi = bbox([tongue])
    w, h = made["size"]
    assert hi[0] - lo[0] == pytest.approx(0.25 * w), "the width of the tongue"
    assert hi[1] - lo[1] == pytest.approx(0.55 * h), "the length of the tongue"
    assert lo[0] >= 5.0 and w - hi[0] >= 5.0 and lo[1] >= 5.0, "wood to the edge of the back"
    assert float(tongue[0][0]) == pytest.approx(lo[0]) and float(tongue[0][1]) == pytest.approx(hi[1])
    assert float(tongue[-1][0]) == pytest.approx(hi[0]) and float(tongue[-1][1]) == pytest.approx(hi[1])
    # the three sides are cut and the root is not: the path runs down one side, around the
    # rounded end and up the other, and stays open
    assert not np.allclose(tongue[0], tongue[-1]), "the root is left uncut"
    root = hi[1]
    slits = np.asarray(back["slits"], dtype=float)
    assert len(slits), "the living hinge is cut"
    assert all(len(s) == 2 for s in back["slits"]), "a slit is a straight cut"
    pts = slits.reshape(-1, 2)
    assert pts[:, 1].min() < root < pts[:, 1].max(), "the slits cross the root line"
    assert pts[:, 0].min() >= lo[0] and pts[:, 0].max() <= hi[0], "the slits stay inside " \
                                                                 "the tongue"


def test_a_plain_back_without_a_keyhole_and_a_stand():
    made = ten_fifteen(stand=False, hanger=False)
    back = made["plates"][-1]
    assert back["open"] == [] and back["slits"] == []
    assert len(back["cut"]) == 3, "the outline and the two holes"
    assert all(polygon_area(q) > 0.0 for q in [back["cut"][0]])


def test_the_stand_and_the_keyhole_need_room_in_the_back():
    with pytest.raises(ValueError, match="fold-out stand"):
        picture_frame.frame(photo=(40.0, 40.0), border=8.0, overlap=4.0)


# ------------------------------------------------------------------ the windows

def test_an_oval_window_is_the_ellipse_in_its_box():
    made = ten_fifteen(window="oval")
    win = window_of(made["plates"][0])
    lo, hi = bbox([win])
    w, h = float(hi[0] - lo[0]), float(hi[1] - lo[1])
    assert (w, h) == pytest.approx((92.0, 142.0))
    assert abs(polygon_area(win)) == pytest.approx(np.pi / 4.0 * w * h, rel=0.01)


def test_a_rounded_window_has_corners_of_the_radius():
    made = ten_fifteen(window="rounded", radius=6.0)
    win = window_of(made["plates"][0])
    lo, hi = bbox([win])
    w, h = float(hi[0] - lo[0]), float(hi[1] - lo[1])
    assert (w, h) == pytest.approx((92.0, 142.0))
    assert abs(polygon_area(win)) == pytest.approx(w * h - (4.0 - np.pi) * 36.0, rel=0.01)


def test_a_rectangle_window_has_square_corners():
    made = ten_fifteen(window="rect")
    win = window_of(made["plates"][0])
    assert len(win) == 4 and abs(polygon_area(win)) == pytest.approx(92.0 * 142.0)


def test_a_radius_larger_than_the_window_is_refused():
    with pytest.raises(ValueError, match="at most 46 mm"):
        picture_frame.frame(photo=(100.0, 150.0), window="rounded", radius=60.0)


# ------------------------------------------------------------------ the refusals

@pytest.mark.parametrize("kw, match", (
        ({"photo": (30.0, 150.0)}, "between 40 and 600"),
        ({"photo": (700.0, 150.0)}, "between 40 and 600"),
        ({"border": 5.0}, "at least 8"),
        ({"overlap": 20.0}, "1 to 15"),
        ({"overlap": 0.5}, "1 to 15"),
        ({"mat": 90.0}, "between 0 and 80"),
        ({"t": 12.0}, "between 1 and 10"),
        ({"t": 0.5}, "between 1 and 10"),
        ({"spacers": 3}, "one or two"),
        ({"window": "triangle"}, "rectangle, rounded or oval"),
        ({"photo": (100.0, 150.0), "border": 1000.0}, "at most 1200")))
def test_the_frame_refuses_what_it_cannot_make(kw, match):
    with pytest.raises(ValueError, match=match):
        ten_fifteen(**kw)


def test_a_border_too_narrow_for_the_photo_is_refused():
    with pytest.raises(ValueError, match="too narrow"):
        picture_frame.frame(photo=(200.0, 300.0), border=8.0, overlap=15.0)


# ------------------------------------------------------------------ the layout

def test_the_photo_sizes_of_the_combo():
    assert picture_frame.photo_size("10x15") == (100.0, 150.0)
    assert picture_frame.photo_size("a4") == (210.0, 297.0)
    assert picture_frame.photo_size("custom", 120.0, 160.0) == (120.0, 160.0)
    assert picture_frame.photo_size("nonsense", 10.0, 20.0) == (10.0, 20.0)
    with pytest.raises(ValueError, match="between 40 and 600"):
        picture_frame.frame(photo=picture_frame.photo_size("custom"))


def test_the_mat_takes_the_shape_of_the_window():
    made = ten_fifteen(window="oval", mat=15.0)
    win = window_of(made["plates"][1])
    lo, hi = bbox([win])
    w, h = float(hi[0] - lo[0]), float(hi[1] - lo[1])
    assert (w, h) == pytest.approx((92.0, 142.0))
    assert abs(polygon_area(win)) == pytest.approx(np.pi / 4.0 * w * h, rel=0.01)


def test_a_square_photo_makes_a_square_frame():
    made = picture_frame.frame(photo=(150.0, 150.0), border=20.0)
    assert made["size"] == pytest.approx((182.0, 182.0))
    assert made["window"] == pytest.approx((142.0, 142.0))


def test_a_large_frame_is_still_laid_out():
    made = picture_frame.frame(photo=(600.0, 600.0), border=150.0, stand=False)
    assert made["size"] == pytest.approx((892.0, 892.0))
    laid = picture_frame.layout(made)
    assert laid["size"][0] == pytest.approx(3 * 892.0 + 2 * picture_frame.GAP)
    assert laid["size"][1] == pytest.approx(892.0)


def test_the_plates_are_laid_out_side_by_side():
    made = ten_fifteen(mat=20.0)
    laid = picture_frame.layout(made, gap=5.0)
    x = 0.0
    for plate in laid["plates"]:
        lo, hi = bbox(plate["cut"])
        assert lo[1] == pytest.approx(0.0), "the plates stand on the same line"
        assert lo[0] == pytest.approx(x), "the plates are side by side"
        x = float(hi[0]) + 5.0
    assert laid["size"][0] == pytest.approx(x - 5.0)
    assert laid["size"][1] == pytest.approx(made["size"][1])
    assert len(laid["cut"]) == sum(len(p["cut"]) for p in made["plates"])
    assert len(laid["slits"]) == len(made["plates"][-1]["slits"])
    assert laid["open"] and len(laid["open"]) == 1


# ------------------------------------------------------------------ in the window

def test_the_picture_frame_follows_the_trebuchet_in_the_laser_menu(win):
    labels = menu_labels(win, "Laser and Mill")
    assert labels.index("Picture Frame") == labels.index("Sundial") + 1
    assert labels.index("Sundial") == labels.index("Trebuchet") + 1


def accept_with(**kw):
    """Patch `exec` so the dialog is filled with `kw` and accepted: a number to the spin
    boxes and the spinners, True/False to the check boxes and the radios, a string to the
    combos."""
    def fill(dlg):
        for key, value in kw.items():
            dial = getattr(dlg, key)
            if isinstance(value, bool):
                dial.setChecked(value)
            elif isinstance(value, str):
                dial.setCurrentIndex(max(0, dial.findData(value)))
            else:
                dial.setValue(value)
        return QDialog.Accepted
    return fill


def test_the_command_lays_the_plates_out_in_one_undo_step(win, monkeypatch):
    monkeypatch.setattr(app_module.QDialog, "exec", accept_with(photo="13x18", mat=20.0))
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    b = win.doc.sheet.bounds()
    dx = float(b[2]) + max(0.0, float(win.doc.sheet.sheet_gap or 0.0)) if b is not None else 0.0
    dy = float(b[1]) if b is not None else 0.0
    added = win.picture_frame_dialog()
    cut = win.doc.sheet.default_layer("cut")
    assert added and len(win.doc.undo_stack) == steps + 1
    assert len(win.doc.sheet.paths) == len(before) + len(added)
    assert all(p.layer == cut for p in added)
    assert all(p in win.sheet_view.selected_paths() for p in added)
    made = picture_frame.frame(photo=(130.0, 180.0), border=25.0, mat=20.0)
    laid = picture_frame.layout(made, gap=picture_frame.GAP)
    boxes = [(np.array([p["offset"][0] + dx, dy]),
              np.array([p["offset"][0] + p["size"][0] + dx, p["size"][1] + dy]))
             for p in laid["plates"]]
    groups = [[] for _ in boxes]
    for p in added:
        lo, hi = bbox([p.pts])
        for i, (blo, bhi) in enumerate(boxes):
            if lo[0] >= blo[0] - 1e-6 and hi[0] <= bhi[0] + 1e-6:
                groups[i].append(p)
                break
        else:
            pytest.fail("a plate lies outside the layout")
    assert all(groups), "every plate is there"
    for (_a0, a1), (b0, _b1) in zip(boxes, boxes[1:]):
        assert float(a1[0]) < float(b0[0]), "two plates overlap"
    assert len(added) == len(laid["cut"]) + len(laid["open"]) + len(laid["slits"])
    assert sum(1 for p in added if not p.closed) == len(laid["open"]) + len(laid["slits"])
    assert "4 plates" in win.hint.text()
    win.doc.undo()
    assert win.doc.sheet.paths == before, "the plates are not one undo step"


def test_the_command_takes_the_free_place_next_to_the_drawing(win, monkeypatch):
    sheet = win.doc.sheet
    sheet.add_path([[0.0, 0.0], [40.0, 0.0], [40.0, 30.0], [0.0, 30.0]], closed=True,
                   layer=sheet.default_layer("cut"))
    monkeypatch.setattr(app_module.QDialog, "exec", accept_with())
    added = win.picture_frame_dialog()
    pts = np.vstack([np.asarray(p.pts, dtype=float) for p in added])
    assert float(pts[:, 0].min()) == pytest.approx(40.0 + sheet.sheet_gap)


def test_the_dialog_counts_the_plates_and_says_what_came_out(win):
    dlg = PictureFrameDialog(win)
    assert dlg.info.text().startswith("3 plates, frame 142 x 192 mm")
    assert dlg.bb.button(QDialogButtonBox.Ok).isEnabled()
    dlg.mat.setValue(20.0)
    assert dlg.info.text().startswith("4 plates,")
    dlg.photo.setCurrentIndex(max(0, dlg.photo.findData("custom")))
    assert dlg.width.isEnabled() and dlg.height.isEnabled()
    dlg.width.setValue(30.0)
    dlg.height.setValue(40.0)
    assert dlg.info.text().startswith("4 plates,")
    dlg.photo.setCurrentIndex(max(0, dlg.photo.findData("10x15")))
    assert not dlg.width.isEnabled(), "the size of a photo is fixed"
    dlg.window.setCurrentIndex(max(0, dlg.window.findData("rounded")))
    assert dlg.radius.isEnabled()
    dlg.window.setCurrentIndex(max(0, dlg.window.findData("oval")))
    assert not dlg.radius.isEnabled()
    dlg.border.setValue(8.0)
    dlg.radius.setValue(120.0)
    dlg.window.setCurrentIndex(max(0, dlg.window.findData("rounded")))
    assert "at most" in dlg.info.text()
    assert not dlg.bb.button(QDialogButtonBox.Ok).isEnabled()


def test_the_dialog_starts_at_the_last_values_and_remembers_the_new_ones(win, monkeypatch):
    seen = {}

    def fill(dlg):
        seen["title"] = dlg.windowTitle()
        seen["start"] = (dlg.photo.currentData(), dlg.width.value(), dlg.height.value(),
                         dlg.landscape.isChecked(), dlg.border.value(), dlg.window.currentData(),
                         dlg.radius.value(), dlg.mat.value(), dlg.thick.value(),
                         dlg.spacers.value(), dlg.hanger.isChecked(), dlg.stand.isChecked(),
                         dlg.pins.isChecked())
        dlg.photo.setCurrentIndex(max(0, dlg.photo.findData("20x30")))
        dlg.landscape.setChecked(True)
        dlg.border.setValue(40.0)
        dlg.window.setCurrentIndex(max(0, dlg.window.findData("oval")))
        dlg.mat.setValue(30.0)
        dlg.thick.setValue(6.0)
        dlg.spacers.setValue(2)
        dlg.hanger.setChecked(False)
        dlg.stand.setChecked(False)
        dlg.pins.setChecked(False)
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.settings.pframe_photo = "a4"
    win.settings.pframe_w = 120.0
    win.settings.pframe_h = 160.0
    win.settings.pframe_border = 30.0
    win.settings.pframe_window = "rounded"
    win.settings.pframe_radius = 9.0
    win.settings.pframe_mat = 12.0
    win.settings.pframe_t = 4.0
    win.settings.pframe_spacers = 1
    win.settings.pframe_hanger = True
    win.settings.pframe_stand = True
    win.picture_frame_dialog()
    assert seen["title"] == "Picture Frame"
    assert seen["start"] == ("a4", pytest.approx(120.0), pytest.approx(160.0), False,
                             pytest.approx(30.0), "rounded", pytest.approx(9.0),
                             pytest.approx(12.0), pytest.approx(4.0), 1, True, True, True)
    assert win.settings.pframe_photo == "20x30"
    assert win.settings.pframe_landscape is True
    assert (win.settings.pframe_window, win.settings.pframe_spacers) == ("oval", 2)
    assert (win.settings.pframe_hanger, win.settings.pframe_stand, win.settings.pframe_pins) \
        == (False, False, False)
    s = app_module.Settings()
    assert s.pframe_mat == pytest.approx(30.0)
    assert s.pframe_t == pytest.approx(6.0)
    dlg = PictureFrameDialog(win)
    assert dlg.photo.currentData() == "20x30", "the photo comes back on the next dialog"
    assert dlg.landscape.isChecked()
    assert dlg.window.currentData() == "oval"
    assert dlg.spacers.value() == 2
    assert not dlg.stand.isChecked()