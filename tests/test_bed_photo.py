"""The photo of the laser bed under the worksheet (volura/bed_photo.py).

A photo of the bed is straightened once with four corner points to the real
bed size and shown under the worksheet, so a job can be placed on a leftover
piece of material; the corners are remembered as fractions of the photo, so
the next photo from the same fixed camera is straightened automatically. What
is tested here is the transform, the straightening of a synthetic photo in
which a black square sits at a known place on the bed, the corner check and
the way the whole thing runs in the window.

Run with:  python -m pytest tests/test_bed_photo.py
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog  # noqa: E402

from volura import bed_photo  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

BED_W, BED_H = 100.0, 80.0
# the bed's front-left, front-right, back-right and back-left corner in the photo
CORNERS = np.array([[80.0, 340.0], [320.0, 340.0], [300.0, 120.0], [100.0, 120.0]])
PHOTO_W, PHOTO_H = 400, 400


def synthetic_photo(corners=CORNERS, bed=(BED_W, BED_H), w=PHOTO_W, h=PHOTO_H):
    """A grey photo with the bed drawn in it in perspective: a white rectangle
    with a black 20 x 20 mm square at bed position (50, 30)."""
    bed_w, bed_h = bed
    H = bed_photo.homography(np.asarray(corners, dtype=float),
                             np.array([[0.0, 0.0], [bed_w, 0.0], [bed_w, bed_h],
                                       [0.0, bed_h]]))
    xs, ys = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    pts = bed_photo.apply(H, np.stack([xs.ravel(), ys.ravel()], axis=1))
    bx, by = pts[:, 0], pts[:, 1]
    inside = (bx >= 0) & (bx <= bed_w) & (by >= 0) & (by <= bed_h)
    img = np.full((h, w, 3), 100, np.uint8)
    img.reshape(-1, 3)[inside] = 255
    square = inside & (bx >= 50) & (bx <= 70) & (by >= 30) & (by <= 50)
    img.reshape(-1, 3)[square] = 0
    return img


# ------------------------------------------------------------------ the transform
def test_homography_maps_the_four_points_onto_the_bed():
    dst = np.array([[0.0, 0.0], [BED_W, 0.0], [BED_W, BED_H], [0.0, BED_H]])
    H = bed_photo.homography(CORNERS, dst)
    assert np.allclose(bed_photo.apply(H, CORNERS), dst, atol=1e-6)


def test_homography_is_the_identity_for_two_equal_squares():
    sq = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
    assert np.allclose(bed_photo.homography(sq, sq), np.eye(3), atol=1e-9)


def test_homography_of_three_collinear_points_says_so():
    with pytest.raises(ValueError):
        bed_photo.homography(np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]),
                             np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]))


def test_homography_of_two_coinciding_points_says_so():
    src = np.array([[5.0, 5.0], [5.0, 5.0], [300.0, 120.0], [100.0, 120.0]])
    with pytest.raises(ValueError):
        bed_photo.homography(src, np.array([[0.0, 0.0], [10.0, 0.0],
                                            [10.0, 10.0], [0.0, 10.0]]))


# ------------------------------------------------------------------ the straightening
def test_straighten_finds_the_square_where_it_lies_on_the_bed():
    out = bed_photo.straighten(synthetic_photo(), CORNERS, BED_W, BED_H, px_per_mm=2.0)
    assert out.shape == (160, 200, 3)          # bed 100 x 80 mm at 2 px per mm
    dark = out.sum(axis=2) < 100
    rows, cols = np.where(dark)
    # the square at bed (50, 30) of a 100 x 80 bed, row 0 the back:
    # cols 50..70 mm -> 100..140 px, rows (80-50)..(80-30) mm -> 60..100 px
    assert rows.min() == pytest.approx(60, abs=2) and rows.max() == pytest.approx(100, abs=2)
    assert cols.min() == pytest.approx(100, abs=2) and cols.max() == pytest.approx(140, abs=2)
    # and it stands at the front-left side of the bed: left of the middle, below the middle
    assert cols.mean() < 200 * 0.75 and rows.mean() > 160 * 0.4


def test_straighten_follows_the_bed_size_and_the_pixels_per_mm():
    out = bed_photo.straighten(synthetic_photo(), CORNERS, 200.0, 150.0, px_per_mm=3.0)
    assert out.shape == (450, 600, 3)


def test_straighten_makes_what_falls_outside_the_photo_mid_grey():
    corners = CORNERS - np.array([150.0, 0.0])       # the left of the bed lies left of the photo
    out = bed_photo.straighten(synthetic_photo(corners), corners, BED_W, BED_H, px_per_mm=2.0)
    assert (out[:, 0] == bed_photo.OUTSIDE).all()    # the left column is outside the photo
    assert (out[:, -1] != bed_photo.OUTSIDE).any()   # the right of the bed is in the photo


def test_straighten_caps_the_output_at_4000_pixels():
    out = bed_photo.straighten(synthetic_photo(w=60, h=60), CORNERS, 3000.0, 3000.0,
                               px_per_mm=2.0)
    assert out.shape == (4000, 4000, 3)


def test_straighten_of_a_photo_that_is_no_photo_says_so():
    with pytest.raises(ValueError):
        bed_photo.straighten(np.zeros((10, 10), np.uint8), CORNERS, BED_W, BED_H)
    with pytest.raises(ValueError):
        bed_photo.straighten(synthetic_photo(), CORNERS, 0.0, BED_H)


# ------------------------------------------------------------------ the corners
def test_corners_ok_of_a_convex_quad():
    assert bed_photo.corners_ok(CORNERS, PHOTO_W, PHOTO_H)


def test_corners_ok_of_a_crossed_order_is_false():
    bow = np.array([[0.0, 0.0], [100.0, 100.0], [100.0, 0.0], [0.0, 100.0]])
    assert not bed_photo.corners_ok(bow, PHOTO_W, PHOTO_H)


def test_corners_ok_of_a_point_outside_the_photo_is_false():
    out = CORNERS.copy()
    out[2] = [PHOTO_W + 1.0, 120.0]
    assert not bed_photo.corners_ok(out, PHOTO_W, PHOTO_H)


def test_corners_ok_of_anything_else_is_false():
    assert not bed_photo.corners_ok(np.zeros((3, 2)), PHOTO_W, PHOTO_H)
    assert not bed_photo.corners_ok("nonsense", PHOTO_W, PHOTO_H)


def test_the_corners_survive_the_trip_through_the_settings_text():
    fractions = CORNERS / [PHOTO_W, PHOTO_H]
    text = bed_photo.format_corners(fractions)
    back = bed_photo.parse_corners(text)
    assert back is not None and np.allclose(back, fractions)
    assert bed_photo.parse_corners("") is None
    assert bed_photo.parse_corners("1,2,3") is None
    assert bed_photo.parse_corners("a,b,c,d,e,f,g,h") is None


# ------------------------------------------------------------------ in the window
class FakeBox:
    def __init__(self):
        self.asked = []

    def critical(self, *args, **kwargs):
        self.asked.append(args[1:])


@pytest.fixture()
def win(monkeypatch, tmp_path):
    from volura import app as app_module
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    monkeypatch.setattr(app_module, "autosave_path", lambda: str(tmp_path / "autosave.volura"))
    box = FakeBox()
    monkeypatch.setattr(app_module, "QMessageBox", box)
    w = app_module.MainWindow()
    w.box = box
    # every setting this file relies on, set here: no test depends on what another stored
    w.settings.bed_photo_corners = ""
    w.settings.bed_photo_w = 400.0
    w.settings.bed_photo_h = 300.0
    w.settings.bed_photo_show = False
    w.a_bed_photo_show.setChecked(False)
    w.doc.dirty = False
    yield w
    w.doc.dirty = False
    w.close()


def bed_png(win, tmp_path, img=None):
    """A temporary PNG of the photo, written with QImage as the task asks."""
    from volura import sheet_image
    img = synthetic_photo() if img is None else img
    path = tmp_path / "bed.png"
    assert sheet_image.qimage_of(img).save(str(path))
    return str(path)


def test_load_with_remembered_corners_straightens_at_once(win, tmp_path):
    png = bed_png(win, tmp_path)
    win.settings.bed_photo_corners = bed_photo.format_corners(CORNERS / [PHOTO_W, PHOTO_H])
    win.settings.bed_photo_w = BED_W
    win.settings.bed_photo_h = BED_H
    assert win.load_bed_photo(png) is True
    image = win.sheet_view.bed_photo
    assert image is not None
    assert (image.width(), image.height()) == (200, 160)   # bed 100 x 80 mm at 2 px per mm
    assert win.sheet_view.bed_photo_size == (BED_W, BED_H)
    assert win.a_bed_photo_show.isChecked()
    assert win.settings.bed_photo_show is True
    assert win.doc.sheet.paths == [], "the photo is no part of the document"


def test_the_worksheet_paints_the_bed_photo_under_the_drawing(win, tmp_path):
    png = bed_png(win, tmp_path)
    win.settings.bed_photo_corners = bed_photo.format_corners(CORNERS / [PHOTO_W, PHOTO_H])
    win.settings.bed_photo_w = BED_W
    win.settings.bed_photo_h = BED_H
    win.load_bed_photo(png)
    view = win.sheet_view
    view.resize(700, 500)
    view.zoom_rect((-20.0, -20.0, 140.0, 120.0))
    assert not view.grab().isNull()              # it paints without error
    win.toggle_bed_photo(False)
    assert not view.bed_photo_shown
    assert not view.grab().isNull()


def test_remove_takes_the_photo_off_the_worksheet(win, tmp_path):
    png = bed_png(win, tmp_path)
    win.settings.bed_photo_corners = bed_photo.format_corners(CORNERS / [PHOTO_W, PHOTO_H])
    win.settings.bed_photo_w = BED_W
    win.settings.bed_photo_h = BED_H
    win.load_bed_photo(png)
    win.remove_bed_photo()
    assert win.sheet_view.bed_photo is None
    assert win._bed_photo_src is None


def test_without_remembered_corners_the_dialog_opens_and_remembers(win, tmp_path, monkeypatch):
    from volura import bed_photo_dialog
    png = bed_png(win, tmp_path)

    def fake_exec(self):
        for x, y in CORNERS:
            self.view.add_point(x, y)
        return QDialog.Accepted

    monkeypatch.setattr(bed_photo_dialog.BedCornersDialog, "exec", fake_exec)
    win.load_bed_photo(png)                        # no corners remembered: the dialog runs
    back = bed_photo.parse_corners(win.settings.bed_photo_corners)
    assert back is not None
    assert np.allclose(back, CORNERS / [PHOTO_W, PHOTO_H])
    assert win.settings.bed_photo_w == pytest.approx(400.0)   # no sheet size: 400 x 300
    assert win.settings.bed_photo_h == pytest.approx(300.0)
    image = win.sheet_view.bed_photo
    assert (image.width(), image.height()) == (800, 600)      # bed 400 x 300 mm at 2 px per mm
    assert win.a_bed_photo_show.isChecked()


def test_a_file_that_is_no_picture_says_so(win, tmp_path):
    from volura import app as app_module
    junk = tmp_path / "bed.txt"
    junk.write_text("not a picture", encoding="utf-8")
    monkey_box = win.box
    assert win.load_bed_photo(str(junk)) is None
    assert monkey_box.asked, "the window said the file is no picture"
    assert app_module.tr("Import Failed") in [a[0] for a in monkey_box.asked]


def test_the_bed_corners_dialog_enables_ok_only_with_four_good_points(win):
    from PySide6.QtWidgets import QDialogButtonBox
    from volura import bed_photo_dialog
    dlg = bed_photo_dialog.BedCornersDialog(win, synthetic_photo())
    ok = dlg.buttons.button(QDialogButtonBox.Ok)
    assert not ok.isEnabled()
    assert dlg.values()[0] is None
    for i, (x, y) in enumerate(CORNERS):
        dlg.view.add_point(x, y)
        assert ok.isEnabled() == (i == 3)
    corners, bed_w, bed_h = dlg.values()
    assert np.allclose(corners, CORNERS)
    assert (bed_w, bed_h) == (400.0, 300.0)        # no sheet size: 400 x 300
    dlg.view.add_point(10.0, 10.0)                 # a fifth click does nothing
    assert len(dlg.view.points) == 4
    dlg.view.reset()
    assert not ok.isEnabled()
    assert dlg.values()[0] is None


def test_the_bed_corners_dialog_defaults_to_the_sheet_size(win):
    from volura import bed_photo_dialog
    win.doc.sheet.sheet_w, win.doc.sheet.sheet_h = 600.0, 400.0
    dlg = bed_photo_dialog.BedCornersDialog(win, synthetic_photo())
    assert dlg.width_sp.value() == pytest.approx(600.0)
    assert dlg.depth_sp.value() == pytest.approx(400.0)


def test_the_bed_photo_actions_live_in_the_view_menu(win):
    from PySide6.QtWidgets import QMenu
    win.set_mode("2d")
    menu = next(m for m in win.menuBar().findChildren(QMenu) if m.title() == "Bed Photo")
    texts = {a.text() for a in menu.actions()}
    assert {"Load Bed Photo…", "Set Bed Corners…", "Show Bed Photo",
            "Remove Bed Photo"} <= texts
    assert win.a_bed_photo_show.isCheckable()
    assert win._menu_modes[id(menu.menuAction())][1] == "2d"

def test_a_photo_read_from_disk_owns_its_pixels(tmp_path):
    # 1200 px wide: three bytes a pixel fill the rows without padding, and a view on the
    # buffer of the QImage would point at freed memory once the QImage is gone
    from PySide6.QtGui import QColor, QImage
    from volura import sheet_image
    img = QImage(1200, 10, QImage.Format_RGB32)
    img.fill(QColor(10, 200, 30))
    path = str(tmp_path / "wide.png")
    img.save(path)
    rgb = sheet_image.image_rgb(path)
    assert rgb.shape == (10, 1200, 3)
    assert rgb.flags.owndata or (rgb.base is not None and rgb.base.flags.owndata)
    assert tuple(rgb[5, 600]) == (10, 200, 30)


def test_an_rgb_array_becomes_a_qimage_with_the_same_colours():
    from PySide6.QtGui import QColor
    from volura import sheet_image
    a = np.zeros((5, 7, 3), np.uint8)
    a[2, 3] = (10, 200, 30)
    a[0, 6] = (250, 5, 5)
    q = sheet_image.qimage_of(a)
    assert QColor(q.pixel(3, 2)).getRgb()[:3] == (10, 200, 30)
    assert QColor(q.pixel(6, 0)).getRgb()[:3] == (250, 5, 5)
