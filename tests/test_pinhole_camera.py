"""Pinhole cameras for the laser: a light-tight box for a sheet of photo paper.

`volura.pinhole_camera` turns the size of a sheet of photo paper and a focal length into
a camera for the laser: a finger-jointed box with its back wall dropped, a pinhole plate
over an opening in the front, a shutter that slides on rails outside the front, and a
back plate that presses the paper against a stop frame at the focal plane. These tests
measure the optics, the parts and the panels: the pinhole and the f-number, the exposure
table, the paper at the focal plane, the fit of the back plate and of the shutter, the
openings and holes, the 3D model without overlaps, the layout of the flat parts, what is
refused, and the names in both languages.

Run with:  python -m pytest tests/test_pinhole_camera.py
"""
import math
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import manifold3d as mf  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtGui import QImage  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QMenu  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import boxgen, i18n, pinhole_camera  # noqa: E402
from volura.sheet_dialogs import PinholeCameraDialog  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

PAPER_W, PAPER_H = 100.0, 150.0            # the 10 × 15 cm sheet of the tests
FOCAL, T, FIT = 80.0, 3.0, 0.1
LIP = pinhole_camera.LIP
IW, IH = PAPER_W + 2.0 * LIP, PAPER_H + 2.0 * LIP      # the inner size of the box
W, H, D = IW + 2.0 * T, IH + 2.0 * T, FOCAL + 2.0 * T  # the outer size of the box
X_C, Z_C = 0.5 * W, T + 0.5 * IH           # the centre of the front
Y_OPEN = T + FOCAL                         # the plane of the back opening


@pytest.fixture(autouse=True)
def english():
    """The part names and the note are translated; the tests measure them in English."""
    old = i18n.language()
    i18n.set_language("en")
    yield
    i18n.set_language(old or "en")


def made(**kw):
    """A pinhole camera of the test sizes, with what the test asks for."""
    kw.setdefault("paper", "10 × 15 cm")
    kw.setdefault("focal", FOCAL)
    kw.setdefault("t", T)
    kw.setdefault("fit", FIT)
    return pinhole_camera.pinhole_camera(**kw)


def panel(made_, name, nth=0):
    """The panel with a name; the nth one when several parts carry that name."""
    hits = [p for p in made_["panels"] if p.name == name]
    assert len(hits) > nth, f"there is no {name} number {nth}"
    return hits[nth]


def inside(loop, q):
    """Whether the point `q` lies in the area enclosed by the closed loop `loop`."""
    p = np.asarray(loop, dtype=float)
    x, y = float(q[0]), float(q[1])
    hit = False
    for a, b in zip(p, np.roll(p, -1, axis=0)):
        if (float(a[1]) > y) != (float(b[1]) > y):
            x0 = float(a[0]) + (y - float(a[1])) * (float(b[0]) - float(a[0])) \
                / (float(b[1]) - float(a[1]))
            if x < x0:
                hit = not hit
    return hit


def y_span(p, t=T):
    """The range in y a panel occupies in 3D: its base plane and the thickness it is
    cut to, towards the side its place matrix turns it to."""
    M = np.asarray(p.matrix(), dtype=float)
    base, step = float(M[1, 3]), t * float(M[1, 2])
    return (min(base, base + step), max(base, base + step))


def part_boxes(made_):
    """The bounding box of every part of the layout: the loops of a part come one after
    the other in `cut`, the outline first."""
    boxes, i = [], 0
    for part in made_["parts"]:
        n = len(part["cut"])
        pts = np.vstack([np.asarray(q, dtype=float) for q in made_["cut"][i:i + n]])
        boxes.append((pts.min(axis=0), pts.max(axis=0)))
        i += n
    return boxes


# ------------------------------------------------------------------ the optics

def test_the_pinhole_is_the_hole_that_is_sharp_and_no_smaller():
    """The Rayleigh hole balances the light that gets through against its own blur."""
    d = pinhole_camera.pinhole(FOCAL)
    assert d == pytest.approx(1.9 * math.sqrt(FOCAL * pinhole_camera.LAMBDA))
    # a deeper box wants a wider hole, a shallower one a finer one
    assert pinhole_camera.pinhole(4.0 * FOCAL) == pytest.approx(2.0 * d)
    with pytest.raises(ValueError) as err:
        pinhole_camera.pinhole(0.0)
    assert str(err.value), "the error says nothing"


def test_the_f_number_and_the_angle_of_view():
    made_ = made()
    d, f = made_["pinhole"], made_["focal"]
    assert made_["f_number"] == pytest.approx(f / d)
    diag = math.hypot(PAPER_W, PAPER_H)
    assert made_["angle"] == pytest.approx(math.degrees(2.0 * math.atan(diag / (2.0 * f))))
    # the default focal length is half the diagonal of the paper: a view of 90° across
    bare = pinhole_camera.pinhole_camera()
    assert bare["focal"] == pytest.approx(0.5 * math.hypot(90.0, 130.0))
    assert bare["angle"] == pytest.approx(90.0)
    with pytest.raises(ValueError):
        pinhole_camera.f_number(f, 0.0)
    with pytest.raises(ValueError):
        pinhole_camera.view_angle(0.0, PAPER_W, PAPER_H)


def test_the_exposure_table_follows_the_sunny_16_rule():
    """In the sun on a paper of ISO 6: 1/ISO second at f/16, and (N/16)² for another."""
    table = pinhole_camera.exposure_table(16.0)
    assert [row[0] for row in table] == [6.0, 100.0, 400.0]
    assert table[0][1] == pytest.approx(1.0 / 6.0)            # 1/ISO in the sun, no correction
    assert table[1][1] == pytest.approx(0.01)
    assert table[2][1] == pytest.approx(0.0025)
    # an overcast sky needs 8 times as much and indoors 64 times, and an exposure longer
    # than a second gets the reciprocity correction t^1.3
    assert table[0][2] == pytest.approx((8.0 / 6.0) ** 1.3)
    table = pinhole_camera.exposure_table(256.0)
    assert table[1][1] == pytest.approx(2.56 ** 1.3)          # f/256 on ISO 100: 2.56 s
    assert table[1][2] == pytest.approx((2.56 * 8.0) ** 1.3)
    assert table[1][3] == pytest.approx((2.56 * 64.0) ** 1.3)
    with pytest.raises(ValueError):
        pinhole_camera.exposure_table(0.0)


def test_the_exposure_time_as_a_word():
    text = pinhole_camera.exposure_text
    assert text(0.01) == "1/100 s"
    assert text(0.5) == "1/2 s"
    assert text(1.0 / 3.0) == "1/3 s"
    assert text(0.3) == "1/3.3 s"
    assert text(4.0) == "4 s"
    assert text(59.4) == "59 s"
    assert text(80.0) == "1 min 20 s"
    assert text(120.0) == "2 min"
    assert text(3600.0) == "1 h"
    assert text(7500.0) == "2 h 5 min"


# ------------------------------------------------------------------ the box

def test_the_camera_is_a_box_with_its_back_wall_dropped():
    made_ = made()
    names = [p["name"] for p in made_["parts"]]
    assert names == ["Bottom", "Front", "Left", "Right", "Top",
                     "Pinhole plate", "Shutter", "Shutter rail", "Shutter rail",
                     "Rail cap", "Rail cap", "Rear plate", "Stop frame", "Stop frame",
                     "Stop frame", "Stop frame"], names
    assert len(made_["panels"]) == len(made_["parts"])
    for part in made_["parts"]:
        assert part["cut"], f"the part {part['name']} has no cut"
    assert len(made_["cut"]) == sum(len(p["cut"]) for p in made_["parts"]), \
        "the layout does not hold every part"
    # the size: the paper plus the margin and twice the sheet in width and height, the
    # focal length plus twice the sheet in depth
    assert made_["size"] == pytest.approx((W, H, D))
    assert len(made_["exposure"]) == 3


def test_the_paper_lies_one_focal_length_behind_the_pinhole():
    """The inner face of the front and the front face of the back plate are the focal
    length apart: that is where the paper lies and where the picture is sharp."""
    made_ = made()
    front = np.asarray(panel(made_, "Front").placed())
    rear = np.asarray(panel(made_, "Rear plate").placed())
    assert float(front[:, 1].max()) == pytest.approx(T)
    assert float(rear[:, 1].min()) == pytest.approx(Y_OPEN)
    assert float(rear[:, 1].min() - front[:, 1].max()) == pytest.approx(FOCAL)
    # and the stop frame holds the back plate at that plane
    stops = [np.asarray(p.placed()) for p in made_["panels"] if p.name == "Stop frame"]
    assert len(stops) == 4
    for s in stops:
        assert float(s[:, 1].max()) == pytest.approx(Y_OPEN)


def test_the_back_plate_fits_the_inner_space_with_its_fit():
    made_ = made()
    rear = np.asarray(panel(made_, "Rear plate").placed())
    w = float(rear[:, 0].max() - rear[:, 0].min())
    h = float(rear[:, 2].max() - rear[:, 2].min())
    assert w == pytest.approx(IW - 2.0 * FIT)
    assert h == pytest.approx(IH - 2.0 * FIT)
    # it closes the back opening: its front face stands at the plane of the opening and
    # it is a little smaller than the inner space, so the stop frame holds it there
    assert float(rear[:, 1].min()) == pytest.approx(Y_OPEN)
    assert w < IW and h < IH


def test_the_shutter_slides_in_a_channel_with_its_fit():
    made_ = made()
    rails = [np.asarray(p.placed()) for p in made_["panels"] if p.name == "Shutter rail"]
    assert len(rails) == 2
    top = max(float(r[:, 2].min()) for r in rails)      # the inner face of the upper rail
    bot = min(float(r[:, 2].max()) for r in rails)      # the inner face of the lower rail
    assert top - bot == pytest.approx(pinhole_camera.SHUTTER_W + FIT)
    shut = np.asarray(panel(made_, "Shutter").placed())
    assert float(shut[:, 2].max() - shut[:, 2].min()) == pytest.approx(
        pinhole_camera.SHUTTER_W)
    # half open: the inner edge of the shutter stands at the centre of the opening, so
    # half of it covers the opening and half leaves room for a finger to pull it
    assert float(shut[:, 0].min()) == pytest.approx(X_C)
    # the shutter and the rails stand on the outside of the front, the caps outside the
    # shutter and hold it in, and the pinhole plate is glued on the inside of the front
    assert y_span(panel(made_, "Shutter")) == pytest.approx((-T, 0.0))
    assert y_span(panel(made_, "Pinhole plate")) == pytest.approx((T, 2.0 * T))
    for p in made_["panels"]:
        if p.name == "Shutter rail":
            assert y_span(p) == pytest.approx((-T, 0.0))
        elif p.name == "Rail cap":
            assert y_span(p) == pytest.approx((-2.0 * T, -T))


def test_the_opening_is_centred_and_the_pinhole_plate_covers_it():
    made_ = made()
    front = panel(made_, "Front")
    assert isinstance(front, boxgen.HoledPanel) and len(front.holes) == 1
    hole = np.asarray(front.holes[0], dtype=float)
    lo, hi = hole.min(axis=0), hole.max(axis=0)
    opening = pinhole_camera.OPENING
    assert (float(hi[0] - lo[0]), float(hi[1] - lo[1])) == pytest.approx((opening, opening))
    # the paper lies centred in the inner space, so the opening is too
    assert float(0.5 * (lo[0] + hi[0])) == pytest.approx(0.5 * IW)
    assert float(0.5 * (lo[1] + hi[1])) == pytest.approx(0.5 * IH)
    # the plate is glued on the inside of the front over the opening and carries the
    # hole the metal is pierced over
    plate = panel(made_, "Pinhole plate")
    assert isinstance(plate, boxgen.HoledPanel) and len(plate.holes) == 1
    placed = np.asarray(plate.placed())
    assert float(0.5 * (placed[:, 0].min() + placed[:, 0].max())) == pytest.approx(X_C)
    assert float(0.5 * (placed[:, 2].min() + placed[:, 2].max())) == pytest.approx(Z_C)
    assert float(placed[:, 1].min()) == pytest.approx(T)
    hole = np.asarray(plate.holes[0], dtype=float)
    lo, hi = hole.min(axis=0), hole.max(axis=0)
    assert float(hi[0] - lo[0]) == pytest.approx(pinhole_camera.PLATE_HOLE, abs=0.05)
    assert float(0.5 * (lo[0] + hi[0])) == pytest.approx(0.0, abs=0.05)
    assert float(0.5 * (lo[1] + hi[1])) == pytest.approx(0.0, abs=0.05)


def test_the_tripod_hole_is_in_the_bottom_and_only_when_it_is_asked_for():
    made_ = made()
    bottom = panel(made_, "Bottom")
    assert isinstance(bottom, boxgen.HoledPanel) and len(bottom.holes) == 1
    hole = np.asarray(bottom.holes[0], dtype=float)
    lo, hi = hole.min(axis=0), hole.max(axis=0)
    assert float(hi[0] - lo[0]) == pytest.approx(pinhole_camera.TRIPOD_HOLE, abs=0.05)
    assert float(hi[1] - lo[1]) == pytest.approx(pinhole_camera.TRIPOD_HOLE, abs=0.05)
    assert float(0.5 * (lo[0] + hi[0])) == pytest.approx(0.5 * W)
    assert float(0.5 * (lo[1] + hi[1])) == pytest.approx(0.5 * D)
    bare = made(tripod=False)
    assert not isinstance(panel(bare, "Bottom"), boxgen.HoledPanel)


def test_every_hole_lies_inside_the_part_that_carries_it():
    made_ = made()
    for part in made_["parts"]:
        outline = np.asarray(part["cut"][0], dtype=float)
        for hole in part["cut"][1:]:
            q = np.asarray(hole, dtype=float).mean(axis=0)
            assert inside(outline, q), f"{part['name']}: a hole lies outside its part"


# ------------------------------------------------------------------ in 3D

def test_no_two_parts_of_the_camera_overlap():
    made_ = made()
    mans = boxgen.panels_to_manifolds(made_["panels"])
    assert len(mans) == len(made_["panels"])
    for a in range(len(mans)):
        for b in range(a + 1, len(mans)):
            hit = mf.Manifold.batch_boolean([mans[a], mans[b]], mf.OpType.Intersect)
            assert hit.volume() < 1.0, \
                f"{made_['panels'][a].name} and {made_['panels'][b].name} overlap"


def test_the_paper_fits_at_the_focal_plane_clear_of_every_part():
    """The sheet of paper, taped to the front face of the back plate, stands in the
    inner space without touching another part: the box is wide and deep enough for it
    and the stop frame leaves room around it."""
    made_ = made()
    mans = boxgen.panels_to_manifolds(made_["panels"])
    paper = mf.Manifold.cube([PAPER_W, 0.3, PAPER_H]).translate(
        [T + LIP, Y_OPEN - 0.3, T + LIP])
    assert paper.volume() == pytest.approx(PAPER_W * 0.3 * PAPER_H, rel=1e-9)
    for man in mans:
        hit = mf.Manifold.batch_boolean([paper, man], mf.OpType.Intersect)
        assert hit.volume() < 1.0, "the paper touches a part of the camera"


# ------------------------------------------------------------------ the layout

def test_the_parts_lay_out_in_rows_no_wider_than_the_limit_and_clear_of_each_other():
    made_ = made(paper_w=300.0, paper_h=300.0)        # wide enough to break into rows
    boxes = part_boxes(made_)
    widths = [float(hi[0] - lo[0]) for lo, hi in boxes]
    limit = max(pinhole_camera.ROW_MAX, max(widths))
    allp = np.vstack(made_["cut"])
    assert float(allp[:, 0].max()) - float(allp[:, 0].min()) <= limit + 1e-6, \
        "the layout is wider than a row may be"
    for a in range(len(boxes)):
        for b in range(a + 1, len(boxes)):
            (alo, ahi), (blo, bhi) = boxes[a], boxes[b]
            dx = max(0.0, float(alo[0] - bhi[0]), float(blo[0] - ahi[0]))
            dy = max(0.0, float(alo[1] - bhi[1]), float(blo[1] - ahi[1]))
            assert max(dx, dy) >= pinhole_camera.CUT_GAP - 1e-6, \
                "two parts stand closer than the gap"
    # every part starts at the left edge of a row and every row at y = 0 or further
    assert float(allp[:, 1].min()) >= -1e-9


def test_the_default_camera_lays_out_on_one_sheet():
    made_ = made()
    allp = np.vstack(made_["cut"])
    assert float(allp[:, 0].max()) - float(allp[:, 0].min()) <= pinhole_camera.ROW_MAX


# ------------------------------------------------------------------ what is refused

@pytest.mark.parametrize("kw", (
        {"paper": "A4 landscape"}, {"paper": "9x13"},
        {"focal": 10.0}, {"focal": 400.0}, {"t": 2.0}, {"t": 8.0}, {"fit": -0.1},
        {"fit": 0.7}, {"lip": -1.0},
        {"paper": "custom", "paper_w": 30.0}, {"paper": "custom", "paper_h": 400.0}))
def test_what_the_camera_refuses(kw):
    with pytest.raises(ValueError) as err:
        made(**kw)
    assert str(err.value), "the error says nothing"


def test_a_paper_size_of_your_own():
    made_ = pinhole_camera.pinhole_camera(paper="custom", paper_w=120.0, paper_h=90.0,
                                          focal=100.0)
    assert made_["size"] == pytest.approx(
        (120.0 + 2.0 * LIP + 2.0 * T, 90.0 + 2.0 * LIP + 2.0 * T, 100.0 + 2.0 * T))
    assert made_["focal"] == pytest.approx(100.0)
    # an empty paper field with a size of its own takes the size
    bare = pinhole_camera.pinhole_camera(paper="", paper_w=120.0, paper_h=90.0)
    assert bare["size"][0] == pytest.approx(120.0 + 2.0 * LIP + 2.0 * T)


def test_the_note_names_the_pinhole_the_f_number_and_the_view():
    made_ = made()
    note = made_["note"]
    assert f"{made_['pinhole']:.2f}" in note
    assert f"f/{round(made_['f_number'])}" in note
    assert f"{round(made_['angle'])}°" in note
    assert "rubber bands" in note


def test_nothing_sticks_out_behind_the_back_and_the_back_is_flush():
    # the back plate closes the opening flush with the ends of the walls, so a rubber
    # band round the box presses on it; nothing hangs on the walls that claims to hold it
    made_ = made()
    solids = boxgen.panels_to_manifolds(made_["panels"])
    names = [str(p.name) for p in made_["panels"]]
    back = solids[names.index("Rear plate")]
    assert back.bounding_box()[4] == pytest.approx(made_["size"][2])
    for solid in solids:
        assert solid.bounding_box()[4] <= made_["size"][2] + 1e-6
    assert not [p for p in made_["parts"] if "button" in p["name"].lower()]


# ------------------------------------------------------------------ the names

def test_the_part_names_follow_the_language_picked_after_import():
    old = i18n.language()
    try:
        i18n.set_language("nl")
        names = [p.name for p in made()["panels"]]
        assert names[0] == "Onder" and names[1] == "Voorkant", names
        assert "Gaatjesplaatje" in names and "Sluiter" in names, names
        assert "Geleider" in names and "Achterplaat" in names, names
    finally:
        i18n.set_language(old or "en")


# ------------------------------------------------------------------ in the window

@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()
    w.resize(900, 700)
    # every setting the pinhole camera tests rely on, whatever an earlier test stored
    w.settings.pinhole_paper = "10 × 15 cm"
    w.settings.pinhole_w = PAPER_W
    w.settings.pinhole_h = PAPER_H
    w.settings.pinhole_focal = FOCAL
    w.settings.pinhole_t = T
    w.settings.pinhole_fit = FIT
    w.settings.pinhole_tripod = True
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


def accept_with(**kw):
    """Patch `exec` so the dialog is filled with `kw` and accepted: a number to the spin
    boxes, True/False to the check box and a string to the combo."""
    def fill(dlg):
        for key, value in kw.items():
            widget = getattr(dlg, key)
            if hasattr(widget, "findData"):
                widget.setCurrentIndex(max(0, widget.findData(value)))
            elif hasattr(widget, "setChecked"):
                widget.setChecked(bool(value))
            elif hasattr(widget, "value"):
                widget.setValue(float(value))
            else:
                widget.setValue(value)
        return QDialog.Accepted
    return fill


def test_the_pinhole_camera_follows_the_picture_frame_in_the_laser_menu(win):
    labels = menu_labels(win, "Laser and Mill")
    assert labels.index("Pinhole Camera") == labels.index("Picture Frame") + 1
    assert labels.index("Shadow Box") == labels.index("Pinhole Camera") + 1


def test_the_dialog_shows_the_optics_and_the_size_of_the_camera(win):
    dlg = PinholeCameraDialog(win)
    made_ = made()
    W, H, D = made_["size"]
    want = made_["note"] + "\n" + "{} parts, {} × {} × {} mm".format(
        len(made_["parts"]), f"{round(W, 1):g}", f"{round(H, 1):g}", f"{round(D, 1):g}")
    assert dlg.info.text() == want
    assert dlg.ok.isEnabled()
    assert dlg.options()["focal"] == pytest.approx(FOCAL)
    assert dlg.focal.value() == pytest.approx(FOCAL)
    dlg.reject()


def test_the_dialog_takes_the_automatic_focal_length(win):
    dlg = PinholeCameraDialog(win)
    dlg.focal.setValue(0.0)
    assert dlg.focal.text() == "Automatic", "0 is the automatic focal length"
    assert dlg.options()["focal"] is None
    # Automatic takes half the diagonal of the paper: a wider view than the test focal
    auto = pinhole_camera.pinhole_camera(paper="10 × 15 cm", focal=None, t=T, fit=FIT)
    assert auto["focal"] == pytest.approx(0.5 * math.hypot(PAPER_W, PAPER_H))
    assert dlg.info.text().startswith(auto["note"])
    assert dlg.ok.isEnabled()
    dlg.reject()


def test_the_tripod_check_box_says_what_it_is(win):
    # a check box on a row without a label needs its own text
    dlg = PinholeCameraDialog(win)
    assert dlg.tripod.text() == "Tripod nut"
    dlg.reject()


def test_the_width_and_height_are_only_enabled_for_a_sheet_of_your_own(win):
    dlg = PinholeCameraDialog(win)
    assert not dlg.width.isEnabled(), "a format is chosen: the spins are out of reach"
    assert not dlg.height.isEnabled()
    dlg.paper.setCurrentIndex(dlg.paper.findData("custom"))
    assert dlg.width.isEnabled() and dlg.height.isEnabled()
    assert dlg.options()["paper"] is None
    dlg.reject()


def test_the_dialog_says_why_there_is_no_camera(win):
    dlg = PinholeCameraDialog(win)
    dlg.focal.setValue(10.0)                 # below the shortest focal length
    assert not dlg.ok.isEnabled()
    assert dlg.info.text(), "the error says nothing"
    assert dlg.preview.cut == [], "the preview still shows the last parts"
    assert dlg.table.item(0, 1).text() == "—", "the table still shows the last times"
    dlg.focal.setValue(FOCAL)
    assert dlg.ok.isEnabled()
    dlg.reject()


def test_the_exposure_table_shows_the_times_for_the_f_number(win):
    dlg = PinholeCameraDialog(win)
    rows = made()["exposure"]
    assert dlg.table.rowCount() == len(rows)
    assert dlg.table.columnCount() == 4
    for r, row in enumerate(rows):
        assert dlg.table.item(r, 0).text() == f"{int(row[0])}"
        for c in (1, 2, 3):
            assert dlg.table.item(r, c).text() == pinhole_camera.exposure_text(row[c])
    dlg.reject()


def test_the_preview_draws_the_flat_parts(win):
    dlg = PinholeCameraDialog(win)
    dlg.show()
    QCoreApplication.processEvents()
    img = dlg.preview.grab().toImage().convertToFormat(QImage.Format_ARGB32)
    a = np.frombuffer(img.bits(), dtype=np.uint8).reshape(img.height(), img.width(), 4)
    rgb = a[:, :, [2, 1, 0]].astype(int)            # ARGB32 in memory is blue first
    red = (rgb[:, :, 0] > rgb[:, :, 1] + 25) & (rgb[:, :, 0] > rgb[:, :, 2] + 25)
    assert int(red.sum()) > 500, "the cut lines are not drawn"
    dlg.reject()


def test_the_command_puts_the_parts_on_the_cut_layer_in_one_undo_step(win, monkeypatch):
    monkeypatch.setattr(app_module.QDialog, "exec",
                        accept_with(paper="10 × 15 cm", focal=FOCAL, t=T, fit=FIT))
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    added = win.pinhole_camera_dialog()
    made_ = made()
    assert added and len(added) == len(made_["cut"])
    assert len(win.doc.undo_stack) == steps + 1, "the camera is not one undo step"
    cut = win.doc.sheet.default_layer("cut")
    assert all(p.layer == cut for p in added)
    assert all(p.closed for p in added)
    assert all(p in win.sheet_view.selected_paths() for p in added), "nothing is selected"
    assert "pinhole camera" in win.hint.text()
    win.doc.undo()
    assert win.doc.sheet.paths == before, "one undo step does not undo all"


def test_the_command_takes_the_free_place_next_to_the_drawing(win, monkeypatch):
    sheet = win.doc.sheet
    sheet.add_path([[0.0, 0.0], [40.0, 0.0], [40.0, 30.0], [0.0, 30.0]], closed=True,
                   layer=sheet.default_layer("cut"))
    monkeypatch.setattr(app_module.QDialog, "exec", accept_with(paper="10 × 15 cm"))
    added = win.pinhole_camera_dialog()
    pts = np.vstack([np.asarray(p.pts, dtype=float) for p in added])
    assert float(pts[:, 0].min()) == pytest.approx(40.0 + float(sheet.sheet_gap or 0.0))


def test_the_settings_come_back_on_the_next_dialog(win, monkeypatch):
    monkeypatch.setattr(app_module.QDialog, "exec",
                        accept_with(paper="custom", width=120.0, height=90.0, focal=100.0,
                                    t=4.0, fit=0.2, tripod=False))
    win.pinhole_camera_dialog()
    s = app_module.Settings()
    assert s.pinhole_paper == "custom"
    assert s.pinhole_w == pytest.approx(120.0)
    assert s.pinhole_h == pytest.approx(90.0)
    assert s.pinhole_focal == pytest.approx(100.0)
    assert s.pinhole_t == pytest.approx(4.0)
    assert s.pinhole_fit == pytest.approx(0.2)
    assert not s.pinhole_tripod

    seen = {}

    def look(dlg):
        seen["paper"] = dlg.paper.currentData()
        seen["w"] = dlg.width.value()
        seen["h"] = dlg.height.value()
        seen["focal"] = dlg.focal.value()
        seen["t"] = dlg.t.value()
        seen["fit"] = dlg.fit.value()
        seen["tripod"] = dlg.tripod.isChecked()
        return QDialog.Rejected

    monkeypatch.setattr(app_module.QDialog, "exec", look)
    assert win.pinhole_camera_dialog() is None
    assert seen == {"paper": "custom", "w": 120.0, "h": 90.0, "focal": 100.0, "t": 4.0,
                    "fit": 0.2, "tripod": False}, seen


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))