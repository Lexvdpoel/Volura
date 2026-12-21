"""Clock Face: a face for a quartz clock movement, for the laser.

`volura.clock_face` draws the face as data: the outline (a round or a rounded square),
the hour and minute marks, the numerals (Arabic, Roman or none), the centre hole for
the spindle of a quartz movement and an optional keyhole hanger, as cut loops and
engrave loops. The window puts them on the cut and engrave layers in one undo step.

These tests (Qt offscreen) measure the outline, the marks, the numerals and the holes,
the refusals (a size or a hole outside its range, numerals that do not fit) and the
place in the interface (the Laser and Mill menu next to Jigsaw Puzzle, the dialog that
remembers its settings, the layers in one undo step).

Run with:  python -m pytest tests/test_clock_face.py
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtGui import QImage  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QMenu  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import clock_face, fonts  # noqa: E402
from volura.vector2d import polygon_area  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

SIZE = 200.0
OPTIONS = {"shape": "round", "size": SIZE, "radius": 10.0, "marks": "lines", "minutes": True,
           "numerals": "arabic", "only_quarters": False, "num_height": 0.0, "family": "",
           "bold": False, "hole_d": 7.5, "keyhole": True}


def face(**over):
    """A face from the dialog options of `OPTIONS`, with `over` on top."""
    o = dict(OPTIONS)
    o.update(over)
    return clock_face.clock_face(
        shape=o["shape"], size=o["size"], radius=o["radius"], marks_style=o["marks"],
        minutes=o["minutes"], numerals=o["numerals"], only_quarters=o["only_quarters"],
        family=o["family"] or None, bold=o["bold"], hole_d=o["hole_d"],
        keyhole=o["keyhole"], num_height=o["num_height"] or None)


def need_fonts():
    if not fonts.has_fonts():
        pytest.skip("this system has no fonts, so there are no letters to test")


def overlaps(a, b, tol=1e-6):
    """Two numeral boxes (x0, y0, x1, y1) that share more than a hair of area."""
    return (min(a[2], b[2]) - max(a[0], b[0]) > tol
            and min(a[3], b[3]) - max(a[1], b[1]) > tol)


def centre(box):
    return 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])


def ink(widget):
    """How many pixels of a widget are not white: what its paintEvent drew."""
    img = widget.grab().toImage().convertToFormat(QImage.Format_ARGB32)
    a = np.frombuffer(img.bits(), dtype=np.uint8).reshape(img.height(), img.width(), 4)
    return int(np.count_nonzero(a[:, :, :3].min(axis=2) < 200))


@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()            # handle the deferred initial view now
    w.resize(900, 600)
    w.settings.clock_face_shape = "round"
    w.settings.clock_face_size = SIZE
    w.settings.clock_face_radius = 10.0
    w.settings.clock_face_marks = "lines"
    w.settings.clock_face_minutes = True
    w.settings.clock_face_numerals = "arabic"
    w.settings.clock_face_only_quarters = False
    w.settings.clock_face_height = 0.0
    w.settings.clock_face_family = ""
    w.settings.clock_face_bold = False
    w.settings.clock_face_hole = 7.5
    w.settings.clock_face_keyhole = True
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

def test_the_round_face_has_its_diameter_and_runs_counter_clockwise():
    loop = clock_face.face_outline("round", SIZE)
    r = np.hypot(loop[:, 0], loop[:, 1])
    assert r.max() == pytest.approx(SIZE / 2.0, abs=1e-9)
    assert r.min() >= SIZE / 2.0 - 0.05, "the chord error stays under 0.05 mm"
    assert polygon_area(loop) > 0, "the outline runs counter-clockwise"


def test_the_square_face_has_its_side_and_its_corners_are_clamped():
    loop = clock_face.face_outline("square", SIZE, 10.0)
    assert np.allclose(loop.min(axis=0), -SIZE / 2.0)
    assert np.allclose(loop.max(axis=0), SIZE / 2.0)
    assert polygon_area(loop) > 0
    want = SIZE ** 2 - (4.0 - np.pi) * 10.0 ** 2       # the corners take a little off
    assert abs(polygon_area(loop) - want) < 3.0        # and the chords a little more
    sharp = clock_face.face_outline("square", SIZE, 0.0)
    assert len(sharp) == 4
    blunt = clock_face.face_outline("square", SIZE, 500.0)   # clamped to half the side
    assert abs(polygon_area(blunt) - np.pi * (SIZE / 2.0) ** 2) < 25.0
    with pytest.raises(ValueError):
        clock_face.face_outline("triangle", SIZE)


# ------------------------------------------------------------------ the marks

def test_the_marks_are_sixty_loops_with_minutes_and_twelve_without():
    assert len(clock_face.marks(SIZE)) == 60
    assert len(clock_face.marks(SIZE, minutes=False)) == 12
    assert clock_face.marks(SIZE, "none") == []
    with pytest.raises(ValueError):
        clock_face.marks(SIZE, "squiggles")


def test_every_mark_lies_inside_the_face_with_its_outer_end_inset():
    inset, width = 4.0, 1.5
    r_out = SIZE / 2.0 - inset
    for m in clock_face.marks(SIZE):
        r = np.hypot(m[:, 0], m[:, 1])
        assert r.min() >= r_out - 8.0 - 1e-6, "no mark reaches deeper than the hour marks"
        assert r.max() <= np.hypot(r_out, width / 2.0) + 1e-6, "the outer end is `inset` inside"


def test_the_twelve_mark_sits_on_the_top_and_the_three_on_the_right():
    ms = clock_face.marks(SIZE, minutes=False)
    top = max(ms, key=lambda m: m[:, 1].max())
    assert top[:, 1].max() == pytest.approx(SIZE / 2.0 - 4.0, abs=1e-9)
    assert top[:, 0].min() == pytest.approx(-0.75) and top[:, 0].max() == pytest.approx(0.75)
    right = max(ms, key=lambda m: m[:, 0].max())
    assert right[:, 0].max() == pytest.approx(SIZE / 2.0 - 4.0, abs=1e-9)
    assert right[:, 1].min() == pytest.approx(-0.75) and right[:, 1].max() == pytest.approx(0.75)


def test_dots_are_round_and_the_hour_dots_are_twice_the_minute_dots():
    ds = clock_face.marks(SIZE, "dots")
    assert len(ds) == 60
    radii = []
    for d in ds:
        c = d.mean(axis=0)
        r = np.hypot(d[:, 0] - c[0], d[:, 1] - c[1])
        assert r.max() - r.min() < 0.06, "a dot is a circle"
        radii.append(0.5 * (r.max() + r.min()))
    assert sum(1 for r in radii if r > 1.0) == 12, "twelve hour dots"
    assert sum(1 for r in radii if r <= 1.0) == 48, "48 minute dots"


# ------------------------------------------------------------------ the numerals

def test_the_arabic_numerals_stand_where_the_hours_are():
    need_fonts()
    p = clock_face.numeral_placements(SIZE)
    assert len(p) == 12
    x, y = centre(p[0][1])                       # 12 at the top
    assert abs(x) < 0.5 and y > 0
    x, y = centre(p[3][1])                       # 3 on the right
    assert x > 0 and abs(y) < 0.5
    x, y = centre(p[6][1])                       # 6 at the bottom
    assert abs(x) < 0.5 and y < 0


def test_roman_uses_iv_and_not_four_iiis():
    texts = clock_face.numeral_texts("roman")
    assert len(texts) == 12
    assert texts[0] == "XII" and texts[4] == "IV" and "IIII" not in texts
    assert clock_face.numeral_texts("arabic")[0] == "12"
    assert clock_face.numeral_texts("none") == []


def test_the_numeral_boxes_stay_clear_of_each_other_and_of_the_marks():
    need_fonts()
    p = clock_face.numeral_placements(SIZE)
    r_marks = SIZE / 2.0 - 4.0 - 8.0             # the inner end of the hour marks
    for _loops, box in p:
        corners = [(box[0], box[1]), (box[0], box[3]), (box[2], box[1]), (box[2], box[3])]
        assert max(np.hypot(x, y) for x, y in corners) <= r_marks, "inside the marks"
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            assert not overlaps(p[i][1], p[j][1]), f"numerals {i} and {j} overlap"


def test_only_quarters_keeps_four_numerals_and_none_keeps_nothing():
    need_fonts()
    assert len(clock_face.numeral_placements(SIZE, only_quarters=True)) == 4
    assert clock_face.numerals(SIZE, "none") == []


# ------------------------------------------------------------------ the holes

def test_the_centre_hole_has_its_diameter():
    h = clock_face.centre_hole(7.5)
    r = np.hypot(h[:, 0], h[:, 1])
    assert r.max() == pytest.approx(3.75, abs=1e-9)
    assert r.min() >= 3.75 - 0.05
    assert polygon_area(h) > 0


def test_the_keyhole_hides_below_the_top_and_clears_the_centre():
    k = clock_face.keyhole(SIZE, "round")
    top = SIZE / 2.0
    assert k[:, 1].max() == pytest.approx(top - 0.12 * SIZE, abs=0.5)
    assert abs(0.5 * (k[:, 0].min() + k[:, 0].max())) < 1e-9, "on the vertical axis"
    r = np.hypot(k[:, 0], k[:, 1])
    assert r.max() < top, "inside the round face"
    assert r.min() > 3.75 + 1.0, "well clear of the centre hole"
    assert polygon_area(k) > 0
    assert clock_face.keyhole(SIZE, "round", enabled=False) is None
    with pytest.raises(ValueError):
        clock_face.keyhole(SIZE, "round", d_head=8.0, d_slot=9.0)
    with pytest.raises(ValueError):
        clock_face.keyhole(SIZE, "round", length=1.0)


# ------------------------------------------------------------------ what is refused

def test_a_face_outside_the_sizes_or_a_hole_outside_its_range_is_refused():
    with pytest.raises(ValueError):
        clock_face.clock_face(size=59)
    with pytest.raises(ValueError):
        clock_face.clock_face(size=601)
    with pytest.raises(ValueError):
        clock_face.clock_face(hole_d=2)
    clock_face.clock_face(size=60, numerals="none")     # the bounds themselves are fine
    clock_face.clock_face(size=600)
    clock_face.clock_face(hole_d=3)
    clock_face.clock_face(hole_d=12)


def test_numerals_that_do_not_fit_are_refused_with_the_size():
    need_fonts()
    with pytest.raises(ValueError, match="60 mm"):
        clock_face.clock_face(size=60, num_height=30)


def test_at_moves_the_whole_face():
    a = clock_face.clock_face(size=150, numerals="none", at=(30, -20))
    b = clock_face.clock_face(size=150, numerals="none")
    assert a["cut"] and a["engrave"]
    for kind in ("cut", "engrave"):
        assert len(a[kind]) == len(b[kind])
        for q, r in zip(a[kind], b[kind]):
            assert np.allclose(q - np.array([30.0, -20.0]), r)


# ------------------------------------------------------------------ in the window

def test_the_clock_face_follows_the_layered_sign_in_the_laser_menu(win):
    labels = menu_labels(win, "Laser and Mill")
    assert labels.index("Christmas Ornament") == labels.index("Shadow Box") + 1
    assert labels.index("Mobile") == labels.index("Christmas Ornament") + 1
    assert labels.index("Clock Face") == labels.index("Mobile") + 1


def test_the_command_puts_the_face_on_the_layers_in_one_undo_step(win):
    need_fonts()
    made = face()
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    added = win.make_clock_face(OPTIONS)
    assert added and len(added) == len(made["cut"]) + len(made["engrave"])
    assert len(win.doc.undo_stack) == steps + 1, "the face is not one undo step"
    cut = win.doc.sheet.default_layer("cut")
    engrave = win.doc.sheet.default_layer("engrave")
    assert all(p.layer == cut and p.closed for p in added[:len(made["cut"])])
    assert all(p.layer == engrave and p.closed for p in added[len(made["cut"]):])
    assert all(p in win.sheet_view.selected_paths() for p in added)
    assert "200" in win.hint.text()
    win.doc.undo()
    assert win.doc.sheet.paths == before


def test_the_face_sits_in_the_middle_of_the_sheet_or_in_its_own_corner(win):
    sheet = win.doc.sheet
    sheet.sheet_w, sheet.sheet_h = 300.0, 200.0
    added = win.make_clock_face(OPTIONS)
    pts = np.vstack([np.asarray(p.pts, dtype=float) for p in added])
    assert float(pts[:, 0].min()) == pytest.approx(150.0 - SIZE / 2.0)
    assert float(pts[:, 1].min()) == pytest.approx(100.0 - SIZE / 2.0)
    sheet.sheet_w = sheet.sheet_h = None
    added = win.make_clock_face(OPTIONS)
    pts = np.vstack([np.asarray(p.pts, dtype=float) for p in added])
    assert np.allclose(pts.min(axis=0), [0.0, 0.0]), "without a sheet it starts in the corner"


def test_a_face_that_does_not_fit_is_a_clear_text(win):
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    assert win.make_clock_face({**OPTIONS, "size": 59}) is None
    assert win.doc.sheet.paths == before, "nothing is added when the face fails"
    assert len(win.doc.undo_stack) == steps
    assert "60" in win.hint.text()


def test_an_accepted_dialog_puts_the_face_on_the_worksheet(win, monkeypatch):
    need_fonts()

    def fill(dlg):
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    made = face()
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    added = win.clock_face_dialog()
    assert added and len(added) == len(made["cut"]) + len(made["engrave"])
    assert len(win.doc.undo_stack) == steps + 1
    win.doc.undo()
    assert win.doc.sheet.paths == before


def test_the_dialog_starts_at_the_last_values_and_remembers_the_new_ones(win, monkeypatch):
    need_fonts()
    seen = []

    def fill(dlg):
        seen.append((dlg.size.value(), dlg.hole.value(), dlg.shape.currentData(),
                     dlg.minutes.isChecked(), dlg.keyhole.isChecked(),
                     dlg.num_height.specialValueText()))
        if len(seen) == 1:
            dlg.size.setValue(180.0)
            dlg.numerals.setCurrentIndex(1)          # Roman
            dlg.keyhole.setChecked(False)
            return QDialog.Accepted
        return QDialog.Rejected

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.clock_face_dialog()
    assert seen[0] == (pytest.approx(200.0), pytest.approx(7.5), "round", True, True,
                       "Automatic")
    assert (win.settings.clock_face_size, win.settings.clock_face_numerals) == (180.0, "roman")
    assert win.settings.clock_face_keyhole is False
    s = app_module.Settings()
    assert (s.clock_face_size, s.clock_face_numerals, s.clock_face_keyhole) == (180.0, "roman",
                                                                                False)
    win.clock_face_dialog()
    assert seen[1] == (pytest.approx(180.0), pytest.approx(7.5), "round", True, False,
                       "Automatic"), "the next dialog starts where the last one left off"


def test_the_preview_draws_the_face(win):
    need_fonts()
    from volura.sheet_dialogs import ClockFaceDialog
    dlg = ClockFaceDialog(win)
    dlg.preview.set_face(face())
    QCoreApplication.processEvents()
    assert ink(dlg.preview) > 100, "the preview drew nothing"
    dlg.preview.set_face(None)
    QCoreApplication.processEvents()      # an empty face says "no cut lines", no crash
    dlg.close()

def test_the_keyhole_never_cuts_through_a_numeral():
    for kind in ("roman", "arabic"):
        face = clock_face.clock_face(numerals=kind, keyhole=True)
        hanger = face["cut"][-1]
        lo, hi = hanger.min(axis=0), hanger.max(axis=0)
        for _loops, box in clock_face.numeral_placements(200, kind, None, None, None, False,
                                                         False):
            assert not clock_face._boxes_overlap((lo[0], lo[1], hi[0], hi[1]), box), kind
        assert lo[1] > 7.5 / 2, "and it stays clear of the centre hole"
