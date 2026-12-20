"""Print and cut: the registration marks, the 1:1 PDF and the fit to the marks.

`volura/print_cut.py` works on plain numbers: `marks` puts three centres around a
bounding box (bottom left, top left, bottom right - never top right, so a sheet fed
rotated cannot fit), `mark_loops` draws one mark as a filled circle with a thin cross,
`fit` works out the affine transform from the design centres to the measured machine
positions and `warnings` says what the printer and the sheet must not have done. The
window puts the marks on the "Registration marks" layer (operation "none", so no machine
sees them), writes the artwork and the marks as a PDF at 1:1 and moves the cut paths
onto the print in one undo step.

These tests (Qt offscreen) check the marks, the fit and its warnings, that the marks
layer never reaches the laser, the PDF on its pages, and the three commands end to end.

Run with:  python -m pytest tests/test_print_cut.py
"""
import os
import re
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QMenu  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import gcode, print_cut  # noqa: E402
from volura.sheet_dialogs import AlignMarksDialog, PrintCutExportDialog  # noqa: E402
from volura.vector2d import Drawing, default_layers, next_src  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])


def dots(text):
    """A line of numbers with decimal points, whatever the locale writes (100,0 in Dutch)."""
    import re
    return re.sub(r"(\d),(\d)", r"\1.\2", text)


def square(x=0.0, y=0.0, w=40.0, h=20.0):
    """A closed rectangle as points, counter clockwise."""
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=float)


def turn(scale=1.0, angle=0.0, dx=0.0, dy=0.0):
    """The 2x2 part and the offset of a uniform scale, a turn and a shift."""
    a = np.radians(angle)
    lin = scale * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return lin, np.array([dx, dy])


def clean(text):
    return text.replace("&", "").replace("…", "").replace("...", "").strip()


def menu_labels(win, title):
    for m in win.menuBar().findChildren(QMenu):
        if clean(m.title()) == title:
            return [clean(a.text()) for a in m.actions() if not a.isSeparator()]
    raise AssertionError(f"no menu {title}")


def mediabox(path):
    """The MediaBox of the first page of a PDF, in points."""
    with open(path, "rb") as f:
        data = f.read()
    hit = re.findall(rb"MediaBox \[([^\]]+)\]", data)
    assert hit, "no MediaBox in the PDF"
    return [float(v) for v in hit[0].split()]


def marks_on(sheet):
    """The paths on the registration marks layer."""
    return [p for p in sheet.paths if p.layer in print_cut.marks_layer_names()]


# ------------------------------------------------------------------ the marks

def test_the_marks_stand_outside_three_corners_and_never_at_the_top_right():
    got = print_cut.marks((0.0, 0.0, 40.0, 20.0), 5.0)
    assert got == [(-5.0, -5.0), (-5.0, 25.0), (45.0, -5.0)]
    bl, tl, br = got
    assert bl[0] < 0.0 and bl[1] < 0.0, "bottom left stands out to the left and down"
    assert tl[0] < 0.0 and tl[1] > 20.0, "top left stands out to the left and up"
    assert br[0] > 40.0 and br[1] < 0.0, "bottom right stands out to the right and down"
    assert not any(x > 40.0 and y > 20.0 for x, y in got), "no mark at the top right"
    assert print_cut.marks((0.0, 0.0, 40.0, 20.0), 30.0)[0] == (-30.0, -30.0)


def test_a_mark_is_a_filled_circle_with_a_thin_cross():
    loops = print_cut.mark_loops((10.0, 20.0), 5.0)
    assert len(loops) == 3, "a circle and two thin bars"
    circle, hbar, vbar = loops
    assert len(circle) == print_cut.CIRCLE_POINTS
    r = np.hypot(circle[:, 0] - 10.0, circle[:, 1] - 20.0)
    assert r == pytest.approx(2.5, abs=1e-9), "the circle has the diameter of the mark"
    for bar in (hbar, vbar):
        assert len(bar) == 4
    assert hbar[:, 0].max() - hbar[:, 0].min() == pytest.approx(1.5 * 5.0)
    assert hbar[:, 1].max() - hbar[:, 1].min() == pytest.approx(print_cut.CROSS_WIDTH)
    assert vbar[:, 1].max() - vbar[:, 1].min() == pytest.approx(1.5 * 5.0)
    assert vbar[:, 0].max() - vbar[:, 0].min() == pytest.approx(print_cut.CROSS_WIDTH)


# ------------------------------------------------------------------ the fit

def test_the_fit_recovers_a_known_transform():
    lin, off = turn(1.01, 2.0, 30.0, 40.0)
    design = np.array(print_cut.marks((0.0, 0.0, 40.0, 20.0)))
    machine = design @ lin.T + off
    m, info = print_cut.fit(design, machine)
    assert m == pytest.approx(np.hstack((lin, off.reshape(2, 1))), abs=1e-9)
    assert info["scale_x"] == pytest.approx(1.01, abs=1e-9)
    assert info["scale_y"] == pytest.approx(1.01, abs=1e-9)
    assert info["rotation"] == pytest.approx(2.0, abs=1e-9)
    assert info["residual"] < 1e-9, "three marks are exact"


def test_the_identity_fit_has_nothing_to_check():
    design = print_cut.marks((0.0, 0.0, 40.0, 20.0))
    _m, info = print_cut.fit(design, design)
    assert info["scale_x"] == pytest.approx(1.0, abs=1e-9)
    assert info["scale_y"] == pytest.approx(1.0, abs=1e-9)
    assert info["rotation"] == pytest.approx(0.0, abs=1e-9)
    assert info["shear"] == pytest.approx(0.0, abs=1e-9)
    assert print_cut.warnings(info) == []


def test_four_marks_with_noise_leave_a_residual():
    lin, off = turn(1.01, 2.0, 30.0, 40.0)
    design = np.vstack((np.array(print_cut.marks((0.0, 0.0, 40.0, 20.0))),
                        [(10.0, 10.0)]))
    rng = np.random.default_rng(7)
    machine = design @ lin.T + off + rng.normal(0.0, 0.3, (4, 2))
    _m, info = print_cut.fit(design, machine)
    assert info["residual"] > 0.0, "the noise cannot be fitted away exactly"


def test_marks_on_one_line_cannot_place_the_cut():
    with pytest.raises(ValueError) as exc:
        print_cut.fit([(0.0, 0.0), (10.0, 0.0), (20.0, 0.0)],
                      [(0.0, 0.0), (10.0, 0.0), (20.0, 0.0)])
    assert str(exc.value) == ("The marks lie on one line: Volura can't work out "
                              "the position from them.")


def test_marks_measured_on_one_line_are_refused_too():
    design = print_cut.marks((0.0, 0.0, 40.0, 20.0))
    with pytest.raises(ValueError):
        print_cut.fit(design, [(0.0, 0.0), (10.0, 0.0), (20.0, 0.0)])


def test_two_marks_are_not_enough():
    with pytest.raises(ValueError) as exc:
        print_cut.fit([(0.0, 0.0), (10.0, 0.0)], [(0.0, 0.0), (10.0, 0.0)])
    assert str(exc.value) == "At least three marks are needed to place the cut."


def test_every_mark_needs_a_position():
    with pytest.raises(ValueError) as exc:
        print_cut.fit(print_cut.marks((0.0, 0.0, 40.0, 20.0)), [(0.0, 0.0), (1.0, 1.0)])
    assert str(exc.value) == "Every mark needs a measured position."


# ------------------------------------------------------------------ the warnings

def test_a_print_that_is_three_per_cent_larger_is_reported():
    info = {"scale_x": 1.03, "scale_y": 1.03, "rotation": 0.0, "shear": 0.0,
            "residual": 0.0}
    got = print_cut.warnings(info)
    assert len(got) == 1
    assert got[0].startswith("The print is 3.0 % larger than the drawing:")
    assert "100 %" in got[0]


def test_a_print_that_is_smaller_is_reported_too():
    info = {"scale_x": 0.975, "scale_y": 0.975, "rotation": 0.0, "shear": 0.0,
            "residual": 0.0}
    got = print_cut.warnings(info)
    assert len(got) == 1
    assert got[0].startswith("The print is 2.5 % smaller than the drawing:")


def test_a_sheet_turned_fifteen_degrees_is_reported():
    info = {"scale_x": 1.0, "scale_y": 1.0, "rotation": 15.0, "shear": 0.0,
            "residual": 0.0}
    got = print_cut.warnings(info)
    assert len(got) == 1
    assert got[0] == "The sheet is turned 15.0°: is it fed the right way round?"


def test_a_skewed_sheet_is_reported():
    info = {"scale_x": 1.0, "scale_y": 1.0, "rotation": 0.0, "shear": 2.0,
            "residual": 0.0}
    got = print_cut.warnings(info)
    assert len(got) == 1
    assert got[0] == "The sheet looks skewed by 2.0°: check the measured positions."


# ------------------------------------------------------------------ the laser job

def test_the_marks_layer_never_reaches_the_laser():
    d = Drawing(layers=default_layers())
    d.ensure_layer(print_cut.marks_layer(), "#000000", "none")
    d.add_path(square(0.0, 0.0, 20.0, 20.0), closed=True, layer=d.default_layer("cut"))
    for centre in ((100.0, 100.0), (100.0, 200.0), (200.0, 100.0)):
        for loop in print_cut.mark_loops(centre, 5.0):
            d.add_path(loop, closed=True, layer=print_cut.marks_layer())
    assert d.layers[print_cut.marks_layer()].op == "none"
    text = gcode.grbl_laser(d)
    assert "Registration marks" not in text, "the marks are not a laser layer"
    coords = [float(v) for v in re.findall(r"[XY](-?\d+\.\d+)", text)]
    assert coords, "the square is cut"
    assert max(coords) < 50.0, "only the square, far from the marks, is in the job"


# ------------------------------------------------------------------ in the window

@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    w.doc.dirty = False
    # the marks dialog remembers its numbers; every test starts at the same ones
    w.settings.printcut_offset, w.settings.printcut_size = 5.0, 5.0
    QCoreApplication.processEvents()
    w.resize(900, 600)
    yield w
    w.doc.dirty = False
    w.close()


def accept_dialog(monkeypatch):
    monkeypatch.setattr(app_module.QDialog, "exec", lambda dlg: QDialog.Accepted)


def shape(win, pts, filled=False, layer=None):
    """A closed path on the worksheet, selected."""
    sheet = win.doc.sheet
    p = sheet.add_path(pts, closed=True, layer=layer or sheet.default_layer("cut"),
                       filled=filled, src=next_src(sheet.paths))
    win.set_mode("2d")
    win.sheet_view.add_to_selection([p])
    return p


def test_print_and_cut_follows_the_stencil_in_the_laser_menu(win):
    labels = menu_labels(win, "Laser and Mill")
    assert labels.index("Print and Cut") == labels.index("Make Stencil") + 1
    flat = [clean(a.text()) for a in win.flat_actions(win.laser_menu)]
    i = flat.index("Make Stencil")
    assert flat[i + 1:i + 4] == ["Add Registration Marks", "Export for Printing",
                                 "Align to the Marks"]


def test_the_marks_land_around_the_selection_in_one_undo_step(win, monkeypatch):
    accept_dialog(monkeypatch)
    shape(win, square(0.0, 0.0, 40.0, 20.0))
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    made = win.print_cut_marks_dialog()
    assert len(win.doc.undo_stack) == steps + 1, "one undo step for all the marks"
    assert made and len(made) == 9, "three marks of a circle and a cross each"
    on_layer = marks_on(win.doc.sheet)
    assert len(on_layer) == 9
    assert win.doc.sheet.layers[on_layer[0].layer].op == "none", \
        "the marks layer goes to no machine"
    groups: dict = {}
    for p in on_layer:
        groups.setdefault(int(p.src), []).append(p)
    assert len(groups) == 3, "three marks, one source number each"
    got = sorted(tuple(np.round(np.mean([q.pts.mean(axis=0) for q in ps], axis=0), 3))
                 for ps in groups.values())
    assert got == [(-5.0, -5.0), (-5.0, 25.0), (45.0, -5.0)], \
        "the marks stand around the corners of the square"
    win.doc.undo()
    assert win.doc.sheet.paths == before, "undo takes the marks away again"


def test_the_marks_dialog_starts_at_the_last_values_and_remembers_the_new_ones(win,
                                                                               monkeypatch):
    win.settings.printcut_offset, win.settings.printcut_size = 8.0, 6.0
    seen = {}

    def fill(dlg):
        seen["start"] = (round(dlg.offset.value(), 1), round(dlg.size.value(), 1))
        dlg.offset.setValue(10.0)
        dlg.size.setValue(4.0)
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    shape(win, square(0.0, 0.0, 40.0, 20.0))
    win.print_cut_marks_dialog()
    assert seen["start"] == (8.0, 6.0)
    assert win.settings.printcut_offset == pytest.approx(10.0)
    assert win.settings.printcut_size == pytest.approx(4.0)
    s = app_module.Settings()
    assert (s.printcut_offset, s.printcut_size) == (pytest.approx(10.0),
                                                    pytest.approx(4.0))


def test_the_marks_layer_is_made_once_and_reused(win, monkeypatch):
    accept_dialog(monkeypatch)
    shape(win, square(0.0, 0.0, 40.0, 20.0))
    win.apply_print_cut_marks({"offset": 5.0, "size": 5.0})
    win.apply_print_cut_marks({"offset": 5.0, "size": 5.0})
    names = [n for n in win.doc.sheet.layers if n in print_cut.marks_layer_names()]
    assert names == [print_cut.marks_layer()], "one marks layer, however often asked"
    assert len(marks_on(win.doc.sheet)) == 18


def test_a_marks_layer_that_was_a_cut_layer_becomes_print_only(win, monkeypatch):
    accept_dialog(monkeypatch)
    sheet = win.doc.sheet
    sheet.ensure_layer(print_cut.marks_layer(), "#ff0000", "cut")
    shape(win, square(0.0, 0.0, 40.0, 20.0))
    win.apply_print_cut_marks({"offset": 5.0, "size": 5.0})
    assert sheet.layers[print_cut.marks_layer()].op == "none", \
        "the marks are printed, never cut, whatever the layer did"
    assert len(marks_on(sheet)) == 9


def test_adding_marks_without_a_selection_says_so(win, monkeypatch):
    def no_dialog(dlg):
        raise AssertionError("nothing selected: the dialog should not open")

    monkeypatch.setattr(app_module.QDialog, "exec", no_dialog)
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    assert win.print_cut_marks_dialog() is None
    assert len(win.doc.undo_stack) == steps, "no undo step for nothing"
    assert win.doc.sheet.paths == before
    assert win.hint.text() == "Select the shapes to print first."


def test_aligning_without_marks_or_selection_says_so(win, monkeypatch):
    def no_dialog(dlg):
        raise AssertionError("no marks and no selection: the dialog should not open")

    monkeypatch.setattr(app_module.QDialog, "exec", no_dialog)
    steps = len(win.doc.undo_stack)
    assert win.align_marks_dialog() is None
    assert len(win.doc.undo_stack) == steps
    assert win.hint.text() == ("Add the registration marks first "
                               "(Print and Cut > Add Registration Marks…).")


def test_the_align_dialog_shows_the_result_and_the_warnings(win):
    design = print_cut.marks((0.0, 0.0, 40.0, 20.0))
    dlg = AlignMarksDialog(win, design)
    # the numbers follow the locale, like the spin boxes: 100,0 in Dutch
    assert dots(dlg.result.text()) == "Scale 100.0 % x 100.0 %, turned 0.0°"
    assert dlg.warn.text() == ""
    assert dlg.ok.isEnabled()
    for (x, y), (cx, cy) in zip(dlg.spins, design):
        x.setValue(cx * 1.03)
        y.setValue(cy * 1.03)
    assert dots(dlg.result.text()) == "Scale 103.0 % x 103.0 %, turned 0.0°"
    assert dlg.warn.text().startswith("The print is 3.0 % larger than the drawing:")
    assert dlg.ok.isEnabled(), "a strange sheet is still worth aligning to"


def test_the_align_dialog_refuses_positions_that_cannot_place_the_sheet(win):
    design = print_cut.marks((0.0, 0.0, 40.0, 20.0))
    dlg = AlignMarksDialog(win, design)
    for x, y in dlg.spins:
        x.setValue(0.0)
        y.setValue(0.0)
    assert not dlg.ok.isEnabled()
    assert dlg.error.text() == ("The marks lie on one line: Volura can't work out "
                                "the position from them.")


def test_align_moves_the_selection_onto_the_marks_and_undo_puts_it_back(win, monkeypatch):
    accept_dialog(monkeypatch)
    sq = shape(win, square(0.0, 0.0, 40.0, 20.0))
    win.print_cut_marks_dialog()
    sheet = win.doc.sheet
    design = win.print_cut_design()
    assert np.allclose(np.array(design), [(-5.0, -5.0), (-5.0, 25.0), (45.0, -5.0)],
                       atol=1e-6), "the design positions are the marks around the square"
    lin, off = turn(1.0, 1.0, 10.0, 5.0)
    machine = [tuple(np.asarray(c) @ lin.T + off) for c in design]
    marks_before = [p.pts.copy() for p in marks_on(sheet)]
    sq_before = sq.pts.copy()

    def fill(dlg):
        for (x, y), (mx, my) in zip(dlg.spins, machine):
            x.setValue(mx)
            y.setValue(my)
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    steps = len(win.doc.undo_stack)
    win.sheet_view.set_selection([sq])
    m = win.align_marks_dialog()
    assert len(win.doc.undo_stack) == steps + 1, "one undo step for the alignment"
    # the spin boxes hold three decimals, so the fit sees the positions to 0.001 mm
    assert np.asarray(m) == pytest.approx(np.hstack((lin, off.reshape(2, 1))), abs=1e-3)
    after = next(p for p in sheet.paths if p.src == sq.src)
    assert np.allclose(after.pts, sq_before @ lin.T + off, atol=0.001), \
        "the corners land where the same transform puts them"
    assert all(np.array_equal(p.pts, q) for p, q in zip(marks_on(sheet), marks_before)), \
        "the marks do not move"
    win.doc.undo()
    back = next(p for p in sheet.paths if p.src == sq.src)
    assert np.array_equal(back.pts, sq_before), "undo puts the square back"
    assert all(np.array_equal(p.pts, q) for p, q in zip(marks_on(sheet), marks_before))


def test_align_without_a_selection_moves_everything_but_the_marks(win, monkeypatch):
    accept_dialog(monkeypatch)
    sq = shape(win, square(0.0, 0.0, 40.0, 20.0))
    other = shape(win, square(60.0, 0.0, 10.0, 10.0))
    win.print_cut_marks_dialog()
    win.sheet_view.set_selection([])
    sheet = win.doc.sheet
    design = win.print_cut_design()
    machine = [(cx + 7.0, cy + 3.0) for cx, cy in design]
    sq_before, other_before = sq.pts.copy(), other.pts.copy()
    marks_before = [p.pts.copy() for p in marks_on(sheet)]

    def fill(dlg):
        for (x, y), (mx, my) in zip(dlg.spins, machine):
            x.setValue(mx)
            y.setValue(my)
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.align_marks_dialog()
    assert np.allclose(sq.pts, sq_before + [7.0, 3.0], atol=0.001)
    assert np.allclose(other.pts, other_before + [7.0, 3.0], atol=0.001)
    assert all(np.array_equal(p.pts, q) for p, q in zip(marks_on(sheet), marks_before)), \
        "the marks do not move"


def test_selected_marks_do_not_move_with_the_cut(win, monkeypatch):
    accept_dialog(monkeypatch)
    sq = shape(win, square(0.0, 0.0, 40.0, 20.0))
    win.print_cut_marks_dialog()
    sheet = win.doc.sheet
    design = win.print_cut_design()
    machine = [(cx + 7.0, cy + 2.0) for cx, cy in design]
    sq_before = sq.pts.copy()
    marks_before = [p.pts.copy() for p in marks_on(sheet)]

    def fill(dlg):
        for (x, y), (mx, my) in zip(dlg.spins, machine):
            x.setValue(mx)
            y.setValue(my)
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.sheet_view.set_selection([sq, marks_on(sheet)[0]])
    win.align_marks_dialog()
    assert np.allclose(sq.pts, sq_before + [7.0, 2.0], atol=0.001)
    assert all(np.array_equal(p.pts, q) for p, q in zip(marks_on(sheet), marks_before)), \
        "the marks are the reference and stay where they are"


def test_aligning_a_sheet_of_nothing_but_marks_says_so(win, monkeypatch):
    accept_dialog(monkeypatch)
    shape(win, square(0.0, 0.0, 40.0, 20.0))
    win.print_cut_marks_dialog()
    sheet = win.doc.sheet
    sheet.paths = marks_on(sheet)          # the square is gone: only the marks stay
    win.doc.notify()
    win.sheet_view.set_selection([])
    steps = len(win.doc.undo_stack)
    assert win.align_marks_dialog() is None
    assert len(win.doc.undo_stack) == steps, "nothing to align, so no undo step"
    assert win.hint.text() == ("There are no paths to align: the sheet carries nothing "
                               "but the marks.")


# ------------------------------------------------------------------ the PDF

@pytest.mark.parametrize("page, want", (("a4", (595.0, 842.0)), ("a3", (842.0, 1191.0)),
                                        ("letter", (612.0, 792.0))))
def test_the_pdf_is_written_on_the_chosen_page(win, tmp_path, page, want):
    shape(win, square(0.0, 0.0, 30.0, 20.0), filled=True)
    out = str(tmp_path / "print_cut.pdf")
    n = win.write_print_cut_pdf(out, page)
    assert n == 1
    assert os.path.getsize(out) > 0, "the PDF is not empty"
    box = mediabox(out)
    assert box[2] == pytest.approx(want[0], abs=0.6)
    assert box[3] == pytest.approx(want[1], abs=0.6)


def test_the_hole_of_a_ring_stays_paper_in_the_pdf(win, tmp_path):
    QPdfDocument = pytest.importorskip("PySide6.QtPdf").QPdfDocument
    from PySide6.QtCore import QSize
    sheet = win.doc.sheet
    src = next_src(sheet.paths)
    outer = square(0.0, 0.0, 40.0, 40.0)
    inner = square(10.0, 10.0, 20.0, 20.0)[::-1]
    for pts in (outer, inner):
        sheet.add_path(pts, closed=True, layer=sheet.default_layer("cut"), filled=True, src=src)
    out = str(tmp_path / "ring.pdf")
    win.write_print_cut_pdf(out, print_cut.FIT_PAGE)
    doc = QPdfDocument()
    doc.load(out)
    img = doc.render(0, QSize(300, 300))
    middle = img.pixelColor(150, 150)
    band = img.pixelColor(150, int(300 * (print_cut.FIT_MARGIN + 5.0)
                                    / (40.0 + 2 * print_cut.FIT_MARGIN)))
    paper = lambda c: c.alpha() < 50 or c.lightness() > 200   # noqa: E731
    assert paper(middle), "the hole of the ring is printed over"
    assert not paper(band), "the ring itself is printed"


def test_the_fit_page_is_the_drawing_with_ten_mm_around_it(win, tmp_path):
    shape(win, square(0.0, 0.0, 30.0, 20.0), filled=True)
    out = str(tmp_path / "print_cut.pdf")
    win.write_print_cut_pdf(out, print_cut.FIT_PAGE)
    box = mediabox(out)
    assert box[2] == pytest.approx((30.0 + 2 * print_cut.FIT_MARGIN) * 72.0 / 25.4, abs=0.6)
    assert box[3] == pytest.approx((20.0 + 2 * print_cut.FIT_MARGIN) * 72.0 / 25.4, abs=0.6)


def test_a_drawing_bigger_than_a4_is_refused_on_a4(win):
    shape(win, square(0.0, 0.0, 300.0, 200.0), filled=True)
    dlg = PrintCutExportDialog(win)
    dlg.page.setCurrentIndex(0)                      # A4
    assert dlg.error.text() != ""
    assert not dlg.ok.isEnabled()
    dlg.page.setCurrentIndex(3)                      # Fit the drawing
    assert dlg.error.text() == ""
    assert dlg.ok.isEnabled()


def test_the_writer_refuses_a_drawing_that_is_too_big_for_the_page(win, tmp_path):
    shape(win, square(0.0, 0.0, 300.0, 200.0), filled=True)
    with pytest.raises(ValueError):
        win.write_print_cut_pdf(str(tmp_path / "big.pdf"), "a4")


def test_an_empty_sheet_cannot_be_exported(win, tmp_path):
    dlg = PrintCutExportDialog(win)
    assert dlg.error.text() == "There is nothing to print: draw a filled shape first."
    assert not dlg.ok.isEnabled()
    with pytest.raises(ValueError):
        win.write_print_cut_pdf(str(tmp_path / "empty.pdf"), "a4")