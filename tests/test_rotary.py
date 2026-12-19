"""A cup or a bottle on a rotary: the flat worksheet as the G-code of a roller or a chuck.

`volura/rotary.py` is the mapping between the two: the worksheet stays flat and its Y is
the arc length on the surface of the object, the machine gets millimetres of Y or degrees
of A. What is tested here is that mapping - the factor, the words that come out of
`apply`, the arcs that are split into lines because a scaled arc is an ellipse, the
pictures that are scaled like the rest - and that the export of a file and the job of the
laser window say the same thing, because both ask one helper for it.

Run with:  python -m pytest tests/test_rotary.py
"""
import math
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from volura import app as app_module  # noqa: E402
from volura import gcode, grbl, rotary, sheet_image  # noqa: E402
from volura.laser_window import LaserWindow  # noqa: E402
from volura.settings import qsettings  # noqa: E402
from volura.sheet_dialogs import (ROTARY_AXIS_KEY, ROTARY_KIND_KEY, ROTARY_MM_KEY,  # noqa: E402
                                  ROTARY_OBJECT_D_KEY, ROTARY_ON_KEY, ROTARY_ROLLER_D_KEY)
from volura.vector2d import Drawing  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

ROTARY_KEYS = (ROTARY_ON_KEY, ROTARY_KIND_KEY, ROTARY_AXIS_KEY, ROTARY_MM_KEY,
               ROTARY_ROLLER_D_KEY, ROTARY_OBJECT_D_KEY)


def rect(w, h, x=0.0, y=0.0):
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=float)


def ys(text) -> list[float]:
    """Every Y word of a G-code text, comments left out."""
    out = []
    for raw in text.splitlines():
        out += [float(word[1:]) for word in raw.split(";")[0].split() if word[:1] == "Y"]
    return out


def points(text) -> list[tuple[float, float]]:
    """The X/Y points the moves of a G-code text run to, in order."""
    out = []
    for raw in text.splitlines():
        word = {w[0]: float(w[1:]) for w in raw.split(";")[0].split() if w[:1] in ("X", "Y")}
        if "X" in word and "Y" in word:
            out.append((word["X"], word["Y"]))
    return out


def pick(box, value):
    """The index of the choice that carries `value` in a combo box."""
    return [box.itemData(i) for i in range(box.count())].index(value)


def roller(**what) -> rotary.RotarySetup:
    """A roller rotary of 30 mm rollers under an object of 80 mm, unless a test says else."""
    fields = {"kind": "roller", "roller_d": 30.0, "object_d": 80.0, "mm_per_rotation": 40.0}
    fields.update(what)
    return rotary.RotarySetup(**fields)


# ------------------------------------------------------------------ the mapping

def test_a_roller_that_turns_once_per_roller_circumference_does_nothing():
    setup = roller(mm_per_rotation=math.pi * 30.0)
    assert setup.factor() == pytest.approx(1.0, abs=1e-4)


def test_the_factor_of_a_chuck_is_the_mm_per_rotation_over_the_object():
    setup = rotary.RotarySetup(kind="chuck", object_d=80.0, mm_per_rotation=40.0)
    assert setup.factor() == pytest.approx(40.0 / (math.pi * 80.0))


def test_the_circumference_is_how_much_of_the_worksheet_fits_around_the_object():
    setup = roller(object_d=80.0)
    assert setup.circumference() == pytest.approx(math.pi * 80.0)
    assert setup.drive_d() == 30.0, "the surface moves on the rollers, not on the object"


def test_an_A_axis_turns_in_degrees_and_ignores_the_mm_per_rotation():
    chuck = rotary.RotarySetup(kind="chuck", axis="A", object_d=40.0)
    assert chuck.factor() == pytest.approx(360.0 / (math.pi * 40.0))
    assert rotary.RotarySetup(kind="chuck", axis="A", object_d=40.0,
                              mm_per_rotation=200.0).factor() == chuck.factor()


@pytest.mark.parametrize("fields", [
    {"kind": "ball", "roller_d": 30.0, "object_d": 80.0},
    {"axis": "B", "roller_d": 30.0, "object_d": 80.0},
    {"roller_d": 0.0, "object_d": 80.0},
    {"roller_d": -5.0, "object_d": 80.0},
    {"object_d": 0.0, "roller_d": 30.0},
    {"object_d": -1.0, "roller_d": 30.0},
    {"mm_per_rotation": 0.0, "roller_d": 30.0, "object_d": 80.0},
    {"mm_per_rotation": -40.0, "roller_d": 30.0, "object_d": 80.0},
    {"kind": "roller", "roller_d": None, "object_d": 80.0},
])
def test_a_rotary_that_cannot_turn_says_why(fields):
    with pytest.raises(ValueError):
        rotary.RotarySetup(**fields)


# ------------------------------------------------------------------ the Y axis

def test_every_Y_word_of_a_motion_block_is_scaled_and_the_X_stays():
    setup = roller()
    text = ("; Volura 1.0\n"
            "G21\nG90\nM4\nS0\n"
            "G0 X10 Y50 F3000\n"
            "G1 X10 Y50 F600 S500\n"
            "X20 Y60\n"
            "M5\n"
            "G0 X0 Y0\n")
    out = rotary.apply(text, setup)
    got = points(out)
    assert [x for x, _y in got] == pytest.approx([10.0, 10.0, 20.0, 0.0], abs=1e-3)
    assert [y for _x, y in got] == pytest.approx([50.0 * setup.factor(), 50.0 * setup.factor(),
                                                  60.0 * setup.factor(), 0.0], abs=1e-3)


def test_the_comments_and_the_power_and_the_feed_go_as_they_were():
    setup = roller()
    text = "; layer Cut, pass 1/1\nG1 X10 Y50 F600 S500\nX5 Y5\n"
    out = rotary.apply(text, setup)
    assert out.splitlines()[1] == "; layer Cut, pass 1/1"
    assert "F600" in out and "S500" in out
    assert "X5" in out and f"Y{5.0 * setup.factor():.3f}" in out


def test_a_relative_block_is_scaled_the_same_way():
    setup = roller()
    out = rotary.apply("G91\nG1 X5 Y10 F600\n", setup)
    assert ys(out) == pytest.approx([10.0 * setup.factor()], abs=1e-3)
    assert "X5" in out


def test_a_relative_arc_goes_in_steps_from_where_the_last_line_ended():
    """In G91 the lines of a split arc are distances, and together they reach the arc's end."""
    setup = rotary.RotarySetup(kind="chuck", axis="Y", object_d=40.0 / math.pi,
                               mm_per_rotation=40.0)           # factor 1: Y as it was
    out = rotary.apply("G91\nG0 X10 Y0\nG2 X10 Y-10 I0 J-10\n", setup)
    moves = [line for line in out.splitlines()[3:] if "X" in line]
    assert len(moves) > 10
    sx = sum(float(m.split("X")[1].split()[0]) for m in moves)
    sy = sum(float(m.split("Y")[1].split()[0]) for m in moves)
    assert (sx, sy) == (pytest.approx(10.0, abs=1e-2), pytest.approx(-10.0, abs=1e-2))
    assert all(abs(float(m.split("X")[1].split()[0])) < 1.0 for m in moves)


def test_the_header_says_what_the_rotary_is():
    assert roller().header() == "; rotary: roller on Y, roller 30 mm, object 80 mm, factor 0.424"
    chuck = rotary.RotarySetup(kind="chuck", object_d=80.0, mm_per_rotation=40.0)
    assert chuck.header() == "; rotary: chuck on Y, object 80 mm, factor 0.159"
    assert rotary.apply("G0 X0 Y0\n", roller()).splitlines()[0] == roller().header()


def test_without_a_rotary_the_text_is_what_it_was():
    text = "G21\nG90\nG1 X10 Y50\n"
    assert rotary.apply(text, None) == text


# ------------------------------------------------------------------ the A axis

def test_an_A_axis_gets_degrees_and_no_Y_word_is_left():
    chuck = rotary.RotarySetup(kind="chuck", axis="A", object_d=40.0)
    out = rotary.apply("G90\nG1 X10 Y31.4159 F600 S500\nX0 Y0\n", chuck)
    assert "A90.000" in out, "31.4159 mm of surface is a quarter turn of 40 mm"
    assert ys(out) == [], "no Y word is left in the motion blocks"
    assert "X10" in out and "S500" in out and "F600" in out


# ------------------------------------------------------------------ the arcs

def ellipse(factor, n=400):
    """The quarter circle of the arc below, with its Y times the factor: the scaled arc."""
    return [(10.0 + 10.0 * math.cos(math.radians(180.0 - i * 90.0 / n)),
             factor * 10.0 * math.sin(math.radians(180.0 - i * 90.0 / n)))
            for i in range(n + 1)]


def off_by(pts, curve) -> float:
    """How far the lines through `pts` stay off the curve they stand for, in mm."""
    worst = 0.0
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        for k in range(11):
            px, py = x0 + (x1 - x0) * k / 10.0, y0 + (y1 - y0) * k / 10.0
            worst = max(worst, min(math.hypot(px - qx, py - qy) for qx, qy in curve))
    return worst


def test_an_arc_becomes_lines_that_stay_on_the_scaled_ellipse():
    setup = roller()
    out = rotary.apply("G90\nG1 X0 Y0 F600\nG2 X10 Y10 I10 J0 F600 S500\n", setup)
    lines = out.splitlines()
    pts = points(out)
    assert len(pts) > 2, "an arc is no line"
    assert "G2" not in out and "I10" not in out
    assert lines[3] == f"G1 X{pts[1][0]:.3f} Y{pts[1][1]:.3f} F600 S500"
    assert off_by(pts, ellipse(setup.factor())) <= 0.02
    assert pts[-1] == pytest.approx((10.0, 10.0 * setup.factor()), abs=1e-3)


def test_an_arc_without_a_centre_is_the_line_to_its_end():
    assert rotary.arc_points(0.0, 0.0, 10.0, 10.0) == [(10.0, 10.0)]
    assert rotary.arc_points(0.0, 0.0, 0.0, 0.0, i=5.0, j=0.0) == []


def test_a_counter_clockwise_arc_takes_the_short_way_round():
    setup = roller(mm_per_rotation=math.pi * 30.0)        # a factor of 1: nothing else changes
    short = points(rotary.apply("G90\nG1 X0 Y0\nG3 X10 Y10 I0 J10\n", setup))
    long = points(rotary.apply("G90\nG1 X0 Y0\nG2 X10 Y10 I0 J10\n", setup))
    assert any(math.hypot(x - 7.071, y - 2.929) < 0.5 for x, y in short)
    assert len(long) > 2 * len(short), "the other way round is three quarters of a circle"


# ------------------------------------------------------------------ the pictures

def picture_sheet() -> Drawing:
    """A worksheet with one picture on the raster layer, 40 mm wide."""
    d = Drawing.new_sheet()
    gray = np.random.default_rng(7).random((20, 40))
    d.layers["Raster"].params.update({"speed": 100.0, "power": 30.0, "interval": 0.2})
    d.paths.append(sheet_image.picture_path(gray, 40.0, "Raster"))
    return d


def test_a_picture_is_scaled_like_the_rest_of_the_job():
    d = picture_sheet()
    pictures = sheet_image.pictures_of(d)
    setup = roller()
    flat = gcode.grbl_laser(d, pictures=pictures)
    turn = rotary.laser_gcode(d, pictures=pictures, setup=setup)
    assert ys(flat), "there are picture rows to scale"
    assert min(ys(turn)) == pytest.approx(setup.factor() * min(ys(flat)), abs=2e-3)
    assert max(ys(turn)) == pytest.approx(setup.factor() * max(ys(flat)), abs=2e-3)
    assert turn.splitlines()[0] == setup.header()


# ------------------------------------------------------------------ what the rotary says

def test_a_drawing_taller_than_the_object_wraps_around_more_than_once():
    warn = rotary.check((0.0, 0.0, 50.0, 300.0), roller())
    assert len(warn) == 1
    assert "wraps around" in warn[0] and "300.0 mm" in warn[0] and "251.3 mm" in warn[0]


def test_an_object_barely_bigger_than_the_rollers_may_slip():
    warn = rotary.check((0.0, 0.0, 10.0, 10.0), roller(object_d=30.0))
    assert any("slip" in w for w in warn)
    assert rotary.check((0.0, 0.0, 10.0, 10.0),
                        rotary.RotarySetup(kind="chuck", object_d=30.0)) == [], "a chuck holds"


def test_a_drawing_that_fits_around_the_object_once_says_nothing():
    assert rotary.check((0.0, 0.0, 50.0, 200.0), roller()) == []
    assert rotary.check(None, roller()) == [], "a drawing without points has no height"


def test_the_bounds_of_a_drawing_are_its_box():
    d = Drawing.new_sheet()
    d.add_path(rect(40.0, 30.0, 10.0, 5.0), closed=True, layer="Cut")
    assert rotary.drawing_bounds(d) == (10.0, 5.0, 50.0, 35.0)
    assert rotary.drawing_bounds(Drawing.new_sheet()) is None


# ------------------------------------------------------------------ the dialog


@pytest.fixture()
def win():
    from volura.app import MainWindow
    w = MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()
    yield w
    w.doc.dirty = False
    w.close()


@pytest.fixture(autouse=True)
def no_rotary_remembered():
    """Every test starts with a rotary that is not remembered yet."""
    q = qsettings()
    for key in ROTARY_KEYS:
        q.remove(key)
    q.sync()
    yield q


def test_only_the_G_code_dialog_has_a_rotary(win):
    dialogs = [app_module.SheetExportDialog(win, kind) for kind in ("svg", "dxf", "gcode")]
    try:
        assert dialogs[0].rotary is None and dialogs[1].rotary is None
        dlg = dialogs[2]
        assert not dlg.rotary.isChecked(), "off until it is asked for"
        assert dlg.options()["rotary"] is None
        for widget, low, high, value in ((dlg.rotary_mm, 1.0, 400.0, 40.0),
                                         (dlg.rotary_roller, 5.0, 100.0, 30.0),
                                         (dlg.rotary_object, 10.0, 300.0, 80.0)):
            assert (widget.minimum(), widget.maximum()) == (low, high)
            assert widget.value() == value
    finally:
        for dlg in dialogs:
            dlg.deleteLater()


def test_the_fields_that_do_not_apply_are_greyed_out(win):
    dlg = app_module.SheetExportDialog(win, "gcode")
    try:
        dlg.rotary.setChecked(True)
        assert dlg.rotary_mm.isEnabled() and dlg.rotary_roller.isEnabled()
        dlg.rotary_axis.setCurrentIndex(pick(dlg.rotary_axis, "A"))
        assert not dlg.rotary_mm.isEnabled(), "an A axis thinks in degrees"
        dlg.rotary_kind.setCurrentIndex(pick(dlg.rotary_kind, "chuck"))
        assert not dlg.rotary_roller.isEnabled(), "a chuck has no rollers"
        dlg.rotary_axis.setCurrentIndex(pick(dlg.rotary_axis, "Y"))
        dlg.rotary_kind.setCurrentIndex(pick(dlg.rotary_kind, "roller"))
        assert dlg.rotary_mm.isEnabled() and dlg.rotary_roller.isEnabled()
        assert dlg.options()["rotary"] == {"kind": "roller", "axis": "Y", "mm_per_rotation": 40.0,
                                           "roller_d": 30.0, "object_d": 80.0}
    finally:
        dlg.deleteLater()


def test_the_line_under_the_rotary_says_what_fits_and_what_is_wrong(win):
    win.doc.sheet.add_path(rect(40.0, 300.0), closed=True, layer="Cut", src=1)
    dlg = app_module.SheetExportDialog(win, "gcode")
    try:
        dlg.rotary.setChecked(True)
        dlg.refresh()
        text = dlg.rotary_info.text()
        assert "circumference 251.3 mm" in text and "the drawing is 300.0 mm high" in text
        assert "wraps around" in text
        dlg.rotary.setChecked(False)
        dlg.refresh()
        assert dlg.rotary_info.text() == ""
    finally:
        dlg.deleteLater()


def test_the_rotary_of_the_last_export_comes_back(win):
    dlg = app_module.SheetExportDialog(win, "gcode")
    try:
        dlg.rotary.setChecked(True)
        dlg.rotary_kind.setCurrentIndex(pick(dlg.rotary_kind, "chuck"))
        dlg.rotary_axis.setCurrentIndex(pick(dlg.rotary_axis, "A"))
        dlg.rotary_object.setValue(66.0)
        dlg.accept()
    finally:
        dlg.deleteLater()
    q = qsettings()
    assert q.value(ROTARY_ON_KEY) in (True, "true", "1")
    assert str(q.value(ROTARY_KIND_KEY)) == "chuck"
    again = app_module.SheetExportDialog(win, "gcode")
    try:
        assert again.rotary.isChecked()
        assert again.rotary_kind.currentData() == "chuck"
        assert again.rotary_axis.currentData() == "A"
        assert float(again.rotary_object.value()) == 66.0
        assert again.options()["rotary"]["object_d"] == 66.0
    finally:
        again.deleteLater()


# ------------------------------------------------------------------ the export

def export(win, path, layers=("Cut",), **options):
    """The export of the worksheet to `path`, with these layers and choices."""
    opt = {"layers": list(layers), "compensate": False, "per_layer": False}
    opt.update(options)
    return win.export_sheet("gcode", path=path, options=opt)


def test_the_export_scales_the_Y_and_says_what_it_did(win, tmp_path):
    win.doc.sheet.add_path(rect(40.0, 30.0), closed=True, layer="Cut", src=1)
    setup = roller()
    path = str(tmp_path / "cup.gcode")
    assert export(win, path, rotary={"kind": "roller", "axis": "Y", "mm_per_rotation": 40.0,
                                     "roller_d": 30.0, "object_d": 80.0}) == path
    text = open(path, encoding="utf-8", newline="").read()
    assert text.splitlines()[0] == setup.header()
    assert ys(text), "there is something to scale"
    assert max(ys(text)) == pytest.approx(setup.factor() * 30.0, abs=2e-3)
    assert all(line.split(";")[0].count("Y") <= 1 for line in text.splitlines())


def test_without_a_rotary_the_file_is_what_it_always_was(win, tmp_path):
    win.doc.sheet.add_path(rect(40.0, 30.0), closed=True, layer="Cut", src=1)
    opt = {"layers": ["Cut"], "compensate": False, "per_layer": False, "rotary": None}
    path = str(tmp_path / "flat.gcode")
    assert win.export_sheet("gcode", path=path, options=opt) == path
    drawing = win.sheet_export_drawing(opt)
    want = gcode.grbl_laser(drawing, s_max=1000, dynamic=True,
                            pictures=sheet_image.pictures_of(drawing))
    assert open(path, encoding="utf-8", newline="").read() == want


def test_the_laser_window_gets_the_same_G_code_as_the_export(win, tmp_path, monkeypatch):
    win.doc.sheet.add_path(rect(40.0, 30.0), closed=True, layer="Cut", src=1)
    opt = {"layers": ["Cut"], "compensate": False, "per_layer": False,
           "s_max": 1000, "dynamic": True,
           "rotary": {"kind": "roller", "axis": "Y", "mm_per_rotation": 40.0,
                      "roller_d": 30.0, "object_d": 80.0}}
    monkeypatch.setattr(win, "sheet_export_options", lambda kind: opt)
    path = str(tmp_path / "cup.gcode")
    assert win.export_sheet("gcode", path=path, options=opt) == path
    panel = LaserWindow(win)
    try:
        panel.load_job()
        assert panel.job == grbl.job_lines(open(path, encoding="utf-8").read())
        assert "rotary on" in panel.job_label.text()
    finally:
        panel.shutdown()


def test_a_job_without_a_rotary_says_nothing_about_one(win, monkeypatch):
    win.doc.sheet.add_path(rect(40.0, 30.0), closed=True, layer="Cut", src=1)
    monkeypatch.setattr(win, "sheet_export_options",
                        lambda kind: {"layers": ["Cut"], "compensate": False,
                                      "s_max": 1000, "dynamic": True})
    panel = LaserWindow(win)
    try:
        panel.load_job()
        assert panel.job[0] == "G21" and "rotary on" not in panel.job_label.text()
    finally:
        panel.shutdown()