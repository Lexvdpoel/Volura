"""File > Export > Pen Plotter: the worksheet as HPGL or G-code for a pen plotter.

`volura/pen_plot.py` turns the paths of the worksheet into the plain text a pen plotter
understands; here the order of the draws and the travel, the hatch with its even-odd rule,
the HPGL and the G-code text, and the export in the window are tested. The export is a
sixth kind next to SVG, DXF, G-code, mill and vinyl in the "Export for Laser/Mill"
dialog, with the same layer choice and, for the plotter, the format, the words that lift
and press the pen, the feed, the dwell and the hatch, which come back next time because
they belong to the machine and not to the drawing.

Run with:  python -m pytest tests/test_pen_plot.py
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication, Qt  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog  # noqa: E402

from volura import app as app_module  # noqa: E402
from volura import pen_plot  # noqa: E402
from volura.settings import qsettings  # noqa: E402
from volura.sheet_dialogs import (PEN_ANGLE_KEY, PEN_DOWN_KEY, PEN_DWELL_KEY,  # noqa: E402
                                  PEN_FEED_KEY, PEN_FORMAT_KEY, PEN_HATCH_KEY, PEN_SPACING_KEY,
                                  PEN_UP_KEY, SHEET_EXPORT_KINDS)
from volura.vector2d import Drawing, VPath  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])


def rect(w, h, x=0.0, y=0.0):
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=float)


def hpgl_points(text):
    """Every (x, y) the machine is told to go to, in plotter units."""
    pts = []
    for line in text.splitlines():
        line = line.strip()
        for cmd in ("PU", "PD"):
            if line.startswith(cmd):
                body = line[len(cmd):].rstrip(";")
                nums = [float(v) for v in body.split(",") if v != ""]
                pts.extend(zip(nums[0::2], nums[1::2]))
                break
    return pts


def given_order_travel(paths):
    """The pen-up travel of the paths in the order they are given, without `plot_order`."""
    pos = np.zeros(2)
    total = 0.0
    for path in paths:
        pts = np.asarray(path.pts, dtype=float)
        total += float(np.hypot(*(pos - pts[0])))
        pos = pts[0] if path.closed else pts[-1]
    return total + float(np.hypot(*pos))


def corners(paths):
    """The lower-left corner of every path, so a test can say which paths are in the order."""
    return sorted((float(np.asarray(p.pts, dtype=float)[:, 0].min()),
                   float(np.asarray(p.pts, dtype=float)[:, 1].min())) for p in paths)


@pytest.fixture()
def win():
    from volura.app import MainWindow
    w = MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()
    yield w
    w.doc.dirty = False
    w.close()


@pytest.fixture()
def boxes(monkeypatch):
    """The message boxes of the export, without one on the screen."""

    class Box:
        def __init__(self):
            self.messages = []

        def information(self, parent, title, text, *a, **k):
            self.messages.append(text)
            return 0

        def critical(self, parent, title, text, *a, **k):
            self.messages.append(text)
            return 0

    box = Box()
    monkeypatch.setattr(app_module, "QMessageBox", box)
    return box


@pytest.fixture(autouse=True)
def machine_settings():
    """Every test starts with a machine of its own: no pen choice remembered yet."""
    q = qsettings()
    for key in (PEN_FORMAT_KEY, PEN_UP_KEY, PEN_DOWN_KEY, PEN_FEED_KEY, PEN_DWELL_KEY,
                PEN_HATCH_KEY, PEN_SPACING_KEY, PEN_ANGLE_KEY):
        q.remove(key)
    q.sync()
    yield q


def export_pen(win, path, layers=("Cut",), **options):
    """The export of the worksheet to `path`, with these layers and pen choices."""
    opt = {"layers": list(layers), "compensate": False, "per_layer": False,
           "format": "hpgl", "up": pen_plot.PEN_UP, "down": pen_plot.PEN_DOWN,
           "feed": pen_plot.FEED, "dwell": pen_plot.DWELL, "hatch": False,
           "spacing": 1.0, "angle": 45.0}
    opt.update(options)
    return win.export_sheet("pen", path=path, options=opt)


# ------------------------------------------------------------------ the order of the draws

def test_the_order_takes_the_path_nearest_the_pen():
    """Four squares in a row, given in reverse order: the pen draws the one nearest it first."""
    squares = [VPath(rect(10, 10, 15.0 * i), True, "Cut") for i in range(4)]
    given = list(reversed(squares))
    order = pen_plot.plot_order(given)
    assert [float(np.asarray(p.pts)[0][0]) for p in order] == [0.0, 15.0, 30.0, 45.0]
    assert corners(order) == corners(squares), "every path appears exactly once"
    assert pen_plot.travel_length(given) <= given_order_travel(squares), "never longer"


def test_the_travel_of_the_order_is_shorter():
    """Open strokes in a row, given in reverse order: the job travels less than the given order."""
    strokes = [VPath(np.array([[20.0 * i, 0.0], [20.0 * i, 20.0]]), False, "Cut")
               for i in range(4)]
    given = list(reversed(strokes))
    assert pen_plot.travel_length(given) < given_order_travel(given)
    assert corners(pen_plot.plot_order(given)) == corners(strokes)


def test_an_open_line_is_drawn_from_the_end_near_the_pen():
    """The far end of an open line is nearer, so the pen draws it backwards."""
    line = VPath(np.array([[30.0, 4.0], [1.0, 1.0]]), False, "Cut")
    order = pen_plot.plot_order([line])
    assert len(order) == 1
    assert np.allclose(order[0].pts[0], [1.0, 1.0]), "the near end comes first"
    assert np.allclose(order[0].pts, line.pts[::-1])


def test_a_closed_path_starts_at_its_nearest_vertex():
    square = VPath(np.array([[30.0, 0.0], [30.0, 10.0], [20.0, 10.0], [20.0, 0.0]]),
                   True, "Cut")
    order = pen_plot.plot_order([square])
    assert np.allclose(order[0].pts, np.roll(square.pts, -3, axis=0)), \
        "the loop turns to the vertex nearest the pen"
    assert np.allclose(order[0].pts[0], [20.0, 0.0])


# ------------------------------------------------------------------ the hatch

def test_the_hatch_fills_a_square():
    """A 20 × 20 square at 45 degrees gets about as many lines as its diagonal, all inside."""
    lines = pen_plot.hatch(VPath(rect(20, 20), True, "Cut"), 1.0, 45.0)
    assert abs(len(lines) - 20 * math.sqrt(2)) <= 2, len(lines)
    pts = np.vstack([np.asarray(line, dtype=float) for line in lines])
    assert pts[:, 0].min() >= -1e-9 and pts[:, 0].max() <= 20 + 1e-9
    assert pts[:, 1].min() >= -1e-9 and pts[:, 1].max() <= 20 + 1e-9
    assert all(len(line) == 2 for line in lines), "a hatch line is a segment"


def test_the_hatch_leaves_a_hole_empty():
    """A square with a square hole: the even-odd rule keeps the hole free of hatch."""
    lines = pen_plot.hatch_layer([VPath(rect(20, 20), True, "Cut"),
                                  VPath(rect(6, 6, 7, 7), True, "Cut")], 1.0, 45.0)
    pts = np.vstack([np.asarray(line, dtype=float) for line in lines])
    inside = ((pts[:, 0] > 7.0 + 1e-6) & (pts[:, 0] < 13.0 - 1e-6)
              & (pts[:, 1] > 7.0 + 1e-6) & (pts[:, 1] < 13.0 - 1e-6))
    assert not inside.any(), "no hatch point lies in the hole"


def test_two_shapes_that_touch_are_hatched_as_one():
    """Two squares that share an edge: one run over both, so the pen stays down."""
    lines = pen_plot.hatch_layer([VPath(rect(10, 10), True, "Cut"),
                                  VPath(rect(10, 10, 10), True, "Cut")], 1.0, 0.0)
    assert lines and all(len(line) == 3 for line in lines), "one run across both squares"


def test_an_open_path_has_no_hatch():
    """An open path has no inside, and a layer of them is not hatched."""
    line = VPath(np.array([[0.0, 0.0], [10.0, 0.0]]), False, "Cut")
    assert pen_plot.hatch(line) == []
    assert pen_plot.hatch_layer([line, line]) == []


def test_a_close_spacing_many_lines():
    """The smallest spacing of the dialog on a big shape: many lines, and none of them wrong."""
    lines = pen_plot.hatch(VPath(rect(20, 20), True, "Cut"), pen_plot.MIN_SPACING, 45.0)
    assert len(lines) > 100, len(lines)
    pts = np.vstack([np.asarray(line, dtype=float) for line in lines])
    assert pts[:, 0].min() >= -1e-9 and pts[:, 0].max() <= 20 + 1e-9


def test_the_angle_turns_the_hatch():
    """The direction of the hatch follows the angle of the dialog."""
    d = Drawing(paths=[VPath(rect(20, 20), True, "Cut")])
    flat = pen_plot.hpgl_pen(d, ["Cut"], hatch_layers=["Cut"], spacing=2.0, angle=0.0)
    tilt = pen_plot.hpgl_pen(d, ["Cut"], hatch_layers=["Cut"], spacing=2.0, angle=90.0)
    assert flat != tilt, "the hatch lies another way"
    assert pen_plot.gcode_pen(d, ["Cut"], hatch_layers=["Cut"], spacing=2.0,
                              angle=90.0) != pen_plot.gcode_pen(d, ["Cut"], hatch_layers=["Cut"],
                                                                spacing=2.0, angle=0.0)


def test_the_lengths_of_a_job():
    """The drawn length is the outlines and the hatch; the travel the lifts between them."""
    d = Drawing(paths=[VPath(rect(20, 20, 10, 10), True, "Cut")])
    draw, travel = pen_plot.job_lengths(d, ["Cut"])
    assert draw == pytest.approx(80.0), "the outline of a 20 × 20 square"
    assert travel == pytest.approx(2 * math.hypot(10, 10)), "to the square and back"
    hatched = pen_plot.job_lengths(d, ["Cut"], ["Cut"], 1.0)
    assert hatched[0] > draw and hatched[1] > travel, "the hatch is drawn and costs lifts"


# ------------------------------------------------------------------ the HPGL text

def test_the_hpgl_text_starts_and_ends_for_the_machine():
    d = Drawing(paths=[VPath(rect(20, 20), True, "Cut")])
    text = pen_plot.hpgl_pen(d, ["Cut"])
    lines = text.splitlines()
    assert lines[0] == "IN;"
    assert lines[-1] == "SP0;PU0,0;"
    assert any(line.startswith("PU") for line in lines), "the pen is lifted to the start"
    assert any(line.startswith("PD") for line in lines), "the pen draws a run"


def test_every_chosen_layer_gets_its_own_pen():
    d = Drawing(paths=[VPath(rect(20, 20), True, "Cut"),
                       VPath(rect(10, 10, 40), True, "Engrave")])
    text = pen_plot.hpgl_pen(d, ["Cut", "Engrave"])
    assert text.count("SP1;") == 1 and text.count("SP2;") == 1
    assert text.index("SP1;") < text.index("SP2;"), "the pens follow the order of the layers"
    assert "SP0;" in text.splitlines()[-1]
    other = pen_plot.hpgl_pen(d, ["Cut", "Engrave"], pens={"Engrave": 5})
    assert "SP5;" in other and "SP2;" not in other


def test_the_coordinates_are_whole_plotter_units_without_spaces():
    d = Drawing(paths=[VPath(rect(20, 20), True, "Cut")])
    text = pen_plot.hpgl_pen(d, ["Cut"], units_per_mm=40)
    pts = hpgl_points(text)
    assert pts and all(x == int(x) and y == int(y) for x, y in pts), "integer plotter units"
    assert (800.0, 0.0) in pts, "20 mm at 40 units per mm"
    for line in text.splitlines():
        if line.startswith(("PU", "PD")):
            assert " " not in line, "no spaces in the commands"


def test_paths_that_touch_are_drawn_without_lifting():
    """Two lines end to end: the pen stays down between them."""
    d = Drawing(paths=[VPath(np.array([[0.0, 0.0], [10.0, 0.0]]), False, "Cut"),
                       VPath(np.array([[10.0, 0.0], [20.0, 0.0]]), False, "Cut")])
    text = pen_plot.hpgl_pen(d, ["Cut"])
    assert text.count("PU") == 2, "one PU to the start, one at the end, and none between"
    apart = Drawing(paths=[VPath(np.array([[0.0, 0.0], [10.0, 0.0]]), False, "Cut"),
                           VPath(np.array([[30.0, 0.0], [40.0, 0.0]]), False, "Cut")])
    assert pen_plot.hpgl_pen(apart, ["Cut"]).count("PU") == 3, "a gap gets a PU"


def test_the_hatch_goes_with_the_outline():
    d = Drawing(paths=[VPath(rect(20, 20), True, "Cut")])
    plain = pen_plot.hpgl_pen(d, ["Cut"])
    hatched = pen_plot.hpgl_pen(d, ["Cut"], hatch_layers=["Cut"], spacing=2.0)
    assert hatched.count("PU") > plain.count("PU"), "the hatch lines are drawn too"
    assert hatched.count("PD") > plain.count("PD")
    assert pen_plot.hpgl_pen(d, ["Cut"], hatch_layers=["Nope"]).count("PU") == \
        plain.count("PU"), "a layer that is not chosen is not hatched"


def test_an_empty_layer_costs_no_pen():
    """A chosen layer without a path gets no pen: the pens follow the layers that draw."""
    d = Drawing(paths=[VPath(rect(10, 10), True, "Cut"),
                       VPath(rect(10, 10, 40), True, "Engrave")])
    text = pen_plot.hpgl_pen(d, ["Cut", "Empty", "Engrave", "Also empty"])
    assert "SP1;" in text and "SP2;" in text and "SP3;" not in text
    assert text.index("SP1;") < text.index("SP2;")


def test_only_the_chosen_layers_are_drawn():
    d = Drawing(paths=[VPath(rect(10, 10), True, "Cut"),
                       VPath(rect(10, 10, 50), True, "Other")])
    xs = [x for x, _ in hpgl_points(pen_plot.hpgl_pen(d, ["Cut"]))]
    assert max(xs) <= 10 * pen_plot.UNITS_PER_MM, "nothing of the Other layer"


# ------------------------------------------------------------------ the G-code text

def test_the_gcode_text_starts_for_the_machine():
    d = Drawing(paths=[VPath(rect(20, 20), True, "Cut")])
    text = pen_plot.gcode_pen(d, ["Cut"])
    lines = text.splitlines()
    assert lines[0] == "G21" and lines[1] == "G90"
    assert lines[-1] == "G0 X0 Y0" and lines[-2] == pen_plot.PEN_UP, "the pen up and home"
    assert "G4 P0.15" in text, "the dwell after the pen is down"
    assert ".000" in text, "coordinates always with a decimal point"


def test_the_pen_is_up_before_every_rapid_and_down_before_every_draw():
    d = Drawing(paths=[VPath(rect(20, 20), True, "Cut"),
                       VPath(rect(10, 10, 40), True, "Engrave")])
    lines = pen_plot.gcode_pen(d, ["Cut", "Engrave"], hatch_layers=["Cut"],
                               spacing=2.0).splitlines()
    up, down = pen_plot.PEN_UP, pen_plot.PEN_DOWN
    for i, line in enumerate(lines):
        if line.startswith("G0 "):
            assert lines[i - 1] == up, "the pen is up before every rapid"
        if line.startswith("G1 "):
            assert lines[i - 2] == down, "the pen is down before every draw"
            assert lines[i - 1].startswith("G4 P"), "and it waits after it is down"


def test_the_layers_get_a_pause_to_change_the_pen():
    one = Drawing(paths=[VPath(rect(20, 20), True, "Cut")])
    two = Drawing(paths=[VPath(rect(20, 20), True, "Cut"),
                         VPath(rect(10, 10, 40), True, "Engrave")])
    single = pen_plot.gcode_pen(one, ["Cut"])
    assert "M0" not in single and "; change the pen" not in single
    both = pen_plot.gcode_pen(two, ["Cut", "Engrave"])
    assert both.count("M0") == 1 and both.count("; change the pen") == 1
    assert both.index("; layer Cut") < both.index("M0") < both.index("; layer Engrave")
    assert "; layer Cut" in both and "; layer Engrave" in both


def test_the_words_and_the_feeds_are_the_ones_of_the_machine():
    d = Drawing(paths=[VPath(rect(20, 20), True, "Cut")])
    text = pen_plot.gcode_pen(d, ["Cut"], up="M3 S10", down="M3 S200", feed=1500,
                              travel=9000, dwell=0.5)
    assert "M3 S10" in text and "M3 S200" in text
    assert "F1500" in text and "F9000" in text and "G4 P0.5" in text


# ------------------------------------------------------------------ what is refused

def test_a_drawing_without_paths_is_an_error():
    d = Drawing(paths=[VPath(rect(10, 10), True, "Cut")])
    for fn in (pen_plot.hpgl_pen, pen_plot.gcode_pen):
        with pytest.raises(ValueError):
            fn(d, ["Nope"])
        with pytest.raises(ValueError):
            fn(Drawing(paths=[]), ["Cut"])
        with pytest.raises(ValueError):
            fn(d, [])


def test_a_pen_outside_one_to_eight_is_refused():
    d = Drawing(paths=[VPath(rect(10, 10), True, "Cut")])
    for bad in (0, 9, -1):
        with pytest.raises(ValueError):
            pen_plot.hpgl_pen(d, ["Cut"], pens={"Cut": bad})


def test_a_spacing_outside_the_range_is_refused():
    d = Drawing(paths=[VPath(rect(10, 10), True, "Cut")])
    for fn in (pen_plot.hpgl_pen, pen_plot.gcode_pen):
        for bad in (0.1, 10.1, -1.0):
            with pytest.raises(ValueError):
                fn(d, ["Cut"], spacing=bad)
    with pytest.raises(ValueError):
        pen_plot.hatch_layer([VPath(rect(10, 10), True, "Cut")], 0.1)


def test_a_path_too_short_to_draw_is_left_out():
    """A single point is nothing a pen can draw; alone, it is nothing to export."""
    tiny = VPath(np.array([[5.0, 5.0]]), True, "Cut")
    d = Drawing(paths=[tiny, VPath(rect(10, 10), True, "Cut")])
    text = pen_plot.hpgl_pen(d, ["Cut"])
    assert text.count("PU") == 2, "only the square is drawn, plus the PU at the end"
    with pytest.raises(ValueError):
        pen_plot.hpgl_pen(Drawing(paths=[tiny]), ["Cut"])


def test_a_list_of_paths_is_a_drawing_too():
    """The emitters take the paths of a worksheet or a plain list of them."""
    paths = [VPath(rect(10, 10), True, "Cut")]
    assert pen_plot.hpgl_pen(paths, ["Cut"]).startswith("IN;")
    assert pen_plot.gcode_pen(paths, ["Cut"]).startswith("G21")


# ------------------------------------------------------------------ the export

def test_the_worksheet_comes_out_as_hpgl(win, tmp_path, boxes):
    win.doc.sheet.add_path(rect(40, 30), closed=True, layer="Cut", src=1)
    path = str(tmp_path / "job.plt")
    assert export_pen(win, path) == path
    with open(path, encoding="utf-8", newline="") as fh:
        text = fh.read()
    assert "\r" not in text, "the machine reads plain \\n, also on Windows"
    lines = text.splitlines()
    assert lines[0] == "IN;" and lines[-1] == "SP0;PU0,0;"
    want = pen_plot.hpgl_pen(win.sheet_export_drawing({"layers": ["Cut"]}), ["Cut"])
    assert text == want, "the file is what pen_plot.hpgl_pen writes"
    assert not boxes.messages


def test_the_gcode_format_writes_gcode(win, tmp_path, boxes):
    win.doc.sheet.add_path(rect(20, 20), closed=True, layer="Cut", src=1)
    path = str(tmp_path / "job.gcode")
    assert export_pen(win, path, format="gcode", hatch=True, spacing=2.0) == path
    text = open(path, encoding="utf-8", newline="").read()
    assert text.startswith("G21\nG90\n") and "M0" not in text
    want = pen_plot.gcode_pen(win.sheet_export_drawing({"layers": ["Cut"]}), ["Cut"],
                              hatch_layers=["Cut"], spacing=2.0)
    assert text == want
    assert not boxes.messages


def test_the_save_dialog_offers_the_extension_of_the_format(win, monkeypatch, tmp_path):
    win.doc.sheet.add_path(rect(10, 10), closed=True, layer="Cut", src=1)
    asked = []

    def ask(parent, title, name, flt, *a, **k):
        asked.append((name, flt))
        return str(tmp_path / ("job" + str(len(asked)))), flt

    monkeypatch.setattr(app_module.QFileDialog, "getSaveFileName", ask)
    base = {"layers": ["Cut"], "compensate": False, "per_layer": False}
    hpgl = win.export_sheet("pen", options={**base, "format": "hpgl"})
    gcode = win.export_sheet("pen", options={**base, "format": "gcode"})
    assert hpgl.endswith(".plt") and os.path.exists(hpgl)
    assert gcode.endswith(".gcode") and os.path.exists(gcode)
    assert asked[0][1] == "Pen plotter (*.plt *.gcode)"
    assert asked[0][0].endswith(".plt") and asked[1][0].endswith(".gcode")


def test_the_other_export_kinds_are_untouched(win, tmp_path):
    win.doc.sheet.add_path(rect(20, 20), closed=True, layer="Cut", src=1)
    svg_path = str(tmp_path / "a.svg")
    opt = {"layers": ["Cut"], "compensate": False, "per_layer": False}
    assert win.export_sheet("svg", path=svg_path, options=opt) == svg_path
    assert "IN;" not in open(svg_path, encoding="utf-8").read()
    assert set(SHEET_EXPORT_KINDS) == {"svg", "dxf", "gcode", "mill", "vinyl", "pen"}


# ------------------------------------------------------------------ the dialog

def only_the_pen_dialog_asks_for_the_pen(win):
    """The pen fields of every kind of export dialog."""
    return {kind: app_module.SheetExportDialog(win, kind)
            for kind in ("svg", "dxf", "gcode", "mill", "vinyl", "pen")}


def test_only_the_pen_dialog_asks_for_the_pen(win):
    dialogs = only_the_pen_dialog_asks_for_the_pen(win)
    try:
        for kind, dlg in dialogs.items():
            if kind != "pen":
                assert dlg.pen_format is None, f"no pen choices for {kind}"
                assert "format" not in dlg.options()
        pen = dialogs["pen"]
        assert pen.pen_format.currentData() == "hpgl", "HPGL is the first format"
        assert pen.pen_up.text() == pen_plot.PEN_UP
        assert pen.pen_down.text() == pen_plot.PEN_DOWN
        assert (pen.pen_spacing.minimum(), pen.pen_spacing.maximum()) == (0.2, 10.0)
        assert pen.pen_spacing.value() == 1.0 and pen.pen_angle.value() == 45
        assert not pen.pen_hatch.isChecked(), "no hatch by default"
        assert not pen.pen_up.isEnabled(), "the servo words belong to G-code"
        opt = pen.options()
        assert opt["format"] == "hpgl" and opt["hatch"] is False
        assert opt["feed"] == pen_plot.FEED and opt["dwell"] == pen_plot.DWELL
        assert opt["spacing"] == 1.0 and opt["angle"] == 45.0
    finally:
        for dlg in dialogs.values():
            dlg.deleteLater()


def test_the_dialog_says_which_pen_draws_what(win):
    win.doc.sheet.add_path(rect(10, 10), closed=True, layer="Cut", src=1)
    win.doc.sheet.add_path(rect(10, 10, 30), closed=True, layer="Engrave", src=1)
    dlg = app_module.SheetExportDialog(win, "pen")
    try:
        for i in range(dlg.list.count()):
            it = dlg.list.item(i)
            it.setCheckState(Qt.Checked if str(it.data(Qt.UserRole)) in ("Cut", "Engrave")
                             else Qt.Unchecked)
        text = dlg.pen_info.text()
        assert "Pen 1: Cut" in text and "Pen 2: Engrave" in text, text
        assert "Drawing" in text and "travel" in text, text
        dlg.pen_format.setCurrentIndex(1)          # G-code has no pens of its own
        assert "Pen 1:" not in dlg.pen_info.text()
        assert "Drawing" in dlg.pen_info.text()
        assert dlg.pen_up.isEnabled()
    finally:
        dlg.deleteLater()


def test_the_pen_settings_come_back(win, monkeypatch):
    def ok(self, *args):
        self.pen_format.setCurrentIndex(1)         # G-code
        self.pen_up.setText("M3 S10")
        self.pen_down.setText("M3 S200")
        self.pen_feed.setValue(1200.0)
        self.pen_dwell.setValue(0.5)
        self.pen_hatch.setChecked(True)
        self.pen_spacing.setValue(2.5)
        self.pen_angle.setValue(90)
        self.accept()                              # the OK button, without the screen
        return QDialog.Accepted

    monkeypatch.setattr(app_module.SheetExportDialog, "exec", ok)
    opt = win.sheet_export_options("pen")
    assert opt["format"] == "gcode" and opt["up"] == "M3 S10" and opt["down"] == "M3 S200"
    assert opt["feed"] == 1200.0 and opt["dwell"] == 0.5
    assert opt["hatch"] is True and opt["spacing"] == 2.5 and opt["angle"] == 90.0
    q = qsettings()
    assert q.value(PEN_FORMAT_KEY) == "gcode"
    assert q.value(PEN_UP_KEY) == "M3 S10" and q.value(PEN_DOWN_KEY) == "M3 S200"
    assert float(q.value(PEN_FEED_KEY)) == 1200.0 and float(q.value(PEN_DWELL_KEY)) == 0.5
    assert q.value(PEN_HATCH_KEY) in (True, "true", "1")
    assert float(q.value(PEN_SPACING_KEY)) == 2.5 and float(q.value(PEN_ANGLE_KEY)) == 90.0
    again = app_module.SheetExportDialog(win, "pen")
    try:
        assert again.pen_format.currentData() == "gcode"
        assert again.pen_up.text() == "M3 S10" and again.pen_down.text() == "M3 S200"
        assert again.pen_feed.value() == 1200.0 and again.pen_dwell.value() == 0.5
        assert again.pen_hatch.isChecked() is True
        assert again.pen_spacing.value() == 2.5 and again.pen_angle.value() == 90
    finally:
        again.deleteLater()


def test_an_svg_export_leaves_the_pen_settings_alone(win, monkeypatch):
    def ok(self, *args):
        self.accept()
        return QDialog.Accepted

    monkeypatch.setattr(app_module.SheetExportDialog, "exec", ok)
    assert win.sheet_export_options("svg")["compensate"] is False
    q = qsettings()
    assert q.value(PEN_FORMAT_KEY) is None
    assert q.value(PEN_HATCH_KEY) is None


# ------------------------------------------------------------------ the menu

def export_menu(win):
    """The Export submenu of the File menu."""
    file_menu = next(a.menu() for a in win.menuBar().actions()
                     if a.text().replace("&", "") == "File")
    return next(a.menu() for a in file_menu.actions()
                if a.menu() is not None and a.text().replace("&", "") == "Export")


def test_the_pen_entry_stands_next_to_the_vinyl_one(win):
    labels = [a.text() for a in export_menu(win).actions() if not a.isSeparator()]
    i = labels.index("HPGL for a vinyl cutter (.plt)…")
    assert labels[i + 1] == "Pen Plotter (.plt / .gcode)…"


def test_the_pen_menu_entry_exports_the_worksheet(win, monkeypatch):
    asked = []
    monkeypatch.setattr(win, "export_sheet",
                        lambda kind="svg", path=None, options=None: asked.append(kind))
    win.a_exp_pen.trigger()
    assert asked == ["pen"]

def test_a_closed_square_is_drawn_all_round_and_every_command_ends():
    from volura.vector2d import Drawing, VPath
    sq = np.array([[10.0, 0.0], [20.0, 0.0], [20.0, 10.0], [10.0, 10.0]])
    text = pen_plot.hpgl_pen(Drawing(paths=[VPath(sq, True, "Cut")]), ["Cut"])
    pd = [ln for ln in text.splitlines() if ln.startswith("PD")]
    assert pd and all(ln.endswith(";") for ln in text.splitlines()), text
    nums = [int(v) for v in pd[0][2:-1].split(",")]
    pu = [ln for ln in text.splitlines() if ln.startswith("PU")][0]
    start = [int(v) for v in pu[2:-1].split(",")]
    assert nums[-2:] == start, "the pen comes back to where the square began"


def test_the_pen_is_up_during_the_pause_for_the_next_pen():
    from volura.vector2d import Drawing, VPath
    a = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]])
    d = Drawing(paths=[VPath(a, False, "Cut"), VPath(a + 20.0, False, "Engrave")])
    lines = pen_plot.gcode_pen(d, ["Cut", "Engrave"]).splitlines()
    m0 = lines.index("M0")
    before = [ln for ln in lines[:m0] if ln in (pen_plot.PEN_UP, pen_plot.PEN_DOWN)]
    assert before[-1] == pen_plot.PEN_UP
