"""File > Export > HPGL for a vinyl cutter: the worksheet as HPGL for a drag knife.

`volura/vinyl.py` turns the paths of the worksheet into the plain text a drag-knife
cutter understands; here the knife geometry (the blade offset, the swivel at a sharp
corner, the overcut), the cut order, the weed box and the weeding lines, and the export
in the window are tested. The export is a fifth kind next to SVG, DXF, G-code and mill
in the "Export for Laser/Mill" dialog, with the same layer choice and, for the knife,
the blade offset, the swivel angle, the overcut, the weed box and the weeding lines,
which come back next time because they belong to the machine and not to the drawing.

Run with:  python -m pytest tests/test_vinyl.py
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog  # noqa: E402

from volura import app as app_module  # noqa: E402
from volura import vinyl  # noqa: E402
from volura.settings import qsettings  # noqa: E402
from volura.sheet_dialogs import (SHEET_EXPORT_KINDS, VINYL_MIRROR_KEY, VINYL_OFFSET_KEY,  # noqa: E402
                                  VINYL_OVERCUT_KEY, VINYL_SWIVEL_KEY, VINYL_WEED_BOX_KEY,
                                  VINYL_WEED_LINES_KEY, VINYL_WEED_MARGIN_KEY)
from volura.vector2d import Drawing, VPath  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])


def rect(w, h, x=0.0, y=0.0):
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=float)


def circle(radius, n=180, cx=0.0, cy=0.0):
    return [[cx + radius * math.cos(2 * math.pi * k / n),
             cy + radius * math.sin(2 * math.pi * k / n)] for k in range(n)]


def hpgl_points(text):
    """Every (x, y) the machine is told to go to, in plotter units."""
    pts = []
    for line in text.splitlines():
        line = line.strip()
        for cmd in ("PU", "PD"):
            if line.startswith(cmd):
                body = line[len(cmd):].lstrip().rstrip(";")
                nums = [float(v) for v in body.split(",") if v != ""]
                pts.extend(zip(nums[0::2], nums[1::2]))
                break
    return pts


def tip_of(holder, offset):
    """The blade tip along a holder path: each point `offset` back along its motion."""
    h = np.asarray(holder, dtype=float)
    n = len(h)
    out = []
    for i in range(n):
        t = h[(i + 1) % n] - h[(i - 1) % n]
        t = t / np.hypot(*t)
        out.append(h[i] - offset * t)
    return np.array(out)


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
    """Every test starts with a machine of its own: no drag-knife choice remembered yet."""
    q = qsettings()
    for key in (VINYL_OFFSET_KEY, VINYL_SWIVEL_KEY, VINYL_OVERCUT_KEY, VINYL_WEED_BOX_KEY,
                VINYL_WEED_MARGIN_KEY, VINYL_WEED_LINES_KEY, VINYL_MIRROR_KEY):
        q.remove(key)
    q.sync()
    yield q


def export_vinyl(win, path, layers=("Cut",), **options):
    """The export of the worksheet to `path`, with these layers and knife choices."""
    opt = {"layers": list(layers), "compensate": False, "per_layer": False,
           "offset": 0.25, "swivel_angle": 30.0, "overcut": 1.0,
           "weed_margin": None, "weed_lines": False, "mirror": False}
    opt.update(options)
    return win.export_sheet("vinyl", path=path, options=opt)


# ------------------------------------------------------------------ the knife geometry

def test_a_square_without_offset_is_cut_as_it_is_drawn():
    """With no blade offset the holder is the drawing, and a closed path is cut past its start."""
    got = vinyl.knife_path(rect(20, 20), True, 0.0, 30.0, 1.0)
    assert [list(map(float, p)) for p in got] == \
        [[0.0, 0.0], [20.0, 0.0], [20.0, 20.0], [0.0, 20.0], [0.0, 0.0], [1.0, 0.0]]


def test_a_closed_path_without_overcut_closes_on_its_start():
    got = vinyl.knife_path(rect(20, 20), True, 0.0, 30.0, 0.0)
    assert [list(map(float, p)) for p in got] == \
        [[0.0, 0.0], [20.0, 0.0], [20.0, 20.0], [0.0, 20.0], [0.0, 0.0]]


def test_an_open_path_has_no_overcut():
    got = vinyl.knife_path([[0, 0], [10, 0], [10, 10]], False, 0.0, 30.0, 2.0)
    assert np.allclose(got[-1], [10, 10]), "an open path ends on the drawing, no overcut"
    assert len(got) == 3


def test_the_holder_goes_past_a_sharp_corner():
    """A corner sharper than the swivel angle: the holder runs `offset` past the corner."""
    got = vinyl.knife_path([[0, 0], [10, 0], [10, 10]], False, 1.0, 30.0, 1.0)
    assert any(np.allclose(p, [11.0, 0.0], atol=1e-6) for p in got), "offset past the corner"
    # and it swivels on an arc of radius `offset` around the corner, to the way out
    arc = [p for p in got if abs(np.hypot(*(np.asarray(p) - [10, 0])) - 1.0) < 1e-6]
    assert len(arc) >= 3, "the swivel is an arc, not a single jump"


def test_a_gentle_corner_does_not_swivel():
    """A turn of less than the swivel angle is just the vertex shifted forward by `offset`."""
    a = math.radians(10)
    gentle = [[0, 0], [10, 0], [10 + 10 * math.cos(a), 10 * math.sin(a)]]
    got = vinyl.knife_path(gentle, False, 0.5, 30.0, 1.0)
    assert len(got) == 3, "no arc points are added at a gentle corner"


def test_the_blade_tip_follows_a_straight_line():
    holder = vinyl.knife_path([[0, 0], [10, 0]], False, 0.5, 30.0, 1.0)
    assert np.allclose(holder, [[0.5, 0.0], [10.5, 0.0]])
    tip = holder - 0.5 * np.array([1.0, 0.0])   # the blade trails along the motion
    assert np.allclose(tip, [[0.0, 0.0], [10.0, 0.0]])


def test_the_blade_tip_follows_a_gentle_curve():
    """A circle of many small segments has no swivel, so the tip stays on the circle."""
    radius = 25.0
    holder = vinyl.knife_path(circle(radius), True, 0.5, 30.0, 0.0)
    tip = tip_of(holder, 0.5)
    rad = np.hypot(tip[:, 0], tip[:, 1])
    assert np.all(np.abs(rad - radius) < 0.05), "the tip rides the circle within 0.05 mm"


# ------------------------------------------------------------------ the HPGL text

def test_the_hpgl_text_starts_and_ends_for_the_machine():
    d = Drawing(paths=[VPath(rect(20, 20), True, "Cut")])
    text = vinyl.hpgl(d, ["Cut"], offset=0.0, overcut=1.0)
    lines = text.splitlines()
    assert lines[0] == "IN;"
    assert lines[-1] == "PU0,0;"
    assert any(line.startswith("PU") for line in lines), "the knife is lifted to the start"
    assert any(line.startswith("PD") for line in lines), "the knife cuts a run"


def test_the_coordinates_are_whole_plotter_units():
    d = Drawing(paths=[VPath(rect(20, 20), True, "Cut")])
    text = vinyl.hpgl(d, ["Cut"], offset=0.0, overcut=0.0, units_per_mm=40)
    pts = hpgl_points(text)
    assert pts, "there are points"
    assert all(x == int(x) and y == int(y) for x, y in pts), "integer plotter units"
    assert (800.0, 0.0) in pts, "20 mm at 40 units per mm"


def test_mirror_flips_x():
    tri = np.array([[10.0, 0.0], [30.0, 0.0], [10.0, 10.0]])
    d = Drawing(paths=[VPath(tri, True, "Cut")])
    plain = vinyl.hpgl(d, ["Cut"], offset=0.0, overcut=0.0)
    mir = vinyl.hpgl(d, ["Cut"], offset=0.0, overcut=0.0, mirror=True)
    assert (400.0, 400.0) in hpgl_points(plain)
    assert (1200.0, 400.0) in hpgl_points(mir), "the apex moves to the other side"
    assert (400.0, 400.0) not in hpgl_points(mir)
    xs = [x for x, _ in hpgl_points(mir)][:-1]  # without the final PU0,0
    assert min(xs) == 400.0 and max(xs) == 1200.0, "mirrored within the job, never negative"


def test_only_the_chosen_layers_are_cut():
    d = Drawing(paths=[VPath(rect(10, 10), True, "Cut"),
                       VPath(rect(10, 10, 50), True, "Other")])
    text = vinyl.hpgl(d, ["Cut"], offset=0.0, overcut=0.0)
    xs = [x for x, _ in hpgl_points(text)]
    assert max(xs) <= 10 * vinyl.UNITS_PER_MM, "nothing of the Other layer"


def test_a_drawing_without_paths_is_an_error():
    with pytest.raises(ValueError):
        vinyl.hpgl(Drawing(paths=[VPath(rect(10, 10), True, "Cut")]), ["Nope"], offset=0.25)
    with pytest.raises(ValueError):
        vinyl.hpgl(Drawing(paths=[]), ["Cut"], offset=0.25)


def test_a_path_with_too_few_points_is_ignored():
    """A path the knife cannot follow (one point) is left out; alone, it is nothing to cut."""
    tiny = VPath(np.array([[5.0, 5.0]]), True, "Cut")
    d = Drawing(paths=[tiny, VPath(rect(10, 10), True, "Cut")])
    text = vinyl.hpgl(d, ["Cut"], offset=0.0, overcut=0.0)
    assert text.count("PU") == 2, "only the square is cut (plus the final PU0,0), not the single point"
    with pytest.raises(ValueError):
        vinyl.hpgl(Drawing(paths=[tiny]), ["Cut"], offset=0.0, overcut=0.0)


def test_a_bad_offset_or_overcut_is_refused():
    d = Drawing(paths=[VPath(rect(10, 10), True, "Cut")])
    for bad in ({"offset": -0.1}, {"offset": vinyl.MAX_OFFSET + 0.1},
                {"overcut": -0.1}, {"overcut": vinyl.MAX_OVERCUT + 0.1}):
        with pytest.raises(ValueError):
            vinyl.hpgl(d, ["Cut"], **{**{"offset": 0.25, "overcut": 1.0}, **bad})


# ------------------------------------------------------------------ order, weed box, lines

def test_the_inner_contour_is_cut_before_the_outer():
    """The counter of an O goes before the outside that holds it, so the vinyl cannot shift."""
    outer = VPath(np.array(circle(30, 60)), True, "Cut")
    inner = VPath(np.array(circle(12, 60)), True, "Cut")
    order = vinyl.cut_order([outer, inner])
    radii = [float(np.hypot(*np.asarray(p.pts).T).mean()) for p in order]
    assert radii[0] < radii[1], "the hole first"
    assert len(order) == 2


def test_the_weed_box_surrounds_everything():
    box = vinyl.weed_box([VPath(rect(20, 20), True, "Cut")], 3.0)
    assert np.allclose(box, [[-3, -3], [23, -3], [23, 23], [-3, 23]])


def test_weeding_lines_stay_between_the_shapes():
    left = VPath(rect(20, 20), True, "Cut")
    right = VPath(rect(20, 20, 60), True, "Cut")
    box = vinyl.weed_box([left, right], 3.0)
    lines = vinyl._weed_lines([left, right], box, 5.0)
    assert lines, "a wide gap gets a line"
    for line in lines:
        x = float(line[0][0])
        assert 20.0 < x < 60.0, "a line never crosses a shape"
    assert vinyl._weed_lines([left, right], box, 0.0) == [], "no spacing, no lines"
    tight = vinyl._weed_lines([VPath(rect(20, 20), True, "Cut"),
                               VPath(rect(20, 20, 21), True, "Cut")], box, 5.0)
    assert tight == [], "a gap narrower than the weed gap gets no line"


def test_the_weed_box_is_cut_last():
    d = Drawing(paths=[VPath(rect(20, 20), True, "Cut")])
    plain = vinyl.hpgl(d, ["Cut"], offset=0.0, overcut=0.0)
    weeded = vinyl.hpgl(d, ["Cut"], offset=0.0, overcut=0.0, weed_margin=3.0)
    assert weeded.count("PU") == plain.count("PU") + 1, "the weed box is one more run"
    assert "-120,-120" in weeded, "the box at (-3, -3) in plotter units"


# ------------------------------------------------------------------ the export

def test_the_worksheet_comes_out_as_hpgl(win, tmp_path):
    win.doc.sheet.add_path(rect(40, 30), closed=True, layer="Cut", src=1)
    path = str(tmp_path / "job.plt")
    opt = {"layers": ["Cut"], "compensate": False, "per_layer": False,
           "offset": 0.25, "swivel_angle": 30.0, "overcut": 1.0,
           "weed_margin": None, "weed_lines": False, "mirror": False}
    assert export_vinyl(win, path) == path
    with open(path, encoding="utf-8", newline="") as fh:
        text = fh.read()
    assert "\r" not in text, "the machine reads plain \\n, also on Windows"
    lines = text.splitlines()
    assert lines[0] == "IN;" and lines[-1] == "PU0,0;"
    want = vinyl.hpgl(win.sheet_export_drawing(opt), ["Cut"], offset=0.25,
                      swivel_angle=30.0, overcut=1.0)
    assert text == want, "the file is what vinyl.hpgl writes"


def test_the_vinyl_options_reach_the_file(win, tmp_path):
    win.doc.sheet.add_path(rect(20, 20), closed=True, layer="Cut", src=1)
    base = {"layers": ["Cut"], "compensate": False, "per_layer": False,
            "offset": 0.0, "swivel_angle": 30.0, "overcut": 0.0,
            "weed_margin": None, "weed_lines": False, "mirror": False}
    plain = str(tmp_path / "plain.plt")
    export_vinyl(win, plain, **base)
    mir = str(tmp_path / "mir.plt")
    export_vinyl(win, mir, mirror=True, **{k: v for k, v in base.items() if k != "mirror"})
    weeded = str(tmp_path / "weed.plt")
    export_vinyl(win, weeded, weed_margin=3.0,
                 **{k: v for k, v in base.items() if k != "weed_margin"})
    t_plain = open(plain, encoding="utf-8").read()
    assert "-800" not in t_plain and "800,0" in t_plain
    t_mir = open(mir, encoding="utf-8").read()
    assert t_mir != t_plain and "-" not in t_mir, "mirror flips X, never negative"
    assert open(weeded, encoding="utf-8").read().count("PU") > t_plain.count("PU")


def test_the_save_dialog_offers_hpgl(win, monkeypatch, tmp_path):
    win.doc.sheet.add_path(rect(10, 10), closed=True, layer="Cut", src=1)
    target = str(tmp_path / "job")
    asked = []

    def ask(parent, title, name, flt, *a, **k):
        asked.append((name, flt))
        return target, flt

    monkeypatch.setattr(app_module.QFileDialog, "getSaveFileName", ask)
    got = win.export_sheet("vinyl", options={"layers": ["Cut"], "compensate": False,
                                             "per_layer": False})
    assert got == target + ".plt" and os.path.exists(got)
    assert asked[0][1] == "HPGL for a vinyl cutter (*.plt *.hpgl)"
    assert asked[0][0].endswith(".plt")


def test_the_other_export_kinds_are_untouched(win, tmp_path):
    win.doc.sheet.add_path(rect(20, 20), closed=True, layer="Cut", src=1)
    svg_path = str(tmp_path / "a.svg")
    opt = {"layers": ["Cut"], "compensate": False, "per_layer": False}
    assert win.export_sheet("svg", path=svg_path, options=opt) == svg_path
    text = open(svg_path, encoding="utf-8").read()
    assert "IN;" not in text and "<" in text, "SVG is still SVG"
    assert set(SHEET_EXPORT_KINDS) == {"svg", "dxf", "gcode", "mill", "vinyl", "pen"}


# ------------------------------------------------------------------ the dialog

def test_only_the_vinyl_dialog_asks_for_the_knife(win):
    dialogs = [app_module.SheetExportDialog(win, kind)
               for kind in ("svg", "dxf", "gcode", "mill", "vinyl")]
    try:
        for dlg in dialogs[:-1]:
            assert dlg.vinyl_offset is None, "no knife choices but for vinyl"
            assert "offset" not in dlg.options()
        v = dialogs[-1]
        assert (v.vinyl_offset.minimum(), v.vinyl_offset.maximum()) == (0.0, 2.0)
        assert (v.vinyl_swivel.minimum(), v.vinyl_swivel.maximum()) == (5, 90)
        assert (v.vinyl_overcut.minimum(), v.vinyl_overcut.maximum()) == (0.0, 5.0)
        assert not v.vinyl_weed.isChecked(), "no weed box by default"
        opt = v.options()
        assert opt["offset"] == 0.25 and opt["swivel_angle"] == 30.0 and opt["overcut"] == 1.0
        assert opt["weed_margin"] is None, "the margin only counts with the weed box"
        assert opt["weed_lines"] is False and opt["mirror"] is False
    finally:
        for dlg in dialogs:
            dlg.deleteLater()


def test_the_vinyl_settings_come_back(win, monkeypatch):
    def ok(self, *args):
        self.vinyl_offset.setValue(0.5)
        self.vinyl_swivel.setValue(45)
        self.vinyl_overcut.setValue(2.0)
        self.vinyl_weed.setChecked(True)
        self.vinyl_weed_margin.setValue(5.0)
        self.vinyl_weed_lines.setChecked(True)
        self.vinyl_mirror.setChecked(True)
        self.accept()                       # the OK button, without the screen
        return QDialog.Accepted

    monkeypatch.setattr(app_module.SheetExportDialog, "exec", ok)
    opt = win.sheet_export_options("vinyl")
    assert opt["offset"] == 0.5 and opt["swivel_angle"] == 45.0 and opt["overcut"] == 2.0
    assert opt["weed_margin"] == 5.0
    assert opt["weed_lines"] is True and opt["mirror"] is True
    q = qsettings()
    assert float(q.value(VINYL_OFFSET_KEY)) == 0.5
    assert int(q.value(VINYL_SWIVEL_KEY)) == 45
    assert float(q.value(VINYL_OVERCUT_KEY)) == 2.0
    assert q.value(VINYL_WEED_BOX_KEY) in (True, "true", "1")
    assert float(q.value(VINYL_WEED_MARGIN_KEY)) == 5.0
    assert q.value(VINYL_WEED_LINES_KEY) in (True, "true", "1")
    assert q.value(VINYL_MIRROR_KEY) in (True, "true", "1")
    again = app_module.SheetExportDialog(win, "vinyl")
    try:
        assert again.vinyl_offset.value() == 0.5
        assert again.vinyl_swivel.value() == 45
        assert again.vinyl_overcut.value() == 2.0
        assert again.vinyl_weed.isChecked() is True
        assert again.vinyl_weed_margin.value() == 5.0
        assert again.vinyl_weed_lines.isChecked() is True
        assert again.vinyl_mirror.isChecked() is True
    finally:
        again.deleteLater()


def test_an_svg_export_leaves_the_knife_settings_alone(win, monkeypatch):
    def ok(self, *args):
        self.accept()
        return QDialog.Accepted

    monkeypatch.setattr(app_module.SheetExportDialog, "exec", ok)
    assert win.sheet_export_options("svg")["compensate"] is False
    q = qsettings()
    assert q.value(VINYL_OFFSET_KEY) is None
    assert q.value(VINYL_MIRROR_KEY) is None


# ------------------------------------------------------------------ the menu

def export_menu(win):
    """The Export submenu of the File menu."""
    file_menu = next(a.menu() for a in win.menuBar().actions()
                     if a.text().replace("&", "") == "File")
    return next(a.menu() for a in file_menu.actions()
                if a.menu() is not None and a.text().replace("&", "") == "Export")


def test_the_hpgl_entry_stands_next_to_the_mill_one(win):
    labels = [a.text() for a in export_menu(win).actions() if not a.isSeparator()]
    i = labels.index("G-code for a Mill (.nc)…")
    assert labels[i - 1] == "G-code for a GRBL Laser (.gcode)…"
    assert labels[i + 1] == "HPGL for a vinyl cutter (.plt)…"


def test_the_vinyl_menu_entry_exports_the_worksheet(win, monkeypatch):
    asked = []
    monkeypatch.setattr(win, "export_sheet",
                        lambda kind="svg", path=None, options=None: asked.append(kind))
    win.a_exp_vinyl.trigger()
    assert asked == ["vinyl"]