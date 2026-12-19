"""Tracing the tools of a photograph: the paper, the rectify and the outlines.

Every photo here is made in numpy - a sheet of A4 laid on a table and seen from an angle,
with the tools drawn on it in millimetres - so the size that comes back can be measured
against the size that went in. The last block runs the whole thing through the window, as
File > Import > Trace Tools on Photo… does, and checks the outlines on the worksheet.

Run with:  python -m pytest tests
"""
import math
import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QEvent, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QMouseEvent  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialogButtonBox  # noqa: E402

from volura import photo_trace as pt  # noqa: E402
from volura.vector2d import polygon_area, regions  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

#: the grey of the table, of the paper and of a tool: the scale of `laser_image.to_gray`,
#: where 1.0 is dark
TABLE, PAPER, TOOL = 0.60, 0.05, 1.0

#: a sheet of A4 in perspective on a photo of 1200 by 900 pixels, in pixels: top left,
#: top right, bottom right, bottom left. The camera looks from above and a little from the
#: side, so the far edge is shorter than the near one
CORNERS = np.array([[300.0, 80.0], [900.0, 80.0], [960.0, 840.0], [240.0, 840.0]])

#: a bar of 100 by 20 mm and a disc of 40 mm across, laid on the paper in millimetres
TOOLS = [("rect", (100.0, 20.0), (105.0, 80.0)), ("disc", 20.0, (105.0, 200.0))]


def photo_of(corners=CORNERS, size=(900, 1200), paper="A4", tools=TOOLS, table=TABLE):
    """The photo of a sheet of paper whose four corners are `corners`, with `tools` on it.

    A tool is a ("rect", (width, height), (u, v)), a ("disc", radius, (u, v)) or a
    ("ring", (outer radius, inner radius), (u, v)), and (u, v) is the middle of it in
    millimetres from the top left corner of the paper.
    """
    rows, cols = size
    width_mm, height_mm = pt.paper_size(paper)
    photo4 = np.asarray(corners, dtype=float)
    paper4 = np.array([[0.0, 0.0], [width_mm, 0.0], [width_mm, height_mm], [0.0, height_mm]])
    back = pt.homography(photo4, paper4)             # a pixel of the photo as paper millimetres
    ys, xs = np.mgrid[0:rows, 0:cols]
    homo = np.stack([xs.ravel() + 0.5, ys.ravel() + 0.5, np.ones(rows * cols)], axis=1) @ back.T
    u = (homo[:, 0] / homo[:, 2]).reshape(rows, cols)
    v = (homo[:, 1] / homo[:, 2]).reshape(rows, cols)
    on_paper = (u >= 0.0) & (u <= width_mm) & (v >= 0.0) & (v <= height_mm)
    gray = np.where(on_paper, PAPER, table)
    for kind, shape, at in (tools or []):
        if kind == "rect":
            w, h = shape
            hit = on_paper & (np.abs(u - at[0]) <= 0.5 * w) & (np.abs(v - at[1]) <= 0.5 * h)
        elif kind == "disc":
            hit = on_paper & ((u - at[0]) ** 2 + (v - at[1]) ** 2 <= shape * shape)
        elif kind == "ring":
            r_o, r_i = shape
            far = (u - at[0]) ** 2 + (v - at[1]) ** 2
            hit = on_paper & (far <= r_o * r_o) & (far >= r_i * r_i)
        else:
            raise ValueError(kind)
        gray[hit] = TOOL
    return gray


def traced(tools=TOOLS, corners=CORNERS, **options):
    """The outlines of a photo of `tools`, as `File > Import > Trace Tools on Photo…` finds them."""
    photo = photo_of(corners=corners, tools=tools)
    found = pt.find_paper(photo)
    assert found is not None
    return pt.trace(pt.rectify(photo, found, "A4", 4.0), 4.0, **options)


def extent(loop):
    """The width and the height of a loop in millimetres."""
    lo, hi = np.min(loop, axis=0), np.max(loop, axis=0)
    return float(hi[0] - lo[0]), float(hi[1] - lo[1])


def biggest(loops):
    """The loop with the largest area of them all."""
    return max(loops, key=lambda loop: abs(polygon_area(loop)))


# ------------------------------------------------------------------ the paper

def test_the_four_corners_of_the_paper_are_found():
    found = pt.find_paper(photo_of())
    assert found is not None
    assert np.abs(found - CORNERS).max() < 0.01 * max(photo_of().shape)
    assert found[0][1] < found[2][1] and found[1][1] < found[3][1], "the top corners are on top"


def test_a_photo_of_one_colour_has_no_paper():
    assert pt.find_paper(np.full((600, 800), 0.5)) is None


def test_a_photo_too_small_to_measure_is_refused():
    with pytest.raises(ValueError, match="too small"):
        pt.find_paper(np.full((300, 400), 0.5))


def test_a_paper_that_fills_the_whole_photo_is_still_the_paper():
    gray = np.full((1200, 900), PAPER)
    gray[300:400, 200:700] = TOOL                  # a bar of 100 by 25 mm on the sheet
    found = pt.find_paper(gray)
    assert found is not None
    loops = pt.trace(pt.rectify(gray, found, "A4", 4.0), 4.0)
    assert len(loops) == 1
    assert sorted(extent(loops[0])) == pytest.approx([24.75, 116.7], abs=1.0)


def test_a_rectified_paper_is_the_paper_at_the_size_it_has():
    rect = pt.rectify(photo_of(), CORNERS, "A4", 4.0)
    assert rect.shape == (1188, 840), "297 by 210 mm at four pixels to the millimetre"


def test_a_paper_that_lies_sideways_comes_out_landscape():
    gray = np.zeros((80, 80))
    wide = np.array([[0.0, 0.0], [70.0, 0.0], [70.0, 50.0], [0.0, 50.0]])
    tall = np.array([[0.0, 0.0], [50.0, 0.0], [50.0, 70.0], [0.0, 70.0]])
    assert pt.rectify(gray, wide, "A4", 4.0).shape == (840, 1188)
    assert pt.rectify(gray, tall, "A4", 4.0).shape == (1188, 840)


# ------------------------------------------------------------------ the outlines

def test_the_tools_come_back_at_the_size_they_have():
    loops = traced()
    assert len(loops) == 2
    bar = biggest(loops)
    assert sorted(extent(bar)) == pytest.approx([20.0, 100.0], abs=1.0)
    disc = min(loops, key=lambda loop: abs(polygon_area(loop)))
    area = math.pi * 20.0 ** 2
    assert abs(polygon_area(disc)) == pytest.approx(area, rel=0.03)


def test_every_outer_loop_runs_counter_clockwise():
    for loop in traced():
        assert polygon_area(loop) > 0.0


def test_the_outlines_stand_on_the_bottom_left_of_the_paper():
    loops = traced()
    bar = biggest(loops)
    lo = np.min(bar, axis=0)
    # the bar is laid 55 mm from the left edge of the paper and its middle is 80 mm down
    # from the top of a sheet of 297 mm, so its bottom left is at 55 by 297 - 90
    assert lo[0] == pytest.approx(55.0, abs=1.0)
    assert lo[1] == pytest.approx(297.0 - 90.0, abs=1.0)


def test_clearance_gives_a_tool_a_millimetre_all_round():
    loops = traced(clearance=1.0)
    disc = min(loops, key=lambda loop: abs(polygon_area(loop)))
    assert sorted(extent(disc)) == pytest.approx([42.0, 42.0], abs=0.6)
    assert abs(polygon_area(disc)) == pytest.approx(math.pi * 21.0 ** 2, rel=0.02)


def test_a_ring_keeps_its_hole():
    loops = traced(tools=[("ring", (20.0, 10.0), (105.0, 150.0))])
    assert len(loops) == 2
    outer, hole = sorted(loops, key=lambda loop: abs(polygon_area(loop)), reverse=True)
    assert polygon_area(outer) > 0.0 and polygon_area(hole) < 0.0, "the hole runs the other way"
    assert abs(polygon_area(outer)) == pytest.approx(math.pi * 20.0 ** 2, rel=0.03)
    assert abs(polygon_area(hole)) == pytest.approx(math.pi * 10.0 ** 2, rel=0.05)


def test_a_hole_smaller_than_a_quarter_of_a_square_cm_is_filled():
    loops = traced(tools=[("ring", (20.0, 1.5), (105.0, 150.0))])
    assert len(loops) == 1
    assert abs(polygon_area(loops[0])) == pytest.approx(math.pi * 20.0 ** 2, rel=0.03)


def test_a_speck_is_no_tool():
    tools = TOOLS + [("disc", 0.4, (40.0, 250.0)), ("disc", 0.6, (170.0, 250.0))]
    loops = traced(tools=tools)
    assert len(loops) == 2


def test_the_edge_of_the_paper_is_not_traced():
    tools = TOOLS + [("rect", (180.0, 2.0), (105.0, 296.0)), ("rect", (2.0, 250.0), (2.0, 150.0))]
    assert len(traced(tools=tools)) == 2


def test_a_tool_that_hangs_over_the_edge_of_the_paper_is_traced_what_lies_on_it():
    # a bar of 100 by 20 mm whose middle is 30 mm from the left edge, so 20 mm of it hangs
    # over the paper and 5 mm of what is left lies in the border that is not traced
    loops = traced(tools=[("rect", (100.0, 20.0), (30.0, 150.0))])
    assert len(loops) == 1
    assert sorted(extent(loops[0])) == pytest.approx([20.0, 75.0], abs=1.0)


def test_a_tool_that_lies_on_the_table_is_no_tool():
    with pytest.raises(ValueError, match="Nothing to trace"):
        traced(tools=[("rect", (100.0, 20.0), (-40.0, 150.0))])


def test_a_paper_without_tools_has_nothing_to_trace():
    with pytest.raises(ValueError, match="Nothing dark"):
        traced(tools=[])


def test_the_level_can_be_set_by_hand():
    assert len(traced(level=0.9)) == 2, "only the tools are that dark"
    with pytest.raises(ValueError, match="Nothing dark"):
        traced(level=1.5)                    # nothing is that dark


def test_the_options_at_zero_leave_the_tool_as_it_is():
    loops = traced(clearance=0.0, simplify=0.0, min_area=0.0)
    assert sorted(extent(biggest(loops))) == pytest.approx([20.0, 100.0], abs=0.5)
    disc = min(loops, key=lambda loop: abs(polygon_area(loop)))
    assert sorted(extent(disc)) == pytest.approx([40.0, 40.0], abs=0.5)


# ------------------------------------------------------------------ marching squares

def grey_of(mask, ppm=4.0):
    """A rectified paper of the shape of `mask`, with the dark of it as the tools."""
    gray = np.full(mask.shape, PAPER)
    gray[mask] = TOOL
    return gray


def test_a_single_pixel_is_a_loop_of_four_points():
    mask = np.zeros((20, 30), dtype=bool)
    mask[10, 15] = True
    (loop,) = pt._contours(mask)
    assert len(loop) == 4
    assert abs(polygon_area(loop)) == pytest.approx(0.5)
    steps = np.hypot(*(np.roll(loop, -1, axis=0) - loop).T)
    assert np.allclose(steps, 0.5 * math.sqrt(2.0)), "the boundary is a diamond of half pixels"


def test_two_pixels_that_touch_at_a_corner_stay_two_loops():
    mask = np.zeros((20, 30), dtype=bool)
    mask[8, 8] = True
    mask[9, 9] = True
    loops = pt._contours(mask)
    assert len(loops) == 2, "the middle of a saddle is light, so the two stay apart"
    for loop in loops:
        assert len(loop) == 4


def test_a_u_shape_is_one_loop():
    mask = np.zeros((40, 40), dtype=bool)
    mask[5:35, 5:35] = True
    mask[12:35, 12:28] = False
    (loop,) = pt._contours(mask)
    assert len(loop) > 8
    assert polygon_area(loop) < 0.0, "the boundary runs clockwise on a mask alone"


def test_a_u_shape_comes_back_as_one_counter_clockwise_loop():
    mask = np.zeros((40, 40), dtype=bool)
    mask[5:35, 5:35] = True
    mask[12:35, 12:28] = False
    loops = pt.trace(grey_of(mask), 4.0, level=0.5, min_area=0.0, simplify=0.0, border=0.0)
    assert len(loops) == 1
    assert polygon_area(loops[0]) > 0.0
    assert extent(loops[0]) == pytest.approx([7.5, 7.5], abs=0.1)


# ------------------------------------------------------------------ the dialog

def drag(view, start, end):
    """Drag the handle of `view` from one point of it to another, as a mouse does."""
    def event(kind, at):
        return QMouseEvent(kind, at, at, Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
    view.mousePressEvent(event(QEvent.MouseButtonPress, start))
    view.mouseMoveEvent(event(QEvent.MouseMove, end))
    view.mouseReleaseEvent(event(QEvent.MouseButtonRelease, end))


def dialog_of(win, tools=TOOLS):
    """The dialog of a photo of `tools`, with the settings this test sets itself."""
    from volura.photo_trace_dialog import TracePhotoDialog
    win.settings.photo_trace_paper = "A4"
    win.settings.photo_trace_auto = True
    win.settings.photo_trace_level = 0.5
    win.settings.photo_trace_clearance = 0.0
    win.settings.photo_trace_simplify = 0.3
    win.settings.photo_trace_min_area = 100.0
    photo = photo_of(tools=tools)
    dlg = TracePhotoDialog(win, photo, pt.find_paper(photo), "tools.jpg")
    dlg.resize(1000, 720)
    dlg.show()
    QApplication.processEvents()
    return dlg


def test_the_dialog_traces_the_photo_as_it_opens(win):
    dlg = dialog_of(win)
    assert len(dlg.loops) == 2
    assert sorted(extent(biggest(dlg.loops))) == pytest.approx([20.0, 100.0], abs=1.0)
    assert dlg.buttons.button(QDialogButtonBox.Ok).isEnabled()
    assert dlg.options()["paper"] == "A4"
    assert dlg.options()["level"] is None, "the level comes from the photo itself"
    dlg.close()


def test_a_dialog_with_no_tools_says_so_and_keeps_ok_shut(win):
    dlg = dialog_of(win, tools=[])
    assert dlg.loops == []
    assert not dlg.buttons.button(QDialogButtonBox.Ok).isEnabled()
    assert dlg.note.text(), "the dialog says why there is nothing to trace"
    dlg.close()


def test_the_dialog_counts_a_ring_with_its_hole_as_one_tool(win):
    dlg = dialog_of(win, tools=[("ring", (30.0, 14.0), (105.0, 150.0)),
                                ("disc", 20.0, (105.0, 240.0))])
    assert len(dlg.loops) == 3
    assert dlg.note.text().startswith("2 ")
    dlg.close()


def test_dragging_a_corner_traces_the_paper_again(win):
    dlg = dialog_of(win)
    before = extent(biggest(dlg.loops))[0]
    view = dlg.view
    here = view._to_view(view.corners[0])
    drag(view, here, here + QPointF(60.0, 40.0))
    time.sleep(0.2)
    QApplication.processEvents()
    assert abs(extent(biggest(dlg.loops))[0] - before) > 2.0, "the paper is smaller now"
    dlg.close()


# ------------------------------------------------------------------ the command
@pytest.fixture()
def win(monkeypatch, tmp_path):
    from volura import app as app_module
    from volura.app import MainWindow
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    monkeypatch.setattr(app_module, "autosave_path", lambda: str(tmp_path / "autosave.volura"))
    w = MainWindow()
    w.doc.dirty = False
    yield w
    w.doc.dirty = False
    w.close()


def test_the_traced_tools_come_on_the_worksheet_in_one_undo_step(win):
    loops = traced()
    before = len(win.doc.sheet.paths)
    added = win.add_traced_tools_to_sheet(loops)
    assert len(added) == 2 == len(win.doc.sheet.paths) - before
    assert all(p.closed and len(p.pts) >= 3 for p in added)
    assert win.doc.sheet.layers[added[0].layer].op == "cut"
    assert win.mode == "2d"
    win.doc.undo()
    assert len(win.doc.sheet.paths) == before


def test_a_ring_is_one_shape_with_a_hole_on_the_worksheet(win):
    loops = traced(tools=[("ring", (20.0, 10.0), (105.0, 150.0))])
    added = win.add_traced_tools_to_sheet(loops)
    shapes = regions(added)
    assert len(shapes) == 1
    assert len(shapes[0]) == 2
    assert sum(polygon_area(loop) for loop in shapes[0]) == pytest.approx(
        math.pi * (20.0 ** 2 - 10.0 ** 2), rel=0.05)