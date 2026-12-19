"""Big signs in tiles: a shape larger than the bed, cut into tiles with interlocking seams.

`tiling.tile` cuts the selection - closed loops with the even-odd rule, so the holes
stay holes - along a grid of vertical and horizontal seams into pieces that fit inside
the tile minus the margin, and puts a joint along the seams: straight, a dovetail or a
puzzle knob. The tails belong to the piece on the left or below, the sockets to the
one on the right or above, both cut by the same line, so the pieces fit exactly; a
joint is left out where the seam runs through thin material or would cross the outline
or a hole. The pieces do not overlap and together they are the selection, and every
piece is named A1, A2, B1 … with the rows as letters from the bottom.

In the window (Qt offscreen) the command replaces the selected shapes by the pieces in
one undo step, on the same layer with the same style, moved apart in the grid, with an
engraved label in the middle of every piece when that is ticked; undo restores and the
dialog remembers its values in the settings.

Run with:  python -m pytest tests/test_tiling.py
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtWidgets import (QApplication, QCheckBox, QDialog, QDoubleSpinBox,  # noqa: E402
                               QSpinBox)

import volura.app as app_module  # noqa: E402
import volura.tiling as tiling  # noqa: E402
from volura.fonts import text_loops  # noqa: E402
from volura.vector2d import _point_in_poly, next_src, polygon_area  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

RECT = np.array([[0.0, 0.0], [900.0, 0.0], [900.0, 300.0], [0.0, 300.0]])


def area_of(loops):
    """The area of a region given as loops: the holes count negative."""
    return float(sum(polygon_area(L) for L in loops))


def bounds(tiles):
    """The bounding box of all the pieces together."""
    pts = np.vstack([np.vstack(t.loops) for t in tiles])
    return pts.min(axis=0), pts.max(axis=0)


def inside_piece(t, q):
    """True when the point `q` lies in the piece (the holes count as out)."""
    return sum(_point_in_poly(L, q) for L in t.loops) % 2 == 1


# ------------------------------------------------------------------ the grid

def test_a_rectangle_gets_three_columns_and_two_rows():
    # usable 390 x 290 on 400 x 300: the fewest columns and rows that fit
    cols, rows = tiling.plan_grid([RECT], 400, 300, joint="straight", margin=5.0)
    assert (cols, rows) == (3, 2)
    tiles = tiling.tile([RECT], 400, 300, joint="straight", margin=5.0, fit=0.0)
    assert len(tiles) == 6
    assert sum(t.area for t in tiles) == pytest.approx(polygon_area(RECT), rel=1e-3)
    for t in tiles:
        pts = np.vstack(t.loops)
        assert pts[:, 0].max() - pts[:, 0].min() <= 390.0 + 1e-6
        assert pts[:, 1].max() - pts[:, 1].min() <= 290.0 + 1e-6
    widths = sorted({round(float(np.vstack(t.loops)[:, 0].max()
                                - np.vstack(t.loops)[:, 0].min()), 6) for t in tiles})
    assert widths == [300.0], "the seams are spread evenly, the pieces are the same width"


def test_the_seams_are_spread_evenly_over_the_selection():
    tiles = tiling.tile([RECT], 400, 300, joint="straight", margin=5.0, fit=0.0)
    xs = sorted({round(float(np.vstack(t.loops)[:, 0].min()), 6) for t in tiles})
    assert xs == [0.0, 300.0, 600.0], "not a fixed tile size from the left"


# ------------------------------------------------------------------ the joints

def test_the_pieces_do_not_overlap_and_are_the_rectangle_together():
    tiles = tiling.tile([RECT], 400, 300, joint="dovetail", size=12.0, margin=5.0, fit=0.0)
    assert len(tiles) == 6
    total = sum(t.area for t in tiles)
    assert total == pytest.approx(polygon_area(RECT), rel=1e-3)
    for t in tiles:
        pts = np.vstack(t.loops)
        assert pts[:, 0].max() - pts[:, 0].min() <= 390.0 + 1e-6
        assert pts[:, 1].max() - pts[:, 1].min() <= 290.0 + 1e-6


def test_the_left_piece_has_the_tails_and_the_right_one_the_sockets():
    # 900 x 300 on 500 x 400: one seam at x = 450 and nothing else, so the two pieces
    # differ in that seam alone
    tiles = {(t.row, t.col): t for t in
             tiling.tile([RECT], 500, 400, joint="dovetail", size=12.0, margin=5.0, fit=0.0)}
    assert len(tiles) == 2
    left, right = tiles[(0, 0)], tiles[(0, 1)]
    assert left.area > 135000.0, "the left piece gained the tails of the seam at x = 450"
    assert right.area < 135000.0, "the right piece lost the sockets of that seam"
    # the two are cut by the same line: the tips of the tails are the tips of the sockets
    for t in (left, right):
        assert any(abs(p[0] - 462.0) < 1e-6 for p in np.vstack(t.loops)), t.label


def test_the_socket_is_wider_than_the_tail_by_the_fit():
    tiles = {(t.row, t.col): t for t in
             tiling.tile([RECT], 400, 300, joint="dovetail", size=12.0, margin=5.0, fit=0.2)}
    tail = [p for p in np.vstack(tiles[(0, 0)].loops) if abs(p[0] - 312.0) < 1e-6]
    sock = [p for p in np.vstack(tiles[(0, 1)].loops) if abs(p[0] - 312.0) < 1e-6]
    tail_w = max(p[1] for p in tail) - min(p[1] for p in tail)
    sock_w = max(p[1] for p in sock) - min(p[1] for p in sock)
    assert sock_w - tail_w == pytest.approx(0.2, abs=1e-6)


def test_a_puzzle_knob_stays_within_its_depth():
    tiles = tiling.tile([RECT], 400, 300, joint="puzzle", size=12.0, margin=5.0, fit=0.0)
    for t in tiles:
        pts = np.vstack(t.loops)
        assert pts[:, 0].max() - pts[:, 0].min() <= 390.0 + 1e-6
        assert pts[:, 1].max() - pts[:, 1].min() <= 290.0 + 1e-6
    assert sum(t.area for t in tiles) == pytest.approx(polygon_area(RECT), rel=1e-3)


# ------------------------------------------------------------------ holes stay holes

def test_a_ring_keeps_its_hole_and_its_outline():
    th = np.linspace(0, 2 * np.pi, 128, endpoint=False)
    outer = np.column_stack([300 * np.cos(th), 300 * np.sin(th)])
    inner = np.column_stack([200 * np.cos(th), 200 * np.sin(th)])
    ring = abs(polygon_area(outer)) - abs(polygon_area(inner))
    tiles = tiling.tile([outer, inner], 400, 400, joint="dovetail", size=12.0,
                        margin=5.0, fit=0.0)
    assert len(tiles) == 4
    assert sum(t.area for t in tiles) == pytest.approx(ring, rel=1e-3)
    for t in tiles:
        pts = np.vstack(t.loops)
        r = np.hypot(pts[:, 0], pts[:, 1])
        # no joint crosses the inner or the outer circle
        assert r.min() >= 200.0 - 0.05 and r.max() <= 300.0 + 0.05
        assert r.min() < 201.0, "the arc of the hole is still part of the piece"


# ------------------------------------------------------------------ thin strokes

def test_thin_strokes_keep_their_seams_straight():
    loops = text_loops("OK", height=150.0)
    bb = np.vstack(loops)
    # 400 x 120 on a 155 mm tall text: two rows, and with a joint of 24 every stroke
    # the seam crosses is shorter than twice the joint size
    tiles = tiling.tile(loops, 400, 120, joint="dovetail", size=24.0, margin=5.0, fit=0.0)
    assert len(tiles) == 2
    seam = float((bb[:, 1].min() + bb[:, 1].max()) / 2)
    assert sum(t.area for t in tiles) == pytest.approx(
        sum(polygon_area(L) for L in loops), rel=1e-3)
    for t in tiles:
        pts = np.vstack(t.loops)
        if t.row == 0:
            assert pts[:, 1].max() <= seam + 1e-6, "no tail crosses the seam"
        else:
            assert pts[:, 1].min() >= seam - 1e-6, "no socket crosses the seam"


# ------------------------------------------------------------------ the labels

def test_the_labels_run_from_the_bottom_left():
    tiles = {(t.row, t.col): t.label for t in
             tiling.tile([RECT], 400, 300, joint="straight", margin=5.0, fit=0.0)}
    assert tiles == {(0, 0): "A1", (0, 1): "A2", (0, 2): "A3",
                     (1, 0): "B1", (1, 1): "B2", (1, 2): "B3"}


def test_the_label_point_lies_inside_its_piece():
    tiles = tiling.tile([RECT], 400, 300, joint="dovetail", size=12.0, margin=5.0, fit=0.0)
    for t in tiles:
        assert inside_piece(t, t.point), t.label


def test_the_label_point_of_a_strange_piece_is_inside_too():
    # an L: the middle of the bounding box and of the outer loop both fall in the air
    l_shape = np.array([[0.0, 0.0], [300.0, 0.0], [300.0, 60.0],
                        [60.0, 60.0], [60.0, 400.0], [0.0, 400.0]])
    tiles = tiling.tile([l_shape], 200, 200, joint="straight", margin=5.0, fit=0.0)
    assert len(tiles) > 1
    for t in tiles:
        assert inside_piece(t, t.point), t.label


# ------------------------------------------------------------------ what goes wrong

def test_a_selection_that_already_fits_says_so():
    small = RECT * 0.2
    with pytest.raises(ValueError, match="fits on one tile"):
        tiling.tile([small], 400, 300, joint="straight", margin=5.0)


def test_a_tile_too_small_for_the_joints():
    with pytest.raises(ValueError, match="three joint sizes"):
        tiling.tile([RECT], 30.0, 30.0, joint="dovetail", size=12.0, margin=5.0)


def test_nothing_selected():
    with pytest.raises(ValueError, match="Select the closed shapes"):
        tiling.tile([], 400, 300)
    with pytest.raises(ValueError, match="no area"):
        tiling.tile([np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]])], 400, 300)


# ------------------------------------------------------------------ in the window

@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()
    w.resize(900, 600)
    # every setting the tiling tests rely on, set here (CI runs the suite in one process)
    w.settings.tiling_tile_w = 200.0
    w.settings.tiling_tile_h = 150.0
    w.settings.tiling_margin = 5.0
    w.settings.tiling_joint = "straight"
    w.settings.tiling_joint_size = 12.0
    w.settings.tiling_fit = 0.1
    w.settings.tiling_labels = True
    yield w
    w.doc.dirty = False
    w.close()


def accept_dialog(monkeypatch):
    monkeypatch.setattr(app_module.QDialog, "exec", lambda dlg: QDialog.Accepted)


def shape(win, pts, op="cut", closed=True, filled=True, rule="evenodd"):
    """A path on a layer of the worksheet by operation, selected."""
    sheet = win.doc.sheet
    layer = sheet.default_layer(op) or sheet.free_layer_name(op)
    p = sheet.add_path(pts, closed=closed, layer=layer, filled=filled, rule=rule,
                       src=next_src(sheet.paths))
    win.set_mode("2d")
    win.sheet_view.add_to_selection([p])
    return p


def options(**over):
    o = {"w": 200.0, "h": 150.0, "margin": 5.0, "joint": "straight",
         "size": 12.0, "fit": 0.0, "labels": False}
    o.update(over)
    return o


def test_the_command_splits_in_one_undo_step_and_keeps_layer_and_style(win):
    p = shape(win, [[0, 0], [500, 0], [500, 200], [0, 200]])
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    made = win.apply_split_tiles(options())
    assert len(win.doc.undo_stack) == steps + 1, "one undo step for all the pieces"
    assert made is not None and len(made) == 6, "3 x 2 tiles"
    assert all(q.closed and q.layer == p.layer for q in made)
    assert all(q.filled == p.filled and q.rule == p.rule for q in made), \
        "the pieces keep the layer and the style of the shape"
    assert p not in win.doc.sheet.paths
    srcs = {int(q.src) for q in made}
    assert len(srcs) == len(made), "every piece is its own part"
    lo, hi = np.vstack([np.asarray(q.pts) for q in made]).min(axis=0), \
        np.vstack([np.asarray(q.pts) for q in made]).max(axis=0)
    assert hi[0] - lo[0] > 500.0, "the pieces are moved apart in the grid"
    win.doc.undo()
    assert win.doc.sheet.paths == before


def test_the_labels_go_on_the_engrave_layer_when_ticked(win):
    shape(win, [[0, 0], [500, 0], [500, 200], [0, 200]])
    engrave = win.doc.sheet.default_layer("engrave")
    before = list(win.doc.sheet.paths)
    made = win.apply_split_tiles(options(labels=True))
    assert made is not None
    fresh = [q for q in win.doc.sheet.paths if q not in before]
    labels = [q for q in fresh if q.layer == engrave]
    pieces = [q for q in fresh if q.layer != engrave]
    assert len(pieces) == 6
    assert labels, "the labels are engraved"
    assert all(q.closed for q in labels)
    assert len(labels) > 6, "A1 … B3 spelled out in contours"
    win.doc.undo()
    assert win.doc.sheet.paths == before


def test_no_labels_when_not_ticked(win):
    shape(win, [[0, 0], [500, 0], [500, 200], [0, 200]])
    engrave = win.doc.sheet.default_layer("engrave")
    before = {id(q) for q in win.doc.sheet.paths}
    made = win.apply_split_tiles(options(labels=False))
    assert made is not None
    fresh = [q for q in win.doc.sheet.paths if id(q) not in before]
    assert all(q.layer != engrave for q in fresh), "no engraving when the box is off"


def test_a_shape_that_already_fits_changes_nothing(win):
    shape(win, [[0, 0], [100, 0], [100, 80], [0, 80]])
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    assert win.apply_split_tiles(options()) is None
    assert len(win.doc.undo_stack) == steps, "nothing changed, so no undo step"
    assert win.doc.sheet.paths == before
    assert "fits on one tile" in win.hint.text()


def test_the_dialog_starts_at_the_last_values_and_remembers_the_new_ones(win, monkeypatch):
    shape(win, [[0, 0], [500, 0], [500, 200], [0, 200]])
    win.settings.tiling_tile_w, win.settings.tiling_tile_h = 250.0, 160.0
    win.settings.tiling_joint = "puzzle"
    win.settings.tiling_fit = 0.25
    win.settings.tiling_labels = False
    seen = {}

    def fill(dlg):
        seen["start"] = (dlg.w.value(), dlg.h.value(), dlg.joint.currentData(),
                         dlg.fit.value(), dlg.labels.isChecked())
        dlg.w.setValue(200.0)
        dlg.h.setValue(150.0)
        dlg.joint.setCurrentIndex(1)
        dlg.fit.setValue(0.1)
        dlg.labels.setChecked(True)
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.split_tiles_dialog()
    assert seen["start"] == (250.0, 160.0, "puzzle", 0.25, False)
    assert win.settings.tiling_tile_w == 200.0
    assert win.settings.tiling_joint == "dovetail"
    assert win.settings.tiling_fit == pytest.approx(0.1)
    assert win.settings.tiling_labels is True


def test_the_action_needs_a_closed_shape_selected(win):
    win.set_mode("2d")
    win.sheet_view.clear_selection()
    win.refresh_stencil()
    assert not win.a_split_tiles.isEnabled()
    p = shape(win, [[0, 0], [500, 0], [500, 200], [0, 200]])
    win.refresh_stencil()
    assert win.a_split_tiles.isEnabled()
    win.sheet_view.clear_selection()
    win.refresh_stencil()
    assert not win.a_split_tiles.isEnabled()


def test_the_dialog_says_what_the_selection_becomes(win, monkeypatch):
    shape(win, [[0, 0], [500, 0], [500, 200], [0, 200]])
    seen = {}

    def fill(dlg):
        seen["line"] = dlg.report.text()
        return QDialog.Rejected

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.split_tiles_dialog()
    assert seen["line"] == "3 x 2 tiles of at most 200 x 150 mm"


def test_the_tile_defaults_come_from_the_sheet(win, monkeypatch):
    win.doc.sheet.sheet_w, win.doc.sheet.sheet_h = 600.0, 400.0
    win.settings.tiling_tile_w = 0.0
    win.settings.tiling_tile_h = 0.0
    shape(win, [[0, 0], [1500, 0], [1500, 900], [0, 900]])
    seen = {}

    def fill(dlg):
        seen["start"] = (dlg.w.value(), dlg.h.value())
        return QDialog.Rejected

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.split_tiles_dialog()
    assert seen["start"] == (600.0, 400.0)

def test_a_dovetail_is_wider_at_its_tip_than_at_the_seam():
    """Only a tail that widens away from the seam locks the two tiles together."""
    rect = np.array([[0.0, 0.0], [600.0, 0.0], [600.0, 200.0], [0.0, 200.0]])
    tiles = tiling.tile([rect], 400, 300, joint="dovetail", size=12.0, fit=0.0)
    left = [t for t in tiles if t.col == 0][0]
    loop = np.asarray(left.loops[0])
    tip_x = loop[:, 0].max()
    seam_x = tip_x - 12.0

    def width_at(x):
        """The total height of material of the left piece along the vertical line x."""
        ys = []
        n = len(loop)
        for i in range(n):
            (x0, y0), (x1, y1) = loop[i], loop[(i + 1) % n]
            if (x0 - x) * (x1 - x) < 0:
                ys.append(y0 + (y1 - y0) * (x - x0) / (x1 - x0))
        ys.sort()
        return sum(ys[k + 1] - ys[k] for k in range(0, len(ys) - 1, 2))

    near_seam = width_at(seam_x + 0.5)
    near_tip = width_at(tip_x - 0.5)
    assert near_tip > near_seam
