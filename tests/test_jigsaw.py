"""Jigsaw Puzzle: the cut lines of a puzzle for the laser, over a rectangle or a shape.

`volura.jigsaw` lays a grid of `rows` x `cols` pieces over a rectangle and returns the
inner edges as open polylines, the border as a closed loop and the pieces as closed
loops. Every inner edge between two neighbouring pieces is cut once, with one knob in the
middle on a random side, so a laser does not burn a shared edge twice; the knobs stay in
the middle 60 % of their edge and below 0.35 of its length, so neighbouring edges never
touch. `clip` lays the same grid over a selected closed shape, cuts the inner edges off
at its outline and merges the slivers at that outline into their largest neighbour.

These tests (Qt offscreen) measure the grid, the pieces and the knobs, the puzzle over a
circle, and the place in the interface (the Laser and Mill menu next to Fit Test, the
lines on the worksheet in one undo step, over a shape the shape itself untouched).

Run with:  python -m pytest tests/test_jigsaw.py
"""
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
from volura import jigsaw, sheet_dialogs  # noqa: E402
from volura.sheet_dialogs import JigsawDialog  # noqa: E402
from volura.vector2d import VPath, polygon_area  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

W, H, ROWS, COLS = 297.0, 210.0, 4, 6
CW, CH = W / COLS, H / ROWS
INNER = (ROWS - 1) * COLS + (COLS - 1) * ROWS          # 38 inner edges of a 4 x 6 puzzle
OPTIONS = {"over": "rect", "width": W, "height": H, "rows": ROWS, "cols": COLS,
           "knob": 0.22, "jitter": 0.15, "seed": 1}
R = 75.0
CIRCLE = np.column_stack([R + R * np.cos(np.linspace(0.0, 2.0 * np.pi, 181)[:-1]),
                          R + R * np.sin(np.linspace(0.0, 2.0 * np.pi, 181)[:-1])])


def made(**kw):
    """A puzzle over a rectangle; the keywords go to `jigsaw.puzzle`."""
    o = {"width": W, "height": H, "rows": ROWS, "cols": COLS, "seed": 1}
    o.update(kw)
    return jigsaw.puzzle(**o)


def area(loop):
    return abs(polygon_area(loop))


def closed(loop):
    """A closed polyline with its last point back at the first, for the segment tests."""
    q = np.asarray(loop, dtype=float)
    return np.vstack([q, q[:1]])


def crossings(a, b):
    """The proper crossings of the segments of polyline a with those of polyline b."""
    A = np.stack([a[:-1], a[1:]], axis=1)
    B = np.stack([b[:-1], b[1:]], axis=1)
    r, s = A[:, 1, :] - A[:, 0, :], B[:, 1, :] - B[:, 0, :]
    w = B[:, 0, :][None, :, :] - A[:, 0, :][:, None, :]
    den = r[:, None, 0] * s[None, :, 1] - r[:, None, 1] * s[None, :, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (w[..., 0] * s[None, :, 1] - w[..., 1] * s[None, :, 0]) / den
        u = (w[..., 0] * r[:, None, 1] - w[..., 1] * r[:, None, 0]) / den
    ok = (np.abs(den) > 1e-12) & (t > 1e-9) & (t < 1 - 1e-9) & (u > 1e-9) & (u < 1 - 1e-9)
    return np.argwhere(ok)


def simple(loop):
    """Is a closed polyline a simple polygon: no segment crosses another."""
    q = closed(loop)
    return crossings(q, q).size == 0


def horizontal(cells):
    """Which inner edges run horizontally: the two pieces they divide stand side by side."""
    return [a[1] == b[1] for a, b in cells]


def knob_side(line, across_x):
    """On which side of its edge the knob of a line is, from its points alone."""
    q = np.asarray(line, dtype=float)
    dev = q[:, 0 if across_x else 1] - q[0, 0 if across_x else 1]
    return 1.0 if dev[int(np.argmax(np.abs(dev)))] > 0 else -1.0


def knob_runs(loop, cell):
    """How many knobs a piece has that stick out of and that sink into its cell."""
    q = np.asarray(loop, dtype=float)
    x0, y0 = cell[1] * CW, cell[0] * CH
    x1, y1 = x0 + CW, y0 + CH
    out = (q[:, 0] < x0 - 1e-9) | (q[:, 0] > x1 + 1e-9) | \
          (q[:, 1] < y0 - 1e-9) | (q[:, 1] > y1 + 1e-9)
    inside = (q[:, 0] > x0 + 1e-9) & (q[:, 0] < x1 - 1e-9) & \
             (q[:, 1] > y0 + 1e-9) & (q[:, 1] < y1 - 1e-9)
    state = np.where(out, 1, np.where(inside, -1, 0))
    starts = (state != 0) & (np.roll(state, 1) == 0)
    want = starts & (state == 1)
    return int(np.count_nonzero(want)), int(np.count_nonzero(starts & (state == -1)))


def cell_of(loop):
    """The cell of the grid a piece lies in: the middle of its bounding box is in it."""
    q = np.asarray(loop, dtype=float)
    x = 0.5 * (q[:, 0].min() + q[:, 0].max())
    y = 0.5 * (q[:, 1].min() + q[:, 1].max())
    return int(y // CH), int(x // CW)


def ink(widget):
    """How many pixels of a widget are not white: what its paintEvent drew."""
    img = widget.grab().toImage().convertToFormat(QImage.Format_ARGB32)
    a = np.frombuffer(img.bits(), dtype=np.uint8).reshape(img.height(), img.width(), 4)
    return int(np.count_nonzero(a[:, :, :3].min(axis=2) < 200))


def union_area(loops):
    sections = [mf.CrossSection([closed(q)], mf.FillRule.EvenOdd) for q in loops]
    return mf.CrossSection.batch_boolean(sections, mf.OpType.Add).area()


@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()            # handle the deferred initial view now
    w.resize(900, 600)
    w.settings.jigsaw_over = "rect"
    w.settings.jigsaw_width, w.settings.jigsaw_height = W, H
    w.settings.jigsaw_rows, w.settings.jigsaw_cols = ROWS, COLS
    w.settings.jigsaw_knob, w.settings.jigsaw_jitter = 0.22, 0.15
    w.settings.jigsaw_seed = 1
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


def contour(win, pts, op="cut"):
    """A closed path on a layer of the worksheet by operation, selected."""
    sheet = win.doc.sheet
    layer = sheet.default_layer(op) or sheet.free_layer_name(op)
    p = sheet.add_path(pts, closed=True, layer=layer)
    win.set_mode("2d")
    win.sheet_view.add_to_selection([p])
    return p


# ------------------------------------------------------------------ the grid

def test_there_is_one_open_line_per_shared_edge_and_one_piece_per_cell():
    p = made()
    assert len(p["edges"]) == INNER == 38
    assert len(p["pieces"]) == ROWS * COLS == 24
    for line in p["edges"]:
        assert len(line) >= 2
        assert not np.allclose(line[0], line[-1]), "an inner edge is open at both ends"
    assert np.allclose(p["border"], [[0, 0], [W, 0], [W, H], [0, H]])


def test_the_pieces_add_up_to_the_puzzle_and_do_not_overlap():
    p = made(jitter=0.3)
    areas = [area(q) for q in p["pieces"]]
    assert sum(areas) == pytest.approx(W * H, rel=1e-3)
    assert union_area(p["pieces"]) == pytest.approx(W * H, rel=1e-3)
    assert all(polygon_area(q) > 0 for q in p["pieces"]), "every piece runs counter-clockwise"


def test_every_piece_is_a_simple_polygon():
    for jitter in (0.0, 0.15, 0.3):
        for q in made(jitter=jitter, seed=5)["pieces"]:
            assert simple(q), f"a piece crosses itself with jitter {jitter}"


def test_no_two_inner_lines_cross_except_at_the_corners_of_the_grid():
    for seed in (1, 9):
        p = made(seed=seed, jitter=0.3)
        lines = p["edges"]
        for i in range(len(lines)):
            for j in range(i + 1, len(lines)):
                assert crossings(lines[i], lines[j]).size == 0, f"edges {i} and {j} cross"


def test_every_line_runs_from_one_corner_of_the_grid_to_the_next():
    for line in made(jitter=0.3)["edges"]:
        for q in (line[0], line[-1]):
            assert abs(q[0] / CW - round(q[0] / CW)) < 1e-9
            assert abs(q[1] / CH - round(q[1] / CH)) < 1e-9


def test_the_knob_stays_in_the_middle_of_its_edge_and_low():
    """A knob is small enough that two neighbouring edges can never touch each other."""
    p = made(knob=0.26, jitter=0.3, seed=6)
    for line, (a, b) in zip(p["edges"], p["edge_cells"]):
        across = 1 if a[1] == b[1] else 0          # a horizontal edge bends in y
        length = CW if across == 1 else CH
        q = np.asarray(line, dtype=float)
        dev = q[:, across] - q[0, across]
        along = q[:, 1 - across] - q[0, 1 - across]
        assert np.abs(dev).max() < 0.35 * length, "a knob reaches too far over its edge"
        far = np.abs(dev) > 0.5 * np.abs(dev).max()
        assert along[far].min() >= 0.2 * length - 1e-9, "a knob sits too near a corner"
        assert along[far].max() <= 0.8 * length + 1e-9, "a knob sits too near a corner"


# ------------------------------------------------------------------ the knobs

def test_without_jitter_every_horizontal_edge_has_the_same_knob():
    p = made(jitter=0.0)
    sides = horizontal(p["edge_cells"])
    hor = [q for q, is_h in zip(p["edges"], sides) if is_h]
    assert len(hor) == (ROWS - 1) * COLS

    def straight(line):
        q = np.asarray(line, dtype=float)
        return q - q[0]

    base = straight(hor[0])
    for q in hor[1:]:
        other = straight(q)
        assert len(other) == len(base)
        assert np.allclose(other, base) or np.allclose(other * [1.0, -1.0], base), \
            "the knobs are not the same shape"


def test_the_seed_makes_the_puzzle_reproducible():
    a, b, c = made(seed=7), made(seed=7), made(seed=8)
    for q, r in zip(a["edges"], b["edges"]):
        assert np.allclose(q, r)
    assert not all(q.shape == r.shape and np.allclose(q, r)
                   for q, r in zip(a["edges"], c["edges"]))


def test_another_seed_puts_the_knobs_on_the_other_side():
    a, b = made(seed=3), made(seed=4)
    sides = [[knob_side(q, not is_h) for q, is_h in zip(p["edges"], horizontal(p["edge_cells"]))]
             for p in (a, b)]
    assert sides[0] != sides[1], "another seed gives the same knob sides"
    assert all(s in (1.0, -1.0) for s in sides[0])


def test_every_piece_has_zero_to_four_knobs_and_one_per_inner_edge():
    p = made(jitter=0.0)
    for loop in p["pieces"]:
        r, c = cell_of(loop)
        out, into = knob_runs(loop, (r, c))
        inner = (r > 0) + (r < ROWS - 1) + (c > 0) + (c < COLS - 1)
        assert 0 <= out <= 4 and 0 <= into <= 4
        assert out + into == inner, f"the piece at {r}, {c} has {out} out and {into} in"


# ------------------------------------------------------------------ over a shape

def circle_puzzle(rows=4, cols=4):
    return jigsaw.clip(jigsaw.puzzle(2 * R, 2 * R, rows, cols, seed=2), [CIRCLE])


def full_piece(rows, cols):
    """The area of one piece of the grid over the circle: the bounding box over the cells."""
    return 4 * R * R / float(rows * cols)


def test_over_a_circle_no_line_reaches_outside_and_the_pieces_fill_it():
    p = circle_puzzle()
    pts = np.vstack(p["edges"])
    assert float(np.hypot(pts[:, 0] - R, pts[:, 1] - R).max()) <= R + 0.01
    areas = [area(q) for q in p["pieces"]]
    assert min(areas) >= 0.15 * full_piece(4, 4), "a sliver fell out of the puzzle"
    assert sum(areas) == pytest.approx(np.pi * R * R, rel=5e-3)
    assert all(simple(q) for q in p["pieces"])
    border = np.asarray(p["border"], dtype=float)
    assert area(border) == pytest.approx(np.pi * R * R, rel=1e-3), \
        "the border is the outline of the shape"
    assert np.hypot(border[:, 0] - R, border[:, 1] - R).max() <= R + 0.01


def test_a_small_piece_at_the_outline_goes_into_its_neighbour():
    p = circle_puzzle(6, 6)
    areas = [area(q) for q in p["pieces"]]
    assert len(p["pieces"]) < 36, "the corner pieces were not merged"
    assert min(areas) >= 0.15 * full_piece(6, 6)
    assert sum(areas) == pytest.approx(np.pi * R * R, rel=5e-3)


def test_a_selection_with_a_hole_is_cut_around_the_hole():
    """A ring: the pieces fill the ring and no line runs through the hole."""
    t = np.linspace(0.0, 2.0 * np.pi, 121)[:-1]
    hole = np.column_stack([R + 30.0 * np.cos(t), R + 30.0 * np.sin(t)])
    p = jigsaw.clip(made(rows=4, cols=5), [VPath(CIRCLE, True, "Cut"),
                                           VPath(hole, True, "Cut")])
    ring = np.pi * (R * R - 30.0 * 30.0)
    assert len(p["pieces"]) >= 10
    assert sum(area(q) for q in p["pieces"]) == pytest.approx(ring, rel=5e-3)
    assert min(area(q) for q in p["pieces"]) >= 0.15 * ring / 20.0
    q = np.vstack([np.asarray(e, dtype=float) for e in p["edges"]])
    d = np.hypot(q[:, 0] - R, q[:, 1] - R)
    assert float(d.min()) > 29.9, "a line runs through the hole"


def test_the_puzzle_over_a_shape_needs_a_closed_selection():
    with pytest.raises(ValueError, match="closed contours"):
        jigsaw.clip(made(), [])
    with pytest.raises(ValueError, match="closed contours"):
        jigsaw.clip(made(), [VPath(CIRCLE, False, "Cut")])       # an open selection
    with pytest.raises(ValueError, match="closed contours"):
        jigsaw.clip(made(), [VPath(CIRCLE[:2], True, "Cut")])    # not a shape yet


def test_a_shape_too_small_for_the_pieces_is_refused():
    with pytest.raises(ValueError, match="at least"):
        jigsaw.clip(made(rows=4, cols=4), [CIRCLE * 0.02])


# ------------------------------------------------------------------ what is refused

def test_too_many_rows_or_columns_or_pieces_that_are_too_small():
    with pytest.raises(ValueError, match="rows and columns"):
        jigsaw.puzzle(W, H, 1, COLS)
    with pytest.raises(ValueError, match="rows and columns"):
        jigsaw.puzzle(W, H, ROWS, 0)
    with pytest.raises(ValueError, match="rows and columns"):
        jigsaw.puzzle(W, H, jigsaw.MAX_LINES + 1, COLS)
    with pytest.raises(ValueError, match="smaller than"):
        jigsaw.puzzle(W, H, ROWS, 60)                  # 4.95 mm wide pieces
    with pytest.raises(ValueError, match="smaller than"):
        jigsaw.puzzle(40.0, H, ROWS, COLS)
    with pytest.raises(ValueError, match="width and a height"):
        jigsaw.puzzle(0.0, H, ROWS, COLS)


def test_the_kerf_is_not_offset():
    a, b = made(kerf=0.0), made(kerf=0.4)
    for q, r in zip(a["edges"], b["edges"]):
        assert np.allclose(q, r), "the kerf must leave the cut lines as they are"


# ------------------------------------------------------------------ in the window

def test_the_jigsaw_puzzle_follows_the_fit_test_in_the_laser_menu(win):
    labels = menu_labels(win, "Laser and Mill")
    assert labels.index("Jigsaw Puzzle") == labels.index("Fit Test") + 1


def test_the_command_adds_the_lines_in_one_undo_step(win):
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    added = win.make_jigsaw_sheet(OPTIONS)
    assert added and len(added) == INNER + 1
    assert len(win.doc.undo_stack) == steps + 1, "the puzzle is not one undo step"
    assert len(win.doc.sheet.paths) == len(before) + len(added)
    cut = win.doc.sheet.default_layer("cut")
    assert all(p.layer == cut for p in added), "the lines are on the cut layer"
    assert sum(1 for p in added if p.closed) == 1, "only the border is closed"
    assert all(p in win.sheet_view.selected_paths() for p in added)
    assert "24 pieces" in win.hint.text()
    win.doc.undo()
    assert win.doc.sheet.paths == before


def test_the_puzzle_takes_the_free_place_next_to_the_drawing(win):
    sheet = win.doc.sheet
    sheet.add_path([[0.0, 0.0], [40.0, 0.0], [40.0, 30.0], [0.0, 30.0]], closed=True,
                   layer=sheet.default_layer("cut"))
    added = win.make_jigsaw_sheet(OPTIONS)
    pts = np.vstack([np.asarray(p.pts, dtype=float) for p in added])
    assert float(pts[:, 0].min()) == pytest.approx(40.0 + sheet.sheet_gap)
    assert float(pts[:, 1].min()) == pytest.approx(0.0)


def test_over_a_shape_the_shape_stays_and_only_the_lines_come(win):
    circle = contour(win, CIRCLE)
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    added = win.make_jigsaw_sheet({**OPTIONS, "over": "shape"})
    assert added and len(win.doc.undo_stack) == steps + 1
    assert win.doc.sheet.paths[:len(before)] == before, "the shape is untouched"
    assert circle in win.doc.sheet.paths and circle.closed
    assert all(not p.closed for p in added), "over a shape there is no new border"
    pts = np.vstack([np.asarray(p.pts, dtype=float) for p in added])
    assert float(np.hypot(pts[:, 0] - R, pts[:, 1] - R).max()) <= R + 0.01
    assert np.allclose(np.asarray(circle.pts), CIRCLE)


def test_a_selection_that_is_not_a_shape_is_a_clear_text(win):
    sheet = win.doc.sheet
    layer = sheet.default_layer("cut") or "Cut"
    win.set_mode("2d")
    open_line = sheet.add_path([[0.0, 0.0], [20.0, 0.0], [20.0, 20.0]], closed=False, layer=layer)
    win.sheet_view.clear_selection()
    win.sheet_view.add_to_selection([open_line])
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    assert win.make_jigsaw_sheet({**OPTIONS, "over": "shape"}) is None
    assert len(win.doc.undo_stack) == steps
    assert win.doc.sheet.paths == before
    assert "closed shapes" in win.hint.text()


def test_the_dialog_starts_at_the_last_values_and_remembers_the_new_ones(win, monkeypatch):
    seen = {}

    def fill(dlg):
        seen["title"] = dlg.windowTitle()
        seen["start"] = (dlg.width.value(), dlg.height.value(), dlg.rows.value(),
                         dlg.cols.value(), round(dlg.jitter.value(), 2), dlg.seed.value(),
                         dlg.knob.currentData(), [dlg.over.itemData(i) for i in
                                                  range(dlg.over.count())])
        dlg.width.setValue(200.0)
        dlg.rows.setValue(5)
        dlg.cols.setValue(3)
        dlg.knob.setCurrentIndex(2)
        dlg.jitter.setValue(0.25)
        dlg.seed.setValue(11)
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.settings.jigsaw_width, win.settings.jigsaw_height = 200.0, 150.0
    win.settings.jigsaw_rows, win.settings.jigsaw_cols = 5, 3
    win.settings.jigsaw_knob, win.settings.jigsaw_jitter = 0.26, 0.25
    win.settings.jigsaw_seed = 11
    win.jigsaw_dialog()
    assert seen["title"] == "Jigsaw Puzzle"
    assert seen["start"] == (pytest.approx(200.0), pytest.approx(150.0), 5, 3, 0.25, 11, 0.26,
                             ["rect"])
    assert (win.settings.jigsaw_width, win.settings.jigsaw_rows) == (200.0, 5)
    assert (win.settings.jigsaw_cols, win.settings.jigsaw_seed) == (3, 11)
    assert win.settings.jigsaw_knob == pytest.approx(0.26)
    s = app_module.Settings()
    assert (s.jigsaw_height, s.jigsaw_jitter, s.jigsaw_over) == (150.0, 0.25, "rect")


def test_the_dialog_offers_a_shape_only_when_one_is_selected(win):
    plain = JigsawDialog(win)
    assert [plain.over.itemData(i) for i in range(plain.over.count())] == ["rect"]
    assert plain.width.isEnabled(), "over a rectangle the size is set here"
    with_shape = JigsawDialog(win, [VPath(CIRCLE, True, "Cut")])
    assert [with_shape.over.itemData(i) for i in range(with_shape.over.count())] == \
        ["shape", "rect"]
    assert not with_shape.width.isEnabled(), "over a shape the size comes from the shape"
    assert with_shape.note.text().endswith("mm per piece")
    with_shape.new_seed.click()
    assert 1 <= with_shape.seed.value() <= 999999


def test_new_pattern_picks_another_seed(win, monkeypatch):
    monkeypatch.setattr(sheet_dialogs.random, "randint", lambda _a, _b: 4242)
    dlg = JigsawDialog(win)
    dlg.seed.setValue(7)
    dlg.new_seed.click()
    assert dlg.seed.value() == 4242


def test_a_puzzle_that_cannot_be_made_says_why(win):
    dlg = JigsawDialog(win)
    dlg.cols.setValue(60)                    # 4.95 mm pieces on A4
    assert dlg.preview.lines == []
    assert "smaller than" in dlg.note.text()


def test_the_preview_draws_the_puzzle_and_the_words_when_there_is_none(win):
    """The preview paints; a paint that raises would show up here and not on the screen."""
    dlg = JigsawDialog(win)
    dlg.show()
    QCoreApplication.processEvents()
    assert ink(dlg.preview) > 500, "the preview drew no lines"
    with_lines = ink(dlg.preview)
    over = JigsawDialog(win, [VPath(CIRCLE, True, "Cut")])
    over.show()
    QCoreApplication.processEvents()
    assert ink(over.preview) > 500, "the preview over a shape drew no lines"
    dlg.cols.setValue(60)
    QCoreApplication.processEvents()
    assert ink(dlg.preview) < with_lines, "the words for no cut lines are not drawn"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))