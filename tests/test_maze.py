"""Mazes: a maze on a grid or on a disc, for the laser and the mill.

`volura.maze` walks a perfect maze - every cell reachable from every other, one way out of
every dead end - with an iterative recursive backtracker, on a rectangular grid or on a disc
whose rings keep the cell width roughly constant. `grid_lines` and `theta_lines` hand back
the wall centre lines with the entrance and the exit open, and `maze_job` turns them into the
job for the machine: the lines engraved as they are, or the walls cut as material of a width
with the corridors open between them and the frame that holds the walls together as the maze
comes out of the sheet.

These tests (Qt offscreen) measure the mazes and the way out of them, the slivers that stay
in the sheet, the refusals (a cell too fine, a frame too wide, a size out of range) and the
place in the interface (the Laser and Mill menu next to the kumiko pattern, the dialog that
remembers its settings, the layers in one undo step).

Run with:  python -m pytest tests/test_maze.py
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtGui import QImage  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QDialogButtonBox, QMenu  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import maze  # noqa: E402
from volura.vector2d import polygon_area  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

W, H, COLS, ROWS = 200.0, 150.0, 20, 15
D, RINGS = 200.0, 10
WALL, FRAME = 1.5, 3.0
OPTIONS = {"kind": "grid", "w": W, "h": H, "d": D, "cols": COLS, "rows": ROWS,
           "rings": RINGS, "sectors": 6, "wall": WALL, "frame": FRAME, "seed": 1,
           "braid": 0.0, "mode": "cut", "solution": True}


def job(**over):
    """A job from the options of `OPTIONS`, with `over` on top."""
    o = dict(OPTIONS)
    o.update(over)
    size = (o["w"], o["h"]) if o["kind"] == "grid" else (o["d"],)
    cells = (o["cols"], o["rows"]) if o["kind"] == "grid" else (o["rings"],)
    return maze.maze_job(o["kind"], size, cells, seed=o["seed"], braid=o["braid"],
                         mode=o["mode"], wall=o["wall"], frame=o["frame"],
                         sectors=o["sectors"], solution=o["solution"])


def dead_ends(mz):
    """The cells of `mz` with exactly one open edge: its dead ends."""
    near = (lambda c: maze._neighbours(c, mz["cols"], mz["rows"])) if "cols" in mz \
        else (lambda c: maze._tnighbours(c, mz["counts"]))
    return sum(1 for c in _cells(mz)
               if sum(1 for _, e in near(c) if e not in mz["walls"]) == 1)


def _cells(mz):
    if "cols" in mz:
        return [(x, y) for x in range(mz["cols"]) for y in range(mz["rows"])]
    return [(k, i) for k in range(mz["rings"]) for i in range(mz["counts"][k])]


def inside(loop, p):
    """Whether the point p lies inside the closed loop: a ray to the right over its edges."""
    x, y = float(p[0]), float(p[1])
    hit = False
    n = len(loop)
    for i in range(n):
        x0, y0 = float(loop[i][0]), float(loop[i][1])
        x1, y1 = float(loop[(i + 1) % n][0]), float(loop[(i + 1) % n][1])
        if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
            hit = not hit
    return hit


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
    w.settings.maze_kind = "grid"
    w.settings.maze_w = W
    w.settings.maze_h = H
    w.settings.maze_d = D
    w.settings.maze_cols = COLS
    w.settings.maze_rows = ROWS
    w.settings.maze_rings = RINGS
    w.settings.maze_sectors = 6
    w.settings.maze_wall = WALL
    w.settings.maze_frame = FRAME
    w.settings.maze_seed = 1
    w.settings.maze_braid = 0.0
    w.settings.maze_engrave = False
    w.settings.maze_solution = True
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


# ------------------------------------------------------------------ the mazes

def test_the_same_seed_gives_the_same_maze():
    a, b = maze.grid_maze(COLS, ROWS, 7), maze.grid_maze(COLS, ROWS, 7)
    c = maze.grid_maze(COLS, ROWS, 8)
    assert a["walls"] == b["walls"], "the same seed is the same maze"
    assert a["walls"] != c["walls"], "another seed is another maze"
    assert maze.theta_maze(RINGS, 6, 7)["walls"] == maze.theta_maze(RINGS, 6, 7)["walls"]


def test_a_maze_is_perfect_every_cell_reachable_from_every_other():
    for kind in maze.KINDS:
        mz = maze.grid_maze(COLS, ROWS, 3) if kind == "grid" else maze.theta_maze(RINGS, 6, 3)
        cells = _cells(mz)
        near = (lambda c: maze._neighbours(c, mz["cols"], mz["rows"])) if kind == "grid" \
            else (lambda c: maze._tnighbours(c, mz["counts"]))
        open_edges = sum(1 for c in cells for _, e in near(c) if e not in mz["walls"])
        assert open_edges == 2 * (len(cells) - 1), "the open edges are a tree over the cells"
        assert len(maze.solve(mz)) > 1, "and it has a way from the entrance to the exit"


def test_the_way_out_is_a_walk_over_open_edges():
    for kind in maze.KINDS:
        mz = maze.grid_maze(COLS, ROWS, 5) if kind == "grid" else maze.theta_maze(RINGS, 6, 5)
        near = (lambda c: maze._neighbours(c, mz["cols"], mz["rows"])) if kind == "grid" \
            else (lambda c: maze._tnighbours(c, mz["counts"]))
        path = maze.solve(mz)
        assert path[0] == tuple(mz["entrance"]) and path[-1] == tuple(mz["exit"])
        assert len(set(path)) == len(path), "the way out walks every cell once"
        for a, b in zip(path, path[1:]):
            assert any(n == b and e not in mz["walls"] for n, e in near(a)), \
                "a step of the way out crosses a wall"


def test_a_maze_that_is_walled_off_has_no_way_out():
    walled = {"cols": 2, "rows": 2, "entrance": (0, 0), "exit": (1, 1),
              "walls": {("h", 0, 0), ("h", 1, 0), ("v", 0, 0), ("v", 1, 0)}}
    assert maze.solve(walled) == []


def test_braiding_knocks_the_dead_ends_open():
    plain, loose = maze.grid_maze(COLS, ROWS, 11), maze.grid_maze(COLS, ROWS, 11, braid=1.0)
    assert dead_ends(plain) > 10, "a perfect maze has dead ends"
    assert dead_ends(loose) == 0, "and braiding it opens all of them"
    assert len(plain["walls"]) > len(loose["walls"])
    disc = maze.theta_maze(RINGS, 6, 11, braid=1.0)
    assert dead_ends(disc) == 0


def test_the_frame_of_a_grid_maze_is_open_at_the_entrance_and_the_exit():
    mz = maze.grid_maze(COLS, ROWS, 1)
    lines = maze.grid_lines(mz, 10.0)
    bottom = [s for s in lines if abs(s[0][1]) < 1e-9 and abs(s[1][1]) < 1e-9]
    top = [s for s in lines if abs(s[0][1] - H) < 1e-9 and abs(s[1][1] - H) < 1e-9]
    assert bottom and top
    lo = min(max(float(s[0][0]), float(s[1][0])) for s in bottom)
    hi = max(min(float(s[0][0]), float(s[1][0])) for s in bottom)
    assert hi - lo == pytest.approx(10.0), "the gap in the bottom is one cell wide"
    assert (lo + hi) / 2.0 == pytest.approx((mz["entrance"][0] + 0.5) * 10.0)


def test_the_walls_that_touch_are_one_line():
    lines = maze.grid_lines(maze.grid_maze(COLS, ROWS, 1), 10.0)
    runs = {}
    for seg in lines:
        a, b = np.asarray(seg[0], dtype=float), np.asarray(seg[1], dtype=float)
        if abs(a[0] - b[0]) < 1e-6:
            key, lo, hi = ("v", round(float(a[0]), 6)), min(a[1], b[1]), max(a[1], b[1])
        else:
            key, lo, hi = ("h", round(float(a[1]), 6)), min(a[0], b[0]), max(a[0], b[0])
        runs.setdefault(key, []).append((lo, hi))
    checked = 0
    for spans in runs.values():
        spans.sort()
        for (l0, h0), (l1, h1) in zip(spans, spans[1:]):
            assert l1 > h0 + 1e-6, "two walls of one line still touch"
            checked += 1
    assert checked > 20, "there are lines to check"
    assert len(lines) < len(maze.grid_maze(COLS, ROWS, 1)["walls"]), \
        "and fewer lines than walls"


def test_the_rings_of_a_disc_maze_keep_the_cell_width():
    counts = maze._ring_counts(40, 6)
    assert counts[0] == 6
    for k in range(1, len(counts)):
        assert counts[k] in (counts[k - 1], 2 * counts[k - 1])
        if counts[k] == 2 * counts[k - 1]:
            assert np.pi * (k + 0.5) > counts[k - 1], "a ring doubles when it is too wide"
        else:
            assert np.pi * (k + 0.5) <= counts[k - 1]


def test_the_lines_of_a_disc_maze_stay_in_the_disc():
    ring_w = D / (2.0 * RINGS + 1.0)
    lines = maze.theta_lines(maze.theta_maze(RINGS, 6, 1), ring_w)
    r = 0.5 * D
    for poly in lines:
        pts = np.asarray(poly, dtype=float)
        assert np.hypot(pts[:, 0], pts[:, 1]).max() <= r + 1e-6, "a wall hangs outside the maze"


# ------------------------------------------------------------------ the job

def test_a_cut_grid_maze_spans_its_size_from_the_origin():
    made = job()
    assert made["engrave"] == [] and made["openings"] == len(made["cut"]) - 1
    pts = np.vstack(made["cut"])
    assert pts[:, 0].min() == pytest.approx(0.0) and pts[:, 1].min() == pytest.approx(0.0)
    assert pts[:, 0].max() == pytest.approx(W) and pts[:, 1].max() == pytest.approx(H)
    for loop in made["cut"]:
        assert polygon_area(loop) > 0, "the loops run counter clockwise"


def test_a_cut_disc_maze_spans_its_diameter_from_the_origin():
    for seed in (1, 4):
        made = job(kind="theta", seed=seed)
        pts = np.vstack(made["cut"])
        assert pts[:, 0].min() >= -1e-6 and pts[:, 1].min() >= -1e-6
        assert pts[:, 0].max() - pts[:, 0].min() == pytest.approx(D, abs=0.2)
        assert pts[:, 1].max() - pts[:, 1].min() == pytest.approx(D, abs=0.2)


def test_no_opening_is_a_sliver():
    for kind in maze.KINDS:
        made = job(kind=kind, mode="cut")
        for loop in made["cut"][1:]:
            assert abs(polygon_area(loop)) >= maze.MIN_OPENING, "a sliver is cut"


def test_the_way_out_walks_through_the_openings():
    for kind in maze.KINDS:
        made = job(kind=kind, mode="cut")
        assert made["solution"], "the job has a way out"
        way = made["solution"][0]
        assert len(way) > 2, "and it is more than a point"
        # the line between the steps too: a chord across a curved wall is no way out
        mids = [0.5 * (a + b) for a, b in zip(way[:-1], way[1:])]
        for p in list(way[1:-1]) + mids[1:-1]:
            assert any(inside(loop, p) for loop in made["cut"][1:]), \
                "the way out runs through a wall"


def test_engraving_leaves_the_maze_in_one_piece():
    for kind in maze.KINDS:
        made = job(kind=kind, mode="engrave")
        assert made["cut"] == [] and made["openings"] == 0
        assert made["engrave"] and made["solution"]
        for line in made["engrave"]:
            pts = np.asarray(line, dtype=float)
            assert pts[:, 0].min() >= -1e-6 and pts[:, 1].min() >= -1e-6
            assert pts[:, 0].max() <= (W if kind == "grid" else D) + 1e-6
            assert pts[:, 1].max() <= (H if kind == "grid" else D) + 1e-6


def _pieces(made):
    """The pieces of sheet a cut maze falls into (specks under 0.01 mm^2 left out)."""
    import manifold3d as mf
    out = mf.CrossSection([np.ascontiguousarray(made["cut"][0], dtype=float)])
    holes = mf.CrossSection([np.ascontiguousarray(q, dtype=float) for q in made["cut"][1:]],
                            mf.FillRule.NonZero)
    return [p for p in (out - holes).decompose() if p.area() > 0.01]


@pytest.mark.parametrize("kind", maze.KINDS)
@pytest.mark.parametrize("braid", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("frame", [0.0, 3.0])
def test_a_cut_maze_comes_out_of_the_sheet_in_one_piece(kind, braid, frame):
    """The corridor from the entrance to the exit must not cut the sheet in two: only the
    entrance goes through the frame."""
    for seed in (1, 2, 3):
        made = job(kind=kind, braid=braid, frame=frame, seed=seed)
        assert len(_pieces(made)) == 1, "the maze falls apart"


def test_the_corridors_along_the_frame_are_as_wide_as_the_others():
    made = job(frame=FRAME)
    pts = np.vstack(made["cut"][1:])
    assert pts[:, 0].min() == pytest.approx(FRAME + 0.5 * WALL, abs=1e-6)
    assert pts[:, 1].min() == pytest.approx(FRAME, abs=1e-6), "the entrance reaches the frame"
    assert pts[:, 0].max() == pytest.approx(W - FRAME - 0.5 * WALL, abs=1e-6)


def test_a_frame_of_nothing_still_hangs_the_walls_together():
    made = job(mode="cut", frame=0.0)
    assert made["openings"] >= 1
    assert made["cut"][0][:, 0].min() == pytest.approx(0.0)
    assert made["cut"][0][:, 0].max() == pytest.approx(W)


def test_a_maze_of_two_cells_is_a_maze():
    made = job(cols=2, rows=2, mode="cut")
    assert made["openings"] >= 1 and made["solution"]


# ------------------------------------------------------------------ what is refused

def test_a_cell_too_fine_a_frame_too_wide_or_a_size_out_of_range_is_refused():
    with pytest.raises(ValueError, match="cell"):
        maze.maze_job("grid", (W, H), (COLS, ROWS), mode="cut", wall=8.0)
    with pytest.raises(ValueError, match="frame"):
        maze.maze_job("grid", (W, H), (COLS, ROWS), mode="cut", frame=40.0)
    with pytest.raises(ValueError, match="cell"):
        # a frame that leaves cells too fine for the walls
        maze.maze_job("grid", (W, H), (COLS, ROWS), mode="cut", frame=35.0, wall=3.0)
    with pytest.raises(ValueError, match="frame"):
        maze.maze_job("grid", (W, H), (COLS, ROWS), mode="cut", frame=-1.0)
    with pytest.raises(ValueError, match="cells on a side"):
        maze.maze_job("grid", (W, H), (maze.CELLS_MAX + 1, ROWS))
    with pytest.raises(ValueError, match="rings"):
        maze.maze_job("theta", (D,), (maze.RINGS_MAX + 1,))
    with pytest.raises(ValueError, match="cells"):
        maze.maze_job("theta", (D,), (RINGS,), sectors=maze.SECTORS_MAX + 1)
    with pytest.raises(ValueError, match="shape"):
        maze.maze_job("round", (W, H), (COLS, ROWS))
    with pytest.raises(ValueError, match="working"):
        maze.maze_job("grid", (W, H), (COLS, ROWS), mode="burn")
    maze.maze_job("grid", (W, H), (maze.CELLS_MAX, maze.CELLS_MAX), mode="engrave")
    maze.maze_job("theta", (D,), (maze.RINGS_MAX,), mode="engrave")


def test_the_frame_is_only_checked_when_the_walls_are_cut():
    maze.maze_job("grid", (W, H), (COLS, ROWS), mode="engrave", frame=50.0)


# ------------------------------------------------------------------ in the window

def test_the_maze_follows_the_kumiko_pattern_in_the_laser_menu(win):
    labels = menu_labels(win, "Laser and Mill")
    # the celtic knot stands between the kumiko pattern and the maze
    assert labels.index("Celtic Knot") == labels.index("Kumiko Pattern") + 1
    assert labels.index("Maze") == labels.index("Celtic Knot") + 1


def test_the_command_puts_the_maze_on_the_layers_in_one_undo_step(win):
    made = job()
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    added = win.make_maze(OPTIONS)
    assert added and len(added) == len(made["cut"]) + len(made["solution"])
    assert len(win.doc.undo_stack) == steps + 1, "the maze is not one undo step"
    cut = win.doc.sheet.default_layer("cut")
    assert all(p.layer == cut and p.closed and p.filled
               for p in added[:len(made["cut"])])
    assert all(p in win.sheet_view.selected_paths() for p in added)
    assert f"{made['openings']} opening" in win.hint.text()
    win.doc.undo()
    assert win.doc.sheet.paths == before


def test_the_way_out_goes_on_a_layer_of_its_own(win):
    win.make_maze(OPTIONS)
    sheet = win.doc.sheet
    layer = app_module.tr("Maze solution")
    assert layer in sheet.layers, "there is no layer for the way out"
    assert sheet.layers[layer].op == "engrave"
    assert sheet.layers[layer].color == "#00b000"
    ways = [p for p in sheet.paths if p.layer == layer]
    assert len(ways) == 1 and not ways[0].closed
    win.make_maze({**OPTIONS, "solution": False})
    assert len([p for p in sheet.paths if p.layer == layer]) == 1, "and none when it is left out"


def test_engraving_puts_the_lines_on_the_engrave_layer(win):
    made = job(mode="engrave")
    added = win.make_maze({**OPTIONS, "mode": "engrave", "solution": False})
    assert added and len(added) == len(made["engrave"])
    engrave = win.doc.sheet.default_layer("engrave")
    assert all(p.layer == engrave and not p.closed and not p.filled for p in added)
    assert "engraved" in win.hint.text()


def test_an_accepted_dialog_puts_the_maze_on_the_worksheet(win, monkeypatch):
    def fill(dlg):
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    made = job()
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    added = win.maze_dialog()
    assert added and len(added) == len(made["cut"]) + len(made["solution"])
    assert len(win.doc.undo_stack) == steps + 1
    win.doc.undo()
    assert win.doc.sheet.paths == before


def test_the_dialog_starts_at_the_last_values_and_remembers_the_new_ones(win, monkeypatch):
    seen = []

    def fill(dlg):
        seen.append((dlg.shape.currentData(), dlg.width.value(), dlg.diameter.value(),
                     dlg.cols.value(), dlg.rings.value(), dlg.frame.value(),
                     dlg.options()["mode"], dlg.options()["kind"]))
        if len(seen) == 1:
            dlg.shape.setCurrentIndex(1)                    # circular
            dlg.diameter.setValue(240.0)
            dlg.rings.setValue(12)
            dlg.engrave.setChecked(True)
            return QDialog.Accepted
        return QDialog.Rejected

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.maze_dialog()
    assert seen[0] == ("grid", pytest.approx(W), pytest.approx(D), COLS, RINGS,
                       pytest.approx(FRAME), "cut", "grid")
    assert (win.settings.maze_kind, win.settings.maze_d, win.settings.maze_rings,
            win.settings.maze_engrave) == ("theta", 240.0, 12, True)
    s = app_module.Settings()
    assert (s.maze_kind, s.maze_d, s.maze_rings, s.maze_engrave) == ("theta", 240.0, 12, True)
    win.maze_dialog()
    assert seen[1] == ("theta", pytest.approx(W), pytest.approx(240.0), COLS, 12,
                       pytest.approx(FRAME), "engrave", "theta"), \
        "the next dialog starts where the last one left off"


def test_the_dialog_says_what_it_cuts_and_when_it_cannot(win):
    from volura.sheet_dialogs import MazeDialog
    dlg = MazeDialog(win)
    grid, disc = job(), job(kind="theta")
    assert dlg.info.text().endswith(f"{W:g} x {H:g} mm")
    assert dlg.info.text().startswith(f"{grid['openings']} opening")
    dlg.shape.setCurrentIndex(1)
    QCoreApplication.processEvents()
    assert dlg.info.text().endswith(f"{D:g} x {D:g} mm"), "a disc maze says its diameter"
    assert dlg.info.text().startswith(f"{disc['openings']} opening")
    dlg.engrave.setChecked(True)
    QCoreApplication.processEvents()
    assert dlg.info.text().endswith(f"{D:g} x {D:g} mm")
    assert "engrave" in dlg.info.text(), "an engraved maze has nothing to cut"
    dlg.shape.setCurrentIndex(0)
    dlg.cut.setChecked(True)
    dlg.frame.setValue(50.0)
    QCoreApplication.processEvents()
    assert "frame" in dlg.info.text(), "and says so when there is no room for the frame"
    assert not dlg.bb.button(QDialogButtonBox.Ok).isEnabled()
    dlg.close()


def test_the_preview_draws_the_maze(win):
    from volura.sheet_dialogs import MazeDialog
    dlg = MazeDialog(win)
    QCoreApplication.processEvents()
    assert ink(dlg.preview) > 100, "the preview drew nothing"
    dlg.shape.setCurrentIndex(1)
    QCoreApplication.processEvents()
    assert ink(dlg.preview) > 100, "the circular maze drew nothing either"
    dlg.engrave.setChecked(True)
    QCoreApplication.processEvents()
    assert ink(dlg.preview) > 100, "the engraved maze drew nothing either"
    dlg.close()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))