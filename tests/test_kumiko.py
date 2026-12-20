"""Kumiko patterns: Japanese lattice panels for the laser.

`volura.kumiko` draws the patterns as data: the centre lines of the laths of asanoha
(hemp leaf), goma (sesame) and kikko (tortoise shell) on the triangle grid, and the panel
they make - the frame and the laths as material, the openings between them as the cut -
or the same lines engraved when the panel is to stay in one piece. The window puts the cut
loops on the cut layer and the lines on the engrave layer in one undo step.

These tests (Qt offscreen) measure the lines of the patterns, the openings of the panel and
the slivers that stay, the refusals (a cell too fine, a lath too wide, a panel too small)
and the place in the interface (the Laser and Mill menu next to the clock face, the dialog
that remembers its settings, the layers in one undo step).

Run with:  python -m pytest tests/test_kumiko.py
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
from volura import kumiko  # noqa: E402
from volura.vector2d import polygon_area  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

W, H, CELL = 120.0, 90.0, 18.0
FRAME, LATH = 8.0, 2.0
OPTIONS = {"kind": "asanoha", "w": W, "h": H, "cell": CELL, "lath": LATH, "frame": FRAME,
           "mode": "cut"}


def panel(**over):
    """A panel from the options of `OPTIONS`, with `over` on top."""
    o = dict(OPTIONS)
    o.update(over)
    return kumiko.pattern(o["kind"], o["w"], o["h"], o["cell"], lath=o["lath"],
                          frame=o["frame"], mode=o["mode"])


def key(seg):
    """The two ends of a segment as one key, the same for the segment and for its turn."""
    a, b = tuple(np.round(np.asarray(seg[0], dtype=float), 6)), \
        tuple(np.round(np.asarray(seg[1], dtype=float), 6))
    return (a, b) if a <= b else (b, a)


def direction(seg):
    """The angle of a segment in degrees, taken modulo 180: a line has no arrow."""
    d = np.asarray(seg[1], dtype=float) - np.asarray(seg[0], dtype=float)
    return float(np.degrees(np.arctan2(d[1], d[0]))) % 180.0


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
    w.settings.kumiko_kind = "asanoha"
    w.settings.kumiko_w = W
    w.settings.kumiko_h = H
    w.settings.kumiko_cell = CELL
    w.settings.kumiko_lath = LATH
    w.settings.kumiko_frame = FRAME
    w.settings.kumiko_engrave = False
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


# ------------------------------------------------------------------ the lines

def test_the_grid_lies_in_the_panel_and_runs_in_three_directions():
    seg = kumiko.grid_lines(W, H, CELL)
    assert seg
    for s in seg:
        assert s[:, 0].min() >= -1e-9 and s[:, 0].max() <= W + 1e-9, "past the sides"
        assert s[:, 1].min() >= -1e-9 and s[:, 1].max() <= H + 1e-9, "past the top and bottom"
    angles = {round(direction(s)) for s in seg}
    assert angles == {0, 60, 120}, "the three families of the triangle grid"
    assert len({key(s) for s in seg}) == len(seg), "no line twice"


def test_the_grid_is_the_height_of_a_triangle_between_its_lines():
    row = CELL * 3 ** 0.5 / 2.0
    seg = kumiko.grid_lines(W, H, CELL)
    flat = sorted(float(s[0][1]) for s in seg if round(direction(s)) == 0)
    assert flat and all(abs(b - a - row) < 1e-6 for a, b in zip(flat, flat[1:]))


def test_asanoha_puts_a_star_in_every_triangle():
    grid = {key(s) for s in kumiko.grid_lines(W, H, CELL)}
    seg = kumiko.asanoha(W, H, CELL)
    assert len(seg) > len(grid), "the stars are more than the grid"
    middle = kumiko._triangles(W, H, CELL).mean(axis=1)
    added = [s for s in seg if key(s) not in grid]
    assert len(added) == len(seg) - len(grid)
    for s in added[:20]:
        near = [float(np.min(np.abs(middle - np.asarray(e, dtype=float)).max(axis=1)))
                for e in s]
        assert min(near) < 1e-6, "a line of the star does not end in the middle of a triangle"
    assert len({key(s) for s in seg}) == len(seg), "no line twice"


def test_goma_leaves_a_small_triangle_in_every_triangle():
    grid = {key(s) for s in kumiko.grid_lines(W, H, CELL)}
    seg = kumiko.goma(W, H, CELL)
    assert len(seg) > len(grid)
    assert len({key(s) for s in seg}) == len(seg), "no line twice"
    tri = kumiko._triangles(W, H, CELL)
    # a third of the way along a side: the lines meet it and the middle stays open
    one = tri[0]
    ends = {tuple(np.round(np.asarray(one[(i + 1) % 3], dtype=float)
                           + (np.asarray(one[(i + 2) % 3], dtype=float)
                              - np.asarray(one[(i + 1) % 3], dtype=float)) / 3.0, 6))
            for i in range(3)}
    seen = {tuple(np.round(np.asarray(s[1], dtype=float), 6)) for s in seg if key(s) not in grid}
    seen |= {tuple(np.round(np.asarray(s[0], dtype=float), 6)) for s in seg if key(s) not in grid}
    assert ends & seen, "no line of the sesame runs to a third of a side"


def test_the_hexagons_have_their_side_and_only_sixty_degree_angles():
    seg = kumiko.kikko(W, H, CELL)
    assert seg
    for s in seg:
        d = np.asarray(s[1], dtype=float) - np.asarray(s[0], dtype=float)
        long = float(np.linalg.norm(d))
        assert long <= CELL + 1e-6, "an edge longer than a side of a hexagon"
        whole = (s[:, 0].min() > 1e-9 and s[:, 0].max() < W - 1e-9
                 and s[:, 1].min() > 1e-9 and s[:, 1].max() < H - 1e-9)
        if whole:
            assert long == pytest.approx(CELL, abs=1e-6), "an edge clipped short inside"
        turn = direction(s) % 60.0
        assert min(turn, 60.0 - turn) < 1e-6, "an edge that does not run at sixty degrees"
    assert len({key(s) for s in seg}) == len(seg), "no edge twice"


def test_every_pattern_of_the_dispatch_works():
    for kind in kumiko.KINDS:
        made = kumiko.pattern(kind, W, H, CELL, lath=LATH, frame=FRAME)
        assert made["size"] == (W, H)
        assert made["cut"] and made["openings"] == len(made["cut"]) - 1
    with pytest.raises(ValueError):
        kumiko.pattern("sand", W, H, CELL)


# ------------------------------------------------------------------ the panel

def test_the_outer_rectangle_is_cut_and_the_openings_lie_inside_the_frame():
    made = panel()
    assert made["engrave"] == []
    assert np.allclose(made["cut"][0], [[0.0, 0.0], [W, 0.0], [W, H], [0.0, H]])
    openings = made["cut"][1:]
    assert openings and made["openings"] == len(openings)
    for loop in openings:
        assert loop[:, 0].min() >= FRAME - 1e-9 and loop[:, 0].max() <= W - FRAME + 1e-9
        assert loop[:, 1].min() >= FRAME - 1e-9 and loop[:, 1].max() <= H - FRAME + 1e-9
        assert abs(polygon_area(loop)) >= kumiko.MIN_OPENING, "a sliver is cut"
        assert polygon_area(loop) > 0, "the loops run counter clockwise"


def test_no_opening_covers_a_lath():
    made = panel()
    openings = made["cut"][1:]
    checked = 0
    for s in kumiko.asanoha(W, H, CELL):
        p = 0.5 * (np.asarray(s[0], dtype=float) + np.asarray(s[1], dtype=float))
        if not (FRAME < p[0] < W - FRAME and FRAME < p[1] < H - FRAME):
            continue
        checked += 1
        assert not any(inside(loop, p) for loop in openings), "the middle of a lath is a hole"
    assert checked > 20, "there are laths to check"


def test_a_sliver_of_less_than_a_square_millimetre_stays_in_the_sheet():
    def ring(side):
        p = np.array([[50.0, 50.0], [50.0 + side, 50.0],
                      [50.0 + side / 2.0, 50.0 + side * 3 ** 0.5 / 2.0]])
        return np.stack([p, np.roll(p, -1, axis=0)], axis=1)

    small = kumiko.panel(ring(3.0), 100.0, 100.0, lath=1.0, frame=FRAME)
    big = kumiko.panel(ring(9.0), 100.0, 100.0, lath=1.0, frame=FRAME)
    assert all(abs(polygon_area(q)) >= kumiko.MIN_OPENING for q in small["cut"][1:])
    assert len(big["cut"]) > len(small["cut"]), "the small opening stays, the big one is cut"


def test_engraving_leaves_the_panel_in_one_piece():
    made = panel(mode="engrave")
    assert made["openings"] == 0
    assert len(made["cut"]) == 1, "only the outer rectangle is cut"
    assert np.allclose(made["cut"][0], [[0.0, 0.0], [W, 0.0], [W, H], [0.0, H]])
    assert made["engrave"]
    for s in made["engrave"]:
        assert s[:, 0].min() >= FRAME - 1e-9 and s[:, 0].max() <= W - FRAME + 1e-9
        assert s[:, 1].min() >= FRAME - 1e-9 and s[:, 1].max() <= H - FRAME + 1e-9


def test_a_panel_without_lines_is_its_frame():
    made = kumiko.panel([], W, H, lath=LATH, frame=FRAME)
    assert made["openings"] == 1 and len(made["cut"]) == 2


# ------------------------------------------------------------------ what is refused

def test_a_cell_too_fine_a_lath_too_wide_or_a_panel_too_small_is_refused():
    with pytest.raises(ValueError, match="cell"):
        kumiko.pattern("asanoha", W, H, 3.0)
    with pytest.raises(ValueError, match="lath"):
        kumiko.pattern("asanoha", W, H, CELL, lath=CELL / 3.0)
    with pytest.raises(ValueError, match="lath"):
        kumiko.pattern("asanoha", W, H, CELL, lath=0.0)
    with pytest.raises(ValueError, match="room"):
        kumiko.pattern("asanoha", 2.0 * FRAME + CELL, H, CELL)
    with pytest.raises(ValueError, match="frame"):
        kumiko.pattern("asanoha", W, H, CELL, frame=-1.0)
    kumiko.pattern("asanoha", 2.0 * FRAME + CELL + 1.0, H, CELL)     # the bounds are fine
    kumiko.pattern("asanoha", W, H, kumiko.CELL_MIN, lath=kumiko.LATH_MIN)


# ------------------------------------------------------------------ in the window

def test_the_kumiko_pattern_follows_the_clock_face_in_the_laser_menu(win):
    labels = menu_labels(win, "Laser and Mill")
    assert labels.index("Kumiko Pattern") == labels.index("Clock Face") + 1


def test_the_command_puts_the_panel_on_the_layers_in_one_undo_step(win):
    made = panel()
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    added = win.make_kumiko(OPTIONS)
    assert added and len(added) == len(made["cut"])
    assert len(win.doc.undo_stack) == steps + 1, "the panel is not one undo step"
    cut = win.doc.sheet.default_layer("cut")
    assert all(p.layer == cut and p.closed and p.filled for p in added)
    assert all(p in win.sheet_view.selected_paths() for p in added)
    assert f"{made['openings']} openings" in win.hint.text()
    win.doc.undo()
    assert win.doc.sheet.paths == before


def test_engraving_puts_the_lines_on_the_engrave_layer(win):
    made = panel(mode="engrave")
    added = win.make_kumiko({**OPTIONS, "mode": "engrave"})
    assert added and len(added) == 1 + len(made["engrave"])
    cut, engrave = win.doc.sheet.default_layer("cut"), win.doc.sheet.default_layer("engrave")
    assert added[0].layer == cut and added[0].closed
    assert all(p.layer == engrave and not p.closed for p in added[1:])
    assert win.doc.sheet.default_layer("engrave") == engrave


def test_an_accepted_dialog_puts_the_panel_on_the_worksheet(win, monkeypatch):
    def fill(dlg):
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    made = panel()
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    added = win.kumiko_dialog()
    assert added and len(added) == len(made["cut"])
    assert len(win.doc.undo_stack) == steps + 1
    win.doc.undo()
    assert win.doc.sheet.paths == before


def test_the_dialog_starts_at_the_last_values_and_remembers_the_new_ones(win, monkeypatch):
    seen = []

    def fill(dlg):
        seen.append((dlg.pattern.currentData(), dlg.width.value(), dlg.height.value(),
                     dlg.cell.value(), dlg.lath.value(), dlg.frame.value(), dlg.options()["mode"]))
        if len(seen) == 1:
            dlg.pattern.setCurrentIndex(2)                  # kikko
            dlg.width.setValue(160.0)
            dlg.cell.setValue(12.0)
            dlg.engrave.setChecked(True)
            return QDialog.Accepted
        return QDialog.Rejected

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.kumiko_dialog()
    assert seen[0] == ("asanoha", pytest.approx(W), pytest.approx(H), pytest.approx(CELL),
                       pytest.approx(LATH), pytest.approx(FRAME), "cut")
    assert (win.settings.kumiko_kind, win.settings.kumiko_w, win.settings.kumiko_cell,
            win.settings.kumiko_engrave) == ("kikko", 160.0, 12.0, True)
    s = app_module.Settings()
    assert (s.kumiko_kind, s.kumiko_w, s.kumiko_cell, s.kumiko_engrave) == ("kikko", 160.0, 12.0,
                                                                            True)
    win.kumiko_dialog()
    assert seen[1] == ("kikko", pytest.approx(160.0), pytest.approx(H), pytest.approx(12.0),
                       pytest.approx(LATH), pytest.approx(FRAME), "engrave"), \
        "the next dialog starts where the last one left off"


def test_the_dialog_says_how_many_openings_it_cuts(win):
    from volura.sheet_dialogs import KumikoDialog
    dlg = KumikoDialog(win)
    made = panel()
    assert dlg.info.text() == f"{made['openings']} openings to cut, {W:g} x {H:g} mm"
    dlg.engrave.setChecked(True)
    QCoreApplication.processEvents()
    assert dlg.info.text() == f"{W:g} x {H:g} mm", "an engraved panel has nothing to cut"
    dlg.frame.setValue(200.0)
    QCoreApplication.processEvents()
    assert "room" in dlg.info.text(), "and says so when there is no panel"
    assert not dlg.bb.button(QDialogButtonBox.Ok).isEnabled()
    dlg.close()


def test_the_preview_draws_the_panel(win):
    from volura.sheet_dialogs import KumikoDialog
    dlg = KumikoDialog(win)
    QCoreApplication.processEvents()
    assert ink(dlg.preview) > 100, "the preview drew nothing"
    dlg.engrave.setChecked(True)
    QCoreApplication.processEvents()
    assert ink(dlg.preview) > 100, "the engraved panel drew nothing either"
    dlg.preview.set_panel(None)
    QCoreApplication.processEvents()      # no panel says "no panel", no crash
    dlg.close()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))