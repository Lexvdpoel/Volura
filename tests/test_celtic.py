"""Celtic knotwork: plaited panels, borders and round knots for the laser and the mill.

`volura.celtic` draws the plait as data: cords across and down through the middle of every
cell of a grid, crossing at right angles with the over and under going alternately, the band
of every cord with a gap cut where it goes under. `knot_job` turns a knot into the job for
the machine - the outlines of the bands to engrave, or the background cut away so the knot
hangs on its frame in one piece. The window puts the cut loops on the cut layer and the band
outlines on the engrave layer in one undo step.

These tests (Qt offscreen) measure the cords and crossings of the plait, the gaps at the
under-crossings, the ring, the refusals (too few cells, a band too narrow or too wide, a cut
without a frame) and the place in the interface (the Laser and Mill menu next to the kumiko
pattern, the dialog that remembers its settings, the layers in one undo step).

Run with:  python -m pytest tests/test_celtic.py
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
from volura import celtic  # noqa: E402
from volura.vector2d import polygon_area  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

W, H = 120.0, 90.0
COLS, ROWS = 6, 4
BAND = 3.0
FRAME = 6.0
OPTIONS = {"shape": "rect", "kind": "plait", "w": W, "h": H, "d": 100.0, "cols": COLS,
           "rows": ROWS, "crossings": 12, "band": BAND, "frame": FRAME, "mode": "cut",
           "slots": False}


def knot(**over):
    """A plait from the options of `OPTIONS`, with `over` on top."""
    o = dict(OPTIONS)
    o.update(over)
    return celtic.knot_job(o["shape"], (o["w"], o["h"]), (o["cols"], o["rows"]),
                           kind=o["kind"], mode=o["mode"], band=o["band"], frame=o["frame"],
                           slots=o["slots"])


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
    w.settings.celtic_shape = "rect"
    w.settings.celtic_kind = "plait"
    w.settings.celtic_w = W
    w.settings.celtic_h = H
    w.settings.celtic_cols = COLS
    w.settings.celtic_rows = ROWS
    w.settings.celtic_band = BAND
    w.settings.celtic_crossings = 12
    w.settings.celtic_frame = FRAME
    w.settings.celtic_cut = True
    w.settings.celtic_slots = False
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


# ------------------------------------------------------------------ the plait

def test_the_plaid_has_a_cord_across_and_down_for_every_row_and_column():
    made = celtic.knot(COLS, ROWS, 5.0)
    assert len(made["cords"]) == COLS + ROWS, "one cord across and one down per cell line"
    assert len(made["crossings"]) == COLS * ROWS, "a crossing in the middle of every cell"
    assert made["size"] == (COLS * 5.0, ROWS * 5.0)


def test_every_crossing_sits_in_the_middle_of_a_cell():
    cols, rows, cell = 5, 3, 7.0
    made = celtic.knot(cols, rows, cell)
    centres = {(i + 0.5) * cell for i in range(cols)}
    centres_y = {(j + 0.5) * cell for j in range(rows)}
    seen = set()
    for (p, over, under) in made["crossings"]:
        assert over != under, "a cord crosses itself"
        assert round(float(p[0]), 6) in centres and round(float(p[1]), 6) in centres_y
        seen.add((round(float(p[0]), 6), round(float(p[1]), 6)))
    assert len(seen) == cols * rows, "every cell centre is crossed once"


def test_the_over_and_under_alternate_along_every_cord():
    made = celtic.knot(COLS, ROWS, 5.0)
    cross = made["crossings"]
    for n, cord in enumerate(made["cords"]):
        seq = sorted([k for k, (p, a, b) in enumerate(cross) if a == n or b == n],
                     key=lambda k: celtic._along_param(cord, cross[k][0]))
        states = ["O" if cross[k][1] == n else "U" for k in seq]
        assert states and all(s != t for s, t in zip(states, states[1:])), \
            f"cord {n} does not alternate: {states}"


def test_the_two_families_cross_at_right_angles():
    made = celtic.knot(COLS, ROWS, 5.0)
    for (a, b) in made["cords"]:
        d = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
        assert abs(d[0]) < 1e-9 or abs(d[1]) < 1e-9, "a cord is not across or down"


# ------------------------------------------------------------------ the bands

def test_a_cord_that_goes_under_is_split_by_a_gap_at_every_under_crossing():
    cols, rows, cell = 6, 6, 5.0
    made = celtic.knot(cols, rows, cell)
    cross = made["crossings"]
    for n, pieces in enumerate(made["bands"]):
        under = [k for k, (p, a, b) in enumerate(cross) if b == n]
        # a cord with u under-crossings is split into u + 1 pieces
        assert len(pieces) == len(under) + 1, "the gaps do not split the cord"
        for loop in pieces:
            assert abs(polygon_area(loop)) >= celtic.MIN_OPENING, "a sliver is left"


def test_the_gap_lets_the_cord_over_run_through():
    cols, rows, cell = 6, 6, 5.0
    made = celtic.knot(cols, rows, cell)
    cross = made["crossings"]
    # at an under-crossing the middle of the under cord is a gap: no piece of it covers it
    (p, over, under) = cross[0]
    p = np.asarray(p, dtype=float)
    covered = any(inside(loop, p) for loop in made["bands"][under])
    assert not covered, "the under cord still covers the middle of its own gap"
    # the cord over still runs through: its band covers the crossing
    assert any(inside(loop, p) for loop in made["bands"][over]), "the over cord has a gap too"


# ------------------------------------------------------------------ the kinds

def test_the_slot_lines_are_centred_on_their_crossing():
    made = knot(mode="cut", frame=FRAME, slots=True)
    cell = min(W / COLS, H / ROWS)
    ox, oy = 0.5 * (W - COLS * cell), 0.5 * (H - ROWS * cell)
    km = celtic.knot(COLS, ROWS, cell, band=BAND)
    spots = [np.asarray(p, dtype=float) + np.array([ox, oy]) for (p, a, b) in km["crossings"]]
    assert len(made["engrave"]) == len(spots), "a slot line at every crossing"
    for band in made["engrave"]:
        centre = np.asarray(band[0], dtype=float).mean(axis=0)
        assert any(np.allclose(centre, s) for s in spots), "a slot line sits off its crossing"


def test_the_border_adds_a_cord_around_the_plait():
    plain = celtic.knot(COLS, ROWS, 5.0, kind="plait")
    border = celtic.knot(COLS, ROWS, 5.0, kind="border")
    assert len(border["bands"]) == len(plain["bands"]) + 1, "the border is one more cord"
    assert border["cords"] == plain["cords"], "the border does not change the cords"


def test_a_ring_is_two_cords_that_cross_as_many_times_as_asked():
    for n in (6, 8, 12, 64):
        made = celtic.ring(n, 15.0, 30.0)
        assert len(made["cords"]) == 2
        assert len(made["crossings"]) == n
        assert made["size"] == (60.0, 60.0)
        # the two strands wind between the inner and the outer radius
        for cord in made["cords"]:
            r = np.linalg.norm(np.asarray(cord), axis=1)
            assert r.min() >= 15.0 - 1e-6 and r.max() <= 30.0 + 1e-6


# ------------------------------------------------------------------ the job

def test_engraving_leaves_the_sheet_in_one_piece():
    made = knot(mode="engrave")
    assert made["cut"] == [], "nothing is cut when the bands are engraved"
    assert made["engrave"], "the bands are engraved"
    for band in made["engrave"]:
        for loop in band:
            assert abs(polygon_area(loop)) >= celtic.MIN_OPENING


def test_cutting_puts_the_outer_rectangle_and_the_openings_on_the_cut_layer():
    made = knot(mode="cut", frame=FRAME)
    assert made["engrave"] == []
    assert made["cut"], "the background is cut"
    assert np.allclose(made["cut"][0], [[0.0, 0.0], [W, 0.0], [W, H], [0.0, H]])
    for loop in made["cut"][1:]:
        assert loop[:, 0].min() >= FRAME - 1e-9 and loop[:, 0].max() <= W - FRAME + 1e-9
        assert loop[:, 1].min() >= FRAME - 1e-9 and loop[:, 1].max() <= H - FRAME + 1e-9
        assert abs(polygon_area(loop)) >= celtic.MIN_OPENING, "a sliver is cut"
        assert polygon_area(loop) > 0, "the loops run counter clockwise"


def test_no_opening_covers_the_cord_that_runs_over():
    made = knot(mode="cut", frame=FRAME)
    openings = made["cut"][1:]
    cell = min(W / COLS, H / ROWS)
    ox, oy = 0.5 * (W - COLS * cell), 0.5 * (H - ROWS * cell)
    km = celtic.knot(COLS, ROWS, cell, band=BAND)
    for (p, over, under) in km["crossings"]:
        q = np.asarray(p, dtype=float) + np.array([ox, oy])
        # a point on the centre line of the cord over, just past the gap in the cord under,
        # is material: the cord over runs through the crossing
        cord = km["cords"][over]
        d = np.asarray(cord[1], dtype=float) - np.asarray(cord[0], dtype=float)
        d /= np.linalg.norm(d)
        probe = q + d * (celtic._gap_length(BAND) * 0.75)
        assert not any(inside(loop, probe) for loop in openings), \
            "an opening covers the cord that runs over"


def test_slots_keep_the_cords_joined_and_engrave_the_gaps():
    made = knot(mode="cut", frame=FRAME, slots=True)
    assert made["cut"], "the background is still cut"
    assert len(made["engrave"]) == COLS * ROWS, "a gap line at every crossing"
    for band in made["engrave"]:
        assert len(band) == 1
        assert abs(polygon_area(band[0])) >= celtic.MIN_OPENING, "the gap line is a sliver"


def test_a_ring_is_cut_from_one_sheet_too():
    made = celtic.knot_job("ring", 100.0, 12, mode="cut")
    assert made["cut"], "the background is cut"
    assert np.allclose(made["cut"][0], celtic._circle(50.0)), "the outer circle is cut"
    assert made["size"] == (100.0, 100.0)


# ------------------------------------------------------------------ what is refused

def test_too_few_cells_a_band_too_narrow_or_wide_is_refused():
    with pytest.raises(ValueError):
        celtic.knot(1, 5, 5.0)
    with pytest.raises(ValueError):
        celtic.knot(5, 1, 5.0)
    with pytest.raises(ValueError):
        celtic.knot(41, 5, 5.0)
    with pytest.raises(ValueError):
        celtic.knot(5, 5, 0.0)
    with pytest.raises(ValueError):
        celtic.knot(5, 5, 5.0, band=celtic.BAND_MIN - 0.1)
    with pytest.raises(ValueError):
        celtic.knot(5, 5, 5.0, band=0.6 * 5.0 + 0.1)
    celtic.knot(5, 5, 5.0, band=celtic.BAND_MIN)          # the bounds are fine
    celtic.knot(5, 5, 5.0, band=0.6 * 5.0)


def test_an_odd_ring_or_a_ring_that_is_upside_down_is_refused():
    with pytest.raises(ValueError):
        celtic.ring(7, 10.0, 20.0)
    with pytest.raises(ValueError):
        celtic.ring(66, 10.0, 20.0)
    with pytest.raises(ValueError):
        celtic.ring(8, 20.0, 10.0)
    with pytest.raises(ValueError):
        celtic.ring(8, 0.0, 10.0)


def test_an_unknown_kind_or_shape_or_mode_is_refused():
    with pytest.raises(ValueError):
        celtic.knot(5, 5, 5.0, kind="sand")
    with pytest.raises(ValueError):
        celtic.knot_job("rect", (100, 80), (6, 6), kind="sand")
    with pytest.raises(ValueError):
        celtic.knot_job("tri", (100, 80), (6, 6))
    with pytest.raises(ValueError):
        celtic.knot_job("rect", (100, 80), (6, 6), mode="both")


def test_a_cut_without_a_frame_or_with_a_frame_too_wide_is_refused():
    with pytest.raises(ValueError):
        celtic.knot_job("rect", (W, H), (COLS, ROWS), mode="cut", frame=0.0)
    with pytest.raises(ValueError):
        celtic.knot_job("rect", (W, H), (COLS, ROWS), mode="cut", frame=0.25 * min(W, H) + 1.0)
    with pytest.raises(ValueError):
        celtic.knot_job("rect", (W, H), (COLS, ROWS), mode="cut", frame=-1.0)
    celtic.knot_job("rect", (W, H), (COLS, ROWS), mode="cut", frame=0.25 * min(W, H))


# ------------------------------------------------------------------ in the window

def test_the_celtic_knot_follows_the_kumiko_pattern_in_the_laser_menu(win):
    labels = menu_labels(win, "Laser and Mill")
    assert labels.index("Celtic Knot") == labels.index("Kumiko Pattern") + 1


def test_the_command_puts_the_knot_on_the_layers_in_one_undo_step(win):
    made = knot(mode="cut", frame=FRAME)
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    added = win.make_celtic(OPTIONS)
    assert added and len(added) == len(made["cut"])
    assert len(win.doc.undo_stack) == steps + 1, "the knot is not one undo step"
    cut = win.doc.sheet.default_layer("cut")
    assert all(p.layer == cut and p.closed and p.filled for p in added)
    assert all(p in win.sheet_view.selected_paths() for p in added)
    assert "crossings" in win.hint.text()
    win.doc.undo()
    assert win.doc.sheet.paths == before


def test_engraving_puts_the_band_outlines_on_the_engrave_layer(win):
    made = knot(mode="engrave")
    added = win.make_celtic({**OPTIONS, "mode": "engrave"})
    want = sum(len(band) for band in made["engrave"])
    assert added and len(added) == want
    engrave = win.doc.sheet.default_layer("engrave")
    assert all(p.layer == engrave for p in added)


def test_a_ring_command_puts_the_ring_on_the_worksheet(win):
    o = {**OPTIONS, "shape": "ring", "d": 100.0, "crossings": 12}
    made = celtic.knot_job("ring", o["d"], o["crossings"], mode="cut", band=o["band"])
    added = win.make_celtic(o)
    assert added and len(added) == len(made["cut"])


def test_an_accepted_dialog_puts_the_knot_on_the_worksheet(win, monkeypatch):
    def fill(dlg):
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    made = knot(mode="cut", frame=FRAME)
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    added = win.celtic_dialog()
    assert added and len(added) == len(made["cut"])
    assert len(win.doc.undo_stack) == steps + 1
    win.doc.undo()
    assert win.doc.sheet.paths == before


def test_the_dialog_starts_at_the_last_values_and_remembers_the_new_ones(win, monkeypatch):
    seen = []

    def fill(dlg):
        seen.append((dlg.shape.currentData(), dlg.kind.currentData(), dlg.width.value(),
                     dlg.height.value(), dlg.cols.value(), dlg.rows.value(), dlg.band.value(),
                     dlg.frame.value(), dlg.options()["mode"]))
        if len(seen) == 1:
            dlg.kind.setCurrentIndex(dlg.kind.findData("border"))
            dlg.width.setValue(160.0)
            dlg.cols.setValue(8)
            dlg.cut.setChecked(True)
            return QDialog.Accepted
        return QDialog.Rejected

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.celtic_dialog()
    assert seen[0] == ("rect", "plait", pytest.approx(W), pytest.approx(H), COLS, ROWS,
                       pytest.approx(BAND), pytest.approx(FRAME), "cut")
    assert (win.settings.celtic_kind, win.settings.celtic_w, win.settings.celtic_cols,
            win.settings.celtic_cut) == ("border", 160.0, 8, True)
    s = app_module.Settings()
    assert (s.celtic_kind, s.celtic_w, s.celtic_cols, s.celtic_cut) == ("border", 160.0, 8, True)
    win.celtic_dialog()
    assert seen[1] == ("rect", "border", pytest.approx(160.0), pytest.approx(H), 8, ROWS,
                       pytest.approx(BAND), pytest.approx(FRAME), "cut"), \
        "the next dialog starts where the last one left off"


def test_the_dialog_says_how_many_cords_and_crossings_it_makes(win):
    from volura.sheet_dialogs import CelticKnotDialog
    dlg = CelticKnotDialog(win)
    cell = min(W / COLS, H / ROWS)
    assert dlg.info.text() == f"{COLS + ROWS} cords, {COLS * ROWS} crossings, {W:g} x {H:g} mm"
    dlg.frame.setValue(0.0)                        # a cut needs a frame
    dlg.cut.setChecked(True)
    QCoreApplication.processEvents()
    assert "frame" in dlg.info.text(), "and says so when there is no frame"
    assert not dlg.bb.button(QDialogButtonBox.Ok).isEnabled()
    dlg.close()


def test_the_preview_draws_the_knot(win):
    from volura.sheet_dialogs import CelticKnotDialog
    dlg = CelticKnotDialog(win)
    QCoreApplication.processEvents()
    assert ink(dlg.preview) > 100, "the preview drew nothing"
    dlg.cut.setChecked(True)
    dlg.frame.setValue(FRAME)
    QCoreApplication.processEvents()
    assert ink(dlg.preview) > 100, "the cut knot drew nothing either"
    dlg.shape.setCurrentIndex(dlg.shape.findData("ring"))
    QCoreApplication.processEvents()
    assert ink(dlg.preview) > 100, "the ring drew nothing"
    dlg.close()


def test_the_crossings_are_only_offered_for_a_rectangular_knot(win):
    from volura.sheet_dialogs import CelticKnotDialog
    dlg = CelticKnotDialog(win)
    assert dlg.slots.isEnabled(), "a plait on a grid has its crossings engraved"
    dlg.shape.setCurrentIndex(dlg.shape.findData("ring"))
    QCoreApplication.processEvents()
    assert not dlg.slots.isEnabled(), "a ring shows its plait by the gaps it cuts"
    dlg.shape.setCurrentIndex(dlg.shape.findData("rect"))
    QCoreApplication.processEvents()
    assert dlg.slots.isEnabled(), "and it is back for a plait on a grid"
    dlg.close()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))