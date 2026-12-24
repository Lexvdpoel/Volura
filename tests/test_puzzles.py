"""Puzzles: a tangram, the pentominoes and a name puzzle for the laser.

`volura.puzzles` lays the seven pieces of the classic tangram apart (or in the square,
for a preview), the twelve free pentominoes and their trays, and every letter of a name
as one solid piece that stands in a tray with a pocket of its own; `puzzle_job` lays the
whole puzzle - pieces, tray and base - side by side for the cut.

These tests (Qt offscreen) measure the pieces and the trays, check that the twelve
pentominoes are all different under turning and mirroring, that a name puzzle has one
solid piece per letter with a pocket grown by the fit, and the command end to end (the
Laser and Mill menu next to Jigsaw Puzzle, the loops on the cut layer in one undo step,
the settings remembered). The name tests use a fake letters callable, for CI has other
fonts.

Run with:  python -m pytest tests/test_puzzles.py
"""
import math
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import manifold3d as mf  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QDialogButtonBox, QMenu  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import puzzles  # noqa: E402
from volura.sheet_dialogs import PuzzleDialog  # noqa: E402
from volura.vector2d import polygon_area  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

#: the options of `make_puzzle` the dialog hands over: a tangram of 120 mm, no tray
OPTIONS = {"kind": "tangram", "size": 120.0, "unit": 20.0, "tray": "6x10",
           "name": "EMMA", "height": 60.0, "family": "", "fit": 0.3, "tray_on": False}
#: mm, the width and the height of the fake letters: 36 x 60 at a height of 60
LETTER_W, LETTER_H = 36.0, 60.0


def area(loop):
    return abs(polygon_area(loop))


def grown(w, h, d):
    """The area of a w x h rectangle dilated by d with round joins."""
    return w * h + 2.0 * (w + h) * d + math.pi * d * d


def perimeter(loop):
    q = np.vstack([np.asarray(loop, dtype=float), np.asarray(loop, dtype=float)[:1]])
    return float(np.hypot(*(q[1:] - q[:-1]).T).sum())


def bbox(loop):
    q = np.asarray(loop, dtype=float)
    return q.min(axis=0), q.max(axis=0)


def union_area(loops):
    sections = [mf.CrossSection([np.vstack([q, q[:1]])], mf.FillRule.EvenOdd)
                for q in loops]
    return mf.CrossSection.batch_boolean(sections, mf.OpType.Add).area()


def fake_letters(ch, height):
    """A rectangle per letter, an O as a rectangle with a hole: CI has other fonts."""
    scale = float(height) / LETTER_H
    w, h = LETTER_W * scale, float(height)
    outer = np.array([[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]], dtype=float)
    if str(ch).upper() == "O":
        hole = np.array([[0.2 * w, 0.2 * h], [0.8 * w, 0.2 * h],
                         [0.8 * w, 0.8 * h], [0.2 * w, 0.8 * h]], dtype=float)
        return [outer, hole]
    return [outer]


@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()            # handle the deferred initial view now
    w.resize(900, 600)
    w.settings.puzzle_kind = "tangram"
    w.settings.puzzle_size, w.settings.puzzle_unit = 120.0, 20.0
    w.settings.puzzle_tray, w.settings.puzzle_name = "6x10", "EMMA"
    w.settings.puzzle_height, w.settings.puzzle_family = 60.0, ""
    w.settings.puzzle_fit, w.settings.puzzle_tray_on = 0.3, True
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


# ------------------------------------------------------------------ the tangram

def test_the_tangram_has_the_seven_pieces_with_the_classic_areas():
    for size in (60.0, 120.0, 600.0):
        loops = puzzles.tangram(size)
        assert len(loops) == 7
        want = sorted([0.25, 0.25, 0.125, 0.125, 0.125, 0.0625, 0.0625])
        got = sorted(area(q) / (size * size) for q in loops)
        assert got == pytest.approx(want, rel=1e-3), "the areas are the classic ratios"


def test_the_assembled_tangram_tiles_the_square():
    size = 120.0
    loops = puzzles.tangram(size, assembled=True)
    total = sum(area(q) for q in loops)
    assert total == pytest.approx(size * size, rel=1e-6)
    assert union_area(loops) == pytest.approx(total, rel=1e-6), "the pieces do not overlap"
    pts = np.vstack(loops)
    assert float(pts[:, 0].min()) == pytest.approx(0.0, abs=1e-9)
    assert float(pts[:, 1].min()) == pytest.approx(0.0, abs=1e-9)


def test_the_pieces_laid_out_apart_keep_their_gap():
    gap = 5.0
    loops = puzzles.tangram(120.0, gap)
    boxes = [bbox(q) for q in loops]
    for (_lo0, hi0), (lo1, _hi1) in zip(boxes, boxes[1:]):
        assert float(lo1[0] - hi0[0]) == pytest.approx(gap, rel=1e-6)
    assert all(float(lo[1]) == pytest.approx(0.0, abs=1e-9) for lo, _hi in boxes)


# ------------------------------------------------------------------ the pentominoes

def test_the_twelve_pentominoes_are_all_different():
    """F I L N P T U V W X Y Z: different under turning and mirroring."""
    shapes = {name: frozenset(puzzles._orientations(puzzles.pentomino_cells(name)))
              for name in puzzles.PENTOMINO_NAMES}
    for i, a in enumerate(puzzles.PENTOMINO_NAMES):
        for b in puzzles.PENTOMINO_NAMES[i + 1:]:
            assert not shapes[a] & shapes[b], f"{a} and {b} are the same shape"


def test_every_pentomino_is_five_cells():
    unit = 17.0
    loops = puzzles.pentominoes(unit)
    assert len(loops) == len(puzzles.PENTOMINO_NAMES)
    for q in loops:
        assert area(q) == pytest.approx(5.0 * unit * unit, rel=1e-9)


def test_the_tray_opening_fits_the_field_of_cells():
    rows, cols, unit, fit = 6, 10, 20.0, 0.3
    made = puzzles.pentomino_tray(rows, cols, unit, fit=fit)
    frame, opening = made["frame"]
    lo, hi = bbox(opening)
    assert (hi[0] - lo[0]) == pytest.approx(cols * unit + 2.0 * fit)
    assert (hi[1] - lo[1]) == pytest.approx(rows * unit + 2.0 * fit)
    lo, hi = bbox(frame)
    assert (hi[0] - lo[0]) == pytest.approx(cols * unit + 2.0 * (puzzles.BORDER + fit))
    assert np.allclose(made["base"], frame), "the base plate is the frame without the opening"


def test_the_pack_is_the_same_whatever_the_hash_seed():
    # the packer may not depend on the order a set of names iterates in, which changes
    # with the hash seed of every Python run: then a tray packs on one run and not on
    # the next
    import subprocess
    code = ("import sys; sys.path.insert(0, {root!r}); from volura import puzzles; "
            "print([[(n, x, y) for n, _c, x, y in puzzles._pack_cells(r, c)] "
            "for r, c in puzzles.TRAY_SIZES])").format(
        root=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    outs = set()
    for seed in ("0", "1", "2", "3", "4"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        outs.add(subprocess.run([sys.executable, "-c", code], env=env, capture_output=True,
                                text=True, check=True, timeout=300).stdout)
    assert len(outs) == 1


def test_the_pack_fills_every_tray():
    for rows, cols in puzzles.TRAY_SIZES:
        pack = puzzles.pentomino_pack(rows, cols, 20.0)
        assert len(pack) == 12, f"the {rows} x {cols} tray holds no set"
        for _name, q in pack:
            assert area(q) == pytest.approx(5.0 * 20.0 * 20.0, rel=1e-9)
            lo, hi = bbox(q)
            assert float(lo[0]) >= -1e-9 and float(lo[1]) >= -1e-9
            assert float(hi[0]) <= cols * 20.0 + 1e-9
            assert float(hi[1]) <= rows * 20.0 + 1e-9


# ------------------------------------------------------------------ the name puzzle

def test_one_solid_piece_per_letter():
    made = puzzles.name_puzzle("HI HO EMMA", letters=fake_letters)
    assert [ch for ch, _q in made["pieces"]] == list("HIHOEMMA")
    for _ch, q in made["pieces"]:
        assert area(q) == pytest.approx(grown(LETTER_W, LETTER_H, 1.5), rel=1e-3), \
            "the piece is the letter grown, its hole filled"


def test_the_pieces_stay_apart():
    made = puzzles.name_puzzle("AB", letters=fake_letters)
    (_lo0, hi0), (lo1, _hi1) = bbox(made["pieces"][0][1]), bbox(made["pieces"][1][1])
    assert float(lo1[0] - hi0[0]) == pytest.approx(puzzles.PIECE_GAP)
    made = puzzles.name_puzzle("A B", letters=fake_letters)
    assert len(made["pieces"]) == 2, "a space is a gap, not a piece"
    (_lo0, hi0), (lo1, _hi1) = bbox(made["pieces"][0][1]), bbox(made["pieces"][1][1])
    assert float(lo1[0] - hi0[0]) > 2.0 * puzzles.PIECE_GAP


def test_the_pockets_are_the_pieces_grown_and_stand_in_the_tray():
    fit, border = 0.3, puzzles.BORDER
    made = puzzles.name_puzzle("EMMA", letters=fake_letters, fit=fit, border=border)
    pockets, tray = made["tray"][1:], made["tray"][0]
    assert len(pockets) == len(made["pieces"])
    tlo, thi = bbox(tray)
    pts = np.vstack([q for _ch, q in made["pieces"]])
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    made_w, made_h = made["size"]
    assert made_w == pytest.approx(float(hi[0] - lo[0]) + 2.0 * border)
    assert made_h == pytest.approx(float(hi[1] - lo[1]) + 2.0 * border)
    for (ch, piece), pocket in zip(made["pieces"], pockets):
        assert area(pocket) == pytest.approx(
            area(piece) + perimeter(piece) * fit + math.pi * fit * fit, abs=1.0), ch
        plo, phi = bbox(pocket)
        assert float(plo[0] - tlo[0]) >= border - fit - 0.5, ch
        assert float(thi[0] - phi[0]) >= border - fit - 0.5, ch
        assert float(plo[1] - tlo[1]) >= border - fit - 0.5, ch
        assert float(thi[1] - phi[1]) >= border - fit - 0.5, ch
    assert np.allclose(made["base"], tray), "the base is the tray's outline"


def test_a_letter_that_falls_apart_is_refused_by_name():
    def split_letters(ch, height):
        """Two pieces with a gap between them: they fall apart after growing."""
        return [np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 20.0], [0.0, 20.0]]),
                np.array([[30.0, 0.0], [40.0, 0.0], [40.0, 20.0], [30.0, 20.0]])]

    with pytest.raises(ValueError, match="K"):
        puzzles.name_puzzle("K", letters=split_letters)


# ------------------------------------------------------------------ the errors

def test_the_sizes_are_checked():
    with pytest.raises(ValueError, match="tangram"):
        puzzles.tangram(50.0)
    with pytest.raises(ValueError, match="tangram"):
        puzzles.tangram(700.0)
    with pytest.raises(ValueError, match="pentomino"):
        puzzles.pentominoes(5.0)
    with pytest.raises(ValueError, match="no tray"):
        puzzles.pentomino_tray(7, 9, 20.0)
    with pytest.raises(ValueError, match="fit"):
        puzzles.name_puzzle("AB", letters=fake_letters, fit=1.5)


def test_the_name_is_checked():
    with pytest.raises(ValueError, match="name"):
        puzzles.name_puzzle("", letters=fake_letters)
    with pytest.raises(ValueError, match="name"):
        puzzles.name_puzzle("   ", letters=fake_letters)
    with pytest.raises(ValueError, match="12 letters"):
        puzzles.name_puzzle("ABCDEFGHIJKLM", letters=fake_letters)
    with pytest.raises(ValueError, match="Unknown puzzle"):
        puzzles.puzzle_job("dice")
    with pytest.raises(ValueError, match="no tray"):
        puzzles.puzzle_job("pentomino", tray="7x9")


# ------------------------------------------------------------------ the layout

def test_puzzle_job_lays_the_pieces_tray_and_base_side_by_side():
    job = puzzles.puzzle_job("tangram", size=120.0, tray_on=False)
    assert len(job["cut"]) == 7
    pts = np.vstack(puzzles.tangram(120.0))
    assert job["size"][0] == pytest.approx(float(pts[:, 0].max() - pts[:, 0].min()))
    plain = job["size"][0]
    job = puzzles.puzzle_job("tangram", size=120.0)
    assert len(job["cut"]) == 10, "7 pieces, the frame with its opening and the base"
    assert job["size"][0] > plain
    job = puzzles.puzzle_job("pentomino", unit=20.0, tray="5x12")
    assert len(job["cut"]) == 15, "12 pieces, the frame with its opening and the base"
    job = puzzles.puzzle_job("name", name="AB", letters=fake_letters, tray_on=False)
    assert len(job["cut"]) == 2


# ------------------------------------------------------------------ in the window

def test_the_puzzle_follows_the_jigsaw_puzzle_in_the_laser_menu(win):
    labels = menu_labels(win, "Laser and Mill")
    assert labels.index("Puzzle") == labels.index("Jigsaw Puzzle") + 1


def test_the_command_adds_the_pieces_in_one_undo_step(win):
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    added = win.make_puzzle(OPTIONS)
    assert added and len(added) == 7
    assert len(win.doc.undo_stack) == steps + 1, "the puzzle is not one undo step"
    assert len(win.doc.sheet.paths) == len(before) + len(added)
    cut = win.doc.sheet.default_layer("cut")
    assert all(p.layer == cut for p in added), "the pieces are on the cut layer"
    assert all(p.closed for p in added)
    assert all(p in win.sheet_view.selected_paths() for p in added)
    assert "7 pieces" in win.hint.text()
    win.doc.undo()
    assert win.doc.sheet.paths == before


def test_the_command_adds_the_tray_and_the_base_too(win):
    added = win.make_puzzle({**OPTIONS, "tray_on": True})
    assert added and len(added) == 10


def test_the_puzzle_takes_the_free_place_next_to_the_drawing(win):
    sheet = win.doc.sheet
    sheet.add_path([[0.0, 0.0], [40.0, 0.0], [40.0, 30.0], [0.0, 30.0]], closed=True,
                   layer=sheet.default_layer("cut"))
    added = win.make_puzzle(OPTIONS)
    pts = np.vstack([np.asarray(p.pts, dtype=float) for p in added])
    assert float(pts[:, 0].min()) == pytest.approx(40.0 + sheet.sheet_gap)
    assert float(pts[:, 1].min()) == pytest.approx(0.0)


def test_a_puzzle_that_cannot_be_made_says_why(win):
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    assert win.make_puzzle({**OPTIONS, "size": 10.0}) is None
    assert win.doc.sheet.paths == before
    assert len(win.doc.undo_stack) == steps
    assert "tangram" in win.hint.text()


def test_the_dialog_counts_the_pieces_and_shows_the_error(win):
    dlg = PuzzleDialog(win)
    assert dlg.windowTitle() == "Puzzle"
    assert dlg.info.text().startswith("7 pieces")
    assert dlg.form.isRowVisible(dlg.size) and not dlg.form.isRowVisible(dlg.unit)
    dlg.kind.setCurrentIndex(1)
    assert dlg.info.text().startswith("12 pieces")
    assert dlg.form.isRowVisible(dlg.unit) and dlg.form.isRowVisible(dlg.tray)
    assert not dlg.form.isRowVisible(dlg.size)
    dlg.kind.setCurrentIndex(2)
    assert dlg.info.text().startswith("4 pieces")
    assert dlg.form.isRowVisible(dlg.name) and dlg.form.isRowVisible(dlg.family)
    assert not dlg.form.isRowVisible(dlg.unit)
    dlg.name.setText("")
    assert "name" in dlg.info.text()
    assert not dlg.bb.button(QDialogButtonBox.Ok).isEnabled()
    dlg.name.setText("AB")
    assert dlg.info.text().startswith("2 pieces")
    assert dlg.bb.button(QDialogButtonBox.Ok).isEnabled()
    assert dlg.flat.fills and dlg.assembled.fills


def test_the_command_adds_what_the_dialog_accepted_and_remembering_it(win, monkeypatch):
    before = list(win.doc.sheet.paths)

    def fill(dlg):
        dlg.kind.setCurrentIndex(2)
        dlg.name.setText("LIEN")
        dlg.tray_on.setChecked(False)
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.puzzle_dialog()
    assert win.settings.puzzle_kind == "name"
    assert win.settings.puzzle_name == "LIEN"
    assert not win.settings.puzzle_tray_on
    assert len(win.doc.sheet.paths) == len(before) + 4, "the four letters, no tray"
    cut = win.doc.sheet.default_layer("cut")
    assert all(p.layer == cut for p in win.doc.sheet.paths[len(before):])
    assert "4 pieces" in win.hint.text()
    s = app_module.Settings()
    assert (s.puzzle_kind, s.puzzle_name) == ("name", "LIEN")
    assert s.puzzle_tray_on is False