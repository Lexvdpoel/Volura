"""Chess pieces: a set of standing chess pieces for the laser.

`volura.chess_pieces` draws a set as data: every piece is two identical flat halves that
slot into each other at right angles, laid out on the worksheet with the band of the dark
side across the foot of every one of them. The window puts the halves on the cut layer and
the bands on the engrave layer in one undo step.

These tests (Qt offscreen) measure the profiles and the halves, the refusals (a sheet too
thick for the pieces, a head wider than the foot, an unknown kind) and the place in the
interface (the Laser and Mill menu next to the game board, the dialog that remembers its
settings, the layers in one undo step).

Run with:  python -m pytest tests/test_chess_pieces.py
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtGui import QImage  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QMenu  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import boxgen, chess_pieces  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

OPTIONS = {"square": 40.0, "t": 3.0, "fit": 0.1, "colours": "both", "marks": True,
           "kinds": list(chess_pieces.KINDS)}


def pieces(**over):
    """A set from the settings of `OPTIONS`, with `over` on top."""
    o = dict(OPTIONS)
    o.update(over)
    return chess_pieces.chess_pieces(square=o["square"], t=o["t"], fit=o["fit"],
                                     colours=o["colours"], marks=o["marks"], kinds=o["kinds"])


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
    w.settings.chesspieces_square = 40.0
    w.settings.chesspieces_t = 3.0
    w.settings.chesspieces_fit = 0.1
    w.settings.chesspieces_colours = "both"
    w.settings.chesspieces_marks = True
    w.settings.chesspieces_kinds = list(chess_pieces.KINDS)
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


# ------------------------------------------------------------------ the halves

def test_every_kind_stands_on_its_foot_and_reaches_its_height():
    for kind in chess_pieces.KINDS:
        pts = chess_pieces.profile(kind, 40.0, 3.0)
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        assert float(lo[1]) == 0.0, "every piece stands on the base line"
        assert float(hi[0] - lo[0]) <= chess_pieces.FOOT * 40.0 + 1e-9, \
            f"the head of the {kind} is wider than its foot"
        assert float(hi[1]) == pytest.approx(chess_pieces.HEIGHTS[kind] * 40.0, abs=1.0), kind


def test_the_two_halves_of_every_kind_are_one_piece_of_sheet():
    for kind in chess_pieces.KINDS:
        for square, t in ((40.0, 3.0), (25.0, 2.0), (100.0, 6.0)):
            a, b, level = chess_pieces._halves(kind, square, t, 0.1)
            assert chess_pieces._whole(a), (kind, square, t, "A")
            assert chess_pieces._whole(b), (kind, square, t, "B")
            h = chess_pieces.HEIGHTS[kind] * square
            assert 0.05 * h <= level <= 0.95 * h, "the slots meet inside the piece"


def test_every_half_of_the_set_is_one_piece_of_sheet():
    made = pieces()
    assert len(made["parts"]) == 64
    for part in made["parts"]:
        assert chess_pieces._whole(part["loop"]), part["name"]


def test_the_two_halves_of_a_piece_slot_into_each_other_without_overlap():
    made = pieces(kinds=["queen"])
    ma = boxgen.panels_to_manifolds([made["panels"][0]])[0]
    mb = boxgen.panels_to_manifolds([made["panels"][1]])[0]
    assert ma.volume() > 0.0 and mb.volume() > 0.0
    assert (ma ^ mb).volume() == pytest.approx(0.0, abs=1e-6), \
        "the two halves of a piece overlap each other"


# ------------------------------------------------------------------ the refusals

def test_a_sheet_too_thick_or_too_thin_for_the_pieces_is_refused():
    with pytest.raises(ValueError):
        chess_pieces.chess_pieces(square=10.0, t=6.0)
    with pytest.raises(ValueError):
        chess_pieces.chess_pieces(square=15.0, t=3.0)
    with pytest.raises(ValueError):
        chess_pieces.chess_pieces(square=40.0, t=1.0)
    with pytest.raises(ValueError):
        chess_pieces.chess_pieces(square=40.0, t=8.0)
    with pytest.raises(ValueError):
        chess_pieces.chess_pieces(square=5.0)
    with pytest.raises(ValueError):
        chess_pieces.chess_pieces(square=200.0)


def test_a_queen_that_does_not_fit_on_its_foot_is_refused():
    with pytest.raises(ValueError):
        chess_pieces.profile("queen", 15.0, 3.0)
    with pytest.raises(ValueError):
        chess_pieces.chess_pieces(square=15.0, t=3.0)
    assert len(chess_pieces.profile("pawn", 15.0, 3.0)) > 3, "a pawn still stands there"


def test_an_unknown_kind_colour_or_fit_is_refused():
    with pytest.raises(ValueError):
        chess_pieces.profile("dragon", 40.0, 3.0)
    with pytest.raises(ValueError):
        chess_pieces.chess_pieces(kinds=["dragon"])
    with pytest.raises(ValueError):
        chess_pieces.chess_pieces(kinds=[])
    with pytest.raises(ValueError):
        chess_pieces.chess_pieces(colours="three")
    with pytest.raises(ValueError):
        chess_pieces.chess_pieces(fit=-1.0)
    with pytest.raises(ValueError):
        chess_pieces.chess_pieces(fit=2.0)


# ------------------------------------------------------------------ the set

def test_a_set_is_thirty_two_pieces_of_sixty_four_halves():
    made = pieces()
    assert made["count"] == 32
    assert len(made["parts"]) == len(made["cut"]) == 64
    assert len(made["panels"]) == 64
    assert len(made["engrave"]) == 48, "the band of the dark side, split by the slot"
    assert "3 mm" in made["note"], made["note"]
    w, d, h = made["size"]
    assert w > 0.0 and d > 0.0 and h == pytest.approx(chess_pieces.HEIGHTS["king"] * 40.0)


def test_one_colour_has_no_bands_and_two_kinds_only_their_own():
    one = pieces(colours="one", marks=False)
    assert one["count"] == 16 and len(one["parts"]) == 32 and not one["engrave"]
    few = pieces(kinds=["pawn", "king"])
    assert few["count"] == 18 and len(few["parts"]) == 36
    assert pieces(kinds="rook")["count"] == 4, "a string of one kind is that kind alone"
    assert not pieces(marks=False)["engrave"], "and no band when it is left out"


# ------------------------------------------------------------------ in the window

def test_the_chess_pieces_follow_the_game_board_in_the_laser_menu(win):
    labels = menu_labels(win, "Laser and Mill")
    assert labels.index("Chess Pieces") == labels.index("Game Board") + 1


def test_the_command_puts_the_halves_and_the_bands_on_the_layers_in_one_undo_step(win):
    made = pieces()
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    added = win.make_chess_pieces(OPTIONS)
    sheet = win.doc.sheet
    cut, engrave = sheet.default_layer("cut"), sheet.default_layer("engrave")
    assert added
    assert len(added) == len(made["cut"]) + len(made["engrave"])
    assert len([p for p in added if p.layer == cut]) == len(made["cut"]) == 64
    assert len([p for p in added if p.layer == engrave]) == len(made["engrave"]) == 48
    assert len(win.doc.undo_stack) == steps + 1, "the set is not one undo step"
    assert all(p.filled and p.closed for p in added)
    assert all(p in win.sheet_view.selected_paths() for p in added)
    assert "32" in win.hint.text(), win.hint.text()
    win.doc.undo()
    assert win.doc.sheet.paths == before


def test_a_set_of_the_defaults_is_cut_when_the_settings_are_not_asked(win):
    added = win.make_chess_pieces({})
    assert added and len(added) == 64 + 48, "the whole set on the defaults"
    assert "32" in win.hint.text(), win.hint.text()
    win.doc.undo()
    assert not win.doc.sheet.paths, "and it comes off again"


def test_the_set_takes_the_free_place_right_of_the_drawing(win):
    first = win.make_chess_pieces(dict(OPTIONS, kinds=["pawn"]))
    pts = np.vstack([np.asarray(p.pts, dtype=float) for p in first])
    assert float(pts[:, 0].min()) >= 0.0
    second = win.make_chess_pieces(dict(OPTIONS, kinds=["pawn"]))
    pts2 = np.vstack([np.asarray(p.pts, dtype=float) for p in second])
    assert float(pts2[:, 0].min()) > float(pts[:, 0].max()), "the next set goes further right"


def test_a_set_that_cannot_be_made_is_a_clear_text(win):
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    assert win.make_chess_pieces(dict(OPTIONS, square=10.0, t=6.0)) is None
    assert win.doc.sheet.paths == before, "nothing is added when the set fails"
    assert len(win.doc.undo_stack) == steps
    assert "too small" in win.hint.text().lower(), win.hint.text()


def test_an_accepted_dialog_puts_the_set_on_the_worksheet(win, monkeypatch):
    monkeypatch.setattr(app_module.QDialog, "exec", lambda dlg: QDialog.Accepted)
    made = pieces()
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    added = win.chess_pieces_dialog()
    sheet = win.doc.sheet
    cut, engrave = sheet.default_layer("cut"), sheet.default_layer("engrave")
    assert added and len(added) == len(made["cut"]) + len(made["engrave"])
    assert len([p for p in added if p.layer == cut]) == 64
    assert len([p for p in added if p.layer == engrave]) == 48
    assert len(win.doc.undo_stack) == steps + 1
    win.doc.undo()
    assert win.doc.sheet.paths == before


def test_the_dialog_starts_at_the_last_values_and_remembers_the_new_ones(win, monkeypatch):
    seen = []

    def fill(dlg):
        seen.append((dlg.square.value(), dlg.t.value(), dlg.fit.value(),
                     str(dlg.colours.currentData()), dlg.marks.isChecked(),
                     dlg.options()["kinds"]))
        if len(seen) == 1:
            dlg.square.setValue(30.0)
            dlg.colours.setCurrentIndex(1)          # One colour
            dlg.marks.setChecked(False)
            for kind in ("pawn", "rook"):
                dlg.checks[kind].setChecked(False)
            return QDialog.Accepted
        return QDialog.Rejected

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.chess_pieces_dialog()
    assert seen[0] == (pytest.approx(40.0), pytest.approx(3.0), pytest.approx(0.1), "both",
                       True, list(chess_pieces.KINDS))
    assert (win.settings.chesspieces_square, win.settings.chesspieces_colours,
            win.settings.chesspieces_marks) == (30.0, "one", False)
    assert win.settings.chesspieces_kinds == ["knight", "bishop", "queen", "king"]
    s = app_module.Settings()
    assert (s.chesspieces_square, s.chesspieces_colours, s.chesspieces_kinds) == \
        (30.0, "one", ["knight", "bishop", "queen", "king"])
    win.chess_pieces_dialog()
    assert seen[1][0] == pytest.approx(30.0), "the next dialog starts where the last one left off"
    assert seen[1][5] == ["knight", "bishop", "queen", "king"]


def test_the_dialog_says_what_it_will_cut_and_why_it_cannot(win):
    from PySide6.QtWidgets import QDialogButtonBox
    from volura.sheet_dialogs import ChessPiecesDialog
    dlg = ChessPiecesDialog(win)
    assert dlg.info.text() == "261 x 84 mm 32 pieces", dlg.info.text()
    dlg.colours.setCurrentIndex(1)                  # One colour
    QCoreApplication.processEvents()
    assert dlg.info.text() == "261 x 84 mm 16 pieces", dlg.info.text()
    assert not dlg.marks.isEnabled(), "a set of one colour has no dark side"
    dlg.square.setValue(15.0)                       # too small for a queen on a 3 mm sheet
    QCoreApplication.processEvents()
    assert "too small" in dlg.info.text().lower(), dlg.info.text()
    assert not dlg.bb.button(QDialogButtonBox.Ok).isEnabled()
    dlg.square.setValue(40.0)
    QCoreApplication.processEvents()
    assert dlg.bb.button(QDialogButtonBox.Ok).isEnabled(), "and it is cut again when it fits"
    dlg.close()


def test_the_preview_draws_the_set(win):
    from volura.sheet_dialogs import ChessPiecesDialog
    dlg = ChessPiecesDialog(win)
    QCoreApplication.processEvents()
    assert ink(dlg.preview) > 100, "the preview drew nothing"
    dlg.preview.set_view(None)
    QCoreApplication.processEvents()      # an empty set says "no pieces", no crash
    dlg.close()