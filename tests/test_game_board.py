"""Game Board: a chess, draughts or backgammon board for the laser.

`volura.game_board` draws a board as data: the outline to cut, the dark squares and the
points as fills, the frame, the light points and the rings of the pieces as lines, and
the discs of both sides beside the board. The window puts the three kinds of loops on
the cut, raster and engrave layers in one undo step.

These tests (Qt offscreen) measure the boards and the pieces, the refusals (a square
outside its range, a backgammon board too small for its bar, coordinates in a border
that is too narrow) and the place in the interface (the Laser and Mill menu next to
Clock Face, the dialog that remembers its settings, the layers in one undo step).

Run with:  python -m pytest tests/test_game_board.py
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
from volura import fonts, game_board  # noqa: E402
from volura.vector2d import polygon_area  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

CHESS = {"square": 40.0, "border": 15.0, "radius": 3.0, "coords": False}
OPTIONS = {"kind": "chess", "square": 40.0, "width": 500.0, "height": 400.0, "bar": 30.0,
           "border": 15.0, "radius": 3.0, "coords": False, "pieces": True, "diameter": 0.0}


def chess_board(**over):
    """A chess board from the settings of `CHESS`, with `over` on top."""
    o = dict(CHESS)
    o.update(over)
    return game_board.chess(**o)


def board(**over):
    """A board from the dialog options of `OPTIONS`, with `over` on top."""
    o = dict(OPTIONS)
    o.update(over)
    return game_board.board(o["kind"], square=o["square"], width=o["width"], height=o["height"],
                            bar=o["bar"], border=o["border"], radius=o["radius"],
                            coords=o["coords"], pieces=o["pieces"], diameter=o["diameter"])


def need_fonts():
    if not fonts.has_fonts():
        pytest.skip("this system has no fonts, so there are no letters to test")


def ink(widget):
    """How many pixels of a widget are not white: what its paintEvent drew."""
    img = widget.grab().toImage().convertToFormat(QImage.Format_ARGB32)
    a = np.frombuffer(img.bits(), dtype=np.uint8).reshape(img.height(), img.width(), 4)
    return int(np.count_nonzero(a[:, :, :3].min(axis=2) < 200))


def centres(loops):
    """The centre of every loop."""
    return [0.5 * (np.asarray(q, dtype=float).min(axis=0)
                   + np.asarray(q, dtype=float).max(axis=0)) for q in loops]


@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()            # handle the deferred initial view now
    w.resize(900, 600)
    w.settings.board_kind = "chess"
    w.settings.board_square = 40.0
    w.settings.board_width = 500.0
    w.settings.board_height = 400.0
    w.settings.board_bar = 30.0
    w.settings.board_border = 15.0
    w.settings.board_radius = 3.0
    w.settings.board_coords = False
    w.settings.board_pieces = True
    w.settings.board_diameter = 0.0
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


# ------------------------------------------------------------------ chess and draughts

def test_a_chess_board_has_thirty_two_dark_squares_with_a1_dark_and_h1_light():
    made = chess_board()
    size = 8.0 * CHESS["square"] + 2.0 * CHESS["border"]
    assert made["size"] == (size, size)
    squares = made["engrave_fill"]
    assert len(squares) == 32
    assert all(len(q) == 4 and polygon_area(q) > 0 for q in squares), \
        "every dark square is a closed square, counter-clockwise"
    assert any(np.allclose(q.min(axis=0), [CHESS["border"], CHESS["border"]]) for q in squares), \
        "a1 is dark"
    assert not any(np.allclose(q.min(axis=0), [CHESS["border"] + 7.0 * CHESS["square"],
                                               CHESS["border"]]) for q in squares), "h1 is light"


def test_the_outline_of_a_chess_board_is_the_board_with_its_border():
    made = chess_board()
    size = 8.0 * CHESS["square"] + 2.0 * CHESS["border"]
    outline = made["cut"][0]
    assert np.allclose(outline.min(axis=0), [0.0, 0.0])
    assert np.allclose(outline.max(axis=0), [size, size])
    assert len(made["engrave_line"]) == 1, "one frame around the playing area"
    frame = made["engrave_line"][0]
    assert np.allclose(frame.min(axis=0), [CHESS["border"], CHESS["border"]])
    assert np.allclose(frame.max(axis=0), [size - CHESS["border"], size - CHESS["border"]])


def test_the_coordinates_sixteen_labels_lie_in_the_border():
    need_fonts()
    made = chess_board(coords=True)
    size = 8.0 * CHESS["square"] + 2.0 * CHESS["border"]
    placed = game_board.coord_placements(CHESS["square"], CHESS["border"])
    assert len(placed) == 16, "eight files and eight ranks"
    letters = [L for loops, _box in placed for L in loops]
    plain = game_board.chess(**CHESS)["engrave_fill"]
    assert made["engrave_fill"][:32] and len(made["engrave_fill"]) == len(plain) + len(letters)
    assert all(np.allclose(a, b) for a, b in zip(made["engrave_fill"][:32], plain)), \
        "the dark squares come first"
    # the labels are fills like the dark squares, in the border (not compared point by
    # point: the outlines of a font differ a hair from one platform to another)
    edge = CHESS["border"]
    for loop in made["engrave_fill"][32:]:
        hi = np.asarray(loop).max(axis=0)
        assert hi[1] <= edge + 1e-6 or hi[0] <= edge + 1e-6, "a label lies in the border"
    for _loops, box in placed:
        assert 0.0 <= box[0] and box[2] <= size and 0.0 <= box[1] and box[3] <= size, \
            f"{box} is inside the outline"
        assert box[3] <= CHESS["border"] + 1e-6 or box[2] <= CHESS["border"] + 1e-6, \
            f"{box} lies outside the playing area"


def test_coordinates_need_a_border_of_six_millimetres():
    with pytest.raises(ValueError):
        game_board.chess(square=40.0, border=4.0, coords=True)
    game_board.chess(square=40.0, border=4.0, coords=False)
    game_board.chess(square=40.0, border=6.0, coords=True)


def test_a_draughts_board_is_ten_by_ten_with_fifty_dark_squares():
    made = game_board.draughts(square=35.0, border=12.0, radius=3.0)
    size = 10.0 * 35.0 + 2.0 * 12.0
    assert made["size"] == (size, size)
    assert len(made["engrave_fill"]) == 50
    assert len(made["engrave_line"]) == 1
    assert any(np.allclose(q.min(axis=0), [12.0, 12.0]) for q in made["engrave_fill"]), \
        "the bottom-left square is dark"
    assert np.allclose(made["cut"][0].max(axis=0), [size, size])


# ------------------------------------------------------------------ backgammon

def points(made):
    """The 24 points of a backgammon board: their loops and whether they are dark."""
    return ([(q, True) for q in made["engrave_fill"]]
            + [(q, False) for q in made["engrave_line"] if len(q) == 3])


def test_a_backgammon_board_has_twenty_four_points_of_two_kinds():
    made = game_board.backgammon()
    ps = points(made)
    assert len(ps) == 24
    assert sum(1 for _q, dark in ps if dark) == 12, "the dark points are fills"
    assert len(made["engrave_line"]) == 13, "the light points and the bar"
    assert len(made["engrave_fill"]) == 12
    assert all(len(q) == 3 and polygon_area(q) > 0 for q, _dark in ps), "every point is a triangle"


def test_the_points_of_a_backgammon_board_stay_in_the_field_and_off_the_bar():
    width, height, border, bar = 500.0, 400.0, 15.0, 30.0
    made = game_board.backgammon(width, height, border, bar, radius=3.0)
    for q, _dark in points(made):
        lo, hi = np.asarray(q, dtype=float).min(axis=0), np.asarray(q, dtype=float).max(axis=0)
        assert lo[0] >= border - 1e-6 and hi[0] <= width - border + 1e-6, "inside the field"
        assert lo[1] >= border - 1e-6 and hi[1] <= height - border + 1e-6, "inside the field"
        assert hi[0] <= width * 0.5 - bar * 0.5 + 1e-6 or lo[0] >= width * 0.5 + bar * 0.5 - 1e-6, \
            "not over the bar"
    bar_loop = made["engrave_line"][-1]
    assert np.allclose(bar_loop.min(axis=0), [width * 0.5 - bar * 0.5, border])
    assert np.allclose(bar_loop.max(axis=0), [width * 0.5 + bar * 0.5, height - border])


def test_the_points_of_the_top_row_point_down_and_the_bottom_row_up():
    height = 400.0
    made = game_board.backgammon(height=height)
    point_h = 0.4 * (height - 2.0 * 15.0)
    up = down = 0
    for q, _dark in points(made):
        q = np.asarray(q, dtype=float)
        if np.allclose(q[:, 1].max(), height - 15.0):          # the base is on top
            assert q[:, 1].min() == pytest.approx(height - 15.0 - point_h)
            down += 1
        else:
            assert np.allclose(q[:, 1].min(), 15.0)             # the base is at the bottom
            assert q[:, 1].max() == pytest.approx(15.0 + point_h)
            up += 1
    assert (up, down) == (12, 12)


# ------------------------------------------------------------------ the pieces

def test_the_pieces_of_every_game_are_cut_and_the_second_side_wears_a_ring():
    chess = game_board.pieces("chess", 32.0, board_w=350.0, board_h=350.0)
    assert len(chess["cut"]) == 32 and len(chess["engrave_line"]) == 16
    assert len(game_board.pieces("draughts", 28.0)["cut"]) == 40
    assert len(game_board.pieces("draughts", 28.0)["engrave_line"]) == 20
    back = game_board.pieces("backgammon", 33.0)
    assert len(back["cut"]) == 30 and len(back["engrave_line"]) == 15
    plain = game_board.pieces("chess", 32.0, symbol=False)
    assert len(plain["cut"]) == 32 and plain["engrave_line"] == [] and plain["engrave_fill"] == []


def test_the_pieces_of_chess_carry_the_letter_of_their_piece():
    need_fonts()
    made = game_board.pieces("chess", 32.0, board_w=350.0, board_h=350.0)
    letters = made["engrave_fill"]
    assert len(letters) >= 32, "one letter per disc, and a letter has its hole in it"
    for disc in made["cut"]:
        d = np.asarray(disc, dtype=float)
        c = 0.5 * (d.min(axis=0) + d.max(axis=0))
        assert any(np.all(np.asarray(L, dtype=float).min(axis=0) <= c)
                   and np.all(np.asarray(L, dtype=float).max(axis=0) >= c)
                   for L in letters), f"no letter in the middle of {c}"


def test_no_disc_touches_the_board_or_another_disc():
    for kind, count, square in (("chess", 32, 40.0), ("draughts", 40, 35.0)):
        made = board(kind=kind, square=square, border=15.0, pieces=True, diameter=0.0)
        bw, bh = game_board.board(kind, square=square, border=15.0)["size"]
        discs = made["cut"][1:]
        assert len(discs) == count
        r = 0.4 * square
        at = centres(discs)
        assert min(c[0] for c in at) - r >= bw + 3.0 - 1e-6, "a gap to the board"
        for i in range(count):
            for j in range(i + 1, count):
                assert np.hypot(*(at[i] - at[j])) >= 2.0 * r - 1e-6, f"discs {i} and {j} overlap"
        for c in at:
            assert c[1] - r >= -1e-6 and c[1] + r <= bh + 1e-6, "above and below the board"
        assert made["size"][0] >= bw and made["size"][1] >= bh


def test_the_default_diameter_is_a_fifth_of_the_square_or_of_a_point():
    assert game_board.default_diameter("chess", square=40.0) == pytest.approx(32.0)
    assert game_board.default_diameter("draughts", square=35.0) == pytest.approx(28.0)
    assert game_board.default_diameter("backgammon", width=500.0, border=15.0,
                                       bar=30.0) == pytest.approx(0.9 * 440.0 / 12.0)
    made = game_board.board("backgammon", pieces=True, diameter=0.0)
    want = game_board.default_diameter("backgammon")
    for disc in made["cut"][1:]:
        d = np.asarray(disc, dtype=float)
        assert (d.max(axis=0) - d.min(axis=0)).max() == pytest.approx(want, abs=0.1)


# ------------------------------------------------------------------ what is refused

def test_a_square_outside_its_range_or_a_negative_border_is_refused():
    with pytest.raises(ValueError):
        game_board.chess(square=5.0)
    with pytest.raises(ValueError):
        game_board.chess(square=101.0)
    with pytest.raises(ValueError):
        game_board.draughts(border=-1.0)
    game_board.chess(square=10.0)
    game_board.chess(square=100.0)
    with pytest.raises(ValueError):
        game_board.board("poker")
    with pytest.raises(ValueError):
        game_board.pieces("poker", 30.0)
    with pytest.raises(ValueError):
        game_board.pieces("chess", 0.0)


def test_a_backgammon_board_too_small_for_its_bar_is_refused():
    with pytest.raises(ValueError, match="150"):
        game_board.backgammon(width=150.0)
    with pytest.raises(ValueError):
        game_board.backgammon(width=500.0, height=30.0, border=15.0)
    game_board.backgammon(width=160.0, border=5.0, bar=10.0)     # points of 10 mm


# ------------------------------------------------------------------ in the window

def test_the_game_board_follows_the_advent_calendar_in_the_laser_menu(win):
    labels = menu_labels(win, "Laser and Mill")
    assert labels.index("Advent Calendar") == labels.index("Perpetual Calendar") + 1
    assert labels.index("Game Board") == labels.index("Advent Calendar") + 1


def test_the_command_puts_the_board_and_the_pieces_on_the_layers_in_one_undo_step(win):
    made = board()
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    added = win.make_game_board(OPTIONS)
    sheet = win.doc.sheet
    cut, raster = sheet.default_layer("cut"), sheet.default_layer("raster")
    assert added
    assert len(added) == (len(made["cut"]) + len(made["engrave_fill"])
                          + len(made["engrave_line"])), "every loop of the board is on a layer"
    assert len(win.doc.undo_stack) == steps + 1, "the board is not one undo step"
    on = lambda name: [p for p in added if p.layer == name]  # noqa: E731
    assert len(on(cut)) == len(made["cut"]) == 33, "the outline and the 32 discs"
    squares = [p for p in on(raster) if len(p.pts) == 4]
    assert len(squares) == 32, "the 32 dark squares as fills"
    assert all(p.filled and p.closed for p in added)
    assert all(p in win.sheet_view.selected_paths() for p in added)
    assert "350" in win.hint.text()
    win.doc.undo()
    assert win.doc.sheet.paths == before


def test_the_board_takes_the_free_place_right_of_the_drawing(win):
    o = dict(OPTIONS, pieces=False)
    first = win.make_game_board(o)
    pts = np.vstack([np.asarray(p.pts, dtype=float) for p in first])
    assert np.allclose(pts.min(axis=0), [0.0, 0.0]), "on an empty sheet it starts in the corner"
    second = win.make_game_board(o)
    pts2 = np.vstack([np.asarray(p.pts, dtype=float) for p in second])
    assert float(pts2[:, 0].min()) > float(pts[:, 0].max()), "the next board goes further right"
    assert float(pts2[:, 1].min()) >= 0.0


def test_a_sheet_without_a_raster_layer_gets_a_layer_of_its_own(win):
    sheet = win.doc.sheet
    sheet.remove_layer(sheet.default_layer("raster"), move_paths=True)
    added = win.make_game_board(dict(OPTIONS, pieces=False, coords=False))
    layer = sheet.layers.get("Board fill")
    assert layer is not None and layer.op == "raster", "the fills have a raster layer to burn on"
    assert len([p for p in added if p.layer == "Board fill"]) == 32, "the 32 dark squares"
    assert len([p for p in added if p.layer == sheet.default_layer("cut")]) == 1, "the outline"
    assert len([p for p in added if p.layer == sheet.default_layer("engrave")]) == 1, "the frame"


def test_a_board_that_cannot_be_made_is_a_clear_text(win):
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    assert win.make_game_board(dict(OPTIONS, kind="backgammon", width=150.0)) is None
    assert win.doc.sheet.paths == before, "nothing is added when the board fails"
    assert len(win.doc.undo_stack) == steps
    assert "150" in win.hint.text()


def test_an_accepted_dialog_puts_the_board_on_the_worksheet(win, monkeypatch):
    monkeypatch.setattr(app_module.QDialog, "exec", lambda dlg: QDialog.Accepted)
    made = board()
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    added = win.game_board_dialog()
    sheet = win.doc.sheet
    cut, raster = sheet.default_layer("cut"), sheet.default_layer("raster")
    assert added and len(added) == (len(made["cut"]) + len(made["engrave_fill"])
                                    + len(made["engrave_line"]))
    assert len([p for p in added if p.layer == cut]) == 33, "the outline and the discs"
    assert len([p for p in added if p.layer == raster and len(p.pts) == 4]) == 32, \
        "the dark squares"
    assert len(win.doc.undo_stack) == steps + 1
    win.doc.undo()
    assert win.doc.sheet.paths == before


def test_the_dialog_starts_at_the_last_values_and_remembers_the_new_ones(win, monkeypatch):
    seen = []

    def fill(dlg):
        seen.append((dlg._kind(), dlg.square.value(), dlg.border.value(), dlg.coords.isChecked(),
                     dlg.pieces.isChecked(), dlg.diameter.specialValueText()))
        if len(seen) == 1:
            dlg.game.setCurrentIndex(2)          # Backgammon
            dlg.square.setValue(30.0)
            dlg.border.setValue(20.0)
            dlg.pieces.setChecked(False)
            return QDialog.Accepted
        return QDialog.Rejected

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.game_board_dialog()
    assert seen[0] == ("chess", pytest.approx(40.0), pytest.approx(15.0), False, True,
                       "Automatic")
    assert (win.settings.board_kind, win.settings.board_square, win.settings.board_border) == \
        ("backgammon", 30.0, 20.0)
    assert win.settings.board_pieces is False
    s = app_module.Settings()
    assert (s.board_kind, s.board_square, s.board_pieces) == ("backgammon", 30.0, False)
    win.game_board_dialog()
    assert seen[1] == ("backgammon", pytest.approx(30.0), pytest.approx(20.0), False, False,
                       "Automatic"), "the next dialog starts where the last one left off"


def test_the_dialog_says_what_it_will_cut_and_why_it_cannot(win):
    from PySide6.QtWidgets import QDialogButtonBox
    from volura.sheet_dialogs import GameBoardDialog
    dlg = GameBoardDialog(win)
    assert dlg.info.text() == "490 x 350 mm 32 pieces", dlg.info.text()
    dlg.pieces.setChecked(False)
    QCoreApplication.processEvents()
    assert dlg.info.text() == "350 x 350 mm"
    dlg.game.setCurrentIndex(2)                   # Backgammon
    dlg.width.setValue(150.0)                     # too narrow for a bar and its points
    QCoreApplication.processEvents()
    assert "backgammon" in dlg.info.text().lower(), dlg.info.text()
    assert not dlg.bb.button(QDialogButtonBox.Ok).isEnabled()
    dlg.width.setValue(500.0)
    QCoreApplication.processEvents()
    assert dlg.bb.button(QDialogButtonBox.Ok).isEnabled(), "and it is cut again when it fits"
    dlg.close()


def test_the_preview_draws_the_board(win):
    from volura.sheet_dialogs import GameBoardDialog
    dlg = GameBoardDialog(win)
    dlg.game.setCurrentIndex(2)                   # Backgammon
    QCoreApplication.processEvents()
    assert ink(dlg.preview) > 100, "the preview drew nothing"
    dlg.preview.set_board(None)
    QCoreApplication.processEvents()      # an empty board says "no cut lines", no crash
    dlg.close()

def test_a_point_and_the_point_facing_it_differ_in_colour():
    made = game_board.backgammon()
    dark_x = sorted(round(float(np.asarray(q)[:, 0].min()), 6) for q in made["engrave_fill"]
                    if float(np.asarray(q)[:, 1].min()) < 200.0)
    top_x = sorted(round(float(np.asarray(q)[:, 0].min()), 6) for q in made["engrave_fill"]
                   if float(np.asarray(q)[:, 1].min()) >= 200.0)
    assert len(dark_x) == 6 and len(top_x) == 6
    assert not set(dark_x) & set(top_x), "a dark point faces a light one"
