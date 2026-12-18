"""A project box that fits a KiCad board: the inside around it, standoffs under its holes and
openings in the walls for its connectors.

The boards here are written out by hand as KiCad 8 text and read with `kicad_board.read_board`,
so the tests say what the box sees: a 60 × 40 board with four M3 holes gets an inside of 62 × 42
with a standoff under every hole, a USB_C connector at the left edge gets an opening through the
left wall of the base and nothing else, and a board that only fits turned a quarter comes out
turned. The path of `enclosure.BOARDS` gives exactly what it gave before, and the dialog sizes
the box around the file it reads, or says why a file is no board.

Run with:  python -m pytest tests/test_project_box_kicad.py
"""
import math
import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import manifold3d as mf  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import enclosure, kicad_board, part_dialogs  # noqa: E402
from volura.settings import qsettings  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

#: the box around the 60 × 40 board: 62 × 42 inside, as high as the USB_C connector asks
BOX = dict(length=62.0, width=42.0, height=15.1, wall=2.0, floor=2.0, radius=3.0)
#: the 48-segment circle of a post or a pilot hole
SEG = 48


def pcb(*forms):
    """A KiCad 8 board of `forms`, of 1.6 mm."""
    return ('(kicad_pcb (version 20240331) (generator pcbnew)\n'
            '  (general (thickness 1.6))\n' + "\n".join(forms) + "\n)\n")


def line(x0, y0, x1, y1):
    """A gr_line on Edge.Cuts."""
    return ('  (gr_line (start %g %g) (end %g %g) (stroke (width 0.1) (type default))'
            ' (layer "Edge.Cuts"))' % (x0, y0, x1, y1))


def rect(x0, y0, x1, y1):
    """The four lines of a rectangle from (x0, y0) to (x1, y1)."""
    return [line(x0, y0, x1, y0), line(x1, y0, x1, y1), line(x1, y1, x0, y1),
            line(x0, y1, x0, y0)]


def hole(x, y, ref, drill=3.2):
    """A footprint of a mounting hole: one np_thru_hole pad of `drill`."""
    return ('  (footprint "MountingHole:MountingHole_3.2mm_M3"\n'
            '    (layer "F.Cu") (at %g %g 0)\n'
            '    (property "Reference" "%s")\n'
            '    (pad "" np_thru_hole circle (at 0 0) (size %g %g) (drill %g)'
            ' (layers "*.Cu" "*.Mask"))\n'
            '  )' % (x, y, ref, drill, drill, drill))


def usb_left():
    """A USB_C connector J1 at the left edge of the board: its courtyard hangs over the
    outline, as a connector that goes out of the box does."""
    lines = "".join('    (fp_line (start %g %g) (end %g %g) (layer "F.CrtYd") (width 0.05))\n'
                    % (x0, y0, x1, y1) for x0, y0, x1, y1 in
                    [(-2, -8, -2, 8), (5, -8, 5, 8), (-2, -8, 5, -8), (-2, 8, 5, 8)])
    return ('  (footprint "Connector_USB:USB_C" (layer "F.Cu") (at 0 20 0)\n'
            '    (property "Reference" "J1")\n%s  )' % lines)


def board_file(tmp_path, with_usb=False, name="board.kicad_pcb"):
    """The 60 × 40 board with four M3 holes 3.5 mm from the corners, written to tmp_path."""
    forms = rect(0, 0, 60, 40)
    forms += [hole(3.5, 3.5, "H1"), hole(56.5, 3.5, "H2"),
              hole(3.5, 36.5, "H3"), hole(56.5, 36.5, "H4")]
    if with_usb:
        forms.append(usb_left())
    path = tmp_path / name
    path.write_text(pcb(*forms), encoding="utf-8")
    return str(path)


def common(a, b):
    return mf.Manifold.batch_boolean([a, b], mf.OpType.Intersect).volume()


def probe(x, y, z, r, h=1.0):
    return mf.Manifold.cylinder(h, r, r, 24).translate((x, y, z))


def cube(x, y, z, size=0.6):
    return mf.Manifold.cube([size, size, size]).translate((x - 0.5 * size,
                                                           y - 0.5 * size, z - 0.5 * size))


def ring(x, y, z, r_post, r_pilot):
    """The ring of plastic around a pilot hole: what a standoff is."""
    return (probe(x, y, z, 0.5 * (r_post + r_pilot))
            - probe(x, y, z - 1.0, r_pilot + 0.05, 3.0))


def disc(r):
    """The area of the 48-segment polygon a post or a pilot hole is cut with."""
    return 0.5 * SEG * r * r * math.sin(2.0 * math.pi / SEG)


def pump_until(predicate, timeout_ms=15000):
    """Spin the event loop until `predicate()` holds or the time is up; returns its value."""
    deadline = time.monotonic() + timeout_ms / 1000.0
    while not predicate() and time.monotonic() < deadline:
        _app.processEvents()
        time.sleep(0.005)
    return predicate()


@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()
    yield w
    w.doc.dirty = False
    w.close()


# ------------------------------------------------------------------ the size of the box

def test_board_box_size_gives_the_board_with_a_gap_on_every_side(tmp_path):
    board = kicad_board.read_board(board_file(tmp_path))
    size = enclosure.board_box_size(board)
    assert (size["length"], size["width"]) == (pytest.approx(62.0), pytest.approx(42.0))
    # 5 mm of standoffs + 1.6 of board + 5 mm of room = 11.6, and never lower than 15
    assert size["height"] == pytest.approx(15.0)
    with_usb = kicad_board.read_board(board_file(tmp_path, with_usb=True, name="usb.kicad_pcb"))
    assert enclosure.board_box_size(with_usb)["height"] == pytest.approx(15.1)
    assert enclosure.board_box_size(with_usb, gap=2.0)["length"] == pytest.approx(64.0)
    assert enclosure.board_box_size(with_usb, height=20.0)["height"] == pytest.approx(20.0)


# ------------------------------------------------------------------ the standoffs

def test_a_standoff_with_a_pilot_hole_under_every_mounting_hole(tmp_path):
    board = kicad_board.read_board(board_file(tmp_path))
    base, _lid = enclosure.project_box(**BOX, board=board, board_height=5.0)
    r_post, r_pilot = 0.5 * enclosure.POST_OVER_SCREW * 3.0, 0.5 * enclosure.PILOT_OVER_SCREW * 3.0
    z = BOX["floor"] + 2.5                    # halfway up the standoffs
    places = enclosure.board_places(board, BOX["length"], BOX["width"])
    assert sorted(places) == sorted([(-26.5, -16.5), (-26.5, 16.5),
                                     (26.5, -16.5), (26.5, 16.5)])
    for x, y in places:
        assert common(base, ring(x, y, z, r_post, r_pilot)) == pytest.approx(ring(x, y, z,
                r_post, r_pilot).volume(), rel=1e-3), f"no standoff at {x:.1f}, {y:.1f}"
        assert common(base, probe(x, y, z, 0.8 * r_pilot)) == pytest.approx(0.0, abs=1e-6), \
            "the pilot hole is not empty"
        above = probe(x, y, BOX["floor"] + 5.5, r_post)
        assert common(base, above) == pytest.approx(0.0, abs=1e-6), "the standoff is too high"


def test_a_board_that_only_fits_turned_a_quarter(tmp_path):
    board = kicad_board.read_board(board_file(tmp_path, with_usb=True))
    turned = enclosure.board_places(board, 45.0, 65.0)
    assert sorted(turned) == sorted([(16.5, -26.5), (16.5, 26.5),
                                     (-16.5, -26.5), (-16.5, 26.5)])
    base, _lid = enclosure.project_box(length=45.0, width=65.0, height=20.0, wall=2.0,
                                       floor=2.0, radius=3.0, board=board, board_height=5.0)
    r_post, r_pilot = 0.5 * enclosure.POST_OVER_SCREW * 3.0, 0.5 * enclosure.PILOT_OVER_SCREW * 3.0
    x, y = -16.5, -26.5                       # a hole of the board, turned with it
    assert common(base, ring(x, y, 4.5, r_post, r_pilot)) > 0.0
    # the connector on the left of the board comes out on the bottom of the box
    assert [op["side"] for op in enclosure.connector_openings(board, 45.0, 65.0, 5.0, 2.0)] \
        == ["bottom"]


def test_every_hole_picks_its_own_screw(tmp_path):
    forms = rect(0, 0, 60, 40)
    forms += [hole(3.5, 3.5, "H1"), hole(56.5, 3.5, "H2", drill=2.2),
              hole(30, 20, "H3", drill=4.2), hole(45, 30, "H4")]
    path = tmp_path / "mixed.kicad_pcb"
    path.write_text(pcb(*forms), encoding="utf-8")
    board = kicad_board.read_board(str(path))
    base, _lid = enclosure.project_box(**BOX, board=board, board_height=5.0)
    z = BOX["floor"] + 2.5
    places = enclosure.board_places(board, BOX["length"], BOX["width"])
    assert len(places) == 4
    for (x, y, d), (px, py) in zip(board.holes, places):
        nominal = {2.2: 2.0, 3.2: 3.0, 4.2: 4.0}[d]
        r_post = 0.5 * enclosure.POST_OVER_SCREW * nominal
        r_pilot = 0.5 * enclosure.PILOT_OVER_SCREW * nominal
        own = ring(px, py, z, r_post, r_pilot)
        assert common(base, own) == pytest.approx(own.volume(), rel=1e-3), \
            f"no M{nominal:g} standoff at {px:.1f}, {py:.1f}"
        # no plastic just outside the post of this screw: it is not wider than it needs to be
        outside = probe(px, py, z, r_post + 0.4) - probe(px, py, z, r_post + 0.1)
        assert common(base, outside) == pytest.approx(0.0, abs=1e-6), \
            "the standoff is wider than its screw"


def test_a_board_without_holes_or_connectors_gets_a_plain_floor(tmp_path):
    path = tmp_path / "bare.kicad_pcb"
    path.write_text(pcb(*rect(0, 0, 60, 40)), encoding="utf-8")
    board = kicad_board.read_board(str(path))
    base, _lid = enclosure.project_box(**BOX, board=board, board_height=5.0)
    plain, _ = enclosure.project_box(**BOX)
    assert base.volume() == pytest.approx(plain.volume())
    assert enclosure.connector_openings(board, BOX["length"], BOX["width"], 5.0, BOX["floor"]) \
        == []
    assert enclosure.board_box_size(board)["height"] == pytest.approx(15.0)


def test_a_board_that_fits_neither_way_is_refused(tmp_path):
    board = kicad_board.read_board(board_file(tmp_path))
    with pytest.raises(ValueError):
        enclosure.project_box(length=50.0, width=30.0, height=20.0, board=board)


# ------------------------------------------------------------------ the connector openings

def test_the_left_wall_has_an_opening_for_the_usb_connector(tmp_path):
    board = kicad_board.read_board(board_file(tmp_path, with_usb=True))
    base, _lid = enclosure.project_box(**BOX, board=board, board_height=5.0)
    ops = enclosure.connector_openings(board, BOX["length"], BOX["width"], 5.0, BOX["floor"])
    assert len(ops) == 1 and ops[0]["kind"] == "USB_C" and ops[0]["side"] == "left"
    op = ops[0]
    assert op["note"] == "" and op["z0"] == pytest.approx(8.1) and op["z1"] == pytest.approx(13.1)
    z = 0.5 * (op["z0"] + op["z1"])
    # the middle of the opening is air in the wall; the wall next to it is still there
    assert common(base, cube(-32.0, 0.0, z)) == pytest.approx(0.0, abs=1e-6)
    assert common(base, cube(-32.0, 10.5, z)) == pytest.approx(0.6 ** 3, rel=1e-3)
    assert common(base, cube(32.0, 0.0, z)) == pytest.approx(0.6 ** 3, rel=1e-3)


def test_an_opening_above_the_lip_is_lowered_with_a_note(tmp_path):
    board = kicad_board.read_board(board_file(tmp_path, with_usb=True))
    ops = enclosure.connector_openings(board, BOX["length"], BOX["width"], 5.0, BOX["floor"],
                                       height=12.0, lip=3.0)
    # the lip comes down at 2 + 12 − 3 = 11, below the top of the opening
    assert ops[0]["z1"] == pytest.approx(11.0) and ops[0]["z0"] == pytest.approx(8.1)
    assert "lowered" in ops[0]["note"] and "USB_C" in ops[0]["note"]
    # a connector on the back of the board stays below the board
    below = enclosure.connector_openings(
        kicad_board.read_board(pcb(*rect(0, 0, 60, 40), usb_left().replace('"F.CrtYd"',
                                                              '"B.CrtYd"').replace(
                                                              '"F.Cu"', '"B.Cu"'))),
        BOX["length"], BOX["width"], 5.0, BOX["floor"])
    assert below[0]["z1"] == pytest.approx(BOX["floor"] + 5.0)
    assert below[0]["z0"] == pytest.approx(BOX["floor"] + 5.0 - 3.5)


def test_base_and_lid_stay_single_valid_manifolds(tmp_path):
    board = kicad_board.read_board(board_file(tmp_path, with_usb=True))
    base, lid = enclosure.project_box(**BOX, board=board, board_height=5.0)
    assert base.status() == mf.Error.NoError and not base.is_empty()
    assert lid.status() == mf.Error.NoError and not lid.is_empty()
    assert base.genus() == 1, "the opening in the wall is not one clean cut"
    plain, _ = enclosure.project_box(**BOX)
    assert base.volume() > plain.volume(), "the standoffs and the opening are not in the base"


def test_the_boards_path_gives_what_it_gave_before():
    box = dict(length=95.0, width=65.0, height=30.0, wall=2.0, floor=2.0, radius=3.0)
    plain = enclosure.project_box(**box)[0].volume()
    with_board = enclosure.project_box(**box, board="Raspberry Pi 4 / 5", board_height=6.0)[0]
    standoff = 4.0 * (disc(0.5 * enclosure.POST_OVER_SCREW * 2.5) * 6.0
                      - disc(0.5 * enclosure.PILOT_OVER_SCREW * 2.5) * 5.0)
    assert with_board.volume() - plain == pytest.approx(standoff, rel=1e-6)


# ------------------------------------------------------------------ the dialog

def test_the_dialog_sizes_the_box_around_a_kicad_board(win, monkeypatch, tmp_path):
    path = board_file(tmp_path, with_usb=True)
    monkeypatch.setattr(part_dialogs.QFileDialog, "getOpenFileName",
                        lambda *a, **k: (path, ""))
    dlg = part_dialogs.ProjectBoxDialog(win)
    dlg.kicad.click()
    assert dlg.board.currentData() == path
    assert dlg.board.currentText() == "board.kicad_pcb"
    assert (dlg.length.value(), dlg.width.value(), dlg.height.value()) == \
        (pytest.approx(62.0), pytest.approx(42.0), pytest.approx(15.1))
    assert "60 × 40 mm" in dlg.info.text() and "4 mounting holes" in dlg.info.text()
    assert "1 connectors at the edge" in dlg.info.text()
    assert dlg.options()["kicad"] == path and dlg.options()["board"] == ""
    monkeypatch.setattr(app_module.QDialog, "exec", lambda d: QDialog.Accepted)
    win.settings.project_box_kicad = path      # the pick above, as the dialog would remember it
    win.project_box_dialog()
    assert win.settings.project_box_kicad == path
    assert win.settings.box3d_board == ""
    assert pump_until(lambda: len(win.doc.groups) == 2), "no box in the model"
    base = win.doc.groups[0].ents.to_manifold()
    plain = enclosure.project_box(**BOX)[0]
    assert base.volume() > plain.volume() + 100.0, "the standoffs are not in the box"
    win.settings.project_box_kicad = ""
    win.settings.save()


def test_a_broken_file_says_why_and_changes_nothing(win, monkeypatch, tmp_path):
    bad = tmp_path / "broken.kicad_pcb"
    bad.write_text("dit is geen KiCad-bestand", encoding="utf-8")
    monkeypatch.setattr(part_dialogs.QFileDialog, "getOpenFileName",
                        lambda *a, **k: (str(bad), ""))
    dlg = part_dialogs.ProjectBoxDialog(win)
    before = (dlg.length.value(), dlg.width.value(), dlg.height.value(), dlg.board.count())
    dlg.kicad.click()
    assert "not a KiCad board file" in dlg.info.text()
    assert (dlg.length.value(), dlg.width.value(), dlg.height.value(), dlg.board.count()) == before
    assert dlg.board.findData(str(bad)) < 0


def test_the_dialog_starts_at_the_kicad_board_it_remembered(win, tmp_path):
    path = board_file(tmp_path, name="remembered.kicad_pcb")
    win.settings.project_box_kicad = path
    dlg = part_dialogs.ProjectBoxDialog(win)
    assert dlg.board.currentData() == path
    assert dlg.board.currentText() == "remembered.kicad_pcb"
    assert "4 mounting holes" in dlg.info.text()
    # switching to another board takes the line away again
    dlg.board.setCurrentIndex(dlg.board.findData("Raspberry Pi 4 / 5"))
    assert dlg.info.text() == ""
    win.settings.project_box_kicad = ""
    win.settings.save()


def test_a_kicad_path_that_no_longer_exists_falls_back_silently(win, tmp_path):
    q = qsettings()
    gone = str(tmp_path / "gone.kicad_pcb")
    q.setValue("project_box_kicad", gone)
    q.sync()
    try:
        assert app_module.Settings().project_box_kicad == ""
    finally:
        q.remove("project_box_kicad")
        q.sync()
    broken = tmp_path / "broken.kicad_pcb"
    broken.write_text("geen bord", encoding="utf-8")
    win.settings.project_box_kicad = str(broken)
    dlg = part_dialogs.ProjectBoxDialog(win)
    assert dlg.board.currentData() == "" and dlg.info.text() == ""
    win.settings.project_box_kicad = ""
    win.settings.save()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))