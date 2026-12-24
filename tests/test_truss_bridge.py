"""Truss bridges: a bridge of flat plywood parts for the laser to build and load-test.

`volura.truss_bridge` draws a bridge that spans a distance between two supports: two side
frames of bars - Warren, Pratt or Howe - with the openings of the truss cut clean through,
cross beams that slide into slots of the chords and a deck that lies on the bottom beams.
These tests measure the frames, the beams and the deck, the cross-laps, the bridge in 3D,
what it refuses, and the command end to end: the dialog, the parts on the worksheet in one
undo step, the bridge in the model and the settings that come back.

Run with:  python -m pytest tests/test_truss_bridge.py
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import manifold3d as mf  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication, QLocale  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QMenu  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import boxgen, truss_bridge  # noqa: E402
from volura.sheet_dialogs import TrussBridgeDialog  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

SPAN = 300.0
HEIGHT = 60.0
BAYS = 6
MEMBER = 6.0
WIDTH = 80.0
T = 3.0
FIT = 0.1
BAY = SPAN / BAYS


@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()            # handle the deferred initial view now
    w.resize(900, 600)
    w.settings.trussbridge_kind = "warren"
    w.settings.trussbridge_span = SPAN
    w.settings.trussbridge_height = HEIGHT
    w.settings.trussbridge_bays = BAYS
    w.settings.trussbridge_member = MEMBER
    w.settings.trussbridge_width = WIDTH
    w.settings.trussbridge_t = T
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


def bridge(**kw):
    """A bridge of the defaults above, unless a test says otherwise."""
    kw.setdefault("span", SPAN)
    kw.setdefault("height", HEIGHT)
    kw.setdefault("bays", BAYS)
    kw.setdefault("member", MEMBER)
    kw.setdefault("width", WIDTH)
    kw.setdefault("t", T)
    return truss_bridge.truss_bridge(**kw)


def of_kind(made, kind):
    """The panels of one kind, in the order of the bridge."""
    return [p for p in made["panels"] if str(p.name) == kind]


def placed(panel):
    """The contour of a panel in the world of the 3D model."""
    return np.asarray(panel.placed(), dtype=float)


def area_of(loop):
    """The area a closed loop encloses, without regard to its winding."""
    p = np.asarray(loop, dtype=float)
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))


def probe(man, x, y, z, size=1.0):
    """The cubic millimetre at (x, y, z): how much of it is wood."""
    c = mf.Manifold.cube((size, size, size)).translate([x - size / 2, y - size / 2,
                                                        z - size / 2])
    return float((c ^ man).volume())


# ------------------------------------------------------------------ the parts

def test_the_default_bridge_has_two_frames_the_beams_and_a_deck():
    made = bridge()
    frames = of_kind(made, truss_bridge.PANEL_LABELS["truss"])
    beams = of_kind(made, truss_bridge.PANEL_LABELS["beam"])
    decks = of_kind(made, truss_bridge.PANEL_LABELS["deck"])
    assert len(frames) == 2 and len(decks) == 1
    # a beam at every bottom node and at every top node: a Warren has no top nodes at
    # the two ends, a Pratt or Howe has them
    assert len(beams) == (BAYS + 1) + (BAYS - 1)
    assert len(made["panels"]) == 2 + len(beams) + 1
    w, d, h = made["size"]
    assert (w, d, h) == pytest.approx((SPAN + 2 * MEMBER, WIDTH + 2 * T + 2 * MEMBER,
                                       HEIGHT + MEMBER))
    assert made["note"]
    for kind in ("pratt", "howe"):
        made = bridge(kind=kind)
        assert len(of_kind(made, truss_bridge.PANEL_LABELS["beam"])) == 2 * (BAYS + 1)
        assert len(of_kind(made, truss_bridge.PANEL_LABELS["truss"])) == 2


def test_every_kind_has_its_openings_as_holes():
    # a Warren has no verticals: its alternating diagonals leave one opening per bay
    # but the first and the last, and the top chord cuts the apex off each of them
    warren = of_kind(bridge(), truss_bridge.PANEL_LABELS["truss"])[0]
    assert len(warren.holes) == BAYS - 1
    for kind in ("pratt", "howe"):
        frame = of_kind(bridge(kind=kind), truss_bridge.PANEL_LABELS["truss"])[0]
        # a Pratt or Howe has a vertical at every node: its bays split in two triangles
        assert len(frame.holes) == 2 * BAYS
        for hole in frame.holes:
            assert area_of(hole) > 1.0, "an opening is a sliver"


def test_the_frame_is_one_outline_with_a_bearing_at_each_end():
    made = bridge()
    frames = of_kind(made, truss_bridge.PANEL_LABELS["truss"])
    for frame, off in zip(frames, (0.0, WIDTH + T)):
        q = placed(frame)
        # the bottom chord runs a member past both end nodes, for a bearing on the
        # supports; the frame is half a member above and below the node lines
        assert float(q[:, 0].min()) == pytest.approx(-MEMBER)
        assert float(q[:, 0].max()) == pytest.approx(SPAN + MEMBER)
        assert float(q[:, 2].min()) == pytest.approx(-0.5 * MEMBER)
        assert float(q[:, 2].max()) == pytest.approx(HEIGHT + 0.5 * MEMBER)
        # and the frame stands at its own place across the width of the bridge
        assert float(q[:, 1].min()) == pytest.approx(off)


def test_the_bars_run_where_the_kind_says():
    # the first bay's diagonal: Pratt runs from the top end node down to the first inner
    # node, Howe from the bottom end node up to it, Warren alternates over the bays
    for kind, on, off in (("pratt", (0.25 * BAY, 0.75 * HEIGHT), (0.25 * BAY, 0.25 * HEIGHT)),
                          ("howe", (0.25 * BAY, 0.25 * HEIGHT), (0.25 * BAY, 0.75 * HEIGHT)),
                          ("warren", (0.25 * BAY, 0.25 * HEIGHT), (0.25 * BAY, 0.75 * HEIGHT))):
        man = boxgen.panels_to_manifolds(bridge(kind=kind)["panels"])[0]
        assert probe(man, on[0], -0.5 * T, on[1]) > 0.9, f"{kind}: no bar on its diagonal"
        assert probe(man, off[0], -0.5 * T, off[1]) < 0.1, f"{kind}: a bar where none is"
        # the bottom chord runs a member past the end nodes, the top chord stops at them
        assert probe(man, -0.5 * MEMBER, -0.5 * T, 0.0) > 0.9, f"{kind}: no bearing"
        assert probe(man, SPAN + 0.5 * MEMBER, -0.5 * T, 0.0) > 0.9, f"{kind}: no bearing"
        # (a Warren has no verticals, so its top chord ends at the first and the last top
        # node, a bay in from the ends: over the end bays it would hang out unsupported)
        first = BAY if kind == "warren" else 0.0
        assert probe(man, first + 0.5 * MEMBER, -0.5 * T, HEIGHT) > 0.9, f"{kind}: no top chord"
        assert probe(man, first - MEMBER - 1.5, -0.5 * T, HEIGHT) < 0.1, f"{kind}: a top chord " \
            "past the end node"


def test_the_nodes_are_rounded_but_the_slots_stay_open():
    # the disc at a node fills the corner between a vertical and the bottom chord (on the
    # side of the bay whose diagonal does not end there),
    # like a gusset, but it is clipped to the chords so it closes no slot
    frame = boxgen.panels_to_manifolds(bridge(kind="pratt")["panels"])[0]
    corner = BAY + 0.5 * MEMBER + 0.2, 0.5 * MEMBER + 0.2
    assert probe(frame, corner[0], -0.5 * T, corner[1], size=0.3) > 0.9 * 0.3 ** 3, "the node has no gusset"
    for x in (0.0, BAY, SPAN):
        assert probe(frame, x, -0.5 * T, -0.5 * MEMBER + 0.2) < 0.1, "a slot is closed"
        assert probe(frame, x, -0.5 * T, HEIGHT + 0.5 * MEMBER - 0.2) < 0.1, "a slot is closed"
    # nothing bulges out above or below the chords
    q = placed(of_kind(bridge(kind="pratt"), truss_bridge.PANEL_LABELS["truss"])[0])
    assert float(q[:, 2].min()) == pytest.approx(-0.5 * MEMBER)
    assert float(q[:, 2].max()) == pytest.approx(HEIGHT + 0.5 * MEMBER)


# ------------------------------------------------------------------ the cross-laps

def test_the_cross_laps_let_beam_and_chord_pass_each_other():
    made = bridge()
    mans = boxgen.panels_to_manifolds(made["panels"])
    panels = made["panels"]
    truss = truss_bridge.PANEL_LABELS["truss"]
    beam = truss_bridge.PANEL_LABELS["beam"]
    frame = mans[0]                                   # the frame at y = 0
    y = -0.5 * T                                      # the mid-plane of that frame
    # the beam at the first inner bottom node: its lower half passes through the slot of
    # the bottom chord, and the upper half of the chord passes through the notch of the
    # beam - as much of the member as of the sheet at the crossing
    b1 = mans[[i for i, p in enumerate(panels) if str(p.name) == beam][1]]
    x = BAY
    assert probe(frame, x, y, -0.25 * MEMBER) < 0.1, "the slot of the chord is not there"
    assert probe(frame, x, y, 0.25 * MEMBER) > 0.9, "the chord is cut clean through"
    assert probe(frame, x + MEMBER, y, -0.25 * MEMBER) > 0.9, "the slot is too wide"
    assert probe(b1, x, y, -0.25 * MEMBER) > 0.9, "the beam is notched where it should be solid"
    assert probe(b1, x, y, 0.25 * MEMBER) < 0.1, "the notch of the beam is not there"
    assert probe(b1, x, 0.5 * WIDTH, 0.25 * MEMBER) > 0.9, "the beam is notched between frames"
    # the same at a top node, for the beams of the top chord: a Pratt has one at every
    # node, the ends included, so the first inner one is the eighth beam
    made = bridge(kind="pratt")
    mans = boxgen.panels_to_manifolds(made["panels"])
    top = mans[[i for i, p in enumerate(made["panels"])
                if str(p.name) == beam][BAYS + 2]]     # the beam at the first inner top node
    assert probe(frame, x, y, HEIGHT + 0.25 * MEMBER) < 0.1, "the slot of the top chord is not there"
    assert probe(frame, x, y, HEIGHT - 0.25 * MEMBER) > 0.9, "the top chord is cut through"
    assert probe(top, x, y, HEIGHT - 0.25 * MEMBER) < 0.1, "the beam is not notched"
    assert probe(top, x, y, HEIGHT + 0.25 * MEMBER) > 0.9, "the top beam is notched too much"


def test_the_deck_lies_on_the_bottom_beams_between_the_frames():
    made = bridge()
    panels = made["panels"]
    deck = placed(of_kind(made, truss_bridge.PANEL_LABELS["deck"])[0])
    beams = [placed(p) for p in panels if str(p.name) == truss_bridge.PANEL_LABELS["beam"]]
    bottom = [q for q in beams if float(q[:, 2].min()) < 0.0]
    assert len(bottom) == BAYS + 1
    # the deck lies on the bottom beams: its underside is on their top
    assert float(deck[:, 2].min()) == pytest.approx(max(float(q[:, 2].max())
                                                        for q in bottom))
    # and it keeps the fit clear of the frames on either side
    assert float(deck[:, 1].min()) == pytest.approx(FIT)
    assert float(deck[:, 1].max()) == pytest.approx(WIDTH - FIT)
    # the beams run a member past both frames
    assert min(float(q[:, 1].min()) for q in bottom) == pytest.approx(-(T + MEMBER))
    assert max(float(q[:, 1].max()) for q in bottom) == pytest.approx(WIDTH + T + MEMBER)


def test_the_parts_do_not_touch_each_other():
    for kind in ("warren", "pratt", "howe"):
        made = bridge(kind=kind)
        mans = boxgen.panels_to_manifolds(made["panels"])
        assert len(mans) == len(made["panels"])
        for i in range(len(mans)):
            for j in range(i + 1, len(mans)):
                assert (mans[i] ^ mans[j]).volume() < 1.0, f"{kind}: panels {i} and {j}"


def test_the_grams_and_the_note_estimate_the_plywood():
    made = bridge()
    area = sum(area_of(part["loop"]) - sum(area_of(h) for h in part["holes"])
               for part in made["parts"])
    assert made["grams"] == pytest.approx(area * T * truss_bridge.PLY_DENSITY / 1000.0)
    assert made["note"] == f"Bridge of {round(made['grams'])} g of plywood"
    assert made["bar_length"] > 2 * SPAN, "the bars of the frame are shorter than the bridge"
    # a Pratt or Howe carries more material than a Warren
    assert bridge(kind="pratt")["grams"] > made["grams"]
    assert bridge(kind="howe")["grams"] > made["grams"]


# ------------------------------------------------------------------ what it refuses

def test_the_bridge_refuses_what_it_cannot_cut():
    with pytest.raises(ValueError) as got:
        bridge(kind="arch")
    assert "Warren" in str(got.value)
    with pytest.raises(ValueError) as got:
        bridge(kind="warren", bays=5)
    assert "even" in str(got.value)
    with pytest.raises(ValueError) as got:
        bridge(span=90.0)
    assert "100" in str(got.value)
    with pytest.raises(ValueError) as got:
        bridge(span=1100.0)
    assert "1000" in str(got.value)
    with pytest.raises(ValueError) as got:
        bridge(height=10.0)
    assert "20" in str(got.value)
    with pytest.raises(ValueError) as got:
        bridge(height=200.0)
    assert "150" in str(got.value)
    with pytest.raises(ValueError) as got:
        bridge(bays=1)
    assert "2" in str(got.value)
    with pytest.raises(ValueError) as got:
        bridge(bays=21)
    assert "20" in str(got.value)
    with pytest.raises(ValueError) as got:
        bridge(member=2.0)
    assert "3" in str(got.value)
    with pytest.raises(ValueError) as got:
        bridge(member=21.0)
    assert "20" in str(got.value)
    with pytest.raises(ValueError) as got:
        bridge(width=20.0)
    assert "30" in str(got.value)
    with pytest.raises(ValueError) as got:
        bridge(width=400.0)
    assert "300" in str(got.value)
    with pytest.raises(ValueError) as got:
        bridge(t=1.0)
    assert "1.5" in str(got.value)
    with pytest.raises(ValueError) as got:
        bridge(t=7.0)
    assert "6" in str(got.value)
    # twenty bays of 15 mm with bars 20 mm wide: the bars would merge into a solid
    with pytest.raises(ValueError) as got:
        bridge(bays=20, member=20.0)
    assert "too short" in str(got.value)
    # the kind does not care about its case or its spaces
    assert bridge(kind=" Pratt ")["size"] == bridge(kind="pratt")["size"]


@pytest.mark.parametrize("kind,bays", [("warren", 2), ("warren", 4), ("pratt", 2),
                                       ("howe", 2), ("pratt", 3)])
def test_no_bar_has_zero_length(kind, bays):
    # a Warren of two bays has one top node: it gets no top chord rather than a bar of
    # zero length, whose direction is a division by zero
    for p0, p1 in truss_bridge._bars(kind, 200.0, 50.0, bays, 6.0):
        assert float(np.hypot(p1[0] - p0[0], p1[1] - p0[1])) > 1.0


def test_the_extremes_of_every_dial_still_cut():
    small = truss_bridge.truss_bridge(span=100.0, height=20.0, bays=2, member=3.0,
                                      width=30.0, t=1.5, fit=0.0)
    big = truss_bridge.truss_bridge(span=1000.0, height=500.0, bays=20, member=20.0,
                                    width=300.0, t=6.0)
    assert small["size"] == pytest.approx((106.0, 39.0, 23.0))
    assert big["size"] == pytest.approx((1040.0, 352.0, 520.0))
    # a Warren of two bays has its one opening
    assert len(of_kind(small, truss_bridge.PANEL_LABELS["truss"])[0].holes) == 1
    # and the big one builds: every panel comes out of the extrusion
    assert len(boxgen.panels_to_manifolds(big["panels"])) == len(big["panels"])
    # a negative fit is no fit at all, not an error
    assert bridge(fit=-1.0)["size"] == bridge()["size"]


def test_the_parts_lie_out_on_the_worksheet():
    made = bridge(kind="pratt")
    arr = np.vstack([np.asarray(loop, dtype=float) for loop in made["cut"]])
    assert float(arr[:, 0].min()) == pytest.approx(0.0)
    assert float(arr[:, 1].min()) == pytest.approx(0.0)
    # every part lies out as one loop with its holes as loops of their own
    assert len(made["parts"]) == len(made["panels"])
    assert sum(1 + len(part["holes"]) for part in made["parts"]) == len(made["cut"])
    for part in made["parts"]:
        assert part["name"]
        assert any(np.array_equal(q, part["loop"]) for q in made["cut"]), "a part is missing"
        for hole in part["holes"]:
            assert any(np.array_equal(q, hole) for q in made["cut"]), "a hole is missing"
    # the beams and the deck have no holes of their own
    beams = [part for part in made["parts"]
             if str(part["name"]) == truss_bridge.PANEL_LABELS["beam"]]
    assert beams and all(not part["holes"] for part in beams)


# ------------------------------------------------------------------ in the window

def test_the_truss_bridge_follows_the_dice_tower_in_the_laser_menu(win):
    labels = menu_labels(win, "Laser and Mill")
    assert labels.index("Truss Bridge") == labels.index("Dice Tower") + 1
    assert labels.index("Xylophone") == labels.index("Truss Bridge") + 1
    assert labels.index("Names from a List") == labels.index("Xylophone") + 1


def test_the_command_puts_the_parts_on_the_worksheet_in_one_undo_step(win, monkeypatch):
    seen = {}

    def fill(dlg):
        seen["title"] = dlg.windowTitle()
        seen["start"] = (dlg.kind.currentData(), dlg.span.value(), dlg.height.value(),
                         dlg.bays.value(), dlg.member.value(), dlg.width.value(),
                         dlg.thickness.value())
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    made = bridge()
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    added = win.truss_bridge_dialog()
    assert seen["title"] == "Truss Bridge"
    assert seen["start"] == ("warren", SPAN, HEIGHT, BAYS, MEMBER, WIDTH, T)
    assert added, "the command added nothing"
    assert len(win.doc.undo_stack) == steps + 1, "the bridge is not one undo step"
    sheet = win.doc.sheet
    cut = sheet.default_layer("cut")
    cut_paths = [p for p in added if p.layer == cut]
    # the outlines and the holes of every part, and nothing else
    assert len(cut_paths) == len(made["cut"])
    assert all(p.closed and p.filled for p in added)
    assert all(p.src for p in added), "every part keeps its source number"
    assert {p.src for p in added} == set(range(1, len(made["parts"]) + 1))
    assert all(p in win.sheet_view.selected_paths() for p in added), "nothing is selected"
    assert "15 parts of the truss bridge" in win.hint.text()
    win.doc.undo()
    assert win.doc.sheet.paths == before, "one undo step does not undo all"


def test_the_command_places_the_bridge_in_the_model(win, monkeypatch):
    def fill(dlg):
        dlg.to_model.click()
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    before = list(win.doc.groups)
    groups = win.truss_bridge_dialog()
    made = bridge()
    assert groups and len(groups) == len(made["panels"]), "every part is its own group"
    assert win.mode == "3d"
    assert all(str(g.name).startswith("Truss bridge - ") for g in groups)
    assert [g for g in win.doc.groups if g not in before] == groups
    assert "15 panels of the truss bridge placed in the model" in win.hint.text()
    win.doc.undo()
    assert win.doc.groups == before, "one undo step does not undo all"


def test_the_settings_come_back(win, monkeypatch):
    seen = {}

    def fill(dlg):
        dlg.kind.setCurrentIndex(2)                  # Howe
        dlg.span.setValue(240.0)
        dlg.height.setValue(50.0)
        dlg.bays.setValue(8)
        dlg.member.setValue(8.0)
        dlg.width.setValue(100.0)
        dlg.thickness.setValue(4.5)
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.truss_bridge_dialog()
    s = app_module.Settings()
    assert s.trussbridge_kind == "howe"
    assert s.trussbridge_span == 240.0 and s.trussbridge_height == 50.0
    assert s.trussbridge_bays == 8 and s.trussbridge_member == 8.0
    assert s.trussbridge_width == 100.0 and s.trussbridge_t == 4.5

    def look(dlg):
        seen["start"] = (dlg.kind.currentData(), dlg.span.value(), dlg.height.value(),
                         dlg.bays.value(), dlg.member.value(), dlg.width.value(),
                         dlg.thickness.value())
        return QDialog.Rejected

    monkeypatch.setattr(app_module.QDialog, "exec", look)
    assert win.truss_bridge_dialog() is None
    assert seen["start"] == ("howe", 240.0, 50.0, 8, 8.0, 100.0, 4.5), seen


def test_the_spec_from_an_options_dict_falls_back_to_the_defaults_of_the_core(win):
    assert win.truss_bridge_spec_from(None) == {
        "kind": "warren", "span": 300.0, "height": 60.0, "bays": 6,
        "member": 6.0, "width": 80.0, "t": 3.0}
    assert win.truss_bridge_spec_from({"kind": "howe", "bays": 4})["span"] == 300.0
    assert win.truss_bridge_spec_from({"kind": "howe", "bays": 4})["bays"] == 4


def mm(value):
    """A length the way the dialog writes it, in the locale of this computer."""
    return QLocale().toString(float(value), "f", 1)


def test_the_dialog_says_how_much_plywood_and_how_big_the_bridge_is(win):
    dlg = TrussBridgeDialog(win)
    made = bridge()
    w, d, h = made["size"]
    assert dlg.note.text() == (f"Bridge of {round(made['grams'])} g of plywood, "
                               f"{mm(w)} × {mm(d)} × {mm(h)} mm")
    assert dlg.to_sheet.isEnabled() and dlg.to_model.isEnabled()
    dlg.bays.setValue(4)
    made = bridge(bays=4)
    w, d, h = made["size"]
    assert dlg.note.text() == (f"Bridge of {round(made['grams'])} g of plywood, "
                               f"{mm(w)} × {mm(d)} × {mm(h)} mm")
    dlg.close()


def test_the_dialog_shows_what_is_wrong(win):
    from volura import theme
    dlg = TrussBridgeDialog(win)
    # the truss may not be higher than half the span: the dial keeps it under
    dlg.span.setValue(100.0)
    assert dlg.height.maximum() == pytest.approx(50.0)
    assert dlg.height.value() == pytest.approx(50.0), "the height is not kept under half the span"
    dlg.span.setValue(SPAN)
    # a Warren needs an even number of bays
    dlg.bays.setValue(5)
    assert "even" in dlg.note.text()
    assert theme.color("invalid") in dlg.note.styleSheet()
    assert not dlg.to_sheet.isEnabled() and not dlg.to_model.isEnabled()
    # a Pratt does not care
    dlg.kind.setCurrentIndex(1)
    assert dlg.to_sheet.isEnabled() and dlg.to_model.isEnabled()
    dlg.close()


def test_the_preview_draws_the_bridge_and_the_parts(win):
    dlg = TrussBridgeDialog(win)
    dlg.show()
    QCoreApplication.processEvents()
    img = dlg.preview.grab().toImage()
    a = np.frombuffer(img.bits(), dtype=np.uint8).reshape(img.height(), img.width(), 4)
    ink = int(np.count_nonzero(a[:, :, :3].min(axis=2) < 200))
    assert ink > 500, "the preview drew nothing"
    dlg.kind.setCurrentIndex(1)                      # Pratt: other bars, other openings
    QCoreApplication.processEvents()
    img = dlg.preview.grab().toImage()
    a = np.frombuffer(img.bits(), dtype=np.uint8).reshape(img.height(), img.width(), 4)
    pratt = int(np.count_nonzero(a[:, :, :3].min(axis=2) < 200))
    assert pratt > 200, "the preview drew nothing after a change"
    assert pratt != ink, "the preview did not change with the kind"
    dlg.close()


def test_the_part_names_follow_the_language_picked_after_import():
    from volura import i18n
    old = i18n.language()
    try:
        i18n.set_language("en")
        assert [p.name for p in bridge(kind="pratt")["panels"]][:3] == \
            ["Truss", "Truss", "Cross beam"]
        i18n.set_language("nl")
        assert [p.name for p in bridge(kind="pratt")["panels"]][:3] == \
            ["Zijkant", "Zijkant", "Dwarsbalk"]
    finally:
        i18n.set_language(old or "en")