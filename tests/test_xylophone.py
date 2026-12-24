"""Xylophones: a xylophone of flat wooden bars for the laser, tuned by sanding.

`volura.xylophone` draws a xylophone that runs from the lowest note up over a major,
pentatonic or chromatic scale: the bars of one sheet, laid out from the long to the
short, hung on two rails that run through their nodes and held by two spacers at the
ends, with the note name of every bar engraved on it. These tests measure the physics of
the bars, the scales, the rails and the spacers, the parts in 3D, the worksheet, what the
instrument refuses, and the command end to end: the dialog, the parts on the worksheet in
one undo step, the xylophone in the model and the settings that come back.

Run with:  python -m pytest tests/test_xylophone.py
"""
import math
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
from volura import boxgen, xylophone  # noqa: E402
from volura.sheet_dialogs import XylophoneDialog  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

LOW = "C5"
COUNT = 8
SCALE = "major"
MATERIAL = "birch plywood"
T = 6.0
WIDTH = 30.0
SPARE = 1.0
PIN = 4.0
GAP = 4.0
FIT = 0.1
ROW_W = COUNT * WIDTH + (COUNT - 1) * GAP
RAIL_W = 2 * PIN + 8


@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()            # handle the deferred initial view now
    w.resize(900, 600)
    w.settings.xylophone_low = LOW
    w.settings.xylophone_count = COUNT
    w.settings.xylophone_scale = SCALE
    w.settings.xylophone_material = MATERIAL
    w.settings.xylophone_speed = 0.0
    w.settings.xylophone_t = T
    w.settings.xylophone_width = WIDTH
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


def xylo(**kw):
    """A xylophone of the defaults above, unless a test says otherwise."""
    kw.setdefault("low", LOW)
    kw.setdefault("count", COUNT)
    kw.setdefault("scale", SCALE)
    kw.setdefault("material", MATERIAL)
    kw.setdefault("t", T)
    kw.setdefault("width", WIDTH)
    kw.setdefault("spare", SPARE)
    kw.setdefault("pin", PIN)
    kw.setdefault("gap", GAP)
    return xylophone.xylophone(**kw)


def of_kind(made, kind):
    """The panels of one kind, in the order of the instrument."""
    return [p for p in made["panels"] if str(p.name) == kind]


def placed(panel, pts=None):
    """The contour of a panel in the world of the 3D model."""
    return np.asarray(panel.placed(pts), dtype=float)


def outline_area(loop):
    """The area of a closed loop by shoelace, without regard to its winding."""
    p = np.asarray(loop, dtype=float)
    x, y = p[:, 0], p[:, 1]
    return abs(0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))


def solid_area(loop):
    """The same loop as manifold3d fills it: equal when it does not cross itself."""
    cs = mf.CrossSection([np.ascontiguousarray(loop, dtype=float)], mf.FillRule.NonZero)
    return cs.extrude(1.0).volume()


def assert_whole_outline(loop):
    a, b = outline_area(loop), solid_area(loop)
    assert a == pytest.approx(b, rel=1e-6), \
        f"the outline crosses itself: shoelace {a:g}, filled {b:g}"
    assert a > 1e-9, "the outline bounds nothing"


def probe(man, x, y, z, size=1.0):
    """The cubic millimetre at (x, y, z): how much of it is wood."""
    c = mf.Manifold.cube((size, size, size)).translate([x - size / 2, y - size / 2,
                                                        z - size / 2])
    return float((c ^ man).volume())


# ------------------------------------------------------------------ the physics

def test_a_bar_rings_where_the_formula_says():
    assert xylophone.note_freq("A4") == pytest.approx(440.0)
    assert xylophone.note_freq("A3") == pytest.approx(220.0)
    assert xylophone.note_freq("C5") == pytest.approx(523.251, abs=0.001)
    assert xylophone.note_freq("F#4") == pytest.approx(369.994, abs=0.001)
    assert xylophone.note_name(440.0) == "A4"
    assert xylophone.note_name(220.0) == "A3"
    assert xylophone.note_name(450.0) == "A4", "the name rounds to the nearest note"
    for name in xylophone.all_notes():
        assert xylophone.note_name(xylophone.note_freq(name)) == name
    # a bar of this sheet and material rings at the note when it is `spare` shorter
    c = math.sqrt(9.0e9 / 680.0)
    for b in xylo()["bars"]:
        f = xylophone.BAR_K * (T / 1000.0) * c / ((b["length"] - SPARE) / 1000.0) ** 2
        assert f == pytest.approx(b["freq"], rel=1e-3)
    # the pins sit on the nodes of every bar: 0.224 of its length from each end
    for b in xylo()["bars"]:
        assert b["nodes"][0] == pytest.approx(xylophone.NODE * b["length"])
        assert b["nodes"][1] == pytest.approx(b["length"] - xylophone.NODE * b["length"])
    # the notes of the instrument are the sixty from C3 to B7, and a note above B7
    # names the octave it is in
    assert len(xylophone.all_notes()) == 60
    assert xylophone.all_notes()[0] == "C3" and xylophone.all_notes()[-1] == "B7"
    assert xylophone.note_name(8372.0) == "C9"
    with pytest.raises(ValueError):
        xylophone.note_name(0.0)


def test_the_scales_run_the_notes_they_should():
    assert [b["note"] for b in xylo()["bars"]] == \
        ["C5", "D5", "E5", "F5", "G5", "A5", "B5", "C6"]
    assert [b["note"] for b in xylo(scale="pentatonic", count=10)["bars"]] == \
        ["C5", "D5", "E5", "G5", "A5", "C6", "D6", "E6", "G6", "A6"]
    chromatic = xylo(scale="chromatic", count=13)
    assert [b["note"] for b in chromatic["bars"]][:3] == ["C5", "C#5", "D5"]
    assert chromatic["bars"][-1]["note"] == "C6"
    # the bars run from the long to the short, and every one rings higher than the one
    # before it
    made = xylo(scale="chromatic", count=13)
    lengths = [b["length"] for b in made["bars"]]
    assert lengths == sorted(lengths, reverse=True)
    freqs = [b["freq"] for b in made["bars"]]
    assert freqs == sorted(freqs)


# ------------------------------------------------------------------ the parts

def test_the_default_xylophone_has_its_bars_two_rails_and_two_spacers():
    made = xylo()
    bars = of_kind(made, xylophone.PANEL_LABELS["bar"])
    rails = of_kind(made, xylophone.PANEL_LABELS["rail"])
    spacers = of_kind(made, xylophone.PANEL_LABELS["spacer"])
    assert len(bars) == COUNT and len(rails) == 2 and len(spacers) == 2
    assert len(made["panels"]) == COUNT + 4
    assert len(made["bars"]) == COUNT
    assert [b["note"] for b in made["bars"]] == \
        ["C5", "D5", "E5", "F5", "G5", "A5", "B5", "C6"]
    # the bars are cut `spare` longer than they ring, and the longest comes first
    for b, panel in zip(made["bars"], bars):
        assert b["length"] > 0.0
        q = placed(panel)
        assert float(q[:, 1].max() - q[:, 1].min()) == pytest.approx(b["length"])
        assert float(q[:, 0].max() - q[:, 0].min()) == pytest.approx(WIDTH)
        assert float(q[:, 2].min()) == pytest.approx(T + xylophone.LIFT)
    assert made["note"]


def test_the_rails_are_two_pins_plus_the_room_and_hold_a_pin_at_every_node():
    made = xylo()
    rails = of_kind(made, xylophone.PANEL_LABELS["rail"])
    mans = boxgen.panels_to_manifolds(rails)
    for k, (rail, man) in enumerate(zip(rails, mans)):
        q = placed(rail)
        # the rail lies flat under the bars: a sheet thick in z, two pins plus the room
        # wide at its level end beside the left spacer
        y = made["bars"][0]["nodes"][k]
        assert probe(man, -4.0, y, 0.5 * T) > 0.9, "the rail does not lie at the sheet"
        assert probe(man, -4.0, y, T + 1.0) < 0.1, "the rail is thicker than the sheet"
        assert probe(man, -4.0, y, -1.0) < 0.1, "the rail does not lie on the bed"
        end = q[q[:, 0] <= WIDTH / 2.0 + 1e-9]
        assert float(end[:, 1].max() - end[:, 1].min()) == pytest.approx(RAIL_W)
        assert float(end[:, 1].min()) == pytest.approx(y - RAIL_W / 2.0)
        # and a round pin hole at the node of every bar, in the middle of the bar
        assert len(rail.holes) == COUNT
        for i, hole in enumerate(rail.holes):
            hq = placed(rail, hole)
            dia = float(hq[:, 0].max() - hq[:, 0].min())
            assert dia == pytest.approx(PIN, abs=0.01)
            assert float(hq[:, 0].mean()) == pytest.approx(i * (WIDTH + GAP) + WIDTH / 2.0)
            assert float(hq[:, 1].mean()) == pytest.approx(made["bars"][i]["nodes"][k])


def test_the_bars_have_a_pin_plus_one_hole_at_every_node():
    made = xylo()
    bars = of_kind(made, xylophone.PANEL_LABELS["bar"])
    for i, (bar, b) in enumerate(zip(bars, made["bars"])):
        assert len(bar.holes) == 2
        for hole, y in zip(bar.holes, b["nodes"]):
            hq = placed(bar, hole)
            assert float(hq[:, 0].max() - hq[:, 0].min()) == pytest.approx(PIN + 1.0, abs=0.01)
            # the hole stands in the middle of the bar, on its node
            assert float(hq[:, 0].mean()) == pytest.approx(i * (WIDTH + GAP) + WIDTH / 2.0)
            assert float(hq[:, 1].mean()) == pytest.approx(y)


def test_the_spacers_hold_the_rails_apart_with_a_slot_for_each():
    made = xylo()
    spacers = of_kind(made, xylophone.PANEL_LABELS["spacer"])
    mans = boxgen.panels_to_manifolds(spacers)
    row_w = COUNT * WIDTH + (COUNT - 1) * GAP
    for spacer, man, b in zip(spacers, mans, (made["bars"][0], made["bars"][-1])):
        q = placed(spacer)
        # the spacer stands at the end of the rails: three sheets tall, a sheet thick
        # across, on the plane where it is cut from the sheet
        x = float(q[:, 0].max())
        y = b["nodes"][0] + RAIL_W / 2.0 + 1.0    # beside the slot of the first rail
        assert float(q[:, 2].max() - q[:, 2].min()) == pytest.approx(3.0 * T)
        assert probe(man, x + 0.5 * T, y, 0.5 * T) > 0.9, "the spacer is not there"
        assert probe(man, x + T + 1.0, y, 0.5 * T) < 0.1, "the spacer is thicker than a sheet"
        assert probe(man, x - 1.0, y, 0.5 * T) < 0.1, "the spacer reaches into the bars"
        # one slot for each of the two rails: the rail plus the fit, at the height of
        # the rail, on the node of the bar the spacer stands beside
        assert len(spacer.holes) == 2
        for hole, node in zip(spacer.holes, b["nodes"]):
            hq = placed(spacer, hole)
            assert float(hq[:, 1].max() - hq[:, 1].min()) == pytest.approx(RAIL_W + FIT)
            assert float(hq[:, 2].max() - hq[:, 2].min()) == pytest.approx(T + FIT)
            assert float(hq[:, 1].mean()) == pytest.approx(node)
            assert float(hq[:, 2].mean()) == pytest.approx(0.5 * T)
    # the left spacer stands beside the first bar, the right one beside the last, each
    # a room from it: they are cut from the plane just outside the row of bars
    assert float(placed(spacers[0])[:, 0].max()) == pytest.approx(-(T + xylophone.END_GAP))
    assert float(placed(spacers[1])[:, 0].min()) == pytest.approx(row_w + xylophone.END_GAP)


def test_the_rails_pass_through_the_slots_of_the_spacers():
    made = xylo()
    panels = made["panels"]
    mans = boxgen.panels_to_manifolds(panels)
    rail = mans[[i for i, p in enumerate(panels)
                 if str(p.name) == xylophone.PANEL_LABELS["rail"]][0]]
    spacer = mans[[i for i, p in enumerate(panels)
                   if str(p.name) == xylophone.PANEL_LABELS["spacer"]][0]]
    y = made["bars"][0]["nodes"][0]        # the left rail runs at this node at the end
    x = -0.5 * (T + xylophone.END_GAP)     # in the middle of the left spacer
    assert probe(rail, x, y, 0.5 * T) > 0.9, "the rail does not reach the spacer"
    assert probe(spacer, x, y, 0.5 * T) < 0.1, "the slot of the spacer is not there"
    assert probe(spacer, x, y + RAIL_W / 2.0 + 1.0, 0.5 * T) > 0.9, "the slot is too wide"
    assert probe(spacer, x, y, T + 1.0) > 0.9, "the slot is too tall"
    assert probe(spacer, x, y, -1.0) > 0.9, "the spacer is not tall enough below the rail"


def test_the_parts_do_not_touch_each_other():
    made = xylo()
    mans = boxgen.panels_to_manifolds(made["panels"])
    assert len(mans) == len(made["panels"])
    for i in range(len(mans)):
        for j in range(i + 1, len(mans)):
            assert (mans[i] ^ mans[j]).volume() < 1.0, f"panels {i} and {j}"


def test_the_note_follows_the_language_and_mentions_the_felt():
    # the note is looked up before it is filled in, so it is translated
    from volura import i18n
    old = i18n.language()
    try:
        i18n.set_language("en")
        made = xylo()
        lo = min(b["length"] for b in made["bars"])
        assert made["note"].startswith(f"Bars from {round(lo, 1):g} to ")
        assert "felt" in made["note"]
        i18n.set_language("nl")
        note = xylo()["note"]
        assert note.startswith(f"Staven van {round(lo, 1):g} tot ")
        assert "vilt" in note and "{" not in note
    finally:
        i18n.set_language(old or "en")


def test_the_note_name_is_engraved_in_the_middle_of_every_bar():
    made = xylo()
    bars = [part for part in made["parts"]
            if str(part["name"]) == xylophone.PANEL_LABELS["bar"]]
    assert len(bars) == COUNT
    for part, b in zip(bars, made["bars"]):
        assert part["engrave"], "the bar has no engraving"
        ink = np.vstack([np.asarray(loop, dtype=float) for loop in part["engrave"]])
        ilo, ihi = ink.min(axis=0), ink.max(axis=0)
        # the name stands in the middle of the bar, between its two nodes, and keeps
        # room to its sides - the engraving lies on the worksheet with the bar
        loop = np.asarray(part["loop"], dtype=float)
        cx = 0.5 * (float(loop[:, 0].min()) + float(loop[:, 0].max()))
        cy = 0.5 * (float(loop[:, 1].min()) + float(loop[:, 1].max()))
        assert float(0.5 * (ilo[0] + ihi[0])) == pytest.approx(cx, abs=0.01)
        assert float(0.5 * (ilo[1] + ihi[1])) == pytest.approx(cy, abs=0.01)
        assert float(ihi[0] - ilo[0]) < WIDTH - xylophone.TEXT_MARGIN + 0.5
        assert 0.224 * b["length"] < float(ilo[1] - loop[:, 1].min())
        assert float(ihi[1] - loop[:, 1].min()) < 0.776 * b["length"]


# ------------------------------------------------------------------ the worksheet

def test_the_parts_lie_out_on_the_worksheet():
    made = xylo()
    arr = np.vstack([np.asarray(loop, dtype=float) for loop in made["cut"]])
    assert float(arr[:, 0].min()) == pytest.approx(0.0)
    assert float(arr[:, 1].min()) == pytest.approx(0.0)
    # every part lies out as one loop with its holes as loops of their own
    assert len(made["parts"]) == len(made["panels"]) == COUNT + 4
    assert sum(1 + len(part["holes"]) for part in made["parts"]) == len(made["cut"])
    for part in made["parts"]:
        assert part["name"]
        assert any(np.array_equal(q, part["loop"]) for q in made["cut"]), "a part is missing"
        for hole in part["holes"]:
            assert any(np.array_equal(q, hole) for q in made["cut"]), "a hole is missing"
        assert_whole_outline(part["loop"])
        for hole in part["holes"]:
            assert_whole_outline(hole)
    # the engraving lies on the bars only: the note name of every bar, and nothing on
    # the rails and the spacers
    bars = [part for part in made["parts"]
            if str(part["name"]) == xylophone.PANEL_LABELS["bar"]]
    assert len(bars) == len(made["bars"])
    assert all(part["engrave"] for part in bars)
    for part in made["parts"]:
        if not any(part is bar for bar in bars):
            assert not part["engrave"]
        for loop in part["engrave"]:
            assert_whole_outline(loop)
    assert len(made["engrave"]) == sum(len(part["engrave"]) for part in made["parts"])
    for loop in made["engrave"]:
        assert any(np.array_equal(loop, q) for part in made["parts"] for q in part["engrave"])


# ------------------------------------------------------------------ what it refuses

def test_the_xylophone_refuses_what_it_cannot_cut():
    with pytest.raises(ValueError) as got:
        xylo(low="H9")
    assert "C3" in str(got.value)
    with pytest.raises(ValueError) as got:
        xylo(low="C8")
    assert "B7" in str(got.value)
    with pytest.raises(ValueError) as got:
        xylo(material="gold")
    assert "birch plywood" in str(got.value)
    with pytest.raises(ValueError) as got:
        xylo(scale="blues")
    assert "major" in str(got.value)
    with pytest.raises(ValueError) as got:
        xylo(count=2)
    assert "3" in str(got.value)
    with pytest.raises(ValueError) as got:
        xylo(count=26)
    assert "25" in str(got.value)
    with pytest.raises(ValueError) as got:
        xylo(t=2.0)
    assert "3" in str(got.value)
    with pytest.raises(ValueError) as got:
        xylo(t=25.0)
    assert "20" in str(got.value)
    with pytest.raises(ValueError) as got:
        xylo(width=10.0)
    assert "15" in str(got.value)
    with pytest.raises(ValueError) as got:
        xylo(width=70.0)
    assert "60" in str(got.value)
    with pytest.raises(ValueError) as got:
        xylo(pin=1.0)
    assert "2" in str(got.value)
    with pytest.raises(ValueError) as got:
        xylo(pin=12.0)
    assert "8" in str(got.value)
    with pytest.raises(ValueError) as got:
        xylo(speed=100.0)
    assert "500" in str(got.value)
    with pytest.raises(ValueError) as got:
        xylo(speed=9000.0)
    assert "6000" in str(got.value)
    # a bar may not be longer than 600 mm, nor shorter than two and a half times its
    # width: it would hardly ring
    with pytest.raises(ValueError) as got:
        xylo(low="C3", t=20.0, speed=6000.0)
    assert "600" in str(got.value)
    with pytest.raises(ValueError) as got:
        xylo(low="C7", count=25, scale="chromatic")
    assert "too short" in str(got.value)
    # the material and the scale do not care about their case or their spaces
    assert [b["length"] for b in xylo(material=" mdf ")["bars"]] == \
        [b["length"] for b in xylo(material="MDF")["bars"]]
    assert xylo(scale=" Major ")["size"] == xylo()["size"]
    # a measured speed of sound replaces the material, and zero takes it
    assert xylo(speed=5000.0)["bars"][0]["length"] > xylo()["bars"][0]["length"]
    assert xylo(speed=0.0)["bars"] == xylo()["bars"]
    assert xylo(speed=None)["bars"] == xylo()["bars"]


def test_the_extremes_of_every_dial_still_cut():
    small = xylo(count=3, t=3.0, width=15.0, pin=2.0, low="C6")
    big = xylo(count=25, scale="pentatonic", low="C4", t=20.0)
    assert len(small["bars"]) == 3 and len(big["bars"]) == 25
    # and both build: every panel comes out of the extrusion
    assert len(boxgen.panels_to_manifolds(small["panels"])) == len(small["panels"])
    assert len(boxgen.panels_to_manifolds(big["panels"])) == len(big["panels"])
    # the spacers of the big one still hold their two rails apart
    mans = boxgen.panels_to_manifolds(big["panels"])
    panels = big["panels"]
    for i in range(len(mans)):
        for j in range(i + 1, len(mans)):
            assert (mans[i] ^ mans[j]).volume() < 1.0, f"big: panels {i} and {j}"


# ------------------------------------------------------------------ in the window

def test_the_xylophone_follows_the_truss_bridge_in_the_laser_menu(win):
    labels = menu_labels(win, "Laser and Mill")
    assert labels.index("Xylophone") == labels.index("Truss Bridge") + 1
    assert labels.index("Names from a List") == labels.index("Xylophone") + 1


def test_the_command_puts_the_parts_on_the_worksheet_in_one_undo_step(win, monkeypatch):
    seen = {}

    def fill(dlg):
        seen["title"] = dlg.windowTitle()
        seen["start"] = (dlg.low.currentText(), dlg.count.value(), dlg.scale.currentData(),
                         dlg.material.currentData(), dlg.speed.value(), dlg.thickness.value(),
                         dlg.width.value())
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    made = xylo()
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    added = win.xylophone_dialog()
    assert seen["title"] == "Xylophone"
    assert seen["start"] == (LOW, COUNT, SCALE, MATERIAL, 0.0, T, WIDTH)
    assert added, "the command added nothing"
    assert len(win.doc.undo_stack) == steps + 1, "the xylophone is not one undo step"
    sheet = win.doc.sheet
    cut = sheet.default_layer("cut")
    engrave = sheet.default_layer("engrave")
    cut_paths = [p for p in added if p.layer == cut]
    engr_paths = [p for p in added if p.layer == engrave]
    # the outlines and the holes of every part on the cut layer and the note names on
    # the engrave layer, and nothing else
    assert len(cut_paths) == len(made["cut"])
    assert len(engr_paths) == len(made["engrave"])
    assert all(p.closed and p.filled for p in added)
    assert all(p.src for p in added), "every part keeps its source number"
    assert {p.src for p in added} == set(range(1, len(made["parts"]) + 1))
    assert all(p in win.sheet_view.selected_paths() for p in added), "nothing is selected"
    assert f"{len(made['parts'])} parts of the xylophone" in win.hint.text()
    win.doc.undo()
    assert win.doc.sheet.paths == before, "one undo step does not undo all"


def test_the_command_places_the_xylophone_in_the_model(win, monkeypatch):
    def fill(dlg):
        dlg.to_model.click()
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    before = list(win.doc.groups)
    groups = win.xylophone_dialog()
    made = xylo()
    assert groups and len(groups) == len(made["panels"]), "every part is its own group"
    assert win.mode == "3d"
    assert all(str(g.name).startswith("Xylophone - ") for g in groups)
    assert [g for g in win.doc.groups if g not in before] == groups
    assert f"{len(made['panels'])} panels of the xylophone placed in the model" \
        in win.hint.text()
    win.doc.undo()
    assert win.doc.groups == before, "one undo step does not undo all"


def test_the_settings_come_back(win, monkeypatch):
    seen = {}

    def fill(dlg):
        dlg.low.setCurrentText("F#4")
        dlg.count.setValue(12)
        dlg.scale.setCurrentIndex(2)                  # chromatic
        dlg.material.setCurrentIndex(1)               # hardwood (maple)
        dlg.speed.setValue(1000.0)
        dlg.thickness.setValue(9.0)
        dlg.width.setValue(25.0)
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.xylophone_dialog()
    s = app_module.Settings()
    assert s.xylophone_low == "F#4"
    assert s.xylophone_count == 12 and s.xylophone_scale == "chromatic"
    assert s.xylophone_material == "hardwood (maple)"
    assert s.xylophone_speed == 1000.0
    assert s.xylophone_t == 9.0 and s.xylophone_width == 25.0

    def look(dlg):
        seen["start"] = (dlg.low.currentText(), dlg.count.value(), dlg.scale.currentData(),
                         dlg.material.currentData(), dlg.speed.value(), dlg.thickness.value(),
                         dlg.width.value())
        return QDialog.Rejected

    monkeypatch.setattr(app_module.QDialog, "exec", look)
    assert win.xylophone_dialog() is None
    assert seen["start"] == ("F#4", 12, "chromatic", "hardwood (maple)", 1000.0, 9.0, 25.0), \
        seen


def test_the_spec_from_an_options_dict_falls_back_to_the_defaults_of_the_core(win):
    assert win.xylophone_spec_from(None) == {
        "low": "C5", "count": 8, "scale": "major", "material": "birch plywood",
        "speed": None, "t": 6.0, "width": 30.0}
    assert win.xylophone_spec_from({"count": 5})["low"] == "C5"
    assert win.xylophone_spec_from({"speed": 1000.0})["speed"] == 1000.0
    assert win.xylophone_spec_from({"speed": 0.0})["speed"] is None


def mm(value):
    """A length the way the dialog writes it, in the locale of this computer."""
    return QLocale().toString(float(value), "f", 1)


def test_the_dialog_says_how_many_bars_and_how_long(win):
    dlg = XylophoneDialog(win)
    made = xylo()
    w, d, _h = made["size"]
    assert dlg.note.text() == (f"{COUNT} bars, {mm(made['bars'][-1]['length'])} – "
                               f"{mm(made['bars'][0]['length'])} mm long, "
                               f"{mm(w)} × {mm(d)} mm")
    assert dlg.to_sheet.isEnabled() and dlg.to_model.isEnabled()
    dlg.count.setValue(5)
    made = xylo(count=5)
    w, d, _h = made["size"]
    assert dlg.note.text() == (f"5 bars, {mm(made['bars'][-1]['length'])} – "
                               f"{mm(made['bars'][0]['length'])} mm long, "
                               f"{mm(w)} × {mm(d)} mm")
    dlg.close()


def test_the_dialog_shows_what_is_wrong(win):
    from volura import theme
    dlg = XylophoneDialog(win)
    # an unknown note: the line under the preview is red and the buttons are off
    dlg.low.setCurrentText("H9")
    assert "C3" in dlg.note.text()
    assert theme.color("invalid") in dlg.note.styleSheet()
    assert not dlg.to_sheet.isEnabled() and not dlg.to_model.isEnabled()
    # a known note again
    dlg.low.setCurrentText("C5")
    assert dlg.to_sheet.isEnabled() and dlg.to_model.isEnabled()
    # a high start with many bars leaves a bar too short to ring well
    dlg.low.setCurrentText("C7")
    dlg.count.setValue(25)
    dlg.scale.setCurrentIndex(2)
    assert "too short" in dlg.note.text()
    assert not dlg.to_sheet.isEnabled() and not dlg.to_model.isEnabled()
    dlg.close()


def test_the_preview_draws_the_xylophone_and_the_parts(win):
    dlg = XylophoneDialog(win)
    dlg.show()
    QCoreApplication.processEvents()
    img = dlg.preview.grab().toImage()
    a = np.frombuffer(img.bits(), dtype=np.uint8).reshape(img.height(), img.width(), 4)
    ink = int(np.count_nonzero(a[:, :, :3].min(axis=2) < 200))
    assert ink > 500, "the preview drew nothing"
    dlg.scale.setCurrentIndex(2)                      # chromatic: other bars, other holes
    QCoreApplication.processEvents()
    img = dlg.preview.grab().toImage()
    a = np.frombuffer(img.bits(), dtype=np.uint8).reshape(img.height(), img.width(), 4)
    chromatic = int(np.count_nonzero(a[:, :, :3].min(axis=2) < 200))
    assert chromatic > 200, "the preview drew nothing after a change"
    assert chromatic != ink, "the preview did not change with the scale"
    dlg.close()


def test_the_part_names_follow_the_language_picked_after_import():
    from volura import i18n
    old = i18n.language()
    try:
        i18n.set_language("en")
        names = [p.name for p in xylo(count=3)["panels"]]
        assert names[:3] == ["Bar", "Bar", "Bar"]
        assert names[3:5] == ["Rail", "Rail"]
        assert names[5:] == ["Spacer", "Spacer"]
        i18n.set_language("nl")
        names = [p.name for p in xylo(count=3)["panels"]]
        assert names[:3] == ["Staaf", "Staaf", "Staaf"]
        assert names[3:5] == ["Randje", "Randje"]
        assert names[5:] == ["Tussenplaat", "Tussenplaat"]
    finally:
        i18n.set_language(old or "en")