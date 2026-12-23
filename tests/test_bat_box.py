"""Bat boxes: the flat parts of a crevice box for bats, for the laser and the mill.

`volura.bat_box` draws a bat box as six flat panels — a back that reaches below the box as
the landing board, two narrow sides, a front in two plates with a ventilation slot between
them and a roof on their sloping tops — with the grooves the bats grip engraved on the
inside of the back and pilot holes marked for the screws, on the panels of
`volura.boxgen`, so the parts land on the worksheet and the assembled box shows in the 3D
model the same way the birdhouse does.

These tests (Qt offscreen) measure the panels of the box, the assembled box in 3D — no
overlap, the open bottom, the roof on the sides — the grooves, the ventilation slot, the
pilot holes of the joints, the refusals (a width, a gap or a landing out of range) and the
place in the interface (the dialog that remembers its settings, the layers in one undo
step).

Run with:  python -m pytest tests/test_bat_box.py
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
from volura import bat_box, boxgen  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

W, H, GAP, T = 250.0, 400.0, 20.0, 15.0
LANDING, VENT, PITCH = 100.0, 15.0, 10.0
OPTIONS = {"w": W, "h": H, "gap": GAP, "t": T, "landing": LANDING, "vent": VENT,
           "pitch": PITCH, "marks": True, "mode": "sheet"}


def ink(widget):
    """How many pixels of a widget are not white: what its paintEvent drew."""
    img = widget.grab().toImage().convertToFormat(QImage.Format_ARGB32)
    a = np.frombuffer(img.bits(), dtype=np.uint8).reshape(img.height(), img.width(), 4)
    return int(np.count_nonzero(a[:, :, :3].min(axis=2) < 200))


def clean(text):
    return text.replace("&", "").replace("…", "").replace("...", "").strip()


def menu_labels(win, title):
    for m in win.menuBar().findChildren(QMenu):
        if clean(m.title()) == title:
            return [clean(a.text()) for a in m.actions() if not a.isSeparator()]
    raise AssertionError(f"no menu {title}")


def bounds(man):
    """The (low, high) corners of the bounding box of a manifold."""
    return np.asarray(man.bounding_box(), dtype=float).reshape(2, 3)


@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()
    # every setting the bat box tests rely on, whatever an earlier test stored
    w.settings.batbox_w = W
    w.settings.batbox_h = H
    w.settings.batbox_gap = GAP
    w.settings.batbox_t = T
    w.settings.batbox_landing = LANDING
    w.settings.batbox_vent = VENT
    w.settings.batbox_pitch = PITCH
    w.settings.batbox_marks = True
    yield w
    w.doc.dirty = False
    w.close()


# ------------------------------------------------------------------ the panels

def test_the_default_box_is_a_back_two_sides_two_fronts_and_a_roof():
    made = bat_box.bat_box()
    names = [p.name for p in made["panels"]]
    assert len(names) == 6 and names.count("Back") == 1
    assert names.count("Side") == 2 and names.count("Front") == 2 and names.count("Roof") == 1
    assert all(len(p.points) >= 4 for p in made["panels"])
    assert set(made) >= {"panels", "cut", "engrave", "marks", "size", "note"}


def test_the_back_reaches_the_landing_below_the_sides():
    made = bat_box.bat_box()
    back, left, right = made["panels"][:3]
    assert float(back.points[:, 0].max()) == pytest.approx(W + 2.0 * T)
    assert float(back.points[:, 1].max()) == pytest.approx(H + LANDING)
    mans = boxgen.panels_to_manifolds(made["panels"])
    back_lo, back_hi = bounds(mans[0])
    for i in (1, 2):
        lo, _hi = bounds(mans[i])
        assert lo[2] == pytest.approx(0.0), "the sides stand on the bottom edge"
        assert back_lo[2] == pytest.approx(-LANDING), "the landing hangs below them"
        assert back_hi[2] == pytest.approx(float(left.points[:, 1].max()))


def test_the_chamber_between_the_back_and_the_front_is_the_gap_deep():
    made = bat_box.bat_box()
    mans = boxgen.panels_to_manifolds(made["panels"])
    _back_lo, back_hi = bounds(mans[0])
    front_lo, front_hi = bounds(mans[4])
    assert front_hi[1] == pytest.approx(T), "the front plate is t thick"
    assert back_hi[1] - front_hi[1] == pytest.approx(GAP + T)
    # the chamber: from the inner face of the front to the inner face of the back
    assert back_hi[1] - T - front_hi[1] == pytest.approx(GAP)
    assert float(made["size"][1]) == pytest.approx(GAP + 2.0 * T)


def test_the_sides_drop_ten_mm_to_the_front_so_the_roof_sheds_rain():
    made = bat_box.bat_box()
    left = made["panels"][1]
    pts = np.asarray(left.points, dtype=float)
    front = float(pts[np.isclose(pts[:, 0], 0.0), 1].max())
    back = float(pts[:, 1].max())
    assert back == pytest.approx(H)
    assert back - front == pytest.approx(bat_box.SIDE_DROP)
    assert float(pts[:, 0].max()) == pytest.approx(GAP), "the side is as deep as the chamber"


def test_the_box_is_open_at_the_bottom():
    """The entrance is the open bottom between front and back: nothing may close the
    space between them at the bottom edge of the sides."""
    made = bat_box.bat_box()
    mans = boxgen.panels_to_manifolds(made["panels"])
    probe = mf.Manifold.cube([W - 2.0 * T - 2.0, GAP - 1.0, 20.0]) \
        .translate([T + 1.0, T + 0.5, 0.0])
    for man, p in zip(mans, made["panels"]):
        hit = mf.Manifold.batch_boolean([man, probe], mf.OpType.Intersect).volume()
        assert hit < 1e-6, f"{p.name} closes the bottom of the box"


# ------------------------------------------------------------------ the assembled box

def test_no_two_panels_of_the_box_overlap():
    made = bat_box.bat_box()
    mans = boxgen.panels_to_manifolds(made["panels"])
    for a in range(len(mans)):
        for b in range(a + 1, len(mans)):
            hit = mf.Manifold.batch_boolean([mans[a], mans[b]], mf.OpType.Intersect)
            assert hit.volume() < 1.0, f"{made['panels'][a].name} and " \
                                       f"{made['panels'][b].name} overlap"


def test_the_roof_lies_on_the_sides_and_overhangs_the_front():
    made = bat_box.bat_box()
    panels = made["panels"]
    roof = panels[5]
    M = np.asarray(roof.matrix(), dtype=float)
    origin, normal = roof.placed([[0.0, 0.0]])[0], M[:3, 2]
    for side in panels[1:3]:
        pts = np.asarray(side.points, dtype=float)
        top = side.placed(pts[np.isclose(pts[:, 1], pts[:, 1].max())])
        assert float(np.abs((top - origin) @ normal).max()) < 0.5, \
            "the roof does not lie on the top edge of the side"
    # the front edge of the roof reaches ROOF_FRONT_OVERHANG in front of the front plate
    pts = np.asarray(roof.points, dtype=float)
    front_edge = roof.placed(np.array([[0.0, 0.0], [pts[:, 0].max(), 0.0]]))
    assert float(front_edge[:, 1].max()) == pytest.approx(-bat_box.ROOF_FRONT_OVERHANG)
    assert float(front_edge[:, 1].max()) < bounds(boxgen.panels_to_manifolds(panels)[4])[0][1]
    # and it reaches over the sides at both ends
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    assert float(hi[0] - lo[0]) == pytest.approx(W + 2.0 * T + 2.0 * bat_box.ROOF_SIDE_OVERHANG)


def test_the_box_holds_at_the_edge_of_the_range():
    """The widest and the narrowest box the core allows: both front plates keep a height
    and no panel runs into another."""
    for kw in ({"w": bat_box.WIDTH_MIN, "h": bat_box.HEIGHT_MIN, "gap": bat_box.GAP_MIN,
                "t": bat_box.THICKNESS_MAX, "vent": bat_box.VENT_MAX,
                "landing": bat_box.LANDING_MIN},
               {"w": bat_box.WIDTH_MAX, "h": bat_box.HEIGHT_MAX, "gap": bat_box.GAP_MAX,
                "t": bat_box.THICKNESS_MIN, "vent": bat_box.VENT_MIN,
                "landing": bat_box.LANDING_MAX}):
        panels = bat_box.bat_box(**kw)["panels"]
        assert float(panels[3].points[:, 1].max()) > 0.0, "the upper plate collapsed"
        assert float(panels[4].points[:, 1].max()) > 0.0, "the lower plate collapsed"
        mans = boxgen.panels_to_manifolds(panels)
        for a in range(len(mans)):
            for b in range(a + 1, len(mans)):
                hit = mf.Manifold.batch_boolean([mans[a], mans[b]], mf.OpType.Intersect)
                assert hit.volume() < 1.0, "the panels overlap at the edge of the range"


# ------------------------------------------------------------------ the grooves

def test_the_grooves_run_across_the_whole_inside_of_the_back():
    made = bat_box.bat_box(groove_pitch=PITCH)
    back = made["panels"][0]
    Wp = float(back.points[:, 0].max())
    back_h = float(back.points[:, 1].max())
    grooves = [g for g in made["engrave"] if g["panel"] == 0]
    assert grooves, "the back carries grooves"
    vs = [float(g["v"]) for g in grooves]
    assert vs[0] == pytest.approx(0.0), "the first groove lies at the bottom of the landing"
    assert vs == pytest.approx([i * PITCH for i in range(len(vs))]), "every groove_pitch apart"
    assert vs[-1] + bat_box.GROOVE_W <= back_h, "the last groove is under the roof line"
    assert vs[-1] + PITCH + bat_box.GROOVE_W > back_h, "the next one would be over it"
    for g in grooves:
        q = np.asarray(g["loop"], dtype=float)
        assert float(q[:, 0].min()) == pytest.approx(0.0), "across the whole width"
        assert float(q[:, 0].max()) == pytest.approx(Wp)
        assert float(q[:, 1].max()) - float(q[:, 1].min()) == pytest.approx(bat_box.GROOVE_W)
        assert float(q[:, 1].min()) == pytest.approx(float(g["v"]))
        assert len(q) == 4 and np.allclose(q, np.asarray(g["loop"], dtype=float))
    # they are laid out with their panel, so they stay on the back on the worksheet
    spans = [np.asarray(p["loop"], dtype=float) for p in made["cut"] if p["panel"] == 0]
    lo = min(float(q[:, 0].min()) for q in spans)
    hi = max(float(q[:, 0].max()) for q in spans)
    for g in grooves:
        q = np.asarray(g["loop"], dtype=float)
        assert float(q[:, 0].min()) >= lo - 1e-9 and float(q[:, 0].max()) <= hi + 1e-9


def test_the_grooves_follow_the_pitch_and_stop_at_the_roof():
    for pitch in (bat_box.PITCH_MIN, 7.5, bat_box.PITCH_MAX):
        made = bat_box.bat_box(groove_pitch=pitch)
        back_h = float(made["panels"][0].points[:, 1].max())
        vs = [float(g["v"]) for g in made["engrave"]]
        assert vs and vs[-1] + bat_box.GROOVE_W <= back_h + 1e-9
        assert len(vs) == int((back_h - bat_box.GROOVE_W) // pitch) + 1


# ------------------------------------------------------------------ the front

def test_the_ventilation_slot_is_between_the_two_front_plates():
    made = bat_box.bat_box(vent=VENT)
    upper, lower = made["panels"][3], made["panels"][4]
    mans = boxgen.panels_to_manifolds(made["panels"])
    upper_lo, _upper_hi = bounds(mans[3])
    _lower_lo, lower_hi = bounds(mans[4])
    assert upper_lo[2] - lower_hi[2] == pytest.approx(VENT), "the slot is vent mm wide"
    assert lower_hi[2] == pytest.approx(bat_box.FRONT_SPLIT * H - VENT)
    assert upper_lo[2] == pytest.approx(bat_box.FRONT_SPLIT * H)
    assert float(upper.points[:, 0].max()) == pytest.approx(W + 2.0 * T)
    # the slot lies between the plates: a probe in it touches nothing
    probe = mf.Manifold.cube([W - 2.0 * T - 2.0, T - 1.0, VENT - 1.0]) \
        .translate([T + 1.0, 0.5, lower_hi[2] + 0.5])
    for man, p in zip(mans, made["panels"]):
        hit = mf.Manifold.batch_boolean([man, probe], mf.OpType.Intersect).volume()
        assert hit < 1e-6, f"{p.name} closes the ventilation slot"


def test_the_back_carries_two_keyholes_to_hang_it_on():
    made = bat_box.bat_box()
    back = made["panels"][0]
    holes = list(getattr(back, "holes", ()))
    assert len(holes) == 2, "two keyholes"
    back_h = float(back.points[:, 1].max())
    Wp = float(back.points[:, 0].max())
    loops = [np.asarray(q, dtype=float) for q in holes]
    # the centre of the round part: the top of the loop is the top of the circle
    centres = sorted((float(q[:, 0].mean()), float(q[:, 1].max()) - 0.5 * bat_box.KEY_D)
                     for q in loops)
    for (cx, cy) in centres:
        assert 0.0 < cx < Wp
        assert cy == pytest.approx(back_h - bat_box.KEY_IN, abs=0.01), \
            "near the top of the back"
    assert centres[1][0] - centres[0][0] == pytest.approx(bat_box.KEY_SPACING)
    for q in loops:
        # the round hole on top, the slot hanging below it: the lowest point of the loop is
        # the bottom of the slot, KEY_SLOT_L under the centre of the hole
        assert float(q[:, 1].min()) == pytest.approx(back_h - bat_box.KEY_IN
                                                     - bat_box.KEY_SLOT_L)
        assert float(q[:, 1].max()) == pytest.approx(back_h - bat_box.KEY_IN
                                                     + 0.5 * bat_box.KEY_D, abs=0.01)
        width = float(q[:, 0].max()) - float(q[:, 0].min())
        assert width == pytest.approx(bat_box.KEY_D), "the round part is the widest"


# ------------------------------------------------------------------ the pilot holes

def test_the_pilot_holes_lie_at_half_the_thickness_from_the_edge_they_screw_into():
    made = bat_box.bat_box(t=T, pilot_d=3.0)
    panels = made["panels"]
    marks = made["marks"]
    # the parts lie out in a row: every panel has its own place on the worksheet
    span = {}
    for i in range(len(panels)):
        pts = np.vstack([np.asarray(p["loop"], dtype=float)
                         for p in made["cut"] if p["panel"] == i])
        span[i] = (float(pts[:, 0].min()), float(pts[:, 0].max()),
                   float(pts[:, 1].min()), float(pts[:, 1].max()))
    back_x0, back_x1 = span[0][0], span[0][1]
    roof_x0, roof_x1 = span[5][0], span[5][1]
    over = bat_box.ROOF_SIDE_OVERHANG
    # the joint every hole belongs to, and the x of the edge it screws into
    joints = {"back-left": (0, back_x0 + 0.5 * T), "back-right": (0, back_x1 - 0.5 * T),
              "upper-left": (3, span[3][0] + 0.5 * T), "upper-right": (3, span[3][1] - 0.5 * T),
              "lower-left": (4, span[4][0] + 0.5 * T), "lower-right": (4, span[4][1] - 0.5 * T),
              "roof-left": (5, roof_x0 + over + 0.5 * T),
              "roof-right": (5, roof_x1 - over - 0.5 * T)}
    groups = {name: [] for name in joints}
    for mark in marks:
        i = mark["panel"]
        centre = np.asarray(mark["centre"], dtype=float)
        assert mark["d"] == pytest.approx(3.0)
        x0, x1, y0, y1 = span[i]
        assert x0 - 1e-9 <= centre[0] <= x1 + 1e-9, "a pilot hole beside its panel"
        assert y0 - 1e-9 <= centre[1] <= y1 + 1e-9, "a pilot hole over its panel"
        near = [name for name, (pi, x) in joints.items()
                if pi == i and abs(centre[0] - x) < 0.01]
        assert len(near) == 1, f"a pilot hole at {centre} fits no joint"
        groups[near[0]].append(centre)
    for name, spots in groups.items():
        assert len(spots) >= bat_box.PILOT_MIN, f"{name}: fewer than two pilot holes"
    # the run into the sides of the back stays over the sides, not in the landing board
    for c in groups["back-left"] + groups["back-right"]:
        assert c[1] >= span[0][2] + LANDING - 1e-9, "a pilot hole in the landing board"
        assert c[1] <= span[0][3] + 1e-9, "a pilot hole above the roof line"
    for name in ("upper", "lower"):
        for c in groups[name + "-left"] + groups[name + "-right"]:
            assert span[3 if name == "upper" else 4][3] - 1e-9 >= c[1], \
                f"a pilot hole over the {name} front plate"
    for c in groups["roof-left"] + groups["roof-right"]:
        assert span[5][3] - 1e-9 >= c[1]
    assert float(panels[1].points[:, 1].max()) == pytest.approx(H), \
        "the side is h high at its back edge"


def test_the_pilot_holes_never_crowd_and_never_run_out():
    for t in (bat_box.THICKNESS_MIN, T, bat_box.THICKNESS_MAX):
        for h in (bat_box.HEIGHT_MIN, bat_box.HEIGHT_MAX):
            made = bat_box.bat_box(w=bat_box.WIDTH_MIN, h=h, t=t,
                                   landing=bat_box.LANDING_MIN)
            spans = {}
            for mark in made["marks"]:
                spans.setdefault(mark["panel"], []).append(float(mark["centre"][1]))
            for i, vs in spans.items():
                vs = sorted(vs)
                assert len(vs) >= bat_box.PILOT_MIN
                gaps = np.diff(vs)
                assert gaps.max() <= bat_box.PILOT_PITCH + 1e-6, \
                    f"panel {i}: the holes are further than {bat_box.PILOT_PITCH} mm apart"


# ------------------------------------------------------------------ the layout

def test_the_parts_lie_out_in_a_row_with_the_grooves_and_the_marks_on_their_panel():
    made = bat_box.bat_box()
    assert len(made["cut"]) == 8, "six outlines and the two keyholes"
    spans = []
    for i in range(len(made["panels"])):
        pts = np.vstack([np.asarray(p["loop"], dtype=float)
                         for p in made["cut"] if p["panel"] == i])
        spans.append((float(pts[:, 0].min()), float(pts[:, 0].max())))
    for (_x0, x1), (nx0, _nx1) in zip(spans, spans[1:]):
        assert nx0 - x1 == pytest.approx(bat_box.LAYOUT_GAP, abs=1e-6), \
            "the parts stand in a row with a gap"
    for part in made["engrave"] + made["marks"]:
        x0, x1 = spans[part["panel"]]
        q = np.asarray(part["loop"], dtype=float)
        assert float(q[:, 0].min()) >= x0 - 1e-9
        assert float(q[:, 0].max()) <= x1 + 1e-9, "the groove or the mark lies with its panel"


def test_the_note_names_the_chamber_and_the_pitch():
    made = bat_box.bat_box(gap=GAP, groove_pitch=PITCH)
    assert f"{GAP:g}" in made["note"] and f"{PITCH:g}" in made["note"]


# ------------------------------------------------------------------ the refusals

@pytest.mark.parametrize("kwargs", [{"w": 100.0}, {"w": 600.0}, {"h": 200.0}, {"h": 900.0},
                                    {"gap": 40.0}, {"gap": 8.0}, {"landing": 300.0},
                                    {"landing": 20.0}, {"vent": 40.0}, {"vent": -5.0},
                                    {"t": 5.0}, {"t": 30.0}, {"groove_pitch": 1.0},
                                    {"pilot_d": 0.0}])
def test_the_sizes_out_of_range_are_refused(kwargs):
    with pytest.raises(ValueError):
        bat_box.bat_box(**kwargs)


def test_the_refusals_say_what_is_wrong():
    with pytest.raises(ValueError) as err:
        bat_box.bat_box(w=100.0)
    assert "inner width" in str(err.value)
    with pytest.raises(ValueError) as err:
        bat_box.bat_box(gap=40.0)
    assert "chamber gap" in str(err.value)
    with pytest.raises(ValueError) as err:
        bat_box.bat_box(landing=300.0)
    assert "landing board" in str(err.value)


# ------------------------------------------------------------------ the command

def test_the_command_puts_the_bat_box_on_the_layers_in_one_undo_step(win, monkeypatch):
    def fill(dlg):
        dlg.marks.setChecked(True)
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    made = bat_box.bat_box()
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    added = win.bat_box_dialog()
    assert added and len(added) == len(made["cut"]) + len(made["engrave"]) + len(made["marks"])
    assert len(win.doc.undo_stack) == steps + 1, "the bat box is not one undo step"
    sheet = win.doc.sheet
    cut = sheet.default_layer("cut")
    engrave = sheet.default_layer("engrave")
    assert len([p for p in sheet.paths if p.layer == cut]) == len(made["cut"]), \
        "the parts go on the cut layer"
    assert len([p for p in sheet.paths if p.layer == engrave]) == \
        len(made["engrave"]) + len(made["marks"]), "the grooves and the marks on the engrave"
    assert all(p.closed and p.filled for p in added)
    assert all(p in win.sheet_view.selected_paths() for p in added)
    assert "bat box" in win.hint.text()
    win.doc.undo()
    assert sheet.paths == before, "one undo step takes the whole bat box away"


def test_the_grooves_go_on_whether_the_marks_are_asked_for_or_not(win):
    win.make_bat_box_sheet({**OPTIONS, "marks": False})
    sheet = win.doc.sheet
    cut = sheet.default_layer("cut")
    engrave = sheet.default_layer("engrave")
    made = bat_box.bat_box()
    assert len([p for p in sheet.paths if p.layer == cut]) == len(made["cut"])
    assert len([p for p in sheet.paths if p.layer == engrave]) == len(made["engrave"]), \
        "without the marks only the grooves are engraved"


def test_the_command_can_place_the_assembled_box(win, monkeypatch):
    def fill(dlg):
        dlg.mode = dlg.MODEL
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    made = bat_box.bat_box()
    groups = win.bat_box_dialog()
    assert groups is not None and len(groups) == len(made["panels"])
    assert "bat box" in win.hint.text()


def test_the_dialog_starts_at_the_last_values_and_remembers_the_new_ones(win, monkeypatch):
    seen = []

    def fill(dlg):
        seen.append((dlg.w.value(), dlg.h.value(), dlg.gap.value(), dlg.t.value(),
                     dlg.landing.value(), dlg.vent.value(), dlg.pitch.value(),
                     dlg.marks.isChecked()))
        if len(seen) == 1:
            dlg.w.setValue(300.0)
            dlg.gap.setValue(25.0)
            dlg.pitch.setValue(12.0)
            dlg.marks.setChecked(False)
            return QDialog.Accepted
        return QDialog.Rejected

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.bat_box_dialog()
    assert seen[0] == (pytest.approx(W), pytest.approx(H), pytest.approx(GAP),
                       pytest.approx(T), pytest.approx(LANDING), pytest.approx(VENT),
                       pytest.approx(PITCH), True)
    assert (win.settings.batbox_w, win.settings.batbox_gap, win.settings.batbox_pitch,
            win.settings.batbox_marks) == \
        (pytest.approx(300.0), pytest.approx(25.0), pytest.approx(12.0), False)
    s = app_module.Settings()
    assert (s.batbox_w, s.batbox_gap) == (pytest.approx(300.0), pytest.approx(25.0))
    win.bat_box_dialog()
    assert seen[1] == (pytest.approx(300.0), pytest.approx(H), pytest.approx(25.0),
                       pytest.approx(T), pytest.approx(LANDING), pytest.approx(VENT),
                       pytest.approx(12.0), False), \
        "the next dialog starts where the last one left off"


def test_the_dialog_says_what_it_cuts_and_hangs_it_where(win):
    from volura.sheet_dialogs import BatBoxDialog
    dlg = BatBoxDialog(win)
    QCoreApplication.processEvents()
    assert dlg.info.text() == "6 parts, chamber 20 mm"
    assert dlg.note.text().startswith("Use rough-sawn, untreated wood")
    assert ink(dlg.preview) > 100, "the preview drew nothing"
    assert dlg.to_sheet.isEnabled() and dlg.to_model.isEnabled()
    dlg.gap.setValue(25.0)
    QCoreApplication.processEvents()
    assert dlg.info.text() == "6 parts, chamber 25 mm"
    dlg.close()


def test_the_bat_box_follows_the_insect_hotel_in_the_laser_and_mill_menu(win):
    labels = menu_labels(win, "Laser and Mill")
    assert labels.index("Bat Box") == labels.index("Insect Hotel") + 1


def test_every_pilot_hole_screws_into_another_panel():
    """Review: a screw through a pilot hole lands in the panel behind it - the roof's
    holes once ran over the whole roof, and one of them sat in the front overhang."""
    import manifold3d as mf
    from volura import boxgen
    for gap in (bat_box.GAP_MIN, 20.0, bat_box.GAP_MAX):
        for t in (bat_box.THICKNESS_MIN, T, bat_box.THICKNESS_MAX):
            panels = bat_box.bat_box(gap=gap, t=t)["panels"]
            mans = boxgen.panels_to_manifolds(panels)
            for pi, centre, _d in bat_box._pilot_marks(panels, t, 3.0):
                M = np.asarray(panels[pi].matrix(), dtype=float)
                n = M[:3, 2] / np.linalg.norm(M[:3, 2])
                p0 = np.asarray(panels[pi].placed([centre])[0], dtype=float)
                hit = False
                for probe in (p0 + n * (t + 3.0), p0 - n * 3.0, p0 - n * (t + 3.0),
                              p0 + n * 3.0):
                    cube = mf.Manifold.cube([0.4, 0.4, 0.4], True).translate(list(probe))
                    if any(j != pi and (m ^ cube).volume() > 1e-4
                           for j, m in enumerate(mans)):
                        hit = True
                        break
                assert hit, f"gap {gap}, t {t}: the pilot hole {centre} of panel {pi} " \
                            "screws into nothing"
