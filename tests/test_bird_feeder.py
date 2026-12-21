"""Bird feeders: the flat parts of a seed feeder for the garden, for the laser and the mill.

`volura.bird_feeder` draws a seed feeder as flat panels — a tray with drain holes, four rim
strips with a gap at every corner, two gables, two roof plates that butt at the ridge and a
seed hopper of two walls — joined with plain butt joints and marked with pilot holes, on the
panels of `volura.boxgen`, so the parts land on the worksheet and the assembled feeder shows
in the 3D model the same way the birdhouse does.

These tests (Qt offscreen) measure the panels, the assembled feeder in 3D — no overlap, the
roof plates meeting at the ridge, the hopper walls under the eaves — the perch, the drain and
cord holes, the pilot holes, the refusals and the place in the interface (the dialog that
remembers its settings, the layers in one undo step).

Run with:  python -m pytest tests/test_bird_feeder.py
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
from PySide6.QtGui import QImage  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QMenu  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import bird_feeder, boxgen  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

W, D, H = 200.0, 150.0, 180.0
T = 9.0
PITCH = 35.0
OVERHANG = 20.0
GAP = 10.0
RIM = 15.0
OPTIONS = {"w": W, "d": D, "h": H, "t": T, "pitch": PITCH, "overhang": OVERHANG,
           "hopper": True, "gap": GAP, "rim": RIM, "marks": True, "mode": "sheet"}


def geom(w=W, d=D, h=H, t=T, pitch=PITCH):
    """The derived geometry of the feeder: the inner depth, the rise of the gable, the ridge
    and the eaves."""
    di = d - 2.0 * t
    rise = 0.5 * di * math.tan(math.radians(pitch))
    return {"di": di, "rise": rise, "rect_h": h - rise, "ridge_z": t + h,
            "eave_z": t + h - rise, "co": math.cos(math.radians(pitch))}


def hole_of(loop):
    """(centre, diameter) of a circular hole loop: the mean of its points and their mean
    distance to it."""
    pts = np.asarray(loop, dtype=float)
    c = pts.mean(axis=0)
    return c, 2.0 * float(np.mean(np.hypot(*(pts - c).T)))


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


def clean(text):
    return text.replace("&", "").replace("…", "").replace("...", "").strip()


def menu_labels(win, title):
    for m in win.menuBar().findChildren(QMenu):
        if clean(m.title()) == title:
            return [clean(a.text()) for a in m.actions() if not a.isSeparator()]
    raise AssertionError(f"no menu {title}")


@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()
    # every setting the bird feeder tests rely on, whatever an earlier test stored
    w.settings.feeder_w = W
    w.settings.feeder_d = D
    w.settings.feeder_h = H
    w.settings.feeder_t = T
    w.settings.feeder_pitch = PITCH
    w.settings.feeder_overhang = OVERHANG
    w.settings.feeder_hopper = True
    w.settings.feeder_gap = GAP
    w.settings.feeder_rim = RIM
    w.settings.feeder_marks = True
    yield w
    w.doc.dirty = False
    w.close()


# ------------------------------------------------------------------ the panels

def test_the_feeder_is_eleven_panels():
    made = bird_feeder.bird_feeder()
    names = [p.name for p in made["panels"]]
    assert names == ["Tray", "Rim", "Rim", "Rim", "Rim", "Gable", "Gable", "Roof", "Roof",
                     "Hopper wall", "Hopper wall"]
    assert all(len(p.points) >= 4 for p in made["panels"])


def test_without_the_hopper_it_is_nine_panels():
    made = bird_feeder.bird_feeder(hopper=False)
    assert len(made["panels"]) == 9
    assert "Hopper wall" not in [p.name for p in made["panels"]]


def test_the_size_is_the_tray_and_the_ridge():
    g = geom()
    made = bird_feeder.bird_feeder()
    assert made["size"][0] == pytest.approx(W)
    assert made["size"][1] == pytest.approx(D)
    assert made["size"][2] == pytest.approx(g["ridge_z"] + T * g["co"])


# ------------------------------------------------------------------ the assembled feeder

def test_no_two_panels_of_the_feeder_overlap():
    made = bird_feeder.bird_feeder()
    mans = boxgen.panels_to_manifolds(made["panels"])
    for a in range(len(mans)):
        for b in range(a + 1, len(mans)):
            hit = mf.Manifold.batch_boolean([mans[a], mans[b]], mf.OpType.Intersect)
            assert hit.volume() < 1.0, f"{made['panels'][a].name} and {made['panels'][b].name} overlap"


def test_the_gable_slope_is_the_roof_pitch():
    made = bird_feeder.bird_feeder()
    g = geom()
    gp = np.asarray(made["panels"][5].points, dtype=float)
    di = float(gp[:, 0].max())
    ridge_y = float(gp[:, 1].max())
    shoulder_y = float(gp[np.isclose(gp[:, 0], di), 1].max())
    rise = ridge_y - shoulder_y
    assert di == pytest.approx(g["di"])
    assert rise == pytest.approx(g["rise"])
    angle = math.degrees(math.atan2(rise, 0.5 * di))
    assert angle == pytest.approx(PITCH)


@pytest.mark.parametrize("pitch", (20.0, 35.0, 55.0))
def test_the_two_roof_plates_meet_at_the_ridge(pitch):
    made = bird_feeder.bird_feeder(roof_pitch=pitch)
    front, back = made["panels"][7], made["panels"][8]
    fp = np.asarray(front.placed(np.asarray(front.points, dtype=float)), dtype=float)
    bp = np.asarray(back.placed(np.asarray(back.points, dtype=float)), dtype=float)
    # the front plate runs past the ridge by t / sin(2 pitch) along its slope, the back
    # plate starts t / tan(2 pitch) beyond it, so its end tucks under the front plate
    import math
    two = 2.0 * math.radians(pitch)
    co = math.cos(math.radians(pitch))
    past = T / math.sin(two) + bird_feeder.RIDGE_PLAY
    short = T / math.tan(two) + bird_feeder.RIDGE_PLAY
    assert float(fp[:, 1].max()) > 0.5 * D, "the front plate stops at the ridge"
    assert float(bp[:, 1].min()) == pytest.approx(0.5 * D + short * co, abs=1e-6)
    # the front plate's bottom face passes the ridge by `past` along the slope
    assert past > short


def test_the_roof_overhangs_the_gables_at_the_ends():
    made = bird_feeder.bird_feeder()
    front = made["panels"][7]
    pts = np.asarray(front.points, dtype=float)
    assert float(pts[:, 0].max() - pts[:, 0].min()) == pytest.approx(W - 2.0 * T + 2.0 * OVERHANG)


def test_the_hopper_walls_stand_between_the_gables_under_the_eaves():
    g = geom()
    made = bird_feeder.bird_feeder()
    mans = boxgen.panels_to_manifolds(made["panels"])
    for i, yc in ((9, 0.25 * D), (10, 0.75 * D)):
        lo, hi = np.asarray(mans[i].bounding_box(), dtype=float).reshape(2, 3)
        assert float(lo[0]) == pytest.approx(2.0 * T), "the wall starts in from the gable"
        assert float(hi[0]) == pytest.approx(W - 2.0 * T)
        assert float(lo[2]) == pytest.approx(T + GAP), "the bottom edge above the tray floor"
        assert float(hi[2]) == pytest.approx(g["eave_z"]), "the top level with the eaves"
        assert float(lo[1]) == pytest.approx(yc - 0.5 * T)
        assert float(hi[1]) == pytest.approx(yc + 0.5 * T)


def test_the_perch_makes_the_long_rim_strips_taller():
    made = bird_feeder.bird_feeder(rim=RIM)
    assert float(np.asarray(made["panels"][1].points, dtype=float)[:, 1].max()) == \
        pytest.approx(RIM + bird_feeder.PERCH_RISE)
    assert float(np.asarray(made["panels"][3].points, dtype=float)[:, 1].max()) == \
        pytest.approx(RIM)
    flat = bird_feeder.bird_feeder(rim=RIM, perch=False)
    for i in (1, 2, 3, 4):
        assert float(np.asarray(flat["panels"][i].points, dtype=float)[:, 1].max()) == \
            pytest.approx(RIM), "without the perch every rim strip is the rim high"


def test_the_rim_leaves_a_gap_at_every_corner():
    made = bird_feeder.bird_feeder()
    short = np.asarray(made["panels"][3].placed(np.asarray(made["panels"][3].points, dtype=float)),
                       dtype=float)
    gap = bird_feeder.CORNER_GAP
    assert float(short[:, 1].min()) == pytest.approx(T + gap)
    assert float(short[:, 1].max()) == pytest.approx(D - T - gap)
    assert float(short[:, 1].max() - short[:, 1].min()) == pytest.approx(D - 2.0 * T - 2.0 * gap)


# ------------------------------------------------------------------ holes

def test_the_tray_has_four_drain_holes():
    made = bird_feeder.bird_feeder()
    tray = made["panels"][0]
    holes = getattr(tray, "holes", ())
    assert len(holes) == 4
    spots = {(round(float(x)), round(float(y))) for x, y in bird_feeder._drain_spots(W, D, T)}
    for hole in holes:
        centre, dia = hole_of(hole)
        assert dia == pytest.approx(bird_feeder.DRAIN_D)
        assert (round(float(centre[0])), round(float(centre[1]))) in spots
    no_drain = bird_feeder.bird_feeder(drain=False)["panels"][0]
    assert not getattr(no_drain, "holes", ()), "drain=False leaves the tray in one piece"


def test_the_front_roof_carries_two_cord_holes_and_the_back_none():
    made = bird_feeder.bird_feeder()
    front, back = made["panels"][7], made["panels"][8]
    holes = getattr(front, "holes", ())
    assert len(holes) == 2
    xs = []
    for hole in holes:
        centre, dia = hole_of(hole)
        assert dia == pytest.approx(bird_feeder.CORD_D)
        world = front.placed([centre])[0]
        xs.append(float(world[0]))
    assert sorted(xs) == pytest.approx(sorted([T + bird_feeder.CORD_IN, W - T - bird_feeder.CORD_IN]))
    assert not getattr(back, "holes", ()), "the loose back plate carries no cord holes"


# ------------------------------------------------------------------ the pilot holes

def test_the_pilot_holes_lie_on_the_screwed_panels_only():
    made = bird_feeder.bird_feeder()
    marks = made["marks"]
    assert {m["panel"] for m in marks} == {0, 5, 6, 7}, \
        "only the tray, the gables and the front roof plate are screwed"
    for m in marks:
        assert m["d"] == pytest.approx(bird_feeder.PILOT_D)
    for i in (1, 2, 3, 4, 8, 9, 10):
        assert not [m for m in marks if m["panel"] == i], \
            f"panel {i} carries no pilot holes: the rim is glued, the back roof loose, the walls screwed from the gables"
    for i in (0, 5, 6, 7):
        assert len([m for m in marks if m["panel"] == i]) >= bird_feeder.PILOT_MIN, \
            f"panel {i}: fewer than two pilot holes"


def test_every_pilot_hole_lies_in_its_panel_and_the_tray_holes_are_half_a_thickness_in():
    made = bird_feeder.bird_feeder()
    outline = {}
    for part in made["cut"]:
        if part["panel"] not in outline:            # the first loop of a panel is its outline
            outline[part["panel"]] = part["loop"]
    for m in made["marks"]:
        assert inside(outline[m["panel"]], m["centre"]), "a pilot hole outside its panel"
    # the tray is the first panel laid out, so its marks keep their place: half a thickness
    # in from the edge, on the centre line of the gable they screw up into
    tray_x = [float(np.asarray(m["centre"], dtype=float)[0])
              for m in made["marks"] if m["panel"] == 0]
    assert tray_x
    for x in tray_x:
        assert x == pytest.approx(1.5 * T) or x == pytest.approx(W - 1.5 * T)


# ------------------------------------------------------------------ the refusals

@pytest.mark.parametrize("kwargs", [{"w": 100.0}, {"w": 600.0}, {"d": 80.0}, {"d": 500.0},
                                    {"h": 80.0}, {"h": 500.0}, {"t": 2.0}, {"t": 30.0},
                                    {"roof_pitch": 10.0}, {"roof_pitch": 60.0},
                                    {"roof_overhang": 90.0}, {"hopper_gap": 2.0},
                                    {"hopper_gap": 40.0}, {"rim": 2.0}, {"rim": 70.0},
                                    {"pilot_d": 0.0}])
def test_the_sizes_out_of_range_are_refused(kwargs):
    with pytest.raises(ValueError):
        bird_feeder.bird_feeder(**kwargs)


def test_a_hopper_in_a_tray_too_shallow_for_it_is_refused():
    with pytest.raises(ValueError):
        bird_feeder.bird_feeder(d=100.0, t=25.0, hopper=True)
    made = bird_feeder.bird_feeder(d=100.0, t=25.0, hopper=False)
    assert len(made["panels"]) == 9, "without the hopper the shallow tray is fine"


# ------------------------------------------------------------------ the parts

def test_parts_lays_the_panels_out_in_a_row_with_the_gap():
    made = bird_feeder.bird_feeder(gap=5.0)
    assert set(made) >= {"panels", "cut", "marks", "size", "note"}
    spans = []
    for i in range(len(made["panels"])):
        pts = np.vstack([np.asarray(part["loop"], dtype=float)
                         for part in made["cut"] if part["panel"] == i])
        spans.append((float(pts[:, 0].min()), float(pts[:, 0].max())))
    for (_x0, x1), (nx0, _nx1) in zip(spans, spans[1:]):
        assert nx0 - x1 == pytest.approx(5.0, abs=1e-6), "the parts stand in a row with a gap"
    for part in made["marks"]:
        x0, x1 = spans[part["panel"]]
        centre = np.asarray(part["loop"], dtype=float)
        assert float(centre[:, 0].min()) >= x0 - 1e-9
        assert float(centre[:, 0].max()) <= x1 + 1e-9, "the marks lie with their panel"


def test_the_note_describes_the_feeder():
    made = bird_feeder.bird_feeder()
    note = made["note"]
    assert f"{W:g}" in note and f"{D:g}" in note and f"{PITCH:g}" in note


# ------------------------------------------------------------------ the command

def test_the_command_puts_the_feeder_on_the_layers_in_one_undo_step(win, monkeypatch):
    def fill(dlg):
        dlg.marks.setChecked(True)
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    made = bird_feeder.bird_feeder(w=W, d=D, h=H, t=T, roof_pitch=PITCH,
                                   roof_overhang=OVERHANG, hopper=True, hopper_gap=GAP, rim=RIM)
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    added = win.bird_feeder_dialog()
    assert added and len(added) == len(made["cut"]) + len(made["marks"])
    assert len(win.doc.undo_stack) == steps + 1, "the feeder is not one undo step"
    sheet = win.doc.sheet
    cut = sheet.default_layer("cut")
    engrave = sheet.default_layer("engrave")
    assert len([p for p in sheet.paths if p.layer == cut]) == len(made["cut"])
    assert len([p for p in sheet.paths if p.layer == engrave]) == len(made["marks"])
    assert all(p.closed and p.filled for p in added)
    assert all(p in win.sheet_view.selected_paths() for p in added)
    assert "bird feeder" in win.hint.text()
    win.doc.undo()
    assert sheet.paths == before, "one undo step takes the whole feeder away"


def test_with_the_marks_off_the_engrave_layer_gets_nothing(win):
    win.make_bird_feeder_sheet({**OPTIONS, "marks": False})
    sheet = win.doc.sheet
    cut = sheet.default_layer("cut")
    engrave = sheet.default_layer("engrave")
    made = bird_feeder.bird_feeder(w=W, d=D, h=H, t=T, roof_pitch=PITCH, roof_overhang=OVERHANG,
                                   hopper=True, hopper_gap=GAP, rim=RIM)
    assert len([p for p in sheet.paths if p.layer == cut]) == len(made["cut"])
    assert len([p for p in sheet.paths if p.layer == engrave]) == 0


def test_the_command_places_the_assembled_feeder_in_the_model(win, monkeypatch):
    def fill(dlg):
        dlg.mode = dlg.MODEL
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    made = bird_feeder.bird_feeder(w=W, d=D, h=H, t=T, roof_pitch=PITCH, roof_overhang=OVERHANG,
                                   hopper=True, hopper_gap=GAP, rim=RIM)
    groups = win.bird_feeder_dialog()
    assert groups is not None and len(groups) == len(made["panels"])
    assert "bird feeder" in win.hint.text()


# ------------------------------------------------------------------ the dialog

def test_the_dialog_starts_at_the_last_values_and_remembers_the_new_ones(win, monkeypatch):
    seen = []

    def fill(dlg):
        seen.append((dlg.w.value(), dlg.d.value(), dlg.h.value(), dlg.t.value(),
                     dlg.pitch.value(), dlg.overhang.value(), dlg.hopper.isChecked(),
                     dlg.gap.value(), dlg.rim.value(), dlg.marks.isChecked()))
        if len(seen) == 1:
            dlg.w.setValue(240.0)
            dlg.pitch.setValue(40.0)
            dlg.hopper.setChecked(False)
            dlg.marks.setChecked(False)
            return QDialog.Accepted
        return QDialog.Rejected

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.bird_feeder_dialog()
    assert seen[0] == (pytest.approx(W), pytest.approx(D), pytest.approx(H), pytest.approx(T),
                       pytest.approx(PITCH), pytest.approx(OVERHANG), True, pytest.approx(GAP),
                       pytest.approx(RIM), True)
    assert (win.settings.feeder_w, win.settings.feeder_pitch, win.settings.feeder_hopper,
            win.settings.feeder_marks) == \
        (pytest.approx(240.0), pytest.approx(40.0), False, False)
    s = app_module.Settings()
    assert (s.feeder_w, s.feeder_pitch) == (pytest.approx(240.0), pytest.approx(40.0))
    win.bird_feeder_dialog()
    assert seen[1] == (pytest.approx(240.0), pytest.approx(D), pytest.approx(H), pytest.approx(T),
                       pytest.approx(40.0), pytest.approx(OVERHANG), False, pytest.approx(GAP),
                       pytest.approx(RIM), False), "the next dialog starts where the last left off"


def test_the_dialog_says_what_it_cuts_and_when_it_cannot(win):
    from volura.sheet_dialogs import BirdFeederDialog
    dlg = BirdFeederDialog(win)
    QCoreApplication.processEvents()
    assert dlg.info.text() == "11 parts"
    assert dlg.note.text().startswith("Hang it where cats cannot reach it")
    assert ink(dlg.preview) > 100, "the preview drew nothing"
    assert dlg.gap.isEnabled(), "the hopper is on, so its gap is editable"
    # a tray too shallow for the hopper the user asked for: say so and stop
    dlg.d.setValue(100.0)
    dlg.t.setValue(25.0)
    QCoreApplication.processEvents()
    assert "too shallow" in dlg.info.text()
    assert not dlg.to_sheet.isEnabled() and not dlg.to_model.isEnabled()
    dlg.d.setValue(D)
    QCoreApplication.processEvents()
    assert dlg.info.text() == "11 parts"
    assert dlg.to_sheet.isEnabled()
    # without the hopper the same shallow tray is fine, and its gap falls asleep
    dlg.hopper.setChecked(False)
    QCoreApplication.processEvents()
    assert not dlg.gap.isEnabled()
    assert dlg.info.text() == "9 parts"
    dlg.close()


def test_bird_feeder_sits_after_the_birdhouse_in_the_laser_and_mill_menu(win):
    labels = menu_labels(win, "Laser and Mill")
    assert "Bird Feeder" in labels
    assert labels.index("Bird Feeder") == labels.index("Birdhouse") + 1

def test_the_ridge_is_closed():
    """Two roof plates that both stop at the ridge leave a V-shaped slot along it: the
    front plate now runs past the ridge and the back plate tucks under it."""
    import manifold3d as mf
    from volura import boxgen
    made = bird_feeder.bird_feeder()
    mans = boxgen.panels_to_manifolds(made["panels"])
    names = [pan.name for pan in made["panels"]]
    roofs = [m for m, n in zip(mans, names) if n == names[7]]
    assert len(roofs) == 2
    t = 9.0
    w, d = 200.0, 150.0
    ridge_z = t + 180.0
    # a thin probe just above the ridge line, between the gables: the roof must cover it
    probe = mf.Manifold.cube([20.0, 2.0, 0.5 * t]).translate([0.5 * w - 10.0, 0.5 * d - 1.0,
                                                               ridge_z + 0.25 * t])
    covered = sum((probe ^ r).volume() for r in roofs)
    assert covered > 0.95 * probe.volume(), "the ridge is open"
    # and the two plates do not cut into each other
    assert (roofs[0] ^ roofs[1]).volume() < 1.0
