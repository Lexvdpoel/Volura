"""Cam automata: a crank-driven box of moving toys for the laser.

`volura.automaton` draws an open frame - a base, a top and two end walls with tab-and-
slot joints - with a crankshaft carrying cams, followers that ride on the cams and push
rods up through the top, and a crank handle. These tests measure the cam profiles and
the motion they give the followers, the foot resting on its cam, the rod lengths, the
shaft holes, the 3D assembly (no two panels cut into each other), the flat layout, what
the automaton refuses, and the command end to end: the dialog, the parts on the
worksheet in one undo step and the settings that come back.

Run with:  python -m pytest tests/test_automaton.py
"""
import itertools
import math
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import manifold3d as mf  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QMenu  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import automaton, boxgen, theme  # noqa: E402
from volura.sheet_dialogs import AutomatonDialog  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

W, D, H = 120.0, 80.0, 100.0        # the frame
T = 4.0                             # the sheet
FIT = 0.1
SHAFT = 6.0
CAMS = 2
KINDS = ["eccentric", "snail"]
CAM, LIFT = 40.0, 15.0


@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()            # handle the deferred initial view now
    w.resize(900, 600)
    w.settings.automaton_w = W
    w.settings.automaton_d = D
    w.settings.automaton_h = H
    w.settings.automaton_t = T
    w.settings.automaton_shaft = SHAFT
    w.settings.automaton_cams = CAMS
    w.settings.automaton_kinds = ",".join(KINDS)
    w.settings.automaton_cam = CAM
    w.settings.automaton_lift = LIFT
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


def auto(**kw):
    """An automaton of the shape above, unless a test says otherwise."""
    kw.setdefault("width", W)
    kw.setdefault("depth", D)
    kw.setdefault("height", H)
    kw.setdefault("t", T)
    kw.setdefault("fit", FIT)
    kw.setdefault("shaft", SHAFT)
    kw.setdefault("cams", CAMS)
    kw.setdefault("cam", CAM)
    kw.setdefault("lift", LIFT)
    return automaton.automaton(**kw)


def placed(panel):
    """The contour of a panel in the world of the 3D model."""
    return np.asarray(panel.placed(), dtype=float)


def panel_of(made, name):
    for p in made["panels"]:
        if str(p.name) == name:
            return p
    raise AssertionError(f"no panel {name}")


def solids_by_name(made):
    """Every panel as a solid, under the name the 3D model gives it."""
    out = {}
    for p, s in zip(made["panels"], boxgen.panels_to_manifolds(made["panels"])):
        out.setdefault(str(p.name), s)
    return out


def clip_top(solid, x_c, half, z_floor=-10.0):
    """The highest z of a solid within |y| <= half of the shaft, by a boolean clip."""
    box = (mf.Manifold.cube([200.0, 2.0 * half, 800.0])
           .translate(np.array([x_c - 100.0, -half, z_floor])))
    got = solid ^ box
    if got.volume() <= 0.0:
        return None
    return float(np.asarray(got.to_mesh().vert_properties)[:, 2].max())


def turned(solid, theta, z_shaft):
    """The solid turned `theta` degrees around the crankshaft, the way the crank turns."""
    a = math.radians(theta)
    c, s = math.cos(a), math.sin(a)
    M = np.eye(4, dtype=float)
    M[1, 1], M[1, 2], M[1, 3] = c, -s, s * z_shaft
    M[2, 1], M[2, 2], M[2, 3] = s, c, z_shaft * (1.0 - c)
    return solid.transform(np.ascontiguousarray(M[:3], dtype=float))


# ------------------------------------------------------------------ the motion

def test_an_eccentric_cam_rises_and_falls_by_exactly_the_lift_like_a_sine():
    ang = np.arange(0.0, 360.0, 2.0)
    h = automaton.motion("eccentric", LIFT, 0.0, ang)
    assert h.max() - h.min() == pytest.approx(LIFT, abs=1e-9)
    # a sine: it lies in the span of 1, cos and sin of the angle
    A = np.column_stack([np.ones_like(ang), np.cos(np.radians(ang)),
                         np.sin(np.radians(ang))])
    res = h - A @ np.linalg.lstsq(A, h, rcond=None)[0]
    assert float(np.abs(res).max()) < 1e-9


def test_a_snail_cam_rises_over_330_degrees_and_drops_suddenly():
    h = automaton.motion("snail", LIFT, 0.0, np.arange(0.0, 331.0, 1.0))
    assert h[0] == pytest.approx(0.0, abs=1e-9)
    assert np.all(np.diff(h) >= -1e-12), "the snail does not rise steadily"
    assert h[-1] == pytest.approx(LIFT, abs=1e-9)
    full = automaton.motion("snail", LIFT, 0.0, np.arange(0.0, 360.0, 2.0))
    assert full[-1] < full[165], "the snail does not drop after 330 degrees"
    assert full.max() - full.min() == pytest.approx(LIFT, abs=1e-9)


def test_an_egg_cam_dwells_and_makes_one_bump_and_a_double_cam_two():
    ang = np.arange(0.0, 360.0, 2.0)
    egg = automaton.motion("egg", LIFT, 0.0, ang)
    assert egg.max() - egg.min() == pytest.approx(LIFT, abs=1e-9)
    over = egg[egg > LIFT / 2.0]
    assert len(over) <= 61, "an egg has more than one bump"    # one bump over 120°
    double = automaton.motion("double", LIFT, 0.0, ang)
    maxima = int(np.sum((double >= np.roll(double, 1)) & (double >= np.roll(double, -1))))
    assert maxima == 2, "a double does not go up and down twice per turn"
    assert double.max() - double.min() == pytest.approx(LIFT, abs=1e-9)


def test_the_phase_shifts_the_curve_of_every_kind():
    ang = np.arange(0.0, 360.0, 2.0)
    for kind in automaton.KINDS:
        for phase in (0.0, 70.0, 180.0, 359.0):
            assert np.allclose(automaton.motion(kind, LIFT, phase, ang),
                               automaton.motion(kind, LIFT, 0.0, ang + phase),
                               atol=1e-9), (kind, phase)


@pytest.mark.parametrize("kinds", (None, ["egg", "double"]))
def test_the_motion_of_the_result_is_where_the_flat_foot_really_rides(kinds):
    # at every angle of the shaft the flat foot stands at the height the result gives:
    # it touches the cam turned to that angle and does not cut into it (checked with the
    # cam's own outline, turned in its plane, against the band under the foot)
    import manifold3d as mf
    made = auto(kinds=kinds)
    kinds = kinds or list(KINDS)
    assert len(made["motion"]) == len(kinds)
    half = 0.5 * automaton.FOOT_F * CAM
    for k, kind in enumerate(kinds):
        phase = k * 360.0 / len(kinds)
        loop = automaton._profile(kind, CAM, LIFT, SHAFT)
        tops = []
        for i, a in enumerate(np.arange(0.0, 360.0, 2.0)):
            b = math.radians(90.0 - phase - a)
            y = loop[:, 0] * math.cos(b) - loop[:, 1] * math.sin(b)
            z = loop[:, 0] * math.sin(b) + loop[:, 1] * math.cos(b)
            cam = mf.CrossSection([np.column_stack([y, z])], mf.FillRule.NonZero)
            band = mf.CrossSection.square((2.0 * half, 200.0)).translate((-half, -100.0))
            tops.append(float((cam ^ band).bounds()[3]))
        tops = np.array(tops) - min(tops)
        assert np.allclose(made["motion"][k], tops, atol=0.05)
    # a snail under a flat foot rises less than the lift and drops over a few degrees
    snail = np.array(auto()["motion"][1])
    assert snail.max() < LIFT - 0.5


# ------------------------------------------------------------------ the cam profiles

def test_every_cam_profile_spreads_by_the_lift_and_is_simple():
    for kind in automaton.KINDS:
        loop = automaton._profile(kind, CAM, LIFT, SHAFT)
        r = np.hypot(loop[:, 0], loop[:, 1])
        assert r.max() - r.min() == pytest.approx(LIFT, abs=0.05), kind
        # the base radius keeps room for the shaft hole
        assert r.min() >= SHAFT / 2.0 + 5.0 - 1e-9, kind
        shoelace = abs(float(np.sum(loop[:, 0] * np.roll(loop[:, 1], -1)
                                    - np.roll(loop[:, 0], -1) * loop[:, 1]))) / 2.0
        area = mf.CrossSection([loop], mf.FillRule.NonZero).area()
        assert abs(shoelace - area) < 1e-6 * max(area, 1.0), kind


def test_the_shaft_hole_of_every_cam_is_a_press_fit():
    made = auto()
    for k in range(1, CAMS + 1):
        cam = panel_of(made, f"{automaton.PANEL_LABELS['cam']} {k}")
        hole = np.asarray(cam.holes[0], dtype=float)
        r = np.hypot(hole[:, 0], hole[:, 1])
        assert r.max() == pytest.approx((SHAFT - 0.1) / 2.0, abs=1e-6)
        assert r.min() == pytest.approx((SHAFT - 0.1) / 2.0, abs=1e-6)


# ------------------------------------------------------------------ the followers in 3D

def test_the_follower_foot_rests_on_its_cam_at_angle_zero():
    made = auto()
    solids = solids_by_name(made)
    for k in range(1, CAMS + 1):
        cam_name = f"{automaton.PANEL_LABELS['cam']} {k}"
        foot_name = f"{automaton.PANEL_LABELS['foot']} {k}"
        fp = placed(panel_of(made, foot_name))
        x_c = float(0.5 * (fp[:, 0].min() + fp[:, 0].max()))
        half = float(0.5 * (fp[:, 0].max() - fp[:, 0].min()))
        cam_solid = solids[cam_name]
        z_top = clip_top(cam_solid, x_c, half)
        assert z_top is not None, f"cam {k}"
        assert float(fp[:, 2].min()) == pytest.approx(z_top, abs=0.05), f"cam {k}"
        assert (solids[foot_name] ^ cam_solid).volume() < 1e-6, f"cam {k}"


def test_the_rod_sticks_out_and_clears_the_top_over_a_whole_turn():
    made = auto()
    solids = solids_by_name(made)
    z_shaft = automaton.SHAFT_F * H
    for k in range(1, CAMS + 1):
        cam_name = f"{automaton.PANEL_LABELS['cam']} {k}"
        rod_name = f"{automaton.PANEL_LABELS['follower']} {k}"
        foot_name = f"{automaton.PANEL_LABELS['foot']} {k}"
        fp = placed(panel_of(made, foot_name))
        x_c = float(0.5 * (fp[:, 0].min() + fp[:, 0].max()))
        half = float(0.5 * (fp[:, 0].max() - fp[:, 0].min()))
        cam_solid = solids[cam_name]
        rod_top = float(placed(panel_of(made, rod_name))[:, 2].max()) - T  # not the tab
        contact0 = clip_top(cam_solid, x_c, half)
        assert contact0 is not None, f"cam {k}"
        lowest = highest = contact0
        for theta in np.arange(0.0, 360.0, 3.0):
            c = clip_top(turned(cam_solid, float(theta), z_shaft), x_c, half)
            assert c is not None, f"cam {k} at {theta}"
            lowest = min(lowest, c)
            highest = max(highest, c)
        # the rod moves with the foot: at the lowest point it still sticks out 15 mm
        assert rod_top - (contact0 - lowest) >= H + automaton.STICK_OUT - 0.01, f"cam {k}"
        # and at the highest point the foot stays below the top, clear of its slot
        assert highest + T <= H - T + 0.01, f"cam {k}"


def test_the_shaft_holes_in_both_walls_are_coaxial():
    made = auto()
    walls = [p for p in made["panels"]
             if str(p.name) == str(automaton.PANEL_LABELS["wall"])]
    assert len(walls) == 2
    centres = []
    for wall in walls:
        M = np.asarray(wall.matrix(), dtype=float)
        hole = np.asarray(wall.holes[0], dtype=float)
        c = hole.mean(axis=0)
        world = M[:3, :3] @ np.array([c[0], c[1], 0.0]) + M[:3, 3]
        centres.append(world)
        r = np.hypot(*(hole - c).T)
        assert r.max() == pytest.approx((SHAFT + FIT) / 2.0, abs=1e-6)
        assert world[2] == pytest.approx(automaton.SHAFT_F * H, abs=1e-6)
    assert centres[0][1] == pytest.approx(centres[1][1], abs=1e-9)
    assert centres[0][2] == pytest.approx(centres[1][2], abs=1e-9)


def test_the_cams_sit_inside_the_frame():
    made = auto()
    for k in range(1, CAMS + 1):
        q = placed(panel_of(made, f"{automaton.PANEL_LABELS['cam']} {k}"))
        assert np.abs(q[:, 0]).max() <= 0.5 * W + 1e-6
        assert np.abs(q[:, 1]).max() <= 0.5 * D - T + 1e-6
        assert q[:, 2].min() >= T - 1e-6
        assert q[:, 2].max() <= H - T + 1e-6


# ------------------------------------------------------------------ the assembly

def test_no_two_panels_intersect_in_three_dimensions():
    for made in (auto(),
                 automaton.automaton(cams=3, kinds=["double", "egg", "eccentric"],
                                     width=200.0),
                 automaton.automaton(t=6.0, width=300.0, depth=300.0, height=300.0,
                                     cam=80.0, lift=30.0)):
        names = [str(p.name) for p in made["panels"]]
        solids = boxgen.panels_to_manifolds(made["panels"])
        for i, j in itertools.combinations(range(len(solids)), 2):
            v = (solids[i] ^ solids[j]).volume()
            assert v < 1.0, (made["size"], names[i], names[j], v)


def test_the_outlines_are_simple_and_the_layout_has_no_overlapping_parts():
    made = auto()
    boxes = []
    for part in made["parts"]:
        loop = np.asarray(part["loop"], dtype=float)
        shoelace = abs(float(np.sum(loop[:, 0] * np.roll(loop[:, 1], -1)
                                    - np.roll(loop[:, 0], -1) * loop[:, 1]))) / 2.0
        area = mf.CrossSection([loop], mf.FillRule.NonZero).area()
        assert abs(shoelace - area) < 1e-6 * max(area, 1.0), part["name"]
        boxes.append((loop.min(axis=0), loop.max(axis=0)))
    for (a0, a1), (b0, b1) in itertools.combinations(boxes, 2):
        over_x = min(a1[0], b1[0]) - max(a0[0], b0[0])
        over_y = min(a1[1], b1[1]) - max(a0[1], b0[1])
        assert over_x <= 0.0 or over_y <= 0.0, "two parts overlap on the worksheet"


def test_the_default_automaton_has_the_frame_the_cams_the_followers_and_the_crank():
    made = auto()
    names = [str(p.name) for p in made["panels"]]
    assert names.count(str(automaton.PANEL_LABELS["base"])) == 1
    assert names.count(str(automaton.PANEL_LABELS["top"])) == 1
    assert names.count(str(automaton.PANEL_LABELS["wall"])) == 2
    for k in range(1, CAMS + 1):
        for kind in ("cam", "foot", "follower", "platform"):
            assert f"{automaton.PANEL_LABELS[kind]} {k}" in names
    assert str(automaton.PANEL_LABELS["crank"]) in names
    assert made["size"] == (W, D, H)
    assert len(made["parts"]) == len(made["panels"])
    assert sum(1 + len(part["holes"]) for part in made["parts"]) == len(made["cut"])
    for part in made["parts"]:
        assert part["name"]
        assert any(np.array_equal(q, part["loop"]) for q in made["cut"]), "a part is missing"
        for hole in part["holes"]:
            assert any(np.array_equal(q, hole) for q in made["cut"]), "a hole is missing"
    dowels = made["dowels"]
    assert len(dowels) == 2
    assert dowels[0]["diameter"] == SHAFT
    assert dowels[0]["length"] == pytest.approx(W + automaton.CRANK_OUT + T)
    assert dowels[1]["diameter"] == automaton.HANDLE_D
    assert dowels[1]["length"] == pytest.approx(automaton.HANDLE_L)
    assert dowels[0]["use"] and dowels[1]["use"]
    assert made["note"]


def test_the_part_names_follow_the_language_picked_after_import():
    from volura import i18n
    old = i18n.language()
    try:
        i18n.set_language("en")
        names = [str(p.name) for p in automaton.automaton()["panels"]]
        assert names[:5] == ["Frame base", "Frame top", "End wall", "End wall", "Cam 1"]
        assert names[-1] == "Crank"
        i18n.set_language("nl")
        names = [str(p.name) for p in automaton.automaton()["panels"]]
        assert names[:5] == ["Bodem", "Bovenkant", "Zijwand", "Zijwand", "Nok 1"]
        assert names[-1] == "Slinger"
    finally:
        i18n.set_language(old)


# ------------------------------------------------------------------ what it refuses

def test_an_automaton_refuses_what_does_not_fit():
    with pytest.raises(ValueError, match="too big"):       # cams too big for the depth
        automaton.automaton(cam=80.0, lift=30.0, depth=60.0)
    with pytest.raises(ValueError, match="too big"):       # cams too big for the height
        automaton.automaton(cam=80.0, lift=30.0, height=60.0)
    with pytest.raises(ValueError, match="room"):          # too many cams for the width
        automaton.automaton(cams=4, width=60.0)
    with pytest.raises(ValueError):                        # an unknown kind
        automaton.automaton(kinds=["square"])
    with pytest.raises(ValueError):                        # a sheet too thick
        automaton.automaton(t=8.0)
    with pytest.raises(ValueError, match="lift"):          # a lift out of range
        automaton.automaton(lift=31.0)
    with pytest.raises(ValueError, match="shaft"):         # a shaft out of range
        automaton.automaton(shaft=11.0)
    with pytest.raises(ValueError, match="height"):        # a height out of range
        automaton.automaton(height=301.0)
    with pytest.raises(ValueError):                        # kinds for the wrong number
        automaton.automaton(kinds=["egg"])


def test_the_automaton_works_at_the_edges_of_its_range():
    one = automaton.automaton(cams=1, kinds=["egg"])
    assert len(one["panels"]) == 9
    tight = automaton.automaton(t=3.0, width=60.0, depth=60.0, height=60.0, cams=1,
                                cam=20.0, lift=5.0, fit=0.0)
    assert tight["size"] == (60.0, 60.0, 60.0)
    big = automaton.automaton(width=300.0, depth=300.0, height=300.0, t=6.0, cams=4,
                              kinds=["double", "egg", "snail", "eccentric"],
                              cam=80.0, lift=30.0, fit=0.5)
    assert len(big["panels"]) == 2 + 2 + 4 * 4 + 1
    thin = automaton.automaton(shaft=10.0, cam=20.0, lift=5.0)
    assert thin["dowels"][0]["diameter"] == 10.0


# ------------------------------------------------------------------ in the window

def test_the_automaton_follows_the_dice_tower_in_the_laser_menu(win):
    labels = menu_labels(win, "Laser and Mill")
    assert labels.index("Automaton") == labels.index("Dice Tower") + 1


def test_the_command_puts_the_parts_on_the_worksheet_in_one_undo_step(win, monkeypatch):
    seen = {}

    def fill(dlg):
        seen["title"] = dlg.windowTitle()
        seen["start"] = (dlg.width.value(), dlg.depth.value(), dlg.height.value(),
                         dlg.thickness.value(), dlg.shaft.value(), dlg.cams.value(),
                         dlg.kinds(), dlg.cam.value(), dlg.lift.value())
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    made = auto()
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    added = win.automaton_dialog()
    assert seen["title"] == "Automaton"
    assert seen["start"] == (W, D, H, T, SHAFT, CAMS, KINDS, CAM, LIFT)
    assert added, "the command added nothing"
    assert len(win.doc.undo_stack) == steps + 1, "the automaton is not one undo step"
    sheet = win.doc.sheet
    cut = sheet.default_layer("cut")
    cut_paths = [p for p in added if p.layer == cut]
    # the outlines and the holes of every part, and nothing else
    assert len(cut_paths) == len(made["cut"])
    assert all(p.closed and p.filled for p in added)
    assert {p.src for p in added} == set(range(1, len(made["parts"]) + 1))
    assert all(p in win.sheet_view.selected_paths() for p in added), "nothing is selected"
    assert "120" in win.hint.text()
    win.doc.undo()
    assert win.doc.sheet.paths == before, "one undo step does not undo all"


def test_the_command_places_the_automaton_in_the_model(win, monkeypatch):
    def fill(dlg):
        dlg.to_model.click()
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    before = list(win.doc.groups)
    groups = win.automaton_dialog()
    assert groups and len(groups) == len(auto()["panels"]), \
        "every part of the automaton is its own group"
    assert win.mode == "3d"
    assert all(str(g.name).startswith("Automaton - ") for g in groups)
    assert [g for g in win.doc.groups if g not in before] == groups
    assert "120" in win.hint.text()
    win.doc.undo()
    assert win.doc.groups == before, "one undo step does not undo all"


def test_the_settings_come_back(win, monkeypatch):
    seen = {}

    def fill(dlg):
        dlg.width.setValue(200.0)
        dlg.depth.setValue(90.0)
        dlg.height.setValue(140.0)
        dlg.thickness.setValue(6.0)
        dlg.shaft.setValue(8.0)
        dlg.cams.setValue(3)
        dlg.kind_boxes[1].setCurrentIndex(dlg.kind_boxes[1].findData("egg"))
        dlg.cam.setValue(50.0)
        dlg.lift.setValue(20.0)
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.automaton_dialog()
    s = app_module.Settings()
    assert (s.automaton_w, s.automaton_d, s.automaton_h) == (200.0, 90.0, 140.0)
    assert (s.automaton_t, s.automaton_shaft, s.automaton_cams) == (6.0, 8.0, 3)
    assert s.automaton_kinds == "eccentric,egg,eccentric"
    assert (s.automaton_cam, s.automaton_lift) == (50.0, 20.0)

    def look(dlg):
        seen["start"] = (dlg.width.value(), dlg.depth.value(), dlg.height.value(),
                         dlg.thickness.value(), dlg.shaft.value(), dlg.cams.value(),
                         dlg.kinds(), dlg.cam.value(), dlg.lift.value(),
                         dlg.kind_boxes[3].isEnabled())
        return QDialog.Rejected

    monkeypatch.setattr(app_module.QDialog, "exec", look)
    assert win.automaton_dialog() is None
    assert seen["start"] == (200.0, 90.0, 140.0, 6.0, 8.0, 3,
                             ["eccentric", "egg", "eccentric"], 50.0, 20.0, False), seen


def test_the_dialog_says_how_many_cams_and_lift(win):
    dlg = AutomatonDialog(win)
    assert dlg.note.text().startswith(f"{CAMS} cams, lift")
    assert "15" in dlg.note.text() and "120" in dlg.note.text()
    assert dlg.to_sheet.isEnabled() and dlg.to_model.isEnabled()
    dlg.close()


def test_the_dialog_shows_what_is_wrong(win):
    dlg = AutomatonDialog(win)
    dlg.cam.setValue(80.0)
    dlg.lift.setValue(30.0)
    dlg.depth.setValue(60.0)
    assert "too big" in dlg.note.text()
    assert theme.color("invalid") in dlg.note.styleSheet()
    assert not dlg.to_sheet.isEnabled() and not dlg.to_model.isEnabled()
    dlg.close()