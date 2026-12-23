"""Marble runs: a board for the wall with a zigzag of ramps, a funnel and a catch cup.

`volura.marble_run` turns a width, a number of ramps, the size of the marble, the slope of
the ramps and the sheet - and the space between the ramps, or none - into a marble run for
the laser or the mill: a back board with two keyhole hangers and the slot of every tab, a
zigzag of ramps that stand out of it on tabs through slots, each with a guard strip along
its front edge and an end wall after the first, a V shaped funnel above the first ramp to
drop the marbles in and a catch cup under the last to collect them. The ramps stand as far
apart as the marble needs to fall from the end of one onto the next, so the spacing follows
from the slope and the marble; the command lays every part, with the slots of its joints,
side by side on the cut layer in one undo step.

The way of the marble is checked with a capsule swept along `path`: it has to clear every
part, land on every ramp and end in the cup.

Run with:  python -m pytest tests/test_marble_run.py
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import itertools  # noqa: E402
import math  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import manifold3d as mf  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QDialogButtonBox, QMenu  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import boxgen, marble_run  # noqa: E402
from volura.sheet_dialogs import MarbleRunDialog  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

W, RAMPS, MARBLE, SLOPE, T, FIT = 300.0, 5, 16.0, 4.0, 4.0, 0.1


def run(**kw):
    """A marble run with the defaults of the dialog."""
    kw.setdefault("w", W)
    kw.setdefault("ramps", RAMPS)
    kw.setdefault("marble", MARBLE)
    kw.setdefault("slope", SLOPE)
    kw.setdefault("t", T)
    kw.setdefault("fit", FIT)
    return marble_run.marble_run(**kw)


def mans(made):
    """The panels of the run as manifolds, in the order of the parts."""
    return boxgen.panels_to_manifolds(made["panels"])


def overlap(a, b) -> float:
    """The volume two manifolds share, in mm3."""
    return float(mf.Manifold.batch_boolean([a, b], mf.OpType.Intersect).volume())


def area(loops) -> float:
    """The area a set of loops covers with the even odd rule, as the board is filled."""
    cs = mf.CrossSection([np.ascontiguousarray(np.asarray(q, dtype=float).reshape(-1, 2))
                          for q in loops], mf.FillRule.EvenOdd)
    return float(cs.area())


def basis(e):
    """Two vectors across `e` and `e` itself, for a cylinder along `e`."""
    e = np.asarray(e, dtype=float)
    e = e / np.linalg.norm(e)
    a = np.cross([0.0, 0.0, 1.0], e)
    if np.linalg.norm(a) < 1e-6:
        a = np.cross([1.0, 0.0, 0.0], e)
    a = a / np.linalg.norm(a)
    return a, np.cross(e, a), e


def capsule(path, r, segments=24):
    """The volume the marble sweeps along `path`: a sphere at every point and a cylinder
    between two."""
    pts = np.asarray(path, dtype=float)
    parts = []
    for p in pts:
        parts.append(mf.Manifold.sphere(r, segments).transform(
            np.array([[1.0, 0.0, 0.0, p[0]], [0.0, 1.0, 0.0, p[1]],
                      [0.0, 0.0, 1.0, p[2]], [0.0, 0.0, 0.0, 1.0]])[:3]))
    for p0, p1 in zip(pts[:-1], pts[1:]):
        d = np.asarray(p1, dtype=float) - np.asarray(p0, dtype=float)
        h = float(np.linalg.norm(d))
        if h < 1e-9:
            continue
        a, b, e = basis(d)
        parts.append(mf.Manifold.cylinder(h, r, circular_segments=segments).transform(
            np.array([[a[0], b[0], e[0], p0[0]], [a[1], b[1], e[1], p0[1]],
                      [a[2], b[2], e[2], p0[2]], [0.0, 0.0, 0.0, 1.0]])[:3]))
    return mf.Manifold.batch_boolean(parts, mf.OpType.Add)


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
    QCoreApplication.processEvents()            # handle the deferred initial view now
    w.resize(900, 600)
    w.settings.marblerun_w = W
    w.settings.marblerun_ramps = RAMPS
    w.settings.marblerun_marble = MARBLE
    w.settings.marblerun_slope = SLOPE
    w.settings.marblerun_spacing = 0.0
    w.settings.marblerun_t = T
    w.settings.marblerun_fit = FIT
    yield w
    w.doc.dirty = False
    w.close()


# ------------------------------------------------------------------ the parts

def test_the_default_run_has_a_board_ramps_guards_walls_a_funnel_and_a_cup():
    made = run()
    names = [p["name"] for p in made["parts"]]
    assert names[0] == "Back board"
    assert names[1:1 + RAMPS] == [f"Ramp {k}" for k in range(1, RAMPS + 1)]
    assert names[1 + RAMPS:1 + 2 * RAMPS] == [f"Guard {k}" for k in range(1, RAMPS + 1)]
    assert names[1 + 2 * RAMPS:3 * RAMPS] == [f"End wall {k}" for k in range(2, RAMPS + 1)], \
        "every ramp but the first has an end wall at its upper end, named after its ramp"
    assert names[3 * RAMPS:3 * RAMPS + 2] == ["Funnel left", "Funnel right"]
    assert names[3 * RAMPS + 2:] == ["Catch cup floor", "Catch cup side 1",
                                     "Catch cup side 2", "Catch cup front"]
    assert made["size"][0] == pytest.approx(W)
    assert made["t"] == pytest.approx(T) and made["marble"] == pytest.approx(MARBLE)


def test_the_board_carries_the_outline_two_keyholes_and_the_slot_of_every_tab():
    made = run()
    board = made["parts"][0]["cut"]
    # the outline, two keyholes, two slots per ramp, two per plate of the funnel and two
    # for the tabs of the floor of the catch cup
    assert len(board) == 2 + 2 * RAMPS + 4 + 2 + 1


def test_every_slot_is_the_matching_tab_plus_fit_in_both_directions():
    made = run()
    board = made["parts"][0]["cut"]
    th = math.radians(SLOPE)
    for k in range(RAMPS):
        floor = made["parts"][1 + k]["cut"][0]
        across = 1 if k % 2 == 0 else 0            # a ramp that runs right is drawn the
        width = float(floor[:, across].max() - floor[:, across].min()) - T   # other way round
        assert width == pytest.approx(MARBLE + marble_run.CHANNEL_EXTRA)
        direction = 1 if k % 2 == 0 else -1
        uk = np.array([direction * math.cos(th), -math.sin(th)])
        nk = np.array([direction * math.sin(th), math.cos(th)])
        for slot in (board[3 + 2 * k], board[4 + 2 * k]):
            sl = np.asarray(slot, dtype=float)
            assert float((sl @ uk).max() - (sl @ uk).min()) == pytest.approx(
                marble_run.RAMP_TAB_W + FIT)
            assert float((sl @ nk).max() - (sl @ nk).min()) == pytest.approx(T + FIT)


def test_the_ramps_zigzag_down_the_board_at_the_slope():
    made = run(slope=marble_run.SLOPE_MAX)
    th = math.radians(marble_run.SLOPE_MAX)
    for k, info in enumerate(made["ramps"]):
        assert info["dir"] == (1 if k % 2 == 0 else -1)
        run_x = abs(info["x1"] - info["x0"])
        drop = info["y0"] - info["y1"]
        assert math.degrees(math.atan2(drop, run_x)) == pytest.approx(marble_run.SLOPE_MAX)
        assert info["len"] == pytest.approx(run_x)
        assert info["y0"] == pytest.approx(made["ramps"][0]["y0"] - k * made["spacing"])


def test_no_two_slots_of_the_board_run_into_each_other():
    """Two slots that overlap would cancel out in the even odd fill of the board and put
    the material back where a tab has to go through: the funnel stands clear of the
    keyholes and the tabs of a short part stay clear of each other."""
    for kw in ({}, {"marble": 8.0, "ramps": 15}, {"marble": 30.0, "slope": 15.0},
               {"t": 8.0}, {"w": 150.0, "marble": 8.0, "slope": 2.0},
               {"w": 800.0, "ramps": 2, "marble": 8.0, "slope": 2.0}):
        made = run(**kw)
        holes = [np.asarray(q, dtype=float).reshape(-1, 2) for q in made["panels"][0].holes]
        assert sum(area([q]) for q in holes) - area(holes) < 1e-6, kw


def test_nothing_of_the_run_hangs_over_the_edge_of_the_board():
    made = run()
    w, h = made["size"]
    for i, panel in enumerate(made["panels"]):
        v = np.asarray(boxgen.panels_to_manifolds([panel])[0].to_mesh().vert_properties,
                       dtype=float)
        name = made["parts"][i]["name"]
        assert float(v[:, 0].min()) >= -1e-6 and float(v[:, 0].max()) <= w + 1e-6, name
        assert float(v[:, 1].min()) >= -1e-6 and float(v[:, 1].max()) <= h + 1e-6, name


def test_the_parts_do_not_overlap():
    made = run(ramps=8)
    solids = mans(made)
    for (i, a), (j, b) in itertools.combinations(list(enumerate(solids)), 2):
        assert overlap(a, b) < 1.0, (made["parts"][i]["name"], made["parts"][j]["name"])


# ------------------------------------------------------------------ the way of the marble

def test_the_way_down_is_monotone_and_stays_over_the_board():
    made = run()
    path = made["path"]
    assert np.all(np.diff(path[:, 1]) < 0.0), "the marble only ever goes down"
    w, _h = made["size"]
    assert float(path[:, 0].min()) > 0.0 and float(path[:, 0].max()) < w
    assert np.all(np.abs(path[:, 2] - (T + 0.5 * made["channel"])) < 1e-9)


def test_the_marble_lands_on_every_ramp_before_its_first_tab_and_leaves_at_its_end():
    made = run()
    th = math.radians(SLOPE)
    path = made["path"]
    for k, info in enumerate(made["ramps"]):
        direction = info["dir"]
        uk = np.array([direction * math.cos(th), -math.sin(th), 0.0])
        nk = np.array([direction * math.sin(th), math.cos(th), 0.0])
        b0 = np.array([info["x0"], info["y0"], T])
        along = [float((np.asarray(p, dtype=float) - b0) @ uk)
                 for p in path
                 if abs(float((np.asarray(p, dtype=float) - b0) @ nk)
                        - 0.5 * MARBLE) < 1e-6]
        l_f = info["len"] / math.cos(th)
        assert along and 0.0 < min(along) < 0.25 * l_f, (k, along, 0.25 * l_f)
        assert max(along) == pytest.approx(l_f), (k, max(along), l_f)


def test_the_swept_marble_clears_every_part():
    made = run(ramps=8)
    cap = capsule(made["path"], 0.5 * MARBLE - 0.5)
    solids = mans(made)
    for i, solid in enumerate(solids):
        assert overlap(cap, solid) < 1.0, made["parts"][i]["name"]


def test_the_catch_cup_catches_the_marble_where_it_lands():
    made = run()
    x_left, x_right, y_floor, y_top = made["cup"]
    end = made["path"][-1]
    assert float(end[0]) == pytest.approx(0.5 * (x_left + x_right)), "in the middle of the cup"
    assert float(end[1]) == pytest.approx(y_floor + 0.5 * MARBLE), "on the floor of the cup"
    assert y_top > y_floor, "the walls stand above the floor"
    assert x_right - x_left == pytest.approx(marble_run.CUP_W_PART * MARBLE)


def test_the_cup_is_wide_enough_that_the_marble_clears_its_near_wall():
    """The marble flies into the cup on a flat arc: the further its near wall stands from
    where the marble lands, the higher the arc is over it."""
    made = run()
    x_left, x_right, y_floor, _y_top = made["cup"]
    land = float(made["path"][-1][0])
    rise = float(made["path"][-2][1]) - float(made["path"][-1][1])
    assert rise > 0.0, "the marble is still coming down over the cup"
    assert land - x_left > 0.5 * MARBLE, "the marble lands inside the cup"


# ------------------------------------------------------------------ the dials

def test_a_given_spacing_is_taken_as_it_is():
    made = run(spacing=70.0)
    assert made["spacing"] == pytest.approx(70.0)
    assert made["spacing"] > run()["spacing"], "a wider spacing stands the ramps further apart"


BAD = [
    ("width too small", {"w": 100.0}, "width of a marble run board"),
    ("width too big", {"w": 900.0}, "width of a marble run board"),
    ("no ramps", {"ramps": 1}, "between 2 and 15 ramps"),
    ("too many ramps", {"ramps": 16}, "between 2 and 15 ramps"),
    ("marble too small", {"marble": 4.0}, "marble must be between"),
    ("marble too big", {"marble": 40.0}, "marble must be between"),
    ("slope too flat", {"slope": 1.0}, "slope of the ramps must be between"),
    ("slope too steep", {"slope": 20.0}, "slope of the ramps must be between"),
    ("sheet too thin", {"t": 2.0}, "sheet thickness must be between"),
    ("sheet too thick", {"t": 10.0}, "sheet thickness must be between"),
    ("fit too tight", {"fit": -0.5}, "fit must be between"),
    ("fit too loose", {"fit": 1.0}, "fit must be between"),
    ("spacing too small", {"spacing": 5.0}, "ramps would run into each other"),
    ("board too narrow", {"w": 150.0, "marble": 30.0}, "too narrow for a ramp"),
    ("cup will not fit", {"w": 200.0, "marble": 30.0, "slope": 2.0},
     "land in the catch cup"),
]


@pytest.mark.parametrize("name,kw,match", BAD, ids=[case[0] for case in BAD])
def test_a_dial_out_of_range_says_why(name, kw, match):
    with pytest.raises(ValueError, match=match):
        run(**kw)


def test_a_thin_sheet_a_thick_sheet_and_a_big_run_all_come_out():
    for kw in ({"t": marble_run.T_MIN}, {"t": marble_run.T_MAX},
               {"w": marble_run.W_MAX, "ramps": marble_run.RAMPS_MAX,
                "marble": marble_run.MARBLE_MAX, "slope": marble_run.SLOPE_MAX},
               {"w": marble_run.W_MIN, "ramps": marble_run.RAMPS_MIN,
                "marble": marble_run.MARBLE_MIN, "slope": marble_run.SLOPE_MIN}):
        made = run(**kw)
        assert made["parts"] and made["panels"]
        assert made["size"][0] == pytest.approx(kw.get("w", W))
        assert len(made["path"]) > 3


# ------------------------------------------------------------------ the layout

def test_the_layout_lays_every_part_side_by_side_on_one_sheet():
    made = run()
    laid = marble_run.layout(made)
    assert len(laid["cut"]) == sum(len(p["cut"]) for p in made["parts"])
    w, h = laid["size"]
    assert w >= made["size"][0] and h >= made["size"][1], "the board is the largest part"
    boxes, i = [], 0
    for part in made["parts"]:
        loops = laid["cut"][i:i + len(part["cut"])]
        i += len(part["cut"])
        pts = np.vstack([np.asarray(q, dtype=float) for q in loops])
        boxes.append((pts.min(axis=0), pts.max(axis=0)))
    for (lo0, hi0), (lo1, hi1) in itertools.combinations(boxes, 2):
        apart = (lo1[0] - hi0[0] >= -1e-6 or lo0[0] - hi1[0] >= -1e-6
                 or lo1[1] - hi0[1] >= -1e-6 or lo0[1] - hi1[1] >= -1e-6)
        assert apart, "two parts overlap on the sheet"


# ------------------------------------------------------------------ in the window

def test_the_marble_run_follows_the_key_rack_in_the_laser_menu(win):
    labels = menu_labels(win, "Laser and Mill")
    assert labels.index("Marble Run") == labels.index("Name Train") + 1


def accept_with(**kw):
    """Patch `exec` so the dialog is filled with `kw` and accepted."""
    def fill(dlg):
        for name, value in kw.items():
            getattr(dlg, name).setValue(value)
        return QDialog.Accepted
    return fill


def test_the_command_lays_the_parts_out_in_one_undo_step(win, monkeypatch):
    monkeypatch.setattr(app_module.QDialog, "exec", accept_with())
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    b = win.doc.sheet.bounds()
    dx = float(b[2]) + max(0.0, float(win.doc.sheet.sheet_gap or 0.0)) if b is not None \
        else 0.0
    dy = float(b[1]) if b is not None else 0.0
    added = win.marble_run_dialog()
    sheet = win.doc.sheet
    cut = sheet.default_layer("cut")
    assert added and len(win.doc.undo_stack) == steps + 1
    assert len(sheet.paths) == len(before) + len(added)
    made = run()
    laid = marble_run.layout(made)
    assert sum(1 for p in added if p.layer == cut) == len(laid["cut"]), \
        "every loop of every part is on the cut layer"
    assert all(p.closed and p.filled for p in added)
    assert all(p in win.sheet_view.selected_paths() for p in added)
    pts = np.vstack([np.asarray(p.pts, dtype=float) for p in added])
    assert float(pts[:, 0].min()) == pytest.approx(dx), "the run takes the free place"
    assert float(pts[:, 1].min()) == pytest.approx(dy)
    assert f"{len(made['parts'])} parts" in win.hint.text()
    win.doc.undo()
    assert win.doc.sheet.paths == before, "the run is not one undo step"


def test_the_command_takes_no_options_and_still_lays_a_run_out(win):
    """An empty or missing set of options falls back on the defaults of the module."""
    before = list(win.doc.sheet.paths)
    made = run()
    laid = marble_run.layout(made)
    win.doc.checkpoint()
    assert win.make_marble_run({}) and win.make_marble_run(None)
    assert len(win.doc.sheet.paths) == len(before) + 2 * len(laid["cut"])
    assert "board" in win.hint.text()
    win.doc.undo()
    win.doc.undo()
    assert win.doc.sheet.paths == before


def test_the_dialog_counts_the_parts_and_says_what_comes_out(win):
    dlg = MarbleRunDialog(win)
    made = run()
    assert f"{len(made['parts'])} parts" in dlg.info.text()
    assert dlg.info.text().startswith(f"{RAMPS} ramps, ")
    assert dlg.bb.button(QDialogButtonBox.Ok).isEnabled()
    dlg.ramps.setValue(2)
    assert dlg.info.text().startswith("2 ramps, ")
    assert f"{len(marble_run.marble_run(w=W, ramps=2, marble=MARBLE, slope=SLOPE, t=T,
                                        fit=FIT)['parts'])} parts" in dlg.info.text()
    dlg.width.setValue(150.0)
    dlg.marble.setValue(30.0)
    assert "too narrow" in dlg.info.text()
    assert not dlg.bb.button(QDialogButtonBox.Ok).isEnabled()


def test_the_dialog_starts_at_the_last_values_and_remembers_the_new_ones(win, monkeypatch):
    seen = {}

    def fill(dlg):
        seen["title"] = dlg.windowTitle()
        seen["start"] = (dlg.width.value(), dlg.ramps.value(), dlg.marble.value(),
                         dlg.slope.value(), dlg.spacing.value(), dlg.thickness.value(),
                         dlg.fit.value())
        dlg.width.setValue(420.0)
        dlg.ramps.setValue(7)
        dlg.marble.setValue(20.0)
        dlg.slope.setValue(6.0)
        dlg.spacing.setValue(80.0)
        dlg.thickness.setValue(6.0)
        dlg.fit.setValue(0.3)
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.settings.marblerun_w = 260.0
    win.settings.marblerun_ramps = 4
    win.settings.marblerun_slope = 5.0
    win.settings.marblerun_spacing = 65.0
    win.settings.marblerun_fit = 0.2
    win.marble_run_dialog()
    assert seen["title"] == "Marble Run"
    assert seen["start"] == (pytest.approx(260.0), 4, pytest.approx(MARBLE),
                             pytest.approx(5.0), pytest.approx(65.0), pytest.approx(T),
                             pytest.approx(0.2))
    assert win.settings.marblerun_w == pytest.approx(420.0)
    assert win.settings.marblerun_ramps == 7
    assert win.settings.marblerun_marble == pytest.approx(20.0)
    assert win.settings.marblerun_slope == pytest.approx(6.0)
    assert win.settings.marblerun_spacing == pytest.approx(80.0)
    assert win.settings.marblerun_t == pytest.approx(6.0)
    assert win.settings.marblerun_fit == pytest.approx(0.3)
    s = app_module.Settings()
    assert s.marblerun_ramps == 7, "the settings are saved"
    dlg = MarbleRunDialog(win)
    assert dlg.spacing.value() == pytest.approx(80.0), "the numbers come back next time"
    assert dlg.ramps.value() == 7


def test_an_auto_spacing_comes_back_as_zero_and_not_as_a_dial(win, monkeypatch):
    """A spacing of 0 means "take it from the slope and the marble", not 0 mm."""
    monkeypatch.setattr(app_module.QDialog, "exec", accept_with(spacing=0.0))
    win.marble_run_dialog()
    assert win.settings.marblerun_spacing == pytest.approx(0.0)
    made = run(spacing=None)
    assert made["spacing"] > 0.0


def test_the_spacing_dial_says_automatic_at_zero(win):
    """Review: 0 takes the spacing from the slope and the marble, and the dial says so
    instead of showing 0 mm."""
    from volura.sheet_dialogs import MarbleRunDialog
    dlg = MarbleRunDialog(win)
    dlg.spacing.setValue(0.0)
    assert dlg.spacing.text() == "Automatic"
    dlg.spacing.setValue(60.0)
    assert dlg.spacing.text() != "Automatic"
    dlg.close()
