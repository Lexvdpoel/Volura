"""Rubber stamps for the laser: the letters standing, the background burnt away.

`stamp.stamp` turns the closed loops of a shape into the parts of a stamp: the outline to
cut, the background to burn away at full depth, the rings of the shoulder around the letters
and the letters themselves, which stand. `mirror` and `shoulder` are the two steps of it on
their own: a stamp prints the other way round, and a letter breaks off at its edge when the
whole shoulder burns as deep as the background.

In the window (Qt offscreen) the selected closed shapes get a stamp next to them in one undo
step, on layers of their own with a power that falls towards the letters; the dialog starts
at the values of the settings and remembers the new ones.

Run with:  python -m pytest tests/test_stamp.py
"""
import math
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import manifold3d as mf  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import stamp  # noqa: E402
from volura.sheet_dialogs import RubberStampDialog  # noqa: E402
from volura.vector2d import next_src, polygon_area  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])


def circle(r, segments=96, at=(0.0, 0.0)):
    """A circle as a closed loop of points, Y up."""
    a = np.arange(segments) * (2.0 * math.pi / segments)
    return np.column_stack([np.cos(a) * r + at[0], np.sin(a) * r + at[1]])


def square(lo, hi):
    """A square from `lo` to `hi` as a closed loop."""
    return np.array([[lo, lo], [hi, lo], [hi, hi], [lo, hi]], dtype=float)


#: an L: the stem at the left, the foot at the bottom
L = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 2.0], [2.0, 2.0], [2.0, 20.0], [0.0, 20.0]])

#: an O: two circles, the letters of a stamp with a hole
O = [circle(10.0), circle(6.0)]


def inside(loops, pts) -> np.ndarray:
    """Which of the points lie inside the loops, with the even-odd rule: a hole is outside."""
    pts = np.asarray(pts, dtype=float).reshape(-1, 2)
    hits = np.zeros(len(pts), dtype=int)
    for loop in loops:
        p = np.asarray(loop, dtype=float)
        x, y = p[:, 0], p[:, 1]
        x2, y2 = np.roll(x, -1), np.roll(y, -1)
        across = (y[None, :] > pts[:, 1][:, None]) != (y2[None, :] > pts[:, 1][:, None])
        with np.errstate(divide="ignore", invalid="ignore"):
            edge = (x[None, :] + (pts[:, 1][:, None] - y[None, :])
                    * (x2[None, :] - x[None, :]) / (y2[None, :] - y[None, :]))
        hits += (across & (pts[:, 0][:, None] < edge)).sum(axis=1)
    return (hits % 2) == 1


def grid(made, step=0.37, shift=0.11) -> np.ndarray:
    """A grid of points inside the outline of a stamp, off its edges and off the edges of the
    parts, so a point that lands on a boundary of two rings cannot be counted twice."""
    pts = np.vstack([np.asarray(q, dtype=float) for q in made["outline"] if len(q)])
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    xs = np.arange(lo[0] + shift, hi[0], step)
    ys = np.arange(lo[1] + shift, hi[1], step)
    all_pts = np.array([[x, y] for x in xs for y in ys])
    return all_pts[inside(made["outline"], all_pts)]


# ------------------------------------------------------------------ the core

def test_mirror_turns_the_stem_to_the_other_side():
    made = stamp.mirror([L])
    assert len(made) == 1
    assert polygon_area(made[0]) == pytest.approx(polygon_area(L)), "the same area, the same way round"
    assert set(map(tuple, np.round(made[0], 9))) == {(10.0 - x, y) for x, y in L}
    assert made[0].max(axis=0)[0] == pytest.approx(10.0), "the stem stands at the right now"


def test_mirror_uses_the_middle_of_everything():
    made = stamp.mirror([square(0.0, 10.0), square(20.0, 30.0)])
    assert len(made) == 2, "one loop out, one loop back"
    assert np.allclose(made[0].min(axis=0), [20.0, 0.0]), "the loop at the left moved right"
    assert np.allclose(made[1].min(axis=0), [0.0, 20.0])


def test_the_shoulder_is_four_rings_of_one_step():
    rings = stamp.shoulder([square(0.0, 10.0)], 0.8, 4)
    assert len(rings) == 4, "one ring per step"
    assert all(rings), "every ring has something to fill"
    assert len(stamp.shoulder([square(0.0, 10.0)], 0.8, 1)) == 1


def test_every_ring_lies_between_two_growths():
    rings = stamp.shoulder([square(0.0, 10.0)], 0.8, 4)
    for k, ring in enumerate(rings, 1):
        pts = np.vstack(ring)
        assert pts.min() == pytest.approx(-0.2 * k, abs=1e-6)
        assert pts.max() == pytest.approx(10.0 + 0.2 * k, abs=1e-6)
        hole = [q for q in ring if polygon_area(q) < 0.0]
        assert hole, f"ring {k} has a hole: the letters stand in the middle of it"
        assert np.vstack(hole).min() == pytest.approx(-0.2 * (k - 1), abs=1e-6)
        assert np.vstack(hole).max() == pytest.approx(10.0 + 0.2 * (k - 1), abs=1e-6)


def test_ring_one_of_a_square_is_what_a_little_growth_leaves():
    rings = stamp.shoulder([square(0.0, 10.0)], 0.8, 4)
    area = sum(polygon_area(q) for q in rings[0])
    grown = (10.0 + 0.4) ** 2 - (4.0 - math.pi) * 0.2 ** 2   # round corners
    assert area == pytest.approx(grown - 100.0, rel=0.02)


def test_the_inside_of_an_O_gets_a_shoulder_too():
    rings = stamp.shoulder(O, 0.8, 4)
    assert len(rings) == 4 and all(rings)
    near = np.array([[0.0, 5.9]])          # 0.1 mm from the letter, inside its hole
    assert inside(rings[0], near).all(), "the shoulder grows into the hole"
    far = np.array([[0.0, 4.0]])           # 2 mm from the letter: no ring reaches it
    assert not any(inside(ring, far).any() for ring in rings)


def test_the_outline_lies_the_margin_from_the_letters():
    made = stamp.stamp([square(0.0, 10.0)], margin=3.0)
    pts = np.vstack(made["outline"])
    assert pts.min(axis=0) == pytest.approx([-3.0, -3.0], abs=1e-6)
    assert pts.max(axis=0) == pytest.approx([13.0, 13.0], abs=1e-6)
    assert len(made["letters"]) == 1, "the letters are for reference and stand on their own"


@pytest.mark.parametrize("loops, options", (
        (O, {}),
        ([square(0.0, 10.0)], {}),
        (O, {"shape": "contour"}),
        ([square(0.0, 10.0)], {"shoulder_w": 0.0}),
        ([square(0.0, 10.0)], {"margin": 1.0, "shoulder_w": 3.0}),
))
def test_the_background_stays_off_the_letters_and_their_shoulder(loops, options):
    made = stamp.stamp(loops, **options)
    width = float(options.get("shoulder_w", 0.8))
    grown = mf.CrossSection([np.ascontiguousarray(q) for q in made["letters"]],
                            mf.FillRule.EvenOdd).offset(width, mf.JoinType.Round, 2.0)
    pts = grid(made)
    deep = inside([np.asarray(q, dtype=float) for q in grown.to_polygons()], pts)
    assert deep.any(), "the letters and their shoulder are inside the outline"
    assert not inside(made["background"], pts[deep]).any(), "the background burns them away"


@pytest.mark.parametrize("loops, options", (
        (O, {}),
        ([square(0.0, 10.0)], {}),
        (O, {"shape": "contour"}),
        ([square(0.0, 10.0)], {"shoulder_w": 0.0}),
        ([square(0.0, 10.0)], {"margin": 1.0, "shoulder_w": 3.0}),
        ([square(0.0, 10.0)], {"steps": 10}),
))
def test_the_parts_cover_the_outline_without_gaps(loops, options):
    made = stamp.stamp(loops, **options)
    parts = [made["background"]] + made["shoulder"] + [made["letters"]]
    count = sum(inside(part, grid(made)).astype(int) for part in parts)
    assert (count == 1).all(), "every point of the outline is in one part and no more"


def test_a_shoulder_wider_than_the_margin_stays_inside_the_outline():
    made = stamp.stamp([square(0.0, 10.0)], margin=1.0, shoulder_w=3.0)
    out = np.vstack(made["outline"])
    for ring in made["shoulder"]:
        if ring:
            pts = np.vstack(ring)
            assert pts.min() >= out.min() - 1e-6 and pts.max() <= out.max() + 1e-6
    assert not made["background"], "the shoulder fills the whole stamp: nothing to burn away"


def test_the_contour_follows_the_letters():
    made = stamp.stamp(O, shape="contour", margin=3.0)
    pts = np.vstack(made["outline"])
    assert len(made["outline"]) == 1, "only the outer edge is cut: the inside of the O is burnt away"
    assert pts.max() == pytest.approx(13.0, abs=0.05), "3 mm from the letters"
    assert pts.min() == pytest.approx(-13.0, abs=0.05)


def test_the_letters_are_mirrored_and_the_rest_is_not():
    made = stamp.stamp([L], mirror_it=True)
    plain = stamp.stamp([L], mirror_it=False)
    assert np.allclose(np.sort(made["letters"][0][:, 0]), np.sort(10.0 - L[:, 0]))
    assert not np.allclose(np.sort(plain["letters"][0][:, 0]), np.sort(10.0 - L[:, 0]))


def test_the_power_of_the_rings_rises_towards_the_letters():
    powers = stamp.ring_powers(100.0, 4)
    assert powers == sorted(powers), "the ring nearest the letters burns the least"
    assert powers[0] < powers[-1] < 100.0
    assert stamp.ring_powers(100.0, 1)[0] < 100.0
    assert stamp.ring_powers(0.0, 4) == [0.0] * 4


def test_a_stamp_without_letters_is_an_error():
    with pytest.raises(ValueError):
        stamp.stamp([])
    with pytest.raises(ValueError):
        stamp.stamp([np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]])])
    with pytest.raises(ValueError) as excinfo:
        stamp.stamp([square(0.0, 10.0)], margin=0.5)
    assert "between 1 and 20 mm" in str(excinfo.value)
    with pytest.raises(ValueError):
        stamp.stamp([square(0.0, 10.0)], margin=25.0)
    with pytest.raises(ValueError):
        stamp.stamp([square(0.0, 10.0)], shoulder_w=-1.0)
    with pytest.raises(ValueError):
        stamp.stamp([square(0.0, 10.0)], shoulder_w=4.0)
    with pytest.raises(ValueError) as excinfo:
        stamp.stamp([square(0.0, 10.0)], steps=0)
    assert "between 1 and 10 steps" in str(excinfo.value)
    with pytest.raises(ValueError):
        stamp.stamp([square(0.0, 10.0)], steps=11)


# ------------------------------------------------------------------ in the window

@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()
    w.resize(900, 600)
    # every number the stamp tests rely on, whatever the last test left in the settings
    w.settings.stamp_margin, w.settings.stamp_shape = 3.0, "rect"
    w.settings.stamp_radius, w.settings.stamp_mirror = 2.0, True
    w.settings.stamp_shoulder, w.settings.stamp_steps = 0.8, 4
    w.settings.stamp_power = 100
    yield w
    w.doc.dirty = False
    w.close()


def accept_dialog(monkeypatch):
    monkeypatch.setattr(app_module.QDialog, "exec", lambda dlg: QDialog.Accepted)


def settings(win, margin=3.0, shape="rect", radius=2.0, mirror=True, shoulder=0.8, steps=4,
             power=100):
    """Every setting of the stamp dialog, so a test does not ride on the last one."""
    win.settings.stamp_margin, win.settings.stamp_shape = margin, shape
    win.settings.stamp_radius, win.settings.stamp_mirror = radius, mirror
    win.settings.stamp_shoulder, win.settings.stamp_steps = shoulder, steps
    win.settings.stamp_power = power


def shape(win, pts, op="cut"):
    """A closed path on a layer of the worksheet by operation; selected."""
    sheet = win.doc.sheet
    layer = sheet.default_layer(op) or sheet.free_layer_name(op)
    p = sheet.add_path(pts, closed=True, layer=layer, src=next_src(sheet.paths))
    win.set_mode("2d")
    win.sheet_view.add_to_selection([p])
    return p


def test_the_stamp_is_one_undo_step_on_layers_of_their_own(win, monkeypatch):
    accept_dialog(monkeypatch)
    settings(win)
    shape(win, square(0.0, 20.0))
    shape(win, circle(8.0, at=(40.0, 0.0)))
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    made = win.stamp_dialog()
    assert made and all(q.closed and q.filled for q in made)
    assert len(win.doc.undo_stack) == steps + 1, "one undo step for the whole stamp"
    sheet = win.doc.sheet
    back = sheet.layers["Stamp background"]
    assert back.op == "raster" and back.params["power"] == pytest.approx(100.0)
    powers = [sheet.layers[f"Stamp shoulder {k}"].params["power"] for k in range(1, 5)]
    assert len(powers) == 4 and all(powers)
    assert all(sheet.layers[f"Stamp shoulder {k}"].op == "raster" for k in range(1, 5))
    assert powers == sorted(powers), "the ring nearest the letters burns the least"
    assert powers[0] < powers[-1] < back.params["power"]
    cut = sheet.default_layer("cut")
    assert any(q.layer == cut for q in made), "the outline is cut"
    assert any(q.layer == back.name for q in made), "the background is filled"
    win.doc.undo()
    assert win.doc.sheet.paths == before, "one undo takes the whole stamp away"


def test_the_original_shapes_stay_and_the_stamp_stands_beside_them(win, monkeypatch):
    accept_dialog(monkeypatch)
    settings(win)
    first = shape(win, square(0.0, 20.0))
    second = shape(win, circle(8.0, at=(40.0, 0.0)))
    before = [(q.layer, np.asarray(q.pts, dtype=float).copy()) for q in (first, second)]
    made = win.stamp_dialog()
    assert made
    for q, (layer, pts) in zip((first, second), before):
        assert q.layer == layer and np.array_equal(q.pts, pts), "the shapes are as they were"
    here = np.vstack([np.asarray(q.pts, dtype=float) for q in (first, second)])
    stamp_pts = np.vstack([q.pts for q in made])
    assert stamp_pts[:, 0].min() > here[:, 0].max(), "the stamp stands to the right of them"
    assert win.sheet_view.selected_paths() == made, "and the new paths are selected"


def test_the_dialog_starts_at_the_last_values_and_remembers_the_new_ones(win, monkeypatch):
    settings(win, margin=5.0, shape="contour", radius=4.0, mirror=False, shoulder=1.5,
             steps=2, power=60)
    shape(win, square(0.0, 20.0))
    seen = {}

    def fill(dlg):
        seen["start"] = (round(dlg.margin.value(), 2), dlg.shape.currentData(),
                         round(dlg.radius.value(), 2), dlg.mirror.isChecked(),
                         round(dlg.shoulder.value(), 2), dlg.steps.value(), dlg.power.value())
        dlg.margin.setValue(3.0)
        dlg.shape.setCurrentIndex(0)
        dlg.radius.setValue(2.0)
        dlg.mirror.setChecked(True)
        dlg.shoulder.setValue(0.8)
        dlg.steps.setValue(4)
        dlg.power.setValue(100)
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.stamp_dialog()
    assert seen["start"] == (5.0, "contour", 4.0, False, 1.5, 2, 60)
    assert win.settings.stamp_margin == pytest.approx(3.0)
    assert win.settings.stamp_shape == "rect"
    assert win.settings.stamp_radius == pytest.approx(2.0)
    assert win.settings.stamp_mirror is True
    assert win.settings.stamp_shoulder == pytest.approx(0.8)
    assert win.settings.stamp_steps == 4
    assert win.settings.stamp_power == 100


def test_the_corner_radius_belongs_to_the_rectangle(win):
    shape(win, square(0.0, 20.0))
    dlg = RubberStampDialog(win, win.sheet_view.selected_paths())
    assert dlg.ok.isEnabled()
    assert dlg.radius.isEnabled()
    dlg.shape.setCurrentIndex(1)
    assert not dlg.radius.isEnabled(), "the contour has no corners of its own"


def test_the_ok_button_waits_for_a_closed_shape(win):
    shape(win, square(0.0, 20.0))
    assert RubberStampDialog(win, win.sheet_view.selected_paths()).ok.isEnabled()
    win.sheet_view.set_selection([])
    assert not RubberStampDialog(win, []).ok.isEnabled()


def test_nothing_selected_is_no_undo_step(win, monkeypatch):
    def no_dialog(dlg):
        raise AssertionError("nothing selected: the dialog should not open")

    monkeypatch.setattr(app_module.QDialog, "exec", no_dialog)
    win.set_mode("2d")
    win.sheet_view.clear_selection()
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    assert win.stamp_dialog() is None
    assert len(win.doc.undo_stack) == steps
    assert win.doc.sheet.paths == before
    assert win.hint.text() == "Select the closed shapes to make a stamp of first."


def test_the_command_is_out_of_reach_without_closed_shapes(win):
    win.set_mode("2d")
    win.sheet_view.clear_selection()
    assert not win.a_stamp.isEnabled()
    shape(win, square(0.0, 20.0))
    assert win.a_stamp.isEnabled()
    open_line = win.doc.sheet.add_path([[0.0, 30.0], [20.0, 30.0]], closed=False)
    win.sheet_view.set_selection([open_line])
    assert not win.a_stamp.isEnabled()


def test_a_shoulder_of_no_width_has_no_shoulder_layers(win, monkeypatch):
    """A shoulder of 0 mm is no shoulder at all: the background burns on its own and the
    worksheet does not get four empty layers of rings."""
    accept_dialog(monkeypatch)
    settings(win, shoulder=0.0)
    shape(win, square(0.0, 20.0))
    made = win.stamp_dialog()
    assert made
    sheet = win.doc.sheet
    assert not [n for n in sheet.layers if n.startswith("Stamp shoulder")]
    assert sheet.layers["Stamp background"].params["power"] == pytest.approx(100.0)
    assert "shoulder" not in win.hint.text()
    assert any(q.layer == sheet.layers["Stamp background"].name for q in made)


def test_a_big_selection_is_made_in_the_background(win, monkeypatch):
    """From BACKGROUND_STAMP_POINTS on the stamp is made off the GUI thread, like the inlay of
    the same selection. The line is pushed down here, so the test stays fast."""
    from volura import background
    accept_dialog(monkeypatch)
    settings(win)
    shape(win, circle(20.0, 40))
    win.BACKGROUND_STAMP_POINTS = 10      # the line of the real worksheet, pushed down
    seen = {}
    real = background.run

    def spy(window, task, **kw):
        seen["wait"] = kw.get("wait")
        return real(window, task, **kw)

    monkeypatch.setattr(background, "run", spy)
    made = win.apply_stamp({"margin": 3.0, "shape": "rect", "radius": 2.0, "mirror": True,
                            "shoulder": 0.8, "steps": 4, "power": 100})
    assert seen.get("wait") is True, "the window waits for the stamp before it goes on"
    assert made and win.doc.sheet.layers["Stamp background"].op == "raster"
    assert "Stamp made" in win.hint.text()


def test_a_stamp_of_text_stands_beside_the_text(win, monkeypatch):
    from volura import fonts
    accept_dialog(monkeypatch)
    settings(win)
    loops = fonts.text_loops("STAMP", None, 20.0, False)
    assert loops, "the text tool needs a font"
    sheet = win.doc.sheet
    layer = sheet.default_layer("engrave") or sheet.free_layer_name("engrave")
    src = next_src(sheet.paths)
    win.set_mode("2d")
    for loop in loops:
        win.sheet_view.add_to_selection([sheet.add_path(loop, closed=True, layer=layer, src=src)])
    before = list(sheet.paths)
    steps = len(win.doc.undo_stack)
    made = win.stamp_dialog()
    assert made and len(win.doc.undo_stack) == steps + 1
    assert all(q.layer != layer for q in made), "the letters of the text stay where they are"
    here = np.vstack([q.pts for q in sheet.paths if int(q.src) == src])
    assert np.vstack([q.pts for q in made])[:, 0].min() > here[:, 0].max(), "beside the text"
    win.doc.undo()
    assert win.doc.sheet.paths == before

def test_a_contour_stamp_does_not_cut_through_the_inside_of_an_o():
    t = np.linspace(0.0, 2.0 * np.pi, 120, endpoint=False)
    outer = np.column_stack([20 * np.cos(t), 20 * np.sin(t)])
    inner = np.column_stack([12 * np.cos(t), 12 * np.sin(t)])[::-1]
    made = stamp.stamp([outer, inner], margin=3.0, shape="contour")
    assert len(made["outline"]) == 1, "only the outer edge of the stamp is cut"
    assert stamp.polygon_area(made["outline"][0]) > 0.0


def test_the_ring_nearest_the_letters_burns_at_thirty_per_cent():
    powers = stamp.ring_powers(100, 4)
    assert powers[0] == pytest.approx(30.0)
    assert powers == sorted(powers) and powers[-1] < 100.0
