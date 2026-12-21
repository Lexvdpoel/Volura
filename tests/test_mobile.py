"""Hanging mobiles: shapes on balanced arms, the arms balanced by Volura itself.

`volura.mobile` builds a tree of arms and shapes - "balanced" a full binary tree,
"cascade" the classic Calder cascade - and works out where the hanging hole of every
arm goes so the mobile hangs level: every part is a flat plate, so its weight is its
area and it acts at its centroid, and the hole of an arm is where the torque of
everything hanging from it balances, the arm's own weight at its centre included. The
command puts all the parts - the arms with their three holes and the shapes with
theirs - on the cut layer in one undo step.

These tests (Qt offscreen) check the balance formula on a hand example, the counts of
the two layouts, the torque residual of every arm of a built mobile, the holes and the
refusals (an arm too short for its shapes, an arm too narrow for its hole), the flat
sheet layout and the place in the interface (the Laser and Mill menu next to Christmas
Ornament, the dialog that remembers its settings, the parts in one undo step).

Run with:  python -m pytest tests/test_mobile.py
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtGui import QImage  # noqa: E402
from PySide6.QtWidgets import (QApplication, QDialog, QDialogButtonBox, QMenu)  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import mobile, ornament  # noqa: E402
from volura.sheet_dialogs import MobileDialog  # noqa: E402
from volura.vector2d import _point_in_poly, polygon_area  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])


def ink(widget):
    """How many pixels of a widget are not white: what its paintEvent drew."""
    img = widget.grab().toImage().convertToFormat(QImage.Format_ARGB32)
    a = np.frombuffer(img.bits(), dtype=np.uint8).reshape(img.height(), img.width(), 4)
    return int(np.count_nonzero(a[:, :, :3].min(axis=2) < 200))


def walk(node):
    """Every node of the mobile tree, pre-order, left to right."""
    yield node
    for child in node.get("children", []):
        yield from walk(child)


def arms_of(made):
    return [n for n in walk(made["tree"]) if n["kind"] == "arm"]


@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()            # handle the deferred initial view now
    w.resize(900, 700)
    w.settings.mobile_levels = 3
    w.settings.mobile_layout = "balanced"
    w.settings.mobile_kinds = ["star", "moon", "cloud"]
    w.settings.mobile_size = 60.0
    w.settings.mobile_vary = True
    w.settings.mobile_seed = 1
    w.settings.mobile_span = 300.0
    w.settings.mobile_arm_w = 8.0
    w.settings.mobile_hole = 2.5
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


# ------------------------------------------------------------------ the shapes

@pytest.mark.parametrize("kind", mobile.KINDS)
def test_every_shape_is_one_clean_loop_of_its_size(kind):
    loop = mobile.shape(kind, 60.0)
    assert polygon_area(loop) > 0, "the loop runs counter-clockwise"
    lo, hi = loop.min(axis=0), loop.max(axis=0)
    assert (hi[1] - lo[1]) == pytest.approx(60.0, rel=0.005), "the height is the size"
    assert np.allclose((lo + hi) / 2.0, 0.0, atol=0.01), "centred on the origin"


def test_the_moon_is_a_crescent_not_a_full_circle():
    loop = mobile.shape("moon", 60.0)
    ratio = abs(polygon_area(loop)) / (np.pi * 30.0 ** 2)
    assert 0.2 < ratio < 0.6, "the bite takes a good part of the disc"


@pytest.mark.parametrize("kind", mobile.KINDS)
def test_every_shape_hangs_by_a_hole_that_keeps_material(kind):
    # the defaults, and the worst case: a 15 mm shape with the biggest hole and the
    # widest arm the mobile allows
    for size, hole_d, arm_w in ((60.0, 2.5, 8.0), (15.0, 6.0, 20.0)):
        made = mobile.mobile(levels=1, kinds=(kind,), size=size, hole_d=hole_d,
                             arm_w=arm_w, vary=False)
        shapes = [p for p in made["parts"] if not p["name"].startswith("Arm")]
        assert len(shapes) == 2
        for part in shapes:
            assert len(part["cut"]) == 2, "the outline and the hole"
            outline, hole = part["cut"]
            assert all(_point_in_poly(outline, q) for q in hole), "the hole is inside"
            assert ornament._gap(hole, outline) > 0.5, "with material around it"


# ------------------------------------------------------------------ the weight and the balance

def test_part_weight_is_the_area_minus_the_holes_at_their_centroid():
    square = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
    w, com = mobile.part_weight([square])
    assert w == pytest.approx(100.0)
    assert np.allclose(com, (5.0, 5.0))
    hole = np.array([[6.0, 4.0], [8.0, 4.0], [8.0, 6.0], [6.0, 6.0]])
    w, com = mobile.part_weight([square, hole])
    assert w == pytest.approx(96.0)
    assert com[0] == pytest.approx((100.0 * 5.0 - 4.0 * 7.0) / 96.0), "the hole moves the centre"
    assert com[1] == pytest.approx(5.0)


def test_part_weight_of_a_part_without_area_is_refused():
    with pytest.raises(ValueError, match="no area"):
        mobile.part_weight([np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])])


def test_the_balance_formula_on_hand_examples():
    # equal loads and no arm weight: the middle
    assert mobile.balance_x(300.0, 10.0, 10.0, 0.0) == pytest.approx(150.0)
    # the heavier right load: the hole two thirds to the right
    assert mobile.balance_x(300.0, 10.0, 20.0, 0.0) == pytest.approx(200.0)
    # the arm's own weight at its centre pulls the hole back towards the middle
    xb = mobile.balance_x(300.0, 10.0, 20.0, 6.0)
    assert xb == pytest.approx((20.0 * 300.0 + 6.0 * 150.0) / 36.0)
    assert xb < 200.0
    # loads hanging off-centre from their ends shift the hole their way
    assert mobile.balance_x(300.0, 10.0, 10.0, 0.0, cl=5.0, cr=-5.0) == pytest.approx(150.0)
    with pytest.raises(ValueError, match="nothing to balance"):
        mobile.balance_x(300.0, 0.0, 0.0, 0.0)


# ------------------------------------------------------------------ the tree

def test_balanced_three_levels_is_seven_arms_and_eight_shapes():
    made = mobile.mobile(levels=3, layout="balanced")
    nodes = list(walk(made["tree"]))
    assert sum(1 for n in nodes if n["kind"] == "arm") == 7
    assert sum(1 for n in nodes if n["kind"] == "shape") == 8
    assert len(made["parts"]) == 15
    # the mobile hangs from the ceiling on one thread: the root is one drop below
    assert made["tree"]["hang"] == (0.0, -mobile.DROP_DEFAULT)


def test_cascade_three_levels_is_three_arms_and_four_shapes():
    made = mobile.mobile(levels=3, layout="cascade")
    nodes = list(walk(made["tree"]))
    assert sum(1 for n in nodes if n["kind"] == "arm") == 3
    assert sum(1 for n in nodes if n["kind"] == "shape") == 4
    assert len(made["parts"]) == 7


@pytest.mark.parametrize("layout", ["balanced", "cascade"])
def test_one_level_is_one_arm_and_two_shapes(layout):
    made = mobile.mobile(levels=1, layout=layout)
    assert len(made["parts"]) == 3


def test_the_same_seed_gives_the_same_mobile():
    a = mobile.mobile(seed=7)
    b = mobile.mobile(seed=7)
    assert len(a["parts"]) == len(b["parts"])
    for pa, pb in zip(a["parts"], b["parts"]):
        assert pa["name"] == pb["name"]
        for qa, qb in zip(pa["cut"], pb["cut"]):
            assert np.allclose(qa, qb), "the same seed builds the same part"
    c = mobile.mobile(seed=8)
    wa = sum(mobile.part_weight(p["cut"])[0] for p in a["parts"])
    wc = sum(mobile.part_weight(p["cut"])[0] for p in c["parts"])
    assert wa != pytest.approx(wc), "another seed varies the sizes another way"


# ------------------------------------------------------------------ the balance

@pytest.mark.parametrize("layout", ["balanced", "cascade"])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_every_arm_hangs_level(layout, seed):
    made = mobile.mobile(levels=3, layout=layout, seed=seed)
    assert made["balance"] < 1e-6
    for arm in arms_of(made):
        hx = arm["hang"][0]
        torque = total = 0.0
        for sub in walk(arm):
            w, com = mobile.part_weight(sub["loops"])
            torque += w * (float(com[0]) - hx)
            total += w
        assert abs(torque) / (total * arm["length"]) < 1e-6, arm["name"]


def test_the_arm_holes_keep_material_and_stay_inside():
    made = mobile.mobile()                       # the defaults: arm_w 8, hole_d 2.5
    for node in walk(made["tree"]):
        if node["kind"] != "arm":
            continue
        capsule, h0, h1, hb = node["cut"]
        for hole in (h0, h1, hb):
            assert all(_point_in_poly(capsule, q) for q in hole), "every hole is inside"
        assert ornament._gap(h0, capsule) >= 2.5 - 1e-9, "the end holes keep the arm"
        assert ornament._gap(h1, capsule) >= 2.5 - 1e-9
        assert ornament._gap(hb, h0) > 0.0, "the holes are clear of each other"
        assert ornament._gap(hb, h1) > 0.0
        # the hanging hole is where it is: between the two ends
        assert 0.0 < node["hole"] < node["length"]


def test_no_two_parts_touch_in_the_assembled_mobile():
    made = mobile.mobile()
    for arm in arms_of(made):
        left, right = arm["children"]
        ea = max(float(q[:, 0].max()) for q in left["loops"])
        eb = min(float(q[:, 0].min()) for q in right["loops"])
        assert eb >= ea - 1e-9, arm["name"]


def test_an_arm_too_short_for_its_shapes_is_refused():
    with pytest.raises(ValueError, match="touch"):
        mobile.mobile(kinds=("bird",), size=60.0, span=300.0)
    # the same mobile on a wider arm is fine
    made = mobile.mobile(kinds=("bird",), size=60.0, span=600.0)
    assert len(made["parts"]) == 15
    # an arm that only has to grow a little grows: the default mobile hangs free
    made = mobile.mobile()
    assert made["tree"]["length"] >= 300.0


def test_four_balanced_levels_need_a_wider_span():
    with pytest.raises(ValueError, match="touch"):
        mobile.mobile(levels=4)
    made = mobile.mobile(levels=4, span=600.0)
    assert len(made["parts"]) == 31


# ------------------------------------------------------------------ what is refused

def test_the_refusals():
    with pytest.raises(ValueError, match="1 and 4"):
        mobile.mobile(levels=0)
    with pytest.raises(ValueError, match="1 and 4"):
        mobile.mobile(levels=5)
    with pytest.raises(ValueError, match="1 and 4"):
        mobile.mobile(levels=None)
    with pytest.raises(ValueError, match="balanced or a cascade"):
        mobile.mobile(layout="spiral")
    with pytest.raises(ValueError, match="15"):
        mobile.mobile(size=10.0)
    with pytest.raises(ValueError, match="200"):
        mobile.mobile(size=300.0)
    with pytest.raises(ValueError, match="100"):
        mobile.mobile(span=50.0)
    with pytest.raises(ValueError, match="1000"):
        mobile.mobile(span=2000.0)
    with pytest.raises(ValueError, match="between 4"):
        mobile.mobile(arm_w=2.0)
    with pytest.raises(ValueError, match="between 4"):
        mobile.mobile(arm_w=30.0)
    with pytest.raises(ValueError, match="narrow"):
        mobile.mobile(hole_d=0.0)
    with pytest.raises(ValueError, match="narrow"):
        mobile.mobile(hole_d=4.0)                # three holes do not fit in an 8 mm arm
    with pytest.raises(ValueError, match="more than zero"):
        mobile.mobile(drop=0.0)
    with pytest.raises(ValueError, match="at least one shape"):
        mobile.mobile(kinds=())
    with pytest.raises(ValueError, match="star"):
        mobile.mobile(kinds=("dragon",))
    with pytest.raises(ValueError, match="closed"):
        mobile.mobile(shapes=[np.zeros((2, 2))])
    # the bounds themselves are fine
    mobile.mobile(levels=1, size=15.0, span=100.0, arm_w=4.0, hole_d=1.0,
                  kinds=("circle",))


# ------------------------------------------------------------------ the selected shapes

def test_selected_shapes_take_the_place_of_the_kinds():
    tri = np.array([[0.0, 0.0], [40.0, 0.0], [20.0, 30.0]])
    made = mobile.mobile(levels=2, shapes=[tri])
    assert len(made["parts"]) == 7, "three arms and four of the selected shape"
    names = [p["name"] for p in made["parts"]]
    assert names.count("Shape 1") == 1 and names.count("Shape 4") == 1
    for part in made["parts"]:
        if part["name"].startswith("Shape"):
            outline, hole = part["cut"]
            assert all(_point_in_poly(outline, q) for q in hole)


# ------------------------------------------------------------------ the flat sheet

def test_flat_lays_the_parts_out_without_touching():
    made = mobile.mobile()
    laid = mobile.flat(made["parts"], gap=4.0)
    assert len(laid["parts"]) == len(made["parts"]) == 15
    w, h = laid["size"]
    assert w > 0.0 and h > 0.0
    boxes = []
    for part in laid["parts"]:
        pts = np.vstack(part["cut"])
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        assert lo[0] >= -1e-9 and lo[1] >= -1e-9, "on the sheet"
        assert hi[0] <= w + 1e-9 and hi[1] <= h + 1e-9, "within the block"
        boxes.append((lo, hi))
    for i, (a0, a1) in enumerate(boxes):
        for b0, b1 in boxes[i + 1:]:
            near = (min(a1[0], b1[0]) - max(a0[0], b0[0]) > -4.0 + 1e-9 and
                    min(a1[1], b1[1]) - max(a0[1], b0[1]) > -4.0 + 1e-9)
            assert not near, "two parts overlap or stand closer than the gap"


def test_flat_of_nothing_is_empty():
    assert mobile.flat([]) == {"parts": [], "size": (0.0, 0.0)}


# ------------------------------------------------------------------ in the window

def test_the_mobile_follows_the_christmas_ornament_in_the_laser_menu(win):
    labels = menu_labels(win, "Laser and Mill")
    assert labels.index("Mobile") == labels.index("Christmas Ornament") + 1
    assert labels.index("Clock Face") == labels.index("Mobile") + 1


def test_the_command_puts_every_part_on_the_cut_layer_in_one_undo_step(win, monkeypatch):
    monkeypatch.setattr(app_module.QDialog, "exec",
                        lambda dlg: QDialog.Accepted)
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    added = win.mobile_dialog()
    cut = win.doc.sheet.default_layer("cut")
    made = mobile.mobile(levels=3, kinds=("star", "moon", "cloud"))
    assert added and len(win.doc.undo_stack) == steps + 1
    assert len(win.doc.sheet.paths) == len(before) + len(added)
    assert len(added) == sum(len(p["cut"]) for p in made["parts"]), "every loop is a path"
    assert all(p.layer == cut and p.closed and p.filled for p in added)
    assert all(p in win.sheet_view.selected_paths() for p in added)
    assert "mobile" in win.hint.text()
    win.doc.undo()
    assert win.doc.sheet.paths == before, "the mobile is not one undo step"


def test_the_dialog_counts_the_parts_and_their_width(win):
    dlg = MobileDialog(win)
    assert dlg.info.text().startswith("15 parts, ")
    assert dlg.bb.button(QDialogButtonBox.Ok).isEnabled()
    # a span too small for the shapes: the reason, and no OK
    dlg.checks["star"].setChecked(False)
    dlg.checks["moon"].setChecked(False)
    dlg.checks["cloud"].setChecked(False)
    dlg.checks["bird"].setChecked(True)
    dlg.size.setValue(200.0)
    dlg.span.setValue(100.0)
    assert "touch" in dlg.info.text()
    assert not dlg.bb.button(QDialogButtonBox.Ok).isEnabled()
    dlg.close()


def test_the_dialog_starts_at_the_last_values_and_remembers_the_new_ones(win, monkeypatch):
    seen = []

    def fill(dlg):
        seen.append((dlg.levels.value(), str(dlg.arrangement.currentData()),
                     sorted(dlg.options()["kinds"]), dlg.size.value(),
                     dlg.vary.isChecked(), dlg.seed.value(), dlg.span.value(),
                     dlg.arm_w.value(), dlg.hole.value()))
        if len(seen) == 1:
            dlg.levels.setValue(2)
            dlg.arrangement.setCurrentIndex(1)          # cascade
            dlg.checks["star"].setChecked(False)
            dlg.checks["moon"].setChecked(False)
            dlg.checks["cloud"].setChecked(False)
            dlg.checks["fish"].setChecked(True)
            dlg.size.setValue(90.0)
            dlg.vary.setChecked(False)
            dlg.seed.setValue(7)
            dlg.span.setValue(400.0)
            dlg.arm_w.setValue(10.0)
            dlg.hole.setValue(3.0)
            return QDialog.Accepted
        return QDialog.Rejected

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.mobile_dialog()
    assert seen[0] == (3, "balanced", ["cloud", "moon", "star"], pytest.approx(60.0),
                       True, 1, pytest.approx(300.0), pytest.approx(8.0),
                       pytest.approx(2.5))
    assert (win.settings.mobile_levels, win.settings.mobile_layout,
            win.settings.mobile_kinds, win.settings.mobile_size,
            win.settings.mobile_vary, win.settings.mobile_seed,
            win.settings.mobile_span, win.settings.mobile_arm_w,
            win.settings.mobile_hole) == \
        (2, "cascade", ["fish"], 90.0, False, 7, 400.0, 10.0, 3.0)
    s = app_module.Settings()
    assert (s.mobile_levels, s.mobile_layout, s.mobile_kinds, s.mobile_size,
            s.mobile_vary, s.mobile_seed, s.mobile_span, s.mobile_arm_w,
            s.mobile_hole) == \
        (2, "cascade", ["fish"], 90.0, False, 7, 400.0, 10.0, 3.0)
    win.mobile_dialog()
    assert seen[1] == (2, "cascade", ["fish"], pytest.approx(90.0), False, 7,
                       pytest.approx(400.0), pytest.approx(10.0),
                       pytest.approx(3.0)), "the next dialog starts where the last one left off"


def test_the_preview_draws_the_mobile_and_the_flat_parts(win):
    dlg = MobileDialog(win)
    QCoreApplication.processEvents()
    assert ink(dlg.preview) > 100, "the preview drew nothing"
    dlg.close()

@pytest.mark.parametrize("levels", [2, 3, 4])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_two_sub_mobiles_never_hang_over_each_other(levels, seed):
    """Only the arm of a sub-mobile was looked at, so in a balanced mobile two sub-mobiles
    hung over each other; every arm is now long enough for its two sides not to touch."""
    span = 600.0 if levels == 4 else 300.0          # four levels need a wider top arm
    made = mobile.mobile(levels=levels, layout="balanced", seed=seed, vary=True, span=span)

    def walk(node):
        yield node
        for c in node.get("children", ()):
            yield from walk(c)

    for node in walk(made["tree"]):
        if node["kind"] != "arm":
            continue
        left, right = node["children"]
        ea = max(float(np.asarray(q)[:, 0].max()) for sub in walk(left) for q in sub["loops"])
        eb = min(float(np.asarray(q)[:, 0].min()) for sub in walk(right) for q in sub["loops"])
        assert eb - ea >= mobile.GAP_MIN - 1e-6, "two sub-mobiles touch"
    assert made["balance"] < 1e-6
