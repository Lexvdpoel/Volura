"""A baseplate that fills a drawer: the squares that fit, cut into pieces that fit the bed.

`gridfinity.drawer_layout` says how many squares of 42 mm a drawer of a size takes, how much
filler is left over on each side and into how few pieces the squares are cut so that every piece,
with the filler it carries against the wall, stays within the bed. `gridfinity.assembled` gives the
pieces where they sit in the drawer and `gridfinity.fitted_baseplate` the same pieces laid out to
print: side by side on the bed with 5 mm between them and every key of a joint lying flat beside
them.

These tests weigh the set against the drawer and against the bed, which is what the feature
promises: the pieces together are the drawer less the clearance and no more, no two of them share
any plastic, every one is one closed volume of the height of a plate standing on `z = 0`, every
square of a piece is the hole of a baseplate and no more, the corners of the set are rounded and
the corners between two pieces are square so they butt together, and a key drops into the two
pieces it joins with a little play and bites into them when it is grown past that.

Run with:  python -m pytest tests/test_gridfinity_drawer.py
"""
import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import manifold3d as mf  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialogButtonBox  # noqa: E402

from volura import gridfinity  # noqa: E402

#: mm³ that two parts may still share and count as apart: the pieces butt against each other and a
#: key rests in its slot without touching it
FIT = 1e-6
#: the drawer of these tests and the bed it is cut for
DRAWER_W, DRAWER_D = 400.0, 300.0
BED_W, BED_D = 220.0, 220.0
CLEAR = 0.5
#: mm to spare on the bed, which is what every piece keeps
ROOM = BED_W - gridfinity.BED_SPARE
#: mm the key is smaller than its slot on every side
PLAY = gridfinity.KEY_PLAY


def layout(**kw):
    return gridfinity.drawer_layout(kw.pop("w", DRAWER_W), kw.pop("d", DRAWER_D),
                                    kw.pop("bed_w", BED_W), kw.pop("bed_d", BED_D),
                                    kw.pop("clearance", CLEAR))


def pieces_of(lay):
    """The pieces and the keys of a drawer, as `assembled` gives them: the pieces first, then the
    keys, one for every joint."""
    made = gridfinity.assembled(DRAWER_W, DRAWER_D, BED_W, BED_D, CLEAR)
    return [m for _n, m in made[:len(lay["pieces"])]], [m for _n, m in made[len(lay["pieces"]):]]


def joints_of(lay):
    """How many joints a layout has: across the middle of every edge two pieces share that is long
    enough for a slot and deep enough on both sides of it for the slot not to cut a piece in two,
    counted once from the piece at the left or the front of the edge."""
    n = 0
    for pc in lay["pieces"]:
        for side, along in (("right", "y"), ("back", "x")):
            mate = [q for q in lay["pieces"]
                    if q["row0"] == pc["row0"] + (pc["rows"] if along == "x" else 0)
                    and q["col0"] == pc["col0"] + (pc["cols"] if along == "y" else 0)]
            if not mate:
                continue
            mate = mate[0]
            long_edge = pc["rows"] if along == "y" else pc["cols"]
            across = min(pc["cols"], mate["cols"]) if along == "y" \
                else min(pc["rows"], mate["rows"])
            n += long_edge >= gridfinity.JOINT_MIN and across >= gridfinity.JOINT_ACROSS
    return n


def span(m):
    b = np.asarray(m.bounding_box(), dtype=float)
    return b[3:] - b[:3]


def bbox(m):
    """The bounding box of a manifold as (low, high)."""
    b = np.asarray(m.bounding_box(), dtype=float)
    return b[:3], b[3:]


def low(m):
    return bbox(m)[0]


def inside(m, x, y, z=2.0):
    """Is there plastic at `x`, `y`, a little above the bed?"""
    probe = mf.Manifold.cube([0.2, 0.2, 0.2]).translate((x - 0.1, y - 0.1, z - 0.1))
    return share(m, probe) > FIT


def share(a, b):
    return mf.Manifold.batch_boolean([a, b], mf.OpType.Intersect).volume()


# ------------------------------------------------------------------ the layout

def test_the_squares_that_fit_a_drawer_and_the_filler_that_is_left():
    lay = layout()
    cols = int((DRAWER_W - 2.0 * CLEAR) // gridfinity.GRID)
    rows = int((DRAWER_D - 2.0 * CLEAR) // gridfinity.GRID)
    assert (lay["cols"], lay["rows"]) == (cols, rows) == (9, 7)
    assert lay["pad_x"] == pytest.approx((DRAWER_W - 2.0 * CLEAR - cols * gridfinity.GRID) / 2.0)
    assert lay["pad_y"] == pytest.approx((DRAWER_D - 2.0 * CLEAR - rows * gridfinity.GRID) / 2.0)
    assert lay["pad_x"] == pytest.approx(10.5) and lay["pad_y"] == pytest.approx(2.5)
    assert lay["pad_x"] >= 0.0 and lay["pad_y"] >= 0.0


def test_the_pieces_are_cut_on_square_boundaries_and_each_fits_the_bed():
    lay = layout()
    bands_x, bands_y = [], []
    for pc in lay["pieces"]:
        assert pc["col0"] * 1.0 == int(pc["col0"]), "a cut is not on a square boundary"
        if pc["col0"] not in [b[0] for b in bands_x]:
            bands_x.append((pc["col0"], pc["cols"]))
        if pc["row0"] not in [b[0] for b in bands_y]:
            bands_y.append((pc["row0"], pc["rows"]))
        assert pc["size"] == pytest.approx((pc["cols"] * gridfinity.GRID + pc["pad_left"]
                                            + pc["pad_right"],
                                            pc["rows"] * gridfinity.GRID + pc["pad_front"]
                                            + pc["pad_back"]))
        assert pc["size"][0] <= ROOM and pc["size"][1] <= ROOM, "a piece is over the bed"
    assert [n for _c, n in bands_x] == [3, 3, 3], "the squares are not cut as evenly as they can"
    assert [n for _r, n in bands_y] == [4, 3]
    assert sum(n for _c, n in bands_x) == lay["cols"]
    assert sum(n for _r, n in bands_y) == lay["rows"]
    # two bands of columns would have to hold nine squares with the 10.5 mm of filler on both of
    # them, and five squares with that filler are 220.5 millimetres: over the bed
    assert 5 * gridfinity.GRID + lay["pad_x"] > ROOM


def test_the_filler_is_only_on_the_edges_that_face_the_wall():
    lay = layout()
    for pc in lay["pieces"]:
        left, right = pc["col0"] == 0, pc["col0"] + pc["cols"] == lay["cols"]
        front, back = pc["row0"] == 0, pc["row0"] + pc["rows"] == lay["rows"]
        assert pc["pad_left"] == (lay["pad_x"] if left else 0.0)
        assert pc["pad_right"] == (lay["pad_x"] if right else 0.0)
        assert pc["pad_front"] == (lay["pad_y"] if front else 0.0)
        assert pc["pad_back"] == (lay["pad_y"] if back else 0.0)


@pytest.mark.parametrize("kw", [{"w": 40.0}, {"d": 40.0}, {"bed_w": 40.0}, {"bed_d": 40.0},
                                {"w": 50.0, "d": 50.0, "bed_w": 50.0, "bed_d": 50.0}])
def test_a_drawer_smaller_than_a_square_or_a_bed_too_small_are_refused(kw):
    with pytest.raises(ValueError):
        layout(**kw)


def test_a_drawer_that_fits_the_bed_is_one_piece_and_wants_no_keys():
    lay = layout(w=60.0, d=60.0)
    assert len(lay["pieces"]) == 1
    assert lay["pieces"][0]["pad_left"] == pytest.approx(8.5)
    made = gridfinity.assembled(60.0, 60.0, BED_W, BED_D, CLEAR)
    assert len(made) == 1, "a piece that fits the bed is not split and gets no keys"
    assert joints_of(lay) == 0
    assert span(made[0][1]) == pytest.approx([59.0, 59.0, gridfinity.PLATE_HEIGHT])
    assert low(made[0][1]) == pytest.approx([0.0, 0.0, 0.0])


# ------------------------------------------------------------------ the pieces

def test_the_pieces_together_are_the_drawer_less_the_clearance():
    lay = layout()
    solids, _keys = pieces_of(lay)
    whole = solids[0]
    for m in solids[1:]:
        whole = whole + m
    lo, hi = bbox(whole)
    assert lo[:2] == pytest.approx([0.0, 0.0]), "the set does not start at the corner"
    assert hi[:2] == pytest.approx([DRAWER_W - 2.0 * CLEAR, DRAWER_D - 2.0 * CLEAR])
    for i in range(len(solids)):
        for j in range(i + 1, len(solids)):
            assert share(solids[i], solids[j]) < FIT, "two pieces share plastic"


def test_every_piece_is_one_closed_volume_of_the_height_of_a_plate():
    n = len(layout()["pieces"])
    made = gridfinity.assembled(DRAWER_W, DRAWER_D, BED_W, BED_D, CLEAR)
    for i, (name, m) in enumerate(made):
        high = gridfinity.PLATE_HEIGHT if i < n else gridfinity.KEY_HEIGHT
        assert m.status() == mf.Error.NoError, name
        assert not m.is_empty() and len(m.decompose()) == 1, f"{name} is not one volume"
        assert span(m)[2] == pytest.approx(high), f"{name} is not the height"
        assert low(m)[2] == pytest.approx(0.0), f"{name} does not stand on z = 0"


def test_every_square_of_a_piece_is_the_hole_of_a_baseplate():
    plain = {"col0": 0, "cols": 1, "row0": 0, "rows": 1, "pad_left": 0.0, "pad_right": 0.0,
             "pad_front": 0.0, "pad_back": 0.0, "size": (gridfinity.GRID, gridfinity.GRID)}
    one = gridfinity._drawer_piece(plain, {"cols": 1, "rows": 1, "pad_x": 0.0, "pad_y": 0.0},
                                   joints=False)
    assert one.volume() == pytest.approx(gridfinity.gridfinity_baseplate(1, 1).volume(), rel=1e-9)
    lay = layout()
    for pc in lay["pieces"]:
        piece = gridfinity._drawer_piece(pc, lay)
        x0 = lay["pad_x"] + pc["col0"] * gridfinity.GRID
        y0 = lay["pad_y"] + pc["row0"] * gridfinity.GRID
        for a in range(pc["cols"]):
            for b in range(pc["rows"]):
                probe = mf.Manifold.cube([6.0, 6.0, gridfinity.PLATE_HEIGHT - 1.0]).translate(
                    (x0 + (a + 0.5) * gridfinity.GRID - 3.0,
                     y0 + (b + 0.5) * gridfinity.GRID - 3.0, 0.5))
                assert share(piece, probe) < FIT, "a square of a piece is not open"


def test_the_corners_of_the_set_are_rounded_and_the_corners_between_pieces_are_square():
    lay = layout()
    made = [gridfinity._drawer_piece(pc, lay, joints=False) for pc in lay["pieces"]]
    r = gridfinity.PLATE_RADIUS
    # the front left corner of the set is rounded, and the filler behind it is still solid
    assert not inside(made[0], 0.5, 0.5), "the corner of the set is not rounded"
    assert inside(made[0], 2.0, 2.0), "the rounding cuts into the filler"
    assert inside(made[0], 0.5 * lay["pad_x"], 80.0), "the filler on the left is not solid"
    # the corner where two pieces meet is square, so the plastic reaches into it and the two butt
    edge = lay["pad_x"] + lay["pieces"][1]["col0"] * gridfinity.GRID
    assert inside(made[1], edge + 0.5, lay["pad_y"] + r), "the corner between two pieces is round"
    assert inside(made[0], edge - 0.5, lay["pad_y"] + r), "a piece is short at the joint"


# ------------------------------------------------------------------ the keys

def test_there_is_one_key_for_every_joint_and_it_drops_in_with_play():
    lay = layout()
    solids, keys = pieces_of(lay)
    assert len(keys) == joints_of(lay) == 7, "there is no key for every joint"
    grown = mf.Manifold.cube([2.0 * 0.2] * 3, center=True)
    for key in keys:
        assert key.status() == mf.Error.NoError and len(key.decompose()) == 1
        assert span(key)[2] == pytest.approx(gridfinity.KEY_HEIGHT), "a key does not lie flat"
        for piece in solids:
            assert share(key, piece) < FIT, "a key rubs the pieces it joins"
        bites = [share(key.minkowski_sum(grown), piece) for piece in solids]
        assert sum(1 for v in bites if v > FIT) == 2, "a key does not join exactly two pieces"
        assert max(bites) < 10.0, "a key grown by 0.2 mm bites much too deep"


def test_the_two_pieces_of_a_joint_agree_on_it():
    """A joint is cut in the two pieces that share an edge, so both have to agree on it - also
    next to a band of one square deep - and the key of every joint joins exactly the two pieces
    that have its slot."""
    lay = gridfinity.drawer_layout(137.0, 236.0, 141.0, 141.0, 0.5)
    assert [r for _r, r in sorted({pc["row0"]: pc["rows"] for pc in lay["pieces"]}.items())] \
        == [2, 2, 1], "no thin band in this drawer"
    assert joints_of(lay) == len(gridfinity._joints(lay)) == 2, "the joints are not where they " \
                                                               "should be"
    made = gridfinity.assembled(137.0, 236.0, 141.0, 141.0, 0.5)
    n = len(lay["pieces"])
    for name, m in made:
        assert m.status() == mf.Error.NoError and len(m.decompose()) == 1, f"{name} falls apart"
    keys = [m for _n, m in made[n:]]
    assert len(keys) == 2, "there is no key for every joint"
    grown = mf.Manifold.cube([2.0 * 0.2] * 3, center=True)
    for key in keys:
        bites = [share(key.minkowski_sum(grown), m) for _n, m in made[:n]]
        assert sum(1 for v in bites if v > FIT) == 2, "a key does not join exactly two pieces"
        for _name, m in made[:n]:
            assert share(key, m) < FIT, "a key rubs a piece"


def test_no_key_stands_in_a_square_where_a_bin_foot_goes():
    """A baseplate is nearly all holes for the feet of the bins: a key in the middle of a square,
    as high as the plate, would keep a bin out. The keys lie in the wall between two squares,
    under the neck of the profile, so all of a key and all of its slot is plastic of the plate
    without joints."""
    lay = layout()
    plain = gridfinity.assembled(DRAWER_W, DRAWER_D, BED_W, BED_D, CLEAR, joints=False)
    whole = mf.Manifold.batch_boolean([m for _n, m in plain], mf.OpType.Add)
    _solids, keys = pieces_of(lay)
    for key in keys:
        assert (key - whole).volume() < FIT, "a key stands where a bin foot goes"
    for x, y, along in gridfinity._joints(lay):
        slot = mf.Manifold.extrude(gridfinity._joint_shape(0.0),
                                   gridfinity.KEY_HEIGHT + gridfinity.KEY_PLAY)
        slot = (slot if along == "y" else slot.rotate((0.0, 0.0, 90.0))).translate((x, y, 0.0))
        assert (slot - whole).volume() < FIT, "a slot opens into a square"


def test_a_key_is_the_joint_of_its_slot_and_smaller_on_every_side():
    _solids, keys = pieces_of(layout())
    key = keys[0]
    lo, hi = bbox(key)
    # the key is the double dovetail of the joint, PLAY millimetres inside it on every side, so it
    # is that much narrower across the joint and that much shorter along it
    across = hi[0] - lo[0] if hi[0] - lo[0] > hi[1] - lo[1] else hi[1] - lo[1]
    along = hi[1] - lo[1]
    # the key is the double dovetail of the joint, PLAY millimetres inside it on every side: its
    # ends are that much shorter, and its widest point is where the eroded slanted side meets the
    # eroded end, which is a little less than a side of PLAY further in than that
    slope = (gridfinity.KEY_WIDTH - gridfinity.KEY_WAIST) / (2.0 * gridfinity.KEY_DEPTH)
    wide = (0.5 * gridfinity.KEY_WAIST + slope * (gridfinity.KEY_DEPTH - PLAY)
            - PLAY * (1.0 + slope * slope) ** 0.5)
    assert across == pytest.approx(2.0 * gridfinity.KEY_DEPTH - 2.0 * PLAY, abs=0.01)
    assert along == pytest.approx(2.0 * wide, abs=0.01)
    slot = gridfinity._joint_solid(0.0, "y" if hi[0] - lo[0] > hi[1] - lo[1] else "x",
                                   gridfinity.MARGIN).translate(
        (0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.0))
    assert share(key, slot) == pytest.approx(key.volume(), rel=1e-9), "the key is not in its slot"
    assert slot.volume() > key.volume(), "the slot is not wider than the key"


def test_without_keys_the_pieces_are_the_same_and_the_slots_are_cut_when_they_are_asked():
    lay = layout()
    plain = gridfinity.assembled(DRAWER_W, DRAWER_D, BED_W, BED_D, CLEAR, joints=False)
    assert len(plain) == len(lay["pieces"]), "there are pieces when no keys are asked for"
    for i, pc in enumerate(lay["pieces"]):
        assert span(plain[i][1]) == pytest.approx(pc["size"] + (gridfinity.PLATE_HEIGHT,))
        want = gridfinity._drawer_piece(pc, lay, joints=True)
        assert plain[i][1].volume() > want.volume(), "the slots of the joints are not cut"


# ------------------------------------------------------------------ on the bed

def test_the_pieces_lie_side_by_side_on_the_bed_and_none_is_stacked():
    lay = layout()
    made = gridfinity.fitted_baseplate(DRAWER_W, DRAWER_D, BED_W, BED_D)
    assert len(made) == len(lay["pieces"]) + joints_of(lay)
    for i, (name, m) in enumerate(made):
        assert m.status() == mf.Error.NoError and len(m.decompose()) == 1, name
        assert low(m)[2] == pytest.approx(0.0), f"{name} does not lie on the bed"
        assert span(m)[0] <= ROOM and span(m)[1] <= ROOM, f"{name} is over the bed"
        for _name, other in made[i + 1:]:
            assert share(m, other) < FIT, f"{name} shares the bed with {_name}"


# ------------------------------------------------------------------ in the dialog

def test_the_dialog_adds_the_pieces_and_the_keys_in_one_undo_step(monkeypatch, tmp_path):
    from PySide6.QtCore import QCoreApplication
    from PySide6.QtWidgets import QDialog
    app = QApplication.instance() or QApplication(sys.argv[:1])
    import volura.app as app_module
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    w = app_module.MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()
    bed = w.settings.bed_size
    lay = gridfinity.drawer_layout(DRAWER_W, DRAWER_D, bed[0], bed[1], CLEAR)
    want = len(lay["pieces"]) + joints_of(lay)

    def fill(dlg):
        dlg.kind.setCurrentIndex(dlg.kind.findData("drawer"))
        assert dlg.drawer_w.isEnabled() and dlg.joints.isEnabled(), "no drawer to fill"
        assert not dlg.units.isEnabled(), "a drawer has no height units"
        dlg.drawer_w.setValue(DRAWER_W)
        dlg.drawer_d.setValue(DRAWER_D)
        dlg.clearance.setValue(CLEAR)
        dlg.joints.setChecked(True)
        assert "squares" in dlg.info.text() and f"{len(lay['pieces'])} pieces" in dlg.info.text(), \
            dlg.info.text()
        return QDialog.Accepted

    steps = len(w.doc.undo_stack)
    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    try:
        w.gridfinity_dialog()
        deadline = time.monotonic() + 60.0
        while len(w.doc.groups) < want and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.005)
        assert len(w.doc.groups) == want, "the plate is not in the model"
        assert len(w.doc.undo_stack) == steps + 1, "the plate is not one undo step"
        boxes = [g.ents.to_manifold().bounding_box() for g in w.doc.groups]
        assert min(b[2] for b in boxes) == pytest.approx(0.0), "the pieces are not on the bed"
        assert min(b[1] for b in boxes) == pytest.approx(0.0), "the pieces do not start at the front"
        for g in w.doc.groups:
            assert g.ents.to_manifold().status() == mf.Error.NoError, g.name
        s = app_module.Settings()
        assert s.grid_kind == "drawer"
        assert (s.gridfinity_drawer_w, s.gridfinity_drawer_d) == (DRAWER_W, DRAWER_D)
        assert (s.gridfinity_clearance, s.gridfinity_joints) == (CLEAR, True)
        w.doc.undo()
        assert w.doc.groups == [], "one undo does not take the plate away again"
    finally:
        w.settings.grid_kind = "bin"
        w.settings.gridfinity_drawer_w = gridfinity.DRAWER_W
        w.settings.gridfinity_drawer_d = gridfinity.DRAWER_D
        w.settings.gridfinity_clearance = gridfinity.CLEAR_DEFAULT
        w.settings.gridfinity_joints = True
        w.settings.save()
        w.doc.dirty = False
        w.close()


def test_the_dialog_says_when_a_drawer_cannot_be_filled(monkeypatch, tmp_path):
    from PySide6.QtWidgets import QDialog
    app = QApplication.instance() or QApplication(sys.argv[:1])
    import volura.app as app_module
    from volura.part_dialogs import GridfinityDialog
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    w = app_module.MainWindow()
    w.doc.dirty = False
    bed = w.settings.bed_size
    w.settings.bed_size = (40.0, bed[1], bed[2])       # a bed smaller than one square
    try:
        dlg = GridfinityDialog(w)
        dlg.kind.setCurrentIndex(dlg.kind.findData("drawer"))
        dlg.drawer_w.setValue(DRAWER_W)
        dlg.drawer_d.setValue(DRAWER_D)
        assert "bed" in dlg.info.text(), dlg.info.text()
        assert not dlg.bb.button(QDialogButtonBox.Ok).isEnabled(), "OK is still offered"
        dlg.kind.setCurrentIndex(dlg.kind.findData("baseplate"))
        assert dlg.info.text() == "", "a baseplate says nothing about a drawer"
        dlg.deleteLater()
    finally:
        w.settings.bed_size = bed
        w.doc.dirty = False
        w.close()