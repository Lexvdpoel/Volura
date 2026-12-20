"""Edge-lit signs: the artwork engraved in an acrylic panel, in a base for an LED strip.

`edge_lit.panel` puts a margin of acrylic around the closed loops of the artwork - a
rectangle with rounded corners, or the contour of the artwork itself grown by the margin -
and a tab at the bottom that stands in the base; the engraving is mirrored about the
middle of the panel when it goes on the back. `edge_lit.base` stacks the layers of the
base: the bottom sheet, the frames with the channel of the LED strip (the last one also
the channel of the cable, out of the back) and the top with the slot for the tab.
`edge_lit.edge_lit` does both and lays them out on the worksheet.

In the window (Qt offscreen) the selected closed shapes stay as they are and the sign goes
to the right of them in one undo step: the panel on "Acrylic", the engraving on "Acrylic
engraving" and the layers of the base on the cutting layer.

Run with:  python -m pytest tests/test_edge_lit.py
"""
import math
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import cam, edge_lit  # noqa: E402
from volura.sheet_dialogs import EdgeLitDialog  # noqa: E402
from volura.vector2d import _point_in_poly, next_src, polygon_area  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

#: the artwork of most tests: 50 x 20 mm, from (0, 0) to (50, 20)
ART = [np.array([[0.0, 0.0], [50.0, 0.0], [50.0, 20.0], [0.0, 20.0]])]


def circle(r, segments=96, at=(0.0, 0.0)):
    """A circle as a closed loop of points, Y up."""
    a = np.arange(segments) * (2.0 * math.pi / segments)
    return np.column_stack([np.cos(a) * r + at[0], np.sin(a) * r + at[1]])


def bbox(loops) -> tuple:
    """(lo, hi) of the loops."""
    pts = np.vstack([np.asarray(q, dtype=float) for q in loops])
    return pts.min(axis=0), pts.max(axis=0)


def inside(loops, p) -> bool:
    """Whether the point `p` lies in the region the loops bound, with the even-odd rule."""
    p = np.asarray(p, dtype=float)
    return sum(1 for q in loops if _point_in_poly(np.asarray(q, dtype=float), p)) % 2 == 1


def samples(loops):
    """Points of the artwork to measure from: every corner and the middle of every edge."""
    out = []
    for q in loops:
        q = np.asarray(q, dtype=float)
        for i, p in enumerate(q):
            out.append(p)
            out.append(0.5 * (p + q[(i + 1) % len(q)]))
    return out


def reach_x(loops) -> float:
    """How far to the right the loops reach."""
    return float(max(float(np.asarray(q, dtype=float)[:, 0].max()) for q in loops))


# ------------------------------------------------------------------ the panel

def test_the_panel_is_the_artwork_with_a_margin_around_it():
    made = edge_lit.panel(ART, margin=8.0)
    assert (made["body_w"], made["body_h"]) == pytest.approx((66.0, 36.0))
    lo, hi = bbox(made["outline"])
    assert lo[0] == pytest.approx(-8.0) and hi[1] == pytest.approx(28.0), "the body around it"
    assert made["h"] == pytest.approx(made["body_h"] + made["tab_h"]), "and the tab below it"


def test_the_tab_is_centred_and_as_wide_as_the_base_leaves_of_it():
    made = edge_lit.panel(ART, margin=8.0)
    assert made["tab_w"] == pytest.approx(made["length"] - 2.0 * edge_lit.WALL)
    lo, hi = bbox(made["outline"])
    low = made["body_lo"][1] - made["tab_h"]
    bottom = np.vstack(made["outline"])
    feet = bottom[np.isclose(bottom[:, 1], low, atol=1e-9)]
    assert len(feet) >= 2, "the tab has a bottom edge"
    assert feet[:, 0].min() == pytest.approx(0.5 * (lo[0] + hi[0]) - 0.5 * made["tab_w"])
    assert feet[:, 0].max() == pytest.approx(0.5 * (lo[0] + hi[0]) + 0.5 * made["tab_w"])
    assert made["tab_h"] == pytest.approx(edge_lit.tab_depth())


def test_the_base_len_of_a_narrow_panel_makes_the_tab_narrow_too():
    made = edge_lit.panel(ART, margin=8.0, base_len=40.0)
    assert made["tab_w"] == pytest.approx(40.0 - 2.0 * edge_lit.WALL)
    assert made["length"] == pytest.approx(40.0)


def test_mirror_flips_the_artwork_and_keeps_it_in_the_panel():
    art = [np.array([[0.0, 0.0], [30.0, 0.0], [30.0, 12.0]])]   # a triangle, not symmetric
    plain = edge_lit.panel(art, margin=8.0, mirror=False)
    made = edge_lit.panel(art, margin=8.0, mirror=True)
    cx = 0.5 * (plain["body_lo"][0] + plain["body_hi"][0])
    for want, got in zip(plain["engrave"], made["engrave"]):
        assert np.allclose(np.asarray(got)[:, 0], 2.0 * cx - np.asarray(want)[:, 0])
    lo, hi = bbox(made["engrave"])
    body_lo, body_hi = np.asarray(plain["body_lo"]), np.asarray(plain["body_hi"])
    assert (lo >= body_lo - 1e-9).all() and (hi <= body_hi + 1e-9).all(), "it stays in the panel"


def test_the_contour_stays_a_margin_away_from_the_artwork():
    art = ART + [circle(6.0, at=(70.0, 10.0))]
    made = edge_lit.panel(art, margin=8.0, shape="contour")
    assert made["outline"], "there is an outline"
    # the arcs of an offset are polygons inscribed in the circle, so a corner of the
    # contour may sit a hundredth of a millimetre inside the true margin
    for p in samples(art):
        near = min(cam._edge_distance(q, p) for q in made["outline"])
        assert near >= 8.0 - 0.05, f"{p} is too close to the contour"
    lo, hi = bbox(made["outline"])
    assert hi[1] == pytest.approx(28.0), "the top follows the artwork"
    assert lo[1] == pytest.approx(-8.0 - edge_lit.tab_depth()), \
        "the bottom is straight, with the tab below it"


def test_the_contour_of_a_rectangle_is_as_wide_and_high_as_the_panel():
    plain = edge_lit.panel(ART, margin=8.0)
    made = edge_lit.panel(ART, margin=8.0, shape="contour")
    assert made["body_w"] == pytest.approx(plain["body_w"])
    assert made["body_h"] == pytest.approx(plain["body_h"])


def test_the_corners_are_rounded_with_the_radius_and_sharp_without_it():
    sharp = edge_lit.panel(ART, margin=8.0, radius=0.0)
    made = edge_lit.panel(ART, margin=8.0, radius=4.0)
    lo, hi = np.asarray(sharp["body_lo"]), np.asarray(sharp["body_hi"])
    top = [(lo[0], hi[1]), (hi[0], hi[1])]
    for panel_, want in ((sharp, True), (made, False)):
        pts = np.vstack(panel_["outline"])
        has = [bool(np.isclose(pts, np.asarray(c), atol=1e-9).all(axis=1).any()) for c in top]
        assert has == [want, want], f"the corners are {'' if want else 'not '}sharp as asked"
    cut = abs(polygon_area(max(sharp["outline"], key=lambda q: abs(polygon_area(q))))) \
        - abs(polygon_area(max(made["outline"], key=lambda q: abs(polygon_area(q)))))
    assert cut == pytest.approx((4.0 - math.pi) * 16.0, abs=0.2), "four corners of radius 4"


def test_a_panel_that_is_too_narrow_for_a_tab_is_an_error():
    tiny = [np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])]
    with pytest.raises(ValueError):
        edge_lit.panel(tiny, margin=0.5, base_len=10.0)     # 10 - 2 x 6 mm of wall: nothing
    with pytest.raises(ValueError):
        edge_lit.panel([])
    with pytest.raises(ValueError):
        edge_lit.panel([np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]])])   # no area
    with pytest.raises(ValueError):
        edge_lit.panel(ART, margin=0.0)
    with pytest.raises(ValueError):
        edge_lit.panel(ART, tab_h=0.0)


# ------------------------------------------------------------------ the base

def names(layers) -> list:
    return [layer["name"] for layer in layers]


def test_the_frames_are_as_high_as_the_strip_and_the_cable():
    assert names(edge_lit.base(66.0, led_h=3.0, sheet=3.0, cable_d=3.0)) == \
        ["Bottom", "Frame", "Top"]
    assert names(edge_lit.base(66.0, led_h=3.0, sheet=3.0, cable_d=5.0)) == \
        ["Bottom", "Frame", "Frame", "Top"], "a 5 mm cable does not lie in one 3 mm frame"
    assert names(edge_lit.base(66.0, led_h=5.0, sheet=3.0, cable_d=3.0)) == \
        ["Bottom", "Frame", "Frame", "Top"]
    assert names(edge_lit.base(66.0, led_h=5.0, sheet=3.0)) == ["Bottom", "Frame", "Frame",
                                                              "Top"]
    assert names(edge_lit.base(66.0, led_h=30.0, sheet=3.0)).count("Frame") == 10


def test_the_cable_channel_reaches_out_of_the_back():
    layers = edge_lit.base(66.0, sheet=3.0, led_h=5.0, cable_d=5.0)
    frame = layers[-2]["cut"]
    lo, hi = bbox(frame)
    wall, cable = edge_lit.WALL, 5.0
    assert not inside(frame, (wall + 0.5 * cable, hi[1] - 0.01)), "the channel is open at the back"
    for x in (wall - 0.5, wall + cable + 0.5):
        assert inside(frame, (x, hi[1] - 0.01)), "and nowhere else"
    assert inside(layers[0]["cut"], (wall + 0.5 * cable, hi[1] - 0.01)), \
        "the bottom sheet has no channel at all"


def test_every_frame_has_the_cable_channel_and_the_bottom_none():
    layers = edge_lit.base(66.0, sheet=3.0, led_h=9.0)      # three frames
    lo, hi = bbox(layers[1]["cut"])
    at = (edge_lit.WALL + 1.0, hi[1] - 0.01)
    for frame in layers[1:-1]:
        assert not inside(frame["cut"], at), "the cable lies on the bottom plate: every frame"
    assert inside(layers[0]["cut"], at), "the bottom plate is whole"
    assert inside(layers[-1]["cut"], at), "and the top covers the channel"


def test_the_slot_of_the_top_is_over_the_channel_of_the_strip():
    layers = edge_lit.base(66.0, thickness_acrylic=3.0, sheet=3.0, led_h=9.0, slot_clear=0.2)
    top = layers[-1]["cut"]
    slot = [q for q in top if not np.isclose(np.asarray(q)[:, 0].max(), 66.0)]
    assert len(slot) == 1, "the top is the plate with one slot in it"
    lo, hi = bbox(slot)
    assert hi[1] - lo[1] == pytest.approx(3.2), "the acrylic plus the clearance"
    assert hi[0] - lo[0] == pytest.approx(66.0 - 2.0 * edge_lit.WALL + 0.4)
    assert 0.5 * (lo[0] + hi[0]) == pytest.approx(33.0), "centred on the panel"
    frame = layers[1]["cut"]
    for x, y in ((6.5, 6.5), (59.5, 15.5), (33.0, 11.0)):
        assert not inside(frame, (x, y)), "the channel of the strip runs a wall in from the ends"
    for x, y in ((5.5, 11.0), (60.5, 11.0), (33.0, 5.5)):
        assert inside(frame, (x, y)), "with the wall around it"
    middle = (0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]))
    for f in layers[1:-1]:
        assert not inside(f["cut"], middle), "the middle of the slot lies over the channel"


def test_the_tab_reaches_just_above_the_strip():
    for sheet, led_h in ((3.0, 3.0), (3.0, 5.0), (2.0, 5.0), (6.0, 3.0)):
        depth = edge_lit.tab_depth(sheet, led_h)
        frames = edge_lit.frames(sheet, led_h)
        assert depth == pytest.approx(max(sheet, sheet + frames * sheet - led_h))
        assert depth >= sheet
    made = edge_lit.edge_lit(ART, sheet=3.0, led_h=5.0)
    assert made["panel"]["tab_h"] == pytest.approx(edge_lit.tab_depth(3.0, 5.0))


def test_the_tab_fits_the_slot():
    made = edge_lit.edge_lit(ART, acrylic=3.0, sheet=3.0, slot_clear=0.2)
    top = made["base"][-1]["cut"]
    slot = [q for q in top if not np.isclose(np.asarray(q)[:, 0].max(),
                                             reach_x(made["base"][0]["cut"]))]
    lo, hi = bbox(slot)
    tab_w, tab_h = made["panel"]["tab_w"], made["panel"]["tab_h"]
    assert tab_w <= (hi[0] - lo[0]) - 2.0 * 0.2 + 1e-9, "the tab is narrower than the slot"
    assert 3.0 <= (hi[1] - lo[1]) - 0.2 + 1e-9, "the acrylic fits the slot"
    assert tab_h > 0.0


def test_a_base_that_cannot_be_made_is_an_error():
    with pytest.raises(ValueError):
        edge_lit.base(66.0, wall=2.0)                     # a wall of 2 mm is no wall
    with pytest.raises(ValueError):
        edge_lit.base(66.0, thickness_acrylic=10.0, led_w=10.0)   # a slot of 10.2 in 10 mm
    with pytest.raises(ValueError):
        edge_lit.base(0.0)
    with pytest.raises(ValueError):
        edge_lit.base(66.0, sheet=0.0)
    with pytest.raises(ValueError):
        edge_lit.base(66.0, cable_d=-1.0)
    with pytest.raises(ValueError):
        edge_lit.base(66.0, depth=-1.0)
    with pytest.raises(ValueError):
        edge_lit.base(10.0)                               # 10 mm with a 6 mm wall: nothing
    with pytest.raises(ValueError):
        edge_lit.edge_lit([])
    with pytest.raises(ValueError):
        edge_lit.edge_lit(ART, gap=-1.0)


def test_the_deeper_base_keeps_the_channel_in_it():
    layers = edge_lit.base(66.0, depth=40.0)
    lo, hi = bbox(layers[0]["cut"])
    assert hi[1] == pytest.approx(40.0)
    frame = layers[-2]["cut"]
    assert not inside(frame, (edge_lit.WALL + 1.0, hi[1] - 0.01)), \
        "the channel still reaches the back"
    assert not inside(frame, (33.0, 0.5 * (lo[1] + hi[1]))), "the strip is in the middle of it"


# ------------------------------------------------------------------ the whole sign

def test_the_layers_of_the_sign_stand_beside_each_other():
    made = edge_lit.edge_lit(ART + [circle(6.0, at=(70.0, 10.0))], gap=5.0)
    panel_lo, panel_hi = bbox(made["panel"]["outline"])
    x = panel_hi[0]
    for layer in made["base"]:
        lo, hi = bbox(layer["cut"])
        assert lo[0] == pytest.approx(x + 5.0), "the next layer is a gap further on"
        assert lo[1] == pytest.approx(panel_lo[1] + made["panel"]["tab_h"]), \
            "and on the line of the bottom of the panel"
        x = hi[0]
    size = made["size"]
    assert (size["panel_w"], size["panel_h"]) == pytest.approx((92.0, 36.0))
    assert (size["base_l"], size["base_d"], size["base_h"]) == \
        pytest.approx((92.0, 22.0, 12.0)), \
        "two frames: a 5 mm cable"
    assert abs(polygon_area(made["panel"]["outline"][0])) > 0.0


# ------------------------------------------------------------------ in the window

@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()
    w.resize(900, 600)
    s = w.settings
    s.edgelit_margin, s.edgelit_shape, s.edgelit_radius = 8.0, "rect", 4.0
    s.edgelit_mirror = True
    s.edgelit_acrylic, s.edgelit_sheet = 3.0, 3.0
    s.edgelit_led_w, s.edgelit_led_h, s.edgelit_cable = 10.0, 3.0, 5.0
    yield w
    w.doc.dirty = False
    w.close()


def accept_dialog(monkeypatch):
    monkeypatch.setattr(app_module.QDialog, "exec", lambda dlg: QDialog.Accepted)


def shape(win, pts, src=None, op="cut"):
    """A closed path on a layer of the worksheet by operation; selected."""
    sheet = win.doc.sheet
    layer = sheet.default_layer(op) or sheet.free_layer_name(op)
    p = sheet.add_path(pts, closed=True, layer=layer, src=next_src(sheet.paths)
                       if src is None else src)
    win.set_mode("2d")
    win.sheet_view.add_to_selection([p])
    return p


def test_the_sign_goes_beside_the_selection_in_one_undo_step(win, monkeypatch):
    accept_dialog(monkeypatch)
    square = shape(win, [[0.0, 0.0], [50.0, 0.0], [50.0, 20.0], [0.0, 20.0]])
    ring = shape(win, circle(8.0, at=(60.0, 10.0)), op="engrave")
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    made = win.edge_lit_dialog()
    assert len(win.doc.undo_stack) == steps + 1, "one undo step for the whole sign"
    assert made and len(made) == len(before) - 2 + 1 + 2 + 5, \
        "outline, engraving and the base: bottom, two frames, top (two loops)"
    sheet = win.doc.sheet
    assert sheet.layers["Acrylic"].op == "cut"
    assert sheet.layers["Acrylic engraving"].op == "engrave"
    acrylic = [p for p in made if p.layer == "Acrylic"]
    engraving = [p for p in made if p.layer == "Acrylic engraving"]
    assert len(acrylic) == 1 and len(engraving) == 2, "the panel and the artwork"
    assert all(p.closed and p.filled for p in made)
    cut = sheet.default_layer("cut")
    base = [p for p in made if p.layer == cut]
    assert len(base) == 5, "the bottom, two frames and the top with its slot"
    panel_hi = reach_x([p.pts for p in acrylic + engraving])
    assert min(float(np.asarray(p.pts)[:, 0].min()) for p in base) > panel_hi, \
        "the base stands to the right of the panel"
    assert float(np.asarray(acrylic[0].pts)[:, 0].min()) > \
        max(float(np.asarray(p.pts)[:, 0].max()) for p in (square, ring)), "and to the right " \
        "of the selection"
    win.sheet_view.set_selection(made)
    assert win.sheet_view.selected_paths() == made, "the new paths are selected"
    win.doc.undo()
    assert win.doc.sheet.paths == before, "undo puts the worksheet back as it was"


def test_the_original_shapes_stay_as_they_are(win, monkeypatch):
    accept_dialog(monkeypatch)
    square = shape(win, [[0.0, 0.0], [50.0, 0.0], [50.0, 20.0], [0.0, 20.0]])
    win.edge_lit_dialog()
    assert square in win.doc.sheet.paths and square.layer == win.doc.sheet.default_layer("cut")
    assert np.allclose(square.pts, [[0.0, 0.0], [50.0, 0.0], [50.0, 20.0], [0.0, 20.0]])


def test_the_layers_are_reused_on_a_second_sign(win, monkeypatch):
    accept_dialog(monkeypatch)
    shape(win, [[0.0, 0.0], [50.0, 0.0], [50.0, 20.0], [0.0, 20.0]])
    win.edge_lit_dialog()
    win.sheet_view.clear_selection()
    shape(win, [[0.0, 40.0], [30.0, 40.0], [30.0, 60.0], [0.0, 60.0]])
    win.edge_lit_dialog()
    assert len([n for n in win.doc.sheet.layers if n == "Acrylic"]) == 1
    assert len([p for p in win.doc.sheet.paths if p.layer == "Acrylic"]) == 2


def test_the_dialog_starts_at_the_last_values_and_remembers_the_new_ones(win, monkeypatch):
    shape(win, [[0.0, 0.0], [50.0, 0.0], [50.0, 20.0], [0.0, 20.0]])
    seen = {}

    def fill(dlg):
        seen["start"] = (round(dlg.margin.value(), 2), str(dlg.shape.currentData()),
                         round(dlg.radius.value(), 2), bool(dlg.mirror.isChecked()),
                         round(dlg.acrylic.value(), 2), round(dlg.base_sheet.value(), 2),
                         round(dlg.led_w.value(), 2), round(dlg.led_h.value(), 2),
                         round(dlg.cable.value(), 2))
        dlg.margin.setValue(12.0)
        dlg.shape.setCurrentIndex(dlg.shape.findData("contour"))
        dlg.radius.setValue(0.0)
        dlg.mirror.setChecked(False)
        dlg.acrylic.setValue(5.0)
        dlg.base_sheet.setValue(6.0)
        dlg.led_w.setValue(8.0)
        dlg.led_h.setValue(5.0)
        dlg.cable.setValue(4.0)
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.edge_lit_dialog()
    assert seen["start"] == (8.0, "rect", 4.0, True, 3.0, 3.0, 10.0, 3.0, 5.0)
    s = win.settings
    assert (s.edgelit_margin, s.edgelit_shape, s.edgelit_radius) == (12.0, "contour", 0.0)
    assert s.edgelit_mirror is False
    assert (s.edgelit_acrylic, s.edgelit_sheet) == (5.0, 6.0)
    assert (s.edgelit_led_w, s.edgelit_led_h, s.edgelit_cable) == (8.0, 5.0, 4.0)
    # and the next dialog starts where this one left off
    again = {}

    def read(dlg):
        again["margin"] = round(dlg.margin.value(), 2)
        again["mirror"] = bool(dlg.mirror.isChecked())
        return QDialog.Rejected

    monkeypatch.setattr(app_module.QDialog, "exec", read)
    win.edge_lit_dialog()
    assert again == {"margin": 12.0, "mirror": False}


def test_the_dialog_says_what_the_sign_comes_out_at(win):
    shape(win, [[0.0, 0.0], [50.0, 0.0], [50.0, 20.0], [0.0, 20.0]])
    dlg = EdgeLitDialog(win, win.sheet_view.selected_paths())
    assert dlg.info.text() == "Panel 66 x 36 mm, base 66 x 22 x 12 mm"
    assert dlg.ok.isEnabled()
    dlg.acrylic.setValue(10.0)                        # a slot of 10.2 mm in a 10 mm strip
    assert not dlg.ok.isEnabled(), "a sign that cannot be made has no OK"
    assert dlg.info.styleSheet(), "and says so in the colour of an error"


def test_the_dialog_has_no_ok_without_a_selection(win):
    dlg = EdgeLitDialog(win, [])
    assert not dlg.ok.isEnabled()
    assert dlg.info.text() == "There is no closed shape to make a sign of."


def test_nothing_selected_is_no_undo_step(win, monkeypatch):
    def no_dialog(dlg):
        raise AssertionError("nothing selected: the dialog should not open")

    monkeypatch.setattr(app_module.QDialog, "exec", no_dialog)
    win.set_mode("2d")
    win.sheet_view.clear_selection()
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    assert win.edge_lit_dialog() is None
    assert len(win.doc.undo_stack) == steps
    assert win.doc.sheet.paths == before
    assert win.hint.text() == "Select the closed shapes to make a sign of first."


def test_the_command_is_out_of_reach_without_closed_shapes(win):
    win.set_mode("2d")
    win.sheet_view.clear_selection()
    assert not win.a_edge_lit.isEnabled()
    shape(win, [[0.0, 0.0], [40.0, 0.0], [40.0, 20.0], [0.0, 20.0]])
    assert win.a_edge_lit.isEnabled()
    line = win.doc.sheet.add_path([[0.0, 50.0], [20.0, 50.0]], closed=False)
    win.sheet_view.set_selection([line])
    assert not win.a_edge_lit.isEnabled()