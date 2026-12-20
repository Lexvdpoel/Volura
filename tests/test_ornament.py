"""Christmas ornaments: flat ornaments for the tree, cut from plywood or acrylic.

`volura.ornament` draws one ornament as data - the outline, the hole for the ribbon,
the optional pattern of cut-outs and the name engraved inside - and lays a sheet of
them out in a grid like the tags of `name_list`. The command puts the cutting on the
cut layer and the names on the engrave layer, in one undo step.

These tests (Qt offscreen) measure the six shapes, the rounded points of the star, the
snowflake, the hanging hole, the cut-outs, the name, the sheet and the refusals, and
the place in the interface (the Laser and Mill menu next to Names from a List, the
dialog that remembers its settings, the layers in one undo step). The names are tested
with a fake `letters` callable that returns rectangles: CI runs on Linux with other
fonts, so no test compares glyph points; one test with the real font only checks that
loops come back.

Run with:  python -m pytest tests/test_ornament.py
"""
import datetime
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
from PySide6.QtWidgets import (QApplication, QDialog, QDialogButtonBox, QMenu)  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import cam, fonts, ornament  # noqa: E402
from volura.sheet_dialogs import OrnamentDialog  # noqa: E402
from volura.vector2d import _point_in_poly, polygon_area  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

SIZE = 80.0


def fake_letters(text, height):
    """Rectangles as letters, one per character: the tests never compare glyph points."""
    text = str(text)
    w = 0.6 * float(height)
    gap = 0.15 * float(height)
    total = len(text) * w + max(0, len(text) - 1) * gap
    out = []
    for i in range(len(text)):
        x0 = -0.5 * total + i * (w + gap)
        out.append(np.array([[x0, -0.5 * height], [x0 + w, -0.5 * height],
                             [x0 + w, 0.5 * height], [x0, 0.5 * height]], dtype=float))
    return out


def need_fonts():
    if not fonts.has_fonts():
        pytest.skip("this system has no fonts, so there are no letters to test")


def ink(widget):
    """How many pixels of a widget are not white: what its paintEvent drew."""
    img = widget.grab().toImage().convertToFormat(QImage.Format_ARGB32)
    a = np.frombuffer(img.bits(), dtype=np.uint8).reshape(img.height(), img.width(), 4)
    return int(np.count_nonzero(a[:, :, :3].min(axis=2) < 200))


def chord_width(loop, q, direction):
    """The width of the closed `loop` across the point `q`, along `direction`."""
    p = np.asarray(loop, dtype=float)
    b = np.roll(p, -1, axis=0)
    n = np.asarray(direction, dtype=float)
    hits = []
    for j in range(len(p)):
        a, e = p[j], b[j]
        rr = e - a
        den = n[0] * (-rr[1]) - (-rr[0]) * n[1]
        if abs(den) < 1e-12:
            continue
        s = (n[0] * (a[1] - q[1]) - (a[0] - q[0]) * n[1]) / den
        if not -1e-9 <= s <= 1 + 1e-9:
            continue
        t = ((a[0] - q[0]) * (-rr[1]) - (-rr[0]) * (a[1] - q[1])) / den
        hits.append(t)
    near = sorted(t for t in hits if abs(t) < 5.0)
    return near[-1] - near[0] if len(near) >= 2 else 0.0


@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()            # handle the deferred initial view now
    w.resize(900, 600)
    w.settings.ornament_kind = "star"
    w.settings.ornament_size = SIZE
    w.settings.ornament_names = ""
    w.settings.ornament_hole = 4.0
    w.settings.ornament_style = "none"
    w.settings.ornament_family = ""
    w.settings.ornament_bold = False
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

@pytest.mark.parametrize("kind", ornament.KINDS)
def test_every_kind_is_one_clean_counter_clockwise_loop(kind):
    loop = ornament.shape(kind, SIZE)
    area = polygon_area(loop)
    assert area > 0, "the loop runs counter-clockwise"
    lo, hi = loop.min(axis=0), loop.max(axis=0)
    assert (hi[1] - lo[1]) == pytest.approx(SIZE, rel=0.005), "the height is the size"
    assert np.allclose((lo + hi) / 2.0, 0.0, atol=0.01), "centred on the origin"
    # a self-intersecting loop fills less than the shoelace area says
    cs = mf.CrossSection([np.ascontiguousarray(loop)], mf.FillRule.NonZero)
    assert abs(cs.area() - area) <= 0.001 * abs(area), "no self-intersections"


def test_the_bell_is_a_bell_and_not_only_its_clapper():
    """The profile of the bell ran clockwise and the union dropped it: only the clapper
    ball was left, a circle."""
    loop = ornament.shape("bell", 80.0)
    w = float(loop[:, 0].max() - loop[:, 0].min())
    assert w > 0.6 * 80.0, "the bell is no wider than a ball"
    top = loop[loop[:, 1] > 30.0]
    assert float(top[:, 0].max() - top[:, 0].min()) < 0.4 * w, "the bell is narrow at the top"


def test_a_name_on_a_snowflake_that_does_not_fit_speaks_of_the_ornament():
    need_fonts()
    with pytest.raises(ValueError, match="ornament"):
        ornament.ornament("snowflake", 80.0, name="Noor")


def test_the_star_points_are_round():
    loop = ornament.shape("star", SIZE)
    r = np.hypot(loop[:, 0], loop[:, 1])
    n = len(loop)
    tips = [i for i in range(n)
            if r[i] >= r[i - 1] and r[i] >= r[(i + 1) % n] and r[i] > 0.8 * r.max()]
    assert len(tips) == 5, "five points"
    for i in tips:
        tip = loop[i]
        d = tip / float(np.hypot(*tip))
        q = tip - 1.0 * d                      # 1 mm in, along the line to the centre
        width = chord_width(loop, q, np.array([-d[1], d[0]]))
        assert width >= 0.8, "a point thinner than the laser can hold"


def test_the_snowflake_is_one_piece_with_six_fold_symmetry():
    loop = ornament.shape("snowflake", SIZE)
    cs = mf.CrossSection([np.ascontiguousarray(loop)], mf.FillRule.NonZero)
    assert len([q for q in cs.to_polygons() if len(q) >= 3]) == 1, "one piece"
    a = math.radians(60.0)
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    worst = max(cam._edge_distance(loop, p) for p in loop @ rot.T)
    assert worst <= 0.05, "six-fold symmetry"


# ------------------------------------------------------------------ the hole

@pytest.mark.parametrize("kind", ornament.KINDS)
def test_the_hanging_hole_keeps_its_margin(kind):
    loop = ornament.shape(kind, SIZE)
    hole = ornament.hanging_hole(loop, 4.0, 3.0)
    region = ornament._shrunk(loop, 3.0)
    assert region is not None
    assert all(_point_in_poly(region, q) for q in hole), "margin of material all round"
    top = loop[int(np.argmax(loop[:, 1]))]
    assert abs(0.5 * (hole[:, 0].min() + hole[:, 0].max()) - top[0]) < 1e-9, \
        "centred on the x of the topmost point"
    assert hole[:, 1].max() < loop[:, 1].max(), "at the top, but below the edge"


def test_a_small_star_with_a_big_hole_is_placed_or_refused():
    loop = ornament.shape("star", 30.0)
    try:
        hole = ornament.hanging_hole(loop, 10.0)
    except ValueError:
        return
    region = ornament._shrunk(loop, 3.0)
    assert all(_point_in_poly(region, q) for q in hole), "placed, but with its margin"


# ------------------------------------------------------------------ the cut-outs

@pytest.mark.parametrize("kind,style", [("bauble", "dots"), ("bauble", "stars"),
                                        ("heart", "dots"), ("heart", "stars"),
                                        ("star", "stars"), ("bell", "dots")])
def test_the_cutouts_stay_clear_of_the_outline_the_hole_and_the_name(kind, style):
    made = ornament.ornament(kind, SIZE, name="Ann", style=style, letters=fake_letters)
    loop, hole = made["cut"][0], made["cut"][1]
    cutouts = made["cut"][2:]
    assert cutouts, f"the style {style} gave no cut-outs"
    region = ornament._shrunk(loop, 3.0)
    ink_pts = np.concatenate(made["engrave"])
    name_box = (float(ink_pts[:, 0].min()), float(ink_pts[:, 1].min()),
                float(ink_pts[:, 0].max()), float(ink_pts[:, 1].max()))
    for c in cutouts:
        assert all(_point_in_poly(region, q) for q in c), "3 mm inside the outline"
        assert ornament._gap(c, hole) >= 3.0 - 1e-9, "clear of the hole"
        assert ornament._box_gap(c, name_box) >= 3.0 - 1e-9, "clear of the name"
    for i, a in enumerate(cutouts):
        for b in cutouts[i + 1:]:
            assert ornament._gap(a, b) >= 3.0 - 1e-9, "3 mm from each other"


def test_the_snowflake_cutout_is_only_on_a_bauble_without_a_name():
    made = ornament.ornament("bauble", SIZE, style="snowflake")
    assert len(made["cut"]) == 3, "outline, hole and the snowflake"
    made = ornament.ornament("bauble", SIZE, name="Ann", style="snowflake",
                             letters=fake_letters)
    assert len(made["cut"]) == 2, "a name in the middle leaves no room for one"
    made = ornament.ornament("star", SIZE, style="snowflake")
    assert len(made["cut"]) == 2, "the snowflake cut-out is for the bauble only"


def test_no_cutouts_without_a_style():
    assert ornament.pattern("star", ornament.shape("star", SIZE), "none") == []
    with pytest.raises(ValueError, match="none, dots, stars"):
        ornament.pattern("star", ornament.shape("star", SIZE), "hearts")
    # the ring of dots shrinks to the star's waist: dots, and every one of them inside
    a = ornament.ornament("star", SIZE, style="dots")
    b = ornament.ornament("star", SIZE)
    assert len(b["cut"]) == 2, "outline and hole only"
    assert len(a["cut"]) >= 2 + 4, "the dots shrink into the star"
    room = ornament._shrunk(a["cut"][0], ornament.PATTERN_ROOM)
    for dot in a["cut"][2:]:
        assert all(ornament._point_in_poly(room, q) for q in dot)


# ------------------------------------------------------------------ the name

@pytest.mark.parametrize("kind", ornament.KINDS)
def test_the_name_sits_under_the_hole_inside_the_shrunk_outline(kind):
    made = ornament.ornament(kind, SIZE, name="Ann", letters=fake_letters)
    loop, hole = made["cut"][0], made["cut"][1]
    region = ornament._shrunk(loop, 6.0)
    assert made["engrave"], "the name is there"
    for L in made["engrave"]:
        assert all(_point_in_poly(region, q) for q in L), "inside the outline shrunk by 6"
    ink_pts = np.concatenate(made["engrave"])
    assert float(ink_pts[:, 1].max()) < float(hole[:, 1].min()), "below the hole"
    assert abs(0.5 * (ink_pts[:, 0].min() + ink_pts[:, 0].max())) < 0.5, "centred on x"


def test_a_name_too_long_for_a_small_heart_is_refused():
    with pytest.raises(ValueError, match="Christina"):
        ornament.ornament("heart", 30.0, name="Christina", letters=fake_letters)


def test_the_real_font_gives_loops():
    need_fonts()
    made = ornament.ornament("star", SIZE, name="Ann")
    assert made["engrave"], "the letters came back"
    assert all(len(L) >= 3 for L in made["engrave"])


# ------------------------------------------------------------------ the sheet

def test_the_sheet_lays_five_ornaments_out():
    made = ornament.sheet("star", ["A", "B", "", "D", "E"], SIZE, area=(300.0, 200.0),
                          letters=fake_letters)
    assert len(made) == 5, "one per name, a blank name a blank ornament"
    assert made[2]["engrave"] == [], "the blank name engraves nothing"
    boxes = []
    for one in made:
        pts = np.vstack(one["cut"])
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        assert lo[0] >= -1e-9 and lo[1] >= -1e-9, "on the sheet"
        assert hi[0] <= 300.0 + 1e-9 and hi[1] <= 200.0 + 1e-9, "and within the area"
        boxes.append((lo, hi))
    for i, (a0, a1) in enumerate(boxes):
        for b0, b1 in boxes[i + 1:]:
            near = (min(a1[0], b1[0]) - max(a0[0], b0[0]) > -4.0 + 1e-9 and
                    min(a1[1], b1[1]) - max(a0[1], b0[1]) > -4.0 + 1e-9)
            assert not near, "two ornaments overlap or stand closer than the gap"


def test_the_year_placeholder():
    assert OrnamentDialog.names_of("{year} and {year}", year=2026) == ["2026 and 2026"]
    assert OrnamentDialog.names_of("{year}") == [str(datetime.date.today().year)]
    assert OrnamentDialog.names_of("") == [""]
    assert OrnamentDialog.names_of("  \n Ann \n") == ["Ann"]


# ------------------------------------------------------------------ what is refused

def test_an_unknown_kind_a_small_size_or_a_big_hole_is_refused():
    with pytest.raises(ValueError, match="star"):
        ornament.shape("cube", SIZE)
    with pytest.raises(ValueError, match="30"):
        ornament.shape("star", 20.0)
    with pytest.raises(ValueError, match="400"):
        ornament.shape("star", 500.0)
    with pytest.raises(ValueError, match="2"):
        ornament.ornament("star", SIZE, hole_d=1.0)
    with pytest.raises(ValueError, match="10"):
        ornament.ornament("star", SIZE, hole_d=12.0)
    ornament.shape("star", 30.0)                  # the bounds themselves are fine
    ornament.shape("heart", 400.0)
    ornament.ornament("star", SIZE, hole_d=2.0)
    ornament.ornament("star", SIZE, hole_d=10.0)


# ------------------------------------------------------------------ in the window

def test_the_ornament_follows_the_name_list_in_the_laser_menu(win):
    labels = menu_labels(win, "Laser and Mill")
    assert labels.index("Christmas Ornament") == labels.index("Picture Frame") + 1


def accept_with(names):
    """Patch `exec` so the dialog is filled with `names` and accepted."""
    def fill(dlg):
        dlg.names.setPlainText(names)
        return QDialog.Accepted
    return fill


def test_the_command_puts_the_ornaments_on_the_layers_in_one_undo_step(win, monkeypatch):
    need_fonts()
    monkeypatch.setattr(app_module.QDialog, "exec", accept_with("Ann\nBob"))
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    added = win.ornament_dialog()
    cut = win.doc.sheet.default_layer("cut")
    engrave = win.doc.sheet.default_layer("engrave")
    assert added and len(win.doc.undo_stack) == steps + 1
    assert len(win.doc.sheet.paths) == len(before) + len(added)
    assert sum(1 for p in added if p.layer == cut) == 4, "two outlines and two holes"
    text = [p for p in added if p.layer == engrave]
    assert text, "the names are not on the engrave layer"
    assert all(p.closed and p.filled for p in added)
    assert all(p in win.sheet_view.selected_paths() for p in added)
    assert "2 Christmas ornaments" in win.hint.text()
    win.doc.undo()
    assert win.doc.sheet.paths == before, "the ornaments are not one undo step"


def test_an_empty_list_makes_one_blank_ornament(win, monkeypatch):
    monkeypatch.setattr(app_module.QDialog, "exec",
                        lambda dlg: QDialog.Accepted)
    added = win.ornament_dialog()
    cut = win.doc.sheet.default_layer("cut")
    engrave = win.doc.sheet.default_layer("engrave")
    assert sum(1 for p in added if p.layer == cut) == 2, "one outline and one hole"
    assert not [p for p in added if p.layer == engrave], "nothing is engraved"


def test_the_dialog_counts_the_ornaments_and_their_size(win):
    dlg = OrnamentDialog(win)
    dlg.kind.setCurrentIndex(ornament.KINDS.index("star"))
    dlg.size.setValue(80.0)
    assert dlg.info.text().startswith("1 ornament of ")
    one = dlg.info.text().split(" of ", 1)[1]
    assert dlg.bb.button(QDialogButtonBox.Ok).isEnabled()
    dlg.names.setPlainText("Ann\nBob\nCy")
    assert dlg.info.text().startswith("3 ornaments of ")
    # the size is that of one ornament, not of the whole sheet of three
    assert dlg.info.text().split(" of ", 1)[1] == one


def test_a_name_that_does_not_fit_is_a_clear_text(win):
    need_fonts()
    dlg = OrnamentDialog(win)
    dlg.kind.setCurrentIndex(ornament.KINDS.index("heart"))
    dlg.size.setValue(30.0)
    dlg.names.setPlainText("Christina Christina Christina")
    assert "Christina" in dlg.info.text()
    assert not dlg.bb.button(QDialogButtonBox.Ok).isEnabled()
    dlg.close()


def test_the_snowflake_cutout_is_only_offered_on_the_bauble(win):
    dlg = OrnamentDialog(win)
    assert not dlg.style.model().item(3).isEnabled(), "a star gets no snowflake"
    dlg.kind.setCurrentIndex(ornament.KINDS.index("bauble"))
    assert dlg.style.model().item(3).isEnabled()
    dlg.close()


def test_the_dialog_starts_at_the_last_values_and_remembers_the_new_ones(win, monkeypatch):
    need_fonts()
    seen = []

    def fill(dlg):
        seen.append((dlg.size.value(), dlg.hole.value(), dlg.kind.currentData(),
                     dlg.style.currentData(), dlg.names.toPlainText()))
        if len(seen) == 1:
            dlg.names.setPlainText("{year}\nAnn")
            dlg.size.setValue(120.0)
            dlg.hole.setValue(6.0)
            dlg.kind.setCurrentIndex(ornament.KINDS.index("bauble"))
            dlg.style.setCurrentIndex(3)          # the snowflake, on the bauble
            return QDialog.Accepted
        return QDialog.Rejected

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.ornament_dialog()
    assert seen[0] == (pytest.approx(SIZE), pytest.approx(4.0), "star", "none", "")
    assert (win.settings.ornament_size, win.settings.ornament_kind,
            win.settings.ornament_style) == (120.0, "bauble", "snowflake")
    assert win.settings.ornament_hole == pytest.approx(6.0)
    s = app_module.Settings()
    assert (s.ornament_size, s.ornament_kind, s.ornament_style, s.ornament_hole) == \
        (120.0, "bauble", "snowflake", pytest.approx(6.0))
    win.ornament_dialog()
    assert seen[1] == (pytest.approx(120.0), pytest.approx(6.0), "bauble", "snowflake",
                       "{year}\nAnn"), "the next dialog starts where the last one left off"


def test_the_preview_draws_the_ornament(win):
    need_fonts()
    dlg = OrnamentDialog(win)
    dlg.names.setPlainText("Ann")
    QCoreApplication.processEvents()
    assert ink(dlg.preview) > 100, "the preview drew nothing"
    dlg.close()