"""Names from a list: one tag per name, for place cards, name tags and drawer labels.

`volura.name_list` turns a pasted list of names - one per line - into worksheet geometry:
the same outline for every tag (a rounded rectangle, an ellipse or the caller's own loop),
the name fitted inside it as letter loops to engrave, an optional keyring hole beside the
name, and the tags laid out in a grid over the sheet, the next sheet one sheet width plus
the sheet spacing further on. The command puts the outlines and the holes on the cut layer
and the names on the engrave layer, in one undo step.

Run with:  python -m pytest tests/test_name_list.py
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QDialogButtonBox, QMenu  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import name_list  # noqa: E402
from volura.sheet_dialogs import NameListDialog  # noqa: E402
from volura.vector2d import SHEET_SPACING, VPath, _point_in_poly  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

TRI = np.array([[0.0, 40.0], [-30.0, -20.0], [30.0, -20.0]], dtype=float)


@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()            # handle the deferred initial view now
    w.resize(900, 600)
    w.settings.name_list_names = ""
    w.settings.name_list_kind = "rounded"
    w.settings.name_list_w, w.settings.name_list_h = 60.0, 20.0
    w.settings.name_list_radius, w.settings.name_list_margin = 3.0, 3.0
    w.settings.name_list_hole = 0.0
    w.settings.name_list_family = ""
    w.settings.name_list_bold = False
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


def bbox(loops):
    """The bounding box of a list of loops: (low, high)."""
    pts = np.concatenate([np.asarray(L, dtype=float) for L in loops])
    return pts.min(axis=0), pts.max(axis=0)


def box_probes(loops):
    """The corners and the edge midpoints of the bounding box of `loops`."""
    lo, hi = bbox(loops)
    return [np.array([x, y], dtype=float)
            for x in (lo[0], 0.5 * (lo[0] + hi[0]), hi[0])
            for y in (lo[1], 0.5 * (lo[1] + hi[1]), hi[1])]


def inside(region, loops):
    """Does the text bounding box lie inside the polygon `region`?"""
    return all(_point_in_poly(region, q) for q in box_probes(loops))


def edge_gap(loop, pts):
    """The smallest distance from the points to the segments of the closed `loop`."""
    p = np.asarray(loop, dtype=float)
    a, b = p, np.roll(p, -1, axis=0)
    ab = b - a
    t = np.clip(np.sum((np.asarray(pts)[:, None, :] - a[None]) * ab[None], axis=2)
                / np.sum(ab * ab, axis=1)[None], 0.0, 1.0)
    proj = a[None] + t[..., None] * ab[None]
    return float(np.sqrt(np.min(np.sum((np.asarray(pts)[:, None, :] - proj) ** 2, axis=2))))


# ------------------------------------------------------------------ the list

def test_parse_names_skips_blanks_and_comments_and_keeps_duplicates():
    assert name_list.parse_names("  Ann \n\n# a comment\nBob\nAnn\t") == ["Ann", "Bob", "Ann"]
    assert name_list.parse_names("") == []
    assert name_list.parse_names(None) == []
    assert name_list.parse_names("# only a comment") == []


def test_parse_names_stops_at_five_hundred():
    assert len(name_list.parse_names("\n".join(f"N{i}" for i in range(500)))) == 500
    with pytest.raises(ValueError, match="500"):
        name_list.parse_names("\n".join(f"N{i}" for i in range(501)))


# ------------------------------------------------------------------ the outline

def test_the_outlines_are_centred_and_the_radius_is_clamped():
    loop = name_list.outline("rounded", 60.0, 20.0, 3.0)
    lo, hi = bbox([loop])
    assert np.allclose(lo, [-30.0, -10.0]) and np.allclose(hi, [30.0, 10.0])
    wide = name_list.outline("rounded", 60.0, 20.0, 50.0)      # radius over half the side
    lo, hi = bbox([wide])
    assert np.allclose(lo, [-30.0, -10.0]) and np.allclose(hi, [30.0, 10.0])
    ell = name_list.outline("ellipse", 60.0, 20.0)
    lo, hi = bbox([ell])
    assert np.allclose(lo, [-30.0, -10.0], atol=0.1) and np.allclose(hi, [30.0, 10.0], atol=0.1)
    with pytest.raises(ValueError, match="greater than zero"):
        name_list.outline("rounded", 0.0, 20.0)
    with pytest.raises(ValueError, match="Unknown"):
        name_list.outline("spiral", 60.0, 20.0)


# ------------------------------------------------------------------ fitting the name

@pytest.mark.parametrize("kind", ("rounded", "ellipse"))
def test_the_name_lies_inside_the_outline_shrunk_by_the_margin(kind):
    loop = name_list.outline(kind, 60.0, 20.0)
    loops = name_list.fit_name("Ann", loop, margin=3.0)
    assert loops
    assert inside(name_list._shrunk(loop, 3.0), loops)


def test_the_name_lies_inside_a_custom_shape_too():
    loops = name_list.fit_name("Ann", TRI, margin=3.0)
    assert loops
    assert inside(name_list._shrunk(TRI, 3.0), loops)


def test_a_long_name_gets_a_smaller_height_than_a_short_one():
    loop = name_list.outline("rounded", 60.0, 20.0)
    short = bbox(name_list.fit_name("Bo", loop))
    long = bbox(name_list.fit_name("Bartholomeus", loop))
    h_short = short[1][1] - short[0][1]
    h_long = long[1][1] - long[0][1]
    assert 0.0 < h_long < h_short


def test_the_name_never_grows_past_max_height():
    loop = name_list.outline("rounded", 200.0, 100.0)
    small = bbox(name_list.fit_name("HOME", loop, max_height=8.0))
    big = bbox(name_list.fit_name("HOME", loop, max_height=40.0))
    h_small = small[1][1] - small[0][1]
    h_big = big[1][1] - big[0][1]
    assert h_small == pytest.approx(8.0, rel=0.05)     # the round letters overshoot a little
    assert h_big > h_small


def test_a_name_too_long_for_the_tag_is_refused():
    loop = name_list.outline("rounded", 10.0, 10.0)
    with pytest.raises(ValueError, match="Christina"):
        name_list.fit_name("Christina", loop)


def test_a_tag_too_small_for_its_margin_is_refused():
    loop = name_list.outline("rounded", 4.0, 4.0)
    with pytest.raises(ValueError, match="Ann"):
        name_list.fit_name("Ann", loop, margin=3.0)


# ------------------------------------------------------------------ the hole

def test_the_hole_lies_inside_with_material_and_clear_of_the_name():
    loop = name_list.outline("rounded", 60.0, 20.0)
    h = name_list.hole(loop, 5.0)
    assert h is not None
    assert all(_point_in_poly(loop, q) for q in h), "the hole is not inside the outline"
    assert edge_gap(loop, h) >= 1.0, "too little material between the hole and the edge"
    assert name_list.hole(loop, 0.0) is None
    assert name_list.hole(name_list.outline("rounded", 6.0, 6.0), 5.0) is None


def test_the_name_stays_clear_of_the_hole():
    made = name_list.name_tags("Ann", "rounded", 60.0, 20.0, 3.0, 3.0, 5.0)
    assert len(made["holes"]) == 1
    assert len(made["outlines"]) == 1
    hole_right = float(made["holes"][0][:, 0].max())
    lo, _hi = bbox(made["text"])
    assert lo[0] >= hole_right - 1e-9, "the text overlaps the hole"
    assert inside(made["outlines"][0], made["text"])


def test_a_tag_with_no_room_beside_the_hole_is_refused():
    with pytest.raises(ValueError, match="hole"):
        name_list.name_tags("Ann", "rounded", 10.0, 10.0, 3.0, 3.0, 5.0)


# ------------------------------------------------------------------ the grid

def test_tags_do_not_overlap_and_stay_on_the_sheet():
    loop = name_list.outline("rounded", 60.0, 20.0)
    spots = name_list.tag_layout([f"N{i}" for i in range(30)], loop, 3.0, (300.0, 200.0))
    assert len(spots) == 30
    boxes = [(dx - 30.0, dy - 10.0, dx + 30.0, dy + 10.0) for _n, dx, dy in spots]
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        assert x0 >= -1e-9 and y0 >= -1e-9 and x1 <= 300.0 + 1e-9 and y1 <= 200.0 + 1e-9
        for a0, b0, a1, b1 in boxes[i + 1:]:
            near = (min(x1, a1) - max(x0, a0) > -3.0 + 1e-9 and
                    min(y1, b1) - max(y0, b0) > -3.0 + 1e-9)
            assert not near, "two tags overlap or stand closer than the gap"


def test_the_grid_of_a_300_by_200_sheet_is_four_by_eight():
    loop = name_list.outline("rounded", 60.0, 20.0)
    spots = name_list.tag_layout([f"N{i}" for i in range(30)], loop, 3.0, (300.0, 200.0))
    assert len({round(dx, 6) for _n, dx, _dy in spots}) == 4     # (300+3)//63 columns
    assert len({round(dy, 6) for _n, _dx, dy in spots}) == 8     # (200+3)//23 rows


def test_thirty_tags_fit_on_one_sheet_and_forty_need_two():
    loop = name_list.outline("rounded", 60.0, 20.0)
    made = name_list.name_tags("\n".join(f"N{i}" for i in range(30)), "rounded", 60.0, 20.0,
                               area=(300.0, 200.0))
    assert made["sheets"] == 1 and len(made["outlines"]) == 30
    made = name_list.name_tags("\n".join(f"N{i}" for i in range(40)), "rounded", 60.0, 20.0,
                               area=(300.0, 200.0))
    assert made["sheets"] == 2 and len(made["outlines"]) == 40
    spots = name_list.tag_layout([f"N{i}" for i in range(40)], loop, 3.0, (300.0, 200.0))
    second = [dx for _n, dx, _dy in spots if dx >= 300.0 + SHEET_SPACING - 1e-9]
    assert len(second) == 8, "the second sheet carries the other eight tags"
    assert min(second) >= 300.0 + SHEET_SPACING - 1e-9


def test_an_empty_list_makes_no_tags():
    made = name_list.name_tags("")
    assert made["names"] == [] and made["sheets"] == 0
    assert made["outlines"] == [] and made["text"] == [] and made["holes"] == []


def test_a_custom_loop_stands_in_for_the_outline():
    made = name_list.name_tags("Ann", custom=TRI, margin=3.0)
    lo, hi = bbox(made["outlines"])
    tri_lo, tri_hi = bbox([TRI])
    assert np.allclose(hi - lo, tri_hi - tri_lo)
    with pytest.raises(ValueError, match="closed shape"):
        name_list.name_tags("Ann", custom=np.array([[0.0, 0.0], [1.0, 1.0]]))


# ------------------------------------------------------------------ in the window

def test_names_from_a_list_follows_the_slice_command_in_the_laser_menu(win):
    labels = menu_labels(win, "Laser and Mill")
    assert labels.index("Names from a List") == labels.index("Slice Model into Layers") + 1


def accept_with(names, kind=None, **kw):
    """Patch `exec` so the dialog is filled with `names` and accepted; `kw` sets its fields."""
    def fill(dlg):
        dlg.names.setPlainText(names)
        if kind is not None:
            dlg.kind.setCurrentIndex({"rounded": 0, "ellipse": 1, "shape": 2}[kind])
        for key, value in kw.items():
            getattr(dlg, key).setValue(value)
        return QDialog.Accepted
    return fill


def test_the_command_puts_the_tags_on_the_layers_in_one_undo_step(win, monkeypatch):
    monkeypatch.setattr(app_module.QDialog, "exec", accept_with("Ann\nBob\nCy"))
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    added = win.name_list_dialog()
    cut = win.doc.sheet.default_layer("cut")
    engrave = win.doc.sheet.default_layer("engrave")
    assert added and len(win.doc.undo_stack) == steps + 1
    assert len(win.doc.sheet.paths) == len(before) + len(added)
    assert sum(1 for p in added if p.layer == cut) == 3, "one outline per name on the cut layer"
    text = [p for p in added if p.layer == engrave]
    assert text, "the names are not on the engrave layer"
    assert all(p.closed and p.filled for p in added)
    assert all(p in win.sheet_view.selected_paths() for p in added)
    assert "3 name tags" in win.hint.text()
    win.doc.undo()
    assert win.doc.sheet.paths == before, "the tags are not one undo step"


def test_the_command_takes_the_free_place_next_to_the_drawing(win, monkeypatch):
    sheet = win.doc.sheet
    sheet.add_path([[0.0, 0.0], [40.0, 0.0], [40.0, 30.0], [0.0, 30.0]], closed=True,
                   layer=sheet.default_layer("cut"))
    monkeypatch.setattr(app_module.QDialog, "exec", accept_with("Ann"))
    added = win.name_list_dialog()
    pts = np.vstack([np.asarray(p.pts, dtype=float) for p in added])
    assert float(pts[:, 0].min()) == pytest.approx(40.0 + sheet.sheet_gap)


def test_the_command_lays_the_tags_out_over_the_sheet(win, monkeypatch):
    sheet = win.doc.sheet
    sheet.sheet_w, sheet.sheet_h = 300.0, 200.0
    monkeypatch.setattr(app_module.QDialog, "exec",
                        accept_with("\n".join(f"N{i}" for i in range(40))))
    added = win.name_list_dialog()
    cut = win.doc.sheet.default_layer("cut")
    assert sum(1 for p in added if p.layer == cut) == 40, "the outlines are all there"
    pts = np.vstack([np.asarray(p.pts, dtype=float) for p in added])
    assert float(pts[:, 0].min()) == pytest.approx(0.0)
    assert float(pts[:, 0].max()) >= 300.0 + SHEET_SPACING, "the second sheet is further on"
    assert "2 sheets" in win.hint.text()


def test_a_name_that_does_not_fit_is_a_clear_text(win, monkeypatch):
    monkeypatch.setattr(app_module.QDialog, "exec", accept_with("Christina"))
    win.settings.name_list_w, win.settings.name_list_h = 10.0, 10.0
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    assert win.name_list_dialog() is None
    assert len(win.doc.undo_stack) == steps
    assert win.doc.sheet.paths == before
    assert "Christina" in win.hint.text()


def test_the_selected_shape_is_offered_only_with_one_closed_shape(win):
    plain = NameListDialog(win)
    assert not plain.kind.model().item(2).isEnabled()
    one = NameListDialog(win, [VPath(TRI, True, "Cut")])
    assert one.kind.model().item(2).isEnabled()


def test_the_selected_shape_becomes_the_outline_of_every_tag(win, monkeypatch):
    sheet = win.doc.sheet
    layer = sheet.default_layer("cut")
    path = sheet.add_path(TRI, closed=True, layer=layer)
    win.set_mode("2d")
    win.sheet_view.add_to_selection([path])
    monkeypatch.setattr(app_module.QDialog, "exec", accept_with("Ann\nBob", kind="shape"))
    before = list(sheet.paths)
    added = win.name_list_dialog()
    assert added
    outlines = [p for p in added if p.layer == layer and p is not path
                and len(p.pts) == len(TRI)]
    assert len(outlines) == 2, "every tag takes the outline of the selected shape"
    tri_size = TRI.max(axis=0) - TRI.min(axis=0)
    for p in outlines:
        pts = np.asarray(p.pts, dtype=float)
        assert np.allclose(pts.max(axis=0) - pts.min(axis=0), tri_size)
    assert path in sheet.paths, "the selected shape itself stays"


def test_the_dialog_counts_the_tags_and_sheets(win):
    win.doc.sheet.sheet_w, win.doc.sheet.sheet_h = 300.0, 200.0
    dlg = NameListDialog(win)
    assert dlg.info.text() == "0 tags on 0 sheets"
    assert not dlg.bb.button(QDialogButtonBox.Ok).isEnabled()
    dlg.names.setPlainText("\n".join(f"N{i}" for i in range(40)))
    assert dlg.info.text() == "40 tags on 2 sheets"
    dlg.names.setPlainText("\n".join(f"N{i}" for i in range(12)))
    assert dlg.info.text() == "12 tags on 1 sheet", "tags and sheets each take their own plural"
    assert dlg.bb.button(QDialogButtonBox.Ok).isEnabled()
    dlg.names.setPlainText("\n".join(f"N{i}" for i in range(501)))
    assert "500" in dlg.info.text()
    assert not dlg.bb.button(QDialogButtonBox.Ok).isEnabled()


def test_the_dialog_starts_at_the_last_values_and_remembers_the_new_ones(win, monkeypatch):
    seen = {}

    def fill(dlg):
        seen["title"] = dlg.windowTitle()
        seen["start"] = (dlg.width.value(), dlg.height.value(), dlg.radius.value(),
                         dlg.margin.value(), dlg.hole.value(), dlg.kind.currentData(),
                         dlg.bold.isChecked(), dlg.names.toPlainText())
        dlg.names.setPlainText("Ann\nBob\nCy")
        dlg.width.setValue(80.0)
        dlg.height.setValue(30.0)
        dlg.hole.setValue(4.0)
        dlg.kind.setCurrentIndex(1)
        dlg.bold.setChecked(True)
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.settings.name_list_w, win.settings.name_list_h = 65.0, 25.0
    win.settings.name_list_radius, win.settings.name_list_margin = 4.0, 2.0
    win.settings.name_list_kind = "ellipse"
    win.settings.name_list_bold = True
    win.name_list_dialog()
    assert seen["title"] == "Names from a List"
    assert seen["start"] == (pytest.approx(65.0), pytest.approx(25.0), pytest.approx(4.0),
                             pytest.approx(2.0), 0.0, "ellipse", True, "")
    assert (win.settings.name_list_w, win.settings.name_list_h) == (80.0, 30.0)
    assert win.settings.name_list_kind == "ellipse"
    assert win.settings.name_list_bold is True
    assert win.settings.name_list_hole == pytest.approx(4.0)
    assert win.settings.name_list_names == "Ann\nBob\nCy"
    s = app_module.Settings()
    assert s.name_list_names == "Ann\nBob\nCy"
    assert (s.name_list_w, s.name_list_margin, s.name_list_radius) == (80.0, 2.0, 4.0)
    dlg = NameListDialog(win)
    assert dlg.names.toPlainText() == "Ann\nBob\nCy", "the list comes back on the next dialog"
    assert dlg.kind.currentData() == "ellipse"


def test_a_custom_outline_far_from_the_origin_is_centred_on_each_tag():
    tri = np.array([[500.0, 300.0], [560.0, 300.0], [530.0, 340.0]])
    made = name_list.name_tags("Ann\nBob", custom=tri, area=(300.0, 200.0))
    for loop in made["outlines"]:
        lo, hi = loop.min(axis=0), loop.max(axis=0)
        assert lo[0] >= -1e-9 and lo[1] >= -1e-9, "the tags start on the sheet"
        assert hi[0] <= 300.0 and hi[1] <= 200.0, "and stay on it"
