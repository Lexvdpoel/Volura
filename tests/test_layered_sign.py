"""Layered signs: a sign of 2 to 5 stacked plates for the laser.

`volura.layered_sign` turns a line of text - or a selected shape - into the plates of a
layered sign: the top plate the letters, every plate under it the outline of the plate
above grown by a step, a halo in another colour, and the backing around everything; two
alignment holes hold the plates in register while the glue sets. The command lays the
plates out side by side on the cut layer, in one undo step.

The letter loops come from `fonts.text_loops` under a QApplication, but no test compares
glyph points exactly: CI runs Linux with other font metrics, so the tests measure areas,
containment and counts.

Run with:  python -m pytest tests/test_layered_sign.py
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtWidgets import (QApplication, QCheckBox, QDialog, QDialogButtonBox,  # noqa: E402
                               QMenu)

import volura.app as app_module  # noqa: E402
from volura import fonts, layered_sign  # noqa: E402
from volura.sheet_dialogs import LayeredSignDialog  # noqa: E402
from volura.vector2d import VPath, _point_in_poly, polygon_area  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

SQUARE = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]], dtype=float)


@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()            # handle the deferred initial view now
    w.resize(900, 600)
    w.settings.lsign_text = "Volura"
    w.settings.lsign_family = ""
    w.settings.lsign_bold = False
    w.settings.lsign_h = 50.0
    w.settings.lsign_count = 3
    w.settings.lsign_step = 4.0
    w.settings.lsign_backing = "rounded"
    w.settings.lsign_margin = 8.0
    w.settings.lsign_radius = 6.0
    w.settings.lsign_pins = True
    w.settings.lsign_pin_d = 3.0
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
    pts = np.vstack([np.asarray(L, dtype=float) for L in loops])
    return pts.min(axis=0), pts.max(axis=0)


def area_of(loops):
    """The area a list of loops bounds, holes out."""
    return abs(sum(polygon_area(np.asarray(L, dtype=float)) for L in loops))


def in_material(plate, loop):
    """Does `loop` lie in the material of `plate`: inside an outline, out of a hole?"""
    loops = [np.asarray(q, dtype=float) for q in plate["loops"]]
    outer = [q for q in loops if polygon_area(q) > 0.0]
    holes = [q for q in loops if polygon_area(q) <= 0.0]
    return (all(any(_point_in_poly(q, pt) for q in outer) for pt in loop)
            and not any(_point_in_poly(q, pt) for q in holes for pt in loop))


def text(text_str, height=50.0):
    """The letter loops of `text_str`, the way the dialog makes them."""
    loops = fonts.text_loops(text_str, None, height, False)
    assert loops, "the font gave no letters"
    return loops


# ------------------------------------------------------------------ the halo

def test_the_halo_of_a_square_is_the_square_grown_by_the_step():
    grown = layered_sign.halo([SQUARE], 2.0)
    assert len(grown) == 1
    lo, hi = grown[0].min(axis=0), grown[0].max(axis=0)
    assert np.allclose(lo, [-2.0, -2.0]) and np.allclose(hi, [12.0, 12.0])
    # 14 x 14 less the four rounded-corner losses
    assert area_of(grown) == pytest.approx(14.0 * 14.0 - (4.0 - np.pi) * 4.0, rel=0.01)


def test_the_halo_takes_a_shape_any_way_round():
    """A selected shape may come clockwise; the even-odd rule does not care."""
    assert area_of(layered_sign.halo([SQUARE[::-1]], 2.0)) == pytest.approx(
        area_of(layered_sign.halo([SQUARE], 2.0)), rel=0.01)


def test_the_halo_of_an_o_fills_its_counter():
    loops = text("O")
    assert len(loops) == 2, "the O has a counter"
    grown = layered_sign.halo(loops, 4.0)
    assert len(grown) == 1, "the halo of an O is one solid piece"
    assert area_of(grown) > area_of(loops), "the halo is larger than the O"
    lo, hi = grown[0].min(axis=0), grown[0].max(axis=0)
    olo, ohi = bbox(loops)
    assert lo[0] < olo[0] - 3.5 and hi[0] > ohi[0] + 3.5


def test_a_sliver_is_no_plate():
    """A piece of a halo smaller than a square millimetre is a sliver, not a plate."""
    tiny = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 0.5]], dtype=float)
    assert layered_sign.halo([tiny], 0.1) == []


# ------------------------------------------------------------------ the plates

def test_the_layers_of_volura_stack_up():
    art = text("Volura")
    plates = layered_sign.layers(art, count=3, step=4.0, margin=8.0)
    top, halo, backing = plates
    assert [p["name"] for p in plates] == ["Top", "Layer 2", "Backing"]
    assert top["pieces"] > 1, "the letters are separate pieces"
    # every point of the top plate lies in the halo plate
    for q in top["loops"]:
        for pt in q:
            assert any(_point_in_poly(h, pt) for h in halo["loops"]), \
                "a letter point is outside the halo"
    # the backing holds the halo with the margin to spare on every side
    hlo, hhi = bbox(halo["loops"])
    blo, bhi = bbox(backing["loops"])
    assert blo[0] <= hlo[0] - 8.0 + 0.1 and bhi[0] >= hhi[0] + 8.0 - 0.1
    assert blo[1] <= hlo[1] - 8.0 + 0.1 and bhi[1] >= hhi[1] + 8.0 - 0.1
    # every plate is larger than the one above it
    for above, below in zip(plates, plates[1:]):
        assert below["size"][0] > above["size"][0]
        assert below["size"][1] > above["size"][1]


def test_a_halo_is_one_piece_when_the_step_is_large_enough():
    plates = layered_sign.layers(text("Volura"), count=3, step=25.0)
    assert plates[1]["pieces"] == 1, "a wide step grows the halos into each other"


def test_two_plates_are_the_letters_and_the_backing():
    art = text("Hi")
    plates = layered_sign.layers(art, count=2, step=4.0, backing="halo")
    assert len(plates) == 2 and plates[1]["name"] == "Backing"
    # the halo backing is the artwork grown by the step
    alo, ahi = bbox(art)
    blo, bhi = bbox(plates[1]["loops"])
    assert np.allclose([blo[0], blo[1]], [alo[0] - 4.0, alo[1] - 4.0], atol=0.2)
    assert np.allclose([bhi[0], bhi[1]], [ahi[0] + 4.0, ahi[1] + 4.0], atol=0.2)


def test_the_ellipse_backing_holds_the_corners_of_the_plate_above():
    plates = layered_sign.layers(text("Hi"), count=3, step=4.0, backing="ellipse", margin=8.0)
    lo, hi = bbox(plates[1]["loops"])
    corners = [np.array([x, y], dtype=float) for x in (lo[0], hi[0]) for y in (lo[1], hi[1])]
    assert all(_point_in_poly(plates[2]["loops"][0], c) for c in corners)


def test_a_halo_of_far_apart_letters_falls_apart():
    plates = layered_sign.layers(text("A     B"), count=3, step=0.5)
    assert plates[0]["pieces"] > 1
    assert plates[1]["pieces"] > 1, "a step of half a millimetre leaves the letters apart"


# ------------------------------------------------------------------ the holes

def test_the_alignment_holes_line_the_plates_up():
    art = text("Volura")
    plates = layered_sign.layers(art, count=4, step=4.0)
    holes = layered_sign.pins(plates, d=3.0)
    assert len(holes) == 2
    made = layered_sign.sign_job(art, count=4, step=4.0)
    assert made["pins"] is True
    for i, plate in enumerate(made["plates"]):
        if i == 0:
            assert plate["pins"] == [], "the top plate has no holes"
            continue
        assert len(plate["pins"]) == 2
        dx, dy = plate["offset"]
        for hole, want in zip(plate["pins"], holes):
            # the same place in every plate, in the plate's own frame
            assert np.allclose(hole - np.array([dx, dy]), want)
            assert in_material(plate, hole), "a hole is not in the material of its plate"


def test_a_sign_too_thin_for_a_hole_is_cut_without_them():
    thin = np.array([[0.0, 0.0], [8.0, 0.0], [8.0, 3.0], [0.0, 3.0]], dtype=float)
    made = layered_sign.sign_job([thin], count=2, step=1.0, backing="halo", pin_d=3.0)
    assert made["pins"] is False
    assert all(plate["pins"] == [] for plate in made["plates"])
    made = layered_sign.sign_job([thin], count=2, step=4.0, backing="halo", pin_d=1.0)
    assert made["pins"] is True, "a smaller dowel in a wider halo does fit"
    made = layered_sign.sign_job([SQUARE], count=3, step=4.0, pins=False)
    assert made["pins"] is False
    assert all(plate["pins"] == [] for plate in made["plates"])


@pytest.mark.parametrize("step", [4.0, 6.0, 8.0])
def test_the_alignment_holes_stay_clear_of_the_letters(step):
    """The top plate lies on plate 1: a pin under a letter would stand in its way, so the
    holes keep PIN_WALL clear of the letters and of the edge of plate 1."""
    import manifold3d as mf
    letters = [np.array([[x, 0.0], [x + 12.0, 0.0], [x + 12.0, 40.0], [x, 40.0]])
               for x in (0.0, 20.0, 40.0, 90.0)]
    made = layered_sign.sign_job(letters, count=3, step=step, pin_d=3.0)
    holes = layered_sign._pin_holes(made["stack"], 3.0)
    assert len(holes) == 2
    wall = layered_sign.PIN_WALL - 0.05
    art = layered_sign._section(letters).offset(wall, mf.JoinType.Round, 2.0)
    plate = layered_sign._section(made["stack"][1]["loops"]).offset(-wall, mf.JoinType.Round,
                                                                     2.0)
    for h in holes:
        hole = mf.CrossSection([np.ascontiguousarray(h)])
        assert (hole ^ art).area() < 1e-3, "a hole lies under a letter of the top plate"
        assert (hole - plate).area() < 1e-3, "a hole is too close to the edge of its plate"


# ------------------------------------------------------------------ the job

def test_the_job_lays_the_plates_out_side_by_side():
    made = layered_sign.sign_job(text("Hi"), count=3, step=4.0, gap=5.0)
    assert [p["name"] for p in made["plates"]] == ["Top", "Layer 2", "Backing"]
    x = 0.0
    for plate in made["plates"]:
        lo, hi = bbox(plate["loops"])
        assert lo[1] == pytest.approx(0.0, abs=1e-6), "the plates stand on the same line"
        assert lo[0] == pytest.approx(x, abs=1e-6), "the plates are side by side"
        x = float(hi[0]) + 5.0
    assert made["size"][0] == pytest.approx(x - 5.0)
    assert made["size"][1] == pytest.approx(max(p["size"][1] for p in made["plates"]))


def test_the_job_takes_a_shape_far_from_the_origin():
    made = layered_sign.sign_job([SQUARE + np.array([500.0, 300.0])], count=3, step=4.0,
                                 gap=5.0)
    x = 0.0
    for plate in made["plates"]:
        lo, hi = bbox(plate["loops"])
        assert lo[0] == pytest.approx(x, abs=1e-6), "the plates are side by side"
        assert lo[1] == pytest.approx(0.0, abs=1e-6), "and stand on the same line"
        x = float(hi[0]) + 5.0


def test_the_stack_keeps_the_plates_where_they_glue_up():
    made = layered_sign.sign_job(text("Hi"), count=3, step=4.0)
    stack = made["stack"]
    assert [p["name"] for p in stack] == ["Top", "Layer 2", "Backing"]
    tlo, thi = bbox(stack[0]["loops"])
    hlo, hhi = bbox(stack[1]["loops"])
    assert hlo[0] < tlo[0] and hhi[0] > thi[0], "the halo surrounds the letters"


# ------------------------------------------------------------------ the refusals

@pytest.mark.parametrize("kw, match", (
        ({"loops": []}, "Type some text"),
        ({"count": 1}, "between 2 and 5"),
        ({"count": 6}, "between 2 and 5"),
        ({"step": 0.5}, "between 1 and 30"),
        ({"step": 31.0}, "between 1 and 30"),
        ({"margin": -1.0}, "cannot be negative"),
        ({"backing": "spiral"}, "Unknown backing")))
def test_the_sign_refuses_what_it_cannot_make(kw, match):
    args = {"loops": text("Hi")}
    args.update(kw)
    with pytest.raises(ValueError, match=match):
        layered_sign.sign_job(**args)


# ------------------------------------------------------------------ in the window

def test_the_layered_sign_follows_the_name_list_in_the_laser_menu(win):
    labels = menu_labels(win, "Laser and Mill")
    assert labels.index("Layered Sign") == labels.index("Names from a List") + 1


def accept_with(text_str="Hi", **kw):
    """Patch `exec` so the dialog is filled with `text_str` and accepted; `kw` sets its
    fields: a number to the spin boxes, True/False to the check boxes, a string to the
    backing combo."""
    def fill(dlg):
        dlg.text.setText(text_str)
        for key, value in kw.items():
            dial = getattr(dlg, key)
            if isinstance(value, bool):
                dial.setChecked(value)
            elif isinstance(value, str):
                dial.setCurrentIndex(max(0, dial.findData(value)))
            else:
                dial.setValue(value)
        return QDialog.Accepted
    return fill


def test_the_command_lays_the_plates_out_side_by_side_in_one_undo_step(win, monkeypatch):
    monkeypatch.setattr(app_module.QDialog, "exec", accept_with("Hi"))
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    b = win.doc.sheet.bounds()
    dx = float(b[2]) + max(0.0, float(win.doc.sheet.sheet_gap or 0.0)) if b is not None else 0.0
    dy = float(b[1]) if b is not None else 0.0
    added = win.layered_sign_dialog()
    cut = win.doc.sheet.default_layer("cut")
    assert added and len(win.doc.undo_stack) == steps + 1
    assert len(win.doc.sheet.paths) == len(before) + len(added)
    assert all(p.layer == cut and p.closed and p.filled for p in added)
    assert all(p in win.sheet_view.selected_paths() for p in added)
    # the three plates stand side by side and do not overlap
    made = layered_sign.sign_job(text("Hi"), count=3, step=4.0, backing="rounded",
                                 margin=8.0, radius=6.0, pins=True, pin_d=3.0,
                                 gap=layered_sign.GAP)
    boxes = [bbox(p["loops"]) for p in made["plates"]]
    groups = [[] for _ in boxes]
    for p in added:
        lo, hi = bbox([p.pts])
        for i, (blo, bhi) in enumerate(boxes):
            if (lo[0] >= blo[0] + dx - 1e-6 and hi[0] <= bhi[0] + dx + 1e-6):
                groups[i].append(p)
                break
        else:
            pytest.fail("a plate lies outside the layout")
    assert all(groups), "every plate is there"
    for (_a0, a1), (b0, _b1) in zip(boxes, boxes[1:]):
        assert float(a1[0]) < float(b0[0]), "two plates overlap"
    assert "3 plates" in win.hint.text()
    win.doc.undo()
    assert win.doc.sheet.paths == before, "the plates are not one undo step"


def test_the_command_takes_the_free_place_next_to_the_drawing(win, monkeypatch):
    sheet = win.doc.sheet
    sheet.add_path([[0.0, 0.0], [40.0, 0.0], [40.0, 30.0], [0.0, 30.0]], closed=True,
                   layer=sheet.default_layer("cut"))
    monkeypatch.setattr(app_module.QDialog, "exec", accept_with("Hi"))
    added = win.layered_sign_dialog()
    pts = np.vstack([np.asarray(p.pts, dtype=float) for p in added])
    assert float(pts[:, 0].min()) == pytest.approx(40.0 + sheet.sheet_gap)


def test_the_selected_shape_becomes_the_top_plate(win, monkeypatch):
    sheet = win.doc.sheet
    layer = sheet.default_layer("cut")
    rect = np.array([[0.0, 0.0], [60.0, 0.0], [60.0, 40.0], [0.0, 40.0]], dtype=float)
    path = sheet.add_path(rect, closed=True, layer=layer)
    win.set_mode("2d")
    win.sheet_view.add_to_selection([path])
    b = sheet.bounds()
    dx = float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0))
    monkeypatch.setattr(app_module.QDialog, "exec", accept_with("ignored", use_shape=True))
    added = win.layered_sign_dialog()
    assert added
    tops = [p for p in added if len(p.pts) == len(rect)]
    assert len(tops) == 1, "the top plate is the selected rectangle"
    pts = np.asarray(tops[0].pts, dtype=float)
    assert np.allclose(pts.min(axis=0), rect.min(axis=0) + np.array([dx, 0.0]))
    assert np.allclose(pts.max(axis=0), rect.max(axis=0) + np.array([dx, 0.0]))


def test_the_dialog_counts_the_plates_and_says_what_came_out(win):
    dlg = LayeredSignDialog(win)
    dlg.text.setText("O")                   # one letter: no halo falls apart
    assert dlg.info.text().startswith("3 plates,")
    assert dlg.bb.button(QDialogButtonBox.Ok).isEnabled()
    dlg.count.setValue(5)
    assert dlg.info.text().startswith("5 plates,")
    dlg.text.setText("")
    assert "Type some text" in dlg.info.text()
    assert not dlg.bb.button(QDialogButtonBox.Ok).isEnabled()


def test_the_dialog_warns_when_a_halo_falls_apart(win):
    dlg = LayeredSignDialog(win)
    dlg.text.setText("A     B")
    dlg.step.setValue(1.0)
    assert dlg.info.text().startswith("Plate 2 falls apart into")
    assert "pieces" in dlg.info.text()
    assert dlg.bb.button(QDialogButtonBox.Ok).isEnabled(), "the sign can still be cut"


def test_the_use_shape_checkbox_needs_a_selection(win):
    plain = LayeredSignDialog(win)
    assert not plain.use_shape.isEnabled()
    one = LayeredSignDialog(win, [VPath(SQUARE, True, "Cut")])
    assert one.use_shape.isEnabled()
    one.use_shape.setChecked(True)
    assert not one.text.isEnabled() and not one.height.isEnabled()
    assert one.info.text().startswith("3 plates,")


def test_the_dialog_starts_at_the_last_values_and_remembers_the_new_ones(win, monkeypatch):
    seen = {}

    def fill(dlg):
        seen["title"] = dlg.windowTitle()
        seen["start"] = (dlg.text.text(), dlg.height.value(), dlg.count.value(),
                         dlg.step.value(), dlg.backing.currentData(), dlg.margin.value(),
                         dlg.radius.value(), dlg.pins.isChecked(), dlg.pin_d.value(),
                         dlg.bold.isChecked())
        dlg.text.setText("Hi")
        dlg.height.setValue(80.0)
        dlg.count.setValue(5)
        dlg.step.setValue(6.0)
        dlg.backing.setCurrentIndex(2)          # the ellipse
        dlg.margin.setValue(12.0)
        dlg.pins.setChecked(False)
        dlg.pin_d.setValue(4.0)
        dlg.bold.setChecked(True)
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.settings.lsign_text = "Nomura"
    win.settings.lsign_h = 60.0
    win.settings.lsign_count = 4
    win.settings.lsign_step = 5.0
    win.settings.lsign_backing = "halo"
    win.settings.lsign_margin = 10.0
    win.settings.lsign_radius = 9.0
    win.settings.lsign_pin_d = 2.5
    win.layered_sign_dialog()
    assert seen["title"] == "Layered Sign"
    assert seen["start"] == ("Nomura", pytest.approx(60.0), 4, pytest.approx(5.0), "halo",
                             pytest.approx(10.0), pytest.approx(9.0), True,
                             pytest.approx(2.5), False)
    assert win.settings.lsign_text == "Hi"
    assert (win.settings.lsign_count, win.settings.lsign_backing) == (5, "ellipse")
    assert win.settings.lsign_pins is False
    assert win.settings.lsign_pin_d == pytest.approx(4.0)
    assert win.settings.lsign_bold is True
    s = app_module.Settings()
    assert s.lsign_text == "Hi"
    assert s.lsign_h == pytest.approx(80.0)
    dlg = LayeredSignDialog(win)
    assert dlg.text.text() == "Hi", "the text comes back on the next dialog"
    assert dlg.backing.currentData() == "ellipse"
    assert dlg.count.value() == 5
    assert not dlg.pins.isChecked()