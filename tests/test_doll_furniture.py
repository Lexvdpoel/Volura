"""Dollhouse furniture: a table, a chair, a bed and a cupboard for the laser.

`volura.doll_furniture` draws furniture of the size its full-size brother has, at the
scale of the dollhouse, cut from sheet and slotted together with tabs - no glue. These
tests measure the pieces against the furniture they are models of, the joints in 3D (no
two parts share a volume, every tab comes out flush with the far face, every slot is fit
larger than its tab), what a piece refuses, and the command end to end: the dialog, the
parts on the worksheet in one undo step and the settings that come back.

Run with:  python -m pytest tests/test_doll_furniture.py
"""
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
from volura import boxgen, doll_furniture  # noqa: E402
from volura.sheet_dialogs import DollFurnitureDialog  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

T = 2.0
FIT = 0.1
#: the size a full-size piece has, before the scale is divided out; the height of a bed is
#: the headboard, the tallest part of it
FULL = {"table": (1200.0, 800.0, 750.0), "chair": (450.0, 450.0, 900.0),
        "bed": (2000.0, 900.0, 900.0), "cupboard": (800.0, 400.0, 1800.0)}
#: the parts every piece is made of
PARTS = {"table": 3, "chair": 4, "bed": 5, "cupboard": 8}
#: the parts that stand on the floor: a table and a chair on two leg frames, a bed on its
#: headboard, footboard and two side rails, a cupboard on its sides, bottom and back
FEET = {"table": 2, "chair": 2, "bed": 4, "cupboard": 4}
#: the prism of a slot stops just short of the faces of the panel, so that the tab and the
#: part it comes from do not share a face with it and the boolean stays clean
EPS = 1e-3


@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    from volura.app import MainWindow
    w = MainWindow()
    w.doc.dirty = False
    QCoreApplication.processEvents()            # handle the deferred initial view now
    w.resize(900, 600)
    w.settings.dollfurniture_kind = "table"
    w.settings.dollfurniture_scale = 12
    w.settings.dollfurniture_t = T
    w.settings.dollfurniture_fit = FIT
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


def piece(kind="table", scale=12, **kw):
    """A piece of dollhouse furniture, unless a test says otherwise."""
    kw.setdefault("t", T)
    kw.setdefault("fit", FIT)
    return doll_furniture.doll_furniture(kind, scale, **kw)


def placed(made, *labels):
    """The points of the parts of a piece with one of these names, in the model."""
    want = {doll_furniture.PANEL_LABELS[label] for label in labels}
    q = [np.asarray(p.placed(), dtype=float) for p in made["panels"] if p.name in want]
    assert q, f"no part named {sorted(want)}"
    return np.vstack(q)


def slot_solid(hole, thickness, matrix):
    """The room of one slot as a solid: the hole of a panel, extruded through its
    thickness and put in its place in the piece."""
    cs = mf.CrossSection([np.ascontiguousarray(np.asarray(hole, dtype=float))],
                         mf.FillRule.NonZero)
    return (cs.extrude(float(thickness) - 2.0 * EPS).translate([0.0, 0.0, EPS])
            .transform(np.ascontiguousarray(np.asarray(matrix, dtype=np.float64)[:3])))


# ------------------------------------------------------------------ the pieces

def test_every_piece_is_the_size_of_its_full_brother():
    """A piece is furniture of the size its full-size brother has, at the scale of the
    dollhouse: a table of 1:12 is 100 by 67 millimetres for a table of 1200 by 800."""
    for kind in doll_furniture.KINDS:
        for scale in doll_furniture.SCALES:
            made = piece(kind, scale)
            want = tuple(v / scale for v in FULL[kind])
            assert made["size"] == pytest.approx(want, abs=0.05), (kind, scale)


def test_every_piece_has_the_parts_it_is_made_of():
    """A table is a top and two leg frames, a chair two side frames with a seat and a
    backrest, a bed two ends with two side rails and a base, a cupboard two sides with a
    top, a bottom, three shelves and a back."""
    for kind, count in PARTS.items():
        made = piece(kind)
        assert len(made["panels"]) == count, kind
        assert len(made["parts"]) == count, kind
        names = {p.name for p in made["panels"]}
        assert len(names) >= 2, kind                      # not every part is a different one
        assert made["note"], kind
        for part in made["parts"]:
            assert part["name"] in names


def test_the_parts_do_not_touch_each_other():
    """The piece is slotted together, not glued: no two parts share any volume at all."""
    for kind in doll_furniture.KINDS:
        for scale in doll_furniture.SCALES:
            made = piece(kind, scale)
            solids = boxgen.panels_to_manifolds(made["panels"])
            for i in range(len(solids)):
                for j in range(i + 1, len(solids)):
                    assert (solids[i] ^ solids[j]).volume() < 0.05, (kind, scale, i, j)


def test_every_tab_comes_out_flush_with_the_far_face():
    """A tab sticks out of its part by exactly the thickness of the sheet, so its end is
    flush with the far face of the part it passes through - and nothing of the piece
    sticks out of its own box."""
    for kind in doll_furniture.KINDS:
        made = piece(kind)
        w, d, h = (float(v) for v in made["size"])
        q = np.vstack([np.asarray(p.placed(), dtype=float) for p in made["panels"]])
        assert np.allclose(q.min(axis=0), [0.0, 0.0, 0.0], atol=0.05), kind
        assert np.allclose(q.max(axis=0), [w, d, h], atol=0.05), kind

    # the table: the leg frames tab up through the top, so they reach its upper face
    made = piece("table")
    q = placed(made, "leg frame")
    assert float(q[:, 2].max()) == pytest.approx(float(made["size"][2]), abs=0.05)

    # the chair: the seat and the backrest tab through both side frames, out of each
    made = piece("chair")
    w = float(made["size"][0])
    for label in ("seat", "backrest"):
        q = placed(made, label)
        assert float(q[:, 0].min()) == pytest.approx(0.0, abs=0.05), label
        assert float(q[:, 0].max()) == pytest.approx(w, abs=0.05), label

    # the bed: the side rails tab through the headboard and the footboard, and the base
    # tabs into the slots of the rails, out flush with their outer faces
    made = piece("bed")
    w, d = (float(v) for v in made["size"][:2])
    q = placed(made, "side rail")
    assert float(q[:, 0].min()) == pytest.approx(0.0, abs=0.05)
    assert float(q[:, 0].max()) == pytest.approx(w, abs=0.05)
    q = placed(made, "base")
    assert float(q[:, 1].min()) == pytest.approx(T, abs=0.05)
    assert float(q[:, 1].max()) == pytest.approx(d - T, abs=0.05)

    # the cupboard: the boards and the back tab through both sides, out of each
    made = piece("cupboard")
    w = float(made["size"][0])
    q = placed(made, "top", "bottom", "shelf", "back")
    assert float(q[:, 0].min()) == pytest.approx(0.0, abs=0.05)
    assert float(q[:, 0].max()) == pytest.approx(w, abs=0.05)


def test_the_slots_are_fit_larger_than_their_tabs():
    """Every slot is fit larger than the tab that goes into it, in both directions of the
    panel the slot is cut in - so the tab drops in and still comes out flush."""
    fit = 0.2
    for kind in doll_furniture.KINDS:
        made = piece(kind, fit=fit)
        panels = made["panels"]
        solids = boxgen.panels_to_manifolds(panels)
        for i, panel in enumerate(panels):
            holes = list(getattr(panel, "holes", ()))
            assert holes or panel.name not in (doll_furniture.PANEL_LABELS["side frame"],
                                               doll_furniture.PANEL_LABELS["side"],
                                               doll_furniture.PANEL_LABELS["headboard"],
                                               doll_furniture.PANEL_LABELS["footboard"]), kind
            M = np.asarray(panel.matrix(), dtype=np.float64)
            axes = (int(np.abs(M[:3, 0]).argmax()), int(np.abs(M[:3, 1]).argmax()))
            for hole in holes:
                q = np.asarray(hole, dtype=float)
                slot = (float(q[:, 0].max() - q[:, 0].min()),
                        float(q[:, 1].max() - q[:, 1].min()))
                room = slot_solid(hole, panel.thickness, panel.matrix())
                found = False
                for j, other in enumerate(panels):
                    if j == i:
                        continue
                    hit = solids[j] ^ room
                    if hit.is_empty():
                        continue
                    found = True
                    x0, y0, z0, x1, y1, z1 = hit.bounding_box()
                    lo, hi = (x0, y0, z0), (x1, y1, z1)
                    tab = (hi[axes[0]] - lo[axes[0]], hi[axes[1]] - lo[axes[1]])
                    assert tab[0] == pytest.approx(slot[0] - fit, abs=0.01), (kind, panel.name)
                    assert tab[1] == pytest.approx(slot[1] - fit, abs=0.01), (kind, panel.name)
                assert found, f"{kind}: a slot of {panel.name} has no tab in it"


def test_the_piece_stands_on_the_floor():
    """The piece stands on the floor of the dollhouse: its lowest point is at z = 0 and the
    parts that carry it are down there."""
    for kind, feet in FEET.items():
        made = piece(kind)
        zs = [float(np.asarray(p.placed(), dtype=float)[:, 2].min()) for p in made["panels"]]
        assert min(zs) == pytest.approx(0.0, abs=0.05), kind
        assert sum(1 for z in zs if z < 0.05) >= feet, kind


def test_what_the_piece_refuses():
    """A sheet of 4 millimetres on a cupboard of 1:24 leaves parts too small to carry a
    joint, and a dollhouse is not 1:10."""
    with pytest.raises(ValueError, match="table, a chair, a bed or a cupboard"):
        doll_furniture.doll_furniture(kind="sofa")
    with pytest.raises(ValueError, match="1:12"):
        doll_furniture.doll_furniture(scale=10)
    with pytest.raises(ValueError, match="between 1 and 4 mm"):
        doll_furniture.doll_furniture(t=6.0)
    with pytest.raises(ValueError, match="between 0 and 0.5 mm"):
        doll_furniture.doll_furniture(fit=0.9)
    with pytest.raises(ValueError, match="too thin"):
        doll_furniture.doll_furniture(kind="cupboard", scale=24, t=4.0)
    # nothing at all is the table of 1:12 on a sheet of 2 mm, and a missing number is no
    # number: it says so instead of raising something else
    assert piece()["size"] == pytest.approx(tuple(v / 12 for v in FULL["table"]), abs=0.05)
    for kw in ({"kind": None}, {"scale": None}, {"t": None}, {"fit": None},
               {"scale": "twelve"}, {"t": "dun"}):
        with pytest.raises(ValueError):
            doll_furniture.doll_furniture(**kw)
    # the same cupboard on a sheet of 3 mm is fine, and so is a table of 4 mm at 1:24
    assert piece("cupboard", 24, t=3.0)["size"]
    assert piece("table", 24, t=4.0)["size"]


def test_a_piece_holds_together_at_every_fit():
    """A fit of nothing at all still slots, and a loose one of half a millimetre does not
    fall apart: the parts never share a volume, whatever the room on a slot."""
    for fit in (0.0, 0.5):
        for kind in doll_furniture.KINDS:
            made = piece(kind, fit=fit)
            solids = boxgen.panels_to_manifolds(made["panels"])
            for i in range(len(solids)):
                for j in range(i + 1, len(solids)):
                    assert (solids[i] ^ solids[j]).volume() < 0.05, (kind, fit, i, j)


def test_the_parts_lie_out_on_the_worksheet():
    """The parts as they are cut: every part one loop with its holes as loops of their
    own, laid out from the corner of the free place."""
    made = piece("cupboard")
    arr = np.vstack([np.asarray(loop, dtype=float) for loop in made["cut"]])
    assert float(arr[:, 0].min()) == pytest.approx(0.0)
    assert float(arr[:, 1].min()) == pytest.approx(0.0)
    assert len(made["parts"]) == len(made["panels"])
    assert sum(1 + len(part["holes"]) for part in made["parts"]) == len(made["cut"])
    for part in made["parts"]:
        assert any(np.array_equal(q, part["loop"]) for q in made["cut"]), "a part is missing"
        for hole in part["holes"]:
            assert any(np.array_equal(q, hole) for q in made["cut"]), "a hole is missing"


# ------------------------------------------------------------------ in the window

def test_the_dollhouse_furniture_follows_the_spice_rack_in_the_laser_menu(win):
    labels = menu_labels(win, "Laser and Mill")
    assert labels.index("Dollhouse Furniture") == labels.index("Spice Rack") + 1


def test_the_dialog_says_how_big_the_piece_is_and_what_is_wrong(win):
    dlg = DollFurnitureDialog(win)
    assert dlg.windowTitle() == "Dollhouse Furniture"
    assert dlg.preview.made is not None
    assert not dlg.preview.grab().isNull(), "the preview does not draw"
    assert "at 1:12, 3 parts" in dlg.note.text()
    assert dlg.to_sheet.isEnabled() and dlg.to_model.isEnabled()
    # a cupboard of 1:24 on a sheet of 4 mm: parts too small to carry a joint
    dlg.kind.setCurrentIndex(3)
    dlg.scale.setCurrentIndex(2)
    dlg.thickness.setValue(4.0)
    assert dlg.preview.made is None
    assert "too thin" in dlg.note.text()
    assert not dlg.to_sheet.isEnabled() and not dlg.to_model.isEnabled()
    dlg.close()


def test_the_command_puts_the_parts_on_the_worksheet_in_one_undo_step(win, monkeypatch):
    seen = {}

    def fill(dlg):
        seen["title"] = dlg.windowTitle()
        seen["start"] = (dlg.kind.currentData(), dlg.scale.currentData(),
                         dlg.thickness.value(), dlg.fit.value())
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    made = piece()
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    added = win.doll_furniture_dialog()
    assert seen["title"] == "Dollhouse Furniture"
    assert seen["start"] == ("table", 12, T, FIT)
    assert added, "the command added nothing"
    assert len(win.doc.undo_stack) == steps + 1, "the piece is not one undo step"
    sheet = win.doc.sheet
    cut = sheet.default_layer("cut")
    cut_paths = [p for p in added if p.layer == cut]
    # the outlines and the holes of every part, and nothing else
    assert len(cut_paths) == len(made["cut"])
    assert all(p.closed and p.filled for p in added)
    assert all(p.src for p in added), "every part keeps its source number"
    assert {p.src for p in added} == set(range(1, len(made["parts"]) + 1))
    assert all(p in win.sheet_view.selected_paths() for p in added), "nothing is selected"
    assert "3 parts" in win.hint.text()
    win.doc.undo()
    assert win.doc.sheet.paths == before, "one undo step does not undo all"


def test_the_command_places_the_piece_in_the_model(win, monkeypatch):
    def fill(dlg):
        dlg.to_model.click()
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    before = list(win.doc.groups)
    groups = win.doll_furniture_dialog()
    assert groups and len(groups) == PARTS["table"], "every part is its own group"
    assert win.mode == "3d"
    assert all(str(g.name).startswith("Dollhouse furniture - ") for g in groups)
    assert [g for g in win.doc.groups if g not in before] == groups
    assert "3 parts" in win.hint.text()
    win.doc.undo()
    assert win.doc.groups == before, "one undo step does not undo all"


def test_the_settings_come_back(win, monkeypatch):
    seen = {}

    def fill(dlg):
        dlg.kind.setCurrentIndex(2)               # a bed
        dlg.scale.setCurrentIndex(1)              # 1:16
        dlg.thickness.setValue(3.0)
        dlg.fit.setValue(0.25)
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.doll_furniture_dialog()
    s = app_module.Settings()
    assert s.dollfurniture_kind == "bed"
    assert s.dollfurniture_scale == 16
    assert s.dollfurniture_t == 3.0
    assert s.dollfurniture_fit == 0.25

    def look(dlg):
        seen["start"] = (dlg.kind.currentData(), dlg.scale.currentData(),
                         dlg.thickness.value(), dlg.fit.value())
        return QDialog.Rejected

    monkeypatch.setattr(app_module.QDialog, "exec", look)
    win.doll_furniture_dialog()
    assert seen["start"] == ("bed", 16, 3.0, 0.25)

def _shoelace(q):
    x, y = q[:, 0], q[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


@pytest.mark.parametrize("kind", list(doll_furniture.KINDS))
@pytest.mark.parametrize("scale", list(doll_furniture.SCALES))
def test_every_outline_goes_round_once(kind, scale):
    """Review: the far edge of the bed's base was walked the same way as the near one, so
    its outline crossed itself into a bow tie and the laser cut a diagonal through the
    board. Every outline now goes round once: the area it encloses is the area of its
    loop, whichever way round it runs."""
    import manifold3d as mf
    for part in piece(kind, scale)["panels"]:
        q = np.asarray(part.points, dtype=float)
        filled = sum(mf.CrossSection([loop], mf.FillRule.Positive).area()
                     for loop in (q, q[::-1]))
        assert filled == pytest.approx(_shoelace(q), abs=1e-3), (kind, scale, part.name)


@pytest.mark.parametrize("scale", list(doll_furniture.SCALES))
def test_the_sides_of_the_cupboard_are_square_at_every_corner(scale):
    """Review: the top edge of a cupboard side lost its last point, the top front corner,
    so the front edge ran slanted from the last notch down to the floor and the side
    tapered by a sheet and more. Both sides now reach all four corners of their box, and
    the front edge stands upright."""
    made = piece("cupboard", scale)
    w, d, h = (float(v) for v in made["size"])
    sides = [p for p in made["panels"] if p.name == doll_furniture.PANEL_LABELS["side"]]
    assert len(sides) == 2
    for side in sides:
        q = np.asarray(side.points, dtype=float)
        for corner in ((0.0, 0.0), (d, 0.0), (d, h), (0.0, h)):
            assert np.min(np.hypot(*(q - corner).T)) < 1e-6, (scale, corner)
        front = q[np.isclose(q[:, 0], 0.0, atol=1e-6)]
        assert float(np.ptp(front[:, 1])) == pytest.approx(h), "the front edge is upright"
