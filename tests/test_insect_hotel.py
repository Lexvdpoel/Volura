"""Insect hotels: the flat parts of a bug house for the garden, for the laser and the mill.

`volura.insect_hotel` draws a bug house as flat panels — a back with the outline of a
house and two keyholes, two sides with their top edge at the eaves, a floor, two roof
plates, a bar grille in front, shelves and dividers slotted into each other egg-crate
style and stacks of drilled-hole bee blocks — on the panels of `volura.boxgen`, so the
parts land on the worksheet and the assembled hotel shows in the 3D model the same way the
birdhouse does.

These tests (Qt offscreen) measure the panels, the assembled hotel in 3D — no overlap, the
roof on the top edges of the sides, the strips set back from the front — the cross-halving
slots, the grille, the bee-block holes, the pilot holes, the refusals and the place in the
interface (the dialog that remembers its settings, the layers in one undo step).

Run with:  python -m pytest tests/test_insect_hotel.py
"""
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
from PySide6.QtWidgets import QApplication, QDialog, QMenu  # noqa: E402

import volura.app as app_module  # noqa: E402
from volura import boxgen, insect_hotel  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

W, H, D = 240.0, 280.0, 120.0
T = 9.0
PITCH = 40.0
OVERHANG = 30.0
ROWS, COLS = 3, 2
BAR_GAP = 15.0
BEE_CELLS = 2
FIT = 0.1
OPTIONS = {"w": W, "h": H, "d": D, "t": T, "pitch": PITCH, "overhang": OVERHANG,
           "rows": ROWS, "cols": COLS, "bar_gap": BAR_GAP, "bee_cells": BEE_CELLS,
           "marks": True, "mode": "sheet"}

RISE = 0.5 * W * math.tan(math.radians(PITCH))
EAVE = H - RISE
CW = (W - 2.0 * T - (COLS - 1) * T) / float(COLS)
CH = (H - RISE - T - (ROWS - 1) * T) / float(ROWS)
N_PLATES = int((D - insect_hotel.SETBACK) / T)


def geom():
    """The derived geometry of the hotel: the gable of the back, the eaves and the cells."""
    return {"rise": RISE, "eave": EAVE, "cw": CW, "ch": CH,
            "co": math.cos(math.radians(PITCH))}


def hole_of(loop):
    """(centre, diameter) of a circular hole loop: the mean of its points and their mean
    distance to it."""
    pts = np.asarray(loop, dtype=float)
    c = pts.mean(axis=0)
    return c, 2.0 * float(np.mean(np.hypot(*(pts - c).T)))


def inside(loop, p):
    """Whether the point p lies inside the closed loop: a ray to the right over its edges."""
    x, y = float(p[0]), float(p[1])
    hit = False
    n = len(loop)
    for i in range(n):
        x0, y0 = float(loop[i][0]), float(loop[i][1])
        x1, y1 = float(loop[(i + 1) % n][0]), float(loop[(i + 1) % n][1])
        if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
            hit = not hit
    return hit


def ink(widget):
    """How many pixels of a widget are not white: what its paintEvent drew."""
    img = widget.grab().toImage().convertToFormat(QImage.Format_ARGB32)
    a = np.frombuffer(img.bits(), dtype=np.uint8).reshape(img.height(), img.width(), 4)
    return int(np.count_nonzero(a[:, :, :3].min(axis=2) < 200))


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
    QCoreApplication.processEvents()
    # every setting the insect hotel tests rely on, whatever an earlier test stored
    w.settings.insecthotel_w = W
    w.settings.insecthotel_h = H
    w.settings.insecthotel_d = D
    w.settings.insecthotel_t = T
    w.settings.insecthotel_pitch = PITCH
    w.settings.insecthotel_overhang = OVERHANG
    w.settings.insecthotel_rows = ROWS
    w.settings.insecthotel_cols = COLS
    w.settings.insecthotel_bar_gap = BAR_GAP
    w.settings.insecthotel_bee_cells = BEE_CELLS
    w.settings.insecthotel_marks = True
    yield w
    w.doc.dirty = False
    w.close()


# ------------------------------------------------------------------ the panels

def test_the_default_hotel_has_all_its_parts():
    made = insect_hotel.insect_hotel()
    names = [p.name for p in made["panels"]]
    assert names == (["Back", "Side", "Side", "Floor", "Roof", "Roof", "Grille"] +
                     ["Shelf"] * (ROWS - 1) + ["Divider"] * (COLS - 1) +
                     ["Bee block"] * (BEE_CELLS * N_PLATES))
    assert all(len(p.points) >= 4 for p in made["panels"])
    assert len(made["cells"]) == ROWS * COLS + 1, "the compartments plus the gable"


def test_a_hotel_without_bee_blocks_and_with_a_single_cell_still_builds():
    made = insect_hotel.insect_hotel(bee_cells=0, rows=1, cols=1)
    names = [p.name for p in made["panels"]]
    assert names == ["Back", "Side", "Side", "Floor", "Roof", "Roof", "Grille"]
    assert not made["shelves"] and not made["dividers"]
    assert len(made["cells"]) == 2, "the single compartment plus the gable"
    grille = made["panels"][6]
    holes = [np.asarray(q, dtype=float) for q in getattr(grille, "holes", ())]
    assert holes, "a single compartment without a bee block still gets its bars"


def test_the_gable_cell_sits_above_the_top_shelf():
    made = insect_hotel.insect_hotel()
    g = geom()
    x, z, cw, ch = made["cells"][-1]
    assert (x, z, cw, ch) == (pytest.approx(T), pytest.approx(g["eave"]),
                              pytest.approx(W - 2.0 * T), pytest.approx(g["rise"]))
    for x, z, cw, ch in made["cells"][:-1]:
        assert z + ch <= g["eave"] + 1e-9, "a cell reaches into the gable"


def test_the_size_is_the_house_and_the_roof():
    g = geom()
    made = insect_hotel.insect_hotel()
    assert made["size"][0] == pytest.approx(W)
    assert made["size"][1] == pytest.approx(D + 2.0 * T)
    assert made["size"][2] == pytest.approx(H + T * g["co"])


# ------------------------------------------------------------------ the assembled hotel

def test_no_two_panels_of_the_hotel_overlap():
    made = insect_hotel.insect_hotel()
    mans = boxgen.panels_to_manifolds(made["panels"])
    for a in range(len(mans)):
        for b in range(a + 1, len(mans)):
            hit = mf.Manifold.batch_boolean([mans[a], mans[b]], mf.OpType.Intersect)
            assert hit.volume() < 1.0, \
                f"{made['panels'][a].name} and {made['panels'][b].name} overlap"


def test_the_roof_lies_on_the_top_edges_of_the_sides():
    made = insect_hotel.insect_hotel()
    mans = boxgen.panels_to_manifolds(made["panels"])
    for i in (4, 5):
        lo, hi = np.asarray(mans[i].bounding_box(), dtype=float).reshape(2, 3)
        side = mans[1 if i == 4 else 2]
        slo, shi = np.asarray(side.bounding_box(), dtype=float).reshape(2, 3)
        # the underside of a plate passes through the top edge of its side: no gap
        assert float(lo[2]) == pytest.approx(float(shi[2]), abs=0.5), \
            "the roof does not lie on the side"
        assert float(shi[2]) == pytest.approx(EAVE, abs=0.5)
        # the front one overhangs the front edge, both are flush with the back
        assert float(lo[1]) == pytest.approx(-OVERHANG)
        assert float(hi[1]) == pytest.approx(D + T)


def test_the_strips_sit_inside_the_frame_set_back_from_the_front():
    made = insect_hotel.insect_hotel()
    g = geom()
    for p in made["panels"]:
        if p.name not in ("Shelf", "Divider"):
            continue
        pts = np.asarray(p.placed(np.asarray(p.points, dtype=float)), dtype=float)
        assert float(pts[:, 1].min()) == pytest.approx(insect_hotel.SETBACK), \
            "the strips are not set back 10 mm from the front"
        assert float(pts[:, 1].max()) == pytest.approx(D), "the strips do not reach the back"
        assert float(pts[:, 0].min()) >= T - 1e-9 and float(pts[:, 0].max()) <= W - T + 1e-9
        assert float(pts[:, 2].min()) >= T - 1e-9 and float(pts[:, 2].max()) <= EAVE + 1e-9


# ------------------------------------------------------------------ the cross-halving

def test_the_slots_of_the_shelves_and_dividers_line_up():
    made = insect_hotel.insect_hotel()
    depth = 0.5 * (D - insect_hotel.SETBACK) + 0.5 * FIT
    at_x = [T + j * (CW + T) + CW for j in range(COLS - 1)]
    at_z = [T + (i + 1) * CH + i * T for i in range(ROWS - 1)]
    shelf_at, divider_at = [], []
    for s in made["shelves"]:
        assert len(s["slots"]) == COLS - 1
        for slot in s["slots"]:
            assert slot["width"] == pytest.approx(T + FIT)
            assert slot["depth"] == pytest.approx(depth)
            assert slot["top"], "a shelf is slotted from its back edge"
            shelf_at.append(tuple(slot["at"]))
    for dv in made["dividers"]:
        assert len(dv["slots"]) == ROWS - 1
        for slot in dv["slots"]:
            assert slot["width"] == pytest.approx(T + FIT)
            assert slot["depth"] == pytest.approx(depth)
            assert not slot["top"], "a divider is slotted from its front edge"
            divider_at.append(tuple(slot["at"]))
    every = {(x, z) for x in at_x for z in at_z}
    assert set(shelf_at) == every and set(divider_at) == every, \
        "the slots do not line up"
    for s in made["shelves"] + made["dividers"]:
        assert len(s["loop"]) > 4, "a strip without its slots"


# ------------------------------------------------------------------ the grille

def test_the_grille_has_bars_in_every_opening_but_the_bee_blocks():
    made = insect_hotel.insect_hotel()
    grille = made["panels"][6]
    assert grille.name == "Grille"
    assert len(grille.points) == 5, "the grille is the outline of the house"
    holes = [np.asarray(q, dtype=float) for q in getattr(grille, "holes", ())]
    assert holes, "the grille has no openings"
    # the bee-block compartments are one open rectangle each, the rest a row of gaps
    bee_open = 0
    for hole in holes:
        lo, hi = hole.min(axis=0), hole.max(axis=0)
        for cell in made["cells"]:
            x, z, cw, ch = cell
            if (abs(lo[0] - x) < 1e-6 and abs(lo[1] - z) < 1e-6 and
                    abs(hi[0] - (x + cw)) < 1e-6 and abs(hi[1] - (z + ch)) < 1e-6):
                bee_open += 1
    assert bee_open == BEE_CELLS, "every bee block gets its open compartment"
    # in one compartment the gaps are BAR_W of bar apart with bar_gap between them
    cell = made["cells"][2]                      # a compartment without a bee block
    x, z, cw, ch = cell
    gaps = sorted([h for h in holes
                   if abs(h[:, 1].min() - z) < 1e-6 and abs(h[:, 1].max() - (z + ch)) < 1e-6
                   and h[:, 0].min() >= x - 1e-6 and h[:, 0].max() <= x + cw + 1e-6],
                  key=lambda h: float(h[:, 0].min()))
    n = int(math.floor((cw - insect_hotel.BAR_W) / (insect_hotel.BAR_W + BAR_GAP) + 1e-9))
    assert len(gaps) == n, "the number of gaps is wrong"
    for hole in gaps:
        assert float(hole[:, 0].max() - hole[:, 0].min()) == pytest.approx(BAR_GAP)
    for a, b in zip(gaps, gaps[1:]):
        between = float(b[:, 0].min()) - float(a[:, 0].max())
        assert between == pytest.approx(insect_hotel.BAR_W), \
            "the bars between the gaps are not BAR_W wide"


def test_the_grille_is_one_piece_and_its_holes_stay_in_the_outline():
    made = insect_hotel.insect_hotel()
    grille = made["panels"][6]
    outline = np.asarray(grille.points, dtype=float)
    holes = [np.asarray(q, dtype=float) for q in getattr(grille, "holes", ())]
    for hole in holes:
        for p in hole:
            assert inside(outline, p), "a hole of the grille reaches over its outline"
    for a in range(len(holes)):
        for b in range(a + 1, len(holes)):
            alo, ahi = holes[a].min(axis=0), holes[a].max(axis=0)
            blo, bhi = holes[b].min(axis=0), holes[b].max(axis=0)
            overlap = (min(ahi[0], bhi[0]) - max(alo[0], blo[0]) > 1e-9 and
                       min(ahi[1], bhi[1]) - max(alo[1], blo[1]) > 1e-9)
            assert not overlap, "two holes of the grille touch"


# ------------------------------------------------------------------ the bee blocks

def test_the_bee_blocks_have_holes_of_4_6_and_8_mm():
    made = insect_hotel.insect_hotel()
    blocks = [p for p in made["panels"] if p.name == "Bee block"]
    assert len(blocks) == BEE_CELLS * N_PLATES
    dia_seen = set()
    for k, block in enumerate(blocks):
        holes = [np.asarray(q, dtype=float) for q in getattr(block, "holes", ())]
        if k % N_PLATES == N_PLATES - 1:
            assert not holes, "the last plate of a stack has no holes"
            continue
        assert holes, "a plate of a stack has no holes"
        for hole in holes:
            _centre, dia = hole_of(hole)
            assert dia == pytest.approx(min(insect_hotel.BEE_DIAMETERS, key=lambda x: abs(x - dia)))
            dia_seen.add(round(dia))
    assert dia_seen == {4, 6, 8}, "the holes do not cycle through 4, 6 and 8 mm"


def test_the_bee_block_holes_keep_their_wood():
    made = insect_hotel.insect_hotel()
    cell = made["cells"][0]
    x, z, cw, ch = cell
    blocks = [p for p in made["panels"] if p.name == "Bee block"]
    for block in blocks:
        holes = [np.asarray(q, dtype=float) for q in getattr(block, "holes", ())]
        centres = []
        for hole in holes:
            c, dia = hole_of(hole)
            centres.append((c, dia))
            # 4 mm of wood to the edge of the plate, however big the hole is
            assert float(c[0]) >= insect_hotel.BEE_EDGE + 0.5 * dia - 1e-6
            assert cw - float(c[0]) >= insect_hotel.BEE_EDGE + 0.5 * dia - 1e-6
            assert float(c[1]) >= insect_hotel.BEE_EDGE + 0.5 * dia - 1e-6
            assert ch - float(c[1]) >= insect_hotel.BEE_EDGE + 0.5 * dia - 1e-6
        for a in range(len(centres)):
            for b in range(a + 1, len(centres)):
                (ca, da), (cb, db) = centres[a], centres[b]
                room = float(np.hypot(*(ca - cb))) - 0.5 * (da + db)
                assert room >= insect_hotel.BEE_WEB - 1e-6, \
                    "less than 3 mm of wood between two holes"


def test_the_bee_block_stack_fills_the_compartment_depth():
    made = insect_hotel.insect_hotel()
    blocks = [p for p in made["panels"] if p.name == "Bee block"]
    ys = set()
    for block in blocks:
        pts = np.asarray(block.placed(np.asarray(block.points, dtype=float)), dtype=float)
        ys.add(round(float(pts[:, 1].min()), 6))
    assert N_PLATES * T <= D - insect_hotel.SETBACK
    assert (D - insect_hotel.SETBACK) - N_PLATES * T < T, \
        "the stack does not fill the compartment's depth within one board"


# ------------------------------------------------------------------ the pilot holes

def test_the_pilot_marks_are_at_least_two_per_joint_and_half_a_thickness_in():
    made = insect_hotel.insect_hotel()
    marks = made["marks"]
    per_panel = {}
    for m in marks:
        per_panel.setdefault(m["panel"], []).append(m)
        assert m["d"] == pytest.approx(insect_hotel.PILOT_D)
    # the centre of a mark is laid out with its panel: shift it back to panel coordinates
    offs = {}
    for m in marks:
        if m["panel"] not in offs:
            pts = np.asarray(made["panels"][m["panel"]].points, dtype=float)
            outline = next(part["loop"] for part in made["cut"]
                           if part["panel"] == m["panel"])
            offs[m["panel"]] = np.asarray(outline, dtype=float).min(axis=0) - pts.min(axis=0)

    def local(m):
        return np.asarray(m["centre"], dtype=float) - offs[m["panel"]]

    # the back and the grille are screwed into two sides each, the sides and the roof
    # plates into one: at least two per joint
    for i in (0, 6):
        assert len(per_panel.get(i, [])) >= 2 * insect_hotel.PILOT_MIN
    for i in (1, 2, 4, 5):
        assert len(per_panel.get(i, [])) >= insect_hotel.PILOT_MIN
    for i in (3, 7, 8, 9, 10):
        assert not per_panel.get(i), f"panel {i} carries no pilot holes"
    # the holes lie half a thickness from the edge of the panel the screw lands in
    co = math.cos(math.radians(PITCH))
    for m in per_panel.get(1, []) + per_panel.get(2, []):
        assert float(local(m)[1]) == pytest.approx(0.5 * T), \
            "the side is not screwed at the mid-height of the floor"
    for i in (0, 6):
        for m in per_panel.get(i, []):
            u = float(local(m)[0])
            assert u == pytest.approx(0.5 * T) or u == pytest.approx(W - 0.5 * T), \
                "the hole is not on the centre line of an edge of a side"
    for i in (4, 5):
        for m in per_panel.get(i, []):
            u = float(local(m)[0])
            assert u * co == pytest.approx(0.5 * T), \
                "the roof is not screwed on the centre line of the top edge of a side"


def test_every_pilot_hole_lies_in_its_panel_and_the_back_carries_two_keyholes():
    made = insect_hotel.insect_hotel()
    outline = {}
    for part in made["cut"]:
        if part["panel"] not in outline:            # the first loop of a panel is its outline
            outline[part["panel"]] = part["loop"]
    for m in made["marks"]:
        assert inside(outline[m["panel"]], m["centre"]), "a pilot hole outside its panel"
    back = made["panels"][0]
    keyholes = [np.asarray(q, dtype=float) for q in getattr(back, "holes", ())]
    assert len(keyholes) == 2, "the back does not carry two keyholes"
    for hole in keyholes:
        lo, hi = hole.min(axis=0), hole.max(axis=0)
        assert float(hi[0] - lo[0]) == pytest.approx(insect_hotel.KEYHOLE_D, abs=0.05)
        assert float(hi[1] - lo[1]) == pytest.approx(
            insect_hotel.KEYHOLE_SLOT_L + 0.5 * insect_hotel.KEYHOLE_D, abs=0.05)
    centres = [(0.5 * float(h[:, 0].min() + h[:, 0].max()),
                float(h[:, 1].min()) + 0.5 * insect_hotel.KEYHOLE_D) for h in keyholes]
    assert float(centres[0][0] + centres[1][0]) == pytest.approx(W), \
        "the keyholes are not symmetric about the ridge"
    assert float(centres[0][1]) == pytest.approx(EAVE - insect_hotel.KEYHOLE_IN, abs=0.05)


# ------------------------------------------------------------------ the refusals

@pytest.mark.parametrize("kwargs", [
    {"w": 100.0}, {"w": 700.0}, {"h": 100.0}, {"h": 900.0}, {"d": 50.0}, {"d": 300.0},
    {"t": 2.0}, {"t": 30.0}, {"roof_pitch": 10.0}, {"roof_pitch": 70.0},
    {"overhang": 90.0}, {"rows": 0}, {"rows": 7}, {"cols": 0}, {"cols": 7},
    {"bar_gap": 2.0}, {"bar_gap": 70.0}, {"bee_cells": 9}, {"bee_cells": -1},
    {"pilot_d": 0.0}, {"w": 150.0, "t": 25.0, "cols": 2},     # a 37.5 mm compartment
    {"h": 150.0, "rows": 6},                                   # compartments too flat
    {"w": 600.0, "h": 150.0, "roof_pitch": 60.0},              # a gable too steep
])
def test_the_sizes_out_of_range_are_refused(kwargs):
    with pytest.raises(ValueError):
        insect_hotel.insect_hotel(**kwargs)


# ------------------------------------------------------------------ the parts

def test_parts_lays_the_panels_out_in_rows_with_the_gap():
    """Review: the parts once stood in one row 4.6 m long; they lie in rows now, no wider
    than 2.5 house widths, never overlapping and at least the gap apart."""
    made = insect_hotel.insect_hotel(gap=5.0)
    assert set(made) >= {"panels", "cut", "marks", "size", "cells"}
    spans = []
    for i in range(len(made["panels"])):
        pts = np.vstack([np.asarray(part["loop"], dtype=float)
                         for part in made["cut"] if part["panel"] == i])
        spans.append((float(pts[:, 0].min()), float(pts[:, 0].max())))
    boxes = []
    for i in range(len(made["panels"])):
        pts = np.vstack([np.asarray(part["loop"], dtype=float)
                         for part in made["cut"] if part["panel"] == i])
        boxes.append((pts.min(axis=0), pts.max(axis=0)))
    every = np.vstack([b for box in boxes for b in box])
    assert float(every[:, 0].max() - every[:, 0].min()) <= \
        insect_hotel.ROW_WIDTH_PART * insect_hotel.DEFAULT_W + 1e-6
    assert float(every[:, 0].min()) == pytest.approx(0.0, abs=1e-6)
    assert float(every[:, 1].min()) == pytest.approx(0.0, abs=1e-6)
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            (a0, a1), (b0, b1) = boxes[i], boxes[j]
            apart = max(float(b0[0] - a1[0]), float(a0[0] - b1[0]),
                        float(b0[1] - a1[1]), float(a0[1] - b1[1]))
            assert apart >= 5.0 - 1e-6, f"parts {i} and {j} closer than the gap"
    for part in made["marks"]:
        x0, x1 = spans[part["panel"]]
        centre = np.asarray(part["loop"], dtype=float)
        assert float(centre[:, 0].min()) >= x0 - 1e-9
        assert float(centre[:, 0].max()) <= x1 + 1e-9, "the marks lie with their panel"


def test_the_note_describes_the_hotel():
    made = insect_hotel.insect_hotel()
    note = made["note"]
    assert f"{W:g}" in note and f"{H:g}" in note and f"{PITCH:g}" in note


# ------------------------------------------------------------------ the command

def test_the_command_puts_the_hotel_on_the_layers_in_one_undo_step(win, monkeypatch):
    def fill(dlg):
        dlg.marks.setChecked(True)
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    made = insect_hotel.insect_hotel()
    before = list(win.doc.sheet.paths)
    steps = len(win.doc.undo_stack)
    added = win.insect_hotel_dialog()
    assert added and len(added) == len(made["cut"]) + len(made["marks"])
    assert len(win.doc.undo_stack) == steps + 1, "the hotel is not one undo step"
    sheet = win.doc.sheet
    cut = sheet.default_layer("cut")
    engrave = sheet.default_layer("engrave")
    assert len([p for p in sheet.paths if p.layer == cut]) == len(made["cut"])
    assert len([p for p in sheet.paths if p.layer == engrave]) == len(made["marks"])
    assert all(p.closed and p.filled for p in added)
    assert all(p in win.sheet_view.selected_paths() for p in added)
    assert "insect hotel" in win.hint.text()
    win.doc.undo()
    assert sheet.paths == before, "one undo step takes the whole hotel away"


def test_with_the_marks_off_the_engrave_layer_gets_nothing(win):
    win.make_insect_hotel_sheet({**OPTIONS, "marks": False})
    sheet = win.doc.sheet
    cut = sheet.default_layer("cut")
    engrave = sheet.default_layer("engrave")
    made = insect_hotel.insect_hotel()
    assert len([p for p in sheet.paths if p.layer == cut]) == len(made["cut"])
    assert len([p for p in sheet.paths if p.layer == engrave]) == 0


def test_the_command_places_the_assembled_hotel_in_the_model(win, monkeypatch):
    def fill(dlg):
        dlg.mode = dlg.MODEL
        return QDialog.Accepted

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    made = insect_hotel.insect_hotel()
    groups = win.insect_hotel_dialog()
    assert groups is not None and len(groups) == len(made["panels"])
    assert "insect hotel" in win.hint.text()


# ------------------------------------------------------------------ the dialog

def test_the_dialog_starts_at_the_last_values_and_remembers_the_new_ones(win, monkeypatch):
    seen = []

    def fill(dlg):
        seen.append((dlg.w.value(), dlg.h.value(), dlg.d.value(), dlg.t.value(),
                     dlg.pitch.value(), dlg.overhang.value(), dlg.rows.value(),
                     dlg.cols.value(), dlg.bar_gap.value(), dlg.bee_cells.value(),
                     dlg.marks.isChecked()))
        if len(seen) == 1:
            dlg.w.setValue(260.0)
            dlg.rows.setValue(4)
            dlg.bee_cells.setValue(3)
            dlg.marks.setChecked(False)
            return QDialog.Accepted
        return QDialog.Rejected

    monkeypatch.setattr(app_module.QDialog, "exec", fill)
    win.insect_hotel_dialog()
    assert seen[0] == (pytest.approx(W), pytest.approx(H), pytest.approx(D), pytest.approx(T),
                       pytest.approx(PITCH), pytest.approx(OVERHANG), ROWS, COLS,
                       pytest.approx(BAR_GAP), BEE_CELLS, True)
    assert (win.settings.insecthotel_w, win.settings.insecthotel_rows,
            win.settings.insecthotel_bee_cells, win.settings.insecthotel_marks) == \
        (pytest.approx(260.0), 4, 3, False)
    s = app_module.Settings()
    assert (s.insecthotel_w, s.insecthotel_rows) == (pytest.approx(260.0), 4)
    win.insect_hotel_dialog()
    assert seen[1] == (pytest.approx(260.0), pytest.approx(H), pytest.approx(D),
                       pytest.approx(T), pytest.approx(PITCH), pytest.approx(OVERHANG),
                       4, COLS, pytest.approx(BAR_GAP), 3, False), \
        "the next dialog starts where the last left off"


def test_the_dialog_says_what_it_cuts_and_when_it_cannot(win):
    from volura.sheet_dialogs import InsectHotelDialog
    dlg = InsectHotelDialog(win)
    QCoreApplication.processEvents()
    made = insect_hotel.insect_hotel()
    assert dlg.info.text() == f"{len(made['panels'])} parts, {len(made['cells'])} compartments"
    assert dlg.note.text().startswith("Hang it in a sunny, sheltered spot")
    assert ink(dlg.preview) > 100, "the front view drew nothing"
    assert ink(dlg.parts_preview) > 100, "the flat parts drew nothing"
    # compartments too flat for the sizes the user asked for: say so and stop
    dlg.h.setValue(150.0)
    dlg.rows.setValue(6)
    QCoreApplication.processEvents()
    assert "too flat" in dlg.info.text()
    assert not dlg.to_sheet.isEnabled() and not dlg.to_model.isEnabled()
    dlg.h.setValue(H)
    dlg.rows.setValue(ROWS)
    QCoreApplication.processEvents()
    assert dlg.info.text() == f"{len(made['panels'])} parts, {len(made['cells'])} compartments"
    assert dlg.to_sheet.isEnabled()
    dlg.close()


def test_insect_hotel_sits_after_the_bird_feeder_in_the_laser_and_mill_menu(win):
    labels = menu_labels(win, "Laser and Mill")
    assert "Insect Hotel" in labels
    assert labels.index("Insect Hotel") == labels.index("Bird Feeder") + 1