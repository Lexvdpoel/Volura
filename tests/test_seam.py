"""The Z seam of one part: Tools > Seam Position… and what follows from it.

A part can carry the place of its Z seam on its own: `volura.seam` keeps the choice in
`g.meta["seam"]` and mirrors the CuraEngine keys - `z_seam_type`, `z_seam_x`, `z_seam_y`,
`z_seam_relative` - into `g.meta["mesh_settings"]`, the way every per-mesh setting travels, so
they reach CuraEngine as settings of that one mesh (`ops.parts`, `slicer.per_mesh_settings`, the
`-s` flags). A seam at a point is kept relative to the middle of the part, so it moves with the
part; `slicer.place_on_bed` moves it to the bed the way the mesh moves, half a bed on top, because
the engine reads the point in the coordinates of the bed. In the window the choice is made in
Tools > Seam Position…, the view marks the seam of every part that carries one, and Entity Info
shows it.

These tests (Qt offscreen) check the core - the settings of every mode, the point of a face and
what is no wall for it, what moves with the part, what the slice hands the engine - and the window:
the action, the dialog, undo and the Entity Info row. When CuraEngine is there, a cube also slices
with its seam on the wall the point asked for.

Run with:  python -m pytest tests/test_seam.py
"""
import os
import re
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import manifold3d as mf  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtWidgets import (QApplication, QDialog, QDialogButtonBox, QFormLayout,  # noqa: E402
                               QLabel)

import volura.app as app_module  # noqa: E402
from volura import cura_profiles, fileio, ops, seam, slicer  # noqa: E402
from volura.app_dialogs import SeamDialog  # noqa: E402
from volura.brep import Entities  # noqa: E402
from volura.i18n import tr  # noqa: E402
from volura.model import Document  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

ENGINE, RESOURCES = slicer.find_engine(), slicer.find_resources()
needs_engine = pytest.mark.skipif(
    ENGINE is None or RESOURCES is None or slicer.engine_problem(ENGINE) is not None,
    reason="no CuraEngine that runs here (tools/fetch_curaengine.py; Linux: glibc 2.38+)")


@pytest.fixture()
def win(monkeypatch, tmp_path):
    """A window that logs and autosaves into the folder of the test."""
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    monkeypatch.setattr(app_module, "autosave_path", lambda: str(tmp_path / "autosave.volura"))
    w = app_module.MainWindow()
    w.doc.dirty = False
    yield w
    w.doc.dirty = False
    w.close()


def box(win, name="cube", size=20.0, at=(0.0, 0.0, 0.0)):
    """A closed cube of `size` mm with its corner in `at`, as its own group."""
    man = mf.Manifold.cube((size, size, size)).translate(at)
    return ops.group_from_manifold(win.doc, man, "#cccccc", name)


def select(win, *groups):
    win.doc.set_selection([("g", g.id, g.id) for g in groups])
    win.doc.notify()


def face_of(g, n):
    """The id of the face of `g` whose outward normal points along `n`."""
    n = np.asarray(n, dtype=float)
    for fid, face in g.ents.F.items():
        if np.allclose(np.asarray(face.normal, dtype=float), n, atol=1e-6):
            return fid
    raise AssertionError(f"no face pointing along {n}")


def seam_row(win):
    """The value of the Seam row of Entity Info, or None when the panel shows no such row."""
    labels = win.info.body.findChildren(QLabel)
    for form in win.info.body.findChildren(QFormLayout):   # the main form and the nested sections
        for w in labels:
            lab = form.labelForField(w)
            if lab is not None and lab.text() == tr("Seam"):
                return w.text()
    return None


def clean(text):
    return text.replace("&", "").replace("…", "")


def menu_labels(menu):
    return [a.text().replace("&", "") for a in menu.actions() if not a.isSeparator()]


def submenu(win, title):
    """The menu of the window, however deep, that carries this title."""
    from PySide6.QtWidgets import QMenu
    for menu in win.menuBar().findChildren(QMenu):
        if clean(menu.title()) == title:
            return menu
    raise AssertionError(f"no menu named {title}")


def wall_loops(text, layer):
    """The extrusion loops of one layer of a G-code, as (first point, last point) in mm."""
    out, cur, in_layer, z = [], [], False, 0.0
    pos = (0.0, 0.0)

    def flush():
        if len(cur) > 3:
            out.append((cur[0], cur[-1]))

    for line in text.splitlines():
        if line.startswith(";LAYER:"):
            if in_layer and z == layer:
                flush()
            in_layer, cur = line[7:].strip() == str(layer), []
            continue
        code = line.split(";", 1)[0].strip()
        m = re.match(r"^G[01]\b", code)
        if not (in_layer and m):
            continue
        mx = re.search(r"\bX(-?[\d.]+)", code)
        my = re.search(r"\bY(-?[\d.]+)", code)
        mz = re.search(r"\bZ(-?[\d.]+)", code)
        if mz:
            z = float(mz.group(1))
        x = float(mx.group(1)) if mx else pos[0]
        y = float(my.group(1)) if my else pos[1]
        pos = (x, y)
        if re.search(r"\bE[\d.]", code):
            cur.append(pos)
        elif cur:
            flush()
            cur = []
    if in_layer and z == layer:
        flush()
    return out


# ----------------------------------------------------------------------- the core

def test_the_settings_of_every_mode_are_the_ones_of_the_slice_dialog():
    from volura.slice_dialog import SEAMS
    kinds = {"sharpest": "sharpest_corner", "back": "back", "random": "random",
             "shortest": "shortest"}
    for mode, kind in kinds.items():
        extra = next(e for _label, k, e in SEAMS if k == kind)
        assert seam.settings_for(mode) == {"z_seam_type": kind, **extra}
    assert seam.settings_for("profile") == {}
    assert seam.settings_for("point", (3.0, 4.0)) == {"z_seam_type": "back", "z_seam_x": 3.0,
                                                      "z_seam_y": 4.0, "z_seam_relative": False}


def test_the_labels_are_the_ones_of_the_slice_dialog_and_the_face_adds_one():
    from volura.slice_dialog import SEAMS
    assert seam.MODES == ("profile", "sharpest", "back", "random", "shortest", "point")
    assert seam.label_of("profile") == SEAMS[0][0]
    assert seam.label_of("sharpest") == SEAMS[1][0]
    assert seam.label_of("back") == SEAMS[2][0]
    assert seam.label_of("random") == SEAMS[3][0]
    assert seam.label_of("shortest") == SEAMS[4][0]
    assert seam.label_of("point") == "At the selected face"


def test_a_mode_that_is_not_there_and_a_point_without_a_point_are_refused():
    doc = Document()
    g = ops.group_from_manifold(doc, mf.Manifold.cube((20.0, 20.0, 20.0)), "#cccccc", "Box")
    with pytest.raises(ValueError):
        seam.settings_for("point")
    with pytest.raises(ValueError):
        seam.settings_for("somewhere")
    with pytest.raises(ValueError):
        seam.set_seam(g, "somewhere")
    with pytest.raises(ValueError):
        seam.set_seam(g, "point")
    assert g.meta == {}, "a refusal wrote something on the part"


def test_a_seam_round_trips_and_moves_with_its_part():
    doc = Document()
    g = ops.group_from_manifold(doc, mf.Manifold.cube((20.0, 20.0, 20.0)), "#cccccc", "Box")
    seam.set_seam(g, "point", (21.0, 10.0))
    assert seam.seam_of(g) == ("point", (21.0, 10.0))
    assert g.meta["seam"] == {"mode": "point", "point": [11.0, 0.0]}, \
        "the point is kept relative to the middle of the part, so it moves with it"
    g.ents = Entities.from_manifold(g.ents.to_manifold().translate((100.0, 0.0, 0.0)))
    assert np.allclose(seam.seam_of(g)[1], (121.0, 10.0)), "the seam stayed behind"
    assert g.meta["mesh_settings"]["z_seam_x"] == 11.0, "the engine settings are relative too"


def test_other_settings_of_the_part_stay_when_the_seam_changes():
    doc = Document()
    g = ops.group_from_manifold(doc, mf.Manifold.cube((20.0, 20.0, 20.0)), "#cccccc", "Box")
    g.meta["mesh_settings"] = {"material_flow": 105.0}
    seam.set_seam(g, "sharpest")
    assert g.meta["mesh_settings"]["z_seam_type"] == "sharpest_corner"
    assert g.meta["mesh_settings"]["material_flow"] == 105.0
    seam.set_seam(g, "back")
    assert "z_seam_corner" not in g.meta["mesh_settings"], "the key of the mode before stays"
    seam.set_seam(g, "profile")
    assert g.meta["mesh_settings"] == {"material_flow": 105.0}
    assert "seam" not in g.meta
    assert seam.seam_of(g) == ("profile", None)


def test_a_part_with_only_a_seam_leaves_no_empty_dict():
    doc = Document()
    g = ops.group_from_manifold(doc, mf.Manifold.cube((20.0, 20.0, 20.0)), "#cccccc", "Box")
    seam.set_seam(g, "back")
    assert g.meta["mesh_settings"]["z_seam_type"] == "back"
    seam.set_seam(g, "profile")
    assert "mesh_settings" not in g.meta, "an empty dict is not 'no settings'"
    assert "seam" not in g.meta


def test_a_broken_seam_in_the_meta_reads_as_no_seam():
    doc = Document()
    g = ops.group_from_manifold(doc, mf.Manifold.cube((20.0, 20.0, 20.0)), "#cccccc", "Box")
    for meta in ({}, None, {"seam": "broken"}, {"seam": {"mode": "somewhere"}},
                 {"seam": {"mode": "point", "point": [1.0]}},
                 {"seam": {"mode": "point", "point": ["a", "b"]}},
                 {"mesh_settings": "broken"}):
        g.meta = meta
        assert seam.seam_of(g) == ("profile", None), meta
        seam.set_seam(g, "back")          # and a new seam replaces whatever was there
        assert g.meta["mesh_settings"]["z_seam_type"] == "back", meta


def test_a_seam_travels_through_a_file(tmp_path):
    doc = Document()
    g = ops.group_from_manifold(doc, mf.Manifold.cube((20.0, 20.0, 20.0)), "#cccccc", "Box")
    seam.set_seam(g, "point", (21.0, 10.0))
    path = str(tmp_path / "seam.volura")
    fileio.save_document(doc, path)
    doc2 = Document()
    fileio.load_document(doc2, path)
    g2 = doc2.group(g.id)
    assert seam.seam_of(g2) == ("point", (21.0, 10.0)), "the seam did not travel"
    assert g2.meta["mesh_settings"]["z_seam_x"] == 11.0, "the engine settings did not travel"


def test_settings_at_moves_the_point_of_the_part_to_the_middle():
    s = {"z_seam_type": "back", "z_seam_x": 1.0, "z_seam_y": 2.0, "z_seam_relative": False}
    out = seam.settings_at(s, (10.0, 20.0))
    assert (out["z_seam_x"], out["z_seam_y"]) == (11.0, 22.0)
    assert s["z_seam_x"] == 1.0, "the settings of the part changed"
    assert seam.settings_at({"material_flow": 100.0}, (0.0, 0.0)) == {"material_flow": 100.0}
    assert seam.settings_at(None, (0.0, 0.0)) is None


def test_the_point_of_a_side_face_stands_a_millimetre_out_of_it():
    doc = Document()
    g = ops.group_from_manifold(doc, mf.Manifold.cube((20.0, 20.0, 20.0)), "#cccccc", "Box")
    x, y = seam.point_from_face(g.ents, face_of(g, (1.0, 0.0, 0.0)))
    assert (x, y) == (21.0, 10.0), "the +X face stands at x = 20, its middle at y = 10"
    x, y = seam.point_from_face(g.ents, face_of(g, (0.0, -1.0, 0.0)))
    assert (x, y) == (10.0, -1.0)


def test_a_lid_and_a_face_that_is_not_there_are_no_walls():
    doc = Document()
    g = ops.group_from_manifold(doc, mf.Manifold.cube((20.0, 20.0, 20.0)), "#cccccc", "Box")
    for fid in (face_of(g, (0.0, 0.0, 1.0)), face_of(g, (0.0, 0.0, -1.0)), 10 ** 6):
        with pytest.raises(ValueError) as exc:
            seam.point_from_face(g.ents, fid)
        assert "side face" in str(exc.value)


def test_a_face_that_tips_over_is_no_wall_and_a_steep_one_is():
    """A face whose normal lies within 30 degrees of vertical is a lid or a floor; a steeper one
    is a wall the seam can run up."""
    doc = Document()
    for angle, is_wall in ((20.0, False), (40.0, True)):
        g = ops.group_from_manifold(doc, mf.Manifold.cube((20.0, 20.0, 20.0)).rotate([0.0, angle, 0.0]),
                                    "#cccccc", "Tilted")
        # the face that tipped over: the one whose normal is most vertical
        fid = max(g.ents.F, key=lambda f: abs(float(np.asarray(g.ents.F[f].normal)[2])))
        if is_wall:
            seam.point_from_face(g.ents, fid)
        else:
            with pytest.raises(ValueError):
                seam.point_from_face(g.ents, fid)


def test_place_on_bed_moves_the_seam_point_with_the_part():
    m = mf.Manifold.cube((10.0, 10.0, 10.0)).translate((100.0, 50.0, 5.0)).to_mesh()
    v, t = np.asarray(m.vert_properties)[:, :3], np.asarray(m.tri_verts)
    own = {"z_seam_type": "back", "z_seam_x": 105.0, "z_seam_y": 55.0, "z_seam_relative": False}
    # the middle of the part lands on the middle of the bed, and the engine reads the point in the
    # coordinates of the bed: the seam moves half a bed further than the mesh
    placed = slicer.place_on_bed([(v, t, 0, own)],
                                 {"machine_width": 235.0, "machine_depth": 235.0})
    assert placed[0][3]["z_seam_x"] == pytest.approx(117.5)
    assert placed[0][3]["z_seam_y"] == pytest.approx(117.5)
    assert placed[0][3]["z_seam_type"] == "back"
    # a relative point belongs to the object itself and does not move
    rel = {"z_seam_type": "back", "z_seam_x": 1.0, "z_seam_y": 2.0, "z_seam_relative": True}
    placed = slicer.place_on_bed([(v, t, 0, rel)], {"machine_width": 235.0, "machine_depth": 235.0})
    assert (placed[0][3]["z_seam_x"], placed[0][3]["z_seam_y"]) == (1.0, 2.0)
    # a part without a seam keeps its settings as they are
    placed = slicer.place_on_bed([(v, t, 0, {"material_flow": 100.0})], {})
    assert placed[0][3] == {"material_flow": 100.0}
    # with the origin in the middle of the bed the seam moves with the mesh alone
    placed = slicer.place_on_bed([(v, t, 0, own)], {"machine_center_is_zero": True})
    assert (placed[0][3]["z_seam_x"], placed[0][3]["z_seam_y"]) == (0.0, 0.0)
    # a mesh without settings of its own travels as before
    placed = slicer.place_on_bed([(v, t, 0)], {})
    assert len(placed[0]) == 3


# ----------------------------------------------------------------------- the window

def test_the_action_sits_under_tools_and_wants_one_part(win):
    tools = submenu(win, "Tools")
    assert win.a_seam.text() in menu_labels(tools), menu_labels(tools)
    g = box(win)
    other = box(win, "other", at=(30.0, 0.0, 0.0))
    win.doc.set_selection([])
    win.doc.notify()
    assert not win.a_seam.isEnabled()
    select(win, g)
    assert win.a_seam.isEnabled()
    select(win, g, other)
    assert not win.a_seam.isEnabled(), "two parts do not say which one the seam was meant for"
    fid = face_of(g, (1.0, 0.0, 0.0))
    win.doc.set_selection([("f", g.id, fid)])
    win.doc.notify()
    assert win.a_seam.isEnabled(), "the part of the selected face is one part"


def test_the_seam_action_is_in_the_right_click_menu_of_one_part(win):
    g = box(win)
    other = box(win, "other", at=(30.0, 0.0, 0.0))
    select(win, g)
    assert win.a_seam in win.build_context_menu().actions()
    select(win, g, other)
    assert win.a_seam not in win.build_context_menu().actions()


def test_the_dialog_refuses_no_selection_and_a_locked_part(win):
    g = box(win)
    win.doc.set_selection([])
    win.doc.notify()
    assert win.seam_position_dialog() is None
    assert "one part" in win.hint.text(), win.hint.text()
    g.locked = True
    select(win, g)
    assert win.seam_position_dialog() is None
    assert "locked" in win.hint.text().lower(), win.hint.text()


def test_the_dialog_starts_at_the_seam_of_the_part_and_stores_the_new_one(win, monkeypatch):
    g = box(win)
    select(win, g)
    seam.set_seam(g, "back")
    seen = {}

    def accept(dlg):
        seen["start"] = dlg.picked_mode()
        dlg.modes.setCurrentIndex(dlg.modes.findData("sharpest"))
        return QDialog.Accepted

    monkeypatch.setattr(QDialog, "exec", accept)
    assert win.seam_position_dialog() is g
    assert seen["start"] == "back", "the dialog does not start at what the part carries"
    assert seam.seam_of(g) == ("sharpest", None)
    assert g.meta["mesh_settings"]["z_seam_type"] == "sharpest_corner"
    assert win.hint.text() == "Seam of cube: Sharpest corner.", win.hint.text()


def test_the_dialog_offers_the_selected_face_and_stores_its_point(win, monkeypatch):
    g = box(win)
    fid = face_of(g, (1.0, 0.0, 0.0))
    win.doc.set_selection([("f", g.id, fid)])
    win.doc.notify()
    seen = {}

    def accept(dlg):
        dlg.modes.setCurrentIndex(dlg.modes.findData("point"))
        seen["point"] = dlg.picked_point()
        return QDialog.Accepted

    monkeypatch.setattr(QDialog, "exec", accept)
    assert win.seam_position_dialog() is g
    assert seen["point"] == (21.0, 10.0), seen
    mode, point = seam.seam_of(g)
    assert mode == "point" and np.allclose(point, (21.0, 10.0))
    assert g.meta["mesh_settings"]["z_seam_x"] == pytest.approx(11.0), \
        "the point is kept relative to the middle of the part"
    assert win.hint.text() == f"Seam of cube: {tr('At the selected face')}.", win.hint.text()


def test_the_dialog_waits_for_a_side_face_for_a_seam_at_a_point(win):
    dlg = SeamDialog(win, "profile", None)
    dlg.modes.setCurrentIndex(dlg.modes.findData("point"))
    assert not dlg.bb.button(QDialogButtonBox.Ok).isEnabled()
    assert dlg.info.text() == tr("First select one side face of the part.")
    dlg.close()
    dlg = SeamDialog(win, "profile", (21.0, 10.0))
    dlg.modes.setCurrentIndex(dlg.modes.findData("point"))
    assert dlg.bb.button(QDialogButtonBox.Ok).isEnabled()
    assert dlg.info.text() == tr("The seam runs up the side of the selected face.")
    assert dlg.picked_mode() == "point" and dlg.picked_point() == (21.0, 10.0)
    dlg.modes.setCurrentIndex(dlg.modes.findData("back"))
    assert dlg.picked_point() is None, "a mode without a point carries no point"
    dlg.close()


def test_a_lid_face_is_no_wall_for_the_seam(win):
    g = box(win)
    fid = face_of(g, (0.0, 0.0, 1.0))
    win.doc.set_selection([("f", g.id, fid)])
    win.doc.notify()
    assert win._seam_point(g) is None, "a seam cannot run up a lid"


def test_one_undo_takes_the_seam_back(win):
    g = box(win)
    select(win, g)
    win._apply_seam(g, "back", None)
    assert seam.seam_of(g) == ("back", None)
    assert win.doc.undo_stack, "a seam was stored without a checkpoint"
    win.undo()
    assert seam.seam_of(g) == ("profile", None), "undo left the seam behind"
    assert "mesh_settings" not in g.meta


def test_entity_info_shows_the_seam_of_the_part(win):
    g = box(win)
    select(win, g)
    assert seam_row(win) == tr("Profile")
    seam.set_seam(g, "sharpest")
    win.info.refresh()
    assert seam_row(win) == tr("Sharpest corner")
    seam.set_seam(g, "point", (21.0, 10.0))
    win.info.refresh()
    assert seam_row(win) == tr("At the selected face")


# ----------------------------------------------------------------------- the slice

@needs_engine
def test_a_seam_at_a_point_slices_on_the_wall_of_that_face(tmp_path):
    """A cube whose seam point stands out of its +X face prints with the seam on that wall, and one
    whose point stands out of its -X face with the seam there: the point travels with the part to
    the bed, and the engine puts the seam on the wall nearest to it."""
    printer = cura_profiles.Library(RESOURCES).printer("creality_ender3")
    st = printer.stacks(printer.default_variant(), printer.default_material(), "standard",
                        {"infill_sparse_density": 0.0, "wall_line_count": 2,
                         "adhesion_type": "skirt", "skirt_line_count": 0})
    mm = mf.Manifold.cube((20.0, 20.0, 20.0)).to_mesh()
    v, t = np.asarray(mm.vert_properties)[:, :3], np.asarray(mm.tri_verts)
    # the middle of the cube (10, 10) lands on the middle of the bed (117.5, 117.5), so the +X
    # wall stands at x = 127.5 and the -X wall at x = 107.5, both at y = 117.5
    def seam_at(x):
        return slicer.per_mesh_settings(st, {"z_seam_type": "back", "z_seam_x": x,
                                             "z_seam_y": 10.0, "z_seam_relative": False})
    for x, wall in ((21.0, 127.5), (-1.0, 107.5)):
        own = seam_at(x)
        assert own["z_seam_x"] == x, "the seam point did not survive per_mesh_settings"
        out = tmp_path / f"seam_{x:g}.gcode"
        slicer.slice_meshes(st, [(v, t, 0, own)], str(out))
        text = out.read_text(encoding="utf-8", errors="replace")
        ends = [end for _first, end in wall_loops(text, 50)]
        assert any(abs(ex - wall) < 1.0 and abs(ey - 117.5) < 0.1 for ex, ey in ends), \
            f"no wall of layer 50 ends at the seam of x = {x}: {ends}"
    # a cube that asks nothing does not put its seam on either wall
    out = tmp_path / "plain.gcode"
    slicer.slice_meshes(st, [(v, t, 0, {})], str(out))
    ends = [end for _first, end in
            wall_loops(out.read_text(encoding="utf-8", errors="replace"), 50)]
    assert not any(abs(ex - 127.5) < 1.0 and abs(ey - 117.5) < 0.1 for ex, ey in ends), \
        f"the plain cube has its seam on the +X wall too: {ends}"



def test_the_seam_point_reaches_the_engine_where_the_face_is(win):
    """The whole way a picked face goes: the dialog keeps the point relative to the middle of the
    part, and the meshes the window hands to the slicer carry it in model coordinates again - on
    a cube that stands away from the origin, and after it has been moved."""
    g = box(win, at=(50.0, 30.0, 0.0))
    seam.set_seam(g, "point", seam.point_from_face(g.ents, face_of(g, (1.0, 0.0, 0.0))))
    g.ents = Entities.from_manifold(g.ents.to_manifold().translate((15.0, -5.0, 0.0)))

    class Plan:                          # one extruder, nothing painted
        depth = 1.0

        @staticmethod
        def extruder(_color):
            return 0

    printer = cura_profiles.Library(RESOURCES).printer("creality_ender3") if RESOURCES else None
    if printer is None:
        pytest.skip("no Cura resources")
    st = printer.stacks(printer.default_variant(), printer.default_material(), "standard", {})
    part_list = ops.parts(win.doc)
    meshes = win._plate_meshes(st, part_list, Plan(), [], lambda *_a: None)[0]
    own = meshes[0][3]
    # the +X face of the moved cube stands at x = 50 + 20 + 15 = 85, its middle at y = 30 + 10 - 5
    assert own["z_seam_x"] == pytest.approx(86.0) and own["z_seam_y"] == pytest.approx(35.0), own

if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))