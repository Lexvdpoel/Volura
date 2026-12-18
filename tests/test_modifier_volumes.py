"""Modifier volumes: a box that gives the parts inside it their own slice settings.

A group with `g.meta["role"] == "modifier"` is no printed part but a volume whose own per-mesh
settings (its Slice Settings in Entity Info, `g.meta["mesh_settings"]`) replace those of every
printed mesh where they overlap - CuraEngine's `infill_mesh`, the way a spot around a screw hole
gets 100 % infill while the rest of the part stays sparse. `ops.role_parts` gives those volumes
with the settings of their role above their own (see `ops.ROLE_SETTINGS`), `ops.parts` and the
exports leave them out and 3D Printing > Add Modifier Volume puts a cube of 20 mm in the model
that starts at 100 % infill.

These tests (Qt offscreen) mirror tests/test_support_roles.py: the role in the model and in a saved
file, `role_parts` and `parts`, the command, the Role row and the note of Entity Info, the colour of
the view and - when CuraEngine is there - what the engine is asked for and that a modifier over
half a cube with sparse infill lays more plastic than the same cube alone. The helpers `block`,
`add` and the slice plumbing are copied from tests/test_support_roles.py.

Run with:  python -m pytest tests/test_modifier_volumes.py
"""
import os
import re
import subprocess
import sys
import time

import manifold3d as mf
import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest  # noqa: E402
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox,  # noqa: E402
                               QDoubleSpinBox, QLabel)

import volura.app as app_module  # noqa: E402
from volura import fileio, ops, slicer, theme  # noqa: E402
from volura.i18n import tr  # noqa: E402
from volura.model import Document  # noqa: E402
from volura.settings import qsettings  # noqa: E402
from volura.tray import TraySection  # noqa: E402
from volura.viewport import ROLE_ALPHA  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

ENGINE, RESOURCES = slicer.find_engine(), slicer.find_resources()
needs_engine = pytest.mark.skipif(
    ENGINE is None or RESOURCES is None or slicer.engine_problem(ENGINE) is not None,
    reason="no CuraEngine that runs here (tools/fetch_curaengine.py; Linux: glibc 2.38+)")

#: every setting and checkable action a test of this file relies on, so no test follows what
#: another one left behind in the settings
SETTING_KEYS = ("bed_size", "current_color", "show_overhangs", "show_thin_walls",
                "show_tight_fits", "overhang_limit", "min_wall", "screw_hole_clearance")

#: the cube the command puts in the model
CUBE = ops.SUPPORT_VOLUME_MM


@pytest.fixture()
def win(monkeypatch, tmp_path):
    """A window that logs into the folder of the test, on a bed of its own, with the views off."""
    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    monkeypatch.setattr(app_module, "autosave_path", lambda: str(tmp_path / "autosave.volura"))
    q = qsettings()
    saved = {k: q.value(k) for k in SETTING_KEYS}
    w = app_module.MainWindow()
    w.settings.bed_size = (200.0, 200.0, 250.0)
    w.settings.current_color = "#cccccc"
    w.settings.show_overhangs = False
    w.settings.show_thin_walls = False
    w.settings.show_tight_fits = False
    w.settings.overhang_limit = 45
    w.settings.min_wall = 0.8
    w.settings.screw_hole_clearance = 0.2
    for a in (w.a_overhangs, w.a_thin_walls, w.a_tight_fits):
        a.setChecked(False)                 # trigger() would otherwise switch them off
    w.doc.dirty = False
    yield w
    w.doc.dirty = False
    w.close()
    for k, v in saved.items():
        if v is None:
            q.remove(k)
        else:
            q.setValue(k, v)
    q.sync()


# ------------------------------------------------------------------------- the model

def cube_man(size=20.0, at=(0.0, 0.0, 0.0)):
    return mf.Manifold.cube((size, size, size)).translate(at)


def box_man(size=(20.0, 20.0, 20.0), at=(0.0, 0.0, 0.0)):
    return mf.Manifold.cube(size).translate(at)


def add(doc, shape, name, role=None, color="#cccccc"):
    """A group of a manifold with a role when it is no printed part."""
    g = ops.group_from_manifold(doc, shape, color, name)
    if role:
        ops.set_group_role(g, role)
    doc.notify()
    return g


# ------------------------------------------------------------------------- the window

def select(win, *items):
    win.doc.set_selection(list(items))
    win.info.refresh()


def pump_until(predicate, timeout_ms=60000):
    deadline = time.monotonic() + timeout_ms / 1000.0
    while not predicate() and time.monotonic() < deadline:
        _app.processEvents()
        time.sleep(0.005)
    return predicate()


def clean(text):
    return text.replace("&", "").replace("…", "").strip()


def labels_of(menu):
    return [clean(a.text()) for a in menu.actions() if not a.isSeparator()]


def role_combo(win):
    """The Role row of Entity Info."""
    for box in win.info.body.findChildren(QComboBox):
        if {box.itemData(i) for i in range(box.count())} == set(ops.ROLES):
            return box
    raise AssertionError("Entity Info shows no Role row")


def drawn(win, ents):
    """The render data the model pass makes for `ents`, with the role of its group applied."""
    win.view._overhang_ctx = win.view._overhang_context()
    for _ctx, e, _g, rc, _mats in win.view._draw_contexts(False):
        if e is ents:
            return rc
    raise AssertionError("the view draws no data for this geometry")


def painted_colour(win, ents, colour):
    """True when the view draws every face of `ents` in `colour`, at both sides."""
    rgb = np.array(theme.rgb(colour), dtype=np.float32)
    rc = drawn(win, ents)
    return bool(np.all(np.isclose(rc["front"][:, :3], rgb))
                and np.all(np.isclose(rc["back"][:, :3], rgb)))


def slice_section(win):
    """The collapsible Slice Settings section of Entity Info."""
    return next((s for s in win.info.body.findChildren(TraySection)
                 if s.title.startswith("Slice Settings")), None)


# --------------------------------------------------------------- the role in the model

def test_the_modifier_role_round_trips_through_set_and_get():
    doc = Document()
    g = add(doc, cube_man(), "solid")
    assert ops.group_role(g) == ops.ROLE_PART
    ops.set_group_role(g, ops.ROLE_MODIFIER)
    assert g.meta["role"] == "modifier" and ops.group_role(g) == ops.ROLE_MODIFIER
    ops.set_group_role(g, ops.ROLE_PART)
    assert "role" not in g.meta, "back to a printed part means no key at all"
    assert ops.group_role(g) == ops.ROLE_PART


def test_the_modifier_role_travels_through_a_saved_file(tmp_path):
    doc = Document()
    add(doc, cube_man(), "part")
    add(doc, cube_man(at=(100.0, 0.0, 0.0)), "solid", ops.ROLE_MODIFIER)
    path = str(tmp_path / "modifier.volura")
    fileio.save_document(doc, path)
    other = Document()
    fileio.load_document(other, path)
    assert {g.name: ops.group_role(g) for g in other.groups} == {
        "part": ops.ROLE_PART, "solid": ops.ROLE_MODIFIER}
    assert [p.name for p in ops.parts(other)] == ["part"]
    assert [p.name for p in ops.role_parts(other)] == ["solid"]


# ------------------------------------------------------------- parts and role_parts

def test_role_parts_gives_the_modifier_the_settings_of_its_role_above_its_own():
    doc = Document()
    g = add(doc, cube_man(), "solid", ops.ROLE_MODIFIER)
    g.meta["mesh_settings"] = {"infill_sparse_density": 80}
    part = ops.role_parts(doc)[0]
    assert part.role == ops.ROLE_MODIFIER
    assert part.mesh_settings == {"infill_sparse_density": 80, "infill_mesh": True}


def test_the_role_key_wins_over_an_infill_mesh_of_its_own():
    doc = Document()
    g = add(doc, cube_man(), "solid", ops.ROLE_MODIFIER)
    g.meta["mesh_settings"] = {"infill_mesh": False, "infill_sparse_density": 100}
    part = ops.role_parts(doc)[0]
    assert part.mesh_settings == {"infill_mesh": True, "infill_sparse_density": 100}


def test_parts_and_print_check_make_nothing_of_a_modifier():
    doc = Document()
    add(doc, cube_man(), "part")
    add(doc, cube_man(at=(100.0, 0.0, 0.0)), "solid", ops.ROLE_MODIFIER)
    assert [p.name for p in ops.parts(doc)] == ["part"]
    msgs = ops.check_parts(ops.parts(doc), (200.0, 200.0, 250.0), 45)
    assert [m for m in msgs if m[0] in ("error", "warning")] == [], msgs


# ------------------------------------------------------------- the command

def test_the_command_is_in_the_print_tools_menu(win):
    labels = labels_of(win.print_tools_menu)
    assert labels[labels.index("Add Support Enforcer") + 1] == "Add Modifier Volume"
    assert labels[labels.index("Add Modifier Volume") + 1] == "Elephant Foot Chamfer"


def test_add_modifier_volume_adds_one_solid_cube_of_20_mm(win):
    groups = len(win.doc.groups)
    win.a_modifier_volume.trigger()
    assert len(win.doc.groups) == groups + 1, "more than one group"
    g = win.doc.groups[-1]
    assert ops.group_role(g) == ops.ROLE_MODIFIER
    assert np.allclose(g.bbox(), [[90.0, 90.0, 0.0], [110.0, 110.0, CUBE]])
    assert g.name.startswith(f"{tr('Modifier volume')} "), g.name
    assert [grp.id for grp in win.doc.selected_groups()] == [g.id], "it cannot be moved at once"
    assert ops.own_mesh_settings(g.meta) == {"infill_sparse_density": 100}, "no useful start"
    assert [p.name for p in ops.parts(win.doc)] == [], "a lone modifier is no printed part"
    volumes = ops.role_parts(win.doc)
    assert len(volumes) == 1 and volumes[0].role == ops.ROLE_MODIFIER
    assert volumes[0].mesh_settings == {"infill_sparse_density": 100, "infill_mesh": True}


def test_a_modifier_command_is_one_undo_step(win):
    groups = len(win.doc.groups)
    win.a_modifier_volume.trigger()
    win.doc.undo()
    assert len(win.doc.groups) == groups
    assert ops.role_parts(win.doc) == []
    win.doc.redo()
    assert len(win.doc.groups) == groups + 1
    assert ops.group_role(win.doc.groups[-1]) == ops.ROLE_MODIFIER


# ---------------------------------------------------------------------------- Entity Info

def test_entity_info_offers_the_modifier_role(win):
    part = add(win.doc, cube_man(), "part")
    select(win, ("g", part.id, part.id))
    box = role_combo(win)
    assert [box.itemData(i) for i in range(box.count())] == list(ops.ROLES)
    assert tr("Modifier volume") in [box.itemText(i) for i in range(box.count())]


def test_entity_info_shows_the_slice_settings_and_the_note_of_a_modifier(win):
    solid = add(win.doc, cube_man(), "solid", ops.ROLE_MODIFIER)
    solid.meta["mesh_settings"] = {"infill_sparse_density": 100}
    select(win, ("g", solid.id, solid.id))
    assert role_combo(win).currentData() == ops.ROLE_MODIFIER
    assert tr("Not printed: the parts inside it slice with its Slice Settings.") in \
        [lab.text() for lab in win.info.body.findChildren(QLabel)]
    section = slice_section(win)
    assert section is not None, "a modifier shows no Slice Settings section"
    checks = {c.text(): c for c in section.body.findChildren(QCheckBox)}
    assert tr("Infill") in checks and checks[tr("Infill")].isChecked(), \
        "the 100 % infill of the cube is not shown as set"
    spins = [s for s in section.body.findChildren(QDoubleSpinBox)
             if s.value() == 100.0 and s.isEnabled()]
    assert spins, "no enabled infill field shows the 100"
    part = add(win.doc, cube_man(at=(100.0, 0.0, 0.0)), "part")
    select(win, ("g", part.id, part.id))
    assert tr("Not printed: the parts inside it slice with its Slice Settings.") not in \
        [lab.text() for lab in win.info.body.findChildren(QLabel)], "a part got the note too"


def test_picking_the_modifier_role_in_entity_info_lands_in_the_model(win):
    part = add(win.doc, cube_man(), "part")
    select(win, ("g", part.id, part.id))
    box = role_combo(win)
    box.setCurrentIndex(box.findData(ops.ROLE_MODIFIER))
    _app.processEvents()
    assert ops.group_role(part) == ops.ROLE_MODIFIER
    win.doc.undo()
    assert ops.group_role(part) == ops.ROLE_PART


# ---------------------------------------------------------------------------- the view

def test_the_view_draws_a_modifier_see_through_in_its_own_colour(win):
    solid = add(win.doc, cube_man(), "solid", ops.ROLE_MODIFIER)
    part = add(win.doc, cube_man(at=(100.0, 0.0, 0.0)), "part")
    assert painted_colour(win, solid.ents, "modifier")
    assert not painted_colour(win, part.ents, "modifier"), "the part was painted too"
    assert 0 < ROLE_ALPHA < 1, "a modifier volume is never solid"


# ---------------------------------------------------------------- exports

def test_no_export_carries_a_modifier(win, tmp_path):
    add(win.doc, cube_man(), "part")
    add(win.doc, cube_man(at=(100.0, 0.0, 0.0)), "solid", ops.ROLE_MODIFIER)
    parts = win.export_objects()
    assert [p.name for p in parts] == ["part"]
    obj = str(tmp_path / "model.obj")
    fileio.export_obj(obj, parts)
    with open(obj, encoding="utf-8") as fh:
        text = fh.read()
    assert len(re.findall(r"^v ", text, re.M)) == 8, "the modifier travelled with the part"
    assert len(re.findall(r"^f ", text, re.M)) == 12, "the modifier travelled with the part"
    import zipfile
    path = str(tmp_path / "model.3mf")
    fileio.export_3mf(path, parts, win.doc.materials)
    with zipfile.ZipFile(path) as zf:
        model = zf.read("3D/3dmodel.model").decode("utf-8")
    assert model.count("<triangle ") == 12, "the modifier travelled with the part"


# --------------------------------------------------------------------- with CuraEngine

def ender3(user=None):
    from volura import cura_profiles
    printer = cura_profiles.Library(RESOURCES).printer("creality_ender3")
    return printer.stacks(printer.default_variant(), printer.default_material(), "standard",
                          dict(user or {}))


def mesh_of(p, stacks):
    """(verts, tris, extruder, own settings) of a part, the way the window builds them."""
    mm = p.manifold.to_mesh()
    return (np.asarray(mm.vert_properties)[:, :3], np.asarray(mm.tri_verts), 0,
            slicer.per_mesh_settings(stacks, p.mesh_settings))


def slice_with_roles(doc, stacks, out_path, capture=None):
    """The G-code of `doc` sliced the way the window does: its parts, its support volumes beside
    them on the command line."""
    swap = capture is not None
    if swap:
        real, slicer.subprocess = slicer.subprocess, capture
    try:
        slicer.slice_meshes(stacks, [mesh_of(p, stacks) for p in ops.parts(doc)], str(out_path),
                            helpers=[mesh_of(p, stacks) for p in ops.role_parts(doc)])
    finally:
        if swap:
            slicer.subprocess = real
    with open(str(out_path), encoding="utf-8", errors="replace") as fh:
        return fh.read()


class CommandLine:
    """`subprocess` with its `Popen` wrapped, so a test reads the arguments CuraEngine was called
    with before that temporary folder is gone again."""

    def __init__(self):
        self.cmds = []

    def Popen(self, cmd, *args, **kwargs):
        self.cmds.append(list(cmd))
        return subprocess.Popen(cmd, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(subprocess, name)


def per_mesh(cmd):
    """The settings the command hands to each mesh of its own: {mesh file: {key: value}}."""
    out, name = {}, None
    for i, token in enumerate(cmd):
        if token == "-l":
            name = cmd[i + 1]
            out[name] = {}
        elif token == "-s" and name is not None:
            key, _, value = cmd[i + 1].partition("=")
            out[name][key] = value
    return out


def plastic_moves(text):
    """The (length in mm, count) of every move that lays plastic of the part itself."""
    NON_PART = ("SUPPORT", "SKIRT", "BRIM", "RAFT", "BUILD", "ADAPTIVE", "SKEW")
    total, count = 0.0, 0
    pos, kind = (0.0, 0.0), ""
    for line in text.splitlines():
        if line.startswith(";TYPE:"):
            kind = line[len(";TYPE:"):].strip()
            continue
        if not line.startswith(("G0 ", "G1 ")) or " E" not in line:
            continue
        x, y = pos
        for word in line.split()[1:]:
            if len(word) > 1 and word[0] in "XYZ":
                try:
                    v = float(word[1:])
                except ValueError:
                    continue        # a reset of the extruder or a formula is no coordinate
                if word[0] == "X":
                    x = v
                elif word[0] == "Y":
                    y = v
        if kind and not kind.startswith(NON_PART) and (x, y) != pos:
            total += float(np.hypot(x - pos[0], y - pos[1]))
            count += 1
            pos = (x, y)
    return total, count


@needs_engine
def test_the_settings_of_a_modifier_are_ones_a_single_mesh_accepts():
    st = ender3()
    settings = ops.ROLE_SETTINGS[ops.ROLE_MODIFIER]
    got = slicer.per_mesh_settings(st, settings)
    assert all(key in got for key in settings), "modifier is no per-mesh role"
    assert got["infill_mesh"] is True


@needs_engine
def test_a_modifier_puts_infill_mesh_and_its_density_on_the_command_line(tmp_path, monkeypatch):
    doc = Document()
    add(doc, cube_man(), "part")
    solid = add(doc, box_man((10.0, 20.0, 20.0)), "solid", ops.ROLE_MODIFIER)
    solid.meta["mesh_settings"] = {"infill_sparse_density": 100}
    capture = CommandLine()
    monkeypatch.setattr(slicer, "subprocess", capture)
    slice_with_roles(doc, ender3({"infill_sparse_density": 10.0}), tmp_path / "mod.gcode", capture)
    own = per_mesh(capture.cmds[-1])
    assert own["part1.stl"]["infill_mesh"] == "true"
    assert own["part1.stl"]["infill_sparse_density"] == "100"
    assert "part0.stl" not in own, "the part itself was given settings of its own"


@needs_engine
def test_a_modifier_lays_more_plastic_than_the_sparse_part_alone(tmp_path):
    """A cube with 10 % infill and a modifier over half of it at 100 %: more G-code and more
    plastic than the same cube without the modifier."""
    plain_doc = Document()
    add(plain_doc, cube_man(), "cube")
    doc = Document()
    add(doc, cube_man(), "cube")
    solid = add(doc, box_man((10.0, 20.0, 20.0)), "solid", ops.ROLE_MODIFIER)
    solid.meta["mesh_settings"] = {"infill_sparse_density": 100}
    user = {"infill_sparse_density": 10.0}
    plain = slice_with_roles(plain_doc, ender3(user), tmp_path / "plain.gcode")
    with_mod = slice_with_roles(doc, ender3(user), tmp_path / "mod.gcode")
    plain_len, plain_moves = plastic_moves(plain)
    mod_len, mod_moves = plastic_moves(with_mod)
    assert mod_len > plain_len and mod_moves > plain_moves, \
        f"{mod_len:.0f} mm of plastic over the modifier vs {plain_len:.0f} mm alone"


@needs_engine
def test_a_modifier_that_overlaps_no_part_still_slices(tmp_path):
    """A modifier in empty space asks nothing of the print: the slice runs and carries the
    settings of the volume alone."""
    doc = Document()
    add(doc, cube_man(), "cube")
    solid = add(doc, box_man((10.0, 20.0, 20.0), (100.0, 0.0, 0.0)), "solid", ops.ROLE_MODIFIER)
    solid.meta["mesh_settings"] = {"infill_sparse_density": 100}
    capture = CommandLine()
    import volura.slicer as slicer_module
    real, slicer_module.subprocess = slicer_module.subprocess, capture
    try:
        text = slice_with_roles(doc, ender3({"infill_sparse_density": 10.0}),
                                tmp_path / "far.gcode")
    finally:
        slicer_module.subprocess = real
    assert text, "the slice came back empty"
    own = per_mesh(capture.cmds[-1])
    assert own["part1.stl"]["infill_mesh"] == "true", "the volume went to the engine alone"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))