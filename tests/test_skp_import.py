"""Reading SketchUp files (.skp, SketchUp 2021 and later): groups and components as parts.

A .skp file from SketchUp 2021 on is a header and a ZIP archive whose `model.dat` is a tree of
tag-length-value records (see `volura/skp.py`). Most tests here write such a file themselves -
a cube component placed turned, scaled and painted, a face with a hole, hidden things - so
every rule of the reader is pinned down with numbers that can be worked out by hand. A few
small files saved by SketchUp itself (from the OpenSKP project, MIT, see
`tests/data/skp/LICENSE-openskp.txt`) check that real files come in the same way.
"""
import io
import math
import os
import struct
import sys
import time
import zipfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from volura import fileio, mesh_formats, skp  # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "skp")
INCH = 25.4


# ---------------------------------------------------------------- a tiny .skp writer

def rec(tag, payload=b""):
    """One record: the tag's two bytes as written ("C409"), u32 length, payload."""
    return bytes.fromhex(tag) + struct.pack("<I", len(payload)) + payload


def box(tag, *kids):
    return rec(tag, b"".join(kids))


def num(n):
    """An id or reference as SketchUp writes it: a little-endian number (here 2 bytes)."""
    return n.to_bytes(2, "little")


def eid(n):
    return box("DC05", rec("DE05", num(n)))


def drawing(n, material=None, layer=None, hidden=False):
    kids = [eid(n)]
    if material is not None:
        kids.append(rec("D107", num(material)))
    if layer is not None:
        kids.append(rec("D207", num(layer)))
    kids.append(rec("D307", bytes([0x07 if hidden else 0x06])))
    return box("D007", *kids)


class Ids:
    def __init__(self, start=100):
        self.n = start

    def __call__(self):
        self.n += 1
        return self.n


def entities(ident, ids, faces=(), instances=()):
    """An 8813 container. `faces`: (rings of (x, y, z) in inches, normal, material, layer,
    hidden); `instances`: 6419 records."""
    verts, edges, face_recs = [], [], []
    vid = {}

    def vertex(p):
        if p not in vid:
            vid[p] = ids()
            verts.append(box("C409", eid(vid[p]), rec("C509", struct.pack("<3d", *p))))
        return vid[p]

    for rings, normal, material, layer, hidden in faces:
        loops = []
        for ring in rings:
            coedges = []
            for a, b in zip(ring, ring[1:] + ring[:1]):
                e = ids()
                edges.append(box("B80B", drawing(e), rec("B90B", num(vertex(a))),
                                 rec("BA0B", num(vertex(b)))))
                coedges.append(box("A00F", rec("A10F", num(e)), rec("A20F", b"\x00")))
            loops.append(box("9411", box("9511", *coedges)))
        face_recs.append(box("AC0D", drawing(ids(), material, layer, hidden),
                             rec("AD0D", struct.pack("<3d", *normal)), box("AE0D", *loops)))
    return box("8813", drawing(ident), box("8913", *verts), box("8A13", *edges),
               box("8B13", *face_recs), box("8C13", *instances))


def instance(ident, definition, rows=((1, 0, 0), (0, 1, 0), (0, 0, 1)), move=(0, 0, 0),
             scale=1.0, name="", material=None, layer=None, hidden=False):
    m = [v for row in rows for v in row] + list(move) + [scale]
    return box("6419", drawing(ident, material, layer, hidden), rec("6519", name.encode()),
               rec("6619", struct.pack("<13d", *m)), rec("6719", num(definition)))


def definition(ident, name, body, kind=0):
    return box("7C15", body, rec("7E15", name.encode()), rec("8315", struct.pack("<I", kind)))


def cube_faces(size=1.0, material=None):
    s = size
    c = [(0, 0, 0), (s, 0, 0), (s, s, 0), (0, s, 0), (0, 0, s), (s, 0, s), (s, s, s), (0, s, s)]
    quads = [((0, 3, 2, 1), (0, 0, -1)), ((4, 5, 6, 7), (0, 0, 1)), ((0, 1, 5, 4), (0, -1, 0)),
             ((2, 3, 7, 6), (0, 1, 0)), ((1, 2, 6, 5), (1, 0, 0)), ((0, 4, 7, 3), (-1, 0, 0))]
    return [([[c[i] for i in q]], n, material, None, False) for q, n in quads]


MATERIAL_XML = ('<?xml version="1.0"?><materialDocument xmlns:mat="m"><mat:material name="{n}" '
                'colorRed="{r}" colorGreen="{g}" colorBlue="{b}"/></materialDocument>')


def write_skp(path, root_body, definitions=(), materials=(), layers=()):
    """`materials`: (id, folder, (r, g, b)); `layers`: (id, name, hidden)."""
    layer_recs = [box("8C3C", eid(i), rec("8D3C", n.encode()), rec("8E3C", bytes([h])))
                  for i, n, h in layers]
    mat_recs = [box("C832", eid(i), rec("CC32", f.encode())) for i, f, _ in materials]
    body = (box("F801", box("983A", box("993A", *layer_recs)))
            + box("F701", box("D430", box("D530", *mat_recs)))
            + box("F901", box("7017", box("7117", *definitions))) + box("F601", root_body))
    model = rec("F401", rec("6300", b"\0" * 4) + body)
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as z:
        z.writestr("model.dat", model)
        for _, folder, (r, g, b) in materials:
            z.writestr(f"materials/{folder}/material.xml",
                       MATERIAL_XML.format(n=folder, r=r, g=g, b=b))
    header = skp.MAGIC + b"\0" * 6 + skp.MAGIC[:3] + b"\x0a" + "{25.0.575}".encode("utf-16-le")
    with open(path, "wb") as fh:
        fh.write(header + zbuf.getvalue())
    return path


def turned_cubes(path):
    """A 10-inch cube component (id 1) placed three times: as it is, a quarter turn about Z
    (rows of the 3x3: x' = -y, y' = x) moved to x = 30 and painted red, and at scale 2."""
    ids = Ids()
    cube = definition(1, "Cube", entities(1, ids, cube_faces(10.0)))
    quarter = ((0, -1, 0), (1, 0, 0), (0, 0, 1))
    root = entities(2, ids, instances=[
        instance(3, 1, name="Plain"),
        instance(4, 1, rows=quarter, move=(30, 0, 0), name="Turned", material=9),
        instance(5, 1, move=(0, 40, 0), scale=2.0, name="Big")])
    return write_skp(path, root, [cube], materials=[(9, "Red", (200, 30, 20))])


def by_name(parts):
    return {p.name: p for p in parts}


# ---------------------------------------------------------------- written files

def test_a_component_comes_in_turned_moved_scaled_and_painted(tmp_path):
    parts = by_name(skp.read_skp_parts(turned_cubes(str(tmp_path / "cubes.skp"))))
    assert set(parts) == {"Plain", "Turned", "Big"}
    plain, turned, big = parts["Plain"], parts["Turned"], parts["Big"]
    assert np.allclose(plain.verts.min(0), 0) and np.allclose(plain.verts.max(0), 10 * INCH)
    # x' = -y + 30, y' = x: the cube lies at x 20..30, y 0..10 (inches)
    assert np.allclose(turned.verts.min(0), [20 * INCH, 0, 0])
    assert np.allclose(turned.verts.max(0), [30 * INCH, 10 * INCH, 10 * INCH])
    # p' = s * (R p + t): scale 2 doubles the size and the move
    assert np.allclose(big.verts.min(0), [0, 80 * INCH, 0])
    assert np.allclose(big.verts.max(0), [20 * INCH, 100 * INCH, 20 * INCH])
    assert turned.color == "#c81e14" and plain.color is None
    assert len(plain.tris) == 12


def test_the_triangles_face_outwards_so_the_parts_are_closed_solids(tmp_path):
    vols, notes = fileio.import_mesh_report(turned_cubes(str(tmp_path / "cubes.skp")))
    assert notes == [] and len(vols) == 3
    volume = {v.name: v.manifold.volume() for v in vols}
    side = 10 * INCH
    assert volume["Plain"] == pytest.approx(side ** 3, rel=1e-6)
    assert volume["Turned"] == pytest.approx(side ** 3, rel=1e-6)
    assert volume["Big"] == pytest.approx(8 * side ** 3, rel=1e-6)
    assert {v.name: v.color for v in vols}["Turned"] == "#c81e14"


def test_a_face_with_a_hole_is_triangulated_around_the_hole(tmp_path):
    ids = Ids()
    outer = [(0, 0, 0), (10, 0, 0), (10, 10, 0), (0, 10, 0)]
    hole = [(3, 3, 0), (3, 7, 0), (7, 7, 0), (7, 3, 0)]
    # an L-shaped (concave) face as well, which a fan from one corner would get wrong
    ell = [(20, 0, 0), (30, 0, 0), (30, 4, 0), (24, 4, 0), (24, 10, 0), (20, 10, 0)]
    root = entities(1, ids, faces=[([outer, hole], (0, 0, 1), None, None, False),
                                   ([ell], (0, 0, 1), None, None, False)])
    (part,) = skp.read_skp_parts(write_skp(str(tmp_path / "hole.skp"), root))
    v, t = part.verts, part.tris
    cross = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    assert np.all(cross[:, 2] > 0)                       # all wound up, along the normal
    area = cross[:, 2].sum() / 2 / INCH ** 2
    assert area == pytest.approx(100 - 16 + 64)
    centers = v[t].mean(axis=1) / INCH
    in_hole = (centers[:, 0] > 3) & (centers[:, 0] < 7) & (centers[:, 1] > 3) & \
        (centers[:, 1] < 7)
    assert not in_hole.any()


def test_hidden_faces_instances_and_tags_are_left_out(tmp_path):
    ids = Ids()
    cube = definition(1, "Cube", entities(1, ids, cube_faces(1.0)))
    hidden_face = ([[(5, 0, 0), (6, 0, 0), (6, 1, 0)]], (0, 0, 1), None, None, True)
    on_hidden_tag = ([[(8, 0, 0), (9, 0, 0), (9, 1, 0)]], (0, 0, 1), None, 7, False)
    shown = ([[(0, 5, 0), (1, 5, 0), (1, 6, 0)]], (0, 0, 1), None, 8, False)
    root = entities(2, ids, faces=[hidden_face, on_hidden_tag, shown], instances=[
        instance(3, 1, name="Shown"), instance(4, 1, name="Hidden", hidden=True),
        instance(5, 1, name="OnHiddenTag", layer=7), instance(6, 1, name="OnShownTag", layer=8)])
    path = write_skp(str(tmp_path / "hidden.skp"), root, [cube],
                     layers=[(7, "Off", 1), (8, "On", 0)])
    parts = by_name(skp.read_skp_parts(path))
    assert set(parts) == {"hidden", "Shown", "OnShownTag"}
    assert len(parts["hidden"].tris) == 1                 # only the face on the shown tag


def test_images_are_not_parts(tmp_path):
    ids = Ids()
    picture = definition(1, "Photo", entities(1, ids, cube_faces(1.0)), kind=skp.DEF_IMAGE)
    root = entities(2, ids, instances=[instance(3, 1, name="Photo")])
    assert skp.read_skp_parts(write_skp(str(tmp_path / "image.skp"), root, [picture])) == []


def test_a_bomb_of_nested_components_is_refused_quickly(tmp_path):
    # 24 levels of a component holding two of the one below: 2**24 cubes
    ids = Ids(1000)
    defs = [definition(1, "Cube", entities(1, ids, cube_faces(1.0)))]
    for level in range(2, 26):
        defs.append(definition(level, f"L{level}", entities(level, ids, instances=[
            instance(ids(), level - 1), instance(ids(), level - 1, move=(2, 0, 0))])))
    root = entities(200, ids, instances=[instance(201, 25)])
    path = write_skp(str(tmp_path / "bomb.skp"), root, defs)
    started = time.monotonic()
    with pytest.raises(ValueError, match="too many parts"):
        mesh_formats.read_mesh(path)
    assert time.monotonic() - started < 30


def test_a_file_from_sketchup_2020_or_older_says_how_to_convert_it():
    with pytest.raises(ValueError, match="SketchUp 2020 or older") as info:
        mesh_formats.read_mesh(os.path.join(DATA, "legacy_v6_synthetic.skp"))
    assert "COLLADA" in str(info.value)


def test_not_a_sketchup_file_and_a_damaged_one_say_so(tmp_path):
    other = tmp_path / "other.skp"
    other.write_bytes(b"solid nothing\nendsolid\n")
    with pytest.raises(ValueError, match="not a SketchUp file"):
        mesh_formats.read_mesh(str(other))
    good = turned_cubes(str(tmp_path / "good.skp"))
    data = open(good, "rb").read()
    at = data.find(b"PK\x03\x04")
    z = zipfile.ZipFile(io.BytesIO(data[at:]))
    model = z.read("model.dat")
    broken = io.BytesIO()
    with zipfile.ZipFile(broken, "w") as out:
        out.writestr("model.dat", model[:len(model) // 2])
    bad = tmp_path / "bad.skp"
    bad.write_bytes(data[:at] + broken.getvalue())
    with pytest.raises(ValueError, match="damaged"):
        mesh_formats.read_mesh(str(bad))


def test_skp_is_one_of_the_formats_the_open_dialog_offers():
    assert mesh_formats.is_mesh("House.SKP")
    from volura import app
    assert any("*.skp" in f for f in app.MESH_FILTERS)
    assert "*.skp" in app.mesh_filter()


# ---------------------------------------------------------------- files saved by SketchUp

def test_nested_groups_from_sketchup_come_in_by_name_and_place():
    parts = by_name(mesh_formats.read_mesh(os.path.join(DATA, "nesting_2021.skp")).parts)
    assert set(parts) == {"Outer", "Shelf", "Inner"}
    # three 10-inch squares in a row, the inner one placed through both groups
    assert np.allclose(parts["Inner"].verts.min(0), [40 * INCH, 0, 0])
    assert np.allclose(parts["Inner"].verts.max(0), [50 * INCH, 10 * INCH, 0])


def test_hidden_components_saved_by_sketchup_stay_out():
    parts = mesh_formats.read_mesh(os.path.join(DATA, "instanced_hidden_vff.skp")).parts
    assert sorted(p.name for p in parts) == ["NestedVisible", "VisibleComp", "VisibleGroup"]


def test_painted_components_saved_by_sketchup_get_their_color():
    parts = by_name(mesh_formats.read_mesh(
        os.path.join(DATA, "sdk_scene_instance_paint_2021.skp")).parts)
    assert parts["PlainComp"].color == "#d23228"
    assert parts["PlainGroup"].color == "#d23228"
    # an unpainted group inside a painted one takes the paint of its parent
    assert parts["InnerUnpainted"].color == parts["TexturedComp"].color == "#b86654"


def test_blocks_saved_by_sketchup_come_in_as_closed_solids():
    # two eight-cornered blocks (not square: the volume is not the bounding box's)
    vols, notes = fileio.import_mesh_report(os.path.join(DATA, "openskptestcube_1_2023.skp"))
    assert notes == [] and sorted(v.name for v in vols) == ["QFT_Quad_Cube", "SoftenSmooth_Cube"]
    for v in vols:
        lo, hi = np.asarray(v.manifold.bounding_box(), dtype=float).reshape(2, 3)
        size = hi - lo
        assert v.manifold.num_tri() == 12
        assert 0.5 * np.prod(size) < v.manifold.volume() < np.prod(size)
        assert math.isclose(size[0], 3505.82, abs_tol=0.01)


# ---------------------------------------------------------------- in the window

def test_the_window_imports_a_sketchup_file_as_groups(monkeypatch, tmp_path):
    from PySide6.QtWidgets import QApplication

    from volura import app as app_module

    QApplication.instance() or QApplication(sys.argv[:1])

    class Box:
        asked = []

        def critical(self, *args, **kwargs):
            self.asked.append(args[1:])

    monkeypatch.setattr(app_module.errors, "log_dir", lambda: str(tmp_path))
    monkeypatch.setattr(app_module, "autosave_path", lambda: str(tmp_path / "autosave.volura"))
    monkeypatch.setattr(app_module, "QMessageBox", Box())
    w = app_module.MainWindow()
    try:
        job = w.import_file(turned_cubes(str(tmp_path / "cubes.skp")))
        job.wait()
        assert job.error is None, job.error
        assert Box.asked == []
        groups = {g.name: g for g in w.doc.groups}
        assert set(groups) == {"Plain", "Turned", "Big"}
        assert groups["Turned"].color == "#c81e14"
        side = 10 * INCH
        assert groups["Big"].ents.to_manifold().volume() == pytest.approx(8 * side ** 3, rel=1e-6)
        shot = os.environ.get("VOLURA_SKP_SHOT")
        if shot:
            w.resize(1100, 750)
            w.show()
            w.view.zoom_extents()
            w.grab().save(shot)
    finally:
        w.doc.dirty = False
        w.close()
