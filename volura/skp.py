"""Reading SketchUp (.skp) files from SketchUp 2021 and later.

A .skp file from SketchUp 2021 on is a short UTF-16 header followed by a ZIP archive.
The geometry is in the archive's ``model.dat``: a tree of tag-length-value records
(a 2-byte tag, a 4-byte little-endian length, then the payload, which for container
tags is again a list of records). The record layout used here follows the public
format notes of the OpenSKP project (MIT): docs/BINARY_FORMAT.md.

What is read: the loose geometry and every group and component, nested to any depth,
each as one part with its transform; faces with their holes, triangulated; the face or
the painted group's material color; hidden faces, instances and hidden tags (layers)
are left out. Lengths are inches in the file and millimetres here; SketchUp is Z up,
like Volura.

Files saved by SketchUp 2020 and older are a different, MFC-based stream; they are
recognised and refused with a message saying how to convert them.
"""
from __future__ import annotations

import io
import os
import struct
import zipfile
from dataclasses import dataclass, field
from xml.etree import ElementTree as ET

import numpy as np

from .i18n import tr_noop

MAGIC = b"\xff\xfe\xff\x0e"
#: the SkpError text for a SketchUp 2020-or-older file
CLASSIC = "classic"
INCH = 25.4
#: deeper nesting than this is taken to be a broken file
MAX_DEPTH = 64
#: refuse to expand a file into more triangles than this (a bomb of nested instances)
MAX_TRIANGLES = 10_000_000
#: and into more parts than this
MAX_PARTS = 20_000



def _t(*names):
    """Tags written as their two bytes in hex ("C409") as the little-endian number the
    parser reads (0x09C4)."""
    vals = tuple(int.from_bytes(bytes.fromhex(n), "little") for n in names)
    return vals if len(vals) > 1 else vals[0]


# tags, as their two bytes appear in the file
VERTEX, VERTEX_XYZ = _t("C409", "C509")
EDGE, EDGE_START, EDGE_END = _t("B80B", "B90B", "BA0B")
FACE, FACE_NORMAL, FACE_LOOPS = _t("AC0D", "AD0D", "AE0D")
LOOP, LOOP_COEDGES, COEDGE, COEDGE_EDGE, COEDGE_REVERSED = _t("9411", "9511", "A00F", "A10F",
                                                              "A20F")
ENTITIES = _t("8813")
VERTICES, EDGES, FACES, GROUPS, COMPONENTS, COMPONENT_WRAP = _t("8913", "8A13", "8B13",
                                                                "8C13", "8D13", "4C1D")
DEFINITION, DEF_NAME, DEF_KIND = _t("7C15", "7E15", "8315")
INSTANCE, INSTANCE_NAME, INSTANCE_MATRIX, INSTANCE_DEF = _t("6419", "6519", "6619", "6719")
ROOT = _t("F601")
DRAWING, DRAW_MATERIAL, DRAW_LAYER, DRAW_FLAGS = _t("D007", "D107", "D207", "D307")
ID_WRAP, ENTITY_ID = _t("DC05", "DE05")
LAYER, LAYER_NAME, LAYER_HIDDEN = _t("8C3C", "8D3C", "8E3C")
MATERIAL, MATERIAL_FOLDER = _t("C832", "CC32")
DEF_IMAGE = 2

#: tags whose payload is a list of records; every other payload is a leaf value
CONTAINERS = frozenset(_t(*"""
F401 F701 D430 D530 C832 7C15 8813 8913 8A13 8B13 8C13 8D13 4C1D 6419 F901 7017 7117
D007 C409 9411 9511 0F01 384A B80B 9713 2C4C AC0D AE0D F601 F801 983A 993A 8C3C
9013 401F 9113 9213 6942 6C42 6842 DC05 A00F
""".split()))


class SkpError(ValueError):
    """The file is not a SketchUp file Volura can read; the message says why."""


class Node:
    """One record: its tag, and its payload (`data`) or its records (`kids`)."""

    __slots__ = ("tag", "data", "kids")

    def __init__(self, tag, data=b"", kids=()):
        self.tag, self.data, self.kids = tag, data, kids

    def first(self, tag):
        for k in self.kids:
            if k.tag == tag:
                return k
        return None

    def all(self, tag):
        return [k for k in self.kids if k.tag == tag]


def parse_tlv(buf, start=0, end=None, depth=0):
    """The records of `buf[start:end]` as Nodes; container payloads are parsed too."""
    end = len(buf) if end is None else end
    if depth > MAX_DEPTH:
        raise SkpError(tr_noop("The SketchUp file nests deeper than Volura reads."))
    out = []
    pos = start
    header = _HEADER.unpack_from
    while pos + 6 <= end:
        tag, size = header(buf, pos)
        body = pos + 6
        pos = body + size
        if pos > end:
            raise SkpError(tr_noop(
                "The SketchUp file is damaged (a record runs past its end)."))
        if tag in CONTAINERS:
            out.append(Node(tag, b"", parse_tlv(buf, body, pos, depth + 1)))
        else:
            out.append(Node(tag, buf[body:pos]))
    return out


_HEADER = struct.Struct("<HI")


def uint(data):
    """A little-endian unsigned integer of any length (SketchUp's ids and references)."""
    return int.from_bytes(data, "little") if data else None


def entity_id(node):
    """The entity id of a record: its DE05, directly or in a DC05 or D007 wrapper."""
    for k in node.kids:
        if k.tag == ENTITY_ID:
            return uint(k.data)
        if k.tag in (ID_WRAP, DRAWING):
            found = entity_id(k)
            if found is not None:
                return found
    return None


def drawing(node):
    """(material id, layer id, hidden) of an edge, face or instance's D007."""
    d = node.first(DRAWING)
    if d is None:
        return None, None, False
    mat, layer, flags = d.first(DRAW_MATERIAL), d.first(DRAW_LAYER), d.first(DRAW_FLAGS)
    return (uint(mat.data) if mat is not None else None,
            uint(layer.data) if layer is not None else None,
            bool(flags is not None and flags.data and flags.data[0] & 0x01))


def is_classic(header: bytes) -> bool:
    """True for a SketchUp 2020-or-older file (an MFC stream, no ZIP archive)."""
    return header.startswith(MAGIC) and b"PK\x03\x04" not in header[:4096]


def version(header: bytes) -> str:
    """The "{25.0.575}" version string of the header, without braces; "" if absent."""
    text = header[:512].decode("utf-16-le", "ignore")
    a = text.find("{")
    b = text.find("}", a)
    return text[a + 1:b] if a >= 0 and b > a else ""


# ------------------------------------------------------------------ the model

@dataclass
class Entities:
    """The geometry of the root or of one definition."""

    vertices: dict = field(default_factory=dict)     # id -> (x, y, z) inches
    edges: dict = field(default_factory=dict)        # id -> (start id, end id)
    faces: list = field(default_factory=list)        # (loops, normal, material, layer)
    instances: list = field(default_factory=list)    # Instance


@dataclass
class Instance:
    definition: int
    matrix: np.ndarray                                # 4x4, inches
    name: str
    material: int | None
    layer: int | None


@dataclass
class Model:
    root: Entities
    definitions: dict            # entity id -> (name, kind, Entities)
    colors: dict                 # material id -> "#rrggbb" (None for unknown)
    hidden_layers: set
    version: str


def _matrix(data):
    """SketchUp's 13 doubles as a 4x4 for column vectors: the 3x3 row by row, the
    translation, then a uniform scale applied to both (p' = s * (R p + t)). Checked on a
    real model: its parts only fit together this way round, not with the 3x3 transposed."""
    v = struct.unpack_from("<13d", data)
    M = np.eye(4)
    M[0, :3], M[1, :3], M[2, :3] = v[0:3], v[3:6], v[6:9]
    M[:3, 3] = v[9:12]
    s = v[12]
    if s and s != 1.0:
        M[:3, :] *= s
    return M


def _entities(node):
    """An Entities from an 8813 container."""
    ent = Entities()
    for group in node.kids:
        if group.tag == VERTICES:
            for v in group.all(VERTEX):
                vid, xyz = entity_id(v), v.first(VERTEX_XYZ)
                if vid is not None and xyz is not None and len(xyz.data) >= 24:
                    ent.vertices[vid] = struct.unpack_from("<3d", xyz.data)
        elif group.tag == EDGES:
            for e in group.all(EDGE):
                eid, a, b = entity_id(e), e.first(EDGE_START), e.first(EDGE_END)
                if eid is not None and a is not None and b is not None:
                    ent.edges[eid] = (uint(a.data), uint(b.data))
        elif group.tag == FACES:
            for f in group.all(FACE):
                mat, layer, hidden = drawing(f)
                if hidden:
                    continue
                normal = f.first(FACE_NORMAL)
                n = struct.unpack_from("<3d", normal.data) if normal is not None and \
                    len(normal.data) >= 24 else None
                loops = []
                holder = f.first(FACE_LOOPS)
                for loop in (holder.all(LOOP) if holder is not None else []):
                    coedges = []
                    for co_list in loop.all(LOOP_COEDGES):
                        for co in co_list.all(COEDGE):
                            e, r = co.first(COEDGE_EDGE), co.first(COEDGE_REVERSED)
                            if e is not None:
                                coedges.append((uint(e.data), bool(r is not None and
                                                                   uint(r.data))))
                    if coedges:
                        loops.append(coedges)
                if loops:
                    ent.faces.append((loops, n, mat, layer))
        elif group.tag in (GROUPS, COMPONENTS):
            items = group.all(INSTANCE)
            for wrap in group.all(COMPONENT_WRAP):
                items += wrap.all(INSTANCE)
            for inst in items:
                mat, layer, hidden = drawing(inst)
                ref, mx = inst.first(INSTANCE_DEF), inst.first(INSTANCE_MATRIX)
                if hidden or ref is None or mx is None or len(mx.data) < 104:
                    continue
                name = inst.first(INSTANCE_NAME)
                ent.instances.append(Instance(
                    uint(ref.data), _matrix(mx.data),
                    name.data.decode("utf-8", "replace") if name is not None else "",
                    mat, layer))
    return ent


def _material_color(xml_bytes):
    """"#rrggbb" of a material.xml (the average texture color for a textured one)."""
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        return None
    for el in root.iter():
        if el.tag.rsplit("}", 1)[-1] != "material":
            continue
        try:
            r, g, b = (int(float(el.get(k))) for k in ("colorRed", "colorGreen", "colorBlue"))
        except (TypeError, ValueError):
            return None
        return f"#{max(0, min(255, r)):02x}{max(0, min(255, g)):02x}{max(0, min(255, b)):02x}"
    return None


def read_model(path, progress=None) -> Model:
    """Parse a SketchUp 2021+ file into a Model; SkpError when it cannot."""
    report = progress or (lambda fraction: None)
    with open(path, "rb") as fh:
        data = fh.read()
    if not data.startswith(MAGIC):
        raise SkpError(tr_noop("This is not a SketchUp file."))
    ver = version(data)
    at = data.find(b"PK\x03\x04", 0, 8192)
    if at < 0:
        raise SkpError(CLASSIC)
    try:
        archive = zipfile.ZipFile(io.BytesIO(data[at:]))
        model_dat = archive.read("model.dat")
    except (zipfile.BadZipFile, KeyError) as exc:
        raise SkpError(tr_noop("The SketchUp file is damaged (no model inside).")) from exc
    del data
    # model.dat: an F401 root record whose children follow a 64-bit size word
    if len(model_dat) < 16 or model_dat[:2] != b"\xf4\x01":
        raise SkpError(tr_noop("The SketchUp file is damaged (an unknown model layout)."))
    report(0.1)
    records = parse_tlv(model_dat, 16, len(model_dat))
    report(0.4)

    root = Entities()
    definitions = {}
    material_folder = {}
    hidden_layers = set()

    def walk(nodes, depth=0):
        if depth > MAX_DEPTH:
            return
        nonlocal root
        for n in nodes:
            if n.tag == DEFINITION:
                body = n.first(ENTITIES)
                name = n.first(DEF_NAME)
                kind = n.first(DEF_KIND)
                if body is not None:
                    did = entity_id(body)
                    if did is not None:
                        definitions[did] = (
                            name.data.decode("utf-8", "replace") if name is not None else "",
                            uint(kind.data) if kind is not None else 0, _entities(body))
                continue
            if n.tag == ROOT:
                body = n.first(ENTITIES)
                if body is not None:
                    root = _entities(body)
                continue
            if n.tag == LAYER:
                hid = n.first(LAYER_HIDDEN)
                lid = entity_id(n)
                if lid is not None and hid is not None and hid.data[:1] == b"\x01":
                    hidden_layers.add(lid)
                continue
            if n.tag == MATERIAL:
                folder = n.first(MATERIAL_FOLDER)
                mid = entity_id(n)
                if mid is not None and folder is not None:
                    material_folder[mid] = folder.data.decode("utf-8", "replace")
                continue
            if n.kids:
                walk(n.kids, depth + 1)

    walk(records)
    colors = {}
    names = set(archive.namelist())
    for mid, folder in material_folder.items():
        xml_name = f"materials/{folder}/material.xml"
        colors[mid] = _material_color(archive.read(xml_name)) if xml_name in names else None
    return Model(root, definitions, colors, hidden_layers, ver)


# ------------------------------------------------------------------ triangles

def face_polygons(ent, loops):
    """The vertex ids around each loop of a face, in order (outer loop first)."""
    out = []
    for coedges in loops:
        ring = []
        for eid, reversed_ in coedges:
            edge = ent.edges.get(eid)
            if edge is None:
                return None
            ring.append(edge[1] if reversed_ else edge[0])
        out.append(ring)
    return out


def _plane_axes(n):
    """Two unit vectors spanning the plane with unit normal `n` (plain floats)."""
    nx, ny, nz = n
    ax, ay, az = (1.0, 0.0, 0.0) if abs(nx) < 0.9 else (0.0, 1.0, 0.0)
    ux, uy, uz = ny * az - nz * ay, nz * ax - nx * az, nx * ay - ny * ax
    k = (ux * ux + uy * uy + uz * uz) ** 0.5
    ux, uy, uz = ux / k, uy / k, uz / k
    return (ux, uy, uz), (ny * uz - nz * uy, nz * ux - nx * uz, nx * uy - ny * ux)


def _convex(xy):
    """True if the 2D ring `xy` (a list of (x, y)) turns one way only."""
    sign = 0
    m = len(xy)
    for i in range(m):
        (x0, y0), (x1, y1), (x2, y2) = xy[i - 2], xy[i - 1], xy[i]
        c = (x1 - x0) * (y2 - y1) - (y1 - y0) * (x2 - x1)
        if c > 1e-12:
            if sign < 0:
                return False
            sign = 1
        elif c < -1e-12:
            if sign > 0:
                return False
            sign = -1
    return True


def triangulate_face(points, rings, normal):
    """Triangles (index triples into `points`) of a planar face with holes.

    `rings` hold indices into `points` (N, 3); the outer ring comes first. The face is
    projected on its plane and triangulated there. The winding is not fixed here:
    `entities_mesh` turns every triangle to face along its face's normal at once.
    """
    outer = rings[0]
    if len(rings) == 1 and len(outer) == 3:
        return [tuple(outer)]
    u, v = _plane_axes(normal)
    rings = [r for r in rings if len(r) >= 3]
    if not rings:
        return []
    xy = [[(points[i][0] * u[0] + points[i][1] * u[1] + points[i][2] * u[2],
            points[i][0] * v[0] + points[i][1] * v[1] + points[i][2] * v[2]) for i in r]
          for r in rings]
    if len(rings) == 1 and _convex(xy[0]):
        return [(outer[0], outer[i], outer[i + 1]) for i in range(1, len(outer) - 1)]
    import manifold3d as mf
    idx = np.asarray(mf.triangulate([np.array(r) for r in xy]), dtype=np.int64).reshape(-1, 3)
    flat = [i for r in rings for i in r]
    return [(flat[a], flat[b], flat[c]) for a, b, c in idx.tolist()]


def _unit_normal(points, ring, normal):
    """The face normal as a unit tuple; from the outer ring (Newell) when the file has none."""
    if normal is not None:
        k = (normal[0] ** 2 + normal[1] ** 2 + normal[2] ** 2) ** 0.5
        if k > 0:
            return (normal[0] / k, normal[1] / k, normal[2] / k)
    nx = ny = nz = 0.0
    for j in range(len(ring)):
        x0, y0, z0 = points[ring[j - 1]]
        x1, y1, z1 = points[ring[j]]
        nx += (y0 - y1) * (z0 + z1)
        ny += (z0 - z1) * (x0 + x1)
        nz += (x0 - x1) * (y0 + y1)
    k = (nx * nx + ny * ny + nz * nz) ** 0.5
    return (nx / k, ny / k, nz / k) if k > 0 else None


@dataclass
class Mesh:
    """The triangles of one entity list (inches), with the material of each triangle."""

    verts: np.ndarray
    tris: np.ndarray
    materials: list              # per triangle: material id or None (inherit)


def entities_mesh(ent, hidden_layers):
    ids = list(ent.vertices)
    index = {vid: i for i, vid in enumerate(ids)}
    points = [ent.vertices[i] for i in ids]
    all_tris, mats, normals = [], [], []
    for loops, normal, mat, layer in ent.faces:
        if layer is not None and layer in hidden_layers:
            continue
        rings = face_polygons(ent, loops)
        if not rings or any(i not in index for ring in rings for i in ring):
            continue
        rings = [[index[i] for i in ring] for ring in rings]
        n = _unit_normal(points, rings[0], normal)
        if n is None:
            continue
        tris = triangulate_face(points, rings, n)
        all_tris += tris
        mats += [mat] * len(tris)
        normals += [n] * len(tris)
    verts = np.array(points, dtype=float).reshape(-1, 3)
    tris = np.array(all_tris, dtype=np.int64).reshape(-1, 3)
    if len(tris):
        a, b, c = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
        flip = np.einsum("ij,ij->i", np.cross(b - a, c - a), np.array(normals)) < 0
        tris[flip] = tris[flip][:, [0, 2, 1]]
    return Mesh(verts, tris, mats)


@dataclass
class Placed:
    """One part of the file: a mesh in millimetres with its name and color."""

    name: str
    verts: np.ndarray
    tris: np.ndarray
    color: str | None


def placed_parts(model: Model, name: str, progress=None) -> list:
    """Every visible group, component and the loose geometry as Placed parts (mm, Z up)."""
    meshes = {}
    out = []
    budget = [MAX_TRIANGLES]
    to_mm = np.diag([INCH, INCH, INCH, 1.0])

    def mesh_of(key, ent):
        if key not in meshes:
            meshes[key] = entities_mesh(ent, model.hidden_layers)
        return meshes[key]

    def color_of(mesh, inherited):
        """The color covering the most triangles, a painted group's color for the rest."""
        counts = {}
        for m in mesh.materials:
            m = m if m is not None else inherited
            counts[m] = counts.get(m, 0) + 1
        best = max(counts, key=counts.get) if counts else None
        return model.colors.get(best) if best is not None else None

    def place(ent, key, M, label, inherited, depth):
        if depth > MAX_DEPTH:
            return
        mesh = mesh_of(key, ent)
        if len(mesh.tris):
            budget[0] -= len(mesh.tris)
            if budget[0] < 0 or len(out) >= MAX_PARTS:
                raise SkpError(tr_noop("The SketchUp file expands into too many parts."))
            verts = mesh.verts @ M[:3, :3].T + M[:3, 3]
            tris = mesh.tris if np.linalg.det(M[:3, :3]) > 0 else mesh.tris[:, [0, 2, 1]]
            out.append(Placed(label, verts, tris, color_of(mesh, inherited)))
            if progress is not None:
                progress(0.5 + 0.49 * len(out) / (len(out) + 50))
        for inst in ent.instances:
            if inst.layer is not None and inst.layer in model.hidden_layers:
                continue
            found = model.definitions.get(inst.definition)
            if found is None or found[1] == DEF_IMAGE:
                continue
            def_name, _, child = found
            child_label = inst.name or def_name or label
            child_mat = inst.material if inst.material is not None else inherited
            place(child, inst.definition, M @ inst.matrix, child_label, child_mat, depth + 1)

    place(model.root, None, to_mm, name, None, 0)
    return out


def read_skp_parts(path, progress=None) -> list:
    """The visible parts of a SketchUp file; SkpError with a readable reason otherwise."""
    model = read_model(path, progress)
    return placed_parts(model, os.path.splitext(os.path.basename(str(path)))[0], progress)
