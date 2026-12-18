"""Tool inserts: a bin or a drawer insert with a pocket shaped like every tool.

No Qt in this file. It gives the insert as one closed volume, so it can be tested on its own and
reused in the model and the export.

A **tool insert** is the tray that keeps tools in their place: a Gridfinity bin - the open storage
grid of 42 mm, so it stands on any baseplate and on each other - or a solid block that drops into a
drawer, and in each of them a **pocket** is milled out of the top for every tool. The outlines come
from the place a cookie cutter takes them: the closed shapes that are selected on the worksheet or
an SVG or DXF drawing, read and filled the very same way, so a shape with a hole in it is read the
same in both.

A pocket is the outline of its tool grown by `clearance` millimetres with round joins - the room a
tool needs to drop in and come out again - and cut down from the top of the insert by `depth`. Only
the outer outlines make a pocket: a hole within a tool is filled, because a pocket that left an
island standing in the middle of a tool would have to print over air and would have to be lifted
out over it. The whole group of outlines is centred on the insert, and `scale` is what a drawing is
traced at: 1.0 takes a drawing at 1:1 and uses it as it is, unlike the cookie cutter there is no
width that rescales it to the bed.

A Gridfinity bin is hollow, so its inside is **filled** up to the top of its walls first and the
pockets are then cut into that solid: what is left is a block that stands on the foot of a bin and
has nothing else in it. A drawer insert is such a block from the start, with its corners rounded.

A **finger notch** makes a tool reachable: at the middle of the longer side of every pocket a
capsule of `FINGER` millimetres is cut out of the top, as deep as the pocket and reaching past its
outline, so a fingertip gets beside the tool and lifts it out. It never reaches out of the insert,
and keeps `MARGIN` millimetres to its edge; a pocket that has no room for one on either side goes
without.

Everything lies on `z = 0` with the pockets open upwards, so it prints without support.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import manifold3d as mf
import numpy as np

from . import cookie_cutter, drawer_organizer, enclosure, gridfinity
from .i18n import tr
from .vector2d import polygon_area, regions

#: where an outline comes from: the worksheet or a drawing
SOURCES = ("sheet", "file")
#: the source that needs nothing to be selected or typed first
DEFAULT_SOURCE = "file"
#: what the insert is: a Gridfinity bin or a block for a drawer
KINDS = ("gridfinity", "drawer")
#: mm the wall of the Gridfinity tray is and the floor it stands on: the thinnest that stands up,
#: which is what leaves the most room for the tools in it
TRAY_WALL, TRAY_FLOOR = gridfinity.WALL_MIN, gridfinity.FLOOR_MIN
#: mm the room a tool has around itself before the wall of its pocket
CLEAR_MIN, CLEAR_MAX = 0.0, 3.0
#: mm a pocket reaches down into the insert, and the deepest it can get
DEPTH_MIN, DEPTH_MAX = 3.0, 60.0
#: mm of material that stays under the deepest pocket, so the insert still holds
FLOOR = 2.0
#: what a drawing is traced at, the least and the most it may be scaled
SCALE_MIN, SCALE_MAX = 0.1, 10.0
#: mm the outlines keep to the edge of the insert, so the pocket is not the wall itself
MARGIN = 3.0
#: mm wide a finger notch is: the finger it lets in
FINGER = 20.0
#: mm a finger notch reaches past the outline of its pocket, and no further than the insert has
#: room for
NOTCH_REACH = 10.0
#: mm the corners of a drawer insert are rounded with
CORNER = 3.0
#: mm the fill of a Gridfinity tray reaches into the wall, so it fuses with it and does not only
#: rest against it
FUSE = 0.5
#: the straight pieces a round join is approximated with
SEGMENTS = 64
#: mm past the top a cut reaches, so it leaves no skin behind
OVER = 0.5


@dataclass
class Spec:
    """Where the outlines come from and what the insert they are pocketed in is.

    `source` is one of `SOURCES`: the closed shapes that are selected on the worksheet (`sheet`,
    which hands them over as the paths themselves in `sheet`) or an SVG or DXF drawing (`file`).
    `kind` is one of `KINDS`: a Gridfinity bin of `cols` by `rows` squares and `units` height
    units, or a drawer insert of `length` by `width` by `height` millimetres.

    `clearance` is the room every tool has around itself, `depth` how deep its pocket reaches down
    from the top - never through the floor the insert stands on - and `scale` what the drawing is
    traced at, 1.0 being 1:1. With `notches` every pocket gets a finger notch beside the tool, and
    with `magnets` the foot of a Gridfinity bin gets the pockets its magnets are glued in.
    """
    source: str = DEFAULT_SOURCE
    file: str = ""
    sheet: tuple = ()
    kind: str = "gridfinity"
    cols: int = 2
    rows: int = 1
    units: int = 4
    length: float = 200.0
    width: float = 150.0
    height: float = 30.0
    clearance: float = 1.0
    depth: float = 15.0
    notches: bool = True
    magnets: bool = False
    scale: float = 1.0


def _number(value, lo, hi) -> float:
    """A number of the insert, clamped to what prints; anything but a number is refused."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        v = math.nan
    if not math.isfinite(v):
        raise ValueError(tr("the sizes of a tool insert must be numbers"))
    return max(lo, min(hi, v))


def _count(value, lo, hi) -> int:
    """How many squares of the grid: a whole number between `lo` and `hi`."""
    return int(_number(value, lo, hi))


def numbers(spec: Spec) -> dict:
    """The clamped numbers of the insert, and the source its outlines come from.

    A source or a kind that is not one of `SOURCES` or `KINDS` is refused here, so that it says
    what was asked for instead of quietly building something else. The depth is the one number that
    is clamped twice over: to what prints and to what the insert has to give, so a pocket never
    comes within `FLOOR` millimetres of the floor the insert stands on.
    """
    source = str(spec.source)
    if source not in SOURCES:
        raise ValueError(tr("unknown tool insert source {source}").format(source=source))
    kind = str(spec.kind)
    if kind not in KINDS:
        raise ValueError(tr("unknown tool insert kind {kind}").format(kind=kind))
    s = {"source": source, "file": str(spec.file or "").strip(), "sheet": spec.sheet,
         "kind": kind,
         "cols": _count(spec.cols, gridfinity.COLS_MIN, gridfinity.COLS_MAX),
         "rows": _count(spec.rows, gridfinity.COLS_MIN, gridfinity.COLS_MAX),
         "units": _count(spec.units, gridfinity.UNITS_MIN, gridfinity.UNITS_MAX),
         "length": _number(spec.length, drawer_organizer.LENGTH_MIN, drawer_organizer.LENGTH_MAX),
         "width": _number(spec.width, drawer_organizer.WIDTH_MIN, drawer_organizer.WIDTH_MAX),
         "height": _number(spec.height, drawer_organizer.HEIGHT_MIN, drawer_organizer.HEIGHT_MAX),
         "clearance": _number(spec.clearance, CLEAR_MIN, CLEAR_MAX),
         "notches": bool(spec.notches), "magnets": bool(spec.magnets),
         "scale": _number(spec.scale, SCALE_MIN, SCALE_MAX)}
    s["depth"] = min(_number(spec.depth, DEPTH_MIN, DEPTH_MAX), _depth(s))
    return s


def _top(s: dict) -> float:
    """Where the top of the insert is: the plane the pockets are cut down from."""
    return (s["units"] * gridfinity.HEIGHT_UNIT if s["kind"] == "gridfinity" else s["height"])


def _inside(s: dict) -> tuple:
    """The room the tools have in the insert, as its length and width in plan."""
    if s["kind"] == "drawer":
        return s["length"], s["width"]
    return (s["cols"] * gridfinity.GRID - gridfinity.BIN_GAP - 2.0 * TRAY_WALL,
            s["rows"] * gridfinity.GRID - gridfinity.BIN_GAP - 2.0 * TRAY_WALL)


def _depth(s: dict) -> float:
    """How deep a pocket may reach before it comes through the floor of the insert."""
    if s["kind"] == "drawer":
        return s["height"] - FLOOR
    return _top(s) - gridfinity.BASE_HEIGHT - TRAY_FLOOR - FLOOR


def sizes(spec: Spec) -> dict:
    """The figures of the insert this source makes, so a dialog can say them out loud.

    `tools` is how many outlines the source has and `need_x` by `need_y` the room they take in the
    insert together: every outline grown by the clearance, and `MARGIN` millimetres round the whole
    group so the wall beside a pocket is a wall and not the side of the insert. `inside_x` by
    `inside_y` is the room the insert has, `size_x`, `size_y` and `size_z` the insert itself and
    `depth` how deep its pockets reach.

    A source with nothing closed in it, a drawing that is not there, a size that is no number and a
    group of tools that does not fit in the insert are all refused here already, so a dialog can say
    so before OK is pressed.
    """
    s = numbers(spec)
    loops = _plan(spec, s)
    need, inside = _room(s, loops)
    grid = s["kind"] == "gridfinity"
    return {"tools": len(loops), "need_x": need[0], "need_y": need[1],
            "inside_x": inside[0], "inside_y": inside[1],
            "size_x": (inside[0] + 2.0 * TRAY_WALL) if grid else s["length"],
            "size_y": (inside[1] + 2.0 * TRAY_WALL) if grid else s["width"],
            "size_z": _top(s), "depth": s["depth"]}


# ------------------------------------------------------------------ the outlines


def _source_paths(spec: Spec, s: dict) -> list:
    """The closed outlines of the source, read the way the cookie cutter reads them.

    The worksheet hands its selection over as paths and a drawing is read off the disk, and both are
    filled by the rule the element says, so a shape with a hole in it stays a shape with a hole in
    it here too. Only the words differ: what the cookie cutter refuses as "needs a closed outline"
    is the same refusal in this part, and the two should not be confused.
    """
    cc = cookie_cutter.Spec(source=s["source"], file=s["file"], sheet=s["sheet"])
    try:
        return cookie_cutter._source_paths(cc, {"source": s["source"], "file": s["file"]})
    except ValueError as exc:
        if str(exc) == tr("the cookie cutter needs a closed outline"):
            raise ValueError(tr("the tool insert needs a closed outline")) from None
        raise


def _outlines(spec: Spec, s: dict) -> list:
    """The outer outlines of the source, as loops that run counter-clockwise.

    Every outer boundary of every shape is one tool; the holes within them are not, because a
    pocket has no island in it - the tool it holds is lifted out of a pocket that is solid under
    it, and an island would hang over air.
    """
    shapes = regions(_source_paths(spec, s))
    loops = [np.asarray(loop, dtype=float) for shape in shapes for loop in shape
             if len(loop) >= 3 and polygon_area(loop) > 0.0]
    if not loops:
        raise ValueError(tr("the tool insert needs a closed outline"))
    return loops


def _placed(loops: list, factor: float) -> list:
    """The outlines of the source in the millimetres of the insert: scaled and centred as a group.

    `factor` is what the drawing is traced at, so 1.0 uses it as it is; the middle of the bounding
    box of the whole group ends up in the middle of the insert, which is where the insert is.
    """
    allp = np.concatenate(loops)
    lo, hi = allp.min(axis=0), allp.max(axis=0)
    mid = 0.5 * (lo + hi)
    out = []
    for loop in loops:
        pts = np.asarray(loop, dtype=float)
        if len(pts) > 1 and np.allclose(pts[0], pts[-1], atol=1e-9):
            pts = pts[:-1]
        if len(pts) < 3:
            continue
        out.append(np.ascontiguousarray((pts - mid) * factor, dtype=float))
    if not out:
        raise ValueError(tr("the tool insert needs a closed outline"))
    return out


def _room(s: dict, loops: list) -> tuple:
    """What the outlines need in the insert and what the insert has, both in x and in y."""
    allp = np.concatenate(loops)
    lo, hi = allp.min(axis=0), allp.max(axis=0)
    grow = s["clearance"] + MARGIN
    return ((float(hi[0] - lo[0]) + 2.0 * grow, float(hi[1] - lo[1]) + 2.0 * grow), _inside(s))


def _too_big(s: dict, need: tuple) -> str:
    """What a group of tools that does not fit says: the size it needs and the way out of it."""
    if s["kind"] == "gridfinity":
        return tr("the tools need {x:.0f} by {y:.0f} mm; make the bin bigger or use more grid "
                  "squares").format(x=need[0], y=need[1])
    return tr("the tools need {x:.0f} by {y:.0f} mm; make the insert bigger").format(x=need[0],
                                                                                     y=need[1])


def _plan(spec: Spec, s: dict) -> list:
    """The outlines of the insert, traced at `scale` and centred on it as a group.

    A group that does not fit is refused with the size it needs, because the way out of that is to
    make the insert bigger - a bin of more squares - and not to squash the tools into pockets that
    are too small for them.
    """
    loops = _placed(_outlines(spec, s), s["scale"])
    need, inside = _room(s, loops)
    if need[0] > inside[0] + 1e-6 or need[1] > inside[1] + 1e-6:
        raise ValueError(_too_big(s, need))
    return loops


# ------------------------------------------------------------------ the pieces


def _tray(s: dict) -> mf.Manifold:
    """The solid the pockets are cut into: a bin with its inside filled, or a block for a drawer.

    A Gridfinity bin is hollow, so its inside is filled up to the top of its walls and the tray is
    what is left: a block that stands on the foot of a bin. The fill reaches `FUSE` millimetres into
    the wall, so it fuses with it instead of resting against it, and it stops at the top of the
    walls, so the tray is the size of a bin and not of a bin with a lip.
    """
    if s["kind"] == "drawer":
        return mf.Manifold.extrude(enclosure.rounded_rect(s["length"], s["width"], CORNER),
                                   s["height"])
    length, width = _inside(s)
    bin_ = gridfinity.gridfinity_bin(s["cols"], s["rows"], s["units"], lip=False,
                                     magnets=s["magnets"], divisions=1, wall=TRAY_WALL,
                                     floor=TRAY_FLOOR)
    bottom = gridfinity.BASE_HEIGHT + TRAY_FLOOR
    fill = mf.Manifold.extrude(
        enclosure.rounded_rect(length + 2.0 * FUSE, width + 2.0 * FUSE,
                               max(gridfinity.OUTER_RADIUS - TRAY_WALL, 0.0) + FUSE),
        _top(s) - bottom).translate((0.0, 0.0, bottom))
    return bin_ + fill


def _pocket(loop, s: dict) -> mf.Manifold:
    """The pocket of one tool: its outline grown by the clearance, cut down from the top."""
    cs = cookie_cutter._offset(cookie_cutter._cs(loop), s["clearance"])
    if cs.is_empty():
        return mf.Manifold()
    return _grow(cs, s)


def _notch(loop, s: dict) -> mf.Manifold:
    """The finger notch of one pocket: a capsule that crosses it and reaches past the tool.

    It stands at the middle of the longer side of the pocket, which is where a tool is easiest to
    reach: the capsule is `FINGER` millimetres wide, so a finger fits, and it runs from the side of
    the pocket out past its outline, as far as the insert has room for. The whole capsule has to
    stay in the insert with `MARGIN` to its edges, so a pocket that stands against an edge takes its
    notch on the side that has room for it, and one that has no room on either side goes without.
    It is as deep as the pocket, so a finger comes down to the tool and not to the top of the notch.
    """
    pts = np.asarray(loop, dtype=float)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    mid = 0.5 * (lo + hi)
    inside = _inside(s)
    r = 0.5 * FINGER
    # the longer side of the pocket runs along the other axis, so the notch reaches out of it
    axis = 1 if float(hi[0] - lo[0]) >= float(hi[1] - lo[1]) else 0
    for sign in (1.0, -1.0):
        at = np.array([mid[0], mid[1]])
        at[axis] = hi[axis] if sign > 0 else lo[axis]
        out = np.zeros(2)
        out[axis] = sign
        # the room to the edge the notch reaches out of, and to the edge behind the pocket
        far = 0.5 * inside[axis] - sign * at[axis]
        near = 0.5 * inside[axis] + sign * at[axis]
        reach = min(NOTCH_REACH, far - r - MARGIN)
        if reach <= 0.0 or near - r < MARGIN:
            continue
        a, b = at, at + out * reach
        ends = [mf.CrossSection.circle(r, SEGMENTS).translate((p[0], p[1])) for p in (a, b)]
        return _grow(mf.CrossSection.batch_hull(ends), s)
    return mf.Manifold()


def _grow(cs: mf.CrossSection, s: dict) -> mf.Manifold:
    """A cross-section pulled down from the top of the insert, and a little past it."""
    if cs.is_empty():
        return mf.Manifold()
    top = _top(s)
    z0 = top - s["depth"]
    return mf.Manifold.extrude(cs, s["depth"] + OVER).translate((0.0, 0.0, z0))


def _cuts(s: dict, loops: list) -> list:
    """The pockets and their finger notches together: everything that is taken out of the tray."""
    cuts = []
    for loop in loops:
        pocket = _pocket(loop, s)
        if not pocket.is_empty():
            cuts.append(pocket)
        if s["notches"]:
            cuts.append(_notch(loop, s))
    return [c for c in cuts if not c.is_empty()]


def tool_insert(spec: Spec) -> mf.Manifold:
    """One printable insert - a bin or a block for a drawer - with a pocket for every tool.

    The outer outlines of the source are traced at `scale`, centred on the insert as a group and
    grown by `clearance` with round joins, which makes the pocket of every tool; each is cut down
    from the top of the insert by `depth`, never within `FLOOR` millimetres of the floor it stands
    on. With `notches` every pocket gets a finger notch at the middle of its longer side, so a
    fingertip gets beside the tool and lifts it out.

    The insert is a Gridfinity bin of `cols` by `rows` squares and `units` height units whose inside
    is filled up to the top of its walls, or a drawer insert of `length` by `width` by `height`
    millimetres with its corners rounded. The result is one closed volume on `z = 0` with the
    pockets open upwards, so it prints without support. A source with nothing closed in it, a
    drawing that is not there, a size that is no number and tools that do not fit in the insert are
    all refused.
    """
    s = numbers(spec)
    body = _tray(s)
    cuts = _cuts(s, _plan(spec, s))
    if cuts:
        body = body - mf.Manifold.batch_boolean(cuts, mf.OpType.Add)
    if body.status() != mf.Error.NoError or body.is_empty() or body.volume() <= 0.0:
        raise ValueError(tr("the outline does not make a valid insert"))
    if len(body.decompose()) > 1:
        raise ValueError(tr("the outline does not make a valid insert"))
    bb = np.asarray(body.bounding_box(), dtype=float)
    return body.translate((-0.5 * (bb[0] + bb[3]), -0.5 * (bb[1] + bb[4]), -bb[2]))