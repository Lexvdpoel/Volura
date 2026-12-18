"""A KiCad board: the outline, the mounting holes and the connectors at its edge.

No Qt in this file. It reads a `.kicad_pcb` - a plain text file of S-expressions, so no
reader is needed beyond :func:`parse_sexpr` - and gives the three things a project box has
to know about any board: the closed outline of it, the holes it is screwed down with, and
the connectors whose openings have to come through the wall of the box. `enclosure.BOARDS`
lists a few well known boards by hand; this reads the board itself.

KiCad draws a board with its y pointing **down**. A `Board` here turns that around: its
bounding box runs from (0, 0) to its `size` with y **up**, and every hole and connector is
in that same frame, so what comes out of it can go straight into a box. `origin` says where
that corner was in the file, to put the board back where it came from.

The outline is every `gr_line`, `gr_arc`, `gr_rect`, `gr_circle` and `gr_poly` on the
Edge.Cuts layer, on the board itself and inside footprints, whose points are turned and
moved by the `(at x y angle)` of that footprint. Arcs are sampled every `ARC_STEP` degrees,
in both the KiCad 6 `(start)(mid)(end)` and the KiCad 5 `(start)(end)(angle)` form. The
pieces are chained into closed loops by their end points; the largest loop is the outer
edge, the others are cut-outs of the board.

A **mounting hole** is a pad of a footprint named MountingHole, any non-plated
through-hole pad, or a through-hole pad of `HOLE_MIN` mm or more with no net; the holes
closer than `HOLE_TOL` together are one hole.

An **edge connector** is a footprint whose reference starts with one of `CONNECTOR_REFS`
and whose courtyard - its pads, when it has none - comes within `EDGE` of the outer outline
or hangs over it. It says which side of the board it is nearest, how far along that side it
reaches, and how high its opening stands over the board: that height comes from the keyword
of the footprint name (`OPENINGS`) and is **negative** when the connector sits on the back
of the board, so an opening below the board stays below it.

Angles in the file - the `(at x y angle)` of a footprint, the `(angle a)` of a KiCad 5 arc -
are counter-clockwise on the screen, which with y counting down is clockwise in the file's
own numbers.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

from .i18n import tr

#: the layer the outline of a board is drawn on
EDGE_CUTS = "Edge.Cuts"
#: the two courtyard layers a connector is measured on
COURTYARD_LAYERS = ("F.CrtYd", "B.CrtYd")
#: the copper layer of the back of the board
BACK = "B.Cu"
#: how close a connector may come to the outer outline and still be an edge connector
EDGE = 2.0
#: the end points of two pieces of outline must meet within this to form a loop
CLOSE_TOL = 0.01
#: the step of an arc when it is sampled into straight pieces
ARC_STEP = 5.0
#: two holes closer together than this are one hole
HOLE_TOL = 0.1
#: the smallest drill that counts as a mounting hole
HOLE_MIN = 2.0
#: the thickness a board has when it does not say
THICKNESS_DEFAULT = 1.6
#: the references of an edge connector start with one of these
CONNECTOR_REFS = ("USB", "J", "P", "CN", "X")
#: how high the opening of a connector stands over the board, by the keyword of its footprint
#: name; the first keyword a name holds wins
OPENINGS = (("USB_C", 3.5), ("USB_B_Micro", 3.0), ("USB_A", 7.0), ("BarrelJack", 11.0),
            ("RJ45", 13.5), ("PinHeader", 9.0), ("JST", 6.0), ("TerminalBlock", 10.0))
#: a pin header that lies flat on the board, "Horizontal" in its name, stands this high
FLAT_HEIGHT = 3.0
#: the opening of a connector whose name holds no keyword
OPENING_DEFAULT = 8.0

#: the drawings an outline can be made of
_SHAPES = ("gr_line", "gr_arc", "gr_rect", "gr_circle", "gr_poly")
#: the kinds of pad a KiCad file writes
_PAD_KINDS = ("thru_hole", "np_thru_hole", "smd", "connect", "extended")
#: a quoted string, a parenthesis or a run of other characters
_TOKEN = re.compile(r'"(?:[^"\\]|\\.)*"|[()]|[^\s()]+')
#: the escapes of a KiCad string
_ESCAPES = {"n": "\n", "t": "\t", '"': '"', "\\": "\\"}
#: a full turn, for the arcs that are sampled
FULL_TURN = 2.0 * math.pi


@dataclass
class Connector:
    """A connector at the edge of a board: the opening it needs in the wall of a box.

    `side` is one of "left", "right", "bottom" and "top" of the board, the side its courtyard
    is nearest; `start` and `end` are where that courtyard begins and ends along that side,
    in mm from the frame of the board. `z_top` is the height of the opening over the top of
    the board, or below it when the connector is on the back (`-z_top`), and `kind` is the
    keyword of the footprint name that gave that height, or "other".
    """

    ref: str
    side: str
    start: float
    end: float
    z_top: float
    kind: str


@dataclass
class Board:
    """A circuit board as read from a KiCad file, in a frame with its y up.

    `outline` holds the closed loops of the board, each a list of (x, y) in mm: the first is
    the outer edge, the largest by area, and the rest are cut-outs in it. `size` is its width
    and height, `origin` the (x, y) in the file its bounding box started at. `holes` are the
    mounting holes as (x, y, diameter) and `connectors` the `Connector`s of its edge, both in
    the same frame; `thickness` is the thickness of the board in mm.
    """

    outline: list
    size: tuple
    origin: tuple
    holes: list
    connectors: list
    thickness: float


# ------------------------------------------------------------------ the S-expressions

def parse_sexpr(text: str) -> list:
    """The S-expressions of `text` as nested lists of strings.

    A form is a list of atoms and of forms. An atom keeps the text it has; a quoted string
    keeps its content, without the quotes and with its escapes worked out; a number stays the
    string it is written as, because a KiCad file uses the same word for a name and for a
    value. Whitespace and newlines are of no account, and text that is not S-expressions
    gives an empty or a half-filled list: which forms a board needs is up to the reader.
    """
    forms, stack = [], []
    top = forms                         # the list the atoms and forms of this level go into
    for token in _TOKEN.findall(text):
        kind = token[0]
        if kind == "(":
            stack.append(top)
            top = []
        elif kind == ")":
            if stack:
                parent = stack.pop()
                parent.append(top)
                top = parent
        elif kind == '"':
            top.append(_unescape(token[1:-1]) if len(token) > 1 else token)
        else:
            top.append(token)
    while stack:                        # a file that stops halfway still gives what it has
        parent = stack.pop()
        parent.append(top)
        top = parent
    return forms


def _unescape(text: str) -> str:
    """A quoted string with its escapes worked out, as `\\"` and `\\\\` are in a KiCad file."""
    return re.sub(r"\\(.)", lambda m: _ESCAPES.get(m.group(1), m.group(1)), text) \
        if "\\" in text else text


# ------------------------------------------------------------------ the forms of a file

def _form(node, name):
    """The first child of `node` that is a form starting with `name`, or None."""
    for sub in node or ():
        if isinstance(sub, list) and sub and sub[0] == name:
            return sub
    return None


def _forms(node, name) -> list:
    """Every child of `node` that is a form starting with `name`."""
    return [sub for sub in node or () if isinstance(sub, list) and sub and sub[0] == name]


def _words(form) -> list:
    """The strings of a form, its own name left out."""
    return [atom for atom in (form[1:] if form else ()) if isinstance(atom, str)]


def _numbers(form) -> list:
    """The numbers of a form; a word that is no number, as the shape of a pad, is left out."""
    out = []
    for atom in (form[1:] if form else ()):
        if isinstance(atom, str):
            try:
                out.append(float(atom))
            except ValueError:
                pass
    return out


def _value(form, default=0.0) -> float:
    """The first number of a form, or `default` when it holds none."""
    found = _numbers(form)
    return found[0] if found else default


def _name(form) -> str:
    """The name a form carries as its first string: the library of a footprint, say."""
    words = _words(form)
    return words[0] if words else ""


def _layer(form) -> str:
    """The layer a drawing or a footprint is on, by its name; "" when it has none.

    A KiCad 5 file writes the layer as a bare word and a later one as a quoted string; both
    come out of the reader as the same text.
    """
    words = _words(_form(form, "layer"))
    return words[0] if words else ""


def _footprints(root) -> list:
    """The footprints of `root`: KiCad 8 calls them footprint, KiCad 5 module."""
    return [form for form in root[1:] if isinstance(form, list) and form
            and form[0] in ("footprint", "module")]


def _reference(form) -> str:
    """The reference of a footprint: the "J1" of a KiCad 8 property or of an fp_text."""
    for sub in form[1:]:
        if not (isinstance(sub, list) and sub):
            continue
        if sub[0] == "property":
            words = _words(sub)
            if words[:1] == ["Reference"] and len(words) > 1:
                return words[1]
        elif sub[0] == "fp_text":
            words = _words(sub)
            if words[:1] == ["reference"] and len(words) > 1:
                return words[1]
    return ""


def _pad_kind(pad) -> str:
    """The kind of a pad: thru_hole, np_thru_hole, smd, connect or extended."""
    return next((word for word in _words(pad) if word in _PAD_KINDS), "")


def _net_name(pad) -> str:
    """The name of the net a pad is on; "" for a pad that is on no net at all.

    A KiCad file writes the number of the net before its name, and an empty name for a pad
    that is on no net; the name is what is left.
    """
    words = _words(_form(pad, "net"))
    return words[-1] if words else ""


def _place_of(form):
    """How a footprint is put on the board: where it lies and how far it is turned.

    `_turn` works this out for a point of the footprint itself.
    """
    at = _numbers(_form(form, "at"))
    ax = at[0] if at else 0.0
    ay = at[1] if len(at) > 1 else 0.0
    angle = math.radians(at[2]) if len(at) > 2 else 0.0
    return ax, ay, math.cos(angle), math.sin(angle)


def _turn(place, x, y):
    """A point of a footprint in the coordinates of the file.

    KiCad turns a footprint counter-clockwise on the screen, which is the other way round in
    the coordinates of the file, where y counts down.
    """
    ax, ay, ca, sa = place
    return (ax + x * ca + y * sa, ay - x * sa + y * ca)


def _turned(points, place) -> list:
    """A list of points of a footprint in the coordinates of the file; the points themselves
    when they are already of the board."""
    return [_turn(place, x, y) for x, y in points] if place else list(points)


def _end_points(form) -> list:
    """The two points of a line, from its (start) and (end), or from the (pts) of an older file."""
    start, end = _numbers(_form(form, "start")), _numbers(_form(form, "end"))
    if len(start) > 1 and len(end) > 1:
        return [(start[0], start[1]), (end[0], end[1])]
    points = _numbers(_form(form, "pts"))
    return [(points[0], points[1]), (points[2], points[3])] if len(points) > 3 else []


# ------------------------------------------------------------------ the geometry

def _near(a, b) -> bool:
    """True when two points are close enough to be the same point of an outline."""
    return math.hypot(a[0] - b[0], a[1] - b[1]) <= CLOSE_TOL


def _key(point):
    """The cell of `CLOSE_TOL` a point falls in, so the end points can be looked up quickly."""
    return (round(point[0] / CLOSE_TOL), round(point[1] / CLOSE_TOL))


def _area(loop) -> float:
    """The area of a closed loop by the shoelace; the way round does not matter."""
    total = 0.0
    for i, (x, y) in enumerate(loop):
        nx, ny = loop[(i + 1) % len(loop)]
        total += x * ny - nx * y
    return 0.5 * abs(total)


def _angle(centre, point) -> float:
    """The angle of a point on a circle, as atan2 gives it."""
    return math.atan2(point[1] - centre[1], point[0] - centre[0])


def _turn_between(a_from, a_to) -> float:
    """The turn from one angle to another, the short way (between -180 and 180 degrees)."""
    return math.atan2(math.sin(a_to - a_from), math.cos(a_to - a_from))


def _sample(centre, radius, start, sweep) -> list:
    """The points of an arc on the way from `start` over `sweep` radians, every `ARC_STEP`."""
    steps = max(1, int(math.ceil(abs(sweep) / math.radians(ARC_STEP))))
    cx, cy = centre
    return [(cx + radius * math.cos(start + sweep * i / steps),
             cy + radius * math.sin(start + sweep * i / steps)) for i in range(steps + 1)]


def _arc(start, mid, end) -> list:
    """The points of an arc through its three points, as KiCad 6 and later write them."""
    ax, ay = start
    bx, by = mid
    cx, cy = end
    twice = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(twice) < 1e-12:                        # the three points are in a line
        return [start, end]
    square = ax * ax + ay * ay
    ux = (square * (by - cy) + (bx * bx + by * by) * (cy - ay)
          + (cx * cx + cy * cy) * (ay - by)) / twice
    uy = (square * (cx - bx) + (bx * bx + by * by) * (ax - cx)
          + (cx * cx + cy * cy) * (bx - ax)) / twice
    centre = (ux, uy)
    sweep = _turn_between(_angle(centre, start), _angle(centre, mid)) \
        + _turn_between(_angle(centre, mid), _angle(centre, end))
    if abs(sweep) < 1e-9:
        return [start, end]
    return _sample(centre, math.hypot(ax - ux, ay - uy), _angle(centre, start), sweep)


def _arc_angle(start, end, angle) -> list:
    """The points of an arc from `start` to `end` over `angle` degrees, as KiCad 5 writes it.

    The angle is the sweep of the arc, counter-clockwise on the screen, so it turns the other
    way in the coordinates of the file; the radius follows from the chord and the sweep.
    """
    sweep = -math.radians(angle)
    dx, dy = end[0] - start[0], end[1] - start[1]
    chord = math.hypot(dx, dy)
    if abs(sweep) < 1e-9 or chord <= 0.0:
        return [start, end]
    radius = chord / (2.0 * abs(math.sin(0.5 * sweep)))
    reach = math.sqrt(max(0.0, radius * radius - 0.25 * chord * chord))
    # the centre is `reach` from the middle of the chord, to the left of it when the sweep is
    # counter-clockwise in the file's coordinates and to the right when it is clockwise
    side = 1.0 if sweep > 0.0 else -1.0
    centre = (0.5 * (start[0] + end[0]) - side * reach * dy / chord,
              0.5 * (start[1] + end[1]) + side * reach * dx / chord)
    return _sample(centre, radius, _angle(centre, start), sweep)


def _outside(point, loop) -> bool:
    """True when `point` lies outside the closed `loop`: a ray out of it crosses the loop once."""
    x, y = point
    hit = False
    for i, (ax, ay) in enumerate(loop):
        bx, by = loop[(i + 1) % len(loop)]
        if (ay > y) != (by > y):
            hit ^= x < ax + (y - ay) * (bx - ax) / (by - ay)
    return not hit


def _distance(point, loop) -> float:
    """How far `point` is from the nearest piece of the closed `loop`."""
    best = float("inf")
    for i, (ax, ay) in enumerate(loop):
        bx, by = loop[(i + 1) % len(loop)]
        dx, dy = bx - ax, by - ay
        length = dx * dx + dy * dy
        t = 0.0 if length <= 0.0 else \
            max(0.0, min(1.0, ((point[0] - ax) * dx + (point[1] - ay) * dy) / length))
        best = min(best, math.hypot(point[0] - ax - t * dx, point[1] - ay - t * dy))
    return best


# ------------------------------------------------------------------ the outline

def _graphic(form, place) -> list:
    """The pieces of outline one drawing form makes, in the coordinates of the file.

    `place` is how a footprint is put on the board (`_place_of`) and None for a drawing of
    the board itself. A drawing on any other layer, or one that holds no points, gives
    nothing; a closed shape comes back with its first point at the end, so that the chain
    knows it is closed.
    """
    if not (isinstance(form, list) and form) or form[0] not in _SHAPES:
        return []
    if _layer(form) != EDGE_CUTS:
        return []
    if form[0] == "gr_line":
        points = _end_points(form)
        return [_turned(points, place)] if len(points) == 2 else []
    if form[0] == "gr_rect":
        numbers = _numbers(_form(form, "start")) + _numbers(_form(form, "end"))
        if len(numbers) < 4:
            return []
        x0, y0, x1, y1 = numbers[:4]
        if x0 == x1 or y0 == y1:
            return []
        corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        return [_turned(corners + corners[:1], place)]
    if form[0] == "gr_circle":
        centre, edge = _numbers(_form(form, "center")), _numbers(_form(form, "end"))
        if len(centre) < 2 or len(edge) < 2:
            return []
        radius = math.hypot(edge[0] - centre[0], edge[1] - centre[1])
        if radius <= 0.0:
            return []
        return [_turned(_sample((centre[0], centre[1]), radius, 0.0, FULL_TURN), place)]
    if form[0] == "gr_poly":
        numbers = _numbers(_form(form, "pts"))
        points = [(numbers[i], numbers[i + 1]) for i in range(0, len(numbers) - 1, 2)]
        if len(points) < 3:
            return []
        return [_turned(points + points[:1], place)]
    # a gr_arc, which KiCad 6 writes with a middle point and KiCad 5 with an angle
    start, end = _numbers(_form(form, "start")), _numbers(_form(form, "end"))
    if len(start) < 2 or len(end) < 2:
        return []
    mid = _numbers(_form(form, "mid"))
    if len(mid) > 1:
        points = _arc((start[0], start[1]), (mid[0], mid[1]), (end[0], end[1]))
    else:
        points = _arc_angle((start[0], start[1]), (end[0], end[1]),
                            _value(_form(form, "angle")))
    return [_turned(points, place)]


def _edge_pieces(root) -> list:
    """Every piece of the outline of `root` as a list of points, in the coordinates of the file.

    The drawings of the board itself and the same drawings inside every footprint, where the
    points are turned and moved by the (at x y angle) of that footprint.
    """
    pieces = []
    for form in root[1:]:
        if not (isinstance(form, list) and form):
            continue
        if form[0] in ("footprint", "module"):
            place = _place_of(form)
            for sub in form[1:]:
                pieces.extend(_graphic(sub, place))
        else:
            pieces.extend(_graphic(form, None))
    return pieces


def _join(index, used, pieces, point):
    """The unused piece that goes on from `point` and where it is, or None when there is none."""
    kx, ky = _key(point)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for i in index.get((kx + dx, ky + dy), ()):
                if used[i]:
                    continue
                other = pieces[i]
                if _near(other[0], point):
                    return i, other
                if _near(other[-1], point):
                    return i, list(reversed(other))
    return None


def _loops(pieces) -> list:
    """The pieces of an outline chained into closed loops, the largest (the outer edge) first.

    Two pieces belong together when the end of one meets the start or the end of the other
    within `CLOSE_TOL`; a piece is turned around when it meets the loop at its last point. A
    piece that meets no other, and is not closed itself, leaves the loop open: that raises a
    ValueError with the point where it stopped, because a board without an outline whole has
    no volume to cut.
    """
    index = {}
    for i, points in enumerate(pieces):
        for point in (points[0], points[-1]):
            index.setdefault(_key(point), []).append(i)
    used = [False] * len(pieces)
    loops = []
    for first in range(len(pieces)):
        if used[first]:
            continue
        used[first] = True
        loop = list(pieces[first])
        if _near(loop[0], loop[-1]):               # a circle, a rectangle, a polygon
            loops.append(loop[:-1])
            continue
        while True:
            found = _join(index, used, pieces, loop[-1])
            if found is None:
                x, y = loop[-1]
                raise ValueError(tr("the board outline is not closed near ({x:g}, {y:g}).")
                                 .format(x=x, y=y))
            i, points = found
            used[i] = True
            loop.extend(points)
            if _near(loop[-1], loop[0]):
                loop[-1] = loop[0]
                loops.append(loop[:-1])
                break
    loops.sort(key=lambda one: -_area(one))
    return loops


# ------------------------------------------------------------------ the holes

def _pad_diameter(pad) -> float:
    """The hole of a pad: its drill, or the pad itself when it has no drill."""
    drill = _numbers(_form(pad, "drill"))
    if drill:
        return max(drill)
    size = _numbers(_form(pad, "size"))
    return min(size) if size else 0.0


def _unique_holes(holes) -> list:
    """The holes with the ones closer than `HOLE_TOL` merged, into the one with the bigger hole."""
    out = []
    for x, y, d in holes:
        for i, (ox, oy, od) in enumerate(out):
            if math.hypot(x - ox, y - oy) < HOLE_TOL:
                out[i] = (ox, oy, max(d, od))
                break
        else:
            out.append((x, y, d))
    return out


def _is_a_hole(pad, name) -> bool:
    """True for a pad that is a hole to screw the board down with."""
    kind = _pad_kind(pad)
    if kind == "np_thru_hole" or "MountingHole" in name:
        return True                         # a hole that is not plated, or a hole of its own
    # a big through-hole pad with no net is a hole to screw the board down with
    return (kind == "thru_hole" and max(_numbers(_form(pad, "drill")), default=0.0) >= HOLE_MIN
            and (not _net_name(pad) or "Mount" in name))


def _holes(root) -> list:
    """The mounting holes of `root` as (x, y, diameter), in the coordinates of the file."""
    found = []
    for form in _footprints(root):
        pads = [pad for pad in _forms(form, "pad") if _is_a_hole(pad, _name(form))]
        if not pads:
            continue
        place = _place_of(form)
        for pad in pads:
            at = _numbers(_form(pad, "at"))
            diameter = _pad_diameter(pad)
            if len(at) > 1 and diameter > 0.0:
                x, y = _turn(place, at[0], at[1])
                found.append((x, y, diameter))
    return _unique_holes(found)


# ------------------------------------------------------------------ the connectors

def _courtyard(form, place) -> list:
    """The points of the courtyard lines of a footprint, in the coordinates of the file."""
    points = []
    for sub in form[1:]:
        if isinstance(sub, list) and sub and sub[0] == "fp_line" \
                and _layer(sub) in COURTYARD_LAYERS:
            points.extend(_end_points(sub))
    return _turned(points, place)


def _pads(form, place) -> list:
    """The centres of the pads of a footprint, in the coordinates of the file."""
    points = []
    for pad in _forms(form, "pad"):
        at = _numbers(_form(pad, "at"))
        if len(at) > 1:
            points.append((at[0], at[1]))
    return _turned(points, place)


def _opening(name) -> tuple:
    """The height of the opening of a connector over the board, in mm, and the keyword that
    gave it; "other" when its name holds none."""
    flat = "PinHeader" in name and "Horizontal" in name
    for keyword, height in OPENINGS:
        if keyword in name:
            return (FLAT_HEIGHT if flat else height), keyword
    return (FLAT_HEIGHT if flat else OPENING_DEFAULT), "other"


def _side_and_span(points, size) -> tuple:
    """The side of the board a courtyard is nearest, and the span it covers along that side."""
    xs = [x for x, _ in points]
    ys = [y for _, y in points]
    cx, cy = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))
    width, height = size
    reaches = (("left", cx, min(ys), max(ys)), ("right", width - cx, min(ys), max(ys)),
               ("bottom", cy, min(xs), max(xs)), ("top", height - cy, min(xs), max(xs)))
    side, _to_side, start, end = min(reaches, key=lambda row: row[1])
    return side, start, end


def _at_the_edge(points, loop) -> bool:
    """True when one of `points` comes within `EDGE` of the outer `loop` or hangs over it."""
    return any(_outside(point, loop) or _distance(point, loop) <= EDGE for point in points)


def _connectors(root, frame, outline, size) -> list:
    """The connectors at the edge of a board, as `Connector` in the frame of the board."""
    found = []
    for form in _footprints(root):
        reference = _reference(form)
        if not reference.startswith(CONNECTOR_REFS):
            continue
        place = _place_of(form)
        # the courtyard says how far a connector reaches; a footprint without one is taken by
        # the places of its pads
        points = [frame(x, y) for x, y in (_courtyard(form, place) or _pads(form, place))]
        if not points or not _at_the_edge(points, outline):
            continue
        side, start, end = _side_and_span(points, size)
        height, kind = _opening(_name(form))
        found.append(Connector(reference, side, start, end,
                               -height if _layer(form) == BACK else height, kind))
    return found


# ------------------------------------------------------------------ the board

def read_board(source) -> Board:
    """The board in `source`: the path of a `.kicad_pcb` file, its text, or its bytes.

    A file that is no KiCad board, or one without an outline on Edge.Cuts, raises a
    ValueError; so does an outline whose pieces do not meet, with the point where it stopped.
    """
    text = _text_of(source)
    forms = parse_sexpr(text)
    root = forms[0] if forms else []
    if not root or root[0] != "kicad_pcb":
        raise ValueError(tr("This is not a KiCad board file."))
    pieces = _edge_pieces(root)
    if not pieces:
        raise ValueError(tr("The board has no outline on {layer}.").format(layer=EDGE_CUTS))
    loops = _loops(pieces)
    xs = [x for loop in loops for x, _ in loop]
    ys = [y for loop in loops for _, y in loop]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)

    def frame(x, y):
        # KiCad counts y down; a board with its y up starts at its top-left corner
        return (x - x0, y1 - y)

    outline = [[frame(x, y) for x, y in loop] for loop in loops]
    size = (x1 - x0, y1 - y0)
    general = _form(root, "general")
    thickness = _value(_form(general, "thickness"), THICKNESS_DEFAULT) if general \
        else THICKNESS_DEFAULT
    return Board(outline=outline, size=size, origin=(x0, y0),
                 holes=[frame(x, y) + (d,) for x, y, d in _holes(root)],
                 connectors=_connectors(root, frame, outline[0], size),
                 thickness=thickness if thickness > 0.0 else THICKNESS_DEFAULT)


def _text_of(source) -> str:
    """The text of a board: what `source` holds, whether it is a path, text or bytes."""
    if isinstance(source, (bytes, bytearray)):
        return bytes(source).decode("utf-8", "replace")
    if hasattr(source, "read"):                  # a file that is already open
        return str(source.read())
    if isinstance(source, str):
        try:
            with open(source, "r", encoding="utf-8", errors="replace") as handle:
                return handle.read()
        except (OSError, ValueError):
            pass                                 # no such path: the text itself
    return str(source)