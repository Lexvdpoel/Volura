"""Lanterns for the laser: a box of patterned walls that throws light, from one sheet.

A lantern is a finger-jointed box for a tealight or an LED candle. The **square** lantern
is the box of `boxgen.box_panels` with a fixed lid: the bottom stays whole (a laser cuts
through, so a recess for the tealight is not possible), the four walls carry a pattern of
openings inside their face - honeycomb, round holes, Voronoi cells, slots, stars or a word
cut as a stencil - and the lid becomes the **top frame**: a square hole in its middle lets
the heat and the smoke out, because a lantern over a flame must never have a closed top.
The tealight itself is held by a **holder ring**: a plate the size of the inner bottom
with a hole a millimetre wider than the tealight, glued on the bottom, so the candle sits
in it and cannot slide. The **hexagonal** lantern is the polygon box of `polygon_box` with
six sides: the wall is one strip that bends on living hinges, the pattern sits on the flat
part of every panel, and there is a bottom plate, a top ring with a hexagonal hole and the
holder ring, all from the same sheet.

The patterns come from `boxgen.vent_pattern` where it has them; the stars stand on the same
triangular grid and the word goes through `stencil.stencil`, so the counters of an O or an
A stay attached to the wall by bridges and nothing falls out of the cut but the letters.

**Safety**: a real flame only with walls of at least 3 mm of wood and the top open - the
top hole is not optional with a flame, and an LED tealight is the safer choice at any
thickness. The dialog repeats this note.

Millimetres, no Qt in this file; `lantern` works on the shared 2D model of
`volura/vector2d.py` and gives back the panels of `boxgen`, so the worksheet, the export
and the 3D model reuse them as they do for the box.
"""
from __future__ import annotations

import math

import numpy as np

from . import boxgen, cam, stencil
from .boxgen import HoledPanel, PANEL_LABELS, vent_pattern
from .i18n import tr
from .polygon_box import (bottom as plate_bottom, corner_cut, panel_pitch, plate_outline,
                          polygon_points, wall_side, strip as wall_strip)
from .vector2d import TOL, VPath, arc_points, polygon_area

#: the sides a lantern may have
SIDES = (4, 6)
#: the patterns of openings, the first four from `boxgen.vent_pattern`
PATTERNS = ("hex", "round", "voronoi", "slots", "stars", "word")
#: the names of the patterns as the dialog shows them
PATTERN_LABELS = {"hex": tr("Honeycomb"), "round": tr("Round holes"),
                  "voronoi": tr("Voronoi"), "slots": tr("Slots"),
                  "stars": tr("Stars"), "word": tr("Word")}

#: mm, the smallest and the largest width (and for six sides the across corners diameter)
W_MIN, W_MAX = 50.0, 300.0
#: mm, the smallest and the largest height of the lantern
H_MIN, H_MAX = 60.0, 400.0
#: mm, the thinnest and the thickest sheet a lantern is cut from
T_MIN, T_MAX = 2.0, 8.0
#: mm, the standard tealight and the LED candle that takes its place
TEALIGHT_D = 39.0
#: mm, the tealight may not come closer than this to the edge of the inner bottom
TEALIGHT_ROOM = 6.0
#: mm, the play around the tealight in the holder ring
HOLDER_FIT = 1.0
#: mm, the space between two parts when they are laid out side by side
GAP = 5.0
#: mm, the least width and height of a wall for a word to fit on it
WORD_MIN = 10.0
#: mm, the width and the number of the bridges that hold the counters of a word
WORD_BRIDGE = 1.5
WORD_BRIDGES = 2
#: the inner radius of a star relative to its points (the look of `ornament`)
STAR_INNER = 0.45
#: mm², the smallest sliver of a cut that is still a hole
MIN_HOLE_AREA = 0.05

#: the name of the holder ring, as the 3D model shows it and as it is engraved
HOLDER_LABEL = tr("holder ring")


def _matrix(off) -> np.ndarray:
    """The 4x4 matrix that puts a panel at `off`: no turn, only the place."""
    M = np.eye(4, dtype=float)
    M[:3, 3] = np.asarray(off, dtype=float)
    return M


def _circle(u_c, v_c, dia) -> np.ndarray:
    """One round hole of `dia` centred on `(u_c, v_c)`, as a closed loop."""
    return np.ascontiguousarray(
        arc_points(np.array([u_c, v_c]), 0.5 * float(dia), 0.0, 2.0 * math.pi, TOL / 4.0)[:-1])


def _square_loop(u_c, v_c, side) -> np.ndarray:
    """One square hole of `side` across, centred on `(u_c, v_c)`, as a closed loop."""
    h = 0.5 * float(side)
    return np.ascontiguousarray(np.array([[u_c - h, v_c - h], [u_c + h, v_c - h],
                                          [u_c + h, v_c + h], [u_c - h, v_c + h]],
                                         dtype=float))


def _region(outline, inset) -> np.ndarray:
    """The contour `outline` shrunk by `inset`, as one loop: the room for the pattern.

    The inset is at least the material thickness, so the room stays clear of the finger
    joints as well as of the margin: every point of a toothed edge lies within the depth
    of a tooth of the outline, and a hole that keeps this much distance from the outline
    never touches a recess or a tooth.
    """
    room = cam.offset_loop(np.asarray(outline, dtype=float), -float(inset))
    if not room:
        raise ValueError(tr("The wall is too small for a margin of {m:g} mm: choose a smaller "
                            "margin or a bigger lantern.").format(m=float(inset)))
    return max(room, key=lambda q: abs(polygon_area(q)))


def _star_unit(size) -> np.ndarray:
    """A five-pointed star of `size` millimetres across its points, centred on the origin."""
    r = 0.5 * float(size)
    ang = math.pi / 2.0 + np.arange(10, dtype=float) * (2.0 * math.pi / 10.0)
    rad = np.tile([r, STAR_INNER * r], 5)
    return np.ascontiguousarray(np.column_stack([rad * np.cos(ang), rad * np.sin(ang)]))


def _stars_holes(outline, size, web, margin) -> list[np.ndarray]:
    """Five-pointed stars on the triangular grid of the honeycomb, `web` apart.

    The grid is the one of `boxgen.vent_pattern` - a step `size + web` between two stars -
    and a star only stays when every point of it lies inside the contour shrunk by
    `margin`, so the web between two neighbours is `web` and the room along the edge is
    the margin itself.
    """
    loop = np.asarray(outline, dtype=float)
    room = cam.offset_loop(loop, -float(margin))
    if not room:
        return []
    size, web = float(size), float(web)
    d = size + web
    unit = _star_unit(size)
    allp = np.concatenate(room)
    lo, hi = allp.min(axis=0), allp.max(axis=0)
    c = 0.5 * (loop.min(axis=0) + loop.max(axis=0))
    col = 0.5 * math.sqrt(3.0) * d
    centres = []
    for j in range(int(math.ceil((lo[0] - c[0] - 0.5 * size) / col)),
                   int(math.floor((hi[0] - c[0] + 0.5 * size) / col)) + 1):
        y = c[1] + 0.5 * j * d
        i = np.arange(int(math.ceil((lo[1] - y - 0.5 * size) / d)),
                      int(math.floor((hi[1] - y + 0.5 * size) / d)) + 1)
        centres.append(np.column_stack([np.full(len(i), c[0] + j * col), y + i * d]))
    if not centres:
        return []
    centres = np.concatenate(centres)
    holes = []
    for p in centres:
        star = p + unit
        if bool(np.all(boxgen._inside_points(room, star))):
            holes.append(np.ascontiguousarray(star))
    return holes


def _letters_of(word, letters) -> list[np.ndarray]:
    """The loops of `word` as `letters` gives them, or the Qt fonts when there is no callable."""
    if letters is not None:
        return [np.asarray(q, dtype=float) for q in (letters(word, 10.0) or ())]
    from PySide6.QtGui import QGuiApplication
    if QGuiApplication.instance() is None:
        return []                          # letters need a Qt app; this core is not one
    from . import fonts
    try:
        return [np.asarray(q, dtype=float) for q in fonts.text_loops(word, height=10.0)]
    except Exception:
        return []


def _word_holes(region, word, letters) -> list[np.ndarray]:
    """The word cut as a stencil, scaled to the room `region` and centred in it.

    The letters go through `stencil.stencil` with every island bridged (a counter smaller
    than anything gets bridges too), so the middle of an O, A or B stays attached to the
    wall and the cut comes off the machine in one piece. The word is scaled to the room and
    shrunk until every point of it lies inside the room: the bounding box of a room with
    teeth along its edges reaches further out than the room, and a letter in such a corner
    would stand closer to the edge of the wall than the margin.
    """
    if not str(word or "").strip():
        raise ValueError(tr("A word pattern needs a word: type one in the Word field."))
    loops = _letters_of(str(word), letters)
    if not loops:
        raise ValueError(tr("The word yields no letters to cut."))
    pts = np.concatenate(loops)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    wide, high = float(hi[0] - lo[0]), float(hi[1] - lo[1])
    region = np.asarray(region, dtype=float)
    rlo, rhi = region.min(axis=0), region.max(axis=0)
    rw, rh = float(rhi[0] - rlo[0]), float(rhi[1] - rlo[1])
    if min(wide, high) <= 1e-9 or min(rw, rh) < WORD_MIN:
        raise ValueError(tr("The word does not fit on the walls: make the lantern bigger or "
                            "use fewer letters."))
    mid = 0.5 * (rlo + rhi)
    s = min(rw / wide, rh / high)
    out = []
    for _ in range(24):
        out = []
        # the whole word is centred in the room, every letter moved by the same amount:
        # centring each loop on its own stacked all the letters on one spot
        shift = mid - 0.5 * (hi - lo) * s
        for q in loops:
            placed = (np.asarray(q, dtype=float) - lo) * s + shift
            if abs(polygon_area(placed)) >= MIN_HOLE_AREA:
                out.append(np.ascontiguousarray(placed))
        # the box of the room reaches past a room with teeth along its edges: a letter in
        # such a corner would stand closer to the edge of the wall than the margin, so the
        # word shrinks until every point of it lies inside the room itself
        if out:
            pts = np.concatenate(out)
            kept = boxgen._inside_points([region], pts) | \
                (boxgen._edge_distances([region], pts) <= 1e-6)
            if bool(np.all(kept)):
                break
        s *= 0.9
    else:
        out = []
    if not out:
        raise ValueError(tr("The word does not fit on the walls: make the lantern bigger or "
                            "use fewer letters."))
    cut = stencil.stencil(out, bridge=WORD_BRIDGE, count=WORD_BRIDGES, angle=90.0,
                          min_island=0.0)
    holes = [np.ascontiguousarray(np.asarray(q, dtype=float)) for q in cut
             if abs(polygon_area(q)) >= MIN_HOLE_AREA]
    if not holes:
        raise ValueError(tr("The word yields no letters to cut."))
    return holes


def _pattern_holes(region, pattern, size, web, seed, word, letters, angle=0.0) -> list[np.ndarray]:
    """The holes of one wall: the pattern of `pattern` inside the room `region`; `angle`
    turns the rows of the slots, so a tall narrow panel can carry them upright."""
    pattern = str(pattern or "hex").strip().lower()
    if pattern not in PATTERNS:
        raise ValueError(tr("That pattern of openings is unknown."))
    if pattern == "stars":
        return _stars_holes(region, size, web, 0.0)
    if pattern == "word":
        return _word_holes(region, word, letters)
    if pattern == "slots":
        return vent_pattern(region, pattern, size, web, 0.0, seed, angle=angle)
    return vent_pattern(region, pattern, size, web, 0.0, seed)


def _no_holes(pattern) -> ValueError:
    """The message of a pattern that leaves a wall whole: say what to do about it."""
    return ValueError(tr("The {pattern} pattern leaves no hole in a wall: make the holes "
                         "smaller or the lantern bigger.")
                      .format(pattern=PATTERN_LABELS.get(pattern, pattern)))


def _tealight_too_big(d, w, room) -> ValueError:
    """The message of a tealight that does not fit in the bottom of the lantern."""
    return ValueError(tr("A tealight of {d:g} mm does not fit in a lantern of {w:g} mm: the "
                         "holder ring needs {r:g} mm of room around it.")
                      .format(d=d, w=w, r=room))


def _check(w, h, t, sides, pattern, tealight_d, top_hole):
    """The numbers of a lantern as they are used further on, or a ValueError that says what
    is wrong with them."""
    w, h, t = float(w), float(h), float(t)
    sides = int(sides)
    if not W_MIN <= w <= W_MAX:
        raise ValueError(tr("The width of a lantern is between {lo:g} and {hi:g} mm.")
                         .format(lo=W_MIN, hi=W_MAX))
    if not H_MIN <= h <= H_MAX:
        raise ValueError(tr("The height of a lantern is between {lo:g} and {hi:g} mm.")
                         .format(lo=H_MIN, hi=H_MAX))
    if not T_MIN <= t <= T_MAX:
        raise ValueError(tr("The sheet of a lantern is between {lo:g} and {hi:g} mm thick.")
                         .format(lo=T_MIN, hi=T_MAX))
    if sides not in SIDES:
        raise ValueError(tr("A lantern has {a} or {b} sides.").format(a=4, b=6))
    pattern = str(pattern or "hex").strip().lower()
    if pattern not in PATTERNS:
        raise ValueError(tr("That pattern of openings is unknown."))
    top_hole = float(top_hole)
    if not 0.0 < top_hole < 1.0:
        raise ValueError(tr("The opening in the top is a fraction of the top, between zero "
                            "and one."))
    tealight_d = float(tealight_d)
    if tealight_d < 0.0:
        raise ValueError(tr("The diameter of the tealight cannot be negative."))
    return w, h, t, sides, pattern, tealight_d, top_hole


def _holder(outline, tealight_d, t) -> HoledPanel:
    """The holder ring: the plate `outline` with a hole `HOLDER_FIT` wider than the
    tealight in its middle, laid flat at the origin - the caller gives it its place on the
    bottom, so the tealight sits in the hole and cannot slide."""
    outline = np.asarray(outline, dtype=float)
    centre = 0.5 * (outline.min(axis=0) + outline.max(axis=0))
    hole = _circle(float(centre[0]), float(centre[1]), tealight_d + HOLDER_FIT)
    out = VPath(outline, True, filled=True)
    return HoledPanel(HOLDER_LABEL, out, _matrix((0.0, 0.0, t)), t, {}, [hole])


def _place(parts, gap=GAP):
    """Flat parts laid out side by side with their bottom left at the origin, as
    `polygon_box.polygon_box` does: every part is `(outline, holes, slits)` and comes back
    placed, plus the width and the height of the layout."""
    cut, slits = [], []
    x = 0.0
    w = h = 0.0
    for part in parts:
        loops = [np.asarray(part[0], dtype=float)]
        loops += [np.asarray(q, dtype=float) for q in part[1]]
        pts = np.vstack(loops)
        lo = pts.min(axis=0)
        shift = np.array([x - float(lo[0]), -float(lo[1])], dtype=float)
        for q in loops:
            cut.append(np.ascontiguousarray(q + shift))
        for q in part[2]:
            slits.append(np.ascontiguousarray(np.asarray(q, dtype=float) + shift))
        pw = float(pts[:, 0].max() - lo[0])
        ph = float(pts[:, 1].max() - lo[1])
        x += pw + float(gap)
        w, h = max(w, x - float(gap)), max(h, ph)
    return cut, slits, (w, h)


def lantern(w=80.0, h=120.0, t=3.0, pattern="hex", size=8.0, web=2.5, margin=10.0, seed=1,
            word="", sides=4, tealight_d=TEALIGHT_D, top_hole=0.6, letters=None) -> dict:
    """A lantern for a tealight or an LED candle, from one sheet.

    `w`, `h` and `t` are the width, the height and the sheet thickness in millimetres;
    for `sides == 6` the width is the across corners diameter of the inside, as
    `polygon_box` measures it. `pattern` is one of `PATTERNS` - the four holes of
    `boxgen.vent_pattern`, `stars` or `word` - with `size` the size of a hole, `web` the
    material between two holes and `margin` the material that stays around the edge of a
    wall; `seed` repeats the scatter of the Voronoi cells. `word` is the text of the word
    pattern (the same on every wall, or a list of up to `sides` words, one per wall) and
    `letters` a callable that gives its loops, for tests and other fonts. `sides` is 4 (the
    square lantern of `boxgen.box_panels` with a fixed lid) or 6 (the hexagonal lantern of
    `polygon_box`); `tealight_d` is the diameter of the tealight (0 leaves out the holder
    ring) and `top_hole` the fraction of the top that opens for the heat.

    **Safety**: a real flame only with walls of at least 3 mm of wood and the top open;
    an LED tealight is the safer choice at any thickness.

    The result holds `"panels"` - the boxgen-style panels with their `position3d`, for the
    square lantern the bottom, the four walls, the top frame and the holder ring, for the
    hexagonal one the bottom plate, the top ring and the holder ring (the strip bends, so
    it is a flat part and not a panel) - `"cut"` the flat parts laid out side by side,
    `"slits"` the open slits of the hinges (hexagonal only), `"size"` the size of that
    layout, `"parts"` the number of parts and `"open_area"` the fraction of the walls that
    is open: the light that comes through.
    """
    w, h, t, sides, pattern, tealight_d, top_hole = _check(w, h, t, sides, pattern,
                                                           tealight_d, top_hole)
    size, web, margin, seed = float(size), float(web), float(margin), int(seed)
    words = [str(word)] if not isinstance(word, (list, tuple)) else [str(q) for q in word]
    if sides == 4:
        return _square(w, h, t, pattern, size, web, margin, seed, words, top_hole,
                       tealight_d, letters)
    return _hexagonal(w, h, t, pattern, size, web, margin, seed, words, top_hole,
                      tealight_d, letters)


def _square(w, h, t, pattern, size, web, margin, seed, words, top_hole, tealight_d, letters):
    """The square lantern: the box of `boxgen.box_panels` with a fixed lid, the pattern on
    the four walls, the lid as the top frame and the holder ring on the bottom."""
    panels = boxgen.box_panels(w, w, h, t, inner=False, lid="closed")
    bottom, walls, lid = panels[0], panels[1:5], panels[5]
    iw = w - 2.0 * t                                   # the inner size of the bottom and lid
    inset = max(margin, t)                             # clear of the margin and of the joints
    wall_holes = []
    for i, wall in enumerate(walls):
        room = _region(wall.points, inset)
        holes = _pattern_holes(room, pattern, size, web, seed, words[i % len(words)], letters)
        if not holes:
            raise _no_holes(pattern)
        wall_holes.append(holes)
    out = [bottom]
    for wall, holes in zip(walls, wall_holes):
        out.append(HoledPanel(wall.name, wall.outline, wall.position3d, wall.thickness,
                              wall.edges, holes))
    # the lid becomes the top frame: a square hole in its middle for the heat and the smoke
    hole = _square_loop(0.5 * iw, 0.5 * iw, top_hole * iw)
    out.append(HoledPanel(lid.name, lid.outline, lid.position3d, lid.thickness, lid.edges,
                          [hole]))
    ring = None
    if tealight_d > 0.0:
        if tealight_d > iw - TEALIGHT_ROOM:
            raise _tealight_too_big(tealight_d, w, TEALIGHT_ROOM)
        ring = _holder(np.array([[0.0, 0.0], [iw, 0.0], [iw, iw], [0.0, iw]], dtype=float),
                       tealight_d, t)
        ring.position3d = _matrix((t, t, t))           # glued on the bottom, inside the walls
        out.append(ring)
    wall_area = sum(abs(polygon_area(q.points)) for q in walls)
    open_area = sum(abs(polygon_area(q)) for holes in wall_holes for q in holes) / wall_area
    parts = [(q.points, getattr(q, "holes", ()), ()) for q in out]
    cut, slits, whole = _place(parts)
    return {"panels": out, "cut": cut, "slits": slits, "size": whole,
            "parts": len(out), "open_area": open_area,
            "wall_preview": (walls[0].points, wall_holes[0]), "ring": ring}


def _hexagonal(w, h, t, pattern, size, web, margin, seed, words, top_hole, tealight_d, letters):
    """The hexagonal lantern: the strip of `polygon_box` with its living hinges, the
    pattern on the flat part of every panel, a bottom plate, a top ring with a hexagonal
    hole and the holder ring."""
    n = 6
    made = wall_strip(n, w, h, t)
    pitch = panel_pitch(n, w, t)
    flat = wall_side(n, w, t) - 2.0 * corner_cut(n, w, t)
    regions = []
    for k in range(n):
        x0 = k * pitch + margin
        x1 = k * pitch + flat - margin
        y0, y1 = margin, h - margin
        if x1 - x0 <= 0.0 or y1 - y0 <= 0.0:
            raise ValueError(tr("The margins are too wide for the panels of a hexagonal "
                                "lantern: choose a smaller margin."))
        regions.append(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float))
    panel_holes = []
    # the slots run along the wall: a panel of the strip is tall and narrow, so their
    # rows stand upright on it instead of crossing the hinge zones sideways
    angle = 90.0 if pattern == "slots" else 0.0
    for region in regions:
        holes = _pattern_holes(region, pattern, size, web, seed,
                               words[len(panel_holes) % len(words)], letters, angle)
        if not holes:
            raise _no_holes(pattern)
        panel_holes.append(holes)
    # the bottom plate with the slots the tabs of the strip drop into
    loops = plate_bottom(n, w, t, tab_w=made["tab_w"])
    plate = HoledPanel(PANEL_LABELS["bottom"],
                       VPath(loops[0], True, filled=True), _matrix((0.0, 0.0, 0.0)), t, {},
                       list(loops[1:]))
    # the top ring: the lid outline with a hexagonal hole for the heat
    hole = polygon_points(n, 0.5 * top_hole * w)
    top = HoledPanel(PANEL_LABELS["lid"], VPath(plate_outline(n, w, t), True, filled=True),
                     _matrix((0.0, 0.0, t + h)), t, {}, [hole])
    out = [plate, top]
    holder = None
    if tealight_d > 0.0:
        inner = polygon_points(n, 0.5 * w)             # the inner bottom, corner to corner
        if tealight_d > w * math.cos(math.pi / n) - TEALIGHT_ROOM:
            raise _tealight_too_big(tealight_d, w, TEALIGHT_ROOM)
        holder = _holder(inner, tealight_d, t)
        holder.position3d = _matrix((0.0, 0.0, t))     # glued on the bottom plate
        out.append(holder)
    wall_area = n * flat * h
    open_area = sum(abs(polygon_area(q)) for holes in panel_holes for q in holes) / wall_area
    # the strip is one part: its outline with the pattern of every panel in its flat part
    # and the slits of its hinges
    strip_holes = [q for holes in panel_holes for q in holes]
    parts = [(made["outline"], strip_holes, made["slits"])]
    parts += [(q.points, getattr(q, "holes", ()), ()) for q in out]
    cut, slits, whole = _place(parts)
    return {"panels": out, "cut": cut, "slits": slits, "size": whole,
            "parts": len(parts), "open_area": open_area,
            "wall_preview": (regions[0], panel_holes[0]), "ring": holder}