"""Dollhouse furniture for the laser: a table, a chair, a bed and a cupboard at the scale
of the dollhouse, cut from sheet and slotted together - no glue.

No Qt in this file. It gives a piece as the flat parts to cut from sheet, as boxgen panels
for the 3D preview and as the layout on the worksheet, so it can be tested on its own and
reused by the worksheet.

Every piece is furniture of the size its full-size brother has - a table top of 1200 by 800
millimetres at 750 high - drawn at `1 : scale` of it, so 1:12 gives a table of 100 by 67
millimetres for a dollhouse of that scale. The sheet is `t` millimetres thick and the parts
are held together with **tabs in slots**, the joint of `volura.flatpack`: a board carries
tabs on the edge that goes into the other part, they stick out by `t` so they come out
flush with its far face, and the slot is `fit` larger than the tab. The tabs come from
`flatpack.tab_layout`, so a board and its slots are measured from the middle of the edge
and line up without measuring twice. A tab is never narrower than 2 mm; at 1:24 a short
edge gets a single tab, which is enough.

What holds a piece together:

* the **table** has a top with four slots and two **leg frames**, an H-shaped plate of two
  legs and a rail. The two frames stand at right angles and **cross-lap** each other under
  the middle of the top: one gives up the upper half of its rail, the other the lower half,
  and together they fill the joint. Each frame tabs up through the top.
* the **chair** has two **side frames** - a front leg, a back leg that runs up into the
  back post, and a rail under the seat - with a **seat** and a **backrest** tabbed through
  them.
* the **bed** has a **headboard** and a **footboard**, two **side rails** tabbed through
  them and a **base** whose tabs go into slots cut in the inner top of the side rails, so
  the base rests on the ledges they leave.
* the **cupboard** has two sides with a top, a bottom and three **shelves** tabbed through
  them, and a **back** with tabs into slots of the sides.

A sheet of 4 millimetres on a cupboard of 1:24 leaves parts too small to carry a joint, so
what goes wrong is a `ValueError` with a word the user can act on: an unknown piece, a
scale that is not a dollhouse scale, a sheet too thin or too thick, a fit too loose, or a
part too thin for the sheet.
"""
from __future__ import annotations

import numpy as np

from . import boxgen, egg_crate, flatpack
from .i18n import tr
from .vector2d import VPath

#: the dollhouse scales, as the denominator of the ratio: 1:12, 1:16 and 1:24
SCALES = (12, 16, 24)
#: mm, the sheet may not be thinner or thicker than this
T_MIN, T_MAX = 1.0, 4.0
#: mm, the room on a slot may not be smaller or larger than this
FIT_MIN, FIT_MAX = 0.0, 0.5
#: mm, the narrowest a part may be for a sheet of `t`: a joint needs material around it
THIN_FACTOR = 3.0
#: mm, the narrowest a tab may be, whatever the sheet is
TAB_MIN = 2.0
#: mm between two parts on the worksheet
CUT_GAP = 5.0
#: the parts per row of the layout on the worksheet
CUT_ROW = 4

#: the pieces of dollhouse furniture this draws
KINDS = ("table", "chair", "bed", "cupboard")

#: mm, the size a full-size piece has, before the scale is divided out
TABLE_W, TABLE_D, TABLE_H = 1200.0, 800.0, 750.0
TABLE_LEG = 0.16          # the legs of a leg frame, of the width of the table
TABLE_RAIL = 0.12         # the rail of a leg frame, of the height of the table
TABLE_INSET = 0.08        # a leg frame stands this far in from the end of the top

CHAIR_W, CHAIR_D, CHAIR_SEAT, CHAIR_BACK = 450.0, 450.0, 450.0, 900.0
CHAIR_LEG = 0.22          # the legs and the back post, of the depth of the seat
CHAIR_RAIL = 0.10         # the rail under the seat, of the width of the seat

BED_W, BED_D, BED_H, BED_HEAD, BED_FOOT = 2000.0, 900.0, 450.0, 900.0, 600.0

CUP_W, CUP_D, CUP_H = 800.0, 400.0, 1800.0
CUP_SHELVES = 3           # the shelves of a cupboard, between the bottom and the top


class _Labels:
    """The names of the parts, as the 3D model shows them - translated when they are
    asked for, so they follow the language the user picks after start-up."""

    _TEXT = {"top": lambda: tr("Table top"), "leg frame": lambda: tr("Leg frame"),
             "side frame": lambda: tr("Side frame"), "seat": lambda: tr("Seat"),
             "backrest": lambda: tr("Backrest"), "headboard": lambda: tr("Headboard"),
             "footboard": lambda: tr("Footboard"), "side rail": lambda: tr("Side rail"),
             "base": lambda: tr("Bed base"), "shelf": lambda: tr("Shelf"),
             "side": lambda: tr("Side"), "bottom": lambda: tr("Cupboard bottom"),
             "back": lambda: tr("Back")}

    def __getitem__(self, kind) -> str:
        return self._TEXT[kind]()

    def keys(self):
        return self._TEXT.keys()


#: the names of the parts, as the 3D model shows them
PANEL_LABELS = _Labels()


# --------------------------------------------------------------------------
#  the joints
# --------------------------------------------------------------------------

def _thin(part, across, t) -> None:
    """A part too small for the sheet it is cut from: no joint of that sheet fits in it.
    `part` names it, so the user knows which piece of the furniture to make smaller."""
    need = THIN_FACTOR * float(t)
    if float(across) + 1e-9 < need:
        raise ValueError(tr("The {part} is too thin for this sheet at this scale: {w} mm, "
                            "but a sheet of {t} mm needs {need} mm.")
                         .format(part=tr(part), w=f"{round(float(across), 2):g}",
                                 t=f"{float(t):g}", need=f"{need:g}"))


def _spans(length, t, part) -> list:
    """Where the tabs sit along an edge of `length` millimetres, as (start, end) pairs.

    A tab is three sheets wide when the edge has room for it and narrower when it has not,
    but never narrower than 2 mm, and the margin at the ends of the edge shrinks with it.
    An edge that cannot carry a tab at all is a part too thin for the sheet.
    """
    L, thick = float(length), float(t)
    w = min(3.0 * thick, L - 2.0 * thick)
    if w < TAB_MIN:
        w = TAB_MIN
    m = min(thick, 0.5 * (L - w))
    if w + 2.0 * m > L + 1e-9:
        _thin(part, L, thick)
    return flatpack.tab_layout(L, thick, tab_w=w, margin=m)


def _from_end(spans, length) -> list:
    """The same spans measured from the other end of the edge, for an edge that is walked
    the other way round."""
    return [(float(length) - b, float(length) - a) for a, b in spans]


def _widen(spans, fit) -> list:
    """The same spans with `fit` more on either side: the slot of a tab."""
    return [(a - 0.5 * fit, b + 0.5 * fit) for a, b in spans]


def _cut_out(p0, p1, spans, into, depth) -> list:
    """The points of the edge from `p0` to `p1`, with every span standing out of it by
    `depth` against `into`: a tab when `into` points away from the panel, a slot when it
    points into it. The spans are measured from `p0`; a tab of `t` comes out flush with the
    far face of the panel it passes through."""
    p0 = np.asarray(p0, dtype=float)
    d = np.asarray(p1, dtype=float) - p0
    L = float(np.hypot(*d))
    if L <= 1e-12:
        return [tuple(p0), tuple(p1)]
    u = d / L
    n = np.asarray(into, dtype=float)
    pts = [tuple(p0)]
    for a, b in sorted(spans):
        a, b = max(0.0, float(a)), min(L, float(b))
        if b - a <= 1e-12:
            continue
        q = p0 + a * u
        pts += [tuple(q), tuple(q + depth * n), tuple(p0 + b * u + depth * n),
                tuple(p0 + b * u)]
    pts.append(tuple(p1))
    return pts


def _rectangle(centre, along, across, half_a, half_b) -> np.ndarray:
    """A rectangle of 2*half_a along `along` and 2*half_b along `across` about `centre`."""
    c = np.asarray(centre, dtype=float)
    a = np.asarray(along, dtype=float)
    b = np.asarray(across, dtype=float)
    return np.array([c - half_a * a - half_b * b, c + half_a * a - half_b * b,
                     c + half_a * a + half_b * b, c - half_a * a + half_b * b], dtype=float)


def _mortise(centre, along, width, depth, fit) -> np.ndarray:
    """The loop of the slot a tab of `width` by `depth` goes into: `fit` larger in both
    directions, so the tab drops in and comes out flush with the far face."""
    a = np.asarray(along, dtype=float)
    b = np.array([-a[1], a[0]], dtype=float)
    return _rectangle(centre, a, b, 0.5 * (width + fit), 0.5 * (depth + fit))


def _rect(w, h) -> np.ndarray:
    """A rectangle of `w` by `h` with its bottom left corner at the origin."""
    return np.array([[0.0, 0.0], [float(w), 0.0], [float(w), float(h)], [0.0, float(h)]],
                    dtype=float)


def _loop(pts) -> np.ndarray:
    """A closed contour without the points that sit on top of each other."""
    return boxgen._clean(np.asarray(pts, dtype=float))


def _check(kind, scale, t, fit):
    """The numbers of a piece, or the ValueError of a choice the user has to change."""
    kind = str(kind or "").strip().lower()
    if kind not in KINDS:
        raise ValueError(tr("Dollhouse furniture is a table, a chair, a bed or a cupboard."))
    try:
        scale = int(scale)
    except (TypeError, ValueError):            # nothing of the kind the settings can hold
        scale = 0
    if scale not in SCALES:
        raise ValueError(tr("A dollhouse is 1:12, 1:16 or 1:24: those are the scales here."))
    try:
        t, fit = float(t), float(fit)
    except (TypeError, ValueError):
        t = fit = float("nan")                 # nothing compares with it, the ranges catch it
    if not T_MIN <= t <= T_MAX:
        raise ValueError(tr("The sheet is between {lo} and {hi} mm thick.")
                         .format(lo=f"{T_MIN:g}", hi=f"{T_MAX:g}"))
    if not FIT_MIN <= fit <= FIT_MAX:
        raise ValueError(tr("The fit on a slot is between {lo} and {hi} mm.")
                         .format(lo=f"{FIT_MIN:g}", hi=f"{FIT_MAX:g}"))
    return kind, scale, t, fit


# --------------------------------------------------------------------------
#  the table
# --------------------------------------------------------------------------

def _leg_top(u_left, z_top, depth, spans, backwards) -> list:
    """The top edge of a leg at height `z_top`, with its tabs standing up by `depth`. The
    spans are measured from the left end of the leg; `backwards` walks the edge from its
    right end to its left, the way the contour of the frame comes round it."""
    out = []
    for s, e in (spans[::-1] if backwards else spans):
        u, v = (u_left + e, u_left + s) if backwards else (u_left + s, u_left + e)
        out += [(u, z_top), (u, z_top + depth), (v, z_top + depth), (v, z_top)]
    return out


def _leg_frame(span, leg_w, lo, mid, hi, z_top, t, notch_top, spans) -> np.ndarray:
    """The closed contour of an H-shaped leg frame of `span` long, in its own plane.

    Two legs `leg_w` wide at the ends, joined by a rail from `lo` to `hi`. Where the other
    frame crosses it the rail gives up half its depth - the upper half when `notch_top`,
    the lower half otherwise - so the two frames fill the joint between them and neither
    one runs into the other. The legs carry their tabs on the top edge, up through the top.
    """
    a = 0.5 * span - 0.5 * t          # the notch, a sheet wide, in the middle of the span
    b = 0.5 * span + 0.5 * t
    pts = [(0.0, 0.0), (leg_w, 0.0), (leg_w, lo)]
    if not notch_top:
        pts += [(a, lo), (a, mid), (b, mid), (b, lo)]
    pts += [(span - leg_w, lo), (span - leg_w, 0.0), (span, 0.0), (span, z_top)]
    pts += _leg_top(span - leg_w, z_top, t, spans, True)
    pts += [(span - leg_w, hi)]
    if notch_top:
        pts += [(b, hi), (b, mid), (a, mid), (a, hi)]
    pts += [(leg_w, hi), (leg_w, z_top)]
    pts += _leg_top(0.0, z_top, t, spans, True)
    return _loop(pts)


def _table(scale, t, fit):
    """A table: a top of four slots and two leg frames that cross-lap under its middle."""
    w, d, h = TABLE_W / scale, TABLE_D / scale, TABLE_H / scale
    leg_w = TABLE_LEG * TABLE_W / scale
    rail_h = TABLE_RAIL * TABLE_H / scale
    inset = TABLE_INSET * TABLE_D / scale
    z_top = h - t                              # the underside of the top
    mid = 0.5 * z_top
    lo, hi = mid - 0.5 * rail_h, mid + 0.5 * rail_h
    _thin("leg", min(w, d), t)
    _thin("leg", min(w - 2.0 * inset, z_top), t)
    spans = _spans(leg_w, t, "leg")

    # the top, with a slot in it for every tab of the four legs
    holes = []
    for s, e in spans:
        for x0 in (inset, w - inset - leg_w):      # the legs of the frame along the width
            holes.append(_mortise((x0 + 0.5 * (s + e), 0.5 * d), (1.0, 0.0), e - s, t, fit))
        for y0 in (inset, d - inset - leg_w):      # and the legs of the frame along the depth
            holes.append(_mortise((0.5 * w, y0 + 0.5 * (s + e)), (0.0, 1.0), e - s, t, fit))
    frame_x = _leg_frame(w - 2.0 * inset, leg_w, lo, mid, hi, z_top, t, True, spans)
    frame_y = _leg_frame(d - 2.0 * inset, leg_w, lo, mid, hi, z_top, t, False, spans)
    panels = [
        boxgen.HoledPanel(PANEL_LABELS["top"], VPath(_rect(w, d), True, filled=True),
                          boxgen._matrix(boxgen.X, boxgen.Y, boxgen.Z, (0.0, 0.0, z_top)),
                          t, {}, holes),
        boxgen.Panel(PANEL_LABELS["leg frame"], VPath(frame_x, True, filled=True),
                     boxgen._matrix(boxgen.X, boxgen.Z, -boxgen.Y,
                                    (inset, 0.5 * d + 0.5 * t, 0.0)), t, {}),
        boxgen.Panel(PANEL_LABELS["leg frame"], VPath(frame_y, True, filled=True),
                     boxgen._matrix(boxgen.Y, boxgen.Z, boxgen.X,
                                    (0.5 * w - 0.5 * t, inset, 0.0)), t, {}),
    ]
    note = tr("The two leg frames cross-lap under the top and tab up through it")
    return panels, (w, d, h), note


# --------------------------------------------------------------------------
#  the chair
# --------------------------------------------------------------------------

def _chair(scale, t, fit):
    """A chair: two side frames with a seat and a backrest tabbed through them."""
    w, d = CHAIR_W / scale, CHAIR_D / scale
    seat_h, back_h = CHAIR_SEAT / scale, CHAIR_BACK / scale
    leg_w = CHAIR_LEG * CHAIR_D / scale
    rail_h = CHAIR_RAIL * CHAIR_W / scale
    seat_b = seat_h - t                           # the underside of the seat
    lo, hi = seat_b - rail_h, seat_b              # the rail under the seat
    post = d - leg_w                              # the back post stands at the back
    _thin("side frame", min(d, back_h), t)
    _thin("seat", min(w - 2.0 * t, d), t)
    _thin("backrest", min(w - 2.0 * t, back_h - seat_h), t)
    leg_spans = _spans(leg_w, t, "seat")            # where a tab of the seat sits in a leg
    seat_spans = ([(s, e) for s, e in leg_spans]    # one on the front leg ...
                  + [(post + s, post + e) for s, e in leg_spans])   # ... and one on the post
    back_spans = _spans(back_h - seat_h, t, "backrest")

    # the side frame: a front leg, a rail under the seat and a back leg that runs up into
    # the back post, with a mortise for every tab of the seat and of the backrest
    frame = _loop([(0.0, 0.0), (leg_w, 0.0), (leg_w, lo), (post, lo), (post, 0.0), (d, 0.0),
                   (d, back_h), (post, back_h), (post, hi), (leg_w, hi), (leg_w, seat_h),
                   (0.0, seat_h)])
    holes = []
    for s, e in seat_spans:
        holes.append(_mortise((0.5 * (s + e), seat_h - 0.5 * t), (1.0, 0.0),
                              e - s, t, fit))
    for s, e in back_spans:
        holes.append(_mortise((post + 0.5 * leg_w, seat_h + 0.5 * (s + e)), (1.0, 0.0),
                              t, e - s, fit))

    # the seat and the backrest: a board between the two side frames, with a tab on every
    # side edge, out through the side frames
    def board(x0, x1, y0, y1, spans):
        left = _cut_out((x0, y0), (x0, y1), spans, (-1.0, 0.0), t)
        right = _cut_out((x1, y1), (x1, y0), _from_end(spans, y1 - y0), (1.0, 0.0), t)
        return _loop(left + right + [(x0, y0)])

    seat = board(t, w - t, 0.0, d, seat_spans)
    y0 = post + 0.5 * leg_w - 0.5 * t             # the backrest, in the middle of the post
    back = board(t, w - t, seat_h, back_h, back_spans)
    panels = [
        boxgen.HoledPanel(PANEL_LABELS["side frame"], VPath(frame, True, filled=True),
                          boxgen._matrix(boxgen.Y, boxgen.Z, boxgen.X, (0.0, 0.0, 0.0)),
                          t, {}, holes),
        boxgen.HoledPanel(PANEL_LABELS["side frame"], VPath(frame, True, filled=True),
                          boxgen._matrix(boxgen.Y, boxgen.Z, boxgen.X, (w - t, 0.0, 0.0)),
                          t, {}, holes),
        boxgen.Panel(PANEL_LABELS["seat"], VPath(seat, True, filled=True),
                     boxgen._matrix(boxgen.X, boxgen.Y, boxgen.Z, (0.0, 0.0, seat_b)), t, {}),
        boxgen.Panel(PANEL_LABELS["backrest"], VPath(back, True, filled=True),
                     boxgen._matrix(boxgen.X, boxgen.Z, -boxgen.Y, (0.0, y0 + t, 0.0)), t, {}),
    ]
    note = tr("The seat and the backrest tab through the side frames")
    return panels, (w, d, back_h), note


# --------------------------------------------------------------------------
#  the bed
# --------------------------------------------------------------------------

def _bed(scale, t, fit):
    """A bed: a headboard and a footboard, two side rails tabbed through them and a base
    whose tabs go into slots cut in the inner top of the side rails."""
    w, d, h = BED_W / scale, BED_D / scale, BED_H / scale
    head_h, foot_h = BED_HEAD / scale, BED_FOOT / scale
    y0, y1 = 2.0 * t, d - 2.0 * t                # the inner faces of the side rails
    base_len = w - 2.0 * t
    _thin("headboard", min(d, head_h), t)
    _thin("footboard", min(d, foot_h), t)
    _thin("side rail", min(base_len, h), t)
    _thin("base", min(base_len, y1 - y0), t)
    base_spans = _spans(base_len, t, "base")
    rail_spans = _spans(h, t, "side rail")

    # the side rails: boards the length of the bed between the two ends, with a tab on
    # every end, out through the headboard and the footboard, and a slot in the top for
    # every tab of the base
    top = _cut_out((base_len, h), (0.0, h),
                   [(base_len - b - 0.5 * fit, base_len - a + 0.5 * fit)
                    for a, b in _widen(base_spans, 0.0)], (0.0, -1.0), t + fit)
    rail = _loop(_cut_out((0.0, 0.0), (base_len, 0.0), (), (0.0, 1.0), 0.0)
                 + _cut_out((base_len, 0.0), (base_len, h), rail_spans, (1.0, 0.0), t)
                 + top[1:]
                 + _cut_out((0.0, h), (0.0, 0.0), _from_end(rail_spans, h),
                            (-1.0, 0.0), t)[1:])

    # the headboard and the footboard: boards across the width of the bed, with a mortise
    # in them for every tab of a side rail
    holes = []
    for s, e in rail_spans:
        for y in (1.5 * t, d - 1.5 * t):
            holes.append(_mortise((y, 0.5 * (s + e)), (1.0, 0.0), t, e - s, fit))

    # the base: a board between the two side rails, with a tab on every long edge, into
    # the slots of the rails
    base = _loop(_cut_out((t, y0), (t + base_len, y0), base_spans, (0.0, -1.0), t)
                 + [(t + base_len, y1)]
                 + _cut_out((t, y1), (t + base_len, y1), _from_end(base_spans, base_len),
                            (0.0, 1.0), t)[1:]
                 + [(t, y0)])
    panels = [
        boxgen.HoledPanel(PANEL_LABELS["headboard"], VPath(_rect(d, head_h), True, filled=True),
                          boxgen._matrix(boxgen.Y, boxgen.Z, boxgen.X, (0.0, 0.0, 0.0)),
                          t, {}, holes),
        boxgen.HoledPanel(PANEL_LABELS["footboard"], VPath(_rect(d, foot_h), True, filled=True),
                          boxgen._matrix(boxgen.Y, boxgen.Z, boxgen.X, (w - t, 0.0, 0.0)),
                          t, {}, holes),
        boxgen.Panel(PANEL_LABELS["side rail"], VPath(rail, True, filled=True),
                     boxgen._matrix(boxgen.X, boxgen.Z, -boxgen.Y, (t, 2.0 * t, 0.0)), t, {}),
        boxgen.Panel(PANEL_LABELS["side rail"], VPath(rail, True, filled=True),
                     boxgen._matrix(boxgen.X, boxgen.Z, -boxgen.Y, (t, d - t, 0.0)), t, {}),
        boxgen.Panel(PANEL_LABELS["base"], VPath(base, True, filled=True),
                     boxgen._matrix(boxgen.X, boxgen.Y, boxgen.Z, (0.0, 0.0, h - t)), t, {}),
    ]
    note = tr("The base tabs into the slots of the side rails and rests on the ledges "
              "they leave")
    return panels, (w, d, head_h), note


# --------------------------------------------------------------------------
#  the cupboard
# --------------------------------------------------------------------------

def _cupboard(scale, t, fit):
    """A cupboard: two sides with a top, a bottom and three shelves tabbed through them,
    and a back with tabs into slots of the sides."""
    w, d, h = CUP_W / scale, CUP_D / scale, CUP_H / scale
    bw = w - 2.0 * t                              # the boards, between the two sides
    sd = d - 2.0 * t                              # ... and a sheet short of the back
    y0 = t                                        # their front edge
    _thin("side", min(d, h), t)
    _thin("shelf", min(bw, sd), t)
    _thin("back", min(bw, h), t)
    board_spans = _spans(sd, t, "shelf")
    back_spans = _spans(h, t, "back")
    levels = [t + k * (h - 2.0 * t) / float(CUP_SHELVES + 1)
              for k in range(1, CUP_SHELVES + 1)]     # the shelves, evenly between

    # a board: the top, the bottom and every shelf, a sheet narrower than the cupboard and
    # a sheet short of the back, with a tab on every side edge, out through the sides
    def board():
        left = _cut_out((t, y0), (t, y0 + sd), board_spans, (-1.0, 0.0), t)
        right = _cut_out((w - t, y0 + sd), (w - t, y0), _from_end(board_spans, sd),
                         (1.0, 0.0), t)
        return _loop(left + right + [(t, y0)])

    board_loop = board()
    # the back: a board between the two sides, with a tab on every side edge, out through
    # the sides at the back of the cupboard
    back = _loop(_cut_out((0.0, 0.0), (0.0, h), back_spans, (-1.0, 0.0), t)
                 + [(bw, h)]
                 + _cut_out((bw, h), (bw, 0.0), _from_end(back_spans, h), (1.0, 0.0), t)[1:]
                 + [(0.0, 0.0)])

    # a side: a notch at the bottom and at the top for the tabs of the bottom and the top,
    # and a mortise for every tab of a shelf and of the back
    notches = [(y0 + a, y0 + b) for a, b in _widen(board_spans, fit)]
    holes = []
    for z in levels:
        for s, e in board_spans:
            holes.append(_mortise((y0 + 0.5 * (s + e), z + 0.5 * t), (1.0, 0.0), e - s, t, fit))
    for s, e in back_spans:
        holes.append(_mortise((d - 0.5 * t, 0.5 * (s + e)), (1.0, 0.0), t, e - s, fit))
    side = _loop(_cut_out((0.0, 0.0), (d, 0.0), notches, (0.0, 1.0), t + fit)
                 + [(d, h)]
                 + _cut_out((d, h), (0.0, h), [(d - b, d - a) for a, b in notches],
                            (0.0, -1.0), t + fit)[1:-1]
                 + [(0.0, 0.0)])
    panels = [
        boxgen.HoledPanel(PANEL_LABELS["side"], VPath(side, True, filled=True),
                          boxgen._matrix(boxgen.Y, boxgen.Z, boxgen.X, (0.0, 0.0, 0.0)),
                          t, {}, holes),
        boxgen.HoledPanel(PANEL_LABELS["side"], VPath(side, True, filled=True),
                          boxgen._matrix(boxgen.Y, boxgen.Z, boxgen.X, (w - t, 0.0, 0.0)),
                          t, {}, holes),
        boxgen.Panel(PANEL_LABELS["top"], VPath(board_loop, True, filled=True),
                     boxgen._matrix(boxgen.X, boxgen.Y, boxgen.Z, (0.0, 0.0, h - t)), t, {}),
        boxgen.Panel(PANEL_LABELS["bottom"], VPath(board_loop, True, filled=True),
                     boxgen._matrix(boxgen.X, boxgen.Y, boxgen.Z, (0.0, 0.0, 0.0)), t, {}),
    ]
    for z in levels:
        panels.append(boxgen.Panel(PANEL_LABELS["shelf"], VPath(board_loop, True, filled=True),
                                   boxgen._matrix(boxgen.X, boxgen.Y, boxgen.Z,
                                                  (0.0, 0.0, z)), t, {}))
    panels.append(boxgen.Panel(PANEL_LABELS["back"], VPath(back, True, filled=True),
                               boxgen._matrix(boxgen.X, boxgen.Z, -boxgen.Y, (t, d, 0.0)),
                               t, {}))
    note = tr("Everything tabs through the sides; the back tabs into slots of them")
    return panels, (w, d, h), note


# --------------------------------------------------------------------------
#  the piece
# --------------------------------------------------------------------------

#: the piece of every kind, and the size and the note that go with it
MAKERS = {"table": _table, "chair": _chair, "bed": _bed, "cupboard": _cupboard}


def doll_furniture(kind="table", scale=12, t=2.0, fit=0.1) -> dict:
    """Dollhouse furniture for the laser, at the scale of the dollhouse.

    `kind` is "table", "chair", "bed" or "cupboard"; `scale` the denominator of the ratio,
    12, 16 or 24; `t` the thickness of the sheet in millimetres and `fit` the room on a
    slot. Every part of the piece is real furniture of its full size divided by the scale,
    cut from sheet of `t` and held together with tabs in slots, so nothing needs glue.

    The result is `{"panels", "parts", "cut", "size", "note"}`:

    - "panels": the parts as boxgen panels, in their place in the piece - the 3D preview
      shows the piece as it stands, every tab through its slot;
    - "parts": the same parts flat, laid out on the worksheet, with the name of every
      part, its contour and its holes;
    - "cut": every loop of that layout, so a worksheet can put it on the cut layer;
    - "size": the (width, depth, height) of the piece in millimetres at this scale;
    - "note": one line about how the piece is put together.

    An unknown kind, a scale that is not a dollhouse scale, a sheet too thin or too thick,
    a fit too loose or a part too thin for the sheet raises ValueError.
    """
    kind, scale, t, fit = _check(kind, scale, t, fit)
    panels, size, note = MAKERS[kind](scale, t, fit)
    flat = [(p.name, np.asarray(p.points, dtype=float),
             [np.asarray(q, dtype=float) for q in getattr(p, "holes", ())]) for p in panels]
    boxes = [(q.min(axis=0), q.max(axis=0)) for _name, q, _holes in flat]
    cut, parts = [], []
    for (name, loop, holes), shift in zip(flat, egg_crate._arrange(boxes, CUT_GAP,
                                                                   per_row=CUT_ROW)):
        part = {"name": name,
                "loop": np.ascontiguousarray(loop + shift),
                "holes": [np.ascontiguousarray(q + shift) for q in holes]}
        parts.append(part)
        cut.append(part["loop"])
        cut += part["holes"]
    return {"panels": panels, "parts": parts, "cut": cut, "size": size, "note": note}