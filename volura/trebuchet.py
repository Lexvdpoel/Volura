"""Trebuchets: a small desk trebuchet for the laser, slotted together from flat parts.

No Qt in this file. It gives the trebuchet as the flat parts to cut from sheet, as boxgen
panels for the 3D preview and as the layout on the worksheet, so it can be tested on its
own and reused by the worksheet.

A **trebuchet** throws with a long arm that turns on an axle between two **A-frames**: the
arm pivots at `ratio` of its length from the counterweight end, the axle stands `pivot_h` =
0.55 × the arm above the base. The base is two long **side beams** with three **crossbars**
tenoned through them, the A-frames stand on the beams with two tabs each that pass down
through mortises in the top of their beam, and the arm turns between them on a dowel. At
the short end of the arm a **counterweight box** - an open box with finger joints - hangs
on a second dowel through an ear above the rim of its two side panels, so it swings freely
below the arm; at the long end a hole takes the **release pin** that lets the shot go. A
stack of **washers** on the axle at either side of the arm fills the room up to the A-frames,
less a millimetre of play, so the arm stays centred and the box cannot swing into a frame.

What goes wrong is a `ValueError` with a word the user can act on: an arm, ratio, sheet,
axle or fit outside its range, a base too narrow for the box, or an arm too short for the
two holes at the counterweight end.
"""
from __future__ import annotations

import math

import numpy as np

from . import boxgen, egg_crate, wine_rack
from .i18n import tr
from .vector2d import TOL, VPath, arc_points

#: mm, the arm may not be shorter or longer than this
ARM_MIN = 120.0
ARM_MAX = 400.0
ARM_DEFAULT = 200.0
#: the arm turns at this part of its length from the counterweight end, and the range
RATIO_MIN = 0.15
RATIO_MAX = 0.4
RATIO_DEFAULT = 0.25
#: mm, the inner width of the base, its range and its default
WIDTH_MIN = 10.0
WIDTH_MAX = 200.0
WIDTH_DEFAULT = 60.0
#: mm, the sheet may not be thinner or thicker than this
T_MIN = 2.0
T_MAX = 6.0
T_DEFAULT = 3.0
#: mm, the axle may not be thinner or fatter than this
AXLE_MIN = 3.0
AXLE_MAX = 10.0
AXLE_DEFAULT = 6.0
#: mm, the room on a mortise
FIT_MIN = 0.0
FIT_MAX = 0.5
FIT_DEFAULT = 0.1

#: mm, the height of the rails of the base
RAIL_H = 30.0
#: mm, the height of a crossbar and how far it stands above the bottom of the rails
BAR_H = 20.0
BAR_Z = 5.0
#: the part of the arm length the rails reach past the pivot, on either side
BASE_F = 1.2
#: the part of the arm length the axle stands above the top of the rails
PIVOT_F = 0.55
#: the part of the arm length the feet of an A-frame stand from the pivot
FOOT_F = 0.4
#: mm of play the box keeps to the sides of the base: 2 × 3 mm between the parts
PLAY = 6.0
#: mm, the release pin is a nail or a dowel of this size
PIN_D = 3.0
#: the struts of an A-frame are never thinner than this many sheet thicknesses
STRUT_F = 3.5

#: mm between two parts on the worksheet
CUT_GAP = 5.0
#: the parts per row of the layout on the worksheet
CUT_ROW = 4
#: mm, the widest layout on the worksheet may be, next to the widest part
CUT_MAX = 600.0


class _Labels:
    """The names of the parts, as the 3D model shows them - translated when they are
    asked for, so they follow the language the user picks after start-up."""

    _TEXT = {"rail": lambda: tr("Side beam"), "crossbar": lambda: tr("Crossbar"),
             "frame": lambda: tr("A-frame"), "arm": lambda: tr("Arm"),
             "box": lambda: tr("Counterweight box"), "washer": lambda: tr("Washer")}

    def __getitem__(self, kind) -> str:
        return self._TEXT[kind]()

    def keys(self):
        return self._TEXT.keys()


#: the names of the parts, as the 3D model shows them
PANEL_LABELS = _Labels()


# --------------------------------------------------------------------------
#  the contours
# --------------------------------------------------------------------------

def _rect(u0, v0, u1, v1) -> np.ndarray:
    """One rectangular hole, as a closed loop."""
    return np.ascontiguousarray(np.array([[u0, v0], [u1, v0], [u1, v1], [u0, v1]],
                                         dtype=float))


def _circle(u_c, v_c, dia) -> np.ndarray:
    """One round hole of `dia`, as a closed loop."""
    return boxgen._hole_circle(u_c, v_c, dia)[0]


def _rail_outline(length, tab_centres, tab_w, tab_d, fit) -> np.ndarray:
    """The closed contour of a rail: a rectangle with a notch at the top edge for every
    tab of an A-frame foot, `fit` wider and deeper than the tab."""
    pts: list = [(0.0, 0.0), (length, 0.0), (length, RAIL_H)]
    for u_c in sorted(tab_centres, reverse=True):          # the top edge, walked right
        a = u_c - 0.5 * (tab_w + fit)
        b = u_c + 0.5 * (tab_w + fit)
        v = RAIL_H - tab_d - fit
        pts += [(b, RAIL_H), (b, v), (a, v), (a, RAIL_H)]
    pts += [(0.0, RAIL_H)]
    return boxgen._clean(np.asarray(pts, dtype=float))


def _frame_outline(foot, tab_d, tab_w, tab_centres, apex_v) -> np.ndarray:
    """The closed contour of an A-frame: a triangle with two tabs hanging from its bottom
    edge, the feet that pass down through the mortises of the rail, and the apex that
    carries the axle hole above the pivot."""
    pts: list = [(0.0, tab_d)]
    for u_c in tab_centres:
        pts += [(u_c - 0.5 * tab_w, tab_d), (u_c - 0.5 * tab_w, 0.0),
                (u_c + 0.5 * tab_w, 0.0), (u_c + 0.5 * tab_w, tab_d)]
    pts += [(2.0 * foot, tab_d), (foot, apex_v)]
    return boxgen._clean(np.asarray(pts, dtype=float))


def _window(foot, tab_d, apex_v, strut, v_clip) -> np.ndarray | None:
    """The cut-out window of an A-frame: the triangle of its body, every side `strut`
    inside the side of the body, with the top cut flat when that would leave less than
    `strut` of material between the window and the axle hole. None when the frame is too
    small for a window and stays solid."""
    ht = apex_v - tab_d
    area = foot * ht
    per = foot + math.hypot(foot, ht)
    r_in = area / per
    k = 1.0 - strut / r_in
    if k <= 0.05:
        return None
    inc = np.array([foot, tab_d + r_in], dtype=float)
    tri = np.array([[0.0, tab_d], [2.0 * foot, tab_d], [foot, apex_v]], dtype=float)
    win = inc + k * (tri - inc)
    if float(win[:, 1].max()) <= v_clip:
        return win
    # the top is cut flat at v_clip: Sutherland-Hodgman against the half-plane v <= v_clip
    out: list = []
    n = len(win)
    for i in range(n):
        a, b = win[i], win[(i + 1) % n]
        if float(a[1]) <= v_clip:
            out.append(a)
        if (float(a[1]) <= v_clip) != (float(b[1]) <= v_clip):
            s = (v_clip - float(a[1])) / (float(b[1]) - float(a[1]))
            out.append(a + s * (b - a))
    if len(out) < 3:
        return None
    return np.ascontiguousarray(np.asarray(out, dtype=float))


def _arm_outline(length, width) -> np.ndarray:
    """The closed contour of the arm: a bar `length` long and `width` wide with rounded
    ends, so the holes at the ends keep material all round them."""
    r = 0.5 * width
    right = arc_points(np.array([length - r, r]), r, -0.5 * math.pi, 0.5 * math.pi, TOL / 4.0)
    left = arc_points(np.array([r, r]), r, 0.5 * math.pi, 1.5 * math.pi, TOL / 4.0)
    pts = np.concatenate([right, [[length - r, width], [r, width]], left])
    return boxgen._clean(np.asarray(pts, dtype=float))


def _ear(pts: np.ndarray, u_e, v_wall, v_h, w_e) -> np.ndarray:
    """The contour of a box side panel with an ear above the rim: the plain top edge rises
    as a half disc of `w_e` across around the hole at `(u_e, v_h)`, on straight sides."""
    pts = np.asarray(pts, dtype=float)
    n = len(pts)
    best = None
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        if abs(float(a[1]) - v_wall) > 1e-6 or abs(float(b[1]) - v_wall) > 1e-6:
            continue
        if abs(float(a[0]) - float(b[0])) > w_e + 2.0:
            best = (i, (i + 1) % n, float(a[0]) > float(b[0]))
            break
    if best is None:
        raise ValueError(tr("The side panel of the counterweight box has no top edge "
                            "for the ear."))
    i, j, forward = best
    r = 0.5 * w_e
    arc = [np.asarray(q, dtype=float) for q in
           arc_points(np.array([u_e, v_h]), r, 0.0, math.pi, TOL / 4.0)]
    if forward:                              # the edge is walked towards -u
        ear = [np.array([u_e + r, v_wall])] + arc + [np.array([u_e - r, v_wall])]
    else:
        ear = [np.array([u_e - r, v_wall])] + arc[::-1] + [np.array([u_e + r, v_wall])]
    out = list(pts[:i + 1]) + ear + list(pts[j:])
    return boxgen._clean(np.asarray(out, dtype=float))


# --------------------------------------------------------------------------
#  the trebuchet
# --------------------------------------------------------------------------

def washers_per_side(width, t, fit) -> int:
    """How many washers go on the axle at either side of the arm: as many as fit between
    the arm (with `fit` of room) and the A-frame, leaving at most a sheet plus a millimetre
    of play, so the arm cannot slide over to a frame."""
    room = 0.5 * width - 0.5 * t - fit
    return max(1, int((room - 1.0) // t))


def _washer_places(width, t, fit) -> list:
    """The x of every washer panel (its face towards -x), right of the arm then left."""
    n = washers_per_side(width, t, fit)
    right = [0.5 * t + fit + k * t for k in range(n)]
    left = [-0.5 * t - fit - (k + 1) * t for k in range(n)]
    return right + left


def trebuchet(arm=ARM_DEFAULT, ratio=RATIO_DEFAULT, width=WIDTH_DEFAULT, t=T_DEFAULT,
              axle_d=AXLE_DEFAULT, fit=FIT_DEFAULT) -> dict:
    """The desk trebuchet for the laser or the mill.

    `arm` is the length of the throwing arm in millimetres, `ratio` the part of its length
    the axle stands from the counterweight end, `width` the inner width between the two
    rails of the base, `t` the thickness of the sheet, `axle_d` the diameter of the axle
    dowel and `fit` the room on a mortise. Everything else follows from the arm: the axle
    stands 0.55 × the arm above the base, the rails reach 1.2 × the arm and the
    counterweight box holds 0.2 × the arm on a side.

    The result is `{"panels", "parts", "cut", "size", "dowels", "note"}`:

    - "panels": the parts as boxgen panels, in their place in the trebuchet with the arm
      horizontal and the box hanging straight down - two rails, three crossbars, two
      A-frames, the arm, the five panels of the counterweight box and the washers - for
      the 3D preview;
    - "parts": the same parts flat, laid out on the worksheet, with the name of every
      part, its contour and its holes;
    - "cut": every loop of that layout, so a worksheet can put it on the cut layer;
    - "size": the (width, depth, height) of the trebuchet in millimetres;
    - "dowels": the axle and the hanger dowel, as (name, length) pairs - each one through
      both outer parts and 2 mm out on either side;
    - "note": one line about how the box hangs.
    """
    arm, width, t = float(arm), float(width), float(t)
    ratio, axle_d, fit = float(ratio), float(axle_d), float(fit)
    if not ARM_MIN <= arm <= ARM_MAX:
        raise ValueError(tr("A trebuchet arm is between {lo} and {hi} mm long.")
                         .format(lo=f"{ARM_MIN:g}", hi=f"{ARM_MAX:g}"))
    if not RATIO_MIN <= ratio <= RATIO_MAX:
        raise ValueError(tr("The arm turns at {lo} to {hi} of its length from the "
                            "counterweight end.").format(lo=f"{RATIO_MIN:g}",
                                                         hi=f"{RATIO_MAX:g}"))
    if not T_MIN <= t <= T_MAX:
        raise ValueError(tr("The sheet is between {lo} and {hi} mm thick.")
                         .format(lo=f"{T_MIN:g}", hi=f"{T_MAX:g}"))
    if not AXLE_MIN <= axle_d <= AXLE_MAX:
        raise ValueError(tr("The axle is between {lo} and {hi} mm across.")
                         .format(lo=f"{AXLE_MIN:g}", hi=f"{AXLE_MAX:g}"))
    if not FIT_MIN <= fit <= FIT_MAX:
        raise ValueError(tr("The fit is between {lo} and {hi} mm.")
                         .format(lo=f"{FIT_MIN:g}", hi=f"{FIT_MAX:g}"))
    if not WIDTH_MIN <= width <= WIDTH_MAX:
        raise ValueError(tr("The base of a trebuchet is between {lo} and {hi} mm wide inside.")
                         .format(lo=f"{WIDTH_MIN:g}", hi=f"{WIDTH_MAX:g}"))

    # -- the box and what it needs of the base
    box_in = 0.2 * arm                       # the inner size of the counterweight box
    box_w = box_in + 2.0 * t                 # its width across, ear to ear
    box_h = box_in + t                       # its height: the walls on the bottom
    if width < t + box_w + PLAY:
        raise ValueError(tr("The counterweight box does not fit between the sides: "
                            "make the base wider"))

    # -- the arm: its width, its holes and where the box hangs from it
    arm_w = max(0.08 * arm, 3.0 * t)
    r_h = 0.5 * (axle_d + fit)               # the radius of the axle and hanger holes
    u_lo, u_hi = r_h + 2.0, ratio * arm - 2.0 * r_h - 2.0
    if u_hi < u_lo:
        raise ValueError(tr("The arm is too short for the two holes at the counterweight "
                            "end: make the arm longer or the axle thinner"))
    u_hang = min(max(u_lo, arm_w), u_hi)     # the hanger hole, a width from the short end
    u_pin = arm - max(0.5 * arm_w + 3.0, 8.0)   # the release pin, near the long end
    e_h = 0.5 * arm_w + 4.0                  # the ear: the rim hangs this far below the arm

    # -- the height of the axle: 0.55 of the arm, raised when the box would not clear
    #    the crossbars with the arm vertical and the box hanging straight down
    pivot_h = PIVOT_F * arm
    drop = ratio * arm - u_hang              # the hanger hole below the axle, vertical arm
    low = pivot_h + RAIL_H - drop - e_h - box_h
    want = BAR_Z + BAR_H + 2.0
    raised = low < want
    if raised:
        pivot_h += want - low
    axle_z = RAIL_H + pivot_h
    y_h = u_hang - ratio * arm               # the hanger hole behind the axle, horizontal arm

    # -- the base: two rails with the tabs of the A-frames and the crossbars in them
    base_l = BASE_F * arm
    y_c = 0.4 * base_l                       # the front and back crossbars
    foot = FOOT_F * arm
    tab_w, tab_d = 3.0 * t, 2.0 * t
    tab_off = foot - 0.5 * tab_w             # the tabs, flush with the feet of the frame
    fw = boxgen.FINGER_FACTOR * t

    # -- the A-frame: the triangle, its window and the axle hole in its apex
    head = 3.0 * t + r_h + 2.0               # the apex above the axle: 3t over the hole
    apex_v = tab_d + pivot_h + head
    strut = STRUT_F * t
    v_clip = tab_d + pivot_h - r_h - strut   # the window stays this far below the axle
    frame_loop = _frame_outline(foot, tab_d, tab_w, [0.5 * tab_w, 2.0 * foot - 0.5 * tab_w],
                                apex_v)
    window = _window(foot, tab_d, apex_v, strut, v_clip)
    axle_hole = _circle(foot, tab_d + pivot_h, axle_d + fit)

    # -- the arm and the washers
    arm_loop = _arm_outline(arm, arm_w)
    arm_holes = [_circle(u_hang, 0.5 * arm_w, axle_d + fit),
                 _circle(ratio * arm, 0.5 * arm_w, axle_d + fit),
                 _circle(u_pin, 0.5 * arm_w, PIN_D + fit)]
    wash_od = 2.5 * axle_d

    # -- the counterweight box: five finger-jointed panels, the two sides with an ear
    boxes = boxgen.box_panels(box_in, box_in, box_in, t, lid="none")
    ear_w = axle_d + 2.0 * t + 2.0
    wall = box_h - t                         # the rim: the top of the side panels
    side = [p for p in boxes if str(p.name) in (boxgen.PANEL_LABELS["left"],
                                                boxgen.PANEL_LABELS["right"])]
    off = np.array([-0.5 * box_w, y_h - 0.5 * box_w, axle_z - t - wall - e_h], dtype=float)
    panels: list = []
    for sx in (-0.5 * width - t, 0.5 * width):
        rail_holes = [_rect(0.5 * base_l + y - 0.5 * (t + fit), BAR_Z - 0.5 * fit,
                            0.5 * base_l + y + 0.5 * (t + fit), BAR_Z + BAR_H + 0.5 * fit)
                      for y in (-y_c, 0.0, y_c)]
        rail = boxgen.HoledPanel(PANEL_LABELS["rail"],
                                 VPath(_rail_outline(base_l, [0.5 * base_l - tab_off,
                                                              0.5 * base_l + tab_off],
                                                     tab_w, tab_d, fit), True, filled=True),
                                 boxgen._matrix(boxgen.Y, boxgen.Z, boxgen.X,
                                                (sx, -0.5 * base_l, 0.0)), t, {}, rail_holes)
        panels.append(rail)
    for sy in (y_c, 0.0, -y_c):
        panels.append(boxgen.Panel(PANEL_LABELS["crossbar"],
                                   VPath(wine_rack._board_outline(width, BAR_H, t, fw),
                                         True, filled=True),
                                   boxgen._matrix(boxgen.X, boxgen.Z, -boxgen.Y,
                                                  (-0.5 * width, sy + 0.5 * t, BAR_Z)),
                                   t, {}))
    for sx in (-0.5 * width - t, 0.5 * width):
        holes = [window, axle_hole] if window is not None else [axle_hole]
        panels.append(boxgen.HoledPanel(PANEL_LABELS["frame"],
                                        VPath(frame_loop, True, filled=True),
                                        boxgen._matrix(boxgen.Y, boxgen.Z, boxgen.X,
                                                       (sx, -foot, RAIL_H - tab_d)), t, {},
                                        [np.ascontiguousarray(q, dtype=float) for q in holes]))
    panels.append(boxgen.HoledPanel(PANEL_LABELS["arm"],
                                    VPath(arm_loop, True, filled=True),
                                    boxgen._matrix(boxgen.Y, boxgen.Z, boxgen.X,
                                                   (-0.5 * t, -ratio * arm,
                                                    axle_z - 0.5 * arm_w)), t, {}, arm_holes))
    for p in boxes:
        if p in side:
            pts = _ear(np.asarray(p.points, dtype=float), 0.5 * box_w, wall,
                       wall + e_h, ear_w)
            hole = _circle(0.5 * box_w, wall + e_h, axle_d + fit)
            M = np.array(p.matrix(), dtype=float, copy=True)
            M[:3, 3] += off
            panels.append(boxgen.HoledPanel(f"{PANEL_LABELS['box']} - {p.name}",
                                            VPath(pts, True, filled=True), M, t, {}, [hole]))
        else:
            M = np.array(p.matrix(), dtype=float, copy=True)
            M[:3, 3] += off
            panels.append(boxgen.Panel(f"{PANEL_LABELS['box']} - {p.name}",
                                       VPath(np.asarray(p.points, dtype=float), True,
                                             filled=True), M, t, {}))
    for sx in _washer_places(width, t, fit):
        panels.append(boxgen.HoledPanel(PANEL_LABELS["washer"],
                                        VPath(_circle(0.0, 0.0, wash_od), True, filled=True),
                                        boxgen._matrix(boxgen.Y, boxgen.Z, boxgen.X,
                                                       (sx, 0.0, axle_z)), t, {},
                                        [_circle(0.0, 0.0, axle_d + fit)]))

    # -- the flat parts, laid out in rows on the worksheet, no wider than the widest part
    flat = [(p.name, np.asarray(p.points, dtype=float),
             [np.asarray(h, dtype=float) for h in getattr(p, "holes", ())]) for p in panels]
    boxes2 = [(q.min(axis=0), q.max(axis=0)) for _name, q, _holes in flat]
    wide = max(float(hi[0] - lo[0]) for lo, hi in boxes2)
    limit = max(CUT_MAX, wide)
    per_row = CUT_ROW
    while per_row > 1:
        cuts, _parts = _layout(flat, boxes2, per_row)
        if max(float(q[:, 0].max()) for q in cuts) <= limit:
            break
        per_row -= 1
    cut, parts = _layout(flat, boxes2, per_row)

    arr = np.vstack([np.asarray(p.placed(), dtype=float) for p in panels])
    lo, hi = arr.min(axis=0), arr.max(axis=0)
    dowels = [(tr("Axle dowel"), width + 2.0 * t + 4.0),
              (tr("Hanger dowel"), box_w + 4.0)]
    if raised:
        note = tr("The axle stands {d} mm higher than 0.55 of the arm, so the box clears "
                  "the crossbars").format(d=f"{want - low:g}")
    else:
        note = tr("The counterweight box swings freely below the arm")
    return {"panels": panels, "parts": parts, "cut": cut,
            "size": (float(hi[0] - lo[0]), float(hi[1] - lo[1]), float(hi[2] - lo[2])),
            "dowels": dowels, "note": note}


def _layout(flat, boxes2, per_row):
    """The parts flat on the worksheet and every loop of them, in rows of `per_row`."""
    cut, parts = [], []
    for (name, loop, holes), shift in zip(flat, egg_crate._arrange(boxes2, CUT_GAP,
                                                                   per_row=per_row)):
        part = {"name": name,
                "loop": np.ascontiguousarray(loop + shift),
                "holes": [np.ascontiguousarray(q + shift) for q in holes]}
        parts.append(part)
        cut.append(part["loop"])
        cut += part["holes"]
    return cut, parts