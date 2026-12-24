"""Periscopes for the laser: a long tube that lets you look over a wall.

A periscope is a tall square tube with an opening near the top at the front and an
opening near the bottom at the back, and two mirrors at 45° inside. The light path, in
plain words: light from ahead enters the top window on the front, the top mirror sends
it straight down the tube, the bottom mirror sends it backwards out of the bottom
window on the back, into the eye of someone standing behind the periscope and looking
forward over a wall - so the person sees what is happening on the other side without
showing themselves.

The tube itself (all millimetres, `periscope` below): a closed box with finger joints
(`boxgen.box_panels`, top and bottom closed) standing upright. The inner width is the
mirror width plus `fit` on each side; the inner depth is `(mirror_h + mirror_t) ×
cos 45°` plus `fit` on each side, so a mirror lying at 45° - its thickness too, which
its corners carry across - spans the depth exactly with its play;
the inner height is `length − 2t`. The front carries a window of `mirror_w − 4` wide
and `mirror_h × sin 45° − 4` high near the top (its top edge `t + 2` below the inner
top), the back the same window near the bottom (its bottom edge `t + 2` above the
inner bottom); both leave a margin of `t` to the finger joints.

The mirror holders: each mirror rests on a slope of 45° made of two side strips (one
glued on the left wall, one on the right), a parallelogram 8 mm wide along the 45°
line, and a **keeper** strip above it (also 45°, on each side, `mirror_t + fit` above
the slope strip) that holds the mirror in a 45° slot between slope and keeper - four
strips per mirror. The top mirror faces down-front, its reflecting side towards the
front window and down; the bottom mirror faces up-back. The mirror itself is not cut -
it is bought or cut from acrylic - so its size is in the note; with `cut_mirrors` two
mirror-sized rectangles are added for those who laser mirror acrylic.

Every part carries its place in 3D (the mirrors as panels too, for the preview), so
the worksheet, the export and the 3D model reuse them as they do for the pinhole
camera.
"""
from __future__ import annotations

import math

import numpy as np

from .boxgen import HoledPanel, Panel, _matrix, box_panels
from .i18n import tr
from .vector2d import VPath

#: mm, the smallest and the largest side of a mirror (mirror_h is the side that lies
#: along the slope of 45°)
MIRROR_MIN, MIRROR_MAX = 20.0, 150.0
#: mm, the thinnest and the thickest mirror glass or acrylic
MIRROR_T_MIN, MIRROR_T_MAX = 1.0, 6.0
#: mm, the smallest and the largest outer height of the tube
LENGTH_MIN, LENGTH_MAX = 150.0, 1000.0
#: mm, the thinnest and the thickest sheet a periscope is cut from
T_MIN, T_MAX = 3.0, 6.0
#: mm, the play of the mirrors in the tube, 0 to 0.5 per side
FIT_MIN, FIT_MAX = 0.0, 0.5
#: mm, the margin of the window to the mirror all round and of the window edge to the
#: inner top and bottom
WINDOW_MARGIN, WINDOW_GAP = 2.0, 2.0
#: mm, the width of a slope or keeper strip across the 45° line
STRIP_W = 8.0
#: mm of room a holder strip keeps to the walls of the tube
STRIP_ROOM = 0.5
#: mm between two parts on the worksheet, and the widest a row of them may be
CUT_GAP, ROW_MAX = 5.0, 600.0

S45 = math.sqrt(0.5)        # sin 45° = cos 45°


class _Labels:
    """The names of the parts, as the 3D model shows them - translated when they are
    asked for, so they follow the language the user picks after start-up."""

    _TEXT = {"bottom": lambda: tr("Bottom"), "front": lambda: tr("Front"),
             "left": lambda: tr("Left"), "right": lambda: tr("Right"),
             "top": lambda: tr("Top"), "back": lambda: tr("Back"),
             "mirror slope": lambda: tr("Mirror slope"),
             "mirror keeper": lambda: tr("Mirror keeper"),
             "mirror": lambda: tr("Mirror")}

    def __getitem__(self, kind) -> str:
        return self._TEXT[kind]()

    def keys(self):
        return self._TEXT.keys()


#: the names of the parts, as the 3D model shows them
PART_LABELS = _Labels()

X = np.array([1.0, 0.0, 0.0])
Y = np.array([0.0, 1.0, 0.0])
Z = np.array([0.0, 0.0, 1.0])

#: the normal of the top mirror (front and down) and of the bottom one (back and up)
N_TOP = np.array([0.0, -1.0, -1.0]) / math.sqrt(2.0)
N_BOT = np.array([0.0, 1.0, 1.0]) / math.sqrt(2.0)
#: the direction of the 45° slope: from the front-high end to the back-low end
D45 = np.array([0.0, 1.0, -1.0]) / math.sqrt(2.0)


def _rect(x0, y0, x1, y1) -> np.ndarray:
    """A rectangle as a closed loop, counter-clockwise."""
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)


def _ccw(loop) -> np.ndarray:
    """The loop counter-clockwise, so every part is drawn the same way round."""
    p = np.asarray(loop, dtype=float)
    x, y = p[:, 0], p[:, 1]
    if float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)) < 0.0:
        p = p[::-1]
    return np.ascontiguousarray(p)


def _parallelogram(p0, along, across, length, width) -> np.ndarray:
    """A parallelogram as a closed loop: the corner `p0`, then `length` along `along`
    and `width` across `across` (both unit vectors in the plane of the part)."""
    p0 = np.asarray(p0, dtype=float)
    a = np.asarray(along, dtype=float) * float(length)
    b = np.asarray(across, dtype=float) * float(width)
    return _ccw([p0, p0 + a, p0 + a + b, p0 + b])


def _unplace(M, x, z):
    """A point (x, z) of the face of a panel, back into the plane of the panel where
    its holes are cut: the place matrix turned back onto the base plane."""
    M = np.asarray(M, dtype=float)
    R, off = M[:3, :3], M[:3, 3]
    world = np.array([float(x), float(off[1]), float(z)])
    loc = R.T @ (world - off)
    return (float(loc[0]), float(loc[1]))


def _check(mirror_w, mirror_h, mirror_t, length, t, fit):
    """The numbers of the periscope as they are used further on, or a ValueError that
    says what is wrong with them."""
    mirror_w = MIRROR_MIN if mirror_w is None else float(mirror_w)
    mirror_h = MIRROR_MIN if mirror_h is None else float(mirror_h)
    mirror_t = MIRROR_T_MIN if mirror_t is None else float(mirror_t)
    length = LENGTH_MIN if length is None else float(length)
    t, fit = float(t), float(fit)
    for name, value, lo, hi in (
            (tr("The width of the mirror"), mirror_w, MIRROR_MIN, MIRROR_MAX),
            (tr("The height of the mirror"), mirror_h, MIRROR_MIN, MIRROR_MAX),
            (tr("The thickness of the mirror"), mirror_t, MIRROR_T_MIN, MIRROR_T_MAX),
            (tr("The length of the periscope"), length, LENGTH_MIN, LENGTH_MAX),
            (tr("The sheet of a periscope"), t, T_MIN, T_MAX),
            (tr("The fit"), fit, FIT_MIN, FIT_MAX)):
        if not lo <= value <= hi:
            raise ValueError(tr("{name} is between {lo:g} and {hi:g} mm.")
                             .format(name=name, lo=lo, hi=hi))
    if length < 2.0 * mirror_h * S45 + 4.0 * t + 20.0:
        raise ValueError(tr("The periscope is too short for these mirrors"))
    return mirror_w, mirror_h, mirror_t, length, t, fit


def _strip_span(mirror_h, mid, side, lo_y, hi_y, lo_z, hi_z):
    """The longest holder strip that fits: a parallelogram STRIP_W wide along the 45°
    line through `mid` (a point in y and z), its material towards `side`, its edge
    somewhere along that line between the walls. Returns (length, shift) or None: the
    shift slides the edge along the line, so a short tube still gets a strip."""
    a = D45[1:]                       # along the 45° line, in y and z
    b = np.asarray(side, dtype=float)[1:] * STRIP_W
    mid = np.asarray(mid, dtype=float)
    length = min(30.0, mirror_h)
    while length >= 4.0:
        # the four corners of the strip for a shift s along the line: the edge runs
        # from mid + (s - length/2) a to mid + (s + length/2) a, then STRIP_W across
        lo_s, hi_s, ok = -1e9, 1e9, True
        for e in (-0.5 * length, 0.5 * length):
            for q in (0.0, 1.0):
                p = mid + e * a + q * b
                for k, (lo, hi) in enumerate(((lo_y, hi_y), (lo_z, hi_z))):
                    # p[k] moves with the shift as s * a[k]; require lo <= p[k] + s a[k]
                    v, ak = p[k], a[k]
                    if ak > 1e-12:
                        lo_s = max(lo_s, (lo - v) / ak)
                        hi_s = min(hi_s, (hi - v) / ak)
                    elif ak < -1e-12:
                        lo_s = max(lo_s, (hi - v) / ak)
                        hi_s = min(hi_s, (lo - v) / ak)
                    elif not lo <= v <= hi:
                        ok = False
        if ok and lo_s <= hi_s:
            return (length, min(max(0.0, lo_s), hi_s))
        length -= 0.5
    return None


# --------------------------------------------------------------------------
#  the periscope
# --------------------------------------------------------------------------

def periscope(mirror_w=50.0, mirror_h=70.0, mirror_t=2.0, length=400.0, t=3.0,
              fit=0.2, cut_mirrors=False) -> dict:
    """A periscope for the laser: the flat parts and the periscope in 3D.

    `mirror_w` × `mirror_h` (20 to 150 mm) is the size of one of the two mirrors,
    `mirror_h` the side that lies along the slope of 45°; `mirror_t` (1 to 6 mm) the
    thickness of the glass or acrylic. `length` (150 to 1000 mm) is the outer height of
    the tube, `t` the sheet thickness (3 to 6 mm) and `fit` the play of the mirrors in
    the tube (0 to 0.5 mm per side). `cut_mirrors` adds two mirror-sized rectangles for
    those who laser their mirrors from acrylic instead of buying them.

    The result holds `"panels"` - every part, the mirrors included, in the place it
    stands in the periscope - `"parts"` the parts to cut with their name and the loops
    to cut, `"cut"` the flat parts laid out in rows, `"mirrors"` the two mirror
    rectangles (empty unless `cut_mirrors`), `"size"` the outer (width, depth, height)
    of the tube, `"offset"` the vertical distance between the centres of the two
    windows and `"note"` a short word about the mirrors it needs.
    """
    mirror_w, mirror_h, mirror_t, length, t, fit = _check(mirror_w, mirror_h, mirror_t,
                                                          length, t, fit)
    iw = mirror_w + 2.0 * fit                     # the inner size of the tube
    # a mirror at 45° spans the depth: its length and, at its corners, its thickness
    idp = (mirror_h + mirror_t) * S45 + 2.0 * fit
    ih = length - 2.0 * t
    W, D, H = iw + 2.0 * t, idp + 2.0 * t, length
    ww = mirror_w - 2.0 * WINDOW_MARGIN           # the window: the mirror less its margin
    wh = mirror_h * S45 - 2.0 * WINDOW_MARGIN
    x0, x1 = 0.5 * W - 0.5 * ww, 0.5 * W + 0.5 * ww
    z_top1 = H - t - (t + WINDOW_GAP)             # the top edge of the front window
    z_top0 = z_top1 - wh
    z_bot0 = t + (t + WINDOW_GAP)                 # the bottom edge of the back window
    z_bot1 = z_bot0 + wh
    z_win_top = 0.5 * (z_top0 + z_top1)
    z_win_bot = 0.5 * (z_bot0 + z_bot1)

    # -- the tube: a closed box with finger joints, standing upright; the front carries
    #    the window near the top, the back the one near the bottom
    panels = box_panels(iw, idp, ih, t, lid="closed")
    sleeve, parts = [], []

    def add(name, loop, M, thickness=t, holes=()):
        """One part: its name, the loop to cut, its place in 3D and its thickness."""
        loop = _ccw(loop)
        holes = [np.ascontiguousarray(np.asarray(q, dtype=float)) for q in holes]
        if holes:
            sleeve.append(HoledPanel(name, VPath(loop, True, filled=True), M, thickness,
                                     {}, holes))
        else:
            sleeve.append(Panel(name, VPath(loop, True, filled=True), M, thickness, {}))
        parts.append({"name": name, "cut": [loop] + holes})

    win = {"front": _rect(x0, z_top0, x1, z_top1), "back": _rect(x0, z_bot0, x1, z_bot1)}
    for i, kind in ((0, "bottom"), (1, "front"), (2, "back"), (3, "left"),
                    (4, "right"), (5, "top")):
        p = panels[i]
        name = PART_LABELS[kind]
        M = np.array(p.matrix(), dtype=float)
        loop = np.ascontiguousarray(p.points, dtype=float)
        holes = []
        if kind in win:
            # the window lies in the face of the panel: map it back into the plane of
            # the panel, where the hole is cut
            holes = [np.array([_unplace(M, q[0], q[1]) for q in win[kind]])]
            sleeve.append(HoledPanel(name, VPath(loop, True, filled=True), M, t, p.edges,
                                     list(holes)))
        else:
            sleeve.append(Panel(name, VPath(loop, True, filled=True), M, t, p.edges))
        parts.append({"name": name, "cut": [loop] + holes})

    # -- the mirror holders: each mirror rests on a slope of 45° made of two side
    #    strips, and a keeper strip above it holds it in a 45° slot between slope and
    #    keeper - four strips per mirror, glued inside the left and the right wall.
    #    The strips are parallelograms STRIP_W wide along the 45° line; their 45° edge
    #    lies in the plane the mirror rests on (the back of the mirror for the slope,
    #    mirror_t + fit above it for the keeper) and their material lies on the side
    #    away from the mirror.
    lo_y, hi_y = t + STRIP_ROOM, D - t - STRIP_ROOM
    lo_z, hi_z = t + STRIP_ROOM, H - t - STRIP_ROOM
    for nrm, z_c in ((N_TOP, z_win_top), (N_BOT, z_win_bot)):
        ctr = np.array([0.5 * W, 0.5 * D, z_c], dtype=float)
        slope = ctr - 0.5 * mirror_t * nrm                 # the plane the mirror rests on
        keeper = ctr + (0.5 * mirror_t + fit) * nrm        # the plane above the mirror
        for label, plane, side in (("mirror slope", slope, -nrm),
                                   ("mirror keeper", keeper, nrm)):
            mid = np.array([plane[1], plane[2]], dtype=float)
            span = _strip_span(mirror_h, mid, side, lo_y, hi_y, lo_z, hi_z)
            if span is None:
                raise ValueError(tr("There is no room for the mirror holders "
                                    "in this periscope"))
            ln, shift = span
            p0 = np.array([0.0, 0.0]) + shift * D45[1:] - 0.5 * ln * D45[1:]
            loop = _parallelogram(mid + p0, D45[1:], side[1:], ln, STRIP_W)
            for x_off in (t, W - 2.0 * t):
                add(PART_LABELS[label], loop, _matrix(Y, Z, X, (x_off, 0.0, 0.0)))

    # -- the mirrors themselves: not cut, bought or cut from acrylic; as panels they
    #    stand in the tube for the 3D preview, mirror_t thick, their middle in the
    #    middle of the tube at 45°
    for nrm, z_c in ((N_TOP, z_win_top), (N_BOT, z_win_bot)):
        ctr = np.array([0.5 * W, 0.5 * D, z_c], dtype=float)
        y_col = np.cross(nrm, X)
        M = _matrix(X, y_col, nrm, ctr - 0.5 * mirror_t * nrm)
        sleeve.append(Panel(PART_LABELS["mirror"],
                            VPath(_rect(-0.5 * mirror_w, -0.5 * mirror_h,
                                        0.5 * mirror_w, 0.5 * mirror_h), True,
                                  filled=True), M, mirror_t, {}))

    # -- the flat parts, laid out in rows with a gap between them
    cut, x, y, row_h = [], 0.0, 0.0, 0.0
    for part in parts:
        pts = np.vstack([np.asarray(q, dtype=float) for q in part["cut"]])
        lo = pts.min(axis=0)
        pw = float(pts[:, 0].max() - lo[0])
        if x > 0.0 and x + pw > ROW_MAX:
            x = 0.0
            y += row_h + CUT_GAP
            row_h = 0.0
        shift = np.array([x - float(lo[0]), y - float(lo[1])], dtype=float)
        for q in part["cut"]:
            cut.append(np.ascontiguousarray(np.asarray(q, dtype=float) + shift))
        x += pw + CUT_GAP
        row_h = max(row_h, float(pts[:, 1].max() - lo[1]))

    # -- the mirrors to cut, for those who laser them from acrylic instead of buying
    #    them: two mirror-sized rectangles, on a layer of their own
    mirrors = []
    if cut_mirrors:
        # in a row of their own above the layout, clear of the parts and of each other
        y_m = max(float(np.asarray(q)[:, 1].max()) for q in cut) + CUT_GAP
        for k in range(2):
            x_m = k * (mirror_w + CUT_GAP)
            mirrors.append(_rect(x_m, y_m, x_m + mirror_w, y_m + mirror_h))

    note = tr("Two mirrors of {w} × {h} mm; the view rises {d} mm").format(
        w=f"{mirror_w:g}", h=f"{mirror_h:g}", d=f"{round(z_win_top - z_win_bot):g}")
    return {"panels": sleeve, "parts": parts, "cut": cut, "mirrors": mirrors,
            "size": (W, D, H), "offset": z_win_top - z_win_bot, "note": note}