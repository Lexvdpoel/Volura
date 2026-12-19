"""Big signs in tiles: a shape larger than the bed or the sheet, cut into tiles.

A sign of a metre wide does not fit on a 300 x 200 bed, so it is cut along a grid of
vertical and horizontal seams into pieces that do fit, and the seams get interlocking
joints - dovetails or puzzle knobs - so the sign goes back together and gets glued.
The selection is read with the even-odd rule, so the holes of a shape stay holes, and
every piece is the selection clipped by one cell of the grid, bounded by the seam
polylines: one cut line per seam, the piece on the left or below gets the tails, the
one on the right or above the sockets, so the two neighbours are cut by the same line
and fit exactly (the kerf is the play; `fit` widens the socket by fit/2 on each flank).

`tile` works on point loops in millimetres and has no Qt in it. The seams are spread
evenly - the fewest columns and rows that fit, equally over the bounding box - and a
joint is only placed where the seam runs through material at least twice the joint
size and the joint itself stays clear of the outline and the holes; a seam that
crosses a thin stroke of a letter stays straight there.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import manifold3d as mf
import numpy as np

from .i18n import tr
from .vector2d import polygon_area

#: the joints a seam can get
JOINTS = ("straight", "dovetail", "puzzle")
#: mm, the joint size the dialog offers
SIZE_MIN, SIZE_MAX = 4.0, 40.0
#: mm, the joint size a tile starts at
DEFAULT_SIZE = 12.0
#: degrees the flanks of a dovetail make with the normal of the seam
FLANK_DEG = 14.0
#: the neck of a puzzle knob, as a fraction of the joint size
NECK = 0.6
#: mm, how far a joint may come within the outline or a hole of the selection
CLEARANCE = 0.1
#: mm between two sample points when a joint is checked against the selection
SAMPLE = 0.5
#: the points of a puzzle knob arc
ARC_STEPS = 24


@dataclass
class Tile:
    """One piece of the sign: the closed loops with their holes, where it sat and what
    it is called. `loops` starts with the outer boundaries (counter-clockwise) and the
    holes (clockwise) follow, as `vector2d.regions` gives them; `point` is where the
    label goes: inside the piece, at its widest place."""

    loops: list = field(default_factory=list)
    row: int = 0
    col: int = 0
    label: str = ""
    point: tuple = (0.0, 0.0)

    @property
    def area(self) -> float:
        """The area of the piece: the holes count negative."""
        return float(sum(polygon_area(L) for L in self.loops))


def joint_depth(joint, size) -> float:
    """How far a joint of this kind reaches across the seam, in mm."""
    if joint == "straight":
        return 0.0
    if joint in ("dovetail", "puzzle"):
        return float(size)
    raise ValueError(f"unknown joint {joint!r}")


# --------------------------------------------------------------------------
#  the plan: how many columns and rows, and where the seams are
# --------------------------------------------------------------------------

def _selection(loops) -> list:
    """The loops of the selection as flat arrays; there must be something to split."""
    out = []
    for q in loops:
        p = np.ascontiguousarray(np.asarray(q, dtype=float).reshape(-1, 2))
        if len(p) >= 3:
            out.append(p)
    if not out:
        raise ValueError(tr("Select the closed shapes to split into tiles first."))
    return out


def _plan(sel, tile_w, tile_h, joint, size, margin):
    """The grid: the fewest columns and rows that fit, and the seam positions.

    The usable area is the tile minus the margin on each side, and a piece with knobs
    on both sides may reach one joint depth past its cell, so a cell is planned at the
    usable area minus the joint depth. Raises when there is nothing to split, the
    selection already fits on one tile or the tile is too small for the joints.
    """
    usable_w = float(tile_w) - 2.0 * float(margin)
    usable_h = float(tile_h) - 2.0 * float(margin)
    if usable_w < 3.0 * size or usable_h < 3.0 * size:
        raise ValueError(tr("The tile is smaller than three joint sizes."))
    pts = np.vstack(sel)
    x0, y0 = (float(v) for v in pts.min(axis=0))
    x1, y1 = (float(v) for v in pts.max(axis=0))
    if x1 - x0 <= usable_w + 1e-9 and y1 - y0 <= usable_h + 1e-9:
        raise ValueError(tr("It fits on one tile, nothing to split"))
    depth = joint_depth(joint, size)
    cols = max(1, int(math.ceil((x1 - x0) / max(1e-9, usable_w - depth))))
    rows = max(1, int(math.ceil((y1 - y0) / max(1e-9, usable_h - depth))))
    xs = [x0 + i * (x1 - x0) / cols for i in range(cols + 1)]
    ys = [y0 + i * (y1 - y0) / rows for i in range(rows + 1)]
    return cols, rows, xs, ys


def plan_grid(loops, tile_w, tile_h, joint="dovetail", size=None, margin=5.0):
    """The number of columns and rows `tile` would cut the selection in.

    The same ValueErrors as `tile` when there is nothing to split, the selection fits
    on one tile already or the tile is too small; the dialog uses this for its line
    under the dials before anything is cut.
    """
    sel = _selection(loops)
    size = DEFAULT_SIZE if size is None else float(size)
    cols, rows, _xs, _ys = _plan(sel, tile_w, tile_h, joint, size, margin)
    return cols, rows


# --------------------------------------------------------------------------
#  the joints
# --------------------------------------------------------------------------

def _profiles(joint, size, fit, depth):
    """The profile of one joint in its own frame: (across, along), the seam on across
    = 0 and the joint centred on along = 0, pointing in +across. The tail and the
    socket: the socket is the tail widened by fit/2 on each flank."""
    if joint == "straight":
        return [], []
    if joint == "dovetail":
        # a dovetail is narrow at the seam and wide at its tip, so the neighbour cannot
        # pull it out sideways: `size` is the width at the tip
        w2 = 0.5 * size
        rw = w2 - depth * math.tan(math.radians(FLANK_DEG))
        tail = [(0.0, -rw), (depth, -w2), (depth, w2), (0.0, rw)]
        sock = [(0.0, -rw - 0.5 * fit), (depth, -w2 - 0.5 * fit),
                (depth, w2 + 0.5 * fit), (0.0, rw + 0.5 * fit)]
        return tail, sock

    def knob(rr, nn):
        """A round head of radius `rr` on a neck of half-width `nn`, in front of the
        seam, as points from root to root."""
        cx = depth - rr
        xe = cx + math.sqrt(max(0.0, rr * rr - nn * nn))
        theta = math.atan2(nn, xe - cx)
        arc = [(cx + rr * math.cos(t), rr * math.sin(t))
               for t in np.linspace(-theta, theta, ARC_STEPS + 1)]
        return [(0.0, -nn)] + arc + [(0.0, nn)]

    r = 0.5 * size
    tail = knob(r, 0.5 * NECK * size)
    sock = knob(r + 0.5 * fit, 0.5 * NECK * size + 0.5 * fit)
    return tail, sock


def _place(prof, s, c0, axis):
    """A profile from `_profiles` on the seam `s` at centre `c0`: a vertical seam runs
    in y and the joint points in +x, a horizontal seam runs in x and points in +y."""
    if axis == "v":
        return [(s + w, c0 + u) for w, u in prof]
    return [(c0 + u, s + w) for w, u in prof]


def _runs(loops, axis, s):
    """The intervals in which the line `axis` = s runs through the material: the
    crossings of the line with the loops, paired by the even-odd rule."""
    other = 1 - axis
    vals = []
    for L in loops:
        a, b = L, np.roll(L, -1, axis=0)
        va, vb = a[:, axis], b[:, axis]
        cond = (va > s) != (vb > s)
        if not cond.any():
            continue
        t = (s - va[cond]) / (vb[cond] - va[cond])
        vals.extend((a[cond, other] + t * (b[cond, other] - a[cond, other])).tolist())
    vals.sort()
    return [(vals[i], vals[i + 1]) for i in range(0, len(vals) - 1, 2)
            if vals[i + 1] - vals[i] > 1e-9]


def _centres(a, b, size, fit):
    """The centres of the joints on a stretch of seam from `a` to `b`: as many as fit
    at three joint sizes apart, centred in the stretch, and only when the stretch is
    at least twice the joint size long (with room for the socket)."""
    lo = a + 0.5 * fit + CLEARANCE
    hi = b - 0.5 * fit - CLEARANCE
    if hi - lo < 2.0 * size:
        return []
    k = int((hi - lo + 2.0 * size) // (3.0 * size))
    k = max(0, min(k, 999))
    mid = 0.5 * (a + b)
    return [mid + (i - 0.5 * (k - 1)) * 3.0 * size for i in range(k)]


def _segs_of(loops):
    """All segments of the loops as (A, B) pairs, with their bounding boxes."""
    A = np.vstack(loops)
    B = np.vstack([np.roll(L, -1, axis=0) for L in loops])
    lo = np.minimum(A, B)
    hi = np.maximum(A, B)
    return A, B, lo, hi


def _near_segs(segs, box, pad):
    """The segments whose bounding box comes within `pad` of `box`."""
    A, B, lo, hi = segs
    x0, y0, x1, y1 = box
    keep = ((hi[:, 0] >= x0 - pad) & (lo[:, 0] <= x1 + pad)
            & (hi[:, 1] >= y0 - pad) & (lo[:, 1] <= y1 + pad))
    return A[keep], B[keep]


def _sample_loop(poly, step=SAMPLE):
    """Points along the boundary of `poly`, at most `step` mm apart."""
    p = np.asarray(poly, dtype=float)
    q = np.vstack([p, p[:1]])
    out = []
    for a, b in zip(q[:-1], q[1:]):
        n = max(1, int(math.ceil(float(np.hypot(*(b - a))) / step)))
        for t in np.linspace(0.0, 1.0, n, endpoint=False):
            out.append(a + t * (b - a))
    return np.array(out) if out else p


def _inside(loops, q):
    """True when the point `q` lies inside the selection (even-odd over the loops)."""
    x, y = float(q[0]), float(q[1])
    n = 0
    for L in loops:
        xi, yi = L[:, 0], L[:, 1]
        xj, yj = np.roll(xi, -1), np.roll(yi, -1)
        cond = (yi > y) != (yj > y)
        if not cond.any():
            continue
        denom = np.where(cond, yj - yi, 1.0)
        n += int(np.count_nonzero(cond & (x < xi + (y - yi) * (xj - xi) / denom)))
    return n % 2 == 1


def _clear_of(loops, segs, poly):
    """True when the whole boundary of `poly` is inside the selection and at least
    CLEARANCE away from its outline and its holes: a joint that would cross the
    outline or a hole is left out and the seam stays straight there."""
    poly = np.asarray(poly, dtype=float)
    box = (float(np.min(poly[:, 0])), float(np.min(poly[:, 1])),
           float(np.max(poly[:, 0])), float(np.max(poly[:, 1])))
    A, B = _near_segs(segs, box, CLEARANCE + 1.0)
    pts = _sample_loop(poly)
    AB = B - A
    ll = np.einsum("ij,ij->i", AB, AB)
    ll[ll == 0.0] = 1.0
    for q in pts:
        if not _inside(loops, q):
            return False
        t = np.clip(((q - A) * AB).sum(axis=1) / ll, 0.0, 1.0)
        d = np.hypot(*(q - (A + t[:, None] * AB)).T)
        if d.size and float(d.min()) < CLEARANCE:
            return False
    return True


def _seam_joints(loops, segs, s, axis, other_seams, joint, size, fit, depth):
    """The joints on one seam: (centre, tail, socket), the profiles placed on the seam
    in absolute coordinates. A joint is left out when the stretch of material it sits
    in is too thin, when it would come near another seam or when its shape would cross
    the outline or a hole of the selection."""
    tail_t, sock_t = _profiles(joint, size, fit, depth)
    if not tail_t:
        return []
    ai = 0 if axis == "v" else 1
    half = 0.5 * size + 0.5 * fit          # the widest the joint gets along the seam
    out = []
    for a, b in _runs(loops, ai, s):
        for c0 in _centres(a, b, size, fit):
            if any(abs(c0 - g) < half + 0.01 for g in other_seams):
                continue
            tail = _place(tail_t, s, c0, axis)
            sock = _place(sock_t, s, c0, axis)
            if not (_clear_of(loops, segs, tail) and _clear_of(loops, segs, sock)):
                continue
            out.append((c0, tail, sock))
    return out


def _seam_line(s, axis, lo, hi, joints, which):
    """The cut line of one seam: straight from `lo` to `hi` with the joints as
    detours - one polyline for the seam. `which` picks the tails or the sockets: both
    neighbours are cut by this same line, the left or lower piece with the tails, the
    right or upper one with the sockets."""
    first = (s, lo) if axis == "v" else (lo, s)
    last = (s, hi) if axis == "v" else (hi, s)
    pts = [first]
    for _c0, tail, sock in joints:
        pts.extend(tail if which == "tail" else sock)
    pts.append(last)
    out = [pts[0]]
    for p in pts[1:]:
        if abs(p[0] - out[-1][0]) > 1e-9 or abs(p[1] - out[-1][1]) > 1e-9:
            out.append(p)
    return out


def _clip(line, axis, lo, hi):
    """The part of a seam line between the two crosses of the cell: the points outside
    [lo, hi] dropped and the two ends interpolated exactly on the seam (a joint never
    touches a seam line or the bounds of the selection, so the line is monotonic)."""
    def along(p):
        return p[1] if axis == "v" else p[0]

    def across(p):
        return p[0] if axis == "v" else p[1]

    pts = list(line)
    for bound in (lo, hi):
        for i in range(len(pts) - 1):
            va, vb = along(pts[i]), along(pts[i + 1])
            if (va - bound) * (vb - bound) < 0.0:
                t = (bound - va) / (vb - va)
                u = across(pts[i]) + t * (across(pts[i + 1]) - across(pts[i]))
                pts.insert(i + 1, (u, bound) if axis == "v" else (bound, u))
                break
    out = []
    for p in pts:
        if not (lo - 1e-9 <= along(p) <= hi + 1e-9):
            continue
        if out and abs(p[0] - out[-1][0]) < 1e-9 and abs(p[1] - out[-1][1]) < 1e-9:
            continue
        out.append(p)
    return out


def _cell_polygons(xs, ys, joints_v, joints_h):
    """The boundary of every cell as one polygon, the seams with their joints as the
    edges: the piece on the left or below of a seam gets the tails (its edge bulges
    out over the seam), the one on the right or above the sockets (notches cut into
    it). The polygons tile the plane exactly, so the pieces of the selection do too."""
    out = {}
    rows, cols = len(ys) - 1, len(xs) - 1
    for r in range(rows):
        for c in range(cols):
            x0, x1 = xs[c], xs[c + 1]
            y0, y1 = ys[r], ys[r + 1]

            def edge(horiz, at, a0, a1, rev, which):
                """One edge of the cell: straight on the bounds of the selection, a
                seam line with its joints in between; `rev` walks it back."""
                if horiz:
                    line = (_seam_line(at, "h", x0, x1, joints_h[at], which)
                            if at in joints_h else [(a0, at), (a1, at)])
                else:
                    line = (_seam_line(at, "v", y0, y1, joints_v[at], which)
                            if at in joints_v else [(at, a0), (at, a1)])
                pts = _clip(line, "h" if horiz else "v", a0, a1)
                if rev:
                    pts = pts[::-1]
                return pts

            bottom = edge(True, y0, x0, x1, False, "sock")   # the seam below: sockets
            right = edge(False, x1, y0, y1, False, "tail")   # the seam right: tails
            top = edge(True, y1, x0, x1, True, "tail")       # the seam above: tails
            left = edge(False, x0, y0, y1, True, "sock")     # the seam left: sockets
            poly = []
            for e in (bottom, right, top, left):
                for p in e:
                    if poly and abs(p[0] - poly[-1][0]) < 1e-9 and abs(p[1] - poly[-1][1]) < 1e-9:
                        continue
                    poly.append(p)
            if len(poly) > 1 and (abs(poly[0][0] - poly[-1][0]) < 1e-9
                                  and abs(poly[0][1] - poly[-1][1]) < 1e-9):
                poly.pop()
            out[(r, c)] = np.array(poly, dtype=float)
    return out


def _tile_label(piece_loops):
    """Where the label of a piece goes: the middle of its largest loop when that lies
    inside the piece, else the middle of its bounding box, else any point inside."""
    outer = max(piece_loops, key=lambda L: abs(polygon_area(L)))
    for cand in (outer.mean(axis=0),
                 np.vstack(piece_loops).mean(axis=0)):
        q = np.asarray(cand, dtype=float)
        if _inside(piece_loops, q):
            return (float(q[0]), float(q[1]))
    pts = np.vstack(piece_loops)
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    for i in range(1, 40):
        for j in range(1, 40):
            q = np.array([x0 + (x1 - x0) * i / 40.0, y0 + (y1 - y0) * j / 40.0])
            if _inside(piece_loops, q):
                return (float(q[0]), float(q[1]))
    return (float(outer.mean(axis=0)[0]), float(outer.mean(axis=0)[1]))


# --------------------------------------------------------------------------
#  the tiling
# --------------------------------------------------------------------------

def tile(loops, tile_w, tile_h, joint="dovetail", size=None, margin=5.0, fit=0.1):
    """The selection `loops` (closed, even-odd: the holes stay holes) cut into tiles
    of at most `tile_w` x `tile_h` mm, in millimetres.

    The usable area is the tile minus `margin` on each side, and the seams are placed
    evenly - the fewest columns and rows that fit, spread equally over the bounding
    box, with the joint depth taken into account so a piece with knobs on both sides
    still fits. `joint` is "straight", "dovetail" (trapezoid tails, wide at the tip, flanks 14 degrees
    from the seam normal, root width and depth `size`) or "puzzle" (a round knob on a
    neck, head diameter `size`); the joints repeat every three `size` along a seam and
    are left out where the seam runs through thin material or would cross the outline
    or a hole. The socket belongs to the piece on the right or above and is widened by
    `fit`/2 on each flank, so the pieces have play to slide together.

    Every piece is a valid region and the pieces do not overlap: with `fit` = 0 their
    areas add up to the area of the selection and together they are the selection.
    Raises ValueError when there is nothing selected, the selection already fits on
    one tile or the tile is too small for the joints.
    """
    size = DEFAULT_SIZE if size is None else float(size)
    fit = float(fit)
    if joint not in JOINTS:
        raise ValueError(f"unknown joint {joint!r}")
    sel = _selection(loops)
    cs = mf.CrossSection([L for L in sel], mf.FillRule.EvenOdd)
    if cs.is_empty() or cs.area() <= 1e-9:
        raise ValueError(tr("The selection has no area to split."))
    cols, rows, xs, ys = _plan(sel, tile_w, tile_h, joint, size, margin)
    depth = joint_depth(joint, size)

    # the joints of every seam, once, in absolute coordinates
    segs = _segs_of(sel)
    joints_v = {}        # seam x -> [(centre, tail, socket)]
    joints_h = {}        # seam y -> same
    for s in xs[1:-1]:
        got = _seam_joints(sel, segs, s, "v", ys[1:-1], joint, size, fit, depth)
        if got:
            joints_v[s] = got
    for s in ys[1:-1]:
        got = _seam_joints(sel, segs, s, "h", xs[1:-1], joint, size, fit, depth)
        if got:
            joints_h[s] = got

    pieces = []
    for (r, c), poly in _cell_polygons(xs, ys, joints_v, joints_h).items():
        if len(poly) < 3 or abs(polygon_area(poly)) <= 1e-9:
            continue
        cell = mf.CrossSection([np.ascontiguousarray(poly, dtype=float)], mf.FillRule.NonZero)
        got = mf.CrossSection.batch_boolean([cs, cell], mf.OpType.Intersect)
        if got.is_empty():
            continue
        piece_loops = [np.ascontiguousarray(np.asarray(q, dtype=float))
                       for q in got.to_polygons()]
        piece_loops = [L for L in piece_loops if len(L) >= 3 and abs(polygon_area(L)) > 1e-9]
        if not piece_loops:
            continue
        t = Tile(row=r, col=c,
                 label=f"{chr(ord('A') + r)}{c + 1}",
                 point=_tile_label(piece_loops))
        t.loops = piece_loops
        pieces.append(t)
    pieces.sort(key=lambda t: (t.row, t.col))
    return pieces