"""Hanging mobiles: the computational core for mobiles that hang from balanced arms.

No Qt in this file. A mobile is data: `mobile()` builds a tree of arms and shapes -
"balanced" a full binary tree, "cascade" the classic Calder cascade, every arm with a
shape on one end and the next arm on the other - and works out where the hanging hole
of every arm goes so the whole mobile hangs level. Every part is a flat plate of
uniform thickness and density, so its weight is proportional to its area and it acts
at its centroid (the polygon area and centroid with the holes subtracted); the hole of
an arm is the point where the torque of everything hanging from it balances, the arm's
own weight at its centre included. The result is the parts to cut - the arms with
their three holes and the shapes with the hole at the top - and the assembled tree for
the preview, with the threads between the arm ends and what hangs from them.

Everything is in millimetres and Y is up. The shapes come from `ornament.shape` - the
star and the heart - plus the moon (a circle less an offset circle), the cloud (four
circles united on a flat base), the bird, the fish and the circle of this module; each
hangs by a hole like the ornaments do, `ornament.hanging_hole`.
"""
from __future__ import annotations

import math
import random

import manifold3d as mf
import numpy as np

from . import ornament
from .i18n import tr
from .vector2d import polygon_area

#: the seven shapes a mobile hangs, the star and the heart from `ornament`
KINDS = ("star", "heart", "moon", "cloud", "bird", "fish", "circle")
#: the label of every shape and of the selected shapes, for the part names and the dialog
LABELS = {"star": "Star", "heart": "Heart", "moon": "Moon", "cloud": "Cloud",
          "bird": "Bird", "fish": "Fish", "circle": "Circle", "shape": "Shape"}
#: the two layouts of the arms
LAYOUTS = ("balanced", "cascade")
#: the least and the most levels of arms
LEVELS_MIN = 1
LEVELS_MAX = 4
#: the least and the most a shape may be, in mm of height
SIZE_MIN = 15.0
SIZE_MAX = 200.0
#: the least and the most the top arm may be, in mm
SPAN_MIN = 100.0
SPAN_MAX = 1000.0
#: the least and the most an arm may be, in mm of width
ARM_W_MIN = 4.0
ARM_W_MAX = 20.0
#: the defaults: the span of the top arm, the size of a shape, the thread drop, the
#: arm width and the hole for the thread, in mm
SPAN_DEFAULT = 300.0
SIZE_DEFAULT = 60.0
DROP_DEFAULT = 60.0
ARM_W_DEFAULT = 8.0
HOLE_D_DEFAULT = 2.5
#: each arm down is this fraction of the arm above it
LEVEL_SCALE = 0.65
#: the least air between two sub-mobiles that hang from one arm: mm, and a part of the size
GAP_MIN, GAP_PART = 5.0, 0.1
#: the most the top arm may grow past the span to keep the sub-mobiles apart
SPAN_GROWTH = 2.0
#: the random variation of the sizes, +- this fraction, with the seed
VARY = 0.2
#: the mm of material the hanging hole of a shape keeps to the outline
HOLE_MARGIN = ornament.HOLE_MARGIN


# --------------------------------------------------------------------------
#  the shapes: the moon, the cloud, the bird, the fish and the circle
# --------------------------------------------------------------------------

def _ellipse(rx, ry, at=(0.0, 0.0), segments=96) -> np.ndarray:
    """An ellipse of the radii `rx` and `ry` around `at`, counter-clockwise."""
    t = np.linspace(0.0, 2.0 * math.pi, int(segments), endpoint=False)
    return np.column_stack([at[0] + float(rx) * np.cos(t),
                            at[1] + float(ry) * np.sin(t)])


def _subtract(loop, cutter) -> np.ndarray:
    """The loop with the part of `cutter` taken out of it, the manifold3d subtraction."""
    cs = mf.CrossSection.batch_boolean(
        [mf.CrossSection([np.ascontiguousarray(ornament._ccw(loop))]),
         mf.CrossSection([np.ascontiguousarray(ornament._ccw(cutter))])],
        mf.OpType.Subtract)
    polys = [np.asarray(q, dtype=float) for q in cs.to_polygons() if len(q) >= 3]
    if not polys:
        raise ValueError(tr("The outline of the shape did not come out as one piece."))
    return max(polys, key=lambda q: abs(polygon_area(q)))


def _clip_above(loop, y_min) -> np.ndarray:
    """The part of a closed loop above the horizontal line `y = y_min`."""
    p = np.asarray(loop, dtype=float) * np.array([1.0, -1.0])
    q = ornament._clip_below(p, -float(y_min))
    if q is None:
        raise ValueError(tr("The outline of the shape did not come out as one piece."))
    return q * np.array([1.0, -1.0])


def _moon(size) -> np.ndarray:
    """A crescent: a circle less an offset circle, the bite to the lower right so the
    thick back of the moon is at the top, where the hole for the thread goes."""
    disc = ornament._circle(1.0)
    bite = ornament._circle(0.8, (0.65 * math.cos(math.radians(-45.0)),
                                  0.65 * math.sin(math.radians(-45.0))))
    return _subtract(disc, bite)


def _cloud(size) -> np.ndarray:
    """A cloud: four circles united on a flat base."""
    balls = [ornament._circle(0.34, (-0.52, 0.06)),
             ornament._circle(0.46, (-0.08, 0.16)),
             ornament._circle(0.40, (0.34, 0.08)),
             ornament._circle(0.30, (0.66, 0.02))]
    loop = ornament._union(balls)
    return _clip_above(loop, -0.26)


def _wing(sign) -> np.ndarray:
    """One wing of the bird: a tapered curve from the body out and up, `sign` the side."""
    p0 = np.array([sign * 0.16, 0.02])
    p1 = np.array([sign * 0.48, 0.28])
    p2 = np.array([sign * 0.78, 0.10])
    t = np.linspace(0.0, 1.0, 25)
    pts = np.outer((1.0 - t) ** 2, p0) + np.outer(2.0 * t * (1.0 - t), p1) \
        + np.outer(t ** 2, p2)
    d = np.gradient(pts, axis=0)
    n = np.column_stack([-d[:, 1], d[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
    half = (0.09 - 0.07 * t)[:, None]
    return np.ascontiguousarray(np.vstack([pts + n * half, (pts - n * half)[::-1]]),
                                dtype=float)


def _bird(size) -> np.ndarray:
    """A flying bird: an ellipse body with a head on top and two wings that curve up."""
    body = _ellipse(0.30, 0.13)
    head = ornament._circle(0.09, (0.0, 0.19))
    return ornament._union([body, head, _wing(-1.0), _wing(1.0)])


def _fish(size) -> np.ndarray:
    """A fish: an ellipse body and a triangle tail."""
    body = _ellipse(0.50, 0.26, (0.12, 0.0))
    tail = np.array([[-0.28, 0.0], [-0.72, 0.26], [-0.72, -0.26]], dtype=float)
    return ornament._union([body, tail])


def _shape_hole(loop, size, hole_d) -> np.ndarray:
    """The hole for the thread of one shape, `ornament.hanging_hole` at the top of it:
    a little smaller and with a little less margin than the ornament hole when the
    shape is small, so even a 12 mm moon holds one."""
    d = min(float(hole_d), 0.2 * float(size))
    margin = min(HOLE_MARGIN, max(0.75, 0.05 * float(size)))
    return ornament.hanging_hole(loop, d, margin)


def shape(kind, size) -> np.ndarray:
    """The outline of one hanging shape: a closed counter-clockwise loop, centred on
    the origin and exactly `size` millimetres high.

    "star" and "heart" come from `ornament.shape`, scaled to any height; "moon" is a
    crescent, a circle less an offset circle; "cloud" four circles united on a flat
    base; "bird" an ellipse body with a head and two wing curves; "fish" an ellipse
    body with a triangle tail; "circle" a circle. A `ValueError` for a kind it does
    not know.
    """
    kind = str(kind or "").lower()
    size = float(size)
    if kind in ("star", "heart"):
        loop = np.asarray(ornament.shape(kind, ornament.SIZE_MIN), dtype=float)
        loop = loop * (size / ornament.SIZE_MIN)
    elif kind == "moon":
        loop = _moon(size)
    elif kind == "cloud":
        loop = _cloud(size)
    elif kind == "bird":
        loop = _bird(size)
    elif kind == "fish":
        loop = _fish(size)
    elif kind == "circle":
        loop = ornament._circle(1.0)
    else:
        raise ValueError(tr("A mobile hangs a star, a heart, a moon, a cloud, a bird, "
                            "a fish or a circle."))
    return ornament._ccw(ornament._normalise(loop, size))


# --------------------------------------------------------------------------
#  the weight of a part and the balance of an arm
# --------------------------------------------------------------------------

def _area_centroid(loop) -> tuple[float, np.ndarray]:
    """The signed area and the centroid of one closed loop."""
    p = np.asarray(loop, dtype=float)
    a = polygon_area(p)
    if abs(a) < 1e-12:
        return 0.0, np.zeros(2)
    x, y = p[:, 0], p[:, 1]
    cross = x * np.roll(y, -1) - np.roll(x, -1) * y
    cx = float(np.sum((x + np.roll(x, -1)) * cross) / (6.0 * a))
    cy = float(np.sum((y + np.roll(y, -1)) * cross) / (6.0 * a))
    return float(a), np.array([cx, cy])


def part_weight(loops) -> tuple[float, np.ndarray]:
    """The weight of one flat part and its centroid: the area of the first loop minus
    the areas of the holes, every loop's moment taken with it. The weight is the area
    - uniform thickness and density - and only the ratios matter for the balance."""
    area = 0.0
    moment = np.zeros(2)
    for i, loop in enumerate(loops):
        a, c = _area_centroid(loop)
        area += a if i == 0 else -a
        moment += (a if i == 0 else -a) * c
    if area <= 0.0:
        raise ValueError(tr("A part of the mobile has no area: the hole is as big as "
                            "the shape."))
    return float(area), moment / area


def balance_x(length, wl, wr, wa, cl=0.0, cr=0.0) -> float:
    """Where the hanging hole of an arm of `length` goes so it hangs level.

    `wl` and `wr` are the weights hanging from the left end (x = 0) and the right end
    (x = `length`), `wa` the weight of the arm itself at its centre, and `cl` and `cr`
    the offsets of the two loads' centroids from their hanging points - zero for an
    arm below, the offset of a shape's centroid from its hole for a shape. The hole is
    the point where the torque about it of everything - the loads, the arm's own weight
    - balances:  x = (wr * (L + cr) + wa * L / 2 + wl * cl) / (wl + wr + wa).
    """
    total = wl + wr + wa
    if total <= 0.0:
        raise ValueError(tr("An arm of the mobile has nothing to balance."))
    return float((wr * (float(length) + cr) + wa * 0.5 * float(length) + wl * cl)
                 / total)


# --------------------------------------------------------------------------
#  the tree
# --------------------------------------------------------------------------

def _check_shape_loop(loop) -> np.ndarray:
    """A selected shape: a closed loop of at least three points, centred on the origin."""
    p = np.asarray(loop, dtype=float)
    if p.ndim != 2 or len(p) < 3 or not np.all(np.isfinite(p)):
        raise ValueError(tr("The selected shape is not a closed outline."))
    lo, hi = p.min(axis=0), p.max(axis=0)
    h = max(float(hi[1] - lo[1]), 1e-9)
    return np.ascontiguousarray((p - 0.5 * (lo + hi)) / h, dtype=float)


def _build(level, levels, layout) -> dict:
    """The tree of arms and shapes down from `level`: the arms at levels 1 to
    `levels`, balanced a full binary tree, cascade every arm with a shape on one end
    and the next arm on the other; below the last level the shapes hang."""
    if level > levels:
        return {"kind": "shape", "level": level, "children": []}
    if layout == "cascade":
        return {"kind": "arm", "level": level,
                "children": [{"kind": "shape", "level": level, "children": []},
                             _build(level + 1, levels, layout)]}
    return {"kind": "arm", "level": level,
            "children": [_build(level + 1, levels, layout),
                         _build(level + 1, levels, layout)]}


def _walk(node):
    """Every node of the tree, pre-order, left to right."""
    yield node
    for child in node.get("children", []):
        yield from _walk(child)


def _post(node):
    """Every node of the tree, post-order: the children before their arm."""
    for child in node.get("children", []):
        yield from _post(child)
    yield node


def mobile(levels=3, layout="balanced", kinds=("star", "moon", "cloud"), size=SIZE_DEFAULT,
           span=SPAN_DEFAULT, arm_w=ARM_W_DEFAULT, hole_d=HOLE_D_DEFAULT,
           drop=DROP_DEFAULT, seed=1, vary=True, shapes=None) -> dict:
    """A hanging mobile as data.

    `levels` (1 to 4) levels of arms, "balanced" a full binary tree of
    2**levels shapes or "cascade" the classic cascade of levels + 1 shapes; the shapes
    cycle over `kinds` (from `KINDS`, or the selected `shapes` when they are given) at
    `size` millimetres high, with a random variation of +-20 % from the `seed` when
    `vary`. The top arm is at least `span` long, each arm down at least 0.65 times the
    one above, and longer when the sub-mobiles at its ends would touch otherwise; and
    what hangs from an arm end hangs `drop` below it on a thread.

    {"parts": the parts to cut - {"name", "cut": the loops, the arms with their three
    holes and the shapes with their hole, in their own coordinates}, "tree": the
    structure for the preview, every node with its kind, the position of its hanging
    point in the assembled mobile, the threads that bring it there, its part name and
    its placed loops, "size": the nominal size of the shapes, "balance": the worst
    torque residual of the arms, relative, about 0}. A `ValueError` for levels outside
    1..4, a size outside 15..200, a span outside 100..1000, an arm width outside 4..20,
    a kind it does not know, an arm too narrow for its hole or an arm too short for
    the things at its ends not to touch.
    """
    try:
        levels = int(levels)
    except (TypeError, ValueError):
        raise ValueError(tr("A mobile has between 1 and 4 levels of arms.")) from None
    if not LEVELS_MIN <= levels <= LEVELS_MAX:
        raise ValueError(tr("A mobile has between 1 and 4 levels of arms."))
    layout = str(layout or "balanced").lower()
    if layout not in LAYOUTS:
        raise ValueError(tr("A mobile is balanced or a cascade."))
    size = float(size)
    if not SIZE_MIN <= size <= SIZE_MAX:
        raise ValueError(tr("A mobile shape is between {lo:g} and {hi:g} mm high.").format(
            lo=SIZE_MIN, hi=SIZE_MAX))
    span = float(span)
    if not SPAN_MIN <= span <= SPAN_MAX:
        raise ValueError(tr("The top arm of a mobile is between {lo:g} and {hi:g} mm "
                            "long.").format(lo=SPAN_MIN, hi=SPAN_MAX))
    arm_w = float(arm_w)
    if not ARM_W_MIN <= arm_w <= ARM_W_MAX:
        raise ValueError(tr("An arm of a mobile is between {lo:g} and {hi:g} mm wide.").format(
            lo=ARM_W_MIN, hi=ARM_W_MAX))
    hole_d = float(hole_d)
    if hole_d <= 0.0 or arm_w < 3.0 * hole_d:
        raise ValueError(tr("The arm is too narrow for a hole of that diameter: make "
                            "the arm wider or the hole smaller."))
    drop = float(drop)
    if drop <= 0.0:
        raise ValueError(tr("The thread between two arms of a mobile hangs more than "
                            "zero millimetres."))
    custom = [np.asarray(q, dtype=float) for q in (shapes or [])]
    if custom:
        outlines = [_check_shape_loop(q) for q in custom]
    else:
        kind_of = [str(k or "").lower() for k in (kinds or ())]
        if not kind_of:
            raise ValueError(tr("A mobile needs at least one shape."))
        for k in kind_of:
            if k not in KINDS:
                raise ValueError(tr("A mobile hangs a star, a heart, a moon, a cloud, "
                                    "a bird, a fish or a circle."))
    rng = random.Random(int(seed))

    # ---- the tree, the shapes and their sizes
    root = _build(1, levels, layout)
    slots = [n for n in _walk(root) if n["kind"] == "shape"]
    for i, node in enumerate(slots):
        if custom:
            node["key"] = "shape"
            base = outlines[i % len(outlines)] * size
        else:
            node["key"] = kind_of[i % len(kind_of)]
            base = shape(node["key"], size)
        node["label"] = LABELS[node["key"]]
        node["size"] = size * rng.uniform(1.0 - VARY, 1.0 + VARY) if vary else size
        node["outline"] = np.ascontiguousarray(base * (node["size"] / size), dtype=float)
        node["cut"] = [node["outline"],
                       _shape_hole(node["outline"], node["size"], hole_d)]
        node["weight"], node["com"] = part_weight(node["cut"])
        hole_c = node["cut"][1].mean(axis=0)
        node["delta"] = float(node["com"][0] - hole_c[0])
        # how far the shape reaches to the left and the right of its hanging hole
        node["ext"] = (float(node["outline"][:, 0].min() - hole_c[0]),
                       float(node["outline"][:, 0].max() - hole_c[0]))

    # ---- the arms from the bottom up: the hole of every arm where the torque balances
    arm_no = 0
    shape_no: dict[str, int] = {}
    for node in _walk(root):
        if node["kind"] == "arm":
            arm_no += 1
            node["name"] = f"{tr('Arm')} {arm_no}"
        else:
            shape_no[node["label"]] = shape_no.get(node["label"], 0) + 1
            node["name"] = f"{tr(node['label'])} {shape_no[node['label']]}"
    for node in _post(root):
        if node["kind"] != "arm":
            continue
        # long enough for the two sub-mobiles not to touch: the left one reaches
        # ext_l[1] to the right of the left end, the right one ext_r[0] to the left of the
        # right end, with GAP between them. The nominal length (the span, 0.65 times per
        # level down) is the least an arm gets; a wide sub-mobile makes its arm longer.
        ext_l, ext_r = (c["ext"] for c in node["children"])
        gap = max(GAP_MIN, GAP_PART * size)
        length = max(span * LEVEL_SCALE ** (node["level"] - 1),
                     ext_l[1] - ext_r[0] + gap)
        node["length"] = length
        wl, wr = (c["weight"] for c in node["children"])
        cl, cr = (c.get("delta", 0.0) for c in node["children"])
        capsule = ornament._capsule((0.0, 0.0), (length, 0.0), arm_w)
        holes = [ornament._circle(0.5 * hole_d, at) for at in ((0.0, 0.0), (length, 0.0))]
        area = abs(polygon_area(capsule))
        # the two end holes take no part in the torque about the balance hole; the
        # balance hole itself is at its own centre
        wa = area - 2.0 * abs(polygon_area(holes[0]))
        xb = balance_x(length, wl, wr, wa, cl, cr)
        node["hole"] = xb
        node["cut"] = [capsule] + holes + [ornament._circle(0.5 * hole_d, (xb, 0.0))]
        own, _ = part_weight(node["cut"])
        node["weight"] = own + wl + wr
        # the reach of the whole sub-mobile from this arm's hanging hole
        half = 0.5 * arm_w
        node["ext"] = (min(-xb - half, -xb + ext_l[0], -xb + length + ext_r[0]),
                       max(-xb + length + half, -xb + ext_l[1], -xb + length + ext_r[1]))

    # the arms grow until their sub-mobiles do not touch; a top arm that would have to grow
    # past twice the span makes a mobile far wider than asked for: say so instead
    if root["length"] > SPAN_GROWTH * span + 1e-9:
        raise ValueError(tr("The shapes would touch unless the top arm were {n} mm long: "
                            "make the span longer, the shapes smaller or use fewer "
                            "levels.").format(n=f"{root['length']:.0f}"))

    # ---- the assembled mobile, hanging straight down from every hole
    def place(node, hx, hy, thread):
        node["hang"] = (float(hx), float(hy))
        node["threads"] = [thread] if thread is not None else []
        if node["kind"] == "arm":
            shift = np.array([hx - node["hole"], hy])
            node["loops"] = [np.ascontiguousarray(q + shift, dtype=float)
                             for q in node["cut"]]
            left, right = node["children"]
            lx, rx = hx - node["hole"], hx - node["hole"] + node["length"]
            place(left, lx, hy - drop, ((lx, hy), (lx, hy - drop)))
            place(right, rx, hy - drop, ((rx, hy), (rx, hy - drop)))
        else:
            hole_c = node["cut"][1].mean(axis=0)
            shift = np.array([hx - hole_c[0], hy - hole_c[1]])
            node["loops"] = [np.ascontiguousarray(q + shift, dtype=float)
                             for q in node["cut"]]

    place(root, 0.0, -drop, None)

    # ---- the two things that hang from one arm must not touch: the whole sub-mobile on
    #      the left and the whole one on the right, by the x of all their placed loops
    #      (only the arm of a sub-mobile was looked at before, and two sub-mobiles of a
    #      balanced mobile hung over each other)
    for node in _walk(root):
        if node["kind"] != "arm":
            continue
        left, right = node["children"]
        ea = max(float(q[:, 0].max()) for sub in _walk(left) for q in sub["loops"])
        eb = min(float(q[:, 0].min()) for sub in _walk(right) for q in sub["loops"])
        if eb < ea - 1e-9:
            raise ValueError(tr("The arm is too short: the shapes hanging from it "
                                "would touch. Increase the span or make the shapes "
                                "smaller."))

    # ---- the balance: for every arm the torque about its hanging hole of everything
    #      in its subtree, relative to the total weight and the arm length
    worst = 0.0
    for node in _walk(root):
        if node["kind"] != "arm":
            continue
        hx = node["hang"][0]
        torque = 0.0
        total = 0.0
        for sub in _walk(node):
            w, com = part_weight(sub["loops"])
            torque += w * (float(com[0]) - hx)
            total += w
        worst = max(worst, abs(torque) / max(total * node["length"], 1e-12))

    # ---- the parts to cut, in the order of the tree
    parts = []
    for node in _walk(root):
        parts.append({"name": node["name"], "cut": node["cut"]})
    return {"parts": parts, "tree": root, "size": size, "balance": worst}


def flat(parts, gap=4.0) -> dict:
    """The parts laid out flat for the sheet: a grid, left to right and bottom to top,
    `gap` millimetres between the bounding boxes, every part in a cell as wide and as
    high as the widest and the highest part. {"parts": the parts with their placed
    loops, "size": (w, h) of the whole block}."""
    gap = max(0.0, float(gap))
    boxes = []
    for part in parts:
        pts = np.vstack([np.asarray(q, dtype=float) for q in part["cut"]])
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        boxes.append((lo, hi))
    if not boxes:
        return {"parts": [], "size": (0.0, 0.0)}
    w = max(float(hi[0] - lo[0]) for lo, hi in boxes)
    h = max(float(hi[1] - lo[1]) for lo, hi in boxes)
    cols = max(1, int(math.ceil(math.sqrt(len(parts)))))
    rows = max(1, int(math.ceil(len(parts) / cols)))
    out = []
    for i, part in enumerate(parts):
        col, row = i % cols, i // cols
        lo = boxes[i][0]
        shift = np.array([col * (w + gap) - float(lo[0]), row * (h + gap) - float(lo[1])])
        out.append({"name": part["name"],
                    "cut": [np.ascontiguousarray(np.asarray(q, dtype=float) + shift,
                                                 dtype=float) for q in part["cut"]]})
    return {"parts": out,
            "size": (cols * w + (cols - 1) * gap, rows * h + (rows - 1) * gap)}