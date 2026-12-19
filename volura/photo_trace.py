"""A photograph of tools on a sheet of paper: their outlines at the size they have.

A tool insert or a cookie cutter wants the outline of every tool as it is in real life, and
the easiest way to get one is to lay the tool on a sheet of A4 or Letter paper and take a
photo of it from above: the paper is a ruler of a known size, so the picture can be
measured with it. This does that in three steps, and it is all numpy - no package outside
the build.

**The paper** (`find_paper`) is the largest bright region of the photo: an Otsu threshold
splits the photo in two, a run-length labelling keeps the largest region of the light
half, and its four corners are the extreme points of that region along the two diagonals.
**`rectify`** warps that paper onto a picture seen from straight above, at a fixed number
of pixels per millimetre, with a homography through the four corners, so every tool keeps
the shape it has and loses the slant of the camera. **`trace`** takes the dark of that
picture as the tool: marching squares over the mask, the boundary joined into closed
loops, the loops straightened and the small ones dropped, and the result in millimetres
with the bottom left of the paper at the origin - outer loops counter-clockwise, holes
clockwise, which is the way `vector2d.regions` reads a shape with a hole in it.

The grey values are the ones `laser_image.to_gray` gives: 1.0 is dark and burns, 0.0 is
white paper. What goes wrong is a `ValueError` with a word the user can act on: mark the
corners by hand when no paper is found, more light when nothing is dark.
"""
from __future__ import annotations

import numpy as np
import manifold3d as mf

from .i18n import tr
from .vector2d import polygon_area

#: the papers a photo is taken on, as (width, height) in millimetres, portrait
PAPERS = {"A4": (210.0, 297.0), "Letter": (215.9, 279.4)}

#: the short side of a photo in pixels the trace works on: less has no millimetre in it
MIN_SIDE = 400
#: the part of the photo the paper has to fill, else there is no paper in the photo
MIN_PAPER = 0.20
#: how far the area of the corner quad and the area of the bright region may be apart
MAX_QUAD = 0.15
#: the smallest hole of a tool in mm²: a smaller one is a speck and is filled in
HOLE_MIN = 25.0
#: mm along the edge of the paper that is not traced, for its shadow and its edge
BORDER = 5.0
#: pixels per millimetre the paper is rectified at
PPM = 4.0
#: the smallest tool in mm², and the mm the outline is straightened with
MIN_AREA = 100.0
SIMPLIFY = 0.3

#: the four sides of a cell of marching squares and where the crossing of that side is,
#: as an offset on the column and on the row of the cell: t top, r right, b bottom, l left
STEP = {"t": (0, 0), "r": (1, 1), "b": (0, 2), "l": (-1, 1)}

#: the 16 cases of marching squares: the four corners of a cell (top left, top right,
#: bottom right, bottom left) as a number, and the segments the cell gives between the
#: crossings on its four sides - t top, r right, b bottom, l left. A saddle, two dark
#: corners on one diagonal, is resolved as if the middle of the cell were light, so the
#: two dark corners stay apart and every point of a loop has exactly two neighbours.
CASES = {
    0b0000: (),
    0b0001: (("l", "b"),),
    0b0010: (("r", "b"),),
    0b0011: (("l", "r"),),
    0b0100: (("t", "r"),),
    0b0101: (("t", "r"), ("b", "l")),
    0b0110: (("t", "b"),),
    0b0111: (("t", "l"),),
    0b1000: (("t", "l"),),
    0b1001: (("t", "b"),),
    0b1010: (("t", "l"), ("r", "b")),
    0b1011: (("t", "r"),),
    0b1100: (("r", "l"),),
    0b1101: (("r", "b"),),
    0b1110: (("b", "l"),),
    0b1111: (),
}


# --------------------------------------------------------------------------
#  the level, the regions and the corners of the paper
# --------------------------------------------------------------------------

def otsu(gray) -> float:
    """The level that splits `gray` in two: the one with the largest between-class variance.

    The result is in the same scale as the grey values, so `gray >= level` is everything
    that is as dark as a tool on white paper is. A photo of one even colour has no split
    in it and gets the lowest level, which leaves everything dark or everything light.
    """
    values = np.clip(np.atleast_2d(np.asarray(gray, dtype=float)), 0.0, 1.0)
    if not values.size:
        raise ValueError(tr("There is nothing in this photo to measure."))
    hist, _edges = np.histogram(values.ravel(), bins=256, range=(0.0, 1.0))
    total = float(hist.sum())
    if total <= 0.0:
        return 0.5
    prob = hist / total
    index = np.arange(256, dtype=float)
    mean = float(np.sum(index * prob))
    light = np.cumsum(prob)[:-1]                    # the part of the photo under the level
    mass = np.cumsum(prob * index)[:-1]             # and the grey those pixels hold
    with np.errstate(divide="ignore", invalid="ignore"):
        under = np.where(light > 0.0, mass / np.where(light > 0.0, light, 1.0), 0.0)
        over = np.where(light < 1.0, (mean - mass) / np.where(light < 1.0, 1.0 - light, 1.0), 0.0)
    spread = light * (1.0 - light) * (under - over) ** 2
    if not np.isfinite(spread).any() or float(spread.max()) <= 0.0:
        return 1.0 / 256.0
    best = float(spread.max())
    # a photo of two flat colours has the same best level over a whole range of them; the
    # middle of that range sits between the two colours and takes the noise of the camera
    flat = np.nonzero(spread >= best - 1e-12)[0]
    return float((int(flat[0]) + int(flat[-1])) // 2 + 1) / 256.0


def _labels(mask: np.ndarray) -> tuple:
    """The 4-connected regions of a boolean mask as `(labels, sizes)`.

    `labels` is an array of the same shape with the number of the region of every pixel and
    a 0 where the mask is false; `sizes` counts the pixels of every region, the 0th entry
    being the pixels outside the mask. The regions are found by walking the rows and
    joining the stretches of the row with the stretches of the row above it, which is one
    pass over the photo however many regions it has.
    """
    mask = np.asarray(mask, dtype=bool)
    rows, cols = mask.shape
    labels = np.zeros((rows, cols), dtype=np.int64)
    parent = [0]                       # the 0th is a placeholder, so a region starts at 1

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    before = []                        # [(start, end, region)] of the row above
    for row in range(rows):
        step = np.diff(mask[row].astype(np.int8), prepend=0)
        starts = np.flatnonzero(step == 1)
        ends = np.flatnonzero(step == -1) + 1
        if cols and mask[row, cols - 1]:
            ends = np.append(ends, cols)
        ends_prev = [stretch[1] for stretch in before]
        now = []
        at = 0
        for k in range(len(starts)):
            x0, x1 = int(starts[k]), int(ends[k])
            while at < len(before) and ends_prev[at] <= x0:
                at += 1
            region = None
            m = at
            while m < len(before) and before[m][0] < x1:
                other = before[m][2]
                region = other if region is None else region
                join(region, other)
                m += 1
            if region is None:
                region = len(parent)
                parent.append(region)
            now.append((x0, x1, region))
            labels[row, x0:x1] = region
        before = now
    if not parent:
        return labels, np.zeros(1, dtype=np.int64)
    roots = np.array([find(i) for i in range(len(parent))], dtype=np.int64)
    labels = roots[labels]
    sizes = np.bincount(labels.ravel(), minlength=len(roots))
    return labels, sizes


def find_paper(gray) -> np.ndarray | None:
    """The four corners of the paper in a photo, in pixels, or None when there is no paper.

    The order is top left, top right, bottom right, bottom left, as the photo shows them.
    None means the user has to say where the paper is: the photo is too small to work on,
    or what is bright in it is too little or too strange a shape to be a sheet.
    """
    values = np.atleast_2d(np.asarray(gray, dtype=float))
    rows, cols = values.shape
    if min(rows, cols) < MIN_SIDE:
        raise ValueError(tr("The photo is too small to trace: it needs at least {n} pixels "
                            "on its short side.").format(n=MIN_SIDE))
    paper = values < otsu(values)
    labels, sizes = _labels(paper)
    if len(sizes) < 2:
        return None
    biggest = int(np.argmax(sizes[1:])) + 1
    where = labels == biggest
    count = int(sizes[biggest])
    if count < MIN_PAPER * rows * cols:
        return None
    ys, xs = np.nonzero(where)
    along = xs + ys
    across = xs - ys
    corners = np.array([
        [xs[int(np.argmin(along))], ys[int(np.argmin(along))]],
        [xs[int(np.argmax(across))], ys[int(np.argmax(across))]],
        [xs[int(np.argmax(along))], ys[int(np.argmax(along))]],
        [xs[int(np.argmin(across))], ys[int(np.argmin(across))]],
    ], dtype=float)
    quad = abs(polygon_area(corners))
    if quad <= 0.0 or abs(quad - count) > MAX_QUAD * count:
        return None
    return corners


def _four(points) -> np.ndarray:
    """Four points as a (4, 2) array of floats, all of them numbers."""
    array = np.asarray(points, dtype=float)
    if array.shape != (4, 2) or not np.isfinite(array).all():
        raise ValueError(tr("Four corners of the paper are needed, as four points."))
    return array


def paper_size(paper) -> tuple:
    """The paper as (width, height) millimetres: a name of `PAPERS` or two numbers."""
    if isinstance(paper, str):
        want = str(paper).strip().lower()
        for name, size in PAPERS.items():
            if name.lower() == want:
                return size
        raise ValueError(tr("The paper {paper} is not a size Volura knows: {known}."
                            ).format(paper=paper, known=", ".join(sorted(PAPERS))))
    size = np.asarray(paper, dtype=float).ravel()
    if size.size != 2 or not np.isfinite(size).all() or min(size) <= 0.0:
        raise ValueError(tr("The paper needs a width and a height bigger than nothing."))
    return float(size[0]), float(size[1])


def homography(src4, dst4) -> np.ndarray:
    """The 3x3 matrix of the map from four points to four other points (direct linear transform).

    The points go in as homogeneous coordinates: for a point `p`, `H @ p` is the point it
    goes to, up to the factor of the last coordinate. Solved as the smallest singular
    vector of the eight equations, which is what a slanted photo of a rectangle needs: the
    paper is a rectangle seen from an angle and that is exactly a projective map.
    """
    src = _four(src4)
    dst = _four(dst4)
    rows = np.empty((8, 9), dtype=float)
    for k in range(4):
        x, y = src[k]
        big_x, big_y = dst[k]
        rows[2 * k] = (-x, -y, -1.0, 0.0, 0.0, 0.0, big_x * x, big_x * y, big_x)
        rows[2 * k + 1] = (0.0, 0.0, 0.0, -x, -y, -1.0, big_y * x, big_y * y, big_y)
    _u, _s, vt = np.linalg.svd(rows)
    last = vt[-1]
    if abs(float(last[8])) < 1e-12:
        raise ValueError(tr("The four corners cannot describe the paper: two of them are alike."))
    return np.ascontiguousarray(last / float(last[8])).reshape(3, 3)


def _sample(gray: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """The grey values of `gray` between the pixels, at the places `xs`, `ys` name.

    What falls outside the photo is paper white, so a corner that is dragged off the edge
    traces nothing instead of the edge of the photo.
    """
    rows, cols = gray.shape
    x0 = np.floor(xs).astype(np.int64)
    y0 = np.floor(ys).astype(np.int64)
    fx, fy = xs - x0, ys - y0
    inside = np.isfinite(xs) & np.isfinite(ys) & (x0 >= 0) & (y0 >= 0) \
        & (x0 + 1 < cols) & (y0 + 1 < rows)
    x0c, y0c = np.clip(x0, 0, cols - 1), np.clip(y0, 0, rows - 1)
    x1c, y1c = np.clip(x0 + 1, 0, cols - 1), np.clip(y0 + 1, 0, rows - 1)
    fx, fy = np.where(inside, fx, 0.0), np.where(inside, fy, 0.0)
    top = gray[y0c, x0c] * (1.0 - fx) + gray[y0c, x1c] * fx
    bottom = gray[y1c, x0c] * (1.0 - fx) + gray[y1c, x1c] * fx
    return np.where(inside, top * (1.0 - fy) + bottom * fy, 0.0)


def rectify(gray, corners, paper="A4", px_per_mm=PPM) -> np.ndarray:
    """The paper of a photo as it looks from straight above, at `px_per_mm` per millimetre.

    `corners` are the four corners `find_paper` gives, in the order top left, top right,
    bottom right, bottom left. The picture comes out portrait or landscape as the paper
    lies in the photo: the long side of the paper goes along the longer pair of sides of
    the quad.
    """
    values = np.atleast_2d(np.asarray(gray, dtype=float))
    if not values.size:
        raise ValueError(tr("There is nothing in this photo to rectify."))
    src = _four(corners)
    width_mm, height_mm = paper_size(paper)
    density = float(px_per_mm)
    if density <= 0.0:
        raise ValueError(tr("The paper needs more than nothing pixels per millimetre."))
    top = float(np.hypot(*(src[1] - src[0])))
    right = float(np.hypot(*(src[2] - src[1])))
    bottom = float(np.hypot(*(src[3] - src[2])))
    left = float(np.hypot(*(src[0] - src[3])))
    if 0.5 * (top + bottom) >= 0.5 * (left + right):
        wide, narrow = max(width_mm, height_mm), min(width_mm, height_mm)
    else:
        wide, narrow = min(width_mm, height_mm), max(width_mm, height_mm)
    out_w = max(2, int(round(wide * density)))
    out_h = max(2, int(round(narrow * density)))
    dst = np.array([[0.0, 0.0], [out_w, 0.0], [out_w, out_h], [0.0, out_h]])
    back = homography(dst, src)
    grid_y, grid_x = np.mgrid[0:out_h, 0:out_w]
    px = grid_x.ravel() + 0.5
    py = grid_y.ravel() + 0.5
    homo = np.stack([px, py, np.ones_like(px)], axis=1) @ back.T
    safe = np.where(np.abs(homo[:, 2]) < 1e-12, 1e-12, homo[:, 2])
    xs = homo[:, 0] / safe
    ys = homo[:, 1] / safe
    return _sample(values, xs, ys).reshape(out_h, out_w)


# --------------------------------------------------------------------------
#  from the dark of the paper to closed outlines
# --------------------------------------------------------------------------

def _fill_small_holes(mask: np.ndarray, area: float) -> np.ndarray:
    """The light regions smaller than `area` pixels become tool: a hole that small is noise.

    A region that touches the edge of the picture is the paper around the tools and stays,
    so a tool that is cut off by the picture is not filled in.
    """
    labels, sizes = _labels(~mask)
    if len(sizes) < 2:
        return mask
    stay = np.zeros(len(sizes), dtype=bool)        # the light regions that stay light
    stay[1:] = sizes[1:] >= area
    on_edge = np.unique(np.concatenate([labels[0, :], labels[-1, :],
                                        labels[:, 0], labels[:, -1]]))
    stay[on_edge] = True
    out = mask.copy()
    out[~stay[labels]] = True
    return out


def _contours(mask: np.ndarray) -> list:
    """The boundary of `mask` as closed loops of points, in pixels with x and y.

    Marching squares over the pixels: a cell is a block of four neighbouring pixels, its
    four corners are those pixels and where the boundary of the mask crosses an edge of
    the cell is where the two corners on that edge are not alike. The crossings of a cell
    are joined as `CASES` says and the crossings of the whole mask into loops: every
    crossing has exactly two neighbours, so the loops close on themselves.
    """
    rows, cols = mask.shape
    pad = np.zeros((rows + 2, cols + 2), dtype=np.int32)
    pad[1:-1, 1:-1] = np.asarray(mask, dtype=bool)
    case = (pad[:-1, :-1] * 8 + pad[:-1, 1:] * 4 + pad[1:, 1:] * 2 + pad[1:, :-1])
    #: where the crossing of a side of a cell is, as an offset on the column and the row
    col = 2 * np.arange(cols + 1) - 1
    row = 2 * np.arange(rows + 1) - 2
    links: dict = {}
    for j, i in zip(*np.nonzero((case != 0) & (case != 15))):
        for first, second in CASES.get(int(case[j, i]), ()):
            dx, dy = STEP[first]
            a = (int(col[i]) + dx, int(row[j]) + dy)
            dx, dy = STEP[second]
            b = (int(col[i]) + dx, int(row[j]) + dy)
            links.setdefault(a, []).append(b)
            links.setdefault(b, []).append(a)
    loops = []
    seen = set()
    for start in links:
        if start in seen:
            continue
        loop = [start]
        seen.add(start)
        before, at = None, start
        while True:
            neighbours = links.get(at, [])
            if len(neighbours) != 2:
                break
            nxt = neighbours[1] if neighbours[0] == before else neighbours[0]
            if nxt == start or nxt in seen:
                break
            loop.append(nxt)
            seen.add(nxt)
            before, at = at, nxt
        if len(loop) >= 3:
            loops.append(np.asarray(loop, dtype=float) / 2.0)
    return loops


def _bends(pts: np.ndarray, tol: float) -> np.ndarray:
    """The points of an open polyline that stay, as a mask (Douglas-Peucker).

    A point stays when it is further than `tol` from the line between the two points that
    stay around it; the two ends always stay.
    """
    keep = np.zeros(len(pts), dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(pts) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        step = pts[j] - pts[i]
        reach = float(np.hypot(step[0], step[1]))
        inner = pts[i + 1:j]
        if reach > 0.0:
            far = np.abs(step[0] * (inner[:, 1] - pts[i, 1])
                         - step[1] * (inner[:, 0] - pts[i, 0])) / reach
        else:
            far = np.hypot(inner[:, 0] - pts[i, 0], inner[:, 1] - pts[i, 1])
        k = int(np.argmax(far))
        if float(far[k]) > tol:
            keep[i + 1 + k] = True
            stack.append((i, i + 1 + k))
            stack.append((i + 1 + k, j))
    return keep


def _simplify(loop: np.ndarray, tol: float) -> np.ndarray:
    """The bends of a closed loop that stay within `tol` of it taken out (Douglas-Peucker).

    A closed loop has no first and last point, so it is straightened as two open chains:
    from its first point to the point farthest from it and back. Straightening it as one
    closed line would measure every point from a chord of no length and would drop the
    corner that the walk over the boundary happened to start next to.
    """
    pts = np.asarray(loop, dtype=float)
    tol = float(tol)
    if len(pts) < 4 or tol <= 0.0:
        return pts
    far = int(np.argmax(np.hypot(*(pts - pts[0]).T)))
    chains = [pts[:far + 1], np.vstack([pts[far:], pts[0]])]
    pieces = [chain[_bends(chain, tol)] for chain in chains]
    out = np.vstack([pieces[0][:-1], pieces[1][:-1]])
    return out if len(out) >= 3 else pts


def _inside(point, poly) -> bool:
    """Whether `point` is within the closed polygon `poly`, by a ray to the right."""
    x, y = float(point[0]), float(point[1])
    within = False
    n = len(poly)
    for k in range(n):
        x0, y0 = float(poly[k][0]), float(poly[k][1])
        x1, y1 = float(poly[(k + 1) % n][0]), float(poly[(k + 1) % n][1])
        if (y0 > y) != (y1 > y):
            cut = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
            if x < cut:
                within = not within
    return within


def _depths(loops: list) -> list:
    """How many other loops every loop lies within: 0 for an outside, 1 for a hole in one."""
    depth = []
    for i, loop in enumerate(loops):
        within = 0
        for j, other in enumerate(loops):
            if i != j and len(other) >= 3 and _inside(loop[0], other):
                within += 1
        depth.append(within)
    return depth


def _orient(loops: list) -> list:
    """The loops as the worksheet reads them: every outer one counter-clockwise, every hole
    within it clockwise."""
    out = []
    for loop, within in zip(loops, _depths(loops)):
        area = polygon_area(loop)
        if area != 0.0 and (area > 0.0) != (within % 2 == 0):
            loop = loop[::-1]
        out.append(np.ascontiguousarray(loop, dtype=float))
    return out


def tools_of(loops: list) -> list:
    """The loops as the tools they are: every outer loop with the holes within it.

    A ring of a spanner is one tool and not two shapes, so the hole follows its outer loop
    in the same group; the worksheet gives every group one source number and reads it as
    one shape with a hole in it.
    """
    depth = _depths(loops)
    groups = []
    for i, loop in enumerate(loops):
        if depth[i] % 2:
            continue                       # a hole: it goes with the tool it is in
        group = [loop]
        for j, other in enumerate(loops):
            if depth[j] % 2 and _inside(other[0], loop):
                group.append(other)
        groups.append(group)
    return groups


def _offset(loops: list, mm: float) -> list:
    """Every outline `mm` further out, with round joins, so a tool has room around itself.

    It is one operation on the whole set of loops and not one per loop, because a hole has
    to grow with its tool: manifold3d knows which loop is a hole and takes it in.
    """
    sheet = mf.CrossSection([np.ascontiguousarray(np.asarray(loop, dtype=float))
                             for loop in loops], mf.FillRule.NonZero)
    grown = sheet.offset(float(mm), mf.JoinType.Round)
    return [np.asarray(poly, dtype=float) for poly in grown.to_polygons()
            if len(poly) >= 3]


def _to_mm(loop: np.ndarray, rows: int, ppm: float) -> np.ndarray:
    """A loop of pixel points as millimetres with the bottom left of the paper at the origin."""
    pts = np.asarray(loop, dtype=float)
    return np.ascontiguousarray(np.column_stack([pts[:, 0] / ppm, (rows - pts[:, 1]) / ppm]))


def trace(rect, px_per_mm, level=None, min_area=MIN_AREA, simplify=SIMPLIFY, clearance=0.0,
          border=BORDER) -> list:
    """The tools on a rectified paper as closed outlines in millimetres.

    `rect` is what `rectify` gives and `px_per_mm` the pixels per millimetre it was made
    at. `level` is the grey the tools are traced at and is the Otsu level of the paper when
    it is not given; `border` millimetres along the edge of the paper are left alone, for
    the shadow of the paper and its edge; holes smaller than `HOLE_MIN` mm² are filled in,
    a hole of a spanner is not; the loops are straightened with `simplify` millimetres, the
    ones under `min_area` mm² are dropped and `clearance` millimetres are added all round.
    The outer loops run counter-clockwise and the holes within them clockwise, so a shape
    with a hole in it stays a shape with a hole in it.
    """
    values = np.atleast_2d(np.asarray(rect, dtype=float))
    rows, cols = values.shape
    if not rows or not cols:
        raise ValueError(tr("There is no paper to trace on."))
    density = float(px_per_mm)
    if density <= 0.0:
        raise ValueError(tr("The paper needs more than nothing pixels per millimetre."))
    if level is None:
        level = otsu(values)
    mask = values >= float(level)
    edge = int(round(float(border) * density))
    if edge > 0:
        if 2 * edge >= min(rows, cols):
            edge = max(0, (min(rows, cols) - 1) // 2)
        mask[:edge, :] = False
        mask[-edge:, :] = False
        mask[:, :edge] = False
        mask[:, -edge:] = False
    if not mask.any():
        raise ValueError(tr("Nothing dark on the paper: the tools have to be darker than it."))
    mask = _fill_small_holes(mask, HOLE_MIN * density * density)
    loops = [_simplify(_to_mm(loop, rows, density), simplify) for loop in _contours(mask)]
    loops = [loop for loop in loops if len(loop) >= 3 and abs(polygon_area(loop)) >= min_area]
    if not loops:
        raise ValueError(tr("Nothing to trace on the paper: every shape on it is smaller than "
                            "{area:g} mm².").format(area=float(min_area)))
    loops = _orient(loops)
    if float(clearance) > 0.0:
        grown = _offset(loops, float(clearance))
        if grown:
            loops = _orient(grown)
    return loops