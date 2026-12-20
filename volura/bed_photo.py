"""Straightening a photo of the laser bed to the real bed size.

A photo of the bed is taken from a fixed camera above it (or with a phone).
Four corner points of the bed in the photo map it onto a rectangle of the real
bed size with a homography; inverting that mapping and sampling the photo
bilinearly gives a straight image of the bed as seen from above, which the
worksheet can draw under the drawing, so a job can be placed on a leftover
piece of material. numpy only, no Qt.
"""

import numpy as np

# Largest straightened image, in pixels on either side.
MAX_SIZE = 4000

# Grey used for output pixels that fall outside the photo.
OUTSIDE = 128

# Rows of the straightened image computed at once: a whole big image at once
# would need gigabytes of intermediate arrays, a strip needs megabytes.
STRIP = 256


def _cross(a, b, c):
    """Cross product of (b - a) and (c - a), z component."""
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def corners_ok(corners, w, h):
    """True when the four points lie inside the photo and form a convex
    quadrilateral in the given order (front-left, front-right, back-right,
    back-left), with no crossing sides."""
    try:
        pts = np.asarray(corners, dtype=float)
    except (TypeError, ValueError):
        return False
    if pts.shape != (4, 2):
        return False
    if pts[:, 0].min() < 0 or pts[:, 0].max() >= w:
        return False
    if pts[:, 1].min() < 0 or pts[:, 1].max() >= h:
        return False
    cross = [_cross(pts[i], pts[(i + 1) % 4], pts[(i + 2) % 4]) for i in range(4)]
    return all(c > 0 for c in cross) or all(c < 0 for c in cross)


def parse_corners(text):
    """The corners as remembered in the settings - "x1,y1,x2,y2,x3,y3,x4,y4"
    - as a (4, 2) array, or None when the text holds no eight numbers."""
    try:
        values = [float(v) for v in str(text).split(",")]
    except (TypeError, ValueError):
        return None
    if len(values) != 8:
        return None
    return np.array(values, dtype=float).reshape(4, 2)


def format_corners(points):
    """The four corners as the text of the settings: eight numbers, in order."""
    pts = np.asarray(points, dtype=float).reshape(4, 2)
    return ",".join(f"{v:g}" for v in pts.ravel())


def homography(src, dst):
    """The 3x3 projective transform mapping the four points `src` (photo
    pixels) onto the four points `dst` (bed millimetres), by the direct
    linear transform with h33 = 1. src and dst are (4, 2) arrays in the same
    point order. Raises ValueError when three points are (almost) on one line
    or two points coincide."""
    src = np.asarray(src, dtype=float)
    dst = np.asarray(dst, dtype=float)
    if src.shape != (4, 2) or dst.shape != (4, 2):
        raise ValueError("Four points are needed for a homography.")
    for i in range(4):
        for j in range(i + 1, 4):
            if np.hypot(*(src[i] - src[j])) < 1e-9:
                raise ValueError("Two corner points coincide.")
    for i in range(4):
        a, b, c = src[i], src[(i + 1) % 4], src[(i + 2) % 4]
        if abs(_cross(a, b, c)) < 1e-6 * max(1.0, np.hypot(*(b - a)) * np.hypot(*(c - b))):
            raise ValueError("Three corner points lie on one line.")
    rows = []
    for (x, y), (u, v) in zip(src, dst):
        # h33 = 1, so the eight unknowns stand on one side and h31, h32 come along
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y])
    a = np.array(rows, dtype=float)
    b = np.empty(8)
    b[0::2] = dst[:, 0]
    b[1::2] = dst[:, 1]
    try:
        h = np.linalg.solve(a, b)
    except np.linalg.LinAlgError:
        raise ValueError("The corner points do not define a transform.")
    return np.append(h, 1.0).reshape(3, 3)


def apply(H, pts):
    """Map the (N, 2) points through the homography H, returning an (N, 2) array."""
    pts = np.asarray(pts, dtype=float).reshape(-1, 2)
    homo = pts @ H[:, :2].T + H[:, 2]
    w = homo[:, 2:3]
    return homo[:, :2] / w


def straighten(img, corners, bed_w, bed_h, px_per_mm=2.0):
    """Straighten a photo of the bed to a view from above.

    `img` is an (h, w, 3) uint8 RGB array of the photo; `corners` are the
    photo pixels of the bed's front-left, front-right, back-right and
    back-left corner (front = Y 0 of the worksheet, left = X 0). The result
    is an (round(bed_h * px_per_mm), round(bed_w * px_per_mm), 3) uint8
    image of the bed seen from straight above, with row 0 the BACK of the
    bed (so it can be drawn with Y up). Every output pixel centre is mapped
    through the inverse homography and sampled bilinearly; pixels that fall
    outside the photo become mid grey (128). The output is capped at
    4000 x 4000 pixels: px_per_mm is lowered automatically to fit."""
    img = np.asarray(img)
    if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
        raise ValueError("The photo must be an (h, w, 3) uint8 RGB array.")
    ph, pw = img.shape[:2]
    bed_w = float(bed_w)
    bed_h = float(bed_h)
    if bed_w <= 0 or bed_h <= 0:
        raise ValueError("The bed size must be positive.")
    px_per_mm = float(px_per_mm)
    out_w = max(1, int(round(bed_w * px_per_mm)))
    out_h = max(1, int(round(bed_h * px_per_mm)))
    if out_w > MAX_SIZE or out_h > MAX_SIZE:
        px_per_mm = min(MAX_SIZE / bed_w, MAX_SIZE / bed_h)
        out_w = max(1, int(round(bed_w * px_per_mm)))
        out_h = max(1, int(round(bed_h * px_per_mm)))

    corners = np.asarray(corners, dtype=float)
    # Photo pixels -> bed mm: corners (fl, fr, br, bl) -> (0,0), (w,0), (w,h), (0,h)
    dst = np.array([[0.0, 0.0], [bed_w, 0.0], [bed_w, bed_h], [0.0, bed_h]])
    H = homography(corners, dst)
    Hi = np.linalg.inv(H)

    # Output pixel (col, row): row 0 is the back of the bed (Y = bed_h),
    # so bed Y runs downwards in output rows while it grows upwards on the bed.
    cols = np.arange(out_w) + 0.5
    out = np.full((out_h, out_w, 3), OUTSIDE, dtype=np.uint8)
    for row0 in range(0, out_h, STRIP):
        rows = np.arange(row0, min(out_h, row0 + STRIP))
        xs, ys = np.meshgrid(cols, rows + 0.5)
        bed_x = xs / px_per_mm
        bed_y = bed_h - ys / px_per_mm
        photo = apply(Hi, np.stack([bed_x, bed_y], axis=-1))
        x, y = photo[:, 0], photo[:, 1]
        inside = (x >= -0.5) & (x <= pw - 0.5) & (y >= -0.5) & (y <= ph - 0.5)
        if not inside.any():
            continue
        n = rows.size
        block = out[row0:row0 + n]
        x0 = np.clip(np.floor(x).astype(int), 0, pw - 1)
        y0 = np.clip(np.floor(y).astype(int), 0, ph - 1)
        x1 = np.minimum(x0 + 1, pw - 1)
        y1 = np.minimum(y0 + 1, ph - 1)
        fx = np.clip(x - x0, 0.0, 1.0)[:, None]
        fy = np.clip(y - y0, 0.0, 1.0)[:, None]
        p00 = img[y0, x0].astype(float)
        p01 = img[y0, x1].astype(float)
        p10 = img[y1, x0].astype(float)
        p11 = img[y1, x1].astype(float)
        top = p00 * (1 - fx) + p01 * fx
        bot = p10 * (1 - fx) + p11 * fx
        sampled = (top * (1 - fy) + bot * fy).astype(np.uint8)
        block[inside.reshape(n, out_w)] = sampled[inside]
    return out