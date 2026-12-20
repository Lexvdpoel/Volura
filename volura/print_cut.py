"""Print and cut: the artwork on paper, its outline on the laser, over each other.

A sticker or a sign that is printed first and cut after wants the cut to land exactly
on the print. The printer is never quite at 100 %, the sheet slips on the bed and the
paper comes out of the feeder a little turned, so the cut paths of the worksheet are
moved onto the print instead of the other way round. Three registration marks make that
possible: they are printed with the artwork, the laser pointer is jogged onto their
centres one by one and `fit` works out the transform from the design centres to the
measured machine positions - scale, turn, shear and shift in one matrix - which moves
the cut paths over the print.

There are three marks and not four, at the bottom left, the top left and the bottom
right, and that is on purpose: a sheet fed turned 180 degrees then carries marks that
cannot fit three positions, so the cut never runs over the wrong print unnoticed.

`marks`, `mark_loops`, `fit` and `warnings` work on plain numbers in millimetres and
have no Qt in it; the dialogs and the PDF live in `volura/sheet_dialogs.py` and
`volura/window_sheet.py`. The marks are paths on the "Registration marks" layer
(operation "none", so no machine sees them); nothing else is stored - the alignment
step finds the marks again by that layer name.
"""
from __future__ import annotations

import math

import numpy as np

from .i18n import tr

#: mm the marks stand outside the corners of the drawing, what the dialog offers
OFFSET_MIN, OFFSET_MAX = 2.0, 30.0
#: mm the diameter of a mark, what the dialog offers
SIZE_MIN, SIZE_MAX = 3.0, 10.0
#: mm, the width of the thin cross through a mark
CROSS_WIDTH = 0.3
#: the cross of a mark is 1.5 times its size long, end to end
CROSS_LEN = 1.5
#: the points of the circle of a mark
CIRCLE_POINTS = 64
#: mm, the paper of the export dialog: its name and its size in millimetres
PAPERS = (("A4", 210.0, 297.0), ("A3", 297.0, 420.0), ("Letter", 215.9, 279.4))
#: the key of the page that is cut to the drawing
FIT_PAGE = "fit"
#: mm around the drawing on that page
FIT_MARGIN = 10.0


def marks_layer() -> str:
    """The name of the layer the registration marks go on, in the current language.

    The name is document data once a sheet carries marks, like the names of the default
    layers; :func:`marks_layer_names` finds the layer whatever language the sheet was
    made in.
    """
    return tr("Registration marks")


def marks_layer_names() -> tuple:
    """Every name the marks layer can have: current language, English, Dutch."""
    return tuple(dict.fromkeys((marks_layer(), "Registration marks", "Paspunten")))


def marks(bbox, offset=5.0, size=5.0) -> list:
    """The three mark centres around a bounding box `(xmin, ymin, xmax, ymax)`.

    Bottom left, top left and bottom right, each `offset` mm outside its corner. There
    is no mark at the top right on purpose, so a sheet that is fed rotated cannot carry
    marks that fit and the cut never runs over the wrong print unnoticed. `size` says
    nothing about the centres; it is the size the caller draws the marks at, and it is
    here so one call asks for the whole mark.
    """
    xmin, ymin, xmax, ymax = (float(v) for v in bbox)
    o = float(offset)
    return [(xmin - o, ymin - o), (xmin - o, ymax + o), (xmax + o, ymin - o)]


def mark_loops(centre, size=5.0) -> list:
    """One registration mark as loops to print: a filled circle and a thin cross.

    The circle has the diameter `size` in 64 points; the cross is `CROSS_LEN` times the
    size long and `CROSS_WIDTH` mm wide, two thin rectangles through the centre. The
    loops are for the print only - the laser never cuts the marks - and the alignment
    looks at the centre of the circle, which is `centre` itself.
    """
    cx, cy = float(centre[0]), float(centre[1])
    r = 0.5 * float(size)
    ang = np.arange(CIRCLE_POINTS) * (2.0 * math.pi / CIRCLE_POINTS)
    circle = np.column_stack((cx + r * np.cos(ang), cy + r * np.sin(ang)))
    half = 0.5 * CROSS_LEN * float(size)
    w = 0.5 * CROSS_WIDTH
    hbar = np.array([[cx - half, cy - w], [cx + half, cy - w],
                     [cx + half, cy + w], [cx - half, cy + w]])
    vbar = np.array([[cx - w, cy - half], [cx + w, cy - half],
                     [cx + w, cy + half], [cx - w, cy + half]])
    return [np.ascontiguousarray(q) for q in (circle, hbar, vbar)]


def fit(design_pts, machine_pts) -> tuple:
    """The affine transform from the design mark centres to the measured machine ones.

    `design_pts` are the mark centres as they are on the worksheet, `machine_pts` where
    the laser pointer landed on them, both in millimetres and in the order of the marks
    (bottom left, top left, bottom right). Three marks fix the six numbers of the
    transform exactly; more marks go through a least squares fit that spreads the error
    over all of them. The result is `(M, info)`: `M` is the 2x3 matrix that takes a
    design point to its place on the machine, and `info` says what the fit found -
    "scale_x" and "scale_y" (the lengths of the columns of `M`), "rotation" (degrees),
    "shear" (degrees away from 90 between the transformed axes) and "residual" (the
    largest miss in mm, none with three marks).

    Fewer than three marks, or marks on one line, cannot say where the sheet lies:
    ValueError says so.
    """
    a = np.asarray(design_pts, dtype=float).reshape(-1, 2)
    b = np.asarray(machine_pts, dtype=float).reshape(-1, 2)
    if len(a) != len(b):
        raise ValueError(tr("Every mark needs a measured position."))
    if len(a) < 3:
        raise ValueError(tr("At least three marks are needed to place the cut."))
    c = a - a.mean(axis=0)
    sv = np.linalg.svd(c, compute_uv=False)
    if sv[-1] < 1e-9 * max(float(sv[0]), 1.0):
        raise ValueError(tr("The marks lie on one line: Volura can't work out "
                            "the position from them."))
    design = np.column_stack((a, np.ones(len(a))))
    sol, *_ = np.linalg.lstsq(design, b, rcond=None)
    m = np.array([[sol[0, 0], sol[1, 0], sol[2, 0]],
                  [sol[0, 1], sol[1, 1], sol[2, 1]]])
    if abs(float(np.linalg.det(m[:2, :2]))) < 1e-12:
        raise ValueError(tr("The marks lie on one line: Volura can't work out "
                            "the position from them."))
    hit = design @ sol
    residual = float(np.abs(hit - b).max()) if len(b) else 0.0
    u, v = m[:2, 0], m[:2, 1]
    nu, nv = float(np.hypot(*u)), float(np.hypot(*v))
    cos = float(u @ v) / (nu * nv) if nu > 0.0 and nv > 0.0 else 1.0
    return m, {"scale_x": nu, "scale_y": nv,
               "rotation": math.degrees(math.atan2(float(u[1]), float(u[0]))),
               "shear": math.degrees(math.acos(max(-1.0, min(1.0, cos)))) - 90.0,
               "residual": residual}


def warnings(info) -> list:
    """What a fit says about the print and the sheet, in plain words.

    An empty list means the print is at the size of the drawing and the sheet lies flat
    and straight: nothing to check.
    """
    out = []
    scale = 0.5 * (float(info["scale_x"]) + float(info["scale_y"]))
    if scale - 1.0 > 0.02:
        out.append(tr("The print is {p} % larger than the drawing: check that the "
                      "printer prints at 100 % (no 'fit to page').")
                   .format(p=f"{(scale - 1.0) * 100.0:.1f}"))
    elif 1.0 - scale > 0.02:
        out.append(tr("The print is {p} % smaller than the drawing: check that the "
                      "printer prints at 100 % (no 'fit to page').")
                   .format(p=f"{(1.0 - scale) * 100.0:.1f}"))
    if abs(float(info["shear"])) > 1.0:
        out.append(tr("The sheet looks skewed by {a}°: check the measured positions.")
                   .format(a=f"{abs(float(info['shear'])):.1f}"))
    if abs(float(info["rotation"])) > 10.0:
        out.append(tr("The sheet is turned {a}°: is it fed the right way round?")
                   .format(a=f"{abs(float(info['rotation'])):.1f}"))
    return out


def marks_group_centres(sheet) -> list:
    """The centres of the marks on the worksheet, as `(centre, src)` per mark.

    The paths of one mark share their source number, so the groups are the marks; the
    centre of a group is the mean of the centres of its paths, which is the centre of
    the circle whether or not the cross is still there. Sorted by source number, so the
    marks come back in the order they were added.
    """
    groups: dict = {}
    for p in sheet.paths:
        if p.layer not in marks_layer_names() or not len(p.pts):
            continue
        groups.setdefault(int(p.src), []).append(p)
    out = []
    for src, paths in sorted(groups.items()):
        centres = [p.pts.mean(axis=0) for p in paths if len(p.pts)]
        if centres:
            out.append((np.mean(centres, axis=0), src))
    return out


def order_three(centres) -> list:
    """Three mark centres in the order of the dialog: bottom left, top left, bottom right.

    The top left is the highest mark; of the two left the one further left is the bottom
    left and the other the bottom right. On marks made by `marks` this is exact whatever
    the sheet is turned to, because the marks stand on the axes of the drawing.
    """
    c = [tuple(map(float, q)) for q in centres]
    if len(c) != 3:
        return c
    tl = max(range(3), key=lambda i: c[i][1])
    rest = [i for i in range(3) if i != tl]
    bl = min(rest, key=lambda i: c[i][0])
    br = next(i for i in rest if i != bl)
    return [c[bl], c[tl], c[br]]


def printable(sheet) -> list:
    """The paths of the worksheet that go on the paper.

    Everything that is filled - the artwork, in the colour of its layer - and the
    registration marks, in black, on visible layers only. A cut path without a fill is
    not on the paper: the laser cuts what the printer does not print.
    """
    out = []
    for p in sheet.paths:
        lay = sheet.layers.get(p.layer)
        if lay is not None and not getattr(lay, "visible", True):
            continue
        if p.filled or p.layer in marks_layer_names():
            out.append(p)
    return out


def print_bounds(sheet):
    """The `(xmin, ymin, xmax, ymax)` of what goes on the paper, None when nothing does."""
    paths = printable(sheet)
    if not paths:
        return None
    lo = np.full(2, np.inf)
    hi = np.full(2, -np.inf)
    for p in paths:
        if len(p.pts):
            lo = np.minimum(lo, p.pts.min(axis=0))
            hi = np.maximum(hi, p.pts.max(axis=0))
    if not np.isfinite(lo).all():
        return None
    return (float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]))


def page_dims(page, bounds):
    """The page in millimetres for a page key and the bounds of the drawing.

    "a4", "a3" and "letter" are the paper of :data:`PAPERS`; :data:`FIT_PAGE` cuts the
    page to the drawing with `FIT_MARGIN` mm around it, so a wide drawing gets a wide
    page and a tall one a tall one.
    """
    key = str(page or "a4").lower()
    for name, w, h in PAPERS:
        if key == name.lower():
            return w, h
    if key == FIT_PAGE:
        if bounds is None:
            raise ValueError(tr("There is nothing to print: draw a filled shape first."))
        w = float(bounds[2]) - float(bounds[0]) + 2.0 * FIT_MARGIN
        h = float(bounds[3]) - float(bounds[1]) + 2.0 * FIT_MARGIN
        return w, h
    raise ValueError(tr("Unknown page size: {p}.").format(p=key))


def fits(page, bounds) -> bool:
    """Whether the drawing fits the page: the paper is big enough for it, or the page
    is cut to the drawing. A drawing that does not fit is clipped by the printer, so
    the dialog refuses it before anything is written."""
    if str(page or "").lower() == FIT_PAGE:
        return bounds is not None
    if bounds is None:
        return False
    pw, ph = page_dims(page, bounds)
    return (float(bounds[2]) - float(bounds[0]) <= pw + 1e-9
            and float(bounds[3]) - float(bounds[1]) <= ph + 1e-9)