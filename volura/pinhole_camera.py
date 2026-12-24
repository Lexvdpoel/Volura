"""Pinhole cameras for the laser: a light-tight box for a sheet of photo paper.

A pinhole camera is a box with a pinhole in front and the photosensitive paper at the
back: light from the scene goes through the pinhole and paints the paper upside down on
the far wall. There is no lens, so the box may be as deep as you like - the deeper it is,
the wider the view and the longer the exposure - and the pinhole decides how sharp the
picture is.

The optics, in plain words. The **focal length** `f` is the inner depth of the box, from
the pinhole to the paper. The sharpest pinhole is `d = 1.9 × sqrt(f × λ)` with
`λ = 0.00055 mm` (the middle of the visible spectrum, the Rayleigh criterion): a hole
smaller than that lets too little light through, a bigger one blurs the picture by the
circle it casts. The **f-number** is `N = f / d`, the same number a lens would have. The
**angle of view** across the diagonal of the paper is `2 × atan(diag / (2 f))`. And the
exposure: in bright sun a paper of ISO 6 gets `1/ISO` second at f/16 - the Sunny-16 rule;
another f-number scales it by `(N / 16)²`, an overcast sky needs 8 times as much and
indoors 64 times, and an exposure longer than a second gets a reciprocity correction
`t^1.3` (an approximation: paper and film lose sensitivity in long exposures).

The box itself (all millimetres, `pinhole_camera` below). The box is a box with finger
joints (`boxgen.box_panels`) with its back wall dropped - the back is a separate part -
and a fixed top, so the box is light-tight except for the back opening:

* the inner size is the paper plus `lip` on every side in width and height and `focal`
  in depth; the **front** carries a square opening of 20 × 20 at its centre for the
  **pinhole plate**: a 30 × 30 square of the sheet with a 6 mm hole, glued on the inside
  of the front. Glue a piece of thin metal (a drinks can) over the hole and pierce the
  pinhole of the computed diameter with a needle;
* two **rails** glued on the outside of the front, above and below the opening, form the
  channel the **shutter** slides in: a strip 30 wide (`fit` of play in the channel) and
  long enough to cover the opening and leave a grip, with a finger hole at its outer
  end. A **rail cap** on top of each rail overhangs the shutter by 2 mm and holds it in;
* the **back**: a plate that closes the back opening with `fit` all round, pressed
  against a **stop frame** of four strips glued inside the box at `focal` from the
  pinhole, so the plate always closes the opening at the focal plane; the paper is
  taped to it. The plate lies flush with the ends of the walls, so two rubber bands
  round the box hold it against the frame. With `tripod` the
  bottom carries a 7 mm hole for a 1/4" T-nut.

Every part carries its place in 3D (the shutter half open), so the worksheet, the export
and the 3D model reuse them as they do for the tissue box cover.
"""
from __future__ import annotations

import math

import numpy as np

from .boxgen import HoledPanel, Panel, _matrix, box_panels
from .i18n import tr
from .vector2d import TOL, VPath, arc_points

#: the paper sizes of the combo, in millimetres (width, height)
FORMATS = {"9 × 13 cm": (90.0, 130.0), "10 × 15 cm": (100.0, 150.0),
           "13 × 18 cm": (130.0, 180.0), "4 × 5 inch": (101.6, 127.0), "A6": (105.0, 148.0)}
#: mm, the smallest and the largest side of a custom sheet
PAPER_MIN, PAPER_MAX = 40.0, 300.0
#: mm, the smallest and the largest focal length (the inner depth of the box)
FOCAL_MIN, FOCAL_MAX = 25.0, 300.0
#: mm, the thinnest and the thickest sheet a camera is cut from
T_MIN, T_MAX = 3.0, 6.0
#: mm, the play of the back plate and of the shutter, 0 to 0.5 per side
FIT_MIN, FIT_MAX = 0.0, 0.5
#: mm, the margin of material around the paper inside the box
LIP = 4.0
#: mm, the wavelength of green light for the pinhole diameter
LAMBDA = 0.00055
#: mm, the square opening in the front, the square of the pinhole plate and its hole
OPENING, PLATE, PLATE_HOLE = 20.0, 30.0, 6.0
#: mm, the width of the shutter across the slide, the grip it leaves beside the opening
#: and the diameter of its finger hole
SHUTTER_W, SHUTTER_GRIP, SHUTTER_HOLE = 30.0, 20.0, 8.0
#: mm, the width of a rail and of a stop frame strip, and how far a rail cap overhangs
#: the shutter
RAIL_W, FRAME_W, RAIL_OVERHANG = 12.0, 10.0, 2.0
#: mm, the hole of the tripod nut
TRIPOD_HOLE = 7.0
#: mm between two parts on the worksheet, and the widest a row of them may be
CUT_GAP, ROW_MAX = 5.0, 600.0

#: the ISO speeds of the exposure table: photo paper, and two film speeds for comparison
ISOS = (6, 100, 400)
#: the light levels of the table: bright sun, an overcast sky (× 8) and indoors (× 64)
LIGHTS = (("sun", 1.0), ("cloudy", 8.0), ("indoors", 64.0))


class _Labels:
    """The names of the parts, as the 3D model shows them - translated when they are
    asked for, so they follow the language the user picks after start-up."""

    _TEXT = {"bottom": lambda: tr("Bottom"), "front": lambda: tr("Front"),
             "left": lambda: tr("Left"), "right": lambda: tr("Right"),
             "top": lambda: tr("Top"),
             "pinhole plate": lambda: tr("Pinhole plate"),
             "shutter": lambda: tr("Shutter"), "rail": lambda: tr("Shutter rail"),
             "rail cap": lambda: tr("Rail cap"), "back": lambda: tr("Rear plate"),
             "stop": lambda: tr("Stop frame")}

    def __getitem__(self, kind) -> str:
        return self._TEXT[kind]()

    def keys(self):
        return self._TEXT.keys()


#: the names of the parts, as the 3D model shows them
PART_LABELS = _Labels()

X = np.array([1.0, 0.0, 0.0])
Y = np.array([0.0, 1.0, 0.0])
Z = np.array([0.0, 0.0, 1.0])


# --------------------------------------------------------------------------
#  the optics
# --------------------------------------------------------------------------

def pinhole(focal) -> float:
    """The diameter of the sharpest pinhole for a focal length `focal` in millimetres.

    The Rayleigh criterion: `d = 1.9 × sqrt(f × λ)` with λ the wavelength of green
    light. A hole of this diameter balances the light that gets through against the
    blur its own size casts on the paper.
    """
    f = float(focal)
    if f <= 0.0:
        raise ValueError(tr("The focal length must be greater than zero."))
    return 1.9 * math.sqrt(f * LAMBDA)


def f_number(focal, d) -> float:
    """The f-number of a pinhole: `focal / d`, the same number a lens would have."""
    f, d = float(focal), float(d)
    if d <= 0.0:
        raise ValueError(tr("The pinhole must be wider than zero."))
    return f / d


def view_angle(focal, w, h) -> float:
    """The angle of view across the diagonal of a sheet `w` × `h`, in degrees."""
    f = float(focal)
    if f <= 0.0:
        raise ValueError(tr("The focal length must be greater than zero."))
    return math.degrees(2.0 * math.atan(math.hypot(float(w), float(h)) / (2.0 * f)))


def exposure_table(n) -> list:
    """The exposure times for a pinhole of f-number `n`, in seconds.

    Bright sun on a paper of ISO 6 is `1/ISO` second at f/16 - the Sunny-16 rule; a
    different f-number scales it by `(N / 16)²`. An overcast sky needs 8 times as much
    and indoors 64 times. An exposure longer than a second gets a reciprocity
    correction `t^1.3`, an approximation: paper and film lose sensitivity in long
    exposures. Every row is `(iso, sun, cloudy, indoors)` in seconds.
    """
    n = float(n)
    if n <= 0.0:
        raise ValueError(tr("The f-number must be greater than zero."))
    scale = (n / 16.0) ** 2
    rows = []
    for iso in ISOS:
        base = scale / float(iso)
        row = [float(iso)]
        for _name, factor in LIGHTS:
            t = base * factor
            row.append(t ** 1.3 if t > 1.0 else t)
        rows.append(tuple(row))
    return rows


def exposure_text(t) -> str:
    """An exposure time as a word: "1/2 s", "4 s" or "1 min 20 s"."""
    t = float(t)
    if t < 1.0:
        den = 1.0 / t
        whole = int(round(den))
        return tr("1/{n} s").format(n=whole if abs(den - whole) < 0.05 else f"{den:.1f}")
    if t < 60.0:
        return f"{t:.0f} s"
    minutes, seconds = divmod(int(round(t)), 60)
    if minutes >= 60:
        hours, minutes = divmod(minutes, 60)
        if not minutes:
            return tr("{h} h").format(h=hours)
        return tr("{h} h {m} min").format(h=hours, m=minutes)
    if seconds:
        return tr("{m} min {s} s").format(m=minutes, s=seconds)
    return tr("{m} min").format(m=minutes)


# --------------------------------------------------------------------------
#  the shapes
# --------------------------------------------------------------------------

def _rect(x0, y0, x1, y1) -> np.ndarray:
    """A rectangle as a closed loop, counter-clockwise."""
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)


def _circle(u_c, v_c, dia) -> np.ndarray:
    """One round hole of `dia` centred on `(u_c, v_c)`, as a closed loop."""
    return np.ascontiguousarray(
        arc_points(np.array([u_c, v_c]), 0.5 * float(dia), 0.0, 2.0 * math.pi, TOL / 4.0)[:-1])


def _oval(u_c, v_c, w, h) -> np.ndarray:
    """An oval of `w` × `h` centred on `(u_c, v_c)`, as a closed loop."""
    unit = arc_points(np.zeros(2), 1.0, 0.0, 2.0 * math.pi, TOL / 4.0)[:-1]
    return np.ascontiguousarray(np.column_stack(
        [u_c + 0.5 * float(w) * unit[:, 0], v_c + 0.5 * float(h) * unit[:, 1]]))


def _paper_size(paper, paper_w, paper_h):
    """The paper in millimetres: a format of `FORMATS`, or a custom size."""
    if paper is not None and str(paper).strip() and str(paper) != "custom":
        key = str(paper).strip()
        if key not in FORMATS:
            raise ValueError(tr("That paper size is unknown: choose one of the formats or "
                                "Custom for a size of your own."))
        return FORMATS[key]
    w = PAPER_MIN if paper_w is None else float(paper_w)
    h = PAPER_MIN if paper_h is None else float(paper_h)
    for name, value in ((tr("The width of the paper"), w), (tr("The height of the paper"), h)):
        if not PAPER_MIN <= value <= PAPER_MAX:
            raise ValueError(tr("{name} is between {lo:g} and {hi:g} mm.")
                             .format(name=name, lo=PAPER_MIN, hi=PAPER_MAX))
    return w, h


def _check(focal, t, fit, paper_w, paper_h):
    """The numbers of the camera as they are used further on, or a ValueError that says
    what is wrong with them."""
    t, fit = float(t), float(fit)
    if not T_MIN <= t <= T_MAX:
        raise ValueError(tr("The sheet of a pinhole camera is between {lo:g} and {hi:g} mm "
                            "thick.").format(lo=T_MIN, hi=T_MAX))
    if not FIT_MIN <= fit <= FIT_MAX:
        raise ValueError(tr("The fit is between {lo:g} and {hi:g} mm.")
                         .format(lo=FIT_MIN, hi=FIT_MAX))
    if focal is None:
        focal = 0.5 * math.hypot(paper_w, paper_h)
    focal = float(focal)
    if not FOCAL_MIN <= focal <= FOCAL_MAX:
        raise ValueError(tr("The focal length is between {lo:g} and {hi:g} mm.")
                         .format(lo=FOCAL_MIN, hi=FOCAL_MAX))
    return focal, t, fit


# --------------------------------------------------------------------------
#  the camera
# --------------------------------------------------------------------------

def pinhole_camera(paper="9 × 13 cm", paper_w=None, paper_h=None, focal=None, t=3.0,
                   fit=0.1, lip=LIP, tripod=True) -> dict:
    """A pinhole camera for the laser: the flat parts and the camera in 3D.

    `paper` is a format of `FORMATS`; `paper_w` and `paper_h` (40 to 300 mm) give a size
    of your own instead. `focal` is the inner depth of the box from the pinhole to the
    paper in millimetres (25 to 300); None takes half the diagonal of the paper, for a
    wide view. `t` is the sheet thickness (3 to 6 mm), `fit` the play of the back plate
    and of the shutter (0 to 0.5 mm per side) and `lip` the margin of material around
    the paper inside the box. `tripod` puts a 7 mm hole in the bottom for a 1/4" T-nut.

    The result holds `"parts"` - every part with its name and the loops to cut, the
    outline first and then the holes - `"panels"` the same parts in the place they stand
    in the camera, the shutter half open, `"cut"` the flat parts laid out in rows,
    `"focal"`, `"pinhole"`, `"f_number"` and `"angle"` the optics, `"exposure"` the
    exposure table, `"size"` the outer (width, height, depth) of the camera and `"note"`
    a short word about it.
    """
    paper_w, paper_h = _paper_size(paper, paper_w, paper_h)
    focal, t, fit = _check(focal, t, fit, paper_w, paper_h)
    lip = float(lip)
    if lip < 0.0:
        raise ValueError(tr("The margin around the paper cannot be negative."))
    iw, ih = paper_w + 2.0 * lip, paper_h + 2.0 * lip      # the inner size of the box
    W, D, H = iw + 2.0 * t, focal + 2.0 * t, ih + 2.0 * t  # the outer size of the box
    x_c, z_c = 0.5 * W, t + 0.5 * ih                       # the centre of the front
    y_open = t + focal                                     # the plane of the back opening
    d = pinhole(focal)
    n = f_number(focal, d)

    # -- the box: a box with finger joints and a fixed top, with its back wall dropped -
    #    the back plate closes the opening. The front carries the opening for the
    #    pinhole plate and the bottom the hole of the tripod nut
    panels = box_panels(iw, focal, ih, t, lid="closed")
    sleeve, parts = [], []

    def add(name, loop, holes=(), M=None):
        """One part: its name, the loop to cut, the holes and its place in 3D."""
        loop = np.ascontiguousarray(np.asarray(loop, dtype=float))
        holes = [np.ascontiguousarray(np.asarray(q, dtype=float)) for q in holes]
        if M is not None:
            if holes:
                sleeve.append(HoledPanel(name, VPath(loop, True, filled=True), M, t, {},
                                         holes))
            else:
                sleeve.append(Panel(name, VPath(loop, True, filled=True), M, t, {}))
        parts.append({"name": name, "cut": [loop] + holes})
        return loop, holes

    bottom_holes = ([_circle(0.5 * W, 0.5 * D, TRIPOD_HOLE)] if tripod else [])
    # the opening is centred on the paper, which lies centred in the inner space
    opening = _rect(0.5 * iw - 0.5 * OPENING, 0.5 * ih - 0.5 * OPENING,
                    0.5 * iw + 0.5 * OPENING, 0.5 * ih + 0.5 * OPENING)
    for i, kind in ((0, "bottom"), (1, "front"), (3, "left"), (4, "right"), (5, "top")):
        p = panels[i]
        name = PART_LABELS[kind]
        holes = bottom_holes if i == 0 else ([opening] if i == 1 else [])
        M = np.array(p.matrix(), dtype=float)
        loop = np.ascontiguousarray(p.points, dtype=float)
        if holes:
            sleeve.append(HoledPanel(name, VPath(loop, True, filled=True), M, t, p.edges,
                                     list(holes)))
        else:
            sleeve.append(Panel(name, VPath(loop, True, filled=True), M, t, p.edges))
        parts.append({"name": name, "cut": [loop] + list(holes)})

    # -- the pinhole plate, glued on the inside of the front over the opening
    add(PART_LABELS["pinhole plate"],
        _rect(-0.5 * PLATE, -0.5 * PLATE, 0.5 * PLATE, 0.5 * PLATE),
        [_circle(0.0, 0.0, PLATE_HOLE)],
        _matrix(X, Z, Y, (x_c, t, z_c)))
    # -- the shutter, half open: its inner edge at the centre of the opening. It slides
    #    on the outside of the front between the rails, under the rail caps
    shutter_l = OPENING + SHUTTER_GRIP
    add(PART_LABELS["shutter"],
        _rect(-0.5 * shutter_l, -0.5 * SHUTTER_W, 0.5 * shutter_l, 0.5 * SHUTTER_W),
        [_circle(-0.5 * shutter_l + 0.5 * SHUTTER_HOLE + 3.0, 0.0, SHUTTER_HOLE)],
        _matrix(X, Z, -Y, (x_c + 0.5 * shutter_l, 0.0, z_c)))
    # -- the two rails above and below the opening and the two caps on top of them
    rail_w = min(RAIL_W, 0.5 * ih - (0.5 * SHUTTER_W + 0.5 * fit) - 1.0)
    rail_l = min(shutter_l + OPENING, max(20.0, iw - 6.0))
    rail_z = 0.5 * SHUTTER_W + 0.5 * fit                # the inner face of a rail
    over = RAIL_OVERHANG + 0.5 * fit                    # how far a cap reaches over
    rail = _rect(-0.5 * rail_l, 0.0, 0.5 * rail_l, rail_w)
    add(PART_LABELS["rail"], rail, (),
        _matrix(X, Z, -Y, (x_c, 0.0, z_c + rail_z)))
    add(PART_LABELS["rail"], rail, (),
        _matrix(X, Z, -Y, (x_c, 0.0, z_c - rail_z - rail_w)))
    add(PART_LABELS["rail cap"], _rect(-0.5 * rail_l, -over, 0.5 * rail_l, rail_w), (),
        _matrix(X, Z, -Y, (x_c, -t, z_c + rail_z)))
    add(PART_LABELS["rail cap"], _rect(-0.5 * rail_l, -rail_w, 0.5 * rail_l, over), (),
        _matrix(X, Z, -Y, (x_c, -t, z_c - rail_z)))
    # -- the back plate, pressed against the stop frame at the back opening
    back_w, back_h = iw - 2.0 * fit, ih - 2.0 * fit
    add(PART_LABELS["back"],
        _rect(-0.5 * back_w, -0.5 * back_h, 0.5 * back_w, 0.5 * back_h), (),
        _matrix(X, Z, Y, (x_c, y_open, z_c)))
    # -- the stop frame: four strips glued to the four inner walls at the back, the top
    #    and bottom ones between the side ones so no two overlap at a corner
    y_stop = y_open - FRAME_W                           # the front face of the frame
    add(PART_LABELS["stop"], _rect(0.0, 0.0, iw - 2.0 * t, FRAME_W), (),
        _matrix(X, Y, Z, (2.0 * t, y_stop, t)))
    add(PART_LABELS["stop"], _rect(0.0, 0.0, iw - 2.0 * t, FRAME_W), (),
        _matrix(X, Y, -Z, (2.0 * t, y_stop, H - t)))
    add(PART_LABELS["stop"], _rect(0.0, 0.0, FRAME_W, ih), (),
        _matrix(Y, Z, X, (t, y_stop, t)))
    add(PART_LABELS["stop"], _rect(0.0, 0.0, FRAME_W, ih), (),
        _matrix(Y, Z, -X, (W - t, y_stop, t)))
    # (the back plate lies flush with the ends of the walls: two rubber bands round the
    # box hold it against the stop frame - a turn button on a wall could not reach it)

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

    return {"panels": sleeve, "parts": parts, "cut": cut, "focal": focal, "pinhole": d,
            "f_number": n, "angle": view_angle(focal, paper_w, paper_h),
            "exposure": exposure_table(n), "size": (W, H, D),
            "note": _note(d, n, view_angle(focal, paper_w, paper_h))}


def _note(d, n, angle) -> str:
    """The line under the preview: the pinhole, the f-number and the view."""
    return tr("Pinhole {d} mm, f/{n}, {a}° across; paint the inside black, seal the "
              "joints and hold the back on with two rubber bands").format(d=f"{d:.2f}", n=round(n), a=round(angle))
