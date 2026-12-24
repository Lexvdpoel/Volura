"""Sundials: a horizontal garden sundial for the laser, in two parts.

No Qt in this file. It gives the sundial as the flat parts to cut from sheet, as boxgen
panels for the 3D preview and as the layout on the worksheet, so it can be tested on its
own and reused by the worksheet.

A **horizontal sundial** lies flat on the ground and tells the hour by the shadow of a
triangle - the **gnomon**. At latitude φ the sun crosses the meridian at noon, and an hour
before or after noon its shadow has turned by the hour angle H = 15° × (hour − 12): the
earth turns 15 degrees an hour. The shadow of the gnomon's sloping edge (the **style**,
which points at the celestial pole) falls along a straight line on the dial: the hour line
of hour angle H makes the angle θ with the noon line where **tan θ = sin φ × tan H**. At
the equator (φ = 0) the dial has no hour lines at all and at the pole (φ = 90) every line
is its own hour angle, which is why a horizontal dial only works between the tropics and
near the poles - and why `sundial()` refuses a latitude closer than 10 degrees to either.

The noon line runs along the plate's +y axis (towards the north), the morning hours to
the west of it and the afternoon hours to the east; below the equator (a negative
latitude) sin φ turns negative and the dial mirrors itself - the morning hours come on the
east side - and the gnomon stands the other way round, its style pointing at true south.

The gnomon is a right triangle that stands on the noon line: its base runs from the dial
centre towards the pole over `0.4 × size` millimetres, and its sloping edge rises from the
centre at exactly the latitude angle. Because the sheet has a thickness `t`, the shadow of
the style does not fall from a single line but from the faces of the gnomon: the morning
hour lines start at the west face and the afternoon lines at the east face (their origins
move ±t/2 in x), and the noon line becomes two lines at ±t/2 - the two faces of the
gnomon, each casting its own noon shadow. The two tabs under the base of the gnomon pass
through two slots in the plate, so the style's foot sits at the dial centre.

The longitude correction shifts every hour angle: the time zone meridian is up to 30
degrees away from where the dial stands, which is 4 minutes of sun per degree, so an hour
line moves by that many degrees of hour angle and the dial reads the clock of the zone.

What goes wrong is a `ValueError` with a word the user can act on: a latitude too close
to the equator or the pole, a longitude correction out of range, an unknown shape, a size,
a sheet or the hours out of range, or a first hour that does not come before the last.
"""
from __future__ import annotations

import math

import numpy as np

from . import boxgen, clock_face, egg_crate
from .i18n import tr
from .vector2d import VPath

#: degrees, the latitude may not be closer to the equator or the pole than this
LAT_MIN = 10.0
LAT_MAX = 66.0
LATITUDE_DEFAULT = 52.0
#: degrees, the difference between the longitude of the dial and its time zone meridian
LON_MIN = -30.0
LON_MAX = 30.0
LON_OFFSET_DEFAULT = 0.0
#: mm, the diameter or the side of the plate, and its range
SIZE_MIN = 100.0
SIZE_MAX = 400.0
SIZE_DEFAULT = 200.0
#: mm, the sheet may not be thinner or thicker than this
T_MIN = 3.0
T_MAX = 12.0
T_DEFAULT = 6.0
#: the hours the dial shows, from `first` to `last` o'clock
HOUR_MIN = 4
HOUR_MAX = 20
FIRST_DEFAULT = 6
LAST_DEFAULT = 18
#: mm, the room on a mortise
FIT_MIN = 0.0
FIT_MAX = 0.5
FIT_DEFAULT = 0.1

#: mm, the plate edge stays free of lines
MARGIN = 8.0
#: mm, the width of an engraved hour line
LINE_W = 0.4
#: the part of the radius where the hour lines start and the half-hour lines start
R_IN_F = 0.25
HALF_R_IN_F = 0.6
#: the part of the size the gnomon base reaches from the dial centre
BASE_F = 0.4
#: the height of an hour number as a fraction of the size of the plate
NUM_F = 0.09
#: mm, the length of a tab under the gnomon
TAB_L = 15.0

#: mm, the room between the end of an hour line and its number
NUM_GAP = 1.5


def _line_stop(size) -> float:
    """How far from the centre the hour lines run: short of the band at the edge of the
    plate that holds the numbers."""
    return 0.5 * float(size) - MARGIN - NUM_F * float(size) - NUM_GAP


#: mm between two parts on the worksheet
CUT_GAP = 5.0
#: the parts per row of the layout on the worksheet
CUT_ROW = 4

#: the shapes of the plate
SHAPES = ("round", "square")


class _Labels:
    """The names of the parts, as the 3D model shows them - translated when they are
    asked for, so they follow the language the user picks after start-up."""

    _TEXT = {"plate": lambda: tr("Dial plate"), "gnomon": lambda: tr("Gnomon")}

    def __getitem__(self, kind) -> str:
        return self._TEXT[kind]()

    def keys(self):
        return self._TEXT.keys()


#: the names of the parts, as the 3D model shows them
PANEL_LABELS = _Labels()


# --------------------------------------------------------------------------
#  the hours
# --------------------------------------------------------------------------

def _hour_angle(latitude, hour, longitude_offset=0.0) -> float:
    """The angle θ in degrees between the hour line of `hour` and the noon line,
    positive towards the east.

    The hour angle is H = 15° × (hour − 12) + longitude offset (4 minutes of sun per
    degree of longitude), and tan θ = sin φ × tan H. Below the equator sin φ is negative
    and the dial mirrors itself: the morning hours come on the east side.
    """
    h = math.radians(15.0 * (float(hour) - 12.0) + float(longitude_offset))
    # atan2 keeps the hours before six and after six in the evening - an hour angle past
    # 90 degrees - in their own quadrant, behind the east-west line
    return math.degrees(math.atan2(math.sin(math.radians(float(latitude))) * math.sin(h),
                                   math.cos(h)))


def _hour_text(hour, roman) -> str:
    """The number of `hour` on the dial: Arabic, or the Roman numeral, with 13 → I."""
    hour = int(hour)
    if not roman:
        return str(hour)
    return clock_face.ROMAN[hour % 12]


def _circle(radius) -> np.ndarray:
    """A circle of `radius` around the origin, counter-clockwise."""
    r = float(radius)
    n = max(24, math.ceil(math.pi / math.acos(max(-1.0, 1.0 - 0.05 / max(r, 1e-9)))))
    t = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    return np.column_stack([r * np.cos(t), r * np.sin(t)])


def _plate_outline(shape, size) -> np.ndarray:
    """The outline of the plate, centred on the origin: a circle of `size` across, or a
    square of side `size`."""
    size = float(size)
    kind = str(shape or "round").strip().lower()
    if kind == "round":
        return _circle(0.5 * size)
    if kind == "square":
        h = 0.5 * size
        return np.array([[-h, -h], [h, -h], [h, h], [-h, h]], dtype=float)
    raise ValueError(tr("A sundial plate is round or square."))


def _direction(theta, latitude) -> np.ndarray:
    """The unit vector along which the hour line of the angle `theta` runs on the plate.

    Above the equator the noon shadow points north (+y) and `theta` is measured from
    there towards the east. Below it the sun stands in the north at noon, so the shadow
    - and the whole fan of hour lines - points south, where the gnomon stands: the same
    angle, turned half a turn. (`_hour_angle` already mirrors the angles below the
    equator, so together the morning lines still come on the west side.)"""
    th = math.radians(float(theta))
    u = np.array([math.sin(th), math.cos(th)])
    return u if float(latitude) >= 0.0 else -u


def _origin(d, t) -> np.ndarray:
    """Where the hour line along `d` radiates from: the face of the gnomon on its side.

    A gnomon of `t` millimetres has two style edges; the morning shadow is cast by the
    west one and the afternoon shadow by the east one, so the dial is split by the
    thickness of the gnomon and every line starts from the face it lies beside."""
    return np.array([math.copysign(0.5 * float(t), float(d[0])), 0.0])


def _ray_end(o, d, shape, r_end) -> float:
    """How far the ray from `o` along `d` runs before it reaches the margin of the plate."""
    if str(shape or "round").strip().lower() == "square":
        out = []
        for k in (0, 1):
            if abs(float(d[k])) > 1e-12:
                out.append((r_end - math.copysign(1.0, float(d[k])) * float(o[k]))
                           / abs(float(d[k])))
        return min(out)
    od = float(np.dot(o, d))
    return -od + math.sqrt(max(0.0, od * od - float(np.dot(o, o)) + r_end * r_end))


def _ray_line(o, d, s0, s1) -> np.ndarray | None:
    """The engraved hour line from `o` along the unit vector `d`, from `s0` to `s1` along
    that ray, as a thin rectangle. None when the start is already past the end."""
    if not s1 > s0:
        return None
    u = np.asarray(d, dtype=float)
    v = np.array([-u[1], u[0]])
    a, b = o + s0 * u, o + s1 * u
    hw = 0.5 * LINE_W
    return np.ascontiguousarray(np.array([a - hw * v, a + hw * v, b + hw * v, b - hw * v],
                                         dtype=float))


def _text(text, height) -> list[np.ndarray]:
    """The centred loops of `text` `height` millimetres high; empty without a Qt app,
    without fonts or when the text draws nothing."""
    from PySide6.QtGui import QGuiApplication
    if QGuiApplication.instance() is None or not text:
        return []
    from . import fonts
    if not fonts.has_fonts():
        return []
    try:
        loops = fonts.text_loops(text, height=float(height))
    except Exception:
        return []
    if not loops:
        return []
    allp = np.concatenate([np.asarray(L, dtype=float) for L in loops])
    c = 0.5 * (allp.min(axis=0) + allp.max(axis=0))
    return [np.ascontiguousarray(np.asarray(L, dtype=float) - c) for L in loops]


# --------------------------------------------------------------------------
#  the gnomon
# --------------------------------------------------------------------------

def gnomon_contour(base, height, t) -> np.ndarray:
    """The closed contour of the gnomon, laid flat: a right triangle with its base
    `base` long along the noon line - the foot of the style at (0, 0), the sloping edge
    up to the high corner at (`base`, `height`) - and two tabs under the base that pass
    through the slots of the plate.

    The tabs hang `t` below the base line, so they come out flush with the underside of
    the plate when the gnomon stands on it.
    """
    b = float(base)
    pts = [(0.0, 0.0), (0.0, -float(t)), (TAB_L, -float(t)), (TAB_L, 0.0),
           (b - TAB_L, 0.0), (b - TAB_L, -float(t)), (b, -float(t)), (b, 0.0),
           (b, float(height))]
    return boxgen._clean(np.asarray(pts, dtype=float))


def _gnomon_matrix(latitude, t):
    """The matrix that puts the gnomon in its place: upright in the yz-plane, its base
    on the top of the plate (which stands from z = 0 to z = t) and its tabs through the
    slots. Above the equator the base runs north (+y); below it the base runs south, so
    the style points at the south pole."""
    if float(latitude) >= 0.0:
        return boxgen._matrix(boxgen.Y, boxgen.Z, boxgen.X, (-0.5 * t, 0.0, t))
    return boxgen._matrix(-boxgen.Y, boxgen.Z, -boxgen.X, (0.5 * t, 0.0, t))


# --------------------------------------------------------------------------
#  the sundial
# --------------------------------------------------------------------------

def _hour_lines(latitude, longitude_offset, shape, size, t, first, last):
    """The engraved hour lines and the hour entries of the dial, as `sundial` draws them.

    One thin rectangle per line: the whole hours from `first` to `last`, the half hours
    in between (the shorter ones) and the noon as two lines at the two faces of the
    gnomon. Every line radiates from the face of the gnomon on its side (`_origin`) and
    runs on the side of the plate the shadow falls on (`_direction`). The result is `(lines, hours)`, the lines as loops and the hours as one
    entry `{"hour", "angle"}` per whole hour - the noon counted once.
    """
    radius = 0.5 * float(size)
    r_in = R_IN_F * radius                     # where the hour lines start
    r_half = HALF_R_IN_F * radius              # and the shorter half-hour lines
    r_end = _line_stop(size)                   # where they stop, short of the numbers
    r_half = min(r_half, r_end - 0.25 * (r_end - r_in))
    lines, hours = [], []
    for h in range(int(first), int(last) + 1):
        hours.append({"hour": h, "angle": _hour_angle(latitude, h, longitude_offset)})
    marks = list(hours)
    for h in range(int(first), int(last)):     # the half hours in between
        marks.append({"hour": h + 0.5,
                      "angle": _hour_angle(latitude, h + 0.5, longitude_offset)})
    for entry in marks:
        theta, h = entry["angle"], entry["hour"]
        s_in = r_half if h != int(h) else r_in
        d = _direction(theta, latitude)
        if theta == 0.0:                       # noon: the two faces of the gnomon
            for sign in (-1.0, 1.0):
                o = np.array([sign * 0.5 * float(t), 0.0])
                loop = _ray_line(o, d, s_in, _ray_end(o, d, shape, r_end))
                if loop is not None:
                    lines.append(loop)
            continue
        o = _origin(d, t)
        loop = _ray_line(o, d, s_in, _ray_end(o, d, shape, r_end))
        if loop is not None:
            lines.append(loop)
    return lines, hours


def _box(loops):
    """The bounding box (lo, hi) of some loops."""
    allp = np.concatenate([np.asarray(q, dtype=float) for q in loops])
    return allp.min(axis=0), allp.max(axis=0)


def _apart(a, b, gap) -> bool:
    """Whether two boxes keep `gap` between them."""
    return bool(np.any(a[0] > b[1] + gap) or np.any(b[0] > a[1] + gap))


def _inside(box, shape, size) -> bool:
    """Whether a box stays on the plate, a little in from its edge."""
    edge = 0.5 * float(size) - 0.25 * MARGIN
    lo, hi = box
    if shape == "square":
        return bool(np.all(lo >= -edge) and np.all(hi <= edge))
    corners = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])
    return bool(np.all(np.hypot(corners[:, 0], corners[:, 1]) <= edge))


def _numbers(hours, latitude, shape, size, t, roman, num_h, label) -> list:
    """The engraved hour numbers: each one beyond the end of its own line, in the band at
    the edge of the plate, as large as `num_h` allows without two numbers touching each
    other or the latitude `label`, or running off the plate. Below 0.4 of that height a
    number that still collides is left out (the noon first kept, then every other)."""
    stop = _line_stop(size)
    fixed = [_box(label)] if label else []
    order = sorted(range(len(hours)), key=lambda i: (hours[i]["angle"] != 0.0, i % 2, i))
    h = float(num_h)
    while True:
        placed = {}
        clash = False
        for i in order:
            entry = hours[i]
            loops = _text(_hour_text(entry["hour"], roman), h)
            if not loops:
                continue
            lo, hi = _box(loops)
            w = hi - lo
            d = _direction(entry["angle"], latitude)
            o = _origin(d, t) if entry["angle"] != 0.0 else np.zeros(2)
            reach = 0.5 * (w[0] * abs(float(d[0])) + w[1] * abs(float(d[1])))
            c = o + (_ray_end(o, d, shape, stop) + NUM_GAP + reach) * d
            moved = [np.ascontiguousarray(q - 0.5 * (lo + hi) + c) for q in loops]
            box = _box(moved)
            ok = _inside(box, shape, size) and all(
                _apart(box, other, 0.5) for other in fixed + [b for b, _m in placed.values()])
            if ok:
                placed[i] = (box, moved)
            else:
                clash = True
        if not clash or h <= 0.4 * float(num_h):
            break
        h *= 0.9
    return [q for i in sorted(placed) for q in placed[i][1]]


def sundial(latitude=LATITUDE_DEFAULT, longitude_offset=LON_OFFSET_DEFAULT, shape="round",
            size=SIZE_DEFAULT, t=T_DEFAULT, first=FIRST_DEFAULT, last=LAST_DEFAULT,
            roman=False, fit=FIT_DEFAULT) -> dict:
    """A horizontal garden sundial for the laser or the mill.

    `latitude` is the latitude of the place in degrees (positive north, negative south,
    between 10 and 66 on either side), `longitude_offset` the difference between the
    longitude of the place and its time zone meridian in degrees (-30..30: every hour
    line shifts by that many degrees of hour angle, so the dial reads the clock time of
    the zone), `shape` "round" or "square", `size` the diameter or the side of the plate
    in millimetres (100..400), `t` the thickness of the sheet (3..12), `first` and `last`
    the hours from and to (4..20, the first before the last), `roman` the hour numbers as
    Roman numerals and `fit` the room on the slots of the joint.

    The result is `{"panels", "parts", "cut", "engrave", "hours", "size", "note"}`:

    - "panels": the plate and the gnomon as boxgen panels, in their place in the dial -
      the plate in the xy-plane and the gnomon upright in the yz-plane with its tabs
      through the slots - for the 3D preview;
    - "parts": the same parts flat, laid out on the worksheet, with the name of every
      part, its contour, its holes and its engrave loops (the lines and the numbers of
      the plate, moved with it);
    - "cut": every cut loop of that layout, so a worksheet can put it on the cut layer;
    - "engrave": every engrave loop of that layout, for the engrave layer;
    - "hours": one entry per hour line, `{"hour", "angle"}`, the angle in degrees east
      of the noon line;
    - "size": the (width, depth) of the plate in millimetres;
    - "note": one line about how the dial is set.
    """
    latitude = float(latitude)
    longitude_offset = float(longitude_offset)
    size, t, fit = float(size), float(t), float(fit)
    first, last = int(first), int(last)
    roman = bool(roman)
    kind = str(shape or "round").strip().lower()
    if not (LAT_MIN <= abs(latitude) <= LAT_MAX) or latitude == 0.0:
        raise ValueError(tr("Between the tropics and near the poles a horizontal sundial "
                            "does not work well"))
    if not LON_MIN <= longitude_offset <= LON_MAX:
        raise ValueError(tr("The longitude correction is between {lo} and {hi} degrees.")
                         .format(lo=f"{LON_MIN:g}", hi=f"{LON_MAX:g}"))
    if kind not in SHAPES:
        raise ValueError(tr("A sundial plate is round or square."))
    if not SIZE_MIN <= size <= SIZE_MAX:
        raise ValueError(tr("A sundial plate is between {lo} and {hi} mm.")
                         .format(lo=f"{SIZE_MIN:g}", hi=f"{SIZE_MAX:g}"))
    if not T_MIN <= t <= T_MAX:
        raise ValueError(tr("The sheet is between {lo} and {hi} mm thick.")
                         .format(lo=f"{T_MIN:g}", hi=f"{T_MAX:g}"))
    if not HOUR_MIN <= first <= HOUR_MAX or not HOUR_MIN <= last <= HOUR_MAX:
        raise ValueError(tr("The hours run from {lo} to {hi} o'clock.")
                         .format(lo=HOUR_MIN, hi=HOUR_MAX))
    if first >= last:
        raise ValueError(tr("The first hour must come before the last hour."))

    radius = 0.5 * size
    r_end = radius - MARGIN                    # the edge of the band of the numbers
    base = min(BASE_F * size, _line_stop(size))   # the gnomon stops before the numbers
    height = base * math.tan(math.radians(abs(latitude)))
    num_h = NUM_F * size

    # -- the hour lines and the numbers
    lines, hours = _hour_lines(latitude, longitude_offset, kind, size, t, first, last)
    engrave = list(lines)
    lat_text = "{lat:.1f}° {side}".format(lat=abs(latitude), side="N" if latitude >= 0 else "S")
    # on the edge opposite the gnomon: the south edge above the equator, the north below
    # - in the band of the numbers, made smaller until it stays on the plate
    label, h = [], num_h
    for _k in range(20):
        c = np.array([0.0, -math.copysign(r_end - 0.5 * h, latitude)])
        label = [np.ascontiguousarray(np.asarray(loop, dtype=float) + c)
                 for loop in _text(lat_text, h)]
        if not label or _inside(_box(label), kind, size):
            break
        h *= 0.95
    engrave += label
    engrave += _numbers(hours, latitude, kind, size, t, roman, num_h, label)

    # -- the joint: two slots along the noon line for the two tabs of the gnomon, on
    #    the side the gnomon stands (the north end above the equator, the south end
    #    below it)
    hw = 0.5 * (t + fit)
    sgn = 1.0 if latitude >= 0.0 else -1.0
    slots = []
    for y0, y1 in ((0.0, TAB_L), (base - TAB_L, base)):
        a, b = sorted((sgn * y0, sgn * y1))
        slots.append(np.ascontiguousarray(
            np.array([[-hw, a - 0.5 * fit], [hw, a - 0.5 * fit],
                      [hw, b + 0.5 * fit], [-hw, b + 0.5 * fit]], dtype=float)))

    # -- the panels, in their place in the dial
    outline = _plate_outline(kind, size)
    plate = boxgen.HoledPanel(PANEL_LABELS["plate"], VPath(outline, True, filled=True),
                              boxgen._matrix(boxgen.X, boxgen.Y, boxgen.Z,
                                             (0.0, 0.0, 0.0)), t, {}, slots)
    contour = gnomon_contour(base, height, t)
    gnomon = boxgen.Panel(PANEL_LABELS["gnomon"], VPath(contour, True, filled=True),
                          _gnomon_matrix(latitude, t), t, {})
    panels = [plate, gnomon]

    # -- the flat parts, laid out on the worksheet
    flat = [(p.name, np.asarray(p.points, dtype=float),
             [np.asarray(h, dtype=float) for h in getattr(p, "holes", ())]) for p in panels]
    boxes = [(q.min(axis=0), q.max(axis=0)) for _name, q, _holes in flat]
    cut, parts = [], []
    for k, ((name, loop, holes), shift) in enumerate(
            zip(flat, egg_crate._arrange(boxes, CUT_GAP, per_row=CUT_ROW))):
        part = {"name": name,
                "loop": np.ascontiguousarray(loop + shift),
                "holes": [np.ascontiguousarray(q + shift) for q in holes],
                "engrave": ([np.ascontiguousarray(q + shift) for q in engrave]
                            if k == 0 else [])}
        parts.append(part)
        cut.append(part["loop"])
        cut += part["holes"]
    if latitude >= 0.0:
        note = tr("Set the dial level with the gnomon pointing at true north "
                  "(not magnetic north); it reads clock time in winter, add an hour "
                  "in summer")
    else:
        note = tr("Set the dial level with the gnomon pointing at true south "
                  "(not magnetic south); it reads clock time in winter, add an hour "
                  "in summer")
    engrave = [q for part in parts for q in part["engrave"]]     # as laid out, like "cut"
    return {"panels": panels, "parts": parts, "cut": cut, "engrave": engrave,
            "hours": hours, "size": (size, size), "note": note}