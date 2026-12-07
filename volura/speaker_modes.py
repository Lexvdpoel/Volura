"""The standing waves of the air inside a cabinet, and what a lining does to them.

A box of flat walls has notes of its own: between every pair of walls a wave fits whose half
wavelength is a whole number of times the distance between them, so a note of the box is a trio
`(nx, ny, nz)` over the inside width, depth and height.  The trios with one number are the axial
ones, and they are by far the loudest: two numbers make a tangential note and three an oblique
one, and those come weaker and further apart.  In a cabinet the first axial note sits between
100 and 400 Hz, right in the band a sub and a top have to play, so it is worth knowing where it
falls and what it does to the sound.

The note is one thing and whether it is heard another.  A cone that lies across a pressure node
of the note pushes on one half of the wave while it pulls on the other and excites nothing, and a
note whose port mouth lies across a node has that way out closed to it; what is heard is the
product of the source and the widest way out, and only up to where the low-pass or the crossover
has the signal by the throat.  The cone is both of those: the wave that stands inside the box
presses on the back of it and it moves along and radiates what it drove there.  That is the only
way out a sealed box has - which is why a sealed box is stuffed - and it is there next to the
mouth of a vented one, where the mouth is usually the softer of the two.

What a layer of felt or foam does is the third part, and it works where the air of the note moves
fastest, not where its pressure is greatest: for the first note over a span that is the middle of
that span, and a free-hanging layer there is worth more than the same material against the walls.
A layer against a wall works from the frequency whose quarter wavelength fits in it and not lower,
so the 25 mm of felt this program prescribes calms the midrange that rings between the walls and
leaves the lowest note of the box almost as it is.

The modes of a rectangular enclosure with rigid walls are in every acoustics book: Kuttruff,
"Room Acoustics", and Morse & Ingard, "Theoretical Acoustics".  How far down a porous layer
reaches, and where in a mode it works, is from Cox & D'Antonio, "Acoustic Absorbers and
Diffusers".  Nothing here knows Qt, so the cabinet, the dialogs and the tests ask the same
questions of the same numbers.
"""
import math

from .i18n import tr

#: the most notes one question answers: a cabinet this small has a handful of them in its band
MODE_LIMIT = 60
#: the highest mode number worth counting: above it the wavelength is a few centimetres, the
#: walls are not rigid any more and the trio is only noise
MODE_MAX_N = 40
#: a standing wave up to this multiple of the top of the band is still heard: an LR4 low-pass
#: takes only some 10 dB off just past its corner, and further up the filter has the note
MODE_LOWPASS = 1.25
#: mm, the lining of a vented box and of a top: thick enough to damp the midrange that rings
#: between the walls, thin enough to leave the air of the box alone
LINING_MM = 25.0
#: below this `heard` a note is not worth a warning or a line of advice
HEARD_MODE = 0.1
#: the three mode kinds, by the number of pairs of walls that take part
KINDS = ("axial", "tangential", "oblique")
#: the points a cone is sampled with: the middle, a ring at half the radius and one at the rim;
#: the spokes lie in pairs, so a cone that straddles a node cancels out exactly
CONE_RINGS = (0.5, 1.0)
CONE_SPOKES = 6


def axis_names() -> tuple:
    """The three axes of the inside, in the language of the program: the same words the summary
    of the cabinet uses for its dimensions."""
    return (tr("width"), tr("depth"), tr("height"))


def wall_pairs() -> tuple:
    """The walls a note rings between, per axis: lining those two walls is what damps it."""
    return (tr("the two side walls"), tr("the front and the back"),
            tr("the bottom and the top"))


def kind_name(mode: dict) -> str:
    """The kind of a note in the language of the program."""
    return {"axial": tr("axial"), "tangential": tr("tangential"),
            "oblique": tr("oblique")}.get(mode.get("kind", ""), "")


def trio(mode: dict) -> str:
    """The mode numbers of a note as they are written in a table: `1 0 0`."""
    return " ".join(str(int(k)) for k in mode["n"])


def kind_of(n) -> str:
    """The kind of the note of a trio: how many pairs of walls take part in it."""
    return KINDS[max(0, min(2, sum(1 for k in n if k) - 1))]


def fundamental(length_mm: float, c: float) -> float:
    """Hz, the first note between two walls `length_mm` apart: half a wavelength."""
    return c / (2.0 * max(1e-3, float(length_mm)) * 1e-3)


def _number(value) -> float:
    """A number of the design as a finite float, never below 0: what is not there, is empty, is
    not a number or is not finite counts as nothing, which sends the question back to the plain
    value of part 1."""
    try:
        v = float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0
    return v if math.isfinite(v) and v > 0.0 else 0.0


def _inside(inner) -> list:
    """The inside of the box as three numbers in millimetres; a box that does not say how wide
    or how deep it is has nothing to ring between there."""
    dims = [max(0.0, float(v)) for v in inner][:3]
    while len(dims) < 3:
        dims.append(0.0)
    return dims


def _steps(step: float, top: float) -> range:
    """The mode numbers along one axis that keep the note under `top` Hz, capped by
    `MODE_MAX_N` so that a question about a whole room stays a cheap one."""
    if step <= 0.0:
        return range(1)                       # no pair of walls: only the number 0 fits
    return range(min(MODE_MAX_N, int(top / step)) + 1)


def modes(inner, c: float, f_max: float, limit: int = MODE_LIMIT) -> list:
    """The standing waves of a rectangular inside, lowest first.

    `inner` is (width, depth, height) in millimetres, `c` the speed of sound in m/s and `f_max`
    the highest frequency worth asking for.  Every trio of whole numbers (nx, ny, nz) with at
    least one of them up makes one wave, with

        f = c / 2 * sqrt((nx / W)^2 + (ny / D)^2 + (nz / H)^2)

    in metres: the note over one pair of walls is half a wavelength and the diagonal ones come
    higher, exactly as the length of a pipe fixes its note.  Each answer says which trio it is,
    its kind, its frequency and, for an axial note, the axis it rings over.

    `limit` caps the answer and 0 asks for all of them; a wall that has collapsed to nothing
    cannot hold a wave, so a dimension of 0 mm simply drops that axis, and a question with no
    band above it has no answers.
    """
    dims = _inside(inner)
    top = float(f_max)
    if not math.isfinite(top) or top <= 0.0 or not math.isfinite(c) or float(c) <= 0.0:
        return []
    step = [c / (2.0 * d * 1e-3) if d > 0.0 else 0.0 for d in dims]
    names, top2 = axis_names(), top * top
    out = []
    for nx in _steps(step[0], top):
        e = (nx * step[0]) ** 2
        if e > top2:
            break
        for ny in _steps(step[1], math.sqrt(max(0.0, top2 - e))):
            e2 = e + (ny * step[1]) ** 2
            if e2 > top2:
                break
            rest = math.sqrt(max(0.0, top2 - e2))
            for nz in _steps(step[2], rest):
                f = math.sqrt(e2 + (nz * step[2]) ** 2)
                if f > top:
                    break
                n = (nx, ny, nz)
                if not any(n):
                    continue                          # all three at rest is no note at all
                kind = kind_of(n)
                out.append({"f": f, "n": n, "kind": kind,
                            "axis": (names[next(i for i, k in enumerate(n) if k)]
                                     if kind == "axial" else "")})
    out.sort(key=lambda m: (m["f"], m["n"]))
    n = int(limit)
    return out[:n] if n > 0 else out


def axial_fundamentals(inner, c: float) -> list:
    """The first note over every pair of walls, lowest first: the three axial notes that
    `speaker_box.box_modes` quotes, without the ones of a box that has no width or no depth."""
    dims, names, out = _inside(inner), axis_names(), []
    for i, d in enumerate(dims):
        if d > 0.0:
            n = tuple(1 if k == i else 0 for k in range(3))
            out.append({"f": fundamental(d, c), "n": n, "kind": "axial", "axis": names[i]})
    out.sort(key=lambda m: (m["f"], m["n"]))
    return out


def lowest(inner, c: float) -> dict:
    """The lowest standing wave of a box: half a wavelength over its longest inside dimension.

    It is always an axial note, and the one a cabinet rings loudest at; the same note the
    summary of the cabinet quotes, as `speaker_box.box_modes` gives it.
    """
    got = axial_fundamentals(inner, c)
    return got[0] if got else {"f": float("inf"), "n": (0, 0, 0), "kind": "", "axis": ""}


def shape(mode, point_mm, inner_mm) -> float:
    """The shape of a note at a point of the inside, from +1 to -1.

    The point and the box are millimetres, with the origin in the corner where the inside of the
    baffle, the left wall and the bottom meet, so the baffle plane lies at y = 0.  Against the
    walls the pressure of a note is at its greatest, so a corner is 1 and the middle of a span
    is 0 for the first note over it; between the walls the pressure follows a cosine.  A point
    outside the box is taken on the wall it belongs to.
    """
    n = mode["n"] if isinstance(mode, dict) else mode
    dims = _inside(inner_mm)
    out = 1.0
    for k, nv in enumerate(n):
        if not nv:
            continue
        d = dims[k] if k < len(dims) else 0.0
        if d <= 0.0:
            continue
        p = float(point_mm[k]) if k < len(point_mm) else 0.0
        out *= math.cos(math.pi * nv * min(max(p, 0.0), d) / d)
    return out


def sound_speed(design) -> float:
    """m/s, the speed of sound the design is calculated at; the plain value of part 1 when the
    design does not carry air of its own."""
    c = _number(getattr(design, "c", 0.0))
    if c > 0.0:
        return c
    from . import speaker_box as sb
    return sb.C_AIR


def band_top(design) -> float:
    """Hz, the top of the band this cabinet has to play: the low-pass of a sub or a bass, the
    crossover of a top, and the top of the band of part 1 when the design has neither."""
    from . import speaker_box as sb
    lp = _number(getattr(design, "lowpass_used", 0.0))
    fx = _number(getattr(design, "fx_used", 0.0))
    return max(lp, fx) or sb.BAND_TOP


def _cabinet_of(cab_or_design) -> dict:
    """The cabinet dict of the argument, which may be the cabinet itself or the design that
    asks for one; the cabinet of a top comes from part 4, the rest from part 1."""
    if isinstance(cab_or_design, dict):
        return cab_or_design
    from . import speaker_box as sb
    from . import speaker_top as st
    return st.cabinet(cab_or_design) if isinstance(cab_or_design, st.Design) \
        else sb.cabinet(cab_or_design)


def _layout_of(cab: dict) -> dict:
    """The baffle layout of this cabinet with the drivers and the mouths really placed on it;
    the layout the cabinet carries only knows what room they need."""
    from . import speaker_box as sb
    lay = cab.get("layout") or {}
    if not lay.get("drivers"):
        bw, _bd, bh = (float(v) for v in cab["inner"])
        lay = sb._baffle_layout(cab, bw, bh)
    return lay


def cone_radius(design) -> float:
    """mm, the radius of the cone of one driver, out of its effective area `Sd` in cm2: the
    piston that moves the air of the box, and not the frame around it."""
    sd = _number(getattr(getattr(design, "driver", design), "sd", 0.0))
    if sd <= 0.0:
        return 0.0
    return 10.0 * math.sqrt(sd / math.pi)


def cone_points(cab: dict) -> list:
    """The points of the inside the cones sweep: every driver of the baffle as a disc in the
    baffle plane, the middle of the cone and two rings over it.

    A cone that stands near a wall, or one bigger than the baffle it sits in, only moves the air
    of the box up to that wall, so its disc is made smaller until it fits on the baffle.
    """
    radius = cone_radius(cab["design"])
    bw, _bd, bh = (float(v) for v in cab["inner"])
    pts = []
    for place in _layout_of(cab).get("drivers") or []:
        cx, cz = float(place[0]), float(place[1])
        pts.append((cx, 0.0, cz))
        r = min(radius, cx, bw - cx, cz, bh - cz)
        if r <= 0.0:
            continue
        for frac in CONE_RINGS:
            for s in range(CONE_SPOKES):
                a = 2.0 * math.pi * s / CONE_SPOKES
                pts.append((cx + frac * r * math.cos(a), 0.0,
                            cz + frac * r * math.sin(a)))
    return pts


def mouth_points(cab: dict) -> list:
    """The points of the inside where the air of the box gets out.

    A round port is a row of tubes in the baffle, and their centres are where the air comes
    through; a slot lies along the bottom or along one side of the baffle and is taken at its
    middle and at both of its ends; a corner port has a triangle in every corner of the baffle
    and is taken at the middle of each of them.  The diaphragm of a passive radiator lets the
    air out too, in the middle of the panel it is mounted in.  A sealed box has none of these and
    is far from silent: the cone of its own driver is what the air of the box presses on, and
    `coupling` counts that as a way out as well.
    """
    from . import speaker_box as sb
    d = cab["design"]
    bw, bd, bh = (float(v) for v in cab["inner"])
    out = []
    if getattr(d, "box", "") == "vented" and cab.get("mouth_port") is not None:
        m = sb.port_mouth(d, cab["mouth_port"], cab["inner"])
        if m["kind"] == "round":
            out = [(float(p[0]), 0.0, float(p[1])) for p in _layout_of(cab).get("port") or []]
        else:
            narrow, run = float(m["narrow"]), float(m["run"])
            if m["kind"] == "slot":
                if m.get("side") == "side":
                    out = [(0.5 * narrow, 0.0, z)
                           for z in (0.5 * narrow, 0.5 * bh, bh - 0.5 * narrow)]
                else:
                    x0 = 0.5 * (bw - run)
                    out = [(x, 0.0, 0.5 * narrow) for x in (x0, 0.5 * bw, x0 + run)]
            elif m["kind"] == "corners":
                inset = float(m["width"]) / 3.0      # the middle of the corner triangle
                out = [(x, 0.0, z) for x in (inset, bw - inset) for z in (inset, bh - inset)]
    elif getattr(d, "box", "") == "passive" and getattr(d, "has_radiator", False):
        places = [(float(p[0]), 0.0, float(p[1])) for p in _layout_of(cab).get("radiator") or []]
        if places:
            out = places
        else:
            side = (sb.radiator_shape(d) or {}).get("side", "front")
            if side == "back":
                out = [(0.5 * bw, bd, 0.5 * bh)]
            elif side == "side":
                out = [(0.0, 0.5 * bd, 0.5 * bh)]
    return out


def _coupled(mode: dict, inner, points) -> float:
    """How much of a note a source of `points` drives: the shape of the note over the source,
    taken with its sign so that a source across a node cancels itself out, and 0 for a source
    that is not there at all."""
    if not points:
        return 0.0
    got = abs(sum(shape(mode, p, inner) for p in points) / len(points))
    return min(1.0, got)


def coupling(cab_or_design, mode: dict) -> dict:
    """How much of this note is heard: the cone that drives it, the ways it comes out, and the
    two of them together.

    Every number is 0..1.  A cone that lies on a pressure node of the note, or across one, scores
    0: it pushes on one half of the wave while it pulls on the other, and that is the whole point
    of looking at the shape and not only at the frequency.  The same holds for every way the note
    has out: the mouth of the port, the diaphragm of a passive radiator, and the cone itself.

    The cone is source and radiator at once.  The wave that stands inside the box presses on the
    back of it, the cone moves with it and radiates that movement out into the room - which is
    why a sealed box, which has no mouth at all, is full of these notes all the same and is
    stuffed for that reason.  So `out` is the strongest of the ways out, the mouth of a box that
    has one that couples and otherwise the cone, and `heard` is the source and that way out taken
    together; below `HEARD_MODE` the note is not worth a warning.
    """
    cab = _cabinet_of(cab_or_design)
    inner = _inside(cab["inner"])
    driver = _coupled(mode, inner, cone_points(cab))
    port = _coupled(mode, inner, mouth_points(cab))
    out = max(port, driver)
    return {"driver": driver, "port": port, "out": out, "heard": driver * out}


def velocity_peaks(mode, inner) -> list:
    """The millimetres where the air of this note moves the most, one list per axis.

    The pressure of a note over a span is a cosine and its particle velocity the sine of it, a
    quarter wavelength further on: where the pressure of a note is nil its air is moving hard, and
    porous material there is what costs the note its energy (Kuttruff, "Room Acoustics", ch. 3;
    Cox & D'Antonio, "Acoustic Absorbers and Diffusers").  So for the note `n` over a span `L` the
    air moves fastest at L / (2n), 3 L / (2n) and so on: the first note over a span of 600 mm is
    calmed best in its middle, at 300 mm from either wall, and the second one at 150 and at
    450 mm.  An axis that does not take part in the note, or a span that has collapsed to nothing,
    has no such place and gives an empty list.
    """
    n = mode["n"] if isinstance(mode, dict) else mode
    dims = _inside(inner)
    spots = []
    for k, nv in enumerate(n):
        d = dims[k] if k < len(dims) else 0.0
        if not int(nv) or d <= 0.0:
            spots.append([])
            continue
        spots.append([(2.0 * j + 1.0) * d / (2.0 * int(nv)) for j in range(int(nv))])
    return spots


def velocity_where(mode, inner) -> str:
    """Where the air of a note moves the most, as one phrase for a line of advice."""
    names, parts = axis_names(), []
    for k, spots in enumerate(velocity_peaks(mode, inner)):
        if not spots:
            continue
        if len(spots) == 1:
            parts.append(tr("the middle of the {axis} ({mm} mm from either wall)")
                         .format(axis=names[k], mm=round(spots[0])))
        else:
            parts.append(tr("{mm} from the wall over the {axis}")
                         .format(mm=" or ".join(f"{round(s)} mm" for s in spots),
                                 axis=names[k]))
    return ", ".join(parts)


def way_out(mode: dict) -> str:
    """How this note leaves the box: the mouth of the box when the box has one that couples, and
    the cone of its own driver otherwise."""
    port, out = float(mode.get("port", 0.0)), float(mode.get("out", mode.get("port", 0.0)))
    return tr("the mouth of the box") if port >= out else tr("the cone of the driver itself")


def lined_walls(mode: dict) -> str:
    """The walls to line against this note: the pair it rings over, and all of them when it rings
    over more than one pair."""
    pairs = wall_pairs()
    live = [pairs[k] for k, nv in enumerate(mode["n"]) if nv]
    return live[0] if len(live) == 1 else tr("the walls on all sides")


def heard_modes(design, limit: int = MODE_LIMIT) -> list:
    """The notes of this cabinet that are worth a line: every standing wave up to
    `MODE_LOWPASS` past the top of the band, and always the first note over each pair of walls,
    lowest first, each with its coupling and a flag telling whether it lies inside the band the
    cabinet really plays.

    This is what the result page of the dialog shows and what the tests work on; the band stops
    where the low-pass of a sub or the crossover of a top has the signal by the throat, and the
    little beyond it is where a filter has only begun to cut.  The three first axial notes are
    listed even when they stand above the band, because a sub whose notes all fall out of its own
    band has to know that too.
    """
    cab = _cabinet_of(design)
    c, edge = sound_speed(design), band_top(design)
    found = modes(cab["inner"], c, MODE_LOWPASS * edge, limit)
    have = {m["n"] for m in found}
    found += [m for m in axial_fundamentals(cab["inner"], c) if m["n"] not in have]
    found.sort(key=lambda m: (m["f"], m["n"]))
    out = []
    for mode in found:
        mode = dict(mode)
        mode.update(coupling(cab, mode))
        mode["in_band"] = bool(mode["f"] <= edge)
        out.append(mode)
    return out


def section(mode, inner_mm, plane, cells, cut_mm=None) -> dict:
    """The pressure of one note over a cut plane of the box, as a grid the map can draw.

    `plane` is "front" or "side": the front section is the width over the height on the plane of
    the baffle (y = 0), seen from the front; the side section is the depth over the height through
    the centre of the cone, with the baffle on the left.  `cells` are the cells along each axis -
    a pair, or one number for both - and every cell is taken at its own middle, so `p` equals
    `shape` at those middles and not at the walls.  `cut_mm` is the x of the cut for the side
    section, the centre of the cone, and the middle of the width when nothing is given.  The
    answer is the two axes in millimetres (`u` and `v`), the pressure of the note over every cell
    (`p`), and where the pressure is nil along each axis (`nodes`): a node is where a cone or a
    mouth hears nothing of this note, and an axis that does not take part in the note has none.
    """
    n = mode["n"] if isinstance(mode, dict) else mode
    dims = _inside(inner_mm if isinstance(inner_mm, (list, tuple)) else ())
    side = str(plane) == "side"
    axes = (1, 2) if side else (0, 2)
    try:
        if isinstance(cells, (list, tuple)):
            nu = max(1, int(cells[0]))
            nv = max(1, int(cells[1]))
        else:
            nu = nv = max(1, int(cells))
    except (TypeError, ValueError, IndexError):
        nu = nv = 8                            # no cells given: a plain grid of eight
    if cut_mm is None:
        cut = 0.5 * dims[0]
    else:
        try:
            cut = float(cut_mm)
        except (TypeError, ValueError):
            cut = 0.5 * dims[0]                # a cut that is not a number is no cut
    span = [dims[i] for i in axes]
    u = [(j + 0.5) * span[0] / nu for j in range(nu)]
    v = [(j + 0.5) * span[1] / nv for j in range(nv)]
    p = []
    for i in range(nv):
        row = []
        for j in range(nu):
            point = (cut, u[j], v[i]) if side else (u[j], 0.0, v[i])
            row.append(shape(mode, point, inner_mm))
        p.append(row)
    nodes = {}
    for name, axis in (("u", axes[0]), ("v", axes[1])):
        k = int(n[axis]) if axis < len(n) else 0
        d = dims[axis] if axis < len(dims) else 0.0
        nodes[name] = ([(2 * j + 1) * d / (2 * k) for j in range(k)]
                     if k and d > 0.0 else [])
    return {"u": u, "v": v, "p": p, "nodes": nodes}


def quarter_wave_hz(thickness_mm: float, c: float) -> float:
    """Hz, the lowest note a porous layer of `thickness_mm` calms: the one whose quarter
    wavelength fits in it (Cox & D'Antonio)."""
    t = max(1e-3, float(thickness_mm)) * 1e-3
    return float(c) / (4.0 * t)


def _out_of(mode: dict) -> float:
    """The way out of a row of `heard_modes`: `out` when it is there, and the mouth of the box
    for a row that came from before the cone counted as a way out too."""
    return max(_number(mode.get("out")), _number(mode.get("port")))


def fill_advice(cab: dict) -> str:
    """The loose fill of a box that is filled instead of lined, as a line of advice; nothing when
    the box is lined, or does not know how much air it holds."""
    if not isinstance(cab.get("air"), dict):
        return ""
    from . import speaker_box as sb
    damp = sb.damping(cab["design"], cab)
    if damp["kind"] != "fill":
        return ""
    return tr("A box without a mouth lets its notes out through the cone of its own driver, so "
              "the advice above holds for it just as much: {fill}").format(fill=damp["text"])


def damping_advice(cab, found: list) -> list:
    """Lines of advice on the notes of this cabinet, for the result page.

    `cab` is the cabinet and `found` the rows of `heard_modes`.  Of the notes that are heard and
    inside the band the box plays, the one that is heard the most says which pair of walls to take
    aim at first and where a layer does most: a porous layer costs a note energy where its air
    moves fastest, and for the first note over a span that is the middle of that span and not the
    wall, so a free-hanging layer there beats the same material glued against the walls.  A note
    that the cone drives but that stands above that band is already done by the filter, and a note
    that is neither driven nor let out costs nothing but the damping of the summary.  A layer
    against a wall works from the frequency whose quarter wavelength fits in its thickness and not
    lower, so 25 mm of felt reaches the notes of a few thousand hertz while a note of 300 Hz asks
    for a quarter of a metre of it: against the lowest note of a box the sure cure is a box whose
    note falls out of the band, or a filter that cuts it.  A sealed box is not exempt, whatever it
    has instead of a mouth: its notes leave through the cone of its own driver, and there the
    loose fill of the summary is what does most of the work.
    """
    cab = _cabinet_of(cab)
    d = cab["design"]
    c, inner = sound_speed(d), _inside(cab["inner"])
    coupled = [m for m in found if float(m.get("heard", 0.0)) >= HEARD_MODE]
    in_band = [m for m in coupled if bool(m.get("in_band", True))]
    if in_band:
        worst = max(in_band, key=lambda m: (float(m["heard"]), -float(m["f"])))
        out = [tr("The note {n} at {f} Hz is the one that comes out the most: the cone drives it "
                  "for {d} and {way} lets {p} of it out, so damp {where} first.").format(
                      n=trio(worst), f=round(worst["f"]), d=f"{worst['driver']:.2f}",
                      way=way_out(worst), p=f"{_out_of(worst):.2f}",
                      where=lined_walls(worst))]
        spots = velocity_where(worst, inner)
        if spots:
            out.append(tr("The air of the note {n} of {f} Hz moves fastest at {where}: a free-"
                          "hanging layer of felt or foam there does more than the same material "
                          "against the walls, and those walls only work from {hz} Hz.").format(
                              n=trio(worst), f=round(worst["f"]), where=spots,
                              hz=round(quarter_wave_hz(LINING_MM, c))))
    elif coupled:
        low = min(coupled, key=lambda m: float(m["f"]))
        out = [tr("The cone drives the note {n} of this box for {d} and {way} lets {p} of it out, "
                  "but {f} Hz stands above the {top} Hz this box plays: the filter already has "
                  "it, so the damping of the summary is enough.").format(
                      n=trio(low), f=round(low["f"]), top=round(band_top(d)),
                      d=f"{low['driver']:.2f}", way=way_out(low), p=f"{_out_of(low):.2f}")]
    else:
        out = [tr("the cone and the mouth of this box lie where the notes of its air have their "
                  "nodes: it drives none of them and lets none of them out, so the damping of the "
                  "summary is enough as it is")]
    if in_band:
        worst = max(in_band, key=lambda m: (float(m["heard"]), -float(m["f"])))
        reach = quarter_wave_hz(LINING_MM, c)
        need = c / (4.0 * max(1.0, worst["f"])) * 1e3
        out.append(tr("{mm} mm of felt or foam only reaches the notes of {f} Hz and up, where a "
                      "quarter of the wavelength fits in it; for the note of {low} Hz that quarter "
                      "is {need} mm of material: what works better is a box whose note falls out of "
                      "the band, or a filter that cuts it.").format(
                          mm=round(LINING_MM), f=round(reach), low=round(worst["f"]),
                          need=round(need)))
    fill = fill_advice(cab)
    if fill:
        out.append(fill)
    return out
