"""The crossover of a two-way top as a wiring diagram, a netlist and a shop list.

``speaker_top`` designs the network as two ladders of `(position, kind, value)` and solves them
with ABCD matrices, which is the shortest road from a crossover frequency to a transfer. The
half that is missing is the one in front of the user when the parts arrive: which coil hangs
where, which wire is which, and what still has to be bought. This module tells that half and
does not touch the arithmetic of ``speaker_top``: every value comes from `speaker_top.parts`, so
the diagram on the sheet is the same network as the curve in the dialog.

* `netlist(design)` puts every part of `speaker_top.parts` between the two nodes it really hangs
  between, with a number of its own, so the whole crossover is a list that can be checked with a
  meter part by part.
* `schematic(design)` draws that netlist as the classic left-to-right ladder on a
  `vector2d.Drawing`: the amplifier at the left, the woofer branch above the horn driver branch,
  series parts on the line and parallel parts hanging from it, every part with its number and
  its value. It is meant to be engraved and to go against the inside of the lid.
* `bom(design)` is the shop list: one row per part with the value of the shop, its power rating
  and the words that say where it goes.

The netlist
    A list of dicts, one per real component and one per driver. `ref` is the number on the
    drawing - L1, C1, R1 and so on, with W1 for the woofer and CD1 for the horn driver; `kind`
    is "L", "C", "R", "woofer" or "horn"; `value` stands in the unit of `unit` (henry, farad and
    ohm, the units ``speaker_top`` works in) and is always the value that can be bought, the
    "_real" one of `speaker_top.parts` in 0.01 mH steps and the E12 series; `a` and `b` are the
    nodes it hangs between; `branch` is "lp" for the woofer and "hp" for the horn driver; `pos`
    is the position of ``speaker_top``, "s" on the line and "p" hanging from the line, and empty
    for a driver; `role` says what the part is good for ("filter", "bsc_l" and "bsc_r" for
    the coil and the resistor of the baffle step network, "pad_s" and "pad_p" for the two of the
    L-pad, "zobel_r" and "zobel_c" for the series pair across the woofer, "driver"); `rating` is
    the W a resistor is bought for, 0 for a part that burns nothing; `le` is the mH of a voice
    coil, on the two drivers only.

The nodes
    They are named, not numbered: "in+" and "in-" are the terminals of the amplifier, "w+" the
    wire that feeds the woofer and "t+" that of the horn driver, and the wires between the parts
    are "n1", "n2" and on. Both branches hang on the same two wires of the amplifier, so their
    return is *one* node, "in-": "w-" and "t-" would be three names for one piece of wire, and a
    netlist that cannot be solved is not worth drawing. Everything that hangs from a line ends on
    "in-", which is the same thing ``speaker_top.ladder`` does with it; only the two parts of a
    Zobel hang on each other, the resistor on the wire that feeds the woofer and the capacitor on
    the resistor.

    A baffle step arm is one entry in `speaker_top.parts` and two in the netlist - a coil and a
    resistor that share both ends, which is what lies in the box - and the Zobel and the L-pad
    are named by their `role` instead of by a position of their own, because the parts are
    ordinary coils and resistors that happen to work together.
"""
from __future__ import annotations

import math

import numpy as np

from . import speaker_top as st
from .i18n import tr
from .vector2d import DEFAULT_BY_NAME, Drawing, default_layer_names

#: the nodes the user touches: the two wires of the amplifier and the two wires of the drivers
IN_P, IN_M = "in+", "in-"
W_P, T_P = "w+", "t+"

#: the two kinds that are drivers and not parts
DRIVERS = ("woofer", "horn")

#: per kind: the prefix of its number, the unit `value` stands in and the word for the shop list
PREFIX = {"L": "L", "C": "C", "R": "R", "woofer": "W", "horn": "CD"}
UNIT = {"L": "H", "C": "F", "R": "ohm", "woofer": "ohm", "horn": "ohm"}
WHAT = {"L": tr("Coil"), "C": tr("Capacitor"), "R": tr("Resistor"),
        "woofer": tr("Woofer"), "horn": tr("Horn driver")}

# the drawing, in mm: one branch is a `BAND` tall, every series part takes a `SLOT` of the line
BAND = 38.0            # the line of a branch and the return it hangs to
SLOT = 30.0            # nominal room for one series part, its number and the wire round it
LEAD = 4.0             # the wire between a node and the symbol that stands on it
SYM = 9.0              # the length of a resistor or a coil along the wire
CGAP = 4.0             # between two symbols that hang in one chain
GAP = 14.0             # between the branches, where the amplifier stands
COL = 30.0             # room for one chain hanging from a node of the line
ARM = 8.0              # how far the resistor of a baffle step arm stands beside the line
SYMA = 3.0             # the widest symbol half-height beside its own wire
LIFT = 2.0             # between a symbol and the label beside it
LET_H = 2.6            # the cap height of the numbers on the sheet
LGAP = 1.0             # between the lines of one label
DRIVE = 30.0           # between the last node of a branch and its driver
AMPW = 30.0            # the width of the box of the amplifier
DOT = 0.7              # the radius of a dot where three wires really do meet

#: letters need Qt and a font, which this module does not have of its own; what it draws is kept
_GLYPHS: dict = {}


# --------------------------------------------------------------------------
#  the netlist
# --------------------------------------------------------------------------

def netlist(design: st.Design) -> list:
    """Both branches of the crossover as the parts they are and the nodes they share.

    The order is the order of the signal: the low pass from "in+" to "w+", the Zobel across the
    woofer, the woofer itself, then the high pass with its pad from "in+" to "t+" and the horn
    driver. Every part gets a number of its own, counting each kind on its own, and the values
    are those of the "_real" lists of `speaker_top.parts`: what is bought, not what the ideal
    ladder wanted.

    The two drivers are in the list as well, because a netlist without a load is not a circuit.
    Their `value` is the resistance the branch is designed on - `re_amp` of the box for the
    low pass, `re` of the horn driver for the high pass - and `le` the mH of their voice coil;
    the real load of the woofer is the impedance of the box, which `speaker_box.impedance`
    gives at every frequency, and it is with that impedance that `speaker_top.network` solves
    the same two branches.
    """
    d = st.clamp(design)
    p = st.parts(d)
    pad, zo = p["pad"], p["zobel"]
    # the wattage the two resistors of the pad are bought for: with the losses of the ladder on,
    # that is what the crossover burns in them and not the worst case of the pad alone
    series_w, parallel_w = st.pad_watts(d) if pad["db"] > 0.001 else (0.0, 0.0)
    nodes = {0: IN_P, 1: IN_M}            # the amplifier is there before anything is wired
    free = [2]
    counted: dict = {}
    out: list = []

    def wire() -> int:
        """a new node between two parts, named after the wire it is; the wire that feeds a
        driver gets a name of its own when the ladder reaches its end"""
        n = free[0]
        free[0] = n + 1
        nodes[n] = f"n{n - 1}"
        return n

    def add(kind, value, a, b, role, branch, pos, rating=0.0, le=None):
        n = counted.get(kind, 0) + 1
        counted[kind] = n
        part = {"ref": PREFIX[kind] + str(n), "kind": kind, "value": float(value),
                "unit": UNIT[kind], "a": nodes[a], "b": nodes[b], "branch": branch,
                "pos": pos, "role": role, "rating": float(rating)}
        if le is not None:
            part["le"] = float(le)
        out.append(part)
        return part

    def ladder(elems, branch, start, hot, pad_at=-1):
        """one ladder, read from the amplifier to the driver; the node of the last series part
        is the hot wire of that driver, and the part at `pad_at` is the resistor of the pad"""
        last = max((i for i, e in enumerate(elems) if e[0] == "s"), default=-1)
        top = start
        for i, (pos, kind, value) in enumerate(elems):
            if pos != "s":
                add(kind, value, top, 1, "filter", branch, "p")
                continue
            down = wire()
            if i == last:
                nodes[down] = hot
            if kind == "LR":
                l, r = value
                add("L", l, top, down, "bsc_l", branch, "s")
                add("R", r, top, down, "bsc_r", branch, "s")
            else:
                role = "pad_s" if i == pad_at else "filter"
                watts = series_w if i == pad_at else 0.0
                add(kind, value, top, down, role, branch, "s",
                    st.rating(watts) if watts > 0.0 else 0.0)
            top = down
        return top

    w = ladder(p["lp_real"], "lp", 0, W_P)
    if zo["uf"] > 0:
        # a resistor and a capacitor in series, and that pair across the woofer: the pair that
        # makes the voice coil of the woofer disappear for the low pass
        mid = wire()
        add("R", zo["ohm"], w, mid, "zobel_r", "lp", "p")
        add("C", zo["uf"] * 1e-6, mid, 1, "zobel_c", "lp", "p")
    add("woofer", p["woofer_ohm"], w, 1, "driver", "lp", "", le=1e3 * d.driver.le)["reverse"] = False

    hp = p["hp_real"]
    pad_at = len(hp) - 1 if pad["db"] > 0 and hp and hp[-1][0] == "s" else -1
    t = ladder(hp, "hp", 0, T_P, pad_at)
    if pad["db"] > 0:
        # the resistor the pad puts across the horn driver: with the one in series it takes the
        # dB off, and it is the load of the high pass, exactly as in `speaker_top.network`
        add("R", pad["parallel_real"], t, 1, "pad_p", "hp", "p",
            st.rating(parallel_w) if parallel_w > 0.0 else 0.0)
    # an LR2 plays its horn branch in reverse (`speaker_top.ORDERS`): the + of the horn driver
    # goes to the return and its - to the line, or the two branches cancel at the crossover
    add("horn", p["cd_ohm"], t, 1, "driver", "hp", "", le=1e3 * d.cd.le)["reverse"] = (
        d.order == "LR2")
    return out


def where(part: dict) -> str:
    """How one part is wired, in the words of the shop list."""
    role, lp = part["role"], part["branch"] == "lp"
    if role == "bsc_l":
        return tr("in series with the woofer")
    if role == "bsc_r":
        return tr("across the coil of the baffle step network")
    if role == "pad_s":
        return tr("in series with the horn driver (L-pad)")
    if role == "pad_p":
        return tr("across the horn driver (L-pad)")
    if role == "zobel_r":
        return tr("in series with the Zobel capacitor, across the woofer")
    if role == "zobel_c":
        return tr("in series with the Zobel resistor, across the woofer")
    if role == "driver":
        return tr("between the two wires of its branch")
    return (tr("in series with the woofer") if lp else tr("in series with the horn driver")
            ) if part["pos"] == "s" else (tr("from the woofer line to the return") if lp
                                          else tr("from the horn driver line to the return"))


def lines(part: dict) -> list:
    """The text one part carries on the drawing, as the lines it stands in."""
    if part["kind"] in DRIVERS:
        got = [part["ref"], WHAT[part["kind"]]]
        if part.get("reverse"):
            got.append(tr("reversed: + to the return"))
        return got
    got = [f"{part['ref']} {st.fmt(part['kind'], part['value'])}"]
    if part["rating"] > 0.0:
        got.append(f"{part['rating']:g} W")
    return got


def label(part: dict) -> str:
    """The text one part carries on the drawing: its number, its value and its rating."""
    return " ".join(lines(part))


def bom(design: st.Design) -> list:
    """The crossover as a shop list: what to order, and where every part goes.

    One row per part the user has to buy; the two drivers are not on it, because they are chosen
    in the driver list and not by this dialog. `value` is written as it is ordered and `rating`
    is the W a resistor is bought for - 0 when nothing burns enough to ask for one, which is
    also what `speaker_top.elements` says. `watts` is what the part burns at the power of the
    design, with the margin of `speaker_top.POWER_MARGIN` that `speaker_top.pad_of` already
    carries; for the two resistors of the pad it is `speaker_top.pad_watts`, which is that worst
    case with the ideal parts and what the ladder really burns with the losses of the shop on.
    With the lossy parts of `speaker_top` on, a coil also knows the wire it is wound in
    (`wire`) and a capacitor the voltage it has to hold (`v_rating`), which is what a capacitor
    is bought for; both stay 0 when the parts are the ideal ones.
    """
    d = st.clamp(design)
    power = st.part_power(d)
    # the W the two resistors of the pad are bought for; what `part_power` just gave is exactly
    # what `pad_watts` needs when the losses of the ladder are on, so nothing is solved twice
    series_w, parallel_w = st.pad_watts(d, power)
    caps = {b: [r for r in power.get(b, []) if r["kind"] == "C"] for b in ("lp", "hp")}
    used = {"lp": 0, "hp": 0}
    rows = []
    for part in netlist(d):
        if part["kind"] in DRIVERS:
            continue
        role = part["role"]
        watts = series_w if role == "pad_s" else (parallel_w if role == "pad_p" else 0.0)
        wire = peak = 0.0
        if d.lossy and part["kind"] == "L":
            wire = d.wire
        elif d.lossy and part["kind"] == "C":
            if role == "zobel_c":
                peak = power.get("zobel_c", {}).get("peak", 0.0)
            elif role == "filter" and used[part["branch"]] < len(caps[part["branch"]]):
                peak = caps[part["branch"]][used[part["branch"]]]["peak"]
                used[part["branch"]] += 1
        rows.append({"ref": part["ref"], "what": WHAT[part["kind"]],
                     "kind": part["kind"], "value": st.fmt(part["kind"], part["value"]),
                     "rating": part["rating"], "watts": watts, "where": where(part),
                     "wire": float(wire), "v_rating": st.v_rating(peak) if peak else 0.0})
    return rows


# --------------------------------------------------------------------------
#  the symbols
# --------------------------------------------------------------------------

def _resistor(L: float, amp: float = 1.8, peaks: int = 4) -> list:
    """the zigzag of a resistor, from x = 0 to x = L, with a stub of wire at both ends"""
    a, b = 0.18 * L, 0.82 * L
    pts = [(0.0, 0.0), (a, 0.0)]
    for i in range(1, 2 * peaks):
        pts.append((a + (b - a) * i / (2.0 * peaks), amp if i % 2 else -amp))
    pts += [(b, 0.0), (L, 0.0)]
    return [np.array(pts, dtype=float)]


def _coil(L: float, bumps: int = 4) -> list:
    """the bumps of a coil along the wire, from x = 0 to x = L"""
    r = L / (2.0 * bumps)
    t = np.linspace(0.0, math.pi, 9)
    return [np.column_stack([r * (2 * k + 1) + r * np.cos(t), r * np.sin(t)])
            for k in range(bumps)]


def _capacitor(L: float, plate: float = 2.6) -> list:
    """the two plates of a capacitor in the middle of the wire, from x = 0 to x = L"""
    a, b = 0.5 * L - 0.8, 0.5 * L + 0.8
    return [np.array([(0.0, 0.0), (a, 0.0)], dtype=float),
            np.array([(a, -plate), (a, plate)], dtype=float),
            np.array([(b, 0.0), (L, 0.0)], dtype=float)]


SYMBOLS = {"L": _coil, "C": _capacitor, "R": _resistor}


def _circle(x: float, y: float, r: float, count: int = 14) -> np.ndarray:
    t = np.linspace(0.0, 2.0 * math.pi, count)
    return np.column_stack([x + r * np.cos(t), y + r * np.sin(t)])


def _turn(points: list, x: float, y: float, angle: float = 0.0) -> np.ndarray:
    """a polyline turned by `angle` and moved so that its x = 0 stands at (`x`, `y`)"""
    c, s = math.cos(angle), math.sin(angle)
    lin = np.array([[c, -s], [s, c]], dtype=float)
    return np.ascontiguousarray(np.asarray(points, dtype=float) @ lin.T + np.array([x, y]))


def _glyphs(text, height: float = LET_H) -> list:
    """the outlines of `text`, centred on the origin, or nothing when there is nothing to draw

    Letters need a Qt application and a font, and the core of this module is not one: a diagram
    without its numbers is still a correct diagram, so the caller simply gets no paths here.
    """
    key = (str(text), round(float(height), 3))
    if key in _GLYPHS:
        return _GLYPHS[key]
    loops: list = []
    try:
        from PySide6.QtGui import QGuiApplication
        if QGuiApplication.instance() is not None:
            from . import fonts
            loops = [np.asarray(L, dtype=float) for L in fonts.text_loops(text, height=height)]
    except Exception:
        loops = []
    if not loops:
        return loops                 # nothing is cached, so the call works once Qt is there
    allp = np.concatenate(loops)
    mid = 0.5 * (allp.min(axis=0) + allp.max(axis=0))
    _GLYPHS[key] = [np.ascontiguousarray(L - mid) for L in loops]
    return _GLYPHS[key]


def _text(dr: Drawing, text, at, layer, maxw: float = 0.0, align: str = "c",
          ref: str = "", mark: int = 0) -> list:
    """the letters of `text` on `dr`, centred (or starting) at `at`, scaled down to fit `maxw`"""
    loops = _glyphs(text)
    if not loops:
        return []
    allp = np.concatenate(loops)
    wide = float(allp[:, 0].max() - allp[:, 0].min())
    scale = maxw / wide if maxw > 0.0 and wide > maxw else 1.0
    shift = 0.5 * scale * wide if align == "l" else 0.0
    meta = {"ref": ref, "text": str(text), "label": int(mark)} if ref else {}
    got = []
    for L in loops:
        got.append(dr.add_path(np.ascontiguousarray(L * scale + np.array([at[0] + shift, at[1]])),
                               closed=True, layer=layer, filled=True, meta=meta))
    return got


# --------------------------------------------------------------------------
#  the drawing
# --------------------------------------------------------------------------

def _chains(hanging: dict, node: str, wired: set) -> list:
    """the strings of parts that hang from one node of the line, each in the order it is wired

    A string can be more than one part: the Zobel is a resistor and a capacitor in series, and
    that pair hangs across the woofer as one string from the line to the return. A node of the
    line itself (`wired`) is never walked into, because what hangs from such a node hangs from it
    on its own - and the wire under a string is always the return, never the wire between two of
    its parts.
    """
    out = []
    for part in hanging.get(node, []):
        chain, done = [part], {part["ref"]}
        while chain[-1]["b"] in hanging and chain[-1]["b"] not in wired:
            more = [q for q in hanging[chain[-1]["b"]] if q["ref"] not in done]
            if not more:
                break
            chain.append(more[0])
            done.add(more[0]["ref"])
        out.append(chain)
    return out


def _part(dr: Drawing, part: dict, x: float, y: float, angle: float, length: float,
          layer: str) -> None:
    """one component symbol, standing on the wire that starts at (`x`, `y`) and runs by `angle`

    Every symbol is built along its own axis from 0 to `length`, so the two points of a symbol
    that lie furthest apart are its terminals: the places where the wires of its two nodes have
    to arrive. That is what makes a sheet checkable against the netlist.
    """
    for poly in SYMBOLS[part["kind"]](length):
        dr.add_path(_turn(poly, x, y, angle), closed=False, layer=layer,
                    meta={"symbol": part["ref"]})


def _wire(dr: Drawing, pts, net: str, layer: str) -> None:
    """one piece of wire, and the node of the netlist it is

    A wire on the sheet says which node it is, exactly as in the netlist. The wires of one node
    have to touch each other and nothing else, which is the difference between a diagram and a
    tangle of lines.
    """
    dr.add_path(pts, closed=False, layer=layer, meta={"net": net})


def _dot(dr: Drawing, x: float, y: float, layer: str) -> None:
    """the dot that says three wires really do meet here"""
    dr.add_path(_circle(x, y, DOT), closed=True, layer=layer, filled=True)


def _height(n: int) -> float:
    """the height of a label of `n` lines"""
    return n * LET_H + max(0, n - 1) * LGAP


def _draw_label(dr: Drawing, lab, at, layer, maxw: float = 0.0, align: str = "c",
                ref: str = "", mark: int = 0) -> list:
    """the lines of a label around `at`, stacked with their own `LGAP`"""
    got = []
    y = float(at[1]) + 0.5 * _height(len(lab)) - 0.5 * LET_H
    for line in lab:
        got += _text(dr, str(line), (float(at[0]), y), layer, maxw, align, ref, mark)
        mark += 1
        y -= LET_H + LGAP
    return got


def _arm(dr: Drawing, part: dict, xa: float, xb: float, y: float, side: float, layer: str) -> list:
    """the resistor across the coil of a baffle step arm, lying beside the line it hangs on

    The two parts of the arm share both ends, so one of them stands on the line and the other one
    lies alongside it, joined to those same two nodes. It goes to the far side of the line from
    the parts that hang, where there is room and where it cannot fall into their columns.
    """
    y_arm = y + side * (LEAD + SYMA + ARM)
    _wire(dr, [[xa, y], [xa, y_arm], [xa + LEAD, y_arm]], part["a"], layer)
    _part(dr, part, xa + LEAD, y_arm, 0.0, SYM, layer)
    _wire(dr, [[xa + LEAD + SYM, y_arm], [xb, y_arm], [xb, y]], part["b"], layer)
    _dot(dr, xa, y, layer)
    _dot(dr, xb, y, layer)
    lab = lines(part)
    maxw = max(8.0, (xb - xa) - 2.0 * (SYMA + LIFT))
    return [(lab, 0.5 * (xa + xb), y_arm + side * (0.5 * SYMA + LIFT + 0.5 * _height(len(lab))),
             maxw, "c", part["ref"])]


def _hang(dr: Drawing, chain: list, x: float, ybus: float, y: float, side: float, net: str,
          layer: str) -> list:
    """one string of parts hanging from the bus at `x`, `ybus`, down (or up) to the return

    The bus was already drawn by `_branch`; this helper only puts the symbols, the wires between
    them and the last wire to the return on it. The label stands to the right of the column, far
    enough from the symbol to be read without crossing it.
    """
    n = len(chain)
    free = BAND - 2.0 * LEAD
    sym = min(SYM, (free - CGAP * (n - 1)) / n) if n > 1 else min(SYM, free)
    sym = max(3.0, sym)
    top = ybus
    labels = []
    for i, part in enumerate(chain):
        a = top + side * i * (sym + CGAP)
        if i:
            _wire(dr, [[x, a - side * CGAP], [x, a]], chain[i - 1]["b"], layer)
        _part(dr, part, x, a, side * 0.5 * math.pi, sym, layer)
        lab = lines(part)
        labels.append((lab, x + SYMA + LIFT, a + 0.5 * sym * side,
                       max(8.0, COL - 2.0 * (SYMA + LIFT)), "l", part["ref"]))
    low = top + side * ((n - 1) * (sym + CGAP) + sym)
    _wire(dr, [[x, low], [x, y + side * BAND]], chain[-1]["b"], layer)
    _dot(dr, x, y + side * BAND, layer)
    return labels


def _driver(dr: Drawing, part: dict, x: float, y: float, y_ret: float, layer: str) -> list:
    """the cone of a driver between the two wires of its branch"""
    w = 0.34 * BAND
    dr.add_path([[x, y_ret], [x, y], [x + w, y + 0.22 * (y_ret - y)],
                 [x + w, y + 0.78 * (y_ret - y)]], closed=True, layer=layer,
                meta={"symbol": part["ref"]})
    _dot(dr, x, y_ret, layer)
    lab = lines(part)
    return [(lab, x + w + LIFT, 0.5 * (y + y_ret), 24.0, "l", part["ref"])]


def _row(dr: Drawing, line: list, names: list, x_from: float, pos: list, room: list, end: float,
         y: float, side: float, counts: list, layer: str) -> list:
    """the parts that stand on the line of a branch, the wire they stand on and their labels"""
    labels = []
    for i, part in enumerate(line):
        _part(dr, part, pos[i] + LEAD, y, 0.0, SYM, layer)
        lab = lines(part)
        labels.append((lab, pos[i] + 0.5 * room[i], y + side * (0.5 * SYMA + LIFT +
                       0.5 * _height(len(lab))), max(8.0, room[i] - 2.0 * (SYMA + LIFT)), "c",
                       part["ref"]))
    for j in range(len(names)):
        left = x_from if j == 0 else pos[j - 1] + LEAD + SYM
        right = pos[j] + LEAD if j < len(line) else end
        pts = [[left, y], [pos[j], y]]
        if right != pos[j]:
            pts.append([right, y])
        _wire(dr, pts, names[j], layer)
        if counts[j]:
            _dot(dr, pos[j], y, layer)
    return labels


def _branch(dr: Drawing, parts: list, x_from: float, x0: float, y: float, up: bool,
            layer: str) -> tuple:
    """one branch of the crossover, from left to right, on the line `y`

    `up` says whether the branch hangs above its line - the horn driver, whose return is the wire
    above it - or below it, as the woofer does. The parts that hang from one node of the line
    stand side by side, one column of `COL` each, and the line takes the room they need; the
    resistor across the coil of a baffle step arm lies on the other side of the line, and the
    driver closes the branch at the right end. Returns its labels, the x where its wire ends and
    the x places where it meets the common return.
    """
    side = 1.0 if up else -1.0
    out = -side
    line, hanging, arms, driver = [], {}, [], None
    for part in parts:
        if part["role"] == "driver":
            driver = part
        elif part["role"] == "bsc_r":
            arms.append(part)
        elif part["pos"] == "s":
            line.append(part)
        else:
            hanging.setdefault(part["a"], []).append(part)

    if line:
        names = [part["a"] for part in line]
        names.append(line[-1]["b"])
    else:
        names = [driver["a"] if driver is not None else IN_P]
    wired = set(names)
    hung = [_chains(hanging, name, wired) for name in names]
    counts = [len(chains) for chains in hung]

    room = []
    for i in range(len(line)):
        left = max(LEAD + SYM + LEAD, counts[i] * COL)
        right = max(0, counts[i + 1] - 1) * COL if i + 1 < len(line) else 0.0
        room.append(max(SLOT, left + right))
    pos = [x0]
    for wide in room:
        pos.append(pos[-1] + wide)
    end = pos[-1] + DRIVE + max(0, counts[-1] - 1) * COL if names else x0 + DRIVE
    feeds = []

    labels = _row(dr, line, names, x_from, pos, room or [DRIVE], end, y, out, counts, layer)
    for j, name in enumerate(names):
        if not hung[j]:
            continue
        ybus = y + side * (LEAD - 2.0)
        last = pos[j] + (counts[j] - 1) * COL
        _wire(dr, [[pos[j], y], [pos[j], ybus]], name, layer)
        if last != pos[j]:
            _wire(dr, [[pos[j], ybus], [last, ybus]], name, layer)
        for c, chain in enumerate(hung[j]):
            x = pos[j] + c * COL
            if c:
                _dot(dr, x, ybus, layer)
            labels += _hang(dr, chain, x, ybus, y, side, name, layer)
            feeds.append(x)
    for part in arms:
        twin = next((i for i, q in enumerate(line)
                     if {q["a"], q["b"]} == {part["a"], part["b"]}), None)
        if twin is None:
            continue
        labels += _arm(dr, part, pos[twin], pos[twin + 1], y, out, layer)

    if driver is not None:
        labels += _driver(dr, driver, end, y, y + side * BAND, layer)
        feeds.append(end)
    return labels, end, feeds


# --------------------------------------------------------------------------
#  the sheet
# --------------------------------------------------------------------------

def schematic(design: st.Design, layer: str = None, labels: bool = True) -> Drawing:
    """the crossover as the wiring diagram it is: one branch above the other, read left to right

    The amplifier stands at the left with its two terminals, and both branches hang on its two
    wires: the wire of the amplifier "+" runs along the left edge of the sheet and feeds the line
    of each branch, and the wire of its "-" is one long horizontal return that both branches end
    on. That return lies between the two branches, which is why the woofer branch hangs under its
    line while the horn driver branch hangs above its own - read that way the sheet has no
    crossing wire on it at all, and every dot on it is a place where three wires really meet.

    Series parts stand on the line of their branch, the parts that hang from a node stand side by
    side under (or over) it, and a coil with a resistor across it is drawn as what it is: the
    coil on the line and the resistor beside it, on the side where it cannot crowd those columns.
    Every wire says which node it is, every part has a symbol of its own and its number, value and
    rating next to it, and nothing overlaps.

    With `labels` the sheet carries those numbers; the letters are engraved, so the sheet can be
    stuck against the inside of the lid. They are left out when there is no Qt application to
    draw them with, which leaves the diagram correct but without its numbers.
    """
    dr = Drawing()
    if layer is None:
        layer = default_layer_names("engrave")[0]
    # the sheet is made to be engraved, but a layer whose own name asks for another
    # operation - a layer called "Cut" - gets the operation its name stands for
    basis = DEFAULT_BY_NAME.get(str(layer))
    dr.ensure_layer(layer, "#0000ff", basis[1] if basis else "engrave")
    net = netlist(design)
    lp = [p for p in net if p["branch"] == "lp"]
    hp = [p for p in net if p["branch"] == "hp"]

    y_lp = 2.0 * BAND + GAP            # the wire that feeds the woofer
    y_mid = y_lp - BAND                # the return of both branches, one drawn wire
    y_hp = y_mid - BAND                # the wire that feeds the horn driver
    box_bot, box_top = y_mid + 6.0, y_lp - 6.0
    x_bus, x_box = 0.0, 5.0            # the wire of "in+" and the box of the amplifier
    x_term = x_box + AMPW - 6.0        # where the "-" of the amplifier meets the return
    y_plus = box_bot + 6.0             # the "+" of the amplifier, on the other side of the box
    x0 = x_box + AMPW + 14.0           # where both ladders start

    got, ends, feeds = [], [], [x_term]
    for parts, y, up in ((lp, y_lp, False), (hp, y_hp, True)):
        lab, end, branch_feeds = _branch(dr, parts, x_bus, x0, y, up, layer)
        got += lab
        ends.append(end)
        feeds += branch_feeds

    # the two wires of the amplifier: "in+" runs along the left edge and feeds both lines,
    # "in-" is the return both branches end on; they do not cross each other anywhere
    _wire(dr, [[x_box, y_plus], [x_bus, y_plus]], IN_P, layer)
    _wire(dr, [[x_bus, y_hp], [x_bus, y_lp]], IN_P, layer)
    _dot(dr, x_bus, y_hp, layer)
    _dot(dr, x_bus, y_plus, layer)
    _dot(dr, x_bus, y_lp, layer)

    xs = sorted({float(q) for q in feeds})
    pts = [[x_term, y_mid]]
    pts += [[x, y_mid] for x in xs if x > x_term]
    if len(pts) < 2 or pts[1][0] <= x_term:
        pts.append([max(ends) if ends else x0, y_mid])
    _wire(dr, pts, IN_M, layer)
    _wire(dr, [[x_term, box_bot], [x_term, y_mid]], IN_M, layer)
    _dot(dr, x_term, y_mid, layer)

    dr.add_path([[x_box, box_top], [x_box + AMPW, box_top], [x_box + AMPW, box_bot],
                 [x_box, box_bot], [x_box, box_top]], closed=True, layer=layer,
                meta={"symbol": "amp", "term": [[x_box, y_plus], [x_term, box_bot]]})

    if labels:
        mark = 0
        for lab, x, y, maxw, align, ref in got:
            mark += 1 if _draw_label(dr, lab, (x, y), layer, maxw, align, ref, mark) else 0
        mark += 1 if _draw_label(dr, [tr("Amplifier")],
                                 (x_box + 0.5 * AMPW, 0.5 * (box_bot + box_top)), layer,
                                 AMPW - 4.0, "c", "amp", mark + 1) else 0
        for lab, at in (([tr("+")], (0.5 * (x_bus + x_box), y_plus + LIFT + 0.5 * LET_H)),
                        ([tr("-")], (x_term - LIFT - 0.5 * LET_H, y_mid + LIFT + 0.5 * LET_H))):
            _draw_label(dr, lab, at, layer, 0.0, "c", "amp", mark + 2)
    return dr
