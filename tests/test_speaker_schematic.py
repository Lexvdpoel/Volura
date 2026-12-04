"""The wiring diagram, the netlist and the shop list of the crossover of a two-way top.

``speaker_schematic`` tells the half of the crossover that ``speaker_top`` leaves out: which part
hangs between which two wires, what still has to be bought, and how it looks on the sheet that
goes against the inside of the lid. It does not repeat the arithmetic - every value comes from
``speaker_top.parts`` - but it is checked against that arithmetic, because a diagram of a network
that is not the one that was designed is worse than no diagram at all.

*The netlist.* Every part ``speaker_top.parts`` prescribes is in it exactly once, between two
named nodes, with a number of its own and the value of the "_real" list - the one that can be
bought. Both branches hang on the same two wires of the amplifier, so their return is one node.
A baffle step arm is the two parts that share both ends, a Zobel the series pair across the
woofer, and an L-pad the two resistors of the high pass.
*That it really is a circuit.* Solved with nothing but the node equations of the netlist - one
volt on "in+", "in-" at zero - the voltage on "w+" and on "t+" is the transfer of
``speaker_top.network``, and the current the amplifier has to deliver is its impedance.
*The sheet.* Every part of the netlist has a symbol on it and a number with its value next to it,
no two symbols fall on each other, wires only meet where a dot says they do, and the sheet grows
wider when more parts stand on the line - for every crossover the dialog offers, and on the layer
it is asked for.
*The shop list.* One row per part and none for a driver, with the W rating a resistor is bought
for above what it burns; a pad that burns more than any usual rating takes is still on it, only
without a rating.

Run with:  python -m pytest tests/test_speaker_schematic.py
"""
import itertools
import math
import os
import sys
from dataclasses import replace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from volura import fonts  # noqa: E402
from volura import speaker_box as sb  # noqa: E402
from volura import speaker_schematic as ss  # noqa: E402
from volura import speaker_top as st  # noqa: E402
from volura.i18n import source_text  # noqa: E402
from volura.speaker_drivers import Driver  # noqa: E402
from volura.vector2d import default_layer_names  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])

#: an 8" woofer with round numbers, as in ``test_speaker_top``
DRV = Driver(name="Test 8", brand="Tested", size_inch=8.0, fs=45.0, qts=0.5, qes=0.6, qms=4.0,
             vas=12.0, sd=230.0, xmax=3.5, re=6.0, le=0.4, pe=200.0, spl=0.0,
             cutout=183.0, frame=195.0, depth=95.0, bolts=4, bolt_circle=176.0, bolt_d=5.0)

#: a horn driver only a little above the woofer, so the pad stays within the ratings a resistor
#: is wound in
CD = st.CompressionDriver(name="Test CD", brand="Tested", exit_mm=25.4, re=8.0, le=0.05,
                          fs=900.0, sens=92.0, f_min=1000.0, f_top=18000.0, power=40.0,
                          bolts=2, bolt_circle=76.0, body_d=120.0, depth=90.0)

#: nothing the horn driver needs beyond its own high pass: no pad (it is as loud as the woofer),
#: no Zobel, no baffle step network
FLAT = st.Design(DRV, replace(CD, sens=0.0), box="sealed", alignment="manual", vb=35.0, qtc=0.7,
                 filters=False, power=20.0, order="LR2", pad=0.0, zobel=False, bsc=False)
#: everything at once, with the pad set by hand
FULL = st.Design(DRV, CD, box="sealed", alignment="manual", vb=35.0, qtc=0.7, filters=False,
                 power=20.0, order="LR4", pad=3.0, zobel=True, bsc=True)
#: and a vented box with the filters on, so the subsonic filter stands in front of both branches
VENT = st.Design(DRV, CD, box="vented", alignment="manual", vb=35.0, qtc=0.7, filters=True,
                 fb=50.0, power=20.0, order="LR4", zobel=True)
VARIANTS = [(FLAT, "LR2 without extras"), (FULL, "LR4 with pad, Zobel and baffle step"),
            (VENT, "vented, filters on")]

#: the band the two branches are solved over: nothing at DC, nothing above a horn driver's top
F = np.geomspace(30.0, 20000.0, 120)


def top(order: str, bsc: bool, zobel: bool, pad: float) -> st.Design:
    """a top as the dialog leaves it for one choice of the crossover section"""
    return st.Design(DRV, CD, box="sealed", alignment="manual", vb=35.0, qtc=0.7, filters=False,
                     power=20.0, order=order, pad=pad, zobel=zobel, bsc=bsc)


#: every crossover the user can ask for: the order is a choice, the three extras are switches
COMBOS = [(o, b, z, p) for o in st.ORDERS for b in (False, True)
          for z in (False, True) for p in (0.0, 3.0)]
COMBO_IDS = [f"{o} {'+' if b else '-'}bsc {'+' if z else '-'}zobel {'+' if p else '-'}pad"
             for o, b, z, p in COMBOS]


def need_fonts():
    if not fonts.has_fonts():
        pytest.skip("this system has no fonts, so there are no letters to test")


def prescribed(design: st.Design) -> list:
    """the components ``speaker_top.parts`` prescribes, as sorted (kind, value) pairs"""
    p = st.parts(design)
    got = []
    for elems in (p["lp_real"], p["hp_real"]):
        for _pos, kind, value in elems:
            if kind == "LR":
                got += [("L", value[0]), ("R", value[1])]      # one arm, two parts
            else:
                got.append((kind, value))
    if p["zobel"]["uf"] > 0.0:
        got += [("R", p["zobel"]["ohm"]), ("C", p["zobel"]["uf"] * 1e-6)]
    if p["pad"]["db"] > 0.0:
        got.append(("R", p["pad"]["parallel_real"]))           # the series one is in the ladder
    return sorted(got)


def loads(design: st.Design, f) -> dict:
    """the two loads of the branches, from the modules that model them: the impedance of the box
    for the woofer, and the voice coil of the horn driver - without the Zobel and without the
    resistor of the pad, because in the netlist those are parts of their own"""
    d = st.clamp(design)
    w = 2.0 * np.pi * np.asarray(f, dtype=float)
    bd = st.box_design(d)
    _ud, _up, _u0, zb = sb.loop_currents(bd, f, 1.0, filtered=False)
    return {"woofer": sb.impedance(sb.elements(bd), bd, f, zb),
            "horn": max(1.0, d.cd.re) + 1j * w * d.cd.le * 1e-3}


def admittance(part: dict, w, ld: dict) -> np.ndarray:
    """the admittance of one part of the netlist at the angular frequencies `w`"""
    if part["kind"] == "L":
        return 1.0 / (1j * w * part["value"])
    if part["kind"] == "C":
        return 1j * w * part["value"]
    if part["kind"] == "R":
        return np.full(len(w), 1.0 / part["value"], dtype=complex)
    return 1.0 / ld[part["kind"]]


def node_voltages(net: list, f, ld: dict) -> dict:
    """the voltage of every node of the netlist, for one volt on "in+" and "in-" at zero

    Only the node equations of the netlist are used here - no ladder, no ABCD matrix, nothing
    from ``speaker_top`` - so what comes out is an independent answer to the question of whether
    the parts are wired the way the netlist says they are.
    """
    w = 2.0 * np.pi * np.asarray(f, dtype=float)
    names = sorted({q for part in net for q in (part["a"], part["b"])})
    at = {name: i for i, name in enumerate(names)}
    adm = [admittance(part, w, ld) for part in net]
    v = np.zeros((len(names), len(w)), dtype=complex)
    keep = [i for i, name in enumerate(names) if name not in (ss.IN_M, ss.IN_P)]
    src = at[ss.IN_P]
    v[src] = 1.0
    for k, wf in enumerate(w):
        y = np.zeros((len(names), len(names)), dtype=complex)
        for part, a in zip(net, adm):
            ia, ib = at[part["a"]], at[part["b"]]
            y[ia, ia] += a[k]
            y[ib, ib] += a[k]
            y[ia, ib] -= a[k]
            y[ib, ia] -= a[k]
        v[keep, k] = np.linalg.solve(y[np.ix_(keep, keep)], -y[np.ix_(keep, [src])].ravel())
    return {name: v[at[name]] for name in names}


def driven_current(net: list, f, ld: dict, v: dict) -> np.ndarray:
    """the current one volt at the terminals of the amplifier pushes into the netlist"""
    w = 2.0 * np.pi * np.asarray(f, dtype=float)
    out = np.zeros(len(w), dtype=complex)
    for part in net:
        if ss.IN_P not in (part["a"], part["b"]):
            continue
        other = part["b"] if part["a"] == ss.IN_P else part["a"]
        out += admittance(part, w, ld) * (1.0 - v[other])
    return out


def symbols(dr) -> dict:
    """the bounding box of every component symbol on a drawing, by its number"""
    got: dict = {}
    for path in dr.paths:
        ref = path.meta.get("symbol")
        if ref is None:
            continue
        pts = np.asarray(path.pts, dtype=float)
        if ref in got:
            pts = np.vstack([got[ref], pts])
        got[ref] = pts
    return {ref: (float(p[:, 0].min()), float(p[:, 1].min()),
                  float(p[:, 0].max()), float(p[:, 1].max())) for ref, p in got.items()}


def texts(dr) -> dict:
    """the letters on a drawing, gathered per part number"""
    got: dict = {}
    for path in dr.paths:
        ref = path.meta.get("ref")
        if ref is not None and path.meta.get("text"):
            got.setdefault(ref, set()).add(str(path.meta["text"]))
    return got


def dots(dr) -> list:
    """the middle of every filled little circle on a drawing: the dots that say three wires meet"""
    return [np.asarray(p.pts, dtype=float).mean(axis=0) for p in dr.paths
            if p.filled and p.closed and len(p.pts) > 3 and not p.meta]


def wires(dr) -> list:
    """the drawn wires as `(net, p0, p1)` segments; the tag is the node the wire is"""
    got = []
    for path in dr.paths:
        net = path.meta.get("net")
        if net is None or path.filled or path.closed:
            continue
        pts = np.asarray(path.pts, dtype=float)
        got += [(str(net), pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
    return got


def _at(p, q, tol: float = 1e-7) -> bool:
    return float(np.linalg.norm(np.asarray(p, dtype=float) - np.asarray(q, dtype=float))) < tol


def _on(p, a, b, tol: float = 1e-7) -> bool:
    p, a, b = (np.asarray(q, dtype=float) for q in (p, a, b))
    ab = b - a
    denom = float(ab @ ab)
    if denom < tol * tol:
        return _at(p, a, tol)
    t = float((p - a) @ ab / denom)
    if t < -tol or t > 1.0 + tol:
        return False
    return float(np.linalg.norm(p - (a + t * ab))) < tol


def _touch(a0, a1, b0, b1, tol: float = 1e-7) -> bool:
    if any(_on(p, b0, b1, tol) for p in (a0, a1)) or any(_on(p, a0, a1, tol) for p in (b0, b1)):
        return True
    a0, a1, b0, b1 = (np.asarray(p, dtype=float) for p in (a0, a1, b0, b1))
    r, s = a1 - a0, b1 - b0
    den = float(r[0] * s[1] - r[1] * s[0])
    if abs(den) <= 1e-12:
        return False
    d = b0 - a0
    t = float((d[0] * s[1] - d[1] * s[0]) / den)
    u = float((d[0] * r[1] - d[1] * r[0]) / den)
    return 1e-9 < t < 1.0 - 1e-9 and 1e-9 < u < 1.0 - 1e-9


def _connected(segs, tol: float = 1e-7) -> bool:
    """whether the pieces of one net on the sheet make one piece of wire"""
    if not segs:
        return True
    seen = {0}
    stack = [0]
    while stack:
        i = stack.pop()
        for j, (c, d) in enumerate(segs):
            if j not in seen and _touch(segs[i][0], segs[i][1], c, d, tol):
                seen.add(j)
                stack.append(j)
    return len(seen) == len(segs)


def junctions(dr) -> list:
    """the places where wires of a drawing really meet: one wire crossing another in mid-run, one
    wire ending on another, or three wire ends at one point - and the only places where a dot is
    needed"""
    ws = wires(dr)
    got = []

    def add(p):
        for q in got:
            if _at(p, q, 1e-6):
                return
        got.append(np.asarray(p, dtype=float))

    for i, (na, a0, a1) in enumerate(ws):
        for nb, b0, b1 in ws[i + 1:]:
            r, s = a1 - a0, b1 - b0
            den = float(r[0] * s[1] - r[1] * s[0])
            if abs(den) > 1e-12:
                d = b0 - a0
                t = float((d[0] * s[1] - d[1] * s[0]) / den)
                u = float((d[0] * r[1] - d[1] * r[0]) / den)
                if 1e-9 < t < 1.0 - 1e-9 and 1e-9 < u < 1.0 - 1e-9:
                    add(a0 + t * r)
            for p, span in ((a0, (b0, b1)), (a1, (b0, b1)), (b0, (a0, a1)), (b1, (a0, a1))):
                q0, q1 = span
                if _at(p, q0, 1e-7) or _at(p, q1, 1e-7):
                    continue
                if _on(p, q0, q1, 1e-7):
                    add(p)
    ends = [a for _n, a, _b in ws] + [b for _n, _a, b in ws]
    for p in ends:
        touched = [i for i, (_n, a, b) in enumerate(ws) if _at(p, a, 1e-7) or _at(p, b, 1e-7)]
        if len(touched) >= 3:
            add(p)
    return got


def symbol_points(dr, refs=None) -> dict:
    """every point of every component symbol on a drawing, by the number of the symbol"""
    got: dict = {}
    for path in dr.paths:
        ref = path.meta.get("symbol")
        if ref is None:
            continue
        ref = str(ref)
        if refs is not None and ref not in refs:
            continue
        pts = np.asarray(path.pts, dtype=float)
        if ref not in got:
            got[ref] = pts
        else:
            got[ref] = np.vstack((got[ref], pts))
    return got


def amp_terminals(dr) -> list:
    """the two points on the box of the amplifier where its wires are meant to arrive"""
    got = []
    for path in dr.paths:
        if str(path.meta.get("symbol", "")) != "amp":
            continue
        for p in path.meta.get("term", []):
            got.append(np.asarray(p, dtype=float))
    return got


def label_boxes(dr) -> list:
    """the box of every label on a drawing, as `(ref, text, x0, y0, x1, y1)`"""
    groups: dict = {}
    for path in dr.paths:
        ref = path.meta.get("ref")
        text = path.meta.get("text")
        if ref is None or text is None or not path.filled:
            continue
        key = (str(ref), str(text))
        pts = np.asarray(path.pts, dtype=float)
        if key not in groups:
            groups[key] = pts
        else:
            groups[key] = np.vstack((groups[key], pts))
    return [(ref, text, float(p[:, 0].min()), float(p[:, 1].min()),
             float(p[:, 0].max()), float(p[:, 1].max())) for (ref, text), p in groups.items()]


def _bbox_overlap(a, b, tol: float = 0.3) -> bool:
    return (min(a[2], b[2]) - max(a[0], b[0]) > tol and
            min(a[3], b[3]) - max(a[1], b[1]) > tol)


# --------------------------------------------------------------------------
#  the netlist
# --------------------------------------------------------------------------

@pytest.mark.parametrize("design,name", VARIANTS, ids=[n for _d, n in VARIANTS])
def test_the_netlist_holds_exactly_the_parts_that_were_designed(design, name):
    """every coil, capacitor and resistor of ``speaker_top.parts``, once, and no part that was
    not designed; the drivers are in it too, because a netlist without a load is not a circuit"""
    net = ss.netlist(design)
    parts = [p for p in net if p["kind"] not in ss.DRIVERS]
    assert sorted((p["kind"], p["value"]) for p in parts) == prescribed(design)
    assert [p["kind"] for p in net if p["kind"] in ss.DRIVERS] == list(ss.DRIVERS)
    assert len({p["ref"] for p in net}) == len(net)
    assert all(p["value"] > 0.0 and math.isfinite(p["value"]) for p in net)
    assert all(p["rating"] >= 0.0 for p in net)
    # the values are the ones of the "_real" lists: a coil in 0.01 mH steps, what a shop sells
    for q in parts:
        if q["kind"] == "L":
            assert abs(q["value"] * 1e3 - round(q["value"] * 1e3, 2)) < 1e-9


@pytest.mark.parametrize("order,bsc,zobel,pad", COMBOS, ids=COMBO_IDS)
def test_whatever_the_user_picks_for_the_crossover_comes_out_whole(order, bsc, zobel, pad):
    """a crossover without an extra, with one of them, with all of them: the netlist is what was
    designed and the sheet gives every part of it a symbol with room of its own"""
    d = top(order, bsc, zobel, pad)
    net = ss.netlist(d)
    assert sorted((q["kind"], q["value"]) for q in net if q["kind"] not in ss.DRIVERS) \
        == prescribed(d)
    assert len({p["ref"] for p in net}) == len(net)
    assert all(p["a"] != p["b"] and p["a"] and p["b"] for p in net)
    got = symbols(ss.schematic(d, labels=False))
    assert set(got) == {p["ref"] for p in net} | {"amp"}
    for a, b in itertools.combinations(sorted(got), 2):
        over_x = min(got[a][2], got[b][2]) - max(got[a][0], got[b][0])
        over_y = min(got[a][3], got[b][3]) - max(got[a][1], got[b][1])
        assert not (over_x > 0.3 and over_y > 0.3), (a, b)
    assert all(math.isfinite(v) for v in ss.schematic(d).bounds())


@pytest.mark.parametrize("design,name", VARIANTS, ids=[n for _d, n in VARIANTS])
def test_both_branches_hang_on_the_two_wires_of_the_amplifier(design, name):
    """the netlist can be solved because the return of the two branches is *one* node"""
    net = ss.netlist(design)
    by_ref = {p["ref"]: p for p in net}
    assert by_ref["W1"]["a"] == ss.W_P and by_ref["W1"]["b"] == ss.IN_M
    assert by_ref["CD1"]["a"] == ss.T_P and by_ref["CD1"]["b"] == ss.IN_M
    assert by_ref["W1"]["le"] == st.clamp(design).driver.le * 1e3
    assert by_ref["CD1"]["le"] == st.clamp(design).cd.le * 1e3
    names = {q for p in net for q in (p["a"], p["b"])}
    assert {n for n in names if n.endswith("-")} == {ss.IN_M}
    assert names <= {ss.IN_P, ss.IN_M, ss.W_P, ss.T_P} | {f"n{k}" for k in range(1, len(net) + 2)}
    hung = [p for p in net if p["pos"] == "p"]
    for p in hung:
        if p["b"] == ss.IN_M:
            continue
        # the only thing that does not end on the return is the first half of a pair that does:
        # the wire on its other end belongs to that partner and to nobody else
        tail = [q for q in hung if q["a"] == p["b"]]
        assert len(tail) == 1 and tail[0]["b"] == ss.IN_M
    assert all(p["branch"] in ("lp", "hp") for p in net)
    assert {p["branch"] for p in net if p["kind"] == "woofer"} == {"lp"}
    assert {p["branch"] for p in net if p["kind"] == "horn"} == {"hp"}


def test_a_baffle_step_arm_is_two_parts_that_share_both_ends():
    """one entry of the ladder, two parts in the box: the coil on the line and the resistor
    across it, which is what lies in the crossover"""
    arm = [p for p in ss.netlist(FULL) if p["role"].startswith("bsc")]
    assert [p["kind"] for p in arm] == ["L", "R"]
    assert arm[0]["a"] == arm[1]["a"] and arm[0]["b"] == arm[1]["b"]
    assert all(p["pos"] == "s" and p["branch"] == "lp" for p in arm)
    assert [e[1] for e in st.parts(FULL)["lp_real"] if e[1] == "LR"]
    assert not [p for p in ss.netlist(FLAT) if p["role"].startswith("bsc")]


def test_the_zobel_is_one_series_pair_across_the_woofer():
    """a resistor and a capacitor in series, and that pair on the two wires of the woofer; the
    wire between the two of them belongs to the pair alone"""
    pair = [p for p in ss.netlist(FULL) if p["role"].startswith("zobel")]
    assert [p["kind"] for p in pair] == ["R", "C"]
    assert pair[0]["a"] == ss.W_P and pair[1]["b"] == ss.IN_M
    mid = pair[0]["b"]
    assert mid == pair[1]["a"] and mid not in (ss.IN_P, ss.IN_M, ss.W_P, ss.T_P)
    assert sum(1 for p in ss.netlist(FULL) if mid in (p["a"], p["b"])) == 2
    zo = st.parts(FULL)["zobel"]
    assert pair[0]["value"] == zo["ohm"] and pair[1]["value"] == zo["uf"] * 1e-6
    assert not [p for p in ss.netlist(FLAT) if p["role"].startswith("zobel")]


def test_the_pad_is_the_two_resistors_of_the_high_pass():
    """the series resistor stands on the line in front of the horn driver, the other one is the
    load the high pass is built on; both are bought for what they burn"""
    net = ss.netlist(FULL)
    pad = st.parts(FULL)["pad"]
    assert pad["db"] > 0.0
    series = [p for p in net if p["role"] == "pad_s"]
    parallel = [p for p in net if p["role"] == "pad_p"]
    assert len(series) == len(parallel) == 1
    assert series[0]["kind"] == parallel[0]["kind"] == "R"
    assert series[0]["branch"] == parallel[0]["branch"] == "hp"
    assert parallel[0]["a"] == ss.T_P and parallel[0]["b"] == ss.IN_M
    assert series[0]["value"] == pad["series_real"] and parallel[0]["value"] == pad["parallel_real"]
    assert series[0]["rating"] == st.rating(pad["watts_series"])
    assert parallel[0]["rating"] == st.rating(pad["watts_parallel"])
    # a horn driver as loud as the woofer needs no pad at all
    assert not [p for p in ss.netlist(FLAT) if p["role"].startswith("pad")]


@pytest.mark.parametrize("design,name", VARIANTS, ids=[n for _d, n in VARIANTS])
def test_the_netlist_solves_to_the_network_that_was_designed(design, name):
    """the node equations of the netlist against ``speaker_top.network``: one volt on "in+", and
    the transfer of each branch is the voltage of the wire that feeds its driver (with the
    subsonic filter in front of both, as `network` puts it), while the current at the terminals
    of the amplifier is the impedance `network` reports"""
    ld = loads(design, F)
    v = node_voltages(ss.netlist(design), F, ld)
    got = st.network(F, design, True)
    pre = st.prefilter(F, st.clamp(design))
    assert np.allclose(v[ss.W_P] * pre, got["h_lp"], rtol=1e-8, atol=1e-10)
    assert np.allclose(v[ss.T_P] * pre, got["h_hp"], rtol=1e-8, atol=1e-10)
    z = 1.0 / driven_current(ss.netlist(design), F, ld, v)
    assert np.allclose(z, got["impedance"], rtol=1e-8, atol=1e-8)


# --------------------------------------------------------------------------
#  the sheet
# --------------------------------------------------------------------------

@pytest.mark.parametrize("design,name", VARIANTS, ids=[n for _d, n in VARIANTS])
def test_the_diagram_draws_every_part_of_the_netlist(design, name):
    """one symbol per part, and the amplifier they all hang on"""
    got = symbols(ss.schematic(design, labels=False))
    assert set(got) == {p["ref"] for p in ss.netlist(design)} | {"amp"}


@pytest.mark.parametrize("design,name", VARIANTS, ids=[n for _d, n in VARIANTS])
def test_no_two_component_symbols_fall_on_each_other(design, name):
    """the room of a symbol is its box including its leads; two of them may touch at a wire,
    but they may not lie over each other"""
    got = symbols(ss.schematic(design, labels=False))
    for a, b in itertools.combinations(sorted(got), 2):
        over_x = min(got[a][2], got[b][2]) - max(got[a][0], got[b][0])
        over_y = min(got[a][3], got[b][3]) - max(got[a][1], got[b][1])
        assert not (over_x > 0.3 and over_y > 0.3), (a, b, over_x, over_y)


@pytest.mark.parametrize("design,name", VARIANTS, ids=[n for _d, n in VARIANTS])
def test_wires_only_meet_where_a_dot_says_they_meet(design, name):
    """the diagram may not join two wires quietly: every place where one wire crosses another in
    mid-run, or ends on another, carries a dot - and a ladder has plenty of those places"""
    dr = ss.schematic(design, labels=False)
    got, met = junctions(dr), dots(dr)
    assert len(got) >= 4
    for at in got:
        assert met and min(float(np.linalg.norm(q - at)) for q in met) < ss.DOT


def test_the_sheet_grows_when_more_parts_stand_on_the_line():
    """every series part takes a place of its own on the line, so a longer ladder is a wider
    sheet - the sheet has to fit the crossover, not the other way round"""
    narrow = ss.schematic(FLAT, labels=False).bounds()
    wide = ss.schematic(FULL, labels=False).bounds()
    assert wide[2] - wide[0] > narrow[2] - narrow[0]
    assert wide[2] - wide[0] >= (narrow[2] - narrow[0]) + ss.SLOT - 1.0


def test_a_diagram_without_its_numbers_is_still_a_diagram():
    """letters need Qt and a font; without them the diagram is still the same diagram"""
    bare = ss.schematic(FULL, labels=False)
    assert symbols(bare) == symbols(ss.schematic(FULL))
    assert not [p for p in bare.paths if p.meta.get("text")]


def test_the_sheet_can_be_asked_for_on_another_layer():
    """the sheet is engraved by default, but a user may want it on a layer of his own - and a
    layer whose name already means something keeps the operation that name stands for"""
    own = ss.schematic(FULL, layer="diagram")
    assert {p.layer for p in own.paths} == {"diagram"}
    assert own.layers["diagram"].op == "engrave"
    cut = ss.schematic(FULL, layer=default_layer_names("cut")[0])
    assert cut.layers[str(default_layer_names("cut")[0])].op == "cut"
    assert ss.schematic(FULL).layers[str(default_layer_names("engrave")[0])].op == "engrave"


def test_every_part_carries_its_number_and_its_value_on_the_sheet():
    """the sheet is engraved to be read next to the parts, so every part of the netlist has its
    number on it and that number stands with the value of the shop list"""
    need_fonts()
    net = ss.netlist(FULL)
    got = texts(ss.schematic(FULL))
    assert set(got) == {p["ref"] for p in net} | {"amp"}
    for part in net:
        joined = " ".join(sorted(got[part["ref"]]))
        assert part["ref"] in joined
        if part["kind"] in ss.PREFIX and part["kind"] not in ss.DRIVERS:
            assert st.fmt(part["kind"], part["value"]) in joined
        if part["rating"] > 0.0:
            assert "W" in joined


@pytest.mark.parametrize("design,name", VARIANTS, ids=[n for _d, n in VARIANTS])
def test_the_drawn_wires_are_the_wires_of_the_netlist(design, name):
    """a wire on the sheet is not a decoration: it carries the node it is, every net of the
    netlist is drawn, the pieces of one net make one wire, and wires of different nets never
    touch each other"""
    net = ss.netlist(design)
    ws = wires(ss.schematic(design, labels=False))
    nodes = {q for part in net for q in (part["a"], part["b"])}
    assert {n for n, _a, _b in ws} == nodes
    for node in sorted(nodes):
        assert _connected([(a, b) for n, a, b in ws if n == node]), (node, name)
    for i, (na, a0, a1) in enumerate(ws):
        for nb, b0, b1 in ws[i + 1:]:
            if na != nb:
                assert not _touch(a0, a1, b0, b1), (na, nb, name)


@pytest.mark.parametrize("design,name", VARIANTS, ids=[n for _d, n in VARIANTS])
def test_every_part_of_the_netlist_has_its_two_nodes_on_its_symbol(design, name):
    """the symbol of a part is not merely near the wires: the wire of each of its two nodes
    arrives at a point of that symbol"""
    net = ss.netlist(design)
    dr = ss.schematic(design, labels=False)
    ws = wires(dr)
    for part in net:
        pts = symbol_points(dr, {part["ref"]})
        assert part["ref"] in pts, (part["ref"], name)
        for side in ("a", "b"):
            node = part[side]
            segs = [(a, b) for n, a, b in ws if n == node]
            assert any(_on(q, a, b) for q in pts[part["ref"]] for a, b in segs), (
                part["ref"], side, node, name)


@pytest.mark.parametrize("design,name", VARIANTS, ids=[n for _d, n in VARIANTS])
def test_labels_do_not_fall_on_each_other_or_on_the_parts(design, name):
    """the sheet is made to be read beside the parts: no label crosses another label, and no
    label falls on the symbol of a component - the box of the amplifier is the one exception,
    because its own words stand inside it"""
    need_fonts()
    dr = ss.schematic(design)
    boxes = label_boxes(dr)
    for a, b in itertools.combinations(boxes, 2):
        assert not _bbox_overlap(a[2:6], b[2:6]), (a[:2], b[:2], name)
    sym = symbols(dr)
    for lab in boxes:
        for ref, box in sym.items():
            if lab[0] == "amp" and ref == "amp":
                continue
            assert not _bbox_overlap(lab[2:6], box), (lab[:2], ref, name)


@pytest.mark.parametrize("design,name", VARIANTS, ids=[n for _d, n in VARIANTS])
def test_only_a_part_that_burns_gets_a_rating(design, name):
    """a baffle-step or Zobel resistor does not burn enough to need a W rating; inventing the
    smallest stock size here would make the drawing and the shop list lie about the parts"""
    pad = st.parts(design)["pad"]
    for part in ss.netlist(design):
        if part["role"] == "pad_s":
            want = st.rating(pad["watts_series"]) if pad["watts_series"] > 0.0 else 0.0
        elif part["role"] == "pad_p":
            want = st.rating(pad["watts_parallel"]) if pad["watts_parallel"] > 0.0 else 0.0
        else:
            want = 0.0
        assert part["rating"] == want, (part, name)


# --------------------------------------------------------------------------
#  the shop list
# --------------------------------------------------------------------------

def test_a_pad_that_burns_more_than_a_resistor_is_wound_for_is_still_on_the_list():
    """300 W through 12 dB of pad: none of the usual ratings is enough, and neither the list nor
    the sheet invents a size - the list says what burns, the sheet leaves the rating out"""
    hot = st.Design(DRV, CD, box="sealed", alignment="manual", vb=35.0, qtc=0.7, filters=False,
                    power=300.0, order="LR4", pad=12.0, zobel=True, bsc=True)
    net = ss.netlist(hot)
    rows = {r["ref"]: r for r in ss.bom(hot)}
    pad = [p for p in net if p["role"].startswith("pad")]
    assert len(pad) == 2
    assert all(p["rating"] == 0.0 for p in pad)
    assert all(rows[p["ref"]]["watts"] > st.POWER_RATINGS[-1] for p in pad)
    assert all(" W" not in ss.label(p) for p in pad)
    assert set(symbols(ss.schematic(hot, labels=False))) == {p["ref"] for p in net} | {"amp"}


def test_the_pad_is_bought_for_what_the_ladder_burns_in_it():
    """With the losses of the shop on the ladder is solved, and the two resistors of the pad are
    bought for what the pink spectrum really burns in them: the steep flank of the high pass keeps
    nearly all the power out of them, so the same pad comes back for a small part of the wattage.
    With the ideal parts nothing is known of the ladder and the worst case of the pad stands."""
    hot = st.Design(DRV, CD, box="sealed", alignment="manual", vb=35.0, qtc=0.7, filters=False,
                    power=120.0, order="LR4", pad=12.0, wire=1.0)
    solved = {p["ref"]: p for p in ss.netlist(hot.with_(lossy=True))}
    pads = [ref for ref, p in solved.items() if str(p["role"]).startswith("pad")]
    assert len(pads) == 2, "a pad of 12 dB is two resistors"
    ideal = {r["ref"]: r for r in ss.bom(hot)}
    lossy = {r["ref"]: r for r in ss.bom(hot.with_(lossy=True))}
    series, parallel = (st.pad_watts(hot),
                        st.pad_watts(hot.with_(lossy=True), st.part_power(hot.with_(lossy=True))))
    assert [ideal[ref]["watts"] for ref in pads] == [series[0], series[1]]
    assert [lossy[ref]["watts"] for ref in pads] == pytest.approx([parallel[0], parallel[1]])
    for ref in pads:
        assert lossy[ref]["watts"] < ideal[ref]["watts"], "the ladder keeps power out of the pad"
        assert 0.0 < lossy[ref]["watts"] <= st.POWER_RATINGS[-1]
        assert lossy[ref]["rating"] in st.POWER_RATINGS
    # the worst case of the series resistor is bigger than anything the shop winds, so the ideal
    # list asks for a resistor that does not exist while the solved ladder comes away with one
    assert ideal[pads[0]]["watts"] > st.POWER_RATINGS[-1] and ideal[pads[0]]["rating"] == 0.0
    # every other part of the ladder is bought exactly as before, and a top without a pad has
    # nothing to buy a wattage for at all
    other = [ref for ref in ideal if ref not in pads]
    assert [(ideal[ref]["rating"], ideal[ref]["watts"]) for ref in other] == \
        [(lossy[ref]["rating"], lossy[ref]["watts"]) for ref in other]
    quiet = FLAT.with_(power=120.0, lossy=True)
    assert st.parts(quiet)["pad"]["db"] <= 0.001, "these drivers need no pad"
    assert ss.bom(quiet) and all(row["watts"] == 0.0 for row in ss.bom(quiet))
    assert st.pad_watts(quiet) == st.pad_watts(quiet.with_(lossy=False)) == (0.0, 0.0)


@pytest.mark.parametrize("design,name", VARIANTS, ids=[n for _d, n in VARIANTS])
def test_the_shop_list_shops_for_parts_and_not_for_drivers(design, name):
    """one row per part in the order of the signal, nothing for the two drivers, and the value
    and the rating of the row are the ones of the netlist and of the drawing"""
    net = ss.netlist(design)
    by_ref = {p["ref"]: p for p in net}
    rows = ss.bom(design)
    assert [r["ref"] for r in rows] == [p["ref"] for p in net if p["kind"] not in ss.DRIVERS]
    assert all(r["where"] and r["value"] for r in rows)
    assert {source_text(r["what"]) for r in rows} <= set(source_text(w) for w in ss.WHAT.values())
    for row in rows:
        part = by_ref[row["ref"]]
        assert row["value"] == st.fmt(part["kind"], part["value"])
        assert row["rating"] == part["rating"]
        assert row["watts"] <= row["rating"] + 1e-9


@pytest.mark.parametrize("design,name", VARIANTS, ids=[n for _d, n in VARIANTS])
def test_the_shop_list_of_real_parts_adds_wire_and_voltage(design, name):
    """A coil says in what wire it is wound and a capacitor what voltage it has to hold; the
    value, the rating and the watts of the row keep saying what they always said - except for the
    two resistors of the pad, whose wattage the solved ladder knows better than the worst case of
    the pad alone - and with the ideal parts of the default neither of the two new numbers is
    said at all."""
    ideal = ss.bom(design.with_(power=120.0))
    assert all(row["wire"] == 0.0 and row["v_rating"] == 0.0 for row in ideal)
    lossy = ss.bom(design.with_(lossy=True, wire=1.0, power=120.0))
    assert [row["ref"] for row in lossy] == [row["ref"] for row in ideal]
    solved = ss.netlist(design.with_(lossy=True, wire=1.0, power=120.0))
    pads = {p["ref"] for p in solved if str(p["role"]).startswith("pad")}
    for want, got in zip(ideal, lossy):
        assert got["value"] == want["value"]
        if want["ref"] in pads:
            # the ladder keeps nearly all the power out of the pad, and a smaller burn fits a
            # size the shop really has
            assert got["watts"] <= want["watts"]
            assert got["rating"] == (st.rating(got["watts"]) if got["watts"] > 0.0 else 0.0)
        else:
            assert (got["rating"], got["watts"]) == (want["rating"], want["watts"])
    coils = [row for row in lossy if row["kind"] == "L"]
    caps = [row for row in lossy if row["kind"] == "C"]
    assert coils and caps, name
    assert all(row["wire"] == pytest.approx(1.0) for row in coils)
    assert all(row["v_rating"] in st.VOLTAGE_RATINGS for row in caps)


def test_an_lr2_says_the_horn_driver_is_wired_in_reverse():
    # speaker_top plays the horn branch of an LR2 in reverse; a builder who follows the sheet
    # without that would get a deep notch at the crossover
    for design, flipped in ((FLAT, True), (FULL, False), (VENT, False)):
        parts = {p["ref"]: p for p in ss.netlist(design)}
        assert design.order == ("LR2" if flipped else "LR4")
        assert parts["CD1"]["reverse"] is flipped
        assert parts["W1"]["reverse"] is False
        assert any("+" in line for line in ss.lines(parts["CD1"])) is flipped
