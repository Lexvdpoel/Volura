"""The crossover of a top, searched for the smoothest curve these parts can play.

``speaker_optimize`` moves the values of both ladders - and the attenuation of the pad with them -
until the sum of the two branches lies as flat on the curves of the two drivers as it can. What a
builder trusts to that is a promise about three things, and this file checks each of them: the
network it gets back is the network it handed over, only with other numbers in it; those numbers
are values a shop sells and none further from the books than a tuning is; and the search is the
same search every time, so that the answer may be written into a document and trusted there.

The curve itself is what ``speaker_top`` solves: the search is only judged on what it makes of it,
never on a flatness it claims for itself - hence the numbers of the answer are compared with the
same arithmetic that made them.

Run with:  python -m pytest tests/test_speaker_optimize.py
"""
import math
import os
import sys
import time

import numpy as np  # noqa: E402
import pytest  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from volura import speaker_optimize as so  # noqa: E402
from volura import speaker_top as st  # noqa: E402
from volura.speaker_drivers import Driver, find_driver  # noqa: E402

#: an 8" woofer and a horn driver with round numbers; the sensitivity of the horn driver is a
#: little higher, so the design has a pad and the search has a resistor to tune
DRV = Driver(name="Test 8", brand="Tested", size_inch=8.0, fs=45.0, qts=0.5, qes=0.6, qms=4.0,
             vas=12.0, sd=230.0, xmax=3.5, re=6.0, le=0.4, pe=200.0, spl=0.0,
             cutout=183.0, frame=195.0, depth=95.0, bolts=4, bolt_circle=176.0, bolt_d=5.0)
CD = st.CompressionDriver(name="Test CD", brand="Tested", exit_mm=25.4, re=8.0, le=0.05,
                          fs=900.0, sens=92.0, f_min=1000.0, f_top=18000.0, power=40.0,
                          bolts=2, bolt_circle=76.0, body_d=120.0, depth=90.0)
BASE = st.Design(DRV, CD, box="sealed", alignment="manual", vb=35.0, qtc=0.7,
                 filters=False, power=20.0, lossy=True)
FLAT = BASE.with_(cd=st.replace(CD, sens=0.0))

#: a cabinet out of the datasheets of the program, so that the flatness is about real drivers
REAL = st.Design(find_driver("PA460-8"), st.known_cd()[0], box="vented", alignment="compact",
                 lossy=True)

#: the same cabinet with ideal parts: nothing in a coil to lose the flatness the search found, and
#: the case in which rounding to the shop costs the most
IDEAL = REAL.with_(lossy=False)


# ------------------------------------------------------------------------ what it may touch

@pytest.mark.parametrize("order", ("LR2", "LR4"))
@pytest.mark.parametrize("extra", ({}, {"bsc": True, "space": "edges"}, {"count": 2,
                                                                          "filters": True}))
def test_the_search_moves_values_and_touches_nothing_else(order, extra):
    """The topology is not part of a tuning: the same elements in the same order, the Zobel where
    it stood, and the curve of the books untouched next to the curve that is built."""
    d = BASE.with_(order=order, **extra)
    books = st.parts(d)
    ans = so.tune(d)
    for branch in ("lp", "hp"):
        got, want = ans[branch], books[branch]
        assert len(got) == len(want), branch
        assert [[str(r[0]), str(r[1])] for r in got] == [[str(p), str(k)] for p, k, _v in want]
    assert ans["fx"] == pytest.approx(books["fx"])
    assert ans["order"] == books["order"]
    assert ans["woofer_ohm"] == pytest.approx(books["woofer_ohm"])
    assert ans["cd_ohm"] == pytest.approx(books["cd_ohm"])
    tuned = st.parts(d.with_(custom_parts=ans))
    assert tuned["lp"] == books["lp"] and tuned["hp"] == books["hp"], "the books keep their curve"
    assert tuned["zobel"] == books["zobel"], "a Zobel compensates the voice coil, not the network"
    assert tuned["lp_real"] != books["lp_real"] or tuned["hp_real"] != books["hp_real"], \
        "something moved, or the search was asked about a crossover with nothing in it"


def test_a_part_never_moves_further_than_a_tuning():
    """A crossover is tuned and not rebuilt: nothing may leave the factor the module promises,
    which is also the promise that a search cannot answer with something absurd."""
    ans = so.tune(BASE)
    books = st.parts(BASE)
    moved = 0
    for branch in ("lp", "hp"):
        rows = list(zip(books[branch], ans[branch]))
        if branch == "hp" and books["pad"]["db"] > 0.001:
            rows.pop()                      # the resistor of the pad follows the attenuation
        for (pos, kind, want), got in rows:
            want_v = list(want) if kind == "LR" else [want]
            got_v = got[2] if isinstance(got[2], list) else [got[2]]
            assert len(got_v) == len(want_v), (branch, pos, kind)
            for w, g in zip(want_v, got_v):
                assert so.BOUND_LO * w * 0.99 <= g <= so.BOUND_HI * w * 1.01, (branch, w, g)
                moved += g != w
    assert moved, "the answer is not the question back again"
    pad = ans["pad"]
    assert 0.0 <= pad["db"] <= st.PAD_MAX
    assert abs(pad["db"] - books["pad"]["db"]) <= so.PAD_RANGE + 0.01


def test_the_values_of_an_answer_are_values_of_the_shop():
    """The answer ends in a shop list, so it is snapped before it is reported: a coil a step of
    the spool, everything else a number of the series - and the pair of the pad the two resistors
    of one attenuation, which is what keeps the high pass on the resistance it is designed for."""
    ans = so.tune(BASE)
    for branch in ("lp", "hp"):
        for _pos, kind, value in ans[branch]:
            rows = value if isinstance(value, list) else [value]
            kinds = ["L", "R"] if kind == "LR" else [kind]
            for kind_of, one in zip(kinds, rows):
                got = st.coil(one) if kind_of == "L" else st.preferred(one)
                assert one == pytest.approx(got, rel=1e-9), (kind, value)
    pad = ans["pad"]
    assert pad["db"] > 0.001 and 0.0 < pad["series"] < pad["parallel"]
    for name in ("series", "parallel"):
        assert pad[name] == pytest.approx(st.preferred(pad[name]), rel=1e-9)
    want = so.pad_pair(BASE, pad["db"])
    assert pad["series"] == pytest.approx(want[0], rel=0.05)
    assert pad["parallel"] == pytest.approx(want[1], rel=0.05)
    r_in = pad["series"] + pad["parallel"] * CD.re / (pad["parallel"] + CD.re)
    assert r_in == pytest.approx(max(1.0, CD.re), rel=0.15), "a pad of another R is another filter"


def test_a_part_walks_in_the_steps_the_shop_makes():
    """A coil walks in its steps of 0.01 mH, everything else in the series the parts are bought
    in, and the pad as an attenuation - because the two resistors of a pad are one decision and
    not two. Nothing further than the bound of the search, either."""
    model = so.Model(st.clamp(BASE))
    coils, capacitors = [], []
    for i, (branch, idx, part, _base) in enumerate(model.spec):
        if branch == "pad":
            continue
        kind = (model.lp if branch == "lp" else model.hp)[idx][1]
        (coils if kind == "L" or part == 0 else capacitors).append(i)
    assert coils and capacitors, "a crossover with only one kind of part is not this program"
    start = np.exp(model.rounded(model.x0))       # the walk walks from values the shop has
    for i in coils:
        value = start[i]
        for got in so.shop_neighbours(model, i, value):
            assert abs(abs(got - value) - so.COIL_STEP) <= 1e-9 * so.COIL_STEP
            assert got == pytest.approx(st.coil(got), rel=1e-9)
    for i in capacitors:
        for got in so.shop_neighbours(model, i, start[i]):
            assert got == pytest.approx(st.preferred(got), rel=1e-9)
    pad = len(model.spec) - 1
    assert model.spec[pad][0] == "pad"
    db, series_want = start[pad], None
    for step in so.shop_neighbours(model, pad, db):
        series, parallel = so.pad_pair(BASE, step)
        assert (series == pytest.approx(st.preferred(series), rel=1e-9)
                or parallel == pytest.approx(st.preferred(parallel), rel=1e-9)), \
            "a step of the pad is a step of one of its resistors"
        assert db - so.PAD_RANGE - 0.01 <= step <= min(st.PAD_MAX, db + so.PAD_RANGE + 0.01)
        assert 0.0 < series < max(1.0, CD.re), "a series resistor that reaches R is no pad"
        series_want = step
    assert series_want, "a pad of E12 resistors has neighbours to try"


def test_the_walk_over_the_shop_values_starts_where_the_rounding_stops():
    """The nearest value of every part is the first answer of a builder and not the best one. The
    walk begins there, hands out nothing but values of the shop within the bound of the search,
    and never ends worse than where it started - which is the promise that rounding the search's
    values does not throw the search's work away."""
    for d in (BASE, REAL, IDEAL):
        model = so.Model(st.clamp(d))
        x = so.search(model, model.x0)
        nearest, shop = model.rounded(x), so.polish(model, x)
        assert model.cost(shop) <= model.cost(nearest) + 1e-12, (d.order, d.box)
        assert np.allclose(so.polish(model, x), shop), "the same values in are the same out"
        assert model.cost(so.polish(model, shop)) <= model.cost(shop) + 1e-12, "no undo"
        for (branch, i, part, base), value in zip(model.spec, np.exp(shop)):
            if branch == "pad":
                continue            # the pad walks as an attenuation; its resistors follow
            kind = (model.lp if branch == "lp" else model.hp)[i][1]
            arm = kind if part is None else ("L" if part == 0 else "R")
            want = st.coil(value) if arm == "L" else st.preferred(value)
            assert value == pytest.approx(want, rel=1e-9), (branch, kind, value)
            assert so.BOUND_LO * base * 0.99 <= value <= so.BOUND_HI * base * 1.01, (base, value)


def test_the_walk_over_the_shop_values_pays_for_the_curve_that_is_heard():
    """On a real two-way the rounding costs more than it wins - the nearest values are further
    from the curve than the search left them - and the walk is what gets them back: the numbers
    of the answer are those of the walked values, and both of them are nearer the curve than the
    nearest ones were."""
    model = so.Model(st.clamp(REAL))
    x = so.search(model, model.x0)
    plain = model.error(model.rounded(x))[0]
    walked = model.error(so.polish(model, x))[0]
    assert walked[0] < plain[0] and walked[1] < plain[1], (plain, walked)
    ans = so.tune(REAL)
    assert ans["rms"]["shop"] == pytest.approx(walked[1], abs=5e-3)
    assert ans["max"]["shop"] == pytest.approx(walked[0], abs=5e-3)


def test_the_walk_of_the_ideal_parts_is_worth_a_bag_of_new_resistors():
    """The case of the report: the two-way of the datasheets with ideal parts. There the nearest
    value of every part is worse than the values of the books - a rounding throws the work of the
    search away - and the greedy walk over the steps the shop sells is what gets the flatness back.
    A walk and a search are both deterministic, so its numbers may be written down."""
    model = so.Model(st.clamp(IDEAL))
    x = so.search(model, model.x0)
    nearest, walked = model.rounded(x), so.polish(model, x)
    assert model.cost(walked) <= model.cost(nearest) + 1e-12, "the walk never ends worse"
    plain, got = model.error(nearest)[0], model.error(walked)[0]
    assert got[0] < plain[0] and got[1] < plain[1], (plain, got)
    ans = so.tune(IDEAL)
    assert ans["rms"]["shop"] == pytest.approx(got[1], abs=5e-3)
    assert ans["max"]["shop"] == pytest.approx(got[0], abs=5e-3)
    assert so.helps(ans), "{} {}".format(ans["max"], ans["rms"])
    again = so.tune(IDEAL)
    assert again["lp"] == ans["lp"] and again["hp"] == ans["hp"] and again["pad"] == ans["pad"]
    assert again["max"] == ans["max"] and again["rms"] == ans["rms"]


def test_a_top_without_a_pad_searches_the_ladder_only():
    """A horn driver that needs no attenuation has no resistor to tune: the pad stays out of the
    answer and out of the ladder, and the search is left with the coils and capacitors alone."""
    flat = so.tune(FLAT)
    books = st.parts(FLAT)
    assert books["pad"]["db"] <= 0.001
    assert flat["pad_db"] == pytest.approx(0.0) and flat["pad"] == {"db": 0.0, "series": 0.0,
                                                                    "parallel": 0.0}
    assert [r[1] for r in flat["hp"]] == [k for _p, k, _v in books["hp"]]
    assert [r[1] for r in flat["lp"]] == [k for _p, k, _v in books["lp"]]
    tuned = st.parts(FLAT.with_(custom_parts=flat))
    assert len(tuned["hp_real"]) == len(books["hp_real"]), "no resistor added to the branch"
    assert math.isfinite(flat["max"]["best"]) and math.isfinite(flat["rms"]["shop"])
    assert flat["lp"] != so.ladder_of(books["lp"]) or flat["hp"] != so.ladder_of(books["hp"])


# --------------------------------------------------------------------------- the same numbers

def test_the_search_is_the_same_search_twice():
    once, twice = so.tune(BASE), so.tune(BASE)
    for key in ("fx", "order", "woofer_ohm", "cd_ohm", "pad_db"):
        assert once[key] == twice[key]
    assert once["lp"] == twice["lp"] and once["hp"] == twice["hp"]
    assert once["pad"] == twice["pad"]
    assert once["max"] == twice["max"] and once["rms"] == twice["rms"]


def test_tuning_twice_is_tuning_once():
    """A search starts from the books and never from an answer that is already there: the second
    one plays against the same target and says the same numbers."""
    once = so.tune(BASE)
    twice = so.tune(BASE.with_(custom_parts=once))
    assert twice["lp"] == once["lp"] and twice["hp"] == once["hp"]
    assert twice["pad"] == once["pad"] and twice["max"] == once["max"]


def test_the_answer_reports_the_three_curves_of_one_search():
    """`book`, `best` and `shop` are the same arithmetic on three sets of values, so that the dialog
    may say the three numbers out loud: the values of the books, the values the search found, and
    those same values as the shop has them. The search plays the weighted residual of the two
    branches and their sum, so no single number is promised to get better - that is what `helps`
    judges - but the numbers may not run away from the curve that was handed over."""
    for d in (BASE, BASE.with_(order="LR2"), REAL):
        ans = so.tune(d)
        for kind in ("max", "rms"):
            row = ans[kind]
            assert set(row) == {"book", "best", "shop"}
            assert all(math.isfinite(v) and v >= 0.0 for v in row.values())
            assert row["shop"] < row["book"] + 1.0, (d.order, kind, row)
            assert row["best"] < row["book"] + 1.0, (d.order, kind, row)
        assert ans["seconds"] >= 0.0


def test_the_answer_is_the_ladder_the_builder_would_solve():
    """What the answer says about its own flatness is what the module's arithmetic says about the
    ladder the builder really builds - the note may not promise more than the parts do."""
    ans = so.tune(BASE)
    model = so.Model(st.clamp(BASE))
    lp = [tuple(r) for r in ans["lp"]]
    hp = [tuple(r) for r in ans["hp"]]
    got = model.error(model.vector(lp, hp, ans["pad"]["db"]))[0]
    assert got[0] == pytest.approx(ans["max"]["shop"], abs=5e-3)
    assert got[1] == pytest.approx(ans["rms"]["shop"], abs=5e-3)


def test_a_search_finishes_while_a_button_looks_disabled():
    """Half a second to two seconds is the reason the dialog hides a button and asks in the
    background: the answer carries the time of the whole of it - the curve, the search and the
    walk over the shop values - and a machine that needs seconds more has something wrong with
    it. The bound is generous on purpose, this suite runs on machines that are busy too."""
    for d in (BASE, BASE.with_(order="LR2", bsc=True, space="edges"), REAL):
        started, cpu = time.perf_counter(), time.process_time()
        ans = so.tune(d)
        took = time.perf_counter() - started
        # the work itself, in processor time: a machine busy with other jobs stretches the
        # wall clock (7 s seen with three builds and the suite running at once) but not this
        work = time.process_time() - cpu
        assert work < 6.0, (d.order, d.box, work, took)
        assert ans["seconds"] <= took + 0.1, "the answer tells the time the hand waited"


# ------------------------------------------------------------------------ what it says of it

def test_the_shape_is_the_crossover_of_the_books():
    """`lr_shape` is the curve ``speaker_top`` builds its ladders from: -6 dB at the crossover for
    both branches, and a flat sum - through the null of the polarity for an LR2, which is why the
    response of that order plays the horn driver the other way round."""
    for order in ("LR2", "LR4"):
        f = np.geomspace(200.0, 8000.0, 400)
        lp = so.lr_shape(order, "lp", f, 2000.0)
        hp = so.lr_shape(order, "hp", f, 2000.0)
        at_lp = float(np.interp(2000.0, f, so.db(lp)))
        at_hp = float(np.interp(2000.0, f, so.db(hp)))
        assert at_lp == pytest.approx(-6.0, abs=0.05)
        assert at_hp == pytest.approx(-6.0, abs=0.05)
        sign = -1.0 if order == "LR2" else 1.0
        assert float(np.max(np.abs(so.db(lp + sign * hp)))) < 0.02, "an LR pair adds to flat"


def test_the_target_of_a_search_is_that_shape_on_these_drivers():
    """The search plays against the ideal of the very order the design is built in, shifted to the
    level the crossover of the books achieves on these two drivers: the shape is what is left to
    fix, and the level of the sensitivity difference is in the target instead of fought for."""
    model = so.Model(BASE)
    for name, pressure in (("lp", model.pw), ("hp", model.pc)):
        want = so.lr_shape(model.d.order, name, model.f, model.d.fx_used)
        shape = so.db(pressure * model.pre * want)
        rest = (model.target[name] - shape)[model.mask[name]]
        assert rest.size > 20, "a band to be judged in"
        assert float(np.max(np.abs(rest - float(np.median(rest))))) < 1e-6
    h_lp, h_hp = model.branches(*model.state(model.x0))
    rest = (model.sum_db(h_lp, h_hp) - model.target["sum"])[model.mask["sum"]]
    assert rest.size > 20, "a band to be judged in"
    assert abs(float(np.median(rest))) < 0.5, "the level of the sum is in the target already"
    assert float(np.max(np.abs(rest))) > 0.02, "and the shape of the books is left to fix"


def test_a_search_that_barely_helps_is_not_worth_a_trip():
    def answer(book, best, shop, rms_book=1.0, rms_shop=None):
        return {"max": {"book": book, "best": best, "shop": shop},
                "rms": {"book": rms_book, "best": best,
                        "shop": (shop if rms_shop is None else rms_shop)}}

    assert so.helps(answer(3.0, 1.0, 1.1, 1.0, 0.9))
    assert so.helps(answer(3.0, 1.0, 3.0, 1.0, 0.98)), "two hundredths are the least asked for"
    assert not so.helps(answer(3.0, 1.0, 3.0, 1.0, 0.99)), "a hundredth of a decibel is nothing"
    assert not so.helps(answer(3.0, 1.0, 3.05, 1.0, 0.9)), "and a worse peak is a worse peak"
    assert not so.helps(answer(3.0, 1.0, 2.0, 1.0, 1.4)), "a flatter mean that peaks higher"
    for junk in (None, {}, "coils", 4.0, {"max": {}}, {"max": {}, "rms": {}},
                 {"max": {"book": 1.0}, "rms": {"book": 1.0}},
                 {"max": {"book": "a", "shop": 1.0}, "rms": {"book": 1.0, "shop": 0.5}},
                 {"max": {"book": float("nan"), "shop": 1.0},
                  "rms": {"book": 1.0, "shop": 0.5}}):
        assert so.helps(junk) is False, junk
    ans = so.tune(BASE)
    assert so.helps(ans) is so.helps(dict(ans)), "the answer of a design is judged as itself"


def test_an_answer_of_a_real_cabinet_is_worth_building():
    """The point of the whole exercise, on drivers with real curves: on a two-way out of the
    datasheets the search finds a sum that is measurably flatter than the tables."""
    ans = so.tune(REAL)
    assert so.helps(ans), "the search says it helped: {} {}".format(ans["max"], ans["rms"])
    assert st.parts(REAL.with_(custom_parts=ans))["lp_real"] != st.parts(REAL)["lp_real"]


# ---------------------------------------------------------------------------- the settings

def test_the_text_of_an_answer_is_the_answer():
    ans = so.tune(BASE)
    text = so.to_text(ans)
    assert text and "\n" not in text
    assert so.from_text(text) == ans
    assert so.to_text(so.from_text(text)) == text, "one line, always the same line"
    assert st.parts(BASE.with_(custom_parts=so.from_text(text)))["lp_real"] \
        == st.parts(BASE.with_(custom_parts=ans))["lp_real"]


@pytest.mark.parametrize("junk", ("", "   ", None, 4.0, [], "{}", "[1,2]", "not json",
                                  '{"lp": 1}', '{"lp": [], "hp": []}',
                                  '{"lp": [1], "hp": [2], "pad": {}}'))
def test_a_line_that_is_no_answer_is_no_answer(junk):
    assert so.from_text(junk) == {}


@pytest.mark.parametrize("junk", (None, {}, "coils", 4.0, {"lp": [], "hp": []},
                                 {"lp": [], "hp": [], "pad": {}, "fx": 1.0},
                                 {"lp": [], "hp": [], "pad": {}, "fx": 1.0, "order": "LR4",
                                  "woofer_ohm": 8.0, "cd_ohm": 8.0},
                                 {"lp": [], "hp": [], "pad": {}, "fx": 1.0, "order": "LR4",
                                  "woofer_ohm": 8.0, "cd_ohm": 8.0, "pad_db": 0.0,
                                  "max": np}))
def test_an_answer_that_cannot_be_written_is_not_written(junk):
    assert so.to_text(junk) == ""
    assert so.from_text(so.to_text(junk)) == {}
