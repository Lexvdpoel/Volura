"""The crossover of a two-way top, searched for the smoothest curve it can play.

No Qt in this file, and no third-party optimiser either: what is asked here is a small
Levenberg-Marquardt over a handful of part values, which ``numpy`` does in a page, and a
dependency that is not in ``requirements.txt`` is not an option for a program that is packed as
it is. ``speaker_top`` is used the way it is: `parts` gives the two ladders of a design,
`ladder` solves one against the real driver, `coil` and `preferred` are the values the shop has,
and nothing of it is changed.

**Why the values of the books are not the answer.** A Linkwitz-Riley crossover is designed for a
resistance, and both drivers are anything but one: the cone has its resonance, the voice coil
its inductance, the compression driver its resonance and its diaphragm's top end, and the box of
the woofer adds the filter that protects it. The sum of the two branches therefore is not the
flat line the tables promise; it has a shoulder where the woofer runs out of breath, a bump
where the two branches overlap and, with the losses of the shop on, a level that droops towards
the top of the band. Moving every coil, capacitor and resistor of both ladders a few percent,
which is exactly what a builder is willing to do, takes most of that away.

**What is moved.** Every element of the two ladders, the network of the baffle step with them,
and the attenuation of the L-pad as one decision: the two resistors of a pad of that kind are
worked out of a single dB and keep the load the high pass is built on, so they are tuned
together or not at all. The topology is never touched - no element is added, dropped or moved to
the other branch - and no part is asked to be something the shop does not have: the answer is
snapped to the coil steps and the E12 series and then walked over the neighbours of every part,
because the nearest value is not automatically the best one. The Zobel network stays
where it is, because it compensates the voice coil and not the crossover, and because treating a
lossy impedance as something to optimise is how a search wins on paper and loses in the box.

**The curve to play.** Not a flat line but the ideal crossover of the same order on these two
drivers: `lr_shape` for the shape, `woofer_pressure` and `cd_pressure` for what the drivers do
to it, the subsonic filter of the box in front of both, and a level for each branch taken from
what the crossover of the books achieves, so that the difference of sensitivity and the
attenuation of the pad stay in the target instead of being fought by the search. The sum is
added *coherently*, with the polarity an LR2 owes the horn driver, because that is what a room
hears. Below the band the crossover is busy not playing, so a branch is only judged where it is
within `BRANCH_EDGE` dB of its own level and the sum within `SUM_EDGE` dB of the plateau.

**The search.** Levenberg-Marquardt on the logarithm of every value, which is what makes a step
of a fixed size mean the same on a millihenry and on a microfarad: the Jacobian is the finite
difference of the residuals over those logarithms, and the bounds are a factor `BOUND_LO` to
`BOUND_HI` of the value of the books. That is all: no random start, no restart, no annealing, so
the same design gives the same numbers on every machine and the answer can be stored in a
document and trusted there. A crossover takes half a second, which is why the dialog of the top
asks for it in the background.
"""

import json
import math
import time

import numpy as np

from . import speaker_top as st

#: Hz, the grid the curve is fitted on: a third of an octave like every curve of the program,
#: and course enough for a search to walk over it a hundred times in half a second
COUNT = 181

#: how far a part may move from the value of the books, as a factor: a crossover is tuned and
#: not rebuilt, and the bound is also the promise that nothing strange comes out of the search
BOUND_LO, BOUND_HI = 0.25, 4.0

#: dB the attenuation of the pad may be corrected up and down. The level of the horn driver is
#: what the two sensitivities ask for, so this is room for what the losses of the shop take off
#: and not a wish to hear the tweeter louder
PAD_RANGE = 3.0

#: the dB of a branch count once and the dB of the sum twice: it is the sum that is heard, but a
#: branch that runs away on its own is a fault too
W_BRANCH, W_SUM = 1.0, 2.0

#: how far under its own level a branch may fall before it stops being judged there, and the
#: same for the sum: under the flank of a crossover a deviation is not a fault
BRANCH_EDGE, SUM_EDGE = 30.0, 24.0

#: the steps of the search: a tenth of a percent on a logarithm, and as many rounds as a ladder
#: of ten parts needs to come to rest
STEP, ITERATIONS, LAMBDA = 1e-4, 60, 1e-3

#: H, the step the coils are wound in - the same 0.01 mH `speaker_top.coil` snaps to, and the
#: distance the walk over the shop values next to a snapped part moves
COIL_STEP = 1e-5

#: how often that walk looks over the parts before it gives up: a part that moved makes its
#: neighbour worth a second look, and a neighbour of that one a third, but a ladder that is still
#: moving after six passes is a ladder that keeps moving, and the dialog waits for this
POLISH = 6

#: the numbers of the answer that say which crossover it was found for; `speaker_top.parts`
#: names the same five in its own dict and refuses the answer as soon as one of them is another
KEYS = ("fx", "order", "woofer_ohm", "cd_ohm", "pad_db")

#: dB: how much better an answer has to be on the RMS of its deviation than the values of the
#: books, and how much worse it may be on its worst peak, to be worth buying parts for
GAIN, SPILL = 0.02, 0.02


def db(a) -> np.ndarray:
    """dB of a complex transfer, with a floor under it so that a zero cannot become a NaN."""
    return 20.0 * np.log10(np.maximum(np.abs(a), 1e-30))


def lr_shape(order: str, kind: str, freqs, fx: float) -> np.ndarray:
    """The transfer of an ideal Linkwitz-Riley crossover: the shape `parts` was built from.

    LR2 is two second-order sections of `Q = 0.707` in a row, which is `1 / (1 + s)^2` for the
    low pass and `s^2` over the same for the high pass; LR4 is the square of one of those, which
    is the pair that adds to a flat sum. An LR2 sums through a null of the polarity, which is why
    `speaker_top.response` plays its horn driver the other way round - and why the sum here is
    added with the same sign.
    """
    s = 1j * np.asarray(freqs, dtype=float) / max(1.0, float(fx))
    if order == "LR2":
        base = (1.0 + s) ** 2
        return 1.0 / base if kind == "lp" else s ** 2 / base
    den = (1.0 + st.SQRT2 * s + s * s) ** 2
    return 1.0 / den if kind == "lp" else s ** 4 / den


def pad_pair(design: st.Design, attenuation: float) -> tuple:
    """ohm, the two resistors of the L-pad of `attenuation` dB, `(series, parallel)`.

    The same `R (n - 1) / n` and `R / (n - 1)` as `speaker_top.pad_of`, with the resistance of
    the horn driver for `R` and `n = 10^(dB / 20)`: the input of a pad built like that *is* `R`,
    which is what the high pass is designed on, and that is why the attenuation of a pad is one
    number and not two.
    """
    r = max(1.0, float(st.clamp(design).cd.re))
    n = 10.0 ** (max(0.001, float(attenuation)) / 20.0)
    return r * (n - 1.0) / n, r / (n - 1.0)


def _copy(elems) -> list:
    """the ladders of `parts` as lists that may be filled with other values: an element stays a
    `[position, kind, value]` and the pair of the baffle step network a list of two, so that one
    walk over the ladder works for every kind of element"""
    return [[pos, kind, list(value) if kind == "LR" else value] for pos, kind, value in elems]


class Model:
    """The two ladders of one design as a function of the value of every part in them.

    The model is made once, holds everything that does not move - the frequency grid, the sound
    of the two drivers, the load of the box and of the waveguide, the target curve and the band
    it is judged in - and is asked a thousand times for the residual of one set of values. The
    values are the logarithms of henry, farad, ohm and dB in the order of `spec`.
    """

    def __init__(self, design: st.Design, count: int = COUNT):
        self.d = st.clamp(design)
        d = self.d
        self.f = st.frequencies(int(count))
        self.w = 2.0 * math.pi * self.f
        self.p = st.parts(d.with_(custom_parts={}))       # always from the values of the books
        self.lp, self.hp = _copy(self.p["lp"]), _copy(self.p["hp"])
        self.pw = st.woofer_pressure(d, self.f)
        self.pc = st.cd_pressure(d, self.f)
        self.pre = st.prefilter(self.f, d)
        self.load_w, _load_c = st._loads(d, self.f, self.w, self.p["pad"], self.p["zobel"])
        self.z_cd = max(1.0, d.cd.re) + 1j * self.w * d.cd.le * 1e-3
        self.sign = -1.0 if d.order == "LR2" else 1.0
        self.pad_db = float(self.p["pad"]["db"])
        self.band = (self.f >= st.PAD_LO) & (self.f <= st.PAD_TOP)
        self._spec()
        self._targets()

    # ------------------------------------------------------------------ the parameters

    def _spec(self):
        """Every part that may move, as `(branch, index, part, value of the books)`.

        `part` is 0 or 1 for the two arms of the baffle step network and None for an element of
        one value. The series resistor of the pad is not in the list: it belongs to the
        attenuation, which comes as the last parameter, and the two have to stay one pad.
        """
        self.pad_i = len(self.hp) - 1 if self.pad_db > 0.001 else -1
        self.spec = []
        for branch, elems in (("lp", self.lp), ("hp", self.hp)):
            for i, (_pos, kind, value) in enumerate(elems):
                if branch == "hp" and i == self.pad_i:
                    continue
                if kind == "LR":
                    self.spec += [("lp" if branch == "lp" else "hp", i, 0, value[0]),
                                  (branch, i, 1, value[1])]
                elif value > 0.0 and math.isfinite(value):
                    self.spec.append((branch, i, None, value))
        if self.pad_i >= 0:
            self.spec.append(("pad", 0, None, self.pad_db))
        self.x0 = np.array([math.log(s[3]) for s in self.spec])
        self.lo = self.x0 + math.log(BOUND_LO)
        self.hi = self.x0 + math.log(BOUND_HI)
        if self.pad_i >= 0:
            last = len(self.spec) - 1
            self.lo[last] = math.log(max(0.05, self.pad_db - PAD_RANGE))
            self.hi[last] = math.log(min(st.PAD_MAX, self.pad_db + PAD_RANGE))

    def state(self, x) -> tuple:
        """The two ladders and the attenuation of the pad at these values: `(lp, hp, pad_db)`.

        The logarithms are the values, so the vector is what the search holds and this is where
        it becomes henry, farad, ohm and dB again; the series resistor of the pad follows the
        attenuation here, because the two are one L-pad.
        """
        lp, hp = _copy(self.lp), _copy(self.hp)
        pad_db = 0.0
        for (branch, i, part, _base), value in zip(self.spec, np.exp(np.asarray(x, dtype=float))):
            if branch == "pad":
                pad_db = value
                continue
            elem = (lp if branch == "lp" else hp)[i]
            if part is None:
                elem[2] = value
            else:
                elem[2][part] = value
        if self.pad_i >= 0:
            hp[self.pad_i][2] = pad_pair(self.d, pad_db)[0] if pad_db > 0.001 else 0.0
        return lp, hp, pad_db

    def load_c(self, pad_db: float):
        """The load the high pass works into: the horn driver, with the pad across it."""
        parallel = pad_pair(self.d, pad_db)[1] if pad_db > 0.001 else 0.0
        return self.z_cd if parallel <= 0.0 else 1.0 / (1.0 / self.z_cd + 1.0 / parallel)

    def branches(self, lp, hp, pad_db) -> tuple:
        """The pressure of the two branches at one metre, with the filter of the box in front."""
        return (self.pre * st.ladder(lp, self.load_w, self.w, st.element_losses(self.d, lp))[0],
                self.pre * st.ladder(hp, self.load_c(pad_db), self.w,
                                     st.element_losses(self.d, hp))[0])

    # --------------------------------------------------------------------- the target

    def _targets(self):
        """The curve the search plays against: the ideal crossover on these two drivers.

        The level of every branch is taken from what the crossover of the books achieves with
        them, which keeps the difference of sensitivity - and with it the attenuation of the pad
        - in the target instead of making the search fight it; what is left to fix is the shape.
        The sum is the two branches added as pressures, with the polarity of the order, from the
        same two levels.
        """
        h_lp, h_hp = self.branches(*self.state(self.x0))
        n_lp = lr_shape(self.d.order, "lp", self.f, self.d.fx_used)
        n_hp = lr_shape(self.d.order, "hp", self.f, self.d.fx_used)
        shape = {"lp": db(self.pw * self.pre * n_lp), "hp": db(self.pc * self.pre * n_hp)}
        now = {"lp": db(self.pw * h_lp), "hp": db(self.pc * h_hp)}
        self.mask, self.level = {}, {}
        for name in ("lp", "hp"):
            self.level[name] = float(np.median(shape[name][self.band]))
            self.mask[name] = (np.isfinite(shape[name]) & np.isfinite(now[name])
                               & (shape[name] > self.level[name] - BRANCH_EDGE))
            self.level[name + "_c"] = float(np.median((now[name] - shape[name])[self.mask[name]]))
        self.target = {name: shape[name] + self.level[name + "_c"] for name in ("lp", "hp")}
        g_lp = 10.0 ** (self.level["lp_c"] / 20.0)
        g_hp = 10.0 ** (self.level["hp_c"] / 20.0)
        self.target["sum"] = db(self.pre * (self.pw * n_lp * g_lp
                                            + self.sign * self.pc * n_hp * g_hp))
        self.level["sum"] = float(np.median(self.target["sum"][self.band]))
        self.mask["sum"] = (np.isfinite(self.target["sum"])
                            & (self.target["sum"] > self.level["sum"] - SUM_EDGE) & self.band)
        for name in ("lp", "hp"):
            self.mask[name] &= self.band

    def sum_db(self, h_lp, h_hp) -> np.ndarray:
        """dB SPL of both branches together at one metre; the LR2 plays the horn driver back to
        front, as `speaker_top.response` does."""
        return db(self.pw * h_lp + self.sign * self.pc * h_hp)

    # ------------------------------------------------------------------- the residuals

    def residual(self, x) -> np.ndarray:
        """The dB the curve is wrong by, the three errors behind one another, weighted.

        Everything the search sees. A ladder of wild values can overflow, and a NaN residual
        would stop the search dead, so the arithmetic is done with the warnings off and what is
        left standing is clipped: a value outside the bounds cannot happen, because the search
        clips too, but a branch that is more than 120 dB away from the target tells no more than
        one that is exactly 120 dB away.
        """
        with np.errstate(all="ignore"):
            lp, hp, pad_db = self.state(x)
            h_lp, h_hp = self.branches(lp, hp, pad_db)
            out = np.concatenate((
                W_BRANCH * (db(self.pw * h_lp) - self.target["lp"])[self.mask["lp"]],
                W_BRANCH * (db(self.pc * h_hp) - self.target["hp"])[self.mask["hp"]],
                W_SUM * (self.sum_db(h_lp, h_hp) - self.target["sum"])[self.mask["sum"]]))
        return np.clip(np.nan_to_num(out, nan=120.0, posinf=120.0, neginf=-120.0), -120.0, 120.0)

    def error(self, x) -> tuple:
        """dB: `(the biggest deviation of the sum, its RMS)`, with the branches underneath.

        The reported error is that of the *sum* against the target, which is the curve the hand
        looks at on the graph; the two branches are there to see where it comes from.
        """
        with np.errstate(all="ignore"):
            lp, hp, pad_db = self.state(x)
            h_lp, h_hp = self.branches(lp, hp, pad_db)
            got = {"lp": db(self.pw * h_lp), "hp": db(self.pc * h_hp),
                   "sum": self.sum_db(h_lp, h_hp)}
        out = {}
        for name, want in self.target.items():
            rest = (got[name] - want)[self.mask[name]]
            rest = rest[np.isfinite(rest)]
            out[name] = ((float(np.max(np.abs(rest))) if rest.size else 0.0),
                         (float(np.sqrt(np.mean(rest * rest))) if rest.size else 0.0))
        return out["sum"], out

    def cost(self, x) -> float:
        """What a set of values is worth on the curve that is heard: the deviation of the *sum*,
        its worst peak and its average together.

        `error` gives the two numbers the answer reports and the dialog says out loud; the square
        of both is the one number the walk over the shop values descends. Not the weighted
        residual the search plays with - that one also judges the two branches on their own, and a
        step that quiets a branch while it roughens the sum is not an improvement anybody hears. A
        walk over the shop values is a walk from one value to the next and needs no smooth
        function, only an honest one.
        """
        peak, rms = self.error(x)[0]
        return peak * peak + rms * rms

    def rounded(self, x) -> np.ndarray:
        """The values of `x` as the shop has them, back as logarithms.

        The place the walk of `polish` starts from: the nearest coil and the nearest E12 value of
        every part at once, which is what a builder buys without ever thinking about it.
        """
        lp, hp, pad_db = self.snap(x)[:3]
        return self.vector(lp, hp, pad_db)

    def snap(self, x) -> tuple:
        """The same values as the shop has them: coils in steps of 0.01 mH, everything else in
        the E12 series, and the pad as the two E12 resistors of its attenuation.

        The two resistors of the pad are snapped from the attenuation and not from one another,
        so that the pair that is bought is still a pad of the resistance the high pass wants; the
        series one of them is the last element of the high pass, and `speaker_top.tuned_parts`
        makes the two agree.
        """
        lp, hp, pad_db = self.state(x)
        for elem in lp + hp:
            kind, value = elem[1], elem[2]
            elem[2] = ([st.coil(value[0]), st.preferred(value[1])] if kind == "LR" else
                       (st.coil(value) if kind == "L" else st.preferred(value)))
        if self.pad_i >= 0:
            series, parallel = pad_pair(self.d, pad_db)
            return ([tuple(e) for e in lp], [tuple(e) for e in hp], pad_db,
                    st.preferred(series), st.preferred(parallel))
        return [tuple(e) for e in lp], [tuple(e) for e in hp], pad_db, 0.0, 0.0

    def vector(self, lp, hp, pad_db: float) -> np.ndarray:
        """The reverse of `state`: the logarithms of these values, in the order of `spec`.

        Needed to judge the values after they are snapped: the search works in logarithms and so
        does `residual`, and this is where a ladder of henry and farad becomes one again.
        """
        out = []
        for branch, i, part, _base in self.spec:
            if branch == "pad":
                out.append(math.log(max(1e-6, pad_db)))
                continue
            value = (lp if branch == "lp" else hp)[i][2]
            out.append(math.log(max(1e-12, value[part] if part is not None else value)))
        return np.array(out)


def search(model: Model, x0) -> np.ndarray:
    """Levenberg-Marquardt over the logarithms of the values, within the bounds of the model.

    The Jacobian is the central difference of the residuals over those logarithms - eight to
    twelve values, so twenty-some solves of two ladders per round, which is cheap - and the
    damping `LAMBDA` is the ordinary one: multiplied by four when a step goes the wrong way and
    taken back when it does not. Nothing here is random, which is the whole reason a search of
    this kind can be allowed to change the parts somebody is about to buy.
    """
    x = np.clip(np.asarray(x0, dtype=float), model.lo, model.hi)
    r = model.residual(x)
    cost = float(r @ r)
    lam = LAMBDA
    for _ in range(ITERATIONS):
        jac = np.empty((r.size, x.size))
        for i in range(x.size):
            up, down = x.copy(), x.copy()
            up[i] = min(model.hi[i], x[i] + STEP)
            down[i] = max(model.lo[i], x[i] - STEP)
            jac[:, i] = (model.residual(up) - model.residual(down)) / max(1e-12, up[i] - down[i])
        h, g = jac.T @ jac, jac.T @ r
        scale = np.maximum(np.diag(h), 1e-9)
        moved = False
        for _try in range(24):
            try:
                step = np.linalg.solve(h + lam * np.diag(scale), -g)
            except np.linalg.LinAlgError:
                lam *= 4.0
                continue
            trial = np.clip(x + step, model.lo, model.hi)
            rt = model.residual(trial)
            ct = float(rt @ rt)
            if np.isfinite(ct) and ct < cost:
                moved = cost - ct > 1e-10
                x, r, cost = trial, rt, ct
                lam = max(lam * 0.3, 1e-12)
                break
            lam *= 4.0
        if not moved:
            break
    return x


def _e12_neighbours(value: float) -> list:
    """The two values of the E12 series around `value`, the smaller one first."""
    if not value > 0.0 or not math.isfinite(value):
        return []
    k = 10.0 ** math.floor(math.log10(value))
    want = sorted([m * k * 0.1 for m in st.E12] + [m * k for m in st.E12] + [10.0 * k])
    out = []
    for want_one in (max((w for w in want if w < value * (1.0 - 1e-9)), default=None),
                     min((w for w in want if w > value * (1.0 + 1e-9)), default=None)):
        if want_one is not None:
            out.append(want_one)
    return out


def _pad_neighbours(model: Model, attenuation: float) -> list:
    """dB, the attenuations whose pad differs from this one by one E12 resistor step.

    The two resistors of an L-pad are one decision, so the walk cannot move one of them on its
    own; it moves the dB that a shop value of one of them stands for. Both forms of the pad of
    `pad_pair` inverted: `R (n - 1) / n` for the series one and `R / (n - 1)` for the parallel.
    """
    r = max(1.0, float(model.d.cd.re))
    series, parallel = pad_pair(model.d, attenuation)
    out = [20.0 * math.log10(r / (r - got)) for got in _e12_neighbours(series) if got < r]
    out += [20.0 * math.log10(1.0 + r / got) for got in _e12_neighbours(parallel)]
    return [got for got in out if got > 0.0 and math.isfinite(got)]


def shop_neighbours(model: Model, i: int, value: float) -> list:
    """The shop values one step away from `value`, for the part `i` of `spec`.

    A coil one step of 0.01 mH up and down, a capacitor or a resistor the neighbour of the E12
    series, and the pad the attenuations of `_pad_neighbours`; the two arms of the network of the
    baffle step are parts of their own in `spec`, so each of them is walked over on its own.
    What is left of that is what the bound of the search allows: the walk may not hand out a part
    the search itself would have been refused.
    """
    branch, idx, part, _base = model.spec[i]
    if branch == "pad":
        want = _pad_neighbours(model, value)
    else:
        kind = (model.lp if branch == "lp" else model.hp)[idx][1]
        arm = kind if part is None else ("L" if part == 0 else "R")
        want = ([got for got in (value - COIL_STEP, value + COIL_STEP) if got > 0.0]
                if arm == "L" else _e12_neighbours(value))
    return [got for got in dict.fromkeys(want)
            if model.lo[i] - 1e-9 <= math.log(got) <= model.hi[i] + 1e-9]


def polish(model: Model, x) -> np.ndarray:
    """The best set of shop values around the ones `x` rounds to, as logarithms.

    The nearest value is not the best one: twelve parts rounded at once is a step of a tenth up
    to a fifth for each of them, and the deviations of the two branches do not add up the way the
    rounds of one part after the other would like. So the walk starts at the nearest values and
    gives every part its neighbour when that makes the curve smoother, over `POLISH` passes at
    most, and stops as soon as a pass changes nothing.

    Cheap - one solve of two ladders per candidate - and without a die anywhere: the same values
    go in, the same values come out, on every machine.
    """
    best = model.rounded(x)
    cost = model.cost(best)
    for _round in range(POLISH):
        moved = False
        for i in range(best.size):
            for got in shop_neighbours(model, i, math.exp(best[i])):
                trial = best.copy()
                trial[i] = math.log(got)
                now = model.cost(trial)
                if now < cost - 1e-12:
                    best, cost, moved = trial, now, True
                    break
        if not moved:
            break
    return best


def tune(design: st.Design) -> dict:
    """The answer of the search for this crossover, ready for `Design.custom_parts`.

    What comes back is the key of the crossover it was searched for - the five numbers `parts`
    names and the attenuation the pad was built for - the two ladders and the pad with the values
    of the shop in them, and the dB the sum is off the target curve for the values of the books,
    for the values of the search and for those same values snapped and walked over: the three
    numbers the dialog says out loud, since a search that wins a tenth of a decibel on paper is
    not worth a trip to the shop. `speaker_top.parts` uses the answer as long as the key fits and
    forgets it after.

    The search starts from the values of the books and never from an answer that is already
    there, so that tuning twice is the same as tuning once, and a design is tuned again from the
    book when its crossover was changed in the mean time. The `seconds` of the answer are the
    whole of it - the curve, the search and the walk over the shop values - because that is what
    the hand waits for.
    """
    started = time.perf_counter()
    model = Model(st.clamp(design))
    best = search(model, model.x0) if len(model.spec) else model.x0
    shop = polish(model, best)
    lp, hp, pad_db, series, parallel = model.snap(shop)
    seconds = time.perf_counter() - started
    p = model.p
    got = {"book": model.error(model.x0)[0], "best": model.error(best)[0],
           "shop": model.error(shop)[0]}
    return {"fx": float(p["fx"]), "order": str(p["order"]),
            "woofer_ohm": float(p["woofer_ohm"]), "cd_ohm": float(p["cd_ohm"]),
            "pad_db": float(p["pad"]["db"]),
            "lp": ladder_of(lp), "hp": ladder_of(hp),
            "pad": {"db": round(float(pad_db), 3), "series": round(float(series), 4),
                    "parallel": round(float(parallel), 4)},
            "max": {k: round(v[0], 3) for k, v in got.items()},
            "rms": {k: round(v[1], 3) for k, v in got.items()},
            "seconds": round(seconds, 2)}


def helps(answer) -> bool:
    """True when an answer of `tune` is worth building.

    A search always finds *something*, and on a crossover that is already right it finds a
    hundredth of a decibel for a bag of new resistors. So the answer has to be worth the trip to
    the shop: after snapping it is at least `GAIN` dB better on the RMS of the deviation, and no
    worse than the values of the books on its worst peak by more than `SPILL`. Both numbers are
    of the sum, because that is what the dialog says and what the ear hears.
    """
    if not isinstance(answer, dict):
        return False
    try:
        maxes, rmss = answer["max"], answer["rms"]
        return rmss["shop"] <= rmss["book"] - GAIN and maxes["shop"] <= maxes["book"] + SPILL
    except (KeyError, TypeError):
        return False


def ladder_of(elems) -> list:
    """One ladder of the answer: the same `[position, kind, value]` the list of the books is,
    with the found value in it.

    Rounded to a number of decimals that keeps a coil step and an E12 value exact and throws away
    the noise of the arithmetic, because these numbers end up in a document and in a shop list.
    """
    out = []
    for pos, kind, value in elems:
        got = ([round(float(v), 12) for v in value] if kind == "LR"
               else round(float(value), 12))
        out.append([str(pos), str(kind), got])
    return out


def to_text(answer) -> str:
    """The answer as one line of text, for a setting; `""` when there is nothing to remember."""
    if not isinstance(answer, dict) or not isinstance(answer.get("lp"), list) \
            or not isinstance(answer.get("hp"), list) or not isinstance(answer.get("pad"), dict) \
            or any(key not in answer for key in KEYS):
        return ""
    try:
        return json.dumps(answer, sort_keys=True)
    except (TypeError, ValueError):
        return ""


def from_text(text) -> dict:
    """The answer of `to_text` back as a dict, or `{}` for anything else.

    A setting is a place where an old line, a line of another version and a line somebody typed
    all live together, so nothing is trusted here: what is not a dict of the right shape comes
    back as nothing, and the values of the books are used. The numbers of the errors come back
    with the parts, so that the dialog can still say what the search made of the curve.
    """
    if not isinstance(text, str) or not text.strip():
        return {}
    try:
        raw = json.loads(text)
    except (ValueError, TypeError):
        return {}
    if not isinstance(raw, dict) or not isinstance(raw.get("lp"), list) \
            or not isinstance(raw.get("hp"), list) or not isinstance(raw.get("pad"), dict):
        return {}
    if any(key not in raw for key in KEYS):
        return {}
    return dict(raw, lp=list(raw["lp"]), hp=list(raw["hp"]), pad=dict(raw["pad"]))
