import math

import numpy as np
import pytest

from volura.speaker_dsp import (BLOCK_KINDS, DEFAULT_FS, FILTER_ORDERS, SAMPLE_RATES, biquad,
                                biquads, digital, export, response, responses, usable)


def _db(h):
    return 20.0 * np.log10(np.abs(h))


def _same(got, want, tol=1e-9):
    """Compare two lists of biquads, one coefficient at a time."""
    assert len(got) == len(want)
    for a, b in zip(got, want):
        assert a == pytest.approx(b, abs=tol)


def _cookbook(kind, f0, fs, q=0.707, gain=0.0):
    """The biquad as the W3C Audio EQ Cookbook publishes it, with a0 of 1."""
    a = 10.0 ** (gain / 40.0)
    w0 = 2.0 * math.pi * f0 / fs
    al = math.sin(w0) / (2.0 * q)
    cos, sin = math.cos(w0), math.sin(w0)
    if kind == "lowpass":
        b, a0, a1, a2 = ((1.0 - cos) / 2.0, 1.0 - cos, (1.0 - cos) / 2.0), 1.0 + al, -2.0 * cos, 1.0 - al
    elif kind == "highpass":
        b, a0, a1, a2 = ((1.0 + cos) / 2.0, -(1.0 + cos), (1.0 + cos) / 2.0), 1.0 + al, -2.0 * cos, 1.0 - al
    elif kind == "notch":
        b, a0, a1, a2 = (1.0, -2.0 * cos, 1.0), 1.0 + al, -2.0 * cos, 1.0 - al
    elif kind == "allpass":
        b, a0, a1, a2 = (1.0 - al, -2.0 * cos, 1.0 + al), 1.0 + al, -2.0 * cos, 1.0 - al
    elif kind == "peq":
        b, a0, a1, a2 = (1.0 + al * a, -2.0 * cos, 1.0 - al * a), 1.0 + al / a, -2.0 * cos, 1.0 - al / a
    else:
        t = 2.0 * math.sqrt(a) * al
        off = (a - 1.0) * cos
        if kind == "lowshelf":
            b = (a * ((a + 1.0) - off + t), 2.0 * a * ((a - 1.0) - (a + 1.0) * cos),
                 a * ((a + 1.0) - off - t))
            a0, a1 = (a + 1.0) + off + t, -2.0 * ((a - 1.0) + (a + 1.0) * cos)
            a2 = (a + 1.0) + off - t
        else:
            b = (a * ((a + 1.0) + off + t), -2.0 * a * ((a - 1.0) + (a + 1.0) * cos),
                 a * ((a + 1.0) + off - t))
            a0, a1 = (a + 1.0) - off + t, 2.0 * ((a - 1.0) - (a + 1.0) * cos)
            a2 = (a + 1.0) - off - t
    return tuple(x / a0 for x in (*b, a1, a2))


def test_peq_boost_at_its_centre():
    h = response({"kind": "peq", "f": 1000.0, "gain": 6.0, "q": 1.0}, [1000.0])
    assert 20.0 * np.log10(abs(h[0])) == pytest.approx(6.0, abs=1e-9)


def test_unknown_block_kind():
    with pytest.raises(ValueError):
        response({"kind": "not-a-block"}, [100.0])


def test_every_block_kind_has_an_analog_response():
    for kind in BLOCK_KINDS:
        block = {"kind": kind, "f": 100.0, "f0": 80.0, "gain": 3.0, "q": 1.0, "ms": 1.0}
        h = response(block, [20.0, 100.0, 5000.0])
        assert np.all(np.isfinite(h)), kind


def test_chain_multiplies_blocks():
    chain = ({"kind": "gain", "gain": 6.0}, {"kind": "peq", "f": 1000.0, "gain": 6.0, "q": 1.0})
    assert responses(chain, [1000.0])[0] == pytest.approx(response(chain[0], [1000.0])[0] * response(chain[1], [1000.0])[0])


def test_first_order_low_pass():
    h = _db(response({"kind": "lowpass", "f": 100.0, "order": 1}, [100.0, 1000.0]))
    assert h[0] == pytest.approx(-10.0 * math.log10(2.0), abs=1e-9)
    assert h[1] == pytest.approx(-10.0 * math.log10(101.0), abs=1e-9)


def test_butterworth_follows_its_definition():
    for order in FILTER_ORDERS:
        for f in (25.0, 50.0, 100.0, 200.0, 400.0):
            h = _db(response({"kind": "lowpass", "f": 100.0, "order": order}, [f]))
            assert h[0] == pytest.approx(-10.0 * math.log10(1.0 + (f / 100.0) ** (2 * order)), abs=1e-9)


def test_linkwitz_riley_is_butterworth_twice_over():
    for order in (2, 4, 6, 8):
        for f in (50.0, 100.0, 200.0):
            h = _db(response({"kind": "lowpass", "f": 100.0, "order": order, "type": "lr"}, [f]))
            single = -10.0 * math.log10(1.0 + (f / 100.0) ** order)
            assert h[0] == pytest.approx(2.0 * single, abs=1e-9)


def test_a_q_section_stands_at_its_q_at_the_cutoff():
    for q in (0.5, 1.0):
        h = _db(response({"kind": "lowpass", "f": 100.0, "order": 2, "type": "q", "q": q}, [100.0]))
        assert h[0] == pytest.approx(20.0 * math.log10(q), abs=1e-9)


def test_bessel_rolls_off_early_and_stoops_the_least():
    at_half = [abs(response({"kind": "lowpass", "f": 100.0, "order": 4, "type": kind}, [50.0])[0])
               for kind in ("bessel", "butter")]
    at_double = [abs(response({"kind": "lowpass", "f": 100.0, "order": 4, "type": kind}, [200.0])[0])
                 for kind in ("bessel", "butter")]
    assert at_half[0] < at_half[1]        # its passband droops the soonest
    assert at_double[0] > at_double[1]    # and its knee is the softest
    h = _db(response({"kind": "lowpass", "f": 100.0, "order": 4, "type": "bessel"}, [100.0]))
    assert h[0] == pytest.approx(-10.0 * math.log10(2.0), abs=1e-6)


def test_high_pass_is_the_low_pass_turned_round():
    down = abs(response({"kind": "lowpass", "f": 100.0, "order": 4, "type": "bessel"}, [200.0])[0])
    up = abs(response({"kind": "highpass", "f": 100.0, "order": 4, "type": "bessel"}, [50.0])[0])
    assert up == pytest.approx(down, abs=1e-12)
    assert _db(response({"kind": "highpass", "f": 100.0, "order": 4}, [100000.0]))[0] == pytest.approx(0.0, abs=1e-9)


def test_the_phase_of_a_first_order_filter():
    hp = response({"kind": "highpass", "f": 100.0, "order": 1}, [100.0])
    lp = response({"kind": "lowpass", "f": 100.0, "order": 1}, [100.0])
    assert np.angle(hp[0]) == pytest.approx(math.pi / 4.0)
    assert np.angle(lp[0]) == pytest.approx(-math.pi / 4.0)


def test_a_shelf_holds_its_gain_at_the_end_it_boosts():
    low = {"kind": "lowshelf", "f": 100.0, "gain": 6.0}
    high = {"kind": "highshelf", "f": 100.0, "gain": -4.0}
    assert _db(response(low, [1.0]))[0] == pytest.approx(6.0, abs=1e-6)
    assert _db(response(low, [1000000.0]))[0] == pytest.approx(0.0, abs=1e-6)
    assert _db(response(high, [1.0]))[0] == pytest.approx(0.0, abs=1e-6)
    assert _db(response(high, [1000000.0]))[0] == pytest.approx(-4.0, abs=1e-6)
    at_c = _db(response(low, [100.0]))[0]
    assert 0.0 < at_c < 6.0


def test_a_notch_follows_its_prototype_and_is_silent_at_its_frequency():
    for f in (25.0, 50.0, 100.0, 200.0, 400.0):
        s = f / 100.0
        want = abs(1.0 - s * s) / math.hypot(1.0 - s * s, s / 2.0)
        got = abs(response({"kind": "notch", "f": 100.0, "q": 2.0}, [f])[0])
        assert got == pytest.approx(want, abs=1e-12)
    assert abs(response({"kind": "notch", "f": 100.0, "q": 2.0}, [100.0])[0]) == pytest.approx(0.0, abs=1e-12)


def test_an_all_pass_moves_the_phase_and_nothing_else():
    f = np.array([1.0, 10.0, 100.0, 1000.0, 10000.0])
    h = response({"kind": "allpass", "f": 100.0, "q": 0.707}, f)
    assert np.abs(h) == pytest.approx(1.0, abs=1e-12)
    assert np.all(np.diff(np.unwrap(np.angle(h))) < 0.0)
    assert abs(np.angle(h[2])) == pytest.approx(math.pi, abs=1e-9)


def test_the_linkwitz_transform_replaces_the_box_poles():
    box = {"kind": "highpass", "f": 60.0, "order": 2, "type": "q", "q": 0.4}
    lt = {"kind": "lt", "f0": 60.0, "q0": 0.4, "f": 40.0, "q": 0.707}
    target = {"kind": "highpass", "f": 40.0, "order": 2, "type": "q", "q": 0.707}
    f = np.array([15.0, 30.0, 60.0, 120.0, 1000.0])
    assert responses([box, lt], f) == pytest.approx(response(target, f), abs=1e-9)
    # far above the box resonance the transform is flat, far below it is the
    # boost of (f0 / f)**2 it needs to hold the output down there
    assert _db(response(lt, [100000.0]))[0] == pytest.approx(0.0, abs=1e-4)
    assert _db(response(lt, [1e-3]))[0] == pytest.approx(20.0 * math.log10((60.0 / 40.0) ** 2), abs=1e-6)


def test_a_delay_and_a_polarity_flip_leave_the_amplitude_alone():
    f = np.array([10.0, 100.0, 500.0])
    delayed = response({"kind": "delay", "ms": 0.1}, f)
    assert np.abs(delayed) == pytest.approx(1.0, abs=1e-12)
    assert np.angle(delayed) == pytest.approx(-2.0 * np.pi * f * 1e-4, abs=1e-12)
    flipped = response({"kind": "polarity", "f": 100.0}, f)
    assert np.abs(flipped) == pytest.approx(1.0, abs=1e-12)
    assert np.all(np.abs(np.angle(flipped)) == pytest.approx(math.pi, abs=1e-12))
    assert responses([{"kind": "polarity"}, {"kind": "polarity"}], f) == pytest.approx(np.ones(f.shape))


def test_bad_filter_choices():
    for block in ({"kind": "lowpass", "f": 100.0, "type": "chebyshev"},
                  {"kind": "lowpass", "f": 100.0, "order": 3},
                  {"kind": "lowpass", "f": 100.0, "order": 1, "type": "lr"},
                  {"kind": "lowpass", "order": 2},
                  {"kind": "highpass", "f": 0.0, "order": 2},
                  {"kind": "peq", "gain": 3.0},
                  {"kind": "lowshelf", "gain": 3.0},
                  {"kind": "allpass", "q": 0.707},
                  {"kind": "lt", "f": 40.0, "q0": 0.4},
                  {"kind": "lt", "f0": 60.0}):
        with pytest.raises(ValueError):
            response(block, [100.0])


def test_the_biquads_are_the_cookbook_coefficients():
    for kind in ("lowpass", "highpass"):
        block = {"kind": kind, "f": 1000.0, "order": 2, "type": "q", "q": 1.1}
        _same(biquad(block), [_cookbook(kind, 1000.0, DEFAULT_FS, q=1.1)], 1e-12)
    for kind in ("peq", "lowshelf", "highshelf", "notch", "allpass"):
        for gain in (6.0, -9.0, 0.0):
            block = {"kind": kind, "f": 1000.0, "q": 1.1, "gain": gain}
            _same(biquad(block), [_cookbook(kind, 1000.0, DEFAULT_FS, q=1.1, gain=gain)], 1e-12)


def test_the_cookbook_q_makes_a_boost_and_a_cut_a_wire():
    chain = [{"kind": "peq", "f": 1000.0, "gain": 6.0, "q": 1.1},
             {"kind": "peq", "f": 1000.0, "gain": -6.0, "q": 1.1}]
    f = np.logspace(0.0, 4.0, 200)
    assert np.max(np.abs(_db(responses(chain, f)))) < 1e-9
    assert np.max(np.abs(_db(digital(chain, f)))) < 1e-9


def test_the_digital_filter_lands_on_the_design_at_its_frequency():
    blocks = [{"kind": "peq", "f": 1000.0, "gain": 6.0, "q": 1.0},
              {"kind": "lowshelf", "f": 200.0, "gain": 8.0},
              {"kind": "highshelf", "f": 4000.0, "gain": -6.0},
              {"kind": "notch", "f": 500.0, "q": 2.0},
              {"kind": "allpass", "f": 300.0, "q": 0.707},
              {"kind": "lt", "f0": 60.0, "q0": 0.4, "f": 40.0, "q": 0.707},
              {"kind": "lowpass", "f": 2000.0, "order": 4},
              {"kind": "highpass", "f": 80.0, "order": 4, "type": "lr"}]
    for block in blocks:
        f0 = float(block.get("f"))
        assert digital([block], [f0])[0] == pytest.approx(response(block, [f0])[0], abs=1e-9)


def test_a_high_order_filter_is_several_biquads():
    assert len(biquad({"kind": "lowpass", "f": 1000.0, "order": 4})) == 2
    assert len(biquad({"kind": "lowpass", "f": 1000.0, "order": 8, "type": "bessel"})) == 4
    first = biquad({"kind": "highpass", "f": 1000.0, "order": 1, "type": "q", "q": 0.5})[0]
    assert first[2] == 0.0 and first[4] == 0.0
    assert len(biquads([{"kind": "lowpass", "f": 1000.0, "order": 4},
                        {"kind": "highpass", "f": 80.0, "order": 4}])) == 4


def test_gain_and_polarity_are_biquads_a_delay_is_not():
    assert biquad({"kind": "gain", "gain": -6.0})[0] == pytest.approx((0.501187234, 0.0, 0.0, 0.0, 0.0))
    assert biquad({"kind": "polarity"})[0] == (-1.0, 0.0, 0.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        biquad({"kind": "delay", "ms": 2.0})
    f = np.array([100.0, 1000.0])
    assert digital([{"kind": "delay", "ms": 1.0}], f) == pytest.approx(
        response({"kind": "delay", "ms": 1.0}, f), abs=1e-12)


def test_a_block_that_does_not_fit_the_sample_rate_is_refused():
    for block, fs in (({"kind": "lowpass", "f": 30000.0, "order": 2}, 48000.0),
                      ({"kind": "peq", "f": 22050.0, "gain": 3.0}, 44100.0),
                      ({"kind": "lt", "f0": 60.0, "q0": 0.4, "f": 30000.0}, 48000.0),
                      ({"kind": "peq", "f": 1000.0, "gain": 3.0}, 0.0),
                      ({"kind": "lowpass", "f": 0.0, "order": 2}, 48000.0)):
        with pytest.raises(ValueError):
            biquad(block, fs)
    assert DEFAULT_FS in SAMPLE_RATES
    for fs in SAMPLE_RATES:
        biquad({"kind": "lowpass", "f": 20000.0, "order": 2}, fs)


def _written(text):
    """The biquad lines of an export as numbers."""
    out = []
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split(", ")
        assert parts[0].startswith("biquad")
        assert len(parts) == 6
        out.append(tuple(float(p.split("=")[1]) for p in parts[1:]))
    return out


def test_the_generic_export_round_trips():
    chain = [{"kind": "lowpass", "f": 2000.0, "order": 4},
             {"kind": "peq", "f": 1000.0, "gain": 6.0, "q": 1.0},
             {"kind": "lt", "f0": 60.0, "q0": 0.4, "f": 40.0, "q": 0.707}]
    _same(_written(export(chain, "generic")), biquads(chain))
    assert export(chain, "generic").startswith("# generic export at 48000 Hz")


def test_the_minidsp_export_flips_the_feedback_coefficients():
    chain = [{"kind": "lowpass", "f": 2000.0, "order": 2}, {"kind": "peq", "f": 1000.0, "gain": 6.0}]
    # miniDSP's advanced biquad box: one coefficient a line, a comma after every line but the last
    text = export(chain, "minidsp")
    mini_lines = text.splitlines()
    assert mini_lines[0] == "biquad1," and mini_lines[6] == "biquad2,"
    assert all(line.endswith(",") for line in mini_lines[:-1])
    assert mini_lines[-1].startswith("a2=") and not mini_lines[-1].endswith(",")
    assert "#" not in text
    bare = [line.rstrip(",") for line in mini_lines]
    flat = "\n".join(", ".join(bare[i:i + 6]) for i in range(0, len(bare), 6))
    for plain, mini in zip(_written(export(chain, "generic")), _written(flat)):
        assert plain[:3] == pytest.approx(mini[:3], abs=1e-9)
        assert plain[3] == pytest.approx(-mini[3], abs=1e-9)
        assert plain[4] == pytest.approx(-mini[4], abs=1e-9)
    assert export([{"kind": "delay", "ms": 1.5}], "minidsp").strip() == ""
    assert "# delay 1.5 ms, that is 72 samples" in export(
        [{"kind": "delay", "ms": 1.5}], "generic")


def test_the_apo_export_writes_the_native_filter_lines():
    lines = export([{"kind": "gain", "gain": -4.0},
                    {"kind": "peq", "f": 1000.0, "gain": 6.0, "q": 1.0},
                    {"kind": "lowshelf", "f": 150.0, "gain": 4.0},
                    {"kind": "highshelf", "f": 3000.0, "gain": -2.0},
                    {"kind": "notch", "f": 500.0, "q": 3.0},
                    {"kind": "allpass", "f": 300.0},
                    {"kind": "lowpass", "f": 2000.0, "order": 4, "type": "lr"},
                    {"kind": "delay", "ms": 1.5},
                    {"kind": "lt", "f0": 60.0, "q0": 0.4, "f": 40.0, "q": 0.707},
                    {"kind": "polarity"}], "apo")
    assert "Preamp: -4 dB" in lines
    assert "Filter: ON PK Fc 1000 Hz Gain 6 dB Q 1" in lines
    assert "Filter: ON LSC Fc 150 Hz Gain 4 dB Q 0.707" in lines
    assert "Filter: ON HSC Fc 3000 Hz Gain -2 dB Q 0.707" in lines
    assert "Filter: ON NO Fc 500 Hz Q 3" in lines
    assert "Filter: ON AP Fc 300 Hz Q 0.707" in lines
    assert "Delay: 1.5 ms" in lines
    assert lines.count("Filter: ON LPQ Fc 2000 Hz Q 0.707107") == 2
    assert lines.count("Filter: ON IIR Order 2 Coefficients") == 2


def test_an_empty_chain_still_exports_and_evaluates():
    assert biquads(()) == []
    assert digital((), [100.0])[0] == 1.0
    for fmt in ("generic", "apo"):
        assert export((), fmt).splitlines() == [f"# {fmt} export at 48000 Hz"]
    assert export((), "minidsp").strip() == ""
    with pytest.raises(ValueError):
        export([{"kind": "peq", "f": 100.0}], "rew")
    with pytest.raises(ValueError):
        export([{"kind": "peq", "f": 100.0}], "generic", -1.0)
    with pytest.raises(ValueError):
        export([{"kind": "nothing"}], "generic")


def test_a_block_that_cannot_be_worked_out_is_not_usable():
    for good in ({"kind": "peq", "f": 100.0, "gain": 3.0}, {"kind": "gain"},
                 {"kind": "lowpass", "f": 2000.0, "order": 4, "type": "bessel"},
                 {"kind": "lt", "f0": 60.0, "q0": 0.4, "f": 40.0},
                 {"kind": "delay", "ms": 1.5}, {"kind": "polarity"}):
        assert usable(good), good
    for bad in ({}, "no block at all", 7, {"kind": "hiss"}, {"kind": "peq"},
                {"kind": "lowpass", "f": 0.0}, {"kind": "lt", "f": 40.0},
                {"kind": "peq", "f": "wide"}, {"kind": "gain", "gain": float("nan")}):
        assert not usable(bad), bad
    assert responses((b for b in ({"kind": "peq"}, {"kind": "gain", "gain": 6.0})
                      if usable(b)), [100.0]) == pytest.approx([10.0 ** 0.3], rel=1e-12)
