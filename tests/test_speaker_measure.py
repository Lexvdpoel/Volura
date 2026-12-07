"""Reading, cleaning and writing the measured curves of a driver: the FRD and the ZMA.

``speaker_top`` replaces its model by these curves, so what they are has to be settled here, once:
which characters sit between two numbers, which rows are a comment, what a curve without a phase
means and how far a curve may be trusted outside the band the microphone saw. Every one of the
programs that writes an FRD has its own idea about the first lines and the decimal point, so the
tests below feed the reader the same measurement written five ways and ask for the same curve back.
The writers are the other way round: one shape, which those programs must all read.

Run with:  python -m pytest tests/test_speaker_measure.py
"""
import math

import numpy as np
import pytest

from volura import speaker_measure as sm

ROWS = [(100.0, 86.0, -12.0), (1000.0, 88.0, 0.0), (10000.0, 82.0, 24.0),
        (20000.0, 70.0, 60.0), (50.0, 80.0, -40.0), (500.0, 87.5, -4.0)]


def _frd_text(sep=" ", comma=False, header=True):
    """The same measurement written the way several programs write it."""
    lines = ["* VituixCAD", "# on-axis SPL at 1 m"] if header else []
    for f, db, ph in ROWS:
        numbers = [f, db, ph] if comma else [f, db, ph]
        row = sep.join(f"{value:.4f}".replace(".", ",") if comma else f"{value:.4f}"
                       for value in numbers)
        lines.append(row)
    return "\n".join(lines) + "\n"


def _zma_text(sep=" ", comma=False):
    lines = ["freq\tohm\tphase" if sep == "\t" else "# header"]
    for f, ohm in [(100.0, 9.5), (60.0, 6.2), (1000.0, 8.1), (40.0, 30.0),
                   (4000.0, 14.0), (200.0, 7.0)]:
        if comma:
            lines.append(sep.join(f"{value:.3f}".replace(".", ",")
                                  for value in (f, ohm, -8.0)))
        else:
            lines.append(sep.join(f"{value:.3f}" for value in (f, ohm, -8.0)))
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
#  reading
# --------------------------------------------------------------------------

def test_a_plain_frd_with_comments():
    curve = sm.read_frd(_frd_text())
    assert curve["f"] == pytest.approx([50.0, 100.0, 500.0, 1000.0, 10000.0, 20000.0])
    assert curve["db"][1] == pytest.approx(86.0)
    assert curve["phase_deg"][0] == pytest.approx(-40.0)


def test_tabs_and_a_decimal_comma():
    curve = sm.read_frd(_frd_text(sep="\t", comma=True))
    assert curve["db"][2] == pytest.approx(87.5)
    assert curve["f"][0] == pytest.approx(50.0)


def test_semicolons_and_commas_between_the_numbers():
    assert sm.read_frd(_frd_text(sep=";")).get("db") == sm.read_frd(_frd_text()).get("db")
    assert sm.read_frd(_frd_text(sep=",", comma=False))["db"][3] == pytest.approx(88.0)


def test_rows_that_are_not_the_curve_are_skipped():
    text = ("# a header\n"
            "1000\n"
            "100 86.0 -12.0 0.5\n"
            "not a row\n"
            "1000 inf 0\n"
            "1000 nan 0\n"
            + _frd_text(header=False))
    assert sm.read_frd(text)["f"] == pytest.approx(sm.read_frd(_frd_text())["f"])


def test_a_byte_order_mark_and_windows_lines():
    curve = sm.read_frd("\ufeff" + _frd_text().replace("\n", "\r\n"))
    assert curve["f"][0] == pytest.approx(50.0)


def test_a_curve_comes_sorted_and_without_duplicates():
    curve = sm.read_frd("1000 86 0\n1000 99 0\n-5 10 0\n0 11 0\n" + _frd_text(header=False))
    assert curve["f"] == pytest.approx([50.0, 100.0, 500.0, 1000.0, 10000.0, 20000.0])
    assert curve["db"][3] == pytest.approx(86.0)          # the first of the three rows wins


def test_a_file_without_a_phase_keeps_none():
    text = "\n".join(f"{f:.1f} {db:.1f}" for f, db, _p in ROWS)
    assert sm.read_frd(text)["phase_deg"] is None


def test_a_zma_holds_ohm():
    curve = sm.read_zma(_zma_text())
    assert "ohm" in curve and "db" not in curve
    assert curve["f"][0] == pytest.approx(40.0)
    assert curve["ohm"][0] == pytest.approx(30.0)
    assert curve["phase_deg"][0] == pytest.approx(-8.0)


def test_a_zma_from_a_path_carries_its_name(tmp_path):
    path = tmp_path / "woofer.frd"
    path.write_text(_frd_text(), encoding="utf-8")
    assert sm.read_frd(path)["name"] == "woofer.frd"
    assert sm.read_frd(str(path))["name"] == "woofer.frd"
    assert "name" not in sm.read_frd(_frd_text())


def test_a_file_that_is_not_a_curve_says_so(tmp_path):
    with pytest.raises(ValueError) as gone:
        sm.read_frd("hello\nworld\n")
    assert "hello" not in str(gone.value)
    assert str(gone.value)                                     # a message with the file in it

    path = tmp_path / "broken.frd"
    path.write_text("hello\nworld\n", encoding="utf-8")
    with pytest.raises(ValueError, match="broken.frd"):
        sm.read_frd(path)

    short = tmp_path / "short.frd"
    short.write_text("100 86 0\n200 86 0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="short.frd"):
        sm.read_frd(short)

    with pytest.raises(ValueError, match=str(sm.MIN_ROWS)):
        sm.read_frd("100 86 0\n200 86 0\n")


def test_a_phase_on_half_a_file_is_refused():
    text = "100 86 -12\n200 86 -8\n300 86\n400 86 -4\n500 86 -2\n600 86 0\n"
    with pytest.raises(ValueError, match="phase"):
        sm.read_frd(text)


def test_a_long_file_survives():
    rows = "\n".join(f"{10.0 * 10 ** (i / 400.0):.4f} {88.0 - i / 4000.0:.4f} "
                     f"{-i / 200.0:.4f}" for i in range(20000))
    curve = sm.read_frd(rows)
    assert len(curve["f"]) == 20000 and len(curve["phase_deg"]) == 20000


# --------------------------------------------------------------------------
#  a curve that came from somewhere else than a file
# --------------------------------------------------------------------------

def test_normalize_keeps_what_it_can_and_refuses_the_rest():
    good = sm.read_frd(_frd_text())
    assert sm.normalize(good) == good
    assert sm.normalize({"f": good["f"], "db": good["db"]})["phase_deg"] is None
    assert sm.normalize({"f": good["f"], "ohm": good["db"], "phase_deg": None,
                         "name": "Own"})["name"] == "Own"
    assert sm.normalize(None) == {}
    assert sm.normalize(good["f"]) == {}
    assert sm.normalize({"f": good["f"]}) == {}
    assert sm.normalize({"f": good["f"], "mohm": good["db"]}) == {}
    assert sm.normalize({"f": good["f"][:-1], "db": good["db"], "phase_deg": None}) == {}
    assert sm.normalize({"f": good["f"], "db": good["db"],
                         "phase_deg": good["phase_deg"][:-1]}) == {}
    assert sm.normalize({"f": good["f"][:3], "db": good["db"][:3]}) == {}
    broken = dict(good)
    broken["db"] = list(good["db"])
    broken["db"][2] = float("nan")
    assert len(sm.normalize(broken)["db"]) == len(good["db"]) - 1


def test_is_curve_only_wavesthrough_a_curve_that_needs_no_work():
    good = sm.read_frd(_frd_text())
    assert sm.is_curve(good, "db") and not sm.is_curve(good, "ohm")
    zma = sm.read_zma(_zma_text())
    assert sm.is_curve(zma, "ohm") and not sm.is_curve(zma, "db")
    assert sm.is_curve({"f": zma["f"], "ohm": zma["ohm"], "phase_deg": None}, "ohm")
    assert not sm.is_curve(good["f"], "db")
    assert not sm.is_curve({}, "db")
    assert not sm.is_curve(None, "db")
    assert not sm.is_curve({"f": good["f"], "db": good["db"], "phase_deg": None}, "db")
    assert not sm.is_curve({"f": good["f"][::-1], "db": good["db"],
                            "phase_deg": good["phase_deg"]}, "db")
    assert not sm.is_curve({"f": good["f"], "db": good["db"],
                            "phase_deg": good["phase_deg"], "extra": 1}, "db")
    assert not sm.is_curve({"f": good["f"][:3], "db": good["db"][:3],
                            "phase_deg": good["phase_deg"][:3]}, "db")
    assert not sm.is_curve({"f": good["f"], "db": good["db"] + [0.0],
                            "phase_deg": good["phase_deg"]}, "db")
    # what it waves away still comes through the door of normalize
    assert sm.normalize({"f": good["f"], "db": good["db"], "phase_deg": None})


# --------------------------------------------------------------------------
#  a curve in a setting
# --------------------------------------------------------------------------

def test_a_curve_survives_json():
    for curve in (sm.read_frd(_frd_text()), sm.read_zma(_zma_text()),
                  {"f": [1.0, 2.0, 3.0, 4.0, 5.0], "db": [1.0, 2.0, 3.0, 4.0, 5.0],
                   "phase_deg": None}):
        text = sm.curve_to_json(curve)
        back = sm.curve_from_json(text)
        assert back["f"] == pytest.approx(curve["f"])
        assert back[sm.value_key(curve)] == pytest.approx(curve[sm.value_key(curve)])
        assert back["phase_deg"] == curve.get("phase_deg")
    assert sm.curve_to_json({}) == "" and sm.curve_to_json(None) == ""
    assert sm.curve_from_json("") == {} and sm.curve_from_json("{not json") == {}
    assert sm.curve_from_json("[1, 2]") == {}
    assert sm.curve_from_json(sm.curve_to_json(dict(sm.read_frd(_frd_text()),
                                                    name="Own cd")))["name"] == "Own cd"


def test_json_of_a_curve_is_short():
    text = sm.curve_to_json({"f": [100.0 + i for i in range(200)], "db": [88.0] * 200,
                             "phase_deg": None})
    assert " " not in text and text.startswith('{"f":[')
    assert len(text) < 200 * 24


# --------------------------------------------------------------------------
#  writing
# --------------------------------------------------------------------------

def test_a_written_frd_is_a_frd_again(tmp_path):
    curve = sm.read_frd(_frd_text())
    path = sm.write_frd(tmp_path / "own.frd", curve["f"], curve["db"], curve["phase_deg"])
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("# Volura") and "on-axis SPL" in lines[1]
    assert lines[2] == "# freq\tdB\tphase"
    again = sm.read_frd(path)
    assert again["f"] == pytest.approx(curve["f"])
    assert again["db"] == pytest.approx(curve["db"], abs=1e-5)
    assert again["phase_deg"] == pytest.approx(curve["phase_deg"], abs=1e-5)


def test_a_written_file_without_a_phase_has_two_columns(tmp_path):
    path = sm.write_zma(tmp_path / "own.zma", [40.0, 100.0, 1000.0, 4000.0, 20000.0],
                        [30.0, 9.5, 8.1, 14.0, 20.0])
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[2] == "# freq\tohm"
    assert all(len(line.split("\t")) == 2 for line in lines[3:])
    assert "input impedance" in lines[1]
    assert sm.read_zma(path)["phase_deg"] is None


def test_a_curve_that_does_not_line_up_is_refused():
    with pytest.raises(ValueError):
        sm.write_frd("never-written.frd", [1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        sm.write_zma("never-written.zma", [1.0, 2.0, 3.0], [1.0, 2.0], [0.0, 1.0])


# --------------------------------------------------------------------------
#  the phase of a magnitude, and the curve on the grid of Volura
# --------------------------------------------------------------------------

def _lowpass(f, f0=1000.0):
    return -10.0 * np.log10(1.0 + (np.asarray(f) / f0) ** 2)


def test_a_flat_level_has_no_phase():
    f = np.geomspace(20.0, 20000.0, 200)
    assert np.max(np.abs(sm.minimum_phase_deg([88.0] * f.size, f))) < 1e-6


def test_the_phase_of_a_minimum_phase_lowpass():
    f = np.geomspace(20.0, 20000.0, 600)
    ph = sm.minimum_phase_deg(_lowpass(f), f)
    at = lambda want: ph[int(np.argmin(np.abs(f - want)))]
    assert at(1000.0) == pytest.approx(-45.0, abs=3.0)
    assert at(60.0) == pytest.approx(0.0, abs=6.0)
    assert at(16000.0) == pytest.approx(-90.0, abs=8.0)
    assert np.all(np.diff(ph) <= 1e-9)                       # it only gets worse with frequency


def test_the_phase_of_a_minimum_phase_highpass():
    """A 2nd-order highpass: two poles at f0 whose phase is 180 - 2 atan(f/f0) degrees; the
    reconstruction of the phase from the level alone has to hold that inside the band."""
    f = np.geomspace(200.0, 20000.0, 600)
    f0 = 2000.0
    x = f / f0
    db = 40.0 * np.log10(x) - 20.0 * np.log10(1.0 + x * x)
    got = sm.minimum_phase_deg(db, f)
    true = 180.0 - 2.0 * np.degrees(np.arctan(x))
    err = np.abs((got - true + 180.0) % 360.0 - 180.0)       # the two may differ by whole turns
    inside = (f >= f0 / 2.0) & (f <= 2.0 * f0)
    assert np.max(err[inside]) < 5.0
    assert got[int(np.argmin(np.abs(f - f0)))] == pytest.approx(90.0, abs=5.0)


def test_with_phase_fills_only_a_level_without_one():
    curve = sm.read_frd(_frd_text())
    assert sm.with_phase(curve) == curve
    zma = sm.read_zma(_zma_text())
    assert sm.with_phase(zma) == zma
    f = np.geomspace(20.0, 20000.0, 300)
    plain = {"f": list(f), "db": list(_lowpass(f)), "phase_deg": None}
    filled = sm.with_phase(plain)
    assert len(filled["phase_deg"]) == len(plain["f"])
    at_f0 = int(np.argmin(np.abs(f - 1000.0)))            # one pole: -45 degrees at f0
    assert filled["phase_deg"][at_f0] == pytest.approx(-45.0, abs=3.0)
    assert sm.with_phase({}) == {}


def test_complex_of_interpolates_in_db_and_masks_the_band():
    curve = {"f": [50.0, 100.0, 1000.0, 10000.0, 20000.0],
             "db": [80.0, 80.0, 90.0, 70.0, 70.0], "phase_deg": None}
    got, mask = sm.complex_of(curve, [30.0, 100.0, 316.22776601683796, 1000.0, 99999.0])
    assert list(mask) == [False, True, True, True, False]
    assert 20.0 * np.log10(abs(got[2])) == pytest.approx(85.0, abs=1e-6)
    assert abs(got[0]) == pytest.approx(10.0 ** (80.0 / 20.0))   # held flat outside
    assert abs(got[4]) == pytest.approx(10.0 ** (70.0 / 20.0))


def test_complex_of_takes_a_phase_as_it_is_written():
    mid = math.sqrt(100.0 * 1000.0)
    curve = {"f": [100.0, mid, 1000.0, math.sqrt(1000.0 * 10000.0), 10000.0],
             "db": [90.0] * 5, "phase_deg": [-90.0, -45.0, 0.0, 45.0, 90.0]}
    got, _mask = sm.complex_of(curve, [mid])
    assert abs(got[0]) == pytest.approx(10.0 ** (90.0 / 20.0))
    assert math.degrees(np.angle(got[0])) == pytest.approx(-45.0, abs=1e-6)


def test_complex_of_unwraps_a_phase_that_runs_past_a_turn():
    curve = {"f": [100.0, 316.22776601683796, 1000.0, 3162.2776601683796, 10000.0],
             "db": [0.0] * 5, "phase_deg": [170.0, 172.5, 180.0, -172.5, -170.0]}
    got, _mask = sm.complex_of(curve, [1000.0])
    assert got[0].real < 0.0 and abs(got[0].imag) < 0.09


def test_a_zma_without_a_phase_is_a_resistance():
    curve = {"f": [40.0, 100.0, 1000.0, 4000.0, 20000.0],
             "ohm": [30.0, 9.5, 8.1, 14.0, 20.0], "phase_deg": None}
    got, _mask = sm.complex_of(curve, [100.0, 1000.0])
    assert got[0].imag == pytest.approx(0.0, abs=1e-12)
    assert got[0].real == pytest.approx(9.5)


def test_no_curve_is_unity_everywhere_and_measured_nowhere():
    got, mask = sm.complex_of({}, [100.0, 1000.0])
    assert np.allclose(np.abs(got), 1.0) and not mask.any()
    got, mask = sm.complex_of({"f": [1.0], "db": [1.0], "phase_deg": None}, [100.0])
    assert np.allclose(np.abs(got), 1.0) and not mask.any()
