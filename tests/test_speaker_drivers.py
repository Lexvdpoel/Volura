"""The drivers a cabinet is designed with: complete data, and a JSON that forgives a lot.

``speaker_drivers`` holds the Thiele-Small data of the loudspeakers Volura knows and the
tolerant conversion of the drivers the user adds himself to and from the setting that stores
them. Two things matter here. The built-in list has to be complete enough to design a box
with: ``speaker_box`` needs Fs, Qts, Vas, Sd, Re, Xmax and the cutout of every driver, and a
Qts that does not follow from Qes and Qms quietly changes the alignment of the box. And a
hand-edited setting may never crash the dialog: a field that is no number falls back to its
default, an entry without a name is dropped, and a number with a comma as decimal separator -
what a Dutch keyboard gives - is read as a number. And a sheet that also gives Mms, Cms
and Bl has to agree with itself: what the datasheet says and what the rest of the data
amount to may not be far apart, because a wrong Vas is worth several decibels of box.

Run with:  python -m pytest tests/test_speaker_drivers.py
"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest  # noqa: E402

from volura.speaker_drivers import (KNOWN, Driver, compute_qts, derived_parameters,  # noqa: E402
                                    drivers_from_json, drivers_to_json, find_driver, holes_note,
                                    known_drivers, validate)

GOOD = Driver(name="Test 15", brand="Tested", size_inch=15.0, fs=35.0, qts=0.35, qes=0.4,
              qms=4.7, vas=45.0, sd=800.0, xmax=6.0, re=6.0, le=0.6, pe=400.0, spl=95.0,
              cutout=383.0, frame=395.0, depth=150.0, bolts=8, bolt_circle=375.0, bolt_d=6.0)

# the numbers a cabinet cannot be worked out without
NEEDED = ("fs", "qts", "vas", "sd", "re", "xmax", "cutout", "frame", "depth", "bolt_circle")

# the built-in sheets whose sensitivity the rest of their data do not support, with the
# decibels the sheet stands above (a positive number) or below what the data give. A PA sheet
# is often measured at 2.83 V instead of 1 W, which is some 2 dB, and the reference efficiency
# of a real driver is not exactly what the lumped model says; the check says so out loud and
# the summary of a cabinet does the same with a loose hand (``speaker_box.SENS_TOL``). These
# few sheets are the ones that are too far off to stay quiet about; nothing else may be.
SENSITIVITY_APART = {
    "12NLW9300": 3.88, "15LX60V2": 3.62, "8PR200": 3.61, "18HP1030": 3.32, "18XL1600": 3.27,
    "Sovereign 8-225": 4.03, "Colossus 18XB": 3.25, "Colossus Prime 18XS": 4.40,
    "10NT-65MB": 3.89, "12FT-76MB": 3.58, "Kappa-15A": 3.06,
    "PAW 38": -4.68, "DL18MT": -4.12,
    # a midbass sheet gives the level of its midrange, where a light cone climbs above the
    # piston model the parameters describe
    "8NT-65MB": 5.90,
}


def _complete(drv, **over):
    """A built-in driver with a few fields of the datasheet replaced."""
    return drv.__class__(**{**drv.to_dict(), **over})


def test_the_built_in_list_is_not_empty_and_has_no_duplicate_name():
    assert len(KNOWN) >= 10
    names = [d.name for d in KNOWN]
    assert len(set(names)) == len(names)


def test_every_built_in_driver_has_every_number_a_box_needs():
    for drv in KNOWN:
        for field in NEEDED:
            assert getattr(drv, field) > 0.0, f"{drv.name}: {field} is missing"
        assert drv.kind in ("sub", "woofer", "midbass"), f"{drv.name}: kind {drv.kind}"
        if drv.bolts == 0:          # the maker does not publish them: the builder is told
            assert holes_note(drv), f"{drv.name}: no bolt holes and nothing said about it"
        else:
            assert drv.bolt_d > 0.0, f"{drv.name}: no bolt circle to drill"
        assert drv.frame >= drv.cutout, f"{drv.name}: the frame is smaller than the cutout"
        assert drv.source, f"{drv.name}: where the numbers come from is not known"


def test_every_built_in_driver_passes_its_own_check():
    assert set(SENSITIVITY_APART) <= {drv.name for drv in KNOWN}
    for drv in KNOWN:
        problems = validate(drv)
        apart = SENSITIVITY_APART.get(drv.name)
        if apart is None:
            assert problems == [], f"{drv.name}: {problems}"
            continue
        assert len(problems) == 1 and "sensitivity" in problems[0], f"{drv.name}: {problems}"
        got = drv.spl - derived_parameters(drv).spl
        assert got == pytest.approx(apart, abs=0.06), f"{drv.name}: {got:+.2f} dB"


def test_qts_follows_from_qes_and_qms():
    assert compute_qts(0.4, 4.7) == pytest.approx(0.4 * 4.7 / 5.1)
    assert compute_qts(0.0, 4.7) == 0.0
    assert compute_qts(0.4, 0.0) == 0.0
    assert GOOD.qts_check == pytest.approx(compute_qts(GOOD.qes, GOOD.qms))


def test_a_driver_without_qts_gets_one_from_the_others():
    filled = Driver(name="X", qts=0.0, qes=0.4, qms=4.7).with_qts()
    assert filled.qts == pytest.approx(round(compute_qts(0.4, 4.7), 4))
    assert Driver(name="X", qts=0.42, qes=0.4, qms=4.7).with_qts().qts == 0.42
    assert Driver(name="X").with_qts().qts == 0.0


def test_the_label_names_the_driver_and_its_size():
    text = GOOD.label
    assert "Tested" in text and "Test 15" in text
    assert '15"' in text and "35" in text


def test_the_label_of_a_driver_without_a_brand_has_no_double_space():
    text = Driver(name="NoBrand", fs=40.0).label
    assert "  " not in text and "NoBrand" in text


def test_the_list_survives_a_round_trip_through_the_setting():
    text = drivers_to_json(known_drivers())
    back = drivers_from_json(text)
    assert [d.to_dict() for d in back] == [d.to_dict() for d in KNOWN]
    assert json.loads(text)[0].keys() == KNOWN[0].to_dict().keys()


@pytest.mark.parametrize("text", ("", "   ", "not json at all", "{]", '{"a": 1}', "null",
                                  "[]", "[1, 2, 3]", '[null, "text"]'))
def test_an_unusable_setting_gives_no_drivers(text):
    assert drivers_from_json(text) == []


def test_an_entry_without_a_name_is_dropped_and_the_rest_survives():
    got = drivers_from_json('[{"fs": 30}, {"name": "Goed", "fs": 30}, 7, []]')
    assert [d.name for d in got] == ["Goed"]
    assert got[0].fs == 30.0


@pytest.mark.parametrize("value,want", (("40,5", 40.5), (" 40.5 ", 40.5), ("40", 40.0),
                                        (40.5, 40.5), (40, 40.0)))
def test_a_number_with_a_comma_is_a_number(value, want):
    got = drivers_from_json(json.dumps([{"name": "X", "fs": value}]))
    assert got[0].fs == pytest.approx(want)


@pytest.mark.parametrize("value", ("waar", None, True, False, [1], {"a": 1}, ""))
def test_a_field_that_is_no_number_falls_back_without_losing_the_driver(value):
    got = drivers_from_json(json.dumps([{"name": "X", "fs": value, "vas": 45.0}]))
    assert len(got) == 1
    assert got[0].fs == 0.0
    assert got[0].vas == 45.0
    assert isinstance(got[0].bolts, int)


def test_a_missing_key_keeps_the_default_and_an_unknown_key_is_ignored():
    got = drivers_from_json(json.dumps([{"name": "X", "kleur": "rood"}]))[0]
    assert got.bolts == 8 and got.bolt_d == 6.0 and got.size_inch == 18.0
    assert got.kind == "sub" and got.displacement == 0.0


def test_a_kind_that_does_not_exist_becomes_the_default_kind():
    assert drivers_from_json(json.dumps([{"name": "X", "kind": "hoorn"}]))[0].kind == "sub"
    assert drivers_from_json(json.dumps([{"name": "X", "kind": "woofer"}]))[0].kind == "woofer"


def test_a_name_that_is_no_text_becomes_text():
    assert drivers_from_json(json.dumps([{"name": 123}]))[0].name == "123"
    assert drivers_from_json(json.dumps([{"name": None}])) == []


def test_validate_lists_everything_that_cannot_be_checked():
    warnings = validate(Driver())
    assert len(warnings) == 7                       # name, Fs, Vas, Sd, Re, Xmax, cutout
    assert all(isinstance(w, str) and w for w in warnings)


def test_validate_accepts_a_datasheet_that_only_gives_qts():
    only_qts = Driver(name="X", fs=30.0, qts=0.4, vas=40.0, sd=800.0, re=6.0, xmax=5.0,
                      cutout=350.0)
    warnings = validate(only_qts)
    assert len(warnings) == 1 and "Qts" in warnings[0]


def test_validate_computes_a_missing_qts_and_flags_one_that_is_far_off():
    computed = Driver(name="X", fs=30.0, qes=0.4, qms=4.0, vas=40.0, sd=800.0, re=6.0,
                      xmax=5.0, cutout=350.0)
    assert len(validate(computed)) == 1 and "Qts" in validate(computed)[0]
    off = Driver(name="X", fs=30.0, qts=0.9, qes=0.4, qms=4.0, vas=40.0, sd=800.0, re=6.0,
                 xmax=5.0, cutout=350.0)
    assert len(validate(off)) == 1 and "Qts" in validate(off)[0]
    near = Driver(name="X", fs=30.0, qts=0.37, qes=0.4, qms=4.0, vas=40.0, sd=800.0, re=6.0,
                  xmax=5.0, cutout=350.0)
    assert validate(near) == []                     # 1% apart is a datasheet rounding


def test_a_frame_smaller_than_the_cutout_is_reported():
    small = Driver(name="X", fs=30.0, qts=0.35, qes=0.4, qms=4.0, vas=40.0, sd=800.0,
                   re=6.0, xmax=5.0, cutout=383.0, frame=300.0)
    assert len(validate(small)) == 1


def test_the_derived_numbers_of_a_sheet_pass_the_check_they_are_checked_against():
    base = find_driver("12PS100")
    got = derived_parameters(base)
    assert got.cms > 0.0 and got.mms > 0.0 and got.bl > 0.0 and got.spl > 0.0
    filled = _complete(base, mms=got.mms, cms=got.cms, bl=got.bl, spl=got.spl)
    assert validate(filled) == []


def test_the_moving_mass_of_a_sheet_that_is_30_percent_off_is_reported():
    base = find_driver("12PS100")
    derived = derived_parameters(base)
    stiff = _complete(base, vas=base.vas * 1.3, mms=derived.mms)
    problems = validate(stiff)
    assert len(problems) == 1 and "Mms" in problems[0], problems
    assert derived_parameters(stiff).mms == pytest.approx(derived.mms / 1.3, rel=0.02)


def test_a_number_that_cannot_be_checked_from_the_rest_is_left_in_peace():
    base = find_driver("12PS100")
    blind = _complete(base, vas=0.0, cms=0.19, mms=derived_parameters(base).mms)
    assert not [w for w in validate(blind) if "Mms" in w or "Cms" in w]


def test_a_sensitivity_that_follows_from_the_data_is_left_alone():
    base = find_driver("12NLW9300")                 # the sheet that stands furthest off
    assert base.spl - derived_parameters(base).spl > 3.0
    honest = _complete(base, spl=round(derived_parameters(base).spl, 1))
    assert validate(honest) == []


def test_a_radiating_area_that_does_not_fit_the_size_of_the_driver_is_reported():
    small = _complete(find_driver("12PS100"), sd=200.0)      # a 6 inch cone on a 12 inch frame
    assert len(validate(small)) == 1 and "radiating area" in validate(small)[0]
    wide = _complete(find_driver("12PS100"), sd=1400.0)      # and a cone bigger than the frame
    assert len(validate(wide)) == 1 and "radiating area" in validate(wide)[0]


def test_a_driver_of_which_the_size_is_unknown_is_not_checked_on_its_cone():
    unknown = _complete(find_driver("12PS100"), size_inch=0.0, sd=200.0)
    assert not [w for w in validate(unknown) if "radiating area" in w]


def test_derived_parameters_need_the_data_they_stand_on():
    empty = derived_parameters(Driver())
    assert (empty.cms, empty.mms, empty.bl, empty.spl) == (0.0, 0.0, 0.0, 0.0)
    base = find_driver("12PS100")
    without_qes = derived_parameters(_complete(base, qes=0.0))
    assert without_qes.bl > 0.0                     # Qts is near enough for a high Qms
    assert without_qes.bl == pytest.approx(derived_parameters(base).bl, rel=0.15)


def test_mms_cms_and_bl_survive_the_setting():
    entry = [{"name": "X", "mms": 28.4, "cms": "0,19", "bl": 14.5}]
    got = drivers_from_json(json.dumps(entry))[0]
    assert got.mms == pytest.approx(28.4) and got.cms == pytest.approx(0.19)
    assert got.bl == pytest.approx(14.5)
    assert drivers_from_json(drivers_to_json([got]))[0].to_dict() == got.to_dict()
    assert Driver(name="X").mms == 0.0              # a sheet that does not give them


def test_the_volume_a_driver_takes_is_what_the_datasheet_gives():
    given = Driver(name="X", cutout=383.0, depth=150.0, displacement=3.5)
    assert given.volume_displaced == 3.5
    assert GOOD.volume_displaced > 0.0                     # no datasheet value: an estimate
    assert GOOD.volume_displaced < math.pi / 4.0 * GOOD.cutout ** 2 * GOOD.depth * 1e-6


@pytest.mark.parametrize("cutout,depth", ((383.0, 150.0), (195.0, 108.0), (50.0, 20.0)))
def test_without_a_datasheet_value_the_displacement_is_estimated_from_the_seat(cutout, depth):
    want = 0.4 * math.pi / 4.0 * (cutout / 1000.0) ** 2 * (depth / 1000.0) * 1000.0
    assert Driver(name="X", cutout=cutout, depth=depth).volume_displaced == pytest.approx(want)


@pytest.mark.parametrize("cutout,depth", ((0.0, 150.0), (383.0, 0.0), (0.0, 0.0), (-5.0, 90.0)))
def test_a_driver_of_which_the_size_is_unknown_displaces_nothing(cutout, depth):
    assert Driver(name="X", cutout=cutout, depth=depth).volume_displaced == 0.0


@pytest.mark.parametrize("drv", KNOWN, ids=lambda d: d.name)
def test_find_driver_finds_every_built_in_driver_by_name(drv):
    assert find_driver(drv.name).to_dict() == drv.to_dict()


def test_find_driver_is_exact_and_returns_a_copy():
    assert find_driver("18lw2400") is None
    assert find_driver("") is None
    assert find_driver("er is er zo een niet") is None
    got = find_driver(KNOWN[0].name)
    got.fs = 1.0
    got.name = "omgeschreven"
    assert KNOWN[0].fs != 1.0 and KNOWN[0].name != "omgeschreven"


def test_find_driver_also_looks_in_the_drivers_of_the_user():
    mine = Driver(name="Mijn 12", brand="Zelf", fs=45.0)
    assert find_driver("Mijn 12") is None
    found = find_driver("Mijn 12", extra=[mine])
    assert found is not None and found.brand == "Zelf" and found.fs == 45.0
    assert found is not mine
    assert find_driver(KNOWN[0].name, extra=[mine]).name == KNOWN[0].name


def test_known_drivers_are_copies_of_the_list():
    got = known_drivers()
    assert [d.to_dict() for d in got] == [d.to_dict() for d in KNOWN]
    got[0].name = "hernoemd"
    got.append(Driver(name="extra"))
    assert KNOWN[0].name != "hernoemd"
    assert len(known_drivers()) == len(KNOWN)


def test_a_driver_without_published_holes_gets_only_its_cutout_and_a_note():
    """Eminence and JBL do not publish their screw holes: no holes on the baffle, and every
    kind of cabinet tells the builder to mark and drill them by hand."""
    from volura import speaker_box as sb
    from volura import speaker_horn as sh
    from volura import speaker_top as st
    drv = find_driver("Kappa-15A")
    assert drv.brand == "Eminence" and drv.bolts == 0
    note = holes_note(drv)
    assert "Kappa-15A" in note and holes_note(find_driver("15PS100")) == ""
    box = sb.Design(drv, box="vented", alignment="flat", power=100.0)
    assert note in sb.warnings(box)
    with_bolts = sb.Design(find_driver("15PS100"), box="vented", alignment="flat", power=100.0)
    assert note not in sb.warnings(with_bolts)

    def loops(design):
        return sum(len(it["holes"]) for it in sb.design_panels(design))
    # the driver with bolts has its cutout plus one loop per bolt more than without
    bolted = sb.Design(drv.__class__(**{**drv.to_dict(), "bolts": 8, "bolt_d": 6.5}),
                       box="vented", alignment="flat", power=100.0)
    assert loops(bolted) == loops(box) + 8
    small = find_driver("Beta-8A")
    horn = sh.resolved(sh.clamp(sh.Design(small, horn="front", fc=40.0, size=40.0, power=200.0)))
    assert holes_note(small) in sh.warnings(horn)
    top = st.Design(find_driver("Delta-12A"), st.default_cd(), box="vented")
    assert holes_note(find_driver("Delta-12A")) in st.warnings(top)
