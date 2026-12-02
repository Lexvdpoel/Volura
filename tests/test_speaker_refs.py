"""The reference designs of the speaker dialog: a dataclass and a JSON that forgives a lot.

A reference is a design the user keeps to draw behind the curves of the cabinet he is working
on. It lives as JSON in one setting, and a hand-edited setting may never crash the dialog: an
entry that is no object, one without a name, one without options and one whose visibility is a
word instead of a flag are dropped or read as they mean, and the string that is no JSON at all
gives no references rather than an exception.

Run with:  python -m pytest tests/test_speaker_refs.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest  # noqa: E402

from volura.speaker_refs import (MAX_REFERENCES, REFERENCE_COLORS, SETTING_REFS,  # noqa: E402
                                 Reference, from_json, reference_color, to_json)

OPTIONS = {"driver": "8PS21", "box": "sealed", "vb": 20.0, "fb": 0.0}


def test_the_setting_is_one_of_the_speaker_settings():
    assert SETTING_REFS.startswith("speaker_")


def test_a_reference_defaults_to_being_visible():
    ref = Reference("8PS21 - sealed - 20 l", OPTIONS)
    assert ref.visible is True
    assert ref.options == OPTIONS


def test_a_round_trip_gives_the_same_references_back():
    refs = [Reference("a", dict(OPTIONS)),
            Reference("b", dict(OPTIONS, box="vented", fb=35.0), visible=False)]
    back = from_json(to_json(refs))
    assert [(r.name, r.visible, r.options) for r in back] == \
        [(r.name, r.visible, r.options) for r in refs]


def test_an_empty_list_is_an_empty_json_and_back():
    assert to_json([]) == "[]"
    assert from_json("[]") == []
    assert to_json(None) == "[]"


def test_nothing_at_all_or_rubbish_gives_no_reference():
    for text in ("", "   ", "not json", '{"name": "a"}', "[1, 2, 3]", "null", "[]]", "42"):
        assert from_json(text) == [], text


def test_a_broken_entry_is_left_out_and_the_others_survive():
    text = ('[{"name": "good", "options": {"box": "sealed"}}, '
            '{"options": {"box": "sealed"}}, '
            '{"name": ""}, {"name": "no options"}, '
            '{"name": "options are a list", "options": [1, 2]}, '
            '{"name": "no dict at all"}, "just a word", '
            '{"name": "good again", "options": {"box": "vented"}}]')
    assert [r.name for r in from_json(text)] == ["good", "good again"]


def test_a_visibility_that_is_not_said_stays_visible():
    assert from_json('[{"name": "a", "options": {}}]')[0].visible is True
    assert from_json('[{"name": "a", "options": {}, "visible": false}]')[0].visible is False
    assert from_json('[{"name": "a", "options": {}, "visible": 1}]')[0].visible is True


def test_a_reference_that_is_no_reference_is_not_saved():
    assert to_json([Reference("a", OPTIONS), "a word", None, 4]) == \
        to_json([Reference("a", OPTIONS)])
    assert to_json([Reference("a", "no dict")]) == "[]"


def test_a_saved_option_dict_is_a_copy_of_its_own():
    ref = Reference("a", OPTIONS)
    text = to_json([ref])
    assert from_json(text)[0].options is not OPTIONS


def test_the_colours_are_six_and_read_in_both_themes():
    assert len(REFERENCE_COLORS) == MAX_REFERENCES == 6
    for colour in REFERENCE_COLORS:
        assert len(colour) == 7 and colour[0] == "#"
        rgb = [int(colour[i:i + 2], 16) for i in (1, 3, 5)]
        assert max(rgb) - min(rgb) >= 40 or min(rgb) >= 90, colour
        # bright or dark enough to see on white paper and on a dark list alike
        assert max(rgb) >= 110 and min(rgb) <= 200, colour


def test_the_colour_of_a_reference_cycles_over_six_places():
    assert [reference_color(i) for i in range(7)] == \
        list(REFERENCE_COLORS) + [REFERENCE_COLORS[0]]


def test_the_names_of_a_reference_stay_yours():
    ref = from_json(to_json([Reference("mijn ± kast", {"driver": "8PS21"})]))[0]
    assert ref.name == "mijn ± kast"
