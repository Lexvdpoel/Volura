"""The order in which a cabinet is put together.

``speaker_build`` says what to do when, and every claim of that order is checked here against
the panels of the cabinet itself and not against a list the module happened to answer: every
panel of ``speaker_box.design_panels`` is new in exactly one step, the front comes after the
damping, the drivers come last and only then, the exploded picture of the last step holds every
panel and moves every one of them clear of the middle of the box, and a finger-jointed box -
whose joints hold by themselves - is told to glue and never to screw.

Run with:  python -m pytest tests/test_speaker_build.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from volura import speaker_box as sb  # noqa: E402
from volura import speaker_build as sbld  # noqa: E402
from volura import speaker_kit as sk  # noqa: E402
from volura.i18n import tr  # noqa: E402
from volura.speaker_drivers import Driver  # noqa: E402

#: a 15" PA woofer with round numbers, as in test_speaker_kit
DRV = Driver(name="Test 15", brand="Tested", size_inch=15.0, fs=35.0, qts=0.35, qes=0.4,
             qms=4.7, vas=45.0, sd=800.0, xmax=6.0, re=6.0, le=0.6, pe=400.0, spl=0.0,
             cutout=383.0, frame=395.0, depth=150.0, bolts=8, bolt_circle=375.0, bolt_d=6.0)

VENTED = sb.Design(DRV, box="vented", alignment="manual", vb=60.0, fb=40.0, power=100.0)
SEALED = sb.Design(DRV, box="sealed", alignment="manual", vb=60.0)
FINGERS = sb.Design(DRV, box="vented", alignment="manual", vb=60.0, fb=40.0, power=100.0,
                    joints="fingers")


def index_of(items, name):
    """The index in `speaker_box.design_panels` of the panel that is called `name`."""
    return next(i for i, it in enumerate(items) if str(it["name"]) == name)


def step_of(steps, title):
    """Where the step that is called `title` stands in the order, and the step itself."""
    for at, step in enumerate(steps):
        if step["title"] == title:
            return at, step
    raise AssertionError(f"there is no step {title!r} in {[s['title'] for s in steps]}")


def box_centre(items) -> np.ndarray:
    """The middle of the box that every panel of `items` together spans, in mm."""
    pts = np.vstack([np.asarray(it["panel"].placed(), dtype=float) for it in items])
    return 0.5 * (pts.min(axis=0) + pts.max(axis=0))


def solid_centre(solid) -> np.ndarray:
    """The middle of the bounding box of a manifold3d solid, in mm."""
    box = np.asarray(solid.bounding_box(), dtype=float)
    return 0.5 * (box[:3] + box[3:])


@pytest.mark.parametrize("design", (VENTED, SEALED))
def test_every_panel_is_new_in_exactly_one_step(design):
    """The steps place the cabinet panel by panel: the panels of a step are those before it
    plus the ones it adds, and over the whole order every panel of the design is new once and
    only once - nothing is placed twice and nothing is left out."""
    items = sb.design_panels(design)
    steps = sbld.steps(design)
    assert [int(s["n"]) for s in steps] == list(range(1, len(steps) + 1))
    placed, new = [], []
    for step in steps:
        assert len(step["panels"]) == len(placed) + len(step["new"])
        assert step["panels"][:len(placed)] == placed
        placed = list(step["panels"])
        new += list(step["new"])
    assert sorted(new) == list(range(len(items)))
    assert sorted(placed) == list(range(len(items)))


@pytest.mark.parametrize("design", (VENTED, SEALED))
def test_the_front_comes_after_the_damping(design):
    """The damping goes in while the box is still open, so the front - the baffle - is put on
    after it, and the drivers only after the front."""
    items = sb.design_panels(design)
    steps = sbld.steps(design)
    front = index_of(items, "front")
    damp_at, damp = step_of(steps, tr("Damping and wiring"))
    front_at, front_step = step_of(steps, tr("Front (baffle)"))
    assert front not in damp["new"]
    assert front in front_step["new"]
    assert front_at > damp_at
    assert sb.damping(design)["text"] in damp["text"]


@pytest.mark.parametrize("design", (VENTED, SEALED))
def test_the_drivers_come_last_and_place_no_panel(design):
    """A driver is bolted in through its seat after the front is glued, never before, so the
    last step is the drivers and the terminal plate - and it adds no panel to the box."""
    steps = sbld.steps(design)
    last = steps[-1]
    assert last["title"] == tr("Drivers and terminals")
    assert last["new"] == []
    assert len(last["panels"]) == len(sb.design_panels(design))


@pytest.mark.parametrize("design", (VENTED, SEALED))
def test_the_exploded_picture_of_the_last_step_holds_the_whole_box(design):
    """The picture of the last step is the cabinet with every panel stood clear of the others:
    as many solids as panels, and every one of them farther from the middle of the box than it
    stood before, so that nothing is hidden behind anything."""
    items = sb.design_panels(design)
    steps = sbld.steps(design)
    solids = sbld.exploded(design, steps[-1]["n"])
    assert len(solids) == len(items)
    before = sb.cabinet_manifolds(design)
    centre = box_centre(items)
    for k, i in enumerate(steps[-1]["panels"]):
        solid, hint = solids[k]
        assert hint in ("new", "old")
        assert np.linalg.norm(solid_centre(solid) - centre) \
            > np.linalg.norm(solid_centre(before[i]) - centre)


@pytest.mark.parametrize("design", (VENTED, SEALED))
def test_a_step_that_is_not_there_raises(design):
    """A step number the design does not have is a mistake and says so, rather than drawing
    the wrong panels."""
    with pytest.raises(ValueError):
        sbld.exploded(design, 9999)


def test_the_panels_of_one_step_stand_clear_of_the_ones_before_it():
    """Every step shows the panels it adds in colour and the ones before it in grey: the step
    of the front adds the front and nothing else, and holds every panel placed up to then."""
    items = sb.design_panels(VENTED)
    steps = sbld.steps(VENTED)
    front_at, front = step_of(steps, tr("Front (baffle)"))
    assert front_at > 0
    assert [str(items[i]["name"]) for i in front["new"]] == ["front"]
    solids = sbld.exploded(VENTED, front["n"])
    assert len(solids) == len(front["panels"])
    assert [hint for _solid, hint in solids] == ["old"] * (len(solids) - 1) + ["new"]


def test_a_finger_jointed_box_is_glued_and_never_screwed():
    """The joints of a finger box hold by themselves, so its build order says glue and never
    mentions a screw: the screws of a butt joint are not wanted here."""
    steps = sbld.steps(FINGERS)
    assert FINGERS.joints == "fingers"
    assert sb.design_panels(FINGERS)
    for step in steps:
        assert "screw" not in str(step["text"]).lower(), step
        assert "screw" not in str(step["title"]).lower(), step
    assert "glue" in " ".join(str(step["text"]).lower() for step in steps)


def test_a_butt_box_is_told_to_screw_the_walls_together():
    """The other way round: a butt joint needs its screws, and the order says how many."""
    _at, sides = step_of(sbld.steps(VENTED), tr("Back and sides"))
    assert "screw" in sides["text"].lower()
    assert str(sk.screws(VENTED)) in sides["text"]


def test_a_kind_without_panels_gets_the_generic_order():
    """A horn, a bandpass box or a two-way top has no panels `speaker_box` indexes, so it gets
    the same order in the round and no picture, rather than nothing at all."""
    steps = sbld.steps(None)
    assert [s["title"] for s in steps] == [tr("Walls"), tr("Braces"), tr("Damping"),
                                           tr("Front"), tr("Top"), tr("Drivers")]
    assert all(s["panels"] == [] and s["new"] == [] for s in steps)
    assert sbld.exploded(None, 1) == []


def test_the_texts_of_the_steps_carry_the_numbers_of_the_design():
    """The order is no general recipe: it names the panels of this cut list, the amount of
    damping this box asks for and what is cut in its front."""
    items = sb.design_panels(VENTED)
    steps = sbld.steps(VENTED)
    assert str(items[index_of(items, "bottom")]["label"]) in steps[0]["text"]
    damp = step_of(steps, tr("Damping and wiring"))[1]
    assert sb.damping(VENTED)["text"] in damp["text"]
    front = step_of(steps, tr("Front (baffle)"))[1]
    note = str(items[index_of(items, "front")]["note"] or "")
    if note:
        assert note in front["text"]


def test_the_steps_as_text_are_numbered_with_a_blank_line_between():
    """What goes to the clipboard: the number, the title and the text of every step."""
    assert sbld.steps_text([]) == ""
    steps = sbld.steps(VENTED)
    text = sbld.steps_text(steps)
    blocks = text.split("\n\n")
    assert len(blocks) == len(steps)
    for block, step in zip(blocks, steps):
        lines = block.splitlines()
        assert lines[0] == f'{step["n"]}. {step["title"]}'
        assert lines[1:] == [str(step["text"])]
    assert not text.endswith("\n")