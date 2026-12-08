"""The build order of a cabinet: the numbered steps and the exploded picture of them.

``speaker_box`` says what to cut and ``speaker_kit`` what to buy; this says in which order it
is put together. The order of a box is fixed: the bottom first, then the back and the two
sides squared by their diagonals, then the braces and the panels of the port duct while the
box is still open, the damping and the wiring, the baffle, the lid, and the drivers and the
terminal plate last - a driver is bolted in through its seat after the front is glued, never
before. Butt joints are glued and screwed; a finger-jointed box (``joints`` "fingers") is
glued in the same order, the joints holding by themselves.

``steps(design)`` answers one dict per step: ``{"n", "title", "text", "panels", "new"}``,
where ``panels`` are the indices into ``speaker_box.design_panels(design)`` of every panel
placed up to and including this step and ``new`` the ones this step adds to them. The texts
are short and practical and carry the numbers of the design: the panel names of the cut
list, the screw count of ``speaker_kit`` and the amount of the damping.
``exploded(design, step_n, gap)`` answers the panels placed up to and including that step as
manifold3d solids, each moved outward from the middle of the box along its own normal by
``gap`` millimetres, tagged ``"new"`` or ``"old"`` for the colours of the exploded picture
of the dialog.

Kinds that ``speaker_box.design_panels`` does not handle the same way - a horn, a bandpass
box or a two-way top - have no panels to index here, so ``steps`` gives them a simpler
generic order (all walls, braces, damping, front, top, drivers) rather than nothing, and
``exploded`` has no solids to explode for them and answers an empty list.

Run with:  python -m pytest tests/test_speaker_build.py
"""
import numpy as np

from . import speaker_box as sb
from . import speaker_kit as sk
from .i18n import tr

#: mm, how far exploded() moves every panel along its own normal
GAP_MM = 60.0


def _world_points(panel) -> np.ndarray:
    """The outline of `panel` in the coordinates of the box, (n, 3)."""
    return np.asarray(panel.placed(), dtype=float)


def _panel_centre(panel) -> np.ndarray:
    """The middle of the flat of `panel`, in the coordinates of the box."""
    return _world_points(panel).mean(axis=0)


def _box_centre(items) -> np.ndarray:
    """The middle of the box that all the panels of `items` together span."""
    lo = np.full(3, np.inf)
    hi = np.full(3, -np.inf)
    for it in items:
        pts = _world_points(it["panel"])
        lo = np.minimum(lo, pts.min(axis=0))
        hi = np.maximum(hi, pts.max(axis=0))
    return 0.5 * (lo + hi)


def _names(items, indices) -> str:
    """The labels of the cut list of the panels at `indices`, for a sentence."""
    return ", ".join(str(items[i]["label"]) for i in indices)


def _generic_steps() -> list:
    """The build order of a kind `speaker_box.design_panels` does not index - a horn, a
    bandpass box or a top: the same order in the round, without panel indices and without
    the numbers that come from a design of six walls."""
    return [
        {"n": 1, "title": tr("Walls"),
         "text": tr("Close the walls of the cabinet, glue and screw every joint, and check "
                    "the two diagonals before the glue sets."),
         "panels": [], "new": []},
        {"n": 2, "title": tr("Braces"),
         "text": tr("Glue and screw in the braces and any inner boards while the cabinet is "
                    "still open."),
         "panels": [], "new": []},
        {"n": 3, "title": tr("Damping"),
         "text": tr("Damp the walls - a lining of felt or foam, or loose fill where this "
                    "kind asks for it - before the front goes on."),
         "panels": [], "new": []},
        {"n": 4, "title": tr("Front"),
         "text": tr("Glue and screw the front on; the drivers are mounted after it."),
         "panels": [], "new": []},
        {"n": 5, "title": tr("Top"),
         "text": tr("Close the top of the cabinet, glued or screwed as this kind asks for "
                    "it."),
         "panels": [], "new": []},
        {"n": 6, "title": tr("Drivers"),
         "text": tr("Mount the drivers through their holes in the front and wire them to "
                    "the terminal plate, in phase."),
         "panels": [], "new": []},
    ]


def steps(design) -> list:
    """The build order of this cabinet, one dict per step, in the order it is built.

    Each step is ``{"n", "title", "text", "panels", "new"}``: ``panels`` the indices into
    ``speaker_box.design_panels(design)`` of every panel placed up to and including this
    step, ``new`` the indices of the panels this step adds. Every panel of the design is
    new in exactly one step. The step with the braces, the port duct and the isobaric
    plates is left out when the design has none of them; the damping step carries the
    amount ``speaker_box.damping`` asks for; and the drivers come last, through their
    seats in the front, after it is glued. A kind without panels to index (a horn, a
    bandpass box, a top) gets the generic order of `_generic_steps` instead.
    """
    if not isinstance(design, sb.Design):
        return _generic_steps()
    items = sb.design_panels(design)
    fingers = design.joints == "fingers"
    at = {}
    for i, it in enumerate(items):
        at.setdefault(str(it["name"]), []).append(i)
    wall = {key: at[key][0] for key in sb.PANELS if key in at}
    inner = sorted(i for i, it in enumerate(items) if str(it["name"]) not in sb.PANELS)

    out = []

    def add(title, text, new):
        placed = out[-1]["panels"] if out else []
        out.append({"n": len(out) + 1, "title": title, "text": text,
                    "panels": placed + list(new), "new": list(new)})

    bottom = _names(items, [wall["bottom"]])
    add(tr("Bottom"),
        tr("Lay the {name} of the cut list flat on the bench: every other panel is placed "
           "against it.").format(name=bottom),
        [wall["bottom"]])

    sides = _names(items, [wall["left"], wall["right"]])
    back = _names(items, [wall["back"]])
    if fingers:
        add(tr("Back and sides"),
            tr("Push the fingers of the {sides} and the {back} into the {bottom} and glue: "
               "the joints hold by themselves. Before the glue sets, measure the two "
               "diagonals of the box - equal diagonals are what makes it square.").format(
                   sides=sides, back=back, bottom=bottom),
            [wall["back"], wall["left"], wall["right"]])
    else:
        add(tr("Back and sides"),
            tr("Stand the {sides} and the {back} on the {bottom} and glue and screw them "
               "to it: one screw every {step} mm along every edge, about {n} screws for "
               "the whole box. Before the glue sets, measure the two diagonals of the box - "
               "equal diagonals are what makes it square.").format(
                   sides=sides, back=back, bottom=bottom, step=f"{sk.SCREW_STEP:g}",
                   n=sk.screws(design)),
            [wall["back"], wall["left"], wall["right"]])

    if inner:
        add(tr("Inside the box"),
            (tr("Glue in the {names} now, while the box is still open: the braces keep the "
                "walls quiet, the port panels close the duct and the plates carry the "
                "second drivers of an isobaric pair.").format(names=_names(items, inner))
             if fingers else
             tr("Glue and screw in the {names} now, while the box is still open: the braces "
                "keep the walls quiet, the port panels close the duct and the plates carry "
                "the second drivers of an isobaric pair.").format(
                    names=_names(items, inner))),
            inner)

    damp = sb.damping(design)["text"]
    add(tr("Damping and wiring"),
        tr("Damping first: {damp}. Now, while the box is open, run the wires from the "
           "opening of the terminal plate in the {back} into the box; they are wired to "
           "the drivers in the last step.").format(damp=damp, back=back),
        [])

    note = str(items[wall["front"]]["note"] or "")
    cut = (tr(" What is cut in it: {note}.").format(note=note) if note else "")
    if fingers:
        add(tr("Front (baffle)"),
            tr("Glue the {front} on: the drivers are bolted in through their seats in the "
               "last step, after the box is closed.{cut}").format(
                   front=_names(items, [wall["front"]]), cut=cut),
            [wall["front"]])
    else:
        add(tr("Front (baffle)"),
            tr("Glue and screw the {front} on: the drivers are bolted in through their "
               "seats in the last step, after the box is closed.{cut}").format(
                   front=_names(items, [wall["front"]]), cut=cut),
            [wall["front"]])

    lid = _names(items, [wall["lid"]])
    if fingers:
        add(tr("Lid"),
            tr("Drop the fixed {lid} into the top edges of the walls and glue it: a finger "
               "box has no removable lid.").format(lid=lid),
            [wall["lid"]])
    else:
        add(tr("Lid"),
            tr("Glue and screw the {lid} on: the design has no removable lid, so it is "
               "fixed like the rest of the box.").format(lid=lid),
            [wall["lid"]])

    # `cones` is already the number of drivers that sit in the cabinet: an isobaric pair has
    # two cones to every pair of the count, so the count is not multiplied in again here
    cones = max(1, int(getattr(design, "cones", 1) or 1))
    add(tr("Drivers and terminals"),
        tr("Bolt the {n} driver(s) into the seat(s) of the {front} and fix the terminal plate "
           "on the {back}; wire every driver to it, in phase: cone out when the amplifier says "
           "plus.").format(n=cones,
                           front=_names(items, [wall["front"]]), back=back),
        [])
    return out


def exploded(design, step_n, gap=GAP_MM):
    """The panels placed up to and including step `step_n`, exploded by `gap` millimetres.

    One ``(manifold, colour_hint)`` per panel of that step's ``panels``: the solid of the
    panel of `speaker_box.cabinet_manifolds`, moved outward from the middle of the box
    along its own normal by ``gap`` mm, so the panels of the step stand clear of each
    other; ``colour_hint`` is ``"new"`` for the panels this step adds and ``"old"`` for
    the ones before it. A step number the design does not have raises ValueError; a kind
    without panels to index (see `steps`) has nothing to explode and answers ``[]``.
    """
    if not isinstance(design, sb.Design):
        return []
    step = next((s for s in steps(design) if int(s["n"]) == int(step_n)), None)
    if step is None:
        raise ValueError(tr("There is no step {n} in this build order.").format(n=step_n))
    items = sb.design_panels(design)
    solids = sb.cabinet_manifolds(design)
    centre = _box_centre(items)
    gap = float(gap)
    out = []
    for i in step["panels"]:
        panel = items[i]["panel"]
        normal = np.asarray(panel.matrix(), dtype=float)[:3, 2]
        norm = float(np.linalg.norm(normal))
        if norm <= 0.0:
            out.append((solids[i], "new" if i in step["new"] else "old"))
            continue
        normal = normal / norm
        if float(np.dot(_panel_centre(panel) - centre, normal)) < 0.0:
            normal = -normal
        move = np.eye(4, dtype=float)
        move[:3, 3] = normal * gap
        out.append((solids[i].transform(np.ascontiguousarray(move[:3], dtype=np.float64)),
                    "new" if i in step["new"] else "old"))
    return out


def steps_text(steps) -> str:
    """The steps as numbered text for the clipboard: the number, the title and the text of
    every step, a blank line between them."""
    lines = []
    for s in steps:
        lines.append(f'{s["n"]}. {s["title"]}')
        lines.append(str(s["text"]))
        lines.append("")
    return "\n".join(lines).rstrip("\n")