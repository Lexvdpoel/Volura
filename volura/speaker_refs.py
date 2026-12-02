"""Reference designs for the speaker cabinet dialog.

A reference is a stored design (the options dict the dialog saves, driver and
cabinet type included) that can be drawn behind the current curve in every
graph. References live in one JSON string in the settings, next to the user
drivers, so they survive a restart.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

#: the setting that keeps them, next to the drivers of the user
SETTING_REFS = "speaker_refs"

#: how many designs are kept; the seventh replaces the one that has been there longest
MAX_REFERENCES = 6

#: the colour of every reference, one per place in the list; chosen so that each of them
#: reads on the light plot of a graph as well as on the dark list of the dialog, and none of
#: them a blue or a gray: those are the current curve and the curve without filters
REFERENCE_COLORS = ("#e69f00", "#009e73", "#d55e00", "#cc79a7", "#8e44ad", "#8c6d1f")


def reference_color(index: int) -> str:
    """Colour of the reference at ``index``, cycling through the fixed list."""
    return REFERENCE_COLORS[index % len(REFERENCE_COLORS)]


@dataclass
class Reference:
    """A design kept from the dialog, drawn behind the current curve."""

    name: str
    options: dict = field(default_factory=dict)
    visible: bool = True


def to_json(references: list) -> str:
    """Serialise references; entries that are not usable are skipped."""
    payload = []
    for ref in references or []:
        if isinstance(ref, Reference):
            if not isinstance(ref.options, dict):
                continue
            payload.append({"name": str(ref.name), "options": dict(ref.options),
                            "visible": bool(ref.visible)})
    return json.dumps(payload)


def from_json(text: str) -> list:
    """Parse the settings string back; broken entries are skipped, never raise."""
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        return []
    if not isinstance(data, list):
        return []
    refs = []
    for item in data:
        if not isinstance(item, dict):
            continue
        options = item.get("options")
        if not isinstance(options, dict):
            continue
        name = item.get("name")
        if not isinstance(name, str) or not name:
            continue
        refs.append(Reference(name=name, options=options,
                              visible=bool(item.get("visible", True))))
    return refs
