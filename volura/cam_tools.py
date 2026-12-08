"""The cutter library and the feeds and speeds per material, for the CAM workspace.

No Qt in this file. A `LibraryTool` is a cutter you keep between jobs - what it is called,
its shape and its numbers, how far it sticks out and which collet holds it - and a `Library`
is the shelf of them, saved as one JSON file in the app data folder next to the settings
(the way the filament spools of volura.spools are kept with the rest of the user's data).
`feeds_speeds` turns one cutter and one material into the numbers a hobby mill starts with,
and `apply_to_operation` puts them on a CAM operation through `cam_job.set_param`, so the
operation is marked stale like every other change.

The numbers in `MATERIALS` - the chip load per tooth per cutter diameter band and the max
surface speed - are conservative starting points from the common chip load charts that
router and CNC makers hand out, not measured values for your machine. They are a place to
start and to test a cut, not a promise: feed slower until the chips look right.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field, replace

from .i18n import tr

#: the shapes a library cutter can have: an end mill, a ball nose or a V-bit
TOOL_KINDS = ("flat", "ball", "vbit")

#: the machine a hobby mill tops out at, for feeds_speeds unless told otherwise
DEFAULT_RPM_MAX = 24000.0
DEFAULT_FEED_MAX = 5000.0

#: the name of the library file in the app data folder
LIBRARY_FILE = "cam_tools.json"


# --------------------------------------------------------------------------
#  the materials: chip load per tooth and surface speed, conservative starting points
# --------------------------------------------------------------------------

#: the diameter bands a chip load is read from, in millimetres: a cutter of 4 mm takes the
#: band of <= 6 mm, one of 8 mm the band of <= 12 mm, and one over 12 mm the widest band
BANDS = (3.0, 6.0, 12.0)

#: what the materials are made of, as the window says them; the keys are the data
MATERIAL_LABELS = {
    "softwood": "Softwood",
    "hardwood": "Hardwood",
    "plywood": "Plywood",
    "mdf": "MDF",
    "acrylic": "Acrylic (PMMA)",
    "hdpe": "HDPE",
    "aluminium": "Aluminium 6061",
    "brass": "Brass",
}

#: every material: "vc" is the max surface speed in metres per minute, "chip" the chip load
#: per tooth in millimetres per band of `BANDS`. From the common hobby chip load charts,
#: kept on the slow side; see the module docstring.
MATERIALS = {
    "softwood":  {"vc": 200.0, "chip": (0.05, 0.07, 0.10)},
    "hardwood":  {"vc": 150.0, "chip": (0.04, 0.06, 0.09)},
    "plywood":   {"vc": 180.0, "chip": (0.05, 0.07, 0.10)},
    "mdf":       {"vc": 160.0, "chip": (0.05, 0.07, 0.10)},
    "acrylic":   {"vc": 70.0,  "chip": (0.05, 0.08, 0.10)},
    "hdpe":      {"vc": 90.0,  "chip": (0.06, 0.09, 0.13)},
    "aluminium": {"vc": 100.0, "chip": (0.02, 0.03, 0.05)},
    "brass":     {"vc": 80.0,  "chip": (0.03, 0.04, 0.06)},
}

#: the materials a wood or plastic cutter takes its step-down rule from
WOOD_PLASTIC = ("softwood", "hardwood", "plywood", "mdf", "acrylic", "hdpe")


def material_names() -> dict:
    """The materials as {key: translated label}, for a combo box."""
    return {key: tr(label) for key, label in MATERIAL_LABELS.items()}


def chip_load(material, diameter) -> float:
    """The chip load per tooth of a `material` for a cutter of `diameter` mm, mm per band."""
    data = MATERIALS.get(material, MATERIALS["softwood"])
    for band, value in zip(BANDS, data["chip"]):
        if diameter <= band:
            return value
    return data["chip"][-1]


# --------------------------------------------------------------------------
#  the cutters of the library
# --------------------------------------------------------------------------

@dataclass
class LibraryTool:
    """A cutter on the shelf: its name, its shape, its numbers and how it is held."""

    id: int = 1
    name: str = ""
    kind: str = "flat"
    diameter: float = 6.0
    flutes: int = 2
    length: float = 30.0
    stickout: float = 10.0
    holder_d: float = 6.35
    notes: str = ""


def default_library() -> "Library":
    """The library a fresh Volura starts with: the eight cutters a hobby mill knows."""
    return Library(tools=[
        LibraryTool(id=1, name='1/8" flat', kind="flat", diameter=3.175, flutes=2,
                    length=30.0, stickout=10.0),
        LibraryTool(id=2, name='1/4" flat', kind="flat", diameter=6.35, flutes=2,
                    length=30.0, stickout=10.0),
        LibraryTool(id=3, name="3 mm flat", kind="flat", diameter=3.0, flutes=2,
                    length=30.0, stickout=10.0),
        LibraryTool(id=4, name="6 mm flat", kind="flat", diameter=6.0, flutes=2,
                    length=30.0, stickout=10.0),
        LibraryTool(id=5, name="3 mm ball", kind="ball", diameter=3.0, flutes=2,
                    length=30.0, stickout=10.0),
        LibraryTool(id=6, name="6 mm ball", kind="ball", diameter=6.0, flutes=2,
                    length=30.0, stickout=10.0),
        LibraryTool(id=7, name="60° V-bit", kind="vbit", diameter=6.0, flutes=2,
                    length=30.0, stickout=10.0, notes="60 degree included angle"),
        LibraryTool(id=8, name="90° V-bit", kind="vbit", diameter=6.0, flutes=2,
                    length=30.0, stickout=10.0, notes="90 degree included angle"),
    ])


def _number(value, default) -> float:
    """`value` as a number that can be used; junk becomes `default`."""
    try:
        got = float(value)
    except (TypeError, ValueError):
        return float(default)
    return got if math.isfinite(got) else float(default)


def _int(value, default) -> int:
    """`value` as a whole number; junk becomes `default`."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _text(value, default: str) -> str:
    """`value` as text; `default` when there is nothing to keep."""
    return str(value) if isinstance(value, str) else default


def _tool_from(d) -> LibraryTool:
    """One cutter as `to_dict` writes it; unknown keys are ignored, junk defaults."""
    if not isinstance(d, dict):
        return None
    kind = d.get("kind")
    return LibraryTool(
        id=_int(d.get("id"), 0),
        name=_text(d.get("name"), ""),
        kind=kind if kind in TOOL_KINDS else "flat",
        diameter=max(0.1, _number(d.get("diameter"), 6.0)),
        flutes=max(1, _int(d.get("flutes"), 2)),
        length=max(1.0, _number(d.get("length"), 30.0)),
        stickout=max(0.0, _number(d.get("stickout"), 0.0)),
        holder_d=max(0.0, _number(d.get("holder_d"), 0.0)),
        notes=_text(d.get("notes"), ""))


def _next_id(tools) -> int:
    """The id a new cutter gets: one more than the highest id on the shelf."""
    return 1 + max([0] + [tool.id for tool in tools])


# --------------------------------------------------------------------------
#  the library, as data on the shelf
# --------------------------------------------------------------------------

@dataclass
class Library:
    """The cutters on the shelf, in the order they are listed."""

    tools: list = field(default_factory=list)
    note: str = ""            # what loading had to say; empty when the file was fine

    def tool(self, tool_id):
        """The cutter with this id, or None when there is none."""
        for tool in self.tools:
            if tool.id == tool_id:
                return tool
        return None

    def add(self, tool: LibraryTool) -> LibraryTool:
        """A new cutter on the shelf; it gets an id of its own when it has none free."""
        if tool.id is None or tool.id == 0 or any(t.id == tool.id for t in self.tools):
            tool = replace(tool, id=_next_id(self.tools))
        self.tools.append(tool)
        return tool

    def update(self, tool_id, **changes) -> LibraryTool:
        """A change of a cutter on the shelf; None when there is no such cutter."""
        tool = self.tool(tool_id)
        if tool is None:
            return None
        known = set(tool.__dataclass_fields__)
        for key, value in changes.items():
            if key in known and key != "id":
                setattr(tool, key, value)
        return tool

    def remove(self, tool_id) -> bool:
        """Take a cutter off the shelf; False when there is no such cutter."""
        tool = self.tool(tool_id)
        if tool is None:
            return False
        self.tools.remove(tool)
        return True

    def duplicate(self, tool_id):
        """A copy of a cutter right behind it, with an id and a name of its own; None when
        there is no such cutter."""
        tool = self.tool(tool_id)
        if tool is None:
            return None
        i = self.tools.index(tool)
        name = f"{tool.name} ({tr('copy')})" if tool.name else tr("copy")
        taken = {t.name for t in self.tools}
        n = 2
        while name in taken:
            name = f"{tool.name} ({tr('copy')}) {n}" if tool.name else f"{tr('copy')} {n}"
            n += 1
        copy = replace(tool, id=_next_id(self.tools), name=name)
        self.tools.insert(i + 1, copy)
        return copy

    # ------------------------------------------------------------ the shelf as data
    def to_dict(self) -> dict:
        """The library as plain JSON-able data."""
        return {"tools": [{"id": t.id, "name": t.name, "kind": t.kind,
                           "diameter": float(t.diameter), "flutes": int(t.flutes),
                           "length": float(t.length), "stickout": float(t.stickout),
                           "holder_d": float(t.holder_d), "notes": t.notes}
                          for t in self.tools]}

    @classmethod
    def from_dict(cls, d) -> "Library":
        """A library from data as `to_dict` writes it; a cutter that is not one is skipped."""
        tools = []
        for t in (d.get("tools") if isinstance(d, dict) else None) or []:
            tool = _tool_from(t)
            if tool is not None:
                tools.append(tool)
        return cls(tools=tools)

    # ------------------------------------------------------------ the shelf as a file
    def save(self, path=None) -> bool:
        """The library as JSON in `path` (the app data folder by default); False when the
        folder cannot be written, so a broken disk never takes the window down."""
        path = path or library_file()
        try:
            folder = os.path.dirname(os.path.abspath(path)) or "."
            os.makedirs(folder, exist_ok=True)
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(self.to_dict(), fh, indent=1, ensure_ascii=False)
                fh.write("\n")
        except (OSError, ValueError):
            return False
        return True

    @classmethod
    def load(cls, path=None) -> "Library":
        """The library from `path` (the app data folder by default).

        No file yet is the default library of the eight common cutters; a file that cannot
        be read or is no library loads the same defaults and says so in `note`.
        """
        path = path or library_file()
        if not os.path.exists(path):
            return default_library()
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError) as e:
            return cls(tools=default_library().tools,
                       note=tr("The cutter library could not be read ({why}); the default "
                               "cutters are loaded.").format(why=e))
        if not isinstance(data, dict):
            return cls(tools=default_library().tools,
                       note=tr("The cutter library file is no library; the default cutters "
                               "are loaded."))
        return cls.from_dict(data)


def library_file() -> str:
    """Where the library lives: beside the settings ini when `VOLURA_SETTINGS_FILE` points
    at one, else in the app data folder of the user (the way volura.errors finds it)."""
    from .settings import settings_file
    path = settings_file()
    if path:
        return os.path.join(os.path.dirname(os.path.abspath(path)), LIBRARY_FILE)
    folder = ""
    try:
        from PySide6.QtCore import QStandardPaths
        folder = QStandardPaths.writableLocation(QStandardPaths.AppDataLocation) or ""
    except Exception:
        folder = ""
    if not folder:
        folder = os.path.join(os.path.expanduser("~"), ".volura")
    return os.path.join(folder, LIBRARY_FILE)


# --------------------------------------------------------------------------
#  the feeds and speeds of a cutter in a material
# --------------------------------------------------------------------------

def feeds_speeds(tool, material, machine_rpm_max=DEFAULT_RPM_MAX,
                 machine_feed_max=DEFAULT_FEED_MAX) -> dict:
    """The numbers to mill with a `tool` in a `material`, on a machine that tops out at
    `machine_rpm_max` rpm and `machine_feed_max` mm/min.

    The spindle speed follows the max surface speed of the material:
    `rpm = min(max_rpm, surface_speed * 1000 / (pi * diameter))`, and the feed is
    `rpm * flutes * chip_load`, both clamped to what the machine can do. The plunge is a
    third of the feed. The step-down is half the diameter in wood and plastic and a fifth
    of it in aluminium, a quarter for a ball nose. The stepover is 40 % of the diameter for
    roughing - as the fraction `cam_job` keeps it - and 10 % of the diameter in
    millimetres for finishing, 8 % for a ball nose.

    The numbers are the conservative starting points of the chart in `MATERIALS`, not a
    measured recipe: `why` says in one line where they come from.
    """
    material = material if material in MATERIALS else "softwood"
    data = MATERIALS[material]
    diameter = max(0.1, float(getattr(tool, "diameter", 6.0) or 6.0))
    flutes = max(1, int(getattr(tool, "flutes", 2) or 2))
    kind = getattr(tool, "kind", "flat")

    rpm = min(float(machine_rpm_max), data["vc"] * 1000.0 / (math.pi * diameter))
    feed = min(float(machine_feed_max), rpm * flutes * chip_load(material, diameter))
    plunge = feed / 3.0

    if kind == "ball":
        step_down = 0.25 * diameter
        stepover_finish = 0.08 * diameter
    else:
        step_down = (0.2 if material == "aluminium" else 0.5) * diameter
        stepover_finish = 0.10 * diameter

    why = tr("{vc} m/min surface speed and {cl} mm of chip per tooth from the {material} "
             "chart, clamped to what the machine can do.").format(
                 vc=f"{data['vc']:g}", cl=f"{chip_load(material, diameter):g}",
                 material=tr(MATERIAL_LABELS[material]))
    return {"rpm": round(rpm), "feed": round(feed), "plunge": round(plunge),
            "step_down": step_down, "stepover": 0.40,
            "stepover_finish": stepover_finish, "why": why}


def apply_to_operation(job, op_id, tool, material, machine=None) -> dict | None:
    """The feeds and speeds of a `tool` in a `material` on operation `op_id` of `job`,
    through `cam_job.set_param`, so the operation is marked stale like every other change.

    `machine` is {"rpm_max": …, "feed_max": …} or None for the defaults of the module.
    Only the numbers the kind of the operation has are set: a 2.5D pass keeps its safe
    height and gets nothing else. None when there is no such operation.
    """
    op = job.operation(op_id)
    if op is None:
        return None
    machine = machine or {}
    got = feeds_speeds(tool, material,
                       machine_rpm_max=machine.get("rpm_max", DEFAULT_RPM_MAX),
                       machine_feed_max=machine.get("feed_max", DEFAULT_FEED_MAX))
    known = {**_defaults_of(op.kind)}
    for key in ("rpm", "feed", "plunge", "step_down", "stepover"):
        if key not in known:
            continue
        # the finishing stepover of the chart is in millimetres, the number of the pass too
        value = got["stepover_finish"] if (key == "stepover" and op.kind == "finish_3d") \
            else got[key]
        job.set_param(op_id, key, value)
    return got


def _defaults_of(kind) -> dict:
    """The numbers a kind of operation works with, as `cam_job` starts them."""
    from . import cam_job
    return cam_job.DEFAULT_PARAMS.get(kind, {})