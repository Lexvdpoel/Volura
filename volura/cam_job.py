"""The CAM job: the stock, the cutters and the operations, as data you can change and keep.

No Qt in this file. A CAM job is what a CNC workspace works on: one block of material
(`CamStock`), the cutters that stand in the mill (`CamTool`) and the passes over the model
(`CamOperation`), each with a cutter, its own numbers and the parts it mills. `compute` runs
every operation that is on and out of date through the engines that are already there -
`volura/toolpath3d.py` for the 3D passes, the way `mill3d_dialog.mill_parts` does it, and
`volura/gcode_mill.py` for the 2.5D ones - `gcode` writes the result as one program for the
machine, and `estimate` says what it costs.

The job is plain data, so it travels with the document: `to_dict` and `from_dict` turn it
into JSON and `fileio` keeps it as the "cam" section of a .volura file. Changing a number
marks the operation that uses it **stale**, and changing the stock marks them all, because
the toolpaths on screen are then no longer the toolpaths of the model. The paths themselves
are never saved: they are computed again from the model, which is what a CAM program owes
the user who changed a number and pressed Compute again.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from . import __version__, gcode_mill, toolpath3d
from .geom import mesh_arrays
from .gcode import _num
from .i18n import tr

#: the rapid of a hobby mill, for what a job costs (millimetres per minute)
RAPID = 3000.0

#: what a cutter is: an end mill or a ball nose
TOOL_KINDS = ("flat", "ball")

#: what a stock is: the box around the model, or a box of its own
STOCK_KINDS = ("box_around", "box")

#: where the zero of a box stock stands: over a corner of the model or over its middle
STOCK_ORIGINS = ("stock_top_corner", "stock_top_centre")

#: what an operation does: the model roughed, the model finished, the walls followed at one
#: height, the rest the earlier cutter left, or the worksheet milled
ROUGH_3D = "rough_3d"
OFFSET_3D = "offset"
ADAPTIVE_3D = "adaptive"
FINISH_3D = "finish_3d"
WATERLINE_3D = "waterline"
REST_3D = "rest"
PENCIL_3D = "pencil"
MILL_2D = "mill_2d"
OPERATION_KINDS = (ROUGH_3D, OFFSET_3D, ADAPTIVE_3D, FINISH_3D, WATERLINE_3D, REST_3D,
                   PENCIL_3D, MILL_2D)

#: the numbers an operation works with, by kind: the same as the 3D mill dialog starts with
DEFAULT_PARAMS = {
    ROUGH_3D: {"res": 0.5, "step_down": 2.0, "stepover": 0.4, "leave": 0.3,
               "feed": 800.0, "plunge": 300.0, "rpm": 10000, "safe_z": 5.0},
    OFFSET_3D: {"res": 0.5, "step_down": 2.0, "stepover": 0.4, "leave": 0.3,
                "feed": 800.0, "plunge": 300.0, "rpm": 10000, "safe_z": 5.0},
    # max_engagement: the share of the cutter's edge that may be in material, 0 = automatic
    ADAPTIVE_3D: {"res": 0.5, "step_down": 2.0, "stepover": 0.4, "leave": 0.3,
                  "max_engagement": 0.0,
                  "feed": 800.0, "plunge": 300.0, "rpm": 10000, "safe_z": 5.0},
    FINISH_3D: {"res": 0.5, "stepover": 0.3, "angle": 0,
                "feed": 800.0, "plunge": 300.0, "rpm": 10000, "safe_z": 5.0},
    WATERLINE_3D: {"res": 0.5, "step_down": 0.5, "min_slope": 30,
                   "feed": 800.0, "plunge": 300.0, "rpm": 10000, "safe_z": 5.0},
    REST_3D: {"res": 0.5, "step_down": 2.0, "stepover": 0.4, "leave": 0.3, "previous_tool": 0,
              "feed": 800.0, "plunge": 300.0, "rpm": 10000, "safe_z": 5.0},
    PENCIL_3D: {"res": 0.5, "stepover": 0.3, "previous_tool": 0, "tol": 0.05,
                "feed": 800.0, "plunge": 300.0, "rpm": 10000, "safe_z": 5.0},
    MILL_2D: {"safe_z": 5.0, "compensate": True},
}


# --------------------------------------------------------------------------
#  the data of a job
# --------------------------------------------------------------------------

@dataclass
class CamTool:
    """A cutter in the mill: `kind` is "flat" (an end mill) or "ball" (a ball nose)."""

    id: int = 1
    name: str = ""
    kind: str = "flat"
    diameter: float = 6.0
    flutes: int = 4
    length: float = 20.0


@dataclass
class CamStock:
    """The block of material: the box around the model grown by `margin`, or a `size` of its own.

    `size` is (x, y, z) in millimetres and only reads for kind "box"; `origin` says where that
    box stands on the model, with its top corner over the lowest corner of the model or with
    its top middle over the middle of the model. The top of the stock is the Z = 0 the mill is
    zeroed on, as everywhere in this program (see `volura/toolpath3d.py`). `material` names
    what the block is made of (the keys of `cam_tools.MATERIALS`), for the feeds and speeds
    the workspace starts operations with.
    """

    kind: str = "box_around"
    margin: float = 2.0
    size: tuple = (100.0, 100.0, 20.0)
    origin: str = "stock_top_centre"
    material: str = "softwood"


@dataclass
class CamOperation:
    """One pass: a kind, a cutter, its numbers and the parts of the model it mills.

    `parts` holds the ids of the groups it mills, or "all" for the whole model. `result` is
    what `compute` left behind - the toolpaths, what they cost and their G-code lines - and
    `stale` says that the model or the numbers changed since, so the result is no longer the
    one the machine would cut.
    """

    id: int = 1
    name: str = ""
    kind: str = ROUGH_3D
    tool_id: int = 0
    params: dict = field(default_factory=dict)
    parts: list = field(default_factory=lambda: ["all"])
    enabled: bool = True
    result: dict | None = None
    stale: bool = True


# --------------------------------------------------------------------------
#  the numbers, read back from a file or from the hand of a user
# --------------------------------------------------------------------------

def _value(got, default):
    """One remembered value as the type of its default, and the default when it is not one."""
    if isinstance(default, bool):
        if isinstance(got, str):
            return got.strip().lower() in ("1", "true", "yes", "on")
        return bool(got)
    if isinstance(default, int):
        try:
            return int(got)
        except (TypeError, ValueError):
            return default
    if isinstance(default, float):
        try:
            out = float(got)
        except (TypeError, ValueError):
            return default
        return out if math.isfinite(out) else default
    if isinstance(default, str):
        return str(got)
    return got


def _one_of(got, table, default):
    """One word of `table`, and the default when it names nothing."""
    return got if got in table else default


def _params(kind, got) -> dict:
    """The numbers of an operation: the defaults of its kind, with what the file knew of them.

    A key the kind does not know is dropped, so a job of a later version does not carry
    numbers this one cannot read, and a value that is not a number falls back to the default.
    """
    want = DEFAULT_PARAMS.get(kind, {})
    if not isinstance(got, dict):
        return dict(want)
    return {key: _value(got[key], default) for key, default in want.items() if key in got}


def _size(got) -> tuple:
    """The (x, y, z) of a stock, and a size of 100 x 100 x 20 when the file has none."""
    default = (100.0, 100.0, 20.0)
    if not isinstance(got, (list, tuple)) or len(got) != 3:
        return default
    return tuple(_value(c, d) for c, d in zip(got, default))


def _next_id(items) -> int:
    """The id a new item gets: one more than the highest id that is still there."""
    return 1 + max([0] + [item.id for item in items])


def _tool_name(kind) -> str:
    """The name a cutter gets when the user gave it none."""
    return tr("Flat end mill") if kind == "flat" else tr("Ball nose")


def _kind_name(kind) -> str:
    """The name a pass gets when the user gave it none."""
    return {ROUGH_3D: tr("Roughing"), OFFSET_3D: tr("Offset roughing"),
            ADAPTIVE_3D: tr("Adaptive clearing"),
            FINISH_3D: tr("Finishing"), WATERLINE_3D: tr("Waterline"),
            REST_3D: tr("Rest roughing"), PENCIL_3D: tr("Pencil"),
            MILL_2D: tr("2.5D mill")}[kind]


def _free_name(name, job) -> str:
    """A name for a copy of `name` that no other pass in this job has yet."""
    base = f"{name} ({tr('copy')})"
    taken = {op.name for op in job.operations}
    if base not in taken:
        return base
    n = 2
    while f"{base} {n}" in taken:
        n += 1
    return f"{base} {n}"


def _numbers(op) -> dict:
    """The numbers of a pass, with the defaults of its kind behind the ones it carries."""
    return {**DEFAULT_PARAMS.get(op.kind, {}), **op.params}


# --------------------------------------------------------------------------
#  the job
# --------------------------------------------------------------------------

@dataclass
class CamJob:
    """The stock, the cutters and the operations of one CNC job, in the order they are cut."""

    stock: CamStock = field(default_factory=CamStock)
    tools: list = field(default_factory=list)
    operations: list = field(default_factory=list)

    # ------------------------------------------------------------ the cutters
    def tool(self, tool_id):
        """The cutter with this id, or None when there is none."""
        for t in self.tools:
            if t.id == tool_id:
                return t
        return None

    def add_tool(self, name=None, kind="flat", diameter=6.0, flutes=4, length=20.0) -> CamTool:
        """A new cutter in the mill, with the name of its kind when it gets none."""
        kind = _one_of(kind, TOOL_KINDS, "flat")
        tool = CamTool(id=_next_id(self.tools), name=name or _tool_name(kind), kind=kind,
                       diameter=float(diameter), flutes=int(flutes), length=float(length))
        self.tools.append(tool)
        return tool

    def update_tool(self, tool_id, **changes) -> CamTool:
        """A change of a cutter in the mill; the operations that use it are out of date after
        it, because their toolpaths were cut with the old diameter or the old shape."""
        tool = self.tool(tool_id)
        if tool is None:
            return None
        known = set(tool.__dataclass_fields__)
        for key, value in changes.items():
            if key in known:
                setattr(tool, key, value)
        for op in self.operations:
            if op.tool_id == tool_id:
                op.stale = True
        return tool

    def remove_tool(self, tool_id):
        """Take a cutter out of the mill; a cutter an operation still uses stays in it."""
        tool = self.tool(tool_id)
        if tool is None:
            return False
        users = [op.name for op in self.operations if op.tool_id == tool_id]
        if users:
            raise ValueError(tr("{name} is still used by {ops}; remove or change those "
                                "operations first.").format(name=tool.name,
                                                            ops=", ".join(users)))
        self.tools.remove(tool)
        return True

    # ------------------------------------------------------------ the operations
    def operation(self, op_id):
        """The operation with this id, or None when there is none."""
        for op in self.operations:
            if op.id == op_id:
                return op
        return None

    def add_operation(self, kind, tool_id, name=None, params=None, parts=None,
                      enabled=True) -> CamOperation:
        """A new pass at the end of the job, with the numbers of its kind to start with."""
        if kind not in OPERATION_KINDS:
            raise ValueError(tr("{kind} is no operation of a CAM job.").format(kind=kind))
        op = CamOperation(id=_next_id(self.operations), name=name or _kind_name(kind),
                          kind=kind, tool_id=tool_id,
                          params={**DEFAULT_PARAMS[kind], **(params or {})},
                          parts=list(parts) if parts else ["all"], enabled=bool(enabled))
        self.operations.append(op)
        return op

    def move_operation(self, op_id, up=True) -> bool:
        """One place up or down in the job; False when it cannot go that way."""
        i = next((n for n, op in enumerate(self.operations) if op.id == op_id), None)
        if i is None:
            return False
        j = i - 1 if up else i + 1
        if not (0 <= j < len(self.operations)):
            return False
        self.operations[i], self.operations[j] = self.operations[j], self.operations[i]
        return True

    def remove_operation(self, op_id) -> bool:
        """Take a pass out of the job, with its toolpaths."""
        op = self.operation(op_id)
        if op is None:
            return False
        self.operations.remove(op)
        return True

    def duplicate_operation(self, op_id):
        """A copy of a pass right behind it, to compute again; None when there is no such pass."""
        op = self.operation(op_id)
        if op is None:
            return None
        i = self.operations.index(op)
        copy = CamOperation(id=_next_id(self.operations), name=_free_name(op.name, self),
                            kind=op.kind, tool_id=op.tool_id, params=dict(op.params),
                            parts=list(op.parts), enabled=op.enabled)
        self.operations.insert(i + 1, copy)
        return copy

    # ------------------------------------------------------------ changing the job
    def set_param(self, op_id, key, value):
        """One number of a pass; the toolpaths of that pass are out of date afterwards."""
        op = self.operation(op_id)
        if op is None:
            return False
        op.params[key] = value
        op.stale = True
        return True

    def set_tool(self, op_id, tool_id) -> bool:
        """Another cutter for a pass; its toolpaths were cut with the old one."""
        op = self.operation(op_id)
        if op is None:
            return False
        op.tool_id = tool_id
        op.stale = True
        return True

    def set_parts(self, op_id, parts) -> bool:
        """The parts of the model a pass mills; it has to be computed over them again."""
        op = self.operation(op_id)
        if op is None:
            return False
        op.parts = list(parts) if parts else ["all"]
        op.stale = True
        return True

    def set_stock(self, stock=None, **changes) -> CamStock:
        """A new stock, or a change of the one there is: every pass cuts that block, so all of
        them are out of date afterwards."""
        if stock is not None:
            self.stock = stock
        elif changes:
            known = set(self.stock.__dataclass_fields__)
            self.stock = replace(self.stock, **{k: v for k, v in changes.items()
                                                if k in known})
        else:
            return self.stock
        for op in self.operations:
            op.stale = True
        return self.stock


# --------------------------------------------------------------------------
#  the stock of the job
# --------------------------------------------------------------------------

def stock_of(job, vertices) -> toolpath3d.Stock:
    """The block of material the operations cut, from the stock of the job and the model.

    A box around the model grows by the margin of the job; a box of its own stands on the
    model with the corner or the middle of its top face over the model, and is grown until
    the model stands in it when it is too small.
    """
    if job.stock.kind != "box":
        return toolpath3d.stock_around(vertices, job.stock.margin)
    return _box(job.stock, vertices)


def _box(stock, vertices) -> toolpath3d.Stock:
    """The block of the given size, placed on the model; a too small one grows over it."""
    v = np.asarray(vertices, dtype=np.float64)
    if v.size == 0:
        return toolpath3d.Stock()
    size = _size(stock.size)
    x0, x1 = float(v[:, 0].min()), float(v[:, 0].max())
    y0, y1 = float(v[:, 1].min()), float(v[:, 1].max())
    if stock.origin == "stock_top_corner":
        bx0, bx1 = x0, x0 + size[0]
        by0, by1 = y0, y0 + size[1]
    else:
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        bx0, bx1 = cx - size[0] / 2.0, cx + size[0] / 2.0
        by0, by1 = cy - size[1] / 2.0, cy + size[1] / 2.0
    z1 = float(v[:, 2].max()) + toolpath3d.STOCK_TOP_CLEARANCE
    return toolpath3d.Stock(x0=min(bx0, x0), y0=min(by0, y0),
                            z0=min(z1 - size[2], float(v[:, 2].min())),
                            x1=max(bx1, x1), y1=max(by1, y1), z1=z1)


# --------------------------------------------------------------------------
#  computing the job
# --------------------------------------------------------------------------

def select_parts(op, doc_parts) -> list:
    """The parts of the model an operation mills: all of them, or only the groups it names."""
    names = [str(p) for p in (op.parts or [])]
    if not names or "all" in names:
        return list(doc_parts or [])
    return [p for p in (doc_parts or []) if str(p.group_id) in names]


def compute(job, doc_parts, report=None, drawing=None) -> list:
    """Every enabled operation that is out of date, in the order of the job: notes on what
    happened.

    The 3D operations read the solids of the model into a height map and run the roughing, the
    finishing, the waterline, the rest lines or the pencil lines over it, exactly as
    `mill3d_dialog.mill_parts` does; a rest roughing reads the cutter of an earlier roughing
    operation to know where the rest is, a pencil pass the cutter of an earlier finishing to
    know which corners it left, and a 2.5D operation goes to `gcode_mill.grbl_mill` on the
    worksheet `drawing` and is skipped with a note when there is none. What an operation costs
    is remembered with it, so `estimate` does not have to compute again. `report(fraction)`
    follows the operations on a progress bar.
    """
    report = report or (lambda fraction: None)
    parts = [p for p in (doc_parts or []) if getattr(p, "manifold", None) is not None]
    todo = [op for op in job.operations if op.enabled and (op.stale or op.result is None)]
    notes = []
    report(0.0)
    for n, op in enumerate(todo):
        report((n + 0.5) / max(len(todo), 1))
        notes += _compute_one(job, op, parts, drawing)
    report(1.0)
    return notes


def _previous_cutter(job, op, chosen_id, kinds=(ROUGH_3D, OFFSET_3D, ADAPTIVE_3D)):
    """The cutter an operation rests from: the one it names, when the job still has it, and
    otherwise the one of the nearest earlier operation of one of `kinds` - the roughing of a
    rest roughing, a finishing of a pencil pass."""
    before = job.tool(chosen_id) if chosen_id else None
    if before is not None:
        return before
    for earlier in reversed(job.operations[:job.operations.index(op)]):
        if earlier.kind in kinds:
            return job.tool(earlier.tool_id)
    return None


def _compute_one(job, op, parts, drawing) -> list:
    """One operation, and the notes of why it did not come out (an empty list when it did)."""
    tool = job.tool(op.tool_id)
    if tool is None:
        return [tr("{op}: there is no cutter; choose one for this operation.").format(op=op.name)]
    if op.kind == MILL_2D:
        return _compute_2d(op, drawing)
    chosen = select_parts(op, parts)
    if not chosen:
        return [tr("{op}: there is no solid in the model to mill.").format(op=op.name)]
    from . import ops                    # the import cycle with the model keeps this out of here

    mesh = ops.union_all([p.manifold for p in chosen])
    vertices, triangles = mesh_arrays(mesh)
    stock = stock_of(job, vertices)
    cutter = toolpath3d.Tool(tool.kind, tool.diameter)
    p = _numbers(op)
    xs, ys, Z = toolpath3d.height_map(vertices, triangles, stock.x0, stock.y0,
                                      stock.x1, stock.y1, p["res"])
    if op.kind == ROUGH_3D:
        paths = toolpath3d.roughing(Z, xs, ys, p["res"], stock, cutter, p["step_down"],
                                    p["stepover"], p["leave"])
    elif op.kind == OFFSET_3D:
        paths = toolpath3d.offset_roughing(Z, xs, ys, p["res"], stock, cutter, p["step_down"],
                                           p["stepover"], p["leave"])
    elif op.kind == ADAPTIVE_3D:
        limit = float(p["max_engagement"] or 0.0)
        paths = toolpath3d.adaptive_roughing(Z, xs, ys, p["res"], stock, cutter,
                                             p["step_down"], p["stepover"], p["leave"],
                                             limit if limit > 0.0 else None)
    elif op.kind == WATERLINE_3D:
        paths = toolpath3d.waterline(Z, xs, ys, p["res"], cutter, p["step_down"], p["min_slope"])
    elif op.kind == REST_3D:
        before = _previous_cutter(job, op, int(p["previous_tool"]))
        if before is None:
            return [tr("{op}: rest roughing needs an earlier roughing operation.").format(
                op=op.name)]
        cutter_before = toolpath3d.Tool(before.kind, before.diameter)
        paths = toolpath3d.rest_roughing(Z, xs, ys, p["res"], stock, cutter, cutter_before,
                                         p["step_down"], p["stepover"], p["leave"])
    elif op.kind == PENCIL_3D:
        before = _previous_cutter(job, op, int(p["previous_tool"]), (FINISH_3D, WATERLINE_3D))
        if before is None:
            return [tr("{op}: a pencil pass needs an earlier finishing to follow.").format(
                op=op.name)]
        cutter_before = toolpath3d.Tool(before.kind, before.diameter)
        paths = toolpath3d.pencil(Z, xs, ys, p["res"], cutter, cutter_before, p["tol"],
                                  p["stepover"])
    else:
        paths = toolpath3d.finishing(Z, xs, ys, p["res"], cutter, p["angle"], p["stepover"])
    surface = (toolpath3d.Surface(Z, p["res"], float(xs[0]), float(ys[0]), cutter)
               if Z.size and len(xs) and len(ys) else None)
    op.result = {"paths": paths, "stock": stock, "tool": tool,
                 "lines": _lines_3d(paths, cutter, p, stock, surface),
                 "info": toolpath3d.estimate(paths, p["feed"], p["plunge"], RAPID)}
    op.stale = False
    if not paths:
        return [tr("{op}: the cutter is too big for the stock; nothing is left to mill."
                   ).format(op=op.name)]
    return []


def _compute_2d(op, drawing) -> list:
    """A 2.5D operation: the worksheet as G-code, or the note that says it was skipped."""
    if drawing is None:
        return [tr("{op} needs the worksheet, and there is none; it is skipped."
                   ).format(op=op.name)]
    p = _numbers(op)
    safe_z, compensate = float(p["safe_z"]), bool(p["compensate"])
    try:
        text = gcode_mill.grbl_mill(drawing, safe_z=safe_z, compensate=compensate)
    except ValueError as e:
        return [tr("{op} was not computed: {why}.").format(op=op.name, why=e)]
    op.result = {"paths": [], "stock": None, "tool": None,
                 "lines": _strip(text, _head_2d(safe_z), _footer(safe_z)),
                 "info": gcode_mill.mill_estimate(drawing, safe_z=safe_z, rapid=RAPID,
                                                  compensate=compensate)}
    op.stale = False
    return []


# --------------------------------------------------------------------------
#  the text for the machine
# --------------------------------------------------------------------------

def _head_3d(cutter, p) -> list:
    """The lines `toolpath3d.to_gcode` begins its program with; the job writes them itself."""
    return [f"; Volura {__version__}",
            f"; {cutter.kind} tool {_num(cutter.diameter)} mm",
            "G21", "G90", "G17", f"G0 Z{_num(p['safe_z'])}",
            f"M3 S{int(round(p['rpm']))}", "G4 P2"]


def _head_2d(safe_z) -> list:
    """The lines `gcode_mill.grbl_mill` begins its program with."""
    return [f"; Volura {__version__}", "G21", "G90", "G17", f"G0 Z{_num(safe_z)}"]


def _footer(safe_z) -> list:
    """The lines a mill program ends with: the cutter up, the spindle stopped, the table home."""
    return [f"G0 Z{_num(safe_z)}", "M5", "G0 X0 Y0"]


def _strip(text, head, foot) -> list:
    """The lines of a program without its own header and footer; they stand around the job."""
    lines = text.splitlines()
    if head and lines[:len(head)] == head:
        lines = lines[len(head):]
    if foot and lines[-len(foot):] == foot:
        lines = lines[:-len(foot)]
    return lines


def _lines_3d(paths, cutter, p, stock, surface=None) -> list:
    """The cutting lines of one 3D operation, as `toolpath3d.to_gcode` writes them."""
    text = toolpath3d.to_gcode(paths, cutter, p["feed"], p["plunge"], p["rpm"], p["safe_z"],
                               stock, surface=surface)
    return _strip(text, _head_3d(cutter, p), _footer(p["safe_z"]))


def gcode(job) -> str:
    """The whole job as one program for the machine: every enabled operation that is computed.

    The operations follow in the order of the job; where the cutter changes the program says
    so and writes `M6 T<n>` with the number of that cutter in the mill. An operation that was
    never computed, one that is switched off and one whose cutter is gone are not in it.
    """
    lines = [f"; Volura {__version__}", "; CAM job", "G21", "G90", "G17"]
    safe, current = 0.0, None
    for op in job.operations:
        if not op.enabled or not op.result:
            continue
        tool = job.tool(op.tool_id)
        if tool is None:
            continue
        if tool.id != current:
            number = next((i + 1 for i, t in enumerate(job.tools) if t.id == tool.id), 1)
            lines += [f"; {tool.kind} tool {_num(tool.diameter)} mm", f"M6 T{number}"]
            current = tool.id
        p = _numbers(op)
        safe = max(safe, float(p["safe_z"]))
        lines.append(f"; {op.name}")
        if op.kind == MILL_2D:
            lines += op.result["lines"]      # the layers of the worksheet start the spindle
        else:
            lines += [f"G0 Z{_num(p['safe_z'])}", f"M3 S{int(round(p['rpm']))}", "G4 P2"]
            lines += op.result["lines"]
    if current is None:
        return ""
    lines += _footer(safe)
    return "\n".join(lines) + "\n"


def estimate(job) -> dict:
    """What the job costs: the seconds of every enabled operation that is computed, and the total.

    The seconds, the millimetres cut and the millimetres travelled are the ones `compute`
    measured for each operation; an operation that is off or that was not computed costs
    nothing here.

    {"seconds", "cut_mm", "travel_mm", "operations": {op id: seconds}}
    """
    per, cut, travel = {}, 0.0, 0.0
    for op in job.operations:
        if not op.enabled or not op.result:
            continue
        info = op.result.get("info") or {}
        per[op.id] = float(info.get("seconds", 0.0))
        cut += float(info.get("cut_mm", 0.0))
        travel += float(info.get("travel_mm", 0.0))
    return {"seconds": sum(per.values()), "cut_mm": cut, "travel_mm": travel,
            "operations": per}


# --------------------------------------------------------------------------
#  the job as data
# --------------------------------------------------------------------------

def to_dict(job) -> dict:
    """The job as plain JSON-able data; the toolpaths are not in it, they are computed again."""
    return {
        "stock": {"kind": job.stock.kind, "margin": job.stock.margin,
                  "size": [float(c) for c in _size(job.stock.size)],
                  "origin": job.stock.origin, "material": job.stock.material},
        "tools": [{"id": t.id, "name": t.name, "kind": t.kind, "diameter": t.diameter,
                   "flutes": t.flutes, "length": t.length} for t in job.tools],
        "operations": [{"id": op.id, "name": op.name, "kind": op.kind, "tool_id": op.tool_id,
                        "params": dict(op.params), "parts": list(op.parts),
                        "enabled": bool(op.enabled)} for op in job.operations],
    }


def from_dict(d) -> CamJob:
    """A job from data as `to_dict` writes it; unknown keys are ignored and bad values default.

    A file of an older Volura, or a section that was edited by hand, still loads: what is not
    there or not readable becomes the default of its place, and the job comes back empty.
    """
    job = CamJob()
    if not isinstance(d, dict):
        return job
    s = d.get("stock")
    if isinstance(s, dict):
        job.stock = CamStock(kind=_one_of(s.get("kind"), STOCK_KINDS, "box_around"),
                             margin=_value(s.get("margin"), 2.0), size=_size(s.get("size")),
                             origin=_one_of(s.get("origin"), STOCK_ORIGINS, "stock_top_centre"),
                             material=str(s.get("material") or "softwood"))
    for t in d.get("tools") or []:
        if not isinstance(t, dict):
            continue
        kind = _one_of(t.get("kind"), TOOL_KINDS, "flat")
        job.tools.append(CamTool(id=_int(t.get("id"), _next_id(job.tools)),
                                 name=str(t.get("name") or _tool_name(kind)), kind=kind,
                                 diameter=_value(t.get("diameter"), 6.0),
                                 flutes=_int(t.get("flutes"), 4),
                                 length=_value(t.get("length"), 20.0)))
    for o in d.get("operations") or []:
        if not isinstance(o, dict):
            continue
        kind = _one_of(o.get("kind"), OPERATION_KINDS, ROUGH_3D)
        parts = o.get("parts")
        job.operations.append(CamOperation(
            id=_int(o.get("id"), _next_id(job.operations)), name=str(o.get("name") or ""),
            kind=kind, tool_id=_int(o.get("tool_id"), 0), params=_params(kind, o.get("params")),
            parts=list(parts) if isinstance(parts, list) and parts else ["all"],
            enabled=bool(o.get("enabled", True))))
    return job


def _int(got, default) -> int:
    """A whole number from a file, and the default when it is not one."""
    try:
        return int(got)
    except (TypeError, ValueError):
        return default