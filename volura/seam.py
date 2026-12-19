"""The Z seam of one part: where the thin vertical line of the print starts on that part.

CuraEngine has no painted seams, but `z_seam_type`, `z_seam_position`, `z_seam_x`, `z_seam_y` and
`z_seam_relative` are `settable_per_mesh` in its fdmprinter definitions, so one part can say where
its seam sits while the rest of the print keeps the seam of the slice dialog. Volura hands those
settings to the engine the way every per-mesh setting travels: kept in `g.meta["mesh_settings"]`,
read by `ops.parts` as `Part.mesh_settings` and kept by `slicer.per_mesh_settings` for that one
mesh.

The names and the values were checked against the definition that ships with the engine
(`curaengine/resources/definitions/fdmprinter.def.json`, CuraEngine 5.14): "User Specified" there
is `z_seam_type` "back" with `z_seam_x` / `z_seam_y` in millimetres of the bed and
`z_seam_relative` False, and the other modes are the choices of `slice_dialog.SEAMS`.

No Qt in this file.
"""
from __future__ import annotations

import numpy as np

from .i18n import tr, tr_noop

#: the seam choices of one part, in the order the dialog shows them
MODES = ("profile", "sharpest", "back", "random", "shortest", "point")

#: the CuraEngine keys a seam of a part writes; "profile" removes them all again
SEAM_KEYS = ("z_seam_type", "z_seam_position", "z_seam_corner", "z_seam_x", "z_seam_y",
             "z_seam_relative", "z_seam_on_vertex")

#: how far the point of a selected face stands out of the part (mm): the seam runs up the side,
#: so the point goes just past the face and the engine takes the wall point nearest to it
OUTWARD = 1.0

#: how much of vertical a face normal may still be for its seam to be asked for: a face whose
#: normal lies within this many degrees of vertical is a lid or a floor, not a side
_FLAT_COS = 0.8660254037844386          # cos(30°)


def settings_for(mode: str, point=None) -> dict:
    """The CuraEngine settings of one part for its seam `mode`, `point` (mm, XY) for "point".

    "profile" asks for nothing - the keys are removed from the part instead (see `set_seam`) - and
    the other modes are the settings of `slice_dialog.SEAMS` under their CuraEngine keys. The
    point of "point" is `z_seam_x` / `z_seam_y` with `z_seam_relative` False: the engine reads
    them in the coordinates of the model once the print has been placed on the bed (see
    `slicer.place_on_bed`), so the caller hands over the point in whatever frame it has - relative
    to the middle of the part, as `set_seam` keeps it.
    """
    if mode == "profile":
        return {}
    if mode == "point":
        if point is None:
            raise ValueError("a seam at a point needs the point")
        return {"z_seam_type": "back", "z_seam_x": float(point[0]),
                "z_seam_y": float(point[1]), "z_seam_relative": False}
    from .slice_dialog import SEAMS          # the labels and the values live there, not here
    kinds = {"sharpest": "sharpest_corner", "back": "back", "random": "random",
             "shortest": "shortest"}
    kind = kinds.get(mode)
    if kind is None:
        raise ValueError(f"unknown seam mode: {mode}")
    for _label, k, extra in SEAMS:
        if k == kind:
            return {"z_seam_type": k, **extra}
    raise ValueError(f"the slice dialog knows no seam {mode}")


def label_of(mode: str) -> str:
    """The label of a seam mode as source text, the way the dialog and Entity Info show it."""
    if mode == "point":
        return tr_noop("At the selected face")
    from .slice_dialog import SEAMS
    order = {"profile": 0, "sharpest": 1, "back": 2, "random": 3, "shortest": 4}
    return SEAMS[order[mode]][0]


def _centre(g) -> tuple:
    """The middle of the part `g` in XY (mm); (0, 0) for a part without geometry."""
    bb = g.bbox()
    if bb is None:
        return (0.0, 0.0)
    return (0.5 * (float(bb[0][0]) + float(bb[1][0])),
            0.5 * (float(bb[0][1]) + float(bb[1][1])))


def set_seam(g, mode: str, point=None) -> None:
    """The seam of the part `g`: `mode`, with the `point` (mm, model coordinates) for "point".

    "profile" leaves the part to the seam of the print: the seam keys come out of
    `g.meta["mesh_settings"]` and every other mesh setting of the part stays (a flow test writes
    those too). The other modes mirror `settings_for` into `g.meta["mesh_settings"]` the same way.

    A point is kept relative to the middle of the part in XY, in `g.meta["seam"]`, so it moves
    with the part when the part is moved; the slice puts the middle of the part back in before the
    engine gets it (see `settings_at`). `seam_of` reads the point back in model coordinates.
    """
    if mode not in MODES:
        raise ValueError(f"unknown seam mode: {mode}")
    meta = g.meta if isinstance(g.meta, dict) else {}
    g.meta = meta
    rel = None
    if mode == "point":
        if point is None:
            raise ValueError("a seam at a point needs the point")
        cx, cy = _centre(g)
        rel = (float(point[0]) - cx, float(point[1]) - cy)
        meta["seam"] = {"mode": "point", "point": [rel[0], rel[1]]}
    elif mode == "profile":
        meta.pop("seam", None)
    else:
        meta["seam"] = {"mode": mode}
    keep = {}
    got = meta.get("mesh_settings")
    if isinstance(got, dict):
        keep = {k: v for k, v in got.items() if k not in SEAM_KEYS}
    merged = {**keep, **settings_for(mode, rel)}
    if merged:
        meta["mesh_settings"] = merged
    else:
        meta.pop("mesh_settings", None)


def seam_of(g) -> tuple:
    """`(mode, point)` of the part `g`: the seam it carries, ("profile", None) for none.

    `point` is where the custom seam of the part sits in model coordinates (mm, XY) right now -
    the point it was picked at, with the middle of the part added back - and None for every mode
    but "point". A meta of a hand-written file that is no seam reads as no seam.
    """
    meta = g.meta if isinstance(g.meta, dict) else None
    seam = (meta or {}).get("seam")
    mode = seam.get("mode") if isinstance(seam, dict) else None
    if mode not in MODES or mode in ("profile", None):
        return ("profile", None)
    if mode != "point":
        return (mode, None)
    pt = seam.get("point")
    if not isinstance(pt, (list, tuple)) or len(pt) != 2:
        return ("profile", None)
    try:
        rx, ry = float(pt[0]), float(pt[1])
    except (TypeError, ValueError):
        return ("profile", None)
    cx, cy = _centre(g)
    return ("point", (cx + rx, cy + ry))


def settings_at(settings, center) -> dict:
    """The seam point of `settings` moved from the middle of its part to `center` (mm, XY).

    A part carries its seam point relative to its own middle (see `set_seam`); the engine wants it
    in the coordinates of the model, so the middle of the part goes back in here. Settings without
    a point of their own come back as they are.
    """
    if not isinstance(settings, dict) or "z_seam_x" not in settings or "z_seam_y" not in settings:
        return settings
    out = dict(settings)
    out["z_seam_x"] = float(settings["z_seam_x"]) + float(center[0])
    out["z_seam_y"] = float(settings["z_seam_y"]) + float(center[1])
    return out


def point_from_face(ents, fid) -> tuple:
    """`(x, y)` (mm, model coordinates) of the seam point a selected face asks for.

    That is the centre of the area of the face, pushed 1 mm out of it along the horizontal
    direction of its normal: a seam runs up the side of a part, so a face that lies flat - one
    whose normal is within 30 degrees of vertical - is refused with a ValueError, and so is a face
    that is not there or has no area.
    """
    face = ents.F.get(fid)
    n = np.asarray(face.normal, dtype=float) if face is not None else np.zeros(3)
    ln = float(np.linalg.norm(n))
    if ln < 1e-9:
        raise ValueError(tr("Pick a side face; the seam runs up the side of the part"))
    n = n / ln
    if abs(n[2]) > _FLAT_COS:
        raise ValueError(tr("Pick a side face; the seam runs up the side of the part"))
    tri, _ = ents.face_triangles(fid)
    if not len(tri):
        raise ValueError(tr("Pick a side face; the seam runs up the side of the part"))
    w = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    total = float(w.sum())
    if total < 1e-12:
        raise ValueError(tr("Pick a side face; the seam runs up the side of the part"))
    # the centre of the area: every triangle counts by its area, and its middle is the mean of
    # its three corners
    centre = ((tri[:, 0] + tri[:, 1] + tri[:, 2]) * w[:, None]).sum(axis=0) / (3.0 * total)
    horiz = n.copy()
    horiz[2] = 0.0
    horiz /= np.linalg.norm(horiz)
    return (float(centre[0]) + OUTWARD * float(horiz[0]),
            float(centre[1]) + OUTWARD * float(horiz[1]))