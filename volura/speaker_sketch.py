"""Sketches of speaker cabinets: a cut through the side, the front at the left, drawn from the
geometry Volura builds.

A box shows its walls, the driver at its own height and size, the port as it is built - a
tube, a slot along the bottom (folded up the back when it has to), corner ducts - the plate of
a passive radiator in the panel it sits in - the window braces and a recessed front; a horn is
the section `speaker_horn.horn_section` works out, with its folds, its reflectors, the driver
and the mouth; a top is its woofer box with the waveguide in the front and the horn driver
behind it. `draw_design` paints a design, `draw` the default design of a cabinet type (for the
small pictures of the combo box), `icon` makes one of those
and `CabinetSketch` is the widget under the combo box that follows the design being edited.
Everything is QPainter in the colours of the theme, so a dark theme needs no other pictures.
"""
from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QSizePolicy, QWidget

from . import (speaker_bandpass as bp, speaker_bandpass_cab as bpc, speaker_box as sb,
               speaker_horn as sh, speaker_hornload as hl, speaker_top as st, theme)
from .speaker_drivers import known_drivers

#: the kinds the dialog offers, as its combo box names them
KINDS = ("sealed", "vented", "passive", "front_horn", "tapped_horn", "top", "hl_top",
         "bandpass")
_DEFAULTS: dict = {}


def _colours():
    dark = theme.is_dark()
    return {"wood": QColor("#c08a55" if dark else "#b9844f"),
            "edge": QColor("#e2c39c" if dark else "#6b4a2b"),
            "air": QColor("#3a4250" if dark else "#e7f0fa"),
            "dead": QColor("#7a5a3a" if dark else "#d9bf9f"),
            "flow": theme.qcolor("info"),
            "cone": QColor("#d5d8dd" if dark else "#3b4048"),
            "magnet": QColor("#8a9099" if dark else "#6b7280"),
            "guide": QColor("#9aa3b0" if dark else "#c7ccd3")}


def default_design(kind: str):
    """The design the dialog starts with for a cabinet type: the first sub Volura knows."""
    got = _DEFAULTS.get(kind)
    if got is not None:
        return got
    subs = [d for d in known_drivers() if d.kind == "sub"] or known_drivers()
    woofers = [d for d in known_drivers() if d.kind == "woofer"] or subs
    mids = [d for d in known_drivers() if d.kind == "midbass"] or woofers
    drv = subs[0]
    if kind in ("sealed", "vented"):
        out = sb.align(sb.Design(drv, box=kind, alignment="flat", port_kind="slot"))
    elif kind == "passive":
        # the closed box with a plate in the front instead of a duct: the round numbers of a
        # 15" unit, so that the picture of the type is the picture of a tuned radiator
        pr = sb.Design(drv, box="passive", alignment="manual", vb=45.0,
                       pr_mms=60.0, pr_vas=120.0, pr_qms=6.0, pr_xmax=8.0)
        out = pr.with_(pr_added=sb.pr_added_for(pr, 40.0))
    elif kind in ("front_horn", "tapped_horn"):
        out = sh.align(sh.Design(drv, horn="front" if kind == "front_horn" else "tapped"))
    elif kind == "hl_top":
        # a fixed flare: the picture of the type may not wait for the search of `align`
        out = hl.Design(mids[0], st.default_cd(), alignment="manual", length=450.0)
    elif kind == "bandpass":
        # a 4th order with the chambers the rules fill in, for the same reason
        out = bp.Design(drv)
    else:
        out = st.Design(woofers[-1], st.default_cd())
    _DEFAULTS[kind] = out
    return out


class _View:
    """From millimetres of the section (u from the inside of the front back, v from the inside
    of the bottom up) to pixels of `rect`, the whole cabinet fitted in with a margin."""

    def __init__(self, rect: QRectF, u0: float, u1: float, v0: float, v1: float):
        w, h = max(1.0, u1 - u0), max(1.0, v1 - v0)
        margin = 0.06 * min(rect.width(), rect.height())
        self.s = min((rect.width() - 2 * margin) / w, (rect.height() - 2 * margin) / h)
        self.x0 = rect.center().x() - 0.5 * w * self.s - u0 * self.s
        self.y0 = rect.center().y() + 0.5 * h * self.s + v0 * self.s

    def pt(self, u: float, v: float) -> QPointF:
        return QPointF(self.x0 + u * self.s, self.y0 - v * self.s)

    def rect(self, u0: float, v0: float, u1: float, v1: float) -> QRectF:
        a, b = self.pt(min(u0, u1), max(v0, v1)), self.pt(max(u0, u1), min(v0, v1))
        return QRectF(a, b)

    def poly(self, pts) -> QPolygonF:
        return QPolygonF([self.pt(float(u), float(v)) for u, v in pts])


def _wood(p: QPainter, c: dict, shape):
    p.setPen(QPen(c["edge"], 1.0))
    p.setBrush(c["wood"])
    if isinstance(shape, QRectF):
        p.drawRect(shape)
    else:
        p.drawPolygon(shape)


def _arrow(p: QPainter, view: _View, pts: list, c: dict, width: float):
    """The way the air goes out: a line through `pts` with a head at the end."""
    p.setPen(QPen(c["flow"], width, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    p.setBrush(Qt.NoBrush)
    path = QPainterPath(view.pt(*pts[0]))
    for u, v in pts[1:]:
        path.lineTo(view.pt(u, v))
    p.drawPath(path)
    a, b = view.pt(*pts[-2]), view.pt(*pts[-1])
    dx, dy = b.x() - a.x(), b.y() - a.y()
    n = max(1e-6, math.hypot(dx, dy))
    ux, uy = dx / n, dy / n
    hd = 3.0 * width
    p.setBrush(c["flow"])
    p.setPen(Qt.NoPen)
    p.drawPolygon(QPolygonF([QPointF(b.x() + ux * hd, b.y() + uy * hd),
                             QPointF(b.x() - uy * hd, b.y() + ux * hd),
                             QPointF(b.x() + uy * hd, b.y() - ux * hd)]))


def _driver(p: QPainter, view: _View, u: float, v: float, dia: float, depth: float, c: dict,
            facing: float = 1.0):
    """A cone driver from the side: its front at `u`, its centre at height `v`."""
    depth = max(0.25 * dia, min(depth, 0.7 * dia)) if depth > 0 else 0.45 * dia
    cone = [(u, v - dia / 2), (u, v + dia / 2), (u + facing * 0.6 * depth, v + dia / 6),
            (u + facing * 0.6 * depth, v - dia / 6)]
    p.setPen(QPen(c["edge"], 1.0))
    p.setBrush(c["cone"])
    p.drawPolygon(view.poly(cone))
    m = dia / 3.0
    a = u + facing * 0.6 * depth
    b = u + facing * depth
    p.setBrush(c["magnet"])
    p.drawRect(view.rect(a, v - m / 2, b, v + m / 2))


def _radiator(p: QPainter, view: _View, c: dict, t: float, D: float, v0: float, v1: float):
    """The radiator in the front wall, edge on: the plate in the cut, the flange over the wall
    and the mass on the diaphragm; a cone has neither the flange nor the mass."""
    flange = max(6.0, 0.10 * D)
    p.setPen(QPen(c["edge"], 1.0))
    p.setBrush(c["cone"])                                          # the diaphragm
    p.drawRect(view.rect(-t - flange, v0, 0.0, v1))
    p.setBrush(c["magnet"])                                        # the mass upon it
    p.drawRect(view.rect(-t - flange, v0 + 0.2 * (v1 - v0), -t - 0.45 * flange,
                         v1 - 0.2 * (v1 - v0)))


def _hidden_holes(got: dict, D: float, H: float, t: float) -> list:
    """The holes of the radiators that the cut does not meet, as (u0, v0, u1, v1) in millimetres
    of the section: the plate in the back wall, behind the cut, and the hole in a side wall seen
    through the box. A radiator in the baffle is met by the cut and drawn whole, so it is not
    here; the first of a group is drawn, they all stand at the same height.
    """
    if not got:
        return []
    seat = 0.5 * float(got["shape"]["seat"])
    out = []
    for key, places in got["groups"]:
        if key == "front" or not places:
            continue
        u, v = places[0]
        v0, v1 = max(0.0, float(v) - seat), min(H, float(v) + seat)
        if key == "back":
            out.append((D, v0, D + t, v1))
        else:
            out.append((max(-t, float(u) - t - seat), v0, min(D + t, float(u) - t + seat), v1))
    return out


def _walls(p: QPainter, view: _View, c: dict, D: float, H: float, t: float, recess: float,
           openings=()):
    """The bottom, the lid, the back and the front of a box of inside D x H, the front `recess`
    behind the edges, with holes in the front for every (v0, v1) of `openings`."""
    r = max(0.0, recess)
    _wood(p, c, view.rect(-t - r, -t, D + t, 0.0))                 # bottom
    _wood(p, c, view.rect(-t - r, H, D + t, H + t))                # lid
    _wood(p, c, view.rect(D, 0.0, D + t, H))                       # back
    edges = sorted((max(0.0, a), min(H, b)) for a, b in openings if b > a)
    v = 0.0
    for a, b in edges + [(H, H)]:
        if a > v:
            _wood(p, c, view.rect(-t, v, 0.0, a))                  # the front between holes
        v = max(v, b)


def _box(p: QPainter, rect: QRectF, design, top: bool = False):
    c = _colours()
    cab = st.cabinet(design) if top else sb.cabinet(design)
    d = cab["design"]                                              # the box itself
    bw, D, H = (float(x) for x in cab["inner"])
    t = float(cab["thickness"])
    r = float(getattr(d, "recess", 0.0))
    view = _View(rect, -t - r, D + t, -t, H + t)
    lw = max(1.0, 0.012 * min(rect.width(), rect.height()))
    p.setPen(Qt.NoPen)
    p.setBrush(c["air"])
    p.drawRect(view.rect(0.0, 0.0, D, H))
    lay = cab["layout"] if top else sb.driver_layout(d, bw, H, cab["port"], cab["inner"])
    p_, layout = cab["port"], cab["port_layout"]
    openings, out = [], []
    m = sb.port_mouth(d, p_, cab["inner"]) if p_ is not None and layout != "refused" else None
    if m is not None:
        L = sb._duct_length(cab)
        if m["kind"] == "round":
            dia = float(m["diameter"])
            for _cx, cy in lay.get("port", [])[:1]:
                openings.append((cy - dia / 2, cy + dia / 2))
                wall = max(1.5, sb.PORT_WALL)
                _wood(p, c, view.rect(-t, cy + dia / 2, L, cy + dia / 2 + wall))
                _wood(p, c, view.rect(-t, cy - dia / 2 - wall, L, cy - dia / 2))
                out = [(L * 0.9, cy), (-t - r - 0.05 * D, cy)]
        elif m["kind"] == "slot" and m.get("side") == "bottom":
            n = float(m["narrow"])
            openings.append((0.0, n))
            if layout == "folded":
                l1, l2 = cab["port_legs"]
                _wood(p, c, view.rect(0.0, n, D - n - t, n + t))           # the shelf
                _wood(p, c, view.rect(D - n - t, n, D - n, n + l2))        # the leg up the back
                out = [(D - n / 2, n + l2 * 0.9), (D - n / 2, n / 2), (-t - r - 0.05 * D, n / 2)]
            else:
                _wood(p, c, view.rect(0.0, n, L, n + t))
                out = [(L * 0.9, n / 2), (-t - r - 0.05 * D, n / 2)]
        elif m["kind"] == "slot":
            # a slot up the side of the box: its mouth is a strip over the whole height of the
            # front, at the side - in the middle of the box the cut does not meet it
            out = [(0.6 * D, 0.5 * H), (-t - r - 0.05 * D, 0.5 * H)]
        else:
            # corner ducts lie in the four corners of the front, at the sides: the cut through
            # the middle does not meet them, so they are drawn dashed, behind it
            leg = float(m["width"])
            p.setPen(QPen(c["edge"], 1.0, Qt.DashLine))
            p.setBrush(Qt.NoBrush)
            for v0, v1 in ((0.0, leg), (H - leg, H)):
                p.drawRect(view.rect(0.0, v0, L, v1))
            out = [(L * 0.9, leg / 2), (-t - r - 0.05 * D, leg / 2)]
    if top:
        w = st.waveguide(st.clamp(design))
        cz = float(cab["cd_center"][1])
        mh, L = float(w["mouth_h"]), float(w["L"])
        openings.append((cz - mh / 2, cz + mh / 2))
    # a radiator takes the place of the mouth of a duct: the cut meets the plate in the front,
    # while a plate in the back wall or a hole in a side wall lies behind the cut and is drawn
    # dashed as the corner ducts are
    got = None if top else sb.radiator_places(d, cab["inner"], t, lay)
    pr, hints = None, []
    if got:
        seat = 0.5 * float(got["shape"]["seat"])
        band = [q for key, places in got["groups"] if key == "front" for q in places]
        if band:
            pr = (max(0.0, float(band[0][1]) - seat), min(H, float(band[0][1]) + seat))
        hints = _hidden_holes(got, D, H, t)
    elif not top and d.box == "passive" and d.has_radiator:
        pr = (0.06 * H, 0.46 * H)       # the plate of a tuned radiator nobody has bought yet
    if pr is not None:
        openings.append(pr)
    _walls(p, view, c, D, H, t, r, openings)
    if pr is not None:
        _radiator(p, view, c, t, D, pr[0], pr[1])
    if hints:
        p.setPen(QPen(c["edge"], 1.0, Qt.DashLine))
        p.setBrush(Qt.NoBrush)
        for (u0, v0, u1, v1) in hints:
            p.drawRect(view.rect(u0, v0, u1, v1))
    rim = sb.brace_rim(cab["inner"], t)
    for z in cab.get("braces", []):                                 # window braces, end on
        _wood(p, c, view.rect(0.0, z, rim, z + t))
        _wood(p, c, view.rect(D - rim, z, D, z + t))
    drv = d.driver
    od = float(sb._driver_od(drv))
    for _cx, cy in lay.get("drivers", [])[:1]:
        _driver(p, view, -t, cy, od, float(drv.depth), c)
    if top:
        throat = L - t
        u_m, u_t = -t, throat
        half, r0 = mh / 2, max(10.0, 0.06 * mh)
        path = QPainterPath(view.pt(u_m, cz + half))
        path.cubicTo(view.pt(u_m + 0.45 * L, cz + half), view.pt(u_t - 0.25 * L, cz + r0),
                     view.pt(u_t, cz + r0))
        path.lineTo(view.pt(u_t, cz - r0))
        path.cubicTo(view.pt(u_t - 0.25 * L, cz - r0), view.pt(u_m + 0.45 * L, cz - half),
                     view.pt(u_m, cz - half))
        path.closeSubpath()
        p.setPen(QPen(c["edge"], 1.0))
        p.setBrush(c["guide"])
        p.drawPath(path)
        body = max(3 * r0, 0.25 * mh)
        p.setBrush(c["magnet"])
        p.drawRect(view.rect(u_t, cz - body / 2, u_t + min(0.6 * body, D - u_t), cz + body / 2))
    if out:
        _arrow(p, view, out, c, lw)


def _horn(p: QPainter, rect: QRectF, design):
    c = _colours()
    sec = sh.horn_section(design)
    D, H, t = float(sec["depth"]), float(sec["height"]), float(sec["thickness"])
    view = _View(rect, -t, D + t, -t, H + t)
    lw = max(1.0, 0.012 * min(rect.width(), rect.height()))
    p.setPen(Qt.NoPen)
    p.setBrush(c["dead"])                     # what is no horn is closed off inside the box
    p.drawRect(view.rect(0.0, 0.0, D, H))
    p.setBrush(c["air"])
    for loop in sec["air"]:
        p.drawPolygon(view.poly(loop))
    mouth = sec["mouth"]
    _walls(p, view, c, D, H, t, 0.0, [(mouth["v0"], mouth["v1"])])
    for loop in sec["wood"]:
        _wood(p, c, view.poly(loop))
    # the driver stands in the board that closes its chamber: its cone fires on along the fold
    # the chamber is the start of, so its front is the side of the board that faces that way
    # and its body reaches back into the chamber
    drv = sec["driver"]
    plan = sh.cabinet(design)["plan"]
    fire = 1.0 if plan["bands"][plan["chamber_band"]]["front"] else -1.0
    depth = float(sh.cabinet(design)["design"].driver.depth) or 0.4 * float(drv["dia"])
    _driver(p, view, drv["u"] + fire * 0.5 * t, drv["v"], float(drv["dia"]), depth, c,
            facing=-fire)
    vm = 0.5 * (mouth["v0"] + mouth["v1"])
    _arrow(p, view, [(0.25 * D, vm), (-t - 0.06 * D, vm)], c, lw)


def _hl_top(p: QPainter, rect: QRectF, design):
    c = _colours()
    cab = hl.cabinet(design)
    _bw, D, H = (float(v) for v in cab["inner"])
    t = float(cab["thickness"])
    view = _View(rect, -t, D + t, -t, H + t)
    lw = max(1.0, 0.012 * min(rect.width(), rect.height()))
    m, a = float(cab["mouth"]), float(cab["throat"])
    cz, plate = float(cab["mouth_center"][1]), float(cab["plate_at"])
    cw, ch = (float(v) for v in cab["waveguide_mouth"])
    y_cd = float(cab["cd_center"][1])
    p.setPen(Qt.NoPen)
    p.setBrush(c["dead"])                         # the corners are air that does not breathe
    p.drawRect(view.rect(0.0, 0.0, D, H))
    p.setBrush(c["air"])                          # the flare: straight from mouth to throat
    p.drawPolygon(view.poly([(0.0, cz - 0.5 * m), (0.0, cz + 0.5 * m),
                             (plate, cz + 0.5 * a), (plate, cz - 0.5 * a)]))
    _wood(p, c, view.rect(plate, cz + 0.5 * a, plate + t, H))       # the throat plate, either
    _wood(p, c, view.rect(plate, 0.0, plate + t, cz - 0.5 * a))     # side of the throat hole
    _walls(p, view, c, D, H, t, 0.0,
           [(cz - 0.5 * m, cz + 0.5 * m), (y_cd - 0.5 * ch, y_cd + 0.5 * ch)])
    # the printed waveguide hangs through the front into the flare, the horn driver behind it
    back = min(max(0.0, float(st.waveguide(hl.top_design(design))["L"])), plate)
    p.setPen(QPen(c["edge"], 1.0))
    p.setBrush(c["guide"])
    p.drawRect(view.rect(-t, y_cd - 0.5 * ch, back, y_cd + 0.5 * ch))
    body = max(0.3 * ch, 0.05 * D)
    p.setBrush(c["magnet"])
    p.drawRect(view.rect(back, y_cd - 0.5 * body, min(float(D), back + body),
                         y_cd + 0.5 * body))
    drv = cab["design"].driver
    _driver(p, view, plate, cz, float(drv.cutout) or 0.4 * m, float(drv.depth), c, facing=-1.0)
    _arrow(p, view, [(0.3 * plate, cz), (-t - 0.06 * D, cz)], c, lw)


def _bandpass(p: QPainter, rect: QRectF, design):
    """A bandpass from the side: one cabinet with an inner baffle between the two chambers, the
    driver standing in it with its magnet in the rear one, and the port of every chamber out
    through the board it is cut in."""
    c = _colours()
    cab = bpc.cabinet(design)
    _bw, D, H = (float(v) for v in cab["inner"])
    t = float(cab["thickness"])
    view = _View(rect, -t, D + t, -t, H + t)
    lw = max(1.0, 0.012 * min(rect.width(), rect.height()))
    p.setPen(Qt.NoPen)
    p.setBrush(c["air"])
    p.drawRect(view.rect(0.0, 0.0, D, H))
    _walls(p, view, c, D, H, t, 0.0)
    z = float(cab["baffle_z"]) - t               # the baffle between the two chambers
    _wood(p, c, view.rect(0.0, z, D, z + t))
    drv = cab["design"].driver
    seat = max(1.0, float(drv.cutout) or 0.4 * D)
    depth = max(0.0, float(drv.depth) or 0.0)
    cx = 0.5 * D
    p.setBrush(c["cone"])                        # the cone above the baffle, its front up
    p.drawRect(view.rect(cx - 0.5 * seat, z + t, cx + 0.5 * seat, z + t + 0.35 * seat))
    p.setBrush(c["magnet"])                      # and the magnet that hangs in the rear one
    p.drawRect(view.rect(cx - 0.4 * seat, max(0.0, z - depth), cx + 0.4 * seat, z))
    for port in cab["ports"]:
        front = port["chamber"] == "front"
        wide = max(2.0, float(port.get("width") or port["diameter"]))
        length = min(float(port["length"]), H)
        u0 = 0.5 * float(cab["outer"][0]) - t - 0.5 * wide
        v0, v1 = ((H - length, H) if front else (0.0, length))
        p.setPen(QPen(c["edge"], 1.0))
        p.setBrush(Qt.NoBrush)
        p.drawRect(view.rect(u0, v0, u0 + wide, v1))
        v_out = H + t + 0.06 * D if front else -t - 0.06 * D
        _arrow(p, view, [(u0 + 0.5 * wide, 0.5 * (v0 + v1)), (u0 + 0.5 * wide, v_out)], c, lw)


def draw_design(p: QPainter, rect: QRectF, design):
    """Paint the cut through this design's cabinet into `rect`."""
    p.save()
    p.setRenderHint(QPainter.Antialiasing, True)
    try:
        if isinstance(design, hl.Design):
            _hl_top(p, rect, design)
        elif isinstance(design, st.Design):
            _box(p, rect, design, top=True)
        elif isinstance(design, sh.Design):
            _horn(p, rect, design)
        elif isinstance(design, bp.Design):
            _bandpass(p, rect, design)
        else:
            _box(p, rect, design)
    finally:
        p.restore()


def draw(p: QPainter, rect: QRectF, kind: str):
    """Paint the cut through the default cabinet of a type into `rect`."""
    draw_design(p, rect, default_design(kind if kind in KINDS else "vented"))


def icon(kind: str, size: QSize = QSize(40, 32)) -> QIcon:
    """The small picture of a cabinet type, for the combo box."""
    pix = QPixmap(size)
    pix.fill(Qt.transparent)
    p = QPainter(pix)
    try:
        draw(p, QRectF(0, 0, size.width(), size.height()), kind)
    except Exception:          # a picture may never keep the dialog from opening
        pass
    p.end()
    return QIcon(pix)


class CabinetSketch(QWidget):
    """The cut through the cabinet being designed, under the combo box of its type."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.kind = "vented"
        self.design = None
        self.setMinimumHeight(150)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setAccessibleName("cabinet sketch")

    def set_kind(self, kind: str):
        """Show the default cabinet of a type until the design itself is known."""
        self.kind = kind if kind in KINDS else "vented"
        self.design = None
        self.update()

    def set_design(self, design):
        """Show this design; the type follows from it."""
        self.design = design
        if isinstance(design, hl.Design):
            self.kind = "hl_top"
        elif isinstance(design, bp.Design):
            self.kind = "bandpass"
        elif isinstance(design, st.Design):
            self.kind = "top"
        elif isinstance(design, sh.Design):
            self.kind = "tapped_horn" if design.horn == "tapped" else "front_horn"
        else:
            self.kind = design.box if design.box in KINDS else "vented"
        self.update()

    def sizeHint(self) -> QSize:
        return QSize(220, 160)

    def paintEvent(self, _event):
        p = QPainter(self)
        try:
            if self.design is not None:
                draw_design(p, QRectF(self.rect()), self.design)
            else:
                draw(p, QRectF(self.rect()), self.kind)
        except Exception:      # a design that cannot be built simply shows no picture
            pass
        p.end()
