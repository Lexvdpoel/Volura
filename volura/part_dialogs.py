"""The dialogs of the printable parts: the gear, the box and the small hardware.

The spur gear, the project box, the knob, the standoff, the label plate, the Braille label, the
QR code tag, the 3D text, the cable
clip, the print-in-place hinge and ball joint, the snap-fit clip, the battery holder, the storage
bin and its wall rack, the timing pulley and its idler. Each one starts at the values of Settings
and remembers the new ones; the actions that open them and the models they build live in
`volura/app.py`.

The dialog of the text or the logo that goes on a face of a part lives here too: it is not a part
of its own, but it is built the same way, with the same fields for the letters and the same way of
remembering what was chosen.
"""
from __future__ import annotations

import math
import os

from PySide6.QtCore import Qt, QPointF, QTimer
from PySide6.QtGui import (QBrush, QColor, QFont, QImage, QPainter, QPainterPath, QPen,
                           QPixmap, QPolygonF)
from PySide6.QtWidgets import (QCheckBox, QComboBox, QColorDialog, QDialog, QDialogButtonBox,
                               QDoubleSpinBox, QFileDialog, QFontComboBox, QFormLayout,
                               QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit, QPushButton,
                               QSizePolicy, QSpinBox, QWidget)

from . import (bag_clip, ball_joint, battery_holder, bearing_block, bin_rack, bit_holder, bracket,
               braille, cable_chain, cable_clip, cable_comb, cable_gland, cable_winder,
               card_holder, coaster, cookie_cutter, desk_hook, door_wedge, drawer_organizer,
               enclosure, face_text, face_texture, fan_guard, filament_clip, fonts, french_cleat, gears,
               gridfinity, grommet, hex_key_holder, hinge, hinge_place, hose_adapter, hose_clamp,
               kaleidoscope, kicad_board, knob, label_plate, lamp_shade, lithophane, loft, pegboard, pen_cup,
               phone_stand, planetary, plant_label, plant_pot, pulley, qr, screw_jar, snap_fit,
               soap_dish, spool_adapter, spring, standoff, storage_bin, text3d, theme, threads,
               tie_mount, tool_insert, vector_import, wall_hook, wind_meter, wrap_text)
from .geom import MeshData
from .i18n import tr, trn
from .panels import swatch


class SpurGearDialog(QDialog):
    """The "Spur Gear…" dialog: an involute gear wheel for the worksheet or the model.

    The teeth and the module together say how big the wheel is, the pressure angle how
    steep the flanks stand and the backlash how much play two wheels have against each
    other; those values come from the axle, the pinion and the material, so the dialog
    starts where the user left them (Settings) and remembers the new ones. Under the
    fields the wheel stands in figures, because that is what the user checks it against:
    the place in the box and the distance to the other axle.

    With `solid` the wheel is not cut from a sheet but printed, so the dialog also asks
    how thick the wheel has to be.
    """

    def __init__(self, win, solid=False):
        super().__init__(win)
        s = win.settings
        self.solid = bool(solid)
        self.setWindowTitle(tr("Spur Gear"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=0.5, suffix=" mm"):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(2)
            sp.setSingleStep(step)
            sp.setSuffix(suffix)
            sp.setValue(float(value))
            sp.valueChanged.connect(self._measure)
            return sp

        self.teeth = QSpinBox()
        self.teeth.setRange(gears.TEETH_MIN, gears.TEETH_MAX)
        self.teeth.setValue(s.gear_teeth)
        self.teeth.setToolTip(tr("Number of teeth on the wheel"))
        self.teeth.valueChanged.connect(self._measure)
        self.module = spin(gears.MODULE_MIN, gears.MODULE_MAX, s.gear_module, 0.5)
        self.module.setToolTip(tr("The pitch diameter per tooth: two wheels of the same "
                                  "module run against each other"))
        self.angle = spin(gears.ANGLE_MIN, gears.ANGLE_MAX, s.gear_angle, 0.5, "°")
        self.angle.setToolTip(tr("How steep the flanks stand; 20 degrees is the usual choice"))
        self.bore = spin(0.0, 200.0, s.gear_bore, 1.0)
        self.bore.setToolTip(tr("Diameter of the hole for the axle; zero leaves a solid wheel"))
        self.backlash = spin(0.0, 1.0, s.gear_backlash, 0.05)
        self.backlash.setToolTip(tr("The play of a pair of wheels on the pitch circle, so "
                                    "the flanks do not press on each other"))
        if self.solid:
            self.thickness = spin(1.0, 100.0, s.gear_thickness, 0.5)
            self.thickness.setToolTip(tr("How thick the printed wheel is"))
        self.info = QLabel()
        lay.addRow(tr("Teeth"), self.teeth)
        lay.addRow(tr("Module"), self.module)
        lay.addRow(tr("Pressure angle"), self.angle)
        lay.addRow(tr("Bore"), self.bore)
        lay.addRow(tr("Backlash"), self.backlash)
        if self.solid:
            lay.addRow(tr("Thickness"), self.thickness)
        lay.addRow(self.info)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)
        self._measure()

    def _measure(self):
        """The pitch and the outside diameter of the wheel as it stands in the fields."""
        m = float(self.module.value())
        d = gears.pitch_diameter(int(self.teeth.value()), m)
        self.info.setText(tr("<i>Pitch diameter {d} mm, outside diameter {o} mm</i>")
                          .format(d=f"{d:.2f}", o=f"{d + 2.0 * m:.2f}"))

    def options(self) -> dict:
        o = {"teeth": int(self.teeth.value()), "module": round(self.module.value(), 6),
             "angle": round(self.angle.value(), 6), "bore": round(self.bore.value(), 6),
             "backlash": round(self.backlash.value(), 6)}
        if self.solid:
            o["thickness"] = round(self.thickness.value(), 6)
        return o


class PulleyDialog(QDialog):
    """The "Timing Pulley…" dialog: a wheel a toothed belt runs in, or the smooth wheel it runs over.

    The belt and the number of teeth together say how big the wheel is, because a belt runs on its
    pitch line: 20 teeth of GT2 make a circle of 12.73 mm on that line and 12.22 mm over the teeth,
    which is what a supplier's table gives. The width is the width of the belt and the print
    clearance is what a printed groove gives a moulded belt tooth, so the wheel keeps the diameter
    of the table and only its grooves are cut wider and deeper. The collars keep the belt on the
    wheel, and the hub is what a toothed wheel is built around: it carries the bore for the axle,
    the flat that keeps the wheel from turning on a shaft that is filed flat and the set screw that
    clamps it there, whose nut is captured in a slot that is open at the top. An idler is the same
    wheel without teeth, smooth on the circle the back of its belt stands on, and bored for a 625
    bearing or for a bush.

    Under the fields the wheel stands in figures, and what is left of what was asked is said in the
    warning colour: a hub that had to grow around the bore, a flat the bore cannot carry, a hub too
    thin for the nut of a set screw and an idler that had to grow around its bearing. A belt whose
    grooves do not fit between their neighbours, and a bore that would eat the bottom of the
    grooves, cannot be made at all: the message says so and the dialog waits. The values come from
    Settings and are remembered.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Timing Pulley"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=0.5, dec=1):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(dec)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.kind = QComboBox()
        self.kind.addItem(tr("Toothed pulley"), "pulley")
        self.kind.addItem(tr("Smooth idler"), "idler")
        self.kind.setCurrentIndex(1 if s.pulley_idler else 0)
        self.kind.setToolTip(tr("A pulley has grooves the belt runs in; an idler is the smooth "
                                "wheel the belt runs over, against the side that has no teeth"))
        self.belt = QComboBox()
        for key, label in (("gt2", tr("GT2 (2 mm)")), ("gt3", tr("GT3 (3 mm)")),
                           ("htd3m", tr("HTD 3M (3 mm)"))):
            self.belt.addItem(label, key)
        self.belt.setCurrentIndex(max(0, self.belt.findData(str(s.pulley_profile))))
        self.belt.setToolTip(tr("The profile of the belt: its pitch, the shape of a tooth and the "
                                "depth of the groove belong together"))
        self.teeth = QSpinBox()
        self.teeth.setRange(pulley.TEETH_MIN, pulley.TEETH_MAX)
        self.teeth.setValue(int(s.pulley_teeth))
        self.teeth.setToolTip(tr("How many grooves the wheel is cut with, or how many teeth of the "
                                 "belt it runs over: this is what sets its diameter"))
        self.width = spin(pulley.BELT_MIN, pulley.BELT_MAX, s.pulley_width, 1.0)
        self.width.setToolTip(tr("How wide the belt is; the widths these belts come in are 6, 9, 10 "
                                 "and 15 mm"))
        self.clearance = spin(0.0, pulley.CLEAR_MAX, s.pulley_clearance, 0.05, 2)
        self.clearance.setToolTip(tr("How much wider and deeper a groove is printed, so a moulded "
                                     "belt tooth runs into it; the wheel keeps its diameter"))
        self.flanges = QComboBox()
        for value, label in (("none", tr("None")), ("one", tr("One side")),
                             ("both", tr("Both sides"))):
            self.flanges.addItem(label, value)
        self.flanges.setCurrentIndex(max(0, self.flanges.findData(str(s.pulley_flanges))))
        self.flanges.setToolTip(tr("The collars that keep the belt on the wheel; a smooth wheel "
                                   "always has one on each side"))
        self.flange = spin(pulley.FLANGE_MIN, pulley.FLANGE_MAX, s.pulley_flange)
        self.flange.setToolTip(tr("How far a collar stands past the teeth or past the smooth "
                                  "surface"))
        self.hub = QCheckBox(tr("Hub with a bore"))
        self.hub.setChecked(bool(s.pulley_hub))
        self.hub.setToolTip(tr("The boss the wheel is built around, with the hole for the axle in "
                               "it; without it the wheel is only a ring with collars"))
        self.hub_d = spin(pulley.HUB_MIN, pulley.HUB_MAX, s.pulley_hub_d, 1.0)
        self.hub_d.setToolTip(tr("How wide the hub is around the bore"))
        self.hub_h = spin(pulley.HUBH_MIN, pulley.HUBH_MAX, s.pulley_hub_h, 1.0)
        self.hub_h.setToolTip(tr("How far the hub stands above the wheel; a screw and its nut need "
                                 "room in it"))
        self.bore = spin(0.0, 30.0, s.pulley_bore, 0.5)
        self.bore.setToolTip(tr("The axle that turns in the middle of the wheel; zero leaves the "
                                "wheel solid and without a set screw"))
        self.bearing = QCheckBox(tr("625 bearing (16 mm)"))
        self.bearing.setChecked(bool(s.pulley_bearing))
        self.bearing.setToolTip(tr("A pocket for a 625 bearing instead of a plain hole: 16 mm "
                                   "across and 5 mm wide, open at the top"))
        self.flat = spin(0.0, 10.0, s.pulley_flat, 0.5, 2)
        self.flat.setToolTip(tr("How deep one side of the bore is filed flat, for a shaft that is "
                                "filed to match so the wheel cannot turn on it; 0 keeps it round"))
        self.screw = QCheckBox(tr("M3 set screw with captive nut"))
        self.screw.setChecked(bool(s.pulley_nut))
        self.screw.setToolTip(tr("A screw that runs through the hub into the bore and presses on "
                                 "the axle, with its nut captured in a slot that is open at the top "
                                 "and needs no support"))
        self.info = QLabel()
        self.info.setWordWrap(True)
        lay.addRow(tr("Wheel"), self.kind)
        lay.addRow(tr("Belt"), self.belt)
        lay.addRow(tr("Teeth"), self.teeth)
        lay.addRow(tr("Belt width"), self.width)
        lay.addRow(tr("Print clearance"), self.clearance)
        lay.addRow(tr("Collars"), self.flanges)
        lay.addRow(tr("Collar height"), self.flange)
        lay.addRow("", self.hub)
        lay.addRow(tr("Hub diameter"), self.hub_d)
        lay.addRow(tr("Hub height"), self.hub_h)
        lay.addRow(tr("Bore"), self.bore)
        lay.addRow("", self.bearing)
        lay.addRow(tr("D flat"), self.flat)
        lay.addRow("", self.screw)
        lay.addRow(self.info)
        for w in (self.width, self.clearance, self.flange, self.hub_d, self.hub_h, self.bore,
                  self.flat):
            w.valueChanged.connect(self._changed)
        for w in (self.kind, self.belt, self.flanges):
            w.currentIndexChanged.connect(self._changed)
        self.teeth.valueChanged.connect(self._changed)
        for w in (self.hub, self.bearing, self.screw):
            w.toggled.connect(self._changed)
        self.bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.bb.accepted.connect(self.accept)
        self.bb.rejected.connect(self.reject)
        lay.addRow(self.bb)
        self._changed()

    def _changed(self, *_):
        """What a wheel of these numbers really becomes, and what is taken from what was asked."""
        wheel = self._wheel()
        bear = self.bearing.isChecked() and not wheel
        self.flanges.setEnabled(wheel)
        for w in (self.hub, self.hub_d, self.hub_h, self.screw):
            w.setEnabled(wheel and (w is self.hub or self.hub.isChecked()))
        self.bearing.setEnabled(not wheel)
        self.bore.setEnabled(not bear)
        self.flat.setEnabled(not bear)
        try:
            n = pulley.sizes(**self.options())
        except ValueError as exc:
            self.info.setStyleSheet(f"color: {theme.color('warn')};")
            self.info.setText("<i>" + str(exc) + "</i>")
            self.bb.button(QDialogButtonBox.Ok).setEnabled(False)
            return
        self.bb.button(QDialogButtonBox.Ok).setEnabled(True)
        if n["idler"]:
            asked = pulley.idler_diameter(n["teeth"], n["profile"])
            parts = [tr("The belt runs over a smooth wheel of Ø{d:.2f} mm, which is how far the "
                        "back of a belt of {z} teeth of {name} stands under its own pitch circle; "
                        "{w:g} mm wide between collars of Ø{rf:.1f} mm and {tall:.1f} mm tall.")
                     .format(d=n["surface"], z=n["teeth"], name=n["profile"].upper(),
                             w=n["width"], rf=n["rf"], tall=n["height"])]
        else:
            parts = [tr("The belt runs on a pitch circle of Ø{pd:.2f} mm; the wheel is turned to "
                        "Ø{od:.2f} mm over its {z} grooves, which reach down to Ø{root:.1f} mm, and "
                        "is {w:g} mm wide between collars of Ø{rf:.1f} mm; it prints {tall:.1f} mm "
                        "tall.").format(pd=n["pitch_d"], od=n["od"], z=n["teeth"], root=n["root"],
                                        w=n["width"], rf=n["rf"], tall=n["height"])]
        warned = False
        if n["idler"] and n["bearing"] and n["surface"] > asked + 1e-6:
            warned = True
            parts.append(tr("A 625 bearing of 16 mm does not fit in a wheel of Ø{ask:.1f} mm, so "
                            "the wheel is made Ø{got:.1f} mm wide that the bearing stands in with "
                            "a wall.").format(ask=asked, got=n["surface"]))
        if not n["idler"] and n["hub"] and n["hub_d"] > self.hub_d.value() + 1e-6:
            warned = True
            if n["nut"] and 2.0 * (n["slot_x"] + pulley.NUT_WALL) > self.hub_d.value() + 1e-6:
                parts.append(tr("A hub of Ø{ask:g} mm has no room for a bore of Ø{bore:.1f} mm and "
                                "the nut of an M3 set screw behind a wall, so it is made "
                                "Ø{hd:.1f} mm.").format(ask=self.hub_d.value(), bore=n["bore"],
                                                        hd=n["hub_d"]))
            else:
                parts.append(tr("A hub of Ø{ask:g} mm leaves nothing around a bore of Ø{bore:.1f} "
                                "mm, so it is made Ø{hd:.1f} mm.").format(ask=self.hub_d.value(),
                                                                        bore=n["bore"],
                                                                        hd=n["hub_d"]))
        if 0.0 < n["flat"] < self.flat.value() - 1e-6:
            warned = True
            parts.append(tr("A flat of {ask:g} mm is more than a bore of Ø{bore:.1f} mm can carry, "
                            "so it becomes {got:.1f} mm.").format(ask=self.flat.value(),
                                                                  bore=n["bore"], got=n["flat"]))
        if self.screw.isChecked() and n["hub"] and n["screw"] <= 0.0:
            warned = True
            if n["bore"] <= 0.0:
                parts.append(tr("A wheel without a bore has nothing for a set screw to press on, "
                                "so it is made without one."))
            else:
                parts.append(tr("A hub of Ø{hd:.1f} mm that is {hh:.1f} mm high has no room under "
                                "its top for the nut of an M3 set screw: make the hub higher or "
                                "leave the screw out.").format(hd=n["hub_d"], hh=n["hub_h"]))
        self.info.setStyleSheet(f"color: {theme.color('warn')};" if warned else "")
        self.info.setText("<i>" + " ".join(parts) + "</i>")

    def _wheel(self) -> bool:
        """Whether the fields ask for a toothed wheel rather than for a smooth idler."""
        return self.kind.currentData() == "pulley"

    def options(self) -> dict:
        return {"idler": not self._wheel(), "profile": str(self.belt.currentData()),
                "teeth": int(self.teeth.value()), "width": round(self.width.value(), 6),
                "clearance": round(self.clearance.value(), 6),
                "flanges": str(self.flanges.currentData()) if self._wheel() else "both",
                "flange": round(self.flange.value(), 6),
                "hub": bool(self.hub.isChecked() and self._wheel()),
                "hub_d": round(self.hub_d.value(), 6), "hub_h": round(self.hub_h.value(), 6),
                "bore": round(self.bore.value(), 6), "flat": round(self.flat.value(), 6),
                "nut": bool(self.screw.isChecked() and self._wheel()),
                "bearing": bool(self.bearing.isChecked() and not self._wheel())}


class BearingBlockDialog(QDialog):
    """The "Bearing Block…" dialog: a housing for one ball bearing.

    The bearing is what the block holds: its bore, its outside and its width come from a table, and
    they set the shaft hole, the pocket and how deep the block is. The fit says how much wider the
    pocket is than the outside of the bearing, because a printed hole shrinks a little: a press fit
    holds the bearing fast, a snug one is pressed in by hand and a loose one lets it be pushed out
    again. The wall is the plastic that stays around the pocket and the lip the floor it stands on.

    The kind says how the block is bolted down: a pillow block stands on a base with two bolts
    through it, a flange is bolted from above with four or with two holes. The base is only there
    for a pillow block, and so are the slots that stretch its holes along the base; a base that is
    too shallow for the head of its screw is made deeper, and the line under the fields says what
    the block comes out at. The values come from Settings and are remembered.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Bearing block"))
        lay = QFormLayout(self)

        def spin(lo, hi, value):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(0.5)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.bearing = QComboBox()
        for name, (bore, outside, width) in bearing_block.BEARINGS.items():
            self.bearing.addItem(f"{name} - {bore:g} x {outside:g} x {width:g} mm", name)
        self.bearing.setCurrentIndex(max(0, self.bearing.findData(str(s.bearing_block_bearing))))
        self.bearing.setToolTip(tr("The ball bearing the block holds, as its bore, its outside and "
                                   "its width in millimetres"))
        self.kind = QComboBox()
        for value, label in (("pillow", tr("Pillow block")), ("flange4", tr("Flange, 4 holes")),
                             ("flange2", tr("Flange, 2 holes"))):
            self.kind.addItem(label, value)
        self.kind.setCurrentIndex(max(0, self.kind.findData(str(s.bearing_block_kind))))
        self.kind.setToolTip(tr("How the block is bolted down: a pillow block stands on a base "
                                "with two bolts through it, a flange is bolted from above with four "
                                "or with two holes"))
        self.fit = QComboBox()
        for value, label in (("press", tr("Press fit")), ("snug", tr("Snug")), ("loose", tr("Loose"))):
            self.fit.addItem(label, value)
        self.fit.setCurrentIndex(max(0, self.fit.findData(str(s.bearing_block_fit))))
        self.fit.setToolTip(tr("How much wider the pocket is than the outside of the bearing: a "
                               "printed hole shrinks a little, so a press fit is barely wider than "
                               "the bearing and a loose one lets it out again"))
        self.wall = spin(bearing_block.WALL_MIN, bearing_block.WALL_MAX, s.bearing_block_wall)
        self.wall.setToolTip(tr("How much plastic stays around the pocket"))
        self.lip = spin(bearing_block.LIP_MIN, bearing_block.LIP_MAX, s.bearing_block_lip)
        self.lip.setToolTip(tr("How thick the floor of the pocket is, which the outer ring of the "
                               "bearing stands on"))
        self.base = spin(bearing_block.BASE_MIN, bearing_block.BASE_MAX, s.bearing_block_base)
        self.base.setToolTip(tr("How thick the base of a pillow block is, which its two bolts go "
                                "through"))
        self.screw = QComboBox()
        for size in bearing_block.SCREWS:
            self.screw.addItem(size, size)
        self.screw.setCurrentIndex(max(0, self.screw.findData(str(s.bearing_block_screw))))
        self.screw.setToolTip(tr("The screw the block is bolted down with; its head says how far "
                                 "the bolt holes stand off the bearing"))
        self.slots = QCheckBox(tr("The holes in the base are slots"))
        self.slots.setChecked(bool(s.bearing_block_slots))
        self.slots.setToolTip(tr("The bolt holes of a pillow block are stretched along the base, so "
                                 "the block can be bolted down with a little play along it"))
        self.info = QLabel()
        self.info.setWordWrap(True)
        lay.addRow(tr("Bearing"), self.bearing)
        lay.addRow(tr("Kind"), self.kind)
        lay.addRow(tr("Fit"), self.fit)
        lay.addRow(tr("Wall"), self.wall)
        lay.addRow(tr("Lip"), self.lip)
        lay.addRow(tr("Base"), self.base)
        lay.addRow(tr("Screw"), self.screw)
        lay.addRow("", self.slots)
        lay.addRow(self.info)
        for w in (self.wall, self.lip, self.base):
            w.valueChanged.connect(self._changed)
        for w in (self.bearing, self.kind, self.fit, self.screw):
            w.currentIndexChanged.connect(self._changed)
        self.slots.toggled.connect(self._changed)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)
        self._changed()

    def _changed(self, *_):
        pillow = self.kind.currentData() == "pillow"
        self.base.setEnabled(pillow)
        self.slots.setEnabled(pillow)
        n = bearing_block.sizes(**self.options())
        x, y, z = n["outer"]
        text = tr("Block {x:g} × {y:g} × {z:g} mm, pocket Ø{p:g} mm, shaft hole Ø{d:g} mm.") \
            .format(x=x, y=y, z=z, p=n["pocket"], d=n["shaft"])
        if pillow and n["foot"] > n["depth"] + 1e-9:
            text += " " + tr("The base is {f:g} mm deep, so the head of the screw has room in it.") \
                .format(f=n["foot"])
        self.info.setText(text)

    def options(self) -> dict:
        return {"bearing": str(self.bearing.currentData()), "fit": str(self.fit.currentData()),
                "kind": str(self.kind.currentData()), "wall": round(self.wall.value(), 6),
                "lip": round(self.lip.value(), 6), "base": round(self.base.value(), 6),
                "screw": str(self.screw.currentData()),
                "slots": bool(self.slots.isChecked()
                              and self.kind.currentData() == "pillow")}


class CableGlandDialog(QDialog):
    """The "Cable Gland…" dialog: a gland that leads a cable through the wall of an enclosure.

    The user fills in the cable and the wall, because those are what the gland has to fit; the size
    of the thread follows from the cable - the smallest size whose range takes it - unless a size of
    its own is asked for. The seal is the sleeve that is printed in TPU; without it the fingers close
    on the cable itself. Under the fields the gland stands in figures, because that is what the user
    checks it against: the hole to drill in the wall, how far the cap closes the clamp and how tall
    the body comes out of the wall. The values come from Settings and the new ones are remembered.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Cable Gland"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=0.5, dec=1):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(dec)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.cable = spin(cable_gland.CABLE_MIN, cable_gland.CABLE_MAX, s.cable_gland_cable, 0.5)
        self.cable.setToolTip(tr("How thick the cable is that goes through the wall; every size of "
                                 "gland takes a range of cables, the way a supplier's table says"))
        self.wall = spin(cable_gland.WALL_MIN, cable_gland.WALL_MAX, s.cable_gland_wall, 0.5)
        self.wall.setToolTip(tr("How thick the wall is that the gland goes through; the nut and the "
                                "hexagon hold it between them"))
        self.size = QComboBox()
        self.size.addItem(tr("Smallest that fits"), "")
        for name, (_lo, hi) in cable_gland.SIZES:
            self.size.addItem(tr("{size} - up to {cable} mm").format(size=name, cable=f"{hi:g}"),
                              name)
        self.size.setCurrentIndex(max(0, self.size.findData(str(s.cable_gland_size or ""))))
        self.size.setToolTip(tr("The thread of the gland; a gland is named after its thread and "
                                "every size here has a pitch of 1.5 mm"))
        self.seal = QCheckBox(tr("Seal sleeve (print it in TPU)"))
        self.seal.setChecked(bool(s.cable_gland_seal))
        self.seal.setToolTip(tr("The loose sleeve between the fingers and the cable: the fingers "
                                "squeeze the sleeve and the sleeve grips the cable; without it the "
                                "fingers close on the cable itself"))
        self.squeeze = spin(cable_gland.SQUEEZE_MIN, cable_gland.SQUEEZE_MAX,
                            s.cable_gland_squeeze, 0.1, 2)
        self.squeeze.setToolTip(tr("How far the cap squeezes that sleeve on the radius; flexible "
                                   "material takes more than you would think"))
        self.fingers = QSpinBox()
        self.fingers.setRange(cable_gland.FINGERS_MIN, cable_gland.FINGERS_MAX)
        self.fingers.setValue(int(s.cable_gland_fingers))
        self.fingers.setToolTip(tr("How many fingers the tube is cut into; a small gland cannot take "
                                   "many, because the slots have to fit round its bore"))
        self.info = QLabel()
        self.info.setWordWrap(True)
        lay.addRow(tr("Cable"), self.cable)
        lay.addRow(tr("Wall thickness"), self.wall)
        lay.addRow(tr("Thread"), self.size)
        lay.addRow("", self.seal)
        lay.addRow(tr("Squeeze"), self.squeeze)
        lay.addRow(tr("Fingers"), self.fingers)
        lay.addRow(self.info)
        for w in (self.cable, self.wall, self.squeeze):
            w.valueChanged.connect(self._changed)
        self.size.currentIndexChanged.connect(self._changed)
        self.fingers.valueChanged.connect(self._changed)
        self.seal.toggled.connect(self._changed)
        self.bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.bb.accepted.connect(self.accept)
        self.bb.rejected.connect(self.reject)
        lay.addRow(self.bb)
        self._changed()

    def _changed(self, *_):
        """The hole to drill, the clamp the cap closes and what was taken from what was asked."""
        self.squeeze.setEnabled(self.seal.isChecked())
        try:
            n = cable_gland.sizes(**self.options())
        except ValueError as exc:
            self.info.setStyleSheet(f"color: {theme.color('warn')};")
            self.info.setText("<i>" + str(exc) + "</i>")
            self.bb.button(QDialogButtonBox.Ok).setEnabled(False)
            return
        self.bb.button(QDialogButtonBox.Ok).setEnabled(True)
        parts = [tr("An {size} gland of {pitch:g} mm pitch for a cable of Ø{cable:g} mm in a wall of "
                    "{wall:g} mm: {drill}. The body stands {above:.1f} mm out of the wall and the "
                    "clamp closes to Ø{close:.1f} mm{how}.")
                 .format(size=n["size"], pitch=n["pitch"], cable=n["cable"], wall=n["wall"],
                         drill=cable_gland.drill_text(n["major"]),
                         above=n["cap_len"] + n["finger_len"], close=2.0 * (n["r_bore"] - n["close"]),
                         how=tr(", which is {s:g} mm on the radius off the sleeve of Ø{bore:.1f} mm"
                                ).format(s=n["squeeze"], bore=n["bore"]) if n["seal"]
                         else tr(", on the cable itself"))]
        warned = False
        if n["cable"] > n["range_hi"] + 1e-6:
            warned = True
            parts.append(tr("The clamp of an {size} gland is made for cables of {lo:g} to {hi:g} mm;"
                            " a cable of {cable:g} mm is better led through a {want} gland.")
                         .format(size=n["size"], lo=n["range_lo"], hi=n["range_hi"],
                                 cable=n["cable"], want=cable_gland.pick(n["cable"])))
        if n["fingers"] < self.fingers.value():
            warned = True
            parts.append(tr("A bore of Ø{bore:.1f} mm has no room for {ask} slots of {w:g} mm, so "
                            "the tube is cut into {got} fingers.")
                         .format(bore=n["bore"], ask=self.fingers.value(), w=cable_gland.SLOT_W,
                                 got=n["fingers"]))
        self.info.setStyleSheet(f"color: {theme.color('warn')};" if warned else "")
        self.info.setText("<i>" + " ".join(parts) + "</i>")

    def options(self) -> dict:
        return {"cable": round(self.cable.value(), 6), "wall": round(self.wall.value(), 6),
                "size": str(self.size.currentData() or "") or None,
                "seal": bool(self.seal.isChecked()),
                "squeeze": round(self.squeeze.value(), 6), "fingers": int(self.fingers.value())}


class ProjectBoxDialog(QDialog):
    """The "Project Box…" dialog: an enclosure with a lid that slides into it.

    The user fills in the **inside** of the box, because that is what has to fit: the
    electronics. The wall, the floor and the lid are the plastic around it and the clearance
    is the room the lip of the lid needs to slide into the box, which every printer likes a
    little differently, so the dialog starts at the clearance of the screw holes, the one
    this printer already proved. With a screw size the base also gets a post in every corner
    with a pilot hole, and the lid a hole above it; with vent slots the two long walls get
    slots through them, so the air inside can change. The other values come from Settings and
    are remembered. The **KiCad board…** button takes the board from a `.kicad_pcb` file: the
    combo shows its file name, the inside is sized around it and a line under the fields says
    what the board holds; the path is remembered like the other values.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Project Box"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=0.5):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(2)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.length = spin(1.0, 500.0, s.box3d_length)
        self.length.setToolTip(tr("The inside length: what has to fit in the box"))
        self.width = spin(1.0, 500.0, s.box3d_width)
        self.width.setToolTip(tr("The inside width: what has to fit in the box"))
        self.height = spin(1.0, 500.0, s.box3d_height)
        self.height.setToolTip(tr("The inside height, from the floor to the open top"))
        self.wall = spin(enclosure.WALL_MIN, 20.0, s.box3d_wall, 0.2)
        self.wall.setToolTip(tr("The thickness of the sides and of the lip of the lid"))
        self.floor = spin(enclosure.FLOOR_MIN, 20.0, s.box3d_floor, 0.2)
        self.floor.setToolTip(tr("The thickness of the bottom"))
        self.radius = spin(0.0, 100.0, s.box3d_radius)
        self.radius.setToolTip(tr("The rounding of the vertical corners; the inside is one "
                                  "wall thinner"))
        self.lid = spin(enclosure.LID_MIN, 20.0, s.box3d_lid, 0.2)
        self.lid.setToolTip(tr("The thickness of the lid"))
        self.lip = spin(0.0, 50.0, s.box3d_lip)
        self.lip.setToolTip(tr("How deep the lid slides into the box"))
        self.clearance = spin(0.0, enclosure.CLEARANCE_MAX, s.box3d_clearance, 0.05)
        self.clearance.setToolTip(tr("The room between the lip and the wall, so the lid "
                                     "slides in"))
        self.screws = QComboBox()
        self.screws.addItem(tr("None"), "")
        for size in enclosure.SCREW_SIZES:
            self.screws.addItem(size, size)
        self.screws.setCurrentIndex(max(0, self.screws.findData(s.box3d_screws)))
        self.screws.setToolTip(tr("Round posts in the corners with a pilot hole, to screw "
                                  "the lid on"))
        self.vents = QSpinBox()
        self.vents.setRange(0, enclosure.VENTS_MAX)
        self.vents.setValue(int(s.box3d_vents))
        self.vents.setToolTip(tr("Vertical slots through both long walls, so the air inside "
                                 "the box can change"))
        lay.addRow(tr("Inside length"), self.length)
        lay.addRow(tr("Inside width"), self.width)
        lay.addRow(tr("Inside height"), self.height)
        lay.addRow(tr("Wall"), self.wall)
        lay.addRow(tr("Floor"), self.floor)
        lay.addRow(tr("Corner radius"), self.radius)
        lay.addRow(tr("Lid"), self.lid)
        lay.addRow(tr("Lip"), self.lip)
        lay.addRow(tr("Clearance"), self.clearance)
        lay.addRow(tr("Screws"), self.screws)
        lay.addRow(tr("Vent slots"), self.vents)
        self.board = QComboBox()
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.board.addItem(tr("None"), "")
        for name in enclosure.BOARDS:
            self.board.addItem(name, name)
        self.board.setCurrentIndex(max(0, self.board.findData(s.box3d_board)))
        self.board.setToolTip(tr("Standoffs on the floor under the mounting holes of this "
                                 "board, so it is screwed down"))
        self.kicad_boards = {}                # the .kicad_pcb files picked here, by path
        remembered = str(s.project_box_kicad or "")
        if remembered:
            try:
                self.kicad_boards[remembered] = kicad_board.read_board(remembered)
            except ValueError:
                self.kicad_boards.clear()     # the file is gone or broken: no board
        for path in self.kicad_boards:
            self.board.addItem(os.path.basename(path), path)
        if remembered in self.kicad_boards:
            self.board.setCurrentIndex(self.board.findData(remembered))
            self.info.setText(self._kicad_summary(remembered))
        self.kicad = QPushButton(tr("KiCad board…"))
        self.kicad.setToolTip(tr("Take the board from a .kicad_pcb file: the box is then sized "
                                 "around it, with a standoff under every mounting hole and an "
                                 "opening in the wall for every connector at its edge"))
        row = QWidget()
        row_lay = QHBoxLayout(row)
        row_lay.setContentsMargins(0, 0, 0, 0)
        row_lay.addWidget(self.board)
        row_lay.addWidget(self.kicad)
        self.board.currentIndexChanged.connect(self._board_changed)
        self.kicad.clicked.connect(self._pick_kicad)
        self.board_height = spin(enclosure.BOARD_HEIGHT_MIN, enclosure.BOARD_HEIGHT_MAX,
                                 s.box3d_board_height)
        self.board_height.setToolTip(tr("How high the board stands above the floor"))
        lay.addRow(tr("Circuit board"), row)
        lay.addRow(tr("Board standoffs"), self.board_height)
        lay.addRow(self.info)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)

    def _kicad_summary(self, path) -> str:
        """One line about a KiCad board: its size, its mounting holes and its edge connectors."""
        board = self.kicad_boards[path]
        return tr("{name}: {w:g} × {h:g} mm, {holes} mounting holes, {conn} connectors at the edge") \
            .format(name=os.path.basename(path), w=board.size[0], h=board.size[1],
                    holes=len(board.holes), conn=len(board.connectors))

    def _pick_kicad(self):
        """The "KiCad board…" button: read the .kicad_pcb file the user picks and size the box
        around it; a file that is no board says why, in the line under the fields."""
        path, _filter = QFileDialog.getOpenFileName(self, tr("KiCad board"), "",
                                                    tr("KiCad boards") + " (*.kicad_pcb)")
        if not path:
            return
        try:
            board = kicad_board.read_board(path)
        except ValueError as exc:
            self.info.setStyleSheet(f"color: {theme.color('warn')};")
            self.info.setText("<i>" + str(exc) + "</i>")
            return
        self.info.setStyleSheet("")
        self.kicad_boards[path] = board
        if self.board.findData(path) < 0:
            self.board.addItem(os.path.basename(path), path)
        self.board.setCurrentIndex(self.board.findData(path))
        self.info.setText(self._kicad_summary(path))
        size = enclosure.board_box_size(board)
        self.length.setValue(size["length"])
        self.width.setValue(size["width"])
        self.height.setValue(size["height"])

    def _board_changed(self, *_):
        """The line under the fields belongs to the KiCad board; it goes with any other choice."""
        path = str(self.board.currentData() or "")
        if path not in self.kicad_boards:
            self.info.setText("")
            self.info.setStyleSheet("")
        else:
            self.info.setStyleSheet("")
            self.info.setText(self._kicad_summary(path))

    def options(self) -> dict:
        data = str(self.board.currentData() or "")
        kicad = data if data in self.kicad_boards else ""
        return {"length": round(self.length.value(), 6),
                "width": round(self.width.value(), 6),
                "height": round(self.height.value(), 6),
                "wall": round(self.wall.value(), 6),
                "floor": round(self.floor.value(), 6),
                "radius": round(self.radius.value(), 6),
                "lid": round(self.lid.value(), 6),
                "lip": round(self.lip.value(), 6),
                "clearance": round(self.clearance.value(), 6),
                "screws": str(self.screws.currentData() or ""),
                "vents": int(self.vents.value()),
                "board": "" if kicad else data,
                "board_height": round(self.board_height.value(), 6),
                "kicad": kicad}


class KnobDialog(QDialog):
    """The "Knob…" dialog: a printable thumb knob that turns on a bolt or a shaft.

    The knob is the round part you turn with two fingers, so the dialog starts with what the
    hand has to fit around: the diameter and the height. The grip is the rim you hold: ribs
    stay grippy with oily fingers, lobes are easier to print than fine ribs and still turn
    under a thumb, and a smooth rim is a plain cylinder. The mount says what the knob turns
    on: a hexagonal pocket for a nut, a counterbore for the head of a socket head bolt, or a
    blind D hole for the shaft of a potentiometer, whose flat keeps the knob from spinning on
    the axle. The clearance is added to every diameter, because a printed hole comes out
    smaller than drawn, so the dialog starts at the clearance of the screw holes, the one
    this printer already proved. The other values come from Settings and are remembered.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Knob"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=0.5):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(2)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.diameter = spin(knob.DIAMETER_MIN, knob.DIAMETER_MAX, s.knob_diameter)
        self.diameter.setToolTip(tr("Across the highest points of the rim: what the hand "
                                    "wraps around"))
        self.height = spin(knob.HEIGHT_MIN, knob.HEIGHT_MAX, s.knob_height)
        self.height.setToolTip(tr("How thick the knob is; a knob of 4 mm is already hard to "
                                  "hold"))
        self.grip = QComboBox()
        for label, key in ((tr("Knurled"), "knurl"), (tr("Lobed"), "lobes"),
                           (tr("Smooth"), "smooth")):
            self.grip.addItem(label, key)
        self.grip.setCurrentIndex(max(0, self.grip.findData(s.knob_grip)))
        self.grip.setToolTip(tr("Straight ribs stay grippy with oily fingers, lobes print "
                                "easier and a smooth rim is plain"))
        self.lobes = QSpinBox()
        self.lobes.setRange(knob.LOBES_MIN, knob.LOBES_MAX)
        self.lobes.setValue(s.knob_lobes)
        self.lobes.setToolTip(tr("Number of lobes of a lobed rim"))
        self.mount = QComboBox()
        for label, key in ((tr("Nut"), "nut"), (tr("Bolt head"), "head"),
                           (tr("D-shaft"), "shaft")):
            self.mount.addItem(label, key)
        self.mount.setCurrentIndex(max(0, self.mount.findData(s.knob_kind)))
        self.mount.setToolTip(tr("A pocket for a nut, a counterbore for the head of a bolt, "
                                 "or a blind hole for a shaft"))
        self.size = QComboBox()
        for size in sorted(threads.SCREW_HOLES, key=lambda m: float(m[1:])):
            self.size.addItem(size, size)
        self.size.setCurrentIndex(max(0, self.size.findData(s.knob_bore)))
        self.size.setToolTip(tr("The thread of the bolt the knob screws onto, which sets the "
                                "hole and the pocket"))
        self.shaft_d = spin(0.5, 50.0, s.knob_shaft_d)
        self.shaft_d.setToolTip(tr("The diameter of the shaft the knob is pushed on"))
        self.flat = spin(0.0, 10.0, s.knob_flat, 0.1)
        self.flat.setToolTip(tr("How much of the shaft hole is cut away, so the knob cannot "
                                "spin on the axle"))
        self.clearance = spin(0.0, knob.CLEARANCE_MAX, s.knob_clearance, 0.05)
        self.clearance.setToolTip(tr("The room on every diameter, because a printed hole "
                                     "comes out smaller than drawn"))
        lay.addRow(tr("Diameter"), self.diameter)
        lay.addRow(tr("Height"), self.height)
        lay.addRow(tr("Grip"), self.grip)
        lay.addRow(tr("Lobes"), self.lobes)
        lay.addRow(tr("Mount"), self.mount)
        lay.addRow(tr("Size"), self.size)
        lay.addRow(tr("Shaft diameter"), self.shaft_d)
        lay.addRow(tr("Flat"), self.flat)
        lay.addRow(tr("Clearance"), self.clearance)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)

    def options(self) -> dict:
        return {"diameter": round(self.diameter.value(), 6),
                "height": round(self.height.value(), 6),
                "grip": str(self.grip.currentData()),
                "lobes": int(self.lobes.value()),
                "kind": str(self.mount.currentData()),
                "bore": str(self.size.currentData()),
                "shaft_d": round(self.shaft_d.value(), 6),
                "flat": round(self.flat.value(), 6),
                "clearance": round(self.clearance.value(), 6)}


class StandoffDialog(QDialog):
    """The "Standoff…" dialog: a printable spacer that holds a PCB or a panel off a surface.

    A standoff is the spacer under a board, so the dialog starts with what it has to hold the
    board off: the height. The outer size and the shape say how thick the spacer is and whether
    it is a cylinder or a hexagon, which stands still on a tilted bed. The mount says how the
    screw is held: a clearance hole the screw goes through, a pilot hole a self-tapping screw
    cuts its own thread in, or a hole a heat-set insert is melted into, which takes a bolt as
    often as you like. The clearance is added to the clearance holes, because a printed hole
    comes out smaller than drawn, so the dialog starts at the clearance of the screw holes, the
    one this printer already proved. The count puts that many standoffs in a row, so the corners
    of a PCB print in one go. The other values come from Settings and are remembered.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Standoff"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=0.5):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(2)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.height = spin(standoff.HEIGHT_MIN, standoff.HEIGHT_MAX, s.standoff_height)
        self.height.setToolTip(tr("How far the board is held off the surface under it"))
        self.outer = spin(standoff.OUTER_MIN, standoff.OUTER_MAX, s.standoff_outer)
        self.outer.setToolTip(tr("How thick the standoff is; a hexagon is measured across "
                                 "the flats"))
        self.shape = QComboBox()
        for label, key in ((tr("Round"), "round"), (tr("Hexagonal"), "hex")):
            self.shape.addItem(label, key)
        self.shape.setCurrentIndex(max(0, self.shape.findData(s.standoff_shape)))
        self.shape.setToolTip(tr("A hexagon stands still on a tilted bed and grips in a slot"))
        self.mount = QComboBox()
        for label, key in ((tr("Through hole"), "through"), (tr("Self-tapping"), "tap"),
                           (tr("Heat-set insert"), "insert")):
            self.mount.addItem(label, key)
        self.mount.setCurrentIndex(max(0, self.mount.findData(s.standoff_kind)))
        self.mount.setToolTip(tr("A hole the screw goes through, a pilot hole a self-tapping "
                                 "screw cuts its thread in, or a hole for a heat-set insert"))
        self.size = QComboBox()
        for size in sorted(threads.SCREW_HOLES, key=lambda m: float(m[1:])):
            self.size.addItem(size, size)
        self.size.setCurrentIndex(max(0, self.size.findData(s.standoff_bore)))
        self.size.setToolTip(tr("The thread of the screw, which sets the hole and the size "
                                "of the insert"))
        self.count = QSpinBox()
        self.count.setRange(standoff.COUNT_MIN, standoff.COUNT_MAX)
        self.count.setValue(s.standoff_count)
        self.count.setToolTip(tr("How many standoffs in a row, so the corners of a board "
                                 "print in one go"))
        self.clearance = spin(0.0, standoff.CLEARANCE_MAX, s.standoff_clearance, 0.05)
        self.clearance.setToolTip(tr("The room on every clearance hole, because a printed hole "
                                     "comes out smaller than drawn"))
        lay.addRow(tr("Height"), self.height)
        lay.addRow(tr("Outer size"), self.outer)
        lay.addRow(tr("Shape"), self.shape)
        lay.addRow(tr("Mount"), self.mount)
        lay.addRow(tr("Size"), self.size)
        lay.addRow(tr("Count"), self.count)
        lay.addRow(tr("Clearance"), self.clearance)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)

    def options(self) -> dict:
        return {"height": round(self.height.value(), 6),
                "outer": round(self.outer.value(), 6),
                "shape": str(self.shape.currentData()),
                "kind": str(self.mount.currentData()),
                "bore": str(self.size.currentData()),
                "count": int(self.count.value()),
                "clearance": round(self.clearance.value(), 6)}


class LabelPlateDialog(QDialog):
    """The "Label Plate…" dialog: a printable name tag or drawer label with text on it.

    A label is read from a distance, so the dialog starts with the text and how tall its letters
    are; the height is the height of a capital, which is what a label is read by. The plate is
    that text with a band of margin all round, so the margin and the corner radius say how much
    plate there is and how it feels in the fingers. Raised letters are what a printer does best
    and print in one go with the plate; engraved ones still read when the plate is rubbed or
    painted, but may not go deeper than the plate is thick. A hole hangs the tag on a hook or a
    screw. The values come from Settings and are remembered, the text too.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Label Plate"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=0.5):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(2)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.text = QPlainTextEdit()
        self.text.setPlainText(s.label_text)
        self.text.setTabChangesFocus(True)
        self.text.setToolTip(tr("The text on the plate; Enter starts the next line"))
        self.height = spin(label_plate.HEIGHT_MIN, label_plate.HEIGHT_MAX, s.label_height)
        self.height.setToolTip(tr("The height of a capital letter, which is what a label is "
                                  "read by"))
        self.thickness = spin(label_plate.THICKNESS_MIN, label_plate.THICKNESS_MAX,
                              s.label_thickness)
        self.thickness.setToolTip(tr("How thick the plate is"))
        self.relief = spin(label_plate.RELIEF_MIN, label_plate.RELIEF_MAX, s.label_relief, 0.1)
        self.relief.setToolTip(tr("How high the letters stand above the plate, or how deep they "
                                  "are cut in"))
        self.mode = QComboBox()
        for label, key in ((tr("Raised"), "raised"), (tr("Engraved"), "engraved")):
            self.mode.addItem(label, key)
        self.mode.setCurrentIndex(max(0, self.mode.findData(s.label_mode)))
        self.mode.setToolTip(tr("Raised letters print easiest, engraved ones still read after "
                                "the paint"))
        self.margin = spin(label_plate.MARGIN_MIN, label_plate.MARGIN_MAX, s.label_margin)
        self.margin.setToolTip(tr("The band of plate around the text"))
        self.radius = spin(0.0, 20.0, s.label_radius)
        self.radius.setToolTip(tr("The rounding of the corners of the plate"))
        self.hole = spin(0.0, label_plate.HOLE_MAX, s.label_hole)
        self.hole.setToolTip(tr("A round hole through the plate, left of the text, to hang the "
                                "tag up; 0 leaves it out"))
        lay.addRow(tr("Text"), self.text)
        lay.addRow(tr("Text height"), self.height)
        lay.addRow(tr("Thickness"), self.thickness)
        lay.addRow(tr("Relief"), self.relief)
        lay.addRow(tr("Style"), self.mode)
        lay.addRow(tr("Margin"), self.margin)
        lay.addRow(tr("Corner radius"), self.radius)
        lay.addRow(tr("Hole"), self.hole)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)

    def options(self) -> dict:
        return {"text": self.text.toPlainText(),
                "height": round(self.height.value(), 6),
                "thickness": round(self.thickness.value(), 6),
                "relief": round(self.relief.value(), 6),
                "mode": str(self.mode.currentData()),
                "margin": round(self.margin.value(), 6),
                "radius": round(self.radius.value(), 6),
                "hole": round(self.hole.value(), 6)}


class BrailleLabelDialog(QDialog):
    """The "Braille Label…" dialog: a label of raised dots that is read with a fingertip.

    What a fingertip reads is the distance between the dots, and those sizes are set by the
    fingers, not by the user, so this dialog asks for the text and for the plate around it: the
    band of margin, the thickness of the plate, the rounding of its corners and the hole to hang
    it up. The dots need nothing else, but a label is often read by sighted people too, so the
    same text in letters above the Braille stands on by default. The text is checked while it is
    typed, because not every character has a Braille cell: one that has none is said, the field
    stands out in red and OK waits, because a label that reads wrong is worse than no label at
    all. The values come from Settings and are remembered, the text too.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Braille Label"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=0.5):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(2)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.text = QPlainTextEdit()
        self.text.setPlainText(s.braille_text)
        self.text.setTabChangesFocus(True)
        self.text.setToolTip(tr("The text in Braille dots and, above them, in letters; Enter "
                                "starts the next line"))
        self.thickness = spin(braille.THICKNESS_MIN, braille.THICKNESS_MAX, s.braille_thickness)
        self.thickness.setToolTip(tr("How thick the plate is"))
        self.margin = spin(braille.MARGIN_MIN, braille.MARGIN_MAX, s.braille_margin)
        self.margin.setToolTip(tr("The band of plate around the dots"))
        self.radius = spin(0.0, 20.0, s.braille_radius)
        self.radius.setToolTip(tr("The rounding of the corners of the plate"))
        self.hole = spin(0.0, braille.HOLE_MAX, s.braille_hole)
        self.hole.setToolTip(tr("A round hole through the plate, left of the dots, to hang the "
                                "label up; 0 leaves it out"))
        self.letters = QCheckBox(tr("Letters above the Braille"))
        self.letters.setChecked(bool(s.braille_letters))
        self.letters.setToolTip(tr("The same text in raised letters, so sighted people read the "
                                   "label too"))
        self.info = QLabel()
        self.info.setWordWrap(True)
        lay.addRow(tr("Text"), self.text)
        lay.addRow(tr("Thickness"), self.thickness)
        lay.addRow(tr("Margin"), self.margin)
        lay.addRow(tr("Corner radius"), self.radius)
        lay.addRow(tr("Hole"), self.hole)
        lay.addRow("", self.letters)
        lay.addRow("", self.info)
        self.text.textChanged.connect(self._check)
        self.bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.bb.accepted.connect(self.accept)
        self.bb.rejected.connect(self.reject)
        lay.addRow(self.bb)
        self._check()

    def _check(self, *_):
        """Whether every character of this text has a Braille cell; if not, OK waits."""
        try:
            braille.cells(self.text.toPlainText())
        except ValueError as exc:
            self.text.setStyleSheet(f"border: 1px solid {theme.color('invalid')};")
            self.info.setStyleSheet(f"color: {theme.color('warn')};")
            self.info.setText(str(exc))
            self.bb.button(QDialogButtonBox.Ok).setEnabled(False)
            return
        self.text.setStyleSheet("")
        self.info.setStyleSheet("")
        self.info.setText("")
        self.bb.button(QDialogButtonBox.Ok).setEnabled(True)

    def options(self) -> dict:
        return {"text": self.text.toPlainText(),
                "margin": round(self.margin.value(), 6),
                "thickness": round(self.thickness.value(), 6),
                "radius": round(self.radius.value(), 6),
                "hole": round(self.hole.value(), 6),
                "letters": bool(self.letters.isChecked())}


class QRCodeTagDialog(QDialog):
    """The "QR Code Tag…" dialog: a printable tag that carries a QR code.

    A code is read by a camera and not by an eye, so the dialog starts with what the code holds -
    a link, a number or a text - and with how much of it may be damaged and still be read; the
    levels are said in percent, because what a worn tag survives is what a maker cares about. The
    size of a code is said in its module, the square a code is measured in: a phone reads a module
    of 1.6 mm at arm's length, while a code on a wall wants several millimetres of it. Under the
    fields the code is told in version, modules and millimetres, because those three say whether
    this is a tag or a poster; text that is empty, or too long for any code, is said there too and
    waits for OK.

    A raised code stands on the plate in a color of its own and comes into the model as two parts,
    so it prints in two filaments: a code only scans when the modules and the plate make a
    difference, so it starts out black on a white plate. An engraved code is a pocket in the plate
    and stays one part, because a pocket is the material it is cut in, and it is what a tag that is
    painted or rubbed wants; it may not go deeper than the plate is thick. The quiet zone is the
    band of plain plate round the code, so a reader finds where the code stops, and the margin of
    the plate at the same time. The caption is a line of letters under the code, so the tag says
    what it links to also for someone without a phone. The values come from Settings and are
    remembered, the text too.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("QR Code Tag"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=0.5):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(2)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.text = QPlainTextEdit()
        self.text.setPlainText(s.qr_text)
        self.text.setTabChangesFocus(True)
        self.text.setFixedHeight(56)
        self.text.setToolTip(tr("What the code holds: a link, a number or a text; Enter starts "
                                "the next line"))
        self.ecc = QComboBox()
        for level in qr.ECC_LEVELS:
            self.ecc.addItem(tr("{level} - {p} % may be damaged").format(
                level=level, p=qr.ECC_DAMAGE[level]), level)
        self.ecc.setCurrentIndex(max(0, self.ecc.findData(s.qr_ecc)))
        self.ecc.setToolTip(tr("How much of the code may be damaged or covered and still be read"))
        self.module = spin(qr.MODULE_MIN, qr.MODULE_MAX, s.qr_module, 0.1)
        self.module.setToolTip(tr("One square of the code: the bigger the squares, the further "
                                  "away a phone reads the tag"))
        self.thickness = spin(qr.THICKNESS_MIN, qr.THICKNESS_MAX, s.qr_thickness)
        self.thickness.setToolTip(tr("How thick the plate is"))
        self.relief = spin(qr.RELIEF_MIN, qr.RELIEF_MAX, s.qr_relief, 0.1)
        self.relief.setToolTip(tr("How high the code stands above the plate, or how deep it is "
                                  "cut in"))
        self.mode = QComboBox()
        for label, key in ((tr("Raised"), "raised"), (tr("Engraved"), "engraved")):
            self.mode.addItem(label, key)
        self.mode.setCurrentIndex(max(0, self.mode.findData(s.qr_mode)))
        self.mode.setToolTip(tr("A raised code prints in a second color, an engraved code still "
                                "reads after the paint"))
        self.quiet = QSpinBox()
        self.quiet.setRange(qr.QUIET_MIN, qr.QUIET_MAX)
        self.quiet.setValue(int(s.qr_quiet))
        self.quiet.setToolTip(tr("The squares of plain plate round the code, which a reader needs "
                                 "to find where the code stops and which is the margin too"))
        self.radius = spin(0.0, 20.0, s.qr_radius)
        self.radius.setToolTip(tr("The rounding of the corners of the plate"))
        self.hole = spin(0.0, qr.HOLE_MAX, s.qr_hole)
        self.hole.setToolTip(tr("A round hole through the plate, above the code, to hang the tag "
                                "up; 0 leaves it out"))
        self.caption = QLineEdit(str(s.qr_caption))
        self.caption.setPlaceholderText(tr("What the tag links to, in letters"))
        self.caption.setToolTip(tr("A line of letters under the code, so the tag can also be read "
                                   "without a phone; empty leaves it out"))
        self._plate = str(s.qr_plate_color)
        self._code = str(s.qr_code_color)
        self.plate_color = QPushButton(self._plate)
        self.plate_color.setIcon(swatch(self._plate, 20))
        self.plate_color.setToolTip(tr("The color of the plate the code stands on"))
        self.plate_color.clicked.connect(self._choose_plate_color)
        self.code_color = QPushButton(self._code)
        self.code_color.setIcon(swatch(self._code, 20))
        self.code_color.setToolTip(tr("The color of the code itself; a code only scans when it "
                                      "makes a difference with its plate"))
        self.code_color.clicked.connect(self._choose_code_color)
        self.info = QLabel()
        self.info.setWordWrap(True)
        lay.addRow(tr("Text"), self.text)
        lay.addRow(tr("Error correction"), self.ecc)
        lay.addRow(tr("Module"), self.module)
        lay.addRow(tr("Thickness"), self.thickness)
        lay.addRow(tr("Relief"), self.relief)
        lay.addRow(tr("Style"), self.mode)
        lay.addRow(tr("Quiet zone"), self.quiet)
        lay.addRow(tr("Corner radius"), self.radius)
        lay.addRow(tr("Hole"), self.hole)
        lay.addRow(tr("Caption"), self.caption)
        lay.addRow(tr("Plate color"), self.plate_color)
        lay.addRow(tr("Code color"), self.code_color)
        lay.addRow("", self.info)
        self.bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.bb.accepted.connect(self.accept)
        self.bb.rejected.connect(self.reject)
        lay.addRow(self.bb)
        for w in (self.text.textChanged, self.ecc.currentIndexChanged, self.module.valueChanged,
                  self.thickness.valueChanged, self.relief.valueChanged,
                  self.mode.currentIndexChanged):
            w.connect(self._check)
        self._check()

    def _choose_plate_color(self):
        """The color of the plate, with the picker the Materials panel uses too."""
        c = QColorDialog.getColor(QColor(self._plate), self, tr("Color of the plate"))
        if c.isValid():
            self.pick_plate_color(c.name())

    def _choose_code_color(self):
        """The color of the code, with the same picker."""
        c = QColorDialog.getColor(QColor(self._code), self, tr("Color of the code"))
        if c.isValid():
            self.pick_code_color(c.name())

    def pick_plate_color(self, color):
        """Wear `color` on the plate; a word that is not a color is left alone."""
        c = QColor(str(color or ""))
        if c.isValid():
            self._plate = c.name()
            self.plate_color.setIcon(swatch(self._plate, 20))
            self.plate_color.setText(self._plate)

    def pick_code_color(self, color):
        """Wear `color` on the code; a word that is not a color is left alone."""
        c = QColor(str(color or ""))
        if c.isValid():
            self._code = c.name()
            self.code_color.setIcon(swatch(self._code, 20))
            self.code_color.setText(self._code)

    def _check(self, *_):
        """What the code becomes at this size, and whether there is a code at all.

        The line under the fields tells the version, the number of modules and the size the code
        becomes, because that is what says how far away a phone reads the tag; no single field of
        the dialog says it. Text that is empty or too long for a code of any version has nothing to
        tell and takes OK away, because a tag without a code is only a plate. An engraving deeper
        than the plate is thick is said too, because it would be cut through the plate.
        """
        raised = str(self.mode.currentData()) != "engraved"
        for w in (self.plate_color, self.code_color):
            self.layout().setRowVisible(w, raised)
        self.layout().labelForField(self.relief).setText(
            tr("Depth") if not raised else tr("Relief"))
        try:
            matrix, _info = qr.encode_info(self.text.toPlainText(),
                                           str(self.ecc.currentData()))
        except ValueError as exc:
            self._note(str(exc), True)
            self.bb.button(QDialogButtonBox.Ok).setEnabled(False)
            return
        if not raised and self.relief.value() >= (self.thickness.value()
                                                 - label_plate.ENGRAVE_ROOM):
            self._note(tr("an engraving must leave {room} mm of plate under it")
                       .format(room=f"{label_plate.ENGRAVE_ROOM:g}"), True)
            self.bb.button(QDialogButtonBox.Ok).setEnabled(False)
            return
        self._note(qr.describe(matrix, self.module.value()), False)
        self.bb.button(QDialogButtonBox.Ok).setEnabled(True)

    def _note(self, text, bad):
        """A line under the fields: amber when something is off, plain when it is gone again."""
        self.info.setStyleSheet(f"color: {theme.color('warn')};" if bad else "")
        self.info.setText(text)

    def options(self) -> dict:
        return {"text": self.text.toPlainText(),
                "ecc": str(self.ecc.currentData()),
                "module": round(self.module.value(), 6),
                "thickness": round(self.thickness.value(), 6),
                "relief": round(self.relief.value(), 6),
                "mode": str(self.mode.currentData()),
                "quiet": int(self.quiet.value()),
                "radius": round(self.radius.value(), 6),
                "hole": round(self.hole.value(), 6),
                "caption": self.caption.text().strip(),
                "plate_color": self._plate,
                "code_color": self._code}


class Text3DDialog(QDialog):
    """The "3D Text…" dialog: a part that is made of letters.

    Here the text is the part itself, so the dialog starts with the text and how tall its letters
    are; the height is the height of a capital, which is what text is read by. The depth is how
    thick the letters are, and since they stand on that side, a shallow text is a plate with a
    name on it and a deep one is a knob you can grab. Bold strokes read from further away and wear
    less quickly. The alignment says how the lines of several lines stand under each other; the
    whole block is centred, because that is where a part is placed. The values come from Settings
    and are remembered, the text too.

    The **path** is the line the letters follow: a straight one, or a circle the letters stand on.
    On an arc the radius is that circle and the choice between the outside and the inside says
    which way the letters wear their feet: outside reads clockwise over the top, the way a name
    stands on the lid of a round box, inside reads counter clockwise under the bottom, the way text
    stands in a ring. An arc takes one line of text, so while the text has more, the text field
    stays red and OK waits; the alignment is about lines under each other, so an arc does not need
    it and the row disappears.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("3D Text"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=0.5):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(2)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.text = QPlainTextEdit()
        self.text.setPlainText(s.text3d_text)
        self.text.setTabChangesFocus(True)
        self.text.setToolTip(tr("The text of the part; Enter starts the next line"))
        self.family = QFontComboBox()
        self.family.setCurrentFont(QFont(s.text3d_family or fonts.default_family()))
        self.family.setToolTip(tr("The font of the letters"))
        self.height = spin(text3d.HEIGHT_MIN, text3d.HEIGHT_MAX, s.text3d_height)
        self.height.setToolTip(tr("The height of a capital letter, which is what text is read by"))
        self.depth = spin(text3d.DEPTH_MIN, text3d.DEPTH_MAX, s.text3d_depth)
        self.depth.setToolTip(tr("How thick the letters are, which is how the part stands "
                                 "on the bed"))
        self.bold = QCheckBox(tr("Bold"))
        self.bold.setChecked(bool(s.text3d_bold))
        self.bold.setToolTip(tr("Thicker strokes, which read from further away and wear less"))
        self.path = QComboBox()
        for label, key in ((tr("Straight"), "straight"), (tr("Arc"), "arc")):
            self.path.addItem(label, key)
        self.path.setCurrentIndex(max(0, self.path.findData(s.text3d_path)))
        self.path.setToolTip(tr("Whether the letters stand on a line or follow a circle"))
        self.radius = spin(text3d.RADIUS_MIN, text3d.RADIUS_MAX, s.text3d_radius, 1.0)
        self.radius.setToolTip(tr("The radius of the circle the letters stand on with their "
                                  "baseline"))
        self.inside = QCheckBox(tr("Text on the inside of the arc"))
        self.inside.setChecked(bool(s.text3d_inside))
        self.inside.setToolTip(tr("The letters wear their feet outward and read counter clockwise "
                                  "under the bottom, the way text stands in a ring; on the outside "
                                  "they stand on the circle and read clockwise over the top"))
        self.align = QComboBox()
        for label, key in ((tr("Left"), "left"), (tr("Centre"), "centre"),
                           (tr("Right"), "right")):
            self.align.addItem(label, key)
        self.align.setCurrentIndex(max(0, self.align.findData(s.text3d_align)))
        self.align.setToolTip(tr("How the lines stand under each other"))
        self.info = QLabel()
        self.info.setWordWrap(True)
        lay.addRow(tr("Text"), self.text)
        lay.addRow(tr("Font"), self.family)
        lay.addRow(tr("Text height"), self.height)
        lay.addRow(tr("Depth"), self.depth)
        lay.addRow("", self.bold)
        lay.addRow(tr("Path"), self.path)
        lay.addRow(tr("Arc radius"), self.radius)
        lay.addRow("", self.inside)
        lay.addRow(tr("Alignment"), self.align)
        lay.addRow("", self.info)
        self.text.textChanged.connect(self._check)
        self.path.currentIndexChanged.connect(self._check)
        self.bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.bb.accepted.connect(self.accept)
        self.bb.rejected.connect(self.reject)
        lay.addRow(self.bb)
        self._check()

    def _check(self, *_):
        """Which fields an arc needs, and whether this text fits on an arc at all."""
        arc = str(self.path.currentData()) == "arc"
        for w in (self.radius, self.inside):      # an arc brings its own fields
            self.layout().setRowVisible(w, arc)
        self.layout().setRowVisible(self.align, not arc)   # lines under each other: not an arc
        if arc and text3d.arc_lines(self.text.toPlainText()) > 1:
            self.text.setStyleSheet(f"border: 1px solid {theme.color('invalid')};")
            self.info.setStyleSheet(f"color: {theme.color('warn')};")
            self.info.setText(tr("An arc takes one line of text"))
            self.bb.button(QDialogButtonBox.Ok).setEnabled(False)
            return
        self.text.setStyleSheet("")
        self.info.setStyleSheet("")
        self.info.setText("")
        self.bb.button(QDialogButtonBox.Ok).setEnabled(True)

    def options(self) -> dict:
        return {"text": self.text.toPlainText(),
                "family": str(self.family.currentFont().family()),
                "height": round(self.height.value(), 6),
                "depth": round(self.depth.value(), 6),
                "bold": bool(self.bold.isChecked()),
                "align": str(self.align.currentData()),
                "path": str(self.path.currentData()),
                "radius": round(self.radius.value(), 6),
                "inside": bool(self.inside.isChecked())}


#: the ghost of the shape over the model: blue when it stands on the face, red when it goes in
RAISED_COLOR, ENGRAVED_COLOR = (0.35, 0.6, 1.0), (0.95, 0.3, 0.25)


class FaceTextDialog(QDialog):
    """The "Text or Logo on Face…" dialog: letters or a drawing on a face that is already there.

    Here the text is not the part: it goes on one flat face of a part that is already in the model,
    so the dialog asks where the shape comes from - the letters of a text, or the filled shapes of
    an SVG or DXF drawing scaled to the width that is asked for - and whether it stands `relief`
    millimetres on the face or is cut `relief` millimetres into it. The two are read differently: a
    relief is a height that catches the light, an engraving may not go past the surface, so the same
    field is called "Relief" or "Depth" and the ghost above the model is blue or red.

    The rotation and the two offsets place the shape *on* the face: it reads along the reading
    direction of that face - the way the text of the sheet reads over a horizontal face and the way
    a box reads over its front - and stands in the middle of it unless it is moved. The ghost is
    shown over the model while the fields are touched, because whether a logo is big enough and
    stands where it belongs is judged in the model, not beside the fields. What stands out over the
    edge of the face is said but not forbidden, because a logo that is cut by the edge is sometimes
    exactly what was meant; a pocket deeper than the part is thick under that face is refused,
    because it would come out at the back. A raised shape wears a color of its own, picked here and
    started at the color of the part, so a name in another filament prints as one part with two
    colors; an engraving needs no color, because the pocket is the material it is cut in, so that
    field is only shown for a relief. A QR code is the third shape: its text is what the code
    holds, its width is how wide the whole code becomes and its error correction says how much of
    it may be damaged and still be read; a code is tested with the quiet zone of light modules a
    reader needs around it, so a code whose band falls off the face is said too. The values come
    from Settings, and the text, the font
    and the height are those of 3D text, because they are the same letters.
    """

    def __init__(self, win, g, fid):
        super().__init__(win)
        self.win, self.g, self.fid = win, g, fid
        s = win.settings
        self.setWindowTitle(tr("Text or Logo on Face"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=0.5, suffix=" mm"):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(2)
            sp.setSingleStep(step)
            sp.setSuffix(suffix)
            sp.setValue(float(value))
            sp.valueChanged.connect(self._changed)
            return sp

        self.part = QLabel(str(g.name))
        self.source = QComboBox()
        for label, key in ((tr("Text"), "text"), (tr("Drawing (SVG or DXF)"), "drawing"),
                           (tr("QR code"), "qr")):
            self.source.addItem(label, key)
        self.source.setCurrentIndex(max(0, self.source.findData(s.face_text_source)))
        self.source.setToolTip(tr("Whether the shape is made of letters or comes from a drawing"))
        self.text = QPlainTextEdit()
        self.text.setPlainText(s.text3d_text)
        self.text.setTabChangesFocus(True)
        self.text.setFixedHeight(56)
        self.text.setToolTip(tr("The text on the face; Enter starts the next line"))
        self.family = QFontComboBox()
        self.family.setCurrentFont(QFont(s.text3d_family or fonts.default_family()))
        self.family.setToolTip(tr("The font of the letters"))
        self.height = spin(text3d.HEIGHT_MIN, text3d.HEIGHT_MAX, s.text3d_height, 1.0)
        self.height.setToolTip(tr("The height of a capital letter, which is what text is read by"))
        self.bold = QCheckBox(tr("Bold"))
        self.bold.setChecked(bool(s.text3d_bold))
        self.bold.setToolTip(tr("Thicker strokes, which read from further away and wear less"))
        self.file = QLineEdit(str(s.face_text_file))
        self.file.setPlaceholderText(tr("An SVG or DXF file"))
        self.file.setToolTip(tr("The drawing to put on the face; the holes in it stay holes"))
        browse = QPushButton(tr("Browse…"))
        browse.clicked.connect(self._browse)
        where = self.drawing_row = QWidget()
        row = QHBoxLayout(where)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.file)
        row.addWidget(browse)
        self.width = spin(face_text.WIDTH_MIN, face_text.WIDTH_MAX, s.face_text_width, 1.0)
        self.width.setToolTip(tr("How wide the drawing becomes on the face; its height scales "
                                 "along with it"))
        self.ecc = QComboBox()
        for level in qr.ECC_LEVELS:
            self.ecc.addItem(tr("{level} - {p} % may be damaged").format(
                level=level, p=qr.ECC_DAMAGE[level]), level)
        self.ecc.setCurrentIndex(max(0, self.ecc.findData(s.face_text_ecc)))
        self.ecc.setToolTip(tr("How much of the code may be damaged or covered and still be read"))
        self.mode = QComboBox()
        for label, key in ((tr("Raised"), "raised"), (tr("Engraved"), "engraved")):
            self.mode.addItem(label, key)
        self.mode.setCurrentIndex(max(0, self.mode.findData(s.face_text_mode)))
        self.mode.setToolTip(tr("Whether the shape stands on the face or is cut into it"))
        self.relief = spin(face_text.RELIEF_MIN, face_text.RELIEF_MAX, s.face_text_relief, 0.1)
        start = QColor(str(s.face_text_color or ""))
        if not start.isValid():
            # nothing picked yet: a raised shape starts out wearing the color of the part itself
            start = QColor(str(g.color or ""))
        self._color = start.name() if start.isValid() else ""
        self.color = QPushButton(self._color)
        self.color.setIcon(swatch(self._color, 20))
        self.color.setToolTip(tr("The color the raised shape wears; an engraving wears the color "
                                 "of the part it is cut in"))
        self.color.clicked.connect(self._choose_color)
        self.rotation = spin(face_text.ROTATION_MIN, face_text.ROTATION_MAX,
                             s.face_text_rotation, 5.0, " °")
        self.rotation.setToolTip(tr("How far the shape turns about the normal of the face; the "
                                    "letters always hang right way up on the face"))
        self.offset_x = spin(-1000.0, 1000.0, s.face_text_offset_x)
        self.offset_x.setToolTip(tr("How far the shape moves over the face, along the direction "
                                    "it reads in"))
        self.offset_y = spin(-1000.0, 1000.0, s.face_text_offset_y)
        self.offset_y.setToolTip(tr("How far the shape moves over the face, up that face"))
        self.info = QLabel()
        self.info.setWordWrap(True)
        lay.addRow(tr("Part"), self.part)
        lay.addRow(tr("Shape"), self.source)
        lay.addRow(tr("Text"), self.text)
        lay.addRow(tr("Font"), self.family)
        lay.addRow(tr("Text height"), self.height)
        lay.addRow("", self.bold)
        lay.addRow(tr("Drawing file"), where)
        lay.addRow(tr("Width"), self.width)
        lay.addRow(tr("Error correction"), self.ecc)
        lay.addRow(tr("Style"), self.mode)
        lay.addRow(tr("Relief"), self.relief)
        lay.addRow(tr("Color"), self.color)
        lay.addRow(tr("Rotation"), self.rotation)
        lay.addRow(tr("Offset along"), self.offset_x)
        lay.addRow(tr("Offset up"), self.offset_y)
        lay.addRow("", self.info)
        self.bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.bb.accepted.connect(self.accept)
        self.bb.rejected.connect(self.reject)
        lay.addRow(self.bb)
        self.source.currentIndexChanged.connect(self._changed)
        self.mode.currentIndexChanged.connect(self._changed)
        self.ecc.currentIndexChanged.connect(self._changed)
        self.text.textChanged.connect(self._changed)
        self.file.textChanged.connect(self._changed)
        self.bold.toggled.connect(self._changed)
        self._changed()

    def _browse(self):
        """The two formats a drawing comes in, the same ones an import takes."""
        path, _filter = QFileDialog.getOpenFileName(
            self, tr("Drawing file"), os.path.dirname(self.file.text().strip()),
            tr("Vector drawings") + " (" + " ".join("*" + ext
                                                    for ext in vector_import.VECTOR_EXTENSIONS)
            + ")")
        if path:
            self.file.setText(path)

    def _choose_color(self):
        """The color of the raised shape, with the picker the Materials panel uses too."""
        c = QColorDialog.getColor(QColor(self._color), self, tr("Color of the shape"))
        if c.isValid():
            self.pick_color(c.name())

    def pick_color(self, color):
        """Wear `color` on the raised shape; nothing at all means the color of the part itself."""
        c = QColor(str(color or ""))
        self._color = c.name() if c.isValid() else ""
        self.color.setIcon(swatch(self._color, 20))
        self.color.setText(self._color)

    def spec(self) -> face_text.Spec:
        """What goes on the face now, as the core of the feature reads it."""
        return face_text.Spec(source=str(self.source.currentData()),
                              mode=str(self.mode.currentData()),
                              text=self.text.toPlainText(),
                              family=str(self.family.currentFont().family()),
                              height=round(self.height.value(), 6),
                              bold=bool(self.bold.isChecked()),
                              file=self.file.text().strip(),
                              width=round(self.width.value(), 6),
                              ecc=str(self.ecc.currentData()),
                              relief=round(self.relief.value(), 6),
                              rotation=round(self.rotation.value(), 6),
                              offset_x=round(self.offset_x.value(), 6),
                              offset_y=round(self.offset_y.value(), 6),
                              color=self._color)

    def _changed(self, *_):
        """The ghost of the shape over the model, and what the dialog has to say about it.

        A shape that cannot be built at all - no text, a file that is not there, a drawing with
        nothing closed in it - is said in the same line as a shape that hangs over the edge of the
        face, and takes OK away; the first is nothing to press OK with and the second is only
        something to know. Whether an engraving is deeper than the part is thick under the face is
        not asked here: that is asked of the part, which can be work, so OK answers it and the
        window says it in the status bar.
        """
        spec = self.spec()
        src = spec.source
        for w in (self.family, self.height, self.bold):
            self.layout().setRowVisible(w, src == "text")
        self.layout().setRowVisible(self.text, src != "drawing")
        self.layout().setRowVisible(self.drawing_row, src == "drawing")
        self.layout().setRowVisible(self.width, src != "text")
        self.layout().setRowVisible(self.ecc, src == "qr")
        self.text.setToolTip(tr("The text on the face; Enter starts the next line")
                             if src != "qr" else
                             tr("What the code holds: a link, a number or a text; Enter starts the "
                                "next line"))
        self.width.setToolTip(tr("How wide the drawing becomes on the face; its height scales "
                                 "along with it") if src == "drawing" else
                              tr("How wide the whole code becomes on the face; one module of it is "
                                 "that width over the number of modules of the code"))
        self.layout().setRowVisible(self.color, spec.mode != "engraved")
        self.layout().labelForField(self.relief).setText(
            tr("Depth") if spec.mode == "engraved" else tr("Relief"))
        try:
            check = face_text.preview(self.g, self.fid, spec)
        except ValueError as exc:
            self.win.view.clear_overlay_solid()
            self._note(str(exc), True)
            self.bb.button(QDialogButtonBox.Ok).setEnabled(False)
            return
        self.win.view.set_overlay_solid(
            None if check.shape.is_empty() else MeshData(check.shape),
            ENGRAVED_COLOR if spec.mode == "engraved" else RAISED_COLOR)
        self._note("" if check.on_face else
                   (tr("The quiet zone of the code falls off the face.") if spec.source == "qr"
                    else tr("The shape stands out over the edge of the face.")), not check.on_face)
        self.bb.button(QDialogButtonBox.Ok).setEnabled(True)

    def _note(self, text, bad):
        """A line under the fields: amber when something is off, plain when it is gone again."""
        self.info.setStyleSheet(f"color: {theme.color('warn')};" if bad else "")
        self.info.setText(text)

    def done(self, result):
        self.win.view.clear_overlay_solid()
        super().done(result)

    def closeEvent(self, event):
        self.win.view.clear_overlay_solid()
        super().closeEvent(event)


class WrapTextDialog(QDialog):
    """The "Text on Curved Face…" dialog: letters or the closed shapes of the worksheet wrapped
    around the side of a cylinder or a cone of a part.

    Here the text is not on a flat face but on the side of a round part, the way the name stands
    on a cup or the numbers on a knob: the surface is fitted first - the facets of the side that
    the selected face belongs to, joined by soft edges - and the shape is laid out as if that
    surface were unrolled, x around the axis as an arc length and y along it, and then warped onto
    it. The dialog asks where the shape comes from - the letters of a text, or the closed shapes
    that are selected on the worksheet - and whether it stands `depth` millimetres on the surface
    or is cut `depth` millimetres into it, the same two readings as the text on a face. The angle
    and the offset place it on the side: the angle turns it around the axis, zero at the direction
    of the selected face, and the offset moves it along the axis, zero in the middle of the
    surface. The ghost is shown over the model while the fields are touched, because whether a
    word is long enough for the circumference and stands where it belongs is judged in the model,
    not beside the fields; text that runs past the end of the side, or taller than it is, is said
    and takes OK away, with the largest height that would fit. A raised text wears a color of its
    own, picked here and started at the color of the part, while a cut wears the color of the
    part, because the pocket is the material it is cut in. The values come from Settings, and the
    text, the font and the height are those of 3D text, because they are the same letters.
    """

    def __init__(self, win, g, fid):
        super().__init__(win)
        self.win, self.g, self.fid = win, g, fid
        s = win.settings
        self.setWindowTitle(tr("Text on Curved Face"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=0.5, suffix=" mm"):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(2)
            sp.setSingleStep(step)
            sp.setSuffix(suffix)
            sp.setValue(float(value))
            sp.valueChanged.connect(self._changed)
            return sp

        self.part = QLabel(str(g.name))
        #: the closed shapes of the worksheet selection, as they stood when the dialog opened
        self.sheet_paths = tuple(p for p in win.sheet_view.selected_paths()
                                 if p.closed and len(p.pts) >= 3)
        self.source = QComboBox()
        for label, key in ((tr("Text"), "text"),
                           (tr("Selected shapes on the worksheet"), "sheet")):
            self.source.addItem(label, key)
        self.source.setCurrentIndex(max(0, self.source.findData(s.wrap_text_source)))
        self.source.setToolTip(tr("Whether the shape is made of letters or comes from the "
                                  "worksheet"))
        item = self.source.model().item(self.source.findData("sheet"))
        if not self.sheet_paths:
            item.setEnabled(False)
            item.setToolTip(tr("Select one or more closed shapes on the worksheet first."))
        if self.source.currentData() == "sheet" and not self.sheet_paths:
            self.source.setCurrentIndex(self.source.findData("text"))
        self.text = QPlainTextEdit()
        self.text.setPlainText(s.text3d_text)
        self.text.setTabChangesFocus(True)
        self.text.setFixedHeight(56)
        self.text.setToolTip(tr("The text on the surface; Enter starts the next line"))
        self.family = QFontComboBox()
        self.family.setCurrentFont(QFont(s.text3d_family or fonts.default_family()))
        self.family.setToolTip(tr("The font of the letters"))
        self.height = spin(text3d.HEIGHT_MIN, text3d.HEIGHT_MAX, s.text3d_height, 1.0)
        self.height.setToolTip(tr("The height of a capital letter, which is what text is read by"))
        self.bold = QCheckBox(tr("Bold"))
        self.bold.setChecked(bool(s.text3d_bold))
        self.bold.setToolTip(tr("Thicker strokes, which read from further away and wear less"))
        self.mode = QComboBox()
        for label, key in ((tr("Raised"), "raise"), (tr("Engraved"), "cut")):
            self.mode.addItem(label, key)
        self.mode.setCurrentIndex(max(0, self.mode.findData(s.wrap_text_mode)))
        self.mode.setToolTip(tr("Whether the text stands on the surface or is cut into it"))
        self.depth = spin(wrap_text.DEPTH_MIN, wrap_text.DEPTH_MAX, s.wrap_text_depth, 0.1)
        self.depth.setToolTip(tr("How high the text stands above the surface, or how deep it goes "
                                 "in"))
        start = QColor(str(s.wrap_text_color or ""))
        if not start.isValid():
            # nothing picked yet: a raised text starts out wearing the color of the part itself
            start = QColor(str(g.color or ""))
        self._color = start.name() if start.isValid() else ""
        self.color = QPushButton(self._color)
        self.color.setIcon(swatch(self._color, 20))
        self.color.setToolTip(tr("The color the raised text wears; a cut wears the color of the "
                                 "part it is cut in"))
        self.color.clicked.connect(self._choose_color)
        self.angle = spin(-360.0, 360.0, s.wrap_text_angle, 5.0, " °")
        self.angle.setToolTip(tr("How far the text turns around the axis of the part; zero is the "
                                 "direction of the selected face"))
        self.offset = spin(-1000.0, 1000.0, s.wrap_text_offset)
        self.offset.setToolTip(tr("How far the text moves along the axis of the part; zero is the "
                                  "middle of the surface"))
        self.info = QLabel()
        self.info.setWordWrap(True)
        lay.addRow(tr("Part"), self.part)
        lay.addRow(tr("Shape"), self.source)
        lay.addRow(tr("Text"), self.text)
        lay.addRow(tr("Font"), self.family)
        lay.addRow(tr("Text height"), self.height)
        lay.addRow("", self.bold)
        lay.addRow(tr("Style"), self.mode)
        lay.addRow(tr("Relief"), self.depth)
        lay.addRow(tr("Color"), self.color)
        lay.addRow(tr("Angle"), self.angle)
        lay.addRow(tr("Offset along the axis"), self.offset)
        lay.addRow("", self.info)
        self.bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.bb.accepted.connect(self.accept)
        self.bb.rejected.connect(self.reject)
        lay.addRow(self.bb)
        self.source.currentIndexChanged.connect(self._changed)
        self.mode.currentIndexChanged.connect(self._changed)
        self.text.textChanged.connect(self._changed)
        self.bold.toggled.connect(self._changed)
        self._changed()

    def _choose_color(self):
        """The color of the raised text, with the picker the Materials panel uses too."""
        c = QColorDialog.getColor(QColor(self._color), self, tr("Color of the shape"))
        if c.isValid():
            self.pick_color(c.name())

    def pick_color(self, color):
        """Wear `color` on the raised text; nothing at all means the color of the part itself."""
        c = QColor(str(color or ""))
        self._color = c.name() if c.isValid() else ""
        self.color.setIcon(swatch(self._color, 20))
        self.color.setText(self._color)

    def spec(self) -> wrap_text.Spec:
        """What wraps around the surface now, as the core of the feature reads it."""
        return wrap_text.Spec(source=str(self.source.currentData()),
                              mode=str(self.mode.currentData()),
                              text=self.text.toPlainText(),
                              family=str(self.family.currentFont().family()),
                              height=round(self.height.value(), 6),
                              bold=bool(self.bold.isChecked()),
                              sheet=self.sheet_paths,
                              depth=round(self.depth.value(), 6),
                              angle=round(self.angle.value(), 6),
                              offset=round(self.offset.value(), 6),
                              color=self._color)

    def _changed(self, *_):
        """The ghost of the text over the model, and what the dialog has to say about it.

        A shape that cannot be built at all - no text, a worksheet selection that is gone, text
        that does not fit on the side - is said in the same line and takes OK away, because there
        would be nothing to press OK with."""
        spec = self.spec()
        for w in (self.text, self.family, self.height, self.bold):
            self.layout().setRowVisible(w, spec.source == "text")
        self.layout().setRowVisible(self.color, spec.mode != "cut")
        self.layout().labelForField(self.depth).setText(
            tr("Depth") if spec.mode == "cut" else tr("Relief"))
        try:
            shape = wrap_text.preview(self.g, self.fid, spec)
        except ValueError as exc:
            self.win.view.clear_overlay_solid()
            self._note(str(exc), True)
            self.bb.button(QDialogButtonBox.Ok).setEnabled(False)
            return
        self.win.view.set_overlay_solid(
            None if shape.is_empty() else MeshData(shape),
            ENGRAVED_COLOR if spec.mode == "cut" else RAISED_COLOR)
        self._note("", False)
        self.bb.button(QDialogButtonBox.Ok).setEnabled(True)

    def _note(self, text, bad):
        """A line under the fields: amber when something is off, plain when it is gone again."""
        self.info.setStyleSheet(f"color: {theme.color('warn')};" if bad else "")
        self.info.setText(text)

    def done(self, result):
        self.win.view.clear_overlay_solid()
        super().done(result)

    def closeEvent(self, event):
        self.win.view.clear_overlay_solid()
        super().closeEvent(event)


class FaceTextureDialog(QDialog):
    """The "Texture on Face…" dialog: knurling, ribs or dimples on one flat face of a part.

    The pattern goes on the face the way the letters of the text on a face do - the same flat
    face, the same reading direction, the same outline with its holes - and is cut into the face
    or raised on it. The pattern is the diamond of a knurl, two families of V-grooves at plus and
    minus 45 degrees to the way the face reads, the straight ribs of one family at the angle that
    is asked for, or the round dimples of a hexagonal grid; the pitch is how far apart they stand,
    the depth how deep they go, the margin how far inside the outline of the face they stop, so
    the edge stays clean. A pitch under twice the depth of a V-groove would cut away the whole
    surface, and a face smaller than the margin all round has nothing to carry the pattern, so
    both are said and take OK away; a face so large that the pattern would need thousands upon
    thousands of grooves is said too, because those booleans would take a day. The ghost above
    the model shows what is about to be made while the fields are touched, red for a cut and blue
    for a raise, and the values come from Settings and are remembered.
    """

    def __init__(self, win, g, fid):
        super().__init__(win)
        self.win, self.g, self.fid = win, g, fid
        s = win.settings
        self.setWindowTitle(tr("Texture on Face"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=0.5, suffix=" mm"):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(2)
            sp.setSingleStep(step)
            sp.setSuffix(suffix)
            sp.setValue(float(value))
            sp.valueChanged.connect(self._changed)
            return sp

        self.part = QLabel(str(g.name))
        self.pattern = QComboBox()
        for label, key in ((tr("Knurl"), "knurl"), (tr("Ribs"), "ribs"),
                           (tr("Dimples"), "dimples")):
            self.pattern.addItem(label, key)
        self.pattern.setCurrentIndex(max(0, self.pattern.findData(s.face_texture_pattern)))
        self.pattern.setToolTip(tr("Which texture the face gets: a diamond knurl, straight ribs "
                                   "or round dimples"))
        self.pitch = spin(face_texture.PITCH_MIN, face_texture.PITCH_MAX, s.face_texture_pitch)
        self.pitch.setToolTip(tr("How far apart the grooves or the dimples stand"))
        self.depth = spin(face_texture.DEPTH_MIN, face_texture.DEPTH_MAX, s.face_texture_depth,
                          0.1)
        self.depth.setToolTip(tr("How deep the grooves or the dimples go into the face, or how "
                                 "high they stand above it"))
        self.angle = spin(face_texture.ANGLE_MIN, face_texture.ANGLE_MAX, s.face_texture_angle,
                          5.0, " °")
        self.angle.setToolTip(tr("How far the pattern turns in the face, from the way that face "
                                 "reads"))
        self.margin = spin(face_texture.MARGIN_MIN, face_texture.MARGIN_MAX, s.face_texture_margin)
        self.margin.setToolTip(tr("How far inside the outline of the face the texture stops, so "
                                  "the edge stays clean"))
        self.mode = QComboBox()
        for label, key in ((tr("Cut"), "cut"), (tr("Raise"), "raise")):
            self.mode.addItem(label, key)
        self.mode.setCurrentIndex(max(0, self.mode.findData(s.face_texture_mode)))
        self.mode.setToolTip(tr("Whether the texture is cut into the face or stands above it"))
        self.info = QLabel()
        self.info.setWordWrap(True)
        lay.addRow(tr("Part"), self.part)
        lay.addRow(tr("Pattern"), self.pattern)
        lay.addRow(tr("Pitch"), self.pitch)
        lay.addRow(tr("Depth"), self.depth)
        lay.addRow(tr("Angle"), self.angle)
        lay.addRow(tr("Margin"), self.margin)
        lay.addRow(tr("Style"), self.mode)
        lay.addRow("", self.info)
        self.bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.bb.accepted.connect(self.accept)
        self.bb.rejected.connect(self.reject)
        lay.addRow(self.bb)
        self.pattern.currentIndexChanged.connect(self._changed)
        self.mode.currentIndexChanged.connect(self._changed)
        self._changed()

    def spec(self) -> face_texture.Spec:
        """What goes on the face now, as the core of the feature reads it."""
        return face_texture.Spec(pattern=str(self.pattern.currentData()),
                                 pitch=round(self.pitch.value(), 6),
                                 depth=round(self.depth.value(), 6),
                                 angle=round(self.angle.value(), 6),
                                 margin=round(self.margin.value(), 6),
                                 mode=str(self.mode.currentData()))

    def _changed(self, *_):
        """The ghost of the pattern over the model, and what the dialog has to say about it.

        A pattern that cannot be built at all - a pitch under twice the depth of the grooves, a
        face too small for the margin, a face too large for the pitch - is said in the same line
        and takes OK away, because there is nothing to press OK with."""
        spec = self.spec()
        self.layout().setRowVisible(self.angle, spec.pattern != "dimples")
        try:
            pat = face_texture.preview(self.g, self.fid, spec)
        except ValueError as exc:
            self.win.view.clear_overlay_solid()
            self._note(str(exc), True)
            self.bb.button(QDialogButtonBox.Ok).setEnabled(False)
            return
        self.win.view.set_overlay_solid(
            None if pat.is_empty() else MeshData(pat),
            RAISED_COLOR if spec.mode == "raise" else ENGRAVED_COLOR)
        self._note("", False)
        self.bb.button(QDialogButtonBox.Ok).setEnabled(True)

    def _note(self, text, bad):
        """A line under the fields: amber when something is off, plain when it is gone again."""
        self.info.setStyleSheet(f"color: {theme.color('warn')};" if bad else "")
        self.info.setText(text)

    def done(self, result):
        self.win.view.clear_overlay_solid()
        super().done(result)

    def closeEvent(self, event):
        self.win.view.clear_overlay_solid()
        super().closeEvent(event)


class CableClipDialog(QDialog):
    """The "Cable Clip…" dialog: a printable clip that holds a cable against a wall or a desk.
    A clip is made for one cable, so the dialog starts with what it has to hold: the diameter of
    the cable or the bundle. The width is how high the clip stands, since it prints lying on its
    side, and the wall is the ring that springs back behind the cable. The opening is the mouth as
    a percentage of the cable: smaller than the cable, or the cable falls out, and wide enough to
    snap the cable in without tearing the ring. The foot is the tab that is screwed to the wall and
    the size is the screw that goes through it. The count puts that many clips in a row, so a run
    along a desk prints in one go. The values come from Settings and are remembered.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Cable clip"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=0.5):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(2)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.cable_d = spin(cable_clip.CABLE_MIN, cable_clip.CABLE_MAX, s.clip_cable_d)
        self.cable_d.setToolTip(tr("Across the cable or the bundle the clip has to hold"))
        self.width = spin(cable_clip.WIDTH_MIN, cable_clip.WIDTH_MAX, s.clip_width)
        self.width.setToolTip(tr("How high the clip stands, which is how wide it is: the cable "
                                 "runs through it like a sleeve"))
        self.wall = spin(cable_clip.WALL_MIN, cable_clip.WALL_MAX, s.clip_wall, 0.2)
        self.wall.setToolTip(tr("The ring around the cable, which springs back behind it"))
        self.opening = spin(100.0 * cable_clip.OPENING_MIN, 100.0 * cable_clip.OPENING_MAX,
                            100.0 * s.clip_opening, 1.0)
        self.opening.setDecimals(0)
        self.opening.setSuffix(" %")
        self.opening.setToolTip(tr("The mouth as a part of the cable: less than 100 % holds the "
                                   "cable, more lets it fall out"))
        self.base = spin(cable_clip.BASE_MIN, cable_clip.BASE_MAX, s.clip_base)
        self.base.setToolTip(tr("How thick the foot is that the screw goes through"))
        self.size = QComboBox()
        for size in sorted(threads.SCREW_HOLES, key=lambda m: float(m[1:])):
            self.size.addItem(size, size)
        self.size.setCurrentIndex(max(0, self.size.findData(s.clip_bore)))
        self.size.setToolTip(tr("The screw that fixes the clip to the wall or the desk"))
        self.count = QSpinBox()
        self.count.setRange(cable_clip.COUNT_MIN, cable_clip.COUNT_MAX)
        self.count.setValue(s.clip_count)
        self.count.setToolTip(tr("How many clips in a row, so a run of them prints in one go"))
        lay.addRow(tr("Cable diameter"), self.cable_d)
        lay.addRow(tr("Width"), self.width)
        lay.addRow(tr("Wall"), self.wall)
        lay.addRow(tr("Opening"), self.opening)
        lay.addRow(tr("Base"), self.base)
        lay.addRow(tr("Size"), self.size)
        lay.addRow(tr("Count"), self.count)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)

    def options(self) -> dict:
        return {"cable_d": round(self.cable_d.value(), 6),
                "width": round(self.width.value(), 6),
                "wall": round(self.wall.value(), 6),
                "opening": round(self.opening.value() / 100.0, 6),
                "base": round(self.base.value(), 6),
                "bore": str(self.size.currentData()),
                "count": int(self.count.value())}


class HingeDialog(QDialog):
    """The "Print-in-Place Hinge…" dialog: a hinge that prints as one piece and turns at once.

    A hinge is made for something that has to open, so the dialog starts with the leaves: how long
    the hinge is along the opening and how far and how thick each leaf is. The knuckles are the
    barrels that turn around one pin; their number is odd, so both ends of the hinge carry the pin
    and the pin cannot walk out. The clearance is the play between the pin and its hole and between
    two neighbouring barrels, which is what makes the hinge move once it is off the printer, and
    the pin is the rod the knuckles turn on. The values come from Settings and are remembered.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Print-in-place hinge"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=0.5):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(2)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.length = spin(hinge.LENGTH_MIN, hinge.LENGTH_MAX, s.hinge_length)
        self.length.setToolTip(tr("Along the pin, which is how wide the door, the lid or the "
                                  "case is"))
        self.width = spin(hinge.WIDTH_MIN, hinge.WIDTH_MAX, s.hinge_width)
        self.width.setToolTip(tr("How far one leaf reaches out from the pin, on each side of it"))
        self.thickness = spin(hinge.THICKNESS_MIN, hinge.THICKNESS_MAX, s.hinge_thickness, 0.2)
        self.thickness.setToolTip(tr("How thick each leaf is, which is also the wall of its "
                                     "knuckles"))
        self.knuckles = QSpinBox()
        self.knuckles.setRange(hinge.KNUCKLES_MIN, hinge.KNUCKLES_MAX)
        self.knuckles.setSingleStep(2)
        self.knuckles.setValue(s.hinge_knuckles if s.hinge_knuckles % 2 else s.hinge_knuckles + 1)
        self.knuckles.setToolTip(tr("How many barrels there are on the pin: an odd number, so the "
                                    "pin is held at both ends"))
        self.clearance = spin(hinge.CLEARANCE_MIN, hinge.CLEARANCE_MAX, s.hinge_clearance, 0.05)
        self.clearance.setToolTip(tr("The play between the pin and its hole and between two "
                                     "knuckles: too little freezes the hinge, too much makes it "
                                     "rattle"))
        self.pin_d = spin(hinge.PIN_MIN, hinge.PIN_MAX, s.hinge_pin_d)
        self.pin_d.setToolTip(tr("The rod the knuckles turn on, which prints as one piece with "
                                 "the leaf that carries it"))
        lay.addRow(tr("Length"), self.length)
        lay.addRow(tr("Width"), self.width)
        lay.addRow(tr("Thickness"), self.thickness)
        lay.addRow(tr("Knuckles"), self.knuckles)
        lay.addRow(tr("Clearance"), self.clearance)
        lay.addRow(tr("Pin diameter"), self.pin_d)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)

    def options(self) -> dict:
        return {"length": round(self.length.value(), 6),
                "width": round(self.width.value(), 6),
                "thickness": round(self.thickness.value(), 6),
                "knuckles": int(self.knuckles.value()),
                "clearance": round(self.clearance.value(), 6),
                "pin_d": round(self.pin_d.value(), 6)}


class HingeOnFacesDialog(QDialog):
    """The "Hinge on Two Faces…" dialog: the hinge of the loose hinge, stood on two faces.

    The hinge is already in the model, between the two faces that were selected, so the dialog does
    not ask where it goes: it asks how big it is. The size fields are those of the loose hinge, and
    two more say how the row is divided: how far the first hinge stands along the seam and how many
    hinges there are. The ghost over the model shows what the two halves together are, and the line
    under the fields says what the faces themselves mean: a hinge between two faces in one plane opens
    to the side of its leaves, like the lid of a box, until the leaves meet.
    """

    def __init__(self, win, frame=None):
        super().__init__(win)
        self.win = win
        self.frame = frame
        s = win.settings
        self.setWindowTitle(tr("Hinge on two faces"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=0.5):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(2)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.length = spin(hinge.LENGTH_MIN, hinge.LENGTH_MAX, s.hinge_length)
        self.length.setToolTip(tr("Along the pin; the hinge becomes shorter when the seam is "
                                  "shorter than this"))
        self.width = spin(hinge.WIDTH_MIN, hinge.WIDTH_MAX, s.hinge_width)
        self.width.setToolTip(tr("How far one leaf reaches out from the pin, on each side of it"))
        self.thickness = spin(hinge.THICKNESS_MIN, hinge.THICKNESS_MAX, s.hinge_thickness, 0.2)
        self.thickness.setToolTip(tr("How thick each leaf is, which is also the wall of its "
                                     "knuckles"))
        self.knuckles = QSpinBox()
        self.knuckles.setRange(hinge.KNUCKLES_MIN, hinge.KNUCKLES_MAX)
        self.knuckles.setSingleStep(2)
        self.knuckles.setValue(s.hinge_knuckles if s.hinge_knuckles % 2 else s.hinge_knuckles + 1)
        self.knuckles.setToolTip(tr("How many barrels there are on one pin: an odd number, so the "
                                    "pin is held at both ends"))
        self.clearance = spin(hinge.CLEARANCE_MIN, hinge.CLEARANCE_MAX, s.hinge_clearance, 0.05)
        self.clearance.setToolTip(tr("The play between the pin and its hole and between two "
                                     "knuckles: too little freezes the hinge, too much makes it "
                                     "rattle"))
        self.pin_d = spin(hinge.PIN_MIN, hinge.PIN_MAX, s.hinge_pin_d)
        self.pin_d.setToolTip(tr("The rod the knuckles turn on, which prints as one piece with "
                                 "the leaf that carries it"))
        self.offset = spin(-hinge_place.OFFSET_MAX, hinge_place.OFFSET_MAX,
                           s.hinge_face_offset)
        self.offset.setToolTip(tr("How far the first hinge stands from the start of the seam, "
                                  "along the line of the hinge"))
        self.count = QSpinBox()
        self.count.setRange(hinge_place.COUNT_MIN, hinge_place.COUNT_MAX)
        self.count.setValue(s.hinge_face_count)
        self.count.setToolTip(tr("How many hinges are put along the seam: one long hinge, or a row "
                                 "of shorter ones"))
        self.info = QLabel()
        lay.addRow(tr("Length"), self.length)
        lay.addRow(tr("Width"), self.width)
        lay.addRow(tr("Thickness"), self.thickness)
        lay.addRow(tr("Knuckles"), self.knuckles)
        lay.addRow(tr("Clearance"), self.clearance)
        lay.addRow(tr("Pin diameter"), self.pin_d)
        lay.addRow(tr("Offset along the seam"), self.offset)
        lay.addRow(tr("Number of hinges"), self.count)
        lay.addRow(self.info)
        for w in (self.length, self.width, self.thickness, self.knuckles, self.clearance,
                  self.pin_d, self.offset, self.count):
            w.valueChanged.connect(self._changed)
        self.bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.bb.accepted.connect(self.accept)
        self.bb.rejected.connect(self.reject)
        lay.addRow(self.bb)
        self._changed()

    def options(self) -> dict:
        return {"length": round(self.length.value(), 6),
                "width": round(self.width.value(), 6),
                "thickness": round(self.thickness.value(), 6),
                "knuckles": int(self.knuckles.value()),
                "clearance": round(self.clearance.value(), 6),
                "pin_d": round(self.pin_d.value(), 6),
                "offset": round(self.offset.value(), 6),
                "count": int(self.count.value())}

    def _changed(self, *_):
        """The hinge halves over the model, and what the faces have to say about them."""
        if self.frame is None:
            self.win.view.clear_overlay_solid()
            self._note(tr("Select two faces of two parts to hinge together."), True)
            self.bb.button(QDialogButtonBox.Ok).setEnabled(False)
            return
        try:
            sol_a, sol_b, _cut_a, _cut_b = hinge_place.placed_hinge(self.frame, **self.options())
            shape = sol_a + sol_b
        except ValueError as exc:
            self.win.view.clear_overlay_solid()
            self._note(str(exc), True)
            self.bb.button(QDialogButtonBox.Ok).setEnabled(False)
            return
        if shape.is_empty():
            self.win.view.clear_overlay_solid()
            self._note(tr("No hinge fits on these faces."), True)
            self.bb.button(QDialogButtonBox.Ok).setEnabled(False)
            return
        self.win.view.set_overlay_solid(MeshData(shape))
        flat = abs(self.frame.turn[0] - self.frame.turn[1]) < 1e-6
        lines = [tr("Angle between the faces: {a}°").format(a=round(self.frame.angle))]
        if flat:
            lines.append(tr("The faces lie in one plane: the hinge opens to the side of its "
                            "leaves, like the lid of a box, until the leaves meet."))
        # the knuckles print round only when the pin lies flat on the bed; standing up they
        # are rings stacked on rings, and the gap between two of them closes
        upright = abs(float(self.frame.axis[2])) > 0.05
        if upright:
            lines.append(tr("Print with the hinge axis flat on the bed; the knuckles need it."))
        self._note("\n".join(lines), upright)
        self.bb.button(QDialogButtonBox.Ok).setEnabled(True)

    def _note(self, text, warn):
        """A line under the fields: amber when something is off, plain when it is gone again."""
        self.info.setStyleSheet(f"color: {theme.color('warn')};" if warn else "")
        self.info.setText(text)

    def done(self, result):
        self.win.view.clear_overlay_solid()
        super().done(result)

    def closeEvent(self, event):
        self.win.view.clear_overlay_solid()
        super().closeEvent(event)


class BallJointDialog(QDialog):
    """The "Print-in-Place Ball Joint…" dialog: a ball in its socket that prints in one piece.

    A ball joint is made for something that has to point any way it is put, so the dialog starts
    with the ball: how big it is and how much play it has in its seat. The stem is the rod that
    comes out of the ball and that you turn by hand, and the swing is how far it tilts to either
    side of upright; a thick stem needs a wide opening in the neck of the socket, and a wide
    opening leaves little of the ball to hide behind it, so the stem is what sets how far a joint
    of these sizes can turn. Under the fields stands what the joint really becomes: how far it
    turns, how deep the ball is caught and how tall it prints; when the stem or the swing asked for
    leaves nothing to hold the ball, or when a big ball stands too high for the floor asked for, the
    label says in the warning colour what the joint then becomes instead. The grip slits sawn in the
    wall of the socket are what makes the joint stay where it is moved to. The values come from
    Settings and are remembered.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Print-in-place ball joint"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=0.5):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(2)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.ball = spin(ball_joint.BALL_MIN, ball_joint.BALL_MAX, s.ball_joint_ball)
        self.ball.setToolTip(tr("The ball that turns in its socket; it stands on a slender foot "
                               "that you break off after printing"))
        self.clearance = spin(ball_joint.CLEARANCE_MIN, ball_joint.CLEARANCE_MAX,
                              s.ball_joint_clearance, 0.05)
        self.clearance.setToolTip(tr("The play between the ball and its seat: too little freezes "
                                    "the joint, too much makes it rattle"))
        self.stem = spin(ball_joint.STEM_MIN, ball_joint.STEM_MAX, s.ball_joint_stem)
        self.stem.setToolTip(tr("The rod that comes out of the ball and that you turn: a thick "
                               "stem needs a wide opening, and then little of the ball is left to "
                               "hold it"))
        self.swing = QDoubleSpinBox()
        self.swing.setRange(ball_joint.SWING_MIN, ball_joint.SWING_MAX)
        self.swing.setDecimals(1)
        self.swing.setSingleStep(5.0)
        self.swing.setSuffix(" °")
        self.swing.setValue(float(s.ball_joint_swing))
        self.swing.setToolTip(tr("How far the stem tilts to either side of upright before the "
                                "neck of the socket stops it"))
        self.wall = spin(ball_joint.WALL_MIN, ball_joint.WALL_MAX, s.ball_joint_wall, 0.1)
        self.wall.setToolTip(tr("How thick the wall of the socket is"))
        self.base = spin(ball_joint.BASE_MIN, ball_joint.BASE_MAX, s.ball_joint_base)
        self.base.setToolTip(tr("How thick the floor under the ball is: a big ball stands higher "
                               "and needs a thicker floor to reach the bed at a printable slope"))
        self.stem_len = spin(ball_joint.STEM_LEN_MIN, ball_joint.STEM_LEN_MAX,
                             s.ball_joint_stem_len)
        self.stem_len.setToolTip(tr("How far the stem stands above the neck of the socket"))
        self.grip = QSpinBox()
        self.grip.setRange(ball_joint.GRIP_MIN, ball_joint.GRIP_MAX)
        self.grip.setValue(int(s.ball_joint_grip))
        self.grip.setToolTip(tr("How many slots are sawn in the wall of the socket, so it presses "
                               "its neck around the ball and the joint stays where you put it: 0 "
                               "leaves the joint loose"))
        self.info = QLabel()
        lay.addRow(tr("Ball diameter"), self.ball)
        lay.addRow(tr("Clearance"), self.clearance)
        lay.addRow(tr("Stem diameter"), self.stem)
        lay.addRow(tr("Swing"), self.swing)
        lay.addRow(tr("Wall"), self.wall)
        lay.addRow(tr("Floor"), self.base)
        lay.addRow(tr("Stem length"), self.stem_len)
        lay.addRow(tr("Grip slits"), self.grip)
        lay.addRow(self.info)
        for w in (self.ball, self.clearance, self.stem, self.swing, self.wall, self.base,
                  self.stem_len, self.grip):
            w.valueChanged.connect(self._check)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)
        self._check()

    def _check(self, *_):
        """What a joint of these numbers really becomes, and what is taken from what was asked."""
        n = ball_joint.sizes(**self.options())
        parts = [tr("The stem turns {deg:.0f}° to either side and {cap:.1f} mm of the ball hides "
                    "behind an opening of {opening:.1f} mm; the joint prints {tall:.1f} mm tall on "
                    "a base of {wide:.1f} mm.")
                 .format(deg=n["swing"], cap=n["capture"], opening=n["opening"],
                         tall=n["height"], wide=n["base_d"])]
        warned = False
        if n["swing"] < self.swing.value() - 1e-6:
            warned = True
            parts.append(tr("A stem of {stem:.1f} mm at a swing of {ask:g}° leaves too little of "
                            "the ball behind the neck: this joint turns {deg:.0f}° at most.")
                         .format(stem=n["stem"], ask=self.swing.value(), deg=n["swing"]))
        if n["stem"] < self.stem.value() - 1e-6:
            warned = True
            parts.append(tr("A stem of {want:g} mm is too thick for a ball of {ball:g} mm: the "
                            "neck would hold nothing of the ball, so the stem becomes {stem:.1f} "
                            "mm.").format(want=self.stem.value(), ball=n["ball"], stem=n["stem"]))
        if n["floor"] > self.base.value() + 1e-6:
            warned = True
            parts.append(tr("A ball of {ball:g} mm stands too high above the bed for a floor of "
                            "{base:g} mm, so the floor becomes {floor:.1f} mm to keep the tip of "
                            "the ball printable.").format(ball=n["ball"], base=self.base.value(),
                                                          floor=n["floor"]))
        self.info.setStyleSheet(f"color: {theme.color('warn')};" if warned else "")
        self.info.setText("<i>" + " ".join(parts) + "</i>")

    def options(self) -> dict:
        return {"ball_d": round(self.ball.value(), 6),
                "clearance": round(self.clearance.value(), 6),
                "stem_d": round(self.stem.value(), 6),
                "swing": round(self.swing.value(), 6),
                "wall": round(self.wall.value(), 6),
                "base": round(self.base.value(), 6),
                "stem_len": round(self.stem_len.value(), 6),
                "grip": int(self.grip.value())}


class SnapFitDialog(QDialog):
    """The "Snap-Fit Clip…" dialog: a hook and a catch that click together after printing.

    A click is a bend that has to spring back, so the dialog starts with the beam: how long it
    is and how thick. The length is what saves it — the same barb on a beam twice as long
    strains only a quarter as much — and the material says how much bending strain the beam may
    take before it takes permanent damage. The width is the width of the beam and of the plate
    under it, and the undercut is how far the barb sticks out: deeper holds harder but bends
    the beam further, and no beam of these materials springs further than one and a half times
    its own thickness. Under the fields stands the strain of the click in percent, against the
    limit of the material; a clip above that limit is allowed — the user may know better — but
    the label then says in the warning colour that the clip will probably break, and how long
    the beam has to be to stay within the limit. The hook also only catches when its retaining
    face comes past the wall, and the slope of the lead-in eats millimetres off the beam for
    every millimetre of undercut; when too little beam is left to reach, the label says so in
    the same colour. The values come from Settings and are remembered.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Snap-Fit Clip"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=0.5):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(2)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.material = QComboBox()
        for name in snap_fit.MATERIALS:
            self.material.addItem(name, name)
        self.material.setCurrentIndex(max(0, self.material.findData(s.snap_material)))
        self.material.setToolTip(tr("How much bending strain your filament takes before it "
                                    "takes permanent damage"))
        self.length = spin(snap_fit.LENGTH_MIN, snap_fit.LENGTH_MAX, s.snap_length)
        self.length.setToolTip(tr("How long the beam is: a longer beam bends the same barb "
                                  "with less strain"))
        self.thickness = spin(snap_fit.THICKNESS_MIN, snap_fit.THICKNESS_MAX, s.snap_thickness,
                              0.1)
        self.thickness.setToolTip(tr("How thick the beam is: a thicker beam is stiffer and "
                                     "strains more at the same barb"))
        self.width = spin(snap_fit.WIDTH_MIN, snap_fit.WIDTH_MAX, s.snap_width)
        self.width.setToolTip(tr("The width of the beam and of the plate under it"))
        self.undercut = spin(snap_fit.UNDERCUT_MIN, min(snap_fit.UNDERCUT_MAX,
                                                        snap_fit.UNDERCUT_MAX_OF_T
                                                        * s.snap_thickness),
                             s.snap_undercut, 0.1)
        self.undercut.setToolTip(tr("How far the barb sticks out: at most {of} times the beam "
                                    "thickness, or the beam does not spring back").format(
                                        of=f"{snap_fit.UNDERCUT_MAX_OF_T:g}"))
        self.releasable = QCheckBox(tr("Releasable"))
        self.releasable.setChecked(bool(s.snap_releasable))
        self.releasable.setToolTip(tr("Lean the retaining face of the barb over, so the hook "
                                      "can be pulled out of the catch instead of holding"))
        self.info = QLabel()
        lay.addRow(tr("Material"), self.material)
        lay.addRow(tr("Beam length"), self.length)
        lay.addRow(tr("Beam thickness"), self.thickness)
        lay.addRow(tr("Width"), self.width)
        lay.addRow(tr("Undercut"), self.undercut)
        lay.addRow("", self.releasable)
        lay.addRow(self.info)
        for w in (self.length, self.thickness, self.width, self.undercut):
            w.valueChanged.connect(self._check)
        self.thickness.valueChanged.connect(self._keep_undercut)
        self.material.currentIndexChanged.connect(self._check)
        self.releasable.toggled.connect(self._check)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)
        self._check()

    def _keep_undercut(self, *_):
        """An undercut deeper than 1.5 times the beam thickness does not spring back."""
        self.undercut.setMaximum(min(snap_fit.UNDERCUT_MAX,
                                     snap_fit.UNDERCUT_MAX_OF_T * self.thickness.value()))

    def _check(self, *_):
        """How far the click strains the beam, against the limit of the chosen material."""
        name = str(self.material.currentData())
        lim = snap_fit.MATERIALS[name]
        eps = 100.0 * snap_fit.strain(self.thickness.value(), self.undercut.value(),
                                      self.length.value())
        if lim is None:
            self.info.setStyleSheet("")
            self.info.setText(tr("<i>Bending strain {eps:.1f} %; {mat} may bend freely</i>")
                              .format(eps=eps, mat=name))
        elif eps <= 100.0 * lim:
            self.info.setStyleSheet("")
            self.info.setText(tr("<i>Bending strain {eps:.1f} %; {mat} takes at most "
                                 "{lim:.1f} %</i>").format(eps=eps, mat=name, lim=100.0 * lim))
        else:
            need = snap_fit.shortest_beam(self.thickness.value(), self.undercut.value(), name)
            self.info.setStyleSheet(f"color: {theme.color('warn')};")
            self.info.setText(tr("Bending strain {eps:.1f} %, but {mat} takes at most "
                                 "{lim:.1f} %: this clip probably breaks when it clicks. Make "
                                 "the beam at least {mm} mm long.")
                              .format(eps=eps, mat=name, lim=100.0 * lim, mm=f"{need:.1f}"))
        reach = snap_fit.min_length(self.undercut.value())
        if self.length.value() < reach - 1e-9:
            self.info.setStyleSheet(f"color: {theme.color('warn')};")
            self.info.setText(self.info.text() + " " + tr(
                "A barb of {u:g} mm needs a beam of at least {l} mm to reach behind the wall "
                "of the catch").format(u=self.undercut.value(), l=f"{reach:.1f}"))

    def options(self) -> dict:
        return {"material": str(self.material.currentData()),
                "L": round(self.length.value(), 6),
                "t": round(self.thickness.value(), 6),
                "w": round(self.width.value(), 6),
                "undercut": round(self.undercut.value(), 6),
                "releasable": self.releasable.isChecked()}


class SpringDialog(QDialog):
    """The "Spring…" dialog: a zigzag spring that gives under compression, or a spiral one that
    gives when its hub is turned.

    Both springs start with the same strip: how thick it is and how tall it stands on the bed. The
    gap is the room the strip leaves to itself, so the turns can move without sticking together. A
    zigzag spring then needs the number of beams and their length; a spiral needs its turns and the
    radius where its middle line starts. The hole of a zigzag is the screw hole in each end pad; the
    bore of a spiral goes through its hub and is filed flat on one side, so a shaft filed to match
    turns with it; the lug hole fastens the outer end of the spiral. The material says how stiff the
    spring is, which the dialog works out and shows under the fields. Values that cannot be printed
    are changed into those that can, and the warning colour says what was changed; a spiral that
    would fold its own strip into the middle cannot be made at all. The values come from Settings and
    are remembered.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Spring"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=0.5):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(2)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.kind = QComboBox()
        self.kind.addItem(tr("Zigzag spring"), "zigzag")
        self.kind.addItem(tr("Spiral spring"), "spiral")
        self.kind.setCurrentIndex(max(0, self.kind.findData(str(s.spring_kind))))
        self.kind.setToolTip(tr("A zigzag spring is folded back and forth and takes compression; a "
                                "spiral spring is wound flat on the bed and takes turning"))
        self.material = QComboBox()
        for name in spring.MATERIALS:
            self.material.addItem(name, name)
        self.material.setCurrentIndex(max(0, self.material.findData(str(s.spring_material))))
        self.material.setToolTip(tr("The tensile modulus of the material says how hard the spring "
                                    "presses or turns back"))
        self.folds = QSpinBox()
        self.folds.setRange(spring.FOLDS_MIN, spring.FOLDS_MAX)
        self.folds.setValue(int(s.spring_folds))
        self.folds.setToolTip(tr("How many straight beams the strip is folded into"))
        self.length = spin(spring.LENGTH_MIN, spring.LENGTH_MAX, s.spring_length)
        self.length.setToolTip(tr("How long one straight beam of the zigzag is"))
        self.thickness = spin(spring.THICKNESS_MIN, spring.THICKNESS_MAX, s.spring_thickness, 0.1)
        self.thickness.setToolTip(tr("How thick the strip is: twice the thickness makes a spring "
                                     "eight times as stiff"))
        self.gap = spin(spring.GAP_MIN, spring.GAP_MAX, s.spring_gap)
        self.gap.setToolTip(tr("The room between two turns of the strip, so they can move apart"))
        self.height = spin(spring.HEIGHT_MIN, spring.HEIGHT_MAX, s.spring_height)
        self.height.setToolTip(tr("How tall the strip stands on the bed"))
        self.hole = spin(0.0, spring.HOLE_MAX, s.spring_hole)
        self.hole.setToolTip(tr("The screw hole in each end pad; zero leaves the pads solid"))
        self.turns = QSpinBox()
        self.turns.setRange(spring.TURNS_MIN, spring.TURNS_MAX)
        self.turns.setValue(int(s.spring_turns))
        self.turns.setToolTip(tr("How often the strip winds round the hub"))
        self.inner = spin(spring.INNER_MIN, spring.INNER_MAX, s.spring_inner)
        self.inner.setToolTip(tr("The radius of the middle line where the spiral begins"))
        self.bore = spin(0.0, spring.BORE_MAX, s.spring_bore)
        self.bore.setToolTip(tr("The shaft the hub turns on; zero leaves the hub solid"))
        self.lug = spin(0.0, spring.LUG, s.spring_lug)
        self.lug.setToolTip(tr("The screw hole in the square lug at the outer end; zero leaves no "
                               "lug"))
        self.info = QLabel()
        self.info.setWordWrap(True)
        lay.addRow(tr("Spring"), self.kind)
        lay.addRow(tr("Material"), self.material)
        lay.addRow(tr("Folds"), self.folds)
        lay.addRow(tr("Beam length"), self.length)
        lay.addRow(tr("Strip thickness"), self.thickness)
        lay.addRow(tr("Gap"), self.gap)
        lay.addRow(tr("Height"), self.height)
        lay.addRow(tr("Screw hole"), self.hole)
        lay.addRow(tr("Turns"), self.turns)
        lay.addRow(tr("Inner radius"), self.inner)
        lay.addRow(tr("D bore"), self.bore)
        lay.addRow(tr("Lug hole"), self.lug)
        lay.addRow(self.info)
        for w in (self.length, self.thickness, self.gap, self.height, self.hole, self.inner,
                  self.bore, self.lug):
            w.valueChanged.connect(self._changed)
        for w in (self.kind, self.material):
            w.currentIndexChanged.connect(self._changed)
        for w in (self.folds, self.turns):
            w.valueChanged.connect(self._changed)
        self.bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.bb.accepted.connect(self.accept)
        self.bb.rejected.connect(self.reject)
        lay.addRow(self.bb)
        self._changed()

    def _changed(self, *_):
        """The size and stiffness of the spring in the fields, and what has had to be changed."""
        zigzag = self.kind.currentData() == "zigzag"
        for w in (self.folds, self.length, self.hole):
            w.setEnabled(zigzag)
        for w in (self.turns, self.inner, self.bore, self.lug):
            w.setEnabled(not zigzag)
        try:
            n = spring.sizes(**self.options())
        except ValueError as exc:
            self.info.setStyleSheet(f"color: {theme.color('warn')};")
            self.info.setText("<i>" + str(exc) + "</i>")
            self.bb.button(QDialogButtonBox.Ok).setEnabled(False)
            return
        self.bb.button(QDialogButtonBox.Ok).setEnabled(True)
        parts = [tr("The spring stands {w:.1f} by {d:.1f} mm on the bed and is {h:.1f} mm tall; "
                    "the strip is {t:.2f} mm thick with {g:.2f} mm between its turns.")
                 .format(w=n["width"], d=n["height"], h=n["h"], t=n["t"], g=n["g"])]
        warned = False
        if zigzag:
            parts.append(tr("{n} beams of {l:g} mm press back with {k:.2f} N/mm; {mat} lets them "
                            "give {x:.1f} mm before they are worked hard, a force of {f:.1f} N.")
                         .format(n=n["folds"], l=n["L"], k=n["k"], mat=n["material"],
                                 x=n["travel"], f=n["force"]))
        else:
            parts.append(tr("{z} turns of {mat} strip, {len:.1f} mm long, resist turning with "
                            "{kt:.2f} N·mm per degree.")
                         .format(z=n["turns"], mat=n["material"], len=n["length"],
                                 kt=n["kt_deg"]))
            if self.bore.value() > 0.0 and n["bore"] <= 0.0:
                warned = True
                parts.append(tr("The hub of these numbers has no room for a bore, so it is made "
                                "solid."))
            elif n["bore"] < self.bore.value() - 1e-6:
                warned = True
                parts.append(tr("A bore of Ø{ask:.2f} mm leaves less than {wall:g} mm of hub, so "
                                "it becomes Ø{got:.2f} mm.").format(
                                    ask=self.bore.value(), wall=spring.HUB_WALL,
                                    got=n["bore"]))
            if n["lug"] < self.lug.value() - 1e-6:
                warned = True
                parts.append(tr("A lug hole of {ask:g} mm leaves less than {wall:g} mm in a lug of "
                                "{lug:g} mm, so it becomes {got:.2f} mm.").format(
                                    ask=self.lug.value(), wall=spring.LUG_WALL,
                                    lug=spring.LUG, got=n["lug"]))
        self.info.setStyleSheet(f"color: {theme.color('warn')};" if warned else "")
        self.info.setText("<i>" + " ".join(parts) + "</i>")

    def options(self) -> dict:
        return {"kind": str(self.kind.currentData()),
                "material": str(self.material.currentData()),
                "folds": int(self.folds.value()), "length": round(self.length.value(), 6),
                "thickness": round(self.thickness.value(), 6),
                "gap": round(self.gap.value(), 6), "height": round(self.height.value(), 6),
                "hole": round(self.hole.value(), 6), "turns": int(self.turns.value()),
                "inner": round(self.inner.value(), 6), "bore": round(self.bore.value(), 6),
                "lug": round(self.lug.value(), 6)}


class BatteryHolderDialog(QDialog):
    """The "Battery Holder…" dialog: a block that keeps round cells side by side.

    A holder is made for one kind of cell, so the dialog starts with the cell: the list gives the
    usual types and the cradles are built around the diameter and the length that belong to it. The
    count is how many cells stand side by side, the wall is the plastic between the cradles, around
    them and under them, and the clearance is the play a cell presses in with: too little and the
    cell does not go in, too much and it rattles in the holder. The grip is how much narrower the
    opening over a cradle is than the cell, so the cell snaps in instead of only lying in its
    cradle. The mounting screws are the flat head screws that fix the holder to a base through the
    floor, sunk under the cells, or none at all. The values come from Settings and are remembered.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Battery holder"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=0.5):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(2)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.cell = QComboBox()
        for name in battery_holder.CELLS:
            self.cell.addItem(name, name)
        self.cell.setCurrentIndex(max(0, self.cell.findData(s.battery_cell)))
        self.cell.setToolTip(tr("The cell the cradles are made for"))
        self.count = QSpinBox()
        self.count.setRange(battery_holder.COUNT_MIN, battery_holder.COUNT_MAX)
        self.count.setValue(s.battery_count)
        self.count.setToolTip(tr("How many cells stand side by side in the holder"))
        self.wall = spin(battery_holder.WALL_MIN, battery_holder.WALL_MAX, s.battery_wall, 0.2)
        self.wall.setToolTip(tr("The plastic between the cradles, around them and under them"))
        self.clearance = spin(battery_holder.CLEARANCE_MIN, battery_holder.CLEARANCE_MAX,
                              s.battery_clearance, 0.05)
        self.clearance.setToolTip(tr("The play around a cell: too little and it does not press in, "
                                     "too much and it rattles in the holder"))
        self.grip = spin(100.0 * battery_holder.GRIP_MIN, 100.0 * battery_holder.GRIP_MAX,
                         100.0 * s.battery_grip, 1.0)
        self.grip.setDecimals(0)
        self.grip.setSuffix(" %")
        self.grip.setToolTip(tr("How much narrower the opening over a cradle is than the cell: the "
                                "cell snaps in behind the lips and cannot fall out"))
        self.screw = QComboBox()
        self.screw.addItem(tr("None"), "none")
        for size in battery_holder.SCREWS[1:]:
            self.screw.addItem(size, size)
        self.screw.setCurrentIndex(max(0, self.screw.findData(s.battery_screw)))
        self.screw.setToolTip(tr("The flat head screws that fix the holder to a base through the "
                                 "floor, sunk under the cells"))
        lay.addRow(tr("Cell"), self.cell)
        lay.addRow(tr("Count"), self.count)
        lay.addRow(tr("Wall"), self.wall)
        lay.addRow(tr("Clearance"), self.clearance)
        lay.addRow(tr("Grip %"), self.grip)
        lay.addRow(tr("Mounting screws"), self.screw)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)

    def options(self) -> dict:
        return {"cell": str(self.cell.currentData()),
                "count": int(self.count.value()),
                "wall": round(self.wall.value(), 6),
                "clearance": round(self.clearance.value(), 6),
                "grip": round(self.grip.value() / 100.0, 6),
                "screw": str(self.screw.currentData())}


class StorageBinDialog(QDialog):
    """The "Storage Bin…" dialog: an open-top box with compartments and a ledge for a label.

    The three sizes are the outside of the bin, because that is what has to fit on the shelf, and
    the wall and the floor are the plastic around the inside. The radius rounds the vertical
    corners, the columns and the rows say how many compartments the dividers make, and the ledge
    is the sloped piece along the inside of the front wall on which a label lies readable. The
    values come from Settings and are remembered.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Storage bin"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=0.5):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(2)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.length = spin(storage_bin.LENGTH_MIN, storage_bin.LENGTH_MAX, s.bin_length, 5.0)
        self.length.setToolTip(tr("The outside length of the bin, along the front wall"))
        self.width = spin(storage_bin.WIDTH_MIN, storage_bin.WIDTH_MAX, s.bin_width, 5.0)
        self.width.setToolTip(tr("The outside width of the bin, from the front wall to the back"))
        self.height = spin(storage_bin.HEIGHT_MIN, storage_bin.HEIGHT_MAX, s.bin_height, 5.0)
        self.height.setToolTip(tr("The outside height of the bin, floor included"))
        self.wall = spin(storage_bin.WALL_MIN, storage_bin.WALL_MAX, s.bin_wall, 0.2)
        self.wall.setToolTip(tr("The plastic of the walls and of the dividers"))
        self.floor = spin(storage_bin.FLOOR_MIN, storage_bin.FLOOR_MAX, s.bin_floor, 0.2)
        self.floor.setToolTip(tr("The thickness of the bottom, so nothing walks out under the wall"))
        self.radius = spin(storage_bin.RADIUS_MIN, storage_bin.RADIUS_MAX, s.bin_radius, 0.5)
        self.radius.setToolTip(tr("The rounding of the vertical corners outside"))
        self.cols = QSpinBox()
        self.cols.setRange(storage_bin.COLS_MIN, storage_bin.COLS_MAX)
        self.cols.setValue(s.bin_cols)
        self.cols.setToolTip(tr("How many compartments lie next to each other along the length"))
        self.rows = QSpinBox()
        self.rows.setRange(storage_bin.COLS_MIN, storage_bin.COLS_MAX)
        self.rows.setValue(s.bin_rows)
        self.rows.setToolTip(tr("How many compartments lie next to each other along the width"))
        self.scoop = QCheckBox(tr("Open front"))
        self.scoop.setChecked(bool(s.bin_scoop))
        self.scoop.setToolTip(tr("From half the height up the front is open and the side walls "
                                 "run back at 45 degrees, so you reach in also when bins stand "
                                 "on each other"))
        self.label = QCheckBox(tr("Label slot"))
        self.label.setChecked(bool(s.bin_label))
        self.label.setToolTip(tr("A slot in the front wall into which a printed label slides "
                                 "from above, facing forward"))
        lay.addRow(tr("Length"), self.length)
        lay.addRow(tr("Width"), self.width)
        lay.addRow(tr("Height"), self.height)
        lay.addRow(tr("Wall"), self.wall)
        lay.addRow(tr("Floor"), self.floor)
        lay.addRow(tr("Radius"), self.radius)
        lay.addRow(tr("Columns"), self.cols)
        lay.addRow(tr("Rows"), self.rows)
        lay.addRow("", self.scoop)
        lay.addRow("", self.label)
        self.label_text = QLineEdit(s.bin_label_text)
        self.label_text.setPlaceholderText(tr("No label"))
        self.label_text.setToolTip(tr("Text for a printed label that slides into the slot in "
                                      "the front; leave it empty for no label"))
        self.label_text.setEnabled(self.label.isChecked())
        self.label.toggled.connect(self.label_text.setEnabled)
        lay.addRow(tr("Label text"), self.label_text)
        self.hanger = QCheckBox(tr("Wall hook"))
        self.hanger.setChecked(bool(s.bin_hanger))
        self.hanger.setToolTip(tr("A hook along the top of the back wall and a rib along its "
                                  "bottom, so the bin hangs on a rail of the bin wall rack"))
        lay.addRow("", self.hanger)
        self.stack = QCheckBox(tr("Stackable"))
        self.stack.setChecked(bool(s.bin_stack))
        self.stack.setToolTip(tr("A foot under the bin that drops into a bin of the same size, so "
                                 "the bins stand on each other without sliding off"))
        lay.addRow("", self.stack)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)

    def options(self) -> dict:
        return {"length": round(self.length.value(), 6),
                "width": round(self.width.value(), 6),
                "height": round(self.height.value(), 6),
                "wall": round(self.wall.value(), 6),
                "floor": round(self.floor.value(), 6),
                "radius": round(self.radius.value(), 6),
                "cols": int(self.cols.value()),
                "rows": int(self.rows.value()),
                "label": bool(self.label.isChecked()),
                "hanger": bool(self.hanger.isChecked()),
                "stack": bool(self.stack.isChecked()),
                "scoop": bool(self.scoop.isChecked()),
                "label_text": self.label_text.text().strip()}


class PegboardDialog(QDialog):
    """The "Pegboard…" dialog: the board itself, or a hook, a shelf or a tool holder for it.

    The kind says which part. For a part that hangs, the width is how thick it prints, the reach
    how far it stands out of the board and the board how thick the pegboard is; a holder also
    takes the size of the tool it holds. The board itself takes its holes across and down, its
    thickness and how far it stands off the wall. What a kind does not use is greyed out. The
    values come from Settings and are remembered.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Pegboard"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.kind = QComboBox()
        for kind, label in (("hook", tr("Hook")), ("shelf", tr("Shelf")),
                            ("holder", tr("Tool holder")), ("board", tr("Board"))):
            self.kind.addItem(label, kind)
        self.kind.setCurrentIndex(max(0, self.kind.findData(s.peg_kind)))
        self.width = spin(pegboard.WIDTH_MIN, pegboard.WIDTH_MAX, s.peg_width, 1.0)
        self.width.setToolTip(tr("How thick the part is, which is the height it prints"))
        self.reach = spin(pegboard.REACH_MIN, pegboard.REACH_MAX, s.peg_reach, 5.0)
        self.reach.setToolTip(tr("How far the part stands out of the board"))
        self.board = spin(pegboard.BOARD_MIN, pegboard.BOARD_MAX, s.peg_board, 0.5)
        self.board.setToolTip(tr("The thickness of the pegboard: the hook behind it fits that board "
                                 "with less than half a millimetre of play"))
        self.size = spin(pegboard.SIZE_MIN, pegboard.SIZE_MAX, s.peg_size, 1.0)
        self.size.setToolTip(tr("The tool the holder takes, across"))

        def count(lo, hi, value):
            sp = QSpinBox()
            sp.setRange(lo, hi)
            sp.setValue(int(value))
            return sp

        self.cols = count(pegboard.COLS_MIN, pegboard.COLS_MAX, s.peg_cols)
        self.cols.setToolTip(tr("Holes across the board, one inch apart"))
        self.rows = count(pegboard.ROWS_MIN, pegboard.ROWS_MAX, s.peg_rows)
        self.rows.setToolTip(tr("Holes down the board, one inch apart"))
        self.standoff = spin(pegboard.STANDOFF_MIN, pegboard.STANDOFF_MAX, s.peg_standoff, 1.0)
        self.standoff.setToolTip(tr("How far the board stands off the wall, room for the pegs "
                                    "behind it"))
        lay.addRow(tr("Part"), self.kind)
        lay.addRow(tr("Width"), self.width)
        lay.addRow(tr("Reach"), self.reach)
        lay.addRow(tr("Board"), self.board)
        lay.addRow(tr("Tool size"), self.size)
        lay.addRow(tr("Columns"), self.cols)
        lay.addRow(tr("Rows"), self.rows)
        lay.addRow(tr("Off the wall"), self.standoff)
        self.kind.currentIndexChanged.connect(self._kind_changed)
        self._kind_changed()
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)

    def _kind_changed(self, *_):
        kind = self.kind.currentData()
        for w in (self.width, self.reach):
            w.setEnabled(kind != "board")
        self.size.setEnabled(kind == "holder")
        for w in (self.cols, self.rows, self.standoff):
            w.setEnabled(kind == "board")

    def options(self) -> dict:
        return {"kind": str(self.kind.currentData()),
                "width": round(self.width.value(), 6),
                "reach": round(self.reach.value(), 6),
                "board": round(self.board.value(), 6),
                "size": round(self.size.value(), 6),
                "cols": int(self.cols.value()), "rows": int(self.rows.value()),
                "standoff": round(self.standoff.value(), 6)}


class FanGuardDialog(QDialog):
    """The "Fan Guard…" dialog: a grille for a square fan of a standard size.

    The fan size gives the plate and the spacing of the screw holes; the grille is rings,
    spokes or a grid, of bars as wide as `bar` with openings of `gap`, on a plate as thick as
    asked. Under the fields how much of the blade circle stays open. The values come from
    Settings and are remembered.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Fan guard"))
        lay = QFormLayout(self)

        def spin(lo, hi, value):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(0.2)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.fan = QComboBox()
        for size in sorted(fan_guard.FANS):
            self.fan.addItem(f"{size} mm", size)
        self.fan.setCurrentIndex(max(0, self.fan.findData(int(s.fan_size))))
        self.pattern = QComboBox()
        for name, label in (("rings", tr("Rings")), ("spokes", tr("Spokes")),
                            ("grid", tr("Grid"))):
            self.pattern.addItem(label, name)
        self.pattern.setCurrentIndex(max(0, self.pattern.findData(s.fan_pattern)))
        self.thickness = spin(fan_guard.THICK_MIN, fan_guard.THICK_MAX, s.fan_thickness)
        self.bar = spin(fan_guard.BAR_MIN, fan_guard.BAR_MAX, s.fan_bar)
        self.bar.setToolTip(tr("The width of every bar of the grille"))
        self.gap = spin(fan_guard.GAP_MIN, fan_guard.GAP_MAX, s.fan_gap)
        self.gap.setToolTip(tr("The widest opening of rings or a grid: what keeps fingers out"))
        self.info = QLabel()
        lay.addRow(tr("Fan"), self.fan)
        lay.addRow(tr("Grille"), self.pattern)
        lay.addRow(tr("Thickness"), self.thickness)
        lay.addRow(tr("Bar"), self.bar)
        lay.addRow(tr("Opening"), self.gap)
        lay.addRow("", self.info)
        self.fan.currentIndexChanged.connect(self._changed)
        self.pattern.currentIndexChanged.connect(self._changed)
        for w in (self.thickness, self.bar, self.gap):
            w.valueChanged.connect(self._changed)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)
        self._changed()

    def _changed(self, *_):
        s = fan_guard.sizes(**self.options())
        whole = 3.141592653589793 * (0.5 * s["opening"]) ** 2
        self.info.setText(tr("Screw holes {d:g} mm apart, {p:.0f} % open")
                          .format(d=s["hole_spacing"], p=100.0 * s["open_area"] / whole))

    def options(self) -> dict:
        return {"fan": int(self.fan.currentData()), "pattern": str(self.pattern.currentData()),
                "thickness": round(self.thickness.value(), 6),
                "bar": round(self.bar.value(), 6), "gap": round(self.gap.value(), 6)}


class GrommetDialog(QDialog):
    """The "Desk Grommet…" dialog: a cable pass-through for a hole in a desk top.

    The hole in the desk and the thickness of the desk top give the sleeve that goes into it; the
    flange says how far the grommet comes out past the hole and the wall how thick that sleeve is.
    The lid closes the hole off and its slot is how far in from the rim the cables reach. Under
    the fields the sleeve, the bore and the lid the grommet will have. The values come from
    Settings and are remembered.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Desk grommet"))
        lay = QFormLayout(self)

        def spin(lo, hi, value):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(0.5)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.hole = spin(grommet.HOLE_MIN, grommet.HOLE_MAX, s.grommet_hole)
        self.hole.setSingleStep(5.0)
        self.hole.setToolTip(tr("The diameter of the hole in the desk"))
        self.desk = spin(grommet.DESK_MIN, grommet.DESK_MAX, s.grommet_desk)
        self.desk.setToolTip(tr("How thick the desk top is"))
        self.flange = spin(grommet.FLANGE_MIN, grommet.FLANGE_MAX, s.grommet_flange)
        self.flange.setToolTip(tr("How far the flange comes out past the hole"))
        self.wall = spin(grommet.WALL_MIN, grommet.WALL_MAX, s.grommet_wall)
        self.wall.setToolTip(tr("The plastic of the sleeve"))
        self.slot = spin(0.0, 0.5 * grommet.HOLE_MAX, s.grommet_slot)
        self.slot.setToolTip(tr("How far in from the rim of the lid the cables reach"))
        self.lid = QCheckBox(tr("A lid with a slot for the cables"))
        self.lid.setChecked(bool(s.grommet_lid))
        self.info = QLabel()
        lay.addRow(tr("Hole"), self.hole)
        lay.addRow(tr("Desk top"), self.desk)
        lay.addRow(tr("Flange"), self.flange)
        lay.addRow(tr("Wall"), self.wall)
        lay.addRow(tr("Slot"), self.slot)
        lay.addRow("", self.lid)
        lay.addRow("", self.info)
        for w in (self.hole, self.desk, self.flange, self.wall, self.slot):
            w.valueChanged.connect(self._changed)
        self.lid.toggled.connect(self._changed)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)
        self._changed()

    def _changed(self, *_):
        s = grommet.sizes(**self.options())
        if s["lid"]:
            self.info.setText(tr("Sleeve {d:g} by {l:g} mm, bore {b:g} mm, lid {c:g} mm")
                              .format(d=s["sleeve_d"], l=s["sleeve_len"], b=s["bore_d"],
                                      c=s["lid_d"]))
        else:
            self.info.setText(tr("Sleeve {d:g} by {l:g} mm, bore {b:g} mm")
                              .format(d=s["sleeve_d"], l=s["sleeve_len"], b=s["bore_d"]))

    def options(self) -> dict:
        return {"hole": round(self.hole.value(), 6), "desk": round(self.desk.value(), 6),
                "flange": round(self.flange.value(), 6), "wall": round(self.wall.value(), 6),
                "slot": round(self.slot.value(), 6), "lid": self.lid.isChecked()}


class BracketDialog(QDialog):
    """The "Corner Bracket…" dialog: an L-shaped angle bracket with screw holes in both legs.

    The two legs and the width say how big the bracket is and the thickness how thick each leg
    is; the holes in each leg, the screw and whether its head sinks say how it is fastened, and
    the inner radius and the gussets how much stronger the bend is made. Under the fields the
    hole it drills and the number of holes each leg really gets, because a short leg takes fewer.
    The values come from Settings and are remembered.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Corner bracket"))
        lay = QFormLayout(self)

        def spin(lo, hi, value):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(0.5)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.leg_a = spin(bracket.LEG_MIN, bracket.LEG_MAX, s.bracket_leg_a)
        self.leg_a.setSingleStep(5.0)
        self.leg_a.setToolTip(tr("How long the first leg is, measured on the outside"))
        self.leg_b = spin(bracket.LEG_MIN, bracket.LEG_MAX, s.bracket_leg_b)
        self.leg_b.setSingleStep(5.0)
        self.leg_b.setToolTip(tr("How long the other leg is, measured on the outside"))
        self.width = spin(bracket.WIDTH_MIN, bracket.WIDTH_MAX, s.bracket_width)
        self.width.setSingleStep(5.0)
        self.width.setToolTip(tr("How wide the bracket is, which is how high it stands on the bed"))
        self.thickness = spin(bracket.THICK_MIN, bracket.THICK_MAX, s.bracket_thickness)
        self.thickness.setToolTip(tr("How thick each of the two legs is"))
        self.holes = QSpinBox()
        self.holes.setRange(bracket.HOLES_MIN, bracket.HOLES_MAX)
        self.holes.setValue(int(s.bracket_holes))
        self.holes.setToolTip(tr("How many screw holes there are in each leg"))
        self.screw = QComboBox()
        for size in bracket.SCREWS:
            self.screw.addItem(size, size)
        self.screw.setCurrentIndex(max(0, self.screw.findData(s.bracket_screw)))
        self.screw.setToolTip(tr("The screw that goes through the holes"))
        self.countersink = QCheckBox(tr("The head sinks into the inside of the leg"))
        self.countersink.setChecked(bool(s.bracket_countersink))
        self.gussets = QCheckBox(tr("Gussets"))
        self.gussets.setToolTip(tr("A rib in the inner corner at both ends of the width"))
        self.gussets.setChecked(bool(s.bracket_gussets))
        self.fillet = spin(0.0, bracket.FILLET_MAX * bracket.THICK_MAX, s.bracket_fillet)
        self.fillet.setToolTip(tr("The radius of the inner corner, which is what makes it strong"))
        self.info = QLabel()
        lay.addRow(tr("Leg A"), self.leg_a)
        lay.addRow(tr("Leg B"), self.leg_b)
        lay.addRow(tr("Width"), self.width)
        lay.addRow(tr("Thickness"), self.thickness)
        lay.addRow(tr("Holes"), self.holes)
        lay.addRow(tr("Screw"), self.screw)
        lay.addRow("", self.countersink)
        lay.addRow("", self.gussets)
        lay.addRow(tr("Inner radius"), self.fillet)
        lay.addRow("", self.info)
        for w in (self.leg_a, self.leg_b, self.width, self.thickness, self.fillet):
            w.valueChanged.connect(self._changed)
        self.holes.valueChanged.connect(self._changed)
        self.screw.currentIndexChanged.connect(self._changed)
        self.countersink.toggled.connect(self._changed)
        self.gussets.toggled.connect(self._changed)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)
        self._changed()

    def _changed(self, *_):
        s = bracket.sizes(**self.options())
        self.info.setText(tr("Hole {d:g} mm, {a} in leg A, {b} in leg B, gusset {g:g} mm")
                          .format(d=s["hole_d"], a=len(s["holes_a"]), b=len(s["holes_b"]),
                                  g=s["gusset"]))

    def options(self) -> dict:
        return {"leg_a": round(self.leg_a.value(), 6), "leg_b": round(self.leg_b.value(), 6),
                "width": round(self.width.value(), 6),
                "thickness": round(self.thickness.value(), 6),
                "holes": int(self.holes.value()), "screw": str(self.screw.currentData()),
                "countersink": self.countersink.isChecked(),
                "gussets": self.gussets.isChecked(),
                "fillet": round(self.fillet.value(), 6)}


class TieMountDialog(QDialog):
    """The "Zip-Tie Mount…" dialog: a cable-tie anchor that is screwed onto a surface.

    The base plate says how big the part that lies against the surface is, and the two sizes of the
    tie how big the tunnel is that it slides through; the screw and whether its head sinks say how
    the mount is fastened, and the ways whether the tie can go either way. Under the fields the
    tunnel, the bridge and the height the mount really stands, because a low one is made as tall as
    the roof over the tunnel needs. The values come from Settings and are remembered.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Zip-tie mount"))
        lay = QFormLayout(self)

        def spin(lo, hi, value):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(0.5)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.base = spin(tie_mount.BASE_MIN, tie_mount.BASE_MAX, s.tie_mount_base)
        self.base.setSingleStep(2.0)
        self.base.setToolTip(tr("How big the plate is that lies against the surface"))
        self.tie_width = spin(tie_mount.TIE_W_MIN, tie_mount.TIE_W_MAX, s.tie_mount_tie_width)
        self.tie_width.setToolTip(tr("How wide the cable tie that slides through it is"))
        self.tie_thick = spin(tie_mount.TIE_T_MIN, tie_mount.TIE_T_MAX, s.tie_mount_tie_thick)
        self.tie_thick.setToolTip(tr("How thick the cable tie that slides through it is"))
        self.height = spin(2.0, tie_mount.HEIGHT_MAX, s.tie_mount_height)
        self.height.setToolTip(tr("How high the mount stands on the bed, roof over the tunnel"))
        self.screw = QComboBox()
        for size in tie_mount.SCREWS:
            self.screw.addItem(size, size)
        self.screw.setCurrentIndex(max(0, self.screw.findData(s.tie_mount_screw)))
        self.screw.setToolTip(tr("The screw that fastens the mount to the surface"))
        self.countersink = QCheckBox(tr("The head sinks into the floor of the tunnel"))
        self.countersink.setChecked(bool(s.tie_mount_countersink))
        self.ways = QSpinBox()
        self.ways.setRange(tie_mount.WAYS_MIN, tie_mount.WAYS_MAX)
        self.ways.setValue(int(s.tie_mount_ways))
        self.ways.setToolTip(tr("One tunnel for the tie, or two that cross so it can go either way"))
        self.info = QLabel()
        lay.addRow(tr("Base plate"), self.base)
        lay.addRow(tr("Tie width"), self.tie_width)
        lay.addRow(tr("Tie thickness"), self.tie_thick)
        lay.addRow(tr("Height"), self.height)
        lay.addRow(tr("Screw"), self.screw)
        lay.addRow("", self.countersink)
        lay.addRow(tr("Ways"), self.ways)
        lay.addRow("", self.info)
        for w in (self.base, self.tie_width, self.tie_thick, self.height):
            w.valueChanged.connect(self._changed)
        self.screw.currentIndexChanged.connect(self._changed)
        self.countersink.toggled.connect(self._changed)
        self.ways.valueChanged.connect(self._changed)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)
        self._changed()

    def _changed(self, *_):
        s = tie_mount.sizes(**self.options())
        self.info.setText(tr("Tunnel {w:g} × {h:g} mm, bridge {b:g} mm, {z:g} mm high")
                          .format(w=s["slot_w"], h=s["slot_h"], b=s["bridge"], z=s["height"]))

    def options(self) -> dict:
        return {"base": round(self.base.value(), 6),
                "tie_width": round(self.tie_width.value(), 6),
                "tie_thick": round(self.tie_thick.value(), 6),
                "height": round(self.height.value(), 6),
                "screw": str(self.screw.currentData()),
                "countersink": self.countersink.isChecked(), "ways": int(self.ways.value())}


class BitHolderDialog(QDialog):
    """The "Bit Holder…" dialog: a block that stands screwdriver bits upright in rows.

    The columns and rows say how many bits there are, the depth how far they stand in the block and
    the fit how much wider a socket is than a bit; the pitch is the distance between the sockets and
    the tilt how far the rows lean towards you. Under the fields the socket as it prints and the
    block around it, because a pitch that is too small is raised to keep the wall between the
    sockets. The values come from Settings and are remembered.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Bit holder"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        def count(lo, hi, value, tip):
            sp = QSpinBox()
            sp.setRange(lo, hi)
            sp.setValue(int(value))
            sp.setToolTip(tip)
            return sp

        self.cols = count(bit_holder.COLS_MIN, bit_holder.COLS_MAX, s.bit_holder_cols,
                          tr("How many bits there are in a row"))
        self.rows = count(bit_holder.ROWS_MIN, bit_holder.ROWS_MAX, s.bit_holder_rows,
                          tr("How many rows of bits there are"))
        self.depth = spin(bit_holder.DEPTH_MIN, bit_holder.DEPTH_MAX, s.bit_holder_depth, 1.0)
        self.depth.setToolTip(tr("How far the bit stands in the block"))
        self.fit = spin(bit_holder.FIT_MIN, bit_holder.FIT_MAX, s.bit_holder_fit, 0.05)
        self.fit.setDecimals(2)
        self.fit.setToolTip(tr("How much wider the socket is than the bit, on every flat"))
        self.pitch = spin(bit_holder.PITCH_MIN, bit_holder.PITCH_MAX, s.bit_holder_pitch, 0.5)
        self.pitch.setToolTip(tr("The distance between the centres of two sockets next to each "
                                 "other"))
        self.angle = QDoubleSpinBox()
        self.angle.setRange(bit_holder.ANGLE_MIN, bit_holder.ANGLE_MAX)
        self.angle.setDecimals(1)
        self.angle.setSingleStep(5.0)
        self.angle.setSuffix(" °")
        self.angle.setValue(float(s.bit_holder_angle))
        self.angle.setToolTip(tr("How far the rows lean backwards, so the bits lean towards you"))
        self.label = QCheckBox(tr("Label ledge"))
        self.label.setChecked(bool(s.bit_holder_label))
        self.label.setToolTip(tr("A flat along the front, below the top, for a printed or written "
                                 "label"))
        self.info = QLabel()
        lay.addRow(tr("Columns"), self.cols)
        lay.addRow(tr("Rows"), self.rows)
        lay.addRow(tr("Socket depth"), self.depth)
        lay.addRow(tr("Fit"), self.fit)
        lay.addRow(tr("Pitch"), self.pitch)
        lay.addRow(tr("Back tilt"), self.angle)
        lay.addRow("", self.label)
        lay.addRow("", self.info)
        for w in (self.depth, self.fit, self.pitch, self.angle):
            w.valueChanged.connect(self._changed)
        for w in (self.cols, self.rows):
            w.valueChanged.connect(self._changed)
        self.label.toggled.connect(self._changed)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)
        self._changed()

    def _changed(self, *_):
        s = bit_holder.sizes(**self.options())
        self.info.setText(tr("{c} × {r} sockets of {f:g} mm, block {w:g} × {l:g} × {h:g} mm")
                          .format(c=s["cols"], r=s["rows"], f=s["flats"], w=s["width"],
                                  l=s["length"], h=s["height"]))

    def options(self) -> dict:
        return {"cols": int(self.cols.value()), "rows": int(self.rows.value()),
                "depth": round(self.depth.value(), 6), "fit": round(self.fit.value(), 6),
                "pitch": round(self.pitch.value(), 6), "angle": round(self.angle.value(), 6),
                "label": self.label.isChecked()}


class CardHolderDialog(QDialog):
    """The "Memory Card Holder…" dialog: a block that stands cards and USB sticks upright.

    The three counts say how many cards of every kind stand in the block, the rows how many rows of
    columns there are, the depth how far the cards go in and the fit how much wider a slot is than
    its card. Under the fields the block the holder will have, because a kind without cards is left
    out and the block is narrower for it; with not a single card there is nothing to print and OK
    waits. The values come from Settings and are remembered.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Memory card holder"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step, tip):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            sp.setToolTip(tip)
            return sp

        def count(lo, hi, value, tip):
            sp = QSpinBox()
            sp.setRange(lo, hi)
            sp.setValue(int(value))
            sp.setToolTip(tip)
            return sp

        self.sd = count(card_holder.SD_MIN, card_holder.SD_MAX, s.card_holder_sd,
                        tr("How many SD cards stand in the block"))
        self.micro = count(card_holder.MICRO_MIN, card_holder.MICRO_MAX, s.card_holder_micro,
                           tr("How many microSD cards stand in the block"))
        self.usb = count(card_holder.USB_MIN, card_holder.USB_MAX, s.card_holder_usb,
                         tr("How many USB sticks stand in the block"))
        self.rows = count(card_holder.ROWS_MIN, card_holder.ROWS_MAX, s.card_holder_rows,
                          tr("How many rows of cards there are"))
        self.depth = spin(card_holder.DEPTH_MIN, card_holder.DEPTH_MAX, s.card_holder_depth, 1.0,
                          tr("How far a card goes into the block"))
        self.fit = spin(card_holder.FIT_MIN, card_holder.FIT_MAX, s.card_holder_fit, 0.05,
                        tr("How much wider a slot is than its card, on every side"))
        self.fit.setDecimals(2)
        self.info = QLabel()
        lay.addRow(tr("SD cards"), self.sd)
        lay.addRow(tr("microSD cards"), self.micro)
        lay.addRow(tr("USB sticks"), self.usb)
        lay.addRow(tr("Rows"), self.rows)
        lay.addRow(tr("Slot depth"), self.depth)
        lay.addRow(tr("Fit"), self.fit)
        lay.addRow("", self.info)
        for w in (self.sd, self.micro, self.usb, self.rows, self.depth, self.fit):
            w.valueChanged.connect(self._changed)
        self.bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.bb.accepted.connect(self.accept)
        self.bb.rejected.connect(self.reject)
        lay.addRow(self.bb)
        self._changed()

    def _changed(self, *_):
        o = self.options()
        try:
            s = card_holder.sizes(**o)
        except ValueError as e:
            self.info.setText(str(e))
            self.bb.button(QDialogButtonBox.Ok).setEnabled(False)
            return
        self.bb.button(QDialogButtonBox.Ok).setEnabled(True)
        self.info.setText(tr("{s} SD, {m} microSD, {u} USB, block {w:g} × {l:g} × {h:g} mm")
                          .format(s=s["sd"], m=s["micro"], u=s["usb"], w=s["width"],
                                  l=s["length"], h=s["height"]))

    def options(self) -> dict:
        return {"sd": int(self.sd.value()), "micro": int(self.micro.value()),
                "usb": int(self.usb.value()), "rows": int(self.rows.value()),
                "depth": round(self.depth.value(), 6), "fit": round(self.fit.value(), 6)}


class WallHookDialog(QDialog):
    """The "Wall Hook…" dialog: a J that is screwed to a wall, for a coat, a bag or a cable.

    The reach says how far the hook stands out from the wall and the rise how high its tip comes
    above the arm; the plate is what lies against the wall and the thickness how thick plate, arm
    and tip are, which is also how strong the hook is. The holes, the screw and whether its head
    sinks say how it is fastened. Under the fields the hook it will make, because a plate that is
    too short for its holes is made taller and a thick hook is never too short to bend. The values
    come from Settings and are remembered.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Wall hook"))
        lay = QFormLayout(self)

        def spin(lo, hi, value):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(0.5)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.reach = spin(wall_hook.REACH_MIN, wall_hook.REACH_MAX, s.wall_hook_reach)
        self.reach.setSingleStep(5.0)
        self.reach.setToolTip(tr("How far out from the wall the hook reaches"))
        self.rise = spin(wall_hook.RISE_MIN, wall_hook.RISE_MAX, s.wall_hook_rise)
        self.rise.setSingleStep(5.0)
        self.rise.setToolTip(tr("How high the tip rises above the arm"))
        self.width = spin(wall_hook.WIDTH_MIN, wall_hook.WIDTH_MAX, s.wall_hook_width)
        self.width.setSingleStep(5.0)
        self.width.setToolTip(tr("How wide the hook is, which is how high it stands on the bed"))
        self.thickness = spin(wall_hook.THICK_MIN, wall_hook.THICK_MAX, s.wall_hook_thickness)
        self.thickness.setToolTip(tr("How thick the plate, the arm and the tip are"))
        self.plate = spin(0.0, wall_hook.PLATE_MAX, s.wall_hook_plate)
        self.plate.setSingleStep(5.0)
        self.plate.setToolTip(tr("How tall the plate that lies against the wall is"))
        self.holes = QSpinBox()
        self.holes.setRange(wall_hook.HOLES_MIN, wall_hook.HOLES_MAX)
        self.holes.setValue(int(s.wall_hook_holes))
        self.holes.setToolTip(tr("How many screw holes there are in the plate"))
        self.screw = QComboBox()
        for size in wall_hook.SCREWS:
            self.screw.addItem(size, size)
        self.screw.setCurrentIndex(max(0, self.screw.findData(s.wall_hook_screw)))
        self.screw.setToolTip(tr("The screw that goes through the holes"))
        self.countersink = QCheckBox(tr("The head sinks into the front of the plate"))
        self.countersink.setChecked(bool(s.wall_hook_countersink))
        self.info = QLabel()
        lay.addRow(tr("Reach"), self.reach)
        lay.addRow(tr("Rise"), self.rise)
        lay.addRow(tr("Width"), self.width)
        lay.addRow(tr("Thickness"), self.thickness)
        lay.addRow(tr("Plate"), self.plate)
        lay.addRow(tr("Holes"), self.holes)
        lay.addRow(tr("Screw"), self.screw)
        lay.addRow("", self.countersink)
        lay.addRow("", self.info)
        for w in (self.reach, self.rise, self.width, self.thickness, self.plate):
            w.valueChanged.connect(self._changed)
        self.holes.valueChanged.connect(self._changed)
        self.screw.currentIndexChanged.connect(self._changed)
        self.countersink.toggled.connect(self._changed)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)
        self._changed()

    def _changed(self, *_):
        s = wall_hook.sizes(**self.options())
        self.info.setText(tr("Hook {r:g} × {i:g} mm, hole {d:g} mm, {n} in the plate")
                          .format(r=s["reach"], i=s["rise"], d=s["hole_d"], n=len(s["holes_y"])))

    def options(self) -> dict:
        return {"reach": round(self.reach.value(), 6), "rise": round(self.rise.value(), 6),
                "width": round(self.width.value(), 6),
                "thickness": round(self.thickness.value(), 6),
                "plate": round(self.plate.value(), 6), "holes": int(self.holes.value()),
                "screw": str(self.screw.currentData()), "countersink": self.countersink.isChecked()}


class FrenchCleatDialog(QDialog):
    """The "French Cleat…" dialog: a wall rail with a 45 degree top and the pieces that hang on it.

    The kind says which piece: the rail itself, a hook, a rod for a spool or a roll, or a bin. The
    thickness is how deep the rail is, which is also how deep the cleat of a holder is, and the
    height how tall the rail is and how tall the back plate of a holder is. A rail takes its length,
    the spacing of its screw holes and the screw; a holder takes its width and its reach, the rod
    its diameter and the bin its height. What a kind does not use is greyed out. Under the fields
    stands the size of the piece that is made. The values come from Settings and are remembered.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("French cleat"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, tip):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(5.0)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            sp.setToolTip(tip)
            return sp

        self.kind = QComboBox()
        for kind, label in (("rail", tr("Wall rail")), ("hook", tr("Hook")),
                            ("rod", tr("Rod for spools and rolls")), ("bin", tr("Bin"))):
            self.kind.addItem(label, kind)
        self.kind.setCurrentIndex(max(0, self.kind.findData(s.french_cleat_kind)))
        self.thickness = QComboBox()
        for t in (french_cleat.THICKNESS_MIN, french_cleat.THICKNESS_MAX):
            self.thickness.addItem(f"{t:g} mm", f"{t:g}")
        self.thickness.setCurrentIndex(
            max(0, self.thickness.findData(f"{float(s.french_cleat_thickness):g}")))
        self.thickness.setToolTip(tr("18 mm matches plywood ripped at 45 degrees"))
        self.height = spin(french_cleat.HEIGHT_MIN, french_cleat.HEIGHT_MAX, s.french_cleat_height,
                           tr("How tall the rail is, and how tall the back plate of a holder is"))
        self.length = spin(french_cleat.LENGTH_MIN, french_cleat.LENGTH_MAX, s.french_cleat_length,
                           tr("How long one piece of rail is; a longer wall takes several end to "
                              "end"))
        self.spacing = spin(french_cleat.SPACING_MIN, french_cleat.SPACING_MAX,
                            s.french_cleat_spacing,
                            tr("How far apart the screw holes in the rail are"))
        self.screw = QComboBox()
        for size in french_cleat.SCREWS:
            self.screw.addItem(f"{size} mm", size)
        self.screw.setCurrentIndex(max(0, self.screw.findData(s.french_cleat_screw)))
        self.screw.setToolTip(tr("The wood screw that goes through the rail"))
        self.width = spin(french_cleat.WIDTH_MIN, french_cleat.WIDTH_MAX, s.french_cleat_width,
                          tr("How wide the back plate of the holder is"))
        self.reach = spin(french_cleat.REACH_MIN, french_cleat.REACH_MAX, s.french_cleat_reach,
                          tr("How far the hook, the rod or the bin comes out of the plate"))
        self.rod_d = spin(french_cleat.ROD_D_MIN, french_cleat.ROD_D_MAX, s.french_cleat_rod_d,
                          tr("The diameter of the rod, for a spool or a roll of tape"))
        self.bin_h = spin(french_cleat.BIN_H_MIN, french_cleat.BIN_H_MAX, s.french_cleat_bin_h,
                          tr("How tall the inside of the bin is, which is never more than the plate"))
        self.info = QLabel()
        lay.addRow(tr("Part"), self.kind)
        lay.addRow(tr("Rail thickness"), self.thickness)
        lay.addRow(tr("Height"), self.height)
        lay.addRow(tr("Length"), self.length)
        lay.addRow(tr("Spacing"), self.spacing)
        lay.addRow(tr("Screw"), self.screw)
        lay.addRow(tr("Width"), self.width)
        lay.addRow(tr("Reach"), self.reach)
        lay.addRow(tr("Rod diameter"), self.rod_d)
        lay.addRow(tr("Bin height"), self.bin_h)
        lay.addRow("", self.info)
        for w in (self.height, self.length, self.spacing, self.width, self.reach, self.rod_d,
                  self.bin_h):
            w.valueChanged.connect(self._changed)
        self.screw.currentIndexChanged.connect(self._changed)
        self.thickness.currentIndexChanged.connect(self._changed)
        self.kind.currentIndexChanged.connect(self._kind_changed)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.bb = bb
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)
        self._kind_changed()

    def _kind_changed(self, *_):
        kind = str(self.kind.currentData())
        for w in (self.length, self.spacing, self.screw):
            w.setEnabled(kind == "rail")
        for w in (self.width, self.reach):
            w.setEnabled(kind != "rail")
        self.rod_d.setEnabled(kind == "rod")
        self.bin_h.setEnabled(kind == "bin")
        self._changed()

    def _changed(self, *_):
        try:
            s = french_cleat.sizes(**self.options())
        except ValueError as e:
            self.info.setText(str(e))
            self.bb.button(QDialogButtonBox.Ok).setEnabled(False)
            return
        self.bb.button(QDialogButtonBox.Ok).setEnabled(True)
        x, y, z = s["size"]
        self.info.setText(tr("Piece {x:g} × {y:g} × {z:g} mm").format(x=x, y=y, z=z))

    def options(self) -> dict:
        return {"kind": str(self.kind.currentData()),
                "thickness": float(self.thickness.currentData()),
                "height": round(self.height.value(), 6),
                "length": round(self.length.value(), 6),
                "spacing": round(self.spacing.value(), 6),
                "screw": str(self.screw.currentData()),
                "width": round(self.width.value(), 6),
                "reach": round(self.reach.value(), 6),
                "rod_d": round(self.rod_d.value(), 6),
                "bin_h": round(self.bin_h.value(), 6)}


class PhoneStandDialog(QDialog):
    """The "Phone Stand…" dialog: a stand a phone or a tablet leans in.

    The width is how wide the stand is, which is also how high it stands on the bed because it
    prints on its side; the angle is how far the back support leans back from the bed and the back
    height how far it rises up that lean. The device thickness is the phone or tablet with its case
    in it, and the lip how far the front lip comes up above the ledge it stands on. Under the
    fields the base the stand is computed with, because a device that leans further over its foot
    needs a longer one. The values come from Settings and are remembered.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Phone stand"))
        lay = QFormLayout(self)

        def spin(lo, hi, value):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(5.0)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.width = spin(phone_stand.WIDTH_MIN, phone_stand.WIDTH_MAX, s.phone_stand_width)
        self.width.setToolTip(tr("How wide the stand is, which is how high it stands on the bed"))
        self.angle = QDoubleSpinBox()
        self.angle.setRange(phone_stand.ANGLE_MIN, phone_stand.ANGLE_MAX)
        self.angle.setDecimals(1)
        self.angle.setSingleStep(5.0)
        self.angle.setSuffix(" °")
        self.angle.setValue(float(s.phone_stand_angle))
        self.angle.setToolTip(tr("How far the back support leans back from the bed"))
        self.back = spin(phone_stand.BACK_MIN, phone_stand.BACK_MAX, s.phone_stand_back)
        self.back.setToolTip(tr("How far the support rises up the lean"))
        self.device = spin(phone_stand.DEVICE_MIN, phone_stand.DEVICE_MAX, s.phone_stand_device)
        self.device.setSingleStep(0.5)
        self.device.setToolTip(tr("How thick the phone or tablet is, its case included"))
        self.lip = spin(phone_stand.LIP_MIN, phone_stand.LIP_MAX, s.phone_stand_lip)
        self.lip.setSingleStep(1.0)
        self.lip.setToolTip(tr("How far the lip comes up above the ledge the device stands on"))
        self.cable = QCheckBox(tr("Cable slot"))
        self.cable.setChecked(bool(s.phone_stand_cable))
        self.cable.setToolTip(tr("A gap in the middle of the width for a charging cable, through "
                                 "the ledge and the base under it"))
        self.info = QLabel()
        lay.addRow(tr("Width"), self.width)
        lay.addRow(tr("Angle"), self.angle)
        lay.addRow(tr("Back height"), self.back)
        lay.addRow(tr("Device thickness"), self.device)
        lay.addRow(tr("Lip height"), self.lip)
        lay.addRow("", self.cable)
        lay.addRow("", self.info)
        for w in (self.width, self.angle, self.back, self.device, self.lip):
            w.valueChanged.connect(self._changed)
        self.cable.toggled.connect(self._changed)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)
        self._changed()

    def _changed(self, *_):
        s = phone_stand.sizes(**self.options())
        self.info.setText(tr("Base {d:.1f} mm long, stand {h:.1f} mm high")
                          .format(d=s["depth"], h=s["height"]))

    def options(self) -> dict:
        return {"width": round(self.width.value(), 6), "angle": round(self.angle.value(), 6),
                "back": round(self.back.value(), 6), "device": round(self.device.value(), 6),
                "lip": round(self.lip.value(), 6), "cable": self.cable.isChecked()}


class SpoolAdapterDialog(QDialog):
    """The "Spool Adapter…" dialog: a hub that fills the hole of a filament spool.

    The hub is the hole in the middle of the spool, the depth how far the adapter goes into it and
    the lip how far the flange reaches past the hub to keep the adapter from sliding in. The rod is
    what turns in the middle; a 608 bearing makes a pocket for the bearing of a spool holder
    instead and greys out the rod. The spokes hold the two rings of the hub together where there is
    plastic to save. Under the fields the hub and the bore the adapter is made with, because a bore
    that is too fat for the hole makes the hub larger. The values come from Settings and are
    remembered.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Spool adapter"))
        lay = QFormLayout(self)

        def spin(lo, hi, value):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(1.0)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.hub = spin(spool_adapter.HUB_MIN, spool_adapter.HUB_MAX, s.spool_adapter_hub)
        self.hub.setSingleStep(5.0)
        self.hub.setToolTip(tr("The hole in the middle of the spool that the adapter fills"))
        self.depth = spin(spool_adapter.DEPTH_MIN, spool_adapter.DEPTH_MAX, s.spool_adapter_depth)
        self.depth.setSingleStep(5.0)
        self.depth.setToolTip(tr("How far the hub goes into the spool"))
        self.lip = spin(spool_adapter.LIP_MIN, spool_adapter.LIP_MAX, s.spool_adapter_lip)
        self.lip.setToolTip(tr("How far the flange reaches past the hub all round"))
        self.rod = spin(spool_adapter.ROD_MIN, spool_adapter.ROD_MAX, s.spool_adapter_rod)
        self.rod.setSingleStep(0.5)
        self.rod.setToolTip(tr("The rod that turns in the middle of the adapter"))
        self.bearing = QCheckBox(tr("608 bearing"))
        self.bearing.setChecked(bool(s.spool_adapter_bearing))
        self.bearing.setToolTip(tr("A pocket for a 608 bearing instead of a hole for a rod, with "
                                   "the axle through under it"))
        self.spokes = QSpinBox()
        self.spokes.setRange(0, spool_adapter.SPOKES_MAX)
        self.spokes.setValue(int(s.spool_adapter_spokes))
        self.spokes.setToolTip(tr("How many spokes hold the hub together; 0 makes the hub solid"))
        self.info = QLabel()
        lay.addRow(tr("Hub (spool hole)"), self.hub)
        lay.addRow(tr("Depth"), self.depth)
        lay.addRow(tr("Lip"), self.lip)
        lay.addRow(tr("Rod"), self.rod)
        lay.addRow("", self.bearing)
        lay.addRow(tr("Spokes"), self.spokes)
        lay.addRow("", self.info)
        for w in (self.hub, self.depth, self.lip, self.rod, self.spokes):
            w.valueChanged.connect(self._changed)
        self.bearing.toggled.connect(self._changed)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)
        self._changed()

    def _changed(self, *_):
        self.rod.setEnabled(not self.bearing.isChecked())
        s = spool_adapter.sizes(**self.options())
        self.info.setText(tr("Hub {h:.1f} mm, bore {b:.1f} mm, {n} spokes")
                          .format(h=s["hub"], b=max(s["bore"], s["pocket"]), n=s["spokes"]))

    def options(self) -> dict:
        return {"hub": round(self.hub.value(), 6), "depth": round(self.depth.value(), 6),
                "lip": round(self.lip.value(), 6), "rod": round(self.rod.value(), 6),
                "bearing": self.bearing.isChecked(), "spokes": int(self.spokes.value())}


class DrawerOrganizerDialog(QDialog):
    """The "Drawer Organizer…" dialog: a tray that drops into a drawer and divides it.

    The length and the width are the inside of the drawer and the clearance how much smaller the
    tray is made on every side so it drops in; the height is how high it stands. The columns and
    rows say into how many equal compartments it is divided, the wall and the floor how thick its
    plastic is and the radius how round the inside corners are. The finger notches cut the top of
    every inner wall so you get a finger down beside an item. Under the fields the size of one
    compartment, because that is what you measure the things you sort against. The values come from
    Settings and are remembered.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Drawer organizer"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=1.0):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.length = spin(drawer_organizer.LENGTH_MIN, drawer_organizer.LENGTH_MAX,
                           s.drawer_organizer_length, 5.0)
        self.length.setToolTip(tr("The inside length of the drawer the tray drops into"))
        self.width = spin(drawer_organizer.WIDTH_MIN, drawer_organizer.WIDTH_MAX,
                          s.drawer_organizer_width, 5.0)
        self.width.setToolTip(tr("The inside width of the drawer the tray drops into"))
        self.height = spin(drawer_organizer.HEIGHT_MIN, drawer_organizer.HEIGHT_MAX,
                           s.drawer_organizer_height, 5.0)
        self.height.setToolTip(tr("How high the tray stands in the drawer"))
        self.clearance = spin(drawer_organizer.CLEAR_MIN, drawer_organizer.CLEAR_MAX,
                              s.drawer_organizer_clearance, 0.1)
        self.clearance.setToolTip(tr("How much smaller the tray is made on every side, so it drops in"))
        self.cols = QSpinBox()
        self.cols.setRange(drawer_organizer.COLS_MIN, drawer_organizer.COLS_MAX)
        self.cols.setValue(int(s.drawer_organizer_cols))
        self.cols.setToolTip(tr("How many compartments along the length of the drawer"))
        self.rows = QSpinBox()
        self.rows.setRange(drawer_organizer.ROWS_MIN, drawer_organizer.ROWS_MAX)
        self.rows.setValue(int(s.drawer_organizer_rows))
        self.rows.setToolTip(tr("How many compartments along the width of the drawer"))
        self.wall = spin(drawer_organizer.WALL_MIN, drawer_organizer.WALL_MAX,
                         s.drawer_organizer_wall, 0.2)
        self.wall.setToolTip(tr("How thick the walls and the dividers are"))
        self.floor = spin(drawer_organizer.FLOOR_MIN, drawer_organizer.FLOOR_MAX,
                          s.drawer_organizer_floor, 0.2)
        self.floor.setToolTip(tr("How thick the floor the tray stands on is"))
        self.radius = spin(drawer_organizer.RADIUS_MIN, drawer_organizer.RADIUS_MAX,
                           s.drawer_organizer_radius, 0.5)
        self.radius.setToolTip(tr("How round the inside corners of the compartments are"))
        self.finger = QCheckBox(tr("Finger notches"))
        self.finger.setChecked(bool(s.drawer_organizer_finger))
        self.finger.setToolTip(tr("A half-round notch in the top of every inner wall, so you can "
                                  "lift an item out from between two dividers"))
        self.info = QLabel()
        lay.addRow(tr("Length (drawer inside)"), self.length)
        lay.addRow(tr("Width (drawer inside)"), self.width)
        lay.addRow(tr("Height"), self.height)
        lay.addRow(tr("Clearance"), self.clearance)
        lay.addRow(tr("Columns"), self.cols)
        lay.addRow(tr("Rows"), self.rows)
        lay.addRow(tr("Wall"), self.wall)
        lay.addRow(tr("Floor"), self.floor)
        lay.addRow(tr("Radius"), self.radius)
        lay.addRow("", self.finger)
        lay.addRow("", self.info)
        for w in (self.length, self.width, self.height, self.clearance, self.cols, self.rows,
                  self.wall, self.floor, self.radius):
            w.valueChanged.connect(self._changed)
        self.finger.toggled.connect(self._changed)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)
        self._changed()

    def _changed(self, *_):
        s = drawer_organizer.sizes(**self.options())
        self.info.setText(tr("Compartment {l:.1f} × {w:.1f} mm")
                          .format(l=s["compartment_length"], w=s["compartment_width"]))

    def options(self) -> dict:
        return {"length": round(self.length.value(), 6), "width": round(self.width.value(), 6),
                "height": round(self.height.value(), 6),
                "clearance": round(self.clearance.value(), 6), "cols": int(self.cols.value()),
                "rows": int(self.rows.value()), "wall": round(self.wall.value(), 6),
                "floor": round(self.floor.value(), 6), "radius": round(self.radius.value(), 6),
                "finger": self.finger.isChecked()}


class PlantPotDialog(QDialog):
    """The "Plant Pot…" dialog: a flower pot that drains and the saucer that catches the water.

    The diameter is how wide the pot is at its top and the height how high it stands; the taper is
    how wide the bottom is as a percentage of the top, the wall how thick the plastic is and the
    drain holes how many the water runs out through. The shape is round or a hexagon, which is
    measured across its flats. Under the fields the bottom the pot stands on and what it holds,
    because that is what a plant is bought against. The values come from Settings and are
    remembered.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Plant Pot"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=1.0, suffix=" mm"):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(step)
            sp.setSuffix(suffix)
            sp.setValue(float(value))
            return sp

        self.shape = QComboBox()
        for label, key in ((tr("Round"), "round"), (tr("Hexagonal"), "hexagon")):
            self.shape.addItem(label, key)
        self.shape.setCurrentIndex(max(0, self.shape.findData(s.plant_pot_shape)))
        self.shape.setToolTip(tr("A hexagon is measured across its flats and does not roll off "
                                 "the table while you press the soil in"))
        self.diameter = spin(plant_pot.D_MIN, plant_pot.D_MAX, s.plant_pot_diameter, 5.0)
        self.diameter.setToolTip(tr("How wide the pot is across at its top"))
        self.height = spin(plant_pot.HEIGHT_MIN, plant_pot.HEIGHT_MAX, s.plant_pot_height, 5.0)
        self.height.setToolTip(tr("How high the pot stands"))
        self.taper = spin(plant_pot.TAPER_MIN, plant_pot.TAPER_MAX, s.plant_pot_taper, 1.0, " %")
        self.taper.setToolTip(tr("How wide the bottom is as a percentage of the top; the smaller "
                                 "the bottom, the better the pot prints without support"))
        self.wall = spin(plant_pot.WALL_MIN, plant_pot.WALL_MAX, s.plant_pot_wall, 0.2)
        self.wall.setToolTip(tr("How thick the plastic of the pot is"))
        self.holes = QSpinBox()
        self.holes.setRange(plant_pot.HOLES_MIN, plant_pot.HOLES_MAX)
        self.holes.setValue(int(s.plant_pot_holes))
        self.holes.setToolTip(tr("How many holes the water runs out through; one stands in the "
                                 "middle of the floor and the rest in a circle round it"))
        self.saucer = QCheckBox(tr("Saucer"))
        self.saucer.setChecked(bool(s.plant_pot_saucer))
        self.saucer.setToolTip(tr("Print the saucer that catches the water beside the pot, so the "
                                  "two stand side by side on the bed"))
        self.info = QLabel()
        lay.addRow(tr("Shape"), self.shape)
        lay.addRow(tr("Top diameter"), self.diameter)
        lay.addRow(tr("Height"), self.height)
        lay.addRow(tr("Bottom taper"), self.taper)
        lay.addRow(tr("Wall"), self.wall)
        lay.addRow(tr("Drain holes"), self.holes)
        lay.addRow("", self.saucer)
        lay.addRow("", self.info)
        for w in (self.diameter, self.height, self.taper, self.wall):
            w.valueChanged.connect(self._changed)
        self.holes.valueChanged.connect(self._changed)
        self.shape.currentIndexChanged.connect(self._changed)
        self.saucer.toggled.connect(self._changed)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)
        self._changed()

    def _changed(self, *_):
        s = plant_pot.sizes(**self.options())
        self.info.setText(tr("Bottom {d:.1f} mm · holds {v:.2f} l")
                          .format(d=s["bottom"], v=s["capacity"]))

    def options(self) -> dict:
        return {"diameter": round(self.diameter.value(), 6),
                "height": round(self.height.value(), 6), "taper": round(self.taper.value(), 6),
                "wall": round(self.wall.value(), 6), "holes": int(self.holes.value()),
                "shape": self.shape.currentData(), "saucer": self.saucer.isChecked()}


class LampShadeDialog(QDialog):
    """The "Lamp Shade…" dialog: a shade that prints in vase mode and the ring for the bulb holder.

    The height is how high the shade stands and the diameter how wide it is at its widest; the shape
    is a preset or the profile that your own points draw, and the wall how thick the plastic of the
    holder ring is. The pattern is what stands out of the wall - ribs, a twist that turns them,
    facets or waves - and the depth how deep it cuts; the socket is the bulb holder the hole of the
    ring is cut for. Under the fields the two openings, how much wall there is and what the bulb
    means for the shade, because that is what a lamp shade is bought against. The values come from
    Settings and are remembered.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.bed = tuple(win.plate_bed())
        self.setWindowTitle(tr("Lamp Shade"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=1.0, suffix=" mm"):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(step)
            sp.setSuffix(suffix)
            sp.setValue(float(value))
            return sp

        self.preset = QComboBox()
        for label, key in ((tr("Drum"), "drum"), (tr("Cone"), "cone"), (tr("Bell"), "bell"),
                           (tr("Globe"), "globe"), (tr("Hourglass"), "hourglass"),
                           (tr("Own points"), "custom")):
            self.preset.addItem(label, key)
        self.preset.setCurrentIndex(max(0, self.preset.findData(s.lamp_shade_preset)))
        self.preset.setToolTip(tr("How the wall runs from the bottom of the shade to its top; the "
                                  "shade stands on its widest end, be that the bottom or the top"))
        self.height = spin(lamp_shade.HEIGHT_MIN, lamp_shade.HEIGHT_MAX, s.lamp_shade_height, 5.0)
        self.height.setToolTip(tr("How high the shade stands; a shade never stands higher than the "
                                  "bed is tall"))
        self.diameter = spin(lamp_shade.D_MIN, lamp_shade.D_MAX, s.lamp_shade_diameter, 5.0)
        self.diameter.setToolTip(tr("How wide the shade is at its widest; a pattern only ever cuts "
                                    "the wall inwards, so the shade never grows past this"))
        self.wall = spin(lamp_shade.WALL_MIN, lamp_shade.WALL_MAX, s.lamp_shade_wall, 0.2)
        self.wall.setToolTip(tr("How thick the plastic of the holder ring is; the shade itself "
                                "prints as the one wall of a vase"))
        self.points = QLineEdit(s.lamp_shade_points)
        self.points.setPlaceholderText("0:160,70:120")
        self.points.setToolTip(tr("The profile of the wall as pairs of height and diameter in "
                                  "millimetres, for the shape Own points; a pair that is not two "
                                  "numbers is skipped"))
        self.pattern = QComboBox()
        for label, key in ((tr("Plain"), "none"), (tr("Ribs"), "ribs"), (tr("Twist"), "twist"),
                           (tr("Facets"), "facets"), (tr("Waves"), "waves")):
            self.pattern.addItem(label, key)
        self.pattern.setCurrentIndex(max(0, self.pattern.findData(s.lamp_shade_pattern)))
        self.pattern.setToolTip(tr("What stands out of the wall; every pattern keeps the wall one "
                                   "closed line per layer, so the shade still prints in vase mode"))
        self.ribs = QSpinBox()
        self.ribs.setRange(lamp_shade.RIBS_MIN, lamp_shade.RIBS_MAX)
        self.ribs.setValue(int(s.lamp_shade_ribs))
        self.ribs.setToolTip(tr("How many ribs stand round the wall"))
        self.rib_profile = QComboBox()
        for label, key in ((tr("Rounded"), "sine"), (tr("Straight"), "triangle")):
            self.rib_profile.addItem(label, key)
        self.rib_profile.setCurrentIndex(max(0, self.rib_profile.findData(
            s.lamp_shade_rib_profile)))
        self.rib_profile.setToolTip(tr("How the side of a rib stands: rounded like a wave, or "
                                       "straight like a triangle"))
        self.facets = QSpinBox()
        self.facets.setRange(lamp_shade.FACETS_MIN, lamp_shade.FACETS_MAX)
        self.facets.setValue(int(s.lamp_shade_facets))
        self.facets.setToolTip(tr("How many flat faces the wall of a facetted shade has"))
        self.depth = spin(lamp_shade.DEPTH_MIN, lamp_shade.DEPTH_MAX, s.lamp_shade_depth, 0.5)
        self.depth.setToolTip(tr("How deep the ribs, the facets or the waves cut into the wall; the "
                                 "deeper they cut, the less wall is left to the holder ring"))
        self.twist = spin(lamp_shade.TWIST_MIN, lamp_shade.TWIST_MAX, s.lamp_shade_twist, 15.0,
                          " °")
        self.twist.setToolTip(tr("How far the ribs turn between the bottom of the shade and its "
                                 "top; a negative number turns them the other way"))
        self.socket = QComboBox()
        for label, key, _barrel in lamp_shade.SOCKETS:
            self.socket.addItem(tr(label), key)
        self.socket.setCurrentIndex(max(0, self.socket.findData(s.lamp_shade_socket)))
        self.socket.setToolTip(tr("The bulb holder the hole of the ring is cut for; the ring hangs "
                                  "in the narrow end of the shade"))
        self.hole = spin(lamp_shade.HOLE_MIN, lamp_shade.HOLE_MAX, s.lamp_shade_hole, 0.5)
        self.hole.setToolTip(tr("How wide the threaded barrel of your own holder is; the hole of the "
                                "ring is cut that wide"))
        self.spokes = QSpinBox()
        self.spokes.setRange(lamp_shade.SPOKES_MIN, lamp_shade.SPOKES_MAX)
        self.spokes.setValue(int(s.lamp_shade_spokes))
        self.spokes.setToolTip(tr("How many arms run from the hub to the rim of the ring; three "
                                  "hold as well as four and print faster"))
        self.clearance = spin(lamp_shade.CLEAR_MIN, lamp_shade.CLEAR_MAX, s.lamp_shade_clearance,
                              0.1)
        self.clearance.setToolTip(tr("How much room is left between the rim of the ring and the "
                                     "inside of the shade"))
        self.lip = spin(lamp_shade.LIP_MIN, lamp_shade.LIP_MAX, s.lamp_shade_lip, 0.5)
        self.lip.setToolTip(tr("How far the lip reaches out under the edge of the shade, so that "
                               "the ring wedges there instead of sliding through"))
        self.info = QLabel()
        self.info.setWordWrap(True)
        # the line under the fields runs to three or four lines with a warning in it: a dialog of
        # the width of its spin boxes cut it off after the first one
        self.setMinimumWidth(420)
        self.info.setMinimumHeight(5 * self.info.fontMetrics().lineSpacing())
        lay.addRow(tr("Shape"), self.preset)
        lay.addRow(tr("Height"), self.height)
        lay.addRow(tr("Diameter"), self.diameter)
        lay.addRow(tr("Wall"), self.wall)
        lay.addRow(tr("Points"), self.points)
        lay.addRow(tr("Pattern"), self.pattern)
        lay.addRow(tr("Ribs"), self.ribs)
        lay.addRow(tr("Rib profile"), self.rib_profile)
        lay.addRow(tr("Facets"), self.facets)
        lay.addRow(tr("Depth"), self.depth)
        lay.addRow(tr("Twist"), self.twist)
        lay.addRow(tr("Socket"), self.socket)
        lay.addRow(tr("Hole"), self.hole)
        lay.addRow(tr("Spokes"), self.spokes)
        lay.addRow(tr("Clearance"), self.clearance)
        lay.addRow(tr("Lip"), self.lip)
        lay.addRow("", self.info)
        for w in (self.height, self.diameter, self.wall, self.depth, self.twist, self.hole,
                  self.clearance, self.lip):
            w.valueChanged.connect(self._changed)
        for w in (self.ribs, self.facets, self.spokes):
            w.valueChanged.connect(self._changed)
        for w in (self.pattern, self.socket):
            w.currentIndexChanged.connect(self._modes)
            w.currentIndexChanged.connect(self._changed)
        self.preset.currentIndexChanged.connect(self._modes)
        self.preset.currentIndexChanged.connect(self._changed)
        self.points.textChanged.connect(self._changed)
        self.bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.bb.accepted.connect(self.accept)
        self.bb.rejected.connect(self.reject)
        lay.addRow(self.bb)
        self._modes()
        self._changed()

    def _modes(self, *_):
        """Only the fields that the chosen shape and pattern have anything to say about are open."""
        patt = self.pattern.currentData()
        ribbed = patt in ("ribs", "twist", "waves")
        self.points.setEnabled(self.preset.currentData() == "custom")
        self.ribs.setEnabled(ribbed)
        self.rib_profile.setEnabled(ribbed)
        self.facets.setEnabled(patt == "facets")
        self.depth.setEnabled(patt != "none")
        self.twist.setEnabled(patt in ("twist", "waves"))
        self.hole.setEnabled(self.socket.currentData() == "custom")

    def _changed(self, *_):
        try:
            n = lamp_shade.summary(bed=self.bed, **self.options())
        except ValueError as exc:
            self.info.setStyleSheet(f"color: {theme.color('warn')};")
            self.info.setText("<i>" + str(exc) + "</i>")
            self.bb.button(QDialogButtonBox.Ok).setEnabled(False)
            return
        self.bb.button(QDialogButtonBox.Ok).setEnabled(True)
        text = tr("{bottom:.1f} mm at the bottom and {top:.1f} mm at the top, {grams:.0f} g of "
                  "filament").format(bottom=n["bottom"], top=n["top"], grams=n["grams"])
        warn = n["warnings"][:-1]          # the warning about the bulb is said whatever you do
        self.info.setStyleSheet(f"color: {theme.color('warn')};" if warn else "")
        slicing = tr("Slice it in vase mode with a vase bottom of 0 layers (File > Slice… > "
                     "Extras): a shade is open at both ends.")
        self.info.setText("<i>" + " ".join([text + "."] + warn + [slicing]) + "</i>")

    def options(self) -> dict:
        return {"height": round(self.height.value(), 6),
                "diameter": round(self.diameter.value(), 6),
                "wall": round(self.wall.value(), 6),
                "preset": self.preset.currentData(),
                "points": lamp_shade.parse_points(self.points.text()),
                "pattern": self.pattern.currentData(),
                "ribs": int(self.ribs.value()),
                "rib_profile": self.rib_profile.currentData(),
                "facets": int(self.facets.value()),
                "depth": round(self.depth.value(), 6),
                "twist": round(self.twist.value(), 6),
                "socket": self.socket.currentData(),
                "hole": round(self.hole.value(), 6),
                "spokes": int(self.spokes.value()),
                "clearance": round(self.clearance.value(), 6),
                "lip": round(self.lip.value(), 6)}


class CableWinderDialog(QDialog):
    """The "Cable Winder…" dialog: an H-shaped plate to wind a cable round.

    The length is how long the plate is and the width how wide; the thickness is the plastic. The
    slot is how wide a slot is cut from each short end and the depth how deep, so the cable winds
    round the middle part between the two slots. The cable clamp is the keyhole that pinches the end
    of the cable and the label is engraved on the middle part. Under the fields the length of that
    middle part, because that is how much cable it holds. The values come from Settings and are
    remembered.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Cable Winder"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=1.0, suffix=" mm"):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(step)
            sp.setSuffix(suffix)
            sp.setValue(float(value))
            return sp

        self.length = spin(cable_winder.LENGTH_MIN, cable_winder.LENGTH_MAX, s.cable_winder_length,
                           5.0)
        self.length.setToolTip(tr("How long the plate is, from one end to the other"))
        self.width = spin(cable_winder.WIDTH_MIN, cable_winder.WIDTH_MAX, s.cable_winder_width, 5.0)
        self.width.setToolTip(tr("How wide the plate is; its ends are the flanges that keep the "
                                 "wound cable from sliding off"))
        self.thickness = spin(cable_winder.THICKNESS_MIN, cable_winder.THICKNESS_MAX,
                              s.cable_winder_thickness, 0.5)
        self.thickness.setToolTip(tr("How thick the plate is; it prints lying flat"))
        self.slot = spin(cable_winder.SLOT_MIN, cable_winder.SLOT_MAX, s.cable_winder_slot, 1.0)
        self.slot.setToolTip(tr("How wide a slot is cut from each end; the cable winds between the "
                                "two ends round the middle part"))
        self.depth = spin(cable_winder.DEPTH_MIN, cable_winder.DEPTH_MAX, s.cable_winder_depth, 1.0)
        self.depth.setToolTip(tr("How deep a slot is cut from each end; the deeper it is, the "
                                 "shorter the middle part the cable winds on"))
        self.keyhole = QCheckBox(tr("Cable clamp"))
        self.keyhole.setChecked(bool(s.cable_winder_keyhole))
        self.keyhole.setToolTip(tr("A small keyhole in one slot to pinch the end of the cable while "
                                   "you wind"))
        self.label = QLineEdit(s.cable_winder_label)
        self.label.setPlaceholderText(tr("No label"))
        self.label.setToolTip(tr("Text engraved in the top face of the middle part; leave it empty "
                                  "for no engraving"))
        self.info = QLabel()
        lay.addRow(tr("Length"), self.length)
        lay.addRow(tr("Width"), self.width)
        lay.addRow(tr("Thickness"), self.thickness)
        lay.addRow(tr("Slot width"), self.slot)
        lay.addRow(tr("Slot depth"), self.depth)
        lay.addRow("", self.keyhole)
        lay.addRow(tr("Label"), self.label)
        lay.addRow("", self.info)
        for w in (self.length, self.width, self.thickness, self.slot, self.depth):
            w.valueChanged.connect(self._changed)
        self.keyhole.toggled.connect(self._changed)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)
        self._changed()

    def _changed(self, *_):
        s = cable_winder.sizes(**self.options())
        self.info.setText(tr("Middle part {m:.1f} mm").format(m=s["middle"]))

    def options(self) -> dict:
        return {"length": round(self.length.value(), 6),
                "width": round(self.width.value(), 6),
                "thickness": round(self.thickness.value(), 6),
                "slot": round(self.slot.value(), 6), "depth": round(self.depth.value(), 6),
                "keyhole": self.keyhole.isChecked(), "label": self.label.text()}


class LithophaneDialog(QDialog):
    """The "Lithophane…" dialog: a plate whose thickness is the brightness of a photo.

    The picture comes off the disk and is shown small, because no number says whether it is the
    right photo. The width is how wide the picture is printed and the height follows the photo
    itself; the two thicknesses are the plastic where the picture is white and where it is black,
    the border is the flat frame the plate stands on and the detail is how big one cell of the grid
    is. Under the fields the whole plate stands in figures, because that is what the bed has to
    agree to. OK waits until there is a picture that can be read. The values come from Settings and
    are remembered, the picture with them.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Lithophane"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=1.0):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.image = QLineEdit(s.lithophane_image)
        self.image.setPlaceholderText(tr("No picture"))
        self.image.setToolTip(tr("The photo the plate is made of: a png, jpg, bmp, gif or webp"))
        self.browse = QPushButton(tr("Browse…"))
        self.browse.setToolTip(tr("Look for the photo on your computer"))
        self.browse.clicked.connect(self._browse)
        row = QHBoxLayout()
        row.addWidget(self.image)
        row.addWidget(self.browse)
        self.width = spin(lithophane.WIDTH_MIN, lithophane.WIDTH_MAX, s.lithophane_width, 5.0)
        self.width.setToolTip(tr("How wide the picture is printed; how high it is follows the "
                                 "photo itself"))
        self.thin = spin(lithophane.THIN_MIN, lithophane.THIN_MAX, s.lithophane_thin, 0.1)
        self.thin.setToolTip(tr("How thick the plastic is where the picture is white; the light "
                                "places let the most light through"))
        self.thick = spin(lithophane.THICK_MIN, lithophane.THICK_MAX, s.lithophane_thick, 0.5)
        self.thick.setToolTip(tr("How thick the plastic is where the picture is black; the darker "
                                 "a place is, the further it comes out"))
        self.border = spin(lithophane.BORDER_MIN, lithophane.BORDER_MAX, s.lithophane_border, 1.0)
        self.border.setToolTip(tr("How wide the flat frame of thick plastic round the picture is; "
                                  "it is what the plate stands on and what keeps it from breaking"))
        self.detail = QComboBox()
        for name, value in ((tr("Very fine"), 0.1), (tr("Fine"), 0.2), (tr("Normal"), 0.4),
                            (tr("Coarse"), 0.8)):
            self.detail.addItem(f"{name} {value:g} mm", value)
        self.detail.setCurrentIndex(self._nearest(s.lithophane_pixel))
        self.detail.setToolTip(tr("How big one cell of the grid is: fine keeps every detail of the "
                                  "photo, coarse makes a plate of big pixels and prints faster"))
        self.invert = QCheckBox(tr("Invert"))
        self.invert.setChecked(bool(s.lithophane_invert))
        self.invert.setToolTip(tr("Make the dark places thin and the light places thick, for a "
                                  "negative of the photo"))
        self.preview = QLabel()
        self.preview.setMinimumHeight(90)
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.info = QLabel()
        lay.addRow(tr("Picture"), row)
        lay.addRow("", self.preview)
        lay.addRow(tr("Width"), self.width)
        lay.addRow(tr("Thinnest (white)"), self.thin)
        lay.addRow(tr("Thickest (black)"), self.thick)
        lay.addRow(tr("Border"), self.border)
        lay.addRow(tr("Detail"), self.detail)
        lay.addRow("", self.invert)
        lay.addRow("", self.info)
        self.image.textChanged.connect(self._reload)
        for w in (self.width, self.thin, self.thick, self.border):
            w.valueChanged.connect(self._changed)
        self.detail.currentIndexChanged.connect(self._changed)
        self.invert.toggled.connect(self._changed)
        self.buttonBox = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttonBox.accepted.connect(self.accept)
        self.buttonBox.rejected.connect(self.reject)
        lay.addRow(self.buttonBox)
        self._reload()

    def _nearest(self, value) -> int:
        """The entry of the detail list whose cell is closest to `value`."""
        return min(range(self.detail.count()),
                   key=lambda i: abs(float(self.detail.itemData(i)) - float(value)))

    def _browse(self):
        """The formats people have their photos in."""
        path, _filter = QFileDialog.getOpenFileName(
            self, tr("Picture"), os.path.dirname(self.image.text()),
            tr("Pictures") + " (*.png *.jpg *.jpeg *.bmp *.gif *.webp)")
        if path:
            self.image.setText(path)

    def _reload(self, *_):
        """The preview of the picture, and OK as soon as one can be read.

        The path is read as it is typed, so a picture that is there is accepted without the user
        having to press anything; a half-typed path simply fails to open and stays refused.
        """
        self.gray = None
        self.preview.clear()
        path = self.image.text().strip()
        if path:
            img = QImage(path)
            if not img.isNull():
                self.gray = img.convertToFormat(QImage.Format_Grayscale8)
                self.preview.setPixmap(QPixmap.fromImage(
                    img.scaled(220, 140, Qt.AspectRatioMode.KeepAspectRatio,
                               Qt.TransformationMode.SmoothTransformation)))
        self.buttonBox.button(QDialogButtonBox.Ok).setEnabled(self.gray is not None)
        self._changed()

    def _changed(self, *_):
        shape = (self.gray.height(), self.gray.width()) if self.gray is not None else (3, 4)
        size = {k: v for k, v in self.options().items() if k != "image"}
        s = lithophane.sizes(shape, **size)
        self.info.setText(tr("{w:.1f} by {h:.1f} mm, {d:.1f} mm deep").format(
            w=s["outside_width"], h=s["outside_height"], d=s["thick"]))

    def options(self) -> dict:
        return {"image": self.image.text().strip(), "width": round(self.width.value(), 6),
                "thin": round(self.thin.value(), 6), "thick": round(self.thick.value(), 6),
                "border": round(self.border.value(), 6),
                "pixel": float(self.detail.currentData()), "invert": self.invert.isChecked()}


class HexKeyHolderDialog(QDialog):
    """The "Hex Key Holder…" dialog: a block that stands a set of Allen keys upright.

    The key sizes are the sizes of the keys across their flats in millimetres, separated by spaces
    or commas, because that is what is stamped on them, and the smallest gets the leftmost hole. The
    clearance is the play a key has in its hole and the hole depth how far its short leg goes in;
    the gap is the plastic between two holes and the margin the plastic round the row. The stepped
    top lowers the block towards the small keys, so every key sticks out as far as the others, and
    the sizes engrave themselves in front of their holes. Under the fields the block stands in
    figures, because that is what the bed has to agree to, and OK waits until the text names at
    least one key. The values come from Settings and are remembered.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Hex Key Holder"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=1.0, suffix=" mm"):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(step)
            sp.setSuffix(suffix)
            sp.setValue(float(value))
            return sp

        self.sizes = QLineEdit(s.hex_key_holder_sizes)
        self.sizes.setPlaceholderText(hex_key_holder.SIZES_TEXT)
        self.sizes.setToolTip(tr("The sizes of the keys across their flats in millimetres, "
                                 "separated by spaces or commas; the smallest gets the leftmost "
                                 "hole"))
        self.clearance = spin(hex_key_holder.CLEARANCE_MIN, hex_key_holder.CLEARANCE_MAX,
                              s.hex_key_holder_clearance, 0.1)
        self.clearance.setToolTip(tr("The play between a key and the wall of its hole; too little "
                                     "and the key does not go in, too much and it falls out"))
        self.depth = spin(hex_key_holder.DEPTH_MIN, hex_key_holder.DEPTH_MAX,
                          s.hex_key_holder_depth, 1.0)
        self.depth.setToolTip(tr("How deep a hole is cut from the top above it; the short leg of "
                                 "the key goes in up to there"))
        self.gap = spin(hex_key_holder.GAP_MIN, hex_key_holder.GAP_MAX, s.hex_key_holder_gap, 1.0)
        self.gap.setToolTip(tr("How much plastic stays between two holes"))
        self.margin = spin(hex_key_holder.MARGIN_MIN, hex_key_holder.MARGIN_MAX,
                           s.hex_key_holder_margin, 1.0)
        self.margin.setToolTip(tr("How much plastic stays round the row of holes"))
        self.steps = QCheckBox(tr("Stepped top"))
        self.steps.setChecked(bool(s.hex_key_holder_steps))
        self.steps.setToolTip(tr("The top steps down towards the small keys, so every key sticks "
                                 "out as far as the others and a short key is easy to take out"))
        self.labels = QCheckBox(tr("Size labels"))
        self.labels.setChecked(bool(s.hex_key_holder_labels))
        self.labels.setToolTip(tr("The size of every key engraved in the top face in front of its "
                                  "own hole"))
        self.info = QLabel()
        lay.addRow(tr("Key sizes"), self.sizes)
        lay.addRow(tr("Clearance"), self.clearance)
        lay.addRow(tr("Hole depth"), self.depth)
        lay.addRow(tr("Gap"), self.gap)
        lay.addRow(tr("Margin"), self.margin)
        lay.addRow("", self.steps)
        lay.addRow("", self.labels)
        lay.addRow("", self.info)
        self.sizes.textChanged.connect(self._changed)
        for w in (self.clearance, self.depth, self.gap, self.margin):
            w.valueChanged.connect(self._changed)
        self.steps.toggled.connect(self._changed)
        self.labels.toggled.connect(self._changed)
        self.buttonBox = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttonBox.accepted.connect(self.accept)
        self.buttonBox.rejected.connect(self.reject)
        lay.addRow(self.buttonBox)
        self._changed()

    def _changed(self, *_):
        """The block the holder makes, and OK as soon as the text names at least one key."""
        try:
            s = hex_key_holder.sizes(**self.options())
        except ValueError:
            self.info.setText(tr("Enter at least one key size"))
            self.buttonBox.button(QDialogButtonBox.Ok).setEnabled(False)
            return
        self.info.setText(tr("{l:.1f} by {w:.1f} mm, {h:.1f} mm high").format(
            l=s["length"], w=s["width"], h=s["height"]))
        self.buttonBox.button(QDialogButtonBox.Ok).setEnabled(True)

    def options(self) -> dict:
        return {"sizes_mm": self.sizes.text(),
                "clearance": round(self.clearance.value(), 6),
                "depth": round(self.depth.value(), 6), "gap": round(self.gap.value(), 6),
                "margin": round(self.margin.value(), 6), "steps": self.steps.isChecked(),
                "labels": self.labels.isChecked()}


class ScrewJarDialog(QDialog):
    """The "Screw-Top Jar…" dialog: a round jar with a lid that screws on.

    The diameter and the height are the inside of the jar, the wall how thick its plastic is, the
    pitch and the thread length the thread it closes with and the clearance the play between the
    threads; the grip ribs make the lid easy to turn. Under the fields the size of the closed jar
    and what it holds. The values come from Settings and are remembered.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Screw-Top Jar"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=1.0, decimals=1):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(decimals)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.diameter = spin(screw_jar.D_MIN, screw_jar.D_MAX, s.screw_jar_diameter, 5.0)
        self.diameter.setToolTip(tr("How wide the jar is inside"))
        self.height = spin(screw_jar.HEIGHT_MIN, screw_jar.HEIGHT_MAX, s.screw_jar_height, 5.0)
        self.height.setToolTip(tr("How deep the jar is inside, above its floor"))
        self.wall = spin(screw_jar.WALL_MIN, screw_jar.WALL_MAX, s.screw_jar_wall, 0.2)
        self.wall.setToolTip(tr("How thick the plastic of the jar and the lid is"))
        self.pitch = spin(screw_jar.PITCH_MIN, screw_jar.PITCH_MAX, s.screw_jar_pitch, 0.5)
        self.pitch.setToolTip(tr("How far the lid goes down in one turn; a coarse thread prints "
                                 "best and closes quickly"))
        self.thread_len = spin(screw_jar.THREAD_MIN, screw_jar.THREAD_MAX,
                               s.screw_jar_thread_len, 1.0)
        self.thread_len.setToolTip(tr("How long the thread is: the longer, the more firmly the "
                                      "lid holds"))
        self.clearance = spin(screw_jar.CLEARANCE_MIN, screw_jar.CLEARANCE_MAX,
                              s.screw_jar_clearance, 0.05, 2)
        self.clearance.setToolTip(tr("Play between the threads of the jar and the lid, so the lid "
                                     "turns freely after printing; more if it is too tight"))
        self.grip = QSpinBox()
        self.grip.setRange(0, screw_jar.GRIP_MAX)
        self.grip.setValue(int(s.screw_jar_grip))
        self.grip.setToolTip(tr("Ribs round the lid so it turns in a wet hand; 0 leaves it smooth"))
        self.info = QLabel()
        lay.addRow(tr("Inside diameter"), self.diameter)
        lay.addRow(tr("Inside height"), self.height)
        lay.addRow(tr("Wall"), self.wall)
        lay.addRow(tr("Thread pitch"), self.pitch)
        lay.addRow(tr("Thread length"), self.thread_len)
        lay.addRow(tr("Clearance"), self.clearance)
        lay.addRow(tr("Grip ribs"), self.grip)
        lay.addRow("", self.info)
        for w in (self.diameter, self.height, self.wall, self.pitch, self.thread_len,
                  self.clearance):
            w.valueChanged.connect(self._changed)
        self.grip.valueChanged.connect(self._changed)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)
        self._changed()

    def _changed(self, *_):
        s = screw_jar.sizes(**self.options())
        self.info.setText(tr("Closed {d:.0f} × {h:.0f} mm · holds {v:.0f} ml")
                          .format(d=max(s["jar_outside"], s["lid_outside"]),
                                  h=s["closed_height"], v=s["volume"]))

    def options(self) -> dict:
        return {"diameter": round(self.diameter.value(), 6),
                "height": round(self.height.value(), 6), "wall": round(self.wall.value(), 6),
                "pitch": round(self.pitch.value(), 6),
                "thread_len": round(self.thread_len.value(), 6),
                "clearance": round(self.clearance.value(), 6), "grip": int(self.grip.value())}


class BagClipDialog(QDialog):
    """The "Bag Clip…" dialog: a flat spring clip that closes a bag.

    The length is how long the two arms are and the arm width how wide each of them is; the
    thickness is how high the piece prints, the gap is the room the bag goes in and the spring loop
    how far the arms are joined at the back. The teeth serrate the inner faces for grip and ask a
    little more gap to bite in. Under the fields the clip lies in figures, because that is what the
    bed has to agree to. The values come from Settings and are remembered.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Bag Clip"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=1.0):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.length = spin(bag_clip.LENGTH_MIN, bag_clip.LENGTH_MAX, s.bag_clip_length, 5.0)
        self.length.setToolTip(tr("How long the arms are: the longer, the wider a bag they close"))
        self.arm = spin(bag_clip.ARM_MIN, bag_clip.ARM_MAX, s.bag_clip_arm, 0.5)
        self.arm.setToolTip(tr("How wide each arm is; the wall of the loop and the hook are made of "
                               "the same plastic"))
        self.thickness = spin(bag_clip.THICKNESS_MIN, bag_clip.THICKNESS_MAX, s.bag_clip_thickness,
                              0.5)
        self.thickness.setToolTip(tr("How high the clip prints: thick enough to spring back, thin "
                                     "enough to squeeze by hand"))
        self.gap = spin(bag_clip.GAP_MIN, bag_clip.GAP_MAX, s.bag_clip_gap, 0.1)
        self.gap.setToolTip(tr("The room between the arms the bag goes in; the teeth need a little "
                               "more of it to bite in"))
        self.loop = spin(bag_clip.LOOP_MIN, bag_clip.LOOP_MAX, s.bag_clip_loop, 0.5)
        self.loop.setToolTip(tr("How big the spring loop is that joins the arms: a bigger loop "
                                "flexes easier"))
        self.teeth = QCheckBox(tr("Teeth"))
        self.teeth.setChecked(bool(s.bag_clip_teeth))
        self.teeth.setToolTip(tr("Small teeth on the inner faces of the arms, so the clip holds a "
                                 "bag instead of sliding off it"))
        self.info = QLabel()
        lay.addRow(tr("Length"), self.length)
        lay.addRow(tr("Arm width"), self.arm)
        lay.addRow(tr("Thickness"), self.thickness)
        lay.addRow(tr("Gap"), self.gap)
        lay.addRow(tr("Spring loop"), self.loop)
        lay.addRow("", self.teeth)
        lay.addRow("", self.info)
        for w in (self.length, self.arm, self.thickness, self.gap, self.loop):
            w.valueChanged.connect(self._changed)
        self.teeth.toggled.connect(self._changed)
        self.buttonBox = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttonBox.accepted.connect(self.accept)
        self.buttonBox.rejected.connect(self.reject)
        lay.addRow(self.buttonBox)
        self._changed()

    def _changed(self, *_):
        """The clip these figures make, lying on the bed."""
        s = bag_clip.sizes(**self.options())
        self.info.setText(tr("{l:.1f} by {w:.1f} mm, {t:.1f} mm thick").format(
            l=s["outside_length"], w=s["outside_width"], t=s["thickness"]))

    def options(self) -> dict:
        return {"length": round(self.length.value(), 6), "arm": round(self.arm.value(), 6),
                "thickness": round(self.thickness.value(), 6), "gap": round(self.gap.value(), 6),
                "loop": round(self.loop.value(), 6), "teeth": self.teeth.isChecked()}


class CoasterDialog(QDialog):
    """The "Coaster…" dialog: a flat plate with a rim that catches what runs down a glass.

    The shape is the outline of the plate and the size how big it is: the diameter of the circle,
    the distance across the flats of the hexagon and the side of the square, which all feel the
    same size in the hand. The thickness is the plate and the rim how high its edge stands above
    it, so 0 leaves the top flat. The pattern is grooved into the top for grip. Under the fields
    the coaster lies in figures, because that is what the bed has to agree to. The values come from
    Settings and are remembered.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Coaster"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=1.0):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.shape = QComboBox()
        for label, key in ((tr("Round"), "round"), (tr("Hexagon"), "hexagon"),
                           (tr("Square"), "square")):
            self.shape.addItem(label, key)
        self.shape.setCurrentIndex(max(0, self.shape.findData(s.coaster_shape)))
        self.shape.setToolTip(tr("A hexagon is measured across its flats and a square has its "
                                 "corners rounded, so all three feel the same size in the hand"))
        self.size = spin(coaster.SIZE_MIN, coaster.SIZE_MAX, s.coaster_size, 5.0)
        self.size.setToolTip(tr("How big the coaster is: the diameter of the circle, the distance "
                                "across the flats of the hexagon and the side of the square"))
        self.thickness = spin(coaster.THICKNESS_MIN, coaster.THICKNESS_MAX, s.coaster_thickness,
                              0.5)
        self.thickness.setToolTip(tr("How thick the plate is under the rim"))
        self.rim = spin(coaster.RIM_MIN, coaster.RIM_MAX, s.coaster_rim, 0.5)
        self.rim.setToolTip(tr("How high the edge stands above the plate to catch what runs down a "
                               "glass; 0 leaves the top flat"))
        self.pattern = QComboBox()
        for name, label in (("rings", tr("Rings")), ("grid", tr("Grid")),
                            ("none", tr("None"))):
            self.pattern.addItem(label, name)
        self.pattern.setCurrentIndex(max(0, self.pattern.findData(s.coaster_pattern)))
        self.pattern.setToolTip(tr("Grooves in the top, so a glass does not slide on a wet surface "
                                   "and the coaster does not suck itself on the glass"))
        self.info = QLabel()
        lay.addRow(tr("Shape"), self.shape)
        lay.addRow(tr("Size"), self.size)
        lay.addRow(tr("Thickness"), self.thickness)
        lay.addRow(tr("Rim"), self.rim)
        lay.addRow(tr("Pattern"), self.pattern)
        lay.addRow("", self.info)
        for w in (self.size, self.thickness, self.rim):
            w.valueChanged.connect(self._changed)
        self.shape.currentIndexChanged.connect(self._changed)
        self.pattern.currentIndexChanged.connect(self._changed)
        self.buttonBox = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttonBox.accepted.connect(self.accept)
        self.buttonBox.rejected.connect(self.reject)
        lay.addRow(self.buttonBox)
        self._changed()

    def _changed(self, *_):
        """The coaster these figures make, lying on the bed."""
        s = coaster.sizes(**self.options())
        self.info.setText(tr("{w:.1f} mm across, {h:.1f} mm high").format(
            w=s["outside"], h=s["height"]))

    def options(self) -> dict:
        return {"shape": self.shape.currentData(), "size": round(self.size.value(), 6),
                "thickness": round(self.thickness.value(), 6),
                "rim": round(self.rim.value(), 6), "pattern": self.pattern.currentData()}


class FilamentClipDialog(QDialog):
    """The "Filament Clip…" dialog: a clip that pushes onto the rim of a spool and holds the thread.

    The flange is how thick the rim of the spool is that the clip grips and the filament which
    thread it holds; the holes say how many ends the clip takes and the thickness how high it
    prints. Under the fields the clip lies in figures, because that is what the bed has to agree
    to. The values come from Settings and are remembered.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Filament clip"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=1.0):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.flange = spin(filament_clip.FLANGE_MIN, filament_clip.FLANGE_MAX,
                           s.filament_clip_flange, 0.5)
        self.flange.setToolTip(tr("How thick the rim of the spool is that the clip pushes onto"))
        self.filament = QComboBox()
        for name in filament_clip.FILAMENTS:
            self.filament.addItem(f"{name} mm", name)
        self.filament.setCurrentIndex(
            max(0, self.filament.findData(s.filament_clip_filament)))
        self.filament.setToolTip(tr("How thick the filament is: the hole is a little wider than "
                                    "the thread and the slit that holds it a little narrower"))
        self.count = QSpinBox()
        self.count.setRange(filament_clip.COUNT_MIN, filament_clip.COUNT_MAX)
        self.count.setValue(int(s.filament_clip_count))
        self.count.setToolTip(tr("How many ends of filament the clip holds, one end per hole"))
        self.thickness = spin(filament_clip.THICKNESS_MIN, filament_clip.THICKNESS_MAX,
                              s.filament_clip_thickness, 0.5)
        self.thickness.setToolTip(tr("How high the clip prints: thick enough to grip the rim, thin "
                                     "enough to push it onto the spool by hand"))
        self.info = QLabel()
        lay.addRow(tr("Flange thickness"), self.flange)
        lay.addRow(tr("Filament"), self.filament)
        lay.addRow(tr("Holes"), self.count)
        lay.addRow(tr("Thickness"), self.thickness)
        lay.addRow("", self.info)
        for w in (self.flange, self.thickness):
            w.valueChanged.connect(self._changed)
        self.count.valueChanged.connect(self._changed)
        self.filament.currentIndexChanged.connect(self._changed)
        self.buttonBox = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttonBox.accepted.connect(self.accept)
        self.buttonBox.rejected.connect(self.reject)
        lay.addRow(self.buttonBox)
        self._changed()

    def _changed(self, *_):
        """The clip these figures make, lying on the bed."""
        s = filament_clip.sizes(**self.options())
        self.info.setText(tr("{l:.1f} by {w:.1f} mm, {t:.1f} mm thick").format(
            l=s["length"], w=s["width"], t=s["thickness"]))

    def options(self) -> dict:
        return {"flange": round(self.flange.value(), 6),
                "filament": self.filament.currentData(), "count": self.count.value(),
                "thickness": round(self.thickness.value(), 6)}


class PlantLabelDialog(QDialog):
    """The "Plant Label…" dialog: a stake for a pot whose head carries the name of the plant.

    The text is the name that stands on the head and the two head numbers say how big that head
    is; the stake is how far the label goes into the soil, the thickness how thick the plate is
    and the letter height how high the name stands out of it. Under the fields the whole label
    lies in figures, because that is what the bed has to agree to. The values come from Settings
    and are remembered.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Plant label"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=1.0):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.text = QLineEdit(s.plant_label_text)
        self.text.setPlaceholderText(tr("No name"))
        self.text.setToolTip(tr("The name of the plant that stands on the head; leave it empty "
                                 "for a plain plate to write on"))
        self.width = spin(plant_label.WIDTH_MIN, plant_label.WIDTH_MAX, s.plant_label_width)
        self.width.setToolTip(tr("How wide the head is; its corners round with 3 mm, so nothing "
                                 "is sharp enough to cut a hand"))
        self.head = spin(plant_label.HEAD_MIN, plant_label.HEAD_MAX, s.plant_label_head)
        self.head.setToolTip(tr("How high the head stands above the soil; the letters are half "
                                "as high as it is"))
        self.stake = spin(plant_label.STAKE_MIN, plant_label.STAKE_MAX, s.plant_label_stake, 5.0)
        self.stake.setToolTip(tr("How long the stake is that goes into the soil; its end is "
                                 "pointed, so the label is easy to push in"))
        self.thickness = spin(plant_label.THICKNESS_MIN, plant_label.THICKNESS_MAX,
                              s.plant_label_thickness, 0.2)
        self.thickness.setToolTip(tr("How thick the plate is: thick enough to push the stake into "
                                     "the soil, thin enough to print flat in a few minutes"))
        self.raised = spin(plant_label.RAISED_MIN, plant_label.RAISED_MAX, s.plant_label_raised,
                           0.2)
        self.raised.setToolTip(tr("How high the letters stand out of the head, so the name is to "
                                  "be read and not only felt"))
        self.info = QLabel()
        lay.addRow(tr("Text"), self.text)
        lay.addRow(tr("Head width"), self.width)
        lay.addRow(tr("Head height"), self.head)
        lay.addRow(tr("Stake length"), self.stake)
        lay.addRow(tr("Thickness"), self.thickness)
        lay.addRow(tr("Letter height"), self.raised)
        lay.addRow("", self.info)
        for w in (self.width, self.head, self.stake, self.thickness, self.raised):
            w.valueChanged.connect(self._changed)
        self.buttonBox = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttonBox.accepted.connect(self.accept)
        self.buttonBox.rejected.connect(self.reject)
        lay.addRow(self.buttonBox)
        self._changed()

    def _changed(self, *_):
        """The label these figures make, lying on the bed."""
        s = plant_label.sizes(**self.options())
        self.info.setText(tr("{l:.1f} by {w:.1f} mm, {h:.1f} mm high").format(
            l=s["length"], w=s["width"], h=s["thickness"] + s["raised"]))

    def options(self) -> dict:
        return {"text": self.text.text(), "width": round(self.width.value(), 6),
                "head": round(self.head.value(), 6), "stake": round(self.stake.value(), 6),
                "thickness": round(self.thickness.value(), 6),
                "raised": round(self.raised.value(), 6)}


class CookieCutterDialog(QDialog):
    """The "Cookie Cutter…" dialog: a closed outline turned into a cutter you press.

    One outline makes one cutter, so the dialog first asks where that outline comes from: the closed
    shapes that are selected on the worksheet - which can only be picked while there are some, and a
    greyed-out choice says so - a drawing off your computer, or letters. The width is what the whole
    source becomes, so several outlines keep their sizes to one another instead of every one of them
    growing to the same width.

    The wall is what cuts and the height how high the cutter stands; the sharp edge keeps the top of
    the wall at half its thickness, which is what presses through dough instead of wedging it apart.
    The flange is what the cutter stands on while you press: how far it reaches past the wall and how
    thick it is. The stamp turns the lines within the outlines into thin ridges that the flange
    bridges to. Under the fields the cutter lies on the bed in figures, because that is what the bed
    has to agree to, and OK waits until the source really has something closed in it. The values come
    from Settings and are remembered.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Cookie cutter"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=1.0, decimals=1):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(decimals)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        #: the closed shapes of the worksheet selection, as they stood when the dialog opened
        self.sheet_paths = tuple(p for p in win.sheet_view.selected_paths()
                                 if p.closed and len(p.pts) >= 3)
        self.source = QComboBox()
        for label, key in ((tr("Selected shapes on the worksheet"), "sheet"),
                           (tr("An SVG or DXF file"), "file"), (tr("Text"), "text")):
            self.source.addItem(label, key)
        self.source.setToolTip(tr("Where the outline of the cutter comes from"))
        self._allow_source("sheet", bool(self.sheet_paths),
                           tr("Select one or more closed shapes on the worksheet first."))
        start = self.source.findData(str(s.cookie_cutter_source))
        if start < 0 or not self.source.model().item(start).isEnabled():
            start = self.source.findData(cookie_cutter.DEFAULT_SOURCE)  # nothing to offer now
        self.source.setCurrentIndex(max(0, start))

        self.text = QPlainTextEdit(str(s.cookie_cutter_text))
        self.text.setTabChangesFocus(True)
        self.text.setFixedHeight(56)
        self.text.setToolTip(tr("The word the cutter is made of; Enter starts the next line"))
        self.family = QFontComboBox()
        self.family.setCurrentFont(QFont(s.cookie_cutter_family or fonts.default_family()))
        self.family.setToolTip(tr("The font of the letters, the same one 3D text uses"))
        self.bold = QCheckBox(tr("Bold"))
        self.bold.setChecked(bool(s.cookie_cutter_bold))
        self.bold.setToolTip(tr("Thicker strokes, which make a cutter that does not bend"))
        self.file = QLineEdit(str(s.cookie_cutter_file))
        self.file.setPlaceholderText(tr("An SVG or DXF file"))
        self.file.setToolTip(tr("The drawing the cutter is made of; every closed shape in it "
                                "becomes a cutter of its own"))
        browse = QPushButton(tr("Browse…"))
        browse.setToolTip(tr("Look for the drawing on your computer"))
        browse.clicked.connect(self._browse)
        where = self.drawing_row = QWidget()
        row = QHBoxLayout(where)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.file)
        row.addWidget(browse)
        self.width = spin(cookie_cutter.WIDTH_MIN, cookie_cutter.WIDTH_MAX,
                          s.cookie_cutter_width, 5.0)
        self.width.setToolTip(tr("How wide the whole source becomes; the height and the places of "
                                 "the outlines scale along with it"))
        self.wall = spin(cookie_cutter.WALL_MIN, cookie_cutter.WALL_MAX, s.cookie_cutter_wall,
                         0.1, 2)
        self.wall.setToolTip(tr("How thick the cutting wall is: thin enough to cut clean and thick "
                                "enough to press without bending"))
        self.height = spin(cookie_cutter.HEIGHT_MIN, cookie_cutter.HEIGHT_MAX,
                           s.cookie_cutter_height)
        self.height.setToolTip(tr("How high the cutter stands: deep enough to cut through thick "
                                  "dough, low enough to press by hand"))
        self.edge = QCheckBox(tr("Sharp edge"))
        self.edge.setChecked(bool(s.cookie_cutter_edge))
        self.edge.setToolTip(tr("Thin the top 2 millimetres of the wall to half its thickness, so "
                                "the cutter cuts instead of wedging; the flange is at the bottom, "
                                "so that top is the edge that points up"))
        self.flange = spin(cookie_cutter.FLANGE_MIN, cookie_cutter.FLANGE_MAX,
                           s.cookie_cutter_flange)
        self.flange.setToolTip(tr("How far the flange reaches past the wall: it is what you grip "
                                  "and what the cutter stands on, and 0 leaves nothing but the wall"))
        self.thick = spin(cookie_cutter.RIM_MIN, cookie_cutter.RIM_MAX,
                          s.cookie_cutter_flange_thickness, 0.5)
        self.thick.setToolTip(tr("How thick the flange is; it holds the wall, and the spokes that "
                                 "hold a stamped ridge are as thick as it is"))
        self.stamp = QCheckBox(tr("Stamp the inner lines"))
        self.stamp.setChecked(bool(s.cookie_cutter_stamp))
        self.stamp.setToolTip(tr("The holes and details within the outlines become thin ridges that "
                                 "mark the dough instead of cutting it; the flange bridges to them "
                                 "so they cannot break off"))
        self.info = QLabel()
        self.info.setWordWrap(True)
        lay.addRow(tr("Source"), self.source)
        lay.addRow(tr("Text"), self.text)
        lay.addRow(tr("Font"), self.family)
        lay.addRow("", self.bold)
        lay.addRow(tr("Drawing file"), where)
        lay.addRow(tr("Width"), self.width)
        lay.addRow(tr("Wall"), self.wall)
        lay.addRow(tr("Height"), self.height)
        lay.addRow("", self.edge)
        lay.addRow(tr("Flange width"), self.flange)
        lay.addRow(tr("Flange thickness"), self.thick)
        lay.addRow("", self.stamp)
        lay.addRow("", self.info)
        self.source.currentIndexChanged.connect(self._changed)
        for w in (self.width, self.wall, self.height, self.flange, self.thick):
            w.valueChanged.connect(self._changed)
        self.text.textChanged.connect(self._changed)
        self.file.textChanged.connect(self._changed)
        self.bold.toggled.connect(self._changed)
        self.edge.toggled.connect(self._changed)
        self.stamp.toggled.connect(self._changed)
        self.buttonBox = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttonBox.accepted.connect(self.accept)
        self.buttonBox.rejected.connect(self.reject)
        lay.addRow(self.buttonBox)
        self._changed()

    def _allow_source(self, key, allowed, why):
        """Grey out a source that has nothing to offer, and say why in the tooltip of its entry."""
        item = self.source.model().item(self.source.findData(key))
        item.setEnabled(bool(allowed))
        item.setToolTip("" if allowed else why)

    def _browse(self):
        """The two formats a drawing comes in, the same ones an import takes."""
        path, _filter = QFileDialog.getOpenFileName(
            self, tr("Drawing file"), os.path.dirname(self.file.text().strip()),
            tr("Vector drawings") + " (" + " ".join("*" + ext
                                                    for ext in vector_import.VECTOR_EXTENSIONS)
            + ")")
        if path:
            self.file.setText(path)

    def _note(self, text, bad):
        """A line under the fields: amber when something is off, plain when it is gone again."""
        self.info.setStyleSheet(f"color: {theme.color('warn')};" if bad else "")
        self.info.setText(text)

    def spec(self) -> cookie_cutter.Spec:
        """What the cutter is made of now, as the core of the feature reads it."""
        return cookie_cutter.Spec(source=str(self.source.currentData()),
                                  text=self.text.toPlainText(),
                                  family=str(self.family.currentFont().family()),
                                  bold=bool(self.bold.isChecked()),
                                  file=self.file.text().strip(), sheet=self.sheet_paths,
                                  width=round(self.width.value(), 6),
                                  wall=round(self.wall.value(), 6),
                                  height=round(self.height.value(), 6),
                                  flange=round(self.flange.value(), 6),
                                  flange_thickness=round(self.thick.value(), 6),
                                  edge=bool(self.edge.isChecked()),
                                  stamp=bool(self.stamp.isChecked()))

    def _changed(self, *_):
        """The rows the source needs, the cutter these figures make, and OK when there is one.

        A source with nothing closed in it - the worksheet selection gone again, a file that is not
        there, a word that draws nothing - is said in the same line as the figures of a cutter are,
        and takes OK away: there would be nothing to build.
        """
        spec = self.spec()
        for w in (self.text, self.family, self.bold):      # a word brings its own fields
            self.layout().setRowVisible(w, spec.source == "text")
        self.layout().setRowVisible(self.drawing_row, spec.source == "file")
        try:
            s = cookie_cutter.sizes(spec)
        except ValueError as exc:
            self._note(str(exc), True)
            self.buttonBox.button(QDialogButtonBox.Ok).setEnabled(False)
            return
        self._note(trn("{n} cutter stands {x:.1f} by {y:.1f} mm on the bed, {h:.1f} mm high.",
                       "{n} cutters stand {x:.1f} by {y:.1f} mm on the bed, {h:.1f} mm high.",
                       s["cutters"]).format(n=s["cutters"], x=s["size_x"], y=s["size_y"],
                                            h=s["height"]), False)
        self.buttonBox.button(QDialogButtonBox.Ok).setEnabled(True)

    def options(self) -> dict:
        """What was picked, together with the worksheet shapes the dialog was opened on."""
        spec = self.spec()
        return {"source": spec.source, "text": spec.text, "family": spec.family,
                "bold": spec.bold, "file": spec.file, "shapes": spec.sheet,
                "width": spec.width, "wall": spec.wall, "height": spec.height,
                "flange": spec.flange, "flange_thickness": spec.flange_thickness,
                "edge": spec.edge, "stamp": spec.stamp}


class DeskHookDialog(QDialog):
    """The "Desk Hook…" dialog: a hook that slides over the edge of a desk top and hangs below it.

    The desk is how thick the desk top is that the hook slides over, the reach how far the arm lies
    on top of it and the drop how far the hook hangs below it; the opening says how wide the U at
    the bottom is, and the wall and the width say how much plastic goes into it. Under the fields
    the hook stands in figures, because that is what the bed has to agree to. The values come from
    Settings and are remembered.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Desk hook"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=1.0):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.desk = spin(desk_hook.DESK_MIN, desk_hook.DESK_MAX, s.desk_hook_desk)
        self.desk.setToolTip(tr("How thick the desk top is that the hook slides over"))
        self.grip = spin(desk_hook.GRIP_MIN, desk_hook.GRIP_MAX, s.desk_hook_grip, 5.0)
        self.grip.setToolTip(tr("How far the arm reaches over the top of the desk; the more it "
                                "reaches, the less the hook tips when something hangs in it"))
        self.drop = spin(desk_hook.DROP_MIN, desk_hook.DROP_MAX, s.desk_hook_drop, 5.0)
        self.drop.setToolTip(tr("How far the hook hangs below the desk, so what hangs in it clears "
                                "the desk top"))
        self.hook = spin(desk_hook.HOOK_MIN, desk_hook.HOOK_MAX, s.desk_hook_hook, 5.0)
        self.hook.setToolTip(tr("The inside width of the hook's opening, wide enough for the band "
                                "of a bag or the headband of headphones"))
        self.wall = spin(desk_hook.WALL_MIN, desk_hook.WALL_MAX, s.desk_hook_wall, 0.5)
        self.wall.setToolTip(tr("How thick the plastic is: thick enough to hold a heavy bag, thin "
                                "enough to print quickly"))
        self.width = spin(desk_hook.WIDTH_MIN, desk_hook.WIDTH_MAX, s.desk_hook_width, 5.0)
        self.width.setToolTip(tr("How wide the hook is; it prints lying on its side, so this is how "
                                 "it stands on the bed"))
        self.info = QLabel()
        lay.addRow(tr("Desk thickness"), self.desk)
        lay.addRow(tr("Reach over the desk"), self.grip)
        lay.addRow(tr("Drop"), self.drop)
        lay.addRow(tr("Hook opening"), self.hook)
        lay.addRow(tr("Wall"), self.wall)
        lay.addRow(tr("Width"), self.width)
        lay.addRow("", self.info)
        for w in (self.desk, self.grip, self.drop, self.hook, self.wall, self.width):
            w.valueChanged.connect(self._changed)
        self.buttonBox = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttonBox.accepted.connect(self.accept)
        self.buttonBox.rejected.connect(self.reject)
        lay.addRow(self.buttonBox)
        self._changed()

    def _changed(self, *_):
        """The hook these figures make, standing on the bed."""
        s = desk_hook.sizes(**self.options())
        self.info.setText(tr("{w:.1f} by {h:.1f} mm, {d:.1f} mm wide").format(
            w=s["size_x"], h=s["size_y"], d=s["width"]))

    def options(self) -> dict:
        return {"desk": round(self.desk.value(), 6), "grip": round(self.grip.value(), 6),
                "drop": round(self.drop.value(), 6), "hook": round(self.hook.value(), 6),
                "wall": round(self.wall.value(), 6), "width": round(self.width.value(), 6)}


class DoorWedgeDialog(QDialog):
    """The "Door Wedge…" dialog: a wedge you push under a door to hold it open.

    The length is how long the wedge is, the height how high it stands at its thick end - which is
    how far the door is held open - and the tip how thin its other end is, which is what slides
    under the door; the width says how wide the wedge stands on the bed. The ridges are the teeth
    that bite into the floor and the hole hangs the wedge on a hook when it is not working. Under
    the fields the wedge stands in figures, with the angle of its slope, because that is what holds
    the door. The values come from Settings and are remembered.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Door wedge"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=1.0):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.length = spin(door_wedge.LENGTH_MIN, door_wedge.LENGTH_MAX, s.door_wedge_length, 5.0)
        self.length.setToolTip(tr("How long the wedge is: it has to reach under the door and still "
                                  "lie on the floor"))
        self.height = spin(door_wedge.HEIGHT_MIN, door_wedge.HEIGHT_MAX, s.door_wedge_height)
        self.height.setToolTip(tr("How high the wedge stands at its thick end, which is how far the "
                                  "door is held open"))
        self.tip = spin(door_wedge.TIP_MIN, door_wedge.TIP_MAX, s.door_wedge_tip, 0.5)
        self.tip.setToolTip(tr("How high the thin end is: thin enough to slide under the door"))
        self.width = spin(door_wedge.WIDTH_MIN, door_wedge.WIDTH_MAX, s.door_wedge_width, 5.0)
        self.width.setToolTip(tr("How wide the wedge is; it prints lying on its side, so this is "
                                 "how it stands on the bed"))
        self.ridges = QCheckBox(tr("Grip ridges"))
        self.ridges.setChecked(bool(s.door_wedge_ridges))
        self.ridges.setToolTip(tr("Small teeth on the slope, so the wedge bites into the floor "
                                  "instead of sliding out when the door pushes it"))
        self.hole = QCheckBox(tr("Hanging hole"))
        self.hole.setChecked(bool(s.door_wedge_hole))
        self.hole.setToolTip(tr("A hole through the thick end to hang the wedge on a hook; a wedge "
                                "too low to carry it gets none"))
        self.info = QLabel()
        lay.addRow(tr("Length"), self.length)
        lay.addRow(tr("Height"), self.height)
        lay.addRow(tr("Tip"), self.tip)
        lay.addRow(tr("Width"), self.width)
        lay.addRow("", self.ridges)
        lay.addRow("", self.hole)
        lay.addRow("", self.info)
        for w in (self.length, self.height, self.tip, self.width):
            w.valueChanged.connect(self._changed)
        self.buttonBox = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttonBox.accepted.connect(self.accept)
        self.buttonBox.rejected.connect(self.reject)
        lay.addRow(self.buttonBox)
        self._changed()

    def _changed(self, *_):
        """The wedge these figures make, standing on the bed, and how steep its slope is."""
        s = door_wedge.sizes(**self.options())
        self.info.setText(tr("{a:.1f}° slope, {l:.1f} by {h:.1f} by {w:.1f} mm").format(
            a=s["angle"], l=s["size_x"], h=s["size_y"], w=s["size_z"]))

    def options(self) -> dict:
        return {"length": round(self.length.value(), 6), "height": round(self.height.value(), 6),
                "tip": round(self.tip.value(), 6), "width": round(self.width.value(), 6),
                "ridges": self.ridges.isChecked(), "hole": self.hole.isChecked()}


class SoapDishDialog(QDialog):
    """The "Soap Dish…" dialog: a dish a bar of soap lies on while the water runs off it.

    The length and the width say what the dish covers on the shelf, the rim how high its edge
    stands and the wall how much plastic goes into it; the ribs are the bars the soap lies on, so
    the water runs down beside them instead of pooling under the soap. Under the fields the dish
    stands in figures, because that is what the shelf has to agree to. The values come from
    Settings and are remembered.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Soap dish"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=1.0):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.length = spin(soap_dish.LENGTH_MIN, soap_dish.LENGTH_MAX, s.soap_dish_length, 5.0)
        self.length.setToolTip(tr("How long the dish is: a bar of soap lies on it with room left "
                                  "at both ends"))
        self.width = spin(soap_dish.WIDTH_MIN, soap_dish.WIDTH_MAX, s.soap_dish_width, 5.0)
        self.width.setToolTip(tr("How wide the dish is; it prints flat on its floor, so this is "
                                 "how it stands on the bed"))
        self.rim = spin(soap_dish.RIM_MIN, soap_dish.RIM_MAX, s.soap_dish_rim, 5.0)
        self.rim.setToolTip(tr("How high the rim stands: high enough that the soap does not slide "
                               "off, low enough to lift it off again"))
        self.wall = spin(soap_dish.WALL_MIN, soap_dish.WALL_MAX, s.soap_dish_wall, 0.5)
        self.wall.setToolTip(tr("How thick the wall of the dish is; the floor under the ribs is "
                                "always 2 mm, so the water runs through it quickly"))
        self.ribs = QSpinBox()
        self.ribs.setRange(soap_dish.RIBS_MIN, soap_dish.RIBS_MAX)
        self.ribs.setValue(int(s.soap_dish_ribs))
        self.ribs.setToolTip(tr("How many bars the soap lies on; fewer are stood up when they "
                                "would stand closer together than 6 mm, because that clogs"))
        self.info = QLabel()
        lay.addRow(tr("Length"), self.length)
        lay.addRow(tr("Width"), self.width)
        lay.addRow(tr("Rim height"), self.rim)
        lay.addRow(tr("Wall"), self.wall)
        lay.addRow(tr("Ribs"), self.ribs)
        lay.addRow("", self.info)
        for w in (self.length, self.width, self.rim, self.wall, self.ribs):
            w.valueChanged.connect(self._changed)
        self.buttonBox = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttonBox.accepted.connect(self.accept)
        self.buttonBox.rejected.connect(self.reject)
        lay.addRow(self.buttonBox)
        self._changed()

    def _changed(self, *_):
        """The dish these figures make, standing on the bed."""
        s = soap_dish.sizes(**self.options())
        self.info.setText(tr("{l:.1f} by {w:.1f} mm, {h:.1f} mm high").format(
            l=s["size_x"], w=s["size_y"], h=s["size_z"]))

    def options(self) -> dict:
        return {"length": round(self.length.value(), 6), "width": round(self.width.value(), 6),
                "rim": round(self.rim.value(), 6), "wall": round(self.wall.value(), 6),
                "ribs": int(self.ribs.value())}


class PenCupDialog(QDialog):
    """The "Pen Cup…" dialog: a round cup for pens with a band of diamond windows in its wall.

    The diameter and the height say how the cup stands on the desk, the wall and the floor how much
    plastic goes into it; the windows are the diamonds cut through that wall and the columns how many
    of them stand round the cup, greyed out when the wall is to stay whole. Under the fields the cup
    stands in figures, with the number of windows it will have. The values come from Settings and are
    remembered.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Pen cup"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=1.0):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.diameter = spin(pen_cup.DIAMETER_MIN, pen_cup.DIAMETER_MAX, s.pen_cup_diameter, 5.0)
        self.diameter.setToolTip(tr("How wide the cup is across: room for a handful of pens and "
                                    "narrow enough to stand next to the keyboard"))
        self.height = spin(pen_cup.HEIGHT_MIN, pen_cup.HEIGHT_MAX, s.pen_cup_height, 5.0)
        self.height.setToolTip(tr("How tall the cup stands: the pens go in as deep as the cup is "
                                  "tall and still stick out far enough to pick up"))
        self.wall = spin(pen_cup.WALL_MIN, pen_cup.WALL_MAX, s.pen_cup_wall, 0.5)
        self.wall.setToolTip(tr("How thick the wall is that the windows are cut through; its "
                                "diamonds lean at 45 degrees, so the cup prints without support"))
        self.floor = spin(pen_cup.FLOOR_MIN, pen_cup.FLOOR_MAX, s.pen_cup_floor, 0.5)
        self.floor.setToolTip(tr("How thick the bottom is the cup stands on; heavy pens make a cup "
                                 "topple, and that bottom is what keeps it upright"))
        self.windows = QCheckBox(tr("Windows"))
        self.windows.setChecked(bool(s.pen_cup_windows))
        self.windows.setToolTip(tr("Cut a band of diamond windows through the wall, so the cup "
                                   "weighs little and you see what stands in it"))
        self.columns = QSpinBox()
        self.columns.setRange(pen_cup.COLUMNS_MIN, pen_cup.COLUMNS_MAX)
        self.columns.setValue(int(s.pen_cup_columns))
        self.columns.setToolTip(tr("How many diamonds stand round the cup; every second row stands "
                                   "half a column further round, so the rows interleave"))
        self.info = QLabel()
        lay.addRow(tr("Diameter"), self.diameter)
        lay.addRow(tr("Height"), self.height)
        lay.addRow(tr("Wall"), self.wall)
        lay.addRow(tr("Floor"), self.floor)
        lay.addRow("", self.windows)
        lay.addRow(tr("Columns"), self.columns)
        lay.addRow("", self.info)
        for w in (self.diameter, self.height, self.wall, self.floor, self.columns):
            w.valueChanged.connect(self._changed)
        self.windows.toggled.connect(self._changed)
        self.buttonBox = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttonBox.accepted.connect(self.accept)
        self.buttonBox.rejected.connect(self.reject)
        lay.addRow(self.buttonBox)
        self._changed()

    def _changed(self, *_):
        """The cup these figures make, standing on the bed, and how many windows it has."""
        self.columns.setEnabled(self.windows.isChecked())
        s = pen_cup.sizes(**self.options())
        self.info.setText(tr("{d:.1f} mm across, {h:.1f} mm high, {n} windows").format(
            d=s["size_x"], h=s["size_z"], n=s["rows"] * s["columns"]))

    def options(self) -> dict:
        return {"diameter": round(self.diameter.value(), 6),
                "height": round(self.height.value(), 6), "wall": round(self.wall.value(), 6),
                "floor": round(self.floor.value(), 6), "windows": self.windows.isChecked(),
                "columns": int(self.columns.value())}


class KaleidoscopePreview(QWidget):
    """The kaleidoscope seen through the peep hole, for the "Kaleidoscope…" dialog.

    The end view of the tube: its circle, the polygon of the bore and the mirror strips as thick
    blue lines on the faces of that polygon, with the peep hole in the middle.
    """

    MARGIN = 10

    def __init__(self, parent=None):
        super().__init__(parent)
        self.sizes = None
        self.setMinimumSize(220, 220)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_view(self, s):
        """The numbers of `kaleidoscope.sizes` to draw, or None for an empty frame."""
        self.sizes = s
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#ffffff"))
        box = self.rect().adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        p.setPen(QPen(QColor("#c8c8c8")))
        p.drawRect(box)
        s = self.sizes
        if not s or box.width() <= 0 or box.height() <= 0:
            return
        n, cx, cy = s["mirrors"], box.center().x(), box.center().y()
        major = 0.5 * s["tube_d"]
        a_refl = 0.5 * s["mirror_w"] / math.tan(math.pi / n)   # the strips' polygon, by its side
        scale = 0.5 * min(box.width(), box.height()) / (major + 1.0)

        def point(x, y):
            return QPointF(cx + x * scale, cy - y * scale)

        p.setPen(QPen(QColor("#808080"), 1.2))
        p.setBrush(Qt.NoBrush)
        p.drawEllipse(QPointF(cx, cy), major * scale, major * scale)
        bore = QPolygonF([point(s["bore_r"] * math.cos(2.0 * math.pi * k / n),
                                s["bore_r"] * math.sin(2.0 * math.pi * k / n)) for k in range(n)])
        p.setPen(QPen(QColor("#c8c8c8"), 1.0))
        p.drawPolygon(bore)
        r_corner = a_refl / math.cos(math.pi / n)      # the corners of the strips' polygon
        p.setPen(QPen(QColor("#2f6fd6"), 3.0, Qt.SolidLine, Qt.RoundCap))
        for k in range(n):
            a = 2.0 * math.pi * k / n
            b = 2.0 * math.pi * (k + 1) / n
            p.drawLine(point(r_corner * math.cos(a), r_corner * math.sin(a)),
                       point(r_corner * math.cos(b), r_corner * math.sin(b)))
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(QColor("#808080")))
        r_peep = 0.5 * kaleidoscope.PEEP_D * scale
        p.drawEllipse(QPointF(cx, cy), r_peep, r_peep)


class KaleidoscopeDialog(QDialog):
    """The "Kaleidoscope…" dialog: a tube that holds mirror strips in a triangle or a square.

    The mirror width and thickness say what strips go in, the length how long the tube is inside,
    the number of mirrors whether the classic triangle or a square tube of mirrors, the wall how
    much plastic stands between the strips and the outside and the fit how much play the strips,
    the discs and the thread get. Under the fields the tube stands in figures as seen through the
    peep hole, and the line under it says what to cut: the strips and the two clear discs. The
    values come from Settings and are remembered.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Kaleidoscope"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=1.0, decimals=1):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(decimals)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.mirror_w = spin(kaleidoscope.MIRROR_W_MIN, kaleidoscope.MIRROR_W_MAX,
                             s.kaleidoscope_mirror_w, 5.0)
        self.mirror_w.setToolTip(tr("How wide one mirror strip is: the strips stand face-in around "
                                    "the axis, so this is also how big the pattern gets"))
        self.length = spin(kaleidoscope.LENGTH_MIN, kaleidoscope.LENGTH_MAX,
                           s.kaleidoscope_length, 10.0)
        self.length.setToolTip(tr("How long the strips are and how far the tube reaches inside: a "
                                  "longer tube shows more pattern at once"))
        self.mirror_t = spin(kaleidoscope.MIRROR_T_MIN, kaleidoscope.MIRROR_T_MAX,
                             s.kaleidoscope_mirror_t, 0.5)
        self.mirror_t.setToolTip(tr("How thick the mirror strips are; the bore of the tube grows "
                                    "with them, so the outside stays the size it is"))
        self.mirrors = QComboBox()
        self.mirrors.addItem(tr("Triangle (3)"))
        self.mirrors.addItem(tr("Square (4)"))
        self.mirrors.setCurrentIndex(1 if int(s.kaleidoscope_mirrors) == 4 else 0)
        self.mirrors.setToolTip(tr("Three strips make the classic triangle and its six-fold "
                                   "pattern; four make a square tube with a different play of "
                                   "light"))
        self.wall = spin(kaleidoscope.WALL_MIN, kaleidoscope.WALL_MAX, s.kaleidoscope_wall, 0.2)
        self.wall.setToolTip(tr("How much plastic stands between the corners of the bore and the "
                                "outside of the tube"))
        self.fit = spin(kaleidoscope.FIT_MIN, kaleidoscope.FIT_MAX, s.kaleidoscope_fit, 0.05, 2)
        self.fit.setToolTip(tr("The play between the strips and the bore, the discs and the cell "
                               "and the thread and its nut: more if your printer runs tight"))
        self.preview = KaleidoscopePreview()
        self.info = QLabel()
        self.info.setWordWrap(True)
        lay.addRow(tr("Mirrors"), self.mirrors)
        lay.addRow(tr("Mirror width"), self.mirror_w)
        lay.addRow(tr("Mirror thickness"), self.mirror_t)
        lay.addRow(tr("Length"), self.length)
        lay.addRow(tr("Wall"), self.wall)
        lay.addRow(tr("Fit"), self.fit)
        lay.addRow("", self.preview)
        lay.addRow("", self.info)
        for w in (self.mirror_w, self.length, self.mirror_t, self.wall, self.fit):
            w.valueChanged.connect(self._changed)
        self.mirrors.currentIndexChanged.connect(self._changed)
        self.buttonBox = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttonBox.accepted.connect(self.accept)
        self.buttonBox.rejected.connect(self.reject)
        lay.addRow(self.buttonBox)
        self._changed()

    def _changed(self, *_):
        """The tube these figures make, seen through the peep hole, and what to cut for it."""
        try:
            s = kaleidoscope.sizes(**self.options())
        except ValueError as exc:
            self.preview.set_view(None)
            self.info.setStyleSheet(f"color: {theme.color('invalid')};")
            self.info.setText(str(exc))
            self.buttonBox.button(QDialogButtonBox.Ok).setEnabled(False)
            return
        self.preview.set_view(s)
        self.info.setStyleSheet("")
        self.info.setText(kaleidoscope.kaleido_note(s))
        self.buttonBox.button(QDialogButtonBox.Ok).setEnabled(True)

    def options(self) -> dict:
        return {"mirror_w": round(self.mirror_w.value(), 6),
                "length": round(self.length.value(), 6),
                "mirror_t": round(self.mirror_t.value(), 6),
                "mirrors": self.mirrors.currentIndex() + 3,
                "wall": round(self.wall.value(), 6), "fit": round(self.fit.value(), 6)}


class WindMeterPreview(QWidget):
    """The rotor of the wind meter seen from above: the hub, the arms and every cup as a half
    circle with its dome filled in, so it shows which way every cup opens, and an arrow that says
    which way round the rotor turns when the wind blows into the open sides."""

    def __init__(self, win):
        super().__init__(win)
        self.setMinimumHeight(180)
        self.s = wind_meter.sizes()

    def set_sizes(self, s):
        self.s = s
        self.update()

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), QColor(255, 255, 255))
        s = self.s
        n, arm = s["cups"], s["arm"]
        r_cup, r_hub = 0.5 * s["cup"], s["hub_r"]
        k = min(w, h) / (s["span"] + 20.0)
        cx, cy = 0.5 * w, 0.5 * h

        def pt(x, y):
            return QPointF(cx + x * k, cy - y * k)

        grey, dark = QColor(150, 150, 150), QColor(90, 90, 90)
        pen = QPen(grey)
        pen.setWidthF(max(2.0, wind_meter.ARM_W * k))
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        for i in range(n):
            a = 2.0 * math.pi * i / n
            p.drawLine(pt(0.0, 0.0), pt(arm * math.cos(a), arm * math.sin(a)))
        for i in range(n):
            a = 2.0 * math.pi * i / n
            dome = QPolygonF([pt(arm * math.cos(a), arm * math.sin(a))]
                             + [pt(arm * math.cos(a) + r_cup * math.cos(u),
                                   arm * math.sin(a) + r_cup * math.sin(u))
                                for u in [a + math.pi * j / 24.0 for j in range(25)]])
            p.setBrush(QBrush(dark))
            p.setPen(QPen(dark))
            p.drawPolygon(dome)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(dark))
            p.drawEllipse(pt(arm * math.cos(a), arm * math.sin(a)), r_cup * k, r_cup * k)
        p.setBrush(QColor(220, 220, 220))
        p.setPen(QPen(dark))
        p.drawEllipse(pt(0.0, 0.0), r_hub * k, r_hub * k)
        # the arrow: an arc in the gap between two cups, its head pointing the way round
        r_a = 0.55 * arm
        u0, u1 = math.radians(25.0), math.radians(95.0)
        arc = QPolygonF([pt(r_a * math.cos(u0 + (u1 - u0) * j / 32.0),
                            r_a * math.sin(u0 + (u1 - u0) * j / 32.0)) for j in range(33)])
        pen = QPen(dark)
        pen.setWidthF(2.0)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPolyline(arc)
        px, py = r_a * math.cos(u1), r_a * math.sin(u1)
        tx, ty = -math.sin(u1), math.cos(u1)          # the way round, counter-clockwise
        nx, ny = math.cos(u1), math.sin(u1)
        head = 0.09 * arm
        p.setBrush(QBrush(dark))
        p.setPen(QPen(dark))
        p.drawPolygon(QPolygonF([pt(px + tx * head, py + ty * head),
                                 pt(px - 0.4 * head * tx + 0.5 * head * nx,
                                    py - 0.4 * head * ty + 0.5 * head * ny),
                                 pt(px - 0.4 * head * tx - 0.5 * head * nx,
                                    py - 0.4 * head * ty - 0.5 * head * ny)]))


class WindMeterDialog(QDialog):
    """The "Wind Meter…" dialog: a cup anemometer that turns on a 608 skate bearing.

    The cup diameter and the arm length say how big the rotor is, the cups how many of them stand
    on it and the wall how thick their shells are; the magnet diameter and height are the magnet
    the reed switch below the rotor counts once a turn, and 0 leaves its pocket out. Under the
    fields the rotor stands seen from above, with the cups showing which way they open and an
    arrow for the way round, and the line underneath says what the meter reads. The values come
    from Settings and are remembered.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Wind meter"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=5.0):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.cup = spin(wind_meter.CUP_MIN, wind_meter.CUP_MAX, s.wind_meter_cup)
        self.cup.setToolTip(tr("How wide a cup is across: a bigger cup catches more wind and "
                               "makes the meter read steadier"))
        self.arm = spin(wind_meter.ARM_MIN, wind_meter.ARM_MAX, s.wind_meter_arm)
        self.arm.setToolTip(tr("How far a cup stands from the hub: a longer arm turns slower but "
                               "reads the wind more evenly"))
        self.cups = QSpinBox()
        self.cups.setRange(wind_meter.CUPS_MIN, wind_meter.CUPS_MAX)
        self.cups.setValue(int(s.wind_meter_cups))
        self.cups.setToolTip(tr("How many cups stand on the rotor; three is the usual number and "
                                "four turns a little more evenly"))
        self.wall = spin(wind_meter.WALL_MIN, wind_meter.WALL_MAX, s.wind_meter_wall, step=0.2)
        self.wall.setToolTip(tr("How thick the shell of a cup is; the cups are the lightest part "
                                "of the rotor"))
        self.magnet_d = spin(0.0, wind_meter.MAGNET_D_MAX, s.wind_meter_magnet_d, step=1.0)
        self.magnet_d.setToolTip(tr("The magnet the reed switch counts once a turn, in the bottom "
                                    "of the hub; 0 leaves the pocket out"))
        self.magnet_h = spin(0.0, wind_meter.MAGNET_H_MAX, s.wind_meter_magnet_h, step=0.5)
        self.magnet_h.setToolTip(tr("How thick that magnet is"))
        self.preview = WindMeterPreview(self)
        self.note = QLabel()
        lay.addRow(tr("Cup diameter"), self.cup)
        lay.addRow(tr("Arm length"), self.arm)
        lay.addRow(tr("Cups"), self.cups)
        lay.addRow(tr("Wall"), self.wall)
        lay.addRow(tr("Magnet diameter"), self.magnet_d)
        lay.addRow(tr("Magnet height"), self.magnet_h)
        lay.addRow("", self.preview)
        lay.addRow("", self.note)
        for w in (self.cup, self.arm, self.cups, self.wall, self.magnet_d, self.magnet_h):
            w.valueChanged.connect(self._changed)
        self.buttonBox = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttonBox.accepted.connect(self.accept)
        self.buttonBox.rejected.connect(self.reject)
        lay.addRow(self.buttonBox)
        self._changed()

    def _changed(self, *_):
        """The meter these figures make: the note line, or the error in the invalid colour."""
        try:
            s = wind_meter.sizes(**self.options())
        except ValueError as exc:
            self.note.setText(str(exc))
            self.note.setStyleSheet(f"color: {theme.color('invalid')};")
            self.buttonBox.button(QDialogButtonBox.StandardButton.Ok).setEnabled(False)
            return
        self.note.setText(wind_meter.wind_note(s))
        self.note.setStyleSheet("")
        self.buttonBox.button(QDialogButtonBox.StandardButton.Ok).setEnabled(True)
        self.preview.set_sizes(s)

    def options(self) -> dict:
        return {"cup": round(self.cup.value(), 6), "arm": round(self.arm.value(), 6),
                "cups": int(self.cups.value()), "wall": round(self.wall.value(), 6),
                "magnet_d": round(self.magnet_d.value(), 6),
                "magnet_h": round(self.magnet_h.value(), 6)}


class CableCombDialog(QDialog):
    """The "Cable Comb…" dialog: a flat comb that keeps a bundle of cables side by side.

    The number of cables and their diameter say how long the comb is and how wide its seats, the
    thickness how high the plate stands and the snap how much narrower an opening is than the cable -
    entered as a percent, because that is what a cable is snapped through. Under the fields the comb
    lies in figures, with the width of an opening. The values come from Settings and are remembered.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Cable comb"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=1.0):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.cables = QSpinBox()
        self.cables.setRange(cable_comb.CABLES_MIN, cable_comb.CABLES_MAX)
        self.cables.setValue(int(s.cable_comb_cables))
        self.cables.setToolTip(tr("How many cables the comb holds: count the ones that run behind "
                                  "your PC and add one for the next"))
        self.cable = spin(cable_comb.CABLE_MIN, cable_comb.CABLE_MAX, s.cable_comb_cable, 0.5)
        self.cable.setToolTip(tr("How thick the cables are that go in; the seats are made for one "
                                 "thickness, so a thinner cable rattles in its seat"))
        self.thickness = spin(cable_comb.THICKNESS_MIN, cable_comb.THICKNESS_MAX,
                              s.cable_comb_thickness, 0.5)
        self.thickness.setToolTip(tr("How high the plate stands; the comb lies flat on the bed, so "
                                     "this is also how thick it prints"))
        self.snap = QSpinBox()
        self.snap.setRange(int(round(cable_comb.SNAP_MIN * 100.0)),
                           int(round(cable_comb.SNAP_MAX * 100.0)))
        self.snap.setSuffix(" %")
        self.snap.setValue(int(round(100.0 * s.cable_comb_snap)))
        self.snap.setToolTip(tr("How narrow an opening is compared to the cable; the cable has to be "
                                "snapped through it, so less does not close and more does not hold"))
        self.info = QLabel()
        lay.addRow(tr("Cables"), self.cables)
        lay.addRow(tr("Cable diameter"), self.cable)
        lay.addRow(tr("Thickness"), self.thickness)
        lay.addRow(tr("Snap"), self.snap)
        lay.addRow("", self.info)
        for w in (self.cables, self.cable, self.thickness, self.snap):
            w.valueChanged.connect(self._changed)
        self.buttonBox = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttonBox.accepted.connect(self.accept)
        self.buttonBox.rejected.connect(self.reject)
        lay.addRow(self.buttonBox)
        self._changed()

    def _changed(self, *_):
        """The comb these figures make, lying on the bed, and how wide its openings are."""
        s = cable_comb.sizes(**self.options())
        self.info.setText(tr("{w:.2f} mm openings, {l:.1f} by {d:.1f} mm on the bed").format(
            w=s["opening"], l=s["size_x"], d=s["size_y"]))

    def options(self) -> dict:
        return {"cables": int(self.cables.value()), "cable": round(self.cable.value(), 6),
                "thickness": round(self.thickness.value(), 6),
                "snap": round(self.snap.value() / 100.0, 6)}


class FunnelAdapterDialog(QDialog):
    """The "Funnel / Adapter…" dialog: a hollow loft between two closed outlines.

    Each end can be a circle, a rectangle or a closed shape that is selected on the worksheet. Two
    drawn ends use the first two selected shapes, in the order they were picked: the first becomes
    the bottom outline and the second the top one. The loft height is the part between the two
    straight spigots; the wall stands outwards from the inside outline, and the offset and twist
    move or turn the top outline while the bottom one stays where it is. Under the fields the whole
    height, including the spigots. The values come from Settings and are remembered.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Funnel adapter"))
        lay = QFormLayout(self)

        #: the closed shapes of the worksheet selection, as they stood when the dialog opened
        self.sheet_paths = tuple(p for p in win.sheet_view.selected_paths()
                                 if p.closed and len(p.pts) >= 3)

        def spin(lo, hi, value, step=0.5, decimals=1, suffix=" mm"):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(decimals)
            sp.setSingleStep(step)
            sp.setSuffix(suffix)
            sp.setValue(float(value))
            return sp

        def kinds(tip):
            box = QComboBox()
            for label, key in ((tr("Round"), "circle"),
                               (tr("Rectangular"), "rect"),
                               (tr("Drawn from the worksheet"), "drawn")):
                box.addItem(label, key)
            box.setToolTip(tip)
            return box

        def pick(box, value, fallback):
            at = box.findData(str(value).strip().lower())
            box.setCurrentIndex(at if at >= 0 else box.findData(fallback))

        self.bottom_kind = kinds(tr("The closed outline at the bottom of the funnel"))
        self.bottom_diameter = spin(1.0, loft.SIZE_MAX, s.loft_bottom_diameter, 1.0)
        self.bottom_width = spin(1.0, loft.SIZE_MAX, s.loft_bottom_width, 1.0)
        self.bottom_height = spin(1.0, loft.SIZE_MAX, s.loft_bottom_height, 1.0)
        self.top_kind = kinds(tr("The closed outline at the top of the funnel"))
        self.top_diameter = spin(1.0, loft.SIZE_MAX, s.loft_top_diameter, 1.0)
        self.top_width = spin(1.0, loft.SIZE_MAX, s.loft_top_width, 1.0)
        self.top_height = spin(1.0, loft.SIZE_MAX, s.loft_top_height, 1.0)
        self.height = spin(loft.HEIGHT_MIN, loft.HEIGHT_MAX, s.loft_height, 5.0)
        self.wall = spin(loft.WALL_MIN, loft.WALL_MAX, s.loft_wall, 0.1, 2)
        self.offset_x = spin(-loft.OFFSET_MAX, loft.OFFSET_MAX, s.loft_offset_x, 1.0)
        self.offset_y = spin(-loft.OFFSET_MAX, loft.OFFSET_MAX, s.loft_offset_y, 1.0)
        self.angle = spin(-loft.ANGLE_MAX, loft.ANGLE_MAX, s.loft_angle, 5.0, 0, "°")
        self.spigot_bottom = spin(loft.SPIGOT_MIN, loft.SPIGOT_MAX, s.loft_spigot_bottom, 1.0)
        self.spigot_top = spin(loft.SPIGOT_MIN, loft.SPIGOT_MAX, s.loft_spigot_top, 1.0)
        self.flare = QComboBox()
        self.flare.addItem(tr("Smooth"), "smooth")
        self.flare.addItem(tr("Straight"), "linear")
        self.flare.setToolTip(tr("Whether the wall eases through the height or runs straight "
                                 "from the bottom outline to the top outline"))

        self.bottom_diameter.setToolTip(tr("The inside diameter of the round bottom end"))
        self.bottom_width.setToolTip(tr("The inside width of the rectangular bottom end"))
        self.bottom_height.setToolTip(tr("The inside height of the rectangular bottom end"))
        self.top_diameter.setToolTip(tr("The inside diameter of the round top end"))
        self.top_width.setToolTip(tr("The inside width of the rectangular top end"))
        self.top_height.setToolTip(tr("The inside height of the rectangular top end"))
        self.height.setToolTip(tr("How high the loft itself is, without the two straight spigots"))
        self.wall.setToolTip(tr("How thick the funnel wall is, measured outwards from the inside"))
        self.offset_x.setToolTip(tr("How far the top outline moves in X at the top of the loft"))
        self.offset_y.setToolTip(tr("How far the top outline moves in Y at the top of the loft"))
        self.angle.setToolTip(tr("How far the top outline is turned round the axis of the funnel"))
        self.spigot_bottom.setToolTip(tr("The straight part below the loft, of the bottom outline; "
                                         "0 leaves it away"))
        self.spigot_top.setToolTip(tr("The straight part above the loft, of the top outline; "
                                      "0 leaves it away"))

        pick(self.bottom_kind, s.loft_bottom_kind, "circle")
        pick(self.top_kind, s.loft_top_kind, "circle")
        pick(self.flare, s.loft_flare, "smooth")
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setMinimumHeight(5 * self.info.fontMetrics().lineSpacing())
        self._summary_timer = QTimer(self)
        self._summary_timer.setSingleShot(True)
        self._summary_timer.setInterval(250)
        self._summary_timer.timeout.connect(self._show_summary)
        lay.addRow(tr("Bottom end"), self.bottom_kind)
        lay.addRow(tr("Bottom diameter"), self.bottom_diameter)
        lay.addRow(tr("Bottom width"), self.bottom_width)
        lay.addRow(tr("Bottom outline height"), self.bottom_height)
        lay.addRow(tr("Top end"), self.top_kind)
        lay.addRow(tr("Top diameter"), self.top_diameter)
        lay.addRow(tr("Top width"), self.top_width)
        lay.addRow(tr("Top outline height"), self.top_height)
        lay.addRow(tr("Loft height"), self.height)
        lay.addRow(tr("Wall"), self.wall)
        lay.addRow(tr("Offset X"), self.offset_x)
        lay.addRow(tr("Offset Y"), self.offset_y)
        lay.addRow(tr("Angle"), self.angle)
        lay.addRow(tr("Bottom spigot"), self.spigot_bottom)
        lay.addRow(tr("Top spigot"), self.spigot_top)
        lay.addRow(tr("Flare"), self.flare)
        lay.addRow("", self.info)
        self.bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.bb.accepted.connect(self.accept)
        self.bb.rejected.connect(self.reject)
        lay.addRow(self.bb)
        for box in (self.bottom_kind, self.top_kind, self.flare):
            box.currentIndexChanged.connect(self._changed)
        for field in (self.bottom_diameter, self.bottom_width, self.bottom_height,
                      self.top_diameter, self.top_width, self.top_height, self.height,
                      self.wall, self.offset_x, self.offset_y, self.angle,
                      self.spigot_bottom, self.spigot_top):
            field.valueChanged.connect(self._changed)
        self._changed()

    def _drawn_count(self) -> int:
        """How many ends of the funnel are drawn from the worksheet right now."""
        return int(self.bottom_kind.currentData() == "drawn") \
            + int(self.top_kind.currentData() == "drawn")

    def _paths(self) -> tuple:
        """The worksheet shapes for the drawn ends, in the order in which they were picked."""
        count = self._drawn_count()
        if count == 0:
            return None, None
        if count == 1 and not self.sheet_paths:
            raise ValueError(tr("Select one closed shape on the worksheet for the drawn end."))
        if count == 2 and len(self.sheet_paths) < 2:
            raise ValueError(tr("Select two closed shapes on the worksheet: the first is the "
                                "bottom end and the second is the top end."))
        if count == 1:
            return ((self.sheet_paths[0], None)
                    if self.bottom_kind.currentData() == "drawn"
                    else (None, self.sheet_paths[0]))
        return self.sheet_paths[0], self.sheet_paths[1]

    def _outline(self, prefix: str):
        """One end of the funnel, from the fields as they stand now."""
        kind = str(getattr(self, prefix + "_kind").currentData())
        bottom, top = self._paths()
        return loft.outline(kind,
                            diameter=getattr(self, prefix + "_diameter").value(),
                            width=getattr(self, prefix + "_width").value(),
                            height=getattr(self, prefix + "_height").value(),
                            path=bottom if prefix == "bottom" else top)

    def _changed(self, *_):
        """The fields the ends need, and the total height; the solid is only built when accepted."""
        bk = str(self.bottom_kind.currentData())
        tk = str(self.top_kind.currentData())
        for kind, circle, width, height in ((bk, self.bottom_diameter, self.bottom_width,
                                             self.bottom_height),
                                            (tk, self.top_diameter, self.top_width,
                                             self.top_height)):
            self.layout().setRowVisible(circle, kind == "circle")
            self.layout().setRowVisible(width, kind == "rect")
            self.layout().setRowVisible(height, kind == "rect")
        try:
            self._paths()
        except ValueError as e:
            self.info.setStyleSheet(f"color: {theme.color('warn')};")
            self.info.setText("<i>" + str(e) + "</i>")
            self.bb.button(QDialogButtonBox.Ok).setEnabled(False)
            return
        self.bb.button(QDialogButtonBox.Ok).setEnabled(True)
        # building the loft for its summary takes a few tenths of a second: wait until the
        # typing stops, so the fields stay quick
        self._summary_timer.start()

    def _show_summary(self):
        """The whole summary under the fields: the openings, which end goes down, the overhang
        (in the warning colour when the funnel needs support) and the plastic it takes."""
        try:
            s = loft.summary(self._outline("bottom"), self._outline("top"),
                             height=self.height.value(), wall=self.wall.value(),
                             offset=(self.offset_x.value(), self.offset_y.value()),
                             angle=self.angle.value(),
                             spigot_bottom=self.spigot_bottom.value(),
                             spigot_top=self.spigot_top.value(),
                             flare=str(self.flare.currentData()))
        except ValueError as e:
            self.info.setStyleSheet(f"color: {theme.color('warn')};")
            self.info.setText("<i>" + str(e) + "</i>")
            self.bb.button(QDialogButtonBox.Ok).setEnabled(False)
            return
        self.info.setStyleSheet(f"color: {theme.color('warn')};" if s.get("needs_support")
                                else "")
        self.info.setText(loft.summary_text(s))

    def options(self) -> dict:
        """What was picked, together with the worksheet shapes for the drawn ends."""
        bottom_path, top_path = self._paths()
        return {
            "bottom_kind": str(self.bottom_kind.currentData()),
            "bottom_diameter": round(self.bottom_diameter.value(), 6),
            "bottom_width": round(self.bottom_width.value(), 6),
            "bottom_height": round(self.bottom_height.value(), 6),
            "bottom_path": (bottom_path if self.bottom_kind.currentData() == "drawn" else None),
            "top_kind": str(self.top_kind.currentData()),
            "top_diameter": round(self.top_diameter.value(), 6),
            "top_width": round(self.top_width.value(), 6),
            "top_height": round(self.top_height.value(), 6),
            "top_path": (top_path if self.top_kind.currentData() == "drawn" else None),
            "height": round(self.height.value(), 6),
            "wall": round(self.wall.value(), 6),
            "offset_x": round(self.offset_x.value(), 6),
            "offset_y": round(self.offset_y.value(), 6),
            "angle": round(self.angle.value(), 6),
            "spigot_bottom": round(self.spigot_bottom.value(), 6),
            "spigot_top": round(self.spigot_top.value(), 6),
            "flare": str(self.flare.currentData()),
        }


class HoseAdapterDialog(QDialog):
    """The "Hose Adapter…" dialog: a reducer between two hoses.

    The two diameters are the inside of the hoses, the bottom one and the top one as it prints;
    the wall is the plastic around the water way and the barbs how many grip each hose. Plain
    ends are for tube that is pushed on, and grey out the barbs. Under the fields the height and
    the collar the adapter will have. The values come from Settings and are remembered.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Hose adapter"))
        lay = QFormLayout(self)

        def spin(lo, hi, value):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(0.5)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.d1 = spin(hose_adapter.D_MIN, hose_adapter.D_MAX, s.hose_d1)
        self.d1.setToolTip(tr("The inside of the hose that goes over the bottom end"))
        self.d2 = spin(hose_adapter.D_MIN, hose_adapter.D_MAX, s.hose_d2)
        self.d2.setToolTip(tr("The inside of the hose that goes over the top end"))
        self.wall = spin(hose_adapter.WALL_MIN, hose_adapter.WALL_MAX, s.hose_wall)
        self.wall.setToolTip(tr("The plastic around the water way"))
        self.barbs = QSpinBox()
        self.barbs.setRange(hose_adapter.BARBS_MIN, hose_adapter.BARBS_MAX)
        self.barbs.setValue(int(s.hose_barbs))
        self.barbs.setToolTip(tr("How many barbs grip each hose"))
        self.straight = QCheckBox(tr("Plain ends (push-on tube)"))
        self.straight.setChecked(bool(s.hose_straight))
        self.info = QLabel()
        lay.addRow(tr("Hose bottom"), self.d1)
        lay.addRow(tr("Hose top"), self.d2)
        lay.addRow(tr("Wall"), self.wall)
        lay.addRow(tr("Barbs"), self.barbs)
        lay.addRow("", self.straight)
        lay.addRow("", self.info)
        for w in (self.d1, self.d2, self.wall, self.barbs):
            w.valueChanged.connect(self._changed)
        self.straight.toggled.connect(self._changed)
        self.bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.bb.accepted.connect(self.accept)
        self.bb.rejected.connect(self.reject)
        lay.addRow(self.bb)
        self._changed()

    def _changed(self, *_):
        self.barbs.setEnabled(not self.straight.isChecked())
        o = self.options()
        try:
            s = hose_adapter.sizes(**o)
        except ValueError as e:
            self.info.setText(str(e))
            self.bb.button(QDialogButtonBox.Ok).setEnabled(False)
            return
        self.bb.button(QDialogButtonBox.Ok).setEnabled(True)
        self.info.setText(tr("Height {h:.1f} mm, collar {c:.1f} mm, water way {b:.1f} mm")
                          .format(h=s["length"], c=s["collar_d"],
                                  b=min(s["bore1"], s["bore2"])))

    def options(self) -> dict:
        return {"d1": round(self.d1.value(), 6), "d2": round(self.d2.value(), 6),
                "wall": round(self.wall.value(), 6), "barbs": int(self.barbs.value()),
                "straight": self.straight.isChecked()}


class HoseClampDialog(QDialog):
    """The "Hose Clamp…" dialog: a ratchet band that closes round a hose.

    The diameter is the hose the clamp must hold; the band is the wall of plastic and the width how
    high it stands on the bed. The clamp prints open by `larger` millimetres and can still be drawn
    `smaller` millimetres under the hose, while the working squeeze says where it is meant to grip.
    The pitch is the distance between two teeth, so one tooth moves the latch by that distance over
    pi millimetres in diameter. Under the fields the catches the latch has and the diameter of the
    nominal one. The material only says which warning to show: PLA creeps and loses its grip.
    The values come from Settings and are remembered.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Hose clamp"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=0.5):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(2)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.diameter = spin(hose_clamp.DIAMETER_MIN, hose_clamp.DIAMETER_MAX,
                             s.hose_clamp_diameter)
        self.diameter.setToolTip(tr("The diameter of the hose or pipe that the clamp closes round"))
        self.thickness = spin(hose_clamp.THICKNESS_MIN, hose_clamp.THICKNESS_MAX,
                              s.hose_clamp_thickness, 0.1)
        self.thickness.setToolTip(tr("How thick the band is; it carries the teeth of the latch"))
        self.width = spin(hose_clamp.WIDTH_MIN, hose_clamp.WIDTH_MAX, s.hose_clamp_width)
        self.width.setToolTip(tr("How high the band stands on the bed; the clamp prints lying flat"))
        self.smaller = spin(hose_clamp.RANGE_MIN, hose_clamp.RANGE_MAX, s.hose_clamp_smaller, 0.1)
        self.smaller.setToolTip(tr("How much smaller than the hose the clamp can still be drawn"))
        self.larger = spin(hose_clamp.RANGE_MIN, hose_clamp.RANGE_MAX, s.hose_clamp_larger, 0.1)
        self.larger.setToolTip(tr("How much larger than the hose the clamp is printed open"))
        self.squeeze = spin(0.0, hose_clamp.RANGE_MAX, s.hose_clamp_squeeze, 0.1)
        self.squeeze.setToolTip(tr("The diameter below the hose at which the latch is meant to "
                                   "grip"))
        self.pitch = spin(hose_clamp.PITCH_MIN, hose_clamp.PITCH_MAX, s.hose_clamp_pitch, 0.1)
        self.pitch.setToolTip(tr("The distance between two teeth; one tooth moves the latch by "
                                 "that distance over pi millimetres in diameter"))
        self.material = QComboBox()
        for name in hose_clamp.MATERIALS:
            self.material.addItem(name, name)
        self.material.setCurrentIndex(max(0, self.material.findData(str(s.hose_clamp_material))))
        self.material.setToolTip(tr("The plastic the clamp is printed in"))
        self.info = QLabel()
        self.info.setWordWrap(True)
        lay.addRow(tr("Hose"), self.diameter)
        lay.addRow(tr("Band thickness"), self.thickness)
        lay.addRow(tr("Band width"), self.width)
        lay.addRow(tr("Closes smaller"), self.smaller)
        lay.addRow(tr("Opens larger"), self.larger)
        lay.addRow(tr("Working squeeze"), self.squeeze)
        lay.addRow(tr("Tooth pitch"), self.pitch)
        lay.addRow(tr("Material"), self.material)
        lay.addRow(self.info)
        for w in (self.diameter, self.thickness, self.width, self.smaller, self.larger,
                  self.squeeze, self.pitch):
            w.valueChanged.connect(self._changed)
        self.material.currentIndexChanged.connect(self._changed)
        self.bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.bb.accepted.connect(self.accept)
        self.bb.rejected.connect(self.reject)
        lay.addRow(self.bb)
        self._changed()

    def _changed(self, *_):
        try:
            s = hose_clamp.sizes(**self.options())
        except ValueError as e:
            self.info.setStyleSheet(f"color: {theme.color('warn')};")
            self.info.setText("<i>" + str(e) + "</i>")
            self.bb.button(QDialogButtonBox.Ok).setEnabled(False)
            return
        self.bb.button(QDialogButtonBox.Ok).setEnabled(True)
        parts = [tr("{n} catches from Ø{max:.1f} down to Ø{min:.1f} mm, the nominal one at "
                    "Ø{nom:.1f} mm; {out:.1f} mm across on the bed")
                 .format(n=s["teeth"], max=s["latches"][0], min=s["latches"][-1],
                         nom=s["nominal"], out=s["outside"])]
        warned = s["material"] == "PLA"
        if warned:
            parts.append(tr("PLA creeps and breaks when bent; use PETG or nylon"))
        self.info.setStyleSheet(f"color: {theme.color('warn')};" if warned else "")
        self.info.setText("<i>" + " ".join(parts) + "</i>")

    def options(self) -> dict:
        return {"diameter": round(self.diameter.value(), 6),
                "thickness": round(self.thickness.value(), 6),
                "width": round(self.width.value(), 6),
                "smaller": round(self.smaller.value(), 6),
                "larger": round(self.larger.value(), 6),
                "squeeze": round(self.squeeze.value(), 6),
                "pitch": round(self.pitch.value(), 6),
                "material": str(self.material.currentData())}


class GridfinityDialog(QDialog):
    """The "Gridfinity…" dialog: a bin, a baseplate or a baseplate that fills a drawer.

    The kind says which part, the columns and rows how many squares of the grid it covers; a bin
    also has its height in units of 7 mm, its compartments, the stacking lip, the magnet pockets,
    the finger scoop in the front and the shelf for a label in the back. What only a bin has is
    greyed out for a baseplate. A baseplate for a drawer instead takes the width and the depth of
    the drawer, the clearance between the plate and the wall of it and the keys that hold the
    pieces together, and the line under the fields says what that comes to: how many squares fit,
    in how many pieces and how much filler is left over. The values come from Settings and
    are remembered.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Gridfinity"))
        self.bed = tuple(float(v) for v in s.bed_size)
        lay = QFormLayout(self)

        def count(lo, hi, value, tip):
            sp = QSpinBox()
            sp.setRange(lo, hi)
            sp.setValue(int(value))
            sp.setToolTip(tip)
            return sp

        def mm(lo, hi, value, step, tip):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            sp.setToolTip(tip)
            return sp

        self.kind = QComboBox()
        self.kind.addItem(tr("Bin"), "bin")
        self.kind.addItem(tr("Baseplate"), "baseplate")
        self.kind.addItem(tr("Baseplate for a drawer"), "drawer")
        self.kind.setCurrentIndex(max(0, self.kind.findData(s.grid_kind)))
        self.cols = count(gridfinity.COLS_MIN, gridfinity.COLS_MAX, s.grid_cols,
                          tr("How many squares of 42 mm across"))
        self.rows = count(gridfinity.COLS_MIN, gridfinity.COLS_MAX, s.grid_rows,
                          tr("How many squares of 42 mm deep"))
        self.units = count(gridfinity.UNITS_MIN, gridfinity.UNITS_MAX, s.grid_units,
                           tr("The height of the bin in units of 7 mm, the foot included"))
        self.divisions = count(gridfinity.DIV_MIN, gridfinity.DIV_MAX, s.grid_divisions,
                               tr("How many compartments the bin has along its length"))
        self.drawer_w = mm(gridfinity.DRAWER_MIN, gridfinity.DRAWER_MAX, s.gridfinity_drawer_w,
                           10.0, tr("The inside width of the drawer, across the squares"))
        self.drawer_d = mm(gridfinity.DRAWER_MIN, gridfinity.DRAWER_MAX, s.gridfinity_drawer_d,
                           10.0, tr("The inside depth of the drawer, from wall to wall"))
        self.clearance = mm(gridfinity.CLEAR_MIN, gridfinity.CLEAR_MAX, s.gridfinity_clearance,
                            0.1, tr("How much air the plate leaves between itself and the wall of "
                                    "the drawer, so it drops in"))
        self.joints = QCheckBox(tr("Keys for the joints"))
        self.joints.setChecked(bool(s.gridfinity_joints))
        self.joints.setToolTip(tr("A loose double dovetail for every joint, so the pieces of the "
                                  "plate hold each other together instead of lying side by side"))
        self.lip = QCheckBox(tr("Stacking lip"))
        self.lip.setChecked(bool(s.grid_lip))
        self.lip.setToolTip(tr("A lip on top of the wall, in which the foot of a bin above stands"))
        self.magnets = QCheckBox(tr("Magnet holes"))
        self.magnets.setChecked(bool(s.grid_magnets))
        self.magnets.setToolTip(tr("Four pockets of 6.5 by 2.4 mm in the bottom of every foot, for "
                                   "magnets that hold the bin on a steel plate"))
        self.label = QCheckBox(tr("Label shelf"))
        self.label.setChecked(bool(s.grid_label))
        self.label.setToolTip(tr("A shelf under the top of the inside of the back wall, at "
                                 "45 degrees, so a printed label stands in the bin and you read it "
                                 "from the front"))
        self.scoop = QCheckBox(tr("Finger scoop"))
        self.scoop.setChecked(bool(s.grid_scoop))
        self.scoop.setToolTip(tr("A rounding between the floor and the inside of the front wall, so "
                                 "you slide small parts out with a finger"))
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        lay.addRow(tr("Part"), self.kind)
        lay.addRow(tr("Columns"), self.cols)
        lay.addRow(tr("Rows"), self.rows)
        lay.addRow(tr("Height units"), self.units)
        lay.addRow(tr("Compartments"), self.divisions)
        lay.addRow(tr("Drawer width"), self.drawer_w)
        lay.addRow(tr("Drawer depth"), self.drawer_d)
        lay.addRow(tr("Clearance"), self.clearance)
        lay.addRow("", self.joints)
        lay.addRow("", self.lip)
        lay.addRow("", self.magnets)
        lay.addRow("", self.scoop)
        lay.addRow("", self.label)
        lay.addRow(self.info)
        self.kind.currentIndexChanged.connect(self._kind_changed)
        for w in (self.cols, self.rows, self.drawer_w, self.drawer_d, self.clearance):
            w.valueChanged.connect(self._changed)
        self.joints.toggled.connect(self._changed)
        self._kind_changed()
        self.bb.accepted.connect(self.accept)
        self.bb.rejected.connect(self.reject)
        lay.addRow(self.bb)

    def _kind_changed(self, *_):
        kind = self.kind.currentData()
        is_bin, is_drawer = kind == "bin", kind == "drawer"
        for w in (self.units, self.divisions, self.lip, self.magnets, self.scoop, self.label):
            w.setEnabled(is_bin)
        for w in (self.cols, self.rows):
            w.setEnabled(not is_drawer)
        for w in (self.drawer_w, self.drawer_d, self.clearance, self.joints):
            w.setEnabled(is_drawer)
        self._changed()

    def _changed(self, *_):
        """The line under the fields: what a drawer of this size comes to on this bed, or why there
        is nothing to print, which is what `drawer_layout` says."""
        ok = self.bb.button(QDialogButtonBox.Ok)
        if self.kind.currentData() != "drawer":
            self.info.setText("")
            ok.setEnabled(True)
            return
        try:
            lay = gridfinity.drawer_layout(self.drawer_w.value(), self.drawer_d.value(),
                                           self.bed[0], self.bed[1], self.clearance.value())
        except ValueError as e:
            self.info.setStyleSheet(f"color: {theme.color('warn')};")
            self.info.setText("<i>" + str(e) + "</i>")
            ok.setEnabled(False)
            return
        self.info.setStyleSheet("")
        self.info.setText("<i>" + tr("{cols} × {rows} squares in {n} pieces, {pad_x:g} / {pad_y:g} "
                                     "mm filler")
                          .format(cols=lay["cols"], rows=lay["rows"], n=len(lay["pieces"]),
                                  pad_x=lay["pad_x"], pad_y=lay["pad_y"]) + "</i>")
        ok.setEnabled(True)

    def options(self) -> dict:
        return {"kind": str(self.kind.currentData()),
                "cols": int(self.cols.value()),
                "rows": int(self.rows.value()),
                "units": int(self.units.value()),
                "divisions": int(self.divisions.value()),
                "drawer_w": round(self.drawer_w.value(), 6),
                "drawer_d": round(self.drawer_d.value(), 6),
                "clearance": round(self.clearance.value(), 6),
                "joints": bool(self.joints.isChecked()),
                "lip": bool(self.lip.isChecked()),
                "magnets": bool(self.magnets.isChecked()),
                "scoop": bool(self.scoop.isChecked()),
                "label": bool(self.label.isChecked())}


class CableChainDialog(QDialog):
    """The "Cable Chain…" dialog: a drag chain printed in one piece.

    The width and the height are the inside, the room for the cables; the wall is the plastic of
    the plates and the bars, and the links say how long the chain is. The values come from
    Settings and are remembered.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Cable chain"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.width = spin(cable_chain.WIDTH_MIN, cable_chain.WIDTH_MAX, s.chain_width, 1.0)
        self.width.setToolTip(tr("The room for the cables, across the chain"))
        self.height = spin(cable_chain.HEIGHT_MIN, cable_chain.HEIGHT_MAX, s.chain_height, 1.0)
        self.height.setToolTip(tr("The room for the cables, from bar to bar"))
        self.wall = spin(cable_chain.WALL_MIN, cable_chain.WALL_MAX, s.chain_wall, 0.2)
        self.wall.setToolTip(tr("The plastic of the side plates and the cross bars"))
        self.links = QSpinBox()
        self.links.setRange(cable_chain.LINKS_MIN, cable_chain.LINKS_MAX)
        self.links.setValue(s.chain_links)
        self.links.setToolTip(tr("How many links the chain has"))
        self.bend = QDoubleSpinBox()
        self.bend.setRange(cable_chain.BEND_MIN, cable_chain.BEND_MAX)
        self.bend.setDecimals(0)
        self.bend.setSingleStep(5.0)
        self.bend.setSuffix(" °")
        self.bend.setValue(float(s.chain_bend))
        self.bend.setToolTip(tr("How far one link turns on the next, one way; the other way the "
                                "chain stays straight"))
        lay.addRow(tr("Inside width"), self.width)
        lay.addRow(tr("Inside height"), self.height)
        lay.addRow(tr("Wall"), self.wall)
        lay.addRow(tr("Links"), self.links)
        lay.addRow(tr("Bend"), self.bend)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)

    def options(self) -> dict:
        return {"width": round(self.width.value(), 6),
                "height": round(self.height.value(), 6),
                "wall": round(self.wall.value(), 6),
                "links": int(self.links.value()),
                "bend": round(self.bend.value(), 6)}


class BinRackDialog(QDialog):
    """The "Bin Wall Rack…" dialog: a plate on the wall with a rail at the top of every row.

    The columns and rows make the grid and the cell sizes say how much room a bin has in it: a
    bin with the wall hook that is as high as a row or lower hangs in it without touching the one
    under it. The plate thickness and the countersunk screws hold it on the wall. The values come
    from Settings and are remembered.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Bin wall rack"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSingleStep(step)
            sp.setSuffix(" mm")
            sp.setValue(float(value))
            return sp

        self.cols = QSpinBox()
        self.cols.setRange(bin_rack.COLS_MIN, bin_rack.COLS_MAX)
        self.cols.setValue(s.rack_cols)
        self.cols.setToolTip(tr("How many cells lie next to each other across the rack"))
        self.rows = QSpinBox()
        self.rows.setRange(bin_rack.ROWS_MIN, bin_rack.ROWS_MAX)
        self.rows.setValue(s.rack_rows)
        self.rows.setToolTip(tr("How many rows of bins hang above each other, each on its own rail"))
        self.cell_w = spin(bin_rack.CELL_W_MIN, bin_rack.CELL_W_MAX, s.rack_cell_w, 5.0)
        self.cell_w.setToolTip(tr("The width of a cell: the length of a bin with some room next "
                                  "to it"))
        self.cell_h = spin(bin_rack.CELL_H_MIN, bin_rack.CELL_H_MAX, s.rack_cell_h, 5.0)
        self.cell_h.setToolTip(tr("The height of a row: a bin up to this height hangs in it "
                                  "without touching the bin under it"))
        self.plate = spin(bin_rack.PLATE_MIN, bin_rack.PLATE_MAX, s.rack_plate, 0.5)
        self.plate.setToolTip(tr("The thickness of the plate against the wall"))
        self.screw = QComboBox()
        self.screw.addItem(tr("None"), "none")
        for size in bin_rack.SCREWS[1:]:
            self.screw.addItem(size, size)
        self.screw.setCurrentIndex(max(0, self.screw.findData(s.rack_screw)))
        self.screw.setToolTip(tr("The flat head screws that hold the rack on the wall, two in "
                                 "every row"))
        lay.addRow(tr("Columns"), self.cols)
        lay.addRow(tr("Rows"), self.rows)
        lay.addRow(tr("Cell width"), self.cell_w)
        lay.addRow(tr("Row height"), self.cell_h)
        lay.addRow(tr("Plate"), self.plate)
        lay.addRow(tr("Screws"), self.screw)
        self.panel_cols = QSpinBox()
        self.panel_cols.setRange(0, bin_rack.COLS_MAX)
        self.panel_cols.setSpecialValueText(tr("One piece"))
        self.panel_cols.setValue(s.rack_panel_cols)
        self.panel_cols.setToolTip(tr("For a rack wider than the bed: panels of this many columns "
                                      "that slide together with dovetails"))
        lay.addRow(tr("Columns per panel"), self.panel_cols)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)

    def options(self) -> dict:
        return {"cols": int(self.cols.value()),
                "panel_cols": int(self.panel_cols.value()),
                "rows": int(self.rows.value()),
                "cell_w": round(self.cell_w.value(), 6),
                "cell_h": round(self.cell_h.value(), 6),
                "plate": round(self.plate.value(), 6),
                "screw": str(self.screw.currentData())}


class PlanetaryGearboxDialog(QDialog):
    """The "Planetary Gearbox…" dialog: a gear train of a sun, planets and a ring.

    The user asks for a ratio and a module; the teeth are what the gearbox has to be built from,
    so the dialog does not ask for them but searches them out: whole wheels of the chosen module
    whose teeth add up to the ratio, whose planets stand on whole places and whose teeth also stand
    between the spaces of the ring. What it finds stands in figures under the fields - the teeth of
    every stage, the ratio that comes out of them and how big the box comes - and a ratio that no
    set of wheels can reach is said there in the warning colour. Two stages are for a ratio that is
    too high for one set: the carrier of the first carries the sun of the second and the two ratios
    multiply.

    The rest is what the gearbox has to connect to: how the input shaft is held in the sun, and
    whether the carrier leaves through the lid on a stub or takes a shaft with a flat. The values
    come from Settings and the new ones are remembered.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Planetary Gearbox"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=0.5, dec=1, suffix=" mm"):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(dec)
            sp.setSingleStep(step)
            sp.setSuffix(suffix)
            sp.setValue(float(value))
            return sp

        self.ratio = spin(planetary.RATIO_MIN, planetary.RATIO_MAX, s.planetary_ratio, 0.5, 2,
                          " : 1")
        self.ratio.setToolTip(tr("How many turns of the input make one turn of the output; what "
                                 "comes out is a whole number of teeth, so it can stand a little "
                                 "off what is asked"))
        self.stages = QComboBox()
        for n in planetary.STAGES:
            self.stages.addItem(trn("{n} stage", "{n} stages", n).format(n=n), n)
        self.stages.setCurrentIndex(max(0, self.stages.findData(int(s.planetary_stages))))
        self.stages.setToolTip(tr("Two stages reach a ratio that no single set of wheels can: the "
                                  "carrier of the first carries the sun of the second, and the two "
                                  "ratios multiply"))
        self.module = spin(planetary.MODULE_MIN, planetary.MODULE_MAX, s.planetary_module, 0.25, 2)
        self.module.setToolTip(tr("The pitch diameter per tooth; a small module is finer and "
                                  "prints smaller, a large one is stronger"))
        self.planets = QSpinBox()
        self.planets.setRange(planetary.PLANETS_MIN, planetary.PLANETS_MAX)
        self.planets.setValue(int(s.planetary_planets))
        self.planets.setToolTip(tr("How many planets share the load; they stand evenly round the "
                                   "sun, and not every ratio can be built with every number of them"))
        self.width = spin(planetary.WIDTH_MIN, planetary.WIDTH_MAX, s.planetary_width, 0.5)
        self.width.setToolTip(tr("How wide the teeth are, and with that how thick the gearbox can "
                                 "carry"))
        self.input = QComboBox()
        self.input.addItem(tr("Round shaft"), planetary.INPUT_ROUND)
        self.input.addItem(tr("Shaft with a flat"), planetary.INPUT_D_SHAFT)
        self.input.addItem(tr("NEMA 17 motor"), planetary.INPUT_MOTOR)
        self.input.setCurrentIndex(max(0, self.input.findData(str(s.planetary_input))))
        self.input.setToolTip(tr("How the sun is driven: a hole for a round shaft, a D-shaped hole "
                                 "for a shaft that is filed flat, or the face of a NEMA 17 motor "
                                 "that bolts to the sun"))
        self.shaft = spin(planetary.SHAFT_MIN, planetary.SHAFT_MAX, s.planetary_shaft, 0.5)
        self.shaft.setToolTip(tr("The diameter of the shaft that goes into the sun"))
        self.output = QComboBox()
        self.output.addItem(tr("Stub of {d:g} mm").format(d=planetary.STUB_D),
                            planetary.OUTPUT_STUB)
        self.output.addItem(tr("Bore of {d:g} mm with a flat").format(d=planetary.DSHAFT_D),
                            planetary.OUTPUT_D_BORE)
        self.output.setCurrentIndex(max(0, self.output.findData(str(s.planetary_output))))
        self.output.setToolTip(tr("How the output leaves through the lid: a stub that a coupling "
                                  "goes over, or a bore with a flat that a shaft is driven into"))
        self.info = QLabel()
        self.info.setWordWrap(True)
        lay.addRow(tr("Ratio"), self.ratio)
        lay.addRow(tr("Stages"), self.stages)
        lay.addRow(tr("Module"), self.module)
        lay.addRow(tr("Planets"), self.planets)
        lay.addRow(tr("Width"), self.width)
        lay.addRow(tr("Input"), self.input)
        lay.addRow(tr("Shaft"), self.shaft)
        lay.addRow(tr("Output"), self.output)
        lay.addRow(self.info)
        for w in (self.ratio, self.module, self.width, self.shaft, self.planets):
            w.valueChanged.connect(self._changed)
        for w in (self.stages, self.input, self.output):
            w.currentIndexChanged.connect(self._changed)
        self.bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.bb.accepted.connect(self.accept)
        self.bb.rejected.connect(self.reject)
        lay.addRow(self.bb)
        self._changed()

    def _changed(self, *_):
        """The wheels the search found, the size of the box and how far the ratio stands off what
        was asked; nothing here can be refused, because the search always finds the nearest set."""
        self.shaft.setEnabled(str(self.input.currentData()) != planetary.INPUT_MOTOR)
        asked = float(self.ratio.value())
        try:
            n = planetary.summary(**self.options())
        except ValueError as exc:
            self.info.setStyleSheet(f"color: {theme.color('warn')};")
            self.info.setText("<i>" + str(exc) + "</i>")
            self.bb.button(QDialogButtonBox.Ok).setEnabled(False)
            return
        self.bb.button(QDialogButtonBox.Ok).setEnabled(True)
        text = tr("{line} - {od} mm across the housing, {height} mm high").format(
            line=n["line"], od=f"{n['od']:.1f}", height=f"{n['height']:.1f}")
        far = abs(n["ratio"] - asked) > 0.05 * asked
        if far:
            text += " " + tr("No set of wheels reaches 1 : {asked} with these numbers; the "
                             "nearest that fits is 1 : {ratio}.").format(
                asked=f"{asked:g}", ratio=f"{n['ratio']:.3f}")
        self.info.setStyleSheet(f"color: {theme.color('warn')};" if far else "")
        self.info.setText("<i>" + text + "</i>")

    def options(self) -> dict:
        return {"ratio": round(self.ratio.value(), 6),
                "module": round(self.module.value(), 6),
                "planets": int(self.planets.value()),
                "stages": int(self.stages.currentData()),
                "width": round(self.width.value(), 6),
                "input": str(self.input.currentData()),
                "shaft": round(self.shaft.value(), 6),
                "output": str(self.output.currentData())}


class ToolInsertDialog(QDialog):
    """The "Tool Insert…" dialog: a bin or a drawer insert with a pocket for every tool.

    The outlines come from the place a cookie cutter takes them - the closed shapes that are
    selected on the worksheet, which can only be picked while there are some, or a drawing off your
    computer - and they are used as they were drawn: `scale` is what the drawing is traced at and
    1.0 is 1:1, because a pocket that has to hold a screwdriver of 120 mm is made 120 mm wide and
    is not scaled to the bed. The kind says whether the insert is a Gridfinity bin, with its
    columns, rows and height units, or a block for a drawer, with its length, width and height;
    what only one of them has is out of the way for the other.

    Under the fields the line says what the tools need and whether the insert has room for them: a
    group that does not fit is said there in the warning colour and takes OK away, because the way
    out of that is a bigger insert and not smaller tools. The values come from Settings and are
    remembered.
    """

    def __init__(self, win):
        super().__init__(win)
        s = win.settings
        self.setWindowTitle(tr("Tool insert"))
        lay = QFormLayout(self)

        def spin(lo, hi, value, step=1.0, decimals=1, suffix=" mm"):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(decimals)
            sp.setSingleStep(step)
            sp.setSuffix(suffix)
            sp.setValue(float(value))
            return sp

        def count(lo, hi, value, tip):
            sp = QSpinBox()
            sp.setRange(lo, hi)
            sp.setValue(int(value))
            sp.setToolTip(tip)
            return sp

        #: the closed shapes of the worksheet selection, as they stood when the dialog opened
        self.sheet_paths = tuple(p for p in win.sheet_view.selected_paths()
                                 if p.closed and len(p.pts) >= 3)
        self.source = QComboBox()
        for label, key in ((tr("Selected shapes on the worksheet"), "sheet"),
                           (tr("An SVG or DXF file"), "file")):
            self.source.addItem(label, key)
        self.source.setToolTip(tr("Where the outlines of the tools come from"))
        self._allow_source("sheet", bool(self.sheet_paths),
                           tr("Select one or more closed shapes on the worksheet first."))
        start = self.source.findData(str(s.tool_insert_source))
        if start < 0 or not self.source.model().item(start).isEnabled():
            start = self.source.findData(tool_insert.DEFAULT_SOURCE)
        self.source.setCurrentIndex(max(0, start))
        self.file = QLineEdit(str(s.tool_insert_file))
        self.file.setPlaceholderText(tr("An SVG or DXF file"))
        self.file.setToolTip(tr("The drawing the tools are traced from; every outer outline in it "
                                "is one pocket, and the holes within them are filled"))
        self.browse = QPushButton(tr("Browse…"))
        self.browse.setToolTip(tr("Look for the drawing on your computer"))
        self.browse.clicked.connect(self._browse)
        self.drawing_row = QWidget()
        row = QHBoxLayout(self.drawing_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.file)
        row.addWidget(self.browse)
        self.kind = QComboBox()
        self.kind.addItem(tr("Gridfinity bin"), "gridfinity")
        self.kind.addItem(tr("Drawer insert"), "drawer")
        self.kind.setCurrentIndex(max(0, self.kind.findData(str(s.tool_insert_kind))))
        self.kind.setToolTip(tr("What the insert is: a bin of the Gridfinity grid of 42 mm, which "
                                "stands on any baseplate and on each other, or a block that drops "
                                "into a drawer"))
        self.cols = count(gridfinity.COLS_MIN, gridfinity.COLS_MAX, s.tool_insert_cols,
                          tr("How many squares of 42 mm across the bin is"))
        self.rows = count(gridfinity.COLS_MIN, gridfinity.COLS_MAX, s.tool_insert_rows,
                          tr("How many squares of 42 mm deep the bin is"))
        self.units = count(gridfinity.UNITS_MIN, gridfinity.UNITS_MAX, s.tool_insert_units,
                           tr("How high the bin is in units of 7 mm, the foot included"))
        self.magnets = QCheckBox(tr("Magnet holes"))
        self.magnets.setChecked(bool(s.tool_insert_magnets))
        self.magnets.setToolTip(tr("Four pockets of 6.5 by 2.4 mm in the bottom of every foot, for "
                                   "magnets that hold the bin on a steel plate"))
        self.length = spin(drawer_organizer.LENGTH_MIN, drawer_organizer.LENGTH_MAX,
                           s.tool_insert_length, 5.0)
        self.length.setToolTip(tr("How long the block for the drawer is"))
        self.width = spin(drawer_organizer.WIDTH_MIN, drawer_organizer.WIDTH_MAX,
                          s.tool_insert_width, 5.0)
        self.width.setToolTip(tr("How wide the block for the drawer is"))
        self.height = spin(drawer_organizer.HEIGHT_MIN, drawer_organizer.HEIGHT_MAX,
                           s.tool_insert_height, 5.0)
        self.height.setToolTip(tr("How high the block for the drawer is; a pocket never comes "
                                  "within {floor:g} mm of the bottom of it".format(
                                      floor=tool_insert.FLOOR)))
        self.clearance = spin(tool_insert.CLEAR_MIN, tool_insert.CLEAR_MAX,
                              s.tool_insert_clearance, 0.1, 2)
        self.clearance.setToolTip(tr("The room every tool has around itself, so it drops into its "
                                     "pocket and comes out again without forcing"))
        self.depth = spin(tool_insert.DEPTH_MIN, tool_insert.DEPTH_MAX, s.tool_insert_depth)
        self.depth.setToolTip(tr("How deep the pockets reach down from the top: deep enough to "
                                 "hold the tool and shallow enough that the insert keeps its floor"))
        self.scale = spin(tool_insert.SCALE_MIN, tool_insert.SCALE_MAX, s.tool_insert_scale, 0.1,
                          2, "")
        self.scale.setToolTip(tr("What the drawing is traced at: 1 is a drawing at 1:1 and is used "
                                 "as it is, 0.5 makes the tools half as big and 2 twice as big"))
        self.notches = QCheckBox(tr("Finger notches"))
        self.notches.setChecked(bool(s.tool_insert_notches))
        self.notches.setToolTip(tr("A notch of 20 mm beside every tool, at the middle of its longer "
                                   "side, so you get a finger down beside it and lift it out"))
        self.info = QLabel()
        self.info.setWordWrap(True)
        lay.addRow(tr("Source"), self.source)
        lay.addRow(tr("Drawing file"), self.drawing_row)
        lay.addRow(tr("Kind"), self.kind)
        lay.addRow(tr("Columns"), self.cols)
        lay.addRow(tr("Rows"), self.rows)
        lay.addRow(tr("Height units"), self.units)
        lay.addRow("", self.magnets)
        lay.addRow(tr("Length"), self.length)
        lay.addRow(tr("Width"), self.width)
        lay.addRow(tr("Height"), self.height)
        lay.addRow(tr("Clearance"), self.clearance)
        lay.addRow(tr("Depth"), self.depth)
        lay.addRow(tr("Scale factor"), self.scale)
        lay.addRow("", self.notches)
        lay.addRow("", self.info)
        self.source.currentIndexChanged.connect(self._changed)
        self.kind.currentIndexChanged.connect(self._changed)
        for w in (self.cols, self.rows, self.units, self.length, self.width, self.height,
                  self.clearance, self.depth, self.scale):
            w.valueChanged.connect(self._changed)
        self.file.textChanged.connect(self._changed)
        self.magnets.toggled.connect(self._changed)
        self.notches.toggled.connect(self._changed)
        self.buttonBox = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttonBox.accepted.connect(self.accept)
        self.buttonBox.rejected.connect(self.reject)
        lay.addRow(self.buttonBox)
        self._changed()

    def _allow_source(self, key, allowed, why):
        """Grey out a source that has nothing to offer, and say why in the tooltip of its entry."""
        item = self.source.model().item(self.source.findData(key))
        item.setEnabled(bool(allowed))
        item.setToolTip("" if allowed else why)

    def _browse(self):
        """The two formats a drawing comes in, the same ones an import takes."""
        path, _filter = QFileDialog.getOpenFileName(
            self, tr("Drawing file"), os.path.dirname(self.file.text().strip()),
            tr("Vector drawings") + " (" + " ".join("*" + ext
                                                    for ext in vector_import.VECTOR_EXTENSIONS)
            + ")")
        if path:
            self.file.setText(path)

    def _note(self, text, bad):
        """A line under the fields: amber when something is off, plain when it is gone again."""
        self.info.setStyleSheet(f"color: {theme.color('warn')};" if bad else "")
        self.info.setText(text)

    def spec(self) -> tool_insert.Spec:
        """What the insert is made of now, as the core of the feature reads it."""
        return tool_insert.Spec(source=str(self.source.currentData()),
                                file=self.file.text().strip(), sheet=self.sheet_paths,
                                kind=str(self.kind.currentData()),
                                cols=int(self.cols.value()), rows=int(self.rows.value()),
                                units=int(self.units.value()),
                                length=round(self.length.value(), 6),
                                width=round(self.width.value(), 6),
                                height=round(self.height.value(), 6),
                                clearance=round(self.clearance.value(), 6),
                                depth=round(self.depth.value(), 6),
                                notches=bool(self.notches.isChecked()),
                                magnets=bool(self.magnets.isChecked()),
                                scale=round(self.scale.value(), 6))

    def _changed(self, *_):
        """The rows the kind needs, what the tools need and whether they fit, and OK when they do.

        A source with nothing closed in it - the worksheet selection gone again, a file that is not
        there - and a group of tools that does not fit in the insert are both said in the same line
        as the figures are, and both take OK away: there would be nothing to build.
        """
        spec = self.spec()
        grid = spec.kind == "gridfinity"
        self.layout().setRowVisible(self.drawing_row, spec.source == "file")
        for w in (self.cols, self.rows, self.units, self.magnets):
            self.layout().setRowVisible(w, grid)
        for w in (self.length, self.width, self.height):
            self.layout().setRowVisible(w, not grid)
        try:
            s = tool_insert.sizes(spec)
        except ValueError as exc:
            self._note(str(exc), True)
            self.buttonBox.button(QDialogButtonBox.Ok).setEnabled(False)
            return
        self._note(trn("{n} tool needs {x:.1f} by {y:.1f} mm and fits; the pocket is {d:.1f} mm "
                       "deep.",
                       "{n} tools need {x:.1f} by {y:.1f} mm and fit; the pockets are {d:.1f} mm "
                       "deep.",
                       s["tools"]).format(n=s["tools"], x=s["need_x"], y=s["need_y"],
                                          d=s["depth"]), False)
        self.buttonBox.button(QDialogButtonBox.Ok).setEnabled(True)

    def options(self) -> dict:
        """What was picked, together with the worksheet shapes the dialog was opened on."""
        spec = self.spec()
        return {"source": spec.source, "file": spec.file, "shapes": spec.sheet,
                "kind": spec.kind, "cols": spec.cols, "rows": spec.rows, "units": spec.units,
                "length": spec.length, "width": spec.width, "height": spec.height,
                "clearance": spec.clearance, "depth": spec.depth, "notches": spec.notches,
                "magnets": spec.magnets, "scale": spec.scale}
