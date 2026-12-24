"""The 3D printing side of the main window: the printed parts and the print tools of
Volura.

Step 2 of splitting `volura/app.py`: the methods that build or change a printed part moved
here verbatim, into a plain mixin that `MainWindow` inherits. The spur gear, the project
box, the knob, the standoff, the label plate, the 3D text, the cable clip, the solid tools
and the simplify, the mouse ears, the parts on the bed, the screw thread and the screw hole,
the clearance, the overhang, the calibration cube and the bridge test, the cut & join, the print
check and the help.

The methods that ask something with a message box or an input dialog stay in
`volura/app.py`, together with the actions that call all of this; the window still owns
everything, this module only holds the code. The list of the tools, the title of the print
check panel and the help text live here too, because the print check and the help show
them; the app imports them back.
"""
from __future__ import annotations

import os

import manifold3d as mf
import numpy as np
from PySide6.QtGui import QImage
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox,
                               QDoubleSpinBox, QFileDialog, QFontComboBox, QFormLayout,
                               QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton,
                               QSpinBox, QTextBrowser, QVBoxLayout)

from . import (background, bag_clip, ball_joint, battery_holder, bearing_block, bin_rack,
               bit_holder, bracket,
               braille,
               bridge_test, cabinet_hardware, cable_chain, cable_clip, cable_comb, cable_gland,
               cable_winder,
               calibration_cube, collisions,
               card_holder, coaster, cookie_cutter, desk_hook, door_wedge, drawer_organizer,
               enclosure, face_text, face_texture, fan_guard, fileio, filament_clip, first_layer_test,
               flow_rate_test, french_cleat, gears, gridfinity, grommet, hex_key_holder, hinge, hinge_place, hose_adapter,
               hose_clamp,
               joints, kaleidoscope, kicad_board, knob, label_plate, lamp_shade, lithophane, loft, max_speed_test, ops, paint_split,
               part_favourites, pegboard,
               pen_cup, phone_stand, planetary, plant_label, plant_pot, plates,
               pressure_advance_test,
               print_queue, pulley, qr, retraction_test, screw_jar, seam, snap_fit, soap_dish,
               slicer,
               spool_adapter, spring,
               standoff, storage_bin, stringing_test, temperature_tower, text3d, theme, threads,
               tie_mount, tool_insert, wall_hook, wind_meter, wrap_text)
from . import gcode_preview, gcode_thumbnail
from .print_preview import FILAMENT_STYLE, PrintPreviewDialog
from .app_dialogs import LatticeDialog, SeamDialog, SimplifyDialog
from .brep import Entities
from .i18n import tr, tr_noop, trn
from .inference import GeoCache
from .model import ROOT
from .part_dialogs import (BagClipDialog, BallJointDialog, BatteryHolderDialog, BearingBlockDialog,
                           BinRackDialog, BitHolderDialog, BrailleLabelDialog, BracketDialog,
                           CableChainDialog, CableClipDialog, CableCombDialog, CableGlandDialog,
                           CableWinderDialog,
                           CardHolderDialog, CoasterDialog, CookieCutterDialog, DeskHookDialog,
                           DoorWedgeDialog, DrawerOrganizerDialog, FaceTextDialog, FaceTextureDialog,
                           FanGuardDialog, FilamentClipDialog, FrenchCleatDialog, FunnelAdapterDialog,
                           GridfinityDialog, GrommetDialog, HexKeyHolderDialog,
                           HingeDialog, HingeOnFacesDialog, HoseAdapterDialog, HoseClampDialog, KaleidoscopeDialog,
                           KnobDialog,
                           LabelPlateDialog, LampShadeDialog,
                           LithophaneDialog, PegboardDialog, PenCupDialog, PhoneStandDialog,
                           PlanetaryGearboxDialog, PlantLabelDialog, PlantPotDialog,
                           ProjectBoxDialog, PulleyDialog,
                           QRCodeTagDialog, ScrewJarDialog,
                           SnapFitDialog, SoapDishDialog, SpoolAdapterDialog, SpringDialog,
                           StandoffDialog, StorageBinDialog,
                           Text3DDialog, TieMountDialog, ToolInsertDialog, WallHookDialog,
                           WindMeterDialog, WrapTextDialog)


TOOL_INFO = [
    # name, label (English, translated at use), icon, shortcut
    ("select", tr_noop("Select"), "select", "Space"),
    ("eraser", tr_noop("Eraser"), "eraser", "E"),
    ("paint", tr_noop("Paint Bucket"), "paint", "B"),
    ("line", tr_noop("Line"), "line", "L"),
    ("rectangle", tr_noop("Rectangle"), "rectangle", "R"),
    ("circle", tr_noop("Circle"), "circle", "C"),
    ("polygon", tr_noop("Polygon"), "polygon", None),
    ("text", tr_noop("3D Text"), "text", "Shift+T"),
    ("pushpull", tr_noop("Push/Pull"), "pushpull", "P"),
    ("offset", tr_noop("Offset"), "offset", "F"),
    ("move", tr_noop("Move"), "move", "M"),
    ("rotate", tr_noop("Rotate"), "rotate", "Q"),
    ("scale", tr_noop("Scale"), "scale", "S"),
    ("tape", tr_noop("Tape Measure"), "tape", "T"),
    ("orbit", tr_noop("Orbit"), "orbit", "O"),
    ("pan", tr_noop("Pan"), "pan", "H"),
    ("zoom", tr_noop("Zoom"), "zoom", "Z"),
]


PANEL_PRINT_CHECK = tr_noop("Print Check")


#: Help > Keyboard Shortcuts; {rows} are the tools with a shortcut, {mouse}, {eraser} and
#: {pushpull} say what the scheme that is on now does with those
HELP_HTML = tr_noop("""
<h2>Volura - how it works</h2>
<p>Volura works like SketchUp: draw a flat face and make a volume of it with <b>Push/Pull</b>.</p>
<ol>
<li>Draw edges with Line (L), Rectangle (R), Circle (C) or Polygon. A closed shape becomes a face.</li>
<li>Edges split each other, a line across a face splits the face; with the Eraser{eraser} you erase edges
(or parts of them) and faces are merged again.</li>
<li>Push/Pull{pushpull} works on every face or part of a face: up = add, down = recess or hole.
Type a distance and Enter; the direction follows your mouse.</li>
<li>Select a shape (triple-click) and make a <b>group</b> of it (G): every group is a separate
printable part with its own color. Double-click a group to edit it.</li>
<li><b>Multicolor</b>: hold <b>Alt</b> while pushing/pulling: inward makes an inlay (recess +
filling as a separate group), outward a separate part. Give it a color with the Paint Bucket (B) and
export as 3MF.</li>
</ol>
<h3>Keyboard shortcuts</h3>
<table cellpadding="3">{rows}
<tr><td><b>A</b></td><td>2 Point Arc (in Draw &gt; Arcs also Arc, 3 Point Arc and Pie)</td></tr>
<tr><td><b>Shift+Z</b></td><td>Zoom Extents</td></tr>
<tr><td><b>Middle mouse button</b></td><td>{mouse}. Scroll wheel: zoom</td></tr>
<tr><td><b>Arrow keys</b></td><td>Lock an axis (right = red/X, left = green/Y, up = blue/Z)</td></tr>
<tr><td><b>Shift</b> (hold)</td><td>Lock the current direction</td></tr>
<tr><td><b>Ctrl</b></td><td>Move/rotate: copy. Push/Pull: new start face</td></tr>
<tr><td><b>Alt</b></td><td>Push/Pull: separate part / inlay</td></tr>
<tr><td><b>G</b></td><td>Make a component or group of the selection</td></tr>
<tr><td><b>Esc</b></td><td>Cancel the current operation</td></tr>
<tr><td><b>Ctrl+Z / Ctrl+Y</b></td><td>Undo / redo</td></tr>
</table>
<h3>Measurements (bottom right)</h3>
<p>Just start typing during an operation. Examples: <code>25</code>, <code>2.5cm</code>,
<code>40;20</code> (rectangle), <code>64s</code> (segments), <code>10;0;5</code> (move),
<code>5x</code> or <code>/5</code> after a copy (array), <code>45</code> (degrees when rotating).</p>
""")


def lithophane_pixels(path) -> np.ndarray:
    """The brightness of every pixel of a picture: 0 for black, 1 for white, row 0 at the top.

    Qt reads every format a photo comes in and turns it into one byte per pixel, which is all a
    lithophane needs; the picture is only asked for again if the file is really there.
    """
    img = QImage(path)
    if img.isNull():
        raise ValueError(tr("the picture cannot be read"))
    gray = img.convertToFormat(QImage.Format_Grayscale8)
    rows = np.frombuffer(gray.constBits(), dtype=np.uint8,
                         count=gray.bytesPerLine() * gray.height())
    return rows.reshape(gray.height(), gray.bytesPerLine())[:, :gray.width()] / 255.0


class PrintMixin:
    """The 3D printing methods of `MainWindow`; the window itself lives in the app."""

    # ------------------------------------------------------------ spur gear
    def make_spur_gear_model(self, options):
        """The wheel as a printed part in the model: one undo step, standing on the bed.

        A wheel of many teeth is a contour of tens of thousands of points, so the section
        and the extrusion run in the background, like the clearance test, and the window
        keeps responding. The wheel stands on the bed and takes the middle of the free
        bed, or the free place 10 mm to the right of what is already in the model.
        """
        self.set_mode("3d")
        doc = self.doc
        teeth, module = int(options["teeth"]), float(options["module"])
        thickness = float(options["thickness"])
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the spur gear…"))
            loops = gears.spur_gear(teeth, module=module, pressure_angle=options["angle"],
                                    bore=options["bore"], backlash=options["backlash"])
            # the outline runs counter-clockwise and the bore clockwise: EvenOdd makes the
            # bore a hole, whatever the way round the two loops are
            sec = mf.CrossSection([np.ascontiguousarray(np.asarray(q, dtype=float))
                                   for q in loops], mf.FillRule.EvenOdd)
            m = mf.Manifold.extrude(sec, thickness)
            if m.status() != mf.Error.NoError or m.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            lo, hi = np.asarray(m.bounding_box()[:3]), np.asarray(m.bounding_box()[3:])
            mid = 0.5 * (lo + hi)
            x = 0.5 * bx if bb is None else float(bb[1][0]) + 10.0 + 0.5 * (hi[0] - lo[0])
            return m.translate((x - mid[0], 0.5 * by - mid[1], -lo[2]))

        def done(m):
            doc.checkpoint()                # one undo takes the wheel away again
            g = ops.group_from_manifold(doc, m, self.settings.current_color, tr("Spur Gear"))
            doc.set_selection([("g", g.id, g.id)])
            doc.notify()
            self.view.set_status(tr("Spur gear with {n} teeth added (pitch diameter {d} mm, "
                                    "{t} mm thick).")
                                 .format(n=teeth, d=f"{gears.pitch_diameter(teeth, module):.2f}",
                                         t=f"{thickness:.2f}"))

        def failed(exc):
            self.view.set_status(tr("Spur gear failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the spur gear…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ project box
    def project_box_dialog(self):
        """Tools > Print Tools > Project Box…: an enclosure with a lid that fits into it."""
        dlg = ProjectBoxDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.box3d_length = float(options["length"])
        self.settings.box3d_width = float(options["width"])
        self.settings.box3d_height = float(options["height"])
        self.settings.box3d_wall = float(options["wall"])
        self.settings.box3d_floor = float(options["floor"])
        self.settings.box3d_radius = float(options["radius"])
        self.settings.box3d_lid = float(options["lid"])
        self.settings.box3d_lip = float(options["lip"])
        self.settings.box3d_clearance = float(options["clearance"])
        self.settings.box3d_screws = str(options.get("screws", "") or "")
        self.settings.box3d_vents = int(options.get("vents", 0) or 0)
        self.settings.box3d_board = str(options.get("board", "") or "")
        self.settings.box3d_board_height = float(options.get("board_height", 5.0))
        self.settings.project_box_kicad = str(options.get("kicad", "") or "")
        self.settings.save()
        made = self.make_project_box_model(options)
        self.setFocus()
        return made

    def make_project_box_model(self, options):
        """The box and its lid as printed parts: one undo step, side by side on the bed.

        The two rounded contours and the booleans that make them run in the background, like
        the spur gear, so the window keeps responding on a big box. The pair takes the free
        place on the bed with the lid 10 mm to the right of the base; the lid is already
        flipped, so its flat top lies on the bed and its lip stands up in the air and
        neither part needs support.
        """
        self.set_mode("3d")
        doc = self.doc
        size = {k: float(options[k]) for k in ("length", "width", "height", "wall", "floor",
                                               "radius", "lid", "lip", "clearance")}
        screws = str(options.get("screws", "") or "")
        vents = int(options.get("vents", 0) or 0)
        board = str(options.get("board", "") or "")
        kicad = str(options.get("kicad", "") or "")
        board_height = float(options.get("board_height", 5.0))
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size
        gap = 10.0                                  # mm of bed between the two parts
        wide = size["length"] + 2.0 * size["wall"]  # the base and the lid are equally wide
        span = 2.0 * wide + gap

        def work(report):
            report(0.1, tr("Building the project box…"))
            # a KiCad board is read here, off the GUI thread, like the booleans that follow
            which = kicad_board.read_board(kicad) if kicad else board
            base, lid = enclosure.project_box(**size, screws=screws, vents=vents, board=which,
                                              board_height=board_height)
            for m in (base, lid):
                if m.status() != mf.Error.NoError or m.is_empty():
                    raise ValueError(tr("the result is not a valid volume"))
            # both parts are centred on the origin: put the pair in the free place on the bed
            x = 0.5 * bx if bb is None else float(bb[1][0]) + gap + 0.5 * span
            return (base.translate((x - 0.5 * span + 0.5 * wide, 0.5 * by, 0.0)),
                    lid.translate((x + 0.5 * span - 0.5 * wide, 0.5 * by, 0.0)))

        def done(parts):
            doc.checkpoint()                # one undo takes the box and the lid away
            color = self.settings.current_color
            new = [ops.group_from_manifold(doc, parts[0], color, tr("Box")),
                   ops.group_from_manifold(doc, parts[1], color, tr("Lid"))]
            doc.set_selection([("g", g.id, g.id) for g in new])
            doc.notify()
            self.view.set_status(tr("Project box {l} × {w} × {h} mm added (inside).")
                                 .format(l=f"{size['length']:g}", w=f"{size['width']:g}",
                                         h=f"{size['height']:g}"))

        def failed(exc):
            self.view.set_status(tr("Project box failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the project box…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ knob
    def knob_dialog(self):
        """Tools > Print Tools > Knob…: a thumb knob that turns on a bolt or a shaft."""
        dlg = KnobDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.knob_diameter = float(options["diameter"])
        self.settings.knob_height = float(options["height"])
        self.settings.knob_grip = str(options["grip"])
        self.settings.knob_lobes = int(options["lobes"])
        self.settings.knob_kind = str(options["kind"])
        self.settings.knob_bore = str(options["bore"])
        self.settings.knob_shaft_d = float(options["shaft_d"])
        self.settings.knob_flat = float(options["flat"])
        self.settings.knob_clearance = float(options["clearance"])
        self.settings.save()
        made = self.make_knob_model(options)
        self.setFocus()
        return made

    def make_knob_model(self, options):
        """The knob as a printed part: one undo step, standing on the bed next to the model.

        The rim is a contour of hundreds of points and the pocket is a boolean, so the knob
        is built in the background, like the spur gear, and the window keeps responding. The
        knob stands on the bed in the middle of the free bed, or on the free place 10 mm to
        the right of what is already in the model, so a second knob does not land in the
        first one.
        """
        self.set_mode("3d")
        doc = self.doc
        size = {k: options[k] for k in ("diameter", "height", "grip", "lobes", "kind",
                                        "bore", "shaft_d", "flat", "clearance")}
        diameter = float(options["diameter"])
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the knob…"))
            m = knob.knob(**size)
            if m.status() != mf.Error.NoError or m.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            lo, hi = np.asarray(m.bounding_box()[:3]), np.asarray(m.bounding_box()[3:])
            mid = 0.5 * (lo + hi)
            x = 0.5 * bx if bb is None else float(bb[1][0]) + 10.0 + 0.5 * (hi[0] - lo[0])
            return m.translate((x - mid[0], 0.5 * by - mid[1], -lo[2]))

        def done(m):
            doc.checkpoint()                # one undo takes the knob away again
            g = ops.group_from_manifold(doc, m, self.settings.current_color, tr("Knob"))
            doc.set_selection([("g", g.id, g.id)])
            doc.notify()
            self.view.set_status(tr("Knob of {d} mm added.").format(d=f"{diameter:g}"))

        def failed(exc):
            self.view.set_status(tr("Knob failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the knob…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ standoff
    def standoff_dialog(self):
        """Tools > Print Tools > Standoff…: a spacer that holds a PCB or a panel off a surface."""
        dlg = StandoffDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.standoff_height = float(options["height"])
        self.settings.standoff_outer = float(options["outer"])
        self.settings.standoff_shape = str(options["shape"])
        self.settings.standoff_kind = str(options["kind"])
        self.settings.standoff_bore = str(options["bore"])
        self.settings.standoff_count = int(options["count"])
        self.settings.standoff_clearance = float(options["clearance"])
        self.settings.save()
        made = self.make_standoff_model(options)
        self.setFocus()
        return made

    def make_standoff_model(self, options):
        """The standoffs as printed parts: one undo step, on the bed next to the model.

        A row is up to twelve bodies and every hole is a boolean, so the row is built in the
        background, like the knob, and the window keeps responding. It stands on the bed in the
        middle of the free bed, or on the free place 10 mm to the right of what is already in
        the model, so a second row does not land in the first one.
        """
        self.set_mode("3d")
        doc = self.doc
        size = {k: options[k] for k in ("height", "outer", "shape", "bore", "kind",
                                        "clearance", "count")}
        height, n = float(options["height"]), int(options["count"])
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the standoffs…"))
            m = standoff.standoff(**size)
            if m.status() != mf.Error.NoError or m.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            lo, hi = np.asarray(m.bounding_box()[:3]), np.asarray(m.bounding_box()[3:])
            mid = 0.5 * (lo + hi)
            x = 0.5 * bx if bb is None else float(bb[1][0]) + 10.0 + 0.5 * (hi[0] - lo[0])
            return m.translate((x - mid[0], 0.5 * by - mid[1], -lo[2]))

        def done(m):
            doc.checkpoint()                # one undo takes the standoffs away again
            g = ops.group_from_manifold(doc, m, self.settings.current_color, tr("Standoff"))
            doc.set_selection([("g", g.id, g.id)])
            doc.notify()
            self.view.set_status(trn("{n} standoff of {h} mm added.",
                                     "{n} standoffs of {h} mm added.", n)
                                 .format(n=n, h=f"{height:g}"))

        def failed(exc):
            self.view.set_status(tr("Standoff failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the standoffs…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ label plate
    def label_plate_dialog(self):
        """Tools > Print Tools > Label Plate…: a printable name tag or drawer label."""
        dlg = LabelPlateDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.label_text = str(options["text"]).strip()
        self.settings.label_height = float(options["height"])
        self.settings.label_thickness = float(options["thickness"])
        self.settings.label_relief = float(options["relief"])
        self.settings.label_mode = str(options["mode"])
        self.settings.label_margin = float(options["margin"])
        self.settings.label_radius = float(options["radius"])
        self.settings.label_hole = float(options["hole"])
        self.settings.save()
        made = self.make_label_plate_model(options)
        self.setFocus()
        return made

    def make_label_plate_model(self, options):
        """The label plate as a printed part: one undo step, on the bed next to the model.

        The text is hundreds of contours and the letters are a boolean with the plate, so the
        label is built in the background, like the standoffs, and the window keeps responding. It
        stands on the bed in the middle of the free bed, or on the free place 10 mm to the right
        of what is already in the model, so a second label does not land in the first one. The
        group is named after the first line of the text, because that is what the user typed.
        """
        self.set_mode("3d")
        doc = self.doc
        size = {k: options[k] for k in ("text", "height", "thickness", "relief", "mode",
                                        "margin", "radius", "hole")}
        name = str(options["text"]).split("\n")[0].strip() or tr("Label Plate")
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the label plate…"))
            m = label_plate.label_plate(**size)
            if m.status() != mf.Error.NoError or m.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            lo, hi = np.asarray(m.bounding_box()[:3]), np.asarray(m.bounding_box()[3:])
            mid = 0.5 * (lo + hi)
            x = 0.5 * bx if bb is None else float(bb[1][0]) + 10.0 + 0.5 * (hi[0] - lo[0])
            return m.translate((x - mid[0], 0.5 * by - mid[1], -lo[2]))

        def done(m):
            doc.checkpoint()                # one undo takes the label away again
            g = ops.group_from_manifold(doc, m, self.settings.current_color, name)
            doc.set_selection([("g", g.id, g.id)])
            doc.notify()
            self.view.set_status(tr("Label plate added."))

        def failed(exc):
            self.view.set_status(tr("Label plate failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the label plate…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ braille label
    def braille_label_dialog(self):
        """Draw > Parts > Home and Desk > Braille Label…: a label that is read with a fingertip."""
        dlg = BrailleLabelDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.braille_text = str(options["text"]).strip()
        self.settings.braille_margin = float(options["margin"])
        self.settings.braille_thickness = float(options["thickness"])
        self.settings.braille_radius = float(options["radius"])
        self.settings.braille_hole = float(options["hole"])
        self.settings.braille_letters = bool(options["letters"])
        self.settings.save()
        made = self.make_braille_label_model(options)
        self.setFocus()
        return made

    def make_braille_label_model(self, options):
        """The Braille label as a printed part: one undo step, on the bed next to the model.

        Every dot is a sphere cut on the plate and the letters above them are hundreds of
        contours, so the label is built in the background, like the label plate, and the window
        keeps responding. It stands on the bed in the middle of the free bed, or on the free
        place 10 mm to the right of what is already in the model, so a second label does not land
        in the first one. The group is named after the first line of the text, because that is
        what the user typed; the dots of a blind reader and the letters above it say the same.
        """
        self.set_mode("3d")
        doc = self.doc
        size = {k: options[k] for k in ("text", "margin", "thickness", "radius", "hole",
                                        "letters")}
        name = str(options["text"]).split("\n")[0].strip() or tr("Braille Label")
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the Braille label…"))
            m = braille.braille_label(**size)
            if m.status() != mf.Error.NoError or m.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            lo, hi = np.asarray(m.bounding_box()[:3]), np.asarray(m.bounding_box()[3:])
            mid = 0.5 * (lo + hi)
            x = 0.5 * bx if bb is None else float(bb[1][0]) + 10.0 + 0.5 * (hi[0] - lo[0])
            return m.translate((x - mid[0], 0.5 * by - mid[1], -lo[2]))

        def done(m):
            doc.checkpoint()                # one undo takes the label away again
            g = ops.group_from_manifold(doc, m, self.settings.current_color, name)
            doc.set_selection([("g", g.id, g.id)])
            doc.notify()
            self.view.set_status(tr("Braille label added."))

        def failed(exc):
            self.view.set_status(tr("Braille label failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the Braille label…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ QR code tag
    def qr_code_tag_dialog(self):
        """Draw > Parts > Home and Desk > QR Code Tag…: a tag that carries a link."""
        dlg = QRCodeTagDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.qr_text = str(options["text"])
        self.settings.qr_ecc = str(options["ecc"])
        self.settings.qr_module = float(options["module"])
        self.settings.qr_thickness = float(options["thickness"])
        self.settings.qr_relief = float(options["relief"])
        self.settings.qr_mode = str(options["mode"])
        self.settings.qr_quiet = int(options["quiet"])
        self.settings.qr_radius = float(options["radius"])
        self.settings.qr_hole = float(options["hole"])
        self.settings.qr_caption = str(options["caption"])
        self.settings.qr_plate_color = str(options["plate_color"])
        self.settings.qr_code_color = str(options["code_color"])
        self.settings.save()
        made = self.make_qr_tag_model(options)
        self.setFocus()
        return made

    def make_qr_tag_model(self, options):
        """The QR code tag as printed parts: one undo step, on the bed next to the model.

        A code is a few hundred rectangles and a boolean with the plate over all of them, so the
        tag is built in the background, like the label plate, and the window keeps responding. A
        raised code comes back as two parts and stands in the model as two groups - the plate and
        the code, each in the color it was picked in - because that is what a printer with two
        filaments wants; an engraved code is one part and one group. The whole tag is moved as one,
        so the code stays on the plate, and it is placed on the free place to the right of what is
        already in the model, so a second tag does not land in the first one. The groups keep the
        names the module gives them, because that is what the Materials panel shows.
        """
        self.set_mode("3d")
        doc = self.doc
        size = {k: options[k] for k in ("text", "ecc", "module", "thickness", "relief", "mode",
                                        "quiet", "radius", "hole", "caption")}
        colors = [str(options.get("plate_color") or self.settings.qr_plate_color),
                  str(options.get("code_color") or self.settings.qr_code_color)]
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the QR code tag…"))
            parts = qr.qr_tag(**size)
            built = []
            for _name, m in parts:
                if m.status() != mf.Error.NoError or m.is_empty():
                    raise ValueError(tr("the result is not a valid volume"))
                built.append(m)
            lo = np.min([np.asarray(m.bounding_box()[:3], dtype=float) for m in built], axis=0)
            hi = np.max([np.asarray(m.bounding_box()[3:], dtype=float) for m in built], axis=0)
            mid = 0.5 * (lo + hi)
            x = 0.5 * bx if bb is None else float(bb[1][0]) + 10.0 + 0.5 * (hi[0] - lo[0])
            return [(name, m.translate((x - mid[0], 0.5 * by - mid[1], -lo[2])))
                    for (name, _m), m in zip(parts, built)]

        def done(made):
            doc.checkpoint()                # one undo takes the tag and its code away again
            sel = []
            for (name, m), color in zip(made, colors):
                g = ops.group_from_manifold(doc, m, color, name)
                sel.append(("g", g.id, g.id))
            doc.set_selection(sel)
            doc.notify()
            self.view.set_status(tr("QR code tag added."))

        def failed(exc):
            self.view.set_status(tr("QR code tag failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the QR code tag…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ 3D text
    def text3d_dialog(self):
        """Draw > 3D Text…: a part that is made of letters."""
        dlg = Text3DDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.text3d_text = str(options["text"]).strip()
        self.settings.text3d_family = str(options["family"])
        self.settings.text3d_height = float(options["height"])
        self.settings.text3d_depth = float(options["depth"])
        self.settings.text3d_bold = bool(options["bold"])
        self.settings.text3d_align = str(options["align"])
        self.settings.text3d_path = str(options["path"])
        self.settings.text3d_radius = float(options["radius"])
        self.settings.text3d_inside = bool(options["inside"])
        self.settings.save()
        made = self.make_text3d_model(options)
        self.setFocus()
        return made

    def make_text3d_model(self, options):
        """The 3D text as a printed part: one undo step, on the bed next to the model.

        The letters are hundreds of contours and several lines are a block of them, so the text
        is built in the background, like the label plate, and the window keeps responding. It
        stands on the bed in the middle of the free bed, or on the free place 10 mm to the right
        of what is already in the model, so a second text does not land in the first one. The
        group is named after the first line of the text, because that is what the user typed. An
        arc is placed the same way: its letters are as far from the middle of the bed as the
        middle of the arc is, so a round text stands where the round lid it belongs to stands.
        """
        self.set_mode("3d")
        doc = self.doc
        size = {k: options[k] for k in ("text", "family", "height", "depth", "bold", "align")}
        # an arc is a choice a caller from before the arc does not name, so it starts as a line
        size["path"] = str(options.get("path", "straight"))
        size["radius"] = float(options.get("radius", text3d.RADIUS_START))
        size["inside"] = bool(options.get("inside", False))
        name = str(options["text"]).split("\n")[0].strip() or tr("3D Text")
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the 3D text…"))
            m = text3d.text3d(**size)
            if m.status() != mf.Error.NoError or m.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            lo, hi = np.asarray(m.bounding_box()[:3]), np.asarray(m.bounding_box()[3:])
            mid = 0.5 * (lo + hi)
            x = 0.5 * bx if bb is None else float(bb[1][0]) + 10.0 + 0.5 * (hi[0] - lo[0])
            return m.translate((x - mid[0], 0.5 * by - mid[1], -lo[2]))

        def done(m):
            doc.checkpoint()                # one undo takes the text away again
            g = ops.group_from_manifold(doc, m, self.settings.current_color, name)
            doc.set_selection([("g", g.id, g.id)])
            doc.notify()
            self.view.set_status(tr("3D text added."))

        def failed(exc):
            self.view.set_status(tr("3D text failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the 3D text…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ text or logo on a face
    def _face_text_face(self):
        """(group, fid) of the one flat face that is selected, or None.

        The shape goes on a face of a printed part, so exactly one face of one group has to be
        selected: the middle of that face and its reading direction are where the shape lands.
        Loose geometry has no part to carry it, and several faces would not say which one was
        meant. A face that is not flat is left out too: a shape cannot stand on a face that is not
        a plane, and a cylinder is a wall of facets, each of them tilted a little.
        """
        doc = self.doc
        faces = [(ctx, i) for k, ctx, i in doc.selection if k == "f"]
        if len(faces) != 1:
            return None
        ctx, fid = faces[0]
        g, ents = doc.group(ctx), doc.ents(ctx)
        if g is None or ents is None or fid not in ents.F:
            return None
        return (g, fid) if face_text.flat(ents, fid) else None

    def face_text_dialog(self):
        """Tools > Modify > Text or Logo on Face…: letters or a drawing raised or engraved on the
        flat face that is selected on a part."""
        face = self._face_text_face()
        if face is None:
            self.view.set_status(tr("First select one flat face of a part."))
            return None
        g, fid = face
        if g.locked:
            self.warn_locked()
            return None
        dlg = FaceTextDialog(self, g, fid)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        spec = dlg.spec()
        self.settings.face_text_source = spec.source
        self.settings.face_text_mode = spec.mode
        self.settings.face_text_file = spec.file
        self.settings.face_text_width = spec.width
        self.settings.face_text_relief = spec.relief
        self.settings.face_text_rotation = spec.rotation
        self.settings.face_text_offset_x = spec.offset_x
        self.settings.face_text_offset_y = spec.offset_y
        # what every part wears is the color of that part, so only a real choice is remembered
        self.settings.face_text_color = (
            "" if spec.color.lower() == str(g.color or "").lower() else spec.color)
        self.settings.text3d_text = str(spec.text).strip()
        self.settings.text3d_family = str(spec.family)
        self.settings.text3d_height = spec.height
        self.settings.text3d_bold = spec.bold
        self.settings.save()
        made = self._apply_face_text(g, fid, spec)
        self.setFocus()
        return made

    def _apply_face_text(self, g, fid, spec):
        """The new geometry of `g`, with the shape of `spec` on the face `fid`: one undo step.

        The part is a closed volume that is grown or cut, and letters are hundreds of contours, so
        this is work for the background like the screw hole does, and the window keeps responding.
        The name, the color and what the part remembers stay with it; the group is selected again
        afterwards, because the shape belongs to it now, and the faces of a raised shape wear the
        color that was picked for them while the faces of the part keep the color they had. A part
        that is not a closed volume, an
        engraving deeper than the part is thick under the face and a shape that would leave nothing
        of the part are refused here, in the words of the core, in the status bar.
        """
        doc = self.doc
        raised = spec.mode != "engraved"

        def work(report):
            report(0.1, tr("Building the shape…"))
            return face_text.change(g, fid, spec)

        def done(ents):
            doc.checkpoint()                # one undo takes the shape away again
            g.ents = ents
            doc.set_selection([("g", g.id, g.id)])
            doc.notify()
            self.view.set_status(
                tr("The shape is raised on {name}.").format(name=g.name) if raised
                else tr("The shape is engraved in {name}.").format(name=g.name))

        def failed(exc):
            self.view.set_status(tr("Text or logo on face failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the shape…"), on_done=done,
                       on_error=failed)
        return g

    # ------------------------------------------------------------ text on a curved face
    def _wrap_text_face(self):
        """(group, fid) of the one face on the side of a round part that is selected, or None.

        The text wraps around the side of a cylinder or a cone, so exactly one face of one group
        has to be selected and that face has to be a facet of a round surface: the walk across the
        soft edges says so, the fast check the action asks before it lets the dialog open. Loose
        geometry has no part to carry it, several faces would not say which one was meant, and a
        flat face is no side of a round part.
        """
        doc = self.doc
        faces = [(ctx, i) for k, ctx, i in doc.selection if k == "f"]
        if len(faces) != 1:
            return None
        ctx, fid = faces[0]
        g, ents = doc.group(ctx), doc.ents(ctx)
        if g is None or ents is None or fid not in ents.F:
            return None
        return (g, fid) if wrap_text.curved(ents, fid) else None

    def wrap_text_dialog(self):
        """Tools > Modify > Text on Curved Face…: letters or the closed shapes of the worksheet
        wrapped around the side of a cylinder or a cone of a part."""
        face = self._wrap_text_face()
        if face is None:
            self.view.set_status(tr("First select one face on the side of a cylinder or cone."))
            return None
        g, fid = face
        if g.locked:
            self.warn_locked()
            return None
        dlg = WrapTextDialog(self, g, fid)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        spec = dlg.spec()
        self.settings.wrap_text_source = spec.source
        self.settings.wrap_text_mode = spec.mode
        self.settings.wrap_text_depth = spec.depth
        self.settings.wrap_text_angle = spec.angle
        self.settings.wrap_text_offset = spec.offset
        # what every part wears is the color of that part, so only a real choice is remembered
        self.settings.wrap_text_color = (
            "" if spec.color.lower() == str(g.color or "").lower() else spec.color)
        self.settings.text3d_text = str(spec.text).strip()
        self.settings.text3d_family = str(spec.family)
        self.settings.text3d_height = spec.height
        self.settings.text3d_bold = spec.bold
        self.settings.save()
        made = self._apply_wrap_text(g, fid, spec)
        self.setFocus()
        return made

    def _apply_wrap_text(self, g, fid, spec):
        """The new geometry of `g`, with the text of `spec` wrapped around the side `fid` is on:
        one undo step.

        The part is a closed volume that is grown or cut, and letters are hundreds of contours
        that have to be refined and warped onto the surface, so this is work for the background
        like the text on a face does, and the window keeps responding. The name, the color and
        what the part remembers stay with it; the group is selected again afterwards, because the
        text belongs to it now, and the faces of raised text wear the color that was picked for
        them while the faces of the part keep the color they had. Text that does not fit on the
        side and a text that would leave nothing of the part are refused here, in the words of the
        core, in the status bar.
        """
        doc = self.doc
        raised = spec.mode != "cut"

        def work(report):
            report(0.1, tr("Building the shape…"))
            return wrap_text.wrapped(g, fid, spec)

        def done(ents):
            doc.checkpoint()                # one undo takes the text away again
            g.ents = ents
            doc.set_selection([("g", g.id, g.id)])
            doc.notify()
            self.view.set_status(
                tr("The text is raised on {name}.").format(name=g.name) if raised
                else tr("The text is engraved in {name}.").format(name=g.name))

        def failed(exc):
            self.view.set_status(tr("Text on curved face failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the shape…"), on_done=done,
                       on_error=failed)
        return g

    def _update_wrap_text_action(self):
        """Text on Curved Face only when exactly one face on the side of a round part is
        selected, the way the command itself asks for it when it runs."""
        try:
            self.a_wrap_text.setEnabled(self._wrap_text_face() is not None)
        except AttributeError:
            pass                      # the action is not built yet while the window starts

    # ------------------------------------------------------------ texture on a face
    def _update_face_texture_action(self):
        """Texture on Face only when exactly one flat face of one part is selected, the way the
        command itself asks for it when it runs."""
        try:
            self.a_face_texture.setEnabled(self._face_text_face() is not None)
        except AttributeError:
            pass                      # the action is not built yet while the window starts

    def face_texture_dialog(self):
        """Tools > Modify > Texture on Face…: knurling, ribs or dimples cut into the flat face
        that is selected on a part, or raised on it."""
        face = self._face_text_face()
        if face is None:
            self.view.set_status(tr("First select one flat face of a part."))
            return None
        g, fid = face
        if g.locked:
            self.warn_locked()
            return None
        dlg = FaceTextureDialog(self, g, fid)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        spec = dlg.spec()
        self.settings.face_texture_pattern = spec.pattern
        self.settings.face_texture_pitch = spec.pitch
        self.settings.face_texture_depth = spec.depth
        self.settings.face_texture_angle = spec.angle
        self.settings.face_texture_margin = spec.margin
        self.settings.face_texture_mode = spec.mode
        self.settings.save()
        made = self._apply_face_texture(g, fid, spec)
        self.setFocus()
        return made

    def _apply_face_texture(self, g, fid, spec):
        """The new geometry of `g`, with the texture of `spec` on the face `fid`: one undo step.

        The part is a closed volume that is cut or grown, and a knurl is thousands of grooves, so
        this is work for the background like the face text does, and the window keeps responding.
        The name, the color and what the part remembers stay with it; the group is selected again
        afterwards, because the texture belongs to it now, and the faces of the part keep the
        color they had - a painted face included - while the new faces of a groove or a dimple
        wear the color of the part. A part that is not a closed volume and a texture that would
        leave nothing of the part are refused here, in the words of the core, in the status bar.
        """
        doc = self.doc
        cut = spec.mode == "cut"

        def work(report):
            report(0.1, tr("Building the texture…"))
            return face_texture.textured(g, fid, spec)

        def done(ents):
            doc.checkpoint()                # one undo takes the texture away again
            g.ents = ents
            doc.set_selection([("g", g.id, g.id)])
            doc.notify()
            self.view.set_status(
                tr("The texture is cut in {name}.").format(name=g.name) if cut
                else tr("The texture stands on {name}.").format(name=g.name))

        def failed(exc):
            self.view.set_status(tr("Texture on face failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the texture…"), on_done=done,
                       on_error=failed)
        return g

    # ------------------------------------------------------------ the Z seam of one part
    def _seam_group(self):
        """The part Tools > Seam Position… works on, or None.

        That is the one part that is selected: a whole group, or - when a face is selected instead -
        the group that face belongs to. Several parts do not say which one the seam was meant for,
        and loose geometry has no part to carry a seam."""
        doc = self.doc
        groups = doc.selected_groups()
        if len(groups) == 1:
            return groups[0]
        faces = [(ctx, i) for k, ctx, i in doc.selection if k == "f"]
        if len(faces) == 1 and not groups:
            return doc.group(faces[0][0])
        return None

    def _seam_point(self, g):
        """The point the selected face of `g` asks for as its seam, or None.

        One side face of the part has to be selected for a seam at a point; a face that is not a
        side - a lid or a floor - is no wall to run a seam up, and stays None."""
        doc = self.doc
        ents = doc.ents(g.id)
        if ents is None:
            return None
        faces = [(ctx, i) for k, ctx, i in doc.selection
                 if k == "f" and ctx == g.id and i in ents.F]
        if len(faces) != 1:
            return None
        try:
            return seam.point_from_face(ents, faces[0][1])
        except ValueError:
            return None

    def _update_seam_action(self):
        """Seam Position only when one part is selected, the way the command itself asks for it
        when it runs."""
        try:
            self.a_seam.setEnabled(self._seam_group() is not None)
        except AttributeError:
            pass                      # the action is not built yet while the window starts

    def seam_position_dialog(self):
        """Tools > Seam Position…: where the Z seam of the selected part sits, on its own."""
        g = self._seam_group()
        if g is None:
            self.view.set_status(tr("First select one part."))
            return None
        if g.locked:
            self.warn_locked()
            return None
        dlg = SeamDialog(self, seam.seam_of(g)[0], self._seam_point(g))
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        self._apply_seam(g, dlg.picked_mode(), dlg.picked_point())
        return g

    def _apply_seam(self, g, mode, point):
        """The seam of `g` becomes `mode`, `point` (mm, model XY) for a seam at the selected face:
        one undo step, and the marker in the view follows (see `viewport._draw_seams`)."""
        doc = self.doc
        group = doc.group(g.id)
        if group is None:                 # the part is gone; the panel refreshes anyway
            return
        doc.checkpoint()
        seam.set_seam(group, mode, point)
        doc.notify()
        self.view.update()              # the seam marker in the view follows
        self.view.set_status(tr("Seam of {name}: {where}.").format(
            name=group.name, where=tr(seam.label_of(mode))))

    # ------------------------------------------------------------ cable clip
    def cable_clip_dialog(self):
        """Tools > Print Tools > Cable Clip…: a clip that holds a cable against a wall or a desk."""
        dlg = CableClipDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.clip_cable_d = float(options["cable_d"])
        self.settings.clip_width = float(options["width"])
        self.settings.clip_wall = float(options["wall"])
        self.settings.clip_opening = float(options["opening"])
        self.settings.clip_base = float(options["base"])
        self.settings.clip_bore = str(options["bore"])
        self.settings.clip_count = int(options["count"])
        self.settings.save()
        made = self.make_cable_clip_model(options)
        self.setFocus()
        return made

    def make_cable_clip_model(self, options):
        """The cable clips as printed parts: one undo step, on the bed next to the model.

        A row is up to twelve clips and the mouth and the screw hole are booleans, so the row is
        built in the background, like the standoffs, and the window keeps responding. It stands on
        the bed in the middle of the free bed, or on the free place 10 mm to the right of what is
        already in the model, so a second row does not land in the first one.
        """
        self.set_mode("3d")
        doc = self.doc
        size = {k: options[k] for k in ("cable_d", "width", "wall", "opening", "base", "bore",
                                        "count")}
        cable_d, n = float(options["cable_d"]), int(options["count"])
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the cable clips…"))
            m = cable_clip.cable_clip(**size)
            if m.status() != mf.Error.NoError or m.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            lo, hi = np.asarray(m.bounding_box()[:3]), np.asarray(m.bounding_box()[3:])
            mid = 0.5 * (lo + hi)
            x = 0.5 * bx if bb is None else float(bb[1][0]) + 10.0 + 0.5 * (hi[0] - lo[0])
            return m.translate((x - mid[0], 0.5 * by - mid[1], -lo[2]))

        def done(m):
            doc.checkpoint()                # one undo takes the clips away again
            g = ops.group_from_manifold(doc, m, self.settings.current_color, tr("Cable clip"))
            doc.set_selection([("g", g.id, g.id)])
            doc.notify()
            self.view.set_status(trn("{n} cable clip for {d} mm cable added.",
                                     "{n} cable clips for {d} mm cable added.", n)
                                 .format(n=n, d=f"{cable_d:g}"))

        def failed(exc):
            self.view.set_status(tr("Cable clip failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the cable clips…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ print-in-place hinge
    def hinge_dialog(self):
        """Draw > Parts > Mechanical > Print-in-Place Hinge…: a hinge that prints as one piece and
           turns."""
        dlg = HingeDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.hinge_length = float(options["length"])
        self.settings.hinge_width = float(options["width"])
        self.settings.hinge_thickness = float(options["thickness"])
        self.settings.hinge_knuckles = int(options["knuckles"])
        self.settings.hinge_clearance = float(options["clearance"])
        self.settings.hinge_pin_d = float(options["pin_d"])
        self.settings.save()
        made = self.make_hinge_model(options)
        self.setFocus()
        return made

    def make_hinge_model(self, options):
        """The hinge as a printed part: one undo step, on the bed next to the model.

        The knuckles and the hole in them are a dozen booleans, so the hinge is built in the
        background, like the cable clips, and the window keeps responding. It lies flat on the bed
        in the middle of the free bed, or on the free place 10 mm to the right of what is already
        in the model, so a second hinge does not land in the first one.
        """
        self.set_mode("3d")
        doc = self.doc
        size = {k: options[k] for k in ("length", "width", "thickness", "knuckles", "clearance",
                                        "pin_d")}
        length = float(options["length"])
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the hinge…"))
            m = hinge.hinge(**size)
            if m.status() != mf.Error.NoError or m.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            lo, hi = np.asarray(m.bounding_box()[:3]), np.asarray(m.bounding_box()[3:])
            mid = 0.5 * (lo + hi)
            x = 0.5 * bx if bb is None else float(bb[1][0]) + 10.0 + 0.5 * (hi[0] - lo[0])
            return m.translate((x - mid[0], 0.5 * by - mid[1], -lo[2]))

        def done(m):
            doc.checkpoint()                # one undo takes the hinge away again
            g = ops.group_from_manifold(doc, m, self.settings.current_color,
                                        tr("Print-in-place hinge"))
            doc.set_selection([("g", g.id, g.id)])
            doc.notify()
            self.view.set_status(tr("Print-in-place hinge of {l} mm added.").format(
                l=f"{length:g}"))

        def failed(exc):
            self.view.set_status(tr("Print-in-place hinge failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the hinge…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ cabinet hardware on the bed
    def make_cabinet_hardware(self, options):
        """The corner protectors, the feet and the handle cups of a cabinet: printed parts on
        the free bed.

        `options` carries the counts and the sizes - ``corners`` and ``feet`` (0 to 8 each) and
        ``cups`` (0 to 4), ``edge`` and ``wall`` for the corner protectors, ``foot_d`` and
        ``foot_h`` for the feet, ``cup_w``, ``cup_h`` and ``cup_d`` for the handle cups, which
        take their wall from ``wall``, ``grille`` with ``grille_w``, ``grille_h``, ``grille_bar``
        and ``grille_t`` for the pieces of a grille frame, and ``name``, the name of the cabinet
        they belong to.
        Every part is built once in the background, like the hinge, and laid out on the free bed
        10 mm to the right of what is already in the model, 5 mm apart, wrapping into a new row
        when the bed width is reached, each standing on `z = 0`. Parts that do not fit are left
        out and the status says so. The parts that fit come in as one group per part kind, inside
        one checkpoint, so one undo takes all of them away again.
        """
        self.set_mode("3d")
        doc = self.doc
        name = str(options.get("name") or tr("Speaker Cabinet"))
        n_corners = min(8, max(0, int(options.get("corners") or 0)))
        n_feet = min(8, max(0, int(options.get("feet") or 0)))
        n_cups = min(4, max(0, int(options.get("cups") or 0)))
        n_grille = min(1, max(0, int(options.get("grille") or 0)))
        grille_w = float(options.get("grille_w") or 0.0)
        grille_h = float(options.get("grille_h") or 0.0)
        if n_grille and (grille_w <= 0.0 or grille_h <= 0.0):
            n_grille = 0                     # no cabinet to size the frame to
        grille_bar = float(options.get("grille_bar", 20.0))
        grille_t = float(options.get("grille_t", 8.0))
        if not n_corners and not n_feet and not n_cups and not n_grille:
            self.view.set_status(tr("There are no corner protectors or feet to print."))
            return None
        edge = float(options.get("edge", 40.0))
        wall = float(options.get("wall", 3.0))
        foot_d = float(options.get("foot_d", 40.0))
        foot_h = float(options.get("foot_h", 12.0))
        cup_w = float(options.get("cup_w", 120.0))
        cup_h = float(options.get("cup_h", 80.0))
        cup_d = float(options.get("cup_d", 40.0))
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size
        gap = 5.0
        x_start = 0.0 if bb is None else min(float(bx), float(bb[1][0]) + 10.0)

        def work(report):
            kinds = []
            if n_corners:
                report(0.1, tr("Building the corner protectors…"))
                m = cabinet_hardware.corner(edge_mm=edge, wall=wall)
                if m.status() != mf.Error.NoError or m.is_empty():
                    raise ValueError(tr("the result is not a valid volume"))
                kinds.append(("{n} corner protector", "{n} corner protectors",
                              "{name} corner protector", "{name} corner protectors",
                              [m] * n_corners))
            if n_feet:
                report(0.3, tr("Building the feet…"))
                m = cabinet_hardware.foot(diameter=foot_d, height=foot_h)
                if m.status() != mf.Error.NoError or m.is_empty():
                    raise ValueError(tr("the result is not a valid volume"))
                kinds.append(("{n} foot", "{n} feet", "{name} foot", "{name} feet",
                              [m] * n_feet))
            if n_cups:
                report(0.5, tr("Building the handle cups…"))
                m = cabinet_hardware.handle_cup(width=cup_w, height=cup_h, depth=cup_d,
                                                wall=wall)
                if m.status() != mf.Error.NoError or m.is_empty():
                    raise ValueError(tr("the result is not a valid volume"))
                kinds.append(("{n} handle cup", "{n} handle cups",
                              "{name} handle cup", "{name} handle cups",
                              [m] * n_cups))
            if n_grille:
                report(0.6, tr("Building the grille frame…"))
                pieces = cabinet_hardware.grille_frame(grille_w, grille_h, bar=grille_bar,
                                                       thickness=grille_t, bed=(bx, by))
                for _name, m in pieces:
                    if m.status() != mf.Error.NoError or m.is_empty():
                        raise ValueError(tr("the result is not a valid volume"))
                kinds.append(("{n} grille frame piece", "{n} grille frame pieces",
                              "{name} grille frame", "{name} grille frame",
                              [m for _name, m in pieces]))
            placed, skipped = [], 0
            x, y, row_h = x_start, 0.0, 0.0
            total = sum(len(solids) for _one, _many, _g1, _g2, solids in kinds)
            made = 0
            for one, many, g_one, g_many, solids in kinds:
                for m in solids:
                    made += 1
                    report(0.5 + 0.4 * made / max(1, total), tr("Laying the parts out…"))
                    b = np.asarray(m.bounding_box(), dtype=float)
                    lo, hi = b[:3], b[3:]
                    w, d = float(hi[0] - lo[0]), float(hi[1] - lo[1])
                    if x > x_start and x + w > bx:
                        # the row is full: the next part starts a new one
                        x, y, row_h = x_start, y + row_h + gap, 0.0
                    if x + w > bx or y + d > by:
                        skipped += 1
                        continue
                    placed.append((one, m.translate((x - float(lo[0]), y - float(lo[1]),
                                                    -float(lo[2])))))
                    x += w + gap
                    row_h = max(row_h, d)
            return kinds, placed, skipped

        def done(result):
            kinds, placed, skipped = result
            n_asked = sum(len(solids) for _one, _many, _g1, _g2, solids in kinds)
            if not placed:
                self.view.set_status(trn(
                    "{n} part did not fit on the bed; nothing was added.",
                    "{n} parts did not fit on the bed; nothing was added.",
                    n_asked).format(n=n_asked))
                return
            doc.checkpoint()                # one undo takes all the hardware away again
            groups = []
            for one, many, g_one, g_many, _solids in kinds:
                mans = [man for lab, man in placed if lab == one]
                if not mans:
                    continue
                m = mans[0]
                for man in mans[1:]:
                    m = m + man
                g = ops.group_from_manifold(doc, m, self.settings.current_color,
                                            trn(g_one, g_many, len(mans)).format(name=name))
                groups.append((one, many, len(mans), g))
            doc.set_selection([("g", g.id, g.id) for _one, _many, _n, g in groups])
            doc.notify()
            bits = [trn(one, many, n).format(n=n) for one, many, n, _g in groups]
            if len(bits) > 3:
                text = tr("{a} and {b} added.").format(a=", ".join(bits[:-1]), b=bits[-1])
            elif len(bits) > 2:
                text = tr("{a}, {b} and {c} added.").format(a=bits[0], b=bits[1], c=bits[2])
            elif len(bits) > 1:
                text = tr("{a} and {b} added.").format(a=bits[0], b=bits[1])
            else:
                text = tr("{a} added.").format(a=bits[0])
            if skipped:
                text += " " + trn("{n} part did not fit on the bed and was left out.",
                                  "{n} parts did not fit on the bed and were left out.",
                                  skipped).format(n=skipped)
            self.view.set_status(text)

        def failed(exc):
            self.view.set_status(tr("Cabinet hardware failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the cabinet hardware…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ hinge on two faces
    def _hinge_on_faces_target(self):
        """(group, fid, group, fid, frame) of two selected faces of two parts, or None.

        The selection is read again every time, so a part that moved while the dialog stood open is
        not hinged where it used to be. The frame is read from the model, but no volume is made
        here: a big part is only asked whether it is closed when the work runs in the background."""
        doc = self.doc
        items = self._selected_faces()
        if len(items) != 2:
            return None
        groups = []
        for ctx, fid in items:
            g = doc.group(ctx)
            if g is None or not g.visible:
                return None
            groups.append((g, fid))
        (ga, fa), (gb, fb) = groups
        if ga.id == gb.id:
            return None
        try:
            face_a = hinge_place.face_of(ga.ents, fa, ga.id)
            face_b = hinge_place.face_of(gb.ents, fb, gb.id)
            frame = hinge_place.hinge_frame(face_a, face_b)
        except ValueError:
            return None
        return ga, fa, gb, fb, frame

    def hinge_on_faces_dialog(self):
        """Draw > Parts > Mechanical > Hinge on Two Faces…: a print-in-place hinge between two
           selected faces, fused into the parts they belong to."""
        target = self._hinge_on_faces_target()
        if target is None:
            self.view.set_status(tr("Select two faces of two parts to hinge together."))
            HingeOnFacesDialog(self).exec()
            self.setFocus()
            return None
        ga, _fa, gb, _fb, frame = target
        if ga.locked or gb.locked:
            self.warn_locked()
            return None
        dlg = HingeOnFacesDialog(self, frame)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.hinge_length = float(options["length"])
        self.settings.hinge_width = float(options["width"])
        self.settings.hinge_thickness = float(options["thickness"])
        self.settings.hinge_knuckles = int(options["knuckles"])
        self.settings.hinge_clearance = float(options["clearance"])
        self.settings.hinge_pin_d = float(options["pin_d"])
        self.settings.hinge_face_offset = float(options["offset"])
        self.settings.hinge_face_count = int(options["count"])
        self.settings.save()
        made = self.apply_hinge_on_faces(options)
        self.setFocus()
        return made

    def apply_hinge_on_faces(self, options):
        """Fuse the two halves of the placed hinge into the two groups: one undo step.

        Two parts closed and the booleans round the hinge are work of a second, so it runs in the
        background, like the loose hinge. The parts are read again here: a part that is not closed,
        or a hinge whose halves end up standing in one another, fails before the model is touched.
        """
        self.set_mode("3d")
        target = self._hinge_on_faces_target()
        if target is None:
            self.view.set_status(tr("Select two faces of two parts to hinge together."))
            return False
        ga, fa, gb, fb, _frame = target
        if ga.locked or gb.locked:
            self.warn_locked()
            return False
        doc = self.doc
        size = {k: options[k] for k in ("length", "width", "thickness", "knuckles",
                                        "clearance", "pin_d", "offset", "count")}

        def work(report):
            report(0.1, tr("Placing the hinge…"))
            m_a = ops.closed_manifold(ga)
            m_b = ops.closed_manifold(gb)
            face_a = hinge_place.face_of(ga.ents, fa, ga.id)
            face_b = hinge_place.face_of(gb.ents, fb, gb.id)
            frame = hinge_place.hinge_frame(face_a, face_b)
            report(0.35, tr("Building the hinge…"))
            sol_a, sol_b, cut_a, cut_b = hinge_place.placed_hinge(frame, **size)
            new_a = ops.union_all([m_a - cut_a, sol_a])
            new_b = ops.union_all([m_b - cut_b, sol_b])
            for new in (new_a, new_b):
                if new.status() != mf.Error.NoError or new.is_empty():
                    raise ValueError(tr("the result is not a valid volume"))
            report(0.8, tr("Checking the parts…"))
            if mf.Manifold.batch_boolean([new_a, new_b],
                                         mf.OpType.Intersect).volume() > collisions.MIN_VOLUME:
                raise ValueError(tr("the two parts stand in one another"))
            return new_a, new_b, frame

        def done(result):
            new_a, new_b, frame = result
            doc.checkpoint()                # one undo takes the hinge out of both parts again
            doc.replace_group_ents(ga.id, Entities.from_manifold(new_a))
            doc.replace_group_ents(gb.id, Entities.from_manifold(new_b))
            doc.set_selection([("g", ga.id, ga.id), ("g", gb.id, gb.id)])
            doc.notify()
            msg = tr("Hinge placed between {a} and {b}.").format(a=ga.name, b=gb.name)
            if abs(frame.turn[0] - frame.turn[1]) < 1e-6:
                msg += " " + tr("The faces lie in one plane: the hinge opens to the side of its "
                                "leaves, like the lid of a box, until the leaves meet.")
            self.view.set_status(msg)

        def failed(exc):
            self.view.set_status(tr("Hinge on two faces failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Placing the hinge…"), on_done=done,
                       on_error=failed)
        return True

    # ------------------------------------------------------------ print-in-place ball joint
    def ball_joint_dialog(self):
        """Draw > Parts > Mechanical > Print-in-Place Ball Joint…: a ball in its socket that prints
           in one piece and turns as soon as it is off the bed."""
        dlg = BallJointDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.ball_joint_ball = float(options["ball_d"])
        self.settings.ball_joint_clearance = float(options["clearance"])
        self.settings.ball_joint_stem = float(options["stem_d"])
        self.settings.ball_joint_swing = float(options["swing"])
        self.settings.ball_joint_wall = float(options["wall"])
        self.settings.ball_joint_base = float(options["base"])
        self.settings.ball_joint_stem_len = float(options["stem_len"])
        self.settings.ball_joint_grip = int(options["grip"])
        self.settings.save()
        made = self.make_ball_joint_model(options)
        self.setFocus()
        return made

    def make_ball_joint_model(self, options):
        """The socket and the ball with its stem as printed parts: one undo step, on the bed next to
        the model.

        The seat, the neck and the relief are booleans around a sphere, so the joint is built in the
        background, like the hinge, and the window keeps responding. The two parts come back where
        they print — the ball in its seat, both standing on the bed — and are moved over the bed
        together, so the ball still fits its socket after it is broken off its foot. Socket and ball
        are two groups, so one of them can be given another colour.
        """
        self.set_mode("3d")
        doc = self.doc
        size = {k: options[k] for k in ("ball_d", "clearance", "stem_d", "swing", "wall", "base",
                                        "stem_len", "grip")}
        ball = float(options["ball_d"])
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the ball joint…"))
            socket, moving = ball_joint.ball_joint(**size)
            for m in (socket, moving):
                if m.status() != mf.Error.NoError or m.is_empty():
                    raise ValueError(tr("the result is not a valid volume"))
            both = socket + moving
            lo, hi = np.asarray(both.bounding_box()[:3]), np.asarray(both.bounding_box()[3:])
            mid = 0.5 * (lo + hi)
            x = 0.5 * bx if bb is None else float(bb[1][0]) + 10.0 + 0.5 * (hi[0] - lo[0])
            step = (x - mid[0], 0.5 * by - mid[1], -lo[2])
            return socket.translate(step), moving.translate(step)

        def done(parts):
            doc.checkpoint()                # one undo takes the socket and the ball away
            color = self.settings.current_color
            new = [ops.group_from_manifold(doc, parts[0], color, tr("Ball socket")),
                   ops.group_from_manifold(doc, parts[1], color, tr("Ball and stem"))]
            doc.set_selection([("g", g.id, g.id) for g in new])
            doc.notify()
            self.view.set_status(tr("Print-in-place ball joint with a ball of {mm} mm added.")
                                 .format(mm=f"{ball:g}"))

        def failed(exc):
            self.view.set_status(tr("Ball joint failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the ball joint…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ timing pulley and belt idler
    def pulley_dialog(self):
        """Draw > Parts > Mechanical > Timing Pulley…: a wheel a toothed belt runs in, or the smooth
           wheel it runs over."""
        dlg = PulleyDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        for key in ("idler", "profile", "teeth", "width", "clearance", "flanges", "flange", "hub",
                    "hub_d", "hub_h", "bore", "flat", "nut", "bearing"):
            setattr(self.settings, "pulley_" + key, options[key])
        self.settings.save()
        made = self.make_pulley_model(options)
        self.setFocus()
        return made

    def make_pulley_model(self, options):
        """The pulley or the idler on the bed as it prints: one undo step, next to the model.

        The grooves of a wheel and the slot that captures the nut of the set screw are booleans, and
        a wheel of a hundred and twenty teeth takes a moment, so the part is built in the
        background, like the hinge. It comes back standing on the collar that is on the bed with its
        hub in the air, and is named for what it was asked to be: a toothed wheel is a timing
        pulley, a smooth one a belt idler.
        """
        self.set_mode("3d")
        doc = self.doc
        wheel = not options["idler"]
        size = {k: options[k] for k in ("profile", "teeth", "width", "clearance", "flanges",
                                        "flange", "hub", "hub_d", "hub_h", "bore", "flat", "nut",
                                        "bearing")}
        keys = ("profile", "teeth", "clearance", "width", "flanges", "flange", "hub", "hub_d",
                "hub_h", "bore", "flat", "nut") if wheel else \
            ("profile", "teeth", "width", "flange", "bore", "flat", "bearing")
        if wheel:
            build, name = tr("Building the timing pulley…"), tr("Timing pulley")
            added = tr("Timing pulley of {z} teeth added.").format(z=options["teeth"])
            failed = tr("Timing pulley failed: {error}")
        else:
            build, name = tr("Building the belt idler…"), tr("Belt idler")
            added = tr("Belt idler of {z} teeth added.").format(z=options["teeth"])
            failed = tr("Belt idler failed: {error}")
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, build)
            m = (pulley.timing_pulley(**{k: size[k] for k in keys}) if wheel else
                 pulley.idler(**{k: size[k] for k in keys}))
            if m.status() != mf.Error.NoError or m.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            lo, hi = np.asarray(m.bounding_box()[:3]), np.asarray(m.bounding_box()[3:])
            mid = 0.5 * (lo + hi)
            x = 0.5 * bx if bb is None else float(bb[1][0]) + 10.0 + 0.5 * (hi[0] - lo[0])
            return m.translate((x - mid[0], 0.5 * by - mid[1], -lo[2]))

        def done(m):
            doc.checkpoint()                # one undo takes the wheel away again
            g = ops.group_from_manifold(doc, m, self.settings.current_color, name)
            doc.set_selection([("g", g.id, g.id)])
            doc.notify()
            self.view.set_status(added)

        def gone(exc):
            self.view.set_status(failed.format(error=exc))

        background.run(self, work, text=build, on_done=done, on_error=gone)

    # ------------------------------------------------------------ cable gland
    def cable_gland_dialog(self):
        """Draw > Parts > Cables > Cable Gland…: a gland that leads a cable through a wall."""
        dlg = CableGlandDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        for key in ("cable", "wall", "size", "seal", "squeeze", "fingers"):
            setattr(self.settings, "cable_gland_" + key, options[key])
        self.settings.save()
        made = self.make_cable_gland_model(options)
        self.setFocus()
        return made

    def make_cable_gland_model(self, options):
        """The four parts of a gland on the bed as they print: one undo step, next to the model.

        The two threads, the slots of the fingers and the funnel inside the cap are booleans, so the
        gland is built in the background, like the pulley. The parts come back side by side and each
        stands on the face it prints on: the body on its hexagon with its threads up, the cap on its
        dome with its mouth in the air, the seal on the end that goes in first and the nut on the face
        that is printed last. They keep the names of what they are, so the seal is not printed in the
        wrong material, and the hole to drill in the wall is said with them.
        """
        self.set_mode("3d")
        doc = self.doc
        size = {k: options[k] for k in ("cable", "wall", "size", "seal", "squeeze", "fingers")}
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the cable gland…"))
            parts = cable_gland.cable_gland(**size)
            for _name, m in parts:
                if m.status() != mf.Error.NoError or m.is_empty():
                    raise ValueError(tr("the result is not a valid volume"))
            boxes = [np.asarray(m.bounding_box(), dtype=float) for _name, m in parts]
            left, right = min(b[0] for b in boxes), max(b[3] for b in boxes)
            if float(right - left) > bx - 2.0 * cable_gland.BED_GAP:
                raise ValueError(tr("the parts of the gland are too wide for this bed"))
            x = (0.5 * bx - 0.5 * (right + left)) if bb is None else float(bb[1][0]) + 10.0 - left
            return [(name, m.translate((x, 0.5 * by, 0.0))) for name, m in parts]

        def done(parts):
            doc.checkpoint()                # one undo takes the whole gland away again
            color = self.settings.current_color
            groups = [ops.group_from_manifold(doc, m, color, name) for name, m in parts]
            doc.set_selection([("g", g.id, g.id) for g in groups])
            doc.notify()
            self.view.set_status(tr("Cable gland added: {drill}").format(
                drill=cable_gland.drill_text(cable_gland.sizes(**size)["major"])))

        def failed(exc):
            self.view.set_status(tr("Cable gland failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the cable gland…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ planetary gearbox
    def planetary_gearbox_dialog(self):
        """Draw > Parts > Mechanical > Planetary Gearbox…: a sun, its planets and a ring."""
        dlg = PlanetaryGearboxDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        for key in ("ratio", "stages", "module", "planets", "width", "input", "shaft", "output"):
            setattr(self.settings, "planetary_" + key, options[key])
        self.settings.save()
        made = self.make_planetary_gearbox_model(options)
        self.setFocus()
        return made

    def make_planetary_gearbox_model(self, options):
        """The parts of a gearbox in rows on the bed: one undo step, next to the model.

        The ring is cut out of its own band and the bores of the sun and the planets are turned out
        of the wheels, so the gearbox is built in the background, like the pulley and the gland. The
        parts come back as they print, each on the face it prints on - the ring on its flange, the
        sun on its face or its motor plate, the planets on a face, the carrier on the tips of its
        pins and the lid on its plate - in as many rows as the bed needs, and they keep the name of
        what they are, so the carrier is not mistaken for the lid on the bed. The ratio that comes
        out of the whole teeth is said with them, because that is what the user asked for.
        """
        self.set_mode("3d")
        doc = self.doc
        size = {k: options[k] for k in ("ratio", "stages", "module", "planets", "width", "input",
                                        "shaft", "output")}
        bb = doc.model_bbox()
        bx, _by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the planetary gearbox…"))
            made = planetary.gearbox_parts(**size)
            for _name, m in made:
                if m.status() != mf.Error.NoError or m.is_empty():
                    raise ValueError(tr("the result is not a valid volume"))
            parts = planetary.on_bed(made, self.settings.bed_size)
            boxes = [np.asarray(m.bounding_box(), dtype=float) for _name, m in parts]
            left, right = min(b[0] for b in boxes), max(b[3] for b in boxes)
            shift = 0.0 if bb is None else float(bb[1][0]) + 10.0 - left
            if shift > 0.0:
                if right + shift > bx - planetary.BED_GAP:
                    raise ValueError(tr("there is no room left on this bed next to the model"))
                parts = [(name, m.translate((shift, 0.0, 0.0))) for name, m in parts]
            return parts

        def done(parts):
            doc.checkpoint()                # one undo takes the whole gearbox away again
            color = self.settings.current_color
            groups = [ops.group_from_manifold(doc, m, color, name) for name, m in parts]
            doc.set_selection([("g", g.id, g.id) for g in groups])
            doc.notify()
            n = planetary.summary(**size)
            self.view.set_status(tr("Planetary gearbox added: 1 : {ratio}, {parts} parts").format(
                ratio=f"{n['ratio']:.3f}", parts=len(parts)))

        def failed(exc):
            self.view.set_status(tr("Planetary gearbox failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the planetary gearbox…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ snap-fit clip
    def snap_fit_dialog(self):
        """Draw > Parts > Mechanical > Snap-Fit Clip…: a hook and a catch that click together."""
        dlg = SnapFitDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.snap_material = str(options["material"])
        self.settings.snap_length = float(options["L"])
        self.settings.snap_thickness = float(options["t"])
        self.settings.snap_width = float(options["w"])
        self.settings.snap_undercut = float(options["undercut"])
        self.settings.snap_releasable = bool(options["releasable"])
        self.settings.save()
        made = self.make_snap_fit_model(options)
        self.setFocus()
        return made

    def make_snap_fit_model(self, options):
        """The snap-fit clip as a printed part: one undo step, on the bed next to the model.

        The slot in the catch is a boolean and the beam is a slender profile, so the clip is
        built in the background, like the cable clips, and the window keeps responding. It stands
        on the bed in the middle of the free bed, or on the free place 10 mm to the right of what
        is already in the model, so a second clip does not land in the first one. The room on the
        slot is the clearance of the screw holes, the one this printer already proved.
        """
        self.set_mode("3d")
        doc = self.doc
        size = {k: options[k] for k in ("material", "L", "t", "w", "undercut", "releasable")}
        size["clearance"] = self.settings.screw_hole_clearance
        material, length = str(options["material"]), float(options["L"])
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the snap-fit clip…"))
            m = snap_fit.snap_fit_clip(**size)
            if m.status() != mf.Error.NoError or m.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            lo, hi = np.asarray(m.bounding_box()[:3]), np.asarray(m.bounding_box()[3:])
            mid = 0.5 * (lo + hi)
            x = 0.5 * bx if bb is None else float(bb[1][0]) + 10.0 + 0.5 * (hi[0] - lo[0])
            return m.translate((x - mid[0], 0.5 * by - mid[1], -lo[2]))

        def done(m):
            doc.checkpoint()                # one undo takes the clip away again
            g = ops.group_from_manifold(doc, m, self.settings.current_color, tr("Snap-fit clip"))
            doc.set_selection([("g", g.id, g.id)])
            doc.notify()
            self.view.set_status(tr("Snap-fit clip added: hook of {l} mm for {mat}.")
                                 .format(l=f"{length:g}", mat=material))

        def failed(exc):
            self.view.set_status(tr("Snap-fit clip failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the snap-fit clip…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ spring
    def spring_dialog(self):
        """Draw > Parts > Mechanical > Spring…: a zigzag spring, or a spiral one with a D bore."""
        dlg = SpringDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        for key in ("kind", "material", "folds", "length", "thickness", "gap", "height", "hole",
                    "turns", "inner", "bore", "lug"):
            setattr(self.settings, "spring_" + key, options[key])
        self.settings.save()
        made = self.make_spring_model(options)
        self.setFocus()
        return made

    def make_spring_model(self, options):
        """The spring on the bed as it prints: one undo step, next to the model.

        The joints of a zigzag and the turns of a spiral are booleans, and a coil of fifteen turns is
        built from many small prisms, so the part is built in the background, like the pulley. It is
        centred on the middle of the free bed, or ten millimetres to the right of what is already
        there, and it comes back lying flat on the bed at the height the strip was asked for.
        """
        self.set_mode("3d")
        doc = self.doc
        kind = str(options["kind"])
        zigzag = kind == "zigzag"
        size = dict(options)
        if zigzag:
            name = tr("Zigzag spring")
            build = tr("Building the zigzag spring…")
            added = tr("Zigzag spring of {n} beams added.").format(n=int(options["folds"]))
            failed = tr("Zigzag spring failed: {error}")
        else:
            name = tr("Spiral spring")
            build = tr("Building the spiral spring…")
            added = tr("Spiral spring of {z} turns added.").format(z=int(options["turns"]))
            failed = tr("Spiral spring failed: {error}")
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, build)
            m = spring.spring(**size)
            if m.status() != mf.Error.NoError or m.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            lo, hi = np.asarray(m.bounding_box()[:3]), np.asarray(m.bounding_box()[3:])
            mid = 0.5 * (lo + hi)
            x = 0.5 * bx if bb is None else float(bb[1][0]) + 10.0 + 0.5 * (hi[0] - lo[0])
            return m.translate((x - mid[0], 0.5 * by - mid[1], -lo[2]))

        def done(m):
            doc.checkpoint()                # one undo takes the spring away again
            g = ops.group_from_manifold(doc, m, self.settings.current_color, name)
            doc.set_selection([("g", g.id, g.id)])
            doc.notify()
            self.view.set_status(added)

        def gone(exc):
            self.view.set_status(failed.format(error=exc))

        background.run(self, work, text=build, on_done=done, on_error=gone)

    # ------------------------------------------------------------ battery holder
    def battery_holder_dialog(self):
        """Draw > Parts > Storage > Battery Holder…: a block that keeps round cells side by side."""
        dlg = BatteryHolderDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.battery_cell = str(options["cell"])
        self.settings.battery_count = int(options["count"])
        self.settings.battery_wall = float(options["wall"])
        self.settings.battery_clearance = float(options["clearance"])
        self.settings.battery_grip = float(options["grip"])
        self.settings.battery_screw = str(options["screw"])
        self.settings.save()
        made = self.make_battery_holder_model(options)
        self.setFocus()
        return made

    def make_battery_holder_model(self, options):
        """The holder as a printed part: one undo step, on the bed next to the model.

        The cradles, the contact slots and the mounting holes are a dozen booleans, so the holder is
        built in the background, like the hinge, and the window keeps responding. It stands on the
        bed in the middle of the free bed, or on the free place 10 mm to the right of what is
        already in the model, so a second holder does not land in the first one.
        """
        self.set_mode("3d")
        doc = self.doc
        size = {k: options[k] for k in ("cell", "count", "wall", "clearance", "grip", "screw")}
        cell, n = str(options["cell"]), int(options["count"])
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the battery holder…"))
            m = battery_holder.battery_holder(**size)
            if m.status() != mf.Error.NoError or m.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            lo, hi = np.asarray(m.bounding_box()[:3]), np.asarray(m.bounding_box()[3:])
            mid = 0.5 * (lo + hi)
            x = 0.5 * bx if bb is None else float(bb[1][0]) + 10.0 + 0.5 * (hi[0] - lo[0])
            return m.translate((x - mid[0], 0.5 * by - mid[1], -lo[2]))

        def done(m):
            doc.checkpoint()                # one undo takes the holder away again
            g = ops.group_from_manifold(doc, m, self.settings.current_color, tr("Battery holder"))
            doc.set_selection([("g", g.id, g.id)])
            doc.notify()
            self.view.set_status(trn("{n} cell holder for {cell} added.",
                                     "Holder for {n} {cell} cells added.", n)
                                 .format(n=n, cell=cell))

        def failed(exc):
            self.view.set_status(tr("Battery holder failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the battery holder…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ storage bin
    def storage_bin_dialog(self):
        """Draw > Parts > Storage > Storage Bin…: an open-top box with compartments and a label
           ledge."""
        dlg = StorageBinDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.bin_length = float(options["length"])
        self.settings.bin_width = float(options["width"])
        self.settings.bin_height = float(options["height"])
        self.settings.bin_wall = float(options["wall"])
        self.settings.bin_floor = float(options["floor"])
        self.settings.bin_radius = float(options["radius"])
        self.settings.bin_cols = int(options["cols"])
        self.settings.bin_rows = int(options["rows"])
        self.settings.bin_label = bool(options["label"])
        self.settings.bin_hanger = bool(options.get("hanger", False))
        self.settings.bin_stack = bool(options.get("stack", False))
        self.settings.bin_scoop = bool(options.get("scoop", False))
        self.settings.bin_label_text = str(options.get("label_text", ""))
        self.settings.save()
        made = self.make_storage_bin_model(options)
        self.setFocus()
        return made

    def make_storage_bin_model(self, options):
        """The bin as a printed part: one undo step, on the bed next to the model.

        The cavity, the dividers and the ledge are a handful of booleans, so the bin is built in
        the background, like the holder, and the window keeps responding. It stands in the middle
        of the free bed, or on the free place 10 mm to the right of what is already in the model,
        so a second bin does not land in the first one.
        """
        self.set_mode("3d")
        doc = self.doc
        size = {k: options[k] for k in ("length", "width", "height", "wall", "floor", "radius",
                                        "cols", "rows", "label")}
        size["hanger"] = bool(options.get("hanger", False))
        size["stack"] = bool(options.get("stack", False))
        size["scoop"] = bool(options.get("scoop", False))
        text = str(options.get("label_text", "") or "").strip() if size["label"] else ""
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the storage bin…"))
            m = storage_bin.storage_bin(**size)
            if m.status() != mf.Error.NoError or m.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            lo, hi = np.asarray(m.bounding_box()[:3]), np.asarray(m.bounding_box()[3:])
            mid = 0.5 * (lo + hi)
            x = 0.5 * bx if bb is None else float(bb[1][0]) + 10.0 + 0.5 * (hi[0] - lo[0])
            m = m.translate((x - mid[0], 0.5 * by - mid[1], -lo[2]))
            if not text:
                return m, None
            # the label lies on the bed in front of the bin, along its length
            report(0.7, tr("Building the label…"))
            label = storage_bin.bin_label(text, **{k: size[k] for k in (
                "length", "width", "height", "wall", "floor", "radius", "scoop", "stack")})
            b = np.asarray(m.bounding_box(), dtype=float)
            c = np.asarray(label.bounding_box(), dtype=float)
            return m, label.translate((0.5 * (b[0] + b[3]) - 0.5 * (c[0] + c[3]),
                                       b[1] - 10.0 - c[4], -c[2]))

        def done(made):
            m, label = made
            doc.checkpoint()                # one undo takes the bin (and its label) away again
            g = ops.group_from_manifold(doc, m, self.settings.current_color, tr("Storage bin"))
            sel = [("g", g.id, g.id)]
            if label is not None:
                lg = ops.group_from_manifold(doc, label, self.settings.current_color, tr("Label"))
                sel.append(("g", lg.id, lg.id))
            doc.set_selection(sel)
            doc.notify()
            self.view.set_status(tr("Storage bin added.") if label is None
                                 else tr("Storage bin and its label added."))

        def failed(exc):
            self.view.set_status(tr("Storage bin failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the storage bin…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ pegboard
    def pegboard_dialog(self):
        """Draw > Parts > Storage > Pegboard…: the board, or a hook, a shelf or a tool holder for
           it."""
        dlg = PegboardDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        for key in ("kind", "width", "reach", "board", "size", "cols", "rows", "standoff"):
            setattr(self.settings, "peg_" + key, options[key])
        self.settings.save()
        made = self.make_pegboard_model(options)
        self.setFocus()
        return made

    def make_pegboard_model(self, options):
        """The part as printed - on its side, or a board face down: one undo step, next to the
        model."""
        self.set_mode("3d")
        doc = self.doc
        size = {k: options[k] for k in ("kind", "width", "reach", "board", "size", "cols", "rows",
                                        "standoff") if k in options}
        name = tr("Pegboard") if options["kind"] == "board" else tr("Pegboard hook")
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the pegboard part…"))
            m = pegboard.pegboard_part(**size)
            if m.status() != mf.Error.NoError or m.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            lo, hi = np.asarray(m.bounding_box()[:3]), np.asarray(m.bounding_box()[3:])
            mid = 0.5 * (lo + hi)
            x = 0.5 * bx if bb is None else float(bb[1][0]) + 10.0 + 0.5 * (hi[0] - lo[0])
            return m.translate((x - mid[0], 0.5 * by - mid[1], -lo[2]))

        def done(m):
            doc.checkpoint()                # one undo takes the part away again
            g = ops.group_from_manifold(doc, m, self.settings.current_color, name)
            doc.set_selection([("g", g.id, g.id)])
            doc.notify()
            self.view.set_status(tr("Pegboard part added."))

        def failed(exc):
            self.view.set_status(tr("Pegboard part failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the pegboard part…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ fan guard
    def fan_guard_dialog(self):
        """Draw > Parts > Mechanical > Fan Guard…: a grille for a square fan."""
        dlg = FanGuardDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.fan_size = options["fan"]
        for key in ("pattern", "thickness", "bar", "gap"):
            setattr(self.settings, "fan_" + key, options[key])
        self.settings.save()
        made = self.make_fan_guard_model(options)
        self.setFocus()
        return made

    def make_fan_guard_model(self, options):
        """The guard lying flat as it prints: one undo step, next to the model."""
        self.set_mode("3d")
        doc = self.doc
        size = {k: options[k] for k in ("fan", "pattern", "thickness", "bar", "gap")}
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the fan guard…"))
            m = fan_guard.fan_guard(**size)
            if m.status() != mf.Error.NoError or m.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            lo, hi = np.asarray(m.bounding_box()[:3]), np.asarray(m.bounding_box()[3:])
            mid = 0.5 * (lo + hi)
            x = 0.5 * bx if bb is None else float(bb[1][0]) + 10.0 + 0.5 * (hi[0] - lo[0])
            return m.translate((x - mid[0], 0.5 * by - mid[1], -lo[2]))

        def done(m):
            doc.checkpoint()                # one undo takes the guard away again
            g = ops.group_from_manifold(doc, m, self.settings.current_color, tr("Fan guard"))
            doc.set_selection([("g", g.id, g.id)])
            doc.notify()
            self.view.set_status(tr("Fan guard added."))

        def failed(exc):
            self.view.set_status(tr("Fan guard failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the fan guard…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ desk grommet
    def grommet_dialog(self):
        """Draw > Parts > Mechanical > Desk Grommet…: a cable pass-through for a hole in a desk
           top."""
        dlg = GrommetDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        for key in ("hole", "desk", "flange", "wall", "slot", "lid"):
            setattr(self.settings, "grommet_" + key, options[key])
        self.settings.save()
        made = self.make_grommet_model(options)
        self.setFocus()
        return made

    def make_grommet_model(self, options):
        """The grommet with its lid on the bed as it prints: one undo step, next to the model."""
        self.set_mode("3d")
        doc = self.doc
        size = {k: options[k] for k in ("hole", "desk", "flange", "wall", "slot", "lid")}
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the desk grommet…"))
            m = grommet.grommet(**size)
            if m.status() != mf.Error.NoError or m.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            lo, hi = np.asarray(m.bounding_box()[:3]), np.asarray(m.bounding_box()[3:])
            mid = 0.5 * (lo + hi)
            x = 0.5 * bx if bb is None else float(bb[1][0]) + 10.0 + 0.5 * (hi[0] - lo[0])
            return m.translate((x - mid[0], 0.5 * by - mid[1], -lo[2]))

        def done(m):
            doc.checkpoint()                # one undo takes the grommet away again
            g = ops.group_from_manifold(doc, m, self.settings.current_color, tr("Desk grommet"))
            doc.set_selection([("g", g.id, g.id)])
            doc.notify()
            self.view.set_status(tr("Desk grommet added."))

        def failed(exc):
            self.view.set_status(tr("Desk grommet failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the desk grommet…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ corner bracket
    def bracket_dialog(self):
        """Draw > Parts > Mechanical > Corner Bracket…: an L-shaped angle bracket with screw
           holes."""
        dlg = BracketDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        for key in ("leg_a", "leg_b", "width", "thickness", "holes", "screw", "countersink",
                    "gussets", "fillet"):
            setattr(self.settings, "bracket_" + key, options[key])
        self.settings.save()
        made = self.make_bracket_model(options)
        self.setFocus()
        return made

    def make_bracket_model(self, options):
        """The bracket on the bed as it prints: one undo step, next to the model."""
        self.set_mode("3d")
        doc = self.doc
        size = {k: options[k] for k in ("leg_a", "leg_b", "width", "thickness", "holes", "screw",
                                        "countersink", "gussets", "fillet")}
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the corner bracket…"))
            m = bracket.bracket(**size)
            if m.status() != mf.Error.NoError or m.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            lo, hi = np.asarray(m.bounding_box()[:3]), np.asarray(m.bounding_box()[3:])
            mid = 0.5 * (lo + hi)
            x = 0.5 * bx if bb is None else float(bb[1][0]) + 10.0 + 0.5 * (hi[0] - lo[0])
            return m.translate((x - mid[0], 0.5 * by - mid[1], -lo[2]))

        def done(m):
            doc.checkpoint()                # one undo takes the bracket away again
            g = ops.group_from_manifold(doc, m, self.settings.current_color, tr("Corner bracket"))
            doc.set_selection([("g", g.id, g.id)])
            doc.notify()
            self.view.set_status(tr("Corner bracket added."))

        def failed(exc):
            self.view.set_status(tr("Corner bracket failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the corner bracket…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ slicing
    def plate_bed(self):
        """The size of one bed, which is also the size of one plate (Preferences > Print)."""
        return tuple(self.settings.bed_size)

    def slice_dialog(self):
        """File > Slice…: slice the printable parts with CuraEngine, preview it, save the G-code.

        A model that stands over more than one bed slices ONE plate: the one the Print tab shows,
        and the dialog says which plate that is and how many there are. The parts of that plate go
        to the slicer as if they stood on the real bed, so the G-code of plate 3 is exactly what
        the same parts would give on plate 1 (see `volura.plates`).
        """
        from . import slice_dialog as sd
        engine, resources = slicer.find_engine(), slicer.find_resources()
        if not engine or not resources:
            QMessageBox.information(self, tr("Slice"), tr(
                "The slicer is not part of this copy of Volura. The downloads on the releases "
                "page include it."))
            return
        problem = slicer.engine_problem(engine)
        if problem:
            QMessageBox.warning(self, tr("Slice"), tr("The slicer does not start on this "
                                                      "computer:\n{problem}").format(problem=problem))
            return
        only = bool(self.doc.selected_groups())
        bed = self.plate_bed()
        used = plates.plates_used(self.doc, bed)
        want = self.current_plate() if self.current_plate() in used else plates.FIRST
        # reading the profiles the first time takes a while; after that they are kept
        reading = (tr("Preparing…") if sd.is_loaded(resources) else
                   tr("Reading the printer profiles… The first time this can take a few minutes."))

        def prepare(report):
            report(0.0, reading)
            lib = sd.library(resources)
            report(0.6, tr("Reading the colours of the model…"))
            # every plate gets its own list now, so the dialog can still pick another one
            return (lib,
                    {p: ops.parts(self.doc, only_selected=only, plate=p, bed=bed) for p in used},
                    {p: ops.role_parts(self.doc, only_selected=only, plate=p, bed=bed)
                     for p in used})

        def prepared(result):
            lib, parts_by_plate, roles_by_plate = result
            part_list = self._validated_parts(parts_by_plate[want])
            if part_list is None:
                return
            role_list = roles_by_plate[want]
            # a support volume that is no closed volume blocks nothing and becomes no support, so it
            # is said before the slice instead of quietly doing nothing in the corner of the bed
            broken = [p.name for p in role_list if p.manifold is None]
            if broken:
                text = trn("This support volume is no closed volume:\n\n{volumes}\n\nIt blocks no "
                           "support and becomes no support of its own. Slice without it?",
                           "These support volumes are no closed volumes:\n\n{volumes}\n\nThey block "
                           "no support and become no support of their own. Slice without them?",
                           len(broken)).format(volumes="\n".join(f"• {n}" for n in broken))
                if QMessageBox.question(self, tr("Slice"), text,
                                        QMessageBox.Yes | QMessageBox.No, QMessageBox.No) \
                        != QMessageBox.Yes:
                    self.setFocus()
                    return
            dlg = sd.SliceDialog(self, lib, fileio.model_colors(
                [one for lst in parts_by_plate.values() for one in lst], self.doc.materials),
                len(part_list), slice_plates=used, slice_plate=want)
            if dlg.exec() != QDialog.Accepted:
                self.setFocus()
                if dlg.went_3mf:
                    self.export_3mf()
                return
            if dlg.printer is None:
                self.setFocus()
                return
            plate = dlg.slice_plate()
            if plate != want:               # another plate was chosen: its parts need checking
                part_list = self._validated_parts(parts_by_plate[plate])
                if part_list is None:
                    return
                role_list = roles_by_plate[plate]
            for key, value in dlg.choice().items():
                setattr(self.settings, "slice_" + key, value)
            self.settings.save()
            try:
                # the max speed test turns its flows into percents with these stacks, and a plan
                # that would run past the speed limit at this slice is refused before it starts; a
                # calibration is one command for the first layer, set by the chosen firmware
                height_commands = self._bed_height_commands(only, dlg.stacks(),
                                                            dlg.calibration_command(),
                                                            plate=plate, bed=bed)
            except ValueError as exc:
                QMessageBox.warning(self, tr("Slice"), str(exc))
                self.setFocus()
                return
            self._slice_async(dlg.stacks(), part_list, engine, dlg.printer.name,
                              dlg.multicolor(), height_commands,
                              self._bed_retraction_bands(only, plate=plate, bed=bed), role_list,
                              plate=plate, bed=bed)

        background.run(self, prepare, text=reading, on_done=prepared,
                       on_error=self._export_failed)

    def _plate_groups(self, only, plate=None, bed=None):
        """The groups a slice looks at: the selected ones or the visible ones, of one plate.

        `plate` (see `volura.plates`) is the bed that is being sliced; the plans the parts carry
        reach the whole bed by height, so a tower that stands on another plate asks for nothing
        here. `ALL` or nothing at all is every group of the model."""
        here = self.doc.selected_groups() if only else self.doc.visible_groups()
        return [g for g in here if plates.on_plate(g, plate, bed)]

    def _bed_temperature_steps(self, only, plate=None, bed=None) -> tuple | None:
        """``(print_temperature, [(z_from, temperature), ...])`` of the towers on the bed.

        A part made by Temperature Tower carries its plan in `g.meta`. The hottest first
        temperature becomes the print temperature of the slice and every other one is asked for
        with `M104` at its height; the change is asked for by height, so a tower that stands next
        to other parts changes the temperature for the whole bed. None when nothing on the bed
        carries a temperature plan.
        """
        groups = self._plate_groups(only, plate, bed)
        plans = [g.meta.get("temperature_steps") for g in groups
                 if g.meta.get("temperature_steps")]
        if not plans:
            return None
        print_temp = max(int(p[0][1]) for p in plans)
        changes = [(float(z), int(t)) for p in plans for z, t in p[1:]]
        return print_temp, changes

    def _slice_layer_and_width(self, stacks) -> tuple:
        """The layer height and line width (in mm) that `stacks` will slice with.

        A Max Speed Test works its percents out with these: a volumetric flow needs another speed
        on thick layers than on thin ones, and only the stacks of the print say what the wall will
        be. When no stacks are there yet - or they cannot work the measures out - the values the
        test assumes are used, the same the dialog previews with."""
        defaults = (max_speed_test.DEFAULT_LAYER_HEIGHT, max_speed_test.DEFAULT_LINE_WIDTH)
        if stacks is None:
            return defaults
        try:
            made = stacks.global_settings()
            return (float(made.get("layer_height")), float(made.get("line_width")))
        except (AttributeError, TypeError, ValueError):
            return defaults

    def _bed_height_commands(self, only, stacks=None, calibration=None,
                             plate=None, bed=None) -> tuple | None:
        """``(print temperature or None, [(z_from mm, command line), ...])`` of the tests on the bed.

        A Temperature Tower carries its plan as temperatures and a Pressure Advance Test as finished
        command lines in `g.meta["height_commands"]`; both come together here, so a bed that carries
        both asks for every temperature and every pressure advance value at the layer that reaches it.
        A Max Speed Test carries its plan as volumetric flows in `g.meta["speed_steps"]`: those only
        become `M220` lines here, because what percent a flow is worth depends on the layer height
        and line width `stacks` slice with - which is why this is asked for at slice time and not
        saved finished on the part. The temperatures are asked for by height and so are the commands,
        which means they hold for the whole bed, also when other parts stand next to a test. None
        when nothing on the bed carries a plan.

        A calibration that File > Slice is printing with (volura.calibration_wizard) comes in as
        `calibration`, one command line for the first layer: it goes in front of the commands of the
        tests, because at one and the same height the last line in the G-code is the one the printer
        ends up with, and a Pressure Advance Test standing on the bed sets its own values from that
        height on."""
        temp = self._bed_temperature_steps(only, plate, bed)
        changes = [(z, f"M104 S{t}") for z, t in temp[1]] if temp else []
        groups = self._plate_groups(only, plate, bed)
        flows = []
        for g in groups:
            for one in (g.meta.get("height_commands") or []):
                try:
                    changes.append((float(one[0]), str(one[1])))
                except (KeyError, IndexError, TypeError, ValueError):
                    continue          # a meta of a hand-written file that is no command
            for one in (g.meta.get("speed_steps") or []):
                try:
                    flows.append((float(one[0]), float(one[1])))
                except (KeyError, IndexError, TypeError, ValueError):
                    continue          # a meta of a hand-written file that is no flow
        if flows:
            # the percent of every flow at the speed the wall will really be laid at; a plan that
            # would pass the speed limit raises here, and the caller says it to the user
            changes += [tuple(one) for one in
                        max_speed_test.commands(flows, *self._slice_layer_and_width(stacks))]
        head = []
        if calibration is not None and not isinstance(calibration, (str, bytes)):
            try:
                height, line = tuple(calibration)
                head = [(float(height), str(line))]
            except (TypeError, ValueError):
                head = []               # no height and no command: nothing to ask of the first layer
        if temp is None and not changes and not head:
            return None
        return (temp[0] if temp else None), sorted(head + changes, key=lambda one: one[0])

    def _bed_retraction_bands(self, only, plate=None, bed=None) -> list:
        """``[(z_from mm, z_to mm, length mm), ...]`` of the retraction tests on the bed.

        A part made by Retraction Test carries its plan of lengths in `g.meta["retraction_bands"]`.
        A retraction is no command the printer can be told halfway, but a length CuraEngine hides in
        the extrusion moves around a travel, so these lengths are not written into the G-code as
        lines; the slice rewrites the moves it finds with them, band by band, after the engine is
        done. Like every change by height they ask for by height, so a test that stands next to other
        parts changes the retraction of the whole bed - which is what the dialog says. An entry that
        is no band of three numbers is left out, like a meta of a hand-written file that carries no
        plan; where two tests cover one height, the plan of the first part on the bed wins, because
        `slicer.rewrite_retractions` takes the first band that covers a height. Empty when nothing on
        the bed carries a plan.
        """
        groups = self._plate_groups(only, plate, bed)
        out = []
        for g in groups:
            for one in (g.meta.get("retraction_bands") or []):
                try:
                    out.append((float(one[0]), float(one[1]), float(one[2])))
                except (IndexError, KeyError, TypeError, ValueError):
                    continue          # a meta of a hand-written file that is no band
        return sorted(out, key=lambda one: one[0])

    def _plate_meshes(self, stacks, part_list, plan, role_list, report):
        """One mesh per extruder: a part in one colour, or its painted skins and the rest.

        The second list is what the thumbnail on the printer's screen is drawn from: the same
        meshes, each in the colour of the part that prints with it. The number says how many
        parts carry slice settings of their own, which is what the summary of the print tells.
        The last list holds the support volumes of the model: they slice with the settings of
        their role, lay no plastic of their own and are therefore in neither of the first two.

        The fifth list says which part every mesh came off, as `(group id, part name)`, loose
        geometry of the model itself having no group of its own; that is what turns what the
        engine printed per mesh into the time and the filament of every part (see
        `gcode_preview.per_part`).
        """
        meshes, pictures, volumes = [], [], []
        owners = []                    # the part every mesh came off, in the order of `meshes`
        own_parts = 0                  # how many of them slice with settings of their own
        parts = [p for p in part_list if p.manifold is not None]
        for i, p in enumerate(parts):
            report(0.05 + 0.1 * i / max(1, len(parts)), tr("Colouring the parts…"))
            pieces = [(p.manifold, p.color)]
            colors = fileio.triangle_colors(p.manifold)
            own = plan.extruder(p.color)
            # only a painted color on another extruder splits the part: pieces on the same
            # extruder would only print walls inside it
            if any(plan.extruder(c) != own
                   for c in paint_split.painted_colors(colors, p.color)):
                try:
                    pieces = paint_split.split_painted(p.manifold, colors, p.color,
                                                       plan.depth)
                except ValueError as exc:
                    raise ValueError(tr("The painted faces of {part} do not become a volume: "
                                        "make the colour depth bigger or paint a closed "
                                        "area. ({error})").format(part=p.name,
                                                                  error=exc)) from exc
            per = {}                   # the pieces of one extruder print as one volume
            for man, color in pieces:
                per.setdefault(plan.extruder(color), []).append((man, color))
            # a part may slice with settings of its own (a pad of a flow rate test); every
            # mesh made of it gets them, so it prints with them all over
            part_settings = slicer.per_mesh_settings(stacks, p.mesh_settings)
            if part_settings:
                # a seam at a point is kept relative to the middle of the part (see `seam.set_seam`);
                # the engine reads it in the coordinates of the model, before it goes on the bed
                bb = p.manifold.bounding_box()      # (xmin, ymin, zmin, xmax, ymax, zmax)
                part_settings = seam.settings_at(
                    part_settings,
                    (0.5 * (float(bb[0]) + float(bb[3])),
                     0.5 * (float(bb[1]) + float(bb[4]))))
            own_parts += 1 if part_settings else 0
            for extruder, group in per.items():
                mans = [man for man, _color in group]
                man = (mans[0] if len(mans) == 1
                       else mf.Manifold.batch_boolean(mans, mf.OpType.Add))
                mesh = man.to_mesh()
                verts = np.asarray(mesh.vert_properties)[:, :3]
                tris = np.asarray(mesh.tri_verts)
                meshes.append((verts, tris, extruder, part_settings))
                pictures.append((verts, tris, group[0][1]))
                owners.append((p.group_id, p.name))
        if not meshes:
            raise ValueError(tr("There is nothing to slice. Draw a face and use Push/Pull (P)."))
        for p in (role_list or []):
            if p.manifold is None:
                continue               # `prepared` told you what is wrong with this volume
            mesh = p.manifold.to_mesh()
            # a support volume lays nothing, so the filament of its colour has nothing to say
            volumes.append((np.asarray(mesh.vert_properties)[:, :3],
                            np.asarray(mesh.tri_verts), 0,
                            slicer.per_mesh_settings(stacks, p.mesh_settings)))
        return meshes, pictures, own_parts, volumes, owners

    def _slice_async(self, stacks, part_list, engine, printer_name="", plan=None,
                     height_commands=None, retraction_bands=None, role_list=None,
                     plate=plates.ALL, bed=None):
        """Slice `part_list` with `stacks` in the background, then show the print preview.

        The G-code goes to a temporary file first; the preview reads it back layer by layer
        and Save G-code… there copies it to where you want it. When the Extras ask for a
        thumbnail, the pictures of the print go into that same file too, so the preview, the
        saved file and the printer that gets it all carry the same G-code.

        `plan` is the `slice_dialog.Multicolor` of the dialog: which extruder prints which
        colour, how deep the painted faces go and where the printer changes its filament.
        `height_commands` is what `_bed_height_commands` found on the parts: the temperature the
        print starts at and the commands the tests on the bed ask for, each with its height.
        `retraction_bands` is what `_bed_retraction_bands` found: the lengths the retraction tests on
        the bed travel with, per band, which only the finished G-code can carry.
        `role_list` is what `ops.role_parts` found: the support blockers and enforcers of the model.
        They slice with the settings of their role and with nothing else: they lay no plastic, so
        they are in neither the picture on the printer's screen nor the measure of the print.
        Beside the totals the preview shows what every part of this plate cost - its time, its
        filament and its share of the print - in a table whose rows point back at the part they
        stand for (see `gcode_preview.per_part`).
        """
        from . import slice_dialog as sd
        plan = plan or sd.Multicolor()
        pbed = bed if bed is not None else self.plate_bed()
        if plate != plates.ALL:
            # the parts of one plate go to the slicer as if they stood on the real bed: plate 3
            # sliced is exactly what the same parts would give on plate 1
            off = -plates.origin(plate, pbed)
            for one in [*(part_list or ()), *(role_list or ())]:
                if one.manifold is not None:
                    one.manifold = one.manifold.translate(tuple(off))
        import tempfile
        fd, path = tempfile.mkstemp(prefix="volura-", suffix=".gcode")
        os.close(fd)
        g = stacks.glob
        bed = [float(g.get(k) or 0) for k in ("machine_width", "machine_depth", "machine_height")]
        # the pictures of the print the screen of the printer shows, when the Extras ask for any
        sizes = gcode_thumbnail.sizes(self.settings.slice_thumbnail)

        def made_meshes(report):
            return self._plate_meshes(stacks, part_list, plan, role_list, report)

        def work(report):
            print_temp, by_height = height_commands or (None, [])
            if print_temp is not None:
                # the first segment's temperature is the temperature the print starts at
                slicer.set_print_temperature(stacks, print_temp)
            meshes, pictures, own_parts, volumes, owners = made_meshes(report)
            report(0.15, tr("Slicing…"))
            # what has to fit the build volume is the print: a support volume may hang over the
            # edge, it only has to be where the support of the print is
            lo = np.min([m[0].min(axis=0) for m in meshes], axis=0)
            hi = np.max([m[0].max(axis=0) for m in meshes], axis=0)
            size = hi - lo
            if any(b > 0 and s > b + 1e-6 for s, b in zip(size, bed)):
                raise ValueError(tr("The parts ({x:.0f} × {y:.0f} × {z:.0f} mm) do not fit the "
                                    "build volume of {w:.0f} × {d:.0f} × {h:.0f} mm")
                                 .format(x=size[0], y=size[1], z=size[2], w=bed[0], d=bed[1],
                                         h=bed[2]))
            result = slicer.slice_meshes(stacks, meshes, path, engine, helpers=volumes,
                                         on_progress=lambda f: report(0.15 + 0.7 * f,
                                                                       tr("Slicing…")))
            if plan.changes:
                slicer.insert_filament_changes(path, plan.changes, plan.command)
            if by_height:
                # every change asks for its command at the first layer at or above its height
                slicer.insert_commands(path, by_height)
            if retraction_bands:
                # a retraction is no command but a length CuraEngine hides in the extrusion moves
                # around a travel, so the bands only go in once the engine has written the file
                report(0.86, tr("Writing the retractions per band…"))
                slicer.insert_retractions(path, retraction_bands)
            if sizes:
                report(0.87, tr("Drawing the thumbnail…"))
                gcode_thumbnail.insert(path, [gcode_thumbnail.block(
                    gcode_thumbnail.render(pictures, w, h), w, h) for w, h in sizes])
            report(0.9, tr("Reading the G-code…"))
            filament, density = slicer.filament_measure(stacks)
            preview = gcode_preview.read_gcode(path, filament)
            # what every part of this plate costs: every move of the G-code knows the mesh that
            # laid it, and the mesh names of the slice say which part that mesh came off; the
            # travel between the parts, the skirt and the support gather in the row of "Other",
            # so the rows add up to the time and the grams of the summary above
            rows = gcode_preview.per_part(preview, dict(zip(result.mesh_names, owners)),
                                          density=density, filament=filament)
            return result, preview, own_parts, rows

        def done(made):
            result, preview, own_parts, rows = made
            hours, rest = divmod(int(round(result.seconds)), 3600)
            cost = result.grams / 1000.0 * self.settings.filament_price
            summary = tr("{printer}: {h} h {m:02d} min, {g:.0f} g filament ({l:.2f} m, "
                         "≈ {cost:.2f}), {n} layers").format(
                printer=printer_name, h=hours, m=rest // 60, g=result.grams,
                l=sum(result.filament_m), cost=cost, n=len(preview.layers))
            if own_parts:
                # a pad that prints with another flow than the rest has to say so in the summary
                summary += ", " + trn("{n} part slices with settings of its own",
                                      "{n} parts slice with settings of their own",
                                      own_parts).format(n=own_parts)

            def ask():
                target, _ = QFileDialog.getSaveFileName(self, tr("Save G-code"),
                                                        self.export_name(".gcode"),
                                                        "G-code (*.gcode *.gco *.g)")
                return target

            # the bed in the coordinates of the G-code: from 0, or around 0 for a printer that
            # has its origin in the middle of the bed
            x0 = -0.5 * bed[0] if g.get("machine_center_is_zero") else 0.0
            y0 = -0.5 * bed[1] if g.get("machine_center_is_zero") else 0.0
            dlg = PrintPreviewDialog(self, path, preview, (x0, y0, x0 + bed[0], y0 + bed[1]),
                                     summary, ask, self._filaments(plan, result, preview, stacks),
                                     grams=result.grams, minutes=result.seconds / 60.0,
                                     parts=rows, on_select=self._select_part)
            dlg.exec()
            if dlg.sent:
                self.hint.setText(dlg.sent)      # which printer it went to says more here
            elif dlg.saved_to:
                self.hint.setText(tr("Sliced: {summary}: {path}")
                                  .format(summary=summary, path=dlg.saved_to))
            else:
                self.hint.setText(tr("Sliced, not saved: {summary}").format(summary=summary))
            self._forget(path)
            self.setFocus()

        def failed(exc):
            self._forget(path)
            QMessageBox.critical(self, tr("Slicing Failed"), str(exc))

        background.run(self, work, text=tr("Slicing…"), on_done=done, on_error=failed)

    @staticmethod
    def _forget(path):
        try:
            os.remove(path)
        except OSError:
            pass

    def _select_part(self, group_id):
        """Select the part a row of the "Per part" table of the preview stands for.

        A row of a part that has no group of its own - the loose geometry of an imported model, or
        the row of everything that prints no part - has nothing in the model to point at."""
        if group_id is not None and self.doc.group(group_id) is not None:
            self.doc.set_selection([("g", group_id, group_id)])

    def _filaments(self, plan, result, preview, stacks) -> list:
        """What the print prints with: ``(name, color, mm, grams)`` per filament.

        CuraEngine measured how much filament and plastic every extruder used; a printer that
        changes its filament by height has only the one extruder for all of them, so there the
        lengths the G-code measured itself say how much every filament change used.
        """
        volumes = list(result.volume_mm3 or [])
        lengths = list(result.filament_m or [])
        first = stacks.extruders[0] if stacks.extruders else None
        diameter = float(first.get("material_diameter") or 1.75) if first else 1.75
        density = float(first.get("material_density") or 0.0) if first else 0.0
        area = 0.25 * np.pi * diameter * diameter      # mm² of filament behind every mm³
        made = plan.filaments()
        if len([color for color, _name in made if color]) < 2:
            # one filament: the kinds of line say enough for the view, but the spool it comes
            # off still wants to know what the print uses (see PrintPreviewDialog)
            color, name = made[0] if made else ("", "")
            mm = 1000.0 * float(sum(lengths)) if lengths else 0.0
            grams = float(getattr(result, "grams", 0.0) or 0.0)
            if not mm and not grams:
                return []
            return [(name or tr("Filament {n}").format(n=1), color, mm, grams)]
        if plan.extruders > 1 or not plan.changes:
            out = []
            for i, (color, name) in enumerate(made):
                mm = 1000.0 * (lengths[i] if i < len(lengths) else 0.0)
                volume = volumes[i] if i < len(volumes) else 0.0
                out.append((tr("T{n} {name}").format(n=i, name=name
                                                     or tr("Filament {n}").format(n=i + 1)),
                            color, mm or volume / area, volume * density / 1000.0))
            return out
        shares = preview.filament_mm()
        total = float(np.sum(shares)) or 1.0
        return [(tr("Filament {n}").format(n=i + 1), FILAMENT_STYLE[i % len(FILAMENT_STYLE)],
                 float(shares[i]), result.grams * float(shares[i]) / total)
                for i in range(preview.materials)]

    # ------------------------------------------------------------ every plate in turn
    def slice_all_dialog(self):
        """File > Slice all Plates…: one G-code for every plate, written in a folder.

        A model spread over several beds is printed plate after plate, so this slices them all in
        one go: the same printer, the same filament and the same quality for every plate, each one
        as if it stood on the real bed, written as `name_plate1.gcode`, `name_plate2.gcode` and so
        on in the folder you choose. A table at the end says what every plate took, and offers to
        let all of them wait for a free printer in the order they are printed.
        """
        from . import slice_dialog as sd
        engine, resources = slicer.find_engine(), slicer.find_resources()
        if not engine or not resources:
            QMessageBox.information(self, tr("Slice"), tr(
                "The slicer is not part of this copy of Volura. The downloads on the releases "
                "page include it."))
            return
        problem = slicer.engine_problem(engine)
        if problem:
            QMessageBox.warning(self, tr("Slice"), tr("The slicer does not start on this "
                                                      "computer:\n{problem}").format(problem=problem))
            return
        only = bool(self.doc.selected_groups())
        bed = self.plate_bed()
        used = plates.plates_used(self.doc, bed)
        stem = self._print_stem()
        reading = (tr("Preparing…") if sd.is_loaded(resources) else
                   tr("Reading the printer profiles… The first time this can take a few minutes."))

        def prepare(report):
            report(0.0, reading)
            lib = sd.library(resources)
            report(0.5, tr("Reading the parts of every plate…"))
            return (lib,
                    {p: ops.parts(self.doc, only_selected=only, plate=p, bed=bed) for p in used},
                    {p: ops.role_parts(self.doc, only_selected=only, plate=p, bed=bed)
                     for p in used})

        def prepared(result):
            lib, parts_by_plate, roles_by_plate = result
            for plate in used:
                got = self._validated_parts(parts_by_plate[plate])
                if got is None:
                    return                     # a plate that is no closed volume stops everything
                parts_by_plate[plate] = got
            # one choice for all of them, so the dialog has no plate to pick: the plates follow
            dlg = sd.SliceDialog(self, lib, fileio.model_colors(
                [one for lst in parts_by_plate.values() for one in lst], self.doc.materials),
                sum(len(one) for one in parts_by_plate.values()))
            if dlg.exec() != QDialog.Accepted or dlg.printer is None:
                self.setFocus()
                return
            for key, value in dlg.choice().items():
                setattr(self.settings, "slice_" + key, value)
            self.settings.save()
            folder = QFileDialog.getExistingDirectory(self, tr("Folder for the G-code of every "
                                                               "plate"), self.last_dir())
            if not folder:
                self.setFocus()
                return
            stacks, plan, jobs = dlg.stacks(), dlg.multicolor(), []
            for plate in sorted(used):
                if not [one for one in parts_by_plate[plate] if one.manifold is not None]:
                    continue        # an empty plate has nothing to print
                try:
                    # every plate asks for the commands its own parts carry, like a slice of one
                    commands = self._bed_height_commands(only, stacks, None, plate=plate, bed=bed)
                except ValueError as exc:
                    QMessageBox.warning(self, tr("Slice"), str(exc))
                    self.setFocus()
                    return
                jobs.append((plate, parts_by_plate[plate], roles_by_plate[plate], commands,
                             self._bed_retraction_bands(only, plate=plate, bed=bed),
                             os.path.join(folder, plates.file_name(stem, plate) + ".gcode")))
            if not jobs:
                QMessageBox.information(self, tr("Slice"),
                                        tr("There is nothing to slice. Draw a face and use "
                                           "Push/Pull (P)."))
                self.setFocus()
                return
            self._slice_all_async(stacks, jobs, engine, plan, bed, folder)
            self.setFocus()

        background.run(self, prepare, text=reading, on_done=prepared,
                       on_error=self._export_failed)

    def _slice_all_async(self, stacks, jobs, engine, plan, bed, folder):
        """Slice every plate of `jobs` in the background, the first plate first.

        Each job is `(plate, parts, support volumes, height commands, retraction bands, path)`, the
        paths all in `folder`, which is only in the hint at the end. The parts of a plate move to
        the real bed before they go to the slicer, so the G-code of plate 3 is exactly what the
        same parts would give on plate 1. What the plates took comes back in a row per plate:
        `(plate, parts, path, seconds, grams)`.
        """
        sizes = gcode_thumbnail.sizes(self.settings.slice_thumbnail)
        from . import slice_dialog as sd
        glob = stacks.glob
        machine = [float(glob.get(k) or 0) for k in ("machine_width", "machine_depth",
                                                     "machine_height")]
        total = len(jobs)

        def work(report):
            rows = []
            for k, (plate, part_list, role_list, commands, bands, path) in enumerate(jobs):
                low, high = k / total, (k + 1) / total
                report(low, tr("Slicing plate {n} of {total}…").format(n=plate, total=total))
                off = -plates.origin(plate, bed)
                for one in [*(part_list or ()), *(role_list or ())]:
                    if one.manifold is not None:
                        one.manifold = one.manifold.translate(tuple(off))
                print_temp, by_height = commands or (None, [])
                if print_temp is not None:
                    slicer.set_print_temperature(stacks, print_temp)
                meshes, pictures, _own, volumes, _owners = self._plate_meshes(
                    stacks, part_list, plan, role_list,
                    lambda f, text, a=low, b=high: report(a + (b - a) * 0.2 * f, text))
                lo = np.min([m[0].min(axis=0) for m in meshes], axis=0)
                hi = np.max([m[0].max(axis=0) for m in meshes], axis=0)
                size = hi - lo
                if any(w > 0 and s > w + 1e-6 for s, w in zip(size, machine)):
                    raise ValueError(tr("Plate {n}: the parts ({x:.0f} × {y:.0f} × {z:.0f} mm) do "
                                        "not fit the build volume of {w:.0f} × {d:.0f} × {h:.0f} mm")
                                     .format(n=plate, x=size[0], y=size[1], z=size[2],
                                             w=machine[0], d=machine[1], h=machine[2]))
                result = slicer.slice_meshes(
                    stacks, meshes, path, engine, helpers=volumes,
                    on_progress=lambda f, a=low, b=high: report(
                        a + (b - a) * (0.2 + 0.75 * f),
                        tr("Slicing plate {n} of {total}…").format(n=plate, total=total)))
                if plan.changes:
                    slicer.insert_filament_changes(path, plan.changes, plan.command)
                if by_height:
                    slicer.insert_commands(path, by_height)
                if bands:
                    slicer.insert_retractions(path, bands)
                if sizes:
                    gcode_thumbnail.insert(path, [gcode_thumbnail.block(
                        gcode_thumbnail.render(pictures, w, h), w, h) for w, h in sizes])
                rows.append((plate, len([one for one in part_list if one.manifold is not None]),
                             path, result.seconds, result.grams))
            report(1.0, tr("Slicing…"))
            return rows

        def done(rows):
            dlg = sd.PlateSummaryDialog(self, rows, self.settings.filament_price)
            dlg.exec()
            if dlg.queued:
                self._queue_plates(rows)
            hours, rest = divmod(int(round(sum(one[3] for one in rows))), 3600)
            self.hint.setText(tr("Sliced {n} plates into {folder}: {h} h {m:02d} min, "
                                 "{g:.0f} g filament in total")
                              .format(n=len(rows), folder=folder,
                                      h=hours, m=rest // 60, g=sum(one[4] for one in rows)))

        def failed(exc):
            QMessageBox.critical(self, tr("Slicing Failed"), str(exc))

        background.run(self, work, text=tr("Slicing all plates…"), on_done=done, on_error=failed)

    def _queue_plates(self, rows):
        """Add all to the print queue: every plate waits for the same printer, in printing order.

        Nothing starts here: the queue only starts a print the user resumed, on a printer whose
        bed was said clear (volura.print_queue). The G-code is copied into the folder of the print
        history, so the queue keeps its prints even when the folder is cleaned out.
        """
        printers = list(getattr(self.settings, "printers", None) or [])
        if not printers:
            QMessageBox.information(self, tr("Print Queue"), tr(
                "Add a printer under Window > Preferences > Printers first; a queued print waits "
                "for a printer."))
            return
        from .print_preview import QueueDialog
        dlg = QueueDialog(self, printers)
        if dlg.exec() != QDialog.Accepted:
            return
        name, stem = dlg.printer_name(), self._print_stem()
        for plate, _parts, path, seconds, grams in rows:
            item = print_queue.QueueItem(name=tr("{name} — plate {n}").format(name=stem, n=plate),
                                         printer=name, grams=grams, minutes=seconds / 60.0)
            print_queue.store(self.settings, item, source=path)
        self.hint.setText(print_queue.added_text(
            len(print_queue.records(getattr(self.settings, "print_queue", None)))))

    def _print_stem(self) -> str:
        """What the G-codes of this model are called: the name of its file, or "model".

        The same name `export_name` gives an unsaved model, because these names end up in file
        names and those are not translated."""
        path = getattr(self.doc, "path", None)
        return os.path.splitext(os.path.basename(path))[0] if path else "model"

    # ------------------------------------------------------------ resin
    def resin_slice_dialog(self):
        """File > Slice for Resin…: supports, a preview, then the layer images in the
        printer's own file (made by UVtools)."""
        from . import sla_dialog, sla_profiles
        folder = sla_profiles.find_uvtools()
        if not folder or not sla_profiles.converter(folder):
            QMessageBox.information(self, tr("Slice for Resin"), tr(
                "Resin slicing is not part of this copy of Volura. The downloads on the "
                "releases page include it."))
            return
        problem = sla_profiles.converter_problem(folder)
        if problem:
            QMessageBox.warning(self, tr("Slice for Resin"), tr(
                "The resin converter does not start on this computer:\n{problem}")
                .format(problem=problem))
            return
        only = bool(self.doc.selected_groups())

        def prepare(report):
            report(0.0, tr("Reading the resin printer profiles…"))
            return sla_profiles.ResinLibrary(folder), ops.parts(self.doc, only_selected=only)

        def prepared(result):
            lib, part_list = result
            part_list = self._validated_parts(part_list)
            if part_list is None:
                return
            dlg = sla_dialog.ResinDialog(self, lib)
            if dlg.exec() != QDialog.Accepted or dlg.printer is None:
                self.setFocus()
                return
            for key, value in dlg.choice().items():
                setattr(self.settings, "resin_" + key, value)
            self.settings.save()
            self._resin_supports(dlg.printer, dlg.profile(), dlg.settings(),
                                 [p.manifold for p in part_list if p.manifold is not None],
                                 folder)

        background.run(self, prepare, text=tr("Reading the resin printer profiles…"),
                       on_done=prepared, on_error=self._export_failed)

    def _resin_supports(self, printer, profile, settings, parts, folder):
        """Make the supports in the background, show them, and slice when asked to."""
        from . import sla_hollow, sla_slicer, sla_supports
        from .sla_preview import ResinPreviewDialog
        cfg = sla_supports.SupportConfig.from_profile(
            profile.values if profile else {}, density=settings.density,
            elevation=settings.elevation, pad=settings.pad)

        def work(report):
            report(0.0, tr("Making the supports…"))
            made, saved = list(parts), 0.0
            if settings.hollow:
                # the drain holes are cut before the supports, so that no support point lands
                # in one; the cavity itself is only taken out while slicing
                report(0.1, tr("Hollowing the part…"))
                solid = (mf.Manifold.batch_boolean(parts, mf.OpType.Add)
                         if len(parts) > 1 else parts[0])
                before = solid.volume()
                shell, _ = sla_hollow.hollowed(solid, settings.wall, holes=settings.drain_holes)
                if not shell.is_empty():
                    saved = max(0.0, (before - shell.volume()) / 1000.0)
                    made = [shell]
            sup = sla_supports.support(made, cfg, settings.supports,
                                       step=max(settings.layer_height, 0.1))
            placed = sla_slicer.place_on_plate(sup.all, printer)
            n = len(sup.parts)
            rest = placed[n:]
            sup.parts = placed[:n]
            sup.supports = rest[0] if sup.supports is not None and rest else None
            sup.pad = rest[-1] if sup.pad is not None and rest else None
            whole = mf.Manifold.batch_boolean(placed, mf.OpType.Add)
            lo, hi = np.asarray(whole.bounding_box()[:3]), np.asarray(whole.bounding_box()[3:])
            size = hi - lo
            if size[0] > printer.width + 1e-6 or size[1] > printer.depth + 1e-6 \
                    or size[2] > printer.height + 1e-6:
                raise ValueError(tr("The print ({x:.0f} × {y:.0f} × {z:.0f} mm) does not fit the "
                                    "build volume of {w:g} × {d:g} × {h:g} mm")
                                 .format(x=size[0], y=size[1], z=size[2], w=printer.width,
                                         d=printer.depth, h=printer.height))
            return sup, whole, saved

        def done(made):
            sup, whole, saved = made
            layers = max(1, int(np.ceil(whole.bounding_box()[5] / settings.layer_height)))
            hours, rest = divmod(int(round(sla_slicer.print_seconds(layers, settings))), 3600)
            summary = tr("{printer}: {n} layers, about {h} h {m:02d} min, {ml:.1f} ml resin; "
                         "{points} support points on {pillars} pillars").format(
                printer=printer.name, n=layers, h=hours, m=rest // 60,
                ml=whole.volume() / 1000.0, points=sup.points, pillars=sup.pillars)
            if saved:
                summary += " " + tr("hollow: saves {ml:.1f} ml").format(ml=saved)
            if sup.dropped:
                summary += " " + tr("({n} points could not be supported)").format(n=sup.dropped)

            def ask():
                ext = printer.extension
                target, _ = QFileDialog.getSaveFileName(
                    self, tr("Save for the Printer"), self.export_name("." + ext),
                    f"{printer.name} (*.{ext})")
                return target

            dlg = ResinPreviewDialog(self, sup, (printer.width, printer.depth),
                                     settings.layer_height, summary, ask)
            dlg.exec()
            if dlg.path:
                self._resin_slice(sup, printer, profile, settings, dlg.path, folder)
            else:
                self.hint.setText(tr("Supports made, not sliced: {summary}")
                                  .format(summary=summary))
            self.setFocus()

        background.run(self, work, text=tr("Making the supports…"), on_done=done,
                       on_error=lambda exc: QMessageBox.critical(self, tr("Slicing Failed"),
                                                                  str(exc)))

    def _resin_slice(self, sup, printer, profile, settings, path, folder):
        from . import sla_hollow, sla_slicer
        import tempfile

        def work(report):
            cavities = None
            if settings.hollow:
                # the inside of the part, at the heights the print is cut at: the slicer takes
                # it out of every layer, which is cheaper than a hollow solid of its own
                report(0.05, tr("Hollowing the part…"))
                whole = mf.Manifold.batch_boolean(sup.all, mf.OpType.Add)
                zs = sla_slicer.layer_heights(float(whole.bounding_box()[5]),
                                              settings.layer_height)
                part = (mf.Manifold.batch_boolean(sup.parts, mf.OpType.Add)
                        if len(sup.parts) > 1 else sup.parts[0])
                cavities = sla_hollow.hollow_layers(part, zs, settings.wall)
            fd, archive = tempfile.mkstemp(suffix=".sl1", prefix="volura-")
            os.close(fd)
            try:
                result = sla_slicer.write_sl1(
                    archive, printer, profile, settings, sup.all,
                    on_progress=lambda f: report(0.85 * f, tr("Slicing the layers…")),
                    cavities=cavities)
                report(0.9, tr("Writing the file for the printer…"))
                sla_slicer.convert(archive, printer, path, folder)
            finally:
                self._forget(archive)
            result.path = path
            return result

        def done(result):
            hours, rest = divmod(int(round(result.seconds)), 3600)
            self.hint.setText(tr("Sliced for resin: {n} layers, about {h} h {m:02d} min, "
                                 "{ml:.1f} ml: {path}").format(n=result.layers, h=hours,
                                                               m=rest // 60,
                                                               ml=result.millilitres, path=path))

        background.run(self, work, text=tr("Slicing the layers…"), on_done=done,
                       on_error=lambda exc: QMessageBox.critical(self, tr("Slicing Failed"),
                                                                  str(exc)))

    # ------------------------------------------------------------ zip-tie mount
    def tie_mount_dialog(self):
        """Draw > Parts > Cables > Zip-Tie Mount…: a cable-tie anchor that is screwed onto a
           surface."""
        dlg = TieMountDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        for key in ("base", "tie_width", "tie_thick", "height", "screw", "countersink", "ways"):
            setattr(self.settings, "tie_mount_" + key, options[key])
        self.settings.save()
        made = self.make_tie_mount_model(options)
        self.setFocus()
        return made

    def make_tie_mount_model(self, options):
        """The mount on the bed as it prints: one undo step, next to the model."""
        self.set_mode("3d")
        doc = self.doc
        size = {k: options[k] for k in ("base", "tie_width", "tie_thick", "height", "screw",
                                        "countersink", "ways")}
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the zip-tie mount…"))
            m = tie_mount.tie_mount(**size)
            if m.status() != mf.Error.NoError or m.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            lo, hi = np.asarray(m.bounding_box()[:3]), np.asarray(m.bounding_box()[3:])
            mid = 0.5 * (lo + hi)
            x = 0.5 * bx if bb is None else float(bb[1][0]) + 10.0 + 0.5 * (hi[0] - lo[0])
            return m.translate((x - mid[0], 0.5 * by - mid[1], -lo[2]))

        def done(m):
            doc.checkpoint()                # one undo takes the mount away again
            g = ops.group_from_manifold(doc, m, self.settings.current_color, tr("Zip-tie mount"))
            doc.set_selection([("g", g.id, g.id)])
            doc.notify()
            self.view.set_status(tr("Zip-tie mount added."))

        def failed(exc):
            self.view.set_status(tr("Zip-tie mount failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the zip-tie mount…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ bit holder
    def bit_holder_dialog(self):
        """Draw > Parts > Storage > Bit Holder…: a block that stands screwdriver bits upright in
           rows."""
        dlg = BitHolderDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        for key in ("cols", "rows", "depth", "fit", "pitch", "angle", "label"):
            setattr(self.settings, "bit_holder_" + key, options[key])
        self.settings.save()
        made = self.make_bit_holder_model(options)
        self.setFocus()
        return made

    def make_bit_holder_model(self, options):
        """The holder on the bed as it prints: one undo step, next to the model."""
        self.set_mode("3d")
        doc = self.doc
        size = {k: options[k] for k in ("cols", "rows", "depth", "fit", "pitch", "angle",
                                        "label")}
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the bit holder…"))
            m = bit_holder.bit_holder(**size)
            if m.status() != mf.Error.NoError or m.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            lo, hi = np.asarray(m.bounding_box()[:3]), np.asarray(m.bounding_box()[3:])
            mid = 0.5 * (lo + hi)
            x = 0.5 * bx if bb is None else float(bb[1][0]) + 10.0 + 0.5 * (hi[0] - lo[0])
            return m.translate((x - mid[0], 0.5 * by - mid[1], -lo[2]))

        def done(m):
            doc.checkpoint()                # one undo takes the holder away again
            g = ops.group_from_manifold(doc, m, self.settings.current_color, tr("Bit holder"))
            doc.set_selection([("g", g.id, g.id)])
            doc.notify()
            self.view.set_status(tr("Bit holder added."))

        def failed(exc):
            self.view.set_status(tr("Bit holder failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the bit holder…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ memory card holder
    def card_holder_dialog(self):
        """Draw > Parts > Storage > Memory Card Holder…: a block that stands cards and sticks
           upright."""
        dlg = CardHolderDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        for key in ("sd", "micro", "usb", "rows", "depth", "fit"):
            setattr(self.settings, "card_holder_" + key, options[key])
        self.settings.save()
        made = self.make_card_holder_model(options)
        self.setFocus()
        return made

    def make_card_holder_model(self, options):
        """The holder on the bed as it prints: one undo step, next to the model."""
        self.set_mode("3d")
        doc = self.doc
        size = {k: options[k] for k in ("sd", "micro", "usb", "rows", "depth", "fit")}
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the memory card holder…"))
            m = card_holder.card_holder(**size)
            if m.status() != mf.Error.NoError or m.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            lo, hi = np.asarray(m.bounding_box()[:3]), np.asarray(m.bounding_box()[3:])
            mid = 0.5 * (lo + hi)
            x = 0.5 * bx if bb is None else float(bb[1][0]) + 10.0 + 0.5 * (hi[0] - lo[0])
            return m.translate((x - mid[0], 0.5 * by - mid[1], -lo[2]))

        def done(m):
            doc.checkpoint()                # one undo takes the holder away again
            g = ops.group_from_manifold(doc, m, self.settings.current_color,
                                        tr("Memory card holder"))
            doc.set_selection([("g", g.id, g.id)])
            doc.notify()
            self.view.set_status(tr("Memory card holder added."))

        def failed(exc):
            self.view.set_status(tr("Memory card holder failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the memory card holder…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ bearing block
    def bearing_block_dialog(self):
        """Draw > Parts > Mechanical > Bearing Block…: a housing for one ball bearing."""
        dlg = BearingBlockDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        for key in ("bearing", "fit", "kind", "wall", "lip", "base", "screw", "slots"):
            setattr(self.settings, "bearing_block_" + key, options[key])
        self.settings.save()
        made = self.make_bearing_block_model(options)
        self.setFocus()
        return made

    def make_bearing_block_model(self, options):
        """The block on the bed as it prints: one undo step, next to the model."""
        self.set_mode("3d")
        doc = self.doc
        size = {k: options[k] for k in ("bearing", "fit", "kind", "wall", "lip", "base", "screw",
                                        "slots")}
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the bearing block…"))
            m = bearing_block.bearing_block(**size)
            if m.status() != mf.Error.NoError or m.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            lo, hi = np.asarray(m.bounding_box()[:3]), np.asarray(m.bounding_box()[3:])
            mid = 0.5 * (lo + hi)
            x = 0.5 * bx if bb is None else float(bb[1][0]) + 10.0 + 0.5 * (hi[0] - lo[0])
            return m.translate((x - mid[0], 0.5 * by - mid[1], -lo[2]))

        def done(m):
            doc.checkpoint()                # one undo takes the block away again
            g = ops.group_from_manifold(doc, m, self.settings.current_color, tr("Bearing block"))
            doc.set_selection([("g", g.id, g.id)])
            doc.notify()
            self.view.set_status(tr("Bearing block added."))

        def failed(exc):
            self.view.set_status(tr("Bearing block failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the bearing block…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ wall hook
    def wall_hook_dialog(self):
        """Draw > Parts > Home and Desk > Wall Hook…: a J that is screwed to a wall, for a coat or
           a bag."""
        dlg = WallHookDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        for key in ("reach", "rise", "width", "thickness", "plate", "holes", "screw",
                    "countersink"):
            setattr(self.settings, "wall_hook_" + key, options[key])
        self.settings.save()
        made = self.make_wall_hook_model(options)
        self.setFocus()
        return made

    def make_wall_hook_model(self, options):
        """The hook on the bed as it prints: one undo step, next to the model."""
        self.set_mode("3d")
        doc = self.doc
        size = {k: options[k] for k in ("reach", "rise", "width", "thickness", "plate", "holes",
                                        "screw", "countersink")}
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the wall hook…"))
            m = wall_hook.wall_hook(**size)
            if m.status() != mf.Error.NoError or m.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            lo, hi = np.asarray(m.bounding_box()[:3]), np.asarray(m.bounding_box()[3:])
            mid = 0.5 * (lo + hi)
            x = 0.5 * bx if bb is None else float(bb[1][0]) + 10.0 + 0.5 * (hi[0] - lo[0])
            return m.translate((x - mid[0], 0.5 * by - mid[1], -lo[2]))

        def done(m):
            doc.checkpoint()                # one undo takes the hook away again
            g = ops.group_from_manifold(doc, m, self.settings.current_color, tr("Wall hook"))
            doc.set_selection([("g", g.id, g.id)])
            doc.notify()
            self.view.set_status(tr("Wall hook added."))

        def failed(exc):
            self.view.set_status(tr("Wall hook failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the wall hook…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ french cleat
    def french_cleat_dialog(self):
        """Draw > Parts > Home and Desk > French Cleat…: a 45 degree wall rail and what hangs on
           it."""
        dlg = FrenchCleatDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        for key in ("kind", "thickness", "height", "length", "spacing", "screw", "width", "reach",
                    "rod_d", "bin_h"):
            setattr(self.settings, "french_cleat_" + key, options[key])
        self.settings.save()
        made = self.make_french_cleat_model(options)
        self.setFocus()
        return made

    def make_french_cleat_model(self, options):
        """The piece on the bed as it prints: one undo step, next to the model."""
        self.set_mode("3d")
        doc = self.doc
        keys = ("kind", "thickness", "height", "length", "spacing", "screw", "width", "reach",
                "rod_d", "bin_h")
        size = {k: options[k] for k in keys}
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the French cleat…"))
            m = french_cleat.french_cleat(**size)
            if m.status() != mf.Error.NoError or m.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            lo, hi = np.asarray(m.bounding_box()[:3]), np.asarray(m.bounding_box()[3:])
            mid = 0.5 * (lo + hi)
            x = 0.5 * bx if bb is None else float(bb[1][0]) + 10.0 + 0.5 * (hi[0] - lo[0])
            return m.translate((x - mid[0], 0.5 * by - mid[1], -lo[2]))

        def done(m):
            doc.checkpoint()                # one undo takes the cleat away again
            g = ops.group_from_manifold(doc, m, self.settings.current_color, tr("French cleat"))
            doc.set_selection([("g", g.id, g.id)])
            doc.notify()
            self.view.set_status(tr("French cleat added."))

        def failed(exc):
            self.view.set_status(tr("French cleat failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the French cleat…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ phone stand
    def phone_stand_dialog(self):
        """Draw > Parts > Home and Desk > Phone Stand…: a stand a phone or a tablet leans in."""
        dlg = PhoneStandDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        for key in ("width", "angle", "back", "device", "lip", "cable"):
            setattr(self.settings, "phone_stand_" + key, options[key])
        self.settings.save()
        made = self.make_phone_stand_model(options)
        self.setFocus()
        return made

    def make_phone_stand_model(self, options):
        """The stand on the bed as it prints: one undo step, next to the model."""
        self.set_mode("3d")
        doc = self.doc
        size = {k: options[k] for k in ("width", "angle", "back", "device", "lip", "cable")}
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the phone stand…"))
            m = phone_stand.phone_stand(**size)
            if m.status() != mf.Error.NoError or m.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            lo, hi = np.asarray(m.bounding_box()[:3]), np.asarray(m.bounding_box()[3:])
            mid = 0.5 * (lo + hi)
            x = 0.5 * bx if bb is None else float(bb[1][0]) + 10.0 + 0.5 * (hi[0] - lo[0])
            return m.translate((x - mid[0], 0.5 * by - mid[1], -lo[2]))

        def done(m):
            doc.checkpoint()                # one undo takes the stand away again
            g = ops.group_from_manifold(doc, m, self.settings.current_color, tr("Phone stand"))
            doc.set_selection([("g", g.id, g.id)])
            doc.notify()
            self.view.set_status(tr("Phone stand added."))

        def failed(exc):
            self.view.set_status(tr("Phone stand failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the phone stand…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ spool adapter
    def spool_adapter_dialog(self):
        """Draw > Parts > Mechanical > Spool Adapter…: a hub that fills the hole of a filament
           spool."""
        dlg = SpoolAdapterDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        for key in ("hub", "depth", "lip", "rod", "bearing", "spokes"):
            setattr(self.settings, "spool_adapter_" + key, options[key])
        self.settings.save()
        made = self.make_spool_adapter_model(options)
        self.setFocus()
        return made

    def make_spool_adapter_model(self, options):
        """The adapter on the bed as it prints: one undo step, next to the model."""
        self.set_mode("3d")
        doc = self.doc
        size = {k: options[k] for k in ("hub", "depth", "lip", "rod", "bearing", "spokes")}
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the spool adapter…"))
            m = spool_adapter.spool_adapter(**size)
            if m.status() != mf.Error.NoError or m.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            lo, hi = np.asarray(m.bounding_box()[:3]), np.asarray(m.bounding_box()[3:])
            mid = 0.5 * (lo + hi)
            x = 0.5 * bx if bb is None else float(bb[1][0]) + 10.0 + 0.5 * (hi[0] - lo[0])
            return m.translate((x - mid[0], 0.5 * by - mid[1], -lo[2]))

        def done(m):
            doc.checkpoint()                # one undo takes the adapter away again
            g = ops.group_from_manifold(doc, m, self.settings.current_color, tr("Spool adapter"))
            doc.set_selection([("g", g.id, g.id)])
            doc.notify()
            self.view.set_status(tr("Spool adapter added."))

        def failed(exc):
            self.view.set_status(tr("Spool adapter failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the spool adapter…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ drawer organizer
    def drawer_organizer_dialog(self):
        """Draw > Parts > Storage > Drawer Organizer…: a tray that drops into a drawer and divides
           it."""
        dlg = DrawerOrganizerDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        for key in ("length", "width", "height", "clearance", "cols", "rows", "wall", "floor",
                    "radius", "finger"):
            setattr(self.settings, "drawer_organizer_" + key, options[key])
        self.settings.save()
        made = self.make_drawer_organizer_model(options)
        self.setFocus()
        return made

    def make_drawer_organizer_model(self, options):
        """The tray on the bed as it prints: one undo step, next to the model."""
        self.set_mode("3d")
        doc = self.doc
        size = {k: options[k] for k in ("length", "width", "height", "clearance", "cols", "rows",
                                        "wall", "floor", "radius", "finger")}
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the drawer organizer…"))
            m = drawer_organizer.drawer_organizer(**size)
            if m.status() != mf.Error.NoError or m.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            lo, hi = np.asarray(m.bounding_box()[:3]), np.asarray(m.bounding_box()[3:])
            mid = 0.5 * (lo + hi)
            x = 0.5 * bx if bb is None else float(bb[1][0]) + 10.0 + 0.5 * (hi[0] - lo[0])
            return m.translate((x - mid[0], 0.5 * by - mid[1], -lo[2]))

        def done(m):
            doc.checkpoint()                # one undo takes the tray away again
            g = ops.group_from_manifold(doc, m, self.settings.current_color, tr("Drawer organizer"))
            doc.set_selection([("g", g.id, g.id)])
            doc.notify()
            self.view.set_status(tr("Drawer organizer added."))

        def failed(exc):
            self.view.set_status(tr("Drawer organizer failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the drawer organizer…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ plant pot
    def plant_pot_dialog(self):
        """Draw > Parts > Home and Desk > Plant Pot…: a flower pot that drains and the saucer under
           it."""
        dlg = PlantPotDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        for key in ("diameter", "height", "taper", "wall", "holes", "shape", "saucer"):
            setattr(self.settings, "plant_pot_" + key, options[key])
        self.settings.save()
        made = self.make_plant_pot_model(options)
        self.setFocus()
        return made

    def make_plant_pot_model(self, options):
        """The pot and its saucer on the bed as they print: one undo step, next to the model."""
        self.set_mode("3d")
        doc = self.doc
        size = {k: options[k] for k in ("diameter", "height", "taper", "wall", "holes", "shape",
                                        "saucer")}
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the plant pot…"))
            made = plant_pot.plant_pot(**size)
            for m in made:
                if m.status() != mf.Error.NoError or m.is_empty():
                    raise ValueError(tr("the result is not a valid volume"))
            boxes = [np.asarray(m.bounding_box(), dtype=float) for m in made]
            left, right = min(b[0] for b in boxes), max(b[3] for b in boxes)
            x = (0.5 * bx - 0.5 * (right - left)) if bb is None else float(bb[1][0]) + 10.0
            y = 0.5 * by - 0.5 * (min(b[1] for b in boxes) + max(b[4] for b in boxes))
            z = -min(b[2] for b in boxes)
            return [m.translate((x - left, y, z)) for m in made]

        def done(made):
            doc.checkpoint()                # one undo takes the pot away again
            names = (tr("Plant pot"), tr("Saucer"))
            groups = [ops.group_from_manifold(doc, m, self.settings.current_color, names[i])
                      for i, m in enumerate(made)]
            doc.set_selection([("g", g.id, g.id) for g in groups])
            doc.notify()
            self.view.set_status(tr("Plant pot added.") if len(groups) == 1
                                 else tr("Plant pot and saucer added."))

        def failed(exc):
            self.view.set_status(tr("Plant pot failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the plant pot…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ cable winder
    def cable_winder_dialog(self):
        """Draw > Parts > Cables > Cable Winder…: an H-shaped plate to wind a cable round."""
        dlg = CableWinderDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        for key in ("length", "width", "thickness", "slot", "depth", "keyhole", "label"):
            setattr(self.settings, "cable_winder_" + key, options[key])
        self.settings.save()
        made = self.make_cable_winder_model(options)
        self.setFocus()
        return made

    def make_cable_winder_model(self, options):
        """The winder lying flat as it prints: one undo step, next to the model."""
        self.set_mode("3d")
        doc = self.doc
        size = {k: options[k] for k in ("length", "width", "thickness", "slot", "depth", "keyhole",
                                        "label")}
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the cable winder…"))
            m = cable_winder.cable_winder(**size)
            if m.status() != mf.Error.NoError or m.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            lo, hi = np.asarray(m.bounding_box()[:3]), np.asarray(m.bounding_box()[3:])
            mid = 0.5 * (lo + hi)
            x = 0.5 * bx if bb is None else float(bb[1][0]) + 10.0 + 0.5 * (hi[0] - lo[0])
            return m.translate((x - mid[0], 0.5 * by - mid[1], -lo[2]))

        def done(m):
            doc.checkpoint()                # one undo takes the winder away again
            g = ops.group_from_manifold(doc, m, self.settings.current_color, tr("Cable winder"))
            doc.set_selection([("g", g.id, g.id)])
            doc.notify()
            self.view.set_status(tr("Cable winder added."))

        def failed(exc):
            self.view.set_status(tr("Cable winder failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the cable winder…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ lamp shade
    def lamp_shade_dialog(self):
        """Draw > Parts > Home and Desk > Lamp Shade…: a shade that prints in vase mode and the ring
           its bulb holder hangs in."""
        dlg = LampShadeDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        for key in ("height", "diameter", "wall", "preset", "pattern", "ribs", "rib_profile",
                    "facets", "depth", "twist", "socket", "hole", "spokes", "clearance", "lip"):
            setattr(self.settings, "lamp_shade_" + key, options[key])
        self.settings.lamp_shade_points = lamp_shade.points_text(options["points"])
        self.settings.save()
        made = self.make_lamp_shade_model(options)
        self.setFocus()
        return made

    def make_lamp_shade_model(self, options):
        """The shade and its ring side by side on the bed as they print: one undo step, next to the
        model."""
        self.set_mode("3d")
        doc = self.doc
        size = {k: options[k] for k in ("height", "diameter", "wall", "preset", "points", "pattern",
                                        "ribs", "rib_profile", "facets", "depth", "twist",
                                        "socket", "hole", "spokes", "clearance", "lip")}
        size["bed"] = self.plate_bed()
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the lamp shade…"))
            made = lamp_shade.lamp_shade(**size)
            for _name, m in made:
                if m.status() != mf.Error.NoError or m.is_empty():
                    raise ValueError(tr("the result is not a valid volume"))
            boxes = [np.asarray(m.bounding_box(), dtype=float) for _name, m in made]
            left, right = min(b[0] for b in boxes), max(b[3] for b in boxes)
            x = (0.5 * bx - 0.5 * (right - left)) if bb is None else float(bb[1][0]) + 10.0
            y = 0.5 * by - 0.5 * (min(b[1] for b in boxes) + max(b[4] for b in boxes))
            z = -min(b[2] for b in boxes)
            return [(name, m.translate((x - left, y, z))) for name, m in made]

        def done(made):
            doc.checkpoint()                # one undo takes the shade away again
            groups = [ops.group_from_manifold(doc, m, self.settings.current_color, name)
                      for name, m in made]
            doc.set_selection([("g", g.id, g.id) for g in groups])
            doc.notify()
            self.view.set_status(tr("Lamp shade and holder ring added."))

        def failed(exc):
            self.view.set_status(tr("Lamp shade failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the lamp shade…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ lithophane
    def lithophane_dialog(self):
        """Draw > Parts > Home and Desk > Lithophane…: a plate whose thickness is the brightness of
           a photo."""
        dlg = LithophaneDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        for key in ("image", "width", "thin", "thick", "border", "pixel", "invert"):
            setattr(self.settings, "lithophane_" + key, options[key])
        self.settings.save()
        made = self.make_lithophane_model(options)
        self.setFocus()
        return made

    def make_lithophane_model(self, options):
        """The plate standing up as it prints: one undo step, next to the model.

        The picture is read in the worker, not here: a photo off a phone is tens of millions of
        pixels and the plate is built from every one of them. The group is named after the picture,
        because that is the photo the user recognises.
        """
        self.set_mode("3d")
        doc = self.doc
        size = {k: options[k] for k in ("width", "thin", "thick", "border", "invert", "pixel")}
        path = options["image"]
        name = os.path.splitext(os.path.basename(path))[0] or tr("Lithophane")
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the lithophane…"))
            m = lithophane.lithophane(lithophane_pixels(path), **size)
            if m.status() != mf.Error.NoError or m.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            lo, hi = np.asarray(m.bounding_box()[:3]), np.asarray(m.bounding_box()[3:])
            mid = 0.5 * (lo + hi)
            x = 0.5 * bx if bb is None else float(bb[1][0]) + 10.0 + 0.5 * (hi[0] - lo[0])
            return m.translate((x - mid[0], 0.5 * by - mid[1], -lo[2]))

        def done(m):
            doc.checkpoint()                # one undo takes the plate away again
            g = ops.group_from_manifold(doc, m, self.settings.current_color, name)
            doc.set_selection([("g", g.id, g.id)])
            doc.notify()
            self.view.set_status(tr("Lithophane added."))

        def failed(exc):
            self.view.set_status(tr("Lithophane failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the lithophane…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ hex key holder
    def hex_key_holder_dialog(self):
        """Draw > Parts > Storage > Hex Key Holder…: a block that stands a set of Allen keys
           upright."""
        dlg = HexKeyHolderDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.hex_key_holder_sizes = options["sizes_mm"]
        for key in ("clearance", "depth", "gap", "margin", "steps", "labels"):
            setattr(self.settings, "hex_key_holder_" + key, options[key])
        self.settings.save()
        made = self.make_hex_key_holder_model(options)
        self.setFocus()
        return made

    def make_hex_key_holder_model(self, options):
        """The holder standing on its bottom as it prints: one undo step, next to the model."""
        self.set_mode("3d")
        doc = self.doc
        size = {k: options[k] for k in ("sizes_mm", "clearance", "depth", "gap", "margin",
                                        "steps", "labels")}
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the hex key holder…"))
            m = hex_key_holder.hex_key_holder(**size)
            if m.status() != mf.Error.NoError or m.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            lo, hi = np.asarray(m.bounding_box()[:3]), np.asarray(m.bounding_box()[3:])
            mid = 0.5 * (lo + hi)
            x = 0.5 * bx if bb is None else float(bb[1][0]) + 10.0 + 0.5 * (hi[0] - lo[0])
            return m.translate((x - mid[0], 0.5 * by - mid[1], -lo[2]))

        def done(m):
            doc.checkpoint()                # one undo takes the holder away again
            g = ops.group_from_manifold(doc, m, self.settings.current_color, tr("Hex key holder"))
            doc.set_selection([("g", g.id, g.id)])
            doc.notify()
            self.view.set_status(tr("Hex key holder added."))

        def failed(exc):
            self.view.set_status(tr("Hex key holder failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the hex key holder…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ screw-top jar
    def screw_jar_dialog(self):
        """Draw > Parts > Storage > Screw-Top Jar…: a round jar and the lid that screws onto it."""
        dlg = ScrewJarDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        for key in ("diameter", "height", "wall", "pitch", "thread_len", "clearance", "grip"):
            setattr(self.settings, "screw_jar_" + key, options[key])
        self.settings.save()
        made = self.make_screw_jar_model(options)
        self.setFocus()
        return made

    def make_screw_jar_model(self, options):
        """The jar and its lid on the bed as they print: one undo step, next to the model."""
        self.set_mode("3d")
        doc = self.doc
        size = {k: options[k] for k in ("diameter", "height", "wall", "pitch", "thread_len",
                                        "clearance", "grip")}
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the screw-top jar…"))
            made = screw_jar.screw_jar(**size)
            for m in made:
                if m.status() != mf.Error.NoError or m.is_empty():
                    raise ValueError(tr("the result is not a valid volume"))
            boxes = [np.asarray(m.bounding_box(), dtype=float) for m in made]
            left, right = min(b[0] for b in boxes), max(b[3] for b in boxes)
            x = (0.5 * bx - 0.5 * (right - left)) if bb is None else float(bb[1][0]) + 10.0
            y = 0.5 * by - 0.5 * (min(b[1] for b in boxes) + max(b[4] for b in boxes))
            z = -min(b[2] for b in boxes)
            return [m.translate((x - left, y, z)) for m in made]

        def done(made):
            doc.checkpoint()                # one undo takes the jar away again
            names = (tr("Jar"), tr("Lid"))
            groups = [ops.group_from_manifold(doc, m, self.settings.current_color, names[i])
                      for i, m in enumerate(made)]
            doc.set_selection([("g", g.id, g.id) for g in groups])
            doc.notify()
            self.view.set_status(tr("Screw-top jar and lid added."))

        def failed(exc):
            self.view.set_status(tr("Screw-top jar failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the screw-top jar…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ bag clip
    def bag_clip_dialog(self):
        """Draw > Parts > Home and Desk > Bag Clip…: a flat spring clip that closes a bag."""
        dlg = BagClipDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        for key in ("length", "arm", "thickness", "gap", "loop", "teeth"):
            setattr(self.settings, "bag_clip_" + key, options[key])
        self.settings.save()
        made = self.make_bag_clip_model(options)
        self.setFocus()
        return made

    def make_bag_clip_model(self, options):
        """The clip lying flat as it prints: one undo step, next to the model."""
        self.set_mode("3d")
        doc = self.doc
        size = {k: options[k] for k in ("length", "arm", "thickness", "gap", "loop", "teeth")}
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the bag clip…"))
            m = bag_clip.bag_clip(**size)
            if m.status() != mf.Error.NoError or m.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            lo, hi = np.asarray(m.bounding_box()[:3]), np.asarray(m.bounding_box()[3:])
            mid = 0.5 * (lo + hi)
            x = 0.5 * bx if bb is None else float(bb[1][0]) + 10.0 + 0.5 * (hi[0] - lo[0])
            return m.translate((x - mid[0], 0.5 * by - mid[1], -lo[2]))

        def done(m):
            doc.checkpoint()                # one undo takes the clip away again
            g = ops.group_from_manifold(doc, m, self.settings.current_color, tr("Bag clip"))
            doc.set_selection([("g", g.id, g.id)])
            doc.notify()
            self.view.set_status(tr("Bag clip added."))

        def failed(exc):
            self.view.set_status(tr("Bag clip failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the bag clip…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ coaster
    def coaster_dialog(self):
        """Draw > Parts > Home and Desk > Coaster…: a flat plate with a rim that catches what runs
           down a glass."""
        dlg = CoasterDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        for key in ("shape", "size", "thickness", "rim", "pattern"):
            setattr(self.settings, "coaster_" + key, options[key])
        self.settings.save()
        made = self.make_coaster_model(options)
        self.setFocus()
        return made

    def make_coaster_model(self, options):
        """The coaster lying flat as it prints: one undo step, next to the model."""
        self.set_mode("3d")
        doc = self.doc
        size = {k: options[k] for k in ("shape", "size", "thickness", "rim", "pattern")}
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the coaster…"))
            m = coaster.coaster(**size)
            if m.status() != mf.Error.NoError or m.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            lo, hi = np.asarray(m.bounding_box()[:3]), np.asarray(m.bounding_box()[3:])
            mid = 0.5 * (lo + hi)
            x = 0.5 * bx if bb is None else float(bb[1][0]) + 10.0 + 0.5 * (hi[0] - lo[0])
            return m.translate((x - mid[0], 0.5 * by - mid[1], -lo[2]))

        def done(m):
            doc.checkpoint()                # one undo takes the coaster away again
            g = ops.group_from_manifold(doc, m, self.settings.current_color, tr("Coaster"))
            doc.set_selection([("g", g.id, g.id)])
            doc.notify()
            self.view.set_status(tr("Coaster added."))

        def failed(exc):
            self.view.set_status(tr("Coaster failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the coaster…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ filament clip
    def filament_clip_dialog(self):
        """Draw > Parts > Mechanical > Filament Clip…: a clip on the rim of a spool that holds the
           thread."""
        dlg = FilamentClipDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        for key in ("flange", "filament", "count", "thickness"):
            setattr(self.settings, "filament_clip_" + key, options[key])
        self.settings.save()
        made = self.make_filament_clip_model(options)
        self.setFocus()
        return made

    def make_filament_clip_model(self, options):
        """The filament clip lying flat as it prints: one undo step, next to the model."""
        self.set_mode("3d")
        doc = self.doc
        size = {k: options[k] for k in ("flange", "filament", "count", "thickness")}
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the filament clip…"))
            m = filament_clip.filament_clip(**size)
            if m.status() != mf.Error.NoError or m.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            lo, hi = np.asarray(m.bounding_box()[:3]), np.asarray(m.bounding_box()[3:])
            mid = 0.5 * (lo + hi)
            x = 0.5 * bx if bb is None else float(bb[1][0]) + 10.0 + 0.5 * (hi[0] - lo[0])
            return m.translate((x - mid[0], 0.5 * by - mid[1], -lo[2]))

        def done(m):
            doc.checkpoint()                # one undo takes the clip away again
            g = ops.group_from_manifold(doc, m, self.settings.current_color, tr("Filament clip"))
            doc.set_selection([("g", g.id, g.id)])
            doc.notify()
            self.view.set_status(tr("Filament clip added."))

        def failed(exc):
            self.view.set_status(tr("Filament clip failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the filament clip…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ plant label
    def plant_label_dialog(self):
        """Draw > Parts > Home and Desk > Plant Label…: a stake for a pot whose head carries a
           name."""
        dlg = PlantLabelDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        for key in ("text", "width", "head", "stake", "thickness", "raised"):
            setattr(self.settings, "plant_label_" + key, options[key])
        self.settings.save()
        made = self.make_plant_label_model(options)
        self.setFocus()
        return made

    def make_plant_label_model(self, options):
        """The plant label lying flat as it prints: one undo step, next to the model.

        The name is hundreds of contours and the letters are a boolean with the plate, so the
        label is built in the background, like the filament clip, and the window keeps responding.
        It lies on the bed in the middle of the free bed, or on the free place 10 mm to the right
        of what is already in the model, so a second label does not land in the first one. The
        group is named after the text, because that is the plant the user typed.
        """
        self.set_mode("3d")
        doc = self.doc
        size = {k: options[k] for k in ("text", "width", "head", "stake", "thickness", "raised")}
        name = str(options["text"]).strip() or tr("Plant label")
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the plant label…"))
            m = plant_label.plant_label(**size)
            if m.status() != mf.Error.NoError or m.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            lo, hi = np.asarray(m.bounding_box()[:3]), np.asarray(m.bounding_box()[3:])
            mid = 0.5 * (lo + hi)
            x = 0.5 * bx if bb is None else float(bb[1][0]) + 10.0 + 0.5 * (hi[0] - lo[0])
            return m.translate((x - mid[0], 0.5 * by - mid[1], -lo[2]))

        def done(m):
            doc.checkpoint()                # one undo takes the label away again
            g = ops.group_from_manifold(doc, m, self.settings.current_color, name)
            doc.set_selection([("g", g.id, g.id)])
            doc.notify()
            self.view.set_status(tr("Plant label added."))

        def failed(exc):
            self.view.set_status(tr("Plant label failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the plant label…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ cookie cutter
    def cookie_cutter_dialog(self):
        """Draw > Parts > Home and Desk > Cookie Cutter…: a closed outline turned into a cutter you
           press."""
        dlg = CookieCutterDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        for key in ("source", "text", "family", "bold", "file", "width", "wall", "height",
                    "flange", "flange_thickness", "edge", "stamp"):
            setattr(self.settings, "cookie_cutter_" + key, options[key])
        self.settings.save()
        made = self.make_cookie_cutter_model(options)
        self.setFocus()
        return made

    def make_cookie_cutter_model(self, options):
        """The cutter standing on its flange as it prints: one undo step, the middle of the bed.

        The outline of a drawing is thousands of points and a cutter is two offsets of every one of
        them, so the cutter is built in the background like the plant label and the window keeps
        responding. The drawing is read there too, while the shapes of the worksheet were taken when
        the dialog opened, so nothing of the model is read while the cutter is built and the
        worksheet can go on being edited. The cutter stands in the middle of the bed with its flange
        down, because that is how it prints and how it is pressed. Without closed shapes there is no
        worksheet source to make a cutter of, which is why that choice stands greyed out in the
        dialog; a command that is handed that source anyway says so and leaves the model alone.
        """
        self.set_mode("3d")
        doc = self.doc
        if str(options["source"]) == "sheet" and not options["shapes"]:
            self.view.set_status(tr("The cookie cutter needs closed shapes selected on the "
                                    "worksheet."))
            return None
        spec = cookie_cutter.Spec(source=str(options["source"]), text=str(options["text"]),
                                  family=str(options["family"]), bold=bool(options["bold"]),
                                  file=str(options["file"]), sheet=tuple(options["shapes"]),
                                  width=float(options["width"]), wall=float(options["wall"]),
                                  height=float(options["height"]), flange=float(options["flange"]),
                                  flange_thickness=float(options["flange_thickness"]),
                                  edge=bool(options["edge"]), stamp=bool(options["stamp"]))
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the cookie cutter…"))
            m = cookie_cutter.cookie_cutter(spec)
            if m.status() != mf.Error.NoError or m.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            lo, hi = np.asarray(m.bounding_box()[:3]), np.asarray(m.bounding_box()[3:])
            mid = 0.5 * (lo + hi)
            return m.translate((0.5 * bx - mid[0], 0.5 * by - mid[1], -lo[2]))

        def done(m):
            doc.checkpoint()                # one undo takes the cutter away again
            g = ops.group_from_manifold(doc, m, self.settings.current_color, tr("Cookie cutter"))
            doc.set_selection([("g", g.id, g.id)])
            doc.notify()
            self.view.set_status(tr("Cookie cutter added."))

        def failed(exc):
            self.view.set_status(tr("Cookie cutter failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the cookie cutter…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ desk hook
    def desk_hook_dialog(self):
        """Draw > Parts > Home and Desk > Desk Hook…: a hook that slides over the edge of a desk
           top."""
        dlg = DeskHookDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        for key in ("desk", "grip", "drop", "hook", "wall", "width"):
            setattr(self.settings, "desk_hook_" + key, options[key])
        self.settings.save()
        made = self.make_desk_hook_model(options)
        self.setFocus()
        return made

    def make_desk_hook_model(self, options):
        """The desk hook standing as it prints: one undo step, next to the model.

        The profile is rounded twice over and a hook for a thick desk is well over a hundred
        millimetres across, so it is built in the background like the plant label and the window
        keeps responding. It stands on the bed in the middle of the free bed, or on the free place
        10 mm to the right of what is already in the model, so a second hook does not land in the
        first one.
        """
        self.set_mode("3d")
        doc = self.doc
        size = {k: options[k] for k in ("desk", "grip", "drop", "hook", "wall", "width")}
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the desk hook…"))
            m = desk_hook.desk_hook(**size)
            if m.status() != mf.Error.NoError or m.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            lo, hi = np.asarray(m.bounding_box()[:3]), np.asarray(m.bounding_box()[3:])
            mid = 0.5 * (lo + hi)
            x = 0.5 * bx if bb is None else float(bb[1][0]) + 10.0 + 0.5 * (hi[0] - lo[0])
            return m.translate((x - mid[0], 0.5 * by - mid[1], -lo[2]))

        def done(m):
            doc.checkpoint()                # one undo takes the hook away again
            g = ops.group_from_manifold(doc, m, self.settings.current_color, tr("Desk hook"))
            doc.set_selection([("g", g.id, g.id)])
            doc.notify()
            self.view.set_status(tr("Desk hook added."))

        def failed(exc):
            self.view.set_status(tr("Desk hook failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the desk hook…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ door wedge
    def door_wedge_dialog(self):
        """Draw > Parts > Home and Desk > Door Wedge…: a wedge you push under a door to hold it
           open."""
        dlg = DoorWedgeDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        for key in ("length", "height", "tip", "width", "ridges", "hole"):
            setattr(self.settings, "door_wedge_" + key, options[key])
        self.settings.save()
        made = self.make_door_wedge_model(options)
        self.setFocus()
        return made

    def make_door_wedge_model(self, options):
        """The door wedge lying as it prints: one undo step, next to the model.

        A wedge for a thick door is well over a hundred millimetres long and its slope carries a
        row of teeth, so it is built in the background like the desk hook and the window keeps
        responding. It stands on the bed in the middle of the free bed, or on the free place 10 mm
        to the right of what is already in the model, so a second wedge does not land in the first.
        """
        self.set_mode("3d")
        doc = self.doc
        size = {k: options[k] for k in ("length", "height", "tip", "width", "ridges", "hole")}
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the door wedge…"))
            m = door_wedge.door_wedge(**size)
            if m.status() != mf.Error.NoError or m.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            lo, hi = np.asarray(m.bounding_box()[:3]), np.asarray(m.bounding_box()[3:])
            mid = 0.5 * (lo + hi)
            x = 0.5 * bx if bb is None else float(bb[1][0]) + 10.0 + 0.5 * (hi[0] - lo[0])
            return m.translate((x - mid[0], 0.5 * by - mid[1], -lo[2]))

        def done(m):
            doc.checkpoint()                # one undo takes the wedge away again
            g = ops.group_from_manifold(doc, m, self.settings.current_color, tr("Door wedge"))
            doc.set_selection([("g", g.id, g.id)])
            doc.notify()
            self.view.set_status(tr("Door wedge added."))

        def failed(exc):
            self.view.set_status(tr("Door wedge failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the door wedge…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ soap dish
    def soap_dish_dialog(self):
        """Draw > Parts > Home and Desk > Soap Dish…: a dish a bar of soap lies on while the water
           runs off it."""
        dlg = SoapDishDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        for key in ("length", "width", "rim", "wall", "ribs"):
            setattr(self.settings, "soap_dish_" + key, options[key])
        self.settings.save()
        made = self.make_soap_dish_model(options)
        self.setFocus()
        return made

    def make_soap_dish_model(self, options):
        """The soap dish flat on the bed as it prints: one undo step, next to the model.

        A dish for a wide bar of soap is well over a hundred millimetres across and its floor is
        cut full of drain slots, so it is built in the background like the desk hook and the window
        keeps responding. It stands on the bed in the middle of the free bed, or on the free place
        10 mm to the right of what is already in the model, so a second dish does not land in the
        first one.
        """
        self.set_mode("3d")
        doc = self.doc
        size = {k: options[k] for k in ("length", "width", "rim", "wall", "ribs")}
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the soap dish…"))
            m = soap_dish.soap_dish(**size)
            if m.status() != mf.Error.NoError or m.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            lo, hi = np.asarray(m.bounding_box()[:3]), np.asarray(m.bounding_box()[3:])
            mid = 0.5 * (lo + hi)
            x = 0.5 * bx if bb is None else float(bb[1][0]) + 10.0 + 0.5 * (hi[0] - lo[0])
            return m.translate((x - mid[0], 0.5 * by - mid[1], -lo[2]))

        def done(m):
            doc.checkpoint()                # one undo takes the dish away again
            g = ops.group_from_manifold(doc, m, self.settings.current_color, tr("Soap dish"))
            doc.set_selection([("g", g.id, g.id)])
            doc.notify()
            self.view.set_status(tr("Soap dish added."))

        def failed(exc):
            self.view.set_status(tr("Soap dish failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the soap dish…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ pen cup
    def pen_cup_dialog(self):
        """Draw > Parts > Home and Desk > Pen Cup…: a round cup for pens with a band of windows in
           its wall."""
        dlg = PenCupDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        for key in ("diameter", "height", "wall", "floor", "windows", "columns"):
            setattr(self.settings, "pen_cup_" + key, options[key])
        self.settings.save()
        made = self.make_pen_cup_model(options)
        self.setFocus()
        return made

    def make_pen_cup_model(self, options):
        """The pen cup standing on its floor as it prints: one undo step, next to the model.

        A wide cup carries a band of several hundred diamonds and every one of them is a cut through
        the wall, so it is built in the background like the soap dish and the window keeps
        responding. It stands in the middle of the free bed, or on the free place 10 mm to the right
        of what is already in the model, so a second cup does not land in the first one.
        """
        self.set_mode("3d")
        doc = self.doc
        size = {k: options[k] for k in ("diameter", "height", "wall", "floor", "windows",
                                        "columns")}
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the pen cup…"))
            m = pen_cup.pen_cup(**size)
            if m.status() != mf.Error.NoError or m.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            lo, hi = np.asarray(m.bounding_box()[:3]), np.asarray(m.bounding_box()[3:])
            mid = 0.5 * (lo + hi)
            x = 0.5 * bx if bb is None else float(bb[1][0]) + 10.0 + 0.5 * (hi[0] - lo[0])
            return m.translate((x - mid[0], 0.5 * by - mid[1], -lo[2]))

        def done(m):
            doc.checkpoint()                # one undo takes the cup away again
            g = ops.group_from_manifold(doc, m, self.settings.current_color, tr("Pen cup"))
            doc.set_selection([("g", g.id, g.id)])
            doc.notify()
            self.view.set_status(tr("Pen cup added."))

        def failed(exc):
            self.view.set_status(tr("Pen cup failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the pen cup…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ kaleidoscope
    def kaleidoscope_dialog(self):
        """Draw > Parts > Home and Desk > Kaleidoscope…: a tube of mirror strips with a cell for
           beads."""
        dlg = KaleidoscopeDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        for key in ("mirror_w", "length", "mirror_t", "mirrors", "wall", "fit"):
            setattr(self.settings, "kaleidoscope_" + key, options[key])
        self.settings.save()
        made = self.make_kaleidoscope_model(options)
        self.setFocus()
        return made

    def make_kaleidoscope_model(self, options):
        """The kaleidoscope on the bed as it prints: one undo step, next to the model.

        The tube carries a thread of many turns and the cell its inside thread, so they are built in
        the background like the pen cup and the window keeps responding. The three pieces stand in
        the middle of the free bed, or on the free place 10 mm to the right of what is already in
        the model, so a second kaleidoscope does not land in the first one.
        """
        self.set_mode("3d")
        doc = self.doc
        size = {k: options[k] for k in ("mirror_w", "length", "mirror_t", "mirrors", "wall", "fit")}
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the kaleidoscope…"))
            m = kaleidoscope.kaleidoscope(**size)
            if m.status() != mf.Error.NoError or m.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            lo, hi = np.asarray(m.bounding_box()[:3]), np.asarray(m.bounding_box()[3:])
            mid = 0.5 * (lo + hi)
            x = 0.5 * bx if bb is None else float(bb[1][0]) + 10.0 + 0.5 * (hi[0] - lo[0])
            return m.translate((x - mid[0], 0.5 * by - mid[1], -lo[2]))

        def done(m):
            doc.checkpoint()                # one undo takes the kaleidoscope away again
            g = ops.group_from_manifold(doc, m, self.settings.current_color, tr("Kaleidoscope"))
            doc.set_selection([("g", g.id, g.id)])
            doc.notify()
            self.view.set_status(tr("Kaleidoscope added."))

        def failed(exc):
            self.view.set_status(tr("Kaleidoscope failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the kaleidoscope…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ wind meter
    def wind_meter_dialog(self):
        """Draw > Parts > Home and Desk > Wind Meter…: a cup anemometer that turns on a 608
           skate bearing, with a magnet the reed switch counts."""
        dlg = WindMeterDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        for key in ("cup", "arm", "cups", "wall", "magnet_d", "magnet_h"):
            setattr(self.settings, "wind_meter_" + key, options[key])
        self.settings.save()
        made = self.make_wind_meter_model(options)
        self.setFocus()
        return made

    def make_wind_meter_model(self, options):
        """The wind meter as it prints: the rotor and the post side by side on the bed, one undo
        step, next to the model.

        The cups are half spheres cut down the middle, so every one of them is a shell of several
        boolean cuts and the rotor is built in the background like the pen cup and the window keeps
        responding. It stands in the middle of the free bed, or on the free place 10 mm to the
        right of what is already in the model, so a second meter does not land in the first one.
        """
        self.set_mode("3d")
        doc = self.doc
        size = {k: options[k] for k in ("cup", "arm", "cups", "wall", "magnet_d", "magnet_h")}
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the wind meter…"))
            m = wind_meter.wind_meter(**size)
            if m.status() != mf.Error.NoError or m.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            lo, hi = np.asarray(m.bounding_box()[:3]), np.asarray(m.bounding_box()[3:])
            mid = 0.5 * (lo + hi)
            x = 0.5 * bx if bb is None else float(bb[1][0]) + 10.0 + 0.5 * (hi[0] - lo[0])
            return m.translate((x - mid[0], 0.5 * by - mid[1], -lo[2]))

        def done(m):
            doc.checkpoint()                # one undo takes the meter away again
            g = ops.group_from_manifold(doc, m, self.settings.current_color, tr("Wind meter"))
            doc.set_selection([("g", g.id, g.id)])
            doc.notify()
            self.view.set_status(tr("Wind meter added."))

        def failed(exc):
            self.view.set_status(tr("Wind meter failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the wind meter…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ cable comb
    def cable_comb_dialog(self):
        """Draw > Parts > Cables > Cable Comb…: a flat comb that keeps a bundle of cables side by
           side."""
        dlg = CableCombDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        for key in ("cables", "cable", "thickness", "snap"):
            setattr(self.settings, "cable_comb_" + key, options[key])
        self.settings.save()
        made = self.make_cable_comb_model(options)
        self.setFocus()
        return made

    def make_cable_comb_model(self, options):
        """The cable comb lying flat on the bed as it prints: one undo step, next to the model.

        A comb for the most cables it takes is well over two hundred millimetres long and every seat
        is a cut through the plate with its opening on top of it, so it is built in the background
        like the pen cup and the window keeps responding. It lies in the middle of the free bed, or on
        the free place 10 mm to the right of what is already in the model, so a second comb does not
        land in the first one.
        """
        self.set_mode("3d")
        doc = self.doc
        size = {k: options[k] for k in ("cables", "cable", "thickness", "snap")}
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the cable comb…"))
            m = cable_comb.cable_comb(**size)
            if m.status() != mf.Error.NoError or m.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            lo, hi = np.asarray(m.bounding_box()[:3]), np.asarray(m.bounding_box()[3:])
            mid = 0.5 * (lo + hi)
            x = 0.5 * bx if bb is None else float(bb[1][0]) + 10.0 + 0.5 * (hi[0] - lo[0])
            return m.translate((x - mid[0], 0.5 * by - mid[1], -lo[2]))

        def done(m):
            doc.checkpoint()                # one undo takes the comb away again
            g = ops.group_from_manifold(doc, m, self.settings.current_color, tr("Cable comb"))
            doc.set_selection([("g", g.id, g.id)])
            doc.notify()
            self.view.set_status(tr("Cable comb added."))

        def failed(exc):
            self.view.set_status(tr("Cable comb failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the cable comb…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ hose adapter
    def hose_adapter_dialog(self):
        """Draw > Parts > Mechanical > Hose Adapter…: a reducer between two hoses."""
        dlg = HoseAdapterDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        for key in ("d1", "d2", "wall", "barbs", "straight"):
            setattr(self.settings, "hose_" + key, options[key])
        self.settings.save()
        made = self.make_hose_adapter_model(options)
        self.setFocus()
        return made

    def make_hose_adapter_model(self, options):
        """The adapter standing upright as it prints: one undo step, next to the model."""
        self.set_mode("3d")
        doc = self.doc
        size = {k: options[k] for k in ("d1", "d2", "wall", "barbs", "straight")}
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the hose adapter…"))
            m = hose_adapter.hose_adapter(**size)
            if m.status() != mf.Error.NoError or m.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            lo, hi = np.asarray(m.bounding_box()[:3]), np.asarray(m.bounding_box()[3:])
            mid = 0.5 * (lo + hi)
            x = 0.5 * bx if bb is None else float(bb[1][0]) + 10.0 + 0.5 * (hi[0] - lo[0])
            return m.translate((x - mid[0], 0.5 * by - mid[1], -lo[2]))

        def done(m):
            doc.checkpoint()                # one undo takes the adapter away again
            g = ops.group_from_manifold(doc, m, self.settings.current_color, tr("Hose adapter"))
            doc.set_selection([("g", g.id, g.id)])
            doc.notify()
            self.view.set_status(tr("Hose adapter added."))

        def failed(exc):
            self.view.set_status(tr("Hose adapter failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the hose adapter…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ funnel adapter
    def _funnel_outline(self, options, prefix):
        """One end of the funnel, as the loft core reads it: a circle, a rectangle or a path."""
        kind = str(options.get(prefix + "_kind", "circle")).strip().lower()
        return loft.outline(kind, diameter=options.get(prefix + "_diameter"),
                            width=options.get(prefix + "_width"),
                            height=options.get(prefix + "_height"),
                            path=options.get(prefix + "_path"))

    def funnel_adapter_dialog(self):
        """Draw > Parts > Mechanical > Funnel / Adapter…: a hollow loft between two outlines."""
        dlg = FunnelAdapterDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        for key in ("bottom_kind", "bottom_diameter", "bottom_width", "bottom_height",
                    "top_kind", "top_diameter", "top_width", "top_height",
                    "height", "wall", "offset_x", "offset_y", "angle",
                    "spigot_bottom", "spigot_top", "flare"):
            setattr(self.settings, "loft_" + key, options[key])
        self.settings.save()
        made = self.make_funnel_adapter_model(options)
        self.setFocus()
        return made

    def make_funnel_adapter_model(self, options):
        """The funnel as it prints: one undo step, stood on its printable end next to the model."""
        self.set_mode("3d")
        doc = self.doc
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the funnel adapter…"))
            plan = loft.plan(self._funnel_outline(options, "bottom"),
                             self._funnel_outline(options, "top"),
                             height=options.get("height", 50.0),
                             wall=options.get("wall", loft.WALL_DEFAULT),
                             offset=(options.get("offset_x", 0.0),
                                     options.get("offset_y", 0.0)),
                             angle=options.get("angle", 0.0),
                             spigot_bottom=options.get("spigot_bottom", 0.0),
                             spigot_top=options.get("spigot_top", 0.0),
                             flare=options.get("flare", "smooth"))
            m = plan["manifold"]
            if m.status() != mf.Error.NoError or m.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            lo, hi = np.asarray(m.bounding_box()[:3]), np.asarray(m.bounding_box()[3:])
            mid = 0.5 * (lo + hi)
            x = 0.5 * bx if bb is None else float(bb[1][0]) + 10.0 + 0.5 * (hi[0] - lo[0])
            return m.translate((x - mid[0], 0.5 * by - mid[1], -lo[2]))

        def done(m):
            doc.checkpoint()                # one undo takes the funnel away again
            g = ops.group_from_manifold(doc, m, self.settings.current_color,
                                        tr("Funnel adapter"))
            doc.set_selection([("g", g.id, g.id)])
            doc.notify()
            self.view.set_status(tr("Funnel adapter added."))

        def failed(exc):
            self.view.set_status(tr("Funnel adapter failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the funnel adapter…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ hose clamp
    def hose_clamp_dialog(self):
        """Draw > Parts > Mechanical > Hose Clamp…: a ratchet band round a hose."""
        dlg = HoseClampDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        for key in ("diameter", "thickness", "width", "smaller", "larger", "squeeze",
                    "pitch", "material"):
            setattr(self.settings, "hose_clamp_" + key, options[key])
        self.settings.save()
        made = self.make_hose_clamp_model(options)
        self.setFocus()
        return made

    def make_hose_clamp_model(self, options):
        """The clamp lying flat as it prints: one undo step, next to the model."""
        self.set_mode("3d")
        doc = self.doc
        size = {k: options[k] for k in ("diameter", "thickness", "width", "smaller", "larger",
                                         "squeeze", "pitch", "material")}
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the hose clamp…"))
            m = hose_clamp.hose_clamp(**size)
            if m.status() != mf.Error.NoError or m.is_empty():
                raise ValueError(tr("the hose clamp did not become one valid volume"))
            lo, hi = np.asarray(m.bounding_box()[:3]), np.asarray(m.bounding_box()[3:])
            mid = 0.5 * (lo + hi)
            x = 0.5 * bx if bb is None else float(bb[1][0]) + 10.0 + 0.5 * (hi[0] - lo[0])
            return m.translate((x - mid[0], 0.5 * by - mid[1], -lo[2]))

        def done(m):
            doc.checkpoint()                # one undo takes the clamp away again
            g = ops.group_from_manifold(doc, m, self.settings.current_color, tr("Hose clamp"))
            doc.set_selection([("g", g.id, g.id)])
            doc.notify()
            self.view.set_status(tr("Hose clamp added."))

        def failed(exc):
            self.view.set_status(tr("Hose clamp failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the hose clamp…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ gridfinity
    def gridfinity_dialog(self):
        """Draw > Parts > Storage > Gridfinity…: a bin, a baseplate, or a baseplate for a drawer."""
        dlg = GridfinityDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        for key in ("kind", "cols", "rows", "units", "divisions", "lip", "magnets", "scoop",
                    "label"):
            setattr(self.settings, "grid_" + key, options[key])
        for key in ("drawer_w", "drawer_d", "clearance", "joints"):
            setattr(self.settings, "gridfinity_" + key, options[key])
        self.settings.save()
        made = self.make_gridfinity_model(options)
        self.setFocus()
        return made

    def make_gridfinity_model(self, options):
        """The bin, the baseplate or the baseplate for a drawer as printed parts: one undo step,
        next to the model."""
        if options["kind"] == "drawer":
            return self.make_drawer_baseplate(options)
        self.set_mode("3d")
        doc = self.doc
        kind = options["kind"]
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the Gridfinity part…"))
            if kind == "baseplate":
                m = gridfinity.gridfinity_baseplate(options["cols"], options["rows"])
            else:
                m = gridfinity.gridfinity_bin(options["cols"], options["rows"], options["units"],
                                              divisions=options["divisions"], lip=options["lip"],
                                              magnets=options["magnets"],
                                              scoop=options["scoop"], label=options["label"])
            if m.status() != mf.Error.NoError or m.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            lo, hi = np.asarray(m.bounding_box()[:3]), np.asarray(m.bounding_box()[3:])
            mid = 0.5 * (lo + hi)
            x = 0.5 * bx if bb is None else float(bb[1][0]) + 10.0 + 0.5 * (hi[0] - lo[0])
            return m.translate((x - mid[0], 0.5 * by - mid[1], -lo[2]))

        def done(m):
            doc.checkpoint()                # one undo takes the part away again
            name = tr("Gridfinity baseplate") if kind == "baseplate" else tr("Gridfinity bin")
            g = ops.group_from_manifold(doc, m, self.settings.current_color, name)
            doc.set_selection([("g", g.id, g.id)])
            doc.notify()
            self.view.set_status(tr("{name} added.").format(name=name))

        def failed(exc):
            self.view.set_status(tr("Gridfinity failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the Gridfinity part…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ tool insert
    def tool_insert_dialog(self):
        """Draw > Parts > Storage > Tool Insert…: a bin or a block with a pocket for every tool."""
        dlg = ToolInsertDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        for key in ("source", "file", "kind", "cols", "rows", "units", "length", "width",
                    "height", "clearance", "depth", "notches", "magnets", "scale"):
            setattr(self.settings, "tool_insert_" + key, options[key])
        self.settings.save()
        made = self.make_tool_insert_model(options)
        self.setFocus()
        return made

    def make_tool_insert_model(self, options):
        """The insert as it prints: one undo step, the middle of the bed, with the pockets up.

        A drawing of a tool is thousands of points and every pocket is an offset of all of them cut
        out of a bin, so the insert is built in the background like the cookie cutter and the window
        keeps responding. The drawing is read there too, while the shapes of the worksheet were
        taken when the dialog opened, so nothing of the model is read while the insert is built and
        the worksheet can go on being edited. It stands in the middle of the free bed, because that
        is where it prints.
        """
        self.set_mode("3d")
        doc = self.doc
        if str(options["source"]) == "sheet" and not options["shapes"]:
            self.view.set_status(tr("The tool insert needs closed shapes selected on the "
                                    "worksheet."))
            return None
        spec = tool_insert.Spec(source=str(options["source"]), file=str(options["file"]),
                                sheet=tuple(options["shapes"]), kind=str(options["kind"]),
                                cols=int(options["cols"]), rows=int(options["rows"]),
                                units=int(options["units"]), length=float(options["length"]),
                                width=float(options["width"]), height=float(options["height"]),
                                clearance=float(options["clearance"]),
                                depth=float(options["depth"]), notches=bool(options["notches"]),
                                magnets=bool(options["magnets"]), scale=float(options["scale"]))
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the tool insert…"))
            m = tool_insert.tool_insert(spec)
            if m.status() != mf.Error.NoError or m.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            lo, hi = np.asarray(m.bounding_box()[:3]), np.asarray(m.bounding_box()[3:])
            mid = 0.5 * (lo + hi)
            return m.translate((0.5 * bx - mid[0], 0.5 * by - mid[1], -lo[2]))

        def done(m):
            doc.checkpoint()                # one undo takes the insert away again
            g = ops.group_from_manifold(doc, m, self.settings.current_color, tr("Tool insert"))
            doc.set_selection([("g", g.id, g.id)])
            doc.notify()
            self.view.set_status(tr("Tool insert added."))

        def failed(exc):
            self.view.set_status(tr("Tool insert failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the tool insert…"), on_done=done,
                       on_error=failed)

    def make_drawer_baseplate(self, options):
        """A baseplate that fills a drawer, as the pieces it prints as: one undo step, laid out on
        the free bed.

        The drawer and the bed are what the dialog was given, and `gridfinity.fitted_baseplate`
        says into how many pieces the plate is cut and where the keys of its joints go, so the
        whole thing is built in the background like every other part. The pieces and the keys come
        as one group each, side by side on the bed with 5 mm between them and standing on `z = 0`,
        inside one checkpoint, so one undo takes all of them away again.
        """
        self.set_mode("3d")
        doc = self.doc
        drawer_w = float(options["drawer_w"])
        drawer_d = float(options["drawer_d"])
        joints = bool(options["joints"])
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size
        x_start = 0.0 if bb is None else min(float(bx), float(bb[1][0]) + 10.0)

        def work(report):
            report(0.1, tr("Building the Gridfinity part…"))
            parts = gridfinity.fitted_baseplate(drawer_w, drawer_d, bx, by,
                                                float(options["clearance"]), joints)
            for _name, m in parts:
                if m.status() != mf.Error.NoError or m.is_empty():
                    raise ValueError(tr("the result is not a valid volume"))
            low = np.asarray([m.bounding_box()[:3] for _n, m in parts], dtype=float)
            x, y, z = (float(v) for v in low.min(axis=0))
            return [(name, m.translate((x_start - x, -y, -z))) for name, m in parts]

        def done(parts):
            doc.checkpoint()                # one undo takes the whole plate away again
            groups = [ops.group_from_manifold(doc, m, self.settings.current_color, name)
                      for name, m in parts]
            doc.set_selection([("g", g.id, g.id) for g in groups])
            doc.notify()
            n_plate = sum(1 for name, _m in parts if name.startswith(tr("Gridfinity baseplate")))
            self.view.set_status(trn("{n} piece of the drawer baseplate and {k} key added.",
                                     "{n} pieces of the drawer baseplate and {k} keys added.",
                                     n_plate).format(n=n_plate, k=len(parts) - n_plate))

        def failed(exc):
            self.view.set_status(tr("Gridfinity failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the Gridfinity part…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ cable chain
    def cable_chain_dialog(self):
        """Draw > Parts > Cables > Cable Chain…: a drag chain printed in one piece."""
        dlg = CableChainDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.chain_width = float(options["width"])
        self.settings.chain_height = float(options["height"])
        self.settings.chain_wall = float(options["wall"])
        self.settings.chain_links = int(options["links"])
        self.settings.chain_bend = float(options.get("bend", 60.0))
        self.settings.save()
        made = self.make_cable_chain_model(options)
        self.setFocus()
        return made

    def make_cable_chain_model(self, options):
        """The chain as one printed part of loose links: one undo step, next to the model."""
        self.set_mode("3d")
        doc = self.doc
        size = {k: options[k] for k in ("width", "height", "wall", "links")}
        size["bend"] = float(options.get("bend", 60.0))
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the cable chain…"))
            m = cable_chain.cable_chain(**size)
            if m.status() != mf.Error.NoError or m.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            lo, hi = np.asarray(m.bounding_box()[:3]), np.asarray(m.bounding_box()[3:])
            mid = 0.5 * (lo + hi)
            x = 0.5 * bx if bb is None else float(bb[1][0]) + 10.0 + 0.5 * (hi[0] - lo[0])
            return m.translate((x - mid[0], 0.5 * by - mid[1], -lo[2]))

        def done(m):
            doc.checkpoint()                # one undo takes the chain away again
            g = ops.group_from_manifold(doc, m, self.settings.current_color, tr("Cable chain"))
            doc.set_selection([("g", g.id, g.id)])
            doc.notify()
            self.view.set_status(tr("Cable chain of {n} links added.").format(n=size["links"]))

        def failed(exc):
            self.view.set_status(tr("Cable chain failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the cable chain…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ bin wall rack
    def bin_rack_dialog(self):
        """Draw > Parts > Storage > Bin Wall Rack…: a plate on the wall with rails the bins hang
           on."""
        dlg = BinRackDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.rack_cols = int(options["cols"])
        self.settings.rack_rows = int(options["rows"])
        self.settings.rack_cell_w = float(options["cell_w"])
        self.settings.rack_cell_h = float(options["cell_h"])
        self.settings.rack_plate = float(options["plate"])
        self.settings.rack_screw = str(options["screw"])
        self.settings.rack_panel_cols = int(options.get("panel_cols", 0))
        self.settings.save()
        made = self.make_bin_rack_model(options)
        self.setFocus()
        return made

    def make_bin_rack_model(self, options):
        """The rack as printed parts, lying on their backs: one undo step, next to the model.

        Like the bin it is built in the background. A rack in panels gives one part per panel,
        10 mm apart from left to right; the row of them lies in the middle of the free bed or
        10 mm to the right of what is already in the model.
        """
        self.set_mode("3d")
        doc = self.doc
        size = {k: options[k] for k in ("cols", "rows", "cell_w", "cell_h", "plate", "screw")}
        size["panel_cols"] = int(options.get("panel_cols", 0))
        bb = doc.model_bbox()
        bx, by, _bz = self.settings.bed_size

        def work(report):
            report(0.1, tr("Building the bin wall rack…"))
            panels = bin_rack.bin_rack_panels(**size)
            for m in panels:
                if m.status() != mf.Error.NoError or m.is_empty():
                    raise ValueError(tr("the result is not a valid volume"))
            boxes = [np.asarray(m.bounding_box(), dtype=float) for m in panels]
            wide = sum(b[3] - b[0] for b in boxes) + 10.0 * (len(boxes) - 1)
            x = (0.5 * bx - 0.5 * wide) if bb is None else float(bb[1][0]) + 10.0
            placed = []
            for m, b in zip(panels, boxes):
                placed.append(m.translate((x - b[0], 0.5 * by - 0.5 * (b[1] + b[4]), -b[2])))
                x += b[3] - b[0] + 10.0
            return placed

        def done(panels):
            doc.checkpoint()                # one undo takes the rack away again
            groups = []
            for i, m in enumerate(panels):
                name = (tr("Bin wall rack") if len(panels) == 1
                        else tr("Bin wall rack {n}").format(n=i + 1))
                groups.append(ops.group_from_manifold(doc, m, self.settings.current_color, name))
            doc.set_selection([("g", g.id, g.id) for g in groups])
            doc.notify()
            if len(panels) == 1:
                self.view.set_status(tr("Bin wall rack added. Bins hang on it with Wall hook on."))
            else:
                self.view.set_status(tr("Bin wall rack added in {n} panels that slide together. "
                                        "Bins hang on it with Wall hook on.").format(n=len(panels)))

        def failed(exc):
            self.view.set_status(tr("Bin wall rack failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the bin wall rack…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ dogbone corners
    def ask_sheet_text(self):
        """Dialog of the 2D text tool: text, font, height and bold."""
        from .fonts import default_family, PREFERRED
        tool = self.sheet_view.tools["text"]
        dlg = QDialog(self)
        dlg.setWindowTitle(tr("Text on the Worksheet"))
        form = QFormLayout(dlg)
        ed = QLineEdit(tool.text or getattr(self, "_last_sheet_text", "Volura"))
        family = QComboBox()
        family.addItems(PREFERRED)
        if tool.family:
            family.setCurrentText(tool.family)
        elif default_family() in PREFERRED:
            family.setCurrentText(default_family())
        bold = QCheckBox(tr("Bold"))
        bold.setChecked(bool(tool.bold))
        h = QDoubleSpinBox()
        h.setRange(0.5, 2000)
        h.setDecimals(2)
        h.setSuffix(" mm")
        h.setValue(float(tool.height) if tool.height else 10.0)
        form.addRow(tr("Text"), ed)
        form.addRow(tr("Font"), family)
        form.addRow("", bold)
        form.addRow(tr("Cap height"), h)
        form.addRow(QLabel(tr("The letters are placed as closed outlines, with the holes\n"
                              "of o, a and e in them. Type a height in the Measurements box to "
                              "change it.")))
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        form.addRow(bb)
        if dlg.exec() != QDialog.Accepted or not ed.text().strip():
            return False
        self._last_sheet_text = ed.text()
        if not tool.set_text(ed.text(), family.currentText(), h.value(), bold.isChecked()):
            self.hint.setText(tr("This text gave no outlines; choose another font."))
            return False
        self.sheet_view.set_tool("text")
        self.sheet_view.setFocus()
        return True
    # ------------------------------------------------------------ solids
    def _in_selection_order(self, groups):
        """Groups in the order in which they were selected (SketchUp solid tools)."""
        order = {it: k for k, it in enumerate(self.doc.selection)}
        return sorted(groups, key=lambda g: order.get(("g", g.id, g.id), 0))

    def solid_op(self, op):
        groups = self._sel_groups(2)
        if not groups:
            return
        groups = self.unlocked(groups)
        if len(groups) < 2:
            return
        groups = self._in_selection_order(groups)
        self.doc.checkpoint()
        try:
            res = ops.boolean(self.doc, groups, op)
        except ValueError as e:
            self._failed(e)
            return
        self.doc.set_selection([("g", res.id, res.id)] if res else [])
        self.doc.notify()

    def outer_shell(self):
        """Tools > Outer Shell: only the outside of the selected groups."""
        groups = self.unlocked(self._sel_groups() or [])
        if not groups:
            return
        self.doc.checkpoint()
        try:
            res = ops.outer_shell(self.doc, groups)
        except ValueError as e:
            self._failed(e)
            return
        self.doc.set_selection([("g", res.id, res.id)] if res else [])
        self.doc.notify()
    # ------------------------------------------------------------ simplify model

    def simplify_model(self):
        """Tools > Simplify Model: fewer triangles on the selected groups."""
        groups = self.doc.selected_groups()
        if not groups:
            self.hint.setText(tr("Select the group(s) to simplify first."))
            return
        groups = self.unlocked(groups)
        if not groups:
            return
        self.simplify_groups(groups)

    def simplify_groups(self, groups):
        """Show the Simplify Model dialog for `groups` and apply the chosen quality."""
        dlg = SimplifyDialog(self, groups)
        if dlg.exec() != QDialog.Accepted:
            return None
        return self._run_simplify(groups, dlg.tolerance, dlg.manifolds)

    def _run_simplify(self, groups, tolerance, manifolds=None):
        """Simplify every group in the background, then swap the new geometry in with one
        checkpoint, so a single undo restores them all. `manifolds` ({group id: Manifold})
        are those the dialog already made for its estimate."""
        groups = [g for g in groups if not g.locked]
        manifolds = dict(manifolds or {})

        def work(report):
            # building the new faces and their render cache is the slow part: seconds
            # for a big model, so it happens here and the window keeps responding
            out = []
            for i, g in enumerate(groups):
                report(i / len(groups), tr("Simplifying {name}…").format(name=g.name))
                before, after, ents = ops.simplified(g, tolerance, manifolds.get(g.id))
                out.append((g, before, after, ents, GeoCache.build(ents),
                            ops.part_summary(g.name, g.color, ents, pool=True)))
            return out

        def done(out):
            self.doc.checkpoint()
            for g, _b, _a, ents, cache, summary in out:
                g.ents = ents
                self.view.engine.cache.put(cache)
                self.info.remember_part(g, summary)
            self.doc.notify()
            before = sum(o[1] for o in out)
            after = sum(o[2] for o in out)
            self.hint.setText(tr("Simplified: {n} fewer triangles ({before} -> {after}).")
                              .format(n=before - after, before=before, after=after))

        if not groups:
            return None
        return background.run(self, work, text=tr("Simplifying…"),
                              on_done=done, on_error=self._failed)
    # ------------------------------------------------------------ mouse ears

    def mouse_ears_dialog(self):
        """Tools > Print Tools > Mouse Ears…: thin discs on the bed under the sharp bottom
        corners of the selected groups, so those corners do not lift (warp) while printing."""
        gids = self._target_groups()
        if not gids:
            return
        dlg = QDialog(self)
        dlg.setWindowTitle(tr("Mouse Ears"))
        form = QFormLayout(dlg)
        dia_sp = self._spin(5.0, 30.0, self.settings.mouse_ear_diameter, 1, " mm", 0.5)
        hgt_sp = self._spin(0.1, 2.0, self.settings.mouse_ear_height, 2, " mm", 0.1)
        form.addRow(tr("Diameter"), dia_sp)
        form.addRow(tr("Height"), hgt_sp)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        form.addRow(bb)
        if dlg.exec() != QDialog.Accepted:
            return
        diameter, height = float(dia_sp.value()), float(hgt_sp.value())
        self.settings.mouse_ear_diameter = diameter
        self.settings.mouse_ear_height = height
        self.settings.save()
        self._run_mouse_ears(gids, diameter, height)

    # ------------------------------------------------------------ lattice infill

    def lattice_dialog(self):
        """3D Printing > Lattice Infill…: a gyroid sheet inside a shell of the selected
        parts, so a part prints with a fraction of the filament and warps less."""
        groups = self.unlocked(self.doc.selected_groups())
        if not groups:
            self.hint.setText(tr("Select the part(s) to fill with a lattice first."))
            return
        dlg = LatticeDialog(self, groups)
        if dlg.exec() != QDialog.Accepted:
            return
        self.settings.lattice_cell = dlg.cell
        self.settings.lattice_thickness = dlg.thickness
        self.settings.lattice_shell = dlg.shell
        self.settings.lattice_open_bottom = dlg.open_bottom
        self.settings.save()
        self._run_lattice([g.id for g in groups], dlg.cell, dlg.thickness, dlg.shell,
                          dlg.open_bottom, dlg.manifolds)

    # ------------------------------------------------------------ support volumes

    def add_support_blocker(self):
        """3D Printing > Add Support Blocker: a volume the support of the print may not enter."""
        self._add_support_volume(ops.ROLE_BLOCKER)

    def add_support_enforcer(self):
        """3D Printing > Add Support Enforcer: a volume that becomes support, also when the print
        has support switched off."""
        self._add_support_volume(ops.ROLE_ENFORCER)

    def add_modifier_volume(self):
        """3D Printing > Add Modifier Volume: a volume the parts inside it slice with its own Slice
        Settings, starting at 100 % infill so a cube around a screw hole makes that spot solid."""
        self._add_support_volume(ops.ROLE_MODIFIER)

    def _add_support_volume(self, role):
        """The cube all three volume commands put in the model: `ops.SUPPORT_VOLUME_MM` millimetres
        wide, against the first selected face - or standing on the middle of the bed when no face is
        selected - as one group with that role, selected so Move and Scale have something to grab at
        once. One undo step takes the whole volume back out of the model."""
        size = ops.SUPPORT_VOLUME_MM
        at = ops.support_volume_center(self.doc, size)
        if at is None:
            bx, by, _bz = self.settings.bed_size
            at = (bx / 2, by / 2, size / 2)
        man = ops.primitive("box", size, size, size).translate(
            tuple(float(c) - size / 2 for c in at))
        self.doc.checkpoint()
        name = tr(ops.ROLE_LABELS[role])
        g = ops.group_from_manifold(self.doc, man, self.settings.current_color,
                                    f"{name} {self.doc.group_counter}")
        self.doc.group_counter += 1
        ops.set_group_role(g, role)
        if role == ops.ROLE_MODIFIER:
            g.meta["mesh_settings"] = {"infill_sparse_density": 100}
        self.doc.active = ROOT
        self.doc.set_selection([("g", g.id, g.id)])
        self.doc.notify()
        self.set_tool("move")
        self.hint.setText(tr("{role} added. Move or scale it onto the place you mean.").format(
            role=name))

    # ------------------------------------------------------------ orient for printing

    def split_parts(self):
        groups = self._sel_groups()
        if not groups:
            return
        groups = self.unlocked(groups)
        if not groups:
            return
        self.doc.checkpoint()
        out = []
        for g in groups:
            out += [("g", p.id, p.id) for p in ops.split_parts(self.doc, g)]
        self.doc.set_selection(out)
        self.doc.notify()

    def _target_items(self):
        return list(self.doc.selection) or ops.whole_items(self.doc)

    def _target_groups(self):
        """The groups the target items refer to: the selected groups, plus the group that a
        selected face or edge belongs to, so that clicking a face of a part means the part.
        Loose geometry has no group and is left out; with nothing selected this is every
        visible group (see `whole_items`), so hidden groups are never touched."""
        gids, seen = [], set()
        for k, ctx, i in self._target_items():
            gid = ctx if k in ("f", "e") else (i if k == "g" else None)
            if gid is None or gid == ROOT or gid in seen or self.doc.group(gid) is None:
                continue
            seen.add(gid)
            gids.append(gid)
        return gids

    def drop_to_bed(self):
        items = self._target_items()
        if items:
            self.doc.checkpoint()
            ops.drop_to_bed(self.doc, items)
            self.doc.notify()

    def center_on_bed(self):
        items = self._target_items()
        if items:
            self.doc.checkpoint()
            ops.center_on_bed(self.doc, items, self.settings.bed_size)
            self.doc.notify()

    def mirror(self, axis):
        items = list(self.doc.selection)
        if items:
            self.doc.checkpoint()
            ops.mirror(self.doc, items, axis)
            self.doc.notify()
    # ------------------------------------------------------------ screw thread
    THREAD_KINDS = [(tr("External thread on cylinder"), "external"),
                    (tr("Internal thread in hole"), "internal"),
                    (tr("New bolt"), "bolt"), (tr("New nut or sleeve"), "nut")]

    def _thread_target(self, kind):
        """(ents, group, center, axis, radius, length) from the selection, or None.

        Valid: a selected circular end face (external thread) or the opening of a hole
        (internal thread), or a group that is a cylinder/sleeve."""
        want = "outer" if kind == "external" else "hole"
        doc = self.doc
        for k, ctx, i in list(doc.selection):
            if k != "f":
                continue
            ents = doc.ents(ctx)
            if ents is None:
                continue
            tc = threads.face_thread_context(ents, i, want)
            if tc is not None:
                return (ents, doc.group(ctx)) + tc
        for g in doc.selected_groups():
            tc = threads.group_thread_context(g.ents, want)
            if tc is not None:
                return (g.ents, g) + tc
        return None

    def thread_dialog(self, preset=None):
        kinds = self.THREAD_KINDS
        idx = next((i for i, (_, k) in enumerate(kinds) if k == preset), 0)
        dlg = QDialog(self)
        dlg.setWindowTitle(tr("Screw Thread"))
        form = QFormLayout(dlg)
        kind_cb = QComboBox()
        for label, _ in kinds:
            kind_cb.addItem(label)
        kind_cb.setCurrentIndex(idx)
        dia = QDoubleSpinBox()
        dia.setRange(1.0, 500.0)
        dia.setDecimals(2)
        dia.setSuffix(" mm")
        dia.setValue(8.0)
        pitch_cb = QComboBox()
        pitch_cb.setEditable(True)
        for p in sorted(threads.ISO_PITCH.values()):
            pitch_cb.addItem(f"{p:g}")
        len_sp = QDoubleSpinBox()
        len_sp.setRange(0.5, 2000.0)
        len_sp.setDecimals(2)
        len_sp.setSuffix(" mm")
        len_sp.setValue(20.0)
        clr_sp = QDoubleSpinBox()
        clr_sp.setRange(0.0, 2.0)
        clr_sp.setDecimals(2)
        clr_sp.setSingleStep(0.05)
        clr_sp.setSuffix(" mm")
        clr_sp.setValue(threads.DEFAULT_CLEARANCE)
        starts_sp = QSpinBox()
        starts_sp.setRange(1, 4)
        left_cb = QCheckBox(tr("Left-hand thread"))
        outer_sp = QDoubleSpinBox()
        outer_sp.setRange(2.0, 500.0)
        outer_sp.setDecimals(1)
        outer_sp.setSuffix(" mm")
        outer_sp.setValue(13.6)
        hex_cb = QCheckBox(tr("Hexagon (uncheck for a round sleeve)"))
        hex_cb.setChecked(True)
        mate_cb = QCheckBox(tr("Also make a matching nut/bolt"))
        form.addRow(tr("Kind"), kind_cb)
        form.addRow(tr("Diameter"), dia)
        form.addRow(tr("Pitch (ISO coarse, free to enter)"), pitch_cb)
        form.addRow(tr("Length / height"), len_sp)
        form.addRow(tr("Clearance"), clr_sp)
        form.addRow(tr("Number of starts"), starts_sp)
        form.addRow("", left_cb)
        form.addRow(tr("Outer size of nut/sleeve"), outer_sp)
        form.addRow("", hex_cb)
        form.addRow("", mate_cb)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        form.addRow(bb)

        def defaults(*_):
            kind = kinds[kind_cb.currentIndex()][1]
            tc = self._thread_target(kind) if kind in ("external", "internal") else None
            if tc is not None:
                dia.setValue(max(dia.minimum(), min(dia.maximum(), 2 * tc[4])))
                len_sp.setValue(max(len_sp.minimum(), min(len_sp.maximum(), tc[5])))
            pitch_cb.setEditText(f"{threads.iso_pitch(dia.value()):g}")
            outer_sp.setValue(round(min(outer_sp.maximum(), dia.value() * 1.7), 1))

        kind_cb.currentIndexChanged.connect(defaults)
        dia.valueChanged.connect(lambda v: outer_sp.setValue(
            round(min(outer_sp.maximum(), v * 1.7), 1)))
        defaults()
        if dlg.exec() != QDialog.Accepted:
            return
        kind = kinds[kind_cb.currentIndex()][1]
        try:
            pitch = float(pitch_cb.currentText().replace(",", "."))
        except ValueError:
            pitch = 0.0
        if pitch <= 0:
            pitch = threads.iso_pitch(dia.value())
        try:
            self._apply_thread(kind, dia.value(), pitch, len_sp.value(), clr_sp.value(),
                               starts_sp.value(), left_cb.isChecked(), outer_sp.value(),
                               hex_cb.isChecked(), mate_cb.isChecked())
        except ValueError as e:
            self.view.set_status(tr("Screw thread failed: {error}").format(error=e))

    def _mate_group(self, man, label, near_bb, dx):
        """Put a matching part next to the edited part and make a group of it."""
        lo, hi = np.asarray(near_bb[:3]), np.asarray(near_bb[3:])
        man = man.translate((hi[0] + dx, (lo[1] + hi[1]) / 2.0, lo[2]))
        return ops.group_from_manifold(self.doc, man, self.settings.current_color, label)

    def _apply_thread(self, kind, d, pitch, length, clearance, starts, left, outer_d,
                      hexagon, mate):
        doc = self.doc
        if kind in ("external", "internal"):
            t = self._thread_target(kind)
            if t is None:
                self.view.set_status(
                    tr("First select a group (or its circular face) with a cylinder.")
                    if kind == "external" else
                    tr("First select a group (or the face with the opening) with a hole."))
                return
            ents, g, center, axis, radius, depth = t
            if g is not None and g.locked:
                self.warn_locked()
                return
            m = ents.to_manifold()
            if m.status() != mf.Error.NoError or m.is_empty():
                self.view.set_status(tr("This part is not a closed volume."))
                return
            near = g.name if g else tr("Loose geometry")
            if kind == "external":
                res = threads.external_on(m, center, axis, radius, length, pitch=pitch,
                                          starts=starts, left=left)
                message = (tr("External thread M{d:g}x{p:g} put on {near} including a matching "
                              "part.") if mate else
                           tr("External thread M{d:g}x{p:g} put on {near}."))
            else:
                res = threads.internal_in(m, center, axis, radius, length, clearance,
                                          pitch=pitch, starts=starts, left=left)
                message = (tr("Internal thread M{d:g}x{p:g} put on {near} including a matching "
                              "part.") if mate else
                           tr("Internal thread M{d:g}x{p:g} put on {near}."))
            if res.status() != mf.Error.NoError or res.is_empty():
                self.view.set_status(tr("Screw thread failed: the result is not a valid volume."))
                return
            doc.checkpoint()
            new_ents = Entities.from_manifold(res)
            if g is not None:
                g.ents = new_ents
            else:
                doc.root = new_ents
            sel = [] if g is None else [("g", g.id, g.id)]
            if mate:
                bb = res.bounding_box()
                if kind == "external":
                    nm = threads.nut(d, pitch, max(0.8 * d, 4 * pitch), outer_d, clearance,
                                     hex=hexagon, starts=starts, left=left)
                    mg = self._mate_group(nm, tr("Nut M{d:g}x{p:g}").format(d=d, p=pitch), bb,
                                          outer_d / 2 + 5)
                else:
                    nm = threads.thread_solid(d, pitch, max(length, 2 * d), starts=starts,
                                              left=left)
                    mg = self._mate_group(nm, tr("Bolt M{d:g}x{p:g}").format(d=d, p=pitch), bb,
                                          d + 5)
                if mg is not None:
                    sel.append(("g", mg.id, mg.id))
            doc.set_selection(sel)
            doc.notify()
            self.view.set_status(message.format(d=d, p=pitch, near=near))
            return

        if kind == "bolt":
            man = threads.thread_solid(d, pitch, length, starts=starts, left=left)
            label = tr("Bolt M{d:g}x{p:g}").format(d=d, p=pitch)
        else:
            man = threads.nut(d, pitch, length, outer_d, clearance, hex=hexagon,
                              starts=starts, left=left)
            label = (tr("Nut M{d:g}x{p:g}") if hexagon else tr("Sleeve M{d:g}x{p:g}")).format(
                d=d, p=pitch)
        if man.status() != mf.Error.NoError or man.is_empty():
            self.view.set_status(tr("Screw thread failed: invalid dimensions."))
            return
        doc.checkpoint()
        bx, by, _ = self.settings.bed_size
        lo, hi = np.asarray(man.bounding_box()[:3]), np.asarray(man.bounding_box()[3:])
        man = man.translate((bx / 2 - (lo[0] + hi[0]) / 2, by / 2 - (lo[1] + hi[1]) / 2, -lo[2]))
        g = ops.group_from_manifold(doc, man, self.settings.current_color, label)
        sel = [("g", g.id, g.id)]
        if mate:
            if kind == "bolt":
                nm = threads.nut(d, pitch, max(0.8 * d, 4 * pitch), outer_d, clearance,
                                 hex=hexagon, starts=starts, left=left)
                mate_label = (tr("Nut M{d:g}x{p:g}") if hexagon
                              else tr("Sleeve M{d:g}x{p:g}")).format(d=d, p=pitch)
                mg = self._mate_group(nm, mate_label, man.bounding_box(), outer_d / 2 + 5)
            else:
                nm = threads.thread_solid(d, pitch, max(2 * d, length), starts=starts, left=left)
                mg = self._mate_group(nm, tr("Bolt M{d:g}x{p:g}").format(d=d, p=pitch),
                                      man.bounding_box(), d + 5)
            if mg is not None:
                sel.append(("g", mg.id, mg.id))
        doc.active = ROOT
        doc.set_selection(sel)
        doc.notify()
        self.view.set_status((tr("{label} placed with a matching part.") if mate
                              else tr("{label} placed.")).format(label=label))
    # ------------------------------------------------------------ screw hole
    # (label, threads.SCREW_HOLE_KINDS identifier)
    SCREW_HOLE_KINDS = [(tr("Through"), "through"),
                        (tr("Counterbore"), "counterbore"),
                        (tr("Countersunk"), "countersink"),
                        (tr("Nut pocket"), "nutpocket"),
                        (tr("Heat-set insert"), "insert")]

    def _screw_hole_target(self):
        """(ents, group, center, axis, length) of the selected circular face, or None.

        The size of the circle does not matter, only its centre and the direction of the
        face: the user can draw any circle where the screw has to go."""
        doc = self.doc
        for k, ctx, i in list(doc.selection):
            if k != "f":
                continue
            ents, g = doc.ents(ctx), doc.group(ctx)
            if ents is None or g is None:
                continue
            tc = threads.face_thread_context(ents, i, "outer")
            if tc is not None:
                return (ents, g) + tc[:2] + tc[3:]
        return None

    def screw_hole_dialog(self):
        """Tools > Print Tools > Screw Hole…: a printable hole for a metric screw on the
        circle that is selected on a part: straight, with room for the head, for a nut or
        for a heat-set insert."""
        dlg = QDialog(self)
        dlg.setWindowTitle(tr("Screw Hole"))
        form = QFormLayout(dlg)
        sizes = sorted(threads.SCREW_HOLES, key=lambda s: float(s[1:]))
        size_cb = QComboBox()
        for size in sizes:
            size_cb.addItem(size)
        size_cb.setCurrentText(self.settings.screw_hole_size)
        kind_cb = QComboBox()
        for label, _ in self.SCREW_HOLE_KINDS:
            kind_cb.addItem(label)
        kind_cb.setCurrentIndex(next((i for i, (_, k) in enumerate(self.SCREW_HOLE_KINDS)
                                      if k == self.settings.screw_hole_kind), 0))
        clr_sp = self._spin(0.0, 1.0, self.settings.screw_hole_clearance, 2, " mm", 0.05)
        tear_cb = QCheckBox(tr("Teardrop for sideways holes"))
        tear_cb.setToolTip(tr("A 45° roof on a horizontal hole, so it prints without support"))
        tear_cb.setChecked(self.settings.screw_hole_teardrop)
        insert_lb = QLabel()
        form.addRow(tr("Screw size"), size_cb)
        form.addRow("", insert_lb)
        form.addRow(tr("Kind"), kind_cb)
        form.addRow("", tear_cb)
        form.addRow(tr("Clearance"), clr_sp)
        # how thick the part is under the circle that is selected, when there is one: an
        # insert that is longer than the part comes out at the back, which is worth saying
        # before the hole is cut
        target = self._screw_hole_target()
        thick = target[4] if target is not None else None

        def show_insert(*_):
            """The hole of the insert that is chosen: an insert only comes in some sizes, so
            the sizes without one drop out of the list while an insert is asked for."""
            kind = self.SCREW_HOLE_KINDS[kind_cb.currentIndex()][1]
            items = sizes if kind != "insert" else [s for s in sizes
                                                    if s in threads.HEAT_SET_INSERTS]
            if [size_cb.itemText(i) for i in range(size_cb.count())] != items:
                want, at = size_cb.currentText(), size_cb.currentIndex()
                size_cb.blockSignals(True)
                size_cb.clear()
                size_cb.addItems(items)
                i = size_cb.findText(want)
                size_cb.setCurrentIndex(i if i >= 0 else min(at, len(items) - 1))
                size_cb.blockSignals(False)
            form.setRowVisible(insert_lb, kind == "insert")
            if kind != "insert":
                insert_lb.clear()
                return
            top, bottom, insert_len = threads.HEAT_SET_INSERTS[size_cb.currentText()]
            text = tr("Insert hole Ø {top} → {bottom} mm, {depth} mm deep").format(
                top=f"{top:g}", bottom=f"{bottom:g}",
                depth=f"{insert_len + threads.INSERT_ROOM:g}")
            if thick is not None and thick < insert_len:
                text += "\n" + tr("The part is thinner than the insert ({n} mm).").format(
                    n=f"{round(thick, 2):g}")
            insert_lb.setText(text)

        kind_cb.currentIndexChanged.connect(show_insert)
        size_cb.currentTextChanged.connect(show_insert)
        show_insert()
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        form.addRow(bb)
        if dlg.exec() != QDialog.Accepted:
            return
        size = size_cb.currentText()
        label, kind = self.SCREW_HOLE_KINDS[kind_cb.currentIndex()]
        clearance = clr_sp.value()
        teardrop = bool(tear_cb.isChecked())
        self.settings.screw_hole_size = size
        self.settings.screw_hole_kind = kind
        self.settings.screw_hole_clearance = float(clearance)
        self.settings.screw_hole_teardrop = teardrop
        self.settings.save()
        self._apply_screw_hole(size, kind, label, clearance, teardrop=teardrop)

    def _apply_screw_hole(self, size, kind, label, clearance, teardrop=False):
        doc = self.doc
        t = self._screw_hole_target()
        if t is None:
            self.view.set_status(tr("First select the circle you drew where the screw goes."))
            return
        ents, g, center, axis, depth = t
        if g.locked:
            self.warn_locked()
            return

        def work(report):
            # cutting the hole in a big part is the slow part: seconds, so it happens here
            # and the window keeps responding
            report(0.1, tr("Cutting the hole…"))
            m = ents.to_manifold()
            if m.status() != mf.Error.NoError or m.is_empty():
                raise ValueError(tr("This part is not a closed volume."))
            res = threads.screw_hole(m, center, axis, depth, size, kind, clearance=clearance,
                                     segments=int(self.settings.circle_segments),
                                     teardrop=teardrop)
            if res.status() != mf.Error.NoError or res.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            return res

        def done(res):
            doc.checkpoint()              # one undo brings the part back as it was
            g.ents = Entities.from_manifold(res)
            doc.set_selection([("g", g.id, g.id)])
            doc.notify()
            self.view.set_status(tr("{size} {kind} hole cut in {name}.").format(
                size=size, kind=label.lower(), name=g.name))

        def failed(exc):
            self.view.set_status(tr("Screw hole failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Cutting the hole…"), on_done=done, on_error=failed)
    # ------------------------------------------------------------ clearance test

    def clearance_test_dialog(self):
        """Tools > Print Tools > Clearance Test…: a plate with a row of holes that grow by a
        step and a loose pin, so the user learns which clearance the printer likes."""
        dlg = QDialog(self)
        dlg.setWindowTitle(tr("Clearance Test"))
        form = QFormLayout(dlg)
        pin_sp = self._spin(2.0, 20.0, self.settings.clearance_test_pin, 1, " mm", 0.5)
        first_sp = self._spin(0.0, 1.0, self.settings.clearance_test_first, 2, " mm", 0.05)
        step_sp = self._spin(0.05, 0.5, self.settings.clearance_test_step, 2, " mm", 0.05)
        count_sp = QSpinBox()
        count_sp.setRange(2, 10)
        count_sp.setValue(self.settings.clearance_test_count)
        form.addRow(tr("Pin diameter"), pin_sp)
        form.addRow(tr("First clearance"), first_sp)
        form.addRow(tr("Step"), step_sp)
        form.addRow(tr("Number of holes"), count_sp)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        form.addRow(bb)
        if dlg.exec() != QDialog.Accepted:
            return
        pin_d, first = float(pin_sp.value()), float(first_sp.value())
        step, count = float(step_sp.value()), int(count_sp.value())
        self.settings.clearance_test_pin = pin_d
        self.settings.clearance_test_first = first
        self.settings.clearance_test_step = step
        self.settings.clearance_test_count = count
        self.settings.save()
        self._apply_clearance_test(pin_d, first, step, count)

    def _apply_clearance_test(self, pin_d, first, step, count):
        doc = self.doc
        # a clearance never grows past 2 mm, so the step is made smaller when the row would
        step = min(step, (2.0 - first) / max(1, count - 1))
        clearances = tuple(first + i * step for i in range(count))
        bb = doc.model_bbox()
        x0 = 0.0 if bb is None else float(bb[1][0]) + 10.0   # mm to the right of the model
        segments = int(self.settings.circle_segments)

        def work(report):
            # the letters of the labels are the slow part of a plate with many holes, so it
            # happens here and the window keeps responding
            report(0.1, tr("Building the clearance test…"))
            plate, pin = threads.clearance_test(pin_d=pin_d, clearances=clearances,
                                                segments=segments)
            for m in (plate, pin):
                if m.status() != mf.Error.NoError or m.is_empty():
                    raise ValueError(tr("the result is not a valid volume"))
            # the plate is drawn around its first hole: move the test to the free spot on the bed
            dx = x0 - float(np.asarray(plate.bounding_box())[0])
            return plate.translate((dx, 0.0, 0.0)), pin.translate((dx, 0.0, 0.0))

        def done(result):
            plate, pin = result
            doc.checkpoint()                # one undo takes the plate and the pin away
            color = self.settings.current_color
            new = [ops.group_from_manifold(doc, plate, color, tr("Clearance test")),
                   ops.group_from_manifold(doc, pin, color, tr("Clearance test pin"))]
            doc.set_selection([("g", g.id, g.id) for g in new])
            doc.notify()
            self.view.set_status(tr("Print it and use the clearance of the hole the pin "
                                    "fits best."))

        def failed(exc):
            self.view.set_status(tr("Clearance test failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the clearance test…"),
                       on_done=done, on_error=failed)
    # -------------------------------------------------------------- overhang test

    def overhang_test_dialog(self):
        """Tools > Print Tools > Overhang Test…: a plate of fins that lean further over, so the
        user learns up to which angle the printer prints an overhang without support."""
        dlg = QDialog(self)
        dlg.setWindowTitle(tr("Overhang Test"))
        form = QFormLayout(dlg)
        first_sp = self._spin(0.0, 85.0, self.settings.overhang_test_first, 0, " °", 5.0)
        step_sp = self._spin(1.0, 45.0, self.settings.overhang_test_step, 0, " °", 5.0)
        count_sp = QSpinBox()
        count_sp.setRange(1, 10)
        count_sp.setValue(self.settings.overhang_test_count)
        form.addRow(tr("First angle"), first_sp)
        form.addRow(tr("Step"), step_sp)
        form.addRow(tr("Number of fins"), count_sp)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        form.addRow(bb)
        if dlg.exec() != QDialog.Accepted:
            return
        first, step = float(first_sp.value()), float(step_sp.value())
        count = int(count_sp.value())
        self.settings.overhang_test_first = first
        self.settings.overhang_test_step = step
        self.settings.overhang_test_count = count
        self.settings.save()
        self._apply_overhang_test(first, step, count)

    def _apply_overhang_test(self, first, step, count):
        doc = self.doc
        # an overhang never leans past 85 degrees, so the step is made smaller when the row would
        step = min(step, (85.0 - first) / max(1, count - 1))
        angles = tuple(first + i * step for i in range(count))
        bb = doc.model_bbox()
        x0 = 0.0 if bb is None else float(bb[1][0]) + 10.0   # mm to the right of the model

        def work(report):
            # the letters of the labels are the slow part of a plate with many fins, so it
            # happens here and the window keeps responding
            report(0.1, tr("Building the overhang test…"))
            plate = threads.overhang_test(angles=angles)
            if plate.status() != mf.Error.NoError or plate.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            # the plate is drawn around its first fin: move the test to the free spot on the bed
            dx = x0 - float(np.asarray(plate.bounding_box())[0])
            return plate.translate((dx, 0.0, 0.0))

        def done(result):
            doc.checkpoint()                # one undo takes the plate away again
            new = ops.group_from_manifold(doc, result, self.settings.current_color,
                                          tr("Overhang test"))
            doc.set_selection([("g", new.id, new.id)])
            doc.notify()
            self.view.set_status(tr("Print it and read the largest angle that still came out "
                                    "clean."))

        def failed(exc):
            self.view.set_status(tr("Overhang test failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the overhang test…"),
                       on_done=done, on_error=failed)
    # ----------------------------------------------------------- calibration cube

    def calibration_cube_dialog(self):
        """3D Printing > Calibration Cube…: the classic XYZ cube, so the user measures with
        calipers whether this printer keeps to size."""
        dlg = QDialog(self)
        dlg.setWindowTitle(tr("Calibration Cube"))
        form = QFormLayout(dlg)
        size_sp = self._spin(10.0, 50.0, self.settings.calibration_cube_size, 1, " mm", 1.0)
        size_sp.setToolTip(tr("The edge of the cube, and what a good print measures everywhere"))
        letters_cb = QCheckBox(tr("Letters on the faces"))
        letters_cb.setToolTip(tr("The axis of every direction engraved in the face it runs along"))
        letters_cb.setChecked(self.settings.calibration_cube_letters)
        depth_sp = self._spin(0.4, 1.2, self.settings.calibration_cube_depth, 1, " mm", 0.1)
        depth_sp.setToolTip(tr("How deep the letters are cut into the face, so they stay readable"))
        form.addRow(tr("Size"), size_sp)
        form.addRow("", letters_cb)
        form.addRow(tr("Letter depth"), depth_sp)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        form.addRow(bb)
        if dlg.exec() != QDialog.Accepted:
            return
        size, depth = float(size_sp.value()), float(depth_sp.value())
        letters = bool(letters_cb.isChecked())
        self.settings.calibration_cube_size = size
        self.settings.calibration_cube_letters = letters
        self.settings.calibration_cube_depth = depth
        self.settings.save()
        self._apply_calibration_cube(size, letters, depth)

    def _apply_calibration_cube(self, size, letters, depth):
        doc = self.doc
        bb = doc.model_bbox()
        x0 = 0.0 if bb is None else float(bb[1][0]) + 10.0   # mm to the right of the model

        def work(report):
            # the letters are the slow part of a cube with fonts, so it happens here and the
            # window keeps responding
            report(0.1, tr("Building the calibration cube…"))
            cube = calibration_cube.calibration_cube(size=size, letters=letters, depth=depth)
            if cube.status() != mf.Error.NoError or cube.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            # the cube is drawn centred on the origin: move it to the free spot on the bed
            dx = x0 - float(np.asarray(cube.bounding_box())[0])
            return cube.translate((dx, 0.0, 0.0))

        def done(result):
            doc.checkpoint()                # one undo takes the cube away again
            new = ops.group_from_manifold(doc, result, self.settings.current_color,
                                          tr("Calibration cube"))
            doc.set_selection([("g", new.id, new.id)])
            doc.notify()
            self.view.set_status(tr("Print it and measure it with a caliper: a printer that is "
                                    "to size gives the edge you asked for on every side."))

        def failed(exc):
            self.view.set_status(tr("Calibration cube failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the calibration cube…"),
                       on_done=done, on_error=failed)
    # ---------------------------------------------------------------- bridge test

    def bridge_test_dialog(self):
        """3D Printing > Bridge Test…: a row of bridges over gaps that grow, so the user learns
        how wide a gap this printer bridges without support."""
        dlg = QDialog(self)
        dlg.setWindowTitle(tr("Bridge Test"))
        form = QFormLayout(dlg)
        first_sp = self._spin(5.0, 30.0, self.settings.bridge_test_first, 1, " mm", 1.0)
        first_sp.setToolTip(tr("The gap of the first bridge, the one that always comes out"))
        step_sp = self._spin(5.0, 20.0, self.settings.bridge_test_step, 1, " mm", 1.0)
        step_sp.setToolTip(tr("How much wider every next bridge is than the one before it"))
        count_sp = QSpinBox()
        count_sp.setRange(2, 8)
        count_sp.setValue(self.settings.bridge_test_count)
        count_sp.setToolTip(tr("How many bridges are in the row, over the shortest and the "
                               "widest gap"))
        height_sp = self._spin(4.0, 20.0, self.settings.bridge_test_height, 1, " mm", 1.0)
        height_sp.setToolTip(tr("How high the bridges hang above the bed, so nothing holds "
                                "them up there"))
        width_sp = self._spin(5.0, 20.0, self.settings.bridge_test_width, 1, " mm", 1.0)
        width_sp.setToolTip(tr("How wide a bridge is, measured across the row"))
        info = QLabel()
        form.addRow(tr("Shortest span"), first_sp)
        form.addRow(tr("Step"), step_sp)
        form.addRow(tr("Bridges"), count_sp)
        form.addRow(tr("Height"), height_sp)
        form.addRow(tr("Width"), width_sp)
        form.addRow("", info)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        form.addRow(bb)

        def show(*_):
            # the widest spans drop out when the row grows past the bed, so what stands here is
            # what prints
            s = bridge_test.sizes(float(first_sp.value()), float(step_sp.value()),
                                  int(count_sp.value()), float(height_sp.value()),
                                  float(width_sp.value()))
            length, depth, top = s["size"]
            info.setText(tr("Spans: {spans}\nOutside size: {length} × {depth} × {height} mm")
                         .format(spans="  ".join(f"{v:g}" for v in s["spans"]),
                                 length=f"{length:g}", depth=f"{depth:g}", height=f"{top:g}"))

        for sp in (first_sp, step_sp, height_sp, width_sp):
            sp.valueChanged.connect(show)
        count_sp.valueChanged.connect(show)
        show()
        if dlg.exec() != QDialog.Accepted:
            return
        first, step = float(first_sp.value()), float(step_sp.value())
        count, height = int(count_sp.value()), float(height_sp.value())
        width = float(width_sp.value())
        self.settings.bridge_test_first = first
        self.settings.bridge_test_step = step
        self.settings.bridge_test_count = count
        self.settings.bridge_test_height = height
        self.settings.bridge_test_width = width
        self.settings.save()
        self._apply_bridge_test(first, step, count, height, width)

    def _apply_bridge_test(self, first, step, count, height, width):
        doc = self.doc
        bb = doc.model_bbox()
        x0 = 0.0 if bb is None else float(bb[1][0]) + 10.0   # mm to the right of the model

        def work(report):
            # the numbers of the spans are the slow part of a row with many bridges, so it
            # happens here and the window keeps responding
            report(0.1, tr("Building the bridge test…"))
            row = bridge_test.bridge_test(first=first, step=step, count=count, height=height,
                                          width=width)
            if row.status() != mf.Error.NoError or row.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            # the row is drawn centred on the origin: move it to the free spot on the bed
            dx = x0 - float(np.asarray(row.bounding_box())[0])
            return row.translate((dx, 0.0, 0.0))

        def done(result):
            doc.checkpoint()                # one undo takes the row away again
            new = ops.group_from_manifold(doc, result, self.settings.current_color,
                                          tr("Bridge test"))
            doc.set_selection([("g", new.id, new.id)])
            doc.notify()
            self.view.set_status(tr("Print it and read the widest gap that still came out "
                                    "clean: that is how far this printer bridges."))

        def failed(exc):
            self.view.set_status(tr("Bridge test failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the bridge test…"),
                       on_done=done, on_error=failed)
    # ------------------------------------------------------------ stringing test

    def stringing_test_dialog(self):
        """3D Printing > Stringing Test…: thin towers the nozzle travels between, so the user
        sees whether this printer leaves hairs of plastic in the air."""
        dlg = QDialog(self)
        dlg.setWindowTitle(tr("Stringing Test"))
        form = QFormLayout(dlg)
        towers_sp = QSpinBox()
        towers_sp.setRange(2, 4)
        towers_sp.setValue(self.settings.stringing_test_towers)
        towers_sp.setToolTip(tr("How many towers stand in the row; the nozzle travels between "
                                "every two of them on every layer"))
        distance_sp = self._spin(10.0, 100.0, self.settings.stringing_test_distance, 1, " mm",
                                 1.0)
        distance_sp.setToolTip(tr("How far two neighbouring towers are apart, between their "
                                  "centres"))
        height_sp = self._spin(10.0, 80.0, self.settings.stringing_test_height, 1, " mm", 1.0)
        height_sp.setToolTip(tr("How high a tower stands, so the nozzle has a long way to travel "
                                "between the towers"))
        diameter_sp = self._spin(3.0, 12.0, self.settings.stringing_test_diameter, 1, " mm", 1.0)
        diameter_sp.setToolTip(tr("How thick a tower is: a thinner tower shows even a few hairs "
                                  "of plastic"))
        cone_cb = QCheckBox(tr("Pointed tops"))
        cone_cb.setToolTip(tr("Every tower ends in a point, so the nozzle travels to a tip and "
                              "the hairs are easy to see"))
        cone_cb.setChecked(self.settings.stringing_test_cone)
        info = QLabel()
        form.addRow(tr("Towers"), towers_sp)
        form.addRow(tr("Distance"), distance_sp)
        form.addRow(tr("Height"), height_sp)
        form.addRow(tr("Diameter"), diameter_sp)
        form.addRow("", cone_cb)
        form.addRow("", info)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        form.addRow(bb)

        def show(*_):
            # towers drop out when the row grows past the bed, so what stands here is what prints
            s = stringing_test.sizes(int(towers_sp.value()), float(distance_sp.value()),
                                     float(height_sp.value()), float(diameter_sp.value()))
            length, depth, top = s["size"]
            info.setText(tr("Outside size: {length} × {depth} × {height} mm")
                         .format(length=f"{length:g}", depth=f"{depth:g}", height=f"{top:g}"))

        for sp in (distance_sp, height_sp, diameter_sp):
            sp.valueChanged.connect(show)
        towers_sp.valueChanged.connect(show)
        show()
        if dlg.exec() != QDialog.Accepted:
            return
        towers, cone = int(towers_sp.value()), bool(cone_cb.isChecked())
        distance, height = float(distance_sp.value()), float(height_sp.value())
        diameter = float(diameter_sp.value())
        self.settings.stringing_test_towers = towers
        self.settings.stringing_test_distance = distance
        self.settings.stringing_test_height = height
        self.settings.stringing_test_diameter = diameter
        self.settings.stringing_test_cone = cone
        self.settings.save()
        self._apply_stringing_test(towers, distance, height, diameter, cone)

    def _apply_stringing_test(self, towers, distance, height, diameter, cone):
        doc = self.doc
        bb = doc.model_bbox()
        x0 = 0.0 if bb is None else float(bb[1][0]) + 10.0   # mm to the right of the model

        def work(report):
            # a row of towers is a row of circles, so it happens here and the window keeps
            # responding
            report(0.1, tr("Building the stringing test…"))
            row = stringing_test.stringing_test(towers=towers, distance=distance, height=height,
                                                diameter=diameter, cone=cone)
            if row.status() != mf.Error.NoError or row.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            # the row is drawn centred on the origin: move it to the free spot on the bed
            dx = x0 - float(np.asarray(row.bounding_box())[0])
            return row.translate((dx, 0.0, 0.0))

        def done(result):
            doc.checkpoint()                # one undo takes the row away again
            new = ops.group_from_manifold(doc, result, self.settings.current_color,
                                          tr("Stringing test"))
            doc.set_selection([("g", new.id, new.id)])
            doc.notify()
            self.view.set_status(tr("Print it and look between the towers: hairs of plastic "
                                    "there say that filament kept oozing."))

        def failed(exc):
            self.view.set_status(tr("Stringing test failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the stringing test…"),
                       on_done=done, on_error=failed)
    # --------------------------------------------------------- temperature tower

    def temperature_tower_dialog(self):
        """3D Printing > Temperature Tower…: a stack of segments, one per nozzle temperature, so
        the user sees how this printer behaves at every temperature."""
        dlg = QDialog(self)
        dlg.setWindowTitle(tr("Temperature Tower"))
        form = QFormLayout(dlg)
        preset_cb = QComboBox()
        preset_cb.addItems(sorted(temperature_tower.PRESETS))
        preset_cb.setCurrentText(self.settings.temperature_tower_preset)
        preset_cb.setToolTip(tr("A material that is known to print well over a range of "
                                "temperatures; choosing one fills in the temperatures below"))
        start_sp = self._spin(150.0, 300.0, self.settings.temperature_tower_start, 0, " °C", 5.0)
        start_sp.setToolTip(tr("The temperature of the bottom segment, the hottest one, printed "
                               "first so the first layers stick"))
        end_sp = self._spin(150.0, 300.0, self.settings.temperature_tower_end, 0, " °C", 5.0)
        end_sp.setToolTip(tr("The temperature of the top segment, the coolest one"))
        step_sp = self._spin(1.0, 15.0, self.settings.temperature_tower_step, 0, " °C", 1.0)
        step_sp.setToolTip(tr("How many degrees cooler every next segment is"))
        info = QLabel()
        form.addRow(tr("Material"), preset_cb)
        form.addRow(tr("Start"), start_sp)
        form.addRow(tr("End"), end_sp)
        form.addRow(tr("Step"), step_sp)
        form.addRow("", info)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        form.addRow(bb)

        def fill(*_):
            lo, hi, d = temperature_tower.PRESETS[preset_cb.currentText()]
            start_sp.setValue(lo)
            end_sp.setValue(hi)
            step_sp.setValue(d)

        def show(*_):
            try:
                s = temperature_tower.sizes(float(start_sp.value()), float(end_sp.value()),
                                            float(step_sp.value()))
            except ValueError as exc:
                info.setText(str(exc))
                return
            _w, _d, top = s["size"]
            info.setText(tr("{n} segments: {temps}\nOutside size: {height} mm tall\n{bed}")
                         .format(n=s["segments"],
                                 temps="  ".join(str(t) for t in s["temps"]),
                                 height=f"{top:g}",
                                 bed=tr("The temperature changes apply to the whole bed.")))

        preset_cb.currentTextChanged.connect(fill)
        for sp in (start_sp, end_sp, step_sp):
            sp.valueChanged.connect(show)
        show()
        if dlg.exec() != QDialog.Accepted:
            return
        start, end = float(start_sp.value()), float(end_sp.value())
        step = float(step_sp.value())
        try:
            plan = temperature_tower.steps(start, end, step)
        except ValueError as exc:
            QMessageBox.warning(self, tr("Temperature Tower"), str(exc))
            return
        self.settings.temperature_tower_preset = preset_cb.currentText()
        self.settings.temperature_tower_start = start
        self.settings.temperature_tower_end = end
        self.settings.temperature_tower_step = step
        self.settings.save()
        self._apply_temperature_tower(start, end, step, plan)

    def _apply_temperature_tower(self, start, end, step, plan):
        doc = self.doc
        bb = doc.model_bbox()
        x0 = 0.0 if bb is None else float(bb[1][0]) + 10.0   # mm to the right of the model

        def work(report):
            # the numbers on the segments are the slow part of a tower with fonts, so it happens
            # here and the window keeps responding
            report(0.1, tr("Building the temperature tower…"))
            tower = temperature_tower.temperature_tower(start=start, end=end, step=step)
            if tower.status() != mf.Error.NoError or tower.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            # the tower is drawn centred on the origin: move it to the free spot on the bed
            dx = x0 - float(np.asarray(tower.bounding_box())[0])
            return tower.translate((dx, 0.0, 0.0))

        def done(result):
            doc.checkpoint()                # one undo takes the tower away again
            new = ops.group_from_manifold(doc, result, self.settings.current_color,
                                          tr("Temperature tower"))
            new.meta = {"temperature_steps": plan}   # the slice reads this to change temperature
            doc.set_selection([("g", new.id, new.id)])
            doc.notify()
            self.view.set_status(tr("Print it: the printer changes temperature at every segment, "
                                    "and the number on each one says what it was printed at."))

        def failed(exc):
            self.view.set_status(tr("Temperature tower failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the temperature tower…"),
                       on_done=done, on_error=failed)
    # ------------------------------------------------------ pressure advance test

    def pressure_advance_test_dialog(self):
        """3D Printing > Pressure Advance Test…: a hollow tower whose segments print with a rising
        pressure advance value, so the user reads which value gives this printer sharp corners."""
        firm = pressure_advance_test.FIRMWARES
        presets = pressure_advance_test.PRESETS
        dlg = QDialog(self)
        dlg.setWindowTitle(tr("Pressure Advance Test"))
        form = QFormLayout(dlg)
        firmware_cb = QComboBox()
        for name in firm:
            firmware_cb.addItem(pressure_advance_test.firmware_label(name), name)
        firmware_cb.setToolTip(tr("The firmware your printer runs: every firmware sets the pressure "
                                  "advance with another command"))
        want = self.settings.pressure_advance_firmware
        if want not in firm:
            # nothing chosen yet: a Klipper printer on the network says Klipper, anything else Marlin
            want = pressure_advance_test.default_firmware(self.settings.printers)
        firmware_cb.setCurrentIndex(list(firm).index(want))
        preset_cb = QComboBox()
        for name in presets:
            preset_cb.addItem(pressure_advance_test.preset_label(name), name)
        preset_cb.setToolTip(tr("The firmware of the printer and how far its extruder stands from "
                                "the nozzle; choosing one fills in the values below"))
        saved = self.settings.pressure_advance_preset
        preset_cb.setCurrentIndex(list(presets)
                                  .index(saved if saved in presets
                                         else pressure_advance_test.default_preset(want)))
        lo, hi = pressure_advance_test.VALUE_MIN, pressure_advance_test.VALUE_MAX
        start_sp = self._spin(lo, hi, self.settings.pressure_advance_start, 4, "", 0.005)
        start_sp.setToolTip(tr("The pressure advance value of the bottom segment, the value the "
                               "print starts with"))
        end_sp = self._spin(lo, hi, self.settings.pressure_advance_end, 4, "", 0.005)
        end_sp.setToolTip(tr("The value the walk stops at: the top segment prints the last value "
                             "that stays under it"))
        step_sp = self._spin(pressure_advance_test.STEP_MIN, pressure_advance_test.STEP_MAX,
                             self.settings.pressure_advance_step, 4, "", 0.005)
        step_sp.setToolTip(tr("How much higher every next segment prints"))
        info = QLabel()
        form.addRow(tr("Firmware"), firmware_cb)
        form.addRow(tr("Preset"), preset_cb)
        form.addRow(tr("Start"), start_sp)
        form.addRow(tr("End"), end_sp)
        form.addRow(tr("Step"), step_sp)
        form.addRow("", info)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        form.addRow(bb)

        def pick(*_):
            fw, low, high, d = presets[preset_cb.currentData()]
            firmware_cb.blockSignals(True)      # the preset names its firmware, not the other way
            firmware_cb.setCurrentIndex(list(firm).index(fw))
            firmware_cb.blockSignals(False)
            start_sp.setValue(low)
            end_sp.setValue(high)
            step_sp.setValue(d)

        def pick_firmware(*_):
            preset_cb.blockSignals(True)
            preset_cb.setCurrentIndex(list(presets)
                                      .index(pressure_advance_test.default_preset(
                                          firmware_cb.currentData())))
            preset_cb.blockSignals(False)
            pick()

        def show(*_):
            try:
                s = pressure_advance_test.sizes(float(start_sp.value()), float(end_sp.value()),
                                                float(step_sp.value()))
            except ValueError as exc:
                info.setText(str(exc))
                return
            low, high = s["values"][0], s["values"][-1]
            wide, _d, top = s["size"]
            info.setText(tr("{n} segments: {low} to {high}\nOutside size: {width} × {height} mm\n"
                            "{read}")
                         .format(n=s["segments"],
                                 low=pressure_advance_test.value_text(low),
                                 high=pressure_advance_test.value_text(high),
                                 width=f"{wide:g}", height=f"{top:g}",
                                 read=tr("Read the corners: the printer changes value at every "
                                         "segment, on the whole bed.")))

        preset_cb.currentIndexChanged.connect(pick)
        firmware_cb.currentIndexChanged.connect(pick_firmware)
        for sp in (start_sp, end_sp, step_sp):
            sp.valueChanged.connect(show)
        show()
        if dlg.exec() != QDialog.Accepted:
            return
        firmware, preset = firmware_cb.currentData(), preset_cb.currentData()
        start, end = float(start_sp.value()), float(end_sp.value())
        step = float(step_sp.value())
        try:
            plan = pressure_advance_test.steps(start, end, step)
        except ValueError as exc:
            QMessageBox.warning(self, tr("Pressure Advance Test"), str(exc))
            return
        self.settings.pressure_advance_firmware = firmware
        self.settings.pressure_advance_preset = preset
        self.settings.pressure_advance_start = start
        self.settings.pressure_advance_end = end
        self.settings.pressure_advance_step = step
        self.settings.save()
        self._apply_pressure_advance_test(firmware, start, end, step, plan)

    def _apply_pressure_advance_test(self, firmware, start, end, step, plan):
        doc = self.doc
        bb = doc.model_bbox()
        x0 = 0.0 if bb is None else float(bb[1][0]) + 10.0   # mm to the right of the model

        def work(report):
            # the numbers in the walls are the slow part of a tower with fonts, so it happens here
            # and the window keeps responding
            report(0.1, tr("Building the pressure advance test…"))
            tower = pressure_advance_test.pressure_advance_test(start=start, end=end, step=step)
            if tower.status() != mf.Error.NoError or tower.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            # the tower is drawn centred on the origin: move it to the free spot on the bed
            dx = x0 - float(np.asarray(tower.bounding_box())[0])
            return tower.translate((dx, 0.0, 0.0))

        def done(result):
            doc.checkpoint()                # one undo takes the tower away again
            new = ops.group_from_manifold(doc, result, self.settings.current_color,
                                          tr("Pressure advance test"))
            # the commands of the firmware go on the tower itself: the slice writes them
            new.meta = {"height_commands": pressure_advance_test.commands(firmware, plan)}
            doc.set_selection([("g", new.id, new.id)])
            doc.notify()
            self.view.set_status(tr("Print it and read the corners: the lowest segment whose "
                                    "corners are sharp and not bulging is the value to set in your "
                                    "printer."))

        def failed(exc):
            self.view.set_status(tr("Pressure advance test failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the pressure advance test…"),
                       on_done=done, on_error=failed)
    # ----------------------------------------------------------- flow rate test

    def flow_rate_test_dialog(self):
        """3D Printing > Flow Rate Test…: a row of pads, one per material flow, so the user reads
        which flow gives this printer a smooth, closed top surface."""
        dlg = QDialog(self)
        dlg.setWindowTitle(tr("Flow Rate Test"))
        form = QFormLayout(dlg)
        lo, hi = flow_rate_test.FLOW_MIN, flow_rate_test.FLOW_MAX
        start_sp = self._spin(lo, hi, self.settings.flow_rate_test_start, 1, " %", 2.5)
        start_sp.setToolTip(tr("The flow of the first pad, the leanest one"))
        end_sp = self._spin(lo, hi, self.settings.flow_rate_test_end, 1, " %", 2.5)
        end_sp.setToolTip(tr("The flow of the last pad, the richest one"))
        step_sp = self._spin(0.1, 25.0, self.settings.flow_rate_test_step, 1, " %", 2.5)
        step_sp.setToolTip(tr("How much more every next pad prints"))
        info = QLabel()
        form.addRow(tr("Start"), start_sp)
        form.addRow(tr("End"), end_sp)
        form.addRow(tr("Step"), step_sp)
        form.addRow("", info)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        form.addRow(bb)

        def show(*_):
            try:
                s = flow_rate_test.sizes(float(start_sp.value()), float(end_sp.value()),
                                         float(step_sp.value()))
            except ValueError as exc:
                info.setText(str(exc))
                return
            wide, deep, _top = s["size"]
            info.setText(tr("{n} pads: {low} to {high} % in {rows} row(s)\n"
                            "Footprint: {width} × {depth} mm\n{read}")
                         .format(n=s["pads"],
                                 low=flow_rate_test.flow_text(s["flows"][0]),
                                 high=flow_rate_test.flow_text(s["flows"][-1]),
                                 rows=s["rows"], width=f"{wide:g}", depth=f"{deep:g}",
                                 read=tr("Read the tops: pick the pad with a smooth, closed top "
                                         "without ridges.")))

        for sp in (start_sp, end_sp, step_sp):
            sp.valueChanged.connect(show)
        show()
        if dlg.exec() != QDialog.Accepted:
            return
        start, end = float(start_sp.value()), float(end_sp.value())
        step = float(step_sp.value())
        try:
            fl = flow_rate_test.flows(start, end, step)
        except ValueError as exc:
            QMessageBox.warning(self, tr("Flow Rate Test"), str(exc))
            return
        self.settings.flow_rate_test_start = start
        self.settings.flow_rate_test_end = end
        self.settings.flow_rate_test_step = step
        self.settings.save()
        self._apply_flow_rate_test(start, end, step, fl)

    def _apply_flow_rate_test(self, start, end, step, fl=None):
        doc = self.doc
        bb = doc.model_bbox()
        x0 = 0.0 if bb is None else float(bb[1][0]) + 10.0   # mm to the right of the model
        fl = fl if fl is not None else flow_rate_test.flows(start, end, step)

        def work(report):
            # the numbers in the tops are the slow part of a set of pads with fonts, so it happens
            # here and the window keeps responding
            report(0.1, tr("Building the flow rate test…"))
            pads = flow_rate_test.flow_rate_test(start=start, end=end, step=step)
            for m in pads:
                if m.status() != mf.Error.NoError or m.is_empty():
                    raise ValueError(tr("the result is not a valid volume"))
            # the group of pads is drawn centred on the origin: move it to the free spot on the bed
            lo_x = min(float(np.asarray(m.bounding_box())[0]) for m in pads)
            dx = x0 - lo_x
            return [m.translate((dx, 0.0, 0.0)) for m in pads]

        def done(result):
            doc.checkpoint()                # one undo takes the whole row away again
            names = [tr("Flow {flow} %").format(flow=flow_rate_test.flow_text(f)) for f in fl]
            groups = []
            for i, m in enumerate(result):
                new = ops.group_from_manifold(doc, m, self.settings.current_color, names[i])
                # every pad prints with its own flow: the slice reads it back from the part
                new.meta = {"mesh_settings": {"material_flow": fl[i]}}
                groups.append(new)
            doc.set_selection([("g", g.id, g.id) for g in groups])
            doc.notify()
            self.view.set_status(tr("Print it and look at the tops: the pad with a smooth, closed "
                                    "top without ridges is the flow to set."))

        def failed(exc):
            self.view.set_status(tr("Flow rate test failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the flow rate test…"),
                       on_done=done, on_error=failed)
    # ----------------------------------------------------------- max speed test

    def _preview_layer_and_width(self) -> tuple:
        """The layer height and line width shown in the max speed test preview: the ones the
        printer of the last slice uses, when its profiles are at hand.

        Reading those profiles the first time takes minutes and the dialog must not wait for that,
        so when they are not loaded yet - or nothing was sliced before, or what stands in Settings
        names no printer any more - the preview falls back on the measures the test assumes, which
        is also what the dialog says on its summary line.
        """
        from . import slice_dialog as sd
        defaults = (max_speed_test.DEFAULT_LAYER_HEIGHT, max_speed_test.DEFAULT_LINE_WIDTH)
        resources = slicer.find_resources()
        if not resources or not sd.is_loaded(resources):
            return defaults
        try:
            p = sd.library(resources).printer(str(getattr(self.settings, "slice_printer", "")
                                                  or ""))
            want = str(getattr(self.settings, "slice_variant", "") or "")
            variant = next((v for v in p.variants if v.name == want), p.default_variant())
            mid = str(getattr(self.settings, "slice_material", "") or "")
            material = next((m for m in p.materials(variant) if m.id == mid),
                            p.default_material(variant))
            quality = (str(getattr(self.settings, "slice_quality", "") or "")
                       or p.default_quality(variant, material))
            stacks = p.stacks(variant, material, quality, {})
        except (KeyError, IndexError, TypeError, ValueError, AttributeError):
            return defaults       # what Settings remembers is not a printer to build stacks on
        return self._slice_layer_and_width(stacks)

    def max_speed_test_dialog(self):
        """3D Printing > Max Speed Test…: a single-walled tube whose segments print at a rising
        volumetric flow, so the user sees which flow this hotend still melts cleanly."""
        presets = max_speed_test.PRESETS
        # the preview converts the flows with the layer height and line width of the print; the
        # slice itself does it again with the stacks it is about to print with
        layer, width = self._preview_layer_and_width()
        dlg = QDialog(self)
        dlg.setWindowTitle(tr("Max Speed Test"))
        form = QFormLayout(dlg)
        preset_cb = QComboBox()
        for name in presets:
            preset_cb.addItem(max_speed_test.preset_label(name), name)
        preset_cb.setToolTip(tr("A hotend that is known to melt a certain amount of plastic per "
                                "second; choosing one fills in the flows below"))
        saved = self.settings.max_speed_test_preset
        preset_cb.setCurrentIndex(list(presets)
                                  .index(saved if saved in presets
                                         else max_speed_test.default_preset()))
        lo, hi = max_speed_test.FLOW_MIN, max_speed_test.FLOW_MAX
        start_sp = self._spin(lo, hi, self.settings.max_speed_test_start, 1, " mm³/s", 2.5)
        start_sp.setToolTip(tr("The volumetric flow of the bottom segment, the leanest one"))
        end_sp = self._spin(lo, hi, self.settings.max_speed_test_end, 1, " mm³/s", 2.5)
        end_sp.setToolTip(tr("The flow the walk stops at: the top segment prints the last flow "
                             "that stays under it"))
        step_sp = self._spin(max_speed_test.STEP_MIN, max_speed_test.STEP_MAX,
                             self.settings.max_speed_test_step, 1, " mm³/s", 2.5)
        step_sp.setToolTip(tr("How many mm³/s higher every next segment prints"))
        info = QLabel()
        form.addRow(tr("Preset"), preset_cb)
        form.addRow(tr("Start"), start_sp)
        form.addRow(tr("End"), end_sp)
        form.addRow(tr("Step"), step_sp)
        form.addRow("", info)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        form.addRow(bb)

        def pick(*_):
            low, high, d = presets[preset_cb.currentData()]
            start_sp.setValue(low)
            end_sp.setValue(high)
            step_sp.setValue(d)

        def show(*_):
            try:
                s = max_speed_test.sizes(float(start_sp.value()), float(end_sp.value()),
                                         float(step_sp.value()))
                spouts = max_speed_test.speeds(s["flows"], layer, width)
            except ValueError as exc:
                info.setText(str(exc))
                return
            lines = [tr("Segment {n}: {flow} mm³/s = {speed} mm/s")
                     .format(n=i + 1, flow=max_speed_test.flow_text(f), speed=f"{sp:.0f}")
                     for i, (f, sp) in enumerate(zip(s["flows"], spouts))]
            wide, deep, top = s["size"]
            info.setText("\n".join(lines)
                         + "\n"
                         + tr("Outside size: {length} × {depth} × {height} mm")
                         .format(length=f"{wide:g}", depth=f"{deep:g}", height=f"{top:g}")
                         + "\n"
                         + tr("Speeds are for {layer} mm layers and {width} mm lines")
                         .format(layer=f"{layer:g}", width=f"{width:g}")
                         + "\n"
                         + tr("Read the wall: the printer speeds up at every segment, on the "
                              "whole bed."))

        preset_cb.currentIndexChanged.connect(pick)
        for sp in (start_sp, end_sp, step_sp):
            sp.valueChanged.connect(show)
        show()
        if dlg.exec() != QDialog.Accepted:
            return
        preset = preset_cb.currentData()
        start, end = float(start_sp.value()), float(end_sp.value())
        step = float(step_sp.value())
        try:
            plan = max_speed_test.steps(start, end, step)
            # the same speed limit the summary checks now is checked again at slice time, with
            # the stacks the print really uses; here it saves a pointless print
            max_speed_test.percents([f for _z, f in plan], layer, width)
        except ValueError as exc:
            QMessageBox.warning(self, tr("Max Speed Test"), str(exc))
            return
        self.settings.max_speed_test_preset = preset
        self.settings.max_speed_test_start = start
        self.settings.max_speed_test_end = end
        self.settings.max_speed_test_step = step
        self.settings.save()
        self._apply_max_speed_test(start, end, step, plan)

    def _apply_max_speed_test(self, start, end, step, plan):
        doc = self.doc
        bb = doc.model_bbox()
        x0 = 0.0 if bb is None else float(bb[1][0]) + 10.0   # mm to the right of the model

        def work(report):
            # the numbers engraved in the tab are the slow part of a tower with fonts, so it
            # happens here and the window keeps responding
            report(0.1, tr("Building the max speed test…"))
            tube = max_speed_test.max_speed_test(start=start, end=end, step=step)
            if tube.status() != mf.Error.NoError or tube.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            # the tube is drawn centred on the origin: move it to the free spot on the bed
            dx = x0 - float(np.asarray(tube.bounding_box())[0])
            return tube.translate((dx, 0.0, 0.0))

        def done(result):
            doc.checkpoint()                # one undo takes the tower away again
            new = ops.group_from_manifold(doc, result, self.settings.current_color,
                                          tr("Max speed test"))
            # the plan of flows goes on the tower itself - the slice turns it into M220 lines
            # with its own stacks - and so do the settings that print it as a single-walled vase
            # at the base speed, so the percents of M220 have a known 100 % to stand on
            new.meta = {"speed_steps": plan,
                        "mesh_settings": max_speed_test.mesh_settings()}
            doc.set_selection([("g", new.id, new.id)])
            doc.notify()
            self.view.set_status(tr("Print it and count the segments by the ribs: the highest "
                                    "segment whose wall stays smooth and full is the flow this "
                                    "printer can melt."))

        def failed(exc):
            self.view.set_status(tr("Max speed test failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the max speed test…"),
                       on_done=done, on_error=failed)
    # ---------------------------------------------------------- retraction test

    def retraction_test_dialog(self):
        """3D Printing > Retraction Test…: two thin towers whose bands each travel with a longer
        retraction, so the user sees which retraction keeps this printer's travels clean."""
        presets = retraction_test.PRESETS
        dlg = QDialog(self)
        dlg.setWindowTitle(tr("Retraction Test"))
        form = QFormLayout(dlg)
        preset_cb = QComboBox()
        for name in presets:
            preset_cb.addItem(retraction_test.preset_label(name), name)
        preset_cb.setToolTip(tr("How far the extruder of this printer stands from the nozzle: a "
                                "bowden one has a long tube to pull the filament through; choosing "
                                "one fills in the lengths below"))
        saved = self.settings.retraction_test_preset
        preset_cb.setCurrentIndex(list(presets)
                                  .index(saved if saved in presets
                                         else retraction_test.default_preset()))
        lo, hi = retraction_test.LENGTH_MIN, retraction_test.LENGTH_MAX
        start_sp = self._spin(lo, hi, self.settings.retraction_test_start, 2, " mm", 0.5)
        start_sp.setToolTip(tr("How far the filament comes back in the lowest band, the shortest "
                               "retraction of the test"))
        end_sp = self._spin(lo, hi, self.settings.retraction_test_end, 2, " mm", 0.5)
        end_sp.setToolTip(tr("The length the walk stops at: the top band travels with the last "
                             "length that stays under it"))
        step_sp = self._spin(retraction_test.STEP_MIN, retraction_test.STEP_MAX,
                             self.settings.retraction_test_step, 2, " mm", 0.5)
        step_sp.setToolTip(tr("How many millimetres longer every next band retracts"))
        info = QLabel()
        form.addRow(tr("Preset"), preset_cb)
        form.addRow(tr("Start"), start_sp)
        form.addRow(tr("End"), end_sp)
        form.addRow(tr("Step"), step_sp)
        form.addRow("", info)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        form.addRow(bb)

        def pick(*_):
            low, high, d = presets[preset_cb.currentData()]
            start_sp.setValue(low)
            end_sp.setValue(high)
            step_sp.setValue(d)

        def show(*_):
            try:
                s = retraction_test.sizes(float(start_sp.value()), float(end_sp.value()),
                                          float(step_sp.value()))
            except ValueError as exc:
                info.setText(str(exc))
                return
            low, high = s["lengths"][0], s["lengths"][-1]
            wide, deep, top = s["size"]
            info.setText(tr("{n} bands: {low} to {high} mm\nOutside size: {length} × {depth} × "
                            "{height} mm\n{read}")
                         .format(n=s["bands"],
                                 low=retraction_test.length_text(low),
                                 high=retraction_test.length_text(high),
                                 length=f"{wide:g}", depth=f"{deep:g}", height=f"{top:g}",
                                 read=tr("The retractions change at every band and hold for the "
                                         "whole bed.")))

        preset_cb.currentIndexChanged.connect(pick)
        for sp in (start_sp, end_sp, step_sp):
            sp.valueChanged.connect(show)
        show()
        if dlg.exec() != QDialog.Accepted:
            return
        preset = preset_cb.currentData()
        start, end = float(start_sp.value()), float(end_sp.value())
        step = float(step_sp.value())
        try:
            # the plan of bands goes on the test itself; the slice rewrites its own G-code with it
            plan = retraction_test.bands(start, end, step)
        except ValueError as exc:
            QMessageBox.warning(self, tr("Retraction Test"), str(exc))
            return
        self.settings.retraction_test_preset = preset
        self.settings.retraction_test_start = start
        self.settings.retraction_test_end = end
        self.settings.retraction_test_step = step
        self.settings.save()
        self._apply_retraction_test(start, end, step, plan)

    def _apply_retraction_test(self, start, end, step, plan):
        doc = self.doc
        bb = doc.model_bbox()
        x0 = 0.0 if bb is None else float(bb[1][0]) + 10.0   # mm to the right of the model

        def work(report):
            # two towers, a notch at every boundary and the numbers on the tab are a row of
            # booleans, so it happens here and the window keeps responding
            report(0.1, tr("Building the retraction test…"))
            towers = retraction_test.retraction_test(start=start, end=end, step=step)
            if towers.status() != mf.Error.NoError or towers.is_empty():
                raise ValueError(tr("the result is not a valid volume"))
            # the test is drawn centred on the origin: move it to the free spot on the bed
            dx = x0 - float(np.asarray(towers.bounding_box())[0])
            return towers.translate((dx, 0.0, 0.0))

        def done(result):
            doc.checkpoint()                # one undo takes the towers away again
            new = ops.group_from_manifold(doc, result, self.settings.current_color,
                                          tr("Retraction test"))
            # the plan of lengths goes on the test itself; CuraEngine keeps the retraction of the
            # profile and the slice writes these lengths into the G-code it is done with
            new.meta = {"retraction_bands": plan}
            doc.set_selection([("g", new.id, new.id)])
            doc.notify()
            self.view.set_status(tr("Print it and count the bands by the notches: the lowest band "
                                    "whose travels stay clean is the retraction this printer "
                                    "wants."))

        def failed(exc):
            self.view.set_status(tr("Retraction test failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the retraction test…"),
                       on_done=done, on_error=failed)
    # -------------------------------------------------------- calibrate filament

    def calibrate_filament_dialog(self):
        """3D Printing > Calibrate Filament…: the five calibration prints of one filament on one
        printer, walked in order, so what the user read off them can be kept for that printer and
        filament and File > Slice prints with them afterwards (volura.calibration_wizard)."""
        from . import calibration_wizard, slice_dialog as sd
        resources = slicer.find_resources()
        if not resources:
            QMessageBox.information(self, tr("Calibrate Filament"), tr(
                "The slicer is not part of this copy of Volura. The downloads on the releases "
                "page include it."))
            return
        # the wizard asks which printer and which filament the numbers are for, and those come from
        # the profiles; reading them the first time takes a while, so it happens off the window
        reading = (tr("Preparing…") if sd.is_loaded(resources) else
                   tr("Reading the printer profiles… The first time this can take a few minutes."))

        def prepare(report):
            report(0.0, reading)
            return sd.library(resources)

        def prepared(result):
            dlg = calibration_wizard.CalibrationWizard(self, result)
            if dlg.exec() == QDialog.Accepted:
                dlg.save()              # what the pages hold goes under this printer and filament
            self.setFocus()

        def failed(exc):
            QMessageBox.warning(self, tr("Calibrate Filament"), str(exc))

        background.run(self, prepare, text=reading, on_done=prepared, on_error=failed)
    # --------------------------------------------------------- first layer test

    def first_layer_test_dialog(self):
        """3D Printing > First Layer Test…: thin squares in the corners and the middle of the
        bed, so the user sees whether the bed is level and the first layer is squashed right."""
        dlg = QDialog(self)
        dlg.setWindowTitle(tr("First Layer Test"))
        form = QFormLayout(dlg)
        size_sp = self._spin(10.0, 60.0, self.settings.first_layer_test_size, 1, " mm", 1.0)
        size_sp.setToolTip(tr("How wide a square is: a wider square covers more of the bed"))
        height_sp = self._spin(0.1, 1.0, self.settings.first_layer_test_height, 2, " mm", 0.1)
        height_sp.setToolTip(tr("How thick a square is: one layer of plastic at 0.3 mm, two of "
                                "them at 0.6 mm"))
        margin_sp = self._spin(5.0, 50.0, self.settings.first_layer_test_margin, 1, " mm", 1.0)
        margin_sp.setToolTip(tr("How far a corner square stands from the edge of the bed"))
        info = QLabel()
        form.addRow(tr("Size"), size_sp)
        form.addRow(tr("Height"), height_sp)
        form.addRow(tr("Margin"), margin_sp)
        form.addRow("", info)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        form.addRow(bb)

        def show(*_):
            # a square shrinks when the five of them would overlap or leave the bed, so what
            # stands here is what prints
            bx, by = self.settings.bed_size[0], self.settings.bed_size[1]
            s = first_layer_test.sizes(bx, by, float(size_sp.value()),
                                       float(height_sp.value()), float(margin_sp.value()))
            info.setText(tr("Bed: {x} × {y} mm\nSquare: {size} mm wide")
                         .format(x=f"{s['bed_x']:g}", y=f"{s['bed_y']:g}",
                                 size=f"{s['size']:g}"))

        for sp in (size_sp, height_sp, margin_sp):
            sp.valueChanged.connect(show)
        show()
        if dlg.exec() != QDialog.Accepted:
            return
        size, height = float(size_sp.value()), float(height_sp.value())
        margin = float(margin_sp.value())
        self.settings.first_layer_test_size = size
        self.settings.first_layer_test_height = height
        self.settings.first_layer_test_margin = margin
        self.settings.save()
        self._apply_first_layer_test(size, height, margin)

    def _apply_first_layer_test(self, size, height, margin):
        doc = self.doc
        bx, by = self.settings.bed_size[0], self.settings.bed_size[1]
        names = (tr("First layer front left"), tr("First layer front right"),
                 tr("First layer back left"), tr("First layer back right"),
                 tr("First layer middle"))

        def work(report):
            # five squares are quick, but they are five volumes to build and to check
            report(0.1, tr("Building the first layer test…"))
            squares = first_layer_test.first_layer_test(bed_x=bx, bed_y=by, size=size,
                                                        height=height, margin=margin)
            for m in squares:
                if m.status() != mf.Error.NoError or m.is_empty():
                    raise ValueError(tr("the result is not a valid volume"))
            # the squares stay where they lie: which corner of the bed they touch is the test, so
            # nothing here is moved next to the model or centred
            return squares

        def done(squares):
            doc.checkpoint()                # one undo takes the five squares away again
            groups = [ops.group_from_manifold(doc, m, self.settings.current_color, names[i])
                      for i, m in enumerate(squares)]
            doc.set_selection([("g", g.id, g.id) for g in groups])
            doc.notify()
            self.view.set_status(tr("Print it and look at the five squares: one that peels off "
                                    "or drags says the bed is not level there."))

        def failed(exc):
            self.view.set_status(tr("First layer test failed: {error}").format(error=exc))

        background.run(self, work, text=tr("Building the first layer test…"), on_done=done,
                       on_error=failed)

    # ------------------------------------------------------------ cut & join
    # (label, joints.KINDS identifier; the identifiers stay Dutch)
    CUT_JOINTS = [(tr("No joint (cut only)"), "geen"),
                  (tr("Pins (on the upper part)"), "pennen"),
                  (tr("Holes for loose pins"), "losse pennen"),
                  (tr("Dovetail"), "zwaluwstaart")]

    def _cut_model(self, groups):
        """One solid manifold of the selected groups, or None when they are not solid."""
        ms = []
        for g in groups:
            m = g.ents.to_manifold()
            if m.status() != mf.Error.NoError or m.is_empty():
                return None
            ms.append(m)
        return ops.union_all(ms) if len(ms) > 1 else ms[0]

    def _spin(self, lo, hi, value, decimals=2, suffix=" mm", step=None):
        sp = QDoubleSpinBox()
        sp.setRange(lo, hi)
        sp.setDecimals(decimals)
        sp.setSuffix(suffix)
        if step is not None:
            sp.setSingleStep(step)
        sp.setValue(value)
        return sp

    def cut_join_dialog(self, origin=None, normal=None):
        groups = self._sel_groups()
        if not groups:
            return
        groups = self.unlocked(groups)
        if not groups:
            return
        model = self._cut_model(groups)
        if model is None:
            self.view.set_status(tr("Cut: the selection is not a closed volume."))
            return
        if origin is None:
            bb = np.asarray(model.bounding_box())
            origin = tuple((bb[:3] + bb[3:]) / 2)
            normal = (0.0, 0.0, 1.0)

        d = joints.DEFAULTS
        dlg = QDialog(self)
        dlg.setWindowTitle(tr("Cut and Join"))
        form = QFormLayout(dlg)
        kind_cb = QComboBox()
        for label, _ in self.CUT_JOINTS:
            kind_cb.addItem(label)
        dia = self._spin(1.0, 100.0, d["pin_diameter"])
        length = self._spin(1.0, 200.0, d["pin_length"])
        count_cb = QComboBox()
        count_cb.setEditable(True)
        for c in ("auto", "1", "2", "3", "4"):
            count_cb.addItem(c)
        wall = self._spin(0.5, 20.0, d["wall"])
        tw = self._spin(1.0, 200.0, d["dovetail_width"])
        td = self._spin(0.5, 100.0, d["dovetail_depth"])
        ta = self._spin(1.0, 60.0, d["dovetail_angle"], 1, "°")
        clr = self._spin(0.0, 2.0, d["clearance"], 2, " mm", 0.05)
        sep = QCheckBox(tr("Move the parts apart (10 mm apart)"))
        flat = QCheckBox(tr("Lay the parts flat on the bed"))
        form.addRow(tr("Joint"), kind_cb)
        form.addRow(tr("Pin diameter"), dia)
        form.addRow(tr("Pin length"), length)
        form.addRow(tr("Number of pins"), count_cb)
        form.addRow(tr("Wall thickness around hole"), wall)
        form.addRow(tr("Tail width"), tw)
        form.addRow(tr("Tail depth"), td)
        form.addRow(tr("Tail angle"), ta)
        form.addRow(tr("Clearance"), clr)
        form.addRow("", sep)
        form.addRow("", flat)

        def update_enabled():
            kind = self.CUT_JOINTS[kind_cb.currentIndex()][1]
            pin = kind in ("pennen", "losse pennen")
            dovetail = kind == "zwaluwstaart"
            for w in (dia, length, count_cb, wall):
                w.setEnabled(pin)
            for w in (tw, td, ta):
                w.setEnabled(dovetail)
            clr.setEnabled(pin or dovetail)
        kind_cb.currentIndexChanged.connect(update_enabled)
        update_enabled()
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        form.addRow(bb)
        if dlg.exec() != QDialog.Accepted:
            return
        kind = self.CUT_JOINTS[kind_cb.currentIndex()][1]
        txt = count_cb.currentText().strip().lower()
        count = int(txt) if txt.isdigit() else "auto"
        params = {"pin_diameter": dia.value(), "pin_length": length.value(), "count": count,
                  "wall": wall.value(), "dovetail_width": tw.value(), "dovetail_depth": td.value(),
                  "dovetail_angle": ta.value(), "clearance": clr.value(),
                  "segments": self.settings.circle_segments}
        self._apply_cut_join(groups, model, origin, normal, kind, params,
                             sep.isChecked(), flat.isChecked())

    def _apply_cut_join(self, groups, model, origin, normal, kind, params, separate, flat):
        try:
            a, b, extras = joints.split_with_joint(model, origin, normal, kind, params)
        except Exception as e:
            self.view.set_status(tr("Cut failed: {error}").format(error=e))
            return
        if (a.is_empty() or b.is_empty() or a.status() != mf.Error.NoError
                or b.status() != mf.Error.NoError):
            self.view.set_status(tr("The cut did not give two valid parts."))
            return
        doc = self.doc
        color, name = groups[0].color, groups[0].name
        doc.checkpoint()
        first = groups[0]
        first.ents = Entities.from_manifold(a)
        for g in groups[1:]:
            doc.remove_group(g.id)
        part_b = doc.add_group(Entities.from_manifold(b), color,
                               tr("{name} (part B)").format(name=name))
        sel = [("g", first.id, first.id), ("g", part_b.id, part_b.id)]
        for i, pin in enumerate(extras):
            pg = ops.group_from_manifold(doc, pin, self.settings.current_color,
                                         tr("Pin {n}").format(n=i + 1))
            sel.append(("g", pg.id, pg.id))
        a_item, b_item = [("g", first.id, first.id)], [("g", part_b.id, part_b.id)]
        if flat:
            self._lay_part_flat(first, normal, +1)
            self._lay_part_flat(part_b, normal, -1)
            self._separate_on_bed(first, part_b)
        elif separate:
            n = joints.normalize(np.asarray(normal, dtype=float))
            ops.transform_selection(doc, np.eye(3), n * 10.0, items=a_item)
            ops.transform_selection(doc, np.eye(3), -n * 10.0, items=b_item)
        doc.active = ROOT
        doc.set_selection(sel)
        doc.notify()
        label = dict((k, l) for l, k in self.CUT_JOINTS)[kind].lower()
        self.view.set_status((trn("Model cut with {joint} and {n} loose pin.",
                                  "Model cut with {joint} and {n} loose pins.", len(extras))
                              if extras else tr("Model cut with {joint}."))
                             .format(joint=label, n=len(extras)))

    def _lay_part_flat(self, g, normal, sign):
        """Rotate a part about its centre so the cut face lies down, then drop it to the bed."""
        bb = g.bbox()
        if bb is None:
            return
        c = 0.5 * (np.asarray(bb[0], dtype=float) + np.asarray(bb[1], dtype=float))
        R = joints.align_rotation(np.asarray(normal, dtype=float), np.array([0.0, 0.0, float(sign)]))
        item = [("g", g.id, g.id)]
        ops.transform_selection(self.doc, R, c - R @ c, items=item)
        ops.drop_to_bed(self.doc, item)

    def _separate_on_bed(self, ga, gb):
        """Slide part B in +X next to part A so the two do not overlap on the bed."""
        ba = ga.bbox()
        if ba is None:
            return
        gap = float(ba[1][0] - ba[0][0]) + 10.0
        ops.transform_selection(self.doc, np.eye(3), np.array([gap, 0.0, 0.0]),
                                items=[("g", gb.id, gb.id)])

    def ask_text(self):
        dlg = QDialog(self)
        dlg.setWindowTitle(tr("3D Text"))
        form = QFormLayout(dlg)
        ed = QLineEdit(getattr(self, "_last_text", "Volura"))
        font = QFontComboBox()
        font.setCurrentFont(self.font())
        bold = QCheckBox(tr("Bold"))
        bold.setChecked(True)
        h = QDoubleSpinBox()
        h.setRange(0.5, 1000)
        h.setValue(10)
        h.setSuffix(" mm")
        form.addRow(tr("Text"), ed)
        form.addRow(tr("Font"), font)
        form.addRow("", bold)
        form.addRow(tr("Cap height"), h)
        form.addRow(QLabel(tr("After placing: Push/Pull. Alt held = separate part\n"
                              "(e.g. inlaid text in another color).")))
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        form.addRow(bb)
        if dlg.exec() != QDialog.Accepted or not ed.text().strip():
            if not self.view.tools["text"].loops:
                self.set_tool("select")
            return
        self._last_text = ed.text()
        self.view.tools["text"].set_text(ed.text(), font.currentFont().family(), h.value(), bold.isChecked())
        if self.view.tool is not self.view.tools["text"]:
            self.view.set_tool("text")
    # ------------------------------------------------------------ printing
    def print_check(self):
        part_list = ops.parts(self.doc)
        msgs = ops.check_parts(part_list, self.settings.bed_size, self.settings.overhang_limit)
        if not part_list:
            msgs = [("info", tr("The model has no volumes yet."))]
        loose = len(self.doc.root.loose_edges())
        if loose:
            msgs.append(("info", trn("{n} loose edge without a face is not printed.",
                                     "{n} loose edges without a face are not printed.",
                                     loose).format(n=loose)))
        # the levels are the identifiers of ops.check_parts (Dutch, not shown)
        icons = {"ok": "✔", "info": "ℹ", "waarschuwing": "⚠", "fout": "✖"}
        colors = {"ok": theme.color("ok"), "info": theme.color("info"),
                  "waarschuwing": theme.color("warn"), "fout": theme.color("error")}
        html = tr("<h3>Print Check</h3><p>Every part (group or loose shape) must be a closed "
                  "volume: no holes, no double or loose faces. Only closed volumes are "
                  "exported.</p>") + "<ul>"
        for level, text in msgs:
            html += f'<li style="color:{colors[level]}">{icons[level]} {text}</li>'
        html += "</ul>"
        dlg = QDialog(self)
        dlg.setWindowTitle(tr(PANEL_PRINT_CHECK))
        dlg.resize(620, 420)
        lay = QVBoxLayout(dlg)
        tb = QTextBrowser()
        tb.setHtml(html)
        lay.addWidget(tb)
        row = QHBoxLayout()
        b1 = QPushButton(tr("Drop to Bed"))
        b1.clicked.connect(lambda: (self.drop_to_bed(), dlg.accept()))
        b2 = QPushButton(tr("Close"))
        b2.clicked.connect(dlg.accept)
        row.addWidget(b1)
        if ops.spots(self.doc):
            # the spots that are not closed, one by one in the Print Check panel
            b3 = QPushButton(tr("Show one by one"))
            b3.setObjectName("print_check_spots")
            b3.clicked.connect(lambda: (dlg.accept(), self.show_print_spots()))
            row.addWidget(b3)
        row.addStretch(1)
        row.addWidget(b2)
        lay.addLayout(row)
        dlg.exec()

    def show_print_spots(self):
        """Print Check > Show one by one: the panel, on the first spot that is not closed."""
        self.open_print_check()
        self.print_panel.refresh()
        self.print_panel.show_spot(0)

    def show_help(self):
        """Help > Keyboard Shortcuts: the keys of the scheme that is on now."""
        rows = "".join(
            f"<tr><td><b>{self.shortcut_text(self.tool_actions[name])}</b></td>"
            f"<td>{tr(label)}</td></tr>"
            for name, label, _icon, _key in TOOL_INFO
            if self.sequence_texts(self.tool_actions[name]))
        eraser = self.shortcut_text(self.tool_actions["eraser"])
        pushpull = self.shortcut_text(self.tool_actions["pushpull"])
        html = tr(HELP_HTML).format(
            rows=rows,
            mouse=tr("Pan, with Shift: orbit") if self.view.middle_pans
            else tr("Orbit, with Shift: pan"),
            eraser=f" ({eraser})" if eraser else "",
            pushpull=f" ({pushpull})" if pushpull else "")
        dlg = QDialog(self)
        dlg.setWindowTitle(tr("Volura Help"))
        dlg.resize(700, 640)
        lay = QVBoxLayout(dlg)
        tb = QTextBrowser()
        tb.setHtml(html)
        lay.addWidget(tb)
        dlg.exec()

    # ------------------------------------------------------------ favourites
    def place_part_favourite(self, item) -> bool:
        """Draw > Parts > Favourites: the part of a favourite again, with the very settings
        it was saved with, so it comes out as it did from its dialog and in one undo step.

        False when the favourite does not work - Volura does not know that part anymore, or
        the settings do not fit it - and nothing is added to the model then; the favourite
        stays on the list, so Manage Favourites… can still take it off.
        """
        name = part_favourites.text_of(item, "name")
        method = part_favourites.text_of(item, "method")
        options = item.get("options") if isinstance(item, dict) else None
        if not part_favourites.is_part_method(method) or not callable(getattr(self, method, None)):
            self.view.set_status(
                tr("{name} is no longer a part that Volura knows.").format(name=name))
            return False
        try:
            getattr(self, method)(dict(options) if isinstance(options, dict) else {})
        except Exception as e:               # the part makers say in the status bar what went wrong
            self.view.set_status(tr("{name} failed: {error}").format(name=name, error=e))
            return False
        part = getattr(self, "_last_part", None)
        if part is not None and part["method"] == method:
            # the favourite just placed is the last part too: its name travels on
            part["title"] = part_favourites.text_of(item, "title") or name
        return True


def _remember_part(win, method, options):
    """The part of `method` made with `options` is the last one this window made.

    The title is still empty: the command in Draw > Parts that ran adds it afterwards, with
    the text of its menu item (`note_part_title` in volura/app.py, connected after the
    command itself)."""
    win._part_made = getattr(win, "_part_made", 0) + 1
    win._last_part = {"method": method, "title": "",
                      "options": part_favourites.jsonable(options)}


def _remember_every_part(cls):
    """Wrap every `make_..._model` of the mixin, so a part is remembered in one place and not
    in the forty-odd dialogs that call these methods.

    A part that its own settings refuse right away raises and is not remembered; what is kept
    are the settings as JSON holds them, so a favourite outlives this run of Volura. The makers
    themselves are not changed, they only run one call deeper.
    """
    for name in [n for n in dir(cls) if n.startswith("make_") and n.endswith("_model")]:
        make = getattr(cls, name)
        if not callable(make):
            continue

        def remembered(self, options, _make=make, _name=name):
            made = _make(self, options)
            _remember_part(self, _name, options)
            return made

        remembered.__name__ = name
        remembered.__qualname__ = f"{cls.__name__}.{name}"
        remembered.__doc__ = make.__doc__
        setattr(cls, name, remembered)
    return cls


_remember_every_part(PrintMixin)
