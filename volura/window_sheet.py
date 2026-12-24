"""The worksheet side of the main window: the 2D methods of Volura.

Step 1 of splitting `volura/app.py`: the methods that work on the drawing of the
worksheet moved here verbatim, into a plain mixin that `MainWindow` inherits. The sheet
and the nesting, the box with finger joints, the living hinge, the vent pattern, the fit
test and the spur gear sheet, the material test, the holding tabs and the round and
dogbone corners, the exports for laser and mill and as 2D vector, putting 3D on the
worksheet and the live links between the two sides.

The methods that ask something with a message box, a file dialog or an input dialog stay
in `volura/app.py`, together with the actions that call all of this; the window still
owns everything, this module only holds the code.
"""
from __future__ import annotations

import os
from dataclasses import replace

import manifold3d as mf
import numpy as np
from PySide6.QtCore import QMarginsF, QPointF, QSizeF, Qt
from PySide6.QtGui import (QBrush, QColor, QPainter, QPainterPath, QPageLayout, QPageSize,
                           QPdfWriter, QPen, QPolygonF)
from PySide6.QtWidgets import QDialog

from . import (abacus, advent, automaton, background, bat_box, bed_photo, birdhouse, bird_feeder, bookend, boxgen,
               calendar_discs,
               cam, cabinet, celtic, chess_pieces,
               clock_face, collisions,
               dice_tower, dxf, doll_furniture, edge_lit, egg_crate, errors, flatpack, fold_box, fonts, game_board, gcode, gcode_mill,
               gears, inlay, insect_hotel,
               jigsaw, key_rack, kumiko, lantern, layered_sign, linking, material_test,
               marble_run, maze,
               mobile, name_list,
               name_train, napkin_holder,
               nesting, ops, ornament, pen_plot, picture_frame, photo_trace, pinhole_camera,
               periscope, polygon_box,
               print_cut, puzzles, ring_bowl, rotary, shadow_box, sheet3d,
               sheet_image, sheettools, slice_stack, sliceform, speaker_bandpass,
               speaker_bandpass_cab,
               speaker_box, speaker_dialogs, speaker_horn, speaker_hornload,
               speaker_schematic, speaker_top, spice_rack, spiro, sundial, stamp, stencil, svg,
               tiling,
               tissue_box, topo_map, toy_car, trebuchet, truss_bridge,
               vector_export,
               vinyl, wine_rack, xylophone)
from .brep import Entities
from .i18n import tr, tr_noop, trn
from .icons import icon
from .model import ROOT
from .panels import swatch
from .part_dialogs import SpurGearDialog
from .sheet_dialogs import (AbacusDialog, AlignMarksDialog, AdventCalendarDialog, AutoArrangeDialog,
                            AutomatonDialog,
                            BatBoxDialog, BirdhouseDialog, BirdFeederDialog, BookendDialog,
                            BoxJointDialog,
                            CabinetDialog,
                            CelticKnotDialog, ChessPiecesDialog, ClockFaceDialog, DiceTowerDialog,
                            DogboneCornersDialog,
                            DollFurnitureDialog, DrawerDividersDialog, EdgeLitDialog,
                            FitTestDialog, FlatPackJointDialog, FoldBoxDialog, GameBoardDialog,
                            GCODE_S_MAX_DEFAULT,
                            HoldingTabsDialog, InlayDialog, InsectHotelDialog, JigsawDialog,
                            KeyRackDialog,
                            KumikoDialog,
                            LayeredSignDialog, LanternDialog,
                            LivingHingeDialog, MarbleRunDialog, MaterialTestDialog, MazeDialog,
                            MobileDialog,
                            NameListDialog, NameTrainDialog, NapkinHolderDialog,
                            OrnamentDialog, PictureFrameDialog, PinholeCameraDialog,
                            PeriscopeDialog,
                            PrintCutMarksDialog, PerpetualCalendarDialog, PolygonBoxDialog,
                            PuzzleDialog, RingBowlDialog,
                            RoundCornersDialog, RubberStampDialog, ShadowBoxDialog,
                            SheetExportDialog,
                            SheetSettingsDialog, SliceformDialog, SliceStackDialog,
                            SpiceRackDialog, SpiroDialog, SundialDialog,
                            StencilDialog,
                            TilingDialog, TissueBoxDialog, TrebuchetDialog,
                            TopoMapDialog, ToyCarDialog,
                            TrussBridgeDialog, VectorExportDialog, VentPatternDialog,
                            XylophoneDialog, bookend_loops,
                            key_rack_letters, name_train_letters, sign_loops, spiro_pattern,
                            WineRackDialog)
from .sheettools import joined_paths
from .tools import format_length
from .vector2d import (SHEET_SPACING, Drawing, LASER_OPS, MILL_OPS, OP_LABELS, VPath,
                       _transform_meta, default_layer_names, layer_param, next_src, polygon_area)

#: mm of root mean square that a fit of a whole linked shape may be off and still say where it
#: lies; a fit that is further off paired the loops up wrongly, and the outline decides instead
PLACEMENT_FIT = 0.05

#: how close the normal and the plane of a face must be to the plane a link of a face
#: remembers for that face to be the linked one
FACE_PLANE_TOL = 1e-3

#: mm: the width a picture gets on the worksheet, unless the sheet is narrower than that
PICTURE_WIDTH = 100.0


#: mm between the cabinet and the printed pieces of a top in the 3D preview
WAVEGUIDE_GAP_MM = 6.0

#: mm³, the overlap of two parts of the speaker preview that is no longer a modelling sliver
SPEAKER_CLASH_MM3 = 1.0

#: the colour of a part of the preview that stands in another part
SPEAKER_CLASH_COLOR = "#c62828"

#: mm, the maximum deviation of a dummy driver or mounted waveguide in the model: they are
#: only there to look at, and a wide waveguide is tessellated far finer than that shows
SPEAKER_DUMMY_TOL = 0.5

#: %, the power the fold lines of a folding box or card burn on: light enough that the
#: board takes a line in it and bends there instead of cutting through
SCORE_POWER = 15.0

#: the colour of the layers of a rubber stamp: the background burns deepest and is the
#: darkest, the rings of the shoulder are lighter, as the slope they are reads
STAMP_BACK_COLOR = "#404040"
STAMP_RING_COLOR = "#808080"


def _flatpack_paths(sheet, shape, line, plan) -> list:
    """The loops of a flat-pack joint as paths of the worksheet.

    The tabbed panel keeps the layer, the style and the source number of the outline it
    replaced, and its wedge holes come with it under that same number, so they are holes
    in the panel and not shapes of their own. The slots get the layer of the line they
    replace and the wedges the layer of the panel, each with a source number of its own:
    they are separate pieces of sheet, not part of either panel.
    """
    area = polygon_area(plan["panel"])
    src = next_src(sheet.paths)
    out = []

    def loop(pts, layer, number, hole_of=None):
        q = np.ascontiguousarray(np.asarray(pts, dtype=float), dtype=float)
        if hole_of is not None and polygon_area(q) * float(hole_of) > 0.0:
            q = np.ascontiguousarray(q[::-1])       # a hole runs the other way to its part
        return VPath(q, True, layer, True, "nonzero", int(number), {})

    out.append(loop(plan["panel"], shape.layer, shape.src))
    out += [loop(hole, shape.layer, shape.src, area) for hole in plan["holes"]]
    for slot in plan["slots"]:
        out.append(loop(slot, line.layer, src))
        src += 1
    for wedge in plan["wedges"]:
        out.append(loop(wedge, shape.layer, src))
        src += 1
    return out


def _stamp_shift(made, sel, spacing=stamp.SPACING) -> np.ndarray:
    """How far a stamp must move to stand to the right of the shapes it is made of, centred
    on them in Y: the stamp is a new piece next to the drawing and not a replacement of it."""
    here = np.vstack([np.asarray(p.pts, dtype=float) for p in sel if len(p.pts)])
    mine = np.vstack([np.asarray(q, dtype=float) for q in made["outline"] if len(q)])
    dx = float(here[:, 0].max()) + float(spacing) - float(mine[:, 0].min())
    dy = 0.5 * (float(here[:, 1].min() + here[:, 1].max())
                - float(mine[:, 1].min() + mine[:, 1].max()))
    return np.array([dx, dy])


def _strip_names(made, height=6.0) -> list:
    """The name of every strip of a drawer divider insert as contours on the worksheet.

    `made` is the result of `egg_crate.dividers`, with its "labels": the name of every
    strip and the point of the worksheet where it stands. The letters are centred on that
    point and scaled to the strip they belong to, so a short strip gets small letters
    rather than letters over its edge; the list is empty when the font yields nothing, as
    in a window without a Qt application.
    """
    out = []
    for strip, (name, point) in zip(made["strips"], made["labels"]):
        pts = np.asarray(strip["cut"], dtype=float)
        span = pts.max(axis=0) - pts.min(axis=0)
        wide = max(1, len(str(name)))
        h = max(1.0, min(float(height), 0.3 * float(span[1]),
                         1.2 * float(span[0]) / wide))
        loops = fonts.text_loops(str(name), height=h)
        if not loops:
            continue
        room = 0.8 * float(span[0])
        got = np.concatenate([np.asarray(L, dtype=float) for L in loops])
        scale = min(1.0, room / float(got[:, 0].max() - got[:, 0].min())) if \
            float(got[:, 0].max() - got[:, 0].min()) > 1e-9 else 1.0
        scaled = [np.ascontiguousarray(np.asarray(L, dtype=float) * scale) for L in loops]
        allp = np.concatenate(scaled)
        shift = np.asarray(point, dtype=float) - 0.5 * (allp.min(axis=0) + allp.max(axis=0))
        out.append([np.ascontiguousarray(L + shift, dtype=float) for L in scaled])
    return out


def _speaker_source(design, alignment: str = "automatic"):
    """The module a design belongs to and the design its panels, drawing and volumes come from.

    A cabinet is drawn from the box it is really built as - the port may have been refused -
    while a horn is folded straight out of what was asked for, so its panels follow the design
    itself and the search behind it is done only once. A top builds the same way: its box is
    aligned by ``speaker_top`` itself, on every call, so the design is handed on as it is. A
    horn-loaded top comes back with the alignment it settled on, so its panels, its flare and
    its printed waveguide all follow the horn that is really built. A bandpass is drawn from the
    two chambers its rules fill in, so the design it asks for is the one that is built.
    """
    if isinstance(design, speaker_horn.Design):
        return speaker_horn, design
    if isinstance(design, speaker_top.Design):
        return speaker_top, design
    if isinstance(design, speaker_hornload.Design):
        return speaker_hornload, speaker_hornload.built_design(design)
    if isinstance(design, speaker_bandpass.Design):
        return speaker_bandpass_cab, speaker_dialogs.bandpass_built(design, alignment)
    return speaker_box, speaker_box.built_design(design)


def _bed_of(options, bed) -> list:
    """The bed as the dialog of the top chose it, with the bed of the printer under it.

    A value that is missing, empty or not a number falls back, because a design from a setting
    or a script has no reason to carry the three fields at all.
    """
    out = []
    for key, fallback in zip(("bed_w", "bed_d", "bed_h"), bed):
        try:
            value = float(options.get(key, fallback))
        except (TypeError, ValueError):
            value = float(fallback)
        out.append(value if value > 0 else float(fallback))
    return out


def _waveguide_model(mod, design, options, outer, shift, bed):
    """The printed waveguide of a top, laid flat on the bed next to the cabinet.

    ``waveguide_pieces`` of the module of the design decides how many pieces the waveguide
    becomes and gives every one of them already standing on the bed; here they only slide to a
    place next to the cabinet, in a row that makes a new row when the bed runs out of width. A
    bed that is too small for the pieces raises the sentence of that module, which says what it
    would need.

    Nothing is ever slid back towards the cabinet: a cabinet wider than the bed leaves no width
    beside it, and a piece that is then pushed onto the bed stands in the cabinet or in the piece
    before it. Such a piece hangs over the side of the bed, beside its cabinet, in a new row.
    """
    sizes = _bed_of(options, bed)
    bx = sizes[0]
    pieces = mod.waveguide_pieces(design, sizes, str(options.get("wg_joint", "pennen")))
    right = shift[0] + float(outer[0])              # the side of the cabinet, nothing stands in it
    limit = max(bx, right)                          # the width the row may use
    x0, y = max(right + WAVEGUIDE_GAP_MM, 0.0), max(shift[1], 0.0)
    placed, x, row = [], x0, 0.0
    for name, piece in pieces:
        box = np.asarray(piece.bounding_box(), dtype=float)
        w, d = float(box[3] - box[0]), float(box[4] - box[1])
        if x + w > limit:
            x, y, row = x0, y + row + WAVEGUIDE_GAP_MM, 0.0
        placed.append((str(name), piece.translate((x - float(box[0]), y - float(box[1]),
                                                   -float(box[2])))))
        x, row = x + w + WAVEGUIDE_GAP_MM, max(row, d)
    return placed


def _speaker_group_names(solids):
    """The group names of dummy drivers or the mounted waveguide, under the cabinet they are in."""
    return [(tr("Speaker cabinet - {name}").format(name=name), man) for name, man in solids]


def _speaker_front(panels, manifolds):
    """The front panel already in the model, or None when the cabinet has none."""
    front = boxgen.PANEL_LABELS["front"]
    for item, man in zip(panels, manifolds):
        if str(item.get("label", "")) == front:
            return man
    return None


def _speaker_trim(panels, manifolds, names):
    """The panels called `names` in the model, joined as one trim, or None when none is there."""
    found = [man for item, man in zip(panels, manifolds) if str(item.get("name", "")) in names]
    if not found:
        return None
    return mf.Manifold.batch_boolean(found, mf.OpType.Add)


def _speaker_solids(solids, shift, trim=None):
    """Dummy drivers or a mounted waveguide in the model, with the panel they lie on away."""
    out = []
    for name, man in solids:
        try:
            man = man.translate(shift)
            if trim is not None:
                man = man - trim
        except Exception:
            continue
        if man.status() != mf.Error.NoError or man.is_empty() or man.volume() <= 0.0:
            continue
        out.append((str(name), man))
    return out


def _speaker_clashes(solids, dynamic):
    """The names of the moving parts in the preview that stand in another part."""
    if not dynamic or not solids:
        return set()
    try:
        hits = collisions.collisions(solids, min_volume=SPEAKER_CLASH_MM3)
    except Exception:
        return set()
    dynamic = set(dynamic)
    return {name for hit in hits for name in (hit["a"], hit["b"]) if name in dynamic}


class SheetMixin:
    """The worksheet methods of `MainWindow`; the window itself lives in the app."""

    # ------------------------------------------------------------ sheet and nesting
    def open_sheet_settings(self):
        """View > Sheet…: size, thickness, margin, gap and number of sheets."""
        self.set_mode("2d")
        dlg = SheetSettingsDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return
        values = dlg.values()
        sheet = self.doc.sheet

        def change():
            sheet.sheet_w = values["w"]
            sheet.sheet_h = values["h"]
            sheet.sheet_thickness = values["thickness"]
            sheet.sheet_margin = values["margin"]
            sheet.sheet_gap = values["gap"]
            sheet.sheet_count = values["count"]
        self.doc.checkpoint()
        change()
        self.doc.notify()
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        message = (tr("Sheet {w:g} × {h:g} mm, {count} sheet, margin {margin:g} mm, gap {gap:g} mm")
                   if values["count"] == 1 else
                   tr("Sheet {w:g} × {h:g} mm, {count} sheets, margin {margin:g} mm, gap {gap:g} mm"))
        self.hint.setText(message.format(w=values["w"], h=values["h"], count=values["count"],
                                         margin=values["margin"], gap=values["gap"]))
        self.setFocus()

    def auto_arrange(self, options=None):
        """View > Auto Arrange…: arrange parts economically over the sheets."""
        self.set_mode("2d")
        if not self.doc.sheet.paths:
            self.hint.setText(tr("There is nothing on the worksheet to arrange."))
            return
        if options is None:
            dlg = AutoArrangeDialog(self)
            if dlg.exec() != QDialog.Accepted:
                self.setFocus()
                return
            options = dlg.options()
        self.sheet_view.auto_arrange(options)
        self.setFocus()

    # ------------------------------------------------------------ bed photo
    #: pixels per millimetre of the straightened photo of the bed
    BED_PHOTO_PPM = 2.0

    #: photo pixels above which the straightening runs in the background, so the
    #: window does not freeze on a photo from a modern phone
    BED_PHOTO_BIG_PIXELS = 1_000_000

    def straighten_bed_photo(self, img, corners, bed_w, bed_h):
        """The photo of the bed straightened to the bed size in millimetres; a big
        photo runs through the background runner. None when it failed."""
        if img.shape[0] * img.shape[1] > self.BED_PHOTO_BIG_PIXELS:
            text = tr("Straightening the bed photo…")

            def work(report):
                report(None, text)
                return bed_photo.straighten(img, corners, bed_w, bed_h, self.BED_PHOTO_PPM)
            job = background.run(self, work, text=text, wait=True)
            if job.error is not None:
                self.hint.setText(str(job.error))
                return None
            return job.result
        try:
            return bed_photo.straighten(img, corners, bed_w, bed_h, self.BED_PHOTO_PPM)
        except ValueError as e:
            self.hint.setText(str(e))
            return None

    def show_bed_photo(self, img, bed_w, bed_h):
        """The straightened photo under the grid and the paths of the worksheet."""
        self.sheet_view.set_bed_photo(sheet_image.qimage_of(img), bed_w, bed_h)

    def apply_bed_photo(self, corners, bed_w, bed_h):
        """Straighten the loaded photo with these corners and show it under the drawing."""
        if self._bed_photo_src is None:
            return None
        img = self.straighten_bed_photo(self._bed_photo_src, corners, bed_w, bed_h)
        if img is None:
            return None
        self.show_bed_photo(img, bed_w, bed_h)
        return img

    def remember_bed_corners(self, corners, bed_w, bed_h):
        """The corners as fractions of the photo - so a photo of another resolution
        from the same fixed camera still fits - and the bed size in the settings."""
        ph, pw = self._bed_photo_src.shape[:2]
        self.settings.bed_photo_corners = bed_photo.format_corners(
            np.asarray(corners, dtype=float) / [pw, ph])
        self.settings.bed_photo_w = float(bed_w)
        self.settings.bed_photo_h = float(bed_h)
        self.settings.save()

    def toggle_bed_photo(self, checked):
        """View > Bed Photo > Show Bed Photo: the photo under the drawing or not."""
        self.settings.bed_photo_show = bool(checked)
        self.settings.save()
        self.sheet_view.set_bed_photo_shown(bool(checked))

    def remove_bed_photo(self):
        """View > Bed Photo > Remove Bed Photo: the photo off the worksheet."""
        self._bed_photo_src = None
        self.sheet_view.clear_bed_photo()
        self.hint.setText(tr("The bed photo is removed."))

    # ------------------------------------------------------------ box with finger joints
    def box_joint_dialog(self):
        """View > Box with Finger Joints…: the panels on the worksheet or as a 3D preview."""
        dlg = BoxJointDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        if options["mode"] == BoxJointDialog.MODEL:
            made = self.make_box_model(options)
        else:
            made = self.make_box_sheet(options)
        self.setFocus()
        return made

    def box_panels_from(self, options):
        """The panels of the box from an options dict; `ValueError` for impossible sizes."""
        o = dict(options or {})
        sheet = self.doc.sheet
        t = float(o.get("t") or sheet.sheet_thickness or boxgen.DEFAULT_THICKNESS)
        return boxgen.box_panels(float(o.get("w", 100.0)), float(o.get("d", 60.0)),
                                 float(o.get("h", 40.0)), t, o.get("finger_w"),
                                 bool(o.get("inner", True)), str(o.get("lid", "none")),
                                 float(o.get("kerf", 0.0) or 0.0),
                                 float(o.get("pin_d") or boxgen.HINGE_PIN_D))

    def _box_failure(self, error, note, message):
        """A failed box: a clear text in the status bar, never a crash.

        `note` is the English text for the log, `message` the translated template with
        {error} for the status bar."""
        if isinstance(error, ValueError):
            self.hint.setText(str(error))
        else:
            errors.log_exception(note=f"{note}: {error}")
            self.hint.setText(message.format(error=error))
        return None

    def make_box_sheet(self, options):
        """"On Worksheet": the cutting outlines on the worksheet, auto arranged on the sheet.

        One undo step: the panels go on in the same step and their place comes straight
        from the auto arrange. Without a sheet size they stay side by side.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        try:
            panels = self.box_panels_from(options)
            drawing = boxgen.panels_to_drawing(panels, layer=sheet.default_layer("cut") or None,
                                               label_layer=sheet.default_layer("engrave") or None,
                                               labels=bool(options.get("labels", True)))
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the box", tr("The box failed: {error}"))
        note = ""
        used = 0
        if sheet.sheet_w and sheet.sheet_h:
            try:
                placements = nesting.nest(nesting.parts_of(drawing), float(sheet.sheet_w),
                                          float(sheet.sheet_h), float(sheet.sheet_margin),
                                          float(sheet.sheet_gap))
            except ValueError as e:
                note = f" ({e})"
            except Exception as e:
                return self._box_failure(e, "arranging", tr("The arranging failed: {error}"))
            else:
                drawing = self._nest_box_drawing(drawing, placements, sheet)
                used = max((si for (_p, si, *_r) in placements), default=0) + 1
        else:
            note = tr(" (no sheet size: choose View > Sheet… to arrange)")
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        if used:
            sheet.sheet_count = max(int(sheet.sheet_count or 1), used)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        W, D, H = boxgen.box_size(float(options.get("w", 100.0)), float(options.get("d", 60.0)),
                                  float(options.get("h", 40.0)),
                                  float(options.get("t") or sheet.sheet_thickness
                                          or boxgen.DEFAULT_THICKNESS),
                                  bool(options.get("inner", True)),
                                  str(options.get("lid", "none")),
                                  float(options.get("pin_d") or boxgen.HINGE_PIN_D))
        if not used:
            message = tr("{n} panels of the box on the worksheet ({w:g} × {d:g} × {h:g} mm){note}")
        elif used == 1:
            message = tr("{n} panels of the box on the worksheet ({w:g} × {d:g} × {h:g} mm), "
                         "arranged on {used} sheet{note}")
        else:
            message = tr("{n} panels of the box on the worksheet ({w:g} × {d:g} × {h:g} mm), "
                         "arranged on {used} sheets{note}")
        self.hint.setText(message.format(n=len(panels), w=W, d=D, h=H, used=used, note=note))
        return added

    def _nest_box_drawing(self, drawing, placements, sheet):
        """Put the arranged places on the drawing: every panel with its engraving."""
        spacing = float(sheet.sheet_w) + SHEET_SPACING
        out = Drawing(layers={n: replace(l, params=dict(l.params))
                              for n, l in drawing.layers.items()},
                      **sheet._sheet_kwargs())
        for (part, si, angle, dx, dy) in placements:
            M = nesting.place_transform(part, angle, dx, dy, origin=(si * spacing, 0.0))
            lin, off = M[:2, :2], M[:2, 2]
            for p in part.paths:
                q = np.asarray(p.pts, dtype=float) @ lin.T + off
                out.paths.append(VPath(np.ascontiguousarray(q), p.closed, p.layer, p.filled,
                                       p.rule, p.src, _transform_meta(p.meta, lin, off)))
                out.ensure_layer(p.layer)
        return out

    def make_box_model(self, options):
        """"Preview in 3D": every panel as its own group, in its place in the box."""
        self.set_mode("3d")
        try:
            panels = self.box_panels_from(options)
            solids = boxgen.panels_to_manifolds(panels)
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the box", tr("The box failed: {error}"))
        t = float(options.get("t") or self.doc.sheet.sheet_thickness
                  or boxgen.DEFAULT_THICKNESS)
        W, D, H = boxgen.box_size(float(options.get("w", 100.0)), float(options.get("d", 60.0)),
                                  float(options.get("h", 40.0)), t,
                                  bool(options.get("inner", True)),
                                  str(options.get("lid", "none")),
                                  float(options.get("pin_d") or boxgen.HINGE_PIN_D))
        bx, by, _bz = self.settings.bed_size
        shift = (bx / 2.0 - W / 2.0, by / 2.0 - D / 2.0, 0.0)
        self.doc.checkpoint()
        groups = []
        for p, man in zip(panels, solids):
            g = ops.group_from_manifold(self.doc, man.translate(shift),
                                        self.settings.current_color,
                                        tr("Box - {name}").format(name=p.name))
            groups.append(g)
        self.doc.set_selection([("g", g.id, g.id) for g in groups])
        self.doc.notify()
        self.view.zoom_extents()
        self.hint.setText(tr("{n} panels of the box placed in the model ({w:g} × {d:g} × {h:g} mm)")
                          .format(n=len(groups), w=W, d=D, h=H))
        return groups

    # ------------------------------------------------------------ lantern
    def lantern_dialog(self):
        """Laser and Mill > Lantern…: the flat parts on the worksheet or the lantern in 3D."""
        dlg = LanternDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.lantern_sides = int(options["sides"])
        self.settings.lantern_w = float(options["w"])
        self.settings.lantern_h = float(options["h"])
        self.settings.lantern_t = float(options["t"])
        self.settings.lantern_pattern = str(options["pattern"])
        self.settings.lantern_size = float(options["size"])
        self.settings.lantern_web = float(options["web"])
        self.settings.lantern_margin = float(options["margin"])
        self.settings.lantern_seed = int(options["seed"])
        self.settings.lantern_word = str(options["word"])
        self.settings.lantern_tealight = float(options["tealight_d"])
        self.settings.lantern_top_hole = float(options["top_hole"])
        self.settings.save()
        if options["mode"] == LanternDialog.MODEL:
            made = self.make_lantern_model(options)
        else:
            made = self.make_lantern_sheet(options)
        self.setFocus()
        return made

    def lantern_spec_from(self, options):
        """The keyword arguments of `lantern.lantern` from an options dict as the dialog
        gave it, with the defaults of the core for anything missing."""
        o = dict(options or {})
        return {"w": float(o.get("w", 80.0)), "h": float(o.get("h", 120.0)),
                "t": float(o.get("t", 3.0)), "pattern": str(o.get("pattern", "hex")),
                "size": float(o.get("size", 8.0)), "web": float(o.get("web", 2.5)),
                "margin": float(o.get("margin", 10.0)), "seed": int(o.get("seed", 1)),
                "word": str(o.get("word", "")), "sides": int(o.get("sides", 4)),
                "tealight_d": float(o.get("tealight_d", lantern.TEALIGHT_D)),
                "top_hole": float(o.get("top_hole", 0.6))}

    def make_lantern_sheet(self, options):
        """"On Worksheet": the flat parts of the lantern on the cut layer, in the free
        place to the right of the drawing.

        One undo step, the same as the box: the parts go on in the same step and come
        back together when it is undone. The slits of the hinges of the hexagonal wall
        are cuts too and go on the cut layer as well, so the wall bends at every corner.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        try:
            made = lantern.lantern(**self.lantern_spec_from(options))
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the lantern", tr("The lantern failed: {error}"))
        b = sheet.bounds()
        dx = float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0)) if b is not None else 0.0
        dy = float(b[1]) if b is not None else 0.0
        shift = np.array([dx, dy], dtype=float)
        cut = sheet.default_layer("cut") or default_layer_names("cut")[0]
        drawing = Drawing()
        drawing.ensure_layer(cut, "#ff0000", "cut")
        for loop in made["cut"]:
            drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=True, layer=cut,
                             src=1)
        for slit in made["slits"]:
            drawing.add_path(np.asarray(slit, dtype=float) + shift, closed=False, layer=cut,
                             src=1)
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        self.hint.setText(tr("{n} parts of the lantern on the worksheet ({w:g} × {h:g} mm)")
                          .format(n=made["parts"], w=float(options.get("w", 80.0)),
                                  h=float(options.get("h", 120.0))))
        return added

    def make_lantern_model(self, options):
        """"Preview in 3D": every panel as its own group, in its place in the lantern -
        the way the box command places the panels of the box."""
        self.set_mode("3d")
        try:
            made = lantern.lantern(**self.lantern_spec_from(options))
            panels = made["panels"]
            solids = boxgen.panels_to_manifolds(panels)
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the lantern", tr("The lantern failed: {error}"))
        pts = np.vstack([np.asarray(p.placed(), dtype=float) for p in panels])
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        bx, by, _bz = self.settings.bed_size
        shift = (bx / 2.0 - 0.5 * (lo[0] + hi[0]), by / 2.0 - 0.5 * (lo[1] + hi[1]),
                 -float(lo[2]))
        self.doc.checkpoint()
        groups = []
        for p, man in zip(panels, solids):
            g = ops.group_from_manifold(self.doc, man.translate(shift),
                                        self.settings.current_color,
                                        tr("Lantern - {name}").format(name=p.name))
            groups.append(g)
        self.doc.set_selection([("g", g.id, g.id) for g in groups])
        self.doc.notify()
        self.view.zoom_extents()
        self.hint.setText(tr("{n} parts of the lantern placed in the model "
                             "({w:g} × {h:g} mm)")
                          .format(n=len(groups), w=float(options.get("w", 80.0)),
                                  h=float(options.get("h", 120.0))))
        return groups

    # ------------------------------------------------------------ napkin holder
    def napkin_dialog(self):
        """Laser and Mill > Napkin Holder…: the flat parts of a napkin holder on the
        worksheet."""
        dlg = NapkinHolderDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.napkin_size = float(options["napkin"])
        self.settings.napkin_stack = float(options["stack"])
        self.settings.napkin_t = float(options["t"])
        self.settings.napkin_wall = float(options["wall_h"])
        self.settings.napkin_pattern = str(options["pattern"])
        self.settings.napkin_hole = float(options["size"])
        self.settings.napkin_web = float(options["web"])
        self.settings.napkin_seed = int(options["seed"])
        self.settings.napkin_word = str(options["word"])
        self.settings.napkin_fit = float(options["fit"])
        self.settings.save()
        made = self.make_napkin_sheet(options)
        self.setFocus()
        return made

    def napkin_spec_from(self, options):
        """The keyword arguments of `napkin_holder.napkin_holder` from an options dict as
        the dialog gave it, with the defaults of the core for anything missing."""
        o = dict(options or {})
        return {"napkin": float(o.get("napkin", 165.0)),
                "stack": float(o.get("stack", 50.0)), "t": float(o.get("t", 4.0)),
                "wall_h": float(o.get("wall_h", 0.0)),
                "pattern": str(o.get("pattern", "hex")),
                "size": float(o.get("size", 10.0)), "web": float(o.get("web", 3.0)),
                "seed": int(o.get("seed", 1)), "word": str(o.get("word", "")),
                "fit": float(o.get("fit", napkin_holder.FIT_DEFAULT))}

    def make_napkin_sheet(self, options):
        """"OK": the flat parts of the napkin holder on the cut layer, in the free place
        to the right of the drawing.

        One undo step, the same as the lantern: the parts go on in the same step and come
        back together when it is undone.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        try:
            made = napkin_holder.napkin_holder(**self.napkin_spec_from(options))
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the napkin holder",
                                     tr("The napkin holder failed: {error}"))
        b = sheet.bounds()
        dx = float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0)) if b is not None else 0.0
        dy = float(b[1]) if b is not None else 0.0
        shift = np.array([dx, dy], dtype=float)
        cut = sheet.default_layer("cut") or default_layer_names("cut")[0]
        drawing = Drawing()
        drawing.ensure_layer(cut, "#ff0000", "cut")
        for loop in made["cut"]:
            drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=True, layer=cut,
                             src=1)
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        self.hint.setText(tr("{n} parts of the napkin holder on the worksheet "
                             "({w:g} × {h:g} mm)")
                          .format(n=len(made["parts"]), w=float(made["size"][0]),
                                  h=float(made["size"][1])))
        return added

    # ------------------------------------------------------------ tissue box cover
    def tissuebox_dialog(self):
        """Laser and Mill > Tissue Box Cover…: the flat parts of a tissue box cover on
        the worksheet."""
        dlg = TissueBoxDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.tissuebox_w = float(options["box_w"])
        self.settings.tissuebox_d = float(options["box_d"])
        self.settings.tissuebox_h = float(options["box_h"])
        self.settings.tissuebox_play = float(options["play"])
        self.settings.tissuebox_t = float(options["t"])
        self.settings.tissuebox_slot_w = float(options["slot_w"])
        self.settings.tissuebox_slot_l = float(options["slot_l"] or 0.0)
        self.settings.tissuebox_round = bool(options["round_top"])
        self.settings.tissuebox_pattern = str(options["pattern"])
        self.settings.tissuebox_size = float(options["size"])
        self.settings.tissuebox_web = float(options["web"])
        self.settings.tissuebox_word = str(options["word"])
        self.settings.tissuebox_notch = bool(options["notch"])
        self.settings.save()
        made = self.make_tissuebox_sheet(options)
        self.setFocus()
        return made

    def tissuebox_spec_from(self, options):
        """The keyword arguments of `tissue_box.tissue_box` from an options dict as the
        dialog gave it, with the defaults of the core for anything missing."""
        o = dict(options or {})
        return {"box_w": float(o.get("box_w", 240.0)), "box_d": float(o.get("box_d", 120.0)),
                "box_h": float(o.get("box_h", 90.0)), "play": float(o.get("play", 3.0)),
                "t": float(o.get("t", 3.0)), "slot_w": float(o.get("slot_w", 30.0)),
                "slot_l": None if not o.get("slot_l") else float(o["slot_l"]),
                "round_top": bool(o.get("round_top", False)),
                "pattern": str(o.get("pattern", "hex")),
                "size": float(o.get("size", 12.0)), "web": float(o.get("web", 3.0)),
                "seed": int(o.get("seed", 1)), "word": str(o.get("word", "")),
                "notch": bool(o.get("notch", True))}

    def make_tissuebox_sheet(self, options):
        """"OK": the flat parts of the tissue box cover on the cut layer, in the free
        place to the right of the drawing.

        One undo step, the same as the napkin holder: the parts go on in the same step
        and come back together when it is undone.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        try:
            made = tissue_box.tissue_box(**self.tissuebox_spec_from(options))
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the tissue box cover",
                                     tr("The tissue box cover failed: {error}"))
        b = sheet.bounds()
        dx = float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0)) if b is not None else 0.0
        dy = float(b[1]) if b is not None else 0.0
        shift = np.array([dx, dy], dtype=float)
        cut = sheet.default_layer("cut") or default_layer_names("cut")[0]
        drawing = Drawing()
        drawing.ensure_layer(cut, "#ff0000", "cut")
        for loop in made["cut"]:
            drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=True, layer=cut,
                             src=1)
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        W, D, H = made["size"]
        self.hint.setText(tr("{n} parts of the tissue box cover on the worksheet "
                             "({w:g} × {d:g} × {h:g} mm)")
                          .format(n=len(made["parts"]), w=W, d=D, h=H))
        return added

    # ------------------------------------------------------------ pinhole camera
    def pinhole_camera_dialog(self):
        """Laser and Mill > Pinhole Camera…: the flat parts of a pinhole camera on the
        worksheet."""
        dlg = PinholeCameraDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.pinhole_paper = str(options["paper"] or "custom")
        self.settings.pinhole_w = float(options["paper_w"])
        self.settings.pinhole_h = float(options["paper_h"])
        self.settings.pinhole_focal = float(options["focal"] or 0.0)
        self.settings.pinhole_t = float(options["t"])
        self.settings.pinhole_fit = float(options["fit"])
        self.settings.pinhole_tripod = bool(options["tripod"])
        self.settings.save()
        made = self.make_pinhole_camera(options)
        self.setFocus()
        return made

    def pinhole_camera_spec_from(self, options):
        """The keyword arguments of `pinhole_camera.pinhole_camera` from an options dict as
        the dialog gave it, with the defaults of the core for anything missing."""
        o = dict(options or {})
        return {"paper": o.get("paper"),
                "paper_w": float(o.get("paper_w", 100.0)),
                "paper_h": float(o.get("paper_h", 150.0)),
                "focal": None if not o.get("focal") else float(o["focal"]),
                "t": float(o.get("t", 3.0)), "fit": float(o.get("fit", 0.1)),
                "tripod": bool(o.get("tripod", True))}

    def make_pinhole_camera(self, options):
        """"OK": the flat parts of the pinhole camera on the cut layer, in the free place
        to the right of the drawing.

        One undo step, the same as the tissue box cover: the parts go on in the same step
        and come back together when it is undone.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        try:
            made = pinhole_camera.pinhole_camera(**self.pinhole_camera_spec_from(options))
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the pinhole camera",
                                     tr("The pinhole camera failed: {error}"))
        b = sheet.bounds()
        dx = float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0)) if b is not None else 0.0
        dy = float(b[1]) if b is not None else 0.0
        shift = np.array([dx, dy], dtype=float)
        cut = sheet.default_layer("cut") or default_layer_names("cut")[0]
        drawing = Drawing()
        drawing.ensure_layer(cut, "#ff0000", "cut")
        for loop in made["cut"]:
            drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=True, layer=cut,
                             src=1)
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        W, H, D = made["size"]
        self.hint.setText(tr("{n} parts of the pinhole camera on the worksheet "
                             "({w:g} × {h:g} × {d:g} mm)")
                          .format(n=len(made["parts"]), w=W, h=H, d=D))
        return added

    # ------------------------------------------------------------ periscope
    def periscope_dialog(self):
        """Laser and Mill > Periscope…: the flat parts of a periscope on the worksheet,
        and the mirrors on a layer of their own when they are asked for."""
        dlg = PeriscopeDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.periscope_mirror_w = float(options["mirror_w"])
        self.settings.periscope_mirror_h = float(options["mirror_h"])
        self.settings.periscope_mirror_t = float(options["mirror_t"])
        self.settings.periscope_length = float(options["length"])
        self.settings.periscope_t = float(options["t"])
        self.settings.periscope_fit = float(options["fit"])
        self.settings.periscope_mirrors = bool(options["cut_mirrors"])
        self.settings.save()
        made = self.make_periscope_sheet(options)
        self.setFocus()
        return made

    def periscope_spec_from(self, options):
        """The keyword arguments of `periscope.periscope` from an options dict as the
        dialog gave it, with the defaults of the core for anything missing."""
        o = dict(options or {})
        return {"mirror_w": float(o.get("mirror_w", 50.0)),
                "mirror_h": float(o.get("mirror_h", 70.0)),
                "mirror_t": float(o.get("mirror_t", 2.0)),
                "length": float(o.get("length", 400.0)),
                "t": float(o.get("t", 3.0)), "fit": float(o.get("fit", 0.2)),
                "cut_mirrors": bool(o.get("cut_mirrors", False))}

    def make_periscope_sheet(self, options):
        """"OK": the flat parts of the periscope on the cut layer and the mirrors on a
        layer "mirror" when they are asked for, in the free place to the right of the
        drawing.

        One undo step, the same as the pinhole camera: the parts go on in the same step
        and come back together when it is undone.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        try:
            made = periscope.periscope(**self.periscope_spec_from(options))
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the periscope",
                                     tr("The periscope failed: {error}"))
        b = sheet.bounds()
        dx = float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0)) if b is not None else 0.0
        dy = float(b[1]) if b is not None else 0.0
        shift = np.array([dx, dy], dtype=float)
        cut = sheet.default_layer("cut") or default_layer_names("cut")[0]
        drawing = Drawing()
        drawing.ensure_layer(cut, "#ff0000", "cut")
        for loop in made["cut"]:
            drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=True, layer=cut,
                             src=1)
        if made["mirrors"]:
            mirrors = drawing.ensure_layer("mirror", "#0000ff", "cut")
            for loop in made["mirrors"]:
                drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=True,
                                 layer=mirrors.name, src=1)
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        W, D, H = made["size"]
        self.hint.setText(tr("{n} parts of the periscope on the worksheet "
                             "({w:g} × {d:g} × {h:g} mm)")
                          .format(n=len(made["parts"]) + len(made["mirrors"]),
                                  w=W, d=D, h=H))
        return added

    # ------------------------------------------------------------ birdhouse
    def birdhouse_dialog(self):
        """Laser and Mill > Birdhouse…: the flat parts of a nesting box on the worksheet
        or the assembled house in the model."""
        dlg = BirdhouseDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.birdhouse_bird = str(options["bird"])
        self.settings.birdhouse_t = float(options["t"])
        self.settings.birdhouse_hole = float(options["hole"])
        self.settings.birdhouse_floor_w = float(options["floor_w"])
        self.settings.birdhouse_floor_d = float(options["floor_d"])
        self.settings.birdhouse_overhang = float(options["overhang"])
        self.settings.birdhouse_slope = float(options["slope"])
        self.settings.birdhouse_drain = bool(options["drain"])
        self.settings.birdhouse_marks = bool(options["marks"])
        self.settings.save()
        if options["mode"] == BirdhouseDialog.MODEL:
            made = self.make_birdhouse_model(options)
        else:
            made = self.make_birdhouse_sheet(options)
        self.setFocus()
        return made

    def birdhouse_spec_from(self, options):
        """The keyword arguments of `birdhouse.parts` from an options dict as the dialog
        gave it: the hole and the floor only matter for Custom, the birds have their own."""
        o = dict(options or {})
        bird = str(o.get("bird", birdhouse.DEFAULT_BIRD))
        custom = bird == "custom"
        return {"bird": bird,
                "t": float(o.get("t", birdhouse.DEFAULT_THICKNESS)),
                "hole": float(o.get("hole", birdhouse.CUSTOM_HOLE)) if custom else None,
                "floor": (float(o.get("floor_w", birdhouse.CUSTOM_FLOOR[0])),
                          float(o.get("floor_d", birdhouse.CUSTOM_FLOOR[1]))) if custom else None,
                "roof_overhang": float(o.get("overhang", birdhouse.DEFAULT_ROOF_OVERHANG)),
                "slope": float(o.get("slope", birdhouse.DEFAULT_ROOF_SLOPE)),
                "drain": bool(o.get("drain", True))}

    def make_birdhouse_sheet(self, options):
        """"On Worksheet": the flat parts on the cut layer and the pilot marks on the
        engrave layer, in the free place to the right of the drawing.

        One undo step, the same as the box: the parts go on in the same step and come
        back together when it is undone. Without the marks the engrave layer gets
        nothing.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        try:
            made = birdhouse.parts(**self.birdhouse_spec_from(options))
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the birdhouse", tr("The birdhouse failed: {error}"))
        b = sheet.bounds()
        dx = float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0)) if b is not None else 0.0
        dy = float(b[1]) if b is not None else 0.0
        off = np.array([dx, dy])
        cut = sheet.default_layer("cut") or default_layer_names("cut")[0]
        engrave = sheet.default_layer("engrave") or default_layer_names("engrave")[0]
        marks = bool(options.get("marks", True))
        drawing = Drawing()
        drawing.ensure_layer(cut, "#ff0000", "cut")
        if marks:
            drawing.ensure_layer(engrave, "#0000ff", "engrave")
        for part in made["cut"]:
            drawing.add_path(np.asarray(part["loop"], dtype=float) + off, closed=True,
                             layer=cut, filled=True, src=int(part["panel"]) + 1)
        if marks:
            for part in made["marks"]:
                drawing.add_path(np.asarray(part["loop"], dtype=float) + off, closed=True,
                                 layer=engrave, filled=True, src=int(part["panel"]) + 1)
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        W, D, H = made["size"]
        self.hint.setText(tr("{n} parts of the birdhouse on the worksheet ({w:g} × {d:g} × {h:g} mm)")
                          .format(n=len(made["panels"]), w=W, d=D, h=H))
        return added

    def make_birdhouse_model(self, options):
        """"In the model": the assembled house, every panel as its own group, the way
        `make_box_model` places the panels of the box."""
        self.set_mode("3d")
        try:
            made = birdhouse.parts(**self.birdhouse_spec_from(options))
            panels = made["panels"]
            solids = boxgen.panels_to_manifolds(panels)
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the birdhouse", tr("The birdhouse failed: {error}"))
        W, D, H = made["size"]
        bx, by, _bz = self.settings.bed_size
        shift = (bx / 2.0 - W / 2.0, by / 2.0 - D / 2.0, 0.0)
        self.doc.checkpoint()
        groups = []
        for p, man in zip(panels, solids):
            g = ops.group_from_manifold(self.doc, man.translate(shift),
                                        self.settings.current_color,
                                        tr("Birdhouse - {name}").format(name=p.name))
            groups.append(g)
        self.doc.set_selection([("g", g.id, g.id) for g in groups])
        self.doc.notify()
        self.view.zoom_extents()
        self.hint.setText(tr("{n} panels of the birdhouse placed in the model ({w:g} × {d:g} × {h:g} mm)")
                          .format(n=len(groups), w=W, d=D, h=H))
        return groups

    # ------------------------------------------------------------ bird feeder
    def bird_feeder_dialog(self):
        """Laser and Mill > Bird Feeder…: the flat parts of a seed feeder on the worksheet
        or the assembled feeder in the model."""
        dlg = BirdFeederDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.feeder_w = float(options["w"])
        self.settings.feeder_d = float(options["d"])
        self.settings.feeder_h = float(options["h"])
        self.settings.feeder_t = float(options["t"])
        self.settings.feeder_pitch = float(options["pitch"])
        self.settings.feeder_overhang = float(options["overhang"])
        self.settings.feeder_hopper = bool(options["hopper"])
        self.settings.feeder_gap = float(options["gap"])
        self.settings.feeder_rim = float(options["rim"])
        self.settings.feeder_marks = bool(options["marks"])
        self.settings.save()
        if options["mode"] == BirdFeederDialog.MODEL:
            made = self.make_bird_feeder_model(options)
        else:
            made = self.make_bird_feeder_sheet(options)
        self.setFocus()
        return made

    def bird_feeder_spec_from(self, options):
        """The keyword arguments of `bird_feeder.bird_feeder` from an options dict as the
        dialog gave it: the perch, the drain holes and the pilot holes keep their defaults,
        and the dialog's "gap" is the gap under the hopper walls."""
        o = dict(options or {})
        return {"w": float(o.get("w", bird_feeder.DEFAULT_W)),
                "d": float(o.get("d", bird_feeder.DEFAULT_D)),
                "h": float(o.get("h", bird_feeder.DEFAULT_H)),
                "t": float(o.get("t", bird_feeder.DEFAULT_T)),
                "roof_pitch": float(o.get("pitch", bird_feeder.DEFAULT_PITCH)),
                "roof_overhang": float(o.get("overhang", bird_feeder.DEFAULT_OVERHANG)),
                "hopper": bool(o.get("hopper", True)),
                "hopper_gap": float(o.get("gap", bird_feeder.DEFAULT_HOPPER_GAP)),
                "rim": float(o.get("rim", bird_feeder.DEFAULT_RIM))}

    def make_bird_feeder_sheet(self, options):
        """"On Worksheet": the flat parts on the cut layer and the pilot marks on the
        engrave layer, in the free place to the right of the drawing.

        One undo step, the same as the box: the parts go on in the same step and come
        back together when it is undone. Without the marks the engrave layer gets
        nothing.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        try:
            made = bird_feeder.bird_feeder(**self.bird_feeder_spec_from(options))
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the bird feeder", tr("The bird feeder failed: {error}"))
        b = sheet.bounds()
        dx = float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0)) if b is not None else 0.0
        dy = float(b[1]) if b is not None else 0.0
        off = np.array([dx, dy])
        cut = sheet.default_layer("cut") or default_layer_names("cut")[0]
        engrave = sheet.default_layer("engrave") or default_layer_names("engrave")[0]
        marks = bool(options.get("marks", True))
        drawing = Drawing()
        drawing.ensure_layer(cut, "#ff0000", "cut")
        if marks:
            drawing.ensure_layer(engrave, "#0000ff", "engrave")
        for part in made["cut"]:
            drawing.add_path(np.asarray(part["loop"], dtype=float) + off, closed=True,
                             layer=cut, filled=True, src=int(part["panel"]) + 1)
        if marks:
            for part in made["marks"]:
                drawing.add_path(np.asarray(part["loop"], dtype=float) + off, closed=True,
                                 layer=engrave, filled=True, src=int(part["panel"]) + 1)
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        W, D, H = made["size"]
        self.hint.setText(tr("{n} parts of the bird feeder on the worksheet ({w:g} × {d:g} × {h:g} mm)")
                          .format(n=len(made["panels"]), w=W, d=D, h=H))
        return added

    def make_bird_feeder_model(self, options):
        """"In the model": the assembled feeder, every panel as its own group, the way
        `make_box_model` places the panels of the box."""
        self.set_mode("3d")
        try:
            made = bird_feeder.bird_feeder(**self.bird_feeder_spec_from(options))
            panels = made["panels"]
            solids = boxgen.panels_to_manifolds(panels)
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the bird feeder", tr("The bird feeder failed: {error}"))
        W, D, H = made["size"]
        bx, by, _bz = self.settings.bed_size
        shift = (bx / 2.0 - W / 2.0, by / 2.0 - D / 2.0, 0.0)
        self.doc.checkpoint()
        groups = []
        for p, man in zip(panels, solids):
            g = ops.group_from_manifold(self.doc, man.translate(shift),
                                        self.settings.current_color,
                                        tr("Bird Feeder - {name}").format(name=p.name))
            groups.append(g)
        self.doc.set_selection([("g", g.id, g.id) for g in groups])
        self.doc.notify()
        self.view.zoom_extents()
        self.hint.setText(tr("{n} panels of the bird feeder placed in the model ({w:g} × {d:g} × {h:g} mm)")
                          .format(n=len(groups), w=W, d=D, h=H))
        return groups

    # ------------------------------------------------------------ bat box
    def bat_box_dialog(self):
        """Laser and Mill > Bat Box…: the flat parts of a crevice box for bats on the
        worksheet or the assembled box in the model."""
        dlg = BatBoxDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.batbox_w = float(options["w"])
        self.settings.batbox_h = float(options["h"])
        self.settings.batbox_gap = float(options["gap"])
        self.settings.batbox_t = float(options["t"])
        self.settings.batbox_landing = float(options["landing"])
        self.settings.batbox_vent = float(options["vent"])
        self.settings.batbox_pitch = float(options["pitch"])
        self.settings.batbox_marks = bool(options["marks"])
        self.settings.save()
        if options["mode"] == BatBoxDialog.MODEL:
            made = self.make_bat_box_model(options)
        else:
            made = self.make_bat_box_sheet(options)
        self.setFocus()
        return made

    def bat_box_spec_from(self, options):
        """The keyword arguments of `bat_box.bat_box` from an options dict as the dialog
        gave it, with the defaults of the core for anything missing."""
        o = dict(options or {})
        return {"w": float(o.get("w", bat_box.DEFAULT_W)),
                "h": float(o.get("h", bat_box.DEFAULT_H)),
                "gap": float(o.get("gap", bat_box.DEFAULT_GAP)),
                "t": float(o.get("t", bat_box.DEFAULT_T)),
                "landing": float(o.get("landing", bat_box.DEFAULT_LANDING)),
                "vent": float(o.get("vent", bat_box.DEFAULT_VENT)),
                "groove_pitch": float(o.get("pitch", bat_box.DEFAULT_PITCH))}

    def make_bat_box_sheet(self, options):
        """"On Worksheet": the flat parts on the cut layer and the grooves and the pilot
        marks on the engrave layer, in the free place to the right of the drawing.

        One undo step, the same as the box: the parts go on in the same step and come
        back together when it is undone. The grooves of the back are engraved whatever the
        checkbox says — without them the box has nothing for the bats to grip — and only
        the pilot marks follow it.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        try:
            made = bat_box.bat_box(**self.bat_box_spec_from(options))
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the bat box", tr("The bat box failed: {error}"))
        b = sheet.bounds()
        dx = float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0)) if b is not None else 0.0
        dy = float(b[1]) if b is not None else 0.0
        off = np.array([dx, dy])
        cut = sheet.default_layer("cut") or default_layer_names("cut")[0]
        engrave = sheet.default_layer("engrave") or default_layer_names("engrave")[0]
        marks = bool(options.get("marks", True))
        drawing = Drawing()
        drawing.ensure_layer(cut, "#ff0000", "cut")
        drawing.ensure_layer(engrave, "#0000ff", "engrave")
        for part in made["cut"]:
            drawing.add_path(np.asarray(part["loop"], dtype=float) + off, closed=True,
                             layer=cut, filled=True, src=int(part["panel"]) + 1)
        for groove in made["engrave"]:
            drawing.add_path(np.asarray(groove["loop"], dtype=float) + off, closed=True,
                             layer=engrave, filled=True, src=int(groove["panel"]) + 1)
        if marks:
            for part in made["marks"]:
                drawing.add_path(np.asarray(part["loop"], dtype=float) + off, closed=True,
                                 layer=engrave, filled=True, src=int(part["panel"]) + 1)
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        W, D, H = made["size"]
        self.hint.setText(tr("{n} parts of the bat box on the worksheet ({w:g} × {d:g} × {h:g} mm)")
                          .format(n=len(made["panels"]), w=W, d=D, h=H))
        return added

    def make_bat_box_model(self, options):
        """"In the model": the assembled box, every panel as its own group, the way
        `make_box_model` places the panels of the box."""
        self.set_mode("3d")
        try:
            made = bat_box.bat_box(**self.bat_box_spec_from(options))
            panels = made["panels"]
            solids = boxgen.panels_to_manifolds(panels)
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the bat box", tr("The bat box failed: {error}"))
        pts = np.vstack([np.asarray(p.placed(), dtype=float) for p in panels])
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        bx, by, _bz = self.settings.bed_size
        shift = (bx / 2.0 - 0.5 * (lo[0] + hi[0]), by / 2.0 - 0.5 * (lo[1] + hi[1]),
                 -float(lo[2]))
        self.doc.checkpoint()
        groups = []
        for p, man in zip(panels, solids):
            g = ops.group_from_manifold(self.doc, man.translate(shift),
                                        self.settings.current_color,
                                        tr("Bat Box - {name}").format(name=p.name))
            groups.append(g)
        self.doc.set_selection([("g", g.id, g.id) for g in groups])
        self.doc.notify()
        self.view.zoom_extents()
        self.hint.setText(tr("{n} panels of the bat box placed in the model "
                             "({w:g} × {d:g} × {h:g} mm)")
                          .format(n=len(groups), w=float(made["size"][0]),
                                  d=float(made["size"][1]), h=float(made["size"][2])))
        return groups

    # ------------------------------------------------------------ insect hotel
    def insect_hotel_dialog(self):
        """Laser and Mill > Insect Hotel…: the flat parts of a bug house on the worksheet
        or the assembled hotel in the model."""
        dlg = InsectHotelDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.insecthotel_w = float(options["w"])
        self.settings.insecthotel_h = float(options["h"])
        self.settings.insecthotel_d = float(options["d"])
        self.settings.insecthotel_t = float(options["t"])
        self.settings.insecthotel_pitch = float(options["pitch"])
        self.settings.insecthotel_overhang = float(options["overhang"])
        self.settings.insecthotel_rows = int(options["rows"])
        self.settings.insecthotel_cols = int(options["cols"])
        self.settings.insecthotel_bar_gap = float(options["bar_gap"])
        self.settings.insecthotel_bee_cells = int(options["bee_cells"])
        self.settings.insecthotel_marks = bool(options["marks"])
        self.settings.save()
        if options["mode"] == InsectHotelDialog.MODEL:
            made = self.make_insect_hotel_model(options)
        else:
            made = self.make_insect_hotel_sheet(options)
        self.setFocus()
        return made

    def insect_hotel_spec_from(self, options):
        """The keyword arguments of `insect_hotel.insect_hotel` from an options dict as the
        dialog gave it: the fit keeps its default, the dialog has no field for it."""
        o = dict(options or {})
        return {"w": float(o.get("w", insect_hotel.DEFAULT_W)),
                "h": float(o.get("h", insect_hotel.DEFAULT_H)),
                "d": float(o.get("d", insect_hotel.DEFAULT_D)),
                "t": float(o.get("t", insect_hotel.DEFAULT_T)),
                "roof_pitch": float(o.get("pitch", insect_hotel.DEFAULT_PITCH)),
                "overhang": float(o.get("overhang", insect_hotel.DEFAULT_OVERHANG)),
                "rows": int(o.get("rows", insect_hotel.DEFAULT_ROWS)),
                "cols": int(o.get("cols", insect_hotel.DEFAULT_COLS)),
                "bar_gap": float(o.get("bar_gap", insect_hotel.DEFAULT_BAR_GAP)),
                "bee_cells": int(o.get("bee_cells", insect_hotel.DEFAULT_BEE_CELLS))}

    def make_insect_hotel_sheet(self, options):
        """"On Worksheet": the flat parts on the cut layer and the pilot marks on the
        engrave layer, in the free place to the right of the drawing.

        One undo step, the same as the box: the parts go on in the same step and come
        back together when it is undone. Without the marks the engrave layer gets
        nothing.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        try:
            made = insect_hotel.insect_hotel(**self.insect_hotel_spec_from(options))
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the insect hotel",
                                     tr("The insect hotel failed: {error}"))
        b = sheet.bounds()
        dx = float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0)) if b is not None else 0.0
        dy = float(b[1]) if b is not None else 0.0
        off = np.array([dx, dy])
        cut = sheet.default_layer("cut") or default_layer_names("cut")[0]
        engrave = sheet.default_layer("engrave") or default_layer_names("engrave")[0]
        marks = bool(options.get("marks", True))
        drawing = Drawing()
        drawing.ensure_layer(cut, "#ff0000", "cut")
        if marks:
            drawing.ensure_layer(engrave, "#0000ff", "engrave")
        for part in made["cut"]:
            drawing.add_path(np.asarray(part["loop"], dtype=float) + off, closed=True,
                             layer=cut, filled=True, src=int(part["panel"]) + 1)
        if marks:
            for part in made["marks"]:
                drawing.add_path(np.asarray(part["loop"], dtype=float) + off, closed=True,
                                 layer=engrave, filled=True, src=int(part["panel"]) + 1)
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        W, D, H = made["size"]
        self.hint.setText(tr("{n} parts of the insect hotel on the worksheet "
                             "({w:g} × {d:g} × {h:g} mm)")
                          .format(n=len(made["panels"]), w=W, d=D, h=H))
        return added

    def make_insect_hotel_model(self, options):
        """"In the model": the assembled hotel, every panel as its own group, the way
        `make_box_model` places the panels of the box."""
        self.set_mode("3d")
        try:
            made = insect_hotel.insect_hotel(**self.insect_hotel_spec_from(options))
            panels = made["panels"]
            solids = boxgen.panels_to_manifolds(panels)
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the insect hotel",
                                     tr("The insect hotel failed: {error}"))
        W, D, H = made["size"]
        bx, by, _bz = self.settings.bed_size
        shift = (bx / 2.0 - W / 2.0, by / 2.0 - D / 2.0, 0.0)
        self.doc.checkpoint()
        groups = []
        for p, man in zip(panels, solids):
            g = ops.group_from_manifold(self.doc, man.translate(shift),
                                        self.settings.current_color,
                                        tr("Insect Hotel - {name}").format(name=p.name))
            groups.append(g)
        self.doc.set_selection([("g", g.id, g.id) for g in groups])
        self.doc.notify()
        self.view.zoom_extents()
        self.hint.setText(tr("{n} panels of the insect hotel placed in the model "
                             "({w:g} × {d:g} × {h:g} mm)")
                          .format(n=len(groups), w=W, d=D, h=H))
        return groups

    # ------------------------------------------------------------ cabinet from sheet material
    def cabinet_dialog(self):
        """Draw > Cabinet…: the carcass on the worksheet or as a 3D preview."""
        dlg = CabinetDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        if options["mode"] == CabinetDialog.MODEL:
            made = self.make_cabinet_model(options)
        else:
            made = self.make_cabinet_sheet(options)
        self.setFocus()
        return made

    def cabinet_spec_from(self, options):
        """The `cabinet.Spec` of an options dict as the dialog gave it."""
        return cabinet.Spec(**{key: value for key, value in (options or {}).items()
                               if key != "mode"})

    def make_cabinet_sheet(self, options):
        """"On Worksheet": the panels with their pockets, holes and marks, arranged on the sheet.

        One undo step, the same as the box: the drawing goes on in the same step and its
        place comes straight from the auto arrange. Without a sheet size they stay side
        by side."""
        self.set_mode("2d")
        sheet = self.doc.sheet
        try:
            spec = self.cabinet_spec_from(options)
            drawing = cabinet.cabinet_drawing(spec)
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the cabinet", tr("The cabinet failed: {error}"))
        note = ""
        used = 0
        if sheet.sheet_w and sheet.sheet_h:
            try:
                placements = nesting.nest(nesting.parts_of(drawing), float(sheet.sheet_w),
                                          float(sheet.sheet_h), float(sheet.sheet_margin),
                                          float(sheet.sheet_gap))
            except ValueError as e:
                note = f" ({e})"
            except Exception as e:
                return self._box_failure(e, "arranging", tr("The arranging failed: {error}"))
            else:
                drawing = self._nest_box_drawing(drawing, placements, sheet)
                used = max((si for (_p, si, *_r) in placements), default=0) + 1
        else:
            note = tr(" (no sheet size: choose View > Sheet… to arrange)")
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        if used:
            sheet.sheet_count = max(int(sheet.sheet_count or 1), used)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        n = len({int(p.src) for p in added})      # panels carry many paths; the src counts them
        W, D, H = float(spec.width), float(spec.depth), float(spec.height)
        if not used:
            message = tr("{n} panels of the cabinet on the worksheet ({w:g} × {d:g} × {h:g} mm)"
                         "{note}")
        elif used == 1:
            message = tr("{n} panels of the cabinet on the worksheet ({w:g} × {d:g} × {h:g} mm), "
                         "arranged on {used} sheet{note}")
        else:
            message = tr("{n} panels of the cabinet on the worksheet ({w:g} × {d:g} × {h:g} mm), "
                         "arranged on {used} sheets{note}")
        self.hint.setText(message.format(n=n, w=W, d=D, h=H, used=used, note=note))
        return added

    def make_cabinet_model(self, options):
        """"Preview in 3D": every panel as its own group, in its place in the carcass.

        A door is one group and so is a drawer - its front and its box - because those
        are pieces of furniture and not a list of panels; every other panel stands on
        its own."""
        self.set_mode("3d")
        try:
            spec = self.cabinet_spec_from(options)
            panels = cabinet.cabinet_panels(spec)
            solids = cabinet.cabinet_solids(spec)
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the cabinet", tr("The cabinet failed: {error}"))
        W, D, H = float(spec.width), float(spec.depth), float(spec.height)
        bx, by, _bz = self.settings.bed_size
        shift = (bx / 2.0 - W / 2.0, by / 2.0 - D / 2.0, 0.0)
        self.doc.checkpoint()
        groups = []
        for name, take in cabinet.model_parts(panels):
            man = mf.Manifold.batch_boolean([solids[i] for i in take], mf.OpType.Add)
            g = ops.group_from_manifold(self.doc, man.translate(shift),
                                        self.settings.current_color,
                                        tr("Cabinet - {name}").format(
                                            name=cabinet.panel_label(name)))
            groups.append(g)
        self.doc.set_selection([("g", g.id, g.id) for g in groups])
        self.doc.notify()
        self.view.zoom_extents()
        self.hint.setText(tr("{n} panels of the cabinet placed in the model "
                             "({w:g} × {d:g} × {h:g} mm)")
                          .format(n=len(groups), w=W, d=D, h=H))
        return groups

    # ------------------------------------------------------------ speaker cabinet
    def speaker_cabinet_dialog(self):
        """Draw > Speaker Cabinet…: the panels on the worksheet or as a 3D preview."""
        dlg = speaker_dialogs.SpeakerCabinetDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        if options.get("mode") == speaker_dialogs.SpeakerCabinetDialog.MODEL:
            made = self.make_speaker_model(options)
        else:
            made = self.make_speaker_sheet(options)
        self.setFocus()
        return made

    def _speaker_result(self, job, note, message):
        """What a speaker job ended with: None plus a clear text, or its result."""
        if job.was_cancelled:
            self.hint.setText(tr("The speaker cabinet was cancelled."))
            return None
        if job.error is not None:
            return self._box_failure(job.error, note, message)
        return job.result

    def make_speaker_sheet(self, options):
        """"On Worksheet": the panels with their holes, arranged on the sheet."""
        self.set_mode("2d")
        sheet = self.doc.sheet
        layer = sheet.default_layer("cut") or None
        label_layer = sheet.default_layer("engrave") or None

        def work(report):
            report(0.05, tr("Building the speaker cabinet…"))
            design = speaker_dialogs.design_from_options(options)
            mod, geom = _speaker_source(design, options.get("bp_alignment", "automatic"))
            # a bandpass leaves its chambers at 0 until its rules fill them in: build from that
            cab = mod.cabinet(geom if mod is speaker_bandpass_cab else design)
            report(0.45, tr("Drawing the panels…"))
            drawing = mod.cabinet_drawing(
                geom, layer=layer, label_layer=label_layer,
                labels=bool(options.get("labels", True)))
            if not drawing.paths:
                return None
            outer = tuple(float(v) for v in cab["outer"])
            panel_count = len(mod.design_panels(geom))
            placements, extra = None, ""
            if sheet.sheet_w and sheet.sheet_h:
                report(0.7, tr("Arranging the panels…"))
                try:
                    # the source number of the panel keeps every hole and label with its
                    # panel, also where a port mouth lies flush with the edge
                    parts = nesting.parts_by_source(drawing)
                    placements = nesting.nest(parts, float(sheet.sheet_w),
                                              float(sheet.sheet_h), float(sheet.sheet_margin),
                                              float(sheet.sheet_gap))
                except ValueError as e:
                    extra = f" ({e})"
            return outer, drawing, panel_count, placements, extra

        job = background.run(self, work, text=tr("Building the speaker cabinet…"), wait=True)
        result = self._speaker_result(job, "the speaker cabinet",
                                      tr("The speaker cabinet failed: {error}"))
        if result is None:
            if job.result is None and job.error is None and not job.was_cancelled:
                self.hint.setText(tr("There are no panels to put on the worksheet."))
            return None
        (outer, drawing, panel_count, placements, note), used = result, 0
        if placements:
            drawing = self._nest_box_drawing(drawing, placements, sheet)
            used = max((si for (_p, si, *_r) in placements), default=0) + 1
        elif not (sheet.sheet_w and sheet.sheet_h):
            note += tr(" (no sheet size: choose View > Sheet… to arrange)")
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        if used:
            sheet.sheet_count = max(int(sheet.sheet_count or 1), used)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        W, D, H = outer
        if not used:
            message = tr("{n} panels of the speaker cabinet on the worksheet "
                         "({w:g} × {d:g} × {h:g} mm){note}")
        elif used == 1:
            message = tr("{n} panels of the speaker cabinet on the worksheet "
                         "({w:g} × {d:g} × {h:g} mm), arranged on {used} sheet{note}")
        else:
            message = tr("{n} panels of the speaker cabinet on the worksheet "
                         "({w:g} × {d:g} × {h:g} mm), arranged on {used} sheets{note}")
        self.hint.setText(message.format(n=panel_count, w=W, d=D, h=H, used=used, note=note))
        return added

    def place_crossover_diagram(self, design):
        """"On Worksheet" of the crossover: the wiring diagram beside the panels on the sheet.

        The same road the panels of the cabinet already take: the drawing of
        `speaker_schematic.schematic` is moved beside what is on the worksheet and merged into it
        as one undo step, on the layer the sheet uses for engraving, so the diagram can be
        engraved on the inside of the lid next to the panels themselves.
        """
        self.set_mode("2d")
        drawing = speaker_schematic.schematic(
            design, layer=self.doc.sheet.default_layer("engrave") or None)
        self._place_beside_sheet(drawing)
        return self.add_drawing_to_sheet(
            drawing, (tr_noop("{n} path of the crossover diagram on the worksheet"),
                      tr_noop("{n} paths of the crossover diagram on the worksheet")))

    def make_speaker_model(self, options):
        """"Preview in 3D": the cabinet in the model, with the drivers and waveguide in place.

        The panels become the groups of the cabinet, the drivers and a mounted waveguide are
        dummies that stand where they will be screwed, and the printed pieces of a top join the
        model only when they fit the bed. A waveguide that does not fit still leaves the
        assembled cabinet behind; its size is added to the text that says what it would need.
        """
        self.set_mode("3d")
        bx, by, bz = self.settings.bed_size

        def work(report):
            report(0.05, tr("Building the speaker cabinet…"))
            design = speaker_dialogs.design_from_options(options)
            mod, geom = _speaker_source(design, options.get("bp_alignment", "automatic"))
            # a bandpass leaves its chambers at 0 until its rules fill them in: build from that
            cab = mod.cabinet(geom if mod is speaker_bandpass_cab else design)
            panels = mod.design_panels(geom)
            report(0.25, tr("Building the panels…"))
            manifolds = mod.cabinet_manifolds(geom)
            if len(manifolds) != len(panels):
                raise ValueError(tr("the panels do not match their volumes"))
            outer = tuple(float(v) for v in cab["outer"])
            shift = (bx / 2.0 - outer[0] / 2.0, by / 2.0 - outer[1] / 2.0, 0.0)
            moved = []
            for i, man in enumerate(manifolds, 1):
                report(0.25 + 0.25 * i / len(manifolds), tr("Building the panels…"))
                moved.append(man.translate(shift))
            names = [tr("Speaker cabinet - {name}").format(name=it["label"]) for it in panels]
            front = _speaker_front(panels, moved)
            drivers, mounted = [], []
            if mod is speaker_box:
                report(0.55, tr("Placing the drivers…"))
                trim = _speaker_trim(panels, moved, ("front", "iso"))
                drivers = _speaker_group_names(
                    _speaker_solids(speaker_box.driver_solids(geom, cab), shift, trim=trim))
            elif mod is speaker_bandpass_cab:
                # the drivers and the ducts of the two ports of a bandpass stand in the chambers
                # of its own cabinet, so nothing has to be trimmed off them
                report(0.55, tr("Placing the drivers…"))
                drivers = _speaker_group_names(
                    _speaker_solids(mod.driver_solids(geom), shift))
            elif mod in (speaker_top, speaker_hornload):
                # the midbass of a horn-loaded top stands on the throat plate inside the cabinet
                # instead of on the front, so that panel has to come off its dummy as well
                trim = (front if mod is speaker_top
                        else _speaker_trim(panels, moved, ("front", "plate")))
                report(0.55, tr("Placing the drivers…"))
                drivers = _speaker_group_names(
                    _speaker_solids(mod.driver_solids(geom, cab), shift, trim=trim))
                report(0.7, tr("Mounting the waveguide…"))
                mounted = _speaker_group_names(
                    _speaker_solids(mod.mounted_solids(geom, cab), shift, trim=trim))
            waveguide, note = [], ""
            if mod in (speaker_top, speaker_hornload):
                report(0.8, tr("Building the waveguide…"))
                try:
                    waveguide = _waveguide_model(mod, geom, options, outer, shift, (bx, by, bz))
                except ValueError as e:
                    note = str(e)
            report(0.95, tr("Checking the preview…"))
            ports = []
            if mod in (speaker_box, speaker_top) and (drivers or mounted or waveguide
                                                      or mod is speaker_top):
                try:
                    for i, man in enumerate(speaker_box.port_solids(cab["design"], cab), 1):
                        man = man.translate(shift)
                        if (man.status() == mf.Error.NoError and not man.is_empty()
                                and man.volume() > 0.0):
                            ports.append((f"port {i}", man))
                except Exception:
                    ports = []
            dynamic = ([name for name, _m in drivers] + [name for name, _m in mounted]
                       + [name for name, _m in waveguide])
            clashes = _speaker_clashes(list(zip(names, moved)) + drivers + mounted
                                       + waveguide + ports, dynamic)
            return outer, list(zip(names, moved)), drivers, mounted, waveguide, clashes, note

        job = background.run(self, work, text=tr("Building the speaker cabinet…"), wait=True)
        result = self._speaker_result(job, "the speaker cabinet",
                                      tr("The speaker cabinet failed: {error}"))
        if result is None:
            return None
        outer, placed, drivers, mounted, waveguide, clashes, note = result
        self.doc.checkpoint()
        groups = []

        def add(name, man, dummy=False):
            if dummy:
                # a dummy is only there to look at: a wide waveguide comes out of the loft
                # with far more triangles than that shows, and the document pays for every
                # one of them when it indexes the group
                light = man.simplify(SPEAKER_DUMMY_TOL)
                if (light.status() == mf.Error.NoError and not light.is_empty()
                        and light.num_tri() < man.num_tri()):
                    man = light
            groups.append(ops.group_from_manifold(
                self.doc, man, SPEAKER_CLASH_COLOR if name in clashes else
                self.settings.current_color, name))

        for name, man in placed:
            add(name, man)
        for name, man in drivers:
            add(name, man, dummy=True)
        for name, man in mounted:
            add(name, man, dummy=True)
        for name, man in waveguide:
            add(name, man)
        self.doc.set_selection([("g", g.id, g.id) for g in groups])
        self.doc.notify()
        self.view.zoom_extents()
        size = {"w": outer[0], "d": outer[1], "h": outer[2]}
        driver_count = trn("{p} dummy driver", "{p} dummy drivers",
                           len(drivers)).format(p=len(drivers))
        if mounted and waveguide:
            message = tr("{n} panels, {drivers} and the mounted waveguide placed in the "
                         "model ({w:g} × {d:g} × {h:g} mm), with {pieces}")
            piece_count = trn("{q} printed piece of the waveguide",
                              "{q} printed pieces of the waveguide",
                              len(waveguide)).format(q=len(waveguide))
            text = message.format(n=len(placed), drivers=driver_count,
                                  w=outer[0], d=outer[1], h=outer[2], pieces=piece_count)
        elif mounted:
            message = tr("{n} panels, {drivers} and the mounted waveguide placed in the "
                         "model ({w:g} × {d:g} × {h:g} mm)")
            text = message.format(n=len(placed), drivers=driver_count,
                                  w=outer[0], d=outer[1], h=outer[2])
        elif drivers:
            message = tr("{n} panels and {drivers} placed in the model "
                         "({w:g} × {d:g} × {h:g} mm)")
            text = message.format(n=len(placed), drivers=driver_count,
                                  w=outer[0], d=outer[1], h=outer[2])
        else:
            message = tr("{n} panels of the speaker cabinet placed in the model "
                         "({w:g} × {d:g} × {h:g} mm)")
            text = message.format(n=len(placed), w=outer[0], d=outer[1], h=outer[2])
        notes = []
        if note:
            notes.append(note)
        if clashes:
            notes.append(trn("{n} part of the preview clashes: {parts}",
                             "{n} parts of the preview clash: {parts}",
                             len(clashes)).format(n=len(clashes),
                                                  parts=", ".join(sorted(clashes))))
        if notes:
            text = ". ".join([text.rstrip(".")] + [n.rstrip(".") for n in notes])
        self.hint.setText(text)
        return groups

    # ------------------------------------------------------------ living hinge
    def _hinge_rectangle(self, paths=None, tol=0.01):
        """(x0, y0, x1, y1) when the selection is one rectangle lying straight, else None.

        A living hinge only fits in a rectangle of the drawing: four points on two
        vertical and two horizontal lines, within `tol` mm. A rotated rectangle is not
        one; the slits of a hinge run along the axes of the sheet.
        """
        sel = self.sheet_view.selected_paths() if paths is None else list(paths)
        if len(sel) != 1 or not sel[0].closed:
            return None
        pts = np.asarray(sel[0].pts, dtype=float)
        # Imported rectangles often end on their first point again; that is still four.
        if len(pts) == 5 and np.all(np.abs(pts[0] - pts[-1]) <= tol):
            pts = pts[:-1]
        if len(pts) != 4:
            return None
        x0, x1 = float(pts[:, 0].min()), float(pts[:, 0].max())
        y0, y1 = float(pts[:, 1].min()), float(pts[:, 1].max())
        if x1 - x0 <= tol or y1 - y0 <= tol:
            return None
        corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        for p in pts:
            if not any(abs(p[0] - cx) <= tol and abs(p[1] - cy) <= tol for cx, cy in corners):
                return None
        for cx, cy in corners:
            if not any(abs(p[0] - cx) <= tol and abs(p[1] - cy) <= tol for p in pts):
                return None
        return (x0, y0, x1, y1)

    def living_hinge_dialog(self):
        """View > Living Hinge…: the slits of a living hinge in the selected rectangle."""
        sel = self.sheet_view.selected_paths()
        rect = self._hinge_rectangle(sel)
        if rect is None:
            self.hint.setText(tr("Select one rectangle on the worksheet first."))
            self.setFocus()
            return None
        dlg = LivingHingeDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.hinge_slit = float(options["slit"])
        self.settings.hinge_gap = float(options["gap"])
        self.settings.hinge_pitch = float(options["pitch"])
        self.settings.hinge_margin = float(options["margin"])
        self.settings.hinge_vertical = bool(options["vertical"])
        self.settings.save()
        made = self.make_hinge_sheet(rect, options, src=int(sel[0].src))
        self.setFocus()
        return made

    def make_hinge_sheet(self, rect, options, src=None):
        """The slits on the cut layer of the worksheet: one undo step, all of them selected.

        Every slit gets the source number of the rectangle, so clicking the panel,
        moving it and arranging the sheet take the pattern along with the panel it is
        cut in.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        try:
            slits = boxgen.living_hinge(rect[0], rect[1], rect[2], rect[3],
                                        slit=options["slit"], gap=options["gap"],
                                        pitch=options["pitch"], margin=options["margin"],
                                        vertical=options["vertical"])
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the living hinge",
                                     tr("The living hinge failed: {error}"))
        if not slits:
            self.hint.setText(tr("There is no room left for slits in this rectangle."))
            return None
        layer = sheet.default_layer("cut") or default_layer_names("cut")[0]
        drawing = Drawing()
        for pts in slits:
            drawing.add_path(pts, closed=False, layer=layer, src=1)
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        if src:
            for p in added:
                p.src = int(src)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view._refresh_outside(announce=False)
        self.hint.setText(trn("{n} slit added: the panel bends there.",
                              "{n} slits added: the panel bends there.", len(added))
                          .format(n=len(added)))
        return added

    # ------------------------------------------------------------ vent pattern
    def vent_outline(self):
        """The contour the vent pattern fills: (points, source number) or None.

        One selected closed path, or loose lines that together close into exactly one
        contour (a drawing from a DXF, or a shape drawn line by line); the lines themselves
        stay as they are."""
        sel = self.sheet_view.selected_paths()
        if len(sel) == 1 and sel[0].closed:
            return np.asarray(sel[0].pts, dtype=float), int(sel[0].src or 0)
        if sel and not any(p.closed for p in sel):
            joined = joined_paths(sel)
            if len(joined) == 1 and joined[0].closed:
                return np.asarray(joined[0].pts, dtype=float), int(sel[0].src or 0)
        return None

    def _vent_selection_hint(self):
        self.hint.setText(tr("Select one closed contour on the worksheet first (a rectangle, "
                             "a circle or lines that close into one shape)."))

    def vent_pattern_dialog(self):
        """Laser and Mill > Vent Pattern…: the holes of a grille in the selected contour."""
        if self.vent_outline() is None:
            self._vent_selection_hint()
            self.setFocus()
            return None
        dlg = VentPatternDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.vent_shape = str(options["shape"])
        self.settings.vent_size = float(options["size"])
        self.settings.vent_web = float(options["web"])
        self.settings.vent_margin = float(options["margin"])
        self.settings.vent_seed = int(options.get("seed", 1))
        self.settings.vent_slot_length = float(options.get("slot_length", 0.0))
        self.settings.vent_angle = float(options.get("angle", 0.0))
        self.settings.save()
        made = self.apply_vent_pattern(options)
        self.setFocus()
        return made

    def apply_vent_pattern(self, options):
        """The holes on the cut layer of the worksheet: one undo step, all of them selected.

        Every hole gets the source number of the contour, so clicking the panel, moving it
        and arranging the sheet take the grille along with the panel it is cut in. The
        pattern is remembered for that contour (see `refit_vents`), so it is made again when
        the outline changes; a second pattern in the same contour replaces the first one,
        whose holes go with it.
        """
        found = self.vent_outline()
        if found is None:
            self._vent_selection_hint()
            return None
        outline_pts, outline_src = found
        self.set_mode("2d")
        sheet = self.doc.sheet
        try:
            holes = boxgen.vent_pattern(outline_pts, shape=options["shape"],
                                        size=options["size"], web=options["web"],
                                        margin=options["margin"],
                                        seed=int(options.get("seed", 1)),
                                        slot_length=float(options.get("slot_length", 0.0)),
                                        angle=float(options.get("angle", 0.0)))
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the vent pattern",
                                     tr("The vent pattern failed: {error}"))
        if not holes:
            self.hint.setText(tr("No hole fits inside this contour: make the holes, the web "
                                 "or the edge margin smaller."))
            return None
        layer = sheet.default_layer("cut") or default_layer_names("cut")[0]
        drawing = Drawing()
        for pts in holes:
            drawing.add_path(pts, closed=True, layer=layer, src=1)
        self.doc.checkpoint()
        old = self._vent_of(outline_src)
        if old is not None:
            self._drop_vent_holes(old)              # the grille it replaces goes first
        added = sheet.merge(drawing)
        if outline_src:
            for p in added:
                p.src = outline_src
            self._remember_vent(outline_src, outline_pts, holes, options)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view._refresh_outside(announce=False)
        self.hint.setText(trn("{n} hole added.", "{n} holes added.", len(added))
                          .format(n=len(added)))
        return added

    def _vent_of(self, src):
        """What the worksheet remembers of the vent pattern in `src`, or None."""
        return next((v for v in self.doc.vents if int(v.src) == int(src)), None)

    def _remember_vent(self, src, outline, holes, options) -> None:
        """The vent pattern of one contour, kept so it can be made again for a new outline."""
        vent = linking.Vent(src=int(src), shape=str(options["shape"]), size=float(options["size"]),
                            web=float(options["web"]), margin=float(options["margin"]),
                            seed=int(options.get("seed", 1)),
                            slot_length=float(options.get("slot_length", 0.0)),
                            angle=float(options.get("angle", 0.0)),
                            outline=linking.sorted_loops([outline]),
                            holes=linking.sorted_loops(holes))
        self.doc.vents = [v for v in self.doc.vents if int(v.src) != int(src)] + [vent]

    def refit_vents(self, checkpoint=True, announce=True) -> int:
        """The vent patterns made again for an outline that changed shape; returns how many.

        A grille keeps its holes where they were, so a panel that grows or shrinks leaves
        them cut off or sticking out. Here the pattern is made again for the outline as it
        is now, with all the options it was made with - the seed and the slot shape keep
        the grille as the user set it up: the holes of the
        pattern go and new ones come, while a hole you drew yourself stays. When the outline
        belongs to a linked plate, the plate is rebuilt from the worksheet too, so the model
        gets the new grille. A vent whose contour left the worksheet is dropped.
        """
        doc = self.doc
        if not doc.vents:
            return 0
        present = {int(p.src) for p in doc.sheet.paths}
        keep, refit = [], []
        for v in doc.vents:
            if int(v.src) not in present:
                continue                            # the contour is gone, so the grille is
            loops = self._link_sheet_loops(v.src)   # the largest loop is the outline
            if loops and linking.shape_changed(v.outline, [loops[0]]):
                refit.append((v, loops[0]))
            else:
                keep.append(v)
        if not refit and len(keep) == len(doc.vents):
            return 0
        if checkpoint:
            doc.checkpoint()
        doc.vents = keep + [v for v, _outer in refit]
        for v, outer in refit:
            self._refit_vent(v, outer)
        doc.notify()
        if self.mode == "2d":
            self.sheet_view._refresh_outside(announce=False)
        else:
            self.view.update()
        if refit and announce:
            self.hint.setText(trn("{n} vent pattern fitted to its new outline.",
                                  "{n} vent patterns fitted to their new outlines.", len(refit))
                              .format(n=len(refit)))
        return len(refit)

    def _refit_vent(self, vent, outer) -> None:
        """One vent pattern made again for `outer`, the outline as it lies on the worksheet."""
        try:
            holes = boxgen.vent_pattern(outer, shape=vent.shape, size=vent.size,
                                        web=vent.web, margin=vent.margin,
                                        seed=int(vent.seed), slot_length=float(vent.slot_length),
                                        angle=float(vent.angle))
        except Exception as e:                      # the generator must never crash
            errors.log_exception(note=f"the vent pattern: {e}")
            return
        gone = self._drop_vent_holes(vent)
        sheet = self.doc.sheet
        first = gone[0] if gone else None
        layer = (first.layer if first is not None
                 else sheet.default_layer("cut") or default_layer_names("cut")[0])
        for q in holes:
            sheet.add_path(q, closed=True, layer=layer,
                           filled=bool(first.filled) if first is not None else False,
                           rule=first.rule if first is not None else "nonzero", src=vent.src)
        vent.outline = linking.sorted_loops([outer])
        vent.holes = linking.sorted_loops(holes)
        self._refit_vent_plate(vent)

    def _drop_vent_holes(self, vent) -> list:
        """The paths of the holes a vent pattern made, off the worksheet; other holes stay.

        The holes are matched where they lie, one path per hole, and `linking.find_loop`
        says nothing about where a loop is or which way it runs, so a hole is recognised
        even after the panel was moved or mirrored on the sheet. A hole you drew yourself is
        no hole of the pattern and stays.
        """
        left = list(vent.holes)
        keep, gone = [], []
        for p in self.doc.sheet.paths:
            hit = -1
            if int(p.src) == int(vent.src) and p.closed and len(p.pts) >= 3:
                hit = linking.find_loop(p.pts, left)
            if hit < 0:
                keep.append(p)
            else:
                gone.append(p)
                del left[hit]
        self.doc.sheet.paths = keep
        return gone

    def _refit_vent_plate(self, vent) -> None:
        """The linked plate of a refitted contour rebuilt from the worksheet, holes included."""
        link = next((l for l in self.doc.links if int(l.src) == int(vent.src)
                     and l.kind == "plate"), None)
        if link is None:
            return
        ents = self._link_ents(link)
        man = ents.to_manifold() if ents is not None else None
        plate = linking.plate_of(man) if (man is not None and not man.is_empty()) else None
        if plate is not None:
            self._link_plate_from_sheet(link, self._link_sheet_loops(vent.src), plate)

    # ------------------------------------------------------------ fit test
    def fit_test_dialog(self):
        """View > Fit Test…: a comb of slots that shows which offset presses best."""
        dlg = FitTestDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.fit_test_first = float(options["first"])
        self.settings.fit_test_step = float(options["step"])
        self.settings.fit_test_count = int(options["count"])
        self.settings.save()
        made = self.make_fit_test_sheet(options)
        self.setFocus()
        return made

    def make_fit_test_sheet(self, options):
        """The comb on the cut layer: one undo step, next to what is already on the sheet.

        The test is a small part that lives beside the real parts, so it is not nested on
        the sheets like the panels of a box: it takes the free place to the right of the
        drawing, one gap further on.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        offs = tuple(float(options["first"]) + i * float(options["step"])
                     for i in range(int(options["count"])))
        try:
            drawing = boxgen.fit_test(float(options["t"]), offs,
                                      layer=sheet.default_layer("cut") or None,
                                      label_layer=sheet.default_layer("engrave") or None)
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the fit test", tr("The fit test failed: {error}"))
        b = sheet.bounds()
        if b is not None:
            dx = float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0))
            drawing = drawing.transformed(np.array([[1.0, 0.0, dx], [0.0, 1.0, float(b[1])],
                                                    [0.0, 0.0, 1.0]]))
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        self.hint.setText(tr("Cut it and use the slot that holds the sheet best: its offset "
                             "goes into the kerf or the finger width."))
        return added

    # ------------------------------------------------------------ material test
    def material_test_dialog(self):
        """Laser and Mill > Material Test…: a grid of squares, one per power and speed."""
        dlg = MaterialTestDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.material_test_kind = str(options["kind"])
        self.settings.material_test_power_from = float(options["power_from"])
        self.settings.material_test_power_to = float(options["power_to"])
        self.settings.material_test_speed_from = float(options["speed_from"])
        self.settings.material_test_speed_to = float(options["speed_to"])
        self.settings.material_test_cols = int(options["cols"])
        self.settings.material_test_rows = int(options["rows"])
        self.settings.material_test_cell = float(options["cell"])
        self.settings.material_test_gap = float(options["gap"])
        self.settings.material_test_passes = int(options["passes"])
        self.settings.save()
        made = self.make_material_test_sheet(options)
        self.setFocus()
        return made

    def make_material_test_sheet(self, options):
        """The grid beside what is already on the worksheet: one undo step, layers and paths.

        Like the fit test it is not nested on the sheets: it takes the free place to the
        right of the drawing, one gap further on, with its labels.

        A square whose layer is already on the worksheet - a test that ran before - reuses
        that layer and gets the power, the speed and the passes of this one, so a second run
        does not leave a second grid of layers behind.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        try:
            made = material_test.of(options)
            drawing = material_test.test_drawing(made)
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the material test",
                                     tr("The material test failed: {error}"))
        b = sheet.bounds()
        if b is not None:
            dx = float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0))
            drawing = drawing.transformed(np.array([[1.0, 0.0, dx], [0.0, 1.0, float(b[1])],
                                                    [0.0, 0.0, 1.0]]))
        had = set(sheet.layers)
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        for name, op, params in made["layers"]:
            lay = sheet.layers.get(name)
            if lay is not None and name in had:     # the layer was already there
                lay.op = op
                lay.params.update(params)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        self.hint.setText(tr("Burn it on a scrap, pick the best square, and set that power and "
                             "speed on your own layer."))
        return added

    # ------------------------------------------------------------ spur gear
    def spur_gear_dialog(self, solid=False):
        """View > Spur Gear…: the wheel on the worksheet; Print Tools: a printable wheel."""
        dlg = SpurGearDialog(self, solid=solid)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.gear_teeth = int(options["teeth"])
        self.settings.gear_module = float(options["module"])
        self.settings.gear_angle = float(options["angle"])
        self.settings.gear_bore = float(options["bore"])
        self.settings.gear_backlash = float(options["backlash"])
        if solid:
            self.settings.gear_thickness = float(options["thickness"])
        self.settings.save()
        made = (self.make_spur_gear_model(options) if solid
                else self.make_spur_gear_sheet(options))
        self.setFocus()
        return made

    def make_spur_gear_sheet(self, options):
        """The wheel on the cut layer: one undo step, next to what is already on the sheet.

        A gear is a part like any other, so it takes the free place to the right of the
        drawing, one gap further on, and moves and nests with its own source number.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        teeth, module = int(options["teeth"]), float(options["module"])
        try:
            loops = gears.spur_gear(teeth, module=module, pressure_angle=options["angle"],
                                    bore=options["bore"], backlash=options["backlash"])
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the spur gear", tr("The spur gear failed: {error}"))
        layer = sheet.default_layer("cut") or default_layer_names("cut")[0]
        low = np.vstack(loops).min(axis=0)          # the wheel starts in the corner (0, 0)
        drawing = Drawing()
        for loop in loops:
            drawing.add_path(np.asarray(loop) - low, closed=True, layer=layer, filled=True,
                             src=1)
        b = sheet.bounds()
        if b is not None:
            dx = float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0))
            drawing = drawing.transformed(np.array([[1.0, 0.0, dx], [0.0, 1.0, float(b[1])],
                                                    [0.0, 0.0, 1.0]]))
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        self.hint.setText(tr("Spur gear with {n} teeth added (pitch diameter {d} mm).")
                          .format(n=teeth, d=f"{gears.pitch_diameter(teeth, module):.2f}"))
        return added

    # ------------------------------------------------------------ jigsaw puzzle
    def jigsaw_dialog(self):
        """View > Jigsaw Puzzle…: the cut lines of a puzzle over a rectangle or a shape."""
        shapes = [p for p in self.sheet_view.selected_paths() if p.closed and len(p.pts) >= 3]
        dlg = JigsawDialog(self, shapes)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.jigsaw_over = str(options["over"])
        self.settings.jigsaw_width = float(options["width"])
        self.settings.jigsaw_height = float(options["height"])
        self.settings.jigsaw_rows = int(options["rows"])
        self.settings.jigsaw_cols = int(options["cols"])
        self.settings.jigsaw_knob = float(options["knob"])
        self.settings.jigsaw_jitter = float(options["jitter"])
        self.settings.jigsaw_seed = int(options["seed"])
        self.settings.save()
        made = self.make_jigsaw_sheet(options)
        self.setFocus()
        return made

    def make_jigsaw_sheet(self, options):
        """The cut lines of a puzzle on the cut layer: one undo step.

        Over a rectangle the puzzle takes the free place to the right of the drawing, one
        gap further on, like the fit test, and its border is cut along with the inner
        lines. Over a selected shape the shape stays where it is: its own outline is
        already on the worksheet and cutting it twice would burn the wood, so only the
        inner lines are added, cut off at that outline.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        over = str(options.get("over", "rect"))
        rows, cols = int(options["rows"]), int(options["cols"])
        knob = float(options["knob"])
        jitter, seed = float(options["jitter"]), int(options["seed"])
        layer = sheet.default_layer("cut") or default_layer_names("cut")[0]
        try:
            if over == "shape":
                loops = [p.pts for p in self.sheet_view.selected_paths()
                         if p.closed and len(p.pts) >= 3]
                if not loops:
                    raise ValueError(tr("Select the closed shapes for the puzzle first."))
                pts = np.vstack([np.asarray(q, dtype=float) for q in loops])
                made = jigsaw.clip(jigsaw.puzzle(float(pts[:, 0].max() - pts[:, 0].min()),
                                                 float(pts[:, 1].max() - pts[:, 1].min()),
                                                 rows, cols, seed, knob, jitter), loops)
                dx = dy = 0.0
            else:
                made = jigsaw.puzzle(float(options["width"]), float(options["height"]),
                                     rows, cols, seed, knob, jitter)
                b = sheet.bounds()
                dx = float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0)) if b is not None else 0.0
                dy = float(b[1]) if b is not None else 0.0
            drawing = Drawing()
            for line in made["edges"]:
                drawing.add_path(np.asarray(line, dtype=float) + np.array([dx, dy]),
                                 closed=False, layer=layer, src=1)
            if over != "shape" and made["border"] is not None:
                drawing.add_path(np.asarray(made["border"], dtype=float) + np.array([dx, dy]),
                                 closed=True, layer=layer, src=1)
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the jigsaw puzzle", tr("The jigsaw puzzle failed: {error}"))
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        pieces = rows * cols
        self.hint.setText(tr("{n} pieces: cut the inner lines and the border of the puzzle.")
                          .format(n=pieces) if over != "shape" else
                          tr("{n} pieces over the selected shape: cut the inner lines, its "
                             "outline is already there.").format(n=pieces))
        return added

    # ------------------------------------------------------------ wooden puzzle
    def puzzle_dialog(self):
        """Laser and Mill > Puzzle…: a tangram, the pentominoes or a name as wood pieces."""
        dlg = PuzzleDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.puzzle_kind = str(options["kind"])
        self.settings.puzzle_size = float(options["size"])
        self.settings.puzzle_unit = float(options["unit"])
        self.settings.puzzle_tray = str(options["tray"])
        self.settings.puzzle_name = str(options["name"])
        self.settings.puzzle_height = float(options["height"])
        self.settings.puzzle_family = str(options["family"])
        self.settings.puzzle_fit = float(options["fit"])
        self.settings.puzzle_tray_on = bool(options["tray_on"])
        self.settings.save()
        made = self.make_puzzle(options)
        self.setFocus()
        return made

    def make_puzzle(self, options):
        """A wooden puzzle on the cut layer: the pieces, the tray and the base, one undo step.

        The loops of `puzzles.puzzle_job` - the pieces first, then the tray and the base -
        take the free place to the right of the drawing, one gap further on, like the
        jigsaw puzzle, so a puzzle never lands on what is already on the worksheet.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        kind = str(options.get("kind", "tangram"))
        layer = sheet.default_layer("cut") or default_layer_names("cut")[0]
        try:
            family = str(options.get("family", ""))
            letters = None
            if family:
                letters = lambda text, height: fonts.text_loops(text, family, float(height))
            made = puzzles.puzzle_job(kind=kind, size=float(options["size"]),
                                      unit=float(options["unit"]), tray=str(options["tray"]),
                                      name=str(options.get("name", "")),
                                      height=float(options["height"]),
                                      fit=float(options["fit"]), letters=letters,
                                      tray_on=bool(options["tray_on"]))
            b = sheet.bounds()
            dx = float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0)) if b is not None else 0.0
            dy = float(b[1]) if b is not None else 0.0
            drawing = Drawing()
            for loop in made["cut"]:
                drawing.add_path(np.asarray(loop, dtype=float) + np.array([dx, dy]),
                                 closed=True, layer=layer, src=1)
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the puzzle", tr("The puzzle failed: {error}"))
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        if kind == "name":
            pieces = sum(1 for ch in str(options.get("name", "")) if ch.strip())
        else:
            pieces = 7 if kind == "tangram" else len(puzzles.PENTOMINO_NAMES)
        w, h = made["size"]
        self.hint.setText(tr("{n} pieces, {w} x {h} mm of puzzle added to the sheet.")
                          .format(n=pieces, w=f"{w:g}", h=f"{h:g}"))
        return added

    # ------------------------------------------------------------ folding box or card
    def fold_box_dialog(self):
        """Laser and Mill > Folding Box or Card…: the flat layout of a carton or of a card."""
        dlg = FoldBoxDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.foldbox_kind = str(options["kind"])
        self.settings.foldbox_length = float(options["length"])
        self.settings.foldbox_width = float(options["width"])
        self.settings.foldbox_height = float(options["height"])
        self.settings.foldbox_thick = float(options["thick"])
        self.settings.foldbox_glue = float(options["glue"])
        self.settings.foldbox_dust = bool(options["dust"])
        self.settings.foldbox_card_w = float(options["card_w"])
        self.settings.foldbox_card_h = float(options["card_h"])
        self.settings.foldbox_folds = str(options["folds"])
        self.settings.foldbox_orientation = str(options["orientation"])
        self.settings.foldbox_lines = str(options["lines"])
        self.settings.foldbox_dash = float(options["dash"])
        self.settings.foldbox_gap = float(options["gap"])
        self.settings.save()
        made = self.make_fold_box_sheet(options)
        self.setFocus()
        return made

    def fold_box_layout(self, options):
        """The cut and score lines of the settings as they are: a carton or a card, scored or
        perforated."""
        if str(options.get("kind", "box")) == "card":
            made = fold_box.card(float(options["card_w"]), float(options["card_h"]),
                                 folds=str(options.get("folds", "half")),
                                 orientation=str(options.get("orientation", "landscape")))
        else:
            made = fold_box.tuck_end(float(options["length"]), float(options["width"]),
                                     float(options["height"]), t=float(options["thick"]),
                                     glue=float(options["glue"]),
                                     dust=bool(options.get("dust", True)))
        if str(options.get("lines", "score")) == "perf":
            made["score"] = fold_box.perforate(made["score"], cut=float(options["dash"]),
                                               gap=float(options["gap"]))
        return made

    def score_layer(self, sheet):
        """The layer the fold lines burn on: "Score", made when it is not there yet.

        An engrave at a low power and at twice the speed of the cut layer, so the laser
        takes a line in the board and it bends there instead of cutting through.
        """
        name = tr("Score")
        layer = sheet.layers.get(name)
        if layer is None:
            layer = sheet.ensure_layer(name, "#0000ff", "engrave")
        layer.op = "engrave"
        params = {"power": SCORE_POWER}
        speed = layer_param(sheet.layers.get(sheet.default_layer("cut") or ""), "speed")
        if speed:
            params["speed"] = round(2.0 * float(speed), 3)
        layer.params.update(params)
        return name

    def make_fold_box_sheet(self, options):
        """The flat layout on the worksheet: one undo step, in the free place next to the
        drawing.

        The outline and the slits go on the cut layer; the folds go on the "Score" layer
        that burns them lightly and - as a perforation, for thick card - as dashes on the
        cut layer instead.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        try:
            made = self.fold_box_layout(options)
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the folding box or card",
                                     tr("The folding box or card failed: {error}"))
        b = sheet.bounds()
        dx = float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0)) if b is not None else 0.0
        dy = float(b[1]) if b is not None else 0.0
        shift = np.array([dx, dy], dtype=float)
        cut = sheet.default_layer("cut") or default_layer_names("cut")[0]
        perf = str(options.get("lines", "score")) == "perf"
        self.doc.checkpoint()
        folds = cut if perf else self.score_layer(sheet)
        drawing = Drawing()
        drawing.ensure_layer(cut, "#ff0000", "cut")
        if not perf:
            drawing.ensure_layer(folds, "#0000ff", "engrave")
        for k, loop in enumerate(made["cut"]):
            drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=(k == 0), layer=cut,
                             src=1)
        for loop in made["score"]:
            drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=False, layer=folds,
                             src=1)
        added = sheet.merge(drawing)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        w, h = made["size"]
        self.hint.setText(tr("{w} x {h} mm flat").format(w=f"{w:g}", h=f"{h:g}"))
        return added

    # ------------------------------------------------------------ polygon box
    def polygon_box_dialog(self):
        """Laser and Mill > Polygon Box…: a box of five to twelve sides from one sheet."""
        dlg = PolygonBoxDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.polybox_sides = int(options["sides"])
        self.settings.polybox_diameter = float(options["diameter"])
        self.settings.polybox_height = float(options["height"])
        self.settings.polybox_thick = float(options["thick"])
        self.settings.polybox_lid = bool(options["lid"])
        self.settings.save()
        made = self.make_polygon_box_sheet(options)
        self.setFocus()
        return made

    def make_polygon_box_sheet(self, options):
        """The flat parts of the box on the cut layer: one undo step, in the free place
        next to the drawing.

        The strip, the bottom plate with its slots, the lid and its lip are all cut from
        the same sheet; the slits of the hinges are cuts too and go on the cut layer as
        well, so the wall bends at every corner.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        try:
            made = polygon_box.polygon_box(int(options["sides"]), float(options["diameter"]),
                                           float(options["height"]), float(options["thick"]),
                                           lid=bool(options.get("lid", True)))
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the polygon box",
                                     tr("The polygon box failed: {error}"))
        b = sheet.bounds()
        dx = float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0)) if b is not None else 0.0
        dy = float(b[1]) if b is not None else 0.0
        shift = np.array([dx, dy], dtype=float)
        cut = sheet.default_layer("cut") or default_layer_names("cut")[0]
        drawing = Drawing()
        drawing.ensure_layer(cut, "#ff0000", "cut")
        for loop in made["cut"]:
            drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=True, layer=cut,
                             src=1)
        for slit in made["slits"]:
            drawing.add_path(np.asarray(slit, dtype=float) + shift, closed=False, layer=cut,
                             src=1)
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        self.hint.setText(tr("{n} sides, strip {l} mm long")
                          .format(n=int(options["sides"]), l=f"{made['strip_length']:g}"))
        return added

    # ------------------------------------------------------------ topographic map
    def topo_map_dialog(self):
        """Laser and Mill > Topographic Map…: height data as a stack of relief layers."""
        dlg = TopoMapDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.topo_file = str(options["path"])
        self.settings.topo_layers = int(options["layers"])
        self.settings.topo_width = float(options["width"])
        self.settings.topo_smooth = float(options["smooth"])
        self.settings.topo_min_area = float(options["min_area"])
        self.settings.topo_hole = float(options["hole"])
        self.settings.topo_numbers = bool(options["numbers"])
        self.settings.save()
        made = self.make_topo_map_sheet(options)
        self.setFocus()
        return made

    def make_topo_map_sheet(self, options):
        """The relief layers side by side on the worksheet: one undo step.

        Every layer of the stack is a region of the height map with the holes within it
        and the registration holes that fit in it, on the cut layer, and the number of the
        layer on the engrave layer; the layers stand side by side, layer 1 left, in the
        free place to the right of the drawing, like the jigsaw puzzle.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        heights = options.get("heights")
        if heights is None:
            self.hint.setText(tr("Choose the height data first: a greyscale picture or an "
                                 "ESRI ASCII grid."))
            return None
        try:
            made = topo_map.topo_map(heights, n_layers=int(options["layers"]),
                                     width_mm=float(options["width"]),
                                     smooth=float(options["smooth"]),
                                     min_area=float(options["min_area"]),
                                     hole_d=float(options["hole"]),
                                     numbers=bool(options["numbers"]),
                                     gap=TopoMapDialog.GAP)
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the topographic map",
                                     tr("The topographic map failed: {error}"))
        b = sheet.bounds()
        dx = float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0)) if b is not None else 0.0
        dy = float(b[1]) if b is not None else 0.0
        cut = sheet.default_layer("cut") or default_layer_names("cut")[0]
        engrave = sheet.default_layer("engrave") or sheet.free_layer_name()
        drawing = Drawing()
        drawing.ensure_layer(cut, "#ff0000", "cut")
        drawing.ensure_layer(engrave, "#0000ff", "engrave")
        shift = np.array([dx, dy], dtype=float)
        for layer in made["layers"]:
            for loop in layer["cut"]:
                drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=True, layer=cut,
                                 filled=True, src=1)
            for loop in layer["engrave"]:
                drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=True,
                                 layer=engrave, filled=True, src=1)
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        n = len(made["layers"])
        w, h = made["size"]
        self.hint.setText(trn("{n} layer of {w} x {h} mm", "{n} layers of {w} x {h} mm", n)
                          .format(n=n, w=f"{w:g}", h=f"{h:g}"))
        return added

    # ------------------------------------------------------------ stacked slice sculptures
    def slice_stack_dialog(self):
        """Laser and Mill > Slice Model into Layers…: the 3D model as flat layers."""
        dlg = SliceStackDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.slicestack_selected = bool(options["selected"])
        self.settings.slicestack_sheet = float(options["sheet"])
        self.settings.slicestack_scale = float(options["scale"])
        self.settings.slicestack_row = int(options["per_row"])
        self.settings.slicestack_numbers = bool(options["numbers"])
        self.settings.slicestack_hole = float(options["hole"])
        self.settings.save()
        made = self.make_slice_stack_sheet(options)
        self.setFocus()
        return made

    def make_slice_stack_sheet(self, options):
        """The layers of the stack in the free place on the worksheet: one undo step.

        The outline of every layer, with the alignment holes that fit in it, goes on the cut
        layer and its number on the engrave layer; the layers stand in rows, the bottom one
        first, in the free place to the right of the drawing, like the topographic map. The
        model is read from the document, so this works while the 2D worksheet is shown.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        manifolds = [p.manifold for p in ops.parts(self.doc, only_selected=bool(
            options.get("selected"))) if p.manifold is not None]
        if not manifolds:
            self.hint.setText(tr("There is no 3D model to slice."))
            return None
        try:
            made = slice_stack.stack(manifolds, sheet=float(options["sheet"]),
                                     scale=float(options["scale"]),
                                     numbers=bool(options["numbers"]),
                                     hole_d=float(options["hole"]),
                                     gap=SliceStackDialog.GAP,
                                     per_row=int(options["per_row"]))
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the stack of layers",
                                     tr("The stack of layers failed: {error}"))
        b = sheet.bounds()
        dx = float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0)) if b is not None else 0.0
        dy = float(b[1]) if b is not None else 0.0
        cut = sheet.default_layer("cut") or default_layer_names("cut")[0]
        engrave = sheet.default_layer("engrave") or sheet.free_layer_name()
        drawing = Drawing()
        drawing.ensure_layer(cut, "#ff0000", "cut")
        drawing.ensure_layer(engrave, "#0000ff", "engrave")
        shift = np.array([dx, dy], dtype=float)
        for layer in made["layers"]:
            for loop in layer["cut"]:
                drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=True, layer=cut,
                                 filled=True, src=1)
            for loop in layer["engrave"]:
                drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=True,
                                 layer=engrave, filled=True, src=1)
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        n = made["count"]
        w, d = made["size"]
        self.hint.setText(trn("{n} layer of {t} mm, {h} mm high, {w} x {d} mm",
                              "{n} layers of {t} mm, {h} mm high, {w} x {d} mm", n)
                          .format(n=n, t=f"{float(options['sheet']):g}",
                                  h=f"{made['height']:g}", w=f"{w:g}", d=f"{d:g}"))
        return added

    # ------------------------------------------------------------ stacked-ring bowls
    def ring_bowl_dialog(self):
        """Laser and Mill > Ring Bowl…: a bowl profile as a stack of rings of one sheet."""
        dlg = RingBowlDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.ringbowl_shape = str(options["shape"])
        self.settings.ringbowl_diameter = float(options["diameter"])
        self.settings.ringbowl_height = float(options["height"])
        self.settings.ringbowl_t = float(options["t"])
        self.settings.ringbowl_wall = float(options["wall"])
        self.settings.ringbowl_sand = float(options["sand"])
        self.settings.ringbowl_base = int(options["base"])
        self.settings.ringbowl_faceted = bool(options["faceted"])
        self.settings.ringbowl_sides = int(options["sides"])
        self.settings.ringbowl_nest = bool(options["nest"])
        self.settings.ringbowl_gap = float(options["gap"])
        self.settings.ringbowl_label = bool(options["label"])
        self.settings.ringbowl_family = str(options["family"])
        self.settings.save()
        made = self.make_ring_bowl_sheet(options)
        self.setFocus()
        return made

    def _ring_bowl_letters(self, options):
        """The `letters` callable of the ring bowl: the numbers in the font of the dialog."""
        family = str((options or {}).get("family") or "") or None

        def letters(text, height):
            return fonts.text_loops(str(text or ""), family, float(height), False)

        return letters

    def make_ring_bowl_sheet(self, options):
        """The rings of the bowl in the free place on the worksheet: one undo step.

        Every ring goes on the cut layer with its number and its registration tick on the
        engrave layer, the rings nested inside the cut-outs of the larger ones where they
        fit, in the free place to the right of the drawing, like the stack of layers.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        try:
            made = ring_bowl.ring_bowl(shape=str(options.get("shape", "bowl")),
                                       diameter=float(options.get("diameter", 180.0)),
                                       height=float(options.get("height", 80.0)),
                                       t=float(options.get("t", 6.0)),
                                       wall=float(options.get("wall", 8.0)),
                                       sand=float(options.get("sand", 1.0)),
                                       base=int(options.get("base", 1)),
                                       sides=int(options.get("sides", 0)),
                                       nest=bool(options.get("nest", True)),
                                       gap=float(options.get("gap", 3.0)),
                                       label=bool(options.get("label", True)),
                                       letters=self._ring_bowl_letters(options))
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the ring bowl",
                                     tr("The ring bowl failed: {error}"))
        b = sheet.bounds()
        dx = float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0)) if b is not None else 0.0
        dy = float(b[1]) if b is not None else 0.0
        cut = sheet.default_layer("cut") or default_layer_names("cut")[0]
        engrave = sheet.default_layer("engrave") or sheet.free_layer_name()
        drawing = Drawing()
        drawing.ensure_layer(cut, "#ff0000", "cut")
        drawing.ensure_layer(engrave, "#0000ff", "engrave")
        shift = np.array([dx, dy], dtype=float)
        for loop in made["cut"]:
            drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=True, layer=cut,
                             filled=True, src=1)
        for loop in made["engrave"]:
            drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=True,
                             layer=engrave, filled=True, src=1)
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        n = len(made["rings"])
        self.hint.setText(trn("{n} ring, {s} % material saved",
                              "{n} rings, {s} % material saved", n)
                          .format(n=n, s=f"{100.0 * made['saved']:g}"))
        return added

    # ------------------------------------------------------------ interlocking slices
    def sliceform_manifolds(self, only_selected=False):
        """The solids to slice: every part of the model with a manifold, selected or all."""
        out = []
        for part in ops.parts(self.doc, only_selected=bool(only_selected)):
            if part.manifold is not None:
                out.append(part.manifold)
        return out

    def sliceform_dialog(self):
        """Laser and Mill > Interlocking Slices…: the 3D model as two sets of slices
        that slot into each other."""
        dlg = SliceformDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.sliceform_selected = bool(options["selected"])
        self.settings.sliceform_nx = int(options["nx"])
        self.settings.sliceform_ny = int(options["ny"])
        self.settings.sliceform_t = float(options["t"])
        self.settings.sliceform_clearance = float(options["clearance"])
        self.settings.sliceform_numbers = bool(options["numbers"])
        self.settings.save()
        made = self.make_sliceform_sheet(options)
        self.setFocus()
        return made

    def make_sliceform_sheet(self, options):
        """The two sets of slices on the worksheet: one undo step.

        Every slice of both sets is a region on the cut layer and its number on the
        engrave layer; the slices stand in rows in the free place to the right of the
        drawing, the X-slices first, like the topographic map.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        manifolds = self.sliceform_manifolds(options.get("selected", False))
        if not manifolds:
            self.hint.setText(tr("There is no 3D model to slice."))
            return None
        try:
            made = sliceform.sliceform(manifolds, nx=int(options["nx"]),
                                       ny=int(options["ny"]), t=float(options["t"]),
                                       clearance=float(options["clearance"]),
                                       numbers=bool(options["numbers"]),
                                       gap=SliceformDialog.GAP)
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the interlocking slices",
                                     tr("The interlocking slices failed: {error}"))
        b = sheet.bounds()
        dx = float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0)) if b is not None else 0.0
        dy = float(b[1]) if b is not None else 0.0
        cut = sheet.default_layer("cut") or default_layer_names("cut")[0]
        engrave = sheet.default_layer("engrave") or sheet.free_layer_name()
        drawing = Drawing()
        drawing.ensure_layer(cut, "#ff0000", "cut")
        drawing.ensure_layer(engrave, "#0000ff", "engrave")
        shift = np.array([dx, dy], dtype=float)
        for group in made["x"] + made["y"]:
            for loop in group["cut"]:
                drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=True, layer=cut,
                                 filled=True, src=1)
            for loop in group["engrave"]:
                drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=True,
                                 layer=engrave, filled=True, src=1)
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        w, h = made["size"]
        self.hint.setText(tr("{n} slices, {w} x {h} mm on the sheet")
                          .format(n=made["count"], w=f"{w:g}", h=f"{h:g}"))
        return added

    # ------------------------------------------------------------ drawer dividers
    def drawer_dividers_dialog(self):
        """Laser and Mill > Drawer Dividers…: an egg-crate insert for a drawer or a box."""
        dlg = DrawerDividersDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.eggcrate_w = float(options["w"])
        self.settings.eggcrate_d = float(options["d"])
        self.settings.eggcrate_h = float(options["h"])
        self.settings.eggcrate_cols = int(options["cols"])
        self.settings.eggcrate_rows = int(options["rows"])
        self.settings.eggcrate_col_sizes = str(options["col_sizes"])
        self.settings.eggcrate_row_sizes = str(options["row_sizes"])
        self.settings.eggcrate_t = float(options["t"])
        self.settings.eggcrate_fit = float(options["fit"])
        self.settings.eggcrate_clearance = float(options["clearance"])
        self.settings.eggcrate_frame = bool(options["frame"])
        self.settings.eggcrate_notch = bool(options["notch"])
        self.settings.eggcrate_names = bool(options["names"])
        self.settings.save()
        made = self.make_drawer_dividers(options)
        self.setFocus()
        return made

    def make_drawer_dividers(self, options):
        """The strips of the insert on the worksheet: one undo step.

        Every strip is a contour on the cut layer, laid out in rows in the free place to
        the right of the drawing, and with the names ticked the name of every strip is
        engraved beside it on the engrave layer.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        try:
            made = egg_crate.dividers(float(options["w"]), float(options["d"]),
                                      float(options["h"]), cols=int(options["cols"]),
                                      rows=int(options["rows"]), t=float(options["t"]),
                                      fit=float(options["fit"]),
                                      clearance=float(options["clearance"]),
                                      col_sizes=egg_crate.parse_sizes(options["col_sizes"]),
                                      row_sizes=egg_crate.parse_sizes(options["row_sizes"]),
                                      frame=bool(options["frame"]),
                                      finger_notch=bool(options["notch"]))
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the drawer dividers",
                                     tr("The drawer dividers failed: {error}"))
        b = sheet.bounds()
        dx = float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0)) if b is not None else 0.0
        dy = float(b[1]) if b is not None else 0.0
        cut = sheet.default_layer("cut") or default_layer_names("cut")[0]
        engrave = sheet.default_layer("engrave") or sheet.free_layer_name()
        drawing = Drawing()
        drawing.ensure_layer(cut, "#ff0000", "cut")
        shift = np.array([dx, dy], dtype=float)
        for k, loop in enumerate(made["cut"]):
            drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=True, layer=cut,
                             filled=True, src=k + 1)
        names = _strip_names(made) if options.get("names") else []
        if names:
            drawing.ensure_layer(engrave, "#0000ff", "engrave")
        for k, loops in enumerate(names):
            for loop in loops:
                drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=True,
                                 layer=engrave, filled=True, src=k + 1)
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        w, h = made["size"]
        self.hint.setText(tr("{n} strips, {w} x {h} mm on the sheet")
                          .format(n=len(made["strips"]), w=f"{w:g}", h=f"{h:g}"))
        return added

    # ------------------------------------------------------------ wine rack
    def wine_rack_dialog(self):
        """Laser and Mill > Wine Rack…: a rack for bottles that lie down."""
        dlg = WineRackDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.winerack_cols = int(options["cols"])
        self.settings.winerack_rows = int(options["rows"])
        self.settings.winerack_body_d = float(options["body_d"])
        self.settings.winerack_neck_d = float(options["neck_d"])
        self.settings.winerack_body_len = float(options["body_len"])
        self.settings.winerack_t = float(options["t"])
        self.settings.winerack_fit = float(options["fit"])
        self.settings.winerack_top = bool(options["top"])
        self.settings.winerack_wall = bool(options["wall"])
        self.settings.save()
        if options["mode"] == WineRackDialog.MODEL:
            made = self.make_wine_rack_model(options)
        else:
            made = self.make_wine_rack_sheet(options)
        self.setFocus()
        return made

    def wine_rack_spec_from(self, options):
        """The keyword arguments of `wine_rack.wine_rack` from an options dict as the dialog
        gave it, with the defaults of the core for anything missing."""
        o = dict(options or {})
        return {"cols": int(o.get("cols", 4)), "rows": int(o.get("rows", 3)),
                "body_d": float(o.get("body_d", 80.0)), "neck_d": float(o.get("neck_d", 32.0)),
                "body_len": float(o.get("body_len", 210.0)), "t": float(o.get("t", 6.0)),
                "fit": float(o.get("fit", 0.1)), "top": bool(o.get("top", False)),
                "wall": bool(o.get("wall", False))}

    def make_wine_rack_sheet(self, options):
        """The parts of the rack on the worksheet: one undo step.

        Every part is a contour on the cut layer with its holes, laid out in rows in the
        free place to the right of the drawing, the same as the drawer dividers.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        try:
            made = wine_rack.wine_rack(**self.wine_rack_spec_from(options))
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the wine rack",
                                     tr("The wine rack failed: {error}"))
        b = sheet.bounds()
        dx = float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0)) if b is not None else 0.0
        dy = float(b[1]) if b is not None else 0.0
        cut = sheet.default_layer("cut") or default_layer_names("cut")[0]
        drawing = Drawing()
        drawing.ensure_layer(cut, "#ff0000", "cut")
        shift = np.array([dx, dy], dtype=float)
        for k, part in enumerate(made["parts"]):
            for loop in [part["loop"]] + list(part["holes"]):
                drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=True,
                                 layer=cut, filled=True, src=k + 1)
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        w, d, h = made["size"]
        self.hint.setText(tr("{n} bottles, {w} x {d} x {h} mm on the worksheet")
                          .format(n=made["bottles"], w=f"{w:g}", d=f"{d:g}", h=f"{h:g}"))
        return added

    def make_wine_rack_model(self, options):
        """The assembled rack in the model: every part as its own group, in its place in
        the rack - the way the box command places the panels of the box."""
        self.set_mode("3d")
        try:
            made = wine_rack.wine_rack(**self.wine_rack_spec_from(options))
            panels = made["panels"]
            solids = boxgen.panels_to_manifolds(panels)
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the wine rack",
                                     tr("The wine rack failed: {error}"))
        w, d, h = made["size"]
        bx, by, _bz = self.settings.bed_size
        shift = (bx / 2.0 - w / 2.0, by / 2.0 - d / 2.0, 0.0)
        self.doc.checkpoint()
        groups = []
        for p, man in zip(panels, solids):
            g = ops.group_from_manifold(self.doc, man.translate(shift),
                                        self.settings.current_color,
                                        tr("Wine rack - {name}").format(name=p.name))
            groups.append(g)
        self.doc.set_selection([("g", g.id, g.id) for g in groups])
        self.doc.notify()
        self.view.zoom_extents()
        self.hint.setText(tr("{n} bottles, {w} x {d} x {h} mm placed in the model")
                          .format(n=made["bottles"], w=f"{w:g}", d=f"{d:g}", h=f"{h:g}"))
        return groups

    # ------------------------------------------------------------ spice rack
    def spice_rack_dialog(self):
        """Laser and Mill > Spice Rack…: a rack for spice jars that stand up."""
        dlg = SpiceRackDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.spicerack_cols = int(options["cols"])
        self.settings.spicerack_rows = int(options["rows"])
        self.settings.spicerack_jar_d = float(options["jar_d"])
        self.settings.spicerack_jar_h = float(options["jar_h"])
        self.settings.spicerack_t = float(options["t"])
        self.settings.spicerack_rail = float(options["rail"])
        self.settings.spicerack_style = str(options["style"])
        self.settings.spicerack_wall = bool(options["wall"])
        self.settings.save()
        if options["mode"] == SpiceRackDialog.MODEL:
            made = self.make_spice_rack_model(options)
        else:
            made = self.make_spice_rack_sheet(options)
        self.setFocus()
        return made

    def spice_rack_spec_from(self, options):
        """The keyword arguments of `spice_rack.spice_rack` from an options dict as the dialog
        gave it, with the defaults of the core for anything missing."""
        o = dict(options or {})
        return {"cols": int(o.get("cols", 5)), "rows": int(o.get("rows", 3)),
                "jar_d": float(o.get("jar_d", 50.0)), "jar_h": float(o.get("jar_h", 100.0)),
                "t": float(o.get("t", 6.0)), "rail": float(o.get("rail", 25.0)),
                "style": str(o.get("style", "straight")), "wall": bool(o.get("wall", False))}

    def make_spice_rack_sheet(self, options):
        """The parts of the rack on the worksheet: one undo step.

        Every part is a contour on the cut layer with its holes, laid out in rows in the
        free place to the right of the drawing, the same as the wine rack.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        try:
            made = spice_rack.spice_rack(**self.spice_rack_spec_from(options))
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the spice rack",
                                     tr("The spice rack failed: {error}"))
        b = sheet.bounds()
        dx = float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0)) if b is not None else 0.0
        dy = float(b[1]) if b is not None else 0.0
        cut = sheet.default_layer("cut") or default_layer_names("cut")[0]
        drawing = Drawing()
        drawing.ensure_layer(cut, "#ff0000", "cut")
        shift = np.array([dx, dy], dtype=float)
        for k, part in enumerate(made["parts"]):
            for loop in [part["loop"]] + list(part["holes"]):
                drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=True,
                                 layer=cut, filled=True, src=k + 1)
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        w, _d, h = made["size"]
        self.hint.setText(tr("{n} jars, {w} × {h} mm on the worksheet")
                          .format(n=made["jars"], w=f"{w:g}", h=f"{h:g}"))
        return added

    def make_spice_rack_model(self, options):
        """The assembled rack in the model: every part as its own group, in its place in
        the rack - the way the wine rack command places the panels."""
        self.set_mode("3d")
        try:
            made = spice_rack.spice_rack(**self.spice_rack_spec_from(options))
            panels = made["panels"]
            solids = boxgen.panels_to_manifolds(panels)
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the spice rack",
                                     tr("The spice rack failed: {error}"))
        w, _d, h = made["size"]
        bx, by, _bz = self.settings.bed_size
        shift = (bx / 2.0 - w / 2.0, by / 2.0 - _d / 2.0, 0.0)
        self.doc.checkpoint()
        groups = []
        for p, man in zip(panels, solids):
            g = ops.group_from_manifold(self.doc, man.translate(shift),
                                        self.settings.current_color,
                                        tr("Spice rack - {name}").format(name=p.name))
            groups.append(g)
        self.doc.set_selection([("g", g.id, g.id) for g in groups])
        self.doc.notify()
        self.view.zoom_extents()
        self.hint.setText(tr("{n} jars, {w} × {h} mm placed in the model")
                          .format(n=made["jars"], w=f"{w:g}", h=f"{h:g}"))
        return groups

    # ------------------------------------------------------------ dollhouse furniture
    def doll_furniture_dialog(self):
        """Laser and Mill > Dollhouse Furniture…: a table, a chair, a bed or a cupboard."""
        dlg = DollFurnitureDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.dollfurniture_kind = str(options["kind"])
        self.settings.dollfurniture_scale = int(options["scale"])
        self.settings.dollfurniture_t = float(options["t"])
        self.settings.dollfurniture_fit = float(options["fit"])
        self.settings.save()
        if options["mode"] == DollFurnitureDialog.MODEL:
            made = self.make_doll_furniture_model(options)
        else:
            made = self.make_doll_furniture_sheet(options)
        self.setFocus()
        return made

    def doll_furniture_spec_from(self, options):
        """The keyword arguments of `doll_furniture.doll_furniture` from an options dict as
        the dialog gave it, with the defaults of the core for anything missing."""
        o = dict(options or {})
        return {"kind": str(o.get("kind", "table")), "scale": int(o.get("scale", 12)),
                "t": float(o.get("t", 2.0)), "fit": float(o.get("fit", 0.1))}

    def make_doll_furniture_sheet(self, options):
        """The parts of the piece on the worksheet: one undo step.

        Every part is a contour on the cut layer with its holes, laid out in rows in the
        free place to the right of the drawing, the same as the spice rack.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        try:
            made = doll_furniture.doll_furniture(**self.doll_furniture_spec_from(options))
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the dollhouse furniture",
                                     tr("The dollhouse furniture failed: {error}"))
        b = sheet.bounds()
        dx = float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0)) if b is not None else 0.0
        dy = float(b[1]) if b is not None else 0.0
        cut = sheet.default_layer("cut") or default_layer_names("cut")[0]
        drawing = Drawing()
        drawing.ensure_layer(cut, "#ff0000", "cut")
        shift = np.array([dx, dy], dtype=float)
        for k, part in enumerate(made["parts"]):
            for loop in [part["loop"]] + list(part["holes"]):
                drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=True,
                                 layer=cut, filled=True, src=k + 1)
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        w, d, h = made["size"]
        self.hint.setText(tr("{n} parts, {w} × {d} × {h} mm on the worksheet")
                          .format(n=len(made["panels"]), w=f"{w:g}", d=f"{d:g}", h=f"{h:g}"))
        return added

    def make_doll_furniture_model(self, options):
        """The assembled piece in the model: every part as its own group, in its place in
        the piece - the way the spice rack command places the panels."""
        self.set_mode("3d")
        try:
            made = doll_furniture.doll_furniture(**self.doll_furniture_spec_from(options))
            panels = made["panels"]
            solids = boxgen.panels_to_manifolds(panels)
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the dollhouse furniture",
                                     tr("The dollhouse furniture failed: {error}"))
        w, d, h = made["size"]
        bx, by, _bz = self.settings.bed_size
        shift = (bx / 2.0 - w / 2.0, by / 2.0 - d / 2.0, 0.0)
        self.doc.checkpoint()
        groups = []
        for p, man in zip(panels, solids):
            g = ops.group_from_manifold(self.doc, man.translate(shift),
                                        self.settings.current_color,
                                        tr("Dollhouse furniture - {name}").format(name=p.name))
            groups.append(g)
        self.doc.set_selection([("g", g.id, g.id) for g in groups])
        self.doc.notify()
        self.view.zoom_extents()
        self.hint.setText(tr("{n} parts, {w} × {d} × {h} mm placed in the model")
                          .format(n=len(made["panels"]), w=f"{w:g}", d=f"{d:g}", h=f"{h:g}"))
        return groups

    # ------------------------------------------------------------ dice tower
    def dice_tower_dialog(self):
        """Laser and Mill > Dice Tower…: a tower that tumbles dice down to a tray."""
        dlg = DiceTowerDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.dicetower_w = float(options["w"])
        self.settings.dicetower_d = float(options["d"])
        self.settings.dicetower_h = float(options["h"])
        self.settings.dicetower_t = float(options["t"])
        self.settings.dicetower_baffles = int(options["baffles"])
        self.settings.dicetower_angle = float(options["angle"])
        self.settings.dicetower_exit_h = float(options["exit_h"])
        self.settings.dicetower_tray = bool(options["tray"])
        self.settings.dicetower_tray_d = float(options["d_tray"])
        self.settings.dicetower_rim = float(options["rim"])
        self.settings.save()
        if options["mode"] == DiceTowerDialog.MODEL:
            made = self.make_dice_tower_model(options)
        else:
            made = self.make_dice_tower_sheet(options)
        self.setFocus()
        return made

    def dice_tower_spec_from(self, options):
        """The keyword arguments of `dice_tower.dice_tower` from an options dict as the
        dialog gave it, with the defaults of the core for anything missing."""
        o = dict(options or {})
        return {"w": float(o.get("w", 70.0)), "d": float(o.get("d", 70.0)),
                "h": float(o.get("h", 220.0)), "t": float(o.get("t", 3.0)),
                "baffles": int(o.get("baffles", 3)), "angle": float(o.get("angle", 30.0)),
                "exit_h": float(o.get("exit_h", 40.0)), "tray": bool(o.get("tray", True)),
                "d_tray": float(o.get("d_tray", 90.0)), "rim": float(o.get("rim", 15.0))}

    def make_dice_tower_sheet(self, options):
        """The parts of the tower on the worksheet: one undo step.

        Every part is a contour on the cut layer with its holes, laid out in rows in the
        free place to the right of the drawing, the same as the spice rack.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        try:
            made = dice_tower.dice_tower(**self.dice_tower_spec_from(options))
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the dice tower",
                                     tr("The dice tower failed: {error}"))
        b = sheet.bounds()
        dx = float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0)) if b is not None else 0.0
        dy = float(b[1]) if b is not None else 0.0
        cut = sheet.default_layer("cut") or default_layer_names("cut")[0]
        drawing = Drawing()
        drawing.ensure_layer(cut, "#ff0000", "cut")
        shift = np.array([dx, dy], dtype=float)
        for k, part in enumerate(made["parts"]):
            for loop in [part["loop"]] + list(part["holes"]):
                drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=True,
                                 layer=cut, filled=True, src=k + 1)
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        w, d, h = made["size"]
        self.hint.setText(tr("{w} × {d} × {h} mm on the worksheet")
                          .format(w=f"{w:g}", d=f"{d:g}", h=f"{h:g}"))
        return added

    def make_dice_tower_model(self, options):
        """The assembled tower in the model: every part as its own group, in its place
        in the tower - the way the spice rack command places the panels."""
        self.set_mode("3d")
        try:
            made = dice_tower.dice_tower(**self.dice_tower_spec_from(options))
            panels = made["panels"]
            solids = boxgen.panels_to_manifolds(panels)
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the dice tower",
                                     tr("The dice tower failed: {error}"))
        w, d, h = made["size"]
        bx, by, _bz = self.settings.bed_size
        shift = (bx / 2.0 - w / 2.0, by / 2.0 - d / 2.0, 0.0)
        self.doc.checkpoint()
        groups = []
        for p, man in zip(panels, solids):
            g = ops.group_from_manifold(self.doc, man.translate(shift),
                                        self.settings.current_color,
                                        tr("Dice tower - {name}").format(name=p.name))
            groups.append(g)
        self.doc.set_selection([("g", g.id, g.id) for g in groups])
        self.doc.notify()
        self.view.zoom_extents()
        self.hint.setText(tr("{w} × {d} × {h} mm placed in the model")
                          .format(w=f"{w:g}", d=f"{d:g}", h=f"{h:g}"))
        return groups

    # ------------------------------------------------------------ automaton
    def automaton_dialog(self):
        """Laser and Mill > Automaton…: a crank-driven automaton box for the laser."""
        dlg = AutomatonDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.automaton_w = float(options["width"])
        self.settings.automaton_d = float(options["depth"])
        self.settings.automaton_h = float(options["height"])
        self.settings.automaton_t = float(options["t"])
        self.settings.automaton_shaft = float(options["shaft"])
        self.settings.automaton_cams = int(options["cams"])
        self.settings.automaton_kinds = ",".join(str(k) for k in options["kinds"])
        self.settings.automaton_cam = float(options["cam"])
        self.settings.automaton_lift = float(options["lift"])
        self.settings.save()
        if options["mode"] == AutomatonDialog.MODEL:
            made = self.make_automaton_model(options)
        else:
            made = self.make_automaton_sheet(options)
        self.setFocus()
        return made

    def automaton_spec_from(self, options):
        """The keyword arguments of `automaton.automaton` from an options dict as the dialog
        gave it, with the defaults of the core for anything missing."""
        o = dict(options or {})
        kinds = o.get("kinds") or None
        return {"width": float(o.get("width", automaton.WIDTH_DEFAULT)),
                "depth": float(o.get("depth", automaton.DEPTH_DEFAULT)),
                "height": float(o.get("height", automaton.HEIGHT_DEFAULT)),
                "t": float(o.get("t", automaton.T_DEFAULT)),
                "shaft": float(o.get("shaft", automaton.SHAFT_DEFAULT)),
                "cams": int(o.get("cams", automaton.CAMS_DEFAULT)),
                "kinds": [str(k) for k in kinds] if kinds else None,
                "cam": float(o.get("cam", automaton.CAM_DEFAULT)),
                "lift": float(o.get("lift", automaton.LIFT_DEFAULT))}

    def make_automaton_sheet(self, options):
        """The parts of the automaton on the worksheet: one undo step.

        Every part is a contour on the cut layer with its holes, laid out in rows in the
        free place to the right of the drawing, the same as the spice rack.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        try:
            made = automaton.automaton(**self.automaton_spec_from(options))
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the automaton",
                                     tr("The automaton failed: {error}"))
        b = sheet.bounds()
        dx = float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0)) if b is not None else 0.0
        dy = float(b[1]) if b is not None else 0.0
        cut = sheet.default_layer("cut") or default_layer_names("cut")[0]
        drawing = Drawing()
        drawing.ensure_layer(cut, "#ff0000", "cut")
        shift = np.array([dx, dy], dtype=float)
        for k, part in enumerate(made["parts"]):
            for loop in [part["loop"]] + list(part["holes"]):
                drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=True,
                                 layer=cut, filled=True, src=k + 1)
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        w, d, h = made["size"]
        dowels = made["dowels"]
        self.hint.setText(tr("{n} parts, {w} × {d} × {h} mm, {a} and {b} on the worksheet")
                          .format(n=len(made["parts"]), w=f"{w:g}", d=f"{d:g}", h=f"{h:g}",
                                  a=f"{dowels[0]['use']} {dowels[0]['length']:g} mm",
                                  b=f"{dowels[1]['use']} {dowels[1]['length']:g} mm"))
        return added

    def make_automaton_model(self, options):
        """The assembled automaton in the model: every part as its own group, in its place
        in the automaton - the way the spice rack command places the panels."""
        self.set_mode("3d")
        try:
            made = automaton.automaton(**self.automaton_spec_from(options))
            panels = made["panels"]
            solids = boxgen.panels_to_manifolds(panels)
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the automaton",
                                     tr("The automaton failed: {error}"))
        w, d, h = made["size"]
        bx, by, _bz = self.settings.bed_size
        shift = (bx / 2.0 - w / 2.0, by / 2.0 - d / 2.0, 0.0)
        self.doc.checkpoint()
        groups = []
        for p, man in zip(panels, solids):
            g = ops.group_from_manifold(self.doc, man.translate(shift),
                                        self.settings.current_color,
                                        tr("Automaton - {name}").format(name=p.name))
            groups.append(g)
        self.doc.set_selection([("g", g.id, g.id) for g in groups])
        self.doc.notify()
        self.view.zoom_extents()
        dowels = made["dowels"]
        self.hint.setText(tr("{n} parts, {w} × {d} × {h} mm, {a} and {b} placed in the model")
                          .format(n=len(made["parts"]), w=f"{w:g}", d=f"{d:g}", h=f"{h:g}",
                                  a=f"{dowels[0]['use']} {dowels[0]['length']:g} mm",
                                  b=f"{dowels[1]['use']} {dowels[1]['length']:g} mm"))
        return groups

    # ------------------------------------------------------------ truss bridge
    def truss_bridge_dialog(self):
        """Laser and Mill > Truss Bridge…: a bridge of flat plywood parts."""
        dlg = TrussBridgeDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.trussbridge_kind = str(options["kind"])
        self.settings.trussbridge_span = float(options["span"])
        self.settings.trussbridge_height = float(options["height"])
        self.settings.trussbridge_bays = int(options["bays"])
        self.settings.trussbridge_member = float(options["member"])
        self.settings.trussbridge_width = float(options["width"])
        self.settings.trussbridge_t = float(options["t"])
        self.settings.save()
        if options["mode"] == TrussBridgeDialog.MODEL:
            made = self.make_truss_bridge_model(options)
        else:
            made = self.make_truss_bridge_sheet(options)
        self.setFocus()
        return made

    def truss_bridge_spec_from(self, options):
        """The keyword arguments of `truss_bridge.truss_bridge` from an options dict as the
        dialog gave it, with the defaults of the core for anything missing."""
        o = dict(options or {})
        return {"kind": str(o.get("kind", "warren")), "span": float(o.get("span", 300.0)),
                "height": float(o.get("height", 60.0)), "bays": int(o.get("bays", 6)),
                "member": float(o.get("member", 6.0)), "width": float(o.get("width", 80.0)),
                "t": float(o.get("t", 3.0))}

    def make_truss_bridge_sheet(self, options):
        """The parts of the bridge on the worksheet: one undo step.

        Every part is a contour on the cut layer with its holes, laid out in rows in the
        free place to the right of the drawing, the same as the spice rack.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        try:
            made = truss_bridge.truss_bridge(**self.truss_bridge_spec_from(options))
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the truss bridge",
                                     tr("The truss bridge failed: {error}"))
        b = sheet.bounds()
        dx = float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0)) if b is not None else 0.0
        dy = float(b[1]) if b is not None else 0.0
        cut = sheet.default_layer("cut") or default_layer_names("cut")[0]
        drawing = Drawing()
        drawing.ensure_layer(cut, "#ff0000", "cut")
        shift = np.array([dx, dy], dtype=float)
        for k, part in enumerate(made["parts"]):
            for loop in [part["loop"]] + list(part["holes"]):
                drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=True,
                                 layer=cut, filled=True, src=k + 1)
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        w, d, h = made["size"]
        self.hint.setText(tr("{n} parts of the truss bridge on the worksheet "
                             "({w:g} × {d:g} × {h:g} mm)")
                          .format(n=len(made["parts"]), w=w, d=d, h=h))
        return added

    def make_truss_bridge_model(self, options):
        """The assembled bridge in the model: every part as its own group, in its place in
        the bridge - the way the spice rack command places the panels."""
        self.set_mode("3d")
        try:
            made = truss_bridge.truss_bridge(**self.truss_bridge_spec_from(options))
            panels = made["panels"]
            solids = boxgen.panels_to_manifolds(panels)
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the truss bridge",
                                     tr("The truss bridge failed: {error}"))
        arr = np.vstack([np.asarray(p.placed(), dtype=float) for p in panels])
        lo = arr.min(axis=0)
        w, d, h = made["size"]
        bx, by, _bz = self.settings.bed_size
        shift = np.array([bx / 2.0 - w / 2.0 - float(lo[0]),
                          by / 2.0 - d / 2.0 - float(lo[1]),
                          -float(lo[2])])
        self.doc.checkpoint()
        groups = []
        for p, man in zip(panels, solids):
            g = ops.group_from_manifold(self.doc, man.translate(shift),
                                        self.settings.current_color,
                                        tr("Truss bridge - {name}").format(name=p.name))
            groups.append(g)
        self.doc.set_selection([("g", g.id, g.id) for g in groups])
        self.doc.notify()
        self.view.zoom_extents()
        self.hint.setText(tr("{n} panels of the truss bridge placed in the model "
                             "({w:g} × {d:g} × {h:g} mm)")
                          .format(n=len(groups), w=w, d=d, h=h))
        return groups

    # ------------------------------------------------------------ xylophone
    def xylophone_dialog(self):
        """Laser and Mill > Xylophone…: a xylophone of flat wooden bars."""
        dlg = XylophoneDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.xylophone_low = str(options["low"])
        self.settings.xylophone_count = int(options["count"])
        self.settings.xylophone_scale = str(options["scale"])
        self.settings.xylophone_material = str(options["material"])
        self.settings.xylophone_speed = float(options["speed"])
        self.settings.xylophone_t = float(options["t"])
        self.settings.xylophone_width = float(options["width"])
        self.settings.save()
        if options["mode"] == XylophoneDialog.MODEL:
            made = self.make_xylophone_model(options)
        else:
            made = self.make_xylophone_sheet(options)
        self.setFocus()
        return made

    def xylophone_spec_from(self, options):
        """The keyword arguments of `xylophone.xylophone` from an options dict as the
        dialog gave it, with the defaults of the core for anything missing."""
        o = dict(options or {})
        speed = float(o.get("speed", 0.0))
        return {"low": str(o.get("low", "C5")), "count": int(o.get("count", 8)),
                "scale": str(o.get("scale", "major")),
                "material": str(o.get("material", "birch plywood")),
                "speed": speed if speed > 0.0 else None,
                "t": float(o.get("t", 6.0)), "width": float(o.get("width", 30.0))}

    def make_xylophone_sheet(self, options):
        """The parts of the xylophone on the worksheet: one undo step.

        Every part is a contour on the cut layer with its holes, laid out in rows in the
        free place to the right of the drawing, the same as the spice rack; the note name
        of every bar is engraved in blue on the engrave layer, like the numerals of a
        clock face.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        try:
            made = xylophone.xylophone(**self.xylophone_spec_from(options))
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the xylophone", tr("The xylophone failed: {error}"))
        b = sheet.bounds()
        dx = float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0)) if b is not None else 0.0
        dy = float(b[1]) if b is not None else 0.0
        cut = sheet.default_layer("cut") or default_layer_names("cut")[0]
        engrave = sheet.default_layer("engrave") or default_layer_names("engrave")[0]
        drawing = Drawing()
        drawing.ensure_layer(cut, "#ff0000", "cut")
        drawing.ensure_layer(engrave, "#0000ff", "engrave")
        shift = np.array([dx, dy], dtype=float)
        for k, part in enumerate(made["parts"]):
            for loop in [part["loop"]] + list(part["holes"]):
                drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=True,
                                 layer=cut, filled=True, src=k + 1)
            for loop in part["engrave"]:
                drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=True,
                                 layer=engrave, filled=True, src=1)
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        w, d, h = made["size"]
        self.hint.setText(tr("{n} parts of the xylophone on the worksheet "
                             "({w:g} × {d:g} × {h:g} mm)")
                          .format(n=len(made["parts"]), w=w, d=d, h=h))
        return added

    def make_xylophone_model(self, options):
        """The assembled xylophone in the model: every part as its own group, in its place
        in the instrument - the way the truss bridge command places the panels."""
        self.set_mode("3d")
        try:
            made = xylophone.xylophone(**self.xylophone_spec_from(options))
            panels = made["panels"]
            solids = boxgen.panels_to_manifolds(panels)
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the xylophone", tr("The xylophone failed: {error}"))
        arr = np.vstack([np.asarray(p.placed(), dtype=float) for p in panels])
        lo = arr.min(axis=0)
        w, d, h = made["size"]
        bx, by, _bz = self.settings.bed_size
        shift = np.array([bx / 2.0 - w / 2.0 - float(lo[0]),
                          by / 2.0 - d / 2.0 - float(lo[1]),
                          -float(lo[2])])
        self.doc.checkpoint()
        groups = []
        for p, man in zip(panels, solids):
            g = ops.group_from_manifold(self.doc, man.translate(shift),
                                        self.settings.current_color,
                                        tr("Xylophone - {name}").format(name=p.name))
            groups.append(g)
        self.doc.set_selection([("g", g.id, g.id) for g in groups])
        self.doc.notify()
        self.view.zoom_extents()
        self.hint.setText(tr("{n} panels of the xylophone placed in the model "
                             "({w:g} × {d:g} × {h:g} mm)")
                          .format(n=len(groups), w=w, d=d, h=h))
        return groups

    # ------------------------------------------------------------ names from a list
    def name_list_dialog(self):
        """Laser and Mill > Names from a List…: one tag per name, in a grid over the sheet."""
        shapes = [p for p in self.sheet_view.selected_paths() if p.closed and len(p.pts) >= 3]
        dlg = NameListDialog(self, shapes)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.name_list_names = str(options["names"])[:20000]
        self.settings.name_list_kind = str(options["kind"])
        self.settings.name_list_w = float(options["w"])
        self.settings.name_list_h = float(options["h"])
        self.settings.name_list_radius = float(options["radius"])
        self.settings.name_list_margin = float(options["margin"])
        self.settings.name_list_hole = float(options["hole_d"])
        self.settings.name_list_family = str(options["family"])
        self.settings.name_list_bold = bool(options["bold"])
        self.settings.save()
        made = self.make_name_list(options)
        self.setFocus()
        return made

    def make_name_list(self, options):
        """The name tags on the worksheet: one undo step.

        The outlines and the holes of the tags go on the cut layer and the names on the
        engrave layer. The grid is laid out over the sheet in use when the worksheet knows
        one, the next sheet one sheet width plus the sheet spacing further on, like the
        auto arrange; the whole block takes the free place to the right of the drawing,
        like the jigsaw puzzle.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        area = (float(sheet.sheet_w), float(sheet.sheet_h)) \
            if sheet.sheet_w and sheet.sheet_h else None
        try:
            made = name_list.name_tags(str(options.get("names") or ""),
                                       kind=str(options.get("kind") or "rounded"),
                                       w=float(options.get("w", 60.0)),
                                       h=float(options.get("h", 20.0)),
                                       radius=float(options.get("radius", 3.0)),
                                       margin=float(options.get("margin", 3.0)),
                                       hole_d=float(options.get("hole_d", 0.0)),
                                       family=options.get("family") or None,
                                       bold=bool(options.get("bold", False)),
                                       custom=options.get("custom"),
                                       area=area)
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the name tags", tr("The name tags failed: {error}"))
        if not made["names"]:
            self.hint.setText(tr("The list of names is empty."))
            return None
        b = sheet.bounds()
        dx = float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0)) if b is not None else 0.0
        dy = float(b[1]) if b is not None else 0.0
        cut = sheet.default_layer("cut") or default_layer_names("cut")[0]
        engrave = sheet.default_layer("engrave") or sheet.free_layer_name()
        drawing = Drawing()
        drawing.ensure_layer(cut, "#ff0000", "cut")
        drawing.ensure_layer(engrave, "#0000ff", "engrave")
        shift = np.array([dx, dy], dtype=float)
        for loop in made["outlines"]:
            drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=True, layer=cut,
                             filled=True, src=1)
        for loop in made["holes"]:
            drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=True, layer=cut,
                             filled=True, src=1)
        for loop in made["text"]:
            drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=True, layer=engrave,
                             filled=True, src=1)
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        n, sheets = len(made["names"]), int(made["sheets"])
        self.hint.setText(trn("{n} name tags on the worksheet, laid out over {s} sheet.",
                              "{n} name tags on the worksheet, laid out over {s} sheets.",
                              sheets)
                          .format(n=n, s=sheets))
        return added

    # ------------------------------------------------------------ layered sign
    def layered_sign_dialog(self):
        """Laser and Mill > Layered Sign…: a sign of 2 to 5 stacked plates."""
        shapes = [p for p in self.sheet_view.selected_paths() if p.closed and len(p.pts) >= 3]
        dlg = LayeredSignDialog(self, shapes)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.lsign_text = str(options["text"])[:200]
        self.settings.lsign_family = str(options["family"])
        self.settings.lsign_bold = bool(options["bold"])
        self.settings.lsign_h = float(options["h"])
        self.settings.lsign_count = int(options["count"])
        self.settings.lsign_step = float(options["step"])
        self.settings.lsign_backing = str(options["backing"])
        self.settings.lsign_margin = float(options["margin"])
        self.settings.lsign_radius = float(options["radius"])
        self.settings.lsign_pins = bool(options["pins"])
        self.settings.lsign_pin_d = float(options["pin_d"])
        self.settings.save()
        made = self.make_layered_sign(options)
        self.setFocus()
        return made

    def make_layered_sign(self, options):
        """The layered sign on the worksheet: one undo step.

        Every plate - the letters, the halos, the backing and their alignment holes -
        goes on the cut layer, laid out side by side in the free place to the right of
        the drawing, the way the name tags are; the drawing itself stays as it is.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        try:
            made = layered_sign.sign_job(sign_loops(options or {}),
                                         count=int(options.get("count", 3)),
                                         step=float(options.get("step", 4.0)),
                                         backing=str(options.get("backing", "rounded")),
                                         margin=float(options.get("margin", 8.0)),
                                         radius=float(options.get("radius", 6.0)),
                                         pins=bool(options.get("pins", True)),
                                         pin_d=float(options.get("pin_d", 3.0)),
                                         gap=layered_sign.GAP)
        except ValueError as e:                 # no artwork or a dial out of range: say so
            self.hint.setText(str(e))
            return None
        b = sheet.bounds()
        dx = float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0)) if b is not None else 0.0
        dy = float(b[1]) if b is not None else 0.0
        cut = sheet.default_layer("cut") or default_layer_names("cut")[0]
        drawing = Drawing()
        drawing.ensure_layer(cut, "#ff0000", "cut")
        shift = np.array([dx, dy], dtype=float)
        for plate in made["plates"]:
            for loop in list(plate["loops"]) + list(plate["pins"]):
                drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=True, layer=cut,
                                 filled=True, src=1)
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        w, h = made["size"]
        self.hint.setText(tr("{n} plates, {w} x {h} mm on the worksheet")
                          .format(n=len(made["plates"]), w=f"{round(w, 1):g}",
                                  h=f"{round(h, 1):g}"))
        return added

    # ------------------------------------------------------------ picture frame
    def picture_frame_dialog(self):
        """Laser and Mill > Picture Frame…: a layered picture frame for the laser."""
        dlg = PictureFrameDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.pframe_photo = str(options["photo"])
        self.settings.pframe_w = float(options["w"])
        self.settings.pframe_h = float(options["h"])
        self.settings.pframe_landscape = bool(options["landscape"])
        self.settings.pframe_border = float(options["border"])
        self.settings.pframe_window = str(options["window"])
        self.settings.pframe_radius = float(options["radius"])
        self.settings.pframe_mat = float(options["mat"])
        self.settings.pframe_t = float(options["t"])
        self.settings.pframe_spacers = int(options["spacers"])
        self.settings.pframe_hanger = bool(options["hanger"])
        self.settings.pframe_stand = bool(options["stand"])
        self.settings.pframe_pins = bool(options["pins"])
        self.settings.save()
        made = self.make_picture_frame(options)
        self.setFocus()
        return made

    def make_picture_frame(self, options):
        """The picture frame on the worksheet: one undo step.

        Every plate - the front, the passe-partout, the spacers, the back and their
        alignment holes - goes on the cut layer side by side in the free place to the
        right of the drawing, the way the plates of a layered sign do, and so do the
        slits of the living hinge and the three sides of the fold-out stand; the drawing
        itself stays as it is.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        try:
            made = picture_frame.frame(
                photo=picture_frame.photo_size(options.get("photo"),
                                               float(options.get("w", 100.0)),
                                               float(options.get("h", 150.0))),
                border=float(options.get("border", 25.0)),
                window=str(options.get("window", "rect")),
                radius=float(options.get("radius", 6.0)),
                mat=float(options.get("mat", 0.0)),
                landscape=bool(options.get("landscape", False)),
                t=float(options.get("t", 3.0)),
                spacers=int(options.get("spacers", 1)),
                stand=bool(options.get("stand", True)),
                hanger=bool(options.get("hanger", True)),
                pins=bool(options.get("pins", True)))
            laid = picture_frame.layout(made, gap=picture_frame.GAP)
        except ValueError as e:                 # a dial out of range: say so
            self.hint.setText(str(e))
            return None
        b = sheet.bounds()
        dx = float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0)) if b is not None else 0.0
        dy = float(b[1]) if b is not None else 0.0
        cut = sheet.default_layer("cut") or default_layer_names("cut")[0]
        drawing = Drawing()
        drawing.ensure_layer(cut, "#ff0000", "cut")
        shift = np.array([dx, dy], dtype=float)
        for loop in laid["cut"]:
            drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=True, layer=cut,
                             filled=True, src=1)
        for path in laid["open"]:
            drawing.add_path(np.asarray(path, dtype=float) + shift, closed=False, layer=cut,
                             src=1)
        for slit in laid["slits"]:
            drawing.add_path(np.asarray(slit, dtype=float) + shift, closed=False, layer=cut,
                             src=1)
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        w, h = made["size"]
        self.hint.setText(tr("{n} plates, frame {w} x {h} mm on the worksheet")
                          .format(n=len(made["plates"]), w=f"{round(w, 1):g}",
                                  h=f"{round(h, 1):g}"))
        return added

    # ------------------------------------------------------------ shadow box
    def shadow_box_dialog(self):
        """Laser and Mill > Shadow Box…: a layered shadow box for the laser."""
        dlg = ShadowBoxDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.shadowbox_w = float(options["w"])
        self.settings.shadowbox_h = float(options["h"])
        self.settings.shadowbox_layers = int(options["layers"])
        self.settings.shadowbox_scene = str(options["scene"])
        self.settings.shadowbox_seed = int(options["seed"])
        self.settings.shadowbox_t = float(options["t"])
        self.settings.shadowbox_border = float(options["border"])
        self.settings.shadowbox_spacers = int(options["spacing"])
        self.settings.shadowbox_led = bool(options["led"])
        self.settings.shadowbox_pins = bool(options["pins"])
        self.settings.save()
        made = self.make_shadow_box(options)
        self.setFocus()
        return made

    def make_shadow_box(self, options):
        """The shadow box on the worksheet: one undo step.

        Every plate - the back, the scene plates, the spacers and the front frame, with
        their alignment holes - goes on the cut layer, laid out side by side in the free
        place to the right of the drawing, the way the plates of a picture frame do; the
        drawing itself stays as it is.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        try:
            made = shadow_box.shadow_box(
                w=float(options.get("w", 180.0)), h=float(options.get("h", 130.0)),
                layers=int(options.get("layers", 5)),
                scene=str(options.get("scene", "hills")),
                seed=int(options.get("seed", 1)),
                t=float(options.get("t", 3.0)),
                border=float(options.get("border", 12.0)),
                spacing=int(options.get("spacing", 2)),
                back_led=bool(options.get("led", True)),
                pins=bool(options.get("pins", True)))
            laid = shadow_box.layout(made, gap=shadow_box.GAP)
        except ValueError as e:                 # a dial out of range: say so
            self.hint.setText(str(e))
            return None
        b = sheet.bounds()
        dx = float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0)) if b is not None else 0.0
        dy = float(b[1]) if b is not None else 0.0
        cut = sheet.default_layer("cut") or default_layer_names("cut")[0]
        drawing = Drawing()
        drawing.ensure_layer(cut, "#ff0000", "cut")
        shift = np.array([dx, dy], dtype=float)
        for loop in laid["cut"]:
            drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=True, layer=cut,
                             filled=True, src=1)
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        self.hint.setText(tr("{n} plates, {d} mm deep on the worksheet")
                          .format(n=len(made["plates"]), d=f"{round(made['depth'], 1):g}"))
        return added

    # ------------------------------------------------------------ bookends
    def bookend_dialog(self):
        """Laser and Mill > Bookends…: a pair of bookends for the laser or the mill."""
        shapes = [p for p in self.sheet_view.selected_paths() if p.closed and len(p.pts) >= 3]
        dlg = BookendDialog(self, shapes)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.bookend_kind = str(options["kind"])
        self.settings.bookend_text = str(options["text"])[:200]
        self.settings.bookend_family = str(options["family"])
        self.settings.bookend_w = float(options["w"])
        self.settings.bookend_h = float(options["h"])
        self.settings.bookend_t = float(options["t"])
        self.settings.bookend_foot = float(options["foot_d"])
        self.settings.bookend_brace = bool(options["brace"])
        self.settings.bookend_fit = float(options["fit"])
        self.settings.save()
        made = self.make_bookends(options)
        self.setFocus()
        return made

    def make_bookends(self, options):
        """The parts of a pair of bookends on the worksheet: one undo step.

        Every part - both uprights, both feet and both braces, with the slots of their
        joints - goes on the cut layer, side by side in the free place to the right of the
        drawing, the way the layered sign lays its plates out; the drawing itself stays as
        it is.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        try:
            o = options or {}
            made = bookend.pair(kind=str(o.get("kind", "plain")),
                                w=float(o.get("w", 120.0)), h=float(o.get("h", 160.0)),
                                t=float(o.get("t", bookend.T_DEFAULT)),
                                loops=bookend_loops(o),
                                foot_d=None if float(o.get("foot_d", 0.0)) <= 0.0
                                else float(o.get("foot_d")),
                                brace=bool(o.get("brace", True)),
                                fit=float(o.get("fit", bookend.FIT_DEFAULT)))
            laid = bookend.layout(made)
        except ValueError as e:                 # no artwork or a dial out of range: say so
            self.hint.setText(str(e))
            return None
        b = sheet.bounds()
        dx = float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0)) if b is not None else 0.0
        dy = float(b[1]) if b is not None else 0.0
        cut = sheet.default_layer("cut") or default_layer_names("cut")[0]
        drawing = Drawing()
        drawing.ensure_layer(cut, "#ff0000", "cut")
        shift = np.array([dx, dy], dtype=float)
        for loop in laid["cut"]:
            drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=True, layer=cut,
                             filled=True, src=1)
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        w, h = laid["size"]
        self.hint.setText(tr("2 bookends, {n} parts, {w} x {h} mm on the worksheet")
                          .format(n=len(made["parts"]), w=f"{round(w, 1):g}",
                                  h=f"{round(h, 1):g}"))
        return added

    # ------------------------------------------------------------ abacuses
    def abacus_dialog(self):
        """Laser and Mill > Abacus…: a counting frame for the laser or the mill."""
        dlg = AbacusDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.abacus_kind = str(options["kind"])
        self.settings.abacus_rods = int(options["rods"])
        self.settings.abacus_base = int(options["base"])
        self.settings.abacus_beads = int(options["beads"])
        self.settings.abacus_t = float(options["t"])
        self.settings.abacus_rod = float(options["rod"])
        self.settings.abacus_bead = float(options["bead"])
        self.settings.abacus_layers = int(options["layers"])
        self.settings.save()
        made = self.make_abacus(options)
        self.setFocus()
        return made

    def make_abacus(self, options):
        """The parts of an abacus on the worksheet: one undo step.

        Every part - the two end posts, the rails, the beam and every ring of every bead -
        goes on the cut layer in the free place to the right of the drawing, the frame
        first and the rings in their grid, the way the bookends lay their parts out; the
        unit dots go on the engrave layer, with the rail they are engraved on. The drawing
        itself stays as it is.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        try:
            o = options or {}
            made = abacus.abacus(kind=str(o.get("kind", "soroban")),
                                 rods=int(o.get("rods", abacus.RODS_DEFAULT["soroban"])),
                                 base=int(o.get("base", abacus.BASE_DEFAULT)),
                                 beads=None if o.get("beads") is None
                                 else int(o["beads"]),
                                 t=float(o.get("t", abacus.T_DEFAULT)),
                                 rod=float(o.get("rod", abacus.ROD_DEFAULT)),
                                 bead=float(o.get("bead", abacus.BEAD_DEFAULT)),
                                 layers=int(o.get("layers", abacus.LAYERS_DEFAULT)))
        except ValueError as e:                 # a dial out of range: say so
            self.hint.setText(str(e))
            return None
        b = sheet.bounds()
        dx = float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0)) if b is not None else 0.0
        dy = float(b[1]) if b is not None else 0.0
        cut = sheet.default_layer("cut") or default_layer_names("cut")[0]
        engrave = sheet.default_layer("engrave") or sheet.free_layer_name()
        drawing = Drawing()
        drawing.ensure_layer(cut, "#ff0000", "cut")
        drawing.ensure_layer(engrave, "#0000ff", "engrave")
        shift = np.array([dx, dy], dtype=float)
        for loop in made["cut"]:
            drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=True, layer=cut,
                             filled=True, src=1)
        for loop in made["engrave"]:
            drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=True,
                             layer=engrave, filled=True, src=1)
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        w, _d, h = made["size"]
        self.hint.setText(tr("{n} rods, {b} beads ({r} rings), {w} x {h} mm on the worksheet")
                          .format(n=made["dowels"][0]["count"], b=made["beads"],
                                  r=made["rings"], w=f"{round(w, 1):g}",
                                  h=f"{round(h, 1):g}"))
        return added

    # ------------------------------------------------------------ key racks
    def key_rack_dialog(self):
        """Laser and Mill > Key Rack…: a key rack for the wall for the laser or the mill."""
        dlg = KeyRackDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.keyrack_shape = str(options["shape"])
        self.settings.keyrack_w = float(options["w"])
        self.settings.keyrack_h = float(options["h"])
        self.settings.keyrack_t = float(options["t"])
        self.settings.keyrack_hooks = int(options["hooks"])
        self.settings.keyrack_hook_len = float(options["hook_len"])
        self.settings.keyrack_shelf = bool(options["shelf"])
        self.settings.keyrack_shelf_d = float(options["shelf_d"])
        self.settings.keyrack_text = str(options["text"])[:200]
        self.settings.keyrack_family = str(options["family"])
        self.settings.keyrack_fit = float(options["fit"])
        self.settings.save()
        made = self.make_key_rack(options)
        self.setFocus()
        return made

    def make_key_rack(self, options):
        """The parts of a key rack on the worksheet: one undo step.

        Every part - the board with its slots and keyholes, the hooks, the shelf and the
        brackets - goes on the cut layer, side by side in the free place to the right of
        the drawing, the way the bookends lay their parts out; the engraved text goes on
        the engrave layer, next to the board it belongs to.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        try:
            o = options or {}
            made = key_rack.key_rack(w=float(o.get("w", 240.0)),
                                     h=float(o.get("h", 120.0)),
                                     t=float(o.get("t", key_rack.T_DEFAULT)),
                                     shape=str(o.get("shape", "rounded")),
                                     hooks=int(o.get("hooks", 5)),
                                     hook_len=float(o.get("hook_len",
                                                          key_rack.HOOK_LEN_DEFAULT)),
                                     shelf=bool(o.get("shelf", True)),
                                     shelf_d=float(o.get("shelf_d",
                                                         key_rack.SHELF_D_DEFAULT)),
                                     text=str(o.get("text") or ""),
                                     fit=float(o.get("fit", key_rack.FIT_DEFAULT)),
                                     letters=key_rack_letters(o))
            laid = key_rack.layout(made)
        except ValueError as e:                 # a dial out of range: say so
            self.hint.setText(str(e))
            return None
        b = sheet.bounds()
        dx = float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0)) if b is not None else 0.0
        dy = float(b[1]) if b is not None else 0.0
        cut = sheet.default_layer("cut") or default_layer_names("cut")[0]
        engrave = sheet.default_layer("engrave") or sheet.free_layer_name()
        drawing = Drawing()
        drawing.ensure_layer(cut, "#ff0000", "cut")
        drawing.ensure_layer(engrave, "#0000ff", "engrave")
        shift = np.array([dx, dy], dtype=float)
        for loop in laid["cut"]:
            drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=True, layer=cut,
                             filled=True, src=1)
        for loop in laid["engrave"]:
            drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=True,
                             layer=engrave, filled=True, src=1)
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        w, h = laid["size"]
        self.hint.setText(tr("{n} parts, {w} x {h} mm on the worksheet")
                          .format(n=len(made["parts"]), w=f"{round(w, 1):g}",
                                  h=f"{round(h, 1):g}"))
        return added

    # ------------------------------------------------------------ name trains
    def name_train_dialog(self):
        """Laser and Mill > Name Train…: a toy train of a name for the laser or the mill."""
        dlg = NameTrainDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.nametrain_name = str(options["name"])[:200]
        self.settings.nametrain_family = str(options["family"])
        self.settings.nametrain_bold = bool(options["bold"])
        self.settings.nametrain_h = float(options["h"])
        self.settings.nametrain_t = float(options["t"])
        self.settings.nametrain_wheel = float(options["wheel"])
        self.settings.nametrain_axle = float(options["axle"])
        self.settings.nametrain_fit = float(options["fit"])
        self.settings.save()
        made = self.make_name_train(options)
        self.setFocus()
        return made

    def make_name_train(self, options):
        """The parts of a name train on the worksheet: one undo step.

        Every part - the letter or the boiler, the base, the two side plates and the four
        wheels of every wagon - goes on the cut layer, side by side in the free place to the
        right of the drawing, the way the bookends lay their parts out; the drawing itself
        stays as it is.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        try:
            o = options or {}
            made = name_train.name_train(name=str(o.get("name") or ""),
                                         letter_h=float(o.get("h",
                                                              name_train.LETTER_H_DEFAULT)),
                                         t=float(o.get("t", name_train.T_DEFAULT)),
                                         wheel_d=float(o.get("wheel",
                                                             name_train.WHEEL_D_DEFAULT)),
                                         axle_d=float(o.get("axle",
                                                            name_train.AXLE_D_DEFAULT)),
                                         fit=float(o.get("fit", name_train.FIT_DEFAULT)),
                                         letters=name_train_letters(o))
            laid = name_train.layout(made)
        except ValueError as e:                 # no name or a dial out of range: say so
            self.hint.setText(str(e))
            return None
        b = sheet.bounds()
        dx = float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0)) if b is not None else 0.0
        dy = float(b[1]) if b is not None else 0.0
        cut = sheet.default_layer("cut") or default_layer_names("cut")[0]
        drawing = Drawing()
        drawing.ensure_layer(cut, "#ff0000", "cut")
        shift = np.array([dx, dy], dtype=float)
        for loop in laid["cut"]:
            drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=True, layer=cut,
                             filled=True, src=1)
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        self.hint.setText(tr("{n} wagons, {k} parts on the worksheet")
                          .format(n=made["wagons"], k=len(made["parts"])))
        return added

    def marble_run_dialog(self):
        """Laser and Mill > Marble Run…: a marble run for the wall for the laser or the
        mill."""
        dlg = MarbleRunDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.marblerun_w = float(options["w"])
        self.settings.marblerun_ramps = int(options["ramps"])
        self.settings.marblerun_marble = float(options["marble"])
        self.settings.marblerun_slope = float(options["slope"])
        self.settings.marblerun_spacing = float(options["spacing"] or 0.0)
        self.settings.marblerun_t = float(options["t"])
        self.settings.marblerun_fit = float(options["fit"])
        self.settings.save()
        made = self.make_marble_run(options)
        self.setFocus()
        return made

    def make_marble_run(self, options):
        """The parts of a marble run on the worksheet: one undo step.

        Every part - the board with its slots and keyholes, the ramps with their guards and
        end walls, the two plates of the funnel and the four of the catch cup - goes on the
        cut layer, side by side in the free place to the right of the drawing, the way the
        bookends and the key racks lay their parts out.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        try:
            o = options or {}
            spacing = o.get("spacing")
            made = marble_run.marble_run(w=float(o.get("w", marble_run.W_DEFAULT)),
                                         ramps=int(o.get("ramps",
                                                         marble_run.RAMPS_DEFAULT)),
                                         marble=float(o.get("marble",
                                                            marble_run.MARBLE_DEFAULT)),
                                         slope=float(o.get("slope",
                                                           marble_run.SLOPE_DEFAULT)),
                                         spacing=float(spacing) if spacing else None,
                                         t=float(o.get("t", marble_run.T_DEFAULT)),
                                         fit=float(o.get("fit", bookend.FIT_DEFAULT)))
            laid = marble_run.layout(made)
        except ValueError as e:                 # a dial out of range: say so
            self.hint.setText(str(e))
            return None
        b = sheet.bounds()
        dx = float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0)) if b is not None else 0.0
        dy = float(b[1]) if b is not None else 0.0
        cut = sheet.default_layer("cut") or default_layer_names("cut")[0]
        drawing = Drawing()
        drawing.ensure_layer(cut, "#ff0000", "cut")
        shift = np.array([dx, dy], dtype=float)
        for loop in laid["cut"]:
            drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=True, layer=cut,
                             filled=True, src=1)
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        w, h = made["size"]
        self.hint.setText(tr("{n} parts, board {w} x {h} mm on the worksheet")
                          .format(n=len(made["parts"]), w=f"{round(w, 1):g}",
                                  h=f"{round(h, 1):g}"))
        return added

    # ------------------------------------------------------------ trebuchet
    def trebuchet_dialog(self):
        """Laser and Mill > Trebuchet…: a desk trebuchet for the laser or the mill."""
        dlg = TrebuchetDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.trebuchet_arm = float(options["arm"])
        self.settings.trebuchet_ratio = float(options["ratio"])
        self.settings.trebuchet_width = float(options["width"])
        self.settings.trebuchet_t = float(options["t"])
        self.settings.trebuchet_axle = float(options["axle_d"])
        self.settings.trebuchet_fit = float(options["fit"])
        self.settings.save()
        if options["mode"] == TrebuchetDialog.MODEL:
            made = self.make_trebuchet_model(options)
        else:
            made = self.make_trebuchet_sheet(options)
        self.setFocus()
        return made

    def trebuchet_spec_from(self, options):
        """The keyword arguments of `trebuchet.trebuchet` from an options dict as the dialog
        gave it, with the defaults of the core for anything missing."""
        o = dict(options or {})
        return {"arm": float(o.get("arm", trebuchet.ARM_DEFAULT)),
                "ratio": float(o.get("ratio", trebuchet.RATIO_DEFAULT)),
                "width": float(o.get("width", trebuchet.WIDTH_DEFAULT)),
                "t": float(o.get("t", trebuchet.T_DEFAULT)),
                "axle_d": float(o.get("axle_d", trebuchet.AXLE_DEFAULT)),
                "fit": float(o.get("fit", trebuchet.FIT_DEFAULT))}

    def make_trebuchet_sheet(self, options):
        """The parts of the trebuchet on the worksheet: one undo step.

        Every part is a contour on the cut layer with its holes, laid out in rows in the
        free place to the right of the drawing, the same as the spice rack.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        try:
            made = trebuchet.trebuchet(**self.trebuchet_spec_from(options))
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the trebuchet",
                                     tr("The trebuchet failed: {error}"))
        b = sheet.bounds()
        dx = float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0)) if b is not None else 0.0
        dy = float(b[1]) if b is not None else 0.0
        cut = sheet.default_layer("cut") or default_layer_names("cut")[0]
        drawing = Drawing()
        drawing.ensure_layer(cut, "#ff0000", "cut")
        shift = np.array([dx, dy], dtype=float)
        for k, part in enumerate(made["parts"]):
            for loop in [part["loop"]] + list(part["holes"]):
                drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=True,
                                 layer=cut, filled=True, src=k + 1)
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        w, d, h = made["size"]
        dowels = made["dowels"]
        self.hint.setText(tr("{n} parts, {w} × {d} × {h} mm, {a} and {b} on the worksheet")
                          .format(n=len(made["parts"]), w=f"{w:g}", d=f"{d:g}", h=f"{h:g}",
                                  a=f"{dowels[0][0]} {dowels[0][1]:g} mm",
                                  b=f"{dowels[1][0]} {dowels[1][1]:g} mm"))
        return added

    def make_trebuchet_model(self, options):
        """The assembled trebuchet in the model: every part as its own group, in its place
        in the trebuchet - the way the spice rack command places the panels."""
        self.set_mode("3d")
        try:
            made = trebuchet.trebuchet(**self.trebuchet_spec_from(options))
            panels = made["panels"]
            solids = boxgen.panels_to_manifolds(panels)
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the trebuchet",
                                     tr("The trebuchet failed: {error}"))
        w, d, h = made["size"]
        bx, by, _bz = self.settings.bed_size
        shift = (bx / 2.0 - w / 2.0, by / 2.0 - d / 2.0, 0.0)
        self.doc.checkpoint()
        groups = []
        for p, man in zip(panels, solids):
            g = ops.group_from_manifold(self.doc, man.translate(shift),
                                        self.settings.current_color,
                                        tr("Trebuchet - {name}").format(name=p.name))
            groups.append(g)
        self.doc.set_selection([("g", g.id, g.id) for g in groups])
        self.doc.notify()
        self.view.zoom_extents()
        dowels = made["dowels"]
        self.hint.setText(tr("{n} parts, {w} × {d} × {h} mm, {a} and {b} placed in the model")
                          .format(n=len(made["parts"]), w=f"{w:g}", d=f"{d:g}", h=f"{h:g}",
                                  a=f"{dowels[0][0]} {dowels[0][1]:g} mm",
                                  b=f"{dowels[1][0]} {dowels[1][1]:g} mm"))
        return groups

    # ------------------------------------------------------------ sundials
    def sundial_dialog(self):
        """Laser and Mill > Sundial…: a horizontal garden sundial for the laser."""
        dlg = SundialDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.sundial_latitude = float(options["latitude"])
        self.settings.sundial_longitude = float(options["longitude_offset"])
        self.settings.sundial_shape = str(options["shape"])
        self.settings.sundial_size = float(options["size"])
        self.settings.sundial_t = float(options["t"])
        self.settings.sundial_first = int(options["first"])
        self.settings.sundial_last = int(options["last"])
        self.settings.sundial_roman = bool(options["roman"])
        self.settings.save()
        made = self.make_sundial(options)
        self.setFocus()
        return made

    def make_sundial(self, options):
        """The sundial on the worksheet: one undo step.

        The plate and the gnomon are contours on the cut layer with the slots of the
        joint in the plate, laid out side by side in the free place to the right of the
        drawing; the hour lines, the hour numbers and the latitude mark go on the engrave
        layer with the plate they belong to.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        o = dict(options or {})
        try:
            made = sundial.sundial(
                latitude=float(o.get("latitude", sundial.LATITUDE_DEFAULT)),
                longitude_offset=float(o.get("longitude_offset",
                                             sundial.LON_OFFSET_DEFAULT)),
                shape=str(o.get("shape", "round")),
                size=float(o.get("size", sundial.SIZE_DEFAULT)),
                t=float(o.get("t", sundial.T_DEFAULT)),
                first=int(o.get("first", sundial.FIRST_DEFAULT)),
                last=int(o.get("last", sundial.LAST_DEFAULT)),
                roman=bool(o.get("roman", False)))
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the sundial", tr("The sundial failed: {error}"))
        b = sheet.bounds()
        dx = float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0)) if b is not None else 0.0
        dy = float(b[1]) if b is not None else 0.0
        cut = sheet.default_layer("cut") or default_layer_names("cut")[0]
        engrave = sheet.default_layer("engrave") or default_layer_names("engrave")[0]
        drawing = Drawing()
        drawing.ensure_layer(cut, "#ff0000", "cut")
        drawing.ensure_layer(engrave, "#0000ff", "engrave")
        shift = np.array([dx, dy], dtype=float)
        for k, part in enumerate(made["parts"]):
            for loop in [part["loop"]] + list(part["holes"]):
                drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=True,
                                 layer=cut, filled=True, src=k + 1)
            for loop in part["engrave"]:
                drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=True,
                                 layer=engrave, filled=True, src=k + 1)
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        w, d = made["size"]
        lat = abs(float(o.get("latitude", sundial.LATITUDE_DEFAULT)))
        self.hint.setText(tr("{n} hour lines, gnomon {a}° high, {w} × {d} mm on the worksheet")
                          .format(n=len(made["hours"]), a=f"{lat:g}", w=f"{w:g}", d=f"{d:g}"))
        return added

    # ------------------------------------------------------------ toy cars
    def toy_car_dialog(self):
        """Laser and Mill > Toy Car…: a little toy car or truck for the laser or the mill."""
        dlg = ToyCarDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.toycar_kind = str(options["kind"])
        self.settings.toycar_length = float(options["length"])
        self.settings.toycar_height = float(options["height"])
        self.settings.toycar_layers = int(options["layers"])
        self.settings.toycar_t = float(options["t"])
        self.settings.toycar_wheel = float(options["wheel"])
        self.settings.toycar_axle = float(options["axle"])
        self.settings.toycar_hubs = bool(options["hubs"])
        self.settings.save()
        made = self.make_toy_car(options)
        self.setFocus()
        return made

    def make_toy_car(self, options):
        """The parts of a toy car on the worksheet: one undo step.

        The body layers, the four wheels and the four washers go on the cut layer, side by
        side in the free place to the right of the drawing, the way the name train lays its
        parts out; the rings of hub engraving go on the engrave layer, in the middle of the
        wheels they belong to; the drawing itself stays as it is.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        try:
            o = options or {}
            made = toy_car.toy_car(kind=str(o.get("kind") or "car"),
                                   length=float(o.get("length", toy_car.LENGTH_DEFAULT)),
                                   height=float(o.get("height", toy_car.HEIGHT_DEFAULT)),
                                   layers=int(o.get("layers", toy_car.LAYERS_DEFAULT)),
                                   t=float(o.get("t", toy_car.T_DEFAULT)),
                                   wheel_d=float(o.get("wheel", toy_car.WHEEL_D_DEFAULT)),
                                   axle_d=float(o.get("axle", toy_car.AXLE_D_DEFAULT)),
                                   hubs=bool(o.get("hubs", True)))
        except ValueError as e:                 # a dial out of range or no room: say so
            self.hint.setText(str(e))
            return None
        b = sheet.bounds()
        dx = float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0)) if b is not None else 0.0
        dy = float(b[1]) if b is not None else 0.0
        cut = sheet.default_layer("cut") or default_layer_names("cut")[0]
        engrave = sheet.default_layer("engrave") or sheet.free_layer_name()
        drawing = Drawing()
        drawing.ensure_layer(cut, "#ff0000", "cut")
        drawing.ensure_layer(engrave, "#0000ff", "engrave")
        shift = np.array([dx, dy], dtype=float)
        for loop in made["cut"]:
            drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=True, layer=cut,
                             filled=True, src=1)
        for loop in made["engrave"]:
            drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=True,
                             layer=engrave, filled=True, src=1)
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        self.hint.setText(tr("{n} parts, a dowel of {d} mm twice on the worksheet")
                          .format(n=len(made["parts"]), d=f"{made['dowel']:g}"))
        return added

    # ------------------------------------------------------------ christmas ornaments
    def ornament_dialog(self):
        """Laser and Mill > Christmas Ornament…: one ornament per name, in a grid over
        the sheet, with a hole for the ribbon and an optional name and pattern."""
        dlg = OrnamentDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.ornament_kind = str(options["kind"])
        self.settings.ornament_size = float(options["size"])
        self.settings.ornament_names = str(options["names"])[:20000]
        self.settings.ornament_hole = float(options["hole_d"])
        self.settings.ornament_style = str(options["style"])
        self.settings.ornament_family = str(options["family"])
        self.settings.ornament_bold = bool(options["bold"])
        self.settings.save()
        made = self.make_ornaments(options)
        self.setFocus()
        return made

    def make_ornaments(self, options):
        """The Christmas ornaments on the worksheet: one undo step.

        The outlines, the holes and the cut-outs go on the cut layer and the names on
        the engrave layer. The grid is laid out over the sheet in use when the worksheet
        knows one, the next sheet one sheet width plus the sheet spacing further on, like
        the name tags; the whole block takes the free place to the right of the drawing.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        area = (float(sheet.sheet_w), float(sheet.sheet_h)) \
            if sheet.sheet_w and sheet.sheet_h else None
        try:
            made = ornament.sheet(str(options.get("kind") or "star"),
                                  OrnamentDialog.names_of(str(options.get("names") or "")),
                                  size=float(options.get("size", 80.0)),
                                  gap=4.0, area=area,
                                  hole_d=float(options.get("hole_d", 4.0)),
                                  style=str(options.get("style") or "none"),
                                  family=options.get("family") or None,
                                  bold=bool(options.get("bold", False)))
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the Christmas ornaments",
                                     tr("The Christmas ornaments failed: {error}"))
        if not made:
            self.hint.setText(tr("The list of names is empty."))
            return None
        b = sheet.bounds()
        dx = float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0)) if b is not None else 0.0
        dy = float(b[1]) if b is not None else 0.0
        cut = sheet.default_layer("cut") or default_layer_names("cut")[0]
        engrave = sheet.default_layer("engrave") or sheet.free_layer_name()
        drawing = Drawing()
        drawing.ensure_layer(cut, "#ff0000", "cut")
        drawing.ensure_layer(engrave, "#0000ff", "engrave")
        shift = np.array([dx, dy], dtype=float)
        for one in made:
            for loop in one["cut"]:
                drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=True,
                                 layer=cut, filled=True, src=1)
            for loop in one["engrave"]:
                drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=True,
                                 layer=engrave, filled=True, src=1)
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        n = len(made)
        self.hint.setText(trn("{n} Christmas ornament on the worksheet.",
                              "{n} Christmas ornaments on the worksheet.", n).format(n=n))
        return added

    # ------------------------------------------------------------ mobiles
    def mobile_dialog(self):
        """Laser and Mill > Mobile…: a hanging mobile of balanced arms, cut from one
        sheet, with a hole for the thread in every arm end and at the top of every
        shape."""
        dlg = MobileDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.mobile_levels = int(options["levels"])
        self.settings.mobile_layout = str(options["layout"])
        self.settings.mobile_kinds = list(options["kinds"])
        self.settings.mobile_size = float(options["size"])
        self.settings.mobile_vary = bool(options["vary"])
        self.settings.mobile_seed = int(options["seed"])
        self.settings.mobile_span = float(options["span"])
        self.settings.mobile_arm_w = float(options["arm_w"])
        self.settings.mobile_hole = float(options["hole_d"])
        self.settings.save()
        made = self.make_mobile(options)
        self.setFocus()
        return made

    def make_mobile(self, options):
        """The mobile on the worksheet: one undo step.

        Every part - the arms with their three holes and the shapes with theirs - goes
        on the cut layer, laid out flat in a grid in the free place to the right of the
        drawing; the threads are not cut, they are only in the preview.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        try:
            made = mobile.mobile(levels=int(options["levels"]),
                                 layout=str(options["layout"]),
                                 kinds=tuple(options["kinds"]),
                                 size=float(options["size"]),
                                 span=float(options["span"]),
                                 arm_w=float(options["arm_w"]),
                                 hole_d=float(options["hole_d"]),
                                 vary=bool(options["vary"]),
                                 seed=int(options["seed"]))
            laid = mobile.flat(made["parts"])
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the mobile", tr("The mobile failed: {error}"))
        b = sheet.bounds()
        dx = float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0)) if b is not None else 0.0
        dy = float(b[1]) if b is not None else 0.0
        cut = sheet.default_layer("cut") or default_layer_names("cut")[0]
        drawing = Drawing()
        drawing.ensure_layer(cut, "#ff0000", "cut")
        shift = np.array([dx, dy], dtype=float)
        for part in laid["parts"]:
            for loop in part["cut"]:
                drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=True,
                                 layer=cut, filled=True, src=1)
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        n = len(made["parts"])
        self.hint.setText(trn("{n} part of a mobile on the worksheet.",
                              "{n} parts of a mobile on the worksheet.", n).format(n=n))
        return added

    # ------------------------------------------------------------ clock face
    def clock_face_dialog(self):
        """Laser and Mill > Clock Face…: a face for a quartz clock movement."""
        dlg = ClockFaceDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.clock_face_shape = str(options["shape"])
        self.settings.clock_face_size = float(options["size"])
        self.settings.clock_face_radius = float(options["radius"])
        self.settings.clock_face_marks = str(options["marks"])
        self.settings.clock_face_minutes = bool(options["minutes"])
        self.settings.clock_face_numerals = str(options["numerals"])
        self.settings.clock_face_only_quarters = bool(options["only_quarters"])
        self.settings.clock_face_height = float(options["num_height"])
        self.settings.clock_face_family = str(options["family"])
        self.settings.clock_face_bold = bool(options["bold"])
        self.settings.clock_face_hole = float(options["hole_d"])
        self.settings.clock_face_keyhole = bool(options["keyhole"])
        self.settings.save()
        made = self.make_clock_face(options)
        self.setFocus()
        return made

    def make_clock_face(self, options):
        """The clock face on the cut and engrave layers: one undo step.

        The outline, the centre hole and the keyhole hanger are cut; the marks and the
        numerals are engraved. The face stands in the middle of the sheet in use when
        there is one, and at half its own size otherwise, so it starts in the corner.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        size = float(options["size"])
        try:
            made = clock_face.clock_face(
                shape=str(options["shape"]), size=size, radius=float(options["radius"]),
                marks_style=str(options["marks"]), minutes=bool(options["minutes"]),
                numerals=str(options["numerals"]), only_quarters=bool(options["only_quarters"]),
                family=str(options["family"]) or None, bold=bool(options["bold"]),
                hole_d=float(options["hole_d"]), keyhole=bool(options["keyhole"]),
                num_height=float(options["num_height"]) or None)
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the clock face", tr("The clock face failed: {error}"))
        cut = sheet.default_layer("cut") or default_layer_names("cut")[0]
        engrave = sheet.default_layer("engrave") or default_layer_names("engrave")[0]
        if sheet.sheet_w and sheet.sheet_h:
            at = (float(sheet.sheet_w) / 2.0, float(sheet.sheet_h) / 2.0)
        else:
            at = (size / 2.0, size / 2.0)
        off = np.array(at)
        drawing = Drawing()
        for loop in made["cut"]:
            drawing.add_path(np.asarray(loop) + off, closed=True, layer=cut, filled=True, src=1)
        for loop in made["engrave"]:
            drawing.add_path(np.asarray(loop) + off, closed=True, layer=engrave, filled=True,
                             src=1)
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        self.hint.setText(tr("Clock face of {size} mm added: cut the outline and the holes, "
                             "engrave the marks and the numerals.").format(size=f"{size:g}"))
        return added

    # ------------------------------------------------------------ perpetual calendar
    def perpetual_calendar_dialog(self):
        """Laser and Mill > Perpetual Calendar…: a calendar of turning discs."""
        dlg = PerpetualCalendarDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.pcal_w = float(options["w"])
        self.settings.pcal_h = float(options["h"])
        self.settings.pcal_t = float(options["t"])
        self.settings.pcal_pin = float(options["pin_d"])
        self.settings.pcal_grip = float(options["grip"])
        self.settings.pcal_short = bool(options["short"])
        self.settings.pcal_ridges = bool(options["ridges"])
        self.settings.pcal_family = str(options["family"])
        self.settings.pcal_bold = bool(options["bold"])
        self.settings.save()
        made = self.make_perpetual_calendar(options)
        self.setFocus()
        return made

    def make_perpetual_calendar(self, options):
        """The perpetual calendar on the cut and engrave layers: one undo step.

        The outline of every part, the three windows, the pin holes, the pockets of the
        spacer and the keyhole hanger are cut; the labels of the three discs are
        engraved. The six parts stand side by side in the free place to the right of the
        drawing, like the plates of a layered sign.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        try:
            made = calendar_discs.calendar(
                w=float(options.get("w", 120.0)), h=float(options.get("h", 160.0)),
                t=float(options.get("t", 3.0)), pin_d=float(options.get("pin_d", 4.0)),
                grip=float(options.get("grip", 8.0)), short=bool(options.get("short", True)),
                letters=calendar_discs.font_letters(family=str(options.get("family") or ""),
                                                    bold=bool(options.get("bold", False))),
                ridges=bool(options.get("ridges", True)))
            parts = calendar_discs.layout(made, gap=calendar_discs.GAP)
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the perpetual calendar",
                                     tr("The perpetual calendar failed: {error}"))
        cut = sheet.default_layer("cut") or default_layer_names("cut")[0]
        engrave = sheet.default_layer("engrave") or default_layer_names("engrave")[0]
        drawing = Drawing()
        drawing.ensure_layer(cut, "#ff0000", "cut")
        drawing.ensure_layer(engrave, "#0000ff", "engrave")
        b = sheet.bounds()
        dx = float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0)) if b is not None else 0.0
        dy = float(b[1]) if b is not None else 0.0
        shift = np.array([dx, dy], dtype=float)
        for part in parts:
            for loop in part["cut"]:
                drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=True, layer=cut,
                                 filled=True, src=1)
            for loop in part["engrave"]:
                drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=True,
                                 layer=engrave, filled=True, src=1)
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        w, h = made["size"]
        self.hint.setText(tr("{n} parts, {w} x {h} mm").format(
            n=len(parts), w=f"{round(w, 1):g}", h=f"{round(h, 1):g}"))
        return added

    # ------------------------------------------------------------ advent calendar
    def advent_calendar_dialog(self):
        """Laser and Mill > Advent Calendar…: a flat layered advent calendar for the laser."""
        dlg = AdventCalendarDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.advent_shape = str(options["shape"])
        self.settings.advent_w = float(options["w"])
        self.settings.advent_h = float(options["h"])
        self.settings.advent_border = float(options["border"])
        self.settings.advent_gap = float(options["gap"])
        self.settings.advent_t = float(options["t"])
        self.settings.advent_spacers = int(options["spacers"])
        self.settings.advent_shuffle = bool(options["shuffle"])
        self.settings.advent_seed = int(options["seed"])
        self.settings.advent_family = str(options["family"])
        self.settings.advent_bold = bool(options["bold"])
        self.settings.save()
        made = self.make_advent_calendar(options)
        self.setFocus()
        return made

    def make_advent_calendar(self, options):
        """The advent calendar on the worksheet: one undo step.

        The outlines of the plates, the pockets of the spacers, the keyhole hanger and the
        pin holes go on the cut layer with the three cut sides of every door and the slits of
        their hinges - all of it cut from the sheet - and the numbers on the engrave layer.
        The plates stand side by side in the free place to the right of the drawing, like the
        plates of a layered sign.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        try:
            made = advent.advent(
                shape=str(options.get("shape", "house")), w=float(options.get("w", 300.0)),
                h=float(options.get("h", 400.0)), border=float(options.get("border", 12.0)),
                gap=float(options.get("gap", 6.0)), t=float(options.get("t", 3.0)),
                spacers=int(options.get("spacers", 1)), seed=int(options.get("seed", 2024)),
                shuffle=bool(options.get("shuffle", True)),
                letters=advent.font_letters(family=str(options.get("family") or ""),
                                            bold=bool(options.get("bold", False))))
            parts = advent.layout(made, gap=advent.GAP)
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the advent calendar",
                                     tr("The advent calendar failed: {error}"))
        cut = sheet.default_layer("cut") or default_layer_names("cut")[0]
        engrave = sheet.default_layer("engrave") or default_layer_names("engrave")[0]
        drawing = Drawing()
        drawing.ensure_layer(cut, "#ff0000", "cut")
        drawing.ensure_layer(engrave, "#0000ff", "engrave")
        b = sheet.bounds()
        dx = float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0)) if b is not None else 0.0
        dy = float(b[1]) if b is not None else 0.0
        shift = np.array([dx, dy], dtype=float)
        for plate in parts:
            for loop in plate["cut"]:
                drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=True, layer=cut,
                                 filled=True, src=1)
            for path in list(plate["open"]) + list(plate["slits"]):
                drawing.add_path(np.asarray(path, dtype=float) + shift, closed=False, layer=cut,
                                 src=1)
            for loop in plate["engrave"]:
                drawing.add_path(np.asarray(loop, dtype=float) + shift, closed=True,
                                 layer=engrave, filled=True, src=1)
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        w, h = made["size"]
        self.hint.setText(tr("{n} plates, {w} x {h} mm on the worksheet").format(
            n=len(parts), w=f"{round(w, 1):g}", h=f"{round(h, 1):g}"))
        return added

    # ------------------------------------------------------------ game board
    def game_board_dialog(self):
        """Laser and Mill > Game Board…: a chess, draughts or backgammon board for the laser."""
        dlg = GameBoardDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.board_kind = str(options["kind"])
        self.settings.board_square = float(options["square"])
        self.settings.board_width = float(options["width"])
        self.settings.board_height = float(options["height"])
        self.settings.board_bar = float(options["bar"])
        self.settings.board_border = float(options["border"])
        self.settings.board_radius = float(options["radius"])
        self.settings.board_coords = bool(options["coords"])
        self.settings.board_pieces = bool(options["pieces"])
        self.settings.board_diameter = float(options["diameter"])
        self.settings.save()
        made = self.make_game_board(options)
        self.setFocus()
        return made

    def make_game_board(self, options):
        """The game board on the cut, raster and engrave layers: one undo step.

        The outline and the discs are cut, the dark squares, the dark points, the
        coordinates and the letters of the pieces are raster fills on a raster layer -
        the layer that rasterises here, or "Board fill" when the worksheet has none -
        and the frame, the light points and the rings are engraved. The board takes the
        free place to the right of the drawing, like the jigsaw puzzle.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        kind = str(options.get("kind") or "chess")
        try:
            made = game_board.board(
                kind, square=float(options.get("square", 40.0)),
                width=float(options.get("width", 500.0)),
                height=float(options.get("height", 400.0)),
                bar=float(options.get("bar", 30.0)),
                border=float(options.get("border", 15.0)),
                radius=float(options.get("radius", 3.0)),
                coords=bool(options.get("coords", True)),
                pieces=bool(options.get("pieces", False)),
                diameter=float(options.get("diameter", 0.0) or 0.0))
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the game board", tr("The game board failed: {error}"))
        cut = sheet.default_layer("cut") or default_layer_names("cut")[0]
        engrave = sheet.default_layer("engrave") or default_layer_names("engrave")[0]
        fill = sheet.default_layer("raster") or tr("Board fill")
        drawing = Drawing()
        drawing.ensure_layer(cut, "#ff0000", "cut")
        drawing.ensure_layer(engrave, "#0000ff", "engrave")
        drawing.ensure_layer(fill, "#000000", "raster")
        b = sheet.bounds()
        dx = float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0)) if b is not None else 0.0
        dy = float(b[1]) if b is not None else 0.0
        off = np.array([dx, dy], dtype=float)
        for loop in made["cut"]:
            drawing.add_path(np.asarray(loop, dtype=float) + off, closed=True, layer=cut,
                             filled=True, src=1)
        for loop in made["engrave_fill"]:
            drawing.add_path(np.asarray(loop, dtype=float) + off, closed=True, layer=fill,
                             filled=True, src=1)
        for loop in made["engrave_line"]:
            drawing.add_path(np.asarray(loop, dtype=float) + off, closed=True, layer=engrave,
                             filled=True, src=1)
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        w, h = made["size"]
        line = tr("{w} x {h} mm game board added: cut the outline, engrave the fills and the "
                  "lines.").format(w=f"{w:g}", h=f"{h:g}")
        n = len(made["cut"]) - 1 if bool(options.get("pieces", False)) else 0
        if n > 0:
            line += " " + trn("{n} piece beside it.", "{n} pieces beside it.", n).format(n=n)
        self.hint.setText(line)
        return added

    # ------------------------------------------------------------ chess pieces
    def chess_pieces_dialog(self):
        """Laser and Mill > Chess Pieces…: a set of standing chess pieces for the laser."""
        dlg = ChessPiecesDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.chesspieces_square = float(options["square"])
        self.settings.chesspieces_t = float(options["t"])
        self.settings.chesspieces_fit = float(options["fit"])
        self.settings.chesspieces_colours = str(options["colours"])
        self.settings.chesspieces_marks = bool(options["marks"])
        self.settings.chesspieces_kinds = list(options["kinds"])
        self.settings.save()
        made = self.make_chess_pieces(options)
        self.setFocus()
        return made

    def make_chess_pieces(self, options):
        """The halves of the set on the cut and engrave layers: one undo step.

        Every half of every piece is a contour on the cut layer, laid out in rows in the
        free place to the right of the drawing like the game board, and the band of the
        dark side across the foot of every one of them is a fill on the engrave layer.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        try:
            made = chess_pieces.chess_pieces(
                square=float(options.get("square", 40.0)),
                t=float(options.get("t", 3.0)),
                fit=float(options.get("fit", 0.1)),
                colours=str(options.get("colours", "both")),
                marks=bool(options.get("marks", True)),
                kinds=options.get("kinds"))
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the chess pieces",
                                     tr("The chess pieces failed: {error}"))
        cut = sheet.default_layer("cut") or default_layer_names("cut")[0]
        engrave = sheet.default_layer("engrave") or default_layer_names("engrave")[0]
        drawing = Drawing()
        drawing.ensure_layer(cut, "#ff0000", "cut")
        drawing.ensure_layer(engrave, "#0000ff", "engrave")
        b = sheet.bounds()
        dx = float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0)) if b is not None else 0.0
        dy = float(b[1]) if b is not None else 0.0
        off = np.array([dx, dy], dtype=float)
        for loop in made["cut"]:
            drawing.add_path(np.asarray(loop, dtype=float) + off, closed=True, layer=cut,
                             filled=True, src=1)
        for loop in made["engrave"]:
            drawing.add_path(np.asarray(loop, dtype=float) + off, closed=True, layer=engrave,
                             filled=True, src=1)
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        w, _d, h = made["size"]
        self.hint.setText(tr("{n} chess pieces, {w} x {h} mm added: cut the halves and engrave "
                             "the bands of the dark side.").format(
                               n=made["count"], w=f"{w:g}", h=f"{h:g}"))
        return added

    # ------------------------------------------------------------ kumiko pattern
    def kumiko_dialog(self):
        """Laser and Mill > Kumiko Pattern…: a Japanese lattice panel for the laser."""
        dlg = KumikoDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.kumiko_kind = str(options["kind"])
        self.settings.kumiko_w = float(options["w"])
        self.settings.kumiko_h = float(options["h"])
        self.settings.kumiko_cell = float(options["cell"])
        self.settings.kumiko_lath = float(options["lath"])
        self.settings.kumiko_frame = float(options["frame"])
        self.settings.kumiko_engrave = options["mode"] == "engrave"
        self.settings.save()
        made = self.make_kumiko(options)
        self.setFocus()
        return made

    def make_kumiko(self, options):
        """The kumiko panel on the cut and engrave layers: one undo step.

        The outer rectangle and the openings between the laths are cut; with the lines
        engraved the panel stays in one piece and only its centre lines are engraved. The
        panel takes the free place to the right of the drawing, like the jigsaw puzzle.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        w, h = float(options["w"]), float(options["h"])
        try:
            made = kumiko.pattern(kind=str(options["kind"]), w=w, h=h,
                                  cell=float(options["cell"]), lath=float(options["lath"]),
                                  frame=float(options["frame"]), mode=str(options["mode"]))
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the kumiko panel",
                                     tr("The kumiko panel failed: {error}"))
        b = sheet.bounds()
        dx = float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0)) if b is not None else 0.0
        dy = float(b[1]) if b is not None else 0.0
        cut = sheet.default_layer("cut") or default_layer_names("cut")[0]
        engrave = sheet.default_layer("engrave") or default_layer_names("engrave")[0]
        drawing = Drawing()
        drawing.ensure_layer(cut, "#ff0000", "cut")
        drawing.ensure_layer(engrave, "#0000ff", "engrave")
        off = np.array([dx, dy])
        for loop in made["cut"]:
            drawing.add_path(np.asarray(loop) + off, closed=True, layer=cut, filled=True, src=1)
        for seg in made["engrave"]:
            drawing.add_path(np.asarray(seg) + off, closed=False, layer=engrave, filled=False,
                             src=1)
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        if str(options["mode"]) == "engrave":
            self.hint.setText(tr("The lines of the kumiko panel engraved."))
        else:
            n = int(made["openings"])
            self.hint.setText(trn("{n} opening cut out of the kumiko panel",
                                  "{n} openings cut out of the kumiko panel", n).format(n=n))
        return added

    # ------------------------------------------------------------ celtic knot
    def celtic_dialog(self):
        """Laser and Mill > Celtic Knot…: a plaited knot panel, border or ring."""
        dlg = CelticKnotDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.celtic_shape = str(options["shape"])
        self.settings.celtic_kind = str(options["kind"])
        self.settings.celtic_w = float(options["w"])
        self.settings.celtic_h = float(options["h"])
        self.settings.celtic_cols = int(options["cols"])
        self.settings.celtic_rows = int(options["rows"])
        self.settings.celtic_band = float(options["band"])
        self.settings.celtic_crossings = int(options["crossings"])
        self.settings.celtic_frame = float(options["frame"])
        self.settings.celtic_cut = options["mode"] == "cut"
        self.settings.celtic_slots = bool(options["slots"])
        self.settings.save()
        made = self.make_celtic(options)
        self.setFocus()
        return made

    def make_celtic(self, options):
        """The celtic knot on the cut and engrave layers: one undo step.

        In cut mode the background between the cords is cut away and the knot hangs on its
        frame, so it comes out in one piece; with the bands engraved the sheet stays in one
        piece and only the outlines of the bands are engraved. The knot takes the free place
        to the right of the drawing, like the kumiko panel.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        options = dict(options)
        if str(options.get("shape")) == "ring":
            size, cells = options["d"], options["crossings"]
        else:
            size, cells = (float(options["w"]), float(options["h"])), \
                          (int(options["cols"]), int(options["rows"]))
        try:
            made = celtic.knot_job(shape=str(options.get("shape", "rect")), size=size,
                                   cells=cells, kind=str(options.get("kind", "plait")),
                                   mode=str(options["mode"]), band=float(options["band"]),
                                   frame=float(options["frame"]), slots=bool(options["slots"]))
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the celtic knot",
                                     tr("The celtic knot failed: {error}"))
        b = sheet.bounds()
        dx = float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0)) if b is not None else 0.0
        dy = float(b[1]) if b is not None else 0.0
        cut = sheet.default_layer("cut") or default_layer_names("cut")[0]
        engrave = sheet.default_layer("engrave") or default_layer_names("engrave")[0]
        drawing = Drawing()
        drawing.ensure_layer(cut, "#ff0000", "cut")
        drawing.ensure_layer(engrave, "#0000ff", "engrave")
        off = np.array([dx, dy])
        for loop in made["cut"]:
            drawing.add_path(np.asarray(loop) + off, closed=True, layer=cut, filled=True, src=1)
        for band in made["engrave"]:
            for loop in band:
                drawing.add_path(np.asarray(loop) + off, closed=True, layer=engrave,
                                 filled=False, src=1)
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        n, c = len(made["cords"]), int(made.get("crossings", 0))
        if str(options["mode"]) == "engrave":
            self.hint.setText(tr("The bands of the celtic knot engraved: {n} cords, {c} "
                                 "crossings.").format(n=n, c=c))
        else:
            self.hint.setText(tr("The celtic knot cut from one sheet: {n} cords, {c} "
                                 "crossings.").format(n=n, c=c))
        return added

    # ------------------------------------------------------------ maze
    def maze_dialog(self):
        """Laser and Mill > Maze…: a maze on a grid or on a disc, cut or engraved."""
        dlg = MazeDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.maze_kind = str(options["kind"])
        self.settings.maze_w = float(options["w"])
        self.settings.maze_h = float(options["h"])
        self.settings.maze_d = float(options["d"])
        self.settings.maze_cols = int(options["cols"])
        self.settings.maze_rows = int(options["rows"])
        self.settings.maze_rings = int(options["rings"])
        self.settings.maze_sectors = int(options["sectors"])
        self.settings.maze_wall = float(options["wall"])
        self.settings.maze_frame = float(options["frame"])
        self.settings.maze_seed = int(options["seed"])
        self.settings.maze_braid = float(options["braid"])
        self.settings.maze_engrave = options["mode"] == "engrave"
        self.settings.maze_solution = bool(options["solution"])
        self.settings.save()
        made = self.make_maze(options)
        self.setFocus()
        return made

    def make_maze(self, options):
        """The maze on the cut and engrave layers, and its way out on a layer of its own.

        The walls are cut as material of their width with the corridors open between them, or
        engraved as their centre lines; the solution goes on a layer of its own so it can be
        left out of the job or burned lightly. The maze takes the free place to the right of
        the drawing, like the kumiko panel.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        kind = str(options["kind"])
        grid = kind == "grid"
        size = (float(options["w"]), float(options["h"])) if grid \
            else (float(options["d"]),)
        cells = (int(options["cols"]), int(options["rows"])) if grid else (int(options["rings"]),)
        try:
            made = maze.maze_job(kind, size, cells, seed=int(options["seed"]),
                                 braid=float(options["braid"]), mode=str(options["mode"]),
                                 wall=float(options["wall"]), frame=float(options["frame"]),
                                 sectors=int(options["sectors"]),
                                 solution=bool(options["solution"]))
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the maze", tr("The maze failed: {error}"))
        b = sheet.bounds()
        dx = float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0)) if b is not None else 0.0
        dy = float(b[1]) if b is not None else 0.0
        off = np.array([dx, dy])
        cut = sheet.default_layer("cut") or default_layer_names("cut")[0]
        engrave = sheet.default_layer("engrave") or default_layer_names("engrave")[0]
        solution = tr("Maze solution")
        drawing = Drawing()
        drawing.ensure_layer(cut, "#ff0000", "cut")
        drawing.ensure_layer(engrave, "#0000ff", "engrave")
        if made["solution"]:
            drawing.ensure_layer(solution, "#00b000", "engrave")
        for loop in made["cut"]:
            drawing.add_path(np.asarray(loop, dtype=float) + off, closed=True, layer=cut,
                             filled=True, src=1)
        for line in made["engrave"]:
            drawing.add_path(np.asarray(line, dtype=float) + off, closed=False, layer=engrave,
                             filled=False, src=1)
        for path in made["solution"]:
            drawing.add_path(np.asarray(path, dtype=float) + off, closed=False, layer=solution,
                             filled=False, src=1)
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        w, h = made["size"]
        if str(options["mode"]) == "engrave":
            line = tr("The maze engraved: {w} x {h} mm.").format(w=f"{w:g}", h=f"{h:g}")
        else:
            n = int(made["openings"])
            line = trn("The maze cut: {n} opening of its corridors open.",
                       "The maze cut: {n} openings of its corridors open.", n).format(n=n)
        if made["solution"]:
            line += " " + tr("The way out of the maze is on a layer of its own.")
        self.hint.setText(line)
        return added

    # ------------------------------------------------------------ spirograph pattern
    def spiro_dialog(self):
        """Laser and Mill > Spirograph Pattern…: a rosette or guilloché rings to engrave."""
        dlg = SpiroDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.spiro_kind = str(options["kind"])
        self.settings.spiro_fixed = int(options["R"])
        self.settings.spiro_rolling = int(options["r"])
        self.settings.spiro_pen = float(options["pen_pct"])
        self.settings.spiro_copies = int(options["copies"])
        self.settings.spiro_waves = int(options["waves"])
        self.settings.spiro_amplitude = float(options["amplitude"])
        self.settings.spiro_rings = int(options["rings"])
        self.settings.spiro_spacing = float(options["spacing"])
        self.settings.spiro_phase = float(options["phase"])
        self.settings.spiro_diameter = float(options["diameter"])
        self.settings.save()
        made = self.make_spiro(options)
        self.setFocus()
        return made

    def make_spiro(self, options):
        """The pattern on the engrave layer: one undo step.

        Every line of the pattern is engraved, and the pattern takes the free place to
        the right of the drawing, one sheet gap further on, so it stands clear of what is
        already there; on an empty worksheet it sits in the middle of the sheet in use,
        and in its own corner when there is no sheet.
        """
        self.set_mode("2d")
        sheet = self.doc.sheet
        try:
            lines = spiro_pattern(options)
        except Exception as e:                      # the generator must never crash
            return self._box_failure(e, "the spirograph pattern",
                                     tr("The spirograph pattern failed: {error}"))
        if not lines:
            self.hint.setText(tr("The spirograph pattern has no lines."))
            return None
        layer = sheet.default_layer("engrave") or default_layer_names("engrave")[0]
        radius = float(options["diameter"]) / 2.0
        b = sheet.bounds()
        if b is not None:
            at = (float(b[2]) + max(0.0, float(sheet.sheet_gap or 0.0)) + radius,
                  float(b[1]) + radius)
        elif sheet.sheet_w and sheet.sheet_h:
            at = (float(sheet.sheet_w) / 2.0, float(sheet.sheet_h) / 2.0)
        else:
            at = (radius, radius)
        off = np.array(at)
        drawing = Drawing()
        for loop in lines:
            drawing.add_path(np.asarray(loop, dtype=float) + off, closed=True, layer=layer,
                             filled=True, src=1)
        self.doc.checkpoint()
        added = sheet.merge(drawing)
        self.doc.notify()
        self.sheet_view.set_selection(added)
        self.sheet_view.zoom_extents()
        self.sheet_view._refresh_outside(announce=False)
        metres = sum(spiro.path_length(np.asarray(q, dtype=float)) for q in lines) / 1000.0
        self.hint.setText(trn("{n} line of {m} m of line added on the engrave layer.",
                              "{n} lines of {m} m of line added on the engrave layer.",
                              len(lines))
                          .format(n=len(lines), m=f"{metres:.1f}"))
        return added

    # ------------------------------------------------------------ holding tabs
    def holding_tabs_dialog(self):
        """View > Holding Tabs…: small uncut bridges that keep the parts in the sheet."""
        if not self.sheet_view.selected_paths():
            self.hint.setText(tr("Select the closed contours to tab first."))
            self.setFocus()
            return None
        dlg = HoldingTabsDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.tab_count = int(options["count"])
        self.settings.tab_width = float(options["width"])
        self.settings.tab_outer_only = bool(options["outer_only"])
        self.settings.save()
        made = self.apply_holding_tabs(options)
        self.setFocus()
        return made

    def apply_holding_tabs(self, options):
        """The tabs on the selected closed contours of the cutting layers: one undo step.

        Only the contours that are cut clean through the sheet get tabs (layer Cut, Mill
        or Drill); open lines and engravings are skipped and counted. Each contour is
        replaced by its open pieces on the same layer with the same source number, so a
        part and its tabs still move and nest together.

        With `outer_only` (the default) a hole is left without tabs: its scrap has nothing
        to hold on to and falls out on its own. Whether a contour is a hole comes from its
        nesting depth over all the closed paths of its own layer on the sheet, not only the
        selection, so a hole counts as a hole even when its outer contour is not selected.
        """
        sel = self.sheet_view.selected_paths()
        self.set_mode("2d")
        sheet = self.doc.sheet
        count, width = int(options["count"]), float(options["width"])
        outer_only = bool(options.get("outer_only", True))
        depths = {}
        if outer_only:
            by_layer = {}
            for p in sheet.paths:
                if p.closed and len(p.pts) >= 3:
                    by_layer.setdefault(p.layer, []).append(p)
            for group in by_layer.values():
                for p, d in zip(group, cam.nesting_depth(group)):
                    depths[id(p)] = d
        replacements, tabbed, too_small, skipped, holes = {}, 0, 0, 0, 0
        for p in sel:
            lay = sheet.layers.get(p.layer)
            op = getattr(lay, "op", "cut") if lay is not None else "cut"
            if not (p.closed and len(p.pts) >= 3 and op in sheet3d.THROUGH_OPS):
                skipped += 1
                continue
            if outer_only and depths.get(id(p), 0) % 2:
                holes += 1
                continue
            pieces = sheettools.holding_tabs(p.pts, count, width)
            if len(pieces) == 1 and np.array_equal(pieces[0], np.asarray(p.pts, float)):
                too_small += 1
                continue
            replacements[id(p)] = pieces
            tabbed += 1
        notes = []
        if tabbed:
            notes.append(trn("{n} contour got {k} tabs each.",
                             "{n} contours got {k} tabs each.", tabbed).format(n=tabbed, k=count))
        if holes:
            notes.append(trn("{n} hole was left without tabs.",
                             "{n} holes were left without tabs.", holes).format(n=holes))
        if skipped:
            notes.append(trn("{n} path was skipped (open or not a cutting layer).",
                             "{n} paths were skipped (open or not a cutting layer).", skipped)
                         .format(n=skipped))
        if too_small:
            notes.append(trn("{n} contour is too small for these tabs.",
                             "{n} contours are too small for these tabs.", too_small)
                         .format(n=too_small))
        if not tabbed:
            self.hint.setText(" ".join(notes))
            return None
        self.doc.checkpoint()
        live = set(replacements)
        keep, fresh = [], []
        for p in sheet.paths:
            if id(p) not in live:
                keep.append(p)
                continue
            for piece in replacements[id(p)]:
                q = VPath(np.asarray(piece, dtype=float), False, p.layer, False, p.rule,
                          p.src, {})
                keep.append(q)
                fresh.append(q)
        sheet.paths = keep
        self.doc.notify()
        self.sheet_view.set_selection(fresh)
        self.sheet_view._refresh_outside(announce=False)
        self.hint.setText(" ".join(notes))
        return fresh

    # ------------------------------------------------------------ tiling
    def split_tiles_dialog(self):
        """Laser and Mill > Split into Tiles…: a sign bigger than the bed, cut into tiles."""
        sel = [p for p in self.sheet_view.selected_paths() if p.closed and len(p.pts) >= 3]
        if not sel:
            self.hint.setText(tr("Select the closed shapes to split into tiles first."))
            self.setFocus()
            return None
        dlg = TilingDialog(self, sel)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.tiling_tile_w = float(options["w"])
        self.settings.tiling_tile_h = float(options["h"])
        self.settings.tiling_margin = float(options["margin"])
        self.settings.tiling_joint = str(options["joint"])
        self.settings.tiling_joint_size = float(options["size"])
        self.settings.tiling_fit = float(options["fit"])
        self.settings.tiling_labels = bool(options["labels"])
        self.settings.save()
        made = self.apply_split_tiles(options)
        self.setFocus()
        return made

    def apply_split_tiles(self, options):
        """The selected shapes cut into tiles that fit on the bed: one undo step.

        Every source element is tiled on its own, as the worksheet reads a drawing: its
        loops are the region with the even-odd rule, so the holes stay holes, and the
        seams get their joints from `volura.tiling`. The selected paths are replaced by
        the pieces on the layer of the element they came from, with its fill and rule,
        moved apart by 10 mm per tile in the grid so they can be seen and arranged;
        every piece gets its own source number, so it moves and nests as one part. With
        `labels` the name of the piece (A1, A2 …) is engraved 5 mm high in its middle,
        on the engrave layer. An element that already fits on one tile is left alone
        and counted in the note.
        """
        sel = [p for p in self.sheet_view.selected_paths() if p.closed and len(p.pts) >= 3]
        if not sel:
            self.hint.setText(tr("Select the closed shapes to split into tiles first."))
            return None
        self.set_mode("2d")
        sheet = self.doc.sheet
        groups: dict = {}
        for p in sel:
            groups.setdefault(int(p.src), []).append(p)
        made: dict = {}
        notes = []
        for src, paths in groups.items():
            try:
                made[src] = tiling.tile([p.pts for p in paths],
                                        float(options["w"]), float(options["h"]),
                                        joint=str(options.get("joint", "dovetail")),
                                        size=float(options.get("size", tiling.DEFAULT_SIZE)),
                                        margin=float(options.get("margin", 5.0)),
                                        fit=float(options.get("fit", 0.1)))
            except ValueError as e:
                made[src] = []
                notes.append(str(e))
        live = set()
        for src, paths in groups.items():
            if made[src]:
                live.update(id(p) for p in paths)
        if not live:
            self.hint.setText(" ".join(notes))
            return None
        self.doc.checkpoint()
        labels_on = bool(options.get("labels", True))
        engrave = sheet.default_layer("engrave") or default_layer_names("engrave")[0]
        src = next_src(sheet.paths)
        keep, fresh = [], []
        for p in sheet.paths:
            if id(p) not in live:
                keep.append(p)
                continue
            paths = groups[int(p.src)]
            if p is not paths[0]:
                continue
            for t in made[int(p.src)]:
                off = np.array([10.0 * t.col, 10.0 * t.row])
                for loop in t.loops:
                    q = VPath(np.asarray(loop, dtype=float) + off, True, p.layer, p.filled,
                              p.rule, src, {})
                    keep.append(q)
                    fresh.append(q)
                src += 1
                if labels_on:
                    for loop in self._tile_label_loops(t, off):
                        q = VPath(loop, True, engrave, True, "nonzero", src, {})
                        keep.append(q)
                        fresh.append(q)
                    src += 1
        sheet.paths = keep
        self.doc.notify()
        self.sheet_view.set_selection(fresh)
        self.sheet_view._refresh_outside(announce=False)
        n = sum(len(made[int(p.src)]) for p in sel if p is groups[int(p.src)][0])
        notes.append(trn("{n} tile of at most {w} x {h} mm.",
                         "{n} tiles of at most {w} x {h} mm.", n)
                     .format(n=n, w=f"{float(options['w']):g}",
                             h=f"{float(options['h']):g}"))
        self.hint.setText(" ".join(notes))
        return fresh

    def _tile_label_loops(self, t, off):
        """The label of one tile as loops to engrave: A1, A2 … 5 mm high, centred on
        the label point of the tile (which moved with it)."""
        loops = fonts.text_loops(t.label, height=5.0)
        if not loops:
            return []
        pts = np.vstack(loops)
        mid = (pts.min(axis=0) + pts.max(axis=0)) / 2.0
        target = np.asarray(t.point, dtype=float) + off
        return [np.ascontiguousarray(L - mid + target, dtype=float) for L in loops]

    # ------------------------------------------------------------ flat-pack joints
    def _flatpack_selection(self):
        """The panel and the line a flat-pack joint is made of: one closed shape and one
        two-point line, or nothing when the selection is anything else."""
        shapes, lines = [], []
        for p in self.sheet_view.selected_paths():
            pts = np.asarray(p.pts, dtype=float).reshape(-1, 2)
            if p.closed and len(pts) >= 3:
                shapes.append(p)
            elif not p.closed and len(pts) == 2:
                lines.append(p)
        return (shapes[0] if len(shapes) == 1 else None,
                lines[0] if len(lines) == 1 else None)

    def flatpack_ready(self) -> bool:
        """Flat-Pack Joint… works on exactly one closed shape and one two-point line."""
        shape, line = self._flatpack_selection()
        return shape is not None and line is not None

    def _flatpack_machine(self, layer):
        """(kerf, cutter diameter) of a layer: what the machine takes away along the cut.

        A laser burns a kerf and a mill leaves the radius of its cutter in the corner, and
        only the layer knows which of the two it is; the other one is zero.
        """
        lay = self.doc.sheet.layers.get(layer)
        if lay is None:
            return 0.0, 0.0
        kerf = layer_param(lay, "kerf") if lay.op in LASER_OPS else None
        tool = layer_param(lay, "tool_d") if lay.op in MILL_OPS else None
        return float(kerf or 0.0), float(tool or 0.0)

    def flatpack_dialog(self):
        """View > Flat-Pack Joint…: a shelf into a side, a leg into a top."""
        shape, line = self._flatpack_selection()
        if shape is None or line is None:
            self.hint.setText(tr("Select the closed outline of one panel and the two-point "
                                 "line where the other panel meets it."))
            self.setFocus()
            return None
        dlg = FlatPackJointDialog(self, shape, line)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.flatpack_kind = str(options["kind"])
        self.settings.flatpack_edge = str(options["edge"])
        self.settings.flatpack_t = float(options["t"])
        self.settings.flatpack_tab_w = float(options["tab_w"])
        self.settings.flatpack_count = int(options["count"])
        self.settings.flatpack_fit = float(options["fit"])
        self.settings.save()
        made = self.apply_flatpack(options)
        self.setFocus()
        return made

    def apply_flatpack(self, options):
        """The flat-pack joint of the selected panel and line: one undo step.

        The closed shape is panel A and the two-point line lies on panel B, where the
        middle of A's thickness will sit. The outline of A is replaced by its own outline
        with the tabs on it and the wedge holes in them, on the same layer and with the
        same style; the line is replaced by the slots on its own layer; the wedges of a
        wedged tenon are cut from the same sheet and go below A, on A's layer. The kerf of
        a laser layer and the cutter of a mill layer come from the layer of A, so the tabs
        and the slots come out of the machine at the size that was asked for.
        """
        shape, line = self._flatpack_selection()
        if shape is None or line is None:
            self.hint.setText(tr("Select the closed outline of one panel and the two-point "
                                 "line where the other panel meets it."))
            return None
        self.set_mode("2d")
        sheet = self.doc.sheet
        kerf, tool_d = self._flatpack_machine(shape.layer)
        outline = np.asarray(shape.pts, dtype=float)
        edge = str(options.get("edge", "") or "")
        try:
            at = (flatpack.pick_edge(outline, edge) if edge
                  else flatpack.pick_edge(outline, line=np.asarray(line.pts, dtype=float)))
            plan = flatpack.joint(outline, at, np.asarray(line.pts, dtype=float),
                                  float(options.get("t", 0.0)) or sheet.sheet_thickness
                                  or boxgen.DEFAULT_THICKNESS,
                                  kind=str(options.get("kind", "tab")),
                                  tab_w=float(options.get("tab_w", 0.0)) or None,
                                  count=int(options.get("count", 0)) or None,
                                  fit=float(options.get("fit", flatpack.FIT_DEFAULT)),
                                  kerf=kerf, tool_d=tool_d)
        except ValueError as e:                 # no room for the tabs, or no straight edge
            self.hint.setText(str(e))
            return None
        self.doc.checkpoint()
        fresh = _flatpack_paths(sheet, shape, line, plan)
        live = {id(shape), id(line)}
        sheet.paths = [p for p in sheet.paths if id(p) not in live] + fresh
        self.doc.notify()
        self.sheet_view.set_selection(fresh)
        self.sheet_view._refresh_outside(announce=False)
        note = trn("{n} tab of {w} mm and a slot for it in the other panel",
                   "{n} tabs of {w} mm and a slot for each in the other panel",
                   len(plan["tabs"]))
        note = note.format(n=len(plan["tabs"]), w=f"{plan['tab_w']:g}")
        if kerf > 0.0:
            note += ", " + tr("kerf {k} mm").format(k=f"{kerf:g}")
        elif tool_d > 0.0:
            note += ", " + tr("dogbones for a {d} mm cutter").format(d=f"{tool_d:g}")
        if plan["wedges"]:
            note += ". " + trn("{n} wedge cut from the same sheet",
                               "{n} wedges cut from the same sheet", len(plan["wedges"])) \
                .format(n=len(plan["wedges"]))
        self.hint.setText(note + ".")
        return fresh

    # ------------------------------------------------------------ stencils
    def _stencil_shapes(self):
        """The selected closed shapes: what a stencil can be made of."""
        return [p for p in self.sheet_view.selected_paths() if p.closed and len(p.pts) >= 3]

    def stencil_dialog(self):
        """View > Make Stencil…: the letters cut out, the islands of plate held by bridges."""
        sel = self._stencil_shapes()
        if not sel:
            self.hint.setText(tr("Select the closed shapes to make a stencil of first."))
            self.setFocus()
            return None
        dlg = StencilDialog(self, sel)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.stencil_bridge = float(options["bridge"])
        self.settings.stencil_count = int(options["count"])
        self.settings.stencil_angle = float(options["angle"])
        self.settings.stencil_min_island = float(options["min_island"])
        self.settings.save()
        made = self.apply_stencil(options)
        self.setFocus()
        return made

    def apply_stencil(self, options):
        """The selected closed shapes as a stencil: one undo step.

        The shape of a letter is what gets cut here and the plate is what stays, so the
        middle of an O, A, B or 8 is an island of plate that would drop out of the sheet.
        Every source element is stencilled on its own, as the worksheet reads a drawing:
        its loops are the region to cut with the even-odd rule, at every depth, and every
        hole of that region gets bridges. The new cut loops land on the layer of the
        element they came from with its source number, so the stencil still moves and nests
        as the shapes it came from.
        """
        sel = self._stencil_shapes()
        if not sel:
            self.hint.setText(tr("Select the closed shapes to make a stencil of first."))
            return None
        self.set_mode("2d")
        sheet = self.doc.sheet
        bridge = float(options.get("bridge", self.settings.stencil_bridge))
        count = int(options.get("count", self.settings.stencil_count))
        angle = float(options.get("angle", self.settings.stencil_angle))
        smallest = float(options.get("min_island", self.settings.stencil_min_island))
        groups: dict = {}
        for p in sel:
            groups.setdefault(int(p.src), []).append(p)
        try:
            made = {src: stencil.stencil_plan([p.pts for p in paths], bridge, count, angle,
                                              smallest)
                    for src, paths in groups.items()}
        except ValueError as e:                 # an island no bridge could reach
            self.hint.setText(str(e))
            return None
        held = sum(r.bridged for r in made.values())
        if not held:
            small = sum(len(r.too_small) for r in made.values())
            self.hint.setText(trn("{n} island is too small for a bridge and falls out.",
                                  "{n} islands are too small for a bridge and fall out.", small)
                              .format(n=small) if small
                              else tr("These shapes have no holes: nothing to hold."))
            return None
        self.doc.checkpoint()
        live = {id(p) for paths in groups.values() for p in paths}
        keep, fresh = [], []
        for p in sheet.paths:
            if id(p) not in live:
                keep.append(p)
                continue
            paths, report = groups[int(p.src)], made[int(p.src)]
            if p is not paths[0]:
                continue
            for loop in report.loops:
                q = VPath(np.asarray(loop, dtype=float), True, p.layer, p.filled, "nonzero",
                          p.src, {})
                keep.append(q)
                fresh.append(q)
        sheet.paths = keep
        self.doc.notify()
        self.sheet_view.set_selection(fresh)
        self.sheet_view._refresh_outside(announce=False)
        notes = [trn("{n} island got {k} bridges.", "{n} islands got {k} bridges.", held)
                 .format(n=held, k=count)]
        small = sum(len(r.too_small) for r in made.values())
        if small:
            notes.append(trn("{n} island is too small for a bridge and falls out.",
                             "{n} islands are too small for a bridge and fall out.", small)
                         .format(n=small))
        self.hint.setText(" ".join(notes))
        return fresh

    # ------------------------------------------------------------ print and cut
    def print_cut_marks_dialog(self):
        """Laser and Mill > Print and Cut > Add Registration Marks…: three marks around
        the selection, to print the artwork and cut its outline over it."""
        if not self.sheet_view.selected_paths():
            self.hint.setText(tr("Select the shapes to print first."))
            self.setFocus()
            return None
        dlg = PrintCutMarksDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.printcut_offset = float(options["offset"])
        self.settings.printcut_size = float(options["size"])
        self.settings.save()
        made = self.apply_print_cut_marks(options)
        self.setFocus()
        return made

    def apply_print_cut_marks(self, options=None):
        """The three registration marks around the selection: one undo step.

        Every mark is a filled circle with a thin cross through it, three paths on the
        "Registration marks" layer - operation "none", so no machine ever sees them -
        with one source number per mark, so the alignment step can find the marks again
        by that layer name and read their centres. Nothing else is stored: the marks are
        paths like any other, and the sheet keeps them when it is saved.
        """
        sel = self.sheet_view.selected_paths()
        if not sel:
            self.hint.setText(tr("Select the shapes to print first."))
            return None
        self.set_mode("2d")
        options = options or {}
        sheet = self.doc.sheet
        offset = float(options.get("offset", self.settings.printcut_offset))
        size = float(options.get("size", self.settings.printcut_size))
        pts = np.vstack([np.asarray(p.pts, dtype=float) for p in sel if len(p.pts)])
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        name = next((n for n in print_cut.marks_layer_names() if n in sheet.layers),
                    print_cut.marks_layer())
        layer = sheet.layers.get(name) or sheet.ensure_layer(name, "#000000", "none")
        if layer.op != "none":
            layer.op = "none"        # the marks are printed, never cut, whatever the layer did
        self.doc.checkpoint()
        src = next_src(sheet.paths)
        fresh = []
        for i, centre in enumerate(print_cut.marks((lo[0], lo[1], hi[0], hi[1]), offset,
                                                   size)):
            for loop in print_cut.mark_loops(centre, size):
                q = VPath(np.asarray(loop, dtype=float), True, layer.name, True, "nonzero",
                          src + i, {})
                sheet.paths.append(q)
                fresh.append(q)
        self.doc.notify()
        self.sheet_view.set_selection(fresh)
        self.sheet_view._refresh_outside(announce=False)
        self.hint.setText(trn("{n} registration mark added around the selection.",
                              "{n} registration marks added around the selection.", 3)
                          .format(n=3))
        return fresh

    def print_cut_design(self):
        """The three mark centres as they are on the worksheet, for the align dialog.

        The marks on the "Registration marks" layer, in the order of the dialog; when
        the sheet carries no marks yet the centres the selection would get them at are
        used, and with no selection either there is nothing to prefill.
        """
        sheet = self.doc.sheet
        groups = print_cut.marks_group_centres(sheet)
        if len(groups) >= 3:
            return print_cut.order_three([c for c, _src in groups[:3]])
        sel = self.sheet_view.selected_paths()
        if not sel:
            return None
        pts = np.vstack([np.asarray(p.pts, dtype=float) for p in sel if len(p.pts)])
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        return print_cut.marks((lo[0], lo[1], hi[0], hi[1]),
                               float(self.settings.printcut_offset),
                               float(self.settings.printcut_size))

    def align_marks_dialog(self):
        """Laser and Mill > Print and Cut > Align to the Marks…: the cut paths onto the
        print, from the mark positions measured on the machine."""
        design = self.print_cut_design()
        if design is None:
            self.hint.setText(tr("Add the registration marks first "
                                 "(Print and Cut > Add Registration Marks…)."))
            self.setFocus()
            return None
        dlg = AlignMarksDialog(self, design)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        try:
            m, info = dlg.matrix()
        except ValueError as e:
            self.hint.setText(str(e))
            return None
        marks_names = print_cut.marks_layer_names()
        # the marks are the reference the cut is laid on: never part of what moves,
        # also not when they happen to be selected
        sel = [p for p in self.sheet_view.selected_paths() if p.layer not in marks_names]
        paths = sel or [p for p in self.doc.sheet.paths if p.layer not in marks_names]
        if not paths:
            self.hint.setText(tr("There are no paths to align: the sheet carries nothing "
                                 "but the marks."))
            return None
        self.sheet_view.edit(lambda: self.sheet_view.transform_paths(paths, m))
        notes = [dlg.result.text()]
        notes.extend(print_cut.warnings(info))
        self.hint.setText(" ".join(notes))
        self.setFocus()
        return m

    #: dots per inch of the print-and-cut PDF: fine enough for a sticker
    PDF_DPI = 600

    def write_print_cut_pdf(self, path, page="a4"):
        """The artwork and the registration marks as a 1:1 PDF, in millimetres.

        What goes on the paper is what :func:`volura.print_cut.printable` says: the
        filled shapes in the colour of their layer and the marks in black, on visible
        layers; a cut path without a fill stays out, the laser cuts what the printer
        does not print. The drawing lies centred on the page at its true size, or the
        page is cut to the drawing with "fit". Returns how many paths were written.
        """
        sheet = self.doc.sheet
        bounds = print_cut.print_bounds(sheet)
        if bounds is None:
            raise ValueError(tr("There is nothing to print: draw a filled shape first."))
        if not print_cut.fits(page, bounds):
            raise ValueError(tr("The drawing is too big for the page: choose a bigger "
                                "page, or 'Fit the drawing'."))
        pw, ph = print_cut.page_dims(page, bounds)
        writer = QPdfWriter(path)
        # Portrait keeps the size as it is, also when the drawing is wider than tall;
        # Landscape would swap the two numbers.
        size = QPageSize(QSizeF(pw, ph), QPageSize.Unit.Millimeter, "Volura",
                         QPageSize.SizeMatchPolicy.ExactMatch)
        writer.setPageLayout(QPageLayout(size, QPageLayout.Orientation.Portrait,
                                         QMarginsF(0, 0, 0, 0), QPageLayout.Unit.Millimeter))
        writer.setResolution(self.PDF_DPI)
        painter = QPainter(writer)
        try:
            k = self.PDF_DPI / 25.4
            painter.scale(k, k)
            painter.setRenderHint(QPainter.Antialiasing)
            pen = QPen()
            pen.setStyle(Qt.PenStyle.NoPen)
            painter.setPen(pen)
            lo_x, lo_y = bounds[0], bounds[1]
            left = 0.5 * (pw - (bounds[2] - lo_x))
            bottom = 0.5 * (ph - (bounds[3] - lo_y))
            # the loops of one shape (same layer, same source) are filled together, so
            # the inside of an O or the hole of a ring stays paper
            groups: dict = {}
            for p in print_cut.printable(sheet):
                groups.setdefault((p.layer, int(p.src)), []).append(p)
            for (layer, _src), group in groups.items():
                color = QColor("#000000")
                if layer not in print_cut.marks_layer_names():
                    color = QColor(sheet.layers[layer].color if layer
                                   in sheet.layers else "#000000")
                    if not color.isValid():
                        color = QColor("#000000")
                shape = QPainterPath()
                shape.setFillRule(Qt.FillRule.OddEvenFill if group[0].rule == "evenodd"
                                  else Qt.FillRule.WindingFill)
                for q in group:
                    shape.addPolygon(QPolygonF([QPointF(left + float(x) - lo_x,
                                                        ph - bottom - (float(y) - lo_y))
                                                for x, y in q.pts]))
                    shape.closeSubpath()
                painter.setBrush(QBrush(color))
                painter.drawPath(shape)
        finally:
            painter.end()
        return len(print_cut.printable(sheet))

    # ------------------------------------------------------------ rubber stamps
    def stamp_dialog(self):
        """Laser and Mill > Rubber Stamp…: the selected shapes as a stamp the laser burns."""
        sel = self._closed_selection()
        if not sel:
            self.hint.setText(tr("Select the closed shapes to make a stamp of first."))
            self.setFocus()
            return None
        dlg = RubberStampDialog(self, sel)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.stamp_margin = float(options["margin"])
        self.settings.stamp_shape = str(options["shape"])
        self.settings.stamp_radius = float(options["radius"])
        self.settings.stamp_mirror = bool(options["mirror"])
        self.settings.stamp_shoulder = float(options["shoulder"])
        self.settings.stamp_steps = int(options["steps"])
        self.settings.stamp_power = int(options["power"])
        self.settings.save()
        made = self.apply_stamp(options)
        self.setFocus()
        return made

    #: from this many points on, the stamp is made off the GUI thread
    BACKGROUND_STAMP_POINTS = 2000

    def apply_stamp(self, options):
        """The selected closed shapes as a rubber stamp: one undo step.

        The letters stand and everything around them is burnt away, so the stamp is four
        parts: the outline to cut, the background to burn at full depth, the rings of the
        shoulder and - not on the worksheet at all - the letters themselves. Every part is a
        region of its own and gets a source number of its own, so the background with its
        holes stays one filled shape and the rings stay apart from each other; the background
        burns on "Stamp background" and every ring on a layer of its own, "Stamp shoulder 1"
        up, with the power falling towards the letters so the shoulder is a slope.

        The shapes the stamp is made of stay as they are: the stamp stands to the right of
        them, so both can still be seen and moved. The layers are made when they are not
        there yet and reused when they are, and the power of a layer follows the dialog, also
        on a layer that was already there.

        A shape from an import easily has tens of thousands of points, so from
        `BACKGROUND_STAMP_POINTS` on the stamp is made in the background, like the inlay of
        the same selection.
        """
        sel = self._closed_selection()
        if not sel:
            self.hint.setText(tr("Select the closed shapes to make a stamp of first."))
            return None
        self.set_mode("2d")
        sheet = self.doc.sheet
        power = float(options.get("power", self.settings.stamp_power))
        loops = [np.asarray(p.pts, dtype=float) for p in sel]
        margin = float(options.get("margin", self.settings.stamp_margin))
        shoulder_w = float(options.get("shoulder", self.settings.stamp_shoulder))
        steps = int(options.get("steps", self.settings.stamp_steps))
        mirror_it = bool(options.get("mirror", self.settings.stamp_mirror))
        shape = str(options.get("shape", self.settings.stamp_shape))
        radius = float(options.get("radius", self.settings.stamp_radius))

        def work(report):
            return stamp.stamp(loops, margin=margin, shoulder_w=shoulder_w, steps=steps,
                               mirror_it=mirror_it, shape=shape, radius=radius)

        if sum(len(p.pts) for p in sel) >= self.BACKGROUND_STAMP_POINTS:
            job = background.run(self, work, text=tr("Making the stamp…"), wait=True)
            if job.was_cancelled:
                self.hint.setText(tr("Making the stamp was cancelled."))
                return None
            if job.error is not None:
                return self._stamp_failure(job.error)
            made = job.result
        else:
            try:
                made = work(lambda *args: None)
            except Exception as e:                  # the shape must never crash the window
                return self._stamp_failure(e)
        self.doc.checkpoint()
        rings = stamp.ring_powers(power, len(made["shoulder"]))
        back = self.stamp_layer(tr("Stamp background"), STAMP_BACK_COLOR, power)
        parts = [(made["background"], back.name)]
        left = [(ring, rings[k - 1]) for k, ring in enumerate(made["shoulder"], 1) if ring]
        for n, (ring, ring_power) in enumerate(left, 1):
            name = self.stamp_layer(tr("Stamp shoulder {n}").format(n=n), STAMP_RING_COLOR,
                                    ring_power).name
            parts.append((ring, name))
        parts.append((made["outline"], self.stamp_cut_layer(sheet, sel)))
        shift = _stamp_shift(made, sel)
        src = next_src(sheet.paths)
        keep, fresh = list(sheet.paths), []
        for group, layer in parts:
            for loop in group:
                q = VPath(np.asarray(loop, dtype=float) + shift, True, layer, True, "nonzero",
                          src, {})
                keep.append(q)
                fresh.append(q)
            src += 1
        sheet.paths = keep
        self.doc.notify()
        self.sheet_view.set_selection(fresh)
        self.sheet_view._refresh_outside(announce=False)
        notes = [tr("Stamp made to the right of the selection.")]
        if bool(options.get("mirror", self.settings.stamp_mirror)):
            notes.append(tr("The letters are mirrored, so the stamp prints the right way round."))
        if left:
            notes.append(tr("The background burns at {power:g}% and the shoulder steps down to "
                            "{low:g}%.").format(power=power, low=min(p for _, p in left)))
        self.hint.setText(" ".join(notes))
        return fresh

    def _stamp_failure(self, error):
        """A stamp that could not be made: the reason in the status bar, never a crash."""
        if isinstance(error, ValueError):
            self.hint.setText(str(error))
        else:
            errors.log_exception(note=f"the stamp: {error}")
            self.hint.setText(tr("The stamp failed: {error}").format(error=error))
        return None

    def stamp_layer(self, name, color, power):
        """The layer a part of a stamp burns on: made when it is not there yet, reused when it
        is. The power follows the dialog, also on a layer that was already there."""
        sheet = self.doc.sheet
        layer = sheet.layers.get(name)
        if layer is None:
            layer = sheet.ensure_layer(name, color, "raster")
        layer.op = "raster"
        layer.params.update({"power": round(float(power), 3)})
        return layer

    def stamp_cut_layer(self, sheet, sel):
        """The layer the outline of a stamp is cut on: the layer that cuts here, or the layer
        of the shapes the stamp is made of when the worksheet has none."""
        return (sheet.default_layer("cut") or sheet.default_layer("mill_outside")
                or sel[0].layer)

    # ------------------------------------------------------------ edge-lit signs
    def edge_lit_dialog(self):
        """Laser and Mill > Edge-Lit Sign…: the artwork engraved in acrylic, in a base for
        an LED strip."""
        sel = self._closed_selection()
        if not sel:
            self.hint.setText(tr("Select the closed shapes to make a sign of first."))
            self.setFocus()
            return None
        dlg = EdgeLitDialog(self, sel)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.edgelit_margin = float(options["margin"])
        self.settings.edgelit_shape = str(options["shape"])
        self.settings.edgelit_radius = float(options["radius"])
        self.settings.edgelit_mirror = bool(options["mirror"])
        self.settings.edgelit_acrylic = float(options["acrylic"])
        self.settings.edgelit_sheet = float(options["sheet"])
        self.settings.edgelit_led_w = float(options["led_w"])
        self.settings.edgelit_led_h = float(options["led_h"])
        self.settings.edgelit_cable = float(options["cable_d"])
        self.settings.save()
        made = self.apply_edge_lit(options)
        self.setFocus()
        return made

    def _edge_lit_layer(self, name, color, op):
        """The layer a part of the sign goes on: made when it is not there yet, reused when
        it is, so a second sign of the same worksheet lands on the same layers."""
        sheet = self.doc.sheet
        layer = sheet.layers.get(name)
        if layer is None:
            layer = sheet.ensure_layer(name, color, op)
        else:
            layer.op = op
        return layer

    def apply_edge_lit(self, options):
        """The selected closed shapes as an edge-lit sign: one undo step.

        The panel goes on the layer "Acrylic" as a cut, the engraving on "Acrylic
        engraving" and the layers of the base on the cutting layer of the worksheet; both
        new layers are made when they are not there yet and reused when they are. Everything
        lands to the right of the selection, `edge_lit.GAP` millimetres clear of it, and
        the selection itself stays as it is.
        """
        sel = self._closed_selection()
        if not sel:
            self.hint.setText(tr("Select the closed shapes to make a sign of first."))
            return None
        self.set_mode("2d")
        sheet = self.doc.sheet
        o = {"margin": self.settings.edgelit_margin, "shape": self.settings.edgelit_shape,
             "radius": self.settings.edgelit_radius, "mirror": self.settings.edgelit_mirror,
             "acrylic": self.settings.edgelit_acrylic, "sheet": self.settings.edgelit_sheet,
             "led_w": self.settings.edgelit_led_w, "led_h": self.settings.edgelit_led_h,
             "cable_d": self.settings.edgelit_cable}
        o.update({k: v for k, v in (options or {}).items() if k in o})
        want = {"margin": float(o["margin"]), "shape": str(o["shape"]),
                "radius": float(o["radius"]), "mirror": bool(o["mirror"]),
                "acrylic": float(o["acrylic"]), "sheet": float(o["sheet"]),
                "led_w": float(o["led_w"]), "led_h": float(o["led_h"]),
                "cable_d": float(o["cable_d"])}
        try:
            made = edge_lit.edge_lit([p.pts for p in sel], **want)
        except ValueError as e:                 # a sign that cannot be made: say so
            self.hint.setText(str(e))
            return None
        acrylic = self._edge_lit_layer(tr("Acrylic"), "#00a0e0", "cut")
        engraving = self._edge_lit_layer(tr("Acrylic engraving"), "#0000ff", "engrave")
        cut = sheet.default_layer("cut") or sheet.ensure_layer(tr("Cut"), "#ff0000", "cut").name
        groups = [(made["panel"]["outline"], acrylic.name),
                  (made["panel"]["engrave"], engraving.name)]
        groups += [(layer["cut"], cut) for layer in made["base"]]
        whole = np.vstack([np.asarray(q, dtype=float) for loops, _name in groups for q in loops])
        mine = np.vstack([p.pts for p in sel])
        shift = np.array([float(mine[:, 0].max()) + edge_lit.GAP - float(whole[:, 0].min()), 0.0])
        self.doc.checkpoint()
        keep = list(sheet.paths)
        fresh = []
        src = next_src(sheet.paths)
        for number, (loops, name) in enumerate(groups):
            for q in loops:
                p = VPath(np.ascontiguousarray(np.asarray(q, dtype=float) + shift), True, name,
                          True, "nonzero", src + number, {})
                keep.append(p)
                fresh.append(p)
        sheet.paths = keep
        self.doc.notify()
        self.sheet_view.set_selection(fresh)
        self.sheet_view._refresh_outside(announce=False)
        size = made["size"]
        self.hint.setText(tr("Edge-lit sign made: panel {w} x {h} mm, base {l} x {d} x {s} mm "
                             "on {n} layers.").format(
                                 w=f"{round(size['panel_w'], 1):g}",
                                 h=f"{round(size['panel_h'], 1):g}",
                                 l=f"{round(size['base_l'], 1):g}",
                                 d=f"{round(size['base_d'], 1):g}",
                                 s=f"{round(size['base_h'], 1):g}", n=len(made["base"])))
        return fresh

    # ------------------------------------------------------------ round corners
    def round_corners_dialog(self):
        """View > Round Corners…: a radius in the sharp corners of the selected paths."""
        if not self.sheet_view.selected_paths():
            self.hint.setText(tr("Select the paths to round first."))
            self.setFocus()
            return None
        dlg = RoundCornersDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.corner_radius = float(options["radius"])
        self.settings.save()
        made = self.apply_round_corners(options)
        self.setFocus()
        return made

    #: from this many points on, the corners are rounded off the GUI thread
    BACKGROUND_ROUND_POINTS = 2000

    # ------------------------------------------------------------ dogbone corners
    def dogbone_corners_dialog(self):
        """View > Dogbone Corners…: a relief in every inside corner the mill cannot reach."""
        if not self.sheet_view.selected_paths():
            self.hint.setText(tr("Select the closed contours for the dogbones first."))
            self.setFocus()
            return None
        dlg = DogboneCornersDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.dogbone_tool_d = float(options["tool_d"])
        self.settings.save()
        made = self.apply_dogbone_corners(options)
        self.setFocus()
        return made

    #: from this many points on, the reliefs are cut off the GUI thread
    BACKGROUND_DOGBONE_POINTS = 2000

    # ------------------------------------------------------------ inlay work
    def inlay_dialog(self):
        """View > Make Inlay…: a pocket for a shape and the plug that fits it."""
        if not self._closed_selection():
            self.hint.setText(tr("Select the closed contours to make an inlay of first."))
            self.setFocus()
            return None
        dlg = InlayDialog(self)
        if dlg.exec() != QDialog.Accepted:
            self.setFocus()
            return None
        options = dlg.options()
        self.settings.inlay_tool_d = float(options["tool_d"])
        self.settings.inlay_gap = float(options["gap"])
        self.settings.inlay_depth = float(options["depth"])
        self.settings.save()
        made = self.apply_inlay(options)
        self.setFocus()
        return made

    def _closed_selection(self):
        """The selected closed contours: what an inlay or an edge-lit sign is made of."""
        return [p for p in self.sheet_view.selected_paths() if p.closed and len(p.pts) >= 3]

    def update_inlay_action(self):
        """"Make Inlay…" only works on a closed contour, so it is only reachable then."""
        action = getattr(self, "a_make_inlay", None)
        if action is not None:
            action.setEnabled(bool(self._closed_selection()))

    def inlay_layer(self, name, color, op, tool_d, depth):
        """The layer an inlay goes on: made when it is not there yet, reused when it is.

        The settings of the layer follow the dialog, also when the layer was already there:
        the export takes the cutter and the depth from the layer, and they must be the ones
        the pocket and the plug were made with.
        """
        sheet = self.doc.sheet
        layer = sheet.layers.get(name)
        if layer is None:
            layer = sheet.ensure_layer(name, color, op)
        layer.op = op
        layer.params.update({"tool_d": round(float(tool_d), 6),
                             "depth": round(float(depth), 6)})
        return layer

    #: from this many points on, the inlay is made off the GUI thread
    BACKGROUND_INLAY_POINTS = 2000

    def apply_inlay(self, options):
        """The pocket and the plug of the selected closed contours: one undo step.

        The selection is one shape: its closed contours together are the outline the pocket
        and the plug are made of (a contour inside another is a hole in it). They are
        replaced by the profile F on the layer "Inlay pocket" (a pocket with the cutter and
        the depth of the dialog) and by the mirrored plug on the layer "Inlay plug" (an
        outside contour, half a millimetre deeper than the pocket, so the plug stands proud
        of the board and can be sanded flush). Both layers are made when they are not there
        yet and reused when they are.

        A contour from an import easily has tens of thousands of points, so from
        `BACKGROUND_INLAY_POINTS` on the inlay is made in the background, like the dogbones
        of the same selection.
        """
        sel = self._closed_selection()
        self.set_mode("2d")
        if not sel:
            self.hint.setText(tr("Select the closed contours to make an inlay of first."))
            return None
        sheet = self.doc.sheet
        tool_d = float(options["tool_d"])
        gap = float(options["gap"])
        depth = float(options["depth"])
        loops = [np.asarray(p.pts, dtype=float) for p in sel]

        def work(report):
            return inlay.inlay(loops, tool_d, gap=gap, depth=depth)

        if sum(len(p.pts) for p in sel) >= self.BACKGROUND_INLAY_POINTS:
            job = background.run(self, work, text=tr("Making the inlay…"), wait=True)
            if job.was_cancelled:
                self.hint.setText(tr("Making the inlay was cancelled."))
                return None
            if job.error is not None:
                return self._inlay_failure(job.error)
            made = job.result
        else:
            try:
                made = work(lambda *args: None)
            except Exception as e:                  # the shape must never crash the window
                return self._inlay_failure(e)
        self.doc.checkpoint()
        live = {id(p) for p in sel}
        pocket = self.inlay_layer(tr("Inlay pocket"), "#8000ff", "pocket", tool_d, depth)
        plug = self.inlay_layer(tr("Inlay plug"), "#ff0080", "mill_outside", tool_d,
                                depth + inlay.PLUG_STAND)
        src = int(sel[0].src)
        plug_src = next_src(sheet.paths)      # above every number that is on the sheet now
        keep, fresh = [], []
        for p in sheet.paths:
            if id(p) not in live:
                keep.append(p)
        for loop, layer, number in ([(q, pocket.name, src) for q in made["pocket"]] +
                                    [(q, plug.name, plug_src) for q in made["plug"]]):
            q = VPath(np.asarray(loop, dtype=float), True, layer, True, "nonzero", number, {})
            keep.append(q)
            fresh.append(q)
        sheet.paths = keep
        self.doc.notify()
        self.sheet_view.set_selection(fresh)
        self.sheet_view._refresh_outside(announce=False)
        self.hint.setText(tr("Inlay made: the pocket is {depth} mm deep, the plug stands "
                             "{stand} mm proud and the cutter rounds {lost} mm² of the shape "
                             "away.").format(depth=f"{depth:g}", stand=f"{inlay.PLUG_STAND:g}",
                                             lost=f"{made['lost_area']:.1f}"))
        return fresh

    def _inlay_failure(self, error):
        """An inlay that could not be made: the reason in the status bar, never a crash."""
        if isinstance(error, ValueError):
            self.hint.setText(str(error))
        else:
            errors.log_exception(note=f"the inlay: {error}")
            self.hint.setText(tr("The inlay failed: {error}").format(error=error))
        return None

    # ------------------------------------------------------------ 3D and worksheet together
    def _laser_layers(self):
        """The layers of the worksheet that have an operation (not the guides)."""
        return [(n, lay) for n, lay in self.doc.sheet.layers.items()
                if lay.op != "none" and not lay.locked]

    def _add_laser_menu(self, menu):
        """Right click in 3D: "Laser / Mill" with a line per layer of the worksheet."""
        sm = menu.addMenu(icon("to_laser"), tr("Laser / Mill"))
        face = getattr(self, "_context_face", None)
        for name, lay in self._laser_layers():
            a = sm.addAction(swatch(lay.color or "#000000", 14),
                             f"{name}   —   {OP_LABELS.get(lay.op, lay.op)}")
            a.triggered.connect(lambda checked=False, n=name, f=face:
                                self.send_selection_to_sheet(n, f))
        return sm

    def _face_plate_thickness(self, faces):
        """The sheet thickness for horizontal faces in a group: the height of that group."""
        groups = []
        for c, i in faces:
            g = next((g for g in self.doc.groups if g.id == c), None)
            if g is None or abs(g.ents.F[i].normal[2]) < 0.999:
                return None
            groups.append(g)
        return sheet3d.solid_thickness(groups)

    def _place_beside_sheet(self, drawing):
        """Move a new drawing to the right of the worksheet's content (or into the corner
        of the sheet when it is still empty), so nothing overlaps."""
        pts = [p.pts for p in drawing.paths if len(p.pts)]
        if not pts:
            return
        P = np.vstack(pts)
        lo = P.min(axis=0)
        sheet = self.doc.sheet
        have = [p.pts for p in sheet.paths if len(p.pts)]
        if have:
            Q = np.vstack(have)
            target = np.array([Q[:, 0].max() + float(sheet.sheet_gap) + 5.0, Q[:, 1].min()])
        else:
            m = float(sheet.sheet_margin) if sheet.sheet_w else 0.0
            target = np.array([m, m])
        shift = target - lo
        for p in drawing.paths:
            p.pts = np.ascontiguousarray(p.pts + shift)

    # ------------------------------------------------------------ the live links
    def _link_ents(self, link):
        """The geometry a link reads in 3D: the group, or the loose geometry for ROOT."""
        gid = int(link.group)
        if gid == ROOT:
            return self.doc.root
        g = self.doc.group(gid)
        return g.ents if g else None

    def _link_sheet_loops(self, src):
        """The closed paths of one source element on the worksheet, in link order."""
        loops = [p.pts for p in self.doc.sheet.paths
                 if int(p.src) == int(src) and p.closed and len(p.pts) >= 3]
        return linking.sorted_loops(loops)

    @staticmethod
    def _shape_matches(a, b) -> bool:
        """Whether the outline of a source element on the sheet is the shape of a part.

        The rigid comparison of `same_shape` first; when the two were cut up differently
        (a plate read by `plate_of`, the sheet by a projection) the areas of the loops say
        the same thing, so a part is still recognised as the shape that went to the sheet.
        """
        if linking.same_shape(a, b):
            return True
        aa = sorted(abs(polygon_area(l)) for l in a)
        bb = sorted(abs(polygon_area(l)) for l in b)
        return bool(aa) and len(aa) == len(bb) and all(
            abs(x - y) <= 1e-3 * max(1.0, y) for x, y in zip(aa, bb))

    def _link_sent_to_sheet(self, added, groups, faces):
        """Live links for the outlines that just went to the worksheet.

        Every source element that came from a selected part or face is matched back to it
        by shape, so the link knows which group and which `src` it joins. A plate becomes a
        "plate" link (its shape may also travel back); a face, and a group that is not a
        plate, becomes a "face" link that only carries the shape from 3D to the sheet.
        """
        by_src: dict = {}
        for p in added:
            by_src.setdefault(int(p.src), []).append(p.pts)
        srcs = {s: linking.sorted_loops(l) for s, l in by_src.items()}
        candidates = []
        solids: dict = {}
        for ctx, fid in faces:
            ents = self.doc.ents(ctx)
            if ents is None or fid not in ents.F:
                continue
            F = ents.F[fid]
            frame = linking.face_frame(F.normal, ents.V[F.loops[0][0]])
            shape = linking.sorted_loops([linking.to_plane([ents.V[v] for v in loop], frame)
                                          for loop in F.loops])
            if not shape:
                continue
            if int(ctx) not in solids:
                solids[int(ctx)] = ents.to_manifold()
            region = linking.face_region(solids[int(ctx)], frame, ref=shape[0])
            candidates.append({"group": int(ctx), "kind": "face",
                               "shape": linking.sorted_loops(region or shape),
                               "thickness": None, "frame": linking.frame_to_list(frame),
                               "face": True})
        if not candidates:
            for g in groups:
                m = g.ents.to_manifold()
                if m is None or m.is_empty():
                    continue
                pl = linking.plate_of(m)
                if pl is not None:
                    candidates.append({"group": int(g.id), "kind": "plate",
                                       "shape": linking.sorted_loops(pl["loops"]),
                                       "thickness": float(pl["thickness"]), "frame": None})
                    continue
                bb = g.bbox()
                if bb is None:
                    continue
                frame = linking.face_frame((0.0, 0.0, 1.0), 0.5 * (bb[0] + bb[1]))
                shape = linking.face_shape(m, frame)
                if shape:
                    candidates.append({"group": int(g.id), "kind": "face",
                                       "shape": linking.sorted_loops(shape), "thickness": None,
                                       "frame": linking.frame_to_list(frame)})
        used = set()
        for src, loops in srcs.items():
            for i, cand in enumerate(candidates):
                if i in used or not self._shape_matches(loops, cand["shape"]):
                    continue
                used.add(i)
                place = None
                if cand.get("face"):
                    place = self._face_sheet_place(linking.frame_of(cand["frame"]),
                                                   cand["shape"], loops)
                self.doc.links.append(linking.Link(src=src, group=cand["group"],
                                                   kind=cand["kind"], shape=cand["shape"],
                                                   thickness=cand["thickness"],
                                                   frame=cand["frame"], place=place))
                break

    @staticmethod
    def _face_sheet_place(frame, shape, sheet_loops):
        """The map from the plane of a face link to where that face went on the worksheet.

        `vector_export.drawing_from_faces` lays a face flat in the axes of
        `vector_export.plane_frame` and the link reads it in those of `linking.face_frame`;
        both are the same plane, so the turn between them is exact, and the outline on the
        sheet says the rest. A rectangle fits itself four ways, and only this map knows
        which edge of the sheet is which edge of the wall.
        """
        if frame is None or not len(shape) or not len(sheet_loops):
            return None
        _o, u, v, n = frame
        _n, us, vs = vector_export.plane_frame(n)
        M = np.eye(3)
        M[:2, :2] = [[us @ u, us @ v], [vs @ u, vs @ v]]
        q = np.asarray(shape[0], dtype=float).reshape(-1, 2) @ M[:2, :2].T
        s = np.asarray(sheet_loops[0], dtype=float).reshape(-1, 2)
        M[:2, 2] = 0.5 * (s.min(axis=0) + s.max(axis=0)) - 0.5 * (q.min(axis=0) + q.max(axis=0))
        return M

    def _link_parts_to_sheet(self, groups, plates):
        """A "plate" link for every part that came from the worksheet into the model."""
        for g, (_name, man, src) in zip(groups, plates):
            pl = linking.plate_of(man)
            if pl is None:
                continue
            self.doc.links.append(linking.Link(src=int(src), group=int(g.id), kind="plate",
                                               shape=linking.sorted_loops(pl["loops"]),
                                               thickness=float(pl["thickness"]), frame=None))

    def _face_link_frame(self, link, ents):
        """The plane of the face a link means once the solid moved or turned.

        `link.frame` is a plane in world coordinates, and after a rotation another face
        often lies in it: the 40 x 20 top of a box takes the place of the 20 x 10 side
        that went to the worksheet. The shape of the link says which face it is, so every
        face of the group is measured in its own plane and the one that is still that
        shape wins. None when no face is: the linked face itself changed, and the plane
        the link remembers is the best there is.
        """
        for F in ents.F.values():
            if not F.loops or not F.loops[0]:
                continue
            frame = linking.face_frame(F.normal, ents.V[F.loops[0][0]])
            loops = linking.sorted_loops([linking.to_plane([ents.V[v] for v in loop], frame)
                                          for loop in F.loops if len(loop) >= 3])
            if loops and linking.same_shape(link.shape, loops):
                return frame
        return None

    @staticmethod
    def _link_placement(shape, loops) -> np.ndarray:
        """Where `loops` lie, read from the shape a link last synced.

        `linking.placement` for the whole shape, when it really fits; when the loops no
        longer match it as a whole - a grille that got more holes, or one that went, or a
        grille of equal holes that `linking.fit_rigid` pairs up in another order once the
        shape moved - the outline is still the outline, and that alone says where the shape
        is, so the sheet keeps its place and the plate keeps its own. Nothing to fit at all,
        not even the outlines, is a shape that was really cut up differently - a notch in the
        edge, a corner that is gone - and then the middle of the old shape is where the new
        one belongs.
        """
        fit = linking.fit_rigid(shape, loops)
        if fit is not None and fit[1] > PLACEMENT_FIT:
            fit = None
        if fit is None and len(shape) and len(loops):
            fit = linking.fit_rigid([shape[0]], [loops[0]])
        if fit is not None:
            return fit[0]
        a = np.asarray(shape[0], dtype=float).reshape(-1, 2) if len(shape) else np.zeros((0, 2))
        b = np.asarray(loops[0], dtype=float).reshape(-1, 2) if len(loops) else np.zeros((0, 2))
        if len(a) < 3 or len(b) < 3:
            return np.eye(3)
        M = np.eye(3)
        M[:2, 2] = 0.5 * (b.min(axis=0) + b.max(axis=0)) - 0.5 * (a.min(axis=0) + a.max(axis=0))
        return M

    @staticmethod
    def _link_model_loops(link, loops) -> list:
        """The loops the model gives, in the order the link has them, so equal holes pair up.

        `fit_rigid` compares loop by loop, and the equal holes of a grille come back from
        the model in the order the contours were found, which is rarely the order the
        worksheet has them in; the same shape read in another order looks like a shape
        that moved. A loop the link does not know joins the rest by size.
        """
        left, out = list(loops), []
        for ref in link.shape:
            i = linking.find_loop(ref, left)
            if i >= 0:
                out.append(left.pop(i))
        return out + linking.sorted_loops(left)

    def _link_face_shape(self, link, man, ents) -> list:
        """What the model says the linked face is now, in the plane of the link.

        `linking.face_region` reads that plane and gives the face as it is: with the
        pockets and blind holes in it, the notch in its edge and the corner that was cut
        off, which the silhouette of `linking.face_shape` never saw. Nothing flat in that
        plane means the solid moved or turned, so the shape of the link looks for its face
        again and the plane follows with it. A face that is no longer flat anywhere gives
        the projection along its normal, the last thing the model still has to say.

        The loops come back in the order of the link (see `_link_model_loops`), so the
        holes of a grille are compared with the same holes and not with their neighbours.
        """
        plane = linking.frame_of(link.frame)
        ref = link.shape[0] if len(link.shape) else None
        loops = linking.face_region(man, plane, ref=ref)
        if not loops:
            found = self._face_link_frame(link, ents)
            if found is not None:
                if ref is not None:
                    ref = linking.to_plane(linking.from_plane(ref, plane), found)
                link.frame = linking.frame_to_list(found)
                plane = found
                loops = linking.face_region(man, plane, ref=ref)
        if not loops:
            loops = linking.face_shape(man, plane)
        return self._link_model_loops(link, linking.sorted_loops(loops or []))

    def _link_plate_from_sheet(self, link, sheet_loops, plate) -> None:
        """The plate of `link` rebuilt from the loops on the worksheet, where it stands in 3D."""
        new = linking.place(linking.place(sheet_loops,
                                          linking.invert(self._link_placement(link.shape,
                                                                              sheet_loops))),
                            self._link_placement(link.shape, linking.sorted_loops(plate["loops"])))
        solid = linking.plate_solid(new, plate["frame"],
                                    link.thickness if link.thickness else plate["thickness"])
        g = self.doc.group(int(link.group))
        if g is not None:
            g.ents = Entities.from_manifold(solid)
        link.shape = linking.sorted_loops(new)

    #: from this many holes on, the wall of a linked face is cut off the GUI thread
    BACKGROUND_FACE_HOLES = 8

    def _link_face_holes(self, link, sheet_loops):
        """What a linked face on the worksheet did: (loops, outline, new, gone) or None.

        The loops of the sheet are put back where the shape of the link lies, so what is
        drawn on the worksheet lies in the plane of the face. An outline that changed is
        put back by the corners that stayed (`linking.outline_place`), or else by
        `linking.outline_fit`; `outline` is then the (removed, added) pieces of
        `linking.outline_diff`, False when the new outline does not overlap the old one at
        all, and None when the outline is the same. `linking.find_hole` pairs the inner
        loops of both sides: a sheet hole without partner is new, a hole the link
        remembers without partner on the sheet is gone. None when there is nothing to
        compare.
        """
        if not len(sheet_loops) or not len(link.shape):
            return None
        outline, M = None, None
        if linking.shape_changed([sheet_loops[0]], [link.shape[0]]):
            M = linking.outline_place(link.shape[0], sheet_loops[0], link.place)
            if M is None:
                M = self._link_placement(link.shape, sheet_loops)
                moved = linking.place([sheet_loops[0]], linking.invert(M))[0]
                M = M @ linking.invert(linking.outline_fit(link.shape[0], moved))
            loops = linking.place(sheet_loops, linking.invert(M))
            outline = linking.outline_diff(link.shape[0], loops[0])
            if outline is None:
                return loops, False, [], []
            if not outline[0] and not outline[1]:
                outline = None
        else:
            M = self._link_sheet_map(link, sheet_loops)
            loops = linking.place(sheet_loops, linking.invert(M))
        left = list(link.shape[1:])
        new = []
        for h in loops[1:]:
            i = linking.find_hole(h, left)
            if i < 0:
                new.append(h)
            else:
                del left[i]
        if M is not None:
            link.place = M
        return loops, outline, new, left

    def _link_face_from_sheet(self, link, loops, outline, new, gone) -> bool:
        """What was drawn on the worksheet carried into the model; False when it failed.

        The solid is read in the plane of the link. A changed outline goes first: what the
        face lost is cut out of the wall under it and what it gained is built on, as deep
        as the wall beside it. Then every new hole goes through the wall under the face and
        every hole that went is filled with plastic as deep as the wall around it. The
        loops of the sheet become the shape of the link, so the next sync sees the model
        and the worksheet agree again.
        """
        ents = self._link_ents(link)
        man = ents.to_manifold() if ents is not None else None
        frame = linking.frame_of(link.frame)
        if man is None or man.is_empty() or frame is None:
            return False
        old = link.shape[0] if len(link.shape) else None
        solid = self._link_face_solid(man, frame, outline, new, gone, old)
        if solid is None or solid.is_empty() or solid.status() != mf.Error.NoError:
            return False
        g = self.doc.group(int(link.group))
        if g is not None:
            g.ents = Entities.from_manifold(solid)
        link.shape = linking.sorted_loops(loops)
        return True

    def _link_face_solid(self, man, frame, outline, new, gone, old=None):
        """The solid with the outline changed, the new holes cut and the gone holes closed.

        None when it failed. A grille is dozens of booleans, so from
        `BACKGROUND_FACE_HOLES` on that happens in the background, like rounding the
        corners of a contour from an import.
        """
        removed, added = outline if outline else ([], [])

        def work(report):
            solid = man
            for piece in removed:
                solid = linking.cut_face_outline(solid, frame, piece)
            for piece in added:
                solid = linking.add_face_outline(solid, frame, piece, old)
            total = len(new) + len(gone)
            for i, h in enumerate(new):
                report(i / total, tr("Cutting the holes…"))
                solid = linking.cut_face_hole(solid, frame, h)
            for i, h in enumerate(gone):
                report((len(new) + i) / total, tr("Closing the holes…"))
                solid = linking.fill_face_hole(solid, frame, h)
            return solid

        if len(new) + len(gone) < self.BACKGROUND_FACE_HOLES:
            return work(lambda *args: None)
        job = background.run(self, work, text=tr("Cutting the holes…"), wait=True)
        if job.was_cancelled:
            return None
        if job.error is not None:
            errors.log_exception(note=f"the holes of a linked face: {job.error}")
            return None
        return job.result

    def sync_links(self, direction="both", announce_empty=False) -> int:
        """Carry a shape that changed on one side to the other; returns how many moved.

        `direction` is "to_sheet" (entering 2D: the model tells the worksheet), "to_model"
        (entering 3D: the worksheet tells the model) or "both" (the Update Links command).
        Only the shape travels and every side keeps its own placement: the new shape is put
        where the old one lay by the rigid fit of `linking.placement`. A plate is rebuilt
        from the worksheet; a face keeps its outline in 3D, but the holes of that face do
        go back: what was drawn in the outline is cut through the wall and what was deleted
        is closed again. When both sides changed, the model wins. A face link reads the face
        in its own plane, so what was cut into that face comes to the sheet, and a solid
        that turned reads the face with the linked shape again, so a face that came to
        lie in the old plane does not take its place. A link whose group or paths are gone
        is dropped. After the links, the vent patterns of the outlines that changed are made
        again (see `refit_vents`). One undo step for all of that, only when something really
        changed.
        """
        doc = self.doc
        if not doc.links:
            if not self.refit_vents() and announce_empty and direction == "both":
                self.hint.setText(tr("Nothing to update."))
            return 0
        live = {int(g.id) for g in doc.groups} | {ROOT}
        present = {int(p.src) for p in doc.sheet.paths if p.closed and len(p.pts) >= 3}
        alive = [l for l in doc.links if int(l.group) in live and int(l.src) in present]
        dropped = len(doc.links) - len(alive)
        to_sheet, to_model, to_holes, face_only, both, apart = [], [], [], 0, 0, 0
        for l in alive:
            sheet_loops = self._link_sheet_loops(l.src)
            ents = self._link_ents(l)
            man = ents.to_manifold() if ents is not None else None
            plate = linking.plate_of(man) if (man is not None and not man.is_empty()) else None
            three = None
            if plate is not None and l.kind == "plate":
                three = linking.sorted_loops(plate["loops"])
            elif l.kind == "face":
                frame = linking.frame_of(l.frame)
                if frame is not None and man is not None and not man.is_empty():
                    three = self._link_face_shape(l, man, ents)
            ch3 = three is not None and linking.shape_changed(l.shape, three)
            ch2 = linking.shape_changed(l.shape, sheet_loops)
            push_sheet = direction in ("to_sheet", "both") and ch3
            push_model = direction in ("to_model", "both") and ch2 and l.kind == "plate" \
                and plate is not None
            if push_sheet and push_model:
                push_model = False
                both += 1
            elif direction in ("to_model", "both") and ch2 and l.kind == "face" and not ch3:
                change = self._link_face_holes(l, sheet_loops)
                if change is None:
                    face_only += 1
                elif change[1] is False:
                    apart += 1
                elif change[1] or change[2] or change[3]:   # equal holes in another order
                    to_holes.append((l,) + change)          # are no change
            elif direction in ("to_model", "both") and ch2 and l.kind == "face":
                face_only += 1
            if push_sheet:
                to_sheet.append((l, three, sheet_loops))
            elif push_model:
                to_model.append((l, sheet_loops, plate))
            elif not ch2:
                self._remember_place(l, sheet_loops)
        changed = bool(to_sheet or to_model or to_holes or dropped)
        if changed:
            doc.checkpoint()
            if dropped:
                doc.links = alive
            for l, three, sheet_loops in to_sheet:
                M = self._link_sheet_map(l, sheet_loops)
                self._replace_sheet_src(int(l.src), linking.place(three, M))
                l.shape, l.place = three, M
            for l, sheet_loops, plate in to_model:
                self._link_plate_from_sheet(l, sheet_loops, plate)
            failed = [l for l, loops, outline, new, gone in to_holes
                      if not self._link_face_from_sheet(l, loops, outline, new, gone)]
            to_holes = [t for t in to_holes if t[0] not in failed]
            apart += len(failed)
            doc.notify()
            if self.mode == "2d":
                self.sheet_view._refresh_outside(announce=False)
            else:
                self.view.update()
        updated = len(to_sheet) + len(to_model)
        outlines = sum(1 for _l, _loops, outline, _new, _gone in to_holes if outline)
        cut = sum(len(new) for _l, _loops, _outline, new, _gone in to_holes)
        closed = sum(len(gone) for _l, _loops, _outline, _new, gone in to_holes)
        refitted = self.refit_vents(checkpoint=not changed)
        notes = []
        if both:
            notes.append(trn("Both sides changed: the model won for {n} link.",
                             "Both sides changed: the model won for {n} links.", both)
                         .format(n=both))
        if updated:
            notes.append(trn("{n} link updated.", "{n} links updated.", updated)
                         .format(n=updated))
        if outlines:
            notes.append(tr("The outline of the face was carried to the model."))
        if apart:
            notes.append(tr("The new outline does not overlap the face; the model is left as "
                            "it is."))
        if cut:
            notes.append(trn("{n} hole cut into the model.", "{n} holes cut into the model.",
                             cut).format(n=cut))
        if closed:
            notes.append(trn("{n} hole closed in the model.", "{n} holes closed in the model.",
                             closed).format(n=closed))
        if face_only:
            notes.append(tr("This link only goes from 3D to 2D: a change on the worksheet "
                            "is not put back in the model."))
        if notes:
            self.hint.setText(" ".join(notes))
        elif not refitted and announce_empty and direction == "both":
            self.hint.setText(tr("Nothing to update."))
        return updated + len(to_holes)

    def _link_sheet_map(self, link, sheet_loops) -> np.ndarray:
        """The map from the shape of a link to the worksheet, for an outline that is the same.

        `link.place` knows which edge of a rectangle is which, where a rigid fit of the
        shape has four answers that look equally good; it still holds when the corners of
        the outline agree with it (`linking.outline_place`, which also follows a part that
        moved) and - when both sides have holes - at least one hole of the shape lands on
        a hole of the sheet, which a part turned half round on the sheet does not do.
        Otherwise `_link_placement` decides, as before there was a `place`.
        """
        if len(link.shape) and len(sheet_loops):
            M = linking.outline_place(link.shape[0], sheet_loops[0], link.place)
            holes = linking.place(link.shape[1:], M) if M is not None else []
            if M is not None and (not holes or len(sheet_loops) < 2 or any(
                    linking.find_hole(h, sheet_loops[1:]) >= 0 for h in holes)):
                return M
        return self._link_placement(link.shape, sheet_loops)

    def _remember_place(self, link, sheet_loops) -> None:
        """`link.place` brought up to date while the sheet and the link agree.

        The outline may have moved on the sheet since; `_link_sheet_map` finds it again.
        """
        if len(sheet_loops) and len(link.shape):
            link.place = self._link_sheet_map(link, sheet_loops)

    def _replace_sheet_src(self, src, loops):
        """The paths of one source element replaced by `loops`, on the same layer."""
        sheet = self.doc.sheet
        old = [p for p in sheet.paths if int(p.src) == src]
        if not old:
            return
        layer, filled, rule = old[0].layer, old[0].filled, old[0].rule
        sheet.paths = [p for p in sheet.paths if int(p.src) != src]
        for l in loops:
            sheet.add_path(np.asarray(l, dtype=float), closed=True, layer=layer,
                           filled=filled, rule=rule, src=src)

    def update_links(self, checked=False):
        """Tools > Update Links: sync both directions now."""
        self.sync_links("both", announce_empty=True)

    def unlink(self, checked=False):
        """Tools > Unlink: drop the links of the selected parts and outlines."""
        doc = self.doc
        links = doc.links
        if not links:
            self.hint.setText(tr("There are no links to remove."))
            return 0
        groups = {int(g.id) for g in doc.selected_groups()}
        srcs = {int(p.src) for p in self.sheet_view.selected_paths()} if self.mode == "2d" else set()
        if not groups and not srcs:
            self.hint.setText(tr("First select the parts or the outlines that are linked."))
            return 0
        keep = [l for l in links if int(l.group) not in groups and int(l.src) not in srcs]
        removed = len(links) - len(keep)
        if not removed:
            self.hint.setText(tr("Nothing to update."))
            return 0
        doc.checkpoint()
        doc.links = keep
        doc.notify()
        self.hint.setText(trn("{n} link removed.", "{n} links removed.", removed)
                          .format(n=removed))
        return removed

    # ------------------------------------------------ jumping between a link and its outline
    def _link_face_item(self, link, g):
        """("f", group id, face id) of the face a link of a face is about, or None.

        The plane the link remembers decides: the first face whose normal and offset are
        that plane within `FACE_PLANE_TOL`. None when the solid has no face in that plane
        any more, which leaves the part itself as the thing to select.
        """
        frame = linking.frame_of(link.frame) if link is not None else None
        if frame is None or g is None:
            return None
        o, _u, _v, n = frame
        for fid, F in g.ents.F.items():
            if not F.loops or not F.loops[0]:
                continue
            if float(np.linalg.norm(np.asarray(F.normal, dtype=float) - n)) > FACE_PLANE_TOL:
                continue
            if abs(float((g.ents.V[F.loops[0][0]] - o) @ n)) > FACE_PLANE_TOL:
                continue
            return ("f", int(g.id), int(fid))
        return None

    def go_to_linked_part(self, group_id):
        """The worksheet's "Go to Linked Part": the part in 3D, selected and in view."""
        g = self.doc.group(int(group_id))
        if g is None:
            return False
        link = next((l for l in self.doc.links if int(l.group) == int(g.id)), None)
        self.set_mode("3d")
        item = self._link_face_item(link, g) if link is not None and link.kind == "face" else None
        self.doc.set_selection([item or ("g", g.id, g.id)])
        self.doc.notify()
        self.zoom_selection()
        return True

    def _context_link(self):
        """The link the model points at: that of the selected part, or of the clicked face.

        The face under the cursor counts on its own, so right-clicking the linked face of
        a solid gives the way back to its outline without first selecting the part.
        """
        groups = self.doc.selected_groups()
        if len(groups) == 1:
            link = next((l for l in self.doc.links if int(l.group) == int(groups[0].id)), None)
            if link is not None:
                return link
        face = getattr(self, "_context_face", None)
        if face is None:
            return None
        g = self.doc.group(int(face[0]))
        if g is None:
            return None
        for link in self.doc.links:
            if link.kind != "face" or int(link.group) != int(g.id):
                continue
            found = self._link_face_item(link, g)
            if found is not None and int(found[2]) == int(face[1]):
                return link
        return None

    def go_to_linked_outline(self, src):
        """The model's "Go to Linked Outline": the paths of that src, selected and in view."""
        src = int(src)
        self.set_mode("2d")
        paths = [p for p in self.sheet_view._selectable_paths() if int(p.src) == src]
        if not paths:
            return False
        self.sheet_view.set_selection(paths)
        self.sheet_view.zoom_rect(sheettools.paths_bbox(paths))
        return True

    # ------------------------------------------------------------ a picture on the worksheet
    def add_picture_to_sheet(self, gray, width_mm=None, name=None):
        """A picture on the worksheet as one undo step, on a raster layer, at the margin.

        The picture goes on the first layer that rasters; a worksheet without one gets the
        default Raster layer. It stands in the bottom left corner of the usable sheet and is
        selected right away, so it can be moved and turned like any other outline.
        """
        sheet = self.doc.sheet
        margin = float(sheet.sheet_margin or 0.0)
        if width_mm is None:
            width_mm = PICTURE_WIDTH
            if sheet.sheet_w:
                room = float(sheet.sheet_w) - 2.0 * margin
                if room > 0.0:
                    width_mm = min(width_mm, room)
        layer = sheet.default_layer("raster")
        if layer is None:
            layer = default_layer_names("raster")[0]
            sheet.ensure_layer(layer, "#000000", "raster")
        path = sheet_image.picture_path(gray, width_mm, layer, at=(margin, margin))
        self.doc.checkpoint()
        sheet.paths.append(path)
        self.doc.notify()
        self.set_mode("2d")
        self.sheet_view.set_selection([path])
        self.hint.setText(tr("{name} on the worksheet: {width} mm wide, engraved by the "
                             "layer {layer}").format(name=name or tr("Picture"),
                                                     width=f"{width_mm:g}", layer=layer))
        return path

    def add_traced_tools_to_sheet(self, loops, layer=None, name=None):
        """The outlines traced from a photo on the worksheet as one undo step, on the cut layer.

        Every tool is one element of the drawing - its outer loop with the holes within it -
        so a ring of a spanner stays a ring and not two shapes, and the tool insert and the
        cookie cutter read it the way they read a drawing. The outlines stand where they
        were traced: in millimetres of the paper they came from, at the size the tools have.
        """
        loops = [np.asarray(loop, dtype=float) for loop in (loops or []) if len(loop) >= 3]
        if not loops:
            return []
        sheet = self.doc.sheet
        if layer is None:
            layer = sheet.default_layer("cut") or default_layer_names("cut")[0]
            sheet.ensure_layer(layer)
        drawing = Drawing()
        for src, group in enumerate(photo_trace.tools_of(loops), start=1):
            for loop in group:
                drawing.add_path(loop, closed=True, layer=layer, src=src)
        added = self.add_drawing_to_sheet(drawing)
        if added:
            self.hint.setText(trn("{n} tool traced from {name} onto the worksheet",
                                  "{n} tools traced from {name} onto the worksheet", len(added))
                              .format(n=len(added), name=name or tr("the photo")))
        return added

    # ------------------------------------------------------------ export for laser and mill
    def sheet_layers_for_export(self) -> list:
        """The layers of the worksheet that mean something to the machine."""
        return [n for n, lay in self.doc.sheet.layers.items()
                if lay.visible and lay.op != "none"]

    def default_sheet_export_options(self) -> dict:
        """The default choices: all visible work layers, compensation only for milling."""
        names = self.sheet_layers_for_export()
        mill = any(self.doc.sheet.layers[n].op in MILL_OPS
                   and any(p.layer == n for p in self.doc.sheet.paths) for n in names)
        return {"layers": names, "compensate": mill, "per_layer": False, "per_sheet": False}

    def sheet_export_options(self, kind="svg"):
        """The "Export for Laser/Mill" dialog; None on cancel, else an options dict."""
        dlg = SheetExportDialog(self, kind)
        if dlg.exec() != QDialog.Accepted:
            return None
        return dlg.options()

    def sheet_export_drawing(self, options) -> "Drawing":
        """The drawing of the chosen layers, with the compensation when it is on."""
        sheet = self.doc.sheet
        names = [n for n in (options.get("layers") or ()) if n in sheet.layers]
        out = Drawing(layers={n: replace(sheet.layers[n], params=dict(sheet.layers[n].params))
                              for n in names},
                      **sheet._sheet_kwargs())
        for p in sheet.paths:
            if p.layer in names:
                out.paths.append(VPath(np.asarray(p.pts, dtype=float).copy(), p.closed, p.layer,
                                       p.filled, p.rule, p.src, dict(p.meta)))
        for n in names:
            out.ensure_layer(n)
        if options.get("compensate"):
            out = cam.compensate(out)
        return out

    @staticmethod
    def layer_file_name(path, name, kind) -> str:
        """`filename_layername.svg`: the layer name made fit for a file name."""
        base = os.path.splitext(path)[0]
        safe = ("".join(ch for ch in str(name) if ch not in '<>:"/\\|?*\n').strip(" .")
                or tr("layer"))
        return f"{base}_{safe}.{kind}"

    @staticmethod
    def sheet_file_name(path, index, kind) -> str:
        """`filename_sheet1.svg`: the file of one sheet (the word in the user's language)."""
        base = os.path.splitext(path)[0]
        return tr("{base}_sheet{index}.{ext}").format(base=base, index=int(index), ext=kind)

    @staticmethod
    def _write_vector(drawing, path, kind, layers, fill_layers=(),
                      s_max=GCODE_S_MAX_DEFAULT, dynamic=True, setup=None,
                      vinyl_opts=None, pen_opts=None):
        """Write one drawing to an SVG, DXF, G-code, HPGL or pen plotter file, with the layers.

        `setup` is the rotary of `volura/rotary.py` for a G-code export, or None: the Y of
        the worksheet is then the surface of the object and the machine gets millimetres of
        Y or degrees of A instead. `pen_opts` are the choices of the pen plotter export of
        `volura/pen_plot.py`, with the format that decides HPGL or G-code.
        """
        if kind == "dxf":
            dxf.write_dxf(drawing, path, layers=layers)
        elif kind == "gcode":
            text = rotary.laser_gcode(drawing, s_max=s_max, dynamic=dynamic,
                                      pictures=sheet_image.pictures_of(drawing), setup=setup)
            with open(path, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(text)
        elif kind == "mill":
            # the drawing already carries the compensation the export dialog asked for
            text = gcode_mill.grbl_mill(drawing, compensate=False)
            with open(path, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(text)
        elif kind == "vinyl":
            text = vinyl.hpgl(drawing, layers, **(vinyl_opts or {}))
            with open(path, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(text)
        elif kind == "pen":
            opts = dict(pen_opts or {})
            fmt = str(opts.pop("format", "hpgl"))
            text = (pen_plot.gcode_pen(drawing, layers, **opts) if fmt == "gcode"
                    else pen_plot.hpgl_pen(drawing, layers, **opts))
            with open(path, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(text)
        else:
            svg.write_svg(drawing, path, layers=layers, fill_layers=fill_layers)

    # ------------------------------------------------------------ 2D vector export
    def vector_export_options(self):
        """The 'Export 2D Vector' dialog; None on cancel, else an options dict."""
        dlg = VectorExportDialog(self)
        if dlg.exec() != QDialog.Accepted:
            return None
        return dlg.options()

    def vector_export_drawing(self, options):
        """The drawing for these choices: selected faces, top view or section."""
        doc = self.doc
        source = options.get("source", "top")
        if source == "faces":
            return vector_export.drawing_from_faces(doc)
        only = bool(options.get("only_selected"))
        if source == "section":
            return vector_export.drawing_section(doc, float(options.get("z", 0.0)), only)
        return vector_export.drawing_top(doc, only)

    def vector_export_empty_message(self, options, drawing):
        """Why there is nothing to write, in words that help the user."""
        source = options.get("source", "top")
        if source == "faces":
            return tr("No face is selected. Click a face (or draw a rectangle) and try again.")
        only = bool(options.get("only_selected"))
        if source == "section" and ops.parts(self.doc, only_selected=only):
            return tr("At height {z} the model cuts nothing: there is no volume there.").format(
                z=format_length(float(options.get('z', 0.0))))
        return tr("There are no closed volumes to export. Draw a face and use Push/Pull (P), "
                  "or close the group with Print Check.")

    def export_vector(self, kind="svg", path=None, options=None):
        """File > Export > 2D Vector: write the drawing to SVG or DXF.

        Without `options` the dialog asks what should go; without `path` Qt asks for a
        file name. On the 2D worksheet the dialog is about the worksheet itself and only
        the visible layers are written. Returns the written path, or None.

        With a `path` the whole export runs synchronously (and returns the path); the
        interactive export without one runs in the background, so a big model does not
        freeze the window, and returns None right away.
        """
        kind = "dxf" if str(kind).lower() == "dxf" else "svg"
        if self.mode == "2d":
            return self.export_sheet(kind, path)
        opts = self.vector_export_options() if options is None else dict(options)
        if opts is None:
            return None
        if path is not None:
            return self._export_vector_sync(kind, path, opts)
        return self._export_vector_async(kind, opts)

    def _write_vector_async(self, drawing, path, kind):
        """Write an already built drawing to `path` in the background."""
        def write(report):
            report(0.0, tr("Exporting…"))
            (dxf.write_dxf if kind == "dxf" else svg.write_svg)(drawing, path)
            return len(drawing.paths)

        def written(n):
            self.hint.setText(trn("{n} outline exported to {where}",
                                  "{n} outlines exported to {where}", n)
                              .format(n=n, where=path))

        background.run(self, write, text=tr("Exporting…"), can_cancel=False, on_done=written,
                       on_error=self._vector_export_failed)
